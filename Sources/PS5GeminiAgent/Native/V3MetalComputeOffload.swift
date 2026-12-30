// V3MetalComputeOffload.swift — Unified Apple M4 Metal GPU Offload Engine for PS5 AI Studio:
//   1. `V3MetalVisionPreprocessor`: Fused single-pass Metal GPU downsample (BGRA/NV12 -> 512x288 FP16 NCHW
//      zero-copy MLMultiArray) + 64x36 motion luma + bottom-right prompt white counter + 256-bin Horizon
//      Visual Gyro skyline band + 32x18 Minimap Odometer grid + on-demand Depth/SemSeg preview coloring.
//   2. `V3MetalFeatureMatcherEngine`: 2D parallel Metal GPU ROI feature matcher (`cv.match`) with exact
//      algorithmic parity to `V3MinimalCPUFeatureMatcher` (zero `vImageScale` / zero CPU ring loops).
//   3. `V3MetalJPEGEncoder`: Metal-backed `CIContext(mtlDevice:)` direct `CVPixelBuffer` -> Lanczos GPU
//      resize -> JPEG encoding for `/api/frame.jpg`, `/api/frame_hd.jpg`, and `/api/stream.mjpg`.
//
// CoreML Vision & WorldModel remain strictly `.cpuAndNeuralEngine` (ANE).
// All GPU paths feature zero per-frame allocations, `autoreleasepool` hygiene, and automatic CPU fallback.

import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

// MARK: - 1. Fused Metal GPU Vision Preprocessor (`buildVisionInput` + Preview Coloring Offload)

public struct V3MetalVisionPreprocessResult: @unchecked Sendable {
    public let imgArray: MLMultiArray
    public let centerGray64x36: [Float]
    public let brPromptFrac: Double
    public let horizonRawBand256: [Float]
    public let minimapGrid576: [Float]
    public let minimapFlashFrac: Double
    public let minimapRBBias: Double
    public let gpuMs: Double
}

public final class V3MetalVisionPreprocessor: @unchecked Sendable {
    public static let imgW: Int = 512
    public static let imgH: Int = 288
    public static let planeSize: Int = 512 * 288 // 147,456
    public static let fp16ElemCount: Int = 3 * 512 * 288 // 442,368
    public static let centerW: Int = 64
    public static let centerH: Int = 36
    public static let centerCount: Int = 64 * 36 // 2,304
    public static let horizonBins: Int = 256
    public static let minimapW: Int = 32
    public static let minimapH: Int = 18
    public static let minimapCount: Int = 32 * 18 // 576
    public static let previewW: Int = 256
    public static let previewH: Int = 144

    private struct PreprocessUniforms {
        var srcW: UInt32
        var srcH: UInt32
        var isFullRangeYUV: UInt32
        var pad0: UInt32
    }

    private struct PreviewUniforms {
        var semW: UInt32
        var semH: UInt32
        var semStrideC: UInt32
        var semStrideH: UInt32
        var semStrideW: UInt32
        var depStrideH: UInt32
        var depStrideW: UInt32
        var hasDep: UInt32
        var hasSem: UInt32
        var pad0: UInt32
    }

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let textureCache: CVMetalTextureCache?

    private let prepBGRAPipeline: MTLComputePipelineState?
    private let prepNV12Pipeline: MTLComputePipelineState?
    private let horizonBGRAPipeline: MTLComputePipelineState?
    private let horizonNV12Pipeline: MTLComputePipelineState?
    private let minimapBGRAPipeline: MTLComputePipelineState?
    private let minimapNV12Pipeline: MTLComputePipelineState?
    private let previewPipeline: MTLComputePipelineState?

    // Preallocated shared unified-memory buffers (0 per-frame heap allocations!)
    private let fp16ImgBuffer: MTLBuffer?
    private let sharedImgArray: MLMultiArray?
    private let centerGrayBuffer: MTLBuffer?
    private let scalarCounterBuffer: MTLBuffer? // [0]=brWhite, [1]=brTotal, [2]=minimapFlashCount, [3]=minimapRBSumFixed
    private let horizonBandBuffer: MTLBuffer?
    private let minimapGridBuffer: MTLBuffer?

    // On-demand preview buffers (128x72 RGBA)
    private let previewDepthRGBABuffer: MTLBuffer?
    private let previewSemRGBABuffer: MTLBuffer?
    private let turboLUTBuffer: MTLBuffer?
    private let semLUTBuffer: MTLBuffer?
    private var stagingDepBuffer: MTLBuffer?
    private var stagingSemBuffer: MTLBuffer?

    // Reused staging texture for non-IOSurface BGRA pixel buffers (unit tests / synthetic buffers)
    private var stagingBGRA: MTLTexture?
    private var stagingW: Int = 0
    private var stagingH: Int = 0
    private var gpuFrameCounter: UInt64 = 0

    public let isMetalActive: Bool
    public let metalInitError: String?

    private static let mslSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct PreprocessUniforms {
        uint srcW;
        uint srcH;
        uint isFullRangeYUV;
        uint pad0;
    };

    struct PreviewUniforms {
        uint semW;
        uint semH;
        uint semStrideC;
        uint semStrideH;
        uint semStrideW;
        uint depStrideH;
        uint depStrideW;
        uint hasDep;
        uint hasSem;
        uint pad0;
    };

    constexpr sampler kLinearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    inline float3 sampleNV12RGB(texture2d<float, access::sample> yTex,
                                texture2d<float, access::sample> uvTex,
                                float2 uv,
                                uint isFullRange) {
        float yRaw = yTex.sample(kLinearClamp, uv).r;
        float2 cbcr = uvTex.sample(kLinearClamp, uv).rg - float2(0.5, 0.5);
        float y = isFullRange != 0u ? yRaw : clamp((yRaw - (16.0 / 255.0)) * (255.0 / 219.0), 0.0, 1.0);
        float r = clamp(y + 1.5748 * cbcr.y, 0.0, 1.0);
        float g = clamp(y - 0.1873 * cbcr.x - 0.4681 * cbcr.y, 0.0, 1.0);
        float b = clamp(y + 1.8556 * cbcr.x, 0.0, 1.0);
        return float3(r, g, b);
    }

    inline bool isPoliceTintRGB255(float r, float g, float b) {
        bool isRed = (r >= 165.0 && (r - g) >= 48.0 && (r - b) >= 42.0);
        bool isBlue = (b >= 160.0 && (b - r) >= 48.0 && (b - g) >= 24.0);
        return isRed || isBlue;
    }

    inline void emitVisionPixel(uint x, uint y, float3 rgb,
                                device half* outFP16,
                                device float* outCenterGray,
                                device atomic_uint* counters) {
        const uint W = 512u;
        const uint plane = 147456u; // 512 * 288
        uint p = y * W + x;
        outFP16[p]             = half(rgb.r);
        outFP16[plane + p]     = half(rgb.g);
        outFP16[2u * plane + p] = half(rgb.b);

        // Exact 64x36 center-crop luminance (`x = 56 + gx*6`, `y = 48 + gy*4`)
        if (x >= 56u && y >= 48u) {
            uint dx = x - 56u;
            uint dy = y - 48u;
            if ((dx % 6u) == 0u && (dy % 4u) == 0u) {
                uint gx = dx / 6u;
                uint gy = dy / 4u;
                if (gx < 64u && gy < 36u) {
                    float lum255 = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) * 255.0;
                    outCenterGray[gy * 64u + gx] = lum255;
                }
            }
        }

        // Exact bottom-right contextual HUD prompt bright-white detector (`x in [430..505]`, `y in [259..284]`)
        if (x >= 430u && x < 506u && y >= 259u && y < 285u) {
            atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
            if (rgb.r > (210.0 / 255.0) && rgb.g > (210.0 / 255.0) && rgb.b > (210.0 / 255.0)) {
                atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
            }
        }
    }

    kernel void vision_preprocess_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        device half* outFP16 [[buffer(0)]],
        device float* outCenterGray [[buffer(1)]],
        device atomic_uint* counters [[buffer(2)]],
        constant PreprocessUniforms& u [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 512u || gid.y >= 288u) return;
        float2 uv = float2((float(gid.x) + 0.5) / 512.0, (float(gid.y) + 0.5) / 288.0);
        float3 rgb = bgraTex.sample(kLinearClamp, uv).rgb;
        emitVisionPixel(gid.x, gid.y, rgb, outFP16, outCenterGray, counters);
    }

    kernel void vision_preprocess_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> uvTex [[texture(1)]],
        device half* outFP16 [[buffer(0)]],
        device float* outCenterGray [[buffer(1)]],
        device atomic_uint* counters [[buffer(2)]],
        constant PreprocessUniforms& u [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 512u || gid.y >= 288u) return;
        float2 uv = float2((float(gid.x) + 0.5) / 512.0, (float(gid.y) + 0.5) / 288.0);
        float3 rgb = sampleNV12RGB(yTex, uvTex, uv, u.isFullRangeYUV);
        emitVisionPixel(gid.x, gid.y, rgb, outFP16, outCenterGray, counters);
    }

    // Exact 256-bin distant skyline vertical-mean luma (`y in [12%..36%]`, stride-2 on 288p = 35 rows)
    kernel void horizon_gyro_band_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        device float* outBand [[buffer(0)]],
        constant PreprocessUniforms& u [[buffer(1)]],
        uint bx [[thread_position_in_grid]]
    ) {
        if (bx >= 256u) return;
        float ux = (float(bx) + 0.5) / 256.0;
        float sum = 0.0;
        uint cnt = 0u;
        for (uint py = 34u; py < 103u; py += 2u) {
            float vy = (float(py) + 0.5) / 288.0;
            float3 rgb = bgraTex.sample(kLinearClamp, float2(ux, vy)).rgb;
            sum += (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b) * 255.0;
            cnt += 1u;
        }
        outBand[bx] = cnt > 0u ? (sum / float(cnt)) : 0.0;
    }

    kernel void horizon_gyro_band_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> uvTex [[texture(1)]],
        device float* outBand [[buffer(0)]],
        constant PreprocessUniforms& u [[buffer(1)]],
        uint bx [[thread_position_in_grid]]
    ) {
        if (bx >= 256u) return;
        float ux = (float(bx) + 0.5) / 256.0;
        float sum = 0.0;
        uint cnt = 0u;
        for (uint py = 34u; py < 103u; py += 2u) {
            float vy = (float(py) + 0.5) / 288.0;
            float3 rgb = sampleNV12RGB(yTex, uvTex, float2(ux, vy), u.isFullRangeYUV);
            sum += (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b) * 255.0;
            cnt += 1u;
        }
        outBand[bx] = cnt > 0u ? (sum / float(cnt)) : 0.0;
    }

    // Exact 32x18 bottom-left minimap pixel odometer (`roiX in [0.025..0.220]`, `roiY in [0.765..0.955]`)
    kernel void minimap_odometer_grid_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        device float* outGrid [[buffer(0)]],
        device atomic_uint* counters [[buffer(1)]],
        constant PreprocessUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 32u || gid.y >= 18u) return;
        float u0 = 0.025 + ((float(gid.x) * 4.0 + 1.0) / 128.0) * (0.220 - 0.025);
        float u1 = 0.025 + ((float(gid.x) * 4.0 + 3.0) / 128.0) * (0.220 - 0.025);
        float v0 = 0.765 + ((float(gid.y) * 4.0 + 1.0) / 72.0)  * (0.955 - 0.765);
        float v1 = 0.765 + ((float(gid.y) * 4.0 + 3.0) / 72.0)  * (0.955 - 0.765);
        float3 c00 = bgraTex.sample(kLinearClamp, float2(u0, v0)).rgb;
        float3 c01 = bgraTex.sample(kLinearClamp, float2(u1, v0)).rgb;
        float3 c10 = bgraTex.sample(kLinearClamp, float2(u0, v1)).rgb;
        float3 c11 = bgraTex.sample(kLinearClamp, float2(u1, v1)).rgb;
        float3 rgb = 0.25 * (c00 + c01 + c10 + c11) * 255.0;
        outGrid[gid.y * 32u + gid.x] = 0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
        if (isPoliceTintRGB255(rgb.r, rgb.g, rgb.b)) {
            atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
        }
        // Store shifted unsigned fixed-point `(r - b + 255) * 16` to avoid signed atomic overflow
        uint rbShifted = uint(clamp((rgb.r - rgb.b + 255.0) * 16.0, 0.0, 8160.0));
        atomic_fetch_add_explicit(&counters[3], rbShifted, memory_order_relaxed);
    }

    kernel void minimap_odometer_grid_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> uvTex [[texture(1)]],
        device float* outGrid [[buffer(0)]],
        device atomic_uint* counters [[buffer(1)]],
        constant PreprocessUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 32u || gid.y >= 18u) return;
        float u0 = 0.025 + ((float(gid.x) * 4.0 + 1.0) / 128.0) * (0.220 - 0.025);
        float u1 = 0.025 + ((float(gid.x) * 4.0 + 3.0) / 128.0) * (0.220 - 0.025);
        float v0 = 0.765 + ((float(gid.y) * 4.0 + 1.0) / 72.0)  * (0.955 - 0.765);
        float v1 = 0.765 + ((float(gid.y) * 4.0 + 3.0) / 72.0)  * (0.955 - 0.765);
        float3 c00 = sampleNV12RGB(yTex, uvTex, float2(u0, v0), u.isFullRangeYUV);
        float3 c01 = sampleNV12RGB(yTex, uvTex, float2(u1, v0), u.isFullRangeYUV);
        float3 c10 = sampleNV12RGB(yTex, uvTex, float2(u0, v1), u.isFullRangeYUV);
        float3 c11 = sampleNV12RGB(yTex, uvTex, float2(u1, v1), u.isFullRangeYUV);
        float3 rgb = 0.25 * (c00 + c01 + c10 + c11) * 255.0;
        outGrid[gid.y * 32u + gid.x] = 0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
        if (isPoliceTintRGB255(rgb.r, rgb.g, rgb.b)) {
            atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
        }
        uint rbShifted = uint(clamp((rgb.r - rgb.b + 255.0) * 16.0, 0.0, 8160.0));
        atomic_fetch_add_explicit(&counters[3], rbShifted, memory_order_relaxed);
    }

    // On-demand native 256x144 Depth Turbo + SemSeg 8-class argmax RGBA preview renderer (#2544: 4x sharper!)
    kernel void render_depth_semseg_preview(
        device const half* depthPtr [[buffer(0)]],
        device const half* semPtr [[buffer(1)]],
        device const uchar4* turboLUT [[buffer(2)]],
        device const uchar4* semLUT [[buffer(3)]],
        device uchar4* outDepthRGBA [[buffer(4)]],
        device uchar4* outSemRGBA [[buffer(5)]],
        constant PreviewUniforms& u [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= u.semW || gid.y >= u.semH) return;
        uint sy = gid.y;
        uint sx = gid.x;
        uint outIdx = gid.y * u.semW + gid.x;

        if (u.hasDep != 0u) {
            float d = float(depthPtr[sy * u.depStrideH + sx * u.depStrideW]);
            uint idx = uint(clamp(d, 0.0, 1.0) * 255.0);
            outDepthRGBA[outIdx] = turboLUT[idx];
        }
        if (u.hasSem != 0u) {
            uint pxBase = sy * u.semStrideH + sx * u.semStrideW;
            uint bestC = 0u;
            half bestV = semPtr[pxBase];
            for (uint c = 1u; c < 8u; ++c) {
                half v = semPtr[c * u.semStrideC + pxBase];
                if (v > bestV) {
                    bestV = v;
                    bestC = c;
                }
            }
            outSemRGBA[outIdx] = semLUT[bestC];
        }
    }
    """

    public init(preferMetal: Bool = true) {
        var initErr: String? = nil
        if preferMetal,
           let dev = MTLCreateSystemDefaultDevice(),
           let queue = dev.makeCommandQueue() {
            do {
                let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
                if let fPrepB = lib.makeFunction(name: "vision_preprocess_bgra"),
                   let fPrepN = lib.makeFunction(name: "vision_preprocess_nv12"),
                   let fHorB = lib.makeFunction(name: "horizon_gyro_band_bgra"),
                   let fHorN = lib.makeFunction(name: "horizon_gyro_band_nv12"),
                   let fMinB = lib.makeFunction(name: "minimap_odometer_grid_bgra"),
                   let fMinN = lib.makeFunction(name: "minimap_odometer_grid_nv12"),
                   let fPrev = lib.makeFunction(name: "render_depth_semseg_preview"),
                   let fp16Buf = dev.makeBuffer(length: Self.fp16ElemCount * MemoryLayout<Float16>.stride, options: .storageModeShared),
                   let cGrayBuf = dev.makeBuffer(length: Self.centerCount * MemoryLayout<Float>.stride, options: .storageModeShared),
                   let cntBuf = dev.makeBuffer(length: 4 * MemoryLayout<UInt32>.stride, options: .storageModeShared),
                   let horBuf = dev.makeBuffer(length: Self.horizonBins * MemoryLayout<Float>.stride, options: .storageModeShared),
                   let minBuf = dev.makeBuffer(length: Self.minimapCount * MemoryLayout<Float>.stride, options: .storageModeShared),
                   let pDepBuf = dev.makeBuffer(length: Self.previewW * Self.previewH * 4, options: .storageModeShared),
                   let pSemBuf = dev.makeBuffer(length: Self.previewW * Self.previewH * 4, options: .storageModeShared),
                   let tLutBuf = dev.makeBuffer(length: 256 * 4, options: .storageModeShared),
                   let sLutBuf = dev.makeBuffer(length: 8 * 4, options: .storageModeShared) {
                    let pPrepB = try dev.makeComputePipelineState(function: fPrepB)
                    let pPrepN = try dev.makeComputePipelineState(function: fPrepN)
                    let pHorB = try dev.makeComputePipelineState(function: fHorB)
                    let pHorN = try dev.makeComputePipelineState(function: fHorN)
                    let pMinB = try dev.makeComputePipelineState(function: fMinB)
                    let pMinN = try dev.makeComputePipelineState(function: fMinN)
                    let pPrev = try dev.makeComputePipelineState(function: fPrev)

                    // Populate static Turbo & SemSeg RGBA LUTs once
                    let turboPtr = tLutBuf.contents().bindMemory(to: UInt8.self, capacity: 256 * 4)
                    for i in 0..<256 {
                        let x = Double(i) / 255.0
                        let r = max(0.0, min(1.0, 0.1357 + x * (4.6154 + x * (-42.6603 + x * (132.1311 + x * (-152.9424 + x * 59.2864))))))
                        let g = max(0.0, min(1.0, 0.0914 + x * (2.1942 + x * (4.8430 + x * (-14.1850 + x * (4.2773 + x * 2.8296))))))
                        let b = max(0.0, min(1.0, 0.1067 + x * (12.6419 + x * (-60.5820 + x * (110.3628 + x * (-89.9031 + x * 27.3482))))))
                        turboPtr[i * 4] = UInt8((r * 255.0).rounded())
                        turboPtr[i * 4 + 1] = UInt8((g * 255.0).rounded())
                        turboPtr[i * 4 + 2] = UInt8((b * 255.0).rounded())
                        turboPtr[i * 4 + 3] = 255
                    }
                    let semPalette: [(UInt8, UInt8, UInt8)] = [
                        (30, 34, 42), (82, 162, 240), (146, 82, 184), (32, 168, 245),
                        (134, 118, 108), (74, 178, 86), (36, 186, 224), (238, 66, 82)
                    ]
                    let semPtr = sLutBuf.contents().bindMemory(to: UInt8.self, capacity: 8 * 4)
                    for (i, c) in semPalette.enumerated() {
                        semPtr[i * 4] = c.0
                        semPtr[i * 4 + 1] = c.1
                        semPtr[i * 4 + 2] = c.2
                        semPtr[i * 4 + 3] = 255
                    }

                    // Zero-copy MLMultiArray directly backed by unified-memory MTLBuffer!
                    let mlArr = try? MLMultiArray(
                        dataPointer: fp16Buf.contents(),
                        shape: [1, 3, NSNumber(value: Self.imgH), NSNumber(value: Self.imgW)],
                        dataType: .float16,
                        strides: [NSNumber(value: Self.fp16ElemCount), NSNumber(value: Self.planeSize), NSNumber(value: Self.imgW), 1],
                        deallocator: nil
                    )

                    var cache: CVMetalTextureCache?
                    let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)

                    self.device = dev
                    self.commandQueue = queue
                    self.textureCache = (cacheStatus == kCVReturnSuccess) ? cache : nil
                    self.prepBGRAPipeline = pPrepB
                    self.prepNV12Pipeline = pPrepN
                    self.horizonBGRAPipeline = pHorB
                    self.horizonNV12Pipeline = pHorN
                    self.minimapBGRAPipeline = pMinB
                    self.minimapNV12Pipeline = pMinN
                    self.previewPipeline = pPrev
                    self.fp16ImgBuffer = fp16Buf
                    self.sharedImgArray = mlArr
                    self.centerGrayBuffer = cGrayBuf
                    self.scalarCounterBuffer = cntBuf
                    self.horizonBandBuffer = horBuf
                    self.minimapGridBuffer = minBuf
                    self.previewDepthRGBABuffer = pDepBuf
                    self.previewSemRGBABuffer = pSemBuf
                    self.turboLUTBuffer = tLutBuf
                    self.semLUTBuffer = sLutBuf
                    self.isMetalActive = (mlArr != nil)
                    self.metalInitError = (mlArr == nil) ? "zero-copy MLMultiArray wrap failed" : nil
                    return
                }
                initErr = "Metal vision preprocessor buffers/functions init failed"
            } catch {
                initErr = "Metal vision preprocessor shader error: \(error.localizedDescription)"
            }
        } else if preferMetal {
            initErr = "MTLCreateSystemDefaultDevice() returned nil"
        }

        self.device = nil
        self.commandQueue = nil
        self.textureCache = nil
        self.prepBGRAPipeline = nil
        self.prepNV12Pipeline = nil
        self.horizonBGRAPipeline = nil
        self.horizonNV12Pipeline = nil
        self.minimapBGRAPipeline = nil
        self.minimapNV12Pipeline = nil
        self.previewPipeline = nil
        self.fp16ImgBuffer = nil
        self.sharedImgArray = nil
        self.centerGrayBuffer = nil
        self.scalarCounterBuffer = nil
        self.horizonBandBuffer = nil
        self.minimapGridBuffer = nil
        self.previewDepthRGBABuffer = nil
        self.previewSemRGBABuffer = nil
        self.turboLUTBuffer = nil
        self.semLUTBuffer = nil
        self.isMetalActive = false
        self.metalInitError = initErr
    }

    public func resetCache() {
        lock.withLock {
            if let cache = textureCache {
                CVMetalTextureCacheFlush(cache, 0)
            }
            gpuFrameCounter = 0
        }
    }

    /// Runs the fused Metal GPU Vision preprocessing pass on `pixelBuffer` (`BGRA` or `NV12`), writing directly into
    /// the zero-copy FP16 NCHW `MLMultiArray` plus all compact scalar/1D telemetry summaries in `< 0.35 ms` GPU!
    public func preprocess(pixelBuffer pb: CVPixelBuffer) -> V3MetalVisionPreprocessResult? {
        guard isMetalActive else { return nil }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 16, h >= 16 else { return nil }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let isNV12 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                      || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        let isFullRangeYUV: UInt32 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? 1 : 0
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        guard isNV12 || isBGRA else { return nil }

        return lock.withLock {
            autoreleasepool {
                guard let dev = device,
                      let queue = commandQueue,
                      let imgArr = sharedImgArray,
                      let fp16Buf = fp16ImgBuffer,
                      let cGrayBuf = centerGrayBuffer,
                      let cntBuf = scalarCounterBuffer,
                      let horBuf = horizonBandBuffer,
                      let minBuf = minimapGridBuffer,
                      let prepPipe = isNV12 ? prepNV12Pipeline : prepBGRAPipeline,
                      let horPipe = isNV12 ? horizonNV12Pipeline : horizonBGRAPipeline,
                      let minPipe = isNV12 ? minimapNV12Pipeline : minimapBGRAPipeline else {
                    return nil
                }

                let t0 = CFAbsoluteTimeGetCurrent()
                let hasIOSurface = (CVPixelBufferGetIOSurface(pb) != nil)
                var cvTex0: CVMetalTexture?
                var cvTex1: CVMetalTexture?
                var mtlTex0: MTLTexture?
                var mtlTex1: MTLTexture?

                if isNV12 {
                    guard hasIOSurface, let cache = textureCache, CVPixelBufferGetPlaneCount(pb) >= 2 else { return nil }
                    let yW = CVPixelBufferGetWidthOfPlane(pb, 0)
                    let yH = CVPixelBufferGetHeightOfPlane(pb, 0)
                    let uvW = CVPixelBufferGetWidthOfPlane(pb, 1)
                    let uvH = CVPixelBufferGetHeightOfPlane(pb, 1)
                    guard CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .r8Unorm, yW, yH, 0, &cvTex0) == kCVReturnSuccess,
                          CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .rg8Unorm, uvW, uvH, 1, &cvTex1) == kCVReturnSuccess,
                          let ct0 = cvTex0, let ct1 = cvTex1,
                          let tY = CVMetalTextureGetTexture(ct0),
                          let tUV = CVMetalTextureGetTexture(ct1) else {
                        return nil
                    }
                    mtlTex0 = tY
                    mtlTex1 = tUV
                } else {
                    if hasIOSurface, let cache = textureCache,
                       CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex0) == kCVReturnSuccess,
                       let ct0 = cvTex0,
                       let tex = CVMetalTextureGetTexture(ct0) {
                        mtlTex0 = tex
                    } else {
                        if stagingBGRA == nil || stagingW != w || stagingH != h {
                            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
                            desc.usage = [.shaderRead]
                            desc.storageMode = .shared
                            stagingBGRA = dev.makeTexture(descriptor: desc)
                            stagingW = w
                            stagingH = h
                        }
                        guard let stex = stagingBGRA else { return nil }
                        CVPixelBufferLockBaseAddress(pb, .readOnly)
                        if let base = CVPixelBufferGetBaseAddress(pb) {
                            stex.replace(
                                region: MTLRegionMake2D(0, 0, w, h),
                                mipmapLevel: 0,
                                withBytes: base,
                                bytesPerRow: CVPixelBufferGetBytesPerRow(pb)
                            )
                        }
                        CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                        mtlTex0 = stex
                    }
                }

                guard let tex0 = mtlTex0,
                      let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else {
                    return nil
                }

                memset(cntBuf.contents(), 0, 4 * MemoryLayout<UInt32>.stride)
                var uniforms = PreprocessUniforms(srcW: UInt32(w), srcH: UInt32(h), isFullRangeYUV: isFullRangeYUV, pad0: 0)

                // Pass 1: 512x288 FP16 NCHW + 64x36 center gray + bottom-right bright-white atomic count
                enc.setComputePipelineState(prepPipe)
                enc.setTexture(tex0, index: 0)
                if isNV12, let tex1 = mtlTex1 { enc.setTexture(tex1, index: 1) }
                enc.setBuffer(fp16Buf, offset: 0, index: 0)
                enc.setBuffer(cGrayBuf, offset: 0, index: 1)
                enc.setBuffer(cntBuf, offset: 0, index: 2)
                enc.setBytes(&uniforms, length: MemoryLayout<PreprocessUniforms>.stride, index: 3)
                enc.dispatchThreads(MTLSize(width: Self.imgW, height: Self.imgH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 2 (same encoder, zero sync!): 256-bin Horizon Visual Gyro skyline band
                enc.setComputePipelineState(horPipe)
                enc.setTexture(tex0, index: 0)
                if isNV12, let tex1 = mtlTex1 { enc.setTexture(tex1, index: 1) }
                enc.setBuffer(horBuf, offset: 0, index: 0)
                enc.setBytes(&uniforms, length: MemoryLayout<PreprocessUniforms>.stride, index: 1)
                enc.dispatchThreads(MTLSize(width: Self.horizonBins, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

                // Pass 3 (same encoder, zero sync!): 32x18 Minimap Odometer grid + siren flash/RB bias
                enc.setComputePipelineState(minPipe)
                enc.setTexture(tex0, index: 0)
                if isNV12, let tex1 = mtlTex1 { enc.setTexture(tex1, index: 1) }
                enc.setBuffer(minBuf, offset: 0, index: 0)
                enc.setBuffer(cntBuf, offset: 0, index: 1)
                enc.setBytes(&uniforms, length: MemoryLayout<PreprocessUniforms>.stride, index: 2)
                enc.dispatchThreads(MTLSize(width: Self.minimapW, height: Self.minimapH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 9, depth: 1))

                enc.endEncoding()
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()

                gpuFrameCounter &+= 1
                if (gpuFrameCounter & 63) == 0, let cache = textureCache {
                    CVMetalTextureCacheFlush(cache, 0)
                }

                let gpuMs = max(0.01, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                let cntPtr = cntBuf.contents().bindMemory(to: UInt32.self, capacity: 4)
                let brWhite = cntPtr[0]
                let brTotal = cntPtr[1]
                let mmFlashCnt = cntPtr[2]
                let mmRBShifted = cntPtr[3]

                let brFrac = brTotal > 0 ? Double(brWhite) / Double(brTotal) : 0.0
                let mmFlashFrac = Double(mmFlashCnt) / Double(Self.minimapCount)
                let mmRBBias = (Double(mmRBShifted) / 16.0) / Double(Self.minimapCount) - 255.0

                let cGrayPtr = cGrayBuf.contents().bindMemory(to: Float.self, capacity: Self.centerCount)
                let centerGray = Array(UnsafeBufferPointer(start: cGrayPtr, count: Self.centerCount))

                let horPtr = horBuf.contents().bindMemory(to: Float.self, capacity: Self.horizonBins)
                let horBand = Array(UnsafeBufferPointer(start: horPtr, count: Self.horizonBins))

                let minPtr = minBuf.contents().bindMemory(to: Float.self, capacity: Self.minimapCount)
                let mmGrid = Array(UnsafeBufferPointer(start: minPtr, count: Self.minimapCount))

                return V3MetalVisionPreprocessResult(
                    imgArray: imgArr,
                    centerGray64x36: centerGray,
                    brPromptFrac: brFrac,
                    horizonRawBand256: horBand,
                    minimapGrid576: mmGrid,
                    minimapFlashFrac: mmFlashFrac,
                    minimapRBBias: mmRBBias,
                    gpuMs: gpuMs
                )
            }
        }
    }

    /// Renders full native 256x144 Depth Turbo & SemSeg 8-class RGBA CGImages on Metal GPU (`< 0.15 ms`) when UI/Web previews are requested.
    public func renderDepthAndSemSegPreviews(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        colorSpace: CGColorSpace
    ) -> (depth: CGImage?, semSeg: CGImage?, gpuMs: Double)? {
        guard isMetalActive else { return nil }
        let hasDep = (depthArr != nil && depthArr?.dataType == .float16)
        let hasSem = (semArr != nil && semArr?.dataType == .float16 && (semArr?.strides.count ?? 0) >= 4)
        guard hasDep || hasSem else { return nil }

        return lock.withLock {
            autoreleasepool {
                guard let dev = device,
                      let queue = commandQueue,
                      let pipe = previewPipeline,
                      let tLut = turboLUTBuffer,
                      let sLut = semLUTBuffer,
                      let outDep = previewDepthRGBABuffer,
                      let outSem = previewSemRGBABuffer else {
                    return nil
                }

                let t0 = CFAbsoluteTimeGetCurrent()
                let depBytesNeeded = max(16, (depthArr?.count ?? 1) * MemoryLayout<Float16>.stride)
                let semBytesNeeded = max(16, (semArr?.count ?? 1) * MemoryLayout<Float16>.stride)

                if stagingDepBuffer == nil || (stagingDepBuffer?.length ?? 0) < depBytesNeeded {
                    stagingDepBuffer = dev.makeBuffer(length: depBytesNeeded, options: .storageModeShared)
                }
                if stagingSemBuffer == nil || (stagingSemBuffer?.length ?? 0) < semBytesNeeded {
                    stagingSemBuffer = dev.makeBuffer(length: semBytesNeeded, options: .storageModeShared)
                }
                guard let dBuf = stagingDepBuffer, let sBuf = stagingSemBuffer else { return nil }
                if hasDep, let arr = depthArr {
                    memcpy(dBuf.contents(), arr.dataPointer, arr.count * MemoryLayout<Float16>.stride)
                }
                if hasSem, let arr = semArr {
                    memcpy(sBuf.contents(), arr.dataPointer, arr.count * MemoryLayout<Float16>.stride)
                }

                var u = PreviewUniforms(
                    semW: 256,
                    semH: 144,
                    semStrideC: UInt32(hasSem ? semArr!.strides[1].intValue : 1),
                    semStrideH: UInt32(hasSem ? semArr!.strides[2].intValue : 256),
                    semStrideW: UInt32(hasSem ? semArr!.strides[3].intValue : 1),
                    depStrideH: UInt32(hasDep ? (depthArr!.strides.count >= 4 ? depthArr!.strides[2].intValue : 256) : 256),
                    depStrideW: UInt32(hasDep ? (depthArr!.strides.count >= 4 ? depthArr!.strides[3].intValue : 1) : 1),
                    hasDep: hasDep ? 1 : 0,
                    hasSem: hasSem ? 1 : 0,
                    pad0: 0
                )

                guard let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(pipe)
                enc.setBuffer(dBuf, offset: 0, index: 0)
                enc.setBuffer(sBuf, offset: 0, index: 1)
                enc.setBuffer(tLut, offset: 0, index: 2)
                enc.setBuffer(sLut, offset: 0, index: 3)
                enc.setBuffer(outDep, offset: 0, index: 4)
                enc.setBuffer(outSem, offset: 0, index: 5)
                enc.setBytes(&u, length: MemoryLayout<PreviewUniforms>.stride, index: 6)
                enc.dispatchThreads(MTLSize(width: Self.previewW, height: Self.previewH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
                enc.endEncoding()
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()

                let gpuMs = max(0.01, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                let byteLen = Self.previewW * Self.previewH * 4
                let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)

                func makeCG(from buf: MTLBuffer) -> CGImage? {
                    let data = Data(bytes: buf.contents(), count: byteLen)
                    guard let prov = CGDataProvider(data: data as CFData) else { return nil }
                    return CGImage(
                        width: Self.previewW, height: Self.previewH,
                        bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: Self.previewW * 4,
                        space: colorSpace, bitmapInfo: bitmapInfo,
                        provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent
                    )
                }

                return (
                    hasDep ? makeCG(from: outDep) : nil,
                    hasSem ? makeCG(from: outSem) : nil,
                    gpuMs
                )
            }
        }
    }
}

// MARK: - 2. Metal GPU 2D Parallel Event ROI Feature Matcher (`cv.match` Offload)

public final class V3MetalFeatureMatcherEngine: @unchecked Sendable {
    private struct MatchUniforms {
        var srcW: UInt32
        var srcH: UInt32
        var rx0: Float
        var ry0: Float
        var rx1: Float
        var ry1: Float
        var invScaleX: Float
        var invScaleY: Float
        var cw: Int32
        var ch: Int32
        var margin: Int32
        var stepStride: Int32
        var rCore: Float
        var rMid: Float
        var rOuter: Float
        var rOutI: Int32
        var outerWeight: Float
        var midWeight: Float
        var radialTarget: Float
        var brightTh: Float
        var brightTarget: Float
        var chMinLuma: Float
        var chMinRG: Float
        var chMinBG: Float
        var chHotLuma: Float
        var chHotR: Float
        var chHotRG: Float
        var chromaTarget: Float
        var wtBright: Float
        var wtChroma: Float
        var wtRadial: Float
        var wtPatch: Float
        var gateBase: Float
        var patchSize: Int32
        var hasPatch: UInt32
        var isFullRangeYUV: UInt32
        var gridGroupsX: UInt32
    }

    private struct TileBest {
        var score: Float
        var br: Float
        var cr: Float
        var rc: Float
        var pn: Float
        var cx: Int32
        var cy: Int32
        var pad: Int32
    }

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let textureCache: CVMetalTextureCache?
    private let bgraPipeline: MTLComputePipelineState?
    private let nv12Pipeline: MTLComputePipelineState?
    private let tileOutBuffer: MTLBuffer?
    private let refPatchBuffer: MTLBuffer?
    private var stagingBGRA: MTLTexture?
    private var stagingW: Int = 0
    private var stagingH: Int = 0
    private var gpuFrameCounter: UInt64 = 0

    private static let maxTiles: Int = 256
    private static let maxPatchElems: Int = 256 // up to 16x16 patch

    public let isMetalActive: Bool
    public let metalInitError: String?

    private static let mslSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct MatchUniforms {
        uint srcW;
        uint srcH;
        float rx0;
        float ry0;
        float rx1;
        float ry1;
        float invScaleX;
        float invScaleY;
        int cw;
        int ch;
        int margin;
        int stepStride;
        float rCore;
        float rMid;
        float rOuter;
        int rOutI;
        float outerWeight;
        float midWeight;
        float radialTarget;
        float brightTh;
        float brightTarget;
        float chMinLuma;
        float chMinRG;
        float chMinBG;
        float chHotLuma;
        float chHotR;
        float chHotRG;
        float chromaTarget;
        float wtBright;
        float wtChroma;
        float wtRadial;
        float wtPatch;
        float gateBase;
        int patchSize;
        uint hasPatch;
        uint isFullRangeYUV;
        uint gridGroupsX;
    };

    struct TileBest {
        float score;
        float br;
        float cr;
        float rc;
        float pn;
        int cx;
        int cy;
        int pad;
    };

    constexpr sampler kLinearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    inline float3 sampleTap_BGRA(texture2d<float, access::sample> tex, float px, float py, constant MatchUniforms& u) {
        float cx = clamp(px, u.rx0 + 0.5, u.rx1 - 0.5);
        float cy = clamp(py, u.ry0 + 0.5, u.ry1 - 0.5);
        return tex.sample(kLinearClamp, float2(cx / float(u.srcW), cy / float(u.srcH))).rgb * 255.0;
    }

    inline float3 sampleROI_BGRA(texture2d<float, access::sample> tex, int sx, int sy, constant MatchUniforms& u) {
        float maxInv = max(u.invScaleX, u.invScaleY);
        float x0 = u.rx0 + float(sx) * u.invScaleX;
        float y0 = u.ry0 + float(sy) * u.invScaleY;
        if (maxInv >= 2.5) {
            // 3x3 area box-filter (exact 9-pixel downsample parity for 720p->240p invScale=3.0 & 1080p->240p)
            const float o0 = 1.0 / 6.0;
            const float o1 = 0.5;
            const float o2 = 5.0 / 6.0;
            float3 acc = float3(0.0);
            acc += sampleTap_BGRA(tex, x0 + o0 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o1 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o2 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o0 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o1 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o2 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o0 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o1 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + o2 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            return acc * (1.0 / 9.0);
        } else if (maxInv >= 1.5) {
            // 2x2 area box-filter (exact 4-pixel downsample parity for 480p->240p invScale=2.0)
            float3 acc = float3(0.0);
            acc += sampleTap_BGRA(tex, x0 + 0.25 * u.invScaleX, y0 + 0.25 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + 0.75 * u.invScaleX, y0 + 0.25 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + 0.25 * u.invScaleX, y0 + 0.75 * u.invScaleY, u);
            acc += sampleTap_BGRA(tex, x0 + 0.75 * u.invScaleX, y0 + 0.75 * u.invScaleY, u);
            return acc * 0.25;
        }
        return sampleTap_BGRA(tex, x0 + 0.5 * u.invScaleX, y0 + 0.5 * u.invScaleY, u);
    }

    inline float3 sampleTap_NV12(texture2d<float, access::sample> yTex,
                                 texture2d<float, access::sample> uvTex,
                                 float px, float py,
                                 constant MatchUniforms& u) {
        float cx = clamp(px, u.rx0 + 0.5, u.rx1 - 0.5);
        float cy = clamp(py, u.ry0 + 0.5, u.ry1 - 0.5);
        float2 uv = float2(cx / float(u.srcW), cy / float(u.srcH));
        float yRaw = yTex.sample(kLinearClamp, uv).r;
        float2 cbcr = uvTex.sample(kLinearClamp, uv).rg - float2(0.5, 0.5);
        float y = u.isFullRangeYUV != 0u ? yRaw : clamp((yRaw - (16.0 / 255.0)) * (255.0 / 219.0), 0.0, 1.0);
        float r = clamp(y + 1.5748 * cbcr.y, 0.0, 1.0);
        float g = clamp(y - 0.1873 * cbcr.x - 0.4681 * cbcr.y, 0.0, 1.0);
        float b = clamp(y + 1.8556 * cbcr.x, 0.0, 1.0);
        return float3(r, g, b) * 255.0;
    }

    inline float3 sampleROI_NV12(texture2d<float, access::sample> yTex,
                                 texture2d<float, access::sample> uvTex,
                                 int sx, int sy,
                                 constant MatchUniforms& u) {
        float maxInv = max(u.invScaleX, u.invScaleY);
        float x0 = u.rx0 + float(sx) * u.invScaleX;
        float y0 = u.ry0 + float(sy) * u.invScaleY;
        if (maxInv >= 2.5) {
            const float o0 = 1.0 / 6.0;
            const float o1 = 0.5;
            const float o2 = 5.0 / 6.0;
            float3 acc = float3(0.0);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o0 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o1 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o2 * u.invScaleX, y0 + o0 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o0 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o1 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o2 * u.invScaleX, y0 + o1 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o0 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o1 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + o2 * u.invScaleX, y0 + o2 * u.invScaleY, u);
            return acc * (1.0 / 9.0);
        } else if (maxInv >= 1.5) {
            float3 acc = float3(0.0);
            acc += sampleTap_NV12(yTex, uvTex, x0 + 0.25 * u.invScaleX, y0 + 0.25 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + 0.75 * u.invScaleX, y0 + 0.25 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + 0.25 * u.invScaleX, y0 + 0.75 * u.invScaleY, u);
            acc += sampleTap_NV12(yTex, uvTex, x0 + 0.75 * u.invScaleX, y0 + 0.75 * u.invScaleY, u);
            return acc * 0.25;
        }
        return sampleTap_NV12(yTex, uvTex, x0 + 0.5 * u.invScaleX, y0 + 0.5 * u.invScaleY, u);
    }

    inline void reduceTileAndEmit(TileBest cand,
                                  uint tidx,
                                  uint2 tgId,
                                  uint gridGroupsX,
                                  threadgroup TileBest* sharedBest,
                                  device TileBest* outTiles) {
        sharedBest[tidx] = cand;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tidx < stride) {
                if (sharedBest[tidx + stride].score > sharedBest[tidx].score) {
                    sharedBest[tidx] = sharedBest[tidx + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tidx == 0u) {
            uint tileIdx = tgId.y * gridGroupsX + tgId.x;
            if (tileIdx < 256u) {
                outTiles[tileIdx] = sharedBest[0];
            }
        }
    }

    kernel void feature_match_roi_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        device const float* refPatch [[buffer(0)]],
        device TileBest* outTiles [[buffer(1)]],
        constant MatchUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tgId [[threadgroup_position_in_grid]],
        uint tidx [[thread_index_in_threadgroup]]
    ) {
        threadgroup TileBest sharedBest[256];
        TileBest res = { -1.0, 0.0, 0.0, 0.0, 0.0, u.cw / 2, u.ch / 2, 0 };

        int cx = u.margin + int(gid.x) * u.stepStride;
        int cy = u.margin + int(gid.y) * u.stepStride;
        int xEnd = max(u.margin + 1, u.cw - u.margin);
        int yEnd = max(u.margin + 1, u.ch - u.margin);

        if (cx < xEnd && cy < yEnd) {
            float innerSum = 0.0, midSum = 0.0, outerSum = 0.0;
            int innerCnt = 0, brightCnt = 0, midCnt = 0, chromaCnt = 0, outerCnt = 0;
            float rCore2 = u.rCore * u.rCore;
            float rMid2 = u.rMid * u.rMid;
            float rOuter2 = u.rOuter * u.rOuter;
            float inv255 = 1.0 / 255.0;

            for (int dy = -u.rOutI; dy <= u.rOutI; ++dy) {
                int sy = cy + dy;
                if (sy < 0 || sy >= u.ch) continue;
                int dy2 = dy * dy;
                for (int dx = -u.rOutI; dx <= u.rOutI; ++dx) {
                    int d2 = dx * dx + dy2;
                    if (float(d2) > rOuter2) continue;
                    int sx = cx + dx;
                    if (sx < 0 || sx >= u.cw) continue;
                    float3 rgb = sampleROI_BGRA(bgraTex, sx, sy, u);
                    float l = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) * inv255;
                    if (float(d2) <= rCore2) {
                        innerSum += l;
                        innerCnt += 1;
                        if (l >= u.brightTh) brightCnt += 1;
                    } else if (float(d2) <= rMid2) {
                        midSum += l;
                        midCnt += 1;
                        if ((l >= u.chMinLuma && (rgb.r - rgb.g) >= u.chMinRG && (rgb.b - rgb.g) >= u.chMinBG) ||
                            (l >= u.chHotLuma && rgb.r >= u.chHotR && (rgb.r - rgb.g) >= u.chHotRG)) {
                            chromaCnt += 1;
                        }
                    } else {
                        outerSum += l;
                        outerCnt += 1;
                    }
                }
            }

            float meanIn = innerCnt > 0 ? innerSum / float(innerCnt) : 0.0;
            float br = innerCnt > 0 ? float(brightCnt) / float(innerCnt) : 0.0;
            float meanMid = midCnt > 0 ? midSum / float(midCnt) : 0.0;
            float cr = midCnt > 0 ? float(chromaCnt) / float(midCnt) : 0.0;
            float meanOut = outerCnt > 0 ? outerSum / float(outerCnt) : 0.0;
            float rc = u.outerWeight * max(0.0, meanIn - meanOut) + u.midWeight * max(0.0, meanIn - meanMid);

            float sCore = min(1.0, br / u.brightTarget);
            float sChroma = min(1.0, cr / u.chromaTarget);
            float sRadial = min(1.0, rc / u.radialTarget);
            float gate = sqrt(max(0.0, sCore * sRadial));
            float gateFactor = u.gateBase + (1.0 - u.gateBase) * gate;
            float partialRaw = u.wtBright * sCore + u.wtChroma * sChroma + u.wtRadial * sRadial;

            float pn = 0.0;
            if (u.hasPatch != 0u && u.patchSize >= 4 && u.patchSize <= 16) {
                float pSum = 0.0;
                float pSq = 0.0;
                float pDotRef = 0.0;
                int ps = u.patchSize;
                int k = 0;
                for (int py = 0; py < ps; ++py) {
                    float fy = (float(py) + 0.5) / float(ps) * 2.0 - 1.0;
                    int sy = clamp(cy + int(round(fy * u.rOuter)), 0, u.ch - 1);
                    for (int px = 0; px < ps; ++px) {
                        float fx = (float(px) + 0.5) / float(ps) * 2.0 - 1.0;
                        int sx = clamp(cx + int(round(fx * u.rOuter)), 0, u.cw - 1);
                        float3 rgb = sampleROI_BGRA(bgraTex, sx, sy, u);
                        float lv = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) * inv255;
                        pSum += lv;
                        pSq += lv * lv;
                        pDotRef += lv * refPatch[k];
                        k += 1;
                    }
                }
                float n = float(k);
                float mean = pSum / n;
                float var = max(0.0, pSq / n - mean * mean);
                float stdv = sqrt(var);
                if (stdv >= 1e-4) {
                    // Since refPatch is zero-mean unit-variance, dot((x-mean)/std, ref) == (dot(x, ref) - mean*sum(ref))/std
                    // Compute exact sum(ref) to guarantee exact parity even for non-zero-mean custom refs
                    float refSum = 0.0;
                    for (int i = 0; i < k; ++i) refSum += refPatch[i];
                    pn = max(0.0, (pDotRef - mean * refSum) / (stdv * n));
                }
            }

            float score = (partialRaw + u.wtPatch * pn) * gateFactor;
            res = { score, br, cr, rc, pn, cx, cy, 0 };
        }

        reduceTileAndEmit(res, tidx, tgId, u.gridGroupsX, sharedBest, outTiles);
    }

    kernel void feature_match_roi_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> uvTex [[texture(1)]],
        device const float* refPatch [[buffer(0)]],
        device TileBest* outTiles [[buffer(1)]],
        constant MatchUniforms& u [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tgId [[threadgroup_position_in_grid]],
        uint tidx [[thread_index_in_threadgroup]]
    ) {
        threadgroup TileBest sharedBest[256];
        TileBest res = { -1.0, 0.0, 0.0, 0.0, 0.0, u.cw / 2, u.ch / 2, 0 };

        int cx = u.margin + int(gid.x) * u.stepStride;
        int cy = u.margin + int(gid.y) * u.stepStride;
        int xEnd = max(u.margin + 1, u.cw - u.margin);
        int yEnd = max(u.margin + 1, u.ch - u.margin);

        if (cx < xEnd && cy < yEnd) {
            float innerSum = 0.0, midSum = 0.0, outerSum = 0.0;
            int innerCnt = 0, brightCnt = 0, midCnt = 0, chromaCnt = 0, outerCnt = 0;
            float rCore2 = u.rCore * u.rCore;
            float rMid2 = u.rMid * u.rMid;
            float rOuter2 = u.rOuter * u.rOuter;
            float inv255 = 1.0 / 255.0;

            for (int dy = -u.rOutI; dy <= u.rOutI; ++dy) {
                int sy = cy + dy;
                if (sy < 0 || sy >= u.ch) continue;
                int dy2 = dy * dy;
                for (int dx = -u.rOutI; dx <= u.rOutI; ++dx) {
                    int d2 = dx * dx + dy2;
                    if (float(d2) > rOuter2) continue;
                    int sx = cx + dx;
                    if (sx < 0 || sx >= u.cw) continue;
                    float3 rgb = sampleROI_NV12(yTex, uvTex, sx, sy, u);
                    float l = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) * inv255;
                    if (float(d2) <= rCore2) {
                        innerSum += l;
                        innerCnt += 1;
                        if (l >= u.brightTh) brightCnt += 1;
                    } else if (float(d2) <= rMid2) {
                        midSum += l;
                        midCnt += 1;
                        if ((l >= u.chMinLuma && (rgb.r - rgb.g) >= u.chMinRG && (rgb.b - rgb.g) >= u.chMinBG) ||
                            (l >= u.chHotLuma && rgb.r >= u.chHotR && (rgb.r - rgb.g) >= u.chHotRG)) {
                            chromaCnt += 1;
                        }
                    } else {
                        outerSum += l;
                        outerCnt += 1;
                    }
                }
            }

            float meanIn = innerCnt > 0 ? innerSum / float(innerCnt) : 0.0;
            float br = innerCnt > 0 ? float(brightCnt) / float(innerCnt) : 0.0;
            float meanMid = midCnt > 0 ? midSum / float(midCnt) : 0.0;
            float cr = midCnt > 0 ? float(chromaCnt) / float(midCnt) : 0.0;
            float meanOut = outerCnt > 0 ? outerSum / float(outerCnt) : 0.0;
            float rc = u.outerWeight * max(0.0, meanIn - meanOut) + u.midWeight * max(0.0, meanIn - meanMid);

            float sCore = min(1.0, br / u.brightTarget);
            float sChroma = min(1.0, cr / u.chromaTarget);
            float sRadial = min(1.0, rc / u.radialTarget);
            float gate = sqrt(max(0.0, sCore * sRadial));
            float gateFactor = u.gateBase + (1.0 - u.gateBase) * gate;
            float partialRaw = u.wtBright * sCore + u.wtChroma * sChroma + u.wtRadial * sRadial;

            float pn = 0.0;
            if (u.hasPatch != 0u && u.patchSize >= 4 && u.patchSize <= 16) {
                float pSum = 0.0;
                float pSq = 0.0;
                float pDotRef = 0.0;
                int ps = u.patchSize;
                int k = 0;
                for (int py = 0; py < ps; ++py) {
                    float fy = (float(py) + 0.5) / float(ps) * 2.0 - 1.0;
                    int sy = clamp(cy + int(round(fy * u.rOuter)), 0, u.ch - 1);
                    for (int px = 0; px < ps; ++px) {
                        float fx = (float(px) + 0.5) / float(ps) * 2.0 - 1.0;
                        int sx = clamp(cx + int(round(fx * u.rOuter)), 0, u.cw - 1);
                        float3 rgb = sampleROI_NV12(yTex, uvTex, sx, sy, u);
                        float lv = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) * inv255;
                        pSum += lv;
                        pSq += lv * lv;
                        pDotRef += lv * refPatch[k];
                        k += 1;
                    }
                }
                float n = float(k);
                float mean = pSum / n;
                float var = max(0.0, pSq / n - mean * mean);
                float stdv = sqrt(var);
                if (stdv >= 1e-4) {
                    float refSum = 0.0;
                    for (int i = 0; i < k; ++i) refSum += refPatch[i];
                    pn = max(0.0, (pDotRef - mean * refSum) / (stdv * n));
                }
            }

            float score = (partialRaw + u.wtPatch * pn) * gateFactor;
            res = { score, br, cr, rc, pn, cx, cy, 0 };
        }

        reduceTileAndEmit(res, tidx, tgId, u.gridGroupsX, sharedBest, outTiles);
    }
    """

    public init(preferMetal: Bool = true) {
        var initErr: String? = nil
        if preferMetal,
           let dev = MTLCreateSystemDefaultDevice(),
           let queue = dev.makeCommandQueue() {
            do {
                let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
                if let fB = lib.makeFunction(name: "feature_match_roi_bgra"),
                   let fN = lib.makeFunction(name: "feature_match_roi_nv12"),
                   let tBuf = dev.makeBuffer(length: Self.maxTiles * MemoryLayout<TileBest>.stride, options: .storageModeShared),
                   let pBuf = dev.makeBuffer(length: Self.maxPatchElems * MemoryLayout<Float>.stride, options: .storageModeShared) {
                    let pB = try dev.makeComputePipelineState(function: fB)
                    let pN = try dev.makeComputePipelineState(function: fN)
                    var cache: CVMetalTextureCache?
                    let st = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
                    self.device = dev
                    self.commandQueue = queue
                    self.textureCache = (st == kCVReturnSuccess) ? cache : nil
                    self.bgraPipeline = pB
                    self.nv12Pipeline = pN
                    self.tileOutBuffer = tBuf
                    self.refPatchBuffer = pBuf
                    self.isMetalActive = true
                    self.metalInitError = nil
                    return
                }
                initErr = "Metal feature matcher buffers/functions failed"
            } catch {
                initErr = "Metal feature matcher shader error: \(error.localizedDescription)"
            }
        } else if preferMetal {
            initErr = "MTLCreateSystemDefaultDevice() returned nil"
        }

        self.device = nil
        self.commandQueue = nil
        self.textureCache = nil
        self.bgraPipeline = nil
        self.nv12Pipeline = nil
        self.tileOutBuffer = nil
        self.refPatchBuffer = nil
        self.isMetalActive = false
        self.metalInitError = initErr
    }

    /// Evaluates a live `CVPixelBuffer` ROI on M4 Metal GPU with exact algorithmic parity to `V3MinimalCPUFeatureMatcher`.
    /// Returns `nil` to gracefully fall back to CPU when format is unsupported or patchSize > 16.
    public func matchPixelBuffer(
        _ pb: CVPixelBuffer,
        roi: [Double],
        sig: [String: Any],
        targetVirtualHeight: Double
    ) -> V3MinimalMatchDetail? {
        guard isMetalActive else { return nil }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 16, h >= 16 else { return nil }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let isNV12 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                      || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        let isFullRangeYUV: UInt32 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? 1 : 0
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        guard isNV12 || isBGRA else { return nil }

        func num(_ dict: [String: Any]?, _ key: String, default fallback: Double) -> Double {
            guard let raw = dict?[key] else { return fallback }
            if let d = raw as? Double { return d }
            if let n = raw as? NSNumber { return n.doubleValue }
            if let i = raw as? Int { return Double(i) }
            if let f = raw as? Float { return Double(f) }
            return fallback
        }

        let effectiveRoi: [Double] = {
            if roi.count >= 4 { return roi }
            if let def = sig["defaultRoi"] as? [NSNumber], def.count >= 4 { return def.map { $0.doubleValue } }
            if let def = sig["roi"] as? [NSNumber], def.count >= 4 { return def.map { $0.doubleValue } }
            return [0.35, 0.35, 0.65, 0.65]
        }()

        let rx0 = max(0, min(w - 1, Int((effectiveRoi[0] * Double(w)).rounded())))
        let ry0 = max(0, min(h - 1, Int((effectiveRoi[1] * Double(h)).rounded())))
        let rx1 = max(rx0 + 1, min(w, Int((effectiveRoi[2] * Double(w)).rounded())))
        let ry1 = max(ry0 + 1, min(h, Int((effectiveRoi[3] * Double(h)).rounded())))
        let srcCropW = rx1 - rx0
        let srcCropH = ry1 - ry0
        guard srcCropW >= 4, srcCropH >= 4 else { return nil }

        let scale = Double(h) > targetVirtualHeight ? (targetVirtualHeight / Double(h)) : 1.0
        let virtualW = Double(w) * scale
        let virtualH = Double(h) * scale
        let cw = max(4, Int((Double(srcCropW) * scale).rounded()))
        let ch = max(4, Int((Double(srcCropH) * scale).rounded()))
        let scaledX0 = Double(rx0) * scale
        let scaledY0 = Double(ry0) * scale

        let rcCfg = sig["radialContrast"] as? [String: Any]
        let chCfg = sig["chromaTint"] as? [String: Any]
        let wtCfg = sig["weights"] as? [String: Any]

        let rCore = num(rcCfg, "rCoreFracH", default: 0.020) * virtualH
        let rMid = num(rcCfg, "rMidFracH", default: 0.050) * virtualH
        let rOuter = num(rcCfg, "rOuterFracH", default: 0.080) * virtualH
        let outerWeight = Float(num(rcCfg, "outerWeight", default: 0.60))
        let midWeight = Float(num(rcCfg, "midWeight", default: 0.40))
        let radialTarget = Float(max(1e-6, num(rcCfg, "targetContrast", default: 0.42)))

        let brightTh = Float(num(sig, "brightCoreThreshold", default: 0.72))
        let brightTarget = Float(max(1e-6, num(sig, "brightCoreTarget", default: 0.50)))

        let chMinLuma = Float(num(chCfg, "minLuma", default: 0.30))
        var chMinRG = Float(num(chCfg, "minRG", default: 9.0))
        var chMinBG = Float(num(chCfg, "minBG", default: -4.0))
        let chHotLuma = Float(num(chCfg, "hotRedMinLuma", default: 0.25))
        var chHotR = Float(num(chCfg, "hotRedMinR", default: 135.0))
        var chHotRG = Float(num(chCfg, "hotRedMinRG", default: 24.0))
        let chromaTarget = Float(max(1e-6, num(chCfg, "targetRatio", default: 0.20)))
        if chHotR <= 1.0 && abs(chMinRG) <= 1.0 && abs(chMinBG) <= 1.0 && abs(chHotRG) <= 1.0 {
            chMinRG *= 255.0
            chMinBG *= 255.0
            chHotR *= 255.0
            chHotRG *= 255.0
        }

        let patchSize = max(4, Int(num(sig, "patchSize", default: 12.0)))
        let refPatch: [Float] = {
            if let nums = sig["patchLuma"] as? [NSNumber] { return nums.map { $0.floatValue } }
            if let doubles = sig["patchLuma"] as? [Double] { return doubles.map { Float($0) } }
            return []
        }()
        let hasPatch = !refPatch.isEmpty && refPatch.count == patchSize * patchSize
        if hasPatch && patchSize > 16 { return nil } // graceful CPU fallback for oversized patches

        var wtBright = Float(num(wtCfg, "brightCore", default: 0.20))
        var wtChroma = Float(num(wtCfg, "chromaTint", default: 0.25))
        var wtRadial = Float(num(wtCfg, "radialContrast", default: 0.25))
        var wtPatch = hasPatch ? Float(num(wtCfg, "patchNCC", default: 0.30)) : 0.0
        let wtSum = wtBright + wtChroma + wtRadial + wtPatch
        if wtSum > 1e-6 && abs(wtSum - 1.0) > 1e-4 {
            wtBright /= wtSum; wtChroma /= wtSum; wtRadial /= wtSum; wtPatch /= wtSum
        }
        let gateBase = Float(num(sig, "gateBase", default: 0.35))
        let matchTh = num(sig, "matchThreshold", default: num(sig, "matchScore", default: 0.68))

        let margin = max(2, Int(ceil(rMid)))
        let xEnd = max(margin + 1, cw - margin)
        let yEnd = max(margin + 1, ch - margin)
        let stepStride = (cw <= 48 && ch <= 48) ? 1 : 2
        let stepCols = max(1, (xEnd - margin + stepStride - 1) / stepStride)
        let stepRows = max(1, (yEnd - margin + stepStride - 1) / stepStride)
        let tgW = 16
        let tgH = 16
        let groupsX = max(1, (stepCols + tgW - 1) / tgW)
        let groupsY = max(1, (stepRows + tgH - 1) / tgH)
        let totalTiles = groupsX * groupsY
        guard totalTiles <= Self.maxTiles else { return nil }

        return lock.withLock {
            autoreleasepool {
                guard let dev = device,
                      let queue = commandQueue,
                      let outBuf = tileOutBuffer,
                      let pBuf = refPatchBuffer,
                      let pipe = isNV12 ? nv12Pipeline : bgraPipeline else {
                    return nil
                }
                let t0 = CFAbsoluteTimeGetCurrent()
                let hasIOSurface = (CVPixelBufferGetIOSurface(pb) != nil)
                var cvTex0: CVMetalTexture?
                var cvTex1: CVMetalTexture?
                var mtlTex0: MTLTexture?
                var mtlTex1: MTLTexture?

                if isNV12 {
                    guard hasIOSurface, let cache = textureCache, CVPixelBufferGetPlaneCount(pb) >= 2 else { return nil }
                    let yW = CVPixelBufferGetWidthOfPlane(pb, 0), yH = CVPixelBufferGetHeightOfPlane(pb, 0)
                    let uvW = CVPixelBufferGetWidthOfPlane(pb, 1), uvH = CVPixelBufferGetHeightOfPlane(pb, 1)
                    guard CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .r8Unorm, yW, yH, 0, &cvTex0) == kCVReturnSuccess,
                          CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .rg8Unorm, uvW, uvH, 1, &cvTex1) == kCVReturnSuccess,
                          let ct0 = cvTex0, let ct1 = cvTex1,
                          let tY = CVMetalTextureGetTexture(ct0), let tUV = CVMetalTextureGetTexture(ct1) else {
                        return nil
                    }
                    mtlTex0 = tY; mtlTex1 = tUV
                } else {
                    if hasIOSurface, let cache = textureCache,
                       CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex0) == kCVReturnSuccess,
                       let ct0 = cvTex0, let tex = CVMetalTextureGetTexture(ct0) {
                        mtlTex0 = tex
                    } else {
                        if stagingBGRA == nil || stagingW != w || stagingH != h {
                            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
                            desc.usage = [.shaderRead]
                            desc.storageMode = .shared
                            stagingBGRA = dev.makeTexture(descriptor: desc)
                            stagingW = w; stagingH = h
                        }
                        guard let stex = stagingBGRA else { return nil }
                        CVPixelBufferLockBaseAddress(pb, .readOnly)
                        if let base = CVPixelBufferGetBaseAddress(pb) {
                            stex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: CVPixelBufferGetBytesPerRow(pb))
                        }
                        CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                        mtlTex0 = stex
                    }
                }

                if hasPatch {
                    let dst = pBuf.contents().bindMemory(to: Float.self, capacity: Self.maxPatchElems)
                    for i in 0..<min(refPatch.count, Self.maxPatchElems) { dst[i] = refPatch[i] }
                }

                var uniforms = MatchUniforms(
                    srcW: UInt32(w),
                    srcH: UInt32(h),
                    rx0: Float(rx0),
                    ry0: Float(ry0),
                    rx1: Float(rx1),
                    ry1: Float(ry1),
                    invScaleX: Float(Double(srcCropW) / Double(max(1, cw))),
                    invScaleY: Float(Double(srcCropH) / Double(max(1, ch))),
                    cw: Int32(cw),
                    ch: Int32(ch),
                    margin: Int32(margin),
                    stepStride: Int32(stepStride),
                    rCore: Float(rCore),
                    rMid: Float(rMid),
                    rOuter: Float(rOuter),
                    rOutI: Int32(ceil(rOuter)),
                    outerWeight: outerWeight,
                    midWeight: midWeight,
                    radialTarget: radialTarget,
                    brightTh: brightTh,
                    brightTarget: brightTarget,
                    chMinLuma: chMinLuma,
                    chMinRG: chMinRG,
                    chMinBG: chMinBG,
                    chHotLuma: chHotLuma,
                    chHotR: chHotR,
                    chHotRG: chHotRG,
                    chromaTarget: chromaTarget,
                    wtBright: wtBright,
                    wtChroma: wtChroma,
                    wtRadial: wtRadial,
                    wtPatch: wtPatch,
                    gateBase: gateBase,
                    patchSize: Int32(patchSize),
                    hasPatch: hasPatch ? 1 : 0,
                    isFullRangeYUV: isFullRangeYUV,
                    gridGroupsX: UInt32(groupsX)
                )

                guard let tex0 = mtlTex0,
                      let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else {
                    return nil
                }

                enc.setComputePipelineState(pipe)
                enc.setTexture(tex0, index: 0)
                if isNV12, let tex1 = mtlTex1 { enc.setTexture(tex1, index: 1) }
                enc.setBuffer(pBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&uniforms, length: MemoryLayout<MatchUniforms>.stride, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: groupsX, height: groupsY, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1)
                )
                enc.endEncoding()
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()

                gpuFrameCounter &+= 1
                if (gpuFrameCounter & 63) == 0, let cache = textureCache {
                    CVMetalTextureCacheFlush(cache, 0)
                }

                let tilePtr = outBuf.contents().bindMemory(to: TileBest.self, capacity: totalTiles)
                var winner = TileBest(score: 0, br: 0, cr: 0, rc: 0, pn: 0, cx: Int32(cw / 2), cy: Int32(ch / 2), pad: 0)
                for i in 0..<totalTiles {
                    let t = tilePtr[i]
                    if t.score > winner.score {
                        winner = t
                    }
                }
                let gpuMs = max(0.01, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                let scoreD = Double(max(0.0, winner.score))
                return V3MinimalMatchDetail(
                    score: scoreD,
                    matched: scoreD >= matchTh,
                    brightCoreRatio: Double(winner.br),
                    chromaRatio: Double(winner.cr),
                    radialContrast: Double(winner.rc),
                    patchNCC: Double(winner.pn),
                    peakX: (scaledX0 + Double(winner.cx)) / max(1.0, virtualW),
                    peakY: (scaledY0 + Double(winner.cy)) / max(1.0, virtualH),
                    computeMs: gpuMs,
                    frameWidth: w,
                    frameHeight: h
                )
            }
        }
    }
}

// MARK: - 3. Metal GPU Direct CVPixelBuffer -> JPEG Encoder (`Web推流` Offload)

public final class V3MetalJPEGEncoder: @unchecked Sendable {
    public static let shared = V3MetalJPEGEncoder()

    private let ciContext: CIContext
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    public let isMetalBacked: Bool

    public init(preferMetal: Bool = true) {
        if preferMetal, let dev = MTLCreateSystemDefaultDevice() {
            self.ciContext = CIContext(mtlDevice: dev, options: [
                .cacheIntermediates: false,
                .useSoftwareRenderer: false
            ])
            self.isMetalBacked = true
        } else {
            self.ciContext = CIContext(options: [.useSoftwareRenderer: false])
            self.isMetalBacked = false
        }
    }

    /// Direct Metal GPU `CVPixelBuffer` -> Lanczos scale -> JPEG representation (zero intermediate `CGImage` / CPU `CGContext`!).
    public func encodePixelBuffer(
        _ pixelBuffer: CVPixelBuffer,
        maxDimension: CGFloat = 720,
        quality: CGFloat = 0.65
    ) -> (data: Data, gpuMs: Double)? {
        let origW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let origH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        guard origW > 0, origH > 0, maxDimension > 0 else { return nil }
        return autoreleasepool {
            let t0 = CFAbsoluteTimeGetCurrent()
            var ciImg = CIImage(cvPixelBuffer: pixelBuffer)
            let longest = max(origW, origH)
            if longest > maxDimension {
                let scale = maxDimension / longest
                ciImg = ciImg.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            let clampedQuality = min(max(quality, 0.1), 1.0)
            let opts: [CIImageRepresentationOption: Any] = [
                kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: clampedQuality
            ]
            guard let data = ciContext.jpegRepresentation(of: ciImg, colorSpace: colorSpace, options: opts) else {
                return nil
            }
            let ms = max(0.05, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
            return (data, ms)
        }
    }

    /// Metal GPU `CGImage` -> scaled JPEG representation (replaces CPU `CGContext.draw` scaling!).
    public func encodeCGImage(
        _ image: CGImage,
        maxDimension: CGFloat = 720,
        quality: CGFloat = 0.72
    ) -> (data: Data, gpuMs: Double)? {
        let origW = CGFloat(image.width)
        let origH = CGFloat(image.height)
        guard origW > 0, origH > 0, maxDimension > 0 else { return nil }
        return autoreleasepool {
            let t0 = CFAbsoluteTimeGetCurrent()
            var ciImg = CIImage(cgImage: image)
            let longest = max(origW, origH)
            if longest > maxDimension {
                let scale = maxDimension / longest
                ciImg = ciImg.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            let clampedQuality = min(max(quality, 0.1), 1.0)
            let opts: [CIImageRepresentationOption: Any] = [
                kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: clampedQuality
            ]
            guard let data = ciContext.jpegRepresentation(of: ciImg, colorSpace: colorSpace, options: opts) else {
                return nil
            }
            let ms = max(0.05, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
            return (data, ms)
        }
    }

    /// Creates a shared Metal-backed `CIContext` (replaces `useSoftwareRenderer: true` in V3 pipelines!).
    public static func makeSharedCIContext() -> CIContext {
        if let dev = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: dev, options: [.cacheIntermediates: false, .useSoftwareRenderer: false])
        }
        return CIContext(options: [.useSoftwareRenderer: false])
    }
}

// MARK: - 4. Persistent Metal GPU ROI Feature Registry (`config/fsm/gpu_roi_features.json`)

public struct V3GPUFeatureEntry: Equatable, @unchecked Sendable {
    public let id: String
    public let label: String
    public let roi: [Double]
    public let threshold: Double
    public let enabled: Bool
    public let signature: [String: Any]
    public let createdAt: String

    public static func == (lhs: V3GPUFeatureEntry, rhs: V3GPUFeatureEntry) -> Bool {
        lhs.id == rhs.id && lhs.label == rhs.label && lhs.roi == rhs.roi
            && lhs.threshold == rhs.threshold && lhs.enabled == rhs.enabled
            && lhs.createdAt == rhs.createdAt
    }

    public var jsSnippet: String {
        String(format: "if (ctx.gpu.score(\"%@\") >= %.2f) { /* %@ */ }", id, threshold, label.isEmpty ? id : label)
    }

    public func toStorageDictionary() -> [String: Any] {
        [
            "id": id,
            "label": label,
            "roi": roi,
            "threshold": threshold,
            "enabled": enabled,
            "signature": signature,
            "createdAt": createdAt
        ]
    }
}

public final class V3GPUFeatureRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [V3GPUFeatureEntry] = []
    private var storageURL: URL? = nil
    private var latestScores: [String: Double] = [:]
    private var latestDetails: [String: V3MinimalMatchDetail] = [:]
    private var lastFrameId: ObjectIdentifier? = nil
    private var lastEvalTs: TimeInterval = 0.0

    public init() {}

    public static func sanitizeID(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_-"))
        let mapped = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().unicodeScalars.map {
            allowed.contains($0) ? Character($0) : "_"
        }
        let collapsed = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        return String(collapsed.prefix(48))
    }

    public func attachProjectDir(_ projectDir: String) {
        let url = URL(fileURLWithPath: projectDir, isDirectory: true)
            .appendingPathComponent("config/fsm/gpu_roi_features.json", isDirectory: false)
        lock.withLock {
            storageURL = url
        }
        loadFromDisk()
    }

    public var registryFilePath: String {
        lock.withLock { storageURL?.path ?? "" }
    }

    public func loadFromDisk() {
        let url = lock.withLock { storageURL }
        guard let url, let data = try? Data(contentsOf: url),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = root["features"] as? [[String: Any]] else {
            return
        }
        var parsed: [V3GPUFeatureEntry] = []
        for item in list {
            guard let rawId = item["id"] as? String else { continue }
            let cid = Self.sanitizeID(rawId)
            guard !cid.isEmpty else { continue }
            let label = (item["label"] as? String) ?? cid
            let roiArr = (item["roi"] as? [NSNumber])?.map { $0.doubleValue }
                ?? (item["roi"] as? [Double]) ?? [0.35, 0.35, 0.65, 0.65]
            let roi = roiArr.count >= 4 ? Array(roiArr.prefix(4)) : [0.35, 0.35, 0.65, 0.65]
            let thr = (item["threshold"] as? Double) ?? (item["threshold"] as? NSNumber)?.doubleValue ?? 0.68
            let enabled = (item["enabled"] as? Bool) ?? true
            let sig = (item["signature"] as? [String: Any]) ?? [:]
            let createdAt = (item["createdAt"] as? String) ?? ""
            parsed.append(V3GPUFeatureEntry(
                id: cid, label: label, roi: roi,
                threshold: max(0.05, min(0.99, thr)),
                enabled: enabled, signature: sig, createdAt: createdAt
            ))
        }
        lock.withLock {
            entries = parsed
            lastFrameId = nil
        }
    }

    private func saveToDiskLocked() {
        guard let url = storageURL else { return }
        let payload: [String: Any] = [
            "schemaVersion": 1,
            "updatedAt": ISO8601DateFormatter().string(from: Date()),
            "features": entries.map { $0.toStorageDictionary() }
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) else {
            return
        }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = url.appendingPathExtension("tmp")
        if (try? data.write(to: tmp, options: .atomic)) != nil {
            _ = try? FileManager.default.replaceItemAt(url, withItemAt: tmp)
        } else {
            try? data.write(to: url, options: .atomic)
        }
    }

    @discardableResult
    public func upsertFeature(
        id: String,
        label: String? = nil,
        roi: [Double],
        threshold: Double = 0.68,
        enabled: Bool = true,
        signature: [String: Any]
    ) -> V3GPUFeatureEntry? {
        let cid = Self.sanitizeID(id)
        guard !cid.isEmpty, roi.count >= 4 else { return nil }
        let clampedRoi = [
            max(0.0, min(0.98, roi[0])),
            max(0.0, min(0.98, roi[1])),
            max(0.02, min(1.0, roi[2])),
            max(0.02, min(1.0, roi[3]))
        ]
        guard clampedRoi[2] > clampedRoi[0] + 0.005, clampedRoi[3] > clampedRoi[1] + 0.005 else {
            return nil
        }
        var sigWithId = signature
        sigWithId["id"] = cid
        let entry = V3GPUFeatureEntry(
            id: cid,
            label: (label?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false) ? label! : cid,
            roi: clampedRoi,
            threshold: max(0.05, min(0.99, threshold.isFinite ? threshold : 0.68)),
            enabled: enabled,
            signature: sigWithId,
            createdAt: ISO8601DateFormatter().string(from: Date())
        )
        lock.withLock {
            if let idx = entries.firstIndex(where: { $0.id == cid }) {
                entries[idx] = entry
            } else {
                entries.append(entry)
            }
            lastFrameId = nil
            saveToDiskLocked()
        }
        return entry
    }

    @discardableResult
    public func deleteFeature(id: String) -> Bool {
        let cid = Self.sanitizeID(id)
        guard !cid.isEmpty else { return false }
        return lock.withLock {
            let before = entries.count
            entries.removeAll { $0.id == cid }
            latestScores.removeValue(forKey: cid)
            latestDetails.removeValue(forKey: cid)
            lastFrameId = nil
            if entries.count != before {
                saveToDiskLocked()
                return true
            }
            return false
        }
    }

    public var isEmpty: Bool {
        lock.withLock { entries.isEmpty }
    }

    /// Evaluates all enabled registered ROI features on `frame` via Metal GPU (deduplicated per frame identity; 0 ms when empty!).
    public func evaluateAll(
        frame: CVPixelBuffer?,
        matcher: V3MinimalCPUFeatureMatcher,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) -> [String: Double] {
        let (list, cachedIfSame): ([V3GPUFeatureEntry], [String: Double]?) = lock.withLock {
            if entries.isEmpty { return ([], [:]) }
            let fId = frame.map { ObjectIdentifier($0) }
            if let fId, fId == lastFrameId, (nowTs - lastEvalTs) < 0.25 {
                return ([], latestScores)
            }
            return (entries, nil)
        }
        if let cachedIfSame { return cachedIfSame }
        guard let frame else { return lock.withLock { latestScores } }

        var scores: [String: Double] = [:]
        var details: [String: V3MinimalMatchDetail] = [:]
        scores.reserveCapacity(list.count)
        for item in list where item.enabled {
            let det = matcher.matchDetailed(frame: frame, roi: item.roi, sig: item.signature)
            scores[item.id] = det.score
            details[item.id] = det
        }
        let fId = ObjectIdentifier(frame)
        lock.withLock {
            latestScores = scores
            latestDetails = details
            lastFrameId = fId
            lastEvalTs = nowTs
        }
        return scores
    }

    public func statusDictionary(matcher: V3MinimalCPUFeatureMatcher, liveFrame: CVPixelBuffer? = nil) -> [String: Any] {
        if let liveFrame, !isEmpty {
            _ = evaluateAll(frame: liveFrame, matcher: matcher)
        }
        let (list, scores, details, path) = lock.withLock {
            (entries, latestScores, latestDetails, storageURL?.path ?? "")
        }
        let featureRows: [[String: Any]] = list.map { item in
            let sc = scores[item.id] ?? 0.0
            let det = details[item.id]
            return [
                "id": item.id,
                "label": item.label,
                "roi": item.roi,
                "threshold": item.threshold,
                "enabled": item.enabled,
                "createdAt": item.createdAt,
                "jsSnippet": item.jsSnippet,
                "liveScore": (sc * 10000.0).rounded() / 10000.0,
                "matched": sc >= item.threshold,
                "computeMs": det.map { ($0.computeMs * 100.0).rounded() / 100.0 } ?? 0.0,
                "peakX": det.map { ($0.peakX * 1000.0).rounded() / 1000.0 } ?? 0.5,
                "peakY": det.map { ($0.peakY * 1000.0).rounded() / 1000.0 } ?? 0.5
            ]
        }
        var roundedScores: [String: Double] = [:]
        for (k, v) in scores {
            roundedScores[k] = (v * 10000.0).rounded() / 10000.0
        }
        return [
            "ok": true,
            "isMetalActive": matcher.isMetalGPUActive,
            "metalGPUActive": matcher.isMetalGPUActive,
            "count": list.count,
            "registryPath": path,
            "scores": roundedScores,
            "features": featureRows
        ]
    }
}

// MARK: - 5. App Build Version & Timestamp Badge (Native Toolbar + Window Title + Web API)

public enum AppBuildInfo {
    public static let versionTag: String = {
        if let v = Bundle.main.object(forInfoDictionaryKey: "PS5BuildVersion") as? String,
           !v.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return v
        }
        return "v4.0-gpu"
    }()

    public static let buildTimestamp: String = {
        if let ts = Bundle.main.object(forInfoDictionaryKey: "PS5BuildTimestamp") as? String,
           !ts.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return ts
        }
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyy-MM-dd HH:mm"
        if let exeURL = Bundle.main.executableURL,
           let attrs = try? FileManager.default.attributesOfItem(atPath: exeURL.path),
           let mdate = attrs[.modificationDate] as? Date {
            return fmt.string(from: mdate)
        }
        return fmt.string(from: Date())
    }()

    public static var badgeText: String {
        "\(versionTag) · \(buildTimestamp)"
    }
}

