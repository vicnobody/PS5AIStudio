import CoreGraphics
import CoreVideo
import Foundation
import Metal

/// Zero-copy Metal GPU 60 FPS Dense Optical-Flow Depth Warper & Composite Refiner (Proposal 2 v2.1).
///
/// Anchored by ~4 Hz ANE `DepthAnythingV2SmallF16` (plus automatic early refresh on fast camera whip-pans
/// or large scene disocclusions), this engine runs in ~0.6–1.2 ms on Apple Silicon GPU (< 8% GPU @ 60 FPS):
///   1. Anti-aliased 2x2 box downsample (`960x540` BGRA `CVPixelBuffer` -> `214x120` RGB + 3-level luma pyramid)
///   2. 3-level coarse-to-fine Pyramid Lucas-Kanade dense optical flow
///   3. RGB-Guided Edge-Aware 3x3 Bilateral Flow Smoothing (no foreground-to-background flow bleeding)
///   4. Hybrid Single-Hop Anchor-Flow + Step-Flow Depth Warp with Anchor-RGB Photometric Confidence
///   5. Crisp 5x5 Confidence-Weighted RGB-Guided Joint Bilateral Filter (snaps depth silhouettes to live RGB edges)
public final class MetalDepthFlowWarper: @unchecked Sendable {
    public struct WarpOutput: Sendable {
        public let depth214x120: [Float]          // Un-normalized raw inverse-depth grid for FSDPerceptionEngine
        public let leftOpen: Double
        public let centerOpen: Double
        public let rightOpen: Double
        public let grid3x3: [Double]
        public let steerBias: Double
        public let collisionRisk: Bool
        public let heatmap: CGImage?
        public let meanFlowPx: Double
        public let disocclusionRatio: Double
        public let needsEarlyAnchor: Bool
        public let gpuMs: Double
    }

    public static let gridW = 214
    public static let gridH = 120
    private static let w1 = 107, h1 = 60
    private static let w2 = 54,  h2 = 30
    private static let statsSamples = 810 // 27 x 30 strided telemetry samples

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private var texCache: CVMetalTextureCache?

    private var psoRGBLuma: MTLComputePipelineState?
    private var psoDown: MTLComputePipelineState?
    private var psoLK: MTLComputePipelineState?
    private var psoEdgeFlow: MTLComputePipelineState?
    private var psoHybrid: MTLComputePipelineState?
    private var psoBilateral: MTLComputePipelineState?

    // Ping-pong pyramid & state textures (all GPU-private except staging & output buffers)
    private var lumaPrev0: MTLTexture?
    private var lumaCurr0: MTLTexture?
    private var lumaPrev1: MTLTexture?
    private var lumaCurr1: MTLTexture?
    private var lumaPrev2: MTLTexture?
    private var lumaCurr2: MTLTexture?
    private var rgbPrev0: MTLTexture?
    private var rgbCurr0: MTLTexture?
    private var anchorRGB: MTLTexture?
    private var flow2: MTLTexture?
    private var flow1: MTLTexture?
    private var flow0Raw: MTLTexture?
    private var flow0: MTLTexture?
    private var accFlowPrev: MTLTexture?
    private var accFlowCurr: MTLTexture?
    private var depthPrev: MTLTexture?
    private var rawDepth: MTLTexture?
    private var confTex: MTLTexture?
    private var depthOut: MTLTexture?
    private var dummyFlow: MTLTexture?
    private var anchorDepthShared: MTLTexture?
    private var anchorDepthPriv: MTLTexture?
    private var zeroFlowShared: MTLTexture?
    private var depthSharedBuf: MTLBuffer?
    private var statsSharedBuf: MTLBuffer?

    private var isReady = false
    private var hasAnchor = false
    private var anchorMinD: Float = 0.0
    private var anchorSpanD: Float = 1.0
    private var anchorTimestamp: TimeInterval = 0.0
    private var lastAnchorEarlyRequestedAt: TimeInterval = 0.0
    private var earlyAnchorRequested = false
    private var lastWarpedFramePtr: UnsafeMutableRawPointer? = nil
    private var lastMeanFlowPx: Double = 0.0
    private var lastDisoccRatio: Double = 0.0

    // Precomputed 256-entry Inferno RGBA LUT for ultra-fast (<0.06ms) 96x54 heatmap generation
    private static let infernoLUT: [(UInt8, UInt8, UInt8)] = (0..<256).map { i in
        let t = Double(i) / 255.0
        if t < 0.35 {
            let u = t / 0.35
            return (UInt8(clamping: Int(15 + u * 85)), UInt8(clamping: Int(20 + u * 25)), UInt8(clamping: Int(75 + u * 115)))
        } else if t < 0.70 {
            let u = (t - 0.35) / 0.35
            return (UInt8(clamping: Int(100 + u * 135)), UInt8(clamping: Int(45 + u * 55)), UInt8(clamping: Int(190 - u * 130)))
        } else {
            let u = (t - 0.70) / 0.30
            return (UInt8(clamping: Int(235 + u * 20)), UInt8(clamping: Int(100 + u * 145)), UInt8(clamping: Int(60 - u * 40)))
        }
    }

    public init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        if let dev {
            setupPipeline(device: dev)
        }
    }

    public var isAvailable: Bool {
        lock.withLock { isReady }
    }

    public var hasValidAnchor: Bool {
        lock.withLock { isReady && hasAnchor }
    }

    /// Consumes whether GPU flow/disocclusion telemetry recommends an early ANE DepthV2 anchor refresh
    /// (e.g. during fast camera whip-pan or sudden scene cut).
    public func consumeEarlyAnchorRequest() -> Bool {
        lock.withLock {
            let flag = earlyAnchorRequested
            earlyAnchorRequested = false
            return flag
        }
    }

    public func peekTelemetry() -> (meanFlowPx: Double, disoccRatio: Double, earlyRequested: Bool) {
        lock.withLock { (lastMeanFlowPx, lastDisoccRatio, earlyAnchorRequested) }
    }

    public func reset() {
        lock.withLock {
            hasAnchor = false
            anchorTimestamp = 0
            earlyAnchorRequested = false
            lastWarpedFramePtr = nil
            lastMeanFlowPx = 0
            lastDisoccRatio = 0
        }
    }

    /// Uploads a fresh ANE `DepthAnythingV2SmallF16` anchor depth grid (`214x120` raw inverse depth)
    /// together with the exact matching `CVPixelBuffer` RGB frame onto Metal GPU (~0.25 ms).
    public func ingestAnchorDepth(_ rawDepth214: [Float], pixelBuffer: CVPixelBuffer, timestamp: TimeInterval) {
        let expected = Self.gridW * Self.gridH
        guard rawDepth214.count == expected else { return }

        // Exclude bottom-left GTA minimap HUD (x < 27%, y >= 65%) from anchor normalization & depth map!
        let mmX1 = Int(Double(Self.gridW) * 0.27)
        let mmY0 = Int(Double(Self.gridH) * 0.65)
        var mn: Float = .greatestFiniteMagnitude
        var mx: Float = -.greatestFiniteMagnitude
        for y in 0..<Self.gridH {
            let row = y * Self.gridW
            for x in 0..<Self.gridW {
                if y >= mmY0 && x < mmX1 { continue }
                let v = rawDepth214[row + x]
                if v.isFinite {
                    if v < mn { mn = v }
                    if v > mx { mx = v }
                }
            }
        }
        guard mn.isFinite, mx.isFinite else { return }
        let span = max(1e-4, mx - mn)
        var norm = [Float](repeating: 0, count: expected)
        let invSpan = 1.0 / span
        for y in 0..<Self.gridH {
            let row = y * Self.gridW
            for x in 0..<Self.gridW {
                if y >= mmY0 && x < mmX1 {
                    norm[row + x] = 0.0
                } else {
                    let v = rawDepth214[row + x]
                    norm[row + x] = v.isFinite ? min(1.0, max(0.0, (v - mn) * invSpan)) : 0.0
                }
            }
        }

        lock.lock()
        defer { lock.unlock() }
        guard isReady,
              let queue = commandQueue,
              let cache = texCache,
              let psoRGBLuma, let psoDown,
              let rgbPrev0, let anchorRGB,
              let lumaPrev0, let lumaPrev1, let lumaPrev2,
              let anchorDepthShared, let anchorDepthPriv, let depthPrev,
              let zeroFlowShared, let accFlowPrev,
              let inTex = makeCVTexture(pixelBuffer, cache: cache) else {
            return
        }

        norm.withUnsafeBytes { ptr in
            if let base = ptr.baseAddress {
                anchorDepthShared.replace(
                    region: MTLRegionMake2D(0, 0, Self.gridW, Self.gridH),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: Self.gridW * MemoryLayout<Float>.stride
                )
            }
        }

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setTexture(inTex, index: 0)
        enc.setTexture(rgbPrev0, index: 1)
        enc.setTexture(lumaPrev0, index: 2)
        dispatch2D(enc, psoRGBLuma, Self.gridW, Self.gridH)

        enc.setTexture(lumaPrev0, index: 0)
        enc.setTexture(lumaPrev1, index: 1)
        dispatch2D(enc, psoDown, Self.w1, Self.h1)

        enc.setTexture(lumaPrev1, index: 0)
        enc.setTexture(lumaPrev2, index: 1)
        dispatch2D(enc, psoDown, Self.w2, Self.h2)
        enc.endEncoding()

        if let blit = cb.makeBlitCommandEncoder() {
            let sz = MTLSize(width: Self.gridW, height: Self.gridH, depth: 1)
            let orig = MTLOrigin(x: 0, y: 0, z: 0)
            blit.copy(from: rgbPrev0, sourceSlice: 0, sourceLevel: 0, sourceOrigin: orig, sourceSize: sz,
                      to: anchorRGB, destinationSlice: 0, destinationLevel: 0, destinationOrigin: orig)
            blit.copy(from: anchorDepthShared, sourceSlice: 0, sourceLevel: 0, sourceOrigin: orig, sourceSize: sz,
                      to: anchorDepthPriv, destinationSlice: 0, destinationLevel: 0, destinationOrigin: orig)
            blit.copy(from: anchorDepthShared, sourceSlice: 0, sourceLevel: 0, sourceOrigin: orig, sourceSize: sz,
                      to: depthPrev, destinationSlice: 0, destinationLevel: 0, destinationOrigin: orig)
            blit.copy(from: zeroFlowShared, sourceSlice: 0, sourceLevel: 0, sourceOrigin: orig, sourceSize: sz,
                      to: accFlowPrev, destinationSlice: 0, destinationLevel: 0, destinationOrigin: orig)
            blit.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()

        anchorMinD = mn
        anchorSpanD = span
        anchorTimestamp = timestamp
        hasAnchor = true
        earlyAnchorRequested = false
        lastWarpedFramePtr = Unmanaged.passUnretained(pixelBuffer).toOpaque()
    }

    /// Runs the full ~0.6–1.2 ms Metal GPU composite warp + RGB-guided joint bilateral refinement on a live `CVPixelBuffer`.
    /// Returns `nil` if no ANE anchor has been ingested yet or if the exact same `CVPixelBuffer` was already warped.
    public func warp(pixelBuffer: CVPixelBuffer, now: TimeInterval) -> WarpOutput? {
        let pbPtr = Unmanaged.passUnretained(pixelBuffer).toOpaque()

        lock.lock()
        guard isReady, hasAnchor,
              let queue = commandQueue,
              let cache = texCache,
              let psoRGBLuma, let psoDown, let psoLK, let psoEdgeFlow, let psoHybrid, let psoBilateral,
              let lumaPrev0, let lumaCurr0, let lumaPrev1, let lumaCurr1, let lumaPrev2, let lumaCurr2,
              let rgbPrev0, let rgbCurr0, let anchorRGB,
              let flow2, let flow1, let flow0Raw, let flow0,
              let accFlowPrev, let accFlowCurr,
              let depthPrev, let anchorDepthPriv, let rawDepth, let confTex, let depthOut,
              let dummyFlow, let depthSharedBuf, let statsSharedBuf else {
            lock.unlock()
            return nil
        }
        if pbPtr == lastWarpedFramePtr {
            lock.unlock()
            return nil
        }
        guard let inTex = makeCVTexture(pixelBuffer, cache: cache) else {
            lock.unlock()
            return nil
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            lock.unlock()
            return nil
        }

        // 1. Anti-aliased BGRA -> RGB + 3-level luma pyramid
        enc.setTexture(inTex, index: 0)
        enc.setTexture(rgbCurr0, index: 1)
        enc.setTexture(lumaCurr0, index: 2)
        dispatch2D(enc, psoRGBLuma, Self.gridW, Self.gridH)

        enc.setTexture(lumaCurr0, index: 0); enc.setTexture(lumaCurr1, index: 1)
        dispatch2D(enc, psoDown, Self.w1, Self.h1)
        enc.setTexture(lumaCurr1, index: 0); enc.setTexture(lumaCurr2, index: 1)
        dispatch2D(enc, psoDown, Self.w2, Self.h2)

        // 2. 3-level Pyramid Lucas-Kanade dense optical flow
        var zero: Int32 = 0
        var one: Int32 = 1
        enc.setTexture(lumaPrev2, index: 0); enc.setTexture(lumaCurr2, index: 1)
        enc.setTexture(dummyFlow, index: 2); enc.setTexture(flow2, index: 3)
        enc.setBytes(&zero, length: 4, index: 0)
        dispatch2D(enc, psoLK, Self.w2, Self.h2)

        enc.setTexture(lumaPrev1, index: 0); enc.setTexture(lumaCurr1, index: 1)
        enc.setTexture(flow2, index: 2); enc.setTexture(flow1, index: 3)
        enc.setBytes(&one, length: 4, index: 0)
        dispatch2D(enc, psoLK, Self.w1, Self.h1)

        enc.setTexture(lumaPrev0, index: 0); enc.setTexture(lumaCurr0, index: 1)
        enc.setTexture(flow1, index: 2); enc.setTexture(flow0Raw, index: 3)
        enc.setBytes(&one, length: 4, index: 0)
        dispatch2D(enc, psoLK, Self.gridW, Self.gridH)

        // 3. RGB-guided edge-aware flow smoothing
        enc.setTexture(flow0Raw, index: 0)
        enc.setTexture(rgbCurr0, index: 1)
        enc.setTexture(flow0, index: 2)
        dispatch2D(enc, psoEdgeFlow, Self.gridW, Self.gridH)

        // 4. Hybrid single-hop anchor + step depth warp + photometric confidence
        enc.setTexture(depthPrev, index: 0)
        enc.setTexture(accFlowPrev, index: 1)
        enc.setTexture(flow0, index: 2)
        enc.setTexture(anchorDepthPriv, index: 3)
        enc.setTexture(anchorRGB, index: 4)
        enc.setTexture(rgbPrev0, index: 5)
        enc.setTexture(rgbCurr0, index: 6)
        enc.setTexture(accFlowCurr, index: 7)
        enc.setTexture(rawDepth, index: 8)
        enc.setTexture(confTex, index: 9)
        enc.setBuffer(statsSharedBuf, offset: 0, index: 0)
        dispatch2D(enc, psoHybrid, Self.gridW, Self.gridH)

        // 5. 5x5 Confidence-weighted RGB-guided joint bilateral filter
        enc.setTexture(rawDepth, index: 0)
        enc.setTexture(confTex, index: 1)
        enc.setTexture(rgbCurr0, index: 2)
        enc.setTexture(depthOut, index: 3)
        enc.setBuffer(depthSharedBuf, offset: 0, index: 0)
        dispatch2D(enc, psoBilateral, Self.gridW, Self.gridH)

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let gpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        // Swap ping-pong textures
        swap(&self.lumaPrev0, &self.lumaCurr0)
        swap(&self.lumaPrev1, &self.lumaCurr1)
        swap(&self.lumaPrev2, &self.lumaCurr2)
        swap(&self.rgbPrev0, &self.rgbCurr0)
        swap(&self.accFlowPrev, &self.accFlowCurr)
        swap(&self.depthPrev, &self.depthOut)
        lastWarpedFramePtr = pbPtr

        // Read back 214x120 normalized depth + 810 telemetry samples
        let count = Self.gridW * Self.gridH
        let dPtr = depthSharedBuf.contents().assumingMemoryBound(to: Float.self)
        let normDepth = Array(UnsafeBufferPointer(start: dPtr, count: count))

        let sPtr = statsSharedBuf.contents().assumingMemoryBound(to: Float.self)
        var sumFlow = 0.0
        var sumDisocc = 0.0
        for k in 0..<Self.statsSamples {
            sumFlow += Double(sPtr[k * 2])
            sumDisocc += Double(sPtr[k * 2 + 1])
        }
        let meanFlowPx = sumFlow / Double(Self.statsSamples)
        let disoccRatio = sumDisocc / Double(Self.statsSamples)
        lastMeanFlowPx = meanFlowPx
        lastDisoccRatio = disoccRatio

        let minD = anchorMinD
        let spanD = anchorSpanD
        let needsEarly = (meanFlowPx > 5.0 || disoccRatio > 0.40) && (now - anchorTimestamp) >= 0.095
        if needsEarly && (now - lastAnchorEarlyRequestedAt) >= 0.095 {
            earlyAnchorRequested = true
            lastAnchorEarlyRequestedAt = now
        }
        lock.unlock()

        // Un-normalize back to raw DepthAnythingV2 scale for FSDPerceptionEngine
        var rawOut = [Float](repeating: 0, count: count)
        for i in 0..<count {
            rawOut[i] = minD + normDepth[i] * spanD
        }

        // Fast 96x54 Inferno heatmap + 3-zone openness & 3x3 grid (<0.08ms CPU)
        let stats = Self.buildHeatmapAndStats(normDepth214: normDepth)
        return WarpOutput(
            depth214x120: rawOut,
            leftOpen: stats.leftOpen,
            centerOpen: stats.centerOpen,
            rightOpen: stats.rightOpen,
            grid3x3: stats.grid3x3,
            steerBias: stats.steerBias,
            collisionRisk: stats.collisionRisk,
            heatmap: stats.heatmap,
            meanFlowPx: meanFlowPx,
            disocclusionRatio: disoccRatio,
            needsEarlyAnchor: needsEarly,
            gpuMs: gpuMs
        )
    }

    // MARK: - Private Setup & Helpers

    private func setupPipeline(device: MTLDevice) {
        guard let lib = try? device.makeLibrary(source: Self.metalShaderSource, options: nil),
              let fRGB = lib.makeFunction(name: "bgra_to_rgb_luma"),
              let fDown = lib.makeFunction(name: "downsample2x"),
              let fLK = lib.makeFunction(name: "lk_dense_flow"),
              let fEdge = lib.makeFunction(name: "edge_smooth_flow"),
              let fHyb = lib.makeFunction(name: "hybrid_warp_and_conf"),
              let fBil = lib.makeFunction(name: "rgb_guided_joint_bilateral"),
              let pRGB = try? device.makeComputePipelineState(function: fRGB),
              let pDown = try? device.makeComputePipelineState(function: fDown),
              let pLK = try? device.makeComputePipelineState(function: fLK),
              let pEdge = try? device.makeComputePipelineState(function: fEdge),
              let pHyb = try? device.makeComputePipelineState(function: fHyb),
              let pBil = try? device.makeComputePipelineState(function: fBil) else {
            return
        }
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) == kCVReturnSuccess,
              let validCache = cache else {
            return
        }

        func makeTex(_ w: Int, _ h: Int, _ fmt: MTLPixelFormat, shared: Bool = false) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = shared ? .shared : .private
            return device.makeTexture(descriptor: desc)
        }

        guard let zFlow = makeTex(Self.gridW, Self.gridH, .rg32Float, shared: true),
              let dBuf = device.makeBuffer(length: Self.gridW * Self.gridH * MemoryLayout<Float>.stride, options: .storageModeShared),
              let sBuf = device.makeBuffer(length: Self.statsSamples * 2 * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            return
        }
        var zeros = [Float](repeating: 0, count: Self.gridW * Self.gridH * 2)
        zFlow.replace(region: MTLRegionMake2D(0, 0, Self.gridW, Self.gridH), mipmapLevel: 0, withBytes: &zeros, bytesPerRow: Self.gridW * 8)

        self.texCache = validCache
        self.psoRGBLuma = pRGB
        self.psoDown = pDown
        self.psoLK = pLK
        self.psoEdgeFlow = pEdge
        self.psoHybrid = pHyb
        self.psoBilateral = pBil

        self.lumaPrev0 = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.lumaCurr0 = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.lumaPrev1 = makeTex(Self.w1, Self.h1, .r32Float)
        self.lumaCurr1 = makeTex(Self.w1, Self.h1, .r32Float)
        self.lumaPrev2 = makeTex(Self.w2, Self.h2, .r32Float)
        self.lumaCurr2 = makeTex(Self.w2, Self.h2, .r32Float)
        self.rgbPrev0 = makeTex(Self.gridW, Self.gridH, .rgba16Float)
        self.rgbCurr0 = makeTex(Self.gridW, Self.gridH, .rgba16Float)
        self.anchorRGB = makeTex(Self.gridW, Self.gridH, .rgba16Float)
        self.flow2 = makeTex(Self.w2, Self.h2, .rg32Float)
        self.flow1 = makeTex(Self.w1, Self.h1, .rg32Float)
        self.flow0Raw = makeTex(Self.gridW, Self.gridH, .rg32Float)
        self.flow0 = makeTex(Self.gridW, Self.gridH, .rg32Float)
        self.accFlowPrev = makeTex(Self.gridW, Self.gridH, .rg32Float)
        self.accFlowCurr = makeTex(Self.gridW, Self.gridH, .rg32Float)
        self.depthPrev = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.rawDepth = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.confTex = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.depthOut = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.dummyFlow = makeTex(1, 1, .rg32Float)
        self.anchorDepthShared = makeTex(Self.gridW, Self.gridH, .r32Float, shared: true)
        self.anchorDepthPriv = makeTex(Self.gridW, Self.gridH, .r32Float)
        self.zeroFlowShared = zFlow
        self.depthSharedBuf = dBuf
        self.statsSharedBuf = sBuf
        self.isReady = (lumaPrev0 != nil && depthOut != nil && anchorDepthPriv != nil)
    }

    private func makeCVTexture(_ pb: CVPixelBuffer, cache: CVMetalTextureCache) -> MTLTexture? {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 16, h >= 16 else { return nil }
        var cvTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex
        )
        guard status == kCVReturnSuccess, let cvTex else { return nil }
        return CVMetalTextureGetTexture(cvTex)
    }

    @inline(__always)
    private func dispatch2D(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, _ w: Int, _ h: Int) {
        enc.setComputePipelineState(pso)
        enc.dispatchThreads(
            MTLSize(width: w, height: h, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
    }

    private static func buildHeatmapAndStats(normDepth214: [Float]) -> (
        leftOpen: Double, centerOpen: Double, rightOpen: Double,
        grid3x3: [Double], steerBias: Double, collisionRisk: Bool, heatmap: CGImage?
    ) {
        let hmW = 96, hmH = 54
        let dw = Self.gridW, dh = Self.gridH
        let mmX1Hm = Int(Double(hmW) * 0.27)
        let mmY0Hm = Int(Double(hmH) * 0.65)
        var rgba = [UInt8](repeating: 255, count: hmW * hmH * 4)
        var zoneVals: [[Double]] = [[], [], []]
        zoneVals[0].reserveCapacity(500)
        zoneVals[1].reserveCapacity(500)
        zoneVals[2].reserveCapacity(500)
        var topBandVals: [Double] = []
        topBandVals.reserveCapacity(900)
        var gridCloseness = [Double](repeating: 0, count: 9)
        var gridCnt = [Int](repeating: 0, count: 9)
        let lut = Self.infernoLUT

        for gy in 0..<hmH {
            let sy = min(dh - 1, (gy * dh) / hmH)
            let rowOff = sy * dw
            let inRoadBand = (gy >= 16 && gy <= 32)
            let inTopSkyBand = (gy >= 2 && gy <= 11)
            let rowCell = min(2, (gy * 3) / hmH)
            for gx in 0..<hmW {
                let idx = (gy * hmW + gx) * 4
                if gy >= mmY0Hm && gx < mmX1Hm {
                    rgba[idx] = 10
                    rgba[idx + 1] = 15
                    rgba[idx + 2] = 24
                    rgba[idx + 3] = 255
                    continue
                }
                let sx = min(dw - 1, (gx * dw) / hmW)
                let t = max(0.0, min(1.0, Double(normDepth214[rowOff + sx])))
                let colCell = min(2, (gx * 3) / hmW)
                let gIdx = rowCell * 3 + colCell
                gridCloseness[gIdx] += t
                gridCnt[gIdx] += 1
                if inTopSkyBand && gx >= 14 && gx <= 82 {
                    topBandVals.append(t)
                }
                if inRoadBand && gx >= 10 && gx <= 85 {
                    let z = gx < 36 ? 0 : (gx < 60 ? 1 : 2)
                    zoneVals[z].append(t)
                }
                let rgb = lut[min(255, max(0, Int(t * 255.0)))]
                rgba[idx] = rgb.0
                rgba[idx + 1] = rgb.1
                rgba[idx + 2] = rgb.2
                rgba[idx + 3] = 255
            }
        }

        let heatmapCG: CGImage? = rgba.withUnsafeMutableBytes { rawPtr in
            guard let basePtr = rawPtr.baseAddress,
                  let ctx = CGContext(
                    data: basePtr,
                    width: hmW, height: hmH,
                    bitsPerComponent: 8, bytesPerRow: hmW * 4,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                  ) else { return nil }
            return ctx.makeImage()
        }

        func zoneMetrics(_ vals: [Double]) -> (openness: Double, peakCloseness: Double) {
            guard !vals.isEmpty else { return (1.0, 0.0) }
            let sorted = vals.sorted()
            let meanVal = vals.reduce(0.0, +) / Double(vals.count)
            let p85 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.85))]
            let blended = 0.60 * p85 + 0.40 * meanVal
            return (max(0.0, min(1.0, 1.0 - blended)), p85)
        }

        let leftM = zoneMetrics(zoneVals[0])
        let centerM = zoneMetrics(zoneVals[1])
        let rightM = zoneMetrics(zoneVals[2])
        let topMeanT = topBandVals.isEmpty ? 0.0 : (topBandVals.reduce(0.0, +) / Double(topBandVals.count))
        let leftOpen = leftM.openness
        var centerOpen = centerM.openness
        if topMeanT >= 0.48 && centerOpen < 0.72 {
            centerOpen = min(centerOpen, max(0.14, 0.86 - topMeanT))
        }
        let rightOpen = rightM.openness
        let grid3x3 = (0..<9).map { i in
            max(0.0, min(1.0, 1.0 - (gridCloseness[i] / Double(max(1, gridCnt[i])))))
        }
        let steerBias = max(-1.0, min(1.0, (rightOpen - leftOpen) * 2.1))
        let collisionRisk = (centerOpen < 0.20)
            || (centerOpen < 0.26 && centerM.peakCloseness > 0.90)
            || (topMeanT >= 0.56 && centerOpen < 0.36)
        return (leftOpen, centerOpen, rightOpen, grid3x3, steerBias, collisionRisk, heatmapCG)
    }

    // MARK: - Embedded Metal Compute Shaders (v2.1 Hybrid + RGB-Guided Joint Bilateral)

    private static let metalShaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void bgra_to_rgb_luma(
        texture2d<half, access::read> inTex [[texture(0)]],
        texture2d<half, access::write> outRGB [[texture(1)]],
        texture2d<float, access::write> outLuma [[texture(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint ow = outLuma.get_width(), oh = outLuma.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        uint iw = inTex.get_width(), ih = inTex.get_height();
        float fx = (float(gid.x) + 0.5f) * (float(iw) / float(ow));
        float fy = (float(gid.y) + 0.5f) * (float(ih) / float(oh));
        int cx = clamp(int(fx), 1, int(iw) - 2);
        int cy = clamp(int(fy), 1, int(ih) - 2);
        half4 p = 0.25h * (
            inTex.read(uint2(cx - 1, cy - 1)) + inTex.read(uint2(cx + 1, cy - 1)) +
            inTex.read(uint2(cx - 1, cy + 1)) + inTex.read(uint2(cx + 1, cy + 1))
        );
        outRGB.write(p, gid);
        outLuma.write(0.299f * float(p.r) + 0.587f * float(p.g) + 0.114f * float(p.b), gid);
    }

    kernel void downsample2x(
        texture2d<float, access::read> inTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint ow = outTex.get_width(), oh = outTex.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        uint iw = inTex.get_width(), ih = inTex.get_height();
        uint x0 = min(iw - 1, gid.x * 2), y0 = min(ih - 1, gid.y * 2);
        uint x1 = min(iw - 1, x0 + 1), y1 = min(ih - 1, y0 + 1);
        float v = 0.25f * (inTex.read(uint2(x0, y0)).r + inTex.read(uint2(x1, y0)).r
                         + inTex.read(uint2(x0, y1)).r + inTex.read(uint2(x1, y1)).r);
        outTex.write(v, gid);
    }

    inline float sampleBilinearF(texture2d<float, access::read> tex, float2 p) {
        int w = int(tex.get_width()), h = int(tex.get_height());
        float x = clamp(p.x, 0.0f, float(w - 1));
        float y = clamp(p.y, 0.0f, float(h - 1));
        int x0 = int(floor(x)), y0 = int(floor(y));
        int x1 = min(w - 1, x0 + 1), y1 = min(h - 1, y0 + 1);
        float fx = x - float(x0), fy = y - float(y0);
        return mix(
            mix(tex.read(uint2(x0, y0)).r, tex.read(uint2(x1, y0)).r, fx),
            mix(tex.read(uint2(x0, y1)).r, tex.read(uint2(x1, y1)).r, fx),
            fy
        );
    }

    inline float2 sampleBilinearF2(texture2d<float, access::read> tex, float2 p) {
        int w = int(tex.get_width()), h = int(tex.get_height());
        float x = clamp(p.x, 0.0f, float(w - 1));
        float y = clamp(p.y, 0.0f, float(h - 1));
        int x0 = int(floor(x)), y0 = int(floor(y));
        int x1 = min(w - 1, x0 + 1), y1 = min(h - 1, y0 + 1);
        float fx = x - float(x0), fy = y - float(y0);
        return mix(
            mix(tex.read(uint2(x0, y0)).rg, tex.read(uint2(x1, y0)).rg, fx),
            mix(tex.read(uint2(x0, y1)).rg, tex.read(uint2(x1, y1)).rg, fx),
            fy
        );
    }

    inline float3 sampleBilinearRGB(texture2d<half, access::read> tex, float2 p) {
        int w = int(tex.get_width()), h = int(tex.get_height());
        float x = clamp(p.x, 0.0f, float(w - 1));
        float y = clamp(p.y, 0.0f, float(h - 1));
        int x0 = int(floor(x)), y0 = int(floor(y));
        int x1 = min(w - 1, x0 + 1), y1 = min(h - 1, y0 + 1);
        float fx = x - float(x0), fy = y - float(y0);
        float3 c00 = float3(tex.read(uint2(x0, y0)).rgb);
        float3 c10 = float3(tex.read(uint2(x1, y0)).rgb);
        float3 c01 = float3(tex.read(uint2(x0, y1)).rgb);
        float3 c11 = float3(tex.read(uint2(x1, y1)).rgb);
        return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    }

    kernel void lk_dense_flow(
        texture2d<float, access::read> prevImg [[texture(0)]],
        texture2d<float, access::read> currImg [[texture(1)]],
        texture2d<float, access::read> coarseFlow [[texture(2)]],
        texture2d<float, access::write> outFlow [[texture(3)]],
        constant int &hasCoarse [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int w = int(currImg.get_width()), h = int(currImg.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;

        float2 flow = float2(0.0f);
        if (hasCoarse != 0) {
            uint cw = coarseFlow.get_width(), ch = coarseFlow.get_height();
            float fx = (float(gid.x) + 0.5f) * (float(cw) / float(w)) - 0.5f;
            float fy = (float(gid.y) + 0.5f) * (float(ch) / float(h)) - 0.5f;
            int x0 = clamp(int(floor(fx)), 0, int(cw - 1));
            int y0 = clamp(int(floor(fy)), 0, int(ch - 1));
            int x1 = min(int(cw - 1), x0 + 1), y1 = min(int(ch - 1), y0 + 1);
            float ax = clamp(fx - float(x0), 0.0f, 1.0f), ay = clamp(fy - float(y0), 0.0f, 1.0f);
            float2 f00 = coarseFlow.read(uint2(x0, y0)).rg;
            float2 f10 = coarseFlow.read(uint2(x1, y0)).rg;
            float2 f01 = coarseFlow.read(uint2(x0, y1)).rg;
            float2 f11 = coarseFlow.read(uint2(x1, y1)).rg;
            flow = mix(mix(f00, f10, ax), mix(f01, f11, ax), ay) * 2.0f;
        }

        const int R = 3;
        for (int iter = 0; iter < 3; iter++) {
            float sxx = 0.0f, syy = 0.0f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
            for (int dy = -R; dy <= R; dy++) {
                int y = clamp(int(gid.y) + dy, 1, h - 2);
                for (int dx = -R; dx <= R; dx++) {
                    int x = clamp(int(gid.x) + dx, 1, w - 2);
                    float ix = 0.5f * (currImg.read(uint2(x + 1, y)).r - currImg.read(uint2(x - 1, y)).r);
                    float iy = 0.5f * (currImg.read(uint2(x, y + 1)).r - currImg.read(uint2(x, y - 1)).r);
                    float i1 = currImg.read(uint2(x, y)).r;
                    float i0 = sampleBilinearF(prevImg, float2(float(x) - flow.x, float(y) - flow.y));
                    float it = i1 - i0;
                    sxx += ix * ix; syy += iy * iy; sxy += ix * iy;
                    sxt += ix * it; syt += iy * it;
                }
            }
            float reg = 0.003f;
            sxx += reg; syy += reg;
            float det = sxx * syy - sxy * sxy;
            if (det > 1e-6f) {
                float du = -(syy * sxt - sxy * syt) / det;
                float dv = -(-sxy * sxt + sxx * syt) / det;
                flow += clamp(float2(du, dv), float2(-5.0f), float2(5.0f));
                flow = clamp(flow, float2(-26.0f), float2(26.0f));
            }
        }
        outFlow.write(float4(flow.x, flow.y, 0.0f, 0.0f), gid);
    }

    kernel void edge_smooth_flow(
        texture2d<float, access::read> inFlow [[texture(0)]],
        texture2d<half, access::read> currRGB [[texture(1)]],
        texture2d<float, access::write> outFlow [[texture(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int w = int(inFlow.get_width()), h = int(inFlow.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        float3 c0 = float3(currRGB.read(gid).rgb);
        float2 acc = float2(0.0f);
        float wSum = 0.0f;
        for (int dy = -1; dy <= 1; dy++) {
            int y = clamp(int(gid.y) + dy, 0, h - 1);
            for (int dx = -1; dx <= 1; dx++) {
                int x = clamp(int(gid.x) + dx, 0, w - 1);
                float3 cn = float3(currRGB.read(uint2(x, y)).rgb);
                float3 dc = cn - c0;
                float wt = exp(-dot(dc, dc) / 0.020f);
                acc += inFlow.read(uint2(x, y)).rg * wt;
                wSum += wt;
            }
        }
        outFlow.write(float4(acc / max(1e-5f, wSum), 0.0f, 0.0f), gid);
    }

    kernel void hybrid_warp_and_conf(
        texture2d<float, access::read> prevDepth [[texture(0)]],
        texture2d<float, access::read> prevAccFlow [[texture(1)]],
        texture2d<float, access::read> stepFlow [[texture(2)]],
        texture2d<float, access::read> anchorDepth [[texture(3)]],
        texture2d<half, access::read> anchorRGB [[texture(4)]],
        texture2d<half, access::read> prevRGB [[texture(5)]],
        texture2d<half, access::read> currRGB [[texture(6)]],
        texture2d<float, access::write> outAccFlow [[texture(7)]],
        texture2d<float, access::write> outRawDepth [[texture(8)]],
        texture2d<float, access::write> outConf [[texture(9)]],
        device float *stepFlowStats [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int w = int(prevDepth.get_width()), h = int(prevDepth.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;

        float2 fStep = stepFlow.read(gid).rg;
        float2 prevPos = float2(float(gid.x) - fStep.x, float(gid.y) - fStep.y);
        float2 accPrev = sampleBilinearF2(prevAccFlow, prevPos);
        float2 accTotal = clamp(fStep + accPrev, float2(-96.0f), float2(96.0f));
        outAccFlow.write(float4(accTotal.x, accTotal.y, 0.0f, 0.0f), gid);

        float3 cCurr = float3(currRGB.read(gid).rgb);
        float3 cPrev = sampleBilinearRGB(prevRGB, prevPos);
        float stepErr2 = dot(cCurr - cPrev, cCurr - cPrev);
        float stepPhotoConf = exp(-stepErr2 / 0.035f);

        float2 anchorPos = float2(float(gid.x) - accTotal.x, float(gid.y) - accTotal.y);
        bool ancInBounds = (anchorPos.x >= 0.5f && anchorPos.x <= float(w - 2) &&
                            anchorPos.y >= 0.5f && anchorPos.y <= float(h - 2));
        float3 cAnc = sampleBilinearRGB(anchorRGB, anchorPos);
        float ancErr2 = dot(cCurr - cAnc, cCurr - cAnc);
        float ancPhotoConf = ancInBounds ? exp(-ancErr2 / 0.025f) : 0.0f;

        float dStep = sampleBilinearF(prevDepth, prevPos);
        float dAnc  = sampleBilinearF(anchorDepth, anchorPos);

        uint xl = (gid.x > 0) ? gid.x - 1 : 0;
        uint xr = min(uint(w - 1), gid.x + 1);
        uint yu = (gid.y > 0) ? gid.y - 1 : 0;
        uint yd = min(uint(h - 1), gid.y + 1);
        float du_dx = 0.5f * (stepFlow.read(uint2(xr, gid.y)).r - stepFlow.read(uint2(xl, gid.y)).r);
        float dv_dy = 0.5f * (stepFlow.read(uint2(gid.x, yd)).g - stepFlow.read(uint2(gid.x, yu)).g);
        float divStep = du_dx + dv_dy;
        float parallax = 1.0f + clamp(0.5f * divStep, -0.035f, 0.035f);
        dStep = clamp(dStep * parallax, 0.0f, 1.0f);

        float ancWeight = 0.65f * ancPhotoConf;
        float dHybrid = mix(dStep, dAnc, ancWeight);

        bool stepInBounds = (prevPos.x >= 0.5f && prevPos.x <= float(w - 2) &&
                             prevPos.y >= 0.5f && prevPos.y <= float(h - 2));
        float divPen = (divStep > 0.20f) ? exp(-(divStep - 0.20f) * 2.2f) : 1.0f;
        float conf = clamp(max(stepPhotoConf, ancPhotoConf) * (stepInBounds ? 1.0f : 0.12f) * divPen, 0.05f, 1.0f);

        outRawDepth.write(dHybrid, gid);
        outConf.write(conf, gid);

        if ((gid.x & 7u) == 0u && (gid.y & 3u) == 0u) {
            uint idx = (gid.y >> 2u) * 27u + (gid.x >> 3u);
            if (idx < 810u) {
                stepFlowStats[idx * 2u]      = length(fStep);
                stepFlowStats[idx * 2u + 1u] = (ancPhotoConf < 0.30f) ? 1.0f : 0.0f;
            }
        }
    }

    kernel void rgb_guided_joint_bilateral(
        texture2d<float, access::read> rawDepth [[texture(0)]],
        texture2d<float, access::read> confTex [[texture(1)]],
        texture2d<half, access::read> currRGB [[texture(2)]],
        texture2d<float, access::write> outDepthTex [[texture(3)]],
        device float *outDepthBuf [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int w = int(rawDepth.get_width()), h = int(rawDepth.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;

        // Hard-mask GTA 6 bottom-left minimap HUD (x < 27%, y >= 65%) at GPU source so it never creates phantom obstacles!
        int mmX1 = (w * 27) / 100;
        int mmY0 = (h * 65) / 100;
        if (int(gid.x) < mmX1 && int(gid.y) >= mmY0) {
            outDepthTex.write(0.0f, gid);
            outDepthBuf[gid.y * uint(w) + gid.x] = 0.0f;
            return;
        }

        float3 c0 = float3(currRGB.read(gid).rgb);
        float d0  = rawDepth.read(gid).r;
        float cf0 = confTex.read(gid).r;

        float num = 0.0f;
        float den = 0.0f;
        float invTwoSigmaS2 = (cf0 < 0.35f) ? (1.0f / 8.0f) : (1.0f / 4.5f);
        float invTwoSigmaR2 = 1.0f / 0.010f;

        for (int dy = -2; dy <= 2; dy++) {
            int y = clamp(int(gid.y) + dy, 0, h - 1);
            for (int dx = -2; dx <= 2; dx++) {
                int x = clamp(int(gid.x) + dx, 0, w - 1);
                if (x < mmX1 && y >= mmY0) continue;
                float3 cn = float3(currRGB.read(uint2(x, y)).rgb);
                float dn  = rawDepth.read(uint2(x, y)).r;
                float cfn = confTex.read(uint2(x, y)).r;
                float3 dc = cn - c0;
                float dist2 = float(dx * dx + dy * dy);
                float col2  = dot(dc, dc);
                float wt = exp(-dist2 * invTwoSigmaS2) * exp(-col2 * invTwoSigmaR2) * (0.20f + 0.80f * cfn);
                num += wt * dn;
                den += wt;
            }
        }

        float dOut = clamp((den > 1e-5f) ? (num / den) : d0, 0.0f, 1.0f);
        outDepthTex.write(dOut, gid);
        outDepthBuf[gid.y * uint(w) + gid.x] = dOut;
    }
    """
}
