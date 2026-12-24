import Foundation
import CoreML
import CoreVideo

// Phase 1.5 獨立 M4 ANE 深度老師快取提取器
// 讀取 cache/frames_144x256_rgb.dat (N x 144 x 256 x 3 RGB uint8)
// 透過 DepthAnythingV2SmallF16.mlmodelc (518x392) 產出每幀 36x64 區域平均 + P5-P95 歸一化 [0, 1] Float32 深度圖！
// 輸出: cache/teacher_depth_36x64.f32 (N x 36 x 64 Float32)

func makeBGRA(width: Int, height: Int) -> CVPixelBuffer? {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [
        kCVPixelBufferCGImageCompatibilityKey as String: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
    ]
    CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    return pb
}

func writeRGBToBGRA(srcRGB: UnsafePointer<UInt8>, srcW: Int, srcH: Int, dstPB: CVPixelBuffer) {
    CVPixelBufferLockBaseAddress(dstPB, [])
    defer { CVPixelBufferUnlockBaseAddress(dstPB, []) }
    let dstW = CVPixelBufferGetWidth(dstPB)
    let dstH = CVPixelBufferGetHeight(dstPB)
    let dstStride = CVPixelBufferGetBytesPerRow(dstPB)
    guard let base = CVPixelBufferGetBaseAddress(dstPB)?.assumingMemoryBound(to: UInt8.self) else { return }
    for y in 0..<dstH {
        let sy = (y * srcH) / dstH
        let srcRow = srcRGB + sy * srcW * 3
        let dstRow = base + y * dstStride
        for x in 0..<dstW {
            let sx = (x * srcW) / dstW
            let sp = srcRow + sx * 3
            let dp = dstRow + x * 4
            dp[0] = sp[2]
            dp[1] = sp[1]
            dp[2] = sp[0]
            dp[3] = 255
        }
    }
}

func extractDownsampled36x64P5P95(from pb: CVPixelBuffer, out36x64: inout [Float], logFmtOnce: inout Bool) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let rowBytes = CVPixelBufferGetBytesPerRow(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return }

    if !logFmtOnce {
        logFmtOnce = true
        let f0 = Character(UnicodeScalar((fmt >> 24) & 0xFF) ?? "?")
        let f1 = Character(UnicodeScalar((fmt >> 16) & 0xFF) ?? "?")
        let f2 = Character(UnicodeScalar((fmt >> 8) & 0xFF) ?? "?")
        let f3 = Character(UnicodeScalar(fmt & 0xFF) ?? "?")
        print("[ane_depth_extract] Output depth PixelBuffer: \(w)x\(h), rowBytes=\(rowBytes), fmt=\(fmt) ('\(f0)\(f1)\(f2)\(f3)')")
        fflush(stdout)
    }

    let outH = 36
    let outW = 64
    // 區域平均降採樣至 36x64，避免最近鄰鋸齒雜訊
    for gy in 0..<outH {
        let y0 = (gy * h) / outH
        let y1 = max(y0 + 1, ((gy + 1) * h) / outH)
        for gx in 0..<outW {
            let x0 = (gx * w) / outW
            let x1 = max(x0 + 1, ((gx + 1) * w) / outW)
            var sum: Float = 0
            var cnt: Int = 0
            for y in stride(from: y0, to: y1, by: 2) {
                let rowPtr = base.advanced(by: y * rowBytes)
                for x in stride(from: x0, to: x1, by: 2) {
                    let val: Float
                    switch fmt {
                    case kCVPixelFormatType_OneComponent16Half:
                        val = Float(rowPtr.assumingMemoryBound(to: Float16.self)[x])
                    case kCVPixelFormatType_OneComponent32Float:
                        val = rowPtr.assumingMemoryBound(to: Float.self)[x]
                    case kCVPixelFormatType_OneComponent8:
                        val = Float(rowPtr.assumingMemoryBound(to: UInt8.self)[x]) / 255.0
                    case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB:
                        let p = rowPtr.assumingMemoryBound(to: UInt8.self) + x * 4
                        val = Float(p[1]) / 255.0
                    default:
                        val = Float(rowPtr.assumingMemoryBound(to: Float16.self)[x])
                    }
                    if val.isFinite {
                        sum += val
                        cnt += 1
                    }
                }
            }
            out36x64[gy * outW + gx] = cnt > 0 ? (sum / Float(cnt)) : 0.0
        }
    }

    // 嚴格 P5 - P95 歸一化至 [0, 1]
    var sorted = out36x64
    sorted.sort()
    let n = sorted.count
    let p5 = sorted[Int(Double(n - 1) * 0.05)]
    let p95 = sorted[Int(Double(n - 1) * 0.95)]
    let denom = max(Float(1e-5), p95 - p5)
    for k in 0..<n {
        let v = (out36x64[k] - p5) / denom
        out36x64[k] = min(1.0, max(0.0, v))
    }
}

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: ane_depth_extract <cache_dir> <models_dir> <n_frames>\n", stderr)
    exit(1)
}

let cacheDir = CommandLine.arguments[1]
let modelsDir = CommandLine.arguments[2]
let nFrames = Int(CommandLine.arguments[3]) ?? 0

let cfg = MLModelConfiguration()
cfg.computeUnits = .all
let depthURL = URL(fileURLWithPath: "\(modelsDir)/DepthAnythingV2SmallF16.mlmodelc")
print("[ane_depth_extract] Loading DepthAnythingV2SmallF16.mlmodelc on ANE...")
let depthModel = try MLModel(contentsOf: depthURL, configuration: cfg)

let srcPath = "\(cacheDir)/frames_144x256_rgb.dat"
let outPath = "\(cacheDir)/teacher_depth_36x64.f32"
FileManager.default.createFile(atPath: outPath, contents: nil)
guard let srcFH = FileHandle(forReadingAtPath: srcPath),
      let outFH = FileHandle(forWritingAtPath: outPath),
      let pbIn = makeBGRA(width: 518, height: 392) else {
    fputs("Failed to open files or allocate buffer\n", stderr)
    exit(1)
}

let frameBytes = 144 * 256 * 3
var out36x64 = [Float](repeating: 0, count: 36 * 64)
var logFmtOnce = false
let tStart = CFAbsoluteTimeGetCurrent()
var inferMsSum = 0.0

for i in 0..<nFrames {
    autoreleasepool {
        guard let data = try? srcFH.read(upToCount: frameBytes), data.count == frameBytes else { return }
        data.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            writeRGBToBGRA(srcRGB: ptr, srcW: 256, srcH: 144, dstPB: pbIn)
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        if let featIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pbIn)]),
           let out = try? depthModel.prediction(from: featIn),
           let pbOut = out.featureValue(for: "depth")?.imageBufferValue {
            inferMsSum += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            extractDownsampled36x64P5P95(from: pbOut, out36x64: &out36x64, logFmtOnce: &logFmtOnce)
        }
        out36x64.withUnsafeBytes { outFH.write(Data($0)) }

        if (i + 1) % 3000 == 0 || (i + 1) == nFrames {
            let el = CFAbsoluteTimeGetCurrent() - tStart
            print(String(format: "  [%5d/%5d] %.1f img/s | DepthAnythingV2 ANE=%.2fms (%.1fs)",
                         i + 1, nFrames, Double(i + 1) / max(0.001, el), inferMsSum / Double(i + 1), el))
            fflush(stdout)
        }
    }
}

try? outFH.close()
try? srcFH.close()
print(String(format: "[ane_depth_extract] DONE %d frames in %.1fs | avg DepthAnythingV2=%.2fms",
             nFrames, CFAbsoluteTimeGetCurrent() - tStart, inferMsSum / Double(max(1, nFrames))))
