import Foundation
import CoreML
import CoreVideo
import CoreImage
import Accelerate

// 獨立原生 M4 ANE 多老師特徵提取工具：
// 直接讀取 cache/frames_144x256_rgb.dat (N x 144 x 256 x 3 RGB uint8)
// 在 Apple Neural Engine (FP16) 上批次跑完：
//   1. mobileclip_s0_image.mlmodelc -> teacher_clip_512.f16 (N x 512 Float16)
//   2. yolo26n-sem-ade20k_fast64.mlmodelc -> teacher_sem_64x64.u8 (N x 64 x 64 UInt8, 已映射為 8 大類!)
// 用法: ./ane_teacher_cli <cache_dir> <models_dir> <n_frames>

@inline(__always)
func mapADE20KTo8Classes(_ cls: Int32) -> UInt8 {
    switch cls {
    case 2:
        return 1 // Sky (天空)
    case 3, 6, 11, 13, 52, 61:
        return 2 // Road / Sidewalk / Bridge / Ground
    case 20, 80, 83, 102, 116, 127:
        return 3 // Vehicle (Car / Truck / Bus / Van)
    case 0, 1, 25, 32, 42, 43, 48, 87, 93:
        return 4 // HardObstacle (Wall / Building / Fence / Pillar)
    case 4, 9, 16, 17, 29, 68, 72:
        return 5 // Vegetation (Tree / Grass / Palm)
    case 21, 26, 60, 109, 113, 128:
        return 6 // Water / Sea / River
    case 12:
        return 7 // Person (行人/角色)
    default:
        return 0 // Other
    }
}

func makeBGRA32Buffer(width: Int, height: Int) -> CVPixelBuffer? {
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

    // 簡易高效最近鄰/雙線性縮放 RGB -> BGRA (256x144 -> 256x256 / 512x512)
    for y in 0..<dstH {
        let sy = (y * srcH) / dstH
        let srcRow = srcRGB + sy * srcW * 3
        let dstRow = base + y * dstStride
        for x in 0..<dstW {
            let sx = (x * srcW) / dstW
            let sp = srcRow + sx * 3
            let dp = dstRow + x * 4
            dp[0] = sp[2] // B
            dp[1] = sp[1] // G
            dp[2] = sp[0] // R
            dp[3] = 255   // A
        }
    }
}

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: ane_teacher_cli <cache_dir> <models_dir> <n_frames>\n", stderr)
    exit(1)
}

let cacheDir = CommandLine.arguments[1]
let modelsDir = CommandLine.arguments[2]
let nFrames = Int(CommandLine.arguments[3]) ?? 0

let cfg = MLModelConfiguration()
cfg.computeUnits = .all

let clipURL = URL(fileURLWithPath: "\(modelsDir)/mobileclip_s0_image.mlmodelc")
let semURL = URL(fileURLWithPath: "\(modelsDir)/yolo26n-sem-ade20k_fast64.mlmodelc")

print("[ane_teacher_cli] Loading CoreML ANE teachers...")
let clipModel = try MLModel(contentsOf: clipURL, configuration: cfg)
let semModel = try MLModel(contentsOf: semURL, configuration: cfg)
print("[ane_teacher_cli] Loaded MobileCLIP-S0 & YOLO26n-Sem-ADE20K OK!")

let srcPath = "\(cacheDir)/frames_144x256_rgb.dat"
guard let srcFH = FileHandle(forReadingAtPath: srcPath) else {
    fputs("Failed to open \(srcPath)\n", stderr)
    exit(1)
}

let clipOutPath = "\(cacheDir)/teacher_clip_512.f32"
let semOutPath = "\(cacheDir)/teacher_sem_64x64.u8"
FileManager.default.createFile(atPath: clipOutPath, contents: nil)
FileManager.default.createFile(atPath: semOutPath, contents: nil)
guard let clipFH = FileHandle(forWritingAtPath: clipOutPath),
      let semFH = FileHandle(forWritingAtPath: semOutPath) else {
    fputs("Failed to open output files\n", stderr)
    exit(1)
}

guard let pb256 = makeBGRA32Buffer(width: 256, height: 256),
      let pb512 = makeBGRA32Buffer(width: 512, height: 512) else {
    fputs("Failed to allocate CVPixelBuffers\n", stderr)
    exit(1)
}

let frameBytes = 144 * 256 * 3
var clipVec = [Float](repeating: 0, count: 512)
var semMap = [UInt8](repeating: 0, count: 64 * 64)
let tStart = CFAbsoluteTimeGetCurrent()
var clipMsSum = 0.0
var semMsSum = 0.0

for i in 0..<nFrames {
    autoreleasepool {
        guard let data = try? srcFH.read(upToCount: frameBytes), data.count == frameBytes else {
            return
        }
        data.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            writeRGBToBGRA(srcRGB: ptr, srcW: 256, srcH: 144, dstPB: pb256)
            writeRGBToBGRA(srcRGB: ptr, srcW: 256, srcH: 144, dstPB: pb512)
        }

        // 1. MobileCLIP-S0 Image Embedding
        let t0 = CFAbsoluteTimeGetCurrent()
        if let featIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pb256)]),
           let out = try? clipModel.prediction(from: featIn),
           let arr = out.featureValue(for: "final_emb_1")?.multiArrayValue {
            var normSq: Float = 0
            if arr.dataType == .float32 {
                let p = arr.dataPointer.assumingMemoryBound(to: Float.self)
                for k in 0..<512 {
                    let v = p[k]
                    clipVec[k] = v
                    normSq += v * v
                }
            } else {
                for k in 0..<512 {
                    let v = arr[k].floatValue
                    clipVec[k] = v
                    normSq += v * v
                }
            }
            let inv = 1.0 / max(1e-6, sqrt(normSq))
            for k in 0..<512 { clipVec[k] *= inv }
        }
        clipMsSum += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        // 2. ADE20K 64x64 Semantic Segmentation -> 8 classes
        let t1 = CFAbsoluteTimeGetCurrent()
        if let featIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pb512)]),
           let out = try? semModel.prediction(from: featIn),
           let arr = out.featureValue(for: "class_map")?.multiArrayValue {
            if arr.dataType == .int32 {
                let p = arr.dataPointer.assumingMemoryBound(to: Int32.self)
                for k in 0..<(64 * 64) {
                    semMap[k] = mapADE20KTo8Classes(p[k])
                }
            } else {
                for k in 0..<(64 * 64) {
                    semMap[k] = mapADE20KTo8Classes(arr[k].int32Value)
                }
            }
        }
        semMsSum += (CFAbsoluteTimeGetCurrent() - t1) * 1000.0

        clipVec.withUnsafeBytes { clipFH.write(Data($0)) }
        semMap.withUnsafeBytes { semFH.write(Data($0)) }

        if (i + 1) % 2000 == 0 || (i + 1) == nFrames {
            let el = CFAbsoluteTimeGetCurrent() - tStart
            let fps = Double(i + 1) / max(0.001, el)
            print(String(format: "  [%5d/%5d] %.1f img/s | MobileCLIP=%.2fms | SemSeg=%.2fms (%.1fs)",
                         i + 1, nFrames, fps, clipMsSum / Double(i + 1), semMsSum / Double(i + 1), el))
            fflush(stdout)
        }
    }
}

try? clipFH.close()
try? semFH.close()
try? srcFH.close()
let totalEl = CFAbsoluteTimeGetCurrent() - tStart
print(String(format: "[ane_teacher_cli] DONE %d frames in %.1fs | avg CLIP=%.2fms, SemSeg=%.2fms",
             nFrames, totalEl, clipMsSum / Double(max(1, nFrames)), semMsSum / Double(max(1, nFrames))))
