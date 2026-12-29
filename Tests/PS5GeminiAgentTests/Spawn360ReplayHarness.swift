import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

/// Offline `< 5s` Replay Harness for `BEV V3.6` Standing `360°` Spawn-Point Verification (`#2167` / `#2173`):
/// Feeds `@v40-trainer`'s real PS5 720p `frames_10hz/index.json` + `frame_NNNN.jpg` straight through
/// REAL CoreML `VisionV31_ConvNeXtFemto_DepthV2` (ANE) + REAL Metal `BEV V3.6` (`64×112×8` + `96×96×8` World Surround),
/// emitting:
///   1. `bev_grids_v36_replay.jsonl` (100% compatible with `capture_and_verify_spawn_360.py --verify <dir> --replay-grids <jsonl>`)
///   2. `v36_3d_topdown.png` & `v36_3d_orbit.png` (Metal 3D Occupancy Voxel renders at exact `360°` loop closure)
///   3. `v36_replay_summary.json` (honest visual-gyro `cumulativeYawDeg` error vs true `360°`, `rearStaticCells`, `bevGpuMs P50/P95`)
///
/// Triggered via environment variable `SPAWN360_DIR=/path/to/spawn360_baseline` (or direct `@_cdecl("ps5_run_spawn360_replay")`).
final class Spawn360ReplayHarness: XCTestCase {

    private struct FrameEntry: Decodable {
        let frame: String
        let tSec: Double
        let rx: Double?
        let flowYawRate: Double?
        let egoSpeed: Double?
        let s1State: String?
    }

    private struct FramesIndex: Decodable {
        let fps: Double?
        let frames: [FrameEntry]
    }

    private struct BaselineLoopClosure: Decodable {
        let t0Sec: Double?
        let t360Sec: Double?
        let dt360Sec: Double?
        let trueYawRadPerSec: Double?
    }

    private struct BaselineMetrics: Decodable {
        let loopClosure: BaselineLoopClosure?
    }

    private static var repoRootURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func decodeJPEGToBGRA(_ url: URL) throws -> CVPixelBuffer {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "Spawn360Replay", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Failed to decode JPEG at \(url.path)"
            ])
        }
        let w = cgImage.width
        let h = cgImage.height
        var pbOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
        guard st == kCVReturnSuccess, let pb = pbOpt else {
            throw NSError(domain: "Spawn360Replay", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "CVPixelBufferCreate failed (\(st))"
            ])
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            throw NSError(domain: "Spawn360Replay", code: 3, userInfo: nil)
        }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: base, width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: bpr,
            space: colorSpace, bitmapInfo: bitmapInfo
        ) else {
            throw NSError(domain: "Spawn360Replay", code: 4, userInfo: nil)
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return pb
    }

    private static func loadVisionModel() throws -> (MLModel, String) {
        let fm = FileManager.default
        let candidates: [(URL, String)] = [
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto_DepthV2.mlmodelc", isDirectory: true), "dav2"),
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), "dav2"),
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), "v31_baseline")
        ]
        guard let found = candidates.first(where: { fm.fileExists(atPath: $0.0.path) }) else {
            throw XCTSkip("VisionV31_ConvNeXtFemto.mlmodelc not found under world_model/v33_trained/")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        return (try MLModel(contentsOf: found.0, configuration: cfg), found.1)
    }

    @discardableResult
    public static func runReplay(fixtureDirPath: String, outJsonlPath: String? = nil) throws -> [String: Any] {
        let tWall0 = CFAbsoluteTimeGetCurrent()
        let fixtureDir = URL(fileURLWithPath: fixtureDirPath, isDirectory: true)
        let framesDir = fixtureDir.appendingPathComponent("frames_10hz", isDirectory: true)
        let indexURL = framesDir.appendingPathComponent("index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path) else {
            throw NSError(domain: "Spawn360Replay", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "Missing frames_10hz/index.json in \(fixtureDir.path)"
            ])
        }

        let idxObj = try JSONDecoder().decode(FramesIndex.self, from: Data(contentsOf: indexURL))
        guard !idxObj.frames.isEmpty else {
            throw NSError(domain: "Spawn360Replay", code: 11, userInfo: [
                NSLocalizedDescriptionKey: "Empty frames array in \(indexURL.path)"
            ])
        }

        // Optional baseline `t0Sec` & `t360Sec` from `spawn360_audit_metrics.json` for exact loop-closure readout!
        let metricsURL = fixtureDir.appendingPathComponent("spawn360_audit_metrics.json")
        var t0Ref: Double = 0.90
        var t360Ref: Double = idxObj.frames.last?.tSec ?? 10.8
        var trueYawRpsRef: Double = 0.6357
        if FileManager.default.fileExists(atPath: metricsURL.path),
           let bm = try? JSONDecoder().decode(BaselineMetrics.self, from: Data(contentsOf: metricsURL)),
           let lc = bm.loopClosure {
            if let v = lc.t0Sec { t0Ref = v }
            if let v = lc.t360Sec { t360Ref = v }
            if let v = lc.trueYawRadPerSec { trueYawRpsRef = v }
        }
        let t180Ref = 0.5 * (t0Ref + t360Ref)

        let (visModel, depthTag) = try loadVisionModel()
        let prep = V3MetalVisionPreprocessor()
        let sensor = V3MetalBEVOccupancySensor()
        guard sensor.isMetalActive else {
            throw NSError(domain: "Spawn360Replay", code: 12, userInfo: [
                NSLocalizedDescriptionKey: "BEV V3.6 Metal init failed: \(sensor.metalInitError ?? "")"
            ])
        }

        let outPath = outJsonlPath ?? fixtureDir.appendingPathComponent("bev_grids_v36_replay.jsonl").path
        var jsonlLines: [String] = []
        jsonlLines.reserveCapacity(idxObj.frames.count)

        var wallGpuList: [Double] = []
        var kernelGpuList: [Double] = []
        var visYawSpinSamples: [Double] = []
        var yawAtT0: Double? = nil
        var yawAtT360: Double = 0.0
        var bestT360Err = Double.greatestFiniteMagnitude
        var frameAtT360: V3BEV25cmGridFrame = .empty
        var bestT180Err = Double.greatestFiniteMagnitude
        var snapAtT180: V3BEV25cmSnapshot = .empty

        let baseTs = 100.0
        var prevTSec = idxObj.frames[0].tSec - 0.10

        for (i, entry) in idxObj.frames.enumerated() {
            let dt = max(0.016, min(0.25, entry.tSec - prevTSec))
            prevTSec = entry.tSec
            let jpgURL = framesDir.appendingPathComponent(entry.frame)
            let pb = try decodeJPEGToBGRA(jpgURL)
            guard let prepRes = prep.preprocess(pixelBuffer: pb) else {
                throw NSError(domain: "Spawn360Replay", code: 13, userInfo: [
                    NSLocalizedDescriptionKey: "V3MetalVisionPreprocessor failed on \(entry.frame)"
                ])
            }
            let visIn = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(multiArray: prepRes.imgArray)
            ])
            let visOut = try visModel.prediction(from: visIn)
            let depthArr = visOut.featureValue(for: "depth")?.multiArrayValue
            let semArr = visOut.featureValue(for: "sem_logits")?.multiArrayValue
            let detHmArr = visOut.featureValue(for: "det_hm_logits")?.multiArrayValue
            let detWhArr = visOut.featureValue(for: "det_wh")?.multiArrayValue

            let rxVal = entry.rx ?? 0.0
            let fyVal = entry.flowYawRate ?? 0.0
            let spdVal = entry.egoSpeed ?? 0.0

            let snap = sensor.update(
                depthArr: depthArr,
                semArr: semArr,
                detHmArr: detHmArr,
                detWhArr: detWhArr,
                camPitchNorm: 0.0,
                egoSpeed: spdVal,
                flowMagMean: 0.002,
                flowYawRate: fyVal,
                flowDiv: 0.0,
                r2Norm: 0.0,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: dt,
                nowTs: baseTs + entry.tSec,
                pixelBuffer: pb,
                minimapVisible: true,
                arrowHeadingDeg: 0.0,
                arrowDetected: true,
                modelDepthVersion: depthTag,
                isWanted: false,
                hasMinimapWaterHint: false,
                destInMinimap: false,
                destDistNorm: 1.0,
                destBearing: 0.0,
                lxNorm: 0.0,
                crashImpact: 0.0,
                isStuckRev: false,
                lyNorm: 0.0,
                rxNorm: rxVal,
                ryNorm: 0.0,
                camPitchEstDeg: 0.0,
                topdownProb: 0.0
            )
            if i >= 2 {
                wallGpuList.append(snap.bevGpuMs)
                kernelGpuList.append(sensor.lastKernelGpuMs)
            }
            if entry.tSec >= t0Ref && entry.tSec <= t360Ref {
                if yawAtT0 == nil { yawAtT0 = snap.cumulativeYawDeg }
                if abs(snap.visualYawRadS) > 0.01 {
                    visYawSpinSamples.append(snap.visualYawRadS)
                }
            }
            let err360 = abs(entry.tSec - t360Ref)
            if err360 < bestT360Err {
                bestT360Err = err360
                yawAtT360 = snap.cumulativeYawDeg
                frameAtT360 = sensor.currentGridFrame
            }
            let err180 = abs(entry.tSec - t180Ref)
            if err180 < bestT180Err {
                bestT180Err = err180
                snapAtT180 = snap
            }

            var rec = sensor.currentGridFrame.toEndpointDictionary()
            rec["tRelSec"] = entry.tSec
            rec["cmdRx"] = rxVal
            rec["flowYawRate"] = fyVal
            rec["s1State"] = entry.s1State ?? "on_foot"
            let jData = try JSONSerialization.data(withJSONObject: rec, options: [])
            if let jStr = String(data: jData, encoding: .utf8) {
                jsonlLines.append(jStr)
            }
        }

        let joined = jsonlLines.joined(separator: "\n") + "\n"
        try joined.write(toFile: outPath, atomically: true, encoding: .utf8)

        // Render Cockpit 3D Metal Voxel Top-Down + Orbit PNGs + 2D Radar PNG at exact `t360`!
        let (topPNG, orbPNG) = V3MetalBEVVoxel3DRenderer.shared.render360SnapshotPairPNGData(frame: frameAtT360, width: 960, height: 720)
        let topPath = fixtureDir.appendingPathComponent("v36_3d_topdown.png").path
        let orbPath = fixtureDir.appendingPathComponent("v36_3d_orbit.png").path
        let radarPath = fixtureDir.appendingPathComponent("v36_radar_final.png").path
        if let d = topPNG { try d.write(to: URL(fileURLWithPath: topPath)) }
        if let d = orbPNG { try d.write(to: URL(fileURLWithPath: orbPath)) }
        if let d = V3MetalBEVOccupancySensor.renderRadarPNGData(frame: frameAtT360, pixelSize: 320) {
            try d.write(to: URL(fileURLWithPath: radarPath))
        }

        func pct(_ vals: [Double], _ p: Double) -> Double {
            guard !vals.isEmpty else { return 0.0 }
            let s = vals.sorted()
            let idx = min(s.count - 1, max(0, Int((Double(s.count - 1) * p).rounded())))
            return s[idx]
        }

        let deltaYawDeg = yawAtT360 - (yawAtT0 ?? 0.0)
        let yawErrPct = abs(deltaYawDeg - 360.0) / 360.0 * 100.0
        let meanVisYaw = visYawSpinSamples.isEmpty ? 0.0 : (visYawSpinSamples.reduce(0, +) / Double(visYawSpinSamples.count))
        let totalWallSec = CFAbsoluteTimeGetCurrent() - tWall0

        let summary: [String: Any] = [
            "fixtureDir": fixtureDir.path,
            "replayJsonl": outPath,
            "topDown3DPng": topPath,
            "orbit3DPng": orbPath,
            "radar2DPng": radarPath,
            "framesReplayed": idxObj.frames.count,
            "totalReplaySec": (totalWallSec * 100.0).rounded() / 100.0,
            "bevSubVersion": frameAtT360.snapshot.bevSubVersion,
            "t0RefSec": t0Ref,
            "t360RefSec": t360Ref,
            "trueYawRadPerSec": trueYawRpsRef,
            "meanVisualYawRadS": (meanVisYaw * 10000.0).rounded() / 10000.0,
            "visualYawSamples": visYawSpinSamples.count,
            "deltaYawDegAt360": (deltaYawDeg * 100.0).rounded() / 100.0,
            "v36YawIntegrationErrPct": (yawErrPct * 100.0).rounded() / 100.0,
            "rearStaticCellsAt180": snapAtT180.rearStaticCells,
            "rearStaticCellsAt360": frameAtT360.snapshot.rearStaticCells,
            "staticCellsAt360": frameAtT360.snapshot.staticCells,
            "roadCellsAt360": frameAtT360.snapshot.roadCells,
            "overheadCellsAt360": frameAtT360.snapshot.overheadCells,
            "wallGpuMsP50": (pct(wallGpuList, 0.50) * 1000.0).rounded() / 1000.0,
            "wallGpuMsP95": (pct(wallGpuList, 0.95) * 1000.0).rounded() / 1000.0,
            "kernelGpuMsP50": (pct(kernelGpuList, 0.50) * 1000.0).rounded() / 1000.0,
            "kernelGpuMsP95": (pct(kernelGpuList, 0.95) * 1000.0).rounded() / 1000.0
        ]
        let sumData = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        try sumData.write(to: fixtureDir.appendingPathComponent("v36_replay_summary.json"))

        print(String(
            format: "[SPAWN360 V3.6 REPLAY] %d frames in %.2fs | dYaw=%.2f° (err=%.2f%%) | visYaw=%.4f rad/s (true=%.4f) | rearSt180=%d rearSt360=%d st360=%d | wallP50=%.3fms kernP50=%.3fms",
            idxObj.frames.count, totalWallSec, deltaYawDeg, yawErrPct, meanVisYaw, trueYawRpsRef,
            snapAtT180.rearStaticCells, frameAtT360.snapshot.rearStaticCells, frameAtT360.snapshot.staticCells,
            pct(wallGpuList, 0.50), pct(kernelGpuList, 0.50)
        ))
        return summary
    }

    func testSpawn360OfflineReplayIfEnvSet() throws {
        guard let dir = ProcessInfo.processInfo.environment["SPAWN360_DIR"], !dir.isEmpty else {
            throw XCTSkip("Set SPAWN360_DIR=/path/to/spawn360_baseline to execute offline 360° replay")
        }
        let outJsonl = ProcessInfo.processInfo.environment["SPAWN360_OUT_JSONL"]
        let summary = try Self.runReplay(fixtureDirPath: dir, outJsonlPath: outJsonl)
        XCTAssertEqual(summary["bevSubVersion"] as? String, "3.6-persistent-360")
        XCTAssertGreaterThan(summary["framesReplayed"] as? Int ?? 0, 20)
        XCTAssertLessThanOrEqual(summary["wallGpuMsP50"] as? Double ?? 99.0, 2.5)
    }
}

#if !canImport(XCTest)
@_cdecl("ps5_run_spawn360_replay")
public func ps5_run_spawn360_replay() -> Int32 {
    guard let dir = ProcessInfo.processInfo.environment["SPAWN360_DIR"], !dir.isEmpty else {
        fputs("❌ SPAWN360_DIR environment variable is required\n", stderr)
        return 2
    }
    let outJsonl = ProcessInfo.processInfo.environment["SPAWN360_OUT_JSONL"]
    do {
        _ = try Spawn360ReplayHarness.runReplay(fixtureDirPath: dir, outJsonlPath: outJsonl)
        fflush(stdout)
        return 0
    } catch {
        fputs("❌ Spawn360Replay failed: \(error)\n", stderr)
        return 1
    }
}
#endif
