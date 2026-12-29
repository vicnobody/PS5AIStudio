import AVFoundation
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

/// Offline Replay Harness for `BEV V3.6b` (`10 Hz` JPEG index OR FULL `50–60 FPS` `AVAssetReader` `clip.mp4`!):
/// Feeds real PS5 720p captures straight through REAL CoreML `VisionV31_ConvNeXtFemto_DepthV2` (ANE) +
/// REAL Metal `BEV V3.6b` (`64×112×8` + `96×96×8` World Surround + Keyframe-Anchored Visual Gyro + On-Foot Odometry),
/// emitting:
///   1. `bev_grids_v36b_replay.jsonl` (100% compatible with BOTH `capture_and_verify_spawn_360.py --verify` AND `ps5_sandbox_probe.py --analyze`)
///   2. `v36b_3d_topdown.png`, `v36b_3d_orbit.png`, `v36b_radar_final.png`
///   3. `v36b_replay_summary.json` (honest visual-gyro `cumulativeYawDeg` error vs true `360°`, `egoSpeed`, `rearStaticCells`, `bevGpuMs P50/P95`)
///
/// Environment variables:
///   - `SPAWN360_DIR=/path/to/capture_dir` (required)
///   - `SPAWN360_USE_MP4=1` (decode FULL 50–60 FPS `clip.mp4` via `AVAssetReader` aligned 1:1 with `telemetry.jsonl` / `raw_gamepad.jsonl`!)
///   - `SPAWN360_OUT_JSONL=/path/to/out.jsonl` (optional; defaults to `bev_grids_v36b_replay.jsonl` inside `SPAWN360_DIR`)
///   - `SPAWN360_OUT_PREFIX=v36b` (optional; defaults to `v36b`)
///   - `SPAWN360_EMIT_STRIDE=1` (optional; defaults to `5` for MP4 `~10Hz` JSONL output while running Metal on EVERY 50–60 FPS frame!)
final class Spawn360ReplayHarness: XCTestCase {

    private struct FrameEntry: Decodable {
        let frame: String
        let tSec: Double
        let rx: Double?
        let lx: Double?
        let ly: Double?
        let flowYawRate: Double?
        let flowMagMean: Double?
        let egoSpeed: Double?
        let s1State: String?
    }

    private struct FramesIndex: Decodable {
        let fps: Double?
        let frames: [FrameEntry]
    }

    private struct AppliedActionEntry: Decodable {
        let lx: Double?
        let ly: Double?
        let rx: Double?
        let ry: Double?
        let r2: Double?
        let l2: Double?
    }

    private struct TelemetryEntry: Decodable {
        let tSec: Double
        let egoSpeed: Double?
        let flowMagMean: Double?
        let flowYawRate: Double?
        let flowDiv: Double?
        let s1State: String?
        let appliedAction: AppliedActionEntry?
    }

    private struct GamepadEvent: Decodable {
        let tRelSec: Double
        let phase: String?
        let lx: Double?
        let ly: Double?
        let rx: Double?
        let ry: Double?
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

    private static func loadJSONLLines<T: Decodable>(_ url: URL, as type: T.Type) -> [T] {
        guard FileManager.default.fileExists(atPath: url.path),
              let txt = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        let dec = JSONDecoder()
        var out: [T] = []
        for line in txt.split(separator: "\n") where !line.isEmpty {
            if let data = line.data(using: .utf8), let obj = try? dec.decode(T.self, from: data) {
                out.append(obj)
            }
        }
        return out
    }

    private static func nearestTelemetry(_ tel: [TelemetryEntry], at tSec: Double, cursor: inout Int) -> TelemetryEntry? {
        guard !tel.isEmpty else { return nil }
        while cursor + 1 < tel.count && abs(tel[cursor + 1].tSec - tSec) <= abs(tel[cursor].tSec - tSec) {
            cursor += 1
        }
        return tel[cursor]
    }

    private static func activeGamepadEvent(_ gp: [GamepadEvent], at tSec: Double) -> GamepadEvent? {
        var cur: GamepadEvent? = nil
        for ev in gp {
            if ev.tRelSec <= tSec + 0.02 { cur = ev } else { break }
        }
        return cur
    }

    @discardableResult
    public static func runReplay(
        fixtureDirPath: String,
        outJsonlPath: String? = nil,
        useMP4: Bool = false,
        outPrefix: String = "v36b",
        emitStride: Int? = nil
    ) throws -> [String: Any] {
        let tWall0 = CFAbsoluteTimeGetCurrent()
        let fixtureDir = URL(fileURLWithPath: fixtureDirPath, isDirectory: true)
        let clipURL = fixtureDir.appendingPathComponent("clip.mp4")
        let framesDir = fixtureDir.appendingPathComponent("frames_10hz", isDirectory: true)
        let indexURL = framesDir.appendingPathComponent("index.json")

        let mp4Mode = useMP4 && FileManager.default.fileExists(atPath: clipURL.path)
        let telList = loadJSONLLines(fixtureDir.appendingPathComponent("telemetry.jsonl"), as: TelemetryEntry.self)
        let gpList = loadJSONLLines(fixtureDir.appendingPathComponent("raw_gamepad.jsonl"), as: GamepadEvent.self)

        // Optional baseline `t0Sec` & `t360Sec` from `spawn360_audit_metrics.json` or `live_v36_360_audit_metrics.json`
        var t0Ref: Double = 0.90
        var t360Ref: Double = 10.8
        var trueYawRpsRef: Double = 0.6357
        for mf in ["live_v36_360_audit_metrics.json", "spawn360_audit_metrics.json"] {
            let mURL = fixtureDir.appendingPathComponent(mf)
            if FileManager.default.fileExists(atPath: mURL.path),
               let bm = try? JSONDecoder().decode(BaselineMetrics.self, from: Data(contentsOf: mURL)),
               let lc = bm.loopClosure {
                if let v = lc.t0Sec { t0Ref = v }
                if let v = lc.t360Sec { t360Ref = v }
                if let v = lc.trueYawRadPerSec { trueYawRpsRef = v }
                break
            }
        }
        let t180Ref = 0.5 * (t0Ref + t360Ref)

        let (visModel, depthTag) = try loadVisionModel()
        let prep = V3MetalVisionPreprocessor()
        let sensor = V3MetalBEVOccupancySensor()
        guard sensor.isMetalActive else {
            throw NSError(domain: "Spawn360Replay", code: 12, userInfo: [
                NSLocalizedDescriptionKey: "BEV V3.6b Metal init failed: \(sensor.metalInitError ?? "")"
            ])
        }

        let outPath = outJsonlPath ?? fixtureDir.appendingPathComponent("bev_grids_\(outPrefix)_replay.jsonl").path
        var jsonlLines: [String] = []

        var wallGpuList: [Double] = []
        var kernelGpuList: [Double] = []
        var visYawSpinSamples: [Double] = []
        var yawAtT0: Double? = nil
        var yawAtT360: Double = 0.0
        var bestT360Err = Double.greatestFiniteMagnitude
        var frameAtT360: V3BEV25cmGridFrame = .empty
        var bestT180Err = Double.greatestFiniteMagnitude
        var snapAtT180: V3BEV25cmSnapshot = .empty
        var maxEgoSpeedMps: Double = 0.0
        var lastFrame: V3BEV25cmGridFrame = .empty
        var framesReplayed = 0

        let baseTs = 100.0
        var prevTSec: Double? = nil
        var telCursor = 0
        let strideOut = max(1, emitStride ?? (mp4Mode ? 5 : 1))

        func processFrame(
            frameIndex: Int,
            tSec: Double,
            pb: CVPixelBuffer,
            lxVal: Double,
            lyVal: Double,
            rxVal: Double,
            ryVal: Double,
            r2Val: Double,
            l2Val: Double,
            spdVal: Double,
            fmVal: Double,
            fyVal: Double,
            fDivVal: Double,
            s1Str: String,
            phaseStr: String,
            forceEmit: Bool
        ) throws {
            let dt: Double
            if let p = prevTSec {
                dt = max(0.008, min(0.25, tSec - p))
            } else {
                dt = mp4Mode ? 0.020 : 0.10
            }
            prevTSec = tSec

            guard let prepRes = prep.preprocess(pixelBuffer: pb) else {
                throw NSError(domain: "Spawn360Replay", code: 13, userInfo: [
                    NSLocalizedDescriptionKey: "V3MetalVisionPreprocessor failed on frame #\(frameIndex)"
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

            let isOnFootNow = (s1Str == "on_foot" || s1Str == "in_combat")
            let snap = sensor.update(
                depthArr: depthArr,
                semArr: semArr,
                detHmArr: detHmArr,
                detWhArr: detWhArr,
                camPitchNorm: 0.0,
                egoSpeed: spdVal,
                flowMagMean: fmVal,
                flowYawRate: fyVal,
                flowDiv: fDivVal,
                r2Norm: r2Val,
                l2Norm: l2Val,
                gpsTarget: 0.0,
                dtSec: dt,
                nowTs: baseTs + tSec,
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
                lxNorm: lxVal,
                crashImpact: 0.0,
                isStuckRev: false,
                lyNorm: lyVal,
                rxNorm: rxVal,
                ryNorm: ryVal,
                camPitchEstDeg: 0.0,
                topdownProb: 0.0,
                isOnFoot: isOnFootNow
            )
            framesReplayed += 1
            if snap.egoSpeedMps > maxEgoSpeedMps { maxEgoSpeedMps = snap.egoSpeedMps }
            if frameIndex >= 4 {
                wallGpuList.append(snap.bevGpuMs)
                kernelGpuList.append(sensor.lastKernelGpuMs)
            }
            if tSec >= t0Ref && tSec <= t360Ref {
                if yawAtT0 == nil { yawAtT0 = snap.cumulativeYawDeg }
                if abs(snap.visualYawRadS) > 0.01 {
                    visYawSpinSamples.append(snap.visualYawRadS)
                }
            }
            let err360 = abs(tSec - t360Ref)
            if err360 < bestT360Err {
                bestT360Err = err360
                yawAtT360 = snap.cumulativeYawDeg
                frameAtT360 = sensor.currentGridFrame
            }
            let err180 = abs(tSec - t180Ref)
            if err180 < bestT180Err {
                bestT180Err = err180
                snapAtT180 = snap
            }
            lastFrame = sensor.currentGridFrame

            if forceEmit || (frameIndex % strideOut == 0) {
                var rec = sensor.currentGridFrame.toEndpointDictionary()
                rec["tRelSec"] = (tSec * 1000.0).rounded() / 1000.0
                rec["cmdRx"] = rxVal
                rec["flowYawRate"] = fyVal
                rec["egoSpeed"] = snap.egoSpeedMps
                rec["s1State"] = s1Str
                rec["phase"] = phaseStr
                let jData = try JSONSerialization.data(withJSONObject: rec, options: [])
                if let jStr = String(data: jData, encoding: .utf8) {
                    jsonlLines.append(jStr)
                }
            }
        }

        if mp4Mode {
            // FULL native 50–60 FPS `AVAssetReader` decode of `clip.mp4` (`kCVPixelFormatType_32BGRA`, zero ffmpeg!)
            let asset = AVURLAsset(url: clipURL)
            guard let track = asset.tracks(withMediaType: .video).first else {
                throw NSError(domain: "Spawn360Replay", code: 20, userInfo: [
                    NSLocalizedDescriptionKey: "No video track in \(clipURL.path)"
                ])
            }
            let reader = try AVAssetReader(asset: asset)
            let outSettings: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            let trackOut = AVAssetReaderTrackOutput(track: track, outputSettings: outSettings)
            trackOut.alwaysCopiesSampleData = false
            guard reader.canAdd(trackOut) else {
                throw NSError(domain: "Spawn360Replay", code: 21, userInfo: [
                    NSLocalizedDescriptionKey: "AVAssetReader cannot add trackOutput"
                ])
            }
            reader.add(trackOut)
            guard reader.startReading() else {
                throw NSError(domain: "Spawn360Replay", code: 22, userInfo: [
                    NSLocalizedDescriptionKey: "AVAssetReader startReading failed: \(reader.error?.localizedDescription ?? "")"
                ])
            }

            var idx = 0
            var firstPts: Double? = nil
            while let sample = trackOut.copyNextSampleBuffer() {
                try autoreleasepool {
                    guard let pb = CMSampleBufferGetImageBuffer(sample) else { return }
                    let ptsRaw = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
                    guard ptsRaw.isFinite else { return }
                    if firstPts == nil { firstPts = ptsRaw }
                    let tSec = max(0.0, ptsRaw - (firstPts ?? 0.0))

                    let tel = nearestTelemetry(telList, at: tSec, cursor: &telCursor)
                    let gp = activeGamepadEvent(gpList, at: tSec)
                    let act = tel?.appliedAction
                    let lxVal = act?.lx ?? gp?.lx ?? 0.0
                    let lyVal = act?.ly ?? gp?.ly ?? 0.0
                    let rxVal = act?.rx ?? gp?.rx ?? 0.0
                    let ryVal = act?.ry ?? gp?.ry ?? 0.0
                    let r2Val = act?.r2 ?? 0.0
                    let l2Val = act?.l2 ?? 0.0
                    let spdVal = tel?.egoSpeed ?? 0.0
                    let fmVal = tel?.flowMagMean ?? 0.007
                    let fyVal = tel?.flowYawRate ?? 0.0
                    let fDivVal = tel?.flowDiv ?? 0.0
                    let s1Str = tel?.s1State ?? "on_foot"
                    let phaseStr = gp?.phase ?? "live"

                    try processFrame(
                        frameIndex: idx,
                        tSec: tSec,
                        pb: pb,
                        lxVal: lxVal,
                        lyVal: lyVal,
                        rxVal: rxVal,
                        ryVal: ryVal,
                        r2Val: r2Val,
                        l2Val: l2Val,
                        spdVal: spdVal,
                        fmVal: fmVal,
                        fyVal: fyVal,
                        fDivVal: fDivVal,
                        s1Str: s1Str,
                        phaseStr: phaseStr,
                        forceEmit: (idx == 0)
                    )
                    idx += 1
                }
            }
        } else {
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
            if t360Ref == 10.8, let lastT = idxObj.frames.last?.tSec {
                t360Ref = lastT
            }
            jsonlLines.reserveCapacity(idxObj.frames.count)
            for (i, entry) in idxObj.frames.enumerated() {
                try autoreleasepool {
                    let jpgURL = framesDir.appendingPathComponent(entry.frame)
                    let pb = try decodeJPEGToBGRA(jpgURL)
                    let tel = nearestTelemetry(telList, at: entry.tSec, cursor: &telCursor)
                    let gp = activeGamepadEvent(gpList, at: entry.tSec)
                    let lxVal = entry.lx ?? tel?.appliedAction?.lx ?? gp?.lx ?? 0.0
                    let lyVal = entry.ly ?? tel?.appliedAction?.ly ?? gp?.ly ?? 0.0
                    let rxVal = entry.rx ?? tel?.appliedAction?.rx ?? gp?.rx ?? 0.0
                    let spdVal = entry.egoSpeed ?? tel?.egoSpeed ?? 0.0
                    let fmVal = entry.flowMagMean ?? tel?.flowMagMean ?? 0.007
                    let fyVal = entry.flowYawRate ?? tel?.flowYawRate ?? 0.0
                    let s1Str = entry.s1State ?? tel?.s1State ?? "on_foot"
                    let phaseStr = gp?.phase ?? "10hz"
                    try processFrame(
                        frameIndex: i,
                        tSec: entry.tSec,
                        pb: pb,
                        lxVal: lxVal,
                        lyVal: lyVal,
                        rxVal: rxVal,
                        ryVal: 0.0,
                        r2Val: 0.0,
                        l2Val: 0.0,
                        spdVal: spdVal,
                        fmVal: fmVal,
                        fyVal: fyVal,
                        fDivVal: 0.0,
                        s1Str: s1Str,
                        phaseStr: phaseStr,
                        forceEmit: true
                    )
                }
            }
        }

        let joined = jsonlLines.joined(separator: "\n") + "\n"
        try joined.write(toFile: outPath, atomically: true, encoding: .utf8)

        let renderFrame = (frameAtT360.snapshot.staticCells > 0 || frameAtT360.snapshot.roadCells > 0) ? frameAtT360 : lastFrame
        let (topPNG, orbPNG) = V3MetalBEVVoxel3DRenderer.shared.render360SnapshotPairPNGData(frame: renderFrame, width: 960, height: 720)
        let topPath = fixtureDir.appendingPathComponent("\(outPrefix)_3d_topdown.png").path
        let orbPath = fixtureDir.appendingPathComponent("\(outPrefix)_3d_orbit.png").path
        let radarPath = fixtureDir.appendingPathComponent("\(outPrefix)_radar_final.png").path
        if let d = topPNG { try d.write(to: URL(fileURLWithPath: topPath)) }
        if let d = orbPNG { try d.write(to: URL(fileURLWithPath: orbPath)) }
        if let d = V3MetalBEVOccupancySensor.renderRadarPNGData(frame: renderFrame, pixelSize: 320) {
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
            "mode": mp4Mode ? "full_fps_mp4" : "frames_10hz",
            "replayJsonl": outPath,
            "emittedGridRows": jsonlLines.count,
            "topDown3DPng": topPath,
            "orbit3DPng": orbPath,
            "radar2DPng": radarPath,
            "framesReplayed": framesReplayed,
            "totalReplaySec": (totalWallSec * 100.0).rounded() / 100.0,
            "bevSubVersion": renderFrame.snapshot.bevSubVersion,
            "t0RefSec": t0Ref,
            "t360RefSec": t360Ref,
            "trueYawRadPerSec": trueYawRpsRef,
            "meanVisualYawRadS": (meanVisYaw * 10000.0).rounded() / 10000.0,
            "visualYawSamples": visYawSpinSamples.count,
            "deltaYawDegAt360": (deltaYawDeg * 100.0).rounded() / 100.0,
            "v36YawIntegrationErrPct": (yawErrPct * 100.0).rounded() / 100.0,
            "maxEgoSpeedMps": (maxEgoSpeedMps * 1000.0).rounded() / 1000.0,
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
        try sumData.write(to: fixtureDir.appendingPathComponent("\(outPrefix)_replay_summary.json"))

        print(String(
            format: "[SPAWN360 V3.6b %@ REPLAY] %d frames (%d rows) in %.2fs | dYaw=%.2f° (err=%.2f%%) | visYaw=%.4f rad/s (true=%.4f) | maxSpd=%.2fm/s | rearSt180=%d rearSt360=%d | wallP50=%.3fms P95=%.3fms kernP50=%.3fms",
            mp4Mode ? "MP4" : "10HZ", framesReplayed, jsonlLines.count, totalWallSec, deltaYawDeg, yawErrPct, meanVisYaw, trueYawRpsRef,
            maxEgoSpeedMps, snapAtT180.rearStaticCells, frameAtT360.snapshot.rearStaticCells,
            pct(wallGpuList, 0.50), pct(wallGpuList, 0.95), pct(kernelGpuList, 0.50)
        ))
        return summary
    }

    func testSpawn360OfflineReplayIfEnvSet() throws {
        guard let dir = ProcessInfo.processInfo.environment["SPAWN360_DIR"], !dir.isEmpty else {
            throw XCTSkip("Set SPAWN360_DIR=/path/to/spawn360_baseline to execute offline 360° replay")
        }
        let env = ProcessInfo.processInfo.environment
        let outJsonl = env["SPAWN360_OUT_JSONL"]
        let useMP4 = (env["SPAWN360_USE_MP4"] == "1" || env["SPAWN360_USE_MP4"]?.lowercased() == "true")
        let prefix = (env["SPAWN360_OUT_PREFIX"]?.isEmpty == false) ? env["SPAWN360_OUT_PREFIX"]! : "v36b"
        let strideVal = env["SPAWN360_EMIT_STRIDE"].flatMap { Int($0) }
        let summary = try Self.runReplay(
            fixtureDirPath: dir,
            outJsonlPath: outJsonl,
            useMP4: useMP4,
            outPrefix: prefix,
            emitStride: strideVal
        )
        XCTAssertEqual(summary["bevSubVersion"] as? String, "3.6b-persistent-360")
        XCTAssertGreaterThan(summary["framesReplayed"] as? Int ?? 0, 20)
        XCTAssertLessThanOrEqual(summary["wallGpuMsP50"] as? Double ?? 99.0, 2.5)
    }
}

#if !canImport(XCTest)
@_cdecl("ps5_run_spawn360_replay")
public func ps5_run_spawn360_replay() -> Int32 {
    let env = ProcessInfo.processInfo.environment
    guard let dir = env["SPAWN360_DIR"], !dir.isEmpty else {
        fputs("❌ SPAWN360_DIR environment variable is required\n", stderr)
        return 2
    }
    let outJsonl = env["SPAWN360_OUT_JSONL"]
    let useMP4 = (env["SPAWN360_USE_MP4"] == "1" || env["SPAWN360_USE_MP4"]?.lowercased() == "true")
    let prefix = (env["SPAWN360_OUT_PREFIX"]?.isEmpty == false) ? env["SPAWN360_OUT_PREFIX"]! : "v36b"
    let strideVal = env["SPAWN360_EMIT_STRIDE"].flatMap { Int($0) }
    do {
        _ = try Spawn360ReplayHarness.runReplay(
            fixtureDirPath: dir,
            outJsonlPath: outJsonl,
            useMP4: useMP4,
            outPrefix: prefix,
            emitStride: strideVal
        )
        fflush(stdout)
        return 0
    } catch {
        fputs("❌ Spawn360Replay failed: \(error)\n", stderr)
        return 1
    }
}
#endif
