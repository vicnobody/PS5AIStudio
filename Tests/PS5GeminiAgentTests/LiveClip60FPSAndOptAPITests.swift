#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
@testable import PS5GeminiAgent

private struct Clip60OptAPITestFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

@discardableResult
private func requireTrue(_ condition: Bool, _ message: @autoclosure () -> String) throws -> Bool {
    let msg = message()
    XCTAssertTrue(condition, msg)
    if !condition {
        throw Clip60OptAPITestFailure(message: msg)
    }
    return true
}

final class LiveClip60FPSAndOptAPITests: XCTestCase {
    // MARK: - Synthetic Image & PixelBuffer Helpers (Pure CPU, 0% Metal GPU)

    private static func makeSyntheticQTEPixelBuffer(
        width: Int = 320,
        height: Int = 240,
        includePromptRing: Bool,
        frameIndex: Int = 0
    ) throws -> CVPixelBuffer {
        var pbOut: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            nil,
            &pbOut
        )
        try requireTrue(status == kCVReturnSuccess && pbOut != nil, "CVPixelBufferCreate failed: \(status)")
        let pb = pbOut!
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
        let cx = Double(width) * 0.50
        let cy = Double(height) * 0.50
        let rCore = 0.020 * Double(height)   // 4.8 px at 240p
        let rMid = 0.050 * Double(height)    // 12.0 px at 240p
        let rOuter = 0.085 * Double(height)  // 20.4 px at 240p
        let animShift = UInt8(frameIndex % 40)

        for y in 0..<height {
            let row = base.advanced(by: y * bpr)
            for x in 0..<width {
                let px = row.advanced(by: x * 4)
                var r: UInt8 = 36 &+ animShift
                var g: UInt8 = 42
                var b: UInt8 = 48
                if includePromptRing {
                    let d = hypot(Double(x) - cx, Double(y) - cy)
                    if d <= rCore {
                        // Bright white QTE button core (luma ~ 1.0)
                        r = 252; g = 252; b = 252
                    } else if d <= rMid {
                        // Hot red/magenta QTE ring (R >= 135, R - G >= 24)
                        r = 232; g = 28; b = 46
                    } else if d <= rOuter {
                        // Dark outer contrast collar
                        r = 16; g = 18; b = 22
                    }
                } else {
                    // Negative road/building background gradient without QTE prompt
                    let grad = UInt8(min(70, (x + y) / 10))
                    r = 34 &+ grad
                    g = 40 &+ grad
                    b = 46 &+ grad
                }
                px[0] = b
                px[1] = g
                px[2] = r
                px[3] = 255
            }
        }
        return pb
    }

    private static func writePixelBufferImage(_ pb: CVPixelBuffer, to url: URL, utType: CFString) throws {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: base,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bpr,
            space: cs,
            bitmapInfo: bitmapInfo
        ), let cg = ctx.makeImage() else {
            throw Clip60OptAPITestFailure(message: "Failed to create CGImage from synthetic CVPixelBuffer")
        }
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, utType, 1, nil) else {
            throw Clip60OptAPITestFailure(message: "Failed to create CGImageDestination at \(url.path)")
        }
        let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.95]
        CGImageDestinationAddImage(dest, cg, props as CFDictionary)
        try requireTrue(CGImageDestinationFinalize(dest), "CGImageDestinationFinalize failed for \(url.path)")
    }

    // MARK: - 1. 60 FPS Live Clip Config & Native 60 FPS MP4 Recording

    func testLiveClipConfigDefaultsTo60FPSAndEncodes60UniqueFrames() throws {
        let defaultCfg = V3LiveClipConfig()
        try requireTrue(defaultCfg.fps == 60, "Expected default V3LiveClipConfig.fps == 60, got \(defaultCfg.fps)")
        try requireTrue(abs(defaultCfg.durationSec - 10.0) < 1e-6, "Expected default durationSec == 10.0")

        let maxCfg = V3LiveClipConfig(durationSec: 120.0, fps: 60, label: "smooth60")
        try requireTrue(maxCfg.fps == 60, "Expected V3LiveClipConfig to allow 60 FPS, got \(maxCfg.fps)")
        try requireTrue(abs(maxCfg.durationSec - 120.0) < 1e-6, "Expected V3LiveClipConfig to allow 120.0s duration, got \(maxCfg.durationSec)")

        let clampedHigh = V3LiveClipConfig(durationSec: 240.0, fps: 120)
        try requireTrue(clampedHigh.fps == 60, "Expected fps > 60 to clamp to 60, got \(clampedHigh.fps)")
        try requireTrue(abs(clampedHigh.durationSec - 120.0) < 1e-6, "Expected duration > 120 to clamp to 120, got \(clampedHigh.durationSec)")

        let clampedLow = V3LiveClipConfig(durationSec: 0.1, fps: 1)
        try requireTrue(clampedLow.fps == 2, "Expected fps < 2 to clamp to 2, got \(clampedLow.fps)")
        try requireTrue(abs(clampedLow.durationSec - 1.0) < 1e-6, "Expected duration < 1.0 to clamp to 1.0")

        // Verify AVAssetWriter records 60 unique frames at 60 FPS cleanly on its serial queue
        let tmpProj = FileManager.default.temporaryDirectory
            .appendingPathComponent("clip60_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpProj, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpProj) }

        let recorder = V3LiveClipRecorder()
        let recCfg = V3LiveClipConfig(durationSec: 5.0, fps: 60, label: "unit_60fps")
        let started = try recorder.start(projectDir: tmpProj.path, config: recCfg)
        try requireTrue(started.config.fps == 60, "Started clip config must be 60 FPS")

        let baseTs = Date().timeIntervalSinceReferenceDate + 0.01
        for i in 0..<60 {
            let pb = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 180, includePromptRing: (i % 2 == 0), frameIndex: i)
            let frameTs = baseTs + Double(i) * (1.0 / 60.0)
            recorder.appendFrameIfDue(pixelBuffer: pb, nowTs: frameTs, telemetry: .empty)
            // Tiny 2ms pause simulates real-time arrival so AVAssetWriter hardware session initializes & drains all 60 frames
            Thread.sleep(forTimeInterval: 0.003)
        }

        let sem = DispatchSemaphore(value: 0)
        var stopOut: (meta: V3LiveClipMeta?, wasRecording: Bool, wasStepMode: Bool) = (nil, false, false)
        Task {
            stopOut = await recorder.stop(stopReason: "unit_test_complete")
            sem.signal()
        }
        try requireTrue(sem.wait(timeout: .now() + 8.0) == .success, "Timed out awaiting 60 FPS clip finalization")

        guard let meta = stopOut.meta else {
            throw Clip60OptAPITestFailure(message: "Expected finalized V3LiveClipMeta, got nil")
        }
        try requireTrue(meta.ok, "Expected meta.ok == true, got error=\(meta.error ?? "nil")")
        try requireTrue(meta.fps == 60, "Expected meta.fps == 60, got \(meta.fps)")
        try requireTrue(meta.frameCount >= 56 && meta.frameCount <= 60, "Expected 56..60 encoded frames at 60 FPS, got \(meta.frameCount)")
        try requireTrue(FileManager.default.fileExists(atPath: meta.clipPath), "Expected clip.mp4 on disk at \(meta.clipPath)")
        let fileSize = (try? FileManager.default.attributesOfItem(atPath: meta.clipPath)[.size] as? Int) ?? 0
        try requireTrue(fileSize > 512, "Expected non-empty MP4 file (>512 bytes), got \(fileSize)")
    }

    func testStage4FullModelTelemetrySerializationToJsonl() throws {
        let tmpProj = FileManager.default.temporaryDirectory
            .appendingPathComponent("stage4_tel_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpProj, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpProj) }

        let recorder = V3LiveClipRecorder()
        let recCfg = V3LiveClipConfig(durationSec: 2.0, fps: 30, label: "stage4_tel")
        _ = try recorder.start(projectDir: tmpProj.path, config: recCfg)

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle",
            motionEma: 8.42,
            upperHoodLCR: [0.78, 0.82, 0.74],
            rawFrameDiff: 4.15,
            actConf: 0.88,
            rawActConf: 0.99,
            oodConf: 0.92,
            rawNeuralRiskProb: 0.31,
            fsmActive: true,
            fsmDryRun: false,
            fsmTag: "pos:corridor_sf_drive",
            fsmAction: V3ClipActionSnapshot(lx: -0.35, r2: 0.46, tag: "pos:corridor_sf_drive"),
            mlAct: V3ClipActionSnapshot(lx: -0.10, r2: 0.50, tag: "NONE"),
            appliedAction: V3ClipActionSnapshot(lx: -0.35, r2: 0.46, tag: "pos:corridor_sf_drive"),
            divergenceDetected: true,
            egoSpeed: 0.42,
            closingRateC: 0.08,
            depthCue6: [0.22, 0.18, 0.26, 0.01, 0.03, -0.02],
            corridorDepth9: [0.80, 0.82, 0.85, 0.88, 0.90, 0.84, 0.75, 0.65, 0.55],
            roadSeg9: [0.20, 0.45, 0.75, 0.85, 0.90, 0.82, 0.55, 0.20, 0.05],
            poleProx9: [0.12, 0.14, 0.15, 0.18, 0.16, 0.22, 0.88, 0.20, 0.11],
            pillarCenterProx: 0.18,
            minimapGpsConf: 0.91,
            minimapNavSteer: -0.24,
            minimapNearSteer: -0.08,
            minimapFarSteer: -0.76,
            minimapTurnAhead: 0.84,
            minimapDiff: 9.45,
            stuckProb: 0.05,
            visionStuckProb: 0.04,
            flowMagMean: 0.062,
            qteCls: 2,
            qteProb: 0.81,
            roadFrac: 0.48,
            vehFrac: 0.19,
            waterFrac: 0.01
        )

        let baseTs = Date().timeIntervalSinceReferenceDate + 0.01
        for i in 0..<6 {
            let pb = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 180, includePromptRing: false, frameIndex: i)
            recorder.appendFrameIfDue(pixelBuffer: pb, nowTs: baseTs + Double(i) * (1.0 / 30.0), telemetry: tel)
            Thread.sleep(forTimeInterval: 0.005)
        }

        let sem = DispatchSemaphore(value: 0)
        var stopOut: (meta: V3LiveClipMeta?, wasRecording: Bool, wasStepMode: Bool) = (nil, false, false)
        Task {
            stopOut = await recorder.stop(stopReason: "stage4_test_done")
            sem.signal()
        }
        try requireTrue(sem.wait(timeout: .now() + 8.0) == .success, "Timed out awaiting stage4 clip stop")
        guard let meta = stopOut.meta else {
            throw Clip60OptAPITestFailure(message: "Expected finalized V3LiveClipMeta")
        }
        let raw = try String(contentsOfFile: meta.telemetryPath, encoding: .utf8)
        let lines = raw.split(separator: "\n")
        try requireTrue(!lines.isEmpty, "Expected >= 1 JSONL row in telemetry.jsonl")
        let row = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[0].utf8)) as? [String: Any])

        let requiredKeys = [
            "egoSpeed", "closingRateC", "depthCue6", "poleProx9", "pillarCenterProx",
            "roadSeg9", "corridorRoad9", "corridorDepth9", "minimapGpsConf", "minimapNavSteer",
            "minimapNearSteer", "minimapFarSteer", "minimapTurnAhead", "minimapDiff",
            "stuckProb", "visionStuckProb", "flowMagMean", "qteCls", "qteProb"
        ]
        for k in requiredKeys {
            try requireTrue(row[k] != nil, "Missing Stage-4 telemetry key '\(k)' in telemetry.jsonl")
        }
        try requireTrue(abs(((row["egoSpeed"] as? Double) ?? -1) - 0.42) < 1e-3, "egoSpeed mismatch")
        try requireTrue(abs(((row["minimapFarSteer"] as? Double) ?? 0) - (-0.76)) < 1e-3, "minimapFarSteer mismatch")
        try requireTrue(abs(((row["minimapTurnAhead"] as? Double) ?? 0) - 0.84) < 1e-3, "minimapTurnAhead mismatch")
        try requireTrue(abs(((row["minimapDiff"] as? Double) ?? 0) - 9.45) < 1e-3, "minimapDiff mismatch")
        try requireTrue((row["qteCls"] as? Int) == 2, "qteCls mismatch")
        try requireTrue(((row["poleProx9"] as? [Double])?.count ?? 0) == 9, "poleProx9 must have 9 bins")
        try requireTrue(((row["roadSeg9"] as? [Double])?.count ?? 0) == 9, "roadSeg9 must have 9 bins")
        try requireTrue(((row["depthCue6"] as? [Double])?.count ?? 0) == 6, "depthCue6 must have 6 dims")
    }

    // MARK: - 2. Offline Disk Image `extract_image` & `match_image` (> 0.40 Margin)

    func testExtractImageAndMatchImagePositiveExceedsNegativeByOver040() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("opt_img_api_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let posURL = tmpDir.appendingPathComponent("pos_qte.jpg")
        let neg1URL = tmpDir.appendingPathComponent("neg_street.jpg")
        let neg2URL = tmpDir.appendingPathComponent("neg_plain.png")

        let posPB = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 240, includePromptRing: true, frameIndex: 0)
        let neg1PB = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 240, includePromptRing: false, frameIndex: 5)
        let neg2PB = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 240, includePromptRing: false, frameIndex: 22)

        try Self.writePixelBufferImage(posPB, to: posURL, utType: UTType.jpeg.identifier as CFString)
        try Self.writePixelBufferImage(neg1PB, to: neg1URL, utType: UTType.jpeg.identifier as CFString)
        try Self.writePixelBufferImage(neg2PB, to: neg2URL, utType: UTType.png.identifier as CFString)

        let matcher = V3MinimalCPUFeatureMatcher(targetVirtualHeight: 240.0)
        let roi: [Double] = [0.35, 0.35, 0.65, 0.65]
        let extractResp = try V3OfflineImageFeatureAPI.extractFromDisk(
            json: [
                "posPath": posURL.path,
                "negPaths": [neg1URL.path, neg2URL.path],
                "roi": roi,
                "id": "synthetic_qte_ring_v1",
                "weights": [
                    "brightCore": 0.25,
                    "chromaTint": 0.25,
                    "radialContrast": 0.25,
                    "patchNCC": 0.25
                ]
            ],
            matcher: matcher
        )

        try requireTrue((extractResp["ok"] as? Bool) == true, "extract_image must return ok=true")
        guard let sig = extractResp["sig"] as? [String: Any] else {
            throw Clip60OptAPITestFailure(message: "extract_image missing 'sig' dictionary")
        }
        try requireTrue((sig["id"] as? String) == "synthetic_qte_ring_v1", "Expected sig.id == synthetic_qte_ring_v1")

        let posScore = (extractResp["posScore"] as? Double) ?? 0.0
        let negScores = (extractResp["negScores"] as? [Double]) ?? []
        let minMargin = (extractResp["minMargin"] as? Double) ?? 0.0
        try requireTrue(negScores.count == 2, "Expected 2 negScores, got \(negScores)")
        try requireTrue(posScore > 0.80, "Expected posScore > 0.80, got \(posScore)")
        try requireTrue((negScores.max() ?? 1.0) < 0.30, "Expected max negScore < 0.30, got \(negScores)")
        try requireTrue(minMargin > 0.40, "Expected minMargin (posScore - maxNegScore) > 0.40, got \(minMargin)")

        // Single-image match_image verification
        let singlePos = try V3OfflineImageFeatureAPI.matchOnDisk(
            json: ["imagePath": posURL.path, "roi": roi, "sig": sig],
            matcher: matcher
        )
        let singleNeg = try V3OfflineImageFeatureAPI.matchOnDisk(
            json: ["imagePath": neg1URL.path, "roi": roi, "sig": sig],
            matcher: matcher
        )
        let singlePosScore = (singlePos["score"] as? Double) ?? 0.0
        let singleNegScore = (singleNeg["score"] as? Double) ?? 1.0
        try requireTrue(singlePos["patchNCC"] != nil && singlePos["brightCoreRatio"] != nil && singlePos["radialContrast"] != nil && singlePos["chromaRatio"] != nil && singlePos["peakX"] != nil && singlePos["peakY"] != nil, "match_image missing diagnostic fields: \(singlePos.keys)")
        try requireTrue((singlePosScore - singleNegScore) > 0.40, "Expected single match_image pos - neg > 0.40, got \(singlePosScore) vs \(singleNegScore)")

        // Batch match_image verification
        let batchResp = try V3OfflineImageFeatureAPI.matchOnDisk(
            json: ["imagePaths": [posURL.path, neg1URL.path, neg2URL.path], "roi": roi, "sig": sig],
            matcher: matcher
        )
        let batchScores = (batchResp["scores"] as? [Double]) ?? []
        try requireTrue(batchScores.count == 3, "Expected 3 batch scores, got \(batchScores)")
        try requireTrue(batchScores[0] - max(batchScores[1], batchScores[2]) > 0.40, "Expected batch match_image margin > 0.40, got \(batchScores)")
    }

    // MARK: - 3. Strict Hardware Safety Guard for AI Fixture Save Slots (`load_ai_slot`)

    func testAISlotHardwareSafetyGuardRejectsProtectedSlotsAndAllows2To6() throws {
        let rejectedSlots = [1, 0, 7, 13, -2, 99]
        for badSlot in rejectedSlots {
            var didReject = false
            do {
                _ = try AIFixtureSlotLoader.validateJSON(["slot": badSlot])
            } catch let err as AIFixtureSlotGuardError {
                didReject = true
                try requireTrue(err.statusCode == 403, "Protected slot \(badSlot) must reject with HTTP 403, got \(err.statusCode)")
                try requireTrue(
                    err.localizedDescription.contains("Slot 1 (autosave) and Slots >= 7 (user saves) are strictly protected"),
                    "Unexpected guard error text for slot \(badSlot): \(err.localizedDescription)"
                )
            }
            try requireTrue(didReject, "CRITICAL SAFETY FAILURE: slot=\(badSlot) was NOT rejected!")

            var buildRejected = false
            do {
                _ = try AIFixtureSlotLoader.buildLoadSlotSteps(slot: badSlot)
            } catch is AIFixtureSlotGuardError {
                buildRejected = true
            }
            try requireTrue(buildRejected, "buildLoadSlotSteps must also reject slot=\(badSlot)")
        }

        // Verify allowed AI slots 2..6 succeed and produce exact (slot - 1) Load List dpad_down steps
        for validSlot in 2...6 {
            let validated = try AIFixtureSlotLoader.validateJSON(["slot": validSlot])
            try requireTrue(validated == validSlot, "Expected validated slot \(validSlot), got \(validated)")

            let steps = try AIFixtureSlotLoader.buildLoadSlotSteps(slot: validSlot)
            // First 10 steps open Pause (2), step down & enter Game (4), step down & enter Load Game (4)
            try requireTrue(steps.count == 10 + 2 * (validSlot - 1) + 4, "Unexpected step count for slot \(validSlot): \(steps.count)")
            try requireTrue(steps[0].buttons == ["options"], "Step 0 must open Pause via options")
            try requireTrue(steps[2].buttons == ["dpad_down"] && steps[4].buttons == ["cross"], "Must step down to Game before pressing cross")
            try requireTrue(steps[6].buttons == ["dpad_down"] && steps[8].buttons == ["cross"], "Must step down past Row 0 (Save Game) to Row 1 (Load Game) before pressing cross!")

            let loadListSlice = Array(steps[10..<(10 + 2 * (validSlot - 1))])
            let downTaps = loadListSlice.filter { $0.buttons == ["dpad_down"] }
            let gaps = loadListSlice.filter { $0.buttons.isEmpty }
            try requireTrue(downTaps.count == validSlot - 1, "Slot \(validSlot) must tap dpad_down \(validSlot - 1) times, got \(downTaps.count)")
            try requireTrue(gaps.count == validSlot - 1, "Slot \(validSlot) must have \(validSlot - 1) neutral gaps")
            for tap in downTaps {
                try requireTrue(abs(tap.durationSec - 0.12) < 1e-6, "Expected 0.12s dpad_down tap, got \(tap.durationSec)")
            }
            for gap in gaps {
                try requireTrue(abs(gap.durationSec - 0.45) < 1e-6, "Expected 0.45s gap, got \(gap.durationSec)")
            }

            let totalDur = steps.reduce(0.0) { $0 + $1.durationSec }
            try requireTrue(totalDur < 25.0, "Total load_ai_slot duration (\(totalDur)s) must fit comfortably inside 30s webControlQueue cap")
        }
    }

    // MARK: - 4. End-to-End HTTP Integration (`extract_image`, `match_image`, `run_skill`, `load_ai_slot`, `/help`, 302 `/`)

    func testHTTPServerEndToEndOptAPIsRunSkillAndHelpDocs() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("http_opt_api_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let posURL = tmpDir.appendingPathComponent("http_pos.jpg")
        let negURL = tmpDir.appendingPathComponent("http_neg.jpg")
        try Self.writePixelBufferImage(
            try Self.makeSyntheticQTEPixelBuffer(includePromptRing: true),
            to: posURL,
            utType: UTType.jpeg.identifier as CFString
        )
        try Self.writePixelBufferImage(
            try Self.makeSyntheticQTEPixelBuffer(includePromptRing: false),
            to: negURL,
            utType: UTType.jpeg.identifier as CFString
        )

        let port: UInt16 = UInt16(18820 + Int.random(in: 0..<120))
        final class CompletionBox: @unchecked Sendable {
            let lock = NSLock()
            var done = false
            var error: Error? = nil
        }
        let box = CompletionBox()

        Task {
            do {
                let (model, server) = await MainActor.run { () -> (NativePS5StudioModel, NativeLANWebServer) in
                    let m = NativePS5StudioModel(startBackgroundServices: false)
                    let testJS = """
                    registerSkill("unit_single_sf", function*(ctx, cfg) {
                      const label = (cfg && cfg.tagSuffix) ? String(cfg.tagSuffix) : "ok";
                      yield { lx: 0.25, tag: "sf_tick_1_" + label };
                      yield { lx: -0.25, tag: "sf_tick_2_" + label };
                      return { ok: true, reason: "sf_done_" + label };
                    });
                    """
                    _ = m.minimalFSM.hotReload(
                        projectDir: m.resolvedProjectDir(),
                        taskScripts: [testJS],
                        entrySkill: "unit_single_sf",
                        activate: false
                    )
                    let s = NativeLANWebServer(port: port, model: m)
                    s.start()
                    return (m, s)
                }
                defer {
                    server.stop()
                    Task { @MainActor in
                        model.stopBackgroundControlLoop()
                    }
                }

                try await Task.sleep(nanoseconds: 100_000_000)
                let base = "http://127.0.0.1:\(port)"

                func httpJSON(_ method: String, _ path: String, body: [String: Any]? = nil) async throws -> (Int, [String: Any]) {
                    var req = URLRequest(url: URL(string: base + path)!)
                    req.httpMethod = method
                    req.timeoutInterval = 8.0
                    if let body {
                        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                        req.httpBody = try JSONSerialization.data(withJSONObject: body)
                    }
                    let (data, resp) = try await URLSession.shared.data(for: req)
                    let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                    let obj = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
                    return (code, obj)
                }

                // 1) POST /api/v3/fsm/extract_image + POST /api/v3/fsm/match_image over HTTP
                let (extCode, extObj) = try await httpJSON("POST", "/api/v3/fsm/extract_image", body: [
                    "posPath": posURL.path,
                    "negPaths": [negURL.path],
                    "roi": [0.35, 0.35, 0.65, 0.65],
                    "id": "http_qte_sig"
                ])
                try requireTrue(extCode == 200 && (extObj["ok"] as? Bool) == true, "HTTP extract_image failed: \(extCode) \(extObj)")
                let httpMargin = (extObj["minMargin"] as? Double) ?? 0.0
                try requireTrue(httpMargin > 0.40, "HTTP extract_image minMargin must exceed 0.40, got \(httpMargin)")

                let sig = (extObj["sig"] as? [String: Any]) ?? [:]
                let (matCode, matObj) = try await httpJSON("POST", "/api/v3/fsm/match_image", body: [
                    "imagePath": posURL.path,
                    "roi": [0.35, 0.35, 0.65, 0.65],
                    "sig": sig
                ])
                try requireTrue(matCode == 200 && ((matObj["score"] as? Double) ?? 0) > 0.80, "HTTP match_image failed: \(matCode) \(matObj)")

                // 2) POST /api/v3/fsm/run_skill runs single SF, auto-stops AI/FSM on taskDone, and returns lastReturnValue
                let (runCode, runObj) = try await httpJSON("POST", "/api/v3/fsm/run_skill", body: [
                    "skill": "unit_single_sf",
                    "cfg": ["tagSuffix": "v60"],
                    "timeoutSec": 4.0
                ])
                try requireTrue(runCode == 200 && (runObj["ok"] as? Bool) == true, "HTTP run_skill failed: \(runCode) \(runObj)")
                try requireTrue((runObj["taskDone"] as? Bool) == true, "Expected run_skill taskDone == true, got \(runObj)")
                try requireTrue((runObj["lastReturnValue"] as? String) == "sf_done_v60", "Expected lastReturnValue == sf_done_v60, got \(String(describing: runObj["lastReturnValue"]))")

                let (stCode, stObj) = try await httpJSON("GET", "/api/v3/fsm/status")
                try requireTrue(stCode == 200, "GET /api/v3/fsm/status failed")
                try requireTrue((stObj["active"] as? Bool) == false, "FSM must auto-stop after run_skill completes")
                try requireTrue((stObj["lastReturnValue"] as? String) == "sf_done_v60", "FSM status must expose lastReturnValue == sf_done_v60")
                let aiStillRunning = await MainActor.run { model.isAIRunning }
                try requireTrue(!aiStillRunning, "AI must auto-stop after single-skill run completes")

                // 3) POST /api/v3/fixture/load_ai_slot enforces HTTP 403 on 1, 0, 7, 13 and HTTP 200 on 2
                for protectedSlot in [1, 0, 7, 13] {
                    let (code403, body403) = try await httpJSON("POST", "/api/v3/fixture/load_ai_slot", body: ["slot": protectedSlot])
                    try requireTrue(code403 == 403, "Expected HTTP 403 for protected slot \(protectedSlot), got \(code403)")
                    let errStr = (body403["error"] as? String) ?? ""
                    try requireTrue(errStr.contains("Slot 1 (autosave) and Slots >= 7 (user saves) are strictly protected"), "Missing guard message: \(errStr)")
                }
                let (load200, loadObj) = try await httpJSON("POST", "/api/v3/fixture/load_ai_slot", body: ["slot": 2])
                try requireTrue(load200 == 200 && (loadObj["ok"] as? Bool) == true, "Expected HTTP 200 for AI slot 2, got \(load200) \(loadObj)")
                try requireTrue((loadObj["acceptedSteps"] as? Int) == 16, "Expected 16 accepted steps for AI slot 2, got \(String(describing: loadObj["acceptedSteps"]))")

                // 4) Verify /help & /help/fsm document all 4 endpoints
                let (helpData, _) = try await URLSession.shared.data(from: URL(string: base + "/help")!)
                let helpText = String(data: helpData, encoding: .utf8) ?? ""
                let (helpFsmData, _) = try await URLSession.shared.data(from: URL(string: base + "/help/fsm")!)
                let helpFsmText = String(data: helpFsmData, encoding: .utf8) ?? ""
                for endpoint in ["/api/v3/fsm/extract_image", "/api/v3/fsm/match_image", "/api/v3/fsm/run_skill", "/api/v3/fixture/load_ai_slot"] {
                    try requireTrue(helpText.contains(endpoint), "/help missing \(endpoint)")
                    try requireTrue(helpFsmText.contains(endpoint), "/help/fsm missing \(endpoint)")
                }
                box.lock.withLock { box.done = true }
            } catch {
                box.lock.withLock {
                    box.error = error
                    box.done = true
                }
            }
        }

        let deadline = Date().addingTimeInterval(15.0)
        while Date() < deadline {
            let (isDone, err) = box.lock.withLock { (box.done, box.error) }
            if isDone {
                if let err { throw err }
                return
            }
            if Thread.isMainThread {
                _ = RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.01))
            } else {
                Thread.sleep(forTimeInterval: 0.01)
            }
        }
        throw Clip60OptAPITestFailure(message: "Timed out running HTTP integration test")
    }

    // MARK: - 5. Stage-5.6.5 Stereo AAC Audio Track in V3LiveClipRecorder + Pre-Video / Post-Stop Drop Safety

    func testStage565LiveClipRecorderStereoAACAudioTrackAndPreVideoSafety() throws {
        let tmpProj = FileManager.default.temporaryDirectory
            .appendingPathComponent("clip_aac_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpProj, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpProj) }

        let recorder = V3LiveClipRecorder()
        let startRes = try recorder.start(
            projectDir: tmpProj.path,
            config: V3LiveClipConfig(durationSec: 5.0, fps: 30, label: "stage565_aac", sampleMode: "audit", stepMode: false)
        )

        // Generate a 48kHz stereo 440Hz sine packet (1600 samples = 33.3ms)
        let samplesPerPkt = 1600
        var pcm = [Int16](repeating: 0, count: samplesPerPkt * 2)
        for i in 0..<samplesPerPkt {
            let v = Int16((0.30 * sin(2.0 * .pi * 440.0 * Double(i) / 48_000.0) * 32760.0).rounded())
            pcm[i * 2] = v
            pcm[i * 2 + 1] = v
        }

        let t0 = Date().timeIntervalSinceReferenceDate
        // 1) Pre-video audio packets must drop safely without corrupting AVAssetWriter
        for p in 0..<4 {
            pcm.withUnsafeBufferPointer { ptr in
                recorder.appendAudioPCM(
                    pcm: ptr.baseAddress!, samplesPerChannel: samplesPerPkt,
                    channels: 2, sampleRate: 48_000, nowTs: t0 + Double(p) * 0.01
                )
            }
        }

        // 2) Interleave 18 video frames (~0.60s @ 30fps) with 48kHz stereo PCM packets & obs.audio telemetry
        let audioSnap = V3AudioSnapshot(active: true, rmsDb: -16.5, engineRpm: 0.42, tireScreech: 0.88, topEvent: "tire_screech")
        for f in 0..<18 {
            let pb = try Self.makeSyntheticQTEPixelBuffer(width: 320, height: 240, includePromptRing: false, frameIndex: f)
            let ts = t0 + 0.05 + Double(f) * (1.0 / 30.0)
            let tel = V3ClipFrameTelemetry(
                s1State: "in_vehicle", motionEma: 4.5, upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 2.0,
                actConf: 0.9, rawActConf: 0.98, oodConf: 0.95, rawNeuralRiskProb: 0.05,
                fsmActive: true, fsmDryRun: false, fsmTag: "pos:aac_test", fsmAction: nil,
                mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
                audio: audioSnap
            )
            recorder.appendFrameIfDue(pixelBuffer: pb, nowTs: ts, telemetry: tel)
            pcm.withUnsafeBufferPointer { ptr in
                recorder.appendAudioPCM(
                    pcm: ptr.baseAddress!, samplesPerChannel: samplesPerPkt,
                    channels: 2, sampleRate: 48_000, nowTs: ts + 0.005
                )
            }
            Thread.sleep(forTimeInterval: 0.005)
        }

        // 3) Finalize clip cleanly and verify post-stop PCM drop safety
        final class StopBox: @unchecked Sendable {
            let lock = NSLock()
            var meta: V3LiveClipMeta?
            var done = false
        }
        let box = StopBox()
        Task.detached {
            let res = await recorder.stop(stopReason: "test_complete")
            box.lock.withLock {
                box.meta = res.meta
                box.done = true
            }
        }
        let deadline = Date().addingTimeInterval(10.0)
        while Date() < deadline {
            if box.lock.withLock({ box.done }) { break }
            Thread.sleep(forTimeInterval: 0.01)
        }
        // Post-stop audio packets must be safely ignored
        pcm.withUnsafeBufferPointer { ptr in
            recorder.appendAudioPCM(pcm: ptr.baseAddress!, samplesPerChannel: samplesPerPkt, channels: 2, sampleRate: 48_000)
        }

        let meta = box.lock.withLock { box.meta }
        try requireTrue(meta != nil && meta!.ok, "Expected finalized clip meta.ok == true, got \(String(describing: meta?.error))")
        try requireTrue(meta!.frameCount == 18, "Expected 18 video frames, got \(meta!.frameCount)")
        try requireTrue(meta!.hasAudio, "Expected meta.hasAudio == true for clip with stereo PCM packets")

        // 4) Inspect finalized MP4 with AVURLAsset -> MUST contain BOTH .video AND .audio AAC tracks!
        let asset = AVURLAsset(url: URL(fileURLWithPath: startRes.clipPath))
        let videoTracks = asset.tracks(withMediaType: .video)
        let audioTracks = asset.tracks(withMediaType: .audio)
        try requireTrue(videoTracks.count == 1, "Expected 1 video track in clip.mp4, got \(videoTracks.count)")
        try requireTrue(audioTracks.count == 1, "Expected 1 AAC audio track in clip.mp4, got \(audioTracks.count)")
        let audioDur = CMTimeGetSeconds(audioTracks[0].timeRange.duration)
        print("[Stage5.6.5 ClipAAC] video=\(videoTracks.count) audio=\(audioTracks.count) audioDur=\(String(format: "%.3f", audioDur))s")
        try requireTrue(audioDur >= 0.25, "Expected AAC audio track duration >= 0.25s, got \(audioDur)s")

        // 5) Verify telemetry.jsonl includes serialized obs.audio
        let telText = try String(contentsOfFile: startRes.telemetryPath, encoding: .utf8)
        let firstLine = telText.split(separator: "\n").first.map(String.init) ?? ""
        let obj = try JSONSerialization.jsonObject(with: Data(firstLine.utf8)) as? [String: Any]
        let aud = obj?["audio"] as? [String: Any]
        try requireTrue((aud?["topEvent"] as? String) == "tire_screech", "telemetry.jsonl missing audio.topEvent == tire_screech")
        try requireTrue(((aud?["tireScreech"] as? Double) ?? 0.0) >= 0.85, "telemetry.jsonl missing audio.tireScreech >= 0.85")
    }
}

#if !canImport(XCTest)
@Suite("LiveClip60FPSAndOptAPITests")
struct LiveClip60FPSAndOptAPISwiftTestingBridge {
    @Test func liveClipConfigDefaultsTo60FPSAndEncodes60UniqueFrames() throws {
        try LiveClip60FPSAndOptAPITests().testLiveClipConfigDefaultsTo60FPSAndEncodes60UniqueFrames()
    }

    @Test func stage4FullModelTelemetrySerializationToJsonl() throws {
        try LiveClip60FPSAndOptAPITests().testStage4FullModelTelemetrySerializationToJsonl()
    }

    @Test func extractImageAndMatchImagePositiveExceedsNegativeByOver040() throws {
        try LiveClip60FPSAndOptAPITests().testExtractImageAndMatchImagePositiveExceedsNegativeByOver040()
    }

    @Test func aiSlotHardwareSafetyGuardRejectsProtectedSlotsAndAllows2To6() throws {
        try LiveClip60FPSAndOptAPITests().testAISlotHardwareSafetyGuardRejectsProtectedSlotsAndAllows2To6()
    }

    @Test func httpServerEndToEndOptAPIsRunSkillAndHelpDocs() throws {
        try LiveClip60FPSAndOptAPITests().testHTTPServerEndToEndOptAPIsRunSkillAndHelpDocs()
    }

    @Test func stage565LiveClipRecorderStereoAACAudioTrackAndPreVideoSafety() throws {
        try LiveClip60FPSAndOptAPITests().testStage565LiveClipRecorderStereoAACAudioTrackAndPreVideoSafety()
    }
}
#endif

@_cdecl("ps5_run_clip60_and_opt_api_tests")
public func ps5_run_clip60_and_opt_api_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("LiveClip60FPSAndOptAPITests.testLiveClipConfigDefaultsTo60FPSAndEncodes60UniqueFrames", {
            try LiveClip60FPSAndOptAPITests().testLiveClipConfigDefaultsTo60FPSAndEncodes60UniqueFrames()
        }),
        ("LiveClip60FPSAndOptAPITests.testStage4FullModelTelemetrySerializationToJsonl", {
            try LiveClip60FPSAndOptAPITests().testStage4FullModelTelemetrySerializationToJsonl()
        }),
        ("LiveClip60FPSAndOptAPITests.testExtractImageAndMatchImagePositiveExceedsNegativeByOver040", {
            try LiveClip60FPSAndOptAPITests().testExtractImageAndMatchImagePositiveExceedsNegativeByOver040()
        }),
        ("LiveClip60FPSAndOptAPITests.testAISlotHardwareSafetyGuardRejectsProtectedSlotsAndAllows2To6", {
            try LiveClip60FPSAndOptAPITests().testAISlotHardwareSafetyGuardRejectsProtectedSlotsAndAllows2To6()
        }),
        ("LiveClip60FPSAndOptAPITests.testHTTPServerEndToEndOptAPIsRunSkillAndHelpDocs", {
            try LiveClip60FPSAndOptAPITests().testHTTPServerEndToEndOptAPIsRunSkillAndHelpDocs()
        }),
        ("LiveClip60FPSAndOptAPITests.testStage565LiveClipRecorderStereoAACAudioTrackAndPreVideoSafety", {
            try LiveClip60FPSAndOptAPITests().testStage565LiveClipRecorderStereoAACAudioTrackAndPreVideoSafety()
        })
    ]
    var failed = 0
    for (name, fn) in cases {
        do {
            try fn()
            print("✅ PASS \(name)")
        } catch {
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    fflush(stdout)
    return failed == 0 ? 0 : 1
}
