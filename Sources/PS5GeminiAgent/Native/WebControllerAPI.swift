// WebControllerAPI.swift — Public Agent-Friendly Web DualSense Controller API & Self-Documenting `/help` Specs
// Supports timed button holds, analog left/right stick (x, y), analog L2/R2 trigger force (0.0..1.0),
// non-blocking 60Hz multi-step sequences, automatic release on expiry, and P0 physical DualSense abort.

import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

public struct WebControllerStep: Sendable {
    public let lx: Double       // -1.0 (left) .. +1.0 (right)
    public let ly: Double       // -1.0 (up/forward) .. +1.0 (down/back)
    public let rx: Double       // -1.0 (left) .. +1.0 (right)
    public let ry: Double       // -1.0 (up) .. +1.0 (down)
    public let r2: Double       //  0.0 .. 1.0 (analog trigger force)
    public let l2: Double       //  0.0 .. 1.0 (analog trigger force)
    public let buttons: [String]
    public let durationSec: Double

    public static let validButtons: Set<String> = [
        "cross", "circle", "square", "triangle",
        "l1", "r1", "l2", "r2", "l3", "r3",
        "dpad_up", "dpad_down", "dpad_left", "dpad_right",
        "options", "share", "create", "touchpad", "ps"
    ]

    public init(
        lx: Double = 0,
        ly: Double = 0,
        rx: Double = 0,
        ry: Double = 0,
        r2: Double = 0,
        l2: Double = 0,
        buttons: [String] = [],
        durationSec: Double = 0.30
    ) {
        self.lx = max(-1.0, min(1.0, lx))
        self.ly = max(-1.0, min(1.0, ly))
        self.rx = max(-1.0, min(1.0, rx))
        self.ry = max(-1.0, min(1.0, ry))
        self.r2 = max(0.0, min(1.0, r2))
        self.l2 = max(0.0, min(1.0, l2))
        self.buttons = buttons
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .filter { Self.validButtons.contains($0) }
        self.durationSec = max(0.02, min(15.0, durationSec))
    }

    public static func parse(from dict: [String: Any]) -> WebControllerStep {
        func dbl(_ key: String, fallback: Double = 0) -> Double {
            if let d = dict[key] as? Double { return d }
            if let n = dict[key] as? NSNumber { return n.doubleValue }
            return fallback
        }
        var lx = dbl("lx")
        var ly = dbl("ly")
        if let ls = dict["leftStick"] as? [String: Any] {
            if let x = ls["x"] as? NSNumber { lx = x.doubleValue }
            if let y = ls["y"] as? NSNumber { ly = y.doubleValue }
        }
        var rx = dbl("rx")
        var ry = dbl("ry")
        if let rs = dict["rightStick"] as? [String: Any] {
            if let x = rs["x"] as? NSNumber { rx = x.doubleValue }
            if let y = rs["y"] as? NSNumber { ry = y.doubleValue }
        }
        let r2 = dbl("r2")
        let l2 = dbl("l2")
        var btns: [String] = []
        if let arr = dict["buttons"] as? [String] {
            btns.append(contentsOf: arr)
        }
        if let single = dict["button"] as? String, !single.isEmpty {
            btns.append(single)
        }
        if let key = dict["key"] as? String, !key.isEmpty {
            btns.append(key)
        }
        let dur = dbl("duration", fallback: dbl("durationSec", fallback: 0.30))
        return WebControllerStep(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: btns, durationSec: dur)
    }

    public func toDictionary() -> [String: Any] {
        [
            "lx": (lx * 1000).rounded() / 1000,
            "ly": (ly * 1000).rounded() / 1000,
            "rx": (rx * 1000).rounded() / 1000,
            "ry": (ry * 1000).rounded() / 1000,
            "r2": (r2 * 1000).rounded() / 1000,
            "l2": (l2 * 1000).rounded() / 1000,
            "buttons": buttons,
            "duration": (durationSec * 1000).rounded() / 1000
        ]
    }
}

// MARK: - Strict Hardware Safety Guard & Deterministic AI Fixture Slot Loader (`POST /api/v3/fixture/load_ai_slot`)

public enum AIFixtureSlotGuardError: LocalizedError, Equatable, Sendable {
    case invalidPayload(String)
    case protectedSlot(slot: Int)

    public static let protectedMessage = "Slot 1 (autosave) and Slots >= 7 (user saves) are strictly protected"

    public var httpStatus: String {
        switch self {
        case .invalidPayload:
            return "400 Bad Request"
        case .protectedSlot:
            return "403 Forbidden"
        }
    }

    public var statusCode: Int {
        switch self {
        case .invalidPayload:
            return 400
        case .protectedSlot:
            return 403
        }
    }

    public var errorDescription: String? {
        switch self {
        case .invalidPayload(let detail):
            return detail
        case .protectedSlot:
            return Self.protectedMessage
        }
    }
}

public enum AIFixtureSlotLoader {
    public static let allowedSlots: ClosedRange<Int> = 2...6

    /// Strict hardware safety guard: rejects any `slot < 2 || slot > 6` with 403 Forbidden, and NEVER saves.
    @discardableResult
    public static func validateSlot(_ slot: Int) throws -> Int {
        guard allowedSlots.contains(slot) else {
            throw AIFixtureSlotGuardError.protectedSlot(slot: slot)
        }
        return slot
    }

    /// Parses and validates `{"slot": N}` from HTTP JSON payload.
    public static func validateJSON(_ json: [String: Any]) throws -> Int {
        guard let raw = json["slot"] else {
            throw AIFixtureSlotGuardError.invalidPayload("Missing required integer field 'slot' (allowed AI slots: 2..6)")
        }
        if let num = raw as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() {
                throw AIFixtureSlotGuardError.invalidPayload("Field 'slot' must be an integer in 2..6, not a boolean")
            }
            let d = num.doubleValue
            guard d.isFinite, d.rounded() == d else {
                throw AIFixtureSlotGuardError.invalidPayload("Field 'slot' must be an integer in 2..6")
            }
            return try validateSlot(num.intValue)
        }
        if let i = raw as? Int {
            return try validateSlot(i)
        }
        throw AIFixtureSlotGuardError.invalidPayload("Field 'slot' must be an integer in 2..6")
    }

    /// Enqueues Pause -> Game -> Load Game -> step down `(slot - 1)` rows (0.12s taps with 0.45s gaps) -> confirm Load.
    /// NEVER selects Row 0 (Save Game) inside the Game submenu!
    public static func buildLoadSlotSteps(slot: Int) throws -> [WebControllerStep] {
        let validSlot = try validateSlot(slot)
        var steps: [WebControllerStep] = [
            // 1. Open Pause Menu (default highlight Row 0: Map / 地圖)
            WebControllerStep(buttons: ["options"], durationSec: 0.18),
            WebControllerStep(buttons: [], durationSec: 1.35),
            // 2. Step down 1 row to Row 1: Game / 遊戲 -> enter submenu
            WebControllerStep(buttons: ["dpad_down"], durationSec: 0.12),
            WebControllerStep(buttons: [], durationSec: 0.45),
            WebControllerStep(buttons: ["cross"], durationSec: 0.18),
            WebControllerStep(buttons: [], durationSec: 1.10),
            // 3. Inside Game submenu, Row 0 is Save Game (儲存遊戲) — step down 1 row to Row 1: Load Game (載入遊戲)
            WebControllerStep(buttons: ["dpad_down"], durationSec: 0.12),
            WebControllerStep(buttons: [], durationSec: 0.45),
            WebControllerStep(buttons: ["cross"], durationSec: 0.18),
            WebControllerStep(buttons: [], durationSec: 2.00)
        ]
        // 4. Inside Load Game list, Row 1 is Slot 1 (Autosave). Step down (validSlot - 1) rows (0.12s taps, 0.45s gaps).
        for _ in 0..<(validSlot - 1) {
            steps.append(WebControllerStep(buttons: ["dpad_down"], durationSec: 0.12))
            steps.append(WebControllerStep(buttons: [], durationSec: 0.45))
        }
        // 5. Select target slot -> settle confirmation modal -> confirm Load
        steps.append(WebControllerStep(buttons: ["cross"], durationSec: 0.18))
        steps.append(WebControllerStep(buttons: [], durationSec: 1.50))
        steps.append(WebControllerStep(buttons: ["cross"], durationSec: 0.18))
        steps.append(WebControllerStep(buttons: [], durationSec: 0.30))
        return steps
    }
}

// MARK: - Pure-CPU Offline Disk Image Feature Extraction & Batch Matching (`0% Metal GPU`)

public enum V3OfflineImageFeatureError: LocalizedError, Equatable, Sendable {
    case invalidRequest(String)
    case fileNotFound(String)
    case decodeFailed(String)

    public var httpStatus: String {
        switch self {
        case .invalidRequest:
            return "400 Bad Request"
        case .fileNotFound:
            return "404 Not Found"
        case .decodeFailed:
            return "400 Bad Request"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let msg), .fileNotFound(let msg), .decodeFailed(let msg):
            return msg
        }
    }
}

public enum V3OfflineImageFeatureAPI {
    private static func round4(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 10000.0).rounded() / 10000.0
    }

    private static func round2(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 100.0).rounded() / 100.0
    }

    public static func parseROI(from raw: Any?, fallback: [Double] = [0.35, 0.35, 0.65, 0.65]) throws -> [Double] {
        guard let raw else { return fallback }
        let values: [Double]
        if let nums = raw as? [NSNumber] {
            values = nums.map { $0.doubleValue }
        } else if let dbls = raw as? [Double] {
            values = dbls
        } else {
            throw V3OfflineImageFeatureError.invalidRequest("'roi' must be an array of 4 numbers [x0, y0, x1, y1]")
        }
        guard values.count >= 4, values.prefix(4).allSatisfy({ $0.isFinite }) else {
            throw V3OfflineImageFeatureError.invalidRequest("'roi' requires 4 finite numbers [x0, y0, x1, y1]")
        }
        let x0 = max(0.0, min(0.99, values[0]))
        let y0 = max(0.0, min(0.99, values[1]))
        let x1 = max(0.01, min(1.0, values[2]))
        let y1 = max(0.01, min(1.0, values[3]))
        guard x1 > x0, y1 > y0 else {
            throw V3OfflineImageFeatureError.invalidRequest("'roi' must satisfy x1 > x0 and y1 > y0")
        }
        return [x0, y0, x1, y1]
    }

    /// Loads a local JPEG/PNG image via `CGImageSource` directly into a 32-bit BGRA `CVPixelBuffer` on CPU (0% Metal GPU).
    public static func loadBGRAPixelBuffer(atPath rawPath: String, projectDir: String? = nil) throws -> CVPixelBuffer {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw V3OfflineImageFeatureError.invalidRequest("Image path cannot be empty")
        }
        let url: URL
        if trimmed.hasPrefix("/") {
            url = URL(fileURLWithPath: trimmed).standardizedFileURL
        } else if let projectDir, !projectDir.isEmpty {
            url = URL(fileURLWithPath: projectDir).appendingPathComponent(trimmed).standardizedFileURL
        } else {
            url = URL(fileURLWithPath: trimmed).standardizedFileURL
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw V3OfflineImageFeatureError.fileNotFound("Image file not found: \(url.path)")
        }
        let srcOpts: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, srcOpts as CFDictionary) else {
            throw V3OfflineImageFeatureError.decodeFailed("Failed to decode image via CGImageSource: \(url.path)")
        }
        let w = cgImage.width
        let h = cgImage.height
        guard w >= 16, h >= 16 else {
            throw V3OfflineImageFeatureError.decodeFailed("Image too small (\(w)x\(h)): \(url.path)")
        }

        var pbOut: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            w,
            h,
            kCVPixelFormatType_32BGRA,
            nil,
            &pbOut
        )
        guard status == kCVReturnSuccess, let pb = pbOut else {
            throw V3OfflineImageFeatureError.decodeFailed("CVPixelBufferCreate failed (status=\(status)) for \(url.path)")
        }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let baseAddr = CVPixelBufferGetBaseAddress(pb) else {
            throw V3OfflineImageFeatureError.decodeFailed("CVPixelBufferGetBaseAddress returned nil for \(url.path)")
        }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: baseAddr,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw V3OfflineImageFeatureError.decodeFailed("CGContext BGRA initialization failed for \(url.path)")
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return pb
    }

    /// Implements `POST /api/v3/fsm/extract_image` (~5ms pure CPU).
    public static func extractFromDisk(
        json: [String: Any],
        matcher: V3MinimalCPUFeatureMatcher,
        projectDir: String? = nil
    ) throws -> [String: Any] {
        let t0 = CFAbsoluteTimeGetCurrent()
        let posPath = ((json["posPath"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !posPath.isEmpty else {
            throw V3OfflineImageFeatureError.invalidRequest("Missing required string field 'posPath'")
        }
        var negPaths: [String] = []
        if let arr = json["negPaths"] as? [String] {
            negPaths = arr.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        } else if let single = json["negPath"] as? String, !single.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            negPaths = [single.trimmingCharacters(in: .whitespacesAndNewlines)]
        }
        let roi = try parseROI(from: json["roi"])
        let sigId = ((json["id"] as? String) ?? "qte_feature_v1").trimmingCharacters(in: .whitespacesAndNewlines)

        let posPB = try loadBGRAPixelBuffer(atPath: posPath, projectDir: projectDir)
        guard var sig = matcher.extractSignature(frame: posPB, roi: roi, sigId: sigId) else {
            throw V3OfflineImageFeatureError.decodeFailed("Failed to extract feature signature from posPath: \(posPath)")
        }

        if let customWeights = json["weights"] as? [String: Any] {
            var mergedWeights = (sig["weights"] as? [String: Double]) ?? [
                "brightCore": 0.20,
                "chromaTint": 0.25,
                "radialContrast": 0.25,
                "patchNCC": 0.30
            ]
            for key in ["brightCore", "chromaTint", "radialContrast", "patchNCC"] {
                if let n = customWeights[key] as? NSNumber, n.doubleValue.isFinite, n.doubleValue >= 0 {
                    mergedWeights[key] = round4(n.doubleValue)
                } else if let d = customWeights[key] as? Double, d.isFinite, d >= 0 {
                    mergedWeights[key] = round4(d)
                }
            }
            sig["weights"] = mergedWeights
        }

        let posDetail = matcher.matchDetailed(frame: posPB, roi: roi, sig: sig)
        let posScore = round4(posDetail.score)

        var negScores: [Double] = []
        var negDetails: [[String: Any]] = []
        negScores.reserveCapacity(negPaths.count)
        negDetails.reserveCapacity(negPaths.count)
        for np in negPaths {
            let negPB = try loadBGRAPixelBuffer(atPath: np, projectDir: projectDir)
            let detail = matcher.matchDetailed(frame: negPB, roi: roi, sig: sig)
            let s = round4(detail.score)
            negScores.append(s)
            var dDict = detail.toDictionary()
            dDict["imagePath"] = np
            negDetails.append(dDict)
        }

        let maxNegScore = negScores.max() ?? 0.0
        let minMargin = round4(posScore - maxNegScore)
        let totalMs = round2((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)

        return [
            "ok": true,
            "posPath": posPath,
            "negPaths": negPaths,
            "roi": roi,
            "sig": sig,
            "posScore": posScore,
            "posDetail": posDetail.toDictionary(),
            "negScores": negScores,
            "negDetails": negDetails,
            "maxNegScore": round4(maxNegScore),
            "minMargin": minMargin,
            "suggestedThreshold": round4((posScore + maxNegScore) * 0.5),
            "computeMs": totalMs
        ]
    }

    /// Implements `POST /api/v3/fsm/match_image` (single `imagePath` or batch `imagePaths`, pure CPU).
    public static func matchOnDisk(
        json: [String: Any],
        matcher: V3MinimalCPUFeatureMatcher,
        projectDir: String? = nil
    ) throws -> [String: Any] {
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let sig = json["sig"] as? [String: Any], !sig.isEmpty else {
            throw V3OfflineImageFeatureError.invalidRequest("Missing required non-empty object field 'sig'")
        }
        let fallbackROI: [Double] = {
            if let arr = sig["roi"] as? [NSNumber], arr.count >= 4 { return arr.prefix(4).map { $0.doubleValue } }
            if let arr = sig["defaultRoi"] as? [NSNumber], arr.count >= 4 { return arr.prefix(4).map { $0.doubleValue } }
            if let arr = sig["defaultRoi"] as? [Double], arr.count >= 4 { return Array(arr.prefix(4)) }
            return [0.35, 0.35, 0.65, 0.65]
        }()
        let roi = try parseROI(from: json["roi"], fallback: fallbackROI)

        if let rawBatch = json["imagePaths"] as? [String] {
            let paths = rawBatch.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            guard !paths.isEmpty else {
                throw V3OfflineImageFeatureError.invalidRequest("'imagePaths' array cannot be empty")
            }
            var results: [[String: Any]] = []
            var scores: [Double] = []
            results.reserveCapacity(paths.count)
            scores.reserveCapacity(paths.count)
            for p in paths {
                let pb = try loadBGRAPixelBuffer(atPath: p, projectDir: projectDir)
                let detail = matcher.matchDetailed(frame: pb, roi: roi, sig: sig)
                var item = detail.toDictionary()
                item["imagePath"] = p
                results.append(item)
                scores.append(round4(detail.score))
            }
            var payload: [String: Any] = [
                "ok": true,
                "count": results.count,
                "roi": roi,
                "scores": scores,
                "results": results,
                "computeMs": round2((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
            ]
            if results.count == 1, let first = results.first {
                for (k, v) in first where payload[k] == nil {
                    payload[k] = v
                }
            }
            return payload
        }

        let singlePath = ((json["imagePath"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !singlePath.isEmpty else {
            throw V3OfflineImageFeatureError.invalidRequest("Provide either 'imagePath' (string) or 'imagePaths' (string[])")
        }
        let pb = try loadBGRAPixelBuffer(atPath: singlePath, projectDir: projectDir)
        let detail = matcher.matchDetailed(frame: pb, roi: roi, sig: sig)
        var payload = detail.toDictionary()
        payload["ok"] = true
        payload["imagePath"] = singlePath
        payload["roi"] = roi
        return payload
    }
}

public enum WebControllerHelpDocs {
    public static func indexMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Local HTTP API Help (port :\(port))

        All endpoints run on `http://127.0.0.1:\(port)` (and LAN IP on port `\(port)`).
        Append `?format=json` (or header `Accept: application/json`) to any `/help/*` route for machine-readable JSON.

        ## Help Topics
        - `GET /help` — This index
        - `GET /help/control` — Public Web DualSense Controller API (buttons, sticks, L2/R2 analog force, timed holds & sequences)
        - `GET /help/fsm` — Minimal Core v0.1 Dual-Slot JavaScriptCore FSM API (hot-reload, rollback, live pure-CPU `cv.match`)
        - `GET /help/status` — Live status, V3 telemetry, configuration switches, and raw frame capture (`/api/frame.jpg`)

        ## Quick Endpoint Map
        | Method & Path | Description |
        |---|---|
        | `POST /api/control` | Send timed DualSense input (buttons + `lx/ly` + `rx/ry` + `r2/l2` force + `duration`, or `steps[]` sequence) |
        | `POST /api/control/release` | Immediately release all buttons, sticks, triggers and cancel any queued steps |
        | `GET /api/control/status` | Inspect active Web Controller hold, remaining duration, and P0 human takeover state |
        | `GET /api/v3/fsm/status` | Inspect Minimal Core v0.1 dual-slot FSM status and last match diagnostics |
        | `GET /api/v3/fsm/graph` | Return static SF/GF Call Graph (`config/fsm/fsm_call_graph.json`) overlaid with live `activeCallStack`, `lastTag`, and `guardFlags` |
        | `GET /api/v3/fsm/graph.html` | Serve standalone interactive SF/GF Call Graph & Live Node Editor web UI directly from `:8766` (zero CORS) |
        | `GET /api/v3/fsm/overrides` | Read current live FSM node overrides (`config/fsm/fsm_node_overrides.json`: `nodeParams`, `stageMasks`, `customConditions`) |
        | `POST /api/v3/fsm/overrides` | Persist & live-inject `globalThis.__FSM_OVERRIDES__` into active 60Hz `JSContext` with zero coroutine restart (supports `OPTIONS` CORS preflight) |
        | `POST /api/v3/fsm/load` | Atomically hot-reload Slot 2 dynamic JS task (Slot 1 `static_guards.js` is immutable) |
        | `POST /api/v3/fsm/rollback` | Roll back Slot 2 dynamic JS task to previous version |
        | `POST /api/v3/fsm/stop` | Deactivate active Minimal FSM task |
        | `POST /api/v3/fsm/match` | Run pure-CPU `cv.match(roi, sig)` on the live raw PS5 frame (0% Metal GPU) |
        | `POST /api/v3/fsm/extract` | Extract a compact QTE/prompt feature signature JSON directly from the live `CVPixelBuffer` (~5ms CPU, 0% Metal GPU) |
        | `POST /api/v3/fsm/extract_image` | Extract signature from local JPEG/PNG `posPath`, score against `negPaths`, and return `sig`, `posScore`, `negScores`, `minMargin` (~5ms CPU) |
        | `POST /api/v3/fsm/match_image` | Run exact Swift `V3MinimalCPUFeatureMatcher` on disk `imagePath` or batch `imagePaths` (`score`, `patchNCC`, `brightCoreRatio`, `radialContrast`, `chromaRatio`, `peakX`, `peakY`) |
        | `POST /api/v3/fsm/run_skill` | Unit-test a single registered SF (`skill`, `cfg`, `timeoutSec`, `record60fpsLabel`) with `stepMode`-like auto-stop & `lastReturnValue` |
        | `POST /api/v3/fixture/load_ai_slot` | Load AI fixture save slot `2..6` via Pause -> Game -> Load Game (`HTTP 403` guard protects Slot 1 autosave & Slots >= 7 user saves; NEVER saves) |
        | `GET /api/v3/debug/window` | Inspect live 30s sliding-window ring buffer telemetry + summary stats (`?sec=30`, 0% Metal GPU) |
        | `POST /api/v3/debug/window/dump` | Dump the past N seconds (`{"sec": 30, "reason": "..."}`) of telemetry + JPEG frames to `world_model/v3_live_audit/debug_windows/` |
        | `GET /api/v3/status` | Full V3 telemetry, S1 state, FPS, OCR, watchdog K1-K5, `autoStartMinimalFSM`, and `minimalFSM` status |
        | `POST /api/v3/config` | Toggle runtime config (`vlmAssistEnabled`, `vlmMapAndSellOnly`, `intentStageLockEnabled`, `autoStartMinimalFSM`, `defaultMinimalFSMEntrySkill`, `legacyRuleBasedEnabled`) |
        | `GET /api/v3/rules` | Inspect V3 Rule Engine active/shadow/off modes & fire counts |
        | `POST /api/v3/rules` | Toggle a V3 rule mode (`{"id": "...", "mode": "active|shadow|off"}`) or `{"action": "reset_stats"}` |
        | `POST /api/v3/goal` | Set S2 intent planner goal (`{"goal": "steal_and_sell_car"}`) |
        | `GET /api/v3/depth.jpg` | Latest V3 depth preview JPEG |
        | `GET /api/v3/semseg.jpg` | Latest V3 semantic segmentation preview JPEG |
        | `POST /api/v3/record/start` | Start V3 H.264 HUD + JSONL rollout recording |
        | `POST /api/v3/record/stop` | Stop V3 rollout recording and return run summary |
        | `POST /api/v3/clip/record` | Start timed 0%-HUD native H.264 clip + telemetry recording (`durationSec`, `fps`, `label`, `sampleMode`, `stepMode`) |
        | `POST /api/v3/clip/stop` | Stop active native clip recording immediately and finalize `clip.mp4` + `meta.json` |
        | `GET /api/v3/clip/status` | Inspect native clip recorder state (`recording`, `elapsedSec`, `frameCount`, `lastClipPath`, `lastMeta`) |
        | `GET /api/frame.jpg` | Capture latest live PS5 frame as JPEG (0% HUD) |
        | `POST /api/action` | Session actions (`connect`, `disconnect`, `start_ai`, `stop_ai`, `release_all`) |
        """
    }

    public static func indexJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "service": "PS5 AI Studio Local API",
            "baseUrl": "http://127.0.0.1:\(port)",
            "helpTopics": [
                ["path": "/help", "summary": "Master API index"],
                ["path": "/help/control", "summary": "Web DualSense Controller API (timed holds, sticks, L2/R2 analog force, sequences)"],
                ["path": "/help/fsm", "summary": "Minimal Core v0.1 Dual-Slot JS FSM API (hot-reload, rollback, live cv.match)"],
                ["path": "/help/status", "summary": "V3 status, config toggles, native 0%-HUD clip recording (/api/v3/clip/*), live JPEG frame capture, session actions"]
            ]
        ]
    }

    public static func controlMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Web DualSense Controller API (`GET /help/control`)

        Public 60Hz controller injection API designed for autonomous agents and scripts.
        - **Automatic Release**: Every hold automatically returns to neutral (`0`) when `duration` expires.
        - **P0 Physical DualSense Safety**: If a human touches the physical DualSense controller, any active Web Controller hold/sequence is immediately aborted and human input takes 100% priority.
        - **Max Safety Bounds**: Single step `duration` is clamped to `0.02 .. 15.0` seconds; total `steps[]` sequence is capped at `30.0` seconds.

        ## Endpoints
        1. `POST /api/control` — Execute a single timed hold or a multi-step timed sequence.
        2. `POST /api/control/release` (or `DELETE /api/control`) — Immediately release all buttons/sticks/triggers and clear queue.
        3. `GET /api/control/status` — Check active hold, remaining seconds, queued step count, and `humanTakeover`.

        ## Field Specification (`POST /api/control`)
        | Field | Type | Range / Values | Notes |
        |---|---|---|---|
        | `buttons` | `string[]` | See valid button list below | Simultaneous button holds (alias: `button` or `key` for single string) |
        | `lx` | `number` | `-1.0` (left) .. `+1.0` (right) | Left stick X axis (alias: `leftStick.x`) |
        | `ly` | `number` | `-1.0` (UP/forward) .. `+1.0` (DOWN/back) | Left stick Y axis (`-1.0` = walk forward, alias: `leftStick.y`) |
        | `rx` | `number` | `-1.0` (left) .. `+1.0` (right) | Right stick X axis (camera / lockpick, alias: `rightStick.x`) |
        | `ry` | `number` | `-1.0` (UP) .. `+1.0` (DOWN) | Right stick Y axis (alias: `rightStick.y`) |
        | `r2` | `number` | `0.0` (released) .. `1.0` (full throttle) | Analog R2 trigger force (mapped to `0..255` at 60Hz) |
        | `l2` | `number` | `0.0` (released) .. `1.0` (full brake) | Analog L2 trigger force (mapped to `0..255` at 60Hz) |
        | `duration` | `number` | `0.02` .. `15.0` sec (default `0.30`) | Hold duration before auto-release (alias: `durationSec`; `0` releases immediately) |
        | `mode` | `string` | `"replace"` (default) or `"append"` | Replace current queue or append after pending steps |
        | `steps` | `object[]` | Array of step objects above | Non-blocking 60Hz timed macro sequence (total capped at `30.0s`) |

        ## Valid `buttons` Names
        `cross`, `circle`, `square`, `triangle`, `l1`, `r1`, `l2`, `r2`, `l3`, `r3`,
        `dpad_up`, `dpad_down`, `dpad_left`, `dpad_right`, `options`, `share`, `create`, `touchpad`, `ps`

        ## Examples

        ### 1. Long-press Triangle for 1.5s (e.g. Lockpick Door)
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"buttons": ["triangle"], "duration": 1.5}'
        ```

        ### 2. Walk Forward-Right with Left Stick for 2.0s
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"lx": 0.35, "ly": -0.90, "duration": 2.0}'
        ```

        ### 3. Drive with 75% R2 Throttle + Slight Left Steer for 1.2s
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"r2": 0.75, "lx": -0.25, "duration": 1.2}'
        ```

        ### 4. Timed Multi-Step Sequence (Hold Triangle 1.5s -> Wait 0.8s -> Turn Right Stick)
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"steps": [{"buttons": ["triangle"], "duration": 1.5}, {"duration": 0.8}, {"rx": 0.95, "ry": 0.0, "duration": 0.6}]}'
        ```

        ### 5. Immediate Release / Abort
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control/release
        ```
        """
    }

    public static func controlJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "control",
            "baseUrl": "http://127.0.0.1:\(port)",
            "endpoints": [
                [
                    "method": "POST",
                    "path": "/api/control",
                    "summary": "Send single timed hold or multi-step timed sequence with auto-release",
                    "schema": [
                        "buttons": "string[] (optional, aliases: button, key)",
                        "lx": "number [-1.0..1.0], -1=left, +1=right (alias: leftStick.x)",
                        "ly": "number [-1.0..1.0], -1=up/forward, +1=down/back (alias: leftStick.y)",
                        "rx": "number [-1.0..1.0], -1=left, +1=right (alias: rightStick.x)",
                        "ry": "number [-1.0..1.0], -1=up, +1=down (alias: rightStick.y)",
                        "r2": "number [0.0..1.0] analog trigger force (0..255)",
                        "l2": "number [0.0..1.0] analog trigger force (0..255)",
                        "duration": "number [0.02..15.0] sec, default 0.30, 0=release (alias: durationSec)",
                        "mode": "'replace' (default) | 'append'",
                        "steps": "array of step objects above (total capped at 30.0s)"
                    ]
                ],
                ["method": "POST", "path": "/api/control/release", "summary": "Release all controls immediately and clear queue (also DELETE /api/control)"],
                ["method": "GET", "path": "/api/control/status", "summary": "Inspect active hold, remaining seconds, pending steps, and humanTakeover"]
            ],
            "validButtons": Array(WebControllerStep.validButtons).sorted(),
            "safety": [
                "autoReleaseOnExpiry": true,
                "singleStepMaxDurationSec": 15.0,
                "sequenceMaxTotalDurationSec": 30.0,
                "physicalDualSenseP0TakeoverAbortsQueue": true
            ],
            "examples": [
                "longPressTriangle": ["buttons": ["triangle"], "duration": 1.5],
                "walkForward": ["lx": 0.0, "ly": -0.9, "duration": 1.5],
                "analogThrottleSteer": ["r2": 0.75, "lx": -0.25, "duration": 1.2],
                "sequence": [
                    "steps": [
                        ["buttons": ["triangle"], "duration": 1.5],
                        ["duration": 0.8],
                        ["rx": 0.95, "ry": 0.0, "duration": 0.6]
                    ]
                ]
            ]
        ]
    }

    public static func fsmMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Minimal Core v0.1 Dual-Slot FSM API (`GET /help/fsm`)

        - **Slot 1 (`config/fsm/static_guards.js`)**: Loaded read-only at startup; immutable via HTTP (enforces K2–K5 + 30s single-state hard cap with moving exemption).
        - **Slot 2 (`task.js`)**: Atomically hot-reloadable ES6 Generator Coroutine (`function* (ctx, cfg)`) running in macOS `JavaScriptCore` at 60Hz (0% Metal GPU).

        ## Endpoints
        - `GET /api/v3/fsm/status` — Inspect active script, `entrySkill`, `dryRun`, step count, last `action`, `guardFlags`, `emergencyStop`, `stopReason`, and last `cv.match` diagnostics.
        - `GET /api/v3/fsm/graph` — Load static SF/GF call graph (`config/fsm/fsm_call_graph.json`, or fallback to live registered skills) overlaid with live `active`, `entrySkill`, `activeCallStack`, `lastTag`, `guardFlags`, and `emergencyStop`.
        - `GET /api/v3/fsm/graph.html` — Serve the zero-CDN interactive SF/GF Call Graph & Live Node Editor (`world_model/v3_live_audit/fsm_call_graph.html`) directly over HTTP on `:\(port)` with zero CORS issues.
        - `GET /api/v3/fsm/overrides` — Read current live node overrides (`config/fsm/fsm_node_overrides.json`) containing `nodeParams`, `stageMasks` (K6 button/axis allow-lists), and `customConditions`.
        - `POST /api/v3/fsm/overrides` (with `OPTIONS` CORS preflight) — Validate, persist to `config/fsm/fsm_node_overrides.json`, and immediately hot-inject `globalThis.__FSM_OVERRIDES__` into the running 60Hz `JSContext` without restarting the coroutine. Returns `{"ok": true, "overrides": {...}, "minimalFSM": {...}}`.
        - `POST /api/v3/fsm/load` — Atomically hot-reload Slot 2:
          - Body: `{"scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "entryCfg": {}, "active": true, "dryRun": false}`
          - Or inline JS: `{"scripts": ["..."], "entrySkill": "my_skill", "active": true, "dryRun": true}`
          - **Recommended Dry-Run Workflow**: Pass `"dryRun": true` first to validate your generator live against `obs` and inspect `/api/v3/fsm/status` without injecting controller actions, then reload with `"dryRun": false` once verified.
        - `POST /api/v3/fsm/rollback` — Roll back Slot 2 to previous working script (`{"entrySkill": "...", "active": true}`).
        - `POST /api/v3/fsm/stop` — Deactivate active Minimal FSM task.
        - `POST /api/v3/fsm/match` — Probe pure-CPU `cv.match(roi, sig)` on the live raw PS5 frame (`{"roi": [0.35,0.35,0.65,0.65], "sig": {...}}`).
        - `POST /api/v3/fsm/extract` — Extract a compact static feature signature JSON directly from the live PS5 `CVPixelBuffer` in ~5ms CPU (0% Metal GPU):
          - Body (all optional): `{"roi": [0.35, 0.35, 0.65, 0.65], "id": "qte_square_prompt_v1"}`
          - Response: `{"ok": true, "hasFrame": true, "sig": { "id", "version", "defaultRoi", "peakNorm", "brightCoreThreshold", "brightCoreTarget", "chromaTint", "radialContrast", "patchSize", "patchLuma", "weights", "gateBase", "weakThreshold", "matchThreshold", "lockThreshold" }}`
        - `POST /api/v3/fsm/extract_image` — Offline/local-disk feature extraction + positive/negative margin evaluation in ~5ms pure CPU (0% Metal GPU):
          - Body: `{"posPath": "/abs/path/pos.jpg", "negPaths": ["/abs/path/neg1.jpg"], "roi": [0.35, 0.35, 0.65, 0.65], "id": "prompt_v1", "weights": {"brightCore": 0.20, "chromaTint": 0.25, "radialContrast": 0.25, "patchNCC": 0.30}}`
          - Response: `{"ok": true, "sig": {...}, "posScore": 0.96, "negScores": [0.08], "minMargin": 0.88, "posDetail": {...}, "negDetails": [...]}`
        - `POST /api/v3/fsm/match_image` — Run exact Swift `V3MinimalCPUFeatureMatcher` on a local JPEG/PNG (`"imagePath"`) or batch (`"imagePaths"`):
          - Body: `{"imagePath": "/abs/path/frame.jpg", "roi": [0.35, 0.35, 0.65, 0.65], "sig": {...}}` (or `"imagePaths": [...]`)
          - Response: detailed diagnostics `{"ok": true, "score", "matched", "patchNCC", "brightCoreRatio", "radialContrast", "chromaRatio", "peakX", "peakY", "computeMs", "frameWidth", "frameHeight"}` (or `"results": [...]` + `"scores": [...]` for batch)
        - `POST /api/v3/fsm/run_skill` — Unit-test ONLY a single registered SF skill on live PS5 without running `main_loop`:
          - Body: `{"skill": "set_paynspray_waypoint", "cfg": {}, "timeoutSec": 20.0, "record60fpsLabel": "optional_clip_label", "wait": true}`
          - Runs `entrySkill = skill` with `stepMode`-like auto-stop (`stopAI()` + `minimalFSM.stop()`) when `taskDone` or `timeoutSec` expires, optionally records a 60 FPS native clip, and updates `/api/v3/fsm/status` + returns `lastReturnValue` & `recentTransitions.last`.
        - `POST /api/v3/fixture/load_ai_slot` — Deterministic AI save-slot fixture loader (`{"slot": 2}`):
          - **STRICT HARDWARE SAFETY GUARD**: Rejects any `slot < 2 || slot > 6` with **HTTP 403** (`"Slot 1 (autosave) and Slots >= 7 (user saves) are strictly protected"`), and **NEVER saves**.
          - Enqueues timed `webControlQueue` sequence: Pause -> Game -> Load Game -> step down `(slot - 1)` rows (`0.12s` taps, `0.45s` gaps) -> confirm Load.

        ## `ctx` Runtime Primitives (Passed to `function* skill(ctx, cfg)`)
        | Primitive | Type / Signature | Description |
        |---|---|---|
        | `ctx.obs` | `object` | Latest 60Hz sensory & neural observation snapshot (see schema below) |
        | `ctx.flags` | `object` | Static guard flags emitted by Slot 1 (`e.g. { k3NeedsHotwire: true }`) |
        | `ctx.cv.match(roi, sig)` | `(number[4], object) => number` | Pure-CPU `vImage` BGRA feature matcher on the live 0%-HUD frame; returns `0.0 .. 1.0` |
        | `yield* ctx.call(skillName, cfg)` | `generator delegation` | Compose registered skills up to max call depth `6` |

        ## `obs` Observation Schema (`ctx.obs`)
        | Field | Type | Range / Notes |
        |---|---|---|
        | `s1` | `string` | Primary V3 S1 state (`on_foot`, `in_vehicle`, `in_water`, `in_combat`, `menu`, `map`, `cutscene`, `loading`, `busted`, `indoors`, `unknown`) |
        | `motion` | `number` | dt-normalized center-crop luminance motion EMA |
        | `zDelta` | `number` | L2 latent state change between consecutive frames |
        | `dt` | `number` | Seconds since previous tick (clamped `1/120 .. 0.1`) |
        | `engineRunning` | `boolean` | Latched true once vehicle has moved under throttle |
        | `upperHoodLCR` | `number[3]` | Upper-Hood 3-sector depth clearance `[uL, uC, uR]` (`y in [30%..55%]`, 85th pct, `0=blocked .. 1=open`) |
        | `rawFrameDiff` | `number` | Raw 64×36 center-crop adjacent-frame luminance diff (`> 35.0` flags crash-cam cuts) |
        | `minimapDiff` | `number` | Traffic-immune bottom-left minimap pixel odometer (`32×18` ROI `[0.03..0.21, 0.78..0.94]` L1 diff; rolling `0.5s` max-of-nonzero-frame + `0.5s` anchor so 30fps-in-54Hz duplicates never alias to `0`; `< 1.2` flags wedged/stationary vehicle) |
        | `poleProx9` | `number[9]` | Windshield corridor (`y=[28%..62%], x=[10%..90%]`) per-bin 95th-pct near-depth proximity of `!roadSeg` pixels (`>= 0.65` flags thin utility poles / concrete pillars) |
        | `pillarCenterProx` | `number` | Central `[42%..58%]` strip non-road near-depth pillar proximity in `[0..1]` |
        | `minimapNearSteer` | `number` | Dual-band Mint-Cyan GPS NEAR-band lookahead steer in `[-1..+1]` |
        | `minimapFarSteer` | `number` | Dual-band Mint-Cyan GPS FAR-band (`80–200 ft` upcoming turn) lookahead steer in `[-1..+1]` |
        | `minimapTurnAhead` | `number` | Upcoming intersection turn severity in `[0..1]` (`>= 0.35` triggers early pre-braking & inside-lane positioning) |
        | `lane` | `object` | Stage-5/5.6.7 M4 Metal GPU 720p lane & curb sensor (`< 0.35 ms`, CPU fallback, highlight-safe night-only YCbCr shadow-lift when `Y_road < 0.22`): `{ rightLaneX [-1..1], yellowLineX [-1..1], yellowConf [0..1], laneWidth [0..1], laneConf [0..1], onSidewalkRisk [0..1], gpuMs, nightLiftBlend [0..1] }` |
        | `traffic` | `object` | Stage-5/5.3/5.6.1 SemSeg `Vehicle` + Depth traffic, multi-car blob tracker & Sedan-Only / Own-Red-SUV classifier (`< 0.06 ms` CPU): `{ vehProx9: number[9], leadCar: { present, cx [-1..1], width [0..1], dist [0..1], closingRate [-1..1] }, openLaneMask: [leftFree, centerFree, rightFree], cars: [{ cx, cy, w, h, dist, area, relVx, isParked, heightFrac, topY, aspectRatio, redFrac, yellowFrac, isOversizedCommercial, isYellowHeavyEquip, isOwnRedSuvRisk, isSedanCandidate }] (top-6 non-ego blobs), blindSpotLeft [0..1], blindSpotRight [0..1], parkedCarTarget: { present, cx, dist, area, isMovingFast, isSedanCandidate, isOversizedCommercial, isYellowHeavyEquip, isOwnRedSuvRisk, redFrac, yellowFrac } (hard-skips trucks/bulldozers/own Red SUV), egoCarVisible, egoCarCoverage [0..1], egoVehicle: { egoTallBoxy, egoRedFrac, egoYellowFrac, egoYellowHeavy, egoOwnRedSuvRisk, egoHeightFrac, egoTopY } }` |
        | `route` | `object` | Stage-5/5.5.2/5.6.1/5.6.4b minimap 4-point lookahead, destination lock, Pay 'n' Spray cooldown clock badge (`🕒`) & personal vehicle icon radar (`< 0.03 ms` CPU): `{ active, steer4: [s10, s25, s50, s80], turnAheadDeg [-180..180], destInMinimap, destBearing [-1..1], destDistNorm [0..1], destOnCooldown, personalCarVisible, personalCarDistNorm [0..1], personalCarBearing [-1..1] }` |
        | `minimapGeo` | `object` | Stage-5.2/5.6.4/5.6.6 minimap water & road radar (`< 0.03 ms` CPU, 1★+ red-wanted un-mixing, camera-up `0°` on-foot): `{ waterAhead [0..1], waterLeft [0..1], waterRight [0..1], roadAhead [0..1], landBearing [-1..1], landConf [0..1] }` |
        | `audio` | `object` | Stage-5.6.5/V3.4 real-time 48kHz vDSP acoustic event analyzer (`< 0.15 ms`/hop, 0% GPU) + `500ms`/`1s` peak-hold envelopes: `{ active, rmsDb [-80..0], engineRpm [0..1], tireScreech [0..1], siren [0..1], crashImpact [0..1], scrape [0..1], horn [0..1], npcYell [0..1], crashImpactPeak500ms [0..1], crashImpactPeak1s [0..1], scrapePeak500ms [0..1], scrapePeak1s [0..1], tireScreechPeak500ms [0..1], tireScreechPeak1s [0..1], topEvent ("none"|"crash"|"scrape"|"tire_screech"|"siren"|"npc_yell"|"horn") }` |
        | `actConf` | `number` | Concept C temperature-calibrated action confidence `pow(rawActConf, 12.478)` in `[0..1]` |
        | `rawActConf` | `number` | Uncalibrated neural `act_conf` in `[0..1]` |
        | `oodConf` | `number` | World-model latent-surprise OOD confidence in `[0..1]` |
        | `rawNeuralRiskProb` | `number` | Raw neural `risk_prob_cal` head output in `[0..1]` |
        | `egoSpeed` | `number` | V3.3 normalized forward ego speed from `ego_speed[0]` (`sigmoid` in `(0, 1)`; `0` = stopped, `~0.4–0.6` = cruise, `~0.95` = highway; fallback `0.0` on V3.0/V3.1) |
        | `closingRateC` | `number` | V3.3 center-sector depth closing rate from `ego_speed[1]` (`tanh` in `(-1, 1)`, supervised by `depthCue6[4]`; `+` approaching, `-` receding; fallback `0.0` on V3.0/V3.1) |
        | `depthCue6` | `number[6]` | V3.3 6D upper-hood inverse-depth cue `[uL, uC, uR, duL, duC, duR]`: `u*` in `[0, 1]` are stride-1 85th-pct raw inverse depth (larger = closer) on `y=[43..79)`, `x=[38..97)/[97..159)/[159..218)`; `du*` in `[-1, 1]` are causal `clamp((u - prevU)/clamp(dt, 0.015, 0.35), -3, 3)/3` (`[0,0,0]` on first frame/reset; fallback `[0,0,0,0,0,0]` on V3.0/V3.1) |
        | `flowMagMean` | `number` | V3.3 mean optical-flow magnitude across `flow_1f [1, 2, 18, 32]` (`mean(sqrt(u^2 + v^2))` over 576 cells, unitless `grid_sample [-1, 1]` displacement/step, `>= 0`; fallback `0.0` on V3.0/V3.1) |
        | `flowYawRate` | `number` | Stage-5.6.7b zero-bias 2-frame 1D Horizon Visual Gyro (`y in [12%..36%]` ZNCC `lag ±24px` + parabolic sub-pixel peak, `< 0.02 ms` CPU, `0%` GPU) in `[-1..+1]` (`> 0` yawing RIGHT matching `lx > 0`, `< 0` yawing LEFT, exact `0.000` when parked!) |
        | `flowFoeX` | `number` | Stage-5.6.7/5.6.7b normalized horizontal Focus of Expansion in `[-1..+1]` from `flow_1f` (stationary-gated to `0.000` when parked) |
        | `flowDiv` | `number` | Stage-5.6.7/5.6.7b radial optical-flow forward expansion / closing divergence `-(du/dx + dv/dy)` in `[-1..+1]` (`> 0` forward closing, `< 0` reversing; stationary-gated to `0.000` when parked) |
        | `modelVersion` | `string` | Active World Model version tag (e.g. `"V3.3-FlowWarp-PhysRisk"`, `"V3.1-EgoMemory-RoPE"`, `"V3-EgoMemory-RoPE"`, or `"V2.2-Final"`) |
        | `liveScore` | `number` | 1 Hz live expected-score vitality EMA `V(t) ∈ [0, 100]` (`>= 70` healthy, `40..69` caution, `< 40` survival zone) |
        | `liveScoreSlope10s` | `number` | 10-second vitality trend `V(t) - V(t-10)` (`< -12` signals rapid degradation) |
        | `scoreDropAlert` | `boolean` | `true` when `V(t) < 30` continuously for `>= 15s` |
        | `survivalRecommended` | `boolean` | `true` when `V(t) < 40 || liveScoreSlope10s < -12` (trigger survival/unstuck SF) |
        | `mlAct` | `object` | Current V3 neural policy suggestion `{ lx, ly, rx, ry, r2, l2, buttons, tag }` (passthrough default) |

        ## `yield action` Schema (Return Object from `yield { ... }`)
        | Field | Type | Range / Default |
        |---|---|---|
        | `lx`, `ly` | `number` | `-1.0 .. +1.0` (Left stick; `ly = -1.0` forward; default `0`) |
        | `rx`, `ry` | `number` | `-1.0 .. +1.0` (Right stick; default `0`) |
        | `r2`, `l2` | `number` | `0.0 .. 1.0` (Analog triggers; default `0`) |
        | `buttons` | `string[]` | Array of valid button names (`cross`, `circle`, `square`, `triangle`, `l1`, `r1`, `l3`, `r3`, `options`, `touchpad`, `dpad_*`; default `[]`) |
        | `tag` | `string` | State label tracked by Slot 1 K5 30s single-state guard (default `"fsm"`) |
        """
    }

    public static func fsmJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "fsm",
            "baseUrl": "http://127.0.0.1:\(port)",
            "slots": [
                "slot1": "config/fsm/static_guards.js (read-only at startup, K2-K5 + 30s single-state cap)",
                "slot2": "Hot-reloadable ES6 generator coroutine via POST /api/v3/fsm/load (0% Metal GPU)"
            ],
            "ctxPrimitives": [
                "ctx.obs": "Latest 60Hz observation object (see obsSchema)",
                "ctx.flags": "Guard flags emitted by Slot 1 static_guards.js (e.g. k3NeedsHotwire)",
                "ctx.cv.match(roi, sig)": "Pure-CPU vImage BGRA feature matcher on raw live frame -> score [0.0..1.0]",
                "yield* ctx.call(skillName, cfg)": "Delegate to another registered skill (max depth 6)"
            ],
            "obsSchema": [
                "s1": "string (on_foot | in_vehicle | in_water | in_combat | menu | map | cutscene | loading | busted | indoors | unknown)",
                "motion": "number (dt-normalized motion EMA)",
                "zDelta": "number (latent L2 delta)",
                "dt": "number (tick delta seconds, 1/120..0.1)",
                "engineRunning": "boolean (latched true once vehicle moves)",
                "upperHoodLCR": "number[3] ([uL, uC, uR] upper-hood y=[30%..55%] p85 depth clearance in [0..1])",
                "lowerWingDepthLR": "number[2] (Stage-5.6.3 [leftFenderClearance, rightFenderClearance] lower outer-wing y=[50%..72%], x=[4%..28%] & [72%..96%] p85 depth clearance in [0..1]; catches low curbs, bollards & doorway IBC tanks while staying clear of center ego hood x=[28%..72%] and minimap y>=75.8%)",
                "rawFrameDiff": "number (64x36 center-crop raw frame luminance diff; >35 flags crash-cam cut)",
                "minimapDiff": "number (traffic-immune & 1★+ police-flash-immune bottom-left minimap 4-tap 32x18 ROI [0.03..0.21, 0.78..0.94] zero-mean L1 pixel odometer with street-edge gradient correlation gate during police siren/search-zone flashes; rolling 0.5s max-of-nonzero + 0.5s anchor so 30fps-in-54Hz duplicates never alias to 0; <1.2 flags wedged/stationary vehicle even while 1★+ flashing)",
                "poleProx9": "number[9] (windshield corridor y=[28%..62%], x=[10%..90%] per-bin 95th-pct !roadSeg near-depth proximity in [0..1]; >=0.65 flags thin poles/pillars)",
                "pillarCenterProx": "number (central [42%..58%] strip !roadSeg near-depth pillar proximity in [0..1])",
                "minimapNearSteer": "number (dual-band Mint-Cyan GPS NEAR lookahead steer in [-1..1])",
                "minimapFarSteer": "number (dual-band Mint-Cyan GPS FAR 80-200ft upcoming-turn lookahead steer in [-1..1])",
                "minimapTurnAhead": "number (upcoming turn severity in [0..1]; >=0.35 triggers early pre-brake & inside-lane pre-positioning)",
                "lane": "object (Stage-5/5.6.7 M4 Metal GPU 720p lane & curb sensor <0.35ms, CPU fallback, highlight-safe night-only YCbCr shadow-lift when Y_road<0.22: { rightLaneX [-1..1], yellowLineX [-1..1], yellowConf [0..1], laneWidth [0..1], laneConf [0..1], onSidewalkRisk [0..1], gpuMs, nightLiftBlend [0..1] })",
                "traffic": "object (Stage-5/5.3/5.6.1 SemSeg Vehicle + Depth traffic, Sedan-Only & Own-Red-SUV classifier <0.06ms CPU: { vehProx9: number[9], leadCar, openLaneMask, cars: [{ cx, cy, w, h, dist, area, relVx, isParked, heightFrac, topY, aspectRatio, redFrac, yellowFrac, isOversizedCommercial, isYellowHeavyEquip, isOwnRedSuvRisk, isSedanCandidate }], blindSpotLeft, blindSpotRight, parkedCarTarget (hard-skips trucks/bulldozers/own Red SUV), egoCarVisible, egoCarCoverage, egoVehicle: { egoTallBoxy, egoRedFrac, egoYellowFrac, egoYellowHeavy, egoOwnRedSuvRisk, egoHeightFrac, egoTopY } })",
                "route": "object (Stage-5/5.5.2/5.6.1/5.6.4b minimap 4-point lookahead, destination lock, Pay 'n' Spray cooldown clock badge & personal vehicle icon radar <0.03ms CPU: { active, steer4: [s10, s25, s50, s80], turnAheadDeg [-180..180], destInMinimap, destBearing [-1..1], destDistNorm [0..1], destOnCooldown, personalCarVisible, personalCarDistNorm [0..1], personalCarBearing [-1..1] })",
                "minimapGeo": "object (Stage-5.2/5.6.4/5.6.6 minimap water & road radar <0.03ms CPU with 1★+ red-wanted-overlay alpha un-mixing & camera-up 0deg on-foot alignment; extreme siren-flash suppressed: { waterAhead [0..1], waterLeft [0..1], waterRight [0..1], roadAhead [0..1], landBearing [-1..1], landConf [0..1] })",
                "audio": "object (Stage-5.6.5/V3.4 real-time 48kHz vDSP acoustic event analyzer <0.15ms/hop, 0% GPU + 500ms/1s peak-hold rings: { active, rmsDb [-80..0], engineRpm [0..1], tireScreech [0..1], siren [0..1], crashImpact [0..1], scrape [0..1], horn [0..1], npcYell [0..1], crashImpactPeak500ms [0..1], crashImpactPeak1s [0..1], scrapePeak500ms [0..1], scrapePeak1s [0..1], tireScreechPeak500ms [0..1], tireScreechPeak1s [0..1], topEvent ('none'|'crash'|'scrape'|'tire_screech'|'siren'|'npc_yell'|'horn') })",
                "v3LiveOCRSample": "string[] (Stage-5.6/5.6.1/5.6.4b/5.6.6 event-gated ~1.6Hz GPU/ANE-offloaded ROI-only Vision OCR lines up to 20 items with 3.0s TTL — 0% idle CPU during open cruising; active within 45s of destInMinimap, during menu/map/sell_car_menu/set_paynspray_waypoint, or stationary in_vehicle bottom-right-only to capture Pay 'n' Spray menus, bottom-left shop row descriptions 出售載具賺錢/可出售, bottom-right payout toasts 已元交您 & passenger-seat prompts 換座位/觀看, rejection toasts & right-center map card 出售價值+註冊費)",
                "actConf": "number (Concept C calibrated pow(rawActConf, 12.478) in [0..1])",
                "rawActConf": "number (raw neural act_conf in [0..1])",
                "oodConf": "number (world-model latent-surprise OOD confidence in [0..1])",
                "rawNeuralRiskProb": "number (raw neural risk_prob_cal in [0..1])",
                "egoSpeed": "number (V3.3 normalized forward ego speed from ego_speed[0], sigmoid in (0, 1): 0=stopped, ~0.4-0.6=cruise, ~0.95=highway; fallback 0.0 on V3.0/V3.1)",
                "closingRateC": "number (V3.3 center-sector closing rate from ego_speed[1], tanh in (-1, 1), supervised by depthCue6[4]: + approaching, - receding; fallback 0.0 on V3.0/V3.1)",
                "depthCue6": "number[6] (V3.3 [uL, uC, uR, duL, duC, duR]: u* in [0, 1] stride-1 p85 raw inverse depth on y=[43,79), x=[38,97)/[97,159)/[159,218) larger=closer; du* in [-1, 1] causal clamp((u-prevU)/clamp(dt,0.015,0.35), -3, 3)/3, 0 on first frame/reset; fallback [0,0,0,0,0,0] on V3.0/V3.1)",
                "flowMagMean": "number (V3.3 mean sqrt(u^2+v^2) optical-flow magnitude across flow_1f [1,2,18,32] 576 cells, unitless normalized [-1,1] grid displacement/step >= 0; fallback 0.0 on V3.0/V3.1)",
                "flowYawRate": "number (Stage-5.6.7b zero-bias 2-frame 1D Horizon Visual Gyro y=[12%..36%] ZNCC lag +-24px + parabolic sub-pixel <0.02ms CPU, 0% GPU in [-1,1]; >0 yawing RIGHT matching lx>0, <0 yawing LEFT, exact 0.000 when parked)",
                "flowFoeX": "number (Stage-5.6.7/5.6.7b normalized horizontal Focus of Expansion in [-1,1] from flow_1f; stationary-gated to 0.000 when parked)",
                "flowDiv": "number (Stage-5.6.7/5.6.7b radial optical-flow forward expansion / closing divergence -(du/dx+dv/dy) in [-1,1]; >0 forward closing, <0 reversing; stationary-gated to 0.000 when parked)",
                "modelVersion": "string (active World Model version tag, e.g. 'V3.3-FlowWarp-PhysRisk', 'V3.1-EgoMemory-RoPE', 'V3-EgoMemory-RoPE', or 'V2.2-Final')",
                "liveScore": "number (1 Hz live expected-score vitality EMA V(t) in [0, 100])",
                "liveScoreSlope10s": "number (10-second vitality slope V(t) - V(t-10))",
                "scoreDropAlert": "boolean (true when V(t) < 30 continuously for >= 15s)",
                "survivalRecommended": "boolean (true when V(t) < 40 || liveScoreSlope10s < -12)",
                "mlAct": "object { lx, ly, rx, ry, r2, l2, buttons, tag }"
            ],
            "yieldActionSchema": [
                "lx": "number [-1.0..1.0], default 0",
                "ly": "number [-1.0..1.0], -1=forward, default 0",
                "rx": "number [-1.0..1.0], default 0",
                "ry": "number [-1.0..1.0], default 0",
                "r2": "number [0.0..1.0], default 0",
                "l2": "number [0.0..1.0], default 0",
                "buttons": "string[], default []",
                "tag": "string (tracked by Slot 1 K5 30s single-state guard), default 'fsm'"
            ],
            "endpoints": [
                ["method": "GET", "path": "/api/v3/fsm/status", "summary": "Inspect active skill, dryRun, step count, last action, guard flags, emergencyStop, and cv.match diagnostics"],
                ["method": "GET", "path": "/api/v3/fsm/graph", "summary": "Serve static SF/GF Call Graph (config/fsm/fsm_call_graph.json or live registered skills fallback) overlaid with live activeCallStack, lastTag, guardFlags, and emergencyStop"],
                ["method": "GET", "path": "/api/v3/fsm/graph.html", "summary": "Serve zero-CDN interactive SF/GF Call Graph & Live Node Editor HTML directly from :\(port) (zero CORS)"],
                ["method": "GET", "path": "/api/v3/fsm/overrides", "summary": "Return current live FSM node overrides (nodeParams, stageMasks, customConditions) from config/fsm/fsm_node_overrides.json"],
                [
                    "method": "POST",
                    "path": "/api/v3/fsm/overrides",
                    "summary": "Persist to config/fsm/fsm_node_overrides.json and live-inject globalThis.__FSM_OVERRIDES__ into active 60Hz JSContext without coroutine restart (supports OPTIONS CORS preflight)",
                    "body": [
                        "version": 1,
                        "nodeParams": ["opt_a_toggle_shield": ["takeoverActConf": 0.80, "takeoverOodConf": 0.78]],
                        "stageMasks": ["driving": ["allowAxes": ["lx", "r2", "l2"], "allowButtons": [], "axisLimits": [:]]],
                        "customConditions": [["id": "example_high_risk_brake", "enabled": false, "stage": "driving", "field": "rawNeuralRiskProb", "op": ">=", "value": 0.85, "actionType": "force_brake", "actionParams": ["l2": 0.80], "note": ""]]
                    ]
                ],
                ["method": "POST", "path": "/api/v3/fsm/load", "summary": "Atomically hot-reload Slot 2 JS task; use dryRun:true first to validate safely before going live", "body": ["scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "entryCfg": [:], "active": true, "dryRun": true]],
                ["method": "POST", "path": "/api/v3/fsm/rollback", "summary": "Roll back Slot 2 to previous working script"],
                ["method": "POST", "path": "/api/v3/fsm/stop", "summary": "Deactivate running Minimal FSM task"],
                ["method": "POST", "path": "/api/v3/fsm/match", "summary": "Run pure-CPU cv.match(roi, sig) on live raw frame", "body": ["roi": [0.35, 0.35, 0.65, 0.65], "sig": ["..."]]],
                ["method": "POST", "path": "/api/v3/fsm/extract", "summary": "Extract compact feature signature JSON directly from live CVPixelBuffer (~5ms CPU, 0% GPU)", "body": ["roi": [0.35, 0.35, 0.65, 0.65], "id": "qte_square_prompt_v1"]],
                ["method": "POST", "path": "/api/v3/fsm/extract_image", "summary": "Extract signature from local JPEG/PNG posPath and evaluate posScore, negScores, and minMargin (~5ms pure CPU)", "body": ["posPath": "/abs/path/pos.jpg", "negPaths": ["/abs/path/neg1.jpg"], "roi": [0.35, 0.35, 0.65, 0.65], "id": "qte_feature_v1", "weights": [:] as [String: Any]]],
                ["method": "POST", "path": "/api/v3/fsm/match_image", "summary": "Run exact Swift V3MinimalCPUFeatureMatcher on disk imagePath or batch imagePaths and return full match diagnostics", "body": ["imagePath": "/abs/path/frame.jpg", "roi": [0.35, 0.35, 0.65, 0.65], "sig": ["..."]]],
                ["method": "POST", "path": "/api/v3/fsm/run_skill", "summary": "Run a single registered SF skill on live PS5 with stepMode auto-stop, optional 60fps clip, and lastReturnValue", "body": ["skill": "set_paynspray_waypoint", "cfg": [:] as [String: Any], "timeoutSec": 20.0, "record60fpsLabel": "optional_clip_label"]],
                ["method": "POST", "path": "/api/v3/fixture/load_ai_slot", "summary": "Load AI fixture save slot 2..6 (HTTP 403 rejects Slot 1 autosave and Slots >= 7 user saves; NEVER saves)", "body": ["slot": 2]]
            ]
        ]
    }

    public static func statusMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Status, Vision & Session API (`GET /help/status`)

        - `GET /api/v3/status` — Live V3 telemetry (`connected`, `streamFPS`, `modelVersion`, `s1State`, `motionEma`, `aneMs`, `visionMs`, `wmMs`, `egoSpeed`, `closingRateC`, `depthCue6`, `flowMagMean`, `rawNeuralRiskProb`, `liveScore`, `liveScoreRaw`, `liveScoreSlope10s`, `liveScoreHistory60`, `liveScoreReasonZh`, `scoreDropAlert`, `survivalRecommended`, `vlmAssistEnabled`, `autoStartMinimalFSM`, `defaultMinimalFSMEntrySkill`, `legacyRuleBasedEnabled`, `minimalFSM`, `watchdogK1K5`, `v3LiveOCRSample`).
        - `GET /api/v3/config` / `POST /api/v3/config` — Read/update `{"vlmAssistEnabled": false, "vlmMapAndSellOnly": true, "intentStageLockEnabled": true, "autoStartMinimalFSM": true, "defaultMinimalFSMEntrySkill": "main_loop", "legacyRuleBasedEnabled": false}`.
        - `GET /api/v3/debug/window` — Return bounded 30-second sliding-window ring buffer snapshot (`?sec=30`): `windowSec`, `sampleCount`, `frameCount`, `startTs`, `endTs`, `samples`, and `summary` (min/max/avg `egoSpeed`, `risk`, `motion`, `fsmTagHistogram`, `guardTriggers`; 0% Metal GPU).
        - `POST /api/v3/debug/window/dump` — Dump the past N seconds (`{"sec": 30, "reason": "..."}`) to `world_model/v3_live_audit/debug_windows/YYYYMMDD_HHMMSS_window30s/` containing `telemetry_window.jsonl`, `summary.json`, and `frames/frame_XXXX.jpg` (0% Metal GPU).
        - `GET /api/v3/fsm/graph` — Return SF/GF Call Graph JSON overlaid with live `activeCallStack`, `lastTag`, `guardFlags`, and `emergencyStop`.
        - `GET /api/v3/rules` / `POST /api/v3/rules` — Inspect or toggle V3 Rule Engine slots (`active` / `shadow` / `off`).
        - `POST /api/v3/goal` — Update S2 intent planner mission goal (`{"goal": "..."}`).
        - `GET /api/v3/depth.jpg` / `GET /api/v3/semseg.jpg` — Live V3 depth & semantic segmentation preview JPEGs.
        - `POST /api/v3/record/start` / `POST /api/v3/record/stop` — Start or stop V3 rollout recording.
        - `POST /api/v3/clip/record` — Start timed pure-native H.264 (0% HUD, 0% Metal GPU) clip + `telemetry.jsonl` + `meta.json` recording under `world_model/v3_live_audit/clips_native/<timestamp>_<label>/`:
          - Body (all optional): `{"durationSec": 10.0, "fps": 60, "label": "opt_a_shield_on", "sampleMode": "positive|negative|audit", "stepMode": false}`
          - `durationSec`: `1.0 .. 120.0` (default `10.0`); `fps`: `2 .. 60` (default `60`, tapped directly from 60Hz `H264HardwareDecoder`).
          - `stepMode: true` automatically calls `startAI()` on start and ALWAYS calls `stopAI()` + `minimalFSM.stop()` on auto-finish or manual stop.
        - `POST /api/v3/fixture/load_ai_slot` — Load AI fixture save slot `2..6` (`HTTP 403` protects Slot 1 autosave & Slots >= 7 user saves; NEVER saves).
        - `POST /api/v3/clip/stop` — Immediately stop active clip recording, finalize `clip.mp4` + `meta.json`, and stop AI/FSM if `stepMode` was enabled.
        - `GET /api/v3/clip/status` — Inspect clip recording progress (`ok`, `recording`, `elapsedSec`, `targetDurationSec`, `frameCount`, `label`, `sampleMode`, `lastClipPath`, `lastMeta`).
        - `GET /api/frame.jpg` — Latest raw PS5 frame (JPEG, 0% HUD).
        - `GET /api/frame_hd.jpg` — Full-resolution raw PS5 frame (JPEG).
        - `POST /api/action` — Session controls: `{"action": "connect" | "disconnect" | "start_ai" | "stop_ai" | "release_all"}`.
        """
    }

    public static func statusJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "status",
            "baseUrl": "http://127.0.0.1:\(port)",
            "endpoints": [
                ["method": "GET", "path": "/api/v3/status"],
                ["method": "GET", "path": "/api/v3/config"],
                ["method": "POST", "path": "/api/v3/config"],
                [
                    "method": "GET",
                    "path": "/api/v3/debug/window",
                    "summary": "Return rolling 30s sliding-window telemetry samples and summary stats (optional ?sec=30, 0% Metal GPU)"
                ],
                [
                    "method": "POST",
                    "path": "/api/v3/debug/window/dump",
                    "summary": "Dump the last N seconds of telemetry_window.jsonl, summary.json, and frames/frame_XXXX.jpg to world_model/v3_live_audit/debug_windows/ (0% Metal GPU)",
                    "body": [
                        "sec": "number [0.5..30.0], default 30.0",
                        "reason": "string (optional diagnostic label)"
                    ]
                ],
                [
                    "method": "GET",
                    "path": "/api/v3/fsm/graph",
                    "summary": "Return static SF/GF call graph JSON overlaid with live Minimal FSM activeCallStack, lastTag, guardFlags, and emergencyStop"
                ],
                ["method": "GET", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/goal"],
                ["method": "GET", "path": "/api/v3/depth.jpg"],
                ["method": "GET", "path": "/api/v3/semseg.jpg"],
                ["method": "POST", "path": "/api/v3/record/start"],
                ["method": "POST", "path": "/api/v3/record/stop"],
                [
                    "method": "POST",
                    "path": "/api/v3/clip/record",
                    "summary": "Start timed 0%-HUD, 0%-Metal-GPU native H.264 clip + telemetry.jsonl + meta.json recording",
                    "body": [
                        "durationSec": "number [1.0..120.0], default 10.0",
                        "fps": "integer [2..60], default 60",
                        "label": "string tag (e.g. 'opt_a_shield_on')",
                        "sampleMode": "'positive' | 'negative' | 'audit' (default 'audit')",
                        "stepMode": "boolean (default false; auto-calls startAI on start and stopAI + minimalFSM.stop on finish/stop)"
                    ]
                ],
                [
                    "method": "POST",
                    "path": "/api/v3/clip/stop",
                    "summary": "Stop active clip recording immediately, finalize clip.mp4 + meta.json, and enforce stepMode cleanup"
                ],
                [
                    "method": "GET",
                    "path": "/api/v3/clip/status",
                    "summary": "Return { ok, recording, elapsedSec, targetDurationSec, frameCount, label, sampleMode, lastClipPath, lastMeta }"
                ],
                ["method": "GET", "path": "/api/frame.jpg"],
                ["method": "GET", "path": "/api/frame_hd.jpg"],
                ["method": "POST", "path": "/api/action", "actions": ["connect", "disconnect", "start_ai", "stop_ai", "release_all"]]
            ]
        ]
    }
}
