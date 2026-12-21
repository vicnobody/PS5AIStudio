import Foundation

/// Captures a normalized snapshot of either AI-predicted or human-physical DualSense inputs.
public struct ControllerActionSnapshot: Codable, Sendable, Equatable {
    public var connected: Bool
    public var active: Bool
    public var keys: [String]
    public var lx: Int16
    public var ly: Int16
    public var rx: Int16
    public var ry: Int16
    public var l2: UInt8
    public var r2: UInt8

    public init(
        connected: Bool = true,
        active: Bool = false,
        keys: [String] = [],
        lx: Int16 = 0,
        ly: Int16 = 0,
        rx: Int16 = 0,
        ry: Int16 = 0,
        l2: UInt8 = 0,
        r2: UInt8 = 0
    ) {
        self.connected = connected
        self.active = active
        self.keys = keys.sorted()
        self.lx = lx
        self.ly = ly
        self.rx = rx
        self.ry = ry
        self.l2 = l2
        self.r2 = r2
    }

    public var compactLabel: String {
        var parts: [String] = []
        if !keys.isEmpty {
            parts.append(keys.joined(separator: "+"))
        }
        if r2 > 30 { parts.append("R2:\(Int(Double(r2) / 255.0 * 100))%") }
        if l2 > 30 { parts.append("L2:\(Int(Double(l2) / 255.0 * 100))%") }
        if abs(Int(lx)) > 5500 { parts.append(lx > 0 ? "L→" : "L←") }
        if abs(Int(ly)) > 5500 { parts.append(ly < 0 ? "L↑" : "L↓") }
        if abs(Int(rx)) > 6500 { parts.append(rx > 0 ? "R→" : "R←") }
        return parts.isEmpty ? "無動作" : parts.joined(separator: " ")
    }
}

/// Quantitative comparison between AI predicted action and actual human DualSense input.
public struct ShadowActionDiff: Codable, Sendable, Equatable {
    public var matchScore: Double        // 0.0 ... 1.0
    public var extraAIKeys: [String]     // AI predicted, human did NOT press
    public var missingAIKeys: [String]   // Human pressed, AI did NOT predict
    public var lxError: Double           // 0.0 ... 2.0 (normalized stick delta)
    public var lyError: Double           // 0.0 ... 2.0
    public var r2Error: Double           // 0.0 ... 1.0
    public var l2Error: Double           // 0.0 ... 1.0
    public var divergenceTags: [String]
    public var summary: String

    public static func compare(
        ai: ControllerActionSnapshot,
        human: ControllerActionSnapshot,
        isDriving: Bool
    ) -> ShadowActionDiff {
        // Normalize discrete button sets: exclude analog triggers (r2/l2) and synthetic display tags (e.g. "l2(100%)", "steer_L", "move_back")
        let validDiscreteButtons: Set<String> = [
            "cross", "circle", "square", "triangle",
            "l1", "r1", "l3", "r3",
            "dpad_up", "dpad_down", "dpad_left", "dpad_right",
            "options", "touchpad"
        ]
        let aiSet = Set(ai.keys.filter { validDiscreteButtons.contains($0) })
        let humanSet = Set(human.keys.filter { validDiscreteButtons.contains($0) })
        let extra = Array(aiSet.subtracting(humanSet)).sorted()
        let missing = Array(humanSet.subtracting(aiSet)).sorted()

        let aiLX = Double(ai.lx) / 32767.0
        let hLX = Double(human.lx) / 32767.0
        let aiLY = Double(ai.ly) / 32767.0
        let hLY = Double(human.ly) / 32767.0
        let aiR2 = Double(ai.r2) / 255.0
        let hR2 = Double(human.r2) / 255.0
        let aiL2 = Double(ai.l2) / 255.0
        let hL2 = Double(human.l2) / 255.0

        let lxErr = abs(aiLX - hLX)
        let lyErr = abs(aiLY - hLY)
        let r2Err = abs(aiR2 - hR2)
        let l2Err = abs(aiL2 - hL2)

        var tags: [String] = []
        if aiR2 > 0.25 && hR2 < 0.10 {
            tags.append(isDriving ? "AI誤踩油門(R2)" : "AI誤按開槍(R2)")
        } else if hR2 > 0.25 && aiR2 < 0.10 {
            tags.append(isDriving ? "AI漏踩油門(R2)" : "AI漏按R2")
        }
        if aiL2 > 0.25 && hL2 < 0.10 {
            tags.append(isDriving ? "AI誤煞車(L2)" : "AI誤瞄準(L2)")
        } else if hL2 > 0.25 && aiL2 < 0.10 {
            tags.append(isDriving ? "AI漏煞車(L2)" : "AI漏瞄準(L2)")
        }
        if (aiLX > 0.28 && hLX < -0.28) || (aiLX < -0.28 && hLX > 0.28) {
            tags.append("左右方向相反")
        } else if lxErr > 0.45 {
            tags.append("左右轉向偏差")
        }
        if (aiLY > 0.28 && hLY < -0.28) || (aiLY < -0.28 && hLY > 0.28) {
            tags.append("前後移動相反")
        } else if lyErr > 0.45 {
            tags.append("前後移動偏差")
        }
        for k in missing {
            tags.append("AI漏按(\(k))")
        }
        for k in extra {
            tags.append("AI多按(\(k))")
        }

        // Composite match score [0, 1]
        let stickPenalty = min(0.50, (lxErr + lyErr) * 0.22)
        let triggerPenalty = min(0.35, (r2Err + l2Err) * 0.30)
        let keyPenalty = min(0.45, Double(extra.count + missing.count) * 0.18)
        let score = max(0.0, min(1.0, 1.0 - stickPenalty - triggerPenalty - keyPenalty))

        let summary: String
        if tags.isEmpty {
            summary = "✅ 決策一致（\(Int(round(score * 100)))%）"
        } else {
            summary = "⚠️ " + tags.prefix(3).joined(separator: " • ")
        }

        return ShadowActionDiff(
            matchScore: (score * 1000).rounded() / 1000,
            extraAIKeys: extra,
            missingAIKeys: missing,
            lxError: (lxErr * 1000).rounded() / 1000,
            lyError: (lyErr * 1000).rounded() / 1000,
            r2Error: (r2Err * 1000).rounded() / 1000,
            l2Error: (l2Err * 1000).rounded() / 1000,
            divergenceTags: tags,
            summary: summary
        )
    }
}

/// Compact detected object record for JSONL decision tree logs.
public struct TraceObjectSummary: Codable, Sendable {
    public var label: String
    public var confidence: Double
    public var distanceTag: String
    public var x: Double
    public var y: Double
    public var w: Double
    public var h: Double
}

/// Complete snapshot of ALL System 0 (S0) output parameters for auditing & tuning.
public struct System0ParametersSnapshot: Codable, Sendable, Equatable {
    // 1. DirectCV 60Hz (H264HardwareDecoder)
    public var cvGpsDetected: Bool
    public var cvNearOffset: Double
    public var cvFarOffset: Double
    public var cvCurvature: Double
    public var cvBestOpenDirection: String
    public var cvPoliceAlert: Bool
    public var cvRedGlowRatio: Double
    public var cvSquarePinkRatio: Double
    public var cvHealthPct: Double
    public var cvStaminaPct: Double
    public var cvWantedStars: Int
    public var cvEdgeThreat: String

    // 2. MinimapHSVPIDController
    public var pidSteer: Double
    public var pidR2Throttle: Int
    public var pidL2Brake: Int
    public var pidLeftX: Int

    // 3. SwiftSystem0Engine (<0.2ms pure Swift S0)
    public var swiftS0Policy: String
    public var swiftS0Steer: Double
    public var swiftS0Throttle: Double
    public var swiftS0Brake: Double
    public var swiftS0LeftY: Double
    public var swiftS0Buttons: [String]
    public var swiftS0InferMicros: Double
    public var swiftS0RouteDxNear: Double
    public var swiftS0RouteDxMid: Double
    public var swiftS0RouteDxFar: Double
    public var swiftS0RouteHeadingErr: Double
    public var swiftS0FrontBlockScore: Double
    public var swiftS0EgoVehicleScore: Double
    public var swiftS0CombatCueScore: Double
    public var swiftS0MotionEnergy: Double
    public var swiftS0StuckSeconds: Double

    // 4. QTEReflex60Hz
    public var qteActive: Bool
    public var qteType: String
    public var qteStatusText: String

    // 5. AutoWaypointHabit
    public var autoWaypointEnabled: Bool
    public var hasActiveGPSRoute: Bool
    public var noGPSRouteSeconds: Double
    public var isSettingMapWaypoint: Bool

    // 6. StuckWatchdog
    public var watchdogUnstuckActive: Bool
    public var stuckLowDiffSeconds: Double
    public var watchdogMessage: String

    public var compactLine: String {
        let gps = cvGpsDetected ? String(format: "GPS(%.2f/%.2f c=%.2f)", cvNearOffset, cvFarOffset, cvCurvature) : "GPS:無(\(Int(noGPSRouteSeconds))s)"
        let s0 = String(format: "S0[str=%+.2f thr=%.2f brk=%.2f ego=%.2f blk=%.2f %.0fµs]", swiftS0Steer, swiftS0Throttle, swiftS0Brake, swiftS0EgoVehicleScore, swiftS0FrontBlockScore, swiftS0InferMicros)
        let pid = String(format: "PID[str=%+.2f R2=%d L2=%d]", pidSteer, pidR2Throttle, pidL2Brake)
        let qte = qteActive ? " QTE:\(qteType)" : ""
        return "\(gps) • \(pid) • \(s0)\(qte)"
    }
}

/// Complete end-to-end decision tree trace entry persisted as one JSONL line.
public struct DecisionTraceRecord: Codable, Sendable {
    public var seq: Int
    public var timestamp: String
    public var epochSec: Double
    public var mode: String                // "live" | "dry_run" | "shadow"
    public var enginePreset: String
    public var model: String

    // 1. Perception layer
    public var cvMode: String
    public var perceptionHz: Double
    public var depthLeftOpen: Double
    public var depthCenterOpen: Double
    public var depthRightOpen: Double
    public var frontCollisionRisk: Bool
    public var detectedObjects: [TraceObjectSummary]
    public var ocrTexts: [String]
    public var topRightHUDTexts: [String]
    public var hpPct: Double
    public var staminaPct: Double
    public var wantedStars: Int
    public var edgeThreat: String
    public var qteDetected: Bool
    public var qteKey: String
    public var acousticAlert: String
    public var pixelDiff: Double

    // 2. Meta / Local VLM layer
    public var situation: String
    public var longTermGoal: String
    public var shortTermGoal: String
    public var microGoal: String
    public var localMetaObservation: String
    public var metaDiagnosis: String
    public var metaHandling: String

    // 3. Jev (System 1) raw choices
    public var jevRoute: String
    public var jevActivity: String
    public var jevThrottle: String
    public var jevSteer: String
    public var jevButton: String
    public var jevObstacle: String
    public var jevScene: String
    public var jevLatencyMs: Int
    public var decisionSource: String
    public var jevProbabilities: [String: [String: Double]]

    // 4. Branch router & Safety arbiter
    public var activeBranch: String
    public var branchReason: String
    public var r2SafetyGateBlocked: Bool
    public var qteReflexTriggered: Bool
    public var watchdogActive: Bool

    // 5. Final AI output vs Human real DualSense input
    public var aiAction: ControllerActionSnapshot
    public var humanAction: ControllerActionSnapshot
    public var shadowDiff: ShadowActionDiff?

    // 6. 1-to-1 Frame ↔ Conclusion alignment & Cloud self-correction audit + Full System 0 parameters
    public var frameImagePath: String? = nil
    public var cloudCorrections: String? = nil
    public var s0Params: System0ParametersSnapshot? = nil
}

/// Lightweight 1-to-1 Frame ↔ Conclusion entry for the Debug mode visual inspector.
public struct AlignedDebugFrameEntry: Identifiable, Sendable, Equatable {
    public let id: Int                  // == DecisionTraceRecord.seq
    public let timestamp: String
    public let mode: String
    public let frameImagePath: String?
    public let situation: String
    public let activeBranch: String
    public let jevSummary: String
    public let vlmObservation: String
    public let aiActionLabel: String
    public let humanActionLabel: String
    public let diffSummary: String
    public let cloudCorrection: String
    public let s0Summary: String

    public init(
        id: Int,
        timestamp: String,
        mode: String,
        frameImagePath: String? = nil,
        situation: String,
        activeBranch: String,
        jevSummary: String,
        vlmObservation: String,
        aiActionLabel: String,
        humanActionLabel: String,
        diffSummary: String,
        cloudCorrection: String = "",
        s0Summary: String = ""
    ) {
        self.id = id
        self.timestamp = timestamp
        self.mode = mode
        self.frameImagePath = frameImagePath
        self.situation = situation
        self.activeBranch = activeBranch
        self.jevSummary = jevSummary
        self.vlmObservation = vlmObservation
        self.aiActionLabel = aiActionLabel
        self.humanActionLabel = humanActionLabel
        self.diffSummary = diffSummary
        self.cloudCorrection = cloudCorrection
        self.s0Summary = s0Summary
    }
}

/// Thread-safe persistent JSONL Decision Tree Logger.
/// Writes every Live / Dry-Run / Shadow decision to `logs/decision_trace_<session>.jsonl`
/// and maintains `logs/latest.jsonl` symlink so anomalies can be audited immediately.
public final class DecisionTraceLogger: @unchecked Sendable {
    private let queue = DispatchQueue(label: "ps5.decision.trace.logger", qos: .utility)
    private let encoder: JSONEncoder
    private let isoFormatter: ISO8601DateFormatter
    private var fileHandle: FileHandle?
    private var seqCounter: Int = 0
    private var framesDirectoryCreated: Bool = false

    public let logsDirectoryURL: URL
    public let sessionFileURL: URL
    public let latestSymlinkURL: URL
    public let framesDirectoryURL: URL

    public init() {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        self.encoder = enc

        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        self.isoFormatter = iso

        let baseDir = Self.resolveProjectRoot()
        let logsDir = baseDir.appendingPathComponent("logs", isDirectory: true)
        self.logsDirectoryURL = logsDir

        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        let sessionStamp = df.string(from: Date())
        let filename = "decision_trace_\(sessionStamp).jsonl"
        self.sessionFileURL = logsDir.appendingPathComponent(filename)
        self.latestSymlinkURL = logsDir.appendingPathComponent("latest.jsonl")
        self.framesDirectoryURL = logsDir.appendingPathComponent("frames_\(sessionStamp)", isDirectory: true)

        queue.async { [weak self] in
            self?.openSessionFile()
        }
    }

    deinit {
        try? fileHandle?.close()
    }

    private static func resolveProjectRoot() -> URL {
        if let projectDir = Bundle.main.infoDictionary?["PS5StudioProjectDir"] as? String,
           !projectDir.isEmpty,
           FileManager.default.fileExists(atPath: projectDir) {
            return URL(fileURLWithPath: projectDir, isDirectory: true)
        }
        if let envRoot = ProcessInfo.processInfo.environment["PS5_STUDIO_ROOT"],
           !envRoot.isEmpty,
           FileManager.default.fileExists(atPath: envRoot) {
            return URL(fileURLWithPath: envRoot, isDirectory: true)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
    }

    private func openSessionFile() {
        let fm = FileManager.default
        try? fm.createDirectory(at: logsDirectoryURL, withIntermediateDirectories: true)
        if !fm.fileExists(atPath: sessionFileURL.path) {
            fm.createFile(atPath: sessionFileURL.path, contents: nil)
        }
        fileHandle = try? FileHandle(forWritingTo: sessionFileURL)
        _ = try? fileHandle?.seekToEnd()

        // Update logs/latest.jsonl -> current session file
        try? fm.removeItem(at: latestSymlinkURL)
        try? fm.createSymbolicLink(at: latestSymlinkURL, withDestinationURL: sessionFileURL)
    }

    public func nextSeq() -> Int {
        queue.sync {
            seqCounter += 1
            return seqCounter
        }
    }

    public func currentTimestampISO() -> String {
        isoFormatter.string(from: Date())
    }

    /// Saves the exact JPEG frame for `seq` to `logs/frames_<session>/seq_<06d>.jpg` asynchronously
    /// and immediately returns the absolute file path string for 1-to-1 `DecisionTraceRecord.frameImagePath` alignment.
    public func saveAlignedFrame(_ jpegData: Data, seq: Int) -> String {
        let filename = String(format: "seq_%06d.jpg", max(0, seq))
        let fileURL = framesDirectoryURL.appendingPathComponent(filename)
        queue.async { [weak self] in
            guard let self else { return }
            if !self.framesDirectoryCreated {
                try? FileManager.default.createDirectory(at: self.framesDirectoryURL, withIntermediateDirectories: true)
                self.framesDirectoryCreated = true
            }
            try? jpegData.write(to: fileURL, options: .atomic)
        }
        return fileURL.path
    }

    public func append(_ record: DecisionTraceRecord) {
        queue.async { [weak self] in
            guard let self else { return }
            if self.fileHandle == nil {
                self.openSessionFile()
            }
            guard let handle = self.fileHandle,
                  var data = try? self.encoder.encode(record) else { return }
            data.append(0x0A) // newline
            try? handle.write(contentsOf: data)
        }
    }
}
