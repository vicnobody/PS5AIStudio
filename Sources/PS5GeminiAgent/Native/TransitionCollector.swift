import Foundation

/// Merged Layer-1 Screen HUD + Wanted + Center-Screen Interactive Prompt / QTE state.
public struct ScreenHUDState: Equatable, Sendable {
    public var healthPct: Int = -1            // -1 = HUD hidden, 0..100
    public var healthBars: Int = -1           // -1 = HUD hidden, 0..3 (quantized GTA 6 HP bars)
    public var healthMaxBars: Int = 2         // 2 or 3 (max 3 bars)
    public var healthBarsFloat: Double = -1.0 // -1.0 = HUD hidden, 0.0..3.0
    public var healthCritical: Bool = false
    public var staminaPct: Int = -1           // -1 = HUD hidden, 0..100
    public var wantedStars: Int = 0           // 0..5
    public var edgeThreat: String = "none"    // "none" | "left" | "right" | "top" | "bottom"
    public var centerPromptButton: String = "none" // "none" | "square" | "triangle" | "cross" | "circle" | "l1" | "r1" | "lockpick_r" | "lockpick_l"
    public var centerPromptText: String = ""
    public var centerPromptConfidence: Double = 0.0
    public var hasUrgentPrompt: Bool { centerPromptButton != "none" }

    public init() {}

    public var promptLine: String {
        let hp: String
        if healthBars >= 0 {
            let fStr = healthBarsFloat >= 0 ? String(format: "%.1f", healthBarsFloat) : "\(healthBars)"
            hp = "\(healthBars)/\(healthMaxBars)格(\(fStr)·\(max(0, healthPct))%\(healthCritical ? "紅血" : ""))"
        } else {
            hp = healthPct >= 0 ? "\(healthPct)%" : "隱藏"
        }
        let promptStr = hasUrgentPrompt
            ? "\(centerPromptButton.uppercased())(\(centerPromptText.isEmpty ? "互動提示" : String(centerPromptText.prefix(20))))"
            : "無"
        return "HP=\(hp) 星=\(wantedStars)★ 邊緣=\(edgeThreat) 中間提示=\(promptStr)"
    }
}

/// VLM-anchored Committed Macro State with sticky minimum lease so S0 never flip-flops between ticks.
public struct CommittedMacroState: Equatable, Sendable {
    public var fsm: String                  // "on_foot" | "driving" | "interact_qte" | "menu_cutscene" | "combat" | "wanted_evasion"
    public var microGoalID: String          // Canonical preset ID from JevPresetMicroGoal
    public var microGoalLabelZh: String
    public var source: String               // "vlm+jev" | "vlm" | "e1_prompt" | "e3_threat" | "user_lock"
    public var committedAt: TimeInterval
    public var leaseUntil: TimeInterval

    public init(
        fsm: String = "on_foot",
        microGoalID: String = "walk_scan_for_car",
        microGoalLabelZh: String = "轉動視角尋找路邊車輛",
        source: String = "init",
        committedAt: TimeInterval = 0,
        leaseUntil: TimeInterval = 0
    ) {
        self.fsm = fsm
        self.microGoalID = microGoalID
        self.microGoalLabelZh = microGoalLabelZh
        self.source = source
        self.committedAt = committedAt
        self.leaseUntil = leaseUntil
    }

    public func isLeaseActive(now: TimeInterval) -> Bool {
        now < leaseUntil
    }
}

/// 3-second rolling S0 body telemetry reporter (summarizes physical motion/car-box/clearance up to Brain).
public final class S0BodyWindowReporter: @unchecked Sendable {
    private struct Sample {
        let ts: TimeInterval
        let motion: Double
        let hasCarBox: Bool
        let centerOpen: Double
        let stuckSec: Double
    }
    private let lock = NSLock()
    private var samples: [Sample] = []
    private let windowSec: TimeInterval = 3.0

    public init() {}

    public func record(now: TimeInterval, motion: Double, hasCarBox: Bool, centerOpen: Double, stuckSec: Double) {
        lock.lock()
        samples.append(Sample(ts: now, motion: motion, hasCarBox: hasCarBox, centerOpen: centerOpen, stuckSec: stuckSec))
        let cutoff = now - windowSec
        if samples.count > 240 {
            samples.removeFirst(samples.count - 180)
        }
        while let first = samples.first, first.ts < cutoff {
            samples.removeFirst()
        }
        lock.unlock()
    }

    public struct Summary: Sendable {
        public let avgMotion: Double
        public let carBoxRatio: Double
        public let minCenterOpen: Double
        public let maxStuckSec: Double
        public let needsBrainRecheck: Bool
        public var promptLine: String {
            let stuckFlag = needsBrainRecheck ? "⚠️卡死請求重判" : "正常"
            return String(format: "過去3s: 位移=%.3f 車框=%.0f%% 最小開闊=%.2f 卡死=%.1fs(%@)",
                          avgMotion, carBoxRatio * 100.0, minCenterOpen, maxStuckSec, stuckFlag)
        }
    }

    public func summary(now: TimeInterval) -> Summary {
        lock.lock()
        let cutoff = now - windowSec
        let valid = samples.filter { $0.ts >= cutoff }
        lock.unlock()
        guard !valid.isEmpty else {
            return Summary(avgMotion: 0, carBoxRatio: 0, minCenterOpen: 0.7, maxStuckSec: 0, needsBrainRecheck: false)
        }
        let n = Double(valid.count)
        let avgM = valid.reduce(0.0) { $0 + $1.motion } / n
        let carR = Double(valid.filter(\.hasCarBox).count) / n
        let minC = valid.map(\.centerOpen).min() ?? 0.7
        let maxS = valid.map(\.stuckSec).max() ?? 0.0
        return Summary(
            avgMotion: avgM,
            carBoxRatio: carR,
            minCenterOpen: minC,
            maxStuckSec: maxS,
            needsBrainRecheck: maxS >= 2.5
        )
    }
}

/// Snapshot at time t (before) or t+k (after) for Before -> Decision -> After reflection episodes.
public struct TransitionSnapshot: Codable, Sendable {
    public let epochSec: Double
    public let vlmObservation: String
    public let vlmSceneState: String
    public let centerPrompt: String
    public let hudSummary: String
    public let yoloSummary: String
    public let audioSummary: String
    public let bodySummary: String

    public init(
        epochSec: Double,
        vlmObservation: String,
        vlmSceneState: String,
        centerPrompt: String,
        hudSummary: String,
        yoloSummary: String,
        audioSummary: String,
        bodySummary: String
    ) {
        self.epochSec = epochSec
        self.vlmObservation = vlmObservation
        self.vlmSceneState = vlmSceneState
        self.centerPrompt = centerPrompt
        self.hudSummary = hudSummary
        self.yoloSummary = yoloSummary
        self.audioSummary = audioSummary
        self.bodySummary = bodySummary
    }
}

/// Completed causal episode: Before(t) -> Decision(FSM + Preset Micro-Goal + Execution) -> After(t+k).
public struct TransitionEpisode: Codable, Identifiable, Sendable {
    public let id: String
    public let before: TransitionSnapshot
    public let selectedFSM: String
    public let microGoalID: String
    public let microGoalLabelZh: String
    public let durationSec: Double
    public let avgMotion: Double
    public let maxStuckSec: Double
    public let keysUsed: [String]
    public let interruptReason: String
    public let after: TransitionSnapshot
    public var cloudAdvice: String

    public var shortSummaryZh: String {
        let bObs = before.vlmObservation.isEmpty ? before.vlmSceneState : String(before.vlmObservation.prefix(34))
        let aObs = after.vlmObservation.isEmpty ? after.vlmSceneState : String(after.vlmObservation.prefix(34))
        let intr = interruptReason.isEmpty ? "" : " [中斷:\(interruptReason)]"
        return "上輪(\(String(format: "%.1fs", durationSec))): 前「\(bObs)」→ 執行 \(selectedFSM)/\(microGoalLabelZh)(位移\(String(format: "%.3f", avgMotion))) → 後「\(aObs)」\(intr)"
    }
}

/// Thread-safe collector that pairs t-second VLM observations with (t+k)-second outcomes,
/// logs every TransitionEpisode to JSONL, and feeds both Cloud S1/S2 and the next Local Jev turn.
public final class TransitionCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var openBefore: TransitionSnapshot? = nil
    private var openFSM: String = "on_foot"
    private var openMicroGoalID: String = ""
    private var openMicroGoalLabel: String = ""
    private var motionSum: Double = 0
    private var motionCount: Int = 0
    private var maxStuck: Double = 0
    private var keysSeen: Set<String> = []
    private var interruptReason: String = ""
    private var recentEpisodes: [TransitionEpisode] = []
    private var latestCloudAdviceText: String = ""
    private var latestCloudAdviceAt: TimeInterval = 0
    private let logURL: URL

    public init(projectDir: String) {
        self.logURL = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("logs", isDirectory: true)
            .appendingPathComponent("transition_episodes.jsonl")
    }

    public func recordExecutionTick(motion: Double, stuckSec: Double, activeKeys: Set<String>, interrupt: String = "") {
        lock.lock()
        guard openBefore != nil else {
            lock.unlock()
            return
        }
        motionSum += motion
        motionCount += 1
        if stuckSec > maxStuck { maxStuck = stuckSec }
        for k in activeKeys where keysSeen.count < 8 {
            keysSeen.insert(k)
        }
        if !interrupt.isEmpty && interruptReason.isEmpty {
            interruptReason = interrupt
        }
        lock.unlock()
    }

    /// Completes the currently open episode with `after` (if open and elapsed >= minElapsedSec or forced),
    /// and immediately opens a new episode starting at `after` with `(nextFSM, nextMicroGoalID, nextMicroGoalLabel)`.
    @discardableResult
    public func rollover(
        snapshot: TransitionSnapshot,
        nextFSM: String,
        nextMicroGoalID: String,
        nextMicroGoalLabel: String,
        minElapsedSec: Double = 2.0,
        forceComplete: Bool = false
    ) -> TransitionEpisode? {
        lock.lock()
        var finished: TransitionEpisode? = nil
        if let before = openBefore {
            let dt = max(0.1, snapshot.epochSec - before.epochSec)
            if forceComplete || dt >= minElapsedSec {
                let avgM = motionCount > 0 ? (motionSum / Double(motionCount)) : 0.0
                let ep = TransitionEpisode(
                    id: String(UUID().uuidString.prefix(8)),
                    before: before,
                    selectedFSM: openFSM,
                    microGoalID: openMicroGoalID,
                    microGoalLabelZh: openMicroGoalLabel,
                    durationSec: round(dt * 10.0) / 10.0,
                    avgMotion: round(avgM * 1000.0) / 1000.0,
                    maxStuckSec: round(maxStuck * 10.0) / 10.0,
                    keysUsed: Array(keysSeen).sorted(),
                    interruptReason: interruptReason,
                    after: snapshot,
                    cloudAdvice: latestCloudAdviceText
                )
                finished = ep
                recentEpisodes.insert(ep, at: 0)
                if recentEpisodes.count > 12 {
                    recentEpisodes.removeLast(recentEpisodes.count - 12)
                }
            }
        }
        if finished != nil || openBefore == nil {
            openBefore = snapshot
            openFSM = nextFSM
            openMicroGoalID = nextMicroGoalID
            openMicroGoalLabel = nextMicroGoalLabel
            motionSum = 0
            motionCount = 0
            maxStuck = 0
            keysSeen = []
            interruptReason = ""
        } else {
            // Update active directive while staying inside the current k-second window
            openFSM = nextFSM
            openMicroGoalID = nextMicroGoalID
            openMicroGoalLabel = nextMicroGoalLabel
        }
        let url = logURL
        lock.unlock()

        if let ep = finished {
            appendJSONL(ep, to: url)
        }
        return finished
    }

    public func updateCloudAdvice(_ advice: String, now: TimeInterval = Date().timeIntervalSince1970) {
        let trimmed = advice.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lock.lock()
        latestCloudAdviceText = String(trimmed.prefix(180))
        latestCloudAdviceAt = now
        lock.unlock()
    }

    public func latestCloudAdvice(now: TimeInterval = Date().timeIntervalSince1970, ttlSec: TimeInterval = 25.0) -> String {
        lock.lock()
        defer { lock.unlock() }
        guard !latestCloudAdviceText.isEmpty, (now - latestCloudAdviceAt) <= ttlSec else { return "" }
        return latestCloudAdviceText
    }

    public func latestEpisode() -> TransitionEpisode? {
        lock.lock()
        defer { lock.unlock() }
        return recentEpisodes.first
    }

    public func jevContextLines(now: TimeInterval = Date().timeIntervalSince1970) -> [String] {
        lock.lock()
        let ep = recentEpisodes.first
        let advice = (!latestCloudAdviceText.isEmpty && (now - latestCloudAdviceAt) <= 25.0) ? latestCloudAdviceText : ""
        lock.unlock()
        var lines: [String] = []
        if let ep {
            lines.append("[LAST_BEFORE_AFTER] \(ep.shortSummaryZh)")
        }
        if !advice.isEmpty {
            lines.append("[CLOUD_S2_ADVICE] \(advice)")
        }
        return lines
    }

    private func appendJSONL(_ ep: TransitionEpisode, to url: URL) {
        let encoder = JSONEncoder()
        guard let data = try? encoder.encode(ep),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")
        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: url.path),
           let fh = try? FileHandle(forWritingTo: url) {
            defer { try? fh.close() }
            _ = try? fh.seekToEnd()
            if let bytes = line.data(using: .utf8) {
                try? fh.write(contentsOf: bytes)
            }
        } else {
            try? line.write(to: url, atomically: true, encoding: .utf8)
        }
    }
}
