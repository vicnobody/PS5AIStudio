// V3LiveVitalityScoreTracker.swift — Pure-CPU 1 Hz Live Expected-Score Sparkline Tracker (V(t) ∈ [0, 100])
// Zero GPU overhead (0% Metal), <0.05 ms CPU, thread-safe 60-point sliding ring buffer (-60s → NOW).

import Foundation

/// Instantaneous sensory & SF/GF telemetry fed into `V3LiveVitalityScoreTracker`.
public struct V3VitalityTelemetryInput: Sendable, Equatable {
    public let s1State: V3S1State
    public let motion: Double
    public let rawNeuralRiskProb: Double
    public let uC: Double
    public let gpsDetected: Bool
    public let activeTag: String
    public let activeCallStack: [String]
    public let isWanted: Bool
    public let isLowHP: Bool
    public let isInWater: Bool
    public let isBusted: Bool
    public let isWasted: Bool
    public let isTriLeak: Bool
    public let isIntentionalBrakeOrMenu: Bool
    public let isUnintendedPauseMenu: Bool
    public let hasActiveQTEOrMenuStep: Bool

    public init(
        s1State: V3S1State = .unknown,
        motion: Double = 0.0,
        rawNeuralRiskProb: Double = 0.0,
        uC: Double = 0.85,
        gpsDetected: Bool = false,
        activeTag: String = "",
        activeCallStack: [String] = [],
        isWanted: Bool = false,
        isLowHP: Bool = false,
        isInWater: Bool = false,
        isBusted: Bool = false,
        isWasted: Bool = false,
        isTriLeak: Bool = false,
        isIntentionalBrakeOrMenu: Bool = false,
        isUnintendedPauseMenu: Bool = false,
        hasActiveQTEOrMenuStep: Bool = false
    ) {
        self.s1State = s1State
        self.motion = motion.isFinite ? max(0.0, motion) : 0.0
        self.rawNeuralRiskProb = rawNeuralRiskProb.isFinite ? max(0.0, min(1.0, rawNeuralRiskProb)) : 0.0
        self.uC = uC.isFinite ? max(0.0, min(1.0, uC)) : 0.85
        self.gpsDetected = gpsDetected
        self.activeTag = activeTag
        self.activeCallStack = activeCallStack
        self.isWanted = isWanted
        self.isLowHP = isLowHP
        self.isInWater = isInWater
        self.isBusted = isBusted
        self.isWasted = isWasted
        self.isTriLeak = isTriLeak
        self.isIntentionalBrakeOrMenu = isIntentionalBrakeOrMenu
        self.isUnintendedPauseMenu = isUnintendedPauseMenu
        self.hasActiveQTEOrMenuStep = hasActiveQTEOrMenuStep
    }
}

/// Immutable snapshot of the 1-minute 1 Hz CPU-style Live Expected-Score sparkline (`V(t) ∈ [0, 100]`).
public struct V3LiveVitalitySnapshot: Codable, Equatable, Sendable {
    public let liveScore: Double
    public let liveScoreRaw: Double
    public let liveScoreSlope10s: Double
    public let liveScoreHistory60: [Double]
    public let liveScoreReasonZh: String
    public let scoreDropAlert: Bool
    public let consecutiveLowSec: Int
    public let survivalRecommended: Bool
    public let stalledSec: Int
    public let unintendedPauseSec: Int
    public let sProgress: Double
    public let sSafety: Double
    public let sStage: Double
    public let pStall: Double
    public let survivalBounce: Double
    public let lastTickSec: Double
    public let sampleCount: Int

    public init(
        liveScore: Double,
        liveScoreRaw: Double,
        liveScoreSlope10s: Double,
        liveScoreHistory60: [Double],
        liveScoreReasonZh: String,
        scoreDropAlert: Bool,
        consecutiveLowSec: Int,
        survivalRecommended: Bool,
        stalledSec: Int = 0,
        unintendedPauseSec: Int = 0,
        sProgress: Double = 0.0,
        sSafety: Double = 0.0,
        sStage: Double = 0.0,
        pStall: Double = 0.0,
        survivalBounce: Double = 0.0,
        lastTickSec: Double = 0.0,
        sampleCount: Int = 0
    ) {
        self.liveScore = liveScore
        self.liveScoreRaw = liveScoreRaw
        self.liveScoreSlope10s = liveScoreSlope10s
        self.liveScoreHistory60 = liveScoreHistory60
        self.liveScoreReasonZh = liveScoreReasonZh
        self.scoreDropAlert = scoreDropAlert
        self.consecutiveLowSec = consecutiveLowSec
        self.survivalRecommended = survivalRecommended
        self.stalledSec = stalledSec
        self.unintendedPauseSec = unintendedPauseSec
        self.sProgress = sProgress
        self.sSafety = sSafety
        self.sStage = sStage
        self.pStall = pStall
        self.survivalBounce = survivalBounce
        self.lastTickSec = lastTickSec
        self.sampleCount = sampleCount
    }

    public static let initial = V3LiveVitalitySnapshot(
        liveScore: 50.0,
        liveScoreRaw: 50.0,
        liveScoreSlope10s: 0.0,
        liveScoreHistory60: [],
        liveScoreReasonZh: "⚪ 觀測待命中",
        scoreDropAlert: false,
        consecutiveLowSec: 0,
        survivalRecommended: false,
        stalledSec: 0,
        unintendedPauseSec: 0,
        sProgress: 0.0,
        sSafety: 0.0,
        sStage: 0.0,
        pStall: 0.0,
        survivalBounce: 0.0,
        lastTickSec: 0.0,
        sampleCount: 0
    )

    private static func round2(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 100.0).rounded() / 100.0
    }

    private static func round1(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 10.0).rounded() / 10.0
    }

    /// Top-level fields merged into `GET /api/v3/status`.
    public func toStatusFields() -> [String: Any] {
        [
            "liveScore": Self.round2(liveScore),
            "liveScoreRaw": Self.round2(liveScoreRaw),
            "liveScoreSlope10s": Self.round2(liveScoreSlope10s),
            "liveScoreHistory60": liveScoreHistory60.map(Self.round1),
            "liveScoreReasonZh": liveScoreReasonZh,
            "scoreDropAlert": scoreDropAlert,
            "consecutiveLowSec": consecutiveLowSec,
            "survivalRecommended": survivalRecommended,
            "liveVitality": [
                "sProgress": Self.round1(sProgress),
                "sSafety": Self.round1(sSafety),
                "sStage": Self.round1(sStage),
                "pStall": Self.round1(pStall),
                "survivalBounce": Self.round1(survivalBounce),
                "stalledSec": stalledSec,
                "unintendedPauseSec": unintendedPauseSec,
                "consecutiveLowSec": consecutiveLowSec,
                "sampleCount": sampleCount,
                "lastTickSec": Self.round2(lastTickSec)
            ]
        ]
    }
}

/// Thread-safe 1 Hz ring buffer computing the live expected-score vitality curve `V(t) ∈ [0, 100]`.
public final class V3LiveVitalityScoreTracker: @unchecked Sendable {
    public typealias Snapshot = V3LiveVitalitySnapshot

    public static let maxHistoryCount: Int = 60

    private let lock = NSLock()
    private var history60: [Double] = []
    private var lastTickSec: Double? = nil
    private var hasInitializedScore: Bool = false
    private var currentV: Double = 50.0
    private var stalledSec: Int = 0
    private var unintendedPauseSec: Int = 0
    private var consecutiveLowSec: Int = 0
    private var sampleCount: Int = 0
    private var latestSnapshot: Snapshot = .initial

    // Sub-second event latches so transient red-card events between 1 Hz ticks are never missed.
    private var pendingBusted: Bool = false
    private var pendingWasted: Bool = false
    private var pendingTriLeak: Bool = false

    public init() {
        history60.reserveCapacity(Self.maxHistoryCount + 1)
    }

    public var latest: Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return latestSnapshot
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        history60.removeAll(keepingCapacity: true)
        lastTickSec = nil
        hasInitializedScore = false
        currentV = 50.0
        stalledSec = 0
        unintendedPauseSec = 0
        consecutiveLowSec = 0
        sampleCount = 0
        pendingBusted = false
        pendingWasted = false
        pendingTriLeak = false
        latestSnapshot = .initial
    }

    /// Convenience 1 Hz tick overload with individual parameters (ideal for deterministic unit tests).
    @discardableResult
    public func tick(
        nowSec: Double,
        s1State: V3S1State = .inVehicle,
        motion: Double = 0.0,
        rawNeuralRiskProb: Double = 0.0,
        uC: Double = 0.85,
        gpsDetected: Bool = false,
        activeTag: String = "",
        activeCallStack: [String] = [],
        isWanted: Bool = false,
        isLowHP: Bool = false,
        isInWater: Bool = false,
        isBusted: Bool = false,
        isWasted: Bool = false,
        isTriLeak: Bool = false,
        isIntentionalBrakeOrMenu: Bool = false,
        isUnintendedPauseMenu: Bool = false,
        hasActiveQTEOrMenuStep: Bool = false
    ) -> Snapshot {
        let input = V3VitalityTelemetryInput(
            s1State: s1State,
            motion: motion,
            rawNeuralRiskProb: rawNeuralRiskProb,
            uC: uC,
            gpsDetected: gpsDetected,
            activeTag: activeTag,
            activeCallStack: activeCallStack,
            isWanted: isWanted,
            isLowHP: isLowHP,
            isInWater: isInWater,
            isBusted: isBusted,
            isWasted: isWasted,
            isTriLeak: isTriLeak,
            isIntentionalBrakeOrMenu: isIntentionalBrakeOrMenu,
            isUnintendedPauseMenu: isUnintendedPauseMenu,
            hasActiveQTEOrMenuStep: hasActiveQTEOrMenuStep
        )
        return tick(nowSec: nowSec, input: input)
    }

    /// Feeds telemetry at arbitrary rate (e.g. 60 Hz) and commits a new point into `history60` once per wall-clock second (`dt >= 1.0s`).
    @discardableResult
    public func tick(nowSec: Double, input: V3VitalityTelemetryInput) -> Snapshot {
        guard nowSec.isFinite else { return latest }
        lock.lock()
        defer { lock.unlock() }

        // Handle clock moving backwards gracefully.
        if let prevSec = lastTickSec, nowSec < prevSec - 5.0 {
            lastTickSec = nowSec
        }

        if let prevSec = lastTickSec {
            let dt = nowSec - prevSec
            if dt < (1.0 - 1e-6) {
                if input.isBusted { pendingBusted = true }
                if input.isWasted { pendingWasted = true }
                if input.isTriLeak { pendingTriLeak = true }
                return latestSnapshot
            }
        }

        let effBusted = input.isBusted || pendingBusted
        let effWasted = input.isWasted || pendingWasted
        let effTriLeak = input.isTriLeak || pendingTriLeak
        pendingBusted = false
        pendingWasted = false
        pendingTriLeak = false
        lastTickSec = nowSec

        let snap = commitOneSecondTickLocked(
            nowSec: nowSec,
            input: input,
            effBusted: effBusted,
            effWasted: effWasted,
            effTriLeak: effTriLeak
        )
        latestSnapshot = snap
        return snap
    }

    // MARK: - Core 1 Hz Scoring Engine

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func matchesNonDrivingActiveSF(tagLower: String, leafLower: String) -> (matched: Bool, labelZh: String) {
        let candidates: [(needle: String, label: String)] = [
            ("lock_and_approach", "鎖車靠近"),
            ("lock_acquire", "鎖車靠近"),
            ("qte_lockpick", "撬鎖 QTE"),
            ("lockpick", "撬鎖 QTE"),
            ("qte_mash_square", "連按 QTE"),
            ("qte_prompt_guard", "提示守護"),
            ("switch_seat", "換座駕駛"),
            ("navigate_menu_atlas", "選單導航"),
            ("set_paynspray_waypoint", "設定噴漆店導航"),
            ("sell_car_menu", "噴漆店賣車"),
            ("steal_car", "偷車登車")
        ]
        for c in candidates {
            if tagLower.contains(c.needle) || leafLower.contains(c.needle) {
                return (true, c.label)
            }
        }
        return (false, "")
    }

    private static func matchesDrivingSF(tagLower: String, leafLower: String, stackLower: [String]) -> Bool {
        let drivingNeedles = [
            "opt_a_toggle_shield",
            "opt_a_driving_shield",
            "corridor_sf_drive",
            "opt_a_drive",
            "drive_to_paynspray",
            "ego_stuck_rev",
            "bumper_unstuck",
            "upper_hood_brake",
            "crash_cut_brake"
        ]
        for n in drivingNeedles {
            if tagLower.contains(n) || leafLower.contains(n) || stackLower.contains(where: { $0.contains(n) }) {
                return true
            }
        }
        return false
    }

    private static func matchesSurvivalBounceTag(tagLower: String, leafLower: String) -> Bool {
        let bounceNeedles = [
            "ego_stuck_rev",
            "bumper_unstuck",
            "switch_seat",
            "k3_hotwire"
        ]
        for n in bounceNeedles {
            if tagLower.contains(n) || leafLower.contains(n) {
                return true
            }
        }
        return false
    }

    private static func matchesStealOrQTEStage(tagLower: String, leafLower: String, hasActiveQTEOrMenuStep: Bool) -> Bool {
        if hasActiveQTEOrMenuStep { return true }
        let needles = [
            "steal", "qte", "lockpick", "mash_square", "hotwire",
            "switch_seat", "lock_and_approach", "lock_acquire",
            "sell_car_menu", "navigate_menu_atlas", "set_paynspray_waypoint"
        ]
        for n in needles {
            if tagLower.contains(n) || leafLower.contains(n) {
                return true
            }
        }
        return false
    }

    private static func matchesIntentionalBrakeOrMenuTag(tagLower: String, leafLower: String) -> Bool {
        let needles = [
            "set_paynspray_waypoint",
            "navigate_menu_atlas",
            "sell_car_menu",
            "qte_lockpick",
            "qte_mash_square",
            "qte_prompt_guard",
            "upper_hood_brake",
            "crash_cut_brake",
            "intentional_brake",
            "map_search",
            "paynspray_sell"
        ]
        for n in needles {
            if tagLower.contains(n) || leafLower.contains(n) {
                return true
            }
        }
        return false
    }

    private func commitOneSecondTickLocked(
        nowSec: Double,
        input: V3VitalityTelemetryInput,
        effBusted: Bool,
        effWasted: Bool,
        effTriLeak: Bool
    ) -> Snapshot {
        let tagLower = input.activeTag.lowercased()
        let stackLower = input.activeCallStack.map { $0.lowercased() }
        let leafLower = stackLower.last ?? ""

        let isHardRedCard = effBusted || effWasted || effTriLeak || input.s1State == .busted
        let nonDrivingMatch = Self.matchesNonDrivingActiveSF(tagLower: tagLower, leafLower: leafLower)
        let isDrivingSF = Self.matchesDrivingSF(tagLower: tagLower, leafLower: leafLower, stackLower: stackLower)
        let isDrivingContext = !nonDrivingMatch.matched && (input.s1State == .inVehicle || isDrivingSF)
        let isIntentionalHold = input.isIntentionalBrakeOrMenu
            || input.hasActiveQTEOrMenuStep
            || Self.matchesIntentionalBrakeOrMenuTag(tagLower: tagLower, leafLower: leafLower)
        let isUnintendedPauseNow = input.isUnintendedPauseMenu
            || (input.s1State == .menu && !isIntentionalHold && !nonDrivingMatch.matched)

        // 1. S_progress ∈ [0, 60]
        let sProgress: Double
        if isHardRedCard {
            sProgress = 0.0
        } else if nonDrivingMatch.matched && (input.motion >= 0.35 || input.hasActiveQTEOrMenuStep) {
            let motionPart = 12.0 * Self.clamp(input.motion / 2.0, 0.0, 1.0)
            let stepPart = input.hasActiveQTEOrMenuStep ? 8.0 : 0.0
            sProgress = Self.clamp(35.0 + motionPart + stepPart, 35.0, 55.0)
        } else if isDrivingContext {
            sProgress = Self.clamp(
                45.0 * Self.clamp(input.motion / 3.5, 0.0, 1.0) + (input.gpsDetected ? 15.0 : 0.0),
                0.0,
                60.0
            )
        } else if input.s1State == .onFoot && input.motion >= 0.35 {
            sProgress = Self.clamp(30.0 * Self.clamp(input.motion / 2.5, 0.0, 1.0), 0.0, 35.0)
        } else {
            sProgress = 0.0
        }

        // 2. S_safety ∈ [0, 25]
        let sSafety: Double = isHardRedCard
            ? 0.0
            : Self.clamp(
                15.0 * Self.clamp(1.0 - input.rawNeuralRiskProb, 0.0, 1.0)
                    + 10.0 * Self.clamp(input.uC / 0.65, 0.0, 1.0),
                0.0,
                25.0
            )

        // 3. S_stage ∈ [0, 15]
        let sStage: Double
        if isHardRedCard {
            sStage = 0.0
        } else if input.s1State == .inVehicle {
            sStage = input.gpsDetected ? 15.0 : 10.0
        } else if Self.matchesStealOrQTEStage(
            tagLower: tagLower,
            leafLower: leafLower,
            hasActiveQTEOrMenuStep: input.hasActiveQTEOrMenuStep
        ) {
            sStage = 6.0
        } else if input.s1State == .onFoot {
            sStage = 3.0
        } else {
            sStage = 0.0
        }

        // 4. P_stall ∈ [0, 100]
        if isUnintendedPauseNow {
            unintendedPauseSec += 1
        } else {
            unintendedPauseSec = 0
        }

        let isStationaryStall = !isHardRedCard && input.motion < 0.35 && !isIntentionalHold
        if isStationaryStall {
            stalledSec += 1
        } else {
            stalledSec = 0
        }

        let pWall = min(100.0, Double(stalledSec) * 10.0)
        let pRisk = input.rawNeuralRiskProb > 0.65 ? 25.0 : 0.0
        let pWantedOrHP = (input.isWanted || input.isLowHP) ? 40.0 : 0.0
        let isWaterNow = input.isInWater || input.s1State == .inWater
        let pWaterOrPause = (isWaterNow || unintendedPauseSec > 3) ? 50.0 : 0.0
        let pStall = isHardRedCard
            ? 100.0
            : Self.clamp(pWall + pRisk + pWantedOrHP + pWaterOrPause, 0.0, 100.0)

        // 5. Survival SF Bounce (+20) when survival recovery SF regains motion >= 0.5
        let isSurvivalBounce = !isHardRedCard
            && Self.matchesSurvivalBounceTag(tagLower: tagLower, leafLower: leafLower)
            && input.motion >= 0.5
        let survivalBounce: Double = isSurvivalBounce ? 20.0 : 0.0

        // 6. Instantaneous target r(t) ∈ [0, 100] and Light EMA V(t)
        let rNow: Double = isHardRedCard
            ? 0.0
            : Self.clamp(sProgress + sSafety + sStage - pStall + survivalBounce, 0.0, 100.0)

        let nextV: Double
        if !hasInitializedScore {
            hasInitializedScore = true
            nextV = isHardRedCard ? 0.0 : rNow
        } else if isHardRedCard {
            let emaDrop = 0.65 * currentV + 0.35 * 0.0
            nextV = Self.clamp(min(emaDrop, 5.0), 0.0, 5.0)
        } else {
            nextV = Self.clamp(0.65 * currentV + 0.35 * rNow, 0.0, 100.0)
        }
        currentV = nextV

        // 7. 60-point 1 Hz sliding ring buffer (oldest -60s → newest NOW)
        history60.append(nextV)
        if history60.count > Self.maxHistoryCount {
            history60.removeFirst(history60.count - Self.maxHistoryCount)
        }
        sampleCount += 1

        // 8. 10s slope: V(t) - V(t-10)
        let slope10s: Double
        if history60.count <= 1 {
            slope10s = 0.0
        } else if history60.count > 10 {
            slope10s = history60[history60.count - 1] - history60[history60.count - 11]
        } else {
            slope10s = history60[history60.count - 1] - history60[0]
        }

        // 9. Alert & survival recommendation flags
        if nextV < 30.0 {
            consecutiveLowSec += 1
        } else {
            consecutiveLowSec = 0
        }
        let scoreDropAlert = consecutiveLowSec >= 15
        let survivalRecommended = (nextV < 40.0) || (slope10s < -12.0)

        // 10. Crisp diagnostic Chinese reason pill
        let reasonZh: String
        if effTriLeak {
            reasonZh = "💥 誤按△跳車 TriLeak (→0)"
        } else if effBusted || input.s1State == .busted {
            reasonZh = "🚔 落網 Busted 歸零 (→0)"
        } else if effWasted {
            reasonZh = "💀 陣亡 Wasted 歸零 (→0)"
        } else if isSurvivalBounce {
            reasonZh = "🛡️ 活命 SF 脫困反彈 (+20)"
        } else if isWaterNow {
            reasonZh = "🌊 落水受困 (-50)"
        } else if unintendedPauseSec > 3 {
            reasonZh = "⏸️ 誤開暫停選單 \(unintendedPauseSec)s (-50)"
        } else if input.isWanted || input.isLowHP {
            reasonZh = "🚨 警星/遇險 (-40)"
        } else if stalledSec > 0 {
            let wallPenaltyInt = min(100, stalledSec * 10)
            reasonZh = "⚠️ 卡柱不動 \(stalledSec)s (-\(wallPenaltyInt))"
        } else if input.rawNeuralRiskProb > 0.65 {
            reasonZh = "⚠️ 高碰撞風險 \(Int((input.rawNeuralRiskProb * 100.0).rounded()))% (-25)"
        } else if isDrivingContext && input.motion >= 0.35 && input.gpsDetected {
            reasonZh = "✅ 走廊巡航 +GPS"
        } else if isDrivingContext && input.motion >= 0.35 {
            reasonZh = "✅ 穩定行駛巡航"
        } else if nonDrivingMatch.matched && (input.motion >= 0.35 || input.hasActiveQTEOrMenuStep) {
            reasonZh = "🧩 執行任務 SF (\(nonDrivingMatch.labelZh))"
        } else if isIntentionalHold {
            reasonZh = "🧭 選單/減速作業中"
        } else if input.s1State == .onFoot && input.motion >= 0.35 {
            reasonZh = "🚶 步行推進中"
        } else {
            reasonZh = "⚪ 觀測待命中"
        }

        return Snapshot(
            liveScore: nextV,
            liveScoreRaw: rNow,
            liveScoreSlope10s: slope10s,
            liveScoreHistory60: history60,
            liveScoreReasonZh: reasonZh,
            scoreDropAlert: scoreDropAlert,
            consecutiveLowSec: consecutiveLowSec,
            survivalRecommended: survivalRecommended,
            stalledSec: stalledSec,
            unintendedPauseSec: unintendedPauseSec,
            sProgress: sProgress,
            sSafety: sSafety,
            sStage: sStage,
            pStall: pStall,
            survivalBounce: survivalBounce,
            lastTickSec: nowSec,
            sampleCount: sampleCount
        )
    }
}
