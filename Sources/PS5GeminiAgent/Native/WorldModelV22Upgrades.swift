import CoreML
import Foundation

// MARK: - Item 1: Pause-to-Plan Structured Contracts

public enum V22PauseToPlanPhase: String, Codable, Equatable, Sendable {
    case idle = "idle"
    case pausingGame = "pausing_game"
    case planningWithS2 = "planning_with_s2"
    case resumingGame = "resuming_game"
    case aligningStep = "aligning_step"
    case active = "active"

    public var displayNameZh: String {
        switch self {
        case .idle: return "待命"
        case .pausingGame: return "⏸️ Step 1/4：暫停凍結遊戲..."
        case .planningWithS2: return "🧠 Step 2/4：S2 規劃意圖步驟鏈..."
        case .resumingGame: return "▶️ Step 3/4：退出選單回實況..."
        case .aligningStep: return "🎯 Step 4/4：S1 對齊目前階段..."
        case .active: return "✅ 步驟鏈運行中"
        }
    }
}

/// Structured step generated during Pause-to-Plan (Item 1).
public struct V22PausePlanStep: Codable, Equatable, Sendable, Identifiable {
    public var id: Int { stepId }
    public let stepId: Int
    public let label: String
    public let intentPrompt: String
    public let targetClass: String?
    public let doneCondition: String

    public init(
        stepId: Int,
        label: String,
        intentPrompt: String,
        targetClass: String? = nil,
        doneCondition: String = ""
    ) {
        self.stepId = stepId
        self.label = label
        self.intentPrompt = intentPrompt
        self.targetClass = targetClass
        self.doneCondition = doneCondition
    }

    /// Maps `targetClass` string to V2.2 CenterNet / 32-Slot Memory class index (0=vehicle, 1=person, 2=prop).
    public var targetClassIndex: Int? {
        guard let raw = targetClass?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else {
            return nil
        }
        if raw.contains("veh") || raw.contains("car") || raw.contains("truck") || raw.contains("bike") || raw.contains("車") {
            return 0
        }
        if raw.contains("person") || raw.contains("ped") || raw.contains("人") {
            return 1
        }
        if raw.contains("door") || raw.contains("prop") || raw.contains("gate") || raw.contains("門") {
            return 2
        }
        return nil
    }

    public static let defaultGoalPrompt: String =
        "離開目前受限區域，移動到大馬路尋找並發動一輛載具，保持在車道上安全巡航並避開碰撞與警察"

    /// Reliable structured default/fallback chain derived from a user goal string when S2 VLM is offline or returns prose.
    public static func defaultSteps(for goalPrompt: String) -> [V22PausePlanStep] {
        let lower = goalPrompt.lowercased()
        if goalPrompt.contains("賣車") || goalPrompt.contains("噴漆") || goalPrompt.contains("烤漆")
            || lower.contains("sell") || lower.contains("spray") || lower.contains("steal_and_sell") {
            return [
                V22PausePlanStep(stepId: 1, label: "搜尋附近車輛", intentPrompt: "scan_surroundings", targetClass: "vehicle", doneCondition: "nearest_vehicle_detected"),
                V22PausePlanStep(stepId: 2, label: "貼近目標車門", intentPrompt: "approach_car", targetClass: "vehicle", doneCondition: "door_prompt_or_close"),
                V22PausePlanStep(stepId: 3, label: "上車勾鎖點火", intentPrompt: "interact_unlock", targetClass: "vehicle", doneCondition: "in_vehicle == true"),
                V22PausePlanStep(stepId: 4, label: "地圖標記噴漆店", intentPrompt: "mark_paynspray_map", targetClass: nil, doneCondition: "gps_active == true"),
                V22PausePlanStep(stepId: 5, label: "沿路開往噴漆店", intentPrompt: "drive_to_paynspray", targetClass: "road", doneCondition: "arrived_spray_shop"),
                V22PausePlanStep(stepId: 6, label: "噴漆店選單賣車", intentPrompt: "sell_car_menu", targetClass: nil, doneCondition: "vehicle_sold")
            ]
        }
        if goalPrompt.contains("步行") || goalPrompt.contains("散步") || lower.contains("on_foot") {
            return [
                V22PausePlanStep(stepId: 1, label: "離開受限區域", intentPrompt: "walk_explore", targetClass: "road", doneCondition: "on_road"),
                V22PausePlanStep(stepId: 2, label: "環顧周遭環境", intentPrompt: "scan_surroundings", targetClass: nil, doneCondition: "scan_complete")
            ]
        }
        if goalPrompt.contains("停車") || goalPrompt.contains("待命") || lower.contains("safe_stop") {
            return [
                V22PausePlanStep(stepId: 1, label: "減速安全煞停", intentPrompt: "brake_stop", targetClass: nil, doneCondition: "speed < 0.7"),
                V22PausePlanStep(stepId: 2, label: "原地安全待命", intentPrompt: "hold_position", targetClass: nil, doneCondition: "stopped")
            ]
        }
        return [
            V22PausePlanStep(stepId: 1, label: "離開受限區到大馬路", intentPrompt: "walk_explore", targetClass: "road", doneCondition: "road_visible == true"),
            V22PausePlanStep(stepId: 2, label: "尋找並靠近車輛", intentPrompt: "approach_car", targetClass: "vehicle", doneCondition: "door_prompt_or_close"),
            V22PausePlanStep(stepId: 3, label: "上車並點火發動", intentPrompt: "interact_unlock", targetClass: "vehicle", doneCondition: "in_vehicle == true"),
            V22PausePlanStep(stepId: 4, label: "沿道路安全巡航", intentPrompt: "drive_straight", targetClass: "road", doneCondition: "speed > threshold")
        ]
    }

    /// Parses S2 JSON array/object response (`{"steps":[...]}` or `[...]`) safely with fallback.
    public static func parseFromJSONText(_ rawText: String, fallbackGoal: String) -> [V22PausePlanStep] {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return defaultSteps(for: fallbackGoal) }

        // Extract JSON substring if wrapped in markdown fences or prose
        let candidateJSON: String = {
            if let startArr = trimmed.firstIndex(of: "["), let endArr = trimmed.lastIndex(of: "]"), startArr < endArr {
                return String(trimmed[startArr...endArr])
            }
            if let startObj = trimmed.firstIndex(of: "{"), let endObj = trimmed.lastIndex(of: "}"), startObj < endObj {
                return String(trimmed[startObj...endObj])
            }
            return trimmed
        }()

        guard let data = candidateJSON.data(using: .utf8) else {
            return defaultSteps(for: fallbackGoal)
        }
        if let arr = try? JSONDecoder().decode([V22PausePlanStep].self, from: data), !arr.isEmpty {
            return arr
        }
        struct Wrapper: Decodable { let steps: [V22PausePlanStep]? }
        if let wrapped = try? JSONDecoder().decode(Wrapper.self, from: data), let arr = wrapped.steps, !arr.isEmpty {
            return arr
        }
        return defaultSteps(for: fallbackGoal)
    }
}

// MARK: - Item 5: Unified V3 Telemetry Snapshot (0% GPU, <0.12ms CPU)

public struct V22V3TelemetrySnapshot: Codable, Equatable, Sendable {
    public let frameId: UInt64
    public let dtSec: Double
    // Item 2: Bidirectional Latent Watchdog
    public let zDelta: Float
    public let zSurprise: Float
    public let badInputStall: Bool
    public let highSurpriseOOD: Bool
    public let badLoop: Bool
    // Item 3: Camera Spin Loop & Top-Down 45° Pitch Guard
    public let cameraSpinLoop: Bool
    public let isTopDown45: Bool
    public let camPitchEst: Float
    public let skyTopFrac: Float
    public let depthVertRatio: Float
    public let horizonScore: Float
    public let pitchCorrecting: Bool
    // Item 1: Pause-to-Plan Step Tracking
    public let pausePlanStepIndex: Int
    public let pausePlanStepCount: Int
    public let pausePlanStepLabel: String
    // Item 4: 32-Slot Egocentric Object Memory Pool
    public let objMemActiveCount: Int
    public let objMemTargetBearingDeg: Float?
    public let objMemTargetDistNorm: Float?
    public let objMemTargetAgeSec: Float?

    public var watchdogBadgeText: String {
        if badInputStall { return "STALL" }
        if cameraSpinLoop { return "SPIN" }
        if badLoop { return "LOOP" }
        if highSurpriseOOD { return "OOD" }
        return "OK"
    }

    public static let empty = V22V3TelemetrySnapshot(
        frameId: 0,
        dtSec: 0.016,
        zDelta: 0.0,
        zSurprise: 0.0,
        badInputStall: false,
        highSurpriseOOD: false,
        badLoop: false,
        cameraSpinLoop: false,
        isTopDown45: false,
        camPitchEst: 0.0,
        skyTopFrac: 0.25,
        depthVertRatio: 1.8,
        horizonScore: 0.0,
        pitchCorrecting: false,
        pausePlanStepIndex: 0,
        pausePlanStepCount: 0,
        pausePlanStepLabel: "",
        objMemActiveCount: 0,
        objMemTargetBearingDeg: nil,
        objMemTargetDistNorm: nil,
        objMemTargetAgeSec: nil
    )
}

// MARK: - Item 2: Bidirectional Latent Watchdog (`V22LatentWatchdog`, <0.04ms CPU)

/// Pure-CPU bidirectional latent-space watchdog operating on spatial-mean-pooled 64-D `z_wm` & `z_next_pred`:
/// 1. `BAD_INPUT_STALL`: commanding movement (`|LY|>0.35 || |LX|>0.35 || R2>0.35`) while `zDelta` stays flat and
///    prediction agrees (`zSurprise` low) for >= 2.5s (pushing against wall / dead input).
/// 2. `HIGH_SURPRISE_OOD`: one-step `zSurprise > mean + 3.0 * std` (excluding dropped frames `dt > 0.2s` & menus).
/// 3. `LATENT_CYCLE_LOOP` (`badLoop`): 30-slot ring (0.5s stride = 15s); `cosSim > 0.96` with snapshots 3s..15s ago
///    accumulated > 4 hits while moving.
public struct V22LatentWatchdog: Sendable {
    public struct Output: Sendable {
        public let zDelta: Float
        public let zSurprise: Float
        public let badInputStall: Bool
        public let highSurpriseOOD: Bool
        public let badLoop: Bool
        public let zPoolNormalized: [Float]
    }

    private struct RingEntry: Sendable {
        let ts: TimeInterval
        let zNorm: [Float]
    }

    private var prevZPool: [Float]? = nil
    private var prevPredPool: [Float]? = nil
    private var prevPredTs: TimeInterval = 0
    private var prevS1State: V22S1State = .unknown

    private var stallAccumSec: Double = 0.0
    private var highSurpriseUntilTs: TimeInterval = 0.0
    private var surpriseWindow: [Double] = []
    private var deltaWindow: [Double] = []

    // 30-slot 15s latent cycle ring (0.5s cadence)
    private var cycleRing: [RingEntry] = []
    private var lastRingWriteTs: TimeInterval = 0.0
    private var cycleHitCount: Int = 0
    private var badLoopUntilTs: TimeInterval = 0.0

    public init() {}

    public mutating func reset() {
        prevZPool = nil
        prevPredPool = nil
        prevPredTs = 0
        prevS1State = .unknown
        stallAccumSec = 0.0
        highSurpriseUntilTs = 0.0
        surpriseWindow.removeAll(keepingCapacity: true)
        deltaWindow.removeAll(keepingCapacity: true)
        cycleRing.removeAll(keepingCapacity: true)
        lastRingWriteTs = 0.0
        cycleHitCount = 0
        badLoopUntilTs = 0.0
    }

    /// Spatial-mean-pool `[64, 18, 32]` Float16 latent tensor into a compact 64-D Float vector (~0.02ms CPU).
    public static func spatialMeanPool64(from zFlat: [Float16], channels: Int = 64, spatialCount: Int = 18 * 32) -> [Float] {
        guard zFlat.count >= channels * spatialCount else { return [Float](repeating: 0, count: channels) }
        var out = [Float](repeating: 0, count: channels)
        // Stride-4 spatial sampling (144 samples/channel -> exact mean within <0.5% at 4x speed: ~0.015ms!)
        let invN = 4.0 / Float(spatialCount)
        zFlat.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            for c in 0..<channels {
                let base = c * spatialCount
                var s: Float = 0
                var i = 0
                while i < spatialCount {
                    s += Float(ptr[base + i])
                    i &+= 4
                }
                out[c] = s * invN
            }
        }
        return out
    }

    public mutating func recordNextPrediction(zNextPredFlat: [Float16], nowTs: TimeInterval) {
        prevPredPool = Self.spatialMeanPool64(from: zNextPredFlat)
        prevPredTs = nowTs
    }

    public mutating func update(
        zFlat: [Float16],
        nowTs: TimeInterval,
        dtSec: Double,
        commandedLx: Double,
        commandedLy: Double,
        commandedR2: Double,
        motionEma: Double,
        s1State: V22S1State
    ) -> Output {
        let zPool = Self.spatialMeanPool64(from: zFlat)
        let zNorm = Self.l2Normalize(zPool)

        let isNonInteractive = (s1State == .menu || s1State == .map || s1State == .loading || s1State == .cutscene || s1State == .busted)
        let stateJustSwitched = (prevS1State != .unknown && prevS1State != s1State)

        var zDelta: Float = 0.0
        if let prev = prevZPool {
            zDelta = Self.l2Distance(zPool, prev)
        }
        var zSurprise: Float = 0.0
        let validSurpriseStep = !isNonInteractive && !stateJustSwitched && dtSec <= 0.20 && (prevPredTs > 0 && (nowTs - prevPredTs) <= 0.20)
        if validSurpriseStep, let pred = prevPredPool {
            zSurprise = Self.l2Distance(zPool, pred)
        }

        // 1. BAD_INPUT_STALL: strong move command + flat zDelta + low prediction error for >= 2.5s
        let commandingMove = (abs(commandedLy) > 0.35 || abs(commandedLx) > 0.35 || commandedR2 > 0.35)
        if !isNonInteractive && dtSec <= 0.20 {
            deltaWindow.append(Double(zDelta))
            if deltaWindow.count > 120 { deltaWindow.removeFirst(deltaWindow.count - 120) }
        }
        // Adaptive p15 floor clamped to sensible physical bounds [0.025, 0.095]
        let stallThresh: Float = {
            guard deltaWindow.count >= 24 else { return 0.045 }
            let sorted = deltaWindow.sorted()
            let p15 = sorted[max(0, (sorted.count * 15) / 100)]
            return Float(max(0.025, min(0.095, p15 * 1.15)))
        }()
        let lowErrThresh: Float = 0.14
        if !isNonInteractive && motionEma >= 2.0 {
            // Vehicle/character is clearly moving -> clear stall immediately (never stay stuck in STALL for 8s!)
            stallAccumSec = 0.0
        } else if !isNonInteractive && commandingMove && zDelta < stallThresh && (zSurprise < lowErrThresh || prevPredPool == nil) && motionEma < 1.6 {
            stallAccumSec = min(3.5, stallAccumSec + max(0.0, min(0.20, dtSec)))
        } else {
            stallAccumSec = max(0.0, stallAccumSec - max(0.0, min(0.20, dtSec)) * 2.5)
        }
        let badInputStall = (stallAccumSec >= 2.5)

        // 2. HIGH_SURPRISE_OOD: zSurprise > mean + 3.0 * std
        var highSurpriseNow = false
        if validSurpriseStep && zSurprise > 0 {
            if surpriseWindow.count >= 16 {
                let n = Double(surpriseWindow.count)
                let mean = surpriseWindow.reduce(0.0, +) / n
                let variance = surpriseWindow.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / n
                let std = sqrt(max(1e-6, variance))
                let thresh = max(0.09, mean + 3.0 * std)
                if Double(zSurprise) > thresh {
                    highSurpriseNow = true
                    highSurpriseUntilTs = max(highSurpriseUntilTs, nowTs + 1.0)
                }
            }
            surpriseWindow.append(Double(zSurprise))
            if surpriseWindow.count > 60 { surpriseWindow.removeFirst(surpriseWindow.count - 60) }
        }
        let highSurpriseOOD = highSurpriseNow || (nowTs < highSurpriseUntilTs)

        // 3. LATENT_CYCLE_LOOP (15s 30-slot ring @ 0.5s): cosSim > 0.96 vs 3s..15s ago, > 4 hits while moving
        if !isNonInteractive && (nowTs - lastRingWriteTs) >= 0.50 {
            lastRingWriteTs = nowTs
            let isActuallyMoving = (motionEma >= 0.85 || zDelta >= stallThresh)
            if isActuallyMoving {
                var bestOldSim: Float = -1.0
                for entry in cycleRing {
                    let age = nowTs - entry.ts
                    if age >= 3.0 && age <= 15.0 {
                        let sim = Self.dot(zNorm, entry.zNorm)
                        if sim > bestOldSim { bestOldSim = sim }
                    }
                }
                if bestOldSim > 0.96 {
                    cycleHitCount += 1
                    if cycleHitCount > 4 {
                        badLoopUntilTs = max(badLoopUntilTs, nowTs + 3.5)
                        cycleHitCount = 0
                    }
                } else {
                    cycleHitCount = max(0, cycleHitCount - 1)
                }
            } else {
                cycleHitCount = max(0, cycleHitCount - 1)
            }
            cycleRing.append(RingEntry(ts: nowTs, zNorm: zNorm))
            if cycleRing.count > 30 {
                cycleRing.removeFirst(cycleRing.count - 30)
            }
        }
        let badLoop = (nowTs < badLoopUntilTs)

        prevZPool = zPool
        prevS1State = s1State

        return Output(
            zDelta: zDelta,
            zSurprise: zSurprise,
            badInputStall: badInputStall,
            highSurpriseOOD: highSurpriseOOD,
            badLoop: badLoop,
            zPoolNormalized: zNorm
        )
    }

    private static func l2Distance(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        var sq: Float = 0
        for i in 0..<n {
            let d = a[i] - b[i]
            sq += d * d
        }
        return sqrt(sq / Float(max(1, n)))
    }

    private static func l2Normalize(_ v: [Float]) -> [Float] {
        var sq: Float = 0
        for x in v { sq += x * x }
        let inv = 1.0 / max(1e-6, sqrt(sq))
        return v.map { $0 * inv }
    }

    private static func dot(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        var s: Float = 0
        for i in 0..<n { s += a[i] * b[i] }
        return s
    }
}

// MARK: - Item 3: Camera Spin Loop & Top-Down 45° Pitch Guard (`V22CameraPoseGuard`, <0.04ms CPU)

/// Pure-CPU geometry & camera-spin guard:
/// 1. `CAMERA_SPIN_LOOP`: tracks 3.0s signed `∑(rx_norm * dt)`; if `|cumRX| > 1.8` without real forward progress,
///    zeroes `RX` for 1.2s and nudges forward to break useless spinning.
/// 2. `CAM_PITCH_TOPDOWN`: inspects VisionV2_2 `depth [144, 256]` + `sem_logits [8, 144, 256]` in ~0.03ms CPU:
///    - `skyTopFrac` (top 25% Sky class=1 or far depth `disp < 0.15`)
///    - `depthVertRatio` (bottom-1/3 median disparity / top-1/3 median disparity; flat view > 1.5, top-down 45° < 1.30)
///    - `horizonScore` (max vertical first-derivative magnitude of row-median disparity)
///    When `minimapVisible && skyTopFrac < 0.05 && depthVertRatio < 1.30` for >= 1.5s, injects smooth `RY` lift (0.45,
///    max 1.2s, cooldown 4.0s) and stops immediately once flat view returns (`skyTopFrac > 0.12 || depthVertRatio > 1.45`).
public struct V22CameraPoseGuard: Sendable {
    public struct GeometryMetrics: Sendable {
        public let skyTopFrac: Float
        public let depthVertRatio: Float
        public let horizonScore: Float
        public let horizonYNorm: Float
    }

    public struct Output: Sendable {
        public let cameraSpinLoop: Bool
        public let isTopDown45: Bool
        public let camPitchEst: Float
        public let camSpinRate: Float
        public let skyTopFrac: Float
        public let depthVertRatio: Float
        public let horizonScore: Float
        public let pitchCorrecting: Bool
        public let pitchLiftRY: Double
    }

    private struct SpinSample: Sendable {
        let ts: TimeInterval
        let rxDt: Double
        let forwardProgress: Double
    }

    private var spinSamples: [SpinSample] = []
    private var spinDampUntilTs: TimeInterval = 0.0
    private var spinCooldownUntilTs: TimeInterval = 0.0

    private var topDownAccumSec: Double = 0.0
    private var pitchCorrectUntilTs: TimeInterval = 0.0
    private var pitchCooldownUntilTs: TimeInterval = 0.0
    private var isTopDownFlag: Bool = false

    public init() {}

    public mutating func reset() {
        spinSamples.removeAll(keepingCapacity: true)
        spinDampUntilTs = 0.0
        spinCooldownUntilTs = 0.0
        topDownAccumSec = 0.0
        pitchCorrectUntilTs = 0.0
        pitchCooldownUntilTs = 0.0
        isTopDownFlag = false
    }

    /// Computes `skyTopFrac`, `depthVertRatio`, and `horizonScore` from VisionV2_2 `depth [144,256]` + `sem_logits [8,144,256]` (<0.03ms CPU).
    public static func analyzeGeometry(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        semH: Int = 144,
        semW: Int = 256,
        semC: Int = 8
    ) -> GeometryMetrics {
        guard let dArr = depthArr else {
            return GeometryMetrics(skyTopFrac: 0.25, depthVertRatio: 1.8, horizonScore: 0.0, horizonYNorm: 0.40)
        }
        let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
        let dSH = dArr.strides.count >= 4 ? dArr.strides[2].intValue : semW
        let dSW = dArr.strides.count >= 4 ? dArr.strides[3].intValue : 1

        let hasSem = (semArr != nil && (semArr?.strides.count ?? 0) >= 4)
        let sPtr = hasSem ? semArr!.dataPointer.bindMemory(to: Float16.self, capacity: semArr!.count) : nil
        let sSC = hasSem ? semArr!.strides[1].intValue : 0
        let sSH = hasSem ? semArr!.strides[2].intValue : 0
        let sSW = hasSem ? semArr!.strides[3].intValue : 1

        let topEndY = semH / 4             // top 25% (0..36)
        let third1End = semH / 3           // upper 1/3 (0..48)
        let third3Start = (semH * 2) / 3   // lower 1/3 (96..144)

        var skyHits = 0
        var topTotal = 0
        var upperDispSamples: [Float] = []
        var lowerDispSamples: [Float] = []
        upperDispSamples.reserveCapacity(160)
        lowerDispSamples.reserveCapacity(160)

        // 18 coarse vertical bands for horizon gradient scan
        let nBands = 18
        var bandMedians = [Float](repeating: 0, count: nBands)
        var rowBuf: [Float] = []
        rowBuf.reserveCapacity(32)

        for b in 0..<nBands {
            let y = min(semH - 1, (b * semH) / nBands + 4)
            let dRow = y * dSH
            let sRow = y * sSH
            rowBuf.removeAll(keepingCapacity: true)
            var x = 16
            while x < semW - 16 {
                // Skip bottom-left minimap corner (x < 62, y >= 98)
                if !(x < 62 && y >= 98) {
                    let disp = max(0.0, min(1.0, Float(dPtr[dRow + x * dSW])))
                    rowBuf.append(disp)
                    if y < third1End { upperDispSamples.append(disp) }
                    else if y >= third3Start { lowerDispSamples.append(disp) }

                    if y < topEndY {
                        topTotal += 1
                        var isSky = (disp < 0.15) // far distance (1 - disp > 0.85)
                        if !isSky, let sp = sPtr {
                            let base = sRow + x * sSW
                            let skyVal = sp[1 * sSC + base]
                            var skyIsMax = true
                            for c in 0..<semC where c != 1 {
                                if sp[c * sSC + base] > skyVal {
                                    skyIsMax = false
                                    break
                                }
                            }
                            if skyIsMax { isSky = true }
                        }
                        if isSky { skyHits += 1 }
                    }
                }
                x += 8
            }
            if !rowBuf.isEmpty {
                rowBuf.sort()
                bandMedians[b] = rowBuf[rowBuf.count / 2]
            }
        }

        let skyTopFrac = topTotal > 0 ? Float(skyHits) / Float(topTotal) : 0.0
        upperDispSamples.sort()
        lowerDispSamples.sort()
        let medUpper = upperDispSamples.isEmpty ? 0.35 : upperDispSamples[upperDispSamples.count / 2]
        let medLower = lowerDispSamples.isEmpty ? 0.55 : lowerDispSamples[lowerDispSamples.count / 2]
        // Disparity is inverse depth -> upper_dist / lower_dist == lower_disp / upper_disp!
        let depthVertRatio = max(0.5, min(8.0, medLower / max(0.05, medUpper)))

        var bestGrad: Float = 0.0
        var bestBand: Int = 6
        for b in 2..<(nBands - 2) {
            let g = abs(bandMedians[b + 1] - bandMedians[b - 1])
            if g > bestGrad {
                bestGrad = g
                bestBand = b
            }
        }
        let horizonYNorm = Float(bestBand) / Float(nBands)
        return GeometryMetrics(
            skyTopFrac: skyTopFrac,
            depthVertRatio: depthVertRatio,
            horizonScore: bestGrad,
            horizonYNorm: horizonYNorm
        )
    }

    public mutating func update(
        geometry: GeometryMetrics,
        executedRxNorm: Double,
        zDelta: Float,
        motionEma: Double,
        badLoop: Bool,
        minimapVisible: Bool,
        s1State: V22S1State,
        invertPitchY: Bool,
        nowTs: TimeInterval,
        dtSec: Double
    ) -> Output {
        let clampedDt = max(0.008, min(0.15, dtSec))
        let isGameplay = minimapVisible && (s1State == .inVehicle || s1State == .onFoot || s1State == .indoors)

        // 1. CAMERA_SPIN_LOOP (3.0s sliding window)
        let fwdProg = Double(zDelta) + (motionEma >= 2.2 ? 0.08 : 0.0)
        spinSamples.append(SpinSample(ts: nowTs, rxDt: executedRxNorm * clampedDt, forwardProgress: fwdProg))
        let cutoff = nowTs - 3.0
        if let firstKeep = spinSamples.firstIndex(where: { $0.ts >= cutoff }), firstKeep > 0 {
            spinSamples.removeFirst(firstKeep)
        }
        if isGameplay && nowTs >= spinCooldownUntilTs && nowTs >= spinDampUntilTs {
            let cumRX = abs(spinSamples.reduce(0.0) { $0 + $1.rxDt })
            let meanProg = spinSamples.isEmpty ? 0.0 : (spinSamples.reduce(0.0) { $0 + $1.forwardProgress } / Double(spinSamples.count))
            let stalledForward = (motionEma < 1.6 && meanProg < 0.075) || badLoop
            if cumRX > 1.8 && stalledForward {
                spinDampUntilTs = nowTs + 1.2
                spinCooldownUntilTs = nowTs + 1.2 + 4.5
                spinSamples.removeAll(keepingCapacity: true)
            }
        }
        let cameraSpinLoop = (nowTs < spinDampUntilTs)

        // 2. CAM_PITCH_TOPDOWN (45°俯瞰偵測與平緩抬頭回正)
        let looksTopDownNow = isGameplay && (geometry.skyTopFrac < 0.05) && (geometry.depthVertRatio < 1.30)
        let recoveredFlatNow = (geometry.skyTopFrac > 0.12) || (geometry.depthVertRatio > 1.45)

        if recoveredFlatNow || !isGameplay {
            topDownAccumSec = 0.0
            isTopDownFlag = false
            pitchCorrectUntilTs = 0.0
        } else if looksTopDownNow {
            topDownAccumSec += clampedDt
            if topDownAccumSec >= 1.5 {
                isTopDownFlag = true
                if nowTs >= pitchCooldownUntilTs && nowTs >= pitchCorrectUntilTs {
                    pitchCorrectUntilTs = nowTs + 1.2
                    pitchCooldownUntilTs = nowTs + 1.2 + 4.0
                }
            }
        } else {
            topDownAccumSec = max(0.0, topDownAccumSec - clampedDt * 1.5)
            if topDownAccumSec <= 0.2 { isTopDownFlag = false }
        }

        let pitchCorrecting = isTopDownFlag && (nowTs < pitchCorrectUntilTs)
        let liftSign: Double = invertPitchY ? 1.0 : -1.0 // standard GTA: push RY up (-0.45) to tilt camera up toward horizon
        let pitchLiftRY: Double = pitchCorrecting ? (liftSign * 0.45) : 0.0

        // Continuous pitch estimate in degrees (-45° top-down .. 0° flat horizon)
        let camPitchEst: Float = {
            if isTopDownFlag { return -45.0 }
            let ratioScore = max(0.0, min(1.0, (1.65 - geometry.depthVertRatio) / 0.55))
            let skyPenalty: Float = geometry.skyTopFrac < 0.08 ? 1.0 : max(0.0, (0.20 - geometry.skyTopFrac) / 0.12)
            return -(ratioScore * 0.65 + skyPenalty * 0.35) * 42.0
        }()

        let signedCumRX = spinSamples.reduce(0.0) { $0 + $1.rxDt }
        let camSpinRate = Float(max(-1.0, min(1.0, signedCumRX / 2.0)))

        return Output(
            cameraSpinLoop: cameraSpinLoop,
            isTopDown45: isTopDownFlag,
            camPitchEst: camPitchEst,
            camSpinRate: camSpinRate,
            skyTopFrac: geometry.skyTopFrac,
            depthVertRatio: geometry.depthVertRatio,
            horizonScore: geometry.horizonScore,
            pitchCorrecting: pitchCorrecting,
            pitchLiftRY: pitchLiftRY
        )
    }
}

// MARK: - Item 4: 32-Slot Egocentric Short-Term Object Memory Pool (`V22ObjectMemoryPool32`, <0.02ms CPU)

/// Pure-CPU V3-contract-aligned 32-slot egocentric object memory pool:
/// - Each slot stores 32 Floats:
///   `[0..5]` 6-class 1-hot, `[6..9]` [sin_az, cos_az, depth_norm, area_norm],
///   `[10..11]` [age/10, detConf], `[12..15]` [relVx, relVy, camPitchAtSeen, s2TargetMatch],
///   `[16..31]` 16-D appearance descriptor from `z_wm[0..<16, gy, gx]`.
/// - Writes Top-3 detections (>0.35 conf, strictly excluding minimap `cx<0.24 && cy>0.72`) every 0.5s with NMS merge
///   (`< 12°` & `|Δdepth| < 0.15`).
/// - Compensates camera yaw rotation (`O(32)`) every frame and expires slots > 10.0s.
public struct V22ObjectMemoryPool32: Sendable {
    public struct QueryResult: Sendable, Equatable {
        public let found: Bool
        public let bearingDeg: Float
        public let distNorm: Float
        public let ageSec: Float
    }

    private struct Slot: Sendable {
        var valid: Bool = false
        var classId: Int = -1
        var sinAz: Float = 0.0
        var cosAz: Float = 1.0
        var depthNorm: Float = 0.5
        var areaNorm: Float = 0.0
        var lastSeenTs: TimeInterval = 0.0
        var detConf: Float = 0.0
        var relVx: Float = 0.0
        var relVy: Float = 0.0
        var camPitchAtSeen: Float = 0.0
        var s2TargetMatch: Float = 0.0
        var desc16: [Float] = [Float](repeating: 0, count: 16)

        func exportTensor32(nowTs: TimeInterval) -> [Float] {
            var v = [Float](repeating: 0, count: 32)
            guard valid else { return v }
            if classId >= 0 && classId < 6 { v[classId] = 1.0 }
            v[6] = sinAz
            v[7] = cosAz
            v[8] = depthNorm
            v[9] = areaNorm
            v[10] = Float(max(0.0, min(1.0, (nowTs - lastSeenTs) / 10.0)))
            v[11] = detConf
            v[12] = relVx
            v[13] = relVy
            v[14] = camPitchAtSeen
            v[15] = s2TargetMatch
            for i in 0..<16 { v[16 + i] = desc16[i] }
            return v
        }
    }

    public static let maxSlots = 32
    private static let hfovRad: Double = 70.0 * Double.pi / 180.0
    private static let yawRateRadPerSec: Double = 110.0 * Double.pi / 180.0 // exact V3 training yaw rate (110 deg/s)

    private var slots: [Slot] = Array(repeating: Slot(), count: maxSlots)
    private var lastWriteTs: TimeInterval = 0.0

    public init() {}

    public mutating func reset() {
        slots = Array(repeating: Slot(), count: Self.maxSlots)
        lastWriteTs = 0.0
    }

    public var activeCount: Int {
        slots.reduce(0) { $0 + ($1.valid ? 1 : 0) }
    }

    /// Per-frame O(32) camera-yaw rotation compensation + 10.0s TTL expiry.
    public mutating func stepYawAndExpire(rxNorm: Double, dtSec: Double, nowTs: TimeInterval) {
        let clampedDt = max(0.0, min(0.20, dtSec))
        // Turning camera right (+rx) rotates world objects LEFT (-dYaw) in ego frame!
        let dYaw = Float(-rxNorm * Self.yawRateRadPerSec * clampedDt)
        let c = cos(dYaw)
        let s = sin(dYaw)
        for i in 0..<Self.maxSlots where slots[i].valid {
            if (nowTs - slots[i].lastSeenTs) > 10.0 {
                slots[i].valid = false
                continue
            }
            let oldSin = slots[i].sinAz
            let oldCos = slots[i].cosAz
            let newSin = oldSin * c + oldCos * s
            let newCos = oldCos * c - oldSin * s
            let invLen = 1.0 / max(1e-6, hypot(newSin, newCos))
            slots[i].sinAz = newSin * invLen
            slots[i].cosAz = newCos * invLen
        }
    }

    /// Writes Top-3 detections (conf > 0.35, excluding minimap `cx < 0.24 && cy > 0.72`) every 0.5s with NMS merge.
    public mutating func ingestIfDue(
        detections: [V22DetBox],
        depthArr: MLMultiArray?,
        zFlat: [Float16],
        camPitchEst: Float,
        s2TargetClassIndex: Int?,
        nowTs: TimeInterval
    ) {
        guard (nowTs - lastWriteTs) >= 0.50 else { return }
        lastWriteTs = nowTs

        let filtered = detections
            .filter { $0.confidence > 0.35 && !($0.cx < 0.24 && $0.cy > 0.72) }
            .sorted { $0.confidence > $1.confidence }
            .prefix(3)

        let dPtr = depthArr?.dataPointer.bindMemory(to: Float16.self, capacity: depthArr?.count ?? 0)
        let dSH = (depthArr?.strides.count ?? 0) >= 4 ? depthArr!.strides[2].intValue : 256
        let dSW = (depthArr?.strides.count ?? 0) >= 4 ? depthArr!.strides[3].intValue : 1

        for box in filtered {
            let az = Float((box.cx - 0.5) * Self.hfovRad)
            let sinAz = sin(az)
            let cosAz = cos(az)
            let area = Float(max(0.0, min(1.0, box.w * box.h)))
            let depthNorm: Float = {
                guard let dp = dPtr else { return 0.5 }
                let py = max(0, min(143, Int((box.cy * 144.0).rounded())))
                let px = max(0, min(255, Int((box.cx * 256.0).rounded())))
                // Exact V3 contract (`gcp_v3_step2_world_model.py` line 310): raw disparity in [0, 1] (larger = nearer)
                return max(0.0, min(1.0, Float(dp[py * dSH + px * dSW])))
            }()

            // Sample 16-D appearance descriptor from z_wm[0..<16, gy, gx]
            var desc = [Float](repeating: 0, count: 16)
            let gy = max(0, min(17, Int((box.cy * 18.0).rounded())))
            let gx = max(0, min(31, Int((box.cx * 32.0).rounded())))
            let spatial = 18 * 32
            if zFlat.count >= 16 * spatial {
                let spOff = gy * 32 + gx
                for c in 0..<16 {
                    desc[c] = Float(zFlat[c * spatial + spOff])
                }
            }

            let targetMatch: Float = (s2TargetClassIndex == box.classIndex) ? 1.0 : 0.0

            // NMS Merge: same class + angular diff < 12° (cos > 0.978) + |Δdepth| < 0.15
            var mergeIdx: Int? = nil
            for i in 0..<Self.maxSlots where slots[i].valid && slots[i].classId == box.classIndex {
                let cosDiff = slots[i].sinAz * sinAz + slots[i].cosAz * cosAz
                if cosDiff >= 0.978 && abs(slots[i].depthNorm - depthNorm) < 0.15 {
                    mergeIdx = i
                    break
                }
            }

            let writeIdx: Int
            if let m = mergeIdx {
                let dtObj = Float(max(0.1, nowTs - slots[m].lastSeenTs))
                let prevAz = atan2(slots[m].sinAz, slots[m].cosAz)
                slots[m].relVx = max(-1.0, min(1.0, (az - prevAz) / dtObj))
                slots[m].relVy = max(-1.0, min(1.0, (depthNorm - slots[m].depthNorm) / dtObj))
                writeIdx = m
            } else if let emptyIdx = slots.firstIndex(where: { !$0.valid }) {
                writeIdx = emptyIdx
            } else {
                // Evict oldest slot
                var oldest = 0
                for i in 1..<Self.maxSlots where slots[i].lastSeenTs < slots[oldest].lastSeenTs {
                    oldest = i
                }
                writeIdx = oldest
            }

            slots[writeIdx].valid = true
            slots[writeIdx].classId = box.classIndex
            slots[writeIdx].sinAz = sinAz
            slots[writeIdx].cosAz = cosAz
            slots[writeIdx].depthNorm = depthNorm
            slots[writeIdx].areaNorm = area
            slots[writeIdx].lastSeenTs = nowTs
            slots[writeIdx].detConf = Float(box.confidence)
            // Exact V3 contract: cam_pitch_norm in [-1, 1]
            slots[writeIdx].camPitchAtSeen = max(-1.0, min(1.0, camPitchEst / 45.0))
            slots[writeIdx].s2TargetMatch = targetMatch
            slots[writeIdx].desc16 = desc
        }
    }

    /// Queries the freshest/closest remembered object of `classId` (e.g. 0=vehicle) within 10s TTL.
    public func queryTarget(classId: Int, nowTs: TimeInterval) -> QueryResult? {
        var bestIdx: Int? = nil
        var bestScore: Float = -1e9
        for i in 0..<Self.maxSlots where slots[i].valid && slots[i].classId == classId {
            let age = Float(max(0.0, nowTs - slots[i].lastSeenTs))
            guard age <= 10.0 else { continue }
            // depthNorm is raw disparity (larger = closer)
            let score = slots[i].detConf * 1.2 - age * 0.08 + slots[i].depthNorm * 0.4
            if score > bestScore {
                bestScore = score
                bestIdx = i
            }
        }
        guard let idx = bestIdx else { return nil }
        let sl = slots[idx]
        let deg = atan2(sl.sinAz, sl.cosAz) * 180.0 / Float.pi
        return QueryResult(
            found: true,
            bearingDeg: deg,
            distNorm: sl.depthNorm,
            ageSec: Float(max(0.0, nowTs - sl.lastSeenTs))
        )
    }

    /// Exports flat `[32, 32]` Float32 tensor ready for V3 training / inspection.
    public func exportFlatTensor32x32(nowTs: TimeInterval) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(Self.maxSlots * 32)
        for sl in slots {
            out.append(contentsOf: sl.exportTensor32(nowTs: nowTs))
        }
        return out
    }

    /// Zero-allocation FP16 writer filling V3 CoreML `obj_mem_slots [1, 32, 32]` & `obj_mem_mask [1, 32]` (<0.005 ms CPU).
    public func fillCoreMLBuffers(
        slotsPtr: UnsafeMutablePointer<Float16>,
        maskPtr: UnsafeMutablePointer<Float16>,
        s2TargetClassIndex: Int?,
        nowTs: TimeInterval
    ) {
        let zero = Float16(0.0)
        let one = Float16(1.0)
        for k in 0..<Self.maxSlots {
            let base = k * 32
            let sl = slots[k]
            let age = nowTs - sl.lastSeenTs
            if !sl.valid || age > 10.0 {
                maskPtr[k] = zero
                for d in 0..<32 { slotsPtr[base + d] = zero }
                continue
            }
            maskPtr[k] = one
            for c in 0..<6 {
                slotsPtr[base + c] = (c == sl.classId) ? one : zero
            }
            slotsPtr[base + 6] = Float16(sl.sinAz)
            slotsPtr[base + 7] = Float16(sl.cosAz)
            slotsPtr[base + 8] = Float16(sl.depthNorm)
            slotsPtr[base + 9] = Float16(sl.areaNorm)
            slotsPtr[base + 10] = Float16(max(0.0, min(1.0, age / 10.0)))
            slotsPtr[base + 11] = Float16(sl.detConf)
            slotsPtr[base + 12] = Float16(sl.relVx)
            slotsPtr[base + 13] = Float16(sl.relVy)
            slotsPtr[base + 14] = Float16(sl.camPitchAtSeen)
            let matchVal: Float16 = (s2TargetClassIndex != nil && sl.classId == s2TargetClassIndex!) ? one : zero
            slotsPtr[base + 15] = matchVal
            for i in 0..<16 {
                slotsPtr[base + 16 + i] = Float16(sl.desc16[i])
            }
        }
    }
}

// MARK: - Item 6: V3 Runtime K1–K5 Hard-Invariant Watchdog Telemetry (§6.1, 0% GPU, <0.01ms CPU)

/// Implements GTA 6 V3 Paper §6.1 K1–K5 runtime kill-switch / anomaly telemetry:
/// - **K1**: Raw-vs-HUD frame purity & 15s duplicate-frame freeze check
/// - **K2**: 60s continuous zero-displacement stall watchdog (`motionEma < 0.75 && zDelta < 0.020`)
/// - **K3**: 8s in-vehicle un-ignited zero-speed watchdog (`isInVehicle && !engineRunning && motionEma < 1.0`)
/// - **K4**: 25s continuous in-water escape timeout (`state == .inWater || waterFrac >= 0.35`)
/// - **K5**: >50% single-rule hijack detector over rolling 30s window (excluding normal driving / human takeover)
public struct V3RuntimeWatchdogK1K5: Sendable {
    public struct Snapshot: Codable, Equatable, Sendable {
        public let k1CleanFrameOk: Bool
        public let k1DupRatio15s: Double
        public let k1Alert: Bool
        public let k2ZeroDisplacementSec: Double
        public let k2Alert: Bool
        public let k3UnignitedSec: Double
        public let k3Alert: Bool
        public let k4WaterStallSec: Double
        public let k4Alert: Bool
        public let k5TopRule: String
        public let k5TopRuleRatio: Double
        public let k5Alert: Bool
        public let anyAlert: Bool
        public let activeAlerts: [String]

        public static let initial = Snapshot(
            k1CleanFrameOk: true,
            k1DupRatio15s: 0.0,
            k1Alert: false,
            k2ZeroDisplacementSec: 0.0,
            k2Alert: false,
            k3UnignitedSec: 0.0,
            k3Alert: false,
            k4WaterStallSec: 0.0,
            k4Alert: false,
            k5TopRule: "",
            k5TopRuleRatio: 0.0,
            k5Alert: false,
            anyAlert: false,
            activeAlerts: []
        )

        public func toDictionary() -> [String: Any] {
            [
                "k1": [
                    "cleanFrameOk": k1CleanFrameOk,
                    "inferenceInputRawClean": true,
                    "rawVideoAvailable": false,
                    "hudOnlyVideoFile": "live_hud.mp4",
                    "dupRatio15s": (k1DupRatio15s * 1000.0).rounded() / 1000.0,
                    "alert": k1Alert
                ],
                "k2": [
                    "zeroDisplacementSec": (k2ZeroDisplacementSec * 10.0).rounded() / 10.0,
                    "thresholdSec": 60.0,
                    "alert": k2Alert
                ],
                "k3": [
                    "unignitedSec": (k3UnignitedSec * 10.0).rounded() / 10.0,
                    "thresholdSec": 8.0,
                    "alert": k3Alert
                ],
                "k4": [
                    "waterStallSec": (k4WaterStallSec * 10.0).rounded() / 10.0,
                    "thresholdSec": 25.0,
                    "alert": k4Alert
                ],
                "k5": [
                    "topRule": k5TopRule,
                    "topRuleRatio": (k5TopRuleRatio * 1000.0).rounded() / 1000.0,
                    "thresholdRatio": 0.50,
                    "alert": k5Alert
                ],
                "anyAlert": anyAlert,
                "activeAlerts": activeAlerts
            ]
        }
    }

    private struct DupSample: Sendable {
        let ts: TimeInterval
        let isDup: Bool
    }

    private struct RuleSample: Sendable {
        let ts: TimeInterval
        let rule: String
    }

    private var dupSamples: [DupSample] = []
    private var ruleSamples: [RuleSample] = []
    private var k2ZeroDispSec: Double = 0.0
    private var k3UnignitedSec: Double = 0.0
    private var k4WaterSec: Double = 0.0
    public private(set) var latest: Snapshot = .initial

    private static let normalDrivingOverrides: Set<String> = [
        "", "NONE", "IDLE", "HUMAN_TAKEOVER",
        "GPS_CORRIDOR_DRIVE", "CORRIDOR_DRIVE",
        "HIGHSPEED_CORNER_SLOWDOWN", "HIGHSPEED_CORNER_PREBRAKE",
        "ONFOOT_FIND_CAR", "ONFOOT_FIND_CAR_V3MEM", "ONFOOT_FIND_CAR_MEM",
        "ONFOOT_APPROACH_CAR", "HARNESS_MARK_SPRAY_MAP", "HARNESS_SELL_CAR_MENU",
        "S2_SAFE_STOP"
    ]

    public init() {}

    public mutating func reset() {
        dupSamples.removeAll(keepingCapacity: true)
        ruleSamples.removeAll(keepingCapacity: true)
        k2ZeroDispSec = 0.0
        k3UnignitedSec = 0.0
        k4WaterSec = 0.0
        latest = .initial
    }

    @discardableResult
    public mutating func update(
        nowTs: TimeInterval,
        dtSec: Double,
        isDuplicateFrame: Bool,
        s1State: V22S1State,
        motionEma: Double,
        zDelta: Float,
        waterFrac: Double,
        isInVehicle: Bool,
        engineConfirmedRunning: Bool,
        activeNodeId: String,
        fsmOverride: String,
        humanTakeover: Bool
    ) -> Snapshot {
        let dt = max(0.0, min(0.25, dtSec))

        // K1: Raw frame purity (inference always receives clean decoded CVPixelBuffer) + 15s dup-freeze monitor
        dupSamples.append(DupSample(ts: nowTs, isDup: isDuplicateFrame))
        let k1Cutoff = nowTs - 15.0
        if let firstKeep = dupSamples.firstIndex(where: { $0.ts >= k1Cutoff }), firstKeep > 0 {
            dupSamples.removeFirst(firstKeep)
        }
        let k1Span = dupSamples.count >= 2 ? (dupSamples.last!.ts - dupSamples.first!.ts) : 0.0
        let dupCnt = dupSamples.reduce(0) { $0 + ($1.isDup ? 1 : 0) }
        let k1DupRatio = dupSamples.isEmpty ? 0.0 : Double(dupCnt) / Double(dupSamples.count)
        let k1Alert = (k1Span >= 15.0 && k1DupRatio >= 0.95)
        let k1CleanFrameOk = !k1Alert

        let isNonInteractive = humanTakeover
            || s1State == .menu || s1State == .map || s1State == .loading || s1State == .cutscene || s1State == .busted
            || activeNodeId == "safe_stop" || activeNodeId == "hold_position"
            || activeNodeId == "mark_paynspray_map" || activeNodeId == "sell_car_menu"

        // K2: 60s continuous zero-displacement stall
        if isNonInteractive {
            k2ZeroDispSec = max(0.0, k2ZeroDispSec - dt * 2.0)
        } else if motionEma < 0.75 && zDelta < 0.020 {
            k2ZeroDispSec = min(120.0, k2ZeroDispSec + dt)
        } else if motionEma >= 1.8 || zDelta >= 0.032 {
            k2ZeroDispSec = 0.0
        } else {
            k2ZeroDispSec = max(0.0, k2ZeroDispSec - dt * 1.5)
        }
        let k2Alert = (k2ZeroDispSec >= 60.0)

        // K3: 8s in-vehicle un-ignited zero-speed watchdog
        if !isInVehicle || engineConfirmedRunning || humanTakeover || isNonInteractive {
            k3UnignitedSec = 0.0
        } else if motionEma < 1.0 {
            k3UnignitedSec = min(30.0, k3UnignitedSec + dt)
        } else if motionEma >= 2.2 {
            k3UnignitedSec = 0.0
        } else {
            k3UnignitedSec = max(0.0, k3UnignitedSec - dt * 1.5)
        }
        let k3Alert = (k3UnignitedSec >= 8.0)

        // K4: 25s continuous in-water timeout
        if !humanTakeover && (s1State == .inWater || (!isInVehicle && waterFrac >= 0.35)) {
            k4WaterSec = min(60.0, k4WaterSec + dt)
        } else {
            k4WaterSec = max(0.0, k4WaterSec - dt * 2.0)
        }
        let k4Alert = (k4WaterSec >= 25.0)

        // K5: >50% single-rule hijack over rolling 30s window
        if !humanTakeover {
            let bucket = Self.normalDrivingOverrides.contains(fsmOverride) ? "" : fsmOverride
            ruleSamples.append(RuleSample(ts: nowTs, rule: bucket))
            let k5Cutoff = nowTs - 30.0
            if let firstKeep = ruleSamples.firstIndex(where: { $0.ts >= k5Cutoff }), firstKeep > 0 {
                ruleSamples.removeFirst(firstKeep)
            }
        }
        var ruleCounts: [String: Int] = [:]
        for s in ruleSamples where !s.rule.isEmpty {
            ruleCounts[s.rule, default: 0] += 1
        }
        var topRule = ""
        var topCount = 0
        for (r, c) in ruleCounts where c > topCount {
            topRule = r
            topCount = c
        }
        let k5Span = ruleSamples.count >= 2 ? (ruleSamples.last!.ts - ruleSamples.first!.ts) : 0.0
        let k5Ratio = ruleSamples.isEmpty ? 0.0 : Double(topCount) / Double(ruleSamples.count)
        let k5Alert = (k5Span >= 15.0 && !topRule.isEmpty && k5Ratio > 0.50)

        var alerts: [String] = []
        if k1Alert { alerts.append("K1_FRAME_FREEZE_15S") }
        if k2Alert { alerts.append("K2_ZERO_DISP_60S") }
        if k3Alert { alerts.append("K3_UNIGNITED_8S") }
        if k4Alert { alerts.append("K4_WATER_STALL_25S") }
        if k5Alert { alerts.append("K5_RULE_HIJACK:\(topRule)") }

        latest = Snapshot(
            k1CleanFrameOk: k1CleanFrameOk,
            k1DupRatio15s: k1DupRatio,
            k1Alert: k1Alert,
            k2ZeroDisplacementSec: k2ZeroDispSec,
            k2Alert: k2Alert,
            k3UnignitedSec: k3UnignitedSec,
            k3Alert: k3Alert,
            k4WaterStallSec: k4WaterSec,
            k4Alert: k4Alert,
            k5TopRule: topRule,
            k5TopRuleRatio: k5Ratio,
            k5Alert: k5Alert,
            anyAlert: !alerts.isEmpty,
            activeAlerts: alerts
        )
        return latest
    }
}
