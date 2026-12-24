import CLibChiaki
import Foundation

// MARK: - V2.2 -> V3 Modular Rule Interceptor Architecture (0% GPU, <0.02ms CPU)

/// Execution layer in the rule interceptor pipeline.
/// - `perceptionFix`: Patches S1 state misclassifications (retire as Vision V3 improves).
/// - `policyAssist`: Nudges/assists S0 policy when stalled or spinning (retire as S0 V3 improves).
/// - `safetyShield`: Final hardware-level action clamps & button blocks (kept as safety guardrails).
public enum V22RuleStage: Int, Codable, CaseIterable, Sendable {
    case perceptionFix = 1
    case policyAssist = 2
    case safetyShield = 3

    public var labelZh: String {
        switch self {
        case .perceptionFix: return "1.感知修補"
        case .policyAssist: return "2.策略輔助"
        case .safetyShield: return "3.硬體護欄"
        }
    }
}

/// Hot-switchable execution mode for each rule (no recompile required).
public enum V22RuleMode: String, Codable, CaseIterable, Sendable {
    case active = "active"   // Modifies perception / DualSense output + logs intervention
    case shadow = "shadow"   // Runs on a copy ONLY (graduation test: logs what it WOULD do, zero controller impact)
    case off = "off"         // Completely disabled (0 CPU)

    public var shortLabel: String {
        switch self {
        case .active: return "ACTIVE"
        case .shadow: return "SHADOW"
        case .off: return "OFF"
        }
    }
}

/// Mutable action envelope flowing through Stage 2 (Policy Assist) and Stage 3 (Safety Shield).
public struct V22ActionEnvelope: Sendable {
    public var lx: Double
    public var ly: Double
    public var rx: Double
    public var ry: Double
    public var r2: Double
    public var l2: Double
    public var buttonsMask: UInt32
    public var fsmOverride: String
    public var bypassStickLPF: Bool
    /// When true, the over-damped LPF immediately zeroes `smoothedRx` & `smoothedRy` (zero drift for rear-cam lock!).
    public var zeroRightStickLPF: Bool
    /// Optional escalation flag allowing a rule (e.g. stuck photo-mode/sub-menu) to wake local GPU MLX VLM.
    public var needsVLMMenuAssist: Bool
    /// Set by `assist.flipped_car_recovery` when an unrecoverable flipped car must be abandoned via Triangle.
    public var authorizeEmergencyBail: Bool

    public init(
        lx: Double, ly: Double, rx: Double, ry: Double,
        r2: Double, l2: Double,
        buttonsMask: UInt32,
        fsmOverride: String,
        bypassStickLPF: Bool = false,
        zeroRightStickLPF: Bool = false,
        needsVLMMenuAssist: Bool = false,
        authorizeEmergencyBail: Bool = false
    ) {
        self.lx = lx
        self.ly = ly
        self.rx = rx
        self.ry = ry
        self.r2 = r2
        self.l2 = l2
        self.buttonsMask = buttonsMask
        self.fsmOverride = fsmOverride
        self.bypassStickLPF = bypassStickLPF
        self.zeroRightStickLPF = zeroRightStickLPF
        self.needsVLMMenuAssist = needsVLMMenuAssist
        self.authorizeEmergencyBail = authorizeEmergencyBail
    }
}

/// Read-only perception snapshot passed to Stage 1 (`perceptionFix`) rules.
public struct V22PerceptionRuleInput: Sendable {
    public let probs: [Double]
    public let roadFrac: Double
    public let vehFrac: Double
    public let lowerCenterVehFrac: Double
    public let nearestVehArea: Double
    public let depthClearanceCenter: Double
    public let wasInVehicle: Bool
    public let isDrivingGoalHint: Bool
    public let egoVehCenteredBottom: Bool
    public let gpsDetected: Bool
    public let minimapVisible: Bool
    public let motionEma: Double
    public let nowTs: TimeInterval

    public init(
        probs: [Double],
        roadFrac: Double,
        vehFrac: Double,
        lowerCenterVehFrac: Double,
        nearestVehArea: Double,
        depthClearanceCenter: Double,
        wasInVehicle: Bool,
        isDrivingGoalHint: Bool,
        egoVehCenteredBottom: Bool,
        gpsDetected: Bool,
        minimapVisible: Bool,
        motionEma: Double,
        nowTs: TimeInterval
    ) {
        self.probs = probs
        self.roadFrac = roadFrac
        self.vehFrac = vehFrac
        self.lowerCenterVehFrac = lowerCenterVehFrac
        self.nearestVehArea = nearestVehArea
        self.depthClearanceCenter = depthClearanceCenter
        self.wasInVehicle = wasInVehicle
        self.isDrivingGoalHint = isDrivingGoalHint
        self.egoVehCenteredBottom = egoVehCenteredBottom
        self.gpsDetected = gpsDetected
        self.minimapVisible = minimapVisible
        self.motionEma = motionEma
        self.nowTs = nowTs
    }
}

/// 7-sector horizontal driving corridor computed from VisionV2_2 `sem_logits` (Road/Vehicle/Wall/Person) + `depth` (<0.03ms CPU).
public struct V22DrivingCorridor: Sendable, Equatable {
    /// Target steering aim in [-0.85, +0.85] pointing toward open road + deepest horizon corridor.
    public let aimX: Double
    /// Overall best-corridor openness score in [0, 1].
    public let bestScore: Double
    /// Center front 85th-percentile near-disparity (0=far, 1=touching bumper).
    public let frontImpactDisp: Double
    /// True when front bumper zone is immediately blocked by wall/car/tree (`frontImpactDisp > 0.78`).
    public let frontBlocked: Bool
    /// Which side has higher corridor score (-1.0 = left better, +1.0 = right better).
    public let openSideSign: Double
    public let valid: Bool

    public static let empty = V22DrivingCorridor(
        aimX: 0.0, bestScore: 0.5, frontImpactDisp: 0.3, frontBlocked: false, openSideSign: 1.0, valid: false
    )
}

/// Context passed into Stage 2 & Stage 3 rules.
public struct V22RuleContext: Sendable {
    public let nowTs: TimeInterval
    public let dtStep: Double
    public let s1: V22S1Perception
    public let s2: V22S2PlanSnapshot
    public let s0: V22S0PolicyOutput
    public let v3: V22V3TelemetrySnapshot
    public let corridor: V22DrivingCorridor
    public let ruleHints: V22RuleHints
    public let navHint: Double
    public let openSideSteer: Double
    public let isInVehicle: Bool
    public let isActiveMotionGoal: Bool
    public let isBlockingInteractive: Bool
    public let isLockpickHotwire: Bool
    public let isLockpickLeft: Bool
    public let isKeyCloner: Bool
    public let allowExitVehicleByIntent: Bool
    public let triTransitionBlocked: Bool
    public let recentlyInVehicle: Bool
    public let lowConfCaution: Bool
    public let safetyBrakeActive: Bool
    public let prevExecLy: Double
    public let isMuted: @Sendable (String) -> Bool
    /// Set by `perception.causal_in_vehicle_probe` when R2 test produces real vehicle motion.
    public var causalLatchTriggered: Bool = false

    public init(
        nowTs: TimeInterval,
        dtStep: Double,
        s1: V22S1Perception,
        s2: V22S2PlanSnapshot,
        s0: V22S0PolicyOutput,
        v3: V22V3TelemetrySnapshot,
        corridor: V22DrivingCorridor = .empty,
        ruleHints: V22RuleHints,
        navHint: Double,
        openSideSteer: Double,
        isInVehicle: Bool,
        isActiveMotionGoal: Bool,
        isBlockingInteractive: Bool,
        isLockpickHotwire: Bool,
        isLockpickLeft: Bool,
        isKeyCloner: Bool = false,
        allowExitVehicleByIntent: Bool,
        triTransitionBlocked: Bool,
        recentlyInVehicle: Bool,
        lowConfCaution: Bool,
        safetyBrakeActive: Bool,
        prevExecLy: Double,
        isMuted: @escaping @Sendable (String) -> Bool
    ) {
        self.nowTs = nowTs
        self.dtStep = dtStep
        self.s1 = s1
        self.s2 = s2
        self.s0 = s0
        self.v3 = v3
        self.corridor = corridor
        self.ruleHints = ruleHints
        self.navHint = navHint
        self.openSideSteer = openSideSteer
        self.isInVehicle = isInVehicle
        self.isActiveMotionGoal = isActiveMotionGoal
        self.isBlockingInteractive = isBlockingInteractive
        self.isLockpickHotwire = isLockpickHotwire
        self.isLockpickLeft = isLockpickLeft
        self.isKeyCloner = isKeyCloner
        self.allowExitVehicleByIntent = allowExitVehicleByIntent
        self.triTransitionBlocked = triTransitionBlocked
        self.recentlyInVehicle = recentlyInVehicle
        self.lowConfCaution = lowConfCaution
        self.safetyBrakeActive = safetyBrakeActive
        self.prevExecLy = prevExecLy
        self.isMuted = isMuted
    }
}

public struct V22RuleFireResult: Sendable {
    public let reason: String
    public init(_ reason: String) {
        self.reason = reason
    }
}

public protocol V22PolicyRule: Sendable {
    var id: String { get }
    var titleZh: String { get }
    var stage: V22RuleStage { get }
    var priority: Int { get }
    var retireTarget: String { get }

    mutating func reset()
    /// Stage 1 hook: returns `true` if this perception rule overrides state to `.inVehicle`.
    mutating func evaluateInVehicleOverride(input: V22PerceptionRuleInput) -> V22RuleFireResult?
    /// Stage 2 & Stage 3 hook: inspects/mutates `action` envelope.
    mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult?
}

public extension V22PolicyRule {
    mutating func evaluateInVehicleOverride(input: V22PerceptionRuleInput) -> V22RuleFireResult? { nil }
    mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? { nil }
}

/// Snapshot of a single rule's live state & graduation metrics for Dashboard + LAN API.
public struct V22RuleStatusEntry: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let titleZh: String
    public let stage: V22RuleStage
    public let priority: Int
    public let mode: V22RuleMode
    public let retireTarget: String
    public let activeFireCount: Int
    public let shadowFireCount: Int
    public let interventionRatePct: Double
    public let firedThisFrame: Bool
    public let lastReason: String
}

/// Per-frame audit result written to `V22PipelineOutput` & `rollout.jsonl` for DAgger / rule distillation.
public struct V22RuleAuditSnapshot: Codable, Equatable, Sendable {
    public let firedRules: [String]
    public let shadowRules: [String]
    public let actionSource: String

    public static let mlOnly = V22RuleAuditSnapshot(firedRules: [], shadowRules: [], actionSource: "ml")
}

// MARK: - Stage 1 Rules (Perception Fixes — Retire Once Vision V3 Learns These Vehicles)

/// 1. Open-top / UTV / Buggy / Motorcycle centered-bottom ego vehicle guard.
public struct V22OpenTopVehicleGeoRule: V22PolicyRule {
    public let id = "perception.open_top_vehicle_geo"
    public let titleZh = "敞篷/沙灘車下中幾何守衛"
    public let stage: V22RuleStage = .perceptionFix
    public let priority = 10
    public let retireTarget = "VisionV3 (open-top vehicles)"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateInVehicleOverride(input: V22PerceptionRuleInput) -> V22RuleFireResult? {
        guard input.minimapVisible, input.probs.count >= 5 else { return nil }
        guard input.probs[0] < 0.50 && input.probs[1] < 0.50 && input.probs[2] < 0.50 else { return nil }
        if input.egoVehCenteredBottom
            && input.lowerCenterVehFrac >= 0.22
            && input.probs[3] >= 0.20
            && input.probs[4] < 0.56 {
            return V22RuleFireResult("egoVehBottom+lcVeh=\(Int(input.lowerCenterVehFrac * 100))%")
        }
        return nil
    }
}

/// 2. Night / 80° top-down dark car roof guard.
public struct V22NightTopDownCarRule: V22PolicyRule {
    public let id = "perception.night_topdown_car"
    public let titleZh = "夜景/俯瞰車頂車內守衛"
    public let stage: V22RuleStage = .perceptionFix
    public let priority = 20
    public let retireTarget = "VisionV3 (night/topdown)"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateInVehicleOverride(input: V22PerceptionRuleInput) -> V22RuleFireResult? {
        guard input.minimapVisible, input.probs.count >= 5 else { return nil }
        guard input.probs[0] < 0.50 && input.probs[1] < 0.50 && input.probs[2] < 0.50 else { return nil }
        let nightTopDown = input.lowerCenterVehFrac >= 0.07
            && input.roadFrac >= 0.40
            && input.probs[3] >= 0.14
            && input.probs[4] < 0.42
        let drivingHint = input.isDrivingGoalHint
            && input.probs[4] < 0.48
            && (input.lowerCenterVehFrac >= 0.05 || input.roadFrac >= 0.35 || input.gpsDetected)
        if nightTopDown || drivingHint {
            return V22RuleFireResult(nightTopDown ? "nightTopDownCar" : "drivingGoalInCar")
        }
        return nil
    }
}

/// 3. Closed-loop causal R2/L2 probe, in-vehicle latch, AND trunk/passenger/dead-seat bail-out:
///   - If LY is pushed >= 2.0s with zero progress while a vehicle fills lower-center -> probe R2 (1.3s)
///   - If R2 moves car -> physically prove & latch `.inVehicle`!
///   - If R2 doesn't move car (e.g. nose wedged against stairs) -> probe L2 reverse (1.0s); if L2 moves -> latch `.inVehicle`!
///   - If LY, R2, AND L2 all fail to move (`zDelta < 0.015`) -> player is trapped in trunk / passenger seat / dead car ->
///     authorize Triangle (`BAIL_TRUNK_OR_DEAD_SEAT`, 0.55s) + walk away 1.6s!
public struct V22CausalInVehicleProbeRule: V22PolicyRule {
    public let id = "perception.causal_in_vehicle_probe"
    public let titleZh = "因果探針鎖定車內/倒車/後車廂棄車"
    public let stage: V22RuleStage = .perceptionFix
    public let priority = 30
    public let retireTarget = "VisionV3 (all-vehicle & seat S1)"

    private enum ProbePhase {
        case idle
        case probeR2
        case probeL2
        case bailTriangle
        case walkAway
    }

    private var lyStallSec: Double = 0.0
    private var phase: ProbePhase = .idle
    private var phaseUntilTs: TimeInterval = 0.0
    private var probeCooldownUntilTs: TimeInterval = 0.0
    private var latchUntilTs: TimeInterval = 0.0

    public init() {}

    public mutating func reset() {
        lyStallSec = 0.0
        phase = .idle
        phaseUntilTs = 0.0
        probeCooldownUntilTs = 0.0
        latchUntilTs = 0.0
    }

    public mutating func evaluateInVehicleOverride(input: V22PerceptionRuleInput) -> V22RuleFireResult? {
        guard input.minimapVisible, input.probs.count >= 5 else { return nil }
        guard input.probs[0] < 0.50 && input.probs[1] < 0.50 && input.probs[2] < 0.50 else { return nil }
        guard input.nowTs < latchUntilTs else { return nil }
        if input.probs[4] >= 0.78 && input.lowerCenterVehFrac < 0.04 {
            latchUntilTs = 0.0
            return nil
        }
        if input.motionEma >= 1.4 || input.lowerCenterVehFrac >= 0.14 || input.egoVehCenteredBottom {
            latchUntilTs = max(latchUntilTs, input.nowTs + 12.0)
        }
        return V22RuleFireResult("causalR2Latched")
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        if action.authorizeEmergencyBail {
            latchUntilTs = 0.0
            phase = .idle
            lyStallSec = 0.0
            return nil
        }
        if context.isBlockingInteractive { return nil }
        if context.isInVehicle && phase == .idle {
            lyStallSec = 0.0
            return nil
        }

        // Active multi-stage causal probe state machine
        switch phase {
        case .probeR2:
            if context.s1.motionEma >= 1.6 && context.v3.zDelta >= 0.015 {
                latchUntilTs = context.nowTs + 30.0
                phase = .idle
                lyStallSec = 0.0
                context.causalLatchTriggered = true
                return V22RuleFireResult("probeR2Moved->latchInVehicle")
            }
            if context.nowTs >= phaseUntilTs {
                // R2 failed to move (wedged nose or trunk/passenger seat) -> try L2 reverse 1.0s!
                phase = .probeL2
                phaseUntilTs = context.nowTs + 1.0
            }

        case .probeL2:
            if context.s1.motionEma >= 1.6 && context.v3.zDelta >= 0.015 {
                latchUntilTs = context.nowTs + 30.0
                phase = .idle
                lyStallSec = 0.0
                context.causalLatchTriggered = true
                return V22RuleFireResult("probeL2Reversed->latchInVehicle")
            }
            if context.nowTs >= phaseUntilTs {
                // LY, R2, and L2 ALL failed -> trapped in trunk / passenger seat / dead car -> bail with Triangle!
                latchUntilTs = 0.0
                phase = .bailTriangle
                phaseUntilTs = context.nowTs + 0.55
            }

        case .bailTriangle:
            if context.nowTs >= phaseUntilTs {
                phase = .walkAway
                phaseUntilTs = context.nowTs + 1.6
            }

        case .walkAway:
            if context.nowTs >= phaseUntilTs {
                phase = .idle
                probeCooldownUntilTs = context.nowTs + 6.0
                return nil
            }

        case .idle:
            let hasVehicleUnder = (context.s1.lowerCenterVehFrac >= 0.10 || context.s1.vehFrac >= 0.05 || context.s1.nearestVehicle != nil)
            let lyPushedButFrozen = (context.s1.state == .onFoot)
                && (abs(context.prevExecLy) > 0.40 || context.s1.lowerCenterVehFrac >= 0.30)
                && (context.s1.motionEma < 0.70 && context.v3.zDelta < 0.022)
                && hasVehicleUnder
            if lyPushedButFrozen && context.nowTs >= probeCooldownUntilTs {
                lyStallSec += context.dtStep
                if lyStallSec >= 2.0 {
                    lyStallSec = 0.0
                    phase = .probeR2
                    phaseUntilTs = context.nowTs + 1.3
                    probeCooldownUntilTs = context.nowTs + 10.0
                }
            } else {
                lyStallSec = max(0.0, lyStallSec - context.dtStep * 2.0)
            }
            if phase == .idle { return nil }
        }

        switch phase {
        case .probeR2:
            action.lx = context.ruleHints.gpsDetected ? max(-0.75, min(0.75, context.navHint)) : 0.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.78
            action.l2 = 0.0
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "IN_VEHICLE_CAUSAL_PROBE"
            return V22RuleFireResult("probingR2")

        case .probeL2:
            action.lx = context.openSideSteer * 0.75
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.85
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "CAUSAL_PROBE_REVERSE"
            return V22RuleFireResult("probingL2Reverse")

        case .bailTriangle:
            action.lx = 0.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask = UInt32(CB_BTN_TRIANGLE)
            action.bypassStickLPF = true
            action.zeroRightStickLPF = true
            action.authorizeEmergencyBail = true
            action.fsmOverride = "BAIL_TRUNK_OR_DEAD_SEAT"
            return V22RuleFireResult("trunkOrDeadSeat->bailTriangle")

        case .walkAway:
            action.lx = context.openSideSteer * 0.65
            action.ly = -0.88
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "BAIL_WALK_AWAY"
            return V22RuleFireResult("walkAwayFromDeadCar")

        case .idle:
            return nil
        }
    }
}

// MARK: - Stage 2 Rules (Policy Assists — Retire Once S0 V3 Policy Matures)

/// 4. Anti-spurious-reverse filter: drops noisy neural L2 (<0.65) or low-speed L2 during normal driving.
public struct V22AntiSpuriousReverseRule: V22PolicyRule {
    public let id = "assist.anti_spurious_reverse"
    public let titleZh = "低速防誤觸 L2 倒車濾波"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 10
    public let retireTarget = "S0 V3 (calibrated L2 head)"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard context.isInVehicle, !context.isBlockingInteractive, !context.safetyBrakeActive else { return nil }
        guard action.fsmOverride != "STUCK_REVERSE"
            && action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE"
            && action.fsmOverride != "NO_MINIMAP_MENU_VLM"
            && action.fsmOverride != "DRIVE_LAUNCH_NUDGE"
            && action.fsmOverride != "BAD_INPUT_STALL"
            && action.fsmOverride != "S2_SAFE_STOP"
            && action.fsmOverride != "HARNESS_MARK_SPRAY_MAP"
            && action.fsmOverride != "HARNESS_BAIL_UNSELLABLE"
            && !action.fsmOverride.hasPrefix("RULE_LOOP_BREAKER") else {
            return nil
        }
        // Option A: On wide-open Upper-Hood straight highways (`uC >= 0.55`, Concept A risk < 0.30, not cornering),
        // also drop poisoned V3 phantom `L2 = 93%` self-brakes (`0802`/`2224`) at $0 GCP!
        let openUpperHoodHighway = context.s1.upperHoodClearanceCenter >= 0.55
            && context.s0.riskProbCal < 0.30
            && abs(context.navHint) < 0.35
            && !context.corridor.frontBlocked
        if action.l2 > 0.02 && (openUpperHoodHighway || (context.s1.depthClearanceCenter >= 0.20 && (action.l2 < 0.65 || context.s1.motionEma < 3.5))) {
            let dropped = action.l2
            action.l2 = 0.0
            return V22RuleFireResult(String(format: openUpperHoodHighway ? "dropPhantomHighwayL2=%.2f" : "dropSpuriousL2=%.2f", dropped))
        }
        return nil
    }
}

/// 5. Universal cruise & launch R2 throttle floor for any active driving step.
public struct V22CruiseThrottleFloorRule: V22PolicyRule {
    public let id = "assist.cruise_throttle_floor"
    public let titleZh = "車內起步與巡航 R2 油門保底"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 20
    public let retireTarget = "S0 V3 (strong R2 launch)"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard context.isInVehicle, !context.isBlockingInteractive, !context.safetyBrakeActive else { return nil }
        let nid = context.s2.activeNode.id
        guard nid != "safe_stop" && nid != "hold_position" && nid != "sell_car_menu" else { return nil }
        guard action.fsmOverride != "STUCK_REVERSE"
            && action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE"
            && action.fsmOverride != "NO_MINIMAP_MENU_VLM"
            && action.fsmOverride != "FLIP_ROLL_LEFT"
            && action.fsmOverride != "FLIP_ROLL_RIGHT"
            && action.fsmOverride != "BAIL_FLIPPED_CAR"
            && action.fsmOverride != "HARNESS_MARK_SPRAY_MAP"
            && action.fsmOverride != "HARNESS_BAIL_UNSELLABLE"
            && action.fsmOverride != "HIGHSPEED_CORNER_PREBRAKE"
            && action.fsmOverride != "HIGHSPEED_CORNER_SLOWDOWN"
            && action.fsmOverride != "CORRIDOR_AVOID_BRAKE"
            && action.fsmOverride != "CORRIDOR_CRASH_REVERSE"
            && action.fsmOverride != "CORRIDOR_CRASH_PULLOUT"
            && action.fsmOverride != "CORRIDOR_PULLOUT"
            && action.fsmOverride != "QTE_KEY_CLONER"
            && !action.fsmOverride.hasPrefix("RULE_LOOP_BREAKER") else {
            return nil
        }
        guard action.l2 < 0.25 else { return nil }
        // Never override high-dynamic corner deceleration (`motionEma >= 4.5 && |navSteer| > 0.35`)
        if context.s1.motionEma >= 4.5 && abs(context.navHint) > 0.35 {
            return nil
        }

        let targetFloor: Double
        if context.s1.depthClearanceCenter >= 0.35 {
            targetFloor = context.lowConfCaution ? 0.52 : (abs(action.lx) > 0.55 ? 0.58 : 0.74)
        } else if context.s1.depthClearanceCenter >= 0.18 {
            targetFloor = context.lowConfCaution ? 0.40 : 0.52
        } else if context.s1.motionEma < 1.8 {
            targetFloor = 0.42
        } else {
            return nil
        }
        if action.r2 < targetFloor {
            action.l2 = 0.0
            action.r2 = targetFloor
            return V22RuleFireResult(String(format: "floorR2=%.2f", targetFloor))
        }
        return nil
    }
}

/// 5A. Flipped / Wedged Vehicle Recovery (`assist.flipped_car_recovery`):
/// Detects spinning wheels in place (`isInVehicle` + low latent progress `zDelta < 0.017` even when wheel-spin/leaves
/// inflate pixel `motionEma`!). Sequence:
///   1) Full Left roll torque (`LX = -1.0` for 2.5s) to unflip car in GTA physics
///   2) Full Right roll torque (`LX = +1.0` for 2.5s) if still stuck
///   3) Test drive 2.0s; if STILL stuck/flipped, authorize emergency Triangle bail (`BAIL_FLIPPED_CAR`) to find a new car!
public struct V22FlippedCarRecoveryRule: V22PolicyRule {
    public let id = "assist.flipped_car_recovery"
    public let titleZh = "翻車/原地空轉翻正與棄車脫困"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 12
    public let retireTarget = "S0 V3 (vehicle recovery)"

    private enum Phase {
        case idle
        case rollLeft
        case rollRight
        case verifyDrive
        case bailOut
    }

    private var spinInPlaceSec: Double = 0.0
    private var phase: Phase = .idle
    private var phaseUntilTs: TimeInterval = 0.0
    private var cooldownUntilTs: TimeInterval = 0.0

    public init() {}

    public mutating func reset() {
        spinInPlaceSec = 0.0
        phase = .idle
        phaseUntilTs = 0.0
        cooldownUntilTs = 0.0
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard context.isInVehicle, !context.isBlockingInteractive, context.isActiveMotionGoal else {
            spinInPlaceSec = 0.0
            phase = .idle
            return nil
        }
        guard action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE"
            && action.fsmOverride != "NO_MINIMAP_MENU_VLM"
            && action.fsmOverride != "HARNESS_MARK_SPRAY_MAP" else {
            return nil
        }

        // True forward semantic progress clears recovery immediately!
        if context.v3.zDelta >= 0.032 && context.s1.motionEma >= 3.0 {
            spinInPlaceSec = 0.0
            if phase != .idle {
                phase = .idle
                cooldownUntilTs = context.nowTs + 4.0
            }
            return nil
        }

        switch phase {
        case .idle:
            guard context.nowTs >= cooldownUntilTs else { return nil }
            let commandingDrive = (action.r2 > 0.25 || action.l2 > 0.25 || context.s0.rawR2 > 0.25)
            // Catch flipped-car spinning wheels (`zDelta < 0.017`) OR wedged standstill (`motion < 0.9`)
            let stuckInPlace = (commandingDrive && context.v3.zDelta < 0.017) || (context.s1.motionEma < 0.85 && context.v3.zDelta < 0.022)
            if stuckInPlace {
                spinInPlaceSec += context.dtStep
                if spinInPlaceSec >= 4.5 {
                    spinInPlaceSec = 0.0
                    phase = .rollLeft
                    phaseUntilTs = context.nowTs + 2.5
                }
            } else {
                spinInPlaceSec = max(0.0, spinInPlaceSec - context.dtStep * 1.5)
            }
            if phase == .idle { return nil }

        case .rollLeft:
            if context.nowTs >= phaseUntilTs {
                phase = .rollRight
                phaseUntilTs = context.nowTs + 2.5
            }

        case .rollRight:
            if context.nowTs >= phaseUntilTs {
                phase = .verifyDrive
                phaseUntilTs = context.nowTs + 2.2
            }

        case .verifyDrive:
            if context.nowTs >= phaseUntilTs {
                // Still stuck after left+right unflip rolls & 2.2s forward test -> vehicle is unrecoverable, bail out!
                phase = .bailOut
                phaseUntilTs = context.nowTs + 0.65
            }

        case .bailOut:
            if context.nowTs >= phaseUntilTs {
                phase = .idle
                cooldownUntilTs = context.nowTs + 6.0
                return nil
            }
        }

        // Execute current recovery phase
        switch phase {
        case .rollLeft:
            action.lx = -1.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.25
            action.l2 = 0.0
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "FLIP_ROLL_LEFT"
            return V22RuleFireResult("unflipRollLeft LX=-1.0")

        case .rollRight:
            action.lx = 1.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.25
            action.l2 = 0.0
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "FLIP_ROLL_RIGHT"
            return V22RuleFireResult("unflipRollRight LX=+1.0")

        case .verifyDrive:
            action.lx = context.corridor.valid ? context.corridor.aimX : 0.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.80
            action.l2 = 0.0
            action.buttonsMask = 0
            action.zeroRightStickLPF = true
            action.fsmOverride = "FLIP_VERIFY_DRIVE"
            return V22RuleFireResult("unflipVerifyGas")

        case .bailOut:
            action.lx = 0.0
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask = UInt32(CB_BTN_TRIANGLE)
            action.bypassStickLPF = true
            action.zeroRightStickLPF = true
            action.authorizeEmergencyBail = true
            action.fsmOverride = "BAIL_FLIPPED_CAR"
            return V22RuleFireResult("unrecoverableFlip->bailTriangle")

        case .idle:
            return nil
        }
    }
}

/// 5B. Semantic Road + Deep-Horizon Corridor Driver & Crash-Reverse Unwedge Rule:
/// Uses VisionV2_2 8-class SemSeg (`Road` vs `Vehicle/Wall/Vegetation/Person`) + `Depth` 7-sector horizon scan
/// to steer smoothly toward the deepest open road corridor (fused with GPS), and automatically counter-steers
/// in reverse (`L2=0.85` for 1.5s) then pulls forward toward open road whenever the car crashes or stalls against obstacles!
public struct V22SemDepthCorridorDriverRule: V22PolicyRule {
    public let id = "assist.sem_depth_corridor_driver"
    public let titleZh = "V3 高動態彎道預減速＋語意通道駕駛＆撞車倒退"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 15
    public let retireTarget = "S0 V3.1 (high-dynamic end-to-end driving)"

    private var blockedStallSec: Double = 0.0
    private var reverseUntilTs: TimeInterval = 0.0
    private var pulloutUntilTs: TimeInterval = 0.0
    private var reverseCooldownUntilTs: TimeInterval = 0.0
    private var reverseSteerDir: Double = 1.0
    private var pulloutSteerDir: Double = 1.0
    /// Sustained front-blocked avoid-brake accumulator & committed counter-steer reverse + pullout windows (#204).
    private var avoidBrakeAccumSec: Double = 0.0
    private var reverseUnstickUntilTs: TimeInterval = 0.0
    private var pulloutAlignUntilTs: TimeInterval = 0.0
    private var avoidReverseSteerDir: Double = -1.0
    private var avoidPulloutSteerDir: Double = 1.0
    /// Previous steering output for speed-adaptive slew-rate limiting (anti-fishtailing / 防畫龍).
    private var prevOutputSteer: Double = 0.0

    public init() {}

    public mutating func reset() {
        blockedStallSec = 0.0
        reverseUntilTs = 0.0
        pulloutUntilTs = 0.0
        reverseCooldownUntilTs = 0.0
        reverseSteerDir = 1.0
        pulloutSteerDir = 1.0
        avoidBrakeAccumSec = 0.0
        reverseUnstickUntilTs = 0.0
        pulloutAlignUntilTs = 0.0
        avoidReverseSteerDir = -1.0
        avoidPulloutSteerDir = 1.0
        prevOutputSteer = 0.0
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard context.isInVehicle, !context.isBlockingInteractive else {
            blockedStallSec = 0.0
            avoidBrakeAccumSec = 0.0
            return nil
        }
        let nid = context.s2.activeNode.id
        guard nid != "safe_stop" && nid != "hold_position" && nid != "sell_car_menu" else { return nil }
        guard action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE"
            && action.fsmOverride != "NO_MINIMAP_MENU_VLM"
            && action.fsmOverride != "FLIP_ROLL_LEFT"
            && action.fsmOverride != "FLIP_ROLL_RIGHT"
            && action.fsmOverride != "FLIP_VERIFY_DRIVE"
            && action.fsmOverride != "BAIL_FLIPPED_CAR"
            && action.fsmOverride != "HARNESS_MARK_SPRAY_MAP"
            && action.fsmOverride != "HARNESS_BAIL_UNSELLABLE"
            && !action.fsmOverride.hasPrefix("RULE_LOOP_BREAKER") else {
            return nil
        }

        let cor = context.corridor
        let openSide = cor.valid ? cor.openSideSign : (context.openSideSteer >= 0 ? 1.0 : -1.0)

        // Phase A: Active Crash-Reverse Unwedge (1.5s reverse counter-steering so nose swings toward open road!)
        if context.nowTs < reverseUntilTs {
            action.lx = reverseSteerDir * 0.80
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.86
            action.zeroRightStickLPF = true
            action.fsmOverride = "CORRIDOR_CRASH_REVERSE"
            return V22RuleFireResult(String(format: "crashReverse LX=%+.2f", action.lx))
        }

        // Phase B: Post-Reverse Forward Pullout (0.9s smooth launch toward open corridor!)
        if context.nowTs < pulloutUntilTs {
            action.lx = pulloutSteerDir * 0.65
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.78
            action.l2 = 0.0
            action.zeroRightStickLPF = true
            action.fsmOverride = "CORRIDOR_PULLOUT"
            return V22RuleFireResult(String(format: "pulloutFwd LX=%+.2f", action.lx))
        }

        // Phase A2: Committed 1.1s Counter-Steer Reverse Unstick (triggered after >= 0.6s sustained frontBlocked)
        // Reversing with `-openSide * 0.85` swings the front nose away from concrete dividers/walls toward open road!
        if context.nowTs < reverseUnstickUntilTs {
            let revLx = max(-0.92, min(0.92, avoidReverseSteerDir * 0.85))
            prevOutputSteer = revLx
            action.lx = revLx
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.78
            action.zeroRightStickLPF = true
            if context.ruleHints.minimapVisible {
                action.buttonsMask &= ~UInt32(CB_BTN_CIRCLE)
            }
            action.fsmOverride = "CORRIDOR_CRASH_REVERSE"
            return V22RuleFireResult(String(format: "avoidCrashReverse LX=%+.2f", action.lx))
        }

        // Phase B2: Committed 0.8s Forward Pullout Align (after 1.1s counter-steer reverse, straighten onto open road!)
        if context.nowTs < pulloutAlignUntilTs {
            let alignLx = max(-0.92, min(0.92, avoidPulloutSteerDir * 0.72))
            prevOutputSteer = alignLx
            action.lx = alignLx
            action.ly = 0.0
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.52
            action.l2 = 0.0
            action.zeroRightStickLPF = true
            if context.ruleHints.minimapVisible {
                action.buttonsMask &= ~UInt32(CB_BTN_CIRCLE)
            }
            action.fsmOverride = "CORRIDOR_CRASH_PULLOUT"
            return V22RuleFireResult(String(format: "avoidCrashPullout LX=%+.2f", action.lx))
        }

        // Detect crash / wedged bumper: either immediate front impact with low speed (>= 0.8s) OR stuck low motion (>= 1.6s)
        let frontStuck = (cor.frontBlocked || context.s1.depthClearanceCenter < 0.22) && context.s1.motionEma < 1.1
        let generalStuck = context.s1.motionEma < 0.75 && context.v3.zDelta < 0.025
        if (frontStuck || generalStuck) && context.nowTs >= reverseCooldownUntilTs {
            blockedStallSec += context.dtStep
            let triggerLimit = frontStuck ? 0.80 : 1.75
            if blockedStallSec >= triggerLimit {
                blockedStallSec = 0.0
                // Real car physics: reverse with OPPOSITE wheel lock so the front nose swings toward `openSide`!
                reverseSteerDir = -openSide
                pulloutSteerDir = openSide
                reverseUntilTs = context.nowTs + 1.50
                pulloutUntilTs = context.nowTs + 1.50 + 0.90
                reverseCooldownUntilTs = context.nowTs + 1.50 + 0.90 + 3.20
                action.lx = reverseSteerDir * 0.80
                action.ly = 0.0
                action.rx = 0.0
                action.ry = 0.0
                action.r2 = 0.0
                action.l2 = 0.86
                action.zeroRightStickLPF = true
                action.fsmOverride = "CORRIDOR_CRASH_REVERSE"
                return V22RuleFireResult(frontStuck ? "frontImpact->reverse" : "stalled->reverse")
            }
        } else {
            blockedStallSec = max(0.0, blockedStallSec - context.dtStep * 2.5)
        }

        guard cor.valid else { return nil }

        // Phase C: V3 High-Dynamic GPS-Primary + Semantic-Road / Deep-Horizon Corridor Driving!
        // Accounts for V3 red-team audit findings (near depth 62.89%, Risk overfit, stuck_prob 5.4%):
        // - High-dynamic mode (`motionEma >= 4.5`): corner pre-deceleration (`|navSteer| > 0.35` throttle cut,
        //   `> 0.58` coast + light trail-brake to prevent spin-out), steering slew-rate limiter (anti-snaking / 防畫龍),
        //   and strict rear chase-cam lock (`RX=0, RY=0`, block ○ cinematic cam).
        let hasGPS = context.ruleHints.gpsDetected || context.s1.hasGpsAux
        let clearC = context.s1.depthClearanceCenter
        let highDynamic = (context.s1.motionEma >= 4.5)
        let navClamped = max(-0.92, min(0.92, context.navHint))

        let rawFusedSteer: Double
        if hasGPS {
            if cor.frontBlocked || clearC < 0.24 {
                // Immediate obstacle ahead -> dodge via open road/depth corridor while keeping GPS bias
                rawFusedSteer = max(-0.92, min(0.92, 0.65 * cor.aimX + 0.35 * navClamped))
            } else {
                // Clear path -> strictly follow GPS route line, gently centered by semantic road/depth corridor
                let wNav = abs(navClamped) > 0.30 ? 0.80 : 0.72
                let wCor = 1.0 - wNav
                rawFusedSteer = max(-0.92, min(0.92, wNav * navClamped + wCor * cor.aimX))
            }
        } else {
            rawFusedSteer = max(-0.88, min(0.88, 0.78 * cor.aimX + 0.22 * context.s0.rawLx))
        }

        // Steering slew-rate limiter (防畫龍): tighter rate cap at high speed (`motionEma >= 4.5`),
        // slightly looser during emergency front-obstacle dodge.
        let dt = max(0.012, min(0.12, context.dtStep))
        let maxSteerDelta = highDynamic
            ? ((cor.frontBlocked ? 3.2 : 1.85) * dt)
            : (3.6 * dt)
        let dampedTarget: Double = (highDynamic && abs(rawFusedSteer) < 0.05 && !cor.frontBlocked)
            ? (rawFusedSteer * 0.5)
            : rawFusedSteer
        let limitedSteer = prevOutputSteer + max(-maxSteerDelta, min(maxSteerDelta, dampedTarget - prevOutputSteer))
        let maxSteerAbs = (highDynamic && !cor.frontBlocked) ? 0.78 : 0.92
        let finalSteer = max(-maxSteerAbs, min(maxSteerAbs, limitedSteer))
        prevOutputSteer = finalSteer
        action.lx = finalSteer

        // Always enforce rear chase-cam lock (`RX=0, RY=0`, block ○) while driving!
        action.rx = 0.0
        action.ry = 0.0
        action.zeroRightStickLPF = true
        if context.ruleHints.minimapVisible {
            action.buttonsMask &= ~UInt32(CB_BTN_CIRCLE)
        }

        if cor.frontBlocked && (context.s1.motionEma > 2.8 || avoidBrakeAccumSec > 0.0) {
            // Track sustained front-blocked braking. Under 0.60s, brake + swerve toward open corridor;
            // once >= 0.60s still frontBlocked (car has stopped/entered reverse against divider/wall),
            // commit to 1.1s counter-steer reverse (`lx = -openSide * 0.85`) + 0.8s forward pullout align!
            avoidBrakeAccumSec += context.dtStep
            if avoidBrakeAccumSec >= 0.60 {
                avoidBrakeAccumSec = 0.0
                avoidReverseSteerDir = -openSide
                avoidPulloutSteerDir = openSide
                reverseUnstickUntilTs = context.nowTs + 1.10
                pulloutAlignUntilTs = context.nowTs + 1.10 + 0.80
                let revLx = max(-0.92, min(0.92, avoidReverseSteerDir * 0.85))
                prevOutputSteer = revLx
                action.lx = revLx
                action.ly = 0.0
                action.r2 = 0.0
                action.l2 = 0.78
                action.fsmOverride = "CORRIDOR_CRASH_REVERSE"
                return V22RuleFireResult(String(format: "avoidBrake>=0.6s->crashReverse LX=%+.2f", revLx))
            }
            // Moving fast into imminent obstacle (< 0.60s) -> brake + swerve toward open corridor!
            action.r2 = 0.0
            action.l2 = 0.65
            let evadeSteer = max(-0.92, min(0.92, openSide * 0.85))
            prevOutputSteer = evadeSteer
            action.lx = evadeSteer
            action.fsmOverride = "CORRIDOR_AVOID_BRAKE"
            return V22RuleFireResult("highSpeedAvoidBrake")
        } else if !cor.frontBlocked {
            avoidBrakeAccumSec = max(0.0, avoidBrakeAccumSec - context.dtStep * 2.5)
        }

        // High-Dynamic Corner Pre-Deceleration (`motionEma >= 4.5`):
        // Uses `max(|navSteer|, |finalSteer|)` when GPS is active so upcoming sharp bends brake BEFORE entry!
        let cornerSignal = hasGPS ? max(abs(navClamped), abs(finalSteer)) : abs(finalSteer)
        if highDynamic && cornerSignal > 0.58 {
            // Sharp bend at high speed -> lift throttle completely & light trail-brake to prevent fishtailing!
            let trailBrake = min(0.55, 0.28 + (cornerSignal - 0.58) * 0.65)
            action.r2 = 0.0
            action.l2 = max(action.l2, trailBrake)
            action.fsmOverride = "HIGHSPEED_CORNER_PREBRAKE"
            return V22RuleFireResult(String(format: "hiDynCornerPreBrake nav=%+.2f lx=%+.2f L2=%.2f", navClamped, finalSteer, action.l2))
        }
        if highDynamic && cornerSignal > 0.35 {
            // Moderate bend at high speed -> cap throttle down cleanly so tires keep grip!
            let cornerGasCap = clearC >= 0.30 ? 0.44 : 0.34
            action.l2 = 0.0
            action.r2 = min(max(action.r2, 0.30), cornerGasCap)
            action.fsmOverride = "HIGHSPEED_CORNER_SLOWDOWN"
            return V22RuleFireResult(String(format: "hiDynCornerSlow nav=%+.2f lx=%+.2f R2=%.2f", navClamped, finalSteer, action.r2))
        }

        // Standard corner-aware speed control for normal/low speeds
        let steerMag = abs(finalSteer)
        let targetGas: Double
        if steerMag >= 0.55 {
            targetGas = 0.46
        } else if steerMag >= 0.30 {
            targetGas = clearC >= 0.30 ? 0.58 : 0.44
        } else if clearC >= 0.42 {
            targetGas = 0.76
        } else if clearC >= 0.26 {
            targetGas = 0.60
        } else {
            targetGas = 0.42
        }
        action.l2 = 0.0
        action.r2 = max(action.r2, targetGas)
        if action.fsmOverride == "NONE" || action.fsmOverride == "LOW_CONF_CAUTION" || action.fsmOverride == "BAD_INPUT_STALL" {
            action.fsmOverride = hasGPS ? "GPS_CORRIDOR_DRIVE" : "CORRIDOR_DRIVE"
        }
        return V22RuleFireResult(String(format: "%@ aim=%+.2f nav=%+.2f R2=%.2f", hasGPS ? "GPS" : "COR", cor.aimX, context.navHint, action.r2))
    }
}

/// 6. Excess R-stick spin suppression on foot -> walk forward 1.8s with RX=0 so GTA follow-cam realigns naturally.
public struct V22WalkForwardCamAlignRule: V22PolicyRule {
    public let id = "assist.walk_forward_cam_align"
    public let titleZh = "步行直走自然回正視角"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 30
    public let retireTarget = "S0 V3 (stable on-foot RX)"

    private var rxExcessSpinSec: Double = 0.0
    private var alignUntilTs: TimeInterval = 0.0

    public init() {}

    public mutating func reset() {
        rxExcessSpinSec = 0.0
        alignUntilTs = 0.0
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard !context.isInVehicle, !context.isBlockingInteractive,
              action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE",
              action.fsmOverride != "NO_MINIMAP_MENU_VLM",
              action.fsmOverride != "IN_VEHICLE_CAUSAL_PROBE",
              action.fsmOverride != "CAUSAL_PROBE_REVERSE",
              action.fsmOverride != "BAIL_TRUNK_OR_DEAD_SEAT",
              action.fsmOverride != "BAIL_WALK_AWAY",
              action.fsmOverride != "STUCK_ONFOOT_UNSTUCK",
              action.fsmOverride != "BAD_INPUT_STALL",
              !context.isMuted("WALK_FORWARD_CAM_ALIGN") else {
            return nil
        }
        if context.v3.cameraSpinLoop || abs(action.rx) > 0.25 {
            rxExcessSpinSec += context.dtStep
        } else {
            rxExcessSpinSec = max(0.0, rxExcessSpinSec - context.dtStep * 1.8)
        }
        if (context.v3.cameraSpinLoop || rxExcessSpinSec >= 1.10) && context.nowTs >= alignUntilTs {
            rxExcessSpinSec = 0.0
            alignUntilTs = context.nowTs + 1.8
        }
        if context.nowTs < alignUntilTs {
            action.rx = 0.0
            action.ry = 0.0
            action.zeroRightStickLPF = true
            action.lx = (context.s1.depthClearanceCenter < 0.24) ? context.openSideSteer * 0.58 : 0.0
            action.ly = -0.86
            if action.fsmOverride == "NONE" || action.fsmOverride == "ONFOOT_FIND_CAR" || action.fsmOverride == "LOW_CONF_CAUTION" {
                action.fsmOverride = "WALK_FORWARD_CAM_ALIGN"
            }
            return V22RuleFireResult("walkForwardAlignCam")
        }
        return nil
    }
}

/// 7. Static scene idle nudge: when frame is frozen >= 2.0s, walk varied directions (RX=0) or launch/unwedge car!
public struct V22StaticSceneNudgeRule: V22PolicyRule {
    public let id = "assist.static_scene_nudge"
    public let titleZh = "畫面靜止自動走動/起步脫困"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 40
    public let retireTarget = "S0 V3 (zero-stall policy)"

    private var idleSec: Double = 0.0
    private var nudgeUntilTs: TimeInterval = 0.0
    private var cooldownUntilTs: TimeInterval = 0.0
    private var stepIdx: Int = 0
    private var driveFailCount: Int = 0

    public init() {}

    public mutating func reset() {
        idleSec = 0.0
        nudgeUntilTs = 0.0
        cooldownUntilTs = 0.0
        stepIdx = 0
        driveFailCount = 0
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard !context.isBlockingInteractive, context.isActiveMotionGoal,
              action.fsmOverride != "NO_MINIMAP_MENU_ESCAPE",
              action.fsmOverride != "NO_MINIMAP_MENU_VLM",
              action.fsmOverride != "IN_VEHICLE_CAUSAL_PROBE",
              action.fsmOverride != "CAUSAL_PROBE_REVERSE",
              action.fsmOverride != "BAIL_TRUNK_OR_DEAD_SEAT",
              action.fsmOverride != "BAIL_WALK_AWAY",
              action.fsmOverride != "FLIP_ROLL_LEFT",
              action.fsmOverride != "FLIP_ROLL_RIGHT",
              action.fsmOverride != "FLIP_VERIFY_DRIVE",
              action.fsmOverride != "BAIL_FLIPPED_CAR",
              action.fsmOverride != "STUCK_ONFOOT_UNSTUCK",
              action.fsmOverride != "BAD_INPUT_STALL",
              action.fsmOverride != "CORRIDOR_CRASH_REVERSE",
              action.fsmOverride != "CORRIDOR_CRASH_PULLOUT",
              !action.fsmOverride.hasPrefix("ENTER_CAR_"),
              !action.fsmOverride.hasPrefix("QTE_") else { return nil }
        let sceneFrozen = (context.s1.motionEma < 0.72 && context.v3.zDelta < 0.055)

        var activeNow = false
        if context.nowTs < nudgeUntilTs {
            if context.s1.motionEma >= 2.2 {
                nudgeUntilTs = 0.0
                idleSec = 0.0
                driveFailCount = 0
                return nil
            }
            activeNow = true
        } else if sceneFrozen && context.nowTs >= cooldownUntilTs {
            idleSec += context.dtStep
            let triggerSec = context.isInVehicle ? 1.8 : 2.0
            if idleSec >= triggerSec {
                idleSec = 0.0
                stepIdx = (stepIdx + 1) % 5
                nudgeUntilTs = context.nowTs + 1.8
                cooldownUntilTs = context.nowTs + 2.8
                if context.isInVehicle { driveFailCount += 1 }
                activeNow = true
            }
        } else if !sceneFrozen {
            idleSec = max(0.0, idleSec - context.dtStep * 2.5)
            if context.s1.motionEma >= 1.8 { driveFailCount = 0 }
        }

        guard activeNow else { return nil }
        if context.isInVehicle && !context.isMuted("DRIVE_LAUNCH_NUDGE") {
            let needReverse = (context.s1.depthClearanceCenter < 0.18) || (driveFailCount >= 3 && driveFailCount % 3 == 0)
            action.rx = 0.0
            action.ry = 0.0
            action.zeroRightStickLPF = true
            if needReverse {
                action.lx = context.openSideSteer
                action.r2 = 0.0
                action.l2 = 0.80
            } else {
                action.lx = context.ruleHints.gpsDetected ? max(-0.85, min(0.85, context.navHint)) : (context.openSideSteer * 0.35)
                action.r2 = 0.80
                action.l2 = 0.0
            }
            action.fsmOverride = "DRIVE_LAUNCH_NUDGE"
            return V22RuleFireResult(needReverse ? "driveReverseUnwedge" : "driveForwardLaunch")
        } else if !context.isInVehicle && !context.isMuted("STATIC_WALK_NUDGE") {
            let walkDirs: [(Double, Double)] = [
                (0.0, -0.88),
                (-0.45, -0.82),
                (0.45, -0.82),
                (context.openSideSteer * 0.72, -0.62),
                (-context.openSideSteer * 0.55, -0.75)
            ]
            let chosen = walkDirs[stepIdx % walkDirs.count]
            if context.s1.depthClearanceCenter < 0.22 {
                action.lx = context.openSideSteer * 0.82
                action.ly = -0.35
            } else {
                action.lx = chosen.0
                action.ly = chosen.1
            }
            action.rx = 0.0
            action.ry = 0.0
            action.zeroRightStickLPF = true
            action.r2 = 0.0
            action.l2 = 0.0
            action.fsmOverride = "STATIC_WALK_NUDGE"
            return V22RuleFireResult("staticWalkNudge#\(stepIdx)")
        }
        return nil
    }
}

/// 7B. No-Minimap Sub-Menu / Photo-Mode Escape (`攝影工坊` / settings / photo studio):
/// In GTA 6, live driving/on-foot ALWAYS shows the bottom-left minimap. If minimap disappears for >= 2.2s
/// (excluding loading / cutscene / busted / active map search / sell-car menu), zero all sticks/triggers
/// (prevents L2/R2 photo-zooming!) and pulse ○ (`CIRCLE`) cleanly every 0.95s, escalating to local VLM + OPTIONS if needed.
public struct V22NoMinimapMenuEscapeRule: V22PolicyRule {
    public let id = "assist.no_minimap_menu_escape"
    public let titleZh = "無小地圖選單/攝影工坊按○脫困"
    public let stage: V22RuleStage = .policyAssist
    public let priority = 5
    public let retireTarget = "VisionV3 (photo-mode/submenu S1)"

    private var noMinimapSec: Double = 0.0

    public init() {}

    public mutating func reset() {
        noMinimapSec = 0.0
    }

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        let cutsceneProb = context.s1.stateProbs13.count > 9 ? context.s1.stateProbs13[9] : 0.0
        let legitimateNoMinimap = context.ruleHints.minimapVisible
            || context.ruleHints.isMapSearchRunning
            || context.ruleHints.isPayNSpraySellMenu
            || context.isLockpickHotwire
            || context.isKeyCloner
            || context.isLockpickLeft
            || context.ruleHints.isKeyClonerDoorMenu
            || context.ruleHints.isLockedDoorPrompt
            || context.s1.state == .loading
            || context.s1.state == .cutscene
            || context.s1.state == .busted
            || cutsceneProb >= 0.45
            || action.fsmOverride == "HARNESS_SELL_CAR_MENU"
            || action.fsmOverride == "HARNESS_MARK_SPRAY_MAP"
            || action.fsmOverride.hasPrefix("QTE_")
            || action.fsmOverride.hasPrefix("ENTER_CAR_")

        if legitimateNoMinimap {
            noMinimapSec = 0.0
            return nil
        }
        guard !context.isMuted("MENU_ESCAPE") else { return nil }

        noMinimapSec += context.dtStep
        guard noMinimapSec >= 2.2 else { return nil }

        // Freeze all sticks & triggers so Photo Mode L2/R2 zoom & L/R pan stop immediately!
        action.lx = 0.0
        action.ly = 0.0
        action.rx = 0.0
        action.ry = 0.0
        action.r2 = 0.0
        action.l2 = 0.0
        action.bypassStickLPF = true
        action.zeroRightStickLPF = true

        let elapsed = noMinimapSec - 2.2
        let cycle = elapsed.truncatingRemainder(dividingBy: 0.95)
        let pulseIdx = Int(elapsed / 0.95)
        if elapsed >= 3.8 {
            // Still trapped after 4x ○ taps (e.g. confirmation dialog) -> wake local GPU VLM + alternate ○ / OPTIONS!
            action.needsVLMMenuAssist = true
            if cycle < 0.24 {
                action.buttonsMask = (pulseIdx % 3 == 2) ? UInt32(CB_BTN_OPTIONS) : UInt32(CB_BTN_CIRCLE)
            } else {
                action.buttonsMask = 0
            }
            action.fsmOverride = "NO_MINIMAP_MENU_VLM"
            return V22RuleFireResult(String(format: "photo/submenu %.1fs -> ○+VLM", noMinimapSec))
        } else {
            action.buttonsMask = (cycle < 0.24) ? UInt32(CB_BTN_CIRCLE) : 0
            action.fsmOverride = "NO_MINIMAP_MENU_ESCAPE"
            return V22RuleFireResult(String(format: "noMinimap %.1fs -> pulse ○", noMinimapSec))
        }
    }
}

// MARK: - Stage 3 Rules (Hardware Safety Shields — Clean Guardrails)

/// 8. Lock Rear Chase Camera While Driving:
/// Strictly zeroes RX & RY (and clears LPF residual) while driving (outside QTE hotwire) so GTA's native follow-cam
/// locks solidly behind the rear bumper as soon as the car rolls! Also clamps idle on-foot RX noise.
public struct V22LockRearCameraDrivingRule: V22PolicyRule {
    public let id = "shield.lock_rear_camera_driving"
    public let titleZh = "鎖死車尾視角（開車禁轉 R 軸）"
    public let stage: V22RuleStage = .safetyShield
    public let priority = 10
    public let retireTarget = "permanent_or_v4_active_look"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        guard !context.isLockpickHotwire && !context.isKeyCloner else { return nil }

        if context.isInVehicle {
            let circleBit = UInt32(CB_BTN_CIRCLE)
            let hadCircle = (action.buttonsMask & circleBit) != 0
            // Block cinematic camera button ○ while driving with visible minimap!
            if context.ruleHints.minimapVisible {
                action.buttonsMask &= ~circleBit
            }
            let hadStick = (abs(action.rx) > 0.01 || abs(action.ry) > 0.01)
            action.rx = 0.0
            action.ry = 0.0
            action.zeroRightStickLPF = true
            if hadCircle && context.ruleHints.minimapVisible {
                return V22RuleFireResult("lockedRearCam+blockedCinematic○")
            }
            return hadStick ? V22RuleFireResult("lockedRearCamZeroR") : nil
        } else {
            // On foot: keep R-stick calm (clamp <= 0.26, kill small noise while walking forward so follow-cam stays straight!)
            let origRx = action.rx
            let clamped = max(-0.26, min(0.26, origRx))
            let finalRx = (action.ly < -0.45 && abs(clamped) < 0.22) ? 0.0 : clamped
            if abs(finalRx - origRx) > 0.02 {
                action.rx = finalRx
                if finalRx == 0.0 { action.zeroRightStickLPF = true }
                return V22RuleFireResult(String(format: "clampOnFootRX %.2f->%.2f", origRx, finalRx))
            }
        }
        return nil
    }
}

/// 9. Lockpick / Hotwire Hardware Movement Shield:
/// Strictly blocks left-stick movement, triggers, and △/✕/○ during lockpick/hotwire QTE so QTE is never cancelled.
public struct V22LockpickMoveShieldRule: V22PolicyRule {
    public let id = "shield.lockpick_block_movement"
    public let titleZh = "勾車鎖屏蔽移動鍵與干擾鍵"
    public let stage: V22RuleStage = .safetyShield
    public let priority = 20
    public let retireTarget = "permanent_safety"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        if context.isKeyCloner {
            action.lx = 0.0
            action.ly = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask &= ~(UInt32(CB_BTN_TRIANGLE) | UInt32(CB_BTN_CROSS) | UInt32(CB_BTN_CIRCLE) | UInt32(CB_BTN_SQUARE))
            action.bypassStickLPF = true
            return V22RuleFireResult("blockedMoveAndFaceBtnsDuringKeyCloner")
        }
        if context.isLockpickHotwire {
            action.lx = 0.0
            action.ly = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask &= ~(UInt32(CB_BTN_TRIANGLE) | UInt32(CB_BTN_CROSS) | UInt32(CB_BTN_CIRCLE) | UInt32(CB_BTN_SQUARE))
            action.bypassStickLPF = true
            return V22RuleFireResult("blockedMoveDuringHotwireR")
        }
        if context.isLockpickLeft {
            action.rx = 0.0
            action.ry = 0.0
            action.r2 = 0.0
            action.l2 = 0.0
            action.buttonsMask &= ~(UInt32(CB_BTN_TRIANGLE) | UInt32(CB_BTN_CROSS) | UInt32(CB_BTN_CIRCLE) | UInt32(CB_BTN_SQUARE))
            action.bypassStickLPF = true
            return V22RuleFireResult("blockedCamDuringLockpickL")
        }
        return nil
    }
}

/// 10. Universal Triangle (△) Shield:
/// - Blocks △ while driving unless explicit destination-exit or unsellable-car bail intent.
/// - Blocks △ during 5.0s car enter/exit transition window.
/// - Blocks stray neural △ outside explicit `ENTER_CAR_HOLD_TRI`.
public struct V22NoExitAndTransitionTriShieldRule: V22PolicyRule {
    public let id = "shield.no_exit_and_transition_tri"
    public let titleZh = "開車禁下車＋上車12秒防誤跳車△鎖"
    public let stage: V22RuleStage = .safetyShield
    public let priority = 30
    public let retireTarget = "permanent_safety"

    public init() {}
    public mutating func reset() {}

    public mutating func evaluateAction(context: inout V22RuleContext, action: inout V22ActionEnvelope) -> V22RuleFireResult? {
        let triBit = UInt32(CB_BTN_TRIANGLE)
        let hadTri = (action.buttonsMask & triBit) != 0
        let authorized = (
            action.authorizeEmergencyBail
            || (action.fsmOverride == "ENTER_CAR_HOLD_TRI" && !context.triTransitionBlocked && !context.isInVehicle && !context.recentlyInVehicle)
            || (context.allowExitVehicleByIntent && (action.fsmOverride == "HARNESS_BAIL_UNSELLABLE" || context.isInVehicle))
        )
        if !authorized {
            action.buttonsMask &= ~triBit
            return hadTri ? V22RuleFireResult(context.isInVehicle ? "blockedDrivingExitTri" : "blockedStrayOrTransitionTri") : nil
        }
        return nil
    }
}

// MARK: - V22RuleEngine Coordinator (Hot-Switchable Stack + Graduation Stats + JSON Persistence)

public final class V22RuleEngine: @unchecked Sendable {
    private struct Slot {
        var rule: any V22PolicyRule
        var mode: V22RuleMode = .active
        var activeFires: Int = 0
        var shadowFires: Int = 0
        var windowHits: Int = 0
        var windowTotal: Int = 0
        var firedThisFrame: Bool = false
        var lastReason: String = ""
    }

    private let lock = NSLock()
    private var slots: [Slot] = []
    private var totalEvalFrames: Int = 0
    private var configFileURL: URL? = nil

    public init() {
        let initialRules: [any V22PolicyRule] = [
            // Stage 1: Perception Fixes
            V22OpenTopVehicleGeoRule(),
            V22NightTopDownCarRule(),
            V22CausalInVehicleProbeRule(),
            // Stage 2: Policy Assists
            V22NoMinimapMenuEscapeRule(),
            V22AntiSpuriousReverseRule(),
            V22FlippedCarRecoveryRule(),
            V22SemDepthCorridorDriverRule(),
            V22CruiseThrottleFloorRule(),
            V22WalkForwardCamAlignRule(),
            V22StaticSceneNudgeRule(),
            // Stage 3: Hardware Safety Shields
            V22LockRearCameraDrivingRule(),
            V22LockpickMoveShieldRule(),
            V22NoExitAndTransitionTriShieldRule()
        ]
        self.slots = initialRules
            .sorted { ($0.stage.rawValue, $0.priority) < ($1.stage.rawValue, $1.priority) }
            .map { Slot(rule: $0, mode: .active) }
    }

    /// Loads persisted rule modes (`active` / `shadow` / `off`) from `<projectDir>/config/v22_rules.json` if present.
    public func attachProjectConfig(projectDir: String) {
        let cfgURL = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("config", isDirectory: true)
            .appendingPathComponent("v22_rules.json")
        lock.withLock {
            configFileURL = cfgURL
            guard let data = try? Data(contentsOf: cfgURL),
                  let saved = try? JSONDecoder().decode([String: V22RuleMode].self, from: data) else {
                return
            }
            for i in slots.indices {
                if let m = saved[slots[i].rule.id] {
                    slots[i].mode = m
                }
            }
        }
    }

    private func persistConfigLocked() {
        guard let url = configFileURL else { return }
        var map: [String: V22RuleMode] = [:]
        for s in slots { map[s.rule.id] = s.mode }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(map)
            try data.write(to: url, options: .atomic)
        } catch {
            // Non-fatal; in-memory mode still takes effect immediately
        }
    }

    public func resetSession() {
        lock.withLock {
            totalEvalFrames = 0
            for i in slots.indices {
                slots[i].rule.reset()
                slots[i].firedThisFrame = false
                slots[i].lastReason = ""
            }
        }
    }

    public func resetStats() {
        lock.withLock {
            totalEvalFrames = 0
            for i in slots.indices {
                slots[i].activeFires = 0
                slots[i].shadowFires = 0
                slots[i].windowHits = 0
                slots[i].windowTotal = 0
                slots[i].firedThisFrame = false
                slots[i].lastReason = ""
            }
        }
    }

    @discardableResult
    public func setMode(ruleId: String, mode: V22RuleMode) -> Bool {
        lock.withLock {
            guard let idx = slots.firstIndex(where: { $0.rule.id == ruleId }) else { return false }
            slots[idx].mode = mode
            if mode == .off {
                slots[idx].rule.reset()
                slots[idx].firedThisFrame = false
            }
            persistConfigLocked()
            return true
        }
    }

    /// Evaluates Stage 1 (`perceptionFix`) rules to decide whether `.inVehicle` should override uncertain S1 output.
    public func evaluateInVehiclePerception(input: V22PerceptionRuleInput) -> (overrideInVehicle: Bool, firedIds: [String], shadowIds: [String]) {
        lock.withLock {
            var overrideActive = false
            var fired: [String] = []
            var shadowed: [String] = []
            for i in slots.indices where slots[i].rule.stage == .perceptionFix {
                slots[i].firedThisFrame = false
                let mode = slots[i].mode
                if mode == .off { continue }
                slots[i].windowTotal += 1
                if let res = slots[i].rule.evaluateInVehicleOverride(input: input) {
                    slots[i].firedThisFrame = true
                    slots[i].lastReason = res.reason
                    slots[i].windowHits += 1
                    if mode == .active {
                        slots[i].activeFires += 1
                        fired.append(slots[i].rule.id)
                        overrideActive = true
                    } else {
                        slots[i].shadowFires += 1
                        shadowed.append(slots[i].rule.id)
                    }
                }
                if slots[i].windowTotal >= 1800 {
                    slots[i].windowTotal /= 2
                    slots[i].windowHits /= 2
                }
            }
            return (overrideActive, fired, shadowed)
        }
    }

    /// Evaluates Stage 1 action probes (e.g. causal probe), Stage 2 (`policyAssist`), and Stage 3 (`safetyShield`) rules.
    public func evaluateActionPipeline(
        context: inout V22RuleContext,
        action: inout V22ActionEnvelope,
        perceptionFired: [String] = [],
        perceptionShadowed: [String] = []
    ) -> V22RuleAuditSnapshot {
        lock.withLock {
            totalEvalFrames += 1
            var activeFired = perceptionFired
            var shadowFired = perceptionShadowed

            for i in slots.indices {
                let stage = slots[i].rule.stage
                let mode = slots[i].mode
                if mode == .off {
                    slots[i].firedThisFrame = false
                    continue
                }
                if stage != .perceptionFix {
                    slots[i].firedThisFrame = false
                    slots[i].windowTotal += 1
                }

                if mode == .active {
                    if let res = slots[i].rule.evaluateAction(context: &context, action: &action) {
                        slots[i].firedThisFrame = true
                        slots[i].lastReason = res.reason
                        slots[i].activeFires += 1
                        if stage != .perceptionFix { slots[i].windowHits += 1 }
                        activeFired.append(slots[i].rule.id)
                    }
                } else if mode == .shadow {
                    // Graduation test: run rule on a throwaway copy so controller output is 100% untouched!
                    var actionCopy = action
                    var ctxCopy = context
                    if let res = slots[i].rule.evaluateAction(context: &ctxCopy, action: &actionCopy) {
                        slots[i].firedThisFrame = true
                        slots[i].lastReason = "[SHADOW] \(res.reason)"
                        slots[i].shadowFires += 1
                        if stage != .perceptionFix { slots[i].windowHits += 1 }
                        shadowFired.append(slots[i].rule.id)
                    }
                }

                if slots[i].windowTotal >= 1800 {
                    slots[i].windowTotal /= 2
                    slots[i].windowHits /= 2
                }
            }

            let source: String = {
                if let lastRule = activeFired.last {
                    return "rule:\(lastRule)"
                }
                if action.fsmOverride != "NONE" {
                    return "fsm:\(action.fsmOverride)"
                }
                return "ml"
            }()

            return V22RuleAuditSnapshot(
                firedRules: activeFired,
                shadowRules: shadowFired,
                actionSource: source
            )
        }
    }

    public func statusEntries() -> [V22RuleStatusEntry] {
        lock.withLock {
            slots.map { s in
                let rate = s.windowTotal > 0 ? (Double(s.windowHits) / Double(s.windowTotal)) * 100.0 : 0.0
                return V22RuleStatusEntry(
                    id: s.rule.id,
                    titleZh: s.rule.titleZh,
                    stage: s.rule.stage,
                    priority: s.rule.priority,
                    mode: s.mode,
                    retireTarget: s.rule.retireTarget,
                    activeFireCount: s.activeFires,
                    shadowFireCount: s.shadowFires,
                    interventionRatePct: (rate * 10.0).rounded() / 10.0,
                    firedThisFrame: s.firedThisFrame,
                    lastReason: s.lastReason
                )
            }
        }
    }

    public func statusDictionary() -> [String: Any] {
        let entries = statusEntries()
        return [
            "totalEvalFrames": lock.withLock { totalEvalFrames },
            "rules": entries.map { e -> [String: Any] in
                [
                    "id": e.id,
                    "titleZh": e.titleZh,
                    "stage": e.stage.rawValue,
                    "stageLabel": e.stage.labelZh,
                    "mode": e.mode.rawValue,
                    "retireTarget": e.retireTarget,
                    "activeFireCount": e.activeFireCount,
                    "shadowFireCount": e.shadowFireCount,
                    "interventionRatePct": e.interventionRatePct,
                    "firedThisFrame": e.firedThisFrame,
                    "lastReason": e.lastReason
                ]
            }
        ]
    }
}
