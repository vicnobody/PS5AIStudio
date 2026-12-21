import Foundation

/// Pure, decoupled decision policy that monitors whether the camera has drifted off-center
/// while moving forward and proposes a `double_tap_r3` camera recenter action.
/// Zero UI, zero CoreML, and zero Chiaki dependencies — 100% unit-testable in milliseconds!
public final class CameraRecenterPolicy: ActionPolicy, @unchecked Sendable {
    public let policyId: String = "camera_recenter"
    private let lock = NSLock()
    private var offCenterSince: TimeInterval = 0
    private var lastTriggerAt: TimeInterval = 0

    public let yawThresholdDeg: Double
    public let holdSeconds: TimeInterval
    public let cooldownSeconds: TimeInterval

    public init(
        yawThresholdDeg: Double = 20.0,
        holdSeconds: TimeInterval = 0.25,
        cooldownSeconds: TimeInterval = 1.8
    ) {
        self.yawThresholdDeg = yawThresholdDeg
        self.holdSeconds = holdSeconds
        self.cooldownSeconds = cooldownSeconds
    }

    public func reset() {
        lock.withLock {
            offCenterSince = 0
            lastTriggerAt = 0
        }
    }

    public func decide(world: WorldStateSnapshot) -> ActionProposal {
        guard world.isConnected, !world.isMenuOrPaused, !world.isHumanTakingOver else {
            lock.withLock { offCenterSince = 0 }
            return .none
        }

        let yawOffCenter = world.isDriving
            && abs(world.carGyroYawDeg) >= yawThresholdDeg
            && !world.rightStickActive
            && world.movingForward
        let wantsRecenter = world.cameraNeedsRecenter || yawOffCenter

        return lock.withLock {
            guard wantsRecenter else {
                offCenterSince = 0
                return .none
            }
            if offCenterSince <= 0 { offCenterSince = world.now }
            let held = world.now - offCenterSince
            let cooledDown = (world.now - lastTriggerAt) >= cooldownSeconds
            guard world.isAIRunning && world.isLiveControl && cooledDown && (world.cameraNeedsRecenter || held >= holdSeconds) else {
                return .none
            }
            lastTriggerAt = world.now
            offCenterSince = 0
            let reason = world.cameraNeedsRecenter
                ? world.cameraAlignmentSummaryZh
                : String(format: "車頭偏角 %+.0f° 持續 %.1fs", world.carGyroYawDeg, held)
            return ActionProposal(
                policyId: policyId,
                active: true,
                priority: .cameraRecenter,
                command: "double_tap_r3",
                reasonZh: reason
            )
        }
    }
}

/// Deterministic priority arbiter that picks the highest-priority active `ActionProposal`
/// across all modular decision policies (`Driving`, `OnFoot`, `CameraRecenter`, `Menu`, `QTE`).
public enum PolicyArbiter {
    public static func selectWinner(from proposals: [ActionProposal]) -> ActionProposal {
        proposals
            .filter { $0.active }
            .max(by: { $0.priority < $1.priority }) ?? .none
    }

    public static func runSelfTest() -> [String: Any] {
        let policy = CameraRecenterPolicy(yawThresholdDeg: 28.0, holdSeconds: 0.8, cooldownSeconds: 4.0)
        // 1. Inside menu: must NOT trigger
        let menuWorld = WorldStateSnapshot(
            now: 10.0, isConnected: true, isAIRunning: true, isLiveControl: true,
            isHumanTakingOver: false, isMenuOrPaused: true, isDriving: true,
            movingForward: true, rightStickActive: false, cameraAlignment: 0.3,
            cameraNeedsRecenter: true, cameraAlignmentSummaryZh: "偏離", carGyroYawDeg: 40.0
        )
        let menuSuppressed = !policy.decide(world: menuWorld).active

        // 2. Sustained yaw off-center >= 0.8s while driving forward -> triggers double_tap_r3
        let w1 = WorldStateSnapshot(
            now: 20.0, isConnected: true, isAIRunning: true, isLiveControl: true,
            isHumanTakingOver: false, isMenuOrPaused: false, isDriving: true,
            movingForward: true, rightStickActive: false, cameraAlignment: 0.55,
            cameraNeedsRecenter: false, cameraAlignmentSummaryZh: "", carGyroYawDeg: 35.0
        )
        let beforeHold = !policy.decide(world: w1).active
        let w2 = WorldStateSnapshot(
            now: 20.9, isConnected: true, isAIRunning: true, isLiveControl: true,
            isHumanTakingOver: false, isMenuOrPaused: false, isDriving: true,
            movingForward: true, rightStickActive: false, cameraAlignment: 0.55,
            cameraNeedsRecenter: false, cameraAlignmentSummaryZh: "", carGyroYawDeg: 35.0
        )
        let afterHold = policy.decide(world: w2)
        let triggered = afterHold.active && afterHold.command == "double_tap_r3"

        // 3. Cooldown prevents immediate re-fire
        let w3 = WorldStateSnapshot(
            now: 22.0, isConnected: true, isAIRunning: true, isLiveControl: true,
            isHumanTakingOver: false, isMenuOrPaused: false, isDriving: true,
            movingForward: true, rightStickActive: false, cameraAlignment: 0.4,
            cameraNeedsRecenter: true, cameraAlignmentSummaryZh: "偏離", carGyroYawDeg: 35.0
        )
        let cooldownBlocked = !policy.decide(world: w3).active

        // 4. Arbiter picks safetyOverride over cameraRecenter
        let safety = ActionProposal(policyId: "safety", active: true, priority: .safetyOverride, command: "brake", reasonZh: "急煞")
        let winner = selectWinner(from: [afterHold, safety])
        let arbiterOk = winner.policyId == "safety"

        let passed = menuSuppressed && beforeHold && triggered && cooldownBlocked && arbiterOk
        return [
            "passed": passed,
            "menuSuppressed": menuSuppressed,
            "beforeHoldSuppressed": beforeHold,
            "triggeredDoubleTapR3": triggered,
            "cooldownBlocked": cooldownBlocked,
            "arbiterPriorityOk": arbiterOk
        ]
    }
}
