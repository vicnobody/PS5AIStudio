import Foundation

/// Canonical operational state for the asymmetric-hysteresis Situation Transition Machine.
public enum ParallelSituation: String, CaseIterable, Sendable {
    case driving
    case wantedEvasion = "wanted_evasion"
    case combat
    case onFoot = "on_foot"
    case menuOCR = "menu_ocr"
    case cutscene
    case stuckRecovery = "stuck_recovery"

    public var displayZh: String {
        switch self {
        case .driving: return "🚗 駕駛巡航"
        case .wantedEvasion: return "🚨 警星逃逸"
        case .combat: return "⚔️ 戰鬥交火"
        case .onFoot: return "🚶 步行探索"
        case .menuOCR: return "📋 選單操作"
        case .cutscene: return "🎬 過場動畫"
        case .stuckRecovery: return "🔄 卡死脫困"
        }
    }

    public var isUrgent: Bool {
        switch self {
        case .stuckRecovery, .wantedEvasion, .combat: return true
        default: return false
        }
    }

    public var allowsVehicleThrottle: Bool {
        self == .driving || self == .wantedEvasion || self == .stuckRecovery
    }
}

/// Recorded situation transition event for Debug transparency.
public struct SituationTransitionEvent: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: String
    public let from: ParallelSituation
    public let to: ParallelSituation
    public let reason: String
    public let utilityScore: Float
    public let dwellSeconds: Double
}

/// Snapshot of all 3 parallel decision tracks & arbitration state (published at throttled UI rate).
public struct ParallelDecisionSnapshot: Sendable {
    public var situation: ParallelSituation = .onFoot
    public var utilityScores: [String: Float] = [:]
    public var track0State: String = "待命"
    public var track1State: String = "Swift S0 60Hz"
    public var track2State: String = "Jev/VLM 並行待命"
    public var winnerTrack: String = "Track 1 (Swift S0)"
    public var isParallelFused: Bool = false
    public var blendProgress: Float = 1.0
    public var emergencyBrakeActive: Bool = false
    public var arbiterMicros: Double = 0
    public var transitionCount: Int = 0

    public static let empty = ParallelDecisionSnapshot()
}

/// Unified multi-sensor evidence fed into the Utility Situation State Machine every 60Hz tick (<0.02ms).
public struct SituationEvidence: Sendable {
    public var s0State: SwiftSceneState
    public var s0Output: SwiftS0Output
    public var aneCVMode: String
    public var hasPlayerVehicle: Bool
    public var characterDetected: Bool
    public var characterBoxH: Double
    public var ocrTextCount: Int
    public var frontCollisionRisk: Bool
    public var minTTCSeconds: Double
    public var hpPct: Int
    public var wantedStars: Int
    public var edgeThreat: String
    public var gunshotDetected: Bool
    public var cachedVisionScene: String
    public var jevActivity: String
    public var localMetaObservation: String
    public var isWatchdogActive: Bool
    public var lockedBranchID: String

    public init(
        s0State: SwiftSceneState,
        s0Output: SwiftS0Output,
        aneCVMode: String,
        hasPlayerVehicle: Bool,
        characterDetected: Bool,
        characterBoxH: Double,
        ocrTextCount: Int,
        frontCollisionRisk: Bool,
        minTTCSeconds: Double,
        hpPct: Int,
        wantedStars: Int,
        edgeThreat: String,
        gunshotDetected: Bool,
        cachedVisionScene: String,
        jevActivity: String,
        localMetaObservation: String,
        isWatchdogActive: Bool,
        lockedBranchID: String
    ) {
        self.s0State = s0State
        self.s0Output = s0Output
        self.aneCVMode = aneCVMode
        self.hasPlayerVehicle = hasPlayerVehicle
        self.characterDetected = characterDetected
        self.characterBoxH = characterBoxH
        self.ocrTextCount = ocrTextCount
        self.frontCollisionRisk = frontCollisionRisk
        self.minTTCSeconds = minTTCSeconds
        self.hpPct = hpPct
        self.wantedStars = wantedStars
        self.edgeThreat = edgeThreat
        self.gunshotDetected = gunshotDetected
        self.cachedVisionScene = cachedVisionScene
        self.jevActivity = jevActivity
        self.localMetaObservation = localMetaObservation
        self.isWatchdogActive = isWatchdogActive
        self.lockedBranchID = lockedBranchID
    }
}

/// Pure Swift Subsumption + Utility-AI Asymmetric Hysteresis + 3-Track Parallel Arbiter (<0.05ms/tick).
///
/// Architecture (synthesizing open-world game AI best practices):
/// - Track 0 (60Hz Subsumption Reflex): Human > QTE > Watchdog > Emergency Collision Brake > R2 Safety Gate
/// - Track 1 (60Hz Swift S0 Continuous): Zero-copy BGRA steering, throttle, brake, and R-stick camera alignment
/// - Track 2 (Async Jev/VLM Tactical): Parallel discrete buttons, speed policy, turn bias, and macro goal directives
/// - Asymmetric Hysteresis: Urgent states enter immediately (0–0.1s), calm exits require margin >= +0.16 & dwell >= 1.8s
/// - Smooth Crossfade + Slew-Rate Limiter: 0.20s (12-tick) transition blend prevents steering wheel snapping on jump
public final class SwiftParallelDecisionEngine: @unchecked Sendable {
    private let lock = NSLock()
    private var currentSituation: ParallelSituation = .onFoot
    private var candidateSituation: ParallelSituation? = nil
    private var candidateSince: TimeInterval = 0
    private var enteredCurrentAt: TimeInterval = CFAbsoluteTimeGetCurrent()
    private var recentTransitions: [SituationTransitionEvent] = []
    private var totalTransitions: Int = 0

    // Smooth crossfade & slew-rate state
    private var prevOutLX: Float = 0
    private var prevOutLY: Float = 0
    private var prevOutRX: Float = 0
    private var prevOutR2: Float = 0
    private var prevOutL2: Float = 0
    private var blendStartLX: Float = 0
    private var blendStartRX: Float = 0
    private var blendStartR2: Float = 0
    private var blendTicksRemaining: Int = 0
    private let blendTotalTicks: Int = 12 // 0.20s @ 60 Hz

    private var latestSnapshot: ParallelDecisionSnapshot = .empty

    public init() {}

    public func reset() {
        lock.withLock {
            currentSituation = .onFoot
            candidateSituation = nil
            candidateSince = 0
            enteredCurrentAt = CFAbsoluteTimeGetCurrent()
            prevOutLX = 0
            prevOutLY = 0
            prevOutRX = 0
            prevOutR2 = 0
            prevOutL2 = 0
            blendTicksRemaining = 0
        }
    }

    public func snapshot() -> ParallelDecisionSnapshot {
        lock.withLock { latestSnapshot }
    }

    public func transitions() -> [SituationTransitionEvent] {
        lock.withLock { recentTransitions }
    }

    /// Evaluate Utility scores + Asymmetric Hysteresis Situation Transition + 3-Track Parallel Arbitration.
    public func arbitrate(
        evidence ev: SituationEvidence,
        isHumanTakingOver: Bool,
        isQTEActive: Bool,
        isSwiftS0Primary: Bool,
        track2LX: Float,
        track2LY: Float,
        track2RX: Float,
        track2R2: Float,
        track2L2: Float,
        track2AgeSeconds: Double,
        track2HasDiscreteButtons: Bool,
        now: TimeInterval = CFAbsoluteTimeGetCurrent()
    ) -> (lx: Float, ly: Float, rx: Float, r2: Float, l2: Float, snapshot: ParallelDecisionSnapshot, didTransition: Bool) {
        lock.withLock {
            let t0 = CFAbsoluteTimeGetCurrent()

            // 1. Utility Scoring across all 7 situations
            let scores = computeUtilityScores(ev: ev)
            let (nextSit, didTransition) = updateSituationWithHysteresis(scores: scores, ev: ev, now: now)
            if didTransition {
                // Start 0.20s smooth crossfade from previous command so steering never snaps!
                blendStartLX = prevOutLX
                blendStartRX = prevOutRX
                blendStartR2 = prevOutR2
                blendTicksRemaining = blendTotalTicks
            }

            // 2. 3-Track Parallel Arbitration & Subsumption
            let track2Fresh = track2AgeSeconds < 0.75
            let isDrivingTakeover = (nextSit == .driving || nextSit == .wantedEvasion || ev.aneCVMode == "driving")
                && nextSit != .menuOCR && nextSit != .cutscene
            let allowsDrivingControl = nextSit.allowsVehicleThrottle || isDrivingTakeover
            let emergencyBrake = allowsDrivingControl
                && (ev.s0State.frontBlockScore > 0.78 || (ev.minTTCSeconds > 0 && ev.minTTCSeconds < 0.75))

            var rawLX: Float = 0
            var rawLY: Float = 0
            var rawRX: Float = 0
            var rawR2: Float = 0
            var rawL2: Float = 0

            var track0Text = "守衛就緒"
            let track1Text = String(format: "S0 %.0fµs [%@]", ev.s0State.extractMicros + ev.s0Output.inferMicros, ev.s0Output.mode)
            let track2Text = track2Fresh
                ? (track2HasDiscreteButtons ? "Jev 並行按鍵融合" : "Jev 同步輔助")
                : "Jev 非同步待命（S0 接手）"
            var winner = "Track 1 (Swift S0)"
            var isFused = false

            if isHumanTakingOver {
                track0Text = "🎮 人類最高優先接管"
                winner = "Track 0 (Human)"
            } else if isQTEActive || ev.isWatchdogActive {
                track0Text = isQTEActive ? "⚡ QTE 反射接管" : "🚨 Watchdog 脫困"
                winner = "Track 0 (Reflex)"
            } else if nextSit == .cutscene {
                track0Text = "🎬 過場靜音歸零"
                winner = "Track 0 (Cutscene Guard)"
            } else if nextSit == .menuOCR {
                // In menus, Track 2 discrete navigation owns control; vehicle triggers forced 0
                rawLX = track2Fresh ? track2LX : 0
                rawLY = track2Fresh ? track2LY : 0
                rawR2 = 0
                rawL2 = 0
                track0Text = "📋 選單禁 R2/L2"
                winner = "Track 2 (Menu OCR)"
            } else if isSwiftS0Primary || !track2Fresh {
                // Track 1 (Pure Swift System 0 @ 60Hz) leads continuous locomotion + camera alignment
                rawLX = ev.s0Output.steer
                rawLY = ev.s0Output.leftY
                rawRX = ev.s0Output.rightX
                rawR2 = ev.s0Output.throttle
                rawL2 = ev.s0Output.brake

                // Instant 60Hz S0 driving takeover when seated (cvMode == "driving" or nextSit == .driving)
                // and Track 2 (Local Jev) is stale/busy with VLM: smooth R2 >= 0.48, GPS/asphalt LX, active RX, 3D braking!
                if isDrivingTakeover {
                    if ev.frontCollisionRisk || ev.s0Output.brake > 0.15 {
                        rawR2 = 0
                        rawL2 = max(ev.s0Output.brake, ev.frontCollisionRisk ? 0.65 : 0.0)
                    } else {
                        let minCruise: Float = (nextSit == .wantedEvasion) ? 0.72 : 0.48
                        rawR2 = max(ev.s0Output.throttle, minCruise)
                        rawL2 = 0
                    }
                    isFused = true
                    winner = track2Fresh ? "Track 1 (Swift S0 主導駕駛)" : "Track 1 (S0 60Hz 駕駛接管，Jev 忙碌)"
                }

                // Parallel Track 2 tactical bias fusion (when fresh & driving, blend 25% tactical steering bias!)
                if track2Fresh && allowsDrivingControl && abs(track2LX) > 0.08 {
                    rawLX = min(1, max(-1, rawLX * 0.75 + track2LX * 0.25))
                    isFused = true
                    winner = "Track 1+2 (S0+Jev 並行融合)"
                } else if track2HasDiscreteButtons {
                    isFused = true
                    winner = "Track 1+2 (S0控車 + Jev按鍵)"
                }
            } else {
                // Track 2 (Local Jev) leads, fused in parallel with Track 1 Swift S0 camera-yaw, lane-keeping & anti-paralysis assist!
                let isActiveDriving = isDrivingTakeover
                let track2ZeroThrottle = track2R2 < 0.06 && track2L2 < 0.06
                let track2Paralyzed = abs(track2LX) < 0.06 && track2ZeroThrottle

                if isActiveDriving && track2Paralyzed {
                    // Track 2 is fresh but output straight/none (action paralysis):
                    // Track 1 (60Hz Swift S0) smoothly provides lane-keeping + cruise throttle (R2 >= 0.48) + camera alignment instead of stalling!
                    rawLX = ev.s0Output.steer
                    rawLY = ev.s0Output.leftY
                    rawRX = abs(track2RX) > 0.05 ? track2RX : ev.s0Output.rightX
                    if ev.frontCollisionRisk || ev.s0Output.brake > 0.15 {
                        rawR2 = 0
                        rawL2 = max(ev.s0Output.brake, ev.frontCollisionRisk ? 0.65 : 0.0)
                    } else {
                        let minCruise: Float = (nextSit == .wantedEvasion) ? 0.72 : 0.48
                        rawR2 = max(ev.s0Output.throttle, minCruise)
                        rawL2 = 0
                    }
                    isFused = true
                    winner = "Track 1+2 (S0防呆巡航接手 + Jev待命)"
                } else if allowsDrivingControl {
                    // Parallel lane-centering, camera alignment & stall-prevention assist from 60Hz Swift S0
                    rawLX = min(1, max(-1, track2LX * 0.78 + ev.s0Output.steer * 0.22))
                    rawLY = track2LY
                    rawRX = abs(track2RX) > 0.05 ? track2RX : ev.s0Output.rightX
                    if isActiveDriving && track2ZeroThrottle {
                        if ev.frontCollisionRisk || ev.s0Output.brake > 0.15 {
                            rawR2 = 0
                            rawL2 = max(ev.s0Output.brake, ev.frontCollisionRisk ? 0.65 : 0.0)
                        } else {
                            // Jev steered without throttle or brake -> add smooth S0 cruise throttle (R2 >= 0.48) so turns never stall
                            let minCruise: Float = (nextSit == .wantedEvasion) ? 0.72 : 0.48
                            rawR2 = max(ev.s0Output.throttle, minCruise)
                            rawL2 = 0
                        }
                    } else {
                        rawR2 = track2R2
                        rawL2 = track2L2
                    }
                    isFused = true
                    winner = "Track 2+1 (Jev + S0車道/鏡頭並行)"
                } else {
                    // On-foot / exploration: if Track 2 (Local Jev) has no forward/back thrust (ly≈0),
                    // let 60Hz Swift S0 seamlessly supply forward walking + camera yaw toward the minimap waypoint (R2=0, L2=0 ALWAYS!).
                    let track2OnFootStalled = abs(track2LY) < 0.08
                    if nextSit == .onFoot && track2OnFootStalled && ev.s0Output.mode != "standby" {
                        rawLX = abs(track2LX) > 0.08 ? min(1, max(-1, track2LX * 0.45 + ev.s0Output.steer * 0.55)) : ev.s0Output.steer
                        rawLY = ev.s0Output.leftY
                        rawRX = abs(track2RX) > 0.05 ? track2RX : ev.s0Output.rightX
                        rawR2 = 0
                        rawL2 = 0
                        isFused = true
                        winner = "Track 1+2 (S0步行導航接管)"
                    } else {
                        rawLX = track2LX
                        rawLY = track2LY
                        rawRX = abs(track2RX) > 0.05 ? track2RX : ev.s0Output.rightX
                        rawR2 = track2R2
                        rawL2 = track2L2
                        winner = "Track 2 (Jev)"
                    }
                }
            }

            // Track 0 Subsumption Safety Overrides (ALWAYS enforced!)
            if emergencyBrake && !isHumanTakingOver && !isQTEActive {
                rawR2 = 0
                rawL2 = max(rawL2, 0.85)
                // Steer toward more open corridor
                let openSteer: Float = (ev.s0State.rightOpen >= ev.s0State.leftOpen) ? 0.65 : -0.65
                rawLX = rawLX * 0.35 + openSteer * 0.65
                track0Text = "🛑 緊急防撞煞車 (Subsumption)"
                winner = "Track 0 (Collision Override)"
            }

            // Hard On-Foot R2/L2 Safety Gate
            if !allowsDrivingControl && nextSit != .combat && !isHumanTakingOver {
                if rawR2 > 0 || rawL2 > 0 {
                    track0Text = "🔒 步行保護攔截 R2/L2"
                }
                rawR2 = 0
                rawL2 = 0
            }

            // 3. Smooth Transition Crossfade (0.20s) + Per-Tick Slew-Rate Limiter
            var finalLX = rawLX
            var finalRX = rawRX
            var finalR2 = rawR2
            let finalLY = rawLY
            let finalL2 = rawL2

            var blendProgress: Float = 1.0
            if blendTicksRemaining > 0 {
                let done = blendTotalTicks - blendTicksRemaining + 1
                let alpha = Float(done) / Float(blendTotalTicks)
                finalLX = blendStartLX * (1.0 - alpha) + rawLX * alpha
                finalRX = blendStartRX * (1.0 - alpha) + rawRX * alpha
                finalR2 = blendStartR2 * (1.0 - alpha) + rawR2 * alpha
                blendProgress = alpha
                blendTicksRemaining -= 1
            } else if !emergencyBrake {
                // Mild per-tick slew-rate limit at 60Hz (max 0.28 delta/tick -> smooth, zero whip)
                let maxSteerDelta: Float = 0.28
                finalLX = prevOutLX + min(maxSteerDelta, max(-maxSteerDelta, rawLX - prevOutLX))
                finalRX = prevOutRX + min(0.22, max(-0.22, rawRX - prevOutRX))
                // Gentle throttle ramp when accelerating (instant release allowed when braking/dropping to 0)
                if rawR2 > prevOutR2 {
                    finalR2 = prevOutR2 + min(0.15, rawR2 - prevOutR2)
                }
            }

            // Final post-crossfade safety clamps:
            // 1. Cutscene / Menu -> strictly zero all sticks & triggers (no crossfade leak into D3!)
            // 2. Non-driving & non-combat -> strictly zero R2/L2 (no crossfade leak into D1/D4!)
            if !isHumanTakingOver && (nextSit == .cutscene || nextSit == .menuOCR) {
                finalLX = 0
                finalRX = 0
                finalR2 = 0
            }
            let clampedLY: Float = (!isHumanTakingOver && (nextSit == .cutscene || nextSit == .menuOCR)) ? 0 : finalLY
            var clampedL2: Float = (!isHumanTakingOver && (nextSit == .cutscene || nextSit == .menuOCR)) ? 0 : finalL2
            if !allowsDrivingControl && nextSit != .combat && !isHumanTakingOver {
                finalR2 = 0
                clampedL2 = 0
            }

            prevOutLX = finalLX
            prevOutLY = clampedLY
            prevOutRX = finalRX
            prevOutR2 = finalR2
            prevOutL2 = clampedL2

            let micros = (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
            let snap = ParallelDecisionSnapshot(
                situation: nextSit,
                utilityScores: scores,
                track0State: track0Text,
                track1State: track1Text,
                track2State: track2Text,
                winnerTrack: winner,
                isParallelFused: isFused,
                blendProgress: blendProgress,
                emergencyBrakeActive: emergencyBrake,
                arbiterMicros: micros,
                transitionCount: totalTransitions
            )
            latestSnapshot = snap
            return (finalLX, clampedLY, finalRX, finalR2, clampedL2, snap, didTransition)
        }
    }

    private func computeUtilityScores(ev: SituationEvidence) -> [String: Float] {
        let vlmDriving = ev.localMetaObservation.contains("駕駛")
            || ev.localMetaObservation.contains("開車")
            || ev.localMetaObservation.contains("車道")
        let vlmCombat = ev.localMetaObservation.contains("戰鬥")
            || ev.localMetaObservation.contains("射擊")
            || ev.localMetaObservation.contains("槍")

        // Driving utility
        let strongVehicleCue = ev.hasPlayerVehicle || ev.aneCVMode == "driving"
        let clearOnFootEvidence = !ev.hasPlayerVehicle && ev.characterDetected
        var uDriving: Float = 0.0
        if ev.hasPlayerVehicle { uDriving += 0.48 }
        if ev.aneCVMode == "driving" { uDriving += 0.35 }
        if ev.s0Output.mode == "driving" {
            uDriving += (clearOnFootEvidence ? 0.12 : 0.30) * ev.s0Output.modeConfidence
        }
        if ev.s0State.hasActiveRoute {
            uDriving += strongVehicleCue ? 0.18 : 0.06
        }
        if ev.cachedVisionScene == "driving" || ev.jevActivity == "driving_cruising" {
            uDriving += strongVehicleCue ? 0.22 : 0.08
        }
        if vlmDriving {
            uDriving += strongVehicleCue ? 0.22 : 0.08
        }
        // Never allow weak driving cues to override onFoot when no player vehicle is present and a character is detected
        if clearOnFootEvidence && ev.aneCVMode != "driving" {
            uDriving = min(uDriving * 0.35, 0.34)
        }
        uDriving = min(1.0, uDriving)

        // Wanted Evasion utility
        var uWanted: Float = 0.0
        if ev.wantedStars >= 1 { uWanted += 0.72 + Float(min(ev.wantedStars, 5)) * 0.05 }
        if ev.s0State.wantedAlert { uWanted += 0.30 }
        if ev.jevActivity == "fleeing_pursuit" { uWanted += 0.25 }
        uWanted = min(1.0, uWanted)

        // Combat utility
        var uCombat: Float = 0.0
        if ev.gunshotDetected { uCombat += 0.55 }
        if ev.edgeThreat != "none" { uCombat += 0.30 }
        if ev.hpPct > 0 && ev.hpPct < 45 { uCombat += 0.25 }
        if ev.s0Output.mode == "combat" { uCombat += 0.35 * ev.s0Output.modeConfidence }
        if ev.cachedVisionScene == "combat" || ev.jevActivity == "combat_engagement" || vlmCombat { uCombat += 0.35 }
        uCombat = min(1.0, uCombat)

        // Stuck recovery utility
        var uStuck: Float = 0.0
        if ev.isWatchdogActive { uStuck = 0.98 }
        else if ev.s0State.stuckSeconds >= 1.8 && ev.s0State.motionEnergy < 0.014 && uDriving >= 0.45 {
            uStuck = 0.88
        }

        // Menu OCR utility
        var uMenu: Float = 0.0
        if ev.ocrTextCount >= 4 && (ev.cachedVisionScene == "menu" || ev.aneCVMode == "menu_or_cutscene") {
            uMenu = 0.90
        } else if ev.cachedVisionScene == "menu" {
            uMenu = 0.65
        }

        // Cutscene utility: do NOT let GTA 6 Idle Cinematic Camera (world/character visible, no VLM cutscene/dialogue cue)
        // hijack the parallel arbiter into zeroing all sticks!
        let vlmCutscene = ev.localMetaObservation.contains("過場")
            || ev.localMetaObservation.contains("動畫")
            || ev.localMetaObservation.contains("對話")
            || ev.localMetaObservation.contains("字幕")
        let worldVisibleInLetterbox = ev.characterDetected || ev.hasPlayerVehicle || (!ev.localMetaObservation.isEmpty && !vlmCutscene)
        let uCutscene: Float = (ev.aneCVMode == "menu_or_cutscene" && ev.ocrTextCount < 3 && (vlmCutscene || !worldVisibleInLetterbox)) ? 0.82 : 0.08

        // On-foot utility
        var uOnFoot: Float = 0.32
        if ev.aneCVMode == "on_foot" { uOnFoot += 0.30 }
        if clearOnFootEvidence {
            uOnFoot += (ev.characterBoxH >= 0.24 ? 0.32 : 0.20)
        }
        if ev.s0Output.mode == "on_foot" { uOnFoot += 0.20 * ev.s0Output.modeConfidence }
        if uDriving > 0.65 && !clearOnFootEvidence { uOnFoot *= 0.45 }
        uOnFoot = min(1.0, uOnFoot)

        return [
            ParallelSituation.driving.rawValue: uDriving,
            ParallelSituation.wantedEvasion.rawValue: uWanted,
            ParallelSituation.combat.rawValue: uCombat,
            ParallelSituation.onFoot.rawValue: uOnFoot,
            ParallelSituation.menuOCR.rawValue: uMenu,
            ParallelSituation.cutscene.rawValue: uCutscene,
            ParallelSituation.stuckRecovery.rawValue: uStuck,
        ]
    }

    private func updateSituationWithHysteresis(
        scores: [String: Float],
        ev: SituationEvidence,
        now: TimeInterval
    ) -> (ParallelSituation, Bool) {
        // Respect explicit user branch lock
        if ev.lockedBranchID == "driving" { return transitionIfNeeded(to: .driving, score: 1.0, reason: "使用者鎖定駕駛", now: now) }
        if ev.lockedBranchID == "combat" { return transitionIfNeeded(to: .combat, score: 1.0, reason: "使用者鎖定戰鬥", now: now) }
        if ev.lockedBranchID == "on_foot_cv" { return transitionIfNeeded(to: .onFoot, score: 1.0, reason: "使用者鎖定步行", now: now) }
        if ev.lockedBranchID == "wanted_evasion" { return transitionIfNeeded(to: .wantedEvasion, score: 1.0, reason: "使用者鎖定警星逃逸", now: now) }
        if ev.lockedBranchID == "menu_ocr" { return transitionIfNeeded(to: .menuOCR, score: 1.0, reason: "使用者鎖定選單", now: now) }

        var bestSit = currentSituation
        var bestScore: Float = scores[currentSituation.rawValue] ?? 0
        for sit in ParallelSituation.allCases {
            let s = scores[sit.rawValue] ?? 0
            if s > bestScore {
                bestScore = s
                bestSit = sit
            }
        }

        if bestSit == currentSituation {
            candidateSituation = nil
            candidateSince = 0
            return (currentSituation, false)
        }

        let currentScore = scores[currentSituation.rawValue] ?? 0
        let margin = bestScore - currentScore

        // Asymmetric hysteresis + minimum dwell anti-jitter:
        // - Urgent enter (wanted / combat): fast 0.15s dwell, low margin (+0.08)
        // - Stuck recovery: 0.25s dwell + 0.85s min stay to eliminate <=1s ping-pong
        // - Calm transitions: >= 0.85s dwell & >= 1.05s min stay in current state (driving -> onFoot: 1.80s)
        let staySeconds = max(0, now - enteredCurrentAt)
        let minStayRequired: Double
        if bestSit == .wantedEvasion || bestSit == .combat {
            minStayRequired = 0.20
        } else if bestSit == .stuckRecovery {
            minStayRequired = 0.85
        } else {
            minStayRequired = 1.05
        }
        guard staySeconds >= minStayRequired else {
            candidateSituation = nil
            candidateSince = 0
            return (currentSituation, false)
        }

        let requiredMargin: Float = bestSit.isUrgent ? 0.08 : 0.16
        let requiredDwell: Double
        if bestSit == .stuckRecovery {
            requiredDwell = 0.25
        } else if bestSit.isUrgent {
            requiredDwell = 0.15
        } else if currentSituation == .driving && bestSit == .onFoot {
            requiredDwell = 1.80
        } else if currentSituation.isUrgent && !bestSit.isUrgent {
            requiredDwell = 1.50
        } else if bestSit == .driving && ev.aneCVMode == "driving" {
            requiredDwell = 0.35
        } else {
            requiredDwell = 0.85
        }

        guard margin >= requiredMargin else {
            candidateSituation = nil
            candidateSince = 0
            return (currentSituation, false)
        }

        if candidateSituation != bestSit {
            candidateSituation = bestSit
            candidateSince = now
        }
        if (now - candidateSince) >= requiredDwell {
            let reason = String(format: "效用勝出 +%.2f (%.2f→%.2f, 持續%.1fs)", margin, currentScore, bestScore, now - candidateSince)
            return transitionIfNeeded(to: bestSit, score: bestScore, reason: reason, now: now)
        }
        return (currentSituation, false)
    }

    private func transitionIfNeeded(
        to target: ParallelSituation,
        score: Float,
        reason: String,
        now: TimeInterval
    ) -> (ParallelSituation, Bool) {
        guard target != currentSituation else { return (currentSituation, false) }
        let dwell = max(0, now - enteredCurrentAt)
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        let evt = SituationTransitionEvent(
            timestamp: df.string(from: Date()),
            from: currentSituation,
            to: target,
            reason: reason,
            utilityScore: score,
            dwellSeconds: dwell
        )
        currentSituation = target
        candidateSituation = nil
        candidateSince = 0
        enteredCurrentAt = now
        totalTransitions += 1
        recentTransitions.insert(evt, at: 0)
        if recentTransitions.count > 40 {
            recentTransitions.removeLast(recentTransitions.count - 40)
        }
        return (currentSituation, true)
    }
}
