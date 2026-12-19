import Foundation

/// Consolidated 60 Hz CPU S0 + FSM Controller.
/// Unifies fragmented on-foot mobility, wanted red/blue radar evasion, hostile-NPC/gunfire survival sprint,
/// spin-in-place detection & breakout, climb-or-detour obstacle escape, and minimap-road + Depth3D safe driving
/// into ONE deterministic, non-blocking state machine with ZERO accidental weapon drawing.
public final class UnifiedS0FSMController {

    public enum ObstaclePhase: String, Sendable {
        case clear = "clear"
        case tryClimb = "try_climb"
        case verifyClimb = "verify_climb"
        case detour = "detour"
        case breakSpin = "break_spin"
        case kTurnReverse = "k_turn_reverse"
    }

    public struct Input: Sendable {
        public let nowTs: TimeInterval
        public let dt: Double
        public let fsm: String                  // "on_foot" | "driving" | "wanted_evasion" | "interact_qte" | "menu_cutscene" | "combat"
        public let microGoalID: String
        public let isDrivingConfirmed: Bool
        public let wantedStars: Int
        public let policeAlert: Bool
        public let policeZoneRatio: Double
        public let policeCentroidX: Double
        public let policeCentroidY: Double
        public let policeEscapeSteerX: Double
        public let depthOpenL: Double           // 0.0 (blocked) .. 1.0 (open)
        public let depthOpenC: Double
        public let depthOpenR: Double
        public let gpsDetected: Bool
        public let gpsNearOffset: Double
        public let gpsFarOffset: Double
        public let pixelDiff: Double
        public let frontCollisionRisk: Bool
        // Survival / NPC attack signals
        public let damageVignette: Double
        public let edgeThreat: String
        public let gunshotDetected: Bool
        public let healthDropped: Bool
        // Calibrated Minimap Road & Top Compass + Spin-in-Place visual descriptors
        public let minimapRoadLeft: Double
        public let minimapRoadCenter: Double
        public let minimapRoadRight: Double
        public let minimapRoadSteerX: Double
        public let compassYawDelta: Double
        public let lateralFlow: Double
        public let prevCmdLX: Double
        public let prevCmdLY: Double
        public let prevCmdRX: Double
        public let boardingInProgress: Bool
        public let lumaDescriptor: [UInt8]
        public let minimapPatch: [UInt8]
        // Cardinal Compass Heading Tracking ("N" | "E" | "S" | "W" | "")
        public let targetCardinal: String
        public let compassCardinal: String
        public let compassCardinalX: Double
        public let nearReachableCar: Bool
        public let gpsBurnoutStall: Bool
        public let turnBannerSteer: Double
        public let turnBannerFeet: Double
        public let gpsDistanceMeters: Double?

        public init(
            nowTs: TimeInterval,
            dt: Double,
            fsm: String,
            microGoalID: String,
            isDrivingConfirmed: Bool,
            wantedStars: Int,
            policeAlert: Bool,
            policeZoneRatio: Double,
            policeCentroidX: Double,
            policeCentroidY: Double,
            policeEscapeSteerX: Double,
            depthOpenL: Double,
            depthOpenC: Double,
            depthOpenR: Double,
            gpsDetected: Bool,
            gpsNearOffset: Double,
            gpsFarOffset: Double,
            pixelDiff: Double,
            frontCollisionRisk: Bool,
            damageVignette: Double = 0.0,
            edgeThreat: String = "none",
            gunshotDetected: Bool = false,
            healthDropped: Bool = false,
            minimapRoadLeft: Double = 0.33,
            minimapRoadCenter: Double = 0.33,
            minimapRoadRight: Double = 0.33,
            minimapRoadSteerX: Double = 0.0,
            compassYawDelta: Double = 0.0,
            lateralFlow: Double = 0.0,
            prevCmdLX: Double = 0.0,
            prevCmdLY: Double = -0.85,
            prevCmdRX: Double = 0.0,
            boardingInProgress: Bool = false,
            lumaDescriptor: [UInt8] = [],
            minimapPatch: [UInt8] = [],
            targetCardinal: String = "",
            compassCardinal: String = "",
            compassCardinalX: Double = 0.5,
            nearReachableCar: Bool = false,
            gpsBurnoutStall: Bool = false,
            turnBannerSteer: Double = 0.0,
            turnBannerFeet: Double = 9999.0,
            gpsDistanceMeters: Double? = nil
        ) {
            self.nowTs = nowTs
            self.dt = dt
            self.fsm = fsm
            self.microGoalID = microGoalID
            self.isDrivingConfirmed = isDrivingConfirmed
            self.wantedStars = wantedStars
            self.policeAlert = policeAlert
            self.policeZoneRatio = policeZoneRatio
            self.policeCentroidX = policeCentroidX
            self.policeCentroidY = policeCentroidY
            self.policeEscapeSteerX = policeEscapeSteerX
            self.depthOpenL = depthOpenL
            self.depthOpenC = depthOpenC
            self.depthOpenR = depthOpenR
            self.gpsDetected = gpsDetected
            self.gpsNearOffset = gpsNearOffset
            self.gpsFarOffset = gpsFarOffset
            self.pixelDiff = pixelDiff
            self.frontCollisionRisk = frontCollisionRisk
            self.damageVignette = damageVignette
            self.edgeThreat = edgeThreat
            self.gunshotDetected = gunshotDetected
            self.healthDropped = healthDropped
            self.minimapRoadLeft = minimapRoadLeft
            self.minimapRoadCenter = minimapRoadCenter
            self.minimapRoadRight = minimapRoadRight
            self.minimapRoadSteerX = minimapRoadSteerX
            self.compassYawDelta = compassYawDelta
            self.lateralFlow = lateralFlow
            self.prevCmdLX = prevCmdLX
            self.prevCmdLY = prevCmdLY
            self.prevCmdRX = prevCmdRX
            self.boardingInProgress = boardingInProgress
            self.lumaDescriptor = lumaDescriptor
            self.minimapPatch = minimapPatch
            self.targetCardinal = targetCardinal
            self.compassCardinal = compassCardinal
            self.compassCardinalX = compassCardinalX
            self.nearReachableCar = nearReachableCar
            self.gpsBurnoutStall = gpsBurnoutStall
            self.turnBannerSteer = turnBannerSteer
            self.turnBannerFeet = turnBannerFeet
            self.gpsDistanceMeters = gpsDistanceMeters
        }
    }

    public struct Output: Sendable {
        public let lx: Int16
        public let ly: Int16
        public let rx: Int16
        public let ry: Int16
        public let r2: UInt8
        public let l2: UInt8
        public let tapSquare: Bool      // Climb / vault attempt (□)
        public let holdCross: Bool      // Sprint while escaping (×)
        public let tapTriangle: Bool    // Abandon wedged / flipped vehicle (△)
        public let obstaclePhase: ObstaclePhase
        public let statusZh: String
        public let tookControl: Bool    // True when UnifiedS0FSM actively drives output
        public let spinScore: Double
        public let spinStatusZh: String
        public let spinDetectedThisTick: Bool

        public init(
            lx: Int16,
            ly: Int16,
            rx: Int16,
            ry: Int16,
            r2: UInt8,
            l2: UInt8,
            tapSquare: Bool,
            holdCross: Bool,
            tapTriangle: Bool = false,
            obstaclePhase: ObstaclePhase,
            statusZh: String,
            tookControl: Bool,
            spinScore: Double,
            spinStatusZh: String,
            spinDetectedThisTick: Bool
        ) {
            self.lx = lx
            self.ly = ly
            self.rx = rx
            self.ry = ry
            self.r2 = r2
            self.l2 = l2
            self.tapSquare = tapSquare
            self.holdCross = holdCross
            self.tapTriangle = tapTriangle
            self.obstaclePhase = obstaclePhase
            self.statusZh = statusZh
            self.tookControl = tookControl
            self.spinScore = spinScore
            self.spinStatusZh = spinStatusZh
            self.spinDetectedThisTick = spinDetectedThisTick
        }
    }

    // Internal sticky states (60 Hz CPU, <0.1ms)
    public private(set) var obstaclePhase: ObstaclePhase = .clear
    public private(set) var spinBreakCount: Int = 0
    public let spinDetector = SpinInPlaceDetector()
    private var phaseStartedAt: TimeInterval = 0
    private var stuckAccumSec: Double = 0
    private var driveStuckAccumSec: Double = 0
    private var consecutiveKTurns: Int = 0
    private var kTurnPeakDiff: Double = 0
    private var kTurnDir: Double = 1.0               // +1 = reverse wheels RIGHT (nose swings LEFT), -1 = reverse wheels LEFT (nose swings RIGHT)
    private var drivingJustEnteredUntil: TimeInterval = 0
    private var wasDrivingPrevTick: Bool = false
    private var drivingClearMotionAcc: Double = 0
    private var climbCooldownUntil: TimeInterval = 0
    private var survivalThreatUntil: TimeInterval = 0
    private var survivalThreatDirX: Double = 0.0   // +1 flee right, -1 flee left
    private var detourSide: Double = 1.0           // -1.0 = left, +1.0 = right
    private var breakSpinSteerDir: Double = 0.0
    private var consecutiveDetours: Int = 0
    private var sprintPulseCounter: Int = 0
    private var smoothedSteer: Double = 0.0

    public init() {}

    public func reset() {
        obstaclePhase = .clear
        phaseStartedAt = 0
        stuckAccumSec = 0
        driveStuckAccumSec = 0
        consecutiveKTurns = 0
        kTurnPeakDiff = 0
        kTurnDir = 1.0
        drivingJustEnteredUntil = 0
        wasDrivingPrevTick = false
        drivingClearMotionAcc = 0
        climbCooldownUntil = 0
        survivalThreatUntil = 0
        survivalThreatDirX = 0.0
        detourSide = 1.0
        breakSpinSteerDir = 0.0
        consecutiveDetours = 0
        sprintPulseCounter = 0
        smoothedSteer = 0.0
        spinDetector.reset()
    }

    /// Unified 60 Hz step combining:
    /// 1. Spin-in-Place Detection & 2.2s Breakout (`.breakSpin`) — stops circling/oscillating dead in its tracks!
    /// 2. Survival & Wanted Evasion (police red/blue cones + hostile NPC damage/gunfire -> sprint/drive away + zero gun draw!)
    /// 3. On-Foot Obstacle Climb-or-Detour (try □ vault once -> if unclimbable, sidestep detour!)
    /// 4. Safe Road-Following Driving (GPS + Minimap Road + Depth3D + wall K-turn!)
    /// Never emits L1/R1/weapon buttons!
    public func step(_ input: Input) -> Output {
        let dt = max(0.005, min(0.10, input.dt))
        let hasGPSMission = input.gpsDetected || (input.gpsDistanceMeters ?? 9999.0) < 9000.0

        if input.fsm == "interact_qte" || input.fsm == "menu_cutscene" {
            reset()
            return Output(
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                tapSquare: false, holdCross: false,
                obstaclePhase: .clear, statusZh: "", tookControl: false,
                spinScore: 0, spinStatusZh: "⏸ 暫停（QTE/選單）", spinDetectedThisTick: false
            )
        }

        // --- 0. MULTI-SIGNAL SPIN-IN-PLACE DETECTOR ---
        // Pause spin detection during active △ car-boarding/window-smash so passing traffic NEVER yanks player away from the car door!
        let spinEval: SpinInPlaceDetector.Evaluation
        if input.boardingInProgress {
            spinEval = SpinInPlaceDetector.Evaluation(
                isSpinning: false, spinScore: 0,
                loopClosureSimilarity: 0, loopClosureAgeSec: 0,
                cumulativeYaw: 0, oscillationFlips: 0, minimapDrift: 1.0,
                dominantSpinDir: 0, reasonZh: "🚗 上車動畫保護中（暫停打轉判定）"
            )
        } else {
            spinEval = spinDetector.update(SpinInPlaceDetector.Sample(
                nowTs: input.nowTs,
                pixelDiff: input.pixelDiff,
                lateralFlow: input.lateralFlow,
                compassYawDelta: input.compassYawDelta,
                cmdLX: input.prevCmdLX,
                cmdRX: input.prevCmdRX,
                lumaDescriptor: input.lumaDescriptor,
                minimapPatch: input.minimapPatch
            ))
        }
        var spinTriggeredNow = false
        if spinEval.isSpinning && obstaclePhase != .breakSpin && !(obstaclePhase == .kTurnReverse && hasGPSMission) {
            spinTriggeredNow = true
            spinBreakCount += 1
            obstaclePhase = .breakSpin
            phaseStartedAt = input.nowTs
            // Choose clearest lane biased AWAY from dominantSpinDir so we never re-enter the same circle!
            let openDiff = (input.depthOpenR - input.depthOpenL) + input.minimapRoadSteerX * 0.4
            if abs(spinEval.dominantSpinDir) > 0.2 {
                // Turn opposite to spin direction if that side has room, else toward wider open side
                let opp = -spinEval.dominantSpinDir
                let oppOpen = opp < 0 ? input.depthOpenL : input.depthOpenR
                breakSpinSteerDir = (oppOpen >= 0.28) ? opp : (openDiff >= 0 ? 1.0 : -1.0)
            } else {
                breakSpinSteerDir = (input.depthOpenC >= 0.50) ? 0.0 : (openDiff >= 0 ? 1.0 : -1.0)
            }
            spinDetector.startCooldown(until: input.nowTs + 5.5)
        }

        // Execute `.breakSpin` recovery (2.2s committed straight breakout, zero R-stick spin!)
        if obstaclePhase == .breakSpin {
            let el = input.nowTs - phaseStartedAt
            if el >= 2.20 {
                obstaclePhase = .clear
            }
            if input.isDrivingConfirmed {
                let steerCmd: Int16
                if el < 0.55 {
                    steerCmd = Int16((breakSpinSteerDir * 20000.0).rounded())
                } else if input.gpsDetected {
                    steerCmd = Int16((max(-0.75, min(0.75, input.gpsNearOffset)) * 22000.0).rounded())
                } else if hasGPSMission {
                    steerCmd = Int16((max(-0.65, min(0.65, input.minimapRoadSteerX)) * 20000.0).rounded())
                } else {
                    steerCmd = 0
                }
                let brakeNow = (input.depthOpenC < 0.16 || input.frontCollisionRisk)
                let breakR2: UInt8 = brakeNow ? 0 : (hasGPSMission ? 135 : 185)
                return Output(
                    lx: steerCmd, ly: 0, rx: 0, ry: 0,
                    r2: breakR2, l2: brakeNow ? 190 : 0,
                    tapSquare: false, holdCross: false,
                    obstaclePhase: .breakSpin,
                    statusZh: "🌀 駕車原地打轉突圍（鎖定直線脫離・剩餘 \(String(format: "%.1fs", max(0, 2.2 - el)))）",
                    tookControl: true,
                    spinScore: max(spinEval.spinScore, 0.85),
                    spinStatusZh: spinEval.reasonZh,
                    spinDetectedThisTick: spinTriggeredNow
                )
            } else {
                // Phase 1 (0..0.45s): orient cleanly toward clearest corridor;
                // Phase 2 (0.45..2.2s): Depth3D-guided breakout — NEVER sprint blindly into a wall!
                let lxCmd: Int16
                let rxCmd: Int16
                if el < 0.45 {
                    lxCmd = Int16((breakSpinSteerDir * 24000.0).rounded())
                    rxCmd = Int16((breakSpinSteerDir * 16000.0).rounded())
                } else if input.depthOpenC < 0.38 {
                    let avoidDir: Double = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
                    lxCmd = Int16((avoidDir * 26000.0).rounded())
                    rxCmd = Int16((avoidDir * 18000.0).rounded())
                } else {
                    lxCmd = 0
                    rxCmd = 0
                }
                return Output(
                    lx: lxCmd, ly: -31000, rx: rxCmd, ry: 0,
                    r2: 0, l2: 0,
                    tapSquare: false, holdCross: true,
                    obstaclePhase: .breakSpin,
                    statusZh: "🌀 偵測原地打轉 → Depth3D 避牆直線突圍（前開=\(Int(input.depthOpenC * 100))%・剩餘 \(String(format: "%.1fs", max(0, 2.2 - el)))）",
                    tookControl: true,
                    spinScore: max(spinEval.spinScore, 0.85),
                    spinStatusZh: spinEval.reasonZh,
                    spinDetectedThisTick: spinTriggeredNow
                )
            }
        }

        // --- 1. SURVIVAL & WANTED THREAT DETECTION (Police + Hostile NPC Attack / Gunfire!) ---
        let npcAttackNow = input.damageVignette >= 0.12
            || input.healthDropped
            || input.gunshotDetected
            || (input.edgeThreat != "none" && input.edgeThreat != "police_edge")
        if npcAttackNow {
            survivalThreatUntil = max(survivalThreatUntil, input.nowTs + 5.0)
            switch input.edgeThreat {
            case "left": survivalThreatDirX = 0.85
            case "right": survivalThreatDirX = -0.85
            default: survivalThreatDirX = (input.depthOpenR >= input.depthOpenL) ? 0.45 : -0.45
            }
        }
        // Require live police evidence (wantedStars >= 1 or radar policeZoneRatio >= 2%) so a stale
        // committedMacroState.fsm == "wanted_evasion" at 0★/0% NEVER hijacks on-foot car stealing!
        let hasLivePoliceEvidence = (input.wantedStars >= 1) || (input.policeZoneRatio >= 0.02)
        let isWanted = (input.wantedStars >= 1)
            || (input.policeAlert && input.policeZoneRatio >= 0.03)
            || (input.fsm == "wanted_evasion" && hasLivePoliceEvidence)
        let isHostileSurvival = (input.nowTs < survivalThreatUntil)
        let isEscaping = isWanted || isHostileSurvival

        // --- BRANCH A: DRIVING (Wanted Escape OR Safe Minimap-Road + Depth3D Driving!) ---
        if input.isDrivingConfirmed {
            if !wasDrivingPrevTick {
                wasDrivingPrevTick = true
                // Gentle 2.0s chase-camera alignment window after entering/starting a car so an off-axis nose straightens smoothly!
                drivingJustEnteredUntil = input.nowTs + 2.0
            }
            let burnoutStallOnMinimap = (!input.minimapPatch.isEmpty && spinEval.minimapDrift < 0.042) || input.gpsBurnoutStall
            // Reset consecutive K-turn counter once vehicle sustains real forward/driving movement for >= 1.0s (NOT spinning tires against a wall!)
            if input.pixelDiff >= 0.014 && !burnoutStallOnMinimap && obstaclePhase != .kTurnReverse {
                drivingClearMotionAcc += dt
                if drivingClearMotionAcc >= 1.0 {
                    consecutiveKTurns = 0
                }
            } else if input.pixelDiff < 0.008 || burnoutStallOnMinimap {
                drivingClearMotionAcc = 0
            }

            // 2-Phase Committed K-Turn:
            //   Phase 1 (0.00..2.10s): Full reverse (L2=235) with wheel lock `kTurnDir` to clear nose-in parking stalls & walls!
            //   Phase 2: With GPS -> brief 0.60s GPS-aligned rollout (2.10..2.70s) so we rejoin the street instead of crossing into the opposite wall;
            //            Without GPS -> standard 1.20s opposite-lock rollout (2.10..3.30s).
            //   ALWAYS cool down SpinInPlaceDetector for 8.0s after K-Turn so camera swing NEVER triggers a false `breakSpin` straight into buildings!
            if obstaclePhase == .kTurnReverse {
                let el = input.nowTs - phaseStartedAt
                let phase2EndSec: Double = input.gpsDetected ? 2.70 : 3.30
                if input.pixelDiff > kTurnPeakDiff { kTurnPeakDiff = input.pixelDiff }
                if el >= phase2EndSec {
                    obstaclePhase = .clear
                    driveStuckAccumSec = 0
                    drivingJustEnteredUntil = input.nowTs + 1.5
                    if hasGPSMission {
                        spinDetector.startCooldown(until: input.nowTs + 8.0)
                    }
                    // Only reset K-turn counter if the car genuinely moved on the world/minimap (NOT wheelspin smoke against a wall!)
                    if kTurnPeakDiff >= 0.016 && !burnoutStallOnMinimap {
                        consecutiveKTurns = 0
                    }
                    kTurnPeakDiff = 0
                }
                if el < 2.10 {
                    let revSteer: Int16 = Int16((kTurnDir * 30000.0).rounded())
                    return Output(
                        lx: revSteer, ly: 0, rx: 0, ry: 0,
                        r2: 0, l2: 235,
                        tapSquare: false, holdCross: false,
                        obstaclePhase: .kTurnReverse,
                        statusZh: "🚗 K-Turn 階段1倒車甩頭（第 \(consecutiveKTurns) 次・\(String(format: "%.1f", el))/2.1s）",
                        tookControl: true,
                        spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                    )
                } else {
                    let fwdSteer: Int16 = input.gpsDetected
                        ? Int16((max(-0.80, min(0.80, input.gpsNearOffset)) * 22000.0).rounded())
                        : Int16((-kTurnDir * 28000.0).rounded())
                    return Output(
                        lx: fwdSteer, ly: 0, rx: 0, ry: 0,
                        r2: 155, l2: 0,
                        tapSquare: false, holdCross: false,
                        obstaclePhase: .kTurnReverse,
                        statusZh: "🚗 K-Turn 階段2\(input.gpsDetected ? "對齊GPS" : "反打前駛對齊鏡頭")（第 \(consecutiveKTurns) 次・\(String(format: "%.1f", el))/\(String(format: "%.1f", phase2EndSec))s）",
                        tookControl: true,
                        spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                    )
                }
            }

            if !input.boardingInProgress && (input.depthOpenC < 0.18 || input.frontCollisionRisk || input.pixelDiff < 0.009 || burnoutStallOnMinimap) {
                driveStuckAccumSec += dt
            } else {
                driveStuckAccumSec = max(0, driveStuckAccumSec - dt * 2.0)
            }
            if driveStuckAccumSec >= 1.15 || (input.depthOpenC < 0.15 && input.frontCollisionRisk) {
                consecutiveKTurns += 1
                driveStuckAccumSec = 0
                kTurnPeakDiff = 0
                if consecutiveKTurns >= 3 && (input.pixelDiff < 0.020 || burnoutStallOnMinimap) {
                    // Car is physically wedged, flipped, or high-centered after 3 failed K-turns -> abandon via △!
                    consecutiveKTurns = 0
                    drivingClearMotionAcc = 0
                    obstaclePhase = .clear
                    return Output(
                        lx: 0, ly: 0, rx: 0, ry: 0,
                        r2: 0, l2: 0,
                        tapSquare: false, holdCross: false, tapTriangle: true,
                        obstaclePhase: .clear,
                        statusZh: "🚨 車輛連卡 3 次 K-Turn（翻覆/卡死）→ 自動按 △ 下車換車",
                        tookControl: true,
                        spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                    )
                }
                // Pick reverse wheel lock: to swing nose toward the MORE OPEN side, turn wheels OPPOSITE while reversing;
                // on a repeat K-turn, alternate kTurnDir so we never repeat the exact same wedged arc!
                if consecutiveKTurns == 1 {
                    kTurnDir = (input.depthOpenR >= input.depthOpenL) ? -1.0 : 1.0
                } else {
                    kTurnDir = -kTurnDir
                }
                obstaclePhase = .kTurnReverse
                phaseStartedAt = input.nowTs
                let revSteer: Int16 = Int16((kTurnDir * 30000.0).rounded())
                return Output(
                    lx: revSteer, ly: 0, rx: 0, ry: 0,
                    r2: 0, l2: 235,
                    tapSquare: false, holdCross: false,
                    obstaclePhase: .kTurnReverse,
                    statusZh: "🚗 前方封死 → 啟動兩段式 K-Turn 倒車脫困（第 \(consecutiveKTurns)/3 次）",
                    tookControl: true,
                    spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                )
            }

            let depthBias = max(-1.0, min(1.0, (input.depthOpenR - input.depthOpenL) * 1.40))
            let targetSteer: Double
            // Fuse 62% near GPS lane error + 38% far GPS lookahead (2s early corner anticipation before T-intersections & medians!)
            let gpsLookahead = max(-1.0, min(1.0, input.gpsNearOffset * 0.62 + input.gpsFarOffset * 0.38))
            let hasActiveTurnBanner = abs(input.turnBannerSteer) >= 0.40 && input.turnBannerFeet <= 95.0
            let hasPreTurnBanner = abs(input.turnBannerSteer) >= 0.40 && input.turnBannerFeet > 95.0 && input.turnBannerFeet <= 220.0
            let sharpGPSTurn = hasActiveTurnBanner || (input.gpsDetected && (abs(input.gpsNearOffset) > 0.45 || abs(input.gpsFarOffset) > 0.55))
            let veryTightTurn = (hasActiveTurnBanner && input.turnBannerFeet <= 45.0) || (input.gpsDetected && abs(input.gpsNearOffset) > 0.65)
            let arrivingAtDropOff = !isEscaping && (input.gpsDistanceMeters ?? 9999.0) <= 32.0
            if hasActiveTurnBanner {
                // GTA 6's native HUD turn-by-turn banner ("左轉 40 英尺" / "右轉 18 英尺") is zero-noise ground truth!
                // If turning directly into a parked van/wall on that side (<30% side openness), clear the obstacle first!
                let turnSideBlocked = (input.turnBannerSteer < -0.35 && input.depthOpenL < 0.30)
                    || (input.turnBannerSteer > 0.35 && input.depthOpenR < 0.30)
                let gpsAssist = input.gpsDetected ? (gpsLookahead * 0.15) : 0.0
                if turnSideBlocked {
                    targetSteer = max(-1.0, min(1.0, input.turnBannerSteer * 0.22 + gpsAssist + depthBias * 0.58))
                } else {
                    targetSteer = max(-1.0, min(1.0, input.turnBannerSteer * 0.72 + gpsAssist + depthBias * 0.18))
                }
            } else if hasPreTurnBanner {
                // Pre-align into the turning lane 2 seconds BEFORE the intersection!
                let gpsBase = input.gpsDetected ? gpsLookahead : input.minimapRoadSteerX
                targetSteer = max(-1.0, min(1.0, input.turnBannerSteer * 0.42 + gpsBase * 0.42 + depthBias * 0.16))
            } else if isWanted && input.gpsDetected {
                // Bright teal-green GPS route shines through GTA 6's red/blue minimap flashes (even when grey roads are hidden!).
                // Follow the GPS road geometry first so police escapes actually carve 90° turns instead of flying off T-intersections into walls!
                let rawEsc = (input.policeZoneRatio >= 0.025 && abs(input.policeEscapeSteerX) > 0.05) ? input.policeEscapeSteerX : 0.0
                targetSteer = max(-1.0, min(1.0, gpsLookahead * 0.68 + rawEsc * 0.14 + depthBias * 0.18))
            } else if isWanted && input.policeZoneRatio >= 0.025 {
                // No GPS route: keep the car ON the road while escaping police cones
                let rawEsc = abs(input.policeEscapeSteerX) > 0.05 ? input.policeEscapeSteerX : (depthBias >= 0 ? 0.70 : -0.70)
                targetSteer = max(-1.0, min(1.0, input.minimapRoadSteerX * 0.45 + rawEsc * 0.30 + depthBias * 0.25))
            } else if input.gpsDetected {
                // Fuse 68% GPS lookahead (near+far) + 16% Minimap Road + 16% Depth3D obstacle avoidance for crisp city/highway turns
                targetSteer = max(-1.0, min(1.0, gpsLookahead * 0.68 + input.minimapRoadSteerX * 0.16 + depthBias * 0.16))
            } else {
                // No GPS route: follow calibrated bottom-left Minimap Road + Depth3D openness!
                targetSteer = max(-1.0, min(1.0, input.minimapRoadSteerX * 0.50 + depthBias * 0.50))
            }
            let steerAlpha = hasActiveTurnBanner ? 0.58 : (sharpGPSTurn ? 0.48 : 0.24)
            smoothedSteer = smoothedSteer * (1.0 - steerAlpha) + targetSteer * steerAlpha
            let steerInt = Int16(max(-31000, min(31000, Int((smoothedSteer * 30000.0).rounded()))))

            if input.depthOpenC < 0.16 {
                // Hard emergency brake on imminent collision (<16% center openness)
                let revSteer: Int16 = (input.depthOpenR >= input.depthOpenL) ? -28000 : 28000
                return Output(
                    lx: isWanted ? revSteer : steerInt, ly: 0, rx: 0, ry: 0,
                    r2: 0, l2: 225,
                    tapSquare: false, holdCross: false,
                    obstaclePhase: .detour,
                    statusZh: isEscaping ? "🚨 駕車逃逸遇障急煞轉向（前開=\(Int(input.depthOpenC * 100))%）" : "🚗 駕車緊急防撞急煞（前開=\(Int(input.depthOpenC * 100))%）",
                    tookControl: true,
                    spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                )
            } else if !isWanted && input.depthOpenC < 0.22 {
                // Calm cruise moderate brake & steer around slower traffic/obstacles ahead
                return Output(
                    lx: steerInt, ly: 0, rx: 0, ry: 0,
                    r2: 0, l2: 185,
                    tapSquare: false, holdCross: false,
                    obstaclePhase: .detour,
                    statusZh: "🚗 駕車防撞煞車閃避（前開=\(Int(input.depthOpenC * 100))%）",
                    tookControl: true,
                    spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                )
            }

            let absS = abs(smoothedSteer)
            let rawThrottle: UInt8
            if arrivingAtDropOff {
                // Slow smooth approach into 蘭迪 / 摩西 vehicle drop-off showroom bay!
                rawThrottle = 95
            } else if veryTightTurn {
                rawThrottle = isEscaping ? 128 : 102
            } else if sharpGPSTurn || hasPreTurnBanner {
                // Slow down early into 90° T-intersection turns so the car carves the corner onto the cross-street instead of plowing into medians/walls!
                rawThrottle = isEscaping ? 142 : 122
            } else if isEscaping {
                rawThrottle = (input.gpsDetected && abs(gpsLookahead) > 0.30) ? 175 : (absS > 0.45 ? 180 : 230)
            } else {
                rawThrottle = absS > 0.45 ? 150 : (absS > 0.22 ? 160 : 175)
            }
            let throttle: UInt8 = (!isEscaping && input.nowTs < drivingJustEnteredUntil) ? min(rawThrottle, 155) : rawThrottle
            let statusLabel: String
            if isWanted {
                let dirTag = hasActiveTurnBanner
                    ? "HUD轉向(\(Int(input.turnBannerFeet))ft)"
                    : (input.gpsDetected
                        ? String(format: "沿GPS逃離(%+.2f)", input.gpsNearOffset)
                        : (smoothedSteer < -0.15 ? "左切逃離紅藍區" : (smoothedSteer > 0.15 ? "右切逃離紅藍區" : "直線全速逃離")))
                statusLabel = "🚨 通緝駕車逃跑（\(input.wantedStars)★・紅藍區=\(Int(input.policeZoneRatio * 100))%・\(dirTag)）"
            } else if isHostileSurvival {
                statusLabel = "🛡️ 遭受攻擊駕車急駛脫離"
            } else {
                let guideTag = hasActiveTurnBanner
                    ? "HUD轉向(\(Int(input.turnBannerFeet))ft)"
                    : (hasPreTurnBanner ? "預告轉彎(\(Int(input.turnBannerFeet))ft)" : (input.gpsDetected ? "GPS+深度" : "小地圖路況+深度"))
                statusLabel = "🚗 S0-FSM 巡航駕駛（\(guideTag)・油門=\(throttle)）"
            }
            return Output(
                lx: steerInt, ly: 0, rx: 0, ry: 0,
                r2: throttle, l2: 0,
                tapSquare: false, holdCross: false,
                obstaclePhase: .clear,
                statusZh: statusLabel,
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )
        }

        // --- BRANCH B: ON-FOOT (Climb-or-Detour Obstacle FSM + Wanted/NPC Survival Evasion) ---
        wasDrivingPrevTick = false
        if input.boardingInProgress {
            // Never interrupt an active △ car-boarding animation with □ climb or detour!
            stuckAccumSec = 0
            if obstaclePhase == .tryClimb || obstaclePhase == .verifyClimb || obstaclePhase == .detour {
                obstaclePhase = .clear
            }
        }
        let commandingForwardWalk = (input.prevCmdLY <= -0.35) || isEscaping || !input.targetCardinal.isEmpty
        // Flat close-up walls normalize DepthAnythingV2 center openness to ~0.42-0.80, so trust minimap stall directly!
        let minimapWallStall = !input.minimapPatch.isEmpty && spinEval.minimapDrift < 0.025
        let blockedAhead = !input.boardingInProgress && commandingForwardWalk && (
            (input.pixelDiff < 0.012)
            || minimapWallStall
            || (input.depthOpenC < 0.24 && (input.depthOpenL < 0.36 || input.depthOpenR < 0.36))
        )
        if obstaclePhase == .clear {
            if blockedAhead {
                stuckAccumSec += dt
            } else {
                stuckAccumSec = max(0, stuckAccumSec - dt * 2.0)
                consecutiveDetours = 0
            }
            let triggerSec = isEscaping ? 0.55 : 0.95
            if stuckAccumSec >= triggerSec {
                stuckAccumSec = 0
                phaseStartedAt = input.nowTs
                if input.nowTs >= climbCooldownUntil {
                    obstaclePhase = .tryClimb
                } else {
                    pickDetourSide(openL: input.depthOpenL, openR: input.depthOpenR, policeEscapeX: isWanted ? input.policeEscapeSteerX : survivalThreatDirX, isEscaping: isEscaping)
                    obstaclePhase = .detour
                }
            }
        }

        switch obstaclePhase {
        case .tryClimb:
            let el = input.nowTs - phaseStartedAt
            if el >= 0.42 {
                obstaclePhase = .verifyClimb
                phaseStartedAt = input.nowTs
            }
            return Output(
                lx: 0, ly: -30000, rx: 0, ry: 0,
                r2: 0, l2: 0,
                tapSquare: el < 0.24,
                holdCross: isEscaping,
                obstaclePhase: .tryClimb,
                statusZh: isEscaping ? "🚨 逃跑遇障：嘗試按 □ 翻越障礙物" : "🧗 步行遇障：嘗試按 □ 翻越障礙物",
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )

        case .verifyClimb:
            let el = input.nowTs - phaseStartedAt
            // Jumping in place against a flat wall produces pixelDiff=0.04 but minimapDrift=0.005 -> require real minimap progress!
            let minimapMoved = input.minimapPatch.isEmpty || spinEval.minimapDrift >= 0.030
            if input.pixelDiff >= 0.022 && input.depthOpenC >= 0.28 && minimapMoved {
                obstaclePhase = .clear
                consecutiveDetours = 0
            } else if el >= 0.55 {
                climbCooldownUntil = input.nowTs + 4.5
                pickDetourSide(openL: input.depthOpenL, openR: input.depthOpenR, policeEscapeX: isWanted ? input.policeEscapeSteerX : survivalThreatDirX, isEscaping: isEscaping)
                obstaclePhase = .detour
                phaseStartedAt = input.nowTs
            }
            return Output(
                lx: 0, ly: -28000, rx: 0, ry: 0,
                r2: 0, l2: 0,
                tapSquare: false, holdCross: isEscaping,
                obstaclePhase: .verifyClimb,
                statusZh: "🧗 檢查翻越結果（diff=\(String(format: "%.3f", input.pixelDiff))・前開=\(Int(input.depthOpenC * 100))%）",
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )

        case .detour:
            let el = input.nowTs - phaseStartedAt
            let minimapCleared = input.minimapPatch.isEmpty || spinEval.minimapDrift >= 0.030
            if el >= 1.85 || (el >= 0.90 && input.depthOpenC >= 0.55 && input.pixelDiff >= 0.022 && minimapCleared) {
                obstaclePhase = .clear
            }
            let sideStr = detourSide < 0 ? "左側 135° 轉離" : "右側 135° 轉離"
            // Phase 1 (0..0.55s): Back away & spin camera 135° away from wall; Phase 2 (0.55..1.85s): walk cleanly along open side!
            let lyCmd: Int16 = el < 0.55 ? 24000 : -28000
            let lxCmd: Int16 = el < 0.55
                ? Int16((detourSide * 31000.0).rounded())
                : Int16((detourSide * 18000.0).rounded())
            let rxCmd: Int16 = el < 0.55
                ? Int16((detourSide * 28000.0).rounded())
                : Int16((detourSide * 20000.0).rounded())
            return Output(
                lx: lxCmd, ly: lyCmd, rx: rxCmd, ry: 0,
                r2: 0, l2: 0,
                tapSquare: false, holdCross: true,
                obstaclePhase: .detour,
                statusZh: "\(isEscaping ? "🚨 逃跑" : "🏃 步行")不可翻越 → 自動\(sideStr)（L開=\(Int(input.depthOpenL * 100))% R開=\(Int(input.depthOpenR * 100))%）",
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )

        case .clear, .breakSpin, .kTurnReverse:
            break
        }

        // On-Foot Active Escape (Wanted Red/Blue Cone Evasion OR Hostile NPC/Gunfire Survival Sprint!)
        if isEscaping {
            // POLICE ESCAPE VEHICLE PRIORITY: Driving is far faster than running!
            // If wanted on foot and a reachable street car is visible (and path isn't blocked by a wall),
            // yield to `driveEnterCarStep()` so Jason sprints directly to the car, boards via △, and speeds away!
            if isWanted && input.nearReachableCar && obstaclePhase == .clear {
                return Output(
                    lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                    tapSquare: false, holdCross: true,
                    obstaclePhase: .clear,
                    statusZh: "🚨 通緝步行發現路邊車輛 → 優先衝刺搶車高速脫逃",
                    tookControl: false,
                    spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
                )
            }
            sprintPulseCounter += 1
            let depthBias = max(-1.0, min(1.0, (input.depthOpenR - input.depthOpenL) * 1.25))
            let escapeX: Double
            if isWanted && input.policeZoneRatio >= 0.020 {
                // No car visible yet: sprint toward the nearest minimap road while steering away from police cones to find a car fast!
                let coneDir = abs(input.policeEscapeSteerX) > 0.05 ? input.policeEscapeSteerX : (depthBias >= 0 ? 0.70 : -0.70)
                escapeX = max(-1.0, min(1.0, input.minimapRoadSteerX * 0.45 + coneDir * 0.35 + depthBias * 0.20))
            } else if isHostileSurvival {
                escapeX = max(-1.0, min(1.0, survivalThreatDirX * 0.50 + input.minimapRoadSteerX * 0.20 + depthBias * 0.30))
            } else {
                escapeX = max(-1.0, min(1.0, input.minimapRoadSteerX * 0.50 + depthBias * 0.50))
            }
            smoothedSteer = smoothedSteer * 0.75 + escapeX * 0.25
            let lxCmd = Int16(max(-28000, min(28000, Int((smoothedSteer * 26000.0).rounded()))))
            let rxCmd = Int16(max(-20000, min(20000, Int((smoothedSteer * 18000.0).rounded()))))
            let sprintCross = (sprintPulseCounter % 18) < 13
            let statusLabel: String
            if isWanted {
                let dirLabel = smoothedSteer < -0.15 ? "往左遠離紅藍區" : (smoothedSteer > 0.15 ? "往右遠離紅藍區" : "全速衝刺脫離")
                statusLabel = "🚨 通緝步行逃跑（\(input.wantedStars)★・紅藍區=\(Int(input.policeZoneRatio * 100))%・\(dirLabel)）"
            } else {
                statusLabel = "🛡️ 遭受路人/槍擊威脅 → 衝刺逃離（邊緣=\(input.edgeThreat)）"
            }
            return Output(
                lx: lxCmd, ly: -31000, rx: rxCmd, ry: 0,
                r2: 0, l2: 0,
                tapSquare: false, holdCross: sprintCross,
                obstaclePhase: .clear,
                statusZh: statusLabel,
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )
        }

        // On-Foot Compass Cardinal Heading Walk (e.g., G02: align top compass N/E/S/W & walk steadily with Depth3D avoidance!)
        if !input.targetCardinal.isEmpty {
            let order = ["N", "E", "S", "W"]
            let tIdx = order.firstIndex(of: input.targetCardinal) ?? 0
            let cIdx = order.firstIndex(of: input.compassCardinal)
            let headingErr: Double
            let isAligned: Bool
            if let cIdx {
                let stepDiff = (tIdx - cIdx + 4) % 4
                if stepDiff == 0 {
                    headingErr = max(-1.0, min(1.0, (input.compassCardinalX - 0.50) * 3.8))
                    isAligned = abs(input.compassCardinalX - 0.50) <= 0.13
                } else if stepDiff == 1 {
                    headingErr = 0.92 // Target is 90° right (clockwise)
                    isAligned = false
                } else if stepDiff == 3 {
                    headingErr = -0.92 // Target is 90° left (counter-clockwise)
                    isAligned = false
                } else {
                    headingErr = 0.92 // 180° opposite -> turn briskly right
                    isAligned = false
                }
            } else {
                headingErr = 0.88 // Cardinal not yet in FOV -> brisk right pan so GTA6 camera rotates visibly!
                isAligned = false
            }
            let depthAvoid = (input.depthOpenC < 0.42) ? ((input.depthOpenR >= input.depthOpenL) ? 0.65 : -0.65) : max(-0.35, min(0.35, (input.depthOpenR - input.depthOpenL) * 0.8))
            let rxCmd = Int16(max(-28000, min(28000, Int((headingErr * 28000.0).rounded()))))
            let lxCmd: Int16 = isAligned
                ? Int16(max(-26000, min(26000, Int((depthAvoid * 24000.0).rounded()))))
                : 0
            let lyCmd: Int16 = isAligned ? -29500 : -6000
            let zhMap = ["N": "北(N)", "E": "東(E)", "S": "南(S)", "W": "西(W)"]
            let tName = zhMap[input.targetCardinal] ?? input.targetCardinal
            let curName = input.compassCardinal.isEmpty ? "掃描中" : "\(input.compassCardinal)@\(Int(input.compassCardinalX * 100))%"
            return Output(
                lx: lxCmd, ly: lyCmd, rx: rxCmd, ry: 0,
                r2: 0, l2: 0,
                tapSquare: false, holdCross: isAligned,
                obstaclePhase: .clear,
                statusZh: isAligned ? "🧭 指南針鎖定往\(tName)跑步前進（\(curName)・前開=\(Int(input.depthOpenC * 100))%）" : "🧭 指南針對準\(tName)中（目前 \(curName)）",
                tookControl: true,
                spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
            )
        }

        return Output(
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            tapSquare: false, holdCross: false,
            obstaclePhase: .clear, statusZh: "", tookControl: false,
            spinScore: spinEval.spinScore, spinStatusZh: spinEval.reasonZh, spinDetectedThisTick: false
        )
    }

    private func pickDetourSide(openL: Double, openR: Double, policeEscapeX: Double, isEscaping: Bool) {
        consecutiveDetours += 1
        if consecutiveDetours >= 2 {
            detourSide = -detourSide
            return
        }
        let openScore = openR - openL
        if isEscaping && abs(policeEscapeX) >= 0.20 {
            if policeEscapeX < 0 && openL >= 0.22 {
                detourSide = -1.0
            } else if policeEscapeX > 0 && openR >= 0.22 {
                detourSide = 1.0
            } else {
                detourSide = (openScore >= 0) ? 1.0 : -1.0
            }
        } else {
            detourSide = (openScore >= 0) ? 1.0 : -1.0
        }
    }
}
