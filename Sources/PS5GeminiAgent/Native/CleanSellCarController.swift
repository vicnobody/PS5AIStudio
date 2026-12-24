import Foundation

/// Single-owner, 4-state deterministic controller for GTA 6 `sell_car` missions.
/// Eliminates multi-layer gamepad fighting (V2 Atomic vs Legacy QTE vs CarTrapped vs UnifiedS0 vs Curriculum)
/// by holding exclusive ownership of DualSense output across 4 explicit, physically-verified states:
///   1. `.findCar`       — Walk/run to nearest valid parked car (zero □ window smash / zero 0★ vault), press △
///   2. `.unlockDoor`    — Stage-1 `(R)` Lockpick / Key-Cloner using Vice-City Neon-Pink Ring (immune to red car paint!)
///   3. `.startEngine`   — Physical 0.95s throttle/reverse motion probe + Stage-2 `(R)` bottom-arc hotwire if unstarted
///   4. `.driveToDropOff`— Front-car + Depth3D reverse-out + GTA 6 Turn-by-Turn HUD Banner + Teal GPS cruise to 蘭迪/摩西
public final class CleanSellCarController: @unchecked Sendable {

    public enum Phase: String, Sendable, Equatable {
        case findCar = "find_car"
        case unlockDoor = "unlock_door"
        case startEngine = "start_engine"
        case driveToDropOff = "drive_to_dropoff"
    }

    /// Authoritative intent stage synced directly to NativeChiakiSession's Layer-A/Layer-B intent tracker.
    /// Guarantees instant intent rollback to `.exploreFindCar` / `.rescanNearbyCar` whenever boarding fails or a car is lost!
    public enum CleanIntentStage: String, Sendable, Equatable {
        case exploreFindCar = "explore_find_car"
        case rescanNearbyCar = "rescan_nearby_car"
        case approachCarDoor = "approach_car_door"
        case lockpickDoor = "lockpick_door"
        case hotwireStartEngine = "hotwire_start_engine"
        case driveToShop = "drive_to_shop"
        case escapeMenu = "escape_menu"
    }

    /// 5-second rolling spatial memory of recently spotted street vehicles so Jason NEVER sprints blindly past a car
    /// due to momentum/camera turn — instead stops immediately and pans (R) to re-acquire it!
    private struct ShortTermCarMemoryEntry {
        let ts: TimeInterval
        let cx: Double
        let w: Double
        let y2: Double
    }

    public struct VehicleBox: Sendable, Equatable {
        public let x: Double
        public let y: Double
        public let w: Double
        public let h: Double
        public let confidence: Double
        public let isCommercialTruck: Bool
        public var cx: Double { x + w * 0.5 }
        public var y2: Double { y + h }
        public init(x: Double, y: Double, w: Double, h: Double, confidence: Double, isCommercialTruck: Bool = false) {
            self.x = x; self.y = y; self.w = w; self.h = h; self.confidence = confidence; self.isCommercialTruck = isCommercialTruck
        }
    }

    public struct Input: Sendable {
        public let nowTs: TimeInterval
        public let dt: Double
        // Vehicle & protagonist perception
        public let vehicles: [VehicleBox]
        public let characterDetected: Bool
        public let characterCenterX: Double
        public let characterBoxH: Double
        public let vlmObservation: String
        public let ocrLines: [String]
        // Depth & motion
        public let depthOpenL: Double
        public let depthOpenC: Double
        public let depthOpenR: Double
        public let depthBins15: [Double]
        /// Default false: pure Route + Deepest-Depth steering (ignores noisy BEV). When true, BEV feeds back into control!
        public let enableBEVFeedback: Bool
        public let frontCollisionRisk: Bool
        public let motionEnergy: Double
        // Neon-pink / donut lockpick ring glow (immune to warm red car paint!)
        public let ringGlow: Double
        // Navigation & threat
        public let gpsDetected: Bool
        public let gpsNearOffset: Double
        public let gpsFarOffset: Double
        public let gpsDistanceMeters: Double?
        public let turnBannerSteer: Double
        public let turnBannerFeet: Double
        public let minimapRoadSteerX: Double
        public let wantedStars: Int
        public let policeZoneRatio: Double
        public let policeEscapeSteerX: Double
        public let gpsBurnoutStall: Bool
        // Offline-calibrated 60Hz CV: BEV Minimap Pure Pursuit + Stanley CTE + Concave-Arrow S0 + Miami Drivable Asphalt Mask
        public let purePursuitDetected: Bool
        public let purePursuitSteer: Double
        public let purePursuitHeadingDeg: Double
        public let purePursuitCteM: Double
        public let purePursuitTangentDeg: Double
        public let purePursuitCurvatureDeg: Double
        public let purePursuitArrowDeg: Double
        public let purePursuitArrowDetected: Bool
        public let purePursuitLookaheadM: Double
        public let roadOpenL: Double
        public let roadOpenC: Double
        public let roadOpenR: Double
        // 60Hz FSD Lane Corridor Aiming + Obstacle-Free Shift (drop-in reference for unchanged S0!)
        public let laneDetected: Bool
        public let laneAimOffset: Double
        public let laneConfidence: Double
        public let obstacleAvoidShift: Double
        // Unified BEV Local Path Plan feedback (real minimap GPS polyline + BEV obstacles -> S0 direct feedback!)
        public let bevPlanValid: Bool
        public let bevPlanSteer: Double
        public let bevPlanAvoidShiftM: Double
        public let bevPlanMinClearanceM: Double
        public let bevPlanBlockedAhead: Bool
        // Accelerated DepthAnythingV2 + Ground Residual FSD S0 Drop-In safety signals (`lane_aim_depth_obstacles_proof` law!)
        public let fsdSafeSpeedCap: Double
        public let fsdBrake: Double
        public let fsdMinCorridorDistM: Double
        // C75: Carjacking / Police Pull-Out □ Struggle QTE + Water & Ladder Self-Awareness
        public let squarePinkRatio: Double
        public let takingDamage: Bool
        public let waterPct: Double
        public let waterAheadHazard: Bool
        public let hasLadderHint: Bool
        // C77: 3D floating Pay 'n' Spray garage-door waypoint horizontal screen X (0.0..1.0)
        public let gpsWaypointX: Double?
        // C78: Upper-mid sky/cloud coverage (0.0..1.0) to separate sky-staring (>=0.72) from ground-staring (<0.45)
        public let skyRatio: Double
        // Short-Term Goal Loop (from 360° World Memory + 25cm Grid BFS avoiding RED walls, even when car is off-screen!)
        public let shortTermGoalActive: Bool
        public let shortTermGoalLabel: String
        public let shortTermGoalLatM: Double
        public let shortTermGoalDistM: Double
        public let shortTermGoalSteerX: Double
        // Production BEV OccupancyGridSnapshot + Ego-Local NavRoute fed directly into `OccupancyGridDriver`
        public let occupancyGrid: OccupancyGridSnapshot
        public let navRoutePoints: [DrivingCVCore.BEVRoutePoint]
        // Horizon + ADE20K SemSeg + Nav-Coupled Dark-Depth Aim (aligned with GPS when clear, actively evades cars!)
        public let horizonAim: HorizonDepthAimSnapshot

        public init(
            nowTs: TimeInterval,
            dt: Double,
            vehicles: [VehicleBox],
            characterDetected: Bool,
            characterCenterX: Double,
            characterBoxH: Double,
            vlmObservation: String,
            ocrLines: [String],
            depthOpenL: Double,
            depthOpenC: Double,
            depthOpenR: Double,
            depthBins15: [Double] = [],
            enableBEVFeedback: Bool = false,
            frontCollisionRisk: Bool,
            motionEnergy: Double,
            ringGlow: Double,
            gpsDetected: Bool,
            gpsNearOffset: Double,
            gpsFarOffset: Double,
            gpsDistanceMeters: Double?,
            turnBannerSteer: Double,
            turnBannerFeet: Double,
            minimapRoadSteerX: Double,
            wantedStars: Int,
            policeZoneRatio: Double,
            policeEscapeSteerX: Double,
            gpsBurnoutStall: Bool,
            purePursuitDetected: Bool = false,
            purePursuitSteer: Double = 0.0,
            purePursuitHeadingDeg: Double = 0.0,
            purePursuitCteM: Double = 0.0,
            purePursuitTangentDeg: Double = 0.0,
            purePursuitCurvatureDeg: Double = 0.0,
            purePursuitArrowDeg: Double = 0.0,
            purePursuitArrowDetected: Bool = false,
            purePursuitLookaheadM: Double = 10.5,
            roadOpenL: Double = 0.35,
            roadOpenC: Double = 0.35,
            roadOpenR: Double = 0.35,
            laneDetected: Bool = false,
            laneAimOffset: Double = 0.0,
            laneConfidence: Double = 0.0,
            obstacleAvoidShift: Double = 0.0,
            bevPlanValid: Bool = false,
            bevPlanSteer: Double = 0.0,
            bevPlanAvoidShiftM: Double = 0.0,
            bevPlanMinClearanceM: Double = 40.0,
            bevPlanBlockedAhead: Bool = false,
            fsdSafeSpeedCap: Double = 1.0,
            fsdBrake: Double = 0.0,
            fsdMinCorridorDistM: Double = 40.0,
            squarePinkRatio: Double = 0.0,
            takingDamage: Bool = false,
            waterPct: Double = 0.0,
            waterAheadHazard: Bool = false,
            hasLadderHint: Bool = false,
            gpsWaypointX: Double? = nil,
            skyRatio: Double = 0.0,
            shortTermGoalActive: Bool = false,
            shortTermGoalLabel: String = "",
            shortTermGoalLatM: Double = 0.0,
            shortTermGoalDistM: Double = 0.0,
            shortTermGoalSteerX: Double = 0.0,
            occupancyGrid: OccupancyGridSnapshot = .empty,
            navRoutePoints: [DrivingCVCore.BEVRoutePoint] = [],
            horizonAim: HorizonDepthAimSnapshot = .empty
        ) {
            self.nowTs = nowTs
            self.dt = dt
            self.vehicles = vehicles
            self.characterDetected = characterDetected
            self.characterCenterX = characterCenterX
            self.characterBoxH = characterBoxH
            self.vlmObservation = vlmObservation
            self.ocrLines = ocrLines
            self.depthOpenL = depthOpenL
            self.depthOpenC = depthOpenC
            self.depthOpenR = depthOpenR
            self.depthBins15 = depthBins15
            self.enableBEVFeedback = enableBEVFeedback
            self.frontCollisionRisk = frontCollisionRisk
            self.motionEnergy = motionEnergy
            self.ringGlow = ringGlow
            self.gpsDetected = gpsDetected
            self.gpsNearOffset = gpsNearOffset
            self.gpsFarOffset = gpsFarOffset
            self.gpsDistanceMeters = gpsDistanceMeters
            self.turnBannerSteer = turnBannerSteer
            self.turnBannerFeet = turnBannerFeet
            self.minimapRoadSteerX = minimapRoadSteerX
            self.wantedStars = wantedStars
            self.policeZoneRatio = policeZoneRatio
            self.policeEscapeSteerX = policeEscapeSteerX
            self.gpsBurnoutStall = gpsBurnoutStall
            self.purePursuitDetected = purePursuitDetected
            self.purePursuitSteer = purePursuitSteer
            self.purePursuitHeadingDeg = purePursuitHeadingDeg
            self.purePursuitCteM = purePursuitCteM
            self.purePursuitTangentDeg = purePursuitTangentDeg
            self.purePursuitCurvatureDeg = purePursuitCurvatureDeg
            self.purePursuitArrowDeg = purePursuitArrowDeg
            self.purePursuitArrowDetected = purePursuitArrowDetected
            self.purePursuitLookaheadM = purePursuitLookaheadM
            self.roadOpenL = roadOpenL
            self.roadOpenC = roadOpenC
            self.roadOpenR = roadOpenR
            self.laneDetected = laneDetected
            self.laneAimOffset = laneAimOffset
            self.laneConfidence = laneConfidence
            self.obstacleAvoidShift = obstacleAvoidShift
            self.bevPlanValid = bevPlanValid
            self.bevPlanSteer = bevPlanSteer
            self.bevPlanAvoidShiftM = bevPlanAvoidShiftM
            self.bevPlanMinClearanceM = bevPlanMinClearanceM
            self.bevPlanBlockedAhead = bevPlanBlockedAhead
            self.fsdSafeSpeedCap = fsdSafeSpeedCap
            self.fsdBrake = fsdBrake
            self.fsdMinCorridorDistM = fsdMinCorridorDistM
            self.squarePinkRatio = squarePinkRatio
            self.takingDamage = takingDamage
            self.waterPct = waterPct
            self.waterAheadHazard = waterAheadHazard
            self.hasLadderHint = hasLadderHint
            self.gpsWaypointX = gpsWaypointX
            self.skyRatio = skyRatio
            self.shortTermGoalActive = shortTermGoalActive
            self.shortTermGoalLabel = shortTermGoalLabel
            self.shortTermGoalLatM = shortTermGoalLatM
            self.shortTermGoalDistM = shortTermGoalDistM
            self.shortTermGoalSteerX = shortTermGoalSteerX
            self.occupancyGrid = occupancyGrid
            self.navRoutePoints = navRoutePoints
            self.horizonAim = horizonAim
        }
    }

    public struct Output: Sendable, Equatable {
        public let lx: Int16
        public let ly: Int16
        public let rx: Int16
        public let ry: Int16
        public let r2: UInt8
        public let l2: UInt8
        public let tapTriangle: Bool
        public let holdTriangle: Bool
        public let holdCross: Bool
        public let holdR1: Bool
        public let tapCircle: Bool
        public let tapSquare: Bool
        public let tapDpadRight: Bool
        public let tapL3Horn: Bool
        public let tapR3Recenter: Bool      // Double-tap R3 pulse to snap GTA 6 driving camera straight forward behind car!
        public let turnSignal: Int          // -1=left blinker, 0=off, +1=right blinker
        public let carGyroYawDeg: Double    // internal vehicle gyroscope heading (-180..+180 deg)
        public let rearViewAnchored: Bool   // rear-of-car reference snapped upon boarding
        public let tailLockActive: Bool     // true when right-stick RX closed-loop rear camera lock is actively pulling
        public let tailLockArrowDeg: Double // latest minimap arrow heading (-180..+180 deg, 0=locked behind car)
        public let phase: Phase
        public let statusZh: String
        public let requestMapDropOff: Bool
        public let isInVehicle: Bool
        public let isLockpicking: Bool
        public let isSquareQTEActive: Bool
        public let isInWater: Bool
        public let ladderDetected: Bool
        public let requestReloadSave: Bool
        public let intentStage: CleanIntentStage

        public init(
            lx: Int16 = 0,
            ly: Int16 = 0,
            rx: Int16 = 0,
            ry: Int16 = 0,
            r2: UInt8 = 0,
            l2: UInt8 = 0,
            tapTriangle: Bool = false,
            holdTriangle: Bool = false,
            holdCross: Bool = false,
            holdR1: Bool = false,
            tapCircle: Bool = false,
            tapSquare: Bool = false,
            tapDpadRight: Bool = false,
            tapL3Horn: Bool = false,
            tapR3Recenter: Bool = false,
            turnSignal: Int = 0,
            carGyroYawDeg: Double = 0.0,
            rearViewAnchored: Bool = false,
            tailLockActive: Bool = false,
            tailLockArrowDeg: Double = 0.0,
            phase: Phase,
            statusZh: String,
            requestMapDropOff: Bool = false,
            isInVehicle: Bool = false,
            isLockpicking: Bool = false,
            isSquareQTEActive: Bool = false,
            isInWater: Bool = false,
            ladderDetected: Bool = false,
            requestReloadSave: Bool = false,
            intentStage: CleanIntentStage? = nil
        ) {
            self.lx = lx; self.ly = ly; self.rx = rx; self.ry = ry
            self.r2 = r2; self.l2 = l2
            self.tapTriangle = tapTriangle; self.holdTriangle = holdTriangle; self.holdCross = holdCross; self.holdR1 = holdR1; self.tapCircle = tapCircle; self.tapSquare = tapSquare; self.tapDpadRight = tapDpadRight
            self.tapL3Horn = tapL3Horn; self.tapR3Recenter = tapR3Recenter; self.turnSignal = turnSignal
            self.carGyroYawDeg = carGyroYawDeg; self.rearViewAnchored = rearViewAnchored
            self.tailLockActive = tailLockActive; self.tailLockArrowDeg = tailLockArrowDeg
            self.phase = phase; self.statusZh = statusZh
            self.requestMapDropOff = requestMapDropOff
            self.isInVehicle = isInVehicle; self.isLockpicking = isLockpicking
            self.isSquareQTEActive = isSquareQTEActive
            self.isInWater = isInWater
            self.ladderDetected = ladderDetected
            self.requestReloadSave = requestReloadSave
            if let explicitStage = intentStage {
                self.intentStage = explicitStage
            } else if tapCircle {
                self.intentStage = .escapeMenu
            } else if isLockpicking {
                self.intentStage = (phase == .startEngine) ? .hotwireStartEngine : .lockpickDoor
            } else {
                switch phase {
                case .findCar: self.intentStage = .exploreFindCar
                case .unlockDoor: self.intentStage = .lockpickDoor
                case .startEngine: self.intentStage = .hotwireStartEngine
                case .driveToDropOff: self.intentStage = .driveToShop
                }
            }
        }
    }

    // State machine internals
    public private(set) var phase: Phase = .findCar
    /// When true (`v2GoalMode == "city_cruise"`): locks onto the boarded vehicle (never exits personal car or switches cars),
    /// skips Pay 'n' Spray auto-map search, and cruises smoothly toward 60 km/h (16.7 m/s) along >1-mile city waypoints!
    public var cityCruiseMode: Bool = false
    /// When true, performs a smooth initial 360° right-stick (R) panoramic sweep (~4.8s) on startup so
    /// `OccupancyBEVMapper` builds a complete 360° surrounding obstacle map before moving!
    public var enableInitScan360: Bool = false
    private var initScan360Done: Bool = false
    private var initScan360StartedAt: TimeInterval = 0
    /// True whenever CleanSellCar is actively holding △ for lockpick, sweeping Stage-1 (R), or sweeping Stage-2 (R) hotwire.
    /// Used by NativeChiakiSession & Gate 1 (`P0_E3`) so Lockpicking ALWAYS preempts Police Wanted Evasion (`P2`)!
    public var isCurrentlyLockpicking: Bool {
        phase == .unlockDoor || lockpickHoldUntil > 0 || (phase == .startEngine && engineHotwireActive)
    }
    private var phaseStartedAt: TimeInterval = 0
    private var inCarConfirmAcc: Double = 0
    private var onFootConfirmAcc: Double = 0
    private var sprintCounter: Int = 0

    // Find-car internals
    private var lastTriangleAt: TimeInterval = 0
    private var triangleTapHoldUntil: TimeInterval = 0
    private var lockpickHoldStartedAt: TimeInterval = 0
    private var lockpickHoldUntil: TimeInterval = 0
    private var boardingWaitUntil: TimeInterval = 0
    private var boardingDoorStillAcc: Double = 0
    private var wedgedAtCarAcc: Double = 0
    private var approachStuckAcc: Double = 0
    private var frozenDoorLockAcc: Double = 0
    private var lastFrozenLockpickProbeAt: TimeInterval = -999.0
    private var triangleAttemptsOnCar: Int = 0
    private var blacklistedSectors: [(cx: Double, expiresAt: TimeInterval)] = []
    private var cameraLiftUntil: TimeInterval = 0
    private var lastCameraLiftAt: TimeInterval = -999.0
    private var cameraPitchDownUntil: TimeInterval = 0
    private var skyLookAcc: Double = 0
    private var groundLookAcc: Double = 0
    private var walkAwayUntil: TimeInterval = 0
    private var avoidWallDir: Double = 1.0
    private var avoidWallUntil: TimeInterval = 0
    private var lastAvoidWallEndedAt: TimeInterval = -999.0
    private var onFootZeroMotionAcc: Double = 0
    private var lastR1ScanAt: TimeInterval = -999.0
    private var r1ScanHoldUntil: TimeInterval = 0
    // 5-second short-term spatial car memory + stop-and-pan re-acquisition (prevents sprint-inertia overshoot!)
    private var recentSeenCars: [ShortTermCarMemoryEntry] = []
    private var carRescanStartedAt: TimeInterval = 0
    private var carRescanUntil: TimeInterval = 0
    private var carRescanDir: Double = 1.0
    private var carRescanCooldownUntil: TimeInterval = 0

    // Stage-1 & Stage-2 Lockpick / Hotwire internals
    private var lockpickCtrl = LockpickPrecisionController()
    private var sweetSpotHoldSec: Double = 0
    private var postGlowDropSec: Double = 0

    // Start-engine probe internals
    private var doorSettleUntil: TimeInterval = 0
    private var engineProbeStartedAt: TimeInterval = 0
    private var engineProbeMovingAcc: Double = 0
    private var engineProbeTriedReverse: Bool = false
    private var engineHotwireActive: Bool = false
    private var engineHotwireStartedAt: TimeInterval = 0
    private var engineProbeFailures: Int = 0

    // Driving & Reverse-Out internals (with 15Hz+133ms-Lag Full-Inertia Smith Predictor & Stopping-Distance Observer!)
    private var smoothedSteer: Double = 0.0
    private var cteFiltM: Double = 0.0
    private var prevThetaPPRad: Double = 0.0
    private var dErrFilt: Double = 0.0
    private var vEstMps: Double = 0.0
    private var aEngEst: Double = 0.0
    private var aBrkEst: Double = 0.0
    private var deltaWheelEst: Double = 0.0
    private var yawRateEst: Double = 0.0
    private var lastDriveR2: UInt8 = 0
    private var lastDriveL2: UInt8 = 0
    private var driveStuckAcc: Double = 0.0
    private var didMidDriveHotwireRecovery: Bool = false
    private var reverseActive: Bool = false
    private var reverseStartedAt: TimeInterval = 0
    private var reverseDir: Double = -1.0
    private var reversePeakMotion: Double = 0.0
    private var consecutiveFailedReverses: Int = 0
    private var drivingClearAcc: Double = 0.0
    private var postReverseEscapeUntil: TimeInterval = 0
    private var lastReverseEndedAt: TimeInterval = -999.0
    private var noRouteSince: TimeInterval = 0
    private var lastMapRequestAt: TimeInterval = -999.0
    private var hasMarkedSprayShopThisVehicle: Bool = false
    public var hasMarkedSprayShop: Bool { hasMarkedSprayShopThisVehicle }
    private var lastCircleMenuEscapeAt: TimeInterval = -999.0
    private var circleMenuHoldUntil: TimeInterval = 0
    // C75: Carjacking / Police Pull-Out □ Struggle QTE State (15Hz alternating discrete taps!)
    private var squareQTEStartedAt: TimeInterval = 0
    private var squareQTEActiveUntil: TimeInterval = 0
    private var squareQTECooldownUntil: TimeInterval = 0
    private var squareQTETick: Int = 0
    public private(set) var lastIsInWater: Bool = false
    public private(set) var lastLadderDetected: Bool = false
    public private(set) var lastSquareQTEActive: Bool = false
    private var inWaterAcc: Double = 0.0
    private var lastSeatSwitchAt: TimeInterval = -999.0
    private var seatSwitchHoldUntil: TimeInterval = 0
    private var triedSeatSwitchFallback: Bool = false
    // Internal Vehicle Gyroscope + Rear-View Anchor + Turn Signal + Front-Car Horn + Double-Tap R3 Forward Camera Recenter
    private var carGyroYawDeg: Double = 0.0
    private var rearViewAnchored: Bool = false
    private var lastHornAt: TimeInterval = -999.0
    private var hornHoldUntil: TimeInterval = 0.0
    private var r3DoubleTapStartedAt: TimeInterval = -999.0
    private var lastR3RecenterAt: TimeInterval = -999.0
    private var carGyroYawAtLastRecenter: Double = 0.0
    private var tailOffCenterAcc: Double = 0.0
    private var engineConfirmedRunning: Bool = false
    // Right-stick (RX) closed-loop rear-camera lock (±20° hard guard using minimap player dart arrow):
    // Verified on live GTA 6: R3 double-tap does NOT recenter sideways camera, whereas RX closed-loop
    // pulls +90° sideways camera back behind car tail in ~0.6s (~35 frames) even while stationary!
    private var tailLockEngaged: Bool = false
    private var prevTailArrowDeg: Double = 0.0
    private var hasPrevTailArrow: Bool = false
    private var tailArrowRateFilt: Double = 0.0
    private var tailRxFilt: Double = 0.0
    // Production OccupancyGridSnapshot-driven high-speed driving planner & controller (100/100 5-lane verified!)
    private let occupancyGridDriver = OccupancyGridDriver(maxSpeedKmh: 150.0)
    public private(set) var lastGridDriverOutput: OccupancyGridDriver.Output? = nil

    /// Public helper so external driving modules (e.g. `WorldModelS0Driver`) reuse the exact same
    /// over-damped rear-camera forward-alignment lock (`rx`) with their own smoothed steering feedforward.
    public func stepTailLockForExternalDriver(
        arrowDeg: Double,
        arrowDetected: Bool,
        dt: Double,
        allowed: Bool,
        steerFeedforward: Double
    ) -> (rx: Int16, active: Bool) {
        return computeTailLockRx(
            arrowDeg: arrowDeg,
            arrowDetected: arrowDetected,
            dt: dt,
            allowed: allowed,
            steerFeedforward: steerFeedforward
        )
    }

    /// Over-damped closed-loop right-stick `rx` rear-camera forward-alignment lock:
    /// - Tight ±5° deadband (release at ±3°) + crisp gain (1/38) actively swings sideways camera back behind car tail!
    /// - Gentle lead compensation (0.13s) + LPF (tau=0.07s) + slew limit (5.0/s) prevents ±35° opposite-side overshoot.
    /// - Steering feedforward (0.36x) keeps camera smoothly tracking ahead through corners even if minimap dart is briefly occluded.
    /// Sign verified on live PS5: arrowDeg > 0 (car nose points RIGHT) -> push rx > 0 -> arrowDeg -> 0°!
    private func computeTailLockRx(arrowDeg: Double, arrowDetected: Bool, dt: Double, allowed: Bool, steerFeedforward: Double = 0.0) -> (rx: Int16, active: Bool) {
        guard allowed else {
            tailLockEngaged = false
            hasPrevTailArrow = false
            tailArrowRateFilt = 0.0
            tailRxFilt = 0.0
            return (0, false)
        }
        let alphaOut = 1.0 - exp(-dt / 0.07)
        let maxStep = 5.0 * dt
        let ffFollow = (abs(steerFeedforward) > 0.12) ? max(-0.36, min(0.36, steerFeedforward * 0.36)) : 0.0

        guard arrowDetected else {
            // Even when minimap dart is briefly occluded by cyan route/icons, keep smooth steering-coupled camera follow
            // instead of dropping RX abruptly to 0!
            tailLockEngaged = false
            hasPrevTailArrow = false
            tailArrowRateFilt = 0.0
            let lpfRx = tailRxFilt + (ffFollow - tailRxFilt) * alphaOut
            tailRxFilt += max(-maxStep, min(maxStep, lpfRx - tailRxFilt))
            if abs(tailRxFilt) < 0.03 { tailRxFilt = 0.0 }
            return (Int16(max(-32767, min(32767, Int((tailRxFilt * 32767.0).rounded())))), abs(tailRxFilt) >= 0.08)
        }

        var dArrow = 0.0
        if hasPrevTailArrow {
            dArrow = arrowDeg - prevTailArrowDeg
            while dArrow > 180.0 { dArrow -= 360.0 }
            while dArrow <= -180.0 { dArrow += 360.0 }
            let rawRate = max(-320.0, min(320.0, dArrow / max(dt, 0.008)))
            let alphaR = 1.0 - exp(-dt / 0.06)
            tailArrowRateFilt += (rawRate - tailArrowRateFilt) * alphaR
        } else {
            tailArrowRateFilt = 0.0
        }
        prevTailArrowDeg = arrowDeg
        hasPrevTailArrow = true

        let absErr = abs(arrowDeg)
        // Tight hysteresis band: engage above 5.0°, release once aligned inside ±3.0° so camera truly stays facing forward!
        if !tailLockEngaged {
            if absErr > 5.0 {
                tailLockEngaged = true
            } else {
                // Smoothly blend micro proportional centering + steering follow inside ±5°
                let microCenter = max(-0.16, min(0.16, arrowDeg / 45.0))
                let targetIdle = max(-0.38, min(0.38, microCenter + ffFollow))
                let lpfRx = tailRxFilt + (targetIdle - tailRxFilt) * alphaOut
                tailRxFilt += max(-maxStep, min(maxStep, lpfRx - tailRxFilt))
                if abs(tailRxFilt) < 0.03 { tailRxFilt = 0.0 }
                return (Int16(max(-32767, min(32767, Int((tailRxFilt * 32767.0).rounded())))), false)
            }
        } else {
            if absErr <= 3.0 && abs(tailArrowRateFilt) <= 22.0 {
                tailLockEngaged = false
                let lpfRx = tailRxFilt + (ffFollow - tailRxFilt) * alphaOut
                tailRxFilt += max(-maxStep, min(maxStep, lpfRx - tailRxFilt))
                if abs(tailRxFilt) < 0.03 { tailRxFilt = 0.0 }
                return (Int16(max(-32767, min(32767, Int((tailRxFilt * 32767.0).rounded())))), false)
            }
        }
        // Over-damped PD lead compensation tuned so camera briskly swings forward without opposite-side bounce!
        let predErr = arrowDeg + 0.13 * tailArrowRateFilt
        var rawRx: Double
        if (arrowDeg > 0.0 && predErr < -2.0) || (arrowDeg < 0.0 && predErr > 2.0) {
            // Only release when predicted trajectory actually crosses past 2° on the opposite side
            rawRx = ffFollow * 0.5
        } else {
            let pdTerm = predErr / 38.0
            let combined = pdTerm + ffFollow * 0.75
            let cap: Double = (absErr > 25.0) ? 0.92 : 0.65
            rawRx = max(-cap, min(cap, combined))
        }
        let lpfRx = tailRxFilt + (rawRx - tailRxFilt) * alphaOut
        tailRxFilt += max(-maxStep, min(maxStep, lpfRx - tailRxFilt))
        return (Int16(max(-32767, min(32767, Int((tailRxFilt * 32767.0).rounded())))), true)
    }

    private func triggerR3ForwardRecenter(nowTs: TimeInterval) {
        r3DoubleTapStartedAt = nowTs
        lastR3RecenterAt = nowTs
        carGyroYawAtLastRecenter = carGyroYawDeg
        tailOffCenterAcc = 0.0
    }

    private func isR3DoubleTapPulseActive(nowTs: TimeInterval) -> Bool {
        let dtR3 = nowTs - r3DoubleTapStartedAt
        // Crisp 70ms tap #1 -> 120ms full release -> 70ms tap #2 so PS5 always distinguishes double-tap R3 from rearview hold!
        return (dtR3 >= 0.0 && dtR3 < 0.07) || (dtR3 >= 0.19 && dtR3 < 0.26)
    }

    public init() {}

    public func reset() {
        phase = .findCar
        phaseStartedAt = 0
        inCarConfirmAcc = 0
        onFootConfirmAcc = 0
        sprintCounter = 0
        initScan360Done = false
        initScan360StartedAt = 0
        lastTriangleAt = 0
        triangleTapHoldUntil = 0
        lockpickHoldStartedAt = 0
        lockpickHoldUntil = 0
        boardingWaitUntil = 0
        boardingDoorStillAcc = 0
        wedgedAtCarAcc = 0
        approachStuckAcc = 0
        triangleAttemptsOnCar = 0
        blacklistedSectors.removeAll()
        cameraLiftUntil = 0
        lastCameraLiftAt = -999.0
        cameraPitchDownUntil = 0
        skyLookAcc = 0
        groundLookAcc = 0
        walkAwayUntil = 0
        avoidWallDir = 1.0
        avoidWallUntil = 0
        lastAvoidWallEndedAt = -999.0
        onFootZeroMotionAcc = 0
        lastR1ScanAt = -999.0
        r1ScanHoldUntil = 0
        recentSeenCars.removeAll()
        carRescanStartedAt = 0
        carRescanUntil = 0
        carRescanDir = 1.0
        carRescanCooldownUntil = 0
        lockpickCtrl.reset(startingAngle: 0)
        sweetSpotHoldSec = 0
        postGlowDropSec = 0
        doorSettleUntil = 0
        engineProbeStartedAt = 0
        engineProbeMovingAcc = 0
        engineProbeTriedReverse = false
        engineHotwireActive = false
        engineHotwireStartedAt = 0
        engineProbeFailures = 0
        didMidDriveHotwireRecovery = false
        smoothedSteer = 0.0
        cteFiltM = 0.0
        prevThetaPPRad = 0.0
        dErrFilt = 0.0
        vEstMps = 0.0
        aEngEst = 0.0
        aBrkEst = 0.0
        deltaWheelEst = 0.0
        yawRateEst = 0.0
        lastDriveR2 = 0
        lastDriveL2 = 0
        driveStuckAcc = 0.0
        didMidDriveHotwireRecovery = false
        reverseActive = false
        reverseStartedAt = 0
        reverseDir = -1.0
        reversePeakMotion = 0.0
        consecutiveFailedReverses = 0
        drivingClearAcc = 0.0
        carGyroYawDeg = 0.0
        rearViewAnchored = false
        lastHornAt = -999.0
        hornHoldUntil = 0.0
        r3DoubleTapStartedAt = -999.0
        lastR3RecenterAt = -999.0
        carGyroYawAtLastRecenter = 0.0
        tailOffCenterAcc = 0.0
        engineConfirmedRunning = false
        tailLockEngaged = false
        prevTailArrowDeg = 0.0
        hasPrevTailArrow = false
        tailArrowRateFilt = 0.0
        tailRxFilt = 0.0
        postReverseEscapeUntil = 0
        lastReverseEndedAt = -999.0
        noRouteSince = 0
        lastMapRequestAt = -999.0
        hasMarkedSprayShopThisVehicle = false
        lastCircleMenuEscapeAt = -999.0
        circleMenuHoldUntil = 0
        occupancyGridDriver.reset()
        lastGridDriverOutput = nil
        squareQTEStartedAt = 0
        squareQTEActiveUntil = 0
        squareQTECooldownUntil = 0
        squareQTETick = 0
        lastIsInWater = false
        lastLadderDetected = false
        lastSquareQTEActive = false
        inWaterAcc = 0.0
    }

    /// Preserves `.driveToDropOff` state and 150s map cooldown when `VLMMapSearch` confirms a Pay 'n' Spray waypoint and resumes AI!
    public func resumeDrivingAfterMap(nowTs: TimeInterval, waypointConfirmed: Bool = false) {
        phase = .driveToDropOff
        phaseStartedAt = nowTs
        engineConfirmedRunning = true
        inCarConfirmAcc = 2.0
        onFootConfirmAcc = 0
        reverseActive = false
        driveStuckAcc = 0
        consecutiveFailedReverses = 0
        postReverseEscapeUntil = 0
        lastReverseEndedAt = -999.0
        if waypointConfirmed {
            hasMarkedSprayShopThisVehicle = true
            lastMapRequestAt = nowTs
        }
        noRouteSince = 0
        noRouteSince = 0
        lastMapRequestAt = nowTs
    }

    /// Called immediately when Pay 'n' Spray map popup reports `"沒有興趣"` (unsellable commercial van/pickup/tow truck):
    /// Exits the unsellable vehicle via △, blacklists it for 45s, clears 5s car memory, and walks away 4.5s to steal a passenger car/SUV!
    public func abandonUnsellableVehicle(nowTs: TimeInterval) {
        phase = .findCar
        phaseStartedAt = nowTs
        inCarConfirmAcc = 0
        onFootConfirmAcc = 0
        reverseActive = false
        driveStuckAcc = 0
        consecutiveFailedReverses = 0
        recentSeenCars.removeAll()
        carRescanUntil = 0
        carRescanStartedAt = 0
        carRescanCooldownUntil = nowTs + 6.0
        blacklistedSectors.append((cx: 0.50, expiresAt: nowTs + 45.0))
        boardingWaitUntil = 0
        triangleTapHoldUntil = nowTs + 0.24
        walkAwayUntil = nowTs + 14.0
        lastMapRequestAt = nowTs - 150.0 // Allow fast map re-check on the NEXT stolen passenger car!
    }

    // MARK: - Pure Perception Helpers (Deterministic & Unit-Tested)

    public static func isVLMDriving(_ obs: String) -> Bool {
        obs.contains("[driving]")
            || obs.contains("正在駕駛") || obs.contains("正駕駛")
            || obs.contains("駕駛一輛") || obs.contains("駕駛汽車")
            || obs.contains("正在開車") || obs.contains("駕駛座")
            || obs.contains("車內")
    }

    public static func isStandingOutside(_ input: Input) -> Bool {
        input.characterDetected
            && input.characterBoxH >= 0.28
            && input.characterCenterX >= 0.30
            && input.characterCenterX <= 0.70
    }

    public static func hasCenteredEgoVehicle(_ vehicles: [VehicleBox]) -> Bool {
        vehicles.contains { v in
            v.confidence >= 0.38
                && v.w >= 0.22 && v.w <= 0.90
                && v.h >= 0.16
                && v.cx >= 0.30 && v.cx <= 0.70
                && v.y2 >= 0.72
        }
    }

    /// Detects a parked/stopped car directly in front of our ego vehicle's hood (e.g. parked nose-to-nose against a van in a parking lot!)
    /// Ego car occupies the lower center (`y2 >= 0.78`), while a blocking vehicle ahead sits in the mid-center band (`y2 in 0.42..0.76`).
    public static func hasBlockingVehicleAhead(_ vehicles: [VehicleBox]) -> Bool {
        vehicles.contains { v in
            v.confidence >= 0.38
                && v.cx >= 0.34 && v.cx <= 0.66
                && v.y >= 0.22 && v.y <= 0.56
                && v.y2 >= 0.44 && v.y2 <= 0.76
                && v.w >= 0.13
        }
    }

    public static func hasLockedDoorPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        return joined.contains("複製鑰匙") || joined.contains("勾門鎖")
            || joined.contains("門鎖") || joined.contains("破窗")
            || lower.contains("lockpick") || lower.contains("break window")
    }

    public static func isForkliftOrNonSellable(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        return joined.contains("堆高機") || joined.contains("forklift")
            || joined.contains("推土機") || joined.contains("bulldozer")
            || joined.contains("挖土機") || joined.contains("壓路機")
            || joined.contains("怪手") || joined.contains("dozer")
            || joined.contains("移動機械手臂") || joined.contains("機械手臂")
            // Live v15/v48/v49/v50 proved Pay 'n' Spray rejects commercial vans, flatbeds & work pickups ("沒有興趣")!
            || joined.contains("威皮勁速") || joined.contains("勁速")
            || joined.contains("瀾波") || joined.contains("拖曳者")
            || joined.contains("野牛") || joined.contains("3800")
            || joined.contains("平板") || joined.contains("貨車")
            || joined.contains("垃圾車") || joined.contains("巴士")
            || joined.contains("公車") || joined.contains("吊車")
            || joined.contains("黑客") || joined.contains("speedo")
            || joined.contains("burrito") || joined.contains("pony")
            || joined.contains("rumpo") || joined.contains("boxville")
            || joined.contains("bison") || joined.contains("flatbed")
    }

    /// Hard User Rule: NEVER drive or sell Jason's or Lucia's personal vehicle (costs more to re-register/insure!).
    public static func isPersonalVehicle(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        return joined.contains("傑森的") || joined.contains("露西婭的")
            || joined.contains("艾斯創") || joined.contains("菲斯特")
            || joined.contains("pfister") || joined.contains("astron")
            || joined.contains("jason's") || joined.contains("lucia's")
            || joined.contains("個人載具")
    }

    public static func isHoodOrTrunkPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        guard !hasLockedDoorPrompt(ocrLines) else { return false }
        return joined.contains("打開") || joined.contains("關閉") || joined.contains("引擎蓋") || joined.contains("後車廂")
    }

    /// Detects GTA 6 passenger-seat prompt ("換座位 →") so AI slides into the driver's seat via `dpad_right`.
    public static func isPassengerSeatPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        return joined.contains("換座位") || joined.contains("switch seat") || joined.contains("change seat")
    }

    /// Detects accidental Pause / Photo Mode / GTA+ Store overlays so CleanSellCar exits cleanly via ○
    /// instead of pressing × into menus or stalling! Never fires on lockpick prompts or Pay 'n' Spray sell menus.
    public static func isAccidentalMenuOverlay(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        guard !hasLockedDoorPrompt(ocrLines) else { return false }
        if joined.contains("出售載具") || joined.contains("賣出") || joined.contains("修理載具") || joined.contains("給點顏色") || joined.contains("噴漆") {
            return false
        }
        return joined.contains("攝影工坊") || joined.contains("儲存相片") || joined.contains("對焦距離")
            || joined.contains("覆寫遊戲存檔") || joined.contains("關閉選單")
            || joined.contains("重新置中") || joined.contains("新增標記")
            || joined.contains("設定目的地") || joined.contains("移除目的地") || lower.contains("2d 視角")
            || joined.contains("控制模式") || joined.contains("暫停預覽")
            || (joined.contains("地圖") && (joined.contains("遊戲") || joined.contains("設定")))
            || (joined.contains("選擇") && joined.contains("返回"))
            || lower.contains("gta+") || lower.contains("gta +")
    }

    /// Detects carjacking / police pull-out □ struggle QTE prompts via OCR, VLM, or pink □ indicator!
    public static func isStruggleSquareQTE(
        ocrLines: [String],
        vlmObservation: String,
        squarePinkRatio: Double,
        takingDamage: Bool,
        wantedStars: Int,
        ringGlow: Double,
        isStandingOut: Bool,
        phase: Phase
    ) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        let vlmLower = vlmObservation.lowercased()
        // Never mistake locked-door smash/lockpick or seat-switch prompts for a struggle QTE!
        if joined.contains("破窗") || joined.contains("勾門鎖") || joined.contains("複製鑰匙") || joined.contains("換座位") {
            return false
        }
        let ocrStruggle = joined.contains("掙脫") || joined.contains("反擊") || joined.contains("連按")
            || joined.contains("狂按") || joined.contains("推開") || joined.contains("抵抗")
            || joined.contains("拉出") || joined.contains("逃脫")
            || lower.contains("break free") || lower.contains("struggle") || lower.contains("resist") || lower.contains("mash square")
        let vlmStruggle = vlmObservation.contains("掙脫") || vlmObservation.contains("拉出")
            || vlmObservation.contains("扭打") || vlmObservation.contains("按方塊")
            || vlmObservation.contains("狂按") || vlmLower.contains("struggle") || vlmLower.contains("pulled out")
        // Visual pink □ button pulse (works during BOTH carjacking and police pull-out even when in/near vehicle!)
        let pinkStruggle = squarePinkRatio >= 0.010 && ringGlow < 0.015 && (
            takingDamage
            || wantedStars >= 1
            || (phase == .driveToDropOff && isStandingOut)
            || squarePinkRatio >= 0.018
        )
        return ocrStruggle || vlmStruggle || pinkStruggle
    }

    /// Detects ladders on walls/obstacles via OCR, VLM, or explicit vision hint.
    public static func detectLadder(ocrLines: [String], vlmObservation: String, hasLadderHint: Bool) -> Bool {
        if hasLadderHint { return true }
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        return joined.contains("梯子") || joined.contains("爬梯") || joined.contains("攀爬")
            || lower.contains("ladder") || lower.contains("climb")
            || vlmObservation.contains("梯子") || vlmObservation.contains("爬梯")
    }

    /// Detects whether protagonist is currently in water (swimming / submerged / canal / ocean).
    public static func detectInWater(ocrLines: [String], vlmObservation: String, waterPct: Double, isDriving: Bool) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        if joined.contains("潛水") || joined.contains("上浮") || joined.contains("游泳") {
            return true
        }
        if vlmObservation.contains("游泳") || vlmObservation.contains("水裡") || vlmObservation.contains("水中")
            || vlmObservation.contains("海裡") || vlmObservation.contains("水面") {
            return true
        }
        return !isDriving && waterPct >= 0.55
    }

    // MARK: - Main 60Hz Step

    public func step(_ input: Input) -> Output {
        let dt = max(0.005, min(0.10, input.dt))
        if phaseStartedAt <= 0 { phaseStartedAt = input.nowTs }
        blacklistedSectors.removeAll { $0.expiresAt <= input.nowTs }
        sprintCounter += 1

        let standingOut = Self.isStandingOutside(input)
        let egoCar = Self.hasCenteredEgoVehicle(input.vehicles)
        let vlmDrv = Self.isVLMDriving(input.vlmObservation)
        let inWaterNow = Self.detectInWater(
            ocrLines: input.ocrLines,
            vlmObservation: input.vlmObservation,
            waterPct: input.waterPct,
            isDriving: (phase == .driveToDropOff && !standingOut)
        )
        let ladderNow = Self.detectLadder(
            ocrLines: input.ocrLines,
            vlmObservation: input.vlmObservation,
            hasLadderHint: input.hasLadderHint
        )
        lastIsInWater = inWaterNow
        lastLadderDetected = ladderNow

        // P0 C75: Carjacking / Police Pull-Out □ Struggle QTE — Works Across ALL Phases (never blocked by boarding window!)
        let triggerSquareQTE = (input.nowTs >= squareQTECooldownUntil) && Self.isStruggleSquareQTE(
            ocrLines: input.ocrLines,
            vlmObservation: input.vlmObservation,
            squarePinkRatio: input.squarePinkRatio,
            takingDamage: input.takingDamage,
            wantedStars: input.wantedStars,
            ringGlow: input.ringGlow,
            isStandingOut: standingOut,
            phase: phase
        )
        if triggerSquareQTE {
            if squareQTEStartedAt <= 0 {
                squareQTEStartedAt = input.nowTs
                squareQTETick = 0
            }
            squareQTEActiveUntil = max(squareQTEActiveUntil, input.nowTs + 1.10)
        }
        let squareQTEElapsed = squareQTEStartedAt > 0 ? (input.nowTs - squareQTEStartedAt) : 0.0
        if input.nowTs < squareQTEActiveUntil && squareQTEElapsed <= 4.5 {
            squareQTETick += 1
            let pulseSquare = ((squareQTETick / 2) % 2) == 0 // ~15Hz crisp discrete □ taps (2 ticks ON / 2 ticks OFF)
            lastSquareQTEActive = true
            return Output(
                tapSquare: pulseSquare,
                phase: phase,
                statusZh: String(format: "🥊 [Clean] 偵測搶車/警察拉人 □ 掙脫 QTE → 15Hz 狂按 □ (%.1fs・□訊號=%.1f%%)", squareQTEElapsed, input.squarePinkRatio * 100.0),
                isInVehicle: (phase == .driveToDropOff && !standingOut),
                isLockpicking: true,
                isSquareQTEActive: true,
                isInWater: inWaterNow,
                ladderDetected: ladderNow
            )
        } else if squareQTEStartedAt > 0 {
            squareQTEStartedAt = 0
            squareQTEActiveUntil = 0
            squareQTECooldownUntil = input.nowTs + 2.5
        }
        lastSquareQTEActive = false

        // Initial 360° Right-Stick (R) Panoramic Environment Mapping Sweep:
        // ONLY runs on foot! NEVER spin the camera 360° for 9 seconds when already seated in a vehicle
        // (spinning inside a car ruins rear-view camera lock before driving even starts!).
        if enableInitScan360 && !initScan360Done {
            let alreadySeatedInCar = (phase == .driveToDropOff || phase == .startEngine) || (!standingOut && (egoCar || vlmDrv))
            if alreadySeatedInCar || input.wantedStars > 0 || input.takingDamage || inWaterNow {
                initScan360Done = true
            } else {
                if initScan360StartedAt <= 0 {
                    initScan360StartedAt = input.nowTs
                }
                let scanEl = input.nowTs - initScan360StartedAt
                let scanDur = 8.65
                if scanEl < scanDur {
                    let pct = min(99, Int((scanEl / scanDur * 100.0).rounded()))
                    let deg = min(359, Int((scanEl / scanDur * 360.0).rounded()))
                    return Output(
                        rx: 32767,
                        phase: phase,
                        statusZh: "🔄 [BEV建圖] 起始 (R) 原地環視 360° 繪製周遭地圖（\(pct)%・已掃 \(deg)°）",
                        isInVehicle: (phase == .driveToDropOff && !standingOut) || egoCar,
                        isInWater: inWaterNow,
                        ladderDetected: ladderNow
                    )
                } else {
                    initScan360Done = true
                }
            }
        }

        // Accidental Pause / Photo Mode / GTA+ Store escape guard: cleanly tap ○ (0.28s) instead of pressing ×!
        if input.nowTs < circleMenuHoldUntil {
            return Output(
                tapCircle: true, phase: phase,
                statusZh: "🔙 [Clean] 偵測意外選單/攝影工坊/GTA+ → 穩定按 ○ 返回遊戲",
                isInVehicle: (phase == .driveToDropOff || phase == .startEngine)
            )
        }
        if Self.isAccidentalMenuOverlay(input.ocrLines) && (input.nowTs - lastCircleMenuEscapeAt) >= 0.85 {
            lastCircleMenuEscapeAt = input.nowTs
            circleMenuHoldUntil = input.nowTs + 0.28
            return Output(
                tapCircle: true, phase: phase,
                statusZh: "🔙 [Clean] 偵測意外選單/攝影工坊/GTA+ → 按 ○ 退出返回遊戲",
                isInVehicle: (phase == .driveToDropOff || phase == .startEngine)
            )
        }

        // Never waste time trying to hotwire or drive a slow industrial forklift!
        if Self.isForkliftOrNonSellable(input.ocrLines) {
            phase = .findCar
            phaseStartedAt = input.nowTs
            blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 25.0))
            boardingWaitUntil = 0
            triangleTapHoldUntil = input.nowTs + 0.22
            walkAwayUntil = input.nowTs + 3.5
            return Output(tapTriangle: true, holdTriangle: true, phase: .findCar, statusZh: "🚧 [Clean] 偵測堆高機（非可賣車輛）→ 按 △ 下車換車")
        }

        // Hard User Rule #1: NEVER drive or sell Jason's / Lucia's own personal vehicle in `sell_car` mode!
        // In `cityCruiseMode`, keeping Jason's own car locked is ideal (no car-switching!).
        if !cityCruiseMode && Self.isPersonalVehicle(input.ocrLines) && input.nowTs >= walkAwayUntil {
            phase = .findCar
            phaseStartedAt = input.nowTs
            recentSeenCars.removeAll()
            carRescanUntil = 0
            carRescanStartedAt = 0
            blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 45.0))
            boardingWaitUntil = 0
            triangleTapHoldUntil = input.nowTs + 0.22
            walkAwayUntil = input.nowTs + 14.0
            return Output(
                tapTriangle: true, holdTriangle: true, phase: .findCar,
                statusZh: "🚫 [Clean] 偵測個人載具（嚴禁賣自己的車）→ 按 △ 下車遠離改偷路邊車"
            )
        }

        // Track clean, debounced in-vehicle vs on-foot confirmation
        if !standingOut && (egoCar || vlmDrv) {
            inCarConfirmAcc = min(5.0, inCarConfirmAcc + dt)
            onFootConfirmAcc = 0
        } else if standingOut {
            onFootConfirmAcc = min(5.0, onFootConfirmAcc + dt)
            inCarConfirmAcc = 0
        } else {
            inCarConfirmAcc = max(0, inCarConfirmAcc - dt * 0.5)
            onFootConfirmAcc = max(0, onFootConfirmAcc - dt * 0.5)
        }

        switch phase {
        case .findCar:
            return stepFindCar(input, dt: dt, standingOut: standingOut, egoCar: egoCar, vlmDrv: vlmDrv)
        case .unlockDoor:
            return stepUnlockDoor(input, dt: dt)
        case .startEngine:
            return stepStartEngine(input, dt: dt, standingOut: standingOut)
        case .driveToDropOff:
            return stepDriveToDropOff(input, dt: dt, standingOut: standingOut)
        }
    }

    // MARK: - STATE 1: FIND & BOARD CAR (ON FOOT)

    private func stepFindCar(_ input: Input, dt: Double, standingOut: Bool, egoCar: Bool, vlmDrv: Bool) -> Output {
        // HIGHEST PRIORITY inside `.findCar`: Active HOLD △ for GTA 6's radial "△ 勾門鎖 / △ 複製鑰匙" wheel!
        // MUST run BEFORE `confirmedSeated` so camera zoom onto the car door during the 1.05s hold NEVER aborts lockpicking!
        if lockpickHoldUntil > 0 {
            let heldSec = input.nowTs - lockpickHoldStartedAt
            let ringAppeared = (input.ringGlow >= 0.010 && heldSec >= 0.25)
            let promptCleared = (heldSec >= 0.65 && !Self.hasLockedDoorPrompt(input.ocrLines))
            if ringAppeared || promptCleared || input.nowTs >= lockpickHoldUntil {
                lockpickHoldUntil = 0
                lockpickHoldStartedAt = 0
                enterUnlockDoor(nowTs: input.nowTs, startAngle: 0.0)
                return Output(
                    phase: .unlockDoor,
                    statusZh: "🔓 [Clean] 長按 △ 完成 (\(String(format: "%.2fs", heldSec))) → 進入階段1 (R) 無聲解鎖",
                    isLockpicking: true
                )
            }
            return Output(
                holdTriangle: true,
                phase: .findCar,
                statusZh: "🔓 [Clean] 長按 △ 啟動勾門鎖/複製鑰匙 (\(String(format: "%.2f", heldSec))/1.05s)",
                isLockpicking: true
            )
        }

        // Already seated inside a car (e.g. mission started inside parked car, or boarding finished!)
        // Never treat as already seated while a locked-door prompt is actively shown OR while actively exiting an abandoned/unsellable car!
        let confirmedSeated = input.nowTs >= walkAwayUntil
            && !Self.hasLockedDoorPrompt(input.ocrLines)
            && ((!standingOut && vlmDrv && inCarConfirmAcc >= 0.25)
                || (!standingOut && egoCar && inCarConfirmAcc >= 0.65))
        if confirmedSeated {
            let hasPoliceThreat = input.wantedStars >= 1 || input.ocrLines.contains(where: { $0.contains("投降") })
            let boardingSettle: Double = hasPoliceThreat ? 0.50 : 2.2
            enterStartEngine(nowTs: input.nowTs, settleSec: (input.nowTs < boardingWaitUntil ? boardingSettle : (hasPoliceThreat ? 0.10 : 0.25)))
            return Output(phase: .startEngine, statusZh: hasPoliceThreat ? "🚨🚗 [Clean] 通緝急逃入座 → 立即全力踩油門脫離警察！" : "🚗 [Clean] 已確認入座車內 → 測試發動引擎", isInVehicle: true)
        }
        // Hold neutral while confirming an already-seated vehicle so tick 0 NEVER presses △ and ejects out of our own car,
        // while ALREADY engaging RX closed-loop tail-lock on frame 1!
        if input.nowTs >= walkAwayUntil && !standingOut && (vlmDrv || egoCar) && !Self.hasLockedDoorPrompt(input.ocrLines) {
            let preLock = computeTailLockRx(
                arrowDeg: input.purePursuitArrowDeg,
                arrowDetected: input.purePursuitArrowDetected,
                dt: dt,
                allowed: true
            )
            return Output(
                rx: preLock.rx,
                tailLockActive: preLock.active,
                tailLockArrowDeg: input.purePursuitArrowDeg,
                phase: .findCar,
                statusZh: "🚗 [Clean] 已在車內確認中＋預啟動鎖尾（箭頭\(Int(input.purePursuitArrowDeg))°）",
                isInVehicle: true
            )
        }

        // Seated-in-unrecognized-vehicle watchdog (e.g. yellow bulldozer whose YOLO box doesn't hit y2>=0.78!):
        // If protagonist is NOT standing outside AND walking forward produces zero motion (<0.006) for >= 4.5s,
        // we are seated inside a vehicle (likely industrial equipment or dead engine) -> exit via △ and walk away!
        if !cityCruiseMode && !standingOut && input.motionEnergy < 0.006 && input.nowTs >= boardingWaitUntil && input.nowTs >= walkAwayUntil {
            onFootZeroMotionAcc += dt
            if onFootZeroMotionAcc >= 4.5 {
                onFootZeroMotionAcc = 0
                blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 35.0))
                triangleTapHoldUntil = input.nowTs + 0.22
                walkAwayUntil = input.nowTs + 4.0
                return Output(
                    tapTriangle: true, holdTriangle: true, phase: .findCar,
                    statusZh: "🚧 [Clean] 疑似誤坐無反應工業車/推土機 (4.5s 零位移) → 按 △ 下車換正常街車"
                )
            }
        } else {
            onFootZeroMotionAcc = 0
        }

        // Walk briskly away from a just-abandoned/personal/fake car with Depth3D wall avoidance + road steering so we NEVER ram walls or re-enter it!
        if input.nowTs < walkAwayUntil {
            let keepExitTri = input.nowTs < triangleTapHoldUntil
            let blockedByWall = input.depthOpenC < 0.44 && (min(input.depthOpenL, input.depthOpenR) < 0.35 || input.motionEnergy < 0.012)
            if !keepExitTri && blockedByWall {
                let avoidDir: Double = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
                let avoidLy: Int16 = (input.depthOpenC < 0.30) ? 14000 : -10000
                return Output(
                    lx: Int16((avoidDir * 24000.0).rounded()), ly: avoidLy,
                    rx: Int16((avoidDir * 14500.0).rounded()), ry: 0,
                    holdTriangle: false, holdCross: false, phase: .findCar,
                    statusZh: "🧱 [Clean] 遠離原車遇牆壁避障轉向開闊馬路（剩 \(String(format: "%.1fs", walkAwayUntil - input.nowTs))）",
                    intentStage: .exploreFindCar
                )
            }
            let roadSteer = max(-0.70, min(0.70, input.minimapRoadSteerX * 0.55 + (input.depthOpenR - input.depthOpenL) * 0.45))
            let dir: Double = (abs(roadSteer) >= 0.08) ? roadSteer : ((input.depthOpenR >= input.depthOpenL) ? 0.25 : -0.25)
            return Output(
                lx: Int16((dir * 26000.0).rounded()), ly: -31000,
                rx: Int16((dir * 11500.0).rounded()), ry: 0,
                holdTriangle: keepExitTri, holdCross: !keepExitTri, phase: .findCar,
                statusZh: "🏃 [Clean] 遠離個人/報廢車輛衝向大馬路（剩 \(String(format: "%.1fs", walkAwayUntil - input.nowTs))）改找新車",
                intentStage: .exploreFindCar
            )
        }

        // Camera horizon lift after an aborted lockpick or downward-pitch recovery so Jason looks forward instead of at the pavement
        if input.nowTs < cameraLiftUntil {
            return Output(
                lx: 0, ly: -18000, rx: 0, ry: -28000,
                holdCross: true, phase: .findCar,
                statusZh: "📷 [Clean] 視角回正並離開原車"
            )
        }

        // C72 + C78: Auto-level sky-pitched camera (using direct upper-mid skyRatio >= 0.72 + VLM sky observation)
        // so Jason NEVER runs around staring up at white clouds & power lines blind to parked cars!
        if input.nowTs < cameraPitchDownUntil {
            return Output(
                lx: 0, ly: -22000, rx: 0, ry: 28000,
                holdCross: false, phase: .findCar,
                statusZh: "📷 [Clean] 偵測鏡頭仰視天空 (sky=\(Int((input.skyRatio * 100).rounded()))%) → 下壓右搖桿(R)回正路面水平視角",
                intentStage: .exploreFindCar
            )
        }
        let lookingAtSky = input.vehicles.isEmpty && (
            input.skyRatio >= 0.72
            || (input.depthOpenC >= 0.96 && max(input.depthOpenL, input.depthOpenR) >= 0.95)
            || (!input.characterDetected && input.depthOpenL >= 0.82 && input.depthOpenC >= 0.85 && input.depthOpenR >= 0.82)
            || input.vlmObservation.contains("天空")
            || input.vlmObservation.contains("藍天")
            || input.vlmObservation.contains("蓝天")
            || input.vlmObservation.contains("太陽")
            || input.vlmObservation.contains("太阳")
        )
        if lookingAtSky {
            skyLookAcc += dt
            if skyLookAcc >= 0.75 {
                skyLookAcc = 0
                groundLookAcc = 0
                avoidWallUntil = 0
                cameraPitchDownUntil = input.nowTs + 0.65
                return Output(
                    lx: 0, ly: -22000, rx: 0, ry: 28000,
                    holdCross: false, phase: .findCar,
                    statusZh: "📷 [Clean] 偵測鏡頭仰視天空 (sky=\(Int((input.skyRatio * 100).rounded()))%) → 下壓右搖桿(R)回正路面水平視角",
                    isInWater: lastIsInWater,
                    ladderDetected: lastLadderDetected,
                    intentStage: .exploreFindCar
                )
            }
        } else {
            skyLookAcc = 0
        }

        // C73 + C75 + C83: Water Self-Awareness -> Priority 1: Climb Stairs/Ladder directly!
        // Priority 2: Actively scan shoreline to FIND stairs/ladder!
        // Priority 3: Evaluate reachability — if trapped in water >= 22s with no escape, trigger Reload Save!
        if lastIsInWater {
            inWaterAcc += dt
            if inWaterAcc >= 22.0 && !lastLadderDetected {
                inWaterAcc = 0.0
                return Output(
                    phase: .findCar,
                    statusZh: "🔄🌊 [Clean] 水中受困逾 22 秒且找不到樓梯／岸邊出口（判斷無法回去）→ 觸發載入存檔重新開始",
                    isInWater: true,
                    ladderDetected: false,
                    requestReloadSave: true,
                    intentStage: .exploreFindCar
                )
            }
            if lastLadderDetected {
                // CRITICAL FIX: When stairs/ladder are visible in water, swim STRAIGHT INTO THE STAIRS and pulse □!
                // NEVER steer away from the dock wall using (depthOpenR - depthOpenL)!
                let pulseClimb = ((sprintCounter % 8) < 4)
                return Output(
                    lx: 0, ly: -31000,
                    rx: 0, ry: 0,
                    holdCross: !pulseClimb, tapSquare: pulseClimb, phase: .findCar,
                    statusZh: "🌊🪜 [Clean] 水域偵測樓梯/梯子 → 直衝樓梯並連按 □ 攀爬上岸",
                    isInWater: true,
                    ladderDetected: true,
                    intentStage: .exploreFindCar
                )
            }
            // No stairs visible yet: actively scan camera + swim along dock wall to search for stairs/ladder!
            let scanSign: Double = (Int(inWaterAcc / 5.0) % 2 == 0) ? 1.0 : -1.0
            let swimSteer = max(-0.75, min(0.75, input.minimapRoadSteerX * 0.50 + scanSign * 0.35))
            let pulseClimb = ((sprintCounter % 18) < 4)
            return Output(
                lx: Int16((swimSteer * 22000.0).rounded()), ly: -31000,
                rx: Int16((scanSign * 14500.0).rounded()), ry: 0,
                holdCross: !pulseClimb, tapSquare: pulseClimb, phase: .findCar,
                statusZh: String(format: "🌊🔍 [Clean] 在水裡 (%.1fs/22s) → 目標優先尋找樓梯/梯子上岸", inWaterAcc),
                isInWater: true,
                ladderDetected: false,
                intentStage: .exploreFindCar
            )
        } else {
            inWaterAcc = max(0.0, inWaterAcc - dt * 2.0)
        }
        // If standing near water edge AND stairs/ladder are right ahead, climb UP the stairs instead of turning away!
        if input.waterAheadHazard && lastLadderDetected {
            let pulseClimb = ((sprintCounter % 8) < 4)
            return Output(
                lx: 0, ly: -31000, rx: 0, ry: 0,
                holdCross: !pulseClimb, tapSquare: pulseClimb, phase: .findCar,
                statusZh: "🪜 [Clean] 水岸邊偵測樓梯/梯子 → 直走並按 □ 爬上陸地",
                isInWater: false,
                ladderDetected: true,
                intentStage: .exploreFindCar
            )
        }
        // Proactive Water Avoidance BEFORE falling into a canal/marina (ignores wet puddles < 28%!)
        if input.waterAheadHazard && input.waterPct >= 0.28 {
            let dryTurn: Double = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
            return Output(
                lx: Int16((dryTurn * 28000.0).rounded()), ly: -18000,
                rx: Int16((dryTurn * 18000.0).rounded()), ry: 0,
                holdCross: false, phase: .findCar,
                statusZh: "⚠️💧 [Clean] 偵測前方水域/運河（水=\(Int((input.waterPct * 100).rounded()))%）→ 提前轉向陸地避水",
                isInWater: false,
                ladderDetected: lastLadderDetected,
                intentStage: .exploreFindCar
            )
        }

        // Priority 1: Locked door prompt ("△ 複製鑰匙 / △ 勾門鎖 / □ 破窗") -> HOLD △ continuously for 1.05s before entering `.unlockDoor`!
        if Self.hasLockedDoorPrompt(input.ocrLines) {
            if (input.nowTs - lastTriangleAt) >= 1.4 {
                lastTriangleAt = input.nowTs
                lockpickHoldStartedAt = input.nowTs
                lockpickHoldUntil = input.nowTs + 1.05
                return Output(
                    tapTriangle: true, holdTriangle: true, phase: .findCar,
                    statusZh: "🔓 [Clean] 偵測鎖車門提示 → 長按 △ 啟動無聲解鎖/複製鑰匙",
                    isLockpicking: true,
                    intentStage: .lockpickDoor
                )
            }
            return Output(phase: .findCar, statusZh: "🔓 [Clean] 鎖定車門準備解鎖", intentStage: .lockpickDoor)
        }

        // Priority 2: Hood/trunk "打開/關閉" prompt -> sidestep around to driver's door (NEVER pop hood!)
        if Self.isHoodOrTrunkPrompt(input.ocrLines) {
            let side: Double = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
            return Output(
                lx: Int16((side * 24000.0).rounded()), ly: -10000,
                rx: Int16((-side * 11500.0).rounded()),
                phase: .findCar,
                statusZh: "🚪 [Clean] 避開引擎蓋/後車廂「打開」→ 側繞至駕駛座車門",
                intentStage: .approachCarDoor
            )
        }

        // Priority 3: Active boarding animation wait after pressing △ near a parked car
        // Maintain △ pressed for 0.22s (7 full 30Hz GTA 6 frames!) so PS5 NEVER drops a 16ms single-tick press!
        // ONLY enter Stage-1 `.unlockDoor` on REAL visual evidence (neon-pink ring glow or locked-door OCR prompt)!
        if input.nowTs < boardingWaitUntil {
            let keepTrianglePressed = input.nowTs < triangleTapHoldUntil
            // C70: Require strong neon-pink glow (>= 0.018) AND low protagonist motion (< 0.014) so passing red taillights
            // on the street NEVER trigger a 9.5s blind on-foot (R) camera spin!
            if input.ringGlow >= 0.018 && input.motionEnergy < 0.014 {
                triangleTapHoldUntil = 0
                enterUnlockDoor(nowTs: input.nowTs, startAngle: 0.0)
                return Output(phase: .unlockDoor, statusZh: "🔓 [Clean] 偵測鎖環粉紅光 → 進入階段1解鎖", isLockpicking: true)
            }
            if input.motionEnergy < 0.008 && !keepTrianglePressed {
                boardingDoorStillAcc += dt
                let atCloseDoor = standingOut && input.vehicles.contains(where: { $0.w >= 0.48 && $0.y2 >= 0.65 })
                if atCloseDoor && boardingDoorStillAcc >= 0.55 {
                    // Live C54 fix: after 1.12s △ hold next to a locked car, GTA 6 freezes Jason at the window with a white (R) lockpick ring
                    // (glow stays 0.0 until (R) sweeps to the sweet spot!). Immediately enter `.unlockDoor` to sweep (R) 360°!
                    boardingWaitUntil = 0
                    boardingDoorStillAcc = 0
                    lastFrozenLockpickProbeAt = input.nowTs
                    enterUnlockDoor(nowTs: input.nowTs, startAngle: 0.0)
                    return Output(
                        phase: .unlockDoor,
                        statusZh: "🔓 [Clean] 長按 △ 後定格車窗（已開啟白色(R)鎖環）→ 立即進入階段1 (R) 掃描解鎖",
                        isLockpicking: true
                    )
                }
                if boardingDoorStillAcc >= 1.6 {
                    // Stood motionless with no boarding animation and no close car -> exit wait early so we walk closer immediately!
                    boardingWaitUntil = 0
                    boardingDoorStillAcc = 0
                }
            } else {
                boardingDoorStillAcc = 0
            }
            return Output(
                holdTriangle: keepTrianglePressed,
                phase: .findCar,
                statusZh: keepTrianglePressed ? "🚗 [Clean] 穩定按住 △ (0.22s) 觸發上車" : "🚗 [Clean] 等待上車/解鎖動畫中",
                intentStage: .approachCarDoor
            )
        }

        // Frozen-in-lockpick recovery (C54): if standing completely motionless right at a huge close car (`w >= 0.55`)
        // for >= 1.5s (e.g. AI restarted while already inside GTA 6's white (R) lockpick ring), sweep (R) immediately!
        if standingOut && input.motionEnergy < 0.008 && input.nowTs >= walkAwayUntil
            && input.vehicles.contains(where: { $0.w >= 0.55 && $0.y2 >= 0.65 })
            && (input.nowTs - lastFrozenLockpickProbeAt) >= 12.0 {
            frozenDoorLockAcc += dt
            if frozenDoorLockAcc >= 1.5 {
                frozenDoorLockAcc = 0
                lastFrozenLockpickProbeAt = input.nowTs
                enterUnlockDoor(nowTs: input.nowTs, startAngle: 0.0)
                return Output(
                    phase: .unlockDoor,
                    statusZh: "🔓 [Clean] 偵測定格於車門解鎖環 → 接管進入階段1 (R) 掃描解鎖",
                    isLockpicking: true
                )
            }
        } else {
            frozenDoorLockAcc = 0
        }

        // Prune 5-second rolling spatial memory of recently seen vehicles!
        recentSeenCars.removeAll { (input.nowTs - $0.ts) > 5.0 }

        // Priority 4: Track & approach best non-blacklisted passenger vehicle (ignore giant semi-trailers, tall box trucks & wall-window false positives!)
        let bestCar = input.vehicles
            .filter { v in
                let isGiantSemiTrailer = (v.w >= 0.52 && v.h >= 0.42 && v.y < 0.22)
                let isTallCommercialBoxTruck = (v.isCommercialTruck && (v.h >= 0.28 || v.h > v.w * 0.85))
                let isWallWindowFalsePositive = (v.confidence < 0.54 && (v.y < 0.25 || v.h >= 0.45))
                return !isGiantSemiTrailer && !isTallCommercialBoxTruck && !isWallWindowFalsePositive
                    && v.confidence >= 0.40 && v.w >= 0.08 && v.y2 >= 0.44
                    && !blacklistedSectors.contains(where: { abs($0.cx - v.cx) < 0.22 })
            }
            .max(by: { a, b in
                // C65: Strictly prefer sellable passenger cars (`car`) over pickups (`truck`) when both are visible!
                if a.isCommercialTruck != b.isCommercialTruck {
                    return a.isCommercialTruck && !b.isCommercialTruck
                }
                return (a.w * a.h) < (b.w * b.h)
            })

        if let car = bestCar {
            // Record genuine high-confidence ground vehicles in 5-second short-term spatial memory (never store low-conf wall/window flickers!)
            if car.confidence >= 0.55 && car.y >= 0.22 && (car.w >= 0.11 || car.y2 >= 0.56) {
                recentSeenCars.append(ShortTermCarMemoryEntry(ts: input.nowTs, cx: car.cx, w: car.w, y2: car.y2))
                if recentSeenCars.count > 40 { recentSeenCars.removeFirst(recentSeenCars.count - 40) }
            }
            carRescanUntil = 0
            carRescanStartedAt = 0
            let errX = max(-1.0, min(1.0, (car.cx - 0.50) * 2.2))
            // Require car to be BOTH centered in front of Jason AND genuinely close before tapping △!
            // C58: If Jason is physically wedged against a side fender (`w >= 0.28 && y2 >= 0.78`) with zero motion for >= 1.2s,
            // treat as `closeToDoor = true` so we immediately attempt △ (or blacklist & move on instead of stalling forever!).
            if car.w >= 0.28 && car.y2 >= 0.78 && input.motionEnergy < 0.010 {
                wedgedAtCarAcc += dt
            } else {
                wedgedAtCarAcc = 0
            }
            let closeToDoor = (abs(car.cx - 0.50) <= 0.25 && (car.w >= 0.30 || (car.w >= 0.22 && car.y2 >= 0.72)))
                || (wedgedAtCarAcc >= 1.2 && car.w >= 0.28 && car.y2 >= 0.78)
            if closeToDoor && standingOut && (input.nowTs - lastTriangleAt) >= 1.8 {
                triangleAttemptsOnCar += 1
                if triangleAttemptsOnCar >= 3 {
                    // Unreachable / prop vehicle -> blacklist, clear memory for this spot, roll back to explore!
                    blacklistedSectors.append((cx: car.cx, expiresAt: input.nowTs + 25.0))
                    recentSeenCars.removeAll()
                    carRescanCooldownUntil = input.nowTs + 3.0
                    triangleAttemptsOnCar = 0
                    avoidWallDir = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
                    avoidWallUntil = input.nowTs + 2.0
                    walkAwayUntil = input.nowTs + 6.0
                    return Output(
                        lx: Int16((avoidWallDir * 26000.0).rounded()), ly: -28000,
                        rx: Int16((avoidWallDir * 12000.0).rounded()),
                        holdCross: false, phase: .findCar,
                        statusZh: "🚧 [Clean] 此車無法互動 → 封鎖並意圖退回探索找下一台",
                        intentStage: .exploreFindCar
                    )
                }
                lastTriangleAt = input.nowTs
                // Hold △ for 1.12s (not 0.22s!) so locked parked cars showing only the floating purple door keyhole ring
                // fill 100% into Stage-1 lockpick even if OCR misses text, while unlocked cars board cleanly!
                triangleTapHoldUntil = input.nowTs + 1.12
                boardingWaitUntil = input.nowTs + 3.0
                boardingDoorStillAcc = 0
                return Output(
                    tapTriangle: true, holdTriangle: true, phase: .findCar,
                    statusZh: "🚗 [Clean] 貼近車門 (w=\(Int(car.w * 100))%) → 長按 △ (1.12s) 觸發上車/鎖環",
                    intentStage: .approachCarDoor
                )
            }
            // C62: Approach-obstacle deadlock breaker — if a bollard/fence/pillar/wall blocks Jason while approaching
            // a mid-distance car (!closeToDoor) with low motion or close center obstacle for >= 2.2s, step back & detour around!
            if !closeToDoor && (input.motionEnergy < 0.012 || input.depthOpenC < 0.30) {
                approachStuckAcc += dt
                if approachStuckAcc >= 2.2 {
                    approachStuckAcc = 0
                    blacklistedSectors.append((cx: car.cx, expiresAt: input.nowTs + 22.0))
                    recentSeenCars.removeAll()
                    carRescanCooldownUntil = input.nowTs + 3.5
                    avoidWallDir = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
                    avoidWallUntil = input.nowTs + 2.8
                    return Output(
                        lx: Int16((avoidWallDir * 24000.0).rounded()), ly: 18000,
                        rx: Int16((avoidWallDir * 14500.0).rounded()),
                        holdCross: false, phase: .findCar,
                        statusZh: "🚧 [Clean] 逼近車輛遭柱體/圍籬阻擋 (2.2s) → 退步繞開改道",
                        intentStage: .exploreFindCar
                    )
                }
            } else {
                approachStuckAcc = 0
            }
            let lxCmd = Int16((errX * 26000.0).rounded())
            let rxCmd = Int16((errX * 11500.0).rounded())
            // Decelerate smoothly as we close in (drop sprint at w>=0.14 and slow walk at w>=0.20) so Jason NEVER
            // overshoots past the car door due to sprint momentum or vaults onto the hood!
            let runNow = (car.w < 0.14 && car.y2 < 0.62) && ((sprintCounter % 18) < 13)
            let walkLy: Int16 = (car.w >= 0.20) ? -19000 : (car.w >= 0.14 ? -24000 : -30000)
            return Output(
                lx: lxCmd, ly: walkLy, rx: rxCmd, ry: 0,
                holdCross: runNow, holdR1: false, phase: .findCar,
                statusZh: "🏃 [Clean] 鎖定車輛逼近 (w=\(Int(car.w * 100))%, err=\(String(format: "%+.2f", errX)))",
                intentStage: .approachCarDoor
            )
        }

        // Priority 4.5: 5-Second Short-Term Object Memory -> STOP forward inertia & pan (R) smoothly so BEV stays locked!
        approachStuckAcc = 0
        if input.nowTs < carRescanUntil {
            let scanEl = input.nowTs - carRescanStartedAt
            // Slower smooth camera pan (12500..14500 instead of 23500..28000) so BEV rotation & YOLO stay 100% synced!
            let panSpeed: Double = (scanEl < 1.5) ? 12500.0 : 14500.0
            let rxScan = Int16((carRescanDir * panSpeed).rounded())
            let phaseTag = (scanEl < 1.5) ? "慢速回掃" : "平穩轉身搜尋"
            // Anti-blink hysteresis: keep `.approachCarDoor` for first 0.65s so 1-frame YOLO blinks don't flip-flop intent!
            let stageNow: CleanIntentStage = (scanEl < 0.65) ? .approachCarDoor : .rescanNearbyCar
            return Output(
                lx: 0, ly: 0, rx: rxScan, ry: 0,
                holdCross: false, phase: .findCar,
                statusZh: "🔄 [Clean] 5秒短期記憶附近有車 → 停步慢轉視角(R)\(phaseTag) (\(String(format: "%.1f", scanEl))/3.2s)",
                intentStage: stageNow
            )
        }
        if carRescanStartedAt > 0 && input.nowTs >= carRescanUntil {
            carRescanStartedAt = 0
            carRescanUntil = 0
            recentSeenCars.removeAll()
            carRescanCooldownUntil = input.nowTs + 4.5
        }
        if input.nowTs >= carRescanCooldownUntil,
           let lastCar = recentSeenCars.last,
           (input.nowTs - lastCar.ts) <= 5.0,
           (lastCar.w >= 0.11 || lastCar.y2 >= 0.56) {
            carRescanStartedAt = input.nowTs
            carRescanUntil = input.nowTs + 3.2
            carRescanDir = (lastCar.cx >= 0.50) ? 1.0 : -1.0
            let rxScan = Int16((carRescanDir * 12500.0).rounded())
            let stageNow: CleanIntentStage = ((input.nowTs - lastCar.ts) < 0.65) ? .approachCarDoor : .rescanNearbyCar
            return Output(
                lx: 0, ly: 0, rx: rxScan, ry: 0,
                holdCross: false, phase: .findCar,
                statusZh: "🔄 [Clean] 5秒前發現車輛 (\(String(format: "%.1fs", input.nowTs - lastCar.ts))前・\(carRescanDir > 0 ? "右側" : "左側")) → 停步慢轉(R)回頭重掃",
                intentStage: stageNow
            )
        }

        // Priority 4.6: 360° World-Memory Short-Term Goal Loop (Off-Screen Car Navigation strictly avoiding RED walls!)
        // Even when the remembered car is currently behind or beside Jason (NOT visible on screen),
        // route through BLANK 25cm BEV cells around red walls to turn toward and walk right up to that car!
        if input.enableBEVFeedback && input.shortTermGoalActive {
            let gLat = input.shortTermGoalLatM
            let gDist = input.shortTermGoalDistM
            let totalDist = hypot(gLat, gDist)
            let bearingRad = atan2(gLat, gDist)
            let bearingDeg = bearingRad * 180.0 / Double.pi
            if gDist <= 0.4 || abs(bearingDeg) >= 38.0 {
                // Car is behind or to the side -> rotate smoothly in place toward remembered car (no walking into red walls!)
                let turnSign: Double = (gLat >= 0) ? 1.0 : -1.0
                return Output(
                    lx: 0, ly: 0, rx: Int16((turnSign * 22000.0).rounded()), ry: 0,
                    holdCross: false, phase: .findCar,
                    statusZh: String(format: "🎯🔄 [極短期目標] 記憶車(%@・%.1fm・%+.0f°)在畫面外 → 原地轉(R)對準目標車", input.shortTermGoalLabel, totalDist, bearingDeg),
                    intentStage: .rescanNearbyCar
                )
            } else {
                // Follow 25cm BFS blank-cell path (`shortTermGoalSteerX`) strictly avoiding RED walls!
                let pathSteer = max(-0.85, min(0.85, input.shortTermGoalSteerX))
                let lxPath = Int16((pathSteer * 26000.0).rounded())
                let rxPath = Int16((pathSteer * 13000.0).rounded())
                return Output(
                    lx: lxPath, ly: -25000, rx: rxPath, ry: 0,
                    holdCross: false, phase: .findCar,
                    statusZh: String(format: "🎯🚶 [極短期目標] 避紅牆沿空白格走向記憶車(%@・%.1fm)", input.shortTermGoalLabel, totalDist),
                    intentStage: .approachCarDoor
                )
            }
        }

        // Priority 5: No car visible -> patrol along GPS/minimap road with Depth3D wall/fence/hedge avoidance
        triangleAttemptsOnCar = 0
        let hasOnFootGPS = input.purePursuitDetected || input.gpsDetected
        let gpsOnFootSteer = max(-1.0, min(1.0, input.purePursuitDetected ? input.purePursuitSteer : input.gpsNearOffset))
        let boxedInByHedge = (input.depthOpenL <= 0.22 && input.depthOpenR <= 0.22 && input.depthOpenC <= 0.58)
        // C70: Own-body center depth immunity — when BOTH sides are wide open (>= 0.72) and moving smoothly,
        // a low depthOpenC is just Jason's own hoodie/head in center, NOT a wall! Never back up into the camera lens!
        let ownBodyFalseWall = (input.depthOpenL >= 0.72 && input.depthOpenR >= 0.72 && input.motionEnergy >= 0.010 && !boxedInByHedge)
        let realWallAhead = ((input.depthOpenC < 0.46 && !ownBodyFalseWall) || boxedInByHedge)
        if realWallAhead && input.nowTs >= avoidWallUntil {
            // If STILL facing a wall/hedge right after a turn (<1.8s), KEEP turning in the SAME direction (zero left-right oscillation!)
            if (input.nowTs - lastAvoidWallEndedAt) >= 1.8 {
                if hasOnFootGPS && abs(input.depthOpenR - input.depthOpenL) < 0.15 && abs(gpsOnFootSteer) >= 0.15 {
                    avoidWallDir = (gpsOnFootSteer >= 0) ? 1.0 : -1.0
                } else {
                    avoidWallDir = (input.depthOpenR >= input.depthOpenL) ? 1.0 : -1.0
                }
                avoidWallUntil = input.nowTs + 1.5
            } else {
                avoidWallUntil = input.nowTs + 2.0
            }
        }
        // C70: Exit avoidWall early once center depth opens wide (>= 0.58) instead of spinning blindly for 2 full seconds!
        if input.nowTs < avoidWallUntil && input.depthOpenC >= 0.58 && !boxedInByHedge {
            avoidWallUntil = 0
        }
        if input.nowTs < avoidWallUntil {
            lastAvoidWallEndedAt = input.nowTs
            // C70 + C78: Universal downward-pitch camera recovery — STRICTLY GUARDED by `skyRatio < 0.45`
            // so bright white clouds (`depthC < 0.34, skyRatio = 0.84`) NEVER trigger an upward `ry = -28000` zenith feedback loop!
            let looksPitchedDown = input.vehicles.isEmpty && input.skyRatio < 0.45 && (
                input.depthOpenC < 0.34
                || (input.depthOpenC < 0.42 && input.depthOpenL < 0.42 && input.depthOpenR < 0.42)
            )
            if looksPitchedDown && (input.nowTs - lastCameraLiftAt) >= 6.0 {
                groundLookAcc += dt
                if groundLookAcc >= 2.5 {
                    groundLookAcc = 0
                    avoidWallUntil = 0
                    lastCameraLiftAt = input.nowTs
                    cameraLiftUntil = input.nowTs + 1.0
                    return Output(
                        lx: 0, ly: -20000, rx: 0, ry: -28000,
                        holdCross: false, phase: .findCar,
                        statusZh: "📷 [Clean] 偵測鏡頭俯視地面造成假避牆 → 上推右搖桿(R)抬回水平視角",
                        intentStage: .exploreFindCar
                    )
                }
            } else {
                groundLookAcc = max(0, groundLookAcc - dt * 0.5)
            }
            // NEVER ram forward into a close wall/hedge: step backward when depthOpenC < 0.36 or boxed-in hedge, pivot smoothly otherwise!
            let wallLy: Int16 = (input.depthOpenC < 0.36 || boxedInByHedge) ? 18000 : 0
            return Output(
                lx: Int16((avoidWallDir * 24000.0).rounded()), ly: wallLy,
                rx: Int16((avoidWallDir * 14500.0).rounded()),
                holdCross: false, phase: .findCar,
                statusZh: "🧱 [Clean] Depth3D 避牆/樹叢退步轉向開闊馬路找車",
                intentStage: .exploreFindCar
            )
        }
        groundLookAcc = max(0, groundLookAcc - dt * 0.5)
        // C68: When Pay 'n' Spray GPS route is active on foot, follow GPS out of empty dead-end parking lots onto main streets!
        let roadSteer: Double
        if hasOnFootGPS {
            roadSteer = max(-0.78, min(0.78, gpsOnFootSteer * 0.55 + input.minimapRoadSteerX * 0.25 + (input.depthOpenR - input.depthOpenL) * 0.20))
        } else {
            roadSteer = max(-0.75, min(0.75, input.minimapRoadSteerX * 0.55 + (input.depthOpenR - input.depthOpenL) * 0.45))
        }
        return Output(
            lx: Int16((roadSteer * 24000.0).rounded()), ly: -31000,
            rx: Int16((roadSteer * 11000.0).rounded()),
            holdCross: (input.depthOpenC >= 0.58) && ((sprintCounter % 18) < 13), phase: .findCar,
            statusZh: hasOnFootGPS ? "🏃 [Clean] 沿導航主幹道奔跑尋找停放車輛" : "🏃 [Clean] 沿馬路奔跑尋找停放車輛",
            intentStage: .exploreFindCar
        )
    }

    // MARK: - STATE 2: STAGE-1 DOOR UNLOCK / KEY-CLONER

    private func enterUnlockDoor(nowTs: TimeInterval, startAngle: Double) {
        phase = .unlockDoor
        phaseStartedAt = nowTs
        lockpickCtrl.reset(startingAngle: startAngle)
        sweetSpotHoldSec = 0
        postGlowDropSec = 0
    }

    private func stepUnlockDoor(_ input: Input, dt: Double) -> Output {
        let elapsed = input.nowTs - phaseStartedAt
        let out = lockpickCtrl.step(redGlow: input.ringGlow)

        if input.ringGlow >= 0.015 {
            sweetSpotHoldSec += dt
            postGlowDropSec = 0
        } else if sweetSpotHoldSec >= 0.42 && input.ringGlow < 0.005 {
            postGlowDropSec += dt
        }

        let unlockedNow = (sweetSpotHoldSec >= 0.42 && postGlowDropSec >= 0.20)
        if unlockedNow {
            enterStartEngine(nowTs: input.nowTs, settleSec: 3.4)
            return Output(
                phase: .startEngine,
                statusZh: "✅ [Clean] 階段1無聲解鎖成功（鎖定 \(String(format: "%.1fs", sweetSpotHoldSec))）→ 等待入座點火",
                isInVehicle: true
            )
        }

        // Hard safety caps: empty 415° sweep OR stuck glow >= 4.2s OR 9.5s total -> abort & blacklist!
        let sweptEmpty = lockpickCtrl.noGlowSweepRad > (Double.pi * 2.0 * 1.15)
        let hardAbort = sweptEmpty || sweetSpotHoldSec >= 4.2 || elapsed >= 9.5
        if hardAbort {
            phase = .findCar
            phaseStartedAt = input.nowTs
            blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 22.0))
            cameraLiftUntil = input.nowTs + 0.45
            lastCameraLiftAt = input.nowTs
            boardingWaitUntil = 0
            triangleAttemptsOnCar = 0
            return Output(
                lx: 0, ly: -18000, rx: 0, ry: -24000,
                phase: .findCar,
                statusZh: "🛡️ [Clean] 階段1無鎖環/逾時熔斷 → 抬起鏡頭改找下一台車"
            )
        }

        return Output(
            rx: out.x, ry: out.y,
            phase: .unlockDoor,
            statusZh: "🔓 [Clean] 階段1 (R) 解鎖 [\(out.angleDeg)°] glow=\(String(format: "%.1f%%", input.ringGlow * 100))",
            isLockpicking: true
        )
    }

    // MARK: - STATE 3: PHYSICAL ENGINE PROBE + STAGE-2 (R) BOTTOM-ARC HOTWIRE

    private func enterStartEngine(nowTs: TimeInterval, settleSec: Double) {
        phase = .startEngine
        phaseStartedAt = nowTs
        doorSettleUntil = nowTs + settleSec
        engineProbeStartedAt = 0
        engineProbeMovingAcc = 0
        engineProbeTriedReverse = false
        engineHotwireActive = false
        engineHotwireStartedAt = 0
        engineProbeFailures = 0
        didMidDriveHotwireRecovery = false
        triedSeatSwitchFallback = false
        inCarConfirmAcc = 2.0
        onFootConfirmAcc = 0
    }

    private func stepStartEngine(_ input: Input, dt: Double, standingOut: Bool) -> Output {
        // C69: If standing outside while Stage-2 (R) hotwire was running, abort immediately AND lift camera horizon
        // so the bottom-arc (ry > 0) sweep NEVER leaves the on-foot camera pitched straight down at the pavement!
        if standingOut && ((engineHotwireActive && onFootConfirmAcc >= 0.35) || (onFootConfirmAcc >= 0.85 && input.nowTs > doorSettleUntil)) {
            let hadHotwirePitch = engineHotwireActive
            engineHotwireActive = false
            phase = .findCar
            phaseStartedAt = input.nowTs
            if hadHotwirePitch {
                lastCameraLiftAt = input.nowTs
                cameraLiftUntil = input.nowTs + 1.0
                return Output(
                    lx: 0, ly: -18000, rx: 0, ry: -28000,
                    phase: .findCar,
                    statusZh: "📷 [Clean] 偵測車外誤觸點火 → 中止並上抬鏡頭回正找車"
                )
            }
            return Output(phase: .findCar, statusZh: "🚶 [Clean] 偵測仍在車外 → 返回找車")
        }

        // Passenger-seat auto-slide: if seated in passenger seat ("換座位 →"), press D-Pad Right to move to driver's seat!
        if input.nowTs < seatSwitchHoldUntil {
            return Output(
                tapDpadRight: true, phase: .startEngine,
                statusZh: "💺 [Clean] 偵測副駕駛座「換座位 →」→ 按十字鍵右滑入駕駛座",
                isInVehicle: true
            )
        }
        if Self.isPassengerSeatPrompt(input.ocrLines) && (input.nowTs - lastSeatSwitchAt) >= 1.8 {
            lastSeatSwitchAt = input.nowTs
            seatSwitchHoldUntil = input.nowTs + 0.22
            doorSettleUntil = max(doorSettleUntil, input.nowTs + 1.4)
            return Output(
                tapDpadRight: true, phase: .startEngine,
                statusZh: "💺 [Clean] 偵測副駕駛座「換座位 →」→ 按十字鍵右滑入駕駛座",
                isInVehicle: true
            )
        }

        // C78: 1★ Anti-Hotwire Fast Escape — when cops are chasing/pulling us out (wantedStars >= 1 or OCR "投降"),
        // carjacked vehicles are almost always ALREADY running! Floor high-power R2=225 immediately and transition after 0.18s motion!
        let policeUrgent = input.wantedStars >= 1 || input.ocrLines.contains(where: { $0.contains("投降") })

        // 3a: Wait calmly for door-closing animation while ALREADY locking camera behind car via RX closed-loop!
        if input.nowTs < doorSettleUntil {
            let settleLock = computeTailLockRx(
                arrowDeg: input.purePursuitArrowDeg,
                arrowDetected: input.purePursuitArrowDetected,
                dt: dt,
                allowed: true
            )
            if policeUrgent {
                return Output(
                    rx: settleLock.rx,
                    r2: 225,
                    tailLockActive: settleLock.active,
                    tailLockArrowDeg: input.purePursuitArrowDeg,
                    phase: .startEngine,
                    statusZh: "🚨🚗 [Clean] 警察逼近！入座同步全油門＋鎖尾逃離 (\(String(format: "%.1fs", doorSettleUntil - input.nowTs)))",
                    isInVehicle: true
                )
            }
            return Output(
                rx: settleLock.rx,
                tailLockActive: settleLock.active,
                tailLockArrowDeg: input.purePursuitArrowDeg,
                phase: .startEngine,
                statusZh: "🚗 [Clean] 等待入座關門＋預鎖尾（剩 \(String(format: "%.1fs", doorSettleUntil - input.nowTs))・箭頭\(Int(input.purePursuitArrowDeg))°）",
                isInVehicle: true
            )
        }

        // 3c: Stage-2 (R) Ignition Hotwire Sweep (starts on bottom half-moon 20°..160° first!)
        if engineHotwireActive {
            let el = input.nowTs - engineHotwireStartedAt
            let out = lockpickCtrl.step(redGlow: input.ringGlow)
            if input.ringGlow >= 0.015 {
                sweetSpotHoldSec += dt
                postGlowDropSec = 0
            } else if sweetSpotHoldSec >= 0.38 && input.ringGlow < 0.005 {
                postGlowDropSec += dt
            }
            let ignitedNow = (sweetSpotHoldSec >= 0.38 && postGlowDropSec >= 0.20)
            let finishedSweep = lockpickCtrl.noGlowSweepRad > (Double.pi * 2.0 * 1.15) || sweetSpotHoldSec >= 4.2 || el >= 7.5
            if ignitedNow || finishedSweep {
                engineHotwireActive = false
                engineProbeStartedAt = input.nowTs
                engineProbeMovingAcc = 0
                return Output(
                    phase: .startEngine,
                    statusZh: ignitedNow ? "✅ [Clean] 階段2點火完成 → 物理油門測試確認移動" : "🔑 [Clean] 階段2掃描結束 → 物理油門測試確認移動",
                    isInVehicle: true
                )
            }
            return Output(
                rx: out.x, ry: out.y,
                phase: .startEngine,
                statusZh: "🔑 [Clean] 階段2車內 (R) 點火 [\(out.angleDeg)°] glow=\(String(format: "%.1f%%", input.ringGlow * 100))",
                isInVehicle: true,
                isLockpicking: true
            )
        }

        // 3b-fast: If neon-pink Stage-2 (R) hotwire ring is ALREADY glowing on screen (and NOT standing outside!), start hotwire immediately!
        if !standingOut && input.ringGlow >= 0.015 {
            engineHotwireActive = true
            engineHotwireStartedAt = input.nowTs
            engineProbeTriedReverse = false
            lockpickCtrl.reset(startingAngle: 0.35)
            sweetSpotHoldSec = 0
            postGlowDropSec = 0
            return Output(
                phase: .startEngine,
                statusZh: "🔑 [Clean] 偵測階段2粉紅點火環 → 立即啟動 (R) 精準點火",
                isInVehicle: true,
                isLockpicking: true
            )
        }

        // 3b: Physical 2-direction motion probe (forward 0.85s -> if blocked by guardrail, try reverse 0.80s BEFORE assuming dead engine!)
        if engineProbeStartedAt <= 0 {
            engineProbeStartedAt = input.nowTs
            engineProbeMovingAcc = 0
            engineProbeTriedReverse = false
        }
        let probeEl = input.nowTs - engineProbeStartedAt
        let frontBlocked = input.depthOpenC < 0.24 || input.frontCollisionRisk || Self.hasBlockingVehicleAhead(input.vehicles)
        let probeReverseNow = frontBlocked || engineProbeTriedReverse
        if input.motionEnergy >= 0.018 {
            engineProbeMovingAcc += dt
        } else {
            engineProbeMovingAcc = max(0, engineProbeMovingAcc - dt * 0.5)
        }
        let confirmMoveThreshold: Double = policeUrgent ? 0.18 : 0.38
        if engineProbeMovingAcc >= confirmMoveThreshold {
            // Physically verified the vehicle moved under throttle/reverse -> ENGINE IS RUNNING!
            enterDriveToDropOff(nowTs: input.nowTs, startWithReverse: probeReverseNow, openL: input.depthOpenL, openR: input.depthOpenR)
            return Output(
                r2: probeReverseNow ? 0 : (policeUrgent ? 225 : 122),
                l2: probeReverseNow ? (policeUrgent ? 215 : 155) : 0,
                phase: .driveToDropOff,
                statusZh: policeUrgent ? "🚨🚗 [Clean] 通緝車輛已發動 → 全油門突圍甩警！" : "🚗 [Clean] 物理確認引擎已發動 → 開始穩健駕車前往投放點",
                isInVehicle: true
            )
        }
        if !probeReverseNow && probeEl >= 0.85 {
            // Forward probe motionless (could be nose against a guardrail!) -> test reverse before hotwiring!
            engineProbeTriedReverse = true
            engineProbeStartedAt = input.nowTs
            engineProbeMovingAcc = 0
            return Output(
                lx: input.depthOpenR >= input.depthOpenL ? -20000 : 20000,
                r2: 0, l2: 165,
                phase: .startEngine,
                statusZh: "🚗 [Clean] 前進未動（疑似頂護欄）→ 切換倒車測試引擎",
                isInVehicle: true
            )
        }
        if probeReverseNow && probeEl >= 0.85 {
            engineProbeFailures += 1
            if engineProbeFailures == 2 && !triedSeatSwitchFallback && sweetSpotHoldSec < 0.1 {
                // Curb-side boarding often places protagonist in the passenger seat ("換座位 →")!
                // If Stage-2 hotwire found zero glow, tap D-Pad Right once to slide into the driver's seat before abandoning!
                triedSeatSwitchFallback = true
                lastSeatSwitchAt = input.nowTs
                seatSwitchHoldUntil = input.nowTs + 0.22
                doorSettleUntil = input.nowTs + 0.95
                engineProbeStartedAt = 0
                engineProbeMovingAcc = 0
                engineProbeTriedReverse = false
                return Output(
                    tapDpadRight: true, phase: .startEngine,
                    statusZh: "💺 [Clean] 進退未動且無點火環（疑似副駕座）→ 按十字鍵右(→)滑入駕駛座再試發動",
                    isInVehicle: true
                )
            }
            if engineProbeFailures >= 3 {
                // Truly immobilized / wedged vehicle after 2 full hotwire retries -> exit via △ and pick another car
                phase = .findCar
                phaseStartedAt = input.nowTs
                blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 25.0))
                boardingWaitUntil = input.nowTs + 0.30
                triangleTapHoldUntil = input.nowTs + 0.22
                return Output(
                    tapTriangle: true, holdTriangle: true, phase: .findCar,
                    statusZh: "🚨 [Clean] 車輛點火測試失敗 → 按 △ 下車換車"
                )
            }
            if standingOut {
                phase = .findCar
                phaseStartedAt = input.nowTs
                return Output(phase: .findCar, statusZh: "🚶 [Clean] 偵測仍在車外（禁止車外掃描點火）→ 返回找車")
            }
            // Start Stage-2 (R) hotwire sweep at bottom-right (0.35 rad ≈ 20° -> sweeps right through GTA 6's bottom half-moon arc!)
            engineHotwireActive = true
            engineHotwireStartedAt = input.nowTs
            engineProbeTriedReverse = false
            lockpickCtrl.reset(startingAngle: 0.35)
            sweetSpotHoldSec = 0
            postGlowDropSec = 0
            return Output(
                phase: .startEngine,
                statusZh: "🔑 [Clean] 進退皆未動 → 啟動階段2 (R) 底部半圓點火掃描",
                isInVehicle: true,
                isLockpicking: true
            )
        }

        // Execute gentle probe (or FULL escape throttle under 1★ police threat!) while actively locking camera behind car!
        let probeSteer: Int16 = probeReverseNow ? (input.depthOpenR >= input.depthOpenL ? -22000 : 22000) : 0
        let probeR2: UInt8 = probeReverseNow ? 0 : (policeUrgent ? 225 : 135)
        let probeL2: UInt8 = probeReverseNow ? (policeUrgent ? 215 : 165) : 0
        let startTailLock = computeTailLockRx(
            arrowDeg: input.purePursuitArrowDeg,
            arrowDetected: input.purePursuitArrowDetected,
            dt: dt,
            allowed: !probeReverseNow && !engineHotwireActive
        )
        return Output(
            lx: probeSteer,
            rx: startTailLock.rx,
            r2: probeR2,
            l2: probeL2,
            tailLockActive: startTailLock.active,
            tailLockArrowDeg: input.purePursuitArrowDeg,
            phase: .startEngine,
            statusZh: policeUrgent
                ? (probeReverseNow ? "🚨🚗 [Clean] 警察逼近！全力倒車突圍 (\(String(format: "%.1f", probeEl))s)" : "🚨🚗 [Clean] 警察逼近！全力踩油門脫離 (\(String(format: "%.1f", probeEl))s)")
                : (probeReverseNow ? "🚗 [Clean] 倒車測試引擎 (\(String(format: "%.1f", probeEl))s)" : "🚗 [Clean] 油門測試引擎＋鎖尾 (\(String(format: "%.1f", probeEl))s・箭頭\(Int(input.purePursuitArrowDeg))°)"),
            isInVehicle: true
        )
    }

    // MARK: - STATE 4: CLEAN OBSTACLE-AWARE DRIVING TO 蘭迪 / 摩西

    private func enterDriveToDropOff(nowTs: TimeInterval, startWithReverse: Bool, openL: Double, openR: Double) {
        phase = .driveToDropOff
        phaseStartedAt = nowTs
        smoothedSteer = 0.0
        cteFiltM = 0.0
        prevThetaPPRad = 0.0
        dErrFilt = 0.0
        vEstMps = 0.0
        aEngEst = 0.0
        aBrkEst = 0.0
        deltaWheelEst = 0.0
        yawRateEst = 0.0
        lastDriveR2 = 0
        lastDriveL2 = 0
        driveStuckAcc = 0.0
        didMidDriveHotwireRecovery = false
        consecutiveFailedReverses = 0
        drivingClearAcc = 0.0
        carGyroYawDeg = 0.0
        rearViewAnchored = false
        lastHornAt = -999.0
        hornHoldUntil = 0.0
        // Immediately trigger clean double-tap R3 on vehicle boarding to snap & lock rear-view camera behind car!
        r3DoubleTapStartedAt = nowTs
        lastR3RecenterAt = nowTs
        carGyroYawAtLastRecenter = 0.0
        engineConfirmedRunning = false
        postReverseEscapeUntil = 0
        lastReverseEndedAt = -999.0
        noRouteSince = 0
        if startWithReverse {
            reverseActive = true
            reverseStartedAt = nowTs
            reverseDir = (openR >= openL) ? -1.0 : 1.0
            reversePeakMotion = 0.0
        } else {
            reverseActive = false
        }
    }

    private func stepDriveToDropOff(_ input: Input, dt: Double, standingOut: Bool) -> Output {
        // Only return to on-foot if protagonist is genuinely confirmed standing outside!
        // In `cityCruiseMode`, hold Same-Car Lock strictly (require >= 3.5s confirmed on foot before ever releasing car lock!).
        let onFootExitThreshold: Double = cityCruiseMode ? 3.5 : 1.0
        if standingOut && onFootConfirmAcc >= onFootExitThreshold {
            phase = .findCar
            phaseStartedAt = input.nowTs
            hasMarkedSprayShopThisVehicle = false
            occupancyGridDriver.reset()
            lastGridDriverOutput = nil
            return Output(phase: .findCar, statusZh: "🚶 [Clean] 已下車 → 重新找車")
        }

        // C74: Passenger-seat auto-slide ALSO works inside `driveToDropOff` (e.g., after map-return or open-door passenger boarding)!
        if input.nowTs < seatSwitchHoldUntil {
            return Output(
                tapDpadRight: true, phase: .driveToDropOff,
                statusZh: "💺 [Clean] 駕車偵測副駕駛座「換座位 →」→ 按十字鍵右滑入駕駛座",
                isInVehicle: true
            )
        }
        if Self.isPassengerSeatPrompt(input.ocrLines) && (input.nowTs - lastSeatSwitchAt) >= 1.8 {
            lastSeatSwitchAt = input.nowTs
            seatSwitchHoldUntil = input.nowTs + 0.22
            return Output(
                tapDpadRight: true, phase: .driveToDropOff,
                statusZh: "💺 [Clean] 駕車偵測副駕駛座「換座位 →」→ 按十字鍵右滑入駕駛座",
                isInVehicle: true
            )
        }

        // Request VLMMapSearch for nearest Pay 'n' Spray (`給點顏色噴漆店`) if:
        //  (a) we have NOT yet marked a Pay 'n' Spray for THIS stolen vehicle (even if a stale non-spray cyan line exists!), OR
        //  (b) we lost our GPS route (`!hasRoute`) while driving at 0★ and are not right outside the spray bay (<=35m).
        // Never fires while an angry NPC is dragging the player out (`!standingOut && onFootConfirmAcc < 0.15`).
        let distNow = input.gpsDistanceMeters ?? 9999.0
        let hasActiveDistance = (distNow > 1.0 && distNow < 4000.0)
        let hasRoute = input.purePursuitDetected || hasActiveDistance || (hasMarkedSprayShopThisVehicle && input.gpsDetected)
        let justArrivedNearShop = (distNow > 1.0 && distNow <= 95.0)
        let safeSeatedForMap = !standingOut && onFootConfirmAcc < 0.15 && (drivingClearAcc >= 0.8 || (input.nowTs - phaseStartedAt) >= 3.0)
        let needsSprayWaypointNow = !hasMarkedSprayShopThisVehicle || !hasRoute
        let requiredNoRouteSec: Double = hasMarkedSprayShopThisVehicle ? 12.0 : 2.5
        let requiredCooldownSec: Double = hasMarkedSprayShopThisVehicle ? 150.0 : 30.0
        // In `city_cruise` mode: auto-detect missing GPS waypoint (or arrival <=45m) and request auto-set far waypoint!
        var needMapNow = false
        let hasCityRoute = input.purePursuitDetected || input.gpsDetected || (distNow > 45.0 && distNow < 4000.0)
        if cityCruiseMode && !hasCityRoute && input.wantedStars == 0 && safeSeatedForMap {
            if noRouteSince <= 0 { noRouteSince = input.nowTs }
            if (input.nowTs - noRouteSince) >= 3.5 && (input.nowTs - lastMapRequestAt) >= 45.0 {
                lastMapRequestAt = input.nowTs
                noRouteSince = 0
                needMapNow = true
            }
        } else if !cityCruiseMode && needsSprayWaypointNow && !justArrivedNearShop && input.wantedStars == 0 && safeSeatedForMap {
            if noRouteSince <= 0 { noRouteSince = input.nowTs }
            if (input.nowTs - noRouteSince) >= requiredNoRouteSec && (input.nowTs - lastMapRequestAt) >= requiredCooldownSec {
                lastMapRequestAt = input.nowTs
                noRouteSince = 0
                needMapNow = true
            }
        } else {
            noRouteSince = 0
        }

        // Track clean cruising progress to reset failed-reverse counter (after >= 1.5s of sustained physical forward motion!)
        // Once confirmed running, lock `engineConfirmedRunning = true` so we NEVER waste 25s re-running Stage-2 (R) hotwire!
        if !rearViewAnchored {
            rearViewAnchored = true
            carGyroYawDeg = input.purePursuitArrowDetected ? input.purePursuitArrowDeg : 0.0
        }
        // C73: Ignore R3 camera-snap frames (within 0.45s of lastR3RecenterAt) when confirming engine running via motionEnergy!
        let notR3Snap = (input.nowTs - lastR3RecenterAt) >= 0.45
        if !reverseActive && notR3Snap && input.motionEnergy >= 0.020 {
            drivingClearAcc += dt
            if drivingClearAcc >= 1.1 {
                consecutiveFailedReverses = 0
                engineConfirmedRunning = true
                didMidDriveHotwireRecovery = true
            }
        } else if notR3Snap {
            drivingClearAcc = max(0, drivingClearAcc - dt * 0.8)
        }

        // --- A. PROGRESSIVE 2-PHASE REVERSE-OUT ---
        // Attempt 1: L2=185, moderate steer ±24000 for 1.55s (0.6s shift + 0.95s clean 4-5m backout, clears curbs WITHOUT 180° drift spin!)
        // Attempt 2+: L2=195 for 2.15s with open-side-aware steering (only flip on 3rd+ consecutive fail) so wedged walls ALWAYS break free!
        // Phase 2 rollout (1.35s) steers AWAY from the obstacle that just trapped us (NEVER back into the same wall via GPS/turn-banner!),
        // followed by a 2.2s `postReverseEscapeUntil` window where turn-banner is suppressed and Depth3D open-space leads the car back to the road.
        if reverseActive {
            let el = input.nowTs - reverseStartedAt
            if input.motionEnergy > reversePeakMotion { reversePeakMotion = input.motionEnergy }
            let revPhaseEnd: Double = cityCruiseMode
                ? ((consecutiveFailedReverses >= 2) ? 2.65 : 1.75)
                : ((consecutiveFailedReverses >= 2) ? 2.15 : 1.45)
            let phase2End: Double = revPhaseEnd + 1.25
            // Early exit once reverse has swung the nose into clean alignment with the GPS road (prevents 180° overshoot!)
            let alignedWithGPSNow = el >= 0.70 && el < revPhaseEnd
                && input.purePursuitDetected
                && abs(input.purePursuitHeadingDeg) <= 22.0
                && input.depthOpenC >= 0.48
                && !input.frontCollisionRisk
            let pureCorridorSkipPhase2 = !input.enableBEVFeedback && el >= revPhaseEnd
            if el >= phase2End || alignedWithGPSNow || pureCorridorSkipPhase2 {
                reverseActive = false
                driveStuckAcc = 0.0
                if !engineConfirmedRunning { didMidDriveHotwireRecovery = false }
                reversePeakMotion = 0.0
                postReverseEscapeUntil = input.nowTs + (pureCorridorSkipPhase2 ? 1.45 : (alignedWithGPSNow ? 0.5 : (input.purePursuitDetected ? 1.0 : 2.2)))
                lastReverseEndedAt = input.nowTs
                occupancyGridDriver.reset()
            } else if el < revPhaseEnd {
                let revL2: UInt8 = cityCruiseMode
                    ? ((consecutiveFailedReverses >= 2) ? 235 : 210)
                    : ((consecutiveFailedReverses >= 2) ? 195 : 185)
                // Integrate reverse yaw into internal gyroscope (reversing with +lx swings nose LEFT -> negative yaw)
                let revYawRateDeg = -reverseDir * 38.0
                carGyroYawDeg = (carGyroYawDeg + revYawRateDeg * dt).truncatingRemainder(dividingBy: 360.0)
                return Output(
                    lx: Int16((reverseDir * 30000.0).rounded()),
                    r2: 0, l2: revL2,
                    turnSignal: reverseDir > 0 ? -1 : 1,
                    carGyroYawDeg: carGyroYawDeg,
                    rearViewAnchored: rearViewAnchored,
                    phase: .driveToDropOff,
                    statusZh: "🚗 [Clean] 漸進倒車脫障（第 \(consecutiveFailedReverses) 次・\(String(format: "%.1f", el))/\(String(format: "%.1f", revPhaseEnd))s）",
                    requestMapDropOff: needMapNow,
                    isInVehicle: true
                )
            } else {
                // Phase 2: Steer cleanly toward the GPS road (or away from the wall we just backed off)!
                let depthOpenDir = max(-1.0, min(1.0, (input.depthOpenR - input.depthOpenL) * 2.2))
                let awayFromWall = -reverseDir * 0.72
                let rollSteer: Double
                if input.purePursuitDetected && abs(input.purePursuitHeadingDeg) >= 20.0 {
                    let gpsSign: Double = (input.purePursuitHeadingDeg > 0) ? 1.0 : -1.0
                    rollSteer = max(-0.82, min(0.82, gpsSign * 0.62 + awayFromWall * 0.38))
                } else {
                    rollSteer = max(-0.75, min(0.75, awayFromWall * 0.65 + depthOpenDir * 0.35))
                }
                return Output(
                    lx: Int16((rollSteer * 26000.0).rounded()),
                    r2: cityCruiseMode ? 196 : 118, l2: 0,
                    turnSignal: rollSteer < -0.25 ? -1 : (rollSteer > 0.25 ? 1 : 0),
                    carGyroYawDeg: carGyroYawDeg,
                    rearViewAnchored: rearViewAnchored,
                    phase: .driveToDropOff,
                    statusZh: "🚗 [Clean] 倒車完畢轉向開闊側駛出（\(String(format: "%.1f", el))/\(String(format: "%.1f", phase2End))s）",
                    requestMapDropOff: needMapNow,
                    isInVehicle: true
                )
            }
        }

        // --- B. FRONT-CAR / WALL / BURNOUT STALL DETECTION ---
        let blockedCarAhead = Self.hasBlockingVehicleAhead(input.vehicles) && input.motionEnergy < 0.015
        // GTA 6 GPS distance is quantized in 0.01 mi (16.1m) increments!
        // A car moving smoothly across a parking lot / turning onto a street (motionEnergy >= 0.024 && depthOpenC >= 0.45)
        // is NOT burning out against a fence — and NEVER allow back-to-back gpsBurnoutStall within 5.5s of a reverse finishing!
        let movingCleanlyInOpen = input.motionEnergy >= 0.024 && input.depthOpenC >= 0.45
        let genuineBurnout = input.gpsBurnoutStall
            && !movingCleanlyInOpen
            && (input.nowTs - lastReverseEndedAt) >= 5.5
        let uTurnBlockedAhead = input.purePursuitDetected && abs(input.purePursuitHeadingDeg) >= 120.0
            && (input.depthOpenC < 0.34 || input.roadOpenC < 0.24)
        let intentionalBrake = (lastDriveL2 > 0 && lastDriveR2 == 0)
        // Never slam into reverse on a wide-open highway (depthOpenC >= 0.42 && motionEnergy >= 0.020)
        // just because a distant car/overpass/sign flashed frontCollisionRisk!
        // In `cityCruiseMode`, FSDPerceptionEngine's 3rd-person `minCorridorDistM <= 3.4m` (`safeSpeedCap=0.10`) constantly hits
        // our own vehicle's roof/hood/trunk (dropping `depthOpenC` to 0.05..0.22 on box trucks/SUVs!). Rely on genuine physical
        // motion stall (`motionEnergy < 0.009`) + real YOLO `blockedCarAhead` instead of phantom self-hood `frontCollisionRisk`!
        let effectiveFrontCollisionRisk = cityCruiseMode ? (input.frontCollisionRisk && input.fsdMinCorridorDistM > 3.6 && input.motionEnergy < 0.015) : input.frontCollisionRisk
        let genuineFrontCollision = effectiveFrontCollisionRisk && (input.depthOpenC < (cityCruiseMode ? 0.22 : 0.42) || input.motionEnergy < 0.018)
        let inOpenLaunchGrace = (input.nowTs - phaseStartedAt) < 1.8 && input.depthOpenC >= 0.50 && !genuineFrontCollision && !blockedCarAhead
        let inSidewaysRolloutGrace = input.nowTs < postReverseEscapeUntil && input.motionEnergy >= 0.020
        // C71: Sideways-camera own-car roof/door immunity — when the car is physically moving forward (motionEnergy >= 0.022)
        // with a wide-open side sector (>= 0.55) and no front collision risk, a low depthOpenC (< 0.20) is just the orbiting
        // GTA 6 camera viewing our own SUV/coupe's side panel, NOT a head-on wall! Never chain reverses & abandon!
        let ownSidewaysCarDepth = (input.motionEnergy >= 0.022 && max(input.depthOpenL, input.depthOpenR) >= 0.55 && !input.frontCollisionRisk)
        let bevPassingCleanly = input.bevPlanValid && !input.bevPlanBlockedAhead && input.motionEnergy >= 0.020
        let wallOrStall = (!bevPassingCleanly && !inSidewaysRolloutGrace && !ownSidewaysCarDepth && input.depthOpenC < 0.20 && (!cityCruiseMode || input.motionEnergy < 0.022))
            || (!inSidewaysRolloutGrace && genuineFrontCollision)
            || (!bevPassingCleanly && blockedCarAhead)
            || uTurnBlockedAhead
            || (!intentionalBrake && !inOpenLaunchGrace && input.motionEnergy < 0.009)
            || genuineBurnout
        if wallOrStall {
            driveStuckAcc += dt
        } else {
            driveStuckAcc = max(0, driveStuckAcc - dt * 2.5)
        }
        let triggerReverseSec: Double = uTurnBlockedAhead ? 0.25 : ((blockedCarAhead || input.depthOpenC < 0.18) ? 0.65 : 1.15)
        if driveStuckAcc >= triggerReverseSec || genuineBurnout {
            driveStuckAcc = 0
            consecutiveFailedReverses += 1
            // Live v21 fix: if swaying palm leaves fooled stepStartEngine into .driveToDropOff with a dead engine
            // (open space ahead, NOT blocked by a wall/car, yet still motionless), run ONE Stage-2 (R) hotwire sweep!
            let deadEngineInOpen = (input.depthOpenC >= 0.45 && !input.frontCollisionRisk && !blockedCarAhead && input.motionEnergy < 0.015)
                || input.ringGlow >= 0.015
            if consecutiveFailedReverses == 2 && !engineConfirmedRunning && !didMidDriveHotwireRecovery && deadEngineInOpen {
                didMidDriveHotwireRecovery = true
                phase = .startEngine
                phaseStartedAt = input.nowTs
                doorSettleUntil = 0
                engineHotwireActive = true
                engineHotwireStartedAt = input.nowTs
                engineProbeTriedReverse = false
                lockpickCtrl.reset(startingAngle: 0.35)
                sweetSpotHoldSec = 0
                postGlowDropSec = 0
                return Output(
                    phase: .startEngine,
                    statusZh: "🔑 [Clean] 疑似引擎未發動（連 2 次無位移）→ 補做階段2 (R) 點火",
                    isInVehicle: true,
                    isLockpicking: true
                )
            }
            let movingInOpenRoadNow = (input.motionEnergy >= 0.022 && input.depthOpenC >= 0.45 && !input.frontCollisionRisk)
            let abandonLimit = cityCruiseMode ? 14 : 5
            if consecutiveFailedReverses >= abandonLimit && !movingInOpenRoadNow {
                // Truly totaled, dead-engine, or high-centered after 5 consecutive reverse-outs without 2.5s clean cruise ->
                // ALWAYS abandon via △ (even if engine smoke / traffic keeps motionEnergy >= 0.012!) and walk away 4.0s!
                phase = .findCar
                phaseStartedAt = input.nowTs
                consecutiveFailedReverses = 0
                postReverseEscapeUntil = 0
                blacklistedSectors.append((cx: 0.50, expiresAt: input.nowTs + 30.0))
                walkAwayUntil = input.nowTs + 4.0
                triangleTapHoldUntil = input.nowTs + 0.22
                return Output(
                    tapTriangle: true, holdTriangle: true, phase: .findCar,
                    statusZh: "🚨 [Clean] 連續 5 次倒車無法行駛（報廢/卡死）→ 按 △ 棄車遠離換新車"
                )
            }
            // Kinematics: When GPS route is >= 30° off-axis, Attempt 1 ALWAYS reverses with opposite steer
            // so the NOSE swings directly TOWARD the GPS road (hdg < 0 left -> reverseDir = +1.0; hdg > 0 right -> reverseDir = -1.0)!
            // Otherwise fall back to Depth3D open side; Attempt 2+ at the same stuck spot flips reverseDir to break wedges.
            // C75: Wall-aware reverse direction! When one side is a hard wall (<0.25) and the opposite side is wide open (>=0.60, diff >= 0.35),
            // NEVER blindly flip `reverseDir` back into the wall on Attempt 2+!
            let strongWallAsymmetry = abs(input.depthOpenR - input.depthOpenL) >= 0.35 && min(input.depthOpenL, input.depthOpenR) < 0.25
            if strongWallAsymmetry && consecutiveFailedReverses <= 2 {
                reverseDir = (input.depthOpenR >= input.depthOpenL) ? -1.0 : 1.0
            } else if consecutiveFailedReverses == 1 {
                if input.purePursuitDetected && abs(input.purePursuitHeadingDeg) >= 30.0 {
                    reverseDir = (input.purePursuitHeadingDeg > 0) ? -1.0 : 1.0
                } else {
                    reverseDir = (input.depthOpenR >= input.depthOpenL) ? -1.0 : 1.0
                }
            } else {
                reverseDir = -reverseDir
            }
            reverseActive = true
            reverseStartedAt = input.nowTs
            reversePeakMotion = 0.0
            let revL2Now: UInt8 = (consecutiveFailedReverses >= 2) ? 195 : 185
            return Output(
                lx: Int16((reverseDir * 28500.0).rounded()),
                r2: 0, l2: revL2Now,
                phase: .driveToDropOff,
                statusZh: blockedCarAhead ? "🚗 [Clean] 前方有停放車輛阻擋 → 漸進倒車脫離" : "🚗 [Clean] 前方受阻 → 漸進倒車脫困（第 \(consecutiveFailedReverses) 次）",
                requestMapDropOff: needMapNow,
                isInVehicle: true
            )
        }

        // 15Hz-Control + 133ms-Latency Full-Inertia Observer + Forward Smith Predictor (t_pred = 0.17s):
        // Uses true physical RWD powertrain & drag model (V_max=26m/s, A_eng=6.2m/s^2, A_brk=10.5m/s^2)
        // fused with visual optical-flow speed so vPred tracks real inertia without runaway or false reverse!
        let throttleFrac = Double(lastDriveR2) / 255.0
        let vRatioEst = max(0.0, min(1.0, vEstMps / 26.0))
        let aEngCapNow = max(0.8, 6.2 * max(0.05, 1.0 - pow(vRatioEst, 1.4)))
        let aEngTarget = throttleFrac * aEngCapNow
        let aBrkTarget = (Double(lastDriveL2) / 255.0) * 10.5
        let alphaThr = 1.0 - exp(-dt / 0.25)
        let alphaBrk = 1.0 - exp(-dt / 0.16)
        let alphaStr = 1.0 - exp(-dt / 0.16)
        let alphaYaw = 1.0 - exp(-dt / 0.09)
        aEngEst += (aEngTarget - aEngEst) * alphaThr
        aBrkEst += (aBrkTarget - aBrkEst) * alphaBrk
        let aDrag = vEstMps > 0.05 ? (0.35 + 0.0045 * vEstMps * vEstMps) : 0.0
        let aBrkEff = vEstMps > 0.10 ? aBrkEst : 0.0
        let aLongEst = aEngEst - aBrkEff - aDrag
        let vInt = max(0.0, min(26.0, vEstMps + aLongEst * dt))
        let vVis = max(0.0, min(26.0, input.motionEnergy * 145.0))
        vEstMps = vInt * 0.72 + vVis * 0.28
        if input.motionEnergy < 0.006 && lastDriveR2 == 0 {
            vEstMps = min(vEstMps, 1.5)
        }

        let maxWheelRad = 36.0 * Double.pi / 180.0
        let deltaTarget = smoothedSteer * maxWheelRad
        deltaWheelEst += (deltaTarget - deltaWheelEst) * alphaStr
        let kUsModel = 0.00208
        let rSSRaw = (vEstMps * tan(deltaWheelEst)) / (2.80 * (1.0 + kUsModel * vEstMps * vEstMps))
        let rCap = 7.8 / max(vEstMps, 0.6)
        let yawRateSteady = max(-rCap, min(rCap, rSSRaw))
        yawRateEst += (yawRateSteady - yawRateEst) * alphaYaw

        // Smith Predictor roll-forward by t_pred = 0.17s (133ms Remote Play lag + half of 15Hz hold!)
        let tPred = 0.17
        let vPred = max(0.0, min(26.0, vEstMps + aLongEst * tPred))
        let vMid = 0.5 * (vEstMps + vPred)
        let yawPredDelta = yawRateEst * tPred
        let pxPred = vMid * cos(0.5 * yawPredDelta) * tPred
        let pyPred = vMid * sin(0.5 * yawPredDelta) * tPred

        // --- C77: LAST-95m 3D GARAGE-BAY VISUAL HOMING ---
        // In GTA 6, the street cyan GPS line clears right outside Pay 'n' Spray while the 3D floating
        // distance marker ("203 英尺" / "60 英尺") hovers DIRECTLY over the open garage bay door!
        // When within <= 95m of the marked spray shop and not obstructed dead-ahead, steer gently straight
        // toward `gpsWaypointX` at controlled creeping speed (R2 = 82..96) so the car glides right inside!
        if !cityCruiseMode && hasMarkedSprayShopThisVehicle,
           distNow > 1.0 && distNow <= 95.0,
           let wpX = input.gpsWaypointX,
           (!input.purePursuitDetected || distNow <= 65.0),
           input.depthOpenC >= 0.24 {
            let wpErr = max(-1.0, min(1.0, (wpX - 0.50) * 2.2))
            let depthNudge = (input.depthOpenR - input.depthOpenL) * 0.25
            let baySteer = max(-0.85, min(0.85, wpErr * 0.85 + depthNudge))
            let bayR2: UInt8 = (distNow <= 28.0) ? 82 : 96
            lastDriveR2 = bayR2
            lastDriveL2 = 0
            return Output(
                lx: Int16((baySteer * 32767.0).rounded()),
                r2: bayR2, l2: 0,
                turnSignal: baySteer < -0.18 ? -1 : (baySteer > 0.18 ? 1 : 0),
                carGyroYawDeg: carGyroYawDeg,
                rearViewAnchored: rearViewAnchored,
                phase: .driveToDropOff,
                statusZh: String(format: "🎯 [Clean] 鎖定噴漆店車庫入口 (%.0fm・x=%.2f) → 慢速平穩駛入車庫賣車 (R2=%d)", distNow, wpX, bayR2),
                requestMapDropOff: false,
                isInVehicle: true,
                intentStage: .driveToShop
            )
        }

        // --- C. CRISP CV STEERING: BEV ARROW SMITH-PREDICTOR + STANLEY CTE + STOPPING-DISTANCE SPEED + FSD LANE AIM + OBSTACLE CORRIDOR ---
        let depthGap = input.depthOpenR - input.depthOpenL
        let depthBias = max(-1.0, min(1.0, depthGap * 1.45))
        let roadGap = input.roadOpenR - input.roadOpenL
        let roadSteer = max(-1.0, min(1.0, roadGap * 2.2))
        // Drop-in FSD Lane Aiming + DepthAnythingV2/YOLO Obstacle-Free Corridor shift (`lane_aim_depth_obstacles_proof` law!)
        let hasReliableLane = input.laneDetected && input.laneConfidence >= 0.35
        let laneAimShift = hasReliableLane ? max(-0.45, min(0.45, input.laneAimOffset * 0.36)) : 0.0
        let obsShiftCap: Double = cityCruiseMode ? 0.35 : 0.55
        let obsShift = max(-obsShiftCap, min(obsShiftCap, input.obstacleAvoidShift * (cityCruiseMode ? 0.55 : 0.78)))
        let corridorShift = max(-0.68, min(0.68, laneAimShift + obsShift))
        // Asphalt Road-Veto (offline-calibrated on proof_20261220_080242.mp4 EXIT driveway vs concrete wall/bushes!):
        // When one side has <24% asphalt (wall/bushes) and the other has >=28% smooth asphalt (+14% gap), NEVER turn into the wall!
        let leftNoAsphalt = input.roadOpenL < 0.24 && input.roadOpenR >= 0.28 && roadGap >= 0.14
        let rightNoAsphalt = input.roadOpenR < 0.24 && input.roadOpenL >= 0.28 && roadGap <= -0.14

        // Compute 15Hz+133ms-Lag+Full-Inertia verified Smith-Predictor Pure Pursuit + Stanley CTE + Yaw-Inertia Damping!
        let hasActiveGPS = input.purePursuitDetected || input.gpsDetected
        let hasRichCte = input.purePursuitDetected && (abs(input.purePursuitCteM) > 0.01 || abs(input.purePursuitTangentDeg) > 0.5)
        let stanleyLineSteer: Double
        var thetaPPForSpeed = abs(input.purePursuitHeadingDeg * Double.pi / 180.0)
        if input.purePursuitDetected {
            // Transform lookahead point into Smith-predicted car pose (pxPred, pyPred, yawPredDelta)
            let thetaPPRaw = input.purePursuitHeadingDeg * Double.pi / 180.0
            let thetaTanRaw = input.purePursuitTangentDeg * Double.pi / 180.0
            let ldRaw = max(3.5, input.purePursuitLookaheadM)
            let dxP = ldRaw * cos(thetaPPRaw) - pxPred
            let dyP = ldRaw * sin(thetaPPRaw) - pyPred
            let cP = cos(-yawPredDelta), sP = sin(-yawPredDelta)
            let nxPred = dxP * cP - dyP * sP
            let nyPred = dxP * sP + dyP * cP
            let thetaPP = (abs(thetaPPRaw) > 1.833) ? thetaPPRaw : atan2(nyPred, nxPred)
            let ldPred = max(3.5, hypot(nxPred, nyPred))
            thetaPPForSpeed = abs(thetaPP)

            let clampedRawCte = cityCruiseMode ? max(-3.5, min(3.5, input.purePursuitCteM)) : input.purePursuitCteM
            cteFiltM = cteFiltM * (cityCruiseMode ? 0.78 : 0.35) + clampedRawCte * (cityCruiseMode ? 0.22 : 0.65)
            let cteDead = cityCruiseMode
                ? (abs(cteFiltM) <= 1.25 ? 0.0 : (cteFiltM > 0 ? cteFiltM - 1.25 : cteFiltM + 1.25))
                : cteFiltM
            let ctePred = cteDead + vMid * sin(thetaTanRaw - 0.5 * yawPredDelta) * (cityCruiseMode ? min(0.10, tPred) : tPred)

            // Full Ackermann Pure Pursuit + crisp Stanley CTE at all speeds (100-track proven S0 navigation authority!)
            let stanleyHsScale: Double = (input.bevPlanValid && vPred > 13.0)
                ? max(0.82, min(1.0, 14.5 / vPred))
                : 1.0
            let deltaPP: Double
            let deltaStanley: Double
            if cityCruiseMode {
                // Over-damped Real-GTA6 Navigation-First S0 (zero zig-zag overshoot under 220ms Remote Play latency!):
                // Longer lookahead (12.5..18m) + softer proportional gain (0.62) + stronger yaw-rate damping (-0.26)
                // keeps steering critically damped instead of swinging ±0.95 across lanes!
                let ldCity = max(12.5, min(18.0, ldPred))
                deltaPP = 0.62 * atan2(2.0 * 2.80 * sin(thetaPP), ldCity)
                let rawStanleyCity = 0.28 * atan2(0.55 * ctePred, vPred + 10.0)
                deltaStanley = max(-0.12, min(0.12, rawStanleyCity))
            } else {
                deltaPP = 0.98 * atan2(2.0 * 2.80 * sin(thetaPP), ldPred)
                deltaStanley = stanleyHsScale * atan2(1.75 * ctePred, vPred + 3.5)
            }
            var dTheta = thetaPP - prevThetaPPRad
            while dTheta > Double.pi { dTheta -= 2.0 * Double.pi }
            while dTheta <= -Double.pi { dTheta += 2.0 * Double.pi }
            let rawDErr = max(-5.0, min(5.0, dTheta / max(dt, 0.005)))
            dErrFilt = dErrFilt * 0.75 + rawDErr * 0.25
            prevThetaPPRad = thetaPP
            // Yaw-inertia damping: stronger active counter-steer damping in cityCruiseMode (-0.26) to kill steering overshoot!
            let kappaNearSigned = (2.0 * sin(thetaPP)) / max(ldPred, 5.0)
            let yawDampGain = cityCruiseMode ? -0.26 : ((input.bevPlanValid && vPred > 11.0) ? -0.18 : -0.12)
            let yawDamp = yawDampGain * (yawRateEst - max(-1.2, min(1.2, vPred * kappaNearSigned)))
            let wheelCmd = deltaPP + deltaStanley + yawDamp + (cityCruiseMode ? 0.008 : 0.05) * dErrFilt
            let isRealCornerCity = (abs(input.purePursuitHeadingDeg) >= 28.0 || input.purePursuitCurvatureDeg >= 40.0)
            let citySteerCap: Double = isRealCornerCity ? 0.68 : 0.32
            let pureLawRaw = (abs(thetaPPRaw) > 1.833) ? (thetaPPRaw >= 0 ? 1.0 : -1.0) : max(-1.0, min(1.0, wheelCmd / maxWheelRad))
            let pureLaw = cityCruiseMode ? max(-citySteerCap, min(citySteerCap, pureLawRaw)) : pureLawRaw
            stanleyLineSteer = hasRichCte ? pureLaw : max(-1.0, min(1.0, input.purePursuitSteer))
        } else {
            stanleyLineSteer = max(-1.0, min(1.0, input.gpsNearOffset * 0.62 + input.gpsFarOffset * 0.38))
        }
        let gpsLookahead = stanleyLineSteer
        let needUTurn = input.purePursuitDetected && abs(input.purePursuitHeadingDeg) >= (cityCruiseMode ? 100.0 : 125.0)
        let inPostReverseEscape = input.nowTs < postReverseEscapeUntil
        let hasActiveBanner = !inPostReverseEscape && abs(input.turnBannerSteer) >= 0.65 && input.turnBannerFeet > 0.0 && input.turnBannerFeet <= 44.0
        let hasPreBanner = !inPostReverseEscape && abs(input.turnBannerSteer) >= 0.55 && input.turnBannerFeet > 44.0 && input.turnBannerFeet <= 140.0
        let highCurvature = input.purePursuitDetected && (input.purePursuitCurvatureDeg >= 38.0 || abs(input.purePursuitHeadingDeg) >= 38.0)
        let sharpTurn = hasActiveBanner || needUTurn || highCurvature || (hasActiveGPS && (abs(gpsLookahead) > 0.45 || abs(input.gpsFarOffset) > 0.55))
        let tightTurn = (hasActiveBanner && input.turnBannerFeet <= 42.0) || needUTurn || (input.purePursuitDetected && input.purePursuitCurvatureDeg >= 65.0) || (hasActiveGPS && abs(gpsLookahead) > 0.65)
        let arriving = (input.wantedStars == 0) && (input.gpsDistanceMeters ?? 9999.0) <= 34.0

        // Relative-depth side-wall check (calibrated on GTA 6 DepthAnythingV2 where sunlit close wall = 0.39 vs open = 0.65!)
        // Combined with Asphalt Road-Veto so low concrete walls / palm bushes NEVER fool global relative depth!
        let closeForwardWall = input.depthOpenC < 0.55
        let leftWallBlocked = leftNoAsphalt || input.depthOpenL < 0.30 || (closeForwardWall && (input.depthOpenL < 0.44 || depthGap >= 0.14))
        let rightWallBlocked = rightNoAsphalt || input.depthOpenR < 0.30 || (closeForwardWall && (input.depthOpenR < 0.44 || depthGap <= -0.14))

        // Unified BEV-to-S0 Feedback: fuse real BEV obstacle-avoidance shift & planned curve directly into S0!
        let bevAvoidActive = input.bevPlanValid && abs(input.bevPlanAvoidShiftM) >= 0.35
        let bevFeedbackShift: Double = input.bevPlanValid
            ? max(-0.48, min(0.48, (input.bevPlanAvoidShiftM / 4.5) * 0.44))
            : 0.0
        let targetSteer: Double
        var roadVetoUsed = false
        var directPureLawSteer = false
        if inPostReverseEscape {
            if hasActiveGPS && input.depthOpenC >= 0.45 {
                targetSteer = max(-0.88, min(0.88, gpsLookahead * 0.68 + roadSteer * 0.18 + depthBias * 0.14 + bevFeedbackShift * 0.50))
            } else {
                let openCombo = (abs(roadGap) >= 0.12) ? (roadSteer * 0.50 + depthBias * 0.35) : (depthBias * 0.58)
                let roadAssist = hasActiveGPS ? (gpsLookahead * 0.25) : (input.minimapRoadSteerX * 0.30)
                targetSteer = max(-0.85, min(0.85, openCombo + roadAssist + bevFeedbackShift * 0.50))
            }
        } else if needUTurn {
            let uDir: Double = cityCruiseMode
                ? (input.purePursuitHeadingDeg >= 0 ? 0.98 : -0.98)
                : ((input.roadOpenR >= input.roadOpenL) ? 0.98 : -0.98)
            targetSteer = uDir
        } else if hasActiveBanner {
            let sideBlocked = !cityCruiseMode && (
                (input.turnBannerSteer < -0.35 && leftWallBlocked)
                || (input.turnBannerSteer > 0.35 && rightWallBlocked)
            )
            let gpsAssist = hasActiveGPS ? (gpsLookahead * 0.26) : 0.0
            if sideBlocked {
                roadVetoUsed = leftNoAsphalt || rightNoAsphalt
                let escapeBias = roadVetoUsed ? (roadSteer * 0.65 + depthBias * 0.25) : (depthBias * 0.62)
                targetSteer = max(-0.85, min(0.85, escapeBias + gpsAssist * 0.25 + bevFeedbackShift * 0.45))
            } else if cityCruiseMode {
                // In cityCruiseMode, ALWAYS obey the verified GTA 6 HUD Turn Banner + Cyan GPS sign (never invert into wall!)
                let gentleObs = max(-0.18, min(0.18, bevFeedbackShift * 0.45))
                targetSteer = max(-0.90, min(0.90, input.turnBannerSteer * 0.72 + gpsAssist + gentleObs))
            } else {
                targetSteer = max(-0.85, min(0.85, input.turnBannerSteer * 0.64 + gpsAssist + depthBias * 0.12 + bevFeedbackShift * 0.40))
            }
        } else if hasPreBanner {
            let base = hasActiveGPS ? gpsLookahead : input.minimapRoadSteerX
            let sideBlocked = !cityCruiseMode && (
                (input.turnBannerSteer < -0.35 && leftWallBlocked)
                || (input.turnBannerSteer > 0.35 && rightWallBlocked)
            )
            let preBias = sideBlocked ? 0.0 : (input.turnBannerSteer * 0.18)
            if cityCruiseMode {
                let gentleObs = max(-0.20, min(0.20, bevFeedbackShift * 0.45 + obsShift * 0.35))
                targetSteer = max(-0.82, min(0.82, base * 0.80 + preBias + gentleObs))
            } else {
                targetSteer = max(-0.80, min(0.80, base * 0.62 + preBias + roadSteer * 0.18 + depthBias * 0.14 + bevFeedbackShift * 0.55))
            }
        } else if hasActiveGPS {
            let gpsBoosted = input.purePursuitDetected
                ? max(-1.0, min(1.0, gpsLookahead))
                : max(-1.0, min(1.0, gpsLookahead * 1.25))
            let asphaltVeto = !cityCruiseMode && ((gpsBoosted < -0.18 && leftNoAsphalt) || (gpsBoosted > 0.18 && rightNoAsphalt))
            let gpsIntoWall = !cityCruiseMode && (asphaltVeto || (closeForwardWall && ((gpsBoosted < -0.30 && leftWallBlocked) || (gpsBoosted > 0.30 && rightWallBlocked))))
            let esc = (input.wantedStars >= 1 && input.policeZoneRatio >= 0.025) ? (input.policeEscapeSteerX * 0.14) : 0.0
            let openAhead = input.depthOpenC >= 0.42
            if cityCruiseMode {
                // Navigation-First S0 Driving (bottom-left minimap cyan GPS route + proven S0 Pure Pursuit/Stanley):
                // Do NOT let noisy lane-aim drift pull the car off the GPS navigation line!
                // Apply bounded obstacle avoidance ONLY when upgraded road obstacle perception sees a real hazard <13m ahead!
                directPureLawSteer = input.purePursuitDetected
                let realObsThreatAhead = (input.fsdMinCorridorDistM < 13.0)
                    || (bevAvoidActive && input.bevPlanMinClearanceM < 2.4)
                    || input.bevPlanBlockedAhead
                    || (input.depthOpenC < 0.42)
                let obsAvoidCmd: Double = realObsThreatAhead
                    ? max(-0.42, min(0.42, bevFeedbackShift * 0.72 + obsShift * 0.65))
                    : 0.0
                targetSteer = max(-0.96, min(0.96, gpsBoosted + obsAvoidCmd + esc))
            } else if asphaltVeto {
                roadVetoUsed = true
                targetSteer = max(-0.88, min(0.88, roadSteer * 0.78 + depthBias * 0.18 + esc + bevFeedbackShift * 0.45))
            } else if bevAvoidActive {
                // Full-authority Unified BEV Obstacle Avoidance:
                // When rich CTE/tangent telemetry is available, ALWAYS track the BEV planned trajectory via full
                // Smith-Predictor + Stanley CTE + Yaw-Damping (`gpsBoosted`) at all speeds (zero 133ms phase-lag oscillation!).
                // Fall back to direct `bevPlanSteer` only when rich CTE is unavailable (e.g. partial minimap).
                directPureLawSteer = true
                let roadBlend = (abs(roadGap) >= 0.12) ? (roadSteer * 0.08) : 0.0
                if hasRichCte {
                    targetSteer = max(-1.0, min(1.0, gpsBoosted * 0.92 + input.bevPlanSteer * 0.08 + roadBlend + esc))
                } else {
                    targetSteer = max(-1.0, min(1.0, input.bevPlanSteer * 0.86 + gpsBoosted * 0.14 + bevFeedbackShift * 0.18 + roadBlend + esc))
                }
            } else if gpsIntoWall {
                targetSteer = max(-0.85, min(0.85, depthBias * 0.45 + roadSteer * 0.30 + gpsBoosted * 0.20 + esc + bevFeedbackShift * 0.45))
            } else if hasRichCte && openAhead {
                // Full-authority Smith-Predictor Pure Pursuit + Stanley CTE + FSD DepthV2 Obstacle Avoidance (`obsShift`)!
                directPureLawSteer = true
                let roadBlend = (abs(roadGap) >= 0.12) ? (roadSteer * 0.15) : 0.0
                let extraShift = input.bevPlanValid ? (laneAimShift + obsShift) : (bevFeedbackShift * 0.35 + corridorShift)
                targetSteer = max(-1.0, min(1.0, gpsBoosted + extraShift + roadBlend + esc + depthBias * 0.05))
            } else {
                let roadBlend = (abs(roadGap) >= 0.12) ? (roadSteer * 0.24) : 0.0
                let bevBlended = input.bevPlanValid
                    ? (gpsBoosted * 0.68 + input.bevPlanSteer * 0.32 + bevFeedbackShift * 0.50)
                    : gpsBoosted
                targetSteer = openAhead
                    ? max(-0.90, min(0.90, bevBlended * 0.76 + corridorShift + roadBlend + esc + input.minimapRoadSteerX * 0.08 + depthBias * 0.08))
                    : max(-0.90, min(0.90, bevBlended * 0.50 + corridorShift + roadBlend + esc + depthBias * 0.32))
            }
        } else {
            let esc = (input.wantedStars >= 1 && input.policeZoneRatio >= 0.025) ? (input.policeEscapeSteerX * 0.30) : 0.0
            let openAhead = input.depthOpenC >= 0.45
            let roadBlend = (abs(roadGap) >= 0.10) ? (roadSteer * 0.35) : 0.0
            let bevAssist = input.bevPlanValid ? (input.bevPlanSteer * 0.32 + bevFeedbackShift * 0.55) : 0.0
            targetSteer = openAhead
                ? max(-0.88, min(0.88, input.minimapRoadSteerX * 0.54 + bevAssist + corridorShift + roadBlend + esc + depthBias * 0.14))
                : max(-0.88, min(0.88, input.minimapRoadSteerX * 0.30 + bevAssist + corridorShift + roadBlend + esc + depthBias * 0.42))
        }

        // Physical speed-dependent steering envelope above 45 km/h: allow full safe cornering up to 7.8 m/s^2 tire limit
        let kammSteerCap: Double = (input.bevPlanValid && vPred > 12.5)
            ? max(0.32, min(1.0, ((2.80 * 8.2) / max(1.0, vPred * vPred)) * (1.0 + kUsModel * vPred * vPred) / maxWheelRad))
            : 1.0
        let boundedTargetSteer = max(-kammSteerCap, min(kammSteerCap, targetSteer))

        if cityCruiseMode {
            // Critically-damped steering filter for live PS5 220ms latency:
            // First-order LPF (tau = 0.14s) + strict slew limit (2.6/s) eliminates ±0.95 bang-bang reversals!
            let alphaSteer = 1.0 - exp(-dt / 0.14)
            let lpfSteer = smoothedSteer + (boundedTargetSteer - smoothedSteer) * alphaSteer
            let maxSlewRate: Double = needUTurn ? 5.0 : 2.6
            let maxSlewStep = maxSlewRate * dt
            smoothedSteer = max(-kammSteerCap, min(kammSteerCap, smoothedSteer + max(-maxSlewStep, min(maxSlewStep, lpfSteer - smoothedSteer))))
        } else if directPureLawSteer {
            // Crisp slew-limited steering without extra LPF delay (responsive 5.5/s at 60-80 km/h!)
            let slewRate = (input.bevPlanValid && vPred > 11.0) ? 5.5 : (bevAvoidActive ? 8.5 : 5.0)
            let maxSlewStep = slewRate * dt
            smoothedSteer = max(-kammSteerCap, min(kammSteerCap, smoothedSteer + max(-maxSlewStep, min(maxSlewStep, boundedTargetSteer - smoothedSteer))))
        } else {
            let alpha = hasActiveBanner ? 0.48 : (sharpTurn ? 0.42 : 0.32)
            let lpfSteer = smoothedSteer * (1.0 - alpha) + boundedTargetSteer * alpha
            let maxSlewRate = (needUTurn || hasActiveBanner || roadVetoUsed) ? 45.0 : 4.8
            let maxSlewStep = maxSlewRate * dt
            smoothedSteer = max(-kammSteerCap, min(kammSteerCap, smoothedSteer + max(-maxSlewStep, min(maxSlewStep, lpfSteer - smoothedSteer))))
        }
        let steerInt = directPureLawSteer
            ? Int16(max(-32767, min(32767, Int((smoothedSteer * 32767.0).rounded()))))
            : Int16(max(-28500, min(28500, Int((smoothedSteer * 30000.0).rounded()))))

        // 15Hz-Controllable Visibility-Horizon Stopping-Distance + Explicit Longitudinal Acceleration Controller:
        // Solves d_stop = v*0.30 + (v^2 - v_corner^2)/(2*4.5) <= d_vis = max(7.0, v*1.0) -> v_vis_max = 8.21 m/s (~18.4 MPH)!
        var r2Cmd: UInt8
        var l2Cmd: UInt8 = 0
        if arriving {
            r2Cmd = 86
        } else if needUTurn {
            r2Cmd = cityCruiseMode ? 158 : 92
        } else if inPostReverseEscape {
            r2Cmd = cityCruiseMode ? 168 : 104
        } else if hasRichCte && !roadVetoUsed && !hasActiveBanner {
            // When Unified BEV obstacle planner is active (`bevPlanValid`), cruise briskly at real GTA 6 55-78 km/h (15..21.8 m/s)
            // using true physical lateral-grip corner speed `sqrt(5.0 / kappa)` with ZERO deadzone so 45m bends pre-brake smoothly!
            // When running blind 1.0s hairpin-only mode (`!bevPlanValid`), preserve exact 8.21 m/s stopping-horizon bound!
            let vVisMax: Double = cityCruiseMode
                ? (input.bevPlanValid ? 18.0 : 16.7)   // Target ~60 km/h (16.7 m/s) city cruise!
                : (input.bevPlanValid ? 22.2 : 8.21)
            let vCornerMin: Double = cityCruiseMode
                ? (input.bevPlanValid ? 9.0 : 7.2)
                : (input.bevPlanValid ? 9.5 : 4.2)
            let dVisNow: Double = (input.bevPlanValid || cityCruiseMode) ? max(24.0, vPred * 1.45) : max(7.0, vPred * 1.0)
            let rawKappa = (input.purePursuitCurvatureDeg * Double.pi / 180.0) / 14.0
            let kappaTip = input.bevPlanValid ? rawKappa : max(0.0, rawKappa - 0.014)
            var vPlan = vVisMax
            if kappaTip > (input.bevPlanValid ? 0.005 : 0.012) {
                let kPredApex = input.bevPlanValid ? (1.22 * kappaTip) : (1.25 * kappaTip)
                let latAccCap = input.bevPlanValid ? 4.1 : 2.4
                let vCTip = max(vCornerMin, min(vVisMax, sqrt(latAccCap / kPredApex)))
                let dBrkTip = input.bevPlanValid
                    ? max(0.0, 0.14 * dVisNow - vPred * 0.18)
                    : max(0.0, 0.45 * dVisNow - vPred * 0.30)
                let vEntryTip = sqrt(vCTip * vCTip + 2.0 * 4.8 * dBrkTip)
                vPlan = min(vPlan, vEntryTip)
            }
            if !input.bevPlanValid && (input.purePursuitCurvatureDeg >= 38.0 || thetaPPForSpeed >= 0.38) {
                vPlan = min(vPlan, vCornerMin + 0.9)
            } else if input.bevPlanValid && (input.purePursuitCurvatureDeg >= 28.0 || thetaPPForSpeed >= 0.36) {
                vPlan = min(vPlan, 11.2)
            }
            let cteEff = min(6.0, abs(cteFiltM))
            let cteDrop = input.bevPlanValid ? 0.045 : 0.18
            let headDrop = input.bevPlanValid ? 0.55 : 0.85
            let vTarget = max(vCornerMin, vPlan / (1.0 + headDrop * pow(thetaPPForSpeed, 1.35) + cteDrop * pow(cteEff, 1.4)))
            let maxAccelCmd = input.bevPlanValid ? 5.8 : 3.4
            let aCmd = max(-9.5, min(maxAccelCmd, 2.35 * (vTarget - vPred)))
            let aNetReq = aCmd + (vPred > 0.05 ? (0.35 + 0.0045 * vPred * vPred) : 0.0)
            // CRITICAL GTA 6 RULE: In `cityCruiseMode`, NEVER press L2 for corner pre-braking at low/medium speed —
            // in GTA 6, holding L2 when slow shifts the gearbox into REVERSE! Coast gently (r2=0..95, l2=0) for corners instead!
            let cornerBrakingAllowed: Bool = cityCruiseMode
                ? false
                : (input.bevPlanValid
                    ? (vPred > vTarget + 0.8 && vPred >= 8.5)
                    : (input.motionEnergy >= 0.045 && vPred >= 6.8 && (input.purePursuitCurvatureDeg >= 26.0 || abs(input.purePursuitHeadingDeg) >= 34.0)))
            if aNetReq < -0.22 && cornerBrakingAllowed {
                let aBrkCmd = (-aNetReq) + 0.55 * ((-aNetReq) - aBrkEst)
                r2Cmd = 0
                let brkCap = input.bevPlanValid ? 220 : 255
                l2Cmd = UInt8(max(45, min(brkCap, Int((255.0 * aBrkCmd / 10.5).rounded()))))
            } else if aNetReq < -0.22 && cityCruiseMode {
                // Smooth engine-braking coast into tight corners without touching L2 (zero accidental reverse shift!)
                r2Cmd = (vPred < 7.0 || input.motionEnergy < 0.030) ? 124 : 0
                l2Cmd = 0
            } else if aNetReq > 0.0 {
                let aEngCmd = aNetReq + 0.35 * (aNetReq - aEngEst)
                let rawR2 = Int((255.0 * aEngCmd / aEngCapNow).rounded())
                // RWD Kamm-Circle Traction Control (TCS): full throttle on straights (up to 78 km/h!),
                // progressively cap rear-wheel torque as steering angle increases so RWD never breaks rear traction into a drift spinout!
                let steerAbs = abs(smoothedSteer)
                let bevTcsR2Cap: Int = {
                    if steerAbs >= 0.42 { return 124 }
                    if steerAbs >= 0.26 { return 158 }
                    if steerAbs >= 0.14 { return 198 }
                    return 248
                }()
                let cityFallbackCap: Int = (steerAbs < 0.22 && input.depthOpenC >= 0.50) ? 215 : (steerAbs < 0.36 ? 168 : 132)
                let maxR2Cap: Int = input.bevPlanValid ? bevTcsR2Cap : (cityCruiseMode ? cityFallbackCap : ((input.wantedStars >= 1) ? 148 : 135))
                let minR2Floor = (min(vVis, vPred) < 3.6 || (vVis < 4.2 && input.purePursuitCurvatureDeg < 15.0)) ? (cityCruiseMode ? 128 : 84) : 0
                r2Cmd = UInt8(max(minR2Floor, min(maxR2Cap, rawR2)))
            } else {
                r2Cmd = (min(vVis, vPred) < 3.6 || (vVis < 4.2 && input.purePursuitCurvatureDeg < 15.0)) ? (cityCruiseMode ? 128 : 84) : 0
            }
        } else if tightTurn {
            r2Cmd = cityCruiseMode ? 115 : ((input.wantedStars >= 1) ? 104 : 96)
        } else if sharpTurn || hasPreBanner || roadVetoUsed {
            r2Cmd = cityCruiseMode ? 128 : ((input.wantedStars >= 1) ? 114 : 102)
        } else if input.wantedStars >= 1 {
            r2Cmd = cityCruiseMode ? 185 : 136
        } else {
            r2Cmd = cityCruiseMode
                ? (abs(smoothedSteer) > 0.35 ? 125 : (input.depthOpenC >= 0.55 ? 192 : 148))
                : (abs(smoothedSteer) > 0.35 ? 102 : 118)
        }
        // Proactive BEV obstacle speed cap when planned trajectory clearance is tight (keeps brisk 50-65 km/h weave!)
        if input.bevPlanValid && l2Cmd == 0 {
            if input.bevPlanBlockedAhead {
                r2Cmd = min(r2Cmd, cityCruiseMode ? 174 : 115)
            } else if input.bevPlanMinClearanceM < 1.6 {
                r2Cmd = min(r2Cmd, cityCruiseMode ? 198 : 185)
            }
        }
        // Accelerated DepthAnythingV2 + Ground Residual FSD S0 Drop-In SpeedCap & Front-Block Brake (`lane_aim_depth_obstacles_proof` law!)
        // CRITICAL GTA 6 PHYSICS GUARD (C52 + C55):
        // 1. SpeedCap throttles fast cruising (`motionEnergy >= 0.032`), while a slow/starting car (`motionEnergy < 0.032`) facing open road
        //    (`depthOpenC >= 0.55`) retains moving throttle (`r2 >= 115`) — in GTA 6, `r2=12..14` cannot overcome rolling friction and causes a fake stall!
        // 2. In GTA 6, holding L2 continuously when slow/stopped shifts into REVERSE! ONLY press L2 when forward center is TRULY blocked
        //    (`depthOpenC < 0.50`) AND the car is moving forward fast (`vPred >= 3.5 || motionEnergy >= 0.032`) AND not already braking (`lastDriveL2 == 0`).
        // C66: Anti-bust 1★+ escape throttle boost — when cops are beside our fender on open road (depthOpenC >= 0.45),
        // NEVER crawl at 14 MPH (r2=115) and get busted outside Pay 'n' Spray! Floor escape throttle >= 215 (185 under FSD speedCap)!
        if input.wantedStars >= 1 && !needUTurn && !tightTurn && !arriving && input.depthOpenC >= 0.45 && l2Cmd == 0 {
            r2Cmd = max(r2Cmd, 215)
        }
        if !inPostReverseEscape && input.fsdSafeSpeedCap < 0.99 {
            let capFrac = max(0.0, min(1.0, input.fsdSafeSpeedCap))
            let capped = UInt8((Double(r2Cmd) * capFrac).rounded())
            if cityCruiseMode {
                // Live GTA 6 DualSense R2 calibration: NEVER let FSD self-hood `safeSpeedCap=0.10` crush R2 to 12/36!
                // 174=crisp turn (~35km/h), 202=gentle bend (~52km/h), 232=straight (~62km/h)!
                let steerMag = abs(smoothedSteer)
                let hdgErr = input.purePursuitDetected ? abs(input.purePursuitHeadingDeg) : 0.0
                let approachingTurn = hasActiveBanner || (hasPreBanner && input.turnBannerFeet <= 85.0)
                let cruiseFloor: UInt8
                if approachingTurn || steerMag >= 0.48 || hdgErr >= 40.0 {
                    cruiseFloor = 172
                } else if hasPreBanner || steerMag >= 0.34 || hdgErr >= 22.0 {
                    cruiseFloor = 208
                } else {
                    cruiseFloor = 242
                }
                r2Cmd = max(cruiseFloor, capped)
            } else if input.wantedStars >= 1 && input.depthOpenC >= 0.38 {
                r2Cmd = max(185, capped)
            } else {
                // C73: Raise low-speed rolling-friction guard from 0.032 -> 0.048 so real GTA 6 street cars cruise smoothly
                // instead of stuttering to R2=12 dead-stop beside roadside curbs/trees (while still throttling fast >=0.055 cruising!).
                r2Cmd = (input.motionEnergy < 0.048 && input.depthOpenC >= 0.55 && capFrac > 0.05) ? max(115, capped) : capped
            }
        }
        // In cityCruiseMode, enforce crisp ~60 km/h (16.7 m/s) cruise law with ZERO R2=12/115 stalls!
        if cityCruiseMode && l2Cmd == 0 && !arriving {
            let steerMag = abs(smoothedSteer)
            let hdgErr = input.purePursuitDetected ? abs(input.purePursuitHeadingDeg) : 0.0
            if needUTurn || inPostReverseEscape {
                r2Cmd = max(r2Cmd, 174)
            } else if vEstMps < 17.5 {
                // Calibrated from live PS5 telemetry: R2=242 straight (steerMag<0.34) holds true ~58-64 km/h!
                // Curves (steerMag>=0.34 or hdg>=22°) cruise at R2=208 (~45 km/h); tight turns slow to R2=172 (~30 km/h)!
                let approachingTurn = hasActiveBanner || (hasPreBanner && input.turnBannerFeet <= 85.0)
                let targetCruiseR2: UInt8
                if approachingTurn || steerMag >= 0.48 || hdgErr >= 40.0 {
                    targetCruiseR2 = 172
                } else if hasPreBanner || steerMag >= 0.34 || hdgErr >= 22.0 {
                    targetCruiseR2 = 208
                } else {
                    targetCruiseR2 = 242
                }
                r2Cmd = max(r2Cmd, targetCruiseR2)
            } else if vEstMps > 19.5 {
                // Smoothly hold ~60-66 km/h on long straights so turns & on-ramps never roll over!
                r2Cmd = min(r2Cmd, 188)
            }
        }
        let fsdCenterTrulyBlocked = cityCruiseMode ? (input.depthOpenC < 0.36) : (input.depthOpenC < 0.50)
        let fsdMovingForwardFast = cityCruiseMode
            ? (input.motionEnergy >= 0.055 && vPred >= 10.0 && lastDriveL2 == 0)
            : ((vPred >= 3.5 || input.motionEnergy >= 0.032) && lastDriveL2 == 0)
        if !cityCruiseMode && !inPostReverseEscape && !inOpenLaunchGrace && fsdCenterTrulyBlocked && fsdMovingForwardFast && input.fsdBrake >= 0.35 {
            r2Cmd = 0
            let fsdL2 = UInt8(min(235, Int((input.fsdBrake * 255.0).rounded())))
            l2Cmd = max(l2Cmd, fsdL2)
        }
        // In cityCruiseMode, NEVER output simultaneous R2 + L2 (brake-torque burnout standing still!)
        if cityCruiseMode && r2Cmd > 0 && l2Cmd > 0 {
            l2Cmd = 0
        }

        // --- PURE ROUTE + DEEPEST-DEPTH-NEAR-ROUTE CONTROLLER (DEFAULT WHEN BEV FEEDBACK IS OFF!) ---
        // Ignores noisy BEV completely: picks the deepest (most open) horizontal depth corridor closest to the GPS route,
        // passes it through ONE critically-damped LPF + slew-rate limiter (zero multi-layer fighting, zero overshoot!),
        // and pairs with over-damped RX closed-loop rear-camera lock!
        // Also owns post-reverse escape so after backing out from a pole/curb, we steer directly into the widest car-width corridor!
        if !input.enableBEVFeedback && !arriving {
            // 1. Desired route direction normalized to horizontal screen FOV [-1.0 (left) .. +1.0 (right)]
            let routeValid = hasActiveBanner || hasPreBanner || input.purePursuitDetected || input.gpsDetected
            let rawRouteNorm: Double = {
                if hasActiveBanner {
                    return max(-1.0, min(1.0, input.turnBannerSteer))
                }
                if input.purePursuitDetected {
                    return max(-1.0, min(1.0, input.purePursuitHeadingDeg / 48.0))
                }
                if input.gpsDetected {
                    return max(-1.0, min(1.0, input.gpsNearOffset * 0.72 + input.gpsFarOffset * 0.28))
                }
                return max(-0.50, min(0.50, input.minimapRoadSteerX * 0.55))
            }()

            // 2. Build 15-bin VEHICLE-WIDTH CORRIDOR openness profile (Morphological Erosion, NOT blur!).
            //    A car spans ~3 horizontal bins (width ~2.0m + 0.5m safety margin). Taking the 3-bin sliding minimum
            //    plus 5-bin outer-shoulder margin immediately seals narrow gaps next to highway pillars / bus stops!
            var rawBins = [Double](repeating: 0.5, count: 15)
            if input.depthBins15.count == 15 {
                rawBins = input.depthBins15
            } else {
                for b in 0..<15 {
                    let u = Double(b) / 14.0
                    rawBins[b] = u < 0.5
                        ? (input.depthOpenL * (1.0 - u * 2.0) + input.depthOpenC * (u * 2.0))
                        : (input.depthOpenC * (1.0 - (u - 0.5) * 2.0) + input.depthOpenR * ((u - 0.5) * 2.0))
                }
            }
            let corridorBins = Self.computeVehicleCorridor15(rawBins: rawBins)
            let frontCenterCorridor = min(corridorBins[6], min(corridorBins[7], corridorBins[8]))

            // 3. Score each horizontal angle u_i in [-0.88 .. +0.88] using VEHICLE-WIDTH corridor clearance!
            //    - At intersections/turns (hasActiveBanner, near pre-banner <=85ft, or |heading|>=38°), boost lambdaRoute to 0.88
            //      so the car commits to the turning street instead of driving straight through the intersection toward deeper straight road!
            //    - When the front 3-bin car-width corridor is obstructed (< 0.36), yield GPS pull (lambdaRoute -> 0.22)
            //      so the car proactively steers around pillars/bus-stops/walls instead of forcing into them.
            let headingMag = input.purePursuitDetected ? abs(input.purePursuitHeadingDeg) : 0.0
            let curvMag = input.purePursuitDetected ? input.purePursuitCurvatureDeg : 0.0
            let committingTurn = !inPostReverseEscape && !needUTurn
                && (hasActiveBanner || (hasPreBanner && input.turnBannerFeet <= 85.0) || (headingMag >= 38.0 && headingMag < 95.0))
            let baseLambda: Double = inPostReverseEscape
                ? 0.18
                : (routeValid ? (committingTurn ? 0.88 : 0.54) : 0.22)
            let lambdaRoute: Double = (frontCenterCorridor < 0.36) ? min(baseLambda, 0.20) : baseLambda
            var scores = [Double](repeating: -10.0, count: 15)
            var bestIdx = 7
            var bestScore = -1e9
            for b in 0..<15 {
                let u = -0.88 + Double(b) * (1.76 / 14.0)
                let open = corridorBins[b]
                // Hard vehicle-width block (< 0.32) + soft tight-gap warning (0.32..0.44)
                let obsPenalty: Double
                if open < 0.32 {
                    obsPenalty = -0.85
                } else if open < 0.44 {
                    obsPenalty = -0.35 * (0.44 - open) / 0.12
                } else {
                    obsPenalty = 0.0
                }
                // Inner-wheel cut-corner protection: when aiming far left/right, penalize close obstacles on the turning inner corner
                var innerCutPenalty = 0.0
                if u > 0.25 {
                    let innerMin = min(rawBins[min(14, b + 1)], rawBins[min(14, b + 2)])
                    if innerMin < 0.32 { innerCutPenalty = -0.22 }
                } else if u < -0.25 {
                    let innerMin = min(rawBins[max(0, b - 1)], rawBins[max(0, b - 2)])
                    if innerMin < 0.32 { innerCutPenalty = -0.22 }
                }
                let sc = open + obsPenalty + innerCutPenalty - lambdaRoute * abs(u - rawRouteNorm)
                scores[b] = sc
                if sc > bestScore {
                    bestScore = sc
                    bestIdx = b
                }
            }
            // Sub-bin 3-point weighted centroid around bestIdx (strictly skipping hard-blocked neighbors < 0.32!)
            let lo = max(0, bestIdx - 1), hi = min(14, bestIdx + 1)
            var wSum = 0.0, uSum = 0.0
            let minLocal = scores[lo...hi].min() ?? 0.0
            for b in lo...hi {
                if b != bestIdx && corridorBins[b] < 0.32 { continue }
                let u = -0.88 + Double(b) * (1.76 / 14.0)
                let w = max(0.05, scores[b] - minLocal + 0.12)
                wSum += w
                uSum += w * u
            }
            let deepestNearRouteNorm = (wSum > 1e-6) ? (uSum / wSum) : 0.0
            let bestOpenDepth = corridorBins[bestIdx]

            // 4. Handle post-reverse escape cleanly first (100% trust vehicle-width open corridor so we never turn back into the same pillar!),
            //    then handle sharp turns ONLY when the turning side actually has an open street (turnSideOpen >= 0.48),
            //    so we NEVER blind-turn early into roadside buildings/shops before reaching the real intersection!
            let pureTargetSteer: Double
            if inPostReverseEscape {
                pureTargetSteer = max(-0.82, min(0.82, deepestNearRouteNorm * 0.90))
            } else if needUTurn {
                pureTargetSteer = (input.purePursuitHeadingDeg >= 0 ? 0.82 : -0.82)
            } else if hasActiveBanner || headingMag >= 42.0 {
                let turnDir = hasActiveBanner ? rawRouteNorm : (input.purePursuitHeadingDeg >= 0 ? 0.78 : -0.78)
                let turnSideOpen: Double = (turnDir < 0)
                    ? max(corridorBins[1], max(corridorBins[2], max(corridorBins[3], corridorBins[4])))
                    : max(corridorBins[10], max(corridorBins[11], max(corridorBins[12], corridorBins[13])))
                if turnSideOpen >= 0.48 && frontCenterCorridor >= 0.36 {
                    // Turning side is genuinely an open cross-street: commit cleanly into the corner!
                    let wTurn = 0.56
                    pureTargetSteer = max(-0.82, min(0.82, turnDir * wTurn + deepestNearRouteNorm * (1.0 - wTurn)))
                } else {
                    // Turning side is still building wall / sidewalk: follow the deepest car-width road corridor until intersection opens!
                    pureTargetSteer = max(-0.82, min(0.82, deepestNearRouteNorm * 0.88))
                }
            } else {
                // Normal cruise: aim cleanly at the widest/deepest car-width corridor closest to the route
                let steerGain = (frontCenterCorridor < 0.36) ? 0.92 : ((abs(deepestNearRouteNorm) <= 0.25) ? 0.72 : 0.86)
                pureTargetSteer = max(-0.82, min(0.82, deepestNearRouteNorm * steerGain))
            }

            // 5. Critically-damped single-stage filter: LPF (tau = 0.16s) + strict slew limit -> ZERO overshoot!
            let alphaPure = 1.0 - exp(-dt / 0.16)
            let lpfPure = smoothedSteer + (pureTargetSteer - smoothedSteer) * alphaPure
            let maxStepPure = (needUTurn ? 4.2 : ((frontCenterCorridor < 0.36 || committingTurn) ? 3.2 : 2.4)) * dt
            smoothedSteer += max(-maxStepPure, min(maxStepPure, lpfPure - smoothedSteer))
            let pureSteerInt = Int16(max(-32767, min(32767, Int((smoothedSteer * 32767.0).rounded()))))

            // 6. Predictive corner-entry throttle + VEHICLE-WIDTH corridor speed control (ZERO L2 brake spikes!)
            //    Slow down EARLY before real intersections (turnBannerFeet>0 && <=85ft, or headingMag>=46° / curvMag>=60°),
            //    while keeping crisp 185-212 cruising speed on open straights (never throttled down by 0-ft "Keep Right" lane hints!).
            let steerMag = abs(smoothedSteer)
            let fastIntoSharpCorner = (hasActiveBanner || headingMag >= 46.0 || (hasPreBanner && input.turnBannerFeet <= 85.0) || curvMag >= 60.0)
            let approachingCorner = hasPreBanner || headingMag >= 26.0 || curvMag >= 38.0 || steerMag >= 0.34
            let pureR2: UInt8 = {
                if fastIntoSharpCorner {
                    // Gently lift throttle to engine-brake if carrying high speed into a tight 90° intersection!
                    return (input.motionEnergy >= 0.062) ? 88 : 146
                }
                if frontCenterCorridor < 0.36 || bestOpenDepth < 0.40 { return 142 }
                if needUTurn || bestOpenDepth < 0.48 || steerMag >= 0.52 { return 158 }
                if approachingCorner || bestOpenDepth < 0.58 { return 176 }
                if bestOpenDepth >= 0.62 && steerMag < 0.22 && headingMag < 20.0 && curvMag < 28.0 { return 212 }
                return 192
            }()
            lastDriveR2 = pureR2
            lastDriveL2 = 0
            lastGridDriverOutput = nil

            let pureTailLock = computeTailLockRx(
                arrowDeg: input.purePursuitArrowDeg,
                arrowDetected: input.purePursuitArrowDetected,
                dt: dt,
                allowed: !reverseActive,
                steerFeedforward: smoothedSteer
            )
            let pureSignal = smoothedSteer <= -0.30 ? -1 : (smoothedSteer >= 0.30 ? 1 : 0)
            let sigTag = pureSignal < 0 ? "◀" : (pureSignal > 0 ? "▶" : "")
            let lckTag = pureTailLock.active
                ? "🔒RX(\(Int(input.purePursuitArrowDeg))°)"
                : (input.purePursuitArrowDetected ? "🔒穩(\(Int(input.purePursuitArrowDeg))°)" : "")
            let routeTag = input.purePursuitDetected
                ? "路線\(Int(input.purePursuitHeadingDeg))°"
                : (hasActiveBanner ? "HUD(\(Int(input.turnBannerFeet))ft)" : "道路")

            return Output(
                lx: pureSteerInt, ly: 0, rx: pureTailLock.rx, ry: 0,
                r2: pureR2, l2: 0,
                tapL3Horn: false,
                tapR3Recenter: false,
                turnSignal: pureSignal,
                carGyroYawDeg: carGyroYawDeg,
                rearViewAnchored: rearViewAnchored,
                tailLockActive: pureTailLock.active,
                tailLockArrowDeg: input.purePursuitArrowDeg,
                phase: .driveToDropOff,
                statusZh: "🚗 [純路線+車寬Depth] \(sigTag)\(lckTag) \(routeTag)→車寬槽(\(Int(bestOpenDepth * 100))%・瞄\(String(format: "%+.2f", deepestNearRouteNorm))) LX=\(String(format: "%+.2f", smoothedSteer)) R2=\(pureR2)",
                requestMapDropOff: needMapNow,
                isInVehicle: true
            )
        }

        // --- PRODUCTION `OccupancyGridDriver` AUTHORITY (100/100 5-Lane Verified Pure-BEV Controller!) ---
        // Active ONLY when `enableBEVFeedback == true` AND high-resolution BEV (`gridSize >= 100`) is provided!
        var finalSteerInt = steerInt
        var gridDriverUsed = false
        let liveGridReliable = input.enableBEVFeedback && (input.occupancyGrid.gridSize >= 100)
        if !arriving && !needUTurn && !inPostReverseEscape && !hasActiveBanner
            && liveGridReliable
            && OccupancyGridDriver.hasUsableMap(input.occupancyGrid) {
            let activeNavRoute: [DrivingCVCore.BEVRoutePoint] = (input.navRoutePoints.count >= 2)
                ? input.navRoutePoints
                : OccupancyGridDriver.synthesizeNavRoute(
                    steerBias: hasActiveGPS ? gpsLookahead : input.minimapRoadSteerX,
                    horizonM: 36.0
                )
            let speedForGD = input.occupancyGrid.voValid
                ? max(vPred, input.occupancyGrid.voSpeedMps)
                : vPred
            let yawRateForGD = input.occupancyGrid.voValid
                ? (input.occupancyGrid.voYawRateDegPerSec * Double.pi / 180.0)
                : yawRateEst
            let gdOut = occupancyGridDriver.step(
                snapshot: input.occupancyGrid,
                navRoute: activeNavRoute,
                speedMps: speedForGD,
                yawRateRad: yawRateForGD,
                dt: dt
            )
            lastGridDriverOutput = gdOut
            gridDriverUsed = true

            // Direct steering authority from `OccupancyGridDriver`, enhanced with Nav-Coupled Dark-Depth Vehicle Evasion
            var blendedSteer = gdOut.steerLx
            if input.horizonAim.available {
                if input.horizonAim.evadingVehicle {
                    blendedSteer = max(-1.0, min(1.0, gdOut.steerLx * 0.45 + input.horizonAim.aimSteer * 0.55))
                } else if input.horizonAim.navAligned {
                    blendedSteer = max(-1.0, min(1.0, gdOut.steerLx * 0.80 + input.horizonAim.aimSteer * 0.20))
                }
            }
            smoothedSteer = blendedSteer
            finalSteerInt = Int16(max(-32767, min(32767, Int((blendedSteer * 32767.0).rounded()))))

            // Longitudinal throttle / brake with GTA 6 anti-reverse-shift safety:
            // In GTA 6, holding L2 at low speed (< 5.5 m/s) engages REVERSE gear! Coast cleanly at low speeds instead.
            let canApplyBrakesInGTA6 = (speedForGD >= 5.5 && input.motionEnergy >= 0.032)
            let horizonBrakeUrgent = input.horizonAim.available && input.horizonAim.imminentCollision
            if gdOut.brakeL2 >= 0.10 || horizonBrakeUrgent {
                r2Cmd = 0
                let reqBrake = horizonBrakeUrgent ? max(gdOut.brakeL2, 0.72) : gdOut.brakeL2
                l2Cmd = canApplyBrakesInGTA6
                    ? UInt8(max(45, min(235, Int((reqBrake * 255.0).rounded()))))
                    : 0
            } else {
                l2Cmd = 0
                let rawGdR2 = Int((gdOut.throttleR2 * 255.0).rounded())
                let rollingFloor = (speedForGD < 4.0 && gdOut.freeDistM >= 5.0) ? (cityCruiseMode ? 140 : 118) : 0
                r2Cmd = UInt8(max(rollingFloor, min(255, rawGdR2)))
            }
            if input.wantedStars >= 1 && gdOut.mode != 4 && !horizonBrakeUrgent && gdOut.freeDistM >= 6.0 && l2Cmd == 0 {
                r2Cmd = max(r2Cmd, 205)
            }
            if r2Cmd > 0 && l2Cmd > 0 {
                l2Cmd = 0
            }
        } else {
            lastGridDriverOutput = nil
            // Non-grid-driver fallback: NEVER let unfiltered `horizonAim` overwrite `smoothedSteer` by 65%
            // (previously caused 25x ±0.95 bang-bang steering reversals & L2=185 spike pulses in 30s!).
            if !arriving && !needUTurn && !inPostReverseEscape && !hasActiveBanner && input.horizonAim.available {
                if cityCruiseMode {
                    // In cityCruiseMode: only allow gentle slew-limited evasion nudge when evading a real vehicle,
                    // and NEVER trigger single-frame L2=185 brake spikes (coast R2 gently instead!).
                    if input.horizonAim.evadingVehicle {
                        let targetFused = max(-0.75, min(0.75, smoothedSteer * 0.78 + input.horizonAim.aimSteer * 0.22))
                        let stepCap = 2.4 * dt
                        smoothedSteer += max(-stepCap, min(stepCap, targetFused - smoothedSteer))
                        finalSteerInt = Int16(max(-32767, min(32767, Int((smoothedSteer * 32767.0).rounded()))))
                    }
                    if input.horizonAim.imminentCollision {
                        r2Cmd = min(r2Cmd, 118)
                    }
                } else {
                    let hWeight = input.horizonAim.evadingVehicle ? 0.35 : (hasActiveGPS ? 0.18 : 0.40)
                    let targetFused = max(-1.0, min(1.0, smoothedSteer * (1.0 - hWeight) + input.horizonAim.aimSteer * hWeight))
                    let stepCap = 3.5 * dt
                    smoothedSteer += max(-stepCap, min(stepCap, targetFused - smoothedSteer))
                    finalSteerInt = Int16(max(-32767, min(32767, Int((smoothedSteer * 32767.0).rounded()))))
                    if input.horizonAim.imminentCollision && vPred >= 5.5 && input.motionEnergy >= 0.032 {
                        r2Cmd = 0
                        l2Cmd = max(l2Cmd, 185)
                    }
                }
            }
        }

        lastDriveR2 = r2Cmd
        lastDriveL2 = l2Cmd

        // Integrate Internal Vehicle Gyroscope (bicycle-model yaw + minimap arrow fusion — zero blind (R) camera spinning!)
        let gyroStepDeg = (yawRateEst * 180.0 / Double.pi) * dt
        var nextYaw = carGyroYawDeg + gyroStepDeg
        if input.purePursuitDetected {
            var diffArrow = input.purePursuitArrowDeg - nextYaw
            while diffArrow > 180.0 { diffArrow -= 360.0 }
            while diffArrow <= -180.0 { diffArrow += 360.0 }
            nextYaw += diffArrow * 0.25
        }
        while nextYaw > 180.0 { nextYaw -= 360.0 }
        while nextYaw <= -180.0 { nextYaw += 360.0 }
        carGyroYawDeg = nextYaw

        // Turn Signal + Left/Right Clearance Check
        let turnSignalNow: Int = {
            if hasActiveBanner || hasPreBanner {
                return input.turnBannerSteer < -0.35 ? -1 : (input.turnBannerSteer > 0.35 ? 1 : 0)
            }
            if smoothedSteer <= -0.35 { return -1 }
            if smoothedSteer >= 0.35 { return 1 }
            return 0
        }()

        // Front-Vehicle Horn Trigger (L3): if an NPC vehicle is closely ahead in our lane, tap L3 horn (2.8s cooldown)
        // CRITICAL GTA 6 SAFETY: NEVER overlap L3 + R3 (L3+R3 triggers Jason's Special Ability dark vignette & hides minimap!),
        // and keep L3/R3 disabled in `cityCruiseMode` so the HUD minimap stays 100% visible throughout >1-mile cruises!
        let closeLeadCar = Self.hasBlockingVehicleAhead(input.vehicles)
        if !cityCruiseMode && closeLeadCar && (input.nowTs - lastHornAt) >= 2.8 && (input.nowTs - lastR3RecenterAt) >= 1.2 {
            lastHornAt = input.nowTs
            hornHoldUntil = input.nowTs + 0.22
        }
        let hornNow = !cityCruiseMode && (input.nowTs < hornHoldUntil) && !isR3DoubleTapPulseActive(nowTs: input.nowTs)

        let guideTag: String
        if gridDriverUsed, let gd = lastGridDriverOutput {
            let modeStr: String = {
                switch gd.mode {
                case 1: return "MAX150"
                case 2: return "入彎煞車"
                case 3: return "BEV繞障"
                case 4: return "緊急防撞"
                default: return "巡航加速"
                }
            }()
            guideTag = "GridDriver[\(modeStr)・淨空\(String(format: "%.1f", gd.freeDistM))m・偏\(String(format: "%+.1f", gd.selectedOffsetM))m]"
        } else if arriving {
            guideTag = "抵達修車/投放點緩進(\(Int(input.gpsDistanceMeters ?? 0))m)"
        } else if inPostReverseEscape {
            guideTag = "脫障對齊柏油路"
        } else if needUTurn {
            guideTag = "PurePursuit掉頭(\(Int(input.purePursuitHeadingDeg))°)"
        } else if l2Cmd > 0 {
            guideTag = "入彎預煞(曲率\(Int(input.purePursuitCurvatureDeg))°・L2=\(l2Cmd))"
        } else if roadVetoUsed {
            guideTag = "柏油路CV閃牆(L\(Int(input.roadOpenL * 100))/R\(Int(input.roadOpenR * 100))%)"
        } else if hasActiveBanner {
            guideTag = "HUD轉向(\(Int(input.turnBannerFeet))ft)"
        } else if hasPreBanner {
            guideTag = "預告轉彎(\(Int(input.turnBannerFeet))ft)"
        } else if input.purePursuitDetected {
            guideTag = "BEV貼線(\(Int(input.purePursuitHeadingDeg))°・箭頭\(Int(input.purePursuitArrowDeg))°・CTE \(String(format: "%.1f", cteFiltM))m)"
        } else if input.gpsDetected {
            guideTag = "青綠GPS+柏油CV"
        } else {
            guideTag = "小地圖+柏油CV"
        }
        // Closed-loop right-stick (RX) rear-view camera lock (±20° hard guard using minimap player dart arrow):
        // Replaces live-proven-ineffective R3 double-tap with direct PD RX tracking that locks behind the car
        // even when stationary or turning sharply, with zero GPS-route dependency!
        let tailLock = computeTailLockRx(
            arrowDeg: input.purePursuitArrowDeg,
            arrowDetected: input.purePursuitArrowDetected,
            dt: dt,
            allowed: !reverseActive,
            steerFeedforward: smoothedSteer
        )
        let signalTag = turnSignalNow < 0 ? "◀" : (turnSignalNow > 0 ? "▶" : "")
        let hornTag = hornNow ? "📢" : ""
        let lockTag = tailLock.active
            ? "🔒RX鎖尾(\(Int(input.purePursuitArrowDeg))°→\(Int((Double(tailLock.rx) / 327.67).rounded()))%)"
            : (input.purePursuitArrowDetected ? "🔒鎖尾穩(\(Int(input.purePursuitArrowDeg))°)" : "")

        return Output(
            lx: finalSteerInt, ly: 0, rx: tailLock.rx, ry: 0,
            r2: r2Cmd, l2: l2Cmd,
            tapL3Horn: hornNow,
            tapR3Recenter: false,
            turnSignal: turnSignalNow,
            carGyroYawDeg: carGyroYawDeg,
            rearViewAnchored: rearViewAnchored,
            tailLockActive: tailLock.active,
            tailLockArrowDeg: input.purePursuitArrowDeg,
            phase: .driveToDropOff,
            statusZh: "🚗 [Clean] \(signalTag)\(hornTag)\(lockTag)駛往投放點（\(guideTag)・油門=\(r2Cmd)）",
            requestMapDropOff: needMapNow,
            isInVehicle: true
        )
    }

    /// Shared 15-bin vehicle-width corridor guidance snapshot for both `CleanSellCarController`
    /// and `WorldModelS0Driver` (ensures both drivers share identical car-width safety & corner slowdown signals).
    public struct CorridorGuidance: Sendable {
        public let corridorBins15: [Double]
        public let aimNorm: Double
        public let bestOpenDepth: Double
        public let frontCenterCorridor: Double
        public let turnSideOpen: Double
        public let approachingCorner: Bool
        public let fastIntoSharpCorner: Bool
    }

    public static func computeCorridorGuidance(
        rawBins: [Double],
        routeValid: Bool,
        rawRouteNorm: Double,
        headingMag: Double,
        curvMag: Double,
        hasActiveBanner: Bool,
        hasPreBanner: Bool,
        turnBannerFeet: Double,
        inPostReverseEscape: Bool = false
    ) -> CorridorGuidance {
        let corridorBins = computeVehicleCorridor15(rawBins: rawBins)
        let frontCenterCorridor = min(corridorBins[6], min(corridorBins[7], corridorBins[8]))
        let committingTurn = !inPostReverseEscape
            && (hasActiveBanner || (hasPreBanner && turnBannerFeet > 0.0 && turnBannerFeet <= 85.0) || (headingMag >= 38.0 && headingMag < 95.0))
        let baseLambda: Double = inPostReverseEscape
            ? 0.18
            : (routeValid ? (committingTurn ? 0.88 : 0.54) : 0.22)
        let lambdaRoute: Double = (frontCenterCorridor < 0.36) ? min(baseLambda, 0.20) : baseLambda

        var scores = [Double](repeating: -10.0, count: 15)
        var bestIdx = 7
        var bestScore = -1e9
        for b in 0..<15 {
            let u = -0.88 + Double(b) * (1.76 / 14.0)
            let open = corridorBins[b]
            let obsPenalty: Double = (open < 0.32) ? -0.85 : ((open < 0.44) ? (-0.35 * (0.44 - open) / 0.12) : 0.0)
            var innerCutPenalty = 0.0
            if u > 0.25 {
                let innerMin = min(rawBins[min(14, b + 1)], rawBins[min(14, b + 2)])
                if innerMin < 0.32 { innerCutPenalty = -0.22 }
            } else if u < -0.25 {
                let innerMin = min(rawBins[max(0, b - 1)], rawBins[max(0, b - 2)])
                if innerMin < 0.32 { innerCutPenalty = -0.22 }
            }
            let sc = open + obsPenalty + innerCutPenalty - lambdaRoute * abs(u - rawRouteNorm)
            scores[b] = sc
            if sc > bestScore {
                bestScore = sc
                bestIdx = b
            }
        }
        let lo = max(0, bestIdx - 1), hi = min(14, bestIdx + 1)
        var wSum = 0.0, uSum = 0.0
        let minLocal = scores[lo...hi].min() ?? 0.0
        for b in lo...hi {
            if b != bestIdx && corridorBins[b] < 0.32 { continue }
            let u = -0.88 + Double(b) * (1.76 / 14.0)
            let w = max(0.05, scores[b] - minLocal + 0.12)
            wSum += w
            uSum += w * u
        }
        let aimNorm = (wSum > 1e-6) ? (uSum / wSum) : 0.0
        let turnSideOpen: Double = (rawRouteNorm < 0)
            ? max(corridorBins[1], max(corridorBins[2], max(corridorBins[3], corridorBins[4])))
            : max(corridorBins[10], max(corridorBins[11], max(corridorBins[12], corridorBins[13])))
        let fastIntoSharpCorner = (hasActiveBanner || headingMag >= 46.0 || (hasPreBanner && turnBannerFeet > 0.0 && turnBannerFeet <= 85.0) || curvMag >= 60.0)
        let approachingCorner = hasPreBanner || headingMag >= 26.0 || curvMag >= 38.0
        return CorridorGuidance(
            corridorBins15: corridorBins,
            aimNorm: aimNorm,
            bestOpenDepth: corridorBins[bestIdx],
            frontCenterCorridor: frontCenterCorridor,
            turnSideOpen: turnSideOpen,
            approachingCorner: approachingCorner,
            fastIntoSharpCorner: fastIntoSharpCorner
        )
    }

    /// Computes a 15-bin VEHICLE-WIDTH safe corridor openness profile via morphological erosion
    /// (3-bin car-body sliding minimum + 5-bin outer-shoulder safety margin + outer edge blind-spot damping).
    /// Seals narrow gaps next to highway pillars, bus stops, and parked cars so the car never clips its corner.
    public static func computeVehicleCorridor15(rawBins: [Double]) -> [Double] {
        guard rawBins.count == 15 else {
            return [Double](repeating: 0.5, count: 15)
        }
        var out = [Double](repeating: 0.0, count: 15)
        for b in 0..<15 {
            let center = max(0.0, min(1.0, rawBins[b]))
            // Core 3-bin car width footprint (~2.0m car + 0.5m clearance)
            let left1 = (b > 0) ? max(0.0, min(1.0, rawBins[b - 1])) : center * 0.72
            let right1 = (b < 14) ? max(0.0, min(1.0, rawBins[b + 1])) : center * 0.72
            let coreMin3 = min(left1, min(center, right1))
            // Outer 5-bin shoulder proximity damping (prevents scraping side mirrors / curbs)
            let left2 = (b >= 2) ? max(0.0, min(1.0, rawBins[b - 2])) : center * 0.78
            let right2 = (b <= 12) ? max(0.0, min(1.0, rawBins[b + 2])) : center * 0.78
            let shoulderMin = min(left2, right2)
            var val = coreMin3 * 0.82 + min(coreMin3, shoulderMin) * 0.18
            // Suppress extreme outer screen edges (no visibility past FOV boundary)
            if b == 0 || b == 14 {
                val *= 0.85
            }
            out[b] = max(0.0, min(1.0, val))
        }
        return out
    }
}
