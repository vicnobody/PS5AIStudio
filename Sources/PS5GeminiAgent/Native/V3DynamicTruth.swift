import Foundation

/// BEV V3.8k (`ML → 提供狀態 → GPU 修飾 → CPU 決定`, `CPU > GPU > ML`):
/// Canonical Tier-2 GPU/Multi-Frame Dynamic Physical Truth snapshot overriding raw per-frame ML hallucinations.
/// Exact 14-key camelCase contract shared 1:1 with `FSM v231` (`obs.dynamicTruth`):
///   `physMoving`, `physSpeedMps`, `physSignedSpeedMps`, `physStuckPushing`, `physStuckSec`,
///   `physEngineActive`, `physDeadEngineSec`, `physSeatedInCar`, `physInWater`,
///   `physCameraHorizonOk`, `physPitchDeg`, `physBestOpenSteer`, `physBestClearM`, `physBestRevDir`
/// plus advisory `physForwardCrawlOk` & `refinedS1`.
public struct V3DynamicTruth: Codable, Equatable, Sendable {
    public let physMoving: Bool
    public let physSpeedMps: Double
    public let physSignedSpeedMps: Double
    public let physStuckPushing: Bool
    public let physStuckSec: Double
    public let physEngineActive: Bool
    public let physDeadEngineSec: Double
    public let physSeatedInCar: Bool
    public let physInWater: Bool
    public let physCameraHorizonOk: Bool
    public let physPitchDeg: Double
    public let physBestOpenSteer: Double
    public let physBestClearM: Double
    public let physBestRevDir: Int
    public let physForwardCrawlOk: Bool
    public let refinedS1: String

    public init(
        physMoving: Bool = false,
        physSpeedMps: Double = 0.0,
        physSignedSpeedMps: Double = 0.0,
        physStuckPushing: Bool = false,
        physStuckSec: Double = 0.0,
        physEngineActive: Bool = false,
        physDeadEngineSec: Double = 0.0,
        physSeatedInCar: Bool = false,
        physInWater: Bool = false,
        physCameraHorizonOk: Bool = true,
        physPitchDeg: Double = 0.0,
        physBestOpenSteer: Double = 0.0,
        physBestClearM: Double = 7.5,
        physBestRevDir: Int = 0,
        physForwardCrawlOk: Bool = true,
        refinedS1: String = "unknown"
    ) {
        self.physMoving = physMoving
        self.physSpeedMps = physSpeedMps.isFinite ? max(0.0, min(32.0, physSpeedMps)) : 0.0
        self.physSignedSpeedMps = physSignedSpeedMps.isFinite ? max(-16.0, min(32.0, physSignedSpeedMps)) : 0.0
        self.physStuckPushing = physStuckPushing
        self.physStuckSec = physStuckSec.isFinite ? max(0.0, physStuckSec) : 0.0
        self.physEngineActive = physEngineActive
        self.physDeadEngineSec = physDeadEngineSec.isFinite ? max(0.0, physDeadEngineSec) : 0.0
        self.physSeatedInCar = physSeatedInCar
        self.physInWater = physInWater
        self.physCameraHorizonOk = physCameraHorizonOk
        self.physPitchDeg = physPitchDeg.isFinite ? max(-70.0, min(25.0, physPitchDeg)) : 0.0
        self.physBestOpenSteer = physBestOpenSteer.isFinite ? max(-1.0, min(1.0, physBestOpenSteer)) : 0.0
        self.physBestClearM = physBestClearM.isFinite ? max(0.0, min(32.0, physBestClearM)) : 7.5
        self.physBestRevDir = max(-1, min(1, physBestRevDir))
        self.physForwardCrawlOk = physForwardCrawlOk
        self.refinedS1 = refinedS1
    }

    public static let empty = V3DynamicTruth()

    @inline(__always)
    private static func r3(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 1000.0).rounded() / 1000.0
    }

    @inline(__always)
    private static func r2(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 100.0).rounded() / 100.0
    }

    public func toDictionary() -> [String: Any] {
        [
            "physMoving": physMoving,
            "physSpeedMps": Self.r3(physSpeedMps),
            "physSignedSpeedMps": Self.r3(physSignedSpeedMps),
            "physStuckPushing": physStuckPushing,
            "physStuckSec": Self.r2(physStuckSec),
            "physEngineActive": physEngineActive,
            "physDeadEngineSec": Self.r2(physDeadEngineSec),
            "physSeatedInCar": physSeatedInCar,
            "physInWater": physInWater,
            "physCameraHorizonOk": physCameraHorizonOk,
            "physPitchDeg": Self.r2(physPitchDeg),
            "physBestOpenSteer": Self.r3(physBestOpenSteer),
            "physBestClearM": Self.r2(physBestClearM),
            "physBestRevDir": physBestRevDir,
            "physForwardCrawlOk": physForwardCrawlOk,
            "refinedS1": refinedS1,
        ]
    }

    /// Tier-2 GPU/geometric sanitization of raw ML multi-label `s1.activeStates`:
    /// strips unvetoed `"is_in_water"` on dry concrete/sky and `"is_in_vehicle"` when standing on foot!
    public static func sanitizeActiveStates(
        emaProbs: [Double],
        judgedState: V3S1State,
        hardOnFootNow: Bool,
        skyZenithNotWaterNow: Bool
    ) -> [String] {
        var out: [String] = []
        let n = min(emaProbs.count, V3S1Perception.gameStateNames13.count)
        for i in 0..<n {
            let p = emaProbs[i]
            guard p.isFinite && p >= 0.48 else { continue }
            if i == 5 && (judgedState != .inWater || skyZenithNotWaterNow) {
                continue
            }
            if i == 3 && (hardOnFootNow || judgedState != .inVehicle) {
                continue
            }
            out.append(V3S1Perception.gameStateNames13[i])
        }
        return out
    }
}

/// Stateful Tier-2 GPU/Multi-Frame Dynamic Physical Truth Refiner (`GPU > ML`).
/// Thread-safe via internal lock; zero allocations per tick; strict finite guarantees.
public final class V3DynamicTruthRefiner: @unchecked Sendable {
    public struct Input: Sendable {
        public let dtSec: Double
        public let s1State: V3S1State
        public let probsOnFoot: Double
        public let minimapVisible: Bool
        public let minimapDiff: Double
        public let motionEma: Double
        public let mlEgoSpeed: Double
        public let flowMagMean: Double
        public let flowYawRate: Double
        public let flowDiv: Double
        public let r2Norm: Double
        public let l2Norm: Double
        public let lxNorm: Double
        public let lyNorm: Double
        public let rxNorm: Double
        public let r3Pressed: Bool
        public let protagonistStandingVisible: Bool
        public let isOnFootNpcPrompt: Bool
        public let isWaterSwimOcr: Bool
        /// BEV V3.8o (#2861/#2863 P0 #2): Pause/Map menu OCR corroboration (`地圖`/`遊戲`/`設定`/`攝影工坊`/`返回`)
        /// prevents pause-fade `s1 = .onFoot` frames from wiping `physEngineActive` or `wasSeatedInGameplay`!
        public let isPauseOrMapMenuOcr: Bool
        public let lowerCenterVehFrac: Double
        public let nearestVehArea: Double
        public let waterFrac: Double
        public let skyFrac: Double
        public let depthClearanceCenter: Double
        public let corridorDepthCenter: Double
        public let rawCamPitchEstDeg: Double
        public let bevPitchDeg: Double
        public let bevVHorPx: Double
        public let bevEgoSpeedMps: Double
        public let bevEgoMaskActiveCells: Int
        public let bevL5ContactLocked: Bool
        public let bevBestArcSteer: Double
        public let bevBestFwdClearM: Double
        public let bevBestRevDir: Int
        public let audioActive: Bool
        public let audioEngineRpm: Double
        /// BEV V3.8l (#2810): Stage-5.3 chase-cam ego vehicle visibility & coverage (`x:[34..66%], y:[58..92%]`)
        /// prevents stationary wall-pinned running cars from false-unseating after 0.45s!
        public let egoCarVisible: Bool
        public let egoCarCoverage: Double
        /// BEV V3.8l (#2810) + BEV V3.8r (#2916 P1 #2): Minimap water/road/land radar geography + BEV water cells
        /// prevent dry city pavement & 2-star flashing blue wanted-minimap artifacts from firing `physInWater`!
        public let minimapGeoWaterMax: Double
        public let minimapGeoRoadAhead: Double
        public let minimapGeoLandConf: Double
        public let bevWaterCells: Int
        public let minimapGeoWaterAhead: Double
        public let minimapGeoWaterLeft: Double
        public let minimapGeoWaterRight: Double
        /// BEV V3.8s (#2932 P0 #1): Seated-only vehicle OCR (`換座位`/`切换座位`) & exterior door/hood/trunk OCR guard
        /// promote seated engine-off cars cleanly while blocking false promotions when standing outside a locked door!
        public let isSeatedVehicleOcr: Bool
        public let isDoorExteriorPrompt: Bool
        /// BEV V3.8t (#2950 P0 #1): Explicit Triangle exit press & BEV top-down occlusion flag prevent
        /// tree-canopy / overhead-foliage occlusion of a running car (`E338 c07`) from falsely unseating
        /// `physSeatedInCar` / `physEngineActive`, while keeping `5d` `triangle` bailout (`0.45s`),
        /// standing exit (`0.35s`), on-foot walk-away (`0.80s`), and unprompted car-gone (`2.50s`) crisp!
        public let isTrianglePressed: Bool
        public let bevTopDownActive: Bool
        /// BEV V3.8u (#2964 P1 #4): Full-frame SemSeg class-3 (`Vehicle`) pixel fraction (`s1.vehFrac`)
        /// separates genuine seated engine-off chase-cam vehicles (`E337 c06`: `vf=0.152..0.188 >= 0.14`)
        /// from standing outside / on the roof of a pinned car (`E339 c05`: `vf=0.082..0.115 < 0.14, egoMask=0`)!
        public let vehFrac: Double
        /// BEV V3.8x (`#3051` Fix #2 / `E347 c09/c10`): Severe `<1m` tree-canopy camera occlusion signals from
        /// `SharpDepthM4_V2` (`sharpDepthV2Active && validRatio < 0.25`) + active GPS route hold confirmed seated
        /// `in_vehicle` state across leaf occlusion (`vehFrac 0.007..0.10`), while yielding immediately to explicit
        /// `triangle` bailout, clear unobstructed view (`validRatio >= 0.45`), or bounded ceiling (`15s`/`6s`).
        public let sharpDepthV2Active: Bool
        public let sharpDepthV2ValidRatio: Double
        public let gpsRouteActive: Bool

        public init(
            dtSec: Double = 0.033,
            s1State: V3S1State = .unknown,
            probsOnFoot: Double = 0.0,
            minimapVisible: Bool = true,
            minimapDiff: Double = 0.0,
            motionEma: Double = 0.0,
            mlEgoSpeed: Double = 0.0,
            flowMagMean: Double = 0.0,
            flowYawRate: Double = 0.0,
            flowDiv: Double = 0.0,
            r2Norm: Double = 0.0,
            l2Norm: Double = 0.0,
            lxNorm: Double = 0.0,
            lyNorm: Double = 0.0,
            rxNorm: Double = 0.0,
            r3Pressed: Bool = false,
            protagonistStandingVisible: Bool = false,
            isOnFootNpcPrompt: Bool = false,
            isWaterSwimOcr: Bool = false,
            isPauseOrMapMenuOcr: Bool = false,
            lowerCenterVehFrac: Double = 0.0,
            nearestVehArea: Double = 0.0,
            waterFrac: Double = 0.0,
            skyFrac: Double = 0.0,
            depthClearanceCenter: Double = 0.85,
            corridorDepthCenter: Double = 0.85,
            rawCamPitchEstDeg: Double = 0.0,
            bevPitchDeg: Double = 0.0,
            bevVHorPx: Double = 58.0,
            bevEgoSpeedMps: Double = 0.0,
            bevEgoMaskActiveCells: Int = 0,
            bevL5ContactLocked: Bool = false,
            bevBestArcSteer: Double = 0.0,
            bevBestFwdClearM: Double = 7.5,
            bevBestRevDir: Int = 0,
            audioActive: Bool = false,
            audioEngineRpm: Double = 0.0,
            egoCarVisible: Bool = false,
            egoCarCoverage: Double = 0.0,
            minimapGeoWaterMax: Double = 0.0,
            minimapGeoRoadAhead: Double = 0.0,
            minimapGeoLandConf: Double = 0.0,
            bevWaterCells: Int = 0,
            minimapGeoWaterAhead: Double = 0.0,
            minimapGeoWaterLeft: Double = 0.0,
            minimapGeoWaterRight: Double = 0.0,
            isSeatedVehicleOcr: Bool = false,
            isDoorExteriorPrompt: Bool = false,
            isTrianglePressed: Bool = false,
            bevTopDownActive: Bool = false,
            vehFrac: Double = 0.0,
            sharpDepthV2Active: Bool = false,
            sharpDepthV2ValidRatio: Double = 1.0,
            gpsRouteActive: Bool = false
        ) {
            self.dtSec = dtSec
            self.s1State = s1State
            self.probsOnFoot = probsOnFoot
            self.minimapVisible = minimapVisible
            self.minimapDiff = minimapDiff
            self.motionEma = motionEma
            self.mlEgoSpeed = mlEgoSpeed
            self.flowMagMean = flowMagMean
            self.flowYawRate = flowYawRate
            self.flowDiv = flowDiv
            self.r2Norm = r2Norm
            self.l2Norm = l2Norm
            self.lxNorm = lxNorm
            self.lyNorm = lyNorm
            self.rxNorm = rxNorm
            self.r3Pressed = r3Pressed
            self.protagonistStandingVisible = protagonistStandingVisible
            self.isOnFootNpcPrompt = isOnFootNpcPrompt
            self.isWaterSwimOcr = isWaterSwimOcr
            self.isPauseOrMapMenuOcr = isPauseOrMapMenuOcr
            self.lowerCenterVehFrac = lowerCenterVehFrac
            self.nearestVehArea = nearestVehArea
            self.waterFrac = waterFrac
            self.skyFrac = skyFrac
            self.depthClearanceCenter = depthClearanceCenter
            self.corridorDepthCenter = corridorDepthCenter
            self.rawCamPitchEstDeg = rawCamPitchEstDeg
            self.bevPitchDeg = bevPitchDeg
            self.bevVHorPx = bevVHorPx
            self.bevEgoSpeedMps = bevEgoSpeedMps
            self.bevEgoMaskActiveCells = bevEgoMaskActiveCells
            self.bevL5ContactLocked = bevL5ContactLocked
            self.bevBestArcSteer = bevBestArcSteer
            self.bevBestFwdClearM = bevBestFwdClearM
            self.bevBestRevDir = bevBestRevDir
            self.audioActive = audioActive
            self.audioEngineRpm = audioEngineRpm
            self.egoCarVisible = egoCarVisible
            self.egoCarCoverage = egoCarCoverage
            self.minimapGeoWaterMax = minimapGeoWaterMax
            self.minimapGeoRoadAhead = minimapGeoRoadAhead
            self.minimapGeoLandConf = minimapGeoLandConf
            self.bevWaterCells = bevWaterCells
            self.minimapGeoWaterAhead = minimapGeoWaterAhead
            self.minimapGeoWaterLeft = minimapGeoWaterLeft
            self.minimapGeoWaterRight = minimapGeoWaterRight
            self.isSeatedVehicleOcr = isSeatedVehicleOcr
            self.isDoorExteriorPrompt = isDoorExteriorPrompt
            self.isTrianglePressed = isTrianglePressed
            self.bevTopDownActive = bevTopDownActive
            self.vehFrac = vehFrac
            self.sharpDepthV2Active = sharpDepthV2Active
            self.sharpDepthV2ValidRatio = sharpDepthV2ValidRatio
            self.gpsRouteActive = gpsRouteActive
        }
    }

    private let lock = NSLock()
    private var physEngineActive: Bool = false
    private var engineMoveStreakSec: Double = 0.0
    private var engineRpmStreakSec: Double = 0.0
    private var physDeadEngineSec: Double = 0.0
    private var physStuckSec: Double = 0.0
    private var wasSeatedInGameplay: Bool = false
    private var onFootFlickerSec: Double = 0.0
    private var standingVetoStreakSec: Double = 0.0
    private var r3RearPeekHoldSec: Double = 0.0
    private var menuExitGraceSec: Double = 0.0
    private var l2OnlyHoldSec: Double = 0.0
    private var prevSignedSpeedMps: Double = 0.0
    private var lastValidPitchDeg: Double = 0.0
    private var rawInVehicleStreakSec: Double = 0.0
    private var lastDryRoadAheadSec: Double = 999.0
    private var highEgoSeatedNoStandSec: Double = 0.0
    private var seatedOcrGraceSec: Double = 0.0
    private var recentTriangleExitSec: Double = 0.0
    private var walkingAwayOnFootSec: Double = 0.0
    private var canopyOcclusionHoldSec: Double = 0.0
    private var latest: V3DynamicTruth = .empty

    public init() {}

    public var currentTruth: V3DynamicTruth {
        lock.withLock { latest }
    }

    public func reset() {
        lock.withLock {
            physEngineActive = false
            engineMoveStreakSec = 0.0
            engineRpmStreakSec = 0.0
            physDeadEngineSec = 0.0
            physStuckSec = 0.0
            wasSeatedInGameplay = false
            onFootFlickerSec = 0.0
            standingVetoStreakSec = 0.0
            r3RearPeekHoldSec = 0.0
            menuExitGraceSec = 0.0
            l2OnlyHoldSec = 0.0
            prevSignedSpeedMps = 0.0
            lastValidPitchDeg = 0.0
            rawInVehicleStreakSec = 0.0
            lastDryRoadAheadSec = 999.0
            highEgoSeatedNoStandSec = 0.0
            seatedOcrGraceSec = 0.0
            recentTriangleExitSec = 0.0
            walkingAwayOnFootSec = 0.0
            canopyOcclusionHoldSec = 0.0
            latest = .empty
        }
    }

    @discardableResult
    public func update(_ inp: Input) -> V3DynamicTruth {
        lock.withLock {
            let dt = inp.dtSec.isFinite ? max(0.004, min(0.25, inp.dtSec)) : 0.033
            let mm = inp.minimapDiff.isFinite ? max(0.0, inp.minimapDiff) : 0.0
            let mot = inp.motionEma.isFinite ? max(0.0, inp.motionEma) : 0.0
            let mlSpd = inp.mlEgoSpeed.isFinite ? max(0.0, inp.mlEgoSpeed) : 0.0
            let flowMag = inp.flowMagMean.isFinite ? max(0.0, inp.flowMagMean) : 0.0
            let flowYaw = inp.flowYawRate.isFinite ? max(-1.0, min(1.0, inp.flowYawRate)) : 0.0
            let fDiv = inp.flowDiv.isFinite ? inp.flowDiv : 0.0
            let r2 = inp.r2Norm.isFinite ? max(0.0, min(1.0, inp.r2Norm)) : 0.0
            let l2 = inp.l2Norm.isFinite ? max(0.0, min(1.0, inp.l2Norm)) : 0.0
            let lx = inp.lxNorm.isFinite ? max(-1.0, min(1.0, inp.lxNorm)) : 0.0
            let ly = inp.lyNorm.isFinite ? max(-1.0, min(1.0, inp.lyNorm)) : 0.0
            let rx = inp.rxNorm.isFinite ? max(-1.0, min(1.0, inp.rxNorm)) : 0.0
            let waterF = inp.waterFrac.isFinite ? max(0.0, min(1.0, inp.waterFrac)) : 0.0
            let skyF = inp.skyFrac.isFinite ? max(0.0, min(1.0, inp.skyFrac)) : 0.0
            let clearC = inp.depthClearanceCenter.isFinite ? max(0.0, min(1.0, inp.depthClearanceCenter)) : 0.85
            let cd4 = inp.corridorDepthCenter.isFinite ? max(0.0, min(1.0, inp.corridorDepthCenter)) : 0.85
            let lcVeh = inp.lowerCenterVehFrac.isFinite ? max(0.0, min(1.0, inp.lowerCenterVehFrac)) : 0.0
            let vehF = inp.vehFrac.isFinite ? max(0.0, min(1.0, inp.vehFrac)) : 0.0
            let nearVehA = inp.nearestVehArea.isFinite ? max(0.0, min(1.0, inp.nearestVehArea)) : 0.0
            let pFoot = inp.probsOnFoot.isFinite ? max(0.0, min(1.0, inp.probsOnFoot)) : 0.0
            let bevPitch = inp.bevPitchDeg.isFinite ? max(-70.0, min(25.0, inp.bevPitchDeg)) : 0.0
            let rawPitch = inp.rawCamPitchEstDeg.isFinite ? max(-70.0, min(25.0, inp.rawCamPitchEstDeg)) : 0.0
            let bevVHor = inp.bevVHorPx.isFinite ? inp.bevVHorPx : 58.0
            let bevSpd = inp.bevEgoSpeedMps.isFinite ? max(0.0, min(32.0, inp.bevEgoSpeedMps)) : 0.0
            let bestSteer = inp.bevBestArcSteer.isFinite ? max(-1.0, min(1.0, inp.bevBestArcSteer)) : 0.0
            let bestClear = inp.bevBestFwdClearM.isFinite ? max(0.0, min(32.0, inp.bevBestFwdClearM)) : 7.5
            let bestRevDir = max(-1, min(1, inp.bevBestRevDir))
            let rpm = inp.audioEngineRpm.isFinite ? max(0.0, inp.audioEngineRpm) : 0.0
            let egoCov = inp.egoCarCoverage.isFinite ? max(0.0, min(1.0, inp.egoCarCoverage)) : 0.0
            let mgWatMax = inp.minimapGeoWaterMax.isFinite ? max(0.0, min(1.0, inp.minimapGeoWaterMax)) : 0.0
            let mgRdAhead = inp.minimapGeoRoadAhead.isFinite ? max(0.0, min(1.0, inp.minimapGeoRoadAhead)) : 0.0
            let mgLConf = inp.minimapGeoLandConf.isFinite ? max(0.0, min(1.0, inp.minimapGeoLandConf)) : 0.0
            let mgWatA = inp.minimapGeoWaterAhead.isFinite ? max(0.0, min(1.0, inp.minimapGeoWaterAhead)) : 0.0
            let mgWatL = inp.minimapGeoWaterLeft.isFinite ? max(0.0, min(1.0, inp.minimapGeoWaterLeft)) : 0.0
            let mgWatR = inp.minimapGeoWaterRight.isFinite ? max(0.0, min(1.0, inp.minimapGeoWaterRight)) : 0.0
            let bevWatCells = max(0, inp.bevWaterCells)

            // 1. Track R3 rear-peek & Map/Menu fade grace windows so transient screen fades NEVER latch movement or engine!
            if inp.r3Pressed {
                r3RearPeekHoldSec = 0.65
            } else {
                r3RearPeekHoldSec = max(0.0, r3RearPeekHoldSec - dt)
            }
            let r3RearPeekActive = (r3RearPeekHoldSec > 0.0)

            let isMenuOrMap = (inp.s1State == .menu || inp.s1State == .map || inp.isPauseOrMapMenuOcr)
            let isNonGameplay = isMenuOrMap || inp.s1State == .loading || inp.s1State == .cutscene || inp.s1State == .busted
            if isMenuOrMap {
                menuExitGraceSec = 0.45
            } else {
                menuExitGraceSec = max(0.0, menuExitGraceSec - dt)
            }
            let inMenuFadeGrace = (menuExitGraceSec > 0.0)

            // BEV V3.8t (#2950 P0 #1): Track explicit `triangle` bailout press while seated so `5d` bailout cleanly
            // overrides wall-pin / top-down / tree-canopy seat holds without ever letting foliage occlusion unseat a running car!
            if inp.s1State == .loading || inp.s1State == .cutscene || inp.s1State == .busted || !wasSeatedInGameplay {
                recentTriangleExitSec = 0.0
            } else if !isNonGameplay && inp.isTrianglePressed && wasSeatedInGameplay {
                recentTriangleExitSec = 3.0
            } else if !isNonGameplay && r2 >= 0.25 && !inp.isTrianglePressed {
                recentTriangleExitSec = 0.0
            } else if !isMenuOrMap {
                recentTriangleExitSec = max(0.0, recentTriangleExitSec - dt)
            }

            // 2. GPU-Refined Camera Pitch & Horizon Health (BEV V3.8k overpass + BEV V3.8q #2893 P0 #1 close-wall fake `-59°` nadir veto!):
            // Facing a close concrete wall/pillar at eye level (`cd4 < 0.35 || clearC < 0.35 || bestClear < 2.2`) can collapse
            // `bevVHor < -50` / `bevPitch < -25°` into a fake `-55°..-65°` nadir (`E334 c02 / d7b`). Hold & smoothly decay
            // `lastValidPitchDeg` toward `0°` (clamped `[-12°, +8°]`) while preserving genuine open-floor top-down views!
            let validMetalHorizon = (bevVHor >= 18.0 && bevVHor <= 108.0)
            let overpassOrWallOccluded = (cd4 < 0.15) || (clearC < 0.15)
            let closeWallFakeNadir = ((cd4 < 0.35) || (clearC < 0.35) || (bestClear < 2.2))
                && (bevVHor < -50.0 || bevPitch < -25.0)
            let physPitchDeg: Double
            if closeWallFakeNadir {
                lastValidPitchDeg = max(-12.0, min(8.0, lastValidPitchDeg * max(0.0, 1.0 - min(1.0, dt * 1.5))))
                physPitchDeg = lastValidPitchDeg
            } else {
                if overpassOrWallOccluded || validMetalHorizon {
                    physPitchDeg = bevPitch
                } else if cd4 >= 0.25 && rawPitch < -18.0 && bevPitch < -8.0 {
                    physPitchDeg = 0.65 * bevPitch + 0.35 * rawPitch
                } else {
                    physPitchDeg = bevPitch
                }
                if validMetalHorizon && physPitchDeg >= -20.0 && physPitchDeg <= 15.0 {
                    lastValidPitchDeg = 0.80 * lastValidPitchDeg + 0.20 * physPitchDeg
                }
            }
            let physCameraHorizonOk = (physPitchDeg > -14.0 && physPitchDeg < 9.0 && skyF < 0.55)

            // 3. Raw GPU Optical-Flow + Minimap Corroborated Motion Gate (computed before seated flicker & engine checks!)
            // BEV V3.8k (#2776 P1 #1): Require genuine `flowMag >= 0.0072` (strictly above E324 tree shimmer 0.0059;
            // NEVER let noisy `abs(fDiv)` alone bypass `flowMag < 0.0072`!).
            let pureCamPan = (abs(rx) >= 0.25 && abs(fDiv) < 0.008 && (!inp.minimapVisible || mm < 0.45))
            // BEV V3.8k (#2781 P1 #4) + BEV V3.8n (#2843/#2845 P0 #2):
            // Dual-modality minimap+motion corroboration for uniform-asphalt freeways & dark night roads,
            // EXCEPT when L5 bumper contact is locked while pushing R2 with low optical flow (tire smoke +
            // flashing 1-star wanted minimap border, `flw < 0.015 && mm < 14.0`): NEVER let tire smoke / wanted
            // border fake `physMoving=true`, inflate `physSpeedMps`, or reset `physStuckSec=0`!
            let l5WallPinSmokeMask = inp.bevL5ContactLocked && r2 >= 0.20 && flowMag < 0.015 && mm < 14.0
            let minimapRoadScroll = !l5WallPinSmokeMask && inp.minimapVisible && mm >= 2.5 && mot >= 2.2 && flowMag >= 0.0022 && abs(rx) < 0.25
            let hasFlow = (flowMag >= 0.0072 && !l5WallPinSmokeMask) || minimapRoadScroll
            let mmOrStrongFlow: Bool = inp.minimapVisible
                ? (mm >= 0.45 || (flowMag >= 0.022 && abs(flowYaw) < 0.35))
                : (flowMag >= 0.0085)
            let flowCorrob = !isNonGameplay && !r3RearPeekActive && !inMenuFadeGrace && hasFlow && mmOrStrongFlow && !pureCamPan

            // 4. Sky-Zenith, Dry-Concrete & 2-Star Flashing Blue Wanted-Minimap Water Veto (`#2776`, `#2810`, `#2827`, `#2877`, BEV V3.8r `#2916 P1 #2`):
            //   - NEVER veto real ocean swimming via `protagonistStandingVisible`!
            //   - NEVER let `skyZenithNotWater` (`physPitchDeg >= 10.0`) veto real underwater swimming looking up toward the surface
            //     when swim OCR (`潛水`/`浮上水面`) is visible OR corroborated non-flashing `minimapGeoWaterMax >= 0.40`!
            //   - HARD VETO dry city pavement/retaining wall/blue garage shutter (`waterFrac < 0.03 && mgWatMax <= 0.01 && (mgRdAhead >= 0.15 || mgLConf >= 0.40)`) without swim OCR!
            //   - BEV V3.8r (#2916 P1 #2): HARD VETO 2-star flashing blue wanted-minimap artifacts (`wA>=0.98 && wL>=0.98 && wR>=0.98`
            //     OR `lastDryRoadAheadSec <= 1.5s` right after dry tarmac `mgRdAhead >= 0.50`) when `waterFrac < 0.05 && bevWaterCells == 0 && !isWaterSwimOcr`!
            if waterF >= 0.15 || bevWatCells > 0 || inp.isWaterSwimOcr {
                lastDryRoadAheadSec = 999.0
            } else if mgRdAhead >= 0.50 && mgWatMax <= 0.05 && waterF < 0.05 && bevWatCells == 0 {
                lastDryRoadAheadSec = 0.0
            } else {
                lastDryRoadAheadSec = min(999.0, lastDryRoadAheadSec + dt)
            }
            let allMinimapWaterFlash = (mgWatA >= 0.98 && mgWatL >= 0.98 && mgWatR >= 0.98)
            // BEV V3.8s (#2932 P2 #2): Match L431 `mgWatMax <= 0.05` so 6-frame dry-road `waterLeft=0.036` micro-glitch never leaks `physInWater`!
            let recentDryRoadFlash = (lastDryRoadAheadSec <= 1.5) && (mgWatMax <= 0.05 || mgRdAhead < 0.15 || allMinimapWaterFlash)
            let wantedBlueFlashNotWater = !inp.isWaterSwimOcr
                && (waterF < 0.05)
                && (bevWatCells == 0)
                && (allMinimapWaterFlash || recentDryRoadFlash)
            let corroboratedWaterEvidence = inp.isWaterSwimOcr || (!wantedBlueFlashNotWater && mgWatMax >= 0.40)
            let skyZenithNotWater = !corroboratedWaterEvidence
                && ((physPitchDeg >= 10.0) || (clearC <= 0.15) || (skyF >= 0.55 && waterF < 0.05))
            let dryLandNotWater = !inp.isWaterSwimOcr
                && (waterF < 0.03)
                && (mgWatMax <= 0.01)
                && ((mgRdAhead >= 0.15) || (mgLConf >= 0.40))
            let strongWaterEntry = !isNonGameplay && !inp.isOnFootNpcPrompt && !skyZenithNotWater && !dryLandNotWater && !wantedBlueFlashNotWater
                && (inp.s1State == .inWater || inp.isWaterSwimOcr || waterF >= 0.65)

            // 5. GPU-Refined Seated-in-Car Truth (`GPU > ML`, BEV V3.8k `#2776 P1 #3` + BEV V3.8l `#2810 P0 #1`):
            //   - (1a) `verifiedHighSpeedDriving` accepts `minimapRoadScroll` OR `prevSpeedAbs >= 8.0` (NEVER requires `flowMag >= 0.035` on uniform concrete!).
            //   - (1b) When already seated in a running car (`wasSeatedInGameplay && physEngineActive`), debounce `protagonistStandingVisible`
            //          by `>= 0.25s` sustained AND require stationary (`!curMovingNow && prevSpeedAbs < 1.5`) so a 1-frame ML person-box glitch at 23.7 m/s NEVER unseats!
            //   - (1c) When stationary pinned against a wall (`egoCarVisible && egoCov >= 0.50` & `!protagonistStandingVisible` sustained),
            //          NEVER drop `physSeatedInCar` after 0.45s so `physStuckPushing` triggers crisp reverse instead of self-ejecting!
            let prevSpeedAbs = abs(prevSignedSpeedMps)
            let highSpeedByFlowOrScroll = (r2 >= 0.25 && l2 < 0.10 && mm >= 3.2 && mot >= 5.5 && (flowMag >= 0.035 || minimapRoadScroll))
            let verifiedHighSpeedDriving = !r3RearPeekActive && !inMenuFadeGrace && (
                highSpeedByFlowOrScroll || (wasSeatedInGameplay && prevSpeedAbs >= 8.0 && l2 < 0.10)
            )
            let alreadySeatedRunning = wasSeatedInGameplay && physEngineActive
            let curMovingNow = flowCorrob && (minimapRoadScroll || flowMag >= 0.012 || prevSpeedAbs >= 1.5)
            // BEV V3.8u (#2964 P0 #2): Never pre-charge `standingVetoStreakSec` while a running car is still moving
            // (`E339 c08 i=3190..3211`: 45°-tilted sedan at 2.5..4.1 m/s pre-charged streak and unseated on a 1-tick
            // `mm=0.448` dip!), and never let noisy 45°-tilt `protagonistStandingVisible` unseat while actively driving/
            // rocking (`r2 >= 0.15 || l2 >= 0.15`) with the ego car still present/pinned/tilted & no `triangle` press!
            let runningCarStationary = !curMovingNow && prevSpeedAbs < 1.5
            let runningCarActivePedalWithCar = alreadySeatedRunning
                && (recentTriangleExitSec <= 0.0)
                && (r2 >= 0.15 || l2 >= 0.15)
                && (inp.egoCarVisible || egoCov >= 0.25 || inp.bevL5ContactLocked || abs(bevPitch) >= 18.0)
            if inp.protagonistStandingVisible
                && !verifiedHighSpeedDriving
                && (!alreadySeatedRunning || (runningCarStationary && !runningCarActivePedalWithCar)) {
                standingVetoStreakSec += dt
            } else {
                standingVetoStreakSec = 0.0
            }
            let standingUnseatAllowed: Bool = alreadySeatedRunning
                ? (standingVetoStreakSec >= 0.35 && runningCarStationary && !runningCarActivePedalWithCar)
                : inp.protagonistStandingVisible
            let npcPromptUnseatAllowed: Bool = alreadySeatedRunning
                ? (inp.isOnFootNpcPrompt && !curMovingNow && prevSpeedAbs < 1.5)
                : inp.isOnFootNpcPrompt
            let hardOnFootVeto = (standingUnseatAllowed || npcPromptUnseatAllowed) && !verifiedHighSpeedDriving
            // BEV V3.8q (#2893 P1 #4): Guard fresh `!wasSeatedInGameplay` on-foot -> in-vehicle entry so a tiny alcove
            // strip (`nearVehA >= 0.04` / `lcVeh >= 0.08`) with `egoMask == 0 && !egoCarVisible && egoCarCoverage < 0.25`
            // (`E334 c03`: `egoCov=0.042..0.239`) NEVER latches `physSeatedInCar = true`!
            if !isNonGameplay && !hardOnFootVeto && !strongWaterEntry && inp.s1State == .inVehicle {
                rawInVehicleStreakSec += dt
            } else {
                rawInVehicleStreakSec = 0.0
            }
            // BEV V3.8x (`#3051` Fix #2 / `E347 c09/c10`): Severe `<1m` tree-canopy camera occlusion detector!
            // When 3rd-person camera orbits inside dense leaves, `SharpDepthM4_V2` `validRatio` collapses `< 0.25`
            // (0.009..0.14 in E347 c09/c10) and `vehFrac` collapses `0.007..0.10`. Hold confirmed seated `in_vehicle`
            // with a strict bounded ceiling (`15.0s` w/ GPS route or engine, `6.0s` otherwise), while resetting
            // immediately on explicit `triangle` bailout, clear unobstructed view (`validRatio >= 0.45`), or standing exit!
            let sharpVR = inp.sharpDepthV2ValidRatio.isFinite ? max(0.0, min(1.0, inp.sharpDepthV2ValidRatio)) : 1.0
            let severeCloseCanopyOccluded = inp.sharpDepthV2Active && (sharpVR < 0.25)
            let clearUnobstructedView = inp.sharpDepthV2Active && (sharpVR >= 0.45)
            if isNonGameplay || !wasSeatedInGameplay || hardOnFootVeto || strongWaterEntry
                || inp.isDoorExteriorPrompt || inp.isOnFootNpcPrompt || recentTriangleExitSec > 0.0
                || clearUnobstructedView {
                canopyOcclusionHoldSec = 0.0
            }
            let canopyHoldLimitSec: Double = (alreadySeatedRunning || inp.gpsRouteActive || rpm >= 0.20) ? 15.0 : 6.0
            let canopyOccludedSeatHold = wasSeatedInGameplay
                && !isNonGameplay
                && severeCloseCanopyOccluded
                && !hardOnFootVeto
                && !strongWaterEntry
                && !inp.protagonistStandingVisible
                && !inp.isDoorExteriorPrompt
                && !inp.isOnFootNpcPrompt
                && (recentTriangleExitSec <= 0.0)
                && (canopyOcclusionHoldSec < canopyHoldLimitSec)

            let freshSeatedEvidence = (inp.bevEgoMaskActiveCells >= 60)
                || inp.egoCarVisible
                || (egoCov >= 0.25)
                || physEngineActive
                || (rawInVehicleStreakSec >= 0.35 && nearVehA >= 0.12)
            let seatedEvidence = wasSeatedInGameplay
                ? ((inp.bevEgoMaskActiveCells >= 60)
                    || (lcVeh >= 0.08)
                    || (nearVehA >= 0.04)
                    || (inp.egoCarVisible && egoCov >= 0.35)
                    || physEngineActive
                    || canopyOccludedSeatHold
                    || (pFoot < 0.65))
                : freshSeatedEvidence
            // BEV V3.8n (#2843/#2845 P0 #3) + BEV V3.8o (#2861/#2863 P0 #1) + BEV V3.8t (#2950 P0 #1):
            // Shaded dead-end alleys / dark vehicles drop SemSeg `egoCarCoverage` to 0.217..0.251 while protagonist
            // remains seated in a running car (`!protagonistStandingVisible`). Retain `physSeatedInCar = true` whenever
            // `egoCarVisible || egoCov >= 0.15 || bevL5ContactLocked` (still yielding cleanly to stationary
            // `protagonistStandingVisible >= 0.35s` / `hardOnFootVeto` OR explicit `triangle` bailout `recentTriangleExitSec > 0`!).
            let wallPinnedCarStillVisible = alreadySeatedRunning
                && (recentTriangleExitSec <= 0.0)
                && (inp.egoCarVisible || egoCov >= 0.15 || inp.bevL5ContactLocked)
                && (standingVetoStreakSec < 0.35)

            // BEV V3.8s (#2932 P0 #1 + R2 #2937): Seated engine-off car recognition & post-promotion hold!
            //   - Condition A: Stationary high-coverage chase-cam ego car (`egoCarVisible && egoCov >= 0.55 &&
            //     (bevEgoMaskActiveCells >= 40 || egoCov >= 0.62)`) with `!protagonistStandingVisible && !isDoorExteriorPrompt`
            //     sustained `>= 0.80s` (`E337 c05/c06` engine-off pickup `egoCov=0.74`) promotes `physSeatedInCar = true`!
            //   - Condition B: Live seated-only vehicle OCR (`換座位`/`切换座位`, `isSeatedVehicleOcr`) promotes immediately
            //     and arms `seatedOcrGraceSec = 5.0s` so post-`dpad_left` seat-switch under `topDownActive` (`egoCov=0`)
            //     holds `physSeatedInCar = true` through the full slide + `>= 2.2s` `(R)` ignition window!
            //   - Strictly blocked whenever walking (`flowCorrob || mot >= 2.0 || mm >= 1.0 || flowMag >= 0.008`),
            //     standing protagonist visible, explicit `triangle` bailout active, or exterior door/hood/trunk prompt visible!
            if inp.s1State == .loading || inp.s1State == .cutscene || inp.s1State == .busted
                || hardOnFootVeto || strongWaterEntry || inp.isDoorExteriorPrompt || recentTriangleExitSec > 0.0 {
                seatedOcrGraceSec = 0.0
            } else if !isNonGameplay && inp.isSeatedVehicleOcr {
                seatedOcrGraceSec = 5.0
            } else if !isMenuOrMap {
                seatedOcrGraceSec = max(0.0, seatedOcrGraceSec - dt)
            }
            let stationaryForSeatedPromo = !flowCorrob && mot < 2.0 && mm < 1.0 && flowMag < 0.008
            // BEV V3.8u (#2964 P1 #4): Standing outside / on the roof of a pinned car (`E339 c05`: `egoCov=0.66..0.72,
            // egoMask=0, vehFrac=0.082..0.115`) MUST NOT promote `physSeatedInCar` (which falsely opened Atlas Map on foot!).
            // Require genuine chase-cam interior mass (`bevEgoMaskActiveCells >= 40` OR `egoCov >= 0.62 && vehFrac >= 0.14`,
            // preserving `E337 c06` seated white pickup `vf=0.152..0.188` & `E337 c07/c08` `換座位` OCR!).
            let highEgoSeatedCandidate = !isNonGameplay
                && !hardOnFootVeto
                && !strongWaterEntry
                && !inp.protagonistStandingVisible
                && !inp.isDoorExteriorPrompt
                && (recentTriangleExitSec <= 0.0)
                && stationaryForSeatedPromo
                && inp.egoCarVisible
                && (egoCov >= 0.55)
                && (inp.bevEgoMaskActiveCells >= 40 || (egoCov >= 0.62 && vehF >= 0.14))
            if highEgoSeatedCandidate {
                highEgoSeatedNoStandSec += dt
            } else {
                highEgoSeatedNoStandSec = 0.0
            }
            let seatedByHighEgoOrOcr = !isNonGameplay
                && !hardOnFootVeto
                && !strongWaterEntry
                && !inp.isDoorExteriorPrompt
                && (recentTriangleExitSec <= 0.0)
                && (inp.isSeatedVehicleOcr || (highEgoSeatedNoStandSec >= 0.80))
            // Require genuine optical flow (`flowMag >= 0.0085`, strictly above `E338 c07` swaying tree-leaf shimmer
            // `0.0017..0.0067`) AND unobstructed view (`!(wasSeatedInGameplay && severeCloseCanopyOccluded && recentTriangleExitSec <= 0.0)`)
            // so `<1m` leaves brushing the camera lens in `E347 c09` NEVER falsely flag on-foot walking!
            let leafLensFlowSuppress = wasSeatedInGameplay && severeCloseCanopyOccluded && (recentTriangleExitSec <= 0.0)
            let walkingAwayOnFoot = !leafLensFlowSuppress && flowCorrob && (flowMag >= 0.0085) && (abs(ly) >= 0.25 || abs(lx) >= 0.25) && r2 < 0.05 && l2 < 0.05
            // BEV V3.8u (#2964 P1 #4): Never allow `topDownActive` alone with `egoMask == 0 && vehFrac < 0.14` (and no
            // live `換座位` OCR grace) to hold an unconfirmed engine-off `s1=.onFoot` vehicle seated!
            let topDownOnFootThinCarVeto = inp.bevTopDownActive
                && (inp.bevEgoMaskActiveCells == 0)
                && (vehF < 0.14)
                && (seatedOcrGraceSec <= 0.0)
            let engineOffCarStillVisible = !inp.isDoorExteriorPrompt
                && (recentTriangleExitSec <= 0.0)
                && !walkingAwayOnFoot
                && !topDownOnFootThinCarVeto
                && ((inp.egoCarVisible && egoCov >= 0.35) || (seatedOcrGraceSec > 0.0))
            // BEV V3.8t (#2950 P0 #1): Strict on-foot walk-away detector for running cars requires forward/back walk
            // stick (`abs(ly) >= 0.25`, never `lx` car coast-steering!), genuine optical flow (`>= 0.0085`),
            // `!bevTopDownActive`, zero pedals, and car absent (`!egoCarVisible && egoCov < 0.15`) or `triangle` bailout!
            let walkingAwayFromRunningCar = alreadySeatedRunning
                && !isNonGameplay
                && !leafLensFlowSuppress
                && inp.s1State == .onFoot
                && !inp.bevTopDownActive
                && flowCorrob
                && (flowMag >= 0.0085)
                && (abs(ly) >= 0.25)
                && r2 < 0.05 && l2 < 0.05
                && ((!inp.egoCarVisible && egoCov < 0.15) || recentTriangleExitSec > 0.0)
            if walkingAwayFromRunningCar {
                walkingAwayOnFootSec += dt
            } else {
                walkingAwayOnFootSec = 0.0
            }

            let physSeatedInCar: Bool
            if isNonGameplay {
                physSeatedInCar = false
                onFootFlickerSec = 0.0
                if inp.s1State == .loading || inp.s1State == .cutscene || inp.s1State == .busted {
                    wasSeatedInGameplay = false
                }
            } else if hardOnFootVeto || strongWaterEntry {
                physSeatedInCar = false
                onFootFlickerSec = 0.0
                wasSeatedInGameplay = false
            } else if seatedByHighEgoOrOcr {
                onFootFlickerSec = 0.0
                physSeatedInCar = true
                wasSeatedInGameplay = true
            } else if inp.s1State == .inVehicle {
                onFootFlickerSec = 0.0
                if !severeCloseCanopyOccluded {
                    canopyOcclusionHoldSec = max(0.0, canopyOcclusionHoldSec - 2.0 * dt)
                }
                physSeatedInCar = seatedEvidence
                wasSeatedInGameplay = physSeatedInCar
            } else if wasSeatedInGameplay && inp.s1State == .onFoot {
                let movingStillInCar = flowCorrob
                    && (recentTriangleExitSec <= 0.0)
                    && !walkingAwayOnFoot
                    && (r2 >= 0.20 || inp.bevEgoMaskActiveCells >= 100 || lcVeh >= 0.12 || egoCov >= 0.15)
                    && pFoot < 0.85
                if canopyOccludedSeatHold {
                    canopyOcclusionHoldSec += dt
                    onFootFlickerSec = 0.0
                    physSeatedInCar = true
                } else if alreadySeatedRunning {
                    // BEV V3.8t (#2950 P0 #1) + BEV V3.8u (#2964 P0 #2): Tree-canopy occlusion (`E338 c07`) AND
                    // high-centered/tilted Jersey-barrier beaching (`E339 c08`: `abs(bevPitch) >= 18°` or active pedal/L5 pin)
                    // MUST NEVER unseat a confirmed running car without sustained standing protagonist (`hardOnFootVeto`),
                    // explicit `triangle` bailout (`recentTriangleExitSec > 0`), or genuine walk-away!
                    let highTiltBeachedHold = (abs(bevPitch) >= 18.0) && !walkingAwayFromRunningCar
                    let activeDrivingOrOccluded = (standingVetoStreakSec < 0.35)
                        && (recentTriangleExitSec <= 0.0)
                        && (r2 >= 0.15 || l2 >= 0.15 || inp.bevTopDownActive || highTiltBeachedHold)
                    if activeDrivingOrOccluded || movingStillInCar || wallPinnedCarStillVisible {
                        onFootFlickerSec = max(0.0, onFootFlickerSec - dt)
                        physSeatedInCar = true
                    } else if walkingAwayOnFootSec >= 0.80 {
                        onFootFlickerSec = 0.0
                        walkingAwayOnFootSec = 0.0
                        physSeatedInCar = false
                        wasSeatedInGameplay = false
                    } else if recentTriangleExitSec > 0.0 && !inp.egoCarVisible && egoCov < 0.15 {
                        onFootFlickerSec += dt
                        if onFootFlickerSec < 0.45 {
                            physSeatedInCar = true
                        } else {
                            physSeatedInCar = false
                            wasSeatedInGameplay = false
                        }
                    } else if !inp.egoCarVisible && egoCov < 0.08 && !inp.bevTopDownActive && r2 < 0.05 && l2 < 0.05 {
                        onFootFlickerSec += dt
                        if onFootFlickerSec < 2.50 {
                            physSeatedInCar = true
                        } else {
                            physSeatedInCar = false
                            wasSeatedInGameplay = false
                        }
                    } else {
                        onFootFlickerSec = max(0.0, onFootFlickerSec - 0.5 * dt)
                        physSeatedInCar = true
                    }
                } else if movingStillInCar || engineOffCarStillVisible {
                    onFootFlickerSec = max(0.0, onFootFlickerSec - dt)
                    physSeatedInCar = true
                } else {
                    onFootFlickerSec += dt
                    if onFootFlickerSec < 0.45 {
                        physSeatedInCar = true
                    } else {
                        physSeatedInCar = false
                        wasSeatedInGameplay = false
                    }
                }
            } else {
                onFootFlickerSec = 0.0
                physSeatedInCar = false
                wasSeatedInGameplay = false
            }

            // 6. GPU-Refined In-Water Truth (`#2776 P1 #2`, `#2810 P0 #2`, BEV V3.8r `#2916 P1 #2`: dry street & blue wanted flash vetoed; swimming preserved!)
            let rawWaterSignal = (inp.s1State == .inWater)
                || (!physSeatedInCar && waterF >= 0.35)
                || (waterF >= 0.65)
                || (!physSeatedInCar && inp.isWaterSwimOcr)
            let physInWater = !isNonGameplay && !inp.isOnFootNpcPrompt && rawWaterSignal && !skyZenithNotWater && !dryLandNotWater && !wantedBlueFlashNotWater

            // 7. GPU-Refined Physical Motion & Velocity (HARD overrides phantom ML `s0.egoSpeed`!)
            let l2Only = (l2 >= 0.15 && r2 < 0.05)
            if l2Only && physSeatedInCar {
                l2OnlyHoldSec += dt
            } else {
                l2OnlyHoldSec = 0.0
            }

            let physMoving: Bool
            let physSpeedMps: Double
            let physSignedSpeedMps: Double
            if !flowCorrob {
                physMoving = false
                physSpeedMps = 0.0
                physSignedSpeedMps = 0.0
            } else if !physSeatedInCar {
                let stickActive = (abs(ly) >= 0.14 || abs(lx) >= 0.14)
                if stickActive || (inp.minimapVisible && mm >= 0.60 && flowMag >= 0.010) {
                    let estFoot = bevSpd > 0.05 ? min(4.5, bevSpd) : min(2.65, hypot(ly * 2.45, lx * 1.45))
                    let spd = max(0.35, estFoot)
                    physMoving = true
                    physSpeedMps = spd
                    physSignedSpeedMps = (ly > 0.14) ? -spd : spd
                } else {
                    physMoving = false
                    physSpeedMps = 0.0
                    physSignedSpeedMps = 0.0
                }
            } else {
                let flowMps = min(32.0, flowMag * 180.0)
                let mmMps = minimapRoadScroll ? min(32.0, mm * 1.15) : 0.0
                let mlMps = min(32.0, mlSpd * 48.0)
                let blended = 0.65 * max(flowMps, mmMps) + 0.35 * mlMps
                let rawMag = (flowMag < 0.015 && !minimapRoadScroll) ? min(3.5, blended) : blended
                let speedMag = max(0.5, min(32.0, rawMag))
                let isReversing = l2Only && (fDiv < -0.008 || prevSignedSpeedMps < -0.2 || (flowMag < 0.04 && l2OnlyHoldSec >= 0.35))
                physMoving = true
                physSpeedMps = isReversing ? min(14.0, speedMag * 0.55) : speedMag
                physSignedSpeedMps = isReversing ? -physSpeedMps : physSpeedMps
            }
            prevSignedSpeedMps = physSignedSpeedMps

            // 8. GPU-Refined Engine Active & Dead-Engine Truth (`#2776 P1 #1`):
            //   - NEVER latched by Map fade, R3 rear-peek, tree-shimmer `fDiv` (`flowMag < 0.012`), ambient street traffic RPM (`bestClear >= 2.5m`), or raw ML `egoSpeed`/`motionEma`!
            //   - Freezes `physEngineActive` AND `physDeadEngineSec` across intentional `.menu`/`.map` visits (cures E324 Map-reset loop!).
            if isMenuOrMap {
                engineMoveStreakSec = 0.0
                engineRpmStreakSec = 0.0
            } else if !physSeatedInCar {
                physEngineActive = false
                engineMoveStreakSec = 0.0
                engineRpmStreakSec = 0.0
                physDeadEngineSec = 0.0
            } else if !inMenuFadeGrace && !r3RearPeekActive {
                let strongMoveEvidence = (flowMag >= 0.012 && !l5WallPinSmokeMask && (!inp.minimapVisible || mm >= 1.2))
                    || (!l5WallPinSmokeMask && inp.minimapVisible && mm >= 2.8 && mot >= 2.2 && flowMag >= 0.0022 && abs(rx) < 0.25)
                if physMoving && strongMoveEvidence && physSpeedMps >= 1.5 && r2 >= 0.15 && l2 < 0.10 {
                    engineMoveStreakSec += dt
                } else {
                    engineMoveStreakSec = max(0.0, engineMoveStreakSec - 2.0 * dt)
                }
                // Gate RPM-only engine latch strictly to close-obstacle revving (`bestClear < 2.5m` & `rpm >= 0.30` x 0.45s)
                // so ambient passing traffic on open parked dead-engine lots (`bestClear >= 2.5m`) NEVER latches `physEngineActive`!
                if inp.audioActive && rpm >= 0.30 && r2 >= 0.20 && bestClear < 2.5 {
                    engineRpmStreakSec += dt
                } else {
                    engineRpmStreakSec = max(0.0, engineRpmStreakSec - 2.0 * dt)
                }
                if engineMoveStreakSec >= 0.35 || engineRpmStreakSec >= 0.45 {
                    physEngineActive = true
                }
                // Accumulate `physDeadEngineSec` even when phantom `l5ContactLocked=true` on open lot (`bestClear >= 2.5m`)!
                if !physEngineActive && r2 >= 0.20 && l2 < 0.10 && !physMoving && (bestClear >= 2.5 || !inp.bevL5ContactLocked) {
                    physDeadEngineSec += dt
                } else if physEngineActive || (physMoving && strongMoveEvidence) {
                    physDeadEngineSec = 0.0
                } else {
                    physDeadEngineSec = max(0.0, physDeadEngineSec - 0.5 * dt)
                }
            }

            // 7. GPU-Refined Stuck-Pushing Detector (Vic's 「可以擦撞，碰撞沒問題，但是不要卡住」!)
            // Scrapes & glancing bumps keep `physMoving == true` -> `physStuckSec = 0.0` (ZERO timid freeze!).
            // True physical pin (pushing forward yet zero displacement) sets `physStuckPushing = true` at 1.10s (or 0.55s w/ L5 contact)!
            let pushingFwdCar = physSeatedInCar && physEngineActive && (r2 >= 0.20 && l2 < 0.10) && !inMenuFadeGrace && !r3RearPeekActive
            let pushingFwdFoot = !physSeatedInCar && !isNonGameplay && !physInWater && (ly <= -0.45 && r2 < 0.15 && l2 < 0.15)
            let pushingFwd = pushingFwdCar || pushingFwdFoot
            if pushingFwd && !physMoving {
                physStuckSec += dt
            } else if physMoving {
                physStuckSec = 0.0
            } else {
                physStuckSec = max(0.0, physStuckSec - 2.0 * dt)
            }
            let physStuckPushing = (physStuckSec >= 1.10)
                || (physSeatedInCar && inp.bevL5ContactLocked && !physMoving && physStuckSec >= 0.55)

            // 8. Soft Steering Preference & Forward-Crawl Permission (`GPU > ML`, advisory steering NEVER kills throttle!)
            let physForwardCrawlOk = !isNonGameplay && !physStuckPushing && !physInWater && (bestClear >= 1.25 || !inp.bevL5ContactLocked)
            let refinedS1: String
            if isNonGameplay || inp.s1State == .inCombat || inp.s1State == .indoors || inp.s1State == .unknown {
                refinedS1 = (inp.isPauseOrMapMenuOcr && inp.s1State != .menu && inp.s1State != .map)
                    ? V3S1State.menu.rawValue
                    : inp.s1State.rawValue
            } else if physInWater {
                refinedS1 = V3S1State.inWater.rawValue
            } else if physSeatedInCar {
                refinedS1 = V3S1State.inVehicle.rawValue
            } else {
                refinedS1 = V3S1State.onFoot.rawValue
            }

            let out = V3DynamicTruth(
                physMoving: physMoving,
                physSpeedMps: physSpeedMps,
                physSignedSpeedMps: physSignedSpeedMps,
                physStuckPushing: physStuckPushing,
                physStuckSec: physStuckSec,
                physEngineActive: physEngineActive,
                physDeadEngineSec: physDeadEngineSec,
                physSeatedInCar: physSeatedInCar,
                physInWater: physInWater,
                physCameraHorizonOk: physCameraHorizonOk,
                physPitchDeg: physPitchDeg,
                physBestOpenSteer: bestSteer,
                physBestClearM: bestClear,
                physBestRevDir: bestRevDir,
                physForwardCrawlOk: physForwardCrawlOk,
                refinedS1: refinedS1
            )
            latest = out
            return out
        }
    }
}
