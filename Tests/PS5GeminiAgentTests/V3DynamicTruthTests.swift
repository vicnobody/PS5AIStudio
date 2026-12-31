#if canImport(XCTest)
import XCTest
#endif
import Foundation
import CoreML
import CoreVideo
@testable import PS5GeminiAgent

/// BEV V3.8k (`ML → 提供狀態 → GPU 修飾 → CPU 決定`, `CPU > GPU > ML`):
/// Comprehensive unit tests verifying ALL 5 accuracy guarantees of Tier-2 GPU `V3DynamicTruth`
/// plus exact 14-key camelCase bridge parity into `V3MinimalFSMHost` (`obs.dynamicTruth`)
/// and `V3MetalBEVOccupancySensor` `onFootHoldSec` L2-aim immunity!
final class V3DynamicTruthTests: XCTestCase {

    /// Guarantee #1: Dead-engine Map-fade / `R3` rear-peek / phantom ML `egoSpeed` immunity!
    ///   - `motionEma=45, mlEgoSpeed=0.42, flowMagMean=0.002, r2=0.35` -> MUST yield
    ///     `physMoving == false`, `physSpeedMps == 0.0`, `physEngineActive == false`, `physStuckPushing == false`, `physDeadEngineSec > 0`!
    ///   - Visiting `.map` then returning to `.inVehicle` with fade spike (`mot=38, mm=12, flow=0.003`) MUST NOT latch `physEngineActive`!
    ///   - Pressing `R3` rear-peek (`r3Pressed=true, mm=9.5, flow=0.03`) MUST NOT latch `physMoving` or `physEngineActive`!
    ///   - Conversely, genuine driving displacement (`r2=0.35, flow=0.04, mm=2.5` x 0.40s) OR corroborated engine RPM (`rpm=0.25, r2=0.30` x 0.35s)
    ///     MUST cleanly latch `physEngineActive == true` and preserve it across an intentional `.map` visit!
    func testV38kDeadEngineFadeAndR3RearPeekImmunity() throws {
        let refiner = V3DynamicTruthRefiner()

        // (A) Dead-engine car with real E324/E326 noise: phantom ML egoSpeed=0.42, radial noise fDiv=+0.035 at low flowMag=0.0015,
        //     ambient street traffic RPM=0.35 on open lot (bestClear=7.5m), phantom l5ContactLocked=true, and wild motionEma=45!
        var truth = V3DynamicTruth.empty
        for _ in 0..<45 {
            truth = refiner.update(.init(
                dtSec: 0.033,
                s1State: .inVehicle,
                minimapVisible: true,
                minimapDiff: 0.85,
                motionEma: 45.0,
                mlEgoSpeed: 0.42,
                flowMagMean: 0.0015,
                flowDiv: 0.035,
                r2Norm: 0.35,
                l2Norm: 0.0,
                lowerCenterVehFrac: 0.28,
                bevEgoMaskActiveCells: 320,
                bevL5ContactLocked: true,
                bevBestFwdClearM: 7.5,
                audioActive: true,
                audioEngineRpm: 0.35
            ))
        }
        XCTAssertFalse(truth.physMoving, "Low flowMag=0.0015 MUST override noisy fDiv=+0.035 & phantom ML egoSpeed=0.42!")
        XCTAssertEqual(truth.physSpeedMps, 0.0, accuracy: 1e-6)
        XCTAssertFalse(truth.physEngineActive, "Ambient traffic RPM=0.35 on open lot (bestClear=7.5m) + fDiv shimmer MUST NEVER latch physEngineActive on dead engine!")
        XCTAssertFalse(truth.physStuckPushing, "Dead engine (physEngineActive=false) MUST NOT falsely report physStuckPushing")
        XCTAssertGreaterThan(truth.physDeadEngineSec, 1.2, "Dead-engine timer MUST accumulate on open lot even when phantom l5ContactLocked=true!")

        // (B) Map open -> Map close MUST FREEZE (not wipe!) physDeadEngineSec AND fade transient (`mot=38, mm=12, flow=0.025, r2=0.25`) MUST NOT latch engine!
        let deadSecBeforeMap = truth.physDeadEngineSec
        _ = refiner.update(.init(dtSec: 0.10, s1State: .map, motionEma: 0.1))
        for _ in 0..<8 {
            truth = refiner.update(.init(
                dtSec: 0.033,
                s1State: .inVehicle,
                minimapVisible: true,
                minimapDiff: 12.0,
                motionEma: 38.0,
                mlEgoSpeed: 0.40,
                flowMagMean: 0.025,
                r2Norm: 0.25,
                lowerCenterVehFrac: 0.25
            ))
        }
        XCTAssertFalse(truth.physEngineActive, "Map-close fade transient MUST NOT latch physEngineActive on a dead engine!")
        XCTAssertFalse(truth.physMoving, "Map-close fade grace window MUST suppress fake motion spike!")
        XCTAssertEqual(truth.physDeadEngineSec, deadSecBeforeMap, accuracy: 0.05,
                       "Intentional Map visit MUST freeze physDeadEngineSec instead of wiping it to 0 (cures E324 Map-reset loop!)")

        // (C) R3 rear-peek (`r3Pressed=true`, fake minimap/flow jump) MUST NOT latch physMoving or physEngineActive!
        refiner.reset()
        for _ in 0..<15 {
            truth = refiner.update(.init(
                dtSec: 0.033,
                s1State: .inVehicle,
                minimapVisible: true,
                minimapDiff: 9.5,
                motionEma: 28.0,
                mlEgoSpeed: 0.35,
                flowMagMean: 0.04,
                r2Norm: 0.30,
                r3Pressed: true,
                lowerCenterVehFrac: 0.26
            ))
        }
        XCTAssertFalse(truth.physMoving, "R3 rear-peek MUST suppress fake motion")
        XCTAssertFalse(truth.physEngineActive, "R3 rear-peek MUST NEVER latch physEngineActive")

        // (D) Genuine forward driving displacement (r2=0.35, flow=0.04, mm=2.5 x 0.45s) cleanly latches physEngineActive=true,
        //     and intentional Map visit preserves physEngineActive=true on return!
        refiner.reset()
        for _ in 0..<15 {
            truth = refiner.update(.init(
                dtSec: 0.033,
                s1State: .inVehicle,
                minimapVisible: true,
                minimapDiff: 2.5,
                motionEma: 8.0,
                mlEgoSpeed: 0.20,
                flowMagMean: 0.040,
                flowDiv: 0.018,
                r2Norm: 0.35,
                lowerCenterVehFrac: 0.26,
                bevEgoMaskActiveCells: 300
            ))
        }
        XCTAssertTrue(truth.physMoving)
        XCTAssertGreaterThan(truth.physSpeedMps, 4.0)
        XCTAssertTrue(truth.physEngineActive, "Sustained real forward driving displacement MUST latch physEngineActive=true")
        XCTAssertEqual(truth.physDeadEngineSec, 0.0, accuracy: 1e-6)

        // Open Map and return -> engine stays running!
        _ = refiner.update(.init(dtSec: 0.10, s1State: .map))
        truth = refiner.update(.init(dtSec: 0.033, s1State: .inVehicle, lowerCenterVehFrac: 0.26))
        XCTAssertTrue(truth.physEngineActive, "Intentional GPS Map visit MUST preserve already-running engine state!")

        // (E) BEV V3.8k (#2776 P1 #3): 3-frame raw ML `.onFoot` shade/convertible flicker MUST preserve physSeatedInCar && physEngineActive!
        for _ in 0..<3 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.55,
                minimapVisible: true, minimapDiff: 2.2, flowMagMean: 0.03,
                r2Norm: 0.30, lowerCenterVehFrac: 0.22, bevEgoMaskActiveCells: 220
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar, "3-frame ML .onFoot shade/convertible flicker MUST NOT drop physSeatedInCar!")
        XCTAssertTrue(truth.physEngineActive, "3-frame ML .onFoot flicker MUST NOT wipe physEngineActive!")

        // Sustained stationary `.onFoot` (BEV V3.8t: >= 2.50s unprompted zero-pedal car-gone with `!egoCarVisible && egoCov < 0.08`, or >= 0.45s w/ `triangle`, or >= 0.35s w/ `protagonistStandingVisible`) clears both!
        for _ in 0..<80 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90,
                minimapVisible: true, minimapDiff: 0.1, flowMagMean: 0.002,
                r2Norm: 0.0, lowerCenterVehFrac: 0.0, bevEgoMaskActiveCells: 0
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Sustained >= 2.50s unprompted stationary .onFoot exit (egoCov < 0.08) MUST clear physSeatedInCar!")
        XCTAssertFalse(truth.physEngineActive, "Sustained >= 2.50s unprompted stationary .onFoot exit (egoCov < 0.08) MUST clear physEngineActive!")

        // (F) BEV V3.8k (#2781 P1 #4): Uniform-asphalt freeway / dark night road low-flow cruise
        //     (`GOLD E317`: flowMag=0.0039, mm=7.92, mot=7.10, r2=0.35) MUST latch physEngineActive=true,
        //     stay physMoving=true (speed >= 5 m/s), emit 0.0s physDeadEngineSec, and NEVER trip physStuckPushing!
        refiner.reset()
        for _ in 0..<60 {
            truth = refiner.update(.init(
                dtSec: 0.033,
                s1State: .inVehicle,
                minimapVisible: true,
                minimapDiff: 7.92,
                motionEma: 7.10,
                mlEgoSpeed: 0.25,
                flowMagMean: 0.0039,
                flowDiv: 0.002,
                r2Norm: 0.35,
                l2Norm: 0.0,
                rxNorm: 0.0,
                lowerCenterVehFrac: 0.26,
                bevEgoMaskActiveCells: 300
            ))
        }
        XCTAssertTrue(truth.physMoving, "Freeway low-flow cruise (flow=0.0039, mm=7.92, mot=7.10) MUST stay physMoving=true via minimapRoadScroll!")
        XCTAssertGreaterThanOrEqual(truth.physSpeedMps, 5.0, "Freeway minimapRoadScroll MUST report honest highway speed (>= 5 m/s, got \(truth.physSpeedMps))")
        XCTAssertTrue(truth.physEngineActive, "Freeway low-flow cruise MUST latch physEngineActive=true cleanly!")
        XCTAssertEqual(truth.physDeadEngineSec, 0.0, accuracy: 1e-6, "Freeway cruise MUST NEVER accumulate physDeadEngineSec!")
        XCTAssertFalse(truth.physStuckPushing, "Freeway cruise MUST NEVER falsely trigger physStuckPushing!")
    }

    /// Guarantee #2 (Vic's 「可以擦撞，碰撞沒問題，但是不要卡住。」):
    ///   - Glance-scraping a car/curb/garage frame (`flow=0.025, mm=2.5, bestClear=1.6m`) -> `physMoving == true, physStuckPushing == false, physForwardCrawlOk == true` (ZERO timid freeze!)
    ///   - Hard concrete wall pin (`r2=0.35, flow=0.003, mm=0.1` x `1.2s` with running engine) -> `physStuckPushing == true` cleanly!
    ///   - Resuming motion immediately clears `physStuckSec` and `physStuckPushing`!
    func testV38kScrapeThroughPermittedVsHardWallPinStuckPushing() throws {
        let refiner = V3DynamicTruthRefiner()

        // First latch running engine via real forward roll
        for _ in 0..<14 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true, minimapDiff: 2.8,
                motionEma: 8.5, mlEgoSpeed: 0.22, flowMagMean: 0.045, flowDiv: 0.020,
                r2Norm: 0.40, lowerCenterVehFrac: 0.28, bevEgoMaskActiveCells: 300
            ))
        }

        // (A) Side-scrape / tight Pay 'n' Spray bay doorway (`bestClear=1.6m`, `flow=0.025, mm=2.5`) -> MUST keep rolling (physStuckPushing=false)!
        var truth = V3DynamicTruth.empty
        for _ in 0..<40 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true, minimapDiff: 2.5,
                motionEma: 6.0, mlEgoSpeed: 0.14, flowMagMean: 0.025, flowDiv: 0.012,
                r2Norm: 0.36, lowerCenterVehFrac: 0.28, bevBestArcSteer: 0.15, bevBestFwdClearM: 1.60
            ))
        }
        XCTAssertTrue(truth.physMoving, "Glancing scrape with live flow=0.025, mm=2.5 MUST stay physMoving=true")
        XCTAssertFalse(truth.physStuckPushing, "Scrapes while moving MUST NEVER trigger physStuckPushing!")
        XCTAssertEqual(truth.physStuckSec, 0.0, accuracy: 1e-6)
        XCTAssertTrue(truth.physForwardCrawlOk, "Tight passable gap (1.6m, not stuck) MUST keep physForwardCrawlOk=true")

        // (B) Hard wall pin (`r2=0.35, flow=0.003, mm=0.1` for 1.2s) -> MUST trigger physStuckPushing=true!
        for _ in 0..<38 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true, minimapDiff: 0.10,
                motionEma: 0.4, mlEgoSpeed: 0.25, flowMagMean: 0.003, flowDiv: 0.001,
                r2Norm: 0.35, lowerCenterVehFrac: 0.28, bevBestFwdClearM: 0.8, bevBestRevDir: -1
            ))
        }
        XCTAssertFalse(truth.physMoving)
        XCTAssertGreaterThanOrEqual(truth.physStuckSec, 1.10)
        XCTAssertTrue(truth.physStuckPushing, "1.2s zero-displacement wall pin while pushing MUST assert physStuckPushing=true!")
        XCTAssertEqual(truth.physBestRevDir, -1)
        XCTAssertFalse(truth.physForwardCrawlOk)

        // (C) Crisp reverse frees the car -> `physSignedSpeedMps < 0` and `physStuckPushing` clears immediately!
        for _ in 0..<15 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true, minimapDiff: 1.8,
                motionEma: 5.0, mlEgoSpeed: 0.10, flowMagMean: 0.022, flowDiv: -0.015,
                r2Norm: 0.0, l2Norm: 0.50, lowerCenterVehFrac: 0.28
            ))
        }
        XCTAssertTrue(truth.physMoving)
        XCTAssertLessThan(truth.physSignedSpeedMps, -0.5, "Verified reverse MUST produce negative physSignedSpeedMps")
        XCTAssertFalse(truth.physStuckPushing)
        XCTAssertEqual(truth.physStuckSec, 0.0, accuracy: 1e-6)
    }

    /// Guarantee #3: Dry-concrete / Sky-zenith water immunity + `s1.activeStates` sanitization!
    func testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization() throws {
        let refiner = V3DynamicTruthRefiner()

        // (A) E321 dry-concrete multi-label `is_in_water` -> `sanitizeActiveStates` MUST strip `"is_in_water"`!
        var probsDry = Array(repeating: 0.02, count: 13)
        probsDry[4] = 0.85 // on_foot
        probsDry[5] = 0.62 // spurious multi-label is_in_water on dry concrete!
        probsDry[6] = 0.70 // is_wanted (must survive!)
        let sanitizedDry = V3DynamicTruth.sanitizeActiveStates(
            emaProbs: probsDry, judgedState: .onFoot, hardOnFootNow: false, skyZenithNotWaterNow: false
        )
        XCTAssertFalse(sanitizedDry.contains("is_in_water"), "Dry concrete s1=on_foot MUST strip spurious 'is_in_water' from s1.activeStates!")
        XCTAssertTrue(sanitizedDry.contains("is_wanted"), "Real 'is_wanted' MUST remain in s1.activeStates!")

        // (B) Standing protagonist next to parked car -> `sanitizeActiveStates` MUST strip spurious `"is_in_vehicle"`!
        var probsPark = Array(repeating: 0.02, count: 13)
        probsPark[3] = 0.64 // spurious is_in_vehicle
        probsPark[4] = 0.55 // on_foot
        let sanitizedPark = V3DynamicTruth.sanitizeActiveStates(
            emaProbs: probsPark, judgedState: .onFoot, hardOnFootNow: true, skyZenithNotWaterNow: false
        )
        XCTAssertFalse(sanitizedPark.contains("is_in_vehicle"), "Standing on foot MUST strip spurious 'is_in_vehicle' from s1.activeStates!")

        // (C) Sky-zenith (`pitch=+15°, skyFrac=0.75`) even with `s1State == .inWater` -> `physInWater == false`!
        let skyTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, waterFrac: 0.02, skyFrac: 0.75,
            depthClearanceCenter: 0.55, bevPitchDeg: 15.0, bevVHorPx: 122.0
        ))
        XCTAssertFalse(skyTruth.physInWater, "Blue sky zenith (`pitch=+15°, skyFrac=0.75`) MUST yield physInWater=false!")
        XCTAssertFalse(skyTruth.physCameraHorizonOk, "Sky zenith (`pitch=+15°, skyFrac=0.75`) MUST report physCameraHorizonOk=false!")
        XCTAssertEqual(skyTruth.refinedS1, "on_foot")

        // (D) Real ocean swimming (`pitch=-4°, skyFrac=0.22, waterFrac=0.50`), INCLUDING when YOLO/SemSeg detects the swimming protagonist's
        //     own body (`protagonistStandingVisible=true`, `#2776 P1 #2`), MUST STILL yield `physInWater == true` AND keep `"is_in_water"` in `activeStates`!
        let oceanTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, protagonistStandingVisible: true, waterFrac: 0.50, skyFrac: 0.22,
            depthClearanceCenter: 0.78, bevPitchDeg: -4.0, bevVHorPx: 58.0
        ))
        XCTAssertTrue(oceanTruth.physInWater, "Real ocean swimming MUST yield physInWater=true even when protagonistStandingVisible=true!")
        XCTAssertEqual(oceanTruth.refinedS1, "in_water")
        var probsSwim = Array(repeating: 0.02, count: 13)
        probsSwim[5] = 0.85
        let sanitizedSwim = V3DynamicTruth.sanitizeActiveStates(
            emaProbs: probsSwim, judgedState: .inWater, hardOnFootNow: true, skyZenithNotWaterNow: false
        )
        XCTAssertTrue(sanitizedSwim.contains("is_in_water"), "Real ocean swimming MUST retain 'is_in_water' even when protagonist torso is visible!")
        let s1SwimWithProtag = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: probsSwim, waterSustainedFrames: 12,
            roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.75, wasInVehicle: false, ruleHints: V3RuleHints(minimapVisible: true),
            protagonistStandingVisible: true, cameraPitchDeg: -4.0, skyFrac: 0.22, waterFrac: 0.50
        )
        XCTAssertEqual(s1SwimWithProtag, .inWater, "classifyPrimaryS1State MUST classify swimming protagonist as .inWater, NOT .onFoot!")

        // Dark-pier swim OCR (`潛水`) corroborates physInWater even when s1State flickers to on_foot!
        XCTAssertTrue(V3OCRPromptClassifier.isWaterSwimPrompt(["R1", "潛水"]))
        XCTAssertFalse(V3OCRPromptClassifier.isWaterSwimPrompt(["警告", "遊客"]))
        let darkPierTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, isWaterSwimOcr: true, waterFrac: 0.02, skyFrac: 0.20,
            depthClearanceCenter: 0.65, bevPitchDeg: -2.0, bevVHorPx: 56.0
        ))
        XCTAssertTrue(darkPierTruth.physInWater, "Dark-pier '潛水' OCR on foot MUST corroborate physInWater=true!")
    }

    /// Guarantee #4: Concrete overpass / close-wall false nadir immunity (`E321 c04` `cd4=0.0, camPitchEst=-45°, vHor=62`)!
    func testV38kOverpassFalseNadirImmunity() throws {
        let refiner = V3DynamicTruthRefiner()

        let overpassTruth = refiner.update(.init(
            dtSec: 0.033,
            s1State: .onFoot,
            skyFrac: 0.05,
            depthClearanceCenter: 0.35,
            corridorDepthCenter: 0.0,
            rawCamPitchEstDeg: -45.0,
            bevPitchDeg: 0.8,
            bevVHorPx: 62.0
        ))
        XCTAssertEqual(overpassTruth.physPitchDeg, 0.8, accuracy: 0.05,
                       "Under overpass (`cd4=0.0, vHor=62`), GPU physPitchDeg MUST ignore false camPitchEst=-45° nadir!")
        XCTAssertTrue(overpassTruth.physCameraHorizonOk,
                      "Level camera under overpass MUST report physCameraHorizonOk=true (0 false nadir sky-lock!)")
    }

    /// Guarantee #5: On-foot `L2` NPC-aim immunity (`V3DynamicTruth` + `V3MetalBEVOccupancySensor.onFootHoldSec` + JS `obs.dynamicTruth` 14-key parity)!
    func testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity() throws {
        let refiner = V3DynamicTruthRefiner()

        // (A) Standing protagonist + NPC OCR (`警告/遊客`) + L2=0.32 -> `physSeatedInCar == false`, `refinedS1 == "on_foot"`!
        let vicTruth = refiner.update(.init(
            dtSec: 0.033,
            s1State: .inVehicle,
            minimapVisible: true,
            minimapDiff: 10.7,
            motionEma: 51.5,
            mlEgoSpeed: 0.20,
            flowMagMean: 0.018,
            r2Norm: 0.0,
            l2Norm: 0.32,
            protagonistStandingVisible: true,
            isOnFootNpcPrompt: true,
            lowerCenterVehFrac: 0.25,
            nearestVehArea: 0.12
        ))
        XCTAssertFalse(vicTruth.physSeatedInCar, "Standing protagonist / NPC OCR + L2=0.32 MUST yield physSeatedInCar=false!")
        XCTAssertEqual(vicTruth.refinedS1, "on_foot")
        XCTAssertFalse(vicTruth.physEngineActive)

        // (B) V3MetalBEVOccupancySensor `onFootHoldSec` MUST NOT be cleared by `l2Norm = 0.32` (on-foot NPC aim)!
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let dep = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let sem = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        let hm = try MLMultiArray(shape: [1, 2, 36, 64], dataType: .float16)
        let wh = try MLMultiArray(shape: [1, 2, 36, 64], dataType: .float16)
        // Tick 1: clearly on foot -> arms `onFootHoldSec = 0.75`
        let snap1 = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0,
            isOnFoot: true, inVehicle: false
        )
        XCTAssertTrue(snap1.isOnFootMode)
        // Tick 2: transient false S1 flicker (`isOnFoot=false`) while holding `L2=0.32` aiming at pedestrian -> MUST stay `isOnFootMode == true`!
        let snap2 = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.32, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.033,
            isOnFoot: false, inVehicle: true
        )
        XCTAssertTrue(snap2.isOnFootMode, "BEV V3.8k: On-foot L2=0.32 NPC aim MUST NOT clear onFootHoldSec!")
        // Tick 3: deliberate forward driving throttle (`r2=0.30, l2=0.0`) -> exits `isOnFootMode` immediately!
        let snap3 = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.1, flowMagMean: 0.02, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.30, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.066,
            isOnFoot: false, inVehicle: true
        )
        XCTAssertFalse(snap3.isOnFootMode, "Deliberate forward throttle (r2=0.30, l2=0) MUST exit onFootHoldSec immediately!")

        // (C) Exact 14-key camelCase parity of `obs.dynamicTruth` inside `V3MinimalFSMHost` JS sandbox (+ nil omitted for legacy tests)!
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let guardsJS = try String(contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"), encoding: .utf8)
        let probeJS = """
        registerSkill("probe_dynamic_truth", function*(ctx) {
          while (true) {
            const dt = ctx.obs.dynamicTruth;
            if (!dt) {
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, tag: "legacy_no_dt" };
            } else {
              const required = [
                "physMoving", "physSpeedMps", "physSignedSpeedMps", "physStuckPushing", "physStuckSec",
                "physEngineActive", "physDeadEngineSec", "physSeatedInCar", "physInWater",
                "physCameraHorizonOk", "physPitchDeg", "physBestOpenSteer", "physBestClearM", "physBestRevDir"
              ];
              const missing = required.filter(k => !(k in dt));
              const ok = missing.length === 0 && dt.physStuckPushing === true && dt.physEngineActive === true && dt.physBestRevDir === -1 && dt.physSpeedMps === 0;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: ok ? 0.5 : 0.0, tag: ok ? "dt_14keys_ok" : ("dt_missing:" + missing.join(",")) };
            }
          }
        });
        """
        final class NullMatcher: MinimalCVMatcher {
            func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
        }
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: NullMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_dynamic_truth").get()

        // Legacy MinimalObs without dynamicTruth -> `obs.dynamicTruth` is undefined (`legacy_no_dt`)!
        let legacyStep = host.step(obs: MinimalObs(
            s1: "in_vehicle", motion: 1.0, zDelta: 0.0, dt: 0.05, engineRunning: true,
            mlAct: MinimalAction(), rawFrame: nil
        ))
        XCTAssertEqual(legacyStep.action.tag, "legacy_no_dt", "Legacy MinimalObs (dynamicTruth: nil) MUST keep obs.dynamicTruth undefined!")

        // Live MinimalObs with V3DynamicTruth -> all 14 locked camelCase keys present with exact types & values!
        let liveDT = V3DynamicTruth(
            physMoving: false, physSpeedMps: 0.0, physSignedSpeedMps: 0.0,
            physStuckPushing: true, physStuckSec: 1.25,
            physEngineActive: true, physDeadEngineSec: 0.0,
            physSeatedInCar: true, physInWater: false,
            physCameraHorizonOk: true, physPitchDeg: -1.5,
            physBestOpenSteer: 0.35, physBestClearM: 4.5, physBestRevDir: -1,
            physForwardCrawlOk: false, refinedS1: "in_vehicle"
        )
        let liveStep = host.step(obs: MinimalObs(
            s1: "in_vehicle", motion: 1.0, zDelta: 0.0, dt: 0.05, engineRunning: true,
            dynamicTruth: liveDT, mlAct: MinimalAction(), rawFrame: nil
        ))
        XCTAssertEqual(liveStep.action.tag, "dt_14keys_ok", "V3MinimalFSMHost MUST bridge all 14 exact camelCase obs.dynamicTruth keys cleanly!")
        XCTAssertEqual(liveStep.action.l2, 0.5, accuracy: 1e-4)

        // Strict JSONSerialization round-trip (zero NaN/Inf!)
        let dict = liveDT.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(dict))
        let jsonData = try JSONSerialization.data(withJSONObject: dict)
        XCTAssertGreaterThan(jsonData.count, 100)
    }

    /// BEV V3.8l (#2810 / E329 P0 #1 + P0 #2):
    ///   - (A) High-speed `23.7 m/s` sunlit concrete (`E329 c02 [052..056]`: `flowMag=0.0103, mm=24.08, mot=17.63`, 1-frame `protagonistStandingVisible` FP)
    ///         MUST stay `physSeatedInCar == true && physEngineActive == true` (NEVER wipe seated/engine at highway speed!).
    ///   - (B) Wall-pinned stationary running car (`E329 c02 [247..275]`: `0.70s` `s1=.onFoot` flicker w/ `egoCarVisible=true, egoCarCoverage=0.85, r2=0.65`)
    ///         MUST stay `physSeatedInCar == true && physEngineActive == true` so `physStuckPushing` triggers crisp reverse instead of self-ejecting!
    ///         Genuine standing exit (`protagonistStandingVisible` sustained `>= 0.35s` stationary OR `egoCarCoverage < 0.25` x `0.50s`) STILL unseats cleanly!
    ///   - (C) Dry-concrete city street (`E329 c02/c08`: `s1=.inWater`, `waterFrac=0.000, mgWaterMax=0.0, mgRoadAhead=1.0, mgLandConf=0.94, ocr=[]`)
    ///         MUST yield `physInWater == false`, `refinedS1 == "on_foot"`, `classifyPrimaryS1State == .onFoot`, and strip `"is_in_water"` from `s1.activeStates`!
    ///         Real ocean swimming (`waterFrac=0.45` OR `mgWaterMax=0.60` OR `isWaterSwimOcr=true`) MUST STILL yield `physInWater == true`!
    func testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto() throws {
        let refiner = V3DynamicTruthRefiner()

        // (A) E329 c02 [052..056]: Cruise at 23.7 m/s (`flowMag=0.0143, mm=24.08, mot=38.28, r2=0.68`) to latch physEngineActive=true
        var truth = V3DynamicTruth.empty
        for _ in 0..<20 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 24.08, motionEma: 38.28, mlEgoSpeed: 0.45,
                flowMagMean: 0.0143, r2Norm: 0.678, l2Norm: 0.0,
                lowerCenterVehFrac: 0.30, bevEgoMaskActiveCells: 271,
                egoCarVisible: true, egoCarCoverage: 0.707,
                minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.90
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive && truth.physSpeedMps >= 15.0)

        // Exact E329 c02 [054..055]: 2 frames at 23.7 m/s with sunlit-concrete `flowMag=0.0103`, `r2=0`, 1-frame `protagonistStandingVisible=true` FP!
        for _ in 0..<2 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 24.08, motionEma: 17.63, mlEgoSpeed: 0.42,
                flowMagMean: 0.0103, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: true,
                lowerCenterVehFrac: 0.30, bevEgoMaskActiveCells: 275,
                egoCarVisible: true, egoCarCoverage: 0.765,
                minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.955
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8l #2810: 1-frame person FP at 23.7 m/s (`flowMag=0.0103`) MUST NEVER unseat running car!")
        XCTAssertTrue(truth.physEngineActive, "BEV V3.8l #2810: 1-frame person FP at 23.7 m/s MUST NEVER wipe physEngineActive!")

        // Tier-1 classifyPrimaryS1State ALSO preserves `.inVehicle` at 23.7 m/s with `flowMag=0.0103`!
        var hiSpdProbs = Array(repeating: 0.02, count: 13)
        hiSpdProbs[3] = 0.78
        hiSpdProbs[4] = 0.12
        let s1HiSpd = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: hiSpdProbs, waterSustainedFrames: 0,
            roadFrac: 0.35, vehFrac: 0.25, lowerCenterVehFrac: 0.30, nearestVehArea: 0.18,
            depthClearanceCenter: 0.80, wasInVehicle: true, ruleHints: V3RuleHints(minimapVisible: true),
            protagonistStandingVisible: true, minimapDiff: 24.08, motionEma: 17.63, flowMagMean: 0.0103,
            r2Norm: 0.678, l2Norm: 0.0, prevPhysSpeedMps: 23.7
        )
        XCTAssertEqual(s1HiSpd, .inVehicle, "classifyPrimaryS1State MUST keep .inVehicle at 23.7 m/s despite flowMag=0.0103 & 1-frame person FP!")

        // (B) E329 c02 [248..275]: Stationary pinned against warehouse wall for 1.25s with `s1=.onFoot`, `egoCarVisible=true, egoCarCoverage=0.85, r2=0.65`!
        //     MUST stay `physSeatedInCar == true && physEngineActive == true` AND fire `physStuckPushing == true` (NEVER self-eject!)
        for _ in 0..<38 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.62, minimapVisible: true,
                minimapDiff: 0.25, motionEma: 0.90, mlEgoSpeed: 0.05,
                flowMagMean: 0.002, r2Norm: 0.651, l2Norm: 0.0,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.28, bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.85,
                minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.973
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8l #2810: Wall-pinned running car (`egoCarCoverage=0.85`) MUST NOT unseat after 0.45s s1=.onFoot flicker!")
        XCTAssertTrue(truth.physEngineActive, "Wall-pinned running car MUST preserve physEngineActive so bold unstuck reverse fires!")
        XCTAssertTrue(truth.physStuckPushing, "Wall-pinned running car pushing R2=0.65 for 1.25s MUST assert physStuckPushing=true!")

        // Genuine standing exit while stationary (`protagonistStandingVisible=true` sustained >= 0.40s) MUST unseat cleanly!
        for _ in 0..<14 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.88, minimapVisible: true,
                minimapDiff: 0.10, motionEma: 0.40, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: true,
                lowerCenterVehFrac: 0.10, bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.55
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Genuine stationary standing exit (>= 0.40s protagonistStandingVisible) MUST unseat cleanly!")
        XCTAssertFalse(truth.physEngineActive)

        // (C) E329 c02/c08 Dry-Concrete False `physInWater` (`s1=.inWater`, `wf=0.000, mgWat=0, mgRoad=1.0, landConf=0.94, ocr=[]`)
        let dryConcreteTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            minimapDiff: 18.6, motionEma: 5.5, flowMagMean: 0.015,
            isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.25,
            depthClearanceCenter: 0.72, bevPitchDeg: -1.5, bevVHorPx: 58.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.94
        ))
        XCTAssertFalse(dryConcreteTruth.physInWater, "BEV V3.8l #2810: Dry city street (`wf=0, mgWat=0, mgRoad=1.0, landConf=0.94`) MUST veto physInWater!")
        XCTAssertEqual(dryConcreteTruth.refinedS1, "on_foot")

        var dryWatProbs = Array(repeating: 0.01, count: 13)
        dryWatProbs[5] = 0.85
        dryWatProbs[4] = 0.35
        let s1DryStreet = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: dryWatProbs, waterSustainedFrames: 12,
            roadFrac: 0.02, vehFrac: 0.01, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.72, wasInVehicle: false, ruleHints: V3RuleHints(minimapVisible: true),
            cameraPitchDeg: -1.5, skyFrac: 0.25, waterFrac: 0.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.94
        )
        XCTAssertEqual(s1DryStreet, .onFoot, "classifyPrimaryS1State MUST veto .inWater on dry city street (`wf=0, mgWat=0, mgRoad=1.0, landConf=0.94`)!")
        let sanDryStreet = V3DynamicTruth.sanitizeActiveStates(
            emaProbs: dryWatProbs, judgedState: s1DryStreet, hardOnFootNow: false, skyZenithNotWaterNow: true
        )
        XCTAssertFalse(sanDryStreet.contains("is_in_water"), "Dry city street MUST strip 'is_in_water' from s1.activeStates!")

        // Positive controls: Real ocean swimming (`waterFrac=0.45` OR `mgWaterMax=0.60` OR `isWaterSwimOcr=true`) STILL returns `physInWater == true`!
        let realSwimWf = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, waterFrac: 0.45, skyFrac: 0.25,
            depthClearanceCenter: 0.75, bevPitchDeg: -3.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.8, minimapGeoLandConf: 0.90
        ))
        XCTAssertTrue(realSwimWf.physInWater, "Real swimming (`waterFrac=0.45`) MUST stay physInWater=true!")

        let realSwimMg = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, waterFrac: 0.0, skyFrac: 0.25,
            depthClearanceCenter: 0.75, bevPitchDeg: -3.0,
            minimapGeoWaterMax: 0.60, minimapGeoRoadAhead: 0.6, minimapGeoLandConf: 0.85
        ))
        XCTAssertTrue(realSwimMg.physInWater, "Night ocean swimming (`mgWaterMax=0.60, wf=0`) MUST stay physInWater=true!")

        // (D) BEV V3.8m (#2827/#2831): Verbatim E330 c03/c04/c08 bone-dry retaining wall & blue roll-up garage shutter
        //     (`wf=0, mgWat=0`, `mgRd=1.0, landC=0.43` OR `mgRd=0.17, landC=1.00`) MUST veto `physInWater` via OR guard!
        let e330BlueGarageDoor = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.12,
            depthClearanceCenter: 0.55, bevPitchDeg: -2.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.43
        ))
        XCTAssertFalse(e330BlueGarageDoor.physInWater, "BEV V3.8m #2827: E330 c04 blue garage shutter (`mgRd=1.0, landC=0.43, wf=0, mgWat=0`) MUST veto physInWater!")

        let e330LowRoadHighLand = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.10,
            depthClearanceCenter: 0.60, bevPitchDeg: -2.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.17, minimapGeoLandConf: 1.00
        ))
        XCTAssertFalse(e330LowRoadHighLand.physInWater, "BEV V3.8m #2827: E330 c08 dry lot (`mgRd=0.17, landC=1.00, wf=0, mgWat=0`) MUST veto physInWater!")

        let s1E330Garage = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: dryWatProbs, waterSustainedFrames: 12,
            roadFrac: 0.02, vehFrac: 0.01, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.55, wasInVehicle: false, ruleHints: V3RuleHints(minimapVisible: true),
            cameraPitchDeg: -2.0, skyFrac: 0.12, waterFrac: 0.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.43
        )
        XCTAssertEqual(s1E330Garage, .onFoot, "BEV V3.8m #2827: classifyPrimaryS1State MUST veto .inWater on E330 c04 blue garage door!")
    }

    /// BEV V3.8n (#2843/#2845): Verbatim E331 c02 P0 #2 (10s Tire-Smoke + Wanted-Border Wall-Pin `minimapRoadScroll`
    /// Resetting `physStuckSec=0`) & P0 #3 (Wall/Van-Pin `egoCarCoverage=0.38..0.46` False Unseat)!
    func testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold() throws {
        let refiner = V3DynamicTruthRefiner()

        // 1. Latch genuine running vehicle via real forward driving
        var truth = V3DynamicTruth.empty
        for _ in 0..<15 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 8.5, motionEma: 11.0, mlEgoSpeed: 0.30,
                flowMagMean: 0.032, flowDiv: 0.012, r2Norm: 0.55, l2Norm: 0.0,
                lowerCenterVehFrac: 0.28, bevEgoMaskActiveCells: 280,
                egoCarVisible: true, egoCarCoverage: 0.65
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar)
        XCTAssertTrue(truth.physEngineActive)
        XCTAssertTrue(truth.physMoving)

        // 2. P0 #2 (E331 c02 t=27.6..37.7s): Nose pinned solid against concrete wall (`l5ContactLocked=true`, `r2=0.44`),
        //    spinning tire smoke (`flowMag=0.0042..0.0085 < 0.015`, `mot=5.8`) + 1-star flashing wanted minimap border (`mm=6.2 < 14.0`).
        //    MUST report `physMoving == false`, `physSpeedMps == 0.0`, and fire `physStuckPushing == true` within <= 1.2s!
        var firstStuckAtSec: Double? = nil
        for step in 1...40 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 6.2, motionEma: 5.8, mlEgoSpeed: 0.18,
                flowMagMean: (step % 2 == 0) ? 0.0042 : 0.0085, flowDiv: 0.003,
                r2Norm: 0.44, l2Norm: 0.0, rxNorm: 0.0,
                lowerCenterVehFrac: 0.26, bevEgoMaskActiveCells: 220,
                bevL5ContactLocked: true, bevBestFwdClearM: 1.0, bevBestRevDir: -1,
                egoCarVisible: true, egoCarCoverage: 0.55
            ))
            XCTAssertFalse(truth.physMoving, "BEV V3.8n P0 #2: L5 wall-pin tire smoke + wanted border MUST NOT fake physMoving=true!")
            XCTAssertEqual(truth.physSpeedMps, 0.0, accuracy: 1e-6)
            if truth.physStuckPushing && firstStuckAtSec == nil {
                firstStuckAtSec = Double(step) * 0.033
            }
        }
        let stuckDelay = try XCTUnwrap(firstStuckAtSec, "BEV V3.8n P0 #2: physStuckPushing MUST fire cleanly during L5 tire-smoke wall pin!")
        XCTAssertLessThanOrEqual(stuckDelay, 1.2, "physStuckPushing must trigger within <= 1.2s (got \(stuckDelay)s)")
        XCTAssertTrue(truth.physStuckPushing)

        // 3. P0 #3 (E331 c02 i=1857 `egoCov=0.416` & i=3277 van pin `egoCov=0.457`):
        //    Raw ML flips to `s1=.onFoot` for >1.0s while seated against wall/van (`egoCarVisible=true, egoCov=0.38..0.46, l5=true`).
        //    MUST hold `physSeatedInCar == true` & `physEngineActive == true` (ZERO false unseat / walk_off_false_vehicle)!
        for step in 0..<36 {
            let cov = (step % 2 == 0) ? 0.384 : 0.457
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.72, minimapVisible: true,
                minimapDiff: 4.3, motionEma: 1.2, mlEgoSpeed: 0.04,
                flowMagMean: 0.0013, r2Norm: 0.0, l2Norm: 0.50,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.12, bevEgoMaskActiveCells: 0,
                bevL5ContactLocked: true,
                egoCarVisible: true, egoCarCoverage: cov
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8n P0 #3: Wall/van-pin egoCarCoverage=\(cov) MUST hold physSeatedInCar=true!")
            XCTAssertTrue(truth.physEngineActive, "BEV V3.8n P0 #3: Wall/van-pin MUST preserve physEngineActive=true!")
        }

        // Negative control: Genuine stationary standing exit (`protagonistStandingVisible=true` sustained >= 0.40s) MUST STILL unseat cleanly!
        for _ in 0..<14 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.2, motionEma: 0.3, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: true,
                bevL5ContactLocked: true,
                egoCarVisible: true, egoCarCoverage: 0.42
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Genuine stationary standing protagonist MUST still unseat even when egoCarCoverage=0.42!")
        XCTAssertFalse(truth.physEngineActive)

        // Positive control: High-speed uniform-asphalt driving (`bevL5ContactLocked=false`, `flowMag=0.0039, mm=7.92, mot=7.10`) stays `physMoving=true`!
        refiner.reset()
        for _ in 0..<20 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 7.92, motionEma: 7.10, mlEgoSpeed: 0.25,
                flowMagMean: 0.0039, r2Norm: 0.45, l2Norm: 0.0,
                lowerCenterVehFrac: 0.26, bevEgoMaskActiveCells: 260,
                bevL5ContactLocked: false
            ))
        }
        XCTAssertTrue(truth.physMoving, "Freeway cruise (`l5=false`) MUST remain physMoving=true!")
        XCTAssertFalse(truth.physStuckPushing)
    }

    /// BEV V3.8o (#2861/#2863): Verbatim E332 P0 #1 (Shaded Dead-End Alley `egoCov=0.217..0.251`, `egoVis=false`,
    /// `l5=false` False Unseat) & P0 #2 (Pause-Fade `s1=.onFoot` w/ `['攝影工坊 O 選擇 X', '返回 ◎']` OCR Wiping `physEngineActive`)!
    func testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention() throws {
        // --- Part 1: V3OCRPromptClassifier.isPauseOrMapMenuPrompt positive & negative controls ---
        XCTAssertTrue(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["攝影工坊 O 選擇 X", "返回 ◎"]),
                      "Exact E332 c07 i=641 pause-fade OCR MUST classify as Pause/Map menu!")
        XCTAssertTrue(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["VI 三： 地圖 遊戲 ◎ 商店", "設定"]))
        XCTAssertTrue(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["影工坊 選擇 8 返回◎"]))
        XCTAssertTrue(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["載入遊戲", "地圖標記"]))
        XCTAssertFalse(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["出售載具 $2,925", "返回"]),
                       "Pay 'n' Spray sell menu MUST NOT trigger isPauseOrMapMenuPrompt!")
        XCTAssertFalse(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["修理", "噴漆", "出售", "返回"]),
                       "Pay 'n' Spray item list with 返回 MUST NOT trigger isPauseOrMapMenuPrompt!")
        XCTAssertFalse(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["△ 複製鑰匙", "□ 破窗"]),
                       "Key-cloner door prompt MUST NOT trigger isPauseOrMapMenuPrompt!")
        XCTAssertFalse(V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["平息", "警告", "遊客"]))
        XCTAssertFalse(V3OCRPromptClassifier.isPauseOrMapMenuPrompt([]))

        let refiner = V3DynamicTruthRefiner()

        // Latch running vehicle via genuine driving
        var truth = V3DynamicTruth.empty
        for _ in 0..<18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 9.0, motionEma: 12.0, mlEgoSpeed: 0.30,
                flowMagMean: 0.030, flowDiv: 0.010, r2Norm: 0.55, l2Norm: 0.0,
                lowerCenterVehFrac: 0.28, bevEgoMaskActiveCells: 260,
                egoCarVisible: true, egoCarCoverage: 0.55
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive)

        // --- Part 2: E332 P0 #2 — Pause-Fade `s1=.onFoot` with Pause OCR preserves `physEngineActive` & `wasSeatedInGameplay` ---
        let pauseOcr = V3OCRPromptClassifier.isPauseOrMapMenuPrompt(["攝影工坊 O 選擇 X", "返回 ◎"])
        XCTAssertTrue(pauseOcr)
        for _ in 0..<6 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.78, minimapVisible: false,
                minimapDiff: 0.0, motionEma: 0.2, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                isPauseOrMapMenuOcr: pauseOcr,
                egoCarVisible: false, egoCarCoverage: 0.0
            ))
            XCTAssertTrue(truth.physEngineActive, "BEV V3.8o P0 #2: Pause-fade OCR frame (`s1=.onFoot`) MUST preserve physEngineActive=true!")
            XCTAssertEqual(truth.refinedS1, "menu", "Pause-fade OCR override MUST report refinedS1='menu'!")
        }
        // Enter actual Map screen, then close back to driving (with 1-tick fade flicker `s1=.onFoot`) -> engine STILL active!
        for _ in 0..<10 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .map, minimapVisible: false, isPauseOrMapMenuOcr: true
            ))
            XCTAssertTrue(truth.physEngineActive)
        }
        truth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.65, minimapVisible: true,
            egoCarVisible: false, egoCarCoverage: 0.0
        ))
        XCTAssertTrue(truth.physSeatedInCar, "1-tick Map-close fade flicker MUST NOT unseat running car!")
        XCTAssertTrue(truth.physEngineActive, "1-tick Map-close fade flicker MUST NOT wipe physEngineActive (cures 5x Map loop)!")
        truth = refiner.update(.init(
            dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
            egoCarVisible: true, egoCarCoverage: 0.52
        ))
        XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive)

        // --- Part 3: E332 P0 #1 — Verbatim c07 Shaded Hotel Alley (`egoCov=0.251 -> 0.217`, `egoVis=false`, `l5=false`) ---
        // Hold for 55 ticks (~1.81s) with `s1=.onFoot`, `!protagonistStandingVisible`, `l5=false` -> ZERO false unseats!
        for step in 0..<55 {
            let cov = (step < 15) ? 0.251 : ((step % 2 == 0) ? 0.228 : 0.217)
            let vis = (cov >= 0.25)
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.80, minimapVisible: true,
                minimapDiff: 0.15, motionEma: 0.50, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.49, l2Norm: 0.0,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.04, bevEgoMaskActiveCells: 0,
                bevL5ContactLocked: false,
                egoCarVisible: vis, egoCarCoverage: cov
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8o P0 #1: Shaded alley egoCov=\(cov) (egoVis=\(vis)) MUST hold physSeatedInCar=true!")
            XCTAssertTrue(truth.physEngineActive, "BEV V3.8o P0 #1: Shaded alley MUST preserve physEngineActive=true!")
        }

        // Negative control A (unprompted owner-yank / zero-pedal car completely gone `egoVis=false, egoCov=0.00 < 0.08`, no `triangle`):
        // BEV V3.8t: Holds through < 2.50s (70 ticks = 2.31s), then cleanly unseats by 2.64s (80 ticks)!
        for step in 1...80 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 0.10, motionEma: 0.30, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0
            ))
            if step <= 70 {
                XCTAssertTrue(truth.physSeatedInCar, "Unprompted running-car absence < 2.50s MUST hold seated during transient canopy/camera dip")
            }
        }
        XCTAssertFalse(truth.physSeatedInCar, "Sustained >= 2.50s unprompted zero-pedal (`!egoCarVisible && egoCov < 0.08`) MUST cleanly unseat!")
        XCTAssertFalse(truth.physEngineActive)

        // Negative control B: Re-latch running car, then verify genuine stationary `protagonistStandingVisible=true`
        // holds at 0.25s (7 ticks) and cleanly unseats at >= 0.35s (12 ticks) EVEN when `egoCov = 0.24`!
        for _ in 0..<18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                minimapDiff: 8.5, motionEma: 11.0, mlEgoSpeed: 0.30,
                flowMagMean: 0.028, r2Norm: 0.50,
                lowerCenterVehFrac: 0.25, bevEgoMaskActiveCells: 240,
                egoCarVisible: true, egoCarCoverage: 0.52
            ))
        }
        XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive)
        for step in 1...13 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.88, minimapVisible: true,
                minimapDiff: 0.10, motionEma: 0.30, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: true,
                egoCarVisible: false, egoCarCoverage: 0.24
            ))
            if step <= 8 {
                XCTAssertTrue(truth.physSeatedInCar, "Standing protagonist debounce < 0.35s MUST ignore brief glitches")
            }
        }
        XCTAssertFalse(truth.physSeatedInCar, "Sustained >= 0.35s stationary standing protagonist MUST unseat even with egoCov=0.24!")
        XCTAssertFalse(truth.physEngineActive)
    }

    /// BEV V3.8p (#2875/#2877 P1): Underwater looking up toward the surface (`pitch=+15°`) with swim OCR
    /// (`"潛水 R1 / 浮上水面 ×"`) OR `minimapGeoWaterMax >= 0.40` MUST report `physInWater == true`,
    /// while dry sunlit overpass/sky-zenith (`pitch=+15°, mgWaterMax=0.0, isWaterSwimOcr=false`) STILL reports `physInWater == false`!
    func testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto() throws {
        // 1. OCR classifier checks for 潛水 / 浮上水面 / 浮出水面
        XCTAssertTrue(V3OCRPromptClassifier.isWaterSwimPrompt(["潛水 R1", "浮上水面 ×"]),
                      "E333 c06 underwater prompt '潛水 R1 / 浮上水面 ×' MUST classify as water swim prompt!")
        XCTAssertTrue(V3OCRPromptClassifier.isWaterSwimPrompt(["浮上水面"]))
        XCTAssertTrue(V3OCRPromptClassifier.isWaterSwimPrompt(["浮出水面"]))
        XCTAssertFalse(V3OCRPromptClassifier.isWaterSwimPrompt(["平息", "警告", "遊客"]))
        XCTAssertFalse(V3OCRPromptClassifier.isWaterSwimPrompt(["出售載具 $2,925", "返回"]))

        let refiner = V3DynamicTruthRefiner()

        // 2. Underwater looking straight up at bright surface (`pitch=+15.0°, skyFrac=0.65, waterFrac=0.02`) + swim OCR
        let underwaterOcrTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: true, waterFrac: 0.02, skyFrac: 0.65,
            depthClearanceCenter: 0.55, bevPitchDeg: 15.0, bevVHorPx: 120.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.0
        ))
        XCTAssertTrue(underwaterOcrTruth.physInWater,
                      "BEV V3.8p P1: Underwater pitch=+15° with '潛水/浮上水面' OCR MUST NEVER be vetoed by skyZenithNotWater!")
        XCTAssertEqual(underwaterOcrTruth.refinedS1, "in_water")

        // Also when raw ML flickers `.onFoot` underwater while swim OCR is visible at pitch=+15°!
        let underwaterOcrOnFootTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, minimapVisible: true,
            isWaterSwimOcr: true, waterFrac: 0.01, skyFrac: 0.68,
            depthClearanceCenter: 0.50, bevPitchDeg: 15.0, bevVHorPx: 120.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.0
        ))
        XCTAssertTrue(underwaterOcrOnFootTruth.physInWater,
                      "Underwater pitch=+15° with swim OCR MUST hold physInWater=true even on s1=.onFoot flicker!")

        // 3. Underwater looking up (`pitch=+15.0°`) corroborated by minimap radar water (`mgWaterMax=0.65 >= 0.40`, no OCR)
        let underwaterRadarTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.02, skyFrac: 0.62,
            depthClearanceCenter: 0.55, bevPitchDeg: 15.0, bevVHorPx: 120.0,
            minimapGeoWaterMax: 0.65, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.20
        ))
        XCTAssertTrue(underwaterRadarTruth.physInWater,
                      "BEV V3.8p P1: Underwater pitch=+15° with minimapGeoWaterMax=0.65 (>=0.40) MUST report physInWater=true!")
        XCTAssertEqual(underwaterRadarTruth.refinedS1, "in_water")

        // Tier-1 classifyPrimaryS1State parity for BOTH swim OCR and mgWaterMax >= 0.40 at pitch=+15°
        var watProbs = Array(repeating: 0.01, count: 13)
        watProbs[5] = 0.88
        let s1SwimOcr = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: watProbs, waterSustainedFrames: 10,
            roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.55, wasInVehicle: false,
            ruleHints: V3RuleHints(minimapVisible: true, isWaterSwimPrompt: true),
            cameraPitchDeg: 15.0, skyFrac: 0.65, waterFrac: 0.02,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.0
        )
        XCTAssertEqual(s1SwimOcr, .inWater)

        let s1RadarWater = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: watProbs, waterSustainedFrames: 10,
            roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.55, wasInVehicle: false,
            ruleHints: V3RuleHints(minimapVisible: true, isWaterSwimPrompt: false),
            cameraPitchDeg: 15.0, skyFrac: 0.65, waterFrac: 0.02,
            minimapGeoWaterMax: 0.65, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.15
        )
        XCTAssertEqual(s1RadarWater, .inWater)

        // 4. Negative control: Dry sunlit concrete / overpass looking up at sky (`pitch=+15°, mgWaterMax=0.0, isWaterSwimOcr=false`)
        let dryOverpassTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.02, skyFrac: 0.75,
            depthClearanceCenter: 0.55, bevPitchDeg: 15.0, bevVHorPx: 122.0,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.85, minimapGeoLandConf: 0.90
        ))
        XCTAssertFalse(dryOverpassTruth.physInWater,
                       "Dry sunlit overpass pitch=+15° (mgWaterMax=0, no swim OCR) MUST STILL veto physInWater=false!")
        XCTAssertEqual(dryOverpassTruth.refinedS1, "on_foot")

        let s1DryOverpass = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: watProbs, waterSustainedFrames: 10,
            roadFrac: 0.02, vehFrac: 0.01, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.55, wasInVehicle: false,
            ruleHints: V3RuleHints(minimapVisible: true, isWaterSwimPrompt: false),
            cameraPitchDeg: 15.0, skyFrac: 0.75, waterFrac: 0.02,
            minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.85, minimapGeoLandConf: 0.90
        )
        XCTAssertEqual(s1DryOverpass, .onFoot, "Dry overpass pitch=+15° MUST remain .onFoot (0 false water!)")
    }

    /// BEV V3.8q (#2893): Verbatim E334 P0 #1 (Close-Wall `vHorPx < -50` Fake `-59°` Nadir Veto),
    /// P0 #2 (Phantom Loading-Dock `aspectRatio > 3.0` / Wall-Sliver Rejection & Box-Truck Tightening),
    /// and P1 #4 (Fresh `s1=in_vehicle` Entry Guard on `egoMask=0, egoCov=0.042..0.239`)!
    func testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard() throws {
        // --- 1. P0 #1: V3DynamicTruthRefiner close-wall fake `-59°` nadir veto (`E334 c02 / d7b`) ---
        let refiner = V3DynamicTruthRefiner()
        // Seed normal eye-level horizon (`bevPitch = -2.0°, bevVHor = 58`)
        for _ in 0..<10 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, skyFrac: 0.15,
                depthClearanceCenter: 0.75, corridorDepthCenter: 0.70,
                rawCamPitchEstDeg: -2.0, bevPitchDeg: -2.0, bevVHorPx: 58.0,
                bevBestFwdClearM: 7.5
            ))
        }
        // Verbatim E334 c02 / d7b close concrete wall/pillar collapse (`cd4=0.05, bestClear=0.50, vHor=-299.1, bevPitch=-58.2`)
        var wallTruth = V3DynamicTruth.empty
        for _ in 0..<30 {
            wallTruth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, skyFrac: 0.02,
                depthClearanceCenter: 0.12, corridorDepthCenter: 0.05,
                rawCamPitchEstDeg: -45.0, bevPitchDeg: -58.2, bevVHorPx: -299.1,
                bevBestFwdClearM: 0.50
            ))
            XCTAssertGreaterThanOrEqual(wallTruth.physPitchDeg, -12.0,
                                        "BEV V3.8q P0 #1: Close-wall fake -58.2° nadir MUST be vetoed (got \(wallTruth.physPitchDeg))!")
            XCTAssertLessThanOrEqual(wallTruth.physPitchDeg, 8.0)
            XCTAssertTrue(wallTruth.physCameraHorizonOk,
                          "Close-wall eye-level horizon MUST stay physCameraHorizonOk=true (0 sky-pitch lock!)")
        }
        XCTAssertGreaterThan(wallTruth.physPitchDeg, -1.0,
                             "Sustained close-wall occlusion MUST smoothly decay lastValidPitchDeg toward 0° (got \(wallTruth.physPitchDeg))")

        // Positive control: Genuine open-floor top-down view (`cd4=0.65, clearC=0.60, bestClear=6.5, bevPitch=-45°, vHor=-160`) MUST be preserved!
        let floorTruth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, skyFrac: 0.0,
            depthClearanceCenter: 0.60, corridorDepthCenter: 0.65,
            rawCamPitchEstDeg: -45.0, bevPitchDeg: -45.0, bevVHorPx: -160.0,
            bevBestFwdClearM: 6.5
        ))
        XCTAssertLessThanOrEqual(floorTruth.physPitchDeg, -40.0,
                                 "Genuine open-floor top-down pitch (-45°) MUST NOT be suppressed by close-wall veto!")
        XCTAssertFalse(floorTruth.physCameraHorizonOk)

        // Live Metal V3MetalBEVOccupancySensor close-wall fake-nadir veto vs genuine R-stick open-road top-down!
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let depWall = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let semWall = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        let hmZero = try MLMultiArray(shape: [1, 2, 36, 64], dataType: .float16)
        let whZero = try MLMultiArray(shape: [1, 2, 36, 64], dataType: .float16)
        for y in 0..<144 {
            for x in 0..<256 {
                depWall[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.88)) // very close concrete wall dead ahead!
                for c in 0..<8 {
                    semWall[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 4 ? 5.0 : -3.0)) // cls 4 = Building/Wall
                }
            }
        }
        var wallSnap = V3BEV25cmSnapshot.empty
        for i in 0..<18 {
            wallSnap = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmZero, detWhArr: whZero,
                camPitchNorm: 0.90, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 1.0 + Double(i) * 0.05,
                lxNorm: 0.0, lyNorm: 0.0, rxNorm: 0.0, ryNorm: 0.0,
                camPitchEstDeg: -52.0, topdownProb: 0.88,
                isOnFoot: true, inVehicle: false
            )
        }
        XCTAssertGreaterThanOrEqual(wallSnap.pitchDeg, -12.0,
                                    "BEV V3.8q P0 #1: Metal BEV facing close wall (ry=0) MUST veto fake -52°..-59° nadir (got \(wallSnap.pitchDeg))!")
        XCTAssertLessThanOrEqual(wallSnap.pitchDeg, 8.0)
        XCTAssertGreaterThanOrEqual(wallSnap.vHorPx, 10.0,
                                    "Metal BEV close-wall veto MUST recover vHorPx out of <-50 collapse (got \(wallSnap.vHorPx))")
        XCTAssertFalse(wallSnap.topDownActive, "Close eye-level wall MUST NOT assert topDownActive=true!")

        // --- 2. P0 #2: Phantom loading-dock strip (`ar > 3.0`), wall/bottom slivers & E334 c01 box truck ---
        var tracker = V3TrafficTracker()
        let depTr = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let semTr = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        for y in 0..<144 {
            for x in 0..<256 {
                depTr[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.20))
                for c in 0..<8 {
                    semTr[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 2 ? 4.0 : -3.0))
                }
            }
        }
        func paintVehicleRect(_ x0: Double, _ y0: Double, _ x1: Double, _ y1: Double, nearness: Float) {
            let ix0 = max(0, Int(x0 * 256.0)), ix1 = min(255, Int(x1 * 256.0))
            let iy0 = max(0, Int(y0 * 144.0)), iy1 = min(143, Int(y1 * 144.0))
            for y in iy0...iy1 {
                for x in ix0...ix1 {
                    depTr[[0, 0, y, x] as [NSNumber]] = NSNumber(value: nearness)
                    for c in 0..<8 {
                        semTr[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 3 ? 5.0 : -3.0))
                    }
                }
            }
        }
        // (a) Phantom loading-dock corrugated horizontal strip: w=0.22, h=0.05 -> ar = 7.82 > 3.0!
        paintVehicleRect(0.05, 0.58, 0.27, 0.63, nearness: 0.90)
        // (b) Phantom narrow vertical door-jamb sliver: w=0.05, h=0.22, area~0.011 -> ar = 0.40 < 0.55!
        paintVehicleRect(0.32, 0.50, 0.37, 0.72, nearness: 0.95)
        // (c) Phantom bottom-edge corner sliver: topY=0.78, h=0.14, w=0.09, dist=0.031, area~0.012!
        paintVehicleRect(0.42, 0.78, 0.51, 0.92, nearness: 0.97)
        // (d) Verbatim E334 c01 tall white Hardy Removals box truck: w=0.28, h=0.33, topY=0.20, dist=0.66 (nearness=0.34), area~0.092!
        paintVehicleRect(0.46, 0.20, 0.74, 0.53, nearness: 0.34)
        // (e) Genuine parked street sedan: w=0.18, h=0.14, topY=0.48, dist=0.38 (nearness=0.62), area~0.025, ar~2.29!
        paintVehicleRect(0.79, 0.48, 0.97, 0.62, nearness: 0.62)

        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)
        let trSnap = tracker.update(
            depthArr: depTr, semArr: semTr, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.0, maskEgoVehicle: false, pixelBuffer: nil
        )
        // Only the box truck + real sedan should survive; all 3 phantom strips/slivers MUST be dropped!
        XCTAssertEqual(trSnap.cars.count, 2,
                       "BEV V3.8q P0 #2: All 3 phantom strips/slivers (ar>3.0, vertical sliver, bottom corner) MUST be rejected, leaving only box truck + sedan (got \(trSnap.cars))!")
        XCTAssertTrue(trSnap.cars.allSatisfy { $0.aspectRatio <= 3.0 },
                      "No car blob with aspectRatio > 3.0 may be published in traffic.cars!")
        let boxTruck = try XCTUnwrap(trSnap.cars.first { $0.cx < 0.45 })
        let realSedan = try XCTUnwrap(trSnap.cars.first { $0.cx >= 0.45 })
        XCTAssertTrue(boxTruck.isOversizedCommercial && !boxTruck.isSedanCandidate,
                      "BEV V3.8q P0 #2: Verbatim E334 c01 white box truck (h~0.23, topY~0.36, dist~0.60) MUST be isOversizedCommercial=true & isSedanCandidate=false (got \(boxTruck))!")
        XCTAssertTrue(realSedan.isSedanCandidate && !realSedan.isOversizedCommercial,
                      "Real street sedan MUST remain isSedanCandidate=true (got \(realSedan))!")
        XCTAssertTrue(trSnap.parkedCarTarget.present && trSnap.parkedCarTarget.isSedanCandidate)
        XCTAssertGreaterThan(trSnap.parkedCarTarget.cx, 0.45,
                             "parkedCarTarget MUST lock onto the genuine street sedan and skip strips & box truck!")

        // Direct V3CarBlobSnapshot.init parity on verbatim E334 c01 Hardy Removals box truck vs street sedan
        let c01Snap = V3CarBlobSnapshot(cx: 0.39, cy: 0.36, w: 0.445, h: 0.292, dist: 0.719, area: 0.0713, topY: 0.222)
        XCTAssertTrue(c01Snap.isOversizedCommercial && !c01Snap.isSedanCandidate)
        let sedanSnap = V3CarBlobSnapshot(cx: 0.50, cy: 0.55, w: 0.18, h: 0.14, dist: 0.38, area: 0.025, topY: 0.48)
        XCTAssertTrue(sedanSnap.isSedanCandidate && !sedanSnap.isOversizedCommercial)

        // --- 3. P1 #4: Verbatim E334 c03 false fresh `s1=in_vehicle` entry guard (`egoMask=0, egoCov=0.042..0.239`) ---
        refiner.reset()
        let e334AlcoveFrames: [(Double, Double, Double)] = [
            // (egoCov, lcVeh, nearVehA) from verbatim `/tmp/e334_diag/repro_e334_false_inveh_alcove.json`
            (0.042, 0.065, 0.0077), (0.042, 0.065, 0.0077), (0.095, 0.098, 0.0206), (0.095, 0.098, 0.0206),
            (0.113, 0.102, 0.0264), (0.113, 0.102, 0.0264), (0.031, 0.083, 0.0154), (0.031, 0.083, 0.0154),
            (0.039, 0.080, 0.0133), (0.039, 0.080, 0.0133), (0.094, 0.104, 0.0153), (0.096, 0.104, 0.0152),
            (0.144, 0.097, 0.0067), (0.144, 0.097, 0.0067), (0.206, 0.124, 0.0175), (0.206, 0.124, 0.0175),
            (0.204, 0.099, 0.0111), (0.204, 0.101, 0.0114), (0.216, 0.114, 0.0202), (0.216, 0.114, 0.0202),
            (0.239, 0.113, 0.0142), (0.236, 0.114, 0.0141), (0.234, 0.110, 0.0157), (0.084, 0.100, 0.0333),
            (0.084, 0.100, 0.0333)
        ]
        for (idx, (cov, lcV, nearA)) in e334AlcoveFrames.enumerated() {
            let t = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                lowerCenterVehFrac: lcV, nearestVehArea: nearA,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: cov
            ))
            XCTAssertFalse(t.physSeatedInCar,
                           "BEV V3.8q P1 #4: E334 c03 alcove row \(idx) (egoVis=false, egoMask=0, egoCov=\(cov), nearA=\(nearA)) MUST NOT enter physSeatedInCar=true!")
            XCTAssertEqual(t.refinedS1, "on_foot")
        }

        // Positive control A: Real fresh boarding with `egoCarVisible=true, egoCarCoverage=0.36` -> immediate entry!
        let realBoardVis = refiner.update(.init(
            dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
            lowerCenterVehFrac: 0.14, nearestVehArea: 0.04,
            bevEgoMaskActiveCells: 0,
            egoCarVisible: true, egoCarCoverage: 0.36
        ))
        XCTAssertTrue(realBoardVis.physSeatedInCar, "Real fresh boarding (egoCarVisible=true, egoCov=0.36) MUST enter physSeatedInCar=true!")
        XCTAssertEqual(realBoardVis.refinedS1, "in_vehicle")

        // Positive control B: Real fresh dark-convertible boarding (`egoVis=false, egoMask=0, nearVehA=0.16`)
        // stays false for <0.35s (8 ticks), then enters cleanly once sustained >= 0.35s (12 ticks)!
        refiner.reset()
        var darkConv = V3DynamicTruth.empty
        for step in 1...12 {
            darkConv = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                lowerCenterVehFrac: 0.10, nearestVehArea: 0.16,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: 0.12
            ))
            if step <= 8 {
                XCTAssertFalse(darkConv.physSeatedInCar, "Sustained nearVehA>=0.12 fresh entry MUST debounce < 0.35s!")
            }
        }
        XCTAssertTrue(darkConv.physSeatedInCar, "Sustained >= 0.35s s1=inVehicle with nearVehA=0.16 MUST enter physSeatedInCar=true!")
        XCTAssertEqual(darkConv.refinedS1, "in_vehicle")
    }

    /// BEV V3.8r (#2916): Verbatim E336 P0 #1 (Perspective- & Aspect-Ratio-Aware `isOversizedCommercial` Preserving Close
    /// Luxury SUVs/Sedans While Catching Towering/Boxy Trucks) & P1 #2 (2-Star Flashing Blue Wanted-Minimap Dry-Tarmac Water Veto)!
    func testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto() throws {
        // --- 1. P0 #1: Verbatim E336 sellable SUVs / sedans MUST be isOversizedCommercial == false && isSedanCandidate == true ---
        // (a) c02 White Cadillac Escalade close at door (`dist=0.094, h=0.556, w=0.797, ar=2.55, topY=0.292`) & mid approach
        let c02EscaladeClose = V3CarBlobSnapshot(cx: -0.04, cy: 0.57, w: 0.797, h: 0.556, dist: 0.094, area: 0.3037, topY: 0.292)
        XCTAssertFalse(c02EscaladeClose.isOversizedCommercial, "BEV V3.8r P0 #1: Close White Escalade MUST NOT be oversized!")
        XCTAssertTrue(c02EscaladeClose.isSedanCandidate)

        let c02EscaladeMid = V3CarBlobSnapshot(cx: -0.04, cy: 0.43, w: 0.508, h: 0.417, dist: 0.469, area: 0.1258, topY: 0.208)
        XCTAssertFalse(c02EscaladeMid.isOversizedCommercial, "Mid-approach White Escalade (ar=2.17) MUST NOT be oversized!")
        XCTAssertTrue(c02EscaladeMid.isSedanCandidate)

        // (b) c03 Black Luxury SUV close (`dist=0.094, h=0.625, w=0.703, ar=2.00, topY=0.319`)
        let c03BlackSuv = V3CarBlobSnapshot(cx: 0.0, cy: 0.63, w: 0.703, h: 0.625, dist: 0.094, area: 0.2297, topY: 0.319)
        XCTAssertFalse(c03BlackSuv.isOversizedCommercial, "BEV V3.8r P0 #1: Close Black Luxury SUV MUST NOT be oversized!")
        XCTAssertTrue(c03BlackSuv.isSedanCandidate)

        // (c) c03 Mercedes G-Wagon (`dist=0.219, h=0.583, w=0.758, ar=2.31, topY=0.236`)
        let c03GWagon = V3CarBlobSnapshot(cx: -0.02, cy: 0.53, w: 0.758, h: 0.583, dist: 0.219, area: 0.2258, topY: 0.236)
        XCTAssertFalse(c03GWagon.isOversizedCommercial, "BEV V3.8r P0 #1: Close Mercedes G-Wagon MUST NOT be oversized!")
        XCTAssertTrue(c03GWagon.isSedanCandidate)

        // (d) c04 Two merged Black Sedans in rental lot (`dist=0.656, h=0.222, w=0.375, ar=3.00, topY=0.319`)
        let c04MergedSedans = V3CarBlobSnapshot(cx: -0.63, cy: 0.43, w: 0.375, h: 0.222, dist: 0.656, area: 0.0645, topY: 0.319)
        XCTAssertFalse(c04MergedSedans.isOversizedCommercial, "BEV V3.8r P0 #1: Merged wide sedans (ar=3.00, topY=0.319) MUST NOT be oversized!")
        XCTAssertTrue(c04MergedSedans.isSedanCandidate)

        // (e) End-to-end V3TrafficTracker synthetic close Escalade (`x:0.10..0.88, y:0.29..0.83, nearness=0.90`) -> parkedCarTarget locks cleanly!
        var tracker = V3TrafficTracker()
        let depEsc = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let semEsc = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        for y in 0..<144 {
            for x in 0..<256 {
                let inEsc = (x >= 26 && x <= 224 && y >= 42 && y <= 120)
                depEsc[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(inEsc ? 0.90 : 0.20))
                for c in 0..<8 {
                    semEsc[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float((inEsc ? (c == 3) : (c == 2)) ? 5.0 : -3.0))
                }
            }
        }
        let escSnap = tracker.update(
            depthArr: depEsc, semArr: semEsc,
            poleProx9: Array(repeating: 0.0, count: 9),
            corridorDepth9: Array(repeating: 0.85, count: 9),
            corridorRoad9: Array(repeating: 0.70, count: 9),
            nowTs: 1.0, maskEgoVehicle: false, pixelBuffer: nil
        )
        let trackedEsc = try XCTUnwrap(escSnap.cars.first)
        XCTAssertFalse(trackedEsc.isOversizedCommercial, "V3TrafficTracker close Escalade MUST NOT be flagged oversized (got \(trackedEsc))!")
        XCTAssertTrue(trackedEsc.isSedanCandidate && escSnap.parkedCarTarget.present)

        // Negative controls (Iron Law #1): Real commercial box trucks MUST STILL be isOversizedCommercial == true!
        // (1) E334 c01 Hardy Removals far broadside box truck (`dist=0.656, h=0.347, topY=0.181, area=0.0981, ar=2.72`)
        let hardyBroadside = V3CarBlobSnapshot(cx: 0.39, cy: 0.35, w: 0.531, h: 0.347, dist: 0.656, area: 0.0981, topY: 0.181)
        XCTAssertTrue(hardyBroadside.isOversizedCommercial && !hardyBroadside.isSedanCandidate,
                      "E334 c01 Hardy Removals broadside box truck MUST remain isOversizedCommercial=true!")
        // (2) E334 EV1 close towering box truck touching top edge (`dist=0.10, topY=0.04, h=0.82`)
        let closeTowerTruck = V3CarBlobSnapshot(cx: -0.25, cy: 0.45, w: 0.62, h: 0.82, dist: 0.10, area: 0.42, topY: 0.04)
        XCTAssertTrue(closeTowerTruck.isOversizedCommercial && !closeTowerTruck.isSedanCandidate,
                      "Close towering box truck touching top edge (topY=0.04, h=0.82) MUST remain isOversizedCommercial=true!")
        // (3) Close narrow boxy truck rear (`dist=0.15, topY=0.26, h=0.36, w=0.19, ar=0.94`)
        let closeBoxyRear = V3CarBlobSnapshot(cx: -0.60, cy: 0.44, w: 0.19, h: 0.36, dist: 0.15, area: 0.068, topY: 0.26)
        XCTAssertTrue(closeBoxyRear.isOversizedCommercial && !closeBoxyRear.isSedanCandidate,
                      "Close narrow boxy truck rear (ar=0.94, h=0.36, topY=0.26) MUST remain isOversizedCommercial=true!")

        // --- 2. P1 #2: Verbatim E336 c07 dry airport 2-star flashing blue wanted-minimap water veto ---
        let refiner = V3DynamicTruthRefiner()
        // Dry airport tarmac running (`rdA=0.93..1.00, wf=0, bw=0`) for 10 frames (~0.33s)
        for _ in 0..<10 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, minimapVisible: true,
                waterFrac: 0.0, skyFrac: 0.25, depthClearanceCenter: 0.80,
                bevPitchDeg: -2.0, bevVHorPx: 58.0,
                minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 0.95, minimapGeoLandConf: 0.99,
                bevWaterCells: 0,
                minimapGeoWaterAhead: 0.0, minimapGeoWaterLeft: 0.0, minimapGeoWaterRight: 0.0
            ))
        }
        // 34 frames (~1.12s) of 2-star flashing blue wanted minimap (`wA=wL=wR=1.00, rdA=0.00, wf=0.000..0.002, bevWaterCells=0`, raw ML `s1=.inWater`)
        for step in 0..<34 {
            let wf = (step % 5 == 0) ? 0.002 : 0.0
            let truth = refiner.update(.init(
                dtSec: 0.033, s1State: .inWater, minimapVisible: true,
                isWaterSwimOcr: false, waterFrac: wf, skyFrac: 0.25, depthClearanceCenter: 0.80,
                bevPitchDeg: -2.0, bevVHorPx: 58.0,
                minimapGeoWaterMax: 1.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.58,
                bevWaterCells: 0,
                minimapGeoWaterAhead: 1.0, minimapGeoWaterLeft: 1.0, minimapGeoWaterRight: 1.0
            ))
            XCTAssertFalse(truth.physInWater,
                           "BEV V3.8r P1 #2: E336 c07 dry tarmac 2-star wanted flash frame \(step) MUST veto physInWater=false!")
            XCTAssertEqual(truth.refinedS1, "on_foot")
        }

        // Also veto even on a fresh refiner with NO prior road history when all-3 minimap sectors flash 1.00 (`wf=0, bw=0`)!
        let freshFlashRefiner = V3DynamicTruthRefiner()
        let coldFlash = freshFlashRefiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.001, skyFrac: 0.20, depthClearanceCenter: 0.78,
            bevPitchDeg: -1.0, bevVHorPx: 58.0,
            minimapGeoWaterMax: 1.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.45,
            bevWaterCells: 0,
            minimapGeoWaterAhead: 1.0, minimapGeoWaterLeft: 1.0, minimapGeoWaterRight: 1.0
        ))
        XCTAssertFalse(coldFlash.physInWater, "Cold all-1.0 blue wanted-minimap flash with wf=0.001 & bw=0 MUST veto physInWater!")

        // Tier-1 classifyPrimaryS1State parity on 2-star wanted flash!
        var watProbs = Array(repeating: 0.01, count: 13)
        watProbs[5] = 0.88
        let s1WantedFlash = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: watProbs, waterSustainedFrames: 12,
            roadFrac: 0.02, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.80, wasInVehicle: false,
            ruleHints: V3RuleHints(minimapVisible: true, isWaterSwimPrompt: false),
            cameraPitchDeg: -2.0, skyFrac: 0.25, waterFrac: 0.0,
            minimapGeoWaterMax: 1.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.58,
            minimapGeoWaterAllFull: true, recentDryRoadOnTarmac: true, bevWaterCells: 0
        )
        XCTAssertEqual(s1WantedFlash, .onFoot, "Tier-1 classifyPrimaryS1State MUST veto 2-star wanted flash to .onFoot!")

        // Positive controls: Real ocean swimming & underwater MUST STILL return physInWater == true!
        // (a) Visible water (`waterFrac = 0.35`, even if all-1.0 ocean minimap!)
        let realOcean = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.35, skyFrac: 0.25, depthClearanceCenter: 0.78,
            bevPitchDeg: -3.0, bevVHorPx: 58.0,
            minimapGeoWaterMax: 1.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.0,
            bevWaterCells: 180,
            minimapGeoWaterAhead: 1.0, minimapGeoWaterLeft: 1.0, minimapGeoWaterRight: 1.0
        ))
        XCTAssertTrue(realOcean.physInWater, "Real open-ocean swim (`waterFrac=0.35, bevWaterCells=180`) MUST stay physInWater=true!")
        XCTAssertEqual(realOcean.refinedS1, "in_water")

        // (b) E333 underwater looking up (`wf=0.01, bevWaterCells=0`) with swim OCR (`潛水/浮上水面`)!
        let realUnderwaterOcr = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: true, waterFrac: 0.01, skyFrac: 0.65, depthClearanceCenter: 0.60,
            bevPitchDeg: 15.0, bevVHorPx: 120.0,
            minimapGeoWaterMax: 1.0, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.0,
            bevWaterCells: 0,
            minimapGeoWaterAhead: 1.0, minimapGeoWaterLeft: 1.0, minimapGeoWaterRight: 1.0
        ))
        XCTAssertTrue(realUnderwaterOcr.physInWater, "E333 underwater with swim OCR MUST stay physInWater=true!")

        // (c) Non-flashing canal/night water (`mgWaterMax=0.65`, NOT all-1.0, NOT right after dry road)!
        let nightCanal = V3DynamicTruthRefiner().update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.20, depthClearanceCenter: 0.72,
            bevPitchDeg: -2.0, bevVHorPx: 58.0,
            minimapGeoWaterMax: 0.65, minimapGeoRoadAhead: 0.0, minimapGeoLandConf: 0.20,
            bevWaterCells: 0,
            minimapGeoWaterAhead: 0.65, minimapGeoWaterLeft: 0.50, minimapGeoWaterRight: 0.40
        ))
        XCTAssertTrue(nightCanal.physInWater, "Night canal swimming (`mgWaterMax=0.65`, non-flashing) MUST stay physInWater=true!")
    }

    /// BEV V3.8s (#2932): Verbatim E337 P0 #1 (Seated Engine-Off Car Recognition via High-Coverage Stationary Ego Car
    /// & Seated-Only `換座位` OCR) + Standing/Door-Prompt/Walking Negative Safety Guards + P2 #2 (`mgWatMax <= 0.05` Dry-Road Glitch)!
    func testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold() throws {
        // --- 1. P0 #1B: V3OCRPromptClassifier.isSeatedVehiclePrompt positive & negative controls ---
        XCTAssertTrue(V3OCRPromptClassifier.isSeatedVehiclePrompt(["換座位"]))
        XCTAssertTrue(V3OCRPromptClassifier.isSeatedVehiclePrompt(["切換", "切换座位"]))
        XCTAssertTrue(V3OCRPromptClassifier.isSeatedVehiclePrompt(["Press Left to Switch Seat"]))
        XCTAssertFalse(V3OCRPromptClassifier.isSeatedVehiclePrompt(["△ 複製鑰匙", "□ 破窗"]),
                       "Exterior door prompt MUST NOT classify as seated vehicle prompt!")
        XCTAssertFalse(V3OCRPromptClassifier.isSeatedVehiclePrompt(["出售載具 $3,500", "返回"]))
        XCTAssertFalse(V3OCRPromptClassifier.isSeatedVehiclePrompt(["平息", "警告", "遊客"]))
        XCTAssertFalse(V3OCRPromptClassifier.isSeatedVehiclePrompt([]))
        XCTAssertTrue(V3OCRPromptClassifier.hasLockedDoorPrompt(["△ 撬鎖", "□ 破窗"]))
        XCTAssertTrue(V3OCRPromptClassifier.hasLockedDoorPrompt(["解鎖車門"]))

        let refiner = V3DynamicTruthRefiner()

        // --- 2. P0 #1A: Verbatim E337 c05/c06 seated engine-off white pickup (`egoVis=true, egoCov=0.74, vf=0.155, mot=0.01, mm=0.10, protag=false, s1=.onFoot`) ---
        // Must stay on_foot before 0.80s (20 ticks = 0.66s), then promote cleanly at >= 0.80s (26 ticks = 0.858s) and HOLD across ticks!
        var truth = V3DynamicTruth.empty
        for step in 1...40 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 0.10, motionEma: 0.02, mlEgoSpeed: 0.0,
                flowMagMean: 0.0020, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.740,
                isSeatedVehicleOcr: false, isDoorExteriorPrompt: false,
                vehFrac: 0.155
            ))
            if step <= 20 {
                XCTAssertFalse(truth.physSeatedInCar, "Must debounce < 0.80s before promoting engine-off car (tick \(step))!")
            }
            if step >= 26 {
                XCTAssertTrue(truth.physSeatedInCar,
                              "BEV V3.8s P0 #1A: Verbatim E337 c05/c06 stationary egoCov=0.74 vf=0.155 >= 0.80s MUST promote & hold physSeatedInCar=true (tick \(step))!")
                XCTAssertEqual(truth.refinedS1, "in_vehicle")
            }
        }

        // BEV V3.8s R2 (#2937): Camera orbit / `(R)` ignition sway after promotion (`mot=12.23, egoVis=true, egoCov=0.49`)
        // MUST HOLD `physSeatedInCar == true` (NEVER drop after 0.45s like E337 c06 f=336 or SELL5 f=280)!
        for step in 1...45 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 1.40, motionEma: 12.23, mlEgoSpeed: 0.0,
                flowMagMean: 0.012, r2Norm: 0.0, l2Norm: 0.0, rxNorm: 0.45,
                protagonistStandingVisible: false,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.49,
                isSeatedVehicleOcr: false, isDoorExteriorPrompt: false
            ))
            XCTAssertTrue(truth.physSeatedInCar,
                          "BEV V3.8s R2: Engine-off camera sway (`mot=12.23, egoCov=0.49`) MUST hold physSeatedInCar=true (tick \(step))!")
            XCTAssertEqual(truth.refinedS1, "in_vehicle")
        }

        // R2: Walking away on foot (`flowCorrob && |ly|>=0.25 && r2=0 && l2=0`) MUST cleanly unseat within ~0.55s even if egoCov=0.45!
        for _ in 0..<18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.88, minimapVisible: true,
                minimapDiff: 1.80, motionEma: 5.5, mlEgoSpeed: 0.0,
                flowMagMean: 0.025, r2Norm: 0.0, l2Norm: 0.0, lyNorm: -0.85,
                protagonistStandingVisible: false,
                egoCarVisible: true, egoCarCoverage: 0.45
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "BEV V3.8s R2: Walking away on foot (`ly=-0.85, flowCorrob=true`) MUST cleanly unseat!")
        XCTAssertEqual(truth.refinedS1, "on_foot")

        // Genuine exit (protagonistStandingVisible=true) MUST immediately unseat!
        for _ in 0..<28 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 0.08, motionEma: 0.02, flowMagMean: 0.002,
                protagonistStandingVisible: false, egoCarVisible: true, egoCarCoverage: 0.74,
                vehFrac: 0.155
            ))
        }
        truth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
            minimapDiff: 0.10, motionEma: 0.10, flowMagMean: 0.002,
            protagonistStandingVisible: true,
            egoCarVisible: true, egoCarCoverage: 0.72
        ))
        XCTAssertFalse(truth.physSeatedInCar, "Standing protagonist visible MUST immediately clear seated engine-off promotion!")
        XCTAssertEqual(truth.refinedS1, "on_foot")

        // --- 3. P0 #1B: Verbatim E337 c07/c08 blue van passenger seat (`換座位` OCR -> 5.0s topDownActive grace!) ---
        refiner.reset()
        let seatedOcr = V3OCRPromptClassifier.isSeatedVehiclePrompt(["換座位"])
        XCTAssertTrue(seatedOcr)
        let vanSeated = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.82, minimapVisible: true,
            minimapDiff: 0.20, motionEma: 0.30, flowMagMean: 0.002,
            protagonistStandingVisible: false,
            egoCarVisible: false, egoCarCoverage: 0.0,
            isSeatedVehicleOcr: seatedOcr, isDoorExteriorPrompt: false
        ))
        XCTAssertTrue(vanSeated.physSeatedInCar,
                      "BEV V3.8s P0 #1B: Live '換座位' OCR MUST immediately promote physSeatedInCar=true even when topDownActive hides egoCarCoverage!")
        XCTAssertEqual(vanSeated.refinedS1, "in_vehicle")

        // R2 (#2937): After `換座位` vanishes on `dpad_left` under `topDownActive` (`egoVis=false, egoCov=0.0`),
        // `seatedOcrGraceSec = 5.0s` MUST hold `physSeatedInCar == true` for >= 4.0s (120 ticks) so slide + (R) ignition finish,
        // and then cleanly unseat once grace expires (> 5.6s)!
        var vanHold = vanSeated
        for step in 1...175 {
            vanHold = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.82, minimapVisible: true,
                minimapDiff: 0.20, motionEma: 0.30, flowMagMean: 0.002,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isSeatedVehicleOcr: false, isDoorExteriorPrompt: false
            ))
            if step <= 145 {
                XCTAssertTrue(vanHold.physSeatedInCar,
                              "BEV V3.8s R2: Post-'換座位' topDownActive grace MUST hold physSeatedInCar=true through slide + (R) ignition (tick \(step))!")
            }
        }
        XCTAssertFalse(vanHold.physSeatedInCar, "Post-'換座位' 5.0s grace MUST cleanly expire if still egoCov=0 & s1=on_foot after 5.7s!")

        // --- 4. CRITICAL NEGATIVE SAFETY GUARDS (standing next to door / door prompt / walking past close SUV) ---
        // (a) Standing next to car door (`protagonistStandingVisible=true`, `egoCov=0.78`) x 1.5s -> 0 promotions!
        refiner.reset()
        for _ in 0..<45 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 0.05, motionEma: 0.05, flowMagMean: 0.001,
                protagonistStandingVisible: true,
                egoCarVisible: true, egoCarCoverage: 0.78
            ))
            XCTAssertFalse(truth.physSeatedInCar, "Standing protagonist beside car door MUST NEVER falsely promote to physSeatedInCar!")
        }

        // (b) Exterior door prompt (`複製鑰匙`/`勾門鎖`/`破窗`, `isDoorExteriorPrompt=true`, `egoCov=0.78`) x 1.5s -> 0 promotions!
        refiner.reset()
        for _ in 0..<45 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 0.05, motionEma: 0.05, flowMagMean: 0.001,
                protagonistStandingVisible: false,
                egoCarVisible: true, egoCarCoverage: 0.78,
                isDoorExteriorPrompt: true
            ))
            XCTAssertFalse(truth.physSeatedInCar, "Exterior door prompt (複製鑰匙/勾門鎖/破窗) MUST block seated promotion!")
        }

        // (c) Verbatim E336 EV3 G-Wagon walkaway (`egoCov=0.929`, walking `mot=15.27, mm=5.54`) x 1.5s -> 0 promotions!
        refiner.reset()
        for _ in 0..<45 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.88, minimapVisible: true,
                minimapDiff: 5.54, motionEma: 15.27, flowMagMean: 0.0059,
                protagonistStandingVisible: false,
                egoCarVisible: true, egoCarCoverage: 0.929
            ))
            XCTAssertFalse(truth.physSeatedInCar, "Walking past close SUV (E336 EV3 mot=15.27, mm=5.54) MUST NEVER falsely promote to physSeatedInCar!")
        }

        // --- 5. P2 #2: Verbatim E337 c05 dry-road `waterLeft=0.036` 6-frame micro-glitch veto (`mgWatMax <= 0.05`) ---
        refiner.reset()
        // Dry road first (`roadAhead=1.0, waterMax=0.0`)
        for _ in 0..<6 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, minimapVisible: true,
                waterFrac: 0.0, skyFrac: 0.20, depthClearanceCenter: 0.80,
                bevPitchDeg: -2.0, bevVHorPx: 58.0,
                minimapGeoWaterMax: 0.0, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.98,
                bevWaterCells: 0
            ))
        }
        // Verbatim E337 c05 glitch: `roadAhead=1.0, waterLeft=0.036 (<= 0.05), waterFrac=0.0, bevWaterCells=0, s1=.inWater`
        for _ in 0..<6 {
            let dryGlitch = refiner.update(.init(
                dtSec: 0.033, s1State: .inWater, minimapVisible: true,
                isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.20, depthClearanceCenter: 0.80,
                bevPitchDeg: -2.0, bevVHorPx: 58.0,
                minimapGeoWaterMax: 0.036, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.96,
                bevWaterCells: 0,
                minimapGeoWaterAhead: 0.0, minimapGeoWaterLeft: 0.036, minimapGeoWaterRight: 0.0
            ))
            XCTAssertFalse(dryGlitch.physInWater,
                           "BEV V3.8s P2 #2: E337 c05 dry-road waterLeft=0.036 (<= 0.05) MUST veto physInWater=false!")
            XCTAssertEqual(dryGlitch.refinedS1, "on_foot")
        }
        // Tier-1 classifyPrimaryS1State parity on dry-road `waterLeft=0.036`
        var watProbs = Array(repeating: 0.01, count: 13)
        watProbs[5] = 0.85
        let s1DryGlitch = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: watProbs, waterSustainedFrames: 10,
            roadFrac: 0.02, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.80, wasInVehicle: false,
            ruleHints: V3RuleHints(minimapVisible: true, isWaterSwimPrompt: false),
            cameraPitchDeg: -2.0, skyFrac: 0.20, waterFrac: 0.0,
            minimapGeoWaterMax: 0.036, minimapGeoRoadAhead: 1.0, minimapGeoLandConf: 0.96,
            minimapGeoWaterAllFull: false, recentDryRoadOnTarmac: true, bevWaterCells: 0
        )
        XCTAssertEqual(s1DryGlitch, .onFoot)

        // Positive control: E333 EV1 canal seawall (`roadAhead=0.533, waterRight=0.786 > 0.05`) STILL returns `physInWater == true`!
        let canalSeawall = refiner.update(.init(
            dtSec: 0.033, s1State: .inWater, minimapVisible: true,
            isWaterSwimOcr: false, waterFrac: 0.0, skyFrac: 0.20, depthClearanceCenter: 0.72,
            bevPitchDeg: -2.0, bevVHorPx: 58.0,
            minimapGeoWaterMax: 0.786, minimapGeoRoadAhead: 0.533, minimapGeoLandConf: 0.90,
            bevWaterCells: 0,
            minimapGeoWaterAhead: 0.433, minimapGeoWaterLeft: 0.167, minimapGeoWaterRight: 0.786
        ))
        XCTAssertTrue(canalSeawall.physInWater,
                      "E333 EV1 canal seawall (waterRight=0.786 > 0.05) MUST remain physInWater=true!")
    }

    /// BEV V3.8t (#2950 P0 #1): Tree-canopy foliage occlusion of a confirmed running car (`E338 c07`:
    /// green Schafter V12 driving at 15.9 m/s under dense tree leaves -> `egoVis=false, egoCov=0.00,
    /// s1=.onFoot, flowMag=0.0014..0.0020` for `>= 1.55s` while `r2=0.39..0.65`) MUST NEVER drop
    /// `physSeatedInCar` or `physEngineActive`, while ALL genuine exits (`5d` `triangle` bailout even
    /// with `bevL5ContactLocked` / `bevTopDownActive`, standing protagonist `>= 0.35s`, genuine on-foot
    /// walk-away `>= 0.80s`, and unprompted zero-pedal car-gone `>= 2.50s`) MUST still cleanly unseat!
    func testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat() throws {
        let refiner = V3DynamicTruthRefiner()

        func latchRunningCar() -> V3DynamicTruth {
            refiner.reset()
            var t = V3DynamicTruth.empty
            for _ in 0..<20 {
                t = refiner.update(.init(
                    dtSec: 0.033, s1State: .inVehicle, probsOnFoot: 0.05, minimapVisible: true,
                    minimapDiff: 10.5, motionEma: 16.0, mlEgoSpeed: 0.33,
                    flowMagMean: 0.032, r2Norm: 0.53, l2Norm: 0.0,
                    protagonistStandingVisible: false,
                    lowerCenterVehFrac: 0.28, bevEgoMaskActiveCells: 260,
                    egoCarVisible: true, egoCarCoverage: 0.58
                ))
            }
            XCTAssertTrue(t.physSeatedInCar && t.physEngineActive, "Setup MUST latch running car!")
            return t
        }

        // --- 1. Verbatim E338 c07 Tree-Canopy Drive (`r2=0.53->0.39, egoVis=false, egoCov=0.0, s1=.onFoot, flowMag=0.0014..0.0020`) x 2.5s ---
        var truth = latchRunningCar()
        for step in 1...75 { // 75 * 0.033 = 2.475s >> old 1.20s & E338 1.55s canopy dip!
            let r2 = (step <= 35) ? 0.53 : 0.39
            let flw = (step % 2 == 0) ? 0.0014 : 0.0020
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.94, minimapVisible: true,
                minimapDiff: 4.5, motionEma: 15.0, mlEgoSpeed: 0.0,
                flowMagMean: flw, r2Norm: r2, l2Norm: 0.0,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.0, bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8t P0 #1: E338 c07 tree-canopy drive MUST NEVER drop physSeatedInCar (tick \(step))!")
            XCTAssertTrue(truth.physEngineActive, "BEV V3.8t P0 #1: E338 c07 tree-canopy drive MUST NEVER wipe physEngineActive (tick \(step))!")
        }

        // Post-canopy swaying leaf shimmer (`r2=0, ly=-1.0, flowMag=0.0028..0.0065 < 0.0085, mm=6.0, mot=18.0`) for 1.8s:
        // Must NOT trigger false `walkingAwayFromRunningCar` or early unseat!
        for step in 1...55 { // 1.815s < 2.50s
            let flw = (step % 3 == 0) ? 0.0065 : 0.0032
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 6.0, motionEma: 18.0, mlEgoSpeed: 0.0,
                flowMagMean: flw, r2Norm: 0.0, l2Norm: 0.0, lyNorm: -1.0,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8t: Tree-leaf shimmer (flowMag=\(flw) < 0.0085) MUST NOT false-unseat via walkingAway (tick \(step))!")
        }

        // --- 2. Top-Down Overhang Occlusion (`bevTopDownActive=true, r2=0, l2=0, egoVis=false, egoCov=0.0`) x 3.5s -> HOLDS seated! ---
        _ = latchRunningCar()
        for step in 1...106 { // 3.50s >> 2.50s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.2, motionEma: 0.4, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: true
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8t: bevTopDownActive overhang occlusion MUST hold physSeatedInCar=true (tick \(step))!")
            XCTAssertTrue(truth.physEngineActive)
        }

        // Coasting around corner (`r2=0, l2=0, lx=0.85, ly=0.0, flowMag=0.025, egoVis=false`) x 1.5s -> HOLDS seated (`lx` steering != walking)!
        _ = latchRunningCar()
        for step in 1...45 { // 1.485s > 0.80s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 4.5, motionEma: 8.0, mlEgoSpeed: 0.0,
                flowMagMean: 0.025, r2Norm: 0.0, l2Norm: 0.0, lxNorm: 0.85, lyNorm: 0.0,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            XCTAssertTrue(truth.physSeatedInCar, "BEV V3.8t: Coasting with lx steering (ly=0) MUST NOT trip walkingAwayOnFoot (tick \(step))!")
        }

        // --- 3. Explicit `5d` `triangle` Bailout (EVEN WITH `bevL5ContactLocked=true` & `bevTopDownActive=true`!) -> unseats <= 0.60s! ---
        _ = latchRunningCar()
        // Tap `triangle` while still seated in `s1=.inVehicle` for 3 ticks, then door animation stays `.inVehicle` 12 ticks, then `.onFoot` car gone!
        for _ in 0..<3 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                r2Norm: 0.0, l2Norm: 0.0, bevL5ContactLocked: true,
                egoCarVisible: true, egoCarCoverage: 0.50,
                isTrianglePressed: true, bevTopDownActive: true
            ))
        }
        for _ in 0..<12 {
            _ = refiner.update(.init(
                dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
                r2Norm: 0.0, l2Norm: 0.0, bevL5ContactLocked: true,
                egoCarVisible: true, egoCarCoverage: 0.35,
                isTrianglePressed: false, bevTopDownActive: true
            ))
        }
        for _ in 1...16 { // 16 * 0.033 = 0.528s >= 0.45s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.001,
                r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                bevL5ContactLocked: true,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: true
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "BEV V3.8t: Explicit `5d` triangle bailout MUST cleanly unseat within <= 0.55s even with l5ContactLocked & topDownActive!")
        XCTAssertFalse(truth.physEngineActive)

        // --- 4. Genuine Standing Protagonist Exit (`protagonistStandingVisible=true` >= 0.35s, even under `r2=0.50` / `bevTopDownActive=true`) ---
        _ = latchRunningCar()
        // First stop car (`flowMag=0`, `mm=0`) so `prevSpeedAbs` decays to 0
        _ = refiner.update(.init(
            dtSec: 0.033, s1State: .inVehicle, minimapVisible: true,
            minimapDiff: 0.0, motionEma: 0.0, flowMagMean: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, egoCarVisible: true, egoCarCoverage: 0.40
        ))
        for _ in 1...12 { // 12 * 0.033 = 0.396s >= 0.35s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.001,
                r2Norm: 0.50, l2Norm: 0.0,
                protagonistStandingVisible: true,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: true
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "BEV V3.8t: Sustained >= 0.35s standing protagonist MUST unseat even with r2=0.50 & bevTopDownActive=true!")
        XCTAssertFalse(truth.physEngineActive)

        // --- 5. Genuine On-Foot Walk-Away (`!topDownActive, r2=0, l2=0, ly=-0.85, flowMag=0.020 >= 0.0085, egoVis=false`) -> unseats at >= 0.80s! ---
        _ = latchRunningCar()
        for step in 1...27 { // 27 * 0.033 = 0.891s >= 0.80s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 1.9, motionEma: 5.5, flowMagMean: 0.020,
                r2Norm: 0.0, l2Norm: 0.0, lyNorm: -0.85,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            if step <= 20 { // 0.66s < 0.80s
                XCTAssertTrue(truth.physSeatedInCar, "On-foot walk-away MUST debounce < 0.80s (tick \(step))")
            }
        }
        XCTAssertFalse(truth.physSeatedInCar, "BEV V3.8t: Sustained >= 0.80s genuine on-foot walk-away (flowMag=0.020, ly=-0.85) MUST cleanly unseat!")
        XCTAssertFalse(truth.physEngineActive)

        // --- 6. Unprompted Zero-Pedal Car-Gone (`!topDownActive, r2=0, l2=0, egoVis=false, egoCov=0.0`) -> holds < 2.50s, unseats by 2.64s! ---
        _ = latchRunningCar()
        for step in 1...80 { // 80 * 0.033 = 2.64s >= 2.50s
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.94, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.001,
                r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            if step <= 70 { // 2.31s < 2.50s
                XCTAssertTrue(truth.physSeatedInCar, "Unprompted zero-pedal car-gone MUST hold < 2.50s (tick \(step))")
            }
        }
        XCTAssertFalse(truth.physSeatedInCar, "BEV V3.8t: Sustained >= 2.50s unprompted zero-pedal car-gone MUST cleanly unseat!")
        XCTAssertFalse(truth.physEngineActive)
    }

    /// BEV V3.8u (#2964):
    /// - P0 #2: High-centered 45°-tilted running car seat hold (`E339 c08 i=3190..3211` — NEVER pre-charge
    ///   `standingVetoStreakSec` while moving at 2.5..4.1 m/s, NEVER unseat on 1-tick `mm=0.448` dip with active
    ///   pedal `r2=0.41` + `egoCarVisible`, and hold high-tilt beaching `abs(bevPitchDeg) >= 18°` without `triangle`!).
    /// - P1 #3: Iron Law #1 semi-trailer top-edge seal (`topY <= 0.02 && heightFrac >= 0.40` ALWAYS oversized commercial
    ///   even for wide `ar=1.78..1.94`, PLUS `resolveFallbackLockedTarget` vetoes `"Sellable Car"` / `nearestVehicle`
    ///   locks overlapping `isOversizedCommercial && topY <= 0.05 && heightFrac >= 0.42` while preserving luxury SUVs!).
    /// - P1 #4: Block standing-outside / roof-climbing `topDownActive` false-seated promotion (`E339 c05`: `s1=.onFoot,
    ///   egoVis=true, egoCov=0.66..0.71, egoMask=0, vehFrac=0.088 < 0.14` -> ZERO promotions, NEVER opens Atlas Map on foot!).
    func testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto() throws {
        let refiner = V3DynamicTruthRefiner()

        func latchRunningCar() -> V3DynamicTruth {
            refiner.reset()
            var t = V3DynamicTruth.empty
            for _ in 0..<20 {
                t = refiner.update(.init(
                    dtSec: 0.033, s1State: .inVehicle, probsOnFoot: 0.05, minimapVisible: true,
                    minimapDiff: 9.0, motionEma: 13.0, mlEgoSpeed: 0.25,
                    flowMagMean: 0.028, r2Norm: 0.45, l2Norm: 0.0,
                    protagonistStandingVisible: false,
                    lowerCenterVehFrac: 0.25, bevEgoMaskActiveCells: 220,
                    egoCarVisible: true, egoCarCoverage: 0.55,
                    vehFrac: 0.16
                ))
            }
            XCTAssertTrue(t.physSeatedInCar && t.physEngineActive)
            return t
        }

        // --- 1. P0 #2: Verbatim E339 c08 45°-tilted sedan (`i=3190..3211`) ---
        // (a) Moving slowly on barrier (2.5..3.5 m/s) with noisy `protagonistStandingVisible=true` x 0.6s,
        //     then 1-frame `mm=0.448 < 0.45` dip (`spd=0`) while `r2=0.41, egoVis=true, cov=0.318, tri=0` -> ZERO unseats!
        var truth = latchRunningCar()
        for step in 1...18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
                minimapDiff: 0.90, motionEma: 3.5, mlEgoSpeed: 0.02,
                flowMagMean: 0.0080, r2Norm: 0.41, l2Norm: 0.0,
                protagonistStandingVisible: true,
                bevEgoMaskActiveCells: 0, bevL5ContactLocked: false,
                egoCarVisible: true, egoCarCoverage: 0.35,
                isTrianglePressed: false, bevTopDownActive: false, vehFrac: 0.056
            ))
            XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive,
                          "BEV V3.8u P0 #2: Moving 45°-tilted sedan MUST NOT pre-charge standingVeto (tick \(step))!")
        }
        // Stationary dip (`mm=0.448 -> spd=0`) while still holding `r2=0.41` & `egoVis=true, cov=0.318` x 0.60s -> ZERO unseats!
        for step in 1...18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.88, minimapVisible: true,
                minimapDiff: 0.448, motionEma: 0.8, mlEgoSpeed: 0.0,
                flowMagMean: 0.0080, r2Norm: 0.41, l2Norm: 0.0,
                protagonistStandingVisible: true,
                bevEgoMaskActiveCells: 0, bevL5ContactLocked: false,
                egoCarVisible: true, egoCarCoverage: 0.318,
                isTrianglePressed: false, bevTopDownActive: false, vehFrac: 0.051
            ))
            XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive,
                          "BEV V3.8u P0 #2: Active-pedal tilted sedan (`r2=0.41, cov=0.318, tri=0`) MUST hold seated (tick \(step))!")
        }

        // (b) High-tilt beached car (`bevPitchDeg = -22.0°`, `r2=0, l2=0, egoVis=false, egoCov=0, tri=0, !protag`) x 3.2s -> HOLDS seated!
        _ = latchRunningCar()
        for step in 1...96 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.10, motionEma: 0.2, mlEgoSpeed: 0.0,
                flowMagMean: 0.001, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                bevPitchDeg: -22.0, bevEgoMaskActiveCells: 0, bevL5ContactLocked: false,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, bevTopDownActive: false
            ))
            XCTAssertTrue(truth.physSeatedInCar && truth.physEngineActive,
                          "BEV V3.8u P0 #2: High-tilt beached running car (pitch=-22°, tri=0) MUST hold seated for 5c-5/5c-6 (tick \(step))!")
        }
        // Negative control 1: Intentional `5d` `triangle` bailout from `-22°` tilted car MUST cleanly unseat within <= 0.55s!
        _ = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
            r2Norm: 0.0, l2Norm: 0.0, bevPitchDeg: -22.0,
            egoCarVisible: false, egoCarCoverage: 0.0,
            isTrianglePressed: true
        ))
        for _ in 1...16 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                r2Norm: 0.0, l2Norm: 0.0, bevPitchDeg: -22.0,
                egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Explicit triangle bailout from tilted car MUST unseat cleanly <= 0.55s!")
        XCTAssertFalse(truth.physEngineActive)

        // Negative control 2: Genuine stationary `protagonistStandingVisible=true` (`r2=0, l2=0`) beside tilted car MUST unseat >= 0.35s!
        _ = latchRunningCar()
        _ = refiner.update(.init(dtSec: 0.033, s1State: .inVehicle, minimapDiff: 0.0, flowMagMean: 0.0, egoCarVisible: true, egoCarCoverage: 0.40))
        for _ in 1...12 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.1, flowMagMean: 0.001,
                r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: true,
                bevPitchDeg: -22.0, egoCarVisible: true, egoCarCoverage: 0.35
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Stationary standing protagonist (r2=0, l2=0) beside tilted car MUST cleanly unseat!")

        // --- 2. P1 #3: Iron Law #1 Semi-Trailer `topY <= 0.02 && heightFrac >= 0.40` & BEV `lockedTarget` Veto ---
        // Verbatim E339 c06 missed wide-AR semi-trailer blobs (`r03`, `r04`, `i=3030`, `i=3159`) -> ALL oversized commercial!
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.444, topY: 0.000, dist: 0.281, area: 0.132, aspectRatio: 1.781),
                      "BEV V3.8u P1 #3: E339 c06 r03 semi-trailer (topY=0, h=0.444, ar=1.781) MUST classify oversized commercial!")
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.472, topY: 0.000, dist: 0.281, area: 0.128, aspectRatio: 1.882),
                      "BEV V3.8u P1 #3: E339 c06 r04 semi-trailer (topY=0, h=0.472, ar=1.882) MUST classify oversized commercial!")
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.417, topY: 0.014, dist: 0.031, area: 0.122, aspectRatio: 1.933),
                      "BEV V3.8u P1 #3: E339 c06 i=3030 semi-trailer (topY=0.014, h=0.417, ar=1.933) MUST classify oversized commercial!")
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.486, topY: 0.000, dist: 0.406, area: 0.119, aspectRatio: 1.857),
                      "BEV V3.8u P1 #3: E339 c06 i=3159 semi-trailer (topY=0, h=0.486, dist=0.406, ar=1.857) MUST classify oversized commercial!")
        // Negative controls: E336 luxury SUVs (`topY = 0.23..0.32`) MUST remain stealable (`false`)!
        XCTAssertFalse(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.42, topY: 0.24, dist: 0.20, area: 0.18, aspectRatio: 1.95),
                       "Close luxury SUV (topY=0.24, ar=1.95) MUST remain stealable!")
        XCTAssertFalse(V3CarBlobSnapshot.classifyOversizedCommercial(heightFrac: 0.36, topY: 0.32, dist: 0.45, area: 0.11, aspectRatio: 1.90),
                       "Mid-range sedan/SUV (topY=0.32, ar=1.90) MUST remain stealable!")

        // BEV `lockedTarget` veto on verbatim `E339 c06 r06` (`car[0]` semi-trailer `topY=0, h=0.653, cx=+0.648, w=0.477`):
        let semiBlobR06 = V3CarBlobSnapshot(
            cx: 0.648, cy: 0.340, w: 0.477, h: 0.653, dist: 0.281, area: 0.151,
            isParked: true, heightFrac: 0.653, topY: 0.000, aspectRatio: 1.298
        )
        XCTAssertTrue(semiBlobR06.isOversizedCommercial && !semiBlobR06.isSedanCandidate)
        let fsmSemiTarget = V3BEVLockedTarget(active: true, fwdM: 8.6, latM: 5.11, kind: "car", label: "Sellable Car")
        let vetoedFsm = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: fsmSemiTarget, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nil,
            trafficCars: [semiBlobR06]
        )
        XCTAssertFalse(vetoedFsm.active, "BEV V3.8u P1 #3: Overlapping 'Sellable Car' lock on 18-wheeler (topY=0, h=0.653) MUST be vetoed!")

        // Fallback `nearestVehicle` overlapping the same 18-wheeler (`cx=0.82` -> signed `+0.64`) MUST also be vetoed!
        let semiDetBox = V3DetBox(label: "car", classIndex: 0, cx: 0.82, cy: 0.34, w: 0.48, h: 0.65, confidence: 0.90)
        let vetoedFallback = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: semiDetBox,
            trafficCars: [semiBlobR06]
        )
        XCTAssertFalse(vetoedFallback.active, "BEV V3.8u P1 #3: nearestVehicle fallback overlapping 18-wheeler MUST be vetoed!")

        // Positive control: Separate sedan target on the LEFT (`r02: fwdM=3.24, latM=-2.13` -> signed `-1.0`) beside
        // a right-hand semi (`cx=+0.778, w=0.297`) MUST STILL remain locked!
        let semiBlobRight = V3CarBlobSnapshot(
            cx: 0.778, cy: 0.215, w: 0.297, h: 0.431, dist: 0.406, area: 0.081,
            isParked: true, heightFrac: 0.431, topY: 0.000, aspectRatio: 1.226
        )
        let leftSedanTarget = V3BEVLockedTarget(active: true, fwdM: 3.24, latM: -2.13, kind: "car", label: "Sellable Car")
        let keptSedan = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: leftSedanTarget, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nil,
            trafficCars: [semiBlobRight]
        )
        XCTAssertTrue(keptSedan.active && keptSedan.label == "Sellable Car",
                      "Non-overlapping left sedan target beside a right-side semi MUST stay locked!")

        // --- 3. P1 #4: Verbatim E339 c05 Standing Outside / Roof-Climb `topDownActive` False-Seated Veto ---
        // Standing beside door (`i=1600..1660`: `egoCov=0.66..0.70, egoMask=0, vehFrac=0.088 < 0.14, s1=.onFoot`) x 2.0s,
        // then climbing on roof (`i=1940..2240`: `topDownActive=true, egoCov=0.52..0.64, egoMask=0, vehFrac=0.085..0.115`) x 2.0s
        // -> MUST emit ZERO `physSeatedInCar == true` frames (NEVER opens Atlas Map on foot!)
        refiner.reset()
        for step in 1...60 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.30, motionEma: 0.25, mlEgoSpeed: 0.0,
                flowMagMean: 0.0014, r2Norm: 0.0, l2Norm: 0.0,
                protagonistStandingVisible: false,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.660,
                isSeatedVehicleOcr: false, isDoorExteriorPrompt: false,
                bevTopDownActive: false, vehFrac: 0.088
            ))
            XCTAssertFalse(truth.physSeatedInCar,
                           "BEV V3.8u P1 #4: Standing beside pinned Schafter (vf=0.088 < 0.14, egoMask=0) MUST NOT promote physSeatedInCar (tick \(step))!")
        }
        for step in 1...60 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.90, minimapVisible: true,
                minimapDiff: 0.45, motionEma: 0.50, mlEgoSpeed: 0.0,
                flowMagMean: 0.0046, r2Norm: 0.55, l2Norm: 0.0,
                protagonistStandingVisible: false,
                bevEgoMaskActiveCells: 0,
                egoCarVisible: true, egoCarCoverage: 0.523,
                isSeatedVehicleOcr: false, isDoorExteriorPrompt: false,
                bevTopDownActive: true, vehFrac: 0.086
            ))
            XCTAssertFalse(truth.physSeatedInCar,
                           "BEV V3.8u P1 #4: On-foot roof climb with topDownActive=true (vf=0.086, egoMask=0, !eng) MUST NOT hold/promote physSeatedInCar (tick \(step))!")
        }
        // Positive control: Genuine `換座位` OCR under `topDownActive=true` (`E337 c07/c08`) STILL promotes & holds cleanly!
        let vanOcr = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.85, minimapVisible: true,
            minimapDiff: 0.2, motionEma: 0.2, flowMagMean: 0.002,
            protagonistStandingVisible: false,
            bevEgoMaskActiveCells: 0, egoCarVisible: false, egoCarCoverage: 0.0,
            isSeatedVehicleOcr: true, isDoorExteriorPrompt: false,
            bevTopDownActive: true, vehFrac: 0.0
        ))
        XCTAssertTrue(vanOcr.physSeatedInCar, "Live '換座位' OCR under topDownActive=true MUST still promote physSeatedInCar=true!")
    }

    /// BEV V3.8w (#2989):
    /// - P0 #1: Exempt `topDownActive` close SUV roofs (`dist < 0.35 && area >= 0.15`) AND live door-unlock OCR
    ///   (`複製鑰匙`/`勾門鎖`/`撬鎖`/`破窗`, `dist < 0.35`) from `isOversizedCommercial` & BEV `lockedTarget` veto
    ///   (`E341 c05` Silver Porsche Macan `topY=0.0, h=0.681, area=0.369`), while preserving 100% of `E339 c06`
    ///   18-wheeler semi-trailers (`doorUnlockOcr=false`, `topDownActive` belly `area <= 0.143 < 0.15`)!
    /// - P0 #3: Reject tiny `area < 0.015` warehouse wall-vent / electrical-box blobs (`E341 c02`: `area=0.0015..0.0071`)
    ///   from `isSedanCandidate`, `parkedCarTarget`, and `nearestVehicle` fallback locks, while preserving real sedans (`area >= 0.015`)!
    func testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject() throws {
        // --- 1. P0 #1: Verbatim E341 c05 Silver Porsche Macan SUV (`repro_c05_macan_key_prompt_abort.json`) ---
        // (a) r01: topDownActive=true + live `複製鑰匙/破窗`, `topY=0.028, h=0.889, area=0.311, dist=0.031, ar=1.31` -> NOT oversized!
        XCTAssertFalse(V3CarBlobSnapshot.classifyOversizedCommercial(
            heightFrac: 0.889, topY: 0.028, dist: 0.031, area: 0.311, aspectRatio: 1.31,
            topDownActive: true, hasDoorUnlockOcr: true
        ), "BEV V3.8w P0 #1: E341 c05 r01 Macan (td=true + door OCR) MUST NOT classify oversized commercial!")

        // (b) r06..r11: topDownActive=false + live `複製鑰匙/破窗`, `topY=0.000, h=0.681, area=0.369, dist=0.156, ar=1.90` -> NOT oversized!
        XCTAssertFalse(V3CarBlobSnapshot.classifyOversizedCommercial(
            heightFrac: 0.681, topY: 0.000, dist: 0.156, area: 0.369, aspectRatio: 1.90,
            topDownActive: false, hasDoorUnlockOcr: true
        ), "BEV V3.8w P0 #1: E341 c05 r06..r11 Macan w/ live '複製鑰匙/破窗' OCR MUST NOT classify oversized commercial!")

        // (c) r12..r17: topDownActive=true, ocr=[], `topY=0.000, h=0.681, area=0.369, dist=0.156, ar=1.90` -> NOT oversized!
        let macanTopDown = V3CarBlobSnapshot(
            cx: 0.05, cy: 0.34, w: 0.72, h: 0.681, dist: 0.156, area: 0.369,
            isParked: true, heightFrac: 0.681, topY: 0.000, aspectRatio: 1.90,
            topDownActive: true, hasDoorUnlockOcr: false
        )
        XCTAssertFalse(macanTopDown.isOversizedCommercial, "BEV V3.8w P0 #1: E341 c05 r12..r17 topDown Macan roof (dist=0.156, area=0.369) MUST NOT classify oversized!")
        XCTAssertTrue(macanTopDown.isSedanCandidate)

        // BEV `lockedTarget` MUST preserve "Sellable Car" lock on Macan under topDownActive OR live door-unlock OCR!
        let macanOverFlagged = V3CarBlobSnapshot(
            cx: 0.05, cy: 0.34, w: 0.72, h: 0.681, dist: 0.156, area: 0.369,
            isParked: true, heightFrac: 0.681, topY: 0.000, aspectRatio: 1.90,
            isOversizedCommercial: true
        )
        let macanTarget = V3BEVLockedTarget(active: true, fwdM: 3.0, latM: 0.1, kind: "car", label: "Sellable Car")
        let keptMacanTd = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: macanTarget, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nil,
            trafficCars: [macanOverFlagged], topDownActive: true, hasDoorUnlockOcr: false
        )
        XCTAssertTrue(keptMacanTd.active && keptMacanTd.label == "Sellable Car",
                      "BEV V3.8w P0 #1: Close topDown Macan roof MUST keep 'Sellable Car' BEV lock!")
        let keptMacanOcr = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: macanTarget, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nil,
            trafficCars: [macanOverFlagged], topDownActive: false, hasDoorUnlockOcr: true
        )
        XCTAssertTrue(keptMacanOcr.active && keptMacanOcr.label == "Sellable Car",
                      "BEV V3.8w P0 #1: Live door-unlock OCR MUST keep 'Sellable Car' BEV lock!")

        // Negative control: Verbatim E339 c06 18-wheeler (`doorUnlockOcr=false`, even under `topDownActive=true` where
        // trailer belly `area=0.056..0.142 < 0.15`!) MUST STILL classify `isOversizedCommercial == true` & veto BEV lock!
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(
            heightFrac: 0.458, topY: 0.000, dist: 0.281, area: 0.126, aspectRatio: 1.879,
            topDownActive: true, hasDoorUnlockOcr: false
        ), "E339 c06 18-wheeler under topDownActive (area=0.126 < 0.15, no door OCR) MUST STILL classify oversized commercial!")
        XCTAssertTrue(V3CarBlobSnapshot.classifyOversizedCommercial(
            heightFrac: 0.653, topY: 0.000, dist: 0.281, area: 0.151, aspectRatio: 1.298,
            topDownActive: false, hasDoorUnlockOcr: false
        ), "E339 c06 18-wheeler non-topDown MUST STILL classify oversized commercial!")

        // --- 2. P0 #3: Verbatim E341 c02 Tiny Warehouse Wall-Vent Rejection (`area < 0.015`) ---
        // Direct V3CarBlobSnapshot checks on `repro_c02_warehouse_wall_phantom_lock.json` (`r02=0.0023, r04=0.0071, r07=0.0020, r09=0.0059`)
        for (a, d) in [(0.0023, 0.406), (0.0071, 0.094), (0.0020, 0.594), (0.0059, 0.406)] {
            let vent = V3CarBlobSnapshot(cx: 0.15, cy: 0.55, w: 0.08, h: 0.11, dist: d, area: a, topY: 0.50)
            XCTAssertFalse(vent.isSedanCandidate, "BEV V3.8w P0 #3: Tiny wall-vent blob (area=\(a) < 0.015) MUST NOT be isSedanCandidate!")
        }
        // Fallback `nearestVehicle` tiny wall-vent box (`w=0.08, h=0.11 -> area=0.0088 < 0.015`) MUST be rejected!
        let tinyVentBox = V3DetBox(label: "car", classIndex: 0, cx: 0.55, cy: 0.55, w: 0.08, h: 0.11, confidence: 0.80)
        let vetoedVentFallback = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .onFoot, route: .empty,
            hasGps: false, minimapNavSteer: 0.0, nearestVehicle: tinyVentBox
        )
        XCTAssertFalse(vetoedVentFallback.active, "BEV V3.8w P0 #3: Tiny wall-vent nearestVehicle (area=0.0088 < 0.015) MUST NOT lock!")

        // End-to-end V3TrafficTracker: frame containing ONLY a tiny wall vent (`w=0.07, h=0.10 -> area~0.007 < 0.015`)
        // MUST emit `parkedCarTarget.present == false` and `0` `isSedanCandidate` blobs!
        var tracker = V3TrafficTracker()
        let depVent = try MLMultiArray(shape: [1, 1, 72, 128], dataType: .float32)
        let semVent = try MLMultiArray(shape: [1, 8, 72, 128], dataType: .float32)
        for y in 0..<72 {
            for x in 0..<128 {
                depVent[[0, 0, y, x] as [NSNumber]] = 0.25
                for c in 0..<8 {
                    semVent[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 0 ? 4.0 : -3.0))
                }
            }
        }
        // Paint tiny wall vent (9x7 cells = 63 / 9216 = 0.0068 < 0.015)
        for y in 36..<43 {
            for x in 60..<69 {
                depVent[[0, 0, y, x] as [NSNumber]] = 0.90
                for c in 0..<8 {
                    semVent[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 3 ? 5.0 : -3.0))
                }
            }
        }
        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)
        let ventSnap = tracker.update(
            depthArr: depVent, semArr: semVent, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.0, maskEgoVehicle: false, pixelBuffer: nil
        )
        XCTAssertFalse(ventSnap.parkedCarTarget.present, "BEV V3.8w P0 #3: Tiny wall vent (area=0.0068 < 0.015) MUST NOT promote parkedCarTarget!")
        XCTAssertTrue(ventSnap.cars.allSatisfy { !$0.isSedanCandidate }, "Tiny wall vent MUST NOT be marked isSedanCandidate!")

        // Positive control: Genuine parked street sedan (`w=0.18, h=0.14 -> area=0.025 >= 0.015`) STILL promotes cleanly!
        for y in 34..<44 {
            for x in 90..<114 {
                depVent[[0, 0, y, x] as [NSNumber]] = 0.62
                for c in 0..<8 {
                    semVent[[0, c, y, x] as [NSNumber]] = NSNumber(value: Float(c == 3 ? 5.0 : -3.0))
                }
            }
        }
        let sedanSnap = tracker.update(
            depthArr: depVent, semArr: semVent, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.05, maskEgoVehicle: false, pixelBuffer: nil
        )
        XCTAssertTrue(sedanSnap.parkedCarTarget.present && sedanSnap.parkedCarTarget.isSedanCandidate,
                      "Genuine parked street sedan (area >= 0.015) MUST promote parkedCarTarget cleanly!")
        XCTAssertGreaterThan(sedanSnap.parkedCarTarget.cx, 0.35)
    }

    // MARK: - BEV V3.8x (`#3051` Fix #2 / `E347 c09/c10`): Severe `<1m` Tree-Canopy Occlusion Seat Hold + Genuine Exit Unseat

    /// Replays the exact `E347 c09/c10` (`repro_c09_c10_canopy_validratio_s1_onfoot.json`) failure where a seated
    /// driver (`$15,500` SUV #2 with GPS route active, engine-off or running, `ly=0.35, r2=0, l2=0`) has the camera
    /// orbit inside `<1m` dense tree leaves (`sharpDepthV2ValidRatio` collapses `0.265 -> 0.009..0.14`, `vehFrac`
    /// collapses `0.227 -> 0.007`, `egoMask=0`, swaying leaf flow `0.015`, raw `s1 = .onFoot`):
    ///   - MUST hold `physSeatedInCar == true` & `refinedS1 == "in_vehicle"` across sustained `<1m` leaf occlusion!
    ///   - MUST enforce bounded hold ceiling (`15.0s` w/ GPS or running engine, `6.0s` without) — zero infinite latch!
    ///   - MUST STILL unseat immediately on explicit `triangle` bailout (even while `validRatio=0.05`) OR clear
    ///     unobstructed on-foot frames (`validRatio >= 0.45`) OR standing protagonist!
    func testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat() throws {
        let refiner = V3DynamicTruthRefiner()

        func latchSeatedEngineOffSuvWithGps() -> V3DynamicTruth {
            refiner.reset()
            var t = V3DynamicTruth.empty
            // Exact E347 c09 frames #26..#34: seated in SUV #2 (`s1=.inVehicle, vf=0.16..0.24, vr=0.24..0.31, eng=False, gps=true`)
            for _ in 0..<12 {
                t = refiner.update(.init(
                    dtSec: 0.033, s1State: .inVehicle, probsOnFoot: 0.12, minimapVisible: true,
                    minimapDiff: 0.2, motionEma: 0.8, mlEgoSpeed: 0.0,
                    flowMagMean: 0.002, r2Norm: 0.0, l2Norm: 0.0, lyNorm: 0.35,
                    protagonistStandingVisible: false,
                    lowerCenterVehFrac: 0.20, bevEgoMaskActiveCells: 120,
                    egoCarVisible: true, egoCarCoverage: 0.45,
                    bevTopDownActive: true, vehFrac: 0.22,
                    sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.28, gpsRouteActive: true
                ))
            }
            XCTAssertTrue(t.physSeatedInCar, "Setup MUST latch seated SUV #2 (even before engine ignition)!")
            XCTAssertFalse(t.physEngineActive, "Setup matches E347 c09 engine-off seated state!")
            return t
        }

        // 1) Exact E347 c09/c10 `<1m` canopy occlusion (`vr=0.009..0.14`, `vf=0.007..0.08`, `egoMask=0`, `ly=0.35`, swaying leaves `flowMag=0.015`, `s1=.onFoot`) x 5.0s:
        var truth = latchSeatedEngineOffSuvWithGps()
        let vrTrace: [Double] = [0.059, 0.019, 0.051, 0.027, 0.053, 0.036, 0.039, 0.038, 0.051, 0.032, 0.009, 0.085, 0.140]
        for step in 0..<150 { // 150 * 0.033 = 4.95s >> old 0.45s drop!
            let vr = vrTrace[step % vrTrace.count]
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 0.6, motionEma: 1.5, mlEgoSpeed: 0.0,
                flowMagMean: 0.015, r2Norm: 0.0, l2Norm: 0.0, lyNorm: 0.35,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.007, bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: 0.0,
                bevTopDownActive: (step % 3 != 0), vehFrac: 0.032,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: vr, gpsRouteActive: true
            ))
            XCTAssertTrue(truth.physSeatedInCar,
                          "BEV V3.8x E347 c09/c10 canopy occlusion (vr=\(vr), gps=true) MUST hold physSeatedInCar=true (step \(step))!")
            XCTAssertEqual(truth.refinedS1, V3S1State.inVehicle.rawValue,
                           "BEV V3.8x canopy occlusion MUST keep refinedS1 == in_vehicle (step \(step))!")
        }

        // 2) Bounded ceiling proof (no infinite latch!): sustained > 16s occlusion with gps=true MUST eventually expire!
        for _ in 0..<360 { // +11.9s -> total > 16.8s > 15.0s ceiling
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.002,
                r2Norm: 0.0, l2Norm: 0.0, lyNorm: 0.0,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.0, bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: 0.0,
                vehFrac: 0.005,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.04, gpsRouteActive: true
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Bounded canopy hold ceiling (15.0s w/ GPS) MUST expire cleanly (no infinite latch!)")

        // 3) Negative Control A: Explicit `triangle` bailout even INSIDE `<1m` leaves (`vr=0.05`) MUST unseat immediately <= 0.55s!
        _ = latchSeatedEngineOffSuvWithGps()
        _ = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
            r2Norm: 0.0, l2Norm: 0.0, egoCarVisible: false, egoCarCoverage: 0.0,
            isTrianglePressed: true, vehFrac: 0.01,
            sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.05, gpsRouteActive: true
        ))
        for _ in 0..<16 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.92, minimapVisible: true,
                r2Norm: 0.0, l2Norm: 0.0, egoCarVisible: false, egoCarCoverage: 0.0,
                isTrianglePressed: false, vehFrac: 0.01,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.05, gpsRouteActive: true
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Explicit triangle bailout inside canopy occlusion MUST unseat cleanly <= 0.55s!")

        // 4) Negative Control B: Clear unobstructed on-foot exit (`sharpDepthV2ValidRatio = 0.80 >= 0.45`, `s1 = .onFoot`) MUST unseat crisply <= 0.55s!
        _ = latchSeatedEngineOffSuvWithGps()
        for _ in 0..<16 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.95, minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.002,
                r2Norm: 0.0, l2Norm: 0.0, egoCarVisible: false, egoCarCoverage: 0.0,
                vehFrac: 0.0,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.80, gpsRouteActive: true
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Clear unobstructed on-foot exit (validRatio=0.80 >= 0.45) MUST unseat cleanly <= 0.55s!")

        // 5) Negative Control C: Unoccluded standing protagonist visible MUST unseat immediately!
        _ = latchSeatedEngineOffSuvWithGps()
        truth = refiner.update(.init(
            dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.95, minimapVisible: true,
            protagonistStandingVisible: true,
            egoCarVisible: false, egoCarCoverage: 0.0, vehFrac: 0.0,
            sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.10, gpsRouteActive: true
        ))
        XCTAssertFalse(truth.physSeatedInCar, "Visible standing protagonist MUST unseat immediately even under low validRatio!")

        // 6) Negative Control D: Engine-off WITHOUT GPS route enforces tighter 6.0s bounded ceiling (no 15s grace, and in_vehicle/on_foot flicker under vr<0.25 CANNOT reset timer!)
        _ = latchSeatedEngineOffSuvWithGps()
        for step in 0..<420 { // Alternating on_foot/in_vehicle while continuously occluded (vr=0.04) -> >= 210 on_foot ticks = 6.93s > 6.0s!
            let flickState: V3S1State = (step % 2 == 0) ? .onFoot : .inVehicle
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: flickState, probsOnFoot: (flickState == .onFoot ? 0.92 : 0.10), minimapVisible: true,
                minimapDiff: 0.1, motionEma: 0.2, flowMagMean: 0.002,
                r2Norm: 0.0, l2Norm: 0.0, lyNorm: 0.0,
                protagonistStandingVisible: false,
                lowerCenterVehFrac: 0.0, bevEgoMaskActiveCells: 0,
                egoCarVisible: false, egoCarCoverage: 0.0,
                vehFrac: 0.005,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.04, gpsRouteActive: false
            ))
        }
        // Final sustained on_foot confirmation once 6.0s budget is exhausted -> cleanly unseats!
        for _ in 0..<18 {
            truth = refiner.update(.init(
                dtSec: 0.033, s1State: .onFoot, probsOnFoot: 0.95, minimapVisible: true,
                egoCarVisible: false, egoCarCoverage: 0.0, vehFrac: 0.0,
                sharpDepthV2Active: true, sharpDepthV2ValidRatio: 0.04, gpsRouteActive: false
            ))
        }
        XCTAssertFalse(truth.physSeatedInCar, "Engine-off without GPS MUST expire after 6.0s even with s1 flicker under continuous vr<0.25 occlusion!")
    }
}
