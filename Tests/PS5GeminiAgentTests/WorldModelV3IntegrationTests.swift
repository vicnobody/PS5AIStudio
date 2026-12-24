import CLibChiaki
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import XCTest
@testable import PS5GeminiAgent

final class WorldModelV3IntegrationTests: XCTestCase {
    private let projectDir = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"

    private func makeTestPixelBuffer(width: Int = 512, height: Int = 288, seed: Int = 0) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let buf = pb else {
            return nil
        }
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        if let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: UInt8.self) {
            let bpr = CVPixelBufferGetBytesPerRow(buf)
            for y in 0..<height {
                let row = base + y * bpr
                let isSky = y < height / 3
                for x in 0..<width {
                    let off = x * 4
                    if isSky {
                        row[off] = UInt8((215 + (x + seed) % 20) & 0xFF)     // B
                        row[off + 1] = UInt8((165 + (y + seed) % 20) & 0xFF) // G
                        row[off + 2] = UInt8((95 + (seed % 15)) & 0xFF)      // R
                    } else {
                        row[off] = UInt8((70 + (x / 8 + seed) % 40) & 0xFF)
                        row[off + 1] = UInt8((72 + (y / 8 + seed) % 40) & 0xFF)
                        row[off + 2] = UInt8((75 + ((x + y) / 16 + seed) % 35) & 0xFF)
                    }
                    row[off + 3] = 255
                }
            }
        }
        return buf
    }

    func testV3PureANECoreMLLoadAnd30FrameRollout() throws {
        let v3Vis = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("world_model_v1/v3_trained/coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: v3Vis.path), "V3 mlmodelc not present")

        let pipe = WorldModelV22Pipeline()
        pipe.preferredComputeUnits = .cpuAndNeuralEngine
        try pipe.loadSyncIfNeeded(projectDir: projectDir)

        XCTAssertTrue(pipe.isLoaded, "V3 models should load cleanly")
        XCTAssertTrue(pipe.isV3ModelLoaded, "Pipeline should auto-detect and load V3 EgoMemory+RoPE models")
        XCTAssertEqual(pipe.modelVersionTag, "V3-EgoMemory-RoPE")
        pipe.setGoal("steal_and_sell_car")

        var aneTimes: [Double] = []
        var lastOut: V22PipelineOutput = .empty
        let t0 = Date().timeIntervalSinceReferenceDate

        for i in 0..<30 {
            guard let pb = makeTestPixelBuffer(seed: i * 7) else {
                XCTFail("Failed to allocate test CVPixelBuffer")
                return
            }
            let ts = t0 + Double(i) * 0.033
            let out = pipe.step(
                pixelBuffer: pb,
                nowTs: ts,
                navHint: 0.12,
                humanTakeover: false,
                projectDir: projectDir,
                ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.12),
                frameId: UInt64(i + 1)
            )
            XCTAssertTrue(out.valid, "Step \(i) must produce valid V3 output")
            XCTAssertFalse(out.s0.rawLx.isNaN || out.s0.rawR2.isNaN, "S0 controls must be finite")
            XCTAssertFalse(out.s0.memHitProb.isNaN || out.s0.stageDoneProb.isNaN, "V3 memory/stage heads must be finite")
            XCTAssertEqual(out.s0.memTargetBearing.count, 2)
            XCTAssertEqual(out.s0.camPose.count, 3)
            if i >= 5 {
                aneTimes.append(out.s1.visionMs + out.s0.wmMs)
            }
            lastOut = out
        }

        // Also test shadow perception path (P0 human takeover) under V3 11-tensor contract
        if let pbShadow = makeTestPixelBuffer(seed: 999) {
            let shadowOut = pipe.recordHumanTakeoverFrame(
                pixelBuffer: pbShadow,
                nowTs: t0 + 1.1,
                lx: 1000, ly: -5000, rx: 0, ry: 0, r2: 120, l2: 0, buttons: 0,
                projectDir: projectDir,
                frameId: 999
            )
            XCTAssertTrue(shadowOut.valid)
            XCTAssertEqual(shadowOut.fsmOverride, "HUMAN_TAKEOVER")
            XCTAssertTrue(shadowOut.s0.valid, "Shadow takeover tick must also run V3 WorldModel cleanly")
        }

        let sorted = aneTimes.sorted()
        let p50 = sorted[sorted.count / 2]
        let mean = aneTimes.reduce(0.0, +) / Double(max(1, aneTimes.count))
        print(String(format: "[V3 Integration Test] ✅ model=%@ | Vision+WM ANE p50=%.2fms mean=%.2fms | memHit=%.3f stageDone=%.3f | camPose=%@ | goal=%@",
                     pipe.modelVersionTag, p50, mean, lastOut.s0.memHitProb, lastOut.s0.stageDoneProb,
                     lastOut.s0.camPose.map { String(format: "%.2f", $0) }.joined(separator: ","),
                     lastOut.s2.activeNode.id))

        let status = pipe.statusDictionary()
        XCTAssertEqual(status["modelVersion"] as? String, "V3-EgoMemory-RoPE")
        XCTAssertEqual(status["isV3"] as? Bool, true)
        XCTAssertEqual(status["vlmAssistEnabled"] as? Bool, true)
        XCTAssertEqual(status["vlmMapAndSellOnly"] as? Bool, true)
        XCTAssertEqual(status["intentStageLockEnabled"] as? Bool, true)
        XCTAssertNotNil(status["watchdogK1K5"] as? [String: Any])
        XCTAssertNotNil(status["stageTransitions"] as? [[String: Any]])
        XCTAssertNotNil(status["stageRegressionCount"] as? Int)
        if let wd = status["watchdogK1K5"] as? [String: Any],
           let k1 = wd["k1"] as? [String: Any] {
            XCTAssertEqual(k1["rawVideoAvailable"] as? Bool, false, "K1 must honestly report rawVideoAvailable=false until dual-track raw.mp4 exists")
        } else {
            XCTFail("watchdogK1K5.k1 missing from /api/v22/status payload")
        }
    }

    func testV3KeyClonerAndLockpickQTEChainAndMovementShield() {
        // 1. V22CircularStickQTE unlock detection + empty-sweep circuit breaker
        var qte = V22CircularStickQTE(searchRadPerSec: 1.80, fineRadPerSec: 0.33, stickMagnitude: 0.85)
        qte.reset(startingAngle: 0.0)
        // Hold sweet-spot redGlow for 0.50s then drop to 0.0 for 0.25s -> unlockedNow == true
        for _ in 0..<15 { _ = qte.step(dt: 0.035, redGlow: 0.035) }
        XCTAssertEqual(qte.phase, .lockedHold)
        for _ in 0..<8 { _ = qte.step(dt: 0.035, redGlow: 0.0) }
        XCTAssertTrue(qte.unlockedNow, "QTE must detect sweet-spot lock followed by glow drop as unlocked")

        // Relaxed #219 circuit breaker: 1.32 rev (~476°) must NOT prematurely abort; >1.85 rev (666°) trips hard abort breaker!
        qte.reset(startingAngle: 0.0)
        for _ in 0..<140 { _ = qte.step(dt: 0.033, redGlow: 0.0) }
        XCTAssertFalse(qte.shouldAbort, "1.32 rev sweep must NOT prematurely abort under #219 relaxed 1.85-rev limit")
        for _ in 0..<80 { _ = qte.step(dt: 0.033, redGlow: 0.0) }
        XCTAssertTrue(qte.shouldAbort, "Empty >666° (1.85 rev) sweep must trip hard abort breaker")

        // 2. Hardware shields during key_cloner: block LX/LY/R2/L2 & △/○/□/✕, preserve RX/RY!
        let engine = V22RuleEngine()
        var ctx = V22RuleContext(
            nowTs: 10.0,
            dtStep: 0.033,
            s1: .empty,
            s2: .initial,
            s0: .empty,
            v3: .empty,
            corridor: .empty,
            ruleHints: V22RuleHints(activeQTEType: "key_cloner", minimapVisible: true),
            navHint: 0.0,
            openSideSteer: 1.0,
            isInVehicle: true,
            isActiveMotionGoal: true,
            isBlockingInteractive: true,
            isLockpickHotwire: false,
            isLockpickLeft: false,
            isKeyCloner: true,
            allowExitVehicleByIntent: false,
            triTransitionBlocked: true,
            recentlyInVehicle: true,
            lowConfCaution: false,
            safetyBrakeActive: false,
            prevExecLy: 0.0,
            isMuted: { _ in false }
        )
        var action = V22ActionEnvelope(
            lx: 0.9, ly: -0.9, rx: 0.85, ry: 0.20,
            r2: 0.8, l2: 0.5,
            buttonsMask: 0xFFFFFFFF,
            fsmOverride: "QTE_KEY_CLONER"
        )
        _ = engine.evaluateActionPipeline(context: &ctx, action: &action)
        XCTAssertEqual(action.lx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(action.ly, 0.0, accuracy: 1e-6)
        XCTAssertEqual(action.r2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(action.l2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(action.rx, 0.85, accuracy: 1e-6, "Rear-cam lock must NOT zero RX during QTE_KEY_CLONER")
        XCTAssertEqual(action.ry, 0.20, accuracy: 1e-6, "Rear-cam lock must NOT zero RY during QTE_KEY_CLONER")
        XCTAssertTrue(action.bypassStickLPF)
        XCTAssertEqual(action.buttonsMask & UInt32(CB_BTN_TRIANGLE), 0, "△ must be strictly masked during QTE_KEY_CLONER")
        XCTAssertEqual(action.buttonsMask & UInt32(CB_BTN_CIRCLE), 0, "○ must be strictly masked during QTE_KEY_CLONER")
        XCTAssertEqual(action.buttonsMask & UInt32(CB_BTN_SQUARE), 0, "□ must be strictly masked during QTE_KEY_CLONER")
        XCTAssertEqual(action.buttonsMask & UInt32(CB_BTN_CROSS), 0, "✕ must be strictly masked during QTE_KEY_CLONER")
    }

    func testV3HighDynamicCorridorCornerPreBrakeAndSlewRateLimit() {
        let engine = V22RuleEngine()
        let drivingPlan = V22S2PlanSnapshot(
            goalText: "steal_and_sell_car",
            presetKey: "steal_and_sell_car",
            chain: V22S2IntentPlanner.chainForPreset("steal_and_sell_car"),
            activeIndex: 4,
            activeNode: V22S2IntentPlanner.chainForPreset("steal_and_sell_car")[4],
            elapsedInNodeSec: 5.0,
            stallSec: 0.0,
            lastProgress: .continue,
            cycleCount: 0,
            statusNoteZh: "drive"
        )
        let fastS1 = V22S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.95, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"],
            qte: .none,
            qteConfidence: 0.0,
            depthClearanceLeft: 0.70,
            depthClearanceCenter: 0.65,
            depthClearanceRight: 0.70,
            roadCenterX: 0.0,
            hasRoad: true,
            roadFrac: 0.45,
            vehFrac: 0.15,
            lowerCenterVehFrac: 0.25,
            waterFrac: 0.0,
            bottomRightPromptBrightFrac: 0.0,
            navSteerAux: 0.45,
            hasGpsAux: true,
            visionStuckProb: 0.05,
            nearestVehicle: nil,
            detections: [],
            motionEma: 5.6,
            isDuplicateFrame: false,
            visionMs: 3.4
        )
        let openCorridor = V22DrivingCorridor(aimX: 0.45, bestScore: 0.8, frontImpactDisp: 0.2, frontBlocked: false, openSideSign: 1.0, valid: true)

        // 1. Moderate high-dynamic corner (|navSteer|=0.45 > 0.35): throttle capped <= 0.45, NOT overridden by cruise floor!
        var ctx1 = V22RuleContext(
            nowTs: 100.0, dtStep: 0.033, s1: fastS1, s2: drivingPlan, s0: .empty, v3: .empty,
            corridor: openCorridor,
            ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.45),
            navHint: 0.45, openSideSteer: 1.0, isInVehicle: true, isActiveMotionGoal: true,
            isBlockingInteractive: false, isLockpickHotwire: false, isLockpickLeft: false,
            allowExitVehicleByIntent: false, triTransitionBlocked: false, recentlyInVehicle: true,
            lowConfCaution: false, safetyBrakeActive: false, prevExecLy: 0.0, isMuted: { _ in false }
        )
        var act1 = V22ActionEnvelope(lx: 0.0, ly: 0.0, rx: 0.5, ry: 0.3, r2: 0.90, l2: 0.0, buttonsMask: 0xFFFF, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx1, action: &act1)
        XCTAssertEqual(act1.fsmOverride, "HIGHSPEED_CORNER_SLOWDOWN")
        XCTAssertLessThanOrEqual(act1.r2, 0.45, "Cruise floor must NOT override high-dynamic corner slowdown")
        XCTAssertEqual(act1.rx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(act1.ry, 0.0, accuracy: 1e-6)
        // Slew-rate limit from 0.0 -> 0.45 at dt=0.033 (maxDelta = 1.85 * 0.033 ~= 0.061)
        XCTAssertLessThan(abs(act1.lx), 0.12, "Steering slew-rate limiter must prevent 1-frame snap at high speed")

        // 2. Sharp high-dynamic corner (|navSteer|=0.72 > 0.58): lift gas (R2=0) + light trail-brake (L2 >= 0.28)!
        var ctx2 = V22RuleContext(
            nowTs: 100.033, dtStep: 0.033, s1: fastS1, s2: drivingPlan, s0: .empty, v3: .empty,
            corridor: V22DrivingCorridor(aimX: 0.72, bestScore: 0.7, frontImpactDisp: 0.2, frontBlocked: false, openSideSign: 1.0, valid: true),
            ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.72),
            navHint: 0.72, openSideSteer: 1.0, isInVehicle: true, isActiveMotionGoal: true,
            isBlockingInteractive: false, isLockpickHotwire: false, isLockpickLeft: false,
            allowExitVehicleByIntent: false, triTransitionBlocked: false, recentlyInVehicle: true,
            lowConfCaution: false, safetyBrakeActive: false, prevExecLy: 0.0, isMuted: { _ in false }
        )
        var act2 = V22ActionEnvelope(lx: 0.0, ly: 0.0, rx: 0.4, ry: -0.4, r2: 0.90, l2: 0.0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx2, action: &act2)
        XCTAssertEqual(act2.fsmOverride, "HIGHSPEED_CORNER_PREBRAKE")
        XCTAssertEqual(act2.r2, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(act2.l2, 0.28)
        XCTAssertLessThanOrEqual(act2.l2, 0.55)
        XCTAssertEqual(act2.rx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(act2.ry, 0.0, accuracy: 1e-6)
    }

    func testV3StageLockAntiRegressionAndSingleCoTConfig() {
        let planner = V22S2IntentPlanner(initialGoal: "steal_and_sell_car")
        planner.intentStageLockEnabled = true
        let t0: TimeInterval = 1000.0

        let inVehS1 = V22S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.92, 0.05, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.4, vehFrac: 0.2, lowerCenterVehFrac: 0.22,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: true,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 3.5, isDuplicateFrame: false, visionMs: 3.3
        )
        // Jump directly to drive_to_paynspray when inVehicle + GPS
        let snap1 = planner.update(s1: inVehS1, nowTs: t0, ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: true, hasMarkedSprayShop: true))
        XCTAssertEqual(snap1.activeNode.id, "drive_to_paynspray")
        XCTAssertEqual(planner.stageAuditSnapshot().regressionCount, 0)

        // Pitfall C check: generic menu screen (NOT Pay 'n' Spray sell menu) for 8s must NOT jump to sell_car_menu!
        let genericMenuS1 = V22S1Perception(
            state: .menu,
            stateProbs13: [0.92, 0, 0, 0.02, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_menu"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: false, roadFrac: 0, vehFrac: 0, lowerCenterVehFrac: 0,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 0.0, isDuplicateFrame: false, visionMs: 3.3
        )
        for step in 1...80 {
            let s = planner.update(s1: genericMenuS1, nowTs: t0 + Double(step) * 0.1, ruleHints: V22RuleHints(isPayNSpraySellMenu: false))
            XCTAssertEqual(s.activeNode.id, "drive_to_paynspray", "Generic menu must never falsely trigger sell_car_menu")
        }

        // Anti-regression stage lock: 3.0s of on_foot must NOT regress (< 4.5s threshold)!
        let onFootS1 = V22S1Perception(
            state: .onFoot,
            stateProbs13: [0, 0, 0, 0.05, 0.90, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_on_foot"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.3, vehFrac: 0.02, lowerCenterVehFrac: 0.01,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 1.5, isDuplicateFrame: false, visionMs: 3.3
        )
        var tCursor = t0 + 9.0
        for _ in 0..<30 {
            tCursor += 0.10
            let s = planner.update(s1: onFootS1, nowTs: tCursor, ruleHints: V22RuleHints(minimapVisible: true))
            XCTAssertEqual(s.activeNode.id, "drive_to_paynspray", "Stage lock must hold through <4.5s on_foot")
        }
        XCTAssertEqual(planner.stageAuditSnapshot().regressionCount, 0)

        // Continue another 2.0s (total 5.0s >= 4.5s) -> confirmed on_foot allows clean regression & increments regressionCount!
        var regressedSnap = snap1
        for _ in 0..<20 {
            tCursor += 0.10
            regressedSnap = planner.update(s1: onFootS1, nowTs: tCursor, ruleHints: V22RuleHints(minimapVisible: true))
        }
        XCTAssertEqual(regressedSnap.activeNode.id, "find_car")
        XCTAssertEqual(planner.stageAuditSnapshot().regressionCount, 1)

        // K1-K5 watchdog threshold verification (310 ticks * 0.20s = 62.0s)
        var wd = V3RuntimeWatchdogK1K5()
        for i in 0..<310 {
            _ = wd.update(
                nowTs: 2000.0 + Double(i) * 0.20, dtSec: 0.20, isDuplicateFrame: false,
                s1State: .inVehicle, motionEma: 0.2, zDelta: 0.005, waterFrac: 0.0,
                isInVehicle: true, engineConfirmedRunning: false,
                activeNodeId: "drive_to_paynspray", fsmOverride: "STUCK_REVERSE", humanTakeover: false
            )
        }
        XCTAssertTrue(wd.latest.k2Alert, "K2 must fire after >=60s zero displacement")
        XCTAssertTrue(wd.latest.k3Alert, "K3 must fire after >=8s unignited vehicle")
        XCTAssertTrue(wd.latest.k5Alert, "K5 must fire when single rule exceeds 50%")
        XCTAssertEqual(wd.latest.k5TopRule, "STUCK_REVERSE")

        // K4 25s water stall verification (130 ticks * 0.20s = 26.0s)
        for i in 0..<130 {
            _ = wd.update(
                nowTs: 2100.0 + Double(i) * 0.20, dtSec: 0.20, isDuplicateFrame: false,
                s1State: .inWater, motionEma: 1.5, zDelta: 0.02, waterFrac: 0.65,
                isInVehicle: false, engineConfirmedRunning: false,
                activeNodeId: "find_car", fsmOverride: "IN_WATER_SWIM", humanTakeover: false
            )
        }
        XCTAssertTrue(wd.latest.k4Alert, "K4 must fire after >=25s in water")

        // V3 Pure-CPU OCR QTE & Door-Menu / Sell-Car classification verification (P0 #190 fix)
        let clonerDoorLines = ["△ 複製鑰匙", "□ 破窗"]
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: clonerDoorLines), "key_cloner")
        XCTAssertTrue(SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: clonerDoorLines), "Smart-key door menu must be filtered from spinning R-stick")
        let clonerActiveLines = ["遙控器複製訊號對齊"]
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: clonerActiveLines), "key_cloner")
        XCTAssertFalse(SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: clonerActiveLines), "Active signal-alignment QTE must NOT be filtered as door menu")
        XCTAssertTrue(MenuIntentVLMOnlyGate.isPayNSpraySellMenu(["給點顏色噴漆店", "出售載具 $4,500"]))
    }

    func testV3MapSearchCollapsedRailZeroLoopAndStage4TimeoutGuard() {
        // 1. Exact Run-1 (#196) scenario: expanded at 搶劫(2) -> dpad_left -> collapsed rail -> dpad_down×3 -> 載具(5) -> dpad_right!
        let catalog = GTA6MenuShopCatalog.defaultSeeded()
        let target = catalog.resolveQuery("給點顏色噴漆店")
        XCTAssertEqual(target.categoryIndex, 5, "給點顏色噴漆店 must resolve to category index 5 (載具)")

        // Step 1: Expanded inside 搶劫(2), focus in list (`inRailMode=false`) -> must press dpad_left & remember rail index 2!
        let vlmRobbery = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "便利商店")
        let d1 = VLMMapSearchDecisionEngine.decideNextStep(
            catalog: catalog, target: target, vlm: vlmRobbery,
            ocrLines: ["設定目的地", "關閉選單", "搶劫", "便利商店"],
            currentPhase: .navigatingCategory, inRailMode: false, enteredBranchList: false,
            waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "便利商店",
            detectedFocusOnRail: false, lastKnownRailIndex: nil
        )
        XCTAssertEqual(d1.action, "dpad_left")
        XCTAssertTrue(d1.inRailMode)
        XCTAssertEqual(d1.updatedRailIndex, 2)

        // Steps 2..4: Sidebar collapsed (`!sidebarExpanded`) on rail -> MUST press dpad_down×3 (2->3->4->5), NEVER dpad_right!
        let vlmCollapsed = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: false)
        var curRail = d1.updatedRailIndex
        var curInRail = d1.inRailMode
        for expectedIdx in [3, 4, 5] {
            let stepDec = VLMMapSearchDecisionEngine.decideNextStep(
                catalog: catalog, target: target, vlm: vlmCollapsed,
                ocrLines: ["設定目的地", "重新置中", "2D 視角"],
                currentPhase: .navigatingCategory, inRailMode: curInRail, enteredBranchList: false,
                waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "",
                detectedFocusOnRail: true, lastKnownRailIndex: curRail
            )
            XCTAssertEqual(stepDec.action, "dpad_down", "Must step down collapsed rail toward 載具(5) without pressing dpad_right")
            XCTAssertTrue(stepDec.inRailMode)
            XCTAssertEqual(stepDec.updatedRailIndex, expectedIdx)
            curRail = stepDec.updatedRailIndex
            curInRail = stepDec.inRailMode
        }

        // Step 5: Now at rail index 5 == target.categoryIndex (載具) -> press dpad_right to expand 載具!
        let d5 = VLMMapSearchDecisionEngine.decideNextStep(
            catalog: catalog, target: target, vlm: vlmCollapsed,
            ocrLines: ["設定目的地", "重新置中", "2D 視角"],
            currentPhase: .navigatingCategory, inRailMode: curInRail, enteredBranchList: false,
            waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "",
            detectedFocusOnRail: true, lastKnownRailIndex: curRail
        )
        XCTAssertEqual(d5.action, "dpad_right", "Must expand sidebar immediately upon reaching target rail index 5 (載具)")
        XCTAssertFalse(d5.inRailMode)
        XCTAssertEqual(d5.updatedRailIndex, 5)

        // 2. Stage 4 (`mark_paynspray_map`) timeout guard: must NOT jump to Stage 5 while `isMapSearchRunning == true`!
        let planner = V22S2IntentPlanner(initialGoal: "steal_and_sell_car")
        let t0: TimeInterval = 5000.0
        let inVehNoGPS = V22S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.94, 0.03, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.4, vehFrac: 0.2, lowerCenterVehFrac: 0.24,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 0.2, isDuplicateFrame: false, visionMs: 3.3
        )
        let sInit = planner.update(s1: inVehNoGPS, nowTs: t0, ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: false, hasMarkedSprayShop: false, isMapSearchRunning: true))
        XCTAssertEqual(sInit.activeNode.id, "mark_paynspray_map")
        XCTAssertEqual(sInit.activeNode.timeoutSec, 75.0, accuracy: 0.1)

        // Even at elapsed = 60s and 85s while `isMapSearchRunning == true`, MUST remain on `mark_paynspray_map`!
        let sAt85 = planner.update(s1: inVehNoGPS, nowTs: t0 + 85.0, ruleHints: V22RuleHints(minimapVisible: false, gpsDetected: false, hasMarkedSprayShop: false, isMapSearchRunning: true))
        XCTAssertEqual(sAt85.activeNode.id, "mark_paynspray_map", "Stage 4 must NEVER timeout while VLM map search is still running")
    }

    func testV3CorridorAvoidBrakeEscalatesToCounterSteerReverseAndPullout() {
        let engine = V22RuleEngine()
        let planner = V22S2IntentPlanner(initialGoal: "steal_and_sell_car")
        let drivingPlan = planner.snapshot()

        // Car nose wedged against left concrete divider; open road is on the right (openSideSign = +1.0)
        let blockedCorridor = V22DrivingCorridor(
            aimX: 0.72, bestScore: 0.65, frontImpactDisp: 0.85,
            frontBlocked: true, openSideSign: 1.0, valid: true
        )
        let fastBlockedS1 = V22S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.94, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.12, depthClearanceCenter: 0.14, depthClearanceRight: 0.65,
            roadCenterX: 0.6, hasRoad: true, roadFrac: 0.35, vehFrac: 0.25, lowerCenterVehFrac: 0.28,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0.2, hasGpsAux: true,
            visionStuckProb: 0.05, nearestVehicle: nil, detections: [], motionEma: 5.0, isDuplicateFrame: false, visionMs: 3.3
        )
        let hints = V22RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.2)

        func makeCtx(nowTs: TimeInterval, dt: TimeInterval) -> V22RuleContext {
            V22RuleContext(
                nowTs: nowTs, dtStep: dt, s1: fastBlockedS1, s2: drivingPlan, s0: .empty, v3: .empty,
                corridor: blockedCorridor, ruleHints: hints,
                navHint: 0.2, openSideSteer: 1.0, isInVehicle: true, isActiveMotionGoal: true,
                isBlockingInteractive: false, isLockpickHotwire: false, isLockpickLeft: false,
                allowExitVehicleByIntent: false, triTransitionBlocked: false, recentlyInVehicle: true,
                lowConfCaution: false, safetyBrakeActive: false, prevExecLy: 0.0, isMuted: { _ in false }
            )
        }

        // Tick 1 (accum=0.20s < 0.60s): standard forward avoid-brake with positive openSide steer (+0.85)
        var ctx = makeCtx(nowTs: 200.0, dt: 0.20)
        var act = V22ActionEnvelope(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.8, l2: 0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.fsmOverride, "CORRIDOR_AVOID_BRAKE")
        XCTAssertEqual(act.l2, 0.65, accuracy: 0.01)
        XCTAssertEqual(act.r2, 0.0, accuracy: 0.001)
        XCTAssertGreaterThan(act.lx, 0.80, "Under 0.6s should brake & swerve toward openSide (+0.85)")

        // Tick 2 (accum=0.40s < 0.60s): still CORRIDOR_AVOID_BRAKE
        ctx = makeCtx(nowTs: 200.2, dt: 0.20)
        act = V22ActionEnvelope(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.8, l2: 0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.fsmOverride, "CORRIDOR_AVOID_BRAKE")

        // Tick 3 (accum=0.60s >= 0.60s): commits 1.1s CORRIDOR_CRASH_REVERSE with COUNTER-STEER (-openSide * 0.85), cruise floor exempted!
        ctx = makeCtx(nowTs: 200.4, dt: 0.20)
        act = V22ActionEnvelope(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.8, l2: 0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.fsmOverride, "CORRIDOR_CRASH_REVERSE")
        XCTAssertEqual(act.l2, 0.78, accuracy: 0.01)
        XCTAssertEqual(act.r2, 0.0, accuracy: 0.001, "V22CruiseThrottleFloorRule must exempt CORRIDOR_CRASH_REVERSE")
        XCTAssertLessThan(act.lx, -0.80, "Crash reverse MUST counter-steer (-openSide * 0.85) so nose swings toward open road!")

        // Mid-reverse (200.4 + 0.50 = 200.90 < 201.50): stays committed to CORRIDOR_CRASH_REVERSE
        ctx = makeCtx(nowTs: 200.9, dt: 0.10)
        act = V22ActionEnvelope(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.8, l2: 0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.fsmOverride, "CORRIDOR_CRASH_REVERSE")
        XCTAssertLessThan(act.lx, -0.80)
        XCTAssertEqual(act.r2, 0.0, accuracy: 0.001)

        // After 1.1s reverse (200.4 + 1.15 = 201.55 < 202.30): transitions to 0.8s CORRIDOR_CRASH_PULLOUT (+openSide * 0.72)
        ctx = makeCtx(nowTs: 201.55, dt: 0.10)
        act = V22ActionEnvelope(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.0, l2: 0, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.fsmOverride, "CORRIDOR_CRASH_PULLOUT")
        XCTAssertEqual(act.r2, 0.52, accuracy: 0.01)
        XCTAssertEqual(act.l2, 0.0, accuracy: 0.001)
        XCTAssertGreaterThan(act.lx, 0.70, "Pullout align must steer forward toward open road (+openSide * 0.72)")
    }

    func testV3DoorLockpickPostTriProbeAndNoMinimapCircleImmunity() {
        // 1. OCR Traditional Chinese keyword coverage (#216)
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["勾門鎖", "旋轉找正確位置"]), "lockpick_r")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["保持不動", "鎖芯微調"]), "lockpick_r")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["複製鑰匙", "對齊頻率"]), "key_cloner")

        // 2. Live `v3_door_now.jpg` scenario (#219): after 1.25s `ENTER_CAR_HOLD_TRI`, even when `s1.qte == .none`,
        // `minimapVisible == true`, `OCR == []`, `redGlowRatio == 0.0`, at +0.85s pipeline MUST emit `QTE_HOTWIRE_R`
        // with active `(RX, RY)` sweep (`LX=0, LY=0, buttons=0`)!
        let pipeline = WorldModelV22Pipeline()
        pipeline.resetSession()
        let enterPlanner = V22S2IntentPlanner(initialGoal: "steal_and_sell_car")
        enterPlanner.advanceToNode(id: "enter_and_hotwire", reason: "test_door_probe", nowTs: 1000.0)
        let enterPlan = enterPlanner.snapshot()
        let closeCarDet = V22DetBox(label: "vehicle", classIndex: 0, cx: 0.5, cy: 0.55, w: 0.55, h: 0.45, confidence: 0.90)
        let doorS1 = V22S1Perception(
            state: .onFoot,
            stateProbs13: [0, 0, 0, 0.05, 0.90, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_on_foot"], qte: .none, qteConfidence: 0.0,
            depthClearanceLeft: 0.6, depthClearanceCenter: 0.20, depthClearanceRight: 0.6,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.25, vehFrac: 0.35, lowerCenterVehFrac: 0.04,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0.1, nearestVehicle: closeCarDet, detections: [closeCarDet],
            motionEma: 0.1, isDuplicateFrame: false, visionMs: 3.0
        )
        let emptyHintsMinimapVisible = V22RuleHints(
            redGlowRatio: 0.0, activeQTEType: "", minimapVisible: true,
            isKeyClonerDoorMenu: false, isLockedDoorPrompt: false
        )

        // Hold △ across 1.30s (13 ticks of 0.10s) to complete `ENTER_CAR_HOLD_TRI`
        var t: TimeInterval = 1000.0
        var sawHoldTri = false
        for _ in 0..<14 {
            t += 0.10
            let out = pipeline.arbitrateFSM(
                s2: enterPlan, s1: doorS1, s0: .empty, navHint: 0, v3: .empty,
                corridor: .empty, pitchLiftRY: 0, nowTs: t, humanTakeover: false,
                totalAneMs: 5.0, ruleHints: emptyHintsMinimapVisible
            )
            if out.fsmOverride == "ENTER_CAR_HOLD_TRI" { sawHoldTri = true }
        }
        XCTAssertTrue(sawHoldTri, "Must execute ENTER_CAR_HOLD_TRI before door lockpick probe")

        // Advance +0.90s after △ completion with STILL `minimapVisible=true, s1.qte=.none, OCR=[], redGlow=0.0`!
        var probeOut: V22PipelineOutput?
        for _ in 0..<12 {
            t += 0.10
            probeOut = pipeline.arbitrateFSM(
                s2: enterPlan, s1: doorS1, s0: .empty, navHint: 0, v3: .empty,
                corridor: .empty, pitchLiftRY: 0, nowTs: t, humanTakeover: false,
                totalAneMs: 5.0, ruleHints: emptyHintsMinimapVisible
            )
        }
        XCTAssertEqual(probeOut?.fsmOverride, "QTE_HOTWIRE_R", "0.8s after △ hold MUST proactively start QTE_HOTWIRE_R even when minimap is visible & s1.qte==none!")
        let rMag = hypot(Double(probeOut?.rx ?? 0), Double(probeOut?.ry ?? 0)) / 32767.0
        XCTAssertGreaterThan(rMag, 0.50, "Right stick (R) MUST actively sweep during door lockpick!")
        XCTAssertEqual(probeOut?.lx ?? 99, 0, "Left stick LX must be 0 during door lockpick")
        XCTAssertEqual(probeOut?.ly ?? 99, 0, "Left stick LY must be 0 during door lockpick")
        XCTAssertEqual(probeOut?.buttons ?? 99, 0, "No buttons (no △/○) may be pressed during door lockpick")

        // 3. No-minimap lockpick immunity (#216): 5.0 seconds with `minimapVisible == false` MUST NEVER press ○ or zero RX/RY!
        let noMinimapLockpickHints = V22RuleHints(
            redGlowRatio: 0.009, activeQTEType: "lockpick_r", minimapVisible: false
        )
        for _ in 0..<100 {
            t += 0.05 // 5.0s total (> 2.2s V22NoMinimapMenuEscapeRule threshold!)
            let out = pipeline.arbitrateFSM(
                s2: enterPlan, s1: doorS1, s0: .empty, navHint: 0, v3: .empty,
                corridor: .empty, pitchLiftRY: 0, nowTs: t, humanTakeover: false,
                totalAneMs: 5.0, ruleHints: noMinimapLockpickHints
            )
            XCTAssertEqual(out.fsmOverride, "QTE_HOTWIRE_R", "V22NoMinimapMenuEscapeRule & V22StaticSceneNudgeRule must NEVER hijack lockpick QTE")
            XCTAssertEqual(out.buttons & UInt32(CB_BTN_CIRCLE), 0, "Must NEVER press ○ to cancel lockpick during 5s no-minimap close-up!")
            let mag = hypot(Double(out.rx), Double(out.ry)) / 32767.0
            XCTAssertGreaterThan(mag, 0.40, "Right stick (R) must never be zeroed during no-minimap lockpick QTE!")
        }

        // 4. `enter_and_hotwire` timeout = 30s and paused during active QTE (#216)
        let planner = V22S2IntentPlanner(initialGoal: "steal_and_sell_car")
        planner.advanceToNode(id: "enter_and_hotwire", reason: "test_lockpick_timeout", nowTs: 6000.0)
        let s3Start = planner.snapshot()
        XCTAssertEqual(s3Start.activeNode.id, "enter_and_hotwire")
        XCTAssertEqual(s3Start.activeNode.timeoutSec, 30.0, accuracy: 0.1)
        var s3Snap = s3Start
        for step in 1...400 {
            s3Snap = planner.update(
                s1: doorS1,
                nowTs: 6000.0 + Double(step) * 0.1, // 40.0s elapsed > 30s timeout!
                ruleHints: noMinimapLockpickHints
            )
        }
        XCTAssertEqual(s3Snap.activeNode.id, "enter_and_hotwire", "Stage 3 timeout must pause during active QTE and never drop back to find_car")

        // 5. `V22CircularStickQTE` relaxed abort thresholds (#219): 1.85 rev (666°), 12.5s timeout, 0.007 approachThreshold
        var qte = V22CircularStickQTE()
        _ = qte.step(dt: 0.05, redGlow: 0.008) // >= 0.007 dark-garage threshold
        XCTAssertEqual(qte.phase, .fineApproach, "Dark garage redGlow=0.008 must trigger fineApproach (>= 0.007)")
    }

    func testV3OptionAUpperHoodShieldAndConceptCCalibrationAndOpenHighwayBrakeGuard() {
        // 1. Concept A: Tight hatchback `0802` open road (upperHood = 0.74/0.89/0.77) -> SAFE 0.0%
        let riskOpen0802 = WorldModelV22Pipeline.computeConceptARiskScore(
            uL: 0.74, uC: 0.89, uR: 0.77,
            vL: 0.0, vC: 0.0, vR: 0.0,
            oodConf: 0.91, rawFrameDiff: 4.5, driveGate: 1.0
        )
        XCTAssertEqual(riskOpen0802, 0.0, accuracy: 1e-6, "Open highway above ego roof must report 0% collision risk")

        // 2. Concept A: Held-out T-Bone crash `t=58.32s` (upperHood = 0.09/0.02/0.36) -> COLLISION 100.0%
        let riskTBone58 = WorldModelV22Pipeline.computeConceptARiskScore(
            uL: 0.09, uC: 0.02, uR: 0.36,
            vL: 0.0, vC: 0.0, vR: 0.0,
            oodConf: 0.83, rawFrameDiff: 2.0, driveGate: 1.0
        )
        XCTAssertEqual(riskTBone58, 1.0, accuracy: 1e-6, "T-bone crash with Upper-Hood C=0.02 must trigger 100% collision alert")

        // 3. Concept A: 1-frame cinematic crash-cam cut (`rawFrameDiff = 50.0`) -> >= 0.65 alert even if replay angle opens up
        let riskCrashCut = WorldModelV22Pipeline.computeConceptARiskScore(
            uL: 0.53, uC: 0.50, uR: 0.52,
            vL: 0.0, vC: 0.0, vR: 0.0,
            oodConf: 0.36, rawFrameDiff: 50.0, driveGate: 1.0
        )
        XCTAssertGreaterThanOrEqual(riskCrashCut, 0.85, "1-frame crash-cam cut (fdiff=50) + low OOD must trigger immediate alert")

        // 4. Concept C: Post-hoc variance temperature `T_var = 12.478` breaks 99% saturation monotonically
        let cal985 = WorldModelV22Pipeline.calibrateActConf(0.985)
        let cal950 = WorldModelV22Pipeline.calibrateActConf(0.950)
        XCTAssertEqual(cal985, 0.828, accuracy: 0.01)
        XCTAssertEqual(cal950, 0.527, accuracy: 0.01)
        XCTAssertLessThan(cal950, cal985)

        // 5. Open-Highway Phantom L2 Brake Guard (`assist.anti_spurious_reverse` + Upper-Hood):
        // Even if lower-center depth reads ego hatchback `0.13` and poisoned V3 outputs `L2 = 0.93`,
        // Upper-Hood `0.89` + Concept A risk `0.00` on straight road (`navHint = 0.0`) must drop phantom L2 -> 0.0!
        let engine = V22RuleEngine()
        let drivingPlan = V22S2PlanSnapshot(
            goalText: "steal_and_sell_car",
            presetKey: "steal_and_sell_car",
            chain: V22S2IntentPlanner.chainForPreset("steal_and_sell_car"),
            activeIndex: 4,
            activeNode: V22S2IntentPlanner.chainForPreset("steal_and_sell_car")[4],
            elapsedInNodeSec: 12.0, stallSec: 0.0, lastProgress: .continue, cycleCount: 0, statusNoteZh: "drive"
        )
        let tightHatchS1 = V22S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.95, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"],
            qte: .none, qteConfidence: 0.0,
            depthClearanceLeft: 0.59, depthClearanceCenter: 0.13, depthClearanceRight: 0.50,
            upperHoodClearanceLeft: 0.74, upperHoodClearanceCenter: 0.89, upperHoodClearanceRight: 0.77,
            rawFrameDiff: 4.0,
            roadCenterX: 0.0, hasRoad: true, roadFrac: 0.45, vehFrac: 0.25,
            lowerCenterVehFrac: 0.45, waterFrac: 0.0, bottomRightPromptBrightFrac: 0.0,
            navSteerAux: 0.0, hasGpsAux: false, visionStuckProb: 0.01,
            nearestVehicle: nil, detections: [], motionEma: 5.5, isDuplicateFrame: false, visionMs: 3.4
        )
        var ctx = V22RuleContext(
            nowTs: 200.0, dtStep: 0.033, s1: tightHatchS1, s2: drivingPlan, s0: .empty, v3: .empty,
            corridor: V22DrivingCorridor(aimX: 0.0, bestScore: 0.85, frontImpactDisp: 0.2, frontBlocked: false, openSideSign: 1.0, valid: true),
            ruleHints: V22RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.0),
            navHint: 0.0, openSideSteer: 1.0, isInVehicle: true, isActiveMotionGoal: true,
            isBlockingInteractive: false, isLockpickHotwire: false, isLockpickLeft: false,
            allowExitVehicleByIntent: false, triTransitionBlocked: false, recentlyInVehicle: true,
            lowConfCaution: false, safetyBrakeActive: false, prevExecLy: 0.0, isMuted: { _ in false }
        )
        var act = V22ActionEnvelope(lx: 0.0, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.93, buttonsMask: 0, fsmOverride: "NONE")
        _ = engine.evaluateActionPipeline(context: &ctx, action: &act)
        XCTAssertEqual(act.l2, 0.0, accuracy: 1e-6, "Open Upper-Hood highway guard must drop poisoned V3 phantom L2=0.93!")
        XCTAssertGreaterThanOrEqual(act.r2, 0.40, "Cruise floor should restore forward throttle once phantom L2 is dropped")
    }
}
