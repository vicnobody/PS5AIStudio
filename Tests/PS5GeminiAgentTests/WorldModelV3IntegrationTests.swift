import CLibChiaki
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

final class WorldModelV3IntegrationTests: XCTestCase {
    private let projectDir = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"

    private func runOnMainActorSync<T: Sendable>(_ body: @MainActor @Sendable () throws -> T) throws -> T {
        if Thread.isMainThread {
            return try MainActor.assumeIsolated(body)
        }
        var box: Result<T, Error>?
        DispatchQueue.main.sync {
            box = Result { try MainActor.assumeIsolated(body) }
        }
        return try box!.get()
    }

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
        let projURL = URL(fileURLWithPath: projectDir)
        let preferredVis = projURL.appendingPathComponent("world_model/v3_trained/coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc")
        let legacyVis = projURL.appendingPathComponent("world_model_v1/v3_trained/coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc")
        let v3Vis = FileManager.default.fileExists(atPath: preferredVis.path) ? preferredVis : legacyVis
        try XCTSkipUnless(FileManager.default.fileExists(atPath: v3Vis.path), "V3 mlmodelc not present")

        let expectedBundle = WorldModelV3Pipeline.resolveModelBundle(projectDir: projectDir)
        let pipe = WorldModelV3Pipeline()
        pipe.preferredComputeUnits = .cpuAndNeuralEngine
        try pipe.loadSyncIfNeeded(projectDir: projectDir)

        XCTAssertTrue(pipe.isLoaded, "V3 models should load cleanly")
        XCTAssertTrue(pipe.isV3ModelLoaded, "Pipeline should auto-detect and load V3/V3.3 architecture models")
        XCTAssertEqual(pipe.modelVersionTag, expectedBundle.modelVersion)
        pipe.setGoal("steal_and_sell_car")

        var aneTimes: [Double] = []
        var lastOut: V3PipelineOutput = .empty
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
                ruleHints: V3RuleHints(minimapVisible: true, gpsDetected: true, navSteer: 0.12),
                frameId: UInt64(i + 1)
            )
            XCTAssertTrue(out.valid, "Step \(i) must produce valid V3 output")
            XCTAssertEqual(out.fsmOverride, "NONE", "Pure V3.3 pipeline must emit fsmOverride=NONE with zero legacy rules")
            XCTAssertTrue(out.ruleAudit.firedRules.isEmpty, "Zero legacy rules may fire in WorldModelV3Pipeline")
            XCTAssertEqual(out.ruleAudit.actionSource, "ml")
            XCTAssertFalse(out.s0.rawLx.isNaN || out.s0.rawR2.isNaN, "S0 controls must be finite")
            XCTAssertFalse(out.s0.memHitProb.isNaN || out.s0.stageDoneProb.isNaN, "V3 memory/stage heads must be finite")
            XCTAssertTrue(out.egoSpeed.isFinite && out.closingRateC.isFinite && out.flowMagMean.isFinite, "V3.3 egoSpeed/closingRateC/flowMagMean must be finite")
            XCTAssertEqual(out.depthCue6.count, 6, "depthCue6 must always have 6 elements")
            XCTAssertTrue(out.depthCue6.allSatisfy(\.isFinite), "depthCue6 elements must all be finite")
            XCTAssertEqual(out.s1.corridorDepth9.count, 9)
            XCTAssertEqual(out.s1.corridorRoad9.count, 9)
            XCTAssertEqual(out.modelVersion, expectedBundle.modelVersion)
            XCTAssertEqual(out.s0.memTargetBearing.count, 2)
            XCTAssertEqual(out.s0.camPose.count, 3)
            if i >= 5 {
                aneTimes.append(out.s1.visionMs + out.s0.wmMs)
            }
            lastOut = out
        }

        // Also test shadow perception path (P0 human takeover) under V3/V3.3 contract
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
        XCTAssertEqual(status["modelVersion"] as? String, expectedBundle.modelVersion)
        XCTAssertEqual(status["isV3"] as? Bool, true)
        XCTAssertTrue((status["egoSpeed"] as? Double)?.isFinite == true)
        XCTAssertTrue((status["closingRateC"] as? Double)?.isFinite == true)
        XCTAssertTrue((status["flowMagMean"] as? Double)?.isFinite == true)
        XCTAssertEqual((status["depthCue6"] as? [Double])?.count, 6)
        XCTAssertTrue((status["depthCue6"] as? [Double])?.allSatisfy(\.isFinite) == true)
        XCTAssertTrue((status["rawNeuralRiskProb"] as? Double)?.isFinite == true)
        XCTAssertTrue((status["visionMs"] as? Double)?.isFinite == true)
        XCTAssertTrue((status["wmMs"] as? Double)?.isFinite == true)
        XCTAssertEqual(status["vlmAssistEnabled"] as? Bool, true)
        XCTAssertEqual(status["vlmMapAndSellOnly"] as? Bool, true)
        XCTAssertEqual(status["intentStageLockEnabled"] as? Bool, true)
        let ruleEngineDict = try XCTUnwrap(status["ruleEngine"] as? [String: Any])
        XCTAssertEqual(ruleEngineDict["retiredToMinimalFSM"] as? Bool, true)
        XCTAssertEqual((ruleEngineDict["rules"] as? [Any])?.count, 0)
        XCTAssertEqual(ruleEngineDict["totalEvalFrames"] as? Int, 0)
        XCTAssertNotNil(status["watchdogK1K5"] as? [String: Any])
        XCTAssertNotNil(status["stageTransitions"] as? [[String: Any]])
        XCTAssertNotNil(status["stageRegressionCount"] as? Int)
        if let wd = status["watchdogK1K5"] as? [String: Any],
           let k1 = wd["k1"] as? [String: Any] {
            XCTAssertEqual(k1["rawVideoAvailable"] as? Bool, false, "K1 must honestly report rawVideoAvailable=false until dual-track raw.mp4 exists")
        } else {
            XCTFail("watchdogK1K5.k1 missing from /api/v3/status payload")
        }
    }

    func testPureV33PipelineZeroLegacyRulesAndContinuousOCRDefaultOff() throws {
        // 1. Verify retired ruleEngine facade has 0 legacy rules and 0 eval frames
        let pipe = WorldModelV3Pipeline()
        XCTAssertTrue(pipe.ruleEngine.statusEntries().isEmpty)
        XCTAssertFalse(pipe.ruleEngine.setMode(ruleId: "assist.sem_depth_corridor", mode: .active))
        let reStatus = pipe.ruleEngine.statusDictionary()
        XCTAssertEqual(reStatus["retiredToMinimalFSM"] as? Bool, true)
        XCTAssertEqual(reStatus["totalEvalFrames"] as? Int, 0)
        XCTAssertEqual((reStatus["rules"] as? [Any])?.count, 0)
        XCTAssertEqual(pipe.ruleLoopBreakerCount, 0)
        XCTAssertEqual(pipe.lastBrokenRule, "")

        // 2. Verify continuous background OCR defaults strictly to OFF (`v3ContinuousOCREnabled == false`)
        //    and `startAI()` does NOT spawn continuous `VNRecognizeTextRequest` polling!
        let projDir = self.projectDir
        let ocrSnapshot = try runOnMainActorSync { () -> (defaultEnabled: Bool, loopBeforeStart: Bool, loopAfterStart: Bool, legacyEnabled: Bool, fsmActiveAfterStart: Bool) in
            let model = NativePS5StudioModel(initialGoal: "steal_and_sell_car", startBackgroundServices: false)
            let defaultEnabled = model.v3ContinuousOCREnabled
            let loopBefore = model.isV3ContinuousOCRLoopActive
            let legacyEnabled = model.legacyRuleBasedEnabled
            // Ensure MinimalFSM initializes against repo config/fsm before startAI
            model.minimalFSM.ensureInitialized(projectDir: projDir)
            _ = model.minimalFSM.loadDefaultBundle(projectDir: projDir, entrySkill: "main_loop", dryRun: false)
            model.startAI(skipPauseToPlan: true)
            let loopAfterStart = model.isV3ContinuousOCRLoopActive
            let fsmActive = model.minimalFSM.isActive
            model.stopAI(cancelMapSearch: true)
            return (defaultEnabled, loopBefore, loopAfterStart, legacyEnabled, fsmActive)
        }
        XCTAssertFalse(ocrSnapshot.defaultEnabled, "v3ContinuousOCREnabled must default to false (0% background OCR CPU)")
        XCTAssertFalse(ocrSnapshot.loopBeforeStart, "OCR loop must be inactive before startAI")
        XCTAssertFalse(ocrSnapshot.loopAfterStart, "startAI() must NOT start continuous background OCR while v3ContinuousOCREnabled == false")
        XCTAssertFalse(ocrSnapshot.legacyEnabled, "legacyRuleBasedEnabled must default to false")
        XCTAssertTrue(ocrSnapshot.fsmActiveAfterStart, "MinimalFSM should be active during AI run")
    }

    func testV3StageLockAntiRegressionAndSingleCoTConfig() {
        let planner = V3S2IntentPlanner(initialGoal: "steal_and_sell_car")
        planner.intentStageLockEnabled = true
        let t0: TimeInterval = 1000.0

        let inVehS1 = V3S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.92, 0.05, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.4, vehFrac: 0.2, lowerCenterVehFrac: 0.22,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: true,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 3.5, isDuplicateFrame: false, visionMs: 3.3
        )
        // Jump directly to drive_to_paynspray when inVehicle + GPS
        let snap1 = planner.update(s1: inVehS1, nowTs: t0, ruleHints: V3RuleHints(minimapVisible: true, gpsDetected: true, hasMarkedSprayShop: true))
        XCTAssertEqual(snap1.activeNode.id, "drive_to_paynspray")
        XCTAssertEqual(planner.stageAuditSnapshot().regressionCount, 0)

        // Pitfall C check: generic menu screen (NOT Pay 'n' Spray sell menu) for 8s must NOT jump to sell_car_menu!
        let genericMenuS1 = V3S1Perception(
            state: .menu,
            stateProbs13: [0.92, 0, 0, 0.02, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_menu"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: false, roadFrac: 0, vehFrac: 0, lowerCenterVehFrac: 0,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 0.0, isDuplicateFrame: false, visionMs: 3.3
        )
        for step in 1...80 {
            let s = planner.update(s1: genericMenuS1, nowTs: t0 + Double(step) * 0.1, ruleHints: V3RuleHints(isPayNSpraySellMenu: false))
            XCTAssertEqual(s.activeNode.id, "drive_to_paynspray", "Generic menu must never falsely trigger sell_car_menu")
        }

        // Anti-regression stage lock: 3.0s of on_foot must NOT regress (< 4.5s threshold)!
        let onFootS1 = V3S1Perception(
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
            let s = planner.update(s1: onFootS1, nowTs: tCursor, ruleHints: V3RuleHints(minimapVisible: true))
            XCTAssertEqual(s.activeNode.id, "drive_to_paynspray", "Stage lock must hold through <4.5s on_foot")
        }
        XCTAssertEqual(planner.stageAuditSnapshot().regressionCount, 0)

        // Continue another 2.0s (total 5.0s >= 4.5s) -> confirmed on_foot allows clean regression & increments regressionCount!
        var regressedSnap = snap1
        for _ in 0..<20 {
            tCursor += 0.10
            regressedSnap = planner.update(s1: onFootS1, nowTs: tCursor, ruleHints: V3RuleHints(minimapVisible: true))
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

        // One-shot OCR classifier helper verification
        let clonerDoorLines = ["△ 複製鑰匙", "□ 破窗"]
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: clonerDoorLines), "key_cloner")
        XCTAssertTrue(V3OCRPromptClassifier.isKeyClonerDoorMenu(ocrLines: clonerDoorLines), "Smart-key door menu must be filtered from spinning R-stick")
        let clonerActiveLines = ["遙控器複製訊號對齊"]
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: clonerActiveLines), "key_cloner")
        XCTAssertFalse(V3OCRPromptClassifier.isKeyClonerDoorMenu(ocrLines: clonerActiveLines), "Active signal-alignment QTE must NOT be filtered as door menu")
        XCTAssertTrue(V3OCRPromptClassifier.isPayNSpraySellMenu(["給點顏色噴漆店", "出售載具 $4,500"]))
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
        let planner = V3S2IntentPlanner(initialGoal: "steal_and_sell_car")
        let t0: TimeInterval = 5000.0
        let inVehNoGPS = V3S1Perception(
            state: .inVehicle,
            stateProbs13: [0, 0, 0, 0.94, 0.03, 0, 0, 0, 0, 0, 0, 0, 0],
            activeStates: ["is_in_vehicle"], qte: .none, qteConfidence: 0,
            depthClearanceLeft: 0.7, depthClearanceCenter: 0.7, depthClearanceRight: 0.7,
            roadCenterX: 0, hasRoad: true, roadFrac: 0.4, vehFrac: 0.2, lowerCenterVehFrac: 0.24,
            waterFrac: 0, bottomRightPromptBrightFrac: 0, navSteerAux: 0, hasGpsAux: false,
            visionStuckProb: 0, nearestVehicle: nil, detections: [], motionEma: 0.2, isDuplicateFrame: false, visionMs: 3.3
        )
        let sInit = planner.update(s1: inVehNoGPS, nowTs: t0, ruleHints: V3RuleHints(minimapVisible: true, gpsDetected: false, hasMarkedSprayShop: false, isMapSearchRunning: true))
        XCTAssertEqual(sInit.activeNode.id, "mark_paynspray_map")
        XCTAssertEqual(sInit.activeNode.timeoutSec, 75.0, accuracy: 0.1)

        // Even at elapsed = 60s and 85s while `isMapSearchRunning == true`, MUST remain on `mark_paynspray_map`!
        let sAt85 = planner.update(s1: inVehNoGPS, nowTs: t0 + 85.0, ruleHints: V3RuleHints(minimapVisible: false, gpsDetected: false, hasMarkedSprayShop: false, isMapSearchRunning: true))
        XCTAssertEqual(sAt85.activeNode.id, "mark_paynspray_map", "Stage 4 must NEVER timeout while VLM map search is still running")
    }
}
