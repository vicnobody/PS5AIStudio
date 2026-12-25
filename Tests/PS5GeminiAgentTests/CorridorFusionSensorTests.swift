#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import CoreML
import CoreVideo
import Foundation
@testable import PS5GeminiAgent

final class CorridorFusionSensorTests: XCTestCase {
    private final class DummyMatcher: MinimalCVMatcher {
        func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
    }

    private func makeBGRAPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            memset(base, 0, CVPixelBufferGetBytesPerRow(buffer) * height)
        }
        return buffer
    }

    private func paintBGRARect(
        _ pb: CVPixelBuffer,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        r: UInt8,
        g: UInt8,
        b: UInt8
    ) {
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        for y in max(0, y0)..<min(h, y1) {
            let row = y * bpr
            for x in max(0, x0)..<min(w, x1) {
                let off = row + x * 4
                ptr[off] = b
                ptr[off + 1] = g
                ptr[off + 2] = r
                ptr[off + 3] = 255
            }
        }
    }

    func testComputeCorridorDepth9CenterObstacleAndNilDefault() throws {
        // 1. Nil input must return safe 9x0.85 default
        let nilBins = WorldModelV3Pipeline.computeCorridorDepth9(nil)
        XCTAssertEqual(nilBins.count, 9)
        for v in nilBins {
            XCTAssertEqual(v, 0.85, accuracy: 1e-6)
        }

        // 2. Synthetic [1, 1, 144, 256] FP16 depth array: open background (nearness = 0.12 -> clearance 0.88),
        //    close obstacle (nearness = 0.90 -> clearance 0.10) in center bin 4 (x in [45%..55%], y in [30%..55%]).
        let h = 144
        let w = 256
        let depthArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let ptr = depthArr.dataPointer.bindMemory(to: Float16.self, capacity: depthArr.count)
        let sH = depthArr.strides[2].intValue
        let sW = depthArr.strides[3].intValue

        for y in 0..<h {
            let row = y * sH
            for x in 0..<w {
                ptr[row + x * sW] = Float16(0.12)
            }
        }

        // Paint obstacle across bin 4 horizontal span within upper-hood band y in [30%..55%]
        let xMin = Int(Double(w) * 0.05)
        let xMax = Int(Double(w) * 0.95)
        let spanX = xMax - xMin
        let bin4X0 = xMin + (4 * spanX) / 9
        let bin4X1 = xMin + (5 * spanX) / 9
        let y0 = Int(Double(h) * 0.30)
        let y1 = Int(Double(h) * 0.55)
        for y in y0..<y1 {
            let row = y * sH
            for x in bin4X0..<bin4X1 {
                ptr[row + x * sW] = Float16(0.90)
            }
        }

        let bins = WorldModelV3Pipeline.computeCorridorDepth9(depthArr)
        XCTAssertEqual(bins.count, 9)
        XCTAssertLessThan(bins[4], 0.18, "Center bin 4 clearance should drop sharply for obstacle, got \(bins[4])")
        for idx in [0, 1, 2, 3, 5, 6, 7, 8] {
            XCTAssertGreaterThan(bins[idx], 0.82, "Side bin \(idx) should remain clear, got \(bins[idx])")
        }
    }

    func testComputeCorridorRoad9RoadOnRightAndObstaclePenalty() throws {
        // 1. Nil input must return safe 9x0.5 default
        let nilBins = WorldModelV3Pipeline.computeCorridorRoad9(nil)
        XCTAssertEqual(nilBins.count, 9)
        for v in nilBins {
            XCTAssertEqual(v, 0.5, accuracy: 1e-6)
        }

        // 2. Synthetic [1, 8, 144, 256] FP16 SemSeg logits:
        //    class 2 = Road, class 3 = Vehicle, class 4 = Wall/Bldg
        let h = 144
        let w = 256
        let semArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let ptr = semArr.dataPointer.bindMemory(to: Float16.self, capacity: semArr.count)
        let sC = semArr.strides[1].intValue
        let sH = semArr.strides[2].intValue
        let sW = semArr.strides[3].intValue

        for i in 0..<semArr.count {
            ptr[i] = Float16(0.0)
        }

        let xMin = Int(Double(w) * 0.05)
        let xMax = Int(Double(w) * 0.95)
        let spanX = xMax - xMin
        let y0 = Int(Double(h) * 0.38)
        let y1 = Int(Double(h) * 0.78)

        // Left bins 0..2: Vehicle (class 3)
        // Mid bins 3..4: Wall/Bldg (class 4)
        // Right bins 6..8: Road (class 2)
        // Bin 5: 50% Road + 50% Vehicle (verify penalty reduces score below pure road)
        for y in y0..<y1 {
            let row = y * sH
            for x in xMin..<xMax {
                let binIdx = min(8, ((x - xMin) * 9) / max(1, spanX))
                let base = row + x * sW
                switch binIdx {
                case 0, 1, 2:
                    ptr[3 * sC + base] = Float16(5.0) // Vehicle
                case 3, 4:
                    ptr[4 * sC + base] = Float16(5.0) // Wall/Bldg
                case 5:
                    let cls = ((y - y0) < (y1 - y0) / 2) ? 2 : 3
                    ptr[cls * sC + base] = Float16(5.0)
                default:
                    ptr[2 * sC + base] = Float16(5.0) // Road
                }
            }
        }

        let roadBins = WorldModelV3Pipeline.computeCorridorRoad9(semArr)
        XCTAssertEqual(roadBins.count, 9)
        for idx in [6, 7, 8] {
            XCTAssertGreaterThan(roadBins[idx], 0.90, "Right road bin \(idx) should score high, got \(roadBins[idx])")
        }
        for idx in [0, 1, 2, 3, 4] {
            XCTAssertLessThan(roadBins[idx], 0.10, "Obstacle bin \(idx) should be clamped near 0, got \(roadBins[idx])")
        }
        XCTAssertLessThan(roadBins[5], 0.30, "Mixed road+vehicle bin 5 should be penalized, got \(roadBins[5])")
    }

    func testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV() throws {
        // 1. Nil buffer -> (0, 0)
        let nilRes = WorldModelV3Pipeline.scanMinimapPurpleGPS(nil)
        XCTAssertEqual(nilRes.steer, 0.0, accuracy: 1e-6)
        XCTAssertEqual(nilRes.conf, 0.0, accuracy: 1e-6)

        // 2. Blank BGRA buffer -> conf == 0
        let w = 640
        let h = 360
        let blankPB = try makeBGRAPixelBuffer(width: w, height: h)
        let blankRes = WorldModelV3Pipeline.scanMinimapPurpleGPS(blankPB)
        XCTAssertEqual(blankRes.conf, 0.0, accuracy: 1e-6)
        XCTAssertEqual(blankRes.steer, 0.0, accuracy: 1e-6)

        // 3. Purple/magenta GPS pixels painted upper-right of bottom-left minimap ROI
        //    Minimap ROI: x in [0.02..0.22] -> [12..140], y in [0.72..0.96] -> [259..345], center=(76, 302)
        let rightPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(rightPB, x0: 96, y0: 266, x1: 132, y1: 294, r: 190, g: 45, b: 220)
        let rightRes = WorldModelV3Pipeline.scanMinimapPurpleGPS(rightPB)
        XCTAssertGreaterThan(rightRes.steer, 0.2, "Upper-right purple GPS should produce positive steer, got \(rightRes.steer)")
        XCTAssertGreaterThan(rightRes.conf, 0.3, "Upper-right purple GPS should produce high conf, got \(rightRes.conf)")

        // 4. Purple/magenta GPS pixels painted upper-left of minimap ROI -> negative steer
        let leftPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(leftPB, x0: 20, y0: 266, x1: 54, y1: 294, r: 185, g: 40, b: 215)
        let leftRes = WorldModelV3Pipeline.scanMinimapPurpleGPS(leftPB)
        XCTAssertLessThan(leftRes.steer, -0.2, "Upper-left purple GPS should produce negative steer, got \(leftRes.steer)")
        XCTAssertGreaterThan(leftRes.conf, 0.3, "Upper-left purple GPS should produce high conf, got \(leftRes.conf)")

        // 5. NV12 YUV buffer safety (0% Metal GPU pure-CPU plane read)
        var yuvPB: CVPixelBuffer?
        let yuvStatus = CVPixelBufferCreate(
            kCFAllocatorDefault,
            w,
            h,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            nil,
            &yuvPB
        )
        XCTAssertEqual(yuvStatus, kCVReturnSuccess)
        let nv12 = try XCTUnwrap(yuvPB)
        CVPixelBufferLockBaseAddress(nv12, [])
        if let yBase = CVPixelBufferGetBaseAddressOfPlane(nv12, 0),
           let uvBase = CVPixelBufferGetBaseAddressOfPlane(nv12, 1) {
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(nv12, 0)
            let bprUV = CVPixelBufferGetBytesPerRowOfPlane(nv12, 1)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
            memset(yBase, 20, bprY * h)
            memset(uvBase, 128, bprUV * (h / 2))
            // Paint magenta/purple (Y~110, Cb~195, Cr~185 -> R~200, G~38, B~245) in upper-right minimap ROI
            for y in 266..<294 {
                for x in 96..<132 {
                    yPtr[y * bprY + x] = 110
                    let uvOff = (y >> 1) * bprUV + (x & ~1)
                    uvPtr[uvOff] = 195
                    uvPtr[uvOff + 1] = 185
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(nv12, [])
        let yuvRes = WorldModelV3Pipeline.scanMinimapPurpleGPS(nv12)
        XCTAssertGreaterThan(yuvRes.steer, 0.2, "NV12 upper-right purple GPS should produce positive steer, got \(yuvRes.steer)")
        XCTAssertGreaterThan(yuvRes.conf, 0.3, "NV12 upper-right purple GPS should produce high conf, got \(yuvRes.conf)")
    }

    func testMinimalObsPassesCorridorFieldsIntoJSContext() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let inspectJS = """
        registerSkill("inspect_corridor_obs", function*(ctx, cfg) {
          while (true) {
            const o = ctx.obs;
            const d4 = Array.isArray(o.corridorDepth9) ? Number(o.corridorDepth9[4]) : -1;
            const r7 = Array.isArray(o.corridorRoad9) ? Number(o.corridorRoad9[7]) : -1;
            yield {
              lx: Number(o.minimapNavSteer),
              ly: Number(o.minimapGpsConf),
              rx: Number(o.roadCenterX),
              ry: Number(o.roadFrac),
              r2: d4,
              l2: r7,
              tag: [
                o.corridorDepth9.length,
                o.corridorRoad9.length,
                o.gpsDetected ? 1 : 0,
                Number(o.navSteerAux).toFixed(2),
                Array.isArray(o.nearestVeh) ? o.nearestVeh.length : -1,
                o.vehFrac === undefined ? "undef" : Number(o.vehFrac).toFixed(2),
                o.lowerCenterVehFrac === undefined ? "undef" : Number(o.lowerCenterVehFrac).toFixed(2)
              ].join("|")
            };
          }
        });
        """

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [inspectJS], entrySkill: "inspect_corridor_obs").get()

        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 4.5,
            zDelta: 0.08,
            dt: 1.0 / 60.0,
            engineRunning: true,
            corridorDepth9: [0.9, 0.9, 0.85, 0.8, 0.18, 0.8, 0.85, 0.9, 0.9],
            corridorRoad9: [0.1, 0.1, 0.2, 0.3, 0.4, 0.6, 0.85, 0.92, 0.88],
            roadCenterX: 0.35,
            roadFrac: 0.42,
            gpsDetected: true,
            navSteerAux: -0.25,
            minimapNavSteer: 0.55,
            minimapGpsConf: 0.88,
            nearestVeh: [0.78, 0.66, 0.28, 0.36, 0.91],
            vehFrac: 0.14,
            lowerCenterVehFrac: 0.09,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertFalse(res.emergencyStop)
        XCTAssertEqual(res.action.lx, 0.55, accuracy: 1e-6)
        XCTAssertEqual(res.action.ly, 0.88, accuracy: 1e-6)
        XCTAssertEqual(res.action.rx, 0.35, accuracy: 1e-6)
        XCTAssertEqual(res.action.ry, 0.42, accuracy: 1e-6)
        XCTAssertEqual(res.action.r2, 0.18, accuracy: 1e-6)
        XCTAssertEqual(res.action.l2, 0.92, accuracy: 1e-6)
        XCTAssertEqual(res.action.tag, "9|9|1|-0.25|5|0.14|0.09")

        // Default MinimalObs omits vehFrac/lowerCenterVehFrac (undefined in JS) and passes empty nearestVeh []
        let defObs = MinimalObs(
            s1: "on_foot",
            motion: 0.5,
            zDelta: 0.05,
            dt: 1.0 / 60.0,
            engineRunning: false,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let defRes = host.step(obs: defObs)
        XCTAssertEqual(defRes.action.tag, "9|9|0|0.00|0|undef|undef")
    }

    func testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fsm_overrides_live_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let statefulJS = """
        registerSkill("live_override_probe", function*(ctx, cfg) {
          let tick = 0;
          while (true) {
            tick += 1;
            const ov = (globalThis.__FSM_OVERRIDES__ && globalThis.__FSM_OVERRIDES__.nodeParams && globalThis.__FSM_OVERRIDES__.nodeParams.opt_a_driving_shield) || {};
            const thresh = (typeof ov.takeoverActConf === "number") ? ov.takeoverActConf : 0.80;
            const cruise = (typeof ov.corridorCruiseR2 === "number") ? ov.corridorCruiseR2 : 0.65;
            yield {
              lx: thresh,
              r2: cruise,
              tag: "tick_" + tick
            };
          }
        });
        """

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: tmpDir.path,
            taskScripts: [statefulJS],
            entrySkill: "live_override_probe",
            activate: true
        ).get()

        let baseObs = MinimalObs(
            s1: "in_vehicle",
            motion: 3.0,
            zDelta: 0.1,
            dt: 1.0 / 60.0,
            engineRunning: true,
            mlAct: MinimalAction(),
            rawFrame: nil
        )

        // Tick 1: before overrides -> default values
        let t1 = try XCTUnwrap(controller.step(obs: baseObs))
        XCTAssertEqual(t1.action.tag, "tick_1")
        XCTAssertEqual(t1.action.lx, 0.80, accuracy: 1e-6)
        XCTAssertEqual(t1.action.r2, 0.65, accuracy: 1e-6)

        // Apply live overrides: must persist JSON AND update JSContext WITHOUT resetting generator!
        let newOverrides: [String: Any] = [
            "version": 1,
            "nodeParams": [
                "opt_a_driving_shield": [
                    "takeoverActConf": 1.01,
                    "corridorCruiseR2": 0.72
                ]
            ],
            "stageMasks": [
                "driving": [
                    "allowAxes": ["lx", "r2", "l2"],
                    "allowButtons": []
                ]
            ],
            "customConditions": []
        ]
        let applyRes = controller.applyOverrides(newOverrides, projectDir: tmpDir)
        XCTAssertTrue(applyRes.ok, "applyOverrides failed: \(applyRes.error ?? "")")
        XCTAssertTrue(applyRes.error == nil)

        // Verify persisted file on disk
        let persistedURL = tmpDir.appendingPathComponent("config/fsm/fsm_node_overrides.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: persistedURL.path))
        let diskData = try Data(contentsOf: persistedURL)
        let diskObj = try XCTUnwrap(try JSONSerialization.jsonObject(with: diskData) as? [String: Any])
        let diskNodeParams = try XCTUnwrap(diskObj["nodeParams"] as? [String: Any])
        let diskShield = try XCTUnwrap(diskNodeParams["opt_a_driving_shield"] as? [String: Any])
        XCTAssertEqual((diskShield["takeoverActConf"] as? NSNumber)?.doubleValue ?? 0, 1.01, accuracy: 1e-6)

        // Verify currentOverridesDictionary returns updated values
        let curDict = controller.currentOverridesDictionary(projectDir: tmpDir)
        let curShield = ((curDict["nodeParams"] as? [String: Any])?["opt_a_driving_shield"] as? [String: Any])
        XCTAssertEqual((curShield?["corridorCruiseR2"] as? NSNumber)?.doubleValue ?? 0, 0.72, accuracy: 1e-6)

        // Tick 2: generator must NOT have reset (tag == "tick_2") AND must see new live overrides!
        let t2 = try XCTUnwrap(controller.step(obs: baseObs))
        XCTAssertFalse(t2.emergencyStop)
        XCTAssertFalse(t2.taskDone)
        XCTAssertEqual(t2.action.tag, "tick_2", "Live override must NOT reset running coroutine")
        XCTAssertEqual(t2.action.lx, 1.01, accuracy: 1e-6)
        XCTAssertEqual(t2.action.r2, 0.72, accuracy: 1e-6)

        // Verify statusDictionary reports overridesLoaded == true
        let status = controller.statusDictionary()
        XCTAssertEqual(status["overridesLoaded"] as? Bool, true)

        // Verify restart/reactivation automatically preserves cached overrides
        let restartRes = controller.activateCurrentScript()
        XCTAssertTrue(restartRes.ok)
        let tRestart = try XCTUnwrap(controller.step(obs: baseObs))
        XCTAssertEqual(tRestart.action.tag, "tick_1")
        XCTAssertEqual(tRestart.action.lx, 1.01, accuracy: 1e-6)
        XCTAssertEqual(tRestart.action.r2, 0.72, accuracy: 1e-6)

        // Verify a fresh controller auto-loads overrides from disk via currentOverridesDictionary + hotReload
        let freshController = V3MinimalFSMController()
        try freshController.hotReload(
            projectDir: tmpDir.path,
            taskScripts: [statefulJS],
            entrySkill: "live_override_probe",
            activate: true
        ).get()
        let freshStep = try XCTUnwrap(freshController.step(obs: baseObs))
        XCTAssertEqual(freshStep.action.lx, 1.01, accuracy: 1e-6)
        XCTAssertEqual(freshStep.action.r2, 0.72, accuracy: 1e-6)

        // Verify non-finite value is cleanly rejected without breaking active context
        let badRes = controller.applyOverrides(["bad": Double.nan], projectDir: tmpDir)
        XCTAssertFalse(badRes.ok)
        XCTAssertNotNil(badRes.error)
        let afterBad = try XCTUnwrap(controller.step(obs: baseObs))
        XCTAssertEqual(afterBad.action.tag, "tick_2")
        XCTAssertEqual(afterBad.action.lx, 1.01, accuracy: 1e-6)
    }

    func testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar() throws {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        // 1. Default bundle in repo must default to `main_loop` wrapping `steal_and_sell_car`
        let controller = V3MinimalFSMController()
        let res = controller.loadDefaultBundle(projectDir: projectRoot)
        XCTAssertTrue(res.ok, "loadDefaultBundle default main_loop should succeed: \(res.error ?? "")")
        XCTAssertEqual(controller.currentEntrySkill, "main_loop")
        XCTAssertTrue(controller.registeredSkills.contains("main_loop"))
        XCTAssertTrue(controller.registeredSkills.contains("steal_and_sell_car"))

        let obs = MinimalObs(
            s1: "on_foot",
            motion: 0.4,
            zDelta: 0.05,
            dt: 1.0 / 60.0,
            engineRunning: false,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let step1 = try XCTUnwrap(controller.step(obs: obs))
        XCTAssertFalse(step1.emergencyStop)
        XCTAssertFalse(step1.taskDone)
        XCTAssertEqual(step1.callStack.first, "main_loop")

        // 2. Fallback bundle without `main_loop` must fall back to `steal_and_sell_car`
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fsm_fallback_main_loop_\(UUID().uuidString)", isDirectory: true)
        let fsmDir = tmpDir.appendingPathComponent("config/fsm", isDirectory: true)
        try FileManager.default.createDirectory(at: fsmDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let legacyOnlyJS = """
        registerSkill("steal_and_sell_car", function*(ctx, cfg) {
          yield { tag: "legacy_steal_and_sell_car_tick" };
          return { ok: true };
        });
        """
        try legacyOnlyJS.write(
            to: fsmDir.appendingPathComponent("steal_and_sell_car.js"),
            atomically: true,
            encoding: .utf8
        )

        let fallbackController = V3MinimalFSMController()
        let fbRes = fallbackController.loadDefaultBundle(projectDir: tmpDir)
        XCTAssertTrue(fbRes.ok, "Fallback to steal_and_sell_car should succeed: \(fbRes.error ?? "")")
        XCTAssertEqual(fallbackController.currentEntrySkill, "steal_and_sell_car")
        let fbStep = try XCTUnwrap(fallbackController.step(obs: obs))
        XCTAssertEqual(fbStep.action.tag, "legacy_steal_and_sell_car_tick")
    }
}

#if !canImport(XCTest)
@Suite("CorridorFusionSensorTests")
struct CorridorFusionSensorSwiftTestingBridge {
    @Test func computeCorridorDepth9CenterObstacleAndNilDefault() throws {
        try CorridorFusionSensorTests().testComputeCorridorDepth9CenterObstacleAndNilDefault()
    }

    @Test func computeCorridorRoad9RoadOnRightAndObstaclePenalty() throws {
        try CorridorFusionSensorTests().testComputeCorridorRoad9RoadOnRightAndObstaclePenalty()
    }

    @Test func scanMinimapPurpleGPSUpperRightLeftBlankAndYUV() throws {
        try CorridorFusionSensorTests().testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV()
    }

    @Test func minimalObsPassesCorridorFieldsIntoJSContext() throws {
        try CorridorFusionSensorTests().testMinimalObsPassesCorridorFieldsIntoJSContext()
    }

    @Test func applyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset() throws {
        try CorridorFusionSensorTests().testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset()
    }

    @Test func defaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar() throws {
        try CorridorFusionSensorTests().testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar()
    }
}

@_cdecl("ps5_run_corridor_sensor_tests")
public func ps5_run_corridor_sensor_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("CorridorFusionSensorTests.testComputeCorridorDepth9CenterObstacleAndNilDefault", {
            try CorridorFusionSensorTests().testComputeCorridorDepth9CenterObstacleAndNilDefault()
        }),
        ("CorridorFusionSensorTests.testComputeCorridorRoad9RoadOnRightAndObstaclePenalty", {
            try CorridorFusionSensorTests().testComputeCorridorRoad9RoadOnRightAndObstaclePenalty()
        }),
        ("CorridorFusionSensorTests.testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV", {
            try CorridorFusionSensorTests().testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV()
        }),
        ("CorridorFusionSensorTests.testMinimalObsPassesCorridorFieldsIntoJSContext", {
            try CorridorFusionSensorTests().testMinimalObsPassesCorridorFieldsIntoJSContext()
        }),
        ("CorridorFusionSensorTests.testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset", {
            try CorridorFusionSensorTests().testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset()
        }),
        ("CorridorFusionSensorTests.testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar", {
            try CorridorFusionSensorTests().testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar()
        }),
    ]
    var failed = 0
    for (name, fn) in cases {
        do {
            try fn()
            print("✅ PASS \(name)")
        } catch {
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    fflush(stdout)
    return failed == 0 ? 0 : 1
}
#endif
