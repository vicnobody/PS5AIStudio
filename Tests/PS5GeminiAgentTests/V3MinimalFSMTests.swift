#if canImport(XCTest)
import XCTest
#endif
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
@testable import PS5GeminiAgent

final class V3MinimalFSMTests: XCTestCase {
    private final class MockMatcher: MinimalCVMatcher {
        var scoreProvider: ([Double], [String: Any]) -> Double
        init(_ provider: @escaping ([Double], [String: Any]) -> Double) {
            self.scoreProvider = provider
        }
        func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double {
            scoreProvider(roi, sig)
        }
    }

    private func loadProjectFile(_ relPath: String) throws -> String {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = projectRoot.appendingPathComponent(relPath)
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func makeObs(
        s1: String = "on_foot",
        motion: Double = 0.05,
        zDelta: Double = 0.05,
        dt: Double = 1.0 / 60.0,
        engineRunning: Bool = false
    ) -> MinimalObs {
        MinimalObs(
            s1: s1,
            motion: motion,
            zDelta: zDelta,
            dt: dt,
            engineRunning: engineRunning,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
    }

    func testLockpickQTE6StepLoopAndUnlock() throws {
        let guardsJS = try loadProjectFile("config/fsm/static_guards.js")
        let lockpickJS = try loadProjectFile("config/fsm/qte_lockpick.js")

        var curAngleDeg: Double = 0
        var holdTicks = 0
        var unlocked = false

        let matcher = MockMatcher { _, sig in
            let diff = abs((((curAngleDeg - 125.0) + 540.0).truncatingRemainder(dividingBy: 360.0)) - 180.0)
            let isHotRed = (sig["id"] as? String) == "lockpick_hot_red_v1"
            if isHotRed {
                if diff < 8.0 { return 0.88 }
                if diff < 25.0 { return 0.36 }
                return 0.08
            }
            if diff < 8.0 { return 1.00 }
            if diff < 25.0 { return 0.76 }
            return 0.70
        }

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: matcher)
        let loadRes = host.hotReload(taskScripts: [lockpickJS], entrySkill: "qte_lockpick", entryCfg: ["timeoutSec": 12.0])
        if case .failure(let err) = loadRes {
            XCTFail("hotReload failed: \(err)")
            return
        }

        var done = false
        for _ in 0..<600 {
            let step = host.step(obs: makeObs(s1: unlocked ? "in_vehicle" : "on_foot"))
            XCTAssertFalse(step.emergencyStop, "Unexpected guard stop: \(step.stopReason ?? "")")
            if step.taskDone {
                done = true
                break
            }
            if step.action.tag == "lockpick_sweep" || step.action.tag == "lockpick_fine" || step.action.tag == "lockpick_hold_peak" {
                let rawDeg = atan2(step.action.ry, step.action.rx) * 180.0 / Double.pi
                curAngleDeg = (rawDeg + 360.0).truncatingRemainder(dividingBy: 360.0)
            }
            if step.action.tag == "lockpick_hold_peak" {
                holdTicks += 1
                if holdTicks >= 20 { unlocked = true }
            }
        }

        XCTAssertTrue(done, "qte_lockpick should finish once unlocked")
        XCTAssertGreaterThanOrEqual(holdTicks, 20)
    }

    func testMashSquareQTEAndClear() throws {
        let guardsJS = try loadProjectFile("config/fsm/static_guards.js")
        let mashJS = try loadProjectFile("config/fsm/qte_mash_square.js")

        var t: Double = 0
        var pressFrames = 0
        let matcher = MockMatcher { _, _ in (t >= 0.2 && t < 1.7) ? 0.88 : 0.12 }

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: matcher)
        let loadRes = host.hotReload(taskScripts: [mashJS], entrySkill: "qte_mash_square", entryCfg: ["timeoutSec": 6.0])
        if case .failure(let err) = loadRes {
            XCTFail("hotReload failed: \(err)")
            return
        }

        var done = false
        for _ in 0..<300 {
            let step = host.step(obs: makeObs(s1: "on_foot"))
            XCTAssertFalse(step.emergencyStop)
            if step.taskDone {
                done = true
                break
            }
            if step.action.buttons.contains("square") { pressFrames += 1 }
            t += 1.0 / 60.0
        }

        XCTAssertTrue(done)
        XCTAssertGreaterThanOrEqual(pressFrames, 35)
    }

    func testStaticGuardsK3K4K5AndMovingExemption() throws {
        let guardsJS = try loadProjectFile("config/fsm/static_guards.js")
        let taskJS = """
        registerSkill("hold_tag", function*(ctx, cfg) {
          while (true) {
            yield { r2: cfg.r2 || 0, tag: cfg.tag || "stuck_tag" };
          }
        });
        """
        let matcher = MockMatcher { _, _ in 0.0 }
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: matcher)

        // 1) Active swimming for 45s MUST be exempt
        XCTAssertNoThrow(try host.hotReload(taskScripts: [taskJS], entrySkill: "hold_tag", entryCfg: ["tag": "swim_to_shore"]).get())
        for i in 0..<(45 * 60) {
            let r = host.step(obs: makeObs(s1: "in_water", motion: 1.2, zDelta: 0.1))
            XCTAssertFalse(r.emergencyStop, "Moving swim should be exempt at frame \(i): \(r.stopReason ?? "")")
        }

        // 2) Non-moving tag > 30s triggers K5_STATE_OVER_30S
        XCTAssertNoThrow(try host.hotReload(taskScripts: [taskJS], entrySkill: "hold_tag", entryCfg: ["tag": "qte_stuck_tag"]).get())
        var stopReason: String? = nil
        var stopSec: Double = 0
        for i in 0..<(35 * 60) {
            let r = host.step(obs: makeObs(s1: "on_foot", motion: 0.05, zDelta: 0.05))
            if r.emergencyStop {
                stopReason = r.stopReason
                stopSec = Double(i) / 60.0
                break
            }
        }
        XCTAssertEqual(stopReason, "K5_STATE_OVER_30S:qte_stuck_tag")
        XCTAssertGreaterThanOrEqual(stopSec, 29.8)
        XCTAssertLessThanOrEqual(stopSec, 30.3)

        // 3) K3 flags k3NeedsHotwire=true after 8s revving at zero speed
        XCTAssertNoThrow(try host.hotReload(taskScripts: [taskJS], entrySkill: "hold_tag", entryCfg: ["tag": "drive", "r2": 0.9]).get())
        var flaggedSec: Double = -1
        for i in 0..<(10 * 60) {
            let r = host.step(obs: makeObs(s1: "in_vehicle", motion: 0.05, zDelta: 0.05, engineRunning: false))
            if (r.guardFlags["k3NeedsHotwire"] as? Bool) == true {
                flaggedSec = Double(i) / 60.0
                break
            }
        }
        XCTAssertGreaterThanOrEqual(flaggedSec, 7.9)
        XCTAssertLessThanOrEqual(flaggedSec, 8.2)
    }

    func testHotReloadIsolationAndRollback() throws {
        let guardsJS = try loadProjectFile("config/fsm/static_guards.js")
        let v1 = """
        registerSkill("demo", function*() { while (true) { yield { tag: "v1_tag" }; } });
        """
        let v2 = """
        registerSkill("demo", function*() { while (true) { yield { tag: "v2_tag" }; } });
        """
        let broken = "registerSkill('demo', function*( { syntax_error!!!"

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: MockMatcher { _, _ in 0 })
        try host.hotReload(taskScripts: [v1], entrySkill: "demo").get()
        XCTAssertEqual(host.step(obs: makeObs()).action.tag, "v1_tag")

        try host.hotReload(taskScripts: [v2], entrySkill: "demo").get()
        XCTAssertEqual(host.step(obs: makeObs()).action.tag, "v2_tag")

        // Broken hot-reload must fail AND keep v2 running intact
        if case .success = host.hotReload(taskScripts: [broken], entrySkill: "demo") {
            XCTFail("Expected syntax error to fail hotReload")
        }
        XCTAssertEqual(host.step(obs: makeObs()).action.tag, "v2_tag")

        // Rollback restores v1
        try host.rollback(entrySkill: "demo").get()
        XCTAssertEqual(host.step(obs: makeObs()).action.tag, "v1_tag")
    }

    func testCPUFeatureMatcherSyntheticRingSeparation() {
        let matcher = V3MinimalCPUFeatureMatcher(targetVirtualHeight: 240.0)
        let w = 426, h = 240
        let posImg = makeSyntheticRingCGImage(width: w, height: h, drawRing: true)
        let negImg = makeSyntheticRingCGImage(width: w, height: h, drawRing: false)

        let sig: [String: Any] = [
            "roi": [0.35, 0.35, 0.65, 0.65],
            "brightCoreThreshold": 0.72,
            "brightCoreTarget": 0.50,
            "chromaTint": [
                "minLuma": 0.30, "minRG": 9.0, "minBG": -4.0,
                "hotRedMinLuma": 0.25, "hotRedMinR": 135.0, "hotRedMinRG": 24.0,
                "targetRatio": 0.20
            ],
            "radialContrast": [
                "rCoreFracH": 0.02, "rMidFracH": 0.05, "rOuterFracH": 0.08,
                "outerWeight": 0.60, "midWeight": 0.40, "targetContrast": 0.42
            ],
            "weights": ["brightCore": 0.20, "chromaTint": 0.25, "radialContrast": 0.25, "patchNCC": 0.30],
            "gateBase": 0.35,
            "matchThreshold": 0.68
        ]

        let posRes = matcher.matchCGImage(posImg, roi: [0.35, 0.35, 0.65, 0.65], sig: sig)
        let negRes = matcher.matchCGImage(negImg, roi: [0.35, 0.35, 0.65, 0.65], sig: sig)

        XCTAssertGreaterThan(posRes.score, 0.85, "Synthetic bright+pink ring should score high, got \(posRes.score)")
        XCTAssertLessThan(negRes.score, 0.20, "Dark negative frame should score low, got \(negRes.score)")
        XCTAssertGreaterThan(posRes.score - negRes.score, 0.65)
    }

    func testCPUFeatureMatcherParityOnRealBlocker4Frames() throws {
        let refDir = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/scratch/ref_frames")
        let sigURL = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/scratch/lockpick_r_ring_v1.sig.json")
        let posURL = refDir.appendingPathComponent("20261224_0740_garage_door_r_stick_lockpick_qte_missed.jpg")
        let neg1URL = refDir.appendingPathComponent("20261224_0732_low_concrete_median_near_depth_barrier.jpg")
        let neg2URL = refDir.appendingPathComponent("20261224_073539_wall_corner_false_water_and_stuck_clip.jpg")
        guard FileManager.default.fileExists(atPath: posURL.path),
              FileManager.default.fileExists(atPath: sigURL.path) else {
            return
        }
        let sigData = try Data(contentsOf: sigURL)
        let sig = try XCTUnwrap(try JSONSerialization.jsonObject(with: sigData) as? [String: Any])
        func loadCG(_ url: URL) throws -> CGImage {
            let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
            return try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        }
        let matcher = V3MinimalCPUFeatureMatcher(targetVirtualHeight: 240.0)
        let roi = [0.35, 0.35, 0.65, 0.65]
        let posRes = matcher.matchCGImage(try loadCG(posURL), roi: roi, sig: sig)
        let neg1Res = matcher.matchCGImage(try loadCG(neg1URL), roi: roi, sig: sig)
        let neg2Res = matcher.matchCGImage(try loadCG(neg2URL), roi: roi, sig: sig)

        print(String(format: "[SwiftMatcher] POS=%.4f (%.2fms) | NEG1=%.4f (%.2fms) | NEG2=%.4f (%.2fms) | margin=+%.4f",
                     posRes.score, posRes.computeMs, neg1Res.score, neg1Res.computeMs, neg2Res.score, neg2Res.computeMs,
                     posRes.score - max(neg1Res.score, neg2Res.score)))
        XCTAssertGreaterThanOrEqual(posRes.score, 0.95)
        XCTAssertLessThan(neg1Res.score, 0.50)
        XCTAssertLessThan(neg2Res.score, 0.15)
        XCTAssertGreaterThanOrEqual(posRes.score - max(neg1Res.score, neg2Res.score), 0.50)
    }

    func testOptADrivingShieldAllScenarios() throws {
        let guardsJS = try loadProjectFile("config/fsm/static_guards.js")
        let shieldJS = try loadProjectFile("config/fsm/opt_a_driving_shield.js")

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: MockMatcher { _, _ in 0.0 })
        try host.hotReload(taskScripts: [shieldJS], entrySkill: "opt_a_driving_shield").get()

        func obs(
            s1: String = "in_vehicle",
            motion: Double = 8.0,
            upperHood: [Double] = [0.82, 0.85, 0.84],
            rawFrameDiff: Double = 4.0,
            actConf: Double = 0.88,
            oodConf: Double = 0.90,
            rawNeuralRisk: Double = 0.05,
            lx: Double = 0.05,
            r2: Double = 0.25,
            l2: Double = 0.0,
            buttons: [String] = []
        ) -> MinimalObs {
            var ml = MinimalAction()
            ml.lx = lx
            ml.r2 = r2
            ml.l2 = l2
            ml.buttons = buttons
            ml.tag = "v3_neural"
            return MinimalObs(
                s1: s1,
                motion: motion,
                zDelta: 0.08,
                dt: 1.0 / 60.0,
                engineRunning: true,
                upperHoodLCR: upperHood,
                rawFrameDiff: rawFrameDiff,
                actConf: actConf,
                rawActConf: 0.99,
                oodConf: oodConf,
                rawNeuralRiskProb: rawNeuralRisk,
                mlAct: ml,
                rawFrame: nil
            )
        }

        // 1) On-foot before ever entering vehicle -> clean passthrough preserving mlAct
        let rFoot = host.step(obs: obs(s1: "on_foot", motion: 1.2, lx: -0.4, r2: 0.0, l2: 0.0, buttons: ["cross"]))
        XCTAssertEqual(rFoot.action.tag, "opt_a_pass_on_foot")
        XCTAssertEqual(rFoot.action.lx, -0.4, accuracy: 1e-6)
        XCTAssertEqual(rFoot.action.buttons, ["cross"])

        // 2) Open-highway poisoned phantom L2=0.93 -> zero L2 & restore cruise R2>=0.65
        let rPhantom = host.step(obs: obs(s1: "in_vehicle", motion: 12.0, upperHood: [0.80, 0.88, 0.84], rawNeuralRisk: 0.92, lx: 0.04, r2: 0.12, l2: 0.93))
        XCTAssertEqual(rPhantom.action.tag, "opt_a_drop_phantom_l2")
        XCTAssertEqual(rPhantom.action.l2, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(rPhantom.action.r2, 0.65)

        // 3) Cornering brake (|lx|>=0.35) must NOT strip legitimate L2
        let rCorner = host.step(obs: obs(s1: "in_vehicle", motion: 9.0, upperHood: [0.75, 0.78, 0.72], lx: 0.65, r2: 0.10, l2: 0.50))
        XCTAssertEqual(rCorner.action.tag, "opt_a_drive_pass")
        XCTAssertEqual(rCorner.action.l2, 0.50, accuracy: 1e-6)

        // 4) High-speed T-bone upper-hood collapse (uC=0.04, right more open) -> hard brake + steer right
        let rTBone = host.step(obs: obs(s1: "in_vehicle", motion: 14.0, upperHood: [0.08, 0.04, 0.62], lx: 0.0, r2: 0.85, l2: 0.0))
        XCTAssertEqual(rTBone.action.tag, "opt_a_upper_hood_brake")
        XCTAssertEqual(rTBone.action.r2, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(rTBone.action.l2, 0.85)
        XCTAssertGreaterThan(rTBone.action.lx, 0.4)

        // 5) Low-speed bumper pull-out (motion=1.2, uC=0.18) -> gentle creep instead of deadlock
        let rPullout = host.step(obs: obs(s1: "in_vehicle", motion: 1.2, upperHood: [0.16, 0.18, 0.65], lx: 0.0, r2: 0.0, l2: 0.0))
        XCTAssertEqual(rPullout.action.tag, "opt_a_pullout_creep")
        XCTAssertEqual(rPullout.action.l2, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(rPullout.action.r2, 0.34)
        XCTAssertLessThanOrEqual(rPullout.action.r2, 0.42)

        // 6) 1-frame crash-cam cut (rawFrameDiff=52) even when s1 flips to on_foot within 3.5s grace -> crash cut brake latch
        let rCrash1 = host.step(obs: obs(s1: "on_foot", motion: 6.0, upperHood: [0.40, 0.38, 0.42], rawFrameDiff: 52.0, oodConf: 0.35, r2: 0.70))
        XCTAssertEqual(rCrash1.action.tag, "opt_a_crash_cut_brake")
        XCTAssertGreaterThanOrEqual(rCrash1.action.l2, 0.85)
        let rCrash2 = host.step(obs: obs(s1: "on_foot", motion: 4.0, upperHood: [0.45, 0.45, 0.45], rawFrameDiff: 2.0, oodConf: 0.35, r2: 0.70))
        XCTAssertEqual(rCrash2.action.tag, "opt_a_crash_cut_brake", "Crash-cam cut should latch across subsequent frames")

        // 7) Wait out latch (>0.7s) then test OOD caution slowdown on open road
        var lastStep: MinimalStepResult!
        for _ in 0..<45 {
            lastStep = host.step(obs: obs(s1: "in_vehicle", motion: 8.0, upperHood: [0.78, 0.80, 0.80], rawFrameDiff: 2.0, actConf: 0.30, oodConf: 0.40, r2: 0.80, l2: 0.0))
        }
        XCTAssertEqual(lastStep.action.tag, "opt_a_ood_caution")
        XCTAssertEqual(lastStep.action.r2, 0.52, accuracy: 0.02)
        XCTAssertFalse(lastStep.emergencyStop)
    }

    func testCallCountsAndRecentTransitionsTrackCallReturnAndLoops() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function() { return { stop: false, flags: {} }; };
        """
        let callGraphJS = """
        registerSkill("qte_lockpick", function*(ctx, cfg) {
          yield { tag: "lockpick_sweep" };
          return { ok: true, reason: "unlocked" };
        });
        registerSkill("steal_car", function*(ctx, cfg) {
          yield { tag: "steal_hold_tri" };
          const r = yield* ctx.call("qte_lockpick", {});
          return { ok: r.ok, reason: "car_stolen" };
        });
        registerSkill("steal_and_sell_car", function*(ctx, cfg) {
          const st = yield* ctx.call("steal_car", {});
          yield { tag: "corridor_sf_drive" };
          return { ok: st.ok, reason: "car_sold" };
        });
        registerSkill("main_loop", function*(ctx, cfg) {
          for (let round = 0; round < 3; round++) {
            yield* ctx.call("steal_and_sell_car", {});
            if (round < 2) {
              yield { tag: "main_loop_next_round" };
            }
          }
          return { ok: true, reason: "main_loop_completed" };
        });
        """

        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, callGraphJS],
            entrySkill: "main_loop",
            activate: true
        ).get()

        // Initial start records main_loop callCount = 1
        XCTAssertEqual(controller.callCounts["main_loop"], 1)

        // Step through all 3 rounds of main_loop -> steal_and_sell_car -> steal_car -> qte_lockpick
        var ticks = 0
        while controller.isActive && ticks < 40 {
            let res = try XCTUnwrap(controller.step(obs: makeObs()))
            XCTAssertFalse(res.emergencyStop)
            ticks += 1
        }
        XCTAssertFalse(controller.isActive, "main_loop (3 bounded rounds) should finish cleanly")

        let counts = controller.callCounts
        XCTAssertEqual(counts["main_loop"], 3, "main_loop should count 3 total loop rounds")
        XCTAssertEqual(counts["steal_and_sell_car"], 3)
        XCTAssertEqual(counts["steal_car"], 3)
        XCTAssertEqual(counts["qte_lockpick"], 3)

        let status = controller.statusDictionary()
        let encoded = try JSONSerialization.data(withJSONObject: status, options: [])
        XCTAssertGreaterThan(encoded.count, 64)

        let statusCounts = try XCTUnwrap(status["callCounts"] as? [String: Int])
        XCTAssertEqual(statusCounts["qte_lockpick"], 3)
        XCTAssertEqual(statusCounts["main_loop"], 3)

        let transitions = try XCTUnwrap(status["recentTransitions"] as? [[String: Any]])
        XCTAssertLessThanOrEqual(transitions.count, 12, "recentTransitions ring buffer must be bounded to <= 12 events")
        XCTAssertEqual(transitions.count, 12, "3 rounds (>12 events) should fill the 12-event ring buffer")

        let hasCall = transitions.contains {
            ($0["type"] as? String) == "call"
                && ($0["from"] as? String) == "steal_car"
                && ($0["to"] as? String) == "qte_lockpick"
        }
        let hasLockpickReturn = transitions.contains {
            ($0["type"] as? String) == "return"
                && ($0["from"] as? String) == "qte_lockpick"
                && ($0["to"] as? String) == "steal_car"
                && ($0["reason"] as? String) == "unlocked"
        }
        let hasSoldReturn = transitions.contains {
            ($0["type"] as? String) == "return"
                && ($0["from"] as? String) == "steal_and_sell_car"
                && ($0["to"] as? String) == "main_loop"
                && ($0["reason"] as? String) == "car_sold"
        }
        let hasLoop = transitions.contains {
            ($0["type"] as? String) == "loop"
                && ($0["from"] as? String) == "main_loop"
                && ($0["to"] as? String) == "main_loop"
        }
        XCTAssertTrue(hasCall, "Expected CALL transition steal_car -> qte_lockpick in \(transitions)")
        XCTAssertTrue(hasLockpickReturn, "Expected RETURN transition qte_lockpick -> steal_car (reason=unlocked) in \(transitions)")
        XCTAssertTrue(hasSoldReturn, "Expected RETURN transition steal_and_sell_car -> main_loop (reason=car_sold) in \(transitions)")
        XCTAssertTrue(hasLoop, "Expected LOOP transition on main_loop in \(transitions)")
    }

    func testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback() throws {
        // Guard simulates K6 action masking returning a fresh action object without copying `hfsm` -> prelude must preserve `act.hfsm`.
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) {
          return {
            stop: false,
            flags: { actionMaskStage: "test_mask" },
            action: { lx: act.lx, ly: act.ly, rx: act.rx, ry: act.ry, r2: act.r2, l2: act.l2, buttons: act.buttons, tag: act.tag }
          };
        };
        """
        let hfsmTaskJS = """
        registerSkill("hfsm_demo", function*(ctx, cfg) {
          yield { r2: 0.0, tag: "lockpick_sweep", hfsm: { phase: 3, code: "3c", label: "硬鎖勾車鎖", retreatTo: "3f", advanceTo: "3b", transition: "advance", reason: "上鎖出(R)環" } };
          yield { r2: 0.52, tag: "pos:bold_exit_to_road", hfsm: { phase: 5, code: "5b", label: "先上馬路", retreatTo: "5c", advanceTo: "5a", transition: "advance", reason: "連卡2次先上馬路" } };
          yield { r2: 0.65, tag: "evade_police_burst", hfsm: { phase: 0, code: "INT-2", label: "警追逃逸", retreatTo: "1b", advanceTo: "5a", transition: "interrupt", reason: "警笛通緝" } };
          globalThis.__FSM_HFSM_STATE__ = { phase: 4, code: "4c", label: "讀車卡驗可賣", retreatTo: "1b", advanceTo: "4d", transition: "advance", reason: "進入地圖頁" };
          yield { tag: "atlas_read_card" };
          yield { tag: "cleared_explicit", hfsm: null };
          yield { tag: "hold_6c", hfsm: { phase: 6, code: "6c", label: "成交結算回 1", advanceTo: "1b", transition: "advance", reason: "現金入帳" } };
          yield { tag: "next_cycle_1b", hfsm: { phase: 1, code: "1b", label: "環視掃描", retreatTo: "1d", advanceTo: "1c", transition: "advance", reason: "開始下一台車" } };
          yield { tag: "hold_5c", hfsm: { phase: 5, code: "5c", label: "物理卡住脫困", retreatTo: "5d", advanceTo: "5b", transition: "retreat", reason: "頂牆1.1s" } };
          return { ok: true, reason: "done" };
        });
        """

        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        // Part A: Controller + Host parsing (`3c`, `5b`, `INT-2`, global fallback `4c`, explicit null clear, `6c -> 1b` cycle reset, `hfsmHistory`, stop clear)
        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, hfsmTaskJS],
            entrySkill: "hfsm_demo",
            activate: true
        ).get()

        let s1 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s1.action.hfsm, V3HFSMState(phase: 3, code: "3c", label: "硬鎖勾車鎖", retreatTo: "3f", advanceTo: "3b", transition: "advance", reason: "上鎖出(R)環"))
        XCTAssertEqual(s1.action.hfsmPhase, 3)
        XCTAssertEqual(s1.action.hfsmCode, "3c")
        XCTAssertEqual(s1.action.hfsmLabel, "硬鎖勾車鎖")
        XCTAssertFalse(s1.action.hfsm?.isInterrupt ?? true)
        XCTAssertEqual(controller.latestHFSM?.code, "3c")
        let st1 = controller.statusDictionary()
        let st1Hfsm = try XCTUnwrap(st1["hfsm"] as? [String: Any])
        XCTAssertEqual(st1Hfsm["phase"] as? Int, 3)
        XCTAssertEqual(st1Hfsm["code"] as? String, "3c")
        XCTAssertEqual(st1Hfsm["label"] as? String, "硬鎖勾車鎖")
        XCTAssertEqual(st1Hfsm["retreatTo"] as? String, "3f")
        XCTAssertEqual(st1Hfsm["advanceTo"] as? String, "3b")
        XCTAssertEqual(st1Hfsm["transition"] as? String, "advance")
        XCTAssertEqual(st1Hfsm["reason"] as? String, "上鎖出(R)環")
        XCTAssertEqual((st1Hfsm["history"] as? [[String: Any]])?.count, 1)
        XCTAssertEqual(st1["hfsmPhase"] as? Int, 3)
        XCTAssertEqual(st1["hfsmCode"] as? String, "3c")
        XCTAssertEqual(st1["hfsmLabel"] as? String, "硬鎖勾車鎖")
        let lastAct1 = try XCTUnwrap(st1["lastAction"] as? [String: Any])
        let lastAct1Hfsm = try XCTUnwrap(lastAct1["hfsm"] as? [String: Any])
        XCTAssertEqual(lastAct1Hfsm["code"] as? String, "3c")
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: st1).count, 64)

        let s2 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s2.action.hfsm?.code, "5b")
        XCTAssertEqual(s2.action.hfsm?.displayBadgeText, "5b 先上馬路")
        XCTAssertTrue(controller.hfsmCompletedCodes.contains("3c"), "Advancing 3c -> 5b must mark 3c completed!")

        let s3 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s3.action.hfsm?.code, "INT-2")
        XCTAssertTrue(s3.action.hfsm?.isInterrupt ?? false)
        let st3Hfsm = try XCTUnwrap(controller.statusDictionary()["hfsm"] as? [String: Any])
        XCTAssertEqual(st3Hfsm["phase"] as? Int, 0)
        XCTAssertEqual(st3Hfsm["code"] as? String, "INT-2")

        // Fallback to globalThis.__FSM_HFSM_STATE__ when helper action omits `hfsm`
        let s4 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s4.action.hfsm?.code, "4c")
        XCTAssertEqual(s4.action.hfsm?.advanceTo, "4d")

        // Explicit `hfsm: null` clears active HFSM cleanly
        let s5 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertNil(s5.action.hfsm)
        XCTAssertNil(controller.latestHFSM)
        XCTAssertNil(controller.statusDictionary()["hfsm"])

        // Cycle wrap `6c -> 1b` resets completedCodes cleanly, and retreat (`5c`) does not mark prev completed!
        let s6 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s6.action.hfsmCode, "6c")
        let s7 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s7.action.hfsmCode, "1b")
        XCTAssertTrue(controller.hfsmCompletedCodes.isEmpty, "6c -> 1b cycle wrap must reset completedCodes for new steal-sell round!")
        let s8 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s8.action.hfsmCode, "5c-0", "BEV V3.8n: legacy '5c' defensively normalizes to '5c-0'")
        XCTAssertEqual(s8.action.hfsm?.transition, "retreat")
        XCTAssertEqual(controller.hfsmHistory.last?.to, "5c-0")
        XCTAssertEqual(controller.hfsmHistory.last?.transition, "retreat")
        controller.stop()
        // BEV V3.8o (#2863): `stop()` sets `active: false` while retaining last HFSM state, history, and completedCodes
        // for post-epoch inspection until next `hotReload` / `activateCurrentScript`!
        let postStopStatus = controller.statusDictionary()
        XCTAssertEqual(postStopStatus["active"] as? Bool, false)
        XCTAssertEqual(controller.latestHFSM?.code, "5c-0")
        XCTAssertNotNil(postStopStatus["hfsm"])
        XCTAssertFalse(controller.hfsmHistory.isEmpty)

        // JS-provided `globalThis.__FSM_HFSM_HISTORY__` + `__FSM_HFSM_COMPLETED__` takes priority cleanly!
        let jsHistTask = """
        registerSkill("js_hist", function*(ctx, cfg) {
          globalThis.__FSM_HFSM_COMPLETED__ = ["1b", "1c", "2a"];
          globalThis.__FSM_HFSM_HISTORY__ = [
            { from: "1b", to: "1c", transition: "advance", reason: "found_sedan", step: 10 },
            { from: "1c", to: "2a", transition: "advance", reason: "locked_car", step: 22 }
          ];
          yield { tag: "approach_turn", hfsm: { phase: 2, code: "2a", label: "視角對準車", retreatTo: "1b", advanceTo: "2b", transition: "stay", reason: "centering" } };
          return { ok: true };
        });
        """
        try controller.hotReload(projectDir: projectRoot.path, taskScripts: [guardsJS, jsHistTask], entrySkill: "js_hist", activate: true).get()
        _ = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(controller.hfsmCompletedCodes, ["1b", "1c", "2a"])
        XCTAssertEqual(controller.hfsmHistory.count, 2)
        XCTAssertEqual(controller.hfsmHistory[1].reason, "locked_car")
        controller.stop()

        // Part B: Legacy FSM script omitting `hfsm` gracefully falls back to `nil`
        let legacyJS = """
        registerSkill("legacy_only", function*(ctx, cfg) {
          yield { r2: 0.4, tag: "legacy_drive" };
          return { ok: true };
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: MockMatcher { _, _ in 0.0 })
        try host.hotReload(taskScripts: [legacyJS], entrySkill: "legacy_only").get()
        let legRes = host.step(obs: makeObs())
        XCTAssertEqual(legRes.action.tag, "legacy_drive")
        XCTAssertNil(legRes.action.hfsm)
        XCTAssertNil(host.latestHFSM)
        XCTAssertNil(host.hfsmPhase)
        XCTAssertNil(host.hfsmCode)
        XCTAssertNil(host.hfsmLabel)
        XCTAssertNil(host.statusDictionary()["hfsm"])

        // Part C: V3ClipFrameTelemetry (60 Hz telemetry.jsonl) + V3PipelineOutput + V3HFSMState.parse edge cases
        let clipWithHFSM = V3ClipFrameTelemetry(
            s1State: "in_vehicle",
            motionEma: 2.4,
            upperHoodLCR: [0.8, 0.8, 0.8],
            rawFrameDiff: 4.1,
            actConf: 0.9,
            rawActConf: 0.9,
            oodConf: 0.95,
            rawNeuralRiskProb: 0.1,
            fsmActive: true,
            fsmDryRun: false,
            fsmTag: "bold_stuck_reverse",
            hfsmPhase: 5,
            hfsmCode: "5c",
            hfsmLabel: "物理卡住脫困",
            fsmAction: nil,
            mlAct: V3ClipActionSnapshot(),
            appliedAction: V3ClipActionSnapshot(),
            divergenceDetected: false
        )
        let clipDict = clipWithHFSM.toDictionary()
        let clipHfsm = try XCTUnwrap(clipDict["hfsm"] as? [String: Any])
        XCTAssertEqual(clipHfsm["phase"] as? Int, 5)
        XCTAssertEqual(clipHfsm["code"] as? String, "5c")
        XCTAssertEqual(clipHfsm["label"] as? String, "物理卡住脫困")
        XCTAssertEqual(clipDict["hfsmPhase"] as? Int, 5)
        XCTAssertEqual(clipDict["hfsmCode"] as? String, "5c")
        XCTAssertEqual(clipDict["hfsmLabel"] as? String, "物理卡住脫困")
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: clipDict).count, 64)

        let clipLegacyDict = V3ClipFrameTelemetry.empty.toDictionary()
        XCTAssertNil(clipLegacyDict["hfsm"])
        XCTAssertNil(clipLegacyDict["hfsmPhase"])
        XCTAssertNil(V3PipelineOutput.empty.hfsm)

        let outWithHFSM = V3PipelineOutput(
            valid: true,
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 120, l2: 0,
            buttons: 0, activeKeys: [],
            s2: .initial, s1: .empty, s0: .empty,
            fsmOverride: "pos:bold_exit_to_road",
            safetyBrakeActive: false, lowConfCaution: false,
            needsVLMMenuAssist: false, humanTakeover: false,
            totalAneMs: 4.0, rewardProxy: 0.0,
            explanationZh: "test", timestampSec: 1.0,
            hfsmPhase: 5, hfsmCode: "5b", hfsmLabel: "先上馬路"
        )
        XCTAssertEqual(outWithHFSM.hfsm, V3HFSMState(phase: 5, code: "5b", label: "先上馬路"))

        // Parse edge cases: inferred phase, empty dict -> nil, boolean phase rejected, clamp 0..6
        XCTAssertEqual(V3HFSMState.parse(from: ["code": "6a", "label": "對準店門連滾進庫"]), V3HFSMState(phase: 6, code: "6a", label: "對準店門連滾進庫"))
        XCTAssertEqual(V3HFSMState.parse(from: ["code": "INT-1", "label": "落水逃生"]), V3HFSMState(phase: 0, code: "INT-1", label: "落水逃生"))
        XCTAssertEqual(V3HFSMState.parse(from: ["phase": true, "code": "2b", "label": "邊走邊測距逼近"]), V3HFSMState(phase: 2, code: "2b", label: "邊走邊測距逼近"))
        XCTAssertEqual(V3HFSMState.parse(from: ["phase": 99, "code": "6c", "label": "成交結算回 1"])?.phase, 6)
        XCTAssertNil(V3HFSMState.parse(from: [:]))
        XCTAssertNil(V3HFSMState.parse(from: NSNull()))
    }

    /// BEV V3.8n (#2845): Deep 35-Node HFSM Bridge — `callStack`, `returnTo`, `depth`, `triedPlaybooks`,
    /// `loopAlert`, `hotspots` (`__FSM_HFSM_HOTSPOTS__`), 64-entry ring cap, lightweight 60Hz `V3ClipFrameTelemetry`,
    /// and defensive legacy `"5c" -> "5c-0"` normalization!
    func testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {}, action: act }; };
        """
        let deepTaskJS = """
        registerSkill("deep_hfsm", function*(ctx, cfg) {
          globalThis.__FSM_HFSM_COMPLETED_CODES__ = ["1b", "1c", "2a", "2b", "2c", "3a", "3b", "4a", "4b", "4c", "4d", "4e", "5a"];
          globalThis.__FSM_HFSM_HOTSPOTS__ = {
            totalTicks: 420,
            topStates: [
              { code: "5a", label: "馬路巡航", pct: 62.5, hits: 5, retreats: 2 },
              { code: "5c-3", label: "內角脫鉤", pct: 18.0, hits: 2, retreats: 1 }
            ],
            topEdges: [
              { from: "5c-0", to: "5c-3", count: 2, isLoop: false },
              { from: "2a", to: "1c", count: 4, isLoop: true }
            ]
          };
          yield {
            r2: 0.0, l2: 0.50, tag: "pos:stuck_5c3_inside_corner",
            hfsm: {
              phase: 5, code: "5c-3", label: "內角脫鉤",
              retreatTo: "5c-0", advanceTo: "5a", transition: "advance", reason: "inside_corner_clip",
              callStack: ["5a", "5c-0", "5c-3"], returnTo: "5a", depth: 2,
              triedPlaybooks: ["5c-1"],
              loopAlert: { active: true, pattern: "2a<->1c", count: 4, windowSec: 11.4 }
            }
          };
          // Stress 70 transitions without __FSM_HFSM_HISTORY__ -> Swift ring MUST cap cleanly at 64 entries!
          const seq = ["5c-0", "5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6", "5a", "5b", "5d"];
          for (let i = 0; i < 70; i++) {
            const c = seq[i % seq.length];
            yield { tag: "tick_" + i, hfsm: { phase: 5, code: c, label: c, transition: "advance", reason: "step_" + i } };
          }
          return { ok: true };
        });
        """

        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, deepTaskJS],
            entrySkill: "deep_hfsm",
            activate: true
        ).get()

        let s1 = try XCTUnwrap(controller.step(obs: makeObs()))
        let h1 = try XCTUnwrap(s1.action.hfsm)
        XCTAssertEqual(h1.code, "5c-3")
        XCTAssertEqual(h1.callStack, ["5a", "5c-0", "5c-3"])
        XCTAssertEqual(h1.returnTo, "5a")
        XCTAssertEqual(h1.depth, 2)
        XCTAssertEqual(h1.triedPlaybooks, ["5c-1"])
        XCTAssertEqual(h1.loopAlert, V3HFSMLoopAlert(active: true, pattern: "2a<->1c", count: 4, windowSec: 11.4))

        let st = controller.statusDictionary()
        let stHfsm = try XCTUnwrap(st["hfsm"] as? [String: Any])
        XCTAssertEqual(stHfsm["callStack"] as? [String], ["5a", "5c-0", "5c-3"])
        XCTAssertEqual(stHfsm["returnTo"] as? String, "5a")
        XCTAssertEqual(stHfsm["depth"] as? Int, 2)
        XCTAssertEqual(stHfsm["triedPlaybooks"] as? [String], ["5c-1"])
        let stLoop = try XCTUnwrap(stHfsm["loopAlert"] as? [String: Any])
        XCTAssertEqual(stLoop["active"] as? Bool, true)
        XCTAssertEqual(stLoop["pattern"] as? String, "2a<->1c")
        XCTAssertEqual(stLoop["count"] as? Int, 4)
        let stHotspots = try XCTUnwrap(stHfsm["hotspots"] as? [String: Any])
        XCTAssertEqual(stHotspots["totalTicks"] as? Int, 420)
        let topStates = try XCTUnwrap(stHotspots["topStates"] as? [[String: Any]])
        XCTAssertEqual(topStates.count, 2)
        XCTAssertEqual(topStates[1]["code"] as? String, "5c-3")
        let topEdges = try XCTUnwrap(stHotspots["topEdges"] as? [[String: Any]])
        XCTAssertEqual(topEdges[1]["isLoop"] as? Bool, true)
        XCTAssertEqual(controller.hfsmCompletedCodes.count, 13)
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: st).count, 128)

        // Step 70 more ticks -> history ring MUST cap at exact 64 entries!
        for _ in 0..<70 {
            _ = controller.step(obs: makeObs())
        }
        XCTAssertEqual(controller.hfsmHistory.count, V3MinimalFSMHost.maxHFSMHistoryEntries)
        XCTAssertEqual(controller.hfsmHistory.count, 64)

        // Lightweight 60Hz V3ClipFrameTelemetry MUST include callStack/returnTo/loopPattern and MUST NOT include hotspots!
        let clip60 = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 0.4, upperHoodLCR: [0.8, 0.8, 0.8],
            rawFrameDiff: 1.0, actConf: 0.9, rawActConf: 0.9, oodConf: 0.9, rawNeuralRiskProb: 0.1,
            fsmActive: true, fsmDryRun: false, fsmTag: "pos:stuck_5c3_inside_corner",
            hfsmPhase: 5, hfsmCode: "5c-3", hfsmLabel: "內角脫鉤",
            hfsmRetreatTo: "5c-0", hfsmAdvanceTo: "5a", hfsmTransition: "advance", hfsmReason: "clip",
            hfsmCallStack: ["5a", "5c-0", "5c-3"], hfsmReturnTo: "5a", hfsmLoopPattern: "2a<->1c",
            fsmAction: nil, mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(),
            divergenceDetected: false
        )
        let clipDict = clip60.toDictionary()
        XCTAssertEqual(clipDict["hfsmCode"] as? String, "5c-3")
        XCTAssertEqual(clipDict["hfsmTransition"] as? String, "advance")
        XCTAssertEqual(clipDict["hfsmCallStack"] as? [String], ["5a", "5c-0", "5c-3"])
        XCTAssertEqual(clipDict["hfsmReturnTo"] as? String, "5a")
        XCTAssertEqual(clipDict["hfsmLoopPattern"] as? String, "2a<->1c")
        XCTAssertNil(clipDict["hfsmHotspots"], "60Hz JSONL MUST stay lightweight and NEVER embed full hotspot tables!")
        let clipHfsmObj = try XCTUnwrap(clipDict["hfsm"] as? [String: Any])
        XCTAssertNil(clipHfsmObj["hotspots"])
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: clipDict).count, 64)

        // Legacy "5c" normalization check
        XCTAssertEqual(V3HFSMState.parse(from: ["phase": 5, "code": "5c", "label": "舊版脫困"])?.code, "5c-0")
    }

    /// BEV V3.8o (#2863 Item 3): `stop()` preserves the final post-epoch HFSM (`hfsm`, `hotspots`, `history`,
    /// `completedCodes`) in `statusDictionary()` with `active: false` so Vic can inspect post-epoch Hotspot Profiler
    /// stats on `:8767/hfsm` and App, and cleanly resets all HFSM telemetry on next `activateCurrentScript` / `hotReload`!
    func testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {}, action: act }; };
        """
        let epochTaskJS = """
        registerSkill("epoch_hotspots", function*(ctx, cfg) {
          globalThis.__FSM_HFSM_COMPLETED_CODES__ = ["1b", "2a", "3b", "4e"];
          globalThis.__FSM_HFSM_HOTSPOTS__ = {
            totalTicks: 912,
            topStates: [
              { code: "5a", label: "馬路巡航", pct: 54.0, hits: 7, retreats: 1 },
              { code: "5c-4", label: "三點調頭", pct: 22.5, hits: 3, retreats: 2 }
            ],
            topEdges: [
              { from: "5c-0", to: "5c-4", count: 3, isLoop: false },
              { from: "1a", to: "2a", count: 9, isLoop: true }
            ]
          };
          yield {
            r2: 0.50, tag: "pos:bold_drive_cruise",
            hfsm: {
              phase: 5, code: "5a", label: "馬路巡航",
              retreatTo: "5c-0", advanceTo: "6a", transition: "advance", reason: "cruise_to_shop",
              callStack: ["5a"], depth: 1
            }
          };
          yield {
            r2: 0.0, l2: 0.50, tag: "pos:stuck_5c4_three_point",
            hfsm: {
              phase: 5, code: "5c-4", label: "三點調頭",
              retreatTo: "5c-0", advanceTo: "5a", transition: "retreat", reason: "wall_pin",
              callStack: ["5a", "5c-0", "5c-4"], returnTo: "5a", depth: 2,
              triedPlaybooks: ["5c-2"]
            }
          };
          return { ok: true };
        });
        """

        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, epochTaskJS],
            entrySkill: "epoch_hotspots",
            activate: true
        ).get()
        _ = try XCTUnwrap(controller.step(obs: makeObs()))
        _ = try XCTUnwrap(controller.step(obs: makeObs()))

        // Stop AI (end of epoch) -> `active: false` & `activeCallStack: []`, while HFSM + Hotspots + History + CompletedCodes STAY!
        controller.stop()
        let postStop = controller.statusDictionary()
        XCTAssertEqual(postStop["active"] as? Bool, false)
        XCTAssertEqual((postStop["activeCallStack"] as? [String])?.isEmpty, true)
        let hfsmAfterStop = try XCTUnwrap(postStop["hfsm"] as? [String: Any], "Post-stop status MUST retain final hfsm snapshot!")
        XCTAssertEqual(hfsmAfterStop["code"] as? String, "5c-4")
        let hsAfterStop = try XCTUnwrap(postStop["hfsmHotspots"] as? [String: Any], "Post-stop status MUST retain hfsmHotspots!")
        XCTAssertEqual(hsAfterStop["totalTicks"] as? Int, 912)
        let nestedHs = try XCTUnwrap(hfsmAfterStop["hotspots"] as? [String: Any])
        XCTAssertEqual(nestedHs["totalTicks"] as? Int, 912)
        XCTAssertEqual((postStop["hfsmCompletedCodes"] as? [String])?.count, 4)
        XCTAssertGreaterThanOrEqual((postStop["hfsmHistory"] as? [[String: Any]])?.count ?? 0, 2)
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: postStop).count, 128)

        // Start next run (`activateCurrentScript`) -> cleanly wipes previous epoch's HFSM / hotspots / history!
        let restarted = controller.activateCurrentScript()
        XCTAssertTrue(restarted.ok)
        let afterRestart = controller.statusDictionary()
        XCTAssertEqual(afterRestart["active"] as? Bool, true)
        XCTAssertNil(afterRestart["hfsm"], "Next start_ai MUST cleanly reset previous epoch's hfsm snapshot!")
        XCTAssertNil(afterRestart["hfsmHotspots"], "Next start_ai MUST cleanly reset previous epoch's hotspots!")
        XCTAssertTrue(controller.hfsmHistory.isEmpty)
        XCTAssertTrue(controller.hfsmCompletedCodes.isEmpty)

        // Step once, then reload with `activate: false` -> ALSO cleanly resets!
        _ = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertNotNil(controller.hfsmHotspots)
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, epochTaskJS],
            entrySkill: "epoch_hotspots",
            activate: false
        ).get()
        let afterLoadIdle = controller.statusDictionary()
        XCTAssertEqual(afterLoadIdle["active"] as? Bool, false)
        XCTAssertNil(afterLoadIdle["hfsm"])
        XCTAssertNil(afterLoadIdle["hfsmHotspots"])
        XCTAssertTrue(controller.hfsmHistory.isEmpty)
    }

    /// BEV V3.8p (#2875/#2877 P0): Two-layer anti-hang JS execution watchdog:
    ///   - (A) Layer 1 (`preludeJS` `FSM_ZERO_YIELD_WATCHDOG`): runaway zero-yield `ctx.call` loop (even wrapped in try/catch!)
    ///         aborts cleanly in < 50ms, emits strictly neutral safe controls (`0,0,0,0,0,0,[]`), increments `watchdogTriggerCount`,
    ///         and cleanly recovers on reload.
    ///   - (B) Circuit breaker: > `maxConsecutiveWatchdogRecoveries` consecutive zero-yield watchdog trips escalate to `emergencyStop=true`.
    ///   - (C) Layer 2 (single-owner serial JSC queue + 150ms hard wall-clock timeout): genuine `while(true){}` infinite JS loop
    ///         returns neutral safe controls in < 250ms, NEVER hangs main thread or `statusDictionary()`, isolates the hung slot,
    ///         and recovers cleanly when reloaded with a healthy script!
    func testV38pWatchdogZeroYieldAndInfiniteLoopProtection() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {}, action: act }; };
        """
        let runawayZeroYieldJS = """
        registerSkill("noop_zero_yield", function*(ctx) {
          return { ok: false, reason: "retry" };
        });
        registerSkill("runaway_caller", function*(ctx) {
          while (true) {
            yield* ctx.call("noop_zero_yield");
          }
        });
        """
        let swallowedOnceZeroYieldJS = """
        registerSkill("noop_zero_yield", function*(ctx) {
          return { ok: false, reason: "retry" };
        });
        registerSkill("swallowed_caller", function*(ctx) {
          try {
            while (true) {
              yield* ctx.call("noop_zero_yield");
            }
          } catch (_swallowed) {
            yield { lx: 0.9, ly: -0.9, rx: 0.8, ry: -0.5, r2: 0.8, l2: 0.0, buttons: ["cross"], tag: "should_never_escape" };
          }
        });
        """
        let healthyJS = """
        registerSkill("healthy_cruise", function*(ctx) {
          while (true) {
            yield { lx: 0.1, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.45, l2: 0.0, buttons: [], tag: "healthy_tick" };
          }
        });
        """
        let infiniteLoopJS = """
        registerSkill("infinite_while_true", function*(ctx) {
          while (true) {}
        });
        """

        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let nonZeroMlAct = MinimalAction(lx: 0.85, ly: -0.90, rx: 0.78, ry: -0.15, r2: 0.75, l2: 0.0, buttons: ["cross"], tag: "stale_ml")
        let dangerObs = MinimalObs(
            s1: "on_foot", motion: 0.5, zDelta: 0.1, dt: 0.033, engineRunning: false,
            mlAct: nonZeroMlAct, rawFrame: nil
        )

        // (A) Layer 1: Runaway zero-yield `ctx.call` loop (even swallowing JS exceptions!) via V3MinimalFSMController
        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, runawayZeroYieldJS],
            entrySkill: "runaway_caller",
            activate: true
        ).get()
        let t0A = CFAbsoluteTimeGetCurrent()
        let resA = try XCTUnwrap(controller.step(obs: dangerObs))
        let dtA = CFAbsoluteTimeGetCurrent() - t0A
        XCTAssertLessThan(dtA, 0.25, "Layer 1 zero-yield watchdog MUST return in < 250ms (got \(dtA)s)")
        XCTAssertEqual(resA.action.lx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resA.action.ly, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resA.action.rx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resA.action.ry, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resA.action.r2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resA.action.l2, 0.0, accuracy: 1e-6)
        XCTAssertTrue(resA.action.buttons.isEmpty, "Watchdog MUST emit strictly neutral safe buttons=[]")
        XCTAssertEqual(resA.action.tag, "fsm_watchdog_neutral")
        XCTAssertEqual(resA.guardFlags["fsmWatchdogTriggered"] as? Bool, true)
        XCTAssertTrue((resA.stopReason ?? "").contains("FSM_ZERO_YIELD_WATCHDOG"))
        XCTAssertTrue(resA.taskDone)
        XCTAssertFalse(resA.emergencyStop, "First watchdog trip should allow clean auto-recovery")

        let stA = controller.statusDictionary()
        XCTAssertEqual(stA["watchdogTriggerCount"] as? Int, 1)
        XCTAssertEqual(stA["consecutiveWatchdogTrips"] as? Int, 1)
        XCTAssertEqual(stA["tickTimeoutMs"] as? Int, 150)
        XCTAssertTrue(((stA["lastWatchdogReason"] as? String) ?? "").contains("FSM_ZERO_YIELD_WATCHDOG"))
        XCTAssertGreaterThan(try JSONSerialization.data(withJSONObject: stA).count, 64)

        // (B) Circuit Breaker: 3 more consecutive trips via `activateCurrentScript()` escalate to `emergencyStop=true`!
        var lastRes = resA
        for tripIdx in 2...4 {
            XCTAssertTrue(controller.activateCurrentScript().ok)
            lastRes = try XCTUnwrap(controller.step(obs: dangerObs))
            XCTAssertEqual(lastRes.action.tag, "fsm_watchdog_neutral")
            if tripIdx <= V3MinimalFSMHost.maxConsecutiveWatchdogRecoveries {
                XCTAssertFalse(lastRes.emergencyStop)
            } else {
                XCTAssertTrue(lastRes.emergencyStop, "Exceeding maxConsecutiveWatchdogRecoveries MUST trip circuit breaker!")
                XCTAssertEqual(lastRes.stopReason, "FSM_WATCHDOG_CIRCUIT_BREAKER")
            }
        }
        XCTAssertEqual(controller.watchdogTriggerCount, 4)

        // Clean recovery on hotReload with healthy script resets consecutive trips to 0!
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, healthyJS],
            entrySkill: "healthy_cruise",
            activate: true
        ).get()
        let okRes = try XCTUnwrap(controller.step(obs: dangerObs))
        XCTAssertEqual(okRes.action.tag, "healthy_tick")
        XCTAssertEqual(okRes.action.r2, 0.45, accuracy: 1e-6)
        XCTAssertEqual(controller.statusDictionary()["consecutiveWatchdogTrips"] as? Int, 0)

        // (B2) Layer 1 swallowed-once guard: even if user JS catches FSM_ZERO_YIELD_WATCHDOG and yields non-zero sticks,
        // `__watchdogTripped` in `__tick` STILL overrides it with strictly neutral safe controls!
        try controller.hotReload(
            projectDir: projectRoot.path,
            taskScripts: [guardsJS, swallowedOnceZeroYieldJS],
            entrySkill: "swallowed_caller",
            activate: true
        ).get()
        let swRes = try XCTUnwrap(controller.step(obs: dangerObs))
        XCTAssertEqual(swRes.action.tag, "fsm_watchdog_neutral")
        XCTAssertEqual(swRes.action.r2, 0.0, accuracy: 1e-6)
        XCTAssertTrue(swRes.action.buttons.isEmpty)
        XCTAssertEqual(swRes.guardFlags["fsmWatchdogTriggered"] as? Bool, true)
        XCTAssertTrue((swRes.stopReason ?? "").contains("FSM_ZERO_YIELD_WATCHDOG"))

        // (C) Layer 2: Genuine `while (true) {}` infinite JS loop on production 150ms steady-state timeout (`coldCompileGraceTicks: 0`)!
        let host = V3MinimalFSMHost(
            staticGuardsSource: guardsJS,
            matcher: MockMatcher { _, _ in 0.0 },
            tickTimeoutSec: V3MinimalFSMHost.defaultTickTimeoutSec,
            coldCompileGraceTicks: 0
        )
        try host.hotReload(taskScripts: [infiniteLoopJS], entrySkill: "infinite_while_true").get()
        let t0C = CFAbsoluteTimeGetCurrent()
        let resC = host.step(obs: dangerObs)
        let dtC = CFAbsoluteTimeGetCurrent() - t0C
        XCTAssertGreaterThanOrEqual(dtC, 0.13, "Layer 2 timeout must wait ~150ms budget before tripping")
        XCTAssertLessThan(dtC, 0.25, "Layer 2 genuine while(true){} watchdog MUST return in < 250ms (got \(dtC)s)!")
        XCTAssertEqual(resC.action.lx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resC.action.ly, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resC.action.rx, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resC.action.ry, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resC.action.r2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(resC.action.l2, 0.0, accuracy: 1e-6)
        XCTAssertTrue(resC.action.buttons.isEmpty)
        XCTAssertEqual(resC.action.tag, "fsm_watchdog_neutral")
        XCTAssertEqual(resC.guardFlags["fsmWatchdogTriggered"] as? Bool, true)
        XCTAssertEqual(resC.guardFlags["fsmWatchdogTimeout"] as? Bool, true)
        XCTAssertEqual(resC.stopReason, "FSM_TICK_TIMEOUT_150MS")
        XCTAssertTrue(resC.taskDone)
        XCTAssertEqual(host.watchdogTriggerCount, 1)
        XCTAssertEqual(host.lastWatchdogReason, "FSM_TICK_TIMEOUT_150MS")

        // `statusDictionary()` NEVER blocks after quarantining the hung JS slot, and reloading a healthy script works cleanly!
        let stC = host.statusDictionary()
        XCTAssertEqual(stC["watchdogTriggerCount"] as? Int, 1)
        XCTAssertEqual(stC["lastWatchdogReason"] as? String, "FSM_TICK_TIMEOUT_150MS")
        try host.hotReload(taskScripts: [healthyJS], entrySkill: "healthy_cruise").get()
        let recoveredRes = host.step(obs: dangerObs)
        XCTAssertEqual(recoveredRes.action.tag, "healthy_tick")
        XCTAssertEqual(recoveredRes.action.r2, 0.45, accuracy: 1e-6)
        XCTAssertEqual(host.consecutiveWatchdogTrips, 0)
    }

    /// BEV V3.8v (#2978/#2980): Cold `JavaScriptCore` lazy bytecode-compile grace (`700ms` for first `6` ticks)
    /// MUST allow a `220ms` cold Tick 1 (like `10k`-line `steal_and_sell_car` under live 56 FPS load) to succeed
    /// with `watchdogTriggerCount == 0`, while steady-state ticks (`completedTicks >= 6`) STILL enforce the strict
    /// `150ms` watchdog (`FSM_TICK_TIMEOUT_150MS` in `< 250ms` with neutral controls), Tick-1 excessive hangs still
    /// trip `FSM_TICK_TIMEOUT_700MS`, and the REAL 18-skill `config/fsm/` production bundle executes Tick 1 cleanly!
    func testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog() throws {
        let guardsJS = """
        function checkStaticGuards(obs, act) { return { stop: false, flags: {} }; }
        """
        let coldThenSteadyHangJS = """
        registerSkill("cold_then_steady", function*(ctx) {
          let tick = 0;
          while (true) {
            tick++;
            if (tick === 1) {
              // Simulate 220ms cold JSC bytecode compilation (> 150ms steady-state, < 700ms cold grace)
              const tEnd = Date.now() + 220;
              while (Date.now() < tEnd) {}
              yield { lx: 0.0, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.38, l2: 0.0, buttons: [], tag: "cold_tick_1_ok" };
            } else if (tick <= 6) {
              yield { lx: 0.0, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.42, l2: 0.0, buttons: [], tag: "warm_tick_" + tick };
            } else {
              // Tick 7 (steady state, completedTicks == 6 >= 6): bounded 320ms stall (> 150ms steady-state watchdog!)
              const tEnd = Date.now() + 320;
              while (Date.now() < tEnd) {}
              yield { lx: 0.9, ly: -0.9, rx: 0.0, ry: 0.0, r2: 0.90, l2: 0.0, buttons: ["cross"], tag: "must_not_reach" };
            }
          }
        });
        """
        let tick1HangBoundedJS = """
        registerSkill("tick1_over_700ms", function*(ctx) {
          const tEnd = Date.now() + 900;
          while (Date.now() < tEnd) {}
          yield { lx: 0.8, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.8, l2: 0.0, buttons: [], tag: "never" };
        });
        """

        let dangerObs = MinimalObs(
            s1: "on_foot", motion: 0.2, zDelta: 0.05, dt: 0.033, engineRunning: false,
            mlAct: MinimalAction(lx: 0.8, ly: -0.8, rx: 0.5, ry: 0.0, r2: 0.7, l2: 0.0, buttons: ["cross"], tag: "stale_ml"),
            rawFrame: nil
        )

        // (A) Default production host (`tickTimeoutSec = 0.150`, `coldCompileTickTimeoutSec = 0.700`, `coldCompileGraceTicks = 6`)
        let host = V3MinimalFSMHost(
            staticGuardsSource: guardsJS,
            matcher: MockMatcher { _, _ in 0.0 }
        )
        XCTAssertEqual(host.tickTimeoutSec, 0.150, accuracy: 1e-6)
        XCTAssertEqual(host.coldCompileTickTimeoutSec, 0.700, accuracy: 1e-6)
        XCTAssertEqual(host.coldCompileGraceTicks, 6)
        let stInit = host.statusDictionary()
        XCTAssertEqual(stInit["tickTimeoutMs"] as? Int, 150)
        XCTAssertEqual(stInit["coldCompileTickTimeoutMs"] as? Int, 700)
        XCTAssertEqual(stInit["coldCompileGraceTicks"] as? Int, 6)

        try host.hotReload(taskScripts: [coldThenSteadyHangJS], entrySkill: "cold_then_steady").get()

        // Tick 1: 220ms simulated cold compile MUST succeed cleanly (`watchdogTriggerCount == 0`)!
        let r1 = host.step(obs: dangerObs)
        XCTAssertEqual(r1.action.tag, "cold_tick_1_ok", "BEV V3.8v: 220ms cold Tick 1 MUST succeed within 700ms cold-compile grace!")
        XCTAssertEqual(r1.action.r2, 0.38, accuracy: 1e-6)
        XCTAssertFalse(r1.emergencyStop)
        XCTAssertFalse(r1.taskDone)
        XCTAssertEqual(host.watchdogTriggerCount, 0)

        // Ticks 2..6: complete remaining cold-grace ticks cleanly
        for tickIdx in 2...6 {
            let rk = host.step(obs: dangerObs)
            XCTAssertEqual(rk.action.tag, "warm_tick_\(tickIdx)")
            XCTAssertEqual(host.watchdogTriggerCount, 0)
        }

        // Tick 7 (steady state, `completedTicks == 6`): 320ms stall MUST trip strict 150ms watchdog in < 250ms!
        let t0Steady = CFAbsoluteTimeGetCurrent()
        let r7 = host.step(obs: dangerObs)
        let dtSteady = CFAbsoluteTimeGetCurrent() - t0Steady
        XCTAssertGreaterThanOrEqual(dtSteady, 0.13, "Steady-state watchdog must wait ~150ms budget")
        XCTAssertLessThan(dtSteady, 0.25, "BEV V3.8v: Steady-state Tick 7 >150ms MUST trip in < 250ms (got \(dtSteady)s)!")
        XCTAssertEqual(r7.action.tag, "fsm_watchdog_neutral")
        XCTAssertEqual(r7.action.r2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(r7.action.lx, 0.0, accuracy: 1e-6)
        XCTAssertTrue(r7.action.buttons.isEmpty)
        XCTAssertEqual(r7.guardFlags["fsmWatchdogTriggered"] as? Bool, true)
        XCTAssertEqual(r7.guardFlags["fsmWatchdogTimeout"] as? Bool, true)
        XCTAssertEqual(r7.stopReason, "FSM_TICK_TIMEOUT_150MS")
        XCTAssertEqual(host.watchdogTriggerCount, 1)

        // (B) Even on cold Tick 1, an actual hang > 700ms MUST still be caught cleanly by `FSM_TICK_TIMEOUT_700MS`!
        let hostHang = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: MockMatcher { _, _ in 0.0 })
        try hostHang.hotReload(taskScripts: [tick1HangBoundedJS], entrySkill: "tick1_over_700ms").get()
        let t0ColdHang = CFAbsoluteTimeGetCurrent()
        let rColdHang = hostHang.step(obs: dangerObs)
        let dtColdHang = CFAbsoluteTimeGetCurrent() - t0ColdHang
        XCTAssertGreaterThanOrEqual(dtColdHang, 0.65, "Cold Tick 1 timeout must honor 700ms grace")
        XCTAssertLessThan(dtColdHang, 0.95, "Cold Tick 1 hang MUST still be caught cleanly < 950ms (got \(dtColdHang)s)!")
        XCTAssertEqual(rColdHang.action.tag, "fsm_watchdog_neutral")
        XCTAssertEqual(rColdHang.stopReason, "FSM_TICK_TIMEOUT_700MS")
        XCTAssertEqual(hostHang.watchdogTriggerCount, 1)

        // (C) Real production `config/fsm/` 18-skill bundle cold Tick 1 (`entrySkill: "main_loop"`) MUST complete with `watchdogTriggerCount == 0`!
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let controller = V3MinimalFSMController()
        let loadRes = controller.loadDefaultBundle(
            projectDir: projectRoot,
            entrySkill: "main_loop",
            dryRun: false
        )
        XCTAssertTrue(loadRes.ok, "Production config/fsm/ bundle MUST load cleanly: \(loadRes.error ?? "")")
        XCTAssertGreaterThanOrEqual(controller.registeredSkills.count, 18)
        let prodStep1 = try XCTUnwrap(controller.step(obs: dangerObs))
        XCTAssertFalse(prodStep1.emergencyStop, "Production bundle cold Tick 1 MUST NOT emergencyStop: \(prodStep1.stopReason ?? "")")
        XCTAssertTrue(prodStep1.action.tag != "fsm_watchdog_neutral", "Production bundle cold Tick 1 MUST NOT trip watchdog!")
        XCTAssertEqual(controller.watchdogTriggerCount, 0)
        XCTAssertFalse(prodStep1.callStack.isEmpty)
        // Execute 7 more steady-state ticks (crossing completedTicks >= 6 -> strict 150ms steady-state!) -> 0 trips!
        for _ in 0..<7 {
            let s = try XCTUnwrap(controller.step(obs: dangerObs))
            XCTAssertFalse(s.emergencyStop)
            XCTAssertEqual(controller.watchdogTriggerCount, 0)
        }
        controller.stop()
    }

    private func makeSyntheticRingCGImage(width w: Int, height h: Int, drawRing: Bool) -> CGImage {
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let cx = Double(w) * 0.5
        let cy = Double(h) * 0.5
        for y in 0..<h {
            for x in 0..<w {
                let off = (y * w + x) * 4
                var r: UInt8 = 18, g: UInt8 = 20, b: UInt8 = 22
                if drawRing {
                    let d = hypot(Double(x) - cx, Double(y) - cy)
                    if d <= 5.0 {
                        r = 245; g = 245; b = 245
                    } else if d <= 12.0 {
                        r = 220; g = 110; b = 150
                    }
                }
                bytes[off] = b
                bytes[off + 1] = g
                bytes[off + 2] = r
                bytes[off + 3] = 255
            }
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        let ctx = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs, bitmapInfo: info)!
        return ctx.makeImage()!
    }
}
