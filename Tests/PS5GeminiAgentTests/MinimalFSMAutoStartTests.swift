#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import Foundation
@testable import PS5GeminiAgent

final class MinimalFSMAutoStartTests: XCTestCase {
    private var projectRootURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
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

    func testLoadDefaultBundleLoadsAllRealSkillsAndActivates() {
        let controller = V3MinimalFSMController()
        let res = controller.loadDefaultBundle(
            projectDir: projectRootURL,
            entrySkill: "steal_and_sell_car",
            dryRun: false
        )
        XCTAssertTrue(res.ok, "loadDefaultBundle should succeed: \(res.error ?? "")")
        XCTAssertTrue(res.error == nil)
        XCTAssertTrue(controller.isActive)
        XCTAssertTrue(controller.hasCurrentScript)
        XCTAssertTrue(controller.isDefaultBundleLoaded)
        XCTAssertEqual(controller.currentEntrySkill, "steal_and_sell_car")

        let expectedSkills = [
            "steal_and_sell_car",
            "steal_car",
            "qte_lockpick",
            "qte_mash_square",
            "qte_prompt_guard",
            "opt_a_toggle_shield",
            "set_paynspray_waypoint",
            "k3_hotwire",
            "sell_car_menu"
        ]
        let registered = Set(controller.registeredSkills)
        for skill in expectedSkills {
            XCTAssertTrue(registered.contains(skill), "Expected registered skill '\(skill)', got \(controller.registeredSkills)")
        }

        let statusBefore = controller.statusDictionary()
        let statusSkills = Set((statusBefore["registeredSkills"] as? [String]) ?? [])
        for skill in expectedSkills {
            XCTAssertTrue(statusSkills.contains(skill), "statusDictionary missing registered skill '\(skill)'")
        }
        XCTAssertEqual((statusBefore["activeCallStack"] as? [String]) ?? [], ["steal_and_sell_car"])

        // Execute a few ticks on_foot and confirm SF runs without emergency stop
        for _ in 0..<5 {
            guard let step = controller.step(obs: makeObs(s1: "on_foot", motion: 0.4)) else {
                XCTFail("Expected non-nil step result while active")
                return
            }
            XCTAssertFalse(step.emergencyStop, "Unexpected emergency stop: \(step.stopReason ?? "")")
            XCTAssertFalse(step.taskDone)
            XCTAssertTrue(step.callStack.first == "steal_and_sell_car", "Expected entry skill on call stack, got \(step.callStack)")
        }

        // Stopping must clear active state and activeCallStack
        controller.stop()
        XCTAssertFalse(controller.isActive)
        XCTAssertEqual(controller.activeCallStack, [])
        let statusStopped = controller.statusDictionary()
        XCTAssertEqual((statusStopped["active"] as? Bool), false)
        XCTAssertEqual((statusStopped["activeCallStack"] as? [String]) ?? ["unexpected"], [])
    }

    func testLoadDefaultBundleSkipsMissingOptionalFilesAndFailsOnUnregisteredEntry() throws {
        let controller = V3MinimalFSMController()

        // Missing entry skill must fail cleanly
        let badRes = controller.loadDefaultBundle(
            projectDir: projectRootURL,
            entrySkill: "does_not_exist_skill",
            dryRun: false
        )
        XCTAssertFalse(badRes.ok)
        XCTAssertNotNil(badRes.error)
        XCTAssertFalse(controller.isActive)

        // Partial directory with only one file must skip missing files gracefully
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fsm_bundle_partial_\(UUID().uuidString)", isDirectory: true)
        let fsmDir = tmpDir.appendingPathComponent("config/fsm", isDirectory: true)
        try FileManager.default.createDirectory(at: fsmDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let srcMash = projectRootURL.appendingPathComponent("config/fsm/qte_mash_square.js")
        try FileManager.default.copyItem(at: srcMash, to: fsmDir.appendingPathComponent("qte_mash_square.js"))

        let partialController = V3MinimalFSMController()
        let okRes = partialController.loadDefaultBundle(
            projectDir: tmpDir,
            entrySkill: "qte_mash_square",
            dryRun: false
        )
        XCTAssertTrue(okRes.ok, "Partial bundle should succeed when entrySkill is registered: \(okRes.error ?? "")")
        XCTAssertEqual(partialController.registeredSkills, ["qte_mash_square"])
        XCTAssertTrue(partialController.isActive)
    }

    func testActiveCallStackTracksNestedCallsThrowAndClearsOnCompletionAndStop() throws {
        let nestedJS = """
        registerSkill("inner", function*(ctx, cfg) {
          yield { tag: "inner_1" };
          return { ok: true };
        });
        registerSkill("throwing_child", function*(ctx, cfg) {
          yield { tag: "throw_1" };
          throw new Error("child_boom");
        });
        registerSkill("middle", function*(ctx, cfg) {
          yield { tag: "middle_before" };
          yield* ctx.call("inner", {});
          yield { tag: "middle_after" };
          return { ok: true };
        });
        registerSkill("outer", function*(ctx, cfg) {
          yield { tag: "outer_start" };
          yield* ctx.call("middle", {});
          try {
            yield* ctx.call("throwing_child", {});
          } catch (e) {
            yield { tag: "outer_caught" };
          }
          return { ok: true };
        });
        """

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRootURL.path,
            taskScripts: [nestedJS],
            entrySkill: "outer",
            activate: true
        ).get()

        XCTAssertEqual(controller.activeCallStack, ["outer"])

        // Tick 1: outer yields outer_start
        let s1 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s1.action.tag, "outer_start")
        XCTAssertEqual(s1.callStack, ["outer"])
        XCTAssertEqual(controller.activeCallStack, ["outer"])

        // Tick 2: outer -> middle yields middle_before
        let s2 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s2.action.tag, "middle_before")
        XCTAssertEqual(s2.callStack, ["outer", "middle"])
        XCTAssertEqual((controller.statusDictionary()["activeCallStack"] as? [String]) ?? [], ["outer", "middle"])

        // Tick 3: outer -> middle -> inner yields inner_1
        let s3 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s3.action.tag, "inner_1")
        XCTAssertEqual(s3.callStack, ["outer", "middle", "inner"])
        XCTAssertEqual(controller.activeCallStack, ["outer", "middle", "inner"])

        // Tick 4: inner returns, middle yields middle_after
        let s4 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s4.action.tag, "middle_after")
        XCTAssertEqual(s4.callStack, ["outer", "middle"])
        XCTAssertEqual(controller.activeCallStack, ["outer", "middle"])

        // Tick 5: middle returns, outer calls throwing_child which yields throw_1
        let s5 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s5.action.tag, "throw_1")
        XCTAssertEqual(s5.callStack, ["outer", "throwing_child"])

        // Tick 6: throwing_child throws -> popped by finally -> outer catches & yields outer_caught
        let s6 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(s6.action.tag, "outer_caught")
        XCTAssertEqual(s6.callStack, ["outer"])
        XCTAssertEqual(controller.activeCallStack, ["outer"])

        // Tick 7: outer returns -> taskDone == true, activeCallStack cleared
        let s7 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertTrue(s7.taskDone)
        XCTAssertEqual(s7.callStack, [])
        XCTAssertFalse(controller.isActive)
        XCTAssertEqual(controller.activeCallStack, [])
        XCTAssertEqual((controller.statusDictionary()["activeCallStack"] as? [String]) ?? ["nonempty"], [])

        // Re-activate and test mid-stack stop() clears activeCallStack immediately
        let reactivate = controller.activateCurrentScript()
        XCTAssertTrue(reactivate.ok, "activateCurrentScript failed: \(reactivate.error ?? "")")
        _ = controller.step(obs: makeObs()) // outer_start
        _ = controller.step(obs: makeObs()) // middle_before
        _ = controller.step(obs: makeObs()) // inner_1
        XCTAssertEqual(controller.activeCallStack, ["outer", "middle", "inner"])

        controller.stop()
        XCTAssertFalse(controller.isActive)
        XCTAssertEqual(controller.activeCallStack, [])
        XCTAssertEqual((controller.statusDictionary()["activeCallStack"] as? [String]) ?? ["nonempty"], [])
    }

    func testCustomScriptCanBeLoadedInactiveAndReactivated() throws {
        let customJS = """
        registerSkill("custom_demo", function*(ctx, cfg) {
          yield { tag: "custom_step_1" };
          yield { tag: "custom_step_2" };
          return { ok: true };
        });
        """

        let controller = V3MinimalFSMController()
        try controller.hotReload(
            projectDir: projectRootURL.path,
            taskScripts: [customJS],
            entrySkill: "custom_demo",
            activate: false
        ).get()

        XCTAssertTrue(controller.hasCurrentScript)
        XCTAssertFalse(controller.isDefaultBundleLoaded)
        XCTAssertFalse(controller.isActive)
        XCTAssertEqual(controller.activeCallStack, [])
        XCTAssertEqual(controller.registeredSkills, ["custom_demo"])

        let actRes = controller.activateCurrentScript()
        XCTAssertTrue(actRes.ok, "activateCurrentScript should succeed: \(actRes.error ?? "")")
        XCTAssertTrue(controller.isActive)
        XCTAssertEqual(controller.activeCallStack, ["custom_demo"])

        let r1 = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(r1.action.tag, "custom_step_1")
        controller.stop()
        XCTAssertFalse(controller.isActive)

        // Second reactivation must restart generator from step 1
        let actRes2 = controller.activateCurrentScript()
        XCTAssertTrue(actRes2.ok)
        let r1Again = try XCTUnwrap(controller.step(obs: makeObs()))
        XCTAssertEqual(r1Again.action.tag, "custom_step_1")
    }

    func testFullSFTakeoverSuppressesLowConfCautionWhileKeepingShadowTelemetry() throws {
        // 1) Controller detects 100% SF takeover from disk fsm_node_overrides.json (1.01) & live overrides
        let controller = V3MinimalFSMController()
        let loaded = controller.loadDefaultBundle(projectDir: projectRootURL, entrySkill: "main_loop", dryRun: false)
        XCTAssertTrue(loaded.ok, "loadDefaultBundle failed: \(loaded.error ?? "")")
        XCTAssertTrue(controller.isFullSFTakeoverConfigured)
        XCTAssertTrue(controller.isActiveFullSFTakeover)
        let stFull = controller.statusDictionary()
        XCTAssertEqual(stFull["fullSFTakeover"] as? Bool, true)
        XCTAssertEqual(stFull["fullSFTakeoverConfigured"] as? Bool, true)

        // DryRun or stopped must report isActiveFullSFTakeover == false
        controller.stop()
        XCTAssertFalse(controller.isActiveFullSFTakeover)
        XCTAssertEqual(controller.statusDictionary()["fullSFTakeover"] as? Bool, false)

        // Overriding thresholds to 0.80 / 0.78 disables fullSFTakeoverConfigured in temp sandbox
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fsm_fullsf_test_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let applyLow = controller.applyOverrides([
            "version": 1,
            "nodeParams": [
                "opt_a_toggle_shield": ["takeoverActConf": 0.80, "takeoverOodConf": 0.78]
            ]
        ], projectDir: tmpDir)
        XCTAssertTrue(applyLow.ok)
        XCTAssertFalse(controller.isFullSFTakeoverConfigured)
        XCTAssertFalse(controller.isActiveFullSFTakeover)

        let apply100 = controller.applyOverrides([
            "version": 1,
            "nodeParams": [
                "opt_a_toggle_shield": ["takeoverActConf": 1.01, "takeoverOodConf": 1.01]
            ]
        ], projectDir: tmpDir)
        XCTAssertTrue(apply100.ok)
        XCTAssertTrue(controller.isFullSFTakeoverConfigured)

        // 2) WorldModelV3Pipeline suppresses lowConfCaution in statusDictionary() when 100% SF is active
        //    while keeping fullSFTakeover == true and preserving ActC/OOD telemetry fields.
        let pipeline = WorldModelV3Pipeline()
        pipeline.setMinimalFSMFullSFTakeoverActive(true)
        XCTAssertTrue(pipeline.isMinimalFSMFullSFTakeoverActive)
        let statusWithSF = pipeline.statusDictionary()
        XCTAssertEqual(statusWithSF["fullSFTakeover"] as? Bool, true)
        XCTAssertEqual(statusWithSF["lowConfCaution"] as? Bool, false)
        XCTAssertNotNil(statusWithSF["actConf"])
        XCTAssertNotNil(statusWithSF["oodConf"])

        pipeline.setMinimalFSMFullSFTakeoverActive(false)
        XCTAssertFalse(pipeline.isMinimalFSMFullSFTakeoverActive)
        XCTAssertEqual(pipeline.statusDictionary()["fullSFTakeover"] as? Bool, false)
    }

    func testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly() throws {
        // 1) Real project manifest loads dynamically (including unified_lattice_mpc & mouse_maze_escape)
        let resolvedReal = V3MinimalFSMController.resolveBundleScriptFiles(projectDir: projectRootURL)
        XCTAssertTrue(resolvedReal.loadedFromManifest, "Expected real config/fsm/fsm_bundle_manifest.json to be loaded")
        XCTAssertTrue(resolvedReal.files.contains("unified_lattice_mpc.js"))
        XCTAssertTrue(resolvedReal.files.contains("mouse_maze_escape.js"))

        let realController = V3MinimalFSMController()
        let realRes = realController.loadDefaultBundle(projectDir: projectRootURL, entrySkill: "main_loop", dryRun: false)
        XCTAssertTrue(realRes.ok, "Real manifest bundle load failed: \(realRes.error ?? "")")
        XCTAssertTrue(realController.isLoadedFromManifest)
        let realFsmDir = projectRootURL.appendingPathComponent("config/fsm", isDirectory: true)
        let expectedExistingRealFiles = resolvedReal.files.filter {
            FileManager.default.fileExists(atPath: realFsmDir.appendingPathComponent($0).path)
        }
        XCTAssertEqual(realController.loadedBundleFiles, expectedExistingRealFiles)
        let realReg = Set(realController.registeredSkills)
        XCTAssertTrue(realReg.contains("unified_lattice_mpc"))
        XCTAssertTrue(realReg.contains("mouse_maze_escape"))
        XCTAssertTrue(realReg.contains("main_loop"))
        XCTAssertEqual(realController.statusDictionary()["loadedFromManifest"] as? Bool, true)

        // 2) Custom manifest with strict dependency order + path-traversal rejection
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fsm_manifest_order_\(UUID().uuidString)", isDirectory: true)
        let fsmDir = tmpDir.appendingPathComponent("config/fsm", isDirectory: true)
        try FileManager.default.createDirectory(at: fsmDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let depFirst = """
        globalThis.__TEST_MANIFEST_ORDER__ = ["first"];
        """
        let consumerSecond = """
        if (!Array.isArray(globalThis.__TEST_MANIFEST_ORDER__) || globalThis.__TEST_MANIFEST_ORDER__[0] !== "first") {
          throw new Error("manifest_order_violation");
        }
        globalThis.__TEST_MANIFEST_ORDER__.push("second");
        registerSkill("manifest_ordered_entry", function*(ctx, cfg) {
          yield { tag: "order:" + globalThis.__TEST_MANIFEST_ORDER__.join(",") };
          return { ok: true };
        });
        """
        try depFirst.write(to: fsmDir.appendingPathComponent("dep_first.js"), atomically: true, encoding: .utf8)
        try consumerSecond.write(to: fsmDir.appendingPathComponent("consumer_second.js"), atomically: true, encoding: .utf8)

        let manifestJSON = """
        {
          "schemaVersion": 1,
          "scripts": ["../forbidden.js", "/etc/passwd", "dep_first.js", "missing_optional.js", "consumer_second.js", "dep_first.js"]
        }
        """
        try manifestJSON.write(to: fsmDir.appendingPathComponent("fsm_bundle_manifest.json"), atomically: true, encoding: .utf8)

        let resolvedCustom = V3MinimalFSMController.resolveBundleScriptFiles(projectDir: tmpDir)
        XCTAssertTrue(resolvedCustom.loadedFromManifest)
        XCTAssertEqual(resolvedCustom.files, ["dep_first.js", "missing_optional.js", "consumer_second.js"])

        let orderedController = V3MinimalFSMController()
        let ordRes = orderedController.loadDefaultBundle(projectDir: tmpDir, entrySkill: "manifest_ordered_entry", dryRun: false)
        XCTAssertTrue(ordRes.ok, "Manifest-ordered load failed: \(ordRes.error ?? "")")
        XCTAssertTrue(orderedController.isLoadedFromManifest)
        XCTAssertEqual(orderedController.loadedBundleFiles, ["dep_first.js", "consumer_second.js"])
        let tick = try XCTUnwrap(orderedController.step(obs: makeObs()))
        XCTAssertEqual(tick.action.tag, "order:first,second")

        // 3) Malformed manifest falls back cleanly to Self.defaultBundleFiles
        try "{not_valid_json".write(to: fsmDir.appendingPathComponent("fsm_bundle_manifest.json"), atomically: true, encoding: .utf8)
        let resolvedFallback = V3MinimalFSMController.resolveBundleScriptFiles(projectDir: tmpDir)
        XCTAssertFalse(resolvedFallback.loadedFromManifest)
        XCTAssertEqual(resolvedFallback.files, V3MinimalFSMController.defaultBundleFiles)

        // 4) FlashOccM4Sidecar default cadence is 8 Hz (0.125s)
        let defaultSidecar = FlashOccM4Sidecar()
        XCTAssertEqual(defaultSidecar.minIntervalSec, 0.125, accuracy: 1e-6)
    }
}

#if !canImport(XCTest)
@Suite("MinimalFSMAutoStartTests")
struct MinimalFSMAutoStartSwiftTestingBridge {
    @Test func loadDefaultBundleLoadsAllRealSkillsAndActivates() {
        MinimalFSMAutoStartTests().testLoadDefaultBundleLoadsAllRealSkillsAndActivates()
    }

    @Test func loadDefaultBundleSkipsMissingOptionalFilesAndFailsOnUnregisteredEntry() throws {
        try MinimalFSMAutoStartTests().testLoadDefaultBundleSkipsMissingOptionalFilesAndFailsOnUnregisteredEntry()
    }

    @Test func activeCallStackTracksNestedCallsThrowAndClearsOnCompletionAndStop() throws {
        try MinimalFSMAutoStartTests().testActiveCallStackTracksNestedCallsThrowAndClearsOnCompletionAndStop()
    }

    @Test func customScriptCanBeLoadedInactiveAndReactivated() throws {
        try MinimalFSMAutoStartTests().testCustomScriptCanBeLoadedInactiveAndReactivated()
    }

    @Test func fullSFTakeoverSuppressesLowConfCautionWhileKeepingShadowTelemetry() throws {
        try MinimalFSMAutoStartTests().testFullSFTakeoverSuppressesLowConfCautionWhileKeepingShadowTelemetry()
    }

    @Test func loadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly() throws {
        try MinimalFSMAutoStartTests().testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly()
    }
}

@_cdecl("ps5_run_minimal_fsm_autostart_tests")
public func ps5_run_minimal_fsm_autostart_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("MinimalFSMAutoStartTests.testLoadDefaultBundleLoadsAllRealSkillsAndActivates", {
            MinimalFSMAutoStartTests().testLoadDefaultBundleLoadsAllRealSkillsAndActivates()
        }),
        ("MinimalFSMAutoStartTests.testLoadDefaultBundleSkipsMissingOptionalFilesAndFailsOnUnregisteredEntry", {
            try MinimalFSMAutoStartTests().testLoadDefaultBundleSkipsMissingOptionalFilesAndFailsOnUnregisteredEntry()
        }),
        ("MinimalFSMAutoStartTests.testActiveCallStackTracksNestedCallsThrowAndClearsOnCompletionAndStop", {
            try MinimalFSMAutoStartTests().testActiveCallStackTracksNestedCallsThrowAndClearsOnCompletionAndStop()
        }),
        ("MinimalFSMAutoStartTests.testCustomScriptCanBeLoadedInactiveAndReactivated", {
            try MinimalFSMAutoStartTests().testCustomScriptCanBeLoadedInactiveAndReactivated()
        }),
        ("MinimalFSMAutoStartTests.testFullSFTakeoverSuppressesLowConfCautionWhileKeepingShadowTelemetry", {
            try MinimalFSMAutoStartTests().testFullSFTakeoverSuppressesLowConfCautionWhileKeepingShadowTelemetry()
        }),
        ("MinimalFSMAutoStartTests.testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly", {
            try MinimalFSMAutoStartTests().testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly()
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
