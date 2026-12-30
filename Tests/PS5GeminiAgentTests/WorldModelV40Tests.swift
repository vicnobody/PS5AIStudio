import Accelerate
import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

final class WorldModelV40Tests: XCTestCase {
    private final class DummyMatcher: MinimalCVMatcher {
        func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
    }

    private func makeArray1D(_ values: [Double], dataType: MLMultiArrayDataType = .float16) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, NSNumber(value: values.count)], dataType: dataType)
        switch dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: values.count)
            for (i, v) in values.enumerated() { ptr[i] = Float16(v) }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: values.count)
            for (i, v) in values.enumerated() { ptr[i] = Float(v) }
        default:
            for (i, v) in values.enumerated() { arr[i] = NSNumber(value: v) }
        }
        return arr
    }

    private func makeArray2D(_ rows: [[Double]], dataType: MLMultiArrayDataType = .float16) throws -> MLMultiArray {
        let r = rows.count
        let c = rows.first?.count ?? 0
        let arr = try MLMultiArray(shape: [1, NSNumber(value: r), NSNumber(value: c)], dataType: dataType)
        let sR = arr.strides[1].intValue
        let sC = arr.strides[2].intValue
        switch dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for i in 0..<r {
                for j in 0..<c {
                    ptr[i * sR + j * sC] = Float16(rows[i][j])
                }
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for i in 0..<r {
                for j in 0..<c {
                    ptr[i * sR + j * sC] = Float(rows[i][j])
                }
            }
        default:
            for i in 0..<r {
                for j in 0..<c {
                    arr[i * sR + j * sC] = NSNumber(value: rows[i][j])
                }
            }
        }
        return arr
    }

    // MARK: - 1. Multi-Generation Engine Resolution & Safe Auto-Fallback (V3 / V4 / V5)

    func testEngineResolutionAndSafeAutoFallbackMatrix() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("ps5_v40_resolve_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        func touchDir(_ rel: String) throws {
            try fm.createDirectory(at: tmpRoot.appendingPathComponent(rel, isDirectory: true), withIntermediateDirectories: true)
        }
        func writeJSON(_ rel: String, _ obj: [String: Any]) throws {
            let url = tmpRoot.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let data = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])
            try data.write(to: url)
        }

        // Stage A: Only V3.3 installed
        try touchDir("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc")
        try touchDir("world_model/v33_trained/coreml_v33/WorldModelV33_FlowWarp_PhysRisk.mlmodelc")
        try writeJSON("world_model/v33_trained/coreml_v33/intent_bank_clip512.json", [:])

        let autoOnlyV3 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .auto)
        XCTAssertEqual(autoOnlyV3.activeEngine, "v3")
        XCTAssertEqual(autoOnlyV3.tier, "v3.3")
        XCTAssertFalse(autoOnlyV3.v4Available)
        XCTAssertFalse(autoOnlyV3.v5Available)
        XCTAssertNil(autoOnlyV3.fallbackReason)

        let reqV4Missing = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v4)
        XCTAssertEqual(reqV4Missing.requestedEngine, .v4)
        XCTAssertEqual(reqV4Missing.activeEngine, "v3")
        XCTAssertEqual(reqV4Missing.tier, "v3.3")
        XCTAssertEqual(reqV4Missing.fallbackReason, "v4_model_not_found")

        let reqV5Missing = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v5)
        XCTAssertEqual(reqV5Missing.requestedEngine, .v5)
        XCTAssertEqual(reqV5Missing.activeEngine, "v3")
        XCTAssertEqual(reqV5Missing.fallbackReason, "v5_model_not_found")

        // Stage B: Install V4.0 (reusing frozen VisionV31 from v33_trained, plus B3 MPC + engine_manifest.json!)
        try touchDir("world_model/v40_trained/coreml_v40/WorldModelV40_CausalFlow_ActionChunk.mlmodelc")
        try touchDir("world_model/v40_trained/coreml_v40/WorldModelV40_CausalFlow_ActionChunk_B3.mlmodelc")
        try writeJSON("world_model/v40_trained/coreml_v40/engine_manifest.json", [
            "schemaVersion": 1,
            "engineId": "v4",
            "modelVersion": "V4.0-CausalFlow-ActionChunk",
            "latentSpaceId": "vis_v31_64x18x32",
            "visionModel": "VisionV31_ConvNeXtFemto.mlmodelc",
            "worldModel": "WorldModelV40_CausalFlow_ActionChunk.mlmodelc",
            "worldModelB3": "WorldModelV40_CausalFlow_ActionChunk_B3.mlmodelc",
            "temperatures": ["temp_skill": 1.35]
        ])

        let autoWithV4 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .auto)
        XCTAssertEqual(autoWithV4.activeEngine, "v4")
        XCTAssertEqual(autoWithV4.tier, "v4.0")
        XCTAssertTrue(autoWithV4.v4Available)
        XCTAssertTrue(autoWithV4.v4B3Available)
        XCTAssertEqual(autoWithV4.latentSpaceId, "vis_v31_64x18x32")
        XCTAssertNil(autoWithV4.fallbackReason)
        XCTAssertTrue(autoWithV4.visionURL.path.contains("v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc"))

        let pinnedV3WithV4 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v3)
        XCTAssertEqual(pinnedV3WithV4.activeEngine, "v3")
        XCTAssertEqual(pinnedV3WithV4.tier, "v3.3")
        XCTAssertTrue(pinnedV3WithV4.v4Available)
        XCTAssertNil(pinnedV3WithV4.fallbackReason)

        let reqV5FallsBackToV4 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v5)
        XCTAssertEqual(reqV5FallsBackToV4.activeEngine, "v4")
        XCTAssertEqual(reqV5FallsBackToV4.fallbackReason, "v5_model_not_found")

        // Stage C: Install V5.0 JEPA with matching `jepa_v50_64x18x32` latentSpaceId
        try touchDir("world_model/v50_trained/coreml_v50_jepa/VisionV50_JEPADistilled.mlmodelc")
        try touchDir("world_model/v50_trained/coreml_v50_jepa/WorldModelV50_JEPA.mlmodelc")
        try writeJSON("world_model/v50_trained/coreml_v50_jepa/engine_manifest.json", [
            "schemaVersion": 1,
            "engineId": "v5",
            "modelVersion": "V5.0-JEPA-CausalFlow",
            "latentSpaceId": "jepa_v50_64x18x32",
            "visionModel": "VisionV50_JEPADistilled.mlmodelc",
            "visionStateful": true,
            "visionDropResetDtSec": 0.25,
            "worldModel": "WorldModelV50_JEPA.mlmodelc"
        ])

        let autoWithV5 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .auto)
        XCTAssertEqual(autoWithV5.activeEngine, "v5")
        XCTAssertEqual(autoWithV5.tier, "v5.0")
        XCTAssertEqual(autoWithV5.latentSpaceId, "jepa_v50_64x18x32")
        XCTAssertTrue(autoWithV5.v5Available)
        XCTAssertNil(autoWithV5.fallbackReason)

        let pinnedV4WithV5 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v4)
        XCTAssertEqual(pinnedV4WithV5.activeEngine, "v4")
        XCTAssertTrue(pinnedV4WithV5.v5Available)
        XCTAssertNil(pinnedV4WithV5.fallbackReason)
    }

    // MARK: - 2. latentSpaceId Safety Fuse Rejects Cross-Space Latent Corruption

    func testLatentSpaceIdSafetyFuseRejectsMismatch() throws {
        XCTAssertTrue(WorldModelV3Pipeline.validateLatentSpaceCompatibility(
            visionLatentSpaceId: "vis_v31_64x18x32",
            worldModelLatentSpaceId: "vis_v31_64x18x32"
        ))
        XCTAssertFalse(WorldModelV3Pipeline.validateLatentSpaceCompatibility(
            visionLatentSpaceId: "jepa_v50_64x18x32",
            worldModelLatentSpaceId: "vis_v31_64x18x32"
        ))
        XCTAssertFalse(WorldModelV3Pipeline.validateLatentSpaceCompatibility(
            visionLatentSpaceId: "",
            worldModelLatentSpaceId: "vis_v31_64x18x32"
        ))

        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("ps5_v50_fuse_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        try fm.createDirectory(at: tmpRoot.appendingPathComponent("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: tmpRoot.appendingPathComponent("world_model/v33_trained/coreml_v33/WorldModelV33_FlowWarp_PhysRisk.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: tmpRoot.appendingPathComponent("world_model/v50_trained/coreml_v50_jepa/VisionV50_JEPADistilled.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: tmpRoot.appendingPathComponent("world_model/v50_trained/coreml_v50_jepa/WorldModelV50_JEPA.mlmodelc"), withIntermediateDirectories: true)

        let badManifest: [String: Any] = [
            "schemaVersion": 1,
            "engineId": "v5",
            "latentSpaceId": "jepa_v50_64x18x32",
            "visionLatentSpaceId": "jepa_v50_64x18x32",
            "worldModelLatentSpaceId": "vis_v31_64x18x32",
            "visionModel": "VisionV50_JEPADistilled.mlmodelc",
            "worldModel": "WorldModelV50_JEPA.mlmodelc"
        ]
        let mURL = tmpRoot.appendingPathComponent("world_model/v50_trained/coreml_v50_jepa/engine_manifest.json")
        try JSONSerialization.data(withJSONObject: badManifest).write(to: mURL)

        let v5Avail = WorldModelV3Pipeline.probeV5Availability(projectDir: tmpRoot.path)
        XCTAssertFalse(v5Avail.v5Available)
        XCTAssertTrue((v5Avail.latentSpaceError ?? "").contains("latent_space_mismatch"))

        let resolved = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v5)
        XCTAssertEqual(resolved.activeEngine, "v3")
        XCTAssertTrue((resolved.fallbackReason ?? "").contains("latent_space_mismatch"))
    }

    // MARK: - 3. audio_feat8 Exact Python Training Order & Zero-at-Zero Invariant

    func testPackAudioFeat8MatchesPythonShardOrderAndZeroAtZero() {
        // Exact order in pack_v40_memmap_shard.py:642-657:
        // [rmsDbNorm, engineRpm, crashImpact, scrape, tireScreech, siren, horn, npcYell]
        let activeSnap = V3AudioSnapshot(
            active: true,
            rmsDb: -22.0,
            engineRpm: 0.65,
            tireScreech: 0.33,
            siren: 0.22,
            crashImpact: 0.88,
            scrape: 0.44,
            horn: 0.11,
            npcYell: 0.05,
            topEvent: "crash_impact"
        )
        let f8 = WorldModelV3Pipeline.packAudioFeat8(activeSnap)
        XCTAssertEqual(f8.count, 8)
        XCTAssertEqual(Double(f8[0]), (-22.0 + 60.0) / 60.0, accuracy: 1e-4)
        XCTAssertEqual(Double(f8[1]), 0.65, accuracy: 1e-5)
        XCTAssertEqual(Double(f8[2]), 0.88, accuracy: 1e-5) // crashImpact MUST be idx 2!
        XCTAssertEqual(Double(f8[3]), 0.44, accuracy: 1e-5) // scrape MUST be idx 3!
        XCTAssertEqual(Double(f8[4]), 0.33, accuracy: 1e-5) // tireScreech MUST be idx 4!
        XCTAssertEqual(Double(f8[5]), 0.22, accuracy: 1e-5) // siren MUST be idx 5!
        XCTAssertEqual(Double(f8[6]), 0.11, accuracy: 1e-5)
        XCTAssertEqual(Double(f8[7]), 0.05, accuracy: 1e-5)

        // Zero-at-Zero invariant when inactive (even if raw fields are non-zero)
        let inactiveSnap = V3AudioSnapshot(
            active: false,
            rmsDb: -10.0,
            engineRpm: 0.9,
            tireScreech: 0.8,
            siren: 0.7,
            crashImpact: 0.95,
            scrape: 0.6,
            horn: 0.5,
            npcYell: 0.4,
            topEvent: "silent"
        )
        let z8 = WorldModelV3Pipeline.packAudioFeat8(inactiveSnap)
        XCTAssertEqual(z8, [0, 0, 0, 0, 0, 0, 0, 0])

        // Extreme clamping & NaN safety
        let clampedSnap = V3AudioSnapshot(
            active: true,
            rmsDb: -95.0,
            engineRpm: 1.5,
            tireScreech: -0.3,
            siren: .nan,
            crashImpact: .infinity,
            scrape: 0.5,
            horn: 0.0,
            npcYell: 2.0,
            topEvent: "none"
        )
        let c8 = WorldModelV3Pipeline.packAudioFeat8(clampedSnap)
        XCTAssertEqual(c8[0], 0.0)
        XCTAssertEqual(c8[1], 1.0)
        XCTAssertEqual(c8[2], 0.0) // non-finite clamped safely to 0.0
        XCTAssertEqual(c8[3], 0.5)
        XCTAssertEqual(c8[4], 0.0)
        XCTAssertEqual(c8[5], 0.0)
        XCTAssertEqual(c8[7], 1.0)
    }

    // MARK: - 4. Skill Logits Softmax & Manifest Temperature Calibration

    func testSoftmaxSkillLogitsAndManifestTemperatureLoading() throws {
        // Large offset tests numerical stability (no exp overflow!)
        var logits = [Double](repeating: 1000.0, count: 12)
        logits[1] = 1003.0 // lock_and_approach_target
        logits[5] = 1001.5 // switch_seat

        let res1 = WorldModelV3Pipeline.softmaxSkillLogits(logits, temperature: 1.0)
        XCTAssertEqual(res1.probs.count, 12)
        XCTAssertEqual(res1.probs.reduce(0.0, +), 1.0, accuracy: 1e-9)
        XCTAssertEqual(res1.topIdx, 1)
        XCTAssertEqual(res1.topName, "lock_and_approach_target")
        XCTAssertGreaterThan(res1.topProb, 0.55)

        let resHot = WorldModelV3Pipeline.softmaxSkillLogits(logits, temperature: 2.0)
        XCTAssertEqual(resHot.probs.reduce(0.0, +), 1.0, accuracy: 1e-9)
        XCTAssertLessThan(resHot.topProb, res1.topProb)

        // Verify engine_manifest.json & v40_manifest.json temperature loading
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("ps5_v40_temp_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpDir) }
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let fakeWm = tmpDir.appendingPathComponent("WorldModelV40_CausalFlow_ActionChunk.mlmodelc", isDirectory: true)

        XCTAssertEqual(WorldModelV3Pipeline.loadSkillTemperature(near: fakeWm), 1.0, accuracy: 1e-9)

        let v40Man = tmpDir.appendingPathComponent("v40_manifest.json")
        try JSONSerialization.data(withJSONObject: ["temp_skill": 1.65]).write(to: v40Man)
        XCTAssertEqual(WorldModelV3Pipeline.loadSkillTemperature(near: fakeWm), 1.65, accuracy: 1e-6)

        let engMan = tmpDir.appendingPathComponent("engine_manifest.json")
        try JSONSerialization.data(withJSONObject: [
            "schemaVersion": 1,
            "engineId": "v4",
            "latentSpaceId": "vis_v31_64x18x32",
            "temperatures": ["temp_skill": 1.42]
        ]).write(to: engMan)
        XCTAssertEqual(WorldModelV3Pipeline.loadSkillTemperature(near: fakeWm), 1.42, accuracy: 1e-6)
    }

    // MARK: - 5. parseS0Output: V4.0 15-Output Parsing & 100% V3 12-Output Compatibility

    func testParseS0OutputV4HeadsAndV3BackwardCompatibility() throws {
        let pipe = WorldModelV3Pipeline()
        let actChunkRows: [[Double]] = [
            [0.25, -0.10, 0.05, 0.0, 0.80, 0.0],
            [0.30, -0.08, 0.02, 0.0, 0.82, 0.0],
            [0.15, -0.05, 0.00, 0.0, 0.75, 0.0],
            [-0.10, 0.00, 0.00, 0.0, 0.50, 0.20]
        ]
        var skillLogits = [Double](repeating: -1.0, count: 12)
        skillLogits[5] = 4.5 // switch_seat

        let v3BaseDict: [String: Any] = [
            "act_cont": try makeArray1D([0.25, -0.10, 0.05, 0.0, 0.80, 0.0]),
            "act_conf": try makeArray1D([0.92]),
            "btn_prob_cal": try makeArray1D([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "risk_prob_cal": try makeArray1D([0.18]),
            "stuck_logit": try makeArray1D([-3.0]),
            "traj5": try makeArray2D([[0.0, 0.2], [0.1, 0.4], [0.2, 0.6], [0.2, 0.8], [0.2, 1.0]]),
            "mem_target_bearing": try makeArray1D([0.0, 1.0]),
            "mem_hit_prob": try makeArray1D([0.75]),
            "stage_done_prob": try makeArray1D([0.62]),
            "ego_speed": try makeArray1D([0.55, 0.12])
        ]

        // (a) V3 12-output provider: V4 fields MUST default cleanly with zero regression!
        let v3Prov = try MLDictionaryFeatureProvider(dictionary: v3BaseDict)
        let s0V3 = pipe.parseS0Output(
            wmOut: v3Prov,
            oodConf: 0.88,
            latentRmse: 0.051,
            intentBankKey: "drive_straight",
            validFrames: 8,
            wmMs: 1.9,
            horizonYawRate: 0.28
        )
        XCTAssertFalse(s0V3.hasV4Heads)
        XCTAssertTrue(s0V3.actChunk.isEmpty)
        XCTAssertTrue(s0V3.skillProbs.isEmpty)
        XCTAssertEqual(s0V3.topSkillIdx, -1)
        XCTAssertEqual(s0V3.topSkillName, "")
        XCTAssertEqual(s0V3.neuralFlowYawRate, 0.0, accuracy: 1e-9)
        XCTAssertEqual(s0V3.flowYawRate, 0.28, accuracy: 1e-5)
        XCTAssertEqual(s0V3.stageDoneProb, 0.62, accuracy: 1e-2)
        XCTAssertEqual(s0V3.wmSurprise, 0.051, accuracy: 1e-6)

        // (b) V4 15-output provider: parses act_chunk, skill_logits softmax, & flow_yaw_rate separately from flowYawRate!
        var v4Dict = v3BaseDict
        v4Dict["act_chunk"] = try makeArray2D(actChunkRows)
        v4Dict["skill_logits"] = try makeArray1D(skillLogits)
        v4Dict["flow_yaw_rate"] = try makeArray1D([1.35])
        let v4Prov = try MLDictionaryFeatureProvider(dictionary: v4Dict)
        let s0V4 = pipe.parseS0Output(
            wmOut: v4Prov,
            oodConf: 0.91,
            latentRmse: 0.042,
            intentBankKey: "drive_straight",
            validFrames: 8,
            wmMs: 2.02,
            horizonYawRate: -0.42,
            skillTempOverride: 1.0
        )
        XCTAssertTrue(s0V4.hasV4Heads)
        XCTAssertEqual(s0V4.actChunk.count, 4)
        XCTAssertEqual(s0V4.actChunk[0].count, 6)
        XCTAssertEqual(s0V4.actChunk[0][0], 0.25, accuracy: 1e-2)
        XCTAssertEqual(s0V4.actChunk[3][5], 0.20, accuracy: 1e-2)
        XCTAssertEqual(s0V4.skillProbs.count, 12)
        XCTAssertEqual(s0V4.skillProbs.reduce(0.0, +), 1.0, accuracy: 1e-6)
        XCTAssertEqual(s0V4.topSkillIdx, 5)
        XCTAssertEqual(s0V4.topSkillName, "switch_seat")
        XCTAssertGreaterThan(s0V4.topSkillProb, 0.90)
        XCTAssertEqual(s0V4.neuralFlowYawRate, 1.35, accuracy: 1e-2)
        // Crucial ESC separation: 1D gyro flowYawRate stays untouched!
        XCTAssertEqual(s0V4.flowYawRate, -0.42, accuracy: 1e-5)
    }

    // MARK: - 6. Dynamic Stateful V5.0 JEPA Vision Input Reset Rules

    func testDynamicStatefulJEPAVisionInputResetRules() throws {
        XCTAssertFalse(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: false, dtPrevSec: 0.04, rawFrameDiff: 2.0, prevS1State: .inVehicle
        ))
        XCTAssertTrue(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: true, dtPrevSec: 0.04, rawFrameDiff: 5.0, prevS1State: .inVehicle
        ))
        // Drop frame dt > 0.25s -> MUST reset prev_valid = 0.0
        XCTAssertFalse(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: true, dtPrevSec: 0.30, rawFrameDiff: 2.0, prevS1State: .inVehicle
        ))
        // Scene cut rawFrameDiff > 35 -> MUST reset prev_valid = 0.0
        XCTAssertFalse(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: true, dtPrevSec: 0.04, rawFrameDiff: 42.0, prevS1State: .inVehicle
        ))
        // Menu / Map / Loading -> MUST reset prev_valid = 0.0
        XCTAssertFalse(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: true, dtPrevSec: 0.04, rawFrameDiff: 2.0, prevS1State: .menu
        ))
        XCTAssertFalse(WorldModelV3Pipeline.shouldPreserveJEPAPrevState(
            hasPrevLatent: true, dtPrevSec: 0.04, rawFrameDiff: 2.0, prevS1State: .map
        ))

        let pipe = WorldModelV3Pipeline()
        let img = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)

        // Stateless V3/V4 vision feed contains ONLY "image"
        let v3Feed = pipe.buildVisionFeatureDictionary(imgArray: img, nowTs: 100.0, rawFrameDiff: 1.0, forceStatefulForTest: false)
        XCTAssertEqual(Set(v3Feed.keys), Set(["image"]))

        // Stateful V5 JEPA vision feed contains image + prev_z_jepa + dt_prev + prev_valid (initially 0.0!)
        let v5Feed = pipe.buildVisionFeatureDictionary(imgArray: img, nowTs: 100.0, rawFrameDiff: 1.0, forceStatefulForTest: true)
        XCTAssertEqual(Set(v5Feed.keys), Set(["image", "prev_z_jepa", "dt_prev", "prev_valid"]))
        let pvArr = try XCTUnwrap(v5Feed["prev_valid"]?.multiArrayValue)
        let pvVal = Double(pvArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)[0])
        XCTAssertEqual(pvVal, 0.0, accuracy: 1e-6)
    }

    // MARK: - 7. MinimalFSMHost JS ctx.obs V4 + caps + waterFrac Serialization & Zero-NaN

    func testMinimalFSMHostSerializesV4AndCapsWithZeroNaN() throws {
        let host = V3MinimalFSMHost(staticGuardsSource: "", matcher: DummyMatcher())
        let probeJS = """
        registerSkill("v4_probe", function*(ctx) {
          while (true) {
            const o = ctx.obs;
            const okFinite =
              Number.isFinite(o.wmSurprise) &&
              Number.isFinite(o.zSurprise) &&
              Number.isFinite(o.stageDoneProb) &&
              Number.isFinite(o.neuralFlowYawRate) &&
              Number.isFinite(o.waterFrac) &&
              Number.isFinite(o.skillRouterTopProb) &&
              Array.isArray(o.actChunk) &&
              Array.isArray(o.skillProbs) &&
              typeof o.caps === "object";
            const tag = [
              o.modelVersion,
              okFinite ? "FINITE" : "NAN",
              o.actChunk.length,
              o.skillProbs.length,
              o.skillRouterTop,
              o.wmSurprise.toFixed(3),
              o.stageDoneProb.toFixed(2),
              o.waterFrac.toFixed(2),
              o.neuralFlowYawRate.toFixed(2),
              o.caps.egoSpeedV33 ? "E1" : "E0",
              o.caps.actChunk4 ? "C1" : "C0",
              o.caps.audio8 ? "A1" : "A0"
            ].join("|");
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: tag };
          }
        });
        """
        try host.hotReload(taskScripts: [probeJS], entrySkill: "v4_probe").get()

        let caps = V3EngineCapabilities(
            egoSpeedV33: true,
            actChunk4: true,
            skillRouter12: true,
            neuralFlowYaw: true,
            wmSurprise: true,
            jepaGlobal: false,
            audio8: true
        )
        let obsV4 = MinimalObs(
            s1: "in_vehicle",
            motion: 4.2,
            zDelta: 0.12,
            dt: 0.016,
            engineRunning: true,
            neuralFlowYawRate: 0.85,
            wmSurprise: 0.048,
            zSurprise: 0.092,
            highSurpriseOOD: false,
            stageDoneProb: 0.77,
            actChunk: [
                [0.1, 0, 0, 0, 0.7, 0],
                [0.2, 0, 0, 0, 0.7, 0],
                [0.1, 0, 0, 0, 0.6, 0],
                [0.0, 0, 0, 0, 0.5, 0]
            ],
            skillProbs: [0.85, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            skillRouterTop: "opt_a_driving_shield",
            skillRouterTopProb: 0.85,
            modelVersion: "V4.0-CausalFlow-ActionChunk",
            caps: caps,
            waterFrac: 0.24,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let r1 = host.step(obs: obsV4)
        XCTAssertEqual(
            r1.action.tag,
            "V4.0-CausalFlow-ActionChunk|FINITE|4|12|opt_a_driving_shield|0.048|0.77|0.24|0.85|E1|C1|A1"
        )

        // Poisoned NaN/Inf tick MUST sanitize cleanly without crashing JS
        let obsNaN = MinimalObs(
            s1: "in_vehicle",
            motion: .nan,
            zDelta: .infinity,
            dt: 0.016,
            engineRunning: false,
            neuralFlowYawRate: .nan,
            wmSurprise: .nan,
            zSurprise: .infinity,
            stageDoneProb: .nan,
            actChunk: [[.nan, .infinity, 0, 0, .nan, -1]],
            skillProbs: [.nan, .infinity],
            skillRouterTop: "",
            skillRouterTopProb: .nan,
            modelVersion: "V3.3-FlowWarp-PhysRisk",
            waterFrac: .nan,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let r2 = host.step(obs: obsNaN)
        XCTAssertTrue(r2.action.tag.contains("|FINITE|"))

        // Verify V3ClipFrameTelemetry JSON serialization with V4 fields
        let clipTelem = V3ClipFrameTelemetry(
            s1State: "in_vehicle",
            motionEma: 4.2,
            upperHoodLCR: [0.8, 0.85, 0.8],
            rawFrameDiff: 3.1,
            actConf: 0.91,
            rawActConf: 0.94,
            oodConf: 0.89,
            rawNeuralRiskProb: 0.12,
            fsmActive: true,
            fsmDryRun: false,
            fsmTag: "pos:corridor_sf_drive",
            fsmAction: nil,
            mlAct: V3ClipActionSnapshot(),
            appliedAction: V3ClipActionSnapshot(),
            divergenceDetected: false,
            modelVersion: "V4.0-CausalFlow-ActionChunk",
            wmSurprise: 0.048,
            zSurprise: 0.092,
            stageDoneProb: 0.77,
            neuralFlowYawRate: 0.85,
            topSkillName: "opt_a_driving_shield",
            topSkillProb: 0.85,
            actChunk: obsV4.actChunk,
            skillProbs: obsV4.skillProbs
        )
        let jsonDict = clipTelem.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(jsonDict))
        let encoded = try JSONSerialization.data(withJSONObject: jsonDict)
        XCTAssertGreaterThan(encoded.count, 100)
    }

    // MARK: - 8. AppConfig --engine CLI Parsing

    func testAppConfigEngineFlagParsing() throws {
        let cfg = try AppConfig.parse(arguments: ["PS5GeminiAgent", "--app", "--engine", "v4", "--goal", "test"])
        XCTAssertEqual(cfg.mode, .nativeApp)
        XCTAssertEqual(cfg.worldModelEngine, "v4")
        XCTAssertEqual(cfg.goal, "test")
        XCTAssertEqual(WorldModelEngineSelection.parse(cfg.worldModelEngine), .v4)
        XCTAssertEqual(WorldModelEngineSelection.parse("v3.3"), .v3)
        XCTAssertEqual(WorldModelEngineSelection.parse("jepa"), .v5)
        XCTAssertEqual(WorldModelEngineSelection.parse("auto"), .auto)
        XCTAssertNil(WorldModelEngineSelection.parse("invalid_xyz"))

        do {
            _ = try AppConfig.parse(arguments: ["PS5GeminiAgent", "--app", "--engine"])
            XCTAssertTrue(false, "Expected missingValue error for --engine")
        } catch let err as ConfigError {
            XCTAssertEqual(err, .missingValue(flag: "--engine"))
        }
    }

    // MARK: - 9. Real CoreML Live Hot-Swap (`switchEngineSync`) Fallback & Capability Inspection

    func testLiveCoreMLSwitchEngineSyncFallbackAndCapabilities() throws {
        let projectDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .path
        let v33Dir = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("world_model/v33_trained/coreml_v33/WorldModelV33_FlowWarp_PhysRisk.mlmodelc")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: v33Dir.path), "V3.3 CoreML bundle not present on disk")

        let pipe = WorldModelV3Pipeline()
        pipe.preferredComputeUnits = .cpuAndNeuralEngine

        // Request V4.0 when V4.0 is absent -> MUST safely fall back to real V3.3 CoreML with explicit fallbackReason!
        let v4Avail = WorldModelV3Pipeline.probeV4Availability(projectDir: projectDir).v4Available
        try pipe.switchEngineSync(preference: .v4, projectDir: projectDir)
        XCTAssertTrue(pipe.isLoaded)
        if !v4Avail {
            XCTAssertEqual(pipe.activeEngine, "v3")
            XCTAssertEqual(pipe.modelVersionTag, "V3.3-FlowWarp-PhysRisk")
            XCTAssertEqual(pipe.fallbackReason, "v4_model_not_found")
            XCTAssertTrue(pipe.capabilities.egoSpeedV33)
            XCTAssertTrue(pipe.capabilities.wmSurprise)
            XCTAssertFalse(pipe.capabilities.actChunk4)
            XCTAssertFalse(pipe.capabilities.skillRouter12)
            XCTAssertFalse(pipe.capabilities.audio8)
            XCTAssertFalse(pipe.capabilities.jepaGlobal)
        }

        // Switch explicitly back to V3.3 -> reuses frozen VisionV31 and clears fallbackReason!
        try pipe.switchEngineSync(preference: .v3, projectDir: projectDir)
        XCTAssertTrue(pipe.isLoaded)
        XCTAssertEqual(pipe.activeEngine, "v3")
        XCTAssertEqual(pipe.latentSpaceId, "vis_v31_64x18x32")
        XCTAssertNil(pipe.fallbackReason)

        // Verify configDictionary & statusDictionary expose all multi-gen engine + caps keys cleanly
        let cfg = pipe.configDictionary()
        XCTAssertEqual(cfg["worldModelEngine"] as? String, "v3")
        XCTAssertEqual(cfg["activeEngine"] as? String, "v3")
        XCTAssertEqual(cfg["latentSpaceId"] as? String, "vis_v31_64x18x32")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(cfg))

        let st = pipe.statusDictionary()
        XCTAssertEqual(st["activeEngine"] as? String, "v3")
        let stCaps = st["caps"] as? [String: Any]
        XCTAssertEqual(stCaps?["egoSpeedV33"] as? Bool, true)
        XCTAssertEqual(stCaps?["wmSurprise"] as? Bool, true)
        XCTAssertTrue(JSONSerialization.isValidJSONObject(st))
    }

    // MARK: - 10. Metal GPU Offload Parity & CPU-vs-Metal Microbenchmarks

    private func makeSynthetic1280x720IOSurfaceBGRA() throws -> CVPixelBuffer {
        let w = 1280
        let h = 720
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]
        ]
        var pbOpt: CVPixelBuffer?
        let rc = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
        XCTAssertEqual(rc, kCVReturnSuccess)
        let pb = try XCTUnwrap(pbOpt)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let cx = Double(w) * 0.52
        let cy = Double(h) * 0.48
        for y in 0..<h {
            let row = base + y * bpr
            let ny = Double(y) / Double(h)
            for x in 0..<w {
                let nx = Double(x) / Double(w)
                var r: UInt8 = UInt8(min(255, max(0, Int((nx * 110.0) + 25.0))))
                var g: UInt8 = UInt8(min(255, max(0, Int((ny * 90.0) + 30.0))))
                var b: UInt8 = 48
                // Distant skyline stripes (`y in 12%..36%`) for horizon visual gyro
                if ny >= 0.12 && ny <= 0.36 {
                    let wave = sin(nx * 26.0 * Double.pi)
                    let lum: UInt8 = wave > 0 ? 185 : 55
                    r = lum; g = lum; b = lum
                }
                // Bottom-left minimap police red tint (`x in 4%..14%, y in 79%..91%`)
                if nx >= 0.04 && nx <= 0.14 && ny >= 0.79 && ny <= 0.91 {
                    r = 228; g = 36; b = 42
                }
                // Bottom-right bright white HUD prompt (`x in 86%..97%, y in 91%..97%`)
                if nx >= 0.86 && nx <= 0.97 && ny >= 0.91 && ny <= 0.97 {
                    r = 248; g = 248; b = 248
                }
                // Bright white core + vivid rose/pink ring target around (0.52, 0.48) matching extractSignature radial geometry
                let dx = Double(x) - cx
                let dy = Double(y) - cy
                let dist = sqrt(dx * dx + dy * dy)
                if dist <= 16.0 {
                    r = 250; g = 242; b = 246
                } else if dist > 16.0 && dist <= 38.0 {
                    r = 245; g = 68; b = 152
                } else if dist > 38.0 && dist <= 64.0 {
                    r = 16; g = 18; b = 22
                }
                let off = x * 4
                row[off] = b
                row[off + 1] = g
                row[off + 2] = r
                row[off + 3] = 255
            }
        }
        return pb
    }

    func testMetalVisionPreprocessorParityAndSpeedBenchmark() throws {
        let pb = try makeSynthetic1280x720IOSurfaceBGRA()
        let pre = V3MetalVisionPreprocessor(preferMetal: true)
        XCTAssertTrue(pre.isMetalActive, "Apple Silicon Metal GPU must be active: \(pre.metalInitError ?? "ok")")

        // Warm up GPU pipeline
        for _ in 0..<3 { _ = pre.preprocess(pixelBuffer: pb) }

        let iters = 20
        let tGpu0 = CFAbsoluteTimeGetCurrent()
        var lastGpu: V3MetalVisionPreprocessResult? = nil
        for _ in 0..<iters {
            lastGpu = pre.preprocess(pixelBuffer: pb)
        }
        let gpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tGpu0) * 1000.0) / Double(iters)
        let gpuRes = try XCTUnwrap(lastGpu)

        // Verify output shapes, finiteness, and semantic accuracy
        XCTAssertEqual(gpuRes.imgArray.shape.map(\.intValue), [1, 3, 288, 512])
        XCTAssertEqual(gpuRes.imgArray.dataType, .float16)
        XCTAssertEqual(gpuRes.centerGray64x36.count, 2304)
        XCTAssertEqual(gpuRes.horizonRawBand256.count, 256)
        XCTAssertEqual(gpuRes.minimapGrid576.count, 576)
        XCTAssertGreaterThan(gpuRes.brPromptFrac, 0.25)
        XCTAssertGreaterThan(gpuRes.minimapFlashFrac, 0.05)

        // Verify RGB channel packing at bright white bottom-right prompt (x=470, y=270 -> ~0.92, 0.94)
        let plane = 288 * 512
        let f16Ptr = gpuRes.imgArray.dataPointer.bindMemory(to: Float16.self, capacity: 3 * plane)
        let pIdx = 270 * 512 + 470
        XCTAssertGreaterThan(Float(f16Ptr[pIdx]), 0.90)
        XCTAssertGreaterThan(Float(f16Ptr[plane + pIdx]), 0.90)
        XCTAssertGreaterThan(Float(f16Ptr[2 * plane + pIdx]), 0.90)

        // Verify CPU baseline (vImageScale_ARGB8888 + FP16 NCHW + 64x36 gray + BR bright + Horizon + Minimap)
        var bgraScratch = [UInt8](repeating: 0, count: 512 * 288 * 4)
        let lut: [Float16] = (0..<256).map { Float16(Float($0) / 255.0) }
        let cpuArr = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)
        var odom = V3MinimapOdometer()
        var gyro = V3HorizonVisualGyro()
        var grayScratch = [Float](repeating: 0, count: 64 * 36)
        let tCpu0 = CFAbsoluteTimeGetCurrent()
        for k in 0..<iters {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let srcBase = CVPixelBufferGetBaseAddress(pb) {
                var srcBuf = vImage_Buffer(
                    data: srcBase,
                    height: vImagePixelCount(720),
                    width: vImagePixelCount(1280),
                    rowBytes: CVPixelBufferGetBytesPerRow(pb)
                )
                bgraScratch.withUnsafeMutableBytes { rawBuf in
                    var dstBuf = vImage_Buffer(
                        data: rawBuf.baseAddress!,
                        height: vImagePixelCount(288),
                        width: vImagePixelCount(512),
                        rowBytes: 512 * 4
                    )
                    vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            var idx = 0
            for gy in 0..<36 {
                let rowOff = (48 + gy * 4) * 512 * 4
                for gx in 0..<64 {
                    let off = rowOff + (56 + gx * 6) * 4
                    grayScratch[idx] = 0.299 * Float(bgraScratch[off + 2]) + 0.587 * Float(bgraScratch[off + 1]) + 0.114 * Float(bgraScratch[off])
                    idx &+= 1
                }
            }
            _ = odom.updateFromBGRA(bgraScratch, width: 512, height: 288, bytesPerRow: 512 * 4, nowTs: Double(k) * 0.033)
            _ = gyro.updateFromBGRA(bgraScratch, width: 512, height: 288, bytesPerRow: 512 * 4, isDup: false, nowTs: Double(k) * 0.033)
            let dstR = cpuArr.dataPointer.bindMemory(to: Float16.self, capacity: 3 * plane)
            let dstG = dstR + plane
            let dstB = dstR + 2 * plane
            lut.withUnsafeBufferPointer { lBuf in
                bgraScratch.withUnsafeBufferPointer { sBuf in
                    let lp = lBuf.baseAddress!; let sp = sBuf.baseAddress!
                    var off = 0
                    for p in 0..<plane {
                        dstB[p] = lp[Int(sp[off])]
                        dstG[p] = lp[Int(sp[off + 1])]
                        dstR[p] = lp[Int(sp[off + 2])]
                        off &+= 4
                    }
                }
            }
        }
        let cpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tCpu0) * 1000.0) / Double(iters)

        // Verify parity on centerGray64x36 mean
        let gpuGrayMean = Double(gpuRes.centerGray64x36.reduce(0, +)) / 2304.0
        let cpuGrayMean = Double(grayScratch.reduce(0, +)) / 2304.0
        XCTAssertEqual(gpuGrayMean, cpuGrayMean, accuracy: 6.0)

        // Verify Metal GPU on-demand full native 256x144 Depth/SemSeg preview renderer (#2544: 4x sharper!)
        let depArr = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let semArr = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        let prevRes = pre.renderDepthAndSemSegPreviews(depthArr: depArr, semArr: semArr, colorSpace: CGColorSpaceCreateDeviceRGB())
        XCTAssertNotNil(prevRes?.depth)
        XCTAssertNotNil(prevRes?.semSeg)
        XCTAssertEqual(prevRes?.depth?.width, 256)
        XCTAssertEqual(prevRes?.depth?.height, 144)
        XCTAssertEqual(prevRes?.semSeg?.width, 256)
        XCTAssertEqual(prevRes?.semSeg?.height, 144)

        let speedup = cpuAvgMs / max(0.01, gpuAvgMs)
        print(String(format: "  [BENCH] VisionPreprocess 1280x720 -> 512x288 FP16+Gray+BR+Horizon+Minimap: CPU=%.3fms vs MetalGPU=%.3fms (%.2fx)", cpuAvgMs, gpuAvgMs, speedup))
    }

    func testMetalFeatureMatcherParityAndSpeedBenchmark() throws {
        let pb = try makeSynthetic1280x720IOSurfaceBGRA()
        let matcher = V3MinimalCPUFeatureMatcher()
        XCTAssertTrue(matcher.isMetalGPUActive, "V3MinimalCPUFeatureMatcher must activate Metal GPU")

        let sig = try XCTUnwrap(matcher.extractSignature(frame: pb, roi: [0.46, 0.40, 0.58, 0.56], sigId: "bench_ring"))
        let searchRoi = [0.28, 0.22, 0.78, 0.78]

        // Warm up
        for _ in 0..<2 { _ = matcher.matchDetailed(frame: pb, roi: searchRoi, sig: sig) }

        let iters = 15
        let tGpu0 = CFAbsoluteTimeGetCurrent()
        var gpuDet = V3MinimalMatchDetail.zero
        for _ in 0..<iters {
            gpuDet = matcher.matchDetailed(frame: pb, roi: searchRoi, sig: sig)
        }
        let gpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tGpu0) * 1000.0) / Double(iters)

        let tCpu0 = CFAbsoluteTimeGetCurrent()
        var cpuDet = V3MinimalMatchDetail.zero
        for _ in 0..<iters {
            cpuDet = matcher.matchDetailedCPUOnly(frame: pb, roi: searchRoi, sig: sig)
        }
        let cpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tCpu0) * 1000.0) / Double(iters)

        XCTAssertGreaterThan(gpuDet.score, 0.70)
        XCTAssertEqual(gpuDet.score, cpuDet.score, accuracy: 0.08)
        XCTAssertEqual(gpuDet.peakX, cpuDet.peakX, accuracy: 0.04)
        XCTAssertEqual(gpuDet.peakY, cpuDet.peakY, accuracy: 0.04)

        let speedup = cpuAvgMs / max(0.01, gpuAvgMs)
        print(String(format: "  [BENCH] EventROIMatch 1280x720: CPU=%.3fms vs MetalGPU=%.3fms (%.2fx) | score GPU=%.3f CPU=%.3f peak=(%.3f,%.3f)", cpuAvgMs, gpuAvgMs, speedup, gpuDet.score, cpuDet.score, gpuDet.peakX, gpuDet.peakY))
    }

    func testMetalEventROISmallIconBoxFilterAndStride1Parity() throws {
        // #1466/#1468 Regression Guard: 14x14 (240p) Map rail icon downsampled from 1280x720 (42x42 crop).
        // Old stride=2 + single-tap bilinear missed even-pixel icon centers and aliased thin strokes, cratering 0.903 -> 0.55..0.65.
        let w = 1280, h = 720
        let slotRoi: [Double] = [0.0094, 0.3083, 0.0422, 0.3667] // exact MENU_VISUAL_ATLAS railSlots[4] (42x42 -> 14x14)
        let rx0 = Int((slotRoi[0] * Double(w)).rounded()) // 12
        let ry0 = Int((slotRoi[1] * Double(h)).rounded()) // 222

        // Build 1280x720 IOSurface BGRA frame with dark map rail + crisp 2px-stroke car icon centered at EVEN 240p pixel (6, 6) -> 720p (18..20, 18..20)
        let bgraAttrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        var bgraOpt: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, bgraAttrs as CFDictionary, &bgraOpt), kCVReturnSuccess)
        let bgraPB = try XCTUnwrap(bgraOpt)
        CVPixelBufferLockBaseAddress(bgraPB, [])
        let bgraBpr = CVPixelBufferGetBytesPerRow(bgraPB)
        let bgraBase = try XCTUnwrap(CVPixelBufferGetBaseAddress(bgraPB)).assumingMemoryBound(to: UInt8.self)
        for y in 0..<h {
            let row = bgraBase.advanced(by: y * bgraBpr)
            for x in 0..<w {
                let lx = x - rx0
                let ly = y - ry0
                var r: UInt8 = 24, g: UInt8 = 26, b: UInt8 = 32
                if lx >= 0 && lx < 42 && ly >= 0 && ly < 42 {
                    // Thin crisp car icon centered at (19, 19) -> virtual (6.33, 6.33) (EVEN 240p center missed by old stride=2!)
                    let inRoof = (lx >= 13 && lx <= 25 && ly >= 11 && ly <= 16) && (ly <= 13 || lx <= 15 || lx >= 23)
                    let inBody = (lx >= 9 && lx <= 29 && ly >= 16 && ly <= 24)
                    let inWindowCut = (lx >= 15 && lx <= 23 && ly >= 13 && ly <= 16)
                    let inWheelL = (lx - 13) * (lx - 13) + (ly - 25) * (ly - 25) <= 9
                    let inWheelR = (lx - 25) * (lx - 25) + (ly - 25) * (ly - 25) <= 9
                    if (inRoof || inBody || inWheelL || inWheelR) && !inWindowCut {
                        r = 228; g = 232; b = 240
                    }
                }
                row[x * 4 + 0] = b
                row[x * 4 + 1] = g
                row[x * 4 + 2] = r
                row[x * 4 + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(bgraPB, [])

        // Also mirror exact same 720p pixels into an IOSurface NV12 (full-range) CVPixelBuffer to verify sampleROI_NV12 parity!
        var nv12Opt: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, bgraAttrs as CFDictionary, &nv12Opt), kCVReturnSuccess)
        let nv12PB = try XCTUnwrap(nv12Opt)
        CVPixelBufferLockBaseAddress(bgraPB, .readOnly)
        CVPixelBufferLockBaseAddress(nv12PB, [])
        let yPtr = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(nv12PB, 0)).assumingMemoryBound(to: UInt8.self)
        let yBpr = CVPixelBufferGetBytesPerRowOfPlane(nv12PB, 0)
        let uvPtr = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(nv12PB, 1)).assumingMemoryBound(to: UInt8.self)
        let uvBpr = CVPixelBufferGetBytesPerRowOfPlane(nv12PB, 1)
        for y in 0..<h {
            let srcRow = bgraBase.advanced(by: y * bgraBpr)
            let yRow = yPtr.advanced(by: y * yBpr)
            for x in 0..<w {
                let b = Double(srcRow[x * 4 + 0]), g = Double(srcRow[x * 4 + 1]), r = Double(srcRow[x * 4 + 2])
                let yVal = max(0.0, min(255.0, 0.2126 * r + 0.7152 * g + 0.0722 * b))
                yRow[x] = UInt8(yVal.rounded())
                if (x & 1) == 0 && (y & 1) == 0 {
                    let cb = max(0.0, min(255.0, 128.0 + (b - yVal) / 1.8556))
                    let cr = max(0.0, min(255.0, 128.0 + (r - yVal) / 1.5748))
                    let uvRow = uvPtr.advanced(by: (y / 2) * uvBpr)
                    uvRow[x] = UInt8(cb.rounded())
                    uvRow[x + 1] = UInt8(cr.rounded())
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(nv12PB, [])
        CVPixelBufferUnlockBaseAddress(bgraPB, .readOnly)

        // Build exact MENU_VISUAL_ATLAS icon signature (patchSize=12, rCore=0.01, rMid=0.012, rOuter=0.0207) centered at (6, 6) from CPU 240p downsample
        let matcher = V3MinimalCPUFeatureMatcher(targetVirtualHeight: 240.0, preferMetalGPU: true)
        XCTAssertTrue(matcher.isMetalGPUActive)
        // Extract CPU 240p normalized patch at center (6, 6) of the 14x14 slot crop
        var scaled14 = [Float](repeating: 0, count: 14 * 14)
        CVPixelBufferLockBaseAddress(bgraPB, .readOnly)
        for sy in 0..<14 {
            for sx in 0..<14 {
                var acc: Float = 0
                for dy in 0..<3 {
                    let row = bgraBase.advanced(by: (ry0 + sy * 3 + dy) * bgraBpr)
                    for dx in 0..<3 {
                        let px = rx0 + sx * 3 + dx
                        let b = Float(row[px * 4 + 0]), g = Float(row[px * 4 + 1]), r = Float(row[px * 4 + 2])
                        acc += (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                    }
                }
                scaled14[sy * 14 + sx] = acc / 9.0
            }
        }
        CVPixelBufferUnlockBaseAddress(bgraPB, .readOnly)

        let rOuterPx = 0.0207 * 240.0
        var rawPatch = [Double](repeating: 0, count: 144)
        for py in 0..<12 {
            let fy = (Double(py) + 0.5) / 12.0 * 2.0 - 1.0
            let sy = max(0, min(13, 6 + Int((fy * rOuterPx).rounded())))
            for px in 0..<12 {
                let fx = (Double(px) + 0.5) / 12.0 * 2.0 - 1.0
                let sx = max(0, min(13, 6 + Int((fx * rOuterPx).rounded())))
                rawPatch[py * 12 + px] = Double(scaled14[sy * 14 + sx])
            }
        }
        let meanP = rawPatch.reduce(0.0, +) / 144.0
        let stdP = sqrt(rawPatch.reduce(0.0) { $0 + ($1 - meanP) * ($1 - meanP) } / 144.0)
        let normPatch = rawPatch.map { ($0 - meanP) / max(1e-6, stdP) }

        let atlasStyleSig: [String: Any] = [
            "id": "test_rail_slot5_14x14",
            "defaultRoi": slotRoi,
            "brightCoreThreshold": 0.70,
            "brightCoreTarget": 0.32,
            "gateBase": 0.85,
            "matchThreshold": 0.68,
            "patchSize": 12,
            "weights": ["patchNCC": 0.84, "brightCore": 0.16, "radialContrast": 0.0, "chromaTint": 0.0],
            "radialContrast": ["rCoreFracH": 0.010, "rMidFracH": 0.012, "rOuterFracH": 0.0207, "outerWeight": 0.6, "midWeight": 0.4, "targetContrast": 0.2],
            "chromaTint": ["minLuma": 0.30, "minRG": 9.0, "minBG": -4.0, "hotRedMinLuma": 0.25, "hotRedMinR": 135.0, "hotRedMinRG": 24.0, "targetRatio": 0.20],
            "patchLuma": normPatch
        ]

        let cpuDet = matcher.matchDetailedCPUOnly(frame: bgraPB, roi: slotRoi, sig: atlasStyleSig)
        let gpuBgraDet = matcher.matchDetailed(frame: bgraPB, roi: slotRoi, sig: atlasStyleSig)
        let gpuNv12Det = matcher.matchDetailed(frame: nv12PB, roi: slotRoi, sig: atlasStyleSig)

        print(String(format: "  [PARITY 14x14 720p->240p] CPU=%.4f (pn=%.4f) | MetalBGRA=%.4f (pn=%.4f, %.2fms) | MetalNV12=%.4f (pn=%.4f, %.2fms)",
                     cpuDet.score, cpuDet.patchNCC, gpuBgraDet.score, gpuBgraDet.patchNCC, gpuBgraDet.computeMs,
                     gpuNv12Det.score, gpuNv12Det.patchNCC, gpuNv12Det.computeMs))

        // Stride=1 + 3x3 box-filter must find exact peak (6,6) with score >= 0.90 and match or beat CPU within <= 0.03!
        XCTAssertGreaterThan(gpuBgraDet.score, 0.90, "Metal BGRA 14x14 icon score must stay >= 0.90 (stride=1 + 3x3 box-filter)")
        XCTAssertGreaterThan(gpuNv12Det.score, 0.90, "Metal NV12 14x14 icon score must stay >= 0.90")
        XCTAssertEqual(gpuBgraDet.score, gpuNv12Det.score, accuracy: 0.02, "Metal BGRA and NV12 must agree within 0.02")
        // Note: CPU refine runs stride=2 around coarse peaks so stride=1 Metal can match or slightly exceed CPU on even peaks; verify tight parity!
        XCTAssertLessThanOrEqual(abs(gpuBgraDet.score - cpuDet.score), 0.03, "Metal BGRA vs CPU 14x14 icon parity must be <= 0.03")
        XCTAssertLessThanOrEqual(abs(gpuNv12Det.score - cpuDet.score), 0.03, "Metal NV12 vs CPU 14x14 icon parity must be <= 0.03")
        XCTAssertEqual(gpuBgraDet.peakX, cpuDet.peakX, accuracy: 0.01)
        XCTAssertEqual(gpuBgraDet.peakY, cpuDet.peakY, accuracy: 0.01)

        // Part B: Real E205 720p Map frames when present on disk!
        // Scans ALL 9 railSlots identically to scanMenuAtlasSlots() in menu_visual_atlas.js and checks EVERY slot's Metal vs CPU parity!
        let atlasPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/config/fsm/menu_visual_atlas.js"
        let realCases: [(path: String, sigKey: String, expectedSlot: Int, minBestScore: Double, label: String)] = [
            ("/tmp/e205_diag/c06_map_0.jpg", "unselectedSig", 5, 0.85, "c06_map0_UNS"),
            ("/tmp/e205_diag/c06_map_1.jpg", "unselectedSig", 5, 0.85, "c06_map1_UNS"),
            ("/tmp/e205_diag/c04_map_mid.jpg", "unselectedSig", 5, 0.85, "c04_map_UNS"),
            ("/tmp/e205_diag/c06_map_slot5.jpg", "activeSig", 5, 0.60, "c06_slot5_ACT"),
        ]
        if let atlasTxt = try? String(contentsOfFile: atlasPath, encoding: .utf8),
           let rangeStart = atlasTxt.range(of: "const ATLAS_DATA = "),
           let rangeEnd = atlasTxt.range(of: ";\n", range: rangeStart.upperBound..<atlasTxt.endIndex),
           let atlasData = String(atlasTxt[rangeStart.upperBound..<rangeEnd.lowerBound]).data(using: .utf8),
           let atlasObj = try? JSONSerialization.jsonObject(with: atlasData) as? [String: Any],
           let entries = atlasObj["entries"] as? [[String: Any]],
           let vehEntry = entries.first(where: { ($0["id"] as? String) == "map_cat_vehicles" }) {
            let railSlots = ((atlasObj["slotBanks"] as? [String: Any])?["railSlots"] as? [[Double]]) ?? [slotRoi]
            for rc in realCases where FileManager.default.fileExists(atPath: rc.path) {
                guard let sigDict = vehEntry[rc.sigKey] as? [String: Any],
                      let imgData = try? Data(contentsOf: URL(fileURLWithPath: rc.path)),
                      let src = CGImageSourceCreateWithData(imgData as CFData, nil),
                      let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }
                var pbOpt: CVPixelBuffer?
                guard CVPixelBufferCreate(kCFAllocatorDefault, cg.width, cg.height, kCVPixelFormatType_32BGRA, bgraAttrs as CFDictionary, &pbOpt) == kCVReturnSuccess,
                      let framePB = pbOpt else { continue }
                CVPixelBufferLockBaseAddress(framePB, [])
                if let base = CVPixelBufferGetBaseAddress(framePB),
                   let ctx = CGContext(
                    data: base, width: cg.width, height: cg.height, bitsPerComponent: 8,
                    bytesPerRow: CVPixelBufferGetBytesPerRow(framePB),
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
                   ) {
                    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: cg.width, height: cg.height))
                }
                CVPixelBufferUnlockBaseAddress(framePB, [])

                var bestCpu = 0.0, bestGpu = 0.0, bestSlot = -1, maxSlotDiff = 0.0
                for (si, sRoi) in railSlots.enumerated() {
                    let rCpu = matcher.matchDetailedCPUOnly(frame: framePB, roi: sRoi, sig: sigDict)
                    let rGpu = matcher.matchDetailed(frame: framePB, roi: sRoi, sig: sigDict)
                    let diff = abs(rGpu.score - rCpu.score)
                    if diff > maxSlotDiff { maxSlotDiff = diff }
                    if rGpu.score > bestGpu { bestGpu = rGpu.score; bestCpu = rCpu.score; bestSlot = si }
                }
                print(String(format: "  [REAL E205 %@] %dx%d | bestSlot=%d CPU=%.4f vs MetalGPU=%.4f (bestDiff=%.4f, max9SlotDiff=%.4f)",
                             rc.label, cg.width, cg.height, bestSlot, bestCpu, bestGpu, abs(bestGpu - bestCpu), maxSlotDiff))
                XCTAssertEqual(bestSlot, rc.expectedSlot, "Real E205 \(rc.label) must select Slot \(rc.expectedSlot)")
                XCTAssertLessThanOrEqual(abs(bestGpu - bestCpu), 0.02, "Real E205 \(rc.label) best-slot Metal vs CPU parity must be <= 0.02")
                XCTAssertLessThanOrEqual(maxSlotDiff, 0.03, "Real E205 \(rc.label) all 9 rail slots Metal vs CPU parity must be <= 0.03")
                XCTAssertGreaterThanOrEqual(bestGpu, rc.minBestScore, "Real E205 \(rc.label) Metal score must restore >= \(rc.minBestScore)")
            }
        }

        // Part C: ABA CVPixelBuffer pointer-reuse cache isolation guard (dark blank frame MUST NOT inherit prior bright icon score!)
        var blankOpt: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, bgraAttrs as CFDictionary, &blankOpt), kCVReturnSuccess)
        let blankPB = try XCTUnwrap(blankOpt)
        CVPixelBufferLockBaseAddress(blankPB, [])
        if let base = CVPixelBufferGetBaseAddress(blankPB) {
            memset(base, 18, CVPixelBufferGetBytesPerRow(blankPB) * h)
        }
        CVPixelBufferUnlockBaseAddress(blankPB, [])
        let blankGpu = matcher.matchDetailed(frame: blankPB, roi: slotRoi, sig: atlasStyleSig)
        XCTAssertLessThan(blankGpu.score, 0.10, "Fresh blank CVPixelBuffer must NEVER return stale cached icon score")
    }

    func testMetalJPEGEncoderDirectPixelBufferBenchmark() throws {
        let pb = try makeSynthetic1280x720IOSurfaceBGRA()
        XCTAssertTrue(V3MetalJPEGEncoder.shared.isMetalBacked)

        // Warm up
        _ = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 720, quality: 0.56)

        let iters = 15
        let tGpu0 = CFAbsoluteTimeGetCurrent()
        var lastOut: (data: Data, gpuMs: Double)? = nil
        for _ in 0..<iters {
            lastOut = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 720, quality: 0.56)
        }
        let gpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tGpu0) * 1000.0) / Double(iters)
        let out = try XCTUnwrap(lastOut)
        XCTAssertGreaterThan(out.data.count, 2000)
        XCTAssertEqual(out.data[0], 0xFF)
        XCTAssertEqual(out.data[1], 0xD8)

        // Legacy CPU path: CVPixelBuffer -> software CIContext CGImage -> CGContext(.high) resize -> CGImageDestination JPEG
        let swCtx = CIContext(options: [.useSoftwareRenderer: true])
        let tCpu0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iters {
            let ci = CIImage(cvPixelBuffer: pb)
            if let cg = swCtx.createCGImage(ci, from: ci.extent) {
                let targetW = 720
                let targetH = 405
                if let ctx = CGContext(
                    data: nil, width: targetW, height: targetH, bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                ) {
                    ctx.interpolationQuality = .high
                    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))
                    if let scaled = ctx.makeImage() {
                        let d = NSMutableData()
                        if let dst = CGImageDestinationCreateWithData(d as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) {
                            CGImageDestinationAddImage(dst, scaled, [kCGImageDestinationLossyCompressionQuality: 0.56] as CFDictionary)
                            CGImageDestinationFinalize(dst)
                        }
                    }
                }
            }
        }
        let cpuAvgMs = ((CFAbsoluteTimeGetCurrent() - tCpu0) * 1000.0) / Double(iters)
        let speedup = cpuAvgMs / max(0.01, gpuAvgMs)
        print(String(format: "  [BENCH] WebJPEG 1280x720->720px: CPU(CGImage+CGContext)=%.3fms vs MetalCIContext=%.3fms (%.2fx) | bytes=%d", cpuAvgMs, gpuAvgMs, speedup, out.data.count))
    }

    func testGPUFeatureRegistryPersistenceAndFSMCtxGpu() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ps5_gpu_feat_reg_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let pb = try makeSynthetic1280x720IOSurfaceBGRA()
        let matcher = V3MinimalCPUFeatureMatcher()
        let sig = try XCTUnwrap(matcher.extractSignature(frame: pb, roi: [0.46, 0.40, 0.58, 0.56], sigId: "key_clone_prompt"))

        // 1. Register + persist to config/fsm/gpu_roi_features.json
        let reg = V3GPUFeatureRegistry()
        reg.attachProjectDir(tmpDir.path)
        let saved = try XCTUnwrap(reg.upsertFeature(
            id: "Key Clone Prompt!",
            label: "複製鑰匙提示",
            roi: [0.30, 0.24, 0.74, 0.74],
            threshold: 0.62,
            enabled: true,
            signature: sig
        ))
        XCTAssertEqual(saved.id, "key_clone_prompt")
        XCTAssertTrue(FileManager.default.fileExists(atPath: reg.registryFilePath))

        // 2. Reload from disk into a fresh registry & evaluate on Metal GPU
        let reloaded = V3GPUFeatureRegistry()
        reloaded.attachProjectDir(tmpDir.path)
        let scores = reloaded.evaluateAll(frame: pb, matcher: matcher)
        let liveScore = try XCTUnwrap(scores["key_clone_prompt"])
        XCTAssertGreaterThan(liveScore, 0.70)

        let statusDict = reloaded.statusDictionary(matcher: matcher, liveFrame: pb)
        XCTAssertEqual(statusDict["count"] as? Int, 1)
        XCTAssertEqual(statusDict["metalGPUActive"] as? Bool, true)
        XCTAssertTrue(JSONSerialization.isValidJSONObject(statusDict))

        // 3. Wire scores into V3MinimalFSMHost and verify ctx.gpu.score / ctx.gpu.matched / obs.gpuFeatures
        let jsSource = """
        registerSkill("gpu_probe", function*(ctx) {
            while (true) {
                const sc = ctx.gpu.score("key_clone_prompt");
                const hit = ctx.gpu.matched("key_clone_prompt", 0.62);
                const raw = (ctx.obs.gpuFeatures && ctx.obs.gpuFeatures["key_clone_prompt"]) || 0;
                yield {
                    lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                    buttons: hit ? ["triangle"] : [],
                    tag: "GPU_HIT_" + (hit ? "1" : "0") + "_" + (Math.abs(sc - raw) < 1e-6 ? "SYNC" : "DIFF")
                };
            }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: "", matcher: matcher)
        try host.hotReload(taskScripts: [jsSource], entrySkill: "gpu_probe").get()
        let obs = MinimalObs(
            s1: "on_foot",
            motion: 0.2,
            zDelta: 0.0,
            dt: 0.033,
            engineRunning: false,
            gpuFeatures: scores,
            mlAct: MinimalAction(),
            rawFrame: pb
        )
        let stepRes = host.step(obs: obs)
        XCTAssertEqual(stepRes.action.tag, "GPU_HIT_1_SYNC")
        XCTAssertTrue(stepRes.action.buttons.contains("triangle"))

        // 4. Delete and confirm persistence removal
        XCTAssertTrue(reloaded.deleteFeature(id: "key_clone_prompt"))
        XCTAssertTrue(reloaded.isEmpty)
        let afterDelete = V3GPUFeatureRegistry()
        afterDelete.attachProjectDir(tmpDir.path)
        XCTAssertTrue(afterDelete.isEmpty)
    }

    // MARK: - 11. Stage-5.6.8 E200 P0 Fix: Nighttime Dark-Theme Minimap Water & Shore Detection

    func testNighttimeDarkThemeMinimapWaterAndShoreDetection() throws {
        func makeMinimapBuffer(fill: (Int, Int, Int, Int) -> (UInt8, UInt8, UInt8)) throws -> CVPixelBuffer {
            let w = 426, h = 240
            var pbOpt: CVPixelBuffer?
            let rc = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pbOpt)
            XCTAssertEqual(rc, kCVReturnSuccess)
            let pb = try XCTUnwrap(pbOpt)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            for y in 0..<h {
                let row = base + y * bpr
                for x in 0..<w {
                    let (r, g, b) = fill(x, y, w, h)
                    let off = x * 4
                    row[off] = b; row[off + 1] = g; row[off + 2] = r; row[off + 3] = 255
                }
            }
            return pb
        }

        // Case A: Nighttime waterfront seawall — Bay Water on RIGHT (x >= 12.5% * w) RGB(40,40,63), Dry Land on LEFT RGB(23,23,35)
        let pbShore = try makeMinimapBuffer { x, _, w, _ in
            if x >= Int(Double(w) * 0.125) {
                return (40, 40, 63) // Night bay water
            } else {
                return (23, 23, 35) // Night dry land
            }
        }
        let navShore = WorldModelV3Pipeline.scanMinimapNavigation(pbShore, minimapGeoCameraUp: true)
        XCTAssertGreaterThan(navShore.minimapGeo.landConf, 0.80, "Nighttime waterfront must have high landConf")
        XCTAssertGreaterThan(navShore.minimapGeo.waterRight, 0.80, "Nighttime bay water on right must be detected")
        XCTAssertLessThan(navShore.minimapGeo.waterLeft, 0.20, "Nighttime dry land on left must NOT trigger water")
        XCTAssertLessThan(navShore.minimapGeo.landBearing, -0.35, "landBearing must steer LEFT back onto dry land")

        // Case B: Nighttime open bay water all around
        let pbOpenBay = try makeMinimapBuffer { _, _, _, _ in (40, 40, 63) }
        let navBay = WorldModelV3Pipeline.scanMinimapNavigation(pbOpenBay, minimapGeoCameraUp: true)
        XCTAssertGreaterThan(navBay.minimapGeo.landConf, 0.80)
        XCTAssertGreaterThan(navBay.minimapGeo.waterAhead, 0.90)
        XCTAssertGreaterThan(navBay.minimapGeo.waterLeft, 0.90)
        XCTAssertGreaterThan(navBay.minimapGeo.waterRight, 0.90)

        // Case C: Neutral dark-gray pause/loading screen RGB(32,32,32) MUST return empty (0% FP!)
        let pbPause = try makeMinimapBuffer { _, _, _, _ in (32, 32, 32) }
        let navPause = WorldModelV3Pipeline.scanMinimapNavigation(pbPause, minimapGeoCameraUp: true)
        XCTAssertEqual(navPause.minimapGeo.landConf, 0.0, accuracy: 1e-6)
        XCTAssertEqual(navPause.minimapGeo.waterAhead, 0.0, accuracy: 1e-6)
    }

    // MARK: - 12. First-Principles Vehicle-Frame Depth & Corridor Coordinate Projection (#1419)

    func testVehicleFrameDepthProjectionAllAnglesAndFSMSerialization() throws {
        // Camera scene: clear everywhere EXCEPT a solid wall/pillar at camera right bin 7 (u ≈ 0.80, +24° right of center)
        let camDepth9 = [0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.85, 0.12, 0.15]
        let camRoad9  = [0.20, 0.30, 0.60, 0.80, 0.85, 0.80, 0.60, 0.05, 0.05]
        let camPole9  = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.15, 0.92, 0.80]
        let camLCR    = [0.90, 0.90, 0.18]
        let camUpper  = [0.90, 0.90, 0.20]

        // 1) θ = 0°: EXACT identity with camera frame!
        let p0 = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: camLCR, upperHoodLCR: camUpper, pillarCenterProx: 0.05
        )
        XCTAssertTrue(p0.carHeadingDepthValid)
        XCTAssertTrue(p0.cameraFriendlyForward)
        XCTAssertEqual(p0.carHeadingDepthTrust, 1.0, accuracy: 1e-6)
        XCTAssertEqual(p0.carNoseNormX, 0.5, accuracy: 1e-6)
        XCTAssertFalse(p0.arrowFacingCamera)
        XCTAssertEqual(p0.carBinVisible9, Array(repeating: true, count: 9))
        for k in 0..<9 {
            XCTAssertEqual(p0.carDepth9[k], camDepth9[k], accuracy: 1e-6)
            XCTAssertEqual(p0.carRoad9[k], camRoad9[k], accuracy: 1e-6)
            XCTAssertEqual(p0.carPoleProx9[k], camPole9[k], accuracy: 1e-6)
        }
        XCTAssertEqual(p0.carClearanceLCR, camLCR)
        XCTAssertEqual(p0.carUpperClearC, 0.90, accuracy: 1e-6)
        XCTAssertEqual(p0.carPillarCenterProx, 0.05, accuracy: 1e-6)

        // 2) θ = +24° (car nose pointing RIGHT toward camera bin 7):
        //    Rightward obstacle MUST rotate directly into car center bin 4, right-outer bins 6..8 MUST be out-of-FOV!
        let pRight = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 24.0, arrowConfidence: 0.92,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: camLCR, upperHoodLCR: camUpper, pillarCenterProx: 0.05
        )
        XCTAssertTrue(pRight.carHeadingDepthValid)
        XCTAssertFalse(pRight.cameraFriendlyForward) // |24°| > 22°
        XCTAssertEqual(pRight.carHeadingDepthTrust, 0.90, accuracy: 1e-4) // (42 - 24)/20 = 0.90
        XCTAssertEqual(pRight.carNoseNormX, 0.8064, accuracy: 0.01)
        XCTAssertTrue(pRight.carBinVisible9[4])
        XCTAssertLessThan(pRight.carDepth9[4], 0.18, "Camera right-bin-7 wall must rotate into car center bin 4!")
        XCTAssertGreaterThan(pRight.carPoleProx9[4], 0.75, "Camera right-bin-7 pole must rotate into car center bin 4!")
        XCTAssertGreaterThan(pRight.carPillarCenterProx, 0.75)
        XCTAssertLessThan(pRight.carUpperClearC, 0.30)
        XCTAssertFalse(pRight.carBinVisible9[7], "Far right car bin (+47.5°) must be marked out-of-FOV")
        XCTAssertFalse(pRight.carBinVisible9[8], "Far right car bin (+54.2°) must be marked out-of-FOV")

        // 3) θ = -24° (car nose pointing LEFT toward camera bin 1):
        //    Mirror wall at camera bin 1 moves into car center bin 4, far-left bins 0..1 marked out-of-FOV!
        let camDepthLeftWall = [0.15, 0.12, 0.85, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90]
        let pLeft = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: -24.0, arrowConfidence: 0.92,
            corridorDepth9: camDepthLeftWall, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: [0.18, 0.90, 0.90], upperHoodLCR: [0.20, 0.90, 0.90], pillarCenterProx: 0.05
        )
        XCTAssertTrue(pLeft.carHeadingDepthValid)
        XCTAssertEqual(pLeft.carHeadingDepthTrust, 0.90, accuracy: 1e-4)
        XCTAssertEqual(pLeft.carNoseNormX, 0.1936, accuracy: 0.01)
        XCTAssertTrue(pLeft.carBinVisible9[4])
        XCTAssertLessThan(pLeft.carDepth9[4], 0.18, "Camera left-bin-1 wall must rotate into car center bin 4!")
        XCTAssertFalse(pLeft.carBinVisible9[0])
        XCTAssertFalse(pLeft.carBinVisible9[1])

        // 4) θ = +90° and θ = 180° (facing camera): MUST invalidate depth cleanly with 0 back-projection aliasing!
        let p90 = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 90.0, arrowConfidence: 0.95,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: camLCR, upperHoodLCR: camUpper, pillarCenterProx: 0.85
        )
        XCTAssertFalse(p90.carHeadingDepthValid)
        XCTAssertEqual(p90.carHeadingDepthTrust, 0.0, accuracy: 1e-6)
        XCTAssertFalse(p90.carBinVisible9[4])
        XCTAssertEqual(p90.carPillarCenterProx, 0.0, accuracy: 1e-6)

        let p180 = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 180.0, arrowConfidence: 0.95,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: camLCR, upperHoodLCR: camUpper, pillarCenterProx: 0.85
        )
        XCTAssertTrue(p180.arrowFacingCamera)
        XCTAssertFalse(p180.carHeadingDepthValid)
        XCTAssertEqual(p180.carHeadingDepthTrust, 0.0, accuracy: 1e-6)
        XCTAssertEqual(p180.carBinVisible9, Array(repeating: false, count: 9), "180° facing-camera MUST NEVER back-project via tan(180)=0!")

        // 5) Verify MinimalFSMHost JS `ctx.obs` receives all 14 vehicle-frame depth fields cleanly!
        let jsProbe = """
        registerSkill("vfd_probe", function*(ctx) {
            while (true) {
                const o = ctx.obs;
                const ok =
                    o.arrowDetected === true &&
                    Math.abs(o.arrowHeadingDeg - 24.0) < 0.01 &&
                    o.cameraFriendlyForward === false &&
                    o.carHeadingDepthValid === true &&
                    Math.abs(o.carHeadingDepthTrust - 0.90) < 0.01 &&
                    o.carDepth9.length === 9 &&
                    o.carRoad9.length === 9 &&
                    o.carPoleProx9.length === 9 &&
                    o.carBinVisible9.length === 9 &&
                    o.carBinVisible9[4] === true &&
                    o.carBinVisible9[8] === false &&
                    o.carDepth9[4] < 0.18 &&
                    o.carClearanceLCR.length === 3 &&
                    o.carPillarCenterProx > 0.75;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: ok ? "VFD_OK" : "VFD_BAD" };
            }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: "", matcher: DummyMatcher())
        try host.hotReload(taskScripts: [jsProbe], entrySkill: "vfd_probe").get()
        let obs = MinimalObs(
            s1: "in_vehicle", motion: 3.0, zDelta: 0.05, dt: 0.016, engineRunning: true,
            vehicleFrameDepth: pRight, mlAct: MinimalAction(), rawFrame: nil
        )
        XCTAssertEqual(host.step(obs: obs).action.tag, "VFD_OK")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(pRight.toDictionary()))

        // 6) #1429 Continuity & Ego-Bumper Immunity check across |θ| = 0.0° -> 0.30° on real Float16 [1,1,144,256] depthArr
        let f16Depth = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let dPtr = f16Depth.dataPointer.bindMemory(to: Float16.self, capacity: 144 * 256)
        for y in 0..<144 {
            for x in 0..<256 {
                // Open highway (nearness=0.12 -> clearance=0.88), EXCEPT close ego rear bumper at y >= 77% (nearness=0.95)!
                dPtr[y * 256 + x] = Float16(y >= 111 ? 0.95 : 0.12)
            }
        }
        let (baseL, baseC, baseR) = WorldModelV3Pipeline.compute3ZoneDepthClearance(f16Depth)
        let (uBaseL, uBaseC, uBaseR) = WorldModelV3Pipeline.computeUpperHoodDepthClearance(f16Depth)
        let pZeroDepth = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: [baseL, baseC, baseR], upperHoodLCR: [uBaseL, uBaseC, uBaseR],
            pillarCenterProx: 0.05, depthArr: f16Depth
        )
        let pTinyAngle = WorldModelV3Pipeline.projectToVehicleFrame(
            arrowDetected: true, arrowHeadingDeg: 0.30, arrowConfidence: 0.95,
            corridorDepth9: camDepth9, corridorRoad9: camRoad9, poleProx9: camPole9,
            depthClearanceLCR: [baseL, baseC, baseR], upperHoodLCR: [uBaseL, uBaseC, uBaseR],
            pillarCenterProx: 0.05, depthArr: f16Depth
        )
        for idx in 0..<3 {
            XCTAssertEqual(pTinyAngle.carClearanceLCR[idx], pZeroDepth.carClearanceLCR[idx], accuracy: 0.02, "carClearanceLCR[\(idx)] must be continuous across |θ|=0.25° with 0 ego-bumper leak!")
        }
        XCTAssertGreaterThan(pTinyAngle.carClearanceLCR[1], 0.80, "Ego rear bumper at y>=77% must NOT contaminate carClearanceLCR[1]!")
        XCTAssertEqual(pTinyAngle.carUpperClearC, pZeroDepth.carUpperClearC, accuracy: 0.02)
    }

    // MARK: - V4.1 Stage 0 CoreML I/O Contract Tests (#1702/#1704/#1705)

    func testV41PackNavCond8OrderZeroAtZeroAndSymmetry() {
        // 1) Active GPS navigation matching real E207/E208 .actions.jsonl values
        let routeLeft = V3RouteSnapshot(
            active: true,
            steer4: [-0.354, -0.185, -0.267, -0.867],
            turnAheadDeg: -65.0,
            destInMinimap: true,
            destBearing: -0.25,
            destDistNorm: 0.30
        )
        let navLeft = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95, arrowNormX: 0.5, arrowNormY: 0.5,
            gpsRouteDetected: true, gpsRouteColor: "mint_cyan", gpsConf: 0.92, gpsHeadingDeg: -30.0,
            correctedTurnDeg: -30.0, correctedNavSteer: -0.3824, depthAlignedBias: 0.0,
            minimapNearSteer: -0.2695, minimapFarSteer: -0.5649, minimapTurnAhead: 0.6214,
            route: routeLeft
        )
        let fL = WorldModelV3Pipeline.packNavCond8(navLeft)
        XCTAssertEqual(fL.count, 8)
        XCTAssertEqual(Double(fL[0]), 1.0, accuracy: 1e-6)             // nav_valid
        XCTAssertEqual(Double(fL[1]), 0.92, accuracy: 1e-5)            // gps_conf
        XCTAssertEqual(Double(fL[2]), -0.3824, accuracy: 1e-4)         // nav_steer
        XCTAssertEqual(Double(fL[3]), -0.2695, accuracy: 1e-4)         // near_steer
        XCTAssertEqual(Double(fL[4]), -0.5649, accuracy: 1e-4)         // far_steer
        XCTAssertEqual(Double(fL[5]), 0.6214, accuracy: 1e-4)          // turn_ahead_sev
        XCTAssertEqual(Double(fL[6]), -65.0 / 90.0, accuracy: 1e-4)    // turn_ahead_signed
        XCTAssertEqual(Double(fL[7]), 0.70, accuracy: 1e-5)            // dest_prox = 1 - 0.30

        // 2) Counterfactual Left<->Right mirror symmetry: negating [2, 3, 4, 6] preserves [0, 1, 5, 7]!
        let routeRight = V3RouteSnapshot(
            active: true,
            steer4: [0.354, 0.185, 0.267, 0.867],
            turnAheadDeg: 65.0,
            destInMinimap: true,
            destBearing: 0.25,
            destDistNorm: 0.30
        )
        let navRight = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95, arrowNormX: 0.5, arrowNormY: 0.5,
            gpsRouteDetected: true, gpsRouteColor: "mint_cyan", gpsConf: 0.92, gpsHeadingDeg: 30.0,
            correctedTurnDeg: 30.0, correctedNavSteer: 0.3824, depthAlignedBias: 0.0,
            minimapNearSteer: 0.2695, minimapFarSteer: 0.5649, minimapTurnAhead: 0.6214,
            route: routeRight
        )
        let fR = WorldModelV3Pipeline.packNavCond8(navRight)
        for idx in [0, 1, 5, 7] { XCTAssertEqual(fR[idx], fL[idx], accuracy: 1e-6) }
        for idx in [2, 3, 4, 6] { XCTAssertEqual(fR[idx], -fL[idx], accuracy: 1e-6) }

        // 3) Strict Zero-at-Zero invariant when nav_valid == 0 (gpsConf < 0.25 && !route.active)
        let staleInactive = V3MinimapNavSnapshot(
            arrowDetected: false, arrowHeadingDeg: 0.0, arrowConfidence: 0.0, arrowNormX: 0.5, arrowNormY: 0.5,
            gpsRouteDetected: false, gpsRouteColor: "none", gpsConf: 0.12, gpsHeadingDeg: 0.0,
            correctedTurnDeg: 45.0, correctedNavSteer: 0.80, depthAlignedBias: 0.0,
            minimapNearSteer: 0.70, minimapFarSteer: -0.90, minimapTurnAhead: 0.85,
            route: V3RouteSnapshot(active: false, steer4: [0, 0, 0, 0], turnAheadDeg: -80.0, destInMinimap: true, destBearing: 0.1, destDistNorm: 0.2)
        )
        XCTAssertEqual(WorldModelV3Pipeline.packNavCond8(staleInactive), [0, 0, 0, 0, 0, 0, 0, 0])
        XCTAssertEqual(WorldModelV3Pipeline.packNavCond8(.empty), [0, 0, 0, 0, 0, 0, 0, 0])

        // 4) Non-finite & out-of-range clamping safety
        let extremeNav = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 1.0, arrowNormX: 0.5, arrowNormY: 0.5,
            gpsRouteDetected: true, gpsRouteColor: "mint_cyan", gpsConf: 1.8, gpsHeadingDeg: 0.0,
            correctedTurnDeg: 0.0, correctedNavSteer: .nan, depthAlignedBias: 0.0,
            minimapNearSteer: -2.5, minimapFarSteer: 2.5, minimapTurnAhead: 1.5,
            route: V3RouteSnapshot(active: true, steer4: [0, 0, 0, 0], turnAheadDeg: 180.0, destInMinimap: false, destBearing: 0.0, destDistNorm: 0.1)
        )
        let fE = WorldModelV3Pipeline.packNavCond8(extremeNav)
        XCTAssertTrue(fE.allSatisfy { $0.isFinite })
        XCTAssertEqual(fE[0], 1.0)
        XCTAssertEqual(fE[1], 1.0)
        XCTAssertEqual(fE[2], 0.0)
        XCTAssertEqual(fE[3], -1.0)
        XCTAssertEqual(fE[4], 1.0)
        XCTAssertEqual(fE[5], 1.0)
        XCTAssertEqual(fE[6], 1.0)
        XCTAssertEqual(fE[7], 0.0) // destInMinimap == false -> dest_prox == 0.0
    }

    func testV41ParseS0OutputSingleAxisPedal5DAndBundleDiscoveryPriority() throws {
        // 1) Pure single-axis pedal decoder invariant: r2 * l2 === 0.0 ALWAYS
        for p in [-1.5, -1.0, -0.65, -0.001, 0.0, 0.001, 0.75, 1.0, 1.5, Double.nan, Double.infinity] {
            let dec = WorldModelV3Pipeline.decodeSingleAxisPedal(p)
            XCTAssertTrue(dec.r2.isFinite && dec.l2.isFinite)
            XCTAssertGreaterThanOrEqual(dec.r2, 0.0)
            XCTAssertLessThanOrEqual(dec.r2, 1.0)
            XCTAssertGreaterThanOrEqual(dec.l2, 0.0)
            XCTAssertLessThanOrEqual(dec.l2, 1.0)
            XCTAssertEqual(dec.r2 * dec.l2, 0.0, accuracy: 1e-12, "Single-axis pedal MUST guarantee 0.0000% r2*l2 overlap!")
        }

        // 2) Auto-detected V4.1 5D act_cont [1, 5] & act_chunk [1, 4, 5] in parseS0Output
        let pipe = WorldModelV3Pipeline()
        let baseDict: [String: Any] = [
            "act_conf": try makeArray1D([0.90]),
            "btn_prob_cal": try makeArray1D([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "risk_prob_cal": try makeArray1D([0.12]),
            "stuck_logit": try makeArray1D([-3.5]),
            "traj5": try makeArray2D([[0, 0.2], [0, 0.4], [0, 0.6], [0, 0.8], [0, 1.0]]),
            "mem_target_bearing": try makeArray1D([0, 1]),
            "mem_hit_prob": try makeArray1D([0.0]),
            "stage_done_prob": try makeArray1D([0.05]),
            "ego_speed": try makeArray1D([0.40, 0.02]),
            "skill_logits": try makeArray1D([3.0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
            "flow_yaw_rate": try makeArray1D([-0.35])
        ]

        // 2a) Throttle pedal (+0.72) + mixed throttle/brake/coast 4x5 act_chunk -> expands cleanly to 4x6 with 0.0000% r2+l2!
        var thrDict = baseDict
        thrDict["act_cont"] = try makeArray1D([-0.42, 0.05, 0.0, 0.0, 0.72])
        thrDict["act_chunk"] = try makeArray2D([
            [-0.42, 0.05, 0.0, 0.0, 0.72],
            [-0.55, 0.00, 0.0, 0.0, -0.45],
            [-0.30, 0.00, 0.0, 0.0, 0.00],
            [0.10, 0.00, 0.0, 0.0, 0.60]
        ])
        let s0Thr = pipe.parseS0Output(
            wmOut: try MLDictionaryFeatureProvider(dictionary: thrDict),
            oodConf: 0.92, latentRmse: 0.03, intentBankKey: "drive_straight", validFrames: 8, wmMs: 1.65
        )
        XCTAssertTrue(s0Thr.hasV4Heads)
        XCTAssertEqual(s0Thr.rawLx, -0.42, accuracy: 1e-2)
        XCTAssertEqual(s0Thr.rawR2, 0.72, accuracy: 1e-2)
        XCTAssertEqual(s0Thr.rawL2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Thr.actChunk.count, 4)
        XCTAssertEqual(s0Thr.actChunk[0].count, 6)
        XCTAssertEqual(s0Thr.actChunk[0][4], 0.72, accuracy: 1e-2)
        XCTAssertEqual(s0Thr.actChunk[0][5], 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Thr.actChunk[1][4], 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Thr.actChunk[1][5], 0.45, accuracy: 1e-2)
        XCTAssertEqual(s0Thr.actChunk[2][4], 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Thr.actChunk[2][5], 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Thr.actChunk[3][4], 0.60, accuracy: 1e-2)
        XCTAssertEqual(s0Thr.actChunk[3][5], 0.0, accuracy: 1e-6)
        for stepRow in s0Thr.actChunk {
            XCTAssertEqual(stepRow[4] * stepRow[5], 0.0, accuracy: 1e-12)
        }

        // 2b) Brake pedal (-0.64) -> rawR2 === 0.0, rawL2 === 0.64!
        var brkDict = baseDict
        brkDict["act_cont"] = try makeArray1D([-0.80, 0.0, 0.0, 0.0, -0.64])
        let s0Brk = pipe.parseS0Output(
            wmOut: try MLDictionaryFeatureProvider(dictionary: brkDict),
            oodConf: 0.92, latentRmse: 0.03, intentBankKey: "drive_straight", validFrames: 8, wmMs: 1.65
        )
        XCTAssertEqual(s0Brk.rawR2, 0.0, accuracy: 1e-6)
        XCTAssertEqual(s0Brk.rawL2, 0.64, accuracy: 1e-2)

        // 3) V4.1 bundle discovery priority over V4.0 + clean fallback when V4.1 absent + "v41" parser alias
        XCTAssertEqual(WorldModelEngineSelection.parse("v41"), .v4)
        XCTAssertEqual(WorldModelEngineSelection.parse("v4.1"), .v4)

        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("ps5_v41_probe_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }
        let v33Dir = tmpRoot.appendingPathComponent("world_model/v33_trained/coreml_v33", isDirectory: true)
        let v40Dir = tmpRoot.appendingPathComponent("world_model/v40_trained/coreml_v40", isDirectory: true)
        let v41Dir = tmpRoot.appendingPathComponent("world_model/v41_trained/coreml_v41", isDirectory: true)
        try fm.createDirectory(at: v33Dir.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: v33Dir.appendingPathComponent("WorldModelV33_FlowWarp_PhysRisk.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: v40Dir.appendingPathComponent("WorldModelV40_CausalFlow_ActionChunk.mlmodelc"), withIntermediateDirectories: true)

        // Only V4.0 present -> resolves V4.0 cleanly
        let b40 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v4)
        XCTAssertEqual(b40.activeEngine, "v4")
        XCTAssertEqual(b40.tier, "v4.0")
        XCTAssertTrue(b40.worldModelURL.path.contains("coreml_v40"))

        // Add V4.1 bundle + engine_manifest.json -> prefers V4.1 automatically!
        try fm.createDirectory(at: v41Dir.appendingPathComponent("V41WorldModel.mlmodelc"), withIntermediateDirectories: true)
        try fm.createDirectory(at: v41Dir.appendingPathComponent("V41WorldModel_B3.mlmodelc"), withIntermediateDirectories: true)
        let v41Man: [String: Any] = [
            "schemaVersion": 1,
            "engineId": "v4",
            "modelVersion": "V4.1-NavCond-SinglePedal",
            "latentSpaceId": "vis_v31_64x18x32",
            "visionModel": "VisionV31_ConvNeXtFemto.mlmodelc",
            "worldModel": "V41WorldModel.mlmodelc",
            "worldModelB3": "V41WorldModel_B3.mlmodelc",
            "capabilities": ["navCond8": true, "singleAxisPedal": true, "audio8": true]
        ]
        try JSONSerialization.data(withJSONObject: v41Man).write(to: v41Dir.appendingPathComponent("engine_manifest.json"))

        let b41 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v4)
        XCTAssertEqual(b41.activeEngine, "v4")
        XCTAssertEqual(b41.tier, "v4.1")
        XCTAssertEqual(b41.modelVersion, "V4.1-NavCond-SinglePedal")
        XCTAssertTrue(b41.worldModelURL.lastPathComponent == "V41WorldModel.mlmodelc")
        XCTAssertTrue(b41.v4B3Available)

        let capsDict = V3EngineCapabilities(egoSpeedV33: true, actChunk4: true, skillRouter12: true, neuralFlowYaw: true, wmSurprise: true, jepaGlobal: false, audio8: true, navCond8: true, singleAxisPedal: true).toDictionary()
        XCTAssertEqual(capsDict["navCond8"] as? Bool, true)
        XCTAssertEqual(capsDict["singleAxisPedal"] as? Bool, true)
    }
}
