import CoreML
import CoreVideo
import Foundation
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

final class WorldModelV33Tests: XCTestCase {
    private let projectDir = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"

    private final class DummyMatcher: MinimalCVMatcher {
        func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
    }

    private func makeSyntheticDepthMaps() -> (d0: [Float], d1: [Float]) {
        let h = 144
        let w = 256
        var d0 = [Float](repeating: 0, count: h * w)
        var d1 = [Float](repeating: 0, count: h * w)
        for y in 0..<h {
            for x in 0..<w {
                let v0: Float = 0.15 * Float(y) / 143.0
                    + 0.50 * Float(x) / 255.0
                    + 0.25 * Float((y * 17 + x * 31) % 97) / 96.0
                d0[y * w + x] = v0
                let delta: Float
                if x >= 38 && x < 97 {
                    delta = 0.06
                } else if x >= 97 && x < 159 {
                    delta = 0.45
                } else if x >= 159 && x < 218 {
                    delta = -0.036
                } else {
                    delta = 0.0
                }
                d1[y * w + x] = v0 + delta
            }
        }
        return (d0, d1)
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
                for x in 0..<width {
                    let off = x * 4
                    row[off] = UInt8((80 + (x + seed) % 60) & 0xFF)
                    row[off + 1] = UInt8((90 + (y + seed) % 60) & 0xFF)
                    row[off + 2] = UInt8((100 + ((x + y) / 4 + seed) % 60) & 0xFF)
                    row[off + 3] = 255
                }
            }
        }
        return buf
    }

    // MARK: - 1. Python models_v32.py Golden Vector Parity (< 1e-4)

    func testDepthCue6MatchesPythonModelsV32GoldenVectors() throws {
        let (d0, d1) = makeSyntheticDepthMaps()

        // Vector 1: d0, first frame (prevU == nil -> du == [0, 0, 0])
        let vec1 = WorldModelV3Pipeline.computeDepthCue6(depthMap: d0, prevU: nil, dtLastSec: 0.04)
        let exp1: [Double] = [0.4106185, 0.5305229, 0.6482092, 0.0000000, 0.0000000, 0.0000000]
        XCTAssertEqual(vec1.count, 6)
        for i in 0..<6 {
            XCTAssertEqual(vec1[i], exp1[i], accuracy: 1e-4, "Vector 1 mismatch at index \(i): got \(vec1[i]), expected \(exp1[i])")
        }

        // Vector 2: d1 vs d0, dt = 0.04 (tests +0.5 closing, +1.0 saturated clamp, -0.3 receding)
        let prevU = Array(vec1[0..<3])
        let vec2 = WorldModelV3Pipeline.computeDepthCue6(depthMap: d1, prevU: prevU, dtLastSec: 0.04)
        let exp2: [Double] = [0.4706185, 0.9805229, 0.6122091, 0.5000001, 1.0000000, -0.3000001]
        XCTAssertEqual(vec2.count, 6)
        for i in 0..<6 {
            XCTAssertEqual(vec2[i], exp2[i], accuracy: 1e-4, "Vector 2 mismatch at index \(i): got \(vec2[i]), expected \(exp2[i])")
        }

        // dt lower clamp check: dt = 0.005 -> clamped to 0.015
        let vecDtLow = WorldModelV3Pipeline.computeDepthCue6(depthMap: d1, prevU: prevU, dtLastSec: 0.005)
        let expDtLow: [Double] = [0.4706185, 0.9805229, 0.6122091, 1.0000000, 1.0000000, -0.8000004]
        for i in 0..<6 {
            XCTAssertEqual(vecDtLow[i], expDtLow[i], accuracy: 1e-4, "dt=0.005 clamp mismatch at index \(i)")
        }

        // dt upper clamp check: dt = 1.000 -> clamped to 0.350
        let vecDtHigh = WorldModelV3Pipeline.computeDepthCue6(depthMap: d1, prevU: prevU, dtLastSec: 1.000)
        let expDtHigh: [Double] = [0.4706185, 0.9805229, 0.6122091, 0.0571429, 0.4285714, -0.0342857]
        for i in 0..<6 {
            XCTAssertEqual(vecDtHigh[i], expDtHigh[i], accuracy: 1e-4, "dt=1.000 clamp mismatch at index \(i)")
        }

        // Verify MLMultiArray [1, 1, 144, 256] Float32 overload matches golden vectors < 1e-4
        let arr0 = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float32)
        let ptr0 = arr0.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<d0.count { ptr0[i] = d0[i] }

        let arr1 = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float32)
        let ptr1 = arr1.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<d1.count { ptr1[i] = d1[i] }

        let mlVec1 = WorldModelV3Pipeline.computeDepthCue6(depthArr: arr0, prevU: nil, dtLastSec: 0.04)
        let mlVec2 = WorldModelV3Pipeline.computeDepthCue6(depthArr: arr1, prevU: Array(mlVec1[0..<3]), dtLastSec: 0.04)
        for i in 0..<6 {
            XCTAssertEqual(mlVec1[i], exp1[i], accuracy: 1e-4, "MLMultiArray Vector 1 mismatch at index \(i)")
            XCTAssertEqual(mlVec2[i], exp2[i], accuracy: 1e-4, "MLMultiArray Vector 2 mismatch at index \(i)")
        }

        // Verify computeFlowMagMean on deterministic [1, 2, 18, 32] tensor (u=0.03, v=0.04 -> mag=0.05)
        let flowArr = try MLMultiArray(shape: [1, 2, 18, 32], dataType: .float32)
        let fPtr = flowArr.dataPointer.assumingMemoryBound(to: Float.self)
        let cellCount = 18 * 32
        for i in 0..<cellCount {
            fPtr[i] = 0.03
            fPtr[cellCount + i] = 0.04
        }
        let flowMean = WorldModelV3Pipeline.computeFlowMagMean(flowArr)
        XCTAssertEqual(flowMean, 0.05, accuracy: 1e-5)
        XCTAssertEqual(WorldModelV3Pipeline.computeFlowMagMean(nil), 0.0, accuracy: 1e-9)
    }

    // MARK: - 2. Model Loading Fallback Priority (V3.3 -> V3.1 -> V3.0) & V3.0 Defaults

    func testModelLoadingFallbackPriorityAndV30Defaults() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("ps5_v33_fallback_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        func touchDir(_ rel: String) throws {
            try fm.createDirectory(at: tmpRoot.appendingPathComponent(rel, isDirectory: true), withIntermediateDirectories: true)
        }
        func touchFile(_ rel: String) throws {
            let url = tmpRoot.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: url)
        }

        // Populate all 3 tiers: V3.3 + V3.1 + V3.0
        try touchDir("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc")
        try touchDir("world_model/v33_trained/coreml_v33/WorldModelV33_FlowWarp_PhysRisk.mlmodelc")
        try touchFile("world_model/v33_trained/coreml_v33/intent_bank_clip512.json")

        try touchDir("world_model/v31_trained/coreml_v31/VisionV31_ConvNeXtFemto.mlmodelc")
        try touchDir("world_model/v31_trained/coreml_v31/WorldModelV31_EgoMemory_RoPE.mlmodelc")
        try touchFile("world_model/v31_trained/coreml_v31/intent_bank_clip512.json")

        try touchDir("world_model/v3_trained/coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc")
        try touchDir("world_model/v3_trained/coreml_v3/WorldModelV3_EgoMemory_RoPE.mlmodelc")
        try touchFile("world_model/v3_trained/coreml_v3/intent_bank_clip512.json")

        // Priority 1: V3.3 selected when present
        let b1 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path)
        XCTAssertEqual(b1.tier, "v3.3")
        XCTAssertEqual(b1.modelVersion, "V3.3-FlowWarp-PhysRisk")
        XCTAssertTrue(b1.isV3Architecture)

        // Priority 2: Remove V3.3 -> falls back to V3.1
        try fm.removeItem(at: tmpRoot.appendingPathComponent("world_model/v33_trained"))
        let b2 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path)
        XCTAssertEqual(b2.tier, "v3.1")
        XCTAssertEqual(b2.modelVersion, "V3.1-EgoMemory-RoPE")
        XCTAssertTrue(b2.isV3Architecture)

        // Priority 3: Remove V3.1 -> falls back to V3.0
        try fm.removeItem(at: tmpRoot.appendingPathComponent("world_model/v31_trained"))
        let b3 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path)
        XCTAssertEqual(b3.tier, "v3.0")
        XCTAssertEqual(b3.modelVersion, "V3-EgoMemory-RoPE")
        XCTAssertTrue(b3.isV3Architecture)

        // Verify empty/default V3.0 output structs
        let emptyOut = V3PipelineOutput.empty
        XCTAssertEqual(emptyOut.egoSpeed, 0.0, accuracy: 1e-9)
        XCTAssertEqual(emptyOut.closingRateC, 0.0, accuracy: 1e-9)
        XCTAssertEqual(emptyOut.flowMagMean, 0.0, accuracy: 1e-9)
        XCTAssertEqual(emptyOut.depthCue6, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        // Live CoreML V3.0 fallback check (symlink only v3_trained into an isolated root)
        let v30SourceDir = URL(fileURLWithPath: projectDir).appendingPathComponent("world_model/v3_trained")
        let v30Vis = v30SourceDir.appendingPathComponent("coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc")
        if fm.fileExists(atPath: v30Vis.path) {
            let v30OnlyRoot = fm.temporaryDirectory.appendingPathComponent("ps5_v30_only_\(UUID().uuidString)", isDirectory: true)
            defer { try? fm.removeItem(at: v30OnlyRoot) }
            try fm.createDirectory(at: v30OnlyRoot.appendingPathComponent("world_model", isDirectory: true), withIntermediateDirectories: true)
            try fm.createSymbolicLink(
                at: v30OnlyRoot.appendingPathComponent("world_model/v3_trained"),
                withDestinationURL: v30SourceDir
            )

            let pipe = WorldModelV3Pipeline()
            pipe.preferredComputeUnits = .cpuAndNeuralEngine
            try pipe.loadSyncIfNeeded(projectDir: v30OnlyRoot.path)

            XCTAssertTrue(pipe.isLoaded)
            XCTAssertEqual(pipe.modelVersionTag, "V3-EgoMemory-RoPE")
            XCTAssertFalse(pipe.wmExpectsDepthCue, "V3.0 WM must NOT expect depth_cue input")

            let pb = try XCTUnwrap(makeTestPixelBuffer(seed: 42))
            let out = pipe.step(
                pixelBuffer: pb,
                nowTs: 1000.0,
                navHint: 0.0,
                humanTakeover: false,
                projectDir: v30OnlyRoot.path,
                frameId: 1
            )
            XCTAssertTrue(out.valid)
            XCTAssertEqual(out.modelVersion, "V3-EgoMemory-RoPE")
            XCTAssertEqual(out.egoSpeed, 0.0, accuracy: 1e-9)
            XCTAssertEqual(out.closingRateC, 0.0, accuracy: 1e-9)
            XCTAssertEqual(out.flowMagMean, 0.0, accuracy: 1e-9)
            XCTAssertEqual(out.depthCue6.count, 6)
            XCTAssertTrue(out.depthCue6.allSatisfy(\.isFinite))
        }
    }

    // MARK: - 3. V3MinimalFSMHost JavaScriptCore ctx.obs V3.3 Passthrough

    func testMinimalFSMHostPassesV33ObsFieldsToJavaScriptCore() throws {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let guardsJS = try String(
            contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"),
            encoding: .utf8
        )

        let inspectJS = """
        registerSkill("inspect_v33_obs", function*(ctx) {
          while (true) {
            const o = ctx.obs;
            const dc = Array.isArray(o.depthCue6) ? o.depthCue6 : [];
            const tag = [
              o.modelVersion,
              dc.length,
              o.egoSpeed.toFixed(3),
              o.closingRateC.toFixed(3),
              o.flowMagMean.toFixed(3),
              dc.map(v => v.toFixed(2)).join(",")
            ].join("|");
            yield {
              lx: o.closingRateC,
              ly: dc.length === 6 ? dc[4] : -1,
              rx: o.flowMagMean,
              ry: dc.length === 6 ? dc[1] : -1,
              r2: o.egoSpeed,
              l2: 0,
              tag: tag
            };
          }
        });
        """

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [inspectJS], entrySkill: "inspect_v33_obs").get()

        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 6.5,
            zDelta: 0.12,
            dt: 1.0 / 60.0,
            engineRunning: true,
            upperHoodLCR: [0.53, 0.02, 0.39],
            rawFrameDiff: 3.1,
            actConf: 0.91,
            rawActConf: 0.99,
            oodConf: 0.94,
            rawNeuralRiskProb: 0.27,
            egoSpeed: 0.642,
            closingRateC: 0.315,
            depthCue6: [0.47, 0.98, 0.61, 0.50, 1.00, -0.30],
            flowMagMean: 0.128,
            modelVersion: "V3.3-FlowWarp-PhysRisk",
            mlAct: MinimalAction(),
            rawFrame: nil
        )

        let step = host.step(obs: obs)
        XCTAssertFalse(step.emergencyStop)
        XCTAssertEqual(step.action.r2, 0.642, accuracy: 1e-6)
        XCTAssertEqual(step.action.lx, 0.315, accuracy: 1e-6)
        XCTAssertEqual(step.action.rx, 0.128, accuracy: 1e-6)
        XCTAssertEqual(step.action.ry, 0.98, accuracy: 1e-6)
        XCTAssertEqual(step.action.ly, 1.00, accuracy: 1e-6)
        XCTAssertEqual(step.action.tag, "V3.3-FlowWarp-PhysRisk|6|0.642|0.315|0.128|0.47,0.98,0.61,0.50,1.00,-0.30")

        // Verify NaN / Infinity / malformed depthCue6 are safely sanitized to finite zeros
        let badObs = MinimalObs(
            s1: "in_vehicle",
            motion: 1.0,
            zDelta: 0.0,
            dt: 1.0 / 60.0,
            engineRunning: false,
            egoSpeed: .nan,
            closingRateC: .infinity,
            depthCue6: [0.1, .nan], // wrong length + NaN
            flowMagMean: -.infinity,
            modelVersion: "V3-EgoMemory-RoPE",
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let safeStep = host.step(obs: badObs)
        XCTAssertEqual(safeStep.action.r2, 0.0, accuracy: 1e-9)
        XCTAssertEqual(safeStep.action.lx, 0.0, accuracy: 1e-9)
        XCTAssertEqual(safeStep.action.rx, 0.0, accuracy: 1e-9)
        XCTAssertEqual(safeStep.action.tag, "V3-EgoMemory-RoPE|6|0.000|0.000|0.000|0.00,0.00,0.00,0.00,0.00,0.00")
    }

    // MARK: - 4. /help/fsm Documentation Coverage

    func testHelpFSMDocsIncludeV33ObsFields() throws {
        let jsonDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = try XCTUnwrap(jsonDict["obsSchema"] as? [String: String])
        for key in ["egoSpeed", "closingRateC", "depthCue6", "flowMagMean", "modelVersion"] {
            let desc = try XCTUnwrap(obsSchema[key], "Missing \(key) in /help/fsm?format=json obsSchema")
            XCTAssertFalse(desc.isEmpty)
        }
        let encoded = try JSONSerialization.data(withJSONObject: jsonDict, options: [])
        XCTAssertGreaterThan(encoded.count, 100)

        let md = WebControllerHelpDocs.fsmMarkdown(port: 8766)
        for key in ["egoSpeed", "closingRateC", "depthCue6", "flowMagMean", "modelVersion"] {
            XCTAssertTrue(md.contains("`\(key)`"), "Missing `\(key)` in /help/fsm markdown docs")
        }
    }

    // MARK: - 5. Third-Person Protagonist Ego Exclusion

    func testThirdPersonProtagonistEgoExclusionFromDepthClearance() throws {
        // Real live protagonist detection vs distant sidewalk pedestrian
        let protagonist = V3DetBox(label: "person", classIndex: 1, cx: 0.398, cy: 0.625, w: 0.146, h: 0.389, confidence: 0.674)
        let distantPed = V3DetBox(label: "person", classIndex: 1, cx: 0.78, cy: 0.54, w: 0.05, h: 0.12, confidence: 0.72)
        let frontCar = V3DetBox(label: "vehicle", classIndex: 0, cx: 0.50, cy: 0.52, w: 0.16, h: 0.14, confidence: 0.85)
        XCTAssertTrue(WorldModelV3Pipeline.isThirdPersonProtagonistBox(protagonist))
        XCTAssertFalse(WorldModelV3Pipeline.isThirdPersonProtagonistBox(distantPed))
        XCTAssertFalse(WorldModelV3Pipeline.isThirdPersonProtagonistBox(frontCar))

        // Build synthetic [1, 1, 144, 256] Float16 depth map: open street (disp=0.20) everywhere
        // EXCEPT a close protagonist silhouette (disp=0.88) in center-lower frame
        let depArr = try MLMultiArray(shape: [1, 1, 144, 256], dataType: .float16)
        let dPtr = depArr.dataPointer.bindMemory(to: Float16.self, capacity: depArr.count)
        let dSH = depArr.strides[2].intValue
        let dSW = depArr.strides[3].intValue
        for y in 0..<144 {
            for x in 0..<256 {
                let inProtag = (x >= 100 && x < 142 && y >= 62 && y < 120)
                dPtr[y * dSH + x * dSW] = Float16(inProtag ? 0.88 : 0.20)
            }
        }

        // SemSeg [1, 8, 144, 256] Float16: road (class 2) everywhere except Person (class 7) on protagonist silhouette
        let semArr = try MLMultiArray(shape: [1, 8, 144, 256], dataType: .float16)
        let sPtr = semArr.dataPointer.bindMemory(to: Float16.self, capacity: semArr.count)
        let sSC = semArr.strides[1].intValue
        let sSH = semArr.strides[2].intValue
        let sSW = semArr.strides[3].intValue
        for i in 0..<semArr.count { sPtr[i] = Float16(0.0) }
        for y in 0..<144 {
            for x in 0..<256 {
                let inProtag = (x >= 100 && x < 142 && y >= 62 && y < 120)
                let cls = inProtag ? 7 : 2
                sPtr[cls * sSC + y * sSH + x * sSW] = Float16(5.0)
            }
        }

        // Without exclusion: protagonist fools center clearance into dropping low (~0.34)
        let (_, rawCenter, _) = WorldModelV3Pipeline.compute3ZoneDepthClearance(depArr)
        XCTAssertLessThan(rawCenter, 0.45)

        // With exclusion (on-foot): center clearance recovers true open street (~0.80)!
        let (_, cleanCenter, _) = WorldModelV3Pipeline.compute3ZoneDepthClearance(
            depArr,
            semArr: semArr,
            excludeEgoProtagonist: true,
            egoProtagonistBox: protagonist
        )
        XCTAssertGreaterThan(cleanCenter, 0.75)
    }

    // MARK: - 6. Minimap Player Arrow Heading & Heading-Corrected GPS Turn

    func testMinimapNavigationArrowAndCorrectedTurn() throws {
        // Create synthetic 720x405 BGRA CVPixelBuffer with:
        // - Black disc at (0.125*720=90, 0.919*405=372) containing a white arrow pointing +30° (right of UP)
        // - Purple GPS route line going straight UP from arrow (0° -> relative turn MUST be -30° LEFT!)
        let w = 720, h = 405
        var pbOpt: CVPixelBuffer? = nil
        let status = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pbOpt)
        XCTAssertEqual(status, kCVReturnSuccess)
        let pb = try XCTUnwrap(pbOpt)
        CVPixelBufferLockBaseAddress(pb, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        // Fill neutral grey road background
        for y in 0..<h {
            let row = y * bpr
            for x in 0..<w {
                base[row + x * 4 + 0] = 120
                base[row + x * 4 + 1] = 120
                base[row + x * 4 + 2] = 120
                base[row + x * 4 + 3] = 255
            }
        }
        // Draw purple GPS route straight UP from (90, 355) to (90, 315) (x=88..92)
        for y in 315..<356 {
            let row = y * bpr
            for x in 88...92 {
                base[row + x * 4 + 0] = 210 // B
                base[row + x * 4 + 1] = 50  // G
                base[row + x * 4 + 2] = 190 // R
            }
        }
        // Draw circular black disc at (90, 372), radius 7, with white arrow pointing +30°
        let cx = 90.0, cy = 372.0, rMax = 6.3
        let rad = 30.0 * Double.pi / 180.0
        let ux = sin(rad), uy = -cos(rad)
        let vx = -uy, vy = ux
        for dy in -7...7 {
            for dx in -7...7 {
                let d2 = Double(dx * dx + dy * dy)
                if d2 > 49.0 { continue }
                let px = Int(cx) + dx, py = Int(cy) + dy
                let off = py * bpr + px * 4
                let du = (Double(dx) * ux + Double(dy) * uy) / rMax
                let dv = abs(Double(dx) * vx + Double(dy) * vy) / rMax
                let inTri = (du >= -0.22 && du <= 0.66) && (dv <= 0.56 * (0.66 - du) / 0.88)
                let lum: UInt8 = inTri ? 245 : 30
                base[off + 0] = lum
                base[off + 1] = lum
                base[off + 2] = lum
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        let nav = WorldModelV3Pipeline.scanMinimapNavigation(pb)
        XCTAssertTrue(nav.arrowDetected)
        XCTAssertLessThan(abs(WorldModelV3Pipeline.wrapDegrees180(nav.arrowHeadingDeg - 30.0)), 6.0)
        XCTAssertTrue(nav.gpsRouteDetected)
        XCTAssertEqual(nav.gpsRouteColor, "purple")
        XCTAssertLessThan(abs(nav.gpsHeadingDeg), 6.0)
        // Arrow is +30°, GPS is 0° -> heading-corrected turn MUST be ~ -30° (steer LEFT!)
        XCTAssertLessThan(abs(nav.correctedTurnDeg - (-30.0)), 8.0)
        XCTAssertLessThan(nav.correctedNavSteer, -0.35)
    }
}
