import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

/// Permanent Offline Real-Frame Safety Lint (`#2154`):
/// Runs REAL CoreML `VisionV31_ConvNeXtFemto` (DepthV2 on Apple Neural Engine) + REAL Metal `BEV V3.5b`
/// (`64x96x8`, `32m x ±12m`, 2-frame LK `Plane + Parallax`) end-to-end on compact version-controlled
/// real PS5 720p JPG sequences + paired recorded telemetry (`Fixtures/real_bev_frames/`), completely offline
/// with zero PS5 hardware required.
final class RealFrameOfflineLintTests: XCTestCase {

    // MARK: - Fixture Telemetry Schema

    private struct RecordedBEVRef: Decodable {
        let staticCells: Int?
        let farCells: Int?
        let overheadCells: Int?
        let parallaxCells: Int?
        let parallaxFrontMinM: Double?
        let cmdArcClearM: Double?
    }

    private struct RealFrameMeta: Decodable {
        let file: String
        let srcFrameIdx: Int
        let tSec: Double
        let dtSec: Double
        let s1State: String
        let egoSpeed: Double
        let flowMagMean: Double
        let flowYawRate: Double
        let flowDiv: Double
        let r2Norm: Double
        let l2Norm: Double
        let lxNorm: Double
        let lyNorm: Double
        let rxNorm: Double
        let ryNorm: Double
        let gpsTarget: Double
        let minimapVisible: Bool
        let camPitchEstDeg: Double
        let topdownProb: Double
        let recordedBev: RecordedBEVRef?
    }

    private struct FixtureBundleMeta: Decodable {
        let fixture: String
        let sourceClip: String
        let startFrame: Int
        let frameCount: Int
        let frames: [RealFrameMeta]
    }

    // MARK: - Shared Model & Preprocessor Cache (Loaded Once Across All Real-Frame Fixtures -> <2s Total!)

    private static let modelLock = NSLock()
    private static var cachedVisionModel: MLModel?
    private static var cachedModelTag: String = "dav2"
    private static var cachedPreprocessor: V3MetalVisionPreprocessor?

    private static var repoRootURL: URL {
        // Tests/PS5GeminiAgentTests/RealFrameOfflineLintTests.swift -> repo root
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // PS5GeminiAgentTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // PS5AIStudio
    }

    private static var fixturesRootURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/real_bev_frames", isDirectory: true)
    }

    private static func loadVisionModelAndPreprocessor() throws -> (MLModel, String, V3MetalVisionPreprocessor) {
        modelLock.lock()
        defer { modelLock.unlock() }
        if let m = cachedVisionModel, let p = cachedPreprocessor {
            return (m, cachedModelTag, p)
        }
        let fm = FileManager.default
        let candidates: [(URL, String)] = [
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto_DepthV2.mlmodelc", isDirectory: true), "dav2"),
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), "dav2"),
            (repoRootURL.appendingPathComponent("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), "v31_baseline")
        ]
        guard let found = candidates.first(where: { fm.fileExists(atPath: $0.0.path) }) else {
            throw XCTSkip("VisionV31_ConvNeXtFemto.mlmodelc not present under world_model/v33_trained/")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let model = try MLModel(contentsOf: found.0, configuration: cfg)
        let prep = V3MetalVisionPreprocessor()
        cachedVisionModel = model
        cachedModelTag = found.1
        cachedPreprocessor = prep
        return (model, found.1, prep)
    }

    private func decodeJPEGToBGRAPixelBuffer(url: URL) throws -> CVPixelBuffer {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "RealFrameOfflineLint", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Failed to decode JPEG fixture at \(url.path)"
            ])
        }
        let w = cgImage.width
        let h = cgImage.height
        var pbOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
        guard st == kCVReturnSuccess, let pb = pbOpt else {
            throw NSError(domain: "RealFrameOfflineLint", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "CVPixelBufferCreate failed (\(st))"
            ])
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            throw NSError(domain: "RealFrameOfflineLint", code: 3, userInfo: [NSLocalizedDescriptionKey: "Nil base address"])
        }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: base,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bpr,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw NSError(domain: "RealFrameOfflineLint", code: 4, userInfo: [NSLocalizedDescriptionKey: "CGContext init failed"])
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return pb
    }

    private func assertFiniteSnapshot(_ snap: V3BEV25cmSnapshot, label: String) {
        let scalars: [(String, Double)] = [
            ("frontStaticMax", snap.frontStaticMax),
            ("leftClearM", snap.leftClearM),
            ("rightClearM", snap.rightClearM),
            ("bestFwdClearM", snap.bestFwdClearM),
            ("bestRevClearM", snap.bestRevClearM),
            ("bevGpuMs", snap.bevGpuMs),
            ("vHorPx", snap.vHorPx),
            ("kScale", snap.kScale),
            ("minTtcSec", snap.minTtcSec),
            ("pitchDeg", snap.pitchDeg),
            ("cmdArcClearM", snap.cmdArcClearM),
            ("dwaHorizonM", snap.dwaHorizonM),
            ("bestArcSteer", snap.bestArcSteer),
            ("bevRangeM", snap.bevRangeM),
            ("bevHalfWidthM", snap.bevHalfWidthM),
            ("parallaxFrontMinM", snap.parallaxFrontMinM),
            ("parallaxResidualPxP90", snap.parallaxResidualPxP90),
            ("voxelConfidenceGain", snap.voxelConfidenceGain)
        ]
        for (name, val) in scalars {
            XCTAssertTrue(val.isFinite, "[\(label)] \(name) must be finite (got \(val))")
        }
        XCTAssertTrue(snap.fwdArcClearM.allSatisfy(\.isFinite), "[\(label)] fwdArcClearM must contain 0 NaN/Inf")
        XCTAssertTrue(snap.revArcClearM.allSatisfy(\.isFinite), "[\(label)] revArcClearM must contain 0 NaN/Inf")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(snap.toDictionary()), "[\(label)] snapshot JSON must be valid")
    }

    private func runRealFixture(_ fixtureName: String) throws -> (FixtureBundleMeta, [V3BEV25cmSnapshot], [Double]) {
        let (visModel, depthTag, prep) = try Self.loadVisionModelAndPreprocessor()
        let fdir = Self.fixturesRootURL.appendingPathComponent(fixtureName, isDirectory: true)
        let metaURL = fdir.appendingPathComponent("meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            XCTFail("Missing real-frame fixture meta.json at \(metaURL.path)")
            throw NSError(domain: "RealFrameOfflineLint", code: 10, userInfo: nil)
        }
        let meta = try JSONDecoder().decode(FixtureBundleMeta.self, from: Data(contentsOf: metaURL))
        XCTAssertGreaterThanOrEqual(meta.frames.count, 4, "[\(fixtureName)] fixture must contain >= 4 consecutive real frames")

        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive, "Metal BEV V3.5b sensor must initialize cleanly: \(sensor.metalInitError ?? "")")

        var snaps: [V3BEV25cmSnapshot] = []
        var kernelMs: [Double] = []
        snaps.reserveCapacity(meta.frames.count)
        kernelMs.reserveCapacity(meta.frames.count)

        let baseTs = 100.0
        for (idx, fm) in meta.frames.enumerated() {
            let jpgURL = fdir.appendingPathComponent(fm.file)
            let pb = try decodeJPEGToBGRAPixelBuffer(url: jpgURL)
            guard let prepRes = prep.preprocess(pixelBuffer: pb) else {
                XCTFail("[\(fixtureName)] V3MetalVisionPreprocessor returned nil on \(fm.file)")
                throw NSError(domain: "RealFrameOfflineLint", code: 11, userInfo: nil)
            }
            let visIn = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(multiArray: prepRes.imgArray)
            ])
            let visOut = try visModel.prediction(from: visIn)
            let depthArr = visOut.featureValue(for: "depth")?.multiArrayValue
            let semArr = visOut.featureValue(for: "sem_logits")?.multiArrayValue
            let detHmArr = visOut.featureValue(for: "det_hm_logits")?.multiArrayValue
            let detWhArr = visOut.featureValue(for: "det_wh")?.multiArrayValue
            XCTAssertNotNil(depthArr, "[\(fixtureName)] VisionV31 must output depth")
            XCTAssertNotNil(semArr, "[\(fixtureName)] VisionV31 must output sem_logits")

            let snap = sensor.update(
                depthArr: depthArr,
                semArr: semArr,
                detHmArr: detHmArr,
                detWhArr: detWhArr,
                camPitchNorm: 0.0,
                egoSpeed: fm.egoSpeed,
                flowMagMean: fm.flowMagMean,
                flowYawRate: fm.flowYawRate,
                flowDiv: fm.flowDiv,
                r2Norm: fm.r2Norm,
                l2Norm: fm.l2Norm,
                gpsTarget: fm.gpsTarget,
                dtSec: max(0.016, fm.dtSec),
                nowTs: baseTs + Double(idx) * max(0.016, fm.dtSec),
                pixelBuffer: pb,
                minimapVisible: fm.minimapVisible,
                arrowHeadingDeg: 0.0,
                arrowDetected: fm.minimapVisible,
                modelDepthVersion: depthTag,
                isWanted: false,
                hasMinimapWaterHint: false,
                destInMinimap: false,
                destDistNorm: 1.0,
                destBearing: 0.0,
                lxNorm: fm.lxNorm,
                crashImpact: 0.0,
                isStuckRev: false,
                lyNorm: fm.lyNorm,
                rxNorm: fm.rxNorm,
                ryNorm: fm.ryNorm,
                camPitchEstDeg: fm.camPitchEstDeg,
                topdownProb: fm.topdownProb
            )
            assertFiniteSnapshot(snap, label: "\(fixtureName)#\(idx)")
            XCTAssertEqual(snap.bevSubVersion, "3.7-persistent-64m")
            XCTAssertEqual(snap.bevRangeM, 32.0, accuracy: 1e-6)
            XCTAssertEqual(snap.bevRearRangeM, 12.0, accuracy: 1e-6)
            XCTAssertEqual(snap.bevHalfWidthM, 12.0, accuracy: 1e-6)
            snaps.append(snap)
            kernelMs.append(sensor.lastKernelGpuMs)
        }
        return (meta, snaps, kernelMs)
    }

    // MARK: - Fixture 1: Real Parked Open-Lot Stationary (`P1 #1B` + `P1 #2` Gate)

    func testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap() throws {
        let (_, snaps, kms) = try runRealFixture("01_open_lot_stationary")
        let last = try XCTUnwrap(snaps.last)
        let warmGpuSorted = snaps.dropFirst().map(\.bevGpuMs).sorted()
        let p50WarmGpu = warmGpuSorted[warmGpuSorted.count / 2]
        let p95WarmGpu = warmGpuSorted[min(warmGpuSorted.count - 1, Int((Double(warmGpuSorted.count - 1) * 0.95).rounded()))]
        let p50Kernel = kms.sorted()[kms.count / 2]

        print(String(
            format: "[LINT Fixture 1: open_lot_stationary] st=%d far=%d ov=%d par=%d pMin=%.2fm orb=%@ warmGpuP50=%.2fms warmGpuP95=%.2fms kernelP50=%.2fms",
            last.staticCells, last.farCells, last.overheadCells, last.parallaxCells,
            last.parallaxFrontMinM, last.orbitalParallaxActive ? "true" : "false", p50WarmGpu, p95WarmGpu, p50Kernel
        ))

        for (i, s) in snaps.enumerated() {
            XCTAssertEqual(s.parallaxCells, 0, "Stationary open-lot frame #\(i) MUST have 0 parallaxCells (got \(s.parallaxCells))")
            XCTAssertGreaterThanOrEqual(s.parallaxFrontMinM, 90.0, "Stationary open-lot frame #\(i) MUST have parallaxFrontMinM >= 90m (got \(s.parallaxFrontMinM))")
            XCTAssertFalse(s.orbitalParallaxActive, "Stationary rx=0 frame #\(i) MUST NOT activate orbitalParallaxActive")
            XCTAssertLessThanOrEqual(s.overheadCells, 350, "P1 #2 overhead flood regression on frame #\(i): overheadCells=\(s.overheadCells) > 350")
        }
        XCTAssertLessThanOrEqual(p50WarmGpu, 2.00, "BEV V3.7.2 warm GPU P50 latency must stay <= 2.00 ms (got \(p50WarmGpu) ms)")
        XCTAssertLessThanOrEqual(p95WarmGpu, 2.15, "BEV V3.7.2 warm GPU P95 latency must stay <= 2.15 ms (got \(p95WarmGpu) ms)")
    }

    // MARK: - Fixture 2: Real Open-Street Clean Driving (`Clear Corridor` + `highSpeedVeto` Gate)

    func testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto() throws {
        let (_, snaps, kms) = try runRealFixture("02_open_street_clean_driving")
        let last = try XCTUnwrap(snaps.last)
        let minCmdClear = snaps.dropFirst().map(\.cmdArcClearM).min() ?? last.cmdArcClearM
        let minParFront = snaps.map(\.parallaxFrontMinM).min() ?? 99.0
        let warmGpuSorted = snaps.dropFirst().map(\.bevGpuMs).sorted()
        let p50WarmGpu = warmGpuSorted[warmGpuSorted.count / 2]
        let p95WarmGpu = warmGpuSorted[min(warmGpuSorted.count - 1, Int((Double(warmGpuSorted.count - 1) * 0.95).rounded()))]
        let p50Kernel = kms.sorted()[kms.count / 2]

        print(String(
            format: "[LINT Fixture 2: open_street_clean] cmdClearMin=%.2fm bestClear=%.2fm par=%d pMin=%.2fm st=%d far=%d ov=%d warmGpuP50=%.2fms warmGpuP95=%.2fms kernelP50=%.2fms",
            minCmdClear, last.bestFwdClearM, last.parallaxCells, minParFront,
            last.staticCells, last.farCells, last.overheadCells, p50WarmGpu, p95WarmGpu, p50Kernel
        ))

        XCTAssertGreaterThanOrEqual(minCmdClear, 6.0, "Open sunlit Barcelo avenue MUST stay unblocked (min cmdArcClearM=\(minCmdClear)m < 6.0m)")
        XCTAssertGreaterThanOrEqual(minParFront, 3.5, "Open avenue MUST NOT trigger phantom close parallax brake (min parallaxFrontMinM=\(minParFront)m < 3.5m)")
        for (i, s) in snaps.enumerated() {
            XCTAssertFalse(s.orbitalParallaxActive, "STRICT highSpeedVeto violated on open-street frame #\(i) (egoSpeed>=0.38)")
            XCTAssertFalse(s.parallaxFusionActive, "STRICT highSpeedVeto violated: parallaxFusionActive=true on frame #\(i)")
        }
        XCTAssertLessThanOrEqual(p50WarmGpu, 2.00, "Open-street BEV V3.7.2 warm GPU P50 must stay <= 2.00 ms (got \(p50WarmGpu) ms)")
        XCTAssertLessThanOrEqual(p95WarmGpu, 2.15, "Open-street BEV V3.7.2 warm GPU P95 must stay <= 2.15 ms (got \(p95WarmGpu) ms)")
    }

    // MARK: - Fixture 3: Real Moving Fence / Sliding Gate / Wall Approach (`Plane + Parallax` Gate)

    func testFixture3FenceWallApproachRealMetalPlaneParallaxDetection() throws {
        let (_, snaps, kms) = try runRealFixture("03_fence_wall_approach")
        let maxParCells = snaps.map(\.parallaxCells).max() ?? 0
        let maxStaticCells = snaps.map(\.staticCells).max() ?? 0
        let maxResP90 = snaps.map(\.parallaxResidualPxP90).max() ?? 0.0
        let warmGpuSorted = snaps.dropFirst().map(\.bevGpuMs).sorted()
        let p50WarmGpu = warmGpuSorted[warmGpuSorted.count / 2]
        let p95WarmGpu = warmGpuSorted[min(warmGpuSorted.count - 1, Int((Double(warmGpuSorted.count - 1) * 0.95).rounded()))]
        let p50Kernel = kms.sorted()[kms.count / 2]

        print(String(
            format: "[LINT Fixture 3: fence_wall_approach] maxPar=%d maxSt=%d maxResP90=%.2fpx warmGpuP50=%.2fms warmGpuP95=%.2fms kernelP50=%.2fms",
            maxParCells, maxStaticCells, maxResP90, p50WarmGpu, p95WarmGpu, p50Kernel
        ))

        XCTAssertGreaterThan(maxParCells, 0, "Real 2-frame Metal Plane+Parallax MUST detect sliding metal gate / wall approach (got maxParCells=0)")
        XCTAssertGreaterThan(maxStaticCells, 0, "Real fence/wall approach MUST populate staticCells")
        XCTAssertLessThanOrEqual(p50WarmGpu, 2.00, "Fence-approach BEV V3.7.2 warm GPU P50 must stay <= 2.00 ms (got \(p50WarmGpu) ms)")
        XCTAssertLessThanOrEqual(p95WarmGpu, 2.15, "Fence-approach BEV V3.7.2 warm GPU P95 must stay <= 2.15 ms (got \(p95WarmGpu) ms)")
    }

    // MARK: - Fixture 4: UI Hygiene Static Source Lint (`0` `.pickerStyle(.segmented)` in Sources/)

    func testFixture4UIHygieneZeroSegmentedPickers() throws {
        let sourcesDir = Self.repoRootURL.appendingPathComponent("Sources/PS5GeminiAgent", isDirectory: true)
        guard let enumerator = FileManager.default.enumerator(
            at: sourcesDir,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            XCTFail("Failed to enumerate \(sourcesDir.path)")
            return
        }
        var violations: [String] = []
        var scannedFiles = 0
        for case let fileURL as URL in enumerator {
            guard fileURL.pathExtension == "swift" else { continue }
            scannedFiles += 1
            let content = try String(contentsOf: fileURL, encoding: .utf8)
            var inBlockComment = false
            for (lineIdx, rawLine) in content.components(separatedBy: .newlines).enumerated() {
                var line = rawLine
                if inBlockComment {
                    if let endRange = line.range(of: "*/") {
                        line = String(line[endRange.upperBound...])
                        inBlockComment = false
                    } else {
                        continue
                    }
                }
                while let startRange = line.range(of: "/*") {
                    if let endRange = line.range(of: "*/", range: startRange.upperBound..<line.endIndex) {
                        line.removeSubrange(startRange.lowerBound..<endRange.upperBound)
                    } else {
                        line = String(line[..<startRange.lowerBound])
                        inBlockComment = true
                        break
                    }
                }
                if let slashRange = line.range(of: "//") {
                    line = String(line[..<slashRange.lowerBound])
                }
                if line.contains(".pickerStyle(.segmented)") {
                    let rel = fileURL.path.replacingOccurrences(of: Self.repoRootURL.path + "/", with: "")
                    violations.append("\(rel):\(lineIdx + 1): \(rawLine.trimmingCharacters(in: .whitespaces))")
                }
            }
        }
        print("[LINT Fixture 4: ui_hygiene] scannedSwiftFiles=\(scannedFiles) segmentedPickerViolations=\(violations.count)")
        XCTAssertGreaterThan(scannedFiles, 10, "Must scan executable Swift sources")
        XCTAssertTrue(violations.isEmpty, "Forbidden .pickerStyle(.segmented) found in Sources/ (causes macOS Tahoe NSSegmentedControl crash):\n\(violations.joined(separator: "\n"))")
    }
}
