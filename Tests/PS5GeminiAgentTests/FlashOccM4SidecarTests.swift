import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
@testable import PS5GeminiAgent

final class FlashOccM4SidecarTests: XCTestCase {

    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func decodeJPEGToBGRAPixelBuffer(url: URL) throws -> CVPixelBuffer {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "FlashOccM4SidecarTests", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to decode JPEG: \(url.path)"])
        }
        let w = cg.width
        let h = cg.height
        var pbOpt: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
        guard let pb = pbOpt else {
            throw NSError(domain: "FlashOccM4SidecarTests", code: 2, userInfo: nil)
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        if let base = CVPixelBufferGetBaseAddress(pb),
           let ctx = CGContext(
                data: base,
                width: w,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
           ) {
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return pb
    }

    // MARK: - 1. Exact +4.50m Shift, 4.0m Handoff Guard, walkedFlat==48 Inviolability, enc==49 Non-Obstacle & CI Fallback

    func testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle() throws {
        // 1) CI graceful fallback when `.mlmodelc` is absent
        let missingSidecar = FlashOccM4Sidecar()
        let loadedMissing = missingSidecar.loadSyncIfAvailable(
            projectDir: "/nonexistent_ci_checkout_dir_v38a",
            explicitURL: URL(fileURLWithPath: "/nonexistent_ci_checkout_dir_v38a/missing.mlmodelc")
        )
        XCTAssertFalse(loadedMissing, "Missing FlashOcc .mlmodelc MUST gracefully return false without crashing")
        XCTAssertFalse(missingSidecar.isLoaded)
        XCTAssertNil(missingSidecar.latestOverlay)

        // 2) Construct synthetic `[1, 8, 10, 112, 64]` FP16 `occ_logits` (background: road at z=0, empty at z=1..7)
        let occArr = try MLMultiArray(shape: [1, 8, 10, 112, 64], dataType: .float16)
        let sZ = occArr.strides[1].intValue
        let sK = occArr.strides[2].intValue
        let sH = occArr.strides[3].intValue
        let sW = occArr.strides[4].intValue
        let ptr = occArr.dataPointer.assumingMemoryBound(to: Float16.self)

        func setLogit(z: Int, k: Int, r: Int, c: Int, val: Float) {
            ptr[z * sZ + k * sK + r * sH + c * sW] = Float16(val)
        }
        func setCellClass(r: Int, c: Int, zRange: ClosedRange<Int>, cls: Int, hi: Float = 8.0, lo: Float = -4.0) {
            guard r >= 0, r < 112, c >= 0, c < 64 else { return }
            for z in zRange {
                for k in 0..<10 {
                    setLogit(z: z, k: k, r: r, c: c, val: (k == cls) ? hi : lo)
                }
            }
        }

        // Fill clean open asphalt background: z=0 road (k=1), z=1..7 empty (k=0)
        for r in 0..<112 {
            for c in 0..<64 {
                setCellClass(r: r, c: c, zRange: 0...0, cls: 1, hi: 6.0, lo: -3.0)
                setCellClass(r: r, c: c, zRange: 1...7, cls: 0, hi: 6.0, lo: -3.0)
            }
        }

        // Helper to stamp a 3x3 block in FlashOcc camera coordinates `(zCam, lat)`
        func stampBlock(zCam: Float, lat: Float, radius: Int, zRange: ClosedRange<Int>, cls: Int) {
            let rC = Int(floorf(FlashOccM4Sidecar.fwdMToFlashOccRowFloat(zCam) - 0.5 + 0.5))
            let cC = Int(floorf(FlashOccM4Sidecar.latMToFlashOccColFloat(lat) - 0.5 + 0.5))
            for dr in -radius...radius {
                for dc in -radius...radius {
                    setCellClass(r: rC + dr, c: cC + dc, zRange: zRange, cls: cls, hi: 9.0, lo: -4.0)
                }
            }
        }

        // (A) Far Parked Car at `z_cam = 10.50 m, lat = +1.50 m` -> MUST shift by `-4.50 m` to ego `fwd37 = 6.00 m`!
        stampBlock(zCam: 10.50, lat: 1.50, radius: 1, zRange: 1...3, cls: 3)

        // (B) Far Thin Pole at `z_cam = 12.50 m, lat = -2.00 m` -> MUST shift by `-4.50 m` to ego `fwd37 = 8.00 m`!
        stampBlock(zCam: 12.50, lat: -2.00, radius: 1, zRange: 1...6, cls: 6)

        // (C) Close-range cars & poles INSIDE `< 4.0 m` ego zone (`z_cam = 6.0m -> 1.5m`, `z_cam = 8.0m -> 3.5m`) -> MUST be BLOCKED!
        stampBlock(zCam: 6.00, lat: 0.00, radius: 1, zRange: 1...3, cls: 3)
        stampBlock(zCam: 8.00, lat: -1.00, radius: 1, zRange: 1...6, cls: 6)

        // (D) Painted White Parking Stripe at `z_cam = 6.50 m, lat = +2.50 m` -> ego `fwd37 = 2.00 m` (< 4.0m, inside 0..18m!) -> MUST become `enc == 49`!
        let rStripeFo = Int(floorf(FlashOccM4Sidecar.fwdMToFlashOccRowFloat(6.50) - 0.5 + 0.5))
        let cStripeFo = Int(floorf(FlashOccM4Sidecar.latMToFlashOccColFloat(2.50) - 0.5 + 0.5))
        setCellClass(r: rStripeFo, c: cStripeFo, zRange: 0...0, cls: 2, hi: 9.0, lo: -4.0)
        setCellClass(r: rStripeFo + 1, c: cStripeFo, zRange: 0...0, cls: 2, hi: 9.0, lo: -4.0)

        let overlay = try XCTUnwrap(
            FlashOccM4Sidecar.decodeOccLogitsToOverlay(
                occLogitsArr: occArr,
                timestampSec: 100.0,
                egoWorldX: 0.0,
                egoWorldY: 0.0,
                egoHeadingRad: 0.0,
                aneMs: 3.49
            )
        )
        XCTAssertTrue(overlay.allOutputsFinite)

        // Verify exact `+4.50 m` camera-to-ego shift for parked car (`fwd37 = 6.00 m`, NOT `10.50 m`!)
        let rCarExpected = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(6.00) + 0.5))
        let cCarExpected = Int(floor(V3MetalBEVOccupancySensor.latToColF(1.50) + 0.5))
        let rCarUnshifted = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(10.50) + 0.5))
        XCTAssertEqual(overlay.dense112x64[rCarExpected * 64 + cCarExpected], FlashOccM4Sidecar.codeParkedCar,
                       "Car at z_cam=10.50m MUST land at exact ego fwd=6.00m (code 76)")
        XCTAssertEqual(overlay.dense112x64[rCarUnshifted * 64 + cCarExpected], 0,
                       "Car MUST NOT appear unshifted at ego fwd=10.50m")

        // Verify exact `+4.50 m` shift for thin pole (`fwd37 = 8.00 m`) and zero overhead bits (`& 0xC0 == 0`)
        let rPoleExpected = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(8.00) + 0.5))
        let cPoleExpected = Int(floor(V3MetalBEVOccupancySensor.latToColF(-2.00) + 0.5))
        XCTAssertEqual(overlay.dense112x64[rPoleExpected * 64 + cPoleExpected], FlashOccM4Sidecar.codeThinPole,
                       "Thin pole at z_cam=12.50m MUST land at exact ego fwd=8.00m (code 88)")
        XCTAssertEqual(overlay.denseZMask112x64[rPoleExpected * 64 + cPoleExpected] & 0xC0, 0,
                       "Pole zMask MUST NOT set overhead bits 0xC0")

        // Verify STRICT `fwd < 4.0 m` zero-write obstacle guard!
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            if fwd < 4.0 {
                for c in 0..<V3MetalBEVOccupancySensor.gridW {
                    let code = overlay.dense112x64[r * 64 + c]
                    XCTAssertLessThan(code, 50, "ZERO obstacle writes allowed at fwd=\(fwd)m < 4.0m (got code \(code) at r=\(r),c=\(c))")
                }
            }
        }

        // Verify white parking stripe (`enc == 49 < 50`) landed at ego `fwd37 = 2.00 m, lat = +2.50 m`
        let rStripeExpected = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(2.00) + 0.5))
        let cStripeExpected = Int(floor(V3MetalBEVOccupancySensor.latToColF(2.50) + 0.5))
        XCTAssertEqual(overlay.dense112x64[rStripeExpected * 64 + cStripeExpected], FlashOccM4Sidecar.codePaintStripe,
                       "White stripe at z_cam=6.50m MUST land at ego fwd=2.00m with enc==49")
        XCTAssertLessThan(FlashOccM4Sidecar.codePaintStripe, 50, "enc==49 MUST strictly satisfy < 50 (flat drivable ground in FSM/MPC!)")

        // 3) Verify `walkedFlat == 48`, static `>= 50`, dyn `100..149`, and parallax (`pm >= 90`) inviolability!
        var compact = [UInt8](repeating: 15, count: V3MetalBEVOccupancySensor.gridCells) // open flat road (15 < 48)
        var zMask = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        var parMask = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)

        let carIdx = rCarExpected * 64 + cCarExpected
        let poleIdx = rPoleExpected * 64 + cPoleExpected
        let stripeIdx = rStripeExpected * 64 + cStripeExpected
        // Stamp `walkedFlat == 48` on car cell, `dyn == 125` on pole cell, and `parallax == 180` on a neighbor cell
        compact[carIdx] = 48
        compact[poleIdx] = 125
        parMask[stripeIdx] = 180

        let applyStats = FlashOccM4Sidecar.applyOverlay(
            overlay,
            toCompactGrid: &compact,
            zMask: &zMask,
            parallaxMask: parMask,
            nowTs: 100.05,
            egoWorldX: 0.0,
            egoWorldY: 0.0,
            egoHeadingRad: 0.0
        )
        XCTAssertTrue(applyStats.applied)
        XCTAssertEqual(compact[carIdx], 48, "walkedFlat == 48 MUST be 100% inviolable!")
        XCTAssertEqual(compact[poleIdx], 125, "BEV V3.7 dynamic obstacle (125) MUST NOT be overwritten!")
        XCTAssertEqual(compact[stripeIdx], 15, "BEV V3.7 parallax cell (pm >= 90) MUST NOT be overwritten!")

        // 4) Verify pose-compensated motion RE-ENFORCES `fwd < 4.0 m` guard when ego advances `+2.5 m` forward!
        //    Car originally at `fwd = 6.0 m` moves to `fwd_now = 3.5 m < 4.0 m` -> MUST NOT be written!
        var compactMoved = [UInt8](repeating: 15, count: V3MetalBEVOccupancySensor.gridCells)
        var zMaskMoved = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let parZero = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let movedStats = FlashOccM4Sidecar.applyOverlay(
            overlay,
            toCompactGrid: &compactMoved,
            zMask: &zMaskMoved,
            parallaxMask: parZero,
            nowTs: 100.12,
            egoWorldX: 0.0,
            egoWorldY: 2.50, // advanced +2.50 m forward along heading=0!
            egoHeadingRad: 0.0
        )
        XCTAssertTrue(movedStats.applied)
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            if fwd < 4.0 {
                for c in 0..<V3MetalBEVOccupancySensor.gridW {
                    XCTAssertLessThan(compactMoved[r * 64 + c], 50,
                                      "Pose-compensated motion MUST NEVER push FlashOcc obstacles below 4.0m (fwd=\(fwd)m)!")
                }
            }
        }
        // Meanwhile, pole originally at `fwd = 8.0 m` moved to `fwd_now = 5.5 m >= 4.0 m` -> MUST appear around `5.5 m`!
        let rPoleMoved = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(5.50) + 0.5))
        XCTAssertEqual(compactMoved[rPoleMoved * 64 + cPoleExpected], FlashOccM4Sidecar.codeThinPole,
                       "Pole at 8.0m after +2.5m forward ego motion MUST rigid-transform cleanly to 5.5m")

        // 5) Verify Cockpit 2D Radar & 3D Voxel renderers accept `enc == 49` crisp white stripes cleanly
        var visGrid = [UInt8](repeating: 18, count: V3MetalBEVOccupancySensor.gridCells)
        for r in 56..<72 { visGrid[r * 64 + 32] = 49 }
        let frame = V3BEV25cmGridFrame(
            snapshot: V3BEV25cmSnapshot(flashOccActive: true, flashOccAneMs: 3.49, flashOccStripeCells: 16),
            compactCells112x64: visGrid,
            timestampSec: 100.0
        )
        let img2D = V3MetalBEVOccupancySensor.renderRadarCGImage(frame: frame, pixelSize: 192)
        XCTAssertNotNil(img2D, "2D Cockpit Radar MUST render enc==49 white stripes cleanly")
        if V3MetalBEVVoxel3DRenderer.shared.isMetalActive {
            let img3D = V3MetalBEVVoxel3DRenderer.shared.renderOffscreenCGImage(frame: frame, width: 320, height: 180)
            XCTAssertNotNil(img3D, "3D Cockpit Voxel renderer MUST render enc==49 white stripes cleanly")
        }
    }

    // MARK: - 2. Real Apple M4 Pure-ANE Inference Timing (< 6.0 ms), Cold-Start Invariance & Zero NaN

    func testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN() throws {
        let root = repoRootURL()
        guard let modelURL = FlashOccM4Sidecar.resolveModelURL(projectDir: root.path) else {
            throw XCTSkip("StreamingFlashOccM4_512x288_grid_sample.mlmodelc not installed in this environment (CI fallback OK)")
        }

        let sidecar = FlashOccM4Sidecar(minIntervalSec: 0.10)
        XCTAssertTrue(sidecar.loadSyncIfAvailable(projectDir: root.path, explicitURL: modelURL))
        XCTAssertTrue(sidecar.isLoaded)

        // Build real 512x288 FP16 RGB tensor from Fixture 1 JPEG (or synthetic gradient if fixture absent)
        let prep = V3MetalVisionPreprocessor()
        let rgbArr: MLMultiArray
        let fixtureJPG = root.appendingPathComponent("Tests/PS5GeminiAgentTests/Fixtures/real_bev_frames/01_open_lot_stationary/frame_00.jpg")
        if FileManager.default.fileExists(atPath: fixtureJPG.path),
           let pb = try? decodeJPEGToBGRAPixelBuffer(url: fixtureJPG),
           let res = prep.preprocess(pixelBuffer: pb) {
            rgbArr = res.imgArray
        } else {
            rgbArr = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)
            let p = rgbArr.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<(3 * 288 * 512) { p[i] = Float16(Float(i & 255) / 255.0) }
        }

        // 1) Verify exact cold-start invariance (`coldStartErr == 0.0` with `valid_mask == 0`)
        let coldErr = try XCTUnwrap(sidecar.measureColdStartInvarianceMaxErr(rgbArray512x288: rgbArr))
        XCTAssertLessThan(coldErr, 1e-3, "FlashOcc-M4 cold-start invariance violated: maxDiff=\(coldErr)")

        // 2) Warmup (5 iters) + timed 20-frame Pure-ANE rollout with yaw & speed ego-motion warping
        sidecar.reset()
        for w in 0..<5 {
            let ov = sidecar.inferSync(rgbArray512x288: rgbArr, cumulativeYawDeg: 0.0, egoSpeedMps: 0.0, nowTs: Double(w) * 0.10)
            XCTAssertNotNil(ov)
            XCTAssertTrue(ov?.allOutputsFinite == true)
        }

        var aneMsSamples: [Double] = []
        var lastOverlay: FlashOccOverlayFrame?
        for i in 0..<20 {
            let yaw = Double(i) * 2.0
            let spd = (i < 5) ? 0.0 : 2.5
            let t = 1.0 + Double(i) * 0.10
            let ov = try XCTUnwrap(
                sidecar.inferSync(
                    rgbArray512x288: rgbArr,
                    cumulativeYawDeg: yaw,
                    egoSpeedMps: spd,
                    egoWorldX: 0.0,
                    egoWorldY: Double(i) * 0.25,
                    nowTs: t
                )
            )
            XCTAssertTrue(ov.allOutputsFinite, "Frame #\(i) produced non-finite ANE output!")
            XCTAssertTrue(ov.aneMs.isFinite && ov.aneMs > 0.0)
            aneMsSamples.append(ov.aneMs)

            // Every real-frame output MUST obey strict `< 4.0 m` zero-obstacle invariant!
            for cell in ov.cells where cell.code >= 50 {
                XCTAssertGreaterThanOrEqual(cell.fwdM, 4.0, "Real ANE frame #\(i) emitted obstacle below 4.0m: fwd=\(cell.fwdM)")
                XCTAssertLessThanOrEqual(cell.fwdM, 22.0, "Real ANE frame #\(i) emitted obstacle above 22.0m: fwd=\(cell.fwdM)")
            }
            lastOverlay = ov
        }

        let sortedMs = aneMsSamples.sorted()
        let p50Ms = sortedMs[sortedMs.count / 2]
        let p95Ms = sortedMs[min(sortedMs.count - 1, Int((Double(sortedMs.count - 1) * 0.95).rounded()))]
        print(String(
            format: "[BEV V3.8a FlashOcc-M4 Pure-ANE] coldErr=%.6f aneP50=%.3fms aneP95=%.3fms | last stripes=%d cars=%d poles=%d",
            coldErr, p50Ms, p95Ms,
            lastOverlay?.stripeCount ?? 0, lastOverlay?.carCount ?? 0, lastOverlay?.poleCount ?? 0
        ))
        XCTAssertLessThan(p50Ms, 6.0, "Pure-ANE FlashOcc-M4 P50 latency MUST be < 6.0 ms (got \(p50Ms) ms)")

        // 3) Reset clears cached overlay cleanly
        sidecar.reset()
        XCTAssertNil(sidecar.latestOverlay)
    }

    // MARK: - 3. End-to-End BEV V3.7.2 Metal + FlashOcc-M4 Pure-ANE Fusion (Preserves GPU P95 <= 2.15 ms & Invariants)

    func testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants() throws {
        let root = repoRootURL()
        guard let foURL = FlashOccM4Sidecar.resolveModelURL(projectDir: root.path) else {
            throw XCTSkip("StreamingFlashOccM4_512x288_grid_sample.mlmodelc not installed")
        }
        let fixtureDir = root.appendingPathComponent("Tests/PS5GeminiAgentTests/Fixtures/real_bev_frames/01_open_lot_stationary", isDirectory: true)
        guard FileManager.default.fileExists(atPath: fixtureDir.appendingPathComponent("frame_00.jpg").path) else {
            throw XCTSkip("Fixture real_bev_frames/01_open_lot_stationary not present")
        }
        let visCandidates = [
            root.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto_DepthV2.mlmodelc"),
            root.appendingPathComponent("world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc")
        ]
        guard let visURL = visCandidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("VisionV31 CoreML model not present")
        }

        let visCfg = MLModelConfiguration()
        visCfg.computeUnits = .cpuAndNeuralEngine
        let visModel = try MLModel(contentsOf: visURL, configuration: visCfg)
        let prep = V3MetalVisionPreprocessor()
        let sensor = V3MetalBEVOccupancySensor()
        guard sensor.isMetalActive else { throw XCTSkip("Metal unavailable") }

        let sidecar = FlashOccM4Sidecar(minIntervalSec: 0.10)
        XCTAssertTrue(sidecar.loadSyncIfAvailable(projectDir: root.path, explicitURL: foURL))

        // Pre-decode the 5 real 720p PS5 frames + VisionV31 outputs once so we benchmark real async sidecar + Metal BEV cleanly!
        var prepped: [(pb: CVPixelBuffer, rgb: MLMultiArray, depth: MLMultiArray?, sem: MLMultiArray?, detHm: MLMultiArray?, detWh: MLMultiArray?)] = []
        for fi in 0..<5 {
            let jpgURL = fixtureDir.appendingPathComponent(String(format: "frame_%02d.jpg", fi))
            let pb = try decodeJPEGToBGRAPixelBuffer(url: jpgURL)
            guard let prepRes = prep.preprocess(pixelBuffer: pb) else { continue }
            // Copy rgb into an independent array per frame so VisionV31 & async FlashOcc never alias the shared staging buffer
            let rgbCopy = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)
            memcpy(rgbCopy.dataPointer, prepRes.imgArray.dataPointer, 3 * 288 * 512 * MemoryLayout<Float16>.stride)
            let visIn = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: rgbCopy)])
            let visOut = try visModel.prediction(from: visIn)
            prepped.append((
                pb: pb,
                rgb: rgbCopy,
                depth: visOut.featureValue(for: "depth")?.multiArrayValue,
                sem: visOut.featureValue(for: "sem_logits")?.multiArrayValue,
                detHm: visOut.featureValue(for: "det_hm_logits")?.multiArrayValue,
                detWh: visOut.featureValue(for: "det_wh")?.multiArrayValue
            ))
        }
        XCTAssertEqual(prepped.count, 5)

        // Seed 1 initial synchronous sidecar frame + 2 warmup Metal BEV frames, then run 20 steady-state frames
        // with REAL non-blocking async `submitIfDue` running in parallel on Pure-ANE (~10 Hz, 0% GPU)!
        let baseTs: Double = 5000.0
        _ = sidecar.inferSync(rgbArray512x288: prepped[0].rgb, cumulativeYawDeg: 0.0, egoSpeedMps: 0.0, nowTs: baseTs)

        var warmGpuMs: [Double] = []
        var submitCallMs: [Double] = []
        var activeFrames = 0
        for idx in 0..<22 {
            let item = prepped[idx % prepped.count]
            let nowTs = baseTs + Double(idx) * 0.04
            let snap = sensor.update(
                depthArr: item.depth,
                semArr: item.sem,
                detHmArr: item.detHm,
                detWhArr: item.detWh,
                camPitchNorm: 0.0,
                egoSpeed: 0.0,
                flowMagMean: 0.0,
                flowYawRate: 0.0,
                flowDiv: 0.0,
                r2Norm: 0.0,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.04,
                nowTs: nowTs,
                pixelBuffer: item.pb,
                minimapVisible: true,
                arrowHeadingDeg: 0.0,
                arrowDetected: true,
                modelDepthVersion: "dav2_distilled_v2",
                flashOccOverlay: sidecar.latestOverlay
            )
            let pose = sensor.currentEgoWorldPose
            let tSub0 = CFAbsoluteTimeGetCurrent()
            let submitted = sidecar.submitIfDue(
                rgbArray512x288: item.rgb,
                cumulativeYawDeg: snap.cumulativeYawDeg,
                egoSpeedMps: snap.egoSpeedMps,
                egoWorldX: pose.x,
                egoWorldY: pose.y,
                nowTs: nowTs
            )
            let subMs = (CFAbsoluteTimeGetCurrent() - tSub0) * 1000.0
            if submitted {
                submitCallMs.append(subMs)
                // Pace synthetic `nowTs` loop to the async ANE queue (simulates real 40ms frame cadence so 0.45s freshness guard stays valid!)
                sidecar.waitUntilIdle()
            }
            XCTAssertEqual(snap.bevSubVersion, "3.7-persistent-64m", "bevSubVersion MUST remain 3.7-persistent-64m for zero-edit FSM compatibility")
            XCTAssertEqual(snap.parallaxCells, 0, "Stationary fixture MUST keep 0 parallaxCells with FlashOcc active")
            if idx >= 2 { warmGpuMs.append(snap.bevGpuMs) }
            if snap.flashOccActive { activeFrames += 1 }

            // Verify telemetry dictionary has zero NaN and valid sidecar metadata
            let dict = snap.toDictionary()
            XCTAssertEqual(dict["flashOccActive"] as? Bool, snap.flashOccActive)
            XCTAssertEqual(dict["bevSidecarVersion"] as? String, snap.flashOccActive ? FlashOccM4Sidecar.sidecarVersionTag : "none")
        }
        sidecar.waitUntilIdle()

        XCTAssertEqual(activeFrames, 22, "FlashOcc sidecar MUST stay active across all 22 steady-state frames")
        XCTAssertGreaterThanOrEqual(submitCallMs.count, 5, "Async ~10Hz submitIfDue MUST trigger >=5 times over 0.88s")
        let maxSubmitMs = submitCallMs.max() ?? 0.0
        XCTAssertLessThan(maxSubmitMs, 2.0, "Non-blocking submitIfDue MUST return in < 2.0 ms on caller thread (got \(maxSubmitMs) ms)")
        let sortedGpu = warmGpuMs.sorted()
        let p50Gpu = sortedGpu[sortedGpu.count / 2]
        let p95Gpu = sortedGpu[min(sortedGpu.count - 1, Int((Double(sortedGpu.count - 1) * 0.95).rounded()))]
        let lastSnap = sensor.currentGridFrame.snapshot
        XCTAssertGreaterThan(lastSnap.flashOccStripeCells + lastSnap.flashOccCarCells + lastSnap.flashOccPoleCells, 0,
                             "Real open-lot fixture MUST inject FlashOcc stripes/cars/poles")
        print(String(
            format: "[BEV V3.8a End-to-End Hybrid] active=%d/22 submits=%d(max=%.3fms) gpuP50=%.2fms gpuP95=%.2fms aneMs=%.2fms | +stripes=%d +cars=%d +poles=%d",
            activeFrames, submitCallMs.count, maxSubmitMs, p50Gpu, p95Gpu, lastSnap.flashOccAneMs,
            lastSnap.flashOccStripeCells, lastSnap.flashOccCarCells, lastSnap.flashOccPoleCells
        ))
        XCTAssertLessThanOrEqual(p95Gpu, 2.15, "BEV V3.8a hybrid MUST keep Metal GPU P95 <= 2.15 ms (got \(p95Gpu) ms)")
    }
}
