import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
@testable import PS5GeminiAgent

final class SharpDepthM4V2SidecarTests: XCTestCase {

    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func makeRGBMultiArrayFromJPEG(url: URL) throws -> MLMultiArray {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "SharpDepthM4V2SidecarTests", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load JPEG: \(url.path)"])
        }
        let w = SharpDepthM4V2Sidecar.imgW
        let h = SharpDepthM4V2Sidecar.imgH
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        rgba.withUnsafeMutableBytes { raw in
            if let base = raw.baseAddress,
               let ctx = CGContext(
                    data: base,
                    width: w,
                    height: h,
                    bitsPerComponent: 8,
                    bytesPerRow: w * 4,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
               ) {
                ctx.interpolationQuality = .high
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let plane = w * h
        let inv255: Float = 1.0 / 255.0
        for i in 0..<plane {
            let p = i * 4
            ptr[i] = Float16(Float(rgba[p]) * inv255)
            ptr[plane + i] = Float16(Float(rgba[p + 1]) * inv255)
            ptr[2 * plane + i] = Float16(Float(rgba[p + 2]) * inv255)
        }
        return arr
    }

    private func makeSyntheticSemAndDepth(
        semClassAt: (Int, Int) -> Int,
        depthAt: (Int, Int) -> Float
    ) throws -> (depth: MLMultiArray, sem: MLMultiArray) {
        let h = V3MetalBEVOccupancySensor.semH
        let w = V3MetalBEVOccupancySensor.semW
        let depArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let semArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let dPtr = depArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let sPtr = semArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let dSH = depArr.strides[2].intValue
        let dSW = depArr.strides[3].intValue
        let sSC = semArr.strides[1].intValue
        let sSH = semArr.strides[2].intValue
        let sSW = semArr.strides[3].intValue

        for r in 0..<h {
            for c in 0..<w {
                dPtr[r * dSH + c * dSW] = Float16(depthAt(r, c))
                let cls = semClassAt(r, c)
                for k in 0..<8 {
                    sPtr[k * sSC + r * sSH + c * sSW] = Float16(k == cls ? 6.0 : -4.0)
                }
            }
        }
        return (depArr, semArr)
    }

    // MARK: - 1. Real Pure-ANE (`CPU_AND_NE`) Load, Exact Float16 Contract & Latency (< 25 ms P50)

    func testSharpDepthV2PureANELoadTensorContractAndLatency() throws {
        // 1a) Graceful fallback when `.mlmodelc` is missing
        let missing = SharpDepthM4V2Sidecar()
        let okMissing = missing.loadSyncIfAvailable(
            projectDir: "/nonexistent_sharp_v2_ci_dir",
            explicitURL: URL(fileURLWithPath: "/nonexistent_sharp_v2_ci_dir/missing.mlmodelc")
        )
        XCTAssertFalse(okMissing, "Missing SharpDepthM4_V2.mlmodelc MUST return false without crashing")
        XCTAssertFalse(missing.isLoaded)
        XCTAssertNil(missing.latestSnapshot)

        // 1b) Real `SharpDepthM4_V2.mlmodelc` load on `.cpuAndNeuralEngine` (0% Metal GPU)
        let root = repoRootURL()
        guard let modelURL = SharpDepthM4V2Sidecar.resolveModelURL(projectDir: root.path) else {
            throw XCTSkip("SharpDepthM4_V2.mlmodelc not installed in this environment (CI fallback OK)")
        }

        let sidecar = SharpDepthM4V2Sidecar(minIntervalSec: 0.033)
        XCTAssertTrue(sidecar.loadSyncIfAvailable(projectDir: root.path, explicitURL: modelURL))
        XCTAssertTrue(sidecar.isLoaded)

        let fixtureURL = root.appendingPathComponent("Tests/PS5GeminiAgentTests/Fixtures/real_bev_frames/02_open_street_clean_driving/frame_00.jpg")
        let rgbArr = try makeRGBMultiArrayFromJPEG(url: fixtureURL)

        // Warmup 3 iters
        for i in 0..<3 {
            _ = sidecar.inferSync(rgbArray512x288: rgbArr, nowTs: 10.0 + Double(i) * 0.04)
        }

        var latencies: [Double] = []
        var lastSnap: SharpDepthM4V2Snapshot? = nil
        for i in 0..<12 {
            let snap = try XCTUnwrap(sidecar.inferSync(rgbArray512x288: rgbArr, nowTs: 20.0 + Double(i) * 0.04))
            XCTAssertTrue(snap.allFinite, "Every depth_m / confidence / disp_compat output MUST be finite")
            XCTAssertEqual(snap.depthM144x256.count, SharpDepthM4V2Sidecar.outPixels)
            XCTAssertEqual(snap.confidence144x256.count, SharpDepthM4V2Sidecar.outPixels)
            XCTAssertEqual(snap.dispCompat144x256.count, SharpDepthM4V2Sidecar.outPixels)
            latencies.append(snap.latencyMs)
            lastSnap = snap
        }

        let snap = try XCTUnwrap(lastSnap)
        var minZ: Float = 999, maxZ: Float = -999
        var minC: Float = 999, maxC: Float = -999
        var minD: Float = 999, maxD: Float = -999
        for i in 0..<SharpDepthM4V2Sidecar.outPixels {
            let z = snap.depthM144x256[i]
            let c = snap.confidence144x256[i]
            let d = snap.dispCompat144x256[i]
            XCTAssertGreaterThanOrEqual(z, SharpDepthM4V2Sidecar.zMinM - 0.01)
            XCTAssertLessThanOrEqual(z, SharpDepthM4V2Sidecar.zMaxM + 0.01)
            XCTAssertGreaterThanOrEqual(c, 0.0)
            XCTAssertLessThanOrEqual(c, 1.0)
            XCTAssertGreaterThanOrEqual(d, SharpDepthM4V2Sidecar.dispCompatMinVal - 0.001)
            XCTAssertLessThanOrEqual(d, 1.001)
            minZ = min(minZ, z); maxZ = max(maxZ, z)
            minC = min(minC, c); maxC = max(maxC, c)
            minD = min(minD, d); maxD = max(maxD, d)
        }
        XCTAssertGreaterThan(maxZ - minZ, 1.0, "Real street frame MUST produce meaningful metric depth dynamic range (min=\(minZ), max=\(maxZ))")
        XCTAssertGreaterThan(maxC, 0.25, "Real street frame confidence MUST be non-degenerate (maxC=\(maxC))")
        XCTAssertNotNil(snap.makeDispCompatMultiArray(), "disp_compat preview MLMultiArray MUST construct cleanly")

        let sortedLat = latencies.sorted()
        let p50 = sortedLat[sortedLat.count / 2]
        print(String(format: "[SharpDepthM4V2Test] Pure-ANE P50=%.2fms | depth=[%.2f..%.2fm] | validRatio=%.1f%% | confThr=%.2f",
                     p50, minZ, maxZ, snap.validRatio * 100.0, snap.appliedConfThresh))
        XCTAssertLessThan(p50, 25.0, "SharpDepthM4_V2 Pure-ANE P50 latency MUST stay < 25ms (got \(p50)ms)")
    }

    // MARK: - 2. Confidence Flying-Pixel Rejection (>= 0.40) & Dark-Scene Adaptive Fallback (0.25)

    func testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback() throws {
        // 2a) Adaptive threshold math
        XCTAssertEqual(SharpDepthM4V2Sidecar.resolveAdaptiveConfThresh(validRatioAt040: 0.72), 0.40, accuracy: 0.0001)
        XCTAssertEqual(SharpDepthM4V2Sidecar.resolveAdaptiveConfThresh(validRatioAt040: 0.20), 0.40, accuracy: 0.0001)
        let midDark = SharpDepthM4V2Sidecar.resolveAdaptiveConfThresh(validRatioAt040: 0.125)
        XCTAssertGreaterThan(midDark, 0.26)
        XCTAssertLessThan(midDark, 0.39)
        XCTAssertEqual(SharpDepthM4V2Sidecar.resolveAdaptiveConfThresh(validRatioAt040: 0.04), 0.25, accuracy: 0.0001)
        XCTAssertEqual(SharpDepthM4V2Sidecar.resolveAdaptiveConfThresh(validRatioAt040: 0.00), 0.25, accuracy: 0.0001)

        // 2b) Synthetic dark scene `downsampleAndPack` -> drops `appliedConfThresh` down to `0.25`
        let dDark = try MLMultiArray(shape: [1, 1, 288, 512], dataType: .float16)
        let cDark = try MLMultiArray(shape: [1, 1, 288, 512], dataType: .float16)
        let dPtr = dDark.dataPointer.assumingMemoryBound(to: Float16.self)
        let cPtr = cDark.dataPointer.assumingMemoryBound(to: Float16.self)
        let total288 = 288 * 512
        for i in 0..<total288 {
            dPtr[i] = Float16(9.0)
            cPtr[i] = Float16(0.30) // < 0.40 everywhere -> dark scene validRatio40 = 0.0 -> adaptive thresh = 0.25!
        }
        let darkSnap = SharpDepthM4V2Sidecar.downsampleAndPack(
            depthArr: dDark, confArr: cDark, dispCompatArr: nil, latencyMs: 14.2, timestamp: 100.0
        )
        XCTAssertTrue(darkSnap.allFinite)
        XCTAssertEqual(darkSnap.validRatio, 0.0, accuracy: 0.0001)
        XCTAssertEqual(darkSnap.appliedConfThresh, 0.25, accuracy: 0.001, "Very dark scene MUST adapt confidence threshold to 0.25")

        // 2c) Metal BEV flying-pixel rejection: fake close wall (`z=3.0m`, `SEM_WALL`) with LOW `confidence=0.12 < 0.40`
        // MUST be completely rejected by Metal BEV (ZERO false wall cells in forward corridor!)
        let sensor = V3MetalBEVOccupancySensor()
        try XCTSkipUnless(sensor.isMetalActive, "Metal device required")
        sensor.applyConfig(staticConfirmFrames: 3, minStaticClusterCells: 2)

        let h = V3MetalBEVOccupancySensor.semH
        let w = V3MetalBEVOccupancySensor.semW
        let (depArr, semArr) = try makeSyntheticSemAndDepth(
            semClassAt: { r, c in
                if r < 45 { return 1 } // SKY
                // Fake flying-pixel reflection blob right ahead in mid-screen (`SEM_WALL`)
                if r >= 52 && r <= 78 && c >= 106 && c <= 150 { return 4 } // WALL
                return 2 // ROAD
            },
            depthAt: { r, _ in
                if r < 45 { return 0.06 }
                return max(0.08, min(0.95, Float(r - 45) / 100.0))
            }
        )

        var sharpZ = [Float](repeating: 16.0, count: h * w)
        var sharpC = [Float](repeating: 0.88, count: h * w)
        for r in 52...78 {
            for c in 106...150 {
                // Flying pixel / night reflection fake close wall (`z = 3.2m`) with LOW confidence (`0.12 < 0.40`)!
                sharpZ[r * w + c] = 3.2
                sharpC[r * w + c] = 0.12
            }
        }
        let dispC = sharpZ.map { Float(4.5 / max(4.5, min(80.0, Double($0)))) }

        var lastSnap = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            let t = 50.0 + Double(i) * 0.033
            let sd = SharpDepthM4V2Snapshot(
                depthM144x256: sharpZ,
                confidence144x256: sharpC,
                dispCompat144x256: dispC,
                validRatio: 0.85,
                appliedConfThresh: 0.40,
                latencyMs: 14.4,
                timestamp: t,
                allFinite: true
            )
            lastSnap = sensor.update(
                depthArr: depArr,
                semArr: semArr,
                detHmArr: nil,
                detWhArr: nil,
                camPitchNorm: 0.0,
                egoSpeed: 0.0,
                flowMagMean: 0.0,
                flowYawRate: 0.0,
                flowDiv: 0.0,
                r2Norm: 0.0,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.033,
                nowTs: t,
                isOnFoot: true,
                sharpDepthSnapshot: sd,
                sharpDepthHz: 28.0,
                activeDepthEngine: "V2_SHARP"
            )
        }
        XCTAssertTrue(lastSnap.sharpDepthV2Active)
        XCTAssertEqual(lastSnap.activeDepthEngine, "V2_SHARP")
        XCTAssertLessThan(lastSnap.frontStaticMax, 0.40,
                          "Low-confidence flying pixels (conf=0.12 < 0.40) MUST NOT create false front walls (got frontStaticMax=\(lastSnap.frontStaticMax))")
    }

    // MARK: - 3. Close <4.5m Pillar Detection + Indoor Garage z_up > 2.10m Ceiling Filter + FlashOcc Ghost Suppression

    func testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression() throws {
        // 3a) Exact algebraic `z_up` verification at true `1.00x` metric chase-cam height (`1.69m`, NOT legacy 1.33x-inflated `2.25m`!)
        //     + road-plane calibration (`estimateRoadPlaneCamHeight`) for low sports cars (`SELL #6`, `h_cam = 1.60m`) & garages (`E241`, `h_cam = 1.54m`)
        let vHor = 144.0 * 0.41 // 59.04
        let defaultVehH = SharpDepthM4V2Sidecar.defaultMetricVehicleCamHeightM // 1.69m
        let vPillar = vHor + Double(V3MetalBEVOccupancySensor.fyPx) * ((defaultVehH - 1.00) / 3.50)
        let zUpPillar = SharpDepthM4V2Sidecar.computeMetricZUp(vPx144: vPillar, zMetricM: 3.50, pitchRad: 0.0, vHorPx: vHor, isOnFoot: false)
        XCTAssertEqual(zUpPillar, 1.00, accuracy: 0.02, "Normal-pitch metric z_up MUST invert projectVoxelToPixel exactly at true 1.00x metric h_cam")

        // A garage ceiling slab at `z = 6.0m`, `h = 2.55m` (> 2.10m!) sits ABOVE horizon
        let vCeiling = vHor + Double(V3MetalBEVOccupancySensor.fyPx) * ((defaultVehH - 2.55) / 6.00)
        let zUpCeiling = SharpDepthM4V2Sidecar.computeMetricZUp(vPx144: vCeiling, zMetricM: 6.00, pitchRad: 0.0, vHorPx: vHor, isOnFoot: false)
        XCTAssertGreaterThan(zUpCeiling, 2.40, "Indoor garage ceiling MUST resolve cleanly above 2.10m (got \(zUpCeiling)m)")

        // Low sports car (`SELL #6` Pfister Growler, true `h_cam = 1.56m`): road-plane calibration MUST converge from 1.69m -> ~1.56m
        // so flat asphalt at `z = 10m` resolves to `z_up ≈ 0.00m` (ZERO `+0.56m` false road wall offset!)
        let (_, roadSemArr) = try makeSyntheticSemAndDepth(
            semClassAt: { r, _ in r >= 68 ? 2 : 1 },
            depthAt: { r, _ in r >= 68 ? 0.35 : 0.05 }
        )
        var roadZ = [Float](repeating: 30.0, count: SharpDepthM4V2Sidecar.outPixels)
        let roadC = [Float](repeating: 0.90, count: SharpDepthM4V2Sidecar.outPixels)
        let trueLowCarH = 1.56
        for r in 68..<144 {
            let zRoad = trueLowCarH / ((Double(r) - vHor) / Double(V3MetalBEVOccupancySensor.fyPx))
            for c in 0..<256 {
                roadZ[r * 256 + c] = Float(max(0.80, min(80.0, zRoad)))
            }
        }
        let lowCarSnap = SharpDepthM4V2Snapshot(
            depthM144x256: roadZ,
            confidence144x256: roadC,
            dispCompat144x256: roadZ.map { Float(4.5 / max(4.5, Double($0))) },
            validRatio: 1.0,
            appliedConfThresh: 0.40,
            latencyMs: 14.0,
            timestamp: 50.0,
            allFinite: true
        )
        var calH = defaultVehH
        for _ in 0..<10 {
            calH = SharpDepthM4V2Sidecar.estimateRoadPlaneCamHeight(
                snapshot: lowCarSnap,
                semArr: roadSemArr,
                vHorPx: vHor,
                pitchRad: 0.0,
                prevHCam: calH,
                isOnFoot: false
            )
        }
        XCTAssertEqual(calH, trueLowCarH, accuracy: 0.03,
                       "Road-plane calibration MUST converge to low sports car h_cam=1.56m (got \(calH)m)")
        let vRoad10m = vHor + Double(V3MetalBEVOccupancySensor.fyPx) * (trueLowCarH / 10.0)
        let zUpRoad = SharpDepthM4V2Sidecar.computeMetricZUp(vPx144: vRoad10m, zMetricM: 10.0, pitchRad: 0.0, vHorPx: vHor, isOnFoot: false, camHeightM: calH)
        XCTAssertEqual(zUpRoad, 0.0, accuracy: 0.04,
                       "Calibrated true-metric h_cam MUST keep flat asphalt at z_up ≈ 0.0m (ZERO false road wall!)")

        // Verify `V3MetalBEVOccupancySensor` immediately resets `sharpCamHeightM` on initial on-foot AND `on_foot <-> in_vehicle` transitions (`#3040` P1 #1)!
        let modeSensor = V3MetalBEVOccupancySensor()
        try XCTSkipUnless(modeSensor.isMetalActive, "Metal device required")
        let (roadDepArr, _) = try makeSyntheticSemAndDepth(
            semClassAt: { r, _ in r >= 68 ? 2 : 1 },
            depthAt: { r, _ in r >= 68 ? 0.35 : 0.05 }
        )
        // Step 1: Initial `on_foot` frame MUST reset immediately from default 1.69m -> 1.55m!
        _ = modeSensor.update(
            depthArr: roadDepArr, semArr: roadSemArr, detHmArr: nil, detWhArr: nil,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 49.90, isOnFoot: true,
            sharpDepthSnapshot: nil, sharpDepthHz: 0.0, activeDepthEngine: "DAV2"
        )
        XCTAssertEqual(modeSensor.currentSharpCamHeightM, Double(V3MetalBEVOccupancySensor.camHeightOnFootM), accuracy: 0.005,
                       "Initial on_foot frame MUST reset sharpCamHeightM to 1.55m immediately!")
        // Step 2: Boarding car with driving throttle (`r2Norm = 0.40` clears 0.75s on-foot hysteresis -> `effOnFoot: true -> false`) MUST reset immediately to 1.69m!
        _ = modeSensor.update(
            depthArr: roadDepArr, semArr: roadSemArr, detHmArr: nil, detWhArr: nil,
            camPitchNorm: 0.0, egoSpeed: 0.1, flowMagMean: 0.02, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 49.95, isOnFoot: false,
            sharpDepthSnapshot: nil, sharpDepthHz: 0.0, activeDepthEngine: "DAV2"
        )
        XCTAssertEqual(modeSensor.currentSharpCamHeightM, SharpDepthM4V2Sidecar.defaultMetricVehicleCamHeightM, accuracy: 0.005,
                       "on_foot -> in_vehicle transition MUST reset sharpCamHeightM to 1.69m immediately!")
        // Step 3: Live road-plane calibration in vehicle shifts `sharpCamHeightM` toward low car (1.56m), then exit (`in_vehicle -> on_foot`) snaps immediately to 1.55m!
        _ = modeSensor.update(
            depthArr: roadDepArr, semArr: roadSemArr, detHmArr: nil, detWhArr: nil,
            camPitchNorm: 0.0, egoSpeed: 0.1, flowMagMean: 0.02, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 50.02, isOnFoot: false,
            sharpDepthSnapshot: lowCarSnap, sharpDepthHz: 30.0, activeDepthEngine: "V2_SHARP"
        )
        XCTAssertLessThan(modeSensor.currentSharpCamHeightM, 1.67,
                          "Live road-plane calibration on low sports car MUST pull sharpCamHeightM down from 1.69m toward 1.56m!")
        _ = modeSensor.update(
            depthArr: roadDepArr, semArr: roadSemArr, detHmArr: nil, detWhArr: nil,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 50.06, isOnFoot: true,
            sharpDepthSnapshot: nil, sharpDepthHz: 0.0, activeDepthEngine: "DAV2"
        )
        XCTAssertEqual(modeSensor.currentSharpCamHeightM, Double(V3MetalBEVOccupancySensor.camHeightOnFootM), accuracy: 0.005,
                       "in_vehicle -> on_foot transition MUST immediately reset sharpCamHeightM to 1.55m!")

        // 3b) Live Metal BEV Indoor Garage Test:
        //   - On-foot (`camH=1.55m, camBack=2.38m`):
        //     - Close concrete pillar right ahead at ego `fwd = 1.62m` -> camera `zMetric = 4.00m` (`< 4.5m` unlocked!), `z_up ∈ [0.25..1.85m]` (`SEM_WALL`, `conf = 0.90`).
        //     - Overhead indoor garage ceiling slab across upper band at `zMetric = 6.0m`, `z_up = 2.45m..3.20m > 2.10m` (`SEM_WALL`, `conf = 0.92`).
        let sensor = V3MetalBEVOccupancySensor()
        try XCTSkipUnless(sensor.isMetalActive, "Metal device required")
        sensor.applyConfig(staticConfirmFrames: 3, minStaticClusterCells: 2)

        let h = V3MetalBEVOccupancySensor.semH
        let w = V3MetalBEVOccupancySensor.semW
        let camHFoot = Double(V3MetalBEVOccupancySensor.camHeightOnFootM) // 1.55m
        let fy = Double(V3MetalBEVOccupancySensor.fyPx)
        let vHorFoot = 144.0 * 0.435 // 62.64

        // Compute pixel rows corresponding to `z_up ∈ [0.25..1.85m]` at `zMetric = 4.00m` (close `<4.5m` pillar!)
        //   h=1.85 -> v = 62.64 + 189.77 * (-0.30/4.0) = 48.4
        //   h=0.25 -> v = 62.64 + 189.77 * (1.30/4.0)  = 124.3
        // Place pillar on the right-center (`c ∈ [142..168]`, outside on-foot avatar box `[66..148]` -> specifically `c ∈ [150..178]`!)
        // At `z=4.0m`, `c=164` -> `lat = ((164 - 127.5)/189.77)*4.0 = +0.77m`!
        let (depArr, semArr) = try makeSyntheticSemAndDepth(
            semClassAt: { r, c in
                // Indoor garage ceiling across top rows (`r ∈ [10..38]`)
                if r >= 10 && r <= 38 { return 4 } // SEM_WALL ceiling slab!
                // Close concrete pillar (`< 4.5m`) at `c ∈ [150..180], r ∈ [50..118]`
                if r >= 50 && r <= 118 && c >= 150 && c <= 180 { return 4 } // SEM_WALL concrete pillar!
                if r < 10 { return 1 } // SKY/top
                return 2 // ROAD (garage floor)
            },
            depthAt: { r, c in
                // Deliberately saturate legacy `depArr` at `1.0` for close pillar (mimicking old DAV2 4.5m saturation!)
                if r >= 50 && r <= 118 && c >= 150 && c <= 180 { return 1.0 }
                if r >= 10 && r <= 38 { return 0.72 }
                return 0.25
            }
        )

        var sharpZ = [Float](repeating: 14.0, count: h * w)
        var sharpC = [Float](repeating: 0.90, count: h * w)
        for r in 0..<h {
            for c in 0..<w {
                if r >= 10 && r <= 38 {
                    // Indoor garage ceiling at `zMetric = 5.5m` -> `z_up = 1.55 - ((r - 62.64)/189.77)*5.5 = 2.26m..3.08m > 2.10m`!
                    sharpZ[r * w + c] = 5.5
                    sharpC[r * w + c] = 0.92
                } else if r >= 50 && r <= 118 && c >= 150 && c <= 180 {
                    // Close `<4.5m` concrete garage pillar at `zMetric = 3.90m` (ego `fwd = 1.52m, lat = +0.5..+1.1m`)!
                    sharpZ[r * w + c] = 3.90
                    sharpC[r * w + c] = 0.92
                } else if r > 66 {
                    // Flat garage floor depth `z = camH / ((r - vHor)/fy)`
                    let zFloor = camHFoot / max(0.05, (Double(r) - vHorFoot) / fy)
                    sharpZ[r * w + c] = Float(max(1.5, min(30.0, zFloor)))
                    sharpC[r * w + c] = 0.88
                }
            }
        }
        let dispC = sharpZ.map { Float(4.5 / max(4.5, min(80.0, Double($0)))) }

        var lastSnap = V3BEV25cmSnapshot.empty
        for i in 0..<10 {
            let t = 80.0 + Double(i) * 0.033
            let sd = SharpDepthM4V2Snapshot(
                depthM144x256: sharpZ,
                confidence144x256: sharpC,
                dispCompat144x256: dispC,
                validRatio: 0.95,
                appliedConfThresh: 0.40,
                latencyMs: 14.3,
                timestamp: t,
                allFinite: true
            )
            lastSnap = sensor.update(
                depthArr: depArr,
                semArr: semArr,
                detHmArr: nil,
                detWhArr: nil,
                camPitchNorm: 0.0,
                egoSpeed: 0.0,
                flowMagMean: 0.0,
                flowYawRate: 0.0,
                flowDiv: 0.0,
                r2Norm: 0.0,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.033,
                nowTs: t,
                isOnFoot: true,
                sharpDepthSnapshot: sd,
                sharpDepthHz: 29.0,
                activeDepthEngine: "V2_SHARP"
            )
        }

        // Verify close `< 4.5m` pillar IS strongly detected in BEV static cells around ego `fwd ∈ [1.0..2.5m], lat ∈ [+0.25..+1.5m]`!
        let frame = sensor.currentGridFrame
        var pillarHits = 0
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            guard fwd >= 0.75 && fwd <= 2.75 else { continue }
            for c in 0..<V3MetalBEVOccupancySensor.gridW {
                let lat = V3MetalBEVOccupancySensor.colToLatM(c)
                guard lat >= 0.25 && lat <= 1.75 else { continue }
                let enc = frame.compactCells112x64[r * 64 + c]
                if enc >= 50 && enc <= 99 { pillarHits += 1 }
            }
        }
        XCTAssertGreaterThan(pillarHits, 0,
                             "Close <4.5m concrete garage pillar (z_up in [0.20..2.00m]) MUST be preserved in Metal BEV static cells!")
        XCTAssertEqual(lastSnap.overheadCells, 0,
                       "Indoor garage ceiling slab (z_up > 2.10m) MUST be strictly filtered (expected 0 overhead ceiling ghosts, got \(lastSnap.overheadCells))")

        // 3c) FlashOccM4 indoor-garage ceiling ghost suppression when SharpDepthM4_V2 confirms clear corridor below 2.00m!
        let rGhost = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(6.0) + 0.5))
        let cGhost = Int(floor(V3MetalBEVOccupancySensor.latToColF(0.0) + 0.5))
        let rRealCar = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(6.0) + 0.5))
        let cRealCar = Int(floor(V3MetalBEVOccupancySensor.latToColF(2.5) + 0.5))

        // Build SharpDepth snapshot where straight-ahead `(fwd=6.0, lat=0.0, zCam=11.05m)` sees open corridor (`z=24.0m` clear!),
        // while right-lane `(fwd=6.0, lat=+2.5, zCam=11.05m)` sees real obstacle surface (`z=11.0m`, `z_up=1.0m`)!
        var sdZ2 = [Float](repeating: 24.0, count: h * w)
        let sdC2 = [Float](repeating: 0.90, count: h * w)
        let zCamReal = 6.0 + Double(V3MetalBEVOccupancySensor.camBehindEgoM) // 11.05m
        let uReal = Int(round(Double(V3MetalBEVOccupancySensor.cxPx) + Double(V3MetalBEVOccupancySensor.fxPx) * (2.5 / zCamReal)))
        for r in 55...110 {
            for c in max(0, uReal - 6)...min(w - 1, uReal + 6) {
                sdZ2[r * w + c] = Float(zCamReal)
            }
        }
        let sdCorridor = SharpDepthM4V2Snapshot(
            depthM144x256: sdZ2,
            confidence144x256: sdC2,
            dispCompat144x256: sdZ2.map { Float(4.5 / max(4.5, Double($0))) },
            validRatio: 0.98,
            appliedConfThresh: 0.40,
            latencyMs: 14.1,
            timestamp: 200.0,
            allFinite: true
        )

        let ghostCell = FlashOccOverlayCell(row37: UInt8(rGhost), col37: UInt8(cGhost), fwdM: 6.0, latM: 0.0, code: FlashOccM4Sidecar.codeParkedCar, zMask: 0x0E)
        let realCell = FlashOccOverlayCell(row37: UInt8(rRealCar), col37: UInt8(cRealCar), fwdM: 6.0, latM: 2.5, code: FlashOccM4Sidecar.codeParkedCar, zMask: 0x0E)
        let overlay = FlashOccOverlayFrame(
            cells: [ghostCell, realCell],
            dense112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            denseZMask112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            timestampSec: 200.0,
            egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 3.4, stripeCount: 0, carCount: 2, poleCount: 0, allOutputsFinite: true
        )
        var compact = [UInt8](repeating: 10, count: V3MetalBEVOccupancySensor.gridCells)
        var zMask = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let parZero = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let foStats = FlashOccM4Sidecar.applyOverlay(
            overlay,
            toCompactGrid: &compact,
            zMask: &zMask,
            parallaxMask: parZero,
            nowTs: 200.02,
            egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            suppressObstaclesOnConfirmedRoad: true,
            topDownOrSteepPitch: false,
            isOnFoot: false,
            sharpDepth: sdCorridor,
            pitchRad: 0.0,
            vHorPx: vHor
        )
        XCTAssertTrue(foStats.applied)
        XCTAssertEqual(foStats.ceilingSuppressedCells, 1, "Floating FlashOcc ghost over confirmed open SharpDepth corridor MUST be suppressed")
        XCTAssertEqual(compact[rGhost * 64 + cGhost], 10, "Suppressed FlashOcc ceiling ghost cell MUST remain open road (10)")
        XCTAssertEqual(compact[rRealCar * 64 + cRealCar], FlashOccM4Sidecar.codeParkedCar, "Corroborated real FlashOcc car MUST be preserved")

        // 3d) `/api/v3/bev25cm` true 8-bit `voxelZMask112x64Base64` export contract (`#3059`):
        // Verify BOTH slim=true & slim=false export exact 9,560-char Base64 -> 7,168 raw bytes matching `voxelZMask112x64`
        // (preserving obstacle bins `0x3E` and floating overhead bits `0xC0` byte-for-byte!).
        var testZMask = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        testZMask[rRealCar * 64 + cRealCar] = 0x3E // bins 1..5 obstacle column
        testZMask[rGhost * 64 + cGhost] = 0xC0     // bins 6..7 floating overhead slab
        testZMask[0] = 0xFE                        // road + wall + overhead combined bitmask
        let zMaskFrame = V3BEV25cmGridFrame(
            snapshot: lastSnap,
            compactCells112x64: compact,
            voxelZMask112x64: testZMask,
            parallaxMask112x64: parZero,
            timestampSec: 200.05
        )
        for isSlim in [true, false] {
            let ep = zMaskFrame.toEndpointDictionary(slim: isSlim)
            let b64 = ep["voxelZMask112x64Base64"] as? String
            XCTAssertNotNil(b64, "toEndpointDictionary(slim:\(isSlim)) MUST export voxelZMask112x64Base64!")
            XCTAssertEqual(b64?.count, 9560, "7,168 raw zMask bytes MUST base64-encode to exact 9,560 chars!")
            let decoded = b64.flatMap { Data(base64Encoded: $0) }
            XCTAssertEqual(decoded?.count, V3MetalBEVOccupancySensor.gridCells, "Decoded voxelZMask112x64 MUST be exact 7,168 bytes (112x64)!")
            XCTAssertEqual(decoded.map { [UInt8]($0) }, zMaskFrame.voxelZMask112x64,
                           "Decoded voxelZMask112x64Base64 MUST match frame.voxelZMask112x64 byte-for-byte!")
            XCTAssertEqual(decoded?[rRealCar * 64 + cRealCar], 0x3E, "Obstacle bits 0x3E MUST round-trip cleanly!")
            XCTAssertEqual(decoded?[rGhost * 64 + cGhost], 0xC0, "Overhead bits 0xC0 MUST round-trip cleanly!")
        }
        // Also verify live Metal BEV grid frame's `toEndpointDictionary(slim: true)` exports non-empty 7,168-byte zMask
        let liveEp = frame.toEndpointDictionary(slim: true)
        let liveB64 = liveEp["voxelZMask112x64Base64"] as? String
        XCTAssertEqual(liveB64?.count, 9560)
        XCTAssertEqual(liveB64.flatMap { Data(base64Encoded: $0) }.map { [UInt8]($0) }, frame.voxelZMask112x64)
    }

    // MARK: - 4. End-to-End Hybrid Fusion GPU P95 <= 2.15ms, Fallback Toggle & `perceptionRunning == false` 0 Hz Gate

    func testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate() throws {
        let root = repoRootURL()
        let sensor = V3MetalBEVOccupancySensor()
        try XCTSkipUnless(sensor.isMetalActive, "Metal device required")

        let (depArr, semArr) = try makeSyntheticSemAndDepth(
            semClassAt: { r, _ in r < 52 ? 1 : 2 },
            depthAt: { r, _ in r < 52 ? 0.06 : max(0.08, min(0.85, Float(r - 52) / 92.0)) }
        )

        let sharpZ = [Float](repeating: 14.0, count: SharpDepthM4V2Sidecar.outPixels)
        let sharpC = [Float](repeating: 0.85, count: SharpDepthM4V2Sidecar.outPixels)
        let sharpD = [Float](repeating: Float(4.5 / 14.0), count: SharpDepthM4V2Sidecar.outPixels)

        // Warmup 10 frames + measure 50 frames at 60Hz BEV with realistic 30Hz SharpDepthM4_V2 snapshot cadence (matching testMetalBEVSpeedBenchmarkUnder0p5ms!)
        var gpuTimes: [Double] = []
        var kernelTimes: [Double] = []
        var lastSnap = V3BEV25cmSnapshot.empty
        var currentSD = SharpDepthM4V2Snapshot(
            depthM144x256: sharpZ,
            confidence144x256: sharpC,
            dispCompat144x256: sharpD,
            validRatio: 0.92,
            appliedConfThresh: 0.40,
            latencyMs: 14.4,
            timestamp: 300.0,
            allFinite: true
        )
        for i in 0..<60 {
            let t = 300.0 + Double(i) * 0.0167
            if (i % 2) == 0 {
                currentSD = SharpDepthM4V2Snapshot(
                    depthM144x256: sharpZ,
                    confidence144x256: sharpC,
                    dispCompat144x256: sharpD,
                    validRatio: 0.92,
                    appliedConfThresh: 0.40,
                    latencyMs: 14.4,
                    timestamp: t,
                    allFinite: true
                )
            }
            lastSnap = sensor.update(
                depthArr: depArr,
                semArr: semArr,
                detHmArr: nil,
                detWhArr: nil,
                camPitchNorm: 0.0,
                egoSpeed: 0.25,
                flowMagMean: 0.04,
                flowYawRate: 0.0,
                flowDiv: 0.01,
                r2Norm: 0.45,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.0167,
                nowTs: t,
                isOnFoot: false,
                sharpDepthSnapshot: currentSD,
                sharpDepthHz: 29.5,
                activeDepthEngine: "V2_SHARP"
            )
            if i >= 10 {
                gpuTimes.append(lastSnap.bevGpuMs)
                kernelTimes.append(sensor.lastKernelGpuMs)
            }
        }
        let sortedGpu = gpuTimes.sorted()
        let p50Gpu = sortedGpu[sortedGpu.count / 2]
        let p95Gpu = sortedGpu[min(sortedGpu.count - 1, Int(Double(sortedGpu.count) * 0.95))]
        let sortedKern = kernelTimes.sorted()
        let p50Kern = sortedKern[sortedKern.count / 2]
        let p95Kern = sortedKern[min(sortedKern.count - 1, Int(Double(sortedKern.count) * 0.95))]
        print(String(format: "[SharpDepthM4V2Test] Metal BEV Hybrid Fusion GPU (50f @ 30Hz Sharp): Wall P50=%.3fms P95=%.3fms (budget <=2.15ms) | PureGPUKernel P50=%.3fms P95=%.3fms", p50Gpu, p95Gpu, p50Kern, p95Kern))
        XCTAssertLessThanOrEqual(p95Gpu, 2.15, "BEV Metal GPU P95 with SharpDepthM4_V2 MUST stay <= 2.15ms (got \(p95Gpu)ms)")
        XCTAssertTrue(lastSnap.sharpDepthV2Active)
        XCTAssertEqual(lastSnap.activeDepthEngine, "V2_SHARP")
        let dict = lastSnap.toDictionary()
        XCTAssertEqual(dict["activeDepthEngine"] as? String, "V2_SHARP")
        XCTAssertEqual(dict["sharpDepthV2Active"] as? Bool, true)

        // 4b) `sharpDepthV2Enabled = false` seamless fallback
        let fallbackSnap = sensor.update(
            depthArr: depArr,
            semArr: semArr,
            detHmArr: nil,
            detWhArr: nil,
            camPitchNorm: 0.0,
            egoSpeed: 0.0,
            flowMagMean: 0.0,
            flowYawRate: 0.0,
            flowDiv: 0.0,
            r2Norm: 0.0,
            l2Norm: 0.0,
            gpsTarget: 0.0,
            dtSec: 0.033,
            nowTs: 310.0,
            modelDepthVersion: "dav2_distilled_v2",
            sharpDepthSnapshot: nil,
            sharpDepthHz: 0.0,
            activeDepthEngine: "DAV2"
        )
        XCTAssertFalse(fallbackSnap.sharpDepthV2Active)
        XCTAssertEqual(fallbackSnap.activeDepthEngine, "DAV2")

        // 4c) `perceptionRunning == false` (`setPerceptionAllowed(false)`) MUST guarantee 0 Hz / 0 submissions!
        let sidecar = SharpDepthM4V2Sidecar(minIntervalSec: 0.033)
        if let modelURL = SharpDepthM4V2Sidecar.resolveModelURL(projectDir: root.path) {
            XCTAssertTrue(sidecar.loadSyncIfAvailable(projectDir: root.path, explicitURL: modelURL))
        }
        let dummyRGB = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)
        sidecar.setPerceptionAllowed(false)
        let submitted = sidecar.submitIfDue(rgbArray512x288: dummyRGB, nowTs: 400.0)
        XCTAssertFalse(submitted, "When perceptionRunning == false, SharpDepthM4V2Sidecar MUST NOT submit any ANE work!")
        XCTAssertEqual(sidecar.liveHz, 0.0, accuracy: 0.0001, "When perceptionRunning == false, liveHz MUST be 0.0 Hz!")
        XCTAssertNil(sidecar.latestFreshSnapshot(nowTs: 400.0), "When perceptionRunning == false, latestFreshSnapshot MUST be nil!")

        // Pipeline toggle & P1 #2 (`#3040`) DAV2 fallback priority check (`sharpDepthV2Enabled` default true; disabling MUST fall back to DAV2 ahead of V1_SHARP!)
        let pipeline = WorldModelV3Pipeline()
        XCTAssertTrue(pipeline.sharpDepthV2Enabled)
        let resolvedBundle = WorldModelV3Pipeline.resolveModelBundle(projectDir: root.path, preference: .auto)
        let dav2ModelPathA = root.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto_DepthV2.mlmodelc").path
        let dav2ModelPathB = root.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc").path
        if FileManager.default.fileExists(atPath: dav2ModelPathA) || FileManager.default.fileExists(atPath: dav2ModelPathB) {
            XCTAssertEqual(resolvedBundle.modelDepthVersion, "dav2_distilled_v2",
                           "Base VisionV31 MUST keep calibrated DAV2 ahead of V1_SHARP so V3TrafficTracker/depthCue6 & sharpDepthV2Enabled=false fallback remain 100% unchanged!")
        }
        pipeline.sharpDepthV2Enabled = false
        XCTAssertFalse(pipeline.sharpDepthV2Enabled)
        XCTAssertTrue(pipeline.activeDepthEngineTag != "V2_SHARP", "Disabled sharpDepthV2Enabled MUST NOT report V2_SHARP")
    }

    // MARK: - 5. ANE Sidecar Arbiter 0% Overlap, 5ms Breathing Gap, ~14 Hz Cadence & 0% ANE Perception Gate (`#3051` Fix #1)

    func testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence() throws {
        // 5a) Verify default SharpDepthM4V2Sidecar cadence is throttled to 0.070s (~14 Hz)
        let defaultSharp = SharpDepthM4V2Sidecar()
        XCTAssertEqual(defaultSharp.minIntervalSec, 0.070, accuracy: 0.0005,
                       "SharpDepthM4V2Sidecar default minIntervalSec MUST be 0.070s (~14 Hz) to eliminate ANE contention!")

        // 5b) Pure deterministic unit proof of ANESidecarArbiter mutual exclusion + 5ms breathing gap + round-robin fairness + cancelAcquire
        let arb = ANESidecarArbiter(minGapSec: 0.005, fairnessWindowSec: 0.050)
        XCTAssertTrue(arb.tryAcquire(owner: "sharp_depth_v2", nowTs: 100.000))
        XCTAssertFalse(arb.tryAcquire(owner: "3.8a-flashocc-ane", nowTs: 100.004),
                       "Concurrent acquire while sharp_depth_v2 holds ANE slot MUST be rejected (0% overlap!)")
        XCTAssertEqual(arb.diagnostics.maxConcurrentActive, 1)
        XCTAssertEqual(arb.diagnostics.totalSkipsBusy, 1)

        // Release at t=100.018 -> inside 5ms breathing gap (+2ms, +4ms) MUST be rejected!
        arb.release(owner: "sharp_depth_v2", nowTs: 100.018)
        XCTAssertFalse(arb.tryAcquire(owner: "3.8a-flashocc-ane", nowTs: 100.020),
                       "Acquire at +2ms after release (< 5ms breathing gap) MUST be skipped!")
        XCTAssertFalse(arb.tryAcquire(owner: "3.8a-flashocc-ane", nowTs: 100.022),
                       "Acquire at +4ms after release (< 5ms breathing gap) MUST be skipped!")
        XCTAssertEqual(arb.diagnostics.totalSkipsGap, 2)

        // Round-robin fairness: at +6ms, sharp_depth_v2 tries first -> MUST yield to waiting 3.8a-flashocc-ane (zero starvation!)
        XCTAssertFalse(arb.tryAcquire(owner: "sharp_depth_v2", nowTs: 100.024),
                       "Previous holder MUST yield to waiting peer within fairness window to prevent starvation!")
        XCTAssertEqual(arb.diagnostics.totalSkipsFairness, 1)
        XCTAssertTrue(arb.tryAcquire(owner: "3.8a-flashocc-ane", nowTs: 100.024),
                      "Waiting peer acquire at +6ms after release (>= 5ms breathing gap) MUST succeed!")
        XCTAssertEqual(arb.diagnostics.maxConcurrentActive, 1, "Arbiter MUST NEVER allow >1 concurrent active owner!")

        // cancelAcquire releases immediately without imposing a fake breathing gap
        arb.cancelAcquire(owner: "3.8a-flashocc-ane")
        XCTAssertTrue(arb.tryAcquire(owner: "sharp_depth_v2", nowTs: 100.024))
        // Fairness expiry: if waiting peer stops calling (e.g., disabled), fairness window expires after 50ms without stalling
        XCTAssertFalse(arb.tryAcquire(owner: "3.8a-flashocc-ane", nowTs: 100.030))
        arb.release(owner: "sharp_depth_v2", nowTs: 100.040)
        XCTAssertFalse(arb.tryAcquire(owner: "sharp_depth_v2", nowTs: 100.046),
                       "Inside 50ms fairness window, previous holder yields to waiting peer")
        XCTAssertTrue(arb.tryAcquire(owner: "sharp_depth_v2", nowTs: 100.100),
                      "After 50ms fairness window expires without waiting peer claiming, holder MUST NOT stall!")
        arb.release(owner: "sharp_depth_v2", nowTs: 100.115)

        // 5c) Real Pure-ANE concurrent 60 Hz stagger stress test with BOTH SharpDepthM4_V2 (0.070s) + FlashOccM4 (0.125s)
        let root = repoRootURL()
        guard let sharpURL = SharpDepthM4V2Sidecar.resolveModelURL(projectDir: root.path),
              let flashURL = FlashOccM4Sidecar.resolveModelURL(projectDir: root.path) else {
            return
        }
        let liveArb = ANESidecarArbiter(minGapSec: 0.005)
        let sharp = SharpDepthM4V2Sidecar(minIntervalSec: 0.070, arbiter: liveArb)
        let flash = FlashOccM4Sidecar(minIntervalSec: 0.125, arbiter: liveArb)
        XCTAssertTrue(sharp.loadSyncIfAvailable(projectDir: root.path, explicitURL: sharpURL))
        XCTAssertTrue(flash.loadSyncIfAvailable(projectDir: root.path, explicitURL: flashURL))

        let rgb = try MLMultiArray(shape: [1, 3, 288, 512], dataType: .float16)
        let p = rgb.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<(3 * 288 * 512) { p[i] = Float16(Float(i & 255) / 255.0) }

        var sharpSubmits = 0
        var flashSubmits = 0
        let tStartWall = Date().timeIntervalSinceReferenceDate
        // Drive 45 real-time 60Hz ticks (~0.75s wall time) with flash called FIRST every tick (exact pipeline order!)
        // to prove round-robin fairness prevents starvation AND keeps concurrent ANE overlap strictly at 0%.
        for tick in 0..<45 {
            let now = Date().timeIntervalSinceReferenceDate
            if flash.submitIfDue(rgbArray512x288: rgb, cumulativeYawDeg: Double(tick), egoSpeedMps: 2.0, egoWorldX: 0.0, egoWorldY: Double(tick) * 0.05, nowTs: now) {
                flashSubmits += 1
            }
            if sharp.submitIfDue(rgbArray512x288: rgb, nowTs: now) {
                sharpSubmits += 1
            }
            Thread.sleep(forTimeInterval: 0.016)
        }
        sharp.waitUntilIdle()
        flash.waitUntilIdle()
        let diag = liveArb.diagnostics
        print("[ANESidecarArbiterTest] elapsed=\(String(format: "%.2fs", Date().timeIntervalSinceReferenceDate - tStartWall)) sharpSubmits=\(sharpSubmits) flashSubmits=\(flashSubmits) maxConcurrent=\(diag.maxConcurrentActive) skipsBusy=\(diag.totalSkipsBusy) skipsGap=\(diag.totalSkipsGap) skipsFairness=\(diag.totalSkipsFairness)")
        XCTAssertEqual(diag.maxConcurrentActive, 1, "Shared ANESidecarArbiter MUST guarantee 0% concurrent overlap between SharpDepthM4_V2 & FlashOccM4!")
        XCTAssertEqual(diag.currentActiveCount, 0, "All arbiter leases MUST be released cleanly after waitUntilIdle!")
        XCTAssertGreaterThanOrEqual(sharpSubmits, 2, "SharpDepthM4_V2 MUST run multiple staggered ANE predictions (zero starvation!)")
        XCTAssertGreaterThanOrEqual(flashSubmits, 2, "FlashOccM4 MUST run multiple staggered ANE predictions (zero starvation!)")
        XCTAssertNotNil(sharp.latestSnapshot)
        XCTAssertNotNil(flash.latestOverlay)
        XCTAssertTrue(sharp.latestSnapshot?.allFinite == true)
        XCTAssertTrue(flash.latestOverlay?.allOutputsFinite == true)

        // 5d) `perceptionRunning == false` gate MUST block BOTH sidecars (`0%` ANE!)
        sharp.setPerceptionAllowed(false)
        flash.setPerceptionAllowed(false)
        let tOff = Date().timeIntervalSinceReferenceDate + 1.0
        XCTAssertFalse(sharp.submitIfDue(rgbArray512x288: rgb, nowTs: tOff), "perceptionRunning == false MUST block SharpDepthM4_V2!")
        XCTAssertFalse(flash.submitIfDue(rgbArray512x288: rgb, cumulativeYawDeg: 0, egoSpeedMps: 0, egoWorldX: 0, egoWorldY: 0, nowTs: tOff),
                       "perceptionRunning == false MUST block FlashOccM4!")
        XCTAssertEqual(sharp.liveHz, 0.0, accuracy: 0.0001)
    }
}
