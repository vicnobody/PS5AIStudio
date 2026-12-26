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
                o.gpsUturnNeeded ? 1 : 0,
                o.gpsBehindVehicle ? 1 : 0,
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
            gpsBehindVehicle: true,
            gpsUturnNeeded: true,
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
        XCTAssertEqual(res.action.tag, "9|9|1|1|1|-0.25|5|0.14|0.09")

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
        XCTAssertEqual(defRes.action.tag, "9|9|0|0|0|0.00|0|undef|undef")
    }

    /// Helper to paint a line segment of half-width `halfW` in a BGRA pixel buffer.
    private func paintBGRALine(
        _ pb: CVPixelBuffer,
        x0: Int, y0: Int,
        x1: Int, y1: Int,
        halfW: Int,
        r: UInt8, g: UInt8, b: UInt8
    ) {
        let steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in 0...steps {
            let t = Double(s) / Double(steps)
            let cx = Int((Double(x0) + t * Double(x1 - x0)).rounded())
            let cy = Int((Double(y0) + t * Double(y1 - y0)).rounded())
            paintBGRARect(pb, x0: cx - halfW, y0: cy - halfW, x1: cx + halfW + 1, y1: cy + halfW + 1, r: r, g: g, b: b)
        }
    }

    /// Helper to draw a standard GTA VI player arrow disc at `(0.125*w, 0.919*h)` pointing at `headingDeg` (0° = UP).
    private func paintPlayerArrowDisc(_ pb: CVPixelBuffer, headingDeg: Double = 0.0) {
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let cx = Int((Double(w) * 0.125).rounded())
        let cy = Int((Double(h) * 0.919).rounded())
        let rMax = max(5.0, Double(h) * 0.0155)
        let ri = Int(ceil(rMax)) + 1
        let rad = headingDeg * Double.pi / 180.0
        let ux = sin(rad), uy = -cos(rad)
        let vx = -uy, vy = ux
        for dy in -ri...ri {
            let py = cy + dy
            if py < 0 || py >= h { continue }
            for dx in -ri...ri {
                let px = cx + dx
                if px < 0 || px >= w { continue }
                if Double(dx * dx + dy * dy) > (rMax + 0.6) * (rMax + 0.6) { continue }
                let du = (Double(dx) * ux + Double(dy) * uy) / rMax
                let dv = abs(Double(dx) * vx + Double(dy) * vy) / rMax
                let inTri = (du >= -0.22 && du <= 0.66) && (dv <= 0.56 * (0.66 - du) / 0.88)
                let lum: UInt8 = inTri ? 245 : 28
                let off = py * bpr + px * 4
                ptr[off] = lum
                ptr[off + 1] = lum
                ptr[off + 2] = lum
                ptr[off + 3] = 255
            }
        }
    }

    func testScanMinimapMintCyanGPSRightTurnLeftTurnAntiPoolAndUturn() throws {
        // 640x360 BGRA test canvas (minimap ROI x in [14..145], y in [272..349], arrow at (80, 331))
        let w = 640
        let h = 360
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206

        // (a) Real Mint-Cyan Pay 'n' Spray route curving/turning RIGHT ahead of player arrow
        let rightPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(rightPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175) // slate minimap background
        paintBGRALine(rightPB, x0: 82, y0: 320, x1: 102, y1: 292, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintBGRALine(rightPB, x0: 102, y0: 292, x1: 138, y1: 292, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(rightPB, headingDeg: 0.0)

        let rightNav = WorldModelV3Pipeline.scanMinimapNavigation(rightPB)
        XCTAssertTrue(rightNav.gpsRouteDetected, "Mint-Cyan right-turn route must be detected")
        XCTAssertEqual(rightNav.gpsRouteColor, "cyan")
        XCTAssertGreaterThanOrEqual(rightNav.gpsConf, 0.70, "Mint-Cyan right-turn conf should be >= 0.70, got \(rightNav.gpsConf)")
        XCTAssertGreaterThan(rightNav.correctedNavSteer, 0.40, "Mint-Cyan right-turn steer should be > +0.40, got \(rightNav.correctedNavSteer)")
        XCTAssertFalse(rightNav.gpsBehindVehicle)
        XCTAssertFalse(rightNav.gpsUturnNeeded)

        // (b) Real Mint-Cyan Pay 'n' Spray route turning LEFT ahead of player arrow
        let leftPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(leftPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        paintBGRALine(leftPB, x0: 78, y0: 320, x1: 58, y1: 292, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintBGRALine(leftPB, x0: 58, y0: 292, x1: 22, y1: 292, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(leftPB, headingDeg: 0.0)

        let leftNav = WorldModelV3Pipeline.scanMinimapNavigation(leftPB)
        XCTAssertTrue(leftNav.gpsRouteDetected, "Mint-Cyan left-turn route must be detected")
        XCTAssertEqual(leftNav.gpsRouteColor, "cyan")
        XCTAssertGreaterThanOrEqual(leftNav.gpsConf, 0.70, "Mint-Cyan left-turn conf should be >= 0.70, got \(leftNav.gpsConf)")
        XCTAssertLessThan(leftNav.correctedNavSteer, -0.40, "Mint-Cyan left-turn steer should be < -0.40, got \(leftNav.correctedNavSteer)")
        XCTAssertFalse(leftNav.gpsBehindVehicle)
        XCTAssertFalse(leftNav.gpsUturnNeeded)

        // (c1) Solid cyan hotel swimming pool (26x22px with EXACT Mint-Cyan RGB) -> MUST yield 0.0 conf (0 FP!)
        let poolPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(poolPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        paintBGRARect(poolPB, x0: 96, y0: 282, x1: 122, y1: 304, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(poolPB, headingDeg: 0.0)

        let poolNav = WorldModelV3Pipeline.scanMinimapNavigation(poolPB)
        XCTAssertFalse(poolNav.gpsRouteDetected, "Solid cyan swimming pool must NOT trigger gpsRouteDetected")
        XCTAssertEqual(poolNav.gpsConf, 0.0, accuracy: 1e-6, "Solid cyan swimming pool must yield 0.0 conf, got \(poolNav.gpsConf)")
        XCTAssertEqual(poolNav.correctedNavSteer, 0.0, accuracy: 1e-6)

        // (c2) Wide solid cyan ocean harbor blob (> 12% of minimap ROI) -> MUST yield 0.0 conf (0 FP!)
        let harborPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(harborPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        paintBGRARect(harborPB, x0: 90, y0: 272, x1: 146, y1: 326, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(harborPB, headingDeg: 0.0)

        let harborNav = WorldModelV3Pipeline.scanMinimapNavigation(harborPB)
        XCTAssertFalse(harborNav.gpsRouteDetected, "Ocean harbor cyan blob must NOT trigger gpsRouteDetected")
        XCTAssertEqual(harborNav.gpsConf, 0.0, accuracy: 1e-6, "Ocean harbor cyan blob must yield 0.0 conf, got \(harborNav.gpsConf)")

        // (c3) Hotel swimming pool on RIGHT + real thin Mint-Cyan GPS route going LEFT -> pool filtered out, left route kept!
        let mixedPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(mixedPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        paintBGRARect(mixedPB, x0: 104, y0: 280, x1: 136, y1: 306, r: mintR, g: mintG, b: mintB) // wide pool on right
        paintBGRALine(mixedPB, x0: 76, y0: 320, x1: 36, y1: 286, halfW: 2, r: mintR, g: mintG, b: mintB) // thin route on left
        paintPlayerArrowDisc(mixedPB, headingDeg: 0.0)

        let mixedNav = WorldModelV3Pipeline.scanMinimapNavigation(mixedPB)
        XCTAssertTrue(mixedNav.gpsRouteDetected, "Real thin Mint-Cyan route alongside a pool must still be detected")
        XCTAssertEqual(mixedNav.gpsRouteColor, "cyan")
        XCTAssertLessThan(mixedNav.correctedNavSteer, -0.40, "Pool on right must be ignored so steer follows thin left route, got \(mixedNav.correctedNavSteer)")

        // (d) Behind-arrow Mint-Cyan route (exiting exclusively behind player arrow -> U-turn needed!)
        let uturnPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(uturnPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        // Route exits straight behind + slightly down-left below arrow (80, 331) within y in [340..349]
        paintBGRALine(uturnPB, x0: 78, y0: 341, x1: 58, y1: 348, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(uturnPB, headingDeg: 0.0)

        let uturnNav = WorldModelV3Pipeline.scanMinimapNavigation(uturnPB)
        XCTAssertTrue(uturnNav.gpsRouteDetected, "Behind-arrow Mint-Cyan route must be detected")
        XCTAssertEqual(uturnNav.gpsRouteColor, "cyan")
        XCTAssertTrue(uturnNav.gpsBehindVehicle, "Behind-arrow route must flag gpsBehindVehicle == true")
        XCTAssertTrue(uturnNav.gpsUturnNeeded, "Behind-arrow route must flag gpsUturnNeeded == true")
        XCTAssertGreaterThanOrEqual(abs(uturnNav.correctedNavSteer), 0.90, "Behind-arrow route must command strong ±0.95 U-turn steer, got \(uturnNav.correctedNavSteer)")
        XCTAssertEqual(uturnNav.correctedNavSteer, -0.95, accuracy: 1e-6)
        let uturnDict = uturnNav.toDictionary()
        XCTAssertEqual(uturnDict["gpsUturnNeeded"] as? Bool, true)
        XCTAssertEqual(uturnDict["gpsBehindVehicle"] as? Bool, true)

        // (d2) Behind-arrow Mint-Cyan route biased slightly RIGHT -> strong +0.95 U-turn steer
        let uturnRightPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(uturnRightPB, x0: 10, y0: 270, x1: 150, y1: 355, r: 120, g: 138, b: 175)
        paintBGRALine(uturnRightPB, x0: 82, y0: 341, x1: 102, y1: 348, halfW: 2, r: mintR, g: mintG, b: mintB)
        paintPlayerArrowDisc(uturnRightPB, headingDeg: 0.0)
        let uturnRightNav = WorldModelV3Pipeline.scanMinimapNavigation(uturnRightPB)
        XCTAssertTrue(uturnRightNav.gpsRouteDetected)
        XCTAssertTrue(uturnRightNav.gpsBehindVehicle)
        XCTAssertTrue(uturnRightNav.gpsUturnNeeded)
        XCTAssertEqual(uturnRightNav.correctedNavSteer, 0.95, accuracy: 1e-6)

        // (e) NV12 YUV420 full-range 1280x720 (real Chiaki H.264 VideoToolbox pixel format) Mint-Cyan right-turn
        let hdW = 1280, hdH = 720
        var yuvPB: CVPixelBuffer?
        let yuvStatus = CVPixelBufferCreate(
            kCFAllocatorDefault,
            hdW,
            hdH,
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
            memset(yBase, 130, bprY * hdH)
            memset(uvBase, 128, bprUV * (hdH / 2))
            // Paint thin Mint-Cyan (RGB ~(82, 216, 206) -> Y=175, Cb=146, Cr=62) diagonal route upper-right of arrow (160, 662)
            for s in 0...90 {
                let cx = 166 + s
                let cy = 640 - (s * 70) / 90
                for dy in -4...4 {
                    for dx in -4...4 {
                        let px = cx + dx, py = cy + dy
                        yPtr[py * bprY + px] = 175
                        let uvOff = (py >> 1) * bprUV + (px & ~1)
                        uvPtr[uvOff] = 146
                        uvPtr[uvOff + 1] = 62
                    }
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(nv12, [])
        let nv12Nav = WorldModelV3Pipeline.scanMinimapNavigation(nv12)
        XCTAssertTrue(nv12Nav.gpsRouteDetected, "NV12 720p Mint-Cyan route must be detected")
        XCTAssertEqual(nv12Nav.gpsRouteColor, "cyan")
        XCTAssertGreaterThanOrEqual(nv12Nav.gpsConf, 0.70, "NV12 Mint-Cyan conf should be >= 0.70, got \(nv12Nav.gpsConf)")
        XCTAssertGreaterThan(nv12Nav.correctedNavSteer, 0.40, "NV12 Mint-Cyan right-turn steer should be > +0.40, got \(nv12Nav.correctedNavSteer)")
        XCTAssertFalse(nv12Nav.gpsUturnNeeded)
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

    func testComputePoleProx9ThinUtilityPolePillarRoadExclusionAndEgoRoofMask() throws {
        // (a) Nil inputs must return safe 9x0.0 + 0.0 default
        let nilRes = WorldModelV3Pipeline.computePoleProx9(nil, semArr: nil)
        XCTAssertEqual(nilRes.poleProx9.count, 9)
        XCTAssertEqual(nilRes.pillarCenterProx, 0.0, accuracy: 1e-6)
        for v in nilRes.poleProx9 {
            XCTAssertEqual(v, 0.0, accuracy: 1e-6)
        }

        let h = 144
        let w = 256
        func makeArrays() throws -> (MLMultiArray, MLMultiArray, UnsafeMutablePointer<Float16>, UnsafeMutablePointer<Float16>, Int, Int, Int, Int, Int) {
            let dArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
            let sArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
            let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
            let sPtr = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            for i in 0..<dArr.count { dPtr[i] = Float16(0.08) } // far sky background
            for i in 0..<sArr.count { sPtr[i] = Float16(0.0) }
            let dSH = dArr.strides[2].intValue
            let dSW = dArr.strides[3].intValue
            let sSC = sArr.strides[1].intValue
            let sSH = sArr.strides[2].intValue
            let sSW = sArr.strides[3].intValue
            // Top half y < 44%: Sky (class 1, nearness = 0.08); Bottom half y >= 44%: Close Asphalt Road (class 2, nearness = 0.85!)
            let horizonY = Int(Double(h) * 0.44)
            for y in 0..<h {
                let dRow = y * dSH
                let sRow = y * sSH
                for x in 0..<w {
                    if y < horizonY {
                        dPtr[dRow + x * dSW] = Float16(0.08)
                        sPtr[1 * sSC + sRow + x * sSW] = Float16(5.0) // Sky
                    } else {
                        dPtr[dRow + x * dSW] = Float16(0.85) // close road surface MUST be excluded!
                        sPtr[2 * sSC + sRow + x * sSW] = Float16(5.0) // Road (roadProb > 0.95)
                    }
                }
            }
            return (dArr, sArr, dPtr, sPtr, dSH, dSW, sSC, sSH, sSW)
        }

        // (b) Pure open close road + far sky -> ZERO false pole triggers across all 9 bins!
        let (dOpen, sOpen, _, _, _, _, _, _, _) = try makeArrays()
        let openRes = WorldModelV3Pipeline.computePoleProx9(dOpen, semArr: sOpen)
        XCTAssertEqual(openRes.poleProx9.count, 9)
        XCTAssertLessThanOrEqual(openRes.pillarCenterProx, 0.15, "Open road must not trigger pillarCenterProx, got \(openRes.pillarCenterProx)")
        for b in 0..<9 {
            XCTAssertLessThanOrEqual(openRes.poleProx9[b], 0.15, "Open road bin \(b) must stay <= 0.15, got \(openRes.poleProx9[b])")
        }

        // (c) Thin 2px-wide utility pole dead-center (x=127..128 in bin 4, y in [28%..62%], class 0 Other, nearness=0.93)
        let (dPole, sPole, dPPtr, sPPtr, dSH, dSW, sSC, sSH, sSW) = try makeArrays()
        let y0 = Int(Double(h) * 0.28)
        let y1 = Int(Double(h) * 0.62)
        for y in y0..<y1 {
            for x in 127...128 {
                dPPtr[y * dSH + x * dSW] = Float16(0.93)
                for c in 0..<8 { sPPtr[c * sSC + y * sSH + x * sSW] = Float16(0.0) }
                sPPtr[0 * sSC + y * sSH + x * sSW] = Float16(5.0) // Other (utility pole)
            }
        }
        let poleRes = WorldModelV3Pipeline.computePoleProx9(dPole, semArr: sPole)
        XCTAssertGreaterThanOrEqual(poleRes.poleProx9[4], 0.88, "Thin 2px utility pole must spike bin 4 >= 0.88, got \(poleRes.poleProx9[4])")
        XCTAssertGreaterThanOrEqual(poleRes.pillarCenterProx, 0.88, "Thin center pole must spike pillarCenterProx >= 0.88, got \(poleRes.pillarCenterProx)")
        for b in [0, 1, 2, 3, 5, 6, 7, 8] {
            XCTAssertLessThanOrEqual(poleRes.poleProx9[b], 0.15, "Non-pole bin \(b) must stay <= 0.15, got \(poleRes.poleProx9[b])")
        }

        // (d) Concrete pillar in bin 6 (class 4 Wall/Bldg, nearness=0.90) + ego SUV roof (class 3 Vehicle, y>=54%, center x in [38%..62%], nearness=0.96)
        let (dMix, sMix, dMPtr, sMPtr, _, _, _, _, _) = try makeArrays()
        let xMin = Int(Double(w) * 0.10)
        let spanX = Int(Double(w) * 0.90) - xMin
        let bin6X0 = xMin + (6 * spanX) / 9 + 4
        let bin6X1 = bin6X0 + 4
        for y in y0..<y1 {
            for x in bin6X0..<bin6X1 {
                dMPtr[y * dSH + x * dSW] = Float16(0.90)
                for c in 0..<8 { sMPtr[c * sSC + y * sSH + x * sSW] = Float16(0.0) }
                sMPtr[4 * sSC + y * sSH + x * sSW] = Float16(5.0) // Wall/Bldg pillar
            }
        }
        let roofY0 = Int(Double(h) * 0.54)
        for y in roofY0..<y1 {
            for x in Int(Double(w) * 0.38)..<Int(Double(w) * 0.62) {
                dMPtr[y * dSH + x * dSW] = Float16(0.96)
                for c in 0..<8 { sMPtr[c * sSC + y * sSH + x * sSW] = Float16(0.0) }
                sMPtr[3 * sSC + y * sSH + x * sSW] = Float16(5.0) // Ego SUV roof
            }
        }
        let mixRes = WorldModelV3Pipeline.computePoleProx9(dMix, semArr: sMix)
        XCTAssertGreaterThanOrEqual(mixRes.poleProx9[6], 0.85, "Concrete pillar in bin 6 must spike >= 0.85, got \(mixRes.poleProx9[6])")
        XCTAssertLessThanOrEqual(mixRes.poleProx9[4], 0.15, "Ego SUV roof must NOT false-trigger bin 4, got \(mixRes.poleProx9[4])")
        XCTAssertLessThanOrEqual(mixRes.pillarCenterProx, 0.15, "Ego SUV roof must NOT false-trigger pillarCenterProx, got \(mixRes.pillarCenterProx)")
    }

    func testScanMinimapDualBandLookaheadEarlyLeftRightStraightAndUturn() throws {
        // 1280x720 BGRA canvas matching live PS5 Remote Play geometry:
        // Minimap ROI x in [28..291], y in [545..699], player arrow disc at (160, 662)
        let w = 1280
        let h = 720
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206

        func paintGTA6ChevronDisc(_ pb: CVPixelBuffer, headingDeg: Double) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let cx = Int((Double(w) * 0.125).rounded())
            let cy = Int((Double(h) * 0.919).rounded())
            let rMax = max(5.0, Double(h) * 0.0155)
            let ri = Int(ceil(rMax)) + 1
            let rad = headingDeg * Double.pi / 180.0
            let ux = sin(rad), uy = -cos(rad)
            let vx = -uy, vy = ux
            for dy in -ri...ri {
                let py = cy + dy
                if py < 0 || py >= h { continue }
                for dx in -ri...ri {
                    let px = cx + dx
                    if px < 0 || px >= w { continue }
                    if Double(dx * dx + dy * dy) > (rMax + 0.6) * (rMax + 0.6) { continue }
                    let du = (Double(dx) * ux + Double(dy) * uy) / rMax
                    let dv = abs(Double(dx) * vx + Double(dy) * vy) / rMax
                    // Real GTA VI tall V-notched white chevron inside dark circular disc
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum
                    ptr[off + 1] = lum
                    ptr[off + 2] = lum
                    ptr[off + 3] = 255
                }
            }
        }

        func makeBaseMinimap(arrowDeg: Double = 0.0) throws -> CVPixelBuffer {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 120, g: 138, b: 175)
            paintGTA6ChevronDisc(pb, headingDeg: arrowDeg)
            return pb
        }

        // (a) Straight road ahead -> near ≈ 0, far ≈ 0, minimapTurnAhead < 0.15 (ZERO false highway braking!)
        let straightPB = try makeBaseMinimap(arrowDeg: 0.0)
        paintBGRALine(straightPB, x0: 160, y0: 644, x1: 160, y1: 562, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintGTA6ChevronDisc(straightPB, headingDeg: 0.0)
        let straightNav = WorldModelV3Pipeline.scanMinimapNavigation(straightPB)
        XCTAssertTrue(straightNav.arrowDetected)
        XCTAssertLessThan(abs(WorldModelV3Pipeline.wrapDegrees180(straightNav.arrowHeadingDeg - 0.0)), 6.0)
        XCTAssertTrue(straightNav.gpsRouteDetected)
        XCTAssertLessThan(abs(straightNav.minimapNearSteer), 0.15, "Straight nearSteer must be ~0, got \(straightNav.minimapNearSteer)")
        XCTAssertLessThan(abs(straightNav.minimapFarSteer), 0.15, "Straight farSteer must be ~0, got \(straightNav.minimapFarSteer)")
        XCTAssertLessThan(straightNav.minimapTurnAhead, 0.15, "Straight highway turnAhead must be < 0.15, got \(straightNav.minimapTurnAhead)")

        // (b) Upcoming 90° LEFT turn 117 ft ahead (`左轉 117 英尺 ↰`): straight stem (644->608) + sharp left arm (160->86, y=608)
        let leftAheadPB = try makeBaseMinimap(arrowDeg: 0.0)
        paintBGRALine(leftAheadPB, x0: 160, y0: 644, x1: 160, y1: 608, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintBGRALine(leftAheadPB, x0: 160, y0: 608, x1: 86, y1: 608, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintGTA6ChevronDisc(leftAheadPB, headingDeg: 0.0)
        let leftAheadNav = WorldModelV3Pipeline.scanMinimapNavigation(leftAheadPB)
        XCTAssertTrue(leftAheadNav.gpsRouteDetected)
        XCTAssertLessThan(abs(leftAheadNav.minimapNearSteer), 0.22, "Straight approach nearSteer should stay near 0, got \(leftAheadNav.minimapNearSteer)")
        XCTAssertLessThan(leftAheadNav.minimapFarSteer, -0.45, "Upcoming 90° left turn must drive farSteer < -0.45, got \(leftAheadNav.minimapFarSteer)")
        XCTAssertGreaterThanOrEqual(leftAheadNav.minimapTurnAhead, 0.55, "Upcoming 90° left turn must flag turnAhead >= 0.55, got \(leftAheadNav.minimapTurnAhead)")

        // (c) Upcoming 90° RIGHT turn 117 ft ahead: straight stem (644->608) + sharp right arm (160->234, y=608)
        let rightAheadPB = try makeBaseMinimap(arrowDeg: 0.0)
        paintBGRALine(rightAheadPB, x0: 160, y0: 644, x1: 160, y1: 608, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintBGRALine(rightAheadPB, x0: 160, y0: 608, x1: 234, y1: 608, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintGTA6ChevronDisc(rightAheadPB, headingDeg: 0.0)
        let rightAheadNav = WorldModelV3Pipeline.scanMinimapNavigation(rightAheadPB)
        XCTAssertTrue(rightAheadNav.gpsRouteDetected)
        XCTAssertLessThan(abs(rightAheadNav.minimapNearSteer), 0.22, "Straight approach nearSteer should stay near 0, got \(rightAheadNav.minimapNearSteer)")
        XCTAssertGreaterThan(rightAheadNav.minimapFarSteer, 0.45, "Upcoming 90° right turn must drive farSteer > +0.45, got \(rightAheadNav.minimapFarSteer)")
        XCTAssertGreaterThanOrEqual(rightAheadNav.minimapTurnAhead, 0.55, "Upcoming 90° right turn must flag turnAhead >= 0.55, got \(rightAheadNav.minimapTurnAhead)")

        // (d) Rotation invariance: arrow heading +35° NE on straight +35° NE route -> turnAhead < 0.25
        let rotPB = try makeBaseMinimap(arrowDeg: 35.0)
        let rad35 = 35.0 * Double.pi / 180.0
        let sx = 160 + Int((18.0 * sin(rad35)).rounded())
        let sy = 662 - Int((18.0 * cos(rad35)).rounded())
        let ex = 160 + Int((96.0 * sin(rad35)).rounded())
        let ey = 662 - Int((96.0 * cos(rad35)).rounded())
        paintBGRALine(rotPB, x0: sx, y0: sy, x1: ex, y1: ey, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintGTA6ChevronDisc(rotPB, headingDeg: 35.0)
        let rotNav = WorldModelV3Pipeline.scanMinimapNavigation(rotPB)
        XCTAssertTrue(rotNav.arrowDetected)
        XCTAssertLessThan(abs(WorldModelV3Pipeline.wrapDegrees180(rotNav.arrowHeadingDeg - 35.0)), 6.0)
        XCTAssertTrue(rotNav.gpsRouteDetected)
        XCTAssertLessThan(abs(rotNav.minimapFarSteer), 0.25, "Aligned +35° straight route farSteer should stay near 0, got \(rotNav.minimapFarSteer)")
        XCTAssertLessThan(rotNav.minimapTurnAhead, 0.25, "Aligned +35° straight route turnAhead should stay < 0.25, got \(rotNav.minimapTurnAhead)")

        // (e) Codable + toDictionary export verification
        let dict = leftAheadNav.toDictionary()
        XCTAssertNotNil(dict["minimapNearSteer"] as? Double)
        XCTAssertNotNil(dict["minimapFarSteer"] as? Double)
        XCTAssertNotNil(dict["minimapTurnAhead"] as? Double)
        let encoded = try JSONEncoder().encode(leftAheadNav)
        let decoded = try JSONDecoder().decode(V3MinimapNavSnapshot.self, from: encoded)
        XCTAssertEqual(decoded.minimapFarSteer, leftAheadNav.minimapFarSteer, accuracy: 1e-6)
        XCTAssertEqual(decoded.minimapTurnAhead, leftAheadNav.minimapTurnAhead, accuracy: 1e-6)
    }

    func testMinimalObsPassesDualBandGPSAndPoleProx9IntoJSContext() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_v48_sensors", function*(ctx, cfg) {
          while (true) {
            const o = ctx.obs;
            const p4 = Array.isArray(o.poleProx9) ? Number(o.poleProx9[4]) : -1;
            yield {
              lx: Number(o.minimapFarSteer),
              ly: Number(o.minimapNearSteer),
              r2: Number(o.minimapTurnAhead),
              l2: Number(o.pillarCenterProx),
              rx: p4,
              tag: "v48:" + (Array.isArray(o.poleProx9) ? o.poleProx9.length : 0)
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_v48_sensors").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 6.0,
            zDelta: 0.2,
            dt: 1.0 / 60.0,
            engineRunning: true,
            poleProx9: [0.05, 0.08, 0.10, 0.12, 0.91, 0.14, 0.09, 0.06, 0.04],
            pillarCenterProx: 0.91,
            gpsDetected: true,
            minimapNavSteer: -0.05,
            minimapNearSteer: -0.04,
            minimapFarSteer: -0.78,
            minimapTurnAhead: 0.86,
            minimapGpsConf: 0.90,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "v48:9")
        XCTAssertEqual(res.action.lx, -0.78, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, -0.04, accuracy: 1e-4)
        XCTAssertEqual(res.action.r2, 0.86, accuracy: 1e-4)
        XCTAssertEqual(res.action.l2, 0.91, accuracy: 1e-4)
        XCTAssertEqual(res.action.rx, 0.91, accuracy: 1e-4)
    }

    func testMinimapOdometerRolling05sDupImmunityTrafficImmunityAndHelpFSM() throws {
        let w = 512, h = 288
        let bpr = w * 4
        func makeFrame(roadBright: UInt8, mapShiftX: Int) -> [UInt8] {
            var buf = [UInt8](repeating: roadBright, count: bpr * h)
            // Paint bottom-left minimap ROI [x: 0.03..0.21 -> 15..108, y: 0.78..0.94 -> 225..271] with crisp street bars
            for y in 220..<276 {
                let row = y * bpr
                for x in 10..<112 {
                    let stripe = ((x + mapShiftX) / 6) % 2 == 0
                    let lum: UInt8 = stripe ? 220 : 30
                    let off = row + x * 4
                    buf[off] = lum
                    buf[off + 1] = lum
                    buf[off + 2] = lum
                    buf[off + 3] = 255
                }
            }
            return buf
        }

        var odom = V3MinimapOdometer()

        // (a) First frame primes reference -> 0.0
        let f0 = makeFrame(roadBright: 40, mapShiftX: 0)
        XCTAssertEqual(odom.updateFromBGRA(f0, width: w, height: h, bytesPerRow: bpr, nowTs: 1.00), 0.0, accuracy: 1e-6)

        // (b) Huge passing truck + shimmering ocean waves OUTSIDE minimap (bright 40 -> 240) while minimap stays static -> 0.0!
        let fTraffic = makeFrame(roadBright: 240, mapShiftX: 0)
        let dTraffic = odom.updateFromBGRA(fTraffic, width: w, height: h, bytesPerRow: bpr, nowTs: 1.02)
        XCTAssertEqual(dTraffic, 0.0, accuracy: 1e-6, "Traffic/ocean changes outside minimap must yield 0.0, got \(dTraffic)")

        // (c) 30fps-in-54Hz driving: alternating moved frame (t=1.04) and EXACT duplicate frame (t=1.06)
        //     -> duplicate tick MUST NOT alias minimapDiff to 0.0!
        let fMove1 = makeFrame(roadBright: 240, mapShiftX: 3)
        let dMove1 = odom.updateFromBGRA(fMove1, width: w, height: h, bytesPerRow: bpr, nowTs: 1.04)
        XCTAssertGreaterThan(dMove1, 15.0, "Moved minimap frame must raise minimapDiff > 15, got \(dMove1)")
        let dDupTick = odom.updateFromBGRA(fMove1, width: w, height: h, bytesPerRow: bpr, nowTs: 1.06)
        XCTAssertGreaterThan(dDupTick, 15.0, "30fps-in-54Hz duplicate frame within 0.5s must retain rolling max > 15, got \(dDupTick)")

        // (d) Sudden dead stop against bridge pier: after >0.55s of identical frames, minimapDiff MUST decay to 0.0!
        var dStopped = dDupTick
        for step in 1...40 {
            let ts = 1.06 + Double(step) * 0.02 // reaches t=1.86 (+0.80s static)
            dStopped = odom.updateFromBGRA(fMove1, width: w, height: h, bytesPerRow: bpr, nowTs: ts)
        }
        XCTAssertEqual(dStopped, 0.0, accuracy: 1e-6, "Wedged stationary car after >0.55s must decay to 0.0, got \(dStopped)")

        // (e) MinimalObs -> JS ctx.obs.minimapDiff pass-through + /help/fsm JSON documentation check
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_minimap_diff", function*(ctx, cfg) {
          while (true) {
            yield { r2: Number(ctx.obs.minimapDiff), tag: "mm:" + Number(ctx.obs.minimapDiff).toFixed(2) };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_minimap_diff").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 3.5,
            zDelta: 0.1,
            dt: 1.0 / 60.0,
            engineRunning: true,
            minimapDiff: 0.42,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "mm:0.42")
        XCTAssertEqual(res.action.r2, 0.42, accuracy: 1e-4)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertNotNil(obsSchema?["minimapDiff"], "/help/fsm?format=json obsSchema must document minimapDiff")
        XCTAssertNotNil(obsSchema?["poleProx9"], "/help/fsm?format=json obsSchema must document poleProx9")
        XCTAssertNotNil(obsSchema?["minimapFarSteer"], "/help/fsm?format=json obsSchema must document minimapFarSteer")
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

    @Test func computePoleProx9ThinUtilityPolePillarRoadExclusionAndEgoRoofMask() throws {
        try CorridorFusionSensorTests().testComputePoleProx9ThinUtilityPolePillarRoadExclusionAndEgoRoofMask()
    }

    @Test func scanMinimapPurpleGPSUpperRightLeftBlankAndYUV() throws {
        try CorridorFusionSensorTests().testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV()
    }

    @Test func scanMinimapMintCyanGPSRightTurnLeftTurnAntiPoolAndUturn() throws {
        try CorridorFusionSensorTests().testScanMinimapMintCyanGPSRightTurnLeftTurnAntiPoolAndUturn()
    }

    @Test func scanMinimapDualBandLookaheadEarlyLeftRightStraightAndUturn() throws {
        try CorridorFusionSensorTests().testScanMinimapDualBandLookaheadEarlyLeftRightStraightAndUturn()
    }

    @Test func minimalObsPassesCorridorFieldsIntoJSContext() throws {
        try CorridorFusionSensorTests().testMinimalObsPassesCorridorFieldsIntoJSContext()
    }

    @Test func minimalObsPassesDualBandGPSAndPoleProx9IntoJSContext() throws {
        try CorridorFusionSensorTests().testMinimalObsPassesDualBandGPSAndPoleProx9IntoJSContext()
    }

    @Test func minimapOdometerRolling05sDupImmunityTrafficImmunityAndHelpFSM() throws {
        try CorridorFusionSensorTests().testMinimapOdometerRolling05sDupImmunityTrafficImmunityAndHelpFSM()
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
        ("CorridorFusionSensorTests.testComputePoleProx9ThinUtilityPolePillarRoadExclusionAndEgoRoofMask", {
            try CorridorFusionSensorTests().testComputePoleProx9ThinUtilityPolePillarRoadExclusionAndEgoRoofMask()
        }),
        ("CorridorFusionSensorTests.testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV", {
            try CorridorFusionSensorTests().testScanMinimapPurpleGPSUpperRightLeftBlankAndYUV()
        }),
        ("CorridorFusionSensorTests.testScanMinimapMintCyanGPSRightTurnLeftTurnAntiPoolAndUturn", {
            try CorridorFusionSensorTests().testScanMinimapMintCyanGPSRightTurnLeftTurnAntiPoolAndUturn()
        }),
        ("CorridorFusionSensorTests.testScanMinimapDualBandLookaheadEarlyLeftRightStraightAndUturn", {
            try CorridorFusionSensorTests().testScanMinimapDualBandLookaheadEarlyLeftRightStraightAndUturn()
        }),
        ("CorridorFusionSensorTests.testMinimalObsPassesCorridorFieldsIntoJSContext", {
            try CorridorFusionSensorTests().testMinimalObsPassesCorridorFieldsIntoJSContext()
        }),
        ("CorridorFusionSensorTests.testMinimalObsPassesDualBandGPSAndPoleProx9IntoJSContext", {
            try CorridorFusionSensorTests().testMinimalObsPassesDualBandGPSAndPoleProx9IntoJSContext()
        }),
        ("CorridorFusionSensorTests.testMinimapOdometerRolling05sDupImmunityTrafficImmunityAndHelpFSM", {
            try CorridorFusionSensorTests().testMinimapOdometerRolling05sDupImmunityTrafficImmunityAndHelpFSM()
        }),
        ("CorridorFusionSensorTests.testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset", {
            try CorridorFusionSensorTests().testApplyOverridesPersistsJSONAndUpdatesLiveJSContextWithoutReset()
        }),
        ("CorridorFusionSensorTests.testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar", {
            try CorridorFusionSensorTests().testDefaultBundleDefaultsToMainLoopWithFallbackToStealAndSellCar()
        }),
    ]
    DirectTestRecorder.shared.failures.removeAll()
    var failed = 0
    for (name, fn) in cases {
        let before = DirectTestRecorder.shared.failures.count
        DirectTestRecorder.shared.currentTest = name
        do {
            try fn()
            if DirectTestRecorder.shared.failures.count == before {
                print("✅ PASS \(name)")
            } else {
                print("❌ FAIL \(name)")
                failed += 1
            }
        } catch {
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    print("=== CORRIDOR SUMMARY: \(cases.count - failed) passed, \(failed) failed (total \(cases.count)) ===")
    fflush(stdout)
    return failed == 0 ? 0 : 1
}
#endif
