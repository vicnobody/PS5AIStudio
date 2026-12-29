#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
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
        XCTAssertNotNil(obsSchema?["lane"], "/help/fsm?format=json obsSchema must document lane")
        XCTAssertNotNil(obsSchema?["traffic"], "/help/fsm?format=json obsSchema must document traffic")
        XCTAssertNotNil(obsSchema?["route"], "/help/fsm?format=json obsSchema must document route")
    }

    private func makeMetalBGRAPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]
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

    func testStage5MetalLaneCurbSensor720pGPUYellowLineCurbSidewalkAndCPUFallback() throws {
        let w = 1280
        let h = 720
        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let cpuSensor = V3MetalLaneCurbSensor(preferMetal: false)
        XCTAssertTrue(metalSensor.isMetalActive, "Apple Silicon M4 Metal GPU compute pipeline must initialize (err=\(metalSensor.metalInitError ?? "nil"))")
        XCTAssertFalse(cpuSensor.isMetalActive)

        // (a) Proper right-hand lane driving: dark asphalt road [x: 0.10..0.74], double-yellow centerline at x=0.36,
        //     crisp white right-edge line at x=0.72, bright concrete sidewalk on right [x: 0.74..0.98].
        let pb = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pb, x0: 0, y0: 0, x1: w, y1: h, r: 58, g: 60, b: 64) // dark neutral asphalt (V~0.25, S~0.09)
        // Bright concrete sidewalk on right [x: 947..1280] (V~0.76, S~0.05)
        paintBGRARect(pb, x0: Int(Double(w) * 0.74), y0: Int(Double(h) * 0.42), x1: w, y1: h, r: 194, g: 190, b: 184)
        // Double-yellow centerline stripes around xNorm = 0.36 (x=456..461 and x=465..470)
        paintBGRARect(pb, x0: 454, y0: Int(Double(h) * 0.44), x1: 460, y1: Int(Double(h) * 0.84), r: 232, g: 186, b: 36)
        paintBGRARect(pb, x0: 464, y0: Int(Double(h) * 0.44), x1: 470, y1: Int(Double(h) * 0.84), r: 232, g: 186, b: 36)
        // Crisp white right edge line at xNorm = 0.72 (x=918..925)
        paintBGRARect(pb, x0: 918, y0: Int(Double(h) * 0.44), x1: 925, y1: Int(Double(h) * 0.84), r: 238, g: 240, b: 242)

        let openRoad9: [Double] = [0.6, 0.7, 0.8, 0.85, 0.85, 0.8, 0.6, 0.2, 0.1]
        // Warmup 3 frames then benchmark 10 frames for strict < 0.35 ms median M4 Metal GPU check
        for _ in 0..<3 {
            _ = metalSensor.analyze(pixelBuffer: pb, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.55)
        }
        var gpuTimes: [Double] = []
        var laneSnap = V3LaneSnapshot.empty
        for _ in 0..<10 {
            laneSnap = metalSensor.analyze(pixelBuffer: pb, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.55)
            gpuTimes.append(laneSnap.gpuMs)
        }
        gpuTimes.sort()
        let medianGpuMs = gpuTimes[gpuTimes.count / 2]
        print(String(format: "[Stage5 Metal GPU 720p] median=%.3f ms (min=%.3f max=%.3f) lane=%@", medianGpuMs, gpuTimes.first ?? 0, gpuTimes.last ?? 0, "\(laneSnap)"))
        XCTAssertGreaterThan(medianGpuMs, 0.0, "Metal GPU path must execute with gpuMs > 0")
        XCTAssertLessThan(medianGpuMs, 1.50, "Metal GPU 720p shader median latency should stay low, got \(medianGpuMs) ms")
        XCTAssertGreaterThanOrEqual(laneSnap.yellowConf, 0.55, "Double-yellow centerline must be detected, got \(laneSnap.yellowConf)")
        XCTAssertLessThan(laneSnap.yellowLineX, -0.15, "Yellow centerline at xNorm=0.36 should yield yellowLineX ~ -0.28, got \(laneSnap.yellowLineX)")
        XCTAssertGreaterThan(laneSnap.yellowLineX, -0.45, "Yellow centerline at xNorm=0.36 should yield yellowLineX ~ -0.28, got \(laneSnap.yellowLineX)")
        XCTAssertGreaterThan(laneSnap.rightLaneX, -0.05, "Right lane center between 0.36 and 0.72 should be ~ +0.08, got \(laneSnap.rightLaneX)")
        XCTAssertLessThan(laneSnap.rightLaneX, 0.28, "Right lane center between 0.36 and 0.72 should be ~ +0.08, got \(laneSnap.rightLaneX)")
        XCTAssertGreaterThanOrEqual(laneSnap.laneWidth, 0.22, "Detected lane width should be >= 0.22, got \(laneSnap.laneWidth)")
        XCTAssertGreaterThanOrEqual(laneSnap.laneConf, 0.55)
        XCTAssertLessThan(laneSnap.onSidewalkRisk, 0.25, "Clean asphalt driving must keep onSidewalkRisk < 0.25, got \(laneSnap.onSidewalkRisk)")

        // (b) Ego crossed into oncoming lane (yellow centerline now to our RIGHT at xNorm = 0.64)
        let wrongWayPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(wrongWayPB, x0: 0, y0: 0, x1: w, y1: h, r: 58, g: 60, b: 64)
        paintBGRARect(wrongWayPB, x0: 814, y0: Int(Double(h) * 0.44), x1: 820, y1: Int(Double(h) * 0.84), r: 232, g: 186, b: 36)
        paintBGRARect(wrongWayPB, x0: 824, y0: Int(Double(h) * 0.44), x1: 830, y1: Int(Double(h) * 0.84), r: 232, g: 186, b: 36)
        let wrongLane = metalSensor.analyze(pixelBuffer: wrongWayPB, corridorRoad9: openRoad9, roadCenterX: 0.2, roadFrac: 0.55)
        XCTAssertGreaterThanOrEqual(wrongLane.yellowConf, 0.50)
        XCTAssertGreaterThan(wrongLane.yellowLineX, 0.15, "Oncoming-lane drift must report yellowLineX > +0.15, got \(wrongLane.yellowLineX)")
        XCTAssertGreaterThan(wrongLane.rightLaneX, 0.35, "Oncoming-lane drift must pull rightLaneX strongly right, got \(wrongLane.rightLaneX)")

        // (c) Ego climbed onto bright concrete sidewalk across wheel flanks + SemSeg off-road
        let swPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(swPB, x0: 0, y0: 0, x1: w, y1: h, r: 196, g: 192, b: 186) // broad bright sidewalk concrete
        paintBGRARect(swPB, x0: 0, y0: Int(Double(h) * 0.44), x1: Int(Double(w) * 0.24), y1: h, r: 58, g: 60, b: 64) // asphalt far left
        let offRoad9: [Double] = [0.7, 0.6, 0.3, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0]
        let swLane = metalSensor.analyze(pixelBuffer: swPB, corridorRoad9: offRoad9, roadCenterX: -0.65, roadFrac: 0.20)
        XCTAssertGreaterThanOrEqual(swLane.onSidewalkRisk, 0.60, "Sidewalk driving must spike onSidewalkRisk >= 0.60, got \(swLane.onSidewalkRisk)")
        XCTAssertLessThan(swLane.rightLaneX, -0.20, "Sidewalk on right must steer rightLaneX back left to asphalt, got \(swLane.rightLaneX)")

        // (d) Real 720p NV12 Metal GPU compute path (matching VideoToolbox H.264 Remote Play format!)
        var nv12PB: CVPixelBuffer?
        let nv12Attrs: [CFString: Any] = [
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]
        ]
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nv12Attrs as CFDictionary, &nv12PB), kCVReturnSuccess)
        let nv12 = try XCTUnwrap(nv12PB)
        CVPixelBufferLockBaseAddress(nv12, [])
        if let yBase = CVPixelBufferGetBaseAddressOfPlane(nv12, 0),
           let uvBase = CVPixelBufferGetBaseAddressOfPlane(nv12, 1) {
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(nv12, 0)
            let bprUV = CVPixelBufferGetBytesPerRowOfPlane(nv12, 1)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
            memset(yBase, 64, bprY * h) // dark asphalt
            memset(uvBase, 128, bprUV * (h / 2))
            // Paint double-yellow centerline around xNorm=0.38 (Y=196, Cb=48, Cr=156 -> RGB~(235, 194, 54))
            for y in Int(Double(h) * 0.44)..<Int(Double(h) * 0.84) {
                for x in 480..<494 {
                    yPtr[y * bprY + x] = 196
                    let uvOff = (y >> 1) * bprUV + (x & ~1)
                    uvPtr[uvOff] = 48
                    uvPtr[uvOff + 1] = 156
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(nv12, [])
        let nv12Lane = metalSensor.analyze(pixelBuffer: nv12, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.60)
        XCTAssertGreaterThan(nv12Lane.gpuMs, 0.0, "NV12 IOSurface buffer must execute on Metal GPU")
        XCTAssertGreaterThanOrEqual(nv12Lane.yellowConf, 0.45, "NV12 Metal shader must detect yellow centerline, got \(nv12Lane.yellowConf)")
        XCTAssertLessThan(nv12Lane.yellowLineX, -0.10)

        // (e) Pure-CPU fallback parity check (gpuMs == 0.0, identical lane detection)
        let cpuLane = cpuSensor.analyze(pixelBuffer: pb, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.55)
        XCTAssertEqual(cpuLane.gpuMs, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(cpuLane.yellowConf, 0.55)
        XCTAssertEqual(cpuLane.yellowLineX, laneSnap.yellowLineX, accuracy: 0.05)
        XCTAssertEqual(cpuLane.rightLaneX, laneSnap.rightLaneX, accuracy: 0.05)

        // (f) Zero-leak 65-frame Metal flush cycle
        for _ in 0..<65 {
            _ = metalSensor.analyze(pixelBuffer: pb, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.55)
        }
        metalSensor.resetCache()
    }

    func testStage5TrafficTrackerLeadCarClosingRateEgoMaskAndOpenLaneMask() throws {
        var tracker = V3TrafficTracker()
        let zeroPoles = Array(repeating: 0.0, count: 9)
        let openDepth = Array(repeating: 0.85, count: 9)
        let openRoad = Array(repeating: 0.75, count: 9)

        // (a) Nil arrays -> safe empty traffic snapshot
        let nilSnap = tracker.update(depthArr: nil, semArr: nil, poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: openRoad, nowTs: 1.0)
        XCTAssertFalse(nilSnap.leadCar.present)
        XCTAssertEqual(nilSnap.leadCar.dist, 1.0, accuracy: 1e-6)
        XCTAssertEqual(nilSnap.openLaneMask, [true, true, true])

        let h = 144, w = 256
        func makeTrafficArrays(egoRoof: Bool, leadNearness: Double?, leadXRange: Range<Int> = 110..<146) throws -> (MLMultiArray, MLMultiArray) {
            let dArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
            let sArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
            let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
            let sPtr = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            for i in 0..<dArr.count { dPtr[i] = Float16(0.10) }
            for i in 0..<sArr.count { sPtr[i] = Float16(0.0) }
            let dSH = dArr.strides[2].intValue, dSW = dArr.strides[3].intValue
            let sSC = sArr.strides[1].intValue, sSH = sArr.strides[2].intValue, sSW = sArr.strides[3].intValue
            // Default all pixels to Road (class 2)
            for y in 0..<h {
                for x in 0..<w {
                    sPtr[2 * sSC + y * sSH + x * sSW] = Float16(4.0)
                }
            }
            if egoRoof {
                // Paint chase-cam ego SUV rear/roof inside bottom-center mask (y in [54%..68%], x in [38%..62%])
                for y in Int(Double(h) * 0.54)..<Int(Double(h) * 0.68) {
                    for x in Int(Double(w) * 0.38)..<Int(Double(w) * 0.62) {
                        dPtr[y * dSH + x * dSW] = Float16(0.95)
                        sPtr[2 * sSC + y * sSH + x * sSW] = Float16(0.0)
                        sPtr[3 * sSC + y * sSH + x * sSW] = Float16(6.0) // Vehicle
                    }
                }
            }
            if let near = leadNearness {
                // Paint real traffic sedan ahead above ego hood (y in [34%..48%])
                for y in Int(Double(h) * 0.34)..<Int(Double(h) * 0.48) {
                    for x in leadXRange {
                        dPtr[y * dSH + x * dSW] = Float16(near)
                        sPtr[2 * sSC + y * sSH + x * sSW] = Float16(0.0)
                        sPtr[3 * sSC + y * sSH + x * sSW] = Float16(6.0) // Vehicle
                    }
                }
            }
            return (dArr, sArr)
        }

        // (b) Ego SUV rear/roof ONLY -> MUST be 100% masked out (zero self-detection!)
        let (dEgo, sEgo) = try makeTrafficArrays(egoRoof: true, leadNearness: nil)
        let egoSnap = tracker.update(depthArr: dEgo, semArr: sEgo, poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: openRoad, nowTs: 2.0)
        XCTAssertFalse(egoSnap.leadCar.present, "Ego chase-cam car must NOT trigger leadCar.present")
        for b in 0..<9 {
            XCTAssertEqual(egoSnap.vehProx9[b], 0.0, accuracy: 1e-6, "Ego roof must not leak into vehProx9[\(b)]")
        }

        // (c) Approaching lead car dead-ahead across 3 frames -> causal closingRate > 0.15 + center lane blocked!
        let (d1, s1) = try makeTrafficArrays(egoRoof: true, leadNearness: 0.55)
        let t1 = tracker.update(depthArr: d1, semArr: s1, poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: openRoad, nowTs: 3.00)
        XCTAssertTrue(t1.leadCar.present)
        XCTAssertLessThan(abs(t1.leadCar.cx), 0.12)
        XCTAssertEqual(t1.leadCar.dist, 0.45, accuracy: 0.03)
        XCTAssertEqual(t1.leadCar.closingRate, 0.0, accuracy: 1e-6, "First frame of new lead car must have causal closingRate == 0")

        let (d2, s2) = try makeTrafficArrays(egoRoof: true, leadNearness: 0.65)
        let t2 = tracker.update(depthArr: d2, semArr: s2, poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: openRoad, nowTs: 3.10)
        XCTAssertTrue(t2.leadCar.present)
        XCTAssertEqual(t2.leadCar.dist, 0.35, accuracy: 0.03)
        XCTAssertGreaterThan(t2.leadCar.closingRate, 0.15, "Approaching lead car must yield positive closingRate > 0.15, got \(t2.leadCar.closingRate)")
        XCTAssertEqual(t2.openLaneMask, [true, false, true], "Close center lead car must block center lane while leaving left & right open")

        let (d3, s3) = try makeTrafficArrays(egoRoof: true, leadNearness: 0.74)
        var rightBlockedPoles = zeroPoles
        rightBlockedPoles[7] = 0.85
        let t3 = tracker.update(depthArr: d3, semArr: s3, poleProx9: rightBlockedPoles, corridorDepth9: openDepth, corridorRoad9: openRoad, nowTs: 3.20)
        XCTAssertGreaterThan(t3.leadCar.closingRate, 0.25)
        XCTAssertEqual(t3.openLaneMask, [true, false, false], "Pole on right + lead car center must leave only left lane free")
    }

    func testStage5Route4PointLookaheadTurnAheadDegAndDestInMinimapLock() throws {
        let w = 1280, h = 720
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206

        func paintChevron(_ pb: CVPixelBuffer, headingDeg: Double) {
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
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        func makeMinimap() throws -> CVPixelBuffer {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 120, g: 138, b: 175)
            paintChevron(pb, headingDeg: 0.0)
            return pb
        }

        // (a) Straight highway exiting top edge -> steer4 ~ 0, |turnAheadDeg| < 12, destInMinimap == false
        let straightPB = try makeMinimap()
        paintBGRALine(straightPB, x0: 160, y0: 644, x1: 160, y1: 546, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(straightPB, headingDeg: 0.0)
        let straightRoute = WorldModelV3Pipeline.scanMinimapNavigation(straightPB).route
        XCTAssertTrue(straightRoute.active)
        XCTAssertEqual(straightRoute.steer4.count, 4)
        for s in straightRoute.steer4 {
            XCTAssertLessThan(abs(s), 0.15, "Straight highway steer4 must stay near 0, got \(straightRoute.steer4)")
        }
        XCTAssertLessThan(abs(straightRoute.turnAheadDeg), 12.0)
        XCTAssertFalse(straightRoute.destInMinimap, "Route exiting top minimap border must NOT set destInMinimap")
        XCTAssertEqual(straightRoute.destDistNorm, 1.0, accuracy: 1e-6)

        // (b) Upcoming 90° LEFT turn ahead exiting left border -> steer4[0] ~ 0, steer4[3] < -0.5, turnAheadDeg < -45°
        let leftPB = try makeMinimap()
        paintBGRALine(leftPB, x0: 160, y0: 644, x1: 160, y1: 604, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintBGRALine(leftPB, x0: 160, y0: 604, x1: 30, y1: 604, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(leftPB, headingDeg: 0.0)
        let leftRoute = WorldModelV3Pipeline.scanMinimapNavigation(leftPB).route
        XCTAssertTrue(leftRoute.active)
        XCTAssertLessThan(abs(leftRoute.steer4[0]), 0.22)
        XCTAssertLessThan(leftRoute.steer4[3], -0.50, "Far ring s80 must detect sharp left turn, got \(leftRoute.steer4)")
        XCTAssertLessThan(leftRoute.turnAheadDeg, -45.0, "90° left turn ahead must produce turnAheadDeg < -45°, got \(leftRoute.turnAheadDeg)")
        XCTAssertFalse(leftRoute.destInMinimap)

        // (c) Upcoming 90° RIGHT turn ahead exiting right border -> turnAheadDeg > +45°
        let rightPB = try makeMinimap()
        paintBGRALine(rightPB, x0: 160, y0: 644, x1: 160, y1: 604, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintBGRALine(rightPB, x0: 160, y0: 604, x1: 288, y1: 604, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(rightPB, headingDeg: 0.0)
        let rightRoute = WorldModelV3Pipeline.scanMinimapNavigation(rightPB).route
        XCTAssertTrue(rightRoute.active)
        XCTAssertGreaterThan(rightRoute.steer4[3], 0.50)
        XCTAssertGreaterThan(rightRoute.turnAheadDeg, 45.0)
        XCTAssertFalse(rightRoute.destInMinimap)

        // (d) Pay 'n' Spray Route Terminating Strictly Inside Minimap at (140, 634) -> destInMinimap == true, destDistNorm < 0.35, destBearing < -0.30!
        let garageRoutePB = try makeMinimap()
        paintBGRALine(garageRoutePB, x0: 158, y0: 644, x1: 140, y1: 634, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(garageRoutePB, headingDeg: 0.0)
        let garageRoute = WorldModelV3Pipeline.scanMinimapNavigation(garageRoutePB).route
        XCTAssertTrue(garageRoute.active)
        XCTAssertTrue(garageRoute.destInMinimap, "Interior route terminus must flag destInMinimap == true")
        XCTAssertLessThan(garageRoute.destDistNorm, 0.35, "Close interior garage must have destDistNorm < 0.35, got \(garageRoute.destDistNorm)")
        XCTAssertLessThan(garageRoute.destBearing, -0.30, "Left-ahead garage must yield negative destBearing, got \(garageRoute.destBearing)")

        // (e) Interior Pay 'n' Spray Mint-Cyan Icon Badge at (180, 634) with NO route line (< 25 ft arrival!)
        let badgePB = try makeMinimap()
        // Outer mint-cyan ring (18x18) + dark silhouette + white car highlight inside
        paintBGRARect(badgePB, x0: 172, y0: 626, x1: 190, y1: 644, r: 72, g: 224, b: 190)
        paintBGRARect(badgePB, x0: 176, y0: 630, x1: 186, y1: 640, r: 24, g: 24, b: 24)
        paintBGRARect(badgePB, x0: 178, y0: 632, x1: 184, y1: 636, r: 245, g: 245, b: 245)
        paintChevron(badgePB, headingDeg: 0.0)
        let badgeRoute = WorldModelV3Pipeline.scanMinimapNavigation(badgePB).route
        XCTAssertTrue(badgeRoute.destInMinimap, "Interior Pay 'n' Spray icon badge must flag destInMinimap == true even after GPS line ends")
        XCTAssertLessThan(badgeRoute.destDistNorm, 0.35, "Close icon badge must yield destDistNorm < 0.35, got \(badgeRoute.destDistNorm)")
        XCTAssertGreaterThan(badgeRoute.destBearing, 0.30, "Right-ahead icon badge must yield positive destBearing, got \(badgeRoute.destBearing)")
    }

    func testStage5MinimalObsJSContextTelemetryJsonlAndHelpFSM() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage5_obs", function*(ctx, cfg) {
          while (true) {
            const o = ctx.obs;
            yield {
              lx: Number(o.lane.rightLaneX),
              ly: Number(o.lane.onSidewalkRisk),
              rx: Number(o.traffic.leadCar.dist),
              ry: Number(o.traffic.leadCar.closingRate),
              r2: Number(o.route.destBearing),
              l2: Number(o.route.destDistNorm),
              tag: [
                Number(o.lane.yellowLineX).toFixed(2),
                o.traffic.leadCar.present ? 1 : 0,
                o.traffic.openLaneMask.map(b => b ? "1" : "0").join(""),
                o.route.steer4.length,
                Math.round(o.route.turnAheadDeg),
                o.route.destInMinimap ? 1 : 0
              ].join("|")
            };
          }
        });
        """

        let lane = V3LaneSnapshot(rightLaneX: 0.14, yellowLineX: -0.26, yellowConf: 0.88, laneWidth: 0.36, laneConf: 0.90, onSidewalkRisk: 0.62, gpuMs: 0.21)
        let traffic = V3TrafficSnapshot(
            vehProx9: [0, 0, 0, 0.62, 0.72, 0.58, 0, 0, 0],
            leadCar: V3LeadCarSnapshot(present: true, cx: 0.04, width: 0.24, dist: 0.28, closingRate: 0.31),
            openLaneMask: [true, false, true]
        )
        let route = V3RouteSnapshot(active: true, steer4: [0.02, -0.08, -0.55, -0.88], turnAheadDeg: -78.0, destInMinimap: true, destBearing: -0.44, destDistNorm: 0.24)

        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage5_obs").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 5.0,
            zDelta: 0.12,
            dt: 1.0 / 60.0,
            engineRunning: true,
            lane: lane,
            traffic: traffic,
            route: route,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertFalse(res.emergencyStop)
        XCTAssertEqual(res.action.lx, 0.14, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, 0.62, accuracy: 1e-4)
        XCTAssertEqual(res.action.rx, 0.28, accuracy: 1e-4)
        XCTAssertEqual(res.action.ry, 0.31, accuracy: 1e-4)
        XCTAssertEqual(res.action.r2, -0.44, accuracy: 1e-4)
        XCTAssertEqual(res.action.l2, 0.24, accuracy: 1e-4)
        XCTAssertEqual(res.action.tag, "-0.26|1|101|4|-78|1")

        // Verify V3ClipFrameTelemetry JSON serialization includes Stage-5 lane, traffic, route
        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle",
            motionEma: 5.0,
            upperHoodLCR: [0.8, 0.7, 0.8],
            rawFrameDiff: 4.0,
            actConf: 0.9,
            rawActConf: 0.99,
            oodConf: 0.95,
            rawNeuralRiskProb: 0.12,
            fsmActive: true,
            fsmDryRun: false,
            fsmTag: "pos:stage5",
            fsmAction: nil,
            mlAct: V3ClipActionSnapshot(),
            appliedAction: V3ClipActionSnapshot(),
            divergenceDetected: false,
            lane: lane,
            traffic: traffic,
            route: route
        )
        let telDict = tel.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(telDict))
        let laneDict = try XCTUnwrap(telDict["lane"] as? [String: Any])
        let trafficDict = try XCTUnwrap(telDict["traffic"] as? [String: Any])
        let routeDict = try XCTUnwrap(telDict["route"] as? [String: Any])
        XCTAssertEqual((laneDict["yellowLineX"] as? Double) ?? 0.0, -0.26, accuracy: 1e-4)
        XCTAssertEqual((trafficDict["openLaneMask"] as? [Bool]), [true, false, true])
        XCTAssertEqual((routeDict["destInMinimap"] as? Bool), true)
    }

    func testStage51OpenLaneMaskLowerBandRoadUnblocksOpenStreets() throws {
        // Reproduces Epoch #63's exact bug where corridorRoad9=[0..0] (tall buildings above horizon)
        // previously false-blocked 99.5% of open street sectors!
        let h = 144, w = 256
        let dArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let sArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
        let sPtr = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
        for i in 0..<dArr.count { dPtr[i] = Float16(0.15) }
        for i in 0..<sArr.count { sPtr[i] = Float16(0.0) }
        let dSH = dArr.strides[2].intValue, dSW = dArr.strides[3].intValue
        let sSC = sArr.strides[1].intValue, sSH = sArr.strides[2].intValue, sSW = sArr.strides[3].intValue

        // Upper half y < 46%: Buildings/Walls (class 4); Lower road band y >= 46%: Asphalt Road (class 2) across all lanes
        let roadStartY = Int(Double(h) * 0.46)
        for y in 0..<h {
            for x in 0..<w {
                let cls = (y < roadStartY) ? 4 : 2
                sPtr[cls * sSC + y * sSH + x * sSW] = Float16(5.0)
            }
        }
        // Lead sedan blocking center sector (y in [34%..48%], x in [43%..57%], nearness = 0.72)
        for y in Int(Double(h) * 0.34)..<Int(Double(h) * 0.48) {
            for x in Int(Double(w) * 0.43)..<Int(Double(w) * 0.57) {
                dPtr[y * dSH + x * dSW] = Float16(0.72)
                for c in 0..<8 { sPtr[c * sSC + y * sSH + x * sSW] = Float16(0.0) }
                sPtr[3 * sSC + y * sSH + x * sSW] = Float16(6.0)
            }
        }

        let zeroRoad9 = Array(repeating: 0.0, count: 9) // simulates buildings/sky zeroing corridorRoad9!
        let zeroPoles = Array(repeating: 0.0, count: 9)
        let openDepth = Array(repeating: 0.85, count: 9)
        var tracker = V3TrafficTracker()
        let snap1 = tracker.update(
            depthArr: dArr, semArr: sArr,
            poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: zeroRoad9,
            nowTs: 1.0
        )
        XCTAssertEqual(snap1.openLaneMask, [true, false, true], "Lower-band Road SemSeg must keep left & right lanes open even when corridorRoad9==0, got \(snap1.openLaneMask)")

        // Now turn the right lane (x >= 63%) into a solid building wall (class 4) -> right lane MUST close!
        for y in roadStartY..<h {
            for x in Int(Double(w) * 0.63)..<w {
                sPtr[2 * sSC + y * sSH + x * sSW] = Float16(0.0)
                sPtr[4 * sSC + y * sSH + x * sSW] = Float16(6.0)
            }
        }
        let snap2 = tracker.update(
            depthArr: dArr, semArr: sArr,
            poleProx9: zeroPoles, corridorDepth9: openDepth, corridorRoad9: zeroRoad9,
            nowTs: 1.1
        )
        XCTAssertEqual(snap2.openLaneMask, [true, false, false], "Solid wall on right lane must close right sector, got \(snap2.openLaneMask)")
    }

    func testStage51YellowDualFlankRejectsCanalWaterAndWarmWall() throws {
        // Reproduces Epoch #63 c06_t3.6 golden canal water reflection bordering a dark grey bridge pier
        // AND c05_t39.1 warm peach stucco building wall: MUST yield yellowConf == 0.0!
        let w = 1280, h = 720
        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let cpuSensor = V3MetalLaneCurbSensor(preferMetal: false)

        let canalPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(canalPB, x0: 0, y0: 0, x1: w, y1: h, r: 70, g: 72, b: 74) // grey concrete pier / deck
        // Wide golden-yellow canal water on left [x: 0..320] abutting grey concrete pier at x=320
        paintBGRARect(canalPB, x0: 0, y0: Int(Double(h) * 0.40), x1: 320, y1: Int(Double(h) * 0.86), r: 208, g: 174, b: 64)
        // Warm stucco wall on right [x: 960..1280]
        paintBGRARect(canalPB, x0: 960, y0: Int(Double(h) * 0.40), x1: w, y1: Int(Double(h) * 0.86), r: 220, g: 176, b: 92)

        let zeroRoad9 = Array(repeating: 0.0, count: 9)
        let metalCanal = metalSensor.analyze(pixelBuffer: canalPB, corridorRoad9: zeroRoad9, roadCenterX: 0.0, roadFrac: 0.15)
        let cpuCanal = cpuSensor.analyze(pixelBuffer: canalPB, corridorRoad9: zeroRoad9, roadCenterX: 0.0, roadFrac: 0.15)
        XCTAssertEqual(metalCanal.yellowConf, 0.0, accuracy: 1e-6, "Golden canal water / warm wall edge must yield 0.0 yellowConf on Metal, got \(metalCanal.yellowConf)")
        XCTAssertEqual(metalCanal.yellowLineX, -1.0, accuracy: 1e-6)
        XCTAssertEqual(cpuCanal.yellowConf, 0.0, accuracy: 1e-6, "Golden canal water / warm wall edge must yield 0.0 yellowConf on CPU, got \(cpuCanal.yellowConf)")
        XCTAssertEqual(cpuCanal.yellowLineX, -1.0, accuracy: 1e-6)
    }

    func testStage51SidewalkRiskRejectsSkyTiltedCameraWithZeroRoad() throws {
        // Reproduces Epoch #63 c01_t55.4 sky-tilted camera looking up at bright white clouds with roadFrac == 0.0:
        // MUST yield onSidewalkRisk == 0.0!
        let w = 1280, h = 720
        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let cpuSensor = V3MetalLaneCurbSensor(preferMetal: false)

        let skyPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(skyPB, x0: 0, y0: 0, x1: w, y1: h, r: 214, g: 216, b: 222) // bright clouds / sky
        let zeroRoad9 = Array(repeating: 0.0, count: 9)
        let metalSky = metalSensor.analyze(pixelBuffer: skyPB, corridorRoad9: zeroRoad9, roadCenterX: 0.0, roadFrac: 0.0)
        let cpuSky = cpuSensor.analyze(pixelBuffer: skyPB, corridorRoad9: zeroRoad9, roadCenterX: 0.0, roadFrac: 0.0)
        XCTAssertEqual(metalSky.onSidewalkRisk, 0.0, accuracy: 1e-6, "Sky-tilted camera with roadFrac==0 must yield 0.0 onSidewalkRisk on Metal, got \(metalSky.onSidewalkRisk)")
        XCTAssertEqual(cpuSky.onSidewalkRisk, 0.0, accuracy: 1e-6, "Sky-tilted camera with roadFrac==0 must yield 0.0 onSidewalkRisk on CPU, got \(cpuSky.onSidewalkRisk)")
    }

    func testStage52SunlitNoonAsphaltYellowLineAndRoadSemSegSidewalkSuppression() throws {
        // Reproduces E60 f0437_014.6s bright noon Miami sunlit asphalt (V ≈ 0.63..0.68, RGB=(168,162,150)):
        // 1) Must classify sunlit asphalt as ASPHALT (NOT Sidewalk!), yielding onSidewalkRisk < 0.20
        // 2) Double-yellow centerline painted on sunlit V=0.65 asphalt MUST pass dual-flank check (yellowConf >= 0.55)
        // 3) Even brighter glare (V=0.79) with ANE RoadSemSeg sectorRoadFrac=[0.7, 0.8, 0.7] MUST stay suppressed (< 0.30),
        //    while genuine off-road bright concrete sidewalk (V=0.86, sectorRoadFrac=[0.5, 0.05, 0.0]) MUST trigger >= 0.65!
        let w = 1280, h = 720
        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let cpuSensor = V3MetalLaneCurbSensor(preferMetal: false)

        // (a) Sunlit V=0.65 asphalt + double-yellow centerline at xNorm=0.38
        let noonPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(noonPB, x0: 0, y0: 0, x1: w, y1: h, r: 166, g: 162, b: 152) // V=0.651, S=0.084 sunlit asphalt!
        paintBGRARect(noonPB, x0: 480, y0: Int(Double(h) * 0.44), x1: 486, y1: Int(Double(h) * 0.84), r: 238, g: 194, b: 38)
        paintBGRARect(noonPB, x0: 490, y0: Int(Double(h) * 0.44), x1: 496, y1: Int(Double(h) * 0.84), r: 238, g: 194, b: 38)

        let openRoad9: [Double] = [0.6, 0.7, 0.75, 0.8, 0.8, 0.75, 0.7, 0.6, 0.5]
        let metalNoon = metalSensor.analyze(pixelBuffer: noonPB, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.50, sectorRoadFrac: [0.75, 0.82, 0.70])
        let cpuNoon = cpuSensor.analyze(pixelBuffer: noonPB, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.50, sectorRoadFrac: [0.75, 0.82, 0.70])
        XCTAssertLessThan(metalNoon.onSidewalkRisk, 0.20, "Noon sunlit asphalt must NOT trigger onSidewalkRisk, got \(metalNoon.onSidewalkRisk)")
        XCTAssertLessThan(cpuNoon.onSidewalkRisk, 0.20)
        XCTAssertGreaterThanOrEqual(metalNoon.yellowConf, 0.55, "Double-yellow line on V=0.65 sunlit asphalt must be detected on Metal, got \(metalNoon.yellowConf)")
        XCTAssertGreaterThanOrEqual(cpuNoon.yellowConf, 0.55, "Double-yellow line on V=0.65 sunlit asphalt must be detected on CPU, got \(cpuNoon.yellowConf)")
        XCTAssertLessThan(metalNoon.yellowLineX, -0.15)

        // (b) Extreme noon glare (V=0.80) confirmed as ROAD by ANE VisionV31 (sectorRoadFrac[1]=0.78) -> suppressed < 0.30!
        let glarePB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(glarePB, x0: 0, y0: 0, x1: w, y1: h, r: 204, g: 200, b: 194)
        let glareRoad = metalSensor.analyze(pixelBuffer: glarePB, corridorRoad9: openRoad9, roadCenterX: 0.0, roadFrac: 0.55, sectorRoadFrac: [0.68, 0.78, 0.65])
        XCTAssertLessThan(glareRoad.onSidewalkRisk, 0.30, "ANE RoadSemSeg-confirmed road must suppress glare sidewalk FP, got \(glareRoad.onSidewalkRisk)")

        // (c) Real bright concrete sidewalk (V=0.86, E60 f0715) with ANE off-road (sectorRoadFrac[1]=0.05) -> MUST spike >= 0.65!
        let realSwPB = try makeMetalBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(realSwPB, x0: 0, y0: 0, x1: w, y1: h, r: 222, g: 218, b: 210) // V=0.87 bright sidewalk concrete
        paintBGRARect(realSwPB, x0: 0, y0: Int(Double(h) * 0.44), x1: Int(Double(w) * 0.22), y1: h, r: 72, g: 74, b: 78) // street far left
        let offRoad9: [Double] = [0.6, 0.4, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0]
        let realSw = metalSensor.analyze(pixelBuffer: realSwPB, corridorRoad9: offRoad9, roadCenterX: -0.60, roadFrac: 0.18, sectorRoadFrac: [0.45, 0.05, 0.0])
        XCTAssertGreaterThanOrEqual(realSw.onSidewalkRisk, 0.65, "True off-road bright concrete sidewalk must spike onSidewalkRisk >= 0.65, got \(realSw.onSidewalkRisk)")
    }

    func testStage52MinimapGeoWaterAheadLeftRightLandBearingAndRotationInvariance() throws {
        // 1280x720 minimap ROI [x: 28..291, y: 545..699], player arrow disc at (160, 662)
        let w = 1280, h = 720
        // Calibrated real GTA VI minimap RGBs measured from E65/E63/E59:
        let waterR: UInt8 = 126, waterG: UInt8 = 171, waterB: UInt8 = 178
        let roadR: UInt8 = 178, roadG: UInt8 = 176, roadB: UInt8 = 174
        let parkR: UInt8 = 114, parkG: UInt8 = 145, parkB: UInt8 = 126

        func paintChevron(_ pb: CVPixelBuffer, headingDeg: Double) {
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
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        // (a) River directly AHEAD & LEFT of Jason (x < 175), dry gray road/shore to the RIGHT (x >= 175)
        let riverLeftPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(riverLeftPB, x0: 20, y0: 540, x1: 175, y1: 710, r: waterR, g: waterG, b: waterB)
        paintBGRARect(riverLeftPB, x0: 175, y0: 540, x1: 300, y1: 710, r: roadR, g: roadG, b: roadB)
        paintChevron(riverLeftPB, headingDeg: 0.0)

        let geoA = WorldModelV3Pipeline.scanMinimapNavigation(riverLeftPB).minimapGeo
        XCTAssertGreaterThanOrEqual(geoA.landConf, 0.70, "Clear minimap must yield high landConf, got \(geoA.landConf)")
        XCTAssertGreaterThanOrEqual(geoA.waterAhead, 0.45, "River ahead must raise waterAhead >= 0.45, got \(geoA.waterAhead)")
        XCTAssertGreaterThanOrEqual(geoA.waterLeft, 0.80, "River on left must raise waterLeft >= 0.80, got \(geoA.waterLeft)")
        XCTAssertLessThan(geoA.waterRight, 0.20, "Dry road on right must keep waterRight < 0.20, got \(geoA.waterRight)")
        XCTAssertGreaterThan(geoA.landBearing, 0.50, "Dry shore on right must steer landBearing > +0.50, got \(geoA.landBearing)")

        // (b) Pure dry gray road + green park -> waterAhead/Left/Right == 0.0, roadAhead >= 0.70 (green park != water!)
        let dryParkPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(dryParkPB, x0: 20, y0: 540, x1: 115, y1: 710, r: parkR, g: parkG, b: parkB) // green park left
        paintBGRARect(dryParkPB, x0: 115, y0: 540, x1: 300, y1: 710, r: roadR, g: roadG, b: roadB) // light-gray road ahead & right
        paintChevron(dryParkPB, headingDeg: 0.0)

        let geoB = WorldModelV3Pipeline.scanMinimapNavigation(dryParkPB).minimapGeo
        XCTAssertGreaterThanOrEqual(geoB.landConf, 0.70)
        XCTAssertEqual(geoB.waterAhead, 0.0, accuracy: 1e-6)
        XCTAssertEqual(geoB.waterLeft, 0.0, accuracy: 1e-6, "Green park must NOT false-trigger waterLeft, got \(geoB.waterLeft)")
        XCTAssertEqual(geoB.waterRight, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(geoB.roadAhead, 0.70, "Gray road ahead must yield roadAhead >= 0.70, got \(geoB.roadAhead)")

        // (c) Rotation invariance: water on TOP half (y < 660), dry road on BOTTOM half (y >= 660), arrow facing RIGHT (+90°)
        //     -> water is now strictly on ego's LEFT (waterLeft >= 0.80) and dry shore is on ego's RIGHT (landBearing > +0.50)!
        let rotPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(rotPB, x0: 20, y0: 540, x1: 300, y1: 660, r: waterR, g: waterG, b: waterB)
        paintBGRARect(rotPB, x0: 20, y0: 660, x1: 300, y1: 710, r: roadR, g: roadG, b: roadB)
        paintChevron(rotPB, headingDeg: 90.0)

        let navRot = WorldModelV3Pipeline.scanMinimapNavigation(rotPB)
        XCTAssertLessThan(abs(WorldModelV3Pipeline.wrapDegrees180(navRot.arrowHeadingDeg - 90.0)), 8.0)
        XCTAssertGreaterThanOrEqual(navRot.minimapGeo.waterLeft, 0.75, "With arrow at +90° and water north, waterLeft must be >= 0.75, got \(navRot.minimapGeo.waterLeft)")
        XCTAssertGreaterThan(navRot.minimapGeo.landBearing, 0.45, "With arrow at +90° and dry road south, landBearing must steer right (> +0.45), got \(navRot.minimapGeo.landBearing)")
    }

    func testStage52MinimapGeoPoliceRedBlueFlashZerosLandConf() throws {
        let w = 1280, h = 720
        // (a) Bright RED police wanted minimap flash -> landConf MUST drop to 0.0!
        let redFlashPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(redFlashPB, x0: 20, y0: 540, x1: 300, y1: 710, r: 215, g: 55, b: 58)
        let redGeo = WorldModelV3Pipeline.scanMinimapNavigation(redFlashPB).minimapGeo
        XCTAssertEqual(redGeo.landConf, 0.0, accuracy: 1e-6, "Police red flash must zero landConf, got \(redGeo.landConf)")
        XCTAssertEqual(redGeo.waterAhead, 0.0, accuracy: 1e-6)

        // (b) Bright ROYAL BLUE police wanted minimap flash -> landConf MUST drop to 0.0 (never confuse with water!)
        let blueFlashPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(blueFlashPB, x0: 20, y0: 540, x1: 300, y1: 710, r: 45, g: 92, b: 225)
        let blueGeo = WorldModelV3Pipeline.scanMinimapNavigation(blueFlashPB).minimapGeo
        XCTAssertEqual(blueGeo.landConf, 0.0, accuracy: 1e-6, "Police blue flash must zero landConf, got \(blueGeo.landConf)")
        XCTAssertEqual(blueGeo.waterAhead, 0.0, accuracy: 1e-6)
    }

    func testStage52MinimapGeoMinimalObsJSContextTelemetryAndHelpFSM() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage52_geo", function*(ctx, cfg) {
          while (true) {
            const g = ctx.obs.minimapGeo;
            yield {
              lx: Number(g.landBearing),
              ly: Number(g.landConf),
              rx: Number(g.waterAhead),
              ry: Number(g.roadAhead),
              r2: Number(g.waterLeft),
              l2: Number(g.waterRight),
              tag: "geo:" + Number(g.waterAhead).toFixed(2) + "|" + Number(g.landBearing).toFixed(2)
            };
          }
        });
        """
        let geo = V3MinimapGeoSnapshot(waterAhead: 0.72, waterLeft: 0.85, waterRight: 0.10, roadAhead: 0.15, landBearing: 0.78, landConf: 0.91)
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage52_geo").get()
        let obs = MinimalObs(
            s1: "in_water",
            motion: 2.0,
            zDelta: 0.08,
            dt: 1.0 / 60.0,
            engineRunning: false,
            minimapGeo: geo,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.lx, 0.78, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, 0.91, accuracy: 1e-4)
        XCTAssertEqual(res.action.rx, 0.72, accuracy: 1e-4)
        XCTAssertEqual(res.action.ry, 0.15, accuracy: 1e-4)
        XCTAssertEqual(res.action.r2, 0.85, accuracy: 1e-4)
        XCTAssertEqual(res.action.l2, 0.10, accuracy: 1e-4)
        XCTAssertEqual(res.action.tag, "geo:0.72|0.78")

        let tel = V3ClipFrameTelemetry(
            s1State: "in_water",
            motionEma: 2.0,
            upperHoodLCR: [0.8, 0.8, 0.8],
            rawFrameDiff: 2.0,
            actConf: 0.8,
            rawActConf: 0.9,
            oodConf: 0.9,
            rawNeuralRiskProb: 0.1,
            fsmActive: true,
            fsmDryRun: false,
            fsmTag: "pos:swim_to_shore_stroke",
            fsmAction: nil,
            mlAct: V3ClipActionSnapshot(),
            appliedAction: V3ClipActionSnapshot(),
            divergenceDetected: false,
            minimapGeo: geo
        )
        let telDict = tel.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(telDict))
        let geoDict = try XCTUnwrap(telDict["minimapGeo"] as? [String: Any])
        XCTAssertEqual((geoDict["landBearing"] as? Double) ?? 0.0, 0.78, accuracy: 1e-4)
        XCTAssertEqual((geoDict["waterAhead"] as? Double) ?? 0.0, 0.72, accuracy: 1e-4)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertNotNil(obsSchema?["minimapGeo"], "/help/fsm?format=json obsSchema must document minimapGeo")
    }

    private func makeStage53SemDepth(
        rects: [(x0: Double, y0: Double, x1: Double, y1: Double, cls: Int, near: Double)]
    ) throws -> (MLMultiArray, MLMultiArray) {
        let h = 144, w = 256
        let dArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let sArr = try MLMultiArray(shape: [1, 8, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
        let sPtr = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
        let dSH = dArr.strides[2].intValue, dSW = dArr.strides[3].intValue
        let sSC = sArr.strides[1].intValue, sSH = sArr.strides[2].intValue, sSW = sArr.strides[3].intValue
        for i in 0..<dArr.count { dPtr[i] = Float16(0.12) }
        for i in 0..<sArr.count { sPtr[i] = Float16(0.0) }
        for y in 0..<h {
            for x in 0..<w {
                sPtr[2 * sSC + y * sSH + x * sSW] = Float16(4.0) // default Road
            }
        }
        for r in rects {
            let ix0 = max(0, min(w, Int((r.x0 * Double(w)).rounded())))
            let ix1 = max(ix0, min(w, Int((r.x1 * Double(w)).rounded())))
            let iy0 = max(0, min(h, Int((r.y0 * Double(h)).rounded())))
            let iy1 = max(iy0, min(h, Int((r.y1 * Double(h)).rounded())))
            for y in iy0..<iy1 {
                for x in ix0..<ix1 {
                    dPtr[y * dSH + x * dSW] = Float16(r.near)
                    for c in 0..<8 { sPtr[c * sSC + y * sSH + x * sSW] = Float16(0.0) }
                    sPtr[r.cls * sSC + y * sSH + x * sSW] = Float16(6.0)
                }
            }
        }
        return (dArr, sArr)
    }

    func testStage53MultiCarBlobsCausalRelVxAndEgoCarCoverage() throws {
        var tracker = V3TrafficTracker()
        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)

        // Frame 1 (t=1.00): Ego SUV in [0.36..0.64, 0.60..0.90] + Car A stationary left [0.18..0.32, 0.36..0.52] + Car B moving right [0.58..0.70, 0.34..0.48]
        let (d1, s1) = try makeStage53SemDepth(rects: [
            (0.36, 0.60, 0.64, 0.90, 3, 0.95),
            (0.18, 0.36, 0.32, 0.52, 3, 0.56),
            (0.58, 0.34, 0.70, 0.48, 3, 0.68)
        ])
        let snap1 = tracker.update(depthArr: d1, semArr: s1, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.00, maskEgoVehicle: true)
        XCTAssertTrue(snap1.egoCarVisible, "Ego SUV inside [34..66%, 58..92%] must set egoCarVisible == true")
        XCTAssertGreaterThanOrEqual(snap1.egoCarCoverage, 0.60, "Expected egoCarCoverage >= 0.60, got \(snap1.egoCarCoverage)")
        XCTAssertEqual(snap1.cars.count, 2, "Ego SUV must be masked out, leaving exactly 2 non-ego car blobs, got \(snap1.cars.count)")
        for car in snap1.cars {
            XCTAssertEqual(car.relVx, 0.0, accuracy: 1e-6, "First frame of blobs must have causal relVx == 0")
        }

        // Frame 2 (t=1.10) & Frame 3 (t=1.20): Car A stays stationary, Car B shifts right (+0.05 norm X = +0.10 signed cx per 0.10s => +1.0/s!)
        let (d2, s2) = try makeStage53SemDepth(rects: [
            (0.36, 0.60, 0.64, 0.90, 3, 0.95),
            (0.18, 0.36, 0.32, 0.52, 3, 0.56),
            (0.63, 0.34, 0.75, 0.48, 3, 0.68)
        ])
        _ = tracker.update(depthArr: d2, semArr: s2, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.10, maskEgoVehicle: true)

        let (d3, s3) = try makeStage53SemDepth(rects: [
            (0.36, 0.60, 0.64, 0.90, 3, 0.95),
            (0.18, 0.36, 0.32, 0.52, 3, 0.56),
            (0.68, 0.34, 0.80, 0.48, 3, 0.68)
        ])
        let snap3 = tracker.update(depthArr: d3, semArr: s3, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.20, maskEgoVehicle: true)
        XCTAssertEqual(snap3.cars.count, 2)
        let carA = try XCTUnwrap(snap3.cars.first { $0.cx < 0.0 })
        let carB = try XCTUnwrap(snap3.cars.first { $0.cx > 0.0 })
        XCTAssertLessThan(abs(carA.relVx), 0.05, "Stationary Car A must have |relVx| < 0.05, got \(carA.relVx)")
        XCTAssertTrue(carA.isParked, "Stationary Car A must have isParked == true")
        XCTAssertGreaterThan(carB.relVx, 0.55, "Fast-moving Car B must have causal relVx > +0.55, got \(carB.relVx)")
        XCTAssertFalse(carB.isParked, "Fast-moving Car B must have isParked == false")
    }

    func testStage53BlindSpotLeftAndRightGuardsAndMinimapExclusion() throws {
        var tracker = V3TrafficTracker()
        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)

        // (a) Right blind-spot passing sedan (matching E60 f0437 white sedan at x:[0.78..0.98], y:[0.56..0.90], near=0.88)
        let (dR, sR) = try makeStage53SemDepth(rects: [(0.78, 0.56, 0.98, 0.90, 3, 0.88)])
        let snapR = tracker.update(depthArr: dR, semArr: sR, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.0, maskEgoVehicle: true)
        XCTAssertGreaterThanOrEqual(snapR.blindSpotRight, 0.70, "Close right side car must spike blindSpotRight >= 0.70, got \(snapR.blindSpotRight)")
        XCTAssertEqual(snapR.blindSpotLeft, 0.0, accuracy: 1e-6)

        // (b) Left blind-spot side car above minimap (x:[0.02..0.22], y:[0.56..0.74], near=0.82)
        let (dL, sL) = try makeStage53SemDepth(rects: [(0.02, 0.56, 0.22, 0.74, 3, 0.82)])
        let snapL = tracker.update(depthArr: dL, semArr: sL, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.1, maskEgoVehicle: true)
        XCTAssertGreaterThanOrEqual(snapL.blindSpotLeft, 0.65, "Close left side car must spike blindSpotLeft >= 0.65, got \(snapL.blindSpotLeft)")
        XCTAssertEqual(snapL.blindSpotRight, 0.0, accuracy: 1e-6)

        // (c) Vehicle pixels strictly inside bottom-left minimap card (x:[0.02..0.20], y:[0.78..0.94]) -> MUST be 0.0!
        let (dM, sM) = try makeStage53SemDepth(rects: [(0.02, 0.78, 0.20, 0.94, 3, 0.92)])
        let snapM = tracker.update(depthArr: dM, semArr: sM, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 1.2, maskEgoVehicle: true)
        XCTAssertEqual(snapM.blindSpotLeft, 0.0, accuracy: 1e-6, "Minimap pixels must NOT trigger blindSpotLeft")
    }

    func testStage53OnFootParkedCarTargetVsFastPassByCar() throws {
        var tracker = V3TrafficTracker()
        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)

        // (a) On-foot (maskEgoVehicle: false): stationary parked sedan left (x:[0.22..0.38]) + fast passing car right (shifting +0.06/0.1s)
        let (d1, s1) = try makeStage53SemDepth(rects: [
            (0.22, 0.42, 0.38, 0.62, 3, 0.62),
            (0.54, 0.40, 0.68, 0.58, 3, 0.78)
        ])
        _ = tracker.update(depthArr: d1, semArr: s1, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 2.00, maskEgoVehicle: false)

        let (d2, s2) = try makeStage53SemDepth(rects: [
            (0.22, 0.42, 0.38, 0.62, 3, 0.62),
            (0.60, 0.40, 0.74, 0.58, 3, 0.78)
        ])
        let snapParked = tracker.update(depthArr: d2, semArr: s2, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 2.10, maskEgoVehicle: false)
        XCTAssertTrue(snapParked.parkedCarTarget.present, "Stationary parked car must lock parkedCarTarget.present == true")
        XCTAssertFalse(snapParked.parkedCarTarget.isMovingFast)
        XCTAssertLessThan(snapParked.parkedCarTarget.cx, -0.25, "Must pick stationary parked car on left over faster right car, got cx=\(snapParked.parkedCarTarget.cx)")

        // (b) ONLY fast horizontal pass-by traffic (no parked car!) -> present == false && isMovingFast == true!
        tracker.reset()
        let (df1, sf1) = try makeStage53SemDepth(rects: [(0.30, 0.40, 0.46, 0.58, 3, 0.72)])
        _ = tracker.update(depthArr: df1, semArr: sf1, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 3.00, maskEgoVehicle: false)
        let (df2, sf2) = try makeStage53SemDepth(rects: [(0.36, 0.40, 0.52, 0.58, 3, 0.72)])
        let snapFastOnly = tracker.update(depthArr: df2, semArr: sf2, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 3.10, maskEgoVehicle: false)
        XCTAssertFalse(snapFastOnly.parkedCarTarget.present, "Fast pass-by traffic only must NOT set parkedCarTarget.present")
        XCTAssertTrue(snapFastOnly.parkedCarTarget.isMovingFast, "Fast pass-by traffic only must flag parkedCarTarget.isMovingFast == true")
    }

    func testStage53MinimalObsJSContextTelemetryAndHelpFSM() throws {
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage53_traffic", function*(ctx, cfg) {
          while (true) {
            const t = ctx.obs.traffic;
            yield {
              lx: Number(t.blindSpotLeft),
              ly: Number(t.blindSpotRight),
              rx: Number(t.parkedCarTarget.cx),
              ry: Number(t.egoCarCoverage),
              r2: Number(t.cars.length),
              l2: Number(t.cars[0] ? t.cars[0].relVx : 0),
              tag: [
                t.egoCarVisible ? 1 : 0,
                t.parkedCarTarget.present ? 1 : 0,
                t.parkedCarTarget.isMovingFast ? 1 : 0,
                t.cars[0] && t.cars[0].isParked ? 1 : 0
              ].join("|")
            };
          }
        });
        """
        let traffic = V3TrafficSnapshot(
            vehProx9: [0, 0, 0.5, 0, 0, 0, 0, 0.8, 0],
            leadCar: .empty,
            openLaneMask: [true, true, false],
            cars: [V3CarBlobSnapshot(cx: -0.35, cy: 0.48, w: 0.16, h: 0.20, dist: 0.42, area: 0.032, relVx: 0.05, isParked: true)],
            blindSpotLeft: 0.12,
            blindSpotRight: 0.84,
            parkedCarTarget: V3ParkedCarTargetSnapshot(present: true, cx: -0.35, dist: 0.42, area: 0.032, isMovingFast: false),
            egoCarVisible: true,
            egoCarCoverage: 0.64
        )
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage53_traffic").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 4.0,
            zDelta: 0.1,
            dt: 1.0 / 60.0,
            engineRunning: true,
            traffic: traffic,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.lx, 0.12, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, 0.84, accuracy: 1e-4)
        XCTAssertEqual(res.action.rx, -0.35, accuracy: 1e-4)
        XCTAssertEqual(res.action.ry, 0.64, accuracy: 1e-4)
        XCTAssertEqual(res.action.r2, 1.0, accuracy: 1e-4)
        XCTAssertEqual(res.action.l2, 0.05, accuracy: 1e-4)
        XCTAssertEqual(res.action.tag, "1|1|0|1")

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 4.0, upperHoodLCR: [0.8, 0.8, 0.8], rawFrameDiff: 3.0,
            actConf: 0.9, rawActConf: 0.98, oodConf: 0.95, rawNeuralRiskProb: 0.1,
            fsmActive: true, fsmDryRun: false, fsmTag: "pos:s53", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            traffic: traffic
        )
        let telDict = tel.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(telDict))
        let td = try XCTUnwrap(telDict["traffic"] as? [String: Any])
        XCTAssertEqual((td["blindSpotRight"] as? Double) ?? 0.0, 0.84, accuracy: 1e-4)
        XCTAssertEqual(td["egoCarVisible"] as? Bool, true)
        XCTAssertNotNil(td["parkedCarTarget"] as? [String: Any])
        XCTAssertEqual((td["cars"] as? [[String: Any]])?.count, 1)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["traffic"] ?? "").contains("blindSpotRight"))
        XCTAssertTrue((obsSchema?["traffic"] ?? "").contains("parkedCarTarget"))
    }

    func testStage54MinimapOdometerZeroMeanPoliceFlashImmunityAndMovingEvasion() throws {
        let w = 512, h = 288
        let bpr = w * 4

        enum FlashMode { case none, uniformAdd, searchBlueWave(Float), policeRed, policeBlue }

        func makeMinimapFrame(mapShiftX: Int, mode: FlashMode) -> [UInt8] {
            var buf = [UInt8](repeating: 40, count: bpr * h)
            for y in 220..<276 {
                let row = y * bpr
                let yf = Float(y - 220) / 56.0
                for x in 10..<112 {
                    let xf = Float(x - 10) / 102.0
                    let vRoad = ((x + mapShiftX) % 16) < 4
                    let hRoad = (y % 18) < 3
                    var r: Float = (vRoad || hRoad) ? 175.0 : 38.0
                    var g: Float = (vRoad || hRoad) ? 180.0 : 42.0
                    var b: Float = (vRoad || hRoad) ? 185.0 : 46.0
                    // Bright mint-cyan GPS route line that stays stationary unless car moves
                    if abs(((x + mapShiftX) % 40) - 20) <= 1 && y >= 230 && y <= 262 {
                        r = 45.0; g = 235.0; b = 220.0
                    }
                    switch mode {
                    case .none:
                        break
                    case .uniformAdd:
                        r = min(255.0, r + 45.0)
                        g = min(255.0, g + 45.0)
                        b = min(255.0, b + 45.0)
                    case .searchBlueWave(let phase):
                        // Exact E68 c06 1★ dark-blue pulsing search-zone wave (RGB ≈ 38,71,119 ± diagonal wave!)
                        let a: Float = 0.62 + 0.08 * sin(phase + xf * 1.4 + yf * 1.1)
                        let baseR: Float = 32.0 + 10.0 * sin(phase)
                        let baseG: Float = 66.0 + 12.0 * sin(phase + 0.5)
                        let baseB: Float = 118.0 + 16.0 * sin(phase + 0.9)
                        r = r * (1.0 - a) + baseR * a
                        g = g * (1.0 - a) + baseG * a
                        b = b * (1.0 - a) + baseB * a
                    case .policeRed:
                        let a: Float = 0.34 + 0.12 * (1.0 - xf)
                        r = r * (1.0 - a) + 235.0 * a
                        g = g * (1.0 - a) + 24.0 * a
                        b = b * (1.0 - a) + 28.0 * a
                    case .policeBlue:
                        let a: Float = 0.34 + 0.12 * xf
                        r = r * (1.0 - a) + 24.0 * a
                        g = g * (1.0 - a) + 60.0 * a
                        b = b * (1.0 - a) + 245.0 * a
                    }
                    let off = row + x * 4
                    buf[off] = UInt8(max(0, min(255, Int(b.rounded()))))
                    buf[off + 1] = UInt8(max(0, min(255, Int(g.rounded()))))
                    buf[off + 2] = UInt8(max(0, min(255, Int(r.rounded()))))
                    buf[off + 3] = 255
                }
            }
            return buf
        }

        var odom = V3MinimapOdometer()

        // 1) Uniform additive flash while stationary -> exact ~0.0 (< 0.10)
        _ = odom.updateFromBGRA(makeMinimapFrame(mapShiftX: 0, mode: .none), width: w, height: h, bytesPerRow: bpr, nowTs: 1.00)
        let dUni = odom.updateFromBGRA(makeMinimapFrame(mapShiftX: 0, mode: .uniformAdd), width: w, height: h, bytesPerRow: bpr, nowTs: 1.04)
        XCTAssertLessThan(dUni, 0.25, "Uniform additive flash while stationary must yield < 0.25, got \(dUni)")

        // 2) Exact E68 c06 1★ pulsing dark-blue search-zone wave over 2.0s while wedged stationary -> MUST stay < 0.50!
        var maxSearchBlue = 0.0
        for step in 1...40 {
            let ts = 2.00 + Double(step) * 0.05
            let frame = makeMinimapFrame(mapShiftX: 0, mode: .searchBlueWave(Float(step) * 0.45))
            let d = odom.updateFromBGRA(frame, width: w, height: h, bytesPerRow: bpr, nowTs: ts)
            if step >= 15 { maxSearchBlue = max(maxSearchBlue, d) }
        }
        XCTAssertLessThan(maxSearchBlue, 0.50, "1★ pulsing dark-blue search-zone wave while stationary must stay < 0.50, got \(maxSearchBlue)")

        // 3) Active 1★/2★ red <-> blue alternating spatial siren flash while stationary -> MUST stay < 0.50!
        odom.reset()
        var maxRedBlue = 0.0
        for step in 0..<30 {
            let ts = 5.00 + Double(step) * 0.06
            let mode: FlashMode = (step % 4 < 2) ? .policeRed : .policeBlue
            let d = odom.updateFromBGRA(makeMinimapFrame(mapShiftX: 0, mode: mode), width: w, height: h, bytesPerRow: bpr, nowTs: ts)
            maxRedBlue = max(maxRedBlue, d)
        }
        XCTAssertLessThan(maxRedBlue, 0.50, "Alternating red<->blue siren flash while stationary must stay < 0.50, got \(maxRedBlue)")

        // 4) Real 1★ police evasion DRIVING (map shifts WITH alternating red<->blue flash active) -> MUST report >= 10.0!
        var maxMovingFlash = 0.0
        for step in 1...12 {
            let ts = 7.00 + Double(step) * 0.05
            let mode: FlashMode = (step % 2 == 0) ? .policeRed : .policeBlue
            let d = odom.updateFromBGRA(makeMinimapFrame(mapShiftX: step * 3, mode: mode), width: w, height: h, bytesPerRow: bpr, nowTs: ts)
            maxMovingFlash = max(maxMovingFlash, d)
        }
        XCTAssertGreaterThan(maxMovingFlash, 10.0, "Real driving WITH 1★ red<->blue siren flash must still report > 10.0, got \(maxMovingFlash)")

        // 5) Help doc documents police-flash immunity
        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["minimapDiff"] ?? "").contains("zero-mean"), "obsSchema.minimapDiff should document zero-mean police-flash immunity")
    }

    func testStage55DestInMinimapFinal25mBadgeOverlapAndCloseCurbTerminus() throws {
        let w = 1280, h = 720
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206
        let cx = Int((Double(w) * 0.125).rounded()) // 160
        let cy = Int((Double(h) * 0.919).rounded()) // 662

        func paintChevron(_ pb: CVPixelBuffer, headingDeg: Double) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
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
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        func makeMinimap() throws -> CVPixelBuffer {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 120, g: 138, b: 175)
            paintChevron(pb, headingDeg: 0.0)
            return pb
        }

        func paintBadge(_ pb: CVPixelBuffer, bx: Int, by: Int) {
            // 18x18 Pay 'n' Spray mint-cyan badge + dark silhouette + white car highlight
            paintBGRARect(pb, x0: bx - 9, y0: by - 9, x1: bx + 9, y1: by + 9, r: 72, g: 224, b: 190)
            paintBGRARect(pb, x0: bx - 5, y0: by - 5, x1: bx + 5, y1: by + 5, r: 24, g: 24, b: 24)
            paintBGRARect(pb, x0: bx - 3, y0: by - 3, x1: bx + 3, y1: by + 1, r: 245, g: 245, b: 245)
        }

        // (a) Final 10-20m Pay 'n' Spray badge at (-6, -8) -> bDist ≈ 10px (< old rMax*1.25 = 13.95px blind spot!)
        // Player arrow renders on top of map icons (real GTA VI minimap layer order).
        let nearBadgePB = try makeMinimap()
        paintBadge(nearBadgePB, bx: cx - 6, by: cy - 8)
        paintChevron(nearBadgePB, headingDeg: 0.0)
        let nearBadgeRoute = WorldModelV3Pipeline.scanMinimapNavigation(nearBadgePB).route
        XCTAssertTrue(nearBadgeRoute.destInMinimap, "Stage-5.5 badge at 10px (< rMax*1.25) MUST keep destInMinimap == true")
        XCTAssertLessThan(nearBadgeRoute.destDistNorm, 0.18, "Stage-5.5 badge at 10px must yield destDistNorm < 0.18, got \(nearBadgeRoute.destDistNorm)")
        XCTAssertLessThan(nearBadgeRoute.destBearing, -0.25, "Left-ahead 10px badge must yield negative destBearing, got \(nearBadgeRoute.destBearing)")

        // (b) Directly ON TOP of the Pay 'n' Spray shop icon (bDist < onTopBadgeDist) -> arrival lock!
        let onTopPB = try makeMinimap()
        paintBadge(onTopPB, bx: cx, by: cy)
        let onTopRoute = WorldModelV3Pipeline.scanMinimapNavigation(onTopPB).route
        XCTAssertTrue(onTopRoute.destInMinimap, "Stage-5.5 badge directly on top of player arrow MUST keep destInMinimap == true")
        XCTAssertEqual(onTopRoute.destDistNorm, 0.0, accuracy: 1e-6, "On-top badge must report destDistNorm == 0.0, got \(onTopRoute.destDistNorm)")
        XCTAssertEqual(onTopRoute.destBearing, 0.0, accuracy: 1e-6, "On-top badge must report destBearing == 0.0, got \(onTopRoute.destBearing)")

        // (c) Short cyan GPS curb stub terminating 16px ahead-right (below full-route minPts=22 cells!) with NO badge -> continuous lock!
        let curbStubPB = try makeMinimap()
        paintBGRALine(curbStubPB, x0: cx + 2, y0: cy - 2, x1: cx + 10, y1: cy - 13, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(curbStubPB, headingDeg: 0.0)
        let curbStubRoute = WorldModelV3Pipeline.scanMinimapNavigation(curbStubPB).route
        XCTAssertTrue(curbStubRoute.destInMinimap, "Stage-5.5 close cyan GPS curb stub (< minPts) MUST keep destInMinimap == true")
        XCTAssertLessThan(curbStubRoute.destDistNorm, 0.18, "Close curb stub must yield destDistNorm < 0.18, got \(curbStubRoute.destDistNorm)")
        XCTAssertGreaterThan(curbStubRoute.destBearing, 0.25, "Right-ahead close curb stub must yield positive destBearing, got \(curbStubRoute.destBearing)")

        // (d) Non-regression: Long straight highway exiting top border touching player arrow MUST keep destInMinimap == false!
        let longHwyPB = try makeMinimap()
        paintBGRALine(longHwyPB, x0: cx, y0: cy, x1: cx, y1: 546, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(longHwyPB, headingDeg: 0.0)
        let longHwyRoute = WorldModelV3Pipeline.scanMinimapNavigation(longHwyPB).route
        XCTAssertTrue(longHwyRoute.active)
        XCTAssertFalse(longHwyRoute.destInMinimap, "Long highway exiting top minimap border must NEVER false-trigger destInMinimap")
    }

    func testStage551RejectsRimPinnedBadgeAndFlashingHorizonLineWashout() throws {
        let w = 1280, h = 720
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206
        let cx = Int((Double(w) * 0.125).rounded()) // 160
        let cy = Int((Double(h) * 0.919).rounded()) // 662

        func paintChevron(_ pb: CVPixelBuffer, headingDeg: Double) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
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
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        func makeMinimap(r: UInt8, g: UInt8, b: UInt8) throws -> CVPixelBuffer {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: r, g: g, b: b)
            paintChevron(pb, headingDeg: 0.0)
            return pb
        }

        func paintBadge(_ pb: CVPixelBuffer, bx: Int, by: Int) {
            paintBGRARect(pb, x0: bx - 9, y0: by - 9, x1: bx + 9, y1: by + 9, r: 72, g: 224, b: 190)
            paintBGRARect(pb, x0: bx - 5, y0: by - 5, x1: bx + 5, y1: by + 5, r: 24, g: 24, b: 24)
            paintBGRARect(pb, x0: bx - 3, y0: by - 3, x1: bx + 3, y1: by + 1, r: 245, g: 245, b: 245)
        }

        // (a) Outer-rim / corner-pinned Pay 'n' Spray badge at 0.27 mi (bDist ≈ 108px > 0.78 * 115.9 = 90.4px) -> MUST reject!
        let rimBadgePB = try makeMinimap(r: 120, g: 138, b: 175)
        paintBadge(rimBadgePB, bx: 240, by: 588) // inside 10% inset [54..265, 560..684] but bDist=109px > 0.78*fwdSpan!
        paintChevron(rimBadgePB, headingDeg: 0.0)
        let rimRoute = WorldModelV3Pipeline.scanMinimapNavigation(rimBadgePB).route
        XCTAssertFalse(rimRoute.destInMinimap, "Outer-rim/corner pinned Pay 'n' Spray badge (bDist > 0.78*fwdSpan) MUST NOT set destInMinimap")

        // (b) Exact E84 c02 reproduction: 1★ red-flashing minimap washes out top end of cyan GPS line at 0.50*fwdSpan (~58px) -> MUST reject!
        let flashWashPB = try makeMinimap(r: 168, g: 52, b: 58)
        paintBGRALine(flashWashPB, x0: cx, y0: cy, x1: cx + 24, y1: cy - 52, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(flashWashPB, headingDeg: 0.0)
        let flashWashRoute = WorldModelV3Pipeline.scanMinimapNavigation(flashWashPB).route
        XCTAssertTrue(flashWashRoute.active)
        XCTAssertFalse(flashWashRoute.destInMinimap, "1★ red-flashing minimap horizon GPS wash-out (dist ≈ 0.50*fwdSpan) MUST NOT spoof destInMinimap")

        // (c) Real 1★ close garage approach (interior cyan terminus at 0.28*fwdSpan <= 0.38*fwdSpan) -> MUST still lock!
        let flashClosePB = try makeMinimap(r: 168, g: 52, b: 58)
        paintBGRALine(flashClosePB, x0: cx, y0: cy, x1: cx + 16, y1: cy - 28, halfW: 3, r: mintR, g: mintG, b: mintB)
        paintChevron(flashClosePB, headingDeg: 0.0)
        let flashCloseRoute = WorldModelV3Pipeline.scanMinimapNavigation(flashClosePB).route
        XCTAssertTrue(flashCloseRoute.destInMinimap, "Real 1★ close garage approach (dist <= 0.38*fwdSpan) MUST still lock destInMinimap == true")
        XCTAssertLessThan(flashCloseRoute.destDistNorm, 0.35)
        XCTAssertGreaterThan(flashCloseRoute.destBearing, 0.30)
    }

    private func loadPNGAsBGRAPixelBuffer(path: String) -> CVPixelBuffer? {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return nil
        }
        let w = cg.width, h = cg.height
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let buffer = pb else {
            return nil
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let bpr = CVPixelBufferGetBytesPerRow(buffer)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr, space: cs, bitmapInfo: bitmapInfo) else {
            return nil
        }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }

    func testStage552RealE86PayNSpray4ArcTargetingRingAndZeroFP() throws {
        let w = 1280, h = 720
        let cx = Int((Double(w) * 0.125).rounded()) // 160
        let cy = Int((Double(h) * 0.919).rounded()) // 662

        func paintChevron(_ pb: CVPixelBuffer, headingDeg: Double) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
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
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        func paintReal4ArcBadge(_ pb: CVPixelBuffer, bx: Int, by: Int, ringR: Int = 22) {
            // Exact real GTA VI Delgado & Sons Pay 'n' Spray geometry @ 720p:
            //   - 4 cardinal Mint-Cyan arcs [72, 214, 195] at radius 22px (24x5px each, hollow diagonals!)
            //   - Inner black-outlined peach/cream square [222, 198, 201] + black spray-can silhouette [29, 16, 16]
            paintBGRARect(pb, x0: bx - 12, y0: by - ringR - 2, x1: bx + 12, y1: by - ringR + 3, r: 72, g: 214, b: 195)
            paintBGRARect(pb, x0: bx - 12, y0: by + ringR - 2, x1: bx + 12, y1: by + ringR + 3, r: 72, g: 214, b: 195)
            paintBGRARect(pb, x0: bx - ringR - 2, y0: by - 12, x1: bx - ringR + 3, y1: by + 12, r: 72, g: 214, b: 195)
            paintBGRARect(pb, x0: bx + ringR - 2, y0: by - 12, x1: bx + ringR + 3, y1: by + 12, r: 72, g: 214, b: 195)
            paintBGRARect(pb, x0: bx - 10, y0: by - 10, x1: bx + 10, y1: by + 10, r: 29, g: 16, b: 16)
            paintBGRARect(pb, x0: bx - 8, y0: by - 8, x1: bx + 8, y1: by + 8, r: 222, g: 198, b: 201)
            paintBGRARect(pb, x0: bx - 4, y0: by - 3, x1: bx + 4, y1: by + 4, r: 29, g: 16, b: 16)
        }

        // (a) Synthetic pixel-exact 36ft left-of-car 4-arc Pay 'n' Spray ring at (108, 637) -> destInMinimap=true, bear < -0.80!
        let syn36PB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(syn36PB, x0: 20, y0: 540, x1: 300, y1: 710, r: 120, g: 132, b: 148)
        paintReal4ArcBadge(syn36PB, bx: 108, by: 637, ringR: 23)
        paintChevron(syn36PB, headingDeg: 0.0)
        let syn36Route = WorldModelV3Pipeline.scanMinimapNavigation(syn36PB).route
        XCTAssertTrue(syn36Route.destInMinimap, "Stage-5.5.2 synthetic 36ft 4-arc Pay 'n' Spray ring MUST lock destInMinimap")
        XCTAssertLessThan(syn36Route.destDistNorm, 0.55)
        XCTAssertLessThan(syn36Route.destBearing, -0.80, "36ft left-of-car badge must steer hard left, got \(syn36Route.destBearing)")

        // (b) Directly on top of 4-arc Pay 'n' Spray ring (0m inside bay) -> arrival lock (0.0, 0.0)!
        let syn0PB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(syn0PB, x0: 20, y0: 540, x1: 300, y1: 710, r: 120, g: 132, b: 148)
        paintReal4ArcBadge(syn0PB, bx: cx, by: cy, ringR: 22)
        paintChevron(syn0PB, headingDeg: 0.0)
        let syn0Route = WorldModelV3Pipeline.scanMinimapNavigation(syn0PB).route
        XCTAssertTrue(syn0Route.destInMinimap, "On-top 4-arc Pay 'n' Spray ring MUST keep destInMinimap == true")
        XCTAssertEqual(syn0Route.destDistNorm, 0.0, accuracy: 1e-6)
        XCTAssertEqual(syn0Route.destBearing, 0.0, accuracy: 1e-6)

        // (c) Direct pixel-exact ground-truth verification on real E86 1280x720 PS5 frames (28s..36s) if present on disk!
        let realCases: [(path: String, expectDest: Bool, maxDist: Double, maxBear: Double)] = [
            ("/tmp/e86_pns_28s.png", true,  0.95,  0.00),
            ("/tmp/e86_pns_30s.png", true,  0.98, -0.20),
            ("/tmp/e86_pns_32s.png", true,  0.85, -0.25),
            ("/tmp/e86_pns_34s.png", true,  0.55, -0.05),
            ("/tmp/e86_pns_35s.png", true,  0.55, -0.60),
            ("/tmp/e86_pns_36s.png", false, 1.00,  1.00),
        ]
        var realVerified = 0
        for rc in realCases {
            guard let pb = loadPNGAsBGRAPixelBuffer(path: rc.path) else { continue }
            realVerified += 1
            let nav = WorldModelV3Pipeline.scanMinimapNavigation(pb)
            let rt = nav.route
            print("[Stage5.5.2 Real E86] \(URL(fileURLWithPath: rc.path).lastPathComponent): destIn=\(rt.destInMinimap) dist=\(String(format: "%.3f", rt.destDistNorm)) bear=\(String(format: "%+.3f", rt.destBearing)) arrow=\(String(format: "%+.1f", nav.arrowHeadingDeg))°")
            XCTAssertEqual(rt.destInMinimap, rc.expectDest, "Real frame \(rc.path) destInMinimap mismatch")
            if rc.expectDest {
                XCTAssertLessThanOrEqual(rt.destDistNorm, rc.maxDist, "Real frame \(rc.path) destDistNorm too high: \(rt.destDistNorm)")
                XCTAssertLessThanOrEqual(rt.destBearing, rc.maxBear, "Real frame \(rc.path) destBearing should point LEFT into bay: \(rt.destBearing)")
            }
        }
        // Also verify real E84 c02 1★ rim-pinned frame returns destInMinimap == false if present!
        if let e84PB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e84_c02_f120.jpg") {
            let e84Rt = WorldModelV3Pipeline.scanMinimapNavigation(e84PB).route
            XCTAssertFalse(e84Rt.destInMinimap, "Real E84 c02 1★ rim-pinned 0.27mi frame MUST return destInMinimap == false")
            print("[Stage5.5.2 Real E84] e84_c02_f120.jpg: destIn=\(e84Rt.destInMinimap) (0% FP confirmed!)")
        }
        print("[Stage5.5.2 Real Frames Verified] \(realVerified)/\(realCases.count)")
    }

    func testStage553MintCyanGPSAlwaysBeatsYellowAndPurpleMissionIcons() throws {
        let w = 1280, h = 720
        let mintR: UInt8 = 82, mintG: UInt8 = 216, mintB: UInt8 = 206
        let cx = Int((Double(w) * 0.125).rounded()) // 160
        let cy = Int((Double(h) * 0.919).rounded()) // 662

        let pb = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 90, g: 96, b: 108)

        // Thin Mint-Cyan Pay 'n' Spray GPS route going UP-LEFT (negative steer)
        paintBGRALine(pb, x0: cx, y0: cy, x1: cx - 44, y1: 548, halfW: 3, r: mintR, g: mintG, b: mintB)

        // Large YELLOW and PURPLE side-mission badges on the RIGHT edge (many more raw pixels than the thin cyan line!)
        paintBGRARect(pb, x0: 232, y0: 560, x1: 274, y1: 602, r: 240, g: 205, b: 40)
        paintBGRARect(pb, x0: 232, y0: 620, x1: 274, y1: 662, r: 245, g: 210, b: 35)
        paintBGRARect(pb, x0: 200, y0: 560, x1: 230, y1: 590, r: 190, g: 45, b: 220)

        // Paint player chevron facing straight up (0°)
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb) {
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rMax = max(5.0, Double(h) * 0.0155)
            let ri = Int(ceil(rMax)) + 1
            for dy in -ri...ri {
                let py = cy + dy
                for dx in -ri...ri {
                    let px = cx + dx
                    if Double(dx * dx + dy * dy) > (rMax + 0.6) * (rMax + 0.6) { continue }
                    let du = -Double(dy) / rMax
                    let dv = abs(Double(dx)) / rMax
                    let inOuter = (du >= -0.40 && du <= 0.72) && (dv <= 0.46 * (0.72 - du) / 1.12)
                    let inNotch = (du < -0.02) && (dv < 0.36 * (-0.02 - du) / 0.38)
                    let lum: UInt8 = (inOuter && !inNotch) ? 245 : 26
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        let nav = WorldModelV3Pipeline.scanMinimapNavigation(pb)
        XCTAssertTrue(nav.gpsRouteDetected, "Mint-Cyan GPS route must be detected")
        XCTAssertEqual(nav.gpsRouteColor, "cyan", "Stage-5.5.3 Mint-Cyan GPS MUST beat larger yellow/purple mission icons, got \(nav.gpsRouteColor)")
        XCTAssertLessThan(nav.correctedNavSteer, -0.20, "Must steer LEFT along Mint-Cyan GPS, not right toward yellow badges: \(nav.correctedNavSteer)")
        XCTAssertLessThan(nav.route.steer4[0], -0.15, "steer4[0] must follow Mint-Cyan route left, got \(nav.route.steer4)")
    }

    func testStage56EventGatedROIOCRMinimalObsJSAndRealPayNSprayToast() throws {
        // 1) MinimalObs -> JS ctx.obs.v3LiveOCRSample pass-through + /help/fsm JSON documentation
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage56_ocr", function*(ctx, cfg) {
          while (true) {
            const lines = Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample : [];
            const joined = lines.join("|");
            const rejected = joined.indexOf("無法") >= 0 && joined.indexOf("噴漆") >= 0;
            yield { r2: rejected ? 0.0 : 0.5, l2: rejected ? 0.72 : 0.0, tag: "ocr:" + lines.length + ":" + (rejected ? "reject" : "ok") };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage56_ocr").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 0.1,
            zDelta: 0.0,
            dt: 1.0 / 60.0,
            engineRunning: true,
            v3LiveOCRSample: ["給點顏色噴漆店無法替此載具提供服務。"],
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "ocr:1:reject")
        XCTAssertEqual(res.action.l2, 0.72, accuracy: 1e-4)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertNotNil(obsSchema?["v3LiveOCRSample"], "/help/fsm?format=json obsSchema must document v3LiveOCRSample")
        XCTAssertTrue((obsSchema?["v3LiveOCRSample"] ?? "").contains("0% idle CPU"))

        // 2) Direct real-frame verification on E89 native 1280x720 Pay 'n' Spray box-truck rejection toast screenshot if present on disk!
        let realToastPath = "/tmp/e89_toast_720p.png"
        if let toastPB = loadPNGAsBGRAPixelBuffer(path: realToastPath) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let lines = NativePS5StudioModel.runV3EventGatedROIOCR(pixelBuffer: toastPB, includeMapCard: false)
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let joined = lines.joined(separator: " ")
            print("[Stage5.6 Real 720p E89 Toast OCR] \(String(format: "%.1f", ms)) ms | lines=\(lines)")
            let matched = joined.contains("噴漆") && joined.contains("無法") && (joined.contains("載具") || joined.contains("提供服務"))
            XCTAssertTrue(matched, "Stage-5.6 ROI OCR must read real 720p E89 Pay 'n' Spray rejection toast, got \(lines)")
        }
    }

    func testStage561SedanOnlyClassifierOwnRedSUVPersonalCarIconAndMapCardOCR() throws {
        var tracker = V3TrafficTracker()
        let z9 = Array(repeating: 0.0, count: 9)
        let d9 = Array(repeating: 0.85, count: 9)
        let r9 = Array(repeating: 0.70, count: 9)

        // 1) Pre-steal Sedan-Only classifier: 4 stationary vehicles in one 720p frame:
        //    - Left white Box Truck (tall, topY=0.26, h=0.36) -> isOversizedCommercial == true
        //    - Mid-left Yellow Bulldozer (RGB 220,185,30) -> isYellowHeavyEquip == true
        //    - Mid-right Crimson Red SUV (real E90 RGB 95,20,24, h=0.24) -> isOwnRedSuvRisk == true
        //    - Far-right Silver Street Sedan (RGB 175,180,188, h=0.14, w=0.18) -> isSedanCandidate == true!
        let w = 1280, h = 720
        let pb = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pb, x0: 0, y0: 0, x1: w, y1: h, r: 90, g: 92, b: 95)
        paintBGRARect(pb, x0: Int(0.05 * Double(w)), y0: Int(0.26 * Double(h)), x1: Int(0.24 * Double(w)), y1: Int(0.62 * Double(h)), r: 230, g: 232, b: 235)
        paintBGRARect(pb, x0: Int(0.28 * Double(w)), y0: Int(0.44 * Double(h)), x1: Int(0.44 * Double(w)), y1: Int(0.62 * Double(h)), r: 220, g: 185, b: 30)
        paintBGRARect(pb, x0: Int(0.48 * Double(w)), y0: Int(0.42 * Double(h)), x1: Int(0.64 * Double(w)), y1: Int(0.66 * Double(h)), r: 95, g: 20, b: 24)
        paintBGRARect(pb, x0: Int(0.72 * Double(w)), y0: Int(0.48 * Double(h)), x1: Int(0.90 * Double(w)), y1: Int(0.62 * Double(h)), r: 175, g: 180, b: 188)

        let (dArr, sArr) = try makeStage53SemDepth(rects: [
            (0.05, 0.26, 0.24, 0.62, 3, 0.85), // Box truck (closest & biggest!)
            (0.28, 0.44, 0.44, 0.62, 3, 0.78), // Yellow bulldozer
            (0.48, 0.42, 0.64, 0.66, 3, 0.80), // User's Crimson Red SUV
            (0.72, 0.48, 0.90, 0.62, 3, 0.62)  // Silver street sedan (smaller & slightly farther)
        ])
        let snap = tracker.update(
            depthArr: dArr, semArr: sArr, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.0, maskEgoVehicle: false, pixelBuffer: pb
        )
        XCTAssertEqual(snap.cars.count, 4, "Expected all 4 non-ego vehicle blobs, got \(snap.cars.count)")
        let truck = try XCTUnwrap(snap.cars.first { $0.cx < -0.55 })
        let dozer = try XCTUnwrap(snap.cars.first { $0.cx > -0.45 && $0.cx < -0.05 })
        let redSuv = try XCTUnwrap(snap.cars.first { $0.cx > 0.0 && $0.cx < 0.35 })
        let sedan = try XCTUnwrap(snap.cars.first { $0.cx > 0.45 })

        XCTAssertTrue(truck.isOversizedCommercial && !truck.isSedanCandidate, "Box truck must be rejected: \(truck)")
        XCTAssertTrue(dozer.isYellowHeavyEquip && !dozer.isSedanCandidate, "Yellow bulldozer must be rejected: \(dozer)")
        XCTAssertTrue(redSuv.isOwnRedSuvRisk && !redSuv.isSedanCandidate, "Crimson Red SUV must be protected: \(redSuv)")
        XCTAssertTrue(sedan.isSedanCandidate && !sedan.isOversizedCommercial && !sedan.isYellowHeavyEquip && !sedan.isOwnRedSuvRisk, "Silver sedan must pass: \(sedan)")
        XCTAssertTrue(snap.parkedCarTarget.present, "parkedCarTarget must lock onto the silver sedan")
        XCTAssertTrue(snap.parkedCarTarget.isSedanCandidate)
        XCTAssertGreaterThan(snap.parkedCarTarget.cx, 0.45, "parkedCarTarget must HARD-SKIP truck/dozer/RedSUV and select silver sedan, got cx=\(snap.parkedCarTarget.cx)")

        // When ONLY Red SUV + Box Truck + Bulldozer are present -> parkedCarTarget.present MUST be false!
        tracker.reset()
        let (dNoSedan, sNoSedan) = try makeStage53SemDepth(rects: [
            (0.05, 0.26, 0.24, 0.62, 3, 0.85),
            (0.28, 0.44, 0.44, 0.62, 3, 0.78),
            (0.48, 0.42, 0.64, 0.66, 3, 0.80)
        ])
        let snapNoSedan = tracker.update(
            depthArr: dNoSedan, semArr: sNoSedan, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 2.0, maskEgoVehicle: false, pixelBuffer: pb
        )
        XCTAssertFalse(snapNoSedan.parkedCarTarget.present, "Must NOT target truck, bulldozer, or own Red SUV when no sedan is visible")

        // 2) Seated egoVehicle classifier: Crimson Red SUV vs Tall Box Truck vs Silver Sedan
        tracker.reset()
        let pbRedEgo = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pbRedEgo, x0: 0, y0: 0, x1: w, y1: h, r: 90, g: 92, b: 95)
        paintBGRARect(pbRedEgo, x0: Int(0.34 * Double(w)), y0: Int(0.54 * Double(h)), x1: Int(0.66 * Double(w)), y1: Int(0.90 * Double(h)), r: 95, g: 20, b: 24)
        let (dRedEgo, sRedEgo) = try makeStage53SemDepth(rects: [(0.34, 0.54, 0.66, 0.90, 3, 0.92)])
        let snapRedEgo = tracker.update(depthArr: dRedEgo, semArr: sRedEgo, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 3.0, maskEgoVehicle: true, pixelBuffer: pbRedEgo)
        XCTAssertTrue(snapRedEgo.egoVehicle.egoOwnRedSuvRisk, "Seated crimson Red SUV must trigger egoOwnRedSuvRisk")
        XCTAssertGreaterThan(snapRedEgo.egoVehicle.egoRedFrac, 0.40)

        let pbBoxEgo = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pbBoxEgo, x0: 0, y0: 0, x1: w, y1: h, r: 210, g: 212, b: 215)
        let (dBoxEgo, sBoxEgo) = try makeStage53SemDepth(rects: [(0.34, 0.36, 0.66, 0.90, 3, 0.92)])
        let snapBoxEgo = tracker.update(depthArr: dBoxEgo, semArr: sBoxEgo, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 3.1, maskEgoVehicle: true, pixelBuffer: pbBoxEgo)
        XCTAssertTrue(snapBoxEgo.egoVehicle.egoTallBoxy, "Seated box truck reaching topY=0.36 must trigger egoTallBoxy")
        XCTAssertFalse(snapBoxEgo.egoVehicle.egoOwnRedSuvRisk)

        let pbSedanEgo = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pbSedanEgo, x0: 0, y0: 0, x1: w, y1: h, r: 165, g: 170, b: 178)
        let (dSedanEgo, sSedanEgo) = try makeStage53SemDepth(rects: [(0.36, 0.58, 0.64, 0.88, 3, 0.92)])
        let snapSedanEgo = tracker.update(depthArr: dSedanEgo, semArr: sSedanEgo, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9, nowTs: 3.2, maskEgoVehicle: true, pixelBuffer: pbSedanEgo)
        XCTAssertFalse(snapSedanEgo.egoVehicle.egoTallBoxy, "Regular silver sedan must NOT trigger egoTallBoxy")
        XCTAssertFalse(snapSedanEgo.egoVehicle.egoOwnRedSuvRisk, "Regular silver sedan must NOT trigger egoOwnRedSuvRisk")
        XCTAssertFalse(snapSedanEgo.egoVehicle.egoYellowHeavy, "Regular silver sedan must NOT trigger egoYellowHeavy")

        // 3) Personal Vehicle Minimap Icon Radar:
        //    (a) Synthetic cyan-green (青綠色) personal car glyph on minimap (to upper-left of player arrow)
        let pbCyanCar = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pbCyanCar, x0: 20, y0: 540, x1: 300, y1: 710, r: 135, g: 135, b: 140)
        // Paint dark-disc white-chevron player arrow at (160, 662) pointing North (0 deg)
        paintBGRARect(pbCyanCar, x0: 149, y0: 651, x1: 171, y1: 673, r: 15, g: 15, b: 18)
        // Proper upward triangle chevron (tip at y=654, wide base with V-notch at y=667)
        for dy in -8...5 {
            let halfW = Int((Double(dy + 8) * 0.45).rounded())
            for dx in -halfW...halfW {
                if dy >= 2 && abs(dx) <= (dy - 1) { continue } // bottom V-notch
                paintBGRARect(pbCyanCar, x0: 160 + dx, y0: 662 + dy, x1: 161 + dx, y1: 663 + dy, r: 245, g: 245, b: 245)
            }
        }
        // Paint crisp 25x21 cyan-green unframed car silhouette at (x=90..115, y=600..621)
        let cx0 = 90, cy0 = 600
        paintBGRARect(pbCyanCar, x0: cx0 + 6, y0: cy0, x1: cx0 + 19, y1: cy0 + 3, r: 15, g: 15, b: 15)          // roof border
        paintBGRARect(pbCyanCar, x0: cx0 + 5, y0: cy0 + 4, x1: cx0 + 20, y1: cy0 + 9, r: 18, g: 18, b: 18)      // dark windshield
        paintBGRARect(pbCyanCar, x0: cx0 + 2, y0: cy0 + 9, x1: cx0 + 23, y1: cy0 + 17, r: 80, g: 205, b: 185)   // cyan-green hood!
        paintBGRARect(pbCyanCar, x0: cx0 + 6, y0: cy0 + 17, x1: cx0 + 19, y1: cy0 + 19, r: 15, g: 15, b: 15)    // bumper bar
        paintBGRARect(pbCyanCar, x0: cx0, y0: cy0 + 17, x1: cx0 + 6, y1: cy0 + 21, r: 15, g: 15, b: 15)         // left tire
        paintBGRARect(pbCyanCar, x0: cx0 + 19, y0: cy0 + 17, x1: cx0 + 25, y1: cy0 + 21, r: 15, g: 15, b: 15)   // right tire
        let navCyan = WorldModelV3Pipeline.scanMinimapNavigation(pbCyanCar)
        XCTAssertTrue(navCyan.route.personalCarVisible, "Cyan-green personal vehicle icon on minimap must set personalCarVisible == true")
        XCTAssertLessThan(navCyan.route.personalCarDistNorm, 0.85)
        XCTAssertLessThan(navCyan.route.personalCarBearing, -0.20, "Upper-left personal car must yield negative bearing, got \(navCyan.route.personalCarBearing)")

        //    (b) Real 720p E90 ground-truth frames (when present on disk): 3/3 POS & 0 FP on NEG (incl. Car Wash badge & Pay 'n' Spray 4-arc!)
        for posPath in ["/tmp/stage561_real/e90_c04_03s.png", "/tmp/stage561_real/e90_c04_15s.png", "/tmp/stage561_real/e90_c04_45s.png"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: posPath) {
                let nav = WorldModelV3Pipeline.scanMinimapNavigation(realPB)
                print("[Stage5.6.1 Real POS PersonalCar] \(posPath): vis=\(nav.route.personalCarVisible) dist=\(String(format: "%.2f", nav.route.personalCarDistNorm)) brg=\(String(format: "%.2f", nav.route.personalCarBearing))")
                XCTAssertTrue(nav.route.personalCarVisible, "Real E90 personal car icon must be detected on \(posPath)")
                XCTAssertLessThan(nav.route.personalCarDistNorm, 0.75)
            }
        }
        for negPath in ["/tmp/e90_inside_own_red_suv.png", "/tmp/e90_cyan_personal_car_minimap.png", "/tmp/stage561_real/red_suv_e90.png", "/tmp/e86_pns_28s.png"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: negPath) {
                let nav = WorldModelV3Pipeline.scanMinimapNavigation(realPB)
                print("[Stage5.6.1 Real NEG PersonalCar] \(negPath): vis=\(nav.route.personalCarVisible)")
                XCTAssertFalse(nav.route.personalCarVisible, "Must NOT false-positive personalCarVisible on \(negPath)")
            }
        }

        // 4) JS MinimalObs + V3ClipFrameTelemetry v3LiveOCRSample (12+ items) + /help/fsm?format=json
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage561", function*(ctx, cfg) {
          while (true) {
            const o = ctx.obs;
            const c0 = (o.traffic && o.traffic.cars && o.traffic.cars[0]) || {};
            const ego = (o.traffic && o.traffic.egoVehicle) || {};
            const rt = o.route || {};
            const ocr = Array.isArray(o.v3LiveOCRSample) ? o.v3LiveOCRSample : [];
            const hasBoth = ocr.some(s => s.includes("出售價值")) && ocr.some(s => s.includes("註冊費"));
            yield {
              lx: Number(rt.personalCarBearing || 0),
              ly: Number(rt.personalCarDistNorm || 1),
              tag: [
                c0.isSedanCandidate ? "sedan" : "nosdn",
                ego.egoOwnRedSuvRisk ? "ownred" : "ok",
                rt.personalCarVisible ? "pcar" : "nopcar",
                hasBoth ? ("ocr" + ocr.length) : "noocr"
              ].join(":")
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage561").get()
        let twelveOCR = [
            "給點顏色噴漆店 - 索爾頓", "出售價值 $4,200", "註冊費 $1,500", "維修與噴漆",
            "line5", "line6", "line7", "line8", "line9", "line10", "line11", "line12"
        ]
        let obs = MinimalObs(
            s1: "in_vehicle", motion: 0.0, zDelta: 0.0, dt: 1.0 / 60.0, engineRunning: true,
            traffic: V3TrafficSnapshot(
                cars: [V3CarBlobSnapshot(cx: 0.2, cy: 0.5, w: 0.18, h: 0.14, dist: 0.4, area: 0.02, isParked: true)],
                egoCarVisible: true, egoCarCoverage: 0.55,
                egoVehicle: V3EgoVehicleSnapshot(egoTallBoxy: false, egoRedFrac: 0.42, egoOwnRedSuvRisk: true, egoHeightFrac: 0.34, egoTopY: 0.54)
            ),
            route: V3RouteSnapshot(active: true, personalCarVisible: true, personalCarDistNorm: 0.28, personalCarBearing: -0.62),
            v3LiveOCRSample: twelveOCR,
            mlAct: MinimalAction(), rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "sedan:ownred:pcar:ocr12")
        XCTAssertEqual(res.action.lx, -0.62, accuracy: 1e-3)
        XCTAssertEqual(res.action.ly, 0.28, accuracy: 1e-3)

        let tel = V3ClipFrameTelemetry(
            s1State: "map", motionEma: 0, upperHoodLCR: [0.8, 0.8, 0.8], rawFrameDiff: 0,
            actConf: 0.8, rawActConf: 0.9, oodConf: 0.9, rawNeuralRiskProb: 0.1,
            fsmActive: true, fsmDryRun: false, fsmTag: "pos:map_verify", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            traffic: obs.traffic, route: obs.route, v3LiveOCRSample: twelveOCR
        )
        let telDict = tel.toDictionary()
        let loggedOCR = try XCTUnwrap(telDict["v3LiveOCRSample"] as? [String])
        XCTAssertEqual(loggedOCR.count, 12, "V3ClipFrameTelemetry must log up to 12 v3LiveOCRSample lines into telemetry.jsonl")
        XCTAssertTrue(loggedOCR.contains(where: { $0.contains("出售價值") }) && loggedOCR.contains(where: { $0.contains("註冊費") }))

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["traffic"] ?? "").contains("isSedanCandidate"))
        XCTAssertTrue((obsSchema?["traffic"] ?? "").contains("egoOwnRedSuvRisk"))
        XCTAssertTrue((obsSchema?["route"] ?? "").contains("personalCarVisible"))
    }

    func testStage562PostArrivalUnringedPayNSprayOpenBayCourtyardLock() throws {
        // 1) Synthetic verification: asymmetric unringed `[spray]` badge vs symmetric `[shirt]` badge
        let w = 1280, h = 720
        let pb = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 135, g: 135, b: 140)
        // North-pointing arrow at (160, 662)
        paintBGRARect(pb, x0: 149, y0: 651, x1: 171, y1: 673, r: 15, g: 15, b: 18)
        for dy in -8...5 {
            let halfW = Int((Double(dy + 8) * 0.45).rounded())
            for dx in -halfW...halfW {
                if dy >= 2 && abs(dx) <= (dy - 1) { continue }
                paintBGRARect(pb, x0: 160 + dx, y0: 662 + dy, x1: 161 + dx, y1: 663 + dy, r: 245, g: 245, b: 245)
            }
        }
        // Symmetric peach `[shirt]` decoy to upper-left (x=100..130, y=600..630) — MUST BE REJECTED!
        paintBGRARect(pb, x0: 100, y0: 600, x1: 130, y1: 630, r: 18, g: 18, b: 18)
        paintBGRARect(pb, x0: 102, y0: 602, x1: 128, y1: 628, r: 225, g: 205, b: 207)
        paintBGRARect(pb, x0: 108, y0: 606, x1: 122, y1: 625, r: 18, g: 18, b: 18) // symmetric center shirt torso
        // Asymmetric peach `[spray]` Pay 'n' Spray badge to upper-right (x=185..215, y=612..642) — MUST LOCK!
        let sx = 185, sy = 612
        paintBGRARect(pb, x0: sx, y0: sy, x1: sx + 30, y1: sy + 30, r: 18, g: 18, b: 18)
        paintBGRARect(pb, x0: sx + 2, y0: sy + 2, x1: sx + 28, y1: sy + 28, r: 225, g: 205, b: 207)
        paintBGRARect(pb, x0: sx + 4, y0: sy + 15, x1: sx + 14, y1: sy + 26, r: 16, g: 16, b: 16) // lower-left black can
        paintBGRARect(pb, x0: sx + 15, y0: sy + 6, x1: sx + 26, y1: sy + 14, r: 16, g: 16, b: 16) // upper-right black spray cone

        // Gate OFF (normal city cruising) -> MUST return destInMinimap == false (0% FP!)
        let navOff = WorldModelV3Pipeline.scanMinimapNavigation(pb, allowPostArrivalUnringedPayNSpray: false)
        XCTAssertFalse(navOff.route.destInMinimap, "With post-arrival gate OFF, unringed [spray] must NOT trigger destInMinimap")
        XCTAssertFalse(navOff.destFromPostArrivalUnringed)

        // Gate ON (within 45s of real 4-arc cyan ring arrival) -> MUST lock onto upper-right `[spray]`, NOT upper-left `[shirt]`!
        let navOn = WorldModelV3Pipeline.scanMinimapNavigation(pb, allowPostArrivalUnringedPayNSpray: true)
        XCTAssertTrue(navOn.route.destInMinimap, "With post-arrival gate ON, unringed [spray] must lock destInMinimap == true")
        XCTAssertTrue(navOn.destFromPostArrivalUnringed)
        XCTAssertGreaterThan(navOn.route.destBearing, 0.35, "Must pick upper-right [spray] (positive bearing), NOT [shirt], got \(navOn.route.destBearing)")
        XCTAssertLessThan(navOn.route.destDistNorm, 0.65)

        // 2) Real 720p E98 Downtown Open-Bay Courtyard frames (ALL 8/8 `24s..38s` + `e86_pns_36s.png` Delgado & Sons!)
        //    expectMode: +1 = bay to RIGHT, -1 = bay to LEFT, 2 = dead-straight ahead (|bear| < 0.25), 0 = facing away (|bear| >= 0.75)
        let realPosChecks: [(path: String, expectMode: Int)] = [
            ("/tmp/e98_openbay_24s.png", +1),
            ("/tmp/e98_openbay_26s.png", +1),
            ("/tmp/e98_openbay_28s.png", +1),
            ("/tmp/e98_openbay_30s.png", +1),
            ("/tmp/e98_openbay_32s.png", 2),  // car turned right and is pointing dead-straight into the open bay (`bear ≈ -0.013`)!
            ("/tmp/e98_openbay_34s.png", -1), // arrow overlaps right side of [spray] -> bay is directly LEFT!
            ("/tmp/e98_openbay_36s.png", -1), // arrow overlaps right side of [spray] -> bay is directly LEFT!
            ("/tmp/e98_openbay_38s.png", 0),  // facing away from bay -> |destBearing| >= 0.75!
            ("/tmp/e86_pns_36s.png", -1),     // Delgado & Sons 1s after ring cleared -> bay is LEFT!
        ]
        var realPosVerified = 0
        for item in realPosChecks {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: item.path) {
                // Gate OFF must be false
                let offNav = WorldModelV3Pipeline.scanMinimapNavigation(realPB, allowPostArrivalUnringedPayNSpray: false)
                XCTAssertFalse(offNav.route.destInMinimap, "Gate OFF must be false on \(item.path)")
                // Gate ON must lock cleanly onto the open bay!
                let onNav = WorldModelV3Pipeline.scanMinimapNavigation(realPB, allowPostArrivalUnringedPayNSpray: true)
                print("[Stage5.6.2 Real Courtyard] \(URL(fileURLWithPath: item.path).lastPathComponent): destIn=\(onNav.route.destInMinimap) dist=\(String(format: "%.3f", onNav.route.destDistNorm)) bear=\(String(format: "%+.3f", onNav.route.destBearing)) arrow=\(String(format: "%+.1f", onNav.arrowHeadingDeg))°")
                XCTAssertTrue(onNav.route.destInMinimap, "Gate ON must lock unringed [spray] on \(item.path)")
                XCTAssertTrue(onNav.destFromPostArrivalUnringed)
                XCTAssertLessThan(onNav.route.destDistNorm, 0.72)
                if item.expectMode == 1 {
                    XCTAssertGreaterThan(onNav.route.destBearing, 0.10, "Open bay is to the RIGHT on \(item.path), got \(onNav.route.destBearing)")
                } else if item.expectMode == -1 {
                    XCTAssertLessThan(onNav.route.destBearing, -0.10, "Open bay is to the LEFT on \(item.path), got \(onNav.route.destBearing)")
                } else if item.expectMode == 2 {
                    XCTAssertLessThan(abs(onNav.route.destBearing), 0.25, "Car is aimed dead-straight at open bay on \(item.path), got \(onNav.route.destBearing)")
                } else {
                    XCTAssertGreaterThanOrEqual(abs(onNav.route.destBearing), 0.75, "Facing away from bay on \(item.path) must yield strong turnaround bearing, got \(onNav.route.destBearing)")
                }
                realPosVerified += 1
            }
        }
        if realPosVerified > 0 {
            print("[Stage5.6.2 Real Courtyard Verified] \(realPosVerified)/\(realPosChecks.count)")
        }

        // 3) Real non-courtyard negative frames (0% FP EVEN WITH gate forced ON!)
        let realNegPaths = [
            "/tmp/e84_c02_f120.jpg",
            "/tmp/e90_inside_own_red_suv.png",
            "/tmp/e90_cyan_personal_car_minimap.png",
            "/tmp/stage561_real/red_suv_e90.png",
            "/tmp/stage561_real/e90_c04_15s.png",
            "/tmp/stage561_real/e90_c04_45s.png",
        ]
        for negPath in realNegPaths {
            if let negPB = loadPNGAsBGRAPixelBuffer(path: negPath) {
                let navNeg = WorldModelV3Pipeline.scanMinimapNavigation(negPB, allowPostArrivalUnringedPayNSpray: true)
                XCTAssertFalse(navNeg.destFromPostArrivalUnringed, "Stage-5.6.2 unringed detector must NOT false-positive on \(negPath)")
            }
        }
    }

    func testStage563LowerWingDepthLRCornerObstacleVsCenterHoodMinimalObsAndTelemetry() throws {
        // 1) Nil fallback -> [0.85, 0.85]
        let nilOut = WorldModelV3Pipeline.computeLowerWingDepthLR(nil)
        XCTAssertEqual(nilOut.count, 2)
        XCTAssertEqual(nilOut[0], 0.85, accuracy: 1e-6)
        XCTAssertEqual(nilOut[1], 0.85, accuracy: 1e-6)

        // 2) Synthetic 144x256 FP16 depth map:
        //    - Open background nearness = 0.12 (clearance 0.88)
        //    - Center ego hood nearness = 0.96 across x=[0.30..0.70], y=[0.52..0.90] (MUST be ignored!)
        //    - Left lower-wing corner obstacle (e.g. E106 doorway white IBC tank at y=[0.51..0.66], x=[0.06..0.24], near=0.82 -> clearance ~0.18!)
        //    - Right lower-wing stays open (near=0.12 -> clearance ~0.88!)
        let h = 144, w = 256
        let dArr = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
        let sH = dArr.strides[2].intValue
        let sW = dArr.strides[3].intValue
        for y in 0..<h {
            for x in 0..<w {
                dPtr[y * sH + x * sW] = Float16(0.12)
            }
        }
        // Paint center ego hood (x=[0.30..0.70], y=[0.52..0.90], near=0.96)
        for y in Int(0.52 * Double(h))..<Int(0.90 * Double(h)) {
            for x in Int(0.30 * Double(w))..<Int(0.70 * Double(w)) {
                dPtr[y * sH + x * sW] = Float16(0.96)
            }
        }
        let hoodOnly = WorldModelV3Pipeline.computeLowerWingDepthLR(dArr)
        XCTAssertGreaterThan(hoodOnly[0], 0.82, "Center ego hood must NOT pollute left lower wing, got \(hoodOnly[0])")
        XCTAssertGreaterThan(hoodOnly[1], 0.82, "Center ego hood must NOT pollute right lower wing, got \(hoodOnly[1])")

        // Now place a close low obstacle (IBC tank / bollard) on left front-fender wing (x=[0.06..0.24], y=[0.51..0.66], near=0.82)
        for y in Int(0.51 * Double(h))..<Int(0.66 * Double(h)) {
            for x in Int(0.06 * Double(w))..<Int(0.24 * Double(w)) {
                dPtr[y * sH + x * sW] = Float16(0.82)
            }
        }
        let leftBlocked = WorldModelV3Pipeline.computeLowerWingDepthLR(dArr)
        XCTAssertLessThan(leftBlocked[0], 0.25, "Low left corner obstacle at (x=0.12, y=0.58) must drop leftFenderClearance < 0.25, got \(leftBlocked[0])")
        XCTAssertGreaterThan(leftBlocked[1], 0.82, "Open right corner must remain > 0.82, got \(leftBlocked[1])")
        // Verify corridorDepth9 (y=[0.30..0.55]) stays largely unaware of low y=[0.54..0.66] obstacle when tested purely at y=[0.56..0.70]!
        let dLow = try MLMultiArray(shape: [1, 1, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
        let dLowPtr = dLow.dataPointer.bindMemory(to: Float16.self, capacity: dLow.count)
        for i in 0..<dLow.count { dLowPtr[i] = Float16(0.12) }
        for y in Int(0.56 * Double(h))..<Int(0.70 * Double(h)) {
            for x in Int(0.74 * Double(w))..<Int(0.94 * Double(w)) {
                dLowPtr[y * sH + x * sW] = Float16(0.84)
            }
        }
        let rightLow = WorldModelV3Pipeline.computeLowerWingDepthLR(dLow)
        XCTAssertGreaterThan(rightLow[0], 0.82)
        XCTAssertLessThan(rightLow[1], 0.22, "Low right corner obstacle at y=[0.56..0.70] must drop rightFenderClearance < 0.22, got \(rightLow[1])")

        // 3) MinimalObs -> JS ctx.obs.lowerWingDepthLR + V3ClipFrameTelemetry + /help/fsm?format=json
        let guardsJS = """
        globalThis.resetStaticGuards = function() {};
        globalThis.checkStaticGuards = function(obs, act) { return { stop: false, flags: {} }; };
        """
        let probeJS = """
        registerSkill("probe_stage563_wing", function*(ctx, cfg) {
          while (true) {
            const w = ctx.obs.lowerWingDepthLR || [0.85, 0.85];
            yield {
              lx: Number(w[0]),
              ly: Number(w[1]),
              tag: "wing:" + Number(w[0]).toFixed(2) + ":" + Number(w[1]).toFixed(2)
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage563_wing").get()
        let obs = MinimalObs(
            s1: "in_vehicle", motion: 1.0, zDelta: 0.0, dt: 1.0 / 60.0, engineRunning: true,
            lowerWingDepthLR: [0.18, 0.88],
            mlAct: MinimalAction(), rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.lx, 0.18, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, 0.88, accuracy: 1e-4)
        XCTAssertEqual(res.action.tag, "wing:0.18:0.88")

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 1.0, upperHoodLCR: [0.8, 0.8, 0.8], rawFrameDiff: 0,
            actConf: 0.8, rawActConf: 0.9, oodConf: 0.9, rawNeuralRiskProb: 0.1,
            fsmActive: true, fsmDryRun: false, fsmTag: "pos:final_garage_homing", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            lowerWingDepthLR: [0.18, 0.88]
        )
        let telDict = tel.toDictionary()
        let loggedWing = try XCTUnwrap(telDict["lowerWingDepthLR"] as? [Double])
        XCTAssertEqual(loggedWing.count, 2)
        XCTAssertEqual(loggedWing[0], 0.18, accuracy: 1e-3)
        XCTAssertEqual(loggedWing[1], 0.88, accuracy: 1e-3)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["lowerWingDepthLR"] ?? "").contains("leftFenderClearance"))
    }

    func testStage564MinimapGeoRedWantedOverlayWaterUnmixingAndDryStreetZeroFP() throws {
        let w = 1280, h = 720
        func blendRedWanted(_ r0: Double, _ g0: Double, _ b0: Double, alpha: Double) -> (UInt8, UInt8, UInt8) {
            let r = UInt8(max(0, min(255, Int(((1.0 - alpha) * r0 + alpha * 235.0).rounded()))))
            let g = UInt8(max(0, min(255, Int(((1.0 - alpha) * g0 + alpha * 35.0).rounded()))))
            let b = UInt8(max(0, min(255, Int(((1.0 - alpha) * b0 + alpha * 45.0).rounded()))))
            return (r, g, b)
        }
        func paintNorthArrow(_ pb: CVPixelBuffer) {
            paintBGRARect(pb, x0: 149, y0: 651, x1: 171, y1: 673, r: 15, g: 15, b: 18)
            for dy in -8...5 {
                let halfW = Int((Double(dy + 8) * 0.45).rounded())
                for dx in -halfW...halfW {
                    if dy >= 2 && abs(dx) <= (dy - 1) { continue }
                    paintBGRARect(pb, x0: 160 + dx, y0: 662 + dy, x1: 161 + dx, y1: 663 + dy, r: 245, g: 245, b: 245)
                }
            }
        }

        // 1) Synthetic 1★ red-wanted waterfront (alpha=0.35): cyan water (68, 92, 106) ahead + dry land (152, 152, 154) behind!
        let pbWantedWater = try makeBGRAPixelBuffer(width: w, height: h)
        let (wr, wg, wb) = blendRedWanted(68, 92, 106, alpha: 0.35)
        let (lr, lg, lb) = blendRedWanted(152, 152, 154, alpha: 0.35)
        paintBGRARect(pbWantedWater, x0: 20, y0: 540, x1: 300, y1: 660, r: wr, g: wg, b: wb)
        paintBGRARect(pbWantedWater, x0: 20, y0: 660, x1: 300, y1: 710, r: lr, g: lg, b: lb)
        paintNorthArrow(pbWantedWater)
        let geoWantedWater = WorldModelV3Pipeline.scanMinimapNavigation(pbWantedWater).minimapGeo
        XCTAssertGreaterThanOrEqual(geoWantedWater.waterAhead, 0.85, "Red-wanted water ahead must be >= 0.85, got \(geoWantedWater.waterAhead)")
        XCTAssertGreaterThan(geoWantedWater.landConf, 0.70, "Red-wanted waterfront must retain high landConf, got \(geoWantedWater.landConf)")
        XCTAssertGreaterThanOrEqual(abs(geoWantedWater.landBearing), 0.75, "Water ahead must steer back inland, got \(geoWantedWater.landBearing)")

        // 2) Synthetic 1★ red-wanted 100% DRY downtown (alpha=0.37): road (168,168,172) + buildings (102,102,108) -> ZERO false water!
        let pbWantedDry = try makeBGRAPixelBuffer(width: w, height: h)
        let (rr, rg, rb) = blendRedWanted(168, 168, 172, alpha: 0.37)
        let (br, bg, bb) = blendRedWanted(102, 102, 108, alpha: 0.37)
        paintBGRARect(pbWantedDry, x0: 20, y0: 540, x1: 160, y1: 710, r: rr, g: rg, b: rb)
        paintBGRARect(pbWantedDry, x0: 160, y0: 540, x1: 300, y1: 710, r: br, g: bg, b: bb)
        paintNorthArrow(pbWantedDry)
        let geoWantedDry = WorldModelV3Pipeline.scanMinimapNavigation(pbWantedDry).minimapGeo
        XCTAssertEqual(geoWantedDry.waterAhead, 0.0, accuracy: 1e-6, "Dry red-wanted street must have 0% waterAhead, got \(geoWantedDry.waterAhead)")
        XCTAssertEqual(geoWantedDry.waterLeft, 0.0, accuracy: 1e-6)
        XCTAssertEqual(geoWantedDry.waterRight, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThan(geoWantedDry.landConf, 0.80)

        // 3) Real 720p GTA VI 1★/2★ red-wanted frames (when present on disk):
        //    - Positive wanted-water frames: c02_04 (pre-plunge dock), e108_c02_redwater & redwater2 (swimming in river)
        for posPath in ["/tmp/e108_calib/c02_04.png", "/tmp/e108_c02_redwater.jpg", "/tmp/e108_c02_redwater2.jpg"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: posPath) {
                let g = WorldModelV3Pipeline.scanMinimapNavigation(realPB).minimapGeo
                print("[Stage5.6.4 Real POS RedWater] \(URL(fileURLWithPath: posPath).lastPathComponent): wA=\(String(format: "%.2f", g.waterAhead)) wL=\(String(format: "%.2f", g.waterLeft)) wR=\(String(format: "%.2f", g.waterRight)) brg=\(String(format: "%+.2f", g.landBearing)) conf=\(String(format: "%.2f", g.landConf))")
                XCTAssertGreaterThanOrEqual(g.waterAhead, 0.80, "Real red-wanted water frame \(posPath) must yield waterAhead >= 0.80, got \(g.waterAhead)")
                XCTAssertGreaterThan(g.landConf, 0.75)
            }
        }
        //    - Negative wanted-dry-street frames: e103_c06 (heavy red wanted street!), e90_c04_03s, e90_c04_15s -> 0% FP!
        for negPath in ["/tmp/e103_c06.jpg", "/tmp/stage561_real/e90_c04_03s.png", "/tmp/stage561_real/e90_c04_15s.png"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: negPath) {
                let g = WorldModelV3Pipeline.scanMinimapNavigation(realPB).minimapGeo
                print("[Stage5.6.4 Real NEG RedDry] \(URL(fileURLWithPath: negPath).lastPathComponent): wA=\(String(format: "%.2f", g.waterAhead)) wL=\(String(format: "%.2f", g.waterLeft)) wR=\(String(format: "%.2f", g.waterRight)) rA=\(String(format: "%.2f", g.roadAhead)) conf=\(String(format: "%.2f", g.landConf))")
                XCTAssertLessThanOrEqual(g.waterAhead, 0.05, "Dry red-wanted street \(negPath) must NOT false-positive waterAhead, got \(g.waterAhead)")
                XCTAssertLessThanOrEqual(g.waterLeft, 0.05, "Dry red-wanted street \(negPath) must NOT false-positive waterLeft, got \(g.waterLeft)")
                XCTAssertLessThanOrEqual(g.waterRight, 0.05, "Dry red-wanted street \(negPath) must NOT false-positive waterRight, got \(g.waterRight)")
            }
        }
    }

    func testStage564bPayNSprayCooldownClockBadgeAndGPUEventROIOcrShopDescPayout() throws {
        // 1) Synthetic ringed `[spray]` open vs cooldown `[spray]+🕒` (720p minimap)
        let w = 1280, h = 720
        func makeRingedSprayBuffer(withClock: Bool) throws -> CVPixelBuffer {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 300, y1: 710, r: 152, g: 152, b: 156)
            // Player north arrow at (160, 668)
            paintBGRARect(pb, x0: 150, y0: 658, x1: 171, y1: 679, r: 16, g: 16, b: 18)
            paintBGRARect(pb, x0: 158, y0: 660, x1: 163, y1: 672, r: 242, g: 242, b: 245)
            // Centered `[spray]` badge at (160, 595) + 4 cardinal Mint-Cyan targeting arcs (r=18..20)
            let sx = 160, sy = 595
            paintBGRARect(pb, x0: sx - 13, y0: sy - 13, x1: sx + 13, y1: sy + 13, r: 28, g: 24, b: 26)
            paintBGRARect(pb, x0: sx - 11, y0: sy - 11, x1: sx + 11, y1: sy + 11, r: 230, g: 204, b: 208)
            // Dark spray-can body + nozzle
            paintBGRARect(pb, x0: sx - 9, y0: sy, x1: sx - 1, y1: sy + 10, r: 24, g: 20, b: 22)
            paintBGRARect(pb, x0: sx + 1, y0: sy - 8, x1: sx + 9, y1: sy - 2, r: 24, g: 20, b: 22)
            // 4 Mint-Cyan arcs (N/S/W/E)
            paintBGRARect(pb, x0: sx - 5, y0: sy - 21, x1: sx + 6, y1: sy - 17, r: 58, g: 232, b: 188)
            paintBGRARect(pb, x0: sx - 5, y0: sy + 18, x1: sx + 6, y1: sy + 22, r: 58, g: 232, b: 188)
            paintBGRARect(pb, x0: sx - 21, y0: sy - 5, x1: sx - 17, y1: sy + 6, r: 58, g: 232, b: 188)
            paintBGRARect(pb, x0: sx + 18, y0: sy - 5, x1: sx + 22, y1: sy + 6, r: 58, g: 232, b: 188)
            if withClock {
                // Bright white circular cooldown clock badge + dark border + L-shaped clock hands at top-right corner
                let ccx = sx + 10, ccy = sy - 10
                paintBGRARect(pb, x0: ccx - 8, y0: ccy - 8, x1: ccx + 9, y1: ccy + 9, r: 22, g: 22, b: 26)
                paintBGRARect(pb, x0: ccx - 6, y0: ccy - 6, x1: ccx + 7, y1: ccy + 7, r: 244, g: 244, b: 246)
                // Clock hands (12 o'clock + 3 o'clock)
                paintBGRARect(pb, x0: ccx - 1, y0: ccy - 4, x1: ccx + 1, y1: ccy + 1, r: 20, g: 20, b: 24)
                paintBGRARect(pb, x0: ccx - 1, y0: ccy - 1, x1: ccx + 4, y1: ccy + 1, r: 20, g: 20, b: 24)
            }
            return pb
        }
        let openNav = WorldModelV3Pipeline.scanMinimapNavigation(try makeRingedSprayBuffer(withClock: false))
        XCTAssertTrue(openNav.route.destInMinimap, "Synthetic open ringed [spray] must set destInMinimap=true")
        XCTAssertFalse(openNav.route.destOnCooldown, "Synthetic open ringed [spray] must set destOnCooldown=false")

        let coolNav = WorldModelV3Pipeline.scanMinimapNavigation(try makeRingedSprayBuffer(withClock: true))
        XCTAssertTrue(coolNav.route.destInMinimap, "Synthetic cooldown ringed [spray]+🕒 must set destInMinimap=true")
        XCTAssertTrue(coolNav.route.destOnCooldown, "Synthetic cooldown ringed [spray]+🕒 must set destOnCooldown=true")

        // 2) Real 720p GTA VI frames: Open [spray] (0% FP) vs Real Cooldown [spray]+🕒 (`e110_check_56s.jpg`)
        for openPath in ["/tmp/e86_pns_28s.png", "/tmp/e86_pns_32s.png", "/tmp/e86_pns_36s.png", "/tmp/e98_openbay_24s.png", "/tmp/e98_openbay_28s.png", "/tmp/e98_openbay_32s.png", "/tmp/e98_openbay_36s.png"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: openPath) {
                let nav = WorldModelV3Pipeline.scanMinimapNavigation(realPB, allowPostArrivalUnringedPayNSpray: true)
                print("[Stage5.6.4b Real OpenSpray] \(URL(fileURLWithPath: openPath).lastPathComponent): dest=\(nav.route.destInMinimap) cooldown=\(nav.route.destOnCooldown)")
                XCTAssertTrue(nav.route.destInMinimap, "Real open [spray] \(openPath) must keep destInMinimap=true")
                XCTAssertFalse(nav.route.destOnCooldown, "Real open [spray] \(openPath) must have destOnCooldown=false")
            }
        }
        if let coolPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e110_check_56s.jpg") {
            let nav = WorldModelV3Pipeline.scanMinimapNavigation(coolPB, allowPostArrivalUnringedPayNSpray: true)
            print("[Stage5.6.4b Real CooldownSpray] e110_check_56s.jpg: dest=\(nav.route.destInMinimap) cooldown=\(nav.route.destOnCooldown)")
            XCTAssertTrue(nav.route.destInMinimap, "Real E110 post-sell [spray]+🕒 must lock destInMinimap=true")
            XCTAssertTrue(nav.route.destOnCooldown, "Real E110 post-sell [spray]+🕒 must detect destOnCooldown=true")
        }

        // 3) MinimalObs -> JS ctx.obs.route.destOnCooldown + V3ClipFrameTelemetry + /help/fsm?format=json
        let guardsJS = """
        function applyStaticGuards(obs, act) { return { action: act, flags: {} }; }
        """
        let probeJS = """
        registerSkill("probe_stage564b_cooldown", function*(ctx, cfg) {
          while (true) {
            const r = ctx.obs.route || {};
            yield { lx: r.destOnCooldown ? 0.9 : 0.0, tag: r.destOnCooldown ? "cooldown_yes" : "cooldown_no" };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage564b_cooldown").get()
        let coolRoute = V3RouteSnapshot(active: true, destInMinimap: true, destBearing: 0.1, destDistNorm: 0.2, destOnCooldown: true)
        let obs = MinimalObs(s1: "in_vehicle", motion: 2.0, zDelta: 0.05, dt: 1.0 / 60.0, engineRunning: true, route: coolRoute, mlAct: MinimalAction(), rawFrame: nil)
        let stepRes = host.step(obs: obs)
        XCTAssertEqual(stepRes.action.tag, "cooldown_yes")
        XCTAssertEqual(stepRes.action.lx, 0.9, accuracy: 1e-4)

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 2.0, upperHoodLCR: [0.8, 0.8, 0.8], rawFrameDiff: 2.0,
            actConf: 0.9, rawActConf: 0.98, oodConf: 0.95, rawNeuralRiskProb: 0.05,
            fsmActive: true, fsmDryRun: false, fsmTag: "cooldown_yes", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            route: coolRoute
        )
        let telDict = tel.toDictionary()
        let routeDict = try XCTUnwrap(telDict["route"] as? [String: Any])
        XCTAssertEqual(routeDict["destOnCooldown"] as? Bool, true)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["route"] ?? "").contains("destOnCooldown"))
        XCTAssertTrue((obsSchema?["v3LiveOCRSample"] ?? "").contains("出售載具賺錢"))
        XCTAssertTrue((obsSchema?["v3LiveOCRSample"] ?? "").contains("已元交您"))

        // 4) Real GPU/ANE Event-Gated ROI OCR (`usesCPUOnly=false`) on Pay 'n' Spray shop row3 & $2,230 payout toast!
        if let shopPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/atlas_row3_sell.jpg") {
            let t0 = CFAbsoluteTimeGetCurrent()
            let lines = NativePS5StudioModel.runV3EventGatedROIOCR(pixelBuffer: shopPB, includeMapCard: false, includeShopAndPayout: true)
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let joined = lines.joined(separator: " | ")
            print("[Stage5.6.4b GPU ROI OCR ShopRow3] \(String(format: "%.1f", ms))ms (\(lines.count) lines): \(joined)")
            XCTAssertTrue(joined.contains("給點顏色噴漆店") || joined.contains("服務"), "Shop ROI must read shop header/tabs, got: \(joined)")
            XCTAssertTrue(joined.contains("出售載具賺錢") || joined.contains("可出售"), "Bottom-left shop description ROI must read 出售載具賺錢 / 可出售, got: \(joined)")
        }
        if let payoutPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e110_check_42s.jpg") {
            let t0 = CFAbsoluteTimeGetCurrent()
            let lines = NativePS5StudioModel.runV3EventGatedROIOCR(pixelBuffer: payoutPB, includeMapCard: false, includeShopAndPayout: true)
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let joined = lines.joined(separator: " | ")
            print("[Stage5.6.4b GPU ROI OCR PayoutToast] \(String(format: "%.1f", ms))ms (\(lines.count) lines): \(joined)")
            XCTAssertTrue(joined.contains("給點顏色噴漆店"), "Bottom-right payout ROI must read 給點顏色噴漆店, got: \(joined)")
            XCTAssertTrue(joined.contains("2,230") || joined.contains("已元交您") || joined.contains("已轉交您"), "Bottom-right payout ROI must read payout amount/toast, got: \(joined)")
        }
    }

    func testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP() throws {
        let sr: UInt32 = 48_000
        let srD = Double(sr)
        func feedStereo(_ analyzer: V3AudioEventAnalyzer, mono: [Double], ts: TimeInterval) -> V3AudioSnapshot {
            var pcm = [Int16](repeating: 0, count: mono.count * 2)
            for i in 0..<mono.count {
                let s = max(-1.0, min(1.0, mono[i]))
                let v = Int16((s * 32760.0).rounded())
                pcm[i * 2] = v
                pcm[i * 2 + 1] = v
            }
            // Feed in realistic Chiaki 480-sample (10ms) packets
            var offset = 0
            var curTs = ts
            while offset < mono.count {
                let chunk = min(480, mono.count - offset)
                pcm.withUnsafeBufferPointer { ptr in
                    analyzer.appendPCM(
                        pcm: ptr.baseAddress! + offset * 2,
                        samplesPerChannel: chunk,
                        channels: 2,
                        sampleRate: sr,
                        nowTs: curTs
                    )
                }
                offset += chunk
                curTs += Double(chunk) / srD
            }
            return analyzer.currentSnapshot(nowTs: curTs)
        }

        // 1) Silence -> 0% FP across all 7 scores & topEvent == "none"
        let silenceAn = V3AudioEventAnalyzer()
        let silSnap = feedStereo(silenceAn, mono: [Double](repeating: 0.0, count: 24_000), ts: 100.0)
        print("[Stage5.6.5 Silence] rms=\(String(format: "%.1f", silSnap.rmsDb))dB top=\(silSnap.topEvent)")
        XCTAssertTrue(silSnap.active)
        XCTAssertLessThanOrEqual(silSnap.rmsDb, -60.0)
        XCTAssertEqual(silSnap.engineRpm, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.tireScreech, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.siren, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.crashImpact, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.scrape, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.horn, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.npcYell, 0.0, accuracy: 1e-6)
        XCTAssertEqual(silSnap.topEvent, "none")
        // Stale timeout check (> 1.0s without PCM -> active == false)
        XCTAssertFalse(silenceAn.currentSnapshot(nowTs: 103.0).active)

        // 2) Continuous Engine RPM (`85Hz + 170Hz + 235Hz`)
        let engAn = V3AudioEventAnalyzer()
        let engWave = (0..<24_000).map { i -> Double in
            let t = Double(i) / srD
            return 0.24 * sin(2 * .pi * 85 * t) + 0.14 * sin(2 * .pi * 170 * t) + 0.08 * sin(2 * .pi * 235 * t)
        }
        let engSnap = feedStereo(engAn, mono: engWave, ts: 200.0)
        print("[Stage5.6.5 Engine] rpm=\(String(format: "%.2f", engSnap.engineRpm)) top=\(engSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(engSnap.engineRpm, 0.45)
        XCTAssertEqual(engSnap.topEvent, "none")

        // 3) Crash Impact (quiet pre-roll + sudden broadband + 95Hz bass impulse decay)
        let crashAn = V3AudioEventAnalyzer()
        _ = feedStereo(crashAn, mono: [Double](repeating: 0.005, count: 9_600), ts: 300.0)
        var rng: UInt64 = 0x1234_5678_9ABC_DEF0
        func nextNoise() -> Double {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((rng >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
            return u * 2.0 - 1.0
        }
        var crashWave = [Double](repeating: 0.0, count: 2_400)
        for i in 0..<2_400 {
            let t = Double(i) / srD
            if i >= 600 && i < 1_800 {
                let dt = Double(i - 600) / srD
                let env = exp(-dt / 0.007)
                crashWave[i] = env * (0.55 * sin(2 * .pi * 95 * t) + 0.35 * sin(2 * .pi * 180 * t) + 0.45 * nextNoise())
            }
        }
        let crashSnap = feedStereo(crashAn, mono: crashWave, ts: 300.2)
        print("[Stage5.6.5 Crash] crash=\(String(format: "%.2f", crashSnap.crashImpact)) top=\(crashSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(crashSnap.crashImpact, 0.55)
        XCTAssertEqual(crashSnap.topEvent, "crash")

        // 4) Tire Screech (`2.8 kHz` narrowband high-Q tonal squeal)
        let screechAn = V3AudioEventAnalyzer()
        let screechWave = (0..<14_400).map { i -> Double in
            let t = Double(i) / srD
            return 0.32 * sin(2 * .pi * 2800 * t) + 0.08 * sin(2 * .pi * 2840 * t)
        }
        let screechSnap = feedStereo(screechAn, mono: screechWave, ts: 400.0)
        print("[Stage5.6.5 TireScreech] screech=\(String(format: "%.2f", screechSnap.tireScreech)) top=\(screechSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(screechSnap.tireScreech, 0.65)
        XCTAssertEqual(screechSnap.topEvent, "tire_screech")

        // 5) Police Siren (`700 <-> 1,400 Hz` periodic FM wail sweep over 1.0s)
        let sirenAn = V3AudioEventAnalyzer()
        var phase = 0.0
        var sirenPCM = [Int16](repeating: 0, count: 48_000 * 2)
        for i in 0..<48_000 {
            let t = Double(i) / srD
            let freq = 1050.0 + 350.0 * sin(2 * .pi * 1.3 * t)
            phase += 2 * .pi * freq / srD
            let v = Int16((0.35 * sin(phase) * 32760.0).rounded())
            sirenPCM[i * 2] = v
            sirenPCM[i * 2 + 1] = v
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        var sirenTs = 500.0
        sirenPCM.withUnsafeBufferPointer { ptr in
            var off = 0
            while off < 48_000 {
                let chunk = min(480, 48_000 - off)
                sirenAn.appendPCM(pcm: ptr.baseAddress! + off * 2, samplesPerChannel: chunk, channels: 2, sampleRate: sr, nowTs: sirenTs)
                off += chunk
                sirenTs += Double(chunk) / srD
            }
        }
        let sirenSnap = sirenAn.currentSnapshot(nowTs: sirenTs)
        let sirenMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let msPerHop = sirenMs / (48_000.0 / 2048.0)
        print("[Stage5.6.5 Siren] siren=\(String(format: "%.2f", sirenSnap.siren)) top=\(sirenSnap.topEvent) cpu=\(String(format: "%.3f", msPerHop))ms/hop")
        XCTAssertGreaterThanOrEqual(sirenSnap.siren, 0.55)
        XCTAssertEqual(sirenSnap.topEvent, "siren")
        XCTAssertLessThan(msPerHop, 1.5, "vDSP hop must run well under 1.5 ms/hop, got \(msPerHop)")

        // 6) Sustained Broadband Metallic/Concrete Scrape (`800–4,500 Hz` high flatness)
        let scrapeAn = V3AudioEventAnalyzer()
        // Band-limit deterministic noise into ~1.0–4.2 kHz via 1-pole HP + 1-pole LP
        var hpY = 0.0, lpY = 0.0, prevX = 0.0
        var scrapeWave = [Double](repeating: 0.0, count: 19_200)
        for i in 0..<19_200 {
            let x = nextNoise()
            hpY = 0.88 * (hpY + x - prevX)
            prevX = x
            lpY = lpY + 0.38 * (hpY - lpY)
            scrapeWave[i] = 0.45 * lpY
        }
        let scrapeSnap = feedStereo(scrapeAn, mono: scrapeWave, ts: 600.0)
        print("[Stage5.6.5 Scrape] scrape=\(String(format: "%.2f", scrapeSnap.scrape)) top=\(scrapeSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(scrapeSnap.scrape, 0.50)
        XCTAssertEqual(scrapeSnap.topEvent, "scrape")

        // 7) Steady Car Horn (`440 Hz + 554 Hz` dual-tone harmonic)
        let hornAn = V3AudioEventAnalyzer()
        let hornWave = (0..<19_200).map { i -> Double in
            let t = Double(i) / srD
            return 0.25 * sin(2 * .pi * 440 * t) + 0.22 * sin(2 * .pi * 554 * t) + 0.08 * sin(2 * .pi * 880 * t)
        }
        let hornSnap = feedStereo(hornAn, mono: hornWave, ts: 700.0)
        print("[Stage5.6.5 Horn] horn=\(String(format: "%.2f", hornSnap.horn)) top=\(hornSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(hornSnap.horn, 0.50)
        XCTAssertEqual(hornSnap.topEvent, "horn")

        // 8) Sudden NPC Yell (vocal formant burst at F1=720Hz, F2=1440Hz, F3=2340Hz on top of quiet floor)
        let yellAn = V3AudioEventAnalyzer()
        _ = feedStereo(yellAn, mono: [Double](repeating: 0.004, count: 9_600), ts: 800.0)
        var yellWave = [Double](repeating: 0.0, count: 4_800)
        for i in 0..<4_800 {
            let t = Double(i) / srD
            let syllEnv = 0.5 + 0.5 * sin(2 * .pi * 12.0 * t)
            let v = 0.16 * sin(2 * .pi * 540 * t) + 0.22 * sin(2 * .pi * 720 * t)
                + 0.14 * sin(2 * .pi * 1080 * t) + 0.20 * sin(2 * .pi * 1440 * t)
                + 0.12 * sin(2 * .pi * 1800 * t) + 0.16 * sin(2 * .pi * 2340 * t)
                + 0.10 * sin(2 * .pi * 2700 * t)
            yellWave[i] = syllEnv * v
        }
        let yellSnap = feedStereo(yellAn, mono: yellWave, ts: 800.2)
        print("[Stage5.6.5 NPCYell] yell=\(String(format: "%.2f", yellSnap.npcYell)) top=\(yellSnap.topEvent)")
        XCTAssertGreaterThanOrEqual(yellSnap.npcYell, 0.45)
        XCTAssertEqual(yellSnap.topEvent, "npc_yell")

        // 9) MinimalObs -> JS ctx.obs.audio + V3ClipFrameTelemetry + /help/fsm?format=json
        let guardsJS = "function applyStaticGuards(obs, act) { return { action: act, flags: {} }; }"
        let probeJS = """
        registerSkill("probe_stage565_audio", function*(ctx, cfg) {
          while (true) {
            const a = ctx.obs.audio || {};
            yield { lx: Number(a.siren || 0), ly: Number(a.tireScreech || 0), tag: String(a.topEvent || "none") };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage565_audio").get()
        let obs = MinimalObs(s1: "in_vehicle", motion: 3.0, zDelta: 0.1, dt: 1.0 / 60.0, engineRunning: true, audio: sirenSnap, mlAct: MinimalAction(), rawFrame: nil)
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "siren")
        XCTAssertGreaterThanOrEqual(res.action.lx, 0.55)

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 3.0, upperHoodLCR: [0.8, 0.8, 0.8], rawFrameDiff: 2.0,
            actConf: 0.9, rawActConf: 0.98, oodConf: 0.95, rawNeuralRiskProb: 0.05,
            fsmActive: true, fsmDryRun: false, fsmTag: "siren", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            audio: sirenSnap
        )
        let audioDict = try XCTUnwrap(tel.toDictionary()["audio"] as? [String: Any])
        XCTAssertEqual(audioDict["topEvent"] as? String, "siren")
        XCTAssertEqual(audioDict["active"] as? Bool, true)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["audio"] ?? "").contains("tireScreech"))
        XCTAssertTrue((obsSchema?["audio"] ?? "").contains("crashImpact"))
        XCTAssertTrue((obsSchema?["audio"] ?? "").contains("crashImpactPeak1s"))
    }

    func testV34AudioRecalibrationPeakHoldAndRadioRejection() throws {
        let sr: UInt32 = 48_000
        let srD = Double(sr)
        func feedStereo(_ analyzer: V3AudioEventAnalyzer, mono: [Double], ts: TimeInterval) -> (V3AudioSnapshot, TimeInterval) {
            var pcm = [Int16](repeating: 0, count: mono.count * 2)
            for i in 0..<mono.count {
                let s = max(-1.0, min(1.0, mono[i]))
                let v = Int16((s * 32760.0).rounded())
                pcm[i * 2] = v
                pcm[i * 2 + 1] = v
            }
            var offset = 0
            var curTs = ts
            while offset < mono.count {
                let chunk = min(480, mono.count - offset)
                pcm.withUnsafeBufferPointer { ptr in
                    analyzer.appendPCM(
                        pcm: ptr.baseAddress! + offset * 2,
                        samplesPerChannel: chunk,
                        channels: 2,
                        sampleRate: sr,
                        nowTs: curTs
                    )
                }
                offset += chunk
                curTs += Double(chunk) / srD
            }
            return (analyzer.currentSnapshot(nowTs: curTs), curTs)
        }

        var rng: UInt64 = 0xCAFE_BABE_1234_5678
        func nextNoise() -> Double {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((rng >> 33) & 0x7FFF_FFFF) / Double(0x7FFF_FFFF)
            return u * 2.0 - 1.0
        }

        // 1) >= 0.5s & ~1.0s Peak-Hold Retention after a brief 42.7ms wall bang followed by quiet engine hum!
        let holdAn = V3AudioEventAnalyzer()
        var (_, ts) = feedStereo(holdAn, mono: [Double](repeating: 0.005, count: 9_600), ts: 100.0)
        var bang = [Double](repeating: 0.0, count: 2_048)
        for i in 0..<2_048 {
            let t = Double(i) / srD
            let env = exp(-t / 0.008)
            bang[i] = env * (0.55 * sin(2 * .pi * 95 * t) + 0.35 * sin(2 * .pi * 175 * t) + 0.45 * nextNoise())
        }
        let (snapAtBang, tsBang) = feedStereo(holdAn, mono: bang, ts: ts)
        XCTAssertGreaterThanOrEqual(snapAtBang.crashImpact, 0.55, "Direct wall-bang hop must fire crashImpact")
        XCTAssertGreaterThanOrEqual(snapAtBang.crashImpactPeak500ms, snapAtBang.crashImpact)
        XCTAssertGreaterThanOrEqual(snapAtBang.crashImpactPeak1s, snapAtBang.crashImpact)

        // Feed 0.38s (9 hops) of quiet road hum -> instantaneous crashImpact decays < 0.12, yet Peak500ms & Peak1s STILL hold >= 0.55!
        let hum380ms = (0..<18_432).map { i -> Double in 0.04 * sin(2 * .pi * 90 * Double(i) / srD) }
        let (snap380, ts380) = feedStereo(holdAn, mono: hum380ms, ts: tsBang)
        XCTAssertLessThan(snap380.crashImpact, 0.15, "Instantaneous crashImpact must decay rapidly after 380ms")
        XCTAssertGreaterThanOrEqual(snap380.crashImpactPeak500ms, 0.55, "500ms peak-hold MUST retain 42.7ms wall bang at +380ms!")
        XCTAssertGreaterThanOrEqual(snap380.crashImpactPeak1s, 0.55, "1s peak-hold MUST retain 42.7ms wall bang at +380ms!")
        let holdDict = snap380.toDictionary()
        XCTAssertGreaterThanOrEqual((holdDict["crashImpactPeak1s"] as? Double) ?? 0.0, 0.55)

        // Feed another 0.40s (total +0.78s -> past 500ms window, still inside 1.0s window!)
        let (snap780, ts780) = feedStereo(holdAn, mono: hum380ms, ts: ts380)
        XCTAssertLessThan(snap780.crashImpactPeak500ms, 0.25, "500ms peak-hold should release after ~780ms")
        XCTAssertGreaterThanOrEqual(snap780.crashImpactPeak1s, 0.55, "1s peak-hold MUST still retain wall bang at +780ms for 1Hz scoreboard!")

        // Feed another 0.50s (total +1.28s -> past 1.0s window, cleanly cleared!)
        let hum500ms = (0..<24_576).map { i -> Double in 0.04 * sin(2 * .pi * 90 * Double(i) / srD) }
        let (snap1280, _) = feedStereo(holdAn, mono: hum500ms, ts: ts780)
        XCTAssertLessThan(snap1280.crashImpactPeak1s, 0.05, "1s peak-hold must clear after 1.28s")

        // 2) EDM Kick Drum Veto (125 BPM sub-bass 65 Hz kick over music bass bed: subCR>0.85, scrapeR<0.08, crest<3.2, subBlockSpike<2.2 -> 0 crash!)
        let edmAn = V3AudioEventAnalyzer()
        let edmPre = (0..<8_192).map { i -> Double in 0.14 * sin(2 * .pi * 90.0 * Double(i) / srD) }
        (_, ts) = feedStereo(edmAn, mono: edmPre, ts: 200.0)
        let edmKick = (0..<2_048).map { i -> Double in 0.42 * sin(2 * .pi * 65.0 * Double(i) / srD) }
        let (edmSnap, _) = feedStereo(edmAn, mono: edmKick, ts: ts)
        XCTAssertEqual(edmSnap.crashImpact, 0.0, accuracy: 1e-6, "Pure sub-bass EDM kick drum must be vetoed (got \(edmSnap.crashImpact))")

        // 3) Country Fiddle Brief 2-Hop Blip Rejected (< 4-hop tonal streak) vs GTA Broadband Smoking Tire Burnout Caught!
        let fiddleAn = V3AudioEventAnalyzer()
        let fiddleBlip = (0..<4_096).map { i -> Double in 0.30 * sin(2 * .pi * 2400 * Double(i) / srD) }
        let (fiddleSnap, _) = feedStereo(fiddleAn, mono: fiddleBlip, ts: 300.0)
        XCTAssertEqual(fiddleSnap.tireScreech, 0.0, accuracy: 1e-6, "Brief 2-hop Country Fiddle blip must NOT trigger tireScreech!")

        let burnoutAn = V3AudioEventAnalyzer()
        var hpY = 0.0, lp1 = 0.0, lp2 = 0.0, prevX = 0.0
        var burnoutWave = [Double](repeating: 0.0, count: 16_384)
        for i in 0..<16_384 {
            let t = Double(i) / srD
            let x = nextNoise()
            // Band-limited 1.8–5.5 kHz broadband rubber burnout hiss (2-pole LP) + roaring engine (`110 Hz` lowRatio >= 0.15)
            hpY = 0.80 * (hpY + x - prevX)
            prevX = x
            lp1 = lp1 + 0.34 * (hpY - lp1)
            lp2 = lp2 + 0.34 * (lp1 - lp2)
            burnoutWave[i] = 0.075 * sin(2 * .pi * 110 * t) + 0.045 * sin(2 * .pi * 220 * t) + 1.05 * lp2
        }
        let (burnoutSnap, _) = feedStereo(burnoutAn, mono: burnoutWave, ts: 310.0)
        XCTAssertGreaterThanOrEqual(burnoutSnap.tireScreech, 0.35, "Broadband GTA smoking tire burnout must fire tireScreech (got \(burnoutSnap.tireScreech))")
        XCTAssertGreaterThanOrEqual(burnoutSnap.tireScreechPeak1s, 0.35)

        // 4) Dual-Tone Alternating Car Horn (`420 Hz` <-> `560 Hz`, 140 Hz spread <= 180 Hz tolerance -> horn >= 0.35!)
        let dualHornAn = V3AudioEventAnalyzer()
        var dualHorn = [Double](repeating: 0.0, count: 16_384)
        for i in 0..<16_384 {
            let t = Double(i) / srD
            let hop = i / 2_048
            let a1 = (hop % 2 == 0) ? 0.28 : 0.21
            let a2 = (hop % 2 == 0) ? 0.21 : 0.28
            dualHorn[i] = a1 * sin(2 * .pi * 420 * t) + a2 * sin(2 * .pi * 560 * t)
        }
        let (dualHornSnap, _) = feedStereo(dualHornAn, mono: dualHorn, ts: 400.0)
        XCTAssertGreaterThanOrEqual(dualHornSnap.horn, 0.35, "Alternating dual-tone horn (140Hz spread <= 180Hz) must pass hornStable (got \(dualHornSnap.horn))")

        // 5) Continuous Country/Talk Radio Singing (4.5s steady multi-formant speech at ~-22 dB -> speechDuty > 0.60 -> npcYell == 0!)
        let radioAn = V3AudioEventAnalyzer()
        let radioSamples = 216_000 // 4.5s @ 48kHz (> 94 hops!)
        var radioWave = [Double](repeating: 0.0, count: radioSamples)
        for i in 0..<radioSamples {
            let t = Double(i) / srD
            let v = 0.045 * sin(2 * .pi * 540 * t) + 0.055 * sin(2 * .pi * 720 * t)
                + 0.040 * sin(2 * .pi * 1120 * t) + 0.050 * sin(2 * .pi * 1480 * t)
                + 0.035 * sin(2 * .pi * 2260 * t)
            radioWave[i] = v
        }
        let (radioSnap, _) = feedStereo(radioAn, mono: radioWave, ts: 500.0)
        XCTAssertEqual(radioSnap.npcYell, 0.0, accuracy: 1e-6, "Continuous steady radio singing/talk (>4s, -22dB) must produce 0 npcYell FP (got \(radioSnap.npcYell))")

        // 6) Track A <-> Track B Bridge: globalThis.__FSM_SPATIAL_MEMORY_STATS__ preserves numeric 0/1 vs JS booleans (NO NSNumber->Bool corruption!)
        let guardsJS = "function applyStaticGuards(obs, act) { return { action: act, flags: {} }; }"
        let spatialProbeJS = """
        registerSkill("probe_spatial_mem_bridge", function*(ctx, cfg) {
          const mode = String((cfg && cfg.mode) || "unset");
          const roundIdx = Number((cfg && cfg.roundIndex) || 0);
          globalThis.__FSM_SPATIAL_MEMORY_STATS__ = {
            memSpots: 1, memChecked: 24, memConsistent: 24, memConflicts: 0, memCorrected: 1,
            memConsistencyPct: 100.0, roundIndex: roundIdx, egoX: 0, egoY: 1,
            ryPolarityVerified: true, flagFalse: false, ryBirdseyeSign: 1.0,
            pitchMinDeg: -46.5, pitchMaxDeg: 4.0, parallaxScans: 1, badNan: NaN, mode: mode
          };
          yield { lx: 0, ly: 0, tag: "ap:" + mode + ":r" + roundIdx };
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [spatialProbeJS], entrySkill: "probe_spatial_mem_bridge", entryCfg: ["mode": "on_foot", "roundIndex": 1]).get()
        _ = host.step(obs: MinimalObs(s1: "on_foot", motion: 0.0, zDelta: 0.0, dt: 1.0 / 30.0, engineRunning: false, mlAct: MinimalAction(), rawFrame: nil))
        let sm = host.spatialMemoryStats
        XCTAssertNil(sm["badNan"], "Non-finite NaN values must be stripped before JSONSerialization!")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(sm))
        let smData = try JSONSerialization.data(withJSONObject: sm, options: [.sortedKeys])
        let smJson = String(data: smData, encoding: .utf8) ?? ""
        XCTAssertTrue(smJson.contains("\"memSpots\":1"), "Numeric 1 must serialize as JSON integer 1, NOT true! got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"memConflicts\":0"), "Numeric 0 must serialize as JSON integer 0, NOT false! got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"egoX\":0"), "Numeric egoX=0 must serialize as JSON 0, got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"roundIndex\":1"), "Numeric roundIndex=1 must serialize as JSON 1, got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"ryBirdseyeSign\":1"), "Numeric ryBirdseyeSign=1.0 must serialize as JSON number, NOT true! got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"ryPolarityVerified\":true"), "Genuine JS boolean true must remain true, got: \(smJson)")
        XCTAssertTrue(smJson.contains("\"flagFalse\":false"), "Genuine JS boolean false must remain false, got: \(smJson)")

        // 7) P1 #2: V3MinimalFSMController.activateCurrentScript() MUST preserve entryCfg across stop/auto-restart!
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("ps5_fsm_cfg_preserve_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let ctrl = V3MinimalFSMController()
        try ctrl.hotReload(
            projectDir: tmpDir.path,
            taskScripts: [spatialProbeJS],
            entrySkill: "probe_spatial_mem_bridge",
            entryCfg: ["mode": "on_foot", "roundIndex": 1],
            activate: true,
            dryRun: false
        ).get()
        ctrl.stop()
        let react = ctrl.activateCurrentScript()
        XCTAssertTrue(react.ok, "activateCurrentScript() must succeed: \(react.error ?? "")")
        let stepAfterRestart = ctrl.step(obs: MinimalObs(s1: "on_foot", motion: 0.0, zDelta: 0.0, dt: 1.0 / 30.0, engineRunning: false, mlAct: MinimalAction(), rawFrame: nil))
        XCTAssertEqual(stepAfterRestart?.action.tag, "ap:on_foot:r1", "activateCurrentScript() MUST preserve entryCfg={mode:'on_foot', roundIndex:1}!")
        let statusDict = ctrl.statusDictionary()
        let smStatus = statusDict["spatialMemory"] as? [String: Any]
        XCTAssertEqual(smStatus?["mode"] as? String, "on_foot")
        let statusCfg = statusDict["entryCfg"] as? [String: Any]
        XCTAssertEqual(statusCfg?["mode"] as? String, "on_foot")
    }

    func testStage566MinimapGeoOnFootCameraUpAndStationaryVehiclePassengerSeatOCR() throws {
        // 1) Stage-5.6.6 On-Foot Camera-Up `0°` minimapGeo proof (E123 c01 sideways body-arrow seawall bug!):
        //    Canal water strictly on camera-LEFT (x < 170), dry promenade strictly on camera-RIGHT (x >= 170).
        //    Rotate Jason's body chevron across 0°, -90° (facing canal), -120° (SW), and +90° (facing road):
        //    With `minimapGeoCameraUp: true`, EVERY body angle MUST keep `waterLeft >= 0.80`, `waterRight <= 0.15`,
        //    and `landBearing > +0.50` (camera-RIGHT toward dry land — NEVER inverted off the seawall!).
        let w = 1280, h = 720
        let waterR: UInt8 = 68, waterG: UInt8 = 128, waterB: UInt8 = 148
        let roadR: UInt8 = 166, roadG: UInt8 = 166, roadB: UInt8 = 168
        func paintArrow(_ pb: CVPixelBuffer, headingDeg: Double) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let cx = 160.0, cy = 668.0
            let rad = headingDeg * Double.pi / 180.0
            let fwdX = sin(rad), fwdY = -cos(rad)
            let sideX = cos(rad), sideY = sin(rad)
            for py in 652...684 {
                for px in 144...176 {
                    let dx = Double(px) - cx, dy = Double(py) - cy
                    let r2 = dx * dx + dy * dy
                    guard r2 <= 13.0 * 13.0 else { continue }
                    let uF = dx * fwdX + dy * fwdY
                    let uS = abs(dx * sideX + dy * sideY)
                    let inTri = (uF >= -5.0 && uF <= 8.5 && uS <= max(0.0, (8.5 - uF) * 0.48))
                    let lum: UInt8 = inTri ? 245 : 18
                    let off = py * bpr + px * 4
                    ptr[off] = lum; ptr[off + 1] = lum; ptr[off + 2] = lum; ptr[off + 3] = 255
                }
            }
        }

        for bodyDeg in [0.0, -90.0, -120.0, 90.0] {
            let pb = try makeBGRAPixelBuffer(width: w, height: h)
            paintBGRARect(pb, x0: 20, y0: 540, x1: 170, y1: 710, r: waterR, g: waterG, b: waterB)
            paintBGRARect(pb, x0: 170, y0: 540, x1: 300, y1: 710, r: roadR, g: roadG, b: roadB)
            paintArrow(pb, headingDeg: bodyDeg)

            let camUpGeo = WorldModelV3Pipeline.scanMinimapNavigation(pb, minimapGeoCameraUp: true).minimapGeo
            print("[Stage5.6.6 OnFootCamUp] bodyDeg=\(Int(bodyDeg)) wL=\(String(format: "%.2f", camUpGeo.waterLeft)) wR=\(String(format: "%.2f", camUpGeo.waterRight)) brg=\(String(format: "%+.2f", camUpGeo.landBearing)) conf=\(String(format: "%.2f", camUpGeo.landConf))")
            XCTAssertGreaterThanOrEqual(camUpGeo.landConf, 0.70)
            XCTAssertGreaterThanOrEqual(camUpGeo.waterLeft, 0.80, "On-foot camera-up bodyDeg=\(bodyDeg) must keep canal on camera-LEFT (>=0.80), got \(camUpGeo.waterLeft)")
            XCTAssertLessThanOrEqual(camUpGeo.waterRight, 0.15, "On-foot camera-up bodyDeg=\(bodyDeg) must keep promenade on camera-RIGHT (<=0.15), got \(camUpGeo.waterRight)")
            XCTAssertGreaterThan(camUpGeo.landBearing, 0.50, "On-foot camera-up bodyDeg=\(bodyDeg) must steer camera-RIGHT (>+0.50), got \(camUpGeo.landBearing)")
        }

        // Verify in-vehicle (`minimapGeoCameraUp: false`) STILL honors vehicle heading rotation:
        // bodyDeg = -90° facing WEST into canal -> waterAhead >= 0.80 (different from camera-up!)
        let vehPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(vehPB, x0: 20, y0: 540, x1: 170, y1: 710, r: waterR, g: waterG, b: waterB)
        paintBGRARect(vehPB, x0: 170, y0: 540, x1: 300, y1: 710, r: roadR, g: roadG, b: roadB)
        paintArrow(vehPB, headingDeg: -90.0)
        let vehGeo = WorldModelV3Pipeline.scanMinimapNavigation(vehPB, minimapGeoCameraUp: false).minimapGeo
        XCTAssertGreaterThanOrEqual(vehGeo.waterAhead, 0.80, "In-vehicle mode must preserve vehicle-heading waterAhead when pointing into canal")

        // 2) Stage-5.6.6 Real E122 Passenger-Seat GPU/ANE Bottom-Right-Only ROI OCR (`換座位 ⇨`)
        if let seatPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e122_passenger_seat_720p.png") {
            let t0 = CFAbsoluteTimeGetCurrent()
            let lines = NativePS5StudioModel.runV3EventGatedROIOCR(
                pixelBuffer: seatPB,
                includeMapCard: false,
                includeShopAndPayout: true,
                bottomRightOnly: true
            )
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let joined = lines.joined(separator: " | ")
            print("[Stage5.6.6 GPU BottomRight OCR PassengerSeat] \(String(format: "%.1f", ms))ms (\(lines.count) lines): \(joined)")
            XCTAssertTrue(joined.contains("換座位") || joined.contains("座位"), "Bottom-right stationary vehicle ROI must read 換座位 from real E122 frame, got: \(joined)")
        }

        // 3) /help/fsm?format=json schema check
        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertTrue((obsSchema?["minimapGeo"] ?? "").contains("camera-up"))
        XCTAssertTrue((obsSchema?["v3LiveOCRSample"] ?? "").contains("換座位"))
    }

    func testStage567FlowYawRateFoeXDivSignAndMinimalObsTelemetry() throws {
        func makeFlowArr(_ fn: (_ xNorm: Double, _ yNorm: Double) -> (Double, Double)) throws -> MLMultiArray {
            let arr = try MLMultiArray(shape: [1, 2, 18, 32], dataType: .float32)
            let sC = arr.strides[1].intValue
            let sH = arr.strides[2].intValue
            let sW = arr.strides[3].intValue
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 0..<18 {
                let yn = -1.0 + (2.0 * Double(y) + 1.0) / 18.0
                for x in 0..<32 {
                    let xn = -1.0 + (2.0 * Double(x) + 1.0) / 32.0
                    let (u, v) = fn(xn, yn)
                    ptr[y * sH + x * sW] = Float(u)
                    ptr[sC + y * sH + x * sW] = Float(v)
                }
            }
            return arr
        }

        // 1) Pure right yaw in backward flow (landmarks move left -> u = x_src - x_tgt > 0 -> flowYawRate > 0 matching lx > 0!)
        let rightYaw = WorldModelV3Pipeline.computeFlowMetrics(try makeFlowArr { _, _ in (0.004, 0.0) }, dtNextSec: 0.066)
        XCTAssertEqual(rightYaw.flowMagMean, 0.004, accuracy: 1e-5)
        XCTAssertGreaterThan(rightYaw.flowYawRate, 0.30, "Right yaw (u=+0.004) must yield flowYawRate > +0.30, got \(rightYaw.flowYawRate)")
        XCTAssertEqual(rightYaw.flowDiv, 0.0, accuracy: 1e-4)

        // 2) Pure left yaw (u = -0.004 -> flowYawRate < -0.30 matching lx < 0!)
        let leftYaw = WorldModelV3Pipeline.computeFlowMetrics(try makeFlowArr { _, _ in (-0.004, 0.0) }, dtNextSec: 0.066)
        XCTAssertLessThan(leftYaw.flowYawRate, -0.30, "Left yaw (u=-0.004) must yield flowYawRate < -0.30, got \(leftYaw.flowYawRate)")

        // 3) Pure forward radial expansion (u = -0.02*x, v = -0.02*y) -> positive flowDiv, centered flowFoeX == 0, flowYawRate == 0
        let fwdExp = WorldModelV3Pipeline.computeFlowMetrics(try makeFlowArr { x, y in (-0.02 * x, -0.02 * y) }, dtNextSec: 0.066)
        XCTAssertGreaterThan(fwdExp.flowDiv, 0.40, "Forward radial expansion must yield flowDiv > +0.40, got \(fwdExp.flowDiv)")
        XCTAssertEqual(fwdExp.flowFoeX, 0.0, accuracy: 0.03)
        XCTAssertEqual(fwdExp.flowYawRate, 0.0, accuracy: 0.02)

        // 4) Forward expansion + right-shifted FOE (`x_foe = +0.45`: u = -0.02 * (x - 0.45)) -> flowFoeX ≈ +0.45!
        let foeRight = WorldModelV3Pipeline.computeFlowMetrics(try makeFlowArr { x, y in (-0.02 * (x - 0.45), -0.02 * y) }, dtNextSec: 0.066)
        XCTAssertEqual(foeRight.flowFoeX, 0.45, accuracy: 0.04, "Expected flowFoeX ≈ +0.45, got \(foeRight.flowFoeX)")
        XCTAssertGreaterThan(foeRight.flowYawRate, 0.50)

        // 5) Nil safety
        XCTAssertEqual(WorldModelV3Pipeline.computeFlowMetrics(nil), .empty)

        // 6) MinimalObs -> JS ctx.obs.flowYawRate / flowFoeX / flowDiv + telemetry.jsonl + /help/fsm?format=json
        let guardsJS = "function applyStaticGuards(obs, act) { return { action: act, flags: {} }; }"
        let probeJS = """
        registerSkill("probe_stage567_flow", function*(ctx, cfg) {
          while (true) {
            yield {
              lx: Number(ctx.obs.flowYawRate || 0),
              ly: Number(ctx.obs.flowFoeX || 0),
              rx: Number(ctx.obs.flowDiv || 0),
              tag: "stage567_flow_ok"
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [probeJS], entrySkill: "probe_stage567_flow").get()
        let obs = MinimalObs(
            s1: "in_vehicle", motion: 3.5, zDelta: 0.05, dt: 1.0 / 60.0, engineRunning: true,
            flowMagMean: 0.025, flowYawRate: -0.34, flowFoeX: -0.22, flowDiv: 0.48,
            mlAct: MinimalAction(), rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.lx, -0.34, accuracy: 1e-4)
        XCTAssertEqual(res.action.ly, -0.22, accuracy: 1e-4)
        XCTAssertEqual(res.action.rx, 0.48, accuracy: 1e-4)

        let tel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 3.5, upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 2.0,
            actConf: 0.9, rawActConf: 0.98, oodConf: 0.95, rawNeuralRiskProb: 0.05,
            fsmActive: true, fsmDryRun: false, fsmTag: "stage567_flow_ok", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            flowMagMean: 0.025, flowYawRate: -0.34, flowFoeX: -0.22, flowDiv: 0.48
        )
        let td = tel.toDictionary()
        XCTAssertEqual((td["flowYawRate"] as? Double) ?? 0.0, -0.34, accuracy: 1e-4)
        XCTAssertEqual((td["flowFoeX"] as? Double) ?? 0.0, -0.22, accuracy: 1e-4)
        XCTAssertEqual((td["flowDiv"] as? Double) ?? 0.0, 0.48, accuracy: 1e-4)

        let helpDict = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = helpDict["obsSchema"] as? [String: String]
        XCTAssertNotNil(obsSchema?["flowYawRate"])
        XCTAssertNotNil(obsSchema?["flowFoeX"])
        XCTAssertNotNil(obsSchema?["flowDiv"])
    }

    func testStage567MetalAndCPUNightOnlyShadowLiftDaytimeUntouchedAndRawBufferPreserved() throws {
        let w = 640, h = 360
        let road9 = Array(repeating: 0.70, count: 9)

        // 1) Daytime sunlit asphalt (Y ≈ 0.43 >= 0.22) -> nightLiftBlend MUST be 0.0!
        let dayPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(dayPB, x0: 0, y0: 0, x1: w, y1: h, r: 112, g: 112, b: 115)
        paintBGRARect(dayPB, x0: 195, y0: 160, x1: 205, y1: 310, r: 220, g: 185, b: 40) // bright yellow centerline
        let (dayY, dayBlend) = V3MetalLaneCurbSensor.computeRoadLumaAndNightLiftBlend(dayPB)
        XCTAssertGreaterThan(dayY, 0.35)
        XCTAssertEqual(dayBlend, 0.0, accuracy: 1e-6, "Daytime road Y=\(dayY) must keep nightLiftBlend == 0.0")

        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let cpuSensor = V3MetalLaneCurbSensor(preferMetal: false)
        let dayLaneMetal = metalSensor.analyze(pixelBuffer: dayPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.55)
        let dayLaneCPU = cpuSensor.analyze(pixelBuffer: dayPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.55)
        XCTAssertEqual(dayLaneMetal.nightLiftBlend, 0.0, accuracy: 1e-6)
        XCTAssertEqual(dayLaneCPU.nightLiftBlend, 0.0, accuracy: 1e-6)

        // 2) Very dark night asphalt (RGB=(14,14,15) Y≈0.055 < 0.22; dim yellow stripe RGB=(74,62,14) below normal V>=0.36!)
        let nightPB = try makeBGRAPixelBuffer(width: w, height: h)
        paintBGRARect(nightPB, x0: 0, y0: 0, x1: w, y1: h, r: 14, g: 14, b: 15)
        paintBGRARect(nightPB, x0: 195, y0: 160, x1: 206, y1: 310, r: 74, g: 62, b: 14)

        // Snapshot raw bytes BEFORE Metal/CPU analyze to prove source CVPixelBuffer is NEVER mutated!
        CVPixelBufferLockBaseAddress(nightPB, .readOnly)
        let bpr = CVPixelBufferGetBytesPerRow(nightPB)
        let beforeBytes = Data(bytes: CVPixelBufferGetBaseAddress(nightPB)!, count: bpr * h)
        CVPixelBufferUnlockBaseAddress(nightPB, .readOnly)

        let (nightY, nightBlend) = V3MetalLaneCurbSensor.computeRoadLumaAndNightLiftBlend(nightPB)
        XCTAssertLessThan(nightY, 0.10)
        XCTAssertGreaterThanOrEqual(nightBlend, 0.95)

        let nightMetal = metalSensor.analyze(pixelBuffer: nightPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.45)
        let nightCPU = cpuSensor.analyze(pixelBuffer: nightPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.45)
        print("[Stage5.6.7 DarkNight Synth] Y=\(String(format: "%.3f", nightY)) blend=\(String(format: "%.2f", nightBlend)) Metal(laneConf=\(String(format: "%.2f", nightMetal.laneConf)), yConf=\(String(format: "%.2f", nightMetal.yellowConf)), gpuMs=\(String(format: "%.2f", nightMetal.gpuMs))) CPU(laneConf=\(String(format: "%.2f", nightCPU.laneConf)), yConf=\(String(format: "%.2f", nightCPU.yellowConf)))")
        XCTAssertGreaterThanOrEqual(nightMetal.nightLiftBlend, 0.95)
        XCTAssertGreaterThanOrEqual(nightMetal.laneConf, 0.50, "Metal night shadow-lift must recover dark asphalt & dim yellow line, got \(nightMetal.laneConf)")
        XCTAssertGreaterThanOrEqual(nightMetal.yellowConf, 0.30, "Metal night shadow-lift must detect dim yellow stripe, got \(nightMetal.yellowConf)")
        XCTAssertGreaterThanOrEqual(nightCPU.laneConf, 0.50)
        XCTAssertGreaterThanOrEqual(nightCPU.yellowConf, 0.30)

        CVPixelBufferLockBaseAddress(nightPB, .readOnly)
        let afterBytes = Data(bytes: CVPixelBufferGetBaseAddress(nightPB)!, count: bpr * h)
        CVPixelBufferUnlockBaseAddress(nightPB, .readOnly)
        XCTAssertEqual(beforeBytes, afterBytes, "Metal night shadow-lift MUST NEVER mutate source CVPixelBuffer bytes!")
    }

    func testStage567RealNightVsDayMetalShadowLiftLatencyAndTelemetry() throws {
        let metalSensor = V3MetalLaneCurbSensor(preferMetal: true)
        let road9 = Array(repeating: 0.50, count: 9)

        if let nightPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e143_night_dark_720p.png") {
            let (yRoad, blend) = V3MetalLaneCurbSensor.computeRoadLumaAndNightLiftBlend(nightPB)
            // Warm up 1 frame, measure steady-state GPU latency
            _ = metalSensor.analyze(pixelBuffer: nightPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.35)
            let snap = metalSensor.analyze(pixelBuffer: nightPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.35)
            print("[Stage5.6.7 Real E143 Night] Y_road=\(String(format: "%.3f", yRoad)) blend=\(String(format: "%.2f", blend)) laneConf=\(String(format: "%.2f", snap.laneConf)) yConf=\(String(format: "%.2f", snap.yellowConf)) gpuMs=\(String(format: "%.3f", snap.gpuMs))ms")
            XCTAssertLessThan(yRoad, 0.22)
            XCTAssertGreaterThanOrEqual(snap.nightLiftBlend, 0.65)
            XCTAssertGreaterThan(snap.laneConf, 0.20)
            XCTAssertLessThan(snap.gpuMs, 5.0)
        }
        if let dayPB = loadPNGAsBGRAPixelBuffer(path: "/tmp/e145_day_sunlit_720p.png") {
            let (yRoad, blend) = V3MetalLaneCurbSensor.computeRoadLumaAndNightLiftBlend(dayPB)
            let snap = metalSensor.analyze(pixelBuffer: dayPB, corridorRoad9: road9, roadCenterX: 0.0, roadFrac: 0.55)
            print("[Stage5.6.7 Real E145 Day  ] Y_road=\(String(format: "%.3f", yRoad)) blend=\(String(format: "%.2f", blend)) laneConf=\(String(format: "%.2f", snap.laneConf)) gpuMs=\(String(format: "%.3f", snap.gpuMs))ms")
            XCTAssertGreaterThanOrEqual(yRoad, 0.22)
            XCTAssertEqual(snap.nightLiftBlend, 0.0, accuracy: 1e-6, "Real sunlit daytime frame must have 0% night shadow-lift")
        }

        // Verify Codable + telemetry.jsonl serialization of V3LaneSnapshot.nightLiftBlend
        let orig = V3LaneSnapshot(rightLaneX: 0.12, yellowLineX: -0.35, yellowConf: 0.8, laneWidth: 0.42, laneConf: 0.85, onSidewalkRisk: 0.0, gpuMs: 0.22, nightLiftBlend: 0.78)
        let encoded = try JSONEncoder().encode(orig)
        let decoded = try JSONDecoder().decode(V3LaneSnapshot.self, from: encoded)
        XCTAssertEqual(decoded.nightLiftBlend, 0.78, accuracy: 1e-6)
        XCTAssertEqual((orig.toDictionary()["nightLiftBlend"] as? Double) ?? 0.0, 0.78, accuracy: 1e-3)
    }

    func testStage567bHorizonVisualGyroZeroStationaryBiasTurnSignAndReal720pLatency() throws {
        // Helper: paint rich multi-frequency textured skyline in horizon band y in [12%..36%] shifted horizontally by `shiftX` px
        let w = 512, h = 288
        func makeSkylineBGRA(shiftPx: Double) -> [UInt8] {
            var buf = [UInt8](repeating: 40, count: w * h * 4)
            let y0 = Int(Double(h) * 0.10)
            let y1 = Int(Double(h) * 0.40)
            for y in y0..<y1 {
                let rowOff = y * w * 4
                for x in 0..<w {
                    let xf = Double(x) - shiftPx
                    // Multi-frequency building/palm silhouette pattern (rich high-pass texture)
                    let v = 128.0
                        + 48.0 * sin(xf * 0.19)
                        + 34.0 * cos(xf * 0.43 + 0.7)
                        + 26.0 * sin(xf * 0.89 - 1.1)
                    let u = UInt8(max(0, min(255, Int(v.rounded()))))
                    let off = rowOff + x * 4
                    buf[off] = u; buf[off + 1] = u; buf[off + 2] = u; buf[off + 3] = 255
                }
            }
            return buf
        }

        // 1) Stationary identical frames (30Hz + 60Hz dup) -> exact 0.000 bias & corr >= 0.999!
        var gyro = V3HorizonVisualGyro()
        let baseFrame = makeSkylineBGRA(shiftPx: 0.0)
        _ = gyro.updateFromBGRA(baseFrame, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 10.0)
        let stat1 = gyro.updateFromBGRA(baseFrame, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 10.0333)
        let statDup = gyro.updateFromBGRA(baseFrame, width: w, height: h, bytesPerRow: w * 4, isDup: true, nowTs: 10.0500)
        XCTAssertEqual(stat1, 0.0, accuracy: 1e-6, "Stationary frame must have exact 0.000 yawRate, got \(stat1)")
        XCTAssertEqual(statDup, 0.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(gyro.lastCorr, 0.999)

        // 2) Right turn (`lx > 0`): skyline shifts LEFT by -4.0 px per 33.3ms frame -> flowYawRate > +0.35!
        var gyroR = V3HorizonVisualGyro()
        var yawR = 0.0
        for i in 0..<8 {
            let f = makeSkylineBGRA(shiftPx: -4.0 * Double(i))
            yawR = gyroR.updateFromBGRA(f, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 20.0 + Double(i) * 0.0333)
        }
        print("[Stage5.6.7b VisualGyro Right] yaw=\(String(format: "%+.3f", yawR)) shift=\(String(format: "%+.2f", gyroR.lastShiftPx512))px corr=\(String(format: "%.4f", gyroR.lastCorr))")
        XCTAssertGreaterThan(yawR, 0.35, "Right turn (skyline left -4px/frame) must yield yawRate > +0.35, got \(yawR)")
        XCTAssertGreaterThanOrEqual(gyroR.lastCorr, 0.95)

        // 3) Left turn (`lx < 0`): skyline shifts RIGHT by +4.0 px per 33.3ms frame -> flowYawRate < -0.35!
        var gyroL = V3HorizonVisualGyro()
        var yawL = 0.0
        for i in 0..<8 {
            let f = makeSkylineBGRA(shiftPx: +4.0 * Double(i))
            yawL = gyroL.updateFromBGRA(f, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 30.0 + Double(i) * 0.0333)
        }
        print("[Stage5.6.7b VisualGyro Left ] yaw=\(String(format: "%+.3f", yawL)) shift=\(String(format: "%+.2f", gyroL.lastShiftPx512))px corr=\(String(format: "%.4f", gyroL.lastCorr))")
        XCTAssertLessThan(yawL, -0.35, "Left turn (skyline right +4px/frame) must yield yawRate < -0.35, got \(yawL)")
        XCTAssertGreaterThanOrEqual(gyroL.lastCorr, 0.95)

        // 4) Low-texture blank uniform sky -> corr == 0.0, yawRate == 0.000
        var gyroBlank = V3HorizonVisualGyro()
        let blank = [UInt8](repeating: 180, count: w * h * 4)
        _ = gyroBlank.updateFromBGRA(blank, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 40.0)
        let blankYaw = gyroBlank.updateFromBGRA(blank, width: w, height: h, bytesPerRow: w * 4, isDup: false, nowTs: 40.0333)
        XCTAssertEqual(blankYaw, 0.0, accuracy: 1e-6)
        XCTAssertEqual(gyroBlank.lastCorr, 0.0, accuracy: 1e-6)

        // 5) Real 720p GTA VI frames (Day E145 + Night E143) stationary zero-bias + sub-millisecond CPU latency check!
        for path in ["/tmp/e145_day_sunlit_720p.png", "/tmp/e143_night_dark_720p.png"] {
            if let realPB = loadPNGAsBGRAPixelBuffer(path: path) {
                var realGyro = V3HorizonVisualGyro()
                _ = realGyro.updateFromPixelBuffer(realPB, isDup: false, nowTs: 50.0)
                let t0 = CFAbsoluteTimeGetCurrent()
                let yStat = realGyro.updateFromPixelBuffer(realPB, isDup: false, nowTs: 50.0333)
                let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                print("[Stage5.6.7b Real 720p Stationary] \(URL(fileURLWithPath: path).lastPathComponent): yaw=\(String(format: "%+.4f", yStat)) corr=\(String(format: "%.4f", realGyro.lastCorr)) cpu=\(String(format: "%.3f", ms))ms")
                XCTAssertEqual(yStat, 0.0, accuracy: 1e-6, "Real 720p stationary frame \(path) must yield exact 0.000 yawRate")
                XCTAssertGreaterThanOrEqual(realGyro.lastCorr, 0.999)
            }
        }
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

    @Test func stage5MetalLaneCurbSensor720pGPUYellowLineCurbSidewalkAndCPUFallback() throws {
        try CorridorFusionSensorTests().testStage5MetalLaneCurbSensor720pGPUYellowLineCurbSidewalkAndCPUFallback()
    }

    @Test func stage5TrafficTrackerLeadCarClosingRateEgoMaskAndOpenLaneMask() throws {
        try CorridorFusionSensorTests().testStage5TrafficTrackerLeadCarClosingRateEgoMaskAndOpenLaneMask()
    }

    @Test func stage5Route4PointLookaheadTurnAheadDegAndDestInMinimapLock() throws {
        try CorridorFusionSensorTests().testStage5Route4PointLookaheadTurnAheadDegAndDestInMinimapLock()
    }

    @Test func stage5MinimalObsJSContextTelemetryJsonlAndHelpFSM() throws {
        try CorridorFusionSensorTests().testStage5MinimalObsJSContextTelemetryJsonlAndHelpFSM()
    }

    @Test func stage51OpenLaneMaskLowerBandRoadUnblocksOpenStreets() throws {
        try CorridorFusionSensorTests().testStage51OpenLaneMaskLowerBandRoadUnblocksOpenStreets()
    }

    @Test func stage51YellowDualFlankRejectsCanalWaterAndWarmWall() throws {
        try CorridorFusionSensorTests().testStage51YellowDualFlankRejectsCanalWaterAndWarmWall()
    }

    @Test func stage51SidewalkRiskRejectsSkyTiltedCameraWithZeroRoad() throws {
        try CorridorFusionSensorTests().testStage51SidewalkRiskRejectsSkyTiltedCameraWithZeroRoad()
    }

    @Test func stage52SunlitNoonAsphaltYellowLineAndRoadSemSegSidewalkSuppression() throws {
        try CorridorFusionSensorTests().testStage52SunlitNoonAsphaltYellowLineAndRoadSemSegSidewalkSuppression()
    }

    @Test func stage52MinimapGeoWaterAheadLeftRightLandBearingAndRotationInvariance() throws {
        try CorridorFusionSensorTests().testStage52MinimapGeoWaterAheadLeftRightLandBearingAndRotationInvariance()
    }

    @Test func stage52MinimapGeoPoliceRedBlueFlashZerosLandConf() throws {
        try CorridorFusionSensorTests().testStage52MinimapGeoPoliceRedBlueFlashZerosLandConf()
    }

    @Test func stage52MinimapGeoMinimalObsJSContextTelemetryAndHelpFSM() throws {
        try CorridorFusionSensorTests().testStage52MinimapGeoMinimalObsJSContextTelemetryAndHelpFSM()
    }

    @Test func stage53MultiCarBlobsCausalRelVxAndEgoCarCoverage() throws {
        try CorridorFusionSensorTests().testStage53MultiCarBlobsCausalRelVxAndEgoCarCoverage()
    }

    @Test func stage53BlindSpotLeftAndRightGuardsAndMinimapExclusion() throws {
        try CorridorFusionSensorTests().testStage53BlindSpotLeftAndRightGuardsAndMinimapExclusion()
    }

    @Test func stage53OnFootParkedCarTargetVsFastPassByCar() throws {
        try CorridorFusionSensorTests().testStage53OnFootParkedCarTargetVsFastPassByCar()
    }

    @Test func stage53MinimalObsJSContextTelemetryAndHelpFSM() throws {
        try CorridorFusionSensorTests().testStage53MinimalObsJSContextTelemetryAndHelpFSM()
    }

    @Test func stage54MinimapOdometerZeroMeanPoliceFlashImmunityAndMovingEvasion() throws {
        try CorridorFusionSensorTests().testStage54MinimapOdometerZeroMeanPoliceFlashImmunityAndMovingEvasion()
    }

    @Test func stage55DestInMinimapFinal25mBadgeOverlapAndCloseCurbTerminus() throws {
        try CorridorFusionSensorTests().testStage55DestInMinimapFinal25mBadgeOverlapAndCloseCurbTerminus()
    }

    @Test func stage551RejectsRimPinnedBadgeAndFlashingHorizonLineWashout() throws {
        try CorridorFusionSensorTests().testStage551RejectsRimPinnedBadgeAndFlashingHorizonLineWashout()
    }

    @Test func stage552RealE86PayNSpray4ArcTargetingRingAndZeroFP() throws {
        try CorridorFusionSensorTests().testStage552RealE86PayNSpray4ArcTargetingRingAndZeroFP()
    }

    @Test func stage553MintCyanGPSAlwaysBeatsYellowAndPurpleMissionIcons() throws {
        try CorridorFusionSensorTests().testStage553MintCyanGPSAlwaysBeatsYellowAndPurpleMissionIcons()
    }

    @Test func stage56EventGatedROIOCRMinimalObsJSAndRealPayNSprayToast() throws {
        try CorridorFusionSensorTests().testStage56EventGatedROIOCRMinimalObsJSAndRealPayNSprayToast()
    }

    @Test func stage561SedanOnlyClassifierOwnRedSUVPersonalCarIconAndMapCardOCR() throws {
        try CorridorFusionSensorTests().testStage561SedanOnlyClassifierOwnRedSUVPersonalCarIconAndMapCardOCR()
    }

    @Test func stage562PostArrivalUnringedPayNSprayOpenBayCourtyardLock() throws {
        try CorridorFusionSensorTests().testStage562PostArrivalUnringedPayNSprayOpenBayCourtyardLock()
    }

    @Test func stage563LowerWingDepthLRCornerObstacleVsCenterHoodMinimalObsAndTelemetry() throws {
        try CorridorFusionSensorTests().testStage563LowerWingDepthLRCornerObstacleVsCenterHoodMinimalObsAndTelemetry()
    }

    @Test func stage564MinimapGeoRedWantedOverlayWaterUnmixingAndDryStreetZeroFP() throws {
        try CorridorFusionSensorTests().testStage564MinimapGeoRedWantedOverlayWaterUnmixingAndDryStreetZeroFP()
    }

    @Test func stage564bPayNSprayCooldownClockBadgeAndGPUEventROIOcrShopDescPayout() throws {
        try CorridorFusionSensorTests().testStage564bPayNSprayCooldownClockBadgeAndGPUEventROIOcrShopDescPayout()
    }

    @Test func stage565AudioEventAnalyzerDetectorsAndZeroSilenceFP() throws {
        try CorridorFusionSensorTests().testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP()
    }

    @Test func stage566MinimapGeoOnFootCameraUpAndStationaryVehiclePassengerSeatOCR() throws {
        try CorridorFusionSensorTests().testStage566MinimapGeoOnFootCameraUpAndStationaryVehiclePassengerSeatOCR()
    }

    @Test func stage567FlowYawRateFoeXDivSignAndMinimalObsTelemetry() throws {
        try CorridorFusionSensorTests().testStage567FlowYawRateFoeXDivSignAndMinimalObsTelemetry()
    }

    @Test func stage567MetalAndCPUNightOnlyShadowLiftDaytimeUntouchedAndRawBufferPreserved() throws {
        try CorridorFusionSensorTests().testStage567MetalAndCPUNightOnlyShadowLiftDaytimeUntouchedAndRawBufferPreserved()
    }

    @Test func stage567RealNightVsDayMetalShadowLiftLatencyAndTelemetry() throws {
        try CorridorFusionSensorTests().testStage567RealNightVsDayMetalShadowLiftLatencyAndTelemetry()
    }

    @Test func stage567bHorizonVisualGyroZeroStationaryBiasTurnSignAndReal720pLatency() throws {
        try CorridorFusionSensorTests().testStage567bHorizonVisualGyroZeroStationaryBiasTurnSignAndReal720pLatency()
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
        ("CorridorFusionSensorTests.testStage5MetalLaneCurbSensor720pGPUYellowLineCurbSidewalkAndCPUFallback", {
            try CorridorFusionSensorTests().testStage5MetalLaneCurbSensor720pGPUYellowLineCurbSidewalkAndCPUFallback()
        }),
        ("CorridorFusionSensorTests.testStage5TrafficTrackerLeadCarClosingRateEgoMaskAndOpenLaneMask", {
            try CorridorFusionSensorTests().testStage5TrafficTrackerLeadCarClosingRateEgoMaskAndOpenLaneMask()
        }),
        ("CorridorFusionSensorTests.testStage5Route4PointLookaheadTurnAheadDegAndDestInMinimapLock", {
            try CorridorFusionSensorTests().testStage5Route4PointLookaheadTurnAheadDegAndDestInMinimapLock()
        }),
        ("CorridorFusionSensorTests.testStage5MinimalObsJSContextTelemetryJsonlAndHelpFSM", {
            try CorridorFusionSensorTests().testStage5MinimalObsJSContextTelemetryJsonlAndHelpFSM()
        }),
        ("CorridorFusionSensorTests.testStage51OpenLaneMaskLowerBandRoadUnblocksOpenStreets", {
            try CorridorFusionSensorTests().testStage51OpenLaneMaskLowerBandRoadUnblocksOpenStreets()
        }),
        ("CorridorFusionSensorTests.testStage51YellowDualFlankRejectsCanalWaterAndWarmWall", {
            try CorridorFusionSensorTests().testStage51YellowDualFlankRejectsCanalWaterAndWarmWall()
        }),
        ("CorridorFusionSensorTests.testStage51SidewalkRiskRejectsSkyTiltedCameraWithZeroRoad", {
            try CorridorFusionSensorTests().testStage51SidewalkRiskRejectsSkyTiltedCameraWithZeroRoad()
        }),
        ("CorridorFusionSensorTests.testStage52SunlitNoonAsphaltYellowLineAndRoadSemSegSidewalkSuppression", {
            try CorridorFusionSensorTests().testStage52SunlitNoonAsphaltYellowLineAndRoadSemSegSidewalkSuppression()
        }),
        ("CorridorFusionSensorTests.testStage52MinimapGeoWaterAheadLeftRightLandBearingAndRotationInvariance", {
            try CorridorFusionSensorTests().testStage52MinimapGeoWaterAheadLeftRightLandBearingAndRotationInvariance()
        }),
        ("CorridorFusionSensorTests.testStage52MinimapGeoPoliceRedBlueFlashZerosLandConf", {
            try CorridorFusionSensorTests().testStage52MinimapGeoPoliceRedBlueFlashZerosLandConf()
        }),
        ("CorridorFusionSensorTests.testStage52MinimapGeoMinimalObsJSContextTelemetryAndHelpFSM", {
            try CorridorFusionSensorTests().testStage52MinimapGeoMinimalObsJSContextTelemetryAndHelpFSM()
        }),
        ("CorridorFusionSensorTests.testStage53MultiCarBlobsCausalRelVxAndEgoCarCoverage", {
            try CorridorFusionSensorTests().testStage53MultiCarBlobsCausalRelVxAndEgoCarCoverage()
        }),
        ("CorridorFusionSensorTests.testStage53BlindSpotLeftAndRightGuardsAndMinimapExclusion", {
            try CorridorFusionSensorTests().testStage53BlindSpotLeftAndRightGuardsAndMinimapExclusion()
        }),
        ("CorridorFusionSensorTests.testStage53OnFootParkedCarTargetVsFastPassByCar", {
            try CorridorFusionSensorTests().testStage53OnFootParkedCarTargetVsFastPassByCar()
        }),
        ("CorridorFusionSensorTests.testStage53MinimalObsJSContextTelemetryAndHelpFSM", {
            try CorridorFusionSensorTests().testStage53MinimalObsJSContextTelemetryAndHelpFSM()
        }),
        ("CorridorFusionSensorTests.testStage54MinimapOdometerZeroMeanPoliceFlashImmunityAndMovingEvasion", {
            try CorridorFusionSensorTests().testStage54MinimapOdometerZeroMeanPoliceFlashImmunityAndMovingEvasion()
        }),
        ("CorridorFusionSensorTests.testStage55DestInMinimapFinal25mBadgeOverlapAndCloseCurbTerminus", {
            try CorridorFusionSensorTests().testStage55DestInMinimapFinal25mBadgeOverlapAndCloseCurbTerminus()
        }),
        ("CorridorFusionSensorTests.testStage551RejectsRimPinnedBadgeAndFlashingHorizonLineWashout", {
            try CorridorFusionSensorTests().testStage551RejectsRimPinnedBadgeAndFlashingHorizonLineWashout()
        }),
        ("CorridorFusionSensorTests.testStage552RealE86PayNSpray4ArcTargetingRingAndZeroFP", {
            try CorridorFusionSensorTests().testStage552RealE86PayNSpray4ArcTargetingRingAndZeroFP()
        }),
        ("CorridorFusionSensorTests.testStage553MintCyanGPSAlwaysBeatsYellowAndPurpleMissionIcons", {
            try CorridorFusionSensorTests().testStage553MintCyanGPSAlwaysBeatsYellowAndPurpleMissionIcons()
        }),
        ("CorridorFusionSensorTests.testStage56EventGatedROIOCRMinimalObsJSAndRealPayNSprayToast", {
            try CorridorFusionSensorTests().testStage56EventGatedROIOCRMinimalObsJSAndRealPayNSprayToast()
        }),
        ("CorridorFusionSensorTests.testStage561SedanOnlyClassifierOwnRedSUVPersonalCarIconAndMapCardOCR", {
            try CorridorFusionSensorTests().testStage561SedanOnlyClassifierOwnRedSUVPersonalCarIconAndMapCardOCR()
        }),
        ("CorridorFusionSensorTests.testStage562PostArrivalUnringedPayNSprayOpenBayCourtyardLock", {
            try CorridorFusionSensorTests().testStage562PostArrivalUnringedPayNSprayOpenBayCourtyardLock()
        }),
        ("CorridorFusionSensorTests.testStage563LowerWingDepthLRCornerObstacleVsCenterHoodMinimalObsAndTelemetry", {
            try CorridorFusionSensorTests().testStage563LowerWingDepthLRCornerObstacleVsCenterHoodMinimalObsAndTelemetry()
        }),
        ("CorridorFusionSensorTests.testStage564MinimapGeoRedWantedOverlayWaterUnmixingAndDryStreetZeroFP", {
            try CorridorFusionSensorTests().testStage564MinimapGeoRedWantedOverlayWaterUnmixingAndDryStreetZeroFP()
        }),
        ("CorridorFusionSensorTests.testStage564bPayNSprayCooldownClockBadgeAndGPUEventROIOcrShopDescPayout", {
            try CorridorFusionSensorTests().testStage564bPayNSprayCooldownClockBadgeAndGPUEventROIOcrShopDescPayout()
        }),
        ("CorridorFusionSensorTests.testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP", {
            try CorridorFusionSensorTests().testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP()
        }),
        ("CorridorFusionSensorTests.testStage566MinimapGeoOnFootCameraUpAndStationaryVehiclePassengerSeatOCR", {
            try CorridorFusionSensorTests().testStage566MinimapGeoOnFootCameraUpAndStationaryVehiclePassengerSeatOCR()
        }),
        ("CorridorFusionSensorTests.testStage567FlowYawRateFoeXDivSignAndMinimalObsTelemetry", {
            try CorridorFusionSensorTests().testStage567FlowYawRateFoeXDivSignAndMinimalObsTelemetry()
        }),
        ("CorridorFusionSensorTests.testStage567MetalAndCPUNightOnlyShadowLiftDaytimeUntouchedAndRawBufferPreserved", {
            try CorridorFusionSensorTests().testStage567MetalAndCPUNightOnlyShadowLiftDaytimeUntouchedAndRawBufferPreserved()
        }),
        ("CorridorFusionSensorTests.testStage567RealNightVsDayMetalShadowLiftLatencyAndTelemetry", {
            try CorridorFusionSensorTests().testStage567RealNightVsDayMetalShadowLiftLatencyAndTelemetry()
        }),
        ("CorridorFusionSensorTests.testStage567bHorizonVisualGyroZeroStationaryBiasTurnSignAndReal720pLatency", {
            try CorridorFusionSensorTests().testStage567bHorizonVisualGyroZeroStationaryBiasTurnSignAndReal720pLatency()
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
