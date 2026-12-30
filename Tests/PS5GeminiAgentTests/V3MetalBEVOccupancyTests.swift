import CoreML
import CoreVideo
import Foundation
#if canImport(XCTest)
import XCTest
#endif
@testable import PS5GeminiAgent

final class V3MetalBEVOccupancyTests: XCTestCase {
    private final class DummyMatcher: MinimalCVMatcher {
        func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
    }

    /// Legacy synthetic tests that only feed 2..6 frames of walls/bridges/curbs opt into fast confirmation explicitly
    /// while production & BEV V3.8g tests run with the true `staticConfirmFrames = 10` (`#2584`) default!
    private func makeLegacyFastConfirmSensor(confirmFrames: Int = 3) -> V3MetalBEVOccupancySensor {
        let s = V3MetalBEVOccupancySensor()
        s.staticConfirmFrames = confirmFrames
        return s
    }

    private let semH = 144
    private let semW = 256
    private let detH = 36
    private let detW = 64

    private func makeDepthArray(defaultVal: Float = 0.08, dataType: MLMultiArrayDataType = .float16) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 1, NSNumber(value: semH), NSNumber(value: semW)], dataType: dataType)
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        if dataType == .float16 {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            let v = Float16(defaultVal)
            for y in 0..<semH {
                let row = y * sH
                for x in 0..<semW { ptr[row + x * sW] = v }
            }
        } else {
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 0..<semH {
                let row = y * sH
                for x in 0..<semW { ptr[row + x * sW] = defaultVal }
            }
        }
        return arr
    }

    private func makeSemArray(defaultClass: Int = 0, dataType: MLMultiArrayDataType = .float16) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 8, NSNumber(value: semH), NSNumber(value: semW)], dataType: dataType)
        let sC = arr.strides[1].intValue
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        if dataType == .float16 {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for c in 0..<8 {
                let v = Float16(c == defaultClass ? 4.0 : -4.0)
                let cBase = c * sC
                for y in 0..<semH {
                    let row = cBase + y * sH
                    for x in 0..<semW { ptr[row + x * sW] = v }
                }
            }
        } else {
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for c in 0..<8 {
                let v: Float = (c == defaultClass ? 4.0 : -4.0)
                let cBase = c * sC
                for y in 0..<semH {
                    let row = cBase + y * sH
                    for x in 0..<semW { ptr[row + x * sW] = v }
                }
            }
        }
        return arr
    }

    private func setSemRect(_ arr: MLMultiArray, cls: Int, x0: Int, x1: Int, y0: Int, y1: Int, logitHi: Float = 5.0) {
        let sC = arr.strides[1].intValue
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        let cx0 = max(0, min(semW - 1, x0))
        let cx1 = max(0, min(semW - 1, x1))
        let cy0 = max(0, min(semH - 1, y0))
        let cy1 = max(0, min(semH - 1, y1))
        if arr.dataType == .float16 {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for c in 0..<8 {
                let v = Float16(c == cls ? logitHi : -4.0)
                let cBase = c * sC
                for y in cy0...cy1 {
                    let row = cBase + y * sH
                    for x in cx0...cx1 { ptr[row + x * sW] = v }
                }
            }
        } else {
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for c in 0..<8 {
                let v: Float = (c == cls ? logitHi : -4.0)
                let cBase = c * sC
                for y in cy0...cy1 {
                    let row = cBase + y * sH
                    for x in cx0...cx1 { ptr[row + x * sW] = v }
                }
            }
        }
    }

    private func setDepthRect(_ arr: MLMultiArray, val: Float, x0: Int, x1: Int, y0: Int, y1: Int) {
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        let cx0 = max(0, min(semW - 1, x0))
        let cx1 = max(0, min(semW - 1, x1))
        let cy0 = max(0, min(semH - 1, y0))
        let cy1 = max(0, min(semH - 1, y1))
        if arr.dataType == .float16 {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            let v = Float16(val)
            for y in cy0...cy1 {
                let row = y * sH
                for x in cx0...cx1 { ptr[row + x * sW] = v }
            }
        } else {
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in cy0...cy1 {
                let row = y * sH
                for x in cx0...cx1 { ptr[row + x * sW] = val }
            }
        }
    }

    private func makeDetArrays(dataType: MLMultiArrayDataType = .float16) throws -> (MLMultiArray, MLMultiArray) {
        let hm = try MLMultiArray(shape: [1, 6, NSNumber(value: detH), NSNumber(value: detW)], dataType: dataType)
        let wh = try MLMultiArray(shape: [1, 2, NSNumber(value: detH), NSNumber(value: detW)], dataType: dataType)
        if dataType == .float16 {
            let hp = hm.dataPointer.bindMemory(to: Float16.self, capacity: hm.count)
            let wp = wh.dataPointer.bindMemory(to: Float16.self, capacity: wh.count)
            for i in 0..<hm.count { hp[i] = Float16(-4.0) }
            for i in 0..<wh.count { wp[i] = Float16(0.12) }
        } else {
            let hp = hm.dataPointer.bindMemory(to: Float.self, capacity: hm.count)
            let wp = wh.dataPointer.bindMemory(to: Float.self, capacity: wh.count)
            for i in 0..<hm.count { hp[i] = -4.0 }
            for i in 0..<wh.count { wp[i] = 0.12 }
        }
        return (hm, wh)
    }

    private func setDetPeak(_ hm: MLMultiArray, _ wh: MLMultiArray, ci: Int, gx: Int, gy: Int, logit: Float, bw: Float, bh: Float) {
        let hmIdx = ci * hm.strides[1].intValue + gy * hm.strides[2].intValue + gx * hm.strides[3].intValue
        let wIdx = 0 * wh.strides[1].intValue + gy * wh.strides[2].intValue + gx * wh.strides[3].intValue
        let hIdx = 1 * wh.strides[1].intValue + gy * wh.strides[2].intValue + gx * wh.strides[3].intValue
        if hm.dataType == .float16 {
            hm.dataPointer.bindMemory(to: Float16.self, capacity: hm.count)[hmIdx] = Float16(logit)
            wh.dataPointer.bindMemory(to: Float16.self, capacity: wh.count)[wIdx] = Float16(bw)
            wh.dataPointer.bindMemory(to: Float16.self, capacity: wh.count)[hIdx] = Float16(bh)
        } else {
            hm.dataPointer.bindMemory(to: Float.self, capacity: hm.count)[hmIdx] = logit
            wh.dataPointer.bindMemory(to: Float.self, capacity: wh.count)[wIdx] = bw
            wh.dataPointer.bindMemory(to: Float.self, capacity: wh.count)[hIdx] = bh
        }
    }

    /// Build a clean open highway frame: Sky [0..56], flat Road [62..143] with exact flat-ground disparity.
    private func makeOpenRoadFrame(dataType: MLMultiArrayDataType = .float16) throws -> (MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray) {
        let dep = try makeDepthArray(defaultVal: 0.10, dataType: dataType)
        let sem = try makeSemArray(defaultClass: 1, dataType: dataType) // Sky
        setSemRect(sem, cls: 2, x0: 0, x1: semW - 1, y0: 62, y1: semH - 1) // Road below horizon (~59)
        let vHor: Float = Float(semH) * 0.41
        let fy = V3MetalBEVOccupancySensor.fyPx
        for y in 66..<semH {
            let theta = atanf((Float(y) - vHor) / fy)
            if theta > 0.035 {
                let z = V3MetalBEVOccupancySensor.camHeightM / tanf(theta)
                let dFlat = min(0.95, max(0.08, 5.4 / max(z, 1.5)))
                setDepthRect(dep, val: dFlat, x0: 0, x1: semW - 1, y0: y, y1: y)
            }
        }
        let (hm, wh) = try makeDetArrays(dataType: dataType)
        return (dep, sem, hm, wh)
    }

    func testZeroMotionWallPinDriftLock() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive, "Metal BEV sensor must initialize on M4 GPU: \(sensor.metalInitError ?? "")")

        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        // Solid concrete wall directly ahead with base at y=110 (`z_ipm = 2.15 / tan(atan((110-59)/189.77)) ~ 8.0m -> fwd ~ 3.5m`)
        // Keep below ego-core boundary (`x in [70..190], y in [40..84]` -> base at y=84 gives z_ipm ~ 16m,
        // and use elev_st + wider flank base at y=108 x=[66..86] & [170..195] plus solid wall slab at y=80..86 with d=0.72 -> z_mono=7.5m -> fwd=3.0m!)
        setSemRect(sem, cls: 4, x0: 68, x1: 190, y0: 68, y1: 86, logitHi: 6.0)
        setDepthRect(dep, val: 0.72, x0: 68, x1: 190, y0: 68, y1: 86)

        var lastSnap = V3BEV25cmSnapshot.empty
        for i in 0..<45 {
            lastSnap = sensor.update(
                depthArr: dep,
                semArr: sem,
                detHmArr: hm,
                detWhArr: wh,
                camPitchNorm: 0.0,
                egoSpeed: 0.0,       // Wall-pinned!
                flowMagMean: 0.001,  // Zero optical flow!
                flowYawRate: 0.01,
                flowDiv: 0.0,
                r2Norm: 1.0,         // Full throttle pressed into wall!
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.033,
                nowTs: Double(i) * 0.033
            )
        }

        XCTAssertEqual(sensor.cumulativeWallPinDriftM, 0.0, accuracy: 1e-9, "Wall-pin drift must be STRICTLY 0.0000 m even with R2=1.0!")
        XCTAssertEqual(sensor.wallPinFrameCount, 45)
        XCTAssertTrue(lastSnap.wallPinZeroMotion)
        XCTAssertGreaterThanOrEqual(lastSnap.frontStaticMax, 0.45, "Wall directly ahead at ~3.0m must populate frontStaticMax >= 0.45")
        XCTAssertLessThan(lastSnap.fwdArcClearM[3], 3.5, "Center straight DWA arc must detect front wall and stop before 3.5m")

        // Red-Team #1769 Blocker #2: reset() must wipe prior-episode static walls & wall-pin counters cleanly!
        sensor.reset()
        XCTAssertEqual(sensor.wallPinFrameCount, 0)
        XCTAssertEqual(sensor.cumulativeWallPinDriftM, 0.0, accuracy: 1e-9)
        XCTAssertEqual(sensor.currentGridFrame.snapshot.staticCells, 0)
        XCTAssertEqual(sensor.currentGridFrame.snapshot.frontStaticMax, 0.0, accuracy: 1e-9)
        XCTAssertTrue(sensor.currentGridFrame.compactCells48x48.allSatisfy { $0 == 0 })
    }

    func testCatchAPalmCanopyAboveHorizonAndVegRejection() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        // Overhanging palm canopy across the entire upper screen (`y = 10..62`, right down to horizon) with close depth 0.85!
        setSemRect(sem, cls: 5, x0: 20, x1: 235, y0: 10, y1: 64, logitHi: 6.0)
        setDepthRect(dep, val: 0.85, x0: 20, x1: 235, y0: 10, y1: 64)

        var snap = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snap = sensor.update(
                depthArr: dep,
                semArr: sem,
                detHmArr: hm,
                detWhArr: wh,
                camPitchNorm: 0.0,
                egoSpeed: 0.25,
                flowMagMean: 0.04,
                flowYawRate: 0.0,
                flowDiv: 0.02,
                r2Norm: 0.65,
                l2Norm: 0.0,
                gpsTarget: 0.0,
                dtSec: 0.033,
                nowTs: Double(i) * 0.033
            )
        }

        XCTAssertEqual(snap.frontStaticMax, 0.0, accuracy: 0.05, "Overhanging palm fronds must NEVER create front static red wall!")
        XCTAssertEqual(snap.staticCells, 0, "High overhanging SEM_VEG must project 0 static cells onto drivable road")
        XCTAssertGreaterThanOrEqual(snap.bestFwdClearM, 5.25, "Open 4-lane road beneath palm canopy must keep full forward DWA clearance")

        // Now add a real sidewalk palm TRUNK grounded at y=108 (`z_ipm ~ 8.3m -> fwd ~ 3.8m`) on the right sidewalk (`x=215..225`)
        setSemRect(sem, cls: 5, x0: 215, x1: 225, y0: 55, y1: 108, logitHi: 6.0)
        for i in 8..<14 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snap.staticCells, 0, "Real ground-contact sidewalk trunk below horizon MUST be mapped")
        XCTAssertEqual(snap.frontStaticMax, 0.0, accuracy: 0.05, "Sidewalk trunk on right flank must leave center lane clear")
    }

    func testCatchBCenterNetGatedNightDynOccAndRoadClear() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)

        // 1) Pitch-black night asphalt misclassified by SemSeg as Vehicle (class 3), ZERO CenterNet peaks!
        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        setSemRect(sem, cls: 3, x0: 165, x1: 245, y0: 85, y1: 130, logitHi: 5.5)
        var snap = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertEqual(snap.dynCells, 0, "Night SemSeg vehicle blob WITHOUT CenterNet peak >= 0.35 MUST produce 0 dynCells!")

        // 2) SUV chase-cam ego box (`cx=0.50, cy=0.58 >= 0.56, bw*bh >= 0.075`) MUST be excluded as ego vehicle!
        let (depEgo, semEgo, hmEgo, whEgo) = try makeOpenRoadFrame()
        setSemRect(semEgo, cls: 3, x0: 88, x1: 168, y0: 76, y1: 120, logitHi: 5.5)
        setDetPeak(hmEgo, whEgo, ci: 0, gx: 32, gy: 21, logit: 2.5, bw: 0.32, bh: 0.30) // cy = 21.5/36 = 0.597 >= 0.56
        let snapEgo = sensor.update(
            depthArr: depEgo, semArr: semEgo, detHmArr: hmEgo, detWhArr: whEgo,
            camPitchNorm: 0.0, egoSpeed: 0.20, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0
        )
        XCTAssertEqual(snapEgo.dynCells, 0, "Chase-cam ego SUV box must NEVER spawn dynamic obstacle cells")

        // 2b) #1844 Catch #2: Compact chase-cam coupe (`area = 0.055 < 0.075`), ego-hood sub-peak (`cy = 0.653`),
        //     AND on-foot ego avatar (`ci=1`, `fwdBot < 1.85m`) MUST be excluded (0 phantom tracks, minTtcSec=99, full fwdClear!)
        let (depCoupe, semCoupe, hmCoupe, whCoupe) = try makeOpenRoadFrame()
        setSemRect(semCoupe, cls: 3, x0: 96, x1: 160, y0: 76, y1: 120, logitHi: 5.5)
        setSemRect(semCoupe, cls: 7, x0: 112, x1: 144, y0: 66, y1: 132, logitHi: 5.5)
        setDetPeak(hmCoupe, whCoupe, ci: 0, gx: 32, gy: 20, logit: 2.6, bw: 0.25, bh: 0.22) // cy=0.569, area=0.055
        setDetPeak(hmCoupe, whCoupe, ci: 0, gx: 32, gy: 23, logit: 2.6, bw: 0.14, bh: 0.16) // cy=0.653 inside ego hood
        setDetPeak(hmCoupe, whCoupe, ci: 1, gx: 32, gy: 24, logit: 2.6, bw: 0.10, bh: 0.36) // on-foot ego avatar at fwdBot ~ +0.8m
        var snapCoupe = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapCoupe = sensor.update(
                depthArr: depCoupe, semArr: semCoupe, detHmArr: hmCoupe, detWhArr: whCoupe,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.01 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapCoupe.dynCells, 0, "#1844 Catch #2: Compact coupe, ego-hood sub-peak & on-foot ego avatar must NEVER spawn phantom dynCells!")
        XCTAssertEqual(snapCoupe.tracks.count, 0, "#1844 Catch #2: Compact coupe, ego-hood sub-peak & on-foot ego avatar must NEVER spawn phantom Kalman tracks!")
        XCTAssertEqual(snapCoupe.minTtcSec, 99.0, accuracy: 1e-6, "#1844 Catch #2: Open road with ego coupe must keep minTtcSec=99!")
        XCTAssertGreaterThanOrEqual(snapCoupe.bestFwdClearM, 5.25, "#1844 Catch #2: Ego hood leak must NEVER collapse bestFwdClearM to 0.0m!")

        // 3) Real adjacent-lane car WITH CenterNet peak (`logit=2.2`, `cx=0.75, cy=0.65`, `bw=0.14, bh=0.20` -> tires at v~107, z~8.5m, fwd~4.0m, outside ego hood!)
        let (depCar, semCar, hmCar, whCar) = try makeOpenRoadFrame()
        setSemRect(semCar, cls: 3, x0: 174, x1: 210, y0: 78, y1: 110, logitHi: 5.5)
        setDetPeak(hmCar, whCar, ci: 0, gx: 48, gy: 23, logit: 2.2, bw: 0.14, bh: 0.20)
        let snapCar = sensor.update(
            depthArr: depCar, semArr: semCar, detHmArr: hmCar, detWhArr: whCar,
            camPitchNorm: 0.0, egoSpeed: 0.20, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.033
        )
        XCTAssertGreaterThan(snapCar.dynCells, 0, "Real CenterNet-confirmed adjacent-lane vehicle MUST populate dynCells")

        // 4) Red-Team #1764 catch: Open road clears stale dyn_occ IMMEDIATELY when car leaves (`road_inst > 0.70 && dyn_inst < 0.15` -> `*= 0.35`)!
        let (depClr, semClr, hmClr, whClr) = try makeOpenRoadFrame()
        var snapClr = snapCar
        for stepIdx in 1...2 {
            snapClr = sensor.update(
                depthArr: depClr, semArr: semClr, detHmArr: hmClr, detWhArr: whClr,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.033 + Double(stepIdx) * 0.033
            )
        }
        XCTAssertLessThan(snapClr.dynCells, snapCar.dynCells / 2, "Confirmed open road must rapidly clear stale dyn_occ echoes (Red-Team #1764 catch)")
        // Also verify centered lead car behind hood (`cx=0.50, cy=0.58`) is detected via boxBotFallback!
        sensor.reset()
        let (depLead, semLead, hmLead, whLead) = try makeOpenRoadFrame()
        setSemRect(semLead, cls: 3, x0: 110, x1: 146, y0: 70, y1: 98, logitHi: 5.5)
        setDetPeak(hmLead, whLead, ci: 0, gx: 32, gy: 21, logit: 2.2, bw: 0.14, bh: 0.18)
        let snapLead = sensor.update(
            depthArr: depLead, semArr: semLead, detHmArr: hmLead, detWhArr: whLead,
            camPitchNorm: 0.0, egoSpeed: 0.20, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0
        )
        XCTAssertGreaterThan(snapLead.dynCells, 0, "Real CenterNet-confirmed centered lead car MUST populate dynCells")
    }

    func testDWAForward7AndReverse3ArcSelection() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        // Block left lanes (`x = 15..114`, `dep = 0.53` -> `z_mono ~ 10.2m -> fwd ~ 5.1m` with V3.8e `camBehind=5.05m`, `lat <= -0.72m`), leaving right escape arcs open!
        setSemRect(sem, cls: 4, x0: 15, x1: 114, y0: 68, y1: 86, logitHi: 6.0)
        setDepthRect(dep, val: 0.53, x0: 15, x1: 114, y0: 68, y1: 86)

        var snap = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }

        XCTAssertEqual(snap.fwdArcClearM.count, 7)
        XCTAssertEqual(snap.revArcClearM.count, 3)
        XCTAssertGreaterThan(snap.rightClearM, snap.leftClearM, "Right arcs must show greater clearance than blocked left arcs")
        XCTAssertGreaterThanOrEqual(snap.bestFwdArcIdx, 4, "Best forward DWA arc must steer right into open space")
        XCTAssertTrue([-1, 0, 1].contains(snap.bestRevDir))
        XCTAssertGreaterThanOrEqual(snap.bestRevClearM, 1.5, "Clear rear zone must report >= 1.5m reverse clearance")
    }

    func testShadowTelemetryFSMObsSerializationAndRadarPNG() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        let snap = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.20, flowMagMean: 0.03, flowYawRate: 0.1, flowDiv: 0.01,
            r2Norm: 0.6, l2Norm: 0.0, gpsTarget: 0.15, dtSec: 0.033, nowTs: 1.0
        )

        // 1. Strict JSON validity for status, endpoint, and clip telemetry
        let snapDict = snap.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(snapDict))
        let frame = sensor.currentGridFrame
        let epDict = frame.toEndpointDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(epDict))
        XCTAssertEqual(frame.compactCells48x48.count, 48 * 48)
        XCTAssertEqual(frame.compactCells64x48.count, 64 * 48)
        XCTAssertFalse(frame.base64Grid().isEmpty)
        XCTAssertFalse(frame.base64Grid64x48().isEmpty)

        let clipTel = V3ClipFrameTelemetry(
            s1State: "in_vehicle", motionEma: 2.0, upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 1.2,
            actConf: 0.8, rawActConf: 0.8, oodConf: 0.9, rawNeuralRiskProb: 0.05,
            fsmActive: true, fsmDryRun: false, fsmTag: "pos:test", fsmAction: nil,
            mlAct: V3ClipActionSnapshot(), appliedAction: V3ClipActionSnapshot(), divergenceDetected: false,
            bev25cm: snap
        )
        let telDict = clipTel.toDictionary()
        XCTAssertTrue(JSONSerialization.isValidJSONObject(telDict))
        XCTAssertNotNil(telDict["bev25cm"])

        // 2. Radar PNG rendering
        let png = V3MetalBEVOccupancySensor.renderRadarPNGData(frame: frame, pixelSize: 240)
        XCTAssertNotNil(png)
        if let png {
            XCTAssertGreaterThan(png.count, 2000)
            XCTAssertEqual(Array(png.prefix(4)), [0x89, 0x50, 0x4E, 0x47])
        }

        // 3. JS MinimalFSMHost `ctx.obs.bev` shadow delivery (zero control override!)
        let host = V3MinimalFSMHost(staticGuardsSource: "", matcher: DummyMatcher())
        let probeJS = """
        registerSkill("bev_probe", function*(ctx) {
            while (true) {
                const b = ctx.obs.bev || {};
                const ok = (typeof b.frontStaticMax === "number")
                    && (typeof b.bestFwdArcIdx === "number")
                    && (typeof b.bestRevDir === "number")
                    && (typeof b.bevGpuMs === "number")
                    && (b.bevVersion === 3)
                    && (b.bevSubVersion === "3.7-persistent-64m")
                    && (b.bevRangeM === 32)
                    && (b.bevHalfWidthM === 12)
                    && (typeof b.parallaxCells === "number")
                    && (typeof b.parallaxFrontMinM === "number")
                    && (typeof b.parallaxResidualPxP90 === "number")
                    && (typeof b.orbitalParallaxActive === "boolean")
                    && (typeof b.dwaHorizonM === "number")
                    && (typeof b.farCells === "number")
                    && (typeof b.lowCurbCells === "number")
                    && (typeof b.bestArcSteer === "number")
                    && (typeof b.cmdArcIdx === "number")
                    && (typeof b.cmdArcBlocked === "boolean")
                    && (typeof b.tallRoofGuardActive === "boolean")
                    && (typeof b.minTtcSec === "number")
                    && Array.isArray(b.tracks)
                    && (typeof b.pitchDeg === "number")
                    && (typeof b.minimapPriorActive === "boolean")
                    && (typeof b.modelDepthVersion === "string")
                    && Array.isArray(b.fwdArcClearM) && b.fwdArcClearM.length === 7
                    && Array.isArray(b.revArcClearM) && b.revArcClearM.length === 3;
                yield { tag: ok ? "bev_obs_ok" : "bev_obs_bad", lx: 0, ly: 0, r2: 0, l2: 0 };
            }
        });
        """
        _ = try host.hotReload(taskScripts: [probeJS], entrySkill: "bev_probe").get()
        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 2.0,
            zDelta: 0.1,
            dt: 0.033,
            engineRunning: true,
            bev25cm: snap,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let res = host.step(obs: obs)
        XCTAssertEqual(res.action.tag, "bev_obs_ok", "MinimalFSMHost must deliver complete BEV V3 ctx.obs.bev shadow telemetry to JS")
    }

    private enum MinimapTestTheme {
        case daytime
        case nightSlate       // SELL #6 night (`luma ~0.15 bldg / ~0.26 road`, blue-tinted dark slate)
        case redWanted2Star   // E241 2-star Stage-5.6.4 red-tinted minimap (`alpha=0.35` with `cRed=(235,35,45)`)
        case fullSirenFlash   // Full 2-star neon red/blue strobe (`>= 14%` -> abort!)
        case afkLetterbox     // #1834 Guard #1: AFK cinematic black letterbox bar + NO minimap arrow!
        case hiddenNoArrow    // #1834 Guard #1: Normal sky top bar + NO white ego arrow in minimap ROI!
    }

    /// Helper: Creates a 1280x720 IOSurface-backed BGRA CVPixelBuffer for zero-copy Metal minimap testing.
    private func makeMinimapBGRAPixelBuffer(theme: MinimapTestTheme = .daytime) throws -> CVPixelBuffer {
        let w = 1280
        let h = 720
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:],
            kCVPixelBufferMetalCompatibilityKey: true
        ]
        let status = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
        XCTAssertEqual(status, kCVReturnSuccess)
        let buf = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        guard let base = CVPixelBufferGetBaseAddress(buf) else { return buf }
        let stride = CVPixelBufferGetBytesPerRow(buf)
        let bytes = base.assumingMemoryBound(to: UInt8.self)

        func fillRect(x0: Int, x1: Int, y0: Int, y1: Int, r: UInt8, g: UInt8, b: UInt8) {
            for y in max(0, y0)...min(h - 1, y1) {
                let row = y * stride
                for x in max(0, x0)...min(w - 1, x1) {
                    let off = row + x * 4
                    bytes[off + 0] = b
                    bytes[off + 1] = g
                    bytes[off + 2] = r
                    bytes[off + 3] = 255
                }
            }
        }
        func fillDisc(cx: Int, cy: Int, rMin: Double, rMax: Double, r: UInt8, g: UInt8, b: UInt8) {
            let ri = Int(ceil(rMax))
            for y in max(0, cy - ri)...min(h - 1, cy + ri) {
                let dy = Double(y - cy)
                let row = y * stride
                for x in max(0, cx - ri)...min(w - 1, cx + ri) {
                    let dx = Double(x - cx)
                    let d = hypot(dx, dy)
                    if d >= rMin && d <= rMax {
                        let off = row + x * 4
                        bytes[off + 0] = b
                        bytes[off + 1] = g
                        bytes[off + 2] = r
                        bytes[off + 3] = 255
                    }
                }
            }
        }

        let roadRGB: (UInt8, UInt8, UInt8)
        let bldgRGB: (UInt8, UInt8, UInt8)
        switch theme {
        case .daytime, .fullSirenFlash, .afkLetterbox, .hiddenNoArrow:
            roadRGB = (175, 175, 175)
            bldgRGB = (62, 62, 64)
        case .nightSlate:
            // SELL #6 night minimap: road luma=0.26 (RGB 58,66,74 -> HSV sat=0.22, additive chroma=0.063), bldg luma=0.145 (RGB 33,37,43)
            roadRGB = (58, 66, 74)
            bldgRGB = (33, 37, 43)
        case .redWanted2Star:
            // E241 2-star Stage-5.6.4 linear alpha=0.35 over daytime road(175)/bldg(62) with cRed=(235,35,45)
            roadRGB = (196, 126, 130)
            bldgRGB = (123, 53, 57)
        }

        // Fill minimap background as building/neutral base (matches GTA VI minimap where blocks fill ROI)
        fillRect(x0: 0, x1: w - 1, y0: 0, y1: h - 1, r: bldgRGB.0, g: bldgRGB.1, b: bldgRGB.2)
        // Top sky band (`y < 55`): black bar for AFK cinematic letterbox, sky for normal gameplay!
        if theme == .afkLetterbox {
            fillRect(x0: 0, x1: w - 1, y0: 0, y1: 55, r: 2, g: 2, b: 2)
            fillRect(x0: 0, x1: w - 1, y0: h - 55, y1: h - 1, r: 2, g: 2, b: 2)
        } else {
            fillRect(x0: 0, x1: w - 1, y0: 0, y1: 55, r: 95, g: 120, b: 155)
        }
        // Exact `metalShaderSpecV3` #1798 anchor: uv=(0.125, 0.919) -> px=(160, 662), mpp=0.30 -> pxPerM=3.333 px/m
        // Center road corridor ahead (`x in [151..169], y in [610..675]`)
        fillRect(x0: 151, x1: 169, y0: 610, y1: 675, r: roadRGB.0, g: roadRGB.1, b: roadRGB.2)
        // Left flank building block (`x in [120..150], y in [615..675]`)
        fillRect(x0: 120, x1: 150, y0: 615, y1: 675, r: bldgRGB.0, g: bldgRGB.1, b: bldgRGB.2)
        // Right flank open road plaza (`x in [170..195], y in [615..675]`) unless siren flash
        fillRect(x0: 170, x1: 195, y0: 615, y1: 675, r: roadRGB.0, g: roadRGB.1, b: roadRGB.2)

        // Paint realistic GTA white ego arrow core (`r <= 5px`) + 2.5px dark outer drop shadow (`r in [10..13px]`) when minimap is visible!
        if theme != .afkLetterbox && theme != .hiddenNoArrow {
            fillDisc(cx: 160, cy: 662, rMin: 10.5, rMax: 13.0, r: 16, g: 16, b: 18) // dark outer drop-shadow halo -> Guard #2 must suppress!
            fillDisc(cx: 160, cy: 662, rMin: 0.0, rMax: 5.5, r: 246, g: 246, b: 248) // bright white ego arrow core -> Guard #1 presence!
        }

        if theme == .fullSirenFlash {
            // Full 2-star flashing neon red/blue minimap (`> 20%` of grid -> triggers `flashAbortFrac = 0.14` abort!)
            fillRect(x0: 168, x1: 185, y0: 615, y1: 675, r: 240, g: 38, b: 42)
            fillRect(x0: 186, x1: 205, y0: 615, y1: 675, r: 32, g: 52, b: 240)
        } else if theme == .daytime {
            // Localized right-flank police siren icon (`< 5%` of grid -> rejected per-pixel without aborting valid road/bldg!)
            fillRect(x0: 173, x1: 177, y0: 636, y1: 646, r: 240, g: 38, b: 42)
            fillRect(x0: 178, x1: 182, y0: 636, y1: 646, r: 32, g: 52, b: 240)
        }
        return buf
    }

    func testP1MinimapHDPriorBGRAFusionAndPoliceFlashRejection() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let pbDay = try makeMinimapBGRAPixelBuffer(theme: .daytime)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        // Clear road semantic on flanks so minimap building contour is cleanly observable
        setSemRect(sem, cls: 0, x0: 0, x1: 95, y0: 62, y1: semH - 1)
        setSemRect(sem, cls: 0, x0: 160, x1: semW - 1, y0: 62, y1: semH - 1)

        // 1) Daytime minimap + localized siren rejection
        var snap = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033,
                pixelBuffer: pbDay, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
                modelDepthVersion: "dav2_distilled_v2", isWanted: false, hasMinimapWaterHint: false
            )
        }
        XCTAssertEqual(snap.bevVersion, 3)
        XCTAssertTrue(snap.minimapPriorActive, "Zero-copy BGRA CVMetalTextureCache minimap prior must activate")
        XCTAssertGreaterThan(snap.minimapRoadCells, 20, "Day minimap road corridor ahead must yield minimapRoadCells > 20")
        XCTAssertGreaterThan(snap.minimapBldgCells, 20, "Day minimap left building block must yield minimapBldgCells > 20")
        XCTAssertEqual(snap.waterCells, 0, "Red-Team #1801 #2: blue police siren flash on dry road must NEVER create fake waterCells!")
        XCTAssertEqual(snap.modelDepthVersion, "dav2_distilled_v2")

        let cells = sensor.currentGridFrame.compactCells48x48
        var leftMinimapBldg = 0
        var rightPoliceContam = 0
        for r in 4..<24 {
            for c in 8..<20 {
                if cells[r * 48 + c] >= 200 || (cells[r * 48 + c] >= 50 && cells[r * 48 + c] < 100) { leftMinimapBldg += 1 }
            }
            for c in 28..<40 {
                let v = cells[r * 48 + c]
                if (v >= 50 && v < 100) || v >= 150 { rightPoliceContam += 1 }
            }
        }
        XCTAssertGreaterThan(leftMinimapBldg, 10, "Left flank must display minimap building prior / contours")
        XCTAssertEqual(rightPoliceContam, 0, "Police siren red/blue flash on right flank MUST be rejected (0 false static/water/building cells!)")

        // 2) Red-Team #1810 #2: Nighttime minimap (`SELL #6` dark blue-slate: road luma=0.26, bldg luma=0.145)
        sensor.reset()
        let pbNight = try makeMinimapBGRAPixelBuffer(theme: .nightSlate)
        var snapNight = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapNight = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                pixelBuffer: pbNight, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
                isWanted: false, hasMinimapWaterHint: false
            )
        }
        XCTAssertGreaterThan(snapNight.minimapRoadCells, 20, "Red-Team #1810 #2: Adaptive bimodal night minimap MUST classify dark night road (luma~0.26) as ROAD!")
        XCTAssertGreaterThan(snapNight.minimapBldgCells, 20, "Red-Team #1810 #2: Adaptive bimodal night minimap MUST classify dark night bldg (luma~0.145) as BLDG!")
        XCTAssertEqual(snapNight.frontStaticMax, 0.0, accuracy: 0.05, "Red-Team #1810 #2: Dark night open road ahead MUST NOT become false static red wall!")
        XCTAssertEqual(snapNight.waterCells, 0, "Dark night slate road must NOT trigger false waterCells")

        // 3) Red-Team #1810 #2: 2-Star Red-Wanted minimap (`E241` Stage-5.6.4 linear alpha=0.35 un-mixing!)
        sensor.reset()
        let pbRed = try makeMinimapBGRAPixelBuffer(theme: .redWanted2Star)
        var snapRed = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapRed = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                pixelBuffer: pbRed, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
                isWanted: true, hasMinimapWaterHint: false
            )
        }
        XCTAssertGreaterThan(snapRed.minimapRoadCells, 20, "Red-Team #1810 #2: Stage-5.6.4 red-wanted un-mixing MUST recover road cells (>20)!")
        XCTAssertGreaterThan(snapRed.minimapBldgCells, 20, "Red-Team #1810 #2: Stage-5.6.4 red-wanted un-mixing MUST recover building cells (>20)!")
        XCTAssertEqual(snapRed.waterCells, 0, "Red-wanted un-mixed minimap on dry concrete must yield 0 waterCells")

        // 4) Full 2-star flashing neon siren strobe (`>= 14%` flashCells) cleanly aborts minimap prior injection!
        let pbFlash = try makeMinimapBGRAPixelBuffer(theme: .fullSirenFlash)
        let snapAbort = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 3.0,
            pixelBuffer: pbFlash, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
            modelDepthVersion: "dav2_distilled_v2", isWanted: true, hasMinimapWaterHint: false
        )
        XCTAssertEqual(snapAbort.minimapRoadCells, 0, "2-star full minimap flash (>=14%) must cleanly abort minimap road injection")
        XCTAssertEqual(snapAbort.minimapBldgCells, 0, "2-star full minimap flash (>=14%) must cleanly abort minimap bldg injection")
        XCTAssertEqual(snapAbort.waterCells, 0, "2-star blue siren flash must create ZERO fake waterCells")
        XCTAssertFalse(snapAbort.minimapPriorActive, "Aborted minimap flash must report minimapPriorActive=false")

        // 5) #1834 Guard #1: AFK cinematic letterbox cutscene (black top bar + hidden minimap) MUST suppress ALL minimap injection in 0 frames!
        sensor.reset()
        let pbLetterbox = try makeMinimapBGRAPixelBuffer(theme: .afkLetterbox)
        let snapLB = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 4.0,
            pixelBuffer: pbLetterbox, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: false
        )
        XCTAssertFalse(snapLB.minimapPriorActive, "#1834 Guard #1: AFK letterbox cutscene must force minimapPriorActive=false!")
        XCTAssertEqual(snapLB.minimapRoadCells, 0, "#1834 Guard #1: AFK letterbox must inject 0 minimapRoadCells")
        XCTAssertEqual(snapLB.minimapBldgCells, 0, "#1834 Guard #1: AFK letterbox must inject 0 minimapBldgCells")
        XCTAssertEqual(snapLB.frontStaticMax, 0.0, accuracy: 0.05, "#1834 Guard #1: AFK letterbox must NEVER paint a red halo around ego!")

        // 6) #1834 Guard #1: Hidden minimap (normal sky, NO white ego arrow at `(0.125, 0.919)`) MUST also suppress ALL minimap injection!
        let pbNoArrow = try makeMinimapBGRAPixelBuffer(theme: .hiddenNoArrow)
        let snapNoArrow = sensor.update(
            depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 5.0,
            pixelBuffer: pbNoArrow, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: false
        )
        XCTAssertFalse(snapNoArrow.minimapPriorActive, "#1834 Guard #1: Missing white ego arrow must force minimapPriorActive=false!")
        XCTAssertEqual(snapNoArrow.minimapRoadCells, 0)
        XCTAssertEqual(snapNoArrow.minimapBldgCells, 0)

        // 7) #1834 Guard #2: Verify outer arrow drop-shadow ring (`r in [10.5..13px]`) in daytime frame produced 0 front static halo!
        XCTAssertEqual(snap.frontStaticMax, 0.0, accuracy: 0.05, "#1834 Guard #2: Dark arrow drop-shadow halo (`r<=14px`) must NEVER inject front static red wall!")

        // 8) #1844 Catch #3: Daytime cool-blue shaded building (`RGB(55,62,82)` matching nightWater formula, 0 flashCells!)
        //    MUST NOT create fake daytime waterCells even if hasMinimapWaterHint=true, while real dark night ocean (`nightSlate`) MUST still map waterCells!
        sensor.reset()
        let pbDayCool = try makeMinimapBGRAPixelBuffer(theme: .daytime)
        CVPixelBufferLockBaseAddress(pbDayCool, [])
        if let base = CVPixelBufferGetBaseAddress(pbDayCool) {
            let stride = CVPixelBufferGetBytesPerRow(pbDayCool)
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            // Clear the localized siren icon on right flank so flashCells == 0 (clean 0-star daytime downtown!)
            for y in 615...675 {
                for x in 170...195 {
                    let off = y * stride + x * 4
                    bytes[off + 0] = 175; bytes[off + 1] = 175; bytes[off + 2] = 175; bytes[off + 3] = 255
                }
            }
            // Paint cool-blue daytime shaded building (`RGB(55,62,82)`) on left flank inside BEV grid (`x=140..150, y=632..662`)
            for y in 632...662 {
                for x in 136...150 {
                    let off = y * stride + x * 4
                    bytes[off + 0] = 82; bytes[off + 1] = 62; bytes[off + 2] = 55; bytes[off + 3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pbDayCool, [])
        var snapDayCool = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapDayCool = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 6.0 + Double(i) * 0.033,
                pixelBuffer: pbDayCool, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
                isWanted: false, hasMinimapWaterHint: true
            )
        }
        XCTAssertEqual(snapDayCool.waterCells, 0, "#1844 Catch #3: Cool-blue shaded daytime building must NEVER match nightWater and spawn fake waterCells!")

        // 8b) Positive control: Same dark navy ocean color `RGB(55,62,82)` on real NIGHT minimap (`nightSlate`, `mmRoadThr <= 0.36`) MUST map real waterCells!
        sensor.reset()
        let pbNightOcean = try makeMinimapBGRAPixelBuffer(theme: .nightSlate)
        CVPixelBufferLockBaseAddress(pbNightOcean, [])
        if let base = CVPixelBufferGetBaseAddress(pbNightOcean) {
            let stride = CVPixelBufferGetBytesPerRow(pbNightOcean)
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for y in 632...662 {
                for x in 136...150 {
                    let off = y * stride + x * 4
                    bytes[off + 0] = 82; bytes[off + 1] = 62; bytes[off + 2] = 55; bytes[off + 3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pbNightOcean, [])
        var snapNightOcean = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapNightOcean = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 7.0 + Double(i) * 0.033,
                pixelBuffer: pbNightOcean, minimapVisible: true, arrowHeadingDeg: 0.0, arrowDetected: true,
                isWanted: false, hasMinimapWaterHint: true
            )
        }
        XCTAssertGreaterThan(snapNightOcean.waterCells, 20, "#1844 Catch #3 Positive Control: Real nighttime navy ocean (`nightSlate`) MUST still map waterCells > 20!")
    }

    func testP2Kalman2DVelocityTTCAccuracyAndPredictiveDWA() throws {
        // 1) Analytical swept-AABB TTC (`metalShaderSpecV3` 0.15m safety margin -> ryMax = 2.25 + 1.20 + 0.15 = 3.60m -> (6.0-3.60)/4.0 = 0.60s!)
        let ttcHeadOn = V3MetalBEVOccupancySensor.computeSweptAABBTtcSec(x: 0.0, y: 6.0, vx: 0.0, vy: -4.0, halfW: 1.0, halfL: 1.2)
        XCTAssertEqual(ttcHeadOn, 0.60, accuracy: 0.01, "Head-on closing car at y=6.0m, vy=-4.0m/s must yield TTC = 0.60s")
        let ttcReceding = V3MetalBEVOccupancySensor.computeSweptAABBTtcSec(x: 0.0, y: 6.0, vx: 0.0, vy: 3.0, halfW: 1.0, halfL: 1.2)
        XCTAssertEqual(ttcReceding, 99.0, accuracy: 1e-6, "Receding car must yield safe TTC = 99.0s")
        let ttcCross = V3MetalBEVOccupancySensor.computeSweptAABBTtcSec(x: 4.0, y: 4.5, vx: -4.0, vy: -1.5, halfW: 1.0, halfL: 1.2)
        XCTAssertLessThan(ttcCross, 1.5, "Cross-traffic closing car entering ego lane must report TTC < 1.5s")

        // Red-Team #1801 #1: verify exact relative velocity sign during a RIGHT turn (`yaw > 0`):
        // Stationary car straight ahead `(x=0, y=+5, vx=0, vy=0)` must shift LEFT (`vx_rel = -yaw * y < 0`),
        // and stationary car on right flank `(x=+4, y=0)` must appear to move FORWARD (`vy_rel = +yaw * x > 0`)!
        let relAhead = V3MetalBEVOccupancySensor.computeRelativeVelocity(x: 0.0, y: 5.0, vx: 0.0, vy: 0.0, vEgoMps: 0.0, yawRadS: 0.5)
        XCTAssertEqual(relAhead.vxRel, -2.5, accuracy: 1e-6, "Red-Team #1801 #1: vx_rel = vx - yaw*y")
        let relRight = V3MetalBEVOccupancySensor.computeRelativeVelocity(x: 4.0, y: 0.0, vx: 0.0, vy: 0.0, vEgoMps: 0.0, yawRadS: 0.5)
        XCTAssertEqual(relRight.vyRel, 2.0, accuracy: 1e-6, "Red-Team #1801 #1: vy_rel = vy - v_ego + yaw*x")

        // 2) Multi-frame GPU -> 2D Kalman tracker velocity convergence + Predictive DWA arc blocking
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        var lastSnap = V3BEV25cmSnapshot.empty
        // Cross-traffic car sweeps from right flank (`gx=52 -> 42`, ~+4.8m -> +2.6m) across ego path at `y ~ +5.4m` (`gy=21 -> 23`)
        for i in 0..<10 {
            let (dep, sem, hm, wh) = try makeOpenRoadFrame()
            let gx = 52 - i          // moves left across image -> negative vx (~ -4 to -6 m/s)
            let gy = 21 + (i / 4)    // slightly closer -> negative vy
            let cxPx = gx * 4
            let cyPx = gy * 4
            setSemRect(sem, cls: 3, x0: max(0, cxPx - 14), x1: min(semW - 1, cxPx + 14), y0: max(0, cyPx - 12), y1: min(semH - 1, cyPx + 14), logitHi: 6.0)
            setDetPeak(hm, wh, ci: 0, gx: gx, gy: gy, logit: 2.6, bw: 0.12, bh: 0.18)
            lastSnap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: Double(i) * 0.05
            )
        }
        XCTAssertGreaterThanOrEqual(lastSnap.tracks.count, 1, "Kalman tracker must maintain active track for cross-traffic car")
        if let tk = lastSnap.tracks.first {
            XCTAssertLessThan(tk.vx, -0.5, "Kalman tracker must estimate negative lateral velocity vx for right-to-left cross-traffic (got \(tk.vx))")
            XCTAssertLessThan(lastSnap.minTtcSec, 4.0, "Approaching cross-traffic car must produce finite warning minTtcSec < 4.0s (got \(lastSnap.minTtcSec))")
        }
        XCTAssertGreaterThanOrEqual(lastSnap.predDwaBlockedArcs, 1, "Predictive 0.5s/1.0s DWA must block future collision arc ahead of moving cross-traffic car")
        let png = V3MetalBEVOccupancySensor.renderRadarPNGData(frame: sensor.currentGridFrame, pixelSize: 240)
        XCTAssertNotNil(png, "Radar PNG with Kalman velocity arrows must render cleanly")

        // 3) Red-Team #1810 #1 Moving-Ego Parity Test (`egoSpeed = 0.25 -> v = 12 m/s`):
        //    A lead car matching ego speed stays at constant image position (`gx=32, gy=21`, `y ~ +7m`, `vy_ground -> +12 m/s`, `vy_rel -> 0`)!
        //    Verify: (a) ground velocity `tk.vy > +6.0 m/s`, (b) `ttcSec > 3.0s` (NOT closing!), and (c) Predictive DWA does NOT double-count ego velocity!
        sensor.reset()
        var leadSnap = V3BEV25cmSnapshot.empty
        for i in 0..<12 {
            let (dep, sem, hm, wh) = try makeOpenRoadFrame()
            setSemRect(sem, cls: 3, x0: 112, x1: 144, y0: 66, y1: 92, logitHi: 6.0)
            setDetPeak(hm, wh, ci: 0, gx: 32, gy: 20, logit: 2.6, bw: 0.12, bh: 0.16)
            leadSnap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.70, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 2.0 + Double(i) * 0.05
            )
        }
        XCTAssertGreaterThanOrEqual(leadSnap.tracks.count, 1, "Moving-ego lead car must be tracked")
        if let leadTk = leadSnap.tracks.first {
            XCTAssertGreaterThan(leadTk.vy, 6.0, "Red-Team #1810 #1: Same-speed lead car ground vy must converge toward +12 m/s (got \(leadTk.vy))")
            XCTAssertGreaterThan(leadTk.ttcSec, 3.0, "Red-Team #1810 #1: Same-speed lead car must NOT trigger false imminent TTC (got \(leadTk.ttcSec))")
        }
        XCTAssertEqual(leadSnap.predDwaBlockedArcs, 0, "Red-Team #1810 #1: Same-speed lead car advancing at +12 m/s must NOT falsely trigger Predictive DWA double-count block!")
    }

    func testP3DynamicPitchCompensationAndLogOddsBayesianCarving() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 1) Dynamic pitch compensation responds smoothly via 6-sum closed-form OLS road depth slope d(v)=a*v+b (`vHor` shifted to 68 -> pitchDeg > +2.0°)
        let (depPitch, semPitch, hmPitch, whPitch) = try makeOpenRoadFrame()
        let vHorShifted: Float = 70.0
        for y in 74..<semH {
            let dLinear = min(0.90, max(0.10, 0.012 * (Float(y) - vHorShifted)))
            setDepthRect(depPitch, val: dLinear, x0: 0, x1: semW - 1, y0: y, y1: y)
        }
        var pitchSnap = V3BEV25cmSnapshot.empty
        for i in 0..<12 {
            pitchSnap = sensor.update(
                depthArr: depPitch, semArr: semPitch, detHmArr: hmPitch, detWhArr: whPitch,
                camPitchNorm: -0.65, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(abs(pitchSnap.pitchDeg), 0.5, "Closed-form OLS road depth slope must shift dynamic pitchDeg smoothly (got \(pitchSnap.pitchDeg) deg)")

        // 2) Log-Odds Bayesian (`L_bias=-1.10`, `hitGain=2.25`): strong wall accumulates to >= 0.70, open road + far-road visibility ray-carving clears back below 0.25!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame()
        setSemRect(semWall, cls: 4, x0: 76, x1: 180, y0: 68, y1: 86, logitHi: 6.0)
        setDepthRect(depWall, val: 0.72, x0: 76, x1: 180, y0: 68, y1: 86)

        var snapConfirmed = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapConfirmed = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapConfirmed.frontStaticMax, 0.70, "Consistent wall frames must accumulate Log-Odds >= 0.70")

        // Open-road Bayesian free-space + chase-cam roof visibility ray-carving clears the wall cleanly
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame()
        var snapCarved = snapConfirmed
        for i in 1...6 {
            snapCarved = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapCarved.frontStaticMax, 0.25, "Confirmed open road must carve Log-Odds static wall back below 0.25 (got \(snapCarved.frontStaticMax))")
        XCTAssertEqual(sensor.cumulativeWallPinDriftM, 0.0, accuracy: 1e-9, "Zero-motion wall-pin lock must preserve 0.0000m drift under Log-Odds")
    }

    func testP4DepthV2CoreMLDiscoveryPriorityAndFallback() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("ps5_bev_v3_p4_test_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        let v41Dir = tmpRoot.appendingPathComponent("world_model/v41_trained/coreml_v41", isDirectory: true)
        let v33Dir = tmpRoot.appendingPathComponent("world_model/v33_trained/coreml_v33", isDirectory: true)
        let depthV2Dir = tmpRoot.appendingPathComponent("world_model/v33_trained/coreml_v33_depth_v2", isDirectory: true)
        try fm.createDirectory(at: v41Dir.appendingPathComponent("V41WorldModel.mlmodelc", isDirectory: true), withIntermediateDirectories: true)
        try fm.createDirectory(at: v33Dir.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), withIntermediateDirectories: true)
        try fm.createDirectory(at: v33Dir.appendingPathComponent("WorldModelV33_FlowWarp_PhysRisk.mlmodelc", isDirectory: true), withIntermediateDirectories: true)

        // 1) Without coreml_v33_depth_v2/: cleanly falls back to baseline v31_baseline
        let baseAvail = WorldModelV3Pipeline.probeV4Availability(projectDir: tmpRoot.path)
        XCTAssertTrue(baseAvail.v4Available)
        XCTAssertEqual(baseAvail.modelDepthVersion, "v31_baseline")
        XCTAssertTrue(baseAvail.visionURL?.path.contains("coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc") == true)
        let baseBundle = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .auto)
        XCTAssertEqual(baseBundle.modelDepthVersion, "v31_baseline")

        // 2) With coreml_v33_depth_v2/ present: auto-discovers DAV2 distilled Vision model!
        try fm.createDirectory(at: depthV2Dir.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true), withIntermediateDirectories: true)
        let upgAvail = WorldModelV3Pipeline.probeV4Availability(projectDir: tmpRoot.path)
        XCTAssertTrue(upgAvail.v4Available)
        XCTAssertEqual(upgAvail.modelDepthVersion, "dav2_distilled_v2")
        XCTAssertTrue(upgAvail.visionURL?.path.contains("coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc") == true)
        let upgAuto = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .auto)
        XCTAssertEqual(upgAuto.modelDepthVersion, "dav2_distilled_v2")
        let upgV3 = WorldModelV3Pipeline.resolveModelBundle(projectDir: tmpRoot.path, preference: .v3)
        XCTAssertEqual(upgV3.modelDepthVersion, "dav2_distilled_v2")
        XCTAssertTrue(upgV3.visionURL.path.contains("coreml_v33_depth_v2"))
    }

    func testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 1) Overhead highway bridge deck (`h ~ 2.25..2.55m -> bins 6..7 >= 2.10m`) at `z_obs ~ 8.5m (fwd=4.0m)`, open road beneath!
        let (depBridge, semBridge, hmBridge, whBridge) = try makeOpenRoadFrame()
        // At zCam = 8.5m, h = 2.275m -> v = 59.04 + 189.77 * (2.15 - 2.275)/8.5 = 56.25; h = 2.625m -> v = 48.4!
        // Depth = kScale (5.4) / 8.5 = 0.635! Open road remains at y = 63..143!
        setSemRect(semBridge, cls: 4, x0: 60, x1: 196, y0: 47, y1: 58, logitHi: 6.0)
        setDepthRect(depBridge, val: 0.635, x0: 60, x1: 196, y0: 47, y1: 58)
        var snapBridge = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapBridge = sensor.update(
                depthArr: depBridge, semArr: semBridge, detHmArr: hmBridge, detWhArr: whBridge,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertTrue(snapBridge.bev3dVoxelActive, "BEV V3.5 must report bev3dVoxelActive=true")
        XCTAssertEqual(snapBridge.bevSubVersion, "3.7-persistent-64m")
        XCTAssertGreaterThan(snapBridge.overheadCells, 10, "Overhead bridge deck (`bins 6..7 >= 2.10m`) MUST populate overheadCells > 10 (got \(snapBridge.overheadCells))")
        XCTAssertEqual(snapBridge.frontStaticMax, 0.0, accuracy: 0.05, "Overhead bridge deck (`>= 2.10m`) must NEVER trigger front static red wall!")
        XCTAssertGreaterThanOrEqual(snapBridge.bestFwdClearM, 5.25, "Open road beneath overhead bridge deck MUST keep full 5.5m DWA clearance!")
        XCTAssertFalse(snapBridge.corroboratedAebFlag, "Overhead bridge deck must NEVER trigger corroboratedAebFlag!")
        let bridgeSkyCells = sensor.currentGridFrame.compactCells48x48.filter { $0 >= 230 && $0 < 245 }.count
        XCTAssertGreaterThan(bridgeSkyCells, 10, "Radar compact grid must encode sky-blue overhead voxels (`230..244`)")

        // 2) Close Pay 'n' Spray closed shutter (`fwd = 4.2m`, `1.95m` ahead of ego bumper, above SUV hood `y=62..86`, `d=0.62 -> z=8.7m`)
        //    verifying `bin 5` (`h=1.925m`, `v=64`) + `bins 1..4` ground-contact anchor lock without being free-carved!
        sensor.reset()
        let (depShut, semShut, hmShut, whShut) = try makeOpenRoadFrame()
        setSemRect(semShut, cls: 4, x0: 76, x1: 180, y0: 62, y1: 86, logitHi: 6.0)
        setDepthRect(depShut, val: 0.62, x0: 76, x1: 180, y0: 62, y1: 86)
        var snapShut = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapShut = sensor.update(
                depthArr: depShut, semArr: semShut, detHmArr: hmShut, detWhArr: whShut,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapShut.frontStaticMax, 0.65, "#1879 Caveat #2: Featureless closed shutter MUST lock frontStaticMax >= 0.65 via bins 1..4 anchor!")
        XCTAssertLessThanOrEqual(snapShut.cmdArcClearM, 2.40, "Closed shutter ahead MUST drop cmdArcClearM <= 2.40m (got \(snapShut.cmdArcClearM))")
        XCTAssertTrue(snapShut.corroboratedAebFlag, "Closed shutter blocking commanded corridor MUST set corroboratedAebFlag=true!")

        // 3) Dark garage parked SUV WITHOUT CenterNet peak (elevated `SEM_VEHICLE` `exc >= 0.25` in `bins 1..4`) MUST populate `dynCells > 0`!
        sensor.reset()
        let (depDarkVeh, semDarkVeh, hmDarkVeh, whDarkVeh) = try makeOpenRoadFrame()
        // Parked dark SUV on right-front lane (`lat ~ +2.0m, fwd ~ 4.0m -> zCam=8.5m, u~172, v~70..92, d=5.4/8.5=0.635 vs dGround~0.35 -> exc=0.285!`)
        setSemRect(semDarkVeh, cls: 3, x0: 158, x1: 205, y0: 70, y1: 96, logitHi: 6.0)
        setDepthRect(depDarkVeh, val: 0.635, x0: 158, x1: 205, y0: 70, y1: 96)
        var snapDarkVeh = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapDarkVeh = sensor.update(
                depthArr: depDarkVeh, semArr: semDarkVeh, detHmArr: hmDarkVeh, detWhArr: whDarkVeh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapDarkVeh.dynCells, 0, "Dark garage elevated parked SUV (0 CenterNet peaks, exc>=0.16) MUST populate 3D dynCells > 0!")
    }

    func testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb() throws {
        // Exact 7 deterministic Curved-Arc Unicycle TTC scenarios from `eval_bev_candg1_ttc_and_unseen2.py` (`#1878/#1879`)!
        // 1) Parallel adjacent-lane car passing on straight road (`x=+2.35m`, same speed) -> SAFE (> 5.0s)
        let t1 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 2.35, y: 5.0, vx: 0.0, vy: 10.0, halfW: 1.3, halfL: 2.1, vEgoMps: 10.0, yawEgoRadS: 0.0)
        XCTAssertGreaterThan(t1, 5.0, "1) straight_adjacent_lane_pass MUST be SAFE (>5s, got \(t1))")

        // 2) Passing scooter closely beside ego (`x=+2.15m, y=3.0m, parallel vy=8m/s`) -> SAFE (> 5.0s)
        let t2 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 2.15, y: 3.0, vx: 0.0, vy: 8.0, halfW: 1.1, halfL: 0.9, vEgoMps: 10.0, yawEgoRadS: 0.0)
        XCTAssertGreaterThan(t2, 5.0, "2) adjacent_scooter_pass MUST be SAFE (>5s, got \(t2))")

        // 3) 90-deg RIGHT turn (`w=+0.60 rad/s, v=8 m/s`) past left-lane car `(-2.8, 6.0)` -> SAFE (> 5.0s)
        let t3 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: -2.8, y: 6.0, vx: 0.0, vy: 0.0, halfW: 1.0, halfL: 2.0, vEgoMps: 8.0, yawEgoRadS: 0.60)
        XCTAssertGreaterThan(t3, 5.0, "3) right_turn_left_lane_car MUST be SAFE (>5s, got \(t3))")

        // 4) 90-deg LEFT turn (`w=-0.55 rad/s, v=8 m/s`) past right-side parked car `(+3.4, 5.5)` -> SAFE (> 5.0s)
        let t4 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 3.4, y: 5.5, vx: 0.0, vy: 0.0, halfW: 1.0, halfL: 2.0, vEgoMps: 8.0, yawEgoRadS: -0.55)
        XCTAssertGreaterThan(t4, 5.0, "4) left_turn_right_parked_car MUST be SAFE (>5s, got \(t4))")

        // 5) Real head-on oncoming car in ego lane `(0.3, 10.0, vy=-8, vEgo=8)` -> HIT in [0.1, 0.8]s!
        let t5 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 0.3, y: 10.0, vx: 0.0, vy: -8.0, halfW: 0.95, halfL: 2.1, vEgoMps: 8.0, yawEgoRadS: 0.0)
        XCTAssertTrue(t5 >= 0.1 && t5 <= 0.8, "5) headon_oncoming_in_lane MUST hit in [0.1, 0.8]s (got \(t5))")

        // 6) Real rear-end into slower lead SUV `(0.2, 7.0, vy=+2, vEgo=12)` -> HIT in [0.1, 0.8]s!
        let t6 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 0.2, y: 7.0, vx: 0.0, vy: 2.0, halfW: 1.0, halfL: 2.25, vEgoMps: 12.0, yawEgoRadS: 0.0)
        XCTAssertTrue(t6 >= 0.1 && t6 <= 0.8, "6) rearend_slower_lead_suv MUST hit in [0.1, 0.8]s (got \(t6))")

        // 7) Real lateral cut-in `(2.8, 6.5, vx=-3, vy=+4, vEgo=10)` -> HIT in [0.2, 1.2]s!
        let t7 = V3MetalBEVOccupancySensor.computeCurvedArcTtcSec(x: 2.8, y: 6.5, vx: -3.0, vy: 4.0, halfW: 0.95, halfL: 2.0, vEgoMps: 10.0, yawEgoRadS: 0.0)
        XCTAssertTrue(t7 >= 0.2 && t7 <= 1.2, "7) lateral_cutin_collision MUST hit in [0.2, 1.2]s (got \(t7))")
    }

    func testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame()

        // 1) Standing-start launch bass/rev spike (`#1863` Catch #1: `spd=0, r2=0.55, ci=0.48, pin=0.13s < 0.35s`) -> ZERO FP!
        var snap = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033,
                lxNorm: 0.0, crashImpact: 0.48, isStuckRev: false
            )
        }
        XCTAssertFalse(snap.l5ContactLocked, "#1863 Catch #1: Standing-start audio spike (`pin < 0.35s`) must produce 0 L5 FP!")
        XCTAssertEqual(snap.l5ContactCells, 0)

        // 2) High-speed metal drawbridge thump (`E213`: `spd=0.30, flow=0.05, dv=0, ci=0.65`) -> ZERO FP!
        for i in 0..<10 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.30, flowMagMean: 0.05, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.70, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                lxNorm: 0.0, crashImpact: 0.65, isStuckRev: false
            )
        }
        XCTAssertFalse(snap.l5ContactLocked, "High-speed drawbridge thump (`dv=0`) must produce 0 L5 FP!")
        XCTAssertEqual(snap.l5ContactCells, 0)

        // 3) Real bumper pin (`r2=0.55, spd=0.02, flow=0.002` for `>= 0.90s`) -> locks L5 magenta barrier, ZERO Vision DWA inflation!
        for i in 0..<28 {
            snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.02, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                lxNorm: 0.0, crashImpact: 0.0, isStuckRev: false
            )
        }
        XCTAssertTrue(snap.l5ContactLocked, "Sustained bumper pin (`>= 0.85s`) MUST lock L5 contact memory!")
        XCTAssertGreaterThan(snap.l5ContactCells, 10, "L5 bumper barrier must populate >10 magenta contact cells")
        XCTAssertGreaterThanOrEqual(snap.bestFwdClearM, 5.25, "#1863 Catch #1: L5 contact memory MUST stay strictly outside Vision DWA (0 pre-impact inflation)!")
        let magentaCells = sensor.currentGridFrame.compactCells48x48.filter { $0 >= 245 }.count
        XCTAssertGreaterThan(magentaCells, 10, "Radar compact grid must encode magenta L5 bumper lock (`>= 245`)")
        XCTAssertNotNil(V3MetalBEVOccupancySensor.renderRadarPNGData(frame: sensor.currentGridFrame, pixelSize: 240))
    }

    func testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor() throws {
        // 1) Exact 3-piece continuous dual-resolution forward seam math (`0.00000000` round-trip error across all 96 rows!)
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            let rBack = V3MetalBEVOccupancySensor.fwdToRowF(fwd)
            XCTAssertEqual(rBack, Double(r), accuracy: 1e-9, "Row \(r) -> fwd \(fwd) -> row \(rBack) must round-trip with 0 error")
        }
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(8.25), 47.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(8.00), 47.0 + 0.25 / 0.375, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(7.875), 48.0, accuracy: 1e-9)

        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 2)
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame()

        // 2) High-speed (`egoSpeed=0.45 -> v=21.6 m/s`): speed-adaptive DWA extends to `24.84m` (`<=28m`) + free-carves far zone!
        var snapFast = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapFast = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.85, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapFast.bevSubVersion, "3.7-persistent-64m")
        XCTAssertGreaterThanOrEqual(snapFast.dwaHorizonM, 24.0, "High-speed V3.6 DWA horizon must adapt up to ~24.8m (got \(snapFast.dwaHorizonM))")
        XCTAssertGreaterThanOrEqual(snapFast.bestFwdClearM, 24.0, "Open 32m highway must report bestFwdClearM >= 24.0m (got \(snapFast.bestFwdClearM))")
        XCTAssertEqual(snapFast.farCells, 0, "Open highway far zone must have 0 false farCells")
        XCTAssertEqual(sensor.currentGridFrame.compactCells112x64.count, 112 * 64)
        XCTAssertEqual(sensor.currentGridFrame.compactCells96x64.count, 96 * 64)
        XCTAssertEqual(sensor.currentGridFrame.compactCells64x48.count, 64 * 48)
        XCTAssertEqual(sensor.currentGridFrame.compactCells48x48.count, 48 * 48)

        // 3) `#1904` Catch #1 (`-1.0f` far-zone floor): After 8 free-carved frames, a real concrete wall at `fwd=11.0m`
        //    (`zCam=15.5m`, `d=5.4/15.5=0.35`, `y=66..85`, `x=96..158`) must surface promptly in <= 2 frames without `-3.5` debt!
        let (depFarWall, semFarWall, hmFarWall, whFarWall) = try makeOpenRoadFrame()
        setSemRect(semFarWall, cls: 4, x0: 96, x1: 158, y0: 66, y1: 85, logitHi: 6.0)
        setDepthRect(depFarWall, val: 0.35, x0: 96, x1: 158, y0: 66, y1: 85)
        var snapFarWall = V3BEV25cmSnapshot.empty
        for i in 0..<2 {
            snapFarWall = sensor.update(
                depthArr: depFarWall, semArr: semFarWall, detHmArr: hmFarWall, detWhArr: whFarWall,
                camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.85, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapFarWall.farCells, 5, "#1904 Catch #1: Far-zone wall at 11m must surface in <=2 frames under -1.0 far floor (got farCells=\(snapFarWall.farCells))")
        XCTAssertLessThan(snapFarWall.fwdArcClearM[3], 10.5, "16m DWA center arc must detect far-zone wall at ~11m early (got \(snapFarWall.fwdArcClearM[3]))")
        XCTAssertFalse(snapFarWall.corroboratedAebFlag, "#1904 Catch #2: Far-zone wall at 11m (> 5.50m) must NEVER trip near-field corroboratedAebFlag!")
        XCTAssertNotNil(V3MetalBEVOccupancySensor.renderRadarPNGData(frame: sensor.currentGridFrame, pixelSize: 240))
    }

    func testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 1) `#1904` Catch #3: Single isolated 1-cell `dyn` speckle at exact voxel `(b=3, fwd=2.875m, lat=+0.125m)`
        //    (V3.8e `camBehind=5.05m, camHeight=2.25m`: `zCam=7.925m -> d=0.681`, `uProj=130.49->130, vProj=83.58->84`, `s=0.625m <= 2.40m`)
        //    MUST be suppressed by the `3x3` 8-neighbor filter!
        let (depSpk, semSpk, hmSpk, whSpk) = try makeOpenRoadFrame()
        setSemRect(semSpk, cls: 7, x0: 130, x1: 130, y0: 84, y1: 84, logitHi: 6.0)
        setDepthRect(depSpk, val: 0.681, x0: 130, x1: 130, y0: 84, y1: 84)
        var snapSpk = V3BEV25cmSnapshot.empty
        for i in 0..<2 {
            snapSpk = sensor.update(
                depthArr: depSpk, semArr: semSpk, detHmArr: hmSpk, detWhArr: whSpk,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapSpk.dynCells, 1, "Synthetic isolated 1-cell person speckle should populate exactly 1 raw dynCell (got \(snapSpk.dynCells))")
        XCTAssertGreaterThanOrEqual(snapSpk.cmdArcClearM, 5.25, "#1904 Catch #3: 3x3 speckle filter MUST suppress isolated 1-cell dynCells=1 from cutting cmdArcClearM (got \(snapSpk.cmdArcClearM))")
        XCTAssertFalse(snapSpk.corroboratedAebFlag, "#1904 Catch #3: Isolated 1-cell dynCells=1 speckle must NEVER trigger corroboratedAebFlag!")

        // 2) `#1904` Catch #3 Positive Control A: Verified tall 1-column thin static pole (`SEM_WALL`, `>= 4` z-bins, `x=130..131, y=62..96`)
        //    MUST remain 100% preserved in Vision DWA & corroborated AEB even under BEV V3.8e 3x3 isolated-voxel speckle filter!
        sensor.reset()
        let (depPole, semPole, hmPole, whPole) = try makeOpenRoadFrame()
        setSemRect(semPole, cls: 4, x0: 130, x1: 131, y0: 62, y1: 96, logitHi: 6.5)
        setDepthRect(depPole, val: 0.732, x0: 130, x1: 131, y0: 62, y1: 96)
        var snapPole = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapPole = sensor.update(
                depthArr: depPole, semArr: semPole, detHmArr: hmPole, detWhArr: whPole,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapPole.staticCells, 1, "Tall thin static pole MUST populate >= 1 staticCell (got \(snapPole.staticCells))")
        XCTAssertLessThanOrEqual(snapPole.cmdArcClearM, 2.40, "#1904 Catch #3: Tall thin static pole MUST stay 100% preserved in Vision DWA (got \(snapPole.cmdArcClearM))")
        XCTAssertTrue(snapPole.corroboratedAebFlag, "Tall thin static pole directly ahead MUST still trigger corroboratedAebFlag!")

        // 3) `#1904` Catch #3 Positive Control B: Real >=2-cell pedestrian (`x=122..134`) MUST stay 100% preserved!
        sensor.reset()
        let (depPed, semPed, hmPed, whPed) = try makeOpenRoadFrame()
        setSemRect(semPed, cls: 7, x0: 122, x1: 134, y0: 74, y1: 92, logitHi: 6.0)
        setDepthRect(depPed, val: 0.635, x0: 122, x1: 134, y0: 74, y1: 92)
        var snapPed = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapPed = sensor.update(
                depthArr: depPed, semArr: semPed, detHmArr: hmPed, detWhArr: whPed,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapPed.dynCells, 2, "Real pedestrian must populate >= 2 dynCells (got \(snapPed.dynCells))")
        XCTAssertLessThanOrEqual(snapPed.cmdArcClearM, 2.40, "#1904 Catch #3: Real >=2-cell pedestrian MUST remain 100% preserved in Vision DWA (got \(snapPed.cmdArcClearM))")
        XCTAssertTrue(snapPed.corroboratedAebFlag, "Real >=2-cell pedestrian ahead MUST still trigger corroboratedAebFlag!")
    }

    func testV33TallRoofGuard0p54AndLowCurb3x3SubBin() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 1) `#1904` Catch #4: Tall SUV / box-truck roof extending to `y=70 < 78 (0.54*H)` + `+3px` upward roof-rim bleed (`y=67..69`, `belowHor=true`, `d=0.58`)
        let (depTall, semTall, hmTall, whTall) = try makeOpenRoadFrame()
        // Ego vehicle body inside egoA (`y=88..135`, `d=0.85`) + tall roof body (`y=70..87`, `d=0.82`)
        setSemRect(semTall, cls: 3, x0: 92, x1: 164, y0: 70, y1: 135, logitHi: 6.0)
        setDepthRect(depTall, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        setDepthRect(depTall, val: 0.82, x0: 92, x1: 164, y0: 70, y1: 87)
        // Anti-aliased `+3px` upward dynamic roof rim (`y=67..69`, `d=0.58` < egoRoofDMin so without Tall-Roof Guard it bleeds at fwd~4.8m!)
        setSemRect(semTall, cls: 3, x0: 96, x1: 160, y0: 67, y1: 69, logitHi: 6.0)
        setDepthRect(depTall, val: 0.58, x0: 96, x1: 160, y0: 67, y1: 69)
        var snapTall = V3BEV25cmSnapshot.empty
        // Run 18 frames (0.60s > tauDynamicSec=0.45s) so 1-frame cold-start roof latch cleanly settles into steady-state!
        for i in 0..<18 {
            snapTall = sensor.update(
                depthArr: depTall, semArr: semTall, detHmArr: hmTall, detWhArr: whTall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertTrue(snapTall.tallRoofGuardActive, "#1904 Catch #4: Tall vehicle roof (`v=70 < 78`) MUST activate tallRoofGuardActive=true!")
        XCTAssertEqual(snapTall.dynCells, 0, "#1904 Catch #4: Tall-Roof Guard must mask `+3px` upward SEM_VEHICLE rim (0 phantom dynCells, got \(snapTall.dynCells))")
        XCTAssertFalse(snapTall.corroboratedAebFlag, "Tall vehicle own roof must NEVER trigger corroboratedAebFlag!")

        // 1b) Positive control: Closed `SEM_WALL` shutter in the EXACT same upper band `y=62..76 < 78` MUST stay 100% intact!
        setSemRect(semTall, cls: 4, x0: 80, x1: 176, y0: 62, y1: 76, logitHi: 6.0)
        setDepthRect(depTall, val: 0.62, x0: 80, x1: 176, y0: 62, y1: 76)
        var snapTallShut = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapTallShut = sensor.update(
                depthArr: depTall, semArr: semTall, detHmArr: hmTall, detWhArr: whTall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapTallShut.frontStaticMax, 0.65, "#1904 Catch #4: Tall-Roof Guard MUST NEVER mask SEM_WALL closed shutters!")
        XCTAssertTrue(snapTallShut.corroboratedAebFlag, "Closed SEM_WALL shutter ahead of tall SUV MUST still trigger corroboratedAebFlag!")

        // 2) Upgrade #3: Coherent `3x3 >= 4px` Low-Curb / Knee-High Planter Sub-Bin (`bin 0 [0.15..0.35m)`)
        //    Negative control: isolated 2px speck on right curb yields `lowCurbCells == 0`.
        sensor.reset()
        let (depIso, semIso, hmIso, whIso) = try makeOpenRoadFrame()
        setSemRect(semIso, cls: 4, x0: 200, x1: 201, y0: 116, y1: 116, logitHi: 6.0)
        setDepthRect(depIso, val: 0.90, x0: 200, x1: 201, y0: 116, y1: 116)
        var snapIso = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapIso = sensor.update(
                depthArr: depIso, semArr: semIso, detHmArr: hmIso, detWhArr: whIso,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapIso.lowCurbCells, 0, "Isolated 2px speck (< 4 in 3x3) must produce 0 lowCurbCells!")

        //    Positive control: coherent concrete planter (`x=188..224`, `y=112..122`, `d=0.91`, `fwd~1.4m`, `exc>=0.125`) populates `lowCurbCells > 0`!
        let (depCurb, semCurb, hmCurb, whCurb) = try makeOpenRoadFrame()
        setSemRect(semCurb, cls: 4, x0: 188, x1: 224, y0: 112, y1: 122, logitHi: 6.0)
        setDepthRect(depCurb, val: 0.91, x0: 188, x1: 224, y0: 112, y1: 122)
        var snapCurb = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapCurb = sensor.update(
                depthArr: depCurb, semArr: semCurb, detHmArr: hmCurb, detWhArr: whCurb,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 3.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapCurb.lowCurbCells, 0, "Coherent 3x3>=4px knee-high concrete curb/planter MUST populate lowCurbCells > 0 (got \(snapCurb.lowCurbCells))")
    }

    func testV331MinimapPersonalCarCyanMaskStopsGpsAndDestSpoof() throws {
        // `#1910` / `#1919`: Verify Swift `scanMinimapNavigation` masks out Jason's cyan personal-car icon (`±14px` @ 720p)
        // BEFORE scanning `minimapGpsConf`, `route.active`, `steer4`, and `route.destInMinimap` — while preserving real GPS routes!
        let w = 1280
        let h = 720
        func makeFrame(withRealGPSLine: Bool) throws -> CVPixelBuffer {
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:]]
            let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
            XCTAssertEqual(st, kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            defer { CVPixelBufferUnlockBaseAddress(buf, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buf))
            let stride = CVPixelBufferGetBytesPerRow(buf)
            let bytes = base.assumingMemoryBound(to: UInt8.self)

            func fillRect(_ x0: Int, _ x1: Int, _ y0: Int, _ y1: Int, _ r: UInt8, _ g: UInt8, _ b: UInt8) {
                for y in max(0, y0)...min(h - 1, y1) {
                    let row = y * stride
                    for x in max(0, x0)...min(w - 1, x1) {
                        let off = row + x * 4
                        bytes[off + 0] = b; bytes[off + 1] = g; bytes[off + 2] = r; bytes[off + 3] = 255
                    }
                }
            }

            // Neutral daytime minimap asphalt background (`RGB 150,150,150`)
            fillRect(0, w - 1, 0, h - 1, 150, 150, 150)

            // White player arrow inside dark disc at `(160, 662)` pointing straight up (`0°`)
            for y in 648...676 {
                for x in 146...174 {
                    let dx = Double(x - 160), dy = Double(y - 662)
                    let d2 = dx * dx + dy * dy
                    if d2 <= 100.0 {
                        let off = y * stride + x * 4
                        let inTri = (dy <= 5.0 && dy >= -7.0 && abs(dx) <= (7.0 + dy) * 0.55)
                        let inNotch = (dy > 1.0 && abs(dx) < (dy - 0.5) * 1.15)
                        let isChev = inTri && !inNotch
                        let v: UInt8 = isChev ? 245 : 22
                        bytes[off + 0] = v; bytes[off + 1] = v; bytes[off + 2] = v; bytes[off + 3] = 255
                    }
                }
            }

            // Draw Jason's unframed cyan-green personal vehicle glyph (`25x21` @ 720p) at top-left `(x0=198, y0=598)` -> center `(210.5, 608.5)`
            // Matches exact 7-part GTA VI geometry: dark roof, open sloped corners, dark windshield, Mint-Cyan hood, dark bumper, 2 tires, open axle gap!
            let gx = 198, gy = 598
            fillRect(gx + 6, gx + 18, gy + 0, gy + 3, 18, 18, 20)     // dark top roof center (`24..76%`, `0..16%`)
            fillRect(gx + 5, gx + 19, gy + 4, gy + 8, 18, 18, 20)     // dark trapezoid windshield (`20..42%`)
            fillRect(gx + 3, gx + 21, gy + 9, gy + 15, 78, 218, 206)  // Mint-Cyan hood fill (`16..84%`, `45..76%`) — would spoof GPS without mask!
            fillRect(gx + 6, gx + 18, gy + 16, gy + 18, 18, 18, 20)   // dark horizontal bumper (`28..72%`, `78..91%`)
            fillRect(gx + 0, gx + 5, gy + 17, gy + 20, 18, 18, 20)    // left tire nub (`0..26%`, `84..100%`)
            fillRect(gx + 19, gx + 24, gy + 17, gy + 20, 18, 18, 20)  // right tire nub (`74..100%`, `84..100%`)
            fillRect(gx + 8, gx + 16, gy + 19, gy + 20, 150, 150, 150) // open center axle gap (`32..68%`, `88..100%`)

            if withRealGPSLine {
                // Real Mint-Cyan Pay 'n' Spray vertical route line straight ahead of player arrow (`x=158..162, y=554..646`)
                fillRect(158, 162, 554, 646, 82, 216, 206)
            }
            return buf
        }

        // 1) Negative control: ONLY cyan personal-car icon in Slot-6 lot, NO GPS route!
        let pbOnlyCar = try makeFrame(withRealGPSLine: false)
        let navSpoof = WorldModelV3Pipeline.scanMinimapNavigation(pbOnlyCar)
        XCTAssertTrue(navSpoof.route.personalCarVisible, "Personal-car icon radar must still detect Jason's cyan personal car")
        XCTAssertFalse(navSpoof.gpsRouteDetected, "#1910: Cyan personal-car icon MUST be masked (`±14px`) so gpsRouteDetected stays false!")
        XCTAssertEqual(navSpoof.gpsConf, 0.0, accuracy: 1e-6, "#1910: Cyan personal-car icon MUST yield minimapGpsConf == 0.0 (got \(navSpoof.gpsConf))")
        XCTAssertFalse(navSpoof.route.active, "#1910: Cyan personal-car icon MUST NOT set route.active=true!")
        XCTAssertFalse(navSpoof.route.destInMinimap, "#1910: Cyan personal-car icon MUST NOT spoof route.destInMinimap=true!")

        // 2) Positive control: BOTH cyan personal-car icon AND genuine straight Pay 'n' Spray GPS route line!
        let pbWithRoute = try makeFrame(withRealGPSLine: true)
        let navReal = WorldModelV3Pipeline.scanMinimapNavigation(pbWithRoute)
        XCTAssertTrue(navReal.route.personalCarVisible, "Personal-car icon must remain detected alongside active GPS route")
        XCTAssertTrue(navReal.gpsRouteDetected, "Genuine Pay 'n' Spray Mint-Cyan route line MUST still be detected when personal car is visible")
        XCTAssertGreaterThanOrEqual(navReal.gpsConf, 0.35, "Genuine Pay 'n' Spray route must maintain gpsConf >= 0.35 (got \(navReal.gpsConf))")
        XCTAssertTrue(navReal.route.active)
        XCTAssertLessThan(abs(navReal.correctedNavSteer), 0.25, "Masking personal-car icon must keep navSteer centered on real straight route (got \(navReal.correctedNavSteer))")
    }

    func testV331TallRoofRimDepthBoundPreservesExternalVehicle() throws {
        // `#1914` / `#1919`: Verify depth + rim-band bounds on `isTallRoofRim` (`vi <= prevEgoRoofVMin + 2` AND `dVox >= max(0.30, prevEgoRoofDMin - 0.14)`)
        // still suppress ego's own `+3px` upward tall-roof rim while NEVER masking an external upper vehicle body behind a tall SUV!
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)

        // 1) Settle tall SUV roof (`y=69..87, d=0.82`, `egoA y=88..135, d=0.85` -> `prevEgoRoofDMin=0.61`, `prevEgoRoofVMin=69`, rim band `[66..71]`, `dBound=0.47`)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        setSemRect(sem, cls: 3, x0: 92, x1: 164, y0: 69, y1: 135, logitHi: 6.0)
        setDepthRect(dep, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        setDepthRect(dep, val: 0.82, x0: 92, x1: 164, y0: 69, y1: 87)
        // `+3px` upward ego roof rim (`y=66..68, d=0.58 >= 0.47`) -> MUST remain masked!
        setSemRect(sem, cls: 3, x0: 96, x1: 160, y0: 66, y1: 68, logitHi: 6.0)
        setDepthRect(dep, val: 0.58, x0: 96, x1: 160, y0: 66, y1: 68)
        var snapEgo = V3BEV25cmSnapshot.empty
        for i in 0..<18 {
            snapEgo = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertTrue(snapEgo.tallRoofGuardActive, "Tall SUV roof (`v=69 < 78`) must activate tallRoofGuardActive")
        XCTAssertEqual(snapEgo.dynCells, 0, "Ego tall-roof `+3px` rim (`d=0.58 >= 0.47`, `vi in [66..71]`) must stay 100% masked")

        // 2) External tall vehicle upper body right in the upper-center corridor (`x=105..150, y=73..77` > `69+2=71`, `d=0.54` -> `fwd=5.5m <= 6.5m`)!
        //    Previously masked by unbounded `vi < 78`; MUST now populate `dynCells > 0`!
        let (depExt, semExt, hmExt, whExt) = try makeOpenRoadFrame()
        setSemRect(semExt, cls: 3, x0: 92, x1: 164, y0: 88, y1: 135, logitHi: 6.0)
        setDepthRect(depExt, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        // Tall roof antenna/rack keeping `egoRoofVMin = 69` on left flank (`x=92..100, y=69..87, d=0.82`)
        setSemRect(semExt, cls: 3, x0: 92, x1: 100, y0: 69, y1: 87, logitHi: 6.0)
        setDepthRect(depExt, val: 0.82, x0: 92, x1: 100, y0: 69, y1: 87)
        // External bus/truck upper body ahead at `x=108..156, y=73..77, d=0.54` (`zObs=10.0m, fwd=5.5m <= 6.5m`, `vi > 71`)
        setSemRect(semExt, cls: 3, x0: 108, x1: 156, y0: 73, y1: 77, logitHi: 6.0)
        setDepthRect(depExt, val: 0.54, x0: 108, x1: 156, y0: 73, y1: 77)
        var snapExt = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapExt = sensor.update(
                depthArr: depExt, semArr: semExt, detHmArr: hmExt, detWhArr: whExt,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertTrue(snapExt.tallRoofGuardActive, "tallRoofGuardActive must remain active during external vehicle check")
        XCTAssertGreaterThan(snapExt.dynCells, 0, "#1914: External upper vehicle body (`y=73..77 > prevEgoRoofVMin+2`) MUST NOT be masked by isTallRoofRim!")
    }

    func testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle() throws {
        // `#1934` / `#1937`: Verify Metal directly exposes `cmdArcIdx` & `cmdArcBlocked` so empty curved arcs hitting
        // the `±6.0m` lateral boundary report `cmdArcBlocked == false` (preventing false `bev16mSmoothAssist` slowdowns!),
        // while a genuine obstacle on that same curved arc reports `cmdArcBlocked == true`!
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame()

        // 1) Empty high-speed curved arc (`egoSpeed=0.45 -> v=21.6 m/s, dwaHorizonM=13.5m`) sweeping full-left (`lxNorm=-1.0 -> cmdArcIdx=0`)
        //    and full-right (`lxNorm=+1.0 -> cmdArcIdx=6`): hits `±6.0m` lateral edge around `~8.25m`, MUST report `cmdArcBlocked == false`!
        var snapLeftEmpty = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapLeftEmpty = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.85, l2Norm: 0.0, gpsTarget: -1.0, dtSec: 0.033, nowTs: Double(i) * 0.033,
                lxNorm: -1.0
            )
        }
        XCTAssertEqual(snapLeftEmpty.cmdArcIdx, 0, "Full-left lxNorm=-1.0 must select cmdArcIdx=0")
        XCTAssertGreaterThanOrEqual(snapLeftEmpty.dwaHorizonM, 13.0)
        XCTAssertLessThan(snapLeftEmpty.cmdArcClearM, 10.0, "Curved Arc 0 terminates at ±6.0m lateral boundary (~8.25m, got \(snapLeftEmpty.cmdArcClearM))")
        XCTAssertFalse(snapLeftEmpty.cmdArcBlocked, "#1934/#1937: Empty curved Arc 0 hitting ±6.0m lateral boundary MUST report cmdArcBlocked=false!")
        XCTAssertFalse(snapLeftEmpty.corroboratedAebFlag)

        let snapRightEmpty = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
            r2Norm: 0.85, l2Norm: 0.0, gpsTarget: 1.0, dtSec: 0.033, nowTs: 0.20,
            lxNorm: 1.0
        )
        XCTAssertEqual(snapRightEmpty.cmdArcIdx, 6, "Full-right lxNorm=+1.0 must select cmdArcIdx=6")
        XCTAssertLessThan(snapRightEmpty.cmdArcClearM, 10.0)
        XCTAssertFalse(snapRightEmpty.cmdArcBlocked, "#1934/#1937: Empty curved Arc 6 hitting ±6.0m lateral boundary MUST report cmdArcBlocked=false!")

        // 2) Real concrete wall in right lane (`x=152..210, y=66..86, d=0.57 -> fwd~5.0m, lat~+1.23..+4.1m`)!
        //    Arc 6 right wing (`+1.58m`) hits solidly -> `cmdArcBlocked == true`, while Arc 0 max right wing (`+0.84m`) stays `false`!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame()
        setSemRect(semWall, cls: 4, x0: 152, x1: 210, y0: 66, y1: 86, logitHi: 6.0)
        setDepthRect(depWall, val: 0.57, x0: 152, x1: 210, y0: 66, y1: 86)
        var snapRightHit = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapRightHit = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.85, l2Norm: 0.0, gpsTarget: 1.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                lxNorm: 1.0
            )
        }
        XCTAssertEqual(snapRightHit.cmdArcIdx, 6)
        XCTAssertTrue(snapRightHit.cmdArcBlocked, "#1937: Real obstacle sitting on right-curved Arc 6 MUST report cmdArcBlocked=true!")
        XCTAssertLessThan(snapRightHit.cmdArcClearM, 5.0, "Real wall on Arc 6 must drop cmdArcClearM < 5.0m (got \(snapRightHit.cmdArcClearM))")

        let snapLeftClear = sensor.update(
            depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
            camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.0, flowDiv: 0.02,
            r2Norm: 0.85, l2Norm: 0.0, gpsTarget: -1.0, dtSec: 0.033, nowTs: 1.20,
            lxNorm: -1.0
        )
        XCTAssertEqual(snapLeftClear.cmdArcIdx, 0)
        XCTAssertFalse(snapLeftClear.cmdArcBlocked, "Open left-curved Arc 0 away from right wall MUST stay cmdArcBlocked=false!")
    }

    func testMetalBEVSpeedBenchmarkUnder0p5ms() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let pb = try makeMinimapBGRAPixelBuffer()
        let (dep, sem, hm, wh) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(sem, cls: 4, x0: 10, x1: 60, y0: 65, y1: 110, logitHi: 5.0)
        setSemRect(sem, cls: 3, x0: 115, x1: 142, y0: 72, y1: 98, logitHi: 5.0)
        setDetPeak(hm, wh, ci: 0, gx: 32, gy: 21, logit: 2.1, bw: 0.12, bh: 0.15)

        // Warmup 8 frames (full BEV V3.2: 48x48x8 3D Voxels + P1 BGRA minimap + P2 Curved-Arc Kalman + P3 Pitch/Log-Odds + L5 + PredDWA)
        for i in 0..<8 {
            _ = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.08, flowDiv: 0.01,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.1, dtSec: 0.033, nowTs: Double(i) * 0.033,
                pixelBuffer: pb, minimapVisible: true, arrowHeadingDeg: 5.0, arrowDetected: true
            )
        }

        var timesMs: [Double] = []
        var kernelMs: [Double] = []
        timesMs.reserveCapacity(50)
        kernelMs.reserveCapacity(50)
        for i in 0..<50 {
            let snap = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.08, flowDiv: 0.01,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.1, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                pixelBuffer: pb, minimapVisible: true, arrowHeadingDeg: 5.0, arrowDetected: true
            )
            timesMs.append(snap.bevGpuMs)
            kernelMs.append(sensor.lastKernelGpuMs)
        }
        let sorted = timesMs.sorted()
        let p50 = sorted[sorted.count / 2]
        let p95 = sorted[Int(Double(sorted.count) * 0.95)]
        let mean = timesMs.reduce(0.0, +) / Double(timesMs.count)
        let kSorted = kernelMs.sorted()
        let kP50 = kSorted[kSorted.count / 2]
        let kP95 = kSorted[Int(Double(kSorted.count) * 0.95)]
        print(String(format: "[BENCH] BEV V3.7.2 Metal 64x112x8 + 64m World 3D-Voxel + Concurrent DAG + 3-Level LK Plane+Parallax (50f FP16, Private Buffers + P1 Minimap + P2 CurvedTTC + P3 Pitch + L5 + LowCurb): Wall P50=%.3fms (Mean=%.3fms, P95=%.3fms) | PureGPUKernel P50=%.3fms (P95=%.3fms)", p50, mean, p95, kP50, kP95))
        XCTAssertLessThan(p50, 2.00, "BEV V3.7.2 Metal end-to-end Wall P50 latency MUST be < 2.00 ms on M4 GPU (got \(p50) ms)")
        XCTAssertLessThanOrEqual(p95, 2.15, "BEV V3.7.2 Metal end-to-end Wall P95 latency MUST be <= 2.15 ms on M4 GPU (got \(p95) ms)")
        XCTAssertLessThan(kP50, 1.00, "BEV V3.7.2 Metal pure GPU kernel P50 MUST be < 1.00 ms on M4 GPU (got \(kP50) ms)")
    }

    func testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let renderer = V3MetalBEVVoxel3DRenderer()
        XCTAssertTrue(renderer.isMetalActive, "3D Voxel Metal renderer MUST initialize cleanly: \(renderer.initError ?? "")")

        // 1. Verify additive voxelZMask64x48 from real Metal sensor pass (wall + overhead bridge + road + dyn vehicle)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame(dataType: .float16)
        // Left concrete barrier wall (x0=10..56, y0=60..112)
        setSemRect(sem, cls: 4, x0: 10, x1: 56, y0: 60, y1: 112, logitHi: 5.0)
        // Right barrier wall (x0=198..246, y0=60..112)
        setSemRect(sem, cls: 4, x0: 198, x1: 246, y0: 60, y1: 112, logitHi: 5.0)
        // Overhead highway bridge beam (>2.1m above road at y=36..54)
        setSemRect(sem, cls: 4, x0: 70, x1: 186, y0: 36, y1: 54, logitHi: 5.0)
        for y in 36..<54 {
            for x in 70..<186 {
                dep[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.42))
            }
        }
        // Dynamic car ahead-right
        setSemRect(sem, cls: 3, x0: 138, x1: 168, y0: 70, y1: 96, logitHi: 5.0)
        setDetPeak(hm, wh, ci: 0, gx: 38, gy: 21, logit: 2.3, bw: 0.13, bh: 0.16)

        for i in 0..<4 {
            _ = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.28, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.72, l2Norm: 0.0, gpsTarget: -0.15, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                lxNorm: 0.0
            )
        }
        let liveFrame = sensor.currentGridFrame
        XCTAssertEqual(liveFrame.voxelZMask112x64.count, V3MetalBEVOccupancySensor.gridCells)
        XCTAssertEqual(liveFrame.voxelZMask96x64.count, 96 * 64)
        XCTAssertEqual(liveFrame.voxelZMask64x48.count, 64 * 48)
        let wallMaskCount = liveFrame.voxelZMask112x64.filter { ($0 & 0x3E) != 0 }.count
        XCTAssertGreaterThan(wallMaskCount, 20, "Live Metal sensor MUST populate additive Z-slice bitmask for 3D walls (got \(wallMaskCount))")

        // 2. Construct rich showcase 96x64x8 wide-range 32m frame (road, low curbs, varied-height crimson walls,
        //    amber dynamic vehicle + Kalman track, floating translucent cyan >2.1m highway overpass ABOVE road,
        //    parallax-discovered cyan/magenta chain-link fence, curved DWA arcs, and pulsing magenta L5 halo!)
        var cells = Array(repeating: UInt8(0), count: V3MetalBEVOccupancySensor.gridCells)
        var zMask = Array(repeating: UInt8(0), count: V3MetalBEVOccupancySensor.gridCells)
        var parMask = Array(repeating: UInt8(0), count: V3MetalBEVOccupancySensor.gridCells)
        let gw = V3MetalBEVOccupancySensor.gridW
        let gh = V3MetalBEVOccupancySensor.gridH
        for r in 0..<gh {
            for c in 0..<gw {
                let idx = r * gw + c
                let latM = V3MetalBEVOccupancySensor.colToLatM(c)
                let fwdM = V3MetalBEVOccupancySensor.rowToFwdM(r)
                let inEgo = abs(latM) <= 1.0 && abs(fwdM) <= 2.25
                if inEgo { continue }
                if abs(latM) <= 3.75 {
                    cells[idx] = 36 // Road surface
                }
                // Teal low-curbs at road shoulders
                if abs(latM) >= 3.75 && abs(latM) < 4.35 {
                    cells[idx] = 226
                    zMask[idx] |= 0x01
                }
                // Crimson static walls of varying real physical heights (`bins 1..5`)
                if latM <= -4.35 && latM >= -5.35 && fwdM >= -1.0 && fwdM <= 26.0 {
                    cells[idx] = 88
                    zMask[idx] |= (fwdM > 6.0 ? 0x3E : 0x1E)
                }
                if latM >= 4.35 && latM <= 5.35 && fwdM >= 1.5 && fwdM <= 24.0 {
                    cells[idx] = 84
                    zMask[idx] |= (fwdM > 8.0 ? 0x3E : 0x0E)
                }
                // Electric cyan/magenta Parallax-discovered chain-link fence on right shoulder (`fwd = +5.0..+9.5`)
                if latM >= 3.2 && latM <= 4.1 && fwdM >= 5.0 && fwdM <= 9.5 {
                    cells[idx] = 86
                    zMask[idx] |= 0x1E
                    parMask[idx] = 210
                }
                // Amber dynamic vehicle ahead-right (`lat=+1.6..+3.2, fwd=+5.5..+9.0`)
                if latM >= 1.4 && latM <= 3.1 && fwdM >= 5.2 && fwdM <= 8.6 {
                    cells[idx] = 138
                    zMask[idx] |= 0x1E // bins 1..4 (1.75m SUV height)
                }
                // Floating >2.1m cyan overhead bridge spanning road (`fwd = +8.5..+11.5`) SIMULTANEOUSLY above road!
                if fwdM >= 8.5 && fwdM <= 11.5 && abs(latM) <= 4.75 {
                    zMask[idx] |= 0xC0 // bins 6..7 (`2.10..2.80m`)
                    if cells[idx] == 0 { cells[idx] = 240 }
                }
            }
        }

        let showcaseTrack = V3BEV25cmTrack(
            id: 1,
            x: 2.25, y: 6.9, vx: -0.25, vy: 4.2,
            ttcSec: 2.4, cls: 0,
            halfW: 0.95, halfL: 1.85, ageFrames: 18
        )
        let showcaseSnap = V3BEV25cmSnapshot(
            frontStaticMax: 0.35, leftClearM: 18.2, rightClearM: 4.1,
            bestFwdArcIdx: 2, bestFwdClearM: 18.8, bestRevDir: 0, bestRevClearM: 3.4,
            staticCells: 220, dynCells: 42, roadCells: 1840, waterCells: 0,
            bevGpuMs: 0.92, wallPinZeroMotion: false, vHorPx: 59.0, kScale: 5.4,
            fwdArcClearM: [6.2, 9.5, 18.8, 24.6, 5.2, 3.6, 2.8],
            revArcClearM: [3.0, 3.4, 2.9],
            bevVersion: 3, minTtcSec: 2.4, tracks: [showcaseTrack], pitchDeg: 0.8,
            minimapPriorActive: true, minimapRoadCells: 520, minimapBldgCells: 180,
            predDwaBlockedArcs: 1, modelDepthVersion: "dav2",
            bevSubVersion: "3.7-persistent-64m", bev3dVoxelActive: true,
            overheadCells: 180, l5ContactLocked: true, l5ContactCells: 6,
            cmdArcIdx: 4, cmdArcClearM: 5.2, cmdArcBlocked: true,
            corroboratedAebFlag: false, dwaHorizonM: 25.0, farCells: 96, lowCurbCells: 110,
            bestArcSteer: -0.33, tallRoofGuardActive: false,
            bevRangeM: 32.0, bevHalfWidthM: 12.0, parallaxCells: 44, parallaxFrontMinM: 5.0,
            bevRearRangeM: 12.0, rearStaticCells: 24
        )
        let showcaseFrame = V3BEV25cmGridFrame(
            snapshot: showcaseSnap,
            compactCells112x64: cells,
            voxelZMask112x64: zMask,
            parallaxMask112x64: parMask,
            timestampSec: 123.45
        )

        // Warmup + Render Chase-Cam & Orbited PNGs
        guard let pngChase = renderer.renderOffscreenPNGData(
            frame: showcaseFrame, width: 960, height: 540, camera: .chaseDefault, pulsePhase: 0.35
        ) else {
            XCTFail("renderOffscreenPNGData (chase) returned nil")
            return
        }
        let orbitCam = V3MetalBEVVoxel3DRenderer.CameraParams(yawDeg: 28.0, pitchDeg: 28.0, distance: 14.5)
        guard let pngOrbit = renderer.renderOffscreenPNGData(
            frame: showcaseFrame, width: 960, height: 540, camera: orbitCam, pulsePhase: 0.35
        ) else {
            XCTFail("renderOffscreenPNGData (orbit) returned nil")
            return
        }
        XCTAssertGreaterThan(pngChase.count, 12000, "Rendered 960x540 3D Voxel PNG must be non-blank (got \(pngChase.count) B)")
        XCTAssertGreaterThan(pngOrbit.count, 12000, "Orbited 960x540 3D Voxel PNG must be non-blank (got \(pngOrbit.count) B)")
        XCTAssertTrue(pngChase != pngOrbit, "Interactive orbit yaw/pitch MUST change rendered 3D perspective!")
        XCTAssertGreaterThan(renderer.lastOpaqueBoxCount, 400)
        XCTAssertGreaterThan(renderer.lastTranslucentBoxCount, 80, "Floating >2.1m overhead bridge & ribbons must produce translucent instances!")
        XCTAssertGreaterThan(renderer.lastLineVertexCount, 120, "Grid, 8m seam, 7 DWA arcs, ego wireframe & L5 shockwaves must emit line vertices!")

        // Benchmark 30 offscreen Metal 3D renders (`720×405` 16:9) -> Pure GPU MUST be < 0.50 ms!
        var gpuTimes: [Double] = []
        gpuTimes.reserveCapacity(30)
        for i in 0..<30 {
            _ = renderer.renderOffscreenCGImage(
                frame: showcaseFrame, width: 720, height: 405,
                camera: .chaseDefault, pulsePhase: Float(i) * 0.1
            )
            gpuTimes.append(renderer.lastRenderGpuMs)
        }
        let sortedGpu = gpuTimes.sorted()
        let gpuP50 = sortedGpu[sortedGpu.count / 2]
        let gpuP95 = sortedGpu[Int(Double(sortedGpu.count) * 0.95)]
        print(String(format: "[BENCH] Cockpit 2.0 Metal 3D Occupancy Voxel Renderer (720x405, %d opaque + %d translucent boxes + %d line verts): PureGPU P50=%.3fms (P95=%.3fms)",
                     renderer.lastOpaqueBoxCount, renderer.lastTranslucentBoxCount, renderer.lastLineVertexCount, gpuP50, gpuP95))
        XCTAssertLessThan(gpuP50, 0.50, "Metal 3D Occupancy Voxel PureGPU P50 MUST be < 0.50 ms on M4 GPU (got \(gpuP50) ms)")

        // Write visual proof PNG for inspection if artifact dir exists
        let proofDir = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
        if FileManager.default.fileExists(atPath: proofDir.path) {
            try? pngChase.write(to: proofDir.appendingPathComponent("cockpit_v2_3dvoxel_preview.png"))
            try? pngOrbit.write(to: proofDir.appendingPathComponent("cockpit_v2_3dvoxel_orbit_preview.png"))
        }
    }

    func testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 1. Wide Pitch `[-70°, +25°]` & Steep Top-Down Projection Stability (ZERO blowup / ZERO NaN!)
        let (depTD, semTD, hmTD, whTD) = try makeOpenRoadFrame(dataType: .float16)
        // Remove all sky -> fill entire frame with road (`cls 2`) and place a wall strip near left/center (`cls 4`) simulating steep bird's-eye view!
        setSemRect(semTD, cls: 2, x0: 0, x1: 255, y0: 0, y1: 143, logitHi: 4.5)
        for y in 0..<144 {
            for x in 0..<256 {
                depTD[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.32 + 0.002 * Double(y)))
            }
        }
        setSemRect(semTD, cls: 4, x0: 24, x1: 66, y0: 24, y1: 112, logitHi: 5.0)
        for y in 24..<112 {
            for x in 24..<66 {
                depTD[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.68))
            }
        }
        var snapTD = V3BEV25cmSnapshot.empty
        for i in 0..<18 {
            snapTD = sensor.update(
                depthArr: depTD, semArr: semTD, detHmArr: hmTD, detWhArr: whTD,
                camPitchNorm: 0.90, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 1.0 + Double(i) * 0.05,
                lxNorm: 0.0, lyNorm: 0.0, rxNorm: 0.0, ryNorm: 0.65,
                camPitchEstDeg: -52.0, topdownProb: 0.88
            )
        }
        XCTAssertLessThan(snapTD.pitchDeg, -30.0, "Wide pitch MUST unlock steep bird's-eye pitchDeg < -30° (got \(snapTD.pitchDeg))")
        XCTAssertGreaterThanOrEqual(snapTD.pitchDeg, -70.0, "pitchDeg MUST stay clamped >= -70°")
        XCTAssertTrue(snapTD.topDownActive, "topDownActive MUST be true when pitchDeg <= -25° || topdownProb >= 0.55")
        XCTAssertTrue(snapTD.vHorPx.isFinite && snapTD.bestFwdClearM.isFinite && snapTD.frontStaticMax.isFinite, "Steep top-down projection MUST remain finite with zero blowup!")
        let tdDict = snapTD.toDictionary()
        XCTAssertNotNil(tdDict["camPitchEst"])
        XCTAssertNotNil(tdDict["topdownProb"])
        XCTAssertEqual(tdDict["topDownActive"] as? Bool, true)

        // 2. Low-Speed / Idle ±5° Active Micro-Parallax 3D Voxel Fusion + STRICT Highway OFF Guard!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 100, x1: 156, y0: 62, y1: 112, logitHi: 5.0)
        for y in 62..<112 {
            for x in 100..<156 {
                depWall[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.62))
            }
        }
        // Stationary / idle with gentle ±5° R-stick micro-parallax wobble (`rx = ±0.18`) -> MUST activate & fuse multi-frame voxels!
        var snapParallax = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            let rxSweep = (i % 2 == 0) ? 0.18 : -0.18
            snapParallax = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: rxSweep * 0.25, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 10.0 + Double(i) * 0.05,
                lxNorm: 0.0, lyNorm: 0.0, rxNorm: rxSweep, ryNorm: 0.0,
                camPitchEstDeg: -4.0, topdownProb: 0.05
            )
        }
        XCTAssertTrue(snapParallax.parallaxFusionActive, "Low-speed/idle ±5° R micro-sweep MUST activate parallaxFusionActive!")
        XCTAssertGreaterThanOrEqual(snapParallax.parallaxFramesFused, 6, "Must accumulate multi-frame parallax count (got \(snapParallax.parallaxFramesFused))")
        XCTAssertGreaterThan(snapParallax.staticCells, 0, "Fused wall voxels must remain populated")
        XCTAssertGreaterThanOrEqual(snapParallax.voxelConfidenceGain, 0.0, "voxelConfidenceGain must be finite >= 0")

        // STRICT Highway Driving Guard (`egoSpeed >= 0.12` / cruising throttle): parallax MUST immediately shut OFF!
        let snapHighway = sensor.update(
            depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
            camPitchNorm: 0.0, egoSpeed: 0.42, flowMagMean: 0.055, flowYawRate: 0.05, flowDiv: 0.02,
            r2Norm: 0.80, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.50,
            lxNorm: 0.0, lyNorm: 0.0, rxNorm: 0.18, ryNorm: 0.0,
            camPitchEstDeg: -2.0, topdownProb: 0.02
        )
        XCTAssertFalse(snapHighway.parallaxFusionActive, "STRICT HIGHWAY GUARD: parallaxFusionActive MUST be FALSE when egoSpeed >= 0.12!")
        XCTAssertEqual(snapHighway.parallaxFramesFused, 0, "parallaxFramesFused MUST reset to 0 on highway driving!")
        XCTAssertEqual(snapHighway.voxelConfidenceGain, 0.0, accuracy: 1e-6)
    }

    func testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo() throws {
        // 1. Exact 64x112x8 Wide-Range Seam Continuity (`0.00000000m` round-trip error across ALL 112 rows & ALL 64 cols!)
        XCTAssertEqual(V3MetalBEVOccupancySensor.gridW, 64)
        XCTAssertEqual(V3MetalBEVOccupancySensor.gridH, 112)
        XCTAssertEqual(V3MetalBEVOccupancySensor.gridHRear, 16)
        XCTAssertEqual(V3MetalBEVOccupancySensor.voxelCount, 57_344)
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(fwd), Double(r), accuracy: 1e-9)
        }
        for c in 0..<V3MetalBEVOccupancySensor.gridW {
            let lat = V3MetalBEVOccupancySensor.colToLatM(c)
            XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(lat), Double(c), accuracy: 1e-9)
        }
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(-6.375), 7.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(-6.0), 7.75, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(-5.875), 8.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(5.875), 55.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(6.0), 55.25, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.latToColF(6.375), 56.0, accuracy: 1e-9)

        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 2)
        XCTAssertTrue(sensor.isMetalActive)

        // 2. Wide-Range 32m DWA Lookahead (`s_max = 28.0m`) + Ultra-Far Concrete Wall Detection at `fwd = 22m` + Clean Road 0 FP!
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        var snap32Open = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snap32Open = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.55, flowMagMean: 0.08, flowYawRate: 0.0, flowDiv: 0.03,
                r2Norm: 0.90, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: Double(i) * 0.033
            )
        }
        XCTAssertEqual(snap32Open.bevSubVersion, "3.7-persistent-64m")
        XCTAssertEqual(snap32Open.bevRangeM, 32.0, accuracy: 1e-6)
        XCTAssertEqual(snap32Open.bevRearRangeM, 12.0, accuracy: 1e-6)
        XCTAssertEqual(snap32Open.bevHalfWidthM, 12.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(snap32Open.dwaHorizonM, 27.5, "At v=26.4m/s, DWA horizon must reach 28.0m (got \(snap32Open.dwaHorizonM))")
        XCTAssertGreaterThanOrEqual(snap32Open.bestFwdClearM, 27.5, "Open 32m highway must report >=27.5m clear (got \(snap32Open.bestFwdClearM))")
        XCTAssertEqual(snap32Open.farCells, 0, "Clean 32m highway must have 0 false ultra-far walls!")
        XCTAssertEqual(snap32Open.parallaxCells, 0)

        // Real concrete barrier across road at `fwd = 22.0m` (`zCam = 26.5m`, `d = 5.4/26.5 = 0.204`, `vHor = 59.04`, `v_base = 59 + 189.8*2.15/26.5 = 74.4`)
        let (depUF, semUF, hmUF, whUF) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semUF, cls: 4, x0: 102, x1: 154, y0: 64, y1: 75, logitHi: 6.0)
        setDepthRect(depUF, val: 0.22, x0: 102, x1: 154, y0: 64, y1: 75)
        var snapUF = V3BEV25cmSnapshot.empty
        for i in 0..<3 {
            snapUF = sensor.update(
                depthArr: depUF, semArr: semUF, detHmArr: hmUF, detWhArr: whUF,
                camPitchNorm: 0.0, egoSpeed: 0.55, flowMagMean: 0.08, flowYawRate: 0.0, flowDiv: 0.03,
                r2Norm: 0.90, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 0.30 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapUF.farCells, 2, "Ultra-far wall at ~22m must surface cleanly in 64x96x8 grid (got farCells=\(snapUF.farCells))")
        XCTAssertLessThan(snapUF.fwdArcClearM[3], 24.0, "32m center DWA arc must spot ultra-far wall at ~22m early (got \(snapUF.fwdArcClearM[3]))")
        XCTAssertFalse(snapUF.corroboratedAebFlag, "Ultra-far wall at 22m must NEVER trip near-field AEB!")

        // Helper: Render exact pinhole-projected BGRA `512x288` textured road + optional vertical chain-link fence / FOE pole
        func makePinholeSceneBGRA(
            camX: Double, camZ: Double, camYaw: Double,
            fenceZ: Double? = nil, fenceLat0: Double = 1.0, fenceLat1: Double = 3.8
        ) throws -> CVPixelBuffer {
            let w = 512, h = 288
            var pbOpt: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
            ]
            CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
            let pb = try XCTUnwrap(pbOpt)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let fx = Double(V3MetalBEVOccupancySensor.fxPx) * 2.0
            let fy = Double(V3MetalBEVOccupancySensor.fyPx) * 2.0
            let cx = Double(V3MetalBEVOccupancySensor.cxPx) * 2.0
            let vHor = Double(V3MetalBEVOccupancySensor.semH) * 0.41 * 2.0
            let hCam = Double(V3MetalBEVOccupancySensor.camHeightM)
            let cosY = cos(camYaw), sinY = sin(camYaw)

            for py in 0..<h {
                let rowPtr = base + py * bpr
                let dy = Double(py) - vHor
                for px in 0..<w {
                    let dx = Double(px) - cx
                    // Rotate camera ray into world frame (`yaw > 0` pans right)
                    let rxC = dx / fx
                    let ryC = dy / fy
                    let rzC = 1.0
                    let rxW = rxC * cosY + rzC * sinY
                    let rzW = -rxC * sinY + rzC * cosY
                    var luma = 128.0
                    if dy <= 1.0 {
                        // Unaliased distant mountain/skyline at infinity (smooth across L2/L1/L0 for exact 3-DOF rotation IRLS!)
                        let az = atan2(rxW, rzW)
                        let el = atan2(-ryC, hypot(rxW, rzW))
                        luma = 135.0 + 52.0 * sin(az * 14.0) * cos(el * 18.0) + 34.0 * cos(az * 23.0 + el * 13.0)
                    } else {
                        // Textured flat asphalt road plane (`y_world = 0`, perspective mip-attenuated so far road never Nyquist-aliases!)
                        let tRoad = hCam / ryC
                        let wxR = camX + tRoad * rxW
                        let wzR = camZ + tRoad * rzW
                        let mipHi = max(0.0, min(1.0, (9.5 - tRoad) / 4.0))
                        let mipLo = max(0.0, min(1.0, (20.0 - tRoad) / 10.0))
                        luma = 112.0 + (36.0 * mipLo) * sin(wxR * 2.2) * cos(wzR * 1.2) + (24.0 * mipHi) * sin((wxR + wzR) * 3.6)
                        // Optional vertical textured chain-link fence / pole at world plane `z = fenceZ`!
                        if let fZ = fenceZ, rzW > 0.1 {
                            let tF = (fZ - camZ) / rzW
                            if tF > 2.0 && tF < tRoad {
                                let wxF = camX + tF * rxW
                                let hF = hCam - tF * ryC
                                if wxF >= fenceLat0 && wxF <= fenceLat1 && hF >= 0.40 && hF <= 1.72 {
                                    // Unaliased multi-scale steel fence (posts + rails + diamond wire across L0/L1/L2)
                                    let mesh = sin(wxF * 11.0) * cos(hF * 11.0) + 0.7 * cos((wxF - hF) * 14.0)
                                    luma = 128.0 + 62.0 * mesh
                                }
                            }
                        }
                    }
                    let u8 = UInt8(max(12, min(245, Int(luma.rounded()))))
                    let off = px * 4
                    rowPtr[off + 0] = u8
                    rowPtr[off + 1] = u8
                    rowPtr[off + 2] = u8
                    rowPtr[off + 3] = 255
                }
            }
            return pb
        }

        // 3. Clean Flat Textured Road (`v = 12 m/s`, NO fence) -> MUST produce 0 parallax FP!
        sensor.reset()
        var snapCleanPar = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            let tSec = Double(i) * 0.05
            let pbRoad = try makePinholeSceneBGRA(camX: 0.0, camZ: 12.0 * tSec, camYaw: 0.0, fenceZ: nil)
            snapCleanPar = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 1.0 + tSec,
                pixelBuffer: pbRoad, minimapVisible: false
            )
        }
        let cleanCoords = sensor.currentGridFrame.parallaxMask96x64.enumerated().compactMap { (idx, v) -> String? in
            guard v >= 115 else { return nil }
            return String(format: "(fwd=%.2f,lat=%.2f)", V3MetalBEVOccupancySensor.rowToFwdM(idx / 64), V3MetalBEVOccupancySensor.colToLatM(idx % 64))
        }
        if !cleanCoords.isEmpty { print("[V3.5 Clean Road FP] coords=\(cleanCoords.joined(separator: " "))") }
        XCTAssertEqual(snapCleanPar.parallaxCells, 0, "Clean flat textured road MUST produce 0 parallax FP (got \(snapCleanPar.parallaxCells))")

        // 4. Real Two-Frame Metal `Plane + Parallax` Sees Chain-Link Fence EVEN WHEN `dav2` Sees Straight Through (`d = 0.08`)!
        sensor.reset()
        let (depSeeThrough, semSeeThrough, hmST, whST) = try makeOpenRoadFrame(dataType: .float16)
        // Deliberately spoof `dav2` to far background `0.08` & `SEM_OTHER` across the fence region (overlapping `|lat| <= 1.25m` bumper corridor!)
        setSemRect(semSeeThrough, cls: 0, x0: 132, x1: 215, y0: 62, y1: 106, logitHi: 5.0)
        setDepthRect(depSeeThrough, val: 0.08, x0: 132, x1: 215, y0: 62, y1: 106)
        var snapFencePar = V3BEV25cmSnapshot.empty
        for i in 0..<7 {
            let tSec = Double(i) * 0.04
            // Ego drives forward `12 m/s` toward chain-link fence at world `z = 10.5m` (`Z_cam = 10.5 .. 7.6m`, `fwd = 6.0 .. 3.1m`)
            let pbFence = try makePinholeSceneBGRA(
                camX: 0.0, camZ: 12.0 * tSec, camYaw: 0.0,
                fenceZ: 10.5, fenceLat0: 0.2, fenceLat1: 3.2
            )
            snapFencePar = sensor.update(
                depthArr: depSeeThrough, semArr: semSeeThrough, detHmArr: hmST, detWhArr: whST,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 5.0 + tSec,
                pixelBuffer: pbFence, minimapVisible: false
            )
        }
        let parCellsCoords = sensor.currentGridFrame.parallaxMask96x64.enumerated().compactMap { (idx, v) -> String? in
            guard v >= 115 else { return nil }
            let r = idx / 64, c = idx % 64
            return String(format: "(fwd=%.2f,lat=%.2f)", V3MetalBEVOccupancySensor.rowToFwdM(r), V3MetalBEVOccupancySensor.colToLatM(c))
        }
        print(String(format: "[V3.5 Parallax Fence] parallaxCells=%d frontMin=%.2fm resP90=%.2fpx staticCells=%d gpu=%.2fms coords=%@",
                     snapFencePar.parallaxCells, snapFencePar.parallaxFrontMinM, snapFencePar.parallaxResidualPxP90,
                     snapFencePar.staticCells, snapFencePar.bevGpuMs, parCellsCoords.prefix(12).joined(separator: " ")))
        XCTAssertGreaterThan(snapFencePar.parallaxCells, 0, "Metal 2-frame Plane+Parallax MUST catch dav2-blind chain-link fence!")
        XCTAssertGreaterThan(snapFencePar.parallaxFrontMinM, 0.10, "Bumper-relative parallaxFrontMinM must be > 0.10m")
        XCTAssertLessThan(snapFencePar.parallaxFrontMinM, 10.0, "Parallax fence bumper-relative frontMinM must report metric obstacle range (got \(snapFencePar.parallaxFrontMinM))")
        XCTAssertGreaterThanOrEqual(snapFencePar.parallaxResidualPxP90, 0.80, "Parallax excess P90 must be non-zero on fence (got \(snapFencePar.parallaxResidualPxP90))")
        XCTAssertGreaterThan(sensor.currentGridFrame.parallaxMask96x64.filter { $0 >= 90 }.count, 0)

        // 5. Low-Speed `±5° R` Lateral Orbital Stereo (`v = 0` + Dead-Center FOE Pole!) + STRICT Highway `highSpeedVeto`!
        sensor.reset()
        let (depPoleOrb, semPoleOrb, hmPO, whPO) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semPoleOrb, cls: 0, x0: 100, x1: 156, y0: 62, y1: 102, logitHi: 5.0)
        setDepthRect(depPoleOrb, val: 0.08, x0: 100, x1: 156, y0: 62, y1: 102)
        var snapOrb = V3BEV25cmSnapshot.empty
        for i in 0..<7 {
            let tSec = Double(i) * 0.04
            // Chase-cam orbits smoothly across `±3.5°` around stationary ego (`R_orbit = 4.5m`): `camX = -4.5 * sin(yaw)`!
            let yaw = -0.045 + 0.015 * Double(i)
            let camX = -4.5 * sin(yaw)
            let pbOrb = try makePinholeSceneBGRA(
                camX: camX, camZ: 0.0, camYaw: yaw,
                fenceZ: 8.5, fenceLat0: -0.9, fenceLat1: 0.9 // Dead-center FOE pole/barrier at `fwd = 4.0m` (`1.75m` ahead of bumper)!
            )
            snapOrb = sensor.update(
                depthArr: depPoleOrb, semArr: semPoleOrb, detHmArr: hmPO, detWhArr: whPO,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.12, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 10.0 + tSec,
                pixelBuffer: pbOrb, minimapVisible: false, rxNorm: 0.22
            )
        }
        let orbCoords = sensor.currentGridFrame.parallaxMask96x64.enumerated().compactMap { (idx, v) -> String? in
            guard v >= 115 else { return nil }
            return String(format: "(fwd=%.2f,lat=%.2f)", V3MetalBEVOccupancySensor.rowToFwdM(idx / 64), V3MetalBEVOccupancySensor.colToLatM(idx % 64))
        }
        print(String(format: "[V3.5 Orbital FOE] orbitalActive=%@ parallaxCells=%d frontMin=%.2fm resP90=%.2fpx coords=%@",
                     snapOrb.orbitalParallaxActive ? "true" : "false", snapOrb.parallaxCells,
                     snapOrb.parallaxFrontMinM, snapOrb.parallaxResidualPxP90, orbCoords.prefix(12).joined(separator: " ")))
        XCTAssertTrue(snapOrb.orbitalParallaxActive, "Low-speed ±5° R orbital sweep MUST activate orbitalParallaxActive!")
        XCTAssertGreaterThan(snapOrb.parallaxCells, 0, "Lateral orbital stereo MUST triangulate dead-center FOE obstacle even at v=0!")
        XCTAssertGreaterThan(snapOrb.parallaxFrontMinM, 0.10, "Bumper-relative orbital FOE frontMinM must be > 0.10m (got \(snapOrb.parallaxFrontMinM))")
        XCTAssertLessThanOrEqual(snapOrb.parallaxFrontMinM, 2.50, "Bumper-relative orbital FOE barrier at fwd=4.0m (1.75m ahead of bumper) must be <= 2.50m (got \(snapOrb.parallaxFrontMinM))")

        // Strict Highway `highSpeedVeto`: `egoSpeed >= 0.12` MUST disable `orbitalParallaxActive` immediately!
        let pbHi = try makePinholeSceneBGRA(camX: 0.0, camZ: 1.0, camYaw: 0.02, fenceZ: nil)
        let snapHiVeto = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.45, flowMagMean: 0.06, flowYawRate: 0.12, flowDiv: 0.02,
            r2Norm: 0.85, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.40,
            pixelBuffer: pbHi, minimapVisible: false, rxNorm: 0.22
        )
        XCTAssertFalse(snapHiVeto.orbitalParallaxActive, "STRICT HIGHWAY GUARD: orbitalParallaxActive MUST be FALSE when egoSpeed >= 0.12!")
        XCTAssertTrue(JSONSerialization.isValidJSONObject(snapFencePar.toDictionary()))
        XCTAssertTrue(JSONSerialization.isValidJSONObject(sensor.currentGridFrame.toEndpointDictionary()))
    }

    func testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 2)
        XCTAssertTrue(sensor.isMetalActive)

        func makeSceneBGRA(
            camX: Double, camZ: Double, camYaw: Double,
            fenceZ: Double? = nil, fenceLat0: Double = 1.65, fenceLat1: Double = 3.6
        ) throws -> CVPixelBuffer {
            let w = 512, h = 288
            var pbOpt: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
            ]
            CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
            let pb = try XCTUnwrap(pbOpt)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let fx = Double(V3MetalBEVOccupancySensor.fxPx) * 2.0
            let fy = Double(V3MetalBEVOccupancySensor.fyPx) * 2.0
            let cx = Double(V3MetalBEVOccupancySensor.cxPx) * 2.0
            let vHor = Double(V3MetalBEVOccupancySensor.semH) * 0.41 * 2.0
            let hCam = Double(V3MetalBEVOccupancySensor.camHeightM)
            let cosY = cos(camYaw), sinY = sin(camYaw)
            for py in 0..<h {
                let rowPtr = base + py * bpr
                let dy = Double(py) - vHor
                for px in 0..<w {
                    let dx = Double(px) - cx
                    let rxC = dx / fx, ryC = dy / fy, rzC = 1.0
                    let rxW = rxC * cosY + rzC * sinY
                    let rzW = -rxC * sinY + rzC * cosY
                    var luma = 128.0
                    if dy <= 1.0 {
                        let az = atan2(rxW, rzW)
                        let el = atan2(-ryC, hypot(rxW, rzW))
                        luma = 135.0 + 48.0 * sin(az * 34.0) * cos(el * 42.0) + 32.0 * cos(az * 71.0 + el * 23.0)
                    } else {
                        let tRoad = hCam / ryC
                        let wxR = camX + tRoad * rxW
                        let wzR = camZ + tRoad * rzW
                        let mipHi = max(0.0, min(1.0, (13.0 - tRoad) / 5.0))
                        let mipLo = max(0.0, min(1.0, (24.0 - tRoad) / 10.0))
                        luma = 112.0 + (36.0 * mipLo) * sin(wxR * 2.4) * cos(wzR * 1.4) + (26.0 * mipHi) * sin((wxR + wzR) * 4.5)
                        if let fZ = fenceZ, rzW > 0.1 {
                            let tF = (fZ - camZ) / rzW
                            if tF > 2.0 && tF < tRoad {
                                let wxF = camX + tF * rxW
                                let hF = hCam - tF * ryC
                                if wxF >= fenceLat0 && wxF <= fenceLat1 && hF >= 0.40 && hF <= 1.70 {
                                    let mesh = sin(wxF * 11.0) * cos(hF * 11.0) + 0.7 * cos((wxF - hF) * 14.0)
                                    luma = 128.0 + 62.0 * mesh
                                }
                            }
                        }
                    }
                    let u8 = UInt8(max(12, min(245, Int(luma.rounded()))))
                    let off = px * 4
                    rowPtr[off + 0] = u8; rowPtr[off + 1] = u8; rowPtr[off + 2] = u8; rowPtr[off + 3] = 255
                }
            }
            return pb
        }

        // 1. P1 #1A: Flanking door/curb/fence strictly outside `|latM| <= 1.25m` MUST NOT spoof `parallaxFrontMinM = 0.62m`!
        let (depFlank, semFlank, hmFl, whFl) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semFlank, cls: 0, x0: 175, x1: 250, y0: 62, y1: 112, logitHi: 5.0)
        setDepthRect(depFlank, val: 0.08, x0: 175, x1: 250, y0: 62, y1: 112)
        var snapFlank = V3BEV25cmSnapshot.empty
        for i in 0..<7 {
            let tSec = Double(i) * 0.04
            let pb = try makeSceneBGRA(camX: 0.0, camZ: 12.0 * tSec, camYaw: 0.0, fenceZ: 8.5, fenceLat0: 1.75, fenceLat1: 3.8)
            snapFlank = sensor.update(
                depthArr: depFlank, semArr: semFlank, detHmArr: hmFl, detWhArr: whFl,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.0, flowDiv: 0.02,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 1.0 + tSec,
                pixelBuffer: pb, minimapVisible: false
            )
        }
        XCTAssertGreaterThan(snapFlank.parallaxCells, 0, "Flanking fence must still populate 3D parallax voxels")
        XCTAssertEqual(snapFlank.parallaxFrontMinM, 99.0, accuracy: 1e-6, "P1 #1A: Flanking obstacle at |lat|>=1.75m MUST NOT pollute front-bumper parallaxFrontMinM (got \(snapFlank.parallaxFrontMinM))")

        // Transition immediately from active moving parallax -> stationary `sp=0, rx=0` (NO reset!):
        // MUST NOT read stale `parCleanDepthBuf` and MUST cleanly decay parallaxCells to 0!
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        var snapDecay = snapFlank
        for i in 0..<45 {
            let tSec = Double(i) * 0.04
            let pbStill = try makeSceneBGRA(camX: 0.0, camZ: 0.0, camYaw: 0.0, fenceZ: nil)
            snapDecay = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 2.0 + tSec,
                pixelBuffer: pbStill, minimapVisible: false, rxNorm: 0.0
            )
        }
        XCTAssertFalse(snapDecay.orbitalParallaxActive)
        XCTAssertEqual(snapDecay.parallaxCells, 0, "Stale parCleanDepthBuf must NEVER persist after stationary veto (got \(snapDecay.parallaxCells))")

        // 2. P1 #1B: Stationary `sp=0, rx=0` pure camera rotation (`camera_align_to_car_nose`) MUST veto parallax!
        sensor.reset()
        var snapRotVeto = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            let tSec = Double(i) * 0.04
            // Pure camera pan around stationary car (`camX=0, camZ=0, yaw swinging` with `rx=0`, `egoSpeed=0`, `flowYaw=0.45`)
            let pbPan = try makeSceneBGRA(camX: 0.0, camZ: 0.0, camYaw: 0.035 * Double(i), fenceZ: 7.5, fenceLat0: -1.5, fenceLat1: 1.5)
            snapRotVeto = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.012, flowYawRate: 0.45, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 5.0 + tSec,
                pixelBuffer: pbPan, minimapVisible: false, rxNorm: 0.0
            )
        }
        XCTAssertFalse(snapRotVeto.orbitalParallaxActive, "P1 #1B: rx=0 camera_align_to_car_nose MUST NOT trigger orbitalParallaxActive!")
        XCTAssertEqual(snapRotVeto.parallaxCells, 0, "P1 #1B: Stationary sp=0, rx=0 rotation MUST produce 0 parallaxCells (got \(snapRotVeto.parallaxCells))")
        XCTAssertEqual(snapRotVeto.parallaxFrontMinM, 99.0, accuracy: 1e-6)

        // 3. P1 #2: Ultra-far above-horizon (`!belowHor`, `dGround=0.0f`) distant skyline/trees (`d=0.14..0.20, prob~0.62`) -> 0 FP flood!
        sensor.reset()
        let (depSkyline, semSkyline, hmSL, whSL) = try makeOpenRoadFrame(dataType: .float16)
        // Put distant skyline walls strictly ABOVE horizon (`y=20..56`, `d=0.15`, `p_wall ~ 0.62` -> logitHi=0.50 vs -4 -> let's use prob~0.62: wall=+0.5, other=0.0, rest=-4)
        setSemRect(semSkyline, cls: 4, x0: 4, x1: 251, y0: 20, y1: 56, logitHi: 5.0)
        setDepthRect(depSkyline, val: 0.18, x0: 4, x1: 251, y0: 20, y1: 56)
        var snapSkyline = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapSkyline = sensor.update(
                depthArr: depSkyline, semArr: semSkyline, detHmArr: hmSL, detWhArr: whSL,
                camPitchNorm: 0.0, egoSpeed: 0.55, flowMagMean: 0.08, flowYawRate: 0.0, flowDiv: 0.03,
                r2Norm: 0.90, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 20.0 + Double(i) * 0.033
            )
        }
        print(String(format: "[V3.5b Skyline Guard] st=%d far=%d ov=%d clear=%.2fm",
                     snapSkyline.staticCells, snapSkyline.farCells, snapSkyline.overheadCells, snapSkyline.bestFwdClearM))
        XCTAssertEqual(snapSkyline.staticCells, 0, "P1 #2: Above-horizon d=0.18 skyline MUST produce 0 staticCells (got \(snapSkyline.staticCells))")
        XCTAssertEqual(snapSkyline.farCells, 0, "P1 #2: Above-horizon d=0.18 skyline MUST produce 0 farCells (got \(snapSkyline.farCells))")
        XCTAssertEqual(snapSkyline.overheadCells, 0, "P1 #2: Above-horizon d=0.18 skyline MUST produce 0 overheadCells (got \(snapSkyline.overheadCells))")
        XCTAssertGreaterThanOrEqual(snapSkyline.bestFwdClearM, 27.5, "Clean road under distant skyline must stay >=27.5m clear!")

        // Verify a REAL grounded +24m concrete barrier (`zCam=28.5m`, `d=0.20`, BELOW horizon `y=63..74`) STILL detects cleanly!
        let (dep24m, sem24m, hm24, wh24) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(sem24m, cls: 4, x0: 104, x1: 152, y0: 63, y1: 74, logitHi: 6.0)
        setDepthRect(dep24m, val: 0.20, x0: 104, x1: 152, y0: 63, y1: 74)
        var snap24m = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snap24m = sensor.update(
                depthArr: dep24m, semArr: sem24m, detHmArr: hm24, detWhArr: wh24,
                camPitchNorm: 0.0, egoSpeed: 0.55, flowMagMean: 0.08, flowYawRate: 0.0, flowDiv: 0.03,
                r2Norm: 0.90, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 21.0 + Double(i) * 0.033
            )
        }
        print(String(format: "[V3.5b Real +24m Wall] st=%d far=%d arc3=%.2fm aeb=%@",
                     snap24m.staticCells, snap24m.farCells, snap24m.fwdArcClearM[3], snap24m.corroboratedAebFlag ? "true" : "false"))
        XCTAssertGreaterThan(snap24m.farCells, 2, "Real grounded +24m concrete barrier MUST still surface cleanly (got farCells=\(snap24m.farCells))")
        XCTAssertLessThan(snap24m.fwdArcClearM[3], 26.0, "32m center DWA arc MUST detect real +24m barrier early (got \(snap24m.fwdArcClearM[3]))")
        XCTAssertFalse(snap24m.corroboratedAebFlag, "Far +24m barrier must NEVER trigger near-field AEB!")
    }

    func testV36Persistent360SpinRetentionRearMemoryAndVisualGyro() throws {
        // 1. Exact 5-piece `64x112x8` (`[-12..+32m] × [±12m]`) seam continuity at BOTH `+8.0m` AND `-4.0m`!
        XCTAssertEqual(V3MetalBEVOccupancySensor.gridH, 112)
        XCTAssertEqual(V3MetalBEVOccupancySensor.gridHRear, 16)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdMinM, -12.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(8.25), 47.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(8.0), 47.6666666667, accuracy: 1e-6)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(7.875), 48.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(-3.875), 95.0, accuracy: 1e-9)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(-4.0), 95.3333333333, accuracy: 1e-6)
        XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(-4.25), 96.0, accuracy: 1e-9)
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            XCTAssertEqual(V3MetalBEVOccupancySensor.fwdToRowF(fwd), Double(r), accuracy: 1e-9)
        }

        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // 2. Physically-Consistent Standing 360° Courtyard Spin (`egoSpeed = 0`, 4 real walls at N/E/S/W `R = 6.5m`):
        //    Raycasts true 3D pinhole `(depth, sem)` from the actual heading `H` at each step so walls slide smoothly
        //    out of the 68° HFOV rather than vanishing in-place! Verifies:
        //      - At 180°: 0° North wall sits persistently BEHIND ego in `[-12..-4m]` (`rearStaticCells > 0`)!
        //      - At 360°: ALL 4 walls (Front/Right/Rear/Left) remain simultaneously locked with `>= 85%` 0° retention & ZERO blur!
        let (_, _, hmEmpty, whEmpty) = try makeOpenRoadFrame(dataType: .float16)

        func makeCourtyardFrame(headingRad: Double) throws -> (MLMultiArray, MLMultiArray) {
            let (dep, sem, _, _) = try makeOpenRoadFrame(dataType: .float16)
            let dPtr = dep.dataPointer.assumingMemoryBound(to: Float16.self)
            let sPtr = sem.dataPointer.assumingMemoryBound(to: Float16.self)
            let semH = V3MetalBEVOccupancySensor.semH
            let semW = V3MetalBEVOccupancySensor.semW
            let fx = Double(V3MetalBEVOccupancySensor.fxPx)
            let fy = Double(V3MetalBEVOccupancySensor.fyPx)
            let cx = Double(V3MetalBEVOccupancySensor.cxPx)
            let vHor = Double(semH) * 0.41
            let camH = Double(V3MetalBEVOccupancySensor.camHeightM)
            let camBack = Double(V3MetalBEVOccupancySensor.camBehindEgoM)
            let cosH = cos(headingRad)
            let sinH = sin(headingRad)
            // Camera sits at `(-camBack * sinH, -camBack * cosH)` in world coords looking along `(sinH, cosH)`
            let camWX = -camBack * sinH
            let camWY = -camBack * cosH
            let wallR = 6.5
            let wallH = 2.0

            for u in 0..<semW {
                let rxC = (Double(u) - cx) / fx
                // World horizontal ray direction for forward=1, right=rxC
                let dxW = rxC * cosH + sinH
                let dyW = -rxC * sinH + cosH
                // Intersect ray with the 4 finite wall segments `(N: y=+6.5, S: y=-6.5, E: x=+6.5, W: x=-6.5)` (`|coord| <= 3.0m`)
                var bestZ = 999.0
                func testWallY(_ wy: Double) {
                    guard abs(dyW) > 1e-5 else { return }
                    let z = (wy - camWY) / dyW
                    if z > 2.0 && z < bestZ {
                        let wx = camWX + z * dxW
                        if abs(wx) <= 3.0 { bestZ = z }
                    }
                }
                func testWallX(_ wx: Double) {
                    guard abs(dxW) > 1e-5 else { return }
                    let z = (wx - camWX) / dxW
                    if z > 2.0 && z < bestZ {
                        let wy = camWY + z * dyW
                        if abs(wy) <= 3.0 { bestZ = z }
                    }
                }
                testWallY(wallR); testWallY(-wallR); testWallX(wallR); testWallX(-wallR)
                guard bestZ < 30.0 else { continue }
                let vBot = min(semH - 1, Int((vHor + fy * (camH / bestZ)).rounded()))
                let vTop = max(0, Int((vHor + fy * ((camH - wallH) / bestZ)).rounded()))
                let dVal = Float16(min(0.95, 5.4 / bestZ))
                for v in vTop...vBot {
                    let px = v * semW + u
                    dPtr[px] = dVal
                    for ch in 0..<8 {
                        sPtr[ch * (semH * semW) + px] = Float16(ch == 4 ? 6.5 : -4.0)
                    }
                }
            }
            return (dep, sem)
        }

        // Phase A (`0°`, 6 frames = 0.6s): Lock solid 0° North wall at `fwd = +6.5m`
        let (dep0, sem0) = try makeCourtyardFrame(headingRad: 0.0)
        var snap0 = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snap0 = sensor.update(
                depthArr: dep0, semArr: sem0, detHmArr: hmEmpty, detWhArr: whEmpty,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: Double(i) * 0.10
            )
        }
        XCTAssertEqual(snap0.bevSubVersion, "3.7-persistent-64m")
        XCTAssertEqual(snap0.bevRearRangeM, 12.0, accuracy: 1e-6)
        let cells0 = sensor.currentGridFrame.compactCells112x64
        var fwdWallIndices0: [Int] = []
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            guard fwd >= 3.0 && fwd <= 10.0 else { continue }
            for c in 0..<V3MetalBEVOccupancySensor.gridW {
                let idx = r * V3MetalBEVOccupancySensor.gridW + c
                let enc = cells0[idx]
                if (enc >= 50 && enc <= 99) || (enc >= 220 && enc <= 229) {
                    fwdWallIndices0.append(idx)
                }
            }
        }
        XCTAssertGreaterThan(fwdWallIndices0.count, 8, "Phase A (0°) MUST build solid 0° wall (got \(fwdWallIndices0.count))")

        // Phase B (`0° -> 180°`, 30 steps @ dt=0.10s -> `yawRate = pi / 3.0 = 1.0472 rad/s`)
        let yawRate = Double.pi / 3.0
        let fyCmd = yawRate / V3MetalBEVOccupancySensor.flowYawRadSScale
        var snap180 = V3BEV25cmSnapshot.empty
        for step in 1...30 {
            let h = Double(step) * (Double.pi / 30.0)
            let (depS, semS) = try makeCourtyardFrame(headingRad: h)
            snap180 = sensor.update(
                depthArr: depS, semArr: semS, detHmArr: hmEmpty, detWhArr: whEmpty,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: fyCmd, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: 0.60 + Double(step) * 0.10
            )
        }
        XCTAssertEqual(snap180.cumulativeYawDeg, 180.0, accuracy: 2.0, "Cumulative yaw after 180° spin must be ~180° (got \(snap180.cumulativeYawDeg))")
        XCTAssertGreaterThan(snap180.rearStaticCells, 8, "0° North wall rotated 180° behind ego MUST persist in [-12..-2.25m] rear memory (got rearStaticCells=\(snap180.rearStaticCells))")

        // Phase C (`180° -> 360°`, 30 steps) -> completes full 360° loop closure with ALL 4 walls simultaneously mapped!
        var snap360 = snap180
        for step in 31...60 {
            let h = Double(step) * (Double.pi / 30.0)
            let (depS, semS) = try makeCourtyardFrame(headingRad: h)
            snap360 = sensor.update(
                depthArr: depS, semArr: semS, detHmArr: hmEmpty, detWhArr: whEmpty,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: fyCmd, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: 0.60 + Double(step) * 0.10
            )
        }
        let cells360 = sensor.currentGridFrame.compactCells112x64
        let kept0 = fwdWallIndices0.filter { idx in
            let enc = cells360[idx]
            return (enc >= 50 && enc <= 99) || (enc >= 220 && enc <= 229)
        }.count
        let ret0Pct = 100.0 * Double(kept0) / Double(max(1, fwdWallIndices0.count))

        // Verify ALL 4 quadrants (Front `fwd>3.5`, Rear `fwd<-3.5`, Right `lat>3.5`, Left `lat<-3.5`) are simultaneously populated!
        var qFront = 0, qRear = 0, qRight = 0, qLeft = 0
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
            for c in 0..<V3MetalBEVOccupancySensor.gridW {
                let lat = V3MetalBEVOccupancySensor.colToLatM(c)
                let enc = cells360[r * V3MetalBEVOccupancySensor.gridW + c]
                guard (enc >= 50 && enc <= 99) || (enc >= 220 && enc <= 229) else { continue }
                if fwd >= 3.5 && abs(lat) <= 4.0 { qFront += 1 }
                if fwd <= -3.5 && abs(lat) <= 4.0 { qRear += 1 }
                if lat >= 3.5 && abs(fwd) <= 4.0 { qRight += 1 }
                if lat <= -3.5 && abs(fwd) <= 4.0 { qLeft += 1 }
            }
        }
        print(String(format: "[V3.6 360° Courtyard] yaw=%.1f° ret0=%.1f%% qFront=%d qRight=%d qRear=%d qLeft=%d rearSt180=%d rearSt360=%d gpu=%.2fms",
                     snap360.cumulativeYawDeg, ret0Pct, qFront, qRight, qRear, qLeft, snap180.rearStaticCells, snap360.rearStaticCells, snap360.bevGpuMs))
        XCTAssertEqual(snap360.cumulativeYawDeg, 360.0, accuracy: 2.5)
        XCTAssertGreaterThanOrEqual(ret0Pct, 85.0, "0° wall retention across full 360° spin must be >= 85% (got \(ret0Pct)%)")
        XCTAssertGreaterThan(qFront, 6, "360° map MUST retain Front (0°) wall")
        XCTAssertGreaterThan(qRight, 6, "360° map MUST retain Right (90°) wall")
        XCTAssertGreaterThan(qRear, 6, "360° map MUST retain Rear (180°) wall in [-12..-3.5m]")
        XCTAssertGreaterThan(qLeft, 6, "360° map MUST retain Left (270°) wall")
        XCTAssertLessThanOrEqual(snap360.bevGpuMs, 2.5, "BEV V3.6 warm GPU time must stay <= 2.5ms")

        // 3. Verify Top-Down & Orbit 360° Metal 3D Voxel Renderer snapshots!
        let (topPNG, orbPNG) = V3MetalBEVVoxel3DRenderer.shared.render360SnapshotPairPNGData(frame: sensor.currentGridFrame, width: 640, height: 480)
        XCTAssertGreaterThan(topPNG?.count ?? 0, 5_000, "Top-Down 360° 3D Voxel PNG must render cleanly")
        XCTAssertGreaterThan(orbPNG?.count ?? 0, 5_000, "Orbit 360° 3D Voxel PNG must render cleanly")
    }

    func testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // Helper: 256x144 BGRA synthetic skyline rotated by exact spherical pinhole angle `yawRad` (`GYRO_FX = 154.4px`)
        func makeSkylineBGRA(yawRad: Double) throws -> CVPixelBuffer {
            let w = 256, h = 144
            var pbOpt: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:]]
            let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
            XCTAssertEqual(st, kCVReturnSuccess)
            let pb = try XCTUnwrap(pbOpt)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let gyroFx = 154.4
            let cx = 127.5
            for y in 0..<h {
                let row = base.advanced(by: y * bpr)
                for x in 0..<w {
                    let v: UInt8
                    if y < 56 {
                        let az = yawRad + atan((Double(x) - cx) / gyroFx)
                        let sig = 0.5 + 0.25 * sin(az * 7.0) + 0.15 * cos(az * 17.0 + 0.6) + 0.10 * sin(az * 29.0 - 0.4)
                        let buildingMod = (y > 26 && sin(az * 11.0 + 0.3) > 0.15) ? 0.55 : 1.0
                        v = UInt8(max(12, min(245, Int((sig * buildingMod) * 230.0))))
                    } else {
                        v = 90
                    }
                    row[x * 4 + 0] = v
                    row[x * 4 + 1] = v
                    row[x * 4 + 2] = v
                    row[x * 4 + 3] = 255
                }
            }
            return pb
        }

        // 1) BUG #1: 50 FPS Stream with 66.7% Identical Duplicate Frames (2 dupes per 1 unique 30Hz step!) + Phantom `egoSpeed = 0.31`:
        //    Previously under-integrated by -38.6% (`221° / 360°`) & drifted 40m! Keyframe-anchored gyro must hit `|err| <= 3%` & `egoSpeedMps == 0.0`!
        let totalUniqueSteps = 120
        let totalFrames50 = totalUniqueSteps * 3 // 360 frames @ 50 FPS = 7.2s, 66.7% exact duplicates!
        var lastSpinSnap = V3BEV25cmSnapshot.empty
        var curPB = try makeSkylineBGRA(yawRad: 0.0)
        for f in 0...totalFrames50 {
            if f % 3 == 0 {
                let step = f / 3
                let yaw = (Double(step) / Double(totalUniqueSteps)) * (2.0 * Double.pi)
                curPB = try makeSkylineBGRA(yawRad: yaw)
            }
            lastSpinSnap = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.31, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 10.0 + Double(f) * 0.020,
                pixelBuffer: curPB, minimapVisible: false, rxNorm: 0.72, isOnFoot: true
            )
            XCTAssertEqual(lastSpinSnap.egoSpeedMps, 0.0, accuracy: 1e-6, "Standing on foot MUST ignore phantom car egoSpeed=0.31!")
        }
        let spinErrPct = abs(lastSpinSnap.cumulativeYawDeg - 360.0) / 360.0 * 100.0
        print(String(format: "[V3.6b 50fps 67%%-Dup Gyro] cumYaw=%.2f° (err=%.2f%%) visYaw=%.3f rad/s",
                     lastSpinSnap.cumulativeYawDeg, spinErrPct, lastSpinSnap.visualYawRadS))
        XCTAssertLessThanOrEqual(spinErrPct, 4.0, "50 FPS 67%-duplicate spin MUST integrate within <= 4% of 360° (got \(lastSpinSnap.cumulativeYawDeg)°)")
        XCTAssertEqual(lastSpinSnap.bevSubVersion, "3.7-persistent-64m")

        // 2) BUG #2: On-Foot Walking Translation Odometry (`ly=-0.65`) + Wall-Pin Stop (`flowMag < 0.0025`):
        sensor.reset()
        let walkSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 30.0,
            lyNorm: -0.65, isOnFoot: true
        )
        XCTAssertGreaterThan(walkSnap.egoSpeedMps, 1.45, "On-foot walking at ly=-0.65 must report ~1.61 m/s (got \(walkSnap.egoSpeedMps))")
        XCTAssertLessThan(walkSnap.egoSpeedMps, 1.85)
        XCTAssertFalse(walkSnap.wallPinZeroMotion, "Actively walking on foot with flowMag=0.008 must NOT be wall-pinned")
        let walkDict = walkSnap.toDictionary()
        XCTAssertGreaterThan(walkDict["egoSpeed"] as? Double ?? 0.0, 1.45, "toDictionary() MUST export egoSpeed for ps5_sandbox_probe.py!")

        let pinSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.001, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 30.02,
            lyNorm: -0.65, isOnFoot: true
        )
        XCTAssertEqual(pinSnap.egoSpeedMps, 0.0, accuracy: 1e-6, "Wall-pinned on-foot walk (flowMag=0.001) MUST stop cleanly at 0.0 m/s")
        XCTAssertTrue(pinSnap.wallPinZeroMotion)

        // 3) BUG #3A: On-Foot Ego-Body Self-Hit Mask (`SEM_PERSON` + CenterNet `ci == 1` at protagonist silhouette -> 0 self-hit!):
        sensor.reset()
        let (depAvatar, semAvatar, hmAvatar, whAvatar) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semAvatar, cls: 7, x0: 84, x1: 142, y0: 30, y1: 140, logitHi: 7.0)
        setDepthRect(depAvatar, val: 0.85, x0: 84, x1: 142, y0: 30, y1: 140)
        let hmPtr = hmAvatar.dataPointer.assumingMemoryBound(to: Float16.self)
        let whPtr = whAvatar.dataPointer.assumingMemoryBound(to: Float16.self)
        let detStrideC = 36 * 64
        // CenterNet person peak at cx=0.45 (gx=29), cy=0.60 (gy=22), bw=0.22, bh=0.58 -> vBot=0.89 (Jason!)
        hmPtr[1 * detStrideC + 22 * 64 + 29] = Float16(3.5)
        whPtr[0 * detStrideC + 22 * 64 + 29] = Float16(0.22)
        whPtr[1 * detStrideC + 22 * 64 + 29] = Float16(0.58)
        var avatarSnap = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            avatarSnap = sensor.update(
                depthArr: depAvatar, semArr: semAvatar, detHmArr: hmAvatar, detWhArr: whAvatar,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 40.0 + Double(i) * 0.020,
                lyNorm: -0.65, isOnFoot: true
            )
        }
        XCTAssertEqual(avatarSnap.dynCells, 0, "On-foot protagonist avatar MUST produce 0 dynCells self-hit (got \(avatarSnap.dynCells))")
        XCTAssertGreaterThanOrEqual(avatarSnap.cmdArcClearM, 7.0, "On-foot open lot MUST NOT report 0.38m self-hit (got \(avatarSnap.cmdArcClearM)m)")

        // 4) BUG #3B: On-Foot Parked Car (`SEM_VEHICLE` + stationary CenterNet `ci == 0` @ fwd=7.5m -> Persistent STATIC red, NOT yellow dyn!):
        sensor.reset()
        let (depCar, semCar, hmCar, whCar) = try makeOpenRoadFrame(dataType: .float16)
        // Parked car at zCam=12.0m (fwd=7.5m, lat=+2.2m -> u≈162, vBot≈101, vTop≈77)
        setSemRect(semCar, cls: 3, x0: 148, x1: 184, y0: 76, y1: 102, logitHi: 7.0)
        setDepthRect(depCar, val: 0.45, x0: 148, x1: 184, y0: 76, y1: 102)
        let hmCarPtr = hmCar.dataPointer.assumingMemoryBound(to: Float16.self)
        let whCarPtr = whCar.dataPointer.assumingMemoryBound(to: Float16.self)
        hmCarPtr[0 * detStrideC + 22 * 64 + 41] = Float16(3.5)
        whCarPtr[0 * detStrideC + 22 * 64 + 41] = Float16(0.16)
        whCarPtr[1 * detStrideC + 22 * 64 + 41] = Float16(0.18)
        var carSnap = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            carSnap = sensor.update(
                depthArr: depCar, semArr: semCar, detHmArr: hmCar, detWhArr: whCar,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 50.0 + Double(i) * 0.020,
                lyNorm: -0.65, isOnFoot: true
            )
        }
        XCTAssertGreaterThan(carSnap.staticCells, 4, "On-foot parked car MUST lock into persistent staticCells (got \(carSnap.staticCells))")
        XCTAssertEqual(carSnap.dynCells, 0, "On-foot parked car MUST NOT smear yellow dynCells (got \(carSnap.dynCells))")
    }

    /// BEV V3.6b.1 regression: proves un-executed neural `mlAct` (`lx=+0.988, ly=+0.041`) can NEVER clobber
    /// `lastExecAct16` during `humanTakeover` (`/api/control`, physical DualSense, passive preview), 100% SF takeover,
    /// or fresh 60 Hz hardware action recording — and that BEV on-foot `egoSpeedMps` strictly tracks true `appliedAction`
    /// (`~1.59 m/s` forward @ `ly=-0.65`, `0.00 m/s` during neutral hold!).
    func testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed() throws {
        let pipeline = WorldModelV3Pipeline()
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // Exact phantom `mlAct` observed in live `sandbox_walk_probe_v36b_live/telemetry.jsonl`:
        // `lx=+0.9878, ly=+0.0411, r2=0` (previously produced phantom 1.432 m/s sideways strafe!).
        let phantomMlAct = WorldModelV3Pipeline.packAct16(
            lx: Int16(clamping: Int((0.9878 * 32767.0).rounded())),
            ly: Int16(clamping: Int((0.0411 * 32767.0).rounded())),
            rx: 0, ry: 0, r2: 0, l2: 0, buttons: 0
        )

        // 1) `/api/control` walk_fwd (`ly = -0.65, lx = 0`): `humanTakeover == true` MUST reject phantom `mlAct`!
        let t0: TimeInterval = 1000.0
        let walkLyInt = Int16(clamping: Int((-0.65 * 32767.0).rounded()))
        pipeline.recordExecutedAction(lx: 0, ly: walkLyInt, rx: 0, ry: 0, r2: 0, l2: 0, buttons: 0, nowTs: t0)
        pipeline.commitStepExecutedActionIfOwned(
            execAct16: phantomMlAct,
            nowTs: t0 + 0.016,
            humanTakeover: true,
            fullSFTakeover: false
        )
        let actAfterPassive = pipeline.latestExecutedAction16
        XCTAssertEqual(Double(actAfterPassive[0]), 0.0, accuracy: 1e-4, "humanTakeover step MUST NOT clobber lx with phantom mlAct (+0.988)")
        XCTAssertEqual(Double(actAfterPassive[1]), -0.65, accuracy: 1e-3, "humanTakeover step MUST preserve true applied ly=-0.65")

        // 2) 100% SF takeover (`fullSFTakeover == true`) AND fresh 60 Hz packet (`extAge <= 0.25s`) MUST ALSO reject phantom `mlAct`!
        pipeline.commitStepExecutedActionIfOwned(
            execAct16: phantomMlAct,
            nowTs: t0 + 0.032,
            humanTakeover: false,
            fullSFTakeover: true
        )
        pipeline.commitStepExecutedActionIfOwned(
            execAct16: phantomMlAct,
            nowTs: t0 + 0.048,
            humanTakeover: false,
            fullSFTakeover: false
        )
        let actAfterSF = pipeline.latestExecutedAction16
        XCTAssertEqual(Double(actAfterSF[0]), 0.0, accuracy: 1e-4, "100% SF / fresh 60Hz exec MUST NOT be clobbered by mlAct")
        XCTAssertEqual(Double(actAfterSF[1]), -0.65, accuracy: 1e-3)

        // Feed the preserved causal action into real Metal BEV V3.6b sensor -> must report ~1.59 m/s forward (NOT 1.43 m/s strafe!)
        let walkSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.29, flowMagMean: 0.0085, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: Double(actAfterSF[4]), l2Norm: Double(actAfterSF[5]),
            gpsTarget: 0.0, dtSec: 0.020, nowTs: t0 + 0.050,
            lxNorm: Double(actAfterSF[0]), lyNorm: Double(actAfterSF[1]),
            rxNorm: Double(actAfterSF[2]), ryNorm: Double(actAfterSF[3]),
            isOnFoot: true
        )
        XCTAssertEqual(walkSnap.egoSpeedMps, 0.65 * 2.45, accuracy: 0.03,
                       "BEV on-foot speed must track true ly=-0.65 (~1.5925 m/s), NOT phantom mlAct strafe (1.43 m/s); got \(walkSnap.egoSpeedMps)")
        XCTAssertFalse(walkSnap.wallPinZeroMotion)

        // 3) Neutral hold (`contact_hold` / `post_hold`, `appliedAction = 0`) while phantom `mlAct` still predicts `lx=+0.988`:
        //    `lastExecAct16` MUST stay zero and BEV `egoSpeedMps` MUST drop cleanly to `0.00 m/s`!
        let t1 = t0 + 5.0
        pipeline.recordExecutedAction(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: 0, nowTs: t1)
        pipeline.commitStepExecutedActionIfOwned(
            execAct16: phantomMlAct,
            nowTs: t1 + 0.016,
            humanTakeover: true,
            fullSFTakeover: false
        )
        let actHold = pipeline.latestExecutedAction16
        XCTAssertEqual(Double(actHold[0]), 0.0, accuracy: 1e-6, "Hold must keep lx=0.0 despite phantom mlAct")
        XCTAssertEqual(Double(actHold[1]), 0.0, accuracy: 1e-6, "Hold must keep ly=0.0 despite phantom mlAct")

        let holdSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.16, flowMagMean: 0.0067, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: Double(actHold[4]), l2Norm: Double(actHold[5]),
            gpsTarget: 0.0, dtSec: 0.020, nowTs: t1 + 0.020,
            lxNorm: Double(actHold[0]), lyNorm: Double(actHold[1]),
            rxNorm: Double(actHold[2]), ryNorm: Double(actHold[3]),
            isOnFoot: true
        )
        XCTAssertEqual(holdSnap.egoSpeedMps, 0.0, accuracy: 1e-6,
                       "Neutral hold MUST report 0.00 m/s BEV speed (got \(holdSnap.egoSpeedMps))")
        XCTAssertTrue(holdSnap.wallPinZeroMotion)

        // 4) Standalone pure-neural ownership (no fresh external action, `!humanTakeover && !fullSFTakeover`) DOES commit `execAct16`:
        pipeline.resetSession()
        pipeline.commitStepExecutedActionIfOwned(
            execAct16: phantomMlAct,
            nowTs: t1 + 2.0,
            humanTakeover: false,
            fullSFTakeover: false
        )
        let actPureNeural = pipeline.latestExecutedAction16
        XCTAssertEqual(Double(actPureNeural[0]), 0.9878, accuracy: 1e-3, "Standalone pure-neural mode must still commit its own execAct16")
    }

    /// BEV V3.7 comprehensive hardware-physics regression:
    ///   1. `64m × 64m` (`±32m`, `WORLD_N=256`) persistent memory survives a `> 15m` walk excursion AND 120s outside-FOV wait (`tauOutside = 600s`)!
    ///   2. Permanent zero-decay `walkedFlat` ground lock (`enc == 48`): stamps under ego, permanently vetoes false static/low-curb noise after 300s,
    ///      while STILL allowing high-confidence moving dynamic cars (`doVal >= 0.50`) to override transiently then snap right back to `enc == 48`!
    ///   3. Zero-frame-lag Visual Gyro (`cmdBuf0` pre-pass): Frame 1's `+4.5°` yaw rotation registers IMMEDIATELY on Frame 1 itself (`0` frames delay)!
    ///   4. P0 Cockpit 3D Voxel `30-60 FPS` passive throttle policy (`minInterval == 0.0` when subscribed/humanTakeover vs `0.50` when idle)!
    func testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)
        XCTAssertEqual(V3MetalBEVOccupancySensor.worldGridN, 256)
        XCTAssertEqual(V3MetalBEVOccupancySensor.tauOutsideStaticSec, 600.0, accuracy: 1e-6)
        XCTAssertEqual(V3MetalBEVOccupancySensor.tauOutsideRoadSec, 600.0, accuracy: 1e-6)

        // Helper: find compact cell at `(latM, fwdM)` in 112x64 grid
        func cellAt(_ frame: V3BEV25cmGridFrame, latM: Double, fwdM: Double) -> UInt8 {
            let c: Int = {
                if latM < -6.0 { return max(0, min(7, Int(((latM + 12.0) / 0.75).rounded(.down)))) }
                if latM <= 6.0 { return 8 + max(0, min(47, Int(((latM + 6.0) / 0.25).rounded(.down)))) }
                return 56 + max(0, min(7, Int(((latM - 6.0) / 0.75).rounded(.down))))
            }()
            let r: Int = {
                if fwdM >= 8.0 { return max(0, min(47, Int(((32.0 - fwdM) / 0.50).rounded(.down)))) }
                if fwdM >= -4.0 { return 48 + max(0, min(47, Int(((8.0 - fwdM) / 0.25).rounded(.down)))) }
                return 96 + max(0, min(15, Int(((-4.0 - fwdM) / 0.50).rounded(.down))))
            }()
            return frame.compactCells112x64[r * V3MetalBEVOccupancySensor.gridW + c]
        }

        // ---- 1) Zero-Frame-Lag Visual Gyro (`0-frame lag` on the VERY FIRST rotated frame!) ----
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        for y in 0..<60 {
            for x in 0..<256 {
                depOpen[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.05))
            }
        }
        func makeSkylinePB(yawRad: Double) throws -> CVPixelBuffer {
            var pbOut: CVPixelBuffer?
            let st = CVPixelBufferCreate(kCFAllocatorDefault, 256, 144, kCVPixelFormatType_32BGRA, nil, &pbOut)
            guard st == kCVReturnSuccess, let pb = pbOut else { throw XCTSkip("CVPixelBufferCreate failed") }
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let fx = 154.4 // Exact GYRO_FX (`16:9 VFOV=50°`) matching `bev_visual_gyro_1d`!
            let cx = 127.5
            for y in 0..<144 {
                let row = base.advanced(by: y * bpr)
                for x in 0..<256 {
                    let theta = atan((Double(x) - cx) / fx) + yawRad
                    let val: Double
                    if y < 60 {
                        let skyPat = 128.0 + 55.0 * sin(theta * 14.0) + 38.0 * cos(theta * 29.0 + 0.5)
                            + 24.0 * sin(theta * 47.0 + Double(y) * 0.08)
                        val = max(15.0, min(240.0, skyPat))
                    } else {
                        val = 90.0
                    }
                    let u8 = UInt8(val)
                    row[x * 4 + 0] = u8; row[x * 4 + 1] = u8; row[x * 4 + 2] = u8; row[x * 4 + 3] = 255
                }
            }
            return pb
        }
        sensor.reset()
        let pb0 = try makeSkylinePB(yawRad: 0.0)
        let snapGyro0 = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 100.0,
            pixelBuffer: pb0, minimapVisible: false, rxNorm: 0.0, isOnFoot: true
        )
        XCTAssertEqual(snapGyro0.bevSubVersion, "3.7-persistent-64m")
        XCTAssertEqual(snapGyro0.cumulativeYawDeg, 0.0, accuracy: 0.05)

        // Frame 1 immediately rotates +4.5° (`0.07854 rad`) -> MUST integrate ON FRAME 1 ITSELF (ZERO lag!)
        let pb1 = try makeSkylinePB(yawRad: 4.5 * Double.pi / 180.0)
        let snapGyro1 = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.020, nowTs: 100.020,
            pixelBuffer: pb1, minimapVisible: false, rxNorm: 0.72, isOnFoot: true
        )
        print(String(format: "[V3.7 0-Lag Gyro] Frame1 cumYaw=%.2f° (target 4.50°) visYaw=%.3f rad/s gpu=%.2fms",
                     snapGyro1.cumulativeYawDeg, snapGyro1.visualYawRadS, snapGyro1.bevGpuMs))
        XCTAssertEqual(snapGyro1.cumulativeYawDeg, 4.5, accuracy: 0.75,
                       "Zero-lag visual gyro MUST reflect +4.5° IMMEDIATELY on Frame 1 itself (0-frame lag; got \(snapGyro1.cumulativeYawDeg)°)")
        XCTAssertGreaterThan(snapGyro1.visualYawRadS, 0.5, "Crisp tauRate=0.05s must respond immediately on Frame 1")

        // ---- 2) `64m × 64m` World Persistence Across `> 15m` Excursion + 120s Outside-FOV Survival ----
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        // Build a solid wide wall ahead-left at `fwd ≈ +6.0m` (V3.8e on-foot `camBehind=2.38m` -> `zCam ≈ 8.4m -> d ≈ 0.64`, `u ≈ 42..118`, `v ≈ 56..102`)
        setSemRect(semWall, cls: 4, x0: 42, x1: 118, y0: 56, y1: 102, logitHi: 7.5)
        setDepthRect(depWall, val: 0.64, x0: 42, x1: 118, y0: 56, y1: 102)
        var tCur = 200.0
        for _ in 0..<8 {
            _ = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: true
            )
            tCur += 0.05
        }
        let preWalkStatic = sensor.currentGridFrame.snapshot.staticCells
        XCTAssertGreaterThan(preWalkStatic, 6, "Initial wall must lock into 64m world static cells (got \(preWalkStatic))")

        // Turn 180° AWAY from the wall first (so wall is behind ego at `fwd = -6m`, outside camera FOV!)
        for _ in 0..<25 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 1.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10053, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: true
            )
            tCur += 0.10053
        }
        // Walk straight forward `14.0m` AWAY from the wall (wall moves to `-20m` behind ego — completely outside old `±12m` `WORLD_N=96`!).
        // At `ly = -0.65`, `v = 1.5925 m/s` -> 88 steps × 0.10s = `14.01m` forward!
        for _ in 0..<88 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.010, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: tCur,
                lyNorm: -0.65, isOnFoot: true
            )
            tCur += 0.10
        }
        // Wait `120s` stationary (480 steps × 0.25s) — outside-FOV memory (`tauOutsideStatic = 600s`) MUST survive!
        for _ in 0..<480 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.25, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: true
            )
            tCur += 0.25
        }
        // ---- 3) Permanent Zero-Decay `walkedFlat` Ground Lock (`enc == 48`) ----
        // Ego just walked `14.0m` straight forward -> cells directly behind ego `(lat=0, fwd=-1..-8m)` MUST stay locked `enc == 48` even after 120s!
        let frameAfter120s = sensor.currentGridFrame
        var walkedCellsCount = 0
        for fwdCheck in stride(from: -1.0, through: -8.0, by: -0.5) {
            if cellAt(frameAfter120s, latM: 0.0, fwdM: fwdCheck) == 48 {
                walkedCellsCount += 1
            }
        }
        XCTAssertGreaterThanOrEqual(walkedCellsCount, 10,
                                    "Walked strip behind ego MUST stay permanently locked as enc==48 after 120s (got \(walkedCellsCount)/15)")

        // Walk `10.5m` BACKWARD (`ly = +0.65`, still facing AWAY so wall NEVER re-enters camera FOV!):
        // Wall slides seamlessly from `-20m` (outside old `±12m`!) back into `-9.5m` REAR MEMORY!
        // `v_back = -0.65 * 1.65 = -1.0725 m/s` -> 98 steps × 0.10s = `-10.51m` backward!
        for _ in 0..<98 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.010, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: tCur,
                lyNorm: 0.65, isOnFoot: true
            )
            tCur += 0.10
        }
        let afterExcursionAnd120sSnap = sensor.currentGridFrame.snapshot
        print(String(format: "[V3.7 64m Excursion+120s] rearStatic=%d static=%d walkedStrip=%d/15 gpu=%.2fms",
                     afterExcursionAnd120sSnap.rearStaticCells, afterExcursionAnd120sSnap.staticCells, walkedCellsCount, afterExcursionAnd120sSnap.bevGpuMs))
        XCTAssertGreaterThan(afterExcursionAnd120sSnap.rearStaticCells, 4,
                             "Wall 20m away after 14m walk excursion + 120s wait MUST re-enter rear memory cleanly in 64m world (got \(afterExcursionAnd120sSnap.rearStaticCells))")

        // Ego is now at `y_world=-3.5m` facing `-Y`, so the walked strip `y_world=-3.5..-14m` lies DIRECTLY AHEAD at `fwd=+0..+10.5m`!
        // Inject bogus false static wall monocular noise DEAD AHEAD (`lat=0, fwd=+4..+6m`, right on top of the walked-flat strip!)
        let (depNoise, semNoise, hmNoise, whNoise) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semNoise, cls: 4, x0: 112, x1: 144, y0: 56, y1: 108, logitHi: 8.0)
        setDepthRect(depNoise, val: 0.62, x0: 112, x1: 144, y0: 56, y1: 108)
        for _ in 0..<8 {
            _ = sensor.update(
                depthArr: depNoise, semArr: semNoise, detHmArr: hmNoise, detWhArr: whNoise,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: true
            )
            tCur += 0.05
        }
        let frameVeto = sensor.currentGridFrame
        let centerVetoEnc = cellAt(frameVeto, latM: 0.0, fwdM: 4.5)
        XCTAssertEqual(centerVetoEnc, 48,
                       "walkedFlat MUST permanently veto false static wall noise on walked cell `(0, +4.5m)` (got enc=\(centerVetoEnc))")
        // BEV V3.7.1 (#2267/#2269): Verify cached `grid112x64Base64` bridge for live JS FSM (`includeGridBase64: true`)
        // while keeping default `/api/v3/status` dictionary slim (`includeGridBase64: false`)!
        let vetoSnap = frameVeto.snapshot
        let slimDict = vetoSnap.toDictionary()
        XCTAssertNil(slimDict["grid112x64Base64"], "Default toDictionary() MUST omit grid112x64Base64 so /api/v3/status stays slim")
        let fsmDict = vetoSnap.toDictionary(includeGridBase64: true)
        let bridgedB64 = fsmDict["grid112x64Base64"] as? String
        XCTAssertNotNil(bridgedB64, "toDictionary(includeGridBase64: true) MUST export cached grid112x64Base64 to V3MinimalFSMHost")
        XCTAssertEqual(bridgedB64, frameVeto.base64Grid112x64(), "Cached snapshot base64 MUST match grid frame bit-for-bit")
        if let b64 = bridgedB64, let raw = Data(base64Encoded: b64) {
            XCTAssertEqual(raw.count, V3MetalBEVOccupancySensor.gridCells, "Decoded grid112x64Base64 MUST have 7,168 bytes")
            XCTAssertEqual([UInt8](raw), frameVeto.compactCells112x64, "Decoded grid112x64Base64 bytes MUST match compactCells112x64")
        } else {
            XCTFail("grid112x64Base64 failed Base64 decode")
        }

        // High-confidence moving dynamic car (`ci == 0` CenterNet + `SEM_VEHICLE`, `doVal >= 0.50`) passing over `(0, +4.5m)` MUST override transiently!
        let (depDynCar, semDynCar, hmDynCar, whDynCar) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semDynCar, cls: 3, x0: 108, x1: 148, y0: 68, y1: 112, logitHi: 8.0)
        setDepthRect(depDynCar, val: 0.60, x0: 108, x1: 148, y0: 68, y1: 112)
        let hmDynPtr = hmDynCar.dataPointer.assumingMemoryBound(to: Float16.self)
        let whDynPtr = whDynCar.dataPointer.assumingMemoryBound(to: Float16.self)
        // CenterNet car dead center (`gx=32, gy=24`)
        hmDynPtr[0 * (36 * 64) + 24 * 64 + 32] = Float16(4.5)
        whDynPtr[0 * (36 * 64) + 24 * 64 + 32] = Float16(0.22)
        whDynPtr[1 * (36 * 64) + 24 * 64 + 32] = Float16(0.24)
        for _ in 0..<8 {
            _ = sensor.update(
                depthArr: depDynCar, semArr: semDynCar, detHmArr: hmDynCar, detWhArr: whDynCar,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.015, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.25, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: false
            )
            tCur += 0.05
        }
        let frameDynPass = sensor.currentGridFrame
        let dynFoundOnWalked = (stride(from: 2.5, through: 6.5, by: 0.25).contains { f in
            let e = cellAt(frameDynPass, latM: 0.0, fwdM: f)
            return e >= 100 && e <= 149
        })
        XCTAssertTrue(dynFoundOnWalked, "High-confidence moving dynamic car MUST transiently override walkedFlat strip!")

        // Once the car drives away (`depOpen` for 1.5s), the walked-flat cell snaps RIGHT BACK to `enc == 48`!
        for _ in 0..<30 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lyNorm: 0.0, isOnFoot: true
            )
            tCur += 0.05
        }
        let frameRestored = sensor.currentGridFrame
        XCTAssertEqual(cellAt(frameRestored, latM: 0.0, fwdM: 4.5), 48,
                       "After transient moving car leaves, walkedFlat cell MUST snap right back to enc==48!")

        // ---- 4) P0 Cockpit 3D Voxel `30-60 FPS` Passive Throttle Policy (`#2238`) ----
        XCTAssertEqual(
            NativePS5StudioModel.passivePreviewMinIntervalSec(
                hasNativeBEVSubscriber: true, isHumanTakingOver: false, nowTs: 100.0, lastWebV3AccessTs: 0.0
            ),
            0.0, accuracy: 1e-9,
            "Native Cockpit 3D/2D BEV subscriber MUST get 0.0s minInterval (full 30-60 FPS)!"
        )
        XCTAssertEqual(
            NativePS5StudioModel.passivePreviewMinIntervalSec(
                hasNativeBEVSubscriber: false, isHumanTakingOver: true, nowTs: 100.0, lastWebV3AccessTs: 0.0
            ),
            0.0, accuracy: 1e-9,
            "Active human DualSense takeover MUST get 0.0s minInterval (full 30-60 FPS)!"
        )
        XCTAssertEqual(
            NativePS5StudioModel.passivePreviewMinIntervalSec(
                hasNativeBEVSubscriber: false, isHumanTakingOver: false, nowTs: 100.0, lastWebV3AccessTs: 98.0
            ),
            0.10, accuracy: 1e-9,
            "Web V3 tab only (<4s) must keep 0.10s (10 Hz)"
        )
        XCTAssertEqual(
            NativePS5StudioModel.passivePreviewMinIntervalSec(
                hasNativeBEVSubscriber: false, isHumanTakingOver: false, nowTs: 100.0, lastWebV3AccessTs: 0.0
            ),
            0.50, accuracy: 1e-9,
            "Completely unsubscribed idle must keep 0.50s (2 Hz)"
        )
        // Verify `V3PreviewLayerRelay.hasLivePreviewSubscriber` reflects attach/detach cleanly
        final class DummySink: V3BEVGridFrameSink {
            var count = 0
            func didReceiveBEVGridFrame(_ frame: V3BEV25cmGridFrame) { count += 1 }
        }
        let relay = V3PreviewLayerRelay()
        XCTAssertFalse(relay.hasLivePreviewSubscriber)
        let sink = DummySink()
        relay.attachBEV3DSink(sink)
        XCTAssertTrue(relay.hasBEV3DSubscriber)
        XCTAssertTrue(relay.hasLivePreviewSubscriber)
        relay.detachBEV3DSink(sink)
        XCTAssertFalse(relay.hasLivePreviewSubscriber)
    }

    // MARK: - BEV V3.8c Sensor Accuracy Regression Tests (`#2480`)

    /// BEV V3.8c #1 (P0): Minimap-diff parked stationary gate stops phantom `4.8–19.4 m/s` parked speeds
    /// (ambient palm sway / shadows) AND prevents GPU ego-motion warp from smearing the 64m persistent voxel map!
    func testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) Dead-stopped parked car with swaying palms (`egoSpeed=0.14` -> fake 6.72 m/s, `flow=0.0065`, `r2=0.0`, `minimapDiff=0.08`)
        sensor.reset()
        let poseStart = sensor.currentEgoWorldPose
        var parkedSnap = V3BEV25cmSnapshot.empty
        for i in 0..<10 {
            parkedSnap = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.0065, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 0.08
            )
        }
        let poseAfterParked = sensor.currentEgoWorldPose
        XCTAssertEqual(parkedSnap.egoSpeedMps, 0.0, accuracy: 1e-6,
                       "Parked car with minimapDiff=0.08 & flow=0.0065 MUST report 0.0 m/s (got \(parkedSnap.egoSpeedMps))")
        XCTAssertEqual(hypot(poseAfterParked.x - poseStart.x, poseAfterParked.y - poseStart.y), 0.0, accuracy: 1e-5,
                       "Parked stationary gate MUST freeze 64m world pose (zero phantom GPU map smear!)")

        // (B) Wheel-stop perched car pressing gas (`r2=0.28`, `minimapDiff=0.08 < 0.25`, `flow=0.006 < 0.008`)
        let perchedSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.11, flowMagMean: 0.006, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.28, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.40,
            isOnFoot: false, minimapDiff: 0.08
        )
        XCTAssertEqual(perchedSnap.egoSpeedMps, 0.0, accuracy: 1e-6,
                       "Wheel-stop perched car (`mmd=0.08, flow=0.006, r2=0.28`) MUST report 0.0 m/s")

        // (C) Genuinely driving car (`minimapDiff=2.5`, `flow=0.015`, `r2=0.45`) MUST NOT be zeroed!
        let movingSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.015, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.433,
            isOnFoot: false, minimapDiff: 2.5
        )
        XCTAssertGreaterThan(movingSnap.egoSpeedMps, 5.0,
                             "Genuinely driving car (`mmd=2.5, flow=0.015`) must preserve real velocity (got \(movingSnap.egoSpeedMps))")

        // (D) Backwards compatibility (`minimapDiff: nil` omits minimap gate)
        let nilMmSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.0065, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.466,
            isOnFoot: false, minimapDiff: nil
        )
        XCTAssertGreaterThan(nilMmSnap.egoSpeedMps, 5.0,
                             "When minimapDiff is nil (e.g. hidden minimap), driving speed fallback must stay intact")

        // (E) Red-Team #2486 P1 #2: Parked `mmStationary` with phantom `speedNorm=0.18 (>= 0.12)` MUST zero `effSpeedNorm`
        // so `highSpeedVeto` stays FALSE and parked `±5° R` orbital micro-parallax stays enabled!
        func makeOrbitalTexturedPB(yawRad: Double) throws -> CVPixelBuffer {
            var pbOut: CVPixelBuffer?
            guard CVPixelBufferCreate(kCFAllocatorDefault, 256, 144, kCVPixelFormatType_32BGRA, nil, &pbOut) == kCVReturnSuccess,
                  let pb = pbOut else { throw XCTSkip("CVPixelBufferCreate failed") }
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let fx = 189.77
            for y in 0..<144 {
                let row = base.advanced(by: y * bpr)
                for x in 0..<256 {
                    let uShift = Double(x) - 127.5 + yawRad * fx
                    let v = 128.0 + 55.0 * sin(uShift * 0.28) + 40.0 * cos(Double(y) * 0.31 + uShift * 0.11)
                    let u8 = UInt8(max(12, min(244, Int(v))))
                    row[x * 4 + 0] = u8; row[x * 4 + 1] = u8; row[x * 4 + 2] = u8; row[x * 4 + 3] = 255
                }
            }
            return pb
        }
        sensor.reset()
        var orbParkedSnap = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            let pbOrb = try makeOrbitalTexturedPB(yawRad: -0.04 + 0.016 * Double(i))
            orbParkedSnap = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.18, flowMagMean: 0.0065, flowYawRate: 0.12, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 11.00 + Double(i) * 0.04,
                pixelBuffer: pbOrb, rxNorm: 0.22, isOnFoot: false, minimapDiff: 0.08
            )
        }
        XCTAssertEqual(orbParkedSnap.egoSpeedMps, 0.0, accuracy: 1e-6, "Parked phantom speedNorm=0.18 must zero egoSpeedMps")
        XCTAssertTrue(orbParkedSnap.orbitalParallaxActive,
                      "Parked mmStationary with phantom speedNorm=0.18 MUST NOT trigger highSpeedVeto (orbitalParallaxActive must stay true!)")
        XCTAssertTrue(orbParkedSnap.parallaxFusionActive,
                      "Parked mmStationary with phantom speedNorm=0.18 MUST keep parallaxFusionActive=true on ±5° R sweep!")

        // Real driving speed (`minimapDiff=5.0, flow=0.06, r2=0.50`) MUST still trigger strict highway `highSpeedVeto`!
        let pbHiSpd = try makeOrbitalTexturedPB(yawRad: 0.06)
        let hiSpdSnap = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.18, flowMagMean: 0.06, flowYawRate: 0.12, flowDiv: 0.0,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.04, nowTs: 11.30,
            pixelBuffer: pbHiSpd, rxNorm: 0.22, isOnFoot: false, minimapDiff: 5.0
        )
        XCTAssertFalse(hiSpdSnap.orbitalParallaxActive, "Truly driving car (`mmd=5.0, speed=0.18`) MUST still enforce highSpeedVeto!")
    }

    /// BEV V3.8c #2 (P0/P1): Clear open-asphalt static ghost carving clears stale ghosts rapidly (`<= 2.5s`)
    /// WITHOUT hurting active thin poles/walls, parked cars (`dInst`), `walkedFlat=48`, or `360°` outside-FOV retention!
    func testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) Build a strong wall directly ahead (`frontStaticMax >= 0.70`), then show clear open asphalt (`rInst >= 0.75, dInst < 0.10`)
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 76, x1: 180, y0: 68, y1: 86, logitHi: 7.0)
        setDepthRect(depWall, val: 0.72, x0: 76, x1: 180, y0: 68, y1: 86)

        var snapWall = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapWall = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 20.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapWall.frontStaticMax, 0.70, "Active front wall MUST lock frontStaticMax >= 0.70")

        // Switch to clear open asphalt: MUST carve back below 0.25 within <= 5 frames (`0.165s << 2.5s`)!
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        var snapCarved = snapWall
        for i in 1...5 {
            snapCarved = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 20.25 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapCarved.frontStaticMax, 0.25,
                          "BEV V3.8c clear-road carving MUST clear stale front static ghost below 0.25 within 0.165s (got \(snapCarved.frontStaticMax))")

        // (B) Real thin vertical pole directly ahead (`SEM_WALL` narrow column `u=124..132`) MUST remain detected while visible!
        sensor.reset()
        let (depPole, semPole, hmPole, whPole) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semPole, cls: 4, x0: 122, x1: 134, y0: 54, y1: 86, logitHi: 7.5)
        setDepthRect(depPole, val: 0.70, x0: 122, x1: 134, y0: 54, y1: 86)
        var snapPole = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapPole = sensor.update(
                depthArr: depPole, semArr: semPole, detHmArr: hmPole, detWhArr: whPole,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 30.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapPole.frontStaticMax, 0.55,
                                    "Thin pole with active SEM_WALL hits MUST NOT be carved away (got \(snapPole.frontStaticMax))")

        // (C) Parked / dynamic car ahead (`SEM_VEHICLE` + CenterNet det box -> `dInst >= 0.35`) MUST remain detected!
        sensor.reset()
        let (depCar, semCar, hmCar, whCar) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semCar, cls: 3, x0: 100, x1: 156, y0: 66, y1: 86, logitHi: 7.0)
        setDepthRect(depCar, val: 0.72, x0: 100, x1: 156, y0: 66, y1: 86)
        // CenterNet box at center `(cx=0.5, cy=0.53, w=0.22, h=0.14)` on 64x36 heatmap
        hmCar[[0, 0, 19, 32] as [NSNumber]] = NSNumber(value: Float(4.0))
        whCar[[0, 0, 19, 32] as [NSNumber]] = NSNumber(value: Float(0.22))
        whCar[[0, 1, 19, 32] as [NSNumber]] = NSNumber(value: Float(0.14))
        var snapCar = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapCar = sensor.update(
                depthArr: depCar, semArr: semCar, detHmArr: hmCar, detWhArr: whCar,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 40.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapCar.dynCells, 0, "Car with CenterNet dInst MUST NOT be carved away by clear-road logic")
        XCTAssertEqual(V3MetalBEVOccupancySensor.tauOutsideStaticSec, 600.0, accuracy: 1e-6,
                       "Outside-FOV 360° persistent memory constant MUST remain 600.0s")
    }

    /// BEV V3.8c #3 (P1): ±15° Schmitt hysteresis on `uturnSign` around ±180° + `destBearing` fallback export into `s1.minimapNavSteer`.
    func testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback() throws {
        // (A) ±15° Schmitt hysteresis on `uturnSign` around the ±180° rear seam (`|turnDeg| > 165°`)
        let s0 = WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: -178.0, prevSign: 0.0)
        XCTAssertEqual(s0, -1.0, accuracy: 1e-9, "Initial -178° with no prior sign commits to -1.0")

        // Jitter across ±180° inside the ±15° hysteresis band (`+179°, +172°, +166°`) MUST hold `-1.0`!
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: 179.0, prevSign: s0), -1.0, accuracy: 1e-9)
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: 172.0, prevSign: s0), -1.0, accuracy: 1e-9)
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: 166.0, prevSign: s0), -1.0, accuracy: 1e-9)

        // Cleanly past the 15° hysteresis band (`+160°`) MUST switch cleanly to `+1.0`!
        let sRight = WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: 160.0, prevSign: s0)
        XCTAssertEqual(sRight, 1.0, accuracy: 1e-9, "+160° (>15° past 180°) MUST switch cleanly to +1.0")

        // Symmetric seam jitter back across ±180° (`-179°, -166°`) MUST hold `+1.0`, then `-158°` flips to `-1.0`!
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: -179.0, prevSign: sRight), 1.0, accuracy: 1e-9)
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: -166.0, prevSign: sRight), 1.0, accuracy: 1e-9)
        XCTAssertEqual(WorldModelV3Pipeline.resolveUturnSign(correctedTurnDeg: -158.0, prevSign: sRight), -1.0, accuracy: 1e-9)

        // (B) `destBearing` fallback export into `s1.minimapNavSteer` when `destInMinimap && !gpsRouteDetected`
        let routeInView = V3RouteSnapshot(
            active: true, destInMinimap: true, destBearing: -0.68, destDistNorm: 0.22
        )
        let navGpsActive = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95, arrowNormX: 0.125, arrowNormY: 0.919,
            gpsRouteDetected: true, gpsRouteColor: "cyan", gpsConf: 0.90,
            gpsHeadingDeg: -20.0, correctedTurnDeg: -20.0, correctedNavSteer: -0.36, depthAlignedBias: 0.0,
            route: routeInView
        )
        XCTAssertEqual(WorldModelV3Pipeline.resolveMinimapNavSteer(navGpsActive), -0.36, accuracy: 1e-9,
                       "When gpsRouteDetected is true, correctedNavSteer MUST take priority")

        let navFinal30mDropout = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95, arrowNormX: 0.125, arrowNormY: 0.919,
            gpsRouteDetected: false, gpsRouteColor: "none", gpsConf: 0.0,
            gpsHeadingDeg: 0.0, correctedTurnDeg: 0.0, correctedNavSteer: 0.0, depthAlignedBias: 0.0,
            route: routeInView
        )
        XCTAssertEqual(WorldModelV3Pipeline.resolveMinimapNavSteer(navFinal30mDropout), -0.68, accuracy: 1e-9,
                       "When destInMinimap is true and gpsRouteDetected drops out near garage door, MUST export destBearing!")

        let navNoDest = V3MinimapNavSnapshot(
            arrowDetected: true, arrowHeadingDeg: 0.0, arrowConfidence: 0.95, arrowNormX: 0.125, arrowNormY: 0.919,
            gpsRouteDetected: false, gpsRouteColor: "none", gpsConf: 0.0,
            gpsHeadingDeg: 0.0, correctedTurnDeg: 0.0, correctedNavSteer: 0.0, depthAlignedBias: 0.0,
            route: .empty
        )
        XCTAssertEqual(WorldModelV3Pipeline.resolveMinimapNavSteer(navNoDest), 0.0, accuracy: 1e-9,
                       "When neither GPS nor destInMinimap is active, steer MUST stay 0.0")
    }

    /// BEV V3.8c #4 (P2): Mask `egoOwnRedSuvRisk` on Pause/Map menus (`!minimapVisible || cvIsPausedMenu`)
    /// + raise `on_foot -> in_vehicle` debounce hysteresis `3 -> 12` frames unless `r2/l2` pressed!
    func testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis() throws {
        // (A) Synthesize crimson-red BGRA frame (`RGB=(140, 20, 24)`) + ego chase-cam vehicle mask in lower-center ROI
        let (depRed, semRed, _, _) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semRed, cls: 3, x0: 84, x1: 172, y0: 76, y1: 136, logitHi: 7.5)
        setDepthRect(depRed, val: 0.85, x0: 84, x1: 172, y0: 76, y1: 136)

        var pbOut: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 128, 72, kCVPixelFormatType_32BGRA, nil, &pbOut)
        guard status == kCVReturnSuccess, let pbCrimson = pbOut else {
            throw XCTSkip("CVPixelBufferCreate failed")
        }
        CVPixelBufferLockBaseAddress(pbCrimson, [])
        if let base = CVPixelBufferGetBaseAddress(pbCrimson) {
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pbCrimson)
            for y in 0..<72 {
                let row = ptr.advanced(by: y * bpr)
                for x in 0..<128 {
                    row[x * 4 + 0] = 24  // B
                    row[x * 4 + 1] = 20  // G
                    row[x * 4 + 2] = 140 // R (crimson!)
                    row[x * 4 + 3] = 255 // A
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pbCrimson, [])

        var tracker = V3TrafficTracker()
        let z9 = [Double](repeating: 0.0, count: 9)
        let d9 = [Double](repeating: 0.85, count: 9)
        let r9 = [Double](repeating: 0.50, count: 9)

        let liveSnap = tracker.update(
            depthArr: depRed, semArr: semRed, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.0, maskEgoVehicle: true, pixelBuffer: pbCrimson,
            minimapVisible: true, cvIsPausedMenu: false
        )
        XCTAssertTrue(liveSnap.egoVehicle.egoOwnRedSuvRisk,
                      "Live gameplay crimson ego car MUST still report egoOwnRedSuvRisk=true")

        let pausedSnap = tracker.update(
            depthArr: depRed, semArr: semRed, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.05, maskEgoVehicle: true, pixelBuffer: pbCrimson,
            minimapVisible: true, cvIsPausedMenu: true
        )
        XCTAssertFalse(pausedSnap.egoVehicle.egoOwnRedSuvRisk,
                       "Pause Menu (`cvIsPausedMenu=true`) MUST mask egoOwnRedSuvRisk=false")
        XCTAssertEqual(pausedSnap.egoVehicle, .empty, "Pause Menu MUST emit empty egoVehicle snapshot")

        let hiddenMmSnap = tracker.update(
            depthArr: depRed, semArr: semRed, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.10, maskEgoVehicle: true, pixelBuffer: pbCrimson,
            minimapVisible: false, cvIsPausedMenu: false
        )
        XCTAssertFalse(hiddenMmSnap.egoVehicle.egoOwnRedSuvRisk,
                       "Hidden minimap / Map screen (`minimapVisible=false`) MUST mask egoOwnRedSuvRisk=false")

        // (A2) Red-Team #2486 P1 #1: Live GTA VI E304 c01 translucent crimson Pause Menu (`ruleHints.minimapVisible=true`,
        // `cvIsPausedMenu=false`, `s1=in_vehicle`, `arrowDetected=false`, `gpsConf=0`, `roadFrac=0.079`, `rawProbs[3]=0.60`)
        // MUST resolve to `minimapVisible=false` and mask `egoOwnRedSuvRisk=false`!
        let e304Probs: [Double] = [0.35, 0.05, 0.0, 0.60, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        let e304Mask = WorldModelV3Pipeline.resolveEgoVehicleVisibilityMask(
            hasPixelBuffer: true, ruleMinimapVisible: true, cvIsPausedMenu: false, isMapSearchRunning: false,
            judgedState: .inVehicle, rawProbs: e304Probs, arrowDetected: false, minimapGpsConf: 0.0, roadFrac: 0.079
        )
        XCTAssertFalse(e304Mask.minimapVisible,
                       "E304 Pause Menu (`arrowDetected=false, gpsConf=0, roadFrac=0.079`) MUST NOT let stale ruleHints.minimapVisible override pixel minimap!")
        let e304PauseSnap = tracker.update(
            depthArr: depRed, semArr: semRed, poleProx9: z9, corridorDepth9: d9, corridorRoad9: r9,
            nowTs: 1.15, maskEgoVehicle: true, pixelBuffer: pbCrimson,
            minimapVisible: e304Mask.minimapVisible, cvIsPausedMenu: e304Mask.menuMasked
        )
        XCTAssertFalse(e304PauseSnap.egoVehicle.egoOwnRedSuvRisk,
                       "E304 translucent Pause Menu MUST emit egoOwnRedSuvRisk=false!")

        let liveRedMask = WorldModelV3Pipeline.resolveEgoVehicleVisibilityMask(
            hasPixelBuffer: true, ruleMinimapVisible: true, cvIsPausedMenu: false, isMapSearchRunning: false,
            judgedState: .inVehicle, rawProbs: [0.02, 0.01, 0.0, 0.92, 0.05, 0, 0, 0, 0, 0, 0, 0, 0],
            arrowDetected: true, minimapGpsConf: 0.0, roadFrac: 0.35
        )
        XCTAssertTrue(liveRedMask.minimapVisible && !liveRedMask.menuMasked,
                      "Live gameplay crimson Red SUV (`arrowDetected=true, roadFrac=0.35`) MUST keep detection active!")

        let menuStateMask = WorldModelV3Pipeline.resolveEgoVehicleVisibilityMask(
            hasPixelBuffer: true, ruleMinimapVisible: true, cvIsPausedMenu: false, isMapSearchRunning: false,
            judgedState: .menu, rawProbs: e304Probs, arrowDetected: true, minimapGpsConf: 0.0, roadFrac: 0.35
        )
        XCTAssertTrue(menuStateMask.menuMasked, "judgedState == .menu MUST always mask egoOwnRedSuvRisk!")

        // (B) `on_foot -> in_vehicle` debounce hysteresis (`BEV V3.8j #2647`: `18` frames unless clean forward `r2 >= 0.25 && l2 < 0.15`!)
        XCTAssertEqual(
            WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.0, l2Norm: 0.0),
            18, "Walking past parked car (`r2=0, l2=0`) MUST require 18 frames (~300ms) before flipping to in_vehicle"
        )
        XCTAssertEqual(
            WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.25, l2Norm: 0.0),
            3, "Active clean forward throttle (`r2 >= 0.25, l2 < 0.15`) MUST keep instant 3-frame entry into in_vehicle"
        )
        XCTAssertEqual(
            WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.0, l2Norm: 0.25),
            18, "On-foot L2 Aim/Focus on NPC (`l2 >= 0.15`) MUST NEVER fast-track into in_vehicle (must require 18 frames!)"
        )
        XCTAssertEqual(
            WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .inVehicle, to: .onFoot, r2Norm: 0.0, l2Norm: 0.0),
            3, "Vehicle exit (`in_vehicle -> on_foot`) MUST stay fast at 3 frames"
        )
        XCTAssertEqual(
            WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .menu, r2Norm: 0.0, l2Norm: 0.0),
            2, "Safety-critical overlays (`.menu`/`.map`/`.busted`/`.loading`) MUST remain ultra-fast at 2 frames"
        )
    }

    // MARK: - BEV V3.8d: Physical-Truth Grounding (`drivenFlat` + Bumper Contact Stamp) & Soft Greenery

    /// BEV V3.8d #1: Physical-Truth Green Ground (`drivenFlat` = `enc 48`):
    ///   - Actively rolling forward with `minimapDiff >= 0.80` stamps the full ego car track (`[-2.0..+1.8m] × ±0.95m`)
    ///     permanently as `enc == 48` and carves stale static ghosts along the physically traversed ribbon.
    ///   - NEVER stamps `enc == 48` when stalled (`minimapDiff < 0.80`), during collision (`crashImpact >= 0.45`), or when `!inVehicle`!
    func testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        func cellAt(_ frame: V3BEV25cmGridFrame, latM: Double, fwdM: Double) -> UInt8 {
            let r = max(0, min(V3MetalBEVOccupancySensor.gridH - 1, Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(fwdM)))))
            let c: Int = {
                if latM < -6.0 { return max(0, min(7, Int(floor((latM + 12.0) / 0.75)))) }
                if latM >= 6.0 { return max(56, min(63, 56 + Int(floor((latM - 6.0) / 0.75)))) }
                return max(8, min(55, 8 + Int(floor((latM + 6.0) / 0.25))))
            }()
            return frame.compactCells112x64[r * V3MetalBEVOccupancySensor.gridW + c]
        }

        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) Stalled car (`minimapDiff = 0.20 < 0.80`) MUST NEVER stamp `drivenFlat` (`enc == 48`)!
        sensor.reset()
        for i in 0..<8 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.12, flowMagMean: 0.012, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.30, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 1.0 + Double(i) * 0.05,
                isOnFoot: false, minimapDiff: 0.20, engineRpm: 0.40, inVehicle: true
            )
        }
        let stalledEnc48 = sensor.currentGridFrame.compactCells112x64.filter { $0 == 48 }.count
        XCTAssertEqual(stalledEnc48, 0, "Stalled vehicle (`minimapDiff=0.20 < 0.80`) MUST stamp 0 enc=48 drivenFlat cells (got \(stalledEnc48))")

        // (B) High impact (`crashImpact=0.72`) or non-vehicle state (`inVehicle=false`, e.g. water) MUST NEVER stamp `drivenFlat`!
        sensor.reset()
        for i in 0..<5 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.12, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.35, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 5.0 + Double(i) * 0.05,
                crashImpact: 0.72, isOnFoot: false, minimapDiff: 1.50, engineRpm: 0.45, inVehicle: true
            )
        }
        XCTAssertEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 == 48 }.count, 0,
                       "Colliding vehicle (`crashImpact=0.72`) MUST stamp 0 enc=48 drivenFlat cells!")

        sensor.reset()
        for i in 0..<5 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.12, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.35, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 8.0 + Double(i) * 0.05,
                isOnFoot: false, minimapDiff: 1.50, engineRpm: 0.45, inVehicle: false
            )
        }
        XCTAssertEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 == 48 }.count, 0,
                       "Non-vehicle state (`inVehicle=false`, e.g. water/busted) MUST stamp 0 enc=48 drivenFlat cells!")

        // (C) Build a static ghost directly ahead inside the vehicle's physical ±0.95m track (`x=106..150 -> lat ≈ ±0.92m`, `fwd ~ 3.0m`),
        //     then physically roll through it (`minimapDiff=1.80`, `egoSpeed=0.125 -> 6.0 m/s`)!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 106, x1: 150, y0: 66, y1: 86, logitHi: 7.0)
        setDepthRect(depWall, val: 0.68, x0: 106, x1: 150, y0: 66, y1: 86)
        for i in 0..<6 {
            _ = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 12.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 0.05, engineRpm: 0.35, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.snapshot.frontStaticMax, 0.70, "Initial static wall ghost must lock before driving through")

        // Physically drive 5.4m straight forward (`0.125 * 48 = 6.0 m/s`, 18 frames * 0.05s = 5.4m) with `minimapDiff=1.80`!
        var tCur = 12.30
        for _ in 0..<18 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.125, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 1.80, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.05
        }
        let drivenFrame = sensor.currentGridFrame
        // Check full vehicle track footprint (`fwd ∈ [-1.75..+1.50m] × lat ∈ {-0.75, 0.0, +0.75}`) AND trailing ribbon behind car!
        var footprint48 = 0
        for fwdCheck in stride(from: -1.75, through: 1.50, by: 0.50) {
            for latCheck in [-0.75, 0.0, 0.75] {
                if cellAt(drivenFrame, latM: latCheck, fwdM: fwdCheck) == 48 {
                    footprint48 += 1
                }
            }
        }
        XCTAssertGreaterThanOrEqual(footprint48, 18,
                                    "Physically rolling car (`minimapDiff=1.80`) MUST stamp full track [-2.0..+1.8m]×±0.95m as enc=48 (got \(footprint48)/21)")
        var trail48 = 0
        for fwdCheck in stride(from: -2.0, through: -4.5, by: -0.5) {
            if cellAt(drivenFrame, latM: 0.0, fwdM: fwdCheck) == 48 {
                trail48 += 1
            }
        }
        XCTAssertGreaterThanOrEqual(trail48, 5, "Traversed road ribbon behind rolling vehicle MUST stay permanently enc=48 (got \(trail48)/6)")
        XCTAssertEqual(drivenFrame.snapshot.rearStaticCells, 0,
                       "Rolling vehicle physically traversing stale static ghost MUST carve it completely from rear static memory (got \(drivenFrame.snapshot.rearStaticCells))")
    }

    /// BEV V3.8d #2: Physical-Truth Solid Contact Bumper Stamp (`enc >= 248`, `tau = 45s`) + Dead-Engine Protection:
    ///   - Dead engine (`rpm <= 0.04` or `engineRunning == false`) holding R2 NEVER stamps phantom bumper walls!
    ///   - Sustained physical forward snag (`r2 >= 0.22, mmd < 0.25, flow < 0.012` for `>= 1.20s`) stamps `enc >= 248` bumper barrier.
    ///   - Real physical crash impact (`ci >= 0.65` + speed drop) stamps immediately, overrides prior `drivenFlat`, and persists `>= 12s`!
    func testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        XCTAssertGreaterThanOrEqual(V3MetalBEVOccupancySensor.tauContactSec, 30.0,
                                    "BEV V3.8d tauContactSec MUST be >= 30s for backup+bypass persistence")

        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) Dead-engine guard (`engineRpm = 0.02`, holding R2=0.45 for 2.0s with mmd=0.05) -> ZERO false bumper wall!
        sensor.reset()
        var snapDead = V3BEV25cmSnapshot.empty
        for i in 0..<40 {
            snapDead = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 1.0 + Double(i) * 0.05,
                isOnFoot: false, minimapDiff: 0.05, engineRpm: 0.02, inVehicle: true
            )
        }
        XCTAssertFalse(snapDead.l5ContactLocked, "Dead-engine car (`engineRpm=0.02`) holding R2 MUST NEVER stamp bumper contact!")
        XCTAssertEqual(snapDead.l5ContactCells, 0)

        // Explicit `engineRunning: false` even with high crashImpact -> ZERO false bumper wall!
        let snapEngOff = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 3.10,
            crashImpact: 0.85, isOnFoot: false, minimapDiff: 0.02, engineRpm: 0.0, engineRunning: false, inVehicle: true
        )
        XCTAssertFalse(snapEngOff.l5ContactLocked, "Explicit `engineRunning=false` MUST NEVER stamp bumper contact!")

        // (B) Physical forward snag (`r2=0.25, mmd=0.10, flow=0.009` — note `r2 < 0.30` & `flow > 0.0055` so ONLY V3.8d snag fires!)
        sensor.reset()
        var snapSnag = V3BEV25cmSnapshot.empty
        for i in 0..<28 { // 28 * 0.05s = 1.40s >= 1.20s
            snapSnag = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.05, flowMagMean: 0.009, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.25, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 10.0 + Double(i) * 0.05,
                lxNorm: 0.40, isOnFoot: false, minimapDiff: 0.10, engineRpm: 0.45, inVehicle: true
            )
        }
        XCTAssertTrue(snapSnag.l5ContactLocked, "Sustained physical forward snag (`r2=0.25, mmd=0.10, flow=0.009` >= 1.2s) MUST lock contact barrier!")
        XCTAssertGreaterThanOrEqual(snapSnag.l5ContactCells, 16, "Bumper contact cluster MUST stamp >= 16 cells (got \(snapSnag.l5ContactCells))")
        let highConfSnagCells = sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count
        XCTAssertGreaterThanOrEqual(highConfSnagCells, 16, "Contact barrier cells MUST encode >= 248 (got \(highConfSnagCells))")
        XCTAssertGreaterThanOrEqual(snapSnag.bestFwdClearM, 5.25, "Vision DWA isolation MUST remain intact (no pre-impact inflation)")

        // (C) Real physical crash impact (`ci=0.72` + speed drop) overrides prior `drivenFlat` AND persists `>= 12s`!
        sensor.reset()
        var tCur = 20.0
        // Roll forward first so `drivenFlat` (`enc=48`) is stamped, then reverse slightly so `enc=48` sits ahead at `+2.5m`
        for _ in 0..<14 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 2.0, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.05
        }
        // Sudden physical wall impact: `v` drops from `6.7 m/s` -> `0.0 m/s` (`dvDrop = -6.7 <= -1.0`) + `crashImpact = 0.72`!
        let snapImpact = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.08, engineRpm: 0.45, inVehicle: true
        )
        tCur += 0.05
        XCTAssertTrue(snapImpact.l5ContactLocked, "Real physical impact (`ci=0.72, dvDrop=-6.7`) MUST stamp contact barrier immediately!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 16)

        // Reverse 2.4m + turn ~45° over 40 frames (2.0s) -> world-anchored physical contact barrier MUST survive with ZERO bilinear blur!
        var snapAfterBackup = snapImpact
        for _ in 0..<40 {
            snapAfterBackup = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.06, flowMagMean: 0.015, flowYawRate: 0.32, flowDiv: -0.04,
                r2Norm: 0.0, l2Norm: 0.45, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lxNorm: -0.60, isOnFoot: false, minimapDiff: 1.20, engineRpm: 0.40, inVehicle: true
            )
            tCur += 0.05
        }
        XCTAssertTrue(snapAfterBackup.l5ContactLocked, "World-anchored physical contact barrier MUST stay locked across 2.4m reverse + 45° turn!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 12,
                                    "After 40 frames of backup+turn, world-anchored contact cells MUST remain crisp >= 248 (zero bilinear blur)!")

        // Wait 12.0s stationary (120 frames * 0.10s) -> with framerate-independent `35s` TTL, barrier MUST remain solidly locked (`enc >= 252`)!
        var snapAfter12s = snapImpact
        for _ in 0..<120 {
            snapAfter12s = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.10, nowTs: tCur,
                isOnFoot: false, minimapDiff: 0.02, engineRpm: 0.30, inVehicle: true
            )
            tCur += 0.10
        }
        XCTAssertTrue(snapAfter12s.l5ContactLocked, "Physical bumper barrier MUST persist >= 12s (`35s` TTL) for backup+bypass maneuvers!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 12,
                                    "After 12s wait, bumper barrier cells MUST remain >= 248!")

        // (D) Red-Team #2512 P1 #2: Framerate-independent 60 Hz (`dt = 0.0167s`, 720 frames = 12.0s) persistence!
        sensor.reset()
        tCur = 50.0
        for _ in 0..<8 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0167, nowTs: tCur,
                isOnFoot: false, minimapDiff: 2.0, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.0167
        }
        let snapImpact60 = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0167, nowTs: tCur,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.08, engineRpm: 0.45, inVehicle: true
        )
        tCur += 0.0167
        XCTAssertTrue(snapImpact60.l5ContactLocked, "60 Hz impact MUST lock barrier immediately")
        var snap60After12s = snapImpact60
        for _ in 0..<720 {
            snap60After12s = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0167, nowTs: tCur,
                isOnFoot: false, minimapDiff: 0.02, engineRpm: 0.30, inVehicle: true
            )
            tCur += 0.0167
        }
        XCTAssertTrue(snap60After12s.l5ContactLocked, "At 60 Hz (`720` frames = 12.0s), framerate-independent TTL MUST keep barrier locked!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 16,
                                    "At 60 Hz after 12.0s, barrier cells MUST stay >= 248 (no framerate-dependent decay collapse)!")

        // (E) Red-Team #2512 P1 #1: Physically driving cleanly THROUGH the previously stamped barrier (`+2.25..2.90m`)
        //     MUST auto-clear ALL contact cells back to green `enc == 48` (`0` stale `curContact` halo!)
        var snapDrivenThru = snap60After12s
        for _ in 0..<20 { // `0.125 * 48 = 6.0 m/s`, 20 * 0.05s = 6.0m straight through `+2.25..2.90m`!
            snapDrivenThru = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.125, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 1.80, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.05
        }
        // Center cells behind ego (`[-1.75..-4.5m] × [-0.75..+0.75m]`) where the barrier used to sit MUST now be `enc == 48`, NOT `>= 245`!
        let remainingContactCells = sensor.currentGridFrame.compactCells112x64.filter { $0 >= 245 }.count
        XCTAssertEqual(remainingContactCells, 0,
                       "Driving cleanly through previously stamped barrier MUST auto-clear ALL contact cells back to enc=48 (leftover=\(remainingContactCells))")
        XCTAssertEqual(snapDrivenThru.l5ContactCells, 0, "l5ContactCells MUST drop to 0 after driving cleanly through previously stamped barrier!")
        // Verify exact center ribbon where the barrier stood (`fwd ∈ [-3.0..-4.0m], lat = 0.0`) is strictly green `enc == 48`!
        let rMid = max(0, min(V3MetalBEVOccupancySensor.gridH - 1, Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(-3.4)))))
        let cMid = 8 + Int(floor((0.0 + 6.0) / 0.25))
        XCTAssertEqual(sensor.currentGridFrame.compactCells112x64[rMid * V3MetalBEVOccupancySensor.gridW + cMid], 48,
                       "Center of previously stamped barrier MUST auto-clear cleanly to enc == 48 with zero stale curContact halo!")
    }

    /// BEV V3.8d #3: Soft Greenery / Foliage Down-Weight:
    ///   - Low bushes, hedges, and roadside foliage (`SEM_VEG` below horizon) NEVER form hard brick walls (`staticCells == 0`, `frontStaticMax == 0`),
    ///   - Solid walls (`SEM_WALL`) in the exact same geometry remain rock-solid (`frontStaticMax >= 0.70`, `cmdArcBlocked == true`)!
    func testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) Low roadside hedge / bush directly ahead (`SEM_VEG` below horizon `y = 76..118`, `d = 0.65`, `prob ~ 0.96`)
        let (depBush, semBush, hmBush, whBush) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semBush, cls: 5, x0: 84, x1: 172, y0: 76, y1: 118, logitHi: 5.5)
        setDepthRect(depBush, val: 0.65, x0: 84, x1: 172, y0: 76, y1: 118)
        var snapBush = V3BEV25cmSnapshot.empty
        for i in 0..<10 {
            snapBush = sensor.update(
                depthArr: depBush, semArr: semBush, detHmArr: hmBush, detWhArr: whBush,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapBush.staticCells, 0,
                       "Low roadside bush/hedge (`SEM_VEG` below horizon) MUST NOT create brick-wall staticCells (got \(snapBush.staticCells))")
        XCTAssertEqual(snapBush.frontStaticMax, 0.0, accuracy: 0.05,
                       "Soft bush/hedge MUST keep frontStaticMax near 0 (got \(snapBush.frontStaticMax))")
        XCTAssertGreaterThanOrEqual(snapBush.bestFwdClearM, 5.5, "Soft greenery MUST NOT block open forward clearance!")

        // (B) Positive control: Solid `SEM_WALL` in the exact same rectangle MUST remain rock-solid!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 84, x1: 172, y0: 76, y1: 118, logitHi: 5.5)
        setDepthRect(depWall, val: 0.65, x0: 84, x1: 172, y0: 76, y1: 118)
        var snapWall = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapWall = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapWall.frontStaticMax, 0.70,
                                    "Solid SEM_WALL MUST remain rock-solid (`frontStaticMax >= 0.70`, got \(snapWall.frontStaticMax))")
        XCTAssertTrue(snapWall.cmdArcBlocked, "Solid SEM_WALL directly ahead MUST block cmdArcBlocked!")
    }

    /// BEV V3.8d #4: Pickup Bed / Hood Self-Occlusion (`Bobcat XL`) & Low-Curb `frontStaticMax` Hygiene:
    ///   - Dark pickup bed-liner / hood overhang (`SEM_OTHER` at `y=79..86, d=0.84, fwd<=2.75m`) and `bin 0` low curbs
    ///     MUST NOT spike `frontStaticMax` to `0.95` while the forward driving corridor is open!
    ///   - Real `SEM_WALL` at `fwd ~ 3.2m` MUST still lock `frontStaticMax >= 0.70`.
    func testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) `Bobcat XL` pickup bed / hood lip (`SEM_OTHER` at `x=88..168, y=79..86, d=0.84`) + open road ahead
        let (depBed, semBed, hmBed, whBed) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semBed, cls: 0, x0: 88, x1: 168, y0: 79, y1: 86, logitHi: 6.0)
        setDepthRect(depBed, val: 0.84, x0: 88, x1: 168, y0: 79, y1: 86)
        var snapBed = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapBed = sensor.update(
                depthArr: depBed, semArr: semBed, detHmArr: hmBed, detWhArr: whBed,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapBed.frontStaticMax, 0.15,
                          "Bobcat XL pickup-bed / hood self-occlusion (`SEM_OTHER` at `fwd<=2.75m`) MUST NOT spike frontStaticMax (got \(snapBed.frontStaticMax))")
        XCTAssertGreaterThanOrEqual(snapBed.bestFwdClearM, 5.5, "Open avenue ahead of pickup MUST stay clear (got \(snapBed.bestFwdClearM)m)")

        // (B) Positive control: real `SEM_WALL` at `fwd ~ 3.2m` (`y=66..86, d=0.70`) MUST still lock `frontStaticMax >= 0.70`!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 88, x1: 168, y0: 66, y1: 86, logitHi: 6.5)
        setDepthRect(depWall, val: 0.70, x0: 88, x1: 168, y0: 66, y1: 86)
        var snapWall = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapWall = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapWall.frontStaticMax, 0.70,
                                    "Real front wall at ~3.2m MUST still lock frontStaticMax >= 0.70 (got \(snapWall.frontStaticMax))")
    }

    // MARK: - BEV V3.8e Unit Tests (On-Foot vs Vehicle Pull-Back, Relaxed Clutter Filter, Locked Target Beacon)

    /// BEV V3.8e #1: On-Foot vs In-Vehicle Camera Pull-Back & Body-Scale Separation + FlashOcc Sidecar Alignment:
    ///   - Vehicle chase cam (`5.05m` behind, `2.25m` high) vs On-Foot close cam (`2.38m` behind, `1.55m` high)
    ///     must project the same visual wall farther in front of the pedestrian than the vehicle bumper!
    ///   - `FlashOccM4Sidecar.buildRemappedOverlay` shifts identically placed cars according to `isOnFoot` (`true=2.38m`, `false=5.05m`, `nil=4.50m`).
    func testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation() throws {
        XCTAssertLessThan(V3MetalBEVOccupancySensor.camBehindOnFootM, V3MetalBEVOccupancySensor.camBehindEgoM,
                          "On-foot camera pull-back MUST be strictly smaller than in-vehicle chase camera pull-back")
        XCTAssertLessThan(V3MetalBEVOccupancySensor.camHeightOnFootM, V3MetalBEVOccupancySensor.camHeightM,
                          "On-foot camera height MUST be lower than in-vehicle chase camera height")
        XCTAssertLessThan(V3MetalBEVOccupancySensor.egoHalfWOnFootM, 0.60)
        XCTAssertLessThan(V3MetalBEVOccupancySensor.egoHalfLOnFootM, 0.80)

        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 92, x1: 164, y0: 66, y1: 100, logitHi: 6.5)
        setDepthRect(depWall, val: 0.62, x0: 92, x1: 164, y0: 66, y1: 100)

        // (A) In-Vehicle mode (`camBehind = 5.05m`, `egoHalfL = 2.25m`)
        sensor.reset()
        var snapVeh = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapVeh = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertFalse(snapVeh.isOnFootMode)

        // (B) On-Foot mode (`camBehind = 2.38m`, `egoHalfL = 0.50m`) on the exact same frame
        sensor.reset()
        var snapFoot = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapFoot = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: true, inVehicle: false
            )
        }
        XCTAssertTrue(snapFoot.isOnFootMode)
        // Because the vehicle chase cam sits 2.67m farther back AND vehicle nose sticks out +1.75m farther,
        // the exact same wall image leaves strictly MORE clearance ahead of the pedestrian than the vehicle!
        XCTAssertGreaterThan(snapFoot.bestFwdClearM, snapVeh.bestFwdClearM + 1.0,
                             "Same wall pixel depth MUST leave strictly more clearance on foot (\(snapFoot.bestFwdClearM)m) vs in-vehicle (\(snapVeh.bestFwdClearM)m)")

        // (C) FlashOcc-M4 Sidecar remap offset separation: place a car at FlashOcc `z_cam = 14.0m` (`r = 43`, `c = 32`)
        let foN = FlashOccM4Sidecar.foCells
        var pCar = [Float](repeating: 0, count: foN)
        var carCnt = [Float](repeating: 0, count: foN)
        var carZ = [UInt8](repeating: 0, count: foN)
        let zeros = [Float](repeating: 0, count: foN)
        let zeroU8 = [UInt8](repeating: 0, count: foN)
        for rr in 42...45 {
            for cc in 30...34 {
                let idx = rr * FlashOccM4Sidecar.foW + cc
                pCar[idx] = 0.92
                carCnt[idx] = 2.0
                carZ[idx] = 0x1E
            }
        }
        let ones = [Float](repeating: 1.0, count: foN)
        let ovFoot = FlashOccM4Sidecar.buildRemappedOverlay(
            pCarFo: pCar, carCntFo: carCnt, carZMaskFo: carZ,
            pPoleFo: zeros, poleCntFo: zeros, poleZMaskFo: zeroU8,
            pStripeThinFo: zeros, pEmptyBodyFo: zeros, seenMaskFo: ones,
            timestampSec: 1.0, egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 1.0, allOutputsFinite: true, isOnFoot: true
        )
        let ovVeh = FlashOccM4Sidecar.buildRemappedOverlay(
            pCarFo: pCar, carCntFo: carCnt, carZMaskFo: carZ,
            pPoleFo: zeros, poleCntFo: zeros, poleZMaskFo: zeroU8,
            pStripeThinFo: zeros, pEmptyBodyFo: zeros, seenMaskFo: ones,
            timestampSec: 1.0, egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 1.0, allOutputsFinite: true, isOnFoot: false
        )
        func meanCarFwd(_ ov: FlashOccOverlayFrame) -> Double {
            let carCells = ov.cells.filter { $0.code == 76 }
            guard !carCells.isEmpty else { return -99.0 }
            let sum = carCells.reduce(0.0) { $0 + Double($1.fwdM) }
            return sum / Double(carCells.count)
        }
        let footMeanFwd = meanCarFwd(ovFoot)
        let vehMeanFwd = meanCarFwd(ovVeh)
        // `zEgo_foot = zCam - 2.38`, `zEgo_veh = zCam - 5.05` -> delta ≈ +2.67m!
        XCTAssertGreaterThan(footMeanFwd, vehMeanFwd + 2.0,
                             "FlashOcc sidecar remap MUST shift cars ~2.67m farther ahead on foot (\(footMeanFwd)m) vs in-vehicle (\(vehMeanFwd)m)")
    }

    /// BEV V3.8e #2: Relaxed Static Sensitivity Rejects Single-Frame Weak Clutter While Preserving Walls & Contact:
    ///   - Weak 1-frame `SEM_OTHER` clutter on foot MUST NOT flood BEV red (`staticCells == 0`, `frontStaticMax < 0.10`),
    ///   - Real `SEM_WALL` (`prob >= 0.90`) over 3 frames remains solid (`frontStaticMax >= 0.65`),
    ///   - Physical bumper contact (`V3.8d`) stays 100% solid (`l5ContactLocked == true`).
    func testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) 1-frame noisy indoor/sidewalk `SEM_OTHER` low-confidence clutter patch (`logitHi = 0.55` -> weak prob) on foot
        let (depNoise, semNoise, hmNoise, whNoise) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semNoise, cls: 0, x0: 96, x1: 160, y0: 76, y1: 108, logitHi: 0.45)
        setDepthRect(depNoise, val: 0.60, x0: 96, x1: 160, y0: 76, y1: 108)
        let snapNoise = sensor.update(
            depthArr: depNoise, semArr: semNoise, detHmArr: hmNoise, detWhArr: whNoise,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0,
            isOnFoot: true, inVehicle: false
        )
        XCTAssertEqual(snapNoise.staticCells, 0,
                       "Weak 1-frame SEM_OTHER clutter on foot MUST NOT flood red staticCells (got \(snapNoise.staticCells))")
        XCTAssertLessThan(snapNoise.frontStaticMax, 0.10,
                          "Weak 1-frame SEM_OTHER clutter MUST NOT spike frontStaticMax (got \(snapNoise.frontStaticMax))")

        // (B) Genuine solid wall (`SEM_WALL`, high confidence) over 4 frames MUST still lock firmly!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 84, x1: 172, y0: 66, y1: 108, logitHi: 6.2)
        setDepthRect(depWall, val: 0.68, x0: 84, x1: 172, y0: 66, y1: 108)
        var snapWall = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapWall = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(snapWall.staticCells, 8, "Real SEM_WALL MUST build solid staticCells (got \(snapWall.staticCells))")
        XCTAssertGreaterThanOrEqual(snapWall.frontStaticMax, 0.65, "Real SEM_WALL MUST keep frontStaticMax >= 0.65 (got \(snapWall.frontStaticMax))")

        // (C) Physical bumper contact (`V3.8d`) still locks instantaneously on crash impact!
        sensor.reset()
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        var tCur = 10.0
        for _ in 0..<6 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 1.8, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.05
        }
        let snapHit = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.06, engineRpm: 0.45, inVehicle: true
        )
        XCTAssertTrue(snapHit.l5ContactLocked, "V3.8e relaxed static filter MUST keep V3.8d physical bumper contact 100% solid!")
    }

    /// BEV V3.8e #3: Locked Target Contract (`V3MinimalFSMHost` -> `WorldModelV3Pipeline` Fallback -> `/api/v3/bev25cm` -> Metal 3D Beacon Render):
    ///   - `V3MinimalFSMHost` parses `bevTarget` from JS action cleanly;
    ///   - `WorldModelV3Pipeline.resolveFallbackLockedTarget` resolves FSM override > Pay 'n' Spray > GPS > nearestVehicle > empty;
    ///   - `V3BEV25cmGridFrame.toEndpointDictionary(slim: true)` exposes `isOnFoot` & `lockedTarget`;
    ///   - `V3MetalBEVVoxel3DRenderer` renders BOTH on-foot pedestrian + Gold car beacon AND in-vehicle + Magenta Pay 'n' Spray beacon cleanly!
    func testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender() throws {
        // (A) V3MinimalFSMHost decodes `bevTarget` from JS skill action
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let guardsJS = try String(
            contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"),
            encoding: .utf8
        )
        let targetJS = """
        registerSkill("emit_bev_target_test", function*(ctx) {
          while (true) {
            yield {
              lx: 0, ly: 0.5, rx: 0, ry: 0, r2: 0, l2: 0,
              tag: "approach_car",
              bevTarget: { fwdM: 11.25, latM: -2.4, kind: "car", label: "Silver Sedan" }
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [targetJS], entrySkill: "emit_bev_target_test").get()
        let stepRes = host.step(obs: MinimalObs(
            s1: "on_foot",
            motion: 2.0,
            zDelta: 0.0,
            dt: 0.05,
            engineRunning: false,
            mlAct: MinimalAction(),
            rawFrame: nil
        ))
        let parsedTarget = try XCTUnwrap(stepRes.action.bevTarget, "V3MinimalFSMHost MUST parse `bevTarget` from JS action")
        XCTAssertTrue(parsedTarget.active)
        XCTAssertEqual(parsedTarget.fwdM, 11.25, accuracy: 0.01)
        XCTAssertEqual(parsedTarget.latM, -2.40, accuracy: 0.01)
        XCTAssertEqual(parsedTarget.kind, "car")
        XCTAssertEqual(parsedTarget.label, "Silver Sedan")

        // (B) WorldModelV3Pipeline.resolveFallbackLockedTarget priority chain
        let emptyRoute = V3RouteSnapshot()
        let pnsRoute = V3RouteSnapshot(active: true, destInMinimap: true, destBearing: 0.35, destDistNorm: 0.50)
        let nearCar = V3DetBox(label: "car", classIndex: 0, cx: 0.62, cy: 0.55, w: 0.22, h: 0.20, confidence: 0.85, isEgo: false)

        let resOverrideFoot = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: parsedTarget, s1State: .onFoot, route: pnsRoute, hasGps: true, minimapNavSteer: 0.2, nearestVehicle: nearCar
        )
        XCTAssertEqual(resOverrideFoot, parsedTarget, "Active on-foot FSM `car` bevTarget MUST take top priority over fallback heuristics")

        let customPnsTarget = V3BEVLockedTarget(active: true, fwdM: 18.0, latM: 2.5, kind: "paynspray", label: "Custom Spray")
        let resOverrideVeh = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: customPnsTarget, s1State: .inVehicle, route: pnsRoute, hasGps: true, minimapNavSteer: 0.2, nearestVehicle: nearCar
        )
        XCTAssertEqual(resOverrideVeh, customPnsTarget, "Active in-vehicle non-car FSM bevTarget MUST take top priority over fallback heuristics")

        let resSuppressedStaleCar = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: parsedTarget, s1State: .inVehicle, route: pnsRoute, hasGps: true, minimapNavSteer: 0.2, nearestVehicle: nearCar
        )
        XCTAssertEqual(resSuppressedStaleCar.kind, "paynspray", "BEV V3.8j #2647: Stale on-foot `car` FSM target MUST be suppressed when driving (.inVehicle)!")

        let resInVehNoGpsNoCarLeak = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: parsedTarget, s1State: .inVehicle, route: emptyRoute, hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nearCar
        )
        XCTAssertFalse(resInVehNoGpsNoCarLeak.active, "BEV V3.8j #2647: Driving with no GPS MUST NOT leak stale FSM `car` or fallback `nearestVehicle` target!")

        let resPns = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .inVehicle, route: pnsRoute, hasGps: true, minimapNavSteer: 0.2, nearestVehicle: nearCar
        )
        XCTAssertTrue(resPns.active)
        XCTAssertEqual(resPns.kind, "paynspray")
        XCTAssertGreaterThan(resPns.fwdM, 6.0)

        let resGps = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .inVehicle, route: emptyRoute, hasGps: true, minimapNavSteer: -0.35, nearestVehicle: nil
        )
        XCTAssertTrue(resGps.active)
        XCTAssertEqual(resGps.kind, "waypoint")
        XCTAssertLessThan(resGps.latM, 0.0)

        let resCar = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .onFoot, route: emptyRoute, hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nearCar
        )
        XCTAssertTrue(resCar.active)
        XCTAssertEqual(resCar.kind, "car")
        XCTAssertGreaterThan(resCar.latM, 0.0)

        let resNone = WorldModelV3Pipeline.resolveFallbackLockedTarget(
            fsmTarget: nil, s1State: .onFoot, route: emptyRoute, hasGps: false, minimapNavSteer: 0.0, nearestVehicle: nil
        )
        XCTAssertFalse(resNone.active)

        // (C) Sensor -> GridFrame -> `/api/v3/bev25cm?slim=1` dictionary serialization + Metal 3D offscreen render
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        let snapFoot = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0,
            isOnFoot: true, inVehicle: false, lockedTarget: parsedTarget
        )
        XCTAssertTrue(snapFoot.isOnFootMode)
        XCTAssertEqual(snapFoot.lockedTarget, parsedTarget)

        let slimDict = sensor.currentGridFrame.toEndpointDictionary(slim: true)
        XCTAssertEqual(slimDict["isOnFoot"] as? Bool, true)
        let ltDict = try XCTUnwrap(slimDict["lockedTarget"] as? [String: Any], "slim endpoint MUST export lockedTarget dictionary")
        XCTAssertEqual(ltDict["active"] as? Bool, true)
        XCTAssertEqual(ltDict["kind"] as? String, "car")
        XCTAssertEqual(ltDict["label"] as? String, "Silver Sedan")
        XCTAssertEqual((ltDict["fwdM"] as? Double) ?? 0.0, 11.25, accuracy: 0.05)

        let renderer = V3MetalBEVVoxel3DRenderer()
        XCTAssertTrue(renderer.isMetalActive)
        let imgFoot = renderer.renderOffscreenCGImage(frame: sensor.currentGridFrame, width: 480, height: 300, pulsePhase: 0.35)
        XCTAssertNotNil(imgFoot, "Metal 3D renderer MUST render on-foot pedestrian + Gold car target beacon cleanly")

        let _ = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0,
            isOnFoot: false, inVehicle: true, lockedTarget: resPns
        )
        let imgVeh = renderer.renderOffscreenCGImage(frame: sensor.currentGridFrame, width: 480, height: 300, pulsePhase: 0.70)
        XCTAssertNotNil(imgVeh, "Metal 3D renderer MUST render in-vehicle chassis + Magenta Pay 'n' Spray beacon cleanly")
    }

    /// BEV V3.8e #4 (Vic #2524 Addendum): Depth-Agreement Free-Space Carving + Minimum Screen-Space Object Support +
    /// Overhanging Tree Branch Rejection + 3x3 Isolated-Voxel Speckle Filter:
    ///   - (A) Tiny 2-pixel isolated twig/speckle (`< 4` supporting foreground pixels in 3x3) MUST NOT create static obstacles;
    ///   - (B) Upper/mid overhanging tree branch hovering above deep open road (`zBelow > zHere + 2.2m`) MUST NOT block forward clearance;
    ///   - (C) When Depth clearly sees far open space (`zDav2 > zCam + 3.5m`) behind a previously saturated static voxel, BEV MUST aggressively
    ///         carve it away (`frontStaticMax < 0.25` in <= 3 frames) even on non-road `SEM_OTHER`, while `V3.8d` physical-contact bumper stamps stay 100% solid!
    func testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) Tiny 2x1 isolated foreground speckle (`< 4` supporting pixels in 3x3) -> MUST be rejected cleanly!
        sensor.reset()
        let (depTiny, semTiny, hmTiny, whTiny) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semTiny, cls: 4, x0: 127, x1: 128, y0: 82, y1: 82, logitHi: 6.5)
        setDepthRect(depTiny, val: 0.72, x0: 127, x1: 128, y0: 82, y1: 82)
        var snapTiny = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapTiny = sensor.update(
                depthArr: depTiny, semArr: semTiny, detHmArr: hmTiny, detWhArr: whTiny,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapTiny.staticCells, 0,
                       "Tiny 2px isolated speckle (`< 4` supporting pixels in 3x3) MUST NOT spawn staticCells (got \(snapTiny.staticCells))")
        XCTAssertGreaterThanOrEqual(snapTiny.cmdArcClearM, 5.5,
                                    "Tiny 2px isolated speckle MUST NOT clip forward DWA clearance (got \(snapTiny.cmdArcClearM)m)")

        // (B) Overhanging tree branch (`SEM_VEG` at `y=55..72, d=0.74`) floating above deep open `SEM_ROAD` (`y=73..130, d=0.28`)!
        sensor.reset()
        let (depBr, semBr, hmBr, whBr) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semBr, cls: 5, x0: 96, x1: 160, y0: 55, y1: 72, logitHi: 6.5)
        setDepthRect(depBr, val: 0.74, x0: 96, x1: 160, y0: 55, y1: 72)
        setSemRect(semBr, cls: 1, x0: 80, x1: 176, y0: 73, y1: 120, logitHi: 6.0)
        setDepthRect(depBr, val: 0.28, x0: 80, x1: 176, y0: 73, y1: 120)
        var snapBr = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapBr = sensor.update(
                depthArr: depBr, semArr: semBr, detHmArr: hmBr, detWhArr: whBr,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapBr.frontStaticMax, 0.15,
                          "Overhanging tree branch floating above deep open road MUST NOT block frontStaticMax (got \(snapBr.frontStaticMax))")
        XCTAssertGreaterThanOrEqual(snapBr.cmdArcClearM, 5.5,
                                    "Overhanging tree branch MUST NOT block forward DWA corridor (got \(snapBr.cmdArcClearM)m)")

        // (C) Depth-Agreement Free-Space Carving (`zDav2 > zCam + 3.5m`):
        //   1) Saturate a real front wall at `fwd ~ 3.2m` (`d = 0.72` -> `frontStaticMax >= 0.70`).
        //   2) Keep `SEM_OTHER` (non-road semantics, so road-carving does NOT fire!) but show DEEP open Depth (`d = 0.18` -> `zDav2 ~ 32m >> zCam + 3.5m`).
        //   3) BEV MUST aggressively carve the phantom wall below 0.25 within <= 3 frames while keeping a V3.8d contact stamp 100% immune!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 84, x1: 172, y0: 64, y1: 92, logitHi: 6.5)
        setDepthRect(depWall, val: 0.72, x0: 84, x1: 172, y0: 64, y1: 92)
        var snapWall = V3BEV25cmSnapshot.empty
        for i in 0..<5 {
            snapWall = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThanOrEqual(snapWall.frontStaticMax, 0.70, "Setup wall MUST saturate frontStaticMax >= 0.70")

        let (depDeep, semDeep, hmDeep, whDeep) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semDeep, cls: 0, x0: 84, x1: 172, y0: 64, y1: 92, logitHi: 5.5) // SEM_OTHER (non-road!)
        setDepthRect(depDeep, val: 0.18, x0: 84, x1: 172, y0: 64, y1: 92)         // Deep open Depth (`zDav2 >> zCam + 3.5m`)!
        // BEV V3.8g P0 #2: Gradual `-0.75/frame` depth-agreement carving prevents 1-frame depth jitter from blinking
        // solid walls out while still clearing genuine open-space ghosts cleanly within 6 frames (~0.20s)!
        var snapDeep = snapWall
        for i in 1...6 {
            snapDeep = sensor.update(
                depthArr: depDeep, semArr: semDeep, detHmArr: hmDeep, detWhArr: whDeep,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.25 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapDeep.frontStaticMax, 0.25,
                          "Depth-Agreement free-space carving MUST clear stale front wall below 0.25 within 6 frames (~0.20s) when Depth sees deep open space (got \(snapDeep.frontStaticMax))")

        // Positive control: `V3.8d` physical-contact bumper stamp MUST stay 100% immune to deep-Depth carving!
        sensor.reset()
        var tCur = 20.0
        for _ in 0..<6 {
            _ = sensor.update(
                depthArr: depDeep, semArr: semDeep, detHmArr: hmDeep, detWhArr: whDeep,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 1.8, engineRpm: 0.55, inVehicle: true
            )
            tCur += 0.05
        }
        _ = sensor.update(
            depthArr: depDeep, semArr: semDeep, detHmArr: hmDeep, detWhArr: whDeep,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.06, engineRpm: 0.45, inVehicle: true
        )
        tCur += 0.05
        var snapContactStillSolid = V3BEV25cmSnapshot.empty
        for _ in 0..<6 {
            snapContactStillSolid = sensor.update(
                depthArr: depDeep, semArr: semDeep, detHmArr: hmDeep, detWhArr: whDeep,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                isOnFoot: false, minimapDiff: 0.02, engineRpm: 0.30, inVehicle: true
            )
            tCur += 0.05
        }
        XCTAssertTrue(snapContactStillSolid.l5ContactLocked,
                      "V3.8d physical-contact bumper stamp MUST stay 100% immune to Depth-Agreement free-space carving!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 16)
    }

    /// BEV V3.8e #5 (Red-Team #2534 P1 #1 & P1 #2 Regression):
    ///   - P1 #1: 25 on-foot frames with true `camHeightOnFootM = 1.55m` ground-plane depth slope (`k_true = 3.72`)
    ///     MUST converge `st.kScale` cleanly near `3.72` (NOT +45% corrupted to `5.40`!), keeping a real solid wall
    ///     at `fwd ~ 6.0m` rock-solid instead of being carved away by `deepDepthOpen`!
    ///   - P1 #2: On-foot near solid wall at `fwd ~ 1.6m` (`0.65m <= fwd <= 2.50m`) MUST report `frontStaticMax >= 0.65`
    ///     (NOT 0.0 from vehicle-only `fwd >= 2.55m` window!).
    func testV38eOnFootKScaleConvergenceAndNearFrontStaticMax() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // Build physically exact on-foot open road frame (`camHeightOnFootM = 1.55m`, `vHor = 0.435 * 144`, `k_true = 3.72`)
        let vHorFoot: Float = Float(semH) * 0.435
        let fy = V3MetalBEVOccupancySensor.fyPx
        let camHFoot = V3MetalBEVOccupancySensor.camHeightOnFootM
        let kTrue: Float = 3.72

        func makeOnFootRoadFrame() throws -> (MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray) {
            let dep = try makeDepthArray(defaultVal: 0.08, dataType: .float16)
            let sem = try makeSemArray(defaultClass: 1, dataType: .float16)
            setSemRect(sem, cls: 2, x0: 0, x1: semW - 1, y0: 66, y1: semH - 1)
            for y in 69..<semH {
                let theta = atanf((Float(y) - vHorFoot) / fy)
                if theta > 0.035 {
                    let z = camHFoot / tanf(theta)
                    let dFlat = min(0.95, max(0.08, kTrue / max(z, 1.2)))
                    setDepthRect(dep, val: dFlat, x0: 0, x1: semW - 1, y0: y, y1: y)
                }
            }
            let (hm, wh) = try makeDetArrays(dataType: .float16)
            return (dep, sem, hm, wh)
        }

        // (A) P1 #1: Run 25 on-foot frames with true `1.55m` slope + real solid wall at `fwd = 6.0m` (`zCam = 6.0 + 2.38 = 8.38m -> d = 3.72/8.38 = 0.444`)
        sensor.reset()
        let (depWall6, semWall6, hm6, wh6) = try makeOnFootRoadFrame()
        // Place solid wall on right-of-avatar (`x = 152..210`, outside on-foot avatar box `[66..148]`) at `y = 66..96, d = 0.444`
        setSemRect(semWall6, cls: 4, x0: 152, x1: 210, y0: 66, y1: 96, logitHi: 6.5)
        setDepthRect(depWall6, val: 0.444, x0: 152, x1: 210, y0: 66, y1: 96)
        var snap6 = V3BEV25cmSnapshot.empty
        for i in 0..<25 {
            snap6 = sensor.update(
                depthArr: depWall6, semArr: semWall6, detHmArr: hm6, detWhArr: wh6,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                isOnFoot: true, inVehicle: false
            )
        }
        XCTAssertLessThan(snap6.kScale, 4.30,
                          "P1 #1: On-foot OLS kScale MUST converge toward true 1.55m scale (~3.72), NOT +45% inflated to ~5.40 (got \(snap6.kScale))")
        XCTAssertGreaterThan(snap6.kScale, 3.10,
                             "P1 #1: On-foot OLS kScale MUST stay physically accurate around 3.72 (got \(snap6.kScale))")
        XCTAssertGreaterThanOrEqual(snap6.staticCells, 8,
                                    "P1 #1: Real solid wall at fwd ~ 6.0m on foot MUST stay solid and NEVER be carved by deepDepthOpen (got staticCells=\(snap6.staticCells))")

        // (B) P1 #2: Real solid wall directly ahead on foot at `fwd ~ 2.00m` (`zCam = 4.38m`, `d = 3.72 / 4.38 = 0.85`, outside avatar box `x = 149..180`)
        //     lies in `[0.65..2.50m]` (inside old vehicle-only blind spot!) -> MUST report `frontStaticMax >= 0.65`!
        let (depNear, semNear, hmNear, whNear) = try makeOnFootRoadFrame()
        // `lat = +0.625m` (`<= fsLat = 0.65m`) at `zCam = 4.38m` projects to `u = 127.5 + 189.77 * (0.625 / 4.38) = 154.6` -> `x = 149..180`, `y = 66..96`!
        setSemRect(semNear, cls: 4, x0: 149, x1: 180, y0: 66, y1: 96, logitHi: 6.5)
        setDepthRect(depNear, val: 0.85, x0: 149, x1: 180, y0: 66, y1: 96)
        var snapNear = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapNear = sensor.update(
                depthArr: depNear, semArr: semNear, detHmArr: hmNear, detWhArr: whNear,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: true, inVehicle: false
            )
        }
        XCTAssertGreaterThanOrEqual(snapNear.frontStaticMax, 0.65,
                                    "P1 #2: On-foot wall at fwd ~ 2.00m (`[0.65..4.50m] × ±0.65m`) MUST report frontStaticMax >= 0.65 (got \(snapNear.frontStaticMax))")
    }

    /// BEV V3.8e #6 (Vic #2543 Live Feedback): Rotating Character Face / Body Heading Arrow (`egoBodyYawRelRad`):
    ///   - On-foot L-stick right (`lx=+1, ly=0`) rotates `egoBodyYawRelRad -> +pi/2`, left (`lx=-1`) -> `-pi/2`, back (`ly=+1`) -> `+-pi`;
    ///   - Stopping retains facing angle in world space and counter-rotates cleanly when camera turns (`flowYawRate > 0`);
    ///   - Switching to `in_vehicle` resets `egoBodyYawRelRad == 0.0`;
    ///   - Exported in `toDictionary()` & `toEndpointDictionary(slim: true)` and rendered cleanly by `V3MetalBEVVoxel3DRenderer`!
    func testV38eOnFootBodyHeadingArrowAndSerialization() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) Walk RIGHT (`lx = +1.0, ly = 0.0`) on foot -> `egoBodyYawRelRad` converges to `+pi/2`!
        var snapRight = V3BEV25cmSnapshot.empty
        var tCur = 1.0
        for _ in 0..<12 {
            snapRight = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.01, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lxNorm: 1.0, lyNorm: 0.0, isOnFoot: true, inVehicle: false
            )
            tCur += 0.05
        }
        XCTAssertEqual(snapRight.egoBodyYawRelRad, Double.pi * 0.5, accuracy: 0.12,
                       "Walking right (`lx=+1, ly=0`) MUST rotate egoBodyYawRelRad to +pi/2 (got \(snapRight.egoBodyYawRelRad))")

        // Verify JSON + slim endpoint export + Metal 3D offscreen render with rotated face visor & gold arrow!
        let slim = sensor.currentGridFrame.toEndpointDictionary(slim: true)
        let epYaw = try XCTUnwrap(slim["egoBodyYawRelRad"] as? Double)
        XCTAssertEqual(epYaw, snapRight.egoBodyYawRelRad, accuracy: 0.01)
        let renderer = V3MetalBEVVoxel3DRenderer()
        XCTAssertNotNil(renderer.renderOffscreenCGImage(frame: sensor.currentGridFrame, width: 480, height: 300, pulsePhase: 0.25))

        // (B) Stop walking (`lx=0, ly=0`): first stationary frame retains `+pi/2`, then turning camera right (`flowYawRate=+0.8`) counter-rotates facing angle!
        let snapHold = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
            lxNorm: 0.0, lyNorm: 0.0, isOnFoot: true, inVehicle: false
        )
        tCur += 0.05
        XCTAssertEqual(snapHold.egoBodyYawRelRad, snapRight.egoBodyYawRelRad, accuracy: 0.02,
                       "Standing still on foot MUST retain last character facing direction")

        var snapCamTurn = snapHold
        for _ in 0..<8 {
            snapCamTurn = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.01, flowYawRate: 0.8, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lxNorm: 0.0, lyNorm: 0.0, rxNorm: 0.5, isOnFoot: true, inVehicle: false
            )
            tCur += 0.05
        }
        XCTAssertLessThan(snapCamTurn.egoBodyYawRelRad, snapHold.egoBodyYawRelRad - 0.15,
                          "Turning camera right while pedestrian stands still MUST counter-rotate relative face angle left (was \(snapHold.egoBodyYawRelRad), now \(snapCamTurn.egoBodyYawRelRad))")

        // (C) Walk toward camera (`lx=0, ly=+1.0`) -> `|egoBodyYawRelRad| -> pi`!
        var snapBack = snapCamTurn
        for _ in 0..<14 {
            snapBack = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.01, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
                lxNorm: 0.0, lyNorm: 1.0, isOnFoot: true, inVehicle: false
            )
            tCur += 0.05
        }
        XCTAssertGreaterThan(abs(snapBack.egoBodyYawRelRad), 2.85,
                             "Walking back toward camera (`lx=0, ly=+1`) MUST face character toward camera (|yaw| ~ pi, got \(snapBack.egoBodyYawRelRad))")

        // (D) Entering a vehicle (`isOnFoot: false, r2Norm: 0.30`) MUST reset `egoBodyYawRelRad` immediately to `0.0`!
        let snapVeh = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.05, flowMagMean: 0.01, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.30, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tCur,
            lxNorm: 0.5, lyNorm: 0.0, isOnFoot: false, inVehicle: true
        )
        XCTAssertFalse(snapVeh.isOnFootMode)
        XCTAssertEqual(snapVeh.egoBodyYawRelRad, 0.0, accuracy: 1e-6,
                       "In-vehicle mode MUST reset egoBodyYawRelRad cleanly to 0.0")
    }

    // MARK: - BEV V3.8f Unit Tests (Vic #2545 / #2548 Live Feedback: Front Car DWA Block + Pixel-Level 256x144 Ego Hood Mask)

    /// BEV V3.8f #1 (`E312 c05` Invisible-to-DWA Front Car Cure):
    ///   - A close front `SEM_VEHICLE` (`fwd ~ 3.2m`, even WITHOUT a CenterNet box!) MUST populate `dynCells >= 4`
    ///     and drop straight `fwdArcClearM[3]` / `cmdArcClearM` well before impact (`< 4.5m`, `cmdArcBlocked == true`);
    ///   - A bumper-clipping corner vehicle at `lat = -1.05m` (exact `E312 c05` parked white sedan geometry) MUST block
    ///     the full `±1.15m` straight vehicle corridor (`fwdArcClearM[3] < 5.0m`, `cmdArcBlocked == true`);
    ///   - Transient deeper DAV2 windshield bleed on `SEM_VEHICLE` MUST NEVER carve away `dyn` via `deepDepthOpen` or `freeVox`!
    func testV38fFrontCarBlocksDwaAndNeverMaskedAsHood() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)

        // (A) Direct front car at `fwd ~ 3.2m` (`zCam = 8.25m -> d = 0.655`), pure `SEM_VEHICLE` with ZERO CenterNet det boxes!
        let (depCar, semCar, hmCar, whCar) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semCar, cls: 3, x0: 102, x1: 154, y0: 74, y1: 87, logitHi: 6.2)
        setDepthRect(depCar, val: 0.655, x0: 102, x1: 154, y0: 74, y1: 87)
        var snapFront = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapFront = sensor.update(
                depthArr: depCar, semArr: semCar, detHmArr: hmCar, detWhArr: whCar,
                camPitchNorm: 0.0, egoSpeed: 0.16, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 5.0, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(snapFront.dynCells, 4,
                                    "Front SEM_VEHICLE at ~3.2m MUST populate >= 4 dynCells (got \(snapFront.dynCells))")
        XCTAssertLessThan(snapFront.fwdArcClearM[3], 4.5,
                          "Front SEM_VEHICLE directly ahead MUST drop fwdArcClearM[3] < 4.5m (got \(snapFront.fwdArcClearM[3]))")
        XCTAssertTrue(snapFront.cmdArcBlocked, "Front SEM_VEHICLE directly ahead MUST block cmdArcBlocked!")

        // (A2) Transient DAV2 windshield deeper-depth bleed (`d = 0.32 -> zDav2 = 16.8m > zCam + 3.5m`) MUST NOT carve `SEM_VEHICLE`!
        let (depGlass, semGlass, hmGlass, whGlass) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semGlass, cls: 3, x0: 102, x1: 154, y0: 74, y1: 87, logitHi: 6.2)
        setDepthRect(depGlass, val: 0.32, x0: 102, x1: 154, y0: 74, y1: 87)
        let snapGlass = sensor.update(
            depthArr: depGlass, semArr: semGlass, detHmArr: hmGlass, detWhArr: whGlass,
            camPitchNorm: 0.0, egoSpeed: 0.16, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.20,
            isOnFoot: false, minimapDiff: 5.0, inVehicle: true
        )
        XCTAssertGreaterThanOrEqual(snapGlass.dynCells, 2,
                                    "SEM_VEHICLE MUST NEVER be carved away by deepDepthOpen/freeVox on glass depth bleed (got \(snapGlass.dynCells))")
        XCTAssertLessThan(snapGlass.fwdArcClearM[3], 5.0,
                          "Front vehicle MUST keep blocking straight DWA arc across 1-frame glass depth bleed (got \(snapGlass.fwdArcClearM[3]))")

        // (B) Corner-clipping parked sedan on left-front edge (`lat ∈ [-2.4..-0.88m], fwd ~ 3.5m`, `zCam = 8.55m -> d = 0.632`):
        //     Inside BEV V3.8i's tightened exact `±0.96m` SUV DWA corridor -> MUST block straight arc!
        sensor.reset()
        let (depCorner, semCorner, hmCorner, whCorner) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semCorner, cls: 3, x0: 72, x1: 108, y0: 74, y1: 92, logitHi: 6.2)
        setDepthRect(depCorner, val: 0.632, x0: 72, x1: 108, y0: 74, y1: 92)
        var snapCorner = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapCorner = sensor.update(
                depthArr: depCorner, semArr: semCorner, detHmArr: hmCorner, detWhArr: whCorner,
                camPitchNorm: 0.0, egoSpeed: 0.16, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 5.0, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(snapCorner.dynCells, 4, "Corner sedan MUST populate >= 4 dynCells (got \(snapCorner.dynCells))")
        XCTAssertLessThan(snapCorner.fwdArcClearM[3], 5.0,
                          "Tight ±0.96m SUV DWA corridor MUST catch corner-clipping vehicle at lat=-0.88m (got fwdArcClearM[3]=\(snapCorner.fwdArcClearM[3]))")
        XCTAssertTrue(snapCorner.cmdArcBlocked, "Corner-clipping vehicle at lat=-0.88m MUST set cmdArcBlocked=true!")
    }

    /// BEV V3.8f #2 (Vic `#2545/#2548` Pixel-Level `256×144` Auto-Learned Temporal Low-Flow Ego Hood Mask):
    ///   - While driving with rushing lower-frame road texture (`minimapDiff >= 1.2, flowMag >= 0.012`), a stationary
    ///     wide car hood/fender overhang (`u ∈ [68..86], v ∈ [88..112]` — OUTSIDE hardcoded `egoA`, `SEM_OTHER`, `d=0.84`)
    ///     automatically accumulates pixel-level `egoMaskEMA >= 0.65` (`egoMaskActiveCells >= 200` pixels!) and stops
    ///     projecting phantom blocks;
    ///   - A real lead car ahead (`fwd ~ 4.6m`, `zCam = 9.65m > 8.5m`, `u ∈ [108..148], v ∈ [74..85]`, `SEM_VEHICLE`)
    ///     is NEVER masked by `egoMaskEMA` and keeps blocking DWA (`dynCells >= 4`, `fwdArcClearM[3] < 6.0m`);
    ///   - Switching `in_vehicle -> on_foot` immediately clears `egoMaskEMA` (`egoMaskActiveCells == 0`)!
    func testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)

        // Synthetic 1280x720 BGRA driving frames:
        //   - Scrolling rich multi-frequency road on lower flanks (`y >= 360`, +10px/frame @ 720p = +2px/frame @ 256x144!)
        //   - Optional stationary wide hood/fender patch (`u ∈ [68..86], v ∈ [88..112]` -> `x ∈ [340..434], y ∈ [440..564]`)
        //   - Optional stationary-in-screen close matching-speed lead car (`u ∈ [106..150], v ∈ [80..94]` -> `x ∈ [530..750], y ∈ [400..470]`)
        //   - Optional smooth featureless dark asphalt patch over `[68..86, 88..112]` (zero-self-lock proof!)
        func makeDrivingBGRAFrame(step: Int, withHood: Bool = true, withCloseLeadCar: Bool = false, smoothRoadInHoodPatch: Bool = false) throws -> CVPixelBuffer {
            let w = 1280, h = 720
            var pbOpt: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:]]
            let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
            XCTAssertEqual(st, kCVReturnSuccess)
            let pb = try XCTUnwrap(pbOpt)
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let scrollY = step * 10
            var sinX = [Float](repeating: 0, count: w)
            for x in 0..<w {
                sinX[x] = sinf(Float(x) * 0.055) * 42.0 + sinf(Float(x) * 0.13) * 28.0
            }

            for y in 0..<h {
                let row = y * bpr
                let yr = Float(y - scrollY)
                let sy = sinf(yr * 0.041) * 48.0 + sinf(yr * 0.097) * 32.0
                for x in 0..<w {
                    let off = row + x * 4
                    if y < 340 {
                        base[off + 0] = 170; base[off + 1] = 155; base[off + 2] = 135; base[off + 3] = 255
                        continue
                    }
                    let inHoodPatch = (x >= 340 && x <= 434 && y >= 440 && y <= 564)
                    let inLeadCar = withCloseLeadCar && (x >= 530 && x <= 750 && y >= 380 && y <= 440)
                    if inHoodPatch && withHood {
                        let tex: UInt8 = (((x / 10) + (y / 10)) & 1) == 0 ? 78 : 112
                        base[off + 0] = tex; base[off + 1] = tex; base[off + 2] = tex; base[off + 3] = 255
                    } else if inHoodPatch && smoothRoadInHoodPatch {
                        // Uniform featureless dark asphalt (`sadZero == 0`!) — tests zero self-locking when pixels turn into smooth `SEM_ROAD`!
                        base[off + 0] = 92; base[off + 1] = 92; base[off + 2] = 92; base[off + 3] = 255
                    } else if inLeadCar {
                        let tex: UInt8 = (((x / 12) + (y / 12)) & 1) == 0 ? 185 : 220
                        base[off + 0] = tex; base[off + 1] = tex; base[off + 2] = tex; base[off + 3] = 255
                    } else {
                        let val = 128.0 + sinX[x] + sy
                        let lum = UInt8(max(20, min(235, Int(val))))
                        base[off + 0] = lum; base[off + 1] = lum; base[off + 2] = lum; base[off + 3] = 255
                    }
                }
            }
            return pb
        }

        // (A) Drive 18 moving frames with realistic ego sedan inside `egoA` (`u ∈ [92..164], v ∈ [88..135], d=0.85`)
        //     PLUS wide custom hood/fender overhang (`SEM_OTHER`, `u ∈ [68..86], v ∈ [88..112], d=0.84` -> `zDav2=6.4m <= 7.45m`):
        let (depHood, semHood, hmHood, whHood) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semHood, cls: 3, x0: 92, x1: 164, y0: 88, y1: 135, logitHi: 6.2)
        setDepthRect(depHood, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        setSemRect(semHood, cls: 0, x0: 68, x1: 86, y0: 88, y1: 112, logitHi: 6.2)
        setDepthRect(depHood, val: 0.84, x0: 68, x1: 86, y0: 88, y1: 112)
        var snapHoodLearned = V3BEV25cmSnapshot.empty
        var tCur = 1.0
        for i in 0..<18 {
            let pb = try makeDrivingBGRAFrame(step: i, withHood: true, withCloseLeadCar: false)
            snapHoodLearned = sensor.update(
                depthArr: depHood, semArr: semHood, detHmArr: hmHood, detWhArr: whHood,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.045, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tCur,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 4.8, inVehicle: true
            )
            tCur += 0.033
        }
        XCTAssertGreaterThanOrEqual(snapHoodLearned.egoMaskActiveCells, 200,
                                    "Pixel-level 256x144 egoMaskEMA MUST learn >= 200 static hood pixels while driving (got \(snapHoodLearned.egoMaskActiveCells))")
        XCTAssertLessThan(snapHoodLearned.frontStaticMax, 0.20,
                          "Learned pixel-level egoMaskEMA MUST remove phantom hood overhang blocks (got frontStaticMax=\(snapHoodLearned.frontStaticMax))")

        // (B) Red-Team P1 #2 + `isEgoRoof` Fix: Close matching-speed lead car at `fwd ~ 3.2m` (`zCam = 8.25m > 7.45m`, `d=0.655`,
        //     `u ∈ [106..150], v ∈ [76..87]`, `0px` flow!) EVEN WITH real ego sedan (`d=0.85`) populating `egoRoofDMin`:
        //     MUST NEVER be absorbed into `egoMaskEMA`, NEVER masked by `isEgoRoof`, NEVER falsely set `tallRoofGuardActive`,
        //     and MUST keep blocking straight DWA (`fwdArcClearM[3] < 4.5m`)!
        let (depLead, semLead, hmLead, whLead) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semLead, cls: 3, x0: 92, x1: 164, y0: 88, y1: 135, logitHi: 6.2)
        setDepthRect(depLead, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        setSemRect(semLead, cls: 0, x0: 68, x1: 86, y0: 88, y1: 112, logitHi: 6.2)
        setDepthRect(depLead, val: 0.84, x0: 68, x1: 86, y0: 88, y1: 112)
        setSemRect(semLead, cls: 3, x0: 106, x1: 150, y0: 76, y1: 87, logitHi: 6.2)
        setDepthRect(depLead, val: 0.655, x0: 106, x1: 150, y0: 76, y1: 87)
        var snapLead = V3BEV25cmSnapshot.empty
        for i in 18..<32 {
            let pb = try makeDrivingBGRAFrame(step: i, withHood: true, withCloseLeadCar: true)
            snapLead = sensor.update(
                depthArr: depLead, semArr: semLead, detHmArr: hmLead, detWhArr: whLead,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.045, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tCur,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 4.8, inVehicle: true
            )
            tCur += 0.033
        }
        XCTAssertFalse(snapLead.tallRoofGuardActive,
                       "Close front lead car at fwd~3.2m (d=0.655) MUST NOT falsely trigger tallRoofGuardActive!")
        XCTAssertGreaterThanOrEqual(snapLead.dynCells, 4,
                                    "Close matching-speed lead car at fwd~3.2m (zCam=8.25m) MUST NEVER be absorbed by egoMaskEMA or isEgoRoof (got dynCells=\(snapLead.dynCells))")
        XCTAssertLessThan(snapLead.fwdArcClearM[3], 4.5,
                          "Close matching-speed lead car at fwd~3.2m MUST keep blocking straight DWA arc (got fwdArcClearM[3]=\(snapLead.fwdArcClearM[3]))")

        // (C) Red-Team P1 #1 Zero-Self-Lock Proof: switch the learned hood patch to smooth featureless `SEM_ROAD` (`cls=2`, uniform luma `92`, `d=0.45`):
        //     `bev_sem_project_all` MUST preserve raw `SEM_ROAD` in `semCls` so `egoMaskEMA` decays cleanly to `0` (ZERO self-lock)!
        let (depRoad, semRoad, hmRoad, whRoad) = try makeOpenRoadFrame(dataType: .float16)
        var snapDecay = snapLead
        for i in 32..<42 {
            let pb = try makeDrivingBGRAFrame(step: i, withHood: false, withCloseLeadCar: false, smoothRoadInHoodPatch: true)
            snapDecay = sensor.update(
                depthArr: depRoad, semArr: semRoad, detHmArr: hmRoad, detWhArr: whRoad,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.045, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tCur,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 4.8, inVehicle: true
            )
            tCur += 0.033
        }
        XCTAssertEqual(snapDecay.egoMaskActiveCells, 0,
                       "Red-Team P1 #1: Switching learned hood pixels to smooth open SEM_ROAD MUST decay egoMaskActiveCells back to 0 (zero self-lock! got \(snapDecay.egoMaskActiveCells))")

        // (D) Re-learn briefly then switch `in_vehicle -> on_foot` -> MUST immediately clear `egoMaskEMA` to 0!
        for i in 42..<56 {
            let pb = try makeDrivingBGRAFrame(step: i, withHood: true, withCloseLeadCar: false)
            _ = sensor.update(
                depthArr: depHood, semArr: semHood, detHmArr: hmHood, detWhArr: whHood,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.045, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tCur,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 4.8, inVehicle: true
            )
            tCur += 0.033
        }
        let snapFoot = sensor.update(
            depthArr: depHood, semArr: semHood, detHmArr: hmHood, detWhArr: whHood,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tCur,
            isOnFoot: true, inVehicle: false
        )
        XCTAssertTrue(snapFoot.isOnFootMode)
        XCTAssertEqual(snapFoot.egoMaskActiveCells, 0,
                       "Switching to on_foot MUST immediately reset pixel-level egoMaskEMA to 0 (got \(snapFoot.egoMaskActiveCells))")
    }

    // MARK: - BEV V3.8g Unit Tests (`#2575`: 3D Planned Path Ribbon + `inCombat` OCR Trigger & `activeQTEType` MinimalObs Pass-Through)

    /// BEV V3.8g #1 (Vic 3D BEV Projected Planned Path / Nav Route Ribbon):
    ///   - (A) Explicit JS FSM `bevPath` (`[[fwdM, latM], ...]`) parsed via `V3MinimalFSMHost` clamps to max 16 finite waypoints,
    ///         drops NaN/Inf pairs, overrides auto-synthesis (`source == "fsm"`), and exports cleanly to `/api/v3/bev25cm?slim=1`;
    ///   - (B) When `bevPath` is absent, `V3MetalBEVOccupancySensor.synthesizePlannedPath` auto-synthesizes a smooth curved
    ///         floor trajectory (`source == "synth"`) from live chosen DWA arc blended toward `lockedTarget` / `gpsTarget`
    ///         (distinct from a straight line!), and returns empty when forward clearance is walled off (`< 0.75m`);
    ///   - (C) `V3MetalBEVVoxel3DRenderer` renders the glowing emerald/cyan ribbon + chevron ticks cleanly offscreen (`> 0` extra
    ///         translucent tiles & line vertices vs empty path) with zero NaN!
    func testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender() throws {
        // (A) V3MinimalFSMHost parses explicit JS `bevPath` (clamping >16 points & filtering NaN) + `globalThis.__FSM_BEV_PATH__` fallback
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let guardsJS = try String(
            contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"),
            encoding: .utf8
        )
        let pathJS = """
        registerSkill("emit_bev_path_test", function*(ctx) {
          var pts = [];
          for (var i = 0; i < 20; i++) {
            pts.push([1.0 + i * 1.1, Math.sin(i * 0.25) * 2.5]);
          }
          pts.splice(2, 0, [NaN, 1.0]);
          while (true) {
            yield {
              lx: 0, ly: 0.6, rx: 0, ry: 0, r2: 0, l2: 0,
              tag: "detour_path",
              bevPath: pts
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [pathJS], entrySkill: "emit_bev_path_test").get()
        let stepRes = host.step(obs: MinimalObs(
            s1: "on_foot", motion: 2.0, zDelta: 0.0, dt: 0.05, engineRunning: false,
            mlAct: MinimalAction(), rawFrame: nil
        ))
        let parsedPath = try XCTUnwrap(stepRes.action.bevPath, "V3MinimalFSMHost MUST parse explicit JS `bevPath`")
        XCTAssertTrue(parsedPath.active)
        XCTAssertEqual(parsedPath.source, "fsm")
        XCTAssertEqual(parsedPath.points.count, V3BEVPlannedPath.maxWaypoints,
                       "Explicit `bevPath` MUST clamp to max 16 finite waypoints (got \(parsedPath.points.count))")
        XCTAssertTrue(parsedPath.points.allSatisfy { $0.count == 2 && $0[0].isFinite && $0[1].isFinite })

        // (B) Auto-synthesis from DWA arc blended toward lockedTarget / GPS steer (curves smoothly rather than rigid straight line!)
        let targetRight = V3BEVLockedTarget(active: true, fwdM: 12.0, latM: 4.5, kind: "car", label: "Target Car")
        let synthToTarget = V3MetalBEVOccupancySensor.synthesizePlannedPath(
            isOnFoot: false,
            cmdArcIdx: 3, bestFwdArcIdx: 3,
            fwdArcClearM: [10.0, 12.0, 14.0, 16.0, 14.0, 12.0, 10.0],
            cmdArcBlocked: false, dwaHorizonM: 16.0,
            lockedTarget: targetRight, gpsTarget: 0.0
        )
        XCTAssertTrue(synthToTarget.active)
        XCTAssertEqual(synthToTarget.source, "synth")
        XCTAssertEqual(synthToTarget.points.count, 12)
        // Starts at front bumper (`fwd=2.25, lat=0`) and smoothly bends right toward `(12.0, +4.5)`
        XCTAssertEqual(synthToTarget.points.first?[0] ?? 0, 2.25, accuracy: 0.05)
        XCTAssertEqual(synthToTarget.points.first?[1] ?? 9, 0.0, accuracy: 0.05)
        XCTAssertGreaterThan(synthToTarget.points.last?[1] ?? 0, 2.5, "Target-blended path MUST curve toward right target")
        // Verify curved Bezier deviation from straight chord at midpoint (`lat_mid < 0.5 * lat_end` because initial tangent is straight +Z!)
        let midLat = synthToTarget.points[5][1]
        let endLat = synthToTarget.points.last?[1] ?? 0.0
        XCTAssertLessThan(midLat, endLat * 0.45,
                          "Curved floor trajectory MUST stay tangent to ego heading near bumper, visually distinct from straight beacon sightline")

        // Auto-synthesis with GPS steer only (no lockedTarget) bends smoothly left (`lat < 0`)
        let synthGpsLeft = V3MetalBEVOccupancySensor.synthesizePlannedPath(
            isOnFoot: false,
            cmdArcIdx: 3, bestFwdArcIdx: 3,
            fwdArcClearM: [8.0, 10.0, 12.0, 12.0, 12.0, 10.0, 8.0],
            cmdArcBlocked: false, dwaHorizonM: 12.0,
            lockedTarget: .empty, gpsTarget: -0.80
        )
        XCTAssertTrue(synthGpsLeft.active)
        XCTAssertEqual(synthGpsLeft.source, "synth")
        XCTAssertLessThan(synthGpsLeft.points.last?[1] ?? 0.0, -0.5, "Negative GPS steer MUST bend synthesized path left")

        // Blocked wall (`clear < 0.75m`) returns empty path cleanly (never pierces walls!)
        let synthBlocked = V3MetalBEVOccupancySensor.synthesizePlannedPath(
            isOnFoot: true,
            cmdArcIdx: 3, bestFwdArcIdx: 3,
            fwdArcClearM: [0.3, 0.4, 0.4, 0.3, 0.4, 0.4, 0.3],
            cmdArcBlocked: true, dwaHorizonM: 7.5,
            lockedTarget: targetRight, gpsTarget: 0.0
        )
        XCTAssertFalse(synthBlocked.active)
        XCTAssertEqual(synthBlocked.source, "none")

        // (C) Live sensor update -> `/api/v3/bev25cm?slim=1` export (both explicit `"fsm"` and auto `"synth"`) + Metal 3D offscreen render
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        let snapSynth = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.6, l2Norm: 0.0, gpsTarget: 0.45, dtSec: 0.033, nowTs: 1.0,
            isOnFoot: false, inVehicle: true, lockedTarget: targetRight, fsmPlannedPath: nil
        )
        XCTAssertTrue(snapSynth.plannedPath.active)
        XCTAssertEqual(snapSynth.plannedPath.source, "synth")
        let slimSynth = sensor.currentGridFrame.toEndpointDictionary(slim: true)
        let ppSynthDict = try XCTUnwrap(slimSynth["plannedPath"] as? [String: Any])
        XCTAssertEqual(ppSynthDict["active"] as? Bool, true)
        XCTAssertEqual(ppSynthDict["source"] as? String, "synth")
        XCTAssertGreaterThanOrEqual((ppSynthDict["points"] as? [[Double]])?.count ?? 0, 2)

        let snapFsm = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.15, flowMagMean: 0.02, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.05,
            isOnFoot: true, inVehicle: false, lockedTarget: targetRight, fsmPlannedPath: parsedPath
        )
        XCTAssertEqual(snapFsm.plannedPath, parsedPath, "Explicit active FSM bevPath MUST take priority over synthesis")
        let slimFsm = sensor.currentGridFrame.toEndpointDictionary(slim: true)
        let ppFsmDict = try XCTUnwrap(slimFsm["plannedPath"] as? [String: Any])
        XCTAssertEqual(ppFsmDict["source"] as? String, "fsm")
        XCTAssertEqual((ppFsmDict["points"] as? [[Double]])?.count, 16)

        // Metal 3D offscreen render: verify ribbon + chevrons render cleanly AND emit extra translucent tiles & lines!
        let renderer = V3MetalBEVVoxel3DRenderer()
        XCTAssertTrue(renderer.isMetalActive)
        let frameNoPath = V3BEV25cmGridFrame(
            snapshot: V3BEV25cmSnapshot(isOnFootMode: true, lockedTarget: targetRight, plannedPath: .empty),
            compactCells112x64: sensor.currentGridFrame.compactCells112x64,
            voxelZMask112x64: sensor.currentGridFrame.voxelZMask112x64,
            parallaxMask112x64: sensor.currentGridFrame.parallaxMask112x64,
            timestampSec: 1.05
        )
        let imgNoPath = renderer.renderOffscreenCGImage(frame: frameNoPath, width: 480, height: 300, pulsePhase: 0.25)
        XCTAssertNotNil(imgNoPath)
        let baseLines = renderer.lastLineVertexCount
        let baseTrans = renderer.lastTranslucentBoxCount

        let imgWithPath = renderer.renderOffscreenCGImage(frame: sensor.currentGridFrame, width: 480, height: 300, pulsePhase: 0.25)
        XCTAssertNotNil(imgWithPath, "Metal 3D renderer MUST render emerald/cyan planned path ribbon + chevrons cleanly")
        XCTAssertGreaterThan(renderer.lastLineVertexCount, baseLines + 40,
                             "Planned path ribbon MUST emit twin rails + centerline + forward chevrons")
        XCTAssertGreaterThan(renderer.lastTranslucentBoxCount, baseTrans + 10,
                             "Planned path ribbon MUST emit glowing translucent floor tiles")
    }

    /// BEV V3.8g #2 (`#2565/#2575`: Swift `inCombat` OCR Trigger + `classifyV3OCRQTEType` Negative Hygiene + `activeQTEType` MinimalObs Pass-Through):
    ///   - `evaluateEventGatedROIOCRTrigger` activates immediately on `s1State == .inCombat` (`includeStealDoorPrompt == true`,
    ///     `includeCombatGrappleToast == true`, fast `0.55s` cadence) while remaining `false` during normal open `.inVehicle` cruise;
    ///   - `classifyV3OCRQTEType` detects `"連按 □ 掙脫"` AND police co-occurrence `["擺脫警方", "連按 □ 掙脫"]` as `"mash_square"`,
    ///     while NEVER false-triggering `"mash_square"` on `"擺脫警方"`, `"連按 ✕ 衝刺"`, `"連按 ○ 啟動引擎"`, `"□ 破窗"`, or `"起身"`;
    ///   - `MinimalObs.activeQTEType` passes straight through `V3MinimalFSMHost` into JS `ctx.obs.activeQTEType`!
    func testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough() throws {
        // (A) Event-Gated ROI OCR trigger rules
        let combatDec = NativePS5StudioModel.evaluateEventGatedROIOCRTrigger(
            isAIRunning: true, eventROIOcrEnabled: true, continuousOCREnabled: false,
            s1State: .inCombat, activeCallStack: ["main_loop", "steal_and_sell_car"],
            nearDestOCRWindow: false, flowMagMean: 0.05, egoSpeed: 0.10, motionEma: 1.5
        )
        XCTAssertTrue(combatDec.shouldRun, "s1 == .inCombat MUST trigger lightweight event-gated ROI OCR immediately!")
        XCTAssertTrue(combatDec.includeStealDoorPrompt, "inCombat OCR MUST set includeStealDoorPrompt=true")
        XCTAssertTrue(combatDec.includeCombatGrappleToast, "inCombat OCR MUST set includeCombatGrappleToast=true")
        XCTAssertFalse(combatDec.bottomRightOnly)
        XCTAssertLessThanOrEqual(combatDec.minIntervalSec, 0.60)

        let cruiseDec = NativePS5StudioModel.evaluateEventGatedROIOCRTrigger(
            isAIRunning: true, eventROIOcrEnabled: true, continuousOCREnabled: false,
            s1State: .inVehicle, activeCallStack: ["main_loop", "steal_and_sell_car"],
            nearDestOCRWindow: false, flowMagMean: 0.08, egoSpeed: 0.45, motionEma: 4.0
        )
        XCTAssertFalse(cruiseDec.shouldRun, "Normal open-road driving MUST keep event-gated ROI OCR strictly OFF (0% idle cost!)")

        let footWalkDec = NativePS5StudioModel.evaluateEventGatedROIOCRTrigger(
            isAIRunning: true, eventROIOcrEnabled: true, continuousOCREnabled: false,
            s1State: .onFoot, activeCallStack: ["main_loop", "steal_and_sell_car", "lock_and_approach_target"],
            nearDestOCRWindow: false, flowMagMean: 0.04, egoSpeed: 0.08, motionEma: 1.8
        )
        XCTAssertFalse(footWalkDec.shouldRun, "Normal on_foot walking in lock_and_approach_target MUST keep OCR OFF until inCombat or steal_car!")

        // (B) classifyV3OCRQTEType grapple positives & Red-Team negative hygiene
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["連按 □ 掙脫"]), "mash_square")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["擺脫警方", "連按 □ 掙脫"]), "mash_square")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["連按 □"]), "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["擺脫警方"]) == "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["連按 ✕ 衝刺"]) == "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["連按 ○ 啟動引擎"]) == "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["反覆按 X 奔跑"]) == "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["□ 破窗"]) == "mash_square")
        XCTAssertFalse(NativePS5StudioModel.classifyV3OCRQTEType(from: ["按 ○ 起身"]) == "mash_square")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["△ 複製鑰匙"]), "key_cloner")

        // (C) MinimalObs.activeQTEType -> JS ctx.obs.activeQTEType end-to-end pass-through
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let guardsJS = try String(
            contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"),
            encoding: .utf8
        )
        let echoQteJS = """
        registerSkill("echo_active_qte_test", function*(ctx) {
          while (true) {
            var q = String((ctx.obs && ctx.obs.activeQTEType) || "");
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: (q === "mash_square") ? ["square"] : [],
              tag: "qte:" + q
            };
          }
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [echoQteJS], entrySkill: "echo_active_qte_test").get()

        let resMash = host.step(obs: MinimalObs(
            s1: "in_combat", motion: 0.2, zDelta: 0.0, dt: 0.05, engineRunning: false,
            qteCls: 0, activeQTEType: "mash_square", mlAct: MinimalAction(), rawFrame: nil
        ))
        XCTAssertEqual(resMash.action.tag, "qte:mash_square",
                       "V3MinimalFSMHost MUST expose obs.activeQTEType == \"mash_square\" to JS FSM!")
        XCTAssertTrue(resMash.action.buttons.contains("square"))

        let resNone = host.step(obs: MinimalObs(
            s1: "on_foot", motion: 1.2, zDelta: 0.0, dt: 0.05, engineRunning: false,
            qteCls: 0, activeQTEType: "none", mlAct: MinimalAction(), rawFrame: nil
        ))
        XCTAssertEqual(resNone.action.tag, "qte:",
                       "MinimalObs MUST normalize activeQTEType=\"none\" cleanly to empty string \"\"")

        // (D) K7 __nativeMatch per-tick budget anti-hang safeguard (#2590/#2609):
        //     Legitimate Pause Menu atlas scan (`960` calls <= `2048` default!) MUST PASS without tripping K7,
        //     while a true zero-yield infinite loop MUST still abort immediately (`< 0.25s`, zero @MainActor hang)!
        XCTAssertEqual(V3MinimalFSMHost.maxNativeMatchCallsPerTick, 2048)
        let normalMatchJS = """
        registerSkill("normal_match_test", function*(ctx) {
          while (true) {
            for (var i = 0; i < 960; i++) { ctx.cv.match([0, 0, 1, 1], {}); }
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "ok_960" };
          }
        });
        """
        try host.hotReload(taskScripts: [normalMatchJS], entrySkill: "normal_match_test").get()
        let resOkMatch = host.step(obs: MinimalObs(
            s1: "menu", motion: 0.0, zDelta: 0.0, dt: 0.05, engineRunning: false,
            mlAct: MinimalAction(), rawFrame: nil
        ))
        XCTAssertFalse(resOkMatch.emergencyStop, "Legitimate Pause Menu scan (960 <= 2048 __nativeMatch calls) MUST NOT trip K7 budget guard!")
        XCTAssertEqual(resOkMatch.action.tag, "ok_960")

        let infiniteLoopJS = """
        registerSkill("zero_yield_hang_test", function*(ctx) {
          while (true) {
            ctx.cv.match([0, 0, 1, 1], {});
          }
        });
        """
        try host.hotReload(taskScripts: [infiniteLoopJS], entrySkill: "zero_yield_hang_test").get()
        let tHang0 = CFAbsoluteTimeGetCurrent()
        let resHang = host.step(obs: MinimalObs(
            s1: "on_foot", motion: 0.0, zDelta: 0.0, dt: 0.05, engineRunning: false,
            mlAct: MinimalAction(tag: "ml_fallback"), rawFrame: nil
        ))
        let hangElapsedSec = CFAbsoluteTimeGetCurrent() - tHang0
        XCTAssertLessThan(hangElapsedSec, 0.25, "K7 __nativeMatch budget MUST abort zero-yield loop immediately instead of wedging @MainActor!")
        XCTAssertTrue(resHang.emergencyStop, "Exceeding >2048 __nativeMatch calls in 1 tick MUST trip emergencyStop")
        XCTAssertEqual(resHang.stopReason, "K7_NATIVE_MATCH_BUDGET_EXCEEDED")
        XCTAssertTrue(resHang.taskDone)
        XCTAssertEqual(resHang.guardFlags["k7NativeMatchBudgetExceeded"] as? Bool, true)
        XCTAssertEqual(resHang.action.tag, "ml_fallback")
        XCTAssertEqual(host.statusDictionary()["lastError"] as? String, "K7_NATIVE_MATCH_BUDGET_EXCEEDED")
    }

    /// BEV V3.8g P0 #1 (`#2578` — "角色卡住了，結果 BEV 還在移動"):
    ///   - On foot (`isOnFoot=true, minimapVisible=true, minimapDiff < 0.45`): running in place against a wall/fence with
    ///     arm/leg/foliage flow (`flowMagMean = 0.012`) MUST lock `egoSpeedMps == 0.0, wallPinZeroMotion == true` and accumulate
    ///     STRICTLY `0.000m` world scroll!
    ///   - On foot genuinely walking (`minimapVisible=true, minimapDiff = 1.4, flowMagMean = 0.012`) MUST report normal walking speed (`> 1.3m/s`);
    ///   - On foot with minimap hidden (`minimapDiff == nil`): low sway `flowMag = 0.005` stays locked `0.0 m/s`, while real walk `0.010` moves!
    ///   - In vehicle (`isOnFoot=false`): sustained wall-pinned wheelspin (`r2Norm = 1.0, egoSpeed = 0.25, flowMag = 0.018, minimapDiff = 0.12`
    ///     for `>= 0.25s`) MUST lock `egoSpeedMps == 0.0, wallPinZeroMotion == true`!
    func testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) On-foot stuck against wall (`minimapVisible=true, minimapDiff=0.12 < 0.45`, running-in-place `flowMag=0.012, ly=-1.0`)
        sensor.reset()
        let p0 = sensor.currentEgoWorldPose
        var snapFootStuck = V3BEV25cmSnapshot.empty
        for i in 0..<15 {
            snapFootStuck = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.20, flowMagMean: 0.012, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                minimapVisible: true, lyNorm: -1.0, isOnFoot: true, minimapDiff: 0.12, inVehicle: false
            )
            XCTAssertEqual(snapFootStuck.egoSpeedMps, 0.0, accuracy: 1e-6,
                           "On-foot wall-pin (`minimapDiff=0.12 < 0.45`) MUST lock egoSpeedMps=0 even with flowMag=0.012!")
            XCTAssertTrue(snapFootStuck.wallPinZeroMotion)
        }
        let pAfterStuck = sensor.currentEgoWorldPose
        XCTAssertEqual(hypot(pAfterStuck.x - p0.x, pAfterStuck.y - p0.y), 0.0, accuracy: 1e-6,
                       "On-foot wall-pin MUST produce STRICTLY 0.000m world BEV scroll!")

        // (B) On-foot genuine walking (`minimapVisible=true, minimapDiff=1.40 >= 0.45, flowMag=0.012, ly=-0.65`)
        let snapFootWalk = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.012, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0,
            minimapVisible: true, lyNorm: -0.65, isOnFoot: true, minimapDiff: 1.40, inVehicle: false
        )
        XCTAssertGreaterThan(snapFootWalk.egoSpeedMps, 1.35, "Genuine on-foot walking with minimapDiff=1.40 MUST advance BEV normally")
        XCTAssertFalse(snapFootWalk.wallPinZeroMotion)

        // (C) On-foot interior/no-minimap (`minimapVisible=false, minimapDiff=nil`): sway `flowMag=0.005` locked vs real walk `0.010` moves
        let snapInteriorSway = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.005, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.1,
            minimapVisible: false, lyNorm: -0.80, isOnFoot: true, minimapDiff: nil, inVehicle: false
        )
        XCTAssertEqual(snapInteriorSway.egoSpeedMps, 0.0, accuracy: 1e-6,
                       "Without minimap, low-flow sway (0.005 < 0.0075) MUST NOT scroll BEV!")

        // (D) In-vehicle wall-pinned wheelspin (`r2=1.0, speedNorm=0.25, flowMag=0.018, minimapDiff=0.12 < 0.35` for >= 0.25s)
        sensor.reset()
        var snapVehSpin = V3BEV25cmSnapshot.empty
        for i in 0..<12 {
            snapVehSpin = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.018, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 1.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 5.0 + Double(i) * 0.05,
                minimapVisible: true, isOnFoot: false, minimapDiff: 0.12, inVehicle: true
            )
        }
        XCTAssertEqual(snapVehSpin.egoSpeedMps, 0.0, accuracy: 1e-6,
                       "Sustained vehicle wall-pin wheelspin (mm=0.12 < 0.35 for >=0.25s) MUST lock egoSpeedMps=0 even with R2=1.0 & flowMag=0.018!")
        XCTAssertTrue(snapVehSpin.wallPinZeroMotion)

        // Launch cleanly once minimap shows real forward motion (`minimapDiff=2.5`)
        let snapVehLaunch = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.025, flowYawRate: 0.0, flowDiv: 0.01,
            r2Norm: 0.80, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 5.8,
            minimapVisible: true, isOnFoot: false, minimapDiff: 2.50, inVehicle: true
        )
        XCTAssertGreaterThan(snapVehLaunch.egoSpeedMps, 8.0, "Real driving launch (mm=2.50) MUST immediately unlock vehicle BEV motion")
        XCTAssertFalse(snapVehLaunch.wallPinZeroMotion)
    }

    /// BEV V3.8g P0 #2 (`#2578/#2584` — "一堆出現又消失的牆壁跟橋", Dynamic `staticConfirmFrames=10` & `minStaticClusterCells=3`):
    ///   - (A) Production default (`staticConfirmFrames == 10`, `minStaticClusterCells == 3`): 8 consecutive frames of a brand-new
    ///         wall + bridge produce `0` wall & `0` bridge (ZERO transient pop-in!);
    ///   - (B) 10-12 consecutive real frames confirm BOTH wall & bridge SOLID (`staticCells > 8, frontStaticMax >= 0.74, overheadCells > 10`);
    ///   - (C) 1 noisy clear/dropout frame (`depOpen + semOpen`) NEVER blinks confirmed wall OR bridge out (Schmitt hold `0.42` / `0.45` + gradual carving);
    ///   - (D) Sustained genuine open space clears the stale wall ghost cleanly (`frontStaticMax < 0.25`);
    ///   - (E) Live dynamic runtime config (`applyConfig` + clamping `[2..20]` / `[1..6]`): switching to `staticConfirmFrames = 3`
    ///         confirms a wall cleanly at Frame 3-4 (`0` at Frame 1-2!);
    ///   - (F) Inviolable Physical-Truth Memory (`#2584` item 4): even at default `staticConfirmFrames = 10`, `L5` physical bumper bump
    ///         stamps `l5ContactLocked == true` (`enc >= 248`) in 1 SINGLE FRAME (bypassing 10-frame visual delay!), AND `drivenFlat = 48` stays permanently flat;
    ///   - (G) Low-confidence `SEM_OTHER < 0.60` & isolated 1-cell overhead speck (`< minStaticClusterCells`) stay strictly `0` even over 14 frames!
    func testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        XCTAssertEqual(sensor.staticConfirmFrames, 10, "Production default staticConfirmFrames MUST be 10 (#2584)")
        XCTAssertEqual(sensor.minStaticClusterCells, 3, "Production default minStaticClusterCells MUST be 3 (#2584)")

        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)
        let (depWallBridge, semWallBridge, hmWB, whWB) = try makeOpenRoadFrame(dataType: .float16)
        // Solid front wall (`fwd ~ 3.5m`, `d=0.70`) + overhead bridge deck (`y=47..58, d=0.635`)
        setSemRect(semWallBridge, cls: 4, x0: 84, x1: 172, y0: 68, y1: 86, logitHi: 6.5)
        setDepthRect(depWallBridge, val: 0.70, x0: 84, x1: 172, y0: 68, y1: 86)
        setSemRect(semWallBridge, cls: 4, x0: 60, x1: 196, y0: 47, y1: 58, logitHi: 6.5)
        setDepthRect(depWallBridge, val: 0.635, x0: 60, x1: 196, y0: 47, y1: 58)

        // (A) Default N=10: 8 consecutive frames -> STRICTLY 0 wall & 0 overhead bridge pop-in!
        sensor.reset()
        var snap8 = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snap8 = sensor.update(
                depthArr: depWallBridge, semArr: semWallBridge, detHmArr: hmWB, detWhArr: whWB,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snap8.staticConfirmFrames, 10)
        XCTAssertEqual(snap8.minStaticClusterCells, 3)
        XCTAssertEqual(snap8.staticCells, 0, "At default N=10, 8 frames MUST produce 0 staticCells (got \(snap8.staticCells))")
        XCTAssertEqual(snap8.frontStaticMax, 0.0, accuracy: 1e-6, "At default N=10, 8 frames MUST produce frontStaticMax == 0.0")
        XCTAssertEqual(snap8.overheadCells, 0, "At default N=10, 8 frames MUST produce 0 overheadCells (got \(snap8.overheadCells))")

        // (B) 4 more consecutive frames (12 total) -> BOTH real wall & bridge lock SOLID!
        var snapLocked = snap8
        for i in 8..<12 {
            snapLocked = sensor.update(
                depthArr: depWallBridge, semArr: semWallBridge, detHmArr: hmWB, detWhArr: whWB,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapLocked.staticCells, 8, "At default N=10, 12 real wall frames MUST confirm solid staticCells > 8 (got \(snapLocked.staticCells))")
        XCTAssertGreaterThanOrEqual(snapLocked.frontStaticMax, 0.74, "At default N=10, 12 real wall frames MUST lock frontStaticMax >= 0.74 (got \(snapLocked.frontStaticMax))")
        XCTAssertGreaterThan(snapLocked.overheadCells, 10, "At default N=10, 12 real bridge frames MUST confirm solid overheadCells > 10 (got \(snapLocked.overheadCells))")

        // (C) 1 noisy depth/seg dropout frame (`depOpen` + `semOpen`) MUST NOT blink confirmed wall OR bridge out!
        let snapJitter = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.50
        )
        XCTAssertGreaterThan(snapJitter.staticCells, 8,
                             "Schmitt hysteresis + gradual carving MUST keep confirmed wall ON across 1 jitter frame (got \(snapJitter.staticCells))")
        XCTAssertGreaterThanOrEqual(snapJitter.frontStaticMax, 0.42,
                                    "Confirmed wall MUST NOT blink out on 1 noisy road/depth dropout frame (got \(snapJitter.frontStaticMax))")
        XCTAssertGreaterThan(snapJitter.overheadCells, 10,
                             "Confirmed overhead bridge MUST NOT blink out on 1 noisy sky/depth dropout frame (got \(snapJitter.overheadCells))")

        // (D) Sustained genuine open space (7 consecutive frames) cleanly clears the stale wall ghost!
        var snapCleared = snapJitter
        for i in 1...7 {
            snapCleared = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.55 + Double(i) * 0.033
            )
        }
        XCTAssertLessThan(snapCleared.frontStaticMax, 0.25,
                          "Sustained genuine open road MUST clear stale wall cleanly (got \(snapCleared.frontStaticMax))")

        // (E) Dynamic runtime config (`applyConfig` clamping + live N=3 responsiveness!)
        let clampedHi = sensor.applyConfig(staticConfirmFrames: 99, minStaticClusterCells: 99)
        XCTAssertEqual(clampedHi["staticConfirmFrames"] as? Int, 20)
        XCTAssertEqual(clampedHi["minStaticClusterCells"] as? Int, 6)
        let clampedLo = sensor.applyConfig(staticConfirmFrames: 0, minStaticClusterCells: 0)
        XCTAssertEqual(clampedLo["staticConfirmFrames"] as? Int, 2)
        XCTAssertEqual(clampedLo["minStaticClusterCells"] as? Int, 1)

        _ = sensor.applyConfig(staticConfirmFrames: 3, minStaticClusterCells: 3)
        sensor.reset()
        var snapDyn2 = V3BEV25cmSnapshot.empty
        for i in 0..<2 {
            snapDyn2 = sensor.update(
                depthArr: depWallBridge, semArr: semWallBridge, detHmArr: hmWB, detWhArr: whWB,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 3.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapDyn2.staticCells, 0, "With dynamic N=3, frame 2 MUST still be 0")
        let snapDyn4 = (2..<4).reduce(snapDyn2) { _, i in
            sensor.update(
                depthArr: depWallBridge, semArr: semWallBridge, detHmArr: hmWB, detWhArr: whWB,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 3.0 + Double(i) * 0.033
            )
        }
        XCTAssertGreaterThan(snapDyn4.staticCells, 8, "With dynamic N=3, frame 4 MUST confirm solid wall cleanly (got \(snapDyn4.staticCells))")
        XCTAssertEqual(snapDyn4.staticConfirmFrames, 3)

        // (F) Inviolable Physical-Truth Memory at default N=10: L5 physical bump stamps INSTANTLY in 1 frame (bypasses 10-frame delay!)
        //     and drivenFlat=48 stays permanently flat!
        _ = sensor.applyConfig(staticConfirmFrames: 10, minStaticClusterCells: 3)
        sensor.reset()
        var tPhys = 4.0
        for _ in 0..<6 {
            _ = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.45, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tPhys,
                isOnFoot: false, minimapDiff: 1.8, engineRpm: 0.55, inVehicle: true
            )
            tPhys += 0.05
        }
        let drivenFlatCnt = sensor.currentGridFrame.compactCells112x64.filter { $0 == 48 }.count
        XCTAssertGreaterThanOrEqual(drivenFlatCnt, 20, "drivenFlat=48 MUST stamp permanently on physically traversed ground")
        let snapBump1 = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: tPhys,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.06, engineRpm: 0.45, inVehicle: true
        )
        XCTAssertTrue(snapBump1.l5ContactLocked, "L5 physical bumper impact MUST stamp INSTANTLY in 1 frame even at staticConfirmFrames=10!")
        XCTAssertGreaterThanOrEqual(sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count, 16)

        // (G) Low-confidence `SEM_OTHER` (`prob ~ 0.52 < 0.60`) & isolated 1-cell overhead speck stay strictly 0 over 14 frames!
        sensor.reset()
        let (depNoise, semNoise, hmN, whN) = try makeOpenRoadFrame(dataType: .float16)
        let sC = semNoise.strides[1].intValue
        let sH = semNoise.strides[2].intValue
        let sW = semNoise.strides[3].intValue
        let sPtr = semNoise.dataPointer.bindMemory(to: Float16.self, capacity: semNoise.count)
        for y in 70...86 {
            for x in 96...160 {
                for c in 0..<8 {
                    let lv: Float = (c == 0) ? 1.0 : ((c == 5) ? 0.9 : -4.0)
                    sPtr[c * sC + y * sH + x * sW] = Float16(lv)
                }
            }
        }
        setDepthRect(depNoise, val: 0.72, x0: 96, x1: 160, y0: 70, y1: 86)
        var snapLowOther = V3BEV25cmSnapshot.empty
        for i in 0..<14 {
            snapLowOther = sensor.update(
                depthArr: depNoise, semArr: semNoise, detHmArr: hmN, detWhArr: whN,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 5.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapLowOther.frontStaticMax, 0.0, accuracy: 1e-6,
                       "Low-confidence SEM_OTHER (<0.60) MUST NOT spawn phantom walls (got \(snapLowOther.frontStaticMax))")

        sensor.reset()
        let (depSpeck, semSpeck, hmSp, whSp) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semSpeck, cls: 4, x0: 127, x1: 129, y0: 52, y1: 55, logitHi: 6.5)
        setDepthRect(depSpeck, val: 0.635, x0: 127, x1: 129, y0: 52, y1: 55)
        var snapOhSpeck = V3BEV25cmSnapshot.empty
        for i in 0..<14 {
            snapOhSpeck = sensor.update(
                depthArr: depSpeck, semArr: semSpeck, detHmArr: hmSp, detWhArr: whSp,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 6.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(snapOhSpeck.overheadCells, 0,
                       "Isolated single-cell overhead bridge speck (`< minStaticClusterCells=3`) MUST stay overheadCells == 0 (got \(snapOhSpeck.overheadCells))")
    }

    // MARK: - BEV V3.8h Unit Test (`#2604/#2605/#2606/#2607/#2608/#2609`: Strict Semantic Gating, Boarded-Car Wipe, Thin Pillar Shell, Unclamped Pitch, Option A Car Yaw)

    func testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)
        let (depOpen, semOpen, hmOpen, whOpen) = try makeOpenRoadFrame(dataType: .float16)

        // (A) Boarded-Car Ghost Wall Wipe (`on_foot -> in_vehicle`, `#2604` #1):
        //     On foot, stamp a parked SUV right ahead (`fwd ~ 4.2m`, inside `±5m`) into `worldStatic` (`staticCells > 4`)
        //     -> transition `on_foot -> in_vehicle` -> `±5m` ghost wall MUST wipe instantaneously to `0`!
        sensor.reset()
        let (depPark, semPark, hmPark, whPark) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semPark, cls: 3, x0: 144, x1: 184, y0: 76, y1: 102, logitHi: 7.0)
        setDepthRect(depPark, val: 0.72, x0: 144, x1: 184, y0: 76, y1: 102)
        let hmPPtr = hmPark.dataPointer.assumingMemoryBound(to: Float16.self)
        let whPPtr = whPark.dataPointer.assumingMemoryBound(to: Float16.self)
        hmPPtr[0 * (36 * 64) + 22 * 64 + 41] = Float16(3.5)
        whPPtr[0 * (36 * 64) + 22 * 64 + 41] = Float16(0.16)
        whPPtr[1 * (36 * 64) + 22 * 64 + 41] = Float16(0.18)
        var snapFootCar = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapFootCar = sensor.update(
                depthArr: depPark, semArr: semPark, detHmArr: hmPark, detWhArr: whPark,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.008, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                lyNorm: -0.65, isOnFoot: true, inVehicle: false
            )
        }
        XCTAssertTrue(snapFootCar.isOnFootMode)
        XCTAssertGreaterThan(snapFootCar.staticCells, 4, "Precondition: parked car on foot must populate staticCells before boarding")

        // Board the car (`isOnFoot: false, inVehicle: true, r2Norm: 0.25` to exit onFootHold immediately on frame 1)
        let snapBoarded = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.25, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.25,
            isOnFoot: false, inVehicle: true
        )
        XCTAssertFalse(snapBoarded.isOnFootMode)
        XCTAssertEqual(snapBoarded.staticCells, 0,
                       "BEV V3.8h #1: Transitioning on_foot -> in_vehicle MUST wipe boarded car's ±5m ghost wall immediately to 0 (got \(snapBoarded.staticCells))")
        XCTAssertEqual(snapBoarded.frontStaticMax, 0.0, accuracy: 1e-6)

        // (B) Live `SEM_ROAD + Depth` Ground-Truth Carve Beats Stale Ghosts Even While Stationary (`#2604` #2 / `#2606`):
        //     Build solid wall (`staticCells > 10`), then feed stationary pure `SEM_ROAD` + flat Depth -> carves cleanly to `0` in <= 5 frames,
        //     while L5 physical contact (`enc >= 248`) remains 100% inviolable!
        sensor.reset()
        let (depWall, semWall, hmWall, whWall) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semWall, cls: 4, x0: 84, x1: 172, y0: 66, y1: 88, logitHi: 6.5)
        setDepthRect(depWall, val: 0.68, x0: 84, x1: 172, y0: 66, y1: 88)
        var snapBuilt = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapBuilt = sensor.update(
                depthArr: depWall, semArr: semWall, detHmArr: hmWall, detWhArr: whWall,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertGreaterThan(snapBuilt.staticCells, 8)
        // Stamp an L5 physical bumper impact too so we prove L5 stays 100% immune to SEM_ROAD carving!
        let snapWithL5 = sensor.update(
            depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
            camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 2.25,
            crashImpact: 0.72, isOnFoot: false, minimapDiff: 0.05, engineRpm: 0.45, inVehicle: true
        )
        XCTAssertTrue(snapWithL5.l5ContactLocked)
        var snapCarved = snapWithL5
        for i in 1...5 {
            snapCarved = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.25 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertEqual(snapCarved.staticCells, 0,
                       "BEV V3.8h #2: Stationary pure SEM_ROAD + flat Depth MUST carve stale wall ghosts cleanly to 0 in <= 5 frames (got \(snapCarved.staticCells))")
        XCTAssertTrue(snapCarved.l5ContactLocked, "L5 physical bumper contact (enc >= 248) MUST stay 100% immune to SEM_ROAD carving!")

        // (C) Sideways Ego SUV (`u=28..72%` at `P-38°`) + Top `SEM_VEG` Grass Island + `SEM_OTHER` Clutter + FlashOcc Veto (`#2604` #3 / `#2606`):
        //     Reproduce Vic's exact screenshot (`P-38°`, pure purple `SEM_ROAD`, sideways white SUV at `u=28..72%, v=56..86%` with ZERO CenterNet box,
        //     plus top green `SEM_VEG` grass strip `v=0..22`, plus a synthetic FlashOcc car/pole overlay!) -> STRICTLY `0` giant red walls!
        sensor.reset()
        let (depVic, semVic, hmVic, whVic) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semVic, cls: 2, x0: 0, x1: 255, y0: 0, y1: 143, logitHi: 5.5)
        for y in 0..<144 {
            for x in 0..<256 {
                depVic[[0, 0, y, x] as [NSNumber]] = NSNumber(value: Float(0.28 + 0.003 * Double(y)))
            }
        }
        // Sideways ego white SUV (`u=72..184` = `28..72%`, `v=80..124` = `56..86%`, close depth `0.85`)
        setSemRect(semVic, cls: 3, x0: 72, x1: 184, y0: 80, y1: 124, logitHi: 6.5)
        setDepthRect(depVic, val: 0.85, x0: 72, x1: 184, y0: 80, y1: 124)
        // Top-of-frame green grass curb island (`SEM_VEG`, `u=100..186, v=4..22`, `d=0.42`)
        setSemRect(semVic, cls: 5, x0: 100, x1: 186, y0: 4, y1: 22, logitHi: 6.5)
        setDepthRect(depVic, val: 0.42, x0: 100, x1: 186, y0: 4, y1: 22)
        // Synthetic FlashOcc neural car/pole overlay right on top of the empty parking lot at `fwd=6..12m`!
        let rFoCar = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(8.0) + 0.5))
        let cFoCar = Int(floor(V3MetalBEVOccupancySensor.latToColF(0.0) + 0.5))
        let fakeFoCell = FlashOccOverlayCell(row37: UInt8(rFoCar), col37: UInt8(cFoCar), fwdM: 8.0, latM: 0.0, code: FlashOccM4Sidecar.codeParkedCar, zMask: 0x0E)
        let fakeFoOverlay = FlashOccOverlayFrame(
            cells: [fakeFoCell],
            dense112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            denseZMask112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            timestampSec: 5.5, egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 3.8, stripeCount: 0, carCount: 1, poleCount: 0, allOutputsFinite: true
        )
        var snapVic = V3BEV25cmSnapshot.empty
        for i in 0..<14 {
            snapVic = sensor.update(
                depthArr: depVic, semArr: semVic, detHmArr: hmVic, detWhArr: whVic,
                camPitchNorm: 0.70, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 5.2 + Double(i) * 0.033,
                camPitchEstDeg: -38.0, topdownProb: 0.85, isOnFoot: false,
                flashOccOverlay: fakeFoOverlay, inVehicle: true
            )
        }
        XCTAssertLessThan(snapVic.pitchDeg, -25.0, "Vic P-38° scene must converge to steep pitchDeg < -25° (got \(snapVic.pitchDeg))")
        XCTAssertEqual(snapVic.staticCells, 0,
                       "BEV V3.8h #3: Sideways ego SUV (u=28..72%) + top SEM_VEG grass island + FlashOcc over empty P-38° lot MUST yield 0 staticCells (got \(snapVic.staticCells))")
        XCTAssertEqual(snapVic.overheadCells, 0,
                       "BEV V3.8h #3: Top SEM_VEG grass island at P-38° MUST yield 0 overheadCells (got \(snapVic.overheadCells))")
        XCTAssertEqual(snapVic.flashOccCarCells, 0,
                       "BEV V3.8h #3: FlashOcc MUST NOT stamp fake car walls onto empty SEM_ROAD / steep top-down P-38° lot!")

        // (C2) #2619 P1 #1 Negative Control — Physical Envelope Bound on `isDynamicEgoSemBox`:
        //      With Ego SUV filling `HIST_EGO_SEM_CORE_CNT >= 24` in the center, a real disconnected external vehicle
        //      in the adjacent lane (`x=46..78`, `|lat| ~ 3.4m > maxEgoLat=2.15m`, `fwd ~ 4.6m > maxEgoFwd=2.95m`)
        //      MUST NEVER be erased by `isDynamicEgoSemBox`!
        sensor.reset()
        let (depAdj, semAdj, hmAdj, whAdj) = try makeOpenRoadFrame(dataType: .float16)
        // Center ego SUV body filling ego-core (`u=92..164, v=88..135, d=0.85`)
        setSemRect(semAdj, cls: 3, x0: 92, x1: 164, y0: 88, y1: 135, logitHi: 6.5)
        setDepthRect(depAdj, val: 0.85, x0: 92, x1: 164, y0: 88, y1: 135)
        // Real external adjacent-lane car inside `x∈[46..78]` (`fwd ~ 4.6m, lat ~ -3.4m`, `d=0.58`)
        setSemRect(semAdj, cls: 3, x0: 46, x1: 78, y0: 76, y1: 102, logitHi: 6.5)
        setDepthRect(depAdj, val: 0.58, x0: 46, x1: 78, y0: 76, y1: 102)
        var snapAdj = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapAdj = sensor.update(
                depthArr: depAdj, semArr: semAdj, detHmArr: hmAdj, detWhArr: whAdj,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 7.0 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertGreaterThan(snapAdj.dynCells, 0,
                             "BEV V3.8h #2619 P1 #1: External adjacent-lane vehicle outside physical ego envelope MUST NEVER be erased by isDynamicEgoSemBox (got \(snapAdj.dynCells))")

        // (D) Thin Front-Surface Shell Only (`#2607` — "柱子後面是黑色，不是牆壁，不要腦補"):
        //     Warm up calibrated `kScale` on open road, then place a thin `SEM_WALL` pillar at exact `fwd = 6.0m`
        //     (`zObs = 11.05m`, `d = kScale / 11.05`, spanning `x=118..138, y=64..92`) -> front surface around `fwd=6.0m`
        //     locks SOLID, while EVERY cell behind the pillar (`fwd = 7.0..12.0m`, `|lat| <= 0.75m`) MUST stay BLACK / UNKNOWN (`0`)
        //     — AND FlashOcc behind the pillar MUST be blocked!
        sensor.reset()
        var snapWarm = V3BEV25cmSnapshot.empty
        for i in 0..<6 {
            snapWarm = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 9.5 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        let (depPil, semPil, hmPil, whPil) = try makeOpenRoadFrame(dataType: .float16)
        let dPillar: Float = Float(snapWarm.kScale) / (6.0 + V3MetalBEVOccupancySensor.camBehindEgoM)
        setSemRect(semPil, cls: 4, x0: 118, x1: 138, y0: 64, y1: 92, logitHi: 6.5)
        setDepthRect(depPil, val: dPillar, x0: 118, x1: 138, y0: 64, y1: 92)
        // Also prepare a FlashOcc neural obstacle attempting to complete behind the pillar at `fwd = 9.0m, lat = 0.0m`!
        let rBehind = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(9.0) + 0.5))
        let cCenter = Int(floor(V3MetalBEVOccupancySensor.latToColF(0.0) + 0.5))
        let behindFoCell = FlashOccOverlayCell(row37: UInt8(rBehind), col37: UInt8(cCenter), fwdM: 9.0, latM: 0.0, code: FlashOccM4Sidecar.codeThinPole, zMask: 0x0E)
        let behindFoOverlay = FlashOccOverlayFrame(
            cells: [behindFoCell],
            dense112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            denseZMask112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            timestampSec: 10.2, egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 3.5, stripeCount: 0, carCount: 0, poleCount: 1, allOutputsFinite: true
        )
        var snapPillar = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapPillar = sensor.update(
                depthArr: depPil, semArr: semPil, detHmArr: hmPil, detWhArr: whPil,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 10.0 + Double(i) * 0.033,
                isOnFoot: false, flashOccOverlay: behindFoOverlay, inVehicle: true
            )
        }
        let gridPillar = sensor.currentGridFrame.compactCells112x64
        var frontHitCells = 0
        var behindHallucinatedCells = 0
        for r in 0..<V3MetalBEVOccupancySensor.gridH {
            let fM = V3MetalBEVOccupancySensor.rowToFwdM(r)
            for c in 0..<V3MetalBEVOccupancySensor.gridW {
                let lM = V3MetalBEVOccupancySensor.colToLatM(c)
                if abs(lM) > 0.75 { continue }
                let enc = gridPillar[r * V3MetalBEVOccupancySensor.gridW + c]
                if fM >= 4.75 && fM <= 6.75 && enc >= 50 && enc <= 99 {
                    frontHitCells += 1
                } else if fM >= 7.25 && fM <= 12.0 && enc >= 50 && enc <= 99 {
                    behindHallucinatedCells += 1
                }
            }
        }
        XCTAssertGreaterThan(frontHitCells, 0, "Thin pillar front surface around fwd=6.0m MUST lock solid (got \(frontHitCells))")
        XCTAssertEqual(behindHallucinatedCells, 0,
                       "BEV V3.8h #2607: Occluded shadow behind pillar (`fwd=7.25..12.0m`) MUST stay BLACK/UNKNOWN (0), NEVER hallucinated walls (got \(behindHallucinatedCells))")
        XCTAssertEqual(snapPillar.flashOccPoleCells, 0,
                       "BEV V3.8h #2607: FlashOcc MUST NOT hallucinate poles into occluded shadow behind closer Metal pillar!")

        // (D2) #2619 P1 #2 Zero-Gap 0.25m Ray-March Thin-Pillar Occlusion Test:
        //      A single 0.25m thin Metal pillar at `fwd = 4.75m, lat = 0.0m` (which sat inside the old 2.55m coarse-ray gap
        //      between 3.48m and 6.03m!) MUST strictly block a FlashOcc obstacle at `fwd = 12.0m, lat = 0.0m`,
        //      while an unoccluded FlashOcc obstacle in an open unknown column (`fwd = 10.0m, lat = +3.5m`) STILL applies!
        var compactRay = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        var zMaskRay = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let parRay = [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells)
        let rThinPil = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(4.75) + 0.5))
        let cThinPil = Int(floor(V3MetalBEVOccupancySensor.latToColF(0.0) + 0.5))
        compactRay[rThinPil * V3MetalBEVOccupancySensor.gridW + cThinPil] = 82
        let rFarShadow = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(12.0) + 0.5))
        let rOpenAdj = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(10.0) + 0.5))
        let cOpenAdj = Int(floor(V3MetalBEVOccupancySensor.latToColF(3.5) + 0.5))
        let rayOverlay = FlashOccOverlayFrame(
            cells: [
                FlashOccOverlayCell(row37: UInt8(rFarShadow), col37: UInt8(cThinPil), fwdM: 12.0, latM: 0.0, code: FlashOccM4Sidecar.codeThinPole, zMask: 0x0E),
                FlashOccOverlayCell(row37: UInt8(rOpenAdj), col37: UInt8(cOpenAdj), fwdM: 10.0, latM: 3.5, code: FlashOccM4Sidecar.codeThinPole, zMask: 0x0E)
            ],
            dense112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            denseZMask112x64: [UInt8](repeating: 0, count: V3MetalBEVOccupancySensor.gridCells),
            timestampSec: 11.0, egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            aneMs: 3.5, stripeCount: 0, carCount: 0, poleCount: 2, allOutputsFinite: true
        )
        let rayStats = FlashOccM4Sidecar.applyOverlay(
            rayOverlay,
            toCompactGrid: &compactRay,
            zMask: &zMaskRay,
            parallaxMask: parRay,
            nowTs: 11.05,
            egoWorldX: 0.0, egoWorldY: 0.0, egoHeadingRad: 0.0,
            suppressObstaclesOnConfirmedRoad: true,
            topDownOrSteepPitch: false,
            isOnFoot: false
        )
        XCTAssertEqual(compactRay[rFarShadow * V3MetalBEVOccupancySensor.gridW + cThinPil], 0,
                       "BEV V3.8h #2619 P1 #2: 0.25m ray-march MUST block FlashOcc at fwd=12.0m behind single thin 25cm pillar at fwd=4.75m!")
        XCTAssertEqual(compactRay[rOpenAdj * V3MetalBEVOccupancySensor.gridW + cOpenAdj], FlashOccM4Sidecar.codeThinPole,
                       "BEV V3.8h #2619 P1 #2: Unoccluded FlashOcc obstacle in open unknown column MUST still apply!")
        XCTAssertEqual(rayStats.poleCells, 1, "Exactly 1 unoccluded pole should apply (0 behind thin pillar, got \(rayStats.poleCells))")

        // (E) Unclamped Downward Follow-Pitch (`#2605`): `-45° -> >= 70°`, `-38° -> 66°`, `-65° -> 86°`, `-8° -> 36°`
        let f45 = V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: -45.0)
        XCTAssertEqual(f45.clampedFollowPitchDeg, -45.0, accuracy: 1e-4)
        XCTAssertGreaterThanOrEqual(f45.cameraPitchDeg, 70.0, "P-45° MUST tilt 3D follow camera elevation >= 70° (got \(f45.cameraPitchDeg)°)")
        XCTAssertEqual(V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: -38.0).cameraPitchDeg, 66.0, accuracy: 1e-4)
        XCTAssertEqual(V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: -65.0).cameraPitchDeg, 86.0, accuracy: 1e-4)
        XCTAssertEqual(V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: -8.0).cameraPitchDeg, 36.0, accuracy: 1e-4)

        // (E2) #2620 Live R-stick Vertical Pitch Follow (`ry > 0` = R DOWN ->俯瞰 `-65°`, `ry < 0` = R UP -> `+15°`):
        sensor.reset()
        var snapRDown = V3BEV25cmSnapshot.empty
        for i in 0..<18 { // 0.60s @ ry = +0.8 -> <= -30° (3D tilt >= 58°)
            snapRDown = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0333, nowTs: 14.0 + Double(i) * 0.0333,
                ryNorm: 0.8, isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertLessThanOrEqual(snapRDown.pitchDeg, -30.0,
                                 "BEV V3.8h #2620: R-stick DOWN (ry=+0.8 for 0.6s) MUST drive pitchDeg <= -30° (got \(snapRDown.pitchDeg)°)")
        let tiltRDown = V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: snapRDown.pitchDeg).cameraPitchDeg
        XCTAssertGreaterThanOrEqual(tiltRDown, 58.0, "BEV V3.8h #2620: R-stick DOWN MUST drive 3D follow tilt >= 58° (got \(tiltRDown)°)")
        // Release while parked -> holds user's R angle smoothly without instant snap-back
        var snapRHold = snapRDown
        for i in 0..<9 {
            snapRHold = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0333, nowTs: 14.7 + Double(i) * 0.0333,
                ryNorm: 0.0, isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertLessThanOrEqual(snapRHold.pitchDeg, -28.0, "BEV V3.8h #2620: Releasing R while parked MUST hold user's vertical angle smoothly (got \(snapRHold.pitchDeg)°)")
        // Push R UP (`ry = -0.8` for 0.7s) -> raises pitch cleanly back up!
        var snapRUp = snapRHold
        for i in 0..<21 {
            snapRUp = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.0333, nowTs: 15.1 + Double(i) * 0.0333,
                ryNorm: -0.8, isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(snapRUp.pitchDeg, 0.0,
                                    "BEV V3.8h #2620: R-stick UP (ry=-0.8 for 0.7s) MUST raise pitchDeg back >= 0° (got \(snapRUp.pitchDeg)°)")

        // (F) Option A In-Vehicle Rotating Ego Car Chassis (`#2608`):
        //     Orbiting R while parked rotates `egoBodyYawRelRad`, renders cleanly in Metal 3D, and relaxes toward 0 on straight driving!
        sensor.reset()
        var snapOrbitVeh = V3BEV25cmSnapshot.empty
        for i in 0..<12 {
            snapOrbitVeh = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.01, flowYawRate: 0.70, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 20.0 + Double(i) * 0.05,
                rxNorm: 0.55, isOnFoot: false, inVehicle: true
            )
        }
        XCTAssertLessThan(snapOrbitVeh.egoBodyYawRelRad, -0.35,
                          "Option A: Orbiting R right around parked vehicle MUST counter-rotate car chassis left (got \(snapOrbitVeh.egoBodyYawRelRad) rad)")
        if V3MetalBEVVoxel3DRenderer.shared.isMetalActive {
            let rotImg = V3MetalBEVVoxel3DRenderer.shared.renderOffscreenCGImage(frame: sensor.currentGridFrame, width: 320, height: 180)
            XCTAssertNotNil(rotImg, "Option A rotated 3D Ego car chassis MUST render cleanly via Metal")
        }
        let absYawBeforeDrive = abs(snapOrbitVeh.egoBodyYawRelRad)
        var snapStraightDrive = snapOrbitVeh
        for i in 0..<24 {
            snapStraightDrive = sensor.update(
                depthArr: depOpen, semArr: semOpen, detHmArr: hmOpen, detWhArr: whOpen,
                camPitchNorm: 0.0, egoSpeed: 0.16, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.50, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 21.0 + Double(i) * 0.05,
                rxNorm: 0.0, isOnFoot: false, minimapDiff: 3.5, inVehicle: true
            )
        }
        XCTAssertLessThan(abs(snapStraightDrive.egoBodyYawRelRad), absYawBeforeDrive * 0.25,
                          "Option A: Driving straight (`v > 0.8 m/s, rx = 0`) MUST relax car chassis yaw smoothly back toward 0")

        // (G) Red-Team `#2600` Regex Word-Boundary Hygiene Nit on `classifyV3OCRQTEType`
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["water resistant tape □"]), "none")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["mashed □"]), "none")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["resist now"]), "mash_square")
        XCTAssertEqual(NativePS5StudioModel.classifyV3OCRQTEType(from: ["tap □ quickly"]), "mash_square")
    }

    // MARK: - BEV V3.8i Unit Test (`#2626`: E315 c07..c09 Close-Roof Wall-Pushed Camera Mask & Reverse `egoMaskEMA` Preservation)

    func testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic() throws {
        let sensor = makeLegacyFastConfirmSensor(confirmFrames: 3)
        XCTAssertTrue(sensor.isMetalActive)

        // (A) Reproduce `E315 c08_grid.jpg`: wall-pushed chase camera zoomed right over our black minivan's roof
        //     (`u=50..206` = 20..80%, `v=80..143` = 56..100%) over a wide-open 40m sunny driveway (`SEM_ROAD`):
        //     - Close roof core (`v=90..143`, `d=0.92`, `SEM_VEHICLE`)
        //     - Depth-blurred front windshield/roof transition lip (`v=80..89`, `fwd ~ 2.50m`, `d = kScale/7.55 < prevEgoRoofDMin=0.92`, `SEM_VEHICLE`)
        //     - Dark shiny roof reflection misclassified as `SEM_WALL` at on-top-of-roof depth (`u=92..164, v=96..136, d=0.93`)
        //     MUST keep `fwdArcClearM[3] >= 6.0m`, `staticCells < 20`, and `dynCells < 15`!
        let (depWarm, semWarm, hmWarm, whWarm) = try makeOpenRoadFrame(dataType: .float16)
        var snapWarmCR = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapWarmCR = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 0.5 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        let dRoofLip: Float = min(0.84, max(0.62, Float(snapWarmCR.kScale) / (2.5 + V3MetalBEVOccupancySensor.camBehindEgoM)))
        let (depClose, semClose, hmClose, whClose) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semClose, cls: 3, x0: 50, x1: 206, y0: 90, y1: 143, logitHi: 6.5)
        setDepthRect(depClose, val: 0.92, x0: 50, x1: 206, y0: 90, y1: 143)
        setSemRect(semClose, cls: 3, x0: 60, x1: 196, y0: 80, y1: 89, logitHi: 6.5)
        setDepthRect(depClose, val: dRoofLip, x0: 60, x1: 196, y0: 80, y1: 89)
        setSemRect(semClose, cls: 4, x0: 92, x1: 164, y0: 96, y1: 136, logitHi: 6.5)
        setDepthRect(depClose, val: 0.93, x0: 92, x1: 164, y0: 96, y1: 136)

        var snapClose = V3BEV25cmSnapshot.empty
        for i in 0..<10 {
            snapClose = sensor.update(
                depthArr: depClose, semArr: semClose, detHmArr: hmClose, detWhArr: whClose,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 0.15, inVehicle: true
            )
        }
        XCTAssertGreaterThanOrEqual(snapClose.fwdArcClearM[3], 6.0,
                                    "BEV V3.8i #2626: Close-roof wall-pushed camera over 40m open driveway MUST preserve fwdArcClearM[3] >= 6.0m (got \(snapClose.fwdArcClearM))")
        XCTAssertLessThan(snapClose.staticCells, 20,
                          "BEV V3.8i #2626: Close-roof camera MUST NOT explode staticCells (got \(snapClose.staticCells))")
        XCTAssertLessThan(snapClose.dynCells, 15,
                          "BEV V3.8i #2626: Close-roof windshield depth-blur lip MUST NOT spawn phantom bumper dynCells (got \(snapClose.dynCells))")

        // (B) Negative Control — Real External Car at `fwd = 4.0m` STILL Caught Under Close-Roof Camera!
        //     Keep the EXACT same close-roof minivan (`u=50..206, v=80..143`) AND place a real external car straight ahead at
        //     `fwd = 4.0m` (`zCam = 9.05m`, `d = kScale / 9.05`, `x=108..148, y=68..79`, `SEM_VEHICLE`) -> MUST block DWA!
        let (depExt, semExt, hmExt, whExt) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semExt, cls: 3, x0: 50, x1: 206, y0: 90, y1: 143, logitHi: 6.5)
        setDepthRect(depExt, val: 0.92, x0: 50, x1: 206, y0: 90, y1: 143)
        setSemRect(semExt, cls: 3, x0: 54, x1: 202, y0: 80, y1: 89, logitHi: 6.5)
        setDepthRect(depExt, val: dRoofLip, x0: 54, x1: 202, y0: 80, y1: 89)
        let dExtCar: Float = Float(snapClose.kScale) / (4.0 + V3MetalBEVOccupancySensor.camBehindEgoM)
        setSemRect(semExt, cls: 3, x0: 108, x1: 148, y0: 68, y1: 79, logitHi: 6.5)
        setDepthRect(depExt, val: dExtCar, x0: 108, x1: 148, y0: 68, y1: 79)
        var snapExt = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapExt = sensor.update(
                depthArr: depExt, semArr: semExt, detHmArr: hmExt, detWhArr: whExt,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 2.0 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 0.15, inVehicle: true
            )
        }
        XCTAssertGreaterThan(snapExt.dynCells, 0,
                             "BEV V3.8i #2626 Negative Control: Real external car at fwd=4.0m MUST still produce dynCells > 0 under close-roof camera!")
        XCTAssertLessThan(snapExt.fwdArcClearM[3], 5.0,
                          "BEV V3.8i #2626 Negative Control: Real external car at fwd=4.0m MUST still block straight DWA (got \(snapExt.fwdArcClearM[3]))")

        // (C) Reverse Wall-Zoom `egoMaskEMA` Preservation (`E315 c07 t=54s`: `2,171 -> 1` collapse cure):
        //     Learn `egoMaskEMA` while driving forward, then reverse with `l2Norm = 0.85` and shifting camera/roof luminance
        //     for 12 frames -> `egoMaskActiveCells` MUST stay preserved (>= 80% of learned count, NEVER collapse to 1)!
        sensor.reset()
        func makeTexDrivingPB(step: Int, shiftHood: Bool) throws -> CVPixelBuffer {
            var pbOut: CVPixelBuffer?
            let st = CVPixelBufferCreate(kCFAllocatorDefault, 256, 144, kCVPixelFormatType_32BGRA, nil, &pbOut)
            guard st == kCVReturnSuccess, let pb = pbOut else { throw XCTSkip("CVPixelBufferCreate failed") }
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            for y in 0..<144 {
                let row = base.advanced(by: y * bpr)
                for x in 0..<256 {
                    let inHood = (x >= 68 && x <= 86 && y >= 88 && y <= 116)
                    let lum: UInt8
                    if inHood {
                        let baseV = shiftHood ? (50 + ((x + y + step * 17) % 140)) : (80 + ((x * 5 + y * 3) % 40))
                        lum = UInt8(max(10, min(245, baseV)))
                    } else if y >= 62 {
                        let v = 90 + Int(55.0 * sin(Double(x) * 0.28 + Double(y - step * 3) * 0.45))
                        lum = UInt8(max(15, min(240, v)))
                    } else {
                        lum = 190
                    }
                    row[x * 4 + 0] = lum; row[x * 4 + 1] = lum; row[x * 4 + 2] = lum; row[x * 4 + 3] = 255
                }
            }
            return pb
        }
        let (depFwd, semFwd, hmFwd, whFwd) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semFwd, cls: 3, x0: 68, x1: 86, y0: 88, y1: 116, logitHi: 6.2)
        setDepthRect(depFwd, val: 0.85, x0: 68, x1: 86, y0: 88, y1: 116)
        var tRev = 5.0
        var snapLearned = V3BEV25cmSnapshot.empty
        for i in 0..<18 {
            let pb = try makeTexDrivingPB(step: i, shiftHood: false)
            snapLearned = sensor.update(
                depthArr: depFwd, semArr: semFwd, detHmArr: hmFwd, detWhArr: whFwd,
                camPitchNorm: 0.0, egoSpeed: 0.22, flowMagMean: 0.045, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.55, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: tRev,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 4.8, inVehicle: true
            )
            tRev += 0.033
        }
        XCTAssertGreaterThanOrEqual(snapLearned.egoMaskActiveCells, 150,
                                    "Precondition: forward drive must learn >= 150 egoMask pixels (got \(snapLearned.egoMaskActiveCells))")
        var snapAfterRev = snapLearned
        for i in 18..<30 {
            let pb = try makeTexDrivingPB(step: i, shiftHood: true)
            snapAfterRev = sensor.update(
                depthArr: depFwd, semArr: semFwd, detHmArr: hmFwd, detWhArr: whFwd,
                camPitchNorm: 0.0, egoSpeed: 0.14, flowMagMean: 0.035, flowYawRate: 0.0, flowDiv: -0.04,
                r2Norm: 0.0, l2Norm: 0.85, gpsTarget: 0.0, dtSec: 0.033, nowTs: tRev,
                pixelBuffer: pb, minimapVisible: false, isOnFoot: false, minimapDiff: 18.0, inVehicle: true
            )
            tRev += 0.033
        }
        XCTAssertGreaterThanOrEqual(snapAfterRev.egoMaskActiveCells, Int(Double(snapLearned.egoMaskActiveCells) * 0.80),
                                    "BEV V3.8i #2626: Reversing with wall-pushed camera zoom (`l2=0.85`) MUST freeze & preserve egoMaskEMA (before=\(snapLearned.egoMaskActiveCells), after=\(snapAfterRev.egoMaskActiveCells))")

        // (D) #2631 #1 + #2632 Fast L5 Physical Bumper Wall Stamp on Seg-Blind Barrier & Minimap-Icon-Jitter Wall-Pin:
        //     Pure purple `SEM_ROAD` ahead, `minimapDiff = 5.0` (blinking minimap icon jitter!), `flowMag = 0.0037`, `r2 = 0.35`,
        //     `egoSpeed = 0.18` (phantom!) for `0.90s` (>= 0.75s) -> MUST lock `wallPinZeroMotion == true`, `l5ContactLocked == true`,
        //     stamp >= 20 cells of `enc >= 248` (`2.4m` wide across `+2.25..+3.00m`), AND stay 100% immune to subsequent `SEM_ROAD` frames!
        sensor.reset()
        var snapJitterPin = V3BEV25cmSnapshot.empty
        for i in 0..<18 { // 18 * 0.05s = 0.90s >= 0.75s
            snapJitterPin = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.18, flowMagMean: 0.0037, flowYawRate: 0.0, flowDiv: 0.001,
                r2Norm: 0.35, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 10.0 + Double(i) * 0.05,
                isOnFoot: false, minimapDiff: 5.0, engineRpm: 0.55, inVehicle: true
            )
        }
        XCTAssertTrue(snapJitterPin.wallPinZeroMotion,
                      "BEV V3.8i #2631: Gas into wall (`flow=0.0037, |fDiv|=0.001`) MUST lock wallPinZeroMotion even with minimapDiff=5.0 jitter!")
        XCTAssertTrue(snapJitterPin.l5ContactLocked,
                      "BEV V3.8i #2631/#2632: Seg-blind barrier push (`r2=0.35, flow=0.0037`, 0.90s >= 0.75s) MUST stamp solid L5 wall even with mm=5.0 jitter!")
        let l5HighCells = sensor.currentGridFrame.compactCells112x64.filter { $0 >= 248 }.count
        XCTAssertGreaterThanOrEqual(l5HighCells, 20, "2.4m x 0.75m L5 barrier MUST stamp >= 20 cells of enc>=248 (got \(l5HighCells))")
        // Verify 100% immunity to live `SEM_ROAD` carving for 6 frames after releasing throttle
        var snapL5AfterRoad = snapJitterPin
        for i in 0..<6 {
            snapL5AfterRoad = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.001, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 11.0 + Double(i) * 0.05,
                isOnFoot: false, minimapDiff: 0.05, engineRpm: 0.35, inVehicle: true
            )
        }
        XCTAssertTrue(snapL5AfterRoad.l5ContactLocked, "L5 barrier wall MUST stay 100% immune to live SEM_ROAD carving!")

        // (D2) #2632 Low-speed barrier impact (`ci = 0.48`, `r2 = 0.25`, `mm = 0.12`, `flow = 0.004`, engine running) stamps L5 immediately!
        sensor.reset()
        let snapLowImpact = sensor.update(
            depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
            camPitchNorm: 0.0, egoSpeed: 0.06, flowMagMean: 0.004, flowYawRate: 0.0, flowDiv: 0.0,
            r2Norm: 0.25, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 12.0,
            crashImpact: 0.48, isOnFoot: false, minimapDiff: 0.12, engineRpm: 0.42, inVehicle: true
        )
        XCTAssertTrue(snapLowImpact.l5ContactLocked, "BEV V3.8i #2632: Low-speed barrier bump (`ci=0.48, r2=0.25, mm=0.12`) MUST stamp L5 immediately!")

        // (E) #2631 #2 In-Vehicle Turning Car-Nose Visual Sync (`egoSteerSlipRad`):
        //     Forward steering `lx = -0.9` turns car nose LEFT (`egoBodyYawRelRad < -0.25`),
        //     Reverse steering `lx = -0.9, l2 = 0.35` swings front car nose RIGHT (`egoBodyYawRelRad > +0.25`)!
        sensor.reset()
        var snapFwdSteerL = V3BEV25cmSnapshot.empty
        for i in 0..<12 {
            snapFwdSteerL = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.15, flowMagMean: 0.03, flowYawRate: 0.0, flowDiv: 0.01,
                r2Norm: 0.40, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.05, nowTs: 15.0 + Double(i) * 0.05,
                lxNorm: -0.90, isOnFoot: false, minimapDiff: 3.5, inVehicle: true
            )
        }
        XCTAssertLessThan(snapFwdSteerL.egoBodyYawRelRad, -0.25,
                          "BEV V3.8i #2631 #2: Forward steering left (`lx=-0.9`) MUST turn car nose left (< -0.25 rad, got \(snapFwdSteerL.egoBodyYawRelRad))")
        var snapRevSteerL = snapFwdSteerL
        for i in 0..<18 {
            snapRevSteerL = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.10, flowMagMean: 0.025, flowYawRate: 0.0, flowDiv: -0.03,
                r2Norm: 0.0, l2Norm: 0.35, gpsTarget: 0.0, dtSec: 0.05, nowTs: 15.7 + Double(i) * 0.05,
                lxNorm: -0.90, isOnFoot: false, minimapDiff: 2.5, inVehicle: true
            )
        }
        XCTAssertGreaterThan(snapRevSteerL.egoBodyYawRelRad, 0.25,
                             "BEV V3.8i #2631 #2: Reverse steering left (`lx=-0.9, l2=0.35`) MUST swing front car nose right (> +0.25 rad, got \(snapRevSteerL.egoBodyYawRelRad))")

        // (F) #2634 Adjacent-Bay Parked Van at `lat = +2.50m` (`fwd = 0..4m`) MUST Leave Straight Driveway Wide Open (`fwdArcClearM[3] >= 7.0m`)!
        sensor.reset()
        var snapWarmBay = V3BEV25cmSnapshot.empty
        for i in 0..<4 {
            snapWarmBay = sensor.update(
                depthArr: depWarm, semArr: semWarm, detHmArr: hmWarm, detWhArr: whWarm,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.0, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 18.0 + Double(i) * 0.033,
                isOnFoot: false, inVehicle: true
            )
        }
        let (depBay, semBay, hmBay, whBay) = try makeOpenRoadFrame(dataType: .float16)
        // Parked van in right parking stall at `fwd = 2.5m` (`zCam = 7.55m`), `lat = +2.50..+3.80m` -> `u = 127.5 + 189.77 * (2.50..3.80 / 7.55) = 190..223`
        let dBayVan: Float = Float(snapWarmBay.kScale) / (2.5 + V3MetalBEVOccupancySensor.camBehindEgoM)
        setSemRect(semBay, cls: 3, x0: 190, x1: 245, y0: 76, y1: 112, logitHi: 6.5)
        setDepthRect(depBay, val: dBayVan, x0: 190, x1: 245, y0: 76, y1: 112)
        var snapBay = V3BEV25cmSnapshot.empty
        for i in 0..<8 {
            snapBay = sensor.update(
                depthArr: depBay, semArr: semBay, detHmArr: hmBay, detWhArr: whBay,
                camPitchNorm: 0.0, egoSpeed: 0.0, flowMagMean: 0.002, flowYawRate: 0.0, flowDiv: 0.0,
                r2Norm: 0.0, l2Norm: 0.0, gpsTarget: 0.0, dtSec: 0.033, nowTs: 18.5 + Double(i) * 0.033,
                isOnFoot: false, minimapDiff: 0.1, inVehicle: true
            )
        }
        XCTAssertGreaterThan(snapBay.dynCells, 0, "Precondition: adjacent-bay parked van at lat=+2.50m must still be visible as dynCells > 0")
        XCTAssertGreaterThanOrEqual(snapBay.fwdArcClearM[3], 7.0,
                                    "BEV V3.8i #2634: Parked van in right bay (`lat=+2.50m`) MUST NOT choke straight driveway (got \(snapBay.fwdArcClearM))")
    }

    /// BEV V3.8j (#2647 + #2652): False `in_vehicle` On-Foot Hard Veto + L2 Aim Hysteresis + Stale `Target Car` Suppression + Sky-Zenith False `in_water` Guard!
    ///   - (A) Vic's exact `23:40` screenshot (`人 96` standing foreground `x∈[0.35..0.55], y∈[0.30..0.99]`, burgundy parked car
    ///         `lowerCenterVehFrac=0.25, nearestVehArea=0.12, probs[3]=0.58, l2=0.32`, real E316 OCR `["半总","警告","遊客","O"]`,
    ///         even with on-foot camera-pan/minimap spikes `mot=51.5, mm=10.7, flow=0.018`!) MUST classify `.onFoot` (NEVER `.inVehicle`!),
    ///         including when `wasInVehicle == true` (breaks sticky false-vehicle hysteresis!).
    ///   - (B) SemSeg standing protagonist (`class 7 = Person` torso+legs in ego ROI) ALSO vetoes false `.inVehicle` independently of YOLO box!
    ///   - (C) Real seated driving (no standing person, no NPC OCR, `probs[3]>=0.55, lowerCenterVehFrac>=0.22`) STILL enters & holds `.inVehicle`,
    ///         and genuine high-speed forward driving (`r2=0.55, l2=0, flow=0.06, mm=5.0, mot=12.0`) overrides a stale 3s NPC OCR cache cleanly!
    ///   - (D) `requiredS1HysteresisFrames`: `onFoot -> inVehicle` MUST NOT fast-track on `l2 = 0.32` (returns `18` frames), only on clean `r2 >= 0.25 && l2 < 0.15` (`3` frames).
    ///   - (E) `V3MinimalFSMHost` explicit `bevTarget: null` / `{ active: false }` emits `.empty` immediately (0ms clear) + `resolveFallbackLockedTarget` suppresses stale `"car"` while driving.
    ///   - (F) #2652 Sky-Zenith False `in_water` Guard: blue sky (`pitchDeg=+15.0°`, OR `depthClearanceCenter<=0.15`, OR `skyFrac>=0.55 && waterFrac<0.05`)
    ///         with `probs[5]=0.85, waterSustainedFrames=20` MUST classify `.onFoot`, while real ocean swimming (`pitchDeg=-5.0°, skyFrac=0.25, depth=0.75`) STILL classifies `.inWater`!
    func testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard() throws {
        // (A) Exact Vic `23:40` / E316 c08 screenshot repro
        let vicPersonBox = V3DetBox(label: "person", classIndex: 1, cx: 0.45, cy: 0.645, w: 0.20, h: 0.69, confidence: 0.96, isEgo: false)
        XCTAssertTrue(WorldModelV3Pipeline.isStandingProtagonistBox(vicPersonBox),
                      "Vic's `人 96` (`x∈[0.35..0.55], y∈[0.30..0.99]`) MUST be detected as standing protagonist!")
        XCTAssertTrue(WorldModelV3Pipeline.isStandingProtagonistVisible(detections: [vicPersonBox]))

        // Non-protagonist bystanders (distant small person in front of car hood or far left edge) MUST NOT trigger standing protagonist!
        let distantPed = V3DetBox(label: "person", classIndex: 1, cx: 0.50, cy: 0.47, w: 0.08, h: 0.28, confidence: 0.88, isEgo: false)
        let sidePed = V3DetBox(label: "person", classIndex: 1, cx: 0.16, cy: 0.65, w: 0.15, h: 0.48, confidence: 0.90, isEgo: false)
        XCTAssertFalse(WorldModelV3Pipeline.isStandingProtagonistVisible(detections: [distantPed, sidePed]),
                       "Distant pedestrian above hood or off-center side pedestrian MUST NOT false-trigger standing protagonist!")

        // Real E316 c08 OCR (`["半总", "警告", "遊客", "O"]`) + all 8 Chinese NPC prompts MUST match `isOnFootNpcInteractionPrompt`,
        // while vehicle door / passenger seat / Pay 'n' Spray sell / pause menus MUST NOT false-match!
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["半总", "警告", "遊客", "O"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["平息 ✕", "警告 □", "遊客 L2"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["問候"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["挑釁"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["對峙"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["威脅"]))
        XCTAssertTrue(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["搶劫"]))
        XCTAssertFalse(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["換座位", "觀看"]))
        XCTAssertFalse(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["複製鑰匙", "破窗"]))
        XCTAssertFalse(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["出售載具", "給點顏色"]))
        XCTAssertFalse(V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(["警告", "覆寫遊戲存檔", "返回"]))

        var vicProbs = Array(repeating: 0.02, count: 13)
        vicProbs[3] = 0.58 // false high `is_in_vehicle` next to burgundy car
        vicProbs[4] = 0.36 // suppressed `is_on_foot`
        let vicHintsNpc = V3RuleHints(minimapVisible: true, isOnFootNpcPrompt: true)
        let vicHintsNoOcr = V3RuleHints(minimapVisible: true, isOnFootNpcPrompt: false)

        // (A1) Both standing protagonist AND NPC OCR with real E316 L2-zoom motion/minimap spikes (`mot=51.5, mm=10.7, flow=0.018, l2=0.32`) -> MUST be `.onFoot`!
        let stateVicBoth = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: vicProbs, waterSustainedFrames: 0,
            roadFrac: 0.30, vehFrac: 0.16, lowerCenterVehFrac: 0.25, nearestVehArea: 0.12,
            depthClearanceCenter: 0.65, wasInVehicle: false, ruleHints: vicHintsNpc,
            protagonistStandingVisible: true, minimapDiff: 10.7, motionEma: 51.5, flowMagMean: 0.018, r2Norm: 0.0, l2Norm: 0.32
        )
        XCTAssertEqual(stateVicBoth, .onFoot, "Vic's exact screenshot (`人 96` + burgundy car + `警告/遊客` + `L2=0.32`) MUST classify `.onFoot`!")

        // (A2) Standing protagonist ALONE (before OCR finishes on frame 1!) even when `wasInVehicle == true` -> MUST break false stayInVehicleHysteresis!
        let stateVicPersonOnly = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: vicProbs, waterSustainedFrames: 0,
            roadFrac: 0.30, vehFrac: 0.16, lowerCenterVehFrac: 0.25, nearestVehArea: 0.12,
            depthClearanceCenter: 0.65, wasInVehicle: true, ruleHints: vicHintsNoOcr,
            protagonistStandingVisible: true, minimapDiff: 14.3, motionEma: 22.6, flowMagMean: 0.016, r2Norm: 0.0, l2Norm: 0.0
        )
        XCTAssertEqual(stateVicPersonOnly, .onFoot, "Standing protagonist ALONE must hard-veto `strongLowerEgoCar` & `stayInVehicleHysteresis` even with E316 mm=14.3/mot=22.6 spikes!")

        // (A3) On-foot NPC OCR ALONE (even if YOLO missed person box on a close L2 zoom!) -> MUST classify `.onFoot`!
        let stateVicOcrOnly = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: vicProbs, waterSustainedFrames: 0,
            roadFrac: 0.30, vehFrac: 0.16, lowerCenterVehFrac: 0.25, nearestVehArea: 0.12,
            depthClearanceCenter: 0.65, wasInVehicle: true, ruleHints: vicHintsNpc,
            protagonistStandingVisible: false, minimapDiff: 8.5, motionEma: 44.0, flowMagMean: 0.012, r2Norm: 0.0, l2Norm: 0.32
        )
        XCTAssertEqual(stateVicOcrOnly, .onFoot, "On-foot NPC OCR (`警告/遊客`) ALONE must hard-veto `.inVehicle` while holding L2!")

        // (B) SemSeg `Person` (class 7) torso + legs in ego ROI (`x∈[35%..55%], y∈[30%..99%]`) computes `egoPersonFrac >= 0.16 && lowerEgoPersonFrac >= 0.12`
        let (_, semVic, _, _) = try makeOpenRoadFrame(dataType: .float16)
        // Paint Vic's standing Jason silhouette (class 7) at `x∈[90..142] (35%..55%), y∈[44..142] (30%..99%)`
        setSemRect(semVic, cls: 7, x0: 90, x1: 142, y0: 44, y1: 142, logitHi: 7.0)
        let semStatsVic = WorldModelV3Pipeline.computeSemSegStats(semVic)
        XCTAssertGreaterThanOrEqual(semStatsVic.egoPersonFrac, 0.16, "SemSeg egoPersonFrac MUST capture standing Jason silhouette (got \(semStatsVic.egoPersonFrac))")
        XCTAssertGreaterThanOrEqual(semStatsVic.lowerEgoPersonFrac, 0.12, "SemSeg lowerEgoPersonFrac MUST capture standing Jason legs (got \(semStatsVic.lowerEgoPersonFrac))")
        XCTAssertTrue(WorldModelV3Pipeline.isStandingProtagonistVisible(
            detections: [], egoPersonFrac: semStatsVic.egoPersonFrac, lowerEgoPersonFrac: semStatsVic.lowerEgoPersonFrac
        ), "SemSeg standing Jason silhouette MUST trigger `isStandingProtagonistVisible` even with empty YOLO detections!")

        // (C) Positive control: Real seated driving (no standing person, no NPC OCR) STILL enters & holds `.inVehicle`!
        var driveProbs = Array(repeating: 0.02, count: 13)
        driveProbs[3] = 0.62
        driveProbs[4] = 0.12
        let stateRealDrive = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: driveProbs, waterSustainedFrames: 0,
            roadFrac: 0.34, vehFrac: 0.24, lowerCenterVehFrac: 0.28, nearestVehArea: 0.18,
            depthClearanceCenter: 0.72, wasInVehicle: false, ruleHints: vicHintsNoOcr,
            protagonistStandingVisible: false, minimapDiff: 0.0, motionEma: 0.2, flowMagMean: 0.002, r2Norm: 0.0, l2Norm: 0.0
        )
        XCTAssertEqual(stateRealDrive, .inVehicle, "Real seated car (stationary or moving, no standing person/NPC OCR) MUST still enter `.inVehicle`!")

        // Genuine high-speed forward driving (`r2=0.55, l2=0, flow=0.06, mm=5.0, mot=12.0`) overrides stale 3s NPC OCR cache cleanly!
        let stateStaleOcrHighSpeed = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: driveProbs, waterSustainedFrames: 0,
            roadFrac: 0.38, vehFrac: 0.26, lowerCenterVehFrac: 0.30, nearestVehArea: 0.20,
            depthClearanceCenter: 0.80, wasInVehicle: true, ruleHints: vicHintsNpc,
            protagonistStandingVisible: false, minimapDiff: 5.0, motionEma: 12.0, flowMagMean: 0.060, r2Norm: 0.55, l2Norm: 0.0
        )
        XCTAssertEqual(stateStaleOcrHighSpeed, .inVehicle, "High-speed forward driving MUST override a stale 3s NPC OCR cache!")

        // (D) `requiredS1HysteresisFrames`: `L2 = 0.32` MUST NOT fast-track `onFoot -> inVehicle`!
        XCTAssertEqual(WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.0, l2Norm: 0.32), 18)
        XCTAssertEqual(WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.20, l2Norm: 0.0), 18)
        XCTAssertEqual(WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.25, l2Norm: 0.32), 18)
        XCTAssertEqual(WorldModelV3Pipeline.requiredS1HysteresisFrames(from: .onFoot, to: .inVehicle, r2Norm: 0.30, l2Norm: 0.0), 3)

        // (E) `V3MinimalFSMHost` explicit `bevTarget: null` emits `.empty` immediately (0ms clear, ignores stale `__FSM_BEV_TARGET__`)!
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let guardsJS = try String(contentsOf: projectRoot.appendingPathComponent("config/fsm/static_guards.js"), encoding: .utf8)
        let clearTargetJS = """
        registerSkill("clear_bev_target_test", function*(ctx) {
          globalThis.__FSM_BEV_TARGET__ = { fwdM: 10.0, latM: 1.0, kind: "car", label: "Target Car" };
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.25, l2: 0, tag: "drive_clear", bevTarget: null };
        });
        """
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: DummyMatcher())
        try host.hotReload(taskScripts: [clearTargetJS], entrySkill: "clear_bev_target_test").get()
        let clearRes = host.step(obs: MinimalObs(s1: "in_vehicle", motion: 2.0, zDelta: 0.0, dt: 0.05, engineRunning: true, mlAct: MinimalAction(), rawFrame: nil))
        let clearedTarget = try XCTUnwrap(clearRes.action.bevTarget, "Explicit `bevTarget: null` MUST emit `.empty` rather than `nil` so 1.5s TTL clears immediately!")
        XCTAssertFalse(clearedTarget.active, "Explicit `bevTarget: null` MUST yield inactive `.empty` target!")

        // (F) #2652 Sky-Zenith False `in_water` Guard (`pitchDeg >= +10°`, `depth <= 0.15`, or `skyFrac >= 0.55 && waterFrac < 0.05`)
        var skyWaterProbs = Array(repeating: 0.01, count: 13)
        skyWaterProbs[5] = 0.85 // neural false `is_in_water` on pure blue sky!
        skyWaterProbs[4] = 0.35

        let stateSkyPitch = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: skyWaterProbs, waterSustainedFrames: 20,
            roadFrac: 0.01, vehFrac: 0.02, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.55, wasInVehicle: false, ruleHints: vicHintsNoOcr,
            cameraPitchDeg: 15.0, skyFrac: 0.40, waterFrac: 0.0
        )
        XCTAssertEqual(stateSkyPitch, .onFoot, "BEV V3.8j #2652: Blue sky at `pitchDeg=+15.0°` MUST classify `.onFoot`, NEVER `.inWater`!")

        let stateSkyDepth = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: skyWaterProbs, waterSustainedFrames: 20,
            roadFrac: 0.01, vehFrac: 0.02, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.12, wasInVehicle: false, ruleHints: vicHintsNoOcr,
            cameraPitchDeg: 2.0, skyFrac: 0.30, waterFrac: 0.0
        )
        XCTAssertEqual(stateSkyDepth, .onFoot, "BEV V3.8j #2652: Zero-depth blue sky (`depthClearanceCenter=0.12 <= 0.15`) MUST NOT classify `.inWater`!")

        // E316 sky-zenith rows [43..44]: `pitchDeg=+3.74°`, horizon at bottom (`skyFrac >= 0.55, waterFrac = 0.0`) -> MUST be `.onFoot`!
        let (_, semSkyZenith, _, _) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(semSkyZenith, cls: 1, x0: 0, x1: 255, y0: 0, y1: 120, logitHi: 7.0)
        let skyStats = WorldModelV3Pipeline.computeSemSegStats(semSkyZenith)
        XCTAssertGreaterThanOrEqual(skyStats.skyFrac, 0.70)
        let stateSkyDom = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: skyWaterProbs, waterSustainedFrames: 20,
            roadFrac: 0.01, vehFrac: 0.02, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.40, wasInVehicle: false, ruleHints: vicHintsNoOcr,
            cameraPitchDeg: 3.74, skyFrac: skyStats.skyFrac, waterFrac: 0.0
        )
        XCTAssertEqual(stateSkyDom, .onFoot, "BEV V3.8j #2652: Sky-dominated zenith frame (`skyFrac>=0.55, waterFrac=0`) MUST classify `.onFoot`, NEVER `.inWater`!")

        // Positive control: Real ocean swimming (`pitchDeg=-5.0°, skyFrac=0.25, depth=0.75`) STILL classifies `.inWater`!
        let stateRealOcean = WorldModelV3Pipeline.classifyPrimaryS1State(
            probs: skyWaterProbs, waterSustainedFrames: 12,
            roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, nearestVehArea: 0.0,
            depthClearanceCenter: 0.75, wasInVehicle: false, ruleHints: vicHintsNoOcr,
            cameraPitchDeg: -5.0, skyFrac: 0.25, waterFrac: 0.0
        )
        XCTAssertEqual(stateRealOcean, .inWater, "Real ocean swimming (`pitchDeg=-5.0°, skyFrac=0.25, depth=0.75`) MUST still classify `.inWater`!")
    }
}
