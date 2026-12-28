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
        let sensor = V3MetalBEVOccupancySensor()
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
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)

        let (dep, sem, hm, wh) = try makeOpenRoadFrame()
        // Block left side (`x = 15..112 -> lat <= -0.6m` at `z_mono ~ 8.3m -> fwd ~ 3.8m`), leaving right lanes completely open!
        setSemRect(sem, cls: 4, x0: 15, x1: 112, y0: 68, y1: 86, logitHi: 6.0)
        setDepthRect(dep, val: 0.65, x0: 15, x1: 112, y0: 68, y1: 86)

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
        XCTAssertFalse(frame.base64Grid().isEmpty)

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
        XCTAssertEqual(res.action.tag, "bev_obs_ok", "MinimalFSMHost must deliver complete ctx.obs.bev shadow telemetry to JS")
    }

    func testMetalBEVSpeedBenchmarkUnder0p5ms() throws {
        let sensor = V3MetalBEVOccupancySensor()
        XCTAssertTrue(sensor.isMetalActive)
        let (dep, sem, hm, wh) = try makeOpenRoadFrame(dataType: .float16)
        setSemRect(sem, cls: 4, x0: 10, x1: 60, y0: 65, y1: 110, logitHi: 5.0)
        setSemRect(sem, cls: 3, x0: 115, x1: 142, y0: 72, y1: 98, logitHi: 5.0)
        setDetPeak(hm, wh, ci: 0, gx: 32, gy: 21, logit: 2.1, bw: 0.12, bh: 0.15)

        // Warmup 8 frames
        for i in 0..<8 {
            _ = sensor.update(
                depthArr: dep, semArr: sem, detHmArr: hm, detWhArr: wh,
                camPitchNorm: 0.0, egoSpeed: 0.25, flowMagMean: 0.04, flowYawRate: 0.08, flowDiv: 0.01,
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.1, dtSec: 0.033, nowTs: Double(i) * 0.033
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
                r2Norm: 0.65, l2Norm: 0.0, gpsTarget: 0.1, dtSec: 0.033, nowTs: 1.0 + Double(i) * 0.033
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
        print(String(format: "[BENCH] Metal 25cm 48x48 BEV Occupancy (50f FP16, Fused 6-Pass): Wall P50=%.3fms (Mean=%.3fms, P95=%.3fms) | PureGPUKernel P50=%.3fms", p50, mean, p95, kP50))
        XCTAssertLessThan(p50, 0.50, "Metal 25cm BEV end-to-end Wall P50 latency MUST be < 0.50 ms on M4 GPU (got \(p50) ms)")
        XCTAssertLessThan(kP50, 0.30, "Metal 25cm BEV pure GPU kernel P50 MUST be < 0.30 ms on M4 GPU (got \(kP50) ms)")
    }
}
