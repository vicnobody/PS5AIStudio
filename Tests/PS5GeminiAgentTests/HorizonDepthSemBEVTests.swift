import Foundation
import Testing
@testable import PS5GeminiAgent

@Suite("HorizonDepthSemBEVEngine Tests")
struct HorizonDepthSemBEVTests {
    private static let w = HorizonDepthSemBEVEngine.gridW
    private static let h = HorizonDepthSemBEVEngine.gridH

    /// Synthesizes a physically consistent GTA-style driving frame (107x60 depth + 107x60 gray + 64x64 ADE20K SemSeg):
    /// - Top rows (`v < horizonRow`): Sky (`cls = 2`), far depth
    /// - Bottom rows (`v >= horizonRow`): Flat asphalt road (`cls = 6`) with exact pinhole ground depth (`pitch = 6°`)
    /// - Lower-center ego hood silhouette (`v in 38..55, u in 38..69`): static luma & near depth (`cls = 20`)
    /// - Optional blocking other-vehicle region at specified screen columns & forward distance
    private func makeSyntheticDrivingFrame(
        frameIdx: Int,
        horizonRow: Int = 24,
        includeEgoHood: Bool = true,
        blockingCar: (uRange: ClosedRange<Int>, vRange: ClosedRange<Int>, distFromBumperM: Double)? = nil,
        fullWidthFaceCar: Bool = false
    ) -> (depth: [Float], gray: [Float], sem64: [UInt8], yolo: [DetectedSceneObject]) {
        let n = Self.w * Self.h
        var depth = [Float](repeating: 0.05, count: n)
        var gray = [Float](repeating: 120.0, count: n)
        var sem64 = [UInt8](repeating: 6, count: 64 * 64) // road default

        let vfovRad = 52.0 * Double.pi / 180.0
        let fy = (Double(Self.h) * 0.5) / tan(vfovRad * 0.5)
        let cy = Double(Self.h) * 0.5
        let pitchRad = 6.0 * Double.pi / 180.0
        let hCam = 2.25
        let aTrue = 0.16
        let bTrue = 0.008

        // Sky in top 64x64 rows
        let skySemEnd = Int((Double(horizonRow) / Double(Self.h)) * 64.0)
        for sy in 0..<max(1, skySemEnd) {
            for sx in 0..<64 { sem64[sy * 64 + sx] = 2 }
        }

        // Fill ground plane depth & moving road texture
        for v in 0..<Self.h {
            let yc = (Double(v) - cy) / fy
            let denom = yc * cos(pitchRad) + sin(pitchRad)
            let r = v * Self.w
            for u in 0..<Self.w {
                if v < horizonRow {
                    depth[r + u] = 0.02
                    gray[r + u] = Float(180 + ((u + frameIdx * 7) % 30))
                } else {
                    let zg = (denom > 0.02) ? min(50.0, hCam / denom) : 50.0
                    let invZ = 1.0 / max(1.5, zg)
                    let d = max(0.02, (invZ - bTrue) / aTrue)
                    depth[r + u] = Float(d)
                    // High-contrast moving road texture so road is NOT temporal-static
                    let movingStripe = ((u * 5 + v * 9 + frameIdx * 23) % 2 == 0) ? 165.0 : 75.0
                    gray[r + u] = Float(movingStripe)
                }
            }
        }

        // Ego vehicle silhouette in lower-center (constant luma + constant near depth!)
        if includeEgoHood {
            for v in 39...54 {
                let r = v * Self.w
                for u in 39...68 {
                    depth[r + u] = 1.55
                    gray[r + u] = 52.0 // Rock-steady luma across frames -> auto-detected as ego!
                }
            }
            for sy in 42...57 {
                for sx in 23...41 { sem64[sy * 64 + sx] = 20 }
            }
        }

        var yolo: [DetectedSceneObject] = []

        if let car = blockingCar {
            let zCar = car.distFromBumperM + 5.4
            let dCar = Float(max(0.05, ((1.0 / zCar) - bTrue) / aTrue))
            for v in car.vRange {
                let r = v * Self.w
                for u in car.uRange {
                    depth[r + u] = dCar
                    gray[r + u] = Float(40 + ((frameIdx * 19 + u) % 60))
                }
            }
            let sx0 = max(0, (car.uRange.lowerBound * 64) / Self.w)
            let sx1 = min(63, (car.uRange.upperBound * 64) / Self.w)
            let sy0 = max(0, (car.vRange.lowerBound * 64) / Self.h)
            let sy1 = min(63, (car.vRange.upperBound * 64) / Self.h)
            for sy in sy0...sy1 {
                for sx in sx0...sx1 { sem64[sy * 64 + sx] = 20 }
            }
            let xN = Double(car.uRange.lowerBound) / Double(Self.w)
            let yN = Double(car.vRange.lowerBound) / Double(Self.h)
            let wN = Double(car.uRange.count) / Double(Self.w)
            let hN = Double(car.vRange.count) / Double(Self.h)
            yolo.append(DetectedSceneObject(
                label: "car", confidence: 0.90,
                x: xN, y: yN, w: wN, h: hN,
                zone: "C", distanceTag: "NEAR", depthOpenPct: 20
            ))
        }

        if fullWidthFaceCar {
            // Giant close-up rear-end pickup covering 78% of screen width at z=6.1m (0.7m from bumper)
            let dFace = Float(((1.0 / 6.1) - bTrue) / aTrue)
            for v in 24...46 {
                let r = v * Self.w
                for u in 12...95 {
                    depth[r + u] = dFace
                    gray[r + u] = Float(210 - (frameIdx % 2) * 30)
                }
            }
            for sy in 25...49 {
                for sx in 7...57 { sem64[sy * 64 + sx] = 20 }
            }
        }

        return (depth, gray, sem64, yolo)
    }

    @Test("ADE20K semantic obstacle table classifies road, vehicle, wall, veg, water, sky")
    func ade20kClassificationTable() {
        #expect(ADE20KSemObstacleKind.classify(2) == .sky)
        #expect(ADE20KSemObstacleKind.classify(6) == .road)
        #expect(ADE20KSemObstacleKind.classify(11) == .road)
        #expect(ADE20KSemObstacleKind.classify(20) == .vehicle)
        #expect(ADE20KSemObstacleKind.classify(83) == .vehicle) // truck
        #expect(ADE20KSemObstacleKind.classify(102) == .vehicle) // van
        #expect(ADE20KSemObstacleKind.classify(0) == .hardObstacle) // wall
        #expect(ADE20KSemObstacleKind.classify(1) == .hardObstacle) // building
        #expect(ADE20KSemObstacleKind.classify(32) == .hardObstacle) // fence
        #expect(ADE20KSemObstacleKind.classify(4) == .vegObstacle) // tree
        #expect(ADE20KSemObstacleKind.classify(17) == .vegObstacle) // plant
        #expect(ADE20KSemObstacleKind.classify(21) == .water)
        #expect(ADE20KSemObstacleKind.classify(26) == .water)
    }

    @Test("Straight clear road with center nav keeps aim centered (no ego-denominator left bias)")
    func straightClearRoadCentersAimWithNav() {
        let engine = HorizonDepthSemBEVEngine()
        var lastSnap: HorizonDepthAimSnapshot = .empty
        for i in 0..<8 {
            let f = makeSyntheticDrivingFrame(frameIdx: i)
            let res = engine.processGrid(
                dRel107x60: f.depth,
                gray107x60: f.gray,
                semClassMap64: f.sem64,
                yoloObjects: f.yolo,
                navSteerBias: 0.0,
                isDriving: true,
                isMoving: true,
                timestamp: Double(i) * 0.1
            )
            lastSnap = res.snapshot
        }
        #expect(lastSnap.available)
        #expect(lastSnap.metricCalibrated)
        #expect(lastSnap.egoMaskCoverage > 0.05 && lastSnap.egoMaskCoverage < 0.35)
        #expect(abs(lastSnap.aimSteer) < 0.10)
        #expect(lastSnap.navAligned)
        #expect(!lastSnap.evadingVehicle)
        #expect(!lastSnap.imminentCollision)
    }

    @Test("Right-curving navigation aligns dark-depth aim to the right when clear")
    func navigationCouplesDarkDepthAimRight() {
        let engine = HorizonDepthSemBEVEngine()
        var lastSnap: HorizonDepthAimSnapshot = .empty
        for i in 0..<8 {
            let f = makeSyntheticDrivingFrame(frameIdx: i)
            let res = engine.processGrid(
                dRel107x60: f.depth,
                gray107x60: f.gray,
                semClassMap64: f.sem64,
                yoloObjects: f.yolo,
                navSteerBias: 0.55,
                isDriving: true,
                isMoving: true,
                timestamp: Double(i) * 0.1
            )
            lastSnap = res.snapshot
        }
        #expect(lastSnap.available)
        #expect(lastSnap.aimSteer > 0.28)
        #expect(lastSnap.navAligned)
        #expect(!lastSnap.evadingVehicle)
    }

    @Test("Vehicle blocking center/right navigation forces dark-depth aim left to evade")
    func blockingVehicleTriggersEvasionAwayFromCar() {
        let engine = HorizonDepthSemBEVEngine()
        // Warm up ego masker for 4 frames on clear road
        for i in 0..<4 {
            let f = makeSyntheticDrivingFrame(frameIdx: i)
            _ = engine.processGrid(
                dRel107x60: f.depth,
                gray107x60: f.gray,
                semClassMap64: f.sem64,
                yoloObjects: f.yolo,
                navSteerBias: 0.0,
                isDriving: true,
                isMoving: true,
                timestamp: Double(i) * 0.1
            )
        }
        // Now place a blocking vehicle at 5.5m ahead covering center-right columns u=46..78
        var lastSnap: HorizonDepthAimSnapshot = .empty
        for i in 4..<10 {
            let f = makeSyntheticDrivingFrame(
                frameIdx: i,
                blockingCar: (uRange: 46...78, vRange: 26...38, distFromBumperM: 5.5)
            )
            let res = engine.processGrid(
                dRel107x60: f.depth,
                gray107x60: f.gray,
                semClassMap64: f.sem64,
                yoloObjects: f.yolo,
                navSteerBias: 0.0,
                isDriving: true,
                isMoving: true,
                timestamp: Double(i) * 0.1
            )
            lastSnap = res.snapshot
        }
        #expect(lastSnap.available)
        #expect(lastSnap.evadingVehicle)
        #expect(lastSnap.nearestVehicleDistM < 8.0)
        // Left side is clear & dark -> aim must steer decisively LEFT (< -0.18)!
        #expect(lastSnap.aimSteer < -0.18)
    }

    @Test("Close-up full-width rear-end vehicle is NOT absorbed into ego mask and triggers imminent collision")
    func faceWallCloseUpVehicleTriggersImminentCollision() {
        let engine = HorizonDepthSemBEVEngine()
        var lastSnap: HorizonDepthAimSnapshot = .empty
        for i in 0..<6 {
            let f = makeSyntheticDrivingFrame(
                frameIdx: i,
                fullWidthFaceCar: (i >= 3)
            )
            let res = engine.processGrid(
                dRel107x60: f.depth,
                gray107x60: f.gray,
                semClassMap64: f.sem64,
                yoloObjects: f.yolo,
                navSteerBias: 0.0,
                isDriving: true,
                isMoving: true,
                timestamp: Double(i) * 0.1
            )
            lastSnap = res.snapshot
        }
        #expect(lastSnap.available)
        #expect(lastSnap.faceWallFrac >= 0.08)
        #expect(lastSnap.imminentCollision)
    }
}
