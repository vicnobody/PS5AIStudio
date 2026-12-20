import CoreGraphics
import CoreVideo
import Foundation

/// High-precision live FSD / Waymo-style Obstacle (YOLO11n + DepthAnythingV2 214x120 ground-plane residual + flat-wall).
/// Direct production Swift port of the verified `scripts/lane_aim_and_depth_obstacles.py` pipeline.
public struct FSDDetectedObstacle: Codable, Equatable, Sendable, Identifiable {
    public let id: Int
    public let source: String          // "YOLO+DEPTH" | "DEPTH_STRUCT" | "DEPTH_WALL"
    public let label: String           // "CAR" | "TRUCK" | "PERSON" | "BIKE" | "PILLAR" | "WALL" | "POLE" | "BARRIER" | "CURB/BARRIER" | "VEHICLE/OBS" | "WALL AHEAD"
    public let confidence: Double
    public let x1: Double              // Normalized [0, 1]
    public let y1: Double
    public let x2: Double
    public let y2: Double
    /// Simplified normalized polygon contour points `[[x, y], ...]` for structural depth obstacles (pillars/walls).
    public let contour: [[Double]]
    public let distM: Double           // Self-calibrated metric distance ahead of ego bumper (meters)
    public let lateralM: Double        // Metric lateral offset (+ right, - left) in meters
    public let widthM: Double          // Estimated physical width in meters
    public let threat: String          // "RED" (<8m) | "ORANGE" (8-16m) | "YELLOW" (>16m)
    public let inCorridor: Bool
    public let ttcSeconds: Double?

    public var cx: Double { 0.5 * (x1 + x2) }
    public var cy: Double { 0.5 * (y1 + y2) }
    public var w: Double { max(0.0, x2 - x1) }
    public var h: Double { max(0.0, y2 - y1) }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "source": source,
            "label": label,
            "conf": (confidence * 100.0).rounded() / 100.0,
            "x1": (x1 * 1000.0).rounded() / 1000.0,
            "y1": (y1 * 1000.0).rounded() / 1000.0,
            "x2": (x2 * 1000.0).rounded() / 1000.0,
            "y2": (y2 * 1000.0).rounded() / 1000.0,
            "distM": (distM * 10.0).rounded() / 10.0,
            "lateralM": (lateralM * 10.0).rounded() / 10.0,
            "widthM": (widthM * 10.0).rounded() / 10.0,
            "threat": threat,
            "inCorridor": inCorridor
        ]
        if !contour.isEmpty {
            d["contour"] = contour.map { pt in
                [(pt[0] * 1000.0).rounded() / 1000.0, (pt[1] * 1000.0).rounded() / 1000.0]
            }
        }
        if let ttc = ttcSeconds {
            d["ttcS"] = (ttc * 10.0).rounded() / 10.0
        }
        return d
    }
}

/// 12-band perspective lane corridor fitted from ground-plane depth + adaptive road appearance + yellow/white lane paint.
public struct FSDLaneCorridor: Codable, Equatable, Sendable {
    public let ysNorm: [Double]        // 12 bands [0.50 .. 0.81]
    public let leftX: [Double]
    public let rightX: [Double]
    public let centerX: [Double]
    public let safePathX: [Double]     // Obstacle-avoiding smooth offset path inside corridor
    public let leftType: String        // "YELLOW" | "WHITE" | "CURB" | "PRIOR"
    public let rightType: String       // "WHITE" | "CURB" | "PRIOR"
    public let laneAimX: Double        // Lookahead X at y=0.56 (~1.0s ahead)
    public let laneAimOffset: Double   // [-1, +1]
    public let laneWidthM: Double      // Calibrated physical lane width (meters)
    public let laneConfidence: Double  // [0, 1]
    public let yHorizon: Double

    public static let empty = FSDLaneCorridor(
        ysNorm: [], leftX: [], rightX: [], centerX: [], safePathX: [],
        leftType: "PRIOR", rightType: "PRIOR",
        laneAimX: 0.50, laneAimOffset: 0.0, laneWidthM: 3.6, laneConfidence: 0.0, yHorizon: 0.45
    )

    public func toDictionary() -> [String: Any] {
        func r3(_ arr: [Double]) -> [Double] { arr.map { ($0 * 1000.0).rounded() / 1000.0 } }
        return [
            "ys": r3(ysNorm),
            "leftX": r3(leftX),
            "rightX": r3(rightX),
            "centerX": r3(centerX),
            "safePathX": r3(safePathX),
            "leftType": leftType,
            "rightType": rightType,
            "aimX": (laneAimX * 1000.0).rounded() / 1000.0,
            "aimOffset": (laneAimOffset * 1000.0).rounded() / 1000.0,
            "widthM": (laneWidthM * 10.0).rounded() / 10.0,
            "conf": (laneConfidence * 100.0).rounded() / 100.0,
            "yHorizon": (yHorizon * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Drop-in S0 control contract computed from fused lane + 214x120 depth obstacles.
public struct FSDS0DropIn: Codable, Equatable, Sendable {
    public let laneAimOffset: Double
    public let obsAvoidShift: Double
    public let roadCenterOffset: Double
    public let leftOpen: Double
    public let centerOpen: Double
    public let rightOpen: Double
    public let frontBlockScore: Double
    public let safeSpeedCap: Double
    public let minCorridorDistM: Double
    public let s0Steer: Double
    public let s0Throttle: Double
    public let s0Brake: Double
    public let isFlatWall: Bool

    public static let empty = FSDS0DropIn(
        laneAimOffset: 0, obsAvoidShift: 0, roadCenterOffset: 0,
        leftOpen: 1, centerOpen: 1, rightOpen: 1,
        frontBlockScore: 0, safeSpeedCap: 1, minCorridorDistM: 40.0,
        s0Steer: 0, s0Throttle: 0, s0Brake: 0, isFlatWall: false
    )

    public func toDictionary() -> [String: Any] {
        return [
            "laneAimOffset": (laneAimOffset * 1000.0).rounded() / 1000.0,
            "obsAvoidShift": (obsAvoidShift * 1000.0).rounded() / 1000.0,
            "roadCenterOffset": (roadCenterOffset * 1000.0).rounded() / 1000.0,
            "leftOpen": (leftOpen * 1000.0).rounded() / 1000.0,
            "centerOpen": (centerOpen * 1000.0).rounded() / 1000.0,
            "rightOpen": (rightOpen * 1000.0).rounded() / 1000.0,
            "frontBlockScore": (frontBlockScore * 1000.0).rounded() / 1000.0,
            "safeSpeedCap": (safeSpeedCap * 1000.0).rounded() / 1000.0,
            "minCorridorDistM": (minCorridorDistM * 10.0).rounded() / 10.0,
            "steer": (s0Steer * 1000.0).rounded() / 1000.0,
            "throttle": (s0Throttle * 1000.0).rounded() / 1000.0,
            "brake": (s0Brake * 1000.0).rounded() / 1000.0,
            "isFlatWall": isFlatWall
        ]
    }
}

/// Complete real-time FSD perception snapshot attached to `ANEPerceptionResult` and broadcast to App + Web 8767 HUDs.
public struct FSDPerceptionSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let available: Bool
    public let cvMs: Double
    public let egoBox: [Double]        // [x1, y1, x2, y2]
    public let lane: FSDLaneCorridor
    public let obstacles: [FSDDetectedObstacle]
    public let s0: FSDS0DropIn

    public static let empty = FSDPerceptionSnapshot(
        timestamp: 0, available: false, cvMs: 0,
        egoBox: [0.35, 0.56, 0.65, 0.87],
        lane: .empty, obstacles: [], s0: .empty
    )

    public func toDictionary() -> [String: Any] {
        return [
            "timestamp": timestamp,
            "available": available,
            "cvMs": (cvMs * 10.0).rounded() / 10.0,
            "egoBox": egoBox.map { ($0 * 1000.0).rounded() / 1000.0 },
            "lane": lane.toDictionary(),
            "obstacles": obstacles.map { $0.toDictionary() },
            "s0": s0.toDictionary()
        ]
    }
}

/// Stateful, thread-safe native Swift engine executing the verified 214x120 DepthAnythingV2 ground-plane residual
/// structural obstacle detector (pillars, concrete walls, barriers, poles, missed vehicles) + 12-band perspective
/// yellow/white lane corridor fitter + S0 drop-in driving law in <2.5ms on Apple Silicon.
public final class FSDPerceptionEngine: @unchecked Sendable {
    public static let gridW = 214
    public static let gridH = 120

    private let lock = NSLock()
    private var prevEgoBox: (Double, Double, Double, Double) = (0.35, 0.56, 0.65, 0.87)
    private var prevEgoDepth: Double = 0.72
    private var prevLeftX: [Double]? = nil
    private var prevRightX: [Double]? = nil
    private var prevObsShift: Double = 0.0
    private var prevS0Steer: Double = 0.0
    private var prevYoloTracks: [(cx: Double, y2: Double, area: Double)] = []
    private var frameCount: Int = 0

    // Unchanged SwiftSystem0Engine driving constants
    private let kpRoadOffset = 0.90
    private let kpOpenBalance = 0.52
    private let deadzone = 0.055
    private let steerEMA = 0.42
    private let baseThrottle = 0.72
    private let minCruiseThrottle = 0.34
    private let turnThrottleDrop = 0.46
    private let blockBrakeThresh = 0.68
    private let blockBrakeGain = 0.45

    private static let vehicleLabels: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle"]
    private static let dynamicLabels: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle", "person", "stop sign", "traffic light"]
    private static let ysNorm: [Double] = (0..<12).map { 0.49 + (0.38 * Double($0) / 11.0) }

    // Precomputed static HUD exclusion mask at 214x120 (bottom-left minimap + top-right HUD + 1% border)
    private static let hudMask: [Bool] = {
        let w = gridW, h = gridH
        var m = [Bool](repeating: false, count: w * h)
        let mmY0 = Int(Double(h) * 0.69), mmX1 = Int(Double(w) * 0.25)
        let trY1 = Int(Double(h) * 0.16), trX0 = Int(Double(w) * 0.80)
        let bY0 = Int(Double(h) * 0.96)
        let xL = max(1, Int(Double(w) * 0.01)), xR = Int(Double(w) * 0.99)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                if (y >= mmY0 && x < mmX1)
                    || (y < trY1 && x >= trX0)
                    || (y >= bY0)
                    || (x < xL || x >= xR) {
                    m[row + x] = true
                }
            }
        }
        return m
    }()

    public init() {}

    public func reset() {
        lock.withLock {
            prevEgoBox = (0.35, 0.56, 0.65, 0.87)
            prevEgoDepth = 0.72
            prevLeftX = nil
            prevRightX = nil
            prevObsShift = 0.0
            prevS0Steer = 0.0
            prevYoloTracks = []
            frameCount = 0
        }
    }

    /// Runs the complete 214x120 Depth + YOLO + RGB perspective lane/obstacle fusion in <2.5ms.
    /// - Parameters:
    ///   - depthGrid: 214x120 Float inverse-depth map (higher = closer, normalized ~[0, 1]).
    ///   - pixelBuffer: Optional live BGRA video frame for yellow/white paint & adaptive road asphalt segmentation.
    ///   - cgImage: Optional fallback CGImage if pixelBuffer is nil.
    ///   - yoloObjects: Raw YOLO11n detections on this frame.
    ///   - timestamp: Frame timestamp.
    public func process(
        depthGrid: [Float],
        pixelBuffer: CVPixelBuffer?,
        cgImage: CGImage?,
        yoloObjects: [DetectedSceneObject],
        timestamp: TimeInterval
    ) -> FSDPerceptionSnapshot {
        let dw = Self.gridW
        let dh = Self.gridH
        guard depthGrid.count == dw * dh else { return .empty }
        let t0 = CFAbsoluteTimeGetCurrent()

        return lock.withLock {
            // Normalize depth defensively if raw model range exceeds [0, 1.05]
            var depth = depthGrid
            var dMin: Float = .greatestFiniteMagnitude
            var dMax: Float = -.greatestFiniteMagnitude
            for v in depth {
                if v < dMin { dMin = v }
                if v > dMax { dMax = v }
            }
            if dMax > 1.08 || dMin < -0.05 {
                let span = max(1e-4 as Float, dMax - dMin)
                for i in 0..<depth.count {
                    depth[i] = max(0, min(1, (depth[i] - dMin) / span))
                }
            }

            let hudMask = Self.hudMask
            let (egoBox, cleanYolo) = filterYoloAndFindEgo(yoloObjects)

            // Build dilated ego vehicle mask at 214x120
            var egoMask = [Bool](repeating: false, count: dw * dh)
            let ex0 = max(0, Int((egoBox.0 - 0.012) * Double(dw)))
            let ey0 = max(0, Int((egoBox.1 - 0.010) * Double(dh)))
            let ex1 = min(dw, Int((egoBox.2 + 0.012) * Double(dw)))
            let ey1 = min(dh, Int((egoBox.3 + 0.015) * Double(dh)))
            if ey0 < ey1 && ex0 < ex1 {
                for y in ey0..<ey1 {
                    let row = y * dw
                    for x in ex0..<ex1 { egoMask[row + x] = true }
                }
            }

            var yoloMask = [Bool](repeating: false, count: dw * dh)
            for yo in cleanYolo {
                let bx0 = max(0, Int(yo.x1 * Double(dw)))
                let by0 = max(0, Int(yo.y1 * Double(dh)))
                let bx1 = min(dw, Int(yo.x2 * Double(dw)))
                let by1 = min(dh, Int(yo.y2 * Double(dh)))
                if by0 < by1 && bx0 < bx1 {
                    for y in by0..<by1 {
                        let row = y * dw
                        for x in bx0..<bx1 { yoloMask[row + x] = true }
                    }
                }
            }

            // 1. Robust Theil-Sen Ground-Plane Regression + Flat-Wall Check
            let (dGround1D, yHorizon, isFlatWall) = fitGroundPlane(
                depth: depth, hudMask: hudMask, egoMask: egoMask, yoloMask: yoloMask
            )

            // 2. Multi-Source Obstacle Extraction (YOLO+Depth + 214x120 Depth Structural Residual + Flat-Wall)
            var (obstacles, obsMask) = extractObstacles(
                depth: depth,
                dGround1D: dGround1D,
                yHorizon: yHorizon,
                isFlatWall: isFlatWall,
                hudMask: hudMask,
                egoMask: egoMask,
                yoloObjs: cleanYolo
            )

            // 3. 12-Band Perspective Lane Aiming & Drivable Corridor (Ground-Plane + Adaptive Road Color + Paint Ridge)
            let rgbGrid = extractRGB214x120(pixelBuffer: pixelBuffer, cgImage: cgImage)
            let rawLane = detectLaneAndCorridor(
                rgb: rgbGrid,
                depth: depth,
                dGround1D: dGround1D,
                yHorizon: yHorizon,
                isFlatWall: isFlatWall,
                hudMask: hudMask,
                egoMask: egoMask,
                obsMask: obsMask
            )

            // 4. Drop-in S0 Control Computation + Safe Offset Path
            let (s0, safePathX) = computeS0DropIn(
                lane: rawLane,
                obstacles: &obstacles,
                depth: depth,
                isFlatWall: isFlatWall
            )

            let finalLane = FSDLaneCorridor(
                ysNorm: rawLane.ysNorm,
                leftX: rawLane.leftX,
                rightX: rawLane.rightX,
                centerX: rawLane.centerX,
                safePathX: safePathX,
                leftType: rawLane.leftType,
                rightType: rawLane.rightType,
                laneAimX: rawLane.laneAimX,
                laneAimOffset: rawLane.laneAimOffset,
                laneWidthM: rawLane.laneWidthM,
                laneConfidence: rawLane.laneConfidence,
                yHorizon: rawLane.yHorizon
            )

            frameCount += 1
            let cvMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            return FSDPerceptionSnapshot(
                timestamp: timestamp,
                available: true,
                cvMs: cvMs,
                egoBox: [egoBox.0, egoBox.1, egoBox.2, egoBox.3],
                lane: finalLane,
                obstacles: obstacles,
                s0: s0
            )
        }
    }

    // MARK: - Step 0: Class-Agnostic NMS & Ego Vehicle Isolation

    private struct CleanYolo {
        let label: String
        let conf: Double
        let x1: Double, y1: Double, x2: Double, y2: Double
        let cx: Double, cy: Double, w: Double, h: Double
    }

    private func boxIoU(_ a: (Double, Double, Double, Double), _ b: (Double, Double, Double, Double)) -> Double {
        let ix1 = max(a.0, b.0), iy1 = max(a.1, b.1)
        let ix2 = min(a.2, b.2), iy2 = min(a.3, b.3)
        let iw = max(0.0, ix2 - ix1), ih = max(0.0, iy2 - iy1)
        let inter = iw * ih
        if inter <= 0 { return 0 }
        let areaA = max(0.0, a.2 - a.0) * max(0.0, a.3 - a.1)
        let areaB = max(0.0, b.2 - b.0) * max(0.0, b.3 - b.1)
        return inter / max(1e-6, areaA + areaB - inter)
    }

    private func boxOverlapRatio(_ small: (Double, Double, Double, Double), _ big: (Double, Double, Double, Double)) -> Double {
        let ix1 = max(small.0, big.0), iy1 = max(small.1, big.1)
        let ix2 = min(small.2, big.2), iy2 = min(small.3, big.3)
        let iw = max(0.0, ix2 - ix1), ih = max(0.0, iy2 - iy1)
        let areaS = max(1e-6, (small.2 - small.0) * (small.3 - small.1))
        return (iw * ih) / areaS
    }

    private func filterYoloAndFindEgo(_ rawObjs: [DetectedSceneObject]) -> ((Double, Double, Double, Double), [CleanYolo]) {
        var cleaned: [CleanYolo] = []
        cleaned.reserveCapacity(rawObjs.count)
        for o in rawObjs {
            let lbl = o.label.lowercased()
            guard Self.dynamicLabels.contains(lbl) else { continue }
            let x1 = max(0.0, o.x)
            let y1 = max(0.0, o.y)
            let x2 = min(1.0, x1 + o.w)
            let y2 = min(1.0, y1 + o.h)
            let w = x2 - x1
            let h = y2 - y1
            guard w >= 0.022 && h >= 0.025 else { continue }
            let cx = 0.5 * (x1 + x2)
            let cy = 0.5 * (y1 + y2)
            // Reject minimap false positives
            if cx < 0.245 && cy > 0.69 { continue }
            cleaned.append(CleanYolo(label: lbl, conf: o.confidence, x1: x1, y1: y1, x2: x2, y2: y2, cx: cx, cy: cy, w: w, h: h))
        }

        cleaned.sort { $0.conf > $1.conf }
        var kept: [CleanYolo] = []
        for cand in cleaned {
            let candBox = (cand.x1, cand.y1, cand.x2, cand.y2)
            let candIsVeh = Self.vehicleLabels.contains(cand.label)
            var dup = false
            for k in kept {
                let kIsVeh = Self.vehicleLabels.contains(k.label)
                if candIsVeh == kIsVeh && boxIoU(candBox, (k.x1, k.y1, k.x2, k.y2)) > 0.48 {
                    dup = true
                    break
                }
            }
            if !dup { kept.append(cand) }
        }

        // Identify player's own 3rd-person vehicle (lower-center anchor)
        var egoIdx = -1
        var bestScore = Double.greatestFiniteMagnitude
        for (i, d) in kept.enumerated() {
            guard Self.vehicleLabels.contains(d.label) else { continue }
            if d.cx >= 0.34 && d.cx <= 0.66 && d.y2 >= 0.74 && d.y1 >= 0.42 && d.y1 <= 0.68 && d.w >= 0.11 && d.w <= 0.48 {
                let distC = abs(d.cx - 0.50) + 0.5 * abs(d.y2 - 0.84)
                if distC < bestScore {
                    bestScore = distC
                    egoIdx = i
                }
            }
        }
        if egoIdx >= 0 {
            let eb = kept.remove(at: egoIdx)
            let a = (frameCount > 0) ? 0.45 : 1.0
            prevEgoBox = (
                a * eb.x1 + (1.0 - a) * prevEgoBox.0,
                a * eb.y1 + (1.0 - a) * prevEgoBox.1,
                a * eb.x2 + (1.0 - a) * prevEgoBox.2,
                a * eb.y2 + (1.0 - a) * prevEgoBox.3
            )
        }
        let others = kept.filter { boxOverlapRatio(($0.x1, $0.y1, $0.x2, $0.y2), prevEgoBox) < 0.55 }
        return (prevEgoBox, others)
    }

    // MARK: - Step 1: Theil-Sen Ground Plane Regression + Flat-Wall Check

    private func percentile(_ vals: [Float], p: Double) -> Double {
        guard !vals.isEmpty else { return 0.0 }
        let sorted = vals.sorted()
        let idx = max(0, min(sorted.count - 1, Int((Double(sorted.count - 1) * p).rounded())))
        return Double(sorted[idx])
    }

    private func medianDouble(_ vals: [Double]) -> Double {
        guard !vals.isEmpty else { return 0.0 }
        let sorted = vals.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 { return sorted[mid] }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    private func fitGroundPlane(
        depth: [Float],
        hudMask: [Bool],
        egoMask: [Bool],
        yoloMask: [Bool]
    ) -> (dGround1D: [Float], yHorizon: Double, isFlatWall: Bool) {
        let dw = Self.gridW, dh = Self.gridH

        // Self-calibrating ego vehicle depth
        var egoVals: [Float] = []
        egoVals.reserveCapacity(900)
        for i in 0..<depth.count where egoMask[i] {
            egoVals.append(depth[i])
        }
        if egoVals.count >= 30 {
            let dEgoCur = percentile(egoVals, p: 0.55)
            if dEgoCur >= 0.35 && dEgoCur <= 0.98 {
                prevEgoDepth = 0.6 * dEgoCur + 0.4 * prevEgoDepth
            }
        }

        // Flat-wall / dead-end detection in far-center vs mid-center band
        let farY0 = Int(Double(dh) * 0.28), farY1 = Int(Double(dh) * 0.46)
        let midY1 = Int(Double(dh) * 0.58)
        let farX0 = Int(Double(dw) * 0.28), farX1 = Int(Double(dw) * 0.72)
        var farVals: [Float] = []
        var midVals: [Float] = []
        farVals.reserveCapacity((farY1 - farY0) * (farX1 - farX0))
        midVals.reserveCapacity((midY1 - farY1) * (farX1 - farX0))
        for y in farY0..<farY1 {
            let row = y * dw
            for x in farX0..<farX1 { farVals.append(depth[row + x]) }
        }
        for y in farY1..<midY1 {
            let row = y * dw
            for x in farX0..<farX1 { midVals.append(depth[row + x]) }
        }
        let farMed = percentile(farVals, p: 0.50)
        let midMed = percentile(midVals, p: 0.50)
        let vertGrad = midMed - farMed
        let isFlatWall = (farMed >= 0.23 && midMed >= 0.27 && vertGrad < 0.18)

        // Dynamic horizon estimation
        var yHorizon = 0.45
        if !isFlatWall {
            let cX0 = Int(Double(dw) * 0.35), cX1 = Int(Double(dw) * 0.65)
            var rowP25 = [Double](repeating: 0, count: dh)
            var rowBuf = [Float]()
            rowBuf.reserveCapacity(cX1 - cX0)
            for r in Int(Double(dh) * 0.20)..<Int(Double(dh) * 0.55) {
                rowBuf.removeAll(keepingCapacity: true)
                let base = r * dw
                for x in cX0..<cX1 { rowBuf.append(depth[base + x]) }
                rowP25[r] = percentile(rowBuf, p: 0.25)
            }
            var bg = Double.greatestFiniteMagnitude
            for r in Int(Double(dh) * 0.20)..<Int(Double(dh) * 0.48) {
                if rowP25[r] < bg { bg = rowP25[r] }
            }
            for r in Int(Double(dh) * 0.36)..<Int(Double(dh) * 0.54) {
                if rowP25[r] > bg + 0.045 {
                    yHorizon = max(0.41, min(0.49, Double(r - 2) / Double(dh)))
                    break
                }
            }
        }

        // Sample road lower envelope (22nd percentile) across y in [0.50 .. 0.90]
        var ysFit: [Double] = []
        var dsFit: [Double] = []
        let xLo = Int(Double(dw) * 0.22), xHi = Int(Double(dw) * 0.84)
        var validBuf: [Float] = []
        validBuf.reserveCapacity(xHi - xLo)
        for r in Int(Double(dh) * 0.50)..<Int(Double(dh) * 0.90) {
            validBuf.removeAll(keepingCapacity: true)
            let base = r * dw
            for x in xLo..<xHi {
                let idx = base + x
                if !hudMask[idx] && !egoMask[idx] && !yoloMask[idx] {
                    validBuf.append(depth[idx])
                }
            }
            if validBuf.count >= 18 {
                ysFit.append(Double(r) / Double(dh))
                dsFit.append(percentile(validBuf, p: 0.22))
            }
        }

        var slopeA = 1.25
        var interceptB = -0.52
        if ysFit.count >= 6 {
            var slopes: [Double] = []
            let n = ysFit.count
            var i = 0
            while i < n {
                var j = i + 4
                while j < n {
                    let dy = ysFit[j] - ysFit[i]
                    if dy > 0.05 {
                        slopes.append((dsFit[j] - dsFit[i]) / dy)
                    }
                    j += 2
                }
                i += 2
            }
            if !slopes.isEmpty {
                slopeA = max(0.55, min(2.4, medianDouble(slopes)))
            }
            let intercepts = (0..<n).map { dsFit[$0] - slopeA * ysFit[$0] }
            interceptB = medianDouble(intercepts)
        }

        var dGround = [Float](repeating: 0.05, count: dh)
        let hRow = max(0, min(dh - 1, Int(yHorizon * Double(dh))))
        for r in 0..<dh {
            let yn = Double(r) / Double(dh - 1)
            let val = max(0.04, min(0.98, slopeA * yn + interceptB))
            dGround[r] = Float(val)
        }
        let skyFloor = max(Float(0.05), dGround[hRow])
        for r in 0..<hRow {
            dGround[r] = skyFloor
        }
        return (dGround, yHorizon, isFlatWall)
    }

    // MARK: - Step 2: Distance Calibration & Multi-Source Obstacle Extraction

    private func estimateDistanceM(dObs: Double, yBottom: Double, yHorizon: Double, isWall: Bool) -> Double {
        let zEgoCam = 5.6
        let dEgo = max(0.45, prevEgoDepth)
        let zCam = zEgoCam * (dEgo / max(0.06, dObs))
        let zDepth = max(1.8, zCam - zEgoCam)
        if isWall {
            return max(2.5, min(22.0, zDepth))
        }
        let dy = max(0.032, yBottom - yHorizon)
        let zGeom = max(1.8, (2.35 / dy) - 1.2)
        return max(2.0, min(42.0, 0.65 * zDepth + 0.35 * zGeom))
    }

    private func threatFromDist(_ distM: Double) -> String {
        if distM < 8.0 { return "RED" }
        if distM < 16.0 { return "ORANGE" }
        return "YELLOW"
    }

    private func projectLateralM(cxNorm: Double, distM: Double) -> Double {
        return (cxNorm - 0.50) * 2.0 * 0.60 * (distM + 5.0)
    }

    private func extractObstacles(
        depth: [Float],
        dGround1D: [Float],
        yHorizon: Double,
        isFlatWall: Bool,
        hudMask: [Bool],
        egoMask: [Bool],
        yoloObjs: [CleanYolo]
    ) -> ([FSDDetectedObstacle], [Bool]) {
        let dw = Self.gridW, dh = Self.gridH
        let total = dw * dh
        var residual = [Float](repeating: 0, count: total)
        for y in 0..<dh {
            let g = dGround1D[y]
            let row = y * dw
            for x in 0..<dw {
                let idx = row + x
                if !hudMask[idx] && !egoMask[idx] {
                    let r = depth[idx] - g
                    if r > 0 { residual[idx] = r }
                }
            }
        }

        var obstacles: [FSDDetectedObstacle] = []
        var obsMask = [Bool](repeating: false, count: total)
        var yoloBoxesKept: [(Double, Double, Double, Double)] = []
        var nextId = 1
        var newTracks: [(cx: Double, y2: Double, area: Double)] = []

        // 2a. YOLO11n Dynamic Obstacles enriched with DepthAnythingV2 distance + looming TTC
        for yo in yoloObjs {
            guard yo.y2 >= 0.44 && yo.y1 <= 0.88 else { continue }
            let bx0 = max(0, Int(yo.x1 * Double(dw)))
            let bx1 = min(dw, Int(yo.x2 * Double(dw)))
            let by0 = max(0, Int(yo.y1 * Double(dh)))
            let by1 = min(dh, Int(yo.y2 * Double(dh)))
            guard bx1 > bx0 + 1 && by1 > by0 + 1 else { continue }

            let cx0 = bx0 + Int(0.18 * Double(bx1 - bx0))
            let cx1 = max(cx0 + 1, bx1 - Int(0.18 * Double(bx1 - bx0)))
            let cy0 = by0 + Int(0.20 * Double(by1 - by0))
            let cy1 = max(cy0 + 1, by1 - Int(0.12 * Double(by1 - by0)))
            var patchD: [Float] = []
            patchD.reserveCapacity((cy1 - cy0) * (cx1 - cx0))
            for y in cy0..<cy1 {
                let row = y * dw
                for x in cx0..<cx1 { patchD.append(depth[row + x]) }
            }
            let dObs = patchD.isEmpty ? 0.15 : percentile(patchD, p: 0.68)
            let distM = estimateDistanceM(dObs: dObs, yBottom: yo.y2, yHorizon: yHorizon, isWall: false)
            guard distM <= 32.0 else { continue }

            let area = yo.w * yo.h
            var ttcS: Double? = nil
            for pt in prevYoloTracks {
                if abs(pt.cx - yo.cx) < 0.07 && abs(pt.y2 - yo.y2) < 0.07 {
                    let ratio = area / max(1e-5, pt.area)
                    if ratio > 1.045 && yo.cx >= 0.25 && yo.cx <= 0.78 && distM < 18.0 {
                        let scaleRate = sqrt(ratio) - 1.0
                        ttcS = min(9.9, max(0.5, 0.067 / max(1e-3, scaleRate)))
                    }
                    break
                }
            }
            newTracks.append((cx: yo.cx, y2: yo.y2, area: area))

            for y in by0..<by1 {
                let row = y * dw
                for x in bx0..<bx1 { obsMask[row + x] = true }
            }
            yoloBoxesKept.append((yo.x1, yo.y1, yo.x2, yo.y2))

            let latM = projectLateralM(cxNorm: yo.cx, distM: distM)
            let widthM = max(0.8, min(4.2, yo.w * 1.2 * (distM + 5.0)))
            let lblUpper = (yo.label == "motorcycle") ? "BIKE" : yo.label.uppercased()
            obstacles.append(FSDDetectedObstacle(
                id: nextId,
                source: "YOLO+DEPTH",
                label: lblUpper,
                confidence: yo.conf,
                x1: yo.x1, y1: yo.y1, x2: yo.x2, y2: yo.y2,
                contour: [],
                distM: distM,
                lateralM: latM,
                widthM: widthM,
                threat: threatFromDist(distM),
                inCorridor: false,
                ttcSeconds: ttcS
            ))
            nextId += 1
        }
        prevYoloTracks = newTracks

        // 2b. DepthAnythingV2 Structural Obstacles (pillars, walls, barriers, poles, missed vans)
        var structBin = [UInt8](repeating: 0, count: total)
        let yTopLim = Int(Double(dh) * 0.18)
        let yBotLim = Int(Double(dh) * 0.87)
        for r in yTopLim..<yBotLim {
            let yn = Double(r) / Double(dh)
            let threshR: Float = (yn < yHorizon) ? 0.13 : 0.11
            let threshD: Float = (yn < yHorizon) ? 0.22 : 0.21
            let row = r * dw
            for c in 0..<dw {
                let idx = row + c
                if residual[idx] >= threshR && depth[idx] >= threshD && !hudMask[idx] && !egoMask[idx] {
                    structBin[idx] = 1
                }
            }
        }

        // Suppress pixels within 2px dilation of YOLO detections
        for y in 0..<dh {
            let y0 = max(0, y - 2), y1 = min(dh - 1, y + 2)
            for x in 0..<dw where structBin[y * dw + x] != 0 {
                let x0 = max(0, x - 2), x1 = min(dw - 1, x + 2)
                var hitYolo = false
                outer: for yy in y0...y1 {
                    let rr = yy * dw
                    for xx in x0...x1 {
                        if obsMask[rr + xx] { hitYolo = true; break outer }
                    }
                }
                if hitYolo { structBin[y * dw + x] = 0 }
            }
        }

        // Morphological open (3x3) + close (5x7)
        structBin = morphOpen(structBin, w: dw, h: dh, rx: 1, ry: 1)
        structBin = morphClose(structBin, w: dw, h: dh, rx: 2, ry: 3)

        // Connected components (8-connected BFS) + lightweight row-envelope polygon contour
        var labels = [Int32](repeating: 0, count: total)
        var queue = [Int]()
        queue.reserveCapacity(512)
        var compId: Int32 = 0

        for startIdx in 0..<total {
            guard structBin[startIdx] != 0 && labels[startIdx] == 0 else { continue }
            compId += 1
            var pixels: [Int] = []
            pixels.reserveCapacity(128)
            queue.removeAll(keepingCapacity: true)
            labels[startIdx] = compId
            queue.append(startIdx)
            var qHead = 0
            var minX = dw, maxX = 0, minY = dh, maxY = 0
            while qHead < queue.count {
                let cur = queue[qHead]
                qHead += 1
                pixels.append(cur)
                let cy = cur / dw
                let cx = cur - cy * dw
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }
                let y0 = max(0, cy - 1), y1 = min(dh - 1, cy + 1)
                let x0 = max(0, cx - 1), x1 = min(dw - 1, cx + 1)
                for ny in y0...y1 {
                    let rr = ny * dw
                    for nx in x0...x1 {
                        let nIdx = rr + nx
                        if structBin[nIdx] != 0 && labels[nIdx] == 0 {
                            labels[nIdx] = compId
                            queue.append(nIdx)
                        }
                    }
                }
            }

            let areaPx = pixels.count
            guard areaPx >= 48 else { continue }
            let x1 = Double(minX) / Double(dw)
            let y1 = Double(minY) / Double(dh)
            let x2 = Double(maxX + 1) / Double(dw)
            let y2 = Double(maxY + 1) / Double(dh)
            // Ground-contact filter: reject floating ceilings/sky/canopies
            guard y2 >= 0.51 && y2 <= 0.90 else { continue }
            guard (x2 - x1) >= 0.025 && (y2 - y1) >= 0.065 else { continue }
            if x2 < 0.27 && y1 > 0.60 { continue }
            if yoloBoxesKept.contains(where: { boxOverlapRatio((x1, y1, x2, y2), $0) > 0.42 }) { continue }

            var compD: [Float] = []
            compD.reserveCapacity(areaPx)
            var rSum: Double = 0
            for idx in pixels {
                compD.append(depth[idx])
                rSum += Double(residual[idx])
            }
            let dObs = percentile(compD, p: 0.72)
            let rMean = rSum / Double(areaPx)
            guard rMean >= 0.11 && dObs >= 0.24 else { continue }

            let distM = estimateDistanceM(dObs: dObs, yBottom: y2, yHorizon: yHorizon, isWall: false)
            guard distM <= 26.0 else { continue }

            // Build crisp 10-vertex row-envelope contour (left edge top->bottom, right edge bottom->top)
            let contour = buildRowEnvelopeContour(pixels: pixels, minY: minY, maxY: maxY, dw: dw, dh: dh)

            let bw = x2 - x1
            let bh = y2 - y1
            let aspect = bh / max(1e-4, bw)
            let cx = 0.5 * (x1 + x2)
            let sLabel: String
            if aspect >= 1.85 && y1 < 0.38 {
                sLabel = "PILLAR"
            } else if aspect >= 2.2 && bw < 0.08 {
                sLabel = "POLE"
            } else if bw >= 0.22 && bh >= 0.18 && y1 < 0.42 {
                sLabel = "WALL"
            } else if bh < 0.14 && (cx < 0.30 || cx > 0.70) {
                sLabel = "CURB/BARRIER"
            } else if bw >= 0.13 && bh >= 0.15 && y2 >= 0.64 {
                sLabel = "VEHICLE/OBS"
            } else {
                sLabel = "BARRIER"
            }

            for idx in pixels { obsMask[idx] = true }
            let latM = projectLateralM(cxNorm: cx, distM: distM)
            let widthM = max(0.6, min(6.5, bw * 1.15 * (distM + 4.8)))
            obstacles.append(FSDDetectedObstacle(
                id: nextId,
                source: "DEPTH_STRUCT",
                label: sLabel,
                confidence: min(0.96, 0.55 + rMean * 1.3),
                x1: x1, y1: y1, x2: x2, y2: y2,
                contour: contour,
                distM: distM,
                lateralM: latM,
                widthM: widthM,
                threat: threatFromDist(distM),
                inCorridor: false,
                ttcSeconds: nil
            ))
            nextId += 1
        }

        // 2c. Dead-End / Face-On Flat Wall Detector
        if isFlatWall {
            let wy0 = Int(Double(dh) * 0.24), wy1 = Int(Double(dh) * 0.58)
            let wx0 = Int(Double(dw) * 0.20), wx1 = Int(Double(dw) * 0.82)
            var wallPatch: [Float] = []
            wallPatch.reserveCapacity((wy1 - wy0) * (wx1 - wx0))
            for y in wy0..<wy1 {
                let row = y * dw
                for x in wx0..<wx1 { wallPatch.append(depth[row + x]) }
            }
            let dWall = percentile(wallPatch, p: 0.65)
            let distW = estimateDistanceM(dObs: dWall, yBottom: 0.60, yHorizon: yHorizon, isWall: true)
            obstacles.removeAll { o in
                o.source == "DEPTH_STRUCT" && o.y2 < 0.63 && o.x1 > 0.15 && o.x2 < 0.90
            }
            let alreadyCenterWall = obstacles.contains { o in
                o.source == "DEPTH_STRUCT" && o.x1 < 0.42 && o.x2 > 0.58 && o.distM < 11.0
            }
            if !alreadyCenterWall {
                for y in wy0..<wy1 {
                    let row = y * dw
                    for x in wx0..<wx1 { obsMask[row + x] = true }
                }
                obstacles.append(FSDDetectedObstacle(
                    id: nextId,
                    source: "DEPTH_WALL",
                    label: "WALL AHEAD",
                    confidence: 0.94,
                    x1: 0.20, y1: 0.24, x2: 0.82, y2: 0.57,
                    contour: [[0.20, 0.24], [0.82, 0.24], [0.82, 0.57], [0.20, 0.57]],
                    distM: distW,
                    lateralM: 0.0,
                    widthM: 8.0,
                    threat: threatFromDist(distW),
                    inCorridor: true,
                    ttcSeconds: nil
                ))
            }
        }

        obstacles.sort { $0.distM < $1.distM }
        if obstacles.count > 8 { obstacles = Array(obstacles.prefix(8)) }
        return (obstacles, obsMask)
    }

    private func buildRowEnvelopeContour(pixels: [Int], minY: Int, maxY: Int, dw: Int, dh: Int) -> [[Double]] {
        let rows = max(1, maxY - minY + 1)
        var rowMin = [Int](repeating: dw, count: rows)
        var rowMax = [Int](repeating: -1, count: rows)
        for idx in pixels {
            let y = idx / dw
            let x = idx - y * dw
            let ry = y - minY
            if x < rowMin[ry] { rowMin[ry] = x }
            if x > rowMax[ry] { rowMax[ry] = x }
        }
        let samples = min(5, rows)
        var leftPts: [[Double]] = []
        var rightPts: [[Double]] = []
        for s in 0..<samples {
            let ry = (samples == 1) ? 0 : Int((Double(s) * Double(rows - 1) / Double(samples - 1)).rounded())
            guard rowMax[ry] >= rowMin[ry] else { continue }
            let yn = (Double(minY + ry) + 0.5) / Double(dh)
            leftPts.append([Double(rowMin[ry]) / Double(dw), yn])
            rightPts.append([Double(rowMax[ry] + 1) / Double(dw), yn])
        }
        return leftPts + rightPts.reversed()
    }

    // MARK: - Step 3: 12-Band Perspective Lane Aiming & Drivable Corridor

    private struct RGBGrid {
        let r: [UInt8]
        let g: [UInt8]
        let b: [UInt8]
        let valid: Bool
    }

    private func extractRGB214x120(pixelBuffer: CVPixelBuffer?, cgImage: CGImage?) -> RGBGrid {
        let dw = Self.gridW, dh = Self.gridH
        let count = dw * dh
        var rr = [UInt8](repeating: 110, count: count)
        var gg = [UInt8](repeating: 110, count: count)
        var bb = [UInt8](repeating: 110, count: count)

        if let pb = pixelBuffer {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let w = CVPixelBufferGetWidth(pb)
            let h = CVPixelBufferGetHeight(pb)
            let fmt = CVPixelBufferGetPixelFormatType(pb)
            if w >= 16, h >= 16, fmt == kCVPixelFormatType_32BGRA, let base = CVPixelBufferGetBaseAddress(pb) {
                let bpr = CVPixelBufferGetBytesPerRow(pb)
                for gy in 0..<dh {
                    let py = min(h - 1, (gy * h) / dh)
                    let rowPtr = base.advanced(by: py * bpr).assumingMemoryBound(to: UInt8.self)
                    let dstRow = gy * dw
                    for gx in 0..<dw {
                        let px = min(w - 1, (gx * w) / dw)
                        let off = px * 4
                        bb[dstRow + gx] = rowPtr[off]
                        gg[dstRow + gx] = rowPtr[off + 1]
                        rr[dstRow + gx] = rowPtr[off + 2]
                    }
                }
                return RGBGrid(r: rr, g: gg, b: bb, valid: true)
            }
        }

        if let cg = cgImage {
            var rgba = [UInt8](repeating: 0, count: count * 4)
            let ok = rgba.withUnsafeMutableBytes { rawPtr -> Bool in
                guard let ptr = rawPtr.baseAddress,
                      let ctx = CGContext(
                        data: ptr, width: dw, height: dh,
                        bitsPerComponent: 8, bytesPerRow: dw * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                      ) else { return false }
                ctx.interpolationQuality = .low
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: dw, height: dh))
                return true
            }
            if ok {
                for i in 0..<count {
                    rr[i] = rgba[i * 4]
                    gg[i] = rgba[i * 4 + 1]
                    bb[i] = rgba[i * 4 + 2]
                }
                return RGBGrid(r: rr, g: gg, b: bb, valid: true)
            }
        }
        return RGBGrid(r: rr, g: gg, b: bb, valid: false)
    }

    private func detectLaneAndCorridor(
        rgb: RGBGrid,
        depth: [Float],
        dGround1D: [Float],
        yHorizon: Double,
        isFlatWall: Bool,
        hudMask: [Bool],
        egoMask: [Bool],
        obsMask: [Bool]
    ) -> FSDLaneCorridor {
        let dw = Self.gridW, dh = Self.gridH
        let total = dw * dh

        // 3a. Ground-plane mask + fast per-pixel HSV & luminance
        var onGround = [Bool](repeating: false, count: total)
        var gray = [Float](repeating: 0, count: total)
        var sat = [Float](repeating: 0, count: total)
        var hue = [Float](repeating: 0, count: total)   // OpenCV H scale [0..180]
        var val = [Float](repeating: 0, count: total)   // [0..255]
        var chA = [Float](repeating: 0, count: total)   // r - g chroma proxy
        var chB = [Float](repeating: 0, count: total)   // 0.5*(r+g) - b chroma proxy

        for y in 0..<dh {
            let gDepth = dGround1D[y]
            let row = y * dw
            for x in 0..<dw {
                let idx = row + x
                let res = depth[idx] - gDepth
                if res < 0.095 && res > -0.15 && !hudMask[idx] && !egoMask[idx] && !obsMask[idx] {
                    onGround[idx] = true
                }
                let rf = Float(rgb.r[idx])
                let gf = Float(rgb.g[idx])
                let bf = Float(rgb.b[idx])
                gray[idx] = 0.299 * rf + 0.587 * gf + 0.114 * bf
                let mx = max(rf, max(gf, bf))
                let mn = min(rf, min(gf, bf))
                let delta = mx - mn
                val[idx] = mx
                sat[idx] = (mx > 1.0) ? (255.0 * delta / mx) : 0.0
                if delta > 1.0 {
                    var hDeg: Float
                    if mx == rf {
                        hDeg = 60.0 * ((gf - bf) / delta)
                        if hDeg < 0 { hDeg += 360.0 }
                    } else if mx == gf {
                        hDeg = 60.0 * ((bf - rf) / delta + 2.0)
                    } else {
                        hDeg = 60.0 * ((rf - gf) / delta + 4.0)
                    }
                    hue[idx] = hDeg * 0.5 // OpenCV [0..180]
                }
                chA[idx] = rf - gf
                chB[idx] = 0.5 * (rf + gf) - bf
            }
        }

        // 3b. Adaptive per-frame road appearance model sampled flanking ego tires
        var seedL: [Float] = []
        var seedA: [Float] = []
        var seedB: [Float] = []
        seedL.reserveCapacity(1200)
        seedA.reserveCapacity(1200)
        seedB.reserveCapacity(1200)
        let sy0 = Int(Double(dh) * 0.56), sy1 = Int(Double(dh) * 0.82)
        let sxL0 = Int(Double(dw) * 0.27), sxL1 = Int(Double(dw) * 0.40)
        let sxR0 = Int(Double(dw) * 0.60), sxR1 = Int(Double(dw) * 0.74)
        let sfY0 = Int(Double(dh) * 0.49), sfY1 = Int(Double(dh) * 0.57)
        let sfX0 = Int(Double(dw) * 0.40), sfX1 = Int(Double(dw) * 0.60)
        for y in sfY0..<sy1 {
            let row = y * dw
            for x in sxL0..<sxR1 {
                let inFlank = (y >= sy0 && ((x >= sxL0 && x < sxL1) || (x >= sxR0 && x < sxR1)))
                let inFront = (y >= sfY0 && y < sfY1 && x >= sfX0 && x < sfX1)
                guard inFlank || inFront else { continue }
                let idx = row + x
                if onGround[idx] && (!rgb.valid || sat[idx] < 85.0) {
                    seedL.append(gray[idx])
                    seedA.append(chA[idx])
                    seedB.append(chB[idx])
                }
            }
        }

        let roadLMed: Float
        let roadAMed: Float
        let roadBMed: Float
        let roadLStd: Float
        if seedL.count >= 35 && rgb.valid {
            roadLMed = Float(percentile(seedL, p: 0.50))
            roadAMed = Float(percentile(seedA, p: 0.50))
            roadBMed = Float(percentile(seedB, p: 0.50))
            let meanL = seedL.reduce(0, +) / Float(seedL.count)
            var varL: Float = 0
            for v in seedL { let d = v - meanL; varL += d * d }
            roadLStd = max(14.0, min(42.0, sqrt(varL / Float(seedL.count))))
        } else {
            roadLMed = 115.0; roadAMed = 0.0; roadBMed = 0.0; roadLStd = 28.0
        }

        // Drivable asphalt mask + fast morphological close/open
        var drivU8 = [UInt8](repeating: 0, count: total)
        let yDrivStart = Int(Double(dh) * (yHorizon + 0.015))
        let yDrivEnd = Int(Double(dh) * 0.90)
        let lDenom = max(30.0 as Float, roadLStd * 2.35)
        for y in yDrivStart..<yDrivEnd {
            let row = y * dw
            for x in 0..<dw {
                let idx = row + x
                guard onGround[idx] else { continue }
                if !rgb.valid {
                    drivU8[idx] = 1
                } else if sat[idx] < 108.0 {
                    let dl = abs(gray[idx] - roadLMed) / lDenom
                    let da = abs(chA[idx] - roadAMed) / 30.0
                    let db = abs(chB[idx] - roadBMed) / 32.0
                    let cdist = sqrt(0.42 * dl * dl + da * da + db * db)
                    if cdist < 2.25 { drivU8[idx] = 1 }
                }
            }
        }
        drivU8 = morphClose(drivU8, w: dw, h: dh, rx: 3, ry: 2)
        drivU8 = morphOpen(drivU8, w: dw, h: dh, rx: 1, ry: 1)

        // 3c. Painted Lane Marking Detection (1D Horizontal Box-Ridge Top-Hat Filter)
        var yellowPaint = [Bool](repeating: false, count: total)
        var whitePaint = [Bool](repeating: false, count: total)
        if rgb.valid {
            let whiteMinGray = max(70.0 as Float, min(170.0 as Float, roadLMed * 0.92))
            for y in yDrivStart..<yDrivEnd {
                let row = y * dw
                // Prefix sum for O(1) 19-pixel horizontal blur
                var psum = [Float](repeating: 0, count: dw + 1)
                for x in 0..<dw { psum[x + 1] = psum[x] + gray[row + x] }
                for x in 0..<dw {
                    let idx = row + x
                    guard onGround[idx] else { continue }
                    let xl = max(0, x - 9)
                    let xr = min(dw - 1, x + 9)
                    let blurH = (psum[xr + 1] - psum[xl]) / Float(xr - xl + 1)
                    let ridge = gray[idx] - blurH
                    let h = hue[idx], s = sat[idx], v = val[idx]
                    if h >= 14.0 && h <= 34.0 && s >= 52.0 && v >= 90.0 && ridge > 4.0 {
                        yellowPaint[idx] = true
                    } else if s <= 46.0 && v >= 125.0 && ridge > 14.0 && gray[idx] > whiteMinGray {
                        whitePaint[idx] = true
                    }
                }
            }
        }

        // 3d. Scan 12 horizontal bands y = 0.49 .. 0.87 (realistic wide GTA 6 third-person lane perspective)
        let ysNorm = Self.ysNorm
        let egoCx = 0.5 * (prevEgoBox.0 + prevEgoBox.2)
        // Expanded perspective half-width prior (~30% screen width at 1s lookahead y=0.56, ~68% at y=0.87 framing ego tires)
        let hwPrior = ysNorm.map { 0.074 + 0.68 * max(0.0, $0 - yHorizon) }

        // Far vanishing anchor from drivable pixels in y=0.49..0.56
        var farDrivXs: [Double] = []
        let fvY0 = Int(Double(dh) * 0.49), fvY1 = Int(Double(dh) * 0.56)
        let fvX0 = Int(Double(dw) * 0.22), fvX1 = Int(Double(dw) * 0.78)
        for y in fvY0..<fvY1 {
            let row = y * dw
            for x in fvX0..<fvX1 where drivU8[row + x] != 0 {
                farDrivXs.append(Double(x) / Double(dw))
            }
        }
        let vpX = (farDrivXs.count >= 15) ? max(0.36, min(0.64, medianDouble(farDrivXs))) : 0.50

        var rawLX = [Double](repeating: 0, count: 12)
        var rawRX = [Double](repeating: 0, count: 12)
        var wL = [Double](repeating: 0.45, count: 12)
        var wR = [Double](repeating: 0.45, count: 12)
        var lVotes: [String: Int] = ["YELLOW": 0, "WHITE": 0, "CURB": 0, "PRIOR": 0]
        var rVotes: [String: Int] = ["WHITE": 0, "CURB": 0, "PRIOR": 0]
        var roadCovHits = 0

        for idx in 0..<12 {
            let yn = ysNorm[idx]
            let r = min(dh - 2, max(1, Int(yn * Double(dh))))
            let br0 = max(0, r - 1), br1 = min(dh, r + 2)
            let tY = max(0.0, min(1.0, (yn - 0.50) / 0.31))
            var seedX = (1.0 - tY) * vpX + tY * egoCx
            if let pl = prevLeftX, let pr = prevRightX, pl.count == 12, pr.count == 12 {
                let prevC = 0.5 * (pl[idx] + pr[idx])
                seedX = 0.55 * seedX + 0.45 * prevC
            }
            let sc = Int(max(Double(dw) * 0.25, min(Double(dw) * 0.75, seedX * Double(dw))))
            let hw = hwPrior[idx]

            var drivRow = [Bool](repeating: false, count: dw)
            var yelRow = [Bool](repeating: false, count: dw)
            var whtRow = [Bool](repeating: false, count: dw)
            var obsRow = [Bool](repeating: false, count: dw)
            for rr in br0..<br1 {
                let base = rr * dw
                for c in 0..<dw {
                    let k = base + c
                    if drivU8[k] != 0 { drivRow[c] = true }
                    if yellowPaint[k] { yelRow[c] = true }
                    if whitePaint[k] { whtRow[c] = true }
                    if obsMask[k] || hudMask[k] { obsRow[c] = true }
                }
            }

            let minDx = max(6, Int(hw * 0.56 * Double(dw)))
            let maxDx = max(minDx + 10, Int(hw * 1.90 * Double(dw)))

            // Scan LEFT: Yellow > White > Curb/Obstacle
            var lxFound: Double? = nil
            var lKind = "PRIOR"
            let leftLo = max(1, sc - maxDx)
            let leftHi = max(1, sc - minDx)
            if leftLo < leftHi {
                var bestYel = -1
                for c in leftLo..<leftHi where yelRow[c] { bestYel = c }
                if bestYel >= 0 {
                    lxFound = Double(bestYel) / Double(dw)
                    lKind = "YELLOW"
                } else {
                    var whtC: Int? = nil
                    var curbC: Int? = nil
                    var nonDriv = 0
                    var c = leftHi
                    while c > leftLo {
                        if obsRow[c] { curbC = c; break }
                        if whtRow[c] && whtC == nil { whtC = c }
                        if !drivRow[c] {
                            nonDriv += 1
                            if nonDriv >= 4 && curbC == nil { curbC = c + 3; break }
                        } else {
                            nonDriv = 0
                        }
                        c -= 1
                    }
                    if let wc = whtC, curbC == nil || wc >= curbC! {
                        lxFound = Double(wc) / Double(dw)
                        lKind = "WHITE"
                    } else if let cc = curbC {
                        lxFound = Double(cc) / Double(dw)
                        lKind = "CURB"
                    }
                }
            }

            // Scan RIGHT: White > Curb/Obstacle
            var rxFound: Double? = nil
            var rKind = "PRIOR"
            let rightLo = min(dw - 2, sc + minDx)
            let rightHi = min(dw - 2, sc + maxDx)
            if rightLo < rightHi {
                var whtC: Int? = nil
                var curbC: Int? = nil
                var nonDriv = 0
                for c in rightLo..<rightHi {
                    if obsRow[c] { curbC = c; break }
                    if whtRow[c] && whtC == nil { whtC = c }
                    if !drivRow[c] {
                        nonDriv += 1
                        if nonDriv >= 4 && curbC == nil { curbC = c - 3; break }
                    } else {
                        nonDriv = 0
                    }
                }
                if let wc = whtC, curbC == nil || wc <= curbC! {
                    rxFound = Double(wc) / Double(dw)
                    rKind = "WHITE"
                } else if let cc = curbC {
                    rxFound = Double(cc) / Double(dw)
                    rKind = "CURB"
                }
            }

            // Pair missing side with perspective width prior
            if let lx = lxFound, rxFound == nil {
                rxFound = min(0.95, lx + 2.0 * hw)
                rKind = "PRIOR"
            } else if let rx = rxFound, lxFound == nil {
                lxFound = max(0.05, rx - 2.0 * hw)
                lKind = "PRIOR"
            } else if lxFound == nil && rxFound == nil {
                lxFound = max(0.05, seedX - hw)
                rxFound = min(0.95, seedX + hw)
            }

            var lx = lxFound!
            var rx = rxFound!
            let curW = rx - lx
            if curW < 1.35 * hw {
                let mid = 0.5 * (lx + rx)
                lx = max(0.02, mid - 0.95 * hw)
                rx = min(0.98, mid + 0.95 * hw)
            } else if curW > 3.60 * hw {
                if lKind == "YELLOW" {
                    rx = min(0.98, lx + 2.55 * hw)
                } else {
                    let mid = 0.5 * (lx + rx)
                    lx = max(0.02, mid - 1.48 * hw)
                    rx = min(0.98, mid + 1.48 * hw)
                }
            }

            rawLX[idx] = lx
            rawRX[idx] = rx
            wL[idx] = (lKind == "YELLOW") ? 3.0 : (lKind == "WHITE" ? 2.4 : (lKind == "CURB" ? 1.6 : 0.45))
            wR[idx] = (rKind == "WHITE") ? 2.4 : (rKind == "CURB" ? 1.6 : 0.45)
            lVotes[lKind, default: 0] += 1
            rVotes[rKind, default: 0] += 1

            let c0 = max(0, Int(lx * Double(dw))), c1 = min(dw, Int(rx * Double(dw)))
            if c1 > c0 + 2 {
                var hits = 0
                let base = r * dw
                for c in c0..<c1 where drivRow[c] || egoMask[base + c] { hits += 1 }
                if Double(hits) / Double(c1 - c0) >= 0.45 { roadCovHits += 1 }
            }
        }

        // 3e. Weighted Linear + Gentle Quadratic Perspective Fit (76% linear / 24% quad)
        let linL = weightedPolyFit1(xs: ysNorm, ys: rawLX, ws: wL)
        let linR = weightedPolyFit1(xs: ysNorm, ys: rawRX, ws: wR)
        let quadL = weightedPolyFit2(xs: ysNorm, ys: rawLX, ws: wL)
        let quadR = weightedPolyFit2(xs: ysNorm, ys: rawRX, ws: wR)

        var fitLX = [Double](repeating: 0, count: 12)
        var fitRX = [Double](repeating: 0, count: 12)
        for i in 0..<12 {
            let y = ysNorm[i]
            fitLX[i] = 0.76 * (linL.0 * y + linL.1) + 0.24 * (quadL.0 * y * y + quadL.1 * y + quadL.2)
            fitRX[i] = 0.76 * (linR.0 * y + linR.1) + 0.24 * (quadR.0 * y * y + quadR.1 * y + quadR.2)
        }

        let rawMid = (0..<12).map { 0.5 * (fitLX[$0] + fitRX[$0]) }
        let ones = [Double](repeating: 1.0, count: 12)
        let midLin = weightedPolyFit1(xs: ysNorm, ys: rawMid, ws: ones)
        let midQuad = weightedPolyFit2(xs: ysNorm, ys: rawMid, ws: ones)
        let clampedHW = (0..<12).map { max(hwPrior[$0] * 0.78, min(hwPrior[$0] * 1.55, 0.5 * (fitRX[$0] - fitLX[$0]))) }
        let hwLin = weightedPolyFit1(xs: ysNorm, ys: clampedHW, ws: ones)

        var hwFit = [Double](repeating: 0, count: 12)
        for i in 0..<12 {
            let y = ysNorm[i]
            let midX = 0.70 * (midLin.0 * y + midLin.1) + 0.30 * (midQuad.0 * y * y + midQuad.1 * y + midQuad.2)
            let hw = max(hwPrior[i] * 0.80, min(hwPrior[i] * 1.50, hwLin.0 * y + hwLin.1))
            hwFit[i] = hw
            fitLX[i] = max(0.02, min(0.84, midX - hw))
            fitRX[i] = max(fitLX[i] + 0.08, min(0.98, midX + hw))
        }

        // Temporal EMA smoothing
        if let pl = prevLeftX, let pr = prevRightX, pl.count == 12, pr.count == 12 {
            let alpha = 0.36
            for i in 0..<12 {
                fitLX[i] = alpha * fitLX[i] + (1.0 - alpha) * pl[i]
                fitRX[i] = alpha * fitRX[i] + (1.0 - alpha) * pr[i]
            }
        }
        prevLeftX = fitLX
        prevRightX = fitRX

        let centerX = (0..<12).map { 0.5 * (fitLX[$0] + fitRX[$0]) }
        let leftType = lVotes.max { Double($0.value) * ($0.key != "PRIOR" ? 1.4 : 0.5) < Double($1.value) * ($1.key != "PRIOR" ? 1.4 : 0.5) }?.key ?? "PRIOR"
        let rightType = rVotes.max { Double($0.value) * ($0.key != "PRIOR" ? 1.4 : 0.5) < Double($1.value) * ($1.key != "PRIOR" ? 1.4 : 0.5) }?.key ?? "PRIOR"

        let laneAimX = interp1D(x: 0.56, xs: ysNorm, ys: centerX)
        let laneAimOffset = max(-1.0, min(1.0, (laneAimX - 0.50) * 2.4))
        let widthRatio = (0..<12).map { hwFit[$0] / max(0.02, hwPrior[$0]) }.reduce(0, +) / 12.0
        let laneWidthM = max(3.2, min(7.2, 4.2 * widthRatio))

        let paintScore = min(1.0, (Double(lVotes["YELLOW"] ?? 0) * 1.3 + Double(lVotes["WHITE"] ?? 0) + Double(rVotes["WHITE"] ?? 0) + 0.6 * Double((lVotes["CURB"] ?? 0) + (rVotes["CURB"] ?? 0))) / 14.0)
        let covScore = Double(roadCovHits) / 12.0
        var laneConf = max(0.15, min(0.98, 0.50 * paintScore + 0.50 * covScore))
        if isFlatWall { laneConf = min(laneConf, 0.42) }

        return FSDLaneCorridor(
            ysNorm: ysNorm,
            leftX: fitLX,
            rightX: fitRX,
            centerX: centerX,
            safePathX: centerX,
            leftType: leftType,
            rightType: rightType,
            laneAimX: laneAimX,
            laneAimOffset: laneAimOffset,
            laneWidthM: laneWidthM,
            laneConfidence: laneConf,
            yHorizon: yHorizon
        )
    }

    // MARK: - Step 4: Drop-in S0 Control Law

    private func computeS0DropIn(
        lane: FSDLaneCorridor,
        obstacles: inout [FSDDetectedObstacle],
        depth: [Float],
        isFlatWall: Bool
    ) -> (FSDS0DropIn, [Double]) {
        var minCorridorDist = 40.0
        var obsShiftRaw = 0.0
        var leftBlock = 0.0
        var centerBlock = 0.0
        var rightBlock = 0.0

        for i in 0..<obstacles.count {
            let obs = obstacles[i]
            let cx = obs.cx
            let yEval = max(lane.ysNorm.first ?? 0.50, min(lane.ysNorm.last ?? 0.81, obs.y2))
            let lxAt = interp1D(x: yEval, xs: lane.ysNorm, ys: lane.leftX)
            let rxAt = interp1D(x: yEval, xs: lane.ysNorm, ys: lane.rightX)
            let laneCAt = 0.5 * (lxAt + rxAt)
            let margin = 0.045
            let inCorr = (obs.x2 >= lxAt - margin && obs.x1 <= rxAt + margin) || (obs.source == "DEPTH_WALL")

            if inCorr != obs.inCorridor {
                obstacles[i] = FSDDetectedObstacle(
                    id: obs.id, source: obs.source, label: obs.label, confidence: obs.confidence,
                    x1: obs.x1, y1: obs.y1, x2: obs.x2, y2: obs.y2,
                    contour: obs.contour, distM: obs.distM, lateralM: obs.lateralM, widthM: obs.widthM,
                    threat: obs.threat, inCorridor: inCorr, ttcSeconds: obs.ttcSeconds
                )
            }

            let closeness = max(0.0, min(1.0, (22.0 - obs.distM) / 17.0))
            if obs.source == "DEPTH_WALL" {
                centerBlock = max(centerBlock, closeness)
                minCorridorDist = min(minCorridorDist, obs.distM)
                continue
            }

            if cx < 0.40 {
                leftBlock = max(leftBlock, closeness)
            } else if cx > 0.60 {
                rightBlock = max(rightBlock, closeness)
            } else {
                centerBlock = max(centerBlock, closeness)
            }

            if inCorr {
                minCorridorDist = min(minCorridorDist, obs.distM)
                if obs.distM < 22.0 {
                    let weight = pow(max(0.0, min(1.0, (22.0 - obs.distM) / 16.0)), 1.35)
                    let encroach = 1.0 - min(1.0, abs(cx - laneCAt) / max(0.08, (rxAt - lxAt) * 0.85))
                    let srcMult = (obs.source == "YOLO+DEPTH") ? 1.45 : 0.70
                    let pushDir = (cx >= laneCAt) ? -1.0 : 1.0
                    obsShiftRaw += pushDir * weight * (0.45 + 0.55 * encroach) * srcMult * 0.55
                }
            }
        }

        if isFlatWall {
            centerBlock = max(centerBlock, 0.88)
            minCorridorDist = min(minCorridorDist, 5.5)
        }

        let obsAvoidShift = max(-0.65, min(0.65, 0.55 * obsShiftRaw + 0.45 * prevObsShift))
        prevObsShift = obsAvoidShift

        // Corridor-aware openness [0.05..1.0] across y=0.34..0.58
        let dw = Self.gridW, dh = Self.gridH
        let by0 = Int(Double(dh) * 0.34), by1 = Int(Double(dh) * 0.58)
        func bandOpen(_ x0Frac: Double, _ x1Frac: Double) -> Double {
            let x0 = Int(Double(dw) * x0Frac), x1 = Int(Double(dw) * x1Frac)
            var vals: [Float] = []
            vals.reserveCapacity((by1 - by0) * (x1 - x0))
            for y in by0..<by1 {
                let row = y * dw
                for x in x0..<x1 { vals.append(depth[row + x]) }
            }
            return max(0.05, min(1.0, 1.0 - percentile(vals, p: 0.80)))
        }
        let dOpenL = bandOpen(0.12, 0.38)
        let dOpenC = bandOpen(0.38, 0.62)
        let dOpenR = bandOpen(0.62, 0.88)

        let leftOpen = max(0.05, min(1.0, min(dOpenL, 1.0 - 0.85 * leftBlock)))
        let centerOpen = max(0.05, min(1.0, min(dOpenC, 1.0 - 0.90 * centerBlock)))
        let rightOpen = max(0.05, min(1.0, min(dOpenR, 1.0 - 0.85 * rightBlock)))

        var frontBlockScore = max(0.0, min(1.0, (14.5 - minCorridorDist) / 10.5))
        if isFlatWall { frontBlockScore = max(frontBlockScore, 0.90) }
        let safeSpeedCap = max(0.10, min(1.0, (minCorridorDist - 4.0) / 14.0))
        let roadCenterOffset = max(-1.0, min(1.0, lane.laneAimOffset + obsAvoidShift))

        var rawSteer = max(-1.0, min(1.0, kpRoadOffset * roadCenterOffset + kpOpenBalance * (rightOpen - leftOpen)))
        if abs(rawSteer) < deadzone { rawSteer = 0.0 }
        let s0Steer = steerEMA * rawSteer + (1.0 - steerEMA) * prevS0Steer
        prevS0Steer = s0Steer

        let s0Brake: Double
        let s0Throttle: Double
        if frontBlockScore >= blockBrakeThresh {
            s0Brake = max(0.0, min(1.0, (frontBlockScore - blockBrakeThresh) * blockBrakeGain * 3.2 + 0.35))
            s0Throttle = 0.0
        } else {
            s0Brake = 0.0
            let turnScale = 1.0 - turnThrottleDrop * min(1.0, abs(s0Steer))
            s0Throttle = max(minCruiseThrottle * safeSpeedCap, min(1.0, baseThrottle * safeSpeedCap * turnScale))
        }

        // Smooth safe offset path bowing around encroaching hazards inside corridor
        let yTop = lane.ysNorm.first ?? 0.50
        let yBot = lane.ysNorm.last ?? 0.81
        let ySpan = max(1e-4, yBot - yTop)
        var safePathX = [Double](repeating: 0.5, count: lane.ysNorm.count)
        for i in 0..<lane.ysNorm.count {
            let tFar = max(0.0, min(1.0, (yBot - lane.ysNorm[i]) / ySpan))
            let bow = sin(tFar * Double.pi * 0.85) * obsAvoidShift * 0.14
            safePathX[i] = max(lane.leftX[i] + 0.015, min(lane.rightX[i] - 0.015, lane.centerX[i] + bow))
        }

        let s0 = FSDS0DropIn(
            laneAimOffset: lane.laneAimOffset,
            obsAvoidShift: obsAvoidShift,
            roadCenterOffset: roadCenterOffset,
            leftOpen: leftOpen,
            centerOpen: centerOpen,
            rightOpen: rightOpen,
            frontBlockScore: frontBlockScore,
            safeSpeedCap: safeSpeedCap,
            minCorridorDistM: minCorridorDist,
            s0Steer: s0Steer,
            s0Throttle: s0Throttle,
            s0Brake: s0Brake,
            isFlatWall: isFlatWall
        )
        return (s0, safePathX)
    }

    // MARK: - Math & Morphology Helpers (Zero-Dependency Pure Swift)

    private func interp1D(x: Double, xs: [Double], ys: [Double]) -> Double {
        guard !xs.isEmpty, xs.count == ys.count else { return 0.5 }
        if x <= xs[0] { return ys[0] }
        if x >= xs[xs.count - 1] { return ys[ys.count - 1] }
        for i in 0..<(xs.count - 1) {
            if x >= xs[i] && x <= xs[i + 1] {
                let t = (x - xs[i]) / max(1e-6, xs[i + 1] - xs[i])
                return ys[i] + t * (ys[i + 1] - ys[i])
            }
        }
        return ys[ys.count - 1]
    }

    private func weightedPolyFit1(xs: [Double], ys: [Double], ws: [Double]) -> (Double, Double) {
        var sw = 0.0, swx = 0.0, swy = 0.0, swxx = 0.0, swxy = 0.0
        for i in 0..<xs.count {
            let w = max(1e-4, ws[i])
            let x = xs[i], y = ys[i]
            sw += w; swx += w * x; swy += w * y
            swxx += w * x * x; swxy += w * x * y
        }
        let det = sw * swxx - swx * swx
        guard abs(det) > 1e-9 else { return (0.0, swy / max(1e-6, sw)) }
        let a = (sw * swxy - swx * swy) / det
        let b = (swxx * swy - swx * swxy) / det
        return (a, b)
    }

    private func weightedPolyFit2(xs: [Double], ys: [Double], ws: [Double]) -> (Double, Double, Double) {
        // Solve 3x3 normal equations [s4 s3 s2; s3 s2 s1; s2 s1 s0] * [a, b, c]^T = [sy2, sy1, sy0]^T
        var s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0
        var sy0 = 0.0, sy1 = 0.0, sy2 = 0.0
        for i in 0..<xs.count {
            let w = max(1e-4, ws[i])
            let x = xs[i], x2 = x * x, y = ys[i]
            s0 += w; s1 += w * x; s2 += w * x2; s3 += w * x2 * x; s4 += w * x2 * x2
            sy0 += w * y; sy1 += w * x * y; sy2 += w * x2 * y
        }
        var m = [
            [s4 + 1e-6, s3, s2, sy2],
            [s3, s2 + 1e-6, s1, sy1],
            [s2, s1, s0 + 1e-6, sy0]
        ]
        // Gaussian elimination with partial pivoting
        for col in 0..<3 {
            var piv = col
            for r in (col + 1)..<3 {
                if abs(m[r][col]) > abs(m[piv][col]) { piv = r }
            }
            if piv != col { m.swapAt(col, piv) }
            let d = m[col][col]
            if abs(d) < 1e-10 {
                let lin = weightedPolyFit1(xs: xs, ys: ys, ws: ws)
                return (0.0, lin.0, lin.1)
            }
            for k in col..<4 { m[col][k] /= d }
            for r in 0..<3 where r != col {
                let f = m[r][col]
                for k in col..<4 { m[r][k] -= f * m[col][k] }
            }
        }
        return (m[0][3], m[1][3], m[2][3])
    }

    /// Separable horizontal + vertical binary erosion/dilation (fast O(W*H) even for 5x7 kernels).
    private func morphErode(_ src: [UInt8], w: Int, h: Int, rx: Int, ry: Int) -> [UInt8] {
        var tmp = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let x0 = max(0, x - rx), x1 = min(w - 1, x + rx)
                var ok: UInt8 = 1
                for xx in x0...x1 { if src[row + xx] == 0 { ok = 0; break } }
                tmp[row + x] = ok
            }
        }
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let y0 = max(0, y - ry), y1 = min(h - 1, y + ry)
            for x in 0..<w {
                var ok: UInt8 = 1
                for yy in y0...y1 { if tmp[yy * w + x] == 0 { ok = 0; break } }
                out[y * w + x] = ok
            }
        }
        return out
    }

    private func morphDilate(_ src: [UInt8], w: Int, h: Int, rx: Int, ry: Int) -> [UInt8] {
        var tmp = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let x0 = max(0, x - rx), x1 = min(w - 1, x + rx)
                var hit: UInt8 = 0
                for xx in x0...x1 { if src[row + xx] != 0 { hit = 1; break } }
                tmp[row + x] = hit
            }
        }
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let y0 = max(0, y - ry), y1 = min(h - 1, y + ry)
            for x in 0..<w {
                var hit: UInt8 = 0
                for yy in y0...y1 { if tmp[yy * w + x] != 0 { hit = 1; break } }
                out[y * w + x] = hit
            }
        }
        return out
    }

    private func morphOpen(_ src: [UInt8], w: Int, h: Int, rx: Int, ry: Int) -> [UInt8] {
        morphDilate(morphErode(src, w: w, h: h, rx: rx, ry: ry), w: w, h: h, rx: rx, ry: ry)
    }

    private func morphClose(_ src: [UInt8], w: Int, h: Int, rx: Int, ry: Int) -> [UInt8] {
        morphErode(morphDilate(src, w: w, h: h, rx: rx, ry: ry), w: w, h: h, rx: rx, ry: ry)
    }
}
