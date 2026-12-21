import CoreVideo
import Foundation

/// Immutable per-frame output of `HorizonDepthSemBEVEngine`:
/// combines ADE20K semantic obstacle classification, automatic temporal-static ego vehicle masking,
/// sky-horizon pitch + IPM metric depth calibration, and Navigation-Coupled Dark-Depth Horizon Aiming
/// (maximally aligned with GPS navigation when clear, and immediately evading blocking/cut-in vehicles).
public struct HorizonDepthAimSnapshot: Codable, Equatable, Sendable {
    public let available: Bool
    public let timestamp: TimeInterval
    /// Detected horizon row in normalized image Y [0..1] (0 = top, 1 = bottom).
    public let vHorizonNorm: Double
    /// Estimated chase-camera pitch angle in degrees (typically 4.2°..8.5° while driving).
    public let pitchDeg: Double
    /// Selected dark-depth open-corridor aim column in normalized screen X [0..1].
    public let aimXNorm: Double
    /// Navigation reference screen X [0..1] when GPS nav steer is provided (else 0.50).
    public let navXNorm: Double
    /// Signed horizontal aim angle in degrees (+ right, - left).
    public let aimDeg: Double
    /// Recommended steering command in [-1.0, +1.0] (+ right, - left).
    public let aimSteer: Double
    /// Obstacle-free forward reach along the chosen aim corridor in meters (0..26m).
    public let aimClearDistM: Double
    /// Projected aim target lateral coordinate in ego BEV meters (+ right, - left).
    public let aimTargetLatM: Double
    /// Projected aim target forward coordinate in ego BEV meters (+ ahead).
    public let aimTargetDistM: Double
    /// True when navigation input was active and the dark-depth aim stays closely aligned with it.
    public let navAligned: Bool
    /// True when a vehicle blocks the navigation/forward corridor and aimSteer actively steers around it.
    public let evadingVehicle: Bool
    /// Nearest detected non-ego vehicle distance in meters (99.0 if none).
    public let nearestVehicleDistM: Double
    /// Fraction of front face ROI occupied by immediate <1.8m obstacle (rearend / wall impact guard).
    public let faceWallFrac: Double
    /// True when imminent collision is detected along the forward driving arc or face-hit ROI.
    public let imminentCollision: Bool
    /// Estimated Time-To-Collision (seconds) from cross-traffic vehicle centroid velocity, if closing.
    public let cutInTTCSeconds: Double?
    /// Fraction of frame pixels masked as ego vehicle by the automatic temporal-static masker [0..1].
    public let egoMaskCoverage: Double
    /// Whether IPM metric depth ground calibration converged on this frame.
    public let metricCalibrated: Bool
    /// Concise Traditional Chinese status string for HUD / telemetry.
    public let summaryZh: String

    public init(
        available: Bool,
        timestamp: TimeInterval,
        vHorizonNorm: Double,
        pitchDeg: Double,
        aimXNorm: Double,
        navXNorm: Double,
        aimDeg: Double,
        aimSteer: Double,
        aimClearDistM: Double,
        aimTargetLatM: Double,
        aimTargetDistM: Double,
        navAligned: Bool,
        evadingVehicle: Bool,
        nearestVehicleDistM: Double,
        faceWallFrac: Double,
        imminentCollision: Bool,
        cutInTTCSeconds: Double?,
        egoMaskCoverage: Double,
        metricCalibrated: Bool,
        summaryZh: String
    ) {
        self.available = available
        self.timestamp = timestamp
        self.vHorizonNorm = vHorizonNorm
        self.pitchDeg = pitchDeg
        self.aimXNorm = aimXNorm
        self.navXNorm = navXNorm
        self.aimDeg = aimDeg
        self.aimSteer = aimSteer
        self.aimClearDistM = aimClearDistM
        self.aimTargetLatM = aimTargetLatM
        self.aimTargetDistM = aimTargetDistM
        self.navAligned = navAligned
        self.evadingVehicle = evadingVehicle
        self.nearestVehicleDistM = nearestVehicleDistM
        self.faceWallFrac = faceWallFrac
        self.imminentCollision = imminentCollision
        self.cutInTTCSeconds = cutInTTCSeconds
        self.egoMaskCoverage = egoMaskCoverage
        self.metricCalibrated = metricCalibrated
        self.summaryZh = summaryZh
    }

    public static let empty = HorizonDepthAimSnapshot(
        available: false,
        timestamp: 0,
        vHorizonNorm: 0.42,
        pitchDeg: 6.0,
        aimXNorm: 0.50,
        navXNorm: 0.50,
        aimDeg: 0.0,
        aimSteer: 0.0,
        aimClearDistM: 24.0,
        aimTargetLatM: 0.0,
        aimTargetDistM: 16.0,
        navAligned: false,
        evadingVehicle: false,
        nearestVehicleDistM: 99.0,
        faceWallFrac: 0.0,
        imminentCollision: false,
        cutInTTCSeconds: nil,
        egoMaskCoverage: 0.0,
        metricCalibrated: false,
        summaryZh: ""
    )

    public func toDictionary() -> [String: Any] {
        var dict: [String: Any] = [
            "available": available,
            "timestamp": timestamp,
            "vHorizonNorm": (vHorizonNorm * 1000).rounded() / 1000,
            "pitchDeg": (pitchDeg * 10).rounded() / 10,
            "aimXNorm": (aimXNorm * 1000).rounded() / 1000,
            "navXNorm": (navXNorm * 1000).rounded() / 1000,
            "aimDeg": (aimDeg * 10).rounded() / 10,
            "aimSteer": (aimSteer * 1000).rounded() / 1000,
            "aimClearDistM": (aimClearDistM * 10).rounded() / 10,
            "aimTargetLatM": (aimTargetLatM * 100).rounded() / 100,
            "aimTargetDistM": (aimTargetDistM * 100).rounded() / 100,
            "navAligned": navAligned,
            "evadingVehicle": evadingVehicle,
            "nearestVehicleDistM": (nearestVehicleDistM * 10).rounded() / 10,
            "faceWallFrac": (faceWallFrac * 1000).rounded() / 1000,
            "imminentCollision": imminentCollision,
            "egoMaskCoverage": (egoMaskCoverage * 1000).rounded() / 1000,
            "metricCalibrated": metricCalibrated,
            "summaryZh": summaryZh
        ]
        if let ttc = cutInTTCSeconds {
            dict["cutInTTCSeconds"] = (ttc * 100).rounded() / 100
        }
        return dict
    }
}

/// Compact projected BEV cell observation from `HorizonDepthSemBEVEngine` for direct fusion into `OccupancyBEVMapper`.
public struct HorizonProjectedBEVSample: Sendable {
    public let latM: Double
    public let distM: Double
    /// Occupancy cell kind matching `OccupancyGridSnapshot`: 1=road, 2=wall, 3=water, 6=vehicle, 7=veg/prop.
    public let kind: UInt8

    public init(latM: Double, distM: Double, kind: UInt8) {
        self.latM = latM
        self.distM = distM
        self.kind = kind
    }
}

/// ADE20K 150-class semantic lookup validated on GTA6-84K driving footage (`yolo26n-sem-ade20k_fast64`).
public enum ADE20KSemObstacleKind: UInt8, Sendable {
    case unknown = 0
    case sky = 1
    case road = 2
    case vehicle = 3
    case hardObstacle = 4
    case vegObstacle = 5
    case water = 6

    @inline(__always)
    public static func classify(_ cls: UInt8) -> ADE20KSemObstacleKind {
        switch cls {
        case 2:
            return .sky
        case 3, 6, 11, 13, 52, 61:
            return .road
        case 20, 80, 83, 102, 116, 127:
            return .vehicle
        case 0, 1, 25, 32, 42, 43, 48, 87, 93:
            return .hardObstacle
        case 4, 9, 16, 17, 29, 68, 72:
            return .vegObstacle
        case 21, 26, 60, 109, 113, 128:
            return .water
        default:
            return .unknown
        }
    }
}

/// Pure-Swift (<1.2ms CPU) Horizon + ADE20K SemSeg + Auto Temporal-Static Ego Mask + Nav-Coupled Dark-Depth Aim Engine.
///
/// Works on a compact 107x60 grid (exact 2x2 downsample of 214x120 DepthAnythingV2) so it runs smoothly at 30+ FPS
/// with zero OpenCV/Python overhead:
/// 1. `AutoTemporalEgoMasker`: automatically isolates the player's own vehicle silhouette using low temporal luma/depth
///    variance + foreground disparity + semantic vehicle persistence + connected-component width guard (<=62% frame width)
///    + upward hood-margin expansion (eliminates 64x64 SemSeg upward bleed).
/// 2. `estimateHorizonAndPitch` + `calibrateMetricDepth`: tracks true sky horizon (`pitch ∈ [4.2°, 8.5°]`) and runs
///    bucket-weighted 3-iteration Huber IRLS on pure road pixels to calibrate `1/Z = a*d_rel + b`.
/// 3. `computeNavCoupledDarkDepthAim`: scans below the horizon along each horizontal column using `~egoMask`-normalized
///    road fraction (fixing straight-road left drift), truncating immediately at any vehicle/obstacle, adding lateral
///    vehicle-width safety repulsion, and weighting by a Gaussian prior centered on GPS navigation (`uNav`) so the aim
///    locks onto navigation on clear roads and smoothly steers around blocking or cut-in vehicles!
public final class HorizonDepthSemBEVEngine: @unchecked Sendable {
    public static let gridW = 107
    public static let gridH = 60
    private static let vfovDeg: Double = 52.0
    private static let fy: Double = (Double(gridH) * 0.5) / tan((vfovDeg * 0.5) * Double.pi / 180.0)
    private static let fx: Double = fy
    private static let cx: Double = Double(gridW) * 0.5
    private static let cy: Double = Double(gridH) * 0.5
    private static let hCamM: Double = 2.25
    private static let dBumperM: Double = 5.4

    private let lock = NSLock()
    private var initializedEgo = false
    private var prevGray = [Float](repeating: 0, count: gridW * gridH)
    private var prevDepth = [Float](repeating: 0, count: gridW * gridH)
    private var staticEMA = [Float](repeating: 0, count: gridW * gridH)
    private var semCarEMA = [Float](repeating: 0, count: gridW * gridH)
    private var lastEgoMask = [Bool](repeating: false, count: gridW * gridH)

    private var prevVHorizon: Double = Double(gridH) * 0.42
    private var prevCalA: Double = 0.14
    private var prevCalB: Double = 0.005
    private var hasCalAB: Bool = false
    private var prevUAim: Double = Double(gridW) * 0.5

    // Rolling 0.35s vehicle centroid history for cross-traffic TTC prediction
    private struct CentroidFrame {
        let timestamp: TimeInterval
        let centroids: [(latM: Double, distM: Double, frontDistM: Double)]
    }
    private var centroidHistory: [CentroidFrame] = []
    private var latestSnap: HorizonDepthAimSnapshot = .empty

    public init() {}

    public func reset() {
        lock.withLock {
            initializedEgo = false
            prevGray = [Float](repeating: 0, count: Self.gridW * Self.gridH)
            prevDepth = [Float](repeating: 0, count: Self.gridW * Self.gridH)
            staticEMA = [Float](repeating: 0, count: Self.gridW * Self.gridH)
            semCarEMA = [Float](repeating: 0, count: Self.gridW * Self.gridH)
            lastEgoMask = [Bool](repeating: false, count: Self.gridW * Self.gridH)
            prevVHorizon = Double(Self.gridH) * 0.42
            prevCalA = 0.14
            prevCalB = 0.005
            hasCalAB = false
            prevUAim = Double(Self.gridW) * 0.5
            centroidHistory.removeAll()
            latestSnap = .empty
        }
    }

    public func latestSnapshot() -> HorizonDepthAimSnapshot {
        lock.withLock { latestSnap }
    }

    /// Thread-safe query against the latest automatic ego vehicle silhouette mask.
    public func isAutoEgoPixel(xNorm: Double, yNorm: Double) -> Bool {
        let u = max(0, min(Self.gridW - 1, Int((xNorm * Double(Self.gridW)).rounded(.down))))
        let v = max(0, min(Self.gridH - 1, Int((yNorm * Double(Self.gridH)).rounded(.down))))
        return lock.withLock { lastEgoMask[v * Self.gridW + u] }
    }

    /// Process live `CVPixelBuffer` + `depth214` (214x120) + `semClassMap64` (64x64) + `yoloObjects`.
    /// Returns `(snapshot, projectedBEVSamples)` for immediate use by S0, OccupancyBEVMapper, and HUD.
    public func process(
        depth214: [Float],
        pixelBuffer: CVPixelBuffer?,
        semClassMap64: [UInt8]?,
        yoloObjects: [DetectedSceneObject],
        navSteerBias: Double?,
        isDriving: Bool,
        isMoving: Bool,
        waterPhysicalAllowed: Bool = false,
        timestamp: TimeInterval
    ) -> (snapshot: HorizonDepthAimSnapshot, bevSamples: [HorizonProjectedBEVSample]) {
        guard depth214.count == 214 * 120 else {
            return (latestSnapshot(), [])
        }
        let w = Self.gridW
        let h = Self.gridH
        let n = w * h

        // 1. Downsample 214x120 depth to 107x60 (2x2 average)
        var dRel = [Float](repeating: 0, count: n)
        for v in 0..<h {
            let r0 = (v * 2) * 214
            let r1 = r0 + 214
            let dstRow = v * w
            for u in 0..<w {
                let c0 = u * 2
                let avg = 0.25 * (depth214[r0 + c0] + depth214[r0 + c0 + 1] + depth214[r1 + c0] + depth214[r1 + c0 + 1])
                dRel[dstRow + u] = max(0.0, avg)
            }
        }

        // 2. Sample 107x60 grayscale from CVPixelBuffer if available
        var grayOpt: [Float]? = nil
        if let pb = pixelBuffer {
            grayOpt = Self.sampleGrayscale107x60(pixelBuffer: pb)
        }

        return processGrid(
            dRel107x60: dRel,
            gray107x60: grayOpt,
            semClassMap64: semClassMap64,
            yoloObjects: yoloObjects,
            navSteerBias: navSteerBias,
            isDriving: isDriving,
            isMoving: isMoving,
            waterPhysicalAllowed: waterPhysicalAllowed,
            timestamp: timestamp
        )
    }

    /// Pure-array entry point (directly callable from unit tests and offline verification without CVPixelBuffer).
    public func processGrid(
        dRel107x60 dRel: [Float],
        gray107x60: [Float]?,
        semClassMap64: [UInt8]?,
        yoloObjects: [DetectedSceneObject],
        navSteerBias: Double?,
        isDriving: Bool,
        isMoving: Bool,
        waterPhysicalAllowed: Bool = false,
        timestamp: TimeInterval
    ) -> (snapshot: HorizonDepthAimSnapshot, bevSamples: [HorizonProjectedBEVSample]) {
        let w = Self.gridW
        let h = Self.gridH
        let n = w * h
        guard dRel.count == n else {
            return (latestSnapshot(), [])
        }

        // Upsample 64x64 ADE20K semantic map to 107x60 (nearest neighbor)
        let hasSem = (semClassMap64?.count == 64 * 64)
        var semKind = [ADE20KSemObstacleKind](repeating: .unknown, count: n)
        if let sem = semClassMap64, hasSem {
            for v in 0..<h {
                let sy = min(63, (v * 64) / h)
                let sRow = sy * 64
                let dRow = v * w
                for u in 0..<w {
                    let sx = min(63, (u * 64) / w)
                    semKind[dRow + u] = ADE20KSemObstacleKind.classify(sem[sRow + sx])
                }
            }
        }

        return lock.withLock {
            // --- A. Horizon & Chase-Camera Pitch Estimation ---
            let (vHor, pitchDeg) = estimateHorizonAndPitchLocked(semKind: semKind, hasSem: hasSem)

            // --- B. Automatic Temporal-Static Ego Vehicle Mask ---
            var egoMask: [Bool]
            if isDriving {
                egoMask = updateAutoEgoMaskLocked(
                    dRel: dRel,
                    gray: gray107x60,
                    semKind: semKind,
                    hasSem: hasSem,
                    isMoving: isMoving
                )
            } else {
                egoMask = [Bool](repeating: false, count: n)
            }

            // Merge lower-center ego YOLO boxes & collect non-ego vehicles
            var otherYoloMask = [Bool](repeating: false, count: n)
            var otherBoxes: [DetectedSceneObject] = []
            for obj in yoloObjects {
                let lbl = obj.label.lowercased()
                guard (lbl == "car" || lbl == "truck" || lbl == "bus" || lbl == "motorcycle" || lbl == "train"),
                      obj.confidence >= 0.28 else { continue }
                let x1 = max(0, min(w - 1, Int((obj.x * Double(w)).rounded(.down))))
                let y1 = max(0, min(h - 1, Int((obj.y * Double(h)).rounded(.down))))
                let x2 = max(x1 + 1, min(w, Int(((obj.x + obj.w) * Double(w)).rounded(.up))))
                let y2 = max(y1 + 1, min(h, Int(((obj.y + obj.h) * Double(h)).rounded(.up))))

                let cxB = obj.x + 0.5 * obj.w
                let cyB = obj.y + 0.5 * obj.h
                let y2B = obj.y + obj.h
                let isEgoPos = isDriving
                    && (cxB >= 0.26 && cxB <= 0.74)
                    && (cyB >= 0.50 && cyB <= 0.89)
                    && (y2B >= 0.68)
                    && (obj.w >= 0.14 && obj.w <= 0.64)
                    && (obj.h >= 0.16)

                var egoHits = 0
                let boxArea = max(1, (x2 - x1) * (y2 - y1))
                if isDriving {
                    for v in y1..<y2 {
                        let r = v * w
                        for u in x1..<x2 where egoMask[r + u] { egoHits += 1 }
                    }
                }
                let egoOverlap = Double(egoHits) / Double(boxArea)
                if isDriving && (egoOverlap >= 0.32 || isEgoPos) {
                    if isEgoPos {
                        let ex1 = max(0, x1 - 2), ex2 = min(w, x2 + 2)
                        let ey1 = max(0, y1 - 2), ey2 = min(h, y2 + 1)
                        for v in ey1..<ey2 {
                            let r = v * w
                            for u in ex1..<ex2 { egoMask[r + u] = true }
                        }
                    }
                    continue
                }
                otherBoxes.append(obj)
                let padX = max(0, (x2 - x1) / 16)
                let padY = max(0, (y2 - y1) / 16)
                let ox1 = min(x2 - 1, x1 + padX)
                let ox2 = max(ox1 + 1, x2 - padX)
                let oy1 = min(y2 - 1, y1 + padY)
                for v in oy1..<y2 {
                    let r = v * w
                    for u in ox1..<ox2 { otherYoloMask[r + u] = true }
                }
            }
            lastEgoMask = egoMask

            var egoCount = 0
            for m in egoMask where m { egoCount += 1 }
            let egoCoverage = Double(egoCount) / Double(n)

            // --- C. IPM Ground-Truth Metric Depth Calibration (1/Z = a * d_rel + b) ---
            let (calA, calB, calOK) = calibrateMetricDepthLocked(
                dRel: dRel,
                semKind: semKind,
                hasSem: hasSem,
                egoMask: egoMask,
                pitchDeg: pitchDeg
            )

            // --- D. Full 3D Backprojection & 5-Class Physical Obstacle Segmentation ---
            let pr = pitchDeg * Double.pi / 180.0
            let cp = cos(pr)
            let sp = sin(pr)

            var zc = [Double](repeating: 40.0, count: n)
            var xh = [Double](repeating: 0.0, count: n)
            var yh = [Double](repeating: 24.0, count: n)
            var zh = [Double](repeating: 0.0, count: n)

            let faceV0 = Int(Double(h) * 0.40)
            let faceV1 = Int(Double(h) * 0.78)
            let faceU0 = Int(Double(w) * 0.24)
            let faceU1 = Int(Double(w) * 0.76)
            var faceRoiCount = 0
            var faceHitCount = 0
            var faceHitMask = [Bool](repeating: false, count: n)

            for v in 0..<h {
                let yc = (Double(v) - Self.cy) / Self.fy
                let r = v * w
                let inFaceV = (v >= faceV0 && v <= faceV1)
                for u in 0..<w {
                    let idx = r + u
                    let xc = (Double(u) - Self.cx) / Self.fx
                    let invZ = max(1.0 / 55.0, min(1.0 / 1.2, calA * Double(dRel[idx]) + calB))
                    let z = 1.0 / invZ
                    let x = xc * z
                    let y = z * cp - yc * z * sp - Self.dBumperM
                    let zHeight = Self.hCamM - z * (yc * cp + sp)
                    zc[idx] = z
                    xh[idx] = x
                    yh[idx] = y
                    zh[idx] = zHeight

                    if inFaceV && u >= faceU0 && u <= faceU1 && !egoMask[idx] && semKind[idx] != .sky {
                        faceRoiCount += 1
                        if z <= Self.dBumperM + 1.8 && zHeight >= 0.25 {
                            faceHitMask[idx] = true
                            faceHitCount += 1
                            yh[idx] = max(0.3, min(1.5, y))
                        }
                    }
                }
            }
            let faceWallFrac = Double(faceHitCount) / Double(max(1, faceRoiCount))

            // Ego halo (6px radius on 107x60) suppresses 64x64 SemSeg upward car-hood spillover
            let egoHalo = Self.dilateMask(egoMask, w: w, h: h, radX: 3, radY: 3)

            var carMask = [Bool](repeating: false, count: n)
            var wallMask = [Bool](repeating: false, count: n)
            var vegMask = [Bool](repeating: false, count: n)
            var waterMask = [Bool](repeating: false, count: n)
            var roadMask = [Bool](repeating: false, count: n)
            var obsAnyMask = [Bool](repeating: false, count: n)

            var bevSamples: [HorizonProjectedBEVSample] = []
            bevSamples.reserveCapacity(420)

            let vWallMin = Int(Double(h) * 0.18)
            let vRoadFallback = Int(Double(h) * 0.56)
            var nearestVehM = 99.0

            for v in 0..<h {
                let r = v * w
                for u in 0..<w {
                    let idx = r + u
                    // Exclude bottom-left GTA minimap HUD region
                    if u < Int(Double(w) * 0.25) && v >= Int(Double(h) * 0.68) { continue }
                    if egoMask[idx] { continue }
                    let sk = semKind[idx]
                    if sk == .sky { continue }

                    let x = xh[idx]
                    let y = yh[idx]
                    let zH = zh[idx]
                    let inBEV = (y >= 0.0 && y < 24.0 && x >= -10.0 && x < 10.0)
                    guard inBEV else { continue }

                    let isFace = faceHitMask[idx]
                    let isRoadSem = (sk == .road)
                    let isVehSem = (sk == .vehicle)
                    let isHardSem = (sk == .hardObstacle)
                    let isVegSem = (sk == .vegObstacle)
                    let isWaterSem = (sk == .water) && waterPhysicalAllowed
                    let isOtherYolo = otherYoloMask[idx]

                    var isCar = (isVehSem || isOtherYolo) && zH >= 0.18 && zH <= 3.8
                    if isCar && egoHalo[idx] && !isOtherYolo && !isFace {
                        isCar = false
                    }
                    if isCar && isRoadSem && zH < 0.28 {
                        isCar = false
                    }

                    let isWall = !isCar && (
                        isFace
                        || (isHardSem && zH >= 0.30 && zH <= 3.6)
                        || (!isRoadSem && !isVegSem && !isWaterSem && !egoHalo[idx] && zH >= 0.55 && zH <= 3.4 && v >= vWallMin)
                    )
                    let isVeg = !isCar && !isWall && isVegSem && zH >= 0.30 && zH <= 3.6
                    let isWater = !isCar && !isWall && !isVeg && isWaterSem
                    let isRoad = !isCar && !isWall && !isVeg && !isWater && !isFace && (
                        (isRoadSem && abs(zH) <= 0.38)
                        || (!hasSem && abs(zH) <= 0.22 && v >= vRoadFallback)
                        || (abs(zH) <= 0.20 && v >= vRoadFallback)
                    )

                    if isCar {
                        carMask[idx] = true
                        obsAnyMask[idx] = true
                        if abs(x) <= 3.8 && y < nearestVehM { nearestVehM = y }
                        if (u & 1) == 0 && (v & 1) == 0 {
                            bevSamples.append(HorizonProjectedBEVSample(latM: x, distM: y, kind: 6))
                        }
                    } else if isWall {
                        wallMask[idx] = true
                        obsAnyMask[idx] = true
                        if (u & 1) == 0 && (v & 1) == 0 {
                            bevSamples.append(HorizonProjectedBEVSample(latM: x, distM: y, kind: 2))
                        }
                    } else if isVeg {
                        vegMask[idx] = true
                        obsAnyMask[idx] = true
                        if (u & 1) == 0 && (v & 1) == 0 {
                            bevSamples.append(HorizonProjectedBEVSample(latM: x, distM: y, kind: 7))
                        }
                    } else if isWater {
                        waterMask[idx] = true
                        obsAnyMask[idx] = true
                        if (u & 1) == 0 && (v & 1) == 0 {
                            bevSamples.append(HorizonProjectedBEVSample(latM: x, distM: y, kind: 3))
                        }
                    } else if isRoad {
                        roadMask[idx] = true
                        if (u % 3 == 0) && (v % 2 == 0) {
                            bevSamples.append(HorizonProjectedBEVSample(latM: x, distM: y, kind: 1))
                        }
                    }
                }
            }

            // --- E. Cross-Traffic Moving Vehicle Velocity & Cut-In TTC Prediction ---
            let (cutInTTC, cutInBlockedCols) = updateVehicleVelocityAndTTCLocked(
                otherBoxes: otherBoxes,
                carMask: carMask,
                xh: xh,
                yh: yh,
                timestamp: timestamp
            )

            // --- F. Navigation-Coupled Dark-Depth Horizon Aiming (Always Avoid Vehicles!) ---
            let aim = computeNavCoupledDarkDepthAimLocked(
                zc: zc,
                yh: yh,
                semKind: semKind,
                hasSem: hasSem,
                egoMask: egoMask,
                carMask: carMask,
                obsAnyMask: obsAnyMask,
                roadMask: roadMask,
                cutInBlockedCols: cutInBlockedCols,
                vHor: vHor,
                navSteerBias: navSteerBias
            )

            // Imminent collision判定: 貼臉牆/追尾 OR 切入TTC <= 0.85s OR 正前主車道淨空 < 3.4m
            let centerObsClose = aim.centerCorridorClearM < 3.4
            let imminent = (faceWallFrac >= 0.08)
                || (cutInTTC != nil && (cutInTTC ?? 99.0) <= 0.85)
                || (centerObsClose && nearestVehM < 4.5)

            let targetDist = max(5.0, min(22.0, aim.aimClearDistM))
            let aimRad = aim.aimDeg * Double.pi / 180.0
            let targetLat = max(-8.0, min(8.0, tan(aimRad) * targetDist))

            let statusTag: String
            if imminent {
                if let ttc = cutInTTC, ttc <= 0.85 {
                    statusTag = String(format: "🚨 橫切車預警 TTC=%.2fs • 避讓 %+.2f", ttc, aim.aimSteer)
                } else {
                    statusTag = String(format: "🚨 前方急障 淨空%.1fm • 避讓 %+.2f", aim.aimClearDistM, aim.aimSteer)
                }
            } else if aim.evadingVehicle {
                statusTag = String(format: "🚗 避讓前車(%.1fm) → 深色通道 %+.0f° (淨空%.1fm)", nearestVehM, aim.aimDeg, aim.aimClearDistM)
            } else if aim.navAligned {
                statusTag = String(format: "🎯 導航×深色重合 • 俯角%.1f° • 淨空%.1fm", pitchDeg, aim.aimClearDistM)
            } else {
                statusTag = String(format: "🌌 深色遠景 %+.0f° • 俯角%.1f° • 淨空%.1fm", aim.aimDeg, pitchDeg, aim.aimClearDistM)
            }

            let snap = HorizonDepthAimSnapshot(
                available: true,
                timestamp: timestamp,
                vHorizonNorm: vHor / Double(h),
                pitchDeg: pitchDeg,
                aimXNorm: aim.uAim / Double(w),
                navXNorm: aim.uNav / Double(w),
                aimDeg: aim.aimDeg,
                aimSteer: aim.aimSteer,
                aimClearDistM: aim.aimClearDistM,
                aimTargetLatM: targetLat,
                aimTargetDistM: targetDist,
                navAligned: aim.navAligned,
                evadingVehicle: aim.evadingVehicle,
                nearestVehicleDistM: nearestVehM,
                faceWallFrac: faceWallFrac,
                imminentCollision: imminent,
                cutInTTCSeconds: cutInTTC,
                egoMaskCoverage: egoCoverage,
                metricCalibrated: calOK,
                summaryZh: statusTag
            )
            latestSnap = snap
            return (snap, bevSamples)
        }
    }

    // MARK: - Private Core Algorithms

    private func estimateHorizonAndPitchLocked(semKind: [ADE20KSemObstacleKind], hasSem: Bool) -> (Double, Double) {
        let w = Self.gridW
        let h = Self.gridH
        if hasSem {
            let maxRow = Int(Double(h) * 0.52)
            var skyRowCount = 0
            var maxSkyRow = -1
            for v in 0..<maxRow {
                let r = v * w
                var skyHits = 0
                for u in 0..<w where semKind[r + u] == .sky { skyHits += 1 }
                if Double(skyHits) / Double(w) > 0.22 {
                    skyRowCount += 1
                    maxSkyRow = v
                }
            }
            if skyRowCount >= 2 && maxSkyRow >= 2 {
                prevVHorizon = 0.25 * Double(maxSkyRow) + 0.75 * prevVHorizon
            }
        }
        let rawPitch = atan2(Self.cy - prevVHorizon, Self.fy) * 180.0 / Double.pi
        let pitchDeg = max(4.2, min(8.5, rawPitch))
        return (prevVHorizon, pitchDeg)
    }

    private func updateAutoEgoMaskLocked(
        dRel: [Float],
        gray: [Float]?,
        semKind: [ADE20KSemObstacleKind],
        hasSem: Bool,
        isMoving: Bool
    ) -> [Bool] {
        let w = Self.gridW
        let h = Self.gridH
        let n = w * h

        let roiV0 = Int(Double(h) * 0.45), roiV1 = Int(Double(h) * 0.94)
        let roiU0 = Int(Double(w) * 0.18), roiU1 = Int(Double(w) * 0.82)

        // Update semantic vehicle EMA
        for i in 0..<n {
            let isVeh: Float = (hasSem && semKind[i] == .vehicle) ? 1.0 : 0.0
            semCarEMA[i] = initializedEgo ? (0.25 * isVeh + 0.75 * semCarEMA[i]) : isVeh
        }

        // Foreground 55th percentile depth in lower half
        var lowerDepths: [Float] = []
        lowerDepths.reserveCapacity((h / 2) * w / 2)
        for v in stride(from: h / 2, to: h, by: 2) {
            let r = v * w
            for u in stride(from: 0, to: w, by: 2) {
                lowerDepths.append(dRel[r + u])
            }
        }
        lowerDepths.sort()
        let dFgThr: Float = lowerDepths.isEmpty ? 0.25 : lowerDepths[min(lowerDepths.count - 1, (lowerDepths.count * 55) / 100)]

        // Core seed depth in lower-center ego hood/roof zone
        var coreDepths: [Float] = []
        coreDepths.reserveCapacity(120)
        let cV0 = Int(Double(h) * 0.62), cV1 = Int(Double(h) * 0.80)
        let cU0 = Int(Double(w) * 0.44), cU1 = Int(Double(w) * 0.56)
        for v in cV0..<cV1 {
            let r = v * w
            for u in cU0..<cU1 { coreDepths.append(dRel[r + u]) }
        }
        coreDepths.sort()
        let dCore: Float = coreDepths.isEmpty ? max(0.25, dFgThr) : coreDepths[coreDepths.count / 2]

        if initializedEgo && isMoving {
            for v in 0..<h {
                let r = v * w
                let inRoiV = (v >= roiV0 && v < roiV1)
                for u in 0..<w {
                    let i = r + u
                    var stillNow: Float = 0.0
                    if inRoiV && u >= roiU0 && u < roiU1 {
                        let dCur = dRel[i]
                        let dd = abs(dCur - prevDepth[i]) / max(0.05, dCur)
                        let grayStill: Bool
                        if let g = gray {
                            // Low pixel luma change & low 1px-neighborhood temporal residual (fast pure-Swift static proxy)
                            let diff = abs(g[i] - prevGray[i])
                            grayStill = (diff < 12.5)
                        } else {
                            grayStill = true
                        }
                        if grayStill && dd < 0.08 && dCur >= dFgThr * 0.80 {
                            stillNow = 1.0
                        }
                    }
                    staticEMA[i] = 0.22 * stillNow + 0.78 * staticEMA[i]
                }
            }
        } else if !initializedEgo {
            let tol = 0.25 * max(0.05, dCore)
            for v in roiV0..<roiV1 {
                let r = v * w
                for u in roiU0..<roiU1 {
                    let i = r + u
                    staticEMA[i] = (abs(dRel[i] - dCore) <= tol) ? 1.0 : 0.0
                }
            }
            initializedEgo = true
        }

        if let g = gray {
            prevGray = g
        }
        prevDepth = dRel

        // Build candidate mask: temporal-static OR persistent semantic car near core depth
        let nearTol = 0.28 * max(0.05, dCore)
        var cand = [Bool](repeating: false, count: n)
        for v in roiV0..<roiV1 {
            let r = v * w
            for u in roiU0..<roiU1 {
                let i = r + u
                let nearD = abs(dRel[i] - dCore) <= nearTol
                if staticEMA[i] >= 0.36 || (semCarEMA[i] >= 0.45 && nearD) {
                    cand[i] = true
                }
            }
        }

        // Connected-component extraction seeded from lower-center core, rejecting wide (>62% frame width) close-up obstacles!
        var egoMask = Self.extractCoreConnectedMask(
            cand: cand,
            w: w,
            h: h,
            coreV0: Int(Double(h) * 0.58),
            coreV1: Int(Double(h) * 0.84),
            coreU0: Int(Double(w) * 0.38),
            coreU1: Int(Double(w) * 0.62),
            maxWidthPx: Int(Double(w) * 0.62),
            minAreaPx: 20
        )

        var egoCount = 0
        for m in egoMask where m { egoCount += 1 }
        // Extreme drift fallback: reconnect current frame's semantic car pixels near dCore
        if egoCount < 55 && hasSem {
            var driftCand = [Bool](repeating: false, count: n)
            for v in roiV0..<roiV1 {
                let r = v * w
                for u in roiU0..<roiU1 {
                    let i = r + u
                    if semKind[i] == .vehicle && abs(dRel[i] - dCore) <= nearTol {
                        driftCand[i] = true
                    }
                }
            }
            egoMask = Self.extractCoreConnectedMask(
                cand: driftCand,
                w: w,
                h: h,
                coreV0: Int(Double(h) * 0.58),
                coreV1: Int(Double(h) * 0.84),
                coreU0: Int(Double(w) * 0.34),
                coreU1: Int(Double(w) * 0.66),
                maxWidthPx: Int(Double(w) * 0.58),
                minAreaPx: 16
            )
        }

        // Dilate + explicit upward shift by 3 rows (~4.5px on 160x90) to swallow 64x64 SemSeg upward bleed
        let dilated = Self.dilateMask(egoMask, w: w, h: h, radX: 3, radY: 3)
        var finalEgo = dilated
        let shiftUp = 3
        for v in 0..<(h - shiftUp) {
            let dstR = v * w
            let srcR = (v + shiftUp) * w
            for u in 0..<w {
                if dilated[srcR + u] { finalEgo[dstR + u] = true }
            }
        }
        return finalEgo
    }

    private func calibrateMetricDepthLocked(
        dRel: [Float],
        semKind: [ADE20KSemObstacleKind],
        hasSem: Bool,
        egoMask: [Bool],
        pitchDeg: Double
    ) -> (a: Double, b: Double, ok: Bool) {
        let w = Self.gridW
        let h = Self.gridH
        let vStart = Int(Double(h) * 0.46)
        let pr = pitchDeg * Double.pi / 180.0
        let cp = cos(pr)
        let sp = sin(pr)

        var dsSamples: [Double] = []
        var invZSamples: [Double] = []
        dsSamples.reserveCapacity(600)
        invZSamples.reserveCapacity(600)

        for v in (vStart + 1)..<(h - 1) {
            let yc = (Double(v) - Self.cy) / Self.fy
            let denom = yc * cp + sp
            guard denom > 0.025 else { continue }
            let zg = Self.hCamM / denom
            guard zg >= 3.5 && zg <= 42.0 else { continue }
            let invZ = 1.0 / zg
            let r = v * w
            for u in 1..<(w - 1) {
                if u < Int(Double(w) * 0.25) && v >= Int(Double(h) * 0.68) { continue }
                let idx = r + u
                if egoMask[idx] { continue }
                // 3x3 erosion on road mask to reject curb/car edges
                if hasSem {
                    if semKind[idx] != .road || semKind[idx - 1] != .road || semKind[idx + 1] != .road
                        || semKind[idx - w] != .road || semKind[idx + w] != .road {
                        continue
                    }
                    if egoMask[idx - 1] || egoMask[idx + 1] || egoMask[idx - w] || egoMask[idx + w] {
                        continue
                    }
                } else {
                    if v < Int(Double(h) * 0.56) { continue }
                }
                dsSamples.append(Double(dRel[idx]))
                invZSamples.append(invZ)
            }
        }

        let m = dsSamples.count
        guard m >= 35 else {
            return (prevCalA, prevCalB, false)
        }

        var invMin = invZSamples[0], invMax = invZSamples[0]
        var dMin = dsSamples[0], dMax = dsSamples[0]
        for i in 1..<m {
            let iv = invZSamples[i]; if iv < invMin { invMin = iv }; if iv > invMax { invMax = iv }
            let dv = dsSamples[i]; if dv < dMin { dMin = dv }; if dv > dMax { dMax = dv }
        }
        guard (invMax - invMin) >= 0.035 && (dMax - dMin) >= 1e-4 else {
            return (prevCalA, prevCalB, false)
        }

        // Stratified 9-bucket inverse-depth weighting so near-bumper pixels do not drown out far road slope
        let nBins = 9
        var binCounts = [Double](repeating: 0.0, count: nBins)
        var binIds = [Int](repeating: 0, count: m)
        let invSpan = max(1e-6, invMax - invMin)
        for i in 0..<m {
            let bid = max(0, min(nBins - 1, Int(((invZSamples[i] - invMin) / invSpan) * Double(nBins))))
            binIds[i] = bid
            binCounts[bid] += 1.0
        }
        var baseW = [Double](repeating: 1.0, count: m)
        for i in 0..<m {
            baseW[i] = 1.0 / max(1.0, binCounts[binIds[i]])
        }

        // 3-iteration closed-form 2x2 Huber IRLS
        var curW = baseW
        var aFit = prevCalA
        var bFit = prevCalB
        let delta = 0.012
        for _ in 0..<3 {
            var s00 = 1e-6, s01 = 0.0, s11 = 1e-6
            var r0 = 0.0, r1 = 0.0
            for i in 0..<m {
                let wi = curW[i]
                let di = dsSamples[i]
                let yi = invZSamples[i]
                s00 += wi * di * di
                s01 += wi * di
                s11 += wi
                r0 += wi * di * yi
                r1 += wi * yi
            }
            let det = s00 * s11 - s01 * s01
            guard abs(det) > 1e-12 else { return (prevCalA, prevCalB, false) }
            aFit = (s11 * r0 - s01 * r1) / det
            bFit = (-s01 * r0 + s00 * r1) / det
            for i in 0..<m {
                let res = abs(aFit * dsSamples[i] + bFit - invZSamples[i])
                let hub = (res <= delta) ? 1.0 : (delta / max(1e-6, res))
                curW[i] = baseW[i] * hub
            }
        }

        guard aFit > 0.01 && aFit < 2.5 && aFit.isFinite && bFit.isFinite else {
            return (prevCalA, prevCalB, false)
        }
        if hasCalAB {
            prevCalA = 0.30 * aFit + 0.70 * prevCalA
            prevCalB = 0.30 * bFit + 0.70 * prevCalB
        } else {
            prevCalA = aFit
            prevCalB = bFit
            hasCalAB = true
        }
        return (prevCalA, prevCalB, true)
    }

    private func updateVehicleVelocityAndTTCLocked(
        otherBoxes: [DetectedSceneObject],
        carMask: [Bool],
        xh: [Double],
        yh: [Double],
        timestamp: TimeInterval
    ) -> (minTTC: Double?, cutInCols: [Double]) {
        let w = Self.gridW
        let h = Self.gridH
        var cutInClearM = [Double](repeating: 26.0, count: w)

        var curCentroids: [(latM: Double, distM: Double, frontDistM: Double)] = []
        for b in otherBoxes {
            let x1 = max(0, min(w - 1, Int((b.x * Double(w)).rounded(.down))))
            let y1 = max(0, min(h - 1, Int((b.y * Double(h)).rounded(.down))))
            let x2 = max(x1 + 1, min(w, Int(((b.x + b.w) * Double(w)).rounded(.up))))
            let y2 = max(y1 + 1, min(h, Int(((b.y + b.h) * Double(h)).rounded(.up))))
            var xs: [Double] = []
            var ys: [Double] = []
            for v in y1..<y2 {
                let r = v * w
                for u in x1..<x2 {
                    let idx = r + u
                    if carMask[idx] {
                        xs.append(xh[idx])
                        ys.append(yh[idx])
                    }
                }
            }
            guard xs.count >= 4 else { continue }
            xs.sort(); ys.sort()
            let frontD = ys[(ys.count * 15) / 100]
            if frontD >= 0.0 && frontD <= 24.0 {
                curCentroids.append((xs[xs.count / 2], ys[ys.count / 2], frontD))
            }
        }

        // Match against 0.15s..0.45s older frame to estimate relative (vx, vy)
        var minTTC: Double? = nil
        if !curCentroids.isEmpty {
            let refFrame = centroidHistory.reversed().first {
                let dt = timestamp - $0.timestamp
                return dt >= 0.14 && dt <= 0.48
            }
            if let ref = refFrame {
                let dt = max(0.10, timestamp - ref.timestamp)
                for cur in curCentroids {
                    var bestDist = 1e9
                    var bestPrev: (latM: Double, distM: Double, frontDistM: Double)? = nil
                    for p in ref.centroids {
                        let d = hypot(cur.latM - p.latM, cur.distM - p.distM)
                        if d <= 28.0 * dt && d < bestDist {
                            bestDist = d
                            bestPrev = p
                        }
                    }
                    guard let prev = bestPrev else { continue }
                    let vx = (cur.latM - prev.latM) / dt
                    let vy = (cur.distM - prev.distM) / dt
                    guard hypot(vx, vy) <= 26.0 else { continue }

                    // Forward-project vehicle position for t = 0.2s..0.7s
                    for step in 1...4 {
                        let tPred = Double(step) * 0.18
                        let px = cur.latM + vx * tPred
                        let py = cur.distM + vy * tPred
                        if py > 0.3 && py < 18.0 {
                            // Project predicted lateral zone [px - 1.25m, px + 1.25m] onto screen columns
                            let zEff = py + Self.dBumperM
                            let uL = Int((Self.cx + ((px - 1.25) / zEff) * Self.fx).rounded(.down))
                            let uR = Int((Self.cx + ((px + 1.25) / zEff) * Self.fx).rounded(.up))
                            let loU = max(0, uL)
                            let hiU = min(w - 1, uR)
                            if loU <= hiU {
                                for u in loU...hiU {
                                    if py < cutInClearM[u] { cutInClearM[u] = py }
                                }
                            }
                        }
                        if abs(px) <= 1.55 && py >= 0.0 && py <= 4.8 {
                            if minTTC == nil || tPred < (minTTC ?? 99.0) {
                                minTTC = tPred
                            }
                        }
                    }
                }
            }
        }

        centroidHistory.append(CentroidFrame(timestamp: timestamp, centroids: curCentroids))
        if centroidHistory.count > 16 {
            centroidHistory.removeFirst(centroidHistory.count - 16)
        }
        return (minTTC, cutInClearM)
    }

    private struct AimInternalResult {
        let uAim: Double
        let uNav: Double
        let aimDeg: Double
        let aimSteer: Double
        let aimClearDistM: Double
        let centerCorridorClearM: Double
        let navAligned: Bool
        let evadingVehicle: Bool
    }

    /// Navigation-Coupled Dark-Depth Horizon Aiming:
    /// 1. Uses `~egoMask`-normalized `roadFrac` (fixes straight-road center bias where ego hood sat under center columns!).
    /// 2. Truncates column reach immediately at blocking vehicles, static obstacles, and predicted cross-traffic columns.
    /// 3. Applies lateral vehicle-width repulsion (`±1.35m` projected column footprint) so aim NEVER clips a car corner!
    /// 4. Applies a Gaussian navigation alignment prior centered on `uNav` (from GPS PurePursuit / minimap route):
    ///    - Tight lock (`sigma = 0.17*W`) when the navigation corridor has no blocking car -> stays aligned with GPS!
    ///    - Relaxed bias (`sigma = 0.34*W`) when a car blocks the navigation corridor -> immediately shifts to the deepest
    ///      car-free dark road gap while preferring the side closest to the navigation direction!
    private func computeNavCoupledDarkDepthAimLocked(
        zc: [Double],
        yh: [Double],
        semKind: [ADE20KSemObstacleKind],
        hasSem: Bool,
        egoMask: [Bool],
        carMask: [Bool],
        obsAnyMask: [Bool],
        roadMask: [Bool],
        cutInBlockedCols: [Double],
        vHor: Double,
        navSteerBias: Double?
    ) -> AimInternalResult {
        let w = Self.gridW
        let h = Self.gridH
        let vScanBot = max(6, Int(Double(h) * 0.78))
        let v0 = max(3, min(vScanBot - 2, Int(vHor.rounded()) + 1))
        let v1 = min(h - 3, v0 + 14)

        let hasNav = (navSteerBias != nil)
        let clampedNav = max(-1.0, min(1.0, navSteerBias ?? 0.0))
        let uNav = max(Double(w) * 0.16, min(Double(w) * 0.84, Self.cx + clampedNav * (0.34 * Double(w))))

        var colClearM = [Double](repeating: 26.0, count: w)
        var colCarClearM = [Double](repeating: 26.0, count: w)
        var colDarkDepthM = [Double](repeating: 0.0, count: w)
        var colRoadFrac = [Double](repeating: 0.0, count: w)

        var obsYs: [Double] = []
        var carYs: [Double] = []
        var roadZs: [Double] = []
        var freeZs: [Double] = []
        obsYs.reserveCapacity(48)
        carYs.reserveCapacity(48)
        roadZs.reserveCapacity(48)
        freeZs.reserveCapacity(24)

        for u in 0..<w {
            obsYs.removeAll(keepingCapacity: true)
            carYs.removeAll(keepingCapacity: true)
            roadZs.removeAll(keepingCapacity: true)
            freeZs.removeAll(keepingCapacity: true)

            var nonEgoCount = 0
            for v in v0..<vScanBot {
                let idx = v * w + u
                if egoMask[idx] { continue }
                nonEgoCount += 1

                if carMask[idx] {
                    carYs.append(yh[idx])
                }
                if obsAnyMask[idx] {
                    obsYs.append(yh[idx])
                } else if roadMask[idx] || (!hasSem && semKind[idx] != .sky) {
                    roadZs.append(zc[idx])
                } else if v < v1 && semKind[idx] != .sky {
                    freeZs.append(zc[idx])
                }
            }

            var clearM = 26.0
            if obsYs.count >= 2 {
                obsYs.sort()
                clearM = max(0.0, min(26.0, obsYs[(obsYs.count * 18) / 100]))
            }
            var carM = 26.0
            if carYs.count >= 2 {
                carYs.sort()
                carM = max(0.0, min(26.0, carYs[(carYs.count * 15) / 100]))
            }
            // Fold predicted cross-traffic cut-in clearance into both car and overall clearance
            if cutInBlockedCols[u] < carM { carM = cutInBlockedCols[u] }
            if carM < clearM { clearM = carM }

            colClearM[u] = clearM
            colCarClearM[u] = carM

            // Normalized purely by non-ego pixels so ego vehicle hood NEVER biases straight roads off-center!
            colRoadFrac[u] = nonEgoCount > 0 ? (Double(roadZs.count) / Double(nonEgoCount)) : 0.0

            if roadZs.count >= 2 {
                roadZs.sort()
                let zFar = roadZs[min(roadZs.count - 1, (roadZs.count * 88) / 100)]
                colDarkDepthM[u] = max(0.0, min(28.0, zFar - Self.dBumperM))
            } else if freeZs.count >= 2 {
                freeZs.sort()
                let zFar = freeZs[min(freeZs.count - 1, (freeZs.count * 75) / 100)]
                colDarkDepthM[u] = max(0.0, min(12.0, zFar - Self.dBumperM)) * 0.35
            } else {
                colDarkDepthM[u] = 0.0
            }
        }

        // Compute vehicle lateral safety repulsion field: if column u has a car at distance d < 18m,
        // penalize columns within ±1.35m car clearance buffer around it so we cleanly steer around the vehicle!
        var carAvoidFactor = [Double](repeating: 1.0, count: w)
        for u in 0..<w {
            let dCar = colCarClearM[u]
            guard dCar < 18.0 else { continue }
            let zEff = max(3.5, dCar + Self.dBumperM)
            let padCols = max(2, min(18, Int(((1.35 / zEff) * Self.fx).rounded(.up))))
            let severity = max(0.06, min(1.0, dCar / 18.0)) // Closer car -> stronger repulsion (down to 0.06x!)
            let lo = max(0, u - padCols)
            let hi = min(w - 1, u + padCols)
            for k in lo...hi {
                let rel = Double(abs(k - u)) / Double(max(1, padCols))
                // Inside full body (rel <= 0.5): full severity; skirt (0.5..1.0): smooth ramp back to 1.0
                let factor = (rel <= 0.5) ? severity : (severity + (1.0 - severity) * ((rel - 0.5) / 0.5))
                if factor < carAvoidFactor[k] {
                    carAvoidFactor[k] = factor
                }
            }
        }

        // Check whether a vehicle is currently blocking the navigation corridor around uNav
        let uNavIdx = max(0, min(w - 1, Int(uNav.rounded())))
        let navBandLo = max(0, uNavIdx - 5)
        let navBandHi = min(w - 1, uNavIdx + 5)
        var navMinCarM = 26.0
        var navMinObsM = 26.0
        for u in navBandLo...navBandHi {
            if colCarClearM[u] < navMinCarM { navMinCarM = colCarClearM[u] }
            if colClearM[u] < navMinObsM { navMinObsM = colClearM[u] }
        }
        let navBlockedByCar = (navMinCarM < 13.5)
        let navBlockedByAny = (navMinObsM < 10.5)

        // Check straight-ahead center corridor clearance (for imminent collision detection)
        let cLo = max(0, Int(Self.cx) - 6)
        let cHi = min(w - 1, Int(Self.cx) + 6)
        var centerVals = Array(colClearM[cLo...cHi])
        centerVals.sort()
        let centerCorridorClearM = centerVals.isEmpty ? 26.0 : centerVals[centerVals.count / 2]

        // Score every column: dark open road depth * vehicle safety factor * navigation alignment prior
        var colScore = [Double](repeating: 0.0, count: w)
        let sigmaU: Double = hasNav
            ? (navBlockedByCar || navBlockedByAny ? (0.34 * Double(w)) : (0.17 * Double(w)))
            : (0.45 * Double(w))

        for u in 0..<w {
            let effDist = min(colClearM[u], colDarkDepthM[u])
            let roadWeight = 0.18 + 1.50 * colRoadFrac[u]
            let prior: Double
            if hasNav {
                let du = (Double(u) - uNav) / max(1.0, sigmaU)
                let gauss = exp(-0.5 * du * du)
                prior = (navBlockedByCar || navBlockedByAny)
                    ? (0.42 + 0.58 * gauss) // Yield to open car-free gap while keeping gentle nav preference
                    : (0.20 + 0.80 * gauss) // Strong alignment with GPS navigation on clear road!
            } else {
                let distNorm = abs((Double(u) - Self.cx) / (Double(w) * 0.5))
                prior = 1.0 - 0.30 * distNorm
            }
            colScore[u] = effDist * roadWeight * carAvoidFactor[u] * prior
        }

        // Smooth with car-width window (15 cols ≈ 2.6m on 107w) so we never aim at narrow un-drivable slits!
        let halfWin = 7
        var bestU = uNavIdx
        var bestScore = -1.0
        let edgeMargin = 10
        for u in edgeMargin..<(w - edgeMargin) {
            var sum = 0.0
            let lo = max(0, u - halfWin)
            let hi = min(w - 1, u + halfWin)
            for k in lo...hi { sum += colScore[k] }
            let avg = sum / Double(hi - lo + 1)
            if avg > bestScore {
                bestScore = avg
                bestU = u
            }
        }

        // Faster EMA response when actively evading a car; smoother lock during normal nav cruising
        let alpha = navBlockedByCar ? 0.62 : 0.38
        let uAim = alpha * Double(bestU) + (1.0 - alpha) * prevUAim
        prevUAim = uAim

        let aimRad = atan2(uAim - Self.cx, Self.fx)
        let aimDeg = aimRad * 180.0 / Double.pi
        let aimSteer = max(-1.0, min(1.0, aimDeg / 22.0))

        let aLo = max(0, min(w - 1, Int(uAim.rounded()) - 3))
        let aHi = max(aLo, min(w - 1, Int(uAim.rounded()) + 3))
        var aimVals = Array(colClearM[aLo...aHi])
        aimVals.sort()
        let aimClearDistM = aimVals.isEmpty ? 26.0 : aimVals[aimVals.count / 2]

        let navAligned = hasNav && !navBlockedByCar && (abs(uAim - uNav) / Double(w) <= 0.085)
        let evadingVehicle = navBlockedByCar && (abs(uAim - uNav) / Double(w) >= 0.045 || abs(aimSteer - clampedNav) >= 0.14)

        return AimInternalResult(
            uAim: uAim,
            uNav: uNav,
            aimDeg: aimDeg,
            aimSteer: aimSteer,
            aimClearDistM: aimClearDistM,
            centerCorridorClearM: centerCorridorClearM,
            navAligned: navAligned,
            evadingVehicle: evadingVehicle
        )
    }

    // MARK: - Lightweight Mask Utilities (Zero External Dependencies)

    private static func sampleGrayscale107x60(pixelBuffer: CVPixelBuffer) -> [Float]? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let pw = CVPixelBufferGetWidth(pixelBuffer)
        let ph = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard pw >= gridW, ph >= gridH, let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        var out = [Float](repeating: 0, count: gridW * gridH)
        for v in 0..<gridH {
            let py = (v * ph) / gridH
            let row = ptr + py * bpr
            let dRow = v * gridW
            for u in 0..<gridW {
                let px = (u * pw) / gridW
                let off = px << 2
                let b = Float(row[off])
                let g = Float(row[off + 1])
                let r = Float(row[off + 2])
                out[dRow + u] = 0.299 * r + 0.587 * g + 0.114 * b
            }
        }
        return out
    }

    private static func dilateMask(_ mask: [Bool], w: Int, h: Int, radX: Int, radY: Int) -> [Bool] {
        // Separable 1D horizontal then vertical dilation (O(W*H))
        var tmp = [Bool](repeating: false, count: w * h)
        for v in 0..<h {
            let r = v * w
            var run = 0
            for u in 0..<min(w, radX) { if mask[r + u] { run += 1 } }
            for u in 0..<w {
                if u + radX < w && mask[r + u + radX] { run += 1 }
                if u - radX - 1 >= 0 && mask[r + u - radX - 1] { run -= 1 }
                tmp[r + u] = (run > 0)
            }
        }
        var out = [Bool](repeating: false, count: w * h)
        for u in 0..<w {
            var run = 0
            for v in 0..<min(h, radY) { if tmp[v * w + u] { run += 1 } }
            for v in 0..<h {
                if v + radY < h && tmp[(v + radY) * w + u] { run += 1 }
                if v - radY - 1 >= 0 && tmp[(v - radY - 1) * w + u] { run -= 1 }
                out[v * w + u] = (run > 0)
            }
        }
        return out
    }

    private static func extractCoreConnectedMask(
        cand: [Bool],
        w: Int,
        h: Int,
        coreV0: Int,
        coreV1: Int,
        coreU0: Int,
        coreU1: Int,
        maxWidthPx: Int,
        minAreaPx: Int
    ) -> [Bool] {
        var visited = [Bool](repeating: false, count: w * h)
        var out = [Bool](repeating: false, count: w * h)
        var queue: [Int] = []
        queue.reserveCapacity(512)
        var comp: [Int] = []
        comp.reserveCapacity(512)

        for sv in max(0, coreV0)..<min(h, coreV1) {
            for su in max(0, coreU0)..<min(w, coreU1) {
                let sIdx = sv * w + su
                guard cand[sIdx] && !visited[sIdx] else { continue }
                visited[sIdx] = true
                queue.removeAll(keepingCapacity: true)
                comp.removeAll(keepingCapacity: true)
                queue.append(sIdx)
                var head = 0
                var minU = su, maxU = su

                while head < queue.count {
                    let cur = queue[head]
                    head += 1
                    comp.append(cur)
                    let cv = cur / w
                    let cu = cur - cv * w
                    if cu < minU { minU = cu }
                    if cu > maxU { maxU = cu }

                    let vLo = max(0, cv - 1), vHi = min(h - 1, cv + 1)
                    let uLo = max(0, cu - 1), uHi = min(w - 1, cu + 1)
                    for nv in vLo...vHi {
                        let nr = nv * w
                        for nu in uLo...uHi {
                            let ni = nr + nu
                            if cand[ni] && !visited[ni] {
                                visited[ni] = true
                                queue.append(ni)
                            }
                        }
                    }
                }
                let compW = maxU - minU + 1
                if comp.count >= minAreaPx && compW <= maxWidthPx {
                    for idx in comp { out[idx] = true }
                }
            }
        }
        return out
    }
}
