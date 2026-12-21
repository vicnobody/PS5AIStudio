import CoreVideo
import Foundation

/// Structured world-locked BEV footprint fitted from 25cm occupancy clusters via PCA OBB + vehicle dimension priors.
/// Gives crisp CAD-like building/wall outlines and true-scale vehicle boxes (`4.4x1.9m`, `5.2x2.1m`, etc.) that stay rock-solid across 360° turns!
public struct BEVFootprintObject: Codable, Equatable, Sendable {
    public let id: Int
    public let category: String         // "BUILDING" | "WALL" | "CAR" | "VAN" | "TRUCK" | "MOTO"
    public let centerLatM: Double       // Ego-relative lateral center (+ right, - left)
    public let centerDistM: Double      // Ego-relative forward center (+ ahead, - behind)
    public let widthM: Double           // Minor axis physical width in meters
    public let lengthM: Double          // Major axis physical length in meters
    public let yawDeg: Double           // Major-axis orientation in ego BEV degrees (0° = pointing straight ahead +dist, +90° = pointing right +lat)
    public let cellCount: Int
    public let confidence: Double
    public let isLocked: Bool
    public let worldX: Double           // World-anchored X (meters relative to rolling world origin)
    public let worldY: Double           // World-anchored Y (meters relative to rolling world origin)

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "category": category,
            "centerLatM": (centerLatM * 100).rounded() / 100,
            "centerDistM": (centerDistM * 100).rounded() / 100,
            "widthM": (widthM * 100).rounded() / 100,
            "lengthM": (lengthM * 100).rounded() / 100,
            "yawDeg": (yawDeg * 10).rounded() / 10,
            "cellCount": cellCount,
            "confidence": (confidence * 100).rounded() / 100,
            "isLocked": isLocked,
            "worldX": (worldX * 100).rounded() / 100,
            "worldY": (worldY * 100).rounded() / 100
        ]
    }
}

/// Compact bird's-eye occupancy grid snapshot broadcast to App 60 FPS BEV Canvas & Web 8767 `/api/fsd_hud`.
/// Cell kinds encoded in `cells` (row-major `gridSize x gridSize`, row 0 = +maxRangeM ahead, col 0 = -maxRangeM left):
/// - `0`: unknown
/// - `1`: free road / sidewalk / walkable ground
/// - `2`: static solid obstacle (wall / building / pillar — fine-grained per-pixel DepthAnythingV2 distance!)
/// - `3`: verified physical water / sea / river / lake hazard
/// - `4`: climbable stairs / stairway / steps (passable!)
/// - `5`: remembered unclimbable RED wall (physically blocked when pushing forward — must detour!)
/// - `6`: vehicle fine-grained per-column depth cells (cars / trucks / buses / bikes)
/// - `7`: destructible roadside obstacle fine-grained depth cells (fences / barriers / poles / signs / trees)
/// - `8`: pedestrian / police fine-grained depth cells
public struct OccupancyGridSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let gridSize: Int            // Downsampled render grid (48x48)
    public let cellSizeM: Double        // Meters per render cell (0.25m walking / 0.50m driving)
    public let cells: [UInt8]           // gridSize * gridSize cell codes (0..8)
    public let voValid: Bool            // Heading-up Minimap VO / Horizon Visual Yaw lock status
    public let voConfidence: Double     // Masked NCC correlation [0..1]
    public let voSpeedMps: Double       // Real measured forward speed from minimap skeleton (m/s)
    public let voYawRateDegPerSec: Double
    public let isPhysicallyBlocked: Bool
    public let redWallCount: Int
    public let waterCellCount: Int
    public let stairsCellCount: Int
    public let stairsAhead: Bool
    public let detourActive: Bool
    public let detourSteerX: Double     // -1.0 (detour left) .. +1.0 (detour right)
    public let detourPath: [[Double]]   // [[latM, distM], ...] planned avoidance curve
    public let detourReasonZh: String
    // Short-Term Goal Loop path on 25cm grid (routes through BLANK cells, strictly avoids RED walls, even to off-screen remembered cars!)
    public let shortTermGoalActive: Bool
    public let shortTermGoalLabel: String
    public let shortTermGoalLatM: Double
    public let shortTermGoalDistM: Double
    public let shortTermGoalSteerX: Double
    public let shortTermGoalPath: [[Double]]
    // BEV v3/v4: Structured world-locked vehicle & building OBB footprints + true world-frame stability telemetry!
    public let objects: [BEVFootprintObject]
    public let egoYawDeg: Double
    public let worldFlipRate: Double    // Fraction of active world cells that flipped occupied<->free this frame
    public let worldOscRate: Double     // True world-frame 3-frame A->B->A high-frequency oscillation rate!
    public let worldOccupiedSparse: [[Int]] // Compact [gx, gy, kind] on the lossless 96x96 world grid for exact 360° loop-closure verification

    public init(
        timestamp: TimeInterval, gridSize: Int, cellSizeM: Double, cells: [UInt8],
        voValid: Bool, voConfidence: Double, voSpeedMps: Double, voYawRateDegPerSec: Double,
        isPhysicallyBlocked: Bool, redWallCount: Int, waterCellCount: Int, stairsCellCount: Int,
        stairsAhead: Bool, detourActive: Bool, detourSteerX: Double, detourPath: [[Double]], detourReasonZh: String,
        shortTermGoalActive: Bool, shortTermGoalLabel: String, shortTermGoalLatM: Double, shortTermGoalDistM: Double,
        shortTermGoalSteerX: Double, shortTermGoalPath: [[Double]],
        objects: [BEVFootprintObject] = [], egoYawDeg: Double = 0.0, worldFlipRate: Double = 0.0,
        worldOscRate: Double = 0.0, worldOccupiedSparse: [[Int]] = []
    ) {
        self.timestamp = timestamp; self.gridSize = gridSize; self.cellSizeM = cellSizeM; self.cells = cells
        self.voValid = voValid; self.voConfidence = voConfidence; self.voSpeedMps = voSpeedMps; self.voYawRateDegPerSec = voYawRateDegPerSec
        self.isPhysicallyBlocked = isPhysicallyBlocked; self.redWallCount = redWallCount; self.waterCellCount = waterCellCount; self.stairsCellCount = stairsCellCount
        self.stairsAhead = stairsAhead; self.detourActive = detourActive; self.detourSteerX = detourSteerX; self.detourPath = detourPath; self.detourReasonZh = detourReasonZh
        self.shortTermGoalActive = shortTermGoalActive; self.shortTermGoalLabel = shortTermGoalLabel; self.shortTermGoalLatM = shortTermGoalLatM; self.shortTermGoalDistM = shortTermGoalDistM
        self.shortTermGoalSteerX = shortTermGoalSteerX; self.shortTermGoalPath = shortTermGoalPath
        self.objects = objects; self.egoYawDeg = egoYawDeg; self.worldFlipRate = worldFlipRate
        self.worldOscRate = worldOscRate; self.worldOccupiedSparse = worldOccupiedSparse
    }

    public static let empty = OccupancyGridSnapshot(
        timestamp: 0, gridSize: 48, cellSizeM: 0.25, cells: [],
        voValid: false, voConfidence: 0, voSpeedMps: 0, voYawRateDegPerSec: 0,
        isPhysicallyBlocked: false, redWallCount: 0, waterCellCount: 0, stairsCellCount: 0,
        stairsAhead: false, detourActive: false, detourSteerX: 0, detourPath: [], detourReasonZh: "",
        shortTermGoalActive: false, shortTermGoalLabel: "", shortTermGoalLatM: 0, shortTermGoalDistM: 0,
        shortTermGoalSteerX: 0, shortTermGoalPath: [],
        objects: [], egoYawDeg: 0.0, worldFlipRate: 0.0, worldOscRate: 0.0, worldOccupiedSparse: []
    )

    public func toDictionary() -> [String: Any] {
        // Run-length encode sparse non-zero cells as [idx, kind] pairs for tiny <1KB Web JSON payload
        var sparse: [[Int]] = []
        sparse.reserveCapacity(120)
        for i in 0..<cells.count {
            let k = cells[i]
            if k != 0 {
                sparse.append([i, Int(k)])
            }
        }
        return [
            "timestamp": timestamp,
            "gridSize": gridSize,
            "cellSizeM": cellSizeM,
            "sparseCells": sparse,
            "voValid": voValid,
            "voConfidence": (voConfidence * 100).rounded() / 100,
            "voSpeedMps": (voSpeedMps * 10).rounded() / 10,
            "voYawRateDegPerSec": (voYawRateDegPerSec * 10).rounded() / 10,
            "isPhysicallyBlocked": isPhysicallyBlocked,
            "redWallCount": redWallCount,
            "waterCellCount": waterCellCount,
            "stairsCellCount": stairsCellCount,
            "stairsAhead": stairsAhead,
            "detourActive": detourActive,
            "detourSteerX": (detourSteerX * 100).rounded() / 100,
            "detourPath": detourPath.map { [($0[0] * 10).rounded() / 10, ($0[1] * 10).rounded() / 10] },
            "detourReasonZh": detourReasonZh,
            "shortTermGoalActive": shortTermGoalActive,
            "shortTermGoalLabel": shortTermGoalLabel,
            "shortTermGoalLatM": (shortTermGoalLatM * 10).rounded() / 10,
            "shortTermGoalDistM": (shortTermGoalDistM * 10).rounded() / 10,
            "shortTermGoalSteerX": (shortTermGoalSteerX * 100).rounded() / 100,
            "shortTermGoalPath": shortTermGoalPath.map { [($0[0] * 10).rounded() / 10, ($0[1] * 10).rounded() / 10] },
            "objects": objects.map { $0.toDictionary() },
            "egoYawDeg": (egoYawDeg * 10).rounded() / 10,
            "worldFlipRate": (worldFlipRate * 1000).rounded() / 1000,
            "worldOscRate": (worldOscRate * 1000).rounded() / 1000
        ]
    }
}

/// Native Swift (<1.5ms CPU) GTA 6 Heading-Up Minimap Visual Odometry + Rolling 60m×60m Log-Odds Occupancy Grid:
/// 1. Extracts bottom-left minimap static road skeleton (low-saturation asphalt UNION GPS route, excluding player arrow & police flashes).
/// 2. Registers consecutive Heading-Up minimap skeletons via masked multi-angle NCC -> real speed (m/s) & Δyaw (fixes BEV accel jumps!).
/// 3. Projects DepthAnythingV2 (minus 3rd-person camera-to-car pivot offset!) + YOLO26-Sem (water/road/wall/stairs) into a rolling 80×80 (0.75m/cell)
///    Log-Odds Bird's-Eye World Grid while using YOLO26n as a Dynamic Scavenger to exclude cars/trucks/pedestrians.
/// 4. Detects physically unclimbable walls (pushing forward with VO speed < 0.35m/s) and remembers them as persistent RED walls (unless stairs are detected!),
///    then computes an instant multi-ray detour trajectory around red walls & water.
public final class OccupancyBEVMapper: @unchecked Sendable {
    // Internal high-res rolling bird's-eye memory: 96x96 cells @ 0.25m (25cm)/cell = 24m x 24m (±12.0m memory!)
    private static let N = 96
    private static let cellM: Double = 0.25
    private static let halfN: Double = 48.0
    // Exported BEV display window: center 24x24 cells @ 0.25m (25cm)/cell = ±3.0m around ego (ZERO downsampling blur!)
    private static let renderN = 24

    // Minimap skeleton grid (48x36) for <0.4ms masked NCC VO
    private static let miniW = 48
    private static let miniH = 36

    private struct GridCell {
        var logOdds: Float = 0.0        // -4.0 (free) .. +5.0 (occupied)
        var kind: UInt8 = 0             // 0=unk, 1=free, 2=staticObs, 3=water, 4=stairs, 5=redWall, 6=car, 7=prop, 8=ped
        var publishedKind: UInt8 = 0    // Schmitt-Trigger hysteresis stable published kind (eliminates high-freq shimmer!)
        var confirmHits: UInt8 = 0      // Confirmation count for static stability lock
        var redWallUntil: TimeInterval = 0.0
        var lastUpdated: TimeInterval = 0.0
    }

    private struct TrackedWorldFootprint {
        var id: Int
        var isVehicle: Bool
        var category: String
        var worldX: Double
        var worldY: Double
        var widthM: Double
        var lengthM: Double
        var worldYawRad: Double
        var cellCount: Int
        var hits: Int
        var lastSeen: TimeInterval
    }

    private struct TrackedRigidVehicle {
        var id: Int
        var category: String
        var worldX: Double
        var worldY: Double
        var lengthM: Double
        var widthM: Double
        var worldYawRad: Double // 0 = North (+Y), +CW toward East (+X), normalized [-pi/2, +pi/2]
        var hits: Int
        var lastSeen: TimeInterval
    }

    private let lock = NSLock()
    private var grid: [GridCell] = Array(repeating: GridCell(), count: N * N)
    private var scratchGrid: [GridCell] = Array(repeating: GridCell(), count: N * N)
    private var prevOccupiedMask: [Bool] = Array(repeating: false, count: N * N)
    private var prev2OccupiedMask: [Bool] = Array(repeating: false, count: N * N)

    // Minimap VO + Minimap Absolute North ('N') + Visual Horizon Panoramic Yaw Odometry state
    private var prevMiniSkel: [UInt8]? = nil
    private var prevMiniValid: [UInt8]? = nil
    private var prevMiniTime: TimeInterval = 0
    private var lastMiniVOTime: TimeInterval = 0
    private var northYawOffsetRad: Double? = nil
    private var lastRawNorthDeg: Double? = nil
    private var northStreak: Int = 0
    private var prevHorizonGrad: [Float]? = nil
    private var prevHorizonLuma: [Float]? = nil
    private var smoothedSpeedMps: Double = 0.0
    private var smoothedYawRateDegS: Double = 0.0
    // World-Anchored Lossless Grid Pose: grid axes stay fixed to World North/East (ZERO rotation resampling blur!).
    // Grid only performs exact integer-cell shifts when ego travels >= 1 cell (0.25m); turning updates `egoYawRad` losslessly!
    private var egoSubX: Double = 0.0
    private var egoSubY: Double = 0.0
    private var egoYawRad: Double = 0.0
    private var egoCosYaw: Double = 1.0
    private var egoSinYaw: Double = 0.0
    private var blockedSince: TimeInterval = 0
    private var smoothedEgoDepth: Double = 0.72
    private var smoothedDMin: Double = 0.0
    private var smoothedDMax: Double = 1.0
    private var hasDepthAnchor: Bool = false
    // Ground-plane metric depth calibration: invZ = metricInvZA * dRaw + metricInvZB (locks DepthAnythingV2 to real meters!)
    private var metricInvZA: Double = 0.25
    private var metricInvZB: Double = 0.02
    private var hasMetricCal: Bool = false
    // World-locked rigid vehicle SLAM entities + walked free-path trail + structured building/wall OBB tracker
    private var worldVehicles: [TrackedRigidVehicle] = []
    private var nextVehicleId: Int = 1
    private var walkedTrailWorld: [(x: Double, y: Double)] = []
    private var trackedFootprints: [TrackedWorldFootprint] = []
    private var nextFootprintId: Int = 1
    private var smoothedDepth214: [Float]? = nil
    private var lastSnapshot: OccupancyGridSnapshot = .empty

    private static let dynamicYoloLabels: Set<String> = [
        "car", "truck", "bus", "motorcycle", "bicycle", "person", "boat", "airplane"
    ]

    public init() {}

    public func reset() {
        lock.withLock {
            for i in 0..<grid.count {
                grid[i] = GridCell()
                prevOccupiedMask[i] = false
                prev2OccupiedMask[i] = false
            }
            prevMiniSkel = nil
            prevMiniValid = nil
            prevMiniTime = 0
            lastMiniVOTime = 0
            northYawOffsetRad = nil
            lastRawNorthDeg = nil
            northStreak = 0
            prevHorizonGrad = nil
            prevHorizonLuma = nil
            smoothedSpeedMps = 0.0
            smoothedYawRateDegS = 0.0
            egoSubX = 0.0
            egoSubY = 0.0
            egoYawRad = 0.0
            egoCosYaw = 1.0
            egoSinYaw = 0.0
            blockedSince = 0
            smoothedEgoDepth = 0.72
            smoothedDMin = 0.0
            smoothedDMax = 1.0
            hasDepthAnchor = false
            metricInvZA = 0.25
            metricInvZB = 0.02
            hasMetricCal = false
            worldVehicles.removeAll()
            nextVehicleId = 1
            walkedTrailWorld.removeAll()
            trackedFootprints.removeAll()
            nextFootprintId = 1
            smoothedDepth214 = nil
            lastSnapshot = .empty
        }
    }

    public func latestSnapshot() -> OccupancyGridSnapshot {
        lock.withLock { lastSnapshot }
    }

    /// Main update step called at ~8-15 Hz from ANEPerceptor (<1.5ms CPU).
    public func update(
        pixelBuffer: CVPixelBuffer?,
        depth214: [Float]?,
        yoloObjects: [DetectedSceneObject],
        semClassMap64: [UInt8]?,
        traversability: TraversabilitySnapshot,
        fsdObstacles: [FSDDetectedObstacle],
        isDriving: Bool,
        movingForward: Bool,
        throttleNorm: Double,
        compassDeltaYawDeg: Double,
        now: TimeInterval,
        shortTermGoal: (label: String, latM: Double, distM: Double)? = nil,
        moveLatNorm: Double = 0.0,
        horizonSamples: [HorizonProjectedBEVSample] = []
    ) -> OccupancyGridSnapshot {
        return lock.withLock {
            let dt: Double = prevMiniTime > 0 ? max(0.02, min(0.40, now - prevMiniTime)) : 0.09

            // 1. Phase 1: Heading-Up Minimap Road-Skeleton VO + Visual Horizon Panoramic Yaw Odometry (<0.4ms total!)
            let bevCfgPre = BEVTuningStore.shared.current
            var voValid = false
            var voConf = 0.0
            var measSpeedMps = smoothedSpeedMps
            var measYawDeg = compassDeltaYawDeg
            var visualYawValid = false
            var visualYawDeg = 0.0
            var visualYawConf = 0.0
            var isPixelStaticFrame = false

            if let pb = pixelBuffer {
                // 1a. Visual Horizon Panoramic Yaw Odometry + Pixel-Diff Zero-Motion Lock (y: 14%..44%)
                if let (vYaw, vConf, isStatic) = estimateVisualHorizonYaw(pixelBuffer: pb, pinholeScale: bevCfgPre.pinholeScale) {
                    visualYawDeg = vYaw
                    visualYawConf = vConf
                    isPixelStaticFrame = isStatic
                    if isStatic || (vConf >= 0.56 && abs(vYaw) <= 28.0) {
                        visualYawValid = true
                    }
                }

                // 1b. Bottom-Left Heading-Up Minimap Road-Skeleton VO (throttled to ~11Hz & rejects featureless >72% parking lots!)
                let voDt = lastMiniVOTime > 0 ? (now - lastMiniVOTime) : 0.10
                if !isPixelStaticFrame && voDt >= 0.080 {
                    let (skel, valid, roadRatio) = Self.extractMinimapSkeleton(pixelBuffer: pb)
                    if roadRatio >= 0.08 && roadRatio <= 0.72 {
                        if let pSkel = prevMiniSkel, let pValid = prevMiniValid, voDt <= 0.42 {
                            let (dxPx, dyPx, dAngleDeg, score) = Self.matchHeadingUpMinimap(
                                prevSkel: pSkel, prevValid: pValid,
                                currSkel: skel, currValid: valid,
                                yawHintDeg: visualYawValid ? visualYawDeg : compassDeltaYawDeg
                            )
                            voConf = score
                            if score >= 0.65 {
                                voValid = true
                                let zoomFactor = isDriving ? (1.65 + min(1.35, throttleNorm * 1.15)) : 0.42
                                let forwardPx = max(0.0, Double(dyPx))
                                let lateralPx = Double(dxPx)
                                let distM = hypot(forwardPx, lateralPx * 0.35) * zoomFactor
                                let maxPhysSpeed = isDriving ? 50.0 : 4.2
                                let instSpeed = max(0.0, min(maxPhysSpeed, distM / max(0.05, voDt)))
                                let alpha = instSpeed > smoothedSpeedMps ? 0.45 : 0.35
                                smoothedSpeedMps = smoothedSpeedMps * (1.0 - alpha) + instSpeed * alpha
                                measSpeedMps = smoothedSpeedMps

                                if abs(dAngleDeg) <= 14.0 {
                                    measYawDeg = abs(compassDeltaYawDeg) > 0.4
                                        ? (0.55 * compassDeltaYawDeg + 0.45 * dAngleDeg)
                                        : dAngleDeg
                                }
                                let instYawRate = measYawDeg / max(0.05, voDt)
                                smoothedYawRateDegS = smoothedYawRateDegS * 0.65 + instYawRate * 0.35
                            }
                        }
                        prevMiniSkel = skel
                        prevMiniValid = valid
                    } else {
                        smoothedSpeedMps *= 0.80
                        prevMiniSkel = nil
                        prevMiniValid = nil
                    }
                    lastMiniVOTime = now
                }
            }
            // Visual-Truth-First Rotation Authority:
            // Distant skyline optical shift & pixel-diff static lock are ground-truth camera physics!
            let isVisuallyStationaryYaw = isPixelStaticFrame || (visualYawValid && visualYawConf >= 0.76 && abs(visualYawDeg) < 0.42)
            if isVisuallyStationaryYaw {
                measYawDeg = 0.0
                smoothedYawRateDegS *= 0.40
                if !movingForward {
                    measSpeedMps = 0.0
                    smoothedSpeedMps *= 0.40
                }
            } else if visualYawValid && visualYawConf >= 0.62 {
                // Pure high-resolution visual horizon rotation (immune to compass OCR jumps & minimap +4° false locks!)
                measYawDeg = visualYawDeg
                voConf = max(voConf, visualYawConf)
                let instYawRate = measYawDeg / dt
                smoothedYawRateDegS = smoothedYawRateDegS * 0.65 + instYawRate * 0.35
            } else if visualYawValid {
                let safeCompass = max(-10.0, min(10.0, compassDeltaYawDeg))
                measYawDeg = abs(safeCompass) > 0.8 ? (0.30 * safeCompass + 0.70 * visualYawDeg) : visualYawDeg
                voConf = max(voConf, visualYawConf)
                let instYawRate = measYawDeg / dt
                smoothedYawRateDegS = smoothedYawRateDegS * 0.65 + instYawRate * 0.35
            } else if !voValid {
                // Textureless wall / synthetic fallback: clamp compass spike to physical max per step
                measYawDeg = max(-12.0, min(12.0, compassDeltaYawDeg))
            }
            prevMiniTime = now

            // Fallback kinematic speed if minimap VO unavailable (scaled realistically to throttle so slow walking around cars NEVER pulls ahead cells into ego body!)
            if !voValid {
                let walkFallback = max(0.45, min(1.48, 0.35 + throttleNorm * 1.25))
                let fallback = movingForward ? (isDriving ? max(4.0, throttleNorm * 16.0) : walkFallback) : 0.0
                smoothedSpeedMps = smoothedSpeedMps * 0.78 + fallback * 0.22
                measSpeedMps = smoothedSpeedMps
            }

            // 2. World-Anchored Lossless Ego Pose Update (ZERO Rotation Resampling Blur + Absolute Minimap North 'N' Lock!):
            //    Turning updates `egoYawRad` analytically (locked to absolute World North whenever minimap 'N' badge is visible);
            //    translation supports full 2D camera-relative walking (forward + lateral strafe) with lossless integer-cell shifts!
            let hasLatMove = (!isDriving && abs(moveLatNorm) > 0.14)
            let isMovingAny = movingForward || hasLatMove
            let gatedSpeedMps: Double = (!isMovingAny && measSpeedMps < 0.45) ? 0.0 : measSpeedMps
            let gatedYawDeg: Double = abs(measYawDeg) < 0.4 ? 0.0 : measYawDeg
            var predYawRad = egoYawRad + gatedYawDeg * Double.pi / 180.0
            while predYawRad > Double.pi { predYawRad -= 2.0 * Double.pi }
            while predYawRad < -Double.pi { predYawRad += 2.0 * Double.pi }

            if let pb = pixelBuffer, !isPixelStaticFrame,
               let (rawNorthDeg, nScore) = Self.detectMinimapNorthHeadingDeg(pixelBuffer: pb), nScore >= 2.35 {
                if let prevN = lastRawNorthDeg {
                    var dn = rawNorthDeg - prevN
                    while dn > 180.0 { dn -= 360.0 }
                    while dn < -180.0 { dn += 360.0 }
                    northStreak = (abs(dn) <= 20.0) ? min(50, northStreak + 1) : 1
                } else {
                    northStreak = 1
                }
                lastRawNorthDeg = rawNorthDeg
                let rawNorthRad = rawNorthDeg * Double.pi / 180.0
                if northYawOffsetRad == nil {
                    if northStreak >= 3 {
                        northYawOffsetRad = predYawRad - rawNorthRad
                    }
                    egoYawRad = predYawRad
                } else if let off = northYawOffsetRad {
                    var targetRad = rawNorthRad + off
                    while targetRad > Double.pi { targetRad -= 2.0 * Double.pi }
                    while targetRad < -Double.pi { targetRad += 2.0 * Double.pi }
                    var err = targetRad - predYawRad
                    while err > Double.pi { err -= 2.0 * Double.pi }
                    while err < -Double.pi { err += 2.0 * Double.pi }
                    if abs(err) <= (24.0 * Double.pi / 180.0) {
                        egoYawRad = predYawRad + 0.45 * err
                    } else if northStreak >= 3 && nScore >= 2.55 && (!visualYawValid || visualYawConf < 0.72) {
                        // Smooth bounded re-lock (max 14°/step) — never snaps 180° on bottom-border icon clutter!
                        let maxStep = 14.0 * Double.pi / 180.0
                        egoYawRad = predYawRad + max(-maxStep, min(maxStep, err * 0.45))
                    } else {
                        egoYawRad = predYawRad
                    }
                }
            } else {
                if pixelBuffer != nil && !isPixelStaticFrame {
                    northStreak = 0
                    lastRawNorthDeg = nil
                }
                egoYawRad = predYawRad
            }
            while egoYawRad > Double.pi { egoYawRad -= 2.0 * Double.pi }
            while egoYawRad < -Double.pi { egoYawRad += 2.0 * Double.pi }
            egoCosYaw = cos(egoYawRad)
            egoSinYaw = sin(egoYawRad)

            let stepM = max(0.0, gatedSpeedMps) * dt
            if stepM > 0.0 {
                let rawFwd = movingForward ? max(0.0, throttleNorm) : 0.0
                let rawLat = isDriving ? 0.0 : moveLatNorm
                let dirMag = hypot(rawLat, rawFwd)
                let dirFwd = dirMag > 1e-3 ? (rawFwd / dirMag) : 1.0
                let dirLat = dirMag > 1e-3 ? (rawLat / dirMag) : 0.0
                egoSubX += stepM * (dirFwd * egoSinYaw + dirLat * egoCosYaw)
                egoSubY += stepM * (dirFwd * egoCosYaw - dirLat * egoSinYaw)
                let shiftX = Int(floor(egoSubX / Self.cellM + 0.5))
                let shiftY = Int(floor(egoSubY / Self.cellM + 0.5))
                if shiftX != 0 || shiftY != 0 {
                    shiftWorldGridInteger(shiftX: shiftX, shiftY: shiftY, now: now)
                    egoSubX -= Double(shiftX) * Self.cellM
                    egoSubY -= Double(shiftY) * Self.cellM
                }
            }
            // Record physically verified walked free-space trail points (every 0.35m, walking only)
            if !isDriving {
                if let lastPt = walkedTrailWorld.last {
                    if hypot(egoSubX - lastPt.x, egoSubY - lastPt.y) >= 0.35 {
                        walkedTrailWorld.append((egoSubX, egoSubY))
                        if walkedTrailWorld.count > 120 { walkedTrailWorld.removeFirst() }
                    }
                } else {
                    walkedTrailWorld.append((egoSubX, egoSubY))
                }
            }

            // 3. Build YOLO26n Dynamic Scavenger Mask (214x120) with generous ±5.2% halo (+bottom shadow margin)
            //    so car bumpers, tires, under-car shadows, and companion bodies NEVER bleed into the static RED wall layer!
            let dw = 214, dh = 120
            var dynMask = [Bool](repeating: false, count: dw * dh)
            for o in yoloObjects {
                guard Self.dynamicYoloLabels.contains(o.label.lowercased()) else { continue }
                let padX = 0.052
                let padTop = 0.045
                let padBot = 0.068
                let x0 = max(0, Int((o.x - padX) * Double(dw)))
                let y0 = max(0, Int((o.y - padTop) * Double(dh)))
                let x1 = min(dw, Int((o.x + o.w + padX) * Double(dw)))
                let y1 = min(dh, Int((o.y + o.h + padBot) * Double(dh)))
                if y0 < y1 && x0 < x1 {
                    for y in y0..<y1 {
                        let base = y * dw
                        for x in x0..<x1 { dynMask[base + x] = true }
                    }
                }
            }

            // 4. Fine-Grained Per-Pixel / Per-Column DepthAnythingV2 Projection into 25cm Grid Cells!
            //    Instead of stamping one uniform `obs.distM` across an entire object (flat bar), every horizontal column
            //    and semantic pixel reads its OWN calibrated DepthAnythingV2 metric distance so angled walls, curbs,
            //    trucks, and parked cars trace their TRUE 3D depth contour directly on the 25cm grid!
            var stairsAheadDetected = (traversability.stairsScore >= 0.45)

            // FOV-Aware Smooth Decay for dynamic vehicle/person cells (kinds 6 & 8):
            // - Inside live camera FOV: wait >=0.75s (tolerates 1-2 missed YOLO frames without flicker!), then decay smoothly!
            // - Outside camera FOV (side/rear 360° blindspot): retain for `worldMemoryTTLSec` (24s!) so full 360° spins NEVER forget parked cars!
            let blindspotVehTTL = max(16.0, BEVTuningStore.shared.current.worldMemoryTTLSec)
            let fovHalfRad = 38.0 * Double.pi / 180.0
            for gy in 0..<Self.N {
                let wy = (Self.halfN - (Double(gy) + 0.5)) * Self.cellM - egoSubY
                let rowOff = gy * Self.N
                for gx in 0..<Self.N {
                    let i = rowOff + gx
                    let k = grid[i].kind
                    if k == 6 || k == 8 {
                        let age = now - grid[i].lastUpdated
                        guard age >= 0.75 else { continue }
                        let wx = ((Double(gx) + 0.5) - Self.halfN) * Self.cellM - egoSubX
                        let latEgo = wx * egoCosYaw - wy * egoSinYaw
                        let distEgo = wx * egoSinYaw + wy * egoCosYaw
                        let inLiveFOV = (distEgo > 0.4 && abs(atan2(latEgo, distEgo)) <= fovHalfRad)
                        if inLiveFOV || age >= blindspotVehTTL {
                            grid[i].logOdds = max(-0.2, grid[i].logOdds - (inLiveFOV ? 0.55 : 0.30))
                            if grid[i].logOdds <= 0.25 {
                                grid[i].kind = 0
                                grid[i].publishedKind = 0
                                grid[i].confirmHits = 0
                            }
                        }
                    }
                }
            }

            // Dynamic Self-Body Exclusion Box (walking): identifies the ego character robustly across level AND top-down camera pitches!
            // Prevents Jason's own body from EVER being back-projected as a purple pedestrian (`kind=8`) or phantom red wall (`kind=2`)!
            var selfBoxX0 = isDriving ? 0.30 : 0.26
            var selfBoxX1 = isDriving ? 0.70 : 0.62
            var selfBoxY0 = isDriving ? 0.55 : 0.34
            var selfBoxY1 = 1.00
            var selfPersonIndices = Set<Int>()
            if !isDriving {
                for (yoIdx, yo) in yoloObjects.enumerated() where yo.label.lowercased() == "person" {
                    let cx = yo.x + yo.w * 0.5
                    let y2 = yo.y + yo.h
                    // Any foreground person bbox in the central lower camera zone is the 3rd-person ego character!
                    if cx >= 0.16 && cx <= 0.78 && y2 >= 0.54 && yo.h >= 0.14 {
                        selfPersonIndices.insert(yoIdx)
                        selfBoxX0 = min(selfBoxX0, max(0.0, yo.x - 0.035))
                        selfBoxX1 = max(selfBoxX1, min(1.0, yo.x + yo.w + 0.035))
                        selfBoxY0 = min(selfBoxY0, max(0.16, yo.y - 0.035))
                        selfBoxY1 = 1.00
                    }
                }
            }
            @inline(__always)
            func isInSelfBodyMask(_ xNorm: Double, _ yNorm: Double) -> Bool {
                return xNorm >= selfBoxX0 && xNorm <= selfBoxX1 && yNorm >= selfBoxY0 && yNorm <= selfBoxY1
            }

            let bevCfg = BEVTuningStore.shared.current
            // Motion-Adaptive Temporal Depth Filter (<0.05ms):
            // When camera is nearly stationary, smooth static pixel depth with EMA (0.25 new + 0.75 prev) while immediately
            // snapping pixels with |delta| >= 0.12 (moving cars/peds) -> kills H.264/DepthAnythingV2 live shimmer with zero lag!
            var filteredDepth: [Float]? = depth214
            if let rawD = depth214, rawD.count == dw * dh {
                let isNearlyStill = (abs(gatedYawDeg) < 0.5 && gatedSpeedMps < 0.4)
                if isNearlyStill, var prevD = smoothedDepth214, prevD.count == rawD.count {
                    for i in 0..<rawD.count {
                        let cur = rawD[i]
                        let old = prevD[i]
                        if cur.isFinite && old.isFinite && abs(cur - old) < 0.12 {
                            prevD[i] = old * 0.75 + cur * 0.25
                        } else {
                            prevD[i] = cur
                        }
                    }
                    smoothedDepth214 = prevD
                    filteredDepth = prevD
                } else {
                    smoothedDepth214 = rawD
                    filteredDepth = rawD
                }
            }
            let hasDepth = (filteredDepth?.count == dw * dh)
            var dMin: Double = 0.0
            var dMax: Double = 1.0
            if hasDepth, let dArr = filteredDepth {
                let mmX1 = Int(Double(dw) * 0.27)
                let mmY0 = Int(Double(dh) * 0.65)
                var depthSamples: [Float] = []
                depthSamples.reserveCapacity(1600)
                var yy = 0
                while yy < dh {
                    let row = yy * dw
                    var xx = 0
                    while xx < dw {
                        if !(yy >= mmY0 && xx < mmX1) {
                            let v = dArr[row + xx]
                            if v.isFinite {
                                depthSamples.append(v)
                            }
                        }
                        xx += 4
                    }
                    yy += 2
                }
                if depthSamples.count >= 40 {
                    depthSamples.sort()
                    // Robust p02 / p98 quantile bounds prevent single outlier pixels from rubber-banding BEV scale!
                    let rawMin = Double(depthSamples[(depthSamples.count * 2) / 100])
                    let rawMax = Double(depthSamples[(depthSamples.count * 98) / 100])
                    if rawMax > rawMin + 1e-4 {
                        if !hasDepthAnchor {
                            smoothedDMin = rawMin
                            smoothedDMax = rawMax
                            hasDepthAnchor = true
                        } else {
                            let a = bevCfg.depthNormEmaAlpha
                            smoothedDMin = smoothedDMin * (1.0 - a) + rawMin * a
                            smoothedDMax = smoothedDMax * (1.0 - a) + rawMax * a
                        }
                    }
                }
                dMin = smoothedDMin
                dMax = max(smoothedDMin + 1e-4, smoothedDMax)
                // Self-calibrate ego vehicle/body anchor inverse depth (matches FSDPerceptionEngine metric scale!)
                let dSpanCal = max(1e-4, dMax - dMin)
                var egoSamples: [Double] = []
                egoSamples.reserveCapacity(120)
                let ey0 = Int(Double(dh) * (isDriving ? 0.64 : 0.68))
                let ey1 = Int(Double(dh) * 0.85)
                let ex0 = Int(Double(dw) * 0.38)
                let ex1 = Int(Double(dw) * 0.62)
                var ey = ey0
                while ey < ey1 {
                    let rOff = ey * dw
                    var ex = ex0
                    while ex < ex1 {
                        let dn = max(0.02, min(0.99, (Double(dArr[rOff + ex]) - dMin) / dSpanCal))
                        egoSamples.append(dn)
                        ex += 3
                    }
                    ey += 2
                }
                if egoSamples.count >= 20 {
                    egoSamples.sort()
                    let p55 = egoSamples[(egoSamples.count * 55) / 100]
                    if p55 >= 0.35 && p55 <= 0.98 {
                        smoothedEgoDepth = smoothedEgoDepth * 0.55 + p55 * 0.45
                    }
                }
            }
            let dSpan: Double = max(1e-4, dMax - dMin)
            let zEgoCamM: Double = isDriving ? bevCfg.cameraOffsetM : max(1.8, bevCfg.cameraOffsetM * 0.46)
            let pinholeScale: Double = bevCfg.pinholeScale
            let dEgoAnchor: Double = max(0.42, smoothedEgoDepth)

            @inline(__always)
            func projectPixelMetric(dx: Int, dNorm: Double) -> (latM: Double, distM: Double) {
                let zCamEgo = zEgoCamM * (dEgoAnchor / max(0.055, dNorm))
                let zCam: Double
                if hasMetricCal {
                    let dRawApprox = dMin + dNorm * dSpan
                    let invZ = metricInvZA * dRawApprox + metricInvZB
                    if invZ > 0.025 && invZ < 0.90 {
                        let zCamGround = 1.0 / invZ
                        // Blend ground-calibrated absolute meters (65%) with ego-anchor depth (35%) to prevent 360° scale drift!
                        zCam = max(zEgoCamM + 0.35, min(32.0, 0.65 * zCamGround + 0.35 * zCamEgo))
                    } else {
                        zCam = zCamEgo
                    }
                } else {
                    zCam = zCamEgo
                }
                let distM = max(0.35, min(26.0, zCam - zEgoCamM))
                let xNorm = (Double(dx) + 0.5) / Double(dw)
                let latM = (xNorm - 0.50) * pinholeScale * zCam
                return (latM, distM)
            }

            // 64-bin Polar Sightline Buffers for 2D Ray-Casting Free-Space Clearing ([-38°, +38°])
            let numRayBins = 64
            let rayHalfFovRad = 38.0 * Double.pi / 180.0
            var rayMinHitDist = [Double](repeating: 10.5, count: numRayBins)
            var rayFreeReach = [Double](repeating: 0.0, count: numRayBins)

            @inline(__always)
            func rayBinIndex(latM: Double, distM: Double) -> Int? {
                guard distM > 0.35 else { return nil }
                let ang = atan2(latM, distM)
                guard abs(ang) <= rayHalfFovRad else { return nil }
                let u = (ang + rayHalfFovRad) / (2.0 * rayHalfFovRad)
                return max(0, min(numRayBins - 1, Int(u * Double(numRayBins))))
            }

            @inline(__always)
            func recordRayHit(latM: Double, distM: Double) {
                guard let b = rayBinIndex(latM: latM, distM: distM) else { return }
                let r = hypot(latM, distM)
                if r < rayMinHitDist[b] { rayMinHitDist[b] = r }
            }

            @inline(__always)
            func recordRayFree(latM: Double, distM: Double) {
                guard let b = rayBinIndex(latM: latM, distM: distM) else { return }
                let r = min(10.5, hypot(latM, distM))
                if r > rayFreeReach[b] { rayFreeReach[b] = r }
            }

            // Semantic-Guided 1D Ground-Plane Baseline `dGround1D[0..<dh]` (<0.08ms):
            // Separates flat drivable ROAD (`yolo26n-sem` cls=6/11/52/61) and SKY (cls=2) from TRUE 3D protruding
            // collidable obstacles! Flat asphalt has residual ~0 and will NEVER be stamped as a red obstacle dot!
            var dGround1D = [Double](repeating: 0.08, count: dh)
            var isTopDownAsphaltWallFP = false
            if hasDepth, let dArr = filteredDepth {
                let validSemForGround: [UInt8]? = (semClassMap64?.count == 64 * 64) ? semClassMap64 : nil
                var ysFit: [Double] = []
                var dsFit: [Double] = []
                ysFit.reserveCapacity(24)
                dsFit.reserveCapacity(24)
                var rowBuf: [Double] = []
                var fallbackBuf: [Double] = []
                rowBuf.reserveCapacity(64)
                fallbackBuf.reserveCapacity(48)
                var ry = Int(Double(dh) * 0.26)
                let ryEnd = Int(Double(dh) * 0.92)
                var firstConfirmedRoadY: Double = 0.45
                var sawConfirmedRoad = false
                while ry < ryEnd {
                    rowBuf.removeAll(keepingCapacity: true)
                    fallbackBuf.removeAll(keepingCapacity: true)
                    let rOff = ry * dw
                    let yNormRow = Double(ry) / Double(dh)
                    let sy = min(63, (ry * 64) / dh)
                    let sRow = sy * 64
                    var rx = Int(Double(dw) * 0.22)
                    let rxEnd = Int(Double(dw) * 0.88)
                    while rx < rxEnd {
                        let xNorm = Double(rx) / Double(dw)
                        let yNorm = yNormRow
                        let isMM = (xNorm <= 0.27 && yNorm >= 0.65)
                        let isSelf = isInSelfBodyMask(xNorm, yNorm)
                        if !isMM && !isSelf && !dynMask[rOff + rx] {
                            let dn = max(0.02, min(0.99, (Double(dArr[rOff + rx]) - Double(dMin)) / dSpan))
                            if let sem = validSemForGround {
                                let c = sem[sRow + min(63, (rx * 64) / dw)]
                                if c == 6 || c == 11 || c == 52 || c == 61 || c == 9 || c == 13 {
                                    rowBuf.append(dn)
                                }
                            }
                            if yNorm >= 0.48 && xNorm >= 0.30 && xNorm <= 0.72 {
                                fallbackBuf.append(dn)
                            }
                        }
                        rx += 3
                    }
                    if rowBuf.count >= 6 {
                        rowBuf.sort()
                        if !sawConfirmedRoad {
                            firstConfirmedRoadY = yNormRow
                            sawConfirmedRoad = true
                        }
                        ysFit.append(yNormRow)
                        dsFit.append(rowBuf[(rowBuf.count * 25) / 100])
                    } else if yNormRow >= 0.48 && fallbackBuf.count >= 8 {
                        fallbackBuf.sort()
                        ysFit.append(yNormRow)
                        dsFit.append(fallbackBuf[(fallbackBuf.count * 20) / 100])
                    }
                    ry += 2
                }
                var slopeA = 1.25
                var interceptB = -0.52
                if ysFit.count >= 4 {
                    var slopes: [Double] = []
                    let n = ysFit.count
                    for i in 0..<n {
                        var j = i + 2
                        while j < n {
                            let dyF = ysFit[j] - ysFit[i]
                            if dyF > 0.05 {
                                slopes.append((dsFit[j] - dsFit[i]) / dyF)
                            }
                            j += 2
                        }
                    }
                    if !slopes.isEmpty {
                        slopes.sort()
                        slopeA = max(0.35, min(2.40, slopes[slopes.count / 2]))
                    }
                    var intercepts = (0..<n).map { dsFit[$0] - slopeA * ysFit[$0] }
                    intercepts.sort()
                    interceptB = intercepts[intercepts.count / 2]
                }
                // Adaptive horizon row: when camera pitches down (top-down look in parking lot), road extends up to y~0.20!
                let adaptiveHorizY = sawConfirmedRoad ? min(0.45, max(0.18, firstConfirmedRoadY)) : 0.45
                let hRow = Int(Double(dh) * adaptiveHorizY)
                for r in 0..<dh {
                    let yn = Double(r) / Double(dh - 1)
                    dGround1D[r] = max(0.04, min(0.98, slopeA * yn + interceptB))
                }
                let skyFloor = max(0.05, dGround1D[hRow])
                for r in 0..<hRow { dGround1D[r] = skyFloor }
                // Detect top-down asphalt view mislabeled by ADE20K as solid wall:
                // Zero sky in top 25% + high wall fraction (>=0.48) + sloped ground depth profile (far at top dTop<=0.30, closer at bottom grad>=0.28).
                // Outdoor solid walls have sky at top, and face-to-wall indoor walls have flat near depth (dTop>0.35 or grad<0.22)!
                if let sem = validSemForGround {
                    var topSky = 0, sWall = 0, sTot = 0
                    for sy in 0..<54 {
                        let sOff = sy * 64
                        for sx in 8..<56 {
                            let sc = sem[sOff + sx]
                            if sy < 16 && sc == 2 { topSky += 1 }
                            if sy >= 6 {
                                sTot += 1
                                if sc == 0 || sc == 1 || sc == 25 || sc == 48 { sWall += 1 }
                            }
                        }
                    }
                    var dTopSamples: [Double] = []
                    var dBotSamples: [Double] = []
                    dTopSamples.reserveCapacity(36)
                    dBotSamples.reserveCapacity(36)
                    let rTop = Int(Double(dh) * 0.21) * dw
                    let rBot = Int(Double(dh) * 0.79) * dw
                    var gxS = Int(Double(dw) * 0.21)
                    let gxE = Int(Double(dw) * 0.80)
                    while gxS < gxE {
                        dTopSamples.append(max(0.02, min(0.99, (Double(dArr[rTop + gxS]) - dMin) / dSpan)))
                        dBotSamples.append(max(0.02, min(0.99, (Double(dArr[rBot + gxS]) - dMin) / dSpan)))
                        gxS += 4
                    }
                    dTopSamples.sort()
                    dBotSamples.sort()
                    let dTopMed = dTopSamples.isEmpty ? 0.5 : dTopSamples[dTopSamples.count / 2]
                    let dBotMed = dBotSamples.isEmpty ? 0.5 : dBotSamples[dBotSamples.count / 2]
                    let vGrad = (dBotMed - dTopMed) / 0.58
                    let wallFrac = Double(sWall) / Double(max(1, sTot))
                    if topSky <= 8 && wallFrac >= 0.48 && dTopMed <= 0.30 && vGrad >= 0.28 {
                        isTopDownAsphaltWallFP = true
                    }
                }

                // Ground-Plane Absolute Metric Depth Calibration (`invZ = a * dRaw + b`):
                // Locks relative DepthAnythingV2 outputs to physical meters via known GTA 6 3rd-person camera height!
                if ysFit.count >= 5 {
                    let hCamM: Double = isDriving ? 1.75 : 1.55
                    let vfovScale: Double = 0.68
                    let yHoriz: Double = 0.43
                    var gRawD: [Double] = []
                    var gInvZ: [Double] = []
                    gRawD.reserveCapacity(ysFit.count)
                    gInvZ.reserveCapacity(ysFit.count)
                    for idx in 0..<ysFit.count {
                        let yn = ysFit[idx]
                        guard yn >= 0.52 && yn <= 0.90 else { continue }
                        let zTrue = hCamM / max(0.04, (yn - yHoriz) * vfovScale)
                        if zTrue >= 2.2 && zTrue <= 24.0 {
                            gRawD.append(dMin + dsFit[idx] * dSpan)
                            gInvZ.append(1.0 / zTrue)
                        }
                    }
                    if gRawD.count >= 4 {
                        var calSlopes: [Double] = []
                        for i in 0..<gRawD.count {
                            for j in (i + 1)..<gRawD.count {
                                let dd = gRawD[j] - gRawD[i]
                                if abs(dd) > max(1e-3, dSpan * 0.08) {
                                    let s = (gInvZ[j] - gInvZ[i]) / dd
                                    if s > 0.01 && s < 2.5 {
                                        calSlopes.append(s)
                                    }
                                }
                            }
                        }
                        if !calSlopes.isEmpty {
                            calSlopes.sort()
                            let medA = calSlopes[calSlopes.count / 2]
                            var calInts = (0..<gRawD.count).map { gInvZ[$0] - medA * gRawD[$0] }
                            calInts.sort()
                            let medB = calInts[calInts.count / 2]
                            if medB > -0.35 && medB < 0.35 {
                                if !hasMetricCal {
                                    metricInvZA = medA
                                    metricInvZB = medB
                                    hasMetricCal = true
                                } else {
                                    metricInvZA = metricInvZA * 0.80 + medA * 0.20
                                    metricInvZB = metricInvZB * 0.80 + medB * 0.20
                                }
                            }
                        }
                    }
                }
            }

            let validSemForMask: [UInt8]? = (semClassMap64?.count == 64 * 64) ? semClassMap64 : nil

            @inline(__always)
            func isSemRoadOrSky(_ dx: Int, _ dy: Int) -> Bool {
                guard let sem = validSemForMask else { return false }
                let sx = min(63, max(0, (dx * 64) / dw))
                let sy = min(63, max(0, (dy * 64) / dh))
                let c = sem[sy * 64 + sx]
                // 2=sky, 6=road, 11=sidewalk, 52=path, 61=bridge, 9=grass, 13=earth, 29=field
                return c == 2 || c == 6 || c == 11 || c == 52 || c == 61 || c == 9 || c == 13 || c == 29
            }

            // 4a. Fine-Grained Per-Column DepthAnythingV2 Back-Projection ONLY for True Collidable Obstacles!
            //     Vehicles (`kind == 6`) are handled exclusively by the World-Locked Rigid Vehicle SLAM (`4a-2`) so parked
            //     cars keep crisp, non-deforming rectangular footprints instead of perspective-stretched blobs!
            var validatedFrontWallDistM: Double? = nil
            var rigidVehObs: [(cat: String, wx: Double, wy: Double, lenM: Double, widM: Double, yawRad: Double, distM: Double, isCropped: Bool)] = []
            for obs in fsdObstacles {
                let upper = obs.label.uppercased()
                let cellKind: UInt8
                if ["PERSON", "PEDESTRIAN", "COP", "POLICE"].contains(where: { upper.contains($0) }) {
                    cellKind = 8
                } else if obs.source == "YOLO+DEPTH" || upper.contains("CAR") || upper.contains("TRUCK") || upper.contains("BUS") || upper.contains("BIKE") || upper.contains("VEHICLE") {
                    cellKind = 6
                } else if ["FENCE", "SIGN", "POLE", "BARRIER", "CURB", "TREE", "BENCH", "HYDRANT"].contains(where: { upper.contains($0) }) {
                    cellKind = 7
                } else {
                    cellKind = 2
                }
                let isDyn = (cellKind == 6 || cellKind == 8)
                if cellKind == 6 {
                    // Fallback vehicle obs when raw YOLO objects were not passed (e.g. synthetic unit tests)
                    if yoloObjects.isEmpty && obs.distM >= 0.4 && obs.distM <= 12.0 && abs(obs.lateralM) <= 11.5 {
                        let isHeavy = upper.contains("TRUCK") || upper.contains("BUS")
                        let isMoto = upper.contains("BIKE") || upper.contains("MOTO")
                        let vLen = isHeavy ? 5.2 : (isMoto ? 2.0 : 4.35)
                        let vWid = isHeavy ? 2.15 : (isMoto ? 0.85 : 1.85)
                        let vCat = isHeavy ? "TRUCK" : (isMoto ? "MOTO" : "CAR")
                        let cDist = obs.distM
                        let cLat = obs.lateralM
                        let wx = egoSubX + cLat * egoCosYaw + cDist * egoSinYaw
                        let wy = egoSubY - cLat * egoSinYaw + cDist * egoCosYaw
                        var wYaw = egoYawRad + Double.pi * 0.5
                        while wYaw > Double.pi * 0.5 { wYaw -= Double.pi }
                        while wYaw < -Double.pi * 0.5 { wYaw += Double.pi }
                        rigidVehObs.append((vCat, wx, wy, vLen, vWid, wYaw, obs.distM, false))
                        recordRayHit(latM: cLat, distM: obs.distM)
                    }
                    continue
                }
                if cellKind == 8 {
                    // External pedestrians are handled strictly by `4a-2` with car-overlap & shadow rejection!
                    continue
                }
                // Skip non-vehicle close DEPTH phantom blobs whose center sits directly on Jason's own hoodie/back
                // OR that overlap >= 14% with a dynamic YOLO vehicle/pedestrian (car sides must NEVER become RED walls!).
                if !isDyn {
                    let obsCx = 0.5 * (obs.x1 + obs.x2)
                    let obsCy = 0.5 * (obs.y1 + obs.y2)
                    let isPureDepthGuess = (obs.source == "DEPTH_WALL" || obs.source == "DEPTH_STRUCT")
                    if !isDriving && isInSelfBodyMask(obsCx, obsCy) && (obs.distM <= 2.2 || isPureDepthGuess) {
                        continue
                    }
                    if isTopDownAsphaltWallFP && cellKind == 2 {
                        continue
                    }
                    let obsArea = max(1e-5, (obs.x2 - obs.x1) * (obs.y2 - obs.y1))
                    var overlappedDyn = false
                    for yo in yoloObjects where Self.dynamicYoloLabels.contains(yo.label.lowercased()) {
                        let ix0 = max(obs.x1, yo.x - 0.04), iy0 = max(obs.y1, yo.y - 0.04)
                        let ix1 = min(obs.x2, yo.x + yo.w + 0.04), iy1 = min(obs.y2, yo.y + yo.h + 0.04)
                        if ix1 > ix0 && iy1 > iy0 {
                            let inter = (ix1 - ix0) * (iy1 - iy0)
                            if (inter / obsArea) >= 0.14 {
                                overlappedDyn = true
                                break
                            }
                        }
                    }
                    if overlappedDyn { continue }
                    // Guard against truncated edge-of-frame parked cars, open parking-lot car rows, or under-car shadows
                    // spawning phantom RED walls when `yolo26n-sem` clearly sees road/cars/sky rather than solid wall/building!
                    if cellKind == 2, let sem = validSemForMask {
                        var semTotal = 0, semVehOrRoad = 0, semWall = 0, semOpenSky = 0
                        let sx0 = max(0, min(63, Int(obs.x1 * 64.0)))
                        let sx1 = max(sx0 + 1, min(64, Int(obs.x2 * 64.0)))
                        let sy0 = max(0, min(63, Int(obs.y1 * 64.0)))
                        let sy1 = max(sy0 + 1, min(64, Int(obs.y2 * 64.0)))
                        for sy in sy0..<sy1 {
                            let sOff = sy * 64
                            for sx in sx0..<sx1 {
                                let sc = sem[sOff + sx]
                                semTotal += 1
                                if sc == 20 || sc == 80 || sc == 83 || sc == 102 || sc == 6 || sc == 11 || sc == 52 || sc == 61 {
                                    semVehOrRoad += 1
                                } else if sc == 2 {
                                    semOpenSky += 1
                                } else if sc == 0 || sc == 1 || sc == 25 || sc == 48 {
                                    semWall += 1
                                }
                            }
                        }
                        if semTotal >= 4 {
                            let wallFrac = Double(semWall) / Double(semTotal)
                            let openFrac = Double(semVehOrRoad + semOpenSky) / Double(semTotal)
                            if isPureDepthGuess && wallFrac < 0.08 && openFrac >= 0.35 {
                                continue
                            }
                            if wallFrac < 0.33 && Double(semVehOrRoad) / Double(semTotal) >= 0.45 {
                                continue
                            }
                        }
                    }
                    if abs(obs.lateralM) <= 2.0 && obs.distM >= 0.35 && obs.distM <= 3.0 {
                        if let cur = validatedFrontWallDistM {
                            validatedFrontWallDistM = min(cur, obs.distM)
                        } else {
                            validatedFrontWallDistM = obs.distM
                        }
                    }
                }
                let delta: Float = isDyn ? 1.45 : (obs.distM <= 7.0 ? 1.15 : 0.85)
                let minGroundRes: Double = isDyn ? max(0.045, bevCfg.obstacleGroundResThresh * 0.68) : bevCfg.obstacleGroundResThresh

                if hasDepth, let dArr = filteredDepth, obs.x2 > obs.x1 + 0.01 && obs.y2 > obs.y1 + 0.01 {
                    let bx0 = max(0, min(dw - 1, Int(obs.x1 * Double(dw))))
                    let bx1 = max(bx0 + 1, min(dw, Int(obs.x2 * Double(dw))))
                    let by0 = max(0, min(dh - 1, Int(obs.y1 * Double(dh))))
                    let by1 = max(by0 + 1, min(dh, Int(obs.y2 * Double(dh))))
                    // Compute robust protruding foreground depth floor inside bbox (ground & sky strictly excluded!)
                    var peakVals: [Double] = []
                    peakVals.reserveCapacity(64)
                    var py = by0 + (by1 - by0) / 6
                    let pyEnd = max(py + 1, by1 - (by1 - by0) / 8)
                    let yStep = max(1, (pyEnd - py) / 8)
                    let xStep = max(1, (bx1 - bx0) / 12)
                    while py < pyEnd {
                        let rOff = py * dw
                        let gBase = dGround1D[py]
                        var px = bx0
                        while px < bx1 {
                            if !isSemRoadOrSky(px, py) {
                                let dn = max(0.02, min(0.99, (Double(dArr[rOff + px]) - Double(dMin)) / dSpan))
                                if (dn - gBase) >= minGroundRes {
                                    peakVals.append(dn)
                                }
                            }
                            px += xStep
                        }
                        py += yStep
                    }
                    guard !peakVals.isEmpty else { continue }
                    peakVals.sort()
                    let fgPeak = peakVals[(peakVals.count * 75) / 100]
                    let fgFloor = max(0.11, fgPeak * 0.50)

                    // Per-column (stride 1-2px) fine-grained depth projection: each column gets its OWN precise distM!
                    let colStep = max(1, (bx1 - bx0) > 48 ? 2 : 1)
                    var colVals: [Double] = []
                    colVals.reserveCapacity(24)
                    var dx = bx0
                    while dx < bx1 {
                        let xNorm = (Double(dx) + 0.5) / Double(dw)
                        colVals.removeAll(keepingCapacity: true)
                        var dy = by0 + (by1 - by0) / 6
                        let dyStop = max(dy + 1, by1 - (by1 - by0) / 12)
                        while dy < dyStop {
                            let yNorm = (Double(dy) + 0.5) / Double(dh)
                            let isMM = (xNorm <= 0.27 && yNorm >= 0.65)
                            if !isMM && !isInSelfBodyMask(xNorm, yNorm) && !isSemRoadOrSky(dx, dy) && (isDyn || !dynMask[dy * dw + dx]) {
                                let dn = max(0.02, min(0.99, (Double(dArr[dy * dw + dx]) - Double(dMin)) / dSpan))
                                if dn >= fgFloor && (dn - dGround1D[dy]) >= minGroundRes {
                                    colVals.append(dn)
                                }
                            }
                            dy += 2
                        }
                        if colVals.count >= 2 {
                            colVals.sort()
                            let colD = colVals[(colVals.count * 70) / 100]
                            let (latM, distM) = projectPixelMetric(dx: dx, dNorm: colD)
                            if distM <= 12.2 && abs(latM) <= 12.2 {
                                updateCell(latM: latM, distM: distM, deltaLO: delta, kind: cellKind, now: now, preserveStairs: true)
                                recordRayHit(latM: latM, distM: distM)
                            }
                        }
                        dx += colStep
                    }
                } else {
                    let adjDist = max(0.6, obs.distM)
                    guard adjDist <= 12.2 && abs(obs.lateralM) <= 12.2 else { continue }
                    let halfW = max(0.45, min(4.0, obs.widthM * 0.5))
                    let steps = max(1, Int((halfW * 2.0 / Self.cellM).rounded()))
                    for s in 0...steps {
                        let t = steps > 0 ? (Double(s) / Double(steps) - 0.5) * 2.0 : 0.0
                        let lx = obs.lateralM + t * halfW
                        updateCell(latM: lx, distM: adjDist, deltaLO: delta, kind: cellKind, now: now, preserveStairs: true)
                        recordRayHit(latM: lx, distM: adjDist)
                    }
                }
            }

            // 4a-2. World-Locked Rigid Vehicle Entity SLAM + Self-Excluded Pedestrian Projection!
            //       Extracts each YOLO vehicle's ground-contact front edge & orientation, tracks it as a rigid constant-size
            //       physical rectangle in North-locked world space, snaps parallel rows to the parking-lot axis, enforces
            //       non-overlap + ego walkway self-calibration, and rasterizes crisp brown rectangles onto the 25cm grid!
            for (yoIdx, yo) in yoloObjects.enumerated() {
                let lbl = yo.label.lowercased()
                let isVeh = (lbl == "car" || lbl == "truck" || lbl == "bus" || lbl == "motorcycle" || lbl == "bicycle")
                let isPed = (lbl == "person")
                guard (isVeh && yo.confidence >= 0.25) || (isPed && yo.confidence >= 0.40) else { continue }
                let cx = yo.x + yo.w * 0.5
                let y2 = yo.y + yo.h
                // Exclude bottom-left minimap icons
                if yo.x < 0.25 && y2 > 0.68 { continue }
                // Strictly exclude self ego character (walking) or self vehicle hood/body (driving)
                if !isDriving && isPed {
                    if selfPersonIndices.contains(yoIdx) || (cx >= 0.16 && cx <= 0.78 && y2 >= 0.54 && yo.h >= 0.14) {
                        continue
                    }
                }
                if isDriving && isVeh && cx >= 0.32 && cx <= 0.68 && y2 >= 0.80 && yo.w >= 0.24 { continue }

                if isPed {
                    // External pedestrian (NOT ego!): reject car-door reflections/passengers (overlap >=22% with any vehicle)
                    // AND reject flat ground shadows (require strong 3D protrusion >= 0.095 in upper torso!)
                    let pedArea = max(1e-5, yo.w * yo.h)
                    var overlapsCar = false
                    for vyo in yoloObjects {
                        let vl = vyo.label.lowercased()
                        guard vl == "car" || vl == "truck" || vl == "bus" || vl == "motorcycle" else { continue }
                        let ix0 = max(yo.x, vyo.x - 0.02), iy0 = max(yo.y, vyo.y - 0.02)
                        let ix1 = min(yo.x + yo.w, vyo.x + vyo.w + 0.02), iy1 = min(yo.y + yo.h, vyo.y + vyo.h + 0.02)
                        if ix1 > ix0 && iy1 > iy0 {
                            if ((ix1 - ix0) * (iy1 - iy0)) / pedArea >= 0.22 {
                                overlapsCar = true
                                break
                            }
                        }
                    }
                    if overlapsCar || yo.x >= 0.88 || (yo.x + yo.w) <= 0.12 { continue }
                    if hasDepth, let dArr = filteredDepth, yo.w > 0.02 && yo.h > 0.05 {
                        let bx0 = max(0, min(dw - 1, Int((yo.x + yo.w * 0.22) * Double(dw))))
                        let bx1 = max(bx0 + 1, min(dw, Int((yo.x + yo.w * 0.78) * Double(dw))))
                        let by0 = max(0, min(dh - 1, Int((yo.y + yo.h * 0.18) * Double(dh))))
                        let by1 = max(by0 + 1, min(dh, Int((yo.y + yo.h * 0.65) * Double(dh))))
                        var dVals: [Double] = []
                        var dy = by0
                        while dy < by1 {
                            var dx = bx0
                            while dx < bx1 {
                                let xNorm = (Double(dx) + 0.5) / Double(dw)
                                let yNorm = (Double(dy) + 0.5) / Double(dh)
                                if !(xNorm <= 0.26 && yNorm >= 0.66) && !isInSelfBodyMask(xNorm, yNorm) && !isSemRoadOrSky(dx, dy) {
                                    let dn = max(0.02, min(0.99, (Double(dArr[dy * dw + dx]) - dMin) / dSpan))
                                    if (dn - dGround1D[dy]) >= 0.095 { dVals.append(dn) }
                                }
                                dx += 2
                            }
                            dy += 2
                        }
                        if dVals.count >= 6 {
                            dVals.sort()
                            let medD = dVals[dVals.count / 2]
                            let midX = max(0, min(dw - 1, Int(cx * Double(dw))))
                            let (latM, distM) = projectPixelMetric(dx: midX, dNorm: medD)
                            if distM >= 1.2 && distM <= 11.5 && abs(latM) <= 11.5 {
                                updateCell(latM: latM, distM: distM, deltaLO: 0.95, kind: 8, now: now, preserveStairs: true)
                                recordRayHit(latM: latM, distM: distM)
                            }
                        }
                    }
                    continue
                }

                // Vehicle Rigid Entity Observation
                let isHeavy = (lbl == "truck" || lbl == "bus")
                let isMoto = (lbl == "motorcycle" || lbl == "bicycle")
                let physLenM: Double = isHeavy ? 4.85 : (isMoto ? 2.00 : 4.35)
                let physWidM: Double = isHeavy ? 2.05 : (isMoto ? 0.85 : 1.85)
                let vCat: String = isHeavy ? "TRUCK" : (isMoto ? "MOTO" : "CAR")
                let isCroppedEdge = (yo.x <= 0.025) || (yo.x + yo.w >= 0.975) || (y2 >= 0.975)

                var colPts: [(lat: Double, dist: Double)] = []
                if hasDepth, let dArr = filteredDepth, yo.w > 0.025 && yo.h > 0.030 {
                    let bx0 = max(0, min(dw - 1, Int((yo.x + yo.w * 0.10) * Double(dw))))
                    let bx1 = max(bx0 + 1, min(dw, Int((yo.x + yo.w * 0.90) * Double(dw))))
                    let by0 = max(0, min(dh - 1, Int((yo.y + yo.h * 0.22) * Double(dh))))
                    let by1 = max(by0 + 1, min(dh, Int((yo.y + yo.h * 0.86) * Double(dh))))
                    let colStep = max(1, (bx1 - bx0) / 14)
                    var colVals: [Double] = []
                    colVals.reserveCapacity(20)
                    var dx = bx0
                    while dx < bx1 {
                        let xNorm = (Double(dx) + 0.5) / Double(dw)
                        colVals.removeAll(keepingCapacity: true)
                        var dy = by0
                        while dy < by1 {
                            let yNorm = (Double(dy) + 0.5) / Double(dh)
                            let isMM = (xNorm <= 0.26 && yNorm >= 0.66)
                            let isSkyPix: Bool = {
                                guard let sem = validSemForMask else { return false }
                                let sx = min(63, max(0, (dx * 64) / dw))
                                let sy = min(63, max(0, (dy * 64) / dh))
                                return sem[sy * 64 + sx] == 2
                            }()
                            if !isMM && !isInSelfBodyMask(xNorm, yNorm) && !isSkyPix {
                                let dn = max(0.02, min(0.99, (Double(dArr[dy * dw + dx]) - dMin) / dSpan))
                                // Strictly require 3D protrusion above flat ground plane (immune to 64x64 sem road mislabeling on distant/red cars!)
                                if (dn - dGround1D[dy]) >= 0.050 {
                                    colVals.append(dn)
                                }
                            }
                            dy += 2
                        }
                        if colVals.count >= 2 {
                            colVals.sort()
                            let colD = colVals[(colVals.count * 65) / 100]
                            let (latM, distM) = projectPixelMetric(dx: dx, dNorm: colD)
                            if distM >= 0.55 && distM <= 12.0 && abs(latM) <= 11.8 {
                                colPts.append((latM, distM))
                                recordRayHit(latM: latM, distM: distM)
                            }
                        }
                        dx += colStep
                    }
                }

                var frontDistM = 0.0
                var latMidM = 0.0
                var obsSpanW = 0.0
                var depthSlope = 0.0
                var hasObs = false

                if colPts.count >= 3 {
                    let sortedD = colPts.map(\.dist).sorted()
                    let sortedL = colPts.map(\.lat).sorted()
                    frontDistM = sortedD[max(0, (sortedD.count * 25) / 100)]
                    latMidM = sortedL[sortedL.count / 2]
                    obsSpanW = sortedL[min(sortedL.count - 1, (sortedL.count * 90) / 100)] - sortedL[max(0, (sortedL.count * 10) / 100)]
                    // Anti-rubber-banding pinhole physical width guardrail for uncropped vehicles:
                    // A real uncropped car's projected width MUST sit within [1.55m, 5.10m]!
                    if !isCroppedEdge && yo.w >= 0.07 {
                        let zMinPhys = max(zEgoCamM + 0.85, (isMoto ? 0.70 : 1.65) / max(0.04, yo.w * pinholeScale))
                        let zMaxPhys = min(22.0, (isHeavy ? 5.60 : (isMoto ? 2.40 : 4.95)) / max(0.04, yo.w * pinholeScale))
                        let dMinPhys = max(0.65, zMinPhys - zEgoCamM)
                        let dMaxPhys = max(dMinPhys + 0.5, zMaxPhys - zEgoCamM)
                        if frontDistM < dMinPhys || frontDistM > dMaxPhys {
                            let clampedDist = max(dMinPhys, min(dMaxPhys, frontDistM))
                            frontDistM = 0.35 * frontDistM + 0.65 * clampedDist
                            let zAdj = frontDistM + zEgoCamM
                            latMidM = (cx - 0.50) * pinholeScale * zAdj
                            obsSpanW = yo.w * pinholeScale * zAdj
                        }
                    }
                    // Linear fit of observed face angle: d(dist)/d(lat)
                    let meanL = colPts.reduce(0.0) { $0 + $1.lat } / Double(colPts.count)
                    let meanD = colPts.reduce(0.0) { $0 + $1.dist } / Double(colPts.count)
                    var covLD = 0.0, varL = 0.0
                    for p in colPts {
                        let dl = p.lat - meanL
                        covLD += dl * (p.dist - meanD)
                        varL += dl * dl
                    }
                    if varL > 0.12 {
                        depthSlope = max(-2.2, min(2.2, covLD / varL))
                    }
                    hasObs = true
                } else if yo.w >= 0.08 && !isCroppedEdge {
                    // Clean pinhole fallback for clear uncropped vehicles when depth is saturated
                    let refW = isHeavy ? 2.8 : (isMoto ? 1.1 : 2.3)
                    let zEst = max(zEgoCamM + 1.0, min(14.0, refW / max(0.05, yo.w * pinholeScale)))
                    frontDistM = zEst - zEgoCamM
                    latMidM = (cx - 0.50) * pinholeScale * zEst
                    obsSpanW = refW
                    recordRayHit(latM: latMidM, distM: frontDistM)
                    hasObs = true
                }

                guard hasObs && frontDistM >= 0.55 && frontDistM <= 11.5 && abs(latMidM) <= 11.2 else { continue }

                // Infer local vehicle orientation & center offset from observed face width + depth slope:
                //   - Broadside view (obsSpanW >= 2.75m): car length runs nearly perpendicular to view -> center is only +width/2 deeper!
                //   - Head/Tail view (obsSpanW <= 2.15m): car length runs along view -> center is +length/2 deeper!
                let localYawRad: Double
                let halfDepthM: Double
                if obsSpanW >= 2.75 {
                    // Long side visible: major axis along observed face tangent (dx = 1, dz = depthSlope)
                    localYawRad = atan2(1.0, depthSlope)
                    halfDepthM = physWidM * 0.52
                } else if obsSpanW <= 2.10 {
                    // Narrow front/rear visible: major axis points roughly along sightline (with subtle face normal tilt)
                    let faceNormalYaw = atan2(-depthSlope, 1.0)
                    localYawRad = max(-0.55, min(0.55, faceNormalYaw))
                    halfDepthM = physLenM * 0.48
                } else {
                    // Oblique 3/4 view
                    let t = (obsSpanW - 2.10) / 0.65
                    let sideYaw = atan2(1.0, depthSlope)
                    localYawRad = sideYaw * t
                    halfDepthM = physLenM * 0.48 * (1.0 - t) + physWidM * 0.52 * t
                }

                let cLatM = latMidM
                let cDistM = frontDistM + halfDepthM
                guard cDistM <= 12.2 && abs(cLatM) <= 12.0 else { continue }

                // Transform ego-relative vehicle center & heading into North-locked world coordinates!
                let wx = egoSubX + cLatM * egoCosYaw + cDistM * egoSinYaw
                let wy = egoSubY - cLatM * egoSinYaw + cDistM * egoCosYaw
                var wYaw = egoYawRad + localYawRad
                while wYaw > Double.pi * 0.5 { wYaw -= Double.pi }
                while wYaw < -Double.pi * 0.5 { wYaw += Double.pi }
                rigidVehObs.append((vCat, wx, wy, physLenM, physWidM, wYaw, frontDistM, isCroppedEdge))
            }

            // Fuse world rigid vehicles, snap parallel parking-lot rows, enforce ego walkway self-calibration,
            // and rasterize crisp non-deforming rectangular brown footprints onto the 25cm world grid!
            updateAndRasterizeRigidVehicles(observations: rigidVehObs, isDriving: isDriving, isMoving: isMovingAny, now: now)

            // 4b. High-Density 214x120 Per-Pixel `yolo26n-sem` (Sky / Road / Collidable Obstacle 3-Way Separation)
            //     + DepthAnythingV2 Ground-Plane Residual Gate!
            //     - Sky (`cls == 2`): strictly ignored (never touches grid!)
            //     - Road/Sidewalk/Path/Bridge (`6, 11, 52, 61`): ALWAYS clears cells to BLANK free road (-0.85), NEVER red dots!
            //     - Collidable Obstacles (`wall/building/fence/pole/tree/car`): MUST protrude above `dGround1D[dy]` (`res >= 0.068`)!
            let waterPhysicalAllowed: Bool = {
                guard let pb = pixelBuffer else { return false }
                return Self.evaluatePhysicalWaterReferee(pixelBuffer: pb, isDriving: isDriving).allowed
            }()
            if !waterPhysicalAllowed {
                for i in 0..<grid.count {
                    if grid[i].kind == 3 || grid[i].publishedKind == 3 {
                        grid[i].kind = 0
                        grid[i].publishedKind = 0
                        grid[i].logOdds = min(grid[i].logOdds, -0.25)
                    }
                }
            }
            if let sem = semClassMap64, sem.count == 64 * 64 {
                var fwdStairsHits = 0
                let dyStart = Int(Double(dh) * 0.34)
                let dyEnd = Int(Double(dh) * 0.92)
                let dxStart = Int(Double(dw) * 0.04)
                let dxEnd = Int(Double(dw) * 0.96)
                var dy = dyStart
                while dy < dyEnd {
                    let yNorm = (Double(dy) + 0.5) / Double(dh)
                    let sy = min(63, max(0, Int(yNorm * 64.0)))
                    let sRow = sy * 64
                    let dRow = dy * dw
                    let gBase = dGround1D[dy]
                    var dx = dxStart
                    while dx < dxEnd {
                        let xNorm = (Double(dx) + 0.5) / Double(dw)
                        let sx = min(63, max(0, Int(xNorm * 64.0)))
                        let isMinimapHUD = (xNorm <= 0.27 && yNorm >= 0.65)
                        if !isMinimapHUD && !dynMask[dRow + dx] && !isInSelfBodyMask(xNorm, yNorm) {
                            let cls = sem[sRow + sx]
                            // Sky (`2`) -> strictly ignore!
                            if cls != 2 {
                                let dNorm: Double
                                let latM: Double
                                let distM: Double
                                if hasDepth, let dArr = filteredDepth {
                                    dNorm = max(0.02, min(0.99, (Double(dArr[dRow + dx]) - Double(dMin)) / dSpan))
                                    let p = projectPixelMetric(dx: dx, dNorm: dNorm)
                                    latM = p.latM
                                    distM = p.distM
                                } else {
                                    let t = max(0.04, (yNorm - 0.38) / 0.60)
                                    dNorm = 0.0
                                    distM = max(0.5, min(28.0, 2.2 / t) - zEgoCamM * 0.45)
                                    latM = distM * (xNorm - 0.5) * 1.28
                                }
                                let groundRes = hasDepth ? (dNorm - gBase) : 0.10
                                if distM <= 12.0 && abs(latM) <= 12.0 {
                                    switch cls {
                                    case 21, 26, 60, 109, 113, 128:
                                        if waterPhysicalAllowed {
                                            updateCell(latM: latM, distM: distM, deltaLO: +0.95, kind: 3, now: now, preserveStairs: false)
                                            recordRayHit(latM: latM, distM: distM)
                                        }
                                    case 53, 59, 96, 121:
                                        updateCell(latM: latM, distM: distM, deltaLO: -0.90, kind: 4, now: now, preserveStairs: false)
                                        if xNorm >= 0.25 && xNorm <= 0.75 && yNorm >= 0.42 {
                                            fwdStairsHits += 1
                                        }
                                    case 6, 11, 52, 61:
                                        // Confirmed drivable road/sidewalk/bridge -> ALWAYS clear to BLANK free space!
                                        if groundRes < bevCfg.obstacleGroundResThresh * 0.85 {
                                            let clearDelta: Float = (distM <= 3.0 && groundRes < 0.045) ? -1.45 : -0.95
                                            updateCell(latM: latM, distM: distM, deltaLO: clearDelta, kind: 1, now: now, preserveStairs: true)
                                            recordRayFree(latM: latM, distM: distM)
                                        }
                                    case 9, 13, 29:
                                        // Flat grass/earth/field -> never stamp as red wall; register walkable free reach
                                        if groundRes < bevCfg.obstacleGroundResThresh * 0.85 {
                                            updateCell(latM: latM, distM: distM, deltaLO: -0.55, kind: 1, now: now, preserveStairs: true)
                                            recordRayFree(latM: latM, distM: distM)
                                        }
                                    case 32, 34, 38, 43, 87, 93, 4, 72:
                                        // Collidable roadside props (Fence/Railing/Sign/Pole/Streetlight/Tree) ONLY when protruding above road!
                                        if yNorm >= 0.38 && yNorm <= 0.88 && groundRes >= bevCfg.obstacleGroundResThresh {
                                            updateCell(latM: latM, distM: distM, deltaLO: +0.72, kind: 7, now: now, preserveStairs: true)
                                            recordRayHit(latM: latM, distM: distM)
                                        }
                                    case 20, 80, 83, 102:
                                        // Semantic vehicles: block free-space clearing rays, but DO NOT smear coarse 64x64 blobs
                                        // over crisp rigid vehicle rectangles from `worldVehicles`!
                                        if yNorm >= 0.40 && yNorm <= 0.88 && groundRes >= max(0.050, bevCfg.obstacleGroundResThresh * 0.78) {
                                            recordRayHit(latM: latM, distM: distM)
                                        }
                                    case 0, 1, 25, 48:
                                        // Solid Wall / Building ONLY when physically protruding above ground plane!
                                        // Allow upper-frame distant retaining walls (`yNorm >= 0.16`) on non-top-down frames
                                        // while keeping near-feet ground-shadow guard (`yNorm <= 0.74`, `distM >= 0.75`).
                                        let wallResMin = (distM < 2.2) ? (bevCfg.obstacleGroundResThresh * 1.45) : (bevCfg.obstacleGroundResThresh * 1.10)
                                        if !isTopDownAsphaltWallFP && yNorm >= 0.16 && yNorm <= 0.74 && distM >= 0.75 && groundRes >= wallResMin {
                                            updateCell(latM: latM, distM: distM, deltaLO: +0.55, kind: 2, now: now, preserveStairs: true)
                                            recordRayHit(latM: latM, distM: distM)
                                        }
                                    default:
                                        break
                                    }
                                }
                            }
                        }
                        dx += 3
                    }
                    dy += 3
                }
                if fwdStairsHits >= 4 {
                    stairsAheadDetected = true
                }
            }

            // 4c-2. Driving Horizon+SemSeg+Auto-Ego 3D Metric Fusion:
            // Reinforces occupancy grid while driving with IPM-calibrated vehicles (including YOLO-missed trucks!),
            // hard barriers/walls, roadside trees/bushes, water, and ego-unmasked drivable asphalt.
            if isDriving && !horizonSamples.isEmpty {
                for s in horizonSamples {
                    guard s.distM >= 0.4 && s.distM <= 12.0 && abs(s.latM) <= 11.5 else { continue }
                    switch s.kind {
                    case 6:
                        updateCell(latM: s.latM, distM: s.distM, deltaLO: +0.92, kind: 6, now: now, preserveStairs: false)
                        recordRayHit(latM: s.latM, distM: s.distM)
                    case 2:
                        updateCell(latM: s.latM, distM: s.distM, deltaLO: +0.72, kind: 2, now: now, preserveStairs: true)
                        recordRayHit(latM: s.latM, distM: s.distM)
                    case 7:
                        updateCell(latM: s.latM, distM: s.distM, deltaLO: +0.68, kind: 7, now: now, preserveStairs: true)
                        recordRayHit(latM: s.latM, distM: s.distM)
                    case 3:
                        if waterPhysicalAllowed {
                            updateCell(latM: s.latM, distM: s.distM, deltaLO: +0.90, kind: 3, now: now, preserveStairs: false)
                            recordRayHit(latM: s.latM, distM: s.distM)
                        }
                    case 1:
                        updateCell(latM: s.latM, distM: s.distM, deltaLO: -0.65, kind: 1, now: now, preserveStairs: true)
                        recordRayFree(latM: s.latM, distM: s.distM)
                    default:
                        break
                    }
                }
            }

            // 4d. 2D Polar Ray-Casting Free-Space Clearing with Hysteresis Protection (<0.06ms CPU):
            //     Bridge third-person ego-silhouette shadow in center rays ONLY when both flanking rays confirm clear open road
            //     and no real obstacle hit sits in front (never erases real walls!).
            if !isDriving {
                var bridgedFree = rayFreeReach
                let cStart = (numRayBins * 3) / 8
                let cEnd = (numRayBins * 5) / 8
                for b in cStart..<cEnd where rayFreeReach[b] < 1.2 && rayMinHitDist[b] >= 2.0 {
                    var lReach = 0.0
                    var rReach = 0.0
                    for step in 1...6 {
                        if b - step >= 0 && lReach == 0.0 && rayFreeReach[b - step] >= 1.8 { lReach = rayFreeReach[b - step] }
                        if b + step < numRayBins && rReach == 0.0 && rayFreeReach[b + step] >= 1.8 { rReach = rayFreeReach[b + step] }
                    }
                    if lReach >= 1.8 && rReach >= 1.8 {
                        bridgedFree[b] = min(min(lReach, rReach), rayMinHitDist[b])
                    }
                }
                rayFreeReach = bridgedFree
            }
            let rayClear = Float(bevCfg.rayClearStrength)
            if rayClear > 0.02 {
                for b in 0..<numRayBins {
                    let reach = min(rayMinHitDist[b] - 0.65, rayFreeReach[b])
                    guard reach >= 0.85 else { continue }
                    let ang = -rayHalfFovRad + (Double(b) + 0.5) * (2.0 * rayHalfFovRad / Double(numRayBins))
                    let sA = sin(ang), cA = cos(ang)
                    // Start clearing from r = 0.25m (no 0..0.75m blind deadzone around ego feet!)
                    var r = 0.25
                    while r <= reach {
                        let lx = r * sA
                        let dz = r * cA
                        if let idx = coordsToIndex(latM: lx, distM: dz) {
                            var c = grid[idx]
                            let isFreshThisFrame = (now - c.lastUpdated) < 0.015
                            let isActiveRedWall = (c.kind == 5 && now <= c.redWallUntil)
                            if !isFreshThisFrame && !isActiveRedWall {
                                // Schmitt-Trigger Hysteresis: confirmed walls/buildings & water resist single-frame shimmer,
                                // while deep sightline penetration (>=1.4m clear road behind cell) clears stale road ghosts!
                                let isDeepPenetration = (reach - r) >= 1.4 && abs(ang) <= (28.0 * Double.pi / 180.0)
                                let isNearClearCorridor = (r <= 1.25 && (reach - r) >= 0.60)
                                let isStableObj = (c.publishedKind == 2 && c.confirmHits >= 3) || (c.publishedKind == 3 && c.confirmHits >= 2)
                                let effClear: Float = (isDeepPenetration || isNearClearCorridor)
                                    ? (rayClear * 0.90)
                                    : (isStableObj ? (rayClear * 0.25) : (c.publishedKind == 6 ? rayClear * 0.55 : rayClear))
                                c.logOdds = max(-3.0, c.logOdds - effClear)
                                if c.logOdds <= 0.28 {
                                    if c.kind == 2 || c.kind == 4 || c.kind == 6 || c.kind == 7 || c.kind == 8 {
                                        c.kind = (c.logOdds <= -0.3) ? 1 : 0
                                        c.publishedKind = (c.logOdds <= -0.6) ? 1 : 0
                                        c.confirmHits = 0
                                    }
                                }
                                grid[idx] = c
                            }
                        }
                        r += Self.cellM
                    }
                }
            }

            // 4e. Physical Self-Footprint Axiom (Walking):
            //     A cell the character is physically standing inside right now (within ego body radius 0.38m)
            //     cannot be a penetrable static RED obstacle (kind 2) unless physically blocked (kind 5) or water (kind 3).
            if !isDriving {
                for dyCell in -1...1 {
                    for dxCell in -1...1 {
                        let latM = Double(dxCell) * Self.cellM
                        let distM = Double(dyCell) * Self.cellM
                        if hypot(latM, distM) <= 0.38, let idx = coordsToIndex(latM: latM, distM: distM) {
                            var c = grid[idx]
                            if c.kind == 2 || c.publishedKind == 2 {
                                c.kind = 1
                                c.publishedKind = 0
                                c.logOdds = min(c.logOdds, -0.5)
                                c.confirmHits = 0
                                grid[idx] = c
                            }
                        }
                    }
                }
            }

            // 5. Unclimbable RED Wall Detection & Persistent Memory (with Dual Physical Evidence Gate!):
            //    NEVER stamp a phantom air-wall across open grass/asphalt solely from noisy minimap VO < 0.32m/s or
            //    unvalidated parking-lot DEPTH_WALL blobs! Requires BOTH forward stall (>=0.9s) AND validated wall ahead (<=3.0m)!
            let hasFrontDepthEvidence = (validatedFrontWallDistM != nil) || traversability.wallBlockScore >= 0.65
            let attemptingPush = movingForward && hasFrontDepthEvidence && ((voValid && measSpeedMps < 0.32) || traversability.wallBlockScore >= 0.65)
            if attemptingPush {
                if blockedSince <= 0 { blockedSince = now }
            } else {
                blockedSince = 0
            }
            let isPhysicallyBlocked = (blockedSince > 0 && (now - blockedSince) >= 0.90) || traversability.wallBlockScore >= 0.75

            if isPhysicallyBlocked {
                if !stairsAheadDetected {
                    let wallDistM: Double = validatedFrontWallDistM ?? (isDriving ? 2.25 : 1.25)
                    for lat in stride(from: -1.0, through: 1.0, by: 0.25) {
                        stampRedWall(latM: lat, distM: wallDistM, now: now, ttlSec: 30.0)
                    }
                }
            }

            // 6. Compute Multi-Ray Bird's-Eye Detour Path (avoids RED walls & BLUE water, prefers GREEN stairs & open road!)
            let (detourActive, detourSteerX, detourPath, detourReason) = computeDetour(
                stairsAhead: stairsAheadDetected,
                isBlocked: isPhysicallyBlocked
            )

            // 6b. Short-Term Goal Loop (25cm Grid BFS strictly avoiding RED walls & BLUE water, routing through BLANK walkable cells!)
            var stgActive = false
            var stgLabel = ""
            var stgLatM = 0.0
            var stgDistM = 0.0
            var stgSteerX = 0.0
            var stgPath: [[Double]] = []
            if let goal = shortTermGoal, hypot(goal.latM, goal.distM) <= 11.8 {
                stgActive = true
                stgLabel = goal.label
                stgLatM = goal.latM
                stgDistM = goal.distM
                let plan = planSafeWalkPath(targetLatM: goal.latM, targetDistM: goal.distM, now: now)
                stgPath = plan.path
                stgSteerX = plan.steerX
            }

            // 7. Adaptive Fine-Grained Export Window from 96x96 (±12.0m @ 25cm/cell) Memory Grid:
            //    - Walking: center 48x48 @ 0.25m/cell (±6.0m crisp 25cm 360° surrounding map for walk debugging!)
            //    - Driving: full 48x48 @ 0.50m/cell (±12.0m full road corridor with conservative max-threat 2x2 pooling)
            let outN: Int = 48
            let outCellM: Double = isDriving ? (Self.cellM * 2.0) : Self.cellM
            var sliced = [UInt8](repeating: 0, count: outN * outN)
            var redCnt = 0
            var waterCnt = 0
            var stairsCnt = 0

            // 7a. Schmitt-Trigger Two-Threshold Hysteresis Publication Pass on the 96x96 World Grid (<0.12ms):
            //     RISE requires strong evidence (logOdds >= 1.50 for walls, >= 1.25 for cars/water);
            //     FALL requires clear counter-evidence (logOdds <= 0.30) -> wide 1.20 deadband kills A->B->A shimmer!
            for gy in 0..<Self.N {
                let rowOff = gy * Self.N
                for gx in 0..<Self.N {
                    let i = rowOff + gx
                    var c = grid[i]
                    if c.kind == 5 && now <= c.redWallUntil {
                        c.publishedKind = 5
                    } else if c.kind == 4 && c.logOdds < 1.2 && (now - c.lastUpdated) < 12.0 {
                        c.publishedKind = 4
                    } else if c.kind == 3 {
                        if c.logOdds >= 1.20 { c.publishedKind = 3 }
                        else if c.logOdds <= 0.25 { c.publishedKind = 0 }
                    } else if c.kind == 6 {
                        if c.logOdds >= 1.15 { c.publishedKind = 6 }
                        else if c.logOdds <= 0.25 { c.publishedKind = 0 }
                    } else if c.kind == 8 {
                        // Require >=2-frame confirmation for pedestrians so 1-frame shadow/car-reflection blips NEVER turn purple!
                        if c.logOdds >= 1.50 && c.confirmHits >= 2 { c.publishedKind = 8 }
                        else if c.logOdds <= 0.25 { c.publishedKind = 0 }
                    } else if c.kind == 7 {
                        if c.logOdds >= 1.25 && (c.confirmHits >= 2 || c.logOdds >= 1.65) { c.publishedKind = 7 }
                        else if c.logOdds <= 0.30 { c.publishedKind = (c.logOdds <= -0.60 ? 1 : 0) }
                    } else if c.kind == 2 {
                        if c.logOdds >= 1.45 && (c.confirmHits >= 2 || c.logOdds >= 1.85) { c.publishedKind = 2 }
                        else if c.logOdds <= 0.30 { c.publishedKind = (c.logOdds <= -0.60 ? 1 : 0) }
                    } else if c.logOdds <= -0.60 {
                        c.publishedKind = 1
                    } else if c.publishedKind != 0 && c.logOdds <= 0.30 {
                        c.publishedKind = 0
                    }
                    grid[i] = c
                }
            }

            @inline(__always)
            func resolveCellKind(_ c: GridCell, gx: Int = -1, gy: Int = -1) -> UInt8 {
                let pk = c.publishedKind
                if pk == 5 && now <= c.redWallUntil { return 5 }
                if pk == 2 {
                    // Real static walls/buildings are spatially contiguous (>=1 same-type RED wall neighbor);
                    // eliminates isolated 25cm phantom speck dots leaking into narrow gaps between parked cars!
                    if hasRedWallNeighbor(gx: gx, gy: gy) && (c.confirmHits >= 2 || c.logOdds >= 1.65) { return 2 }
                    return 0
                }
                if pk == 7 {
                    if c.confirmHits >= 2 || c.logOdds >= 1.65 || hasNeighborSupport(gx: gx, gy: gy) { return 7 }
                    return 0
                }
                return pk
            }

            @inline(__always)
            func hasRedWallNeighbor(gx: Int, gy: Int) -> Bool {
                guard gx >= 1 && gx < Self.N - 1 && gy >= 1 && gy < Self.N - 1 else { return true }
                let offsets = [-Self.N - 1, -Self.N, -Self.N + 1, -1, 1, Self.N - 1, Self.N, Self.N + 1]
                let base = gy * Self.N + gx
                var redNeighbors = 0
                var orthoRedNeighbors = 0
                var carNeighbors = 0
                for off in offsets {
                    let nc = grid[base + off]
                    if (nc.publishedKind == 2 || nc.kind == 5) && (nc.logOdds >= 0.85 || nc.kind == 5) {
                        redNeighbors += 1
                        if off == -1 || off == 1 || off == -Self.N || off == Self.N { orthoRedNeighbors += 1 }
                    } else if nc.publishedKind == 6 {
                        carNeighbors += 1
                    }
                }
                // Car-edge bleeding guard & isolated 25cm speck rejection:
                // Real walls form contiguous 4-connected segments (>=1 orthogonal red neighbor or >=2 diagonal red neighbors)
                if carNeighbors >= 2 && redNeighbors < 2 { return false }
                return orthoRedNeighbors >= 1 || redNeighbors >= 2
            }

            @inline(__always)
            func hasNeighborSupport(gx: Int, gy: Int) -> Bool {
                guard gx >= 1 && gx < Self.N - 1 && gy >= 1 && gy < Self.N - 1 else { return true }
                let offsets = [-Self.N - 1, -Self.N, -Self.N + 1, -1, 1, Self.N - 1, Self.N, Self.N + 1]
                let base = gy * Self.N + gx
                for off in offsets {
                    let nc = grid[base + off]
                    if nc.logOdds >= 0.75 || nc.kind == 5 { return true }
                }
                return false
            }

            @inline(__always)
            func kindPriority(_ k: UInt8) -> Int {
                switch k {
                case 5: return 8
                case 3: return 7
                case 8: return 6
                case 6: return 5
                case 2: return 4
                case 7: return 3
                case 4: return 2
                case 1: return 1
                default: return 0
                }
            }

            let outHalf = Double(outN) * 0.5
            if isDriving {
                // Driving (±12m @ 50cm/cell): conservative max-threat 2x2 sub-sampling in ego-centric frame -> world grid!
                for ry in 0..<outN {
                    let baseDist = (outHalf - (Double(ry) + 0.5)) * outCellM
                    for rx in 0..<outN {
                        let baseLat = ((Double(rx) + 0.5) - outHalf) * outCellM
                        var bestK: UInt8 = 0
                        var bestP = 0
                        for subY in 0..<2 {
                            let dOff = (subY == 0 ? 0.125 : -0.125)
                            for subX in 0..<2 {
                                let lOff = (subX == 0 ? -0.125 : 0.125)
                                if let (gx, gy) = coordsToWorldGridXY(latM: baseLat + lOff, distM: baseDist + dOff) {
                                    let k = resolveCellKind(grid[gy * Self.N + gx], gx: gx, gy: gy)
                                    let p = kindPriority(k)
                                    if p > bestP {
                                        bestP = p
                                        bestK = k
                                    }
                                }
                            }
                        }
                        sliced[ry * outN + rx] = bestK
                        if bestK == 5 || bestK == 2 { redCnt += 1 }
                        else if bestK == 3 { waterCnt += 1 }
                        else if bestK == 4 { stairsCnt += 1 }
                    }
                }
            } else {
                // Walking (±6m @ 25cm/cell): single-pass crisp sampling from lossless world-anchored grid!
                for ry in 0..<outN {
                    let distM = (outHalf - (Double(ry) + 0.5)) * outCellM
                    for rx in 0..<outN {
                        let latM = ((Double(rx) + 0.5) - outHalf) * outCellM
                        var effKind: UInt8 = 0
                        if let (gx, gy) = coordsToWorldGridXY(latM: latM, distM: distM) {
                            effKind = resolveCellKind(grid[gy * Self.N + gx], gx: gx, gy: gy)
                        }
                        sliced[ry * outN + rx] = effKind
                        if effKind == 5 || effKind == 2 { redCnt += 1 }
                        else if effKind == 3 { waterCnt += 1 }
                        else if effKind == 4 { stairsCnt += 1 }
                    }
                }
            }

            // 7b. Measure TRUE World-Frame Stability (`worldFlipRate` & 3-frame A->B->A `worldOscRate`)
            //     and export compact world-occupied coords for exact 360° loop-closure verification!
            var flippedCells = 0
            var activeWorldCells = 0
            var oscCells = 0
            var oscActive = 0
            var worldOccSparse: [[Int]] = []
            worldOccSparse.reserveCapacity(180)
            for gy in 0..<Self.N {
                let rowOff = gy * Self.N
                for gx in 0..<Self.N {
                    let i = rowOff + gx
                    let pk = grid[i].publishedKind
                    let occNow = (pk == 2 || pk == 3 || pk == 5 || pk == 6 || pk == 7 || pk == 8)
                    if occNow {
                        worldOccSparse.append([gx, gy, Int(pk)])
                    }
                    let wasOcc = prevOccupiedMask[i]
                    let was2Occ = prev2OccupiedMask[i]
                    if occNow || wasOcc {
                        activeWorldCells += 1
                        if occNow != wasOcc { flippedCells += 1 }
                    }
                    if occNow || wasOcc || was2Occ {
                        oscActive += 1
                        if (was2Occ == occNow) && (wasOcc != occNow) { oscCells += 1 }
                    }
                    prev2OccupiedMask[i] = wasOcc
                    prevOccupiedMask[i] = occNow
                }
            }
            let worldFlipRate: Double = activeWorldCells > 0 ? (Double(flippedCells) / Double(activeWorldCells)) : 0.0
            let worldOscRate: Double = oscActive > 0 ? (Double(oscCells) / Double(oscActive)) : 0.0
            let structuredObjects = extractAndTrackFootprints(now: now)

            let snap = OccupancyGridSnapshot(
                timestamp: now,
                gridSize: outN,
                cellSizeM: outCellM,
                cells: sliced,
                voValid: voValid,
                voConfidence: voConf,
                voSpeedMps: measSpeedMps,
                voYawRateDegPerSec: smoothedYawRateDegS,
                isPhysicallyBlocked: isPhysicallyBlocked,
                redWallCount: redCnt,
                waterCellCount: waterCnt,
                stairsCellCount: stairsCnt,
                stairsAhead: stairsAheadDetected,
                detourActive: detourActive,
                detourSteerX: detourSteerX,
                detourPath: detourPath,
                detourReasonZh: detourReason,
                shortTermGoalActive: stgActive,
                shortTermGoalLabel: stgLabel,
                shortTermGoalLatM: stgLatM,
                shortTermGoalDistM: stgDistM,
                shortTermGoalSteerX: stgSteerX,
                shortTermGoalPath: stgPath,
                objects: structuredObjects,
                egoYawDeg: egoYawRad * 180.0 / Double.pi,
                worldFlipRate: worldFlipRate,
                worldOscRate: worldOscRate,
                worldOccupiedSparse: worldOccSparse
            )
            lastSnapshot = snap
            return snap
        }
    }

    // MARK: - Short-Term Goal 25cm Grid BFS Path Planner (Strictly Avoids RED Walls & BLUE Water!)

    private func planSafeWalkPath(targetLatM: Double, targetDistM: Double, now: TimeInterval) -> (path: [[Double]], steerX: Double) {
        // Coarse 48x48 (0.50m/cell, ±12m) BFS from center (24,24) to target cell -> <0.20ms, zero allocation spike!
        let gN = 48
        let half = 24.0
        let stepM = 0.50
        let sx = 24, sy = 24
        let tx = max(1, min(gN - 2, Int(floor(targetLatM / stepM + half))))
        let ty = max(1, min(gN - 2, Int(floor(half - targetDistM / stepM))))

        // Build blocked mask in ego-centric 48x48 (0.50m/cell, ±12m) by querying the lossless world-anchored grid!
        var blocked = [Bool](repeating: false, count: gN * gN)
        for ry in 0..<gN {
            let baseDist = (half - (Double(ry) + 0.5)) * stepM
            for rx in 0..<gN {
                // Keep ego footprint and immediate target interaction halo passable so goal is reachable
                if abs(rx - sx) <= 1 && abs(ry - sy) <= 1 { continue }
                if abs(rx - tx) <= 2 && abs(ry - ty) <= 2 { continue }
                let baseLat = ((Double(rx) + 0.5) - half) * stepM
                var hitBlock = false
                outer: for subY in 0..<2 {
                    let dOff = (subY == 0 ? 0.125 : -0.125)
                    for subX in 0..<2 {
                        let lOff = (subX == 0 ? -0.125 : 0.125)
                        if let idx = coordsToIndex(latM: baseLat + lOff, distM: baseDist + dOff) {
                            let c = grid[idx]
                            let isRedWall = (c.kind == 5 && now <= c.redWallUntil) || (c.kind == 2 && c.logOdds >= 1.05)
                            let isWater = (c.kind == 3 && c.logOdds > 1.0)
                            if isRedWall || isWater {
                                hitBlock = true
                                break outer
                            }
                        }
                    }
                }
                blocked[ry * gN + rx] = hitBlock
            }
        }

        let startIdx = sy * gN + sx
        let goalIdx = ty * gN + tx
        var parent = [Int](repeating: -1, count: gN * gN)
        var visited = [Bool](repeating: false, count: gN * gN)
        var queue = [Int]()
        queue.reserveCapacity(512)
        visited[startIdx] = true
        queue.append(startIdx)
        var qHead = 0
        var bestNode = startIdx
        var bestDistSq = (tx - sx) * (tx - sx) + (ty - sy) * (ty - sy)
        let dirs = [(0, -1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, 1)]

        while qHead < queue.count && qHead < 1400 {
            let cur = queue[qHead]
            qHead += 1
            if cur == goalIdx {
                bestNode = cur
                break
            }
            let cx = cur % gN
            let cy = cur / gN
            for (dx, dy) in dirs {
                let nx = cx + dx, ny = cy + dy
                guard nx >= 0 && nx < gN && ny >= 0 && ny < gN else { continue }
                let nIdx = ny * gN + nx
                guard !visited[nIdx] && !blocked[nIdx] else { continue }
                visited[nIdx] = true
                parent[nIdx] = cur
                queue.append(nIdx)
                let dSq = (nx - tx) * (nx - tx) + (ny - ty) * (ny - ty)
                if dSq < bestDistSq {
                    bestDistSq = dSq
                    bestNode = nIdx
                }
            }
        }

        var revPts: [[Double]] = []
        var trace = bestNode
        var guardLim = 0
        while trace != -1 && guardLim < 80 {
            let gx = trace % gN
            let gy = trace / gN
            revPts.append([((Double(gx) + 0.5) - half) * stepM, (half - (Double(gy) + 0.5)) * stepM])
            if trace == startIdx { break }
            trace = parent[trace]
            guardLim += 1
        }
        let pathPts = Array(revPts.reversed())
        // Lookahead 2-4 cells ahead (1.0..2.0m) along the wall-avoiding blank-cell path for smooth steering!
        let wp = pathPts.count > 3 ? pathPts[3] : (pathPts.last ?? [targetLatM, targetDistM])
        let angRad = atan2(wp[0], wp[1]) // -pi..+pi (+ = right, - = left)
        let steerX = max(-1.0, min(1.0, angRad / (Double.pi * 0.45)))
        return (pathPts, steerX)
    }

    // MARK: - Grid Operations

    @inline(__always)
    private func coordsToWorldGridXY(latM: Double, distM: Double) -> (gx: Int, gy: Int)? {
        // Transform ego-relative (latM, distM) -> world-anchored (wx, wy) relative to grid origin
        let wx = egoSubX + latM * egoCosYaw + distM * egoSinYaw
        let wy = egoSubY - latM * egoSinYaw + distM * egoCosYaw
        let gx = Int(floor(wx / Self.cellM + Self.halfN))
        let gy = Int(floor(Self.halfN - wy / Self.cellM))
        guard gx >= 0 && gx < Self.N && gy >= 0 && gy < Self.N else { return nil }
        return (gx, gy)
    }

    @inline(__always)
    private func coordsToIndex(latM: Double, distM: Double) -> Int? {
        guard let (gx, gy) = coordsToWorldGridXY(latM: latM, distM: distM) else { return nil }
        return gy * Self.N + gx
    }

    private func updateCell(latM: Double, distM: Double, deltaLO: Float, kind: UInt8, now: TimeInterval, preserveStairs: Bool) {
        guard let idx = coordsToIndex(latM: latM, distM: distM) else { return }
        var c = grid[idx]
        // Never overwrite a fresh unclimbable RED wall with generic obstacle/free noise unless it's verified STAIRS!
        if c.kind == 5 && now <= c.redWallUntil && kind != 4 {
            return
        }
        if preserveStairs && c.kind == 4 && (now - c.lastUpdated) < 4.0 && kind != 3 {
            return
        }
        // Physical law: if a live vehicle (kind 6) currently occupies a cell, it CANNOT be a permanent static wall (kind 2)!
        if kind == 6 && c.kind == 2 {
            c.kind = 6
            c.confirmHits = 1
        }
        // Conversely, low-res semantic wall (kind 2) must not immediately overwrite a live vehicle cell!
        if kind == 2 && c.kind == 6 && (now - c.lastUpdated) < 1.0 {
            return
        }
        // Hysteresis stability lock: dampen minor negative noise on confirmed walls,
        // but allow strong direct close-range road clearing (deltaLO <= -1.2) to clear stale ghosts swiftly!
        let effDelta: Float = (deltaLO < 0 && deltaLO > -1.2 && c.kind == 2 && c.confirmHits >= 4) ? (deltaLO * 0.45) : deltaLO
        // Clamp generic static obstacle logOdds to 2.8 (only verified physical crash red walls `kind==5` hold 5.0)
        // so confirmed walls stay rock-solid against flicker while stale ghosts clear in 2-3 frames once confirmed road!
        let maxLO: Float = (kind == 2 || c.kind == 2) ? 2.8 : 5.0
        c.logOdds = max(-4.0, min(maxLO, c.logOdds + effDelta))
        if deltaLO > 0 && (kind == 2 || kind == 6 || kind == 7 || kind == 8) {
            if c.confirmHits < 250 { c.confirmHits &+= 1 }
        } else if c.logOdds < 0.2 {
            c.confirmHits = 0
        }
        if kind == 4 || kind == 3 {
            c.kind = kind
        } else if c.kind != 4 && c.kind != 3 {
            if c.logOdds >= 0.6 {
                if kind == 6 || kind == 7 || kind == 8 || kind == 2 {
                    c.kind = kind
                } else {
                    c.kind = 2
                }
            } else if c.logOdds <= -0.3 {
                c.kind = 1
            }
        }
        c.lastUpdated = now
        grid[idx] = c
    }

    private func stampRedWall(latM: Double, distM: Double, now: TimeInterval, ttlSec: TimeInterval) {
        guard let idx = coordsToIndex(latM: latM, distM: distM) else { return }
        var c = grid[idx]
        if c.kind == 4 && (now - c.lastUpdated) < 3.0 { return } // Stairs override!
        c.kind = 5
        c.logOdds = 5.0
        c.redWallUntil = now + ttlSec
        c.lastUpdated = now
        grid[idx] = c
    }

    /// Exact integer-cell shift of the world-anchored 96x96 grid (100% LOSSLESS — zero rotation resampling blur!).
    private func shiftWorldGridInteger(shiftX: Int, shiftY: Int, now: TimeInterval) {
        let n = Self.N
        for gy in 0..<n {
            let oy = gy - shiftY
            let rowOff = gy * n
            if oy < 0 || oy >= n {
                for gx in 0..<n { scratchGrid[rowOff + gx] = GridCell() }
                continue
            }
            let srcRowOff = oy * n
            for gx in 0..<n {
                let ox = gx + shiftX
                if ox >= 0 && ox < n {
                    var src = grid[srcRowOff + ox]
                    if src.kind == 5 && now > src.redWallUntil {
                        src.kind = 2
                        src.logOdds = 2.5
                    } else if src.kind != 5 {
                        src.logOdds *= 0.998
                    }
                    scratchGrid[rowOff + gx] = src
                } else {
                    scratchGrid[rowOff + gx] = GridCell()
                }
            }
        }
        swap(&grid, &scratchGrid)
        // Shift prevOccupiedMask, prev2OccupiedMask & trackedFootprints by exact integer cells so stability metrics stay 100% world-locked!
        var nextMask = [Bool](repeating: false, count: n * n)
        var nextMask2 = [Bool](repeating: false, count: n * n)
        for gy in 0..<n {
            let oy = gy - shiftY
            guard oy >= 0 && oy < n else { continue }
            let rowOff = gy * n
            let srcRowOff = oy * n
            for gx in 0..<n {
                let ox = gx + shiftX
                if ox >= 0 && ox < n {
                    nextMask[rowOff + gx] = prevOccupiedMask[srcRowOff + ox]
                    nextMask2[rowOff + gx] = prev2OccupiedMask[srcRowOff + ox]
                }
            }
        }
        prevOccupiedMask = nextMask
        prev2OccupiedMask = nextMask2
        let dxM = Double(shiftX) * Self.cellM
        let dyM = Double(shiftY) * Self.cellM
        for i in 0..<worldVehicles.count {
            worldVehicles[i].worldX -= dxM
            worldVehicles[i].worldY -= dyM
        }
        for i in 0..<walkedTrailWorld.count {
            walkedTrailWorld[i].x -= dxM
            walkedTrailWorld[i].y -= dyM
        }
        walkedTrailWorld.removeAll { hypot($0.x, $0.y) > 13.5 }
        for i in 0..<trackedFootprints.count {
            trackedFootprints[i].worldX -= dxM
            trackedFootprints[i].worldY -= dyM
        }
    }

    // MARK: - BEV v3: Structured World-Locked Building & Vehicle OBB Extraction (<0.25ms CPU)

    /// Extracts true-scale oriented bounding boxes (OBBs) for vehicles (`CAR/VAN/TRUCK/MOTO`) and buildings/walls
    /// (`BUILDING/WALL`) directly on the lossless 25cm world-anchored grid, with cross-frame world-space EMA tracking!
    private func extractAndTrackFootprints(now: TimeInterval) -> [BEVFootprintObject] {
        let n = Self.N
        let half = Self.halfN
        let cm = Self.cellM
        var visited = [Bool](repeating: false, count: n * n)
        var detected: [(isVeh: Bool, cat: String, wx: Double, wy: Double, wM: Double, lM: Double, yawRad: Double, cnt: Int)] = []

        @inline(__always)
        func cellClusterGroup(_ idx: Int) -> Int {
            let pk = grid[idx].publishedKind
            // Vehicles are now exported directly from `worldVehicles` (crisp non-deforming rigid rectangles!)
            if pk == 5 || pk == 2 { return 2 } // Building/Wall cluster
            return 0
        }

        var queue: [Int] = []
        queue.reserveCapacity(256)
        var ptsX: [Double] = []
        var ptsY: [Double] = []
        ptsX.reserveCapacity(128)
        ptsY.reserveCapacity(128)

        for sy in 1..<(n - 1) {
            let rowOff = sy * n
            for sx in 1..<(n - 1) {
                let startIdx = rowOff + sx
                guard !visited[startIdx] else { continue }
                let grp = cellClusterGroup(startIdx)
                guard grp != 0 else { continue }

                // BFS connected component (vehicles bridge 1-cell gaps so occluded cars stay a single crisp box!)
                visited[startIdx] = true
                queue.removeAll(keepingCapacity: true)
                ptsX.removeAll(keepingCapacity: true)
                ptsY.removeAll(keepingCapacity: true)
                queue.append(startIdx)
                var qh = 0
                let radius = (grp == 1) ? 2 : 1

                while qh < queue.count && ptsX.count < 260 {
                    let cur = queue[qh]
                    qh += 1
                    let cx = cur % n
                    let cy = cur / n
                    ptsX.append(((Double(cx) + 0.5) - half) * cm)
                    ptsY.append((half - (Double(cy) + 0.5)) * cm)
                    for dy in -radius...radius {
                        let ny = cy + dy
                        guard ny >= 1 && ny < n - 1 else { continue }
                        let nRow = ny * n
                        for dx in -radius...radius {
                            if dx == 0 && dy == 0 { continue }
                            let nx = cx + dx
                            guard nx >= 1 && nx < n - 1 else { continue }
                            let ni = nRow + nx
                            if !visited[ni] && cellClusterGroup(ni) == grp {
                                visited[ni] = true
                                queue.append(ni)
                            }
                        }
                    }
                }

                let cnt = ptsX.count
                // Minimum physical footprint area: vehicles >= 6 cells (0.37m²), buildings/walls >= 8 cells (0.50m²)
                // Eliminates tiny scattered noise boxes so the BEV stays crisp like a real CAD floorplan!
                guard (grp == 1 && cnt >= 6) || (grp == 2 && cnt >= 8) else { continue }

                // Compute centroid + 2x2 covariance PCA major axis in world meters
                var mx = 0.0, my = 0.0
                for i in 0..<cnt { mx += ptsX[i]; my += ptsY[i] }
                mx /= Double(cnt); my /= Double(cnt)

                var cxx = 0.0, cxy = 0.0, cyy = 0.0
                for i in 0..<cnt {
                    let dx = ptsX[i] - mx, dy = ptsY[i] - my
                    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy
                }
                let majorAng = 0.5 * atan2(2.0 * cxy, cxx - cyy) // radians from +X (East) toward +Y (North)
                let ux = cos(majorAng), uy = sin(majorAng)       // major axis unit vector
                let vx = -uy, vy = ux                            // minor axis unit vector

                var uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9
                for i in 0..<cnt {
                    let dx = ptsX[i] - mx, dy = ptsY[i] - my
                    let u = dx * ux + dy * uy
                    let v = dx * vx + dy * vy
                    if u < uMin { uMin = u }; if u > uMax { uMax = u }
                    if v < vMin { vMin = v }; if v > vMax { vMax = v }
                }
                let obsLen = max(0.50, (uMax - uMin) + cm)
                let obsWid = max(0.35, (vMax - vMin) + cm)
                let uMid = 0.5 * (uMin + uMax)
                let vMid = 0.5 * (vMin + vMax)
                var centerWx = mx + uMid * ux + vMid * vx
                var centerWy = my + uMid * uy + vMid * vy

                // Convert world PCA major axis (0 along +X) to bearing-style worldYawRad (0 along +Y North, +CW toward +X)
                var worldYawRad = atan2(ux, uy)
                // Normalize orientation into [-pi/2, +pi/2] since OBB is 180°-symmetric
                if worldYawRad > Double.pi * 0.5 { worldYawRad -= Double.pi }
                if worldYawRad < -Double.pi * 0.5 { worldYawRad += Double.pi }

                if grp == 1 {
                    // Vehicle physical prior completion (single-view camera sees front/side L-shape -> complete real car box AWAY from ego!)
                    let cat: String
                    let fitLen: Double
                    let fitWid: Double
                    if obsLen >= 5.5 {
                        cat = "TRUCK"
                        fitLen = min(8.8, max(obsLen, 6.2))
                        fitWid = min(2.60, max(obsWid, 2.25))
                    } else if obsLen >= 4.2 || obsWid >= 1.95 {
                        cat = "VAN"
                        fitLen = min(5.5, max(obsLen, 4.6))
                        fitWid = min(2.25, max(obsWid, 2.00))
                    } else if obsLen <= 1.55 && cnt <= 7 {
                        cat = "MOTO"
                        fitLen = max(1.8, min(2.2, obsLen))
                        fitWid = max(0.75, min(0.95, obsWid))
                    } else {
                        cat = "CAR"
                        fitLen = min(4.8, max(obsLen, 4.2))
                        fitWid = min(2.05, max(obsWid, 1.85))
                    }
                    // Push any completed width thickness AWAY from ego so the observed near bumper/door stays 100% flush!
                    let extraWid = max(0.0, fitWid - obsWid)
                    if extraWid > 0.15 {
                        let toObjX = centerWx - egoSubX
                        let toObjY = centerWy - egoSubY
                        let dotV = toObjX * vx + toObjY * vy
                        let signV: Double = dotV >= 0 ? 1.0 : -1.0
                        centerWx += vx * signV * (extraWid * 0.5)
                        centerWy += vy * signV * (extraWid * 0.5)
                    }
                    detected.append((true, cat, centerWx, centerWy, fitWid, fitLen, worldYawRad, cnt))
                } else {
                    // Building / Wall physical footprint (require >= 1.6m real span so tiny bush/curb specks never become fake walls!)
                    guard obsLen >= 1.6 else { continue }
                    let fitLen = min(18.0, obsLen)
                    let fitWid = min(10.0, max(0.55, obsWid))
                    let cat = (fitLen >= 3.2 && fitWid >= 1.1) || (cnt >= 16) ? "BUILDING" : "WALL"
                    detected.append((false, cat, centerWx, centerWy, fitWid, fitLen, worldYawRad, cnt))
                }
            }
        }

        // Cross-frame World-Space EMA Tracking with Spatial NMS Deduplication so every car/building is ONE crisp box!
        var matchedTrackIdx = Set<Int>()
        for det in detected {
            var bestIdx = -1
            var bestDist = det.isVeh ? 2.8 : 3.2
            for i in 0..<trackedFootprints.count {
                guard !matchedTrackIdx.contains(i), trackedFootprints[i].isVehicle == det.isVeh else { continue }
                let d = hypot(trackedFootprints[i].worldX - det.wx, trackedFootprints[i].worldY - det.wy)
                if d < bestDist {
                    bestDist = d
                    bestIdx = i
                }
            }
            if bestIdx >= 0 {
                matchedTrackIdx.insert(bestIdx)
                var tr = trackedFootprints[bestIdx]
                // Partial-Edge Occlusion Guard: if an already-locked car/building sits near the FOV edge
                // or suddenly loses >35% cells (cropped while panning), preserve its locked physical size!
                let dxE = det.wx - egoSubX, dyE = det.wy - egoSubY
                let latDet = dxE * egoCosYaw - dyE * egoSinYaw
                let distDet = dxE * egoSinYaw + dyE * egoCosYaw
                let atFovEdge = distDet > 0.4 && abs(atan2(latDet, distDet)) >= (24.0 * Double.pi / 180.0)
                let isPartialCrop = tr.hits >= 3 && (atFovEdge || det.cnt < Int(Double(tr.cellCount) * 0.65))
                let a = isPartialCrop ? 0.06 : (tr.hits >= 3 ? 0.14 : 0.35)
                let dimA = isPartialCrop ? 0.0 : (tr.hits >= 2 ? 0.08 : 0.24)
                tr.worldX = tr.worldX * (1.0 - a) + det.wx * a
                tr.worldY = tr.worldY * (1.0 - a) + det.wy * a
                if dimA > 0.0 {
                    tr.widthM = tr.widthM * (1.0 - dimA) + det.wM * dimA
                    tr.lengthM = tr.lengthM * (1.0 - dimA) + det.lM * dimA
                }
                var dAng = det.yawRad - tr.worldYawRad
                while dAng > Double.pi * 0.5 { dAng -= Double.pi }
                while dAng < -Double.pi * 0.5 { dAng += Double.pi }
                tr.worldYawRad += dAng * (isPartialCrop ? 0.04 : a)
                if tr.worldYawRad > Double.pi * 0.5 { tr.worldYawRad -= Double.pi }
                if tr.worldYawRad < -Double.pi * 0.5 { tr.worldYawRad += Double.pi }
                if !isPartialCrop {
                    tr.category = det.cat
                    tr.cellCount = max(det.cnt, (tr.cellCount * 3 + det.cnt) / 4)
                }
                tr.hits = min(100, tr.hits + 1)
                tr.lastSeen = now
                trackedFootprints[bestIdx] = tr
            } else {
                trackedFootprints.append(TrackedWorldFootprint(
                    id: nextFootprintId,
                    isVehicle: det.isVeh,
                    category: det.cat,
                    worldX: det.wx,
                    worldY: det.wy,
                    widthM: det.wM,
                    lengthM: det.lM,
                    worldYawRad: det.yawRad,
                    cellCount: det.cnt,
                    hits: 1,
                    lastSeen: now
                ))
                nextFootprintId += 1
            }
        }

        // Spatial NMS Merge: collapse overlapping duplicate boxes of the same class (keeps stronger/older locked ID!)
        trackedFootprints.sort { ($0.hits, $0.cellCount) > ($1.hits, $1.cellCount) }
        var deduped: [TrackedWorldFootprint] = []
        deduped.reserveCapacity(trackedFootprints.count)
        for tr in trackedFootprints {
            let mergeDist = tr.isVehicle ? 2.4 : 2.6
            let overlaps = deduped.contains { existing in
                existing.isVehicle == tr.isVehicle && hypot(existing.worldX - tr.worldX, existing.worldY - tr.worldY) < mergeDist
            }
            if !overlaps {
                deduped.append(tr)
            }
        }
        trackedFootprints = deduped

        // Expire out-of-range or stale footprints (in-FOV missing objects clear faster; off-screen 360° memory lasts 20s!)
        let fovHalf = 36.0 * Double.pi / 180.0
        let blindTTL = max(16.0, BEVTuningStore.shared.current.worldMemoryTTLSec)
        trackedFootprints.removeAll { tr in
            let dxW = tr.worldX - egoSubX
            let dyW = tr.worldY - egoSubY
            let dist = hypot(dxW, dyW)
            let latEgo = dxW * egoCosYaw - dyW * egoSinYaw
            let distEgo = dxW * egoSinYaw + dyW * egoCosYaw
            let inFOV = (distEgo > 1.0 && abs(atan2(latEgo, distEgo)) <= fovHalf)
            let ttl: TimeInterval = tr.isVehicle ? (inFOV ? 2.2 : blindTTL) : (inFOV ? 4.5 : blindTTL)
            return (now - tr.lastSeen) > ttl || dist > 13.5
        }

        // Transform world-locked rigid vehicles + building/wall footprints into current ego-centric BEV coordinates
        var out: [BEVFootprintObject] = []
        out.reserveCapacity(worldVehicles.count + trackedFootprints.count)
        for v in worldVehicles {
            let dxW = v.worldX - egoSubX
            let dyW = v.worldY - egoSubY
            let dist = hypot(dxW, dyW)
            guard v.hits >= 2 || dist <= 8.5 else { continue }
            let latEgo = dxW * egoCosYaw - dyW * egoSinYaw
            let distEgo = dxW * egoSinYaw + dyW * egoCosYaw
            var egoRelYawDeg = (v.worldYawRad - egoYawRad) * 180.0 / Double.pi
            while egoRelYawDeg > 90.0 { egoRelYawDeg -= 180.0 }
            while egoRelYawDeg < -90.0 { egoRelYawDeg += 180.0 }
            let conf = min(1.0, Double(v.hits) / 4.0)
            let estCells = Int((v.lengthM * v.widthM) / (Self.cellM * Self.cellM))
            out.append(BEVFootprintObject(
                id: 10000 + v.id,
                category: v.category,
                centerLatM: latEgo,
                centerDistM: distEgo,
                widthM: v.widthM,
                lengthM: v.lengthM,
                yawDeg: egoRelYawDeg,
                cellCount: estCells,
                confidence: conf,
                isLocked: v.hits >= 3,
                worldX: v.worldX,
                worldY: v.worldY
            ))
        }
        for tr in trackedFootprints where !tr.isVehicle {
            let dxW = tr.worldX - egoSubX
            let dyW = tr.worldY - egoSubY
            let latEgo = dxW * egoCosYaw - dyW * egoSinYaw
            let distEgo = dxW * egoSinYaw + dyW * egoCosYaw
            var egoRelYawDeg = (tr.worldYawRad - egoYawRad) * 180.0 / Double.pi
            while egoRelYawDeg > 90.0 { egoRelYawDeg -= 180.0 }
            while egoRelYawDeg < -90.0 { egoRelYawDeg += 180.0 }
            let conf = min(1.0, Double(tr.hits) / 4.0)
            out.append(BEVFootprintObject(
                id: tr.id,
                category: tr.category,
                centerLatM: latEgo,
                centerDistM: distEgo,
                widthM: tr.widthM,
                lengthM: tr.lengthM,
                yawDeg: egoRelYawDeg,
                cellCount: tr.cellCount,
                confidence: conf,
                isLocked: tr.hits >= 3,
                worldX: tr.worldX,
                worldY: tr.worldY
            ))
        }
        return out
    }

    // MARK: - BEV v3: Visual Horizon Panoramic Yaw Odometry (<0.20ms CPU, zero-parallax rotation lock!)

    private func estimateVisualHorizonYaw(pixelBuffer: CVPixelBuffer, pinholeScale: Double) -> (deltaYawDeg: Double, confidence: Double, isStatic: Bool)? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 320 && h >= 180 else { return nil }
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        // Extract 128-column horizontal profile across distant skyline & tree/building horizon (y: 14%..44%, x: 4%..96%)
        // Lowered band guarantees rich vertical architecture/tree features even under clear daytime blue skies!
        let stripW = 128
        let stripH = 12
        let xStart = Double(w) * 0.04
        let xSpan = Double(w) * 0.92
        let yStart = Double(h) * 0.14
        let ySpan = Double(h) * 0.30

        var lumaStrip = [Float](repeating: 0, count: stripW * stripH)
        for sy in 0..<stripH {
            let py = min(h - 1, Int(yStart + (Double(sy) + 0.5) * ySpan / Double(stripH)))
            let rowPtr = ptr.advanced(by: py * bpr)
            let outRow = sy * stripW
            for sx in 0..<stripW {
                let px = min(w - 1, Int(xStart + (Double(sx) + 0.5) * xSpan / Double(stripW)))
                let off = px * 4
                let luma = Float(Int(rowPtr[off]) * 29 + Int(rowPtr[off + 1]) * 150 + Int(rowPtr[off + 2]) * 77) / 256.0
                lumaStrip[outRow + sx] = luma
            }
        }
        // Horizontal derivative (illumination-invariant vertical edges of buildings, poles & trees!)
        var grad = [Float](repeating: 0, count: stripW * stripH)
        var energy: Double = 0.0
        for sy in 0..<stripH {
            let r = sy * stripW
            for sx in 1..<(stripW - 1) {
                let g = lumaStrip[r + sx + 1] - lumaStrip[r + sx - 1]
                grad[r + sx] = g
                energy += Double(g * g)
            }
        }
        // Pixel-Diff Zero-Motion Check: if textured skyline mean abs luma diff < 1.9, camera is 100% physically stationary!
        var meanAbsDiff: Double = 999.0
        if let prevL = prevHorizonLuma, prevL.count == lumaStrip.count {
            var sumD: Double = 0.0
            for i in 0..<lumaStrip.count { sumD += Double(abs(lumaStrip[i] - prevL[i])) }
            meanAbsDiff = sumD / Double(lumaStrip.count)
        }
        defer {
            prevHorizonGrad = grad
            prevHorizonLuma = lumaStrip
        }
        // Reject textureless synthetic uniform frames (e.g. grey minimap-only test frames)
        guard energy > 1200.0, let prev = prevHorizonGrad, prev.count == grad.count else {
            return nil
        }
        if meanAbsDiff < 1.9 {
            return (0.0, 1.0, true)
        }

        // Correlate curr[x] with prev[x + shift]: right turn (+yaw) shifts scene left -> curr[x] == prev[x + positive_shift]
        let maxShift = 36
        var scores = [Double](repeating: -1.0, count: maxShift * 2 + 1)
        var bestS = 0
        var bestVal = -1.0
        for s in -maxShift...maxShift {
            var dot = 0.0, nC = 0.0, nP = 0.0
            let x0 = max(1, 1 - s)
            let x1 = min(stripW - 1, stripW - 1 - s)
            for sy in 0..<stripH {
                let r = sy * stripW
                for sx in x0..<x1 {
                    let cv = Double(grad[r + sx])
                    let pv = Double(prev[r + sx + s])
                    dot += cv * pv
                    nC += cv * cv
                    nP += pv * pv
                }
            }
            let sc = (nC > 100.0 && nP > 100.0) ? (dot / sqrt(nC * nP)) : -1.0
            scores[s + maxShift] = sc
            if sc > bestVal {
                bestVal = sc
                bestS = s
            }
        }

        // Parabolic sub-pixel peak interpolation for <0.2° angular precision
        var subShift = Double(bestS)
        let idxBest = bestS + maxShift
        if idxBest > 0 && idxBest < scores.count - 1 {
            let yL = scores[idxBest - 1], yC = scores[idxBest], yR = scores[idxBest + 1]
            let denom = 2.0 * (yL - 2.0 * yC + yR)
            if abs(denom) > 1e-6 {
                let delta = max(-0.5, min(0.5, (yL - yR) / denom))
                subShift += delta
            }
        }
        let hfovDeg = 2.0 * atan(pinholeScale * 0.5) * 180.0 / Double.pi
        let degPerStripPx = (hfovDeg * 0.92) / Double(stripW)
        let deltaYawDeg = subShift * degPerStripPx
        return (deltaYawDeg, bestVal, false)
    }

    // MARK: - Multi-Ray Detour Planner (Red Walls & Water Avoidance + Stairs Preference)

    private func computeDetour(stairsAhead: Bool, isBlocked: Bool) -> (Bool, Double, [[Double]], String) {
        // Check straight-ahead corridor (dist 1.5..8.5m, lat -1.5..+1.5m) for red walls, water, or stairs
        var straightRed = 0
        var straightWater = 0
        var straightObs = 0
        var straightStairs = 0
        for d in stride(from: 1.5, through: 8.25, by: 0.75) {
            for lat in stride(from: -1.5, through: 1.5, by: 0.75) {
                guard let idx = coordsToIndex(latM: lat, distM: d) else { continue }
                let c = grid[idx]
                switch c.kind {
                case 5: straightRed += 1
                case 3: straightWater += 1
                case 4: straightStairs += 1
                case 2 where c.logOdds >= 1.2: straightObs += 1
                default: break
                }
            }
        }

        if stairsAhead || straightStairs >= 2 {
            // Stairs detected ahead -> clear to climb straight through!
            return (false, 0.0, [[0.0, 2.0], [0.0, 6.0], [0.0, 10.0]], "🪜 偵測樓梯/階梯可通行")
        }

        let needsDetour = isBlocked || straightRed >= 2 || straightWater >= 3 || straightObs >= 6
        guard needsDetour else {
            return (false, 0.0, [], "")
        }

        // Evaluate 13 candidate steering rays from -78° (hard left) to +78° (hard right)
        var bestAngleDeg = 0.0
        var bestScore = -1e9
        let angles: [Double] = [-78, -65, -52, -39, -26, -13, 0, 13, 26, 39, 52, 65, 78]
        for ang in angles {
            let rad = ang * Double.pi / 180.0
            let sA = sin(rad), cA = cos(rad)
            var score = -abs(ang) * 0.14 // Mild preference for minimal deviation
            var hitBarrier = false
            for step in 2...16 {
                let r = Double(step) * 0.9
                let lx = r * sA
                let dz = r * cA
                guard let idx = coordsToIndex(latM: lx, distM: dz) else { break }
                let c = grid[idx]
                if c.kind == 5 {
                    score -= hitBarrier ? 6.0 : 42.0 / max(1.0, r * 0.35)
                    hitBarrier = true
                } else if c.kind == 3 {
                    score -= hitBarrier ? 5.0 : 34.0 / max(1.0, r * 0.35)
                    hitBarrier = true
                } else if c.kind == 4 {
                    score += 18.0 // Actively seek stairs!
                } else if c.logOdds >= 1.0 {
                    score -= hitBarrier ? 2.5 : 14.0 / max(1.0, r * 0.4)
                    hitBarrier = true
                } else if c.logOdds <= -0.3 {
                    score += hitBarrier ? 0.5 : 3.2
                } else {
                    score += hitBarrier ? 0.0 : 1.0
                }
            }
            if score > bestScore {
                bestScore = score
                bestAngleDeg = ang
            }
        }

        let steer = max(-1.0, min(1.0, bestAngleDeg / 65.0))
        let rad = bestAngleDeg * Double.pi / 180.0
        var pts: [[Double]] = [[0.0, 1.0]]
        for step in 1...5 {
            let r = Double(step) * 2.6
            pts.append([r * sin(rad), max(0.5, r * cos(rad))])
        }
        let dirZh = bestAngleDeg < -8 ? "往左繞道" : (bestAngleDeg > 8 ? "往右繞道" : "直行通過")
        let causeZh: String
        if straightRed >= 2 || isBlocked {
            causeZh = "🟥 紅牆阻擋 → \(dirZh)"
        } else if straightWater >= 3 {
            causeZh = "🌊 水域阻擋 → \(dirZh)"
        } else {
            causeZh = "🧱 障礙繞行 → \(dirZh)"
        }
        return (true, steer, pts, causeZh)
    }

    // MARK: - Independent Physical Water Referee (Zero-Copy BGRA, < 0.25ms)

    /// Verifies whether physical water truly exists in the live GTA 6 frame, vetoing ADE20K water hallucinations on:
    /// 1. Shadowed asphalt, trees, overpasses, and dark monochrome screens
    /// 2. Bright cyan GPS navigation lines on the minimap
    /// 3. Blue-painted vertical building walls / garage doors (which also bleed through the translucent minimap!)
    /// 4. Elevated bridge / waterfront roadways while driving (road surface directly ahead is asphalt, not water)
    public static func evaluatePhysicalWaterReferee(
        pixelBuffer: CVPixelBuffer,
        isDriving: Bool
    ) -> (allowed: Bool, mmWaterPct: Double, gyGx: Double) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return (false, 0.0, 0.0)
        }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 320 && h >= 180 else { return (false, 0.0, 0.0) }
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        // 1. Scan GTA 6 bottom-left minimap (x: 2%..22%, y: 74%..95%) for true bay/canal water tint,
        //    strictly excluding bright cyan GPS route lines, dark shadow/cutscene frames, and bright white/blue wall bleed-through!
        let mmX0 = Int(Double(w) * 0.02)
        let mmX1 = Int(Double(w) * 0.22)
        let mmY0 = Int(Double(h) * 0.74)
        let mmY1 = Int(Double(h) * 0.95)
        var mmSeaHits = 0
        var mmTotal = 0
        var y = mmY0
        while y < mmY1 {
            let row = y * bpr
            var x = mmX0
            while x < mmX1 {
                let off = row + x * 4
                let b = Int(ptr[off + 0])
                let g = Int(ptr[off + 1])
                let r = Int(ptr[off + 2])
                mmTotal += 1
                let isGpsCyan = (g >= 180 && b >= 160 && r <= 125)
                    || ((g - r) >= 60 && (b - r) >= 40 && g >= 140)
                // Exclude GTA 6 1-5★ police wanted flashing deep-blue minimap strobe (saturated royal blue: B>>G)
                let isPoliceBlueStrobe = (b >= 155 && r <= 85 && (b - g) >= 24)
                if !isGpsCyan && !isPoliceBlueStrobe
                    && b >= 115 && b <= 200
                    && r >= 45 && r <= 136
                    && g >= 100 && g <= 185
                    && (b - r) >= 42 && (g - r) >= 26
                    && b >= (g - 4) {
                    mmSeaHits += 1
                }
                x += 2
            }
            y += 2
        }
        let mmWaterPct = mmTotal > 0 ? (Double(mmSeaHits) / Double(mmTotal)) : 0.0

        // 2. Compute horizontal vs vertical wave-ripple gradient ratio (gy / gx) and pool color on lower main viewport
        //    (x: 24%..92%, y: 52%..90%, avoiding the minimap).
        let rx0 = max(2, Int(Double(w) * 0.24))
        let rx1 = min(w - 2, Int(Double(w) * 0.92))
        let ry0 = max(2, Int(Double(h) * 0.52))
        let ry1 = min(h - 2, Int(Double(h) * 0.90))
        let strideStep = max(2, w / 320) // ~3px stride on 960x540 -> <0.15ms

        @inline(__always)
        func luma(_ px: Int, _ py: Int) -> Int {
            let o = py * bpr + px * 4
            return (Int(ptr[o + 0]) * 29 + Int(ptr[o + 1]) * 150 + Int(ptr[o + 2]) * 77) >> 8
        }

        var sumGx = 0.0
        var sumGy = 0.0
        var poolHits = 0
        var poolGx = 0.0
        var poolGy = 0.0
        var roiTotal = 0

        y = ry0
        while y < ry1 {
            let row = y * bpr
            var x = rx0
            while x < rx1 {
                let off = row + x * 4
                let b = Int(ptr[off + 0])
                let g = Int(ptr[off + 1])
                let r = Int(ptr[off + 2])
                let gx = Double(abs(luma(x + 1, y) - luma(x - 1, y)))
                let gy = Double(abs(luma(x, y + 1) - luma(x, y - 1)))
                sumGx += gx
                sumGy += gy
                roiTotal += 1
                if (b - r) > 34 && (g - r) > 18 && b > 120 && g > 105 && r < 155 {
                    poolHits += 1
                    poolGx += gx
                    poolGy += gy
                }
                x += strideStep
            }
            y += strideStep
        }
        let gyGx = sumGy / max(1.0, sumGx)
        let poolPct = roiTotal > 0 ? (Double(poolHits) / Double(roiTotal)) : 0.0
        let poolGyGx = poolHits >= 40 ? (poolGy / max(1.0, poolGx)) : 0.0

        var allowed = false
        if mmWaterPct >= 0.14 && gyGx >= 1.05 {
            allowed = true
        } else if mmWaterPct >= 0.06 && gyGx >= 1.55 {
            allowed = true
        } else if poolPct >= 0.06 && poolGyGx >= 1.70 {
            allowed = true
        }

        // 3. Bridge / Waterfront Highway protection while driving:
        //    When already driving on a roadway, minimap bay water next to a bridge must NOT turn dry bridge asphalt
        //    into a "water obstacle ahead" unless the forward driving corridor itself is physically blue/rippled water!
        if allowed && isDriving {
            let fx0 = max(2, Int(Double(w) * 0.34))
            let fx1 = min(w - 2, Int(Double(w) * 0.66))
            let fy0 = max(2, Int(Double(h) * 0.62))
            let fy1 = min(h - 2, Int(Double(h) * 0.90))
            var fwdBlue = 0
            var fwdTotal = 0
            var fwdGx = 0.0
            var fwdGy = 0.0
            y = fy0
            while y < fy1 {
                let row = y * bpr
                var x = fx0
                while x < fx1 {
                    let off = row + x * 4
                    let b = Int(ptr[off + 0])
                    let g = Int(ptr[off + 1])
                    let r = Int(ptr[off + 2])
                    fwdTotal += 1
                    if (b - r) > 20 && (g - r) > 10 && b > 85 {
                        fwdBlue += 1
                    }
                    fwdGx += Double(abs(luma(x + 1, y) - luma(x - 1, y)))
                    fwdGy += Double(abs(luma(x, y + 1) - luma(x, y - 1)))
                    x += strideStep
                }
                y += strideStep
            }
            let fwdBluePct = fwdTotal > 0 ? (Double(fwdBlue) / Double(fwdTotal)) : 0.0
            let fwdGyGx = fwdGy / max(1.0, fwdGx)
            if fwdBluePct < 0.08 && fwdGyGx < 2.20 {
                allowed = false
            }
        }

        return (allowed, mmWaterPct, gyGx)
    }

    // MARK: - Phase 1: GTA 6 Heading-Up Minimap Road Skeleton & Masked Multi-Angle NCC

    /// Zero-copy extraction of 48x36 static road skeleton + valid mask directly from BGRA CVPixelBuffer.
    /// Inset ~10% inside bottom-left minimap to exclude outer bezel & Health/Armor/Stamina bars!
    private static func extractMinimapSkeleton(pixelBuffer: CVPixelBuffer) -> ([UInt8], [UInt8], Double) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return ([], [], 0.0)
        }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 320 && h >= 180 else { return ([], [], 0.0) }

        // Inset inside GTA 6 bottom-left minimap (avoids frame border & bottom health/armor bar!)
        let x0 = Int(Double(w) * 0.026)
        let y0 = Int(Double(h) * 0.752)
        let roiW = max(32, Int(Double(w) * 0.138))
        let roiH = max(24, Int(Double(h) * 0.168))

        let mw = miniW, mh = miniH
        var skel = [UInt8](repeating: 0, count: mw * mh)
        var valid = [UInt8](repeating: 1, count: mw * mh)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let cx = mw / 2
        let cy = mh / 2
        var roadHits = 0

        for my in 0..<mh {
            let py = min(h - 1, y0 + (my * roiH) / mh)
            let rowPtr = ptr.advanced(by: py * bpr)
            let outRow = my * mw
            let dyC = my - cy
            for mx in 0..<mw {
                let dxC = mx - cx
                // Mask out center player arrow (r <= 6)
                if (dxC * dxC + dyC * dyC) <= 36 {
                    valid[outRow + mx] = 0
                    continue
                }
                let px = min(w - 1, x0 + (mx * roiW) / mw)
                let off = px * 4
                let b = Int(rowPtr[off])
                let g = Int(rowPtr[off + 1])
                let r = Int(rowPtr[off + 2])
                let maxC = max(r, max(g, b))
                let minC = min(r, min(g, b))
                let delta = maxC - minC

                // Detect GTA GPS purple/magenta or yellow route line -> UNION into static road skeleton!
                let isPurpleGPS = (r >= 120 && b >= 140 && g <= min(r, b) - 35)
                let isYellowGPS = (r >= 175 && g >= 145 && b <= 95 && delta >= 70)
                // Detect bright red/blue police flash or saturated mission icon -> mask OUT of valid comparison!
                let isHighSatClutter = !isPurpleGPS && !isYellowGPS && (maxC > 75 && delta * 100 > maxC * 46)
                if isHighSatClutter {
                    valid[outRow + mx] = 0
                    continue
                }
                // Static road asphalt on GTA minimap: low saturation (delta/maxC < 0.25) & mid-high brightness (92..232)
                let isStaticRoad = (maxC >= 92 && maxC <= 232 && delta * 100 <= maxC * 26)
                if isStaticRoad || isPurpleGPS || isYellowGPS {
                    skel[outRow + mx] = 1
                    roadHits += 1
                }
            }
        }
        let ratio = Double(roadHits) / Double(mw * mh)
        return (skel, valid, ratio)
    }

    /// Coarse-to-fine masked NCC between two 48x36 Heading-Up minimap skeletons (~0.35ms CPU).
    private static func matchHeadingUpMinimap(
        prevSkel: [UInt8],
        prevValid: [UInt8],
        currSkel: [UInt8],
        currValid: [UInt8],
        yawHintDeg: Double
    ) -> (dxPx: Int, dyPx: Int, dAngleDeg: Double, score: Double) {
        let mw = miniW, mh = miniH
        let cx = Double(mw) * 0.5
        let cy = Double(mh) * 0.5

        // Baseline zero-motion score: non-zero shift/rotation MUST beat stationary (0,0,0) by a clear margin
        // so uniform parking-lot minimaps NEVER spuriously lock onto ±4° (+120°/s phantom spin!).
        let zeroScore = evalNCC(
            prevSkel: prevSkel, prevValid: prevValid,
            currSkel: currSkel, currValid: currValid,
            dx: 0, dy: 0, cosA: 1.0, sinA: 0.0,
            cx: cx, cy: cy, stride: 2
        )
        var bestScore = zeroScore
        var bestDx = 0
        var bestDy = 0
        var bestAng = 0.0

        // Candidate yaw angles centered around compass/gyro hint (always includes 0.0)
        let baseA = max(-10.0, min(10.0, yawHintDeg))
        let angleCandidates: [Double] = [baseA - 4.0, baseA, baseA + 4.0]

        // Stage 1: Coarse search (step=2, dx in -6..6, dy in -4..8 — forward motion shifts features +dy!)
        for ang in angleCandidates {
            let rad = ang * Double.pi / 180.0
            let cosA = cos(rad)
            let sinA = sin(rad)
            let margin = abs(ang) > 0.5 ? 0.022 : 0.012
            var dy = -4
            while dy <= 8 {
                var dx = -6
                while dx <= 6 {
                    let sc = evalNCC(
                        prevSkel: prevSkel, prevValid: prevValid,
                        currSkel: currSkel, currValid: currValid,
                        dx: dx, dy: dy, cosA: cosA, sinA: sinA,
                        cx: cx, cy: cy, stride: 2
                    )
                    let req = (dx == 0 && dy == 0 && abs(ang) < 0.5) ? 0.0 : margin
                    if sc > bestScore + req {
                        bestScore = sc; bestDx = dx; bestDy = dy; bestAng = ang
                    }
                    dx += 2
                }
                dy += 2
            }
        }

        // Stage 2: Fine 1-px refinement around best coarse peak
        let cDx = bestDx, cDy = bestDy
        let rad = bestAng * Double.pi / 180.0
        let cosA = cos(rad), sinA = sin(rad)
        for dy in max(-4, cDy - 1)...min(8, cDy + 1) {
            for dx in max(-6, cDx - 1)...min(6, cDx + 1) {
                let sc = evalNCC(
                    prevSkel: prevSkel, prevValid: prevValid,
                    currSkel: currSkel, currValid: currValid,
                    dx: dx, dy: dy, cosA: cosA, sinA: sinA,
                    cx: cx, cy: cy, stride: 1
                )
                if sc > bestScore {
                    bestScore = sc; bestDx = dx; bestDy = dy
                }
            }
        }
        return (bestDx, bestDy, bestAng, bestScore)
    }

    @inline(__always)
    private static func evalNCC(
        prevSkel: [UInt8],
        prevValid: [UInt8],
        currSkel: [UInt8],
        currValid: [UInt8],
        dx: Int,
        dy: Int,
        cosA: Double,
        sinA: Double,
        cx: Double,
        cy: Double,
        stride: Int
    ) -> Double {
        let mw = miniW, mh = miniH
        var dot = 0
        var sumP = 0
        var sumC = 0
        var count = 0
        var y = 4
        while y < mh - 4 {
            let fy = Double(y) - cy
            var x = 4
            while x < mw - 4 {
                let cIdx = y * mw + x
                if currValid[cIdx] != 0 {
                    let fx = Double(x) - cx
                    // Map current pixel back to previous frame coordinates (inverse shift + rotation in screen-Y-down coords!).
                    // Right turn (+ang) rotates heading-up minimap features counter-clockwise (top -> left),
                    // so inverse mapping back to previous frame rotates clockwise: rx = fx*cos - fy*sin, ry = fx*sin + fy*cos.
                    let rx = fx * cosA - fy * sinA + cx - Double(dx)
                    let ry = fx * sinA + fy * cosA + cy - Double(dy)
                    let px = Int(rx.rounded())
                    let py = Int(ry.rounded())
                    if px >= 1 && px < mw - 1 && py >= 1 && py < mh - 1 {
                        let pIdx = py * mw + px
                        if prevValid[pIdx] != 0 {
                            let cv = Int(currSkel[cIdx])
                            let pv = Int(prevSkel[pIdx])
                            dot += cv & pv
                            sumC += cv
                            sumP += pv
                            count += 1
                        }
                    }
                }
                x += stride
            }
            y += stride
        }
        guard count >= 24 && sumP >= 8 && sumC >= 8 else { return 0.0 }
        return Double(dot) / sqrt(Double(sumP * sumC))
    }

    // MARK: - BEV v5: World-Locked Rigid Vehicle SLAM & Parking-Lot Rasterization (<0.25ms CPU)

    private func updateAndRasterizeRigidVehicles(
        observations: [(cat: String, wx: Double, wy: Double, lenM: Double, widM: Double, yawRad: Double, distM: Double, isCropped: Bool)],
        isDriving: Bool,
        isMoving: Bool,
        now: TimeInterval
    ) {
        // Compute current dominant parking-lot parallel axis (2-fold first -> crisp single-direction parking rows!)
        var lotParallelAxis: Double? = nil
        do {
            var s2 = 0.0, c2 = 0.0, n2 = 0
            for v in worldVehicles where v.hits >= 3 {
                s2 += sin(v.worldYawRad * 2.0)
                c2 += cos(v.worldYawRad * 2.0)
                n2 += 1
            }
            if n2 >= 3 && hypot(s2, c2) >= Double(n2) * 0.55 {
                lotParallelAxis = atan2(s2, c2) * 0.5 // [-pi/2, +pi/2]
            }
        }

        // Helper: 2D Oriented Bounding Box overlap test between two rigid vehicles (true if interiors intersect!)
        @inline(__always)
        func obbOverlapDepth(_ a: TrackedRigidVehicle, _ b: TrackedRigidVehicle, padM: Double) -> (overlaps: Bool, pushX: Double, pushY: Double, severe: Bool) {
            let dx = b.worldX - a.worldX
            let dy = b.worldY - a.worldY
            let maxR = hypot(a.lengthM, a.widthM) * 0.5 + hypot(b.lengthM, b.widthM) * 0.5 + padM
            if dx * dx + dy * dy >= maxR * maxR { return (false, 0, 0, false) }

            let aux = sin(a.worldYawRad), auy = cos(a.worldYawRad)
            let arx = cos(a.worldYawRad), ary = -sin(a.worldYawRad)
            let bux = sin(b.worldYawRad), buy = cos(b.worldYawRad)
            let brx = cos(b.worldYawRad), bry = -sin(b.worldYawRad)
            let aHL = a.lengthM * 0.5 + padM * 0.5, aHW = a.widthM * 0.5 + padM * 0.5
            let bHL = b.lengthM * 0.5 + padM * 0.5, bHW = b.widthM * 0.5 + padM * 0.5

            let axes: [(Double, Double)] = [(aux, auy), (arx, ary), (bux, buy), (brx, bry)]
            var minPen = 1e9
            var bestAx = 0.0, bestAy = 0.0
            for (ax, ay) in axes {
                let distProj = dx * ax + dy * ay
                let rA = abs(aux * ax + auy * ay) * aHL + abs(arx * ax + ary * ay) * aHW
                let rB = abs(bux * ax + buy * ay) * bHL + abs(brx * ax + bry * ay) * bHW
                let pen = (rA + rB) - abs(distProj)
                if pen <= 0 { return (false, 0, 0, false) }
                if pen < minPen {
                    minPen = pen
                    let sgn: Double = distProj >= 0 ? 1.0 : -1.0
                    bestAx = ax * sgn
                    bestAy = ay * sgn
                }
            }
            // Severe overlap (> 0.85m penetration or center inside other box) => duplicate vehicle ghost, merge!
            let severe = (minPen >= 0.85) || hypot(dx, dy) < 2.25
            return (true, bestAx * minPen, bestAy * minPen, severe)
        }

        // 1. Match current-frame vehicle observations to world-locked rigid vehicle entities
        var matchedIdx = Set<Int>()
        for obs in observations {
            var bestIdx = -1
            var bestD = isDriving ? 3.80 : (obs.isCropped ? 3.20 : 2.75)
            for i in 0..<worldVehicles.count {
                guard !matchedIdx.contains(i) else { continue }
                let d = hypot(worldVehicles[i].worldX - obs.wx, worldVehicles[i].worldY - obs.wy)
                if d < bestD {
                    bestD = d
                    bestIdx = i
                }
            }
            if bestIdx >= 0 {
                matchedIdx.insert(bestIdx)
                var v = worldVehicles[bestIdx]
                // Locked Anchor Stability: once seen >= 5 times while standing/spinning in place, freeze locked car pose!
                let freezeLocked = (!isMoving && v.hits >= 5)
                if !freezeLocked {
                    // Cropped edge-of-frame cars only refresh `lastSeen` & nudge position softly (NEVER twist locked orientation!)
                    let a = obs.isCropped ? 0.04 : max(0.05, 0.28 / Double(min(12, v.hits)))
                    v.worldX = v.worldX * (1.0 - a) + obs.wx * a
                    v.worldY = v.worldY * (1.0 - a) + obs.wy * a
                    if !obs.isCropped {
                        var dAng = obs.yawRad - v.worldYawRad
                        while dAng > Double.pi * 0.5 { dAng -= Double.pi }
                        while dAng < -Double.pi * 0.5 { dAng += Double.pi }
                        if v.hits < 3 || abs(dAng) <= (38.0 * Double.pi / 180.0) {
                            v.worldYawRad += dAng * (v.hits >= 4 ? a * 0.45 : a)
                            while v.worldYawRad > Double.pi * 0.5 { v.worldYawRad -= Double.pi }
                            while v.worldYawRad < -Double.pi * 0.5 { v.worldYawRad += Double.pi }
                        }
                    }
                }
                v.hits = min(200, v.hits + 1)
                v.lastSeen = now
                worldVehicles[bestIdx] = v
            } else {
                // Do NOT spawn a brand-new phantom vehicle from a heavily cropped screen-edge sliver if near an existing car!
                if obs.isCropped && worldVehicles.contains(where: { hypot($0.worldX - obs.wx, $0.worldY - obs.wy) < 4.2 }) {
                    continue
                }
                // Initialize new vehicle aligned with dominant parking-lot parallel axis when within ±35°!
                var initYaw = obs.yawRad
                if let axis = lotParallelAxis {
                    var dA = axis - initYaw
                    while dA > Double.pi * 0.5 { dA -= Double.pi }
                    while dA < -Double.pi * 0.5 { dA += Double.pi }
                    if abs(dA) <= (38.0 * Double.pi / 180.0) {
                        initYaw = axis
                    }
                }
                worldVehicles.append(TrackedRigidVehicle(
                    id: nextVehicleId,
                    category: obs.cat,
                    worldX: obs.wx,
                    worldY: obs.wy,
                    lengthM: obs.lenM,
                    widthM: obs.widM,
                    worldYawRad: initYaw,
                    hits: 1,
                    lastSeen: now
                ))
                nextVehicleId += 1
            }
        }

        // 2. Dominant Parking-Lot Parallel Row Alignment:
        //    When >=3 confirmed vehicles share a dominant parallel axis (like real parking-lot stalls),
        //    gently snap every vehicle toward that clean parallel axis (eliminating crooked/crossed cars!).
        if let axis = lotParallelAxis {
            for i in 0..<worldVehicles.count {
                var dA = axis - worldVehicles[i].worldYawRad
                while dA > Double.pi * 0.5 { dA -= Double.pi }
                while dA < -Double.pi * 0.5 { dA += Double.pi }
                if abs(dA) <= (42.0 * Double.pi / 180.0) {
                    var ny = worldVehicles[i].worldYawRad + dA * 0.45
                    while ny > Double.pi * 0.5 { ny -= Double.pi }
                    while ny < -Double.pi * 0.5 { ny += Double.pi }
                    worldVehicles[i].worldYawRad = ny
                }
            }
        } else {
            var sumSin4 = 0.0, sumCos4 = 0.0, axisCount = 0
            for v in worldVehicles where v.hits >= 3 {
                let a4 = v.worldYawRad * 4.0
                sumSin4 += sin(a4); sumCos4 += cos(a4); axisCount += 1
            }
            if axisCount >= 3 && hypot(sumSin4, sumCos4) >= Double(axisCount) * 0.45 {
                let lotAxis = atan2(sumSin4, sumCos4) * 0.25
                for i in 0..<worldVehicles.count {
                    var bestDiff = 1e9
                    for k in -2...2 {
                        var cand = lotAxis + Double(k) * (Double.pi * 0.5)
                        while cand > Double.pi * 0.5 { cand -= Double.pi }
                        while cand < -Double.pi * 0.5 { cand += Double.pi }
                        var diff = cand - worldVehicles[i].worldYawRad
                        while diff > Double.pi * 0.5 { diff -= Double.pi }
                        while diff < -Double.pi * 0.5 { diff += Double.pi }
                        if abs(diff) < abs(bestDiff) { bestDiff = diff }
                    }
                    if abs(bestDiff) <= (26.0 * Double.pi / 180.0) {
                        var nextYaw = worldVehicles[i].worldYawRad + bestDiff * 0.35
                        while nextYaw > Double.pi * 0.5 { nextYaw -= Double.pi }
                        while nextYaw < -Double.pi * 0.5 { nextYaw += Double.pi }
                        worldVehicles[i].worldYawRad = nextYaw
                    }
                }
            }
        }

        // 3. True 2D OBB Non-Overlap Merge & Door-Gap Separation (NO intersecting/stacked cars ever!)
        worldVehicles.sort { $0.hits > $1.hits }
        var kept: [TrackedRigidVehicle] = []
        kept.reserveCapacity(worldVehicles.count)
        for v in worldVehicles {
            var merged = false
            for idx in 0..<kept.count {
                let ov = obbOverlapDepth(kept[idx], v, padM: 0.10)
                if ov.overlaps && ov.severe {
                    // Collapse duplicate detection into the stronger locked vehicle!
                    kept[idx].hits = min(200, max(kept[idx].hits, v.hits))
                    kept[idx].lastSeen = max(kept[idx].lastSeen, v.lastSeen)
                    merged = true
                    break
                }
            }
            if !merged { kept.append(v) }
        }
        worldVehicles = kept
        // Gently separate any remaining slightly grazing parked cars to keep realistic >=0.45m parking stall gaps!
        if worldVehicles.count >= 2 {
            for _ in 0..<4 {
                for i in 0..<worldVehicles.count {
                    for j in (i + 1)..<worldVehicles.count {
                        let ov = obbOverlapDepth(worldVehicles[i], worldVehicles[j], padM: 0.45)
                        if ov.overlaps {
                            let iLocked = (!isMoving && worldVehicles[i].hits >= 5)
                            let jLocked = (!isMoving && worldVehicles[j].hits >= 5)
                            let wi: Double = (iLocked && !jLocked) ? 0.0 : ((!iLocked && jLocked) ? 1.0 : (worldVehicles[i].hits >= worldVehicles[j].hits ? 0.20 : 0.80))
                            worldVehicles[i].worldX -= ov.pushX * wi * 0.72
                            worldVehicles[i].worldY -= ov.pushY * wi * 0.72
                            worldVehicles[j].worldX += ov.pushX * (1.0 - wi) * 0.72
                            worldVehicles[j].worldY += ov.pushY * (1.0 - wi) * 0.72
                        }
                    }
                }
            }
        }

        // 4. Physical Ego-Walkway & Historical Trail Self-Calibration (Walking):
        //    Every point along the character's physically walked trajectory is guaranteed car-free asphalt!
        //    If monocular depth error placed a rigid car slightly across the walkway (within 0.72m of current ego
        //    or 0.56m of recent walked trail), push the rigid car outside along its shortest OBB normal (0 shape distortion!).
        if !isDriving {
            let trailPts = walkedTrailWorld
            for i in 0..<worldVehicles.count {
                var v = worldVehicles[i]
                let ux = sin(v.worldYawRad), uy = cos(v.worldYawRad)
                let rx = cos(v.worldYawRad), ry = -sin(v.worldYawRad)
                // First clear against recent walked trail points (older -> newer)
                for pt in trailPts {
                    let relX = pt.x - v.worldX
                    let relY = pt.y - v.worldY
                    let u = relX * ux + relY * uy
                    let w = relX * rx + relY * ry
                    let halfL = v.lengthM * 0.5 + 0.55
                    let halfW = v.widthM * 0.5 + 0.55
                    if abs(u) < halfL && abs(w) < halfW {
                        let penU = halfL - abs(u)
                        let penW = halfW - abs(w)
                        if penW <= penU {
                            let sgn: Double = (w >= 0) ? -1.0 : 1.0
                            v.worldX += rx * sgn * penW
                            v.worldY += ry * sgn * penW
                        } else {
                            let sgn: Double = (u >= 0) ? -1.0 : 1.0
                            v.worldX += ux * sgn * penU
                            v.worldY += uy * sgn * penU
                        }
                    }
                }
                // Then strictly enforce current ego body clearance (0.74m covers 0.375m body box + 25cm cell half-diagonal!)
                let relX = egoSubX - v.worldX
                let relY = egoSubY - v.worldY
                let u = relX * ux + relY * uy
                let w = relX * rx + relY * ry
                let halfL = v.lengthM * 0.5 + 0.74
                let halfW = v.widthM * 0.5 + 0.74
                if abs(u) < halfL && abs(w) < halfW {
                    let penU = halfL - abs(u)
                    let penW = halfW - abs(w)
                    if penW <= penU {
                        let sgn: Double = (w >= 0) ? -1.0 : 1.0
                        v.worldX += rx * sgn * penW
                        v.worldY += ry * sgn * penW
                    } else {
                        let sgn: Double = (u >= 0) ? -1.0 : 1.0
                        v.worldX += ux * sgn * penU
                        v.worldY += uy * sgn * penU
                    }
                }
                worldVehicles[i] = v
            }
        }

        // 5. Expire out-of-range or long-gone vehicles (keep 360° parked lot memory for 40s when walking; crisp dynamic expiry when driving!)
        let blindTTL = isDriving ? 4.5 : max(38.0, BEVTuningStore.shared.current.worldMemoryTTLSec)
        worldVehicles.removeAll { v in
            let dist = hypot(v.worldX - egoSubX, v.worldY - egoSubY)
            let ttl: TimeInterval = isDriving ? 1.8 : ((v.hits >= 3) ? blindTTL : 2.5)
            return (now - v.lastSeen) > ttl || dist > 14.0
        }

        // 6. Clean Rectangular Rasterization of Rigid Vehicles onto the 25cm World Grid:
        for i in 0..<grid.count {
            if grid[i].kind == 6 || grid[i].publishedKind == 6 {
                grid[i].kind = 0
                grid[i].publishedKind = 0
                grid[i].logOdds = min(grid[i].logOdds, 0.0)
                grid[i].confirmHits = 0
            }
        }
        let n = Self.N
        let half = Self.halfN
        let cm = Self.cellM
        for v in worldVehicles {
            let distToEgo = hypot(v.worldX - egoSubX, v.worldY - egoSubY)
            guard v.hits >= 2 || distToEgo <= 8.5 || isDriving else { continue }
            let ux = sin(v.worldYawRad), uy = cos(v.worldYawRad)
            let rx = cos(v.worldYawRad), ry = -sin(v.worldYawRad)
            let halfL = v.lengthM * 0.5
            let halfW = v.widthM * 0.5
            let boundR = hypot(halfL, halfW) + cm
            let gx0 = max(0, Int(floor((v.worldX - boundR) / cm + half)))
            let gx1 = min(n - 1, Int(ceil((v.worldX + boundR) / cm + half)))
            let gy0 = max(0, Int(floor(half - (v.worldY + boundR) / cm)))
            let gy1 = min(n - 1, Int(ceil(half - (v.worldY - boundR) / cm)))
            guard gx0 <= gx1 && gy0 <= gy1 else { continue }
            for gy in gy0...gy1 {
                let cellWy = (half - (Double(gy) + 0.5)) * cm
                let dy = cellWy - v.worldY
                let rowOff = gy * n
                for gx in gx0...gx1 {
                    let cellWx = ((Double(gx) + 0.5) - half) * cm
                    let dx = cellWx - v.worldX
                    let u = dx * ux + dy * uy
                    let w = dx * rx + dy * ry
                    if abs(u) <= halfL && abs(w) <= halfW {
                        let idx = rowOff + gx
                        if grid[idx].kind == 5 && now <= grid[idx].redWallUntil { continue }
                        if grid[idx].kind == 4 { continue }
                        grid[idx].kind = 6
                        grid[idx].publishedKind = 6
                        grid[idx].logOdds = 2.2
                        grid[idx].confirmHits = UInt8(min(200, max(2, v.hits)))
                        grid[idx].lastUpdated = now
                    }
                }
            }
        }
    }

    // MARK: - BEV v5: Zero-Drift Minimap Absolute North ('N') Badge Detector (<0.08ms CPU)

    /// Scans the GTA 6 bottom-left minimap perimeter for the achromatic black-circle white-'N' North indicator
    /// and returns absolute camera heading in degrees clockwise from World North ([-180, +180]).
    private static func detectMinimapNorthHeadingDeg(pixelBuffer: CVPixelBuffer) -> (yawDeg: Double, score: Double)? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 320 && h >= 180 else { return nil }
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        let ax = Double(w) * 0.125
        let ay = Double(h) * 0.919
        let bx0 = Int(Double(w) * 0.017)
        let bx1 = Int(Double(w) * 0.234)
        let by0 = Int(Double(h) * 0.755)
        let by1 = Int(Double(h) * 0.975)
        let rPx = max(3, min(10, Int((Double(h) * 0.0125).rounded())))
        let band = max(4, rPx)
        let step = max(2, (rPx * 2) / 3)
        let bandStep = max(2, rPx / 2)
        // Resolution-invariant inner window stride (~7x7 samples even at 1080p -> <0.05ms CPU!)
        let pxStride = max(1, rPx / 3)

        var bestScore = -1.0
        var bestX = 0
        var bestY = 0

        @inline(__always)
        func evalCandidate(cx: Int, cy: Int, minScoreReq: Double) {
            guard cx >= rPx && cx + rPx < w && cy >= rPx && cy + rPx < h else { return }
            var sumSat = 0
            var total = 0
            var darkCnt = 0
            var innerTot = 0
            var innerWhite = 0
            var ringTot = 0
            var ringDark = 0

            var dy = -rPx
            while dy <= rPx {
                let rowPtr = ptr.advanced(by: (cy + dy) * bpr)
                let isRingY = (dy == -rPx || dy + pxStride > rPx)
                var dx = -rPx
                while dx <= rPx {
                    let off = (cx + dx) * 4
                    let b = Int(rowPtr[off])
                    let g = Int(rowPtr[off + 1])
                    let r = Int(rowPtr[off + 2])
                    let mx = max(r, max(g, b))
                    let mn = min(r, min(g, b))
                    let sat = mx - mn
                    if sat > 48 { return } // Fast reject colorful mission icons!
                    sumSat += sat
                    let luma = (r + g + b) / 3
                    total += 1
                    if luma < 68 { darkCnt += 1 }
                    let isRing = isRingY || dx == -rPx || dx + pxStride > rPx
                    if isRing {
                        ringTot += 1
                        if luma < 85 { ringDark += 1 }
                    } else {
                        innerTot += 1
                        if luma > 155 { innerWhite += 1 }
                    }
                    dx += pxStride
                }
                dy += pxStride
            }
            guard total > 0 && innerTot > 0 && ringTot > 0 else { return }
            let meanSat = Double(sumSat) / Double(total)
            guard meanSat <= 18.0 else { return }
            let whiteFrac = Double(innerWhite) / Double(innerTot)
            let darkFrac = Double(darkCnt) / Double(total)
            let ringDarkFrac = Double(ringDark) / Double(ringTot)
            guard whiteFrac >= 0.14 && whiteFrac <= 0.62 && darkFrac >= 0.34 && ringDarkFrac >= 0.50 else { return }
            let score = ringDarkFrac * 2.0 + darkFrac + min(0.45, whiteFrac) * 2.0 - meanSat * 0.04
            if score >= minScoreReq && score > bestScore {
                bestScore = score
                bestX = cx
                bestY = cy
            }
        }

        // Top, Left, Right border bands (clean borders); Bottom border requires stricter score >= 2.60 to ignore mission-icon clutter!
        for cy in stride(from: by0 - band, through: by0 + band, by: bandStep) {
            for cx in stride(from: bx0 - band, through: bx1 + band, by: step) { evalCandidate(cx: cx, cy: cy, minScoreReq: 2.35) }
        }
        for cy in stride(from: by1 - band, through: by1 + band, by: bandStep) {
            for cx in stride(from: bx0 - band, through: bx1 + band, by: step) { evalCandidate(cx: cx, cy: cy, minScoreReq: 2.60) }
        }
        for cx in stride(from: bx0 - band, through: bx0 + band, by: bandStep) {
            for cy in stride(from: by0 + band, through: by1 - band, by: step) { evalCandidate(cx: cx, cy: cy, minScoreReq: 2.35) }
        }
        for cx in stride(from: bx1 - band, through: bx1 + band, by: bandStep) {
            for cy in stride(from: by0 + band, through: by1 - band, by: step) { evalCandidate(cx: cx, cy: cy, minScoreReq: 2.35) }
        }

        guard bestScore >= 2.35 else { return nil }
        let phiN = atan2(Double(bestX) - ax, ay - Double(bestY)) * 180.0 / Double.pi
        var camYaw = -phiN
        while camYaw > 180.0 { camYaw -= 360.0 }
        while camYaw < -180.0 { camYaw += 360.0 }
        return (camYaw, bestScore)
    }
}
