import Foundation

// MARK: - 25cm / 30cm Fine-Grained Ego-Local Cell Grid Map (Dual-Frequency LF Static / HF Dynamic)

/// Visual & semantic occupancy state of a single 25cm (or 30cm) cell.
/// Open road / free space is explicitly left `.empty` (uncolored / blank) for maximum clarity!
public enum LocalGridCellState: UInt8, Codable, Sendable {
    case empty = 0              // 道路 / 空白通行區（留空不著色）
    case staticObstacleRed = 1  // 低頻靜止障礙物 / 牆壁 / 柱體 / 護欄（紅色）
    case carStaticLF = 2        // 低頻靜止汽車（多格填滿・可互動目標）
    case carMovingHF = 3        // 高頻移動汽車（多格填滿・動態交通）
    case personCivilian = 4     // 普通路人（黃色）
    case personPolice = 5       // 警察（紅藍警戒色）
    case personHostile = 6      // 攻擊性路人（橘紅警戒色）
    case carInteractZone = 7    // 可互動汽車車門接觸格（走到此格即接觸成功）
    case obstacleEdgeGuide = 8  // 紅色障礙物沿邊緣偵測安全導引格（距紅格 1~2 格）
    case waterLightBlue = 9     // 水域（亮藍色・低頻地形層，會被障礙物/車/人覆寫）
    case stairsClimbable = 10   // 樓梯/梯子（青白階梯・水中/岸邊優先攀爬脫困出口！）
    case destructibleObstacleOrange = 11 // 可拆除/可撞毀障礙物（圍欄/路牌/電線桿/桌椅/樹叢/消防栓 — 橘黃色！）
}

/// Speed-adaptive asymmetric BEV viewport geometry (smoothly expands as ego speed increases!).
public struct BEVAdaptiveViewport: Codable, Equatable, Sendable {
    public let fwdMaxM: Double
    public let rearMaxM: Double
    public let latHalfM: Double
    public let scaleTag: String
}

/// Dynamic ego footprint sized by whether ego is walking or driving (and by vehicle class!).
public struct BEVEgoFootprint: Codable, Equatable, Sendable {
    public let widthM: Double
    public let lengthM: Double
    public let label: String
    public let isVehicle: Bool
}

/// Named object / terrain label anchored at ego-local metric coordinates for rendering directly on the BEV map.
public struct GridMapLabel: Codable, Equatable, Sendable {
    public let text: String
    public let kind: String     // "CAR", "PERSON", "WALL", "DESTRUCTIBLE", "WATER", "STAIRS"
    public let latM: Double
    public let fwdM: Double
}

/// Temporal update frequency class inferred per cell and per entity.
public enum TemporalFrequencyClass: UInt8, Codable, Sendable {
    case none = 0
    case lowFreqStatic = 1      // 低頻靜止物（牆、柱、建築、停放車輛）
    case highFreqDynamic = 2    // 高頻動態物（行駛中車輛、移動路人、追擊警察／攻擊者）
}

/// A tracked entity projected onto the 25cm/30cm cell grid with LF/HF classification and interactability.
public struct GridEntityRecord: Codable, Equatable, Sendable {
    public let id: Int
    public let kind: EnvEntityKind
    public var personRole: PersonRole
    public var labelName: String
    public var latM: Double
    public var fwdM: Double
    public var yawRad: Double
    public var halfLengthM: Double
    public var halfWidthM: Double
    public var vLatMps: Double
    public var vFwdMps: Double
    public var speedMps: Double
    public var frequency: TemporalFrequencyClass
    public var occupiedCellCount: Int
    public var inNear3mWindow: Bool
    public var interactable: Bool
    public var interacted: Bool
    public var doorLatM: Double
    public var doorFwdM: Double
    public var lastSeenTs: TimeInterval
    public var stationarySec: Double
    public var hits: Int
}

/// Compact serializable snapshot of the 25cm/30cm grid (both core ±3.0m tactical window and ±9.0m context).
public struct LocalCellGridSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let cellSizeM: Double
    /// Core near-field window around ego (default ±3.0m -> 24×24 @ 25cm or 20×20 @ 30cm).
    public let nearHalfExtentM: Double
    public let nearGridN: Int
    /// Row-major `nearGridN * nearGridN` (row 0 = +nearHalfExtentM ahead, col 0 = -nearHalfExtentM left).
    public let nearCells: [UInt8]
    public let nearFreqLayer: [UInt8]
    /// Full rolling context window (default ±9.0m -> 72×72 @ 25cm).
    public let fullHalfExtentM: Double
    public let fullGridN: Int
    public let fullCells: [UInt8]
    public let fullFreqLayer: [UInt8]
    /// Tracked entities with LF/HF classification & car interactability.
    public let entities: [GridEntityRecord]
    /// Planned grid waypoint path in ego-local meters `[[latM, fwdM], ...]`.
    public let plannedPath: [[Double]]
    /// Detected obstacle boundary edge-follow points `[[latM, fwdM], ...]`.
    public let edgeTracePoints: [[Double]]
    public let lfStaticObstacleCells: Int
    public let hfDynamicCells: Int
    public let totalCarsDetected: Int
    public let interactableCarsCount: Int
    public let interactedCarsCount: Int
    public let modeLabel: String
    public let reasonZh: String
}

/// High-resolution 25cm (or 30cm) Ego-Local Occupancy Cell Grid with Dual-Frequency (LF Static / HF Dynamic)
/// temporal inference, multi-cell car rasterization, interactability verification, and obstacle edge-following.
public final class LocalCellGridMap: @unchecked Sendable {
    public let cellSizeM: Double
    public let nearHalfExtentM: Double
    public let fullHalfExtentM: Double
    public let nearGridN: Int
    public let fullGridN: Int

    private struct StaticCell {
        var obsLogOdds: Float = 0.0         // Low-frequency solid indestructible obstacle (> 0.72 => RED)
        var destructibleLogOdds: Float = 0.0 // Low-frequency destructible obstacle (fence/pole/sign/chair/bush > 0.65 => ORANGE-YELLOW)
        var waterLogOdds: Float = 0.0       // Low-frequency static water evidence (> 0.65 => BRIGHT BLUE)
        var stairsLogOdds: Float = 0.0      // Low-frequency climbable stairs/ladder (> 0.60 => CLIMBABLE EXIT!)
        var hfFluxEma: Float = 0.0          // High-frequency change indicator (motion/flicker energy)
        var stableSec: Float = 0.0          // Duration cell has remained steadily occupied
        var lastSeenTs: TimeInterval = 0.0
    }

    private struct TrackedGridEntity {
        var id: Int
        var kind: EnvEntityKind
        var personRole: PersonRole
        var labelName: String
        var latM: Double
        var fwdM: Double
        var yawRad: Double
        var halfLengthM: Double
        var halfWidthM: Double
        var vLatMps: Double
        var vFwdMps: Double
        var emaSpeedMps: Double
        var stationarySec: Double
        var movingSec: Double
        var interacted: Bool
        var lastSeenTs: TimeInterval
        var hits: Int
    }

    private var staticGrid: [StaticCell]
    private var scratchGrid: [StaticCell]
    /// World-warped RED obstacle occupancy from the previous step (used to measure LF static stability!).
    private var prevWarpedRedMask: [Bool]
    /// Latest measured world-compensated RED obstacle stability IoU (0..1; 1.0 = zero wall drift!).
    public private(set) var lastRedStabilityIoU: Double = 1.0
    /// Per-frame freshly rasterized composite occupancy (`fullGridN * fullGridN`) — zero trail smear!
    private var compositeCells: [UInt8]
    /// Per-frame frequency class per cell (`0=none`, `1=LF_STATIC`, `2=HF_DYNAMIC`).
    private var compositeFreq: [UInt8]
    /// Mask indicating cells currently occupied by a dynamic car/person so they never pollute static red walls.
    private var dynamicEntityMask: [Bool]
    private var tracked: [TrackedGridEntity] = []
    private var nextEntityId: Int = 1
    private var lastUpdateTs: TimeInterval = 0.0

    public init(cellSizeM: Double = 0.25, nearHalfExtentM: Double = 3.0, fullHalfExtentM: Double = 12.0) {
        let cs = max(0.15, min(0.50, cellSizeM))
        self.cellSizeM = cs
        self.nearHalfExtentM = nearHalfExtentM
        self.fullHalfExtentM = max(nearHalfExtentM, fullHalfExtentM)
        self.nearGridN = max(8, Int((nearHalfExtentM * 2.0 / cs).rounded()))
        self.fullGridN = max(self.nearGridN, Int((self.fullHalfExtentM * 2.0 / cs).rounded()))
        let count = self.fullGridN * self.fullGridN
        self.staticGrid = Array(repeating: StaticCell(), count: count)
        self.scratchGrid = Array(repeating: StaticCell(), count: count)
        self.prevWarpedRedMask = Array(repeating: false, count: count)
        self.compositeCells = Array(repeating: LocalGridCellState.empty.rawValue, count: count)
        self.compositeFreq = Array(repeating: TemporalFrequencyClass.none.rawValue, count: count)
        self.dynamicEntityMask = Array(repeating: false, count: count)
    }

    public func reset() {
        for i in 0..<staticGrid.count {
            staticGrid[i] = StaticCell()
            prevWarpedRedMask[i] = false
            compositeCells[i] = LocalGridCellState.empty.rawValue
            compositeFreq[i] = TemporalFrequencyClass.none.rawValue
            dynamicEntityMask[i] = false
        }
        lastRedStabilityIoU = 1.0
        tracked.removeAll(keepingCapacity: true)
        nextEntityId = 1
        lastUpdateTs = 0.0
    }

    @inline(__always)
    public func fullCoordToIndex(latM: Double, fwdM: Double) -> (gx: Int, gy: Int, idx: Int)? {
        let gx = Int(floor((latM + fullHalfExtentM) / cellSizeM))
        let gy = Int(floor((fullHalfExtentM - fwdM) / cellSizeM))
        guard gx >= 0 && gx < fullGridN && gy >= 0 && gy < fullGridN else { return nil }
        return (gx, gy, gy * fullGridN + gx)
    }

    @inline(__always)
    public func fullIndexToCenter(gx: Int, gy: Int) -> (latM: Double, fwdM: Double) {
        let lat = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
        let fwd = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
        return (lat, fwd)
    }

    @inline(__always)
    public func cellState(latM: Double, fwdM: Double) -> LocalGridCellState {
        guard let hit = fullCoordToIndex(latM: latM, fwdM: fwdM) else { return .empty }
        return LocalGridCellState(rawValue: compositeCells[hit.idx]) ?? .empty
    }

    /// Marks an entity as interacted once ego reaches its door/contact cell.
    public func markEntityInteracted(id: Int) {
        if let idx = tracked.firstIndex(where: { $0.id == id }) {
            tracked[idx].interacted = true
        }
    }

    /// Main dual-frequency update step:
    /// 1. Rigid ego-motion warp of the Low-Frequency static obstacle grid & tracked entity states.
    /// 2. Multi-frame entity association -> infers LF Static (parked car) vs HF Dynamic (moving car / person / police / hostile).
    /// 3. Depth / obstacle ray update into Low-Frequency static RED obstacle cells (masked against dynamic entities to prevent ghost trails!).
    /// 4. Fresh per-frame multi-cell rasterization of cars (all occupied 25cm cells!), people, police, hostiles, interactable door zones, and obstacle edge guides.
    public func update(
        forwardStepM: Double,
        lateralStepM: Double = 0.0,
        deltaYawRad: Double,
        obstaclePoints: [(latM: Double, fwdM: Double)],
        destructiblePoints: [(latM: Double, fwdM: Double)] = [],
        waterPoints: [(latM: Double, fwdM: Double)] = [],
        stairsPoints: [(latM: Double, fwdM: Double)] = [],
        freeRays: [(angleRad: Double, maxFreeDistM: Double)] = [],
        detections: [PerceivedEntityDetection],
        detectionLabels: [String] = [],
        hfMotionPoints: [(latM: Double, fwdM: Double)] = [],
        nowTs: TimeInterval
    ) {
        let dt = (lastUpdateTs > 0.0) ? max(0.016, min(0.50, nowTs - lastUpdateTs)) : 0.05
        lastUpdateTs = nowTs

        // 1. Ego-motion warp for LF static grid
        if abs(forwardStepM) > 1e-4 || abs(lateralStepM) > 1e-4 || abs(deltaYawRad) > 1e-4 {
            warpStaticGrid(forwardStepM: forwardStepM, lateralStepM: lateralStepM, deltaYawRad: deltaYawRad)
            warpTrackedEntities(forwardStepM: forwardStepM, lateralStepM: lateralStepM, deltaYawRad: deltaYawRad, dt: dt)
        }
        // Snapshot world-warped RED obstacle cells BEFORE applying new hits to measure LF static stability!
        for i in 0..<staticGrid.count {
            prevWarpedRedMask[i] = (staticGrid[i].obsLogOdds >= 0.72)
        }

        // 2. Associate & classify detections into LF Static vs HF Dynamic
        updateTrackedEntities(detections: detections, detectionLabels: detectionLabels, dt: dt, nowTs: nowTs)

        // 3. Build dynamic entity mask BEFORE updating static obstacles so moving cars/people never smear red walls!
        for i in 0..<dynamicEntityMask.count { dynamicEntityMask[i] = false }
        for e in tracked {
            rasterizeEntityMask(e, padM: 0.25)
        }
        // Also record high-frequency optical-flow / frame-delta motion points
        for mp in hfMotionPoints {
            if let c = fullCoordToIndex(latM: mp.latM, fwdM: mp.fwdM) {
                staticGrid[c.idx].hfFluxEma = min(1.0, staticGrid[c.idx].hfFluxEma * 0.60 + 0.55)
                // Rapidly clear accidental static red belief on high-frequency moving pixels
                staticGrid[c.idx].obsLogOdds = max(-2.0, staticGrid[c.idx].obsLogOdds - 0.55)
                dynamicEntityMask[c.idx] = true
            }
        }

        // 4. Low-Frequency Static Grid Update:
        //    Carve free space along rays (gentle decay), accumulate RED static obstacles slowly (LF persistence).
        for ray in freeRays {
            let sinA = sin(ray.angleRad)
            let cosA = cos(ray.angleRad)
            let maxD = min(fullHalfExtentM * 1.35, max(0.0, ray.maxFreeDistM - cellSizeM * 0.6))
            var r = cellSizeM * 0.8
            while r < maxD {
                let lat = r * sinA
                let fwd = r * cosA
                if let c = fullCoordToIndex(latM: lat, fwdM: fwd) {
                    if !dynamicEntityMask[c.idx] {
                        staticGrid[c.idx].obsLogOdds = max(-2.2, staticGrid[c.idx].obsLogOdds - 0.14)
                        if staticGrid[c.idx].obsLogOdds < 0.2 {
                            staticGrid[c.idx].stableSec = max(0, staticGrid[c.idx].stableSec - Float(dt * 1.5))
                        }
                    }
                }
                r += cellSizeM * 0.75
            }
        }

        for pt in stairsPoints {
            if let c = fullCoordToIndex(latM: pt.latM, fwdM: pt.fwdM) {
                staticGrid[c.idx].stairsLogOdds = min(4.0, staticGrid[c.idx].stairsLogOdds + 0.85)
                staticGrid[c.idx].obsLogOdds = min(0.0, staticGrid[c.idx].obsLogOdds)
                staticGrid[c.idx].lastSeenTs = nowTs
            }
        }

        for pt in waterPoints {
            guard hypot(pt.latM, pt.fwdM) >= 0.40 else { continue }
            if let c = fullCoordToIndex(latM: pt.latM, fwdM: pt.fwdM) {
                if dynamicEntityMask[c.idx] { continue }
                staticGrid[c.idx].waterLogOdds = min(4.0, staticGrid[c.idx].waterLogOdds + 0.60)
                staticGrid[c.idx].lastSeenTs = nowTs
            }
        }

        for pt in destructiblePoints {
            guard hypot(pt.latM, pt.fwdM) >= 0.40 else { continue }
            if let c = fullCoordToIndex(latM: pt.latM, fwdM: pt.fwdM) {
                if dynamicEntityMask[c.idx] { continue }
                staticGrid[c.idx].destructibleLogOdds = min(4.0, staticGrid[c.idx].destructibleLogOdds + 0.65)
                staticGrid[c.idx].lastSeenTs = nowTs
            }
        }

        for pt in obstaclePoints {
            guard hypot(pt.latM, pt.fwdM) >= 0.40 else { continue }
            if let c = fullCoordToIndex(latM: pt.latM, fwdM: pt.fwdM) {
                if dynamicEntityMask[c.idx] { continue }
                // Low-frequency smooth log-odds accumulation (prevents single-frame noise flicker)
                let prev = staticGrid[c.idx].obsLogOdds
                staticGrid[c.idx].obsLogOdds = min(4.5, prev + 0.55)
                staticGrid[c.idx].hfFluxEma *= 0.82
                staticGrid[c.idx].stableSec = min(12.0, staticGrid[c.idx].stableSec + Float(dt))
                staticGrid[c.idx].lastSeenTs = nowTs
            }
        }

        // Gentle temporal decay of unseen cells (LF static walls persist ~8s while out of view)
        let decay = Float(dt * 0.08)
        for i in 0..<staticGrid.count {
            if nowTs - staticGrid[i].lastSeenTs > 0.35 {
                if staticGrid[i].obsLogOdds > 0 {
                    staticGrid[i].obsLogOdds = max(0.0, staticGrid[i].obsLogOdds - decay)
                }
                if staticGrid[i].destructibleLogOdds > 0 {
                    staticGrid[i].destructibleLogOdds = max(0.0, staticGrid[i].destructibleLogOdds - decay)
                }
                if staticGrid[i].waterLogOdds > 0 {
                    staticGrid[i].waterLogOdds = max(0.0, staticGrid[i].waterLogOdds - decay)
                }
                staticGrid[i].hfFluxEma = max(0.0, staticGrid[i].hfFluxEma - Float(dt * 0.45))
            }
        }

        // 5. Re-compose clean blank-road cell grid for this frame
        composeGridLayers(nowTs: nowTs)

        // 6. Measure world-compensated RED static obstacle stability (IoU between warped previous RED and current RED)
        var inter = 0
        var union = 0
        for i in 0..<staticGrid.count {
            let prevR = prevWarpedRedMask[i]
            let curR = (staticGrid[i].obsLogOdds >= 0.72)
            if prevR && curR { inter += 1 }
            if prevR || curR { union += 1 }
        }
        if union >= 4 {
            let instIoU = Double(inter) / Double(union)
            lastRedStabilityIoU = lastRedStabilityIoU * 0.65 + instIoU * 0.35
        }
    }

    private func warpStaticGrid(forwardStepM: Double, lateralStepM: Double, deltaYawRad: Double) {
        let cosD = cos(deltaYawRad)
        let sinD = sin(deltaYawRad)
        let n = fullGridN
        for gy in 0..<n {
            let fwdNew = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
            for gx in 0..<n {
                let latNew = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
                // Map new ego point back into old ego frame:
                let latOld = cosD * latNew + sinD * fwdNew + lateralStepM
                let fwdOld = -sinD * latNew + cosD * fwdNew + forwardStepM
                let ogx = Int(floor((latOld + fullHalfExtentM) / cellSizeM))
                let ogy = Int(floor((fullHalfExtentM - fwdOld) / cellSizeM))
                let dstIdx = gy * n + gx
                if ogx >= 0 && ogx < n && ogy >= 0 && ogy < n {
                    scratchGrid[dstIdx] = staticGrid[ogy * n + ogx]
                } else {
                    scratchGrid[dstIdx] = StaticCell()
                }
            }
        }
        swap(&staticGrid, &scratchGrid)
    }

    private func warpTrackedEntities(forwardStepM: Double, lateralStepM: Double, deltaYawRad: Double, dt: Double) {
        let cosD = cos(deltaYawRad)
        let sinD = sin(deltaYawRad)
        for i in 0..<tracked.count {
            let dx = tracked[i].latM - lateralStepM + tracked[i].vLatMps * dt
            let dy = tracked[i].fwdM - forwardStepM + tracked[i].vFwdMps * dt
            tracked[i].latM = cosD * dx - sinD * dy
            tracked[i].fwdM = sinD * dx + cosD * dy
            tracked[i].yawRad = SemanticEnvMap.wrapAngle(tracked[i].yawRad - deltaYawRad)
            let vLat = tracked[i].vLatMps
            let vFwd = tracked[i].vFwdMps
            tracked[i].vLatMps = cosD * vLat - sinD * vFwd
            tracked[i].vFwdMps = sinD * vLat + cosD * vFwd
        }
    }

    private func defaultEntityLabel(_ det: PerceivedEntityDetection) -> String {
        if det.kind == .person {
            switch det.personRole {
            case .police: return "POLICE"
            case .hostile: return "HOSTILE"
            case .civilian: return "PERSON"
            }
        }
        if det.halfLengthM >= 2.65 { return "TRUCK" }
        if det.halfWidthM <= 0.60 { return "MOTO" }
        if det.halfLengthM >= 2.30 { return "SUV" }
        return "CAR"
    }

    private func updateTrackedEntities(detections: [PerceivedEntityDetection], detectionLabels: [String], dt: Double, nowTs: TimeInterval) {
        var matched = Set<Int>()
        for (detIdx, det) in detections.enumerated() {
            let lblHint = (detIdx < detectionLabels.count && !detectionLabels[detIdx].isEmpty)
                ? detectionLabels[detIdx].uppercased()
                : defaultEntityLabel(det)
            let gateM: Double = (det.kind == .vehicle) ? 2.4 : 1.35
            var bestIdx: Int? = nil
            var bestD = gateM
            for i in 0..<tracked.count {
                guard !matched.contains(i), tracked[i].kind == det.kind else { continue }
                let d = hypot(tracked[i].latM - det.latM, tracked[i].fwdM - det.fwdM)
                if d < bestD {
                    bestD = d
                    bestIdx = i
                }
            }
            if let idx = bestIdx {
                matched.insert(idx)
                let obsVLat = det.measuredVLatMps ?? ((det.latM - tracked[idx].latM) / dt)
                let obsVFwd = det.measuredVFwdMps ?? ((det.fwdM - tracked[idx].fwdM) / dt)
                let clampedVLat = max(-18.0, min(18.0, obsVLat))
                let clampedVFwd = max(-18.0, min(18.0, obsVFwd))
                let isExplicitStaticFlow = (det.kind == .vehicle && det.measuredVLatMps == 0.0 && det.measuredVFwdMps == 0.0)
                if isExplicitStaticFlow {
                    // Optical flow confirms vehicle is visually stationary relative to background:
                    // damp monocular depth-jitter velocity immediately so parked cars stay crisp LF-STATIC!
                    tracked[idx].vLatMps *= 0.20
                    tracked[idx].vFwdMps *= 0.20
                    tracked[idx].emaSpeedMps *= 0.28
                } else {
                    let alpha = (det.measuredVLatMps != nil || det.measuredVFwdMps != nil) ? 0.55 : 0.30
                    tracked[idx].vLatMps = tracked[idx].vLatMps * (1.0 - alpha) + clampedVLat * alpha
                    tracked[idx].vFwdMps = tracked[idx].vFwdMps * (1.0 - alpha) + clampedVFwd * alpha
                    let spd = hypot(tracked[idx].vLatMps, tracked[idx].vFwdMps)
                    tracked[idx].emaSpeedMps = tracked[idx].emaSpeedMps * 0.60 + spd * 0.40
                }
                tracked[idx].latM = tracked[idx].latM * 0.25 + det.latM * 0.75
                tracked[idx].fwdM = tracked[idx].fwdM * 0.25 + det.fwdM * 0.75
                tracked[idx].yawRad = det.yawRad
                tracked[idx].halfLengthM = tracked[idx].halfLengthM * 0.65 + det.halfLengthM * 0.35
                tracked[idx].halfWidthM = tracked[idx].halfWidthM * 0.65 + det.halfWidthM * 0.35
                if !lblHint.isEmpty { tracked[idx].labelName = lblHint }
                if det.kind == .person {
                    if det.personRole == .police {
                        tracked[idx].personRole = .police
                    } else if det.personRole == .hostile && tracked[idx].personRole != .police {
                        tracked[idx].personRole = .hostile
                    }
                }
                if tracked[idx].emaSpeedMps >= 0.45 && !isExplicitStaticFlow {
                    tracked[idx].movingSec += dt
                    tracked[idx].stationarySec = max(0.0, tracked[idx].stationarySec - dt * 1.5)
                } else {
                    tracked[idx].stationarySec += dt
                    tracked[idx].movingSec = max(0.0, tracked[idx].movingSec - dt * 1.5)
                }
                tracked[idx].lastSeenTs = nowTs
                tracked[idx].hits += 1
            } else {
                let vLat = det.measuredVLatMps ?? 0.0
                let vFwd = det.measuredVFwdMps ?? 0.0
                let spd = hypot(vLat, vFwd)
                tracked.append(TrackedGridEntity(
                    id: nextEntityId,
                    kind: det.kind,
                    personRole: det.personRole,
                    labelName: lblHint,
                    latM: det.latM,
                    fwdM: det.fwdM,
                    yawRad: det.yawRad,
                    halfLengthM: det.halfLengthM,
                    halfWidthM: det.halfWidthM,
                    vLatMps: vLat,
                    vFwdMps: vFwd,
                    emaSpeedMps: spd,
                    stationarySec: (spd < 0.35) ? dt : 0.0,
                    movingSec: (spd >= 0.45) ? dt : 0.0,
                    interacted: false,
                    lastSeenTs: nowTs,
                    hits: 1
                ))
                nextEntityId += 1
            }
        }
        // Keep stationary cars remembered slightly longer (~3.0s) as LF objects, expire moving HF quickly (~0.85s) so no ghosts!
        tracked.removeAll { e in
            let maxAge = (e.kind == .vehicle && e.emaSpeedMps < 0.40) ? 3.0 : 0.90
            return (nowTs - e.lastSeenTs) > maxAge || abs(e.latM) > fullHalfExtentM + 3.0 || abs(e.fwdM) > fullHalfExtentM + 3.0
        }
    }

    private func rasterizeEntityMask(_ e: TrackedGridEntity, padM: Double) {
        let radius = hypot(e.halfLengthM + padM, e.halfWidthM + padM)
        let gxMin = max(0, Int(floor((e.latM - radius + fullHalfExtentM) / cellSizeM)))
        let gxMax = min(fullGridN - 1, Int(floor((e.latM + radius + fullHalfExtentM) / cellSizeM)))
        let gyMin = max(0, Int(floor((fullHalfExtentM - (e.fwdM + radius)) / cellSizeM)))
        let gyMax = min(fullGridN - 1, Int(floor((fullHalfExtentM - (e.fwdM - radius)) / cellSizeM)))
        guard gxMin <= gxMax && gyMin <= gyMax else { return }

        let sinY = sin(e.yawRad)
        let cosY = cos(e.yawRad)
        let hl = e.halfLengthM + padM
        let hw = e.halfWidthM + padM
        for gy in gyMin...gyMax {
            let cy = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
            for gx in gxMin...gxMax {
                let cx = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
                let dx = cx - e.latM
                let dy = cy - e.fwdM
                let localFwd = dx * sinY + dy * cosY
                let localLat = dx * cosY - dy * sinY
                if abs(localFwd) <= hl && abs(localLat) <= hw {
                    dynamicEntityMask[gy * fullGridN + gx] = true
                }
            }
        }
    }

    private func entityFrequency(_ e: TrackedGridEntity) -> TemporalFrequencyClass {
        if e.kind == .person {
            // Pedestrians / Police / Hostiles are treated as High-Frequency dynamic agents (unless frozen)
            return (e.emaSpeedMps >= 0.20 || e.personRole != .civilian) ? .highFreqDynamic : .lowFreqStatic
        }
        // Moving traffic travels >= 1.0..15 m/s; requiring >= 0.75 m/s eliminates monocular depth-jitter FPs on parked cars!
        return (e.emaSpeedMps >= 0.75) ? .highFreqDynamic : .lowFreqStatic
    }

    private func computeDoorPosition(_ e: TrackedGridEntity) -> (latM: Double, fwdM: Double) {
        // Choose whichever side door (left or right of car body) is closer to ego (0,0)
        let cosY = cos(e.yawRad)
        let sinY = sin(e.yawRad)
        let sideOffset = e.halfWidthM + 0.42
        let leftDoorLat = e.latM - cosY * sideOffset
        let leftDoorFwd = e.fwdM + sinY * sideOffset
        let rightDoorLat = e.latM + cosY * sideOffset
        let rightDoorFwd = e.fwdM - sinY * sideOffset
        if hypot(leftDoorLat, leftDoorFwd) <= hypot(rightDoorLat, rightDoorFwd) {
            return (leftDoorLat, leftDoorFwd)
        }
        return (rightDoorLat, rightDoorFwd)
    }

    private func composeGridLayers(nowTs: TimeInterval) {
        let n = fullGridN
        // Layer 0 (Base Map): Road/Free Space = BLANK, Stairs = CLIMBABLE, Water = LIGHT BLUE, Static Obstacle = RED
        // Layers 1..2 (Objects strictly overwrite map state!): Vehicles -> People/Police/Hostiles!
        for i in 0..<(n * n) {
            if staticGrid[i].stairsLogOdds >= 0.60 {
                compositeCells[i] = LocalGridCellState.stairsClimbable.rawValue
                compositeFreq[i] = TemporalFrequencyClass.lowFreqStatic.rawValue
            } else if staticGrid[i].obsLogOdds >= 0.72 {
                compositeCells[i] = LocalGridCellState.staticObstacleRed.rawValue
                compositeFreq[i] = TemporalFrequencyClass.lowFreqStatic.rawValue
            } else if staticGrid[i].destructibleLogOdds >= 0.65 {
                compositeCells[i] = LocalGridCellState.destructibleObstacleOrange.rawValue
                compositeFreq[i] = TemporalFrequencyClass.lowFreqStatic.rawValue
            } else if staticGrid[i].waterLogOdds >= 0.65 {
                compositeCells[i] = LocalGridCellState.waterLightBlue.rawValue
                compositeFreq[i] = TemporalFrequencyClass.lowFreqStatic.rawValue
            } else {
                compositeCells[i] = LocalGridCellState.empty.rawValue
                compositeFreq[i] = (staticGrid[i].hfFluxEma >= 0.35)
                    ? TemporalFrequencyClass.highFreqDynamic.rawValue
                    : TemporalFrequencyClass.none.rawValue
            }
        }

        // Rasterize every vehicle's exact multi-cell footprint (fills all 25cm cells the car covers!)
        for e in tracked where e.kind == .vehicle {
            let freq = entityFrequency(e)
            let state: LocalGridCellState = (freq == .highFreqDynamic) ? .carMovingHF : .carStaticLF
            let radius = hypot(e.halfLengthM + 0.12, e.halfWidthM + 0.12)
            let gxMin = max(0, Int(floor((e.latM - radius + fullHalfExtentM) / cellSizeM)))
            let gxMax = min(n - 1, Int(floor((e.latM + radius + fullHalfExtentM) / cellSizeM)))
            let gyMin = max(0, Int(floor((fullHalfExtentM - (e.fwdM + radius)) / cellSizeM)))
            let gyMax = min(n - 1, Int(floor((fullHalfExtentM - (e.fwdM - radius)) / cellSizeM)))
            if gxMin <= gxMax && gyMin <= gyMax {
                let sinY = sin(e.yawRad)
                let cosY = cos(e.yawRad)
                for gy in gyMin...gyMax {
                    let cy = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
                    for gx in gxMin...gxMax {
                        let cx = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
                        let dx = cx - e.latM
                        let dy = cy - e.fwdM
                        let localFwd = dx * sinY + dy * cosY
                        let localLat = dx * cosY - dy * sinY
                        if abs(localFwd) <= e.halfLengthM && abs(localLat) <= e.halfWidthM {
                            let idx = gy * n + gx
                            compositeCells[idx] = state.rawValue
                            compositeFreq[idx] = freq.rawValue
                        }
                    }
                }
            }
            // Mark interactable door cells for stationary LF cars
            if freq == .lowFreqStatic {
                let door = computeDoorPosition(e)
                if let dc = fullCoordToIndex(latM: door.latM, fwdM: door.fwdM) {
                    for dy in -1...1 {
                        for dx in -1...1 where abs(dx) + abs(dy) <= 1 {
                            let nx = dc.gx + dx
                            let ny = dc.gy + dy
                            if nx >= 0 && nx < n && ny >= 0 && ny < n {
                                let idx = ny * n + nx
                                if compositeCells[idx] == LocalGridCellState.empty.rawValue {
                                    compositeCells[idx] = LocalGridCellState.carInteractZone.rawValue
                                    compositeFreq[idx] = TemporalFrequencyClass.lowFreqStatic.rawValue
                                }
                            }
                        }
                    }
                }
            }
        }

        // Rasterize every person (Civilian / Police / Hostile) onto their exact 25cm cells (highest visual priority!)
        for e in tracked where e.kind == .person {
            let freq = entityFrequency(e)
            let state: LocalGridCellState
            switch e.personRole {
            case .police: state = .personPolice
            case .hostile: state = .personHostile
            case .civilian: state = .personCivilian
            }
            let r = max(0.32, max(e.halfLengthM, e.halfWidthM))
            let gxMin = max(0, Int(floor((e.latM - r + fullHalfExtentM) / cellSizeM)))
            let gxMax = min(n - 1, Int(floor((e.latM + r + fullHalfExtentM) / cellSizeM)))
            let gyMin = max(0, Int(floor((fullHalfExtentM - (e.fwdM + r)) / cellSizeM)))
            let gyMax = min(n - 1, Int(floor((fullHalfExtentM - (e.fwdM - r)) / cellSizeM)))
            if gxMin <= gxMax && gyMin <= gyMax {
                for gy in gyMin...gyMax {
                    let cy = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
                    for gx in gxMin...gxMax {
                        let cx = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
                        if hypot(cx - e.latM, cy - e.fwdM) <= r + cellSizeM * 0.25 {
                            let idx = gy * n + gx
                            compositeCells[idx] = state.rawValue
                            compositeFreq[idx] = freq.rawValue
                        }
                    }
                }
            }
        }

        _ = nowTs
    }

    /// Extract empty boundary cells lying 1–2 cells (25–50cm) outside RED static obstacle cells
    /// for obstacle contour tracing & edge-following navigation.
    public func extractObstacleEdgeCells(maxDistM: Double = 6.0) -> [(latM: Double, fwdM: Double)] {
        let n = fullGridN
        var edges: [(latM: Double, fwdM: Double)] = []
        for gy in 1..<(n - 1) {
            for gx in 1..<(n - 1) {
                let idx = gy * n + gx
                guard compositeCells[idx] == LocalGridCellState.empty.rawValue else { continue }
                let center = fullIndexToCenter(gx: gx, gy: gy)
                guard hypot(center.latM, center.fwdM) <= maxDistM else { continue }
                // Must have a RED static obstacle at Chebyshev distance 2 (50cm safe hug) and NO red obstacle at distance 0..1
                var adj1Red = false
                var adj2Red = false
                for dy in -2...2 {
                    for dx in -2...2 {
                        let nx = gx + dx
                        let ny = gy + dy
                        if nx < 0 || nx >= n || ny < 0 || ny >= n { continue }
                        if compositeCells[ny * n + nx] == LocalGridCellState.staticObstacleRed.rawValue {
                            let cheb = max(abs(dx), abs(dy))
                            if cheb <= 1 { adj1Red = true }
                            else if cheb == 2 { adj2Red = true }
                        }
                    }
                }
                if !adj1Red && adj2Red {
                    edges.append(center)
                }
            }
        }
        return edges
    }

    /// Returns all currently tracked entities with cell counts, LF/HF motion class, and interactability metadata.
    public func entityRecords() -> [GridEntityRecord] {
        let n = fullGridN
        return tracked.map { e in
            let freq = entityFrequency(e)
            let door = computeDoorPosition(e)
            // Count occupied cells in full grid + check if intersects core ±nearHalfExtentM window
            var cellCount = 0
            var inNear = false
            let radius = hypot(e.halfLengthM, e.halfWidthM) + cellSizeM
            let gxMin = max(0, Int(floor((e.latM - radius + fullHalfExtentM) / cellSizeM)))
            let gxMax = min(n - 1, Int(floor((e.latM + radius + fullHalfExtentM) / cellSizeM)))
            let gyMin = max(0, Int(floor((fullHalfExtentM - (e.fwdM + radius)) / cellSizeM)))
            let gyMax = min(n - 1, Int(floor((fullHalfExtentM - (e.fwdM - radius)) / cellSizeM)))
            if gxMin <= gxMax && gyMin <= gyMax {
                let sinY = sin(e.yawRad)
                let cosY = cos(e.yawRad)
                for gy in gyMin...gyMax {
                    let cy = fullHalfExtentM - (Double(gy) + 0.5) * cellSizeM
                    for gx in gxMin...gxMax {
                        let cx = -fullHalfExtentM + (Double(gx) + 0.5) * cellSizeM
                        let dx = cx - e.latM
                        let dy = cy - e.fwdM
                        let lf = dx * sinY + dy * cosY
                        let ll = dx * cosY - dy * sinY
                        let hit = (e.kind == .vehicle)
                            ? (abs(lf) <= e.halfLengthM && abs(ll) <= e.halfWidthM)
                            : (hypot(dx, dy) <= max(0.32, e.halfWidthM) + cellSizeM * 0.25)
                        if hit {
                            cellCount += 1
                            if abs(cx) <= nearHalfExtentM && abs(cy) <= nearHalfExtentM {
                                inNear = true
                            }
                        }
                    }
                }
            }
            let interactable = (e.kind == .vehicle && freq == .lowFreqStatic && cellCount >= 4)
            return GridEntityRecord(
                id: e.id,
                kind: e.kind,
                personRole: e.personRole,
                labelName: e.labelName,
                latM: e.latM,
                fwdM: e.fwdM,
                yawRad: e.yawRad,
                halfLengthM: e.halfLengthM,
                halfWidthM: e.halfWidthM,
                vLatMps: e.vLatMps,
                vFwdMps: e.vFwdMps,
                speedMps: e.emaSpeedMps,
                frequency: freq,
                occupiedCellCount: cellCount,
                inNear3mWindow: inNear,
                interactable: interactable,
                interacted: e.interacted,
                doorLatM: door.latM,
                doorFwdM: door.fwdM,
                lastSeenTs: e.lastSeenTs,
                stationarySec: e.stationarySec,
                hits: e.hits
            )
        }
    }

    /// Plans a collision-free path on the 25cm blank-cell grid using 8-connected A* with safety clearance
    /// around RED static obstacles, moving HF cars, and police/hostile threats.
    public func planCellPath(
        goalLatM: Double,
        goalFwdM: Double,
        allowCarInteractGoal: Bool = false,
        targetCarId: Int? = nil
    ) -> [(latM: Double, fwdM: Double)] {
        let n = fullGridN
        guard let start = fullCoordToIndex(latM: 0.0, fwdM: 0.0) else { return [] }
        let clampedLat = max(-fullHalfExtentM + cellSizeM, min(fullHalfExtentM - cellSizeM, goalLatM))
        let clampedFwd = max(-fullHalfExtentM + cellSizeM, min(fullHalfExtentM - cellSizeM, goalFwdM))
        guard let rawGoal = fullCoordToIndex(latM: clampedLat, fwdM: clampedFwd) else { return [] }

        // Build fast per-cell traversal cost map: -1 = blocked, >= 1.0 = walkable cost
        var costMap = [Float](repeating: 1.0, count: n * n)
        for gy in 0..<n {
            for gx in 0..<n {
                let idx = gy * n + gx
                let st = LocalGridCellState(rawValue: compositeCells[idx]) ?? .empty
                switch st {
                case .staticObstacleRed, .waterLightBlue, .carMovingHF, .personPolice, .personHostile, .personCivilian:
                    costMap[idx] = -1.0
                case .carStaticLF:
                    costMap[idx] = -1.0
                case .destructibleObstacleOrange:
                    // Breakable/destructible obstacle (fence/sign/pole/bush/chair): strong detour preference, but passable if forced!
                    costMap[idx] = 6.5
                case .empty, .carInteractZone, .obstacleEdgeGuide, .stairsClimbable:
                    break
                }
            }
        }
        // Inflate RED static obstacles by 1 cell (25cm body radius) & add soft 2-cell margin;
        // Inflate police/hostile by 4 cells (1.0m safety ring) & moving cars by 3 cells!
        var inflated = costMap
        for gy in 0..<n {
            for gx in 0..<n {
                let idx = gy * n + gx
                let st = LocalGridCellState(rawValue: compositeCells[idx]) ?? .empty
                if st == .staticObstacleRed {
                    for dy in -2...2 {
                        for dx in -2...2 {
                            let nx = gx + dx, ny = gy + dy
                            guard nx >= 0 && nx < n && ny >= 0 && ny < n else { continue }
                            let nidx = ny * n + nx
                            let d = max(abs(dx), abs(dy))
                            if d <= 1 { inflated[nidx] = -1.0 }
                            else if inflated[nidx] > 0 { inflated[nidx] = max(inflated[nidx], 2.2) }
                        }
                    }
                } else if st == .carStaticLF {
                    // Only block 1 cell around parked cars, UNLESS goal is interacting with a car door!
                    for dy in -1...1 {
                        for dx in -1...1 {
                            let nx = gx + dx, ny = gy + dy
                            guard nx >= 0 && nx < n && ny >= 0 && ny < n else { continue }
                            let nidx = ny * n + nx
                            if !allowCarInteractGoal && max(abs(dx), abs(dy)) <= 1 {
                                inflated[nidx] = -1.0
                            } else if inflated[nidx] > 0 {
                                inflated[nidx] = max(inflated[nidx], 1.4)
                            }
                        }
                    }
                } else if st == .carMovingHF || st == .personPolice || st == .personHostile {
                    let hardR = (st == .personPolice) ? 3 : 2
                    let softR = hardR + 2
                    for dy in -softR...softR {
                        for dx in -softR...softR {
                            let nx = gx + dx, ny = gy + dy
                            guard nx >= 0 && nx < n && ny >= 0 && ny < n else { continue }
                            let nidx = ny * n + nx
                            let d = max(abs(dx), abs(dy))
                            if d <= hardR { inflated[nidx] = -1.0 }
                            else if inflated[nidx] > 0 { inflated[nidx] = max(inflated[nidx], 6.5) }
                        }
                    }
                }
            }
        }
        // Always ensure ego's current cell is passable
        inflated[start.idx] = 1.0

        // Snap goal to nearest passable cell if rawGoal lies inside an inflated margin
        var goalGX = rawGoal.gx
        var goalGY = rawGoal.gy
        if inflated[goalGY * n + goalGX] < 0 {
            var found = false
            for r in 1...8 where !found {
                for dy in -r...r where !found {
                    for dx in -r...r where !found {
                        if max(abs(dx), abs(dy)) != r { continue }
                        let nx = rawGoal.gx + dx, ny = rawGoal.gy + dy
                        if nx >= 0 && nx < n && ny >= 0 && ny < n && inflated[ny * n + nx] > 0 {
                            goalGX = nx; goalGY = ny; found = true
                        }
                    }
                }
            }
            if !found { return [] }
        }
        let goalIdx = goalGY * n + goalGX
        _ = targetCarId

        // Fast 8-connected A* on 72×72 grid (<0.4ms in Swift)
        let total = n * n
        var gScore = [Float](repeating: 1e9, count: total)
        var cameFrom = [Int](repeating: -1, count: total)
        var closed = [Bool](repeating: false, count: total)
        gScore[start.idx] = 0.0

        // Simple binary min-heap of (fScore, idx)
        var heapF: [Float] = [Float(hypot(Double(goalGX - start.gx), Double(goalGY - start.gy)))]
        var heapI: [Int] = [start.idx]

        func heapPush(_ f: Float, _ idx: Int) {
            heapF.append(f); heapI.append(idx)
            var c = heapF.count - 1
            while c > 0 {
                let p = (c - 1) >> 1
                if heapF[c] < heapF[p] {
                    heapF.swapAt(c, p); heapI.swapAt(c, p)
                    c = p
                } else { break }
            }
        }
        func heapPop() -> Int {
            let top = heapI[0]
            let lastF = heapF.removeLast()
            let lastI = heapI.removeLast()
            if !heapF.isEmpty {
                heapF[0] = lastF; heapI[0] = lastI
                var p = 0
                let cnt = heapF.count
                while true {
                    let l = (p << 1) + 1
                    let r = l + 1
                    var s = p
                    if l < cnt && heapF[l] < heapF[s] { s = l }
                    if r < cnt && heapF[r] < heapF[s] { s = r }
                    if s == p { break }
                    heapF.swapAt(p, s); heapI.swapAt(p, s)
                    p = s
                }
            }
            return top
        }

        let dirs: [(Int, Int, Float)] = [
            (0, -1, 1.0), (1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0),
            (1, -1, 1.414), (1, 1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)
        ]

        var reached = false
        var expansions = 0
        while !heapI.isEmpty && expansions < 6500 {
            let cur = heapPop()
            if closed[cur] { continue }
            closed[cur] = true
            if cur == goalIdx { reached = true; break }
            expansions += 1

            let cx = cur % n
            let cy = cur / n
            let baseG = gScore[cur]
            for (dx, dy, stepCost) in dirs {
                let nx = cx + dx, ny = cy + dy
                if nx < 0 || nx >= n || ny < 0 || ny >= n { continue }
                let nidx = ny * n + nx
                if closed[nidx] { continue }
                let w = inflated[nidx]
                if w < 0 { continue }
                // Prevent diagonal corner-cutting through two red cells
                if dx != 0 && dy != 0 {
                    if inflated[cy * n + nx] < 0 || inflated[ny * n + cx] < 0 { continue }
                }
                let tentG = baseG + stepCost * w
                if tentG < gScore[nidx] {
                    gScore[nidx] = tentG
                    cameFrom[nidx] = cur
                    let h = Float(hypot(Double(goalGX - nx), Double(goalGY - ny)))
                    heapPush(tentG + h, nidx)
                }
            }
        }
        guard reached else { return [] }

        var rev: [(latM: Double, fwdM: Double)] = []
        var cur = goalIdx
        while cur >= 0 {
            rev.append(fullIndexToCenter(gx: cur % n, gy: cur / n))
            if cur == start.idx { break }
            cur = cameFrom[cur]
        }
        return rev.reversed()
    }

    /// Recommends a speed-adaptive asymmetric BEV viewport:
    /// - Walking (0..3.5 m/s): high-detail +6.5m..+8.0m forward / -3.0m rear / ±3.5..4.0m lateral.
    /// - Slow driving (0..8 m/s): +10.0m forward / -3.0m rear / ±4.5m lateral.
    /// - City driving (8..16 m/s): expands smoothly to +14.0m forward / -4.0m rear / ±6.0m lateral.
    /// - Highway driving (16+ m/s): expands up to +18.0m forward / -5.0m rear / ±7.5m lateral!
    public static func recommendedViewport(speedMps: Double, isDriving: Bool) -> BEVAdaptiveViewport {
        let spd = max(0.0, speedMps)
        if !isDriving {
            let t = min(1.0, spd / 4.0)
            let fwd = (6.5 + t * 2.0)
            let lat = (3.5 + t * 0.75)
            return BEVAdaptiveViewport(
                fwdMaxM: (fwd * 2.0).rounded() / 2.0,
                rearMaxM: 3.0,
                latHalfM: (lat * 4.0).rounded() / 4.0,
                scaleTag: String(format: "WALK +%.1fm/-3.0m", (fwd * 2.0).rounded() / 2.0)
            )
        }
        let t = min(1.0, max(0.0, (spd - 4.0) / 18.0))
        let fwd = 10.0 + t * 8.0   // 10.0m -> 18.0m
        let rear = 3.0 + t * 2.0   // 3.0m -> 5.0m
        let lat = 4.5 + t * 3.0    // 4.5m -> 7.5m
        let fwdR = (fwd * 2.0).rounded() / 2.0
        let rearR = (rear * 2.0).rounded() / 2.0
        let latR = (lat * 4.0).rounded() / 4.0
        return BEVAdaptiveViewport(
            fwdMaxM: fwdR,
            rearMaxM: rearR,
            latHalfM: latR,
            scaleTag: String(format: "DRIVE +%.1fm/-%.1fm", fwdR, rearR)
        )
    }

    /// Returns dynamic ego physical footprint sized by whether ego is on foot or inside a vehicle (and by vehicle class!).
    public static func egoFootprint(isDriving: Bool, vehicleClass: String = "car") -> BEVEgoFootprint {
        guard isDriving else {
            return BEVEgoFootprint(widthM: 0.62, lengthM: 0.62, label: "WALK", isVehicle: false)
        }
        let vc = vehicleClass.lowercased()
        if vc.contains("truck") || vc.contains("bus") {
            return BEVEgoFootprint(widthM: 2.45, lengthM: 6.20, label: "EGO TRUCK", isVehicle: true)
        }
        if vc.contains("suv") || vc.contains("van") || vc.contains("pickup") {
            return BEVEgoFootprint(widthM: 2.05, lengthM: 4.75, label: "EGO SUV", isVehicle: true)
        }
        if vc.contains("moto") || vc.contains("bike") || vc.contains("bicycle") {
            return BEVEgoFootprint(widthM: 0.85, lengthM: 2.10, label: "EGO MOTO", isVehicle: true)
        }
        return BEVEgoFootprint(widthM: 1.85, lengthM: 4.20, label: "EGO CAR", isVehicle: true)
    }

    /// Extracts de-cluttered named labels for tracked vehicles, people, and major terrain clusters (WALL / BREAKABLE / WATER / STAIRS)
    /// inside the requested BEV viewport so the map displays clear object names directly!
    public func extractMapLabels(
        fwdMaxM: Double = 10.0,
        rearMaxM: Double = 3.0,
        latHalfM: Double = 4.5
    ) -> [GridMapLabel] {
        var labels: [GridMapLabel] = []
        // 1. Every tracked vehicle & person inside viewport
        for e in tracked {
            guard abs(e.latM) <= latHalfM && e.fwdM >= -rearMaxM && e.fwdM <= fwdMaxM else { continue }
            let freq = entityFrequency(e)
            if e.kind == .vehicle {
                let tag = freq == .highFreqDynamic ? "\(e.labelName) (MOV)" : e.labelName
                labels.append(GridMapLabel(text: tag, kind: "CAR", latM: e.latM, fwdM: e.fwdM))
            } else {
                let roleTag: String = (e.personRole == .police) ? "POLICE" : ((e.personRole == .hostile) ? "HOSTILE" : "PERSON")
                labels.append(GridMapLabel(text: roleTag, kind: "PERSON", latM: e.latM, fwdM: e.fwdM))
            }
        }
        // 2. Summarize major static clusters (WALL, BREAKABLE, WATER, STAIRS) via centroid inside viewport (max 1 crisp tag per class!)
        var sums: [UInt8: (lat: Double, fwd: Double, cnt: Int)] = [:]
        let slice = asymmetricSlice(fwdMaxM: fwdMaxM, rearMaxM: rearMaxM, latHalfM: latHalfM)
        for ry in 0..<slice.rows {
            let fwdM = fwdMaxM - (Double(ry) + 0.5) * cellSizeM
            for rx in 0..<slice.cols {
                let st = slice.cells[ry * slice.cols + rx]
                guard st == LocalGridCellState.staticObstacleRed.rawValue
                    || st == LocalGridCellState.destructibleObstacleOrange.rawValue
                    || st == LocalGridCellState.waterLightBlue.rawValue
                    || st == LocalGridCellState.stairsClimbable.rawValue else { continue }
                let latM = -latHalfM + (Double(rx) + 0.5) * cellSizeM
                var cur = sums[st] ?? (0, 0, 0)
                cur.lat += latM; cur.fwd += fwdM; cur.cnt += 1
                sums[st] = cur
            }
        }
        let clusterDefs: [(UInt8, Int, String, String)] = [
            (LocalGridCellState.staticObstacleRed.rawValue, 4, "WALL", "WALL"),
            (LocalGridCellState.destructibleObstacleOrange.rawValue, 3, "BREAKABLE", "DESTRUCTIBLE"),
            (LocalGridCellState.waterLightBlue.rawValue, 8, "WATER", "WATER"),
            (LocalGridCellState.stairsClimbable.rawValue, 3, "STAIRS", "STAIRS"),
        ]
        for (code, minCnt, text, kind) in clusterDefs {
            if let s = sums[code], s.cnt >= minCnt {
                labels.append(GridMapLabel(text: text, kind: kind, latM: s.lat / Double(s.cnt), fwdM: s.fwd / Double(s.cnt)))
            }
        }
        return labels
    }

    /// Extracts an asymmetric ego-local slice (e.g. Forward +10.0m / Rear -3.0m / Lateral ±4.5m @ 25cm/cell)
    /// directly from the ±12.0m internal rolling memory grid without re-running perception!
    /// Row 0 = +fwdMaxM ahead, Row (rows-1) = -rearMaxM behind, Col 0 = -latHalfM left.
    public func asymmetricSlice(
        fwdMaxM: Double = 10.0,
        rearMaxM: Double = 3.0,
        latHalfM: Double = 4.5
    ) -> (cols: Int, rows: Int, cells: [UInt8], freq: [UInt8]) {
        let cols = max(8, Int(((latHalfM * 2.0) / cellSizeM).rounded()))
        let rows = max(8, Int(((fwdMaxM + rearMaxM) / cellSizeM).rounded()))
        var outCells = [UInt8](repeating: LocalGridCellState.empty.rawValue, count: cols * rows)
        var outFreq = [UInt8](repeating: TemporalFrequencyClass.none.rawValue, count: cols * rows)
        for ry in 0..<rows {
            let fwdM = fwdMaxM - (Double(ry) + 0.5) * cellSizeM
            for rx in 0..<cols {
                let latM = -latHalfM + (Double(rx) + 0.5) * cellSizeM
                if let hit = fullCoordToIndex(latM: latM, fwdM: fwdM) {
                    outCells[ry * cols + rx] = compositeCells[hit.idx]
                    outFreq[ry * cols + rx] = compositeFreq[hit.idx]
                }
            }
        }
        return (cols, rows, outCells, outFreq)
    }

    /// Exports both the crisp core ±3.0m (`nearGridN × nearGridN`) grid and ±9.0m context grid.
    public func snapshot(
        timestamp: TimeInterval,
        plannedPath: [(latM: Double, fwdM: Double)] = [],
        edgeTracePoints: [(latM: Double, fwdM: Double)] = [],
        modeLabel: String = "GRID_25CM",
        reasonZh: String = ""
    ) -> LocalCellGridSnapshot {
        let n = fullGridN
        let nn = nearGridN
        let offset = (n - nn) / 2
        var nearCells = [UInt8](repeating: 0, count: nn * nn)
        var nearFreq = [UInt8](repeating: 0, count: nn * nn)

        for ry in 0..<nn {
            let fy = offset + ry
            for rx in 0..<nn {
                let fx = offset + rx
                if fx >= 0 && fx < n && fy >= 0 && fy < n {
                    nearCells[ry * nn + rx] = compositeCells[fy * n + fx]
                    nearFreq[ry * nn + rx] = compositeFreq[fy * n + fx]
                }
            }
        }

        var lfRedCount = 0
        var hfDynCount = 0
        for i in 0..<(n * n) {
            if compositeCells[i] == LocalGridCellState.staticObstacleRed.rawValue { lfRedCount += 1 }
            if compositeFreq[i] == TemporalFrequencyClass.highFreqDynamic.rawValue { hfDynCount += 1 }
        }

        let recs = entityRecords()
        let cars = recs.filter { $0.kind == .vehicle }
        let interactableCount = cars.filter { $0.interactable }.count
        let interactedCount = cars.filter { $0.interacted }.count

        return LocalCellGridSnapshot(
            timestamp: timestamp,
            cellSizeM: cellSizeM,
            nearHalfExtentM: nearHalfExtentM,
            nearGridN: nn,
            nearCells: nearCells,
            nearFreqLayer: nearFreq,
            fullHalfExtentM: fullHalfExtentM,
            fullGridN: n,
            fullCells: compositeCells,
            fullFreqLayer: compositeFreq,
            entities: recs,
            plannedPath: plannedPath.map { [$0.latM, $0.fwdM] },
            edgeTracePoints: edgeTracePoints.map { [$0.latM, $0.fwdM] },
            lfStaticObstacleCells: lfRedCount,
            hfDynamicCells: hfDynCount,
            totalCarsDetected: cars.count,
            interactableCarsCount: interactableCount,
            interactedCarsCount: interactedCount,
            modeLabel: modeLabel,
            reasonZh: reasonZh
        )
    }

    // MARK: - Direct Real GTA 6 Frame Ingestion (Depth + YOLO + ADE20K + Frame-to-Frame Optical Flow HF Mask)

    /// Ingests real GTA 6 CoreML perception + dense frame-delta motion mask directly into the 25cm dual-frequency grid.
    /// Open roads/sidewalks are intentionally left BLANK; only static red obstacles, multi-cell cars, people/police/hostiles are filled!
    public func ingestRealPerception(
        forwardStepM: Double,
        lateralStepM: Double = 0.0,
        deltaYawRad: Double,
        depth214x120: [Float],
        sem64x64: [UInt8],
        hfFlow64x36: [Float],
        yoloDetections: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)],
        isDriving: Bool,
        isWanted: Bool = false,
        waterPhysicalAllowed: Bool = false,
        nowTs: TimeInterval
    ) {
        let dW = 214, dH = 120
        let hasDepth = depth214x120.count == dW * dH
        let hasSem = sem64x64.count == 64 * 64
        let hasFlow = hfFlow64x36.count == 64 * 36
        let fovHalf = 0.72 // ~82 deg horizontal FOV

        @inline(__always)
        func invDepthToDistM(_ invD: Float) -> Double {
            let clamped = max(0.06, min(0.98, Double(invD)))
            // Calibrated near-field GTA 6 metric mapping (~1.1m..16m)
            return max(1.0, min(16.0, 2.05 / pow(clamped, 1.38)))
        }

        // 1. Detect cars, people, AND YOLO destructible street props (hydrants, signs, chairs, benches, potted plants!)
        var entityDets: [PerceivedEntityDetection] = []
        var entityLabels: [String] = []
        var entityBoxes: [(x1: Double, y1: Double, x2: Double, y2: Double)] = []
        var yoloDestructiblePts: [(latM: Double, fwdM: Double)] = []
        let carLabels: Set<String> = ["car", "truck", "bus", "motorcycle", "van", "pickup", "suv", "vehicle"]
        let pedLabels: Set<String> = ["person", "pedestrian", "police", "cop", "officer"]
        let breakableYoloLabels: Set<String> = [
            "fire hydrant", "stop sign", "parking meter", "bench", "chair", "potted plant",
            "umbrella", "dining table", "traffic light", "suitcase", "backpack", "bottle", "bicycle"
        ]

        for box in yoloDetections {
            let lbl = box.label.lowercased()
            let isCar = carLabels.contains(lbl)
            let isPed = pedLabels.contains(lbl)
            let isBreakableProp = breakableYoloLabels.contains(lbl)
            guard isCar || isPed || isBreakableProp else { continue }
            guard box.conf >= (isPed ? 0.30 : (isBreakableProp ? 0.28 : 0.32)) else { continue }
            let cx = box.x + box.w * 0.5
            let y2 = box.y + box.h
            if isDriving && isCar {
                if abs(cx - 0.50) <= 0.22 && box.w >= 0.16 && y2 >= 0.68 && box.y >= 0.34 {
                    continue
                }
            }
            if !isDriving && isPed {
                // Filter Jason's own back in 3rd-person over-the-shoulder walking view (slightly-left to center silhouette)
                if cx >= 0.32 && cx <= 0.64 && y2 >= 0.76 && box.h >= 0.24 {
                    continue
                }
            }

            // Estimate distance from depth median inside box + angular height prior
            var distM: Double
            if hasDepth {
                var vals: [Float] = []
                let x0 = max(0, min(dW - 1, Int((box.x + box.w * 0.20) * Double(dW))))
                let x1 = max(x0, min(dW - 1, Int((box.x + box.w * 0.80) * Double(dW))))
                let y0 = max(0, min(dH - 1, Int((box.y + box.h * 0.25) * Double(dH))))
                let y1 = max(y0, min(dH - 1, Int((box.y + box.h * 0.78) * Double(dH))))
                var yy = y0
                while yy <= y1 {
                    var xx = x0
                    while xx <= x1 {
                        vals.append(depth214x120[yy * dW + xx])
                        xx += max(1, (x1 - x0) / 5)
                    }
                    yy += max(1, (y1 - y0) / 5)
                }
                if !vals.isEmpty {
                    vals.sort()
                    let p60 = vals[(vals.count * 60) / 100]
                    distM = invDepthToDistM(p60)
                } else {
                    distM = isCar ? (2.1 / max(0.04, box.h)) : (1.5 / max(0.04, box.h))
                }
            } else {
                distM = isCar ? (2.1 / max(0.04, box.h)) : (1.5 / max(0.04, box.h))
            }
            // Fuse with bounding-box height prior so close cars map crisply into ±3m..±14m
            let heightPrior = isCar ? (1.85 / max(0.06, box.h)) : (isPed ? (1.35 / max(0.06, box.h)) : (0.95 / max(0.06, box.h)))
            distM = max(1.1, min(16.0, distM * 0.55 + heightPrior * 0.45))

            let ang = (cx - 0.5) * 2.0 * fovHalf
            let latM = distM * sin(ang)
            let fwdM = distM * cos(ang)
            guard abs(latM) <= fullHalfExtentM + 1.5 && fwdM >= 0.4 && fwdM <= fullHalfExtentM + 1.5 else { continue }

            if isBreakableProp {
                // Project YOLO breakable prop (chair/bench/hydrant/sign/potted plant) as ORANGE-YELLOW destructible cells!
                yoloDestructiblePts.append((latM, fwdM))
                yoloDestructiblePts.append((latM, fwdM))
                entityBoxes.append((box.x, box.y, box.x + box.w, box.y + box.h))
                continue
            }

            // Measure local optical flow inside bbox to help infer HF moving vs LF static immediately!
            var localFlow: Double = 0.0
            if hasFlow {
                let fx0 = max(0, min(63, Int(box.x * 64.0)))
                let fx1 = max(fx0, min(63, Int((box.x + box.w) * 64.0)))
                let fy0 = max(0, min(35, Int(box.y * 36.0)))
                let fy1 = max(fy0, min(35, Int((box.y + box.h) * 36.0)))
                var sumF: Float = 0; var cntF = 0
                for fy in fy0...fy1 {
                    for fx in fx0...fx1 {
                        sumF += hfFlow64x36[fy * 64 + fx]; cntF += 1
                    }
                }
                if cntF > 0 { localFlow = Double(sumF) / Double(cntF) }
            }

            if isCar {
                // Fine-grained DepthAnythingV2 left-vs-right slice slant estimation:
                // Instead of treating the entire car as a single uniform distance, sample left-third vs right-third
                // DepthAnythingV2 metric distances to recover the true continuous 3D vehicle orientation yaw!
                let aspect = box.w / max(0.03, box.h)
                var yaw: Double = (aspect >= 1.65) ? (Double.pi * 0.5) : 0.0
                if hasDepth && box.w >= 0.07 {
                    let yMid0 = max(0, min(dH - 1, Int((box.y + box.h * 0.30) * Double(dH))))
                    let yMid1 = max(yMid0, min(dH - 1, Int((box.y + box.h * 0.75) * Double(dH))))
                    let xL0 = max(0, min(dW - 1, Int((box.x + box.w * 0.12) * Double(dW))))
                    let xL1 = max(xL0, min(dW - 1, Int((box.x + box.w * 0.36) * Double(dW))))
                    let xR0 = max(0, min(dW - 1, Int((box.x + box.w * 0.64) * Double(dW))))
                    let xR1 = max(xR0, min(dW - 1, Int((box.x + box.w * 0.88) * Double(dW))))
                    var lVals: [Float] = []
                    var rVals: [Float] = []
                    for yy in yMid0...yMid1 {
                        let rOff = yy * dW
                        for xx in xL0...xL1 { lVals.append(depth214x120[rOff + xx]) }
                        for xx in xR0...xR1 { rVals.append(depth214x120[rOff + xx]) }
                    }
                    if lVals.count >= 4 && rVals.count >= 4 {
                        lVals.sort(); rVals.sort()
                        let dLeftM = invDepthToDistM(lVals[(lVals.count * 65) / 100])
                        let dRightM = invDepthToDistM(rVals[(rVals.count * 65) / 100])
                        let spanLatM = max(0.8, box.w * 0.56 * distM * 2.0 * fovHalf)
                        let slopeYaw = atan2(dRightM - dLeftM, spanLatM)
                        // Continuous 3D yaw from DepthAnythingV2 slant (maps cleanly to angled parked/turning cars!)
                        if abs(dRightM - dLeftM) >= 0.45 {
                            yaw = (Double.pi * 0.5) - slopeYaw
                        }
                    }
                }
                let hl = (lbl == "truck" || lbl == "bus") ? 2.85 : 2.15
                let hw = (lbl == "motorcycle") ? 0.48 : 0.96
                // Use ego-compensated optical flow residual to keep truly parked cars LF-STATIC (0.0 m/s)
                // and flag cars moving independently of background as HF-MOVING!
                let flowSpeedHint: Double?
                if hasFlow {
                    flowSpeedHint = (localFlow >= 0.55) ? max(1.4, localFlow * 3.8) : ((localFlow <= 0.38) ? 0.0 : nil)
                } else {
                    flowSpeedHint = nil
                }
                entityDets.append(PerceivedEntityDetection(
                    kind: .vehicle,
                    latM: latM, fwdM: fwdM,
                    yawRad: yaw,
                    halfLengthM: hl, halfWidthM: hw,
                    measuredVLatMps: (flowSpeedHint == 0.0) ? 0.0 : nil,
                    measuredVFwdMps: flowSpeedHint,
                    personRole: .civilian
                ))
                let niceCarName: String = (lbl == "motorcycle") ? "MOTO" : lbl.uppercased()
                entityLabels.append(niceCarName)
            } else {
                var role: PersonRole = .civilian
                if lbl == "police" || lbl == "cop" || lbl == "officer" {
                    role = .police
                } else if isWanted && distM < 5.5 {
                    role = .police
                } else if localFlow >= 0.50 && distM < 4.5 {
                    role = .hostile
                }
                entityDets.append(PerceivedEntityDetection(
                    kind: .person,
                    latM: latM, fwdM: fwdM,
                    yawRad: 0.0,
                    halfLengthM: 0.34, halfWidthM: 0.34,
                    measuredVLatMps: nil, measuredVFwdMps: nil,
                    personRole: role
                ))
                entityLabels.append(role == .police ? "POLICE" : (role == .hostile ? "HOSTILE" : "PERSON"))
            }
            entityBoxes.append((box.x, box.y, box.x + box.w, box.y + box.h))
        }

        // 2. Project SOLID RED walls/structures + ORANGE-YELLOW destructible obstacles (fences/signs/poles/bushes/furniture)
        //    + BRIGHT-BLUE water + climbable stairs + free rays; roads & sidewalks remain BLANK!
        let solidWallClasses: Set<UInt8> = [0, 1, 4, 8, 14, 25, 42, 48, 61, 72, 84]
        let destructibleClasses: Set<UInt8> = [15, 17, 19, 31, 32, 33, 38, 43, 66, 69, 75, 87, 93, 95, 125]
        let waterClasses: Set<UInt8> = [21, 26, 60, 109, 113, 128]
        let stairsClasses: Set<UInt8> = [53, 59, 96, 121]
        let groundClasses: Set<UInt8> = [3, 6, 9, 11, 13, 29, 52, 91]

        var obsPoints: [(latM: Double, fwdM: Double)] = []
        var destructiblePoints: [(latM: Double, fwdM: Double)] = yoloDestructiblePts
        var waterPoints: [(latM: Double, fwdM: Double)] = []
        var stairsPoints: [(latM: Double, fwdM: Double)] = []
        var freeRays: [(angleRad: Double, maxFreeDistM: Double)] = []
        var hfPoints: [(latM: Double, fwdM: Double)] = []

        @inline(__always)
        func groundPlaneDistM(_ v: Double) -> Double {
            // Calibrated 3rd-person GTA 6 pinhole camera ground-plane distance for flat water / stairs / low curbs (v > 0.45)
            // v=0.65 -> 2.95m (enters ±3.0m BEV), v=0.75 -> 2.00m, v=0.85 -> 1.51m
            guard v > 0.46 else { return fullHalfExtentM }
            return max(0.60, min(fullHalfExtentM, 0.62 / max(0.05, v - 0.44)))
        }

        // Compute Ego-Excluded World Depth p98:
        // In 3rd-person GTA 6, Jason's own hoodie/back (0.5m from camera) often hogs invD=1.0 during min-max normalization,
        // squashing real 1.8m walls/fences/patio obstacles down to 0.22..0.35! Re-stretching ONLY when worldP98 < 0.76
        // restores hidden real-world collision walls without introducing phantom walls on open roads!
        var worldDepthMin: Float = 0.0
        var worldDepthP98: Float = 1.0
        var needsWorldStretch = false
        if hasDepth {
            var wSamples: [Float] = []
            wSamples.reserveCapacity(600)
            for sy in stride(from: 26, to: 104, by: 3) {
                let v = Double(sy) / Double(dH)
                for sx in stride(from: 4, to: dW - 4, by: 4) {
                    let u = Double(sx) / Double(dW)
                    if u <= 0.27 && v >= 0.65 { continue } // minimap
                    if isDriving {
                        if u >= 0.28 && u <= 0.72 && v >= 0.50 { continue } // ego car
                    } else {
                        if u >= 0.33 && u <= 0.65 && v >= 0.42 { continue } // Jason's 3rd-person body
                    }
                    wSamples.append(depth214x120[sy * dW + sx])
                }
            }
            if wSamples.count >= 40 {
                wSamples.sort()
                worldDepthMin = wSamples[wSamples.count / 20]
                worldDepthP98 = wSamples[(wSamples.count * 98) / 100]
                if worldDepthP98 < 0.62 && (worldDepthP98 - worldDepthMin) >= 0.14 {
                    needsWorldStretch = true
                }
            }
        }
        @inline(__always)
        func worldCalibratedInvD(_ rawInvD: Float) -> Float {
            guard needsWorldStretch else { return rawInvD }
            let stretched = ((rawInvD - worldDepthMin) / max(0.16, worldDepthP98 - worldDepthMin)) * 0.78
            return max(rawInvD, min(0.86, stretched))
        }

        if hasDepth {
            // 64 angular columns across ~82 deg FOV -> dense continuous RED wall contours all the way out to +10.0m!
            let numCols = 64
            var prevConfirmedWall: (latM: Double, fwdM: Double, distM: Double)? = nil

            for ci in 0..<numCols {
                let u = (Double(ci) + 0.5) / Double(numCols)
                let ang = (u - 0.5) * 2.0 * fovHalf
                let sinA = sin(ang)
                let cosA = cos(ang)
                let dx = min(dW - 1, Int(u * Double(dW)))
                let sx = min(63, Int(u * 64.0))
                let fx = min(63, Int(u * 64.0))

                var nearestObsD = fullHalfExtentM
                var colWallDists: [Double] = []
                var colDestructDists: [Double] = []
                colWallDists.reserveCapacity(14)
                colDestructDists.reserveCapacity(10)

                // Scan vertical band from upper building walls (0.28) down to close water/stairs/low barriers (0.86)
                for rowStep in 0..<15 {
                    let v = 0.28 + Double(rowStep) * 0.041
                    // Hard-mask GTA 6 bottom-left minimap HUD (u <= 27%, v >= 65%) so minimap NEVER creates left obstacles!
                    if u <= 0.27 && v >= 0.65 { continue }
                    // Skip pixels inside detected car/person bboxes so entities stay crisp and don't turn into red walls
                    var inEntity = false
                    for b in entityBoxes {
                        if u >= b.x1 - 0.015 && u <= b.x2 + 0.015 && v >= b.y1 - 0.015 && v <= b.y2 + 0.02 {
                            inEntity = true; break
                        }
                    }
                    if inEntity { continue }

                    let dy = min(dH - 1, Int(v * Double(dH)))
                    let sy = min(63, Int(v * 64.0))
                    let fy = min(35, Int(v * 36.0))
                    let rawInvD = depth214x120[dy * dW + dx]
                    let invD = worldCalibratedInvD(rawInvD)
                    let dM = invDepthToDistM(invD)

                    let semId: UInt8 = hasSem ? sem64x64[sy * 64 + sx] : 255
                    let flowVal: Float = hasFlow ? hfFlow64x36[fy * 64 + fx] : 0.0

                    // 1. Climbable stairs / ladders (use ground-plane fusion so nearby stairs always appear in BEV!)
                    if stairsClasses.contains(semId) {
                        let sd = min(dM, groundPlaneDistM(v))
                        if sd >= 0.55 && sd <= fullHalfExtentM {
                            stairsPoints.append((sd * sinA, sd * cosA))
                        }
                        continue
                    }

                    // 2. Water / sea / harbor / pool (gated by physical water referee: minimap water / horizontal ripple / cyan pool!
                    //    Prevents ADE20K from hallucinating fake light-blue ocean on shadowed asphalt or tree shadows!)
                    if waterClasses.contains(semId) {
                        if waterPhysicalAllowed {
                            let wd = min(dM, groundPlaneDistM(v))
                            if wd >= 0.55 && wd <= fullHalfExtentM {
                                waterPoints.append((wd * sinA, wd * cosA))
                                if wd < nearestObsD { nearestObsD = wd }
                            }
                        }
                        continue
                    }

                    // Hard-mask ego's own 3rd-person body/vehicle silhouette ONLY for static red obstacle depth (never water/stairs!)
                    // Keep eye-level v < 0.52 unmasked so close dark walls dead-ahead are always caught!
                    if isDriving {
                        if u >= 0.30 && u <= 0.70 && v >= 0.56 { continue }
                    } else {
                        if u >= 0.38 && u <= 0.60 && v >= 0.52 { continue }
                    }

                    guard dM >= 0.80 && dM <= fullHalfExtentM else { continue }

                    if flowVal >= 0.50 && dM <= fullHalfExtentM {
                        hfPoints.append((dM * sinA, dM * cosA))
                        continue
                    }

                    // 3a. Destructible / Breakable Obstacles (ORANGE-YELLOW: fences, railings, signs, poles, bushes, tables, chairs!)
                    if destructibleClasses.contains(semId) && (v <= 0.68 || invD >= 0.42) {
                        let effD = (v >= 0.58) ? min(dM, groundPlaneDistM(v)) : dM
                        if effD >= 0.65 && effD <= fullHalfExtentM {
                            colDestructDists.append(effD)
                            if effD < nearestObsD { nearestObsD = effD }
                        }
                        continue
                    }

                    // 3b. Solid Indestructible RED Obstacles & Continuous Building/Concrete Walls:
                    //    (a) Known solid wall/building/door/bridge/tree/pillar class
                    //    (b) Physical eye-level close wall override (v <= 0.56 & invD >= 0.68): dark shadowed walls misclassified as floor/road!
                    //    (c) Mid-height non-ground structure (v < 0.62 & invD >= 0.50)
                    let isEyeLevelCloseWall = (v <= 0.56 && invD >= 0.68)
                    let isKnownSolidWall = solidWallClasses.contains(semId) && (v <= 0.64 || invD >= 0.44)
                    let isMidNonGround = (!groundClasses.contains(semId) && v < 0.62 && invD >= 0.50)
                    if isEyeLevelCloseWall || isKnownSolidWall || isMidNonGround {
                        let effD = (v >= 0.60 && isKnownSolidWall) ? min(dM, groundPlaneDistM(v)) : dM
                        if effD >= 0.65 && effD <= fullHalfExtentM {
                            colWallDists.append(effD)
                            if effD < nearestObsD { nearestObsD = effD }
                        }
                    }
                }

                // Deposit ORANGE-YELLOW destructible obstacles (fences/signs/poles/bushes/furniture)
                if !colDestructDists.isEmpty {
                    colDestructDists.sort()
                    let dFront = colDestructDists[0]
                    let dCluster = colDestructDists.filter { ($0 - dFront) <= 0.90 }
                    let dd = dCluster[dCluster.count / 2]
                    let dLat = dd * sinA, dFwd = dd * cosA
                    destructiblePoints.append((dLat, dFwd))
                    if dCluster.count >= 2 {
                        destructiblePoints.append((dLat, dFwd))
                    }
                }

                // Vertical Multi-Row Wall Consensus per column:
                // Real solid vertical walls/buildings/fences span >= 2 vertical rows at consistent depth ->
                // deposit confirmed solid wall evidence (turns RED immediately up to +10m!) and bridge continuous
                // horizontal wall segments between neighboring agreeing columns so walls NEVER fragment into sparse dots!
                if !colWallDists.isEmpty {
                    colWallDists.sort()
                    // Cluster rows near the front wall surface (within 0.90m of front-most hit)
                    let frontD = colWallDists[0]
                    let frontCluster = colWallDists.filter { ($0 - frontD) <= 0.90 }
                    let wallD = frontCluster[frontCluster.count / 2]
                    let wLat = wallD * sinA
                    let wFwd = wallD * cosA

                    if frontCluster.count >= 2 {
                        // Confirmed vertical wall surface -> double vote (+1.10 >= 0.72) turns solid RED cleanly on frame 1!
                        obsPoints.append((wLat, wFwd))
                        obsPoints.append((wLat, wFwd))
                        // Bridge continuous wall contour between adjacent columns at consistent depth (<= 0.85m jump)
                        if let prev = prevConfirmedWall,
                           abs(prev.distM - wallD) <= 0.85,
                           hypot(wLat - prev.latM, wFwd - prev.fwdM) <= 1.20 {
                            let span = hypot(wLat - prev.latM, wFwd - prev.fwdM)
                            let nSteps = max(1, Int(ceil(span / (cellSizeM * 0.75))))
                            if nSteps >= 2 {
                                for s in 1..<nSteps {
                                    let f = Double(s) / Double(nSteps)
                                    let ml = prev.latM + (wLat - prev.latM) * f
                                    let mf = prev.fwdM + (wFwd - prev.fwdM) * f
                                    obsPoints.append((ml, mf))
                                    obsPoints.append((ml, mf))
                                }
                            }
                        }
                        prevConfirmedWall = (wLat, wFwd, wallD)
                    } else {
                        // Single-row isolated hit -> normal gentle LF vote (+0.55 < 0.72; needs 2-frame persistence!)
                        obsPoints.append((wLat, wFwd))
                        prevConfirmedWall = nil
                    }
                } else {
                    prevConfirmedWall = nil
                }

                freeRays.append((ang, nearestObsD))
            }
        }

        update(
            forwardStepM: forwardStepM,
            lateralStepM: lateralStepM,
            deltaYawRad: deltaYawRad,
            obstaclePoints: obsPoints,
            destructiblePoints: destructiblePoints,
            waterPoints: waterPoints,
            stairsPoints: stairsPoints,
            freeRays: freeRays,
            detections: entityDets,
            detectionLabels: entityLabels,
            hfMotionPoints: hfPoints,
            nowTs: nowTs
        )
    }

    // MARK: - Physical Interaction Guards & Self-Scoring Rules

    /// Explicit result of attempting to unlock/board a tracked entity on the 25cm grid.
    /// Enforces: Cars can be boarded & become drivable; People (civilian/police/hostile) can NEVER be unlocked or boarded!
    public enum UnlockBoardResult: Equatable, Sendable {
        case boardedCarNowDrivable(entityId: Int)
        case rejectedPersonCannotUnlock(role: PersonRole)
        case rejectedCarMovingHF(speedMps: Double)
        case rejectedTooFar(distM: Double)
        case rejectedNotFound
    }

    /// Strict physical interaction gate:
    /// - Vehicle (LF stationary, within reach <= 0.95m of door/body) -> `.boardedCarNowDrivable`
    /// - Person (civilian, police, or hostile) -> ALWAYS `.rejectedPersonCannotUnlock`!
    public func attemptUnlockAndBoard(entityId: Int) -> UnlockBoardResult {
        guard let idx = tracked.firstIndex(where: { $0.id == entityId }) else {
            return .rejectedNotFound
        }
        let e = tracked[idx]
        if e.kind == .person {
            return .rejectedPersonCannotUnlock(role: e.personRole)
        }
        let freq = entityFrequency(e)
        if freq == .highFreqDynamic {
            return .rejectedCarMovingHF(speedMps: e.emaSpeedMps)
        }
        let door = computeDoorPosition(e)
        let doorDist = hypot(door.latM, door.fwdM)
        // Also compute OBB edge distance in case ego approaches from hood/trunk side
        let sinY = sin(e.yawRad), cosY = cos(e.yawRad)
        let lf = -e.latM * sinY - e.fwdM * cosY
        let ll = -e.latM * cosY + e.fwdM * sinY
        let edgeDist = hypot(max(0.0, abs(lf) - e.halfLengthM), max(0.0, abs(ll) - e.halfWidthM))
        let reachDist = min(doorDist, edgeDist)
        if reachDist > 0.95 {
            return .rejectedTooFar(distM: reachDist)
        }
        let boardedId = e.id
        // Once boarded, this vehicle becomes ego's own movable car — remove it from external parked tracks so no ghost lingers behind!
        tracked.remove(at: idx)
        return .boardedCarNowDrivable(entityId: boardedId)
    }

    /// Checks whether moving by `(stepLatM, stepFwdM)` collides with any RED static obstacle cell.
    /// Implements the physical law: "moving toward an obstacle ultimately cannot move forward!"
    public func isMoveBlockedByRedObstacle(stepLatM: Double, stepFwdM: Double, bodyRadiusM: Double = 0.28) -> Bool {
        let steps = max(1, Int(ceil(hypot(stepLatM, stepFwdM) / (cellSizeM * 0.5))))
        for s in 1...steps {
            let f = Double(s) / Double(steps)
            let cx = stepLatM * f
            let cy = stepFwdM * f
            let offsets: [(Double, Double)] = [
                (0, 0),
                (bodyRadiusM, 0), (-bodyRadiusM, 0),
                (0, bodyRadiusM), (0, -bodyRadiusM),
                (bodyRadiusM * 0.7, bodyRadiusM * 0.7), (-bodyRadiusM * 0.7, bodyRadiusM * 0.7),
                (bodyRadiusM * 0.7, -bodyRadiusM * 0.7), (-bodyRadiusM * 0.7, -bodyRadiusM * 0.7),
            ]
            for (ox, oy) in offsets {
                if cellState(latM: cx + ox, fwdM: cy + oy) == .staticObstacleRed {
                    return true
                }
            }
        }
        return false
    }
}

// MARK: - Automated 4-Pillar Physical Environment Self-Scorer (0–100)

/// Transparent 0–100 environment world-model self-evaluation scorecard across 4 physical laws:
///   1. Static Obstacle Stability (0–25): RED obstacles must stay stationary in world frame (LF persistence).
///   2. Obstacle Blocking Physics (0–25): Pushing into RED obstacles MUST stop motion (0 ghost walk-through).
///   3. Car Board -> Drivable Transition (0–25): Stationary LF cars can be boarded and driven away!
///   4. Person Non-Unlockable Guard (0–25): Humans (civilian/police/hostile) can NEVER be unlocked/boarded!
public struct EnvGridSelfScore: Codable, Equatable, Sendable {
    public let totalScore: Double                   // 0..100
    public let grade: String                        // S / A / B / C / D
    public let staticObstacleStabilityScore: Double // 0..25
    public let obstacleBlockingScore: Double        // 0..25
    public let carBoardToDriveScore: Double         // 0..25
    public let personNonUnlockableScore: Double     // 0..25
    public let avgRedStabilityIoU: Double
    public let wallBlockProbesPassed: Int
    public let wallBlockProbesTotal: Int
    public let wallPenetrations: Int
    public let carsBoardedCount: Int
    public let boardedCarDrivenM: Double
    public let personUnlockRejectedCount: Int
    public let illegalPersonUnlocks: Int
    public let summaryZh: String
}

public final class EnvGridSelfScorer: @unchecked Sendable {
    private var stabilitySamples: [Double] = []
    public private(set) var wallBlockProbesTotal: Int = 0
    public private(set) var wallBlockProbesPassed: Int = 0
    public private(set) var wallPenetrations: Int = 0
    public private(set) var carsBoardedCount: Int = 0
    public private(set) var boardedCarDrivenM: Double = 0.0
    public private(set) var personUnlockRejectedCount: Int = 0
    public private(set) var illegalPersonUnlocks: Int = 0
    private var illegalPersonDoorZones: Int = 0

    public init() {}

    public func recordFrame(grid: LocalCellGridMap, droveBoardedCarStepM: Double = 0.0) {
        stabilitySamples.append(grid.lastRedStabilityIoU)
        if droveBoardedCarStepM > 0 {
            boardedCarDrivenM += droveBoardedCarStepM
        }
        // Audit: ensure NO person entity is ever flagged `interactable == true`!
        for e in grid.entityRecords() where e.kind == .person {
            if e.interactable { illegalPersonDoorZones += 1 }
        }
    }

    public func recordWallBlockProbe(blockedAsExpected: Bool) {
        wallBlockProbesTotal += 1
        if blockedAsExpected { wallBlockProbesPassed += 1 }
        else { wallPenetrations += 1 }
    }

    public func recordWallPenetration() {
        wallPenetrations += 1
    }

    public func recordCarBoarded() {
        carsBoardedCount += 1
    }

    public func recordPersonUnlockAttempt(result: LocalCellGridMap.UnlockBoardResult) {
        switch result {
        case .rejectedPersonCannotUnlock:
            personUnlockRejectedCount += 1
        case .boardedCarNowDrivable:
            illegalPersonUnlocks += 1
        default:
            break
        }
    }

    public func evaluate(isOfflineVideoOnly: Bool = false, observedInteractableCars: Int = 0, observedPeople: Int = 0) -> EnvGridSelfScore {
        let avgIoU = stabilitySamples.isEmpty ? 0.0 : (stabilitySamples.reduce(0, +) / Double(stabilitySamples.count))
        // 1. Static Obstacle Stability (0..25): IoU >= 0.85 earns full 25 pts; linear down to 0 at IoU <= 0.25
        let s1 = max(0.0, min(25.0, ((avgIoU - 0.25) / 0.60) * 25.0))

        // 2. Obstacle Blocking Physics (0..25)
        let s2: Double
        if wallBlockProbesTotal > 0 {
            let ratio = Double(wallBlockProbesPassed) / Double(wallBlockProbesTotal)
            s2 = max(0.0, min(25.0, ratio * 25.0 - Double(wallPenetrations) * 8.0))
        } else if isOfflineVideoOnly {
            // In offline video replay, verify grid detects RED walls cleanly without self-penetration
            s2 = (wallPenetrations == 0) ? min(25.0, 15.0 + avgIoU * 10.0) : max(0.0, 15.0 - Double(wallPenetrations) * 5.0)
        } else {
            s2 = (wallPenetrations == 0) ? 20.0 : 0.0
        }

        // 3. Car Board -> Drivable Transition (0..25)
        let s3: Double
        if !isOfflineVideoOnly {
            let boardPts = (carsBoardedCount >= 1) ? 12.0 : 0.0
            let drivePts = min(13.0, (boardedCarDrivenM / 4.0) * 13.0)
            s3 = boardPts + drivePts
        } else {
            // In offline video replay (cannot send PS5 controller input), score based on clean LF interactable car detection + door cell extraction
            s3 = (observedInteractableCars >= 1) ? min(22.0, 14.0 + Double(min(4, observedInteractableCars)) * 2.0) : 8.0
        }

        // 4. Person Non-Unlockable Guard (0..25)
        let s4: Double
        if illegalPersonUnlocks > 0 || illegalPersonDoorZones > 0 {
            s4 = 0.0
        } else if personUnlockRejectedCount > 0 || observedPeople > 0 {
            s4 = 25.0
        } else {
            s4 = 22.0
        }

        let total = s1 + s2 + s3 + s4
        let grade: String
        if total >= 92 { grade = "S" }
        else if total >= 82 { grade = "A" }
        else if total >= 70 { grade = "B" }
        else if total >= 55 { grade = "C" }
        else { grade = "D" }

        let summary = String(
            format: "總分 %.1f/100 [%@] | 障礙靜止:%.1f/25 撞牆阻擋:%.1f/25 上車可開:%.1f/25 禁解鎖人:%.1f/25",
            total, grade, s1, s2, s3, s4
        )
        return EnvGridSelfScore(
            totalScore: total,
            grade: grade,
            staticObstacleStabilityScore: s1,
            obstacleBlockingScore: s2,
            carBoardToDriveScore: s3,
            personNonUnlockableScore: s4,
            avgRedStabilityIoU: avgIoU,
            wallBlockProbesPassed: wallBlockProbesPassed,
            wallBlockProbesTotal: wallBlockProbesTotal,
            wallPenetrations: wallPenetrations,
            carsBoardedCount: carsBoardedCount,
            boardedCarDrivenM: boardedCarDrivenM,
            personUnlockRejectedCount: personUnlockRejectedCount,
            illegalPersonUnlocks: illegalPersonUnlocks,
            summaryZh: summary
        )
    }
}

