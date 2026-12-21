import Foundation

// MARK: - Semantic Environment Map Cell & Entity Types

/// Explicit semantic classes in the unified rolling 60m×60m Environment Map.
/// Distinguishes roads, sidewalks, crosswalks, buildings/walls, and water hazards.
public enum SemanticCellClass: UInt8, Codable, Sendable {
    case unknown = 0    // 未探索暗區
    case road = 1       // 馬路 / 可行駛車道
    case sidewalk = 2   // 人行道 / 廣場（步行優先、車輛禁入）
    case building = 3   // 建築 / 牆壁 / 柱體 / 護欄（人車皆嚴禁碰撞）
    case crosswalk = 4  // 斑馬線 / 路口（步行可橫越、車輛須禮讓行人）
    case water = 5      // 水域 / 危險區
}

/// Dynamic obstacle class tracked in world-compensated ego-metric coordinates.
public enum EnvEntityKind: UInt8, Codable, Sendable {
    case person = 1     // 行人 / NPC / 警察 / 攻擊性路人
    case vehicle = 2    // 車輛（停放或行駛中之汽車/卡車/機車）
}

/// Tactical role classification for human entities in the Environment Map.
/// Distinguishes ordinary civilians, police officers (arrest/pull-out threat), and hostile/aggressive pedestrians!
public enum PersonRole: UInt8, Codable, Sendable {
    case civilian = 0   // 普通路人（禮讓、維持標準安全距）
    case police = 1     // 警察（紅藍高威脅警戒圈、主動遠離、絕不在身旁煞停防遭拉下車）
    case hostile = 2    // 攻擊性路人（追擊／揮拳／搶車車主、拉大安全距＋主動衝刺／變道脫離）
}

/// A single depth+semantic camera ray sample from either the simulator sensor
/// or live PS5 DepthAnythingV2 + YOLO26-Sem projection.
public struct SemanticRaySample: Sendable {
    /// Horizontal bearing from ego forward axis in radians (-left .. +right).
    public let angleRad: Double
    /// Measured depth distance to the terminal opaque hit (meters).
    public let hitDistM: Double
    /// Semantic class of the terminal hit (`building`, `water`, or `unknown` if max range).
    public let hitClass: SemanticCellClass
    /// Ordered ground terrain intervals along the ray before `hitDistM`: (startM, endM, class).
    public let groundSegments: [(startM: Double, endM: Double, kind: SemanticCellClass)]

    public init(
        angleRad: Double,
        hitDistM: Double,
        hitClass: SemanticCellClass,
        groundSegments: [(startM: Double, endM: Double, kind: SemanticCellClass)]
    ) {
        self.angleRad = angleRad
        self.hitDistM = hitDistM
        self.hitClass = hitClass
        self.groundSegments = groundSegments
    }
}

/// Instantaneous observation of a person or vehicle from camera + depth perception.
public struct PerceivedEntityDetection: Sendable {
    public let kind: EnvEntityKind
    /// Ego-local metric coordinates: +latM = right, +fwdM = forward.
    public let latM: Double
    public let fwdM: Double
    /// Estimated entity heading relative to ego forward axis (+clockwise / right), radians.
    public let yawRad: Double
    public let halfLengthM: Double
    public let halfWidthM: Double
    /// Optional direct velocity measurement (if available from tracker); otherwise estimated by multi-frame association.
    public let measuredVLatMps: Double?
    public let measuredVFwdMps: Double?
    /// Tactical person role (`civilian`, `police`, `hostile`); ignored when `kind == .vehicle`.
    public let personRole: PersonRole

    public init(
        kind: EnvEntityKind,
        latM: Double,
        fwdM: Double,
        yawRad: Double = 0.0,
        halfLengthM: Double = 2.25,
        halfWidthM: Double = 0.98,
        measuredVLatMps: Double? = nil,
        measuredVFwdMps: Double? = nil,
        personRole: PersonRole = .civilian
    ) {
        self.kind = kind
        self.latM = latM
        self.fwdM = fwdM
        self.yawRad = yawRad
        self.halfLengthM = halfLengthM
        self.halfWidthM = halfWidthM
        self.measuredVLatMps = measuredVLatMps
        self.measuredVFwdMps = measuredVFwdMps
        self.personRole = personRole
    }
}

/// Persistent tracked dynamic entity in ego-local coordinates with velocity & prediction.
public struct TrackedEnvEntity: Codable, Equatable, Sendable {
    public let id: Int
    public let kind: EnvEntityKind
    public var personRole: PersonRole
    public var latM: Double
    public var fwdM: Double
    public var yawRad: Double
    public var halfLengthM: Double
    public var halfWidthM: Double
    /// World velocity expressed in current ego-frame axes (m/s).
    public var vLatMps: Double
    public var vFwdMps: Double
    public var speedMps: Double { hypot(vLatMps, vFwdMps) }
    public var lastSeenTs: TimeInterval
    public var hits: Int

    public init(
        id: Int,
        kind: EnvEntityKind,
        personRole: PersonRole = .civilian,
        latM: Double,
        fwdM: Double,
        yawRad: Double,
        halfLengthM: Double,
        halfWidthM: Double,
        vLatMps: Double,
        vFwdMps: Double,
        lastSeenTs: TimeInterval,
        hits: Int
    ) {
        self.id = id
        self.kind = kind
        self.personRole = personRole
        self.latM = latM
        self.fwdM = fwdM
        self.yawRad = yawRad
        self.halfLengthM = halfLengthM
        self.halfWidthM = halfWidthM
        self.vLatMps = vLatMps
        self.vFwdMps = vFwdMps
        self.lastSeenTs = lastSeenTs
        self.hits = hits
    }

    /// Predicted center position at future horizon `tSec` assuming constant world velocity.
    @inline(__always)
    public func predictedCenter(at tSec: Double) -> (latM: Double, fwdM: Double) {
        return (latM + vLatMps * tSec, fwdM + vFwdMps * tSec)
    }
}

/// Compact serializable snapshot of the live Semantic Environment Map for UI / HUD / Video rendering.
public struct SemanticEnvMapSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let gridSize: Int
    public let cellSizeM: Double
    public let fwdMaxM: Double
    public let fwdMinM: Double
    public let latMinM: Double
    /// Row-major `gridSize * gridSize` array of `SemanticCellClass.rawValue` (row 0 = `fwdMaxM` ahead, col 0 = `latMinM` left).
    public let cells: [UInt8]
    public let entities: [TrackedEnvEntity]
    public let depthHitPoints: [[Double]] // [[latM, fwdM, hitClassRaw], ...]
    public let buildingCellCount: Int
    public let roadCellCount: Int
    public let sidewalkCellCount: Int
    public let personCount: Int
    public let civilianCount: Int
    public let policeCount: Int
    public let hostileCount: Int
    public let vehicleCount: Int

    public static let empty = SemanticEnvMapSnapshot(
        timestamp: 0, gridSize: 80, cellSizeM: 0.75, fwdMaxM: 42.0, fwdMinM: -18.0, latMinM: -30.0,
        cells: [], entities: [], depthHitPoints: [],
        buildingCellCount: 0, roadCellCount: 0, sidewalkCellCount: 0,
        personCount: 0, civilianCount: 0, policeCount: 0, hostileCount: 0, vehicleCount: 0
    )
}

// MARK: - Rolling Persistent Semantic Environment Map (Depth + Semantics + Odometry + Dynamic Tracker)

/// Persistent rolling 60m×60m (80×80 @ 0.75m/cell) ego-centered Semantic Environment Map.
/// Fuses:
///   1. Ego Odometry (`forwardStepM`, `deltaYawRad`) -> rigid world-frame grid warp & dynamic entity compensation
///   2. Depth + Semantic Rays (`building`, `road`, `sidewalk`, `crosswalk`, `water`) -> log-odds static map
///   3. Multi-frame Person & Vehicle Tracker -> oriented footprints + velocity estimation + 1.5s future prediction
public final class SemanticEnvMap: @unchecked Sendable {
    public static let gridN: Int = 80
    public static let cellM: Double = 0.75
    public static let latMinM: Double = -30.0
    public static let latMaxM: Double = 30.0
    public static let fwdMaxM: Double = 42.0
    public static let fwdMinM: Double = -18.0

    private struct Cell {
        var kind: SemanticCellClass = .unknown
        var logOddsObs: Float = 0.0     // > +0.85 -> solid building/water obstacle
        var groundVotes: Float = 0.0    // confidence of road/sidewalk/crosswalk class
        var lastSeenTs: TimeInterval = 0.0
    }

    private var grid: [Cell] = Array(repeating: Cell(), count: gridN * gridN)
    private var scratch: [Cell] = Array(repeating: Cell(), count: gridN * gridN)
    public private(set) var entities: [TrackedEnvEntity] = []
    public private(set) var lastDepthHitPoints: [(latM: Double, fwdM: Double, hitClass: SemanticCellClass)] = []
    private var nextEntityId: Int = 1
    private var lastUpdateTs: TimeInterval = 0.0

    public init() {}

    public func reset() {
        for i in 0..<grid.count { grid[i] = Cell() }
        entities.removeAll(keepingCapacity: true)
        lastDepthHitPoints.removeAll(keepingCapacity: true)
        nextEntityId = 1
        lastUpdateTs = 0.0
    }

    @inline(__always)
    public static func coordsToIndex(latM: Double, fwdM: Double) -> Int? {
        let gx = Int(floor((latM - latMinM) / cellM))
        let gy = Int(floor((fwdMaxM - fwdM) / cellM))
        guard gx >= 0 && gx < gridN && gy >= 0 && gy < gridN else { return nil }
        return gy * gridN + gx
    }

    @inline(__always)
    public static func indexToCenter(gx: Int, gy: Int) -> (latM: Double, fwdM: Double) {
        let lat = latMinM + (Double(gx) + 0.5) * cellM
        let fwd = fwdMaxM - (Double(gy) + 0.5) * cellM
        return (lat, fwd)
    }

    /// Query semantic class at ego-local `(latM, fwdM)`.
    @inline(__always)
    public func cellClass(latM: Double, fwdM: Double) -> SemanticCellClass {
        guard let idx = Self.coordsToIndex(latM: latM, fwdM: fwdM) else { return .unknown }
        let c = grid[idx]
        if c.logOddsObs >= 0.70 {
            return (c.kind == .water) ? .water : .building
        }
        return c.kind
    }

    /// Main perception fusion update called every control/sensor frame (~15–60 Hz).
    /// - Parameters:
    ///   - forwardStepM: Ego longitudinal displacement since previous update (meters; negative if reversing).
    ///   - lateralStepM: Ego lateral slip/strafe displacement since previous update (meters; +right).
    ///   - deltaYawRad: Ego clockwise heading change since previous update (radians; +right turn).
    ///   - rays: Forward depth + semantic terrain rays from depth camera / DepthAnythingV2+Sem.
    ///   - detections: Perceived people and vehicles in current ego frame.
    ///   - nowTs: Monotonic timestamp in seconds.
    public func update(
        forwardStepM: Double,
        lateralStepM: Double = 0.0,
        deltaYawRad: Double,
        rays: [SemanticRaySample],
        detections: [PerceivedEntityDetection],
        nowTs: TimeInterval,
        takingDamage: Bool = false
    ) {
        let dt = lastUpdateTs > 0 ? max(0.01, min(0.35, nowTs - lastUpdateTs)) : (1.0 / 15.0)
        lastUpdateTs = nowTs

        // 1. Rigidly roll & rotate the persistent world map and dynamic tracks by inverse ego motion
        if abs(forwardStepM) >= 0.002 || abs(lateralStepM) >= 0.002 || abs(deltaYawRad) >= 0.0005 {
            rollGrid(forwardStepM: forwardStepM, lateralStepM: lateralStepM, deltaYawRad: deltaYawRad)
            compensateEntities(forwardStepM: forwardStepM, lateralStepM: lateralStepM, deltaYawRad: deltaYawRad, dt: dt)
        }

        // 2. Fuse depth rays & ground terrain segments into the persistent semantic map
        lastDepthHitPoints.removeAll(keepingCapacity: true)
        lastDepthHitPoints.reserveCapacity(rays.count)

        for ray in rays {
            let sinA = sin(ray.angleRad)
            let cosA = cos(ray.angleRad)

            // 2a. Carve free semantic terrain along each ground segment (road / sidewalk / crosswalk)
            for seg in ray.groundSegments {
                let s0 = max(0.35, seg.startM)
                let s1 = min(seg.endM, ray.hitDistM - 0.35)
                guard s1 > s0 else { continue }
                var r = s0
                while r <= s1 {
                    let lat = r * sinA
                    let fwd = r * cosA
                    stampFreeTerrain(latM: lat, fwdM: fwd, kind: seg.kind, nowTs: nowTs)
                    r += 0.48
                }
            }

            // 2b. Stamp opaque depth hit (`building` / `water`) at measured distance
            if ray.hitClass == .building || ray.hitClass == .water {
                let lat = ray.hitDistM * sinA
                let fwd = ray.hitDistM * cosA
                lastDepthHitPoints.append((latM: lat, fwdM: fwd, hitClass: ray.hitClass))
                stampObstacle(latM: lat, fwdM: fwd, kind: ray.hitClass, deltaLO: 1.75, nowTs: nowTs)
                // Also stamp 1-step depth thickness (+0.40m behind hit) so oblique building walls are watertight!
                let latBack = (ray.hitDistM + 0.40) * sinA
                let fwdBack = (ray.hitDistM + 0.40) * cosA
                stampObstacle(latM: latBack, fwdM: fwdBack, kind: ray.hitClass, deltaLO: 0.95, nowTs: nowTs)
            }
        }

        // 3. Associate & update dynamic entities (people: civilian/police/hostile & vehicles) with velocity tracking
        updateEntities(detections: detections, dt: dt, nowTs: nowTs, takingDamage: takingDamage)
    }

    private func stampFreeTerrain(latM: Double, fwdM: Double, kind: SemanticCellClass, nowTs: TimeInterval) {
        guard kind == .road || kind == .sidewalk || kind == .crosswalk else { return }
        guard let idx = Self.coordsToIndex(latM: latM, fwdM: fwdM) else { return }
        var c = grid[idx]
        // Protect freshly confirmed solid walls from accidental grazing-ray erasure
        if c.kind == .building && c.logOddsObs >= 1.5 && (nowTs - c.lastSeenTs) < 0.35 {
            return
        }
        c.logOddsObs = max(-4.0, c.logOddsObs - 0.45)
        if c.logOddsObs < 0.55 {
            if c.kind == kind {
                c.groundVotes = min(6.0, c.groundVotes + 1.0)
            } else if c.groundVotes <= 1.2 || kind == .crosswalk {
                c.kind = kind
                c.groundVotes = 1.6
            } else {
                c.groundVotes -= 0.75
            }
        }
        c.lastSeenTs = nowTs
        grid[idx] = c
    }

    private func stampObstacle(latM: Double, fwdM: Double, kind: SemanticCellClass, deltaLO: Float, nowTs: TimeInterval) {
        guard let idx = Self.coordsToIndex(latM: latM, fwdM: fwdM) else { return }
        var c = grid[idx]
        c.logOddsObs = min(6.0, max(0.0, c.logOddsObs) + deltaLO)
        c.kind = kind
        c.groundVotes = 0.0
        c.lastSeenTs = nowTs
        grid[idx] = c
    }

    private func rollGrid(forwardStepM: Double, lateralStepM: Double, deltaYawRad: Double) {
        let cosR = cos(deltaYawRad)
        let sinR = sin(deltaYawRad)
        let n = Self.gridN
        let cm = Self.cellM
        let latMin = Self.latMinM
        let fwdMax = Self.fwdMaxM

        for gy in 0..<n {
            let newFwd = fwdMax - (Double(gy) + 0.5) * cm
            let rowOff = gy * n
            for gx in 0..<n {
                let newLat = latMin + (Double(gx) + 0.5) * cm
                // Exact inverse rigid motion warp
                let oldLat = newLat * cosR + newFwd * sinR + lateralStepM
                let oldFwd = -newLat * sinR + newFwd * cosR + forwardStepM
                let ox = Int(floor((oldLat - latMin) / cm))
                let oy = Int(floor((fwdMax - oldFwd) / cm))
                if ox >= 0 && ox < n && oy >= 0 && oy < n {
                    var src = grid[oy * n + ox]
                    // Very gentle decay on distant unrefreshed cells; buildings stay crisp
                    if src.kind != .building {
                        src.logOddsObs *= 0.996
                    }
                    scratch[rowOff + gx] = src
                } else {
                    scratch[rowOff + gx] = Cell()
                }
            }
        }
        swap(&grid, &scratch)
    }

    private func compensateEntities(forwardStepM: Double, lateralStepM: Double, deltaYawRad: Double, dt: Double) {
        let cosR = cos(deltaYawRad)
        let sinR = sin(deltaYawRad)
        for i in 0..<entities.count {
            var e = entities[i]
            // Advance entity by its estimated world velocity first, then transform into new ego frame
            let predLat = e.latM + e.vLatMps * dt - lateralStepM
            let predFwd = e.fwdM + e.vFwdMps * dt - forwardStepM
            e.latM = predLat * cosR - predFwd * sinR
            e.fwdM = predLat * sinR + predFwd * cosR
            e.yawRad = Self.wrapAngle(e.yawRad - deltaYawRad)
            let nvLat = e.vLatMps * cosR - e.vFwdMps * sinR
            let nvFwd = e.vLatMps * sinR + e.vFwdMps * cosR
            e.vLatMps = nvLat
            e.vFwdMps = nvFwd
            entities[i] = e
        }
    }

    private func updateEntities(detections: [PerceivedEntityDetection], dt: Double, nowTs: TimeInterval, takingDamage: Bool) {
        var matchedTrackIndices = Set<Int>()

        func classifyPersonRole(prevRole: PersonRole, detRole: PersonRole, latM: Double, fwdM: Double, vLat: Double, vFwd: Double) -> PersonRole {
            // Police classification is sticky once confirmed (uniform / patrol / wanted badge)
            if detRole == .police || prevRole == .police { return .police }
            if detRole == .hostile || prevRole == .hostile { return .hostile }
            // Auto-detect hostile/aggressive pedestrian from fast direct closing speed toward ego (>= 2.15 m/s within 11m)
            // OR physical damage while standing right beside ego (<= 6.5m)!
            let dist = hypot(latM, fwdM)
            if dist > 0.15 && dist <= 11.0 {
                // Closing speed = -(r_hat · v)
                let closingSpeed = -(latM * vLat + fwdM * vFwd) / dist
                if closingSpeed >= 2.15 { return .hostile }
            }
            if takingDamage && dist <= 6.5 { return .hostile }
            return .civilian
        }

        for det in detections {
            let gateM: Double = (det.kind == .person) ? 2.4 : 4.2
            var bestIdx: Int? = nil
            var bestDist = gateM

            for (idx, tr) in entities.enumerated() where tr.kind == det.kind && !matchedTrackIndices.contains(idx) {
                let d = hypot(tr.latM - det.latM, tr.fwdM - det.fwdM)
                if d < bestDist {
                    bestDist = d
                    bestIdx = idx
                }
            }

            if let idx = bestIdx {
                matchedTrackIndices.insert(idx)
                var tr = entities[idx]
                // Estimate world velocity from residual between motion-compensated prediction and measurement
                let alphaVel = 0.45
                if let mvL = det.measuredVLatMps, let mvF = det.measuredVFwdMps {
                    tr.vLatMps = tr.vLatMps * (1.0 - alphaVel) + mvL * alphaVel
                    tr.vFwdMps = tr.vFwdMps * (1.0 - alphaVel) + mvF * alphaVel
                } else {
                    let residualLat = (det.latM - tr.latM) / dt
                    let residualFwd = (det.fwdM - tr.fwdM) / dt
                    let maxSpd: Double = (det.kind == .person) ? 5.5 : 28.0
                    let candVLat = max(-maxSpd, min(maxSpd, tr.vLatMps + residualLat * 0.40))
                    let candVFwd = max(-maxSpd, min(maxSpd, tr.vFwdMps + residualFwd * 0.40))
                    tr.vLatMps = candVLat
                    tr.vFwdMps = candVFwd
                }
                tr.latM = det.latM
                tr.fwdM = det.fwdM
                tr.yawRad = det.yawRad
                tr.halfLengthM = det.halfLengthM
                tr.halfWidthM = det.halfWidthM
                if tr.kind == .person {
                    tr.personRole = classifyPersonRole(
                        prevRole: tr.personRole, detRole: det.personRole,
                        latM: tr.latM, fwdM: tr.fwdM, vLat: tr.vLatMps, vFwd: tr.vFwdMps
                    )
                }
                tr.lastSeenTs = nowTs
                tr.hits += 1
                entities[idx] = tr
            } else {
                let initVL = det.measuredVLatMps ?? 0.0
                let initVF = det.measuredVFwdMps ?? 0.0
                let role: PersonRole = (det.kind == .person)
                    ? classifyPersonRole(prevRole: .civilian, detRole: det.personRole, latM: det.latM, fwdM: det.fwdM, vLat: initVL, vFwd: initVF)
                    : .civilian
                let tr = TrackedEnvEntity(
                    id: nextEntityId,
                    kind: det.kind,
                    personRole: role,
                    latM: det.latM,
                    fwdM: det.fwdM,
                    yawRad: det.yawRad,
                    halfLengthM: det.halfLengthM,
                    halfWidthM: det.halfWidthM,
                    vLatMps: initVL,
                    vFwdMps: initVF,
                    lastSeenTs: nowTs,
                    hits: 1
                )
                nextEntityId += 1
                entities.append(tr)
                matchedTrackIndices.insert(entities.count - 1)
            }
        }

        // Expire stale tracks (keep brief short-term memory 1.1s for people, 1.5s for vehicles so occlusions don't cause hits)
        entities.removeAll { tr in
            let ttl: TimeInterval = (tr.kind == .person) ? 1.1 : 1.5
            let age = nowTs - tr.lastSeenTs
            return age > ttl || abs(tr.latM) > 32.0 || tr.fwdM > 44.0 || tr.fwdM < -20.0
        }
    }

    /// Minimum distance from ego-local point `(latM, fwdM)` to any cell matching `targetClass` within `searchRadiusM`.
    public func minDistanceToCellClass(
        latM: Double,
        fwdM: Double,
        targetClass: SemanticCellClass,
        searchRadiusM: Double
    ) -> Double {
        let cm = Self.cellM
        let n = Self.gridN
        let cx = Int(floor((latM - Self.latMinM) / cm))
        let cy = Int(floor((Self.fwdMaxM - fwdM) / cm))
        let rCells = Int(ceil(searchRadiusM / cm))
        let x0 = max(0, cx - rCells)
        let x1 = min(n - 1, cx + rCells)
        let y0 = max(0, cy - rCells)
        let y1 = min(n - 1, cy + rCells)
        guard x0 <= x1 && y0 <= y1 else { return searchRadiusM + 1.0 }

        var bestSq = (searchRadiusM + 1.0) * (searchRadiusM + 1.0)
        for gy in y0...y1 {
            let cellFwd = Self.fwdMaxM - (Double(gy) + 0.5) * cm
            let dy = cellFwd - fwdM
            let dySq = dy * dy
            if dySq >= bestSq { continue }
            let rowOff = gy * n
            for gx in x0...x1 {
                let c = grid[rowOff + gx]
                let eff: SemanticCellClass = (c.logOddsObs >= 0.70) ? ((c.kind == .water) ? .water : .building) : c.kind
                if eff == targetClass {
                    let cellLat = Self.latMinM + (Double(gx) + 0.5) * cm
                    let dx = cellLat - latM
                    let dSq = dx * dx + dySq
                    if dSq < bestSq { bestSq = dSq }
                }
            }
        }
        return sqrt(bestSq)
    }

    /// Exact distance from point `(pLat, pFwd)` to an oriented bounding box (OBB) of a tracked entity at future time `tSec`.
    /// Returns 0.0 if inside the OBB.
    @inline(__always)
    public static func distanceToEntityOBB(
        pLat: Double,
        pFwd: Double,
        entity: TrackedEnvEntity,
        atTime tSec: Double,
        extraFrontM: Double = 0.0
    ) -> Double {
        let center = entity.predictedCenter(at: tSec)
        let dx = pLat - center.latM
        let dy = pFwd - center.fwdM
        // Transform into entity local axes (+localFwd along entity heading yawRad, +localLat right)
        let sinY = sin(entity.yawRad)
        let cosY = cos(entity.yawRad)
        let localFwd = dx * sinY + dy * cosY
        let localLat = dx * cosY - dy * sinY

        let frontHalf = entity.halfLengthM + extraFrontM
        let rearHalf = entity.halfLengthM
        let excessFwd: Double
        if localFwd > frontHalf {
            excessFwd = localFwd - frontHalf
        } else if localFwd < -rearHalf {
            excessFwd = -rearHalf - localFwd
        } else {
            excessFwd = 0.0
        }
        let excessLat = max(0.0, abs(localLat) - entity.halfWidthM)
        return hypot(excessFwd, excessLat)
    }

    public func makeSnapshot(nowTs: TimeInterval) -> SemanticEnvMapSnapshot {
        let count = grid.count
        var outCells = [UInt8](repeating: 0, count: count)
        var bCnt = 0, rCnt = 0, sCnt = 0
        for i in 0..<count {
            let c = grid[i]
            let eff: SemanticCellClass = (c.logOddsObs >= 0.70) ? ((c.kind == .water) ? .water : .building) : c.kind
            outCells[i] = eff.rawValue
            switch eff {
            case .building: bCnt += 1
            case .road, .crosswalk: rCnt += 1
            case .sidewalk: sCnt += 1
            default: break
            }
        }
        var pCnt = 0, civCnt = 0, polCnt = 0, hosCnt = 0, vCnt = 0
        for e in entities {
            if e.kind == .person {
                pCnt += 1
                switch e.personRole {
                case .civilian: civCnt += 1
                case .police: polCnt += 1
                case .hostile: hosCnt += 1
                }
            } else {
                vCnt += 1
            }
        }
        let hits = lastDepthHitPoints.map { [$0.latM, $0.fwdM, Double($0.hitClass.rawValue)] }
        return SemanticEnvMapSnapshot(
            timestamp: nowTs,
            gridSize: Self.gridN,
            cellSizeM: Self.cellM,
            fwdMaxM: Self.fwdMaxM,
            fwdMinM: Self.fwdMinM,
            latMinM: Self.latMinM,
            cells: outCells,
            entities: entities,
            depthHitPoints: hits,
            buildingCellCount: bCnt,
            roadCellCount: rCnt,
            sidewalkCellCount: sCnt,
            personCount: pCnt,
            civilianCount: civCnt,
            policeCount: polCnt,
            hostileCount: hosCnt,
            vehicleCount: vCnt
        )
    }

    @inline(__always)
    public static func wrapAngle(_ a: Double) -> Double {
        var r = a
        while r > Double.pi { r -= 2.0 * Double.pi }
        while r < -Double.pi { r += 2.0 * Double.pi }
        return r
    }

    /// Production Bridge: Fuses REAL GTA 6 CoreML outputs (`DepthAnythingV2` 214×120 inverse depth +
    /// `YOLO26n-Sem-ADE20K` 64×64 semantic classes + `YOLO26n` person/vehicle boxes + ego odometry)
    /// directly into the exact same rolling 80×80 `SemanticEnvMap` & dynamic entity tracker!
    /// Returns the synthesized horizontal `SemanticRaySample` fan for immediate `UnifiedCollisionFreeS0` planning.
    @discardableResult
    public func ingestLivePerception(
        depth214: [Float]?,
        semClassMap64: [UInt8]?,
        yoloBoxes: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)],
        forwardStepM: Double,
        deltaYawRad: Double,
        isDriving: Bool,
        nowTs: TimeInterval,
        wantedStars: Int = 0,
        takingDamage: Bool = false
    ) -> [SemanticRaySample] {
        let dw = 214, dh = 120
        let hasDepth = (depth214?.count == dw * dh)
        let hasSem = (semClassMap64?.count == 64 * 64)
        let camOffsetM = isDriving ? 2.6 : 1.1

        // Compute normalized [dMin, dMax] excluding bottom-left GTA 6 minimap HUD (x < 27%, y >= 65%)
        var dMin: Float = .greatestFiniteMagnitude
        var dMax: Float = -.greatestFiniteMagnitude
        if hasDepth, let dArr = depth214 {
            let mmX1 = Int(Double(dw) * 0.27)
            let mmY0 = Int(Double(dh) * 0.65)
            var yy = 0
            while yy < dh {
                let row = yy * dw
                var xx = 0
                while xx < dw {
                    if !(yy >= mmY0 && xx < mmX1) {
                        let v = dArr[row + xx]
                        if v.isFinite {
                            if v < dMin { dMin = v }
                            if v > dMax { dMax = v }
                        }
                    }
                    xx += 4
                }
                yy += 2
            }
        }
        let dSpan: Double = (dMin.isFinite && dMax.isFinite && dMax > dMin) ? max(1e-4, Double(dMax - dMin)) : 1.0

        // 1. Dynamic Scavenger Mask + Metric Entity Extraction (People & Vehicles)
        var dynMask = [Bool](repeating: false, count: dw * dh)
        var detections: [PerceivedEntityDetection] = []
        let vehLabels: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle"]

        for box in yoloBoxes {
            let lbl = box.label.lowercased()
            let isVeh = vehLabels.contains(lbl)
            let isPoliceLbl = (lbl == "police" || lbl == "cop" || lbl == "officer" || lbl == "person_police")
            let isHostileLbl = (lbl == "hostile" || lbl == "attacker" || lbl == "person_hostile" || lbl == "aggressor")
            let isPed = (lbl == "person" || isPoliceLbl || isHostileLbl)
            guard isVeh || isPed else { continue }

            let cx = box.x + box.w * 0.5
            let y2 = box.y + box.h
            // Exclude bottom-left GTA minimap HUD false positives
            if cx <= 0.27 && box.y >= 0.63 { continue }
            // Exclude protagonist's own body / own driving car at bottom-center (calibrated on real GTA 6 3rd-person FOV!)
            if isDriving && isVeh && abs(cx - 0.50) <= 0.22 && box.w >= 0.16 && y2 >= 0.68 && box.y >= 0.34 { continue }
            if !isDriving && isPed && abs(cx - 0.45) <= 0.22 && box.h >= 0.24 && y2 >= 0.68 { continue }

            // Mark dynamic mask so vehicles & people don't pollute static buildings
            let mx0 = max(0, Int((box.x - 0.015) * Double(dw)))
            let my0 = max(0, Int((box.y - 0.015) * Double(dh)))
            let mx1 = min(dw, Int((box.x + box.w + 0.015) * Double(dw)))
            let my1 = min(dh, Int((box.y + box.h + 0.015) * Double(dh)))
            if my0 < my1 && mx0 < mx1 {
                for yy in my0..<my1 {
                    let row = yy * dw
                    for xx in mx0..<mx1 { dynMask[row + xx] = true }
                }
            }

            // Estimate metric distance from median DepthAnythingV2 inside core of bounding box
            var estDistM: Double
            if hasDepth, let dArr = depth214 {
                let cx0 = max(0, Int((box.x + box.w * 0.25) * Double(dw)))
                let cx1 = min(dw - 1, Int((box.x + box.w * 0.75) * Double(dw)))
                let cy0 = max(0, Int((box.y + box.h * 0.35) * Double(dh)))
                let cy1 = min(dh - 1, Int((box.y + box.h * 0.82) * Double(dh)))
                var vals: [Float] = []
                vals.reserveCapacity(36)
                if cy0 <= cy1 && cx0 <= cx1 {
                    let sy = max(1, (cy1 - cy0) / 5)
                    let sx = max(1, (cx1 - cx0) / 5)
                    var yy = cy0
                    while yy <= cy1 {
                        var xx = cx0
                        while xx <= cx1 {
                            vals.append(dArr[yy * dw + xx])
                            xx += sx
                        }
                        yy += sy
                    }
                }
                if !vals.isEmpty {
                    vals.sort()
                    let rawMed = Double(vals[vals.count / 2])
                    let med = max(0.05, min(0.98, (rawMed - Double(dMin)) / dSpan))
                    estDistM = max(1.4, min(34.0, (1.0 - med) * 30.0 + 1.8 - camOffsetM))
                } else {
                    estDistM = isVeh ? max(2.0, min(32.0, 2.2 / max(0.06, box.w))) : max(1.5, min(26.0, 1.8 / max(0.06, box.h)))
                }
            } else {
                estDistM = isVeh ? max(2.0, min(32.0, 2.2 / max(0.06, box.w))) : max(1.5, min(26.0, 1.8 / max(0.06, box.h)))
            }

            let latM = estDistM * (cx - 0.5) * 1.38
            if estDistM <= 34.0 && abs(latM) <= 26.0 {
                let role: PersonRole
                if isPoliceLbl || (isPed && wantedStars >= 1 && estDistM <= 12.0) {
                    role = .police
                } else if isHostileLbl {
                    role = .hostile
                } else {
                    role = .civilian
                }
                detections.append(PerceivedEntityDetection(
                    kind: isVeh ? .vehicle : .person,
                    latM: latM,
                    fwdM: estDistM,
                    yawRad: 0.0,
                    halfLengthM: isVeh ? (lbl == "truck" || lbl == "bus" ? 3.2 : 2.25) : 0.38,
                    halfWidthM: isVeh ? (lbl == "truck" || lbl == "bus" ? 1.25 : 0.98) : 0.38,
                    personRole: role
                ))
            }
        }

        // 2. Synthesize 57 Horizontal Depth+Semantic Camera Rays from Depth214 + ADE20K 64x64
        let numRays = 57
        var rays: [SemanticRaySample] = []
        rays.reserveCapacity(numRays)

        for ri in 0..<numRays {
            let xNorm = 0.05 + (Double(ri) / Double(numRays - 1)) * 0.90
            let dx = min(dw - 1, max(0, Int(xNorm * Double(dw))))
            let sx = min(63, max(0, Int(xNorm * 64.0)))
            // Horizontal bearing for ~74 deg GTA 6 3rd-person FOV
            let angleRad = atan((xNorm - 0.5) * 1.48)

            var segs: [(startM: Double, endM: Double, kind: SemanticCellClass)] = []
            var hitDistM = 34.0
            var hitClass: SemanticCellClass = .unknown
            var lastGroundR = 0.8
            var lastGroundKind: SemanticCellClass = .unknown

            // Walk upward from near ground (yNorm=0.92) to horizon (yNorm=0.38)
            var yStep = 58
            while yStep >= 24 {
                let yNorm = (Double(yStep) + 0.5) / 64.0
                let dy = min(dh - 1, max(0, Int(yNorm * Double(dh))))
                // Hard-mask GTA 6 bottom-left minimap HUD (x <= 27%, y >= 65%) so left rays NEVER create phantom obstacles!
                let isMinimapHUD = (xNorm <= 0.27 && yNorm >= 0.65)
                let isSelfBody = !isDriving && xNorm >= 0.24 && xNorm <= 0.62 && yNorm >= 0.48
                let isSelfCar = isDriving && xNorm >= 0.30 && xNorm <= 0.70 && yNorm >= 0.56
                if !isMinimapHUD && !isSelfBody && !isSelfCar && !dynMask[dy * dw + dx] {
                    let estR: Double
                    if hasDepth, let dArr = depth214 {
                        let rawD = Double(dArr[dy * dw + dx])
                        let dVal = max(0.05, min(0.98, (rawD - Double(dMin)) / dSpan))
                        estR = max(0.8, min(34.0, (1.0 - dVal) * 30.0 + 1.8 - camOffsetM))
                    } else {
                        let t = max(0.04, (yNorm - 0.38) / 0.58)
                        estR = min(30.0, 2.2 / t)
                    }

                    let adeCls: UInt8 = hasSem ? semClassMap64![yStep * 64 + sx] : 255
                    let mappedCls: SemanticCellClass
                    switch adeCls {
                    case 6, 52, 61:
                        mappedCls = .road
                    case 9, 11, 13, 29, 46, 53, 59, 91, 94, 96, 121:
                        // Sidewalk, stairs, grass, earth/gravel/alley dirt track -> walkable ground!
                        mappedCls = .sidewalk
                    case 21, 26, 60, 109, 113, 128:
                        mappedCls = .water
                    case 0, 1, 4, 17, 25, 32, 34, 38, 48, 72:
                        mappedCls = (yNorm >= 0.42 && estR <= 24.0) ? .building : .unknown
                    default:
                        // If no semSeg class, infer road in lower half when far depth, or wall when close vertical structure
                        if !hasSem {
                            mappedCls = (yNorm >= 0.64 && estR >= 4.0) ? .road : (estR <= 9.0 && yNorm <= 0.62 ? .building : .unknown)
                        } else {
                            mappedCls = .unknown
                        }
                    }

                    if mappedCls == .building || mappedCls == .water {
                        if estR < hitDistM {
                            hitDistM = estR
                            hitClass = mappedCls
                        }
                    } else if mappedCls == .road || mappedCls == .sidewalk {
                        if estR > lastGroundR && estR < hitDistM {
                            if lastGroundKind == mappedCls && !segs.isEmpty {
                                let lastIdx = segs.count - 1
                                segs[lastIdx] = (segs[lastIdx].startM, max(segs[lastIdx].endM, estR), mappedCls)
                            } else {
                                segs.append((max(0.8, estR - 0.9), estR, mappedCls))
                                lastGroundKind = mappedCls
                            }
                            lastGroundR = estR
                        }
                    }
                }
                yStep -= 2
            }

            rays.append(SemanticRaySample(angleRad: angleRad, hitDistM: hitDistM, hitClass: hitClass, groundSegments: segs))
        }

        // 3. Fuse into persistent SemanticEnvMap + Dynamic Tracker
        update(
            forwardStepM: forwardStepM,
            lateralStepM: 0.0,
            deltaYawRad: deltaYawRad,
            rays: rays,
            detections: detections,
            nowTs: nowTs,
            takingDamage: takingDamage
        )
        return rays
    }
}

// MARK: - Unified Collision-Free Moving S0 (Walking + Driving)

public enum S0LocomotionMode: String, Codable, Sendable {
    case walking
    case driving
}

public struct CandidateArcDebug: Codable, Sendable {
    public let points: [[Double]] // [[latM, fwdM], ...]
    public let safe: Bool
    public let selected: Bool
    public let score: Double
}

public struct UnifiedS0Input: Sendable {
    public let mode: S0LocomotionMode
    public let nowTs: TimeInterval
    public let dt: Double
    /// Ego-local target/waypoint vector (+latM right, +fwdM forward).
    public let goalLatM: Double
    public let goalFwdM: Double
    /// Optional local road/path heading angle relative to ego (+right, radians) when driving.
    public let roadHeadingRad: Double
    /// Optional lateral offset from desired lane/road center (+ego is right of center, meters).
    public let laneCenterOffsetM: Double
    /// Current forward speed in m/s (negative if reversing).
    public let currentSpeedMps: Double
    /// Current yaw rate in rad/s (+right).
    public let currentYawRateRadS: Double
    /// Current live depth rays (for instant zero-latency close-range reflex layer).
    public let depthRays: [SemanticRaySample]

    public init(
        mode: S0LocomotionMode,
        nowTs: TimeInterval,
        dt: Double,
        goalLatM: Double,
        goalFwdM: Double,
        roadHeadingRad: Double = 0.0,
        laneCenterOffsetM: Double = 0.0,
        currentSpeedMps: Double,
        currentYawRateRadS: Double = 0.0,
        depthRays: [SemanticRaySample]
    ) {
        self.mode = mode
        self.nowTs = nowTs
        self.dt = dt
        self.goalLatM = goalLatM
        self.goalFwdM = goalFwdM
        self.roadHeadingRad = roadHeadingRad
        self.laneCenterOffsetM = laneCenterOffsetM
        self.currentSpeedMps = currentSpeedMps
        self.currentYawRateRadS = currentYawRateRadS
        self.depthRays = depthRays
    }
}

public struct UnifiedS0Output: Sendable {
    public let mode: S0LocomotionMode
    /// Normalized steering / turn command [-1.0 left .. +1.0 right].
    public let steerNorm: Double
    /// Desired locomotion speed (m/s; negative = reverse).
    public let targetSpeedMps: Double
    /// Normalized throttle [0..1] and brake [0..1] (for driving physics & DualSense).
    public let throttleNorm: Double
    public let brakeNorm: Double
    /// Desired walking velocity in ego frame (m/s) when `mode == .walking`.
    public let walkCmdLatMps: Double
    public let walkCmdFwdMps: Double
    public let walkYawRateRadS: Double
    /// Native PS5 DualSense commands ready for live GTA 6 injection.
    public let lx: Int16
    public let ly: Int16
    public let rx: Int16
    public let r2: UInt8
    public let l2: UInt8
    public let holdCross: Bool
    /// Safety & clearance telemetry from the perceived Environment Map.
    public let emergencyStop: Bool
    public let reversing: Bool
    public let minClearanceBuildingM: Double
    public let minClearanceCarM: Double
    public let minClearancePersonM: Double
    public let minClearancePoliceM: Double
    public let minClearanceHostileM: Double
    public let selectedTrajectory: [[Double]] // [[latM, fwdM], ...]
    public let candidateArcs: [CandidateArcDebug]
    public let reasonZh: String
}

/// Unified Collision-Free Moving S0 Controller operating strictly on the perceived `SemanticEnvMap` + `DepthRays`.
/// Never reads ground-truth world state! Supports both `.walking` and `.driving` with hard collision rejection.
public final class UnifiedCollisionFreeS0: @unchecked Sendable {
    // Walking wall-bypass hysteresis & anti-oscillation state
    private var prevWalkHeadingRad: Double = 0.0
    private var walkBypassSign: Double = 0.0       // -1 left, +1 right, 0 none
    private var walkBypassUntil: TimeInterval = 0.0

    // Driving steering filter & safe reverse K-turn state
    private var prevSteerNorm: Double = 0.0
    private var driveBlockedSec: Double = 0.0
    private var reverseUntil: TimeInterval = 0.0
    private var reverseSteerSign: Double = 1.0

    public init() {}

    public func reset() {
        prevWalkHeadingRad = 0.0
        walkBypassSign = 0.0
        walkBypassUntil = 0.0
        prevSteerNorm = 0.0
        driveBlockedSec = 0.0
        reverseUntil = 0.0
        reverseSteerSign = 1.0
    }

    public func step(map: SemanticEnvMap, input: UnifiedS0Input) -> UnifiedS0Output {
        switch input.mode {
        case .walking:
            return stepWalking(map: map, input: input)
        case .driving:
            return stepDriving(map: map, input: input)
        }
    }

    // MARK: - Instantaneous Clearance Audit

    private func measureImmediateClearances(map: SemanticEnvMap, rays: [SemanticRaySample]) -> (bldg: Double, car: Double, person: Double, police: Double, hostile: Double) {
        var minB = map.minDistanceToCellClass(latM: 0, fwdM: 0, targetClass: .building, searchRadiusM: 12.0)
        for ray in rays where ray.hitClass == .building || ray.hitClass == .water {
            if ray.hitDistM < minB { minB = ray.hitDistM }
        }
        var minC = 99.0
        var minP = 99.0
        var minPol = 99.0
        var minHos = 99.0
        for e in map.entities {
            let d = SemanticEnvMap.distanceToEntityOBB(pLat: 0, pFwd: 0, entity: e, atTime: 0.0)
            if e.kind == .vehicle {
                if d < minC { minC = d }
            } else {
                if d < minP { minP = d }
                if e.personRole == .police && d < minPol { minPol = d }
                if e.personRole == .hostile && d < minHos { minHos = d }
            }
        }
        return (minB, minC, minP, minPol, minHos)
    }

    // MARK: - Mode A: Collision-Free Walking S0

    private func stepWalking(map: SemanticEnvMap, input: UnifiedS0Input) -> UnifiedS0Output {
        let clr = measureImmediateClearances(map: map, rays: input.depthRays)
        let goalDist = hypot(input.goalLatM, input.goalFwdM)
        let goalAngle = atan2(input.goalLatM, input.goalFwdM) // 0=fwd, +right, -left

        // Check if direct line toward goal is blocked by a building within 6.5m -> engage wall-bypass memory
        var directBlockedByWall = false
        let checkMax = min(6.5, max(1.5, goalDist))
        var rCheck = 1.0
        while rCheck <= checkMax {
            let lx = rCheck * sin(goalAngle)
            let fy = rCheck * cos(goalAngle)
            if map.minDistanceToCellClass(latM: lx, fwdM: fy, targetClass: .building, searchRadiusM: 0.95) < 0.85 {
                directBlockedByWall = true
                break
            }
            rCheck += 0.65
        }
        if directBlockedByWall && input.nowTs >= walkBypassUntil {
            // Choose side with larger open building clearance at +/-55 deg
            let openL = rayClearance(map: map, angleRad: goalAngle - 0.95, maxDistM: 10.0)
            let openR = rayClearance(map: map, angleRad: goalAngle + 0.95, maxDistM: 10.0)
            walkBypassSign = (openR >= openL) ? 1.0 : -1.0
            walkBypassUntil = input.nowTs + 2.2
        } else if !directBlockedByWall && input.nowTs >= walkBypassUntil {
            walkBypassSign = 0.0
        }

        // Candidate heading fan (-145..+145 deg) × brisk walking / threat-sprint speed tiers!
        // Trigger early at 13.5m so ego flanks wide BEFORE a charging Police/Hostile NPC can close inside braking skid distance!
        let threatNearby = (clr.police < 13.5 || clr.hostile < 13.5)
        let anglesDeg: [Double] = [
            0, -10, 10, -22, 22, -35, 35, -50, 50, -68, 68, -88, 88, -112, 112, -138, 138, 180
        ]
        let speeds: [Double] = threatNearby ? [4.8, 3.8, 2.8, 1.8] : [3.6, 2.4, 1.4]
        // Dense close-range time samples prevent fast 4.8 m/s sprint + 2.25 m/s pursuer from tunneling between samples!
        // When a Police/Hostile pursuer closes inside 3.2m, switch to agile 0.62s close-quarters dodge window!
        let urgentCloseThreat = (clr.police < 3.4 || clr.hostile < 3.0)
        let evalTimes: [Double] = urgentCloseThreat
            ? [0.06, 0.14, 0.24, 0.38, 0.56]
            : [0.06, 0.14, 0.24, 0.38, 0.58, 0.84, 1.12, 1.35]

        let egoRadius = 0.40
        // Include 0.75m grid half-diagonal quantization padding (0.53m) + inertia safety margin!
        let hardBldgMargin = egoRadius + 0.68       // 1.08m from mapped building cell center
        // During active Police/Hostile chase, allow nimble 0.98m civilian pass-through (still +24cm clean gap!)
        // so ego NEVER freezes at 0 m/s on a crowded sidewalk while being chased!
        let hardCivilianMargin = threatNearby ? (egoRadius + 0.58) : (egoRadius + 0.96)
        let hardHostileMargin = egoRadius + 1.85    // 2.25m wide flank clearance around hostile NPCs!
        let hardPoliceMargin = egoRadius + 2.15     // 2.55m wide arrest-zone flank clearance around police!
        let hardCarMargin = egoRadius + 1.25        // 1.65m strict vehicle shield even during evasive sprints!

        // Compute normalized repulsive escape direction away from any close Police/Hostile threat (< 8.5m)
        var awayLat = 0.0
        var awayFwd = 0.0
        if threatNearby {
            for e in map.entities where e.kind == .person && e.personRole != .civilian {
                let d = hypot(e.latM, e.fwdM)
                if d > 0.05 && d < 9.0 {
                    let w = ((9.0 - d) / d) * (e.personRole == .police ? 1.4 : 1.2)
                    awayLat -= e.latM * w
                    awayFwd -= e.fwdM * w
                }
            }
            let aNorm = hypot(awayLat, awayFwd)
            if aNorm > 1e-4 { awayLat /= aNorm; awayFwd /= aNorm }
        }

        var bestScore = -1e9
        var bestAngle = 0.0
        var bestSpeed = 0.0
        var bestPts: [[Double]] = [[0, 0]]
        var bestReason = "🚶 步行 S0 停步禮讓觀察"
        var debugArcs: [CandidateArcDebug] = []
        debugArcs.reserveCapacity(anglesDeg.count)

        // Best sprint-escape fallback when a Police/Hostile pursuer is already inside normal margin:
        // strictly collision-free against buildings, water, cars & civilians, maximizing separation from pursuers!
        var bestThreatEscScore = -1e9
        var bestThreatEscAng = 0.0
        var bestThreatEscSpd = 0.0
        var bestThreatEscPts: [[Double]] = [[0, 0]]

        for deg in anglesDeg {
            let ang = deg * Double.pi / 180.0
            let sinA = sin(ang)
            let cosA = cos(ang)
            var arcBestSafe = false
            var arcBestScore = -1e9
            var arcSamplePts: [[Double]] = []

            for spd in speeds {
                let cappedSpd = threatNearby ? spd : min(spd, max(0.9, goalDist * 1.15))
                var safe = true
                var safeStaticAndCiv = true
                var minBldgD = 12.0
                var minCarD = 20.0
                var minPedD = 20.0
                var minPoliceD = 25.0
                var minHostileD = 25.0
                var roadSteps = 0
                var sidewalkSteps = 0
                var unknownSteps = 0
                var pts: [[Double]] = [[0.0, 0.0]]

                // Immediate depth-ray reflex guard along candidate direction (within +/-16 deg)
                for ray in input.depthRays where ray.hitClass == .building || ray.hitClass == .water {
                    if abs(SemanticEnvMap.wrapAngle(ray.angleRad - ang)) <= 0.28 {
                        if ray.hitDistM < cappedSpd * 0.50 + hardBldgMargin {
                            safe = false; safeStaticAndCiv = false
                            break
                        }
                    }
                }
                if !safeStaticAndCiv { continue }

                for t in evalTimes {
                    // Realistic human inertia rollout: blend current forward momentum during first 0.25s braking/turn phase!
                    let blend = min(1.0, t / 0.28)
                    let skidFwd = input.currentSpeedMps * (1.0 - blend) * 0.24
                    let px = cappedSpd * t * sinA
                    let py = cappedSpd * t * cosA + skidFwd
                    pts.append([px, py])

                    // 0. Never walk blind into unmapped `.unknown` fog-of-war — EXCEPT allow >2.5m behind ego during threat retreat
                    //    (ego just walked through the immediate 2.5m behind it, so don't block a lifesaving 180-deg retreat!).
                    let cellCls = map.cellClass(latM: px, fwdM: py)
                    if abs(ang) > 1.25 && cellCls == .unknown && (!threatNearby || t <= 0.45) {
                        safe = false; safeStaticAndCiv = false
                        break
                    }

                    // 1. Building / Wall / Water hard clearance from persistent SemanticEnvMap
                    //    Human stopping distance at 4.8 m/s (a=6.5 m/s^2) is 1.77m (~0.58s), so during threat sprints
                    //    only check static walls within 0.62s (don't reject 4.8 m/s sprint because of a far wall 6.5m away!).
                    if !threatNearby || t <= 0.85 {
                        let bDist = map.minDistanceToCellClass(latM: px, fwdM: py, targetClass: .building, searchRadiusM: 2.8)
                        if bDist < minBldgD { minBldgD = bDist }
                        if bDist < hardBldgMargin {
                            safe = false; safeStaticAndCiv = false
                            break
                        }
                        let wDist = map.minDistanceToCellClass(latM: px, fwdM: py, targetClass: .water, searchRadiusM: 1.8)
                        if wDist < hardBldgMargin + 0.25 {
                            safe = false; safeStaticAndCiv = false
                            break
                        }
                    }

                    // 2. Semantic terrain preference (prefer sidewalk & crosswalk over active road; avoid blind unknown reverse!)
                    if cellCls == .road { roadSteps += 1 }
                    else if cellCls == .sidewalk || cellCls == .crosswalk { sidewalkSteps += 1 }
                    else if cellCls == .unknown { unknownSteps += 1 }

                    // 3. Dynamic tracked Vehicles & Pedestrians (strictly time-matched at `t` for pursuing Police/Hostiles!)
                    for e in map.entities {
                        if e.kind == .vehicle {
                            let carSpd = e.speedMps
                            let frontDanger = carSpd > 0.5 ? (carSpd * 0.95 + 2.6) : 0.45
                            let d0 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: max(0.0, t - 0.10), extraFrontM: frontDanger)
                            let d1 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t, extraFrontM: frontDanger)
                            let d2 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t + 0.35, extraFrontM: frontDanger)
                            let d = min(d0, min(d1, d2))
                            if d < minCarD { minCarD = d }
                            if d < hardCarMargin {
                                safe = false; safeStaticAndCiv = false
                                break
                            }
                        } else {
                            // Compare ego(t) vs pursuer(t) at MATCHED timestamp t (avoids false ghost collision when sprinting away!)
                            let dSame = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t)
                            let d: Double
                            if e.personRole == .civilian {
                                let d0 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: max(0.0, t - 0.10))
                                let d2 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t + 0.25)
                                d = min(d0, min(dSame, d2))
                            } else {
                                d = dSame
                            }
                            if d < minPedD { minPedD = d }
                            let reqMargin: Double
                            switch e.personRole {
                            case .police:
                                if d < minPoliceD { minPoliceD = d }
                                reqMargin = hardPoliceMargin
                            case .hostile:
                                if d < minHostileD { minHostileD = d }
                                reqMargin = hardHostileMargin
                            case .civilian:
                                reqMargin = hardCivilianMargin
                            }
                            if d < reqMargin {
                                safe = false
                                // Never abort full-horizon check for Police/Hostile threat-escape fallback:
                                // keep evaluating buildings/cars/civilians & true t=1.35s escape separation!
                                if e.personRole == .civilian {
                                    safeStaticAndCiv = false
                                    break
                                }
                            }
                        }
                    }
                    if !safeStaticAndCiv { break }
                }

                if pts.count > arcSamplePts.count { arcSamplePts = pts }
                if !safe && safeStaticAndCiv && threatNearby {
                    let endPt = pts.last ?? [0, 0]
                    var endMinThreat = 25.0
                    for e in map.entities where e.kind == .person && e.personRole != .civilian {
                        let dEnd = SemanticEnvMap.distanceToEntityOBB(pLat: endPt[0], pFwd: endPt[1], entity: e, atTime: evalTimes.last ?? 1.35)
                        if dEnd < endMinThreat { endMinThreat = dEnd }
                    }
                    // Strictly forbid tunneling through a pursuer! Weight trajectory MINIMUM threat clearance overwhelmingly!
                    let minThreatNow = min(minPoliceD, minHostileD)
                    let tunnelPenalty = (minThreatNow < 1.08) ? -60.0 : 0.0
                    let escScore = tunnelPenalty + minThreatNow * 14.0 + endMinThreat * 2.2 + cappedSpd * 1.1 - abs(SemanticEnvMap.wrapAngle(ang - prevWalkHeadingRad)) * 0.35
                    if escScore > bestThreatEscScore {
                        bestThreatEscScore = escScore
                        bestThreatEscAng = ang
                        bestThreatEscSpd = cappedSpd
                        bestThreatEscPts = pts
                    }
                }
                guard safe else { continue }

                // Score this safe walking trajectory
                let endPt = pts.last ?? [0, 0]
                let endGoalDist = hypot(input.goalLatM - endPt[0], input.goalFwdM - endPt[1])
                let progressM = goalDist - endGoalDist

                let angDiffGoal = abs(SemanticEnvMap.wrapAngle(ang - goalAngle))
                let angDiffPrev = abs(SemanticEnvMap.wrapAngle(ang - prevWalkHeadingRad))

                var score = progressM * (threatNearby ? 1.8 : 3.8)
                score += cappedSpd * (threatNearby ? 1.55 : 0.55)
                score -= angDiffGoal * (threatNearby ? 0.25 : 0.65)
                score -= angDiffPrev * 0.40
                score += min(2.6, minBldgD) * 0.90
                score += min(4.2, minCarD) * 0.50
                score += min(3.2, minPedD) * 0.60
                // Strong tactical evasion rewards away from police officers & hostile attackers!
                score += min(10.0, minPoliceD) * 3.60
                score += min(9.0, minHostileD) * 3.20
                if threatNearby && (abs(awayLat) > 0.01 || abs(awayFwd) > 0.01) {
                    let awayAlign = sinA * awayLat + cosA * awayFwd
                    score += awayAlign * 2.85
                }
                score += Double(sidewalkSteps) * (threatNearby ? 0.05 : 0.20)
                score -= Double(roadSteps) * (threatNearby ? 0.02 : 0.14)
                score -= Double(unknownSteps) * 0.35

                // Wall-bypass consistency bonus when rounding a building
                if walkBypassSign != 0.0 {
                    let sideMatch = (ang - goalAngle) * walkBypassSign
                    if sideMatch > 0.15 { score += 1.45 }
                }

                if score > arcBestScore {
                    arcBestScore = score
                    arcBestSafe = true
                    arcSamplePts = pts
                }
                if score > bestScore {
                    bestScore = score
                    bestAngle = ang
                    bestSpeed = cappedSpd
                    bestPts = pts
                    if minPoliceD < 7.5 {
                        bestReason = String(format: "🚔 步行 S0 偵測警察 (距 %.1fm) 加速繞離警戒圈", minPoliceD)
                    } else if minHostileD < 6.5 {
                        bestReason = String(format: "🥊 步行 S0 偵測攻擊性路人 (距 %.1fm) 衝刺閃避脫離", minHostileD)
                    } else if minCarD < 4.5 {
                        bestReason = String(format: "🚶 步行 S0 避讓車輛 (距車 %.1fm) 沿安全側通行", minCarD)
                    } else if minPedD < 2.6 {
                        bestReason = String(format: "🚶 步行 S0 禮讓普通路人 (距人 %.1fm) 平滑繞行", minPedD)
                    } else if minBldgD < 1.8 {
                        bestReason = String(format: "🚶 步行 S0 貼建築安全距 (%.1fm) 沿走廊繞行", minBldgD)
                    } else {
                        bestReason = String(format: "🚶 步行 S0 安全巡航 (%.1f m/s・無障暢通)", cappedSpd)
                    }
                }
            }

            if !arcSamplePts.isEmpty {
                debugArcs.append(CandidateArcDebug(points: arcSamplePts, safe: arcBestSafe, selected: false, score: arcBestScore))
            }
        }

        // If a Police/Hostile pursuer compressed normal margin, NEVER freeze at 0 m/s — take the highest-separation sprint arc!
        if bestSpeed <= 0.05 && threatNearby && bestThreatEscSpd > 0.1 {
            bestAngle = bestThreatEscAng
            bestSpeed = bestThreatEscSpd
            bestPts = bestThreatEscPts
            bestReason = (clr.police <= clr.hostile)
                ? "🚔 步行 S0 極限衝刺甩離警察追捕"
                : "🥊 步行 S0 極限衝刺甩開攻擊性路人"
        }

        // Active evasion fallback if all normal arcs are blocked: NEVER freeze in front of an approaching pedestrian!
        // Try 4 candidate sidestep bearings (repulsive away, perp-left, perp-right, opposite-velocity) and pick first safe one!
        let emergencyStop = (bestSpeed <= 0.05)
        if emergencyStop {
            var repLat = 0.0
            var repFwd = 0.0
            for e in map.entities {
                let d = hypot(e.latM, e.fwdM)
                let rangeM: Double = (e.kind == .person && e.personRole == .police) ? 7.5 : ((e.kind == .person && e.personRole == .hostile) ? 6.5 : 3.5)
                let roleBoost: Double = (e.kind == .person && e.personRole == .police) ? 3.0 : ((e.kind == .person && e.personRole == .hostile) ? 2.4 : 1.0)
                if d < rangeM && d > 0.05 {
                    let w = ((rangeM - d) / d) * roleBoost
                    repLat -= e.latM * w
                    repFwd -= e.fwdM * w
                }
            }
            if hypot(repLat, repFwd) > 0.10 {
                let baseAng = atan2(repLat, repFwd)
                let candAngs = [baseAng, baseAng + 0.85, baseAng - 0.85, baseAng + 1.45, baseAng - 1.45, baseAng + 2.2, baseAng - 2.2, baseAng + Double.pi]
                for escAng in candAngs {
                    let escSpd = threatNearby ? 3.85 : 2.65
                    let ex = escSpd * 0.42 * sin(escAng)
                    let ey = escSpd * 0.42 * cos(escAng)
                    let cEsc = map.cellClass(latM: ex, fwdM: ey)
                    guard cEsc != .unknown && cEsc != .building && cEsc != .water else { continue }
                    guard map.minDistanceToCellClass(latM: ex, fwdM: ey, targetClass: .building, searchRadiusM: 1.8) >= 1.08 else { continue }
                    var rayBlocked = false
                    for ray in input.depthRays where ray.hitClass == .building || ray.hitClass == .water {
                        if abs(SemanticEnvMap.wrapAngle(ray.angleRad - escAng)) <= 0.30 && ray.hitDistM < 1.35 {
                            rayBlocked = true; break
                        }
                    }
                    if rayBlocked { continue }
                    var entSafe = true
                    for e in map.entities {
                        if e.kind == .vehicle {
                            if SemanticEnvMap.distanceToEntityOBB(pLat: ex, pFwd: ey, entity: e, atTime: 0.40, extraFrontM: e.speedMps * 0.7 + 1.2) < 1.35 {
                                entSafe = false; break
                            }
                        } else {
                            let dNow = SemanticEnvMap.distanceToEntityOBB(pLat: 0, pFwd: 0, entity: e, atTime: 0.0)
                            let dEsc = SemanticEnvMap.distanceToEntityOBB(pLat: ex, pFwd: ey, entity: e, atTime: 0.40)
                            if dEsc < max(0.92, dNow - 0.05) {
                                entSafe = false; break
                            }
                        }
                    }
                    if entSafe {
                        return UnifiedS0Output(
                            mode: .walking,
                            steerNorm: max(-1.0, min(1.0, escAng / 1.2)),
                            targetSpeedMps: escSpd,
                            throttleNorm: threatNearby ? 0.95 : 0.50,
                            brakeNorm: 0.0,
                            walkCmdLatMps: escSpd * sin(escAng),
                            walkCmdFwdMps: escSpd * cos(escAng),
                            walkYawRateRadS: max(-2.4, min(2.4, escAng * 2.0)),
                            lx: Int16((sin(escAng) * 24000.0).rounded()),
                            ly: Int16((-cos(escAng) * 24000.0).rounded()),
                            rx: 0, r2: 0, l2: 0, holdCross: threatNearby,
                            emergencyStop: false,
                            reversing: false,
                            minClearanceBuildingM: clr.bldg,
                            minClearanceCarM: clr.car,
                            minClearancePersonM: clr.person,
                            minClearancePoliceM: clr.police,
                            minClearanceHostileM: clr.hostile,
                            selectedTrajectory: [[0.0, 0.0], [ex, ey]],
                            candidateArcs: debugArcs,
                            reasonZh: clr.police < 7.5 ? "🚔 步行 S0 緊急閃離警察攔截範圍" : (clr.hostile < 6.5 ? "🥊 步行 S0 衝刺閃避攻擊性路人" : "🚶 步行 S0 主動側身讓道（避開迎面行人/車輛）")
                        )
                    }
                }
            }
            let openL = rayClearance(map: map, angleRad: -0.7, maxDistM: 8.0)
            let openR = rayClearance(map: map, angleRad: 0.7, maxDistM: 8.0)
            let turnDir = openR >= openL ? 1.0 : -1.0
            let stopReason = clr.car < 4.0
                ? "🛑 步行 S0 停步禮讓來車（零碰撞防護）"
                : (clr.person < 2.2 ? "🛑 步行 S0 停步避讓密集行人" : "🛑 步行 S0 前方受阻原位轉向尋路")
            return UnifiedS0Output(
                mode: .walking,
                steerNorm: turnDir * 0.45,
                targetSpeedMps: 0.0,
                throttleNorm: 0.0,
                brakeNorm: 1.0,
                walkCmdLatMps: 0.0,
                walkCmdFwdMps: 0.0,
                walkYawRateRadS: turnDir * 1.4,
                lx: 0, ly: 0, rx: Int16((turnDir * 14000.0).rounded()),
                r2: 0, l2: 0, holdCross: false,
                emergencyStop: true,
                reversing: false,
                minClearanceBuildingM: clr.bldg,
                minClearanceCarM: clr.car,
                minClearancePersonM: clr.person,
                minClearancePoliceM: clr.police,
                minClearanceHostileM: clr.hostile,
                selectedTrajectory: [[0.0, 0.0]],
                candidateArcs: debugArcs,
                reasonZh: stopReason
            )
        }

        prevWalkHeadingRad = bestAngle
        // Mark selected arc for visualization
        let cmdLat = bestSpeed * sin(bestAngle)
        let cmdFwd = bestSpeed * cos(bestAngle)
        // Smoothly align camera/facing heading toward walking direction (faster agile turn when evading threats!)
        let maxYawR = threatNearby ? 3.6 : 2.4
        let yawRate = max(-maxYawR, min(maxYawR, bestAngle * (threatNearby ? 3.2 : 2.4)))
        let lxNorm = max(-1.0, min(1.0, cmdLat / 3.8))
        let lyNorm = max(-1.0, min(1.0, cmdFwd / 3.8))

        return UnifiedS0Output(
            mode: .walking,
            steerNorm: max(-1.0, min(1.0, bestAngle / 1.2)),
            targetSpeedMps: bestSpeed,
            throttleNorm: min(1.0, bestSpeed / 4.2),
            brakeNorm: 0.0,
            walkCmdLatMps: cmdLat,
            walkCmdFwdMps: cmdFwd,
            walkYawRateRadS: yawRate,
            lx: Int16((lxNorm * 28000.0).rounded()),
            ly: Int16((-lyNorm * 28000.0).rounded()),
            rx: Int16((max(-1.0, min(1.0, yawRate / 2.0)) * 14000.0).rounded()),
            r2: 0, l2: 0, holdCross: bestSpeed >= 2.8,
            emergencyStop: false,
            reversing: false,
            minClearanceBuildingM: clr.bldg,
            minClearanceCarM: clr.car,
            minClearancePersonM: clr.person,
            minClearancePoliceM: clr.police,
            minClearanceHostileM: clr.hostile,
            selectedTrajectory: bestPts,
            candidateArcs: debugArcs,
            reasonZh: bestReason
        )
    }

    // MARK: - Mode B: Collision-Free Driving S0 (1.55-ton Inertia + 15Hz Lag + 3-Circle Car Spine)

    private func stepDriving(map: SemanticEnvMap, input: UnifiedS0Input) -> UnifiedS0Output {
        let clr = measureImmediateClearances(map: map, rays: input.depthRays)
        let vCur = max(0.0, input.currentSpeedMps)
        let goalDist = hypot(input.goalLatM, input.goalFwdM)
        let goalAngle = atan2(input.goalLatM, max(0.5, input.goalFwdM))

        // Vehicle physical footprint represented by 3 circles along car centerline:
        // half-length = 2.25m, half-width = 0.98m -> circles at s = -1.30, 0.0, +1.30m (radius 1.02m)
        let spineOffsets: [Double] = [-1.30, 0.0, 1.30]
        let carBodyRadius = 1.02

        // Safety margins (include 0.75m grid half-diagonal 0.53m + 15Hz latency + 1.55-ton inertia!)
        let bldgHardDist = carBodyRadius + 0.68      // 1.70m from spine (zero building hits!)
        let sidewalkHardDist = carBodyRadius + 0.16  // 1.18m from spine (all 4 wheels strictly on road, smooth 90-deg turns!)
        let civilianHardDist = carBodyRadius + 1.55  // 2.57m from spine (generous human safety halo!)
        let hostileHardDist = carBodyRadius + 1.35   // 2.37m from spine (swerve cleanly around charging attackers without freezing!)
        let policeHardDist = carBodyRadius + 1.65    // 2.67m from spine (evade police pull-out range while staying mobile!)
        let carHardDist = carBodyRadius + 0.92       // 1.94m from spine to other car OBB edge

        // Account for 15Hz latency (0.16s) + realistic braking deceleration (7.2 m/s^2 for 1.55-ton car)
        let stopDistNow = (vCur * vCur) / (2.0 * 6.8) + vCur * 0.24 + 2.6

        // Check active safe reverse K-turn window (full multi-point rear swept check!)
        if input.nowTs < reverseUntil {
            var rearClear = true
            for rBack in [1.8, 3.2, 4.6] {
                if map.minDistanceToCellClass(latM: 0, fwdM: -rBack, targetClass: .building, searchRadiusM: 2.6) < 1.9 {
                    rearClear = false; break
                }
                for e in map.entities {
                    let req = (e.kind == .person) ? 2.8 : 2.3
                    if SemanticEnvMap.distanceToEntityOBB(pLat: 0, pFwd: -rBack, entity: e, atTime: 0.4) < req {
                        rearClear = false; break
                    }
                }
                if !rearClear { break }
            }
            if rearClear {
                let steerRev = reverseSteerSign * 0.85
                return UnifiedS0Output(
                    mode: .driving,
                    steerNorm: steerRev,
                    targetSpeedMps: -2.8,
                    throttleNorm: 0.0,
                    brakeNorm: 0.65,
                    walkCmdLatMps: 0, walkCmdFwdMps: 0, walkYawRateRadS: 0,
                    lx: Int16((steerRev * 26000.0).rounded()), ly: 0, rx: 0,
                    r2: 0, l2: 170, holdCross: false,
                    emergencyStop: false,
                    reversing: true,
                    minClearanceBuildingM: clr.bldg,
                    minClearanceCarM: clr.car,
                    minClearancePersonM: clr.person,
                    minClearancePoliceM: clr.police,
                    minClearanceHostileM: clr.hostile,
                    selectedTrajectory: [[0.0, 0.0], [steerRev * 1.2, -3.5]],
                    candidateArcs: [],
                    reasonZh: "🔄 開車 S0 安全倒車脫困（後方環境地圖已確認淨空）"
                )
            } else {
                reverseUntil = 0.0
            }
        }

        // Proactive Crosswalk & Road-Crossing Civilian Pedestrian Yield:
        // ONLY yield/brake to 0 m/s for ORDINARY CIVILIANS crossing the road/crosswalk!
        // NEVER brake to 0 m/s right beside a pursuing Police officer or Hostile attacker (they will yank you out of the car!);
        // instead, Driving S0 actively swerves around Police/Hostiles and maintains escape speed!
        var pedYieldUrgent = false
        var pedNearestM = 99.0
        let yieldHorizonM = max(9.5, stopDistNow + 5.0)
        for e in map.entities where e.kind == .person && e.personRole == .civilian {
            for tCheck in [0.0, 0.4, 0.8, 1.3, 1.9, 2.5] {
                let pc = e.predictedCenter(at: tCheck)
                if pc.fwdM > 0.2 && pc.fwdM < yieldHorizonM && abs(pc.latM) < 2.8 {
                    let clsNow = map.cellClass(latM: pc.latM, fwdM: pc.fwdM)
                    if clsNow == .road || clsNow == .crosswalk || abs(pc.latM) < 1.95 {
                        pedYieldUrgent = true
                        pedNearestM = min(pedNearestM, max(0.0, e.fwdM))
                    }
                }
            }
        }
        let driveThreatNearby = (clr.police < 10.5 || clr.hostile < 10.5)

        // Blind-intersection speed cap: if a building corner sits within 12m at +/-25..55 deg OR crosswalk ahead,
        // cap cruising speed to 8.8 m/s (brisk city speed with stopping distance < 6m!)
        var nearCornerOrCrosswalk = false
        for ray in input.depthRays where ray.hitClass == .building {
            let absA = abs(ray.angleRad)
            if absA >= 0.40 && absA <= 0.95 && ray.hitDistM < 11.5 {
                nearCornerOrCrosswalk = true; break
            }
        }
        if !nearCornerOrCrosswalk {
            for dFwd in stride(from: 4.0, through: 13.0, by: 3.0) {
                if map.cellClass(latM: 0.0, fwdM: dFwd) == .crosswalk {
                    nearCornerOrCrosswalk = true; break
                }
            }
        }
        let maxZoneSpeed = nearCornerOrCrosswalk ? 8.8 : 14.0

        // Candidate Ackermann curvatures (rad/m; up to +/-0.20 -> 5.0m tight city-intersection turning radius!)
        let maxKappa = 0.20
        let kappas: [Double] = [
            0.0,
            -0.015, 0.015, -0.032, 0.032,
            -0.055, 0.055, -0.082, 0.082,
            -0.112, 0.112, -0.145, 0.145,
            -0.175, 0.175, -0.200, 0.200
        ]
        let speedTiers: [Double] = [14.0, 10.5, 7.8, 5.4, 3.2]
        // Speed-adaptive rollout horizon: crisp 1.25s for slow 90-deg turns, up to 1.75s at high cruising speed!
        let horizonScale = max(0.72, min(1.0, 0.62 + vCur * 0.035))
        let evalTimes: [Double] = [0.16, 0.34, 0.56, 0.82, 1.12, 1.46, 1.75].map { $0 * horizonScale }

        var bestScore = -1e9
        var bestKappa = 0.0
        var bestSpeed = 0.0
        var bestPts: [[Double]] = [[0, 0]]
        var bestReason = "🛑 開車 S0 主動煞停防護"
        var debugArcs: [CandidateArcDebug] = []
        debugArcs.reserveCapacity(kappas.count)

        // Track best "threat-evasion fallback" arc (strictly collision-free vs buildings/sidewalks/cars/civilians,
        // maximizing clearance from pursuing police/hostiles!) so a car NEVER freezes at 0 m/s to get pulled out!
        var bestThreatEscapeScore = -1e9
        var bestThreatEscapeKappa = 0.0
        var bestThreatEscapeSpeed = 0.0
        var bestThreatEscapePts: [[Double]] = [[0, 0]]

        for kappa in kappas {
            // Lateral grip speed cap: a_lat_max = 4.6 m/s^2 -> v_curve = sqrt(4.6 / |kappa|)
            let vCurveMax = min(maxZoneSpeed, sqrt(4.6 / max(0.005, abs(kappa))))
            var arcBestSafe = false
            var arcBestScore = -1e9
            var arcSamplePts: [[Double]] = []

            for rawSpd in speedTiers {
                let targetSpd = min(rawSpd, vCurveMax)
                var safe = true
                var safeStaticAndCiv = true
                var minBldgD = 15.0
                var minSidewalkD = 15.0
                var minCarD = 30.0
                var minPedD = 30.0
                var minPoliceD = 30.0
                var minHostileD = 30.0
                var roadHits = 0
                var unknownHits = 0
                var pts: [[Double]] = [[0.0, 0.0]]

                // Exact physics-integrated arc distance s(t) with 0.16s Remote Play latency + 1.55-ton accel/brake limits!
                var sAccum = 0.0
                var vSim = vCur
                var tPrev = 0.0

                for t in evalTimes {
                    let dtStep = t - tPrev
                    tPrev = t
                    if t > 0.16 {
                        if vSim < targetSpd {
                            vSim = min(targetSpd, vSim + 3.8 * dtStep)
                        } else {
                            vSim = max(targetSpd, vSim - 6.8 * dtStep)
                        }
                    }
                    sAccum += vSim * dtStep
                    let s = max(0.25, sAccum)
                    let theta = kappa * s
                    let cx: Double
                    let cy: Double
                    if abs(kappa) < 1e-4 {
                        cx = 0.0
                        cy = s
                    } else {
                        cx = (1.0 - cos(theta)) / kappa
                        cy = sin(theta) / kappa
                    }
                    pts.append([cx, cy])

                    let sinT = sin(theta)
                    let cosT = cos(theta)

                    // Check all 3 car spine circles against buildings, sidewalks, people, and vehicles!
                    for sOff in spineOffsets {
                        let px = cx + sOff * sinT
                        let py = cy + sOff * cosT

                        // 1. Building / Wall / Water hard check
                        let bDist = map.minDistanceToCellClass(latM: px, fwdM: py, targetClass: .building, searchRadiusM: 3.6)
                        if bDist < minBldgD { minBldgD = bDist }
                        if bDist < bldgHardDist {
                            safe = false; safeStaticAndCiv = false
                            break
                        }
                        let wDist = map.minDistanceToCellClass(latM: px, fwdM: py, targetClass: .water, searchRadiusM: 2.6)
                        if wDist < bldgHardDist {
                            safe = false; safeStaticAndCiv = false
                            break
                        }

                        // 2. Sidewalk curb hard check (keep car strictly on road & crosswalk!)
                        let swDist = map.minDistanceToCellClass(latM: px, fwdM: py, targetClass: .sidewalk, searchRadiusM: 2.6)
                        if swDist < minSidewalkD { minSidewalkD = swDist }
                        if swDist < sidewalkHardDist {
                            safe = false; safeStaticAndCiv = false
                            break
                        }

                        // 3. Dynamic tracked Pedestrians & Vehicles across swept window [t-0.15, t+0.40]
                        for e in map.entities {
                            if e.kind == .person {
                                let d0 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: max(0.0, t - 0.10))
                                let d1 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t)
                                let d2 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t + 0.45)
                                let d = min(d0, min(d1, d2))
                                if d < minPedD { minPedD = d }
                                let reqPedDist: Double
                                switch e.personRole {
                                case .police:
                                    if d < minPoliceD { minPoliceD = d }
                                    reqPedDist = policeHardDist
                                case .hostile:
                                    if d < minHostileD { minHostileD = d }
                                    reqPedDist = hostileHardDist
                                case .civilian:
                                    reqPedDist = civilianHardDist
                                }
                                if d < reqPedDist {
                                    safe = false
                                    if e.personRole == .civilian || d < (carBodyRadius + 0.65) {
                                        safeStaticAndCiv = false
                                    }
                                    break
                                }
                            } else {
                                // Account for oncoming/crossing traffic front stopping zone!
                                let dynPad = e.speedMps > 0.6 ? (e.speedMps * 0.45 + 0.85) : 0.30
                                let d0 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: max(0.0, t - 0.15), extraFrontM: dynPad)
                                let d1 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t, extraFrontM: dynPad)
                                let d2 = SemanticEnvMap.distanceToEntityOBB(pLat: px, pFwd: py, entity: e, atTime: t + 0.25, extraFrontM: dynPad)
                                let d = min(d0, min(d1, d2))
                                if d < minCarD { minCarD = d }
                                let reqCarD = carHardDist + min(0.85, vSim * 0.06)
                                if d < reqCarD {
                                    safe = false; safeStaticAndCiv = false
                                    break
                                }
                            }
                        }
                        if !safeStaticAndCiv { break }
                    }
                    if !safeStaticAndCiv { break }

                    let clsCenter = map.cellClass(latM: cx, fwdM: cy)
                    if clsCenter == .road || clsCenter == .crosswalk { roadHits += 1 }
                    else if clsCenter == .unknown { unknownHits += 1 }
                }

                // Verify direct close-range depth rays along arc launch bearing don't see an unmapped wall inside stopping distance!
                if safeStaticAndCiv {
                    let launchAng = kappa * min(5.5, stopDistNow * 0.45)
                    for ray in input.depthRays where ray.hitClass == .building || ray.hitClass == .water {
                        if abs(SemanticEnvMap.wrapAngle(ray.angleRad - launchAng)) <= 0.20 {
                            if ray.hitDistM < max(4.0, stopDistNow) {
                                safe = false; safeStaticAndCiv = false
                                break
                            }
                        }
                    }
                }

                if pts.count > arcSamplePts.count { arcSamplePts = pts }
                if !safe && safeStaticAndCiv && driveThreatNearby {
                    let escScore = min(minPoliceD, minHostileD) * 4.5 + targetSpd * 1.4 - abs(kappa) * 2.0
                    if escScore > bestThreatEscapeScore {
                        bestThreatEscapeScore = escScore
                        bestThreatEscapeKappa = kappa
                        bestThreatEscapeSpeed = max(7.5, targetSpd)
                        bestThreatEscapePts = pts
                    }
                }
                guard safe else { continue }

                // Score this safe driving trajectory
                let endPt = pts.last ?? [0, 0]
                let endGoalDist = hypot(input.goalLatM - endPt[0], input.goalFwdM - endPt[1])
                let progressM = goalDist - endGoalDist
                let endHeading = kappa * sAccum
                let headingErr = abs(SemanticEnvMap.wrapAngle(endHeading - input.roadHeadingRad))
                let steerNormCand = max(-1.0, min(1.0, kappa / maxKappa))
                let steerJump = abs(steerNormCand - prevSteerNorm)

                var score = progressM * 3.1
                score += targetSpd * (driveThreatNearby ? 2.35 : 1.45)
                score -= headingErr * (driveThreatNearby ? 1.6 : 2.4)
                score -= steerJump * 1.0
                score -= abs(kappa) * 2.2
                score += Double(roadHits) * 0.75
                score -= Double(unknownHits) * 0.35
                score += min(3.8, minBldgD) * 0.80
                score += min(2.8, minSidewalkD) * 0.75
                score += min(6.5, minCarD) * 0.85
                score += min(6.0, minPedD) * 1.05
                score += min(9.5, minPoliceD) * 2.60
                score += min(8.5, minHostileD) * 2.20

                let goalAlign = abs(SemanticEnvMap.wrapAngle(atan2(endPt[0], max(0.5, endPt[1])) - goalAngle))
                score -= goalAlign * 1.2

                if score > arcBestScore {
                    arcBestScore = score
                    arcBestSafe = true
                    arcSamplePts = pts
                }
                if score > bestScore {
                    bestScore = score
                    bestKappa = kappa
                    bestSpeed = targetSpd
                    bestPts = pts
                    if minPoliceD < 7.5 {
                        bestReason = String(format: "🚨🚗 開車 S0 避開警察攔截圈 (%.1fm) 加速改道脫離", minPoliceD)
                    } else if minHostileD < 6.5 {
                        bestReason = String(format: "⚠️🚗 開車 S0 閃避攻擊性路人 (%.1fm) 保持距離通行", minHostileD)
                    } else if minPedD < 6.0 {
                        bestReason = String(format: "🚗 開車 S0 偵測普通路人 (%.1fm) 減速安全繞行", minPedD)
                    } else if minCarD < 5.5 && abs(kappa) >= 0.03 {
                        bestReason = String(format: "🚗 開車 S0 變道閃避前車 (距車 %.1fm・轉彎半徑 %.0fm)", minCarD, 1.0 / max(0.01, abs(kappa)))
                    } else if minSidewalkD < 2.2 || minBldgD < 3.0 {
                        bestReason = String(format: "🚗 開車 S0 貼車道居中避開路緣/建築 (%.1f km/h)", targetSpd * 3.6)
                    } else {
                        bestReason = String(format: "🚗 開車 S0 沿馬路安全巡航 (%.0f km/h・淨空良好)", targetSpd * 3.6)
                    }
                }
            }

            if !arcSamplePts.isEmpty {
                debugArcs.append(CandidateArcDebug(points: arcSamplePts, safe: arcBestSafe, selected: false, score: arcBestScore))
            }
        }

        // If normal forward arcs were rejected only by a charging police/hostile threat, take the safest
        // maximum-clearance swerve escape arc rather than freezing at 0 m/s to get pulled out!
        if bestSpeed <= 0.1 && driveThreatNearby && bestThreatEscapeSpeed > 0.1 {
            bestKappa = bestThreatEscapeKappa
            bestSpeed = bestThreatEscapeSpeed
            bestPts = bestThreatEscapePts
            bestReason = (clr.police <= clr.hostile)
                ? "🚨🚗 開車 S0 急轉甩脫逼近警察（絕不原地煞停遭拉下車）"
                : "⚠️🚗 開車 S0 加速變道甩開攻擊性路人"
        }

        // Proactive Pedestrian Yield & Emergency Brake Guard:
        // Only trigger straight-ahead pedestrian override when a road/crosswalk pedestrian is actually inside
        // our CHOSEN trajectory's corridor (not on a perpendicular intersection leg we are turning away from!)
        let noSafeForwardArc = (bestSpeed <= 0.1)
        var chosenArcBlockedByPed = false
        if !noSafeForwardArc && pedYieldUrgent {
            for e in map.entities where e.kind == .person && e.personRole == .civilian {
                for tCheck in [0.0, 0.35, 0.75, 1.20] {
                    let pc = e.predictedCenter(at: tCheck)
                    let sCheck = max(0.5, min(stopDistNow + 2.8, pc.fwdM))
                    let arcLat = abs(bestKappa) < 1e-4 ? 0.0 : (1.0 - cos(bestKappa * sCheck)) / bestKappa
                    if pc.fwdM > 0.3 && pc.fwdM < max(6.0, stopDistNow + 2.0) && abs(pc.latM - arcLat) < 2.25 {
                        let clsNow = map.cellClass(latM: pc.latM, fwdM: pc.fwdM)
                        if clsNow == .road || clsNow == .crosswalk || abs(pc.latM - arcLat) < 1.85 {
                            chosenArcBlockedByPed = true
                            pedNearestM = min(pedNearestM, pc.fwdM)
                        }
                    }
                }
            }
        }
        if noSafeForwardArc || chosenArcBlockedByPed {
            driveBlockedSec += input.dt
            // Only enter reverse K-turn if truly stuck against a static obstacle/car (NEVER reverse while yielding to a pedestrian!)
            if !pedYieldUrgent && vCur < 0.45 && driveBlockedSec >= 1.25 {
                let openL = rayClearance(map: map, angleRad: -0.65, maxDistM: 12.0)
                let openR = rayClearance(map: map, angleRad: 0.65, maxDistM: 12.0)
                reverseSteerSign = (openR >= openL) ? -1.0 : 1.0
                reverseUntil = input.nowTs + 1.25
                driveBlockedSec = 0.0
            }
            let stopReason = pedYieldUrgent
                ? String(format: "🛑 開車 S0 斑馬線/路中禮讓行人 (%.1fm) 主動煞停", pedNearestM)
                : String(format: "🛑 開車 S0 前方密集車流/障礙 (車 %.1fm・建築 %.1fm) 緊急煞停", clr.car, clr.bldg)
            return UnifiedS0Output(
                mode: .driving,
                steerNorm: prevSteerNorm * 0.6,
                targetSpeedMps: 0.0,
                throttleNorm: 0.0,
                brakeNorm: 1.0,
                walkCmdLatMps: 0, walkCmdFwdMps: 0, walkYawRateRadS: 0,
                lx: Int16((prevSteerNorm * 0.6 * 26000.0).rounded()), ly: 0, rx: 0,
                r2: 0, l2: 235, holdCross: false,
                emergencyStop: true,
                reversing: false,
                minClearanceBuildingM: clr.bldg,
                minClearanceCarM: clr.car,
                minClearancePersonM: clr.person,
                minClearancePoliceM: clr.police,
                minClearanceHostileM: clr.hostile,
                selectedTrajectory: [[0.0, 0.0]],
                candidateArcs: debugArcs,
                reasonZh: stopReason
            )
        }

        driveBlockedSec = 0.0
        // Smooth steering command mapped from chosen curvature `bestKappa`
        let rawSteer = max(-1.0, min(1.0, bestKappa / maxKappa))
        let steerSmooth = prevSteerNorm * 0.30 + rawSteer * 0.70
        prevSteerNorm = steerSmooth

        // Proportional longitudinal speed controller (throttle vs brake)
        let spdErr = bestSpeed - vCur
        let throttleNorm: Double
        let brakeNorm: Double
        if spdErr >= 0.35 {
            throttleNorm = max(0.18, min(1.0, spdErr / 5.5 + 0.25))
            brakeNorm = 0.0
        } else if spdErr <= -1.2 {
            throttleNorm = 0.0
            brakeNorm = max(0.20, min(1.0, (-spdErr) / 5.0))
        } else {
            throttleNorm = max(0.0, min(0.30, bestSpeed / 20.0))
            brakeNorm = 0.0
        }

        return UnifiedS0Output(
            mode: .driving,
            steerNorm: steerSmooth,
            targetSpeedMps: bestSpeed,
            throttleNorm: throttleNorm,
            brakeNorm: brakeNorm,
            walkCmdLatMps: 0, walkCmdFwdMps: 0, walkYawRateRadS: 0,
            lx: Int16((steerSmooth * 28000.0).rounded()), ly: 0, rx: 0,
            r2: UInt8(clamping: Int((throttleNorm * 220.0).rounded())),
            l2: UInt8(clamping: Int((brakeNorm * 235.0).rounded())),
            holdCross: false,
            emergencyStop: false,
            reversing: false,
            minClearanceBuildingM: clr.bldg,
            minClearanceCarM: clr.car,
            minClearancePersonM: clr.person,
            minClearancePoliceM: clr.police,
            minClearanceHostileM: clr.hostile,
            selectedTrajectory: bestPts,
            candidateArcs: debugArcs,
            reasonZh: bestReason
        )
    }

    private func rayClearance(map: SemanticEnvMap, angleRad: Double, maxDistM: Double) -> Double {
        let sinA = sin(angleRad)
        let cosA = cos(angleRad)
        var r = 1.0
        while r <= maxDistM {
            let c = map.cellClass(latM: r * sinA, fwdM: r * cosA)
            if c == .building || c == .water { return r }
            r += 0.65
        }
        return maxDistM
    }
}
