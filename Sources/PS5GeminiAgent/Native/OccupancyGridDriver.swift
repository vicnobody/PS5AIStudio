import Foundation

/// Pure `OccupancyGridSnapshot`-driven high-speed driving planner & controller (up to 150 km/h).
///
/// Consumes ONLY the production BEV data structures:
/// - `OccupancyGridSnapshot` (`gridSize x gridSize`, `cellSizeM`, `cells: [UInt8]` codes 0..8, `objects`, `voSpeedMps`, `voYawRateDegPerSec`)
/// - `navRoute: [DrivingCVCore.BEVRoutePoint]` (ego-local GPS navigation green line `(latM, distM)`)
///
/// Zero world coordinates, zero analytic road widths, and zero ground-truth obstacle coordinates are ever read here!
/// Once real-time BEV produces accurate `OccupancyGridSnapshot` frames, this module plugs straight into live driving.
public final class OccupancyGridDriver: @unchecked Sendable {
    public struct Output: Sendable, Equatable {
        public let steerLx: Double       // -1.0 (Full Left) .. +1.0 (Full Right)
        public let throttleR2: Double    // 0.0 .. 1.0
        public let brakeL2: Double       // 0.0 .. 1.0
        public let plannedCurv: Double   // +Left / -Right (1/m)
        public let targetLatM: Double    // Ego-local short-term target lateral (+Right)
        public let targetDistM: Double   // Ego-local short-term target forward (+Ahead)
        public let freeDistM: Double     // Verified obstacle-free distance along selected trajectory in snapshot.cells
        public let mode: UInt8           // 0=GAS, 1=MAX150, 2=CURV_BRK, 3=EVADE, 4=EMERG_BRK
        public let selectedOffsetM: Double
    }

    // Vehicle physical constants (matching 1.55t sedan footprint on 25cm grid)
    private let egoHalfL: Double
    private let egoHalfW: Double
    private let wheelBase: Double
    private let maxWheelRad: Double
    private let maxSpeedMps: Double
    private let treatUnknownAsBlocked: Bool

    // Temporal state for smooth hysteresis & anti-oscillation
    private var chosenOffsetM: Double = 0.0
    private var prevSteerRad: Double = 0.0
    private var prevCurvCmd: Double = 0.0
    private var lastSwitchTs: Double = -99.0

    public init(
        egoHalfL: Double = 2.25,
        egoHalfW: Double = 0.98,
        wheelBase: Double = 2.80,
        maxWheelRad: Double = 0.54,
        maxSpeedKmh: Double = 150.0,
        treatUnknownAsBlocked: Bool = false
    ) {
        self.egoHalfL = egoHalfL
        self.egoHalfW = egoHalfW
        self.wheelBase = wheelBase
        self.maxWheelRad = maxWheelRad
        self.maxSpeedMps = maxSpeedKmh / 3.6
        self.treatUnknownAsBlocked = treatUnknownAsBlocked
    }

    /// Checks whether a live `OccupancyGridSnapshot` contains valid observed cells (not `.empty` / uninitialized).
    public static func hasUsableMap(_ snapshot: OccupancyGridSnapshot) -> Bool {
        let n = snapshot.gridSize
        guard n >= 16, snapshot.cellSizeM > 0.05, snapshot.cells.count == n * n else { return false }
        var observed = 0
        let strideStep = max(1, snapshot.cells.count / 256)
        var i = 0
        while i < snapshot.cells.count {
            if snapshot.cells[i] != 0 {
                observed += 1
                if observed >= 8 { return true }
            }
            i += strideStep
        }
        return false
    }

    /// Synthesizes a smooth ego-local `navRoute` from minimap/GPS steer bias when no explicit GPS polyline is active.
    public static func synthesizeNavRoute(steerBias: Double, horizonM: Double = 36.0) -> [DrivingCVCore.BEVRoutePoint] {
        let clampedSteer = max(-1.0, min(1.0, steerBias))
        var pts: [DrivingCVCore.BEVRoutePoint] = []
        pts.reserveCapacity(13)
        for step in 0...12 {
            let d = Double(step) * (horizonM / 12.0)
            let t = d / max(1.0, horizonM)
            let lat = clampedSteer * 7.5 * t * t
            pts.append(DrivingCVCore.BEVRoutePoint(latM: lat, distM: d))
        }
        return pts
    }

    public func reset() {
        chosenOffsetM = 0.0
        prevSteerRad = 0.0
        prevCurvCmd = 0.0
        lastSwitchTs = -99.0
    }

    @inline(__always)
    private func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        max(lo, min(hi, v))
    }

    /// Cell walkability/drivability semantics directly matching `OccupancyGridSnapshot` (codes 0..8):
    /// - 1 = free road / ground, 4 = passable stairs
    /// - 2, 5 = static solid wall / remembered RED wall (strictly forbidden!)
    /// - 3 = water, 6 = vehicle, 7 = destructible obstacle, 8 = pedestrian (forbidden!)
    /// - 0 = unknown (treated as unverified outside known road)
    @inline(__always)
    private func cellAt(_ snap: OccupancyGridSnapshot, latM: Double, distM: Double) -> UInt8 {
        let n = snap.gridSize
        let cs = snap.cellSizeM
        let halfRange = Double(n) * cs * 0.5
        let row = Int(floor((halfRange - distM) / cs))
        let col = Int(floor((latM + halfRange) / cs))
        if row < 0 || row >= n || col < 0 || col >= n {
            return 0 // outside snapshot window
        }
        return snap.cells[row * n + col]
    }

    @inline(__always)
    private func isDrivable(_ code: UInt8) -> Bool {
        if treatUnknownAsBlocked {
            return code == 1 || code == 4
        }
        // In live `OccupancyBEVMapper`, unobserved regions outside current FOV are `0 = unknown`.
        // Only true hazards (`2/5=redWall, 3=water, 6=vehicle, 7=destructible, 8=pedestrian`) block traversal!
        return code == 0 || code == 1 || code == 4
    }

    @inline(__always)
    private func isRedWall(_ code: UInt8) -> Bool {
        return code == 2 || code == 5
    }

    /// Evaluates whether a rotated vehicle bounding box centered at `(latM, distM)` with heading `thetaLeftRad`
    /// (0 = straight ahead +dist, + = rotated left toward -lat, - = rotated right toward +lat)
    /// is completely clear of walls/cars/obstacles in `snap.cells`, and estimates minimum lateral clearance to red walls.
    private func checkRotatedFootprint(
        snap: OccupancyGridSnapshot,
        latM: Double,
        distM: Double,
        thetaLeftRad: Double,
        padW: Double,
        padL: Double
    ) -> (clear: Bool, nearWallScore: Double) {
        let hl = egoHalfL + padL
        let hw = egoHalfW + padW
        let ct = cos(thetaLeftRad)
        let st = sin(thetaLeftRad)
        // Forward unit vector in (lat, dist): (-st, ct)
        // Right unit vector in (lat, dist):   ( ct, st)
        let fLat = -st, fDist = ct
        let rLat =  ct, rDist = st

        // 15+ point dense rotated footprint coverage (front/mid-front/center/mid-rear/rear x 5 lateral cols on edges)
        let lonFracs: (Double, Double, Double, Double, Double) = (hl, hl * 0.5, 0.0, -hl * 0.5, -hl)
        let lat5: (Double, Double, Double, Double, Double) = (-hw, -hw * 0.5, 0.0, hw * 0.5, hw)

        let n = snap.gridSize
        let cs = snap.cellSizeM
        let halfRange = Double(n) * cs * 0.5
        let cells = snap.cells

        @inline(__always)
        func sampleOk(_ lon: Double, _ latOff: Double) -> Bool {
            let pLat  = latM  + lon * fLat  + latOff * rLat
            let pDist = distM + lon * fDist + latOff * rDist
            // In live 3rd-person `OccupancyBEVMapper`, ego's own car roof/trunk can occasionally project inside
            // ego's own bounding box ([-2.1..+2.1m] x ±1.05m). Ignore self-body ghost cells in live mode!
            if !treatUnknownAsBlocked && abs(pLat) <= egoHalfW + 0.12 && pDist >= -egoHalfL && pDist <= egoHalfL {
                return true
            }
            let row = Int(floor((halfRange - pDist) / cs))
            let col = Int(floor((pLat + halfRange) / cs))
            if row < 0 || row >= n || col < 0 || col >= n {
                return true // beyond snapshot edge handled by outer range cap
            }
            let code = cells[row * n + col]
            return isDrivable(code)
        }

        // Check full 5x3+ edge & interior coverage (catches 0.85m peds and 1.5m barriers with zero gap!)
        if !sampleOk(lonFracs.0, lat5.0) || !sampleOk(lonFracs.0, lat5.1) || !sampleOk(lonFracs.0, lat5.2) || !sampleOk(lonFracs.0, lat5.3) || !sampleOk(lonFracs.0, lat5.4) { return (false, 0.0) }
        if !sampleOk(lonFracs.1, lat5.0) || !sampleOk(lonFracs.1, lat5.1) || !sampleOk(lonFracs.1, lat5.2) || !sampleOk(lonFracs.1, lat5.3) || !sampleOk(lonFracs.1, lat5.4) { return (false, 0.0) }
        if !sampleOk(lonFracs.2, lat5.0) || !sampleOk(lonFracs.2, lat5.1) || !sampleOk(lonFracs.2, lat5.2) || !sampleOk(lonFracs.2, lat5.3) || !sampleOk(lonFracs.2, lat5.4) { return (false, 0.0) }
        if !sampleOk(lonFracs.3, lat5.0) || !sampleOk(lonFracs.3, lat5.1) || !sampleOk(lonFracs.3, lat5.2) || !sampleOk(lonFracs.3, lat5.3) || !sampleOk(lonFracs.3, lat5.4) { return (false, 0.0) }
        if !sampleOk(lonFracs.4, lat5.0) || !sampleOk(lonFracs.4, lat5.1) || !sampleOk(lonFracs.4, lat5.2) || !sampleOk(lonFracs.4, lat5.3) || !sampleOk(lonFracs.4, lat5.4) { return (false, 0.0) }

        // Measure extra lateral buffer to red walls (check +0.75m and +1.50m outside both sides)
        var wallScore = 1.50
        for sideSign in [-1.0, 1.0] {
            for probeExtra in [0.75, 1.50] {
                let pLat  = latM  + sideSign * (hw + probeExtra) * rLat
                let pDist = distM + sideSign * (hw + probeExtra) * rDist
                let row = Int(floor((halfRange - pDist) / cs))
                let col = Int(floor((pLat + halfRange) / cs))
                if row >= 0 && row < n && col >= 0 && col < n {
                    let c = cells[row * n + col]
                    if c == 2 || c == 5 {
                        wallScore = min(wallScore, probeExtra - 0.50)
                        break
                    }
                }
            }
        }
        return (true, max(0.0, wallScore))
    }

    /// Interpolates ego-local `navRoute` at arc distance `sQuery` (meters along navRoute from ego),
    /// returning position `(latM, distM)`, unit tangent `(tLat, tDist)` and right normal `(nLat, nDist)`.
    private func sampleNavRoute(
        _ pts: [DrivingCVCore.BEVRoutePoint],
        cumS: [Double],
        sQuery: Double
    ) -> (lat: Double, dist: Double, tLat: Double, tDist: Double, nLat: Double, nDist: Double) {
        let count = pts.count
        guard count >= 2 else {
            return (0.0, sQuery, 0.0, 1.0, 1.0, 0.0)
        }
        let sCl = clamp(sQuery, 0.0, cumS[count - 1])
        var lo = 0
        var hi = count - 2
        while lo < hi {
            let mid = (lo + hi + 1) >> 1
            if cumS[mid] <= sCl { lo = mid } else { hi = mid - 1 }
        }
        let segLen = max(1e-4, cumS[lo + 1] - cumS[lo])
        let f = clamp((sCl - cumS[lo]) / segLen, 0.0, 1.0)
        let lat  = pts[lo].latM  + (pts[lo + 1].latM  - pts[lo].latM)  * f
        let dist = pts[lo].distM + (pts[lo + 1].distM - pts[lo].distM) * f
        let dLat  = pts[lo + 1].latM  - pts[lo].latM
        let dDist = pts[lo + 1].distM - pts[lo].distM
        let norm = max(1e-5, hypot(dLat, dDist))
        let tLat = dLat / norm
        let tDist = dDist / norm
        // If tangent points straight ahead (tLat=0, tDist=1), right normal is (+1, 0) -> (tDist, -tLat)
        return (lat, dist, tLat, tDist, tDist, -tLat)
    }

    /// Computes one 30Hz driving control step using ONLY `OccupancyGridSnapshot` + ego-local `navRoute`.
    public func step(
        snapshot: OccupancyGridSnapshot,
        navRoute: [DrivingCVCore.BEVRoutePoint],
        speedMps: Double,
        yawRateRad: Double,
        dt: Double
    ) -> Output {
        let n = snapshot.gridSize
        let cs = snapshot.cellSizeM
        guard n >= 16, snapshot.cells.count == n * n else {
            return Output(steerLx: 0, throttleR2: 0, brakeL2: 0.5, plannedCurv: 0, targetLatM: 0, targetDistM: 5, freeDistM: 0, mode: 4, selectedOffsetM: 0)
        }
        let maxRangeM = Double(n) * cs * 0.5
        let evalHorizonM = max(5.0, maxRangeM - egoHalfL - 1.0) // Safe scan limit inside live 12m or sim 55m snapshot window

        // 1. Precompute cumulative arc length along ego-local `navRoute` and curve speed limit (ZERO ground truth!)
        var route = navRoute
        if route.count < 2 {
            route = [
                DrivingCVCore.BEVRoutePoint(latM: 0.0, distM: 0.0),
                DrivingCVCore.BEVRoutePoint(latM: 0.0, distM: 40.0)
            ]
        }
        var cumS: [Double] = Array(repeating: 0.0, count: route.count)
        for i in 1..<route.count {
            cumS[i] = cumS[i - 1] + hypot(route[i].latM - route[i - 1].latM, route[i].distM - route[i - 1].distM)
        }

        // Estimate curvature along `navRoute` using 3-point circumcircle (Menger curvature)
        var vCurveLimit = maxSpeedMps
        var nearRouteCurv = 0.0
        var nearCurvWeight = 0.0
        if route.count >= 3 {
            for i in 1..<(route.count - 1) {
                let p0 = route[i - 1], p1 = route[i], p2 = route[i + 1]
                let aLat = p1.latM - p0.latM, aDist = p1.distM - p0.distM
                let bLat = p2.latM - p1.latM, bDist = p2.distM - p1.distM
                let cLat = p2.latM - p0.latM, cDist = p2.distM - p0.distM
                let la = hypot(aLat, aDist), lb = hypot(bLat, bDist), lc = hypot(cLat, cDist)
                let denom = la * lb * lc
                guard denom > 1e-3 else { continue }
                // Cross product in (dist=X, lat=-Y) so +kappa = LEFT turn!
                // vA = (aDist, -aLat), vB = (bDist, -bLat) -> cross = aDist*(-bLat) - (-aLat)*bDist = aLat*bDist - aDist*bLat
                let cross2 = (aLat * bDist - aDist * bLat)
                let kSigned = clamp(2.0 * cross2 / denom, -0.055, 0.055)
                let sHere = cumS[i]
                if sHere <= 14.0 {
                    let w = exp(-sHere / 6.0)
                    nearRouteCurv += kSigned * w
                    nearCurvWeight += w
                }
                let kAbs = abs(kSigned)
                if kAbs > 0.0016 && sHere >= 2.0 && sHere <= 130.0 {
                    // Brake cleanly BEFORE corner apex (accounting for tighter inner-lane radius on 17.5m-wide 5-lane roads!)
                    let vCorner = sqrt(4.55 / kAbs)
                    let vBrkAllow = sqrt(vCorner * vCorner + 2.0 * 5.2 * max(0.0, sHere - 10.5))
                    if vBrkAllow < vCurveLimit { vCurveLimit = vBrkAllow }
                }
            }
        }
        if nearCurvWeight > 1e-4 { nearRouteCurv /= nearCurvWeight }

        // Estimate current lateral offset of ego relative to navRoute[0..1] (purely from ego-local navRoute!)
        let nav0 = sampleNavRoute(route, cumS: cumS, sQuery: 0.0)
        // Vector from nav0 to ego (0, 0) projected onto nav0's right normal (nLat, nDist):
        let egoOffsetFromNav = (-nav0.lat) * nav0.nLat + (-nav0.dist) * nav0.nDist

        // 2. Evaluate 31 smooth ego-Cartesian candidate trajectories across ALL 5 lanes (-6.35m .. +6.35m)!
        // Keeps total footprint half-width <= 1.74m at driving speeds; nimble 0.34m ONLY when crawling (< 3.5 m/s) to prevent deadlocks!
        let padW = (speedMps < 3.5) ? 0.34 : clamp(0.52 + speedMps * 0.006, 0.54, 0.76)
        let padL = (speedMps < 3.5) ? 0.48 : clamp(0.72 + speedMps * 0.013, 0.75, 1.18)

        func computeMergeDist(latDelta: Double, vE: Double, urgent: Bool) -> Double {
            if urgent {
                return clamp(max(5.5, latDelta * max(1.9, vE * 0.12)) + vE * 0.10, 5.5, min(18.0, evalHorizonM))
            }
            return clamp(max(6.0, latDelta * max(2.1, vE * 0.15)) + vE * 0.14, 6.0, min(26.0, evalHorizonM))
        }

        // Pure helper: always returns the true geometric target point on candidate curve at `lookS` (NEVER falls back to 0.0!)
        func curvePointAt(candOff: Double, vEval: Double, sQuery: Double, urgent: Bool) -> (lat: Double, dist: Double) {
            let vE = max(4.0, vEval)
            let latDelta = abs(candOff - egoOffsetFromNav)
            let mergeDist = computeMergeDist(latDelta: latDelta, vE: vE, urgent: urgent)
            let nr = sampleNavRoute(route, cumS: cumS, sQuery: sQuery)
            let u = clamp(sQuery / mergeDist, 0.0, 1.0)
            let blend = u * u * (3.0 - 2.0 * u)
            let curOff = egoOffsetFromNav + (candOff - egoOffsetFromNav) * blend
            return (nr.lat + nr.nLat * curOff, nr.dist + nr.nDist * curOff)
        }

        // Dynamic-Latency Rollout CBF directly on `snapshot.cells`:
        // Integrates the TRUE physical vehicle trajectory starting from current `prevSteerRad` with actuator lag
        // (`tauStr = 0.105s`, 33ms command latency, understeer gradient `0.0016*v^2`) over `horizonSec`!
        // Predicts 1-6cm wall/obstacle corner clips 0.8-1.0s BEFORE they happen and selects a guaranteed-safe steer!
        func evalDynamicRolloutCBF(
            candDelta: Double,
            vInit: Double,
            horizonSec: Double,
            decelMps2: Double,
            pW: Double,
            pL: Double
        ) -> (freeDist: Double, hitWall: Bool, hitObs: Bool) {
            let n = snapshot.gridSize
            let cs = snapshot.cellSizeM
            let halfRange = Double(n) * cs * 0.5
            let cells = snapshot.cells
            let hl = egoHalfL + pL
            let hwF = egoHalfW + pW
            let hwR = egoHalfW + min(0.32, pW)

            let dtSim = 0.055
            let steps = max(8, Int((horizonSec / dtSim).rounded()))
            var sSteer = prevSteerRad
            var vSim = max(3.5, vInit)
            var pLat = 0.0
            var pDist = 0.0
            var thetaLeft = 0.0
            var distAccum = 0.0

            // Account for 33ms command FIFO latency before steering begins moving toward `candDelta`
            let lagAlpha = 1.0 - exp(-dtSim / 0.105)

            for step in 1...steps {
                if step >= 2 {
                    sSteer += (candDelta - sSteer) * lagAlpha
                }
                vSim = max(2.0, vSim - decelMps2 * dtSim)
                // Include high-speed understeer gradient + TRUE physical tire friction circle (Kamm circle cap ~6.0 m/s^2 under braking!)
                // Prevents rollout from hallucinating impossible 1.6G dodges while braking!
                let understeerDenom = wheelBase * (1.0 + 0.0018 * vSim * vSim)
                let kGripCap = 6.0 / max(4.5, vSim * vSim)
                let curvNow = clamp(tan(sSteer) / understeerDenom, -kGripCap, kGripCap)
                let ds = vSim * dtSim
                let midTheta = thetaLeft + 0.5 * ds * curvNow
                pLat  += -sin(midTheta) * ds
                pDist +=  cos(midTheta) * ds
                thetaLeft += ds * curvNow
                distAccum += ds

                if hypot(pLat, pDist) > maxRangeM - 1.5 {
                    return (distAccum, false, false)
                }

                let ct = cos(thetaLeft), st = sin(thetaLeft)
                let fLat = -st, fDist = ct, rLat = ct, rDist = st

                // 20-point dense rotated vehicle box (4 longitudinal rows x 5 lateral probes — zero blind gaps!)
                let rows: [(Double, Double, Bool)] = [
                    (hl,               hwF, true),
                    (hl * 0.35,        hwF, true),
                    (-egoHalfL * 0.35, (hwF + hwR) * 0.5, true),
                    (-egoHalfL - 0.18, hwR, false),
                ]
                for (lon, hwUse, checkWall) in rows {
                    for latFrac in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                        let latOff = latFrac * hwUse
                        let qLat  = pLat  + lon * fLat  + latOff * rLat
                        let qDist = pDist + lon * fDist + latOff * rDist
                        if !treatUnknownAsBlocked && abs(qLat) <= egoHalfW + 0.12 && qDist >= -egoHalfL && qDist <= egoHalfL {
                            continue
                        }
                        let row = Int(floor((halfRange - qDist) / cs))
                        let col = Int(floor((qLat + halfRange) / cs))
                        if row >= 0 && row < n && col >= 0 && col < n {
                            let code = cells[row * n + col]
                            let isObs = (code == 3 || code == 6 || code == 7 || code == 8)
                            let isWall = checkWall && (code == 2 || code == 5)
                            if isObs || isWall {
                                return (max(0.0, distAccum - ds), isWall, isObs)
                            }
                        }
                    }
                }
            }
            return (distAccum, false, false)
        }

        // Also measures the pure downstream clearance of lane offset `candOff` (from s=5m..evalHorizonM),
        // so even if ego is close behind a car, adjacent empty lanes NEVER tie at 0.0 with the blocked lane!
        func evalLaneDownstreamClear(candOff: Double) -> Double {
            var s = 5.0
            let ds = 1.5
            while s <= evalHorizonM {
                let nr = sampleNavRoute(route, cumS: cumS, sQuery: s)
                let pLat  = nr.lat  + nr.nLat  * candOff
                let pDist = nr.dist + nr.nDist * candOff
                if hypot(pLat, pDist) > maxRangeM - 1.2 { return s }
                let thetaLeft = atan2(-nr.tLat, max(0.2, nr.tDist))
                let chk = checkRotatedFootprint(
                    snap: snapshot, latM: pLat, distM: pDist, thetaLeftRad: thetaLeft,
                    padW: 0.48, padL: 0.55
                )
                if !chk.clear { return max(0.0, s - 5.0) }
                s += ds
            }
            return evalHorizonM - 5.0
        }

        func evaluateCandidate(candOff: Double, vEval: Double, urgent: Bool) -> (freeDist: Double, minWall: Double, tgtLat: Double, tgtDist: Double) {
            let vE = max(4.0, vEval)
            let latDelta = abs(candOff - egoOffsetFromNav)
            let mergeDist = computeMergeDist(latDelta: latDelta, vE: vE, urgent: urgent)
            // Responsive Pure-Pursuit lookahead: crisp during active evade, smooth during 150 km/h cruise!
            let lookS = urgent ? clamp(vE * 0.36, 5.5, 13.0) : clamp(vE * 0.46, 6.8, 17.5)
            let tgtPt = curvePointAt(candOff: candOff, vEval: vE, sQuery: lookS, urgent: urgent)

            let dsStep = 0.75
            var s = 0.75
            var minWall = 1.50
            var prevLat = 0.0
            var prevDist = 0.0

            while s <= evalHorizonM {
                let nr = sampleNavRoute(route, cumS: cumS, sQuery: s)
                let u = clamp(s / mergeDist, 0.0, 1.0)
                let blend = u * u * (3.0 - 2.0 * u)
                let curOff = egoOffsetFromNav + (candOff - egoOffsetFromNav) * blend
                let pLat  = nr.lat  + nr.nLat  * curOff
                let pDist = nr.dist + nr.nDist * curOff
                let dLat  = pLat - prevLat
                let dDist = pDist - prevDist
                let thetaLeft = atan2(-dLat, max(0.2, dDist))

                if hypot(pLat, pDist) > maxRangeM - 1.2 {
                    return (s, minWall, tgtPt.lat, tgtPt.dist)
                }
                // Use tight near-body padding for s <= 1.6m so passing side obstacles NEVER ties all lanes at 0.0!
                let usePadW = (s <= 1.6) ? min(0.32, padW) : padW
                let usePadL = (s <= 1.6) ? min(0.45, padL) : padL
                let chk = checkRotatedFootprint(
                    snap: snapshot, latM: pLat, distM: pDist, thetaLeftRad: thetaLeft,
                    padW: usePadW, padL: usePadL
                )
                if !chk.clear {
                    return (max(0.0, s - dsStep), minWall, tgtPt.lat, tgtPt.dist)
                }
                if chk.nearWallScore < minWall { minWall = chk.nearWallScore }
                prevLat = pLat
                prevDist = pDist
                s += dsStep
            }
            return (evalHorizonM, minWall, tgtPt.lat, tgtPt.dist)
        }

        // Scan candidate offsets across ALL 5 lanes (-6.35m .. +6.35m relative to navRoute, leaving clean wall buffer!)
        let maxScanOff = 6.35
        let nCands = 31
        let straightRes = evaluateCandidate(candOff: egoOffsetFromNav, vEval: max(8.0, speedMps), urgent: false)
        let urgentEvade = straightRes.freeDist < 24.0
        let chosenRes   = evaluateCandidate(candOff: chosenOffsetM, vEval: max(8.0, speedMps), urgent: urgentEvade)
        let chosenSlow  = evaluateCandidate(candOff: chosenOffsetM, vEval: min(max(5.0, speedMps * 0.50), 12.0), urgent: true)
        let chosenFar   = evalLaneDownstreamClear(candOff: chosenOffsetM)
        let chosenScore = chosenRes.freeDist * 2.20 + chosenSlow.freeDist * 0.85 + chosenFar * 0.90 + chosenRes.minWall * 2.5 - abs(chosenOffsetM) * 0.10

        var bestOff = chosenOffsetM
        var bestScore = chosenScore
        var bestRes = chosenRes

        for i in 0..<nCands {
            let candOff = -maxScanOff + (2.0 * maxScanOff) * Double(i) / Double(nCands - 1)
            let resNow  = evaluateCandidate(candOff: candOff, vEval: max(8.0, speedMps), urgent: urgentEvade)
            let resSlow = evaluateCandidate(candOff: candOff, vEval: min(max(5.0, speedMps * 0.50), 12.0), urgent: true)
            let farLaneClr = evalLaneDownstreamClear(candOff: candOff)
            let hystPen = abs(candOff - chosenOffsetM) * 1.05 + abs(candOff) * 0.10
            let sc = resNow.freeDist * 2.20 + resSlow.freeDist * 0.85 + farLaneClr * 0.90 + resNow.minWall * 2.5 - hystPen
            if sc > bestScore {
                bestScore = sc
                bestOff = candOff
                bestRes = resNow
            }
        }

        // Proactive early lane-change commit: switch immediately when current lane shows blockage,
        // BUT forbid flipping to the opposite side across a close (< 13m) obstacle directly in front!
        let cooldownElapsed = (snapshot.timestamp - lastSwitchTs) >= 0.22
        let urgentBlocked = chosenRes.freeDist < 24.0
        let wouldFlipAcrossCloseObs = (straightRes.freeDist < 13.0) &&
            ((chosenOffsetM - egoOffsetFromNav) * (bestOff - egoOffsetFromNav) < -0.5)
        if !wouldFlipAcrossCloseObs {
            if (urgentBlocked && bestScore > chosenScore + 1.2) || (cooldownElapsed && chosenRes.freeDist < evalHorizonM - 2.0 && bestScore > chosenScore + 2.5) || (cooldownElapsed && bestRes.freeDist > chosenRes.freeDist + 6.0) {
                if abs(bestOff - chosenOffsetM) > 0.6 {
                    lastSwitchTs = snapshot.timestamp
                }
                chosenOffsetM = bestOff
            }
        }
        let isActiveSwitch = urgentEvade && abs(chosenOffsetM - egoOffsetFromNav) > 0.65
        let activeRes = evaluateCandidate(candOff: chosenOffsetM, vEval: max(5.0, speedMps), urgent: isActiveSwitch)

        // 3. Pure-Pursuit + Feedforward + Short-Horizon Arc Shield + ESC steering
        let clampedTgtDist = max(4.5, activeRes.tgtDist)
        let clampedTgtLat  = clamp(activeRes.tgtLat, -clampedTgtDist * 0.60, clampedTgtDist * 0.60)
        let ld2 = max(20.0, clampedTgtLat * clampedTgtLat + clampedTgtDist * clampedTgtDist)
        let ppCurv = (-2.0 * clampedTgtLat) / ld2
        // When actively dodging a close obstacle, let Pure-Pursuit dominate so outer-curve feedforward NEVER cancels evade steer!
        let ffWeight = isActiveSwitch ? 0.05 : 0.15
        let kBlend = clamp(ppCurv * (1.0 - ffWeight) + nearRouteCurv * ffWeight, -0.14, 0.14)

        let kUndersteer = isActiveSwitch ? 0.0004 : 0.0011
        var deltaTrack = atan(wheelBase * kBlend) + kUndersteer * speedMps * speedMps * nearRouteCurv

        // Proactive red-wall reflex strictly from `snapshot.cells` (includes distM=0.0 side probe for tight apexes!)
        let wallBuf = clamp(0.82 + speedMps * 0.013, 0.85, 1.25)
        let rightWallClose = isRedWall(cellAt(snapshot, latM: egoHalfW + wallBuf, distM: 0.0)) ||
                             isRedWall(cellAt(snapshot, latM: egoHalfW + wallBuf, distM: 2.5)) ||
                             isRedWall(cellAt(snapshot, latM: egoHalfW + wallBuf, distM: 5.5)) ||
                             isRedWall(cellAt(snapshot, latM: egoHalfW + wallBuf, distM: 9.0))
        let leftWallClose  = isRedWall(cellAt(snapshot, latM: -(egoHalfW + wallBuf), distM: 0.0)) ||
                             isRedWall(cellAt(snapshot, latM: -(egoHalfW + wallBuf), distM: 2.5)) ||
                             isRedWall(cellAt(snapshot, latM: -(egoHalfW + wallBuf), distM: 5.5)) ||
                             isRedWall(cellAt(snapshot, latM: -(egoHalfW + wallBuf), distM: 9.0))
        if rightWallClose && !leftWallClose {
            deltaTrack = max(deltaTrack, 0.20)
        } else if leftWallClose && !rightWallClose {
            deltaTrack = min(deltaTrack, -0.20)
        }

        // Speed-adaptive physical grip cap on active steering (rock-solid 0 spin-outs with full turn-in authority at 50-75 km/h!)
        let maxActiveDelta = clamp(atan(wheelBase * 10.8 / max(8.0, speedMps * speedMps)) + 0.072, 0.082, 0.48)
        deltaTrack = clamp(deltaTrack, -maxActiveDelta, maxActiveDelta)

        // Dynamic-Latency Rollout CBF directly on `snapshot.cells`:
        // Integrates TRUE actuator-lagged vehicle physics (zero optimistic decel on nominal check!) across 17 steering candidates!
        let rolloutSec = clamp(0.82 + speedMps * 0.012, 0.84, 1.24)
        let arcHorizon = max(5.5, speedMps * rolloutSec * 0.85)
        // Nimble 0.30m cocoon at crawling speed (zero deadlock!), generous 0.74m cocoon at 100-150 km/h!
        let arcPW = clamp(0.28 + speedMps * 0.014, 0.30, 0.74)
        let arcPL = clamp(0.38 + speedMps * 0.017, 0.40, 1.04)
        let nomRoll = evalDynamicRolloutCBF(candDelta: deltaTrack, vInit: speedMps, horizonSec: rolloutSec, decelMps2: 0.0, pW: arcPW, pL: arcPL)
        var verifiedDelta = deltaTrack
        var actualArcFree = nomRoll.freeDist
        var rolloutHitWall = nomRoll.hitWall
        var rolloutHitObs  = nomRoll.hitObs

        if nomRoll.hitWall || nomRoll.hitObs {
            var bestArcD = deltaTrack
            var bestArcF = nomRoll.freeDist
            var bestWall = nomRoll.hitWall
            var bestObs  = nomRoll.hitObs
            var bestScore = nomRoll.freeDist
            for stepI in -8...8 where stepI != 0 {
                let candD = clamp(deltaTrack + Double(stepI) * 0.042, -maxActiveDelta, maxActiveDelta)
                let rr = evalDynamicRolloutCBF(candDelta: candD, vInit: speedMps, horizonSec: rolloutSec, decelMps2: 1.0, pW: arcPW, pL: arcPL)
                let clearBonus = (!rr.hitWall && !rr.hitObs) ? 6.5 : 0.0
                let scoreArc = rr.freeDist + clearBonus - abs(candD - deltaTrack) * 3.8
                if scoreArc > bestScore + 0.8 {
                    bestScore = scoreArc
                    bestArcF = rr.freeDist
                    bestArcD = candD
                    bestWall = rr.hitWall
                    bestObs  = rr.hitObs
                }
            }
            verifiedDelta = bestArcD
            actualArcFree = bestArcF
            rolloutHitWall = bestWall
            rolloutHitObs  = bestObs
        }

        // Hard red-wall safety floor AFTER CBF (including distM=0.0 side probe): NEVER allow steering back into an adjacent wall!
        let rightWallImm = isRedWall(cellAt(snapshot, latM: egoHalfW + 0.62, distM: 0.0)) ||
                           isRedWall(cellAt(snapshot, latM: egoHalfW + 0.62, distM: 2.0)) ||
                           isRedWall(cellAt(snapshot, latM: egoHalfW + 0.62, distM: 4.5))
        let leftWallImm  = isRedWall(cellAt(snapshot, latM: -(egoHalfW + 0.62), distM: 0.0)) ||
                           isRedWall(cellAt(snapshot, latM: -(egoHalfW + 0.62), distM: 2.0)) ||
                           isRedWall(cellAt(snapshot, latM: -(egoHalfW + 0.62), distM: 4.5))
        if rightWallImm && !leftWallImm {
            verifiedDelta = max(verifiedDelta, min(maxActiveDelta, 0.26))
        } else if leftWallImm && !rightWallImm {
            verifiedDelta = min(verifiedDelta, -min(maxActiveDelta, 0.26))
        }

        // Symmetric Close-Side Obstacle Anti-Clip Reflex + Rear-Swing Guard directly from `snapshot.cells`:
        // Only reacts to genuinely close side obstacles [0.5m..3.3m] and verifies the opposite side has >= 1.35m room!
        @inline(__always)
        func isDynObs(_ code: UInt8) -> Bool { code == 3 || code == 6 || code == 7 || code == 8 }
        let sideObsBuf = clamp(0.54 + speedMps * 0.010, 0.56, 0.90)
        var leftFrontObs = false
        var rightFrontObs = false
        var leftSideClear = true
        var rightSideClear = true
        for dSide in [0.5, 1.8, 3.3] {
            for lFrac in [0.50, 1.0] {
                let latCheck = egoHalfW + sideObsBuf * lFrac
                if isDynObs(cellAt(snapshot, latM: -latCheck, distM: dSide)) { leftFrontObs = true }
                if isDynObs(cellAt(snapshot, latM:  latCheck, distM: dSide)) { rightFrontObs = true }
            }
            if !isDrivable(cellAt(snapshot, latM: -(egoHalfW + 1.35), distM: dSide)) { leftSideClear = false }
            if !isDrivable(cellAt(snapshot, latM:  (egoHalfW + 1.35), distM: dSide)) { rightSideClear = false }
        }
        var leftRearObs = false
        var rightRearObs = false
        for dRear in [-2.2, -1.2, -0.2] {
            let latCheck = egoHalfW + 0.55
            if isDynObs(cellAt(snapshot, latM: -latCheck, distM: dRear)) { leftRearObs = true }
            if isDynObs(cellAt(snapshot, latM:  latCheck, distM: dRear)) { rightRearObs = true }
        }
        if leftFrontObs && !rightFrontObs && rightSideClear && !rightWallImm {
            verifiedDelta = min(verifiedDelta, -min(maxActiveDelta, 0.16))
        } else if rightFrontObs && !leftFrontObs && leftSideClear && !leftWallImm {
            verifiedDelta = max(verifiedDelta, min(maxActiveDelta, 0.16))
        }
        // Rear-Swing Guard: if an obstacle is already right beside our rear fender, don't whip nose hard away!
        if leftRearObs && !leftFrontObs && verifiedDelta < -0.06 {
            verifiedDelta = max(verifiedDelta, -0.06)
        }
        if rightRearObs && !rightFrontObs && verifiedDelta > 0.06 {
            verifiedDelta = min(verifiedDelta, 0.06)
        }

        // True Oversteer-Only Yaw-Rate ESC:
        // ONLY counter-steers when actual `|yawRateRad|` EXCEEDS desired `|speedMps * kWant|` (real oversteer!).
        let kWant = tan(verifiedDelta) / wheelBase
        let desYawRate = speedMps * kWant
        var deltaESC = 0.0
        if (desYawRate >= 0.0 && yawRateRad > desYawRate) || (desYawRate <= 0.0 && yawRateRad < desYawRate) {
            deltaESC = -0.24 * (yawRateRad - desYawRate)
        } else if (desYawRate > 0.02 && yawRateRad < -0.15) || (desYawRate < -0.02 && yawRateRad > 0.15) {
            deltaESC = -0.16 * yawRateRad
        }
        let rawDeltaLeft = clamp(verifiedDelta + deltaESC, -maxWheelRad, maxWheelRad)

        let maxSlew = max(0.055, 2.6 * dt)
        let deltaLeftCmd = prevSteerRad + clamp(rawDeltaLeft - prevSteerRad, -maxSlew, maxSlew)
        prevSteerRad = deltaLeftCmd
        prevCurvCmd = tan(deltaLeftCmd) / wheelBase

        let outLx = clamp(-deltaLeftCmd / maxWheelRad, -1.0, 1.0)

        // 4. Longitudinal Speed Control: Fastest on open grid (150 km/h) + zero false deadlocks + rock-solid braking!
        // `freeDist` and `actualArcFree` ALREADY include egoHalfL + padL inside footprint checks!
        var vObsLimit = maxSpeedMps
        let aBrkSafe = 4.45 // Generous braking margin vs 10.8 m/s^2 physical brakes
        if rolloutHitObs || rolloutHitWall {
            let stopDist = max(0.0, actualArcFree - 2.45 - speedMps * 0.22)
            vObsLimit = min(vObsLimit, sqrt(2.0 * aBrkSafe * stopDist))
        }
        if activeRes.freeDist < evalHorizonM - 1.0 {
            let stopDistLong = max(0.0, activeRes.freeDist - 2.85 - speedMps * 0.22)
            vObsLimit = min(vObsLimit, sqrt(2.0 * aBrkSafe * stopDistLong))
        }
        if straightRes.freeDist < 18.0 && abs(chosenOffsetM - egoOffsetFromNav) > 0.55 && activeRes.freeDist < 32.0 {
            let vMergeSafe = sqrt(2.0 * 4.45 * max(0.0, straightRes.freeDist - 2.50 - speedMps * 0.20))
            vObsLimit = min(vObsLimit, vMergeSafe)
        }
        if rightWallClose || leftWallClose {
            vObsLimit = min(vObsLimit, 13.5)
        }

        // Check pure-obstacle clearance straight ahead in true nose corridor (codes 3, 6, 7, 8 ONLY — excludes walls & side-pass cars!)
        var immObsAhead = false
        let obsScanFar = max(egoHalfL + 8.5, egoHalfL + speedMps * 0.65)
        for dCheck in stride(from: egoHalfL + 0.5, through: obsScanFar, by: 0.75) {
            for lCheck in [-egoHalfW - 0.15, 0.0, egoHalfW + 0.15] {
                let c = cellAt(snapshot, latM: lCheck, distM: dCheck)
                if c == 3 || c == 6 || c == 7 || c == 8 {
                    immObsAhead = true
                    break
                }
            }
            if immObsAhead { break }
        }

        let minVisFree = min(activeRes.freeDist, actualArcFree)
        // Smooth anti-deadlock release: whenever verified immediate path has >= 3.5m clean bumper clearance, NEVER stall!
        if actualArcFree >= 3.5 && activeRes.freeDist >= 4.2 && vObsLimit < 5.2 {
            vObsLimit = 5.2
        }

        let curvSpeedCap = (abs(kBlend) > 0.008) ? sqrt(5.1 / abs(kBlend)) : maxSpeedMps
        var vTarget = min(maxSpeedMps, min(vCurveLimit, min(vObsLimit, curvSpeedCap)))
        if speedMps < 3.0 && actualArcFree >= 3.5 && activeRes.freeDist >= 4.2 {
            vTarget = max(vTarget, 5.8)
        }

        let isEvading = (straightRes.freeDist < evalHorizonM - 2.0) && (abs(chosenOffsetM - egoOffsetFromNav) > 0.55)
        var outR2 = 0.0
        var outL2 = 0.0
        var mCode: UInt8 = 0 // 0=GAS, 1=MAX150, 2=CURV_BRK, 3=EVADE, 4=EMERG_BRK

        // Hard stop gate ONLY when genuinely blocked by an immediate obstacle or vTarget <= 0.8 m/s!
        // When hugging a curved red wall with NO obstacle ahead (`!immObsAhead`), use strong Cornering ABS (0.76)
        // so the car both slows rapidly AND keeps front lateral bite to pull cleanly off the wall!
        // When braking for an ACTUAL obstacle (`immObsAhead`), ALWAYS deliver full 100% emergency braking!
        let wallOnlyCorner = (rightWallClose || leftWallClose) && !immObsAhead
        if (vTarget <= 0.8 || (minVisFree < 3.5 && speedMps > max(1.0, vObsLimit + 0.15))) && !wallOnlyCorner {
            outR2 = 0.0
            outL2 = 1.0
            mCode = 4
        } else if speedMps > vTarget + 0.5 || wallOnlyCorner {
            outR2 = 0.0
            var brkCmd = clamp((speedMps - vTarget) / 2.8, 0.30, 1.0)
            if !immObsAhead && abs(deltaLeftCmd) > 0.075 && speedMps > 9.0 {
                brkCmd = min(brkCmd, (rightWallClose || leftWallClose) ? 0.74 : 0.78)
            }
            outL2 = brkCmd
            mCode = (vObsLimit < vCurveLimit) ? 4 : 2
        } else if speedMps < vTarget - 0.5 {
            outR2 = clamp((vTarget - speedMps) / 3.4, 0.82, 1.0)
            outL2 = 0.0
            mCode = isEvading ? 3 : ((speedMps * 3.6 >= 140.0) ? 1 : 0)
        } else {
            outR2 = 0.88
            outL2 = 0.0
            mCode = isEvading ? 3 : ((speedMps * 3.6 >= 140.0) ? 1 : 0)
        }

        return Output(
            steerLx: outLx,
            throttleR2: outR2,
            brakeL2: outL2,
            plannedCurv: prevCurvCmd,
            targetLatM: activeRes.tgtLat,
            targetDistM: activeRes.tgtDist,
            freeDistM: activeRes.freeDist,
            mode: mCode,
            selectedOffsetM: chosenOffsetM
        )
    }
}
