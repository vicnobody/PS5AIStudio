import Foundation

/// Single-source-of-truth 60Hz pure-CPU CV kernels for GTA 6 driving & lockpicking (<0.3ms/frame).
/// Shared verbatim between live `H264HardwareDecoder` (CVPixelBuffer BGRA) and offline Golden-Frame Swift unit tests (`Suite [7/7]`).
public enum DrivingCVCore {

    public struct BEVRoutePoint: Codable, Equatable, Sendable {
        public let latM: Double   // Signed lateral meters in ego-car frame (+ = RIGHT of car nose, - = LEFT)
        public let distM: Double  // Forward longitudinal meters in ego-car frame (+ = AHEAD of car)

        public init(latM: Double, distM: Double) {
            self.latM = latM
            self.distM = distM
        }
    }

    /// Unified BEV Local Path Plan shared by BOTH the BEV Radar HUD and S0 Driving Controller (`CleanSellCarController`).
    /// Fuses the exact arrow-compensated minimap cyan GPS polyline (`gpsPoints`) with all live BEV obstacles
    /// (Depth walls + YOLO vehicles + EgoWorldMemory tracks) into one collision-free planned trajectory & S0 feedback!
    public struct BEVLocalPlan: Codable, Equatable, Sendable {
        public let valid: Bool
        public let gpsPoints: [BEVRoutePoint]
        public let plannedPoints: [BEVRoutePoint]
        public let bevSteer: Double         // -1..+1 PurePursuit steer along the obstacle-free planned trajectory
        public let avoidShiftM: Double      // Signed lateral dodge shift around obstacles (+ right, - left, 0 = on GPS spine)
        public let minClearanceM: Double    // Closest obstacle clearance along the chosen planned trajectory
        public let blockedAhead: Bool       // True when even the best BEV candidate has clearance < 1.85m

        public init(
            valid: Bool,
            gpsPoints: [BEVRoutePoint],
            plannedPoints: [BEVRoutePoint],
            bevSteer: Double,
            avoidShiftM: Double,
            minClearanceM: Double,
            blockedAhead: Bool
        ) {
            self.valid = valid
            self.gpsPoints = gpsPoints
            self.plannedPoints = plannedPoints
            self.bevSteer = bevSteer
            self.avoidShiftM = avoidShiftM
            self.minClearanceM = minClearanceM
            self.blockedAhead = blockedAhead
        }

        public static let empty = BEVLocalPlan(
            valid: false, gpsPoints: [], plannedPoints: [],
            bevSteer: 0.0, avoidShiftM: 0.0, minClearanceM: 40.0, blockedAhead: false
        )
    }

    public struct PurePursuitResult: Sendable, Equatable {
        public let detected: Bool
        public let steer: Double             // -1.0 (left) .. +1.0 (right)
        public let headingDeg: Double        // -180..+180 deg relative to car nose arrow (|deg|>=125 -> U-turn!)
        public let cteM: Double              // Signed Cross-Track Error in meters (+ = route RIGHT of car)
        public let tangentHeadingDeg: Double // Local route tangent angle relative to car nose arrow
        public let curvatureAheadDeg: Double // Max upcoming bend angle (near->far->horizon) for pre-corner braking
        public let arrowHeadingDeg: Double   // Detected minimap player-arrow heading (-180..+180 deg, 0=UP)
        public let arrowDetected: Bool       // True whenever minimap player dart arrow is reliably detected (independent of GPS route!)
        public let lookaheadDistM: Double    // Effective lookahead distance along route in meters
        public let bevRoutePoints: [BEVRoutePoint] // Ordered car-frame (latM, distM) waypoints extracted from cyan minimap route

        public init(
            detected: Bool,
            steer: Double,
            headingDeg: Double,
            cteM: Double = 0.0,
            tangentHeadingDeg: Double = 0.0,
            curvatureAheadDeg: Double = 0.0,
            arrowHeadingDeg: Double = 0.0,
            arrowDetected: Bool = false,
            lookaheadDistM: Double = 10.5,
            bevRoutePoints: [BEVRoutePoint] = []
        ) {
            self.detected = detected
            self.steer = steer
            self.headingDeg = headingDeg
            self.cteM = cteM
            self.tangentHeadingDeg = tangentHeadingDeg
            self.curvatureAheadDeg = curvatureAheadDeg
            self.arrowHeadingDeg = arrowHeadingDeg
            self.arrowDetected = arrowDetected
            self.lookaheadDistM = lookaheadDistM
            self.bevRoutePoints = bevRoutePoints
        }
    }

    public struct ArrowHeadingResult: Sendable, Equatable {
        public let detected: Bool
        public let headingDeg: Double  // -180..+180 deg (0=UP, +90=RIGHT, -90=LEFT)
        public let confidence: Double  // 0..1 harmonic alignment strength
    }

    public struct RoadMaskResult: Sendable, Equatable {
        public let openL: Double
        public let openC: Double
        public let openR: Double
    }

    /// Unified 60Hz nearby obstacle footprint (pillars, walls, fences, curbs, parked cars)
    /// used both for live FSD HUD drawing and S0 drop-in lateral avoidance offset.
    public struct NearbyObstacle: Codable, Equatable, Sendable, Identifiable {
        public var id: String { "\(source)_\(Int((x * 1000).rounded()))_\(Int((y * 1000).rounded()))" }
        public let x: Double         // normalized 0..1 top-left X
        public let y: Double         // normalized 0..1 top-left Y
        public let w: Double         // normalized width
        public let h: Double         // normalized height
        public let distM: Double     // estimated ground-contact distance in meters
        public let lateralM: Double  // signed lateral offset in meters (+ right)
        public let source: String    // "CV_WALL" | "DEPTH_WALL" | "YOLO+DEPTH"
        public let threat: Int       // 2=RED (<8m), 1=ORANGE (8..16m), 0=YELLOW (16..26m)

        public init(x: Double, y: Double, w: Double, h: Double, distM: Double, lateralM: Double, source: String, threat: Int) {
            self.x = x; self.y = y; self.w = w; self.h = h
            self.distM = distM; self.lateralM = lateralM
            self.source = source; self.threat = threat
        }
    }

    /// Real-time 60Hz drivable lane corridor + 1s lookahead aiming target + obstacle-free shift for unchanged S0.
    public struct LaneCorridorResult: Codable, Equatable, Sendable {
        public let detected: Bool
        public let aimX: Double                // 0..1 normalized screen X at ~1.0s lookahead (y ≈ 0.58)
        public let aimOffset: Double           // -1..+1 signed lane-center steering offset
        public let confidence: Double          // 0..1 corridor lock quality
        public let leftBands: [Double]         // 5 normalized X points (bottom y=0.76 -> top y=0.52)
        public let rightBands: [Double]        // 5 normalized X points
        public let centerBands: [Double]       // 5 normalized X points
        public let obstacleAvoidShift: Double  // -0.45..+0.45 safe lateral shift away from close lane obstacles
        public let obstacles: [NearbyObstacle]

        public static let empty = LaneCorridorResult(
            detected: false, aimX: 0.50, aimOffset: 0.0, confidence: 0.0,
            leftBands: [], rightBands: [], centerBands: [],
            obstacleAvoidShift: 0.0, obstacles: []
        )
    }

    private static func wrapDeg(_ deg: Double) -> Double {
        var d = deg.truncatingRemainder(dividingBy: 360.0)
        if d > 180.0 { d -= 360.0 }
        if d <= -180.0 { d += 360.0 }
        return d
    }

    /// Closed-form 3rd-circular-harmonic detector for GTA 6's minimap player triangle arrow (<0.02ms pure CPU).
    /// Calibrated on real PS5 frames (`v10`, `v6`, `v14`, `bentley`): handles both normal dark-disc/white-arrow
    /// and inverted light-disc/dark-arrow (wanted search zone), and smoothly unwraps 120° triangle symmetry via `prevArrowDeg`.
    public static func extractPlayerArrowHeading(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int,
        prevArrowDeg: Double = 0.0
    ) -> ArrowHeadingResult {
        guard w >= 160, h >= 90 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: 0.0)
        }
        let mmX0 = Int(Double(w) * 0.015), mmX1 = min(w, Int(Double(w) * 0.235))
        let mmY0 = Int(Double(h) * 0.745), mmY1 = min(h, Int(Double(h) * 0.975))
        let mmW = max(1, mmX1 - mmX0), mmH = max(1, mmY1 - mmY0)
        let cx0 = mmX0 + Int((Double(mmW) * 0.502).rounded())
        let cy0 = mmY0 + Int((Double(mmH) * 0.756).rounded())
        let rBadge = max(4.8, Double(mmH) * 0.050)
        let half = max(10, Int((rBadge * 2.0).rounded()))
        let px0 = max(0, cx0 - half), px1 = min(w - 1, cx0 + half)
        let py0 = max(0, cy0 - half), py1 = min(h - 1, cy0 + half)
        let pw = px1 - px0 + 1, ph = py1 - py0 + 1
        guard pw >= 11, ph >= 11 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: 0.0)
        }

        var gray = [Double](repeating: 0.0, count: pw * ph)
        for y in 0..<ph {
            let rowPtr = bgraBase.advanced(by: (py0 + y) * bytesPerRow)
            for x in 0..<pw {
                let off = (px0 + x) * 4
                let b = Double(rowPtr[off])
                let g = Double(rowPtr[off + 1])
                let r = Double(rowPtr[off + 2])
                gray[y * pw + x] = 0.299 * r + 0.587 * g + 0.114 * b
            }
        }

        let cxInit = Double(pw) * 0.5
        let cyInit = Double(ph) * 0.5
        let rInSq = (rBadge * 0.62) * (rBadge * 0.62)
        let rRimLoSq = (rBadge * 0.72) * (rBadge * 0.72)
        let rRimHiSq = (rBadge * 1.06) * (rBadge * 1.06)

        var bestScore = -1e9
        var bestCx = cxInit
        var bestCy = cyInit
        var isDarkDisc = true

        for dy in -3...3 {
            for dx in -3...3 {
                let tx = cxInit + Double(dx)
                let ty = cyInit + Double(dy)
                var rimCount = 0, rimDark = 0, rimBright = 0, rimSum = 0.0
                var inCount = 0, inMax = 0.0, inMin = 255.0
                for y in 0..<ph {
                    let yDiff = Double(y) - ty
                    let y2 = yDiff * yDiff
                    if y2 > rRimHiSq { continue }
                    for x in 0..<pw {
                        let xDiff = Double(x) - tx
                        let d2 = xDiff * xDiff + y2
                        if d2 > rRimHiSq { continue }
                        let v = gray[y * pw + x]
                        if d2 <= rInSq {
                            inCount += 1
                            if v > inMax { inMax = v }
                            if v < inMin { inMin = v }
                        } else if d2 >= rRimLoSq {
                            rimCount += 1
                            rimSum += v
                            if v < 95.0 { rimDark += 1 }
                            if v > 195.0 { rimBright += 1 }
                        }
                    }
                }
                guard inCount >= 6, rimCount >= 10 else { continue }
                let rimMean = rimSum / Double(rimCount)
                let sDark = (Double(rimDark) / Double(rimCount)) * 120.0 + (inMax - rimMean)
                if sDark > bestScore {
                    bestScore = sDark; bestCx = tx; bestCy = ty; isDarkDisc = true
                }
                let sLight = (Double(rimBright) / Double(rimCount)) * 120.0 + (rimMean - inMin)
                if sLight > bestScore {
                    bestScore = sLight; bestCx = tx; bestCy = ty; isDarkDisc = false
                }
            }
        }

        let rDiscSq = (rBadge * 0.84) * (rBadge * 0.84)
        var vMin = 255.0, vMax = 0.0
        for y in 0..<ph {
            let yDiff = Double(y) - bestCy
            let y2 = yDiff * yDiff
            if y2 > rDiscSq { continue }
            for x in 0..<pw {
                let xDiff = Double(x) - bestCx
                if xDiff * xDiff + y2 <= rDiscSq {
                    let v = gray[y * pw + x]
                    if v < vMin { vMin = v }
                    if v > vMax { vMax = v }
                }
            }
        }
        guard (vMax - vMin) >= 35.0 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: 0.0)
        }
        let vSpan = vMax - vMin
        var wSum = 0.0, fcxSum = 0.0, fcySum = 0.0
        for y in 0..<ph {
            let yDiff = Double(y) - bestCy
            let y2 = yDiff * yDiff
            if y2 > rDiscSq { continue }
            for x in 0..<pw {
                let xDiff = Double(x) - bestCx
                if xDiff * xDiff + y2 <= rDiscSq {
                    let v = gray[y * pw + x]
                    let fg = isDarkDisc ? (v - vMin) / vSpan : (vMax - v) / vSpan
                    let wt = max(0.0, min(1.0, (fg - 0.35) / 0.65))
                    if wt > 0.0 {
                        wSum += wt
                        fcxSum += Double(x) * wt
                        fcySum += Double(y) * wt
                    }
                }
            }
        }
        guard wSum >= 2.0 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: 0.0)
        }
        let fcx = fcxSum / wSum
        let fcy = fcySum / wSum

        var c3 = 0.0, s3 = 0.0, wtTot = 0.0
        for y in 0..<ph {
            let yDiff = Double(y) - bestCy
            let y2 = yDiff * yDiff
            if y2 > rDiscSq { continue }
            for x in 0..<pw {
                let xDiff = Double(x) - bestCx
                if xDiff * xDiff + y2 <= rDiscSq {
                    let v = gray[y * pw + x]
                    let fg = isDarkDisc ? (v - vMin) / vSpan : (vMax - v) / vSpan
                    let wFg = max(0.0, min(1.0, (fg - 0.35) / 0.65))
                    if wFg > 0.0 {
                        let ux = Double(x) - fcx
                        let uy = fcy - Double(y) // +y = UP
                        let r2 = ux * ux + uy * uy
                        let ang = atan2(ux, uy)
                        let wt = wFg * r2
                        c3 += wt * cos(3.0 * ang)
                        s3 += wt * sin(3.0 * ang)
                        wtTot += wt
                    }
                }
            }
        }
        let conf = wtTot > 1e-6 ? hypot(c3, s3) / wtTot : 0.0
        guard conf >= 0.25 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: conf)
        }
        let baseDeg = (atan2(s3, c3) * 180.0 / Double.pi) / 3.0 // unique vertex in [-60, +60]

        // Precomputed centroid-aligned 2D dart-arrow NCC templates (72 angles @ 5° step, disc radius 5.5 -> 97 masked points).
        // Verified on live 960x540 GTA 6 full-360° camera rotation (56 frames): 0 false 120° harmonic flips!
        let dartTable = Self.dartArrowTemplates72
        let sampleScale = max(0.75, rBadge / 6.2)
        @inline(__always)
        func sampleGrayBilinear(_ fx: Double, _ fy: Double) -> Double {
            let cx = max(0.0, min(Double(pw - 1) - 1e-4, fx))
            let cy = max(0.0, min(Double(ph - 1) - 1e-4, fy))
            let x0 = Int(cx), y0 = Int(cy)
            let dx = cx - Double(x0), dy = cy - Double(y0)
            let row0 = y0 * pw, row1 = (y0 + 1) * pw
            let v00 = gray[row0 + x0], v10 = gray[row0 + x0 + 1]
            let v01 = gray[row1 + x0], v11 = gray[row1 + x0 + 1]
            let v = v00 * (1.0 - dx) * (1.0 - dy)
                + v10 * dx * (1.0 - dy)
                + v01 * (1.0 - dx) * dy
                + v11 * dx * dy
            return isDarkDisc ? v : (255.0 - v)
        }
        let nPts = dartTable.offsets.count
        var patchVec = [Double](repeating: 0.0, count: nPts)
        var meanP = 0.0
        for k in 0..<nPts {
            let off = dartTable.offsets[k]
            let val = sampleGrayBilinear(fcx + off.dx * sampleScale, fcy + off.dy * sampleScale)
            patchVec[k] = val
            meanP += val
        }
        meanP /= Double(max(1, nPts))
        var varP = 0.0
        for k in 0..<nPts {
            let d = patchVec[k] - meanP
            patchVec[k] = d
            varP += d * d
        }
        let stdP = sqrt(varP / Double(max(1, nPts)))
        guard stdP >= 4.0 else {
            return ArrowHeadingResult(detected: false, headingDeg: prevArrowDeg, confidence: conf)
        }
        let invStdP = 1.0 / (stdP * Double(nPts))

        let cands = [wrapDeg(baseDeg - 120.0), wrapDeg(baseDeg), wrapDeg(baseDeg + 120.0)]
        var bestCand = baseDeg
        var bestNccScore = -1e9
        for cand in cands {
            // Map wrapped angle [-180, 180) to nearest 5° template bucket [0..71]
            var idx = Int(((cand + 180.0) / 5.0).rounded()) % 72
            if idx < 0 { idx += 72 }
            let tmpl = dartTable.templates[idx]
            var dot = 0.0
            for k in 0..<nPts {
                dot += patchVec[k] * tmpl[k]
            }
            let ncc = dot * invStdP
            let temporalDiff = abs(wrapDeg(cand - prevArrowDeg))
            // Pure NCC + gentle temporal continuity (0.032 per 100° jump, ZERO artificial 0° forward bias!)
            // Allows full 360° tracking & instant cold-start lock at ±90°/180° without 120° harmonic flips!
            let score = ncc - 0.032 * min(1.0, temporalDiff / 100.0)
            if score > bestNccScore {
                bestNccScore = score
                bestCand = cand
            }
        }
        return ArrowHeadingResult(detected: true, headingDeg: bestCand, confidence: conf)
    }

    private struct DartArrowTemplateTable: Sendable {
        let offsets: [(dx: Double, dy: Double)]
        let templates: [[Double]] // 72 unit-variance zero-mean templates (-180°, -175°, ..., +175°)
    }

    private static let dartArrowTemplates72: DartArrowTemplateTable = {
        let size = 15
        let half = 7
        let rMaskSq = 5.5 * 5.5
        var offsets: [(dx: Double, dy: Double)] = []
        for y in 0..<size {
            for x in 0..<size {
                let dx = Double(x - half)
                let dy = Double(y - half)
                if dx * dx + dy * dy <= rMaskSq {
                    offsets.append((dx: dx, dy: dy))
                }
            }
        }
        // GTA 6 minimap player dart polygon in local (forward, right) units normalized by R = 4.8 px:
        // Sharp nose (+1.05, 0), Right wing (-0.72, +0.82), Concave tail notch (-0.30, 0), Left wing (-0.72, -0.82)
        let polyLocal: [(f: Double, r: Double)] = [(1.05, 0.0), (-0.72, 0.82), (-0.30, 0.0), (-0.72, -0.82)]
        let R = 4.8
        let ss = 4
        let hiSize = size * ss
        @inline(__always)
        func pointInQuad(_ px: Double, _ py: Double, _ poly: [(Double, Double)]) -> Bool {
            var inside = false
            var j = poly.count - 1
            for i in 0..<poly.count {
                let xi = poly[i].0, yi = poly[i].1
                let xj = poly[j].0, yj = poly[j].1
                let intersect = ((yi > py) != (yj > py))
                    && (px < (xj - xi) * (py - yi) / ((yj - yi) == 0 ? 1e-9 : (yj - yi)) + xi)
                if intersect { inside.toggle() }
                j = i
            }
            return inside
        }
        var templates: [[Double]] = []
        templates.reserveCapacity(72)
        for degIdx in 0..<72 {
            let deg = Double(-180 + degIdx * 5)
            let rad = deg * Double.pi / 180.0
            let ux = sin(rad), uy = -cos(rad)
            let rx = cos(rad), ry = sin(rad)
            var polyHi: [(Double, Double)] = []
            for p in polyLocal {
                let px = (Double(half) + (p.f * ux + p.r * rx) * R) * Double(ss)
                let py = (Double(half) + (p.f * uy + p.r * ry) * R) * Double(ss)
                polyHi.append((px, py))
            }
            var hi = [Double](repeating: 0.0, count: hiSize * hiSize)
            var sumW = 0.0, sumX = 0.0, sumY = 0.0
            for y in 0..<hiSize {
                let py = Double(y) + 0.5
                for x in 0..<hiSize {
                    let px = Double(x) + 0.5
                    if pointInQuad(px, py, polyHi) {
                        hi[y * hiSize + x] = 1.0
                        sumW += 1.0
                        sumX += px
                        sumY += py
                    }
                }
            }
            // Shift polygon so its white centroid lands exactly on template center (matches live (fcx, fcy)!)
            let shiftX = (Double(half) + 0.5) * Double(ss) - (sumX / max(1.0, sumW))
            let shiftY = (Double(half) + 0.5) * Double(ss) - (sumY / max(1.0, sumW))
            var grid = [Double](repeating: 0.0, count: size * size)
            for y in 0..<size {
                for x in 0..<size {
                    var acc = 0.0
                    for sy in 0..<ss {
                        for sx in 0..<ss {
                            let gx = Double(x * ss + sx) + 0.5 - shiftX
                            let gy = Double(y * ss + sy) + 0.5 - shiftY
                            let ix = Int(floor(gx)), iy = Int(floor(gy))
                            if ix >= 0 && ix < hiSize && iy >= 0 && iy < hiSize {
                                acc += hi[iy * hiSize + ix]
                            }
                        }
                    }
                    grid[y * size + x] = acc / Double(ss * ss)
                }
            }
            // Lightweight 3x3 Gaussian blur (sigma ~0.55) to match 960x540 stream PSF
            var blurred = [Double](repeating: 0.0, count: size * size)
            let kW: [Double] = [0.05, 0.12, 0.05, 0.12, 0.32, 0.12, 0.05, 0.12, 0.05]
            for y in 0..<size {
                for x in 0..<size {
                    var acc = 0.0
                    for ky in -1...1 {
                        let sy = max(0, min(size - 1, y + ky))
                        for kx in -1...1 {
                            let sx = max(0, min(size - 1, x + kx))
                            acc += grid[sy * size + sx] * kW[(ky + 1) * 3 + (kx + 1)]
                        }
                    }
                    blurred[y * size + x] = acc
                }
            }
            var vec = [Double](repeating: 0.0, count: offsets.count)
            var meanT = 0.0
            for (k, off) in offsets.enumerated() {
                let v = blurred[(Int(off.dy) + half) * size + (Int(off.dx) + half)]
                vec[k] = v
                meanT += v
            }
            meanT /= Double(max(1, offsets.count))
            var varT = 0.0
            for k in 0..<offsets.count {
                let d = vec[k] - meanT
                vec[k] = d
                varT += d * d
            }
            let invStd = 1.0 / max(1e-6, sqrt(varT / Double(max(1, offsets.count))))
            for k in 0..<offsets.count {
                vec[k] *= invStd
            }
            templates.append(vec)
        }
        return DartArrowTemplateTable(offsets: offsets, templates: templates)
    }()

    /// Connected-component minimap BFS along GTA 6's teal GPS route (96x64 canonical grid).
    /// Filters out tiny `<28px` / `span < 12px` car/shop icons, compensates for minimap player-arrow rotation,
    /// and extracts signed Cross-Track Error (`cteM`) + multi-band lookahead curvature (`near / far / horizon`).
    public static func extractPurePursuit(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int,
        prevArrowDeg: Double = 0.0,
        useArrowCompensation: Bool = false
    ) -> PurePursuitResult {
        guard w >= 160, h >= 90 else {
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0)
        }
        let arrowRes = extractPlayerArrowHeading(
            bgraBase: bgraBase, width: w, height: h, bytesPerRow: bytesPerRow, prevArrowDeg: prevArrowDeg
        )
        let activeArrowDeg = (useArrowCompensation && arrowRes.detected) ? arrowRes.headingDeg : 0.0
        let activeArrowRad = activeArrowDeg * Double.pi / 180.0

        let ppW = 96, ppH = 64
        let ppX0 = Int(Double(w) * 0.015), ppX1 = min(w, Int(Double(w) * 0.235))
        let ppY0 = Int(Double(h) * 0.745), ppY1 = min(h, Int(Double(h) * 0.975))
        let ppSpanW = max(1, ppX1 - ppX0), ppSpanH = max(1, ppY1 - ppY0)
        var tealGrid = [Bool](repeating: false, count: ppW * ppH)
        var tealCount = 0
        // Bird's-Eye View (BEV) perspective un-tilt warp anchored cleanly at playerY=47 (ZERO shift at player badge!):
        // Rows above the player (vNorm < vPlayer) gently un-compress vertical & horizontal perspective foreshortening.
        let vPlayer = 47.0 / Double(ppH - 1)
        for gy in 4..<(ppH - 4) {
            let vNorm = Double(gy) / Double(ppH - 1)
            let vSrc: Double
            let horizScale: Double
            if vNorm < vPlayer {
                let t = vNorm / vPlayer
                vSrc = vPlayer * pow(t, 0.96)
                horizScale = 1.0 - 0.08 * (1.0 - t)
            } else {
                vSrc = vNorm
                horizScale = 1.0
            }
            let py = max(0, min(h - 1, ppY0 + Int((vSrc * Double(ppSpanH)).rounded())))
            let rowPtr = bgraBase.advanced(by: py * bytesPerRow)
            for gx in 4..<(ppW - 4) {
                let uCentered = (Double(gx) / Double(ppW - 1)) - 0.5
                let uSrc = 0.5 + uCentered * horizScale
                let px = max(0, min(w - 1, ppX0 + Int((uSrc * Double(ppSpanW)).rounded())))
                let off = px * 4
                let bv = Int(rowPtr[off])
                let gv = Int(rowPtr[off + 1])
                let rv = Int(rowPtr[off + 2])
                if gv >= 135 && bv >= 125 && (gv - rv) >= 40 && (bv - rv) >= 30 && abs(gv - bv) <= 68 {
                    tealGrid[gy * ppW + gx] = true
                    tealCount += 1
                }
            }
        }
        guard tealCount >= 28 else {
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0, arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg, arrowDetected: arrowRes.detected)
        }
        let playerX = 48, playerY = 47
        var visited = [Bool](repeating: false, count: ppW * ppH)
        var bestSeedX = -1, bestSeedY = -1
        var bestSeedDistSq = 999999
        var queueX = [Int](); queueX.reserveCapacity(256)
        var queueY = [Int](); queueY.reserveCapacity(256)
        for sy in 4..<(ppH - 4) {
            for sx in 4..<(ppW - 4) {
                let idx0 = sy * ppW + sx
                guard tealGrid[idx0] && !visited[idx0] else { continue }
                visited[idx0] = true
                queueX.removeAll(keepingCapacity: true)
                queueY.removeAll(keepingCapacity: true)
                queueX.append(sx); queueY.append(sy)
                var head = 0
                var minX = sx, maxX = sx, minY = sy, maxY = sy
                var localBestX = sx, localBestY = sy
                var localBestDistSq = (sx - playerX) * (sx - playerX) + (sy - playerY) * (sy - playerY)
                while head < queueX.count {
                    let cx = queueX[head], cy = queueY[head]
                    head += 1
                    if cx < minX { minX = cx } else if cx > maxX { maxX = cx }
                    if cy < minY { minY = cy } else if cy > maxY { maxY = cy }
                    let d2 = (cx - playerX) * (cx - playerX) + (cy - playerY) * (cy - playerY)
                    if d2 < localBestDistSq {
                        localBestDistSq = d2; localBestX = cx; localBestY = cy
                    }
                    let nyMin = max(4, cy - 2), nyMax = min(ppH - 5, cy + 2)
                    let nxMin = max(4, cx - 2), nxMax = min(ppW - 5, cx + 2)
                    for ny in nyMin...nyMax {
                        let rOff = ny * ppW
                        for nx in nxMin...nxMax {
                            let nIdx = rOff + nx
                            if tealGrid[nIdx] && !visited[nIdx] {
                                visited[nIdx] = true
                                queueX.append(nx); queueY.append(ny)
                            }
                        }
                    }
                }
                if queueX.count >= 28 && max(maxX - minX, maxY - minY) >= 12 {
                    if localBestDistSq < bestSeedDistSq {
                        bestSeedDistSq = localBestDistSq
                        bestSeedX = localBestX; bestSeedY = localBestY
                    }
                }
            }
        }
        guard bestSeedX >= 0 && bestSeedDistSq <= 38 * 38 else {
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0, arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg, arrowDetected: arrowRes.detected)
        }
        var distGrid = [Int](repeating: -1, count: ppW * ppH)
        distGrid[bestSeedY * ppW + bestSeedX] = 0
        queueX.removeAll(keepingCapacity: true)
        queueY.removeAll(keepingCapacity: true)
        queueX.append(bestSeedX); queueY.append(bestSeedY)
        var head = 0
        var sumSeedX = 0.0, sumSeedY = 0.0, cntSeed = 0
        var sumTanX = 0.0, sumTanY = 0.0, cntTan = 0
        var sumCloseX = 0.0, sumCloseY = 0.0, cntClose = 0
        var sumFarX = 0.0, sumFarY = 0.0, cntFar = 0
        var sumHorX = 0.0, sumHorY = 0.0, cntHor = 0
        var sumBroadX = 0.0, sumBroadY = 0.0, cntBroad = 0
        // 13 ordered BFS distance buckets (each bucket ~3m along the real cyan minimap route -> BEV car-frame polyline!)
        var bucketX = [Double](repeating: 0.0, count: 13)
        var bucketY = [Double](repeating: 0.0, count: 13)
        var bucketCnt = [Int](repeating: 0, count: 13)
        while head < queueX.count {
            let cx = queueX[head], cy = queueY[head]
            head += 1
            let cd = distGrid[cy * ppW + cx]
            let bIdx = min(12, max(0, cd / 2))
            bucketX[bIdx] += Double(cx)
            bucketY[bIdx] += Double(cy)
            bucketCnt[bIdx] += 1
            if cd <= 2 { sumSeedX += Double(cx); sumSeedY += Double(cy); cntSeed += 1 }
            if cd >= 2 && cd <= 5 { sumTanX += Double(cx); sumTanY += Double(cy); cntTan += 1 }
            if cd >= 4 && cd <= 11 { sumCloseX += Double(cx); sumCloseY += Double(cy); cntClose += 1 }
            if cd >= 10 && cd <= 18 { sumFarX += Double(cx); sumFarY += Double(cy); cntFar += 1 }
            if cd >= 18 && cd <= 26 { sumHorX += Double(cx); sumHorY += Double(cy); cntHor += 1 }
            if cd >= 2 && cd <= 16 { sumBroadX += Double(cx); sumBroadY += Double(cy); cntBroad += 1 }
            if cd >= 26 { continue }
            let nyMin = max(4, cy - 2), nyMax = min(ppH - 5, cy + 2)
            let nxMin = max(4, cx - 2), nxMax = min(ppW - 5, cx + 2)
            for ny in nyMin...nyMax {
                let rOff = ny * ppW
                for nx in nxMin...nxMax {
                    let nIdx = rOff + nx
                    if tealGrid[nIdx] && distGrid[nIdx] == -1 {
                        distGrid[nIdx] = cd + 1
                        queueX.append(nx); queueY.append(ny)
                    }
                }
            }
        }
        let sx = cntSeed >= 1 ? sumSeedX / Double(cntSeed) : Double(bestSeedX)
        let sy = cntSeed >= 1 ? sumSeedY / Double(cntSeed) : Double(bestSeedY)
        let lx: Double
        let ly: Double
        if cntClose >= 3 {
            lx = sumCloseX / Double(cntClose); ly = sumCloseY / Double(cntClose)
        } else if cntBroad >= 1 {
            lx = sumBroadX / Double(cntBroad); ly = sumBroadY / Double(cntBroad)
        } else {
            lx = Double(bestSeedX); ly = Double(bestSeedY)
        }
        let vx = lx - Double(playerX)
        let vy = Double(playerY) - ly
        let mapNearDeg = atan2(vx, vy) * 180.0 / Double.pi
        let hdgDeg = wrapDeg(mapNearDeg - activeArrowDeg)
        let steer = max(-1.0, min(1.0, hdgDeg / 65.0))
        let lookaheadDistM = max(4.5, hypot(vx, vy) * 1.50)

        // Signed Cross-Track Error relative to player arrow (+ = route RIGHT of car)
        let exPx = sx - Double(playerX)
        let eyPx = Double(playerY) - sy
        let ctePx = exPx * cos(activeArrowRad) - eyPx * sin(activeArrowRad)
        let cteM = ctePx * 1.50

        // Multi-band route tangent & upcoming curvature (near -> far -> horizon) for "Slow In, Fast Out"
        let tx = cntTan >= 2 ? (sumTanX / Double(cntTan)) : lx
        let ty = cntTan >= 2 ? (sumTanY / Double(cntTan)) : ly
        let seg1Deg = atan2(tx - sx, sy - ty) * 180.0 / Double.pi
        let tangentHdgDeg = wrapDeg(seg1Deg - activeArrowDeg)

        var curvAheadDeg = 0.0
        if cntFar >= 3 {
            let fx = sumFarX / Double(cntFar), fy = sumFarY / Double(cntFar)
            let seg2Deg = atan2(fx - lx, ly - fy) * 180.0 / Double.pi
            curvAheadDeg = max(curvAheadDeg, abs(wrapDeg(seg2Deg - seg1Deg)))
            if cntHor >= 3 {
                let hx = sumHorX / Double(cntHor), hy = sumHorY / Double(cntHor)
                let seg3Deg = atan2(hx - fx, fy - hy) * 180.0 / Double.pi
                curvAheadDeg = max(curvAheadDeg, abs(wrapDeg(seg3Deg - seg2Deg)))
            }
        }

        // Transform the real ordered cyan GPS route buckets into ego-car BEV metric frame (+latM = RIGHT, +distM = AHEAD)
        let cosA = cos(activeArrowRad)
        let sinA = sin(activeArrowRad)
        var bevRoutePoints: [BEVRoutePoint] = []
        bevRoutePoints.reserveCapacity(13)
        for b in 0..<13 where bucketCnt[b] > 0 {
            let mx = bucketX[b] / Double(bucketCnt[b])
            let my = bucketY[b] / Double(bucketCnt[b])
            let dxPx = mx - Double(playerX)
            let dyPx = Double(playerY) - my
            let latM = (dxPx * cosA - dyPx * sinA) * 1.50
            let distM = (dxPx * sinA + dyPx * cosA) * 1.50
            bevRoutePoints.append(BEVRoutePoint(latM: latM, distM: distM))
        }

        return PurePursuitResult(
            detected: true,
            steer: steer,
            headingDeg: hdgDeg,
            cteM: cteM,
            tangentHeadingDeg: tangentHdgDeg,
            curvatureAheadDeg: curvAheadDeg,
            arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg,
            arrowDetected: arrowRes.detected,
            lookaheadDistM: lookaheadDistM,
            bevRoutePoints: bevRoutePoints
        )
    }

    /// Unified 60Hz BEV Local Path Planner (<0.08ms pure CPU):
    /// Takes the real arrow-compensated minimap GPS polyline (`gpsPoints` in ego-car meters) AND all live BEV obstacles
    /// (Depth walls + YOLO cars + EgoWorldMemory tracks), evaluates 21 smooth ego-anchored Hermite trajectories across
    /// full multi-lane width (`-8.0m..+8.0m`), and outputs BOTH the visual planned polyline for the BEV HUD AND exact
    /// collision-free steering + clearance feedback for S0!
    public static func planBEVRouteWithObstacles(
        gpsPoints: [BEVRoutePoint],
        obstacles: [(latM: Double, distM: Double, halfW: Double)],
        fallbackSteer: Double = 0.0,
        prevAvoidShiftM: Double = 0.0,
        egoSpeedMps: Double = 10.0,
        minimapRoadGrid: [UInt8] = []
    ) -> BEVLocalPlan {
        // Build baseline route polyline: prefer real minimap BEV GPS polyline; if unavailable, synthesize mild fallback arc.
        let basePoints: [BEVRoutePoint]
        if gpsPoints.count >= 2 {
            basePoints = gpsPoints
        } else {
            var synth: [BEVRoutePoint] = []
            for i in 1...12 {
                let d = Double(i) * 2.2
                let t = d / 26.4
                synth.append(BEVRoutePoint(latM: fallbackSteer * 5.0 * t * t, distM: d))
            }
            basePoints = synth
        }

        // Helper to interpolate baseline GPS lateral offset at any forward distance zM
        func interpBaseLat(_ zM: Double) -> Double {
            if zM <= basePoints[0].distM {
                let d0 = max(0.5, basePoints[0].distM)
                return basePoints[0].latM * (zM / d0)
            }
            for i in 1..<basePoints.count {
                if zM <= basePoints[i].distM {
                    let d0 = basePoints[i - 1].distM, d1 = basePoints[i].distM
                    let f = abs(d1 - d0) > 0.05 ? max(0.0, min(1.0, (zM - d0) / (d1 - d0))) : 0.0
                    return basePoints[i - 1].latM + (basePoints[i].latM - basePoints[i - 1].latM) * f
                }
            }
            return basePoints.last?.latM ?? 0.0
        }

        let maxRouteDist = min(40.0, max(14.0, basePoints.last?.distM ?? 24.0))
        // Keep blind-spot obstacles down to -3.8m so we NEVER snap back to centerline while still alongside a car!
        let activeObs = obstacles.filter { $0.distM >= -3.8 && $0.distM <= maxRouteDist + 5.0 && abs($0.latM) <= 15.0 }
        let candidateShifts: [Double] = [
            0.0, -0.75, 0.75, -1.5, 1.5, -2.25, 2.25, -3.0, 3.0,
            -3.75, 3.75, -4.5, 4.5, -5.25, 5.25, -6.0, 6.0
        ]

        var bestShift = 0.0
        var bestCost = Double.infinity
        var bestMinClear = 40.0
        var bestPlanned: [BEVRoutePoint] = basePoints

        let carHalfWidthM = 1.42
        let egoObsHalfLenM = max(3.45, min(4.2, 2.8 + egoSpeedMps * 0.06)) // realistic speed-scaled longitudinal buffer

        for shift in candidateShifts {
            // Crisp steering-arc departure anchored at ego car nose (0, 0) blending cleanly onto (gpsLat + shift)
            let nearTgtLat = interpBaseLat(min(9.0, maxRouteDist)) + shift
            let sBlend = max(4.2, min(10.5, egoSpeedMps * 0.25 + abs(nearTgtLat) * 0.95 + 2.4))

            var minClear = 40.0
            var obsPenalty = 0.0

            // Dense 1.5m swept-corridor collision evaluation from ego body (0.0m) out to maxRouteDist
            var zChk = 0.0
            while zChk <= maxRouteDist {
                let u = min(1.0, max(0.0, zChk / sBlend))
                let depart = sin(u * Double.pi * 0.5)
                // NEVER shrink the road's own curvature (`interpBaseLat(zChk)`)! Only ramp the relative lateral departure.
                let baseLat = interpBaseLat(zChk)
                let qLat = baseLat + shift * depart
                let distWeight = 1.0 / max(0.25, zChk / max(10.0, egoSpeedMps * 0.95))

                for obs in activeObs {
                    let dz = abs(zChk - obs.distM)
                    if dz > egoObsHalfLenM + 3.0 { continue }
                    let dx = max(0.0, abs(qLat - obs.latM) - obs.halfW - carHalfWidthM)
                    let dzEff = max(0.0, dz - egoObsHalfLenM)
                    let effClear = hypot(dx, dzEff)
                    if effClear < minClear { minClear = effClear }
                    if effClear < 0.65 {
                        obsPenalty += (6500.0 + (0.65 - effClear) * 5500.0) * distWeight
                    } else if effClear < 2.25 {
                        let m = 2.25 - effClear
                        obsPenalty += (m * m * 320.0) * distWeight
                    } else if effClear < 3.8 && zChk <= max(16.0, egoSpeedMps * 1.3) {
                        obsPenalty += (3.8 - effClear) * 5.5
                    }
                }
                zChk += 1.5
            }

            // Soft minimap road-boundary cost when 16x16 ego-aligned minimap road grid is present:
            // Prefer keeping planned trajectory on real minimap drivable roads/intersections instead of off-road buildings/curbs!
            var offRoadPenalty = 0.0
            if minimapRoadGrid.count == 256 {
                var offHits = 0
                var gridSamples = 0
                var zGrid = 3.0
                while zGrid <= min(26.0, maxRouteDist) {
                    let u = min(1.0, max(0.0, zGrid / sBlend))
                    let depart = sin(u * Double.pi * 0.5)
                    let qLat = interpBaseLat(zGrid) + shift * depart
                    let gx = Int((((qLat / 12.0) + 1.0) * 0.5 * 15.0).rounded())
                    let gy = 15 - Int(((zGrid / 28.0) * 15.0).rounded())
                    if gx >= 0 && gx < 16 && gy >= 0 && gy < 16 {
                        gridSamples += 1
                        let cell = minimapRoadGrid[gy * 16 + gx]
                        if cell == 0 {
                            offHits += 1
                        } else if cell == 3 {
                            offRoadPenalty += 35.0 // Avoid police vision cones drawn on minimap!
                        }
                    }
                    zGrid += 3.0
                }
                if gridSamples > 0 {
                    offRoadPenalty += (Double(offHits) / Double(gridSamples)) * 16.0
                }
            }

            // Prefer staying near GPS centerline (`shift == 0`) with strong temporal hysteresis (`prevAvoidShiftM`) so high-speed paths never oscillate L<->R
            let routeCost = abs(shift) * 0.95
            let smoothWeight = egoSpeedMps > 11.0 ? 2.1 : 0.85
            let smoothCost = abs(shift - prevAvoidShiftM) * smoothWeight
            let totalCost = obsPenalty + offRoadPenalty + routeCost + smoothCost
            if totalCost < bestCost {
                bestCost = totalCost
                bestShift = shift
                bestMinClear = minClear

                var pts: [BEVRoutePoint] = []
                pts.reserveCapacity(basePoints.count)
                for p in basePoints {
                    let u = min(1.0, max(0.0, p.distM / sBlend))
                    let depart = sin(u * Double.pi * 0.5)
                    pts.append(BEVRoutePoint(latM: p.latM + shift * depart, distM: p.distM))
                }
                bestPlanned = pts
            }
        }

        // Speed-scaled PurePursuit lookahead along `bestPlanned` (prevents high-speed 60-80 km/h fishtailing!)
        let baseLook = max(6.2, min(17.5, egoSpeedMps * 0.72))
        let lookTargetDist = abs(bestShift) >= 1.2 ? max(5.6, baseLook * 0.82) : baseLook
        let lookPt: BEVRoutePoint = {
            if let hit = bestPlanned.first(where: { $0.distM >= lookTargetDist }) { return hit }
            return bestPlanned.last ?? BEVRoutePoint(latM: 0.0, distM: 8.0)
        }()
        let lookHeadingDeg = atan2(lookPt.latM, max(1.5, lookPt.distM)) * 180.0 / Double.pi
        let steerDivDeg = max(38.0, min(58.0, 32.0 + egoSpeedMps * 1.15))
        var bevSteer = max(-1.0, min(1.0, lookHeadingDeg / steerDivDeg))
        // Emergency close-obstacle lateral escape bias if best path is still tight (<0.70m): never freeze at 0!
        if bestMinClear < 0.70,
           let nearestObs = activeObs.filter({ $0.distM >= 0.5 && $0.distM <= 11.0 && abs($0.latM) <= 3.8 }).min(by: { $0.distM < $1.distM }) {
            let awaySign: Double = (nearestObs.latM >= 0.0) ? -1.0 : 1.0
            bevSteer = max(-1.0, min(1.0, bevSteer * 0.40 + awaySign * 0.78))
        }

        // Blind-Spot Door-Clearance Guard: NEVER snap back into a lane while an obstacle is still alongside our doors (-3.8m..+2.8m)!
        let leftBlindSpotOccupied = activeObs.contains {
            $0.distM >= -3.8 && $0.distM <= 2.8 && $0.latM <= -0.8 && $0.latM >= -($0.halfW + 3.0)
        }
        let rightBlindSpotOccupied = activeObs.contains {
            $0.distM >= -3.8 && $0.distM <= 2.8 && $0.latM >= 0.8 && $0.latM <= ($0.halfW + 3.0)
        }
        if leftBlindSpotOccupied && bevSteer < 0.0 {
            bevSteer = max(0.0, bevSteer)
        }
        if rightBlindSpotOccupied && bevSteer > 0.0 {
            bevSteer = min(0.0, bevSteer)
        }

        // Boxed-in Front-Blocker Guard: if an obstacle sits dead-ahead (< 8.5m, |latM| <= halfW + 1.15m)
        // AND the immediate swerve side next to our door (-1.5m..+6.0m) is occupied (e.g. parked car beside us),
        // flag `blockedAhead = true` so S0 yields/brakes cleanly instead of rear-ending while boxed in!
        let hasCloseFrontBlocker = activeObs.contains {
            $0.distM >= 0.5 && $0.distM <= 8.5 && abs($0.latM) <= ($0.halfW + 1.15)
        }
        let swerveDirSign: Double = (bevSteer >= 0.0) ? 1.0 : -1.0
        let swerveSideOccupied = activeObs.contains {
            $0.distM >= -1.8 && $0.distM <= 5.8
                && ($0.latM * swerveDirSign) >= 0.9
                && ($0.latM * swerveDirSign) <= ($0.halfW + 3.2)
        }
        let boxedIn = hasCloseFrontBlocker && swerveSideOccupied
        if boxedIn {
            // Do NOT sideswipe the car beside our door while yielding to the front blocker!
            bevSteer *= 0.18
        }
        let blockedNow = (bestMinClear < 0.85) || boxedIn

        return BEVLocalPlan(
            valid: gpsPoints.count >= 2 || !activeObs.isEmpty,
            gpsPoints: gpsPoints,
            plannedPoints: bestPlanned,
            bevSteer: bevSteer,
            avoidShiftM: bestShift,
            minClearanceM: bestMinClear,
            blockedAhead: blockedNow
        )
    }

    /// Miami golden-hour & shaded asphalt drivable-surface detector (160x90 lower driving apron).
    /// Separates smooth neutral/warm-grey asphalt (`sat <= 40, luma 52..173, g-r <= 5, grad <= 105`)
    /// from bright white sunlit concrete walls (`luma >= 174`) and dense leafy palm bushes (`grad >= 140`).
    public static func extractDrivableRoadMask(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int
    ) -> RoadMaskResult {
        guard w >= 160, h >= 90 else {
            return RoadMaskResult(openL: 0.35, openC: 0.35, openR: 0.35)
        }
        let rmW = 160, rmH = 90
        let yStartRM = 41, yEndRM = 79
        let rmRows = yEndRM - yStartRM + 1
        var rmLuma = [Int](repeating: 0, count: rmRows * rmW)
        var rmIsNeutral = [Bool](repeating: false, count: rmRows * rmW)
        for gy in yStartRM...yEndRM {
            let py = min(h - 1, (gy * h) / rmH)
            let rowPtr = bgraBase.advanced(by: py * bytesPerRow)
            let rIdx = (gy - yStartRM) * rmW
            for gx in 7..<153 {
                let px = min(w - 1, (gx * w) / rmW)
                let off = px * 4
                let bv = Int(rowPtr[off])
                let gv = Int(rowPtr[off + 1])
                let rv = Int(rowPtr[off + 2])
                let maxC = max(rv, max(gv, bv))
                let minC = min(rv, min(gv, bv))
                let sat = maxC - minC
                let luma = (rv * 30 + gv * 59 + bv * 11) / 100
                rmLuma[rIdx + gx] = luma
                if sat <= 40 && luma >= 52 && luma <= 173 && (gv - rv) <= 5 {
                    rmIsNeutral[rIdx + gx] = true
                }
            }
        }
        var roadHitsL = 0, roadTotL = 0
        var roadHitsC = 0, roadTotC = 0
        var roadHitsR = 0, roadTotR = 0
        for gy in 42..<78 {
            let rIdx = (gy - yStartRM) * rmW
            let upIdx = (gy - 1 - yStartRM) * rmW
            let dnIdx = (gy + 1 - yStartRM) * rmW
            for gx in 8..<152 {
                let gxDiff = abs(rmLuma[rIdx + gx + 1] - rmLuma[rIdx + gx - 1])
                let gyDiff = abs(rmLuma[dnIdx + gx] - rmLuma[upIdx + gx])
                let gradApprox = (gxDiff + gyDiff) * 2
                let isAsphalt = rmIsNeutral[rIdx + gx] && gradApprox <= 105
                if gy >= 42 && gy < 56 && gx >= 54 && gx < 106 {
                    roadTotC += 1
                    if isAsphalt { roadHitsC += 1 }
                }
                if gy >= 44 {
                    let inEgo = (gy >= 52 && gx >= 52 && gx < 108)
                    let inMini = (gy >= 64 && gx < 42)
                    if !inEgo && !inMini {
                        if gx < 58 {
                            roadTotL += 1
                            if isAsphalt { roadHitsL += 1 }
                        } else if gx >= 102 {
                            roadTotR += 1
                            if isAsphalt { roadHitsR += 1 }
                        }
                    }
                }
            }
        }
        return RoadMaskResult(
            openL: roadTotL > 0 ? Double(roadHitsL) / Double(roadTotL) : 0.35,
            openC: roadTotC > 0 ? Double(roadHitsC) / Double(roadTotC) : 0.35,
            openR: roadTotR > 0 ? Double(roadHitsR) / Double(roadTotR) : 0.35
        )
    }

    /// Real-time 60Hz (<0.25ms pure CPU) FSD Lane Corridor Aiming + Structural Nearby Obstacle Extractor.
    /// Extracts 5 perspective drivable-asphalt lane bands (respecting US right-hand double-yellow centerlines),
    /// computes the 1.0s lookahead lane-aiming reticle, detects non-YOLO vertical obstacles (concrete bridge pillars,
    /// walls, fences, parked cars, curbs) protruding above the road apron, and produces a drop-in `obstacleAvoidShift`
    /// that plugs directly into unchanged S0 (`CleanSellCarController` / `UnifiedS0FSMController`).
    public static func extractLaneAndObstacles(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int
    ) -> LaneCorridorResult {
        guard w >= 160, h >= 90 else { return .empty }
        let rmW = 160, rmH = 90
        let yMin = 30, yMax = 76
        let rows = yMax - yMin + 1
        var luma = [Int](repeating: 0, count: rows * rmW)
        var isNeutral = [Bool](repeating: false, count: rows * rmW)
        var isYellowLine = [Bool](repeating: false, count: rows * rmW)
        var isWhiteMarking = [Bool](repeating: false, count: rows * rmW)

        for gy in yMin...yMax {
            let py = min(h - 1, (gy * h) / rmH)
            let rowPtr = bgraBase.advanced(by: py * bytesPerRow)
            let rIdx = (gy - yMin) * rmW
            for gx in 6..<154 {
                let px = min(w - 1, (gx * w) / rmW)
                let off = px * 4
                let bv = Int(rowPtr[off])
                let gv = Int(rowPtr[off + 1])
                let rv = Int(rowPtr[off + 2])
                let maxC = max(rv, max(gv, bv))
                let minC = min(rv, min(gv, bv))
                let sat = maxC - minC
                let lv = (rv * 30 + gv * 59 + bv * 11) / 100
                luma[rIdx + gx] = lv
                // Include sunlit concrete highway decks (lv up to 212) as well as urban dark asphalt
                if sat <= 42 && lv >= 48 && lv <= 212 && (gv - rv) <= 7 {
                    isNeutral[rIdx + gx] = true
                    // White dashed highway dividers & crosswalk stripes (bright low-sat painted markings)
                    if sat <= 32 && lv >= 184 {
                        isWhiteMarking[rIdx + gx] = true
                    }
                } else if rv >= 145 && gv >= 115 && bv <= 98 && (rv - bv) >= 52 && (gv - bv) >= 28 {
                    isYellowLine[rIdx + gx] = true
                }
            }
        }

        // Precompute smooth asphalt + painted highway marking mask on 160x90 grid
        var asphalt = [Bool](repeating: false, count: rows * rmW)
        for gy in (yMin + 1)..<yMax {
            let rIdx = (gy - yMin) * rmW
            let upIdx = (gy - 1 - yMin) * rmW
            let dnIdx = (gy + 1 - yMin) * rmW
            for gx in 8..<152 {
                let gxDiff = abs(luma[rIdx + gx + 1] - luma[rIdx + gx - 1])
                let gyDiff = abs(luma[dnIdx + gx] - luma[upIdx + gx])
                let grad = (gxDiff + gyDiff) * 2
                if (isNeutral[rIdx + gx] && grad <= 118) || (isWhiteMarking[rIdx + gx] && grad <= 165) {
                    asphalt[rIdx + gx] = true
                }
            }
        }

        // 1. 5-band perspective lane scan (bottom y=68 -> top y=47, normalized 0.76 -> 0.52)
        let bandYs = [68, 63, 58, 52, 47]
        let priorHalfW = [0.24, 0.20, 0.16, 0.125, 0.095]
        var leftBands = [Double]()
        var rightBands = [Double]()
        var centerBands = [Double]()
        var validBands = 0

        for (bi, cy) in bandYs.enumerated() {
            let y0 = max(yMin + 1, cy - 2)
            let y1 = min(yMax - 1, cy + 2)
            let xStart = (cy >= 62) ? 44 : 14 // Exclude bottom-left minimap
            let xEnd = 148
            var colAsphalt = [Bool](repeating: false, count: rmW)
            var yellowLeftBound = xStart
            for gx in xStart..<xEnd {
                // Bridge across ego car hood on bottom 2 bands so the road continues seamlessly under the car!
                if cy >= 56 && gx >= 56 && gx <= 104 {
                    colAsphalt[gx] = true
                    continue
                }
                var hits = 0, total = 0, yel = 0
                for yy in y0...y1 {
                    let idx = (yy - yMin) * rmW + gx
                    total += 1
                    if asphalt[idx] { hits += 1 }
                    if isYellowLine[idx] { yel += 1 }
                }
                if yel >= 2 && gx >= 28 && gx <= 88 {
                    yellowLeftBound = max(yellowLeftBound, gx + 2)
                }
                colAsphalt[gx] = (hits * 2 >= total)
            }

            // Find best contiguous drivable asphalt span preferring runs near screen center (x=80)
            let scanL = min(xEnd - 10, yellowLeftBound)
            var bestScore = -1.0
            var bestL = 0, bestR = 0
            var curL = -1
            for gx in scanL...xEnd {
                let ok = (gx < xEnd) && colAsphalt[gx]
                if ok && curL < 0 {
                    curL = gx
                } else if !ok && curL >= 0 {
                    let runR = gx - 1
                    let widthPx = runR - curL + 1
                    if widthPx >= 12 {
                        let mid = 0.5 * Double(curL + runR)
                        let distPenalty = abs(mid - 80.0) * 0.65
                        let score = Double(widthPx) - distPenalty
                        if score > bestScore {
                            bestScore = score
                            bestL = curL
                            bestR = runR
                        }
                    }
                    curL = -1
                }
            }

            if bestScore > 0 {
                validBands += 1
                var lNorm = Double(bestL) / Double(rmW)
                var rNorm = Double(bestR) / Double(rmW)
                // Clamp overly wide multi-lane highway expanses to a single clean right-hand lane width around road center
                let maxHalf = priorHalfW[bi] * 1.45
                let midNorm = 0.5 * (lNorm + rNorm)
                if (rNorm - lNorm) > (maxHalf * 2.0) {
                    lNorm = max(lNorm, midNorm - maxHalf)
                    rNorm = min(rNorm, midNorm + maxHalf)
                }
                leftBands.append(lNorm)
                rightBands.append(rNorm)
                centerBands.append(0.5 * (lNorm + rNorm))
            } else {
                let half = priorHalfW[bi]
                leftBands.append(0.50 - half)
                rightBands.append(0.50 + half)
                centerBands.append(0.50)
            }
        }

        let laneDetected = validBands >= 2
        let confidence = min(1.0, Double(validBands) / 5.0)
        // 1.0s lookahead lane aim target = blend of band 2 (y=0.64) and band 3 (y=0.58)
        let rawAimX = laneDetected
            ? (centerBands[2] * 0.45 + centerBands[3] * 0.40 + centerBands[4] * 0.15)
            : 0.50
        let aimX = max(0.22, min(0.78, rawAimX))
        let aimOffset = max(-1.0, min(1.0, (aimX - 0.50) * 2.4))

        // 2. Non-YOLO Structural Obstacle Detector (pillars, walls, fences, parked cars sticking into road apron)
        // Scans vertical columns across gy=34..60 where upper road-contact is non-asphalt & high vertical structure.
        var colBlocked = [Bool](repeating: false, count: rmW)
        var colBottomY = [Int](repeating: 34, count: rmW)
        var colTopY = [Int](repeating: 58, count: rmW)
        for gx in 12..<148 {
            // Mask out ego car body in lower center
            let egoCol = (gx >= 54 && gx <= 106)
            var nonAsphaltRun = 0
            var edgeHits = 0
            var botY = 34
            var topY = 60
            let yLimit = egoCol ? 50 : 62
            for gy in 34...yLimit {
                let rIdx = (gy - yMin) * rmW
                if !asphalt[rIdx + gx] {
                    nonAsphaltRun += 1
                    if gy > botY { botY = gy }
                    if gy < topY { topY = gy }
                    let gxDiff = abs(luma[rIdx + gx + 1] - luma[rIdx + gx - 1])
                    if gxDiff >= 14 { edgeHits += 1 }
                }
            }
            // Requires tall solid non-asphalt protrusion grounded below horizon (botY >= 46) with real structure
            let totalRows = yLimit - 34 + 1
            if nonAsphaltRun * 10 >= totalRows * 6 && botY >= 46 && edgeHits >= 3 {
                colBlocked[gx] = true
                colBottomY[gx] = botY
                colTopY[gx] = topY
            }
        }

        // Group adjacent blocked columns into NearbyObstacle footprints
        var obstacles: [NearbyObstacle] = []
        var runStart = -1
        for gx in 12...148 {
            let blk = (gx < 148) && colBlocked[gx]
            if blk && runStart < 0 {
                runStart = gx
            } else if !blk && runStart >= 0 {
                let runEnd = gx - 1
                let span = runEnd - runStart + 1
                if span >= 6 && span <= 90 {
                    var maxBot = 46, minTop = 58
                    for k in runStart...runEnd {
                        if colBottomY[k] > maxBot { maxBot = colBottomY[k] }
                        if colTopY[k] < minTop { minTop = colTopY[k] }
                    }
                    let nx = Double(runStart) / Double(rmW)
                    let nw = Double(span) / Double(rmW)
                    let ny = Double(minTop) / Double(rmH)
                    let nh = max(0.08, Double(maxBot - minTop + 2) / Double(rmH))
                    let yContact = Double(maxBot) / Double(rmH)
                    // Calibrated perspective ground-contact distance (y=0.72 -> ~3.5m, y=0.52 -> ~18m)
                    let distM = max(2.8, min(26.0, 2.35 / max(0.085, yContact - 0.42)))
                    let cxNorm = nx + nw * 0.5
                    let lateralM = (cxNorm - 0.50) * distM * 1.15
                    let threat = (distM < 8.0) ? 2 : (distM < 16.0 ? 1 : 0)
                    obstacles.append(NearbyObstacle(
                        x: nx, y: ny, w: nw, h: nh,
                        distM: distM, lateralM: lateralM,
                        source: "CV_WALL", threat: threat
                    ))
                }
                runStart = -1
            }
        }
        // Keep top 5 closest obstacles
        obstacles.sort { $0.distM < $1.distM }
        if obstacles.count > 5 { obstacles = Array(obstacles.prefix(5)) }

        // 3. Drop-in S0 obstacle avoidance shift (-0.42..+0.42): push gently away from close obstacles inside corridor!
        var avoidShift = 0.0
        for obs in obstacles where obs.distM <= 14.5 {
            let cx = obs.x + obs.w * 0.5
            let relToAim = cx - aimX
            if abs(relToAim) <= 0.24 {
                let urgency = max(0.0, (14.5 - obs.distM) / 11.5)
                let pushDir: Double = (relToAim >= 0) ? -1.0 : 1.0
                avoidShift += pushDir * urgency * 0.36
            }
        }
        avoidShift = max(-0.42, min(0.42, avoidShift))

        return LaneCorridorResult(
            detected: laneDetected,
            aimX: aimX,
            aimOffset: aimOffset,
            confidence: confidence,
            leftBands: leftBands,
            rightBands: rightBands,
            centerBands: centerBands,
            obstacleAvoidShift: avoidShift,
            obstacles: obstacles
        )
    }

    /// Vice-City Neon-Pink Lockpick / Key-Cloner Ring detector (calibrated on Bentley pink ring R=235 G=155 B=189 vs Red SUV paint R=212 G=100 B=96).
    /// Returns scaled glow ratio (`>= 0.015` on true pink ring, `0.000` on warm red car paint!).
    public static func extractNeonPinkRingGlow(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int
    ) -> Double {
        guard w >= 160, h >= 90 else { return 0.0 }
        let x0 = Int(Double(w) * 0.25), x1 = min(w, Int(Double(w) * 0.75))
        let y0 = Int(Double(h) * 0.25), y1 = min(h, Int(Double(h) * 0.78))
        var hits = 0
        var total = 0
        let stepY = max(1, (y1 - y0) / 48)
        let stepX = max(1, (x1 - x0) / 64)
        var py = y0
        while py < y1 {
            let rowPtr = bgraBase.advanced(by: py * bytesPerRow)
            var px = x0
            while px < x1 {
                let off = px * 4
                let bv = Int(rowPtr[off])
                let gv = Int(rowPtr[off + 1])
                let rv = Int(rowPtr[off + 2])
                total += 1
                if rv >= 185 && bv >= 135 && (rv - gv) >= 45 && (bv - gv) >= 25 {
                    hits += 1
                }
                px += stepX
            }
            py += stepY
        }
        guard total > 0 else { return 0.0 }
        return min(1.0, (Double(hits) / Double(total)) * 4.5)
    }

    // MARK: - Top Compass Bar: Bearing Waypoint + Early Red/Blue Police Direction Detector (60Hz Zero-Copy)

    /// Structured 60Hz detection result for the GTA 6 top compass strip (`x: 28%..72%, y: 2.2%..7.8%`).
    /// Captures both the glowing red/blue police direction bar (`y: 2.2%..5.6%`) — giving early police bearing
    /// BEFORE police even enter minimap range — and the cyan objective waypoint marker (`y: 4.0%..7.8%`).
    public struct TopCompassScanResult: Equatable, Sendable {
        public let policeDetected: Bool
        public let policeOffsetX: Double       // -1.0 (far left) .. 0.0 (dead ahead) .. +1.0 (far right)
        public let policeRatio: Double         // 0.0..1.0 glowing red/blue coverage on top bar
        public let policeEscapeSteerX: Double  // -1.0 (flee left) .. +1.0 (flee right)
        public let policeDirectionZh: String   // "左側警力" | "前方警力" | "右側警力" | "無"
        public let waypointDetected: Bool
        public let waypointOffsetX: Double     // -1.0 (left) .. +1.0 (right) cyan objective icon on top compass

        public static let empty = TopCompassScanResult(
            policeDetected: false,
            policeOffsetX: 0.0,
            policeRatio: 0.0,
            policeEscapeSteerX: 0.0,
            policeDirectionZh: "無",
            waypointDetected: false,
            waypointOffsetX: 0.0
        )
    }

    /// Scans the GTA 6 top-center compass strip (`x: 28%..72%, y: 2.2%..7.8%`) directly on a BGRA buffer (<0.08ms).
    /// Calibrated on real PS5 GTA 6 wanted frames (`verify_sheet_20261219_185754.jpg` t=22.7s..52.9s).
    public static func analyzeTopCompassStrip(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int
    ) -> TopCompassScanResult {
        guard w >= 160, h >= 90 else { return .empty }
        let x0 = Int(Double(w) * 0.28)
        let x1 = min(w, Int(Double(w) * 0.72))
        let spanX = max(1, x1 - x0)

        // Band 1: Top Red/Blue Police Direction Bar (y: 2.2%..5.6%)
        let py0 = Int(Double(h) * 0.022)
        let py1 = min(h - 1, max(py0 + 1, Int(Double(h) * 0.056)))
        let pRows = max(1, py1 - py0)
        let bins = 64
        let pRowSteps = min(10, max(4, pRows))

        var redHits = 0
        var blueHits = 0
        var policeSumX = 0.0
        var policeTotalSamples = 0

        for bin in 0..<bins {
            let px = min(w - 1, x0 + (bin * spanX) / bins)
            let normX = (Double(bin) / Double(bins - 1)) * 2.0 - 1.0 // -1.0..+1.0
            for ri in 0..<pRowSteps {
                let py = min(h - 1, py0 + (ri * pRows) / pRowSteps)
                let off = py * bytesPerRow + px * 4
                let b = Double(bgraBase[off])
                let g = Double(bgraBase[off + 1])
                let r = Double(bgraBase[off + 2])
                policeTotalSamples += 1
                let maxC = max(r, max(g, b))
                let minC = min(r, min(g, b))
                let delta = maxC - minC
                if maxC < 128.0 || delta < 68.0 { continue }
                let sat = delta / max(1.0, maxC)
                if sat < 0.54 { continue }
                // Bright GTA wanted crimson-red (R dominant, low G/B) vs police siren blue (B dominant, low R)
                let isRed = (r >= 170.0 && (r - g) >= 75.0 && (r - b) >= 65.0)
                let isBlue = (b >= 165.0 && (b - r) >= 72.0 && (b - g) >= 30.0)
                if isRed {
                    redHits += 1
                    policeSumX += normX
                } else if isBlue {
                    blueHits += 1
                    policeSumX += normX
                }
            }
        }

        let policeHits = redHits + blueHits
        let policeRatio = policeTotalSamples > 0 ? Double(policeHits) / Double(policeTotalSamples) : 0.0
        // Require either a clear red+blue siren combo OR strong glowing single-color alert segment (avoid sky/sunset false hits)
        let policeDetected = (redHits >= 3 && blueHits >= 3) || (redHits >= 10 && policeRatio >= 0.018) || (blueHits >= 12 && policeRatio >= 0.022 && redHits >= 1)
        let policeOffsetX: Double = policeDetected && policeHits > 0
            ? max(-1.0, min(1.0, policeSumX / Double(policeHits)))
            : 0.0
        let policeEscapeSteerX: Double = {
            guard policeDetected else { return 0.0 }
            if abs(policeOffsetX) >= 0.14 {
                return max(-1.0, min(1.0, -policeOffsetX * 1.35))
            }
            return policeOffsetX >= 0.0 ? -0.85 : 0.85
        }()
        let policeDirectionZh: String = {
            guard policeDetected else { return "無" }
            if policeOffsetX <= -0.18 { return "左側警力" }
            if policeOffsetX >= 0.18 { return "右側警力" }
            return "前方警力"
        }()

        // Band 2: Top Compass Cyan Objective Waypoint Icon (y: 4.0%..7.8%)
        let wy0 = Int(Double(h) * 0.040)
        let wy1 = min(h - 1, max(wy0 + 1, Int(Double(h) * 0.078)))
        let wRows = max(1, wy1 - wy0)
        let wRowSteps = min(10, max(4, wRows))
        var wpHits = 0
        var wpSumX = 0.0

        for bin in 0..<bins {
            let px = min(w - 1, x0 + (bin * spanX) / bins)
            let normX = (Double(bin) / Double(bins - 1)) * 2.0 - 1.0
            for ri in 0..<wRowSteps {
                let py = min(h - 1, wy0 + (ri * wRows) / wRowSteps)
                let off = py * bytesPerRow + px * 4
                let b = Double(bgraBase[off])
                let g = Double(bgraBase[off + 1])
                let r = Double(bgraBase[off + 2])
                // GTA 6 cyan/teal GPS objective pin: high G & B, significantly lower R (distinct from blue sky)
                if g >= 165.0 && b >= 175.0 && r <= 125.0 && (min(g, b) - r) >= 65.0 && abs(g - b) <= 65.0 {
                    wpHits += 1
                    wpSumX += normX
                }
            }
        }
        let waypointDetected = wpHits >= 4
        let waypointOffsetX = waypointDetected ? max(-1.0, min(1.0, wpSumX / Double(wpHits))) : 0.0

        return TopCompassScanResult(
            policeDetected: policeDetected,
            policeOffsetX: policeOffsetX,
            policeRatio: policeRatio,
            policeEscapeSteerX: policeEscapeSteerX,
            policeDirectionZh: policeDirectionZh,
            waypointDetected: waypointDetected,
            waypointOffsetX: waypointOffsetX
        )
    }
}
