import Foundation

/// Single-source-of-truth 60Hz pure-CPU CV kernels for GTA 6 driving & lockpicking (<0.3ms/frame).
/// Shared verbatim between live `H264HardwareDecoder` (CVPixelBuffer BGRA) and offline Golden-Frame Swift unit tests (`Suite [7/7]`).
public enum DrivingCVCore {

    public struct PurePursuitResult: Sendable, Equatable {
        public let detected: Bool
        public let steer: Double             // -1.0 (left) .. +1.0 (right)
        public let headingDeg: Double        // -180..+180 deg relative to car nose arrow (|deg|>=125 -> U-turn!)
        public let cteM: Double              // Signed Cross-Track Error in meters (+ = route RIGHT of car)
        public let tangentHeadingDeg: Double // Local route tangent angle relative to car nose arrow
        public let curvatureAheadDeg: Double // Max upcoming bend angle (near->far->horizon) for pre-corner braking
        public let arrowHeadingDeg: Double   // Detected minimap player-arrow heading (-180..+180 deg, 0=UP)
        public let lookaheadDistM: Double    // Effective lookahead distance along route in meters

        public init(
            detected: Bool,
            steer: Double,
            headingDeg: Double,
            cteM: Double = 0.0,
            tangentHeadingDeg: Double = 0.0,
            curvatureAheadDeg: Double = 0.0,
            arrowHeadingDeg: Double = 0.0,
            lookaheadDistM: Double = 10.5
        ) {
            self.detected = detected
            self.steer = steer
            self.headingDeg = headingDeg
            self.cteM = cteM
            self.tangentHeadingDeg = tangentHeadingDeg
            self.curvatureAheadDeg = curvatureAheadDeg
            self.arrowHeadingDeg = arrowHeadingDeg
            self.lookaheadDistM = lookaheadDistM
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

        // Concave-tail dart notch disambiguation across the 3 harmonic candidates {base, base+120, base-120}:
        // GTA 6's minimap player arrow has a subtle concave tail notch opposite the sharp nose tip.
        // At native 720p/1080p, sampling the tip, tail-notch center, and left/right rear wings cleanly breaks 120° symmetry!
        func sampleFg(_ fx: Double, _ fy: Double) -> Double {
            let ix = max(0, min(pw - 1, Int(fx.rounded())))
            let iy = max(0, min(ph - 1, Int(fy.rounded())))
            let v = gray[iy * pw + ix]
            let fg = isDarkDisc ? (v - vMin) / vSpan : (vMax - v) / vSpan
            return max(0.0, min(1.0, fg))
        }
        var bestCand = baseDeg
        var bestCombined = -1e9
        var notchScores: [Double] = []
        let cands = [wrapDeg(baseDeg - 120.0), wrapDeg(baseDeg), wrapDeg(baseDeg + 120.0)]
        for cand in cands {
            let rad = cand * Double.pi / 180.0
            let ux = sin(rad), uy = -cos(rad) // forward unit vector in image coords (+y down)
            let rx = cos(rad), ry = sin(rad)  // right unit vector
            // Tip presence at +0.62*rBadge
            let tipFg = sampleFg(fcx + ux * rBadge * 0.60, fcy + uy * rBadge * 0.60)
            // Concave tail notch directly opposite at -0.34*rBadge (center should be LOWER than flanking rear wings!)
            let notchFg = sampleFg(fcx - ux * rBadge * 0.34, fcy - uy * rBadge * 0.34)
            let wingLFg = sampleFg(fcx - ux * rBadge * 0.36 - rx * rBadge * 0.30, fcy - uy * rBadge * 0.36 - ry * rBadge * 0.30)
            let wingRFg = sampleFg(fcx - ux * rBadge * 0.36 + rx * rBadge * 0.30, fcy - uy * rBadge * 0.36 + ry * rBadge * 0.30)
            let concaveNotch = ((wingLFg + wingRFg) * 0.5 - notchFg) + 0.35 * (tipFg - notchFg)
            notchScores.append(concaveNotch)
        }
        let maxNotch = notchScores.max() ?? 0.0
        let sortedNotch = notchScores.sorted(by: >)
        let notchMargin = sortedNotch.count >= 2 ? (sortedNotch[0] - sortedNotch[1]) : 0.0
        for i in 0..<3 {
            let cand = cands[i]
            let temporalDiff = abs(wrapDeg(cand - prevArrowDeg))
            // Strong concave-notch signal (native 720p/1080p) overrides temporal prior; at blurry 480p temporal continuity dominates!
            let notchWeight = (notchMargin >= 0.22 && maxNotch >= 0.18) ? 2.4 : 0.55
            let score = notchWeight * notchScores[i] - (temporalDiff / 120.0)
            if score > bestCombined {
                bestCombined = score
                bestCand = cand
            }
        }
        return ArrowHeadingResult(detected: true, headingDeg: bestCand, confidence: conf)
    }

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
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0, arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg)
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
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0, arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg)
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
        while head < queueX.count {
            let cx = queueX[head], cy = queueY[head]
            head += 1
            let cd = distGrid[cy * ppW + cx]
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

        return PurePursuitResult(
            detected: true,
            steer: steer,
            headingDeg: hdgDeg,
            cteM: cteM,
            tangentHeadingDeg: tangentHdgDeg,
            curvatureAheadDeg: curvAheadDeg,
            arrowHeadingDeg: arrowRes.detected ? arrowRes.headingDeg : prevArrowDeg,
            lookaheadDistM: lookaheadDistM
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
}
