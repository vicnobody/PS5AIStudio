import Foundation

/// Single-source-of-truth 60Hz pure-CPU CV kernels for GTA 6 driving & lockpicking (<0.3ms/frame).
/// Shared verbatim between live `H264HardwareDecoder` (CVPixelBuffer BGRA) and offline Golden-Frame Swift unit tests (`Suite [7/7]`).
public enum DrivingCVCore {

    public struct PurePursuitResult: Sendable, Equatable {
        public let detected: Bool
        public let steer: Double       // -1.0 (left) .. +1.0 (right)
        public let headingDeg: Double  // -180..+180 deg relative to car nose (|deg|>=125 -> U-turn!)
    }

    public struct RoadMaskResult: Sendable, Equatable {
        public let openL: Double
        public let openC: Double
        public let openR: Double
    }

    /// Connected-component minimap BFS along GTA 6's teal GPS route (96x64 canonical grid).
    /// Filters out tiny `<28px` / `span < 12px` car/shop icons and uses close `4..11` step lookahead
    /// so immediate parking-lot exits & 90° corners never get hijacked by parallel streets across a wall.
    public static func extractPurePursuit(
        bgraBase: UnsafePointer<UInt8>,
        width w: Int,
        height h: Int,
        bytesPerRow: Int
    ) -> PurePursuitResult {
        guard w >= 160, h >= 90 else {
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0)
        }
        let ppW = 96, ppH = 64
        let ppX0 = Int(Double(w) * 0.015), ppX1 = min(w, Int(Double(w) * 0.235))
        let ppY0 = Int(Double(h) * 0.745), ppY1 = min(h, Int(Double(h) * 0.975))
        let ppSpanW = max(1, ppX1 - ppX0), ppSpanH = max(1, ppY1 - ppY0)
        var tealGrid = [Bool](repeating: false, count: ppW * ppH)
        var tealCount = 0
        for gy in 4..<(ppH - 4) {
            let py = min(h - 1, ppY0 + (gy * ppSpanH) / ppH)
            let rowPtr = bgraBase.advanced(by: py * bytesPerRow)
            for gx in 4..<(ppW - 4) {
                let px = min(w - 1, ppX0 + (gx * ppSpanW) / ppW)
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
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0)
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
            return PurePursuitResult(detected: false, steer: 0.0, headingDeg: 0.0)
        }
        var distGrid = [Int](repeating: -1, count: ppW * ppH)
        distGrid[bestSeedY * ppW + bestSeedX] = 0
        queueX.removeAll(keepingCapacity: true)
        queueY.removeAll(keepingCapacity: true)
        queueX.append(bestSeedX); queueY.append(bestSeedY)
        var head = 0
        var sumCloseX = 0.0, sumCloseY = 0.0, cntClose = 0
        var sumBroadX = 0.0, sumBroadY = 0.0, cntBroad = 0
        while head < queueX.count {
            let cx = queueX[head], cy = queueY[head]
            head += 1
            let cd = distGrid[cy * ppW + cx]
            if cd >= 4 && cd <= 11 {
                sumCloseX += Double(cx); sumCloseY += Double(cy); cntClose += 1
            }
            if cd >= 2 && cd <= 16 {
                sumBroadX += Double(cx); sumBroadY += Double(cy); cntBroad += 1
            }
            if cd >= 18 { continue }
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
        let hdgDeg = atan2(vx, vy) * 180.0 / Double.pi
        let steer = max(-1.0, min(1.0, hdgDeg / 65.0))
        return PurePursuitResult(detected: true, steer: steer, headingDeg: hdgDeg)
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
