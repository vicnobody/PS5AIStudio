import AVFoundation
import CoreVideo
import Foundation

/// 18-dimensional structured state extracted directly from raw BGRA `CVPixelBuffer` memory
/// in pure Swift (<0.18ms per frame on Apple Silicon — ZERO Python, ZERO JPEG, ZERO HTTP).
public struct SwiftSceneState: Sendable {
    public init() {}
    public var routeDxNear: Float = 0
    public var routeDxMid: Float = 0
    public var routeDxFar: Float = 0
    public var routeHeadingErr: Float = 0
    public var hasActiveRoute: Bool = false
    public var routeConfidence: Float = 0
    public var wantedAlert: Bool = false
    public var motionEnergy: Float = 0.05
    public var frontBlockScore: Float = 0
    public var goalMaxSpeed: Float = 1.0
    public var roadCenterOffset: Float = 0
    public var leftOpen: Float = 0.5
    public var centerOpen: Float = 0.5
    public var rightOpen: Float = 0.5
    public var egoVehicleScore: Float = 0
    public var combatCueScore: Float = 0
    public var flowVx: Float = 0
    public var flowDiv: Float = 0
    public var stuckSeconds: Float = 0
    public var extractMicros: Double = 0
    // Bottom-left Minimap Destination Reference (primary spatial target when a goal/waypoint is active)
    public var hasDestination: Bool = false
    public var destBearingDeg: Float = 0       // -180..+180 (0=ahead, -90=left, +90=right, ±180=behind)
    public var destDistanceNorm: Float = 0     // 0=at player/arrived .. 1=on minimap outer rim (far)
    public var destColorType: String = "無"     // 任務黃 | 導航紫 | 綠路線 | 藍導航 | 無
    public var destSummaryZh: String = "無導航目標"

    public static let empty = SwiftSceneState()

    @inlinable
    public func toFeatureVector() -> [Float] {
        [
            routeDxNear,
            routeDxMid,
            routeDxFar,
            routeHeadingErr / Float.pi,
            hasActiveRoute ? 1.0 : 0.0,
            routeConfidence,
            wantedAlert ? 1.0 : 0.0,
            motionEnergy,
            frontBlockScore,
            goalMaxSpeed,
            roadCenterOffset,
            leftOpen,
            centerOpen,
            rightOpen,
            egoVehicleScore,
            combatCueScore,
            flowVx,
            flowDiv,
        ]
    }

    @inlinable
    public static func fromFeatureVector(_ v: [Float]) -> SwiftSceneState {
        var s = SwiftSceneState()
        guard v.count >= 18 else { return s }
        s.routeDxNear = v[0]
        s.routeDxMid = v[1]
        s.routeDxFar = v[2]
        s.routeHeadingErr = v[3] * Float.pi
        s.hasActiveRoute = v[4] >= 0.5
        s.routeConfidence = min(1, max(0, v[5]))
        s.wantedAlert = v[6] >= 0.5
        s.motionEnergy = min(1, max(0, v[7]))
        s.frontBlockScore = min(1, max(0, v[8]))
        s.goalMaxSpeed = min(1, max(0.1, v[9]))
        s.roadCenterOffset = min(1, max(-1, v[10]))
        s.leftOpen = min(1, max(0, v[11]))
        s.centerOpen = min(1, max(0, v[12]))
        s.rightOpen = min(1, max(0, v[13]))
        s.egoVehicleScore = min(1, max(0, v[14]))
        s.combatCueScore = min(1, max(0, v[15]))
        s.flowVx = min(1, max(-1, v[16]))
        s.flowDiv = min(1, max(0, v[17]))
        return s
    }
}

public typealias SwiftS0Action = SwiftS0Output

/// Output of Pure Swift System 0 (Mode Judge + Multi-Mode Controller) in <0.01ms.
public struct SwiftS0Output: Sendable {
    public var steer: Float = 0          // [-1, 1] -> LX
    public var leftY: Float = 0          // [-1, 1] -> LY
    public var rightX: Float = 0         // [-1, 1] -> RX (driving camera alignment)
    public var throttle: Float = 0       // [0, 1]  -> R2
    public var brake: Float = 0          // [0, 1]  -> L2
    public var mode: String = "driving"  // driving | combat | on_foot | stuck
    public var modeConfidence: Float = 0.7
    public var canBypassVLM: Bool = false
    public var extractMicros: Double = 0
    public var inferMicros: Double = 0
}

/// Interpretable System 0 controller genome (distilled from real MP4 videos + verified on_foot traces).
public struct SwiftS0Genome: Codable, Sendable {
    public var kpRoute: Float = 0.977441
    public var kpHeading: Float = 0.101346
    public var kdSteer: Float = 0.056251
    public var kpRoadOffset: Float = 0.587427
    public var kpOpenBalance: Float = 0.193010
    public var steerEma: Float = 0.345284
    public var deadzone: Float = 0.043589
    public var rxSteerGain: Float = 0.226627
    public var rxFlowDamp: Float = 0.148448
    public var baseThrottle: Float = 1.0
    public var turnThrottleDrop: Float = 0.541605
    public var blockBrakeThresh: Float = 0.718962
    public var blockBrakeGain: Float = 0.611451
    public var minCruiseThrottle: Float = 0.287517
    public var combatStrafeGain: Float = 0.040852
    public var combatForwardBias: Float = 0.085143
    public var combatRxGain: Float = 0.473299
    public var stuckSecThresh: Float = 2.672210
    public var stuckMotionThresh: Float = 0.006

    public init() {}
}

/// Serialized pure-Swift System 0 artifact (genome + CPU mode judge weights + benchmark stats).
public struct SwiftS0ModelArtifact: Codable, Sendable {
    public var timestamp: String
    public var transitions: Int
    public var episodes: Int
    public var classes: [String]
    public var judgeWeights: [[Float]] // 18 x C
    public var judgeBias: [Float]      // C
    public var genome: SwiftS0Genome
    public var baselineScore: Double
    public var distilledScore: Double
    public var simScore: Double
    public var modeAccuracy: Double
    public var meanExtractMicros: Double
    public var p99InferMicros: Double
}

/// Ultra-fast zero-copy BGRA `CVPixelBuffer` feature extractor (~0.08–0.18ms on Apple Silicon).
public final class SwiftFastFrameExtractor: @unchecked Sendable {
    private var prevLuma: [UInt8] = Array(repeating: 0, count: 32 * 18)
    private var currLuma: [UInt8] = Array(repeating: 0, count: 32 * 18)
    private var hasPrev: Bool = false
    private var stuckSeconds: Float = 0

    public init() {}

    public func reset() {
        hasPrev = false
        stuckSeconds = 0
    }

    /// Lock `pixelBuffer` read-only and extract all 18 features with zero heap image copies.
    public func extract(pixelBuffer: CVPixelBuffer, dt: Float = 1.0 / 30.0, goalMaxSpeed: Float = 1.0) -> SwiftSceneState {
        let t0 = CFAbsoluteTimeGetCurrent()
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 128, h >= 72, let rawBase = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return .empty
        }
        let ptr = rawBase.assumingMemoryBound(to: UInt8.self)

        // 1. Coarse 32x18 luma grid for motionEnergy + 1D horizontal pan flow_vx (ZERO heap allocation!)
        var diffSum: Int = 0
        for gy in 0..<18 {
            let py = (gy * h) / 18
            let row = ptr + py * bpr
            let rowOff = gy * 32
            for gx in 0..<32 {
                let px = (gx * w) / 32
                let off = px << 2
                let b = Int(row[off])
                let g = Int(row[off + 1])
                let r = Int(row[off + 2])
                let luma = UInt8((r * 77 + g * 150 + b * 29) >> 8)
                let idx = rowOff + gx
                currLuma[idx] = luma
                if hasPrev {
                    diffSum += abs(Int(luma) - Int(prevLuma[idx]))
                }
            }
        }

        let motionEnergy: Float
        var flowVx: Float = 0
        if hasPrev {
            motionEnergy = Float(diffSum) / (32.0 * 18.0 * 255.0)
            // 1D horizontal block shift across middle rows (4..13) for camera pan velocity
            var bestShift = 0
            var bestErr = Int.max
            for shift in -2...2 {
                var err = 0
                var cnt = 0
                for gy in 4..<13 {
                    let rowOff = gy * 32
                    let xStart = max(0, shift)
                    let xEnd = min(32, 32 + shift)
                    for gx in xStart..<xEnd {
                        err += abs(Int(currLuma[rowOff + gx]) - Int(prevLuma[rowOff + gx - shift]))
                        cnt += 1
                    }
                }
                let normErr = cnt > 0 ? (err * 100) / cnt : Int.max
                if normErr < bestErr {
                    bestErr = normErr
                    bestShift = shift
                }
            }
            flowVx = Float(bestShift) / 2.0
        } else {
            motionEnergy = 0.05
        }
        swap(&prevLuma, &currLuma)
        hasPrev = true

        if motionEnergy < 0.015 {
            stuckSeconds += max(0, dt)
        } else {
            stuckSeconds = max(0, stuckSeconds - dt * 2.5)
        }
        let flowDiv = min(1.0, motionEnergy * 8.0)

        // 2. Bottom-left Classic Minimap GPS route (3 lookahead bands) + police red/blue (<0.03ms)
        let mmX1 = Int(Float(w) * 0.015)
        let mmX2 = Int(Float(w) * 0.180)
        let mmY1 = Int(Float(h) * 0.805)
        let mmY2 = Int(Float(h) * 0.975)
        let mmW = max(1, mmX2 - mmX1)
        let mmH = max(1, mmY2 - mmY1)
        let mmStepX = max(1, mmW / 28)
        let mmStepY = max(1, mmH / 22)
        let anchorX = Float(mmX1) + Float(mmW) * 0.5
        let anchorY = Float(mmY1) + Float(mmH) * 0.68
        let halfMMW = max(1.0, Float(mmW) * 0.5)
        let halfMMH = max(1.0, Float(mmH) * 0.5)

        var bandSumX: (Float, Float, Float) = (0, 0, 0)
        var bandCnt: (Int, Int, Int) = (0, 0, 0)
        var redCnt = 0
        var blueCnt = 0
        var mmTotal = 0

        // Track outermost destination/waypoint cluster on minimap (distance-weighted centroid from player arrow)
        var destWeightSum: Float = 0
        var destWeightedX: Float = 0
        var destWeightedY: Float = 0
        var destHits = 0
        var yellowHits = 0, magentaHits = 0, greenHits = 0, cyanHits = 0

        var py = mmY1
        while py < mmY2 {
            let row = ptr + py * bpr
            let relY = Float(py - mmY1) / Float(mmH)
            let bandIdx: Int
            if relY >= 0.54 && relY < 0.72 { bandIdx = 0 }
            else if relY >= 0.34 && relY < 0.54 { bandIdx = 1 }
            else if relY >= 0.14 && relY < 0.34 { bandIdx = 2 }
            else { bandIdx = -1 }

            var px = mmX1
            while px < mmX2 {
                let off = px << 2
                let b = Int(row[off])
                let g = Int(row[off + 1])
                let r = Int(row[off + 2])
                mmTotal += 1

                // Fast integer color gates (Green, Cyan/Blue, Magenta, Yellow GTA 6 GPS lines & destination markers)
                let isGreenRoute = (g > 155 && r < 150 && (g - r) > 45 && (g - b) > -35)
                let isMagenta = (r > 155 && b > 140 && g < 110 && (r - g) > 55 && (b - g) > 45)
                let isCyanBlue = (b > 155 && g > 110 && r < 115 && (b - r) > 50)
                let isYellow = (r > 185 && g > 165 && b < 95 && (r - b) > 95)
                if isGreenRoute || isMagenta || isCyanBlue || isYellow {
                    if bandIdx >= 0 {
                        let fx = Float(px)
                        if bandIdx == 0 { bandSumX.0 += fx; bandCnt.0 += 1 }
                        else if bandIdx == 1 { bandSumX.1 += fx; bandCnt.1 += 1 }
                        else { bandSumX.2 += fx; bandCnt.2 += 1 }
                    }
                    // Accumulate destination vector from player arrow (dy > 0 = ahead/up on minimap)
                    let ndx = (Float(px) - anchorX) / halfMMW
                    let ndy = (anchorY - Float(py)) / halfMMH
                    let dist = hypot(ndx, ndy)
                    let wDist = 0.25 + dist * dist // emphasize far destination blip / route tip
                    destWeightedX += ndx * wDist
                    destWeightedY += ndy * wDist
                    destWeightSum += wDist
                    destHits += 1
                    if isYellow { yellowHits += 1 }
                    else if isMagenta { magentaHits += 1 }
                    else if isGreenRoute { greenHits += 1 }
                    else { cyanHits += 1 }
                }
                if r > 170 && g < 75 && b < 75 { redCnt += 1 }
                if b > 170 && r < 80 && g < 130 { blueCnt += 1 }
                px += mmStepX
            }
            py += mmStepY
        }

        let hasDest = destHits >= 4 && destWeightSum > 0.01
        let destX = hasDest ? (destWeightedX / destWeightSum) : 0
        let destY = hasDest ? (destWeightedY / destWeightSum) : 0
        let destDist = hasDest ? min(1.0, hypot(destX, destY)) : 0
        let destBearing: Float = hasDest ? (atan2(destX, destY) * 180.0 / Float.pi) : 0
        let destColor: String = {
            guard hasDest else { return "無" }
            let mx = max(yellowHits, max(magentaHits, max(greenHits, cyanHits)))
            if mx == yellowHits { return "任務黃" }
            if mx == magentaHits { return "導航紫" }
            if mx == greenHits { return "綠路線" }
            return "藍導航"
        }()
        let destSummary: String = {
            guard hasDest else { return "無導航目標" }
            if destDist < 0.18 { return "\(destColor) • 已接近目的地" }
            let distTag = destDist >= 0.72 ? "遠(邊緣)" : (destDist >= 0.40 ? "中距" : "近距")
            let dirTag: String
            if abs(destBearing) <= 20 { dirTag = "正前方" }
            else if destBearing > 20 && destBearing <= 70 { dirTag = String(format: "右前方 %+.0f°", destBearing) }
            else if destBearing < -20 && destBearing >= -70 { dirTag = String(format: "左前方 %+.0f°", destBearing) }
            else if destBearing > 70 && destBearing <= 125 { dirTag = String(format: "正右方 %+.0f°", destBearing) }
            else if destBearing < -70 && destBearing >= -125 { dirTag = String(format: "正左方 %+.0f°", destBearing) }
            else { dirTag = String(format: "後方需掉頭 %+.0f°", destBearing) }
            return "\(destColor) • \(dirTag) (\(distTag))"
        }()

        let minPx = 3
        let v0 = bandCnt.0 >= minPx ? min(1, max(-1, (bandSumX.0 / Float(bandCnt.0) - anchorX) / halfMMW)) : Float.nan
        let v1 = bandCnt.1 >= minPx ? min(1, max(-1, (bandSumX.1 / Float(bandCnt.1) - anchorX) / halfMMW)) : Float.nan
        let v2 = bandCnt.2 >= minPx ? min(1, max(-1, (bandSumX.2 / Float(bandCnt.2) - anchorX) / halfMMW)) : Float.nan
        let validBands = (v0.isFinite ? 1 : 0) + (v1.isFinite ? 1 : 0) + (v2.isFinite ? 1 : 0)
        let hasRoute = validBands > 0
        let routeConf = Float(validBands) / 3.0
        let fallbackDx = v0.isFinite ? v0 : (v1.isFinite ? v1 : (v2.isFinite ? v2 : 0))
        let dxNear = v0.isFinite ? v0 : fallbackDx
        let dxMid = v1.isFinite ? v1 : (v0.isFinite ? v0 : fallbackDx)
        let dxFar = v2.isFinite ? v2 : dxMid
        let headingErr: Float = validBands >= 2
            ? atan2(dxFar - dxNear, 0.55)
            : (hasRoute ? atan2(dxNear, 0.5) : 0)

        let mmArea = max(1, mmTotal)
        let wantedAlert = (Float(redCnt) / Float(mmArea) >= 0.015) && (Float(blueCnt) / Float(mmArea) >= 0.015)

        // 3. Forward Road Corridor: 3-zone openness + frontBlockScore + asphalt roadCenterOffset (<0.05ms)
        let fX1 = Int(Float(w) * 0.20)
        let fX2 = Int(Float(w) * 0.80)
        let fY1 = Int(Float(h) * 0.36)
        let fY2 = Int(Float(h) * 0.68)
        let fW = max(1, fX2 - fX1)
        let fH = max(1, fY2 - fY1)
        let fStepX = max(1, fW / 36)
        let fStepY = max(1, fH / 20)

        var edgeL = 0, cntL = 0
        var edgeC = 0, cntC = 0
        var edgeR = 0, cntR = 0
        var roadSumX: Float = 0
        var roadCnt = 0
        var roadTotal = 0

        let third1 = fX1 + fW / 3
        let third2 = fX1 + (fW * 2) / 3
        let fMidX = Float(fX1) + Float(fW) * 0.5
        let fHalfW = max(1.0, Float(fW) * 0.5)

        py = fY1
        while py < fY2 {
            let row = ptr + py * bpr
            var prevGray = -1
            var px = fX1
            while px < fX2 {
                let off = px << 2
                let b = Int(row[off])
                let g = Int(row[off + 1])
                let r = Int(row[off + 2])
                let gray = (r * 77 + g * 150 + b * 29) >> 8
                let isEdge = (prevGray >= 0 && abs(gray - prevGray) > 22) ? 1 : 0
                prevGray = gray

                if px < third1 { edgeL += isEdge; cntL += 1 }
                else if px < third2 { edgeC += isEdge; cntC += 1 }
                else { edgeR += isEdge; cntR += 1 }

                // Low-saturation mid-gray asphalt pixel check
                let mx = max(r, max(g, b))
                let mn = min(r, min(g, b))
                roadTotal += 1
                if (mx - mn) < 34 && gray > 28 && gray < 175 {
                    roadSumX += (Float(px) - fMidX) / fHalfW
                    roadCnt += 1
                }
                px += fStepX
            }
            py += fStepY
        }

        let rateL = Float(edgeL) / Float(max(1, cntL))
        let rateC = Float(edgeC) / Float(max(1, cntC))
        let rateR = Float(edgeR) / Float(max(1, cntR))
        let leftOpen = min(1, max(0, 1.0 - max(0, (rateL - 0.08) / 0.34)))
        let centerOpen = min(1, max(0, 1.0 - max(0, (rateC - 0.08) / 0.34)))
        let rightOpen = min(1, max(0, 1.0 - max(0, (rateR - 0.08) / 0.34)))
        let frontBlock = min(1, max(0, max(0, (rateC - 0.12) / 0.30)))
        let roadOffset: Float = roadCnt >= 18
            ? min(1, max(-1, roadSumX / Float(roadCnt)))
            : min(1, max(-1, (rightOpen - leftOpen) * 0.85))
        let asphaltRatio = Float(roadCnt) / Float(max(1, roadTotal))

        // 4. Ego-vehicle lower-center horizontal symmetry + top red combat vignette (<0.02ms)
        let bX1 = Int(Float(w) * 0.28)
        let bX2 = Int(Float(w) * 0.72)
        let bY1 = Int(Float(h) * 0.62)
        let bY2 = Int(Float(h) * 0.92)
        let bW = max(2, bX2 - bX1)
        let bStepX = max(1, bW / 20)
        let bStepY = max(1, (bY2 - bY1) / 10)
        var symDiffSum = 0
        var symCnt = 0
        py = bY1
        while py < bY2 {
            let row = ptr + py * bpr
            var dx = 0
            while dx < bW / 2 {
                let offL = (bX1 + dx) << 2
                let offR = (bX2 - 1 - dx) << 2
                let gL = (Int(row[offL + 2]) * 77 + Int(row[offL + 1]) * 150 + Int(row[offL]) * 29) >> 8
                let gR = (Int(row[offR + 2]) * 77 + Int(row[offR + 1]) * 150 + Int(row[offR]) * 29) >> 8
                symDiffSum += abs(gL - gR)
                symCnt += 1
                dx += bStepX
            }
            py += bStepY
        }
        let symMean = Float(symDiffSum) / Float(max(1, symCnt) * 255)
        let symmetry = min(1, max(0, 1.0 - symMean * 3.2))
        let egoVehicleScore = min(1, max(0, 0.55 * symmetry + 0.45 * min(1.0, asphaltRatio * 1.8)))

        // Top border red vignette for combat damage cue
        let topH = max(2, Int(Float(h) * 0.06))
        var redVig = 0
        var topCnt = 0
        let tStepX = max(1, w / 32)
        for ty in stride(from: 0, to: topH, by: max(1, topH / 4)) {
            let row = ptr + ty * bpr
            for tx in stride(from: 0, to: w, by: tStepX) {
                let off = tx << 2
                let b = Int(row[off])
                let g = Int(row[off + 1])
                let r = Int(row[off + 2])
                if (r - ((g + b) >> 1)) > 56 { redVig += 1 }
                topCnt += 1
            }
        }
        let vigScore = min(1, max(0, (Float(redVig) / Float(max(1, topCnt))) * 4.0))
        let combatCue = min(1, max(0, vigScore * 0.7 + (wantedAlert ? 0.3 : 0.0)))

        let micros = (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
        var st = SwiftSceneState()
        st.routeDxNear = dxNear
        st.routeDxMid = dxMid
        st.routeDxFar = dxFar
        st.routeHeadingErr = headingErr
        st.hasActiveRoute = hasRoute
        st.routeConfidence = routeConf
        st.wantedAlert = wantedAlert
        st.motionEnergy = motionEnergy
        st.frontBlockScore = frontBlock
        st.goalMaxSpeed = goalMaxSpeed
        st.roadCenterOffset = roadOffset
        st.leftOpen = leftOpen
        st.centerOpen = centerOpen
        st.rightOpen = rightOpen
        st.egoVehicleScore = egoVehicleScore
        st.combatCueScore = combatCue
        st.flowVx = flowVx
        st.flowDiv = flowDiv
        st.stuckSeconds = stuckSeconds
        st.extractMicros = micros
        st.hasDestination = hasDest
        st.destBearingDeg = destBearing
        st.destDistanceNorm = destDist
        st.destColorType = destColor
        st.destSummaryZh = destSummary
        return st
    }
}

/// Pure Swift System 0 Mode Judge + Multi-Mode Controller (<0.01ms per frame).
public final class SwiftSystem0Engine: @unchecked Sendable {
    private let lock = NSLock()
    private let extractor = SwiftFastFrameExtractor()
    private var genome = SwiftS0Genome()
    private var classes: [String] = ["combat", "driving", "on_foot"]
    private var judgeWeights: [[Float]] = [
        [-0.169071, 0.063343, 0.118439],
        [0.082997, -0.176946, 0.069679],
        [-0.276547, 0.238571, 0.114005],
        [0.204324, -0.367248, 0.129404],
        [0.488851, 1.29329, -1.329881],
        [1.36334, -0.057332, -1.435326],
        [0.0, 0.0, 0.0],
        [-10.313738, -0.670074, 11.425454],
        [3.352304, 2.562001, -4.719294],
        [0.0, 0.0, 0.0],
        [-1.006327, -1.430671, 1.816535],
        [0.525012, -0.333635, -0.19076],
        [3.522778, -0.76005, -2.134308],
        [-0.212656, 0.142763, 0.052618],
        [0.801957, -1.073986, -0.017188],
        [16.061272, -15.863766, -10.611731],
        [0.664976, -0.220858, -0.444328],
        [-1.534895, -0.082161, 1.55285],
    ]
    private var judgeBias: [Float] = [-4.464303, 1.426913, 1.643461]

    private var prevErr: Float = 0
    private var prevSteer: Float = 0
    private var prevRx: Float = 0
    private var reverseSteps: Int = 0
    private var reverseCooldownSteps: Int = 0
    private var reverseSign: Float = -1.0
    private var strafePhase: Int = 0
    private var stabilizedMode: String = "on_foot"
    private var stabilizedConf: Float = 0.65
    private var pendingModeCandidate: String = ""
    private var pendingModeStreak: Int = 0
    private var _lastState: SwiftSceneState = .empty
    private var _lastOutput: SwiftS0Output = SwiftS0Output()

    public var lastState: SwiftSceneState {
        lock.withLock { _lastState }
    }

    public var lastOutput: SwiftS0Output {
        lock.withLock { _lastOutput }
    }

    public init(modelURL: URL? = nil) {
        if let url = modelURL {
            _ = loadArtifact(from: url)
        }
    }

    public func reset() {
        lock.withLock {
            extractor.reset()
            prevErr = 0
            prevSteer = 0
            prevRx = 0
            reverseSteps = 0
            strafePhase = 0
        }
    }

    @discardableResult
    public func loadArtifact(from url: URL) -> Bool {
        guard let data = try? Data(contentsOf: url),
              let art = try? JSONDecoder().decode(SwiftS0ModelArtifact.self, from: data) else {
            return false
        }
        lock.withLock {
            self.genome = art.genome
            self.classes = art.classes
            self.judgeWeights = art.judgeWeights
            self.judgeBias = art.judgeBias
        }
        return true
    }

    public func updateArtifact(_ art: SwiftS0ModelArtifact) {
        lock.withLock {
            self.genome = art.genome
            self.classes = art.classes
            self.judgeWeights = art.judgeWeights
            self.judgeBias = art.judgeBias
        }
    }

    /// Full zero-copy frame -> 18-dim SceneState -> Mode Judge -> DualSense Action in <0.2ms!
    public func step(
        pixelBuffer: CVPixelBuffer,
        dt: Float = 1.0 / 60.0,
        goalSkill: String = "follow",
        goalMaxSpeed: Float = 1.0,
        cvModeHint: String = "unknown",
        hasProtagonistHint: Bool = false,
        qteActiveHint: Bool = false
    ) -> (state: SwiftSceneState, output: SwiftS0Output) {
        lock.withLock {
            let st = extractor.extract(pixelBuffer: pixelBuffer, dt: dt, goalMaxSpeed: goalMaxSpeed)
            // Ultra-fast (<0.04ms) pure-CV QTE & Menu probe directly inside System 0
            let fastCVState = Self.detectMenuOrQTECV(pixelBuffer: pixelBuffer)
            let out: SwiftS0Output
            if qteActiveHint {
                stabilizedMode = "qte"
                stabilizedConf = 0.96
                pendingModeCandidate = ""
                pendingModeStreak = 0
                out = SwiftS0Output(
                    steer: 0, leftY: 0, rightX: 0, throttle: 0, brake: 0,
                    mode: "qte",
                    modeConfidence: 0.96,
                    canBypassVLM: true,
                    extractMicros: st.extractMicros,
                    inferMicros: 1.0
                )
            } else if let fastCVState {
                stabilizedMode = fastCVState.mode
                stabilizedConf = fastCVState.confidence
                pendingModeCandidate = ""
                pendingModeStreak = 0
                out = SwiftS0Output(
                    steer: 0, leftY: 0, rightX: 0, throttle: 0, brake: 0,
                    mode: fastCVState.mode,
                    modeConfidence: fastCVState.confidence,
                    canBypassVLM: true,
                    extractMicros: st.extractMicros,
                    inferMicros: fastCVState.micros
                )
            } else {
                out = inferLocked(
                    state: st,
                    goalSkill: goalSkill,
                    cvModeHint: cvModeHint,
                    hasProtagonistHint: hasProtagonistHint,
                    qteActiveHint: qteActiveHint
                )
            }
            _lastState = st
            _lastOutput = out
            return (st, out)
        }
    }

    /// Sparse pure-CV (<0.04ms) detector for GTA 6 QTE pink/red prompts (`qte_cv`) and purple/sidebar menus (`menu_cv`).
    private static func detectMenuOrQTECV(pixelBuffer pb: CVPixelBuffer) -> (mode: String, confidence: Float, micros: Double)? {
        let t0 = CFAbsoluteTimeGetCurrent()
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        let isRGBA = (fmt == kCVPixelFormatType_32RGBA)
        guard isBGRA || isRGBA else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        guard w >= 64, h >= 36 else { return nil }
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        @inline(__always)
        func sample(_ nx: Double, _ ny: Double) -> (r: Int, g: Int, b: Int) {
            let px = max(0, min(w - 1, Int((nx * Double(w - 1)).rounded())))
            let py = max(0, min(h - 1, Int((ny * Double(h - 1)).rounded())))
            let off = py * bpr + px * 4
            return isBGRA ? (Int(ptr[off + 2]), Int(ptr[off + 1]), Int(ptr[off])) : (Int(ptr[off]), Int(ptr[off + 1]), Int(ptr[off + 2]))
        }

        // 1. QTE CV: Pink Square button prompt OR red lockpick ring in prompt ROI (x: 0.45..0.88, y: 0.54..0.90)
        var pinkHits = 0
        var redHits = 0
        let qteGrid = 36
        for gy in 0..<6 {
            let ny = 0.54 + (Double(gy) / 5.0) * 0.36
            for gx in 0..<6 {
                let nx = 0.45 + (Double(gx) / 5.0) * 0.43
                let c = sample(nx, ny)
                if c.r >= 185 && c.b >= 135 && c.g <= 125 && (c.r - c.g) >= 75 {
                    pinkHits += 1
                } else if c.r >= 185 && c.g <= 65 && c.b <= 65 {
                    redHits += 1
                }
            }
        }
        if Double(pinkHits) / Double(qteGrid) >= 0.08 || Double(redHits) / Double(qteGrid) >= 0.08 {
            return ("qte_cv", 0.94, (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
        }

        // 2. Menu CV: GTA 6 Vice City purple/magenta menu backdrop across 24 grid points
        var purpleHits = 0
        let menuGrid = 24
        for gy in 0..<4 {
            let ny = 0.14 + (Double(gy) / 3.0) * 0.72
            for gx in 0..<6 {
                let nx = 0.08 + (Double(gx) / 5.0) * 0.84
                let c = sample(nx, ny)
                if c.r >= 70 && c.b >= 68 && (c.r - c.g) >= 18 && (c.b - c.g) >= 10 && abs(c.r - c.b) <= 80 {
                    purpleHits += 1
                }
            }
        }
        if (purpleHits * 100 / menuGrid) >= 45 {
            return ("menu_cv", 0.92, (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
        }
        return nil
    }

    /// Runs 5 deterministic preset CV scenarios (`driving`, `on_foot`, `menu_cv`, `qte_cv`, `stuck`)
    /// to verify System 0 triggers every branch as designed—even rare ones that seldom appear in short logs!
    public static func runPresetScenarioSelfTest() -> [String: Any] {
        func makePixelBuffer(width: Int = 320, height: Int = 180, fill: (Int, Int) -> (UInt8, UInt8, UInt8)) -> CVPixelBuffer? {
            var pb: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
            ]
            guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
                  let buf = pb else { return nil }
            CVPixelBufferLockBaseAddress(buf, [])
            if let base = CVPixelBufferGetBaseAddress(buf) {
                let bpr = CVPixelBufferGetBytesPerRow(buf)
                let ptr = base.assumingMemoryBound(to: UInt8.self)
                for y in 0..<height {
                    for x in 0..<width {
                        let (r, g, b) = fill(x, y)
                        let off = y * bpr + x * 4
                        ptr[off] = b; ptr[off + 1] = g; ptr[off + 2] = r; ptr[off + 3] = 255
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(buf, [])
            return buf
        }

        let engine = SwiftSystem0Engine()
        var results: [[String: Any]] = []
        var passed = 0

        // Preset 1: Driving (sky top + asphalt bottom + green GPS route in minimap)
        if let pb = makePixelBuffer(fill: { x, y in
            if x >= 8 && x <= 56 && y >= 148 && y <= 174 {
                return (x >= 28 && x <= 34) ? (30, 235, 160) : (30, 34, 40)
            }
            return y < 85 ? (120, 175, 230) : (62, 64, 68)
        }) {
            let (_, out) = engine.step(pixelBuffer: pb, dt: 0.033, cvModeHint: "driving")
            let ok = (out.mode == "driving")
            if ok { passed += 1 }
            results.append(["preset": "driving", "expected": "driving", "actual": out.mode, "conf": round(Double(out.modeConfidence)*100)/100, "us": Int((out.extractMicros + out.inferMicros).rounded()), "pass": ok])
        }

        // Preset 2: On-Foot (protagonist hint + sidewalk/building scene)
        if let pb = makePixelBuffer(fill: { x, y in
            return (x % 16 < 8) ? (145, 130, 118) : (95, 90, 88)
        }) {
            let (_, out) = engine.step(pixelBuffer: pb, dt: 0.033, cvModeHint: "on_foot", hasProtagonistHint: true)
            let ok = (out.mode == "on_foot")
            if ok { passed += 1 }
            results.append(["preset": "on_foot", "expected": "on_foot", "actual": out.mode, "conf": round(Double(out.modeConfidence)*100)/100, "us": Int((out.extractMicros + out.inferMicros).rounded()), "pass": ok])
        }

        // Preset 3: Menu CV (GTA 6 Vice City purple/magenta menu backdrop)
        if let pb = makePixelBuffer(fill: { _, _ in (135, 55, 130) }) {
            let (_, out) = engine.step(pixelBuffer: pb, dt: 0.033, cvModeHint: "unknown")
            let ok = (out.mode == "menu_cv")
            if ok { passed += 1 }
            results.append(["preset": "menu_cv", "expected": "menu_cv", "actual": out.mode, "conf": round(Double(out.modeConfidence)*100)/100, "us": Int((out.extractMicros + out.inferMicros).rounded()), "pass": ok])
        }

        // Preset 4: QTE CV (Pink □ prompt glow in lower-right prompt ROI)
        if let pb = makePixelBuffer(fill: { x, y in
            if x >= 165 && x <= 250 && y >= 105 && y <= 155 {
                return (245, 70, 175)
            }
            return (40, 44, 52)
        }) {
            let (_, out) = engine.step(pixelBuffer: pb, dt: 0.033, cvModeHint: "unknown")
            let ok = (out.mode == "qte_cv")
            if ok { passed += 1 }
            results.append(["preset": "qte_cv", "expected": "qte_cv", "actual": out.mode, "conf": round(Double(out.modeConfidence)*100)/100, "us": Int((out.extractMicros + out.inferMicros).rounded()), "pass": ok])
        }

        // Preset 5: Stuck Escape (3s of zero-motion identical frames while driving)
        if let pb = makePixelBuffer(fill: { _, y in y < 85 ? (110, 165, 220) : (58, 60, 64) }) {
            var lastOut = SwiftS0Output()
            let stuckEngine = SwiftSystem0Engine()
            for _ in 0..<24 {
                lastOut = stuckEngine.step(pixelBuffer: pb, dt: 0.25, cvModeHint: "driving").output
            }
            let ok = (lastOut.mode == "stuck")
            if ok { passed += 1 }
            results.append(["preset": "stuck", "expected": "stuck", "actual": lastOut.mode, "conf": round(Double(lastOut.modeConfidence)*100)/100, "us": Int((lastOut.extractMicros + lastOut.inferMicros).rounded()), "pass": ok])
        }

        return [
            "passed": passed,
            "total": results.count,
            "allPass": passed == results.count,
            "scenarios": results
        ]
    }

    private func stabilizeModeLocked(rawMode: String, rawConf: Float) -> (String, Float) {
        // Immediate switch for safety-critical QTE / combat or matching current stabilized mode
        if rawMode == "qte" || rawMode == "qte_cv" || rawMode == "combat" {
            stabilizedMode = rawMode
            stabilizedConf = rawConf
            pendingModeCandidate = ""
            pendingModeStreak = 0
            return (rawMode, rawConf)
        }
        if rawMode == stabilizedMode {
            stabilizedConf = stabilizedConf * 0.75 + rawConf * 0.25
            pendingModeCandidate = ""
            pendingModeStreak = 0
            return (stabilizedMode, stabilizedConf)
        }
        // Asymmetric hysteresis prevents driving <-> standby flicker:
        // switching into standby requires 24 frames (~0.40s); switching between driving/on_foot requires 15 frames (~0.25s).
        let requiredStreak = (rawMode == "standby") ? 24 : 15
        if rawMode == pendingModeCandidate {
            pendingModeStreak += 1
        } else {
            pendingModeCandidate = rawMode
            pendingModeStreak = 1
        }
        if pendingModeStreak >= requiredStreak {
            stabilizedMode = rawMode
            stabilizedConf = rawConf
            pendingModeCandidate = ""
            pendingModeStreak = 0
        }
        return (stabilizedMode, stabilizedConf)
    }

    private func predictModeLocked(
        feat: [Float],
        state: SwiftSceneState,
        cvModeHint: String = "unknown",
        hasProtagonistHint: Bool = false,
        qteActiveHint: Bool = false
    ) -> (String, Float) {
        if qteActiveHint {
            return stabilizeModeLocked(rawMode: "qte", rawConf: 0.96)
        }
        // Hard external perception priors from ANE/YOLO:
        // 1. Menus / cutscenes / PS5 overlays -> standby (zero sticks/triggers, never steer or brake!)
        if cvModeHint == "menu_or_cutscene" {
            return stabilizeModeLocked(rawMode: "standby", rawConf: 0.95)
        }
        // 2. Confirmed driving from ANE/YOLO -> driving (hysteresis prevents 1-frame flicker!)
        if cvModeHint == "driving" {
            return stabilizeModeLocked(rawMode: "driving", rawConf: 0.92)
        }
        // 3. Confirmed on-foot protagonist -> NEVER misclassify as "driving" (prevents L2 brake/aim stuck loop!)
        if cvModeHint == "on_foot" || hasProtagonistHint {
            if state.combatCueScore >= 0.68 || (state.wantedAlert && state.combatCueScore >= 0.55) {
                return stabilizeModeLocked(rawMode: "combat", rawConf: 0.80)
            }
            return stabilizeModeLocked(rawMode: "on_foot", rawConf: 0.90)
        }
        // Static / standby screen guard: require truly frozen screen (motion < 0.0010 sustained >= 4.0s)
        // so normal gameplay pauses / QTEs never flicker into standby!
        if state.motionEnergy < 0.0010 && state.stuckSeconds >= 4.0 && !state.hasActiveRoute && !state.hasDestination && state.combatCueScore < 0.25 {
            return stabilizeModeLocked(rawMode: "standby", rawConf: 0.88)
        }
        if !classes.isEmpty && judgeWeights.count == 18 && judgeBias.count == classes.count {
            var logits = [Float](repeating: 0, count: classes.count)
            var maxLogit: Float = -1e9
            for c in 0..<classes.count {
                var sum = judgeBias[c]
                for f in 0..<18 {
                    sum += feat[f] * judgeWeights[f][c]
                }
                logits[c] = sum
                if sum > maxLogit { maxLogit = sum }
            }
            var exps = [Float](repeating: 0, count: classes.count)
            var expSum: Float = 1e-8
            for c in 0..<classes.count {
                let e = exp((logits[c] - maxLogit) * 3.0)
                exps[c] = e
                expSum += e
            }
            var bestIdx = 0
            var bestProb: Float = 0
            for c in 0..<classes.count {
                let p = exps[c] / expSum
                if p > bestProb {
                    bestProb = p
                    bestIdx = c
                }
            }
            return stabilizeModeLocked(rawMode: classes[bestIdx], rawConf: bestProb)
        }
        // Conservative heuristic fallback: require strong lower-center vehicle symmetry (never classify on-foot GPS/walking as driving!)
        if state.combatCueScore >= 0.68 || (state.wantedAlert && state.combatCueScore >= 0.55) {
            return stabilizeModeLocked(rawMode: "combat", rawConf: 0.78)
        }
        if state.egoVehicleScore >= 0.58 && state.flowDiv >= 0.25 {
            return stabilizeModeLocked(rawMode: "driving", rawConf: 0.68)
        }
        return stabilizeModeLocked(rawMode: "on_foot", rawConf: 0.62)
    }

    private func inferLocked(
        state st: SwiftSceneState,
        goalSkill: String,
        cvModeHint: String = "unknown",
        hasProtagonistHint: Bool = false,
        qteActiveHint: Bool = false
    ) -> SwiftS0Output {
        let t0 = CFAbsoluteTimeGetCurrent()
        let g = genome
        let feat = st.toFeatureVector()
        let (mode, modeConf) = predictModeLocked(
            feat: feat,
            state: st,
            cvModeHint: cvModeHint,
            hasProtagonistHint: hasProtagonistHint,
            qteActiveHint: qteActiveHint
        )

        if mode == "standby" {
            return SwiftS0Output(steer: 0, leftY: 0, rightX: 0, throttle: 0, brake: 0, mode: "standby", modeConfidence: modeConf, canBypassVLM: false, extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
        }

        if goalSkill == "stop" {
            let stopBrake: Float = (mode == "driving") ? 0.88 : 0.0
            return SwiftS0Output(steer: 0, leftY: 0, rightX: 0, throttle: 0, brake: stopBrake, mode: mode, modeConfidence: modeConf, canBypassVLM: true, extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
        }

        // Stuck escape (driving) — with mandatory 2.5s forward-drive cooldown so newly boarded cars ALWAYS try R2 throttle!
        if mode == "driving" {
            if reverseCooldownSteps > 0 {
                reverseCooldownSteps -= 1
            }
            if reverseSteps > 0 {
                reverseSteps -= 1
                if reverseSteps == 0 {
                    reverseCooldownSteps = 150 // 2.5s @ 60Hz forward throttle window before allowing another reverse
                }
                return SwiftS0Output(steer: reverseSign * 0.80, leftY: 0, rightX: reverseSign * 0.25, throttle: 0, brake: 0.75, mode: "stuck", modeConfidence: 0.90, canBypassVLM: true, extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
            }
            if reverseCooldownSteps == 0 && st.stuckSeconds >= g.stuckSecThresh && st.motionEnergy < g.stuckMotionThresh {
                reverseSteps = 14
                reverseSign *= -1.0
                return SwiftS0Output(steer: reverseSign * 0.80, leftY: 0, rightX: reverseSign * 0.25, throttle: 0, brake: 0.75, mode: "stuck", modeConfidence: 0.90, canBypassVLM: true, extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)
            }
        }

        // On-Foot Exploration / Movement Branch (R2 = 0 and L2 = 0 ALWAYS!)
        if mode == "on_foot" {
            // Safe On-Foot Stuck Unstick (NEVER press L2 brake/aim or R2 shoot; strafe + walk forward + pan camera!)
            if st.stuckSeconds >= 2.2 && st.motionEnergy < 0.015 {
                strafePhase = (strafePhase + 1) % 60
                let side: Float = strafePhase < 30 ? 1.0 : -1.0
                return SwiftS0Output(
                    steer: side * 0.72, leftY: -0.58, rightX: side * 0.42, throttle: 0.0, brake: 0.0,
                    mode: "on_foot", modeConfidence: 0.88,
                    canBypassVLM: false,
                    extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
                )
            }
            let openBalance = st.rightOpen - st.leftOpen
            let ly: Float
            let lx: Float
            if st.frontBlockScore > 0.78 || st.centerOpen < 0.20 {
                // Brisk sidestep + forward push around obstacle (never crawl at -0.18!)
                ly = -0.48
                lx = min(0.85, max(-0.85, 0.78 * (openBalance >= 0 ? 1.0 : -1.0)))
            } else {
                // Brisk walking/jogging speed (-0.75..-0.88) so the protagonist rapidly reaches waypoints & vehicles!
                ly = min(-0.68, max(-0.88, -0.84 * max(0.75, st.centerOpen)))
                // Prioritize bottom-left minimap destination bearing when a waypoint/objective is active!
                let destTurn: Float = st.hasDestination ? min(1.0, max(-1.0, st.destBearingDeg / 60.0)) : 0.0
                let routeBias: Float = st.hasActiveRoute ? 0.50 * st.routeDxNear : (0.58 * destTurn)
                lx = min(0.80, max(-0.80, 0.42 * openBalance + 0.20 * st.roadCenterOffset + routeBias))
            }
            let destCamBias: Float = st.hasDestination ? min(0.45, max(-0.45, st.destBearingDeg / 95.0)) : 0.0
            let rawRx = 0.28 * openBalance + (st.hasDestination ? 0.55 * destCamBias : (st.hasActiveRoute ? 0.25 * st.routeDxNear : 0.0)) - 0.15 * st.flowVx
            let rx = min(0.45, max(-0.45, 0.45 * rawRx + 0.55 * prevRx))
            prevRx = rx
            return SwiftS0Output(
                steer: lx, leftY: ly, rightX: rx, throttle: 0.0, brake: 0.0,
                mode: "on_foot", modeConfidence: modeConf,
                canBypassVLM: modeConf >= 0.72 && st.frontBlockScore < 0.72,
                extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
            )
        }

        // Combat Reflex Branch (strictly gated on strong combat cue to prevent non-combat R2 D4 fires)
        if mode == "combat" {
            strafePhase = (strafePhase + 1) % 40
            let strafeDir: Float = strafePhase < 20 ? 1.0 : -1.0
            let openBias = st.rightOpen - st.leftOpen
            let lx = min(0.85, max(-0.85, g.combatStrafeGain * strafeDir * 0.4 + 0.5 * openBias))
            let ly = min(0.60, max(-0.80, st.centerOpen > 0.45 ? -g.combatForwardBias : 0.25))
            let rx = min(0.75, max(-0.75, g.combatRxGain * (st.roadCenterOffset - 0.5 * st.flowVx)))
            let strongCombatEvidence = st.combatCueScore >= 0.65 || (st.wantedAlert && st.combatCueScore >= 0.52)
            let r2: Float = (strongCombatEvidence && modeConf >= 0.72 && st.frontBlockScore < 0.78) ? 0.75 : 0.0
            let l2: Float = (strongCombatEvidence && modeConf >= 0.65) ? 0.80 : 0.0
            return SwiftS0Output(
                steer: lx, leftY: ly, rightX: rx, throttle: r2, brake: l2,
                mode: "combat", modeConfidence: modeConf, canBypassVLM: modeConf >= 0.72,
                extractMicros: st.extractMicros, inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
            )
        }

        // Driving Branch: GPS route + drivable asphalt corridor + 3-zone openness + active R-stick camera alignment
        let curvature = abs(st.routeDxFar - st.routeDxNear)
        let openBalance = st.rightOpen - st.leftOpen
        let rawSteer: Float
        if st.hasActiveRoute {
            let latErr = 0.50 * st.routeDxNear + 0.30 * st.routeDxMid + 0.20 * st.routeDxFar
            let shaped = abs(latErr) < g.deadzone ? latErr * 0.5 : latErr
            let dErr = latErr - prevErr
            prevErr = latErr
            rawSteer = g.kpRoute * shaped
                + g.kpHeading * sin(st.routeHeadingErr)
                + g.kdSteer * dErr
                + 0.22 * g.kpRoadOffset * st.roadCenterOffset
                + 0.20 * g.kpOpenBalance * openBalance
        } else {
            let destSteerBias: Float = st.hasDestination ? min(0.85, max(-0.85, st.destBearingDeg / 75.0)) : 0.0
            let latErr = st.roadCenterOffset
            let dErr = latErr - prevErr
            prevErr = latErr
            rawSteer = g.kpRoadOffset * latErr + g.kpOpenBalance * openBalance + 0.45 * destSteerBias + 0.5 * g.kdSteer * dErr
        }

        let steer = min(1.0, max(-1.0, g.steerEma * rawSteer + (1.0 - g.steerEma) * prevSteer))
        prevSteer = steer

        let rawRx = g.rxSteerGain * steer - g.rxFlowDamp * st.flowVx
        let rightX = min(0.75, max(-0.75, 0.65 * rawRx + 0.35 * prevRx))
        prevRx = rightX

        let turnSev = max(curvature, max(abs(steer), abs(st.roadCenterOffset) * 0.65))
        var maxSpd = min(1.0, max(0.15, st.goalMaxSpeed))
        if goalSkill == "slow" { maxSpd = min(maxSpd, 0.42) }

        var throttle = max(g.minCruiseThrottle, g.baseThrottle - g.turnThrottleDrop * turnSev) * maxSpd
        var brake: Float = 0
        if turnSev > 0.72 {
            throttle *= 0.35
            brake = min(0.55, (turnSev - 0.65) * 1.1)
        }
        if st.frontBlockScore > g.blockBrakeThresh {
            throttle = 0
            brake = max(brake, min(0.90, (st.frontBlockScore - g.blockBrakeThresh + 0.08) * g.blockBrakeGain))
        } else if st.frontBlockScore > g.blockBrakeThresh - 0.22 {
            throttle *= max(0.30, 1.0 - (st.frontBlockScore - (g.blockBrakeThresh - 0.22)) * 1.5)
        }

        return SwiftS0Output(
            steer: steer,
            leftY: 0,
            rightX: rightX,
            throttle: min(1.0, max(0.0, throttle)),
            brake: min(1.0, max(0.0, brake)),
            mode: mode,
            modeConfidence: modeConf,
            canBypassVLM: modeConf >= 0.68 && st.frontBlockScore < 0.75,
            extractMicros: st.extractMicros,
            inferMicros: (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
        )
    }
}

/// 100% Pure Swift Video -> System 0 Distiller (Hardware AVAssetReader + Ridge Regression + Evolution).
/// Zero Python, zero OpenCV, runs directly in-process on `datasets/*/frames.mp4` + `actions.jsonl`.
public enum SwiftVideoDistiller {
    private struct ActionRow: Decodable {
        let frameIndex: Int?
        let action: [Float]?
        let humanTakeover: Bool?
    }

    private struct EpisodeMeta: Decodable {
        let category: String?
        let fps: Double?
    }

    public static func distillFromDatasets(
        datasetsDirectory: URL,
        outputArtifactURL: URL,
        rounds: Int = 36
    ) async throws -> SwiftS0ModelArtifact {
        let fm = FileManager.default
        let subs = try fm.contentsOfDirectory(at: datasetsDirectory, includingPropertiesForKeys: nil)
            .filter { !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        var allFeatures: [[Float]] = []
        var allNextFeatures: [[Float]] = []
        var allActions: [[Float]] = []
        var allHuman: [Bool] = []
        var allCategories: [String] = []
        var allEpIds: [Int] = []
        var totalExtractMicros: Double = 0
        var totalExtractedFrames: Int = 0
        var usedEpisodes = 0

        let extractor = SwiftFastFrameExtractor()

        for (epIdx, epDir) in subs.enumerated() {
            let mp4URL = epDir.appendingPathComponent("frames.mp4")
            let jsonlURL = epDir.appendingPathComponent("actions.jsonl")
            guard fm.fileExists(atPath: mp4URL.path), fm.fileExists(atPath: jsonlURL.path) else { continue }

            let metaURL = epDir.appendingPathComponent("meta.json")
            let meta = (try? Data(contentsOf: metaURL)).flatMap { try? JSONDecoder().decode(EpisodeMeta.self, from: $0) }
            let category = meta?.category ?? "driving"
            let dt = Float(1.0 / max(10.0, meta?.fps ?? 30.0))

            // Load actions.jsonl indexed by frameIndex
            var actionsByIdx: [Int: ([Float], Bool)] = [:]
            if let text = try? String(contentsOf: jsonlURL, encoding: .utf8) {
                let dec = JSONDecoder()
                var fallbackIdx = 0
                for line in text.split(separator: "\n") {
                    guard let d = line.data(using: .utf8),
                          let row = try? dec.decode(ActionRow.self, from: d) else { continue }
                    let idx = row.frameIndex ?? fallbackIdx
                    fallbackIdx += 1
                    var vec = [Float](repeating: 0, count: 6)
                    if let a = row.action {
                        for k in 0..<min(6, a.count) { vec[k] = a[k] }
                    }
                    actionsByIdx[idx] = (vec, row.humanTakeover ?? false)
                }
            }

            // Hardware-accelerated AVAssetReader decode straight to BGRA CVPixelBuffer
            let asset = AVURLAsset(url: mp4URL)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { continue }
            let reader = try AVAssetReader(asset: asset)
            let outputSettings: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else { continue }
            reader.add(output)
            reader.startReading()

            extractor.reset()
            var epFeats: [[Float]] = []
            var epActs: [[Float]] = []
            var epHum: [Bool] = []
            var fIdx = 0

            while let sample = output.copyNextSampleBuffer() {
                if let pb = CMSampleBufferGetImageBuffer(sample), let entry = actionsByIdx[fIdx] {
                    let st = extractor.extract(pixelBuffer: pb, dt: dt)
                    totalExtractMicros += st.extractMicros
                    totalExtractedFrames += 1
                    epFeats.append(st.toFeatureVector())
                    epActs.append(entry.0)
                    epHum.append(entry.1)
                }
                fIdx += 1
            }

            if epFeats.count >= 2 {
                usedEpisodes += 1
                for i in 0..<(epFeats.count - 1) {
                    allFeatures.append(epFeats[i])
                    allNextFeatures.append(epFeats[i + 1])
                    allActions.append(epActs[i])
                    allHuman.append(epHum[i])
                    allCategories.append(category)
                    allEpIds.append(epIdx)
                }
            }
        }

        guard !allFeatures.isEmpty else {
            throw NSError(domain: "SwiftVideoDistiller", code: 1, userInfo: [NSLocalizedDescriptionKey: "資料夾內找不到可蒸餾的 MP4 錄影片段"])
        }

        // 1. Fit pure-Swift class-balanced Ridge Mode Judge (18 -> C)
        let classes = Array(Set(allCategories)).sorted()
        let (judgeW, judgeB, modeAcc) = fitModeJudge(features: allFeatures, categories: allCategories, classes: classes)

        // 2. Fit lightweight pure-Swift closed-loop dynamics model (s_t, a_t) -> delta(s_{t+1})
        let (dynW, dynB) = fitDynamics(features: allFeatures, actions: allActions, nextFeatures: allNextFeatures)

        // 3. Evaluate baseline genome vs evolved System 0 candidates
        let baselineGenome = SwiftS0Genome()
        let baseEval = evaluateGenome(
            baselineGenome,
            classes: classes, judgeW: judgeW, judgeB: judgeB,
            dynW: dynW, dynB: dynB,
            features: allFeatures, actions: allActions, human: allHuman, categories: allCategories, epIds: allEpIds
        )

        var bestGenome = baselineGenome
        var bestEval = baseEval
        var rng = SystemRandomNumberGenerator()

        for r in 1...max(8, rounds) {
            let scale: Float = (r % 8 == 0) ? 0.25 : max(0.06, 0.20 * (1.0 - Float(r) / Float(rounds + 4)))
            let cand = mutateGenome(bestGenome, scale: scale, rng: &rng)
            let candEval = evaluateGenome(
                cand,
                classes: classes, judgeW: judgeW, judgeB: judgeB,
                dynW: dynW, dynB: dynB,
                features: allFeatures, actions: allActions, human: allHuman, categories: allCategories, epIds: allEpIds
            )
            if candEval.combined > bestEval.combined {
                bestGenome = cand
                bestEval = candEval
            }
        }

        let df = ISO8601DateFormatter()
        let artifact = SwiftS0ModelArtifact(
            timestamp: df.string(from: Date()),
            transitions: allFeatures.count,
            episodes: usedEpisodes,
            classes: classes,
            judgeWeights: judgeW,
            judgeBias: judgeB,
            genome: bestGenome,
            baselineScore: (baseEval.combined * 10000).rounded() / 10000,
            distilledScore: (bestEval.combined * 10000).rounded() / 10000,
            simScore: (bestEval.sim * 10000).rounded() / 10000,
            modeAccuracy: (modeAcc * 10000).rounded() / 10000,
            meanExtractMicros: (totalExtractMicros / Double(max(1, totalExtractedFrames)) * 10).rounded() / 10,
            p99InferMicros: (bestEval.p99Micros * 10).rounded() / 10
        )

        try fm.createDirectory(at: outputArtifactURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(artifact).write(to: outputArtifactURL, options: .atomic)
        return artifact
    }

    // MARK: - Pure Swift Linear Algebra (Ridge Normal Equations via Gauss-Jordan)

    private static func solveLinearSystem(_ aIn: [[Double]], _ bIn: [[Double]]) -> [[Double]] {
        let n = aIn.count
        let m = bIn[0].count
        var a = aIn
        var b = bIn
        for i in 0..<n {
            var pivot = i
            for r in (i + 1)..<n {
                if abs(a[r][i]) > abs(a[pivot][i]) { pivot = r }
            }
            if pivot != i {
                a.swapAt(i, pivot)
                b.swapAt(i, pivot)
            }
            let diag = abs(a[i][i]) > 1e-12 ? a[i][i] : 1e-12
            for j in i..<n { a[i][j] /= diag }
            for k in 0..<m { b[i][k] /= diag }
            for r in 0..<n where r != i {
                let factor = a[r][i]
                if abs(factor) < 1e-15 { continue }
                for j in i..<n { a[r][j] -= factor * a[i][j] }
                for k in 0..<m { b[r][k] -= factor * b[i][k] }
            }
        }
        return b
    }

    private static func fitModeJudge(features: [[Float]], categories: [String], classes: [String]) -> ([[Float]], [Float], Double) {
        let cCount = max(1, classes.count)
        let d = 19 // 18 features + bias
        if classes.count < 2 {
            return (Array(repeating: Array(repeating: 0, count: cCount), count: 18), Array(repeating: 0, count: cCount), 1.0)
        }
        var counts = [Double](repeating: 1.0, count: cCount)
        var labels = [Int](repeating: 0, count: categories.count)
        for (i, cat) in categories.enumerated() {
            let idx = classes.firstIndex(of: cat) ?? 0
            labels[i] = idx
            counts[idx] += 1.0
        }
        var xtx = Array(repeating: Array(repeating: 0.0, count: d), count: d)
        var xty = Array(repeating: Array(repeating: 0.0, count: cCount), count: d)
        let total = Double(categories.count)

        for i in 0..<features.count {
            let cls = labels[i]
            let w = total / (Double(cCount) * counts[cls])
            var row = [Double](repeating: 1.0, count: d)
            for j in 0..<18 { row[j] = Double(features[i][j]) }
            for r in 0..<d {
                let wr = w * row[r]
                xty[r][cls] += wr
                for c in r..<d {
                    xtx[r][c] += wr * row[c]
                }
            }
        }
        for r in 0..<d {
            for c in 0..<r { xtx[r][c] = xtx[c][r] }
            xtx[r][r] += (r < 18 ? 5.0 : 1e-4)
        }
        let sol = solveLinearSystem(xtx, xty)
        var weights = Array(repeating: Array(repeating: Float(0), count: cCount), count: 18)
        for r in 0..<18 {
            for c in 0..<cCount { weights[r][c] = Float(sol[r][c]) }
        }
        let bias = (0..<cCount).map { Float(sol[18][$0]) }

        var hits = 0
        for i in 0..<features.count {
            var bestC = 0
            var bestV: Float = -1e9
            for c in 0..<cCount {
                var s = bias[c]
                for f in 0..<18 { s += features[i][f] * weights[f][c] }
                if s > bestV { bestV = s; bestC = c }
            }
            if bestC == labels[i] { hits += 1 }
        }
        return (weights, bias, Double(hits) / Double(max(1, features.count)))
    }

    private static func fitDynamics(features: [[Float]], actions: [[Float]], nextFeatures: [[Float]]) -> ([[Float]], [Float]) {
        // Input: 18 state + 6 continuous action + 1 bias = 25 -> 18 delta state
        let dIn = 25
        var xtx = Array(repeating: Array(repeating: 0.0, count: dIn), count: dIn)
        var xty = Array(repeating: Array(repeating: 0.0, count: 18), count: dIn)
        let strideStep = max(1, features.count / 2500)

        for i in stride(from: 0, to: features.count, by: strideStep) {
            var row = [Double](repeating: 1.0, count: dIn)
            for j in 0..<18 { row[j] = Double(features[i][j]) }
            for j in 0..<6 { row[18 + j] = Double(actions[i][j]) }
            for r in 0..<dIn {
                let xr = row[r]
                for k in 0..<18 {
                    xty[r][k] += xr * Double(nextFeatures[i][k] - features[i][k])
                }
                for c in r..<dIn {
                    xtx[r][c] += xr * row[c]
                }
            }
        }
        for r in 0..<dIn {
            for c in 0..<r { xtx[r][c] = xtx[c][r] }
            xtx[r][r] += (r < 24 ? 12.0 : 1e-4)
        }
        let sol = solveLinearSystem(xtx, xty)
        var w = Array(repeating: Array(repeating: Float(0), count: 18), count: 24)
        for r in 0..<24 {
            for k in 0..<18 { w[r][k] = Float(sol[r][k]) }
        }
        let b = (0..<18).map { Float(sol[24][$0]) }
        return (w, b)
    }

    private static func evaluateGenome(
        _ genome: SwiftS0Genome,
        classes: [String], judgeW: [[Float]], judgeB: [Float],
        dynW: [[Float]], dynB: [Float],
        features: [[Float]], actions: [[Float]], human: [Bool], categories: [String], epIds: [Int]
    ) -> (combined: Double, replay: Double, sim: Double, p99Micros: Double) {
        let engine = SwiftSystem0Engine()
        engine.updateArtifact(SwiftS0ModelArtifact(
            timestamp: "", transitions: 0, episodes: 0,
            classes: classes, judgeWeights: judgeW, judgeBias: judgeB,
            genome: genome, baselineScore: 0, distilledScore: 0, simScore: 0, modeAccuracy: 0,
            meanExtractMicros: 0, p99InferMicros: 0
        ))

        let strideStep = max(1, features.count / 1800)
        var steerErr: Double = 0, thrErr: Double = 0, brkErr: Double = 0, rxErr: Double = 0
        var humCnt = 0
        var jerkSum: Double = 0
        var jerkCnt = 0
        var prevSteer: Float = 0
        var prevEp = -1
        var modeHits = 0
        var totalEval = 0
        var micros: [Double] = []
        micros.reserveCapacity(2000)

        for i in stride(from: 0, to: features.count, by: strideStep) {
            if epIds[i] != prevEp {
                engine.reset()
                prevEp = epIds[i]
                prevSteer = 0
            }
            let st = SwiftSceneState.fromFeatureVector(features[i])
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = runOfflineInfer(engine: engine, state: st)
            micros.append((CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0)

            if human[i] {
                let gt = actions[i]
                steerErr += Double(abs(out.steer - gt[0]))
                rxErr += Double(abs(out.rightX - gt[2]))
                thrErr += Double(abs(out.throttle - gt[4]))
                brkErr += Double(abs(out.brake - gt[5]))
                humCnt += 1
            }
            if totalEval > 0 {
                jerkSum += Double(abs(out.steer - prevSteer))
                jerkCnt += 1
            }
            prevSteer = out.steer
            if out.mode == categories[i] { modeHits += 1 }
            totalEval += 1
        }

        let invH = 1.0 / Double(max(1, humCnt))
        let replayLoss = 0.42 * steerErr * invH + 0.24 * thrErr * invH + 0.14 * brkErr * invH + 0.12 * rxErr * invH + 0.08 * (jerkSum / Double(max(1, jerkCnt)))
        let replayScore = min(1.0, max(0.0, 1.0 - replayLoss))
        let modeAcc = Double(modeHits) / Double(max(1, totalEval))

        // Closed-loop multi-step simulation using learned dynamics (12 rollouts x 30 steps)
        var laneSum: Double = 0
        var colCnt = 0
        var simSteps = 0
        let simRollouts = min(12, features.count)
        for rIdx in 0..<simRollouts {
            let start = (rIdx * features.count) / simRollouts
            engine.reset()
            var s = features[start]
            for _ in 0..<30 {
                let st = SwiftSceneState.fromFeatureVector(s)
                let act = runOfflineInfer(engine: engine, state: st)
                laneSum += Double(st.hasActiveRoute ? abs(st.routeDxNear) : abs(st.roadCenterOffset))
                if st.frontBlockScore > 0.70 { colCnt += 1 }
                simSteps += 1
                // Step dynamics
                let a6: [Float] = [act.steer, act.leftY, act.rightX, 0, act.throttle, act.brake]
                var nxt = s
                for k in 0..<18 {
                    var delta = dynB[k]
                    for j in 0..<18 { delta += s[j] * dynW[j][k] }
                    for j in 0..<6 { delta += a6[j] * dynW[18 + j][k] }
                    nxt[k] = min(1.0, max(-1.0, s[k] + min(0.25, max(-0.25, delta))))
                }
                nxt[4] = s[4]
                nxt[9] = s[9]
                s = nxt
            }
        }
        let meanLane = laneSum / Double(max(1, simSteps))
        let colRate = Double(colCnt) / Double(max(1, simSteps))
        let simScore = min(1.0, max(0.0, 1.0 - 0.70 * meanLane - 0.90 * colRate))

        micros.sort()
        let p99 = micros.isEmpty ? 0 : micros[min(micros.count - 1, Int(Double(micros.count) * 0.99))]
        let combined = 0.50 * replayScore + 0.35 * simScore + 0.15 * modeAcc
        return (combined, replayScore, simScore, p99)
    }

    private static func runOfflineInfer(engine: SwiftSystem0Engine, state: SwiftSceneState) -> SwiftS0Output {
        // Lightweight offline infer wrapper using the engine's internal state
        return engine.inferFromState(state)
    }

    private static func mutateGenome(_ base: SwiftS0Genome, scale: Float, rng: inout SystemRandomNumberGenerator) -> SwiftS0Genome {
        var g = base
        func jitter(_ v: Float, _ lo: Float, _ hi: Float) -> Float {
            let u = Float.random(in: -1...1, using: &rng)
            return min(hi, max(lo, v + u * (hi - lo) * scale))
        }
        let picks = (0..<14).shuffled(using: &rng).prefix(4)
        for p in picks {
            switch p {
            case 0: g.kpRoute = jitter(g.kpRoute, 0.3, 2.2)
            case 1: g.kpHeading = jitter(g.kpHeading, 0.05, 1.0)
            case 2: g.kdSteer = jitter(g.kdSteer, 0.0, 0.5)
            case 3: g.kpRoadOffset = jitter(g.kpRoadOffset, 0.05, 1.6)
            case 4: g.kpOpenBalance = jitter(g.kpOpenBalance, 0.0, 1.2)
            case 5: g.steerEma = jitter(g.steerEma, 0.25, 0.92)
            case 6: g.rxSteerGain = jitter(g.rxSteerGain, 0.0, 0.80)
            case 7: g.rxFlowDamp = jitter(g.rxFlowDamp, 0.0, 0.50)
            case 8: g.baseThrottle = jitter(g.baseThrottle, 0.30, 1.0)
            case 9: g.turnThrottleDrop = jitter(g.turnThrottleDrop, 0.05, 0.85)
            case 10: g.blockBrakeThresh = jitter(g.blockBrakeThresh, 0.40, 0.88)
            case 11: g.blockBrakeGain = jitter(g.blockBrakeGain, 0.5, 2.4)
            case 12: g.minCruiseThrottle = jitter(g.minCruiseThrottle, 0.0, 0.50)
            default: g.combatStrafeGain = jitter(g.combatStrafeGain, 0.0, 0.95)
            }
        }
        return g
    }
}

public extension SwiftSystem0Engine {
    /// Offline state-only inference for closed-loop distillation & replay benchmarks.
    func inferFromState(_ state: SwiftSceneState, goalSkill: String = "follow") -> SwiftS0Output {
        lock.withLock {
            inferLocked(state: state, goalSkill: goalSkill)
        }
    }
}
