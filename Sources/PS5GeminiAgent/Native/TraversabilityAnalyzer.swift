import CoreVideo
import Foundation

/// High-level on-foot traversability decision produced from depth + luma edge analysis.
public enum TraversabilityAction: String, Sendable, Codable, Equatable {
    case walkClear = "walk_clear"
    case climbStairs = "climb_stairs"
    case vaultClimb = "vault_climb"
    case detourLeft = "detour_left"
    case detourRight = "detour_right"

    public var displayZh: String {
        switch self {
        case .walkClear:
            return "前方暢通"
        case .climbStairs:
            return "樓梯上下"
        case .vaultClimb:
            return "跨越攀爬"
        case .detourLeft:
            return "左側繞行"
        case .detourRight:
            return "右側繞行"
        }
    }
}

/// Snapshot of traversability classification for a single frame.
public struct TraversabilitySnapshot: Sendable, Codable, Equatable {
    public let action: TraversabilityAction
    /// Confidence of the selected action in [0, 1].
    public let confidence: Double
    /// Recommended horizontal steering in [-1, 1] (negative = left, positive = right).
    public let recommendedSteer: Double
    /// True when `vaultClimb` is confident enough to tap vault/climb (e.g. Square button).
    public let shouldTapJump: Bool
    /// Raw stair likelihood score in [0, 1].
    public let stairsScore: Double
    /// Raw vaultable/climbable low-wall or fence score in [0, 1].
    public let vaultScore: Double
    /// Raw tall wall / building blockage score in [0, 1].
    public let wallBlockScore: Double
    /// Human-readable Traditional Chinese explanation for UI / trace logs.
    public let reasonZh: String

    public init(
        action: TraversabilityAction,
        confidence: Double,
        recommendedSteer: Double,
        shouldTapJump: Bool,
        stairsScore: Double,
        vaultScore: Double,
        wallBlockScore: Double,
        reasonZh: String
    ) {
        self.action = action
        self.confidence = confidence
        self.recommendedSteer = recommendedSteer
        self.shouldTapJump = shouldTapJump
        self.stairsScore = stairsScore
        self.vaultScore = vaultScore
        self.wallBlockScore = wallBlockScore
        self.reasonZh = reasonZh
    }

    public static let clear = TraversabilitySnapshot(
        action: .walkClear,
        confidence: 1.0,
        recommendedSteer: 0.0,
        shouldTapJump: false,
        stairsScore: 0.0,
        vaultScore: 0.0,
        wallBlockScore: 0.0,
        reasonZh: "前方暢通"
    )

    public func toDictionary() -> [String: Any] {
        [
            "action": action.rawValue,
            "actionZh": action.displayZh,
            "confidence": confidence,
            "recommendedSteer": recommendedSteer,
            "shouldTapJump": shouldTapJump,
            "stairsScore": stairsScore,
            "vaultScore": vaultScore,
            "wallBlockScore": wallBlockScore,
            "reasonZh": reasonZh,
        ]
    }
}

/// Pure-Swift traversability analyzer (zero Python/OpenCV dependency, <1.5ms CPU).
///
/// Depth convention: normalized `[0, 1]` where smaller values are closer/blocked
/// and larger values are farther/open.
///
/// `depthGrid3x3` layout (row-major):
///   `[0]=topLeft,    [1]=topCenter,    [2]=topRight`
///   `[3]=midLeft,    [4]=midCenter,    [5]=midRight`
///   `[6]=bottomLeft, [7]=bottomCenter, [8]=bottomRight`
public final class TraversabilityAnalyzer: @unchecked Sendable {

    private struct LumaFeatures {
        let stairsTextureScore: Double
        let ledgeEdgeScore: Double
        let peakCount: Int
        let zeroCrossings: Int
        let horizRatio: Double
        let periodicity: Double
        let ledgePeakRatio: Double
    }

    private static let sampleWidth = 96
    private static let sampleHeight = 72

    public init() {}

    /// Analyze traversability directly from a `CVPixelBuffer` plus 3-column / 3x3 depth readings.
    public func analyze(
        depthLeft: Double,
        depthCenter: Double,
        depthRight: Double,
        depthGrid3x3: [Double],
        pixelBuffer: CVPixelBuffer?
    ) -> TraversabilitySnapshot {
        if let pb = pixelBuffer,
           let extracted = Self.extractDownsampledLuma(from: pb, targetWidth: Self.sampleWidth, targetHeight: Self.sampleHeight) {
            return analyzeRaw(
                depthLeft: depthLeft,
                depthCenter: depthCenter,
                depthRight: depthRight,
                depthGrid3x3: depthGrid3x3,
                luma: extracted.luma,
                width: extracted.width,
                height: extracted.height
            )
        }
        return analyzeRaw(
            depthLeft: depthLeft,
            depthCenter: depthCenter,
            depthRight: depthRight,
            depthGrid3x3: depthGrid3x3,
            luma: nil,
            width: 0,
            height: 0
        )
    }

    /// Analyze traversability from raw 8-bit luma plane (unit-test friendly, no `CVPixelBuffer` needed).
    public func analyzeRaw(
        depthLeft: Double,
        depthCenter: Double,
        depthRight: Double,
        depthGrid3x3: [Double],
        luma: [UInt8]?,
        width: Int,
        height: Int
    ) -> TraversabilitySnapshot {
        let dL = Self.clamp01(depthLeft)
        let dC = Self.clamp01(depthCenter)
        let dR = Self.clamp01(depthRight)

        let topCenter: Double
        let midLeft: Double
        let midCenter: Double
        let midRight: Double
        let bottomCenter: Double

        if depthGrid3x3.count >= 9 {
            topCenter = Self.clamp01(depthGrid3x3[1])
            midLeft = Self.clamp01(depthGrid3x3[3])
            midCenter = Self.clamp01(depthGrid3x3[4])
            midRight = Self.clamp01(depthGrid3x3[5])
            bottomCenter = Self.clamp01(depthGrid3x3[7])
        } else {
            topCenter = dC
            midLeft = dL
            midCenter = dC
            midRight = dR
            bottomCenter = dC
        }

        let hasLuma: Bool
        let features: LumaFeatures
        if let buf = luma, width >= 16, height >= 16, buf.count >= width * height {
            hasLuma = true
            features = Self.extractLumaFeatures(luma: buf, width: width, height: height)
        } else {
            hasLuma = false
            features = LumaFeatures(
                stairsTextureScore: 0.0,
                ledgeEdgeScore: 0.0,
                peakCount: 0,
                zeroCrossings: 0,
                horizRatio: 0.0,
                periodicity: 0.0,
                ledgePeakRatio: 0.0
            )
        }

        // --- 1. Stairs Score ---
        // Smooth ascending depth gradient (bottom closer < mid < top farther)
        let gBottomMid = midCenter - bottomCenter
        let gMidTop = topCenter - midCenter
        let totalGrad = topCenter - bottomCenter

        let smoothRise: Double
        if gBottomMid > 0.02 && gMidTop > 0.02 && midCenter >= 0.16 {
            let riseScore = Self.clamp01((totalGrad - 0.10) / 0.36)
            let balance = 1.0 - Self.clamp01(abs(gBottomMid - gMidTop) / max(totalGrad, 0.12))
            smoothRise = Self.clamp01(riseScore * 0.72 + balance * 0.28)
        } else if totalGrad > 0.16 && gBottomMid >= -0.02 && gMidTop >= -0.02 && midCenter >= 0.18 {
            smoothRise = Self.clamp01((totalGrad - 0.14) / 0.40) * 0.65
        } else {
            smoothRise = 0.0
        }

        // Suppress stair score when staring into a flat very close wall.
        let hardWallPenalty = (abs(topCenter - midCenter) < 0.06 && midCenter < 0.40) ? 0.45 : 1.0
        let rawStairsScore: Double
        if hasLuma {
            rawStairsScore = Self.clamp01((smoothRise * 0.44 + features.stairsTextureScore * 0.56) * hardWallPenalty)
        } else {
            rawStairsScore = Self.clamp01(smoothRise * 0.58 * hardWallPenalty)
        }

        // --- 2. Vault / Climb Score ---
        // Lower-mid center blocked while upper-center is relatively open behind it.
        let midBlockForVault = Self.clamp01((0.55 - min(midCenter, dC)) / 0.35)
        let bottomBlockForVault = Self.clamp01((0.50 - bottomCenter) / 0.35)
        let lowerBlocked = max(midBlockForVault, bottomBlockForVault * 0.90)

        let topMinusMid = topCenter - midCenter
        let deltaOpen = Self.clamp01((topMinusMid - 0.08) / 0.24)
        let absTopOpen = Self.clamp01((topCenter - 0.46) / 0.22)
        let upperOpen = max(deltaOpen, absTopOpen * (lowerBlocked >= 0.25 ? 1.0 : 0.25))

        let vaultDepthScore = lowerBlocked * upperOpen
        var rawVaultScore: Double
        if hasLuma {
            let ledgeContribution = features.ledgeEdgeScore * (lowerBlocked >= 0.20 ? 1.0 : 0.0)
            rawVaultScore = Self.clamp01(vaultDepthScore * 0.68 + ledgeContribution * 0.32)
            // If strong periodic stair bands + smooth ramp are present, avoid misclassifying stairs as a fence.
            if features.peakCount >= 4 && features.periodicity >= 0.55 && smoothRise >= 0.45 {
                rawVaultScore *= 0.68
            }
        } else {
            rawVaultScore = Self.clamp01(vaultDepthScore * 0.88)
        }

        // --- 3. Tall Wall / Building Blockage Score ---
        let midWallBlock = Self.clamp01((0.52 - min(dC, midCenter)) / 0.34)
        let topWallBlock = Self.clamp01((0.52 - topCenter) / 0.34)
        let flatness = Self.clamp01(1.0 - max(0.0, topMinusMid) / 0.28)
        let rawWallBlockScore = Self.clamp01(
            midWallBlock * 0.45 + topWallBlock * 0.40 + (midWallBlock * topWallBlock * flatness) * 0.30
        )

        // --- Decision Selection ---
        // Priority 1: Stairs
        if rawStairsScore >= 0.52 && rawStairsScore >= rawVaultScore && (rawWallBlockScore < 0.72 || rawStairsScore >= 0.68) {
            let centeringSteer = Self.clamp((dR - dL) * 0.35, min: -0.18, max: 0.18)
            let reason = hasLuma
                ? String(
                    format: "偵測到樓梯條紋(峰值%d, 週期%.2f)與景深漸層，建議直行上下",
                    features.peakCount,
                    features.periodicity
                )
                : String(format: "偵測到階梯景深漸層(下%.2f→中%.2f→上%.2f)，建議直行上下", bottomCenter, midCenter, topCenter)
            return TraversabilitySnapshot(
                action: .climbStairs,
                confidence: rawStairsScore,
                recommendedSteer: centeringSteer,
                shouldTapJump: false,
                stairsScore: rawStairsScore,
                vaultScore: rawVaultScore,
                wallBlockScore: rawWallBlockScore,
                reasonZh: reason
            )
        }

        // Priority 2: Vault / Climbable low wall or fence
        let explicitTopClear = (topMinusMid >= 0.18 || topCenter >= 0.58)
        if rawVaultScore >= 0.50 && rawVaultScore > rawWallBlockScore * 0.85 && explicitTopClear {
            let shouldJump = rawVaultScore >= 0.55
            let reason = String(
                format: "中下方受阻(%.2f)但上方開闊(%.2f, 差值%+.2f)%@",
                midCenter,
                topCenter,
                topMinusMid,
                hasLuma ? String(format: "且有橫向頂緣(%.2f)", features.ledgeEdgeScore) : ""
            )
            return TraversabilitySnapshot(
                action: .vaultClimb,
                confidence: rawVaultScore,
                recommendedSteer: 0.0,
                shouldTapJump: shouldJump,
                stairsScore: rawStairsScore,
                vaultScore: rawVaultScore,
                wallBlockScore: rawWallBlockScore,
                reasonZh: reason + "，建議跨越攀爬"
            )
        }

        // Priority 3: Tall wall / building detour
        if rawWallBlockScore >= 0.48 {
            let leftOpen = dL * 0.65 + midLeft * 0.35
            let rightOpen = dR * 0.65 + midRight * 0.35
            let sideDiff = rightOpen - leftOpen
            let mag = Self.clamp(0.35 + abs(sideDiff) * 1.15, min: 0.35, max: 1.0)
            if sideDiff >= 0.0 {
                return TraversabilitySnapshot(
                    action: .detourRight,
                    confidence: rawWallBlockScore,
                    recommendedSteer: mag,
                    shouldTapJump: false,
                    stairsScore: rawStairsScore,
                    vaultScore: rawVaultScore,
                    wallBlockScore: rawWallBlockScore,
                    reasonZh: String(format: "前方高牆/建築阻擋(%.2f)，右側較開闊(右%.2f vs 左%.2f)", rawWallBlockScore, rightOpen, leftOpen)
                )
            } else {
                return TraversabilitySnapshot(
                    action: .detourLeft,
                    confidence: rawWallBlockScore,
                    recommendedSteer: -mag,
                    shouldTapJump: false,
                    stairsScore: rawStairsScore,
                    vaultScore: rawVaultScore,
                    wallBlockScore: rawWallBlockScore,
                    reasonZh: String(format: "前方高牆/建築阻擋(%.2f)，左側較開闊(左%.2f vs 右%.2f)", rawWallBlockScore, leftOpen, rightOpen)
                )
            }
        }

        // Priority 4: Walk Clear
        let clearConfidence = Self.clamp01(1.0 - max(rawStairsScore, max(rawVaultScore, rawWallBlockScore)))
        return TraversabilitySnapshot(
            action: .walkClear,
            confidence: clearConfidence,
            recommendedSteer: 0.0,
            shouldTapJump: false,
            stairsScore: rawStairsScore,
            vaultScore: rawVaultScore,
            wallBlockScore: rawWallBlockScore,
            reasonZh: String(format: "前方暢通(中%.2f, 上%.2f)", midCenter, topCenter)
        )
    }

    // MARK: - Luma Feature Extraction

    private static func extractLumaFeatures(luma: [UInt8], width: Int, height: Int) -> LumaFeatures {
        let xStart = max(0, (width * 25) / 100)
        let xEnd = min(width - 1, (width * 75) / 100)
        let roiW = max(1, xEnd - xStart)

        // Lower-mid center ROI for stairs (40%..88% height)
        let sYStart = max(0, (height * 40) / 100)
        let sYEnd = min(height - 2, (height * 88) / 100)
        let sCount = max(1, sYEnd - sYStart)

        var rowVGrad = [Double](repeating: 0.0, count: sCount)
        var rowSigned = [Double](repeating: 0.0, count: sCount)
        var sumVGrad = 0.0
        var sumHGrad = 0.0

        for idx in 0..<sCount {
            let y = sYStart + idx
            let rowOff = y * width
            let nextOff = (y + 1) * width
            var vSum = 0.0
            var sSum = 0.0
            var hSum = 0.0
            for x in xStart..<xEnd {
                let p = Int(luma[rowOff + x])
                let pDown = Int(luma[nextOff + x])
                let pRight = Int(luma[rowOff + x + 1])
                let dv = pDown - p
                vSum += Double(abs(dv))
                sSum += Double(dv)
                hSum += Double(abs(pRight - p))
            }
            let meanV = vSum / Double(roiW)
            rowVGrad[idx] = meanV
            rowSigned[idx] = sSum / Double(roiW)
            sumVGrad += meanV
            sumHGrad += hSum / Double(roiW)
        }

        let meanVGrad = sumVGrad / Double(sCount)
        let meanHGrad = sumHGrad / Double(sCount)
        let horizRatio = meanVGrad / (meanVGrad + meanHGrad + 1e-3)

        // Count peaks (non-maximum suppressed horizontal edge bands)
        let peakThreshold = max(8.0, meanVGrad * 1.12)
        let minGap = max(2, sCount / 18)
        var peakIndices: [Int] = []
        var lastPeak = -minGap - 1
        if sCount >= 3 {
            for i in 1..<(sCount - 1) {
                let g = rowVGrad[i]
                if g >= peakThreshold && g >= rowVGrad[i - 1] && g >= rowVGrad[i + 1] {
                    if i - lastPeak >= minGap {
                        peakIndices.append(i)
                        lastPeak = i
                    } else if let prevIdx = peakIndices.last, g > rowVGrad[prevIdx] {
                        peakIndices[peakIndices.count - 1] = i
                        lastPeak = i
                    }
                }
            }
        }

        // Count signed vertical gradient zero-crossings (alternating riser/tread bands)
        var zeroCrossings = 0
        var prevSign = 0
        for val in rowSigned {
            let sign: Int
            if val > 3.0 {
                sign = 1
            } else if val < -3.0 {
                sign = -1
            } else {
                continue
            }
            if prevSign != 0 && sign != prevSign {
                zeroCrossings += 1
            }
            prevSign = sign
        }

        // Inter-peak periodicity (1 - CV)
        let periodicity: Double
        if peakIndices.count >= 3 {
            var gaps: [Double] = []
            gaps.reserveCapacity(peakIndices.count - 1)
            for i in 1..<peakIndices.count {
                gaps.append(Double(peakIndices[i] - peakIndices[i - 1]))
            }
            let meanGap = gaps.reduce(0.0, +) / Double(gaps.count)
            let variance = gaps.reduce(0.0) { $0 + ($1 - meanGap) * ($1 - meanGap) } / Double(gaps.count)
            let cv = sqrt(variance) / max(meanGap, 1e-3)
            periodicity = clamp01(1.0 - cv)
        } else {
            periodicity = 0.0
        }

        let peakScore = clamp01(Double(peakIndices.count - 2) / 5.0)
        let zcScore = clamp01(Double(zeroCrossings - 2) / 8.0)
        let horizScore = clamp01((horizRatio - 0.35) / 0.45)
        let stairsTextureScore = clamp01(
            peakScore * 0.35 + zcScore * 0.25 + periodicity * 0.20 + horizScore * 0.20
        )

        // Upper-mid center ROI for vault top ledge (22%..58% height)
        let lYStart = max(0, (height * 22) / 100)
        let lYEnd = min(height - 2, (height * 58) / 100)
        let lCount = max(1, lYEnd - lYStart)

        var maxLedgeGrad = 0.0
        var sumLedgeGrad = 0.0
        var maxLedgeHGrad = 0.0

        for idx in 0..<lCount {
            let y = lYStart + idx
            let rowOff = y * width
            let nextOff = (y + 1) * width
            var vSum = 0.0
            var hSum = 0.0
            for x in xStart..<xEnd {
                let p = Int(luma[rowOff + x])
                let pDown = Int(luma[nextOff + x])
                let pRight = Int(luma[rowOff + x + 1])
                vSum += Double(abs(pDown - p))
                hSum += Double(abs(pRight - p))
            }
            let meanV = vSum / Double(roiW)
            let meanH = hSum / Double(roiW)
            sumLedgeGrad += meanV
            if meanV > maxLedgeGrad {
                maxLedgeGrad = meanV
                maxLedgeHGrad = meanH
            }
        }

        let meanLedgeGrad = sumLedgeGrad / Double(lCount)
        let ledgePeakRatio = maxLedgeGrad / max(meanLedgeGrad, 4.0)
        let ledgeStrength = clamp01((maxLedgeGrad - 10.0) / 38.0)
        let ledgeSharpness = clamp01((ledgePeakRatio - 1.5) / 4.5)
        let ledgeHorizDom = maxLedgeGrad / (maxLedgeGrad + maxLedgeHGrad + 1e-3)
        let ledgeEdgeScore = clamp01(ledgeStrength * 0.45 + ledgeSharpness * 0.35 + ledgeHorizDom * 0.20)

        return LumaFeatures(
            stairsTextureScore: stairsTextureScore,
            ledgeEdgeScore: ledgeEdgeScore,
            peakCount: peakIndices.count,
            zeroCrossings: zeroCrossings,
            horizRatio: horizRatio,
            periodicity: periodicity,
            ledgePeakRatio: ledgePeakRatio
        )
    }

    // MARK: - CVPixelBuffer Downsampling

    private static func extractDownsampledLuma(
        from pixelBuffer: CVPixelBuffer,
        targetWidth: Int,
        targetHeight: Int
    ) -> (luma: [UInt8], width: Int, height: Int)? {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        guard srcW >= 16, srcH >= 16 else { return nil }

        let dstW = min(targetWidth, srcW)
        let dstH = min(targetHeight, srcH)

        let lockResult = CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        guard lockResult == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        var out = [UInt8](repeating: 0, count: dstW * dstH)

        if CVPixelBufferIsPlanar(pixelBuffer) {
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            for dy in 0..<dstH {
                let sy = (dy * srcH) / dstH
                let srcRow = ptr.advanced(by: sy * bytesPerRow)
                let dstRow = dy * dstW
                for dx in 0..<dstW {
                    let sx = (dx * srcW) / dstW
                    out[dstRow + dx] = srcRow[sx]
                }
            }
            return (out, dstW, dstH)
        }

        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        if fmt == kCVPixelFormatType_32BGRA {
            for dy in 0..<dstH {
                let sy = (dy * srcH) / dstH
                let srcRow = ptr.advanced(by: sy * bytesPerRow)
                let dstRow = dy * dstW
                for dx in 0..<dstW {
                    let sx = ((dx * srcW) / dstW) * 4
                    let b = Int(srcRow[sx])
                    let g = Int(srcRow[sx + 1])
                    let r = Int(srcRow[sx + 2])
                    out[dstRow + dx] = UInt8((77 * r + 150 * g + 29 * b) >> 8)
                }
            }
            return (out, dstW, dstH)
        }

        if fmt == kCVPixelFormatType_32ARGB {
            for dy in 0..<dstH {
                let sy = (dy * srcH) / dstH
                let srcRow = ptr.advanced(by: sy * bytesPerRow)
                let dstRow = dy * dstW
                for dx in 0..<dstW {
                    let sx = ((dx * srcW) / dstW) * 4
                    let r = Int(srcRow[sx + 1])
                    let g = Int(srcRow[sx + 2])
                    let b = Int(srcRow[sx + 3])
                    out[dstRow + dx] = UInt8((77 * r + 150 * g + 29 * b) >> 8)
                }
            }
            return (out, dstW, dstH)
        }

        return nil
    }

    // MARK: - Math Helpers

    @inline(__always)
    private static func clamp01(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return min(1.0, max(0.0, v))
    }

    @inline(__always)
    private static func clamp(_ v: Double, min lo: Double, max hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return Swift.min(hi, Swift.max(lo, v))
    }

    // MARK: - Self Test

    /// Runs synthetic unit checks for clear road, stairs, vaultable low wall/fence, and tall wall detour.
    public static func runSelfTest() -> [String: Any] {
        let analyzer = TraversabilityAnalyzer()
        let w = 96
        let h = 72
        var cases: [[String: Any]] = []
        var passedCount = 0

        // Case 1: Clear road
        let clearLuma = [UInt8](repeating: 120, count: w * h)
        let clearSnap = analyzer.analyzeRaw(
            depthLeft: 0.85,
            depthCenter: 0.88,
            depthRight: 0.84,
            depthGrid3x3: [
                0.90, 0.92, 0.90,
                0.85, 0.88, 0.84,
                0.70, 0.72, 0.70,
            ],
            luma: clearLuma,
            width: w,
            height: h
        )
        let clearOK = (clearSnap.action == .walkClear)
        if clearOK { passedCount += 1 }
        cases.append([
            "name": "clear_road",
            "expected": TraversabilityAction.walkClear.rawValue,
            "actual": clearSnap.action.rawValue,
            "passed": clearOK,
            "snapshot": clearSnap.toDictionary(),
        ])

        // Case 2: Stairs (periodic horizontal stripes + smooth ascending depth)
        var stairsLuma = [UInt8](repeating: 110, count: w * h)
        for y in 0..<h {
            if y >= (h * 40) / 100 && y < (h * 88) / 100 {
                let stripe = ((y / 3) % 2 == 0) ? UInt8(65) : UInt8(185)
                for x in 0..<w {
                    stairsLuma[y * w + x] = stripe
                }
            }
        }
        let stairsSnap = analyzer.analyzeRaw(
            depthLeft: 0.50,
            depthCenter: 0.52,
            depthRight: 0.51,
            depthGrid3x3: [
                0.74, 0.78, 0.75,
                0.50, 0.52, 0.51,
                0.28, 0.28, 0.29,
            ],
            luma: stairsLuma,
            width: w,
            height: h
        )
        let stairsOK = (stairsSnap.action == .climbStairs)
        if stairsOK { passedCount += 1 }
        cases.append([
            "name": "stairs",
            "expected": TraversabilityAction.climbStairs.rawValue,
            "actual": stairsSnap.action.rawValue,
            "passed": stairsOK,
            "snapshot": stairsSnap.toDictionary(),
        ])

        // Case 3: Vaultable fence / low wall (lower-mid blocked, top open, distinct top ledge)
        var vaultLuma = [UInt8](repeating: 165, count: w * h)
        let ledgeY = (h * 44) / 100
        for y in ledgeY..<h {
            for x in 0..<w {
                vaultLuma[y * w + x] = 65
            }
        }
        let vaultSnap = analyzer.analyzeRaw(
            depthLeft: 0.45,
            depthCenter: 0.28,
            depthRight: 0.46,
            depthGrid3x3: [
                0.76, 0.78, 0.75,
                0.45, 0.28, 0.46,
                0.30, 0.24, 0.30,
            ],
            luma: vaultLuma,
            width: w,
            height: h
        )
        let vaultOK = (vaultSnap.action == .vaultClimb && vaultSnap.shouldTapJump)
        if vaultOK { passedCount += 1 }
        cases.append([
            "name": "vaultable_fence",
            "expected": TraversabilityAction.vaultClimb.rawValue,
            "actual": vaultSnap.action.rawValue,
            "passed": vaultOK,
            "snapshot": vaultSnap.toDictionary(),
        ])

        // Case 4: Tall building wall detour (left more open -> detourLeft)
        let wallLuma = [UInt8](repeating: 95, count: w * h)
        let wallLeftSnap = analyzer.analyzeRaw(
            depthLeft: 0.82,
            depthCenter: 0.20,
            depthRight: 0.24,
            depthGrid3x3: [
                0.78, 0.22, 0.25,
                0.82, 0.20, 0.24,
                0.76, 0.19, 0.22,
            ],
            luma: wallLuma,
            width: w,
            height: h
        )
        let wallLeftOK = (wallLeftSnap.action == .detourLeft && wallLeftSnap.recommendedSteer < 0.0)
        if wallLeftOK { passedCount += 1 }
        cases.append([
            "name": "tall_wall_detour_left",
            "expected": TraversabilityAction.detourLeft.rawValue,
            "actual": wallLeftSnap.action.rawValue,
            "passed": wallLeftOK,
            "snapshot": wallLeftSnap.toDictionary(),
        ])

        // Case 5: Tall building wall detour (right more open -> detourRight)
        let wallRightSnap = analyzer.analyzeRaw(
            depthLeft: 0.22,
            depthCenter: 0.18,
            depthRight: 0.86,
            depthGrid3x3: [
                0.24, 0.20, 0.82,
                0.22, 0.18, 0.86,
                0.20, 0.18, 0.80,
            ],
            luma: wallLuma,
            width: w,
            height: h
        )
        let wallRightOK = (wallRightSnap.action == .detourRight && wallRightSnap.recommendedSteer > 0.0)
        if wallRightOK { passedCount += 1 }
        cases.append([
            "name": "tall_wall_detour_right",
            "expected": TraversabilityAction.detourRight.rawValue,
            "actual": wallRightSnap.action.rawValue,
            "passed": wallRightOK,
            "snapshot": wallRightSnap.toDictionary(),
        ])

        return [
            "passed": passedCount == cases.count,
            "passedCount": passedCount,
            "totalCount": cases.count,
            "cases": cases,
        ]
    }
}
