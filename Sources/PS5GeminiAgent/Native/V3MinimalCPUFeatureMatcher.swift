// V3MinimalCPUFeatureMatcher.swift — Pure CPU (vImage + BGRA, 0% Metal GPU) QTE feature matcher
// & thread-safe Minimal Core v0.1 runtime controller for PS5 AI Studio.
//
// Algorithmic parity with `extract_feature_sig.py` (`match_feature`), operating at a
// normalized virtual frame height (default 240px) via pure CPU `vImageScale_ARGB8888`
// so 1080p / 720p / 240p live frames all match in <0.5ms CPU with zero GPU usage.

import Foundation
import CoreVideo
import CoreGraphics
import Accelerate

public struct V3MinimalMatchDetail: Sendable {
    public let score: Double
    public let matched: Bool
    public let brightCoreRatio: Double
    public let chromaRatio: Double
    public let radialContrast: Double
    public let patchNCC: Double
    public let peakX: Double
    public let peakY: Double
    public let computeMs: Double
    public let frameWidth: Int
    public let frameHeight: Int

    public static let zero = V3MinimalMatchDetail(
        score: 0, matched: false, brightCoreRatio: 0, chromaRatio: 0,
        radialContrast: 0, patchNCC: 0, peakX: 0.5, peakY: 0.5,
        computeMs: 0, frameWidth: 0, frameHeight: 0
    )

    public func toDictionary() -> [String: Any] {
        [
            "score": (score * 10000).rounded() / 10000,
            "matched": matched,
            "brightCoreRatio": (brightCoreRatio * 10000).rounded() / 10000,
            "chromaRatio": (chromaRatio * 10000).rounded() / 10000,
            "radialContrast": (radialContrast * 10000).rounded() / 10000,
            "patchNCC": (patchNCC * 10000).rounded() / 10000,
            "peakX": (peakX * 10000).rounded() / 10000,
            "peakY": (peakY * 10000).rounded() / 10000,
            "computeMs": (computeMs * 100).rounded() / 100,
            "frameWidth": frameWidth,
            "frameHeight": frameHeight
        ]
    }
}

public final class V3MinimalCPUFeatureMatcher: MinimalCVMatcher, @unchecked Sendable {
    private let diagLock = NSLock()
    private var _lastDetail: V3MinimalMatchDetail = .zero
    private var _lastFrameId: ObjectIdentifier? = nil
    private var _lastRoi: [Double] = []
    private var _lastSigId: String = ""
    private var _lastEvalTs: CFAbsoluteTime = 0

    /// Target virtual frame height for scale-invariant matching (matches 426x240 reference frames).
    public let targetVirtualHeight: Double

    public init(targetVirtualHeight: Double = 240.0) {
        self.targetVirtualHeight = targetVirtualHeight
    }

    public var lastDetail: V3MinimalMatchDetail {
        diagLock.lock()
        defer { diagLock.unlock() }
        return _lastDetail
    }

    public func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double {
        let sigId = (sig["id"] as? String) ?? ""
        let frameId = frame.map { ObjectIdentifier($0) }
        let now = CFAbsoluteTimeGetCurrent()
        diagLock.lock()
        let sameFrame = (frameId != nil && frameId == _lastFrameId && roi == _lastRoi && sigId == _lastSigId)
        #if DEBUG
        let withinDebugThrottle = (frameId != nil && roi == _lastRoi && sigId == _lastSigId && (now - _lastEvalTs) < 0.045)
        #else
        let withinDebugThrottle = false
        #endif
        if sameFrame || withinDebugThrottle {
            let cached = _lastDetail.score
            diagLock.unlock()
            return cached
        }
        diagLock.unlock()

        let detail = matchDetailed(frame: frame, roi: roi, sig: sig)
        diagLock.lock()
        _lastDetail = detail
        _lastFrameId = frameId
        _lastRoi = roi
        _lastSigId = sigId
        _lastEvalTs = now
        diagLock.unlock()
        return detail.score
    }

    public func matchDetailed(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
        guard let pb = frame else { return .zero }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        guard w >= 16, h >= 16, let baseAddr = CVPixelBufferGetBaseAddress(pb) else {
            return .zero
        }
        return matchBGRAMemory(
            baseAddr: baseAddr,
            width: w,
            height: h,
            bytesPerRow: bytesPerRow,
            roi: roi,
            sig: sig
        )
    }

    /// Offline / unit-test entry point using a `CGImage` (converted on CPU to 32-bit BGRA).
    public func matchCGImage(_ image: CGImage, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
        let w = image.width
        let h = image.height
        guard w >= 16, h >= 16 else { return .zero }
        let bytesPerRow = w * 4
        var buf = [UInt8](repeating: 0, count: bytesPerRow * h)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: &buf,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return .zero
        }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buf.withUnsafeBytes { rawPtr in
            guard let base = rawPtr.baseAddress else { return .zero }
            return matchBGRAMemory(
                baseAddr: base,
                width: w,
                height: h,
                bytesPerRow: bytesPerRow,
                roi: roi,
                sig: sig
            )
        }
    }

    /// Pure-CPU live `CVPixelBuffer` feature signature extractor (0% Metal GPU, ~2–5ms).
    /// Produces the exact compact JSON schema of `extract_feature_sig.py` for direct embedding into `.fsm.js` scripts.
    public func extractSignature(
        frame: CVPixelBuffer?,
        roi: [Double] = [0.35, 0.35, 0.65, 0.65],
        sigId: String = "qte_feature_v1"
    ) -> [String: Any]? {
        guard let pb = frame else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        guard w >= 16, h >= 16, let baseAddr = CVPixelBufferGetBaseAddress(pb) else {
            return nil
        }
        return extractSignatureBGRAMemory(
            baseAddr: baseAddr,
            width: w,
            height: h,
            bytesPerRow: bytesPerRow,
            roi: roi,
            sigId: sigId
        )
    }

    /// Pure-CPU offline/test `CGImage` feature signature extractor (0% Metal GPU).
    public func extractSignatureCGImage(
        _ image: CGImage,
        roi: [Double] = [0.35, 0.35, 0.65, 0.65],
        sigId: String = "qte_feature_v1"
    ) -> [String: Any]? {
        let w = image.width
        let h = image.height
        guard w >= 16, h >= 16 else { return nil }
        let bytesPerRow = w * 4
        var buf = [UInt8](repeating: 0, count: bytesPerRow * h)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: &buf,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buf.withUnsafeBytes { rawPtr in
            guard let base = rawPtr.baseAddress else { return nil }
            return extractSignatureBGRAMemory(
                baseAddr: base,
                width: w,
                height: h,
                bytesPerRow: bytesPerRow,
                roi: roi,
                sigId: sigId
            )
        }
    }

    private func extractSignatureBGRAMemory(
        baseAddr: UnsafeRawPointer,
        width w: Int,
        height h: Int,
        bytesPerRow: Int,
        roi: [Double],
        sigId: String
    ) -> [String: Any]? {
        let t0 = CFAbsoluteTimeGetCurrent()
        let effectiveRoi: [Double] = roi.count >= 4 ? Array(roi.prefix(4)) : [0.35, 0.35, 0.65, 0.65]

        let rx0 = max(0, min(w - 1, Int((effectiveRoi[0] * Double(w)).rounded())))
        let ry0 = max(0, min(h - 1, Int((effectiveRoi[1] * Double(h)).rounded())))
        let rx1 = max(rx0 + 1, min(w, Int((effectiveRoi[2] * Double(w)).rounded())))
        let ry1 = max(ry0 + 1, min(h, Int((effectiveRoi[3] * Double(h)).rounded())))
        let srcCropW = rx1 - rx0
        let srcCropH = ry1 - ry0
        guard srcCropW >= 4, srcCropH >= 4 else { return nil }

        let scale = Double(h) > targetVirtualHeight ? (targetVirtualHeight / Double(h)) : 1.0
        let virtualW = Double(w) * scale
        let virtualH = Double(h) * scale
        let cw = max(4, Int((Double(srcCropW) * scale).rounded()))
        let ch = max(4, Int((Double(srcCropH) * scale).rounded()))
        let scaledX0 = Double(rx0) * scale
        let scaledY0 = Double(ry0) * scale

        var scaledBGRA = [UInt8](repeating: 0, count: cw * ch * 4)
        let cropStart = baseAddr.advanced(by: ry0 * bytesPerRow + rx0 * 4)
        if scale < 0.999 {
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: cropStart),
                height: vImagePixelCount(srcCropH),
                width: vImagePixelCount(srcCropW),
                rowBytes: bytesPerRow
            )
            scaledBGRA.withUnsafeMutableBytes { dstRaw in
                var dstBuf = vImage_Buffer(
                    data: dstRaw.baseAddress!,
                    height: vImagePixelCount(ch),
                    width: vImagePixelCount(cw),
                    rowBytes: cw * 4
                )
                _ = vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))
            }
        } else {
            let srcBytes = baseAddr.assumingMemoryBound(to: UInt8.self)
            for y in 0..<ch {
                let srcRow = (ry0 + y) * bytesPerRow + rx0 * 4
                let dstRow = y * cw * 4
                scaledBGRA.withUnsafeMutableBytes { dstRaw in
                    let dstPtr = dstRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    dstPtr.advanced(by: dstRow).update(from: srcBytes.advanced(by: srcRow), count: cw * 4)
                }
            }
        }

        let pixelCount = cw * ch
        var rArr = [Float](repeating: 0, count: pixelCount)
        var gArr = [Float](repeating: 0, count: pixelCount)
        var bArr = [Float](repeating: 0, count: pixelCount)
        var lumaArr = [Float](repeating: 0, count: pixelCount)
        let inv255: Float = 1.0 / 255.0

        for idx in 0..<pixelCount {
            let off = idx * 4
            let b = Float(scaledBGRA[off])
            let g = Float(scaledBGRA[off + 1])
            let r = Float(scaledBGRA[off + 2])
            rArr[idx] = r
            gArr[idx] = g
            bArr[idx] = b
            lumaArr[idx] = (0.299 * r + 0.587 * g + 0.114 * b) * inv255
        }

        let rCoreFracH = 0.020
        let rMidFracH = 0.050
        let rOuterFracH = 0.080
        let outerWeight: Float = 0.60
        let midWeight: Float = 0.40
        let brightTh: Float = 0.72
        let chMinLuma: Float = 0.30
        let chMinRG: Float = 9.0
        let chMinBG: Float = -4.0
        let chHotLuma: Float = 0.25
        let chHotR: Float = 135.0
        let chHotRG: Float = 24.0
        let chromaTarget: Float = 0.20
        let patchSize = 12

        let rCore = rCoreFracH * virtualH
        let rMid = rMidFracH * virtualH
        let rOuter = rOuterFracH * virtualH
        let rOutI = Int(ceil(rOuter))
        let margin = max(2, Int(ceil(rMid)))
        let yEnd = max(margin + 1, ch - margin)
        let xEnd = max(margin + 1, cw - margin)

        var coreDeltas: [Int] = []
        var midDeltas: [Int] = []
        var outerDeltas: [Int] = []
        var coreOffsets: [(Int, Int)] = []
        var midOffsets: [(Int, Int)] = []
        var outerOffsets: [(Int, Int)] = []
        for dy in -rOutI...rOutI {
            for dx in -rOutI...rOutI {
                let d = hypot(Double(dx), Double(dy))
                let flatDelta = dy * cw + dx
                if d <= rCore {
                    coreOffsets.append((dx, dy))
                    coreDeltas.append(flatDelta)
                } else if d <= rMid {
                    midOffsets.append((dx, dy))
                    midDeltas.append(flatDelta)
                } else if d <= rOuter {
                    outerOffsets.append((dx, dy))
                    outerDeltas.append(flatDelta)
                }
            }
        }

        var bestCand: Float = -1.0
        var bestCX = cw / 2
        var bestCY = ch / 2
        var bestMeanIn: Float = 0
        var bestMeanMid: Float = 0
        var bestMeanOut: Float = 0
        var bestCR: Float = 0
        var bestRC: Float = 0

        lumaArr.withUnsafeBufferPointer { lumaPtr in
            rArr.withUnsafeBufferPointer { rPtr in
                gArr.withUnsafeBufferPointer { gPtr in
                    bArr.withUnsafeBufferPointer { bPtr in
                        var cy = margin
                        while cy < yEnd {
                            var cx = margin
                            while cx < xEnd {
                                let isInterior = (cx >= rOutI && cx < cw - rOutI && cy >= rOutI && cy < ch - rOutI)
                                let base = cy * cw + cx

                                var innerSum: Float = 0
                                var innerCnt = 0
                                var brightCnt = 0
                                if isInterior {
                                    innerCnt = coreDeltas.count
                                    for delta in coreDeltas {
                                        let l = lumaPtr[base + delta]
                                        innerSum += l
                                        if l >= brightTh { brightCnt += 1 }
                                    }
                                } else {
                                    for (dx, dy) in coreOffsets {
                                        let x = cx + dx, y = cy + dy
                                        if x >= 0 && x < cw && y >= 0 && y < ch {
                                            let l = lumaPtr[y * cw + x]
                                            innerSum += l
                                            innerCnt += 1
                                            if l >= brightTh { brightCnt += 1 }
                                        }
                                    }
                                }
                                let meanIn = innerCnt > 0 ? innerSum / Float(innerCnt) : 0
                                let br = innerCnt > 0 ? Float(brightCnt) / Float(innerCnt) : 0

                                var midSum: Float = 0
                                var midCnt = 0
                                var chromaCnt = 0
                                if isInterior {
                                    midCnt = midDeltas.count
                                    for delta in midDeltas {
                                        let idx = base + delta
                                        let l = lumaPtr[idx]
                                        midSum += l
                                        let r = rPtr[idx], g = gPtr[idx], b = bPtr[idx]
                                        if (l >= chMinLuma && (r - g) >= chMinRG && (b - g) >= chMinBG) ||
                                           (l >= chHotLuma && r >= chHotR && (r - g) >= chHotRG) {
                                            chromaCnt += 1
                                        }
                                    }
                                } else {
                                    for (dx, dy) in midOffsets {
                                        let x = cx + dx, y = cy + dy
                                        if x >= 0 && x < cw && y >= 0 && y < ch {
                                            let idx = y * cw + x
                                            let l = lumaPtr[idx]
                                            midSum += l
                                            midCnt += 1
                                            let r = rPtr[idx], g = gPtr[idx], b = bPtr[idx]
                                            if (l >= chMinLuma && (r - g) >= chMinRG && (b - g) >= chMinBG) ||
                                               (l >= chHotLuma && r >= chHotR && (r - g) >= chHotRG) {
                                                chromaCnt += 1
                                            }
                                        }
                                    }
                                }
                                let meanMid = midCnt > 0 ? midSum / Float(midCnt) : 0
                                let cr = midCnt > 0 ? Float(chromaCnt) / Float(midCnt) : 0

                                var outerSum: Float = 0
                                var outerCnt = 0
                                if isInterior {
                                    outerCnt = outerDeltas.count
                                    for delta in outerDeltas {
                                        outerSum += lumaPtr[base + delta]
                                    }
                                } else {
                                    for (dx, dy) in outerOffsets {
                                        let x = cx + dx, y = cy + dy
                                        if x >= 0 && x < cw && y >= 0 && y < ch {
                                            outerSum += lumaPtr[y * cw + x]
                                            outerCnt += 1
                                        }
                                    }
                                }
                                let meanOut = outerCnt > 0 ? outerSum / Float(outerCnt) : 0
                                let rc = outerWeight * max(0, meanIn - meanOut) + midWeight * max(0, meanIn - meanMid)

                                let cand = 0.40 * br + 0.40 * rc + 0.20 * min(1.0, cr / chromaTarget)
                                if cand > bestCand {
                                    bestCand = cand
                                    bestCX = cx
                                    bestCY = cy
                                    bestMeanIn = meanIn
                                    bestMeanMid = meanMid
                                    bestMeanOut = meanOut
                                    bestCR = cr
                                    bestRC = rc
                                }
                                cx += 2
                            }
                            cy += 2
                        }
                    }
                }
            }
        }

        // Extract normalized 12x12 luminance patch around (bestCX, bestCY)
        var rawPatch = [Double](repeating: 0, count: patchSize * patchSize)
        var sum = 0.0
        var k = 0
        for py in 0..<patchSize {
            let fy = (Double(py) + 0.5) / Double(patchSize) * 2.0 - 1.0
            let sy = max(0, min(ch - 1, bestCY + Int((fy * rOuter).rounded())))
            let rowOff = sy * cw
            for px in 0..<patchSize {
                let fx = (Double(px) + 0.5) / Double(patchSize) * 2.0 - 1.0
                let sx = max(0, min(cw - 1, bestCX + Int((fx * rOuter).rounded())))
                let v = Double(lumaArr[rowOff + sx])
                rawPatch[k] = v
                sum += v
                k += 1
            }
        }
        let n = Double(rawPatch.count)
        let mean = sum / max(1.0, n)
        var varSum = 0.0
        for v in rawPatch {
            let d = v - mean
            varSum += d * d
        }
        let std = sqrt(varSum / max(1.0, n))
        let patchLuma: [Double] = std < 1e-4
            ? [Double](repeating: 0.0, count: patchSize * patchSize)
            : rawPatch.map { ((($0 - mean) / std) * 10000.0).rounded() / 10000.0 }

        func r4(_ v: Double) -> Double { (v * 10000.0).rounded() / 10000.0 }
        let computeMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        return [
            "id": sigId.isEmpty ? "qte_feature_v1" : sigId,
            "version": 1,
            "defaultRoi": effectiveRoi.map { r4($0) },
            "peakNorm": [
                r4((scaledX0 + Double(bestCX)) / max(1.0, virtualW)),
                r4((scaledY0 + Double(bestCY)) / max(1.0, virtualH))
            ],
            "brightCoreThreshold": Double(brightTh),
            "brightCoreTarget": 0.50,
            "chromaTint": [
                "minLuma": Double(chMinLuma),
                "minRG": Double(chMinRG),
                "minBG": Double(chMinBG),
                "hotRedMinLuma": Double(chHotLuma),
                "hotRedMinR": Double(chHotR),
                "hotRedMinRG": Double(chHotRG),
                "targetRatio": Double(chromaTarget),
                "refRatio": r4(Double(bestCR))
            ],
            "radialContrast": [
                "rCoreFracH": rCoreFracH,
                "rMidFracH": rMidFracH,
                "rOuterFracH": rOuterFracH,
                "outerWeight": Double(outerWeight),
                "midWeight": Double(midWeight),
                "targetContrast": 0.42,
                "refInnerLuma": r4(Double(bestMeanIn)),
                "refMidLuma": r4(Double(bestMeanMid)),
                "refOuterLuma": r4(Double(bestMeanOut)),
                "refContrast": r4(Double(bestRC))
            ],
            "patchSize": patchSize,
            "patchLuma": patchLuma,
            "weights": [
                "brightCore": 0.20,
                "chromaTint": 0.25,
                "radialContrast": 0.25,
                "patchNCC": 0.30
            ],
            "gateBase": 0.35,
            "weakThreshold": 0.58,
            "matchThreshold": 0.68,
            "lockThreshold": 0.80,
            "computeMs": (computeMs * 100.0).rounded() / 100.0
        ]
    }

    private func num(_ dict: [String: Any]?, _ key: String, default fallback: Double) -> Double {
        guard let raw = dict?[key] else { return fallback }
        if let d = raw as? Double { return d }
        if let n = raw as? NSNumber { return n.doubleValue }
        if let i = raw as? Int { return Double(i) }
        if let f = raw as? Float { return Double(f) }
        return fallback
    }

    private func matchBGRAMemory(
        baseAddr: UnsafeRawPointer,
        width w: Int,
        height h: Int,
        bytesPerRow: Int,
        roi: [Double],
        sig: [String: Any]
    ) -> V3MinimalMatchDetail {
        let t0 = CFAbsoluteTimeGetCurrent()

        let effectiveRoi: [Double] = {
            if roi.count >= 4 { return roi }
            if let def = sig["defaultRoi"] as? [NSNumber], def.count >= 4 {
                return def.map { $0.doubleValue }
            }
            if let def = sig["roi"] as? [NSNumber], def.count >= 4 {
                return def.map { $0.doubleValue }
            }
            return [0.35, 0.35, 0.65, 0.65]
        }()

        let rx0 = max(0, min(w - 1, Int((effectiveRoi[0] * Double(w)).rounded())))
        let ry0 = max(0, min(h - 1, Int((effectiveRoi[1] * Double(h)).rounded())))
        let rx1 = max(rx0 + 1, min(w, Int((effectiveRoi[2] * Double(w)).rounded())))
        let ry1 = max(ry0 + 1, min(h, Int((effectiveRoi[3] * Double(h)).rounded())))
        let srcCropW = rx1 - rx0
        let srcCropH = ry1 - ry0
        guard srcCropW >= 4, srcCropH >= 4 else { return .zero }

        // Scale down crop via pure CPU vImageScale_ARGB8888 if frame height > targetVirtualHeight
        let scale = Double(h) > targetVirtualHeight ? (targetVirtualHeight / Double(h)) : 1.0
        let virtualW = Double(w) * scale
        let virtualH = Double(h) * scale
        let cw = max(4, Int((Double(srcCropW) * scale).rounded()))
        let ch = max(4, Int((Double(srcCropH) * scale).rounded()))
        let scaledX0 = Double(rx0) * scale
        let scaledY0 = Double(ry0) * scale

        var scaledBGRA = [UInt8](repeating: 0, count: cw * ch * 4)
        let cropStart = baseAddr.advanced(by: ry0 * bytesPerRow + rx0 * 4)

        if scale < 0.999 {
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: cropStart),
                height: vImagePixelCount(srcCropH),
                width: vImagePixelCount(srcCropW),
                rowBytes: bytesPerRow
            )
            scaledBGRA.withUnsafeMutableBytes { dstRaw in
                var dstBuf = vImage_Buffer(
                    data: dstRaw.baseAddress!,
                    height: vImagePixelCount(ch),
                    width: vImagePixelCount(cw),
                    rowBytes: cw * 4
                )
                _ = vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))
            }
        } else {
            let srcBytes = baseAddr.assumingMemoryBound(to: UInt8.self)
            for y in 0..<ch {
                let srcRow = (ry0 + y) * bytesPerRow + rx0 * 4
                let dstRow = y * cw * 4
                scaledBGRA.withUnsafeMutableBytes { dstRaw in
                    let dstPtr = dstRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    dstPtr.advanced(by: dstRow).update(from: srcBytes.advanced(by: srcRow), count: cw * 4)
                }
            }
        }

        // Unpack BGRA -> flat Float arrays (fits in L1 cache for typical ~128x72 ROI)
        let pixelCount = cw * ch
        var rArr = [Float](repeating: 0, count: pixelCount)
        var gArr = [Float](repeating: 0, count: pixelCount)
        var bArr = [Float](repeating: 0, count: pixelCount)
        var lumaArr = [Float](repeating: 0, count: pixelCount)
        let inv255: Float = 1.0 / 255.0

        for idx in 0..<pixelCount {
            let off = idx * 4
            let b = Float(scaledBGRA[off])
            let g = Float(scaledBGRA[off + 1])
            let r = Float(scaledBGRA[off + 2])
            rArr[idx] = r
            gArr[idx] = g
            bArr[idx] = b
            lumaArr[idx] = (0.299 * r + 0.587 * g + 0.114 * b) * inv255
        }

        // Parse signature parameters with safe defaults matching extract_feature_sig.py
        let rcCfg = sig["radialContrast"] as? [String: Any]
        let chCfg = sig["chromaTint"] as? [String: Any]
        let wtCfg = sig["weights"] as? [String: Any]

        let rCore = num(rcCfg, "rCoreFracH", default: 0.020) * virtualH
        let rMid = num(rcCfg, "rMidFracH", default: 0.050) * virtualH
        let rOuter = num(rcCfg, "rOuterFracH", default: 0.080) * virtualH
        let outerWeight = Float(num(rcCfg, "outerWeight", default: 0.60))
        let midWeight = Float(num(rcCfg, "midWeight", default: 0.40))
        let radialTarget = Float(max(1e-6, num(rcCfg, "targetContrast", default: 0.42)))

        let brightTh = Float(num(sig, "brightCoreThreshold", default: 0.72))
        let brightTarget = Float(max(1e-6, num(sig, "brightCoreTarget", default: 0.50)))

        let chMinLuma = Float(num(chCfg, "minLuma", default: 0.30))
        var chMinRG = Float(num(chCfg, "minRG", default: 9.0))
        var chMinBG = Float(num(chCfg, "minBG", default: -4.0))
        let chHotLuma = Float(num(chCfg, "hotRedMinLuma", default: 0.25))
        var chHotR = Float(num(chCfg, "hotRedMinR", default: 135.0))
        var chHotRG = Float(num(chCfg, "hotRedMinRG", default: 24.0))
        let chromaTarget = Float(max(1e-6, num(chCfg, "targetRatio", default: 0.20)))

        // Auto-detect 0..1 normalized chromaTint thresholds (e.g. hand-authored JS sigs)
        if chHotR <= 1.0 && abs(chMinRG) <= 1.0 && abs(chMinBG) <= 1.0 && abs(chHotRG) <= 1.0 {
            chMinRG *= 255.0
            chMinBG *= 255.0
            chHotR *= 255.0
            chHotRG *= 255.0
        }

        let patchSize = max(4, Int(num(sig, "patchSize", default: 12.0)))
        let refPatch: [Float] = {
            if let nums = sig["patchLuma"] as? [NSNumber] {
                return nums.map { $0.floatValue }
            }
            if let doubles = sig["patchLuma"] as? [Double] {
                return doubles.map { Float($0) }
            }
            return []
        }()
        let hasPatch = !refPatch.isEmpty && refPatch.count == patchSize * patchSize

        var wtBright = Float(num(wtCfg, "brightCore", default: 0.20))
        var wtChroma = Float(num(wtCfg, "chromaTint", default: 0.25))
        var wtRadial = Float(num(wtCfg, "radialContrast", default: 0.25))
        var wtPatch = hasPatch ? Float(num(wtCfg, "patchNCC", default: 0.30)) : 0.0
        let wtSum = wtBright + wtChroma + wtRadial + wtPatch
        if wtSum > 1e-6 && abs(wtSum - 1.0) > 1e-4 {
            wtBright /= wtSum
            wtChroma /= wtSum
            wtRadial /= wtSum
            wtPatch /= wtSum
        }

        let gateBase = Float(num(sig, "gateBase", default: 0.35))
        let matchTh = num(sig, "matchThreshold", default: num(sig, "matchScore", default: 0.68))

        // Precompute (dx, dy) ring offset lists once per call + subsampled coarse ring offsets
        let rOutI = Int(ceil(rOuter))
        var coreDeltas: [Int] = []
        var midDeltas: [Int] = []
        var outerDeltas: [Int] = []
        var coarseMidDeltas: [Int] = []
        var coarseOuterDeltas: [Int] = []
        var coreOffsets: [(Int, Int)] = []
        var midOffsets: [(Int, Int)] = []
        var outerOffsets: [(Int, Int)] = []
        coreOffsets.reserveCapacity(128)
        midOffsets.reserveCapacity(512)
        outerOffsets.reserveCapacity(1024)

        for dy in -rOutI...rOutI {
            for dx in -rOutI...rOutI {
                let d = hypot(Double(dx), Double(dy))
                let flatDelta = dy * cw + dx
                if d <= rCore {
                    coreOffsets.append((dx, dy))
                    coreDeltas.append(flatDelta)
                } else if d <= rMid {
                    midOffsets.append((dx, dy))
                    midDeltas.append(flatDelta)
                    if ((dx + dy) & 1) == 0 { coarseMidDeltas.append(flatDelta) }
                } else if d <= rOuter {
                    outerOffsets.append((dx, dy))
                    outerDeltas.append(flatDelta)
                    if (dx & 1) == 0 && (dy & 1) == 0 { coarseOuterDeltas.append(flatDelta) }
                }
            }
        }
        if coarseMidDeltas.isEmpty { coarseMidDeltas = midDeltas }
        if coarseOuterDeltas.isEmpty { coarseOuterDeltas = outerDeltas }

        // Precompute patch sampling offsets once per call
        var patchDx = [Int](repeating: 0, count: patchSize)
        var patchDy = [Int](repeating: 0, count: patchSize)
        if hasPatch {
            for p in 0..<patchSize {
                let f = (Double(p) + 0.5) / Double(patchSize) * 2.0 - 1.0
                let off = Int((f * rOuter).rounded())
                patchDx[p] = off
                patchDy[p] = off
            }
        }
        var patchBuf = [Float](repeating: 0, count: patchSize * patchSize)

        let margin = max(2, Int(ceil(rMid)))
        let yEnd = max(margin + 1, ch - margin)
        let xEnd = max(margin + 1, cw - margin)

        var bestScore: Float = 0.0
        var bestBR: Float = 0.0
        var bestCR: Float = 0.0
        var bestRC: Float = 0.0
        var bestPN: Float = 0.0
        var bestCX: Int = cw / 2
        var bestCY: Int = ch / 2

        lumaArr.withUnsafeBufferPointer { lumaPtr in
            rArr.withUnsafeBufferPointer { rPtr in
                gArr.withUnsafeBufferPointer { gPtr in
                    bArr.withUnsafeBufferPointer { bPtr in
                        // Fast evaluator for a single (cx, cy) candidate
                        func evaluate(cx: Int, cy: Int, coarse: Bool, currentBest: Float) -> (score: Float, br: Float, cr: Float, rc: Float, pn: Float) {
                            let isInterior = (cx >= rOutI && cx < cw - rOutI && cy >= rOutI && cy < ch - rOutI)
                            let base = cy * cw + cx

                            var innerSum: Float = 0
                            var innerCnt = 0
                            var brightCnt = 0
                            if isInterior {
                                innerCnt = coreDeltas.count
                                for delta in coreDeltas {
                                    let l = lumaPtr[base + delta]
                                    innerSum += l
                                    if l >= brightTh { brightCnt += 1 }
                                }
                            } else {
                                for (dx, dy) in coreOffsets {
                                    let x = cx + dx, y = cy + dy
                                    if x >= 0 && x < cw && y >= 0 && y < ch {
                                        let l = lumaPtr[y * cw + x]
                                        innerSum += l
                                        innerCnt += 1
                                        if l >= brightTh { brightCnt += 1 }
                                    }
                                }
                            }
                            let meanIn = innerCnt > 0 ? innerSum / Float(innerCnt) : 0
                            let br = innerCnt > 0 ? Float(brightCnt) / Float(innerCnt) : 0

                            var midSum: Float = 0
                            var midCnt = 0
                            var chromaCnt = 0
                            if isInterior {
                                let deltas = coarse ? coarseMidDeltas : midDeltas
                                midCnt = deltas.count
                                for delta in deltas {
                                    let idx = base + delta
                                    let l = lumaPtr[idx]
                                    midSum += l
                                    let r = rPtr[idx]
                                    let g = gPtr[idx]
                                    let b = bPtr[idx]
                                    if (l >= chMinLuma && (r - g) >= chMinRG && (b - g) >= chMinBG) ||
                                       (l >= chHotLuma && r >= chHotR && (r - g) >= chHotRG) {
                                        chromaCnt += 1
                                    }
                                }
                            } else {
                                for (dx, dy) in midOffsets {
                                    let x = cx + dx, y = cy + dy
                                    if x >= 0 && x < cw && y >= 0 && y < ch {
                                        let idx = y * cw + x
                                        let l = lumaPtr[idx]
                                        midSum += l
                                        midCnt += 1
                                        let r = rPtr[idx], g = gPtr[idx], b = bPtr[idx]
                                        if (l >= chMinLuma && (r - g) >= chMinRG && (b - g) >= chMinBG) ||
                                           (l >= chHotLuma && r >= chHotR && (r - g) >= chHotRG) {
                                            chromaCnt += 1
                                        }
                                    }
                                }
                            }
                            let meanMid = midCnt > 0 ? midSum / Float(midCnt) : 0
                            let cr = midCnt > 0 ? Float(chromaCnt) / Float(midCnt) : 0

                            var outerSum: Float = 0
                            var outerCnt = 0
                            if isInterior {
                                let deltas = coarse ? coarseOuterDeltas : outerDeltas
                                outerCnt = deltas.count
                                for delta in deltas {
                                    outerSum += lumaPtr[base + delta]
                                }
                            } else {
                                for (dx, dy) in outerOffsets {
                                    let x = cx + dx, y = cy + dy
                                    if x >= 0 && x < cw && y >= 0 && y < ch {
                                        outerSum += lumaPtr[y * cw + x]
                                        outerCnt += 1
                                    }
                                }
                            }
                            let meanOut = outerCnt > 0 ? outerSum / Float(outerCnt) : 0
                            let rc = outerWeight * max(0, meanIn - meanOut) + midWeight * max(0, meanIn - meanMid)

                            let sCore = min(1.0, br / brightTarget)
                            let sChroma = min(1.0, cr / chromaTarget)
                            let sRadial = min(1.0, rc / radialTarget)
                            let gate = sqrt(max(0, sCore * sRadial))
                            let gateFactor = gateBase + (1.0 - gateBase) * gate
                            let partialRaw = wtBright * sCore + wtChroma * sChroma + wtRadial * sRadial

                            if coarse {
                                // Fast coarse upper-bound score (used to rank top peaks for exact refinement)
                                return ((partialRaw + wtPatch) * gateFactor, br, cr, rc, 0)
                            }

                            if hasPatch {
                                let upperScore = (partialRaw + wtPatch) * gateFactor
                                if upperScore <= currentBest {
                                    return (0, br, cr, rc, 0)
                                }
                            }

                            var pn: Float = 0.0
                            if hasPatch {
                                var sum: Float = 0
                                var k = 0
                                for py in 0..<patchSize {
                                    let sy = max(0, min(ch - 1, cy + patchDy[py]))
                                    let rowOff = sy * cw
                                    for px in 0..<patchSize {
                                        let sx = max(0, min(cw - 1, cx + patchDx[px]))
                                        let v = lumaPtr[rowOff + sx]
                                        patchBuf[k] = v
                                        sum += v
                                        k += 1
                                    }
                                }
                                let n = Float(k)
                                let mean = sum / n
                                var varSum: Float = 0
                                for i in 0..<k {
                                    let diff = patchBuf[i] - mean
                                    patchBuf[i] = diff
                                    varSum += diff * diff
                                }
                                let std = sqrt(varSum / n)
                                if std >= 1e-4 {
                                    var dot: Float = 0
                                    let invStd = 1.0 / std
                                    for i in 0..<k {
                                        dot += (patchBuf[i] * invStd) * refPatch[i]
                                    }
                                    pn = max(0, dot / n)
                                }
                            }

                            let score = (partialRaw + wtPatch * pn) * gateFactor
                            return (score, br, cr, rc, pn)
                        }

                        // Stage 1: Coarse scan collecting Top-6 spatial peaks
                        #if DEBUG
                        let coarseStride = 6
                        let refineRadius = 6
                        #else
                        let coarseStride = 4
                        let refineRadius = 4
                        #endif
                        var topPeaks: [(score: Float, cx: Int, cy: Int)] = []
                        topPeaks.reserveCapacity(8)
                        var cy = margin
                        while cy < yEnd {
                            var cx = margin
                            while cx < xEnd {
                                let res = evaluate(cx: cx, cy: cy, coarse: true, currentBest: 0)
                                if res.score > 0.01 {
                                    if topPeaks.count < 6 {
                                        topPeaks.append((res.score, cx, cy))
                                    } else {
                                        var minIdx = 0
                                        for i in 1..<topPeaks.count {
                                            if topPeaks[i].score < topPeaks[minIdx].score { minIdx = i }
                                        }
                                        if res.score > topPeaks[minIdx].score {
                                            topPeaks[minIdx] = (res.score, cx, cy)
                                        }
                                    }
                                }
                                cx += coarseStride
                            }
                            cy += coarseStride
                        }
                        if topPeaks.isEmpty {
                            topPeaks.append((0, cw / 2, ch / 2))
                        }

                        // Stage 2: Exact fine refinement (stride 2, full rings + exact patchNCC) around Top-6 peaks
                        var visited = Set<Int>()
                        visited.reserveCapacity(192)
                        for peak in topPeaks {
                            let y0 = max(margin, peak.cy - refineRadius)
                            let y1 = min(yEnd - 1, peak.cy + refineRadius)
                            let x0 = max(margin, peak.cx - refineRadius)
                            let x1 = min(xEnd - 1, peak.cx + refineRadius)
                            var fy = y0
                            while fy <= y1 {
                                var fx = x0
                                while fx <= x1 {
                                    let key = fy * cw + fx
                                    if visited.insert(key).inserted {
                                        let r = evaluate(cx: fx, cy: fy, coarse: false, currentBest: bestScore)
                                        if r.score > bestScore {
                                            bestScore = r.score
                                            bestBR = r.br
                                            bestCR = r.cr
                                            bestRC = r.rc
                                            bestPN = r.pn
                                            bestCX = fx
                                            bestCY = fy
                                        }
                                    }
                                    fx += 2
                                }
                                fy += 2
                            }
                        }
                    }
                }
            }
        }

        let computeMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let scoreD = Double(bestScore)
        return V3MinimalMatchDetail(
            score: scoreD,
            matched: scoreD >= matchTh,
            brightCoreRatio: Double(bestBR),
            chromaRatio: Double(bestCR),
            radialContrast: Double(bestRC),
            patchNCC: Double(bestPN),
            peakX: (scaledX0 + Double(bestCX)) / max(1.0, virtualW),
            peakY: (scaledY0 + Double(bestCY)) / max(1.0, virtualH),
            computeMs: computeMs,
            frameWidth: w,
            frameHeight: h
        )
    }
}

// MARK: - Thread-Safe Runtime Controller (Dual-Slot Static Guards + Hot-Reloadable Task)

public final class V3MinimalFSMController {
    private let lock = NSLock()
    public let matcher = V3MinimalCPUFeatureMatcher()

    private var host: V3MinimalFSMHost?
    private var staticGuardsPath: String = ""
    private var staticGuardsLoadedFromDisk: Bool = false
    private var _isActive: Bool = false
    private var _isDryRun: Bool = false
    private var _entrySkill: String = ""
    private var _previousEntrySkill: String? = nil
    private var _hasPreviousScript: Bool = false
    private var _hasCurrentScript: Bool = false
    private var _loadedFromDefaultBundle: Bool = false
    private var _stepCount: Int = 0
    private var _lastResult: MinimalStepResult? = nil
    private var _lastError: String? = nil
    private var _lastLoadedAt: Double = 0
    private var _lastStepMs: Double = 0
    private var _lastStepAt: Double = 0
    private var _overridesDict: [String: Any] = [:]
    private var _overridesLoaded: Bool = false
    private var _overridesPath: String = ""
    private var _lastOverridesUpdatedAt: Double = 0

    /// Dependency-ordered Slot 2 Skill FSM bundle in `<projectDir>/config/fsm/`.
    public static let defaultBundleFiles: [String] = [
        "rule_toggles.js",
        "qte_lockpick.js",
        "qte_mash_square.js",
        "qte_prompt_guard.js",
        "qte_switch_seat.js",
        "steal_car.js",
        "opt_a_toggle_shield.js",
        "steal_and_sell_car.js"
    ]

    /// Embedded read-only fallback copy of `config/fsm/static_guards.js` (K2–K5 + 30s single-state hard cap).
    private static let fallbackStaticGuardsJS = """
    (function () {
      const CFG = {
        k2ZeroMotionStopSec: 30.0,
        k3HotwireSec: 8.0,
        k4WaterStuckSec: 30.0,
        k5MaxSingleStateSec: 30.0,
        moveMotionThresh: 0.35,
        minMovedRatioToExempt: 0.08,
        movingStates: { on_foot: true, in_vehicle: true, in_water: true },
      };
      const st = { k2Sec: 0, k3Sec: 0, k4StuckSec: 0, currentTag: "", tagDwellSec: 0, tagMovedSec: 0 };
      function resetStaticGuards() {
        st.k2Sec = 0; st.k3Sec = 0; st.k4StuckSec = 0;
        st.currentTag = ""; st.tagDwellSec = 0; st.tagMovedSec = 0;
      }
      function checkStaticGuards(obs, action) {
        const dt = Number(obs.dt) > 0 ? Number(obs.dt) : 1 / 60;
        const motion = Number(obs.motion) || 0;
        const zDelta = obs.zDelta === undefined ? 1.0 : Number(obs.zDelta);
        const isMoving = motion >= CFG.moveMotionThresh;
        const tag = (action && action.tag) ? String(action.tag) : "neutral";
        const r2 = (action && Number(action.r2)) || 0;
        st.k2Sec = (!isMoving && zDelta < 0.015) ? (st.k2Sec + dt) : 0;
        if (st.k2Sec >= CFG.k2ZeroMotionStopSec) return { stop: true, reason: "K2_ZERO_MOTION_STOP", flags: {} };
        const revvingZero = obs.s1 === "in_vehicle" && r2 > 0.5 && !isMoving && !obs.engineRunning;
        st.k3Sec = revvingZero ? (st.k3Sec + dt) : 0;
        const flags = { k3NeedsHotwire: st.k3Sec >= CFG.k3HotwireSec };
        const stuckInWater = obs.s1 === "in_water" && !isMoving;
        st.k4StuckSec = stuckInWater ? (st.k4StuckSec + dt) : 0;
        if (st.k4StuckSec >= CFG.k4WaterStuckSec) return { stop: true, reason: "K4_WATER_STUCK_30S", flags };
        if (tag !== st.currentTag) { st.currentTag = tag; st.tagDwellSec = 0; st.tagMovedSec = 0; }
        st.tagDwellSec += dt;
        if (isMoving) st.tagMovedSec += dt;
        if (st.tagDwellSec >= CFG.k5MaxSingleStateSec) {
          const movedRatio = st.tagMovedSec / Math.max(st.tagDwellSec, 1e-6);
          const exemptByMovement = !!CFG.movingStates[obs.s1] && movedRatio >= CFG.minMovedRatioToExempt;
          if (!exemptByMovement) return { stop: true, reason: "K5_STATE_OVER_30S:" + tag, flags };
        }
        return { stop: false, reason: null, flags };
      }
      globalThis.checkStaticGuards = checkStaticGuards;
      globalThis.resetStaticGuards = resetStaticGuards;
    })();
    """

    public init() {}

    /// Initializes Slot 1 (`static_guards.js`) once at startup (immutable via hot-reload API)
    /// and auto-loads `config/fsm/fsm_node_overrides.json` if present on disk.
    public func ensureInitialized(projectDir: String) {
        let didInit: Bool = {
            lock.lock()
            defer { lock.unlock() }
            guard host == nil else { return false }

            let guardsURL = URL(fileURLWithPath: projectDir)
                .appendingPathComponent("config/fsm/static_guards.js")
            if let diskSource = try? String(contentsOf: guardsURL, encoding: .utf8), !diskSource.isEmpty {
                staticGuardsPath = guardsURL.path
                staticGuardsLoadedFromDisk = true
                host = V3MinimalFSMHost(staticGuardsSource: diskSource, matcher: matcher)
            } else {
                staticGuardsPath = "embedded_fallback"
                staticGuardsLoadedFromDisk = false
                host = V3MinimalFSMHost(staticGuardsSource: Self.fallbackStaticGuardsJS, matcher: matcher)
            }
            return true
        }()
        if didInit {
            autoLoadOverridesIfPresent(projectDir: URL(fileURLWithPath: projectDir), onlyIfNotLoaded: true)
        }
    }

    private static func overridesFileURL(projectDir: URL) -> URL {
        projectDir
            .appendingPathComponent("config/fsm", isDirectory: true)
            .appendingPathComponent("fsm_node_overrides.json")
    }

    /// Recursively checks that a JSON candidate contains only finite numbers and JSON-serializable containers.
    private static func containsNonFiniteNumber(_ value: Any) -> Bool {
        if let d = value as? Double { return !d.isFinite }
        if let f = value as? Float { return !f.isFinite }
        if let n = value as? NSNumber {
            // Skip booleans; inspect floating-point finiteness
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return false }
            return !n.doubleValue.isFinite
        }
        if let dict = value as? [String: Any] {
            for (_, v) in dict {
                if containsNonFiniteNumber(v) { return true }
            }
            return false
        }
        if let arr = value as? [Any] {
            for v in arr {
                if containsNonFiniteNumber(v) { return true }
            }
            return false
        }
        return false
    }

    /// Loads `<projectDir>/config/fsm/fsm_node_overrides.json` into memory & `host.setOverridesJSON(...)` when present.
    private func autoLoadOverridesIfPresent(projectDir: URL, onlyIfNotLoaded: Bool) {
        let fileURL = Self.overridesFileURL(projectDir: projectDir)
        let shouldRead: Bool = {
            lock.lock()
            defer { lock.unlock() }
            if onlyIfNotLoaded && _overridesLoaded {
                return false
            }
            // If overrides were already applied to a different path, don't clobber unless reading same path or unloaded
            if _overridesLoaded && !_overridesPath.isEmpty && _overridesPath != fileURL.path {
                return false
            }
            return true
        }()
        guard shouldRead,
              FileManager.default.fileExists(atPath: fileURL.path),
              let data = try? Data(contentsOf: fileURL),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []) as? [String: Any],
              let jsonStr = String(data: data, encoding: .utf8) else {
            return
        }
        let h: V3MinimalFSMHost? = {
            lock.lock()
            defer { lock.unlock() }
            _overridesDict = parsed
            _overridesLoaded = true
            _overridesPath = fileURL.path
            return host
        }()
        _ = h?.setOverridesJSON(jsonStr)
    }

    /// Returns the current overrides dictionary, loading `<projectDir>/config/fsm/fsm_node_overrides.json`
    /// from disk if not yet loaded.
    public func currentOverridesDictionary(projectDir: URL) -> [String: Any] {
        ensureInitialized(projectDir: projectDir.path)
        autoLoadOverridesIfPresent(projectDir: projectDir, onlyIfNotLoaded: true)
        lock.lock()
        defer { lock.unlock() }
        return _overridesDict
    }

    /// Convenience String-path overload for `currentOverridesDictionary(projectDir:)`.
    public func currentOverridesDictionary(projectDir: String) -> [String: Any] {
        currentOverridesDictionary(projectDir: URL(fileURLWithPath: projectDir))
    }

    /// Validates, persists pretty-printed JSON to `<projectDir>/config/fsm/fsm_node_overrides.json`,
    /// and immediately injects `globalThis.__FSM_OVERRIDES__` into the live `JSContext` without resetting the running skill.
    @discardableResult
    public func applyOverrides(
        _ overrides: [String: Any],
        projectDir: URL
    ) -> (ok: Bool, error: String?, overrides: [String: Any]) {
        guard !Self.containsNonFiniteNumber(overrides),
              JSONSerialization.isValidJSONObject(overrides) else {
            return (false, "Overrides dictionary is not valid JSON (contains non-serializable or non-finite values)", [:])
        }
        let jsonData: Data
        do {
            jsonData = try JSONSerialization.data(withJSONObject: overrides, options: [.prettyPrinted, .sortedKeys])
        } catch {
            return (false, "Failed to serialize overrides JSON: \(error.localizedDescription)", [:])
        }
        guard let jsonString = String(data: jsonData, encoding: .utf8) else {
            return (false, "Failed to UTF-8 encode overrides JSON", [:])
        }

        ensureInitialized(projectDir: projectDir.path)

        let fileURL = Self.overridesFileURL(projectDir: projectDir)
        let dirURL = fileURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            try jsonData.write(to: fileURL, options: .atomic)
        } catch {
            return (false, "Failed to persist overrides to \(fileURL.path): \(error.localizedDescription)", [:])
        }

        let h: V3MinimalFSMHost? = {
            lock.lock()
            defer { lock.unlock() }
            return host
        }()
        if let h, !h.setOverridesJSON(jsonString) {
            return (false, "Failed to inject overrides into active JSContext", [:])
        }

        lock.lock()
        _overridesDict = overrides
        _overridesLoaded = true
        _overridesPath = fileURL.path
        _lastOverridesUpdatedAt = Date().timeIntervalSince1970
        lock.unlock()
        return (true, nil, overrides)
    }

    /// Convenience String-path overload for `applyOverrides(_:projectDir:)`.
    @discardableResult
    public func applyOverrides(
        _ overrides: [String: Any],
        projectDir: String
    ) -> (ok: Bool, error: String?, overrides: [String: Any]) {
        applyOverrides(overrides, projectDir: URL(fileURLWithPath: projectDir))
    }

    public var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isActive
    }

    public var isDryRun: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isDryRun
    }

    public var currentEntrySkill: String {
        lock.lock()
        defer { lock.unlock() }
        return _entrySkill
    }

    public var hasCurrentScript: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _hasCurrentScript
    }

    public var isDefaultBundleLoaded: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _loadedFromDefaultBundle
    }

    public var registeredSkills: [String] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.registeredSkills ?? []
    }

    public var activeCallStack: [String] {
        lock.lock()
        let active = _isActive
        let h = host
        lock.unlock()
        return active ? (h?.activeCallStack ?? []) : []
    }

    /// Loads and activates the dependency-ordered JS Skill FSM bundle from `<projectDir>/config/fsm/`.
    /// Missing optional files are skipped gracefully; fails only if `entrySkill` is not registered or JS evaluation fails.
    @discardableResult
    public func loadDefaultBundle(
        projectDir: URL,
        entrySkill: String = "main_loop",
        dryRun: Bool = false
    ) -> (ok: Bool, error: String?) {
        ensureInitialized(projectDir: projectDir.path)
        autoLoadOverridesIfPresent(projectDir: projectDir, onlyIfNotLoaded: false)
        let fsmDir = projectDir.appendingPathComponent("config/fsm", isDirectory: true)
        var scripts: [String] = []
        for filename in Self.defaultBundleFiles {
            let fileURL = fsmDir.appendingPathComponent(filename)
            guard FileManager.default.fileExists(atPath: fileURL.path) else { continue }
            if let src = try? String(contentsOf: fileURL, encoding: .utf8), !src.isEmpty {
                scripts.append("// --- \(filename) ---\n" + src)
            }
        }
        if scripts.isEmpty {
            let msg = "No default FSM scripts found in \(fsmDir.path); entry skill '\(entrySkill)' not registered"
            lock.lock()
            _lastError = msg
            lock.unlock()
            return (false, msg)
        }
        let primaryResult = hotReload(
            projectDir: projectDir.path,
            taskScripts: scripts,
            entrySkill: entrySkill,
            entryCfg: [:],
            activate: true,
            dryRun: dryRun
        )
        let result: Result<Void, Error>
        if case .failure(let err) = primaryResult,
           entrySkill == "main_loop",
           err.localizedDescription.contains("Entry skill not found") {
            // Backward-compatible fallback if an older bundle does not yet register `main_loop`
            result = hotReload(
                projectDir: projectDir.path,
                taskScripts: scripts,
                entrySkill: "steal_and_sell_car",
                entryCfg: [:],
                activate: true,
                dryRun: dryRun
            )
        } else {
            result = primaryResult
        }
        switch result {
        case .success:
            lock.lock()
            _loadedFromDefaultBundle = true
            lock.unlock()
            return (true, nil)
        case .failure(let err):
            return (false, err.localizedDescription)
        }
    }

    /// Convenience String-path overload for `loadDefaultBundle(projectDir:entrySkill:dryRun:)`.
    @discardableResult
    public func loadDefaultBundle(
        projectDir: String,
        entrySkill: String = "main_loop",
        dryRun: Bool = false
    ) -> (ok: Bool, error: String?) {
        loadDefaultBundle(projectDir: URL(fileURLWithPath: projectDir), entrySkill: entrySkill, dryRun: dryRun)
    }

    /// Re-initializes and activates the currently loaded Slot 2 script (e.g., custom script loaded via `/api/v3/fsm/load` or after `stop()`).
    @discardableResult
    public func activateCurrentScript(
        entrySkill: String? = nil,
        entryCfg: [String: Any] = [:],
        dryRun: Bool? = nil
    ) -> (ok: Bool, error: String?) {
        lock.lock()
        guard let h = host, _hasCurrentScript else {
            lock.unlock()
            return (false, "No current script loaded")
        }
        let targetSkill = (entrySkill?.isEmpty == false) ? entrySkill! : _entrySkill
        let nextDryRun = dryRun ?? _isDryRun
        lock.unlock()

        let result = h.restartCurrent(entrySkill: targetSkill, entryCfg: entryCfg)
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            _entrySkill = targetSkill
            _isActive = true
            _isDryRun = nextDryRun
            _stepCount = 0
            _lastResult = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
            return (true, nil)
        case .failure(let err):
            _lastError = err.localizedDescription
            return (false, err.localizedDescription)
        }
    }

    public func hotReload(
        projectDir: String,
        taskScripts: [String],
        entrySkill: String,
        entryCfg: [String: Any] = [:],
        activate: Bool = true,
        dryRun: Bool = false
    ) -> Result<Void, Error> {
        ensureInitialized(projectDir: projectDir)
        autoLoadOverridesIfPresent(projectDir: URL(fileURLWithPath: projectDir), onlyIfNotLoaded: false)
        lock.lock()
        guard let h = host else {
            lock.unlock()
            return .failure(NSError(domain: "V3MinimalFSM", code: 10, userInfo: [NSLocalizedDescriptionKey: "Host not initialized"]))
        }
        lock.unlock()

        let result = h.hotReload(taskScripts: taskScripts, entrySkill: entrySkill, entryCfg: entryCfg)
        if case .success = result, !activate {
            h.stop()
        }
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            if _hasCurrentScript {
                _previousEntrySkill = _entrySkill
                _hasPreviousScript = true
            }
            _hasCurrentScript = true
            _loadedFromDefaultBundle = false
            _entrySkill = entrySkill
            _isActive = activate
            _isDryRun = dryRun
            _stepCount = 0
            _lastResult = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
        case .failure(let err):
            _lastError = err.localizedDescription
        }
        return result
    }

    public func rollback(projectDir: String, entrySkill: String? = nil, activate: Bool = true) -> Result<Void, Error> {
        ensureInitialized(projectDir: projectDir)
        lock.lock()
        guard let h = host else {
            lock.unlock()
            return .failure(NSError(domain: "V3MinimalFSM", code: 10, userInfo: [NSLocalizedDescriptionKey: "Host not initialized"]))
        }
        let targetSkill = (entrySkill?.isEmpty == false) ? entrySkill! : (_previousEntrySkill ?? _entrySkill)
        lock.unlock()

        let result = h.rollback(entrySkill: targetSkill)
        if case .success = result, !activate {
            h.stop()
        }
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            _entrySkill = targetSkill
            _loadedFromDefaultBundle = false
            _isActive = activate
            _stepCount = 0
            _lastResult = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
        case .failure(let err):
            _lastError = err.localizedDescription
        }
        return result
    }

    public func stop() {
        lock.lock()
        let h = host
        _isActive = false
        _isDryRun = false
        lock.unlock()
        h?.stop()
    }

    public func step(obs: MinimalObs) -> MinimalStepResult? {
        lock.lock()
        guard _isActive, let h = host else {
            lock.unlock()
            return nil
        }
        lock.unlock()

        let t0 = CFAbsoluteTimeGetCurrent()
        let res = h.step(obs: obs)
        let stepMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        lock.lock()
        _stepCount += 1
        _lastResult = res
        _lastStepMs = stepMs
        _lastStepAt = Date().timeIntervalSince1970
        if res.emergencyStop || res.taskDone {
            _isActive = false
        }
        lock.unlock()
        return res
    }

    public func probeMatch(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
        let detail = matcher.matchDetailed(frame: frame, roi: roi, sig: sig)
        return detail
    }

    public func statusDictionary() -> [String: Any] {
        lock.lock()
        let h = host
        let activeSnapshot = _isActive
        let matchDiag = matcher.lastDetail
        var dict: [String: Any] = [
            "initialized": h != nil,
            "active": activeSnapshot,
            "dryRun": _isDryRun,
            "entrySkill": _entrySkill,
            "hasCurrentScript": _hasCurrentScript,
            "hasPreviousScript": _hasPreviousScript,
            "staticGuardsPath": staticGuardsPath,
            "staticGuardsLoadedFromDisk": staticGuardsLoadedFromDisk,
            "stepCount": _stepCount,
            "lastStepMs": (_lastStepMs * 1000).rounded() / 1000,
            "lastLoadedAt": _lastLoadedAt,
            "lastStepAt": _lastStepAt,
            "overridesLoaded": _overridesLoaded,
            "overridesUpdatedAt": _lastOverridesUpdatedAt,
            "overridesNodeCount": (_overridesDict["nodeParams"] as? [String: Any])?.count ?? 0,
            "overridesCustomConditionCount": (_overridesDict["customConditions"] as? [Any])?.count ?? 0,
            "lastMatch": matchDiag.toDictionary()
        ]
        if let err = _lastError {
            dict["lastError"] = err
        }
        if let res = _lastResult {
            dict["lastTag"] = res.action.tag
            dict["emergencyStop"] = res.emergencyStop
            dict["stopReason"] = res.stopReason ?? ""
            dict["taskDone"] = res.taskDone
            dict["guardFlags"] = res.guardFlags
            dict["lastAction"] = [
                "lx": (res.action.lx * 1000).rounded() / 1000,
                "ly": (res.action.ly * 1000).rounded() / 1000,
                "rx": (res.action.rx * 1000).rounded() / 1000,
                "ry": (res.action.ry * 1000).rounded() / 1000,
                "r2": (res.action.r2 * 1000).rounded() / 1000,
                "l2": (res.action.l2 * 1000).rounded() / 1000,
                "buttons": res.action.buttons,
                "tag": res.action.tag
            ]
        } else {
            dict["lastTag"] = ""
            dict["emergencyStop"] = false
            dict["stopReason"] = ""
            dict["taskDone"] = false
            dict["guardFlags"] = [:]
        }
        lock.unlock()

        dict["registeredSkills"] = h?.registeredSkills ?? []
        dict["activeCallStack"] = activeSnapshot ? (h?.activeCallStack ?? []) : []
        return dict
    }
}
