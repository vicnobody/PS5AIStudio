// V3MinimalCPUFeatureMatcher.swift — Pure CPU (vImage + BGRA, 0% Metal GPU) QTE feature matcher
// & signature extractor for PS5 AI Studio.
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
    private var _lastFrameRef: CVPixelBuffer? = nil
    private var _lastRoi: [Double] = []
    private var _lastSigId: String = ""
    private var _lastEvalTs: CFAbsoluteTime = 0
    /// Multi-signature per-CVPixelBuffer cache (retains the single active frame reference to prevent CVPixelBufferPool pointer-reuse ABA aliasing!).
    private var _cachedFrameRef: CVPixelBuffer? = nil
    private var _frameCache: [String: V3MinimalMatchDetail] = [:]
    /// Per-(roi,sig) cross-frame rate-limit cache (cuts 3,330 calls/10s over-polling down to ~12 Hz per signature!).
    private var _throttledCache: [String: (ts: CFAbsoluteTime, detail: V3MinimalMatchDetail)] = [:]
    private let metalEngine: V3MetalFeatureMatcherEngine

    /// Enables Apple M4 Metal GPU 2D parallel ROI feature matching (automatic CPU fallback when unavailable).
    public var preferMetalGPU: Bool = true
    /// Master toggle for continuous live EventROI matching (`false` = 0% GPU/CPU scan overhead when disabled by user!).
    public var continuousEventROIEnabled: Bool = true
    /// Minimum interval (sec) between repeated live JS `cv.match` dispatches for the same `(roi, signature)` across frames (~12 Hz).
    public var minLiveMatchIntervalSec: Double = 0.085
    /// Optional telemetry hook invoked with GPU latency (ms) whenever a match runs on Metal GPU.
    public var onGpuMatchTelemetry: (@Sendable (Double) -> Void)? = nil

    public var isMetalGPUActive: Bool {
        preferMetalGPU && metalEngine.isMetalActive
    }

    /// Target virtual frame height for scale-invariant matching (matches 426x240 reference frames).
    public let targetVirtualHeight: Double

    public init(targetVirtualHeight: Double = 240.0, preferMetalGPU: Bool = true) {
        self.targetVirtualHeight = targetVirtualHeight
        self.preferMetalGPU = preferMetalGPU
        self.metalEngine = V3MetalFeatureMatcherEngine(preferMetal: preferMetalGPU)
    }

    public var lastDetail: V3MinimalMatchDetail {
        diagLock.lock()
        defer { diagLock.unlock() }
        return _lastDetail
    }

    private static func makeFrameCacheKey(roi: [Double], sig: [String: Any]) -> String? {
        guard roi.count >= 4 else { return nil }
        let r0 = Int((roi[0] * 1000.0).rounded())
        let r1 = Int((roi[1] * 1000.0).rounded())
        let r2 = Int((roi[2] * 1000.0).rounded())
        let r3 = Int((roi[3] * 1000.0).rounded())
        let sigId = (sig["id"] as? String) ?? ""
        if !sigId.isEmpty {
            return "\(sigId)|\(r0),\(r1),\(r2),\(r3)"
        }
        // Deterministic fingerprint even for unnamed JS signatures (prevents cache bypass & 6x/frame GPU storms!)
        let bc = Int((((sig["brightCoreThreshold"] as? Double) ?? 0.0) * 1000.0).rounded())
        let gb = Int((((sig["gateBase"] as? Double) ?? 0.0) * 1000.0).rounded())
        let mt = Int((((sig["matchThreshold"] as? Double) ?? 0.0) * 1000.0).rounded())
        let ct = sig["chromaTint"] as? [String: Any]
        let cR = Int((((ct?["hotRedMinR"] as? Double) ?? (ct?["minR"] as? Double) ?? 0.0) * 10.0).rounded())
        let cRG = Int((((ct?["hotRedMinRG"] as? Double) ?? (ct?["minRG"] as? Double) ?? 0.0) * 10.0).rounded())
        let rc = sig["radialContrast"] as? [String: Any]
        let rO = Int((((rc?["rOuterFracH"] as? Double) ?? 0.0) * 1000.0).rounded())
        let ps = (sig["patchSize"] as? Int) ?? 0
        return "anon_\(bc)_\(gb)_\(mt)_\(cR)_\(cRG)_\(rO)_\(ps)|\(r0),\(r1),\(r2),\(r3)"
    }

    public func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double {
        guard continuousEventROIEnabled else { return 0.0 }
        let sigId = (sig["id"] as? String) ?? ""
        let cacheKey = Self.makeFrameCacheKey(roi: roi, sig: sig)
        let now = CFAbsoluteTimeGetCurrent()
        diagLock.lock()
        if let pb = frame, let cached = _cachedFrameRef, cached === pb, let ck = cacheKey, let hit = _frameCache[ck] {
            _lastDetail = hit
            diagLock.unlock()
            return hit.score
        }
        if minLiveMatchIntervalSec > 0, let ck = cacheKey, let prev = _throttledCache[ck], (now - prev.ts) < minLiveMatchIntervalSec {
            _lastDetail = prev.detail
            diagLock.unlock()
            return prev.detail.score
        }
        let sameFrame = (frame != nil && _lastFrameRef != nil && frame === _lastFrameRef && roi == _lastRoi && sigId == _lastSigId && !sigId.isEmpty)
        if sameFrame {
            let cached = _lastDetail.score
            diagLock.unlock()
            return cached
        }
        diagLock.unlock()

        let detail = matchDetailed(frame: frame, roi: roi, sig: sig)
        diagLock.lock()
        _lastDetail = detail
        _lastFrameRef = frame
        _lastRoi = roi
        _lastSigId = sigId
        _lastEvalTs = now
        if let ck = cacheKey {
            if _throttledCache.count >= 64 { _throttledCache.removeAll(keepingCapacity: true) }
            _throttledCache[ck] = (now, detail)
        }
        if let pb = frame, let ck = cacheKey {
            if _cachedFrameRef == nil || _cachedFrameRef !== pb {
                _cachedFrameRef = pb
                _frameCache.removeAll(keepingCapacity: true)
            }
            if _frameCache.count < 32 {
                _frameCache[ck] = detail
            }
        }
        diagLock.unlock()
        return detail.score
    }

    public func matchDetailed(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
        guard let pb = frame else { return .zero }
        let cacheKey = Self.makeFrameCacheKey(roi: roi, sig: sig)
        if let ck = cacheKey {
            diagLock.lock()
            if let cached = _cachedFrameRef, cached === pb, let hit = _frameCache[ck] {
                diagLock.unlock()
                return hit
            }
            diagLock.unlock()
        }
        let result: V3MinimalMatchDetail
        if preferMetalGPU,
           let gpuRes = metalEngine.matchPixelBuffer(pb, roi: roi, sig: sig, targetVirtualHeight: targetVirtualHeight) {
            onGpuMatchTelemetry?(gpuRes.computeMs)
            result = gpuRes
        } else {
            result = matchDetailedCPUOnly(frame: pb, roi: roi, sig: sig)
        }
        if let ck = cacheKey {
            diagLock.lock()
            if _cachedFrameRef == nil || _cachedFrameRef !== pb {
                _cachedFrameRef = pb
                _frameCache.removeAll(keepingCapacity: true)
            }
            if _frameCache.count < 32 {
                _frameCache[ck] = result
            }
            diagLock.unlock()
        }
        return result
    }

    /// Explicit pure-CPU fallback / parity reference path (`vImageScale_ARGB8888` + ring scan).
    public func matchDetailedCPUOnly(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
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

                        // Stage 2: Exact fine refinement (stride 1 on small <=48x48 ROIs, stride 2 on large ROIs) around Top-6 peaks
                        let fineStride = (cw <= 48 && ch <= 48) ? 1 : 2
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
                                    fx += fineStride
                                }
                                fy += fineStride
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
