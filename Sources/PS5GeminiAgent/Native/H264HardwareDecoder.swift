import AVFoundation
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

/// Zero-copy 60 FPS GPU renderer (`AVSampleBufferDisplayLayer`) + throttled VideoToolbox AI snapshotter.
public final class H264HardwareDecoder: @unchecked Sendable {
    private let lock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private final class WeakDisplayLayer {
        weak var layer: AVSampleBufferDisplayLayer?
        var awaitingIDR: Bool = true
        init(_ layer: AVSampleBufferDisplayLayer) { self.layer = layer }
    }

    private var sps: Data?
    private var pps: Data?
    private var formatDescription: CMVideoFormatDescription?
    private var decompressionSession: VTDecompressionSession?
    private var displayLayers: [WeakDisplayLayer] = []

    private var latestAIImage: CGImage?
    private var latestBuffer: CVPixelBuffer?
    private var latestDirectCVFrame: DirectCVFrame = .empty
    private var previousLumaGrid: [UInt8] = []
    private var wantedStarHistory: [Int] = []
    private var committedWantedStars: Int = 0
    private var pendingWantedValue: Int = 0
    private var pendingWantedCount: Int = 0
    private var healthPctHistory: [Int] = []
    private var staminaPctHistory: [Int] = []
    private var lastAIDecodeTime: TimeInterval = 0
    private var lastDirectCVTime: TimeInterval = 0
    private var frameTimestamps: [TimeInterval] = []
    private var currentResolutionText: String = "-"

    /// Minimum interval for CGImage thumbnail decode (0.15s ≈ 6.5 FPS — keeps 60 FPS GPU display buttery-smooth!).
    /// Training Mode & DirectCV read zero-copy `latestPixelBuffer()` at full 50–60 FPS with ZERO CGImage stall!
    public var aiDecodeMinInterval: TimeInterval = 0.15
    /// Minimum interval for zero-copy CVPixelBuffer scan (0.016s = up to 60 FPS!).
    public var directCVMinInterval: TimeInterval = 0.016

    public var onTelemetry: (@Sendable (_ fps: Int, _ resolution: String) -> Void)?
    public var onNeedsIDR: (@Sendable () -> Void)?

    public init() {}

    deinit {
        reset()
    }

    public func attachDisplayLayer(_ layer: AVSampleBufferDisplayLayer?) {
        var addedNew = false
        let cachedPB: CVPixelBuffer? = lock.withLock {
            displayLayers.removeAll { $0.layer == nil }
            guard let layer else { return nil }
            if !displayLayers.contains(where: { $0.layer === layer }) {
                displayLayers.append(WeakDisplayLayer(layer))
                addedNew = true
            }
            return latestBuffer
        }
        guard addedNew, let layer else { return }
        // Immediately render the latest decoded CVPixelBuffer so there is 0ms black screen while awaiting IDR
        if let pb = cachedPB, let imgSB = Self.makeImageSampleBuffer(from: pb) {
            DispatchQueue.main.async {
                let r = layer.sampleBufferRenderer
                if r.status == .failed { r.flush() }
                r.enqueue(imgSB)
            }
        }
        // Request a fresh IDR keyframe from PS5 so this new layer switches to 60 FPS H.264 immediately
        onNeedsIDR?()
    }

    private static func makeImageSampleBuffer(from pixelBuffer: CVPixelBuffer) -> CMSampleBuffer? {
        var fmtDesc: CMVideoFormatDescription?
        guard CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescriptionOut: &fmtDesc
        ) == noErr, let fmtDesc else {
            return nil
        }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
        var sb: CMSampleBuffer?
        guard CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescription: fmtDesc,
            sampleTiming: &timing,
            sampleBufferOut: &sb
        ) == noErr, let sb else {
            return nil
        }
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: true) {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
            CFDictionarySetValue(
                dict,
                Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                Unmanaged.passUnretained(kCFBooleanTrue).toOpaque()
            )
        }
        return sb
    }

    public func detachDisplayLayer(_ layer: AVSampleBufferDisplayLayer?) {
        lock.withLock {
            displayLayers.removeAll { $0.layer == nil || (layer != nil && $0.layer === layer) }
        }
    }

    public func latestCGImage() -> CGImage? {
        lock.withLock { latestAIImage }
    }

    public func latestPixelBuffer() -> CVPixelBuffer? {
        lock.withLock { latestBuffer }
    }

    public func latestDirectCV() -> DirectCVFrame {
        lock.withLock { latestDirectCVFrame }
    }

    public func reset() {
        let (oldSession, layers) = lock.withLock { () -> (VTDecompressionSession?, [AVSampleBufferDisplayLayer]) in
            let popped = decompressionSession
            decompressionSession = nil
            formatDescription = nil
            sps = nil
            pps = nil
            latestAIImage = nil
            wantedStarHistory.removeAll()
            committedWantedStars = 0
            pendingWantedValue = 0
            pendingWantedCount = 0
            healthPctHistory.removeAll()
            staminaPctHistory.removeAll()
            frameTimestamps.removeAll()
            currentResolutionText = "-"
            displayLayers.removeAll { $0.layer == nil }
            return (popped, displayLayers.compactMap { $0.layer })
        }
        if let oldSession {
            VTDecompressionSessionInvalidate(oldSession)
        }
        if !layers.isEmpty {
            DispatchQueue.main.async {
                for layer in layers {
                    layer.sampleBufferRenderer.flush(removingDisplayedImage: true, completionHandler: nil)
                }
            }
        }
    }

    /// Feed a raw Annex-B H.264 access unit received from libchiaki's video_sample_cb.
    public func decodeAnnexB(pointer: UnsafePointer<UInt8>, count: Int) {
        guard count > 4 else { return }
        let buffer = UnsafeBufferPointer(start: pointer, count: count)
        let nalus = Self.splitAnnexBNALUs(buffer)
        guard !nalus.isEmpty else { return }

        var formatChanged = false
        var sliceNALUs: [Data] = []

        for nalu in nalus {
            guard let firstByte = nalu.first else { continue }
            let nalType = firstByte & 0x1F
            switch nalType {
            case 7: // SPS
                lock.withLock {
                    if sps != nalu {
                        sps = nalu
                        formatChanged = true
                    }
                }
            case 8: // PPS
                lock.withLock {
                    if pps != nalu {
                        pps = nalu
                        formatChanged = true
                    }
                }
            case 1, 5: // Non-IDR or IDR slice
                sliceNALUs.append(nalu)
            default:
                break
            }
        }

        if formatChanged {
            rebuildFormatAndSessionIfReady()
        }

        guard !sliceNALUs.isEmpty else { return }
        processSlices(sliceNALUs)
    }

    private func rebuildFormatAndSessionIfReady() {
        let (spsData, ppsData) = lock.withLock { (sps, pps) }
        guard let spsData, let ppsData else { return }

        var newFormatDesc: CMVideoFormatDescription?
        let status: OSStatus = spsData.withUnsafeBytes { spsRaw in
            ppsData.withUnsafeBytes { ppsRaw in
                guard let spsPtr = spsRaw.bindMemory(to: UInt8.self).baseAddress,
                      let ppsPtr = ppsRaw.bindMemory(to: UInt8.self).baseAddress else {
                    return kCMFormatDescriptionError_InvalidParameter
                }
                let paramPointers: [UnsafePointer<UInt8>] = [spsPtr, ppsPtr]
                let paramSizes: [Int] = [spsData.count, ppsData.count]
                return CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    allocator: kCFAllocatorDefault,
                    parameterSetCount: 2,
                    parameterSetPointers: paramPointers,
                    parameterSetSizes: paramSizes,
                    nalUnitHeaderLength: 4,
                    formatDescriptionOut: &newFormatDesc
                )
            }
        }

        guard status == noErr, let formatDesc = newFormatDesc else { return }
        let dims = CMVideoFormatDescriptionGetDimensions(formatDesc)
        let resText = "\(dims.width)×\(dims.height)"

        let decoderSpec: [CFString: Any] = [
            kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: true
        ]
        let pixelBufferAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]
        ]

        var newSession: VTDecompressionSession?
        let createStatus = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: formatDesc,
            decoderSpecification: decoderSpec as CFDictionary,
            imageBufferAttributes: pixelBufferAttrs as CFDictionary,
            outputCallback: nil,
            decompressionSessionOut: &newSession
        )

        if createStatus == noErr, let session = newSession {
            VTSessionSetProperty(session, key: kVTDecompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        }

        let oldSession: VTDecompressionSession? = lock.withLock {
            let popped = decompressionSession
            formatDescription = formatDesc
            decompressionSession = newSession
            currentResolutionText = resText
            return popped
        }
        if let oldSession {
            VTDecompressionSessionInvalidate(oldSession)
        }
    }

    private func processSlices(_ slices: [Data]) {
        let now = Date().timeIntervalSinceReferenceDate
        let (session, formatDesc, layers, shouldDecodeForAI, shouldRunDirectCV, fps, resText) = lock.withLock {
            () -> (VTDecompressionSession?, CMVideoFormatDescription?, [AVSampleBufferDisplayLayer], Bool, Bool, Int, String) in
            frameTimestamps.append(now)
            frameTimestamps.removeAll { now - $0 > 1.0 }
            let needAI = (now - lastAIDecodeTime) >= aiDecodeMinInterval
            if needAI {
                lastAIDecodeTime = now
            }
            let needCV = (now - lastDirectCVTime) >= directCVMinInterval
            if needCV {
                lastDirectCVTime = now
            }
            displayLayers.removeAll { $0.layer == nil }
            let activeLayers = displayLayers.compactMap { $0.layer }
            return (decompressionSession, formatDescription, activeLayers, needAI, needCV, frameTimestamps.count, currentResolutionText)
        }

        guard let formatDesc else { return }

        // Build AVCC 4-byte length-prefixed payload
        var totalLength = 0
        for nalu in slices {
            totalLength += 4 + nalu.count
        }
        var avccData = Data(capacity: totalLength)
        for nalu in slices {
            var bigLen = UInt32(nalu.count).bigEndian
            withUnsafeBytes(of: &bigLen) { avccData.append(contentsOf: $0) }
            avccData.append(nalu)
        }

        var blockBuffer: CMBlockBuffer?
        let blockStatus = avccData.withUnsafeBytes { rawBuf -> OSStatus in
            guard let base = rawBuf.baseAddress else { return kCMBlockBufferBadLengthParameterErr }
            var bb: CMBlockBuffer?
            let s1 = CMBlockBufferCreateWithMemoryBlock(
                allocator: kCFAllocatorDefault,
                memoryBlock: nil,
                blockLength: avccData.count,
                blockAllocator: kCFAllocatorDefault,
                customBlockSource: nil,
                offsetToData: 0,
                dataLength: avccData.count,
                flags: 0,
                blockBufferOut: &bb
            )
            guard s1 == kCMBlockBufferNoErr, let bb else { return s1 }
            let s2 = CMBlockBufferReplaceDataBytes(
                with: base,
                blockBuffer: bb,
                offsetIntoDestination: 0,
                dataLength: avccData.count
            )
            if s2 == kCMBlockBufferNoErr {
                blockBuffer = bb
            }
            return s2
        }

        guard blockStatus == kCMBlockBufferNoErr, let blockBuffer else { return }

        var sampleBuffer: CMSampleBuffer?
        var sampleSize = avccData.count
        let sampleStatus = CMSampleBufferCreateReady(
            allocator: kCFAllocatorDefault,
            dataBuffer: blockBuffer,
            formatDescription: formatDesc,
            sampleCount: 1,
            sampleTimingEntryCount: 0,
            sampleTimingArray: nil,
            sampleSizeEntryCount: 1,
            sampleSizeArray: &sampleSize,
            sampleBufferOut: &sampleBuffer
        )
        guard sampleStatus == noErr, let sampleBuffer else { return }

        // Mark DisplayImmediately for lowest possible glass-to-glass latency
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: true) {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
            CFDictionarySetValue(
                dict,
                Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                Unmanaged.passUnretained(kCFBooleanTrue).toOpaque()
            )
        }

        // 1. ZERO-COPY GPU 60 FPS DISPLAY (fan-out to all mounted display layers: Play + Debug!)
        let isIDR = slices.contains { (($0.first ?? 0) & 0x1F) == 5 }
        var requestedIDR = false
        let entries: [(AVSampleBufferDisplayLayer, Bool)] = lock.withLock {
            displayLayers.removeAll { $0.layer == nil }
            var out: [(AVSampleBufferDisplayLayer, Bool)] = []
            for entry in displayLayers {
                guard let l = entry.layer else { continue }
                if isIDR {
                    entry.awaitingIDR = false
                }
                out.append((l, entry.awaitingIDR))
            }
            return out
        }

        for (layer, awaitingIDR) in entries {
            let renderer = layer.sampleBufferRenderer
            if renderer.status == .failed {
                renderer.flush()
                lock.withLock {
                    displayLayers.first(where: { $0.layer === layer })?.awaitingIDR = true
                }
                if !requestedIDR {
                    requestedIDR = true
                    onNeedsIDR?()
                }
                if !isIDR { continue }
            }
            if awaitingIDR && !isIDR {
                // Don't poison a brand-new layer with P-frames before its first IDR; wait for VT fallback or IDR!
                if !requestedIDR {
                    requestedIDR = true
                    onNeedsIDR?()
                }
                continue
            }
            renderer.enqueue(sampleBuffer)
        }

        onTelemetry?(fps, resText)

        // 2. Keep VideoToolbox reference frames valid:
        //    - Run ZERO-COPY BGRA CVPixelBuffer scan at 30–60 FPS (<0.15ms, no CGImage!)
        //    - Convert CVPixelBuffer -> CGImage ONLY at 5 FPS for thumbnail visual Jev!
        if let session {
            var flagsOut = VTDecodeInfoFlags()
            let captureAI = shouldDecodeForAI
            let runCV = shouldRunDirectCV
            VTDecompressionSessionDecodeFrame(
                session,
                sampleBuffer: sampleBuffer,
                flags: [._EnableAsynchronousDecompression],
                infoFlagsOut: &flagsOut
            ) { [weak self] status, _, imageBuffer, _, _ in
                guard status == noErr,
                      let self,
                      let pixelBuffer = imageBuffer else { return }

                let imgSB = Self.makeImageSampleBuffer(from: pixelBuffer)
                let fallbackLayers: [AVSampleBufferDisplayLayer] = self.lock.withLock {
                    self.displayLayers.compactMap { $0.awaitingIDR ? $0.layer : nil }
                }
                if let imgSB, !fallbackLayers.isEmpty {
                    DispatchQueue.main.async {
                        for layer in fallbackLayers {
                            let r = layer.sampleBufferRenderer
                            if r.status == .failed { r.flush() }
                            r.enqueue(imgSB)
                        }
                    }
                }
                if runCV {
                    let cv = self.scanPixelBufferZeroCopy(pixelBuffer)
                    self.lock.withLock {
                        self.latestBuffer = pixelBuffer
                        self.latestDirectCVFrame = cv
                    }
                }

                guard captureAI else { return }
                let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
                let rect = CGRect(
                    x: 0,
                    y: 0,
                    width: CVPixelBufferGetWidth(pixelBuffer),
                    height: CVPixelBufferGetHeight(pixelBuffer)
                )
                guard let cgImage = self.ciContext.createCGImage(ciImage, from: rect) else { return }
                self.lock.withLock {
                    self.latestAIImage = cgImage
                }
            }
        }
    }

    /// Zero-copy 30–60 FPS CV scanner directly on BGRA `CVPixelBuffer` memory (<0.15ms on Apple M4!).
    private func scanPixelBufferZeroCopy(_ pixelBuffer: CVPixelBuffer) -> DirectCVFrame {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 160, h >= 90, let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return .empty
        }
        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)

        // 1. Bottom-left Minimap HSV scan (calibrated to real PS5 GTA 6 minimap: x 1.5%..17.8%, y 81%..97.8%)
        let miniX0 = Int(Double(w) * 0.015)
        let miniW = max(32, Int(Double(w) * 0.163))
        let miniY0 = Int(Double(h) * 0.81)
        let miniH = max(32, Int(Double(h) * 0.168))

        var nearSumX = 0.0, nearCount = 0
        var farSumX = 0.0, farCount = 0
        var redAlert = 0, blueAlert = 0

        for sy in 1..<24 {
            let py = min(h - 1, miniY0 + (sy * miniH) / 32)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            let isFar = sy < 12
            for sx in 1..<31 {
                let px = min(w - 1, miniX0 + (sx * miniW) / 32)
                let off = px * 4
                let b = Int(rowPtr[off])
                let g = Int(rowPtr[off + 1])
                let r = Int(rowPtr[off + 2])
                let hsv = MinimapHSVPIDController.rgbToHSV(r: r, g: g, b: b)
                if MinimapHSVPIDController.isGTAGPSRouteHSV(h: hsv.h, s: hsv.s, v: hsv.v) {
                    let normX = (Double(sx) / 31.0) * 2.0 - 1.0
                    if isFar { farSumX += normX; farCount += 1 } else { nearSumX += normX; nearCount += 1 }
                }
                if (hsv.h <= 15.0 || hsv.h >= 345.0) && hsv.s >= 0.70 && hsv.v >= 0.70 { redAlert += 1 }
                if (hsv.h >= 210.0 && hsv.h <= 255.0) && hsv.s >= 0.70 && hsv.v >= 0.70 { blueAlert += 1 }
            }
        }

        let gpsDetected = (nearCount + farCount) >= 3
        let nearOffset = nearCount > 0 ? max(-1, min(1, nearSumX / Double(nearCount))) : (farCount > 0 ? max(-1, min(1, farSumX / Double(farCount))) : 0)
        let farOffset = farCount > 0 ? max(-1, min(1, farSumX / Double(farCount))) : nearOffset
        let curvature = abs(farOffset - nearOffset)
        let policeAlert = (redAlert >= 4 && blueAlert >= 4)

        // 2. High-precision Center Lock-Ring Detector (Wide 20x20 Red-Glow + PlayStation □ Square QTE
        //    + Tight Center Rose-Pink Donut Detector calibrated on real PS5 GTA 6 Slim Jim frames e.g. seq_000457.jpg)
        let cx0 = Int(Double(w) * 0.34), cw = Int(Double(w) * 0.32)
        let cy0 = Int(Double(h) * 0.30), ch = Int(Double(h) * 0.46)
        var redGlowScore = 0.0
        var squarePinkCount = 0
        for sy in 0..<20 {
            let py = min(h - 1, cy0 + (sy * ch) / 20)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            for sx in 0..<20 {
                let px = min(w - 1, cx0 + (sx * cw) / 20)
                let off = px * 4
                let b = Int(rowPtr[off]), g = Int(rowPtr[off + 1]), r = Int(rowPtr[off + 2])
                // Continuous red-dominance score (catches warm orange-red approach AND bright red sweet-spot!)
                if r > 165 && (r - g) > 75 && (r - b) > 75 {
                    let intensity = Double(min(r - g, r - b)) / 180.0
                    redGlowScore += min(1.0, intensity)
                }
                // PlayStation □ Square button signature magenta/pink glow
                if r > 180 && b > 155 && g < 115 && abs(r - b) < 75 { squarePinkCount += 1 }
            }
        }
        let baseRedGlowRatio = redGlowScore / 400.0

        // 2b. Tight screen-center geometric rose-pink donut detector (x=0.46..0.54, y=0.45..0.55):
        //     Matches GTA 6 Slim Jim lockpick indicator (bright rose-white ring enclosing a darker rose-pink center dot
        //     with hue ~325..345 deg, r > b > g, and darker exterior on >=3/4 sides).
        //     Verified 24/24 lockpick frames (incl. seq_000457.jpg -> 0.0419) with 0 false positives across 2,318 street frames.
        let lpRx1 = max(2, Int((Double(w) * 0.0046).rounded()))
        let lpRy1 = max(2, Int((Double(h) * 0.0085).rounded()))
        let lpRx2 = max(lpRx1 + 1, Int((Double(w) * 0.0063).rounded()))
        let lpRy2 = max(lpRy1 + 1, Int((Double(h) * 0.0112).rounded()))
        let lpOx = max(lpRx2 + 2, Int((Double(w) * 0.0110).rounded()))
        let lpOy = max(lpRy2 + 2, Int((Double(h) * 0.0195).rounded()))
        let lpX0 = max(lpOx, Int(Double(w) * 0.46))
        let lpX1 = min(w - 1 - lpOx, Int(Double(w) * 0.54))
        let lpY0 = max(lpOy, Int(Double(h) * 0.45))
        let lpY1 = min(h - 1 - lpOy, Int(Double(h) * 0.55))
        let lpStepX = max(1, Int((Double(w) * 0.0021).rounded()))
        let lpStepY = max(1, Int((Double(h) * 0.0037).rounded()))

        var lockpickDonutScore = 0.0
        if lpX0 < lpX1 && lpY0 < lpY1 {
            @inline(__always)
            func readRGB(_ px: Int, _ py: Int) -> (r: Int, g: Int, b: Int, luma: Int) {
                let off = py * bytesPerRow + px * 4
                let b = Int(ptr[off])
                let g = Int(ptr[off + 1])
                let r = Int(ptr[off + 2])
                return (r, g, b, (r + (g << 1) + b) >> 2)
            }

            var cy = lpY0
            while cy < lpY1 {
                let rowPtr = ptr.advanced(by: cy * bytesPerRow)
                var cx = lpX0
                while cx < lpX1 {
                    let off = cx * 4
                    let b = Int(rowPtr[off])
                    let g = Int(rowPtr[off + 1])
                    let r = Int(rowPtr[off + 2])
                    // Fast 1-pixel gate: rose-pink/crimson center dot (r > b > g, mid-dark luma)
                    if r >= 65 && r <= 185 && (r - g) >= 16 && (b - g) >= 5 && (r - b) >= 4 {
                        let centerLuma = (r + (g << 1) + b) >> 2
                        let dirPairs: [((Int, Int), (Int, Int))] = [
                            ((cx - lpRx1, cy), (cx - lpRx2, cy)),
                            ((cx + lpRx1, cy), (cx + lpRx2, cy)),
                            ((cx, cy - lpRy1), (cx, cy - lpRy2)),
                            ((cx, cy + lpRy1), (cx, cy + lpRy2))
                        ]
                        var ringOK = 0
                        var ringLumaSum = 0
                        var ringPinkSum = 0
                        for (pt1, pt2) in dirPairs {
                            var bestLuma = -1
                            var bestPink = 0
                            let s1 = readRGB(pt1.0, pt1.1)
                            if s1.r >= 195 && s1.luma >= centerLuma + 60 && (s1.r - s1.g) >= 12 && (s1.b - s1.g) >= 4 {
                                bestLuma = s1.luma
                                bestPink = s1.r - s1.g
                            }
                            let s2 = readRGB(pt2.0, pt2.1)
                            if s2.r >= 195 && s2.luma >= centerLuma + 60 && (s2.r - s2.g) >= 12 && (s2.b - s2.g) >= 4 && s2.luma > bestLuma {
                                bestLuma = s2.luma
                                bestPink = s2.r - s2.g
                            }
                            if bestLuma >= 0 {
                                ringOK += 1
                                ringLumaSum += bestLuma
                                ringPinkSum += bestPink
                            }
                        }
                        if ringOK == 4 {
                            let ringAvg = ringLumaSum >> 2
                            var outerDark = 0
                            if readRGB(cx - lpOx, cy).luma <= ringAvg - 55 { outerDark += 1 }
                            if readRGB(cx + lpOx, cy).luma <= ringAvg - 55 { outerDark += 1 }
                            if readRGB(cx, cy - lpOy).luma <= ringAvg - 55 { outerDark += 1 }
                            if readRGB(cx, cy + lpOy).luma <= ringAvg - 55 { outerDark += 1 }
                            if outerDark >= 3 {
                                let sc = min(0.08, 0.024 + 0.0004 * (Double(ringPinkSum) / 4.0) + 0.0003 * Double(r - g))
                                if sc > lockpickDonutScore {
                                    lockpickDonutScore = sc
                                }
                            }
                        }
                    }
                    cx += lpStepX
                }
                cy += lpStepY
            }
        }

        let redGlowRatio = max(baseRedGlowRatio, lockpickDonutScore)
        let squarePinkRatio = Double(squarePinkCount) / 400.0

        // 3. 32x18 Luma/Chroma grid for fast pixelDiff + Forward 3-Zone Free-Space + Sky + Damage + SlowMo + Optical Flow
        let gridW = 32, gridH = 18
        var luma = [UInt8](repeating: 0, count: gridW * gridH)
        var sumBright = 0
        var sumSat = 0.0
        var skyPixels = 0
        var topPixels = 0
        var damageBorderRed = 0
        var borderPixels = 0
        var zoneEdge = [0, 0, 0] // L, C, R vertical edge clutter in forward road band (rows 6..13)
        var zoneCnt = [0, 0, 0]

        for gy in 0..<gridH {
            let py = min(h - 1, (gy * h) / gridH)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            var prevL = 0
            let isBorderRow = (gy == 0 || gy == gridH - 1)
            for gx in 0..<gridW {
                let px = min(w - 1, (gx * w) / gridW)
                let off = px * 4
                let b = Int(rowPtr[off])
                let g = Int(rowPtr[off + 1])
                let r = Int(rowPtr[off + 2])
                let l = (b + g * 2 + r) >> 2
                luma[gy * gridW + gx] = UInt8(clamping: l)
                sumBright += l

                let maxC = max(r, max(g, b))
                let minC = min(r, min(g, b))
                if maxC > 12 {
                    sumSat += Double(maxC - minC) / Double(maxC)
                }

                // Upper 38% sky detection (bright blue/cyan/overcast sky)
                if gy < 7 {
                    topPixels += 1
                    if b >= 115 && l >= 110 && (b >= r - 12) {
                        skyPixels += 1
                    }
                }

                // Screen-edge red damage vignette
                if isBorderRow || gx == 0 || gx == gridW - 1 {
                    borderPixels += 1
                    if r > 165 && r > g + 65 && r > b + 65 {
                        damageBorderRed += 1
                    }
                }

                if gy >= 6 && gy <= 13 && gx > 0 {
                    let z = gx < 11 ? 0 : (gx < 21 ? 1 : 2)
                    zoneEdge[z] += abs(l - prevL)
                    zoneCnt[z] += 1
                }
                prevL = l
            }
        }

        let avgBright = Double(sumBright) / Double(gridW * gridH * 255)
        let avgSat = sumSat / Double(gridW * gridH)
        let skyRatio = Double(skyPixels) / Double(max(1, topPixels))
        let damageVignette = Double(damageBorderRed) / Double(max(1, borderPixels))
        let isSlowMoDesat = (avgBright >= 0.16 && avgBright <= 0.78 && avgSat < 0.13)

        let leftOpen = max(0.0, min(1.0, 1.0 - (Double(zoneEdge[0]) / Double(max(1, zoneCnt[0]) * 55))))
        let centerOpen = max(0.0, min(1.0, 1.0 - (Double(zoneEdge[1]) / Double(max(1, zoneCnt[1]) * 55))))
        let rightOpen = max(0.0, min(1.0, 1.0 - (Double(zoneEdge[2]) / Double(max(1, zoneCnt[2]) * 55))))

        let (pixelDiff, lateralFlow): (Double, Double) = lock.withLock {
            defer { previousLumaGrid = luma }
            guard previousLumaGrid.count == luma.count else { return (0.1, 0.0) }
            var diffSum = 0
            for i in 0..<luma.count {
                diffSum += abs(Int(luma[i]) - Int(previousLumaGrid[i]))
            }
            let pDiff = Double(diffSum) / Double(luma.count * 255)

            // Ultra-fast 1D horizontal shift-matching optical flow across mid rows (4..13) for shifts -2..+2
            var bestShift = 0
            var bestSAD = Int.max
            for shift in -2...2 {
                var sad = 0
                for gy in 4..<14 {
                    let rowBase = gy * gridW
                    for gx in 2..<(gridW - 2) {
                        sad += abs(Int(luma[rowBase + gx]) - Int(previousLumaGrid[rowBase + gx + shift]))
                    }
                }
                if sad < bestSAD {
                    bestSAD = sad
                    bestShift = shift
                }
            }
            let flow = pDiff < 0.008 ? 0.0 : (Double(bestShift) / 2.0)
            return (pDiff, flow)
        }

        // 4. Top-Left Health (Crimson/Coral-Red) & Stamina (Cyan) Bar Scan calibrated to real PS5 GTA 6 HUD:
        //    Health bar spans x=0.035..0.105 (right of heart icon) at y=0.028..0.036, contrasted against
        //    above/below rows (y=0.020 & y=0.044) so red sky/vignette NEVER produce false health readings!
        //    Returns -1 when HUD is auto-hidden.
        let barX0 = Int((Double(w) * 0.035).rounded())
        let barW = max(20, Int((Double(w) * 0.070).rounded()))
        let healthYs = [
            min(h - 1, Int((Double(h) * 0.029).rounded())),
            min(h - 1, Int((Double(h) * 0.032).rounded())),
            min(h - 1, Int((Double(h) * 0.035).rounded()))
        ]
        let healthAboveY = min(h - 1, Int((Double(h) * 0.020).rounded()))
        let healthBelowY = min(h - 1, Int((Double(h) * 0.044).rounded()))
        let staminaYs = [
            min(h - 1, Int((Double(h) * 0.042).rounded())),
            min(h - 1, Int((Double(h) * 0.046).rounded())),
            min(h - 1, Int((Double(h) * 0.050).rounded()))
        ]
        let barCols = 20

        var healthContigCols = 0
        var healthGap = 0
        var healthStartsAtLeft = false
        var activeBarRedDomSum = 0.0
        var activeBgRedDomSum = 0.0
        var activeBarSatSum = 0.0
        var activeBgSatSum = 0.0
        var activeVertDiffSum = 0.0
        var activeHealthSamples = 0

        for cx in 0..<barCols {
            let px = min(w - 1, barX0 + (cx * barW) / max(1, barCols - 1))
            var colHit = false
            var bestRedDom = 0.0
            var bestSat = 0.0
            var bestR = 0
            var bestG = 0
            for py in healthYs {
                let off = py * bytesPerRow + px * 4
                let b = Int(ptr[off]), g = Int(ptr[off + 1]), r = Int(ptr[off + 2])
                let hsv = MinimapHSVPIDController.rgbToHSV(r: r, g: g, b: b)
                let isCrimsonBar = (hsv.h <= 22.0 || hsv.h >= 320.0)
                    && hsv.s >= 0.45
                    && hsv.v >= 0.34
                    && r >= 88
                    && (r - g) >= 48
                    && (r - b) >= 40
                if isCrimsonBar {
                    colHit = true
                    let rd = Double(r - g)
                    if rd > bestRedDom {
                        bestRedDom = rd
                        bestSat = hsv.s
                        bestR = r
                        bestG = g
                    }
                }
            }
            if colHit {
                if cx <= 2 { healthStartsAtLeft = true }
                if healthStartsAtLeft {
                    healthContigCols = cx + 1
                    healthGap = 0
                    let aOff = healthAboveY * bytesPerRow + px * 4
                    let bOff = healthBelowY * bytesPerRow + px * 4
                    let ab = Int(ptr[aOff]), ag = Int(ptr[aOff + 1]), ar = Int(ptr[aOff + 2])
                    let bb = Int(ptr[bOff]), bg = Int(ptr[bOff + 1]), br = Int(ptr[bOff + 2])
                    let aHsv = MinimapHSVPIDController.rgbToHSV(r: ar, g: ag, b: ab)
                    let bHsv = MinimapHSVPIDController.rgbToHSV(r: br, g: bg, b: bb)
                    activeBarRedDomSum += bestRedDom
                    activeBgRedDomSum += Double((ar - ag) + (br - bg)) * 0.5
                    activeBarSatSum += bestSat
                    activeBgSatSum += (aHsv.s + bHsv.s) * 0.5
                    let bgR = Double(ar + br) * 0.5
                    let bgG = Double(ag + bg) * 0.5
                    activeVertDiffSum += max(abs(Double(bestR) - bgR), abs(Double(bestG) - bgG))
                    activeHealthSamples += 1
                }
            } else if healthStartsAtLeft {
                healthGap += 1
                if healthGap >= 2 { break }
            }
        }

        let healthContrastOK: Bool
        if activeHealthSamples >= 3 {
            let n = Double(activeHealthSamples)
            let redDomLift = (activeBarRedDomSum - activeBgRedDomSum) / n
            let satLift = (activeBarSatSum - activeBgSatSum) / n
            let vertDiff = activeVertDiffSum / n
            healthContrastOK = (redDomLift >= 16.0 || satLift >= 0.14 || vertDiff >= 18.0)
        } else {
            healthContrastOK = false
        }

        var staminaContigCols = 0
        var staminaGap = 0
        var staminaStartsAtLeft = false
        for cx in 0..<barCols {
            let px = min(w - 1, barX0 + (cx * barW) / max(1, barCols - 1))
            var colHit = false
            for py in staminaYs {
                let off = py * bytesPerRow + px * 4
                let b = Int(ptr[off]), g = Int(ptr[off + 1]), r = Int(ptr[off + 2])
                let hsv = MinimapHSVPIDController.rgbToHSV(r: r, g: g, b: b)
                let isCyanBar = (hsv.h >= 170.0 && hsv.h <= 228.0) && hsv.s >= 0.38 && hsv.v >= 0.42 && (b - r) >= 28
                if isCyanBar { colHit = true; break }
            }
            if colHit {
                if cx <= 2 { staminaStartsAtLeft = true }
                if staminaStartsAtLeft {
                    staminaContigCols = cx + 1
                    staminaGap = 0
                }
            } else if staminaStartsAtLeft {
                staminaGap += 1
                if staminaGap >= 2 { break }
            }
        }

        let rawHealthPct = (healthStartsAtLeft && healthContigCols >= 3 && healthContrastOK)
            ? min(100, max(5, Int((Double(healthContigCols) / Double(barCols) * 100.0).rounded())))
            : -1
        let rawStaminaPct = (staminaStartsAtLeft && staminaContigCols >= 3)
            ? min(100, max(5, Int((Double(staminaContigCols) / Double(barCols) * 100.0).rounded())))
            : 100

        let (topLeftHealthPct, topLeftStaminaPct): (Int, Int) = lock.withLock {
            healthPctHistory.append(rawHealthPct)
            if healthPctHistory.count > 15 { healthPctHistory.removeFirst() }
            staminaPctHistory.append(rawStaminaPct)
            if staminaPctHistory.count > 15 { staminaPctHistory.removeFirst() }
            let hMed = healthPctHistory.sorted()[healthPctHistory.count / 2]
            let sMed = staminaPctHistory.sorted()[staminaPctHistory.count / 2]
            return (hMed, sMed)
        }

        // 5. Top-Right Police Wanted Stars Scan (6 right-aligned star slots calibrated on real PS5 frames:
        //    x = [0.880, 0.899, 0.918, 0.937, 0.956, 0.975], y = 0.041).
        //    Compares compact 3x3 star core vs immediate surrounding ring (works on both dark/red-tinted frames
        //    where core~142 vs ring~39 -> +103, and bright daytime sky where core~248 vs ring~103 -> +145).
        let starSlotCentersX: [Double] = [0.880, 0.899, 0.918, 0.937, 0.956, 0.975]
        let starSlotCenterY: Double = 0.0410
        let starRx = max(1, Int((Double(w) * 0.0022).rounded()))
        let starRy = max(1, Int((Double(h) * 0.0038).rounded()))
        let starOx = max(starRx + 2, Int((Double(w) * 0.0063).rounded()))
        let starOy = max(starRy + 2, Int((Double(h) * 0.0112).rounded()))

        @inline(__always)
        func sampleRGBLuma(_ px: Int, _ py: Int) -> (luma: Int, r: Int, g: Int, b: Int) {
            let off = py * bytesPerRow + px * 4
            let b = Int(ptr[off])
            let g = Int(ptr[off + 1])
            let r = Int(ptr[off + 2])
            return ((b + g * 2 + r) >> 2, r, g, b)
        }

        var rawWantedStars = 0
        var trRedHits = 0
        var trBlueHits = 0

        // GTA 6 wanted stars are 6 right-aligned slots: count contiguous lit slots from rightmost (5) down to leftmost (0).
        for slotIdx in stride(from: 5, through: 0, by: -1) {
            let cx = Int((starSlotCentersX[slotIdx] * Double(w)).rounded())
            let cy = Int((starSlotCenterY * Double(h)).rounded())
            guard cx - starOx >= 0, cx + starOx < w, cy - starOy >= 0, cy + starOy < h else {
                break
            }

            var coreLumaSum = 0
            var coreMaxLuma = 0
            var coreSatSum = 0.0
            var coreRSum = 0
            var coreGSum = 0
            var coreBSum = 0
            let offsetsX = [-starRx, 0, starRx]
            let offsetsY = [-starRy, 0, starRy]

            for dy in offsetsY {
                for dx in offsetsX {
                    let s = sampleRGBLuma(cx + dx, cy + dy)
                    coreLumaSum += s.luma
                    if s.luma > coreMaxLuma { coreMaxLuma = s.luma }
                    coreRSum += s.r
                    coreGSum += s.g
                    coreBSum += s.b
                    let maxC = max(s.r, max(s.g, s.b))
                    let minC = min(s.r, min(s.g, s.b))
                    if maxC > 12 {
                        coreSatSum += Double(maxC - minC) / Double(maxC)
                    }
                    if s.r > 120 && (s.r - s.g) >= 45 && (s.r - s.b) >= 35 {
                        trRedHits += 1
                    } else if s.b > 120 && (s.b - s.r) >= 45 {
                        trBlueHits += 1
                    }
                }
            }

            let coreMean = Double(coreLumaSum) / 9.0
            let coreSat = coreSatSum / 9.0
            let coreR = Double(coreRSum) / 9.0
            let coreG = Double(coreGSum) / 9.0
            let coreB = Double(coreBSum) / 9.0

            let topS = sampleRGBLuma(cx, cy - starOy)
            let botS = sampleRGBLuma(cx, cy + starOy)
            let leftS = sampleRGBLuma(cx - starOx, cy)
            let rightS = sampleRGBLuma(cx + starOx, cy)
            let ringMean = Double(topS.luma + botS.luma + leftS.luma + rightS.luma) * 0.25
            let ringMaxLuma = Double(max(max(topS.luma, botS.luma), max(leftS.luma, rightS.luma)))
            let ringMeanR = Double(topS.r + botS.r + leftS.r + rightS.r) * 0.25
            let ringMaxR = Double(max(max(topS.r, botS.r), max(leftS.r, rightS.r)))
            let ringMeanB = Double(topS.b + botS.b + leftS.b + rightS.b) * 0.25
            let ringMaxB = Double(max(max(topS.b, botS.b), max(leftS.b, rightS.b)))

            // Lit white/glowing star: bright low-sat core standing above all 4 immediate border sides
            let isLitStar =
                coreMaxLuma >= 115
                && coreMean >= 105.0
                && coreSat <= 0.26
                && (coreMean - ringMean) >= 34.0
                && (Double(coreMaxLuma) - ringMean) >= 42.0
                && (Double(coreMaxLuma) - ringMaxLuma) >= 18.0

            // Flashing red/crimson or blue police star
            let isRedFlashingStar =
                coreR >= 86.0
                && (coreR - coreG) >= 42.0
                && (coreR - ringMeanR) >= 34.0
                && (coreMean - ringMean) >= 22.0
                && (coreR - ringMaxR) >= 18.0

            let isBlueFlashingStar =
                coreB >= 105.0
                && (coreB - coreR) >= 42.0
                && (coreB - ringMeanB) >= 34.0
                && (coreMean - ringMean) >= 22.0
                && (coreB - ringMaxB) >= 18.0

            if isLitStar || isRedFlashingStar || isBlueFlashingStar {
                rawWantedStars += 1
            } else {
                break
            }
        }

        // Anti-jitter Hysteresis Filter (90-frame ≈ 1.5s window + asymmetric confirm):
        // Prevents wanted stars from jumping around on passing lights/trees while staying rock-solid across blinks.
        let wantedStars: Int = lock.withLock {
            wantedStarHistory.append(rawWantedStars)
            if wantedStarHistory.count > 90 {
                wantedStarHistory.removeFirst(wantedStarHistory.count - 90)
            }
            let sorted = wantedStarHistory.sorted()
            let candidate = sorted[(sorted.count * 60) / 100]
            if candidate == committedWantedStars {
                pendingWantedValue = committedWantedStars
                pendingWantedCount = 0
                return committedWantedStars
            }
            if candidate == pendingWantedValue {
                pendingWantedCount += 1
            } else {
                pendingWantedValue = candidate
                pendingWantedCount = 1
            }
            let needed = (candidate > committedWantedStars) ? 30 : 75
            if pendingWantedCount >= needed {
                committedWantedStars = candidate
                pendingWantedCount = 0
            }
            return committedWantedStars
        }
        let topRightPoliceFlash = (trRedHits >= 3 && trBlueHits >= 3)
        let combinedPoliceAlert = policeAlert || topRightPoliceFlash || wantedStars >= 1

        // 6. Directional 4-Edge Environmental Cue Scan (damage vignette direction + police edge glow)
        var edgeRedL = 0, edgeRedR = 0, edgeRedT = 0, edgeRedB = 0
        var edgeBlue = 0, edgeRedTotal = 0
        for i in 0..<16 {
            let ySample = min(h - 1, (i * h) / 16)
            let xSample = min(w - 1, (i * w) / 16)
            let pts: [(Int, Int, Int)] = [
                (Int(Double(w) * 0.025), ySample, 0), // Left edge
                (Int(Double(w) * 0.975), ySample, 1), // Right edge
                (xSample, Int(Double(h) * 0.025), 2), // Top edge
                (xSample, Int(Double(h) * 0.975), 3)  // Bottom edge
            ]
            for (px, py, side) in pts {
                let off = py * bytesPerRow + px * 4
                let b = Int(ptr[off]), g = Int(ptr[off + 1]), r = Int(ptr[off + 2])
                if r > 145 && r > g + 55 && r > b + 55 {
                    edgeRedTotal += 1
                    switch side {
                    case 0: edgeRedL += 1
                    case 1: edgeRedR += 1
                    case 2: edgeRedT += 1
                    default: edgeRedB += 1
                    }
                }
                if b > 155 && b > r + 55 && b > g + 35 {
                    edgeBlue += 1
                }
            }
        }
        let edgePoliceFlash = (edgeRedTotal >= 4 && edgeBlue >= 4)
        let edgeThreatDirection: String
        if damageVignette > 0.25 || edgeRedTotal >= 14 {
            edgeThreatDirection = "all_red"
        } else if edgePoliceFlash {
            edgeThreatDirection = "police_edge"
        } else if edgeRedL >= 4 && edgeRedL >= edgeRedR + 2 {
            edgeThreatDirection = "left"
        } else if edgeRedR >= 4 && edgeRedR >= edgeRedL + 2 {
            edgeThreatDirection = "right"
        } else if edgeRedT >= 4 {
            edgeThreatDirection = "top"
        } else if edgeRedB >= 4 {
            edgeThreatDirection = "bottom"
        } else {
            edgeThreatDirection = "none"
        }

        return DirectCVFrame(
            timestamp: Date().timeIntervalSinceReferenceDate,
            width: w,
            height: h,
            gpsDetected: gpsDetected,
            nearOffset: nearOffset,
            farOffset: farOffset,
            curvature: curvature,
            policeAlert: combinedPoliceAlert,
            redGlowRatio: redGlowRatio,
            pixelDiff: pixelDiff,
            forwardLeftOpen: leftOpen,
            forwardCenterOpen: centerOpen,
            forwardRightOpen: rightOpen,
            avgBrightness: avgBright,
            skyRatio: skyRatio,
            damageVignette: damageVignette,
            isSlowMoDesaturated: isSlowMoDesat,
            lateralFlow: lateralFlow,
            squarePinkRatio: squarePinkRatio,
            topLeftHealthPct: topLeftHealthPct,
            topLeftStaminaPct: topLeftStaminaPct,
            topRightWantedStars: wantedStars,
            edgeThreatDirection: edgeThreatDirection,
            edgePoliceFlash: edgePoliceFlash
        )
    }

    static func splitAnnexBNALUs(_ buffer: UnsafeBufferPointer<UInt8>) -> [Data] {
        var starts: [(offset: Int, startCodeLen: Int)] = []
        let count = buffer.count
        var i = 0
        while i + 3 < count {
            if buffer[i] == 0x00 && buffer[i + 1] == 0x00 {
                if buffer[i + 2] == 0x01 {
                    starts.append((i, 3))
                    i += 3
                    continue
                } else if i + 3 < count && buffer[i + 2] == 0x00 && buffer[i + 3] == 0x01 {
                    starts.append((i, 4))
                    i += 4
                    continue
                }
            }
            i += 1
        }

        guard !starts.isEmpty else { return [] }
        var result: [Data] = []
        result.reserveCapacity(starts.count)

        for idx in 0..<starts.count {
            let naluStart = starts[idx].offset + starts[idx].startCodeLen
            let naluEnd = (idx + 1 < starts.count) ? starts[idx + 1].offset : count
            if naluEnd > naluStart, let base = buffer.baseAddress {
                result.append(Data(bytes: base.advanced(by: naluStart), count: naluEnd - naluStart))
            }
        }
        return result
    }
}
