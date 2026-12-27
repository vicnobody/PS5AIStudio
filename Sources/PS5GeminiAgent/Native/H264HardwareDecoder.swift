import AVFoundation
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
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
    private var h264Subscribers: [UUID: @Sendable (Data, Bool) -> Void] = [:]
    private var cachedH264GOP: [(data: Data, isKey: Bool)] = []
    private var formatDescription: CMVideoFormatDescription?
    private var decompressionSession: VTDecompressionSession?
    private var displayLayers: [WeakDisplayLayer] = []

    private var latestAIImage: CGImage?
    private var lastAIImageTime: TimeInterval = 0
    private var latestBuffer: CVPixelBuffer?
    private var decodedPixelBufferHandler: (@Sendable (CVPixelBuffer) -> Void)?
    private var lastAIDecodeTime: TimeInterval = 0
    private var frameTimestamps: [TimeInterval] = []
    private var renderTimestamps: [TimeInterval] = []
    private var renderFlushCount: Int = 0
    private var lastFrameIntervalMs: Double = 0
    private var maxFrameGapMsWindow: Double = 0
    private var lastSliceTimestamp: TimeInterval = 0
    private var currentResolutionText: String = "-"

    public struct FrameHealthSnapshot: Sendable {
        public let streamFPS: Int
        public let renderFPS: Int
        public let flushCount: Int
        public let maxGapMs: Double
    }

    public func frameHealthSnapshot() -> FrameHealthSnapshot {
        let now = Date().timeIntervalSinceReferenceDate
        return lock.withLock {
            frameTimestamps.removeAll { now - $0 > 1.0 }
            renderTimestamps.removeAll { now - $0 > 1.0 }
            let snap = FrameHealthSnapshot(
                streamFPS: frameTimestamps.count,
                renderFPS: renderTimestamps.count,
                flushCount: renderFlushCount,
                maxGapMs: maxFrameGapMsWindow
            )
            maxFrameGapMsWindow = 0
            return snap
        }
    }

    public func currentRenderFPS() -> Int {
        let now = Date().timeIntervalSinceReferenceDate
        return lock.withLock {
            renderTimestamps.removeAll { now - $0 > 1.0 }
            return renderTimestamps.count
        }
    }

    /// Minimum interval for CGImage thumbnail decode (0.15s ≈ 6.5 FPS — keeps 60 FPS GPU display buttery-smooth!).
    /// Training Mode & V3 ANE read zero-copy `latestPixelBuffer()` at full 50–60 FPS with ZERO CGImage stall!
    public var aiDecodeMinInterval: TimeInterval = 0.15

    private var aiExtractionEnabled: Bool = false
    private var webFrameLeaseUntil: TimeInterval = 0
    private var lastIDRRequestAt: TimeInterval = 0
    private var lastVTDecodeMs: Double = 1.2

    public func latestHardwareDecodeMs() -> Double {
        lock.withLock { lastVTDecodeMs }
    }

    private func requestIDRIfDue(minInterval: TimeInterval = 0.5) {
        let now = Date().timeIntervalSinceReferenceDate
        let shouldReq: Bool = lock.withLock {
            if now - lastIDRRequestAt >= minInterval {
                lastIDRRequestAt = now
                return true
            }
            return false
        }
        if shouldReq {
            onNeedsIDR?()
        }
    }

    /// Immediately ask PS5 (via libchiaki) for a fresh IDR keyframe so live H.264 subscribers lock on in <50ms.
    public func requestIDRNow() {
        requestIDRIfDue(minInterval: 0.20)
    }

    /// Enable/disable secondary VideoToolbox pixel extraction (BGRA + CGImage).
    /// When waking from disabled -> enabled, immediately request an IDR keyframe so VTDecompressionSession locks on in <50ms!
    public func setAIExtractionEnabled(_ enabled: Bool) {
        let wokeUp: Bool = lock.withLock {
            let was = aiExtractionEnabled
            aiExtractionEnabled = enabled
            return enabled && !was
        }
        if wokeUp {
            requestIDRIfDue(minInterval: 0.25)
        }
    }

    /// Temporarily wake lightweight CGImage extraction for 5 seconds when a remote web client requests `/api/frame.jpg`.
    public func touchWebFrameLease(seconds: TimeInterval = 5.0) {
        let now = Date().timeIntervalSinceReferenceDate
        let until = now + seconds
        let wokeUp: Bool = lock.withLock {
            let wasActive = aiExtractionEnabled || (now < webFrameLeaseUntil)
            if until > webFrameLeaseUntil {
                webFrameLeaseUntil = until
            }
            return !wasActive
        }
        if wokeUp {
            requestIDRIfDue(minInterval: 0.25)
        }
    }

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
        if let pb = cachedPB, let imgSB = Self.makeImageSampleBuffer(from: pb) {
            DispatchQueue.main.async {
                let r = layer.sampleBufferRenderer
                if r.status == .failed { r.flush() }
                r.enqueue(imgSB)
            }
        }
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
        let now = Date().timeIntervalSinceReferenceDate
        let (cached, fresh, pb): (CGImage?, Bool, CVPixelBuffer?) = lock.withLock {
            let isFresh = (latestAIImage != nil) && (now - lastAIImageTime < 0.25)
            return (latestAIImage, isFresh, latestBuffer)
        }
        if fresh, let cached { return cached }
        guard let pb else { return cached }
        let ciImage = CIImage(cvPixelBuffer: pb)
        let rect = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb))
        guard let cg = ciContext.createCGImage(ciImage, from: rect) else { return cached }
        lock.withLock {
            latestAIImage = cg
            lastAIImageTime = now
        }
        return cg
    }

    public func latestPixelBuffer() -> CVPixelBuffer? {
        lock.withLock { latestBuffer }
    }

    /// Registers a zero-copy callback invoked immediately whenever VideoToolbox decodes a fresh BGRA `CVPixelBuffer` (50–60 FPS).
    public func setDecodedPixelBufferHandler(_ handler: (@Sendable (CVPixelBuffer) -> Void)?) {
        lock.withLock { decodedPixelBufferHandler = handler }
    }

    public func reset() {
        let (oldSession, layers) = lock.withLock { () -> (VTDecompressionSession?, [AVSampleBufferDisplayLayer]) in
            let popped = decompressionSession
            decompressionSession = nil
            formatDescription = nil
            sps = nil
            pps = nil
            latestAIImage = nil
            latestBuffer = nil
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
        broadcastH264AccessUnit(sliceNALUs)
        processSlices(sliceNALUs)
    }

    private func broadcastH264AccessUnit(_ sliceNALUs: [Data]) {
        let isKey = sliceNALUs.contains { ($0.first ?? 0) & 0x1F == 5 }
        let (au, subs): (Data, [@Sendable (Data, Bool) -> Void]) = lock.withLock {
            let startCode: [UInt8] = [0, 0, 0, 1]
            var built = Data()
            if isKey, let s = sps, let p = pps {
                built.append(contentsOf: startCode)
                built.append(s)
                built.append(contentsOf: startCode)
                built.append(p)
            }
            for nalu in sliceNALUs {
                built.append(contentsOf: startCode)
                built.append(nalu)
            }
            if isKey {
                cachedH264GOP = [(built, true)]
            } else if !cachedH264GOP.isEmpty {
                if cachedH264GOP.count < 30 {
                    cachedH264GOP.append((built, false))
                } else {
                    // Never keep a stale disconnected GOP (which used to freeze at 180 frames and deadlock new H.264 clients).
                    cachedH264GOP.removeAll(keepingCapacity: true)
                }
            }
            return (built, h264Subscribers.isEmpty ? [] : Array(h264Subscribers.values))
        }
        guard !subs.isEmpty else { return }
        for fn in subs {
            fn(au, isKey)
        }
    }

    public func subscribeH264(_ handler: @escaping @Sendable (Data, Bool) -> Void) -> (id: UUID, codecHex: String, gop: [(data: Data, isKey: Bool)]) {
        let id = UUID()
        let result: (id: UUID, codecHex: String, gop: [(data: Data, isKey: Bool)], needIDR: Bool) = lock.withLock {
            h264Subscribers[id] = handler
            let codecHex: String
            if let s = sps, s.count >= 4 {
                codecHex = String(format: "avc1.%02x%02x%02x", s[1], s[2], s[3])
            } else {
                codecHex = "avc1.4d0028"
            }
            // Only replay a short, contiguous GOP (<=15 frames ≈ 250ms); otherwise request a fresh live IDR from PS5!
            if !cachedH264GOP.isEmpty && cachedH264GOP.count <= 15 {
                return (id, codecHex, cachedH264GOP, false)
            }
            return (id, codecHex, [], true)
        }
        if result.needIDR {
            requestIDRIfDue(minInterval: 0.20)
        }
        return (result.id, result.codecHex, result.gop)
    }

    public func unsubscribeH264(_ id: UUID) {
        lock.withLock {
            _ = h264Subscribers.removeValue(forKey: id)
        }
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
        let (session, formatDesc, shouldDecodeForAI, shouldRunVT, fps, resText) = lock.withLock {
            () -> (VTDecompressionSession?, CMVideoFormatDescription?, Bool, Bool, Int, String) in
            frameTimestamps.append(now)
            frameTimestamps.removeAll { now - $0 > 1.0 }
            if lastSliceTimestamp > 0 {
                let gapMs = (now - lastSliceTimestamp) * 1000.0
                lastFrameIntervalMs = gapMs
                if gapMs > maxFrameGapMsWindow {
                    maxFrameGapMsWindow = gapMs
                }
            }
            lastSliceTimestamp = now
            let webActive = now < webFrameLeaseUntil
            let needVT = aiExtractionEnabled || webActive
            // Only convert CVPixelBuffer -> CGImage inside VideoToolbox callback when web MJPEG/frame lease is active;
            // V3 ANE consumes zero-copy CVPixelBuffer directly (saves CIContext/Metal overhead when idle or on H.264).
            let effectiveCGInterval = min(aiDecodeMinInterval, 0.025)
            let needAI = webActive && (now - lastAIDecodeTime) >= effectiveCGInterval
            if needAI {
                lastAIDecodeTime = now
            }
            displayLayers.removeAll { $0.layer == nil }
            return (decompressionSession, formatDescription, needAI, needVT, frameTimestamps.count, currentResolutionText)
        }

        guard let formatDesc else { return }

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

        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: true) {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
            CFDictionarySetValue(
                dict,
                Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                Unmanaged.passUnretained(kCFBooleanTrue).toOpaque()
            )
        }

        let entries: [AVSampleBufferDisplayLayer] = lock.withLock {
            displayLayers.removeAll { $0.layer == nil }
            for entry in displayLayers {
                entry.awaitingIDR = false
            }
            return displayLayers.compactMap { $0.layer }
        }

        var didEnqueueAny = false
        var didFlushAny = false
        for layer in entries {
            let renderer = layer.sampleBufferRenderer
            if renderer.status == .failed {
                renderer.flush()
                didFlushAny = true
            }
            renderer.enqueue(sampleBuffer)
            didEnqueueAny = true
        }
        if didEnqueueAny || didFlushAny {
            lock.withLock {
                if didEnqueueAny {
                    renderTimestamps.append(now)
                    renderTimestamps.removeAll { now - $0 > 1.0 }
                }
                if didFlushAny {
                    renderFlushCount += 1
                }
            }
        }

        onTelemetry?(fps, resText)

        if shouldRunVT, let session {
            var flagsOut = VTDecodeInfoFlags()
            let captureAI = shouldDecodeForAI
            let vtStart = Date().timeIntervalSinceReferenceDate
            VTDecompressionSessionDecodeFrame(
                session,
                sampleBuffer: sampleBuffer,
                flags: [._EnableAsynchronousDecompression],
                infoFlagsOut: &flagsOut
            ) { [weak self] status, _, imageBuffer, _, _ in
                guard let self else { return }
                guard status == noErr, let pixelBuffer = imageBuffer else {
                    self.requestIDRIfDue(minInterval: 0.5)
                    return
                }
                let vtMs = max(0.3, min(12.0, (Date().timeIntervalSinceReferenceDate - vtStart) * 1000.0))
                let pbHandler: (@Sendable (CVPixelBuffer) -> Void)? = self.lock.withLock {
                    self.latestBuffer = pixelBuffer
                    self.lastVTDecodeMs = self.lastVTDecodeMs * 0.8 + vtMs * 0.2
                    return self.decodedPixelBufferHandler
                }
                pbHandler?(pixelBuffer)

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

                guard captureAI else { return }
                let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
                let rect = CGRect(
                    x: 0,
                    y: 0,
                    width: CVPixelBufferGetWidth(pixelBuffer),
                    height: CVPixelBufferGetHeight(pixelBuffer)
                )
                guard let cgImage = self.ciContext.createCGImage(ciImage, from: rect) else { return }
                let cgTs = Date().timeIntervalSinceReferenceDate
                self.lock.withLock {
                    self.latestAIImage = cgImage
                    self.lastAIImageTime = cgTs
                }
            }
        }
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

    /// Direct Metal GPU `CVPixelBuffer` -> Lanczos scale -> JPEG encoder (zero intermediate `CGImage` / CPU `CGContext`!).
    public static func encodeJPEG(
        pixelBuffer: CVPixelBuffer,
        maxDimension: CGFloat = 720,
        quality: CGFloat = 0.65
    ) -> (data: Data, gpuMs: Double)? {
        V3MetalJPEGEncoder.shared.encodePixelBuffer(pixelBuffer, maxDimension: maxDimension, quality: quality)
    }

    /// Metal GPU-accelerated JPEG encoder (automatic pure-CoreGraphics CPU fallback when Metal is unavailable).
    public static func encodeJPEG(
        image: CGImage,
        maxDimension: CGFloat = 1280,
        quality: CGFloat = 0.75
    ) -> Data? {
        if let gpu = V3MetalJPEGEncoder.shared.encodeCGImage(image, maxDimension: maxDimension, quality: quality) {
            return gpu.data
        }
        let origW = CGFloat(image.width)
        let origH = CGFloat(image.height)
        guard origW > 0, origH > 0, maxDimension > 0 else { return nil }

        let targetImage: CGImage
        let longest = max(origW, origH)
        if longest > maxDimension {
            let scale = maxDimension / longest
            let tw = max(1, Int((origW * scale).rounded()))
            let th = max(1, Int((origH * scale).rounded()))
            let cs = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(
                data: nil,
                width: tw,
                height: th,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else {
                return nil
            }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: tw, height: th))
            guard let resized = ctx.makeImage() else { return nil }
            targetImage = resized
        } else {
            targetImage = image
        }

        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            mutableData as CFMutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let clampedQuality = min(max(quality, 0.1), 1.0)
        CGImageDestinationAddImage(
            dest,
            targetImage,
            [kCGImageDestinationLossyCompressionQuality: clampedQuality] as CFDictionary
        )
        guard CGImageDestinationFinalize(dest) else { return nil }
        return mutableData as Data
    }
}
