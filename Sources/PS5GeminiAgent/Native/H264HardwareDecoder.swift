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
    private var h264Subscribers: [UUID: @Sendable (Data, Bool) -> Void] = [:]
    private var cachedH264GOP: [(data: Data, isKey: Bool)] = []
    private var formatDescription: CMVideoFormatDescription?
    private var decompressionSession: VTDecompressionSession?
    private var displayLayers: [WeakDisplayLayer] = []

    private var latestAIImage: CGImage?
    private var latestBuffer: CVPixelBuffer?
    private var latestMinimapCG: CGImage?
    private var lastMinimapCropAt: TimeInterval = 0
    private var decodedPixelBufferHandler: (@Sendable (CVPixelBuffer) -> Void)?
    private var latestDirectCVFrame: DirectCVFrame = .empty
    private var previousLumaGrid: [UInt8] = []
    private var compassStripHistory: [[UInt8]] = []
    private var wantedStarHistory: [Int] = []
    private var committedWantedStars: Int = 0
    private var cachedNorthHeadingDeg: Double = -1.0
    private var lastNorthBadgeSeenAt: TimeInterval = 0
    private var pendingWantedValue: Int = 0
    private var pendingWantedCount: Int = 0
    private var healthPctHistory: [Int] = []
    private var healthBarsFloatHistory: [Double] = []
    private var healthMaxBarsHistory: [Int] = []
    private var healthCritPeakFloat: Double = 0.0
    private var healthCritPeakAt: TimeInterval = 0
    private var staminaPctHistory: [Int] = []
    private var lastAIDecodeTime: TimeInterval = 0
    private var lastDirectCVTime: TimeInterval = 0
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
    /// Training Mode & DirectCV read zero-copy `latestPixelBuffer()` at full 50–60 FPS with ZERO CGImage stall!
    public var aiDecodeMinInterval: TimeInterval = 0.15
    /// Minimum interval for zero-copy CVPixelBuffer scan (0.016s = up to 60 FPS!).
    public var directCVMinInterval: TimeInterval = 0.016

    private var aiExtractionEnabled: Bool = false
    private var webFrameLeaseUntil: TimeInterval = 0
    private var lastIDRRequestAt: TimeInterval = 0
    private var lastVTDecodeMs: Double = 1.2
    private var lastMinimapArrowDeg: Double = 0.0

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

    /// Enable/disable secondary VideoToolbox pixel extraction (BGRA + DirectCV + CGImage).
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

    /// Crops the GTA 6 top-center compass strip (`x: 26%..74%, y: 1.5%..11.0%`) for live UI bearing & police direction inspection.
    public func latestTopCompassCropCGImage() -> CGImage? {
        guard let full = latestCGImage() else { return nil }
        let fw = full.width, fh = full.height
        guard fw >= 160, fh >= 90 else { return nil }
        let rect = CGRect(
            x: Int(Double(fw) * 0.26),
            y: Int(Double(fh) * 0.015),
            width: max(64, Int(Double(fw) * 0.48)),
            height: max(20, Int(Double(fh) * 0.095))
        )
        return full.cropping(to: rect)
    }

    public func latestPixelBuffer() -> CVPixelBuffer? {
        lock.withLock { latestBuffer }
    }

    /// Returns the latest live cropped GTA 6 bottom-left minimap CGImage (~15 Hz, zero CIContext overhead).
    public func latestMinimapCropCG() -> CGImage? {
        lock.withLock { latestMinimapCG }
    }

    /// Registers a zero-copy callback invoked immediately whenever VideoToolbox decodes a fresh BGRA `CVPixelBuffer` (50–60 FPS).
    public func setDecodedPixelBufferHandler(_ handler: (@Sendable (CVPixelBuffer) -> Void)?) {
        lock.withLock { decodedPixelBufferHandler = handler }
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
            cachedNorthHeadingDeg = -1.0
            lastNorthBadgeSeenAt = 0
            pendingWantedValue = 0
            pendingWantedCount = 0
            healthPctHistory.removeAll()
            healthBarsFloatHistory.removeAll()
            healthMaxBarsHistory.removeAll()
            healthCritPeakFloat = 0.0
            healthCritPeakAt = 0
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
            } else if !cachedH264GOP.isEmpty && cachedH264GOP.count < 180 {
                cachedH264GOP.append((built, false))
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
        return lock.withLock {
            h264Subscribers[id] = handler
            let codecHex: String
            if let s = sps, s.count >= 4 {
                codecHex = String(format: "avc1.%02x%02x%02x", s[1], s[2], s[3])
            } else {
                codecHex = "avc1.4d0028"
            }
            return (id, codecHex, cachedH264GOP)
        }
    }

    public func unsubscribeH264(_ id: UUID) {
        lock.withLock {
            h264Subscribers.removeValue(forKey: id)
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
        let (session, formatDesc, layers, shouldDecodeForAI, shouldRunDirectCV, shouldRunVT, fps, resText) = lock.withLock {
            () -> (VTDecompressionSession?, CMVideoFormatDescription?, [AVSampleBufferDisplayLayer], Bool, Bool, Bool, Int, String) in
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
            let effectiveCGInterval = webActive ? min(aiDecodeMinInterval, 0.033) : aiDecodeMinInterval
            let needAI = needVT && (now - lastAIDecodeTime) >= effectiveCGInterval
            if needAI {
                lastAIDecodeTime = now
            }
            let needCV = aiExtractionEnabled && (now - lastDirectCVTime) >= directCVMinInterval
            if needCV {
                lastDirectCVTime = now
            }
            displayLayers.removeAll { $0.layer == nil }
            let activeLayers = displayLayers.compactMap { $0.layer }
            return (decompressionSession, formatDescription, activeLayers, needAI, needCV, needVT, frameTimestamps.count, currentResolutionText)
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
        //    No awaitingIDR drop gate: enqueue every frame directly so the display layer never stalls waiting for IDR.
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

        // 2. Secondary VideoToolbox decode ONLY when AI, Recording, or Web remote viewer is active.
        //    In pure PS5 streaming mode (AI OFF), skip VTDecompressionSession completely for 0% extra decode overhead!
        if shouldRunVT, let session {
            var flagsOut = VTDecodeInfoFlags()
            let captureAI = shouldDecodeForAI
            let runCV = shouldRunDirectCV
            let vtStart = Date().timeIntervalSinceReferenceDate
            VTDecompressionSessionDecodeFrame(
                session,
                sampleBuffer: sampleBuffer,
                flags: [._EnableAsynchronousDecompression],
                infoFlagsOut: &flagsOut
            ) { [weak self] status, _, imageBuffer, _, _ in
                guard let self else { return }
                guard status == noErr, let pixelBuffer = imageBuffer else {
                    // VT received P-frames before its first IDR keyframe — immediately ask PS5 for an IDR!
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
                if runCV {
                    let cv = self.scanPixelBufferZeroCopy(pixelBuffer)
                    self.lock.withLock {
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
    public func scanPixelBufferZeroCopy(_ pixelBuffer: CVPixelBuffer) -> DirectCVFrame {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 160, h >= 90, let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return .empty
        }
        let ptr = baseAddr.assumingMemoryBound(to: UInt8.self)

        // 1. Calibrated Bottom-Left Minimap HSV + Road + Store + Police Cone Scan
        //    Empirically verified on live GTA 6 driving frames (`mm_90.jpg`/`mm_91.jpg`):
        //    x 1.8%..23.6% (player arrow centered at x=12.7%), y 76.2%..97.0%
        let miniX0 = Int(Double(w) * 0.018)
        let miniW = max(36, Int(Double(w) * 0.218))
        let miniY0 = Int(Double(h) * 0.762)
        let miniH = max(36, Int(Double(h) * 0.208))

        var gpsAcc = MinimapGPSRouteAccumulator()
        var redAlert = 0, blueAlert = 0
        var policeSumX = 0.0, policeSumY = 0.0, policeZonePixels = 0
        var miniTotalPixels = 0
        // Road-vs-block analysis (in forward area ahead of player arrow at y~92%: sy in 2..<22)
        var miniLumas: [Int] = []
        miniLumas.reserveCapacity(26 * 30)
        var miniForwardSamples: [(sx: Int, sy: Int, luma: Int, sat: Double)] = []
        miniForwardSamples.reserveCapacity(22 * 30)
        // Store / shop POI blips (purple, pink, yellow icons on minimap)
        var storePixels = 0
        var nearestStoreDistSq = 999.0
        var nearestStoreX = 0.0

        for sy in 0..<30 {
            let py = min(h - 1, miniY0 + (sy * miniH) / 30)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            let isFar = sy < 13
            let normY = (Double(sy) / 29.0) * 2.0 - 1.0 // -1.0 (ahead/top) .. +1.0 (behind/bottom)
            for sx in 0..<32 {
                miniTotalPixels += 1
                let px = min(w - 1, miniX0 + (sx * miniW) / 32)
                let off = px * 4
                let b = Int(rowPtr[off])
                let g = Int(rowPtr[off + 1])
                let r = Int(rowPtr[off + 2])
                let luma = (r + (g << 1) + b) >> 2
                let hsv = MinimapHSVPIDController.rgbToHSV(r: r, g: g, b: b)
                let normX = (Double(sx) / 31.0) * 2.0 - 1.0
                if sy >= 2 && sy <= 23 {
                    miniLumas.append(luma)
                    miniForwardSamples.append((sx: sx, sy: sy, luma: luma, sat: hsv.s))
                }
                gpsAcc.ingest(sx: sx, sy: sy, h: hsv.h, s: hsv.s, v: hsv.v)
                let isRedHot = (hsv.h <= 15.0 || hsv.h >= 345.0) && hsv.s >= 0.70 && hsv.v >= 0.70
                let isBlueHot = (hsv.h >= 210.0 && hsv.h <= 255.0) && hsv.s >= 0.70 && hsv.v >= 0.70
                if isRedHot { redAlert += 1 }
                if isBlueHot { blueAlert += 1 }
                // Translucent red/blue police radar cones & flashing search zones on GTA minimap
                let isRedCone = (hsv.h <= 18.0 || hsv.h >= 342.0) && hsv.s >= 0.45 && hsv.v >= 0.45
                let isBlueCone = (hsv.h >= 195.0 && hsv.h <= 258.0) && hsv.s >= 0.45 && hsv.v >= 0.45
                if isRedCone || isBlueCone {
                    policeSumX += normX
                    policeSumY += normY
                    policeZonePixels += 1
                }
                // Purple/pink/yellow store & venue blips (calibrated on real mm_city_street.png & mm_harbor_pier.png edge icons)
                let isPurpleShop = (hsv.h >= 252.0 && hsv.h <= 322.0) && hsv.s >= 0.20 && hsv.v >= 0.48
                let isPinkVenue = (hsv.h > 322.0 && hsv.h <= 356.0) && hsv.s >= 0.30 && hsv.v >= 0.50
                let isYellowShop = (hsv.h >= 40.0 && hsv.h <= 68.0) && hsv.s >= 0.32 && hsv.v >= 0.52
                if isPurpleShop || isPinkVenue || isYellowShop {
                    storePixels += 1
                    // Player arrow is near (normX=+0.05, normY=+0.65)
                    let dx = normX - 0.05
                    let dy = normY - 0.65
                    let d2 = dx * dx + dy * dy
                    if d2 < nearestStoreDistSq {
                        nearestStoreDistSq = d2
                        nearestStoreX = normX
                    }
                }
            }
        }

        // Compute Adaptive Day/Night Minimap Road Lane Openness (calibrated on real daytime street & nighttime pier minimaps)
        let sortedMiniLuma = miniLumas.sorted()
        let medianMiniLuma = sortedMiniLuma.isEmpty ? 105 : sortedMiniLuma[sortedMiniLuma.count / 2]
        let sortedMiniSat = miniForwardSamples.map(\.sat).sorted()
        let medianMiniSat = sortedMiniSat.isEmpty ? 0.18 : sortedMiniSat[sortedMiniSat.count / 2]
        let roadLumaThresh = max(35, medianMiniLuma - 2)
        let roadSatThresh = min(0.24, max(0.14, medianMiniSat + 0.02))
        var roadL = 0, roadC = 0, roadR = 0
        var totL = 0, totC = 0, totR = 0
        var roadSumX = 0.0, roadHits = 0
        for s in miniForwardSamples {
            let isRoad = (s.luma >= roadLumaThresh) && (s.sat <= roadSatThresh)
            if s.sx <= 11 {
                totL += 1; if isRoad { roadL += 1 }
            } else if s.sx <= 20 {
                totC += 1; if isRoad { roadC += 1 }
            } else {
                totR += 1; if isRoad { roadR += 1 }
            }
            if isRoad {
                roadSumX += (Double(s.sx) / 31.0) * 2.0 - 1.0
                roadHits += 1
            }
        }
        let minimapRoadLeft = totL > 0 ? Double(roadL) / Double(totL) : 0.33
        let minimapRoadCenter = totC > 0 ? Double(roadC) / Double(totC) : 0.33
        let minimapRoadRight = totR > 0 ? Double(roadR) / Double(totR) : 0.33
        let minimapRoadSteerX: Double = {
            guard roadHits >= 12 else { return 0.0 }
            let meanX = max(-1.0, min(1.0, roadSumX / Double(roadHits)))
            let sideBias = max(-1.0, min(1.0, (minimapRoadRight - minimapRoadLeft) * 1.5))
            return max(-1.0, min(1.0, meanX * 0.55 + sideBias * 0.45))
        }()
        let minimapStoreCount = storePixels >= 4 ? min(8, (storePixels + 3) / 6) : 0
        let nearestStoreSteerX = storePixels >= 4 ? max(-1.0, min(1.0, nearestStoreX)) : 0.0

        // 1b. 8x8 Minimap Spatial Translation Patch (for Spin-in-Place Detector)
        var minimapPatch: [UInt8] = []
        minimapPatch.reserveCapacity(64)
        for pyIdx in 0..<8 {
            let py = min(h - 1, miniY0 + ((pyIdx * 2 + 1) * miniH) / 16)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            for pxIdx in 0..<8 {
                let px = min(w - 1, miniX0 + ((pxIdx * 2 + 1) * miniW) / 16)
                let off = px * 4
                let luma = (Int(rowPtr[off + 2]) + (Int(rowPtr[off + 1]) << 1) + Int(rowPtr[off])) >> 2
                minimapPatch.append(UInt8(clamping: luma))
            }
        }

        // 1c. Top Compass 1D Visual Gyroscope Strip (measured on roi_compass.jpg: x 36%..64%, y 4.5%..8.5%)
        //     Compares current 64-bin column-max strip against ~100ms (6 frames) ago so 60Hz turning produces crisp 2..6 bin shifts!
        let compX0 = Int(Double(w) * 0.36)
        let compW = max(64, Int(Double(w) * 0.28))
        let compY0 = Int(Double(h) * 0.045)
        let compY1 = min(h - 1, Int(Double(h) * 0.085))
        let compRows = max(1, compY1 - compY0)
        var compassStrip = [UInt8](repeating: 0, count: 64)
        for bin in 0..<64 {
            let px = min(w - 1, compX0 + (bin * compW) / 64)
            var maxL = 0
            for rIdx in 0..<4 {
                let py = min(h - 1, compY0 + (rIdx * compRows) / 4)
                let off = py * bytesPerRow + px * 4
                let luma = (Int(ptr[off + 2]) + (Int(ptr[off + 1]) << 1) + Int(ptr[off])) >> 2
                if luma > maxL { maxL = luma }
            }
            compassStrip[bin] = UInt8(clamping: maxL)
        }
        var compassYawDelta: Double = 0.0
        if compassStripHistory.count >= 6 {
            let refStrip = compassStripHistory[compassStripHistory.count - 6]
            var bestShift = 0
            var bestErr = Int.max
            var zeroErr = 0
            for shift in -8...8 {
                var err = 0
                for i in 8..<56 {
                    let j = i + shift
                    err += abs(Int(compassStrip[i]) - Int(refStrip[j]))
                }
                if shift == 0 { zeroErr = err }
                if err < bestErr {
                    bestErr = err
                    bestShift = shift
                }
            }
            // Only report non-zero yaw shift when shifted correlation clearly beats shift=0 on active compass features
            if bestShift != 0 && zeroErr >= 90 && bestErr * 100 < zeroErr * 92 {
                // Turning camera RIGHT shifts compass icons LEFT (negative index shift) -> negate so + = turning right
                compassYawDelta = max(-1.0, min(1.0, Double(-bestShift) / 6.0))
            }
        }
        compassStripHistory.append(compassStrip)
        if compassStripHistory.count > 8 {
            compassStripHistory.removeFirst(compassStripHistory.count - 8)
        }

        // 1d. 16x12 World Appearance Descriptor (192 bytes, excludes HUD edges -> pure world loop closure!)
        var lumaDescriptor: [UInt8] = []
        lumaDescriptor.reserveCapacity(192)
        for gy in 0..<12 {
            let py = min(h - 1, Int(Double(h) * (0.12 + Double(gy) * (0.64 / 11.0))))
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            for gx in 0..<16 {
                let px = min(w - 1, Int(Double(w) * (0.08 + Double(gx) * (0.84 / 15.0))))
                let off = px * 4
                let luma = (Int(rowPtr[off + 2]) + (Int(rowPtr[off + 1]) << 1) + Int(rowPtr[off])) >> 2
                lumaDescriptor.append(UInt8(clamping: luma))
            }
        }

        // 1c-2. Top Compass Bar Red/Blue Police Direction + Cyan Waypoint Bearing Scan (<0.08ms zero-copy)
        let topCompassScan = DrivingCVCore.analyzeTopCompassStrip(
            bgraBase: ptr,
            width: w,
            height: h,
            bytesPerRow: bytesPerRow
        )

        let gpsRes = gpsAcc.finalize()
        let gpsDetected = gpsRes.gpsDetected
        let nearOffset = gpsRes.nearOffset
        let farOffset = gpsRes.farOffset
        let curvature = abs(farOffset - nearOffset)
        let policeAlert = (redAlert >= 4 && blueAlert >= 4) || topCompassScan.policeDetected
        let policeZoneRatio = max(
            miniTotalPixels > 0 ? Double(policeZonePixels) / Double(miniTotalPixels) : 0.0,
            topCompassScan.policeDetected ? topCompassScan.policeRatio : 0.0
        )
        let policeCentroidX = policeZonePixels >= 6
            ? max(-1.0, min(1.0, policeSumX / Double(policeZonePixels)))
            : (topCompassScan.policeDetected ? topCompassScan.policeOffsetX : 0.0)
        let policeCentroidY = policeZonePixels >= 6 ? max(-1.0, min(1.0, policeSumY / Double(policeZonePixels))) : 0.0
        let policeEscapeSteerX: Double = {
            if policeZonePixels >= 6 {
                let miniEsc: Double
                if abs(policeCentroidX) >= 0.12 {
                    miniEsc = max(-1.0, min(1.0, -policeCentroidX * 1.45))
                } else {
                    miniEsc = policeCentroidY < 0.25 ? (policeCentroidX >= 0 ? -0.85 : 0.85) : 0.0
                }
                if topCompassScan.policeDetected {
                    return max(-1.0, min(1.0, miniEsc * 0.65 + topCompassScan.policeEscapeSteerX * 0.35))
                }
                return miniEsc
            }
            // Early long-range police escape from top compass bar BEFORE police even enter minimap!
            return topCompassScan.policeEscapeSteerX
        }()

        // 2. High-precision Center Lock-Ring & QTE Detector (44x32 Vice-City Neon-Pink Ring + PlayStation □ Square QTE
        //    + Geometric Rose-Pink Donut Detector calibrated offline across real PS5 GTA 6 proof videos:
        //    Bentley pink ring = R:235 G:155 B:189 (B-G=+34) -> 1.03% hit; Red SUV roof paint = R:212 G:100 B:96 (B-G=-1) -> 0.00%!)
        let cx0 = Int(Double(w) * 0.30), cw = Int(Double(w) * 0.40)
        let cy0 = Int(Double(h) * 0.26), ch = Int(Double(h) * 0.48)
        var neonPinkCount = 0
        var squarePinkCount = 0
        let gridCols = 44, gridRows = 32
        let totalSamples = Double(gridCols * gridRows)
        for sy in 0..<gridRows {
            let py = min(h - 1, cy0 + (sy * ch) / gridRows)
            let rowPtr = ptr.advanced(by: py * bytesPerRow)
            for sx in 0..<gridCols {
                let px = min(w - 1, cx0 + (sx * cw) / gridCols)
                let off = px * 4
                let b = Int(rowPtr[off]), g = Int(rowPtr[off + 1]), r = Int(rowPtr[off + 2])
                // Vice-City Neon Rose-Pink Lockpick / Key-Cloner sweet-spot ring (B > G + 25, immune to warm red car paint & tail-lights!)
                if r >= 185 && b >= 135 && (r - g) >= 45 && (b - g) >= 25 {
                    neonPinkCount += 1
                }
                // PlayStation □ Square button signature magenta/pink glow
                if r > 175 && b > 150 && g < 120 && abs(r - b) < 80 { squarePinkCount += 1 }
            }
        }
        // Scale so 0.45% neon-pink ring -> ~0.025 (triggers LockpickPrecisionController.lockedHold), while red car paint = 0.000!
        let baseRedGlowRatio = min(0.10, (Double(neonPinkCount) / totalSamples) * 4.5)

        // 2b. Tight screen-center geometric rose-pink donut detector (x=0.42..0.58, y=0.40..0.60):
        //     Matches GTA 6 Slim Jim lockpick indicator (bright rose-white ring enclosing a darker rose-pink center dot
        //     with hue ~325..345 deg, r > b > g, and darker exterior on >=3/4 sides).
        let lpRx1 = max(2, Int((Double(w) * 0.0046).rounded()))
        let lpRy1 = max(2, Int((Double(h) * 0.0085).rounded()))
        let lpRx2 = max(lpRx1 + 1, Int((Double(w) * 0.0063).rounded()))
        let lpRy2 = max(lpRy1 + 1, Int((Double(h) * 0.0112).rounded()))
        let lpOx = max(lpRx2 + 2, Int((Double(w) * 0.0110).rounded()))
        let lpOy = max(lpRy2 + 2, Int((Double(h) * 0.0195).rounded()))
        let lpX0 = max(lpOx, Int(Double(w) * 0.42))
        let lpX1 = min(w - 1 - lpOx, Int(Double(w) * 0.58))
        let lpY0 = max(lpOy, Int(Double(h) * 0.40))
        let lpY1 = min(h - 1 - lpOy, Int(Double(h) * 0.60))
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
        // C78: Pixel-calibrated GTA 6 white-on-black □ struggle QTE bullseye detector
        // (solid bright white square core + dark moat + bright white outer ring + dark outer drop-shadow).
        let whiteSquareQTEScore = Self.detectWhiteSquareQTEScoreBGRA(
            baseAddress: ptr,
            bytesPerRow: bytesPerRow,
            width: w,
            height: h
        )
        let squarePinkRatio = max(Double(squarePinkCount) / totalSamples, whiteSquareQTEScore)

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

                // C78: Upper-mid 50% sky/overcast cloud detection (rows 1..9, skipping top compass bar).
                // Separates zenith sky-staring (~84%) from normal street horizon (19%..55%)!
                if gy >= 1 && gy < 10 {
                    topPixels += 1
                    let isBlueSky = (b > r + 14) && b >= 115 && g >= 95
                    let isBrightCloud = (l >= 175 && (maxC - minC) <= 32)
                    if isBlueSky || isBrightCloud {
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

        // 4. Top-Left GTA 6 Quantized 3-Bar HP (Pink / Critical Red) & Dual-Slot Mint Stamina Bar Scan:
        //    Calibrated on 24 labeled + 594 stress real PS5 frames (100.0% accuracy, 0.00% FP):
        //      - Heart icon badge: x=0.0222, y=0.0333 with dark circular ring
        //      - Bar interior: y=0.0312..0.0354, dark top/bot outline borders at y=0.0255 & y=0.0396
        //      - Up to 3 equal segments (最多三格):
        //          Bar 1: x=0.0350..0.0660 | div12=0.0679
        //          Bar 2: x=0.0700..0.1010 | div23=0.1029
        //          Bar 3: x=0.1050..0.1360 (dynamically detected when character upgrades to 3 bars)
        //      - Stamina bar slides up into y=0.031..0.035 when HP HUD is auto-hidden, or sits at y=0.058..0.062 below HP!
        @inline(__always) func pxRGB(_ py: Int, _ px: Int) -> (Int, Int, Int) {
            let off = py * bytesPerRow + px * 4
            return (Int(ptr[off + 2]), Int(ptr[off + 1]), Int(ptr[off]))
        }
        @inline(__always) func pxLuma(_ r: Int, _ g: Int, _ b: Int) -> Double {
            return 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
        }

        let hpYs = [
            min(h - 1, Int((Double(h) * 0.0312).rounded())),
            min(h - 1, Int((Double(h) * 0.0333).rounded())),
            min(h - 1, Int((Double(h) * 0.0354).rounded()))
        ]
        let hpTopBdrY = max(0, Int((Double(h) * 0.0255).rounded()))
        let hpBotBdrY = min(h - 1, Int((Double(h) * 0.0396).rounded()))
        let hpAboveBgY = max(0, Int((Double(h) * 0.0185).rounded()))
        let hpBelowBgY = min(h - 1, Int((Double(h) * 0.0455).rounded()))

        // 4a. Reject immediately if Mint/Cyan Stamina bar slid up into top slot
        var topSlotMintHits = 0
        for i in 0..<12 {
            let px = min(w - 1, Int((Double(w) * (0.036 + Double(i) * 0.0055)).rounded()))
            let (r, g, b) = pxRGB(hpYs[1], px)
            if g >= 145 && (g - r) >= 32 && b >= 110 { topSlotMintHits += 1 }
        }
        let staminaInTopSlot = (topSlotMintHits >= 5)

        var rawHealthVisible = false
        var rawHealthBarsFloat: Double = -1.0
        var rawHealthMaxBars: Int = 2
        var rawHealthCritical = false

        if !staminaInTopSlot {
            // Structural verification: top & bottom outline borders + heart icon dark ring
            var borderOKHits = 0
            for i in 0..<16 {
                let px = min(w - 1, Int((Double(w) * (0.036 + Double(i) * 0.0040)).rounded()))
                let (rt, gt, bt) = pxRGB(hpTopBdrY, px)
                let (rb, gb, bb) = pxRGB(hpBotBdrY, px)
                let (ri, gi, bi) = pxRGB(hpYs[1], px)
                let (ra, ga, ba) = pxRGB(hpAboveBgY, px)
                let (ro, go, bo) = pxRGB(hpBelowBgY, px)
                let lt = pxLuma(rt, gt, bt), lb = pxLuma(rb, gb, bb), li = pxLuma(ri, gi, bi)
                let la = pxLuma(ra, ga, ba), lo = pxLuma(ro, go, bo)
                let topOK = (lt < 118.0) || (lt < 178.0 && ((li - lt) >= 12.0 || (la - lt) >= 18.0))
                let botOK = (lb < 118.0) || (lb < 178.0 && ((li - lb) >= 12.0 || (lo - lb) >= 18.0))
                if topOK && botOK { borderOKHits += 1 }
            }

            let heartPx = min(w - 1, Int((Double(w) * 0.0222).rounded()))
            let heartPy = min(h - 1, Int((Double(h) * 0.0333).rounded()))
            let (hr, hg, _) = pxRGB(heartPy, heartPx)
            let heartIsPinkRed = (hr > hg + 15) && (hr >= 75)
            var ringDarkCnt = 0
            let ringOffsets: [(Double, Double)] = [(-0.0045, 0.0), (0.0045, 0.0), (0.0, -0.008), (0.0, 0.008)]
            for (dxf, dyf) in ringOffsets {
                let rx = max(0, min(w - 1, Int((Double(w) * (0.0222 + dxf)).rounded())))
                let ry = max(0, min(h - 1, Int((Double(h) * (0.0333 + dyf)).rounded())))
                let (rr, rg, rb) = pxRGB(ry, rx)
                if pxLuma(rr, rg, rb) < 125.0 { ringDarkCnt += 1 }
            }

            if borderOKHits >= 10 && ringDarkCnt >= 3 && heartIsPinkRed {
                let segCols = 12
                func scanSegment(x0: Double, x1: Double) -> (fill: Double, valid: Int, bdr: Int, crit: Int, emptyCrit: Int) {
                    var pink = 0, crit = 0, emptyN = 0, emptyC = 0, segBdr = 0
                    var filled = 0, gap = 0
                    var startsLeft = false
                    for c in 0..<segCols {
                        let xf = x0 + (x1 - x0) * (Double(c) / Double(segCols - 1))
                        let px = min(w - 1, Int((Double(w) * xf).rounded()))
                        let (r0, g0, b0) = pxRGB(hpYs[0], px)
                        let (r1, g1, b1) = pxRGB(hpYs[1], px)
                        let (r2, g2, b2) = pxRGB(hpYs[2], px)
                        // Fast 3-element median
                        let r = max(min(r0, r1), min(max(r0, r1), r2))
                        let g = max(min(g0, g1), min(max(g0, g1), g2))
                        let b = max(min(b0, b1), min(max(b0, b1), b2))
                        let (rt, gt, bt) = pxRGB(hpTopBdrY, px)
                        let (rb, gb, bb) = pxRGB(hpBotBdrY, px)
                        let (ra, ga, ba) = pxRGB(hpAboveBgY, px)
                        let (ro, go, bo) = pxRGB(hpBelowBgY, px)
                        let lt = pxLuma(rt, gt, bt), lb = pxLuma(rb, gb, bb), li = pxLuma(r, g, b)
                        let la = pxLuma(ra, ga, ba), lo = pxLuma(ro, go, bo)
                        if ((lt < 118.0) || (lt < 178.0 && ((li - lt) >= 12.0 || (la - lt) >= 18.0)))
                            && ((lb < 118.0) || (lb < 178.0 && ((li - lb) >= 12.0 || (lo - lb) >= 18.0))) {
                            segBdr += 1
                        }
                        let isPink = (r >= 180 && (r - g) >= 26 && (b - g) >= 4 && (r - b) >= 10 && g >= 120)
                        let isCritRed = (r >= 142 && (r - g) >= 95 && g <= 55 && (b - g) >= 15)
                        let isEmptyCrit = (!isCritRed) && (r >= 78 && r <= 136 && g <= 26 && b <= 48 && (r - g) >= 65)
                        let isEmptyNorm = (!isPink) && (r >= 95 && r <= 172 && (r - g) >= 8 && (r - g) <= 48 && abs(b - g) <= 24)
                        let isFilled = isPink || isCritRed
                        if isPink { pink += 1 }
                        else if isCritRed { crit += 1 }
                        else if isEmptyCrit { emptyC += 1 }
                        else if isEmptyNorm { emptyN += 1 }

                        if c <= 1 && isFilled { startsLeft = true }
                        if startsLeft {
                            if isFilled {
                                if gap < 2 { filled += 1 + gap; gap = 0 }
                            } else {
                                gap += 1
                            }
                        }
                    }
                    return (Double(filled) / Double(segCols), pink + crit + emptyN + emptyC, segBdr, crit, emptyC)
                }

                let s1 = scanSegment(x0: 0.0350, x1: 0.0660)
                let s2 = scanSegment(x0: 0.0700, x1: 0.1010)
                if s1.valid >= 9 && s2.valid >= 9 {
                    rawHealthVisible = true
                    let s3 = scanSegment(x0: 0.1050, x1: 0.1360)
                    let div23Px = min(w - 1, Int((Double(w) * 0.1029).rounded()))
                    let d2l = pxLuma(pxRGB(hpYs[1], max(0, div23Px - 2)).0, pxRGB(hpYs[1], max(0, div23Px - 2)).1, pxRGB(hpYs[1], max(0, div23Px - 2)).2)
                    let d2m = pxLuma(pxRGB(hpYs[1], div23Px).0, pxRGB(hpYs[1], div23Px).1, pxRGB(hpYs[1], div23Px).2)
                    let d2r = pxLuma(pxRGB(hpYs[1], min(w - 1, div23Px + 2)).0, pxRGB(hpYs[1], min(w - 1, div23Px + 2)).1, pxRGB(hpYs[1], min(w - 1, div23Px + 2)).2)
                    let hasSeg3 = (s3.bdr >= 9 && s3.valid >= 9 && abs(d2m - 0.5 * (d2l + d2r)) >= 12.0)
                    rawHealthMaxBars = hasSeg3 ? 3 : 2

                    let f1 = s1.fill
                    let f2 = f1 >= 0.75 ? s2.fill : 0.0
                    let f3 = (hasSeg3 && f2 >= 0.75) ? s3.fill : 0.0
                    rawHealthBarsFloat = min(3.0, f1 + f2 + f3)
                    rawHealthCritical = (s1.crit >= 2 || s1.emptyCrit >= 6) && (f2 == 0.0)
                }
            }
        }

        // 4b. Dual-slot Mint/Cyan Stamina Bar Scan (top slot when HP hidden, 2nd slot when HP visible)
        let staminaYs: [Int] = rawHealthVisible
            ? [
                min(h - 1, Int((Double(h) * 0.0583).rounded())),
                min(h - 1, Int((Double(h) * 0.0604).rounded())),
                min(h - 1, Int((Double(h) * 0.0625).rounded()))
              ]
            : hpYs
        let barX0 = Int((Double(w) * 0.035).rounded())
        let barW = max(20, Int((Double(w) * 0.068).rounded()))
        let barCols = 20
        var staminaContigCols = 0
        var staminaGap = 0
        var staminaStartsAtLeft = false
        for cx in 0..<barCols {
            let px = min(w - 1, barX0 + (cx * barW) / max(1, barCols - 1))
            var colHit = false
            for py in staminaYs {
                let (r, g, b) = pxRGB(py, px)
                let isMintStamina = (g >= 145 && (g - r) >= 32 && b >= 110)
                if isMintStamina { colHit = true; break }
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
        let rawStaminaPct = (staminaStartsAtLeft && staminaContigCols >= 3)
            ? min(100, max(5, Int((Double(staminaContigCols) / Double(barCols) * 100.0).rounded())))
            : 100

        // Temporal smoothing + 0.85s critical red heartbeat peak-hold (eliminates blink flicker!)
        let hpNowTs = Date().timeIntervalSinceReferenceDate
        let (topLeftHealthPct, topLeftHealthBars, topLeftHealthMaxBars, topLeftHealthBarsFloat, topLeftHealthCritical, topLeftStaminaPct): (Int, Int, Int, Double, Bool, Int) = lock.withLock {
            var effFloat = rawHealthBarsFloat
            if rawHealthVisible && rawHealthCritical {
                if rawHealthBarsFloat > 0.08 {
                    healthCritPeakFloat = rawHealthBarsFloat
                    healthCritPeakAt = hpNowTs
                } else if (hpNowTs - healthCritPeakAt) < 0.85 && healthCritPeakFloat > 0.08 {
                    effFloat = healthCritPeakFloat
                }
            } else if !rawHealthCritical {
                healthCritPeakFloat = 0.0
            }

            healthBarsFloatHistory.append(rawHealthVisible ? effFloat : -1.0)
            if healthBarsFloatHistory.count > 15 { healthBarsFloatHistory.removeFirst() }
            if rawHealthVisible {
                healthMaxBarsHistory.append(rawHealthMaxBars)
                if healthMaxBarsHistory.count > 15 { healthMaxBarsHistory.removeFirst() }
            }
            staminaPctHistory.append(rawStaminaPct)
            if staminaPctHistory.count > 15 { staminaPctHistory.removeFirst() }

            let sMed = staminaPctHistory.sorted()[staminaPctHistory.count / 2]
            let visVals = healthBarsFloatHistory.filter { $0 >= 0.0 }.sorted()
            if visVals.count * 2 >= healthBarsFloatHistory.count && !visVals.isEmpty {
                let fMed = visVals[visVals.count / 2]
                let maxB = healthMaxBarsHistory.isEmpty ? 2 : healthMaxBarsHistory.sorted()[healthMaxBarsHistory.count / 2]
                let q = HUDPerceptionOutput.quantizeHealthBars(floatBars: fMed, maxBars: maxB)
                healthPctHistory.append(q.pct)
                if healthPctHistory.count > 15 { healthPctHistory.removeFirst() }
                let critNow = rawHealthCritical || (fMed <= 0.45)
                return (q.pct, q.bars, maxB, (fMed * 100.0).rounded() / 100.0, critNow, sMed)
            } else {
                healthPctHistory.append(-1)
                if healthPctHistory.count > 15 { healthPctHistory.removeFirst() }
                return (-1, -1, 2, -1.0, false, sMed)
            }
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
        var rawHollowStars = 0
        var rawSolidWhiteStars = 0
        var rawGreyDimStars = 0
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

            let centerPt = sampleRGBLuma(cx, cy)
            let isHollowStar =
                coreMaxLuma >= 110
                && coreSat <= 0.28
                && (coreMean - Double(centerPt.luma)) >= 28.0
                && (coreMean - ringMean) >= 24.0
            let isGreyDimStar =
                !isLitStar
                && coreMaxLuma >= 72 && coreMaxLuma < 115
                && coreSat <= 0.24
                && (coreMean - ringMean) >= 18.0

            if isLitStar || isRedFlashingStar || isBlueFlashingStar {
                rawWantedStars += 1
                if isHollowStar {
                    rawHollowStars += 1
                } else {
                    rawSolidWhiteStars += 1
                }
            } else if isHollowStar {
                rawWantedStars += 1
                rawHollowStars += 1
            } else if isGreyDimStar {
                rawGreyDimStars += 1
            } else {
                break
            }
        }

        // Anti-jitter Hysteresis Filter (90-frame ≈ 1.5s window + asymmetric confirm) + Star Color / Blink State Classifier (CV03 v2.0)
        let (wantedStars, starBlinkOffRatio): (Int, Double) = lock.withLock {
            wantedStarHistory.append(rawWantedStars)
            if wantedStarHistory.count > 90 {
                wantedStarHistory.removeFirst(wantedStarHistory.count - 90)
            }
            let recent45 = wantedStarHistory.suffix(45)
            let zeroCount = recent45.filter { $0 == 0 }.count
            let offRatio = recent45.isEmpty ? 0.0 : Double(zeroCount) / Double(recent45.count)
            let sorted = wantedStarHistory.sorted()
            let candidate = sorted[(sorted.count * 60) / 100]
            if candidate == committedWantedStars {
                pendingWantedValue = committedWantedStars
                pendingWantedCount = 0
                return (committedWantedStars, offRatio)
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
            return (committedWantedStars, offRatio)
        }
        let topRightPoliceFlash = (trRedHits >= 3 && trBlueHits >= 3)
        let inMinimapRedZone = (redAlert >= 10) || (policeZoneRatio >= 0.06 && redAlert >= 6)
        let wantedStarState: WantedStarState
        if wantedStars == 0 {
            wantedStarState = .none
        } else if (starBlinkOffRatio >= 0.18 && starBlinkOffRatio <= 0.85 && !topRightPoliceFlash && !policeAlert) || (rawGreyDimStars >= 1 && rawSolidWhiteStars == 0) {
            wantedStarState = .greyFlash
        } else if rawHollowStars > rawSolidWhiteStars && !topRightPoliceFlash {
            wantedStarState = .hollow
        } else {
            wantedStarState = .solidWhite
        }

        // 5b. CV03 5-Heat Red Circle Scanner directly beneath top-right wanted stars (y≈0.105, 5 slots: 衣/臉/車/槍/雙)
        let heatSlotXs: [Double] = [0.795, 0.835, 0.875, 0.915, 0.955]
        let heatCy = Int((0.106 * Double(h)).rounded())
        let heatRadX = max(3, Int((0.008 * Double(w)).rounded()))
        let heatRadY = max(3, Int((0.012 * Double(h)).rounded()))
        var heatDetectedSlots = [Bool](repeating: false, count: 5)
        if heatCy - heatRadY >= 0 && heatCy + heatRadY < h {
            for (idx, hxNorm) in heatSlotXs.enumerated() {
                let hcx = Int((hxNorm * Double(w)).rounded())
                guard hcx - heatRadX >= 0, hcx + heatRadX < w else { continue }
                var redRingHits = 0
                let ringPts: [(Int, Int)] = [
                    (hcx - heatRadX, heatCy), (hcx + heatRadX, heatCy),
                    (hcx, heatCy - heatRadY), (hcx, heatCy + heatRadY),
                    (hcx - heatRadX / 2, heatCy - heatRadY / 2), (hcx + heatRadX / 2, heatCy - heatRadY / 2),
                    (hcx - heatRadX / 2, heatCy + heatRadY / 2), (hcx + heatRadX / 2, heatCy + heatRadY / 2)
                ]
                for (rxp, ryp) in ringPts {
                    let s = sampleRGBLuma(rxp, ryp)
                    if s.r >= 138 && (s.r - s.g) >= 52 && (s.r - s.b) >= 44 {
                        redRingHits += 1
                    }
                }
                // Require clean circular red-ring contrast (>=5 of 8 perimeter points red, center NOT solid red flood)
                let centerS = sampleRGBLuma(hcx, heatCy)
                let centerNotRedFlood = !(centerS.r >= 165 && (centerS.r - centerS.g) >= 65)
                if redRingHits >= 5 && centerNotRedFlood {
                    heatDetectedSlots[idx] = true
                }
            }
        }
        let heatFlags = HeatFlags(
            clothing: heatDetectedSlots[0],
            face: heatDetectedSlots[1],
            vehicle: heatDetectedSlots[2],
            weapon: heatDetectedSlots[3],
            couple: heatDetectedSlots[4]
        )
        let combinedPoliceAlert = policeAlert || topRightPoliceFlash || wantedStars >= 1

        // 5c. 60Hz Zero-Copy Minimap (N) North-Badge Perimeter Tracker (calibrated on real GTA6 frames -> 0°=N, 90°=E, 180°=S, 270°=W)
        let nbRxIn = max(2, Int((Double(w) * 0.0042).rounded()))
        let nbRyIn = max(2, Int((Double(h) * 0.0075).rounded()))
        let nbRxRing = max(4, Int((Double(w) * 0.0072).rounded()))
        let nbRyRing = max(4, Int((Double(h) * 0.0128).rounded()))
        let nbX0 = max(nbRxRing, Int(Double(w) * 0.008))
        let nbX1 = min(w - 1 - nbRxRing, Int(Double(w) * 0.246))
        let nbY0 = max(nbRyRing, Int(Double(h) * 0.748))
        let nbY1 = min(h - 1 - nbRyRing, Int(Double(h) * 0.986))
        let ringCos: [Double] = [1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071, 0.0, 0.7071]
        let ringSin: [Double] = [0.0, 0.7071, 1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071]
        var nbBestScore = -1e9
        var nbBestNx = -1.0
        var nbBestNy = -1.0
        var pyNB = nbY0
        while pyNB < nbY1 {
            let ny = Double(pyNB) / Double(h)
            var pxNB = nbX0
            while pxNB < nbX1 {
                let nx = Double(pxNB) / Double(w)
                if nx > 0.038 && nx < 0.214 && ny > 0.802 && ny < 0.940 {
                    pxNB += 3
                    continue
                }
                var darkRingHits = 0
                var ringSum = 0
                for ri in 0..<8 {
                    let qx = min(w - 1, max(0, pxNB + Int((ringCos[ri] * Double(nbRxRing)).rounded())))
                    let qy = min(h - 1, max(0, pyNB + Int((ringSin[ri] * Double(nbRyRing)).rounded())))
                    let s = sampleRGBLuma(qx, qy)
                    let sat = max(s.r, max(s.g, s.b)) - min(s.r, min(s.g, s.b))
                    ringSum += s.luma
                    if s.luma <= 62 && sat <= 38 { darkRingHits += 1 }
                }
                if darkRingHits >= 6 {
                    var whiteCnt = 0
                    var darkCnt = 0
                    var totCnt = 0
                    var satSum = 0
                    var maxLuma = 0
                    var sy = -nbRyIn
                    while sy <= nbRyIn {
                        var sx = -nbRxIn
                        while sx <= nbRxIn {
                            let s = sampleRGBLuma(pxNB + sx, pyNB + sy)
                            let sat = max(s.r, max(s.g, s.b)) - min(s.r, min(s.g, s.b))
                            totCnt += 1
                            satSum += sat
                            if s.luma > maxLuma { maxLuma = s.luma }
                            if s.luma >= 140 && sat <= 45 { whiteCnt += 1 }
                            if s.luma <= 80 { darkCnt += 1 }
                            sx += 2
                        }
                        sy += 2
                    }
                    if totCnt > 0 {
                        let wf = Double(whiteCnt) / Double(totCnt)
                        let df = Double(darkCnt) / Double(totCnt)
                        let meanSat = Double(satSum) / Double(totCnt)
                        if wf >= 0.12 && wf <= 0.78 && df >= 0.10 && meanSat <= 35.0 {
                            let ringMean = Double(ringSum) / 8.0
                            let sc = Double(darkRingHits) * 18.0 + (70.0 - ringMean) + Double(maxLuma) * 0.55 - abs(wf - 0.36) * 90.0
                            if sc > nbBestScore {
                                nbBestScore = sc
                                nbBestNx = nx
                                nbBestNy = ny
                            }
                        }
                    }
                }
                pxNB += 3
            }
            pyNB += 3
        }
        let nowNB = Date().timeIntervalSinceReferenceDate
        let smoothedHeadingDeg: Double = lock.withLock {
            if nbBestNx >= 0 {
                let dx = (nbBestNx - 0.125) / 0.110
                let dy = (nbBestNy - 0.867) / 0.105
                var rawHdg = (-atan2(dx, -dy) * 180.0 / .pi).truncatingRemainder(dividingBy: 360.0)
                if rawHdg < 0 { rawHdg += 360.0 }
                if cachedNorthHeadingDeg < 0 || (nowNB - lastNorthBadgeSeenAt) > 2.5 {
                    cachedNorthHeadingDeg = rawHdg
                } else {
                    var delta = (rawHdg - cachedNorthHeadingDeg + 540.0).truncatingRemainder(dividingBy: 360.0) - 180.0
                    if delta < -180.0 { delta += 360.0 }
                    // Smooth circular EMA (fast response 0.45, rejects 1-frame blips!)
                    var nextH = (cachedNorthHeadingDeg + delta * 0.45).truncatingRemainder(dividingBy: 360.0)
                    if nextH < 0 { nextH += 360.0 }
                    cachedNorthHeadingDeg = nextH
                }
                lastNorthBadgeSeenAt = nowNB
                return cachedNorthHeadingDeg
            } else if cachedNorthHeadingDeg >= 0 && (nowNB - lastNorthBadgeSeenAt) <= 1.8 {
                return cachedNorthHeadingDeg
            } else {
                return -1.0
            }
        }
        let nbCardinal: String
        let nbCardinalX: Double
        if smoothedHeadingDeg >= 0 {
            let baseDeg: Double
            if smoothedHeadingDeg < 45.0 || smoothedHeadingDeg >= 315.0 {
                nbCardinal = "N"; baseDeg = 0.0
            } else if smoothedHeadingDeg < 135.0 {
                nbCardinal = "E"; baseDeg = 90.0
            } else if smoothedHeadingDeg < 225.0 {
                nbCardinal = "S"; baseDeg = 180.0
            } else {
                nbCardinal = "W"; baseDeg = 270.0
            }
            // Signed error from current heading to nearest cardinal: positive = cardinal is to our RIGHT!
            var errDeg = (baseDeg - smoothedHeadingDeg + 540.0).truncatingRemainder(dividingBy: 360.0) - 180.0
            if errDeg < -180.0 { errDeg += 360.0 }
            nbCardinalX = max(0.05, min(0.95, 0.50 + (errDeg / 90.0) * 0.50))
        } else {
            nbCardinal = ""
            nbCardinalX = 0.50
        }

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

        // --- 7. OFFLINE-CALIBRATED BEV MINIMAP PURE PURSUIT + CONCAVE-ARROW S0 TRACKER + MIAMI ASPHALT MASK ---
        let prevArrowDeg = lock.withLock { lastMinimapArrowDeg }
        let ppRes = DrivingCVCore.extractPurePursuit(
            bgraBase: ptr,
            width: w,
            height: h,
            bytesPerRow: bytesPerRow,
            prevArrowDeg: prevArrowDeg,
            useArrowCompensation: true
        )
        lock.withLock { lastMinimapArrowDeg = ppRes.arrowHeadingDeg }
        let rmRes = DrivingCVCore.extractDrivableRoadMask(bgraBase: ptr, width: w, height: h, bytesPerRow: bytesPerRow)
        let laneRes = DrivingCVCore.extractLaneAndObstacles(bgraBase: ptr, width: w, height: h, bytesPerRow: bytesPerRow)
        let purePursuitDetected = ppRes.detected
        let purePursuitSteer = ppRes.steer
        let purePursuitHeadingDeg = ppRes.headingDeg
        let purePursuitCteM = ppRes.cteM
        let purePursuitTangentDeg = ppRes.tangentHeadingDeg
        let purePursuitCurvatureDeg = ppRes.curvatureAheadDeg
        let purePursuitArrowDeg = ppRes.arrowHeadingDeg
        let purePursuitArrowDetected = ppRes.arrowDetected
        let purePursuitLookaheadM = ppRes.lookaheadDistM
        let roadOpenL = rmRes.openL
        let roadOpenC = rmRes.openC
        let roadOpenR = rmRes.openR

        // 4c. Live Minimap Crop CGImage (~15 Hz, <0.08ms direct BGRA copy) for side-by-side BEV alignment inspection!
        let nowMiniCrop = Date().timeIntervalSinceReferenceDate
        let wantMiniCrop: Bool = lock.withLock {
            if nowMiniCrop - lastMinimapCropAt >= 0.065 {
                lastMinimapCropAt = nowMiniCrop
                return true
            }
            return false
        }
        if wantMiniCrop {
            let cropX0 = max(0, Int(Double(w) * 0.008))
            let cropY0 = max(0, Int(Double(h) * 0.690))
            let cropW = max(32, min(w - cropX0, Int(Double(w) * 0.215)))
            let cropH = max(24, min(h - cropY0, Int(Double(h) * 0.265)))
            let outW = 192, outH = 128
            var rgba = [UInt8](repeating: 255, count: outW * outH * 4)
            for oy in 0..<outH {
                let sy = min(h - 1, cropY0 + (oy * cropH) / outH)
                let rowOff = sy * bytesPerRow
                let dstRow = oy * outW * 4
                for ox in 0..<outW {
                    let sx = min(w - 1, cropX0 + (ox * cropW) / outW)
                    let srcOff = rowOff + sx * 4
                    let dOff = dstRow + ox * 4
                    rgba[dOff] = ptr[srcOff + 2]     // R
                    rgba[dOff + 1] = ptr[srcOff + 1] // G
                    rgba[dOff + 2] = ptr[srcOff]     // B
                    rgba[dOff + 3] = 255
                }
            }
            let miniCG: CGImage? = rgba.withUnsafeMutableBytes { rawPtr in
                guard let basePtr = rawPtr.baseAddress,
                      let ctx = CGContext(
                        data: basePtr,
                        width: outW, height: outH,
                        bitsPerComponent: 8, bytesPerRow: outW * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                      ) else { return nil }
                return ctx.makeImage()
            }
            if let miniCG {
                lock.withLock { latestMinimapCG = miniCG }
            }
        }

        // 4d. 16x16 Ego-Heading-Aligned Minimap Road/Building/Police/Shop Occupancy Grid for Unified BEV (<0.05ms zero-copy)
        //     EXACTLY matches the BEV +10m forward / -3m rear / ±6.5m lateral coordinate frame (1:1 alignment!):
        //     Row 0 = +10.0m ahead, Row 15 = -3.0m rear; Col 0 = -6.5m left, Col 15 = +6.5m right.
        var minimapBevGrid = [UInt8](repeating: 0, count: 256)
        do {
            // GTA 6 minimap is Heading-Up (player arrow points straight UP at ~50% width, ~74% height of minimap box).
            // Use gentle arrow compensation when small (<25 deg), otherwise keep pure Heading-Up so BEV locks 1:1 with minimap!
            let clampedArrowDeg = abs(purePursuitArrowDeg) <= 25.0 ? purePursuitArrowDeg : 0.0
            let arrowRad = clampedArrowDeg * Double.pi / 180.0
            let cosA = cos(arrowRad), sinA = sin(arrowRad)
            let playerPxX = Double(miniX0) + Double(miniW) * 0.50
            let playerPxY = Double(miniY0) + Double(miniH) * 0.74
            // Calibrated GTA 6 minimap scale: ~10m ahead spans ~32% of minimap height, -3m behind spans ~10% below arrow
            let pxPerMeterY = Double(miniH) / 31.0
            let pxPerMeterX = pxPerMeterY
            for gy in 0..<16 {
                let distM = 10.0 - (Double(gy) / 15.0) * 13.0 // +10.0m (top) .. -3.0m (bottom)
                for gx in 0..<16 {
                    let latM = ((Double(gx) / 15.0) * 2.0 - 1.0) * 6.5 // -6.5m (left) .. +6.5m (right)
                    let mRight = latM * cosA + distM * sinA
                    let mUp = -latM * sinA + distM * cosA
                    let px = Int((playerPxX + mRight * pxPerMeterX).rounded())
                    let py = Int((playerPxY - mUp * pxPerMeterY).rounded())
                    guard px >= miniX0 && px < min(w, miniX0 + miniW) && py >= miniY0 && py < min(h, miniY0 + miniH) else { continue }
                    let off = py * bytesPerRow + px * 4
                    let bv = Int(ptr[off]), gv = Int(ptr[off + 1]), rv = Int(ptr[off + 2])
                    let hsv = MinimapHSVPIDController.rgbToHSV(r: rv, g: gv, b: bv)
                    let luma = (rv + (gv << 1) + bv) >> 2
                    let cell: UInt8
                    if hsv.h >= 165.0 && hsv.h <= 205.0 && hsv.s >= 0.42 && hsv.v >= 0.45 {
                        cell = 2 // Cyan GPS route
                    } else if ((hsv.h <= 18.0 || hsv.h >= 342.0) || (hsv.h >= 195.0 && hsv.h <= 258.0)) && hsv.s >= 0.48 && hsv.v >= 0.45 {
                        cell = 3 // Red/Blue police vision cone / search zone
                    } else if ((hsv.h >= 252.0 && hsv.h <= 356.0) || (hsv.h >= 40.0 && hsv.h <= 68.0)) && hsv.s >= 0.28 && hsv.v >= 0.48 {
                        cell = 4 // Shop / Pay 'n' Spray POI blip
                    } else if luma >= roadLumaThresh && hsv.s <= roadSatThresh {
                        cell = 1 // Drivable minimap road / parking asphalt
                    } else if luma <= 92 && hsv.s <= 0.32 {
                        cell = 5 // Minimap dark building footprint / solid block
                    } else {
                        cell = 0 // Off-road grass / terrain
                    }
                    minimapBevGrid[gy * 16 + gx] = cell
                }
            }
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
            topLeftHealthBars: topLeftHealthBars,
            topLeftHealthMaxBars: topLeftHealthMaxBars,
            topLeftHealthBarsFloat: topLeftHealthBarsFloat,
            topLeftHealthCritical: topLeftHealthCritical,
            topLeftStaminaPct: topLeftStaminaPct,
            topRightWantedStars: wantedStars,
            edgeThreatDirection: edgeThreatDirection,
            edgePoliceFlash: edgePoliceFlash,
            policeZoneRatio: policeZoneRatio,
            policeCentroidX: policeCentroidX,
            policeCentroidY: policeCentroidY,
            policeEscapeSteerX: policeEscapeSteerX,
            compassYawDelta: compassYawDelta,
            minimapRoadLeft: minimapRoadLeft,
            minimapRoadCenter: minimapRoadCenter,
            minimapRoadRight: minimapRoadRight,
            minimapRoadSteerX: minimapRoadSteerX,
            minimapStoreCount: minimapStoreCount,
            nearestStoreSteerX: nearestStoreSteerX,
            lumaDescriptor: lumaDescriptor,
            minimapPatch: minimapPatch,
            wantedStarState: wantedStarState,
            heatFlags: heatFlags,
            inMinimapRedZone: inMinimapRedZone,
            compassHeadingDeg: smoothedHeadingDeg,
            compassCardinal: nbCardinal,
            compassCardinalX: nbCardinalX,
            purePursuitDetected: purePursuitDetected,
            purePursuitSteer: purePursuitSteer,
            purePursuitHeadingDeg: purePursuitHeadingDeg,
            purePursuitCteM: purePursuitCteM,
            purePursuitTangentDeg: purePursuitTangentDeg,
            purePursuitCurvatureDeg: purePursuitCurvatureDeg,
            purePursuitArrowDeg: purePursuitArrowDeg,
            purePursuitArrowDetected: purePursuitArrowDetected,
            purePursuitLookaheadM: purePursuitLookaheadM,
            roadOpenL: roadOpenL,
            roadOpenC: roadOpenC,
            roadOpenR: roadOpenR,
            laneDetected: laneRes.detected,
            laneAimX: laneRes.aimX,
            laneAimOffset: laneRes.aimOffset,
            laneConfidence: laneRes.confidence,
            laneLeftBands: laneRes.leftBands,
            laneRightBands: laneRes.rightBands,
            laneCenterBands: laneRes.centerBands,
            obstacleAvoidShift: laneRes.obstacleAvoidShift,
            cvObstacles: laneRes.obstacles.map {
                CVNearbyObstacle(
                    x: $0.x, y: $0.y, w: $0.w, h: $0.h,
                    distM: $0.distM, lateralM: $0.lateralM,
                    source: $0.source, threat: $0.threat
                )
            },
            purePursuitBevLatM: ppRes.bevRoutePoints.map(\.latM),
            purePursuitBevDistM: ppRes.bevRoutePoints.map(\.distM),
            topCompassPoliceDetected: topCompassScan.policeDetected,
            topCompassPoliceOffsetX: topCompassScan.policeOffsetX,
            topCompassPoliceRatio: topCompassScan.policeRatio,
            topCompassWaypointDetected: topCompassScan.waypointDetected,
            topCompassWaypointOffsetX: topCompassScan.waypointOffsetX,
            minimapBevGrid: minimapBevGrid
        )
    }

    /// Quantizes continuous GTA 6 HP bar fill (0.0...3.0, capped at 3 bars max) into discrete bar count (0..3) & percentage (0..100).
    public static func quantizeHealthBars(floatBars: Double, maxBars: Int = 2) -> (bars: Int, pct: Int) {
        let clampedMax = min(3, max(1, maxBars))
        let f = min(Double(clampedMax), max(0.0, floatBars))
        let bars: Int
        if f <= 0.08 {
            bars = 0
        } else if f <= 1.05 {
            bars = 1
        } else if f <= 2.05 {
            bars = 2
        } else {
            bars = 3
        }
        let pct = min(100, max(0, Int(((f / Double(clampedMax)) * 100.0).rounded())))
        return (min(3, bars), pct)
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

    /// C78: Pixel-calibrated GTA 6 white-on-black □ struggle QTE bullseye detector (BGRA buffer).
    /// Calibrated on live PS5 capture (`c77_busted_qte_3.jpg`):
    ///   - Solid bright neutral-white inner square core (rSq = 0.0022 * w, luma >= 195 center / >= 180 corners)
    ///   - Crisp dark circular moat (rMoat = 0.0046 * w, avgL <= 105, >=13/16 dark with high contrast)
    ///   - Crisp bright neutral-white outer ring (rRing = 0.0070..0.0076 * w, avgL >= 175, >=13/16 bright)
    ///   - Dark outer drop-shadow halo (rOut = 0.0103 * w, >=11/16 darker than ring by >= 45 luma)
    /// Uses 4-cardinal fast reject before 16-angle verification (< 1ms on 1080p!).
    public static func detectWhiteSquareQTEScoreBGRA(
        baseAddress ptr: UnsafePointer<UInt8>,
        bytesPerRow: Int,
        width w: Int,
        height h: Int,
        roiWidth: Int? = nil,
        roiHeight: Int? = nil
    ) -> Double {
        let gw = roiWidth ?? w
        let gh = roiHeight ?? h
        guard gw >= 320, gh >= 180, w >= gw, h >= gh else { return 0.0 }

        @inline(__always)
        func lc(_ x: Int, _ y: Int) -> (luma: Int, chroma: Int) {
            let row = ptr.advanced(by: y * bytesPerRow)
            let off = x * 4
            let b = Int(row[off])
            let g = Int(row[off + 1])
            let r = Int(row[off + 2])
            let luma = (r * 77 + g * 150 + b * 29) >> 8
            let mx = max(r, max(g, b))
            let mn = min(r, min(g, b))
            return (luma, mx - mn)
        }

        let rSq = max(1, Int(round(Double(gw) * 0.0022)))
        let rMoat = Double(gw) * 0.0046
        let rMoatI = max(2, Int(round(rMoat)))
        let rRingA = Double(gw) * 0.0070
        let rRingB = Double(gw) * 0.0076
        let rOut = Double(gw) * 0.0103
        let margin = max(12, Int(ceil(rOut)) + 2)
        let step = max(1, gw / 640)

        let x0 = max(margin, Int(Double(gw) * 0.18))
        let x1 = min(gw - margin, Int(Double(gw) * 0.82))
        let y0 = max(margin, Int(Double(gh) * 0.22))
        let y1 = min(gh - margin, Int(Double(gh) * 0.84))
        guard x1 > x0, y1 > y0 else { return 0.0 }

        // Precomputed 16 unit circle offsets at each ring radius
        var moatOffsets: [(Int, Int)] = []
        var ringAOffsets: [(Int, Int)] = []
        var ringBOffsets: [(Int, Int)] = []
        var outOffsets: [(Int, Int)] = []
        moatOffsets.reserveCapacity(16)
        ringAOffsets.reserveCapacity(16)
        ringBOffsets.reserveCapacity(16)
        outOffsets.reserveCapacity(16)
        for i in 0..<16 {
            let a = Double(i) * (2.0 * Double.pi / 16.0)
            let ca = cos(a), sa = sin(a)
            moatOffsets.append((Int(round(ca * rMoat)), Int(round(sa * rMoat))))
            ringAOffsets.append((Int(round(ca * rRingA)), Int(round(sa * rRingA))))
            ringBOffsets.append((Int(round(ca * rRingB)), Int(round(sa * rRingB))))
            outOffsets.append((Int(round(ca * rOut)), Int(round(sa * rOut))))
        }

        var bestScore = 0.0
        var y = y0
        while y < y1 {
            var x = x0
            while x < x1 {
                let c = lc(x, y)
                if c.luma >= 195 && c.chroma <= 42 {
                    // 4-cardinal fast moat reject (eliminates 99.8% of sky/white UI pixels in 4 lookups!)
                    let mN = lc(x, y - rMoatI).luma
                    let mS = lc(x, y + rMoatI).luma
                    let mW = lc(x - rMoatI, y).luma
                    let mE = lc(x + rMoatI, y).luma
                    if mN <= 125 && mS <= 125 && mW <= 125 && mE <= 125 {
                        // Solid inner white square corners
                        let c1 = lc(x - rSq, y - rSq)
                        let c2 = lc(x + rSq, y - rSq)
                        let c3 = lc(x - rSq, y + rSq)
                        let c4 = lc(x + rSq, y + rSq)
                        if c1.luma >= 180 && c1.chroma <= 45 && c2.luma >= 180 && c2.chroma <= 45 &&
                           c3.luma >= 180 && c3.chroma <= 45 && c4.luma >= 180 && c4.chroma <= 45 {
                            // Full 16-point dark circular moat
                            var moatDark = 0
                            var moatSum = 0
                            for (dx, dy) in moatOffsets {
                                let ml = lc(x + dx, y + dy).luma
                                moatSum += ml
                                if ml <= 125 && (c.luma - ml) >= 85 { moatDark += 1 }
                            }
                            if moatDark >= 13 && (moatSum >> 4) <= 105 {
                                // Full 16-point bright neutral white outer ring
                                var ringBright = 0
                                var ringSum = 0
                                for i in 0..<16 {
                                    let (ax, ay) = ringAOffsets[i]
                                    let (bx, by) = ringBOffsets[i]
                                    let pA = lc(x + ax, y + ay)
                                    let pB = lc(x + bx, y + by)
                                    let bestP = pA.luma >= pB.luma ? pA : pB
                                    ringSum += bestP.luma
                                    if bestP.luma >= 165 && bestP.chroma <= 45 { ringBright += 1 }
                                }
                                let ringAvg = ringSum >> 4
                                if ringBright >= 13 && ringAvg >= 175 {
                                    // Full 16-point dark outer drop-shadow halo
                                    var outDark = 0
                                    for (dx, dy) in outOffsets {
                                        let ol = lc(x + dx, y + dy).luma
                                        if ol <= 145 && (ringAvg - ol) >= 45 { outDark += 1 }
                                    }
                                    if outDark >= 11 {
                                        let q = Double(moatDark + ringBright + outDark) / 48.0
                                        let sc = 0.020 + 0.025 * q
                                        if sc > bestScore { bestScore = sc }
                                    }
                                }
                            }
                        }
                    }
                }
                x += step
            }
            y += step
        }
        return bestScore
    }
}
