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

    private var sps: Data?
    private var pps: Data?
    private var formatDescription: CMVideoFormatDescription?
    private var decompressionSession: VTDecompressionSession?
    private weak var displayLayer: AVSampleBufferDisplayLayer?

    private var latestAIImage: CGImage?
    private var latestBuffer: CVPixelBuffer?
    private var latestDirectCVFrame: DirectCVFrame = .empty
    private var previousLumaGrid: [UInt8] = []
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

    public init() {}

    deinit {
        reset()
    }

    public func attachDisplayLayer(_ layer: AVSampleBufferDisplayLayer?) {
        lock.withLock {
            self.displayLayer = layer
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
        let layer = lock.withLock { () -> AVSampleBufferDisplayLayer? in
            if let session = decompressionSession {
                VTDecompressionSessionInvalidate(session)
                decompressionSession = nil
            }
            formatDescription = nil
            sps = nil
            pps = nil
            latestAIImage = nil
            frameTimestamps.removeAll()
            currentResolutionText = "-"
            return displayLayer
        }
        if let layer {
            DispatchQueue.main.async {
                layer.sampleBufferRenderer.flush(removingDisplayedImage: true, completionHandler: nil)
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

        lock.withLock {
            if let old = decompressionSession {
                VTDecompressionSessionInvalidate(old)
            }
            formatDescription = formatDesc
            decompressionSession = newSession
            currentResolutionText = resText
        }
    }

    private func processSlices(_ slices: [Data]) {
        let now = Date().timeIntervalSinceReferenceDate
        let (session, formatDesc, layer, shouldDecodeForAI, shouldRunDirectCV, fps, resText) = lock.withLock {
            () -> (VTDecompressionSession?, CMVideoFormatDescription?, AVSampleBufferDisplayLayer?, Bool, Bool, Int, String) in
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
            return (decompressionSession, formatDescription, displayLayer, needAI, needCV, frameTimestamps.count, currentResolutionText)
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

        // 1. ZERO-COPY GPU 60 FPS DISPLAY
        if let layer {
            let renderer = layer.sampleBufferRenderer
            if renderer.status == .failed {
                renderer.flush()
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

        // 1. Bottom-left Minimap HSV scan (32x32 stride samples)
        let miniX0 = Int(Double(w) * 0.01)
        let miniW = max(32, Int(Double(w) * 0.22))
        let miniY0 = Int(Double(h) * 0.72)
        let miniH = max(32, Int(Double(h) * 0.25))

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

        // 2. High-precision 20x20 Center Lock-Ring Red-Glow Gradient + PlayStation □ Square QTE detector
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
        let redGlowRatio = redGlowScore / 400.0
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

        return DirectCVFrame(
            timestamp: Date().timeIntervalSinceReferenceDate,
            width: w,
            height: h,
            gpsDetected: gpsDetected,
            nearOffset: nearOffset,
            farOffset: farOffset,
            curvature: curvature,
            policeAlert: policeAlert,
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
            squarePinkRatio: squarePinkRatio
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
