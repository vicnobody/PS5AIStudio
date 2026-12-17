import AppKit
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

public struct StreamStatus: Codable, Equatable, Sendable {
    public let connected: Bool
    public let fps: Double
    public let targetFPS: Int
    public let windowTitle: String
    public let resolution: String
    public let lastError: String?
}

public final class LiveStreamCapturer: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    public let ownerKeyword: String
    public let targetFPS: Int
    public let maxDimension: CGFloat
    public let jpegQuality: CGFloat

    private let locator: any WindowLocating
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let sampleQueue = DispatchQueue(label: "com.ps5geminiagent.livestream.samples", qos: .userInteractive)
    private let lock = NSLock()

    private var stream: SCStream?
    private var currentWindowInfo: WindowInfo?
    private var latestJPEG: Data?
    private var latestSequence: UInt64 = 0
    private var frameTimestamps: [TimeInterval] = []
    private var lastErrorMessage: String?
    private var isConnected = false
    private var frameWaiters: [UUID: @Sendable (Data) -> Void] = [:]

    public init(
        ownerKeyword: String = "chiaki",
        targetFPS: Int = 30,
        maxDimension: CGFloat = 640,
        jpegQuality: CGFloat = 0.50,
        locator: any WindowLocating = WindowLocator()
    ) {
        self.ownerKeyword = ownerKeyword
        self.targetFPS = max(1, min(targetFPS, 60))
        self.maxDimension = maxDimension
        self.jpegQuality = jpegQuality
        self.locator = locator
        super.init()
    }

    public func start() async {
        do {
            try await startStreamInternal()
        } catch {
            lock.withLock {
                isConnected = false
                lastErrorMessage = error.localizedDescription
            }
        }
    }

    public func stop() async {
        let activeStream = lock.withLock { () -> SCStream? in
            let s = stream
            stream = nil
            isConnected = false
            return s
        }
        if let activeStream {
            try? await activeStream.stopCapture()
        }
    }

    public func reconnectIfNeeded() async {
        let connected = lock.withLock { isConnected }
        if !connected {
            await start()
        }
    }

    public func latestSnapshot() -> (jpeg: Data, windowInfo: WindowInfo, sequence: UInt64)? {
        lock.withLock {
            guard let jpeg = latestJPEG, let info = currentWindowInfo else { return nil }
            return (jpeg, info, latestSequence)
        }
    }

    public func status() -> StreamStatus {
        let now = Date().timeIntervalSinceReferenceDate
        return lock.withLock {
            frameTimestamps.removeAll { now - $0 > 1.0 }
            let fps = Double(frameTimestamps.count)
            let res: String
            if let info = currentWindowInfo {
                res = "\(Int(info.frame.width))x\(Int(info.frame.height))"
            } else {
                res = "-"
            }
            return StreamStatus(
                connected: isConnected,
                fps: fps,
                targetFPS: targetFPS,
                windowTitle: currentWindowInfo?.title ?? currentWindowInfo?.ownerName ?? "",
                resolution: res,
                lastError: lastErrorMessage
            )
        }
    }

    public func subscribeFrames(_ handler: @escaping @Sendable (Data) -> Void) -> UUID {
        let id = UUID()
        lock.withLock {
            frameWaiters[id] = handler
        }
        if let existing = lock.withLock({ latestJPEG }) {
            handler(existing)
        }
        return id
    }

    public func unsubscribeFrames(_ id: UUID) {
        _ = lock.withLock {
            frameWaiters.removeValue(forKey: id)
        }
    }

    private func startStreamInternal() async throws {
        await stop()

        var located = try await locator.locateWindow(ownerKeyword: ownerKeyword, minimumWidth: 200)
        if !located.scWindow.isOnScreen {
            if let app = NSRunningApplication(processIdentifier: located.info.ownerPID) {
                _ = app.activate(options: [])
                try await Task.sleep(nanoseconds: 300_000_000)
                located = try await locator.locateWindow(ownerKeyword: ownerKeyword, minimumWidth: 200)
            }
        }

        let filter = SCContentFilter(desktopIndependentWindow: located.scWindow)
        let config = SCStreamConfiguration()
        config.showsCursor = false
        config.scalesToFit = true
        config.capturesAudio = false
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(targetFPS))
        config.queueDepth = 3

        let targetSize = FrameCapturer.scaledSize(
            for: located.info.frame.size,
            maxDimension: maxDimension
        )
        config.width = max(2, Int(targetSize.width.rounded()) & ~1)
        config.height = max(2, Int(targetSize.height.rounded()) & ~1)

        let newStream = SCStream(filter: filter, configuration: config, delegate: self)
        try newStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: sampleQueue)
        try await newStream.startCapture()

        lock.withLock {
            self.stream = newStream
            self.currentWindowInfo = located.info
            self.isConnected = true
            self.lastErrorMessage = nil
        }
    }

    // MARK: - SCStreamOutput

    public func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .screen, sampleBuffer.isValid else { return }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let rect = CGRect(
            x: 0,
            y: 0,
            width: CVPixelBufferGetWidth(pixelBuffer),
            height: CVPixelBufferGetHeight(pixelBuffer)
        )
        guard let cgImage = ciContext.createCGImage(ciImage, from: rect) else { return }
        guard let jpegData = try? FrameCapturer.encodeJPEG(
            image: cgImage,
            maxDimension: maxDimension,
            quality: jpegQuality
        ) else {
            return
        }

        let now = Date().timeIntervalSinceReferenceDate
        let subscribers: [@Sendable (Data) -> Void] = lock.withLock {
            latestJPEG = jpegData
            latestSequence &+= 1
            frameTimestamps.append(now)
            frameTimestamps.removeAll { now - $0 > 1.0 }
            isConnected = true
            lastErrorMessage = nil
            return Array(frameWaiters.values)
        }

        for subscriber in subscribers {
            subscriber(jpegData)
        }
    }

    // MARK: - SCStreamDelegate

    public func stream(_ stream: SCStream, didStopWithError error: any Error) {
        lock.withLock {
            self.isConnected = false
            self.lastErrorMessage = error.localizedDescription
        }
    }
}
