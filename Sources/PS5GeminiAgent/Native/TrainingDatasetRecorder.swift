import AVFoundation
import CLibChiaki
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation

/// Single 30Hz training frame action + telemetry record saved into `actions.jsonl`.
public struct RecordedActionFrame: Codable, Sendable {
    public let frameIndex: Int
    public let timestampSec: Double
    public let monotonicNs: UInt64
    public let humanTakeover: Bool
    public let scene: String
    public let speedProxy: Double
    /// Full normalized 19-dim DualSense action vector:
    /// [0]=left_x, [1]=left_y, [2]=right_x, [3]=right_y, [4]=r2, [5]=l2,
    /// [6]=cross, [7]=circle, [8]=square, [9]=triangle, [10]=l1, [11]=r1,
    /// [12]=l3, [13]=r3, [14]=dpad_up, [15]=dpad_down, [16]=dpad_left, [17]=dpad_right, [18]=options
    public let action: [Double]
    public let buttonsBitmask: UInt32
}

/// Metadata written to `meta.json` inside each saved training episode folder.
public struct TrainingEpisodeMeta: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public var title: String
    public var category: String      // "driving" | "on_foot" | "flying" | "cracking" | "combat" | "general"
    public let createdAtISO: String
    public let fps: Int
    public let width: Int
    public let height: Int
    public let frameCount: Int
    public let durationSeconds: Double
    public let interventionFrames: Int
    public let actionNames: [String]
    public var folderPath: String

    public static let standardActionNames: [String] = [
        "left_x", "left_y", "right_x", "right_y", "r2_throttle", "l2_brake",
        "cross", "circle", "square", "triangle", "l1", "r1",
        "l3", "r3", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "options"
    ]
}

/// Staging recording awaiting user's Title + Category confirmation before final save.
public struct PendingTrainingRecording: Equatable, Sendable {
    public let id: String
    public let stagingURL: URL
    public let frameCount: Int
    public let durationSeconds: Double
    public let interventionFrames: Int
    public let suggestedCategory: String
}

/// Native 30.0 FPS Hardware-Accelerated H.264 MP4 + JSONL Action Recorder for LeRobot / ACT imitation learning.
/// Uses exact `CMTime(value: frameIndex, timescale: 30)` so recorded video & actions have zero timestamp drift!
public final class TrainingDatasetRecorder: @unchecked Sendable {
    public static let defaultDatasetsPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/datasets"

    private let queue = DispatchQueue(label: "ps5.training.recorder", qos: .userInitiated)
    private let stateLock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var pixelBufferAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var actionsFileHandle: FileHandle?

    private var stagingURL: URL?
    private var recordingID: String = ""
    private var isRecordingFlag: Bool = false
    private var frameIndex: Int = 0
    private var atomicFrameCount: Int = 0
    private var atomicIsRecording: Bool = false
    private var interventionCount: Int = 0
    private var lastFrameRecordTime: TimeInterval = 0
    private var suggestedCategory: String = "driving"

    public let targetWidth = 640
    public let targetHeight = 360
    public let targetFPS = 50

    public init() {}

    public var isRecording: Bool {
        stateLock.withLock { atomicIsRecording }
    }

    public var currentFrameCount: Int {
        stateLock.withLock { atomicFrameCount }
    }

    public func startRecording(in baseDirectory: URL, suggestedCategory: String = "driving") throws {
        try queue.sync {
            guard !isRecordingFlag else { return }
            let fm = FileManager.default
            try fm.createDirectory(at: baseDirectory, withIntermediateDirectories: true)

            let id = UUID().uuidString.prefix(8).lowercased()
            let stageDir = baseDirectory.appendingPathComponent(".staging_\(id)", isDirectory: true)
            try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)

            let videoURL = stageDir.appendingPathComponent("frames.mp4")
            let actionsURL = stageDir.appendingPathComponent("actions.jsonl")
            fm.createFile(atPath: actionsURL.path, contents: nil)
            let fh = try FileHandle(forWritingTo: actionsURL)

            let writer = try AVAssetWriter(outputURL: videoURL, fileType: .mp4)
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: targetWidth,
                AVVideoHeightKey: targetHeight,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 4_500_000,
                    AVVideoExpectedSourceFrameRateKey: targetFPS,
                    AVVideoMaxKeyFrameIntervalKey: targetFPS
                ]
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            input.expectsMediaDataInRealTime = true

            let sourceAttrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: targetWidth,
                kCVPixelBufferHeightKey as String: targetHeight
            ]
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: sourceAttrs
            )

            guard writer.canAdd(input) else {
                throw NSError(domain: "TrainingDatasetRecorder", code: 1, userInfo: [NSLocalizedDescriptionKey: "無法建立 MP4 視訊寫入器"])
            }
            writer.add(input)
            writer.startWriting()
            writer.startSession(atSourceTime: .zero)

            self.assetWriter = writer
            self.videoInput = input
            self.pixelBufferAdaptor = adaptor
            self.actionsFileHandle = fh
            self.stagingURL = stageDir
            self.recordingID = String(id)
            self.frameIndex = 0
            self.interventionCount = 0
            self.lastFrameRecordTime = 0
            self.suggestedCategory = suggestedCategory
            self.isRecordingFlag = true
            self.stateLock.withLock {
                self.atomicFrameCount = 0
                self.atomicIsRecording = true
            }
        }
    }

    /// Zero-copy GPU path: appends one `CVPixelBuffer` directly from VideoToolbox at 50 FPS (640x360)
    /// without ANY CPU `CGImage` allocation or MainActor stall!
    public func appendIfDue(
        pixelBuffer srcPB: CVPixelBuffer,
        buttons: UInt32,
        l2: UInt8,
        r2: UInt8,
        lx: Int16,
        ly: Int16,
        rx: Int16,
        ry: Int16,
        humanTakeover: Bool,
        scene: String,
        speedProxy: Double
    ) {
        let now = Date().timeIntervalSinceReferenceDate
        queue.async { [weak self] in
            guard let self, self.isRecordingFlag else { return }
            if self.lastFrameRecordTime > 0 && (now - self.lastFrameRecordTime) < 0.0185 {
                return
            }
            guard let input = self.videoInput,
                  let adaptor = self.pixelBufferAdaptor,
                  input.isReadyForMoreMediaData,
                  let pool = adaptor.pixelBufferPool else {
                return
            }

            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess,
                  let pb = pbOut else {
                return
            }

            // Hardware GPU-to-GPU scale directly from VideoToolbox IOSurface -> 640x360 AVAssetWriter CVPixelBuffer!
            let srcW = Double(CVPixelBufferGetWidth(srcPB))
            let srcH = Double(CVPixelBufferGetHeight(srcPB))
            guard srcW > 0, srcH > 0 else { return }
            let scaleX = Double(self.targetWidth) / srcW
            let scaleY = Double(self.targetHeight) / srcH
            let scaledCI = CIImage(cvPixelBuffer: srcPB).transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            self.ciContext.render(
                scaledCI,
                to: pb,
                bounds: CGRect(x: 0, y: 0, width: self.targetWidth, height: self.targetHeight),
                colorSpace: CGColorSpaceCreateDeviceRGB()
            )

            self.commitEncodedFrame(
                pb: pb,
                now: now,
                buttons: buttons,
                l2: l2,
                r2: r2,
                lx: lx,
                ly: ly,
                rx: rx,
                ry: ry,
                humanTakeover: humanTakeover,
                scene: scene,
                speedProxy: speedProxy
            )
        }
    }

    private func commitEncodedFrame(
        pb: CVPixelBuffer,
        now: TimeInterval,
        buttons: UInt32,
        l2: UInt8,
        r2: UInt8,
        lx: Int16,
        ly: Int16,
        rx: Int16,
        ry: Int16,
        humanTakeover: Bool,
        scene: String,
        speedProxy: Double
    ) {
        let idx = self.frameIndex
        let pts = CMTime(value: CMTimeValue(idx), timescale: CMTimeScale(self.targetFPS))
        guard let adaptor = self.pixelBufferAdaptor, adaptor.append(pb, withPresentationTime: pts) else { return }

        func bit(_ mask: Int) -> Double { (buttons & UInt32(mask)) != 0 ? 1.0 : 0.0 }
        let actionVec: [Double] = [
            Double(lx) / 32767.0,
            Double(ly) / 32767.0,
            Double(rx) / 32767.0,
            Double(ry) / 32767.0,
            Double(r2) / 255.0,
            Double(l2) / 255.0,
            bit(CB_BTN_CROSS),
            bit(CB_BTN_CIRCLE),
            bit(CB_BTN_SQUARE),
            bit(CB_BTN_TRIANGLE),
            bit(CB_BTN_L1),
            bit(CB_BTN_R1),
            bit(CB_BTN_L3),
            bit(CB_BTN_R3),
            bit(CB_BTN_DPAD_UP),
            bit(CB_BTN_DPAD_DOWN),
            bit(CB_BTN_DPAD_LEFT),
            bit(CB_BTN_DPAD_RIGHT),
            bit(CB_BTN_OPTIONS)
        ]

        let rec = RecordedActionFrame(
            frameIndex: idx,
            timestampSec: Double(idx) / Double(self.targetFPS),
            monotonicNs: clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW),
            humanTakeover: humanTakeover,
            scene: scene,
            speedProxy: speedProxy,
            action: actionVec,
            buttonsBitmask: buttons
        )

        if let data = try? JSONEncoder().encode(rec), let fh = self.actionsFileHandle {
            fh.write(data)
            fh.write(Data([0x0A]))
        }

        self.frameIndex += 1
        if humanTakeover { self.interventionCount += 1 }
        self.lastFrameRecordTime = now
        let updatedCount = self.frameIndex
        self.stateLock.withLock { self.atomicFrameCount = updatedCount }
    }

    /// Appends one frame + full 19-dim DualSense action at strict 30.0 FPS cadence.
    public func appendIfDue(
        cgImage: CGImage,
        buttons: UInt32,
        l2: UInt8,
        r2: UInt8,
        lx: Int16,
        ly: Int16,
        rx: Int16,
        ry: Int16,
        humanTakeover: Bool,
        scene: String,
        speedProxy: Double
    ) {
        let now = Date().timeIntervalSinceReferenceDate
        queue.async { [weak self] in
            guard let self, self.isRecordingFlag else { return }
            // Enforce strict ~50 Hz capture cadence (20ms) for crisp icons & QTE training frames!
            if self.lastFrameRecordTime > 0 && (now - self.lastFrameRecordTime) < 0.0185 {
                return
            }
            guard let input = self.videoInput,
                  let adaptor = self.pixelBufferAdaptor,
                  input.isReadyForMoreMediaData,
                  let pool = adaptor.pixelBufferPool else {
                return
            }

            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess,
                  let pb = pbOut else {
                return
            }

            // Render resized 256x256 BGRA frame directly into pixel buffer
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb),
               let ctx = CGContext(
                data: base,
                width: self.targetWidth,
                height: self.targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
               ) {
                ctx.interpolationQuality = .medium
                ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: self.targetWidth, height: self.targetHeight))
            }
            CVPixelBufferUnlockBaseAddress(pb, [])

            let idx = self.frameIndex
            let pts = CMTime(value: CMTimeValue(idx), timescale: CMTimeScale(self.targetFPS))
            guard adaptor.append(pb, withPresentationTime: pts) else { return }

            func bit(_ mask: Int) -> Double { (buttons & UInt32(mask)) != 0 ? 1.0 : 0.0 }
            let actionVec: [Double] = [
                Double(lx) / 32767.0,
                Double(ly) / 32767.0,
                Double(rx) / 32767.0,
                Double(ry) / 32767.0,
                Double(r2) / 255.0,
                Double(l2) / 255.0,
                bit(CB_BTN_CROSS),
                bit(CB_BTN_CIRCLE),
                bit(CB_BTN_SQUARE),
                bit(CB_BTN_TRIANGLE),
                bit(CB_BTN_L1),
                bit(CB_BTN_R1),
                bit(CB_BTN_L3),
                bit(CB_BTN_R3),
                bit(CB_BTN_DPAD_UP),
                bit(CB_BTN_DPAD_DOWN),
                bit(CB_BTN_DPAD_LEFT),
                bit(CB_BTN_DPAD_RIGHT),
                bit(CB_BTN_OPTIONS)
            ]

            let rec = RecordedActionFrame(
                frameIndex: idx,
                timestampSec: Double(idx) / Double(self.targetFPS),
                monotonicNs: clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW),
                humanTakeover: humanTakeover,
                scene: scene,
                speedProxy: speedProxy,
                action: actionVec,
                buttonsBitmask: buttons
            )

            if let data = try? JSONEncoder().encode(rec), let fh = self.actionsFileHandle {
                fh.write(data)
                fh.write(Data([0x0A])) // newline
            }

            self.frameIndex += 1
            if humanTakeover { self.interventionCount += 1 }
            self.lastFrameRecordTime = now
            let updatedCount = self.frameIndex
            self.stateLock.withLock { self.atomicFrameCount = updatedCount }
        }
    }

    /// Finishes writing MP4 & JSONL and returns a `PendingTrainingRecording` ready for user naming & saving.
    public func stopRecording() async -> PendingTrainingRecording? {
        let state: (AVAssetWriter?, AVAssetWriterInput?, FileHandle?, URL?, String, Int, Int, String) = queue.sync {
            guard isRecordingFlag else {
                return (nil, nil, nil, nil, "", 0, 0, "driving")
            }
            isRecordingFlag = false
            stateLock.withLock { atomicIsRecording = false }
            let res = (assetWriter, videoInput, actionsFileHandle, stagingURL, recordingID, frameIndex, interventionCount, suggestedCategory)
            assetWriter = nil
            videoInput = nil
            pixelBufferAdaptor = nil
            actionsFileHandle = nil
            stagingURL = nil
            return res
        }

        guard let writer = state.0, let input = state.1, let stageDir = state.3 else {
            return nil
        }

        try? state.2?.close()
        input.markAsFinished()
        await withCheckedContinuation { cont in
            writer.finishWriting {
                cont.resume()
            }
        }

        guard state.5 > 0 else {
            try? FileManager.default.removeItem(at: stageDir)
            return nil
        }

        return PendingTrainingRecording(
            id: state.4,
            stagingURL: stageDir,
            frameCount: state.5,
            durationSeconds: Double(state.5) / Double(targetFPS),
            interventionFrames: state.6,
            suggestedCategory: state.7
        )
    }

    /// Commits a pending recording with the user's chosen title & category into `<baseDirectory>/<timestamp>_<title>/`.
    public static func commitRecording(
        pending: PendingTrainingRecording,
        title: String,
        category: String,
        into baseDirectory: URL
    ) throws -> TrainingEpisodeMeta {
        let fm = FileManager.default
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let finalTitle = cleanTitle.isEmpty ? "未命名訓練片段" : cleanTitle

        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        let stamp = df.string(from: Date())

        let safeSlug = finalTitle
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
            .replacingOccurrences(of: "\\", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        let folderName = "\(stamp)_\(safeSlug.prefix(40))"
        let destURL = baseDirectory.appendingPathComponent(folderName, isDirectory: true)

        if fm.fileExists(atPath: destURL.path) {
            try fm.removeItem(at: destURL)
        }
        try fm.moveItem(at: pending.stagingURL, to: destURL)

        let iso = ISO8601DateFormatter().string(from: Date())
        let meta = TrainingEpisodeMeta(
            id: pending.id,
            title: finalTitle,
            category: category,
            createdAtISO: iso,
            fps: 30,
            width: 256,
            height: 256,
            frameCount: pending.frameCount,
            durationSeconds: pending.durationSeconds,
            interventionFrames: pending.interventionFrames,
            actionNames: TrainingEpisodeMeta.standardActionNames,
            folderPath: destURL.path
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let metaData = try encoder.encode(meta)
        try metaData.write(to: destURL.appendingPathComponent("meta.json"))
        return meta
    }

    public static func discardRecording(_ pending: PendingTrainingRecording) {
        try? FileManager.default.removeItem(at: pending.stagingURL)
    }

    /// Scans `baseDirectory` for all saved training episodes sorted newest-first.
    public static func loadSavedEpisodes(from baseDirectory: URL) -> [TrainingEpisodeMeta] {
        let fm = FileManager.default
        try? fm.createDirectory(at: baseDirectory, withIntermediateDirectories: true)
        guard let entries = try? fm.contentsOfDirectory(at: baseDirectory, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else {
            return []
        }
        var results: [TrainingEpisodeMeta] = []
        let decoder = JSONDecoder()
        for url in entries {
            let metaURL = url.appendingPathComponent("meta.json")
            guard let data = try? Data(contentsOf: metaURL),
                  var meta = try? decoder.decode(TrainingEpisodeMeta.self, from: data) else {
                continue
            }
            meta.folderPath = url.path
            results.append(meta)
        }
        return results.sorted { $0.createdAtISO > $1.createdAtISO }
    }

    public static func renameEpisode(_ meta: TrainingEpisodeMeta, newTitle: String) throws -> TrainingEpisodeMeta {
        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return meta }
        var updated = meta
        updated.title = trimmed
        let metaURL = URL(fileURLWithPath: meta.folderPath).appendingPathComponent("meta.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(updated)
        try data.write(to: metaURL)
        return updated
    }

    public static func deleteEpisode(_ meta: TrainingEpisodeMeta) {
        try? FileManager.default.removeItem(atPath: meta.folderPath)
    }
}
