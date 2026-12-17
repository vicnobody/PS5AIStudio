import AppKit
import Foundation

public struct CapturedFrame: Sendable {
    public let jpegData: Data
    public let windowInfo: WindowInfo

    public init(jpegData: Data, windowInfo: WindowInfo) {
        self.jpegData = jpegData
        self.windowInfo = windowInfo
    }
}

public protocol FrameProvider: Sendable {
    func captureFrame(ownerKeyword: String) async throws -> CapturedFrame
}

public struct LiveFrameProvider: FrameProvider {
    private let locator: any WindowLocating
    private let capturer: any FrameCapturing

    public init(
        locator: any WindowLocating = WindowLocator(),
        capturer: any FrameCapturing = FrameCapturer()
    ) {
        self.locator = locator
        self.capturer = capturer
    }

    public func captureFrame(ownerKeyword: String) async throws -> CapturedFrame {
        var located = try await locator.locateWindow(ownerKeyword: ownerKeyword, minimumWidth: 200)
        if !located.scWindow.isOnScreen {
            if let app = NSRunningApplication(processIdentifier: located.info.ownerPID) {
                _ = app.activate(options: [])
                try await Task.sleep(nanoseconds: 350_000_000)
                located = try await locator.locateWindow(ownerKeyword: ownerKeyword, minimumWidth: 200)
            }
        }
        let jpeg = try await capturer.captureJPEG(from: located)
        return CapturedFrame(jpegData: jpeg, windowInfo: located.info)
    }
}

public struct SavedStepArtifact: Codable, Equatable, Sendable {
    public let step: Int
    public let timestampISO8601: String
    public let isLive: Bool
    public let decision: GameDecision
    public let executedKeys: [String]
    public let unknownKeys: [String]
    public let clampedDuration: Double
}

public final class AgentLoop {
    public let goal: String
    public let maxSteps: Int
    public let intervalSeconds: Double
    public let historyLimit: Int
    public let keymap: Keymap
    public let saveFramesDir: String?

    private let frameProvider: any FrameProvider
    private let geminiClient: any GeminiDeciding
    private let safetyGuard: SafetyGuard
    private let logHandler: (String) -> Void

    public private(set) var history: [StepRecord] = []

    public init(
        goal: String,
        maxSteps: Int = 20,
        intervalSeconds: Double = 0.3,
        historyLimit: Int = 5,
        keymap: Keymap = .default,
        saveFramesDir: String? = nil,
        frameProvider: any FrameProvider = LiveFrameProvider(),
        geminiClient: any GeminiDeciding,
        safetyGuard: SafetyGuard,
        logHandler: @escaping (String) -> Void = { print($0) }
    ) {
        self.goal = goal
        self.maxSteps = max(1, maxSteps)
        self.intervalSeconds = max(0, intervalSeconds)
        self.historyLimit = max(1, historyLimit)
        self.keymap = keymap
        self.saveFramesDir = saveFramesDir
        self.frameProvider = frameProvider
        self.geminiClient = geminiClient
        self.safetyGuard = safetyGuard
        self.logHandler = logHandler
    }

    public func run() async throws {
        let modeTag = safetyGuard.isLive ? "LIVE（實際送出按鍵）" : "DRY-RUN（僅觀察，不送出按鍵）"
        logHandler("=== PS5GeminiAgent 啟動 ===")
        logHandler("模式：\(modeTag)")
        logHandler("目標：\(goal)")
        logHandler("最大步數：\(maxSteps) | 間隔：\(String(format: "%.2f", intervalSeconds))s | 目標視窗關鍵字：\(keymap.windowOwnerKeyword)")
        if let dir = saveFramesDir {
            try FileManager.default.createDirectory(
                at: URL(fileURLWithPath: dir),
                withIntermediateDirectories: true
            )
            logHandler("除錯存檔目錄：\(dir)")
        }

        let isoFormatter = ISO8601DateFormatter()

        for step in 1...maxSteps {
            try Task.checkCancellation()

            let frame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)
            let decision = try await geminiClient.decideNextAction(
                jpegData: frame.jpegData,
                goal: goal,
                availableKeys: keymap.availableKeyNames,
                history: history
            )

            let sanitized = try await safetyGuard.executeAction(
                keys: decision.keys,
                duration: decision.duration,
                keymap: keymap,
                targetPID: frame.windowInfo.ownerPID
            )

            let stepRecord = StepRecord(
                step: step,
                observation: decision.observation,
                keys: sanitized.validKeyNames,
                duration: sanitized.clampedDuration
            )
            appendHistory(stepRecord)

            let keysSummary = sanitized.validKeyNames.isEmpty
                ? "wait"
                : sanitized.validKeyNames.joined(separator: " + ")
            let prefix = safetyGuard.isLive ? "[LIVE]" : "[DRY-RUN]"
            logHandler("")
            logHandler("\(prefix) Step \(step)/\(maxSteps)")
            logHandler("  觀察：\(decision.observation)")
            logHandler("  推論：\(decision.reasoning)")
            logHandler("  動作：[\(keysSummary)] 持續 \(String(format: "%.2f", sanitized.clampedDuration))s\(sanitized.wasClamped ? "（已限幅）" : "")")
            if !sanitized.unknownKeyNames.isEmpty {
                logHandler("  ⚠️ 忽略未定義按鍵：\(sanitized.unknownKeyNames.joined(separator: ", "))")
            }

            if let dir = saveFramesDir {
                try saveStepArtifacts(
                    step: step,
                    dir: dir,
                    jpegData: frame.jpegData,
                    artifact: SavedStepArtifact(
                        step: step,
                        timestampISO8601: isoFormatter.string(from: Date()),
                        isLive: safetyGuard.isLive,
                        decision: decision,
                        executedKeys: sanitized.validKeyNames,
                        unknownKeys: sanitized.unknownKeyNames,
                        clampedDuration: sanitized.clampedDuration
                    )
                )
            }

            if step < maxSteps && intervalSeconds > 0 {
                let nanos = UInt64((intervalSeconds * 1_000_000_000).rounded())
                try await Task.sleep(nanoseconds: nanos)
            }
        }

        logHandler("\n=== 已完成 \(maxSteps) 步執行 ===")
    }

    private func appendHistory(_ record: StepRecord) {
        history.append(record)
        if history.count > historyLimit {
            history.removeFirst(history.count - historyLimit)
        }
    }

    private func saveStepArtifacts(
        step: Int,
        dir: String,
        jpegData: Data,
        artifact: SavedStepArtifact
    ) throws {
        let baseURL = URL(fileURLWithPath: dir)
        let prefix = String(format: "step_%03d", step)
        try jpegData.write(to: baseURL.appendingPathComponent("\(prefix).jpg"))

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonData = try encoder.encode(artifact)
        try jsonData.write(to: baseURL.appendingPathComponent("\(prefix).json"))
    }
}
