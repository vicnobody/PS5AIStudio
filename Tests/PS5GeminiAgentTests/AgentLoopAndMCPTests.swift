import CoreGraphics
import Foundation
import Testing
@testable import PS5GeminiAgent

private struct MockFrameProvider: FrameProvider {
    let jpegData: Data
    let windowInfo: WindowInfo

    func captureFrame(ownerKeyword: String) async throws -> CapturedFrame {
        CapturedFrame(jpegData: jpegData, windowInfo: windowInfo)
    }
}

private final class SequenceGeminiClient: GeminiDeciding, @unchecked Sendable {
    private let lock = NSLock()
    private var stepCounter = 0
    private(set) var receivedHistoryCounts: [Int] = []

    func decideNextAction(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) async throws -> GameDecision {
        let currentStep = lock.withLock { () -> Int in
            receivedHistoryCounts.append(history.count)
            stepCounter += 1
            return stepCounter
        }
        return GameDecision(
            observation: "畫面狀態 #\(currentStep)",
            reasoning: "執行步驟 #\(currentStep)",
            keys: currentStep % 2 == 0 ? ["move_forward", "cross"] : ["cross"],
            duration: 0.1
        )
    }
}

private final class RecordingPoster: KeyEventPosting, @unchecked Sendable {
    private let lock = NSLock()
    private(set) var eventCount = 0

    func hasAccessibilityPermission() -> Bool { true }
    func activateApplication(pid: pid_t) -> Bool { true }
    func postKeyEvent(keyCode: CGKeyCode, keyDown: Bool) throws {
        lock.withLock { eventCount += 1 }
    }
}

@Suite("AppConfig, AgentLoop & MCPServer Tests")
struct AgentLoopAndMCPTests {
    @Test("AppConfig defaults to dry-run unless --live is specified")
    func appConfigDefaultsToDryRun() throws {
        let dryConfig = try AppConfig.parse(
            arguments: ["PS5GeminiAgent", "--goal", "往前走"],
            environment: ["GEMINI_API_KEY": "abc"]
        )
        #expect(dryConfig.mode == .agentLoop)
        #expect(dryConfig.isLive == false)
        #expect(dryConfig.model == "gemini-3.5-flash-lite")
        #expect(dryConfig.maxSteps == 20)

        let liveConfig = try AppConfig.parse(
            arguments: ["PS5GeminiAgent", "--goal", "往前走", "--live", "--max-steps", "5"],
            environment: ["GEMINI_API_KEY": "abc"]
        )
        #expect(liveConfig.isLive == true)
        #expect(liveConfig.maxSteps == 5)
    }

    @Test("AgentLoop maintains rolling history capped at 5 and saves debug frames")
    func agentLoopRollingHistoryAndFrameSaving() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ps5-agent-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let sampleJPEG = Data([0xFF, 0xD8, 0x00, 0x01, 0xFF, 0xD9])
        let windowInfo = WindowInfo(
            windowID: 1,
            ownerPID: 999,
            ownerName: "chiaki-ng",
            title: "PS5",
            frame: CGRect(x: 0, y: 0, width: 1280, height: 720)
        )
        let poster = RecordingPoster()
        let controller = InputController(poster: poster)
        let safetyGuard = SafetyGuard(isLive: false, inputController: controller)
        let mockGemini = SequenceGeminiClient()

        let loop = AgentLoop(
            goal: "測試短期記憶",
            maxSteps: 7,
            intervalSeconds: 0.0,
            historyLimit: 5,
            keymap: .default,
            saveFramesDir: tempDir.path,
            frameProvider: MockFrameProvider(jpegData: sampleJPEG, windowInfo: windowInfo),
            geminiClient: mockGemini,
            safetyGuard: safetyGuard,
            logHandler: { _ in }
        )

        try await loop.run()

        // History sizes passed to Gemini across 7 steps: 0, 1, 2, 3, 4, 5, 5
        #expect(mockGemini.receivedHistoryCounts == [0, 1, 2, 3, 4, 5, 5])
        #expect(loop.history.count == 5)
        #expect(loop.history.first?.step == 3)
        #expect(loop.history.last?.step == 7)
        #expect(poster.eventCount == 0)

        let step7JPG = tempDir.appendingPathComponent("step_007.jpg")
        let step7JSON = tempDir.appendingPathComponent("step_007.json")
        #expect(FileManager.default.fileExists(atPath: step7JPG.path))
        #expect(FileManager.default.fileExists(atPath: step7JSON.path))
    }

    @Test("MCPServer handles initialize, tools/list, ps5_look, ps5_press, and ps5_play")
    func mcpServerHandlesTools() async throws {
        let sampleJPEG = Data([0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9])
        let windowInfo = WindowInfo(
            windowID: 1,
            ownerPID: 888,
            ownerName: "chiaki-ng",
            title: "PS5",
            frame: CGRect(x: 0, y: 0, width: 1280, height: 720)
        )
        let poster = RecordingPoster()
        let controller = InputController(poster: poster)
        let safetyGuard = SafetyGuard(isLive: false, inputController: controller)
        let server = MCPServer(
            keymap: .default,
            frameProvider: MockFrameProvider(jpegData: sampleJPEG, windowInfo: windowInfo),
            safetyGuard: safetyGuard
        )

        // 1. initialize
        let initRespStr = try #require(await server.handleMessageLine(#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#))
        let initResp = try #require(JSONSerialization.jsonObject(with: Data(initRespStr.utf8)) as? [String: Any])
        let initResult = try #require(initResp["result"] as? [String: Any])
        #expect(initResult["protocolVersion"] as? String == "2024-11-05")

        // 2. tools/list
        let listRespStr = try #require(await server.handleMessageLine(#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#))
        let listResp = try #require(JSONSerialization.jsonObject(with: Data(listRespStr.utf8)) as? [String: Any])
        let listResult = try #require(listResp["result"] as? [String: Any])
        let tools = try #require(listResult["tools"] as? [[String: Any]])
        let toolNames = Set(tools.compactMap { $0["name"] as? String })
        #expect(toolNames == Set(["ps5_look", "ps5_press", "ps5_play"]))

        // 3. ps5_look
        let lookRespStr = try #require(await server.handleMessageLine(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ps5_look","arguments":{}}}"#))
        let lookResp = try #require(JSONSerialization.jsonObject(with: Data(lookRespStr.utf8)) as? [String: Any])
        let lookResult = try #require(lookResp["result"] as? [String: Any])
        let lookContent = try #require(lookResult["content"] as? [[String: Any]])
        #expect(lookContent.last?["type"] as? String == "image")
        #expect(lookContent.last?["data"] as? String == sampleJPEG.base64EncodedString())

        // 4. ps5_press (dry-run => 0 CGEvent posted)
        let pressRespStr = try #require(await server.handleMessageLine(#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ps5_press","arguments":{"keys":["cross"],"duration":0.1}}}"#))
        #expect(pressRespStr.contains("DRY-RUN"))
        #expect(poster.eventCount == 0)

        // 5. ps5_play
        let playRespStr = try #require(await server.handleMessageLine(#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ps5_play","arguments":{"actions":[{"keys":["move_forward"],"duration":0.1,"delayAfter":0.0},{"keys":["cross"],"duration":0.1}]}}}"#))
        #expect(playRespStr.contains("已依序執行 2 個動作"))
        #expect(poster.eventCount == 0)
    }

    @Test("TokenTracker accurately accumulates tokens and calculates Gemini 3.5 Flash-Lite USD cost")
    func tokenTrackerCalculatesCostAccurately() {
        let tracker = TokenTracker()
        let snap1 = tracker.record(
            usage: TokenUsage(promptTokens: 1_000_000, outputTokens: 500_000, thoughtTokens: 500_000, totalTokens: 2_000_000),
            model: "gemini-3.5-flash-lite",
            latencyMs: 420
        )
        #expect(snap1.requests == 1)
        #expect(snap1.promptTokens == 1_000_000)
        #expect(snap1.totalTokens == 2_000_000)
        // $0.30 input + $2.50 output = $2.80
        #expect(abs(snap1.estimatedCostUSD - 2.80) < 1e-6)
        #expect(snap1.lastLatencyMs == 420)

        let resetSnap = tracker.reset()
        #expect(resetSnap.requests == 0)
        #expect(resetSnap.totalTokens == 0)
        #expect(resetSnap.estimatedCostUSD == 0.0)
    }

    @Test("AppConfig parses --web and --port cleanly")
    func appConfigParsesWebMode() throws {
        let webConfig = try AppConfig.parse(
            arguments: ["PS5GeminiAgent", "--web", "--port", "9000", "--goal", "玩 GTA6"],
            environment: ["GEMINI_API_KEY": "abc"]
        )
        #expect(webConfig.mode == .webStudio(port: 9000))
        #expect(webConfig.goal == "玩 GTA6")
        #expect(webConfig.isLive == false)
    }
}
