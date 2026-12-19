import AppKit
import CoreGraphics
import Foundation

public struct WebDecisionEvent: Codable, Equatable, Sendable {
    public let step: Int
    public let timestamp: String
    public let isLive: Bool
    public let observation: String
    public let reasoning: String
    public let keys: [String]
    public let duration: Double
    public let promptTokens: Int
    public let outputTokens: Int
    public let totalTokens: Int
    public let stepCostUSD: Double
    public let latencyMs: Int
}

public struct WebAppState: Codable, Equatable, Sendable {
    public let goal: String
    public let isRunning: Bool
    public let isLive: Bool
    public let model: String
    public let intervalSeconds: Double
    public let controlHz: Int
    public let activeKeys: [String]
    public let lastJev: JevDecisionMetadata?
    public let stream: StreamStatus
    public let stats: TokenStatsSnapshot
    public let availableKeys: [String]
    public let hasAPIKey: Bool
    public let lastError: String?
    public let recentDecisions: [WebDecisionEvent]
}

public final class WebAgentOrchestrator: @unchecked Sendable {
    public let keymap: Keymap
    public let streamCapturer: LiveStreamCapturer
    public let inputController: InputController
    public let tokenTracker = TokenTracker()

    private let apiKey: String?
    private let lock = NSLock()

    private var goal: String
    private var isRunning = false
    private var isLive: Bool
    private var model: String
    private var intervalSeconds: Double
    private var stepCounter = 0
    private var history: [StepRecord] = []
    private var recentDecisions: [WebDecisionEvent] = []
    private var lastJev: JevDecisionMetadata?
    private var lastError: String?

    // 30 Hz controller hold state: keyCode -> (keyName, releaseAt, isHardwarePressed, targetPID)
    private var activeHolds: [CGKeyCode: (name: String, until: Date, hardware: Bool, targetPID: pid_t?)] = [:]
    private var aiLoopTask: Task<Void, Never>?
    private var controlTickerTask: Task<Void, Never>?
    private var telemetryTask: Task<Void, Never>?
    private var eventSubscribers: [UUID: @Sendable (String) -> Void] = [:]

    private let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    public init(
        apiKey: String?,
        keymap: Keymap = .default,
        initialGoal: String = "玩 GTA6，探索城市並順利推進遊戲",
        model: String = "gemini-decision-2",
        isLive: Bool = false,
        intervalSeconds: Double = 0.6,
        targetFPS: Int = 30,
        inputController: InputController = InputController(),
        streamCapturer: LiveStreamCapturer? = nil
    ) {
        self.apiKey = apiKey
        self.keymap = keymap
        self.goal = initialGoal
        self.model = model
        self.isLive = isLive
        self.intervalSeconds = max(0.05, intervalSeconds)
        self.inputController = inputController
        self.streamCapturer = streamCapturer ?? LiveStreamCapturer(
            ownerKeyword: keymap.windowOwnerKeyword,
            targetFPS: targetFPS
        )
    }

    public func boot() async {
        await streamCapturer.start()
        startControlTicker30Hz()
        startTelemetryTicker()
    }

    public func shutdown() async {
        stopAgent()
        controlTickerTask?.cancel()
        telemetryTask?.cancel()
        releaseAllHeldKeys()
        await streamCapturer.stop()
    }

    public func snapshotState() -> WebAppState {
        let streamStatus = streamCapturer.status()
        let statsSnapshot = tokenTracker.snapshot()

        return lock.withLock {
            WebAppState(
                goal: goal,
                isRunning: isRunning,
                isLive: isLive,
                model: model,
                intervalSeconds: intervalSeconds,
                controlHz: 30,
                activeKeys: activeHolds.values.map(\.name).sorted(),
                lastJev: lastJev,
                stream: streamStatus,
                stats: statsSnapshot,
                availableKeys: keymap.availableKeyNames,
                hasAPIKey: apiKey != nil,
                lastError: lastError,
                recentDecisions: recentDecisions
            )
        }
    }

    public func updateConfig(
        goal newGoal: String? = nil,
        isLive newLive: Bool? = nil,
        model newModel: String? = nil,
        intervalSeconds newInterval: Double? = nil
    ) {
        lock.withLock {
            if let g = newGoal?.trimmingCharacters(in: .whitespacesAndNewlines), !g.isEmpty {
                self.goal = g
            }
            if let l = newLive {
                self.isLive = l
            }
            if let m = newModel?.trimmingCharacters(in: .whitespacesAndNewlines), !m.isEmpty {
                self.model = m
            }
            if let i = newInterval, i.isFinite {
                self.intervalSeconds = min(max(i, 0.05), 5.0)
            }
        }
        broadcastState()
    }

    public func startAgent(
        goal newGoal: String? = nil,
        isLive newLive: Bool? = nil,
        model newModel: String? = nil,
        intervalSeconds newInterval: Double? = nil
    ) {
        updateConfig(goal: newGoal, isLive: newLive, model: newModel, intervalSeconds: newInterval)

        let shouldStart = lock.withLock { () -> Bool in
            guard apiKey != nil else {
                lastError = "尚未設定 GEMINI_API_KEY，無法啟動 AI 決策迴圈。"
                return false
            }
            if isRunning { return false }
            isRunning = true
            lastError = nil
            return true
        }

        broadcastState()
        guard shouldStart else { return }

        aiLoopTask?.cancel()
        aiLoopTask = Task { [weak self] in
            await self?.runAILoop()
        }
    }

    public func stopAgent() {
        lock.withLock {
            isRunning = false
        }
        aiLoopTask?.cancel()
        aiLoopTask = nil
        releaseAllHeldKeys()
        broadcastState()
    }

    public func resetStats() {
        _ = tokenTracker.reset()
        lock.withLock {
            stepCounter = 0
            history.removeAll()
            recentDecisions.removeAll()
            lastError = nil
        }
        broadcastState()
    }

    public func manualPress(keys: [String], duration: Double) async throws -> SanitizedAction {
        let safetyGuard = SafetyGuard(isLive: true, inputController: inputController)
        let action = safetyGuard.sanitizeAction(keys: keys, duration: duration, keymap: keymap)
        guard !action.isWait else {
            throw InputError.noValidKeys(requested: keys)
        }
        let targetPID = streamCapturer.latestSnapshot()?.windowInfo.ownerPID
        try await applyKeyHold(action: action, targetPID: targetPID, dispatchHardware: true)
        return action
    }

    public func reconnectStream() async {
        await streamCapturer.start()
        broadcastState()
    }

    public func subscribeEvents(_ handler: @escaping @Sendable (String) -> Void) -> UUID {
        let id = UUID()
        lock.withLock {
            eventSubscribers[id] = handler
        }
        if let initialPayload = encodeSSEEvent(type: "state", payload: snapshotState()) {
            handler(initialPayload)
        }
        return id
    }

    public func unsubscribeEvents(_ id: UUID) {
        _ = lock.withLock {
            eventSubscribers.removeValue(forKey: id)
        }
    }

    // MARK: - 30 Hz Input Ticker

    private func startControlTicker30Hz() {
        controlTickerTask?.cancel()
        controlTickerTask = Task { [weak self] in
            while !Task.isCancelled {
                self?.tick30Hz()
                try? await Task.sleep(nanoseconds: 33_333_333) // 30 Hz
            }
        }
    }

    private func tick30Hz() {
        let now = Date()
        let expired: [(CGKeyCode, Bool, pid_t?)] = lock.withLock {
            var toRelease: [(CGKeyCode, Bool, pid_t?)] = []
            for (code, info) in activeHolds where now >= info.until {
                toRelease.append((code, info.hardware, info.targetPID))
            }
            for (code, _, _) in toRelease {
                activeHolds.removeValue(forKey: code)
            }
            return toRelease
        }

        if !expired.isEmpty {
            let poster = SystemKeyEventPoster()
            for (code, wasHardware, pid) in expired where wasHardware {
                let remaining = lock.withLock { Set(activeHolds.keys) }
                if !remaining.contains(code) {
                    try? poster.postKeyEvent(keyCode: code, keyDown: false, targetPID: pid)
                }
            }
            broadcastState()
        }
    }

    private func applyKeyHold(action: SanitizedAction, targetPID: pid_t?, dispatchHardware: Bool) async throws {
        guard !action.isWait else { return }
        let releaseAt = Date().addingTimeInterval(action.clampedDuration)

        if dispatchHardware {
            let poster = SystemKeyEventPoster()
            guard poster.hasAccessibilityPermission() else {
                throw InputError.accessibilityPermissionDenied
            }
            // macOS Qt/SDL (chiaki-ng) requires focus to process keyboard CGEvents.
            // Only activate when chiaki-ng is not already frontmost to avoid redundant switching.
            if let pid = targetPID,
               NSWorkspace.shared.frontmostApplication?.processIdentifier != pid {
                _ = inputController.focusWindow(pid: pid)
                try await Task.sleep(nanoseconds: 40_000_000)
            }
            for (idx, code) in action.keyCodes.enumerated() {
                let keyName = idx < action.validKeyNames.count ? action.validKeyNames[idx] : "\(code)"
                try poster.postKeyEvent(keyCode: code, keyDown: true, targetPID: targetPID)
                lock.withLock {
                    activeHolds[code] = (name: keyName, until: releaseAt, hardware: true, targetPID: targetPID)
                }
            }
        } else {
            // Visual-only 30 Hz DualSense controller feedback in DRY-RUN (zero CGEvent dispatched)
            for (idx, code) in action.keyCodes.enumerated() {
                let keyName = idx < action.validKeyNames.count ? action.validKeyNames[idx] : "\(code)"
                lock.withLock {
                    activeHolds[code] = (name: keyName, until: releaseAt, hardware: false, targetPID: nil)
                }
            }
        }
        broadcastState()
    }

    public func releaseAllHeldKeys() {
        let codes: [(CGKeyCode, pid_t?)] = lock.withLock {
            let keys = activeHolds.compactMap { $0.value.hardware ? ($0.key, $0.value.targetPID) : nil }
            activeHolds.removeAll()
            return keys
        }
        let poster = SystemKeyEventPoster()
        for (code, pid) in codes {
            try? poster.postKeyEvent(keyCode: code, keyDown: false, targetPID: pid)
        }
        inputController.releaseAllActiveKeys()
    }

    // MARK: - Telemetry & Reconnect Loop

    private func startTelemetryTicker() {
        telemetryTask?.cancel()
        telemetryTask = Task { [weak self] in
            var tick = 0
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 500_000_000)
                guard let self else { break }
                tick += 1
                if tick % 6 == 0 {
                    await self.streamCapturer.reconnectIfNeeded()
                }
                self.broadcastState()
            }
        }
    }

    // MARK: - Continuous AI Planning Loop

    private func runAILoop() async {
        while !Task.isCancelled {
            let (running, currentGoal, currentModel, currentLive, currentInterval, currentHistory) = lock.withLock {
                (isRunning, goal, model, isLive, intervalSeconds, history)
            }
            guard running, let apiKey else { break }

            guard let frame = streamCapturer.latestSnapshot() else {
                await streamCapturer.reconnectIfNeeded()
                lock.withLock {
                    lastError = streamCapturer.status().lastError ?? "等待 chiaki-ng 視窗串流畫面中..."
                }
                broadcastState()
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }

            do {
                let result: DecisionWithUsage
                var jevMeta: JevDecisionMetadata?

                if currentModel.lowercased().contains("decision") {
                    let fastClient = GeminiDecisionsClient(apiKey: apiKey, model: currentModel)
                    let (res, meta) = try await fastClient.decideFast(
                        jpegData: frame.jpeg,
                        goal: currentGoal,
                        availableKeys: keymap.availableKeyNames,
                        history: currentHistory
                    )
                    result = res
                    jevMeta = meta
                } else {
                    let client = GeminiClient(apiKey: apiKey, model: currentModel)
                    result = try await client.decideNextActionWithUsage(
                        jpegData: frame.jpeg,
                        goal: currentGoal,
                        availableKeys: keymap.availableKeyNames,
                        history: currentHistory
                    )
                }

                let safetyGuard = SafetyGuard(isLive: currentLive, inputController: inputController)
                let sanitized = safetyGuard.sanitizeAction(
                    keys: result.decision.keys,
                    duration: result.decision.duration,
                    keymap: keymap
                )

                if !sanitized.isWait {
                    try await applyKeyHold(
                        action: sanitized,
                        targetPID: frame.windowInfo.ownerPID,
                        dispatchHardware: currentLive
                    )
                }

                let pricing = ModelPricing.forModel(currentModel)
                let stepCost = pricing.costUSD(for: result.usage)
                _ = tokenTracker.record(usage: result.usage, model: currentModel, latencyMs: result.latencyMs)

                let event: WebDecisionEvent = lock.withLock {
                    stepCounter += 1
                    lastJev = jevMeta
                    let record = StepRecord(
                        step: stepCounter,
                        observation: result.decision.observation,
                        keys: sanitized.validKeyNames,
                        duration: sanitized.clampedDuration
                    )
                    history.append(record)
                    if history.count > 5 {
                        history.removeFirst(history.count - 5)
                    }

                    let ev = WebDecisionEvent(
                        step: stepCounter,
                        timestamp: timeFormatter.string(from: Date()),
                        isLive: currentLive,
                        observation: result.decision.observation,
                        reasoning: result.decision.reasoning,
                        keys: sanitized.validKeyNames,
                        duration: sanitized.clampedDuration,
                        promptTokens: result.usage.promptTokens,
                        outputTokens: result.usage.billableOutputTokens,
                        totalTokens: result.usage.totalTokens,
                        stepCostUSD: stepCost,
                        latencyMs: result.latencyMs
                    )
                    recentDecisions.insert(ev, at: 0)
                    if recentDecisions.count > 50 {
                        recentDecisions.removeLast(recentDecisions.count - 50)
                    }
                    lastError = nil
                    return ev
                }

                broadcast(type: "decision", payload: event)
                broadcastState()

                let sleepSec = max(currentInterval, sanitized.isWait ? 0.15 : min(sanitized.clampedDuration * 0.4, 0.25))
                try await Task.sleep(nanoseconds: UInt64((sleepSec * 1_000_000_000).rounded()))
            } catch is CancellationError {
                break
            } catch {
                lock.withLock {
                    lastError = error.localizedDescription
                }
                broadcastState()
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    // MARK: - SSE Broadcast

    private func broadcastState() {
        broadcast(type: "state", payload: snapshotState())
    }

    private func broadcast<T: Encodable>(type: String, payload: T) {
        guard let message = encodeSSEEvent(type: type, payload: payload) else { return }
        let subscribers = lock.withLock { Array(eventSubscribers.values) }
        for subscriber in subscribers {
            subscriber(message)
        }
    }

    private func encodeSSEEvent<T: Encodable>(type: String, payload: T) -> String? {
        guard let data = try? JSONEncoder().encode(payload),
              let json = String(data: data, encoding: .utf8) else {
            return nil
        }
        return "event: \(type)\ndata: \(json)\n\n"
    }
}
