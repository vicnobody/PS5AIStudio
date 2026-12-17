import AppKit
import AVFoundation
import CLibChiaki
import CoreGraphics
import Foundation

public struct UnifiedDecisionLogItem: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: String
    public let source: String
    public let detail: String
    public let latencyMs: Int
}

/// Direct libchiaki session + Zero-Copy 60 FPS GPU display + 60 Hz DualSense controller
/// + Game Skill System + Dual-Brain AI (Jev System-1 + Approvable System-2 Strategist).
@MainActor
public final class NativePS5StudioModel: ObservableObject {
    @Published public var hostIP: String
    @Published public var consoleName: String
    @Published public var availableSkills: [GameSkill]
    @Published public var selectedSkillID: String
    @Published public var resolutionPreset: Int = 2 // 2=540p (default for fast local vision), 3=720p

    // 4-Tier Hierarchy:
    // Long-Term (User) > Short-Term (User) > Micro-Goal (Agent Thinking auto, never violates Short-Term) > Actions (Jev)
    @Published public var longTermGoal: String
    @Published public var shortTermGoal: String
    @Published public var microGoal: String = "觀察畫面並依短期目標準備下一步"
    @Published public var microThought: String = ""
    @Published public var chatDraft: String = ""
    @Published public var pendingProposal: AIProposal?
    @Published public var isRequestingAdvice: Bool = false

    @Published public var model: String = "gemini-macro-2.5-flash"
    @Published public var paceSeconds: Double = 0.033 // 30 FPS target (options: 50/30/20/10/4 FPS)
    @Published public var isConnected: Bool = false
    @Published public var isConnecting: Bool = false
    @Published public var isWakingPS5: Bool = false
    @Published public var isAIRunning: Bool = false
    @Published public var isLiveControl: Bool = true

    @Published public var streamFPS: Int = 0
    @Published public var aiActionFPS: Double = 0.0
    @Published public var videoResolution: String = "-"
    @Published public var activeKeys: Set<String> = []
    @Published public var leftStickX: Double = 0
    @Published public var leftStickY: Double = 0
    @Published public var rightStickX: Double = 0
    @Published public var rightStickY: Double = 0
    @Published public var lastJev: JevDecisionMetadata?
    @Published public var lastJevDebug: JevDebugSnapshot?
    @Published public var debugHistory: [JevDebugSnapshot] = []
    @Published public var localJevDebugHistory: [JevDebugSnapshot] = []
    @Published public var cloudDebugHistory: [JevDebugSnapshot] = []
    @Published public var isMetaAgentEnabled: Bool = true {
        didSet {
            if !isMetaAgentEnabled {
                metaAgentLoopTask?.cancel()
                metaAgentLoopTask = nil
                // Clear ALL Meta-Agent memory so pure local mode has zero stale Meta state!
                lastMetaDiagnosis = ""
                lastMetaHandling = ""
                metaAgentSpeedPolicy = "normal"
                metaMoveDirection = "forward"
                metaSceneAuthorityUntil = 0
                metaStopInteractUntil = 0
                currentAttentionROI = .auto
                activeDynamicQuestions = []
                cloudDebugHistory.removeAll()
                microThought = "🧠 Meta 已關閉（已清除 Meta 記憶，純本地運行）"
            } else if isAIRunning && apiKey != nil && metaAgentLoopTask == nil {
                activeDynamicQuestions = DynamicJevQuestion.defaultGTA6Pack
                metaAgentLoopTask = Task { [weak self] in
                    await self?.runGoogleMetaAgentLoop()
                }
            }
        }
    }
    @Published public var metaAgentIntervalSeconds: Double = 5.0
    @Published public var activeDynamicQuestions: [DynamicJevQuestion] = DynamicJevQuestion.defaultGTA6Pack
    @Published public var lastMetaDiagnosis: String = ""
    @Published public var lastMetaHandling: String = ""
    @Published public var metaAgentSpeedPolicy: String = "normal"
    @Published public var metaAgentCallCount: Int = 0
    @Published public var metaAgentLastLatencyMs: Int = 0
    @Published public var fastLoopSummary: String = "待命"
    @Published public var fastLoopLatencyMs: Int = 0
    @Published public var slowLoopSummary: String = "待命"
    @Published public var slowLoopLatencyMs: Int = 0
    @Published public var slowLoopFPS: Double = 0.0
    @Published public var slowLoopQuestionCount: Int = 0
    @Published public var slowLoopLastUpdated: String = "-"
    @Published public var lastANE: ANEPerceptionResult = .empty
    @Published public var lastDirectCV: DirectCVFrame = .empty
    @Published public var currentAttentionROI: AttentionROI = .auto
    @Published public var lastPromptDecision: String = ""
    @Published public var currentDecisionSource: String = "待命（未啟動 AI）"
    @Published public var drivingControlExplanation: String = "待命：啟動 AI 後會即時圖解「如何融合 3D 深度 + GPS + Meta 策略控制方向盤與油門」。"
    @Published public var lastAppliedR2: Int = 0
    @Published public var lastAppliedL2: Int = 0
    @Published public var activeQTEType: String = "none" // "none" | "mash_square" | "lockpick_r" | "lockpick_l" | "key_cloner"
    @Published public var qteStatusText: String = ""
    @Published public var localJevHealthStatus: String = "🟢 就緒"
    @Published public var localJevTurboMode: Bool = false
    @Published public var isRecoveringLocalJev: Bool = false
    @Published public var lanWebURL: String = ""
    @Published public var activeRoute: String = "local_general_cv" // "fast_driving_cv" | "local_general_cv" | "qte_reflex" | "escalate_cloud"
    @Published public var cloudEscalationCount: Int = 0
    public var isQTEActive: Bool { activeQTEType != "none" }

    // Training Mode: Physical DualSense Gamepad + 30 FPS Dataset Recorder
    @Published public var datasetsDirectoryPath: String = TrainingDatasetRecorder.defaultDatasetsPath
    @Published public var physicalControllerConnected: Bool = false
    @Published public var physicalControllerName: String = ""
    @Published public var isHumanTakingOver: Bool = false
    @Published public var isRecordingEpisode: Bool = false
    @Published public var recordingFrameCount: Int = 0
    @Published public var recordingDurationSeconds: Double = 0.0
    @Published public var autoRecordOnTakeover: Bool = true
    @Published public var pendingRecording: PendingTrainingRecording? = nil
    @Published public var pendingTitleDraft: String = ""
    @Published public var pendingCategoryDraft: String = "driving"
    @Published public var savedEpisodes: [TrainingEpisodeMeta] = []
    @Published public var trainingStatusMessage: String = ""
    @Published public var lastAppliedLX: Int = 0
    @Published public var lastAppliedLY: Int = 0
    @Published public var lastTxSummary: String = "R2=0 L2=0 L=(0,0) R=(0,0)"
    @Published public var unifiedTimeline: [UnifiedDecisionLogItem] = []
    @Published public var currentPixelDiff: Double = 0.0
    @Published public var stuckLowDiffSeconds: Double = 0.0
    @Published public var isWatchdogUnstuckActive: Bool = false
    @Published public var watchdogMessage: String = ""
    @Published public var stats: TokenStatsSnapshot
    @Published public var decisions: [WebDecisionEvent] = []
    @Published public var statusMessage: String = "準備連線 PS5..."
    @Published public var errorMessage: String?

    public let decoder = H264HardwareDecoder()
    public let anePerceptor = ANEPerceptor(loadDepthModelAsync: true)

    private let apiKey: String?
    private let credentials: ChiakiHostCredentials?
    private let tokenTracker = TokenTracker()

    private enum StickCrackingMode: Equatable {
        case none
        case sweepingCW
        case sweepingCCW
        case holdingCurrentAngle
    }

    private var bridgePtr: OpaquePointer?
    private var activeKeyExpirations: [String: Date] = [:]
    private var aiAnalogOutput: DrivingPhysicsGuard.AnalogControllerOutput?
    private var aiAnalogExpiresAt: Date = .distantPast
    private var watchdog = StuckWatchdog()
    private var minimapPID = MinimapHSVPIDController()
    private var watchdogOverride: UnstuckCommand?
    private var watchdogTickCounter: Int = 0
    private var previousWatchdogCGImage: CGImage?
    private var lastThrottleChoice: String = "none"
    private var lastSteerChoice: String = "straight"
    private var lastObstacleBlocked: Bool = false
    private var manualLeftStick: (x: Double, y: Double)? = nil
    private var manualRightStick: (x: Double, y: Double)? = nil
    private var leftCrackingMode: StickCrackingMode = .none
    private var rightCrackingMode: StickCrackingMode = .none
    private var leftRotateAngle: Double = 0
    private var rightRotateAngle: Double = 0
    private var controlLoopTask: Task<Void, Never>?
    private var aiLoopTask: Task<Void, Never>?
    private var visionLoopTask: Task<Void, Never>?
    private var aneLoopTask: Task<Void, Never>?
    private var metaAgentLoopTask: Task<Void, Never>?
    private var lastPromptEvalTime: TimeInterval = 0
    private var goalChangeDebounceTask: Task<Void, Never>?
    private var cachedVisionScene: String = "driving"
    private var cachedVisionSceneConfidence: Double = 0.0
    private var metaSceneAuthorityUntil: TimeInterval = 0
    private var metaMoveDirection: String = "forward"
    private var metaStopInteractUntil: TimeInterval = 0
    private var lastMenuAutoConfirmTime: TimeInterval = 0
    private var lastFocusPressTime: TimeInterval = 0
    private var lastLiveStreamDumpTime: TimeInterval = 0
    private var liveStreamFrameIndex: Int = 0
    private var lastControllerLogTime: TimeInterval = 0
    private var previousFastCVCGImage: CGImage?
    private var history: [StepRecord] = []
    private var previousFrameJPEG: Data?
    private var stepCounter: Int = 0
    private var lastTelemetryUpdate: TimeInterval = 0
    private var aiDecisionTimestamps: [TimeInterval] = []
    private var slowDecisionTimestamps: [TimeInterval] = []
    private var lastAutoAdviceTime: TimeInterval = 0
    private var qteHoldUntil: TimeInterval = 0
    private var qteTickCounter: Int = 0
    private var rightLockpickController = LockpickPrecisionController()
    private var leftLockpickController = LockpickPrecisionController()
    private var lanWebServer: NativeLANWebServer?
    private var lastCloudEscalationTime: TimeInterval = 0
    private var isCloudEscalating: Bool = false
    private var consecutiveLocalJevFailures: Int = 0
    private var consecutiveLocalJevFastSuccesses: Int = 0
    private let physicalGamepad = PhysicalGamepadManager()
    private let datasetRecorder = TrainingDatasetRecorder()
    private let actPolicyClient = ACTPolicyClient()
    private var lastHumanActiveTime: TimeInterval = 0
    private var recordingTriggeredByAutoTakeover: Bool = false
    private var actNeedsReset: Bool = true

    private static var didGlobalInit = false

    private let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    public var currentSkill: GameSkill {
        availableSkills.first(where: { $0.id == selectedSkillID }) ?? .gta6Fallback
    }

    public init(apiKey: String?, initialGoal: String? = nil) {
        self.apiKey = apiKey
        self.stats = tokenTracker.snapshot()

        let skills = GameSkill.loadAll()
        self.availableSkills = skills
        let firstSkill = skills.first ?? .gta6Fallback
        self.selectedSkillID = firstSkill.id
        self.longTermGoal = (initialGoal?.isEmpty == false) ? initialGoal! : firstSkill.defaultLongTermGoal
        self.shortTermGoal = firstSkill.defaultShortTermGoal

        let loaded = ChiakiHostCredentials.loadFromChiakiPlist()
        self.credentials = loaded
        self.hostIP = loaded?.hostIP ?? "192.168.1.100"
        self.consoleName = loaded?.nickname ?? "PS5"
        self.savedEpisodes = TrainingDatasetRecorder.loadSavedEpisodes(from: URL(fileURLWithPath: TrainingDatasetRecorder.defaultDatasetsPath))

        if loaded == nil {
            self.errorMessage = "找不到 chiaki-ng 配對資料（~/Library/Preferences/com.chiaki.Chiaki.plist），請先完成一次 chiaki-ng 配對。"
        }

        decoder.onTelemetry = { [weak self] fps, res in
            let now = Date().timeIntervalSinceReferenceDate
            Task { @MainActor [weak self] in
                guard let self else { return }
                // Throttle SwiftUI HUD updates to ~4 Hz so 60 FPS video never triggers SwiftUI layout churn!
                if now - self.lastTelemetryUpdate >= 0.25 || self.videoResolution != res {
                    self.lastTelemetryUpdate = now
                    self.streamFPS = fps
                    self.videoResolution = res
                }
            }
        }

        // Start embedded LAN Web Mirror Server on port 8765 for phones/tablets/browsers on the same Wi-Fi!
        let lanServer = NativeLANWebServer(port: 8765, model: self)
        lanServer.start()
        self.lanWebServer = lanServer
        self.lanWebURL = lanServer.lanURLString
    }

    public func selectSkill(_ skillID: String) {
        selectedSkillID = skillID
        let skill = currentSkill
        longTermGoal = skill.defaultLongTermGoal
        shortTermGoal = skill.defaultShortTermGoal
        pendingProposal = nil
        statusMessage = "已切換遊戲 Skill：\(skill.name)"
    }

    public func applyResolutionChange(_ newPreset: Int) {
        guard newPreset != resolutionPreset else { return }
        resolutionPreset = newPreset
        if isConnected || isConnecting {
            disconnect()
            connect()
        }
    }

    public func wakePS5AndConnect() {
        guard !isWakingPS5 else { return }
        guard let creds = credentials else {
            errorMessage = "缺少 PS5 配對金鑰，無法送出喚醒封包。"
            return
        }
        if !Self.didGlobalInit {
            Self.didGlobalInit = chiaki_bridge_global_init()
        }
        isWakingPS5 = true
        errorMessage = nil
        statusMessage = "⚡ 正在喚醒 \(creds.nickname) (\(hostIP))..."

        let ip = hostIP
        let regKey = creds.registKey
        let isPS5 = creds.isPS5

        Task { [weak self] in
            let ok: Bool = await Task.detached(priority: .userInitiated) {
                ip.withCString { h in
                    regKey.withCString { r in
                        chiaki_bridge_wakeup(h, r, isPS5)
                    }
                }
            }.value

            guard let self else { return }
            if ok {
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "chiaki_event",
                    summary: "Sent Wake-on-LAN packet to \(ip)"
                ))
                self.statusMessage = "⚡ 已送出喚醒封包！等待 PS5 開機（12 秒後自動連線）..."
                for sec in stride(from: 12, through: 1, by: -1) {
                    if self.isConnected { break }
                    self.statusMessage = "⚡ PS5 開機中... \(sec) 秒後自動連線"
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                }
                self.isWakingPS5 = false
                if !self.isConnected && !self.isConnecting {
                    self.connect()
                }
            } else {
                self.isWakingPS5 = false
                self.errorMessage = "送出 PS5 喚醒封包失敗，請確認區網連線與 PS5 待命模式設定。"
            }
        }
    }

    /// Unified Connect + Auto-Wake: sends a Wake-on-LAN packet silently first (harmless if already awake,
    /// wakes PS5 automatically if in Rest Mode) and connects / auto-retries if PS5 is still booting.
    public func connect(autoWake: Bool = true) {
        guard !isConnecting, !isConnected else { return }
        guard let creds = credentials else {
            errorMessage = "缺少 PS5 配對金鑰，請先在 chiaki-ng 配對一次。"
            return
        }

        if !Self.didGlobalInit {
            Self.didGlobalInit = chiaki_bridge_global_init()
        }

        if autoWake {
            let ip = hostIP
            let regKey = creds.registKey
            let isPS5 = creds.isPS5
            Task.detached(priority: .utility) {
                _ = ip.withCString { h in
                    regKey.withCString { r in
                        chiaki_bridge_wakeup(h, r, isPS5)
                    }
                }
            }
        }

        isConnecting = true
        errorMessage = nil
        let presetLabel = resolutionPreset == 2 ? "540p" : "720p"
        statusMessage = "⚡ 正在喚醒並直連 \(creds.nickname) (\(hostIP)) • \(presetLabel) 60 FPS..."
        decoder.reset()

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let videoCallback: ChiakiBridgeVideoCallback = { buf, size, user in
            guard let buf, let user else { return }
            let model = Unmanaged<NativePS5StudioModel>.fromOpaque(user).takeUnretainedValue()
            model.decoder.decodeAnnexB(pointer: buf, count: size)
        }
        let eventCallback: ChiakiBridgeEventCallback = { eventType, quitReason, msgPtr, user in
            guard let user else { return }
            let model = Unmanaged<NativePS5StudioModel>.fromOpaque(user).takeUnretainedValue()
            let msg = msgPtr.map { String(cString: $0) } ?? ""
            Task { @MainActor in
                model.handleChiakiEvent(type: eventType, reason: quitReason, message: msg)
            }
        }

        let created: OpaquePointer? = hostIP.withCString { hostC in
            creds.registKey.withCString { regC in
                creds.morningKey.withUnsafeBytes { morningRaw in
                    guard let morningPtr = morningRaw.bindMemory(to: UInt8.self).baseAddress else {
                        return nil
                    }
                    return chiaki_bridge_create(
                        hostC,
                        regC,
                        morningPtr,
                        creds.isPS5,
                        Int32(resolutionPreset), // 2=540p, 3=720p
                        60,                      // 60 FPS
                        videoCallback,
                        eventCallback,
                        selfPtr
                    )
                }
            }
        }

        guard let bridge = created else {
            isConnecting = false
            errorMessage = "初始化 libchiaki 連線失敗。"
            return
        }

        bridgePtr = bridge
        guard chiaki_bridge_start(bridge) else {
            chiaki_bridge_destroy(bridge)
            bridgePtr = nil
            isConnecting = false
            errorMessage = "啟動 libchiaki 串流失敗。"
            return
        }

        start60HzControllerLoop()
    }

    public func disconnect() {
        stopAI()
        controlLoopTask?.cancel()
        controlLoopTask = nil

        if let bridge = bridgePtr {
            let idle = ChiakiBridgeControllerState(
                buttons: 0, l2_state: 0, r2_state: 0,
                left_x: 0, left_y: 0, right_x: 0, right_y: 0
            )
            _ = chiaki_bridge_set_controller(bridge, idle)
            chiaki_bridge_stop(bridge)
            chiaki_bridge_destroy(bridge)
            bridgePtr = nil
        }

        isConnected = false
        isConnecting = false
        streamFPS = 0
        videoResolution = "-"
        activeKeys = []
        leftStickX = 0
        leftStickY = 0
        statusMessage = "已中斷連線"
    }

    public func pressManual(_ key: String, duration: Double = 0.16) {
        let releaseAt = Date().addingTimeInterval(SafetyGuard.clampDuration(duration))
        activeKeyExpirations[key] = releaseAt
        syncControllerPacket60Hz()
    }

    public func setManualLeftStick(x: Double, y: Double, active: Bool) {
        manualLeftStick = active ? (max(-1, min(1, x)), max(-1, min(1, y))) : nil
        syncControllerPacket60Hz()
    }

    public func setManualRightStick(x: Double, y: Double, active: Bool) {
        manualRightStick = active ? (max(-1, min(1, x)), max(-1, min(1, y))) : nil
        syncControllerPacket60Hz()
    }

    /// Called whenever the user edits the Long-Term or Short-Term Goal text fields.
    /// Debounces user typing by 0.65s, then immediately triggers Agent Thinking to update microGoal!
    public func notifyGoalEdited() {
        goalChangeDebounceTask?.cancel()
        goalChangeDebounceTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 650_000_000)
            guard !Task.isCancelled, let self else { return }
            self.triggerImmediateThinkingAfterGoalChange()
        }
    }

    private func triggerImmediateThinkingAfterGoalChange() {
        statusMessage = "目標已變更，AI 立即重新思考中..."
        if isConnected && apiKey != nil {
            requestAIAdvice()
        }
        if isAIRunning {
            // Restart AI loop immediately so it doesn't wait out the previous pace timer
            aiLoopTask?.cancel()
            aiLoopTask = Task { [weak self] in
                await self?.runAILoop()
            }
        }
    }

    // MARK: - Goal Chat Editing & Human-in-the-Loop Proposal Approval

    public func submitChatInstruction() {
        let trimmed = chatDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        chatDraft = ""

        if trimmed.hasPrefix("長期：") || trimmed.hasPrefix("長期:") {
            let value = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty {
                longTermGoal = value
                triggerImmediateThinkingAfterGoalChange()
            }
        } else if trimmed.hasPrefix("短期：") || trimmed.hasPrefix("短期:") {
            let value = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty {
                shortTermGoal = value
                triggerImmediateThinkingAfterGoalChange()
            }
        } else {
            shortTermGoal = trimmed
            triggerImmediateThinkingAfterGoalChange()
        }
    }

    public func approveProposal() {
        guard let proposal = pendingProposal else { return }
        if let newShort = proposal.proposedShortTermGoal, !newShort.isEmpty {
            shortTermGoal = newShort
        }
        if let newLong = proposal.proposedLongTermGoal, !newLong.isEmpty {
            longTermGoal = newLong
        }
        pendingProposal = nil
        statusMessage = "已核准 AI 目標提案"
        triggerImmediateThinkingAfterGoalChange()
    }

    public func dismissProposal() {
        pendingProposal = nil
        statusMessage = "已忽略提案，維持您的長期與短期目標"
    }

    public func requestAIAdvice() {
        guard !isRequestingAdvice else { return }
        guard let apiKey else {
            errorMessage = "找不到 GEMINI_API_KEY。"
            return
        }
        guard let cgImage = decoder.latestCGImage(),
              let jpegData = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.55) else {
            errorMessage = "尚未取得 PS5 串流畫面，請先確認已連線。"
            return
        }

        isRequestingAdvice = true
        let skill = currentSkill
        let lGoal = longTermGoal
        let sGoal = shortTermGoal
        let mGoal = microGoal
        let recent = history

        Task { [weak self] in
            guard let self else { return }
            defer { self.isRequestingAdvice = false }
            do {
                let advisor = StrategyAdvisorClient(apiKey: apiKey)
                let (proposal, usage, latency) = try await advisor.generateThinking(
                    jpegData: jpegData,
                    skill: skill,
                    longTermGoal: lGoal,
                    shortTermGoal: sGoal,
                    currentMicroGoal: mGoal,
                    recentHistory: recent
                )
                self.stats = self.tokenTracker.record(usage: usage, model: "gemini-3.5-flash-lite", latencyMs: latency)

                // Tier 3 (Micro-Goal): Auto-updated by Agent Thinking without approval, strictly obeying Short-Term Goal!
                self.microGoal = proposal.microGoal
                self.microThought = proposal.thought
                self.statusMessage = "超短期目標：\(proposal.microGoal)"

                // Tier 1 & 2 (Long-Term / Short-Term): ONLY ask user approval if AI proposes changing them
                if proposal.requiresUserApproval {
                    self.pendingProposal = proposal
                } else {
                    self.pendingProposal = nil
                }
                self.errorMessage = nil
            } catch {
                self.errorMessage = "Agent 思考失敗：\(error.localizedDescription)"
            }
        }
    }

    // MARK: - AI Start / Stop

    public func startAI() {
        guard !isAIRunning else { return }
        let isLocal = model.lowercased().hasPrefix("local-") || model.lowercased().contains("d1-omni")
        if !isLocal && apiKey == nil {
            errorMessage = "找不到 GEMINI_API_KEY（或可改選本地模型 local-d1-omni-600m）。"
            return
        }
        if !isConnected && !isConnecting {
            connect()
        }
        isAIRunning = true
        errorMessage = nil

        aiLoopTask?.cancel()
        visionLoopTask?.cancel()
        aneLoopTask?.cancel()
        metaAgentLoopTask?.cancel()
        aiLoopTask = Task { [weak self] in
            await self?.runAILoop()
        }
        aneLoopTask = Task { [weak self] in
            await self?.runANEPerceptionLoop()
        }
        let isMacroMode = (model == "gemini-macro-2.5-flash")
        if isLocal {
            visionLoopTask = Task { [weak self] in
                guard let self else { return }
                _ = await self.ensureLocalJevOnline(forceRestart: false)
                await self.runBackgroundVisionLoop()
            }
        }
        if !isMacroMode && isMetaAgentEnabled && apiKey != nil {
            metaAgentLoopTask = Task { [weak self] in
                await self?.runGoogleMetaAgentLoop()
            }
        }
    }

    public func stopAI() {
        isAIRunning = false
        aiLoopTask?.cancel()
        aiLoopTask = nil
        visionLoopTask?.cancel()
        visionLoopTask = nil
        aneLoopTask?.cancel()
        aneLoopTask = nil
        metaAgentLoopTask?.cancel()
        metaAgentLoopTask = nil
        activeKeyExpirations.removeAll()
        aiAnalogOutput = nil
        aiAnalogExpiresAt = .distantPast
        watchdog.reset()
        minimapPID.reset()
        watchdogOverride = nil
        isWatchdogUnstuckActive = false
        watchdogMessage = ""
        stuckLowDiffSeconds = 0
        lastThrottleChoice = "none"
        lastSteerChoice = "straight"
        lastObstacleBlocked = false
        leftCrackingMode = .none
        rightCrackingMode = .none
        syncControllerPacket60Hz()
    }

    public func exportJevDebugToTmp() -> String? {
        guard let dbg = lastJevDebug else { return nil }
        let jsonPath = "/tmp/jev_debug_latest.json"
        let jpgPath = "/tmp/jev_debug_latest.jpg"
        let bundle = """
        === JEV DEBUG SNAPSHOT (\(dbg.timestamp)) ===
        ENDPOINT: POST \(dbg.endpoint)
        MODEL: \(dbg.model) | LATENCY: \(dbg.latencyMs)ms

        --- INPUT PROMPT & TELEMETRY ---
        \(dbg.inputPromptText)

        --- INPUT QUESTIONS JSON ---
        \(dbg.inputQuestionsJSON)

        --- RAW API OUTPUT JSON ---
        \(dbg.rawResponseJSON)
        """
        try? bundle.write(toFile: jsonPath, atomically: true, encoding: .utf8)
        try? dbg.inputImageJPEG.write(to: URL(fileURLWithPath: jpgPath))
        statusMessage = "已匯出 Jev Debug 到 /tmp/jev_debug_latest.json 與 .jpg"
        return jsonPath
    }

    public func appendTimeline(source: String, detail: String, latencyMs: Int = 0) {
        let item = UnifiedDecisionLogItem(
            timestamp: timeFormatter.string(from: Date()),
            source: source,
            detail: detail,
            latencyMs: latencyMs
        )
        unifiedTimeline.insert(item, at: 0)
        if unifiedTimeline.count > 80 {
            unifiedTimeline.removeLast()
        }
    }

    public func recordDebugSnapshot(_ snapshot: JevDebugSnapshot) {
        lastJevDebug = snapshot
        debugHistory.insert(snapshot, at: 0)
        if debugHistory.count > 40 { debugHistory.removeLast() }
        if snapshot.isLocal {
            localJevDebugHistory.insert(snapshot, at: 0)
            if localJevDebugHistory.count > 40 { localJevDebugHistory.removeLast() }
        } else {
            cloudDebugHistory.insert(snapshot, at: 0)
            if cloudDebugHistory.count > 40 { cloudDebugHistory.removeLast() }
        }
    }

    public func resetStats() {
        stats = tokenTracker.reset()
        decisions.removeAll()
        debugHistory.removeAll()
        localJevDebugHistory.removeAll()
        cloudDebugHistory.removeAll()
        unifiedTimeline.removeAll()
        lastJevDebug = nil
        aiDecisionTimestamps.removeAll()
        aiActionFPS = 0.0
        history.removeAll()
        stepCounter = 0
        lastJev = nil
    }

    // MARK: - Chiaki Events

    private func handleChiakiEvent(type: Int32, reason: Int32, message: String) {
        TelemetryDatabase.shared.log(TelemetryLogEntry(
            source: "chiaki_event",
            summary: "type=\(type) reason=\(reason) msg=\(message)"
        ))
        if type == Int32(CB_EVENT_CONNECTED) {
            isConnecting = false
            isConnected = true
            errorMessage = nil
            statusMessage = "已直連 \(consoleName) (\(hostIP)) • 60 Hz DualSense 就緒"
        } else if type == Int32(CB_EVENT_QUIT) {
            isConnecting = false
            isConnected = false
            stopAI()
            if reason == 4 {
                errorMessage = "PS5 正在被另一個 Remote Play 連線中！請先關閉原本的 chiaki-ng 後按「連線 PS5」。"
            } else if !message.isEmpty && message != "Stopped" {
                errorMessage = "PS5 連線結束：\(message)"
            }
            statusMessage = "連線已中斷（\(message)）"
        }
    }

    // MARK: - 60 Hz Direct DualSense Packet Loop

    private func start60HzControllerLoop() {
        controlLoopTask?.cancel()
        controlLoopTask = Task { [weak self] in
            while !Task.isCancelled {
                self?.tickWatchdogIfNeeded()
                self?.syncControllerPacket60Hz()
                try? await Task.sleep(nanoseconds: 16_666_667) // 60 Hz
            }
        }
    }

    /// Runs at 5 Hz (every 12 frames = 200ms) inside the 60 Hz loop to detect stuck vehicles/characters
    /// immediately — even if Gemini API is mid-request!
    private func tickWatchdogIfNeeded() {
        watchdogTickCounter += 1
        guard watchdogTickCounter % 12 == 0 else { return } // 5 Hz (0.20s)
        guard isAIRunning && isLiveControl else {
            if isWatchdogUnstuckActive {
                watchdog.reset()
                watchdogOverride = nil
                isWatchdogUnstuckActive = false
                watchdogMessage = ""
            }
            return
        }
        guard let currentImg = decoder.latestCGImage() else { return }
        defer { previousWatchdogCGImage = currentImg }

        let diff: Double
        if let prevImg = previousWatchdogCGImage {
            diff = VisionPreprocessor.computePixelDiff(previous: prevImg, current: currentImg)
        } else {
            diff = 0.1
        }

        let isCommandingMovement =
            lastThrottleChoice == "full_gas"
            || lastThrottleChoice == "cruise_half"
            || (aiAnalogOutput?.r2State ?? 0) > 0
            || abs(aiAnalogOutput?.leftY ?? 0) > 5000

        // Do not trigger driving watchdog during lockpicking minigames
        let inCracking = leftCrackingMode != .none || rightCrackingMode != .none
        let cmd = inCracking
            ? nil
            : watchdog.update(
                dt: 0.20,
                pixelDiff: diff,
                isCommandingMovement: isCommandingMovement,
                obstacleBlocked: lastObstacleBlocked
            )

        currentPixelDiff = diff
        stuckLowDiffSeconds = watchdog.lowDiffSeconds
        watchdogOverride = cmd
        let wasWatchdog = isWatchdogUnstuckActive
        isWatchdogUnstuckActive = (cmd != nil)
        watchdogMessage = cmd?.reason ?? ""
        if let cmd, !wasWatchdog {
            currentDecisionSource = "🚨 Watchdog 強制脫困接管（\(cmd.reason)）"
            appendTimeline(source: "🚨 Watchdog", detail: cmd.reason)
            TelemetryDatabase.shared.log(TelemetryLogEntry(
                source: "watchdog",
                step: stepCounter,
                scene: cachedVisionScene,
                r2: Int(cmd.r2State),
                l2: Int(cmd.l2State),
                leftX: Int(cmd.leftX),
                leftY: Int(cmd.leftY),
                pixelDiff: diff,
                stuckSeconds: watchdog.lowDiffSeconds,
                watchdogActive: true,
                summary: cmd.reason
            ))
        }
    }

    private func syncControllerPacket60Hz() {
        let now = Date()
        activeKeyExpirations = activeKeyExpirations.filter { $0.value > now }
        var currentKeys = Set(activeKeyExpirations.keys)

        // Strict Pulse Timeout: if AI analog command expired (API lag or pulse end), release throttle/sticks to 0!
        let activeAnalog: DrivingPhysicsGuard.AnalogControllerOutput? = (now < aiAnalogExpiresAt) ? aiAnalogOutput : nil

        var buttons: UInt32 = 0
        var lx: Int16 = 0
        var ly: Int16 = 0
        var rx: Int16 = 0
        var ry: Int16 = 0
        var l2: UInt8 = 0
        var r2: UInt8 = 0

        if currentKeys.contains("cross") { buttons |= UInt32(CB_BTN_CROSS) }
        if currentKeys.contains("circle") { buttons |= UInt32(CB_BTN_CIRCLE) }
        if currentKeys.contains("square") { buttons |= UInt32(CB_BTN_SQUARE) }
        if currentKeys.contains("triangle") { buttons |= UInt32(CB_BTN_TRIANGLE) }
        if currentKeys.contains("l1") { buttons |= UInt32(CB_BTN_L1) }
        if currentKeys.contains("r1") { buttons |= UInt32(CB_BTN_R1) }
        if currentKeys.contains("l2") { l2 = 255 }
        if currentKeys.contains("r2") { r2 = 255 }
        if currentKeys.contains("l3") { buttons |= UInt32(CB_BTN_L3) }
        if currentKeys.contains("r3") { buttons |= UInt32(CB_BTN_R3) }
        if currentKeys.contains("focus") {
            buttons |= UInt32(CB_BTN_L3)
            buttons |= UInt32(CB_BTN_R3)
            currentKeys.insert("l3")
            currentKeys.insert("r3")
        }
        if currentKeys.contains("options") { buttons |= UInt32(CB_BTN_OPTIONS) }
        if currentKeys.contains("touchpad") { buttons |= UInt32(CB_BTN_TOUCHPAD) }
        if currentKeys.contains("ps") { buttons |= UInt32(CB_BTN_PS) }

        // Apply active AI analog triggers (unless manual key overrides)
        if let analog = activeAnalog {
            if r2 == 0 { r2 = analog.r2State }
            if l2 == 0 { l2 = analog.l2State }
        }

        // Watchdog Unstuck Override takes priority over AI throttle/steering!
        if let override = watchdogOverride {
            if cachedVisionScene == "on_foot" || cachedVisionScene == "combat" {
                // On-foot unstuck: step back + strafe + pan camera (NO L2 aim!)
                r2 = 0
                l2 = 0
                lx = override.leftX
                ly = 24000
                rx = override.leftX < 0 ? -22000 : 22000
            } else {
                r2 = override.r2State
                l2 = override.l2State
                lx = override.leftX
                ly = override.leftY
                currentKeys.insert("l2")
                currentKeys.remove("r2")
            }
        } else {
            // Left Stick: manual drag-hold > persistent cracking sweep/freeze > AI analog > cardinal directions
            if let manualL = manualLeftStick {
                lx = Int16((manualL.x * 32000).rounded())
                ly = Int16((manualL.y * 32000).rounded())
            } else if leftCrackingMode == .sweepingCW || currentKeys.contains("l_rotate_cw") {
                leftRotateAngle += 0.045 // Smooth ~0.43 rev/sec full 360° circle at 60 Hz for lockpicking!
                if leftRotateAngle > .pi * 2 { leftRotateAngle -= .pi * 2 }
                lx = Int16((cos(leftRotateAngle) * 30500).rounded())
                ly = Int16((sin(leftRotateAngle) * 30500).rounded())
            } else if leftCrackingMode == .sweepingCCW || currentKeys.contains("l_rotate_ccw") {
                leftRotateAngle -= 0.045
                if leftRotateAngle < 0 { leftRotateAngle += .pi * 2 }
                lx = Int16((cos(leftRotateAngle) * 30500).rounded())
                ly = Int16((sin(leftRotateAngle) * 30500).rounded())
            } else if leftCrackingMode == .holdingCurrentAngle || currentKeys.contains("l_hold_here") {
                // Freeze & continuously push stick outward at the exact red sweet-spot angle!
                lx = Int16((cos(leftRotateAngle) * 30500).rounded())
                ly = Int16((sin(leftRotateAngle) * 30500).rounded())
            } else if let analog = activeAnalog, (analog.leftX != 0 || analog.leftY != 0) {
                lx = analog.leftX
                ly = analog.leftY
            } else {
                if currentKeys.contains("move_forward") {
                    buttons |= UInt32(CB_BTN_DPAD_UP)
                    ly = -30000
                }
                if currentKeys.contains("move_back") {
                    buttons |= UInt32(CB_BTN_DPAD_DOWN)
                    ly = 30000
                }
                if currentKeys.contains("move_left") {
                    buttons |= UInt32(CB_BTN_DPAD_LEFT)
                    lx = -30000
                }
                if currentKeys.contains("move_right") {
                    buttons |= UInt32(CB_BTN_DPAD_RIGHT)
                    lx = 30000
                }
            }
        }

        // Right Stick: manual drag-hold > persistent cracking sweep/freeze > AI analog > cardinal directions
        if let manualR = manualRightStick {
            rx = Int16((manualR.x * 32000).rounded())
            ry = Int16((manualR.y * 32000).rounded())
        } else if rightCrackingMode == .sweepingCW || currentKeys.contains("r_rotate_cw") {
            rightRotateAngle += 0.045 // Smooth ~0.43 rev/sec full 360° circle at 60 Hz for car-door & safe unlocking!
            if rightRotateAngle > .pi * 2 { rightRotateAngle -= .pi * 2 }
            rx = Int16((cos(rightRotateAngle) * 30500).rounded())
            ry = Int16((sin(rightRotateAngle) * 30500).rounded())
        } else if rightCrackingMode == .sweepingCCW || currentKeys.contains("r_rotate_ccw") {
            rightRotateAngle -= 0.045
            if rightRotateAngle < 0 { rightRotateAngle += .pi * 2 }
            rx = Int16((cos(rightRotateAngle) * 30500).rounded())
            ry = Int16((sin(rightRotateAngle) * 30500).rounded())
        } else if rightCrackingMode == .holdingCurrentAngle || currentKeys.contains("r_hold_here") {
            rx = Int16((cos(rightRotateAngle) * 30500).rounded())
            ry = Int16((sin(rightRotateAngle) * 30500).rounded())
        } else if let analog = activeAnalog, (analog.rightX != 0 || analog.rightY != 0) {
            rx = analog.rightX
            ry = analog.rightY
        } else {
            if currentKeys.contains("r_up") { ry = -28000 }
            if currentKeys.contains("r_down") { ry = 28000 }
            if currentKeys.contains("r_left") { rx = -28000 }
            if currentKeys.contains("r_right") { rx = 28000 }
        }

        // --- LAYER 0: 60 Hz Ultra-Fast QTE / Minigame Reflex Interrupt (<16ms reaction!) ---
        // Preempts driving/walking, Watchdog, DepthAnythingV2, and YOLO11n whenever a QTE appears:
        // - Carjacking / grappling mash □ Square (15 Hz rapid tap)
        // - Slim Jim / Safe Dial L/R 360° sweep + 16ms red-glow instant freeze
        // - Key Cloner signal alignment
        if isAIRunning && isLiveControl {
            let nowTs = now.timeIntervalSinceReferenceDate
            let cv = decoder.latestDirectCV()
            let ocrQTE = lastANE.qteType
            let prevQTE = activeQTEType

            if ocrQTE == "mash_square" || (cachedVisionScene != "menu_or_cutscene" && cv.squarePinkRatio >= 0.022) {
                activeQTEType = "mash_square"
                qteHoldUntil = nowTs + 0.65
                qteStatusText = "⚡ 搶車/拉扯 QTE：15Hz 狂按 □ 方塊（Depth/YOLO 已暫停）"
            } else if ocrQTE == "lockpick_l" {
                if activeQTEType != "lockpick_l" { leftLockpickController.reset(startingAngle: leftRotateAngle) }
                activeQTEType = "lockpick_l"
                qteHoldUntil = nowTs + 0.85
            } else if ocrQTE == "lockpick_r" || cachedVisionScene == "cracking_minigame" || (cachedVisionScene != "menu_or_cutscene" && cv.redGlowRatio >= 0.014) {
                if activeQTEType != "lockpick_r" { rightLockpickController.reset(startingAngle: rightRotateAngle) }
                activeQTEType = "lockpick_r"
                qteHoldUntil = nowTs + 0.85
            } else if ocrQTE == "key_cloner" {
                activeQTEType = "key_cloner"
                qteHoldUntil = nowTs + 0.70
                qteStatusText = "📡 遙控器複製 QTE：專注對齊訊號（Depth/YOLO 已暫停）"
            } else if nowTs > qteHoldUntil {
                if activeQTEType != "none" {
                    activeQTEType = "none"
                    qteStatusText = ""
                    appendTimeline(source: "⚡ Layer 0 QTE", detail: "QTE 結束，恢復 DepthAnything / YOLO 與快迴圈")
                }
            }

            if activeQTEType != "none" && prevQTE != activeQTEType {
                currentDecisionSource = qteStatusText
                appendTimeline(source: "⚡ Layer 0 QTE", detail: qteStatusText)
            }

            if activeQTEType != "none" {
                // Preempt ALL driving/walking/cancel inputs so 100% bandwidth serves the QTE!
                r2 = 0; l2 = 0; lx = 0; ly = 0; rx = 0; ry = 0
                buttons &= ~(UInt32(CB_BTN_TRIANGLE) | UInt32(CB_BTN_CIRCLE))
                currentKeys.remove("r2"); currentKeys.remove("l2")
                currentKeys.remove("triangle"); currentKeys.remove("circle")

                switch activeQTEType {
                case "mash_square":
                    qteTickCounter += 1
                    if (qteTickCounter / 2) % 2 == 0 {
                        buttons |= UInt32(CB_BTN_SQUARE)
                        currentKeys.insert("square")
                    } else {
                        buttons &= ~UInt32(CB_BTN_SQUARE)
                        currentKeys.remove("square")
                    }
                case "lockpick_r":
                    let out = rightLockpickController.step(redGlow: cv.redGlowRatio)
                    rx = out.x
                    ry = out.y
                    rightRotateAngle = rightLockpickController.angle
                    rightCrackingMode = (out.phase == .lockedHold) ? .holdingCurrentAngle : .sweepingCW
                    let phaseZh: String
                    switch out.phase {
                    case .search: phaseZh = "慢速360°精細掃描"
                    case .fineApproach: phaseZh = "🟡 偵測微紅！4倍減速微調逼近"
                    case .backtrackToPeak: phaseZh = "↩️ 過頭微幅回撥對準最紅點"
                    case .lockedHold: phaseZh = "🔴 鎖定最紅甜區！死按不動"
                    }
                    qteStatusText = "🔓 R勾鎖 [\(out.angleDeg)°] \(phaseZh) (紅光=\(String(format: "%.1f%%", cv.redGlowRatio * 100)))"
                case "lockpick_l":
                    let out = leftLockpickController.step(redGlow: cv.redGlowRatio)
                    lx = out.x
                    ly = out.y
                    leftRotateAngle = leftLockpickController.angle
                    leftCrackingMode = (out.phase == .lockedHold) ? .holdingCurrentAngle : .sweepingCW
                    let phaseZh: String
                    switch out.phase {
                    case .search: phaseZh = "慢速360°精細掃描"
                    case .fineApproach: phaseZh = "🟡 偵測微紅！4倍減速微調逼近"
                    case .backtrackToPeak: phaseZh = "↩️ 過頭微幅回撥對準最紅點"
                    case .lockedHold: phaseZh = "🔴 鎖定最紅甜區！死按不動"
                    }
                    qteStatusText = "🔓 L開鎖 [\(out.angleDeg)°] \(phaseZh) (紅光=\(String(format: "%.1f%%", cv.redGlowRatio * 100)))"
                case "key_cloner":
                    rightRotateAngle += 0.030
                    if rightRotateAngle > .pi * 2 { rightRotateAngle -= .pi * 2 }
                    rx = Int16((cos(rightRotateAngle) * 28000).rounded())
                    ry = Int16((sin(rightRotateAngle) * 28000).rounded())
                default:
                    break
                }
            }
        }

        // --- HIGHEST PRIORITY: Physical DualSense Controller Passthrough & Human Takeover ---
        let nowTs = now.timeIntervalSinceReferenceDate
        let pad = physicalGamepad.poll()
        if physicalControllerConnected != pad.connected || physicalControllerName != pad.controllerName {
            physicalControllerConnected = pad.connected
            physicalControllerName = pad.controllerName
        }
        if pad.shareJustPressed {
            if isRecordingEpisode {
                stopTrainingRecording()
            } else if pendingRecording == nil {
                startTrainingRecording(autoTriggered: false)
            }
        }
        if pad.connected && pad.isActive {
            lastHumanActiveTime = nowTs
            if !isHumanTakingOver {
                isHumanTakingOver = true
                currentDecisionSource = "🎮 實體手把接管（\(pad.controllerName)）"
            }
            // Direct 60Hz passthrough to PS5 — human ALWAYS wins over AI & QTE!
            buttons = pad.buttons
            l2 = pad.l2State
            r2 = pad.r2State
            lx = pad.leftX
            ly = pad.leftY
            rx = pad.rightX
            ry = pad.rightY
            currentKeys = pad.activeKeyNames

            if autoRecordOnTakeover && !isRecordingEpisode && pendingRecording == nil && isConnected {
                startTrainingRecording(autoTriggered: true)
            }
        } else if isHumanTakingOver && (nowTs - lastHumanActiveTime > 0.65) {
            isHumanTakingOver = false
            actNeedsReset = true // Reset ACT action chunk queue after human takeover release!
        }

        // Feed zero-copy 50 FPS CVPixelBuffer + full 19-dim DualSense action into TrainingDatasetRecorder!
        if isRecordingEpisode {
            if let pb = decoder.latestPixelBuffer() {
                datasetRecorder.appendIfDue(
                    pixelBuffer: pb,
                    buttons: buttons,
                    l2: l2,
                    r2: r2,
                    lx: lx,
                    ly: ly,
                    rx: rx,
                    ry: ry,
                    humanTakeover: isHumanTakingOver,
                    scene: cachedVisionScene,
                    speedProxy: currentPixelDiff
                )
                let cnt = datasetRecorder.currentFrameCount
                // Throttle SwiftUI @Published counter updates to ~10 Hz so UI never lags during 50 FPS recording!
                if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                    recordingFrameCount = cnt
                    recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
                }
            }
            // In auto-takeover DAgger mode, auto-stop & prompt for title 2.5s after releasing controller!
            if recordingTriggeredByAutoTakeover && !isHumanTakingOver && (nowTs - lastHumanActiveTime > 2.5) && recordingFrameCount >= 15 {
                stopTrainingRecording()
            }
        }

        // Light up HUD indicators when analog triggers are pressed
        if r2 > 0 { currentKeys.insert("r2") }
        if l2 > 0 { currentKeys.insert("l2") }

        if let bridge = bridgePtr, isConnected {
            let state = ChiakiBridgeControllerState(
                buttons: buttons,
                l2_state: l2,
                r2_state: r2,
                left_x: lx,
                left_y: ly,
                right_x: rx,
                right_y: ry
            )
            _ = chiaki_bridge_set_controller(bridge, state)

            let nowTs = now.timeIntervalSinceReferenceDate
            if isAIRunning && (nowTs - lastControllerLogTime >= 0.50) {
                lastControllerLogTime = nowTs
                let txText = "R2=\(r2) L2=\(l2) L=(\(lx),\(ly)) R=(\(rx),\(ry)) btn=\(Array(currentKeys).sorted().joined(separator: "+"))"
                lastTxSummary = txText
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "controller_tx",
                    step: stepCounter,
                    model: model,
                    scene: cachedVisionScene,
                    r2: Int(r2),
                    l2: Int(l2),
                    leftX: Int(lx),
                    leftY: Int(ly),
                    rightX: Int(rx),
                    rightY: Int(ry),
                    buttons: Array(currentKeys).sorted().joined(separator: ","),
                    pixelDiff: currentPixelDiff,
                    stuckSeconds: stuckLowDiffSeconds,
                    watchdogActive: isWatchdogUnstuckActive,
                    speedPolicy: metaAgentSpeedPolicy,
                    summary: "TX r2=\(r2) l2=\(l2) L=(\(lx),\(ly)) R=(\(rx),\(ry)) btn=\(Array(currentKeys).sorted().joined(separator: "+"))"
                ))
            }
        }

        let normLX = Double(lx) / 32767.0
        let normLY = Double(ly) / 32767.0
        let normRX = Double(rx) / 32767.0
        let normRY = Double(ry) / 32767.0

        if activeKeys != currentKeys
            || abs(leftStickX - normLX) > 0.02
            || abs(leftStickY - normLY) > 0.02
            || abs(rightStickX - normRX) > 0.02
            || abs(rightStickY - normRY) > 0.02 {
            activeKeys = currentKeys
            leftStickX = normLX
            leftStickY = normLY
            rightStickX = normRX
            rightStickY = normRY
        }
    }

    /// Zero-copy Apple Neural Engine (ANE) loop running directly on `CVPixelBuffer` (~25–30 FPS):
    /// - Character Centering (VNDetectHumanRectanglesRequest)
    /// - On-Screen Button Prompt OCR (VNRecognizeTextRequest) -> Jev goal-consistency check
    /// - 3D Road Depth (DepthAnythingV2SmallF16 CoreML on M4 ANE)
    private func runANEPerceptionLoop() async {
        let perceptor = anePerceptor
        let dec = decoder
        while !Task.isCancelled && isAIRunning {
            guard let pb = dec.latestPixelBuffer() else {
                try? await Task.sleep(nanoseconds: 40_000_000)
                continue
            }
            if model == "gemini-macro-2.5-flash" {
                // Route 2 Macro Mode: keep M4 CPU/GPU 100% cool & quiet (no heavy DepthAnything/YOLO contention!)
                try? await Task.sleep(nanoseconds: 150_000_000)
                continue
            }
            let qteBusy = isQTEActive
            let result = await Task.detached(priority: .userInitiated) {
                // OCR disabled; pause heavy DepthAnythingV2 & YOLO11n while Layer 0 QTE Reflex is active!
                perceptor.analyze(pixelBuffer: pb, runOCR: false, runDepth: !qteBusy, runYOLO: !qteBusy)
            }.value

            lastANE = result

            try? await Task.sleep(nanoseconds: isQTEActive ? 20_000_000 : 65_000_000)
        }
    }

    /// Saves a lightweight rolling visual stream (`live_stream/latest_frame.jpg`, `latest_composite.jpg`,
    /// `latest_state.json`, and 10-frame ring buffer) every 1.5s so Antigravity can literally SEE the live
    /// PS5 gameplay + ANE/Jev/Meta decisions and self-improve the code!
    private func dumpLiveVisualSnapshotForSelfImprovement(cgImage: CGImage, compositeJPEG: Data) {
        let dir = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/live_stream"
        let idx = liveStreamFrameIndex % 10
        liveStreamFrameIndex += 1

        let stateDict: [String: Any] = [
            "timestamp": timeFormatter.string(from: Date()),
            "scene": cachedVisionScene,
            "decisionSource": currentDecisionSource,
            "tx": lastTxSummary,
            "aiActionFPS": round(aiActionFPS * 10) / 10,
            "slowLoopFPS": round(slowLoopFPS * 10) / 10,
            "fastLoopSummary": fastLoopSummary,
            "slowLoopSummary": slowLoopSummary,
            "metaDiagnosis": lastMetaDiagnosis,
            "metaHandling": lastMetaHandling,
            "metaSpeedPolicy": metaAgentSpeedPolicy,
            "ane3D": [
                "available": lastANE.depthAvailable,
                "leftOpen": round(lastANE.depthLeftOpen * 100) / 100,
                "centerOpen": round(lastANE.depthCenterOpen * 100) / 100,
                "rightOpen": round(lastANE.depthRightOpen * 100) / 100,
                "steerBias": round(lastANE.depthSteerBias * 100) / 100,
                "collisionRisk": lastANE.frontCollisionRisk,
                "depthMs": lastANE.depthLatencyMs
            ],
            "aneCharacter": [
                "detected": lastANE.characterDetected,
                "x": round(lastANE.characterCenterX * 100) / 100,
                "camRightX": lastANE.cameraCenterRightX
            ],
            "anePrompt": [
                "detected": lastANE.promptDetected,
                "text": lastANE.promptText,
                "button": lastANE.promptSuggestedButton,
                "decision": lastPromptDecision
            ],
            "jevCognition": lastJev.map { [
                "situation": $0.situationLabel,
                "intent": $0.intentLabel,
                "benefit": $0.expectedBenefitLabel,
                "dynamicAnswers": $0.dynamicAnswers.map { "\($0.labelZh)=\($0.choice)(\(Int($0.confidence*100))%)" }
            ] } ?? [:]
        ]

        let jsonData = try? JSONSerialization.data(withJSONObject: stateDict, options: [.prettyPrinted, .sortedKeys])
        Task.detached(priority: .utility) {
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            if let fullJPEG = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.60) {
                try? fullJPEG.write(to: URL(fileURLWithPath: "\(dir)/latest_frame.jpg"))
                try? fullJPEG.write(to: URL(fileURLWithPath: "\(dir)/frame_\(idx).jpg"))
            }
            try? compositeJPEG.write(to: URL(fileURLWithPath: "\(dir)/latest_composite.jpg"))
            if let jsonData {
                try? jsonData.write(to: URL(fileURLWithPath: "\(dir)/latest_state.json"))
            }
        }
    }

    /// Self-Healing Local Jev Watchdog:
    /// Auto-detects if `127.0.0.1:8787` (`local_d1/server.py`) is down, crashed, or hung on timeout,
    /// kills any zombie server, relaunches a clean instance, and waits until `/health` reports `ready: true`.
    @discardableResult
    public func ensureLocalJevOnline(forceRestart: Bool = false) async -> Bool {
        guard !isRecoveringLocalJev else { return false }

        if !forceRestart {
            if await pingLocalJevHealth(timeoutSeconds: 2.2) {
                localJevHealthStatus = "🟢 在線"
                return true
            }
        }

        isRecoveringLocalJev = true
        defer { isRecoveringLocalJev = false }

        let reason = forceRestart ? "連續逾時／卡死" : "未偵測到伺服器"
        localJevHealthStatus = "🔄 \(reason)，自動修復重啟中..."
        slowLoopSummary = localJevHealthStatus
        appendTimeline(source: "🛠️ Jev自癒", detail: "偵測到本地 Jev \(reason)，正在自動重啟並重新上線...")
        TelemetryDatabase.shared.log(TelemetryLogEntry(
            source: "local_jev_recovery",
            step: stepCounter,
            model: model,
            scene: cachedVisionScene,
            summary: "Auto-recovering local_d1/server.py (\(reason))"
        ))

        // Kill any hung/zombie local_d1/server.py and relaunch detached
        await Task.detached(priority: .utility) {
            let killProc = Process()
            killProc.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            killProc.arguments = ["-f", "local_d1/server.py"]
            try? killProc.run()
            killProc.waitUntilExit()
            try? await Task.sleep(nanoseconds: 600_000_000)

            let launchProc = Process()
            launchProc.executableURL = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/local_d1/.venv/bin/python")
            launchProc.arguments = ["/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/local_d1/server.py"]
            launchProc.standardOutput = FileHandle.nullDevice
            launchProc.standardError = FileHandle.nullDevice
            try? launchProc.run()
        }.value

        // Wait up to 25 seconds for MLX model load + Metal warmup -> /health ready:true
        for attempt in 1...25 {
            if Task.isCancelled { return false }
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            localJevHealthStatus = "🔄 模型暖機上線中 (\(attempt)s)..."
            if await pingLocalJevHealth(timeoutSeconds: 2.0) {
                consecutiveLocalJevFailures = 0
                localJevTurboMode = true // Start in fast 6-question Turbo mode for smooth re-entry
                localJevHealthStatus = "🟢 自動修復上線完成！"
                slowLoopSummary = "✅ 本地 Jev 已自動修復上線"
                appendTimeline(source: "🛠️ Jev自癒", detail: "✅ 本地 d1-omni-600M 已自動修復並重新上線（耗時 \(attempt)s）")
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "local_jev_recovery",
                    step: stepCounter,
                    model: model,
                    scene: cachedVisionScene,
                    latencyMs: attempt * 1000,
                    summary: "Local d1-omni-600M recovered and online in \(attempt)s"
                ))
                return true
            }
        }

        localJevHealthStatus = "🔴 自動重啟逾時（請點手動重啟）"
        appendTimeline(source: "🛠️ Jev自癒", detail: "❌ 自動重啟超過 25s 未回應 /health")
        return false
    }

    private func pingLocalJevHealth(timeoutSeconds: Double) async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:8787/health") else { return false }
        var req = URLRequest(url: url)
        req.timeoutInterval = timeoutSeconds
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else { return false }
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let ready = obj["ready"] as? Bool {
                return ready
            }
            return true
        } catch {
            return false
        }
    }

    public func restartLocalJevManually() {
        Task { [weak self] in
            await self?.ensureLocalJevOnline(forceRestart: true)
        }
    }

    /// On-Demand Single-Shot Cloud Escalation (`gemini-3.5-flash-lite`):
    /// Called ONLY when Local Jev Router decides a problem needs System-Two Cloud reasoning
    /// (menus, stuck situations, complex mission dialogs) — never runs continuously!
    public func escalateSingleShotToCloud(reason: String) async {
        guard !isCloudEscalating, let key = apiKey else { return }
        guard let cgImage = decoder.latestCGImage(),
              let jpeg = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.60) else { return }

        isCloudEscalating = true
        defer { isCloudEscalating = false }

        currentDecisionSource = "☁️ 按需請教雲端 (\(reason))"
        appendTimeline(source: "☁️ 按需求助", detail: reason)

        do {
            let planner = GeminiMacroPlannerClient(apiKey: key, model: "gemini-3.5-flash-lite")
            let (plan, usage, latencyMs) = try await planner.planMacro(
                jpegData: jpeg,
                longTermGoal: longTermGoal,
                shortTermGoal: shortTermGoal,
                skill: currentSkill,
                recentHistory: history,
                stepNumber: stepCounter,
                onDebugSnapshot: { [weak self] snap in
                    Task { @MainActor [weak self] in
                        self?.recordDebugSnapshot(snap)
                    }
                }
            )
            stats = tokenTracker.record(usage: usage, model: "gemini-3.5-flash-lite", latencyMs: latencyMs)
            cloudEscalationCount += 1
            cachedVisionScene = plan.scene
            metaSceneAuthorityUntil = Date().timeIntervalSinceReferenceDate + 4.0
            microGoal = plan.plan
            microThought = "☁️ 雲端救援：\(plan.observation) → \(plan.plan)"
            appendTimeline(source: "☁️ 雲端救援", detail: "[\(plan.scene)] \(plan.plan) (\(plan.steps.count)步)", latencyMs: latencyMs)

            // Execute the returned macro steps once, then immediately hand control back to local!
            if isLiveControl {
                for step in plan.steps.prefix(4) {
                    if !isAIRunning || isQTEActive { break }
                    let dur = max(0.08, min(1.2, step.duration))
                    let analog = DrivingPhysicsGuard.AnalogControllerOutput(
                        r2State: UInt8(clamping: Int((max(0, min(1, step.r2)) * 255).rounded())),
                        l2State: UInt8(clamping: Int((max(0, min(1, step.l2)) * 255).rounded())),
                        leftX: Int16(clamping: Int((max(-1, min(1, step.lx)) * 32000).rounded())),
                        leftY: Int16(clamping: Int((max(-1, min(1, step.ly)) * 32000).rounded())),
                        rightX: Int16(clamping: Int((max(-1, min(1, step.rx)) * 32000).rounded())),
                        rightY: Int16(clamping: Int((max(-1, min(1, step.ry)) * 32000).rounded())),
                        buttons: step.buttons,
                        pulseTimeout: dur,
                        corneringCapped: false
                    )
                    aiAnalogOutput = analog
                    aiAnalogExpiresAt = Date().addingTimeInterval(dur)
                    let releaseAt = Date().addingTimeInterval(dur)
                    for btn in step.buttons {
                        activeKeyExpirations[btn] = releaseAt
                    }
                    syncControllerPacket60Hz()
                    try? await Task.sleep(nanoseconds: UInt64((dur * 1_000_000_000).rounded()))
                }
            }
            errorMessage = nil
        } catch {
            errorMessage = "雲端按需救援失敗：\(error.localizedDescription)"
            appendTimeline(source: "☁️ 救援錯誤", detail: error.localizedDescription)
        }
    }

    // MARK: - Training Mode & Dataset Management

    public func reloadSavedEpisodes() {
        savedEpisodes = TrainingDatasetRecorder.loadSavedEpisodes(from: URL(fileURLWithPath: datasetsDirectoryPath))
    }

    public func chooseDatasetsDirectory() {
        let panel = NSOpenPanel()
        panel.title = "選擇訓練資料儲存資料夾"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: datasetsDirectoryPath)
        if panel.runModal() == .OK, let url = panel.url {
            datasetsDirectoryPath = url.path
            reloadSavedEpisodes()
            trainingStatusMessage = "📁 已切換訓練資料夾：\(url.lastPathComponent)"
        }
    }

    public func openDatasetsInFinder() {
        let url = URL(fileURLWithPath: datasetsDirectoryPath)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    public func startTrainingRecording(autoTriggered: Bool = false) {
        guard !isRecordingEpisode else { return }
        let baseURL = URL(fileURLWithPath: datasetsDirectoryPath)
        let cat = ["driving", "on_foot", "flying", "combat"].contains(cachedVisionScene)
            ? cachedVisionScene
            : (cachedVisionScene == "cracking_minigame" ? "cracking" : "general")
        do {
            try datasetRecorder.startRecording(in: baseURL, suggestedCategory: cat)
            isRecordingEpisode = true
            recordingTriggeredByAutoTakeover = autoTriggered
            recordingFrameCount = 0
            recordingDurationSeconds = 0
            pendingRecording = nil
            trainingStatusMessage = autoTriggered
                ? "⚡ 偵測到手把介入！自動錄製 30FPS 訓練資料中..."
                : "⏺ 錄製中（30 FPS 畫面 + 完整手把動作）..."
            appendTimeline(source: "🎓 訓練錄製", detail: trainingStatusMessage)
        } catch {
            trainingStatusMessage = "❌ 開始錄製失敗：\(error.localizedDescription)"
        }
    }

    public func stopTrainingRecording() {
        guard isRecordingEpisode else { return }
        isRecordingEpisode = false
        recordingTriggeredByAutoTakeover = false
        Task { [weak self] in
            guard let self else { return }
            if let pending = await self.datasetRecorder.stopRecording() {
                self.pendingRecording = pending
                self.pendingCategoryDraft = pending.suggestedCategory
                let df = DateFormatter()
                df.dateFormat = "HHmm"
                let defaultPrefix: String
                switch pending.suggestedCategory {
                case "driving": defaultPrefix = "開車示範"
                case "on_foot": defaultPrefix = "步行探索"
                case "cracking": defaultPrefix = "開鎖技巧"
                case "flying": defaultPrefix = "飛行操控"
                case "combat": defaultPrefix = "戰鬥應對"
                default: defaultPrefix = "GTA6操作"
                }
                self.pendingTitleDraft = "\(defaultPrefix)_\(df.string(from: Date()))"
                self.trainingStatusMessage = "⏹ 錄製完成（\(pending.frameCount) 幀 / \(String(format: "%.1f", pending.durationSeconds))s），請輸入標題後儲存！"
            } else {
                self.trainingStatusMessage = "⚠️ 錄製時間過短（0 幀），已取消。"
            }
        }
    }

    public func savePendingRecording() {
        guard let pending = pendingRecording else { return }
        let baseURL = URL(fileURLWithPath: datasetsDirectoryPath)
        do {
            let saved = try TrainingDatasetRecorder.commitRecording(
                pending: pending,
                title: pendingTitleDraft,
                category: pendingCategoryDraft,
                into: baseURL
            )
            pendingRecording = nil
            pendingTitleDraft = ""
            reloadSavedEpisodes()
            trainingStatusMessage = "✅ 已儲存「\(saved.title)」（\(saved.frameCount) 幀）至資料夾！"
            appendTimeline(source: "🎓 訓練存檔", detail: "已儲存「\(saved.title)」(\(saved.frameCount)幀)")
        } catch {
            trainingStatusMessage = "❌ 儲存失敗：\(error.localizedDescription)"
        }
    }

    public func discardPendingRecording() {
        guard let pending = pendingRecording else { return }
        TrainingDatasetRecorder.discardRecording(pending)
        pendingRecording = nil
        pendingTitleDraft = ""
        trainingStatusMessage = "🗑️ 已捨棄此段錄影。"
    }

    public func deleteSavedEpisode(_ meta: TrainingEpisodeMeta) {
        TrainingDatasetRecorder.deleteEpisode(meta)
        reloadSavedEpisodes()
        trainingStatusMessage = "🗑️ 已刪除「\(meta.title)」"
    }

    public func renameSavedEpisode(_ meta: TrainingEpisodeMeta, newTitle: String) {
        if let updated = try? TrainingDatasetRecorder.renameEpisode(meta, newTitle: newTitle) {
            reloadSavedEpisodes()
            trainingStatusMessage = "✏️ 已改名為「\(updated.title)」"
        }
    }

    /// 5 FPS Thumbnail Visual Jev Loop (`~200-350ms`):
    /// Sends the lightweight 5 FPS thumbnail + rich zero-copy CV text + 14+ multi-scenario questions
    /// to local `d1-omni-600M` to drive high-level actions, buttons, and cognition cards!
    private func runBackgroundVisionLoop() async {
        let availableKeys = [
            "move_forward", "move_back", "move_left", "move_right",
            "l_rotate_cw", "l_rotate_ccw", "l_hold_here",
            "r_up", "r_down", "r_left", "r_right", "r_rotate_cw", "r_rotate_ccw", "r_hold_here",
            "r2", "l2", "cross", "circle", "square", "triangle",
            "l1", "r1", "l3", "r3", "focus", "options", "touchpad"
        ]

        while !Task.isCancelled && isAIRunning {
            let loopStart = Date().timeIntervalSinceReferenceDate
            let currentModel = model
            let isLocal = currentModel.lowercased().hasPrefix("local-") || currentModel.lowercased().contains("d1-omni")
            guard isLocal else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }
            if isWatchdogUnstuckActive {
                try? await Task.sleep(nanoseconds: 150_000_000)
                continue
            }
            let depthHeatmap = anePerceptor.latestDepthHeatmap()
            guard let cgImage = decoder.latestCGImage(),
                  let stitched = VisionPreprocessor.makeCompositeDrivingFrame(
                    from: cgImage,
                    attention: (currentAttentionROI == .minimap_gps && cachedVisionScene == "on_foot" && !lastDirectCV.gpsDetected) ? .horizon_road : currentAttentionROI,
                    scene: cachedVisionScene,
                    promptDetected: lastANE.promptDetected,
                    depthHeatmap: depthHeatmap,
                    quality: 0.48
                  ) else {
                try? await Task.sleep(nanoseconds: 150_000_000)
                continue
            }

            let cv = decoder.latestDirectCV()
            let aneSnapshot = lastANE
            let telemetry = DrivingTelemetry(
                lastThrottle: lastThrottleChoice,
                lastSteer: lastSteerChoice,
                pixelDiff: cv.pixelDiff,
                pixelDiffLowSeconds: stuckLowDiffSeconds,
                watchdogActive: isWatchdogUnstuckActive
            )

            do {
                let fastClient = GeminiDecisionsClient(apiKey: "", model: currentModel, resolution: "low")
                let visionQuestions = activeDynamicQuestions
                let (res, meta) = try await fastClient.decideFast(
                    jpegData: stitched,
                    previousJPEGData: nil,
                    telemetry: telemetry,
                    anePerception: aneSnapshot,
                    directCV: cv,
                    isCompositeImage: true,
                    hasDepthPanel: depthHeatmap != nil,
                    fastMode: localJevTurboMode,
                    stepNumber: stepCounter,
                    goal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    microGoal: microGoal,
                    skill: currentSkill,
                    availableKeys: availableKeys,
                    history: history,
                    extraQuestions: visionQuestions,
                    onDebugSnapshot: { [weak self] snapshot in
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            TelemetryDatabase.shared.log(TelemetryLogEntry(
                                source: "slow_vision",
                                step: snapshot.step,
                                model: snapshot.model,
                                scene: self.cachedVisionScene,
                                latencyMs: snapshot.latencyMs,
                                summary: "img=\(snapshot.sentImageCount) q=\(snapshot.questionCount)",
                                prompt: snapshot.inputPromptText,
                                rawOutput: snapshot.rawResponseJSON
                            ))
                            self.recordDebugSnapshot(snapshot)
                        }
                    }
                )
                // Only let 600M slow vision change scene when Gemini 3.5 Meta-Agent hasn't recently asserted ground truth
                if Date().timeIntervalSinceReferenceDate > metaSceneAuthorityUntil {
                    cachedVisionScene = meta.sceneState
                    cachedVisionSceneConfidence = meta.moveConfidence
                }
                lastObstacleBlocked = (meta.obstacleChoice == "blocked_wall")
                lastJev = meta

                // --- LOCAL JEV 40ms SMART ROUTER ---
                // Local Jev decides the active route; Cloud Gemini is ONLY called on-demand when escalated!
                let resolvedRoute: String
                if isQTEActive || meta.routeChoice == "qte_reflex" {
                    resolvedRoute = "qte_reflex"
                } else if meta.routeChoice == "escalate_cloud" || stuckLowDiffSeconds >= 2.5 || meta.sceneState == "menu_or_cutscene" {
                    resolvedRoute = "escalate_cloud"
                } else if meta.routeChoice == "fast_driving_cv" || lastANE.cvMode == "driving" || meta.sceneState == "driving" {
                    resolvedRoute = "fast_driving_cv"
                } else {
                    resolvedRoute = "local_general_cv"
                }
                if activeRoute != resolvedRoute {
                    activeRoute = resolvedRoute
                    appendTimeline(source: "🔀 Jev路由", detail: "切換管線 → \(resolvedRoute) (conf=\(Int(meta.routeConfidence * 100))%)")
                }

                // On-Demand Cloud Escalation (ONLY when Local Jev escalates & cooldown >= 5s!)
                let nowEsc = Date().timeIntervalSinceReferenceDate
                if resolvedRoute == "escalate_cloud" && apiKey != nil && !isCloudEscalating && (nowEsc - lastCloudEscalationTime >= 5.0) {
                    lastCloudEscalationTime = nowEsc
                    Task { [weak self] in
                        await self?.escalateSingleShotToCloud(reason: "Jev路由求助 (\(meta.sceneState), stuck=\(String(format: "%.1fs", self?.stuckLowDiffSeconds ?? 0)))")
                    }
                }

                let nowTs = Date().timeIntervalSinceReferenceDate
                if nowTs - lastLiveStreamDumpTime >= 1.5 {
                    lastLiveStreamDumpTime = nowTs
                    dumpLiveVisualSnapshotForSelfImprovement(cgImage: cgImage, compositeJPEG: stitched)
                }
                slowDecisionTimestamps.append(nowTs)
                slowDecisionTimestamps.removeAll { nowTs - $0 > 3.0 }
                slowLoopFPS = Double(slowDecisionTimestamps.count) / 3.0
                slowLoopLatencyMs = res.latencyMs
                slowLoopQuestionCount = 14 + visionQuestions.count
                slowLoopLastUpdated = timeFormatter.string(from: Date())
                consecutiveLocalJevFailures = 0
                if localJevTurboMode {
                    if res.latencyMs < 2400 {
                        consecutiveLocalJevFastSuccesses += 1
                        if consecutiveLocalJevFastSuccesses >= 3 {
                            localJevTurboMode = false
                            consecutiveLocalJevFastSuccesses = 0
                        }
                    } else {
                        consecutiveLocalJevFastSuccesses = 0
                    }
                    localJevHealthStatus = "🟡 降載在線 (\(res.latencyMs)ms)"
                } else {
                    localJevHealthStatus = "🟢 在線 (\(res.latencyMs)ms)"
                }
                slowLoopSummary = "[\(meta.sceneState)] \(meta.situationLabel) • \(meta.buttonChoice)"
                appendTimeline(source: "👁️ 慢迴圈Jev", detail: "[\(meta.sceneState)] 認知=\(meta.situationLabel) 意圖=\(meta.intentLabel) 鍵=\(meta.buttonChoice)", latencyMs: res.latencyMs)

                // Apply discrete buttons / cracking modes ONLY when scene genuinely matches!
                if isLiveControl {
                    let btns = meta.analogOutput.buttons
                    let isLockpicking = (meta.sceneState == "cracking_minigame")
                        || (meta.situationChoice == "lockpick_searching")
                        || (meta.situationChoice == "lockpick_red_sweetspot")
                    if isLockpicking {
                        // Lockpick exclusivity: NEVER press triangle/circle (aborts car-door unlock!)
                        // and NEVER rotate both L and R simultaneously!
                        if btns.contains("r_hold_here") {
                            rightCrackingMode = .holdingCurrentAngle
                            leftCrackingMode = .none
                        } else if btns.contains("r_rotate_cw") {
                            rightCrackingMode = .sweepingCW
                            leftCrackingMode = .none
                        } else if btns.contains("l_hold_here") {
                            leftCrackingMode = .holdingCurrentAngle
                            rightCrackingMode = .none
                        } else if btns.contains("l_sweep_cw") || btns.contains("l_rotate_cw") {
                            leftCrackingMode = .sweepingCW
                            rightCrackingMode = .none
                        } else if leftCrackingMode == .none && rightCrackingMode == .none {
                            rightCrackingMode = .sweepingCW
                        }
                    } else {
                        leftCrackingMode = .none
                        rightCrackingMode = .none
                    }

                    let nowBtn = Date().timeIntervalSinceReferenceDate
                    let releaseAt = Date().addingTimeInterval(0.22)
                    for k in btns where availableKeys.contains(k) && !k.contains("rotate") && !k.contains("sweep") && !k.contains("hold_here") {
                        // Block triangle/circle while lockpicking so it never cancels car-door unlocking!
                        if isLockpicking && (k == "triangle" || k == "circle") { continue }
                        if k == "focus" {
                            guard nowBtn - lastFocusPressTime >= 15.0 else { continue }
                            lastFocusPressTime = nowBtn
                        }
                        activeKeyExpirations[k] = releaseAt
                    }
                }
            } catch {
                let errMsg = error.localizedDescription
                // 503 Busy means GPU is actively finishing the previous frame — skip cleanly without triggering restart!
                if errMsg.contains("503") || errMsg.lowercased().contains("busy") {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    continue
                }

                consecutiveLocalJevFailures += 1
                consecutiveLocalJevFastSuccesses = 0
                slowLoopSummary = "⚠️ 本地 Jev 異常(#\(consecutiveLocalJevFailures))：\(errMsg.prefix(36))"
                let df = DateFormatter()
                df.dateFormat = "HH:mm:ss.SSS"
                recordDebugSnapshot(JevDebugSnapshot(
                    id: UUID(),
                    step: stepCounter,
                    timestamp: df.string(from: Date()),
                    isLocal: true,
                    endpoint: "http://127.0.0.1:8787/v1/decisions",
                    model: currentModel,
                    latencyMs: Int((Date().timeIntervalSinceReferenceDate - loopStart) * 1000),
                    sentImageCount: 1,
                    sentImageBytes: stitched.count,
                    questionCount: localJevTurboMode ? 6 : (14 + min(3, activeDynamicQuestions.count)),
                    questionNames: ["error"],
                    inputPromptText: "本地 Jev 逾時/錯誤（連續第 \(consecutiveLocalJevFailures) 次）— 自癒系統正在介入",
                    inputQuestionsJSON: "{}",
                    inputImageJPEG: stitched,
                    rawResponseJSON: "ERROR: \(errMsg)"
                ))
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "slow_vision_error",
                    step: stepCounter,
                    model: currentModel,
                    scene: cachedVisionScene,
                    errorMsg: errMsg
                ))

                if consecutiveLocalJevFailures == 1 {
                    // Step 1 Self-Heal: immediately switch to 6-question Turbo Recovery Mode!
                    localJevTurboMode = true
                    localJevHealthStatus = "🟡 偵測逾時，已切換 Turbo 降載模式"
                    appendTimeline(source: "🛠️ Jev自癒", detail: "第 1 次逾時 → 自動切換 6 題 Turbo 降載模式避開塞車")
                } else if consecutiveLocalJevFailures >= 2 {
                    // Step 2 Self-Heal: auto-kill hung process, relaunch server.py, wait for /health ready!
                    _ = await ensureLocalJevOnline(forceRestart: true)
                }
            }

            // Pace to 5 FPS (0.20s period) — if inference took >= 0.20s, immediately run next thumbnail frame!
            let elapsed = Date().timeIntervalSinceReferenceDate - loopStart
            let remaining = max(0.0, 0.20 - elapsed)
            if remaining > 0.005 {
                try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
            } else {
                await Task.yield()
            }
        }
    }

    /// Brain 3 — Live Google API Meta-Agent Loop (every 1s / 2s / 5s):
    /// Sends the latest Jev & controller logs to Google Gemini API (`gemini-3.5-flash-lite`)
    /// to dynamically decide: (1) what extra questions Jev should ask right now, and (2) how to handle the situation!
    private func runGoogleMetaAgentLoop() async {
        while !Task.isCancelled && isAIRunning {
            guard isMetaAgentEnabled, let key = apiKey else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }

            let started = Date().timeIntervalSinceReferenceDate
            let recentLogs = decisions.prefix(8).map { ev in
                "#\(ev.step) [\(ev.keys.joined(separator: "+"))] \(ev.observation)"
            }
            let jevLine = lastJev.map {
                "Jev認知=\($0.situationLabel)(\(Int($0.situationConfidence * 100))%) 意圖=\($0.intentLabel) 收益=\($0.expectedBenefitLabel) 動態題=\($0.dynamicAnswers.map { "\($0.labelZh):\($0.choice)" }.joined(separator: ","))"
            } ?? "尚無 Jev 紀錄"
            let telemetry = "scene=\(cachedVisionScene) aiFPS=\(String(format: "%.1f", aiActionFPS)) diff=\(String(format: "%.3f", currentPixelDiff)) stuck_s=\(String(format: "%.1f", stuckLowDiffSeconds)) watchdog=\(isWatchdogUnstuckActive) | \(jevLine)"
            let currentNames = activeDynamicQuestions.map(\.name)

            // Attach a compact 400px JPEG so Meta-Agent can also visually verify the situation cheaply
            let compactJPEG: Data? = decoder.latestCGImage().flatMap {
                try? FrameCapturer.encodeJPEG(image: $0, maxDimension: 400, quality: 0.45)
            }

            do {
                let architect = MetaQuestionArchitectClient(apiKey: key)
                let dynamicSkillText = currentSkill.dynamicSkillPrompt(
                    scene: cachedVisionScene,
                    query: "\(longTermGoal) \(shortTermGoal) \(microGoal)",
                    maxChars: 1400
                )
                let (plan, usage, latencyMs) = try await architect.analyzeLogsAndDesignQuestions(
                    longTermGoal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    currentMicroGoal: microGoal,
                    currentScene: cachedVisionScene,
                    activeSkillContext: dynamicSkillText,
                    recentLogLines: recentLogs,
                    telemetrySummary: telemetry,
                    currentDynamicQuestionNames: currentNames,
                    jpegData: compactJPEG,
                    stepNumber: stepCounter,
                    onDebugSnapshot: { [weak self] snapshot in
                        Task { @MainActor [weak self] in
                            self?.recordDebugSnapshot(snapshot)
                        }
                    }
                )
                guard isMetaAgentEnabled else { continue }
                stats = tokenTracker.record(usage: usage, model: "gemini-3.5-flash-lite", latencyMs: latencyMs)
                activeDynamicQuestions = plan.dynamicQuestions
                cachedVisionScene = plan.scene
                metaSceneAuthorityUntil = Date().timeIntervalSinceReferenceDate + 4.0
                metaMoveDirection = plan.moveDirection
                if let roi = AttentionROI(rawValue: plan.attentionFocus) {
                    currentAttentionROI = roi
                }
                lastMetaDiagnosis = plan.diagnosis
                lastMetaHandling = plan.handlingAdvice
                microGoal = plan.microGoal
                microThought = "🧠 Meta[\(plan.scene)•\(currentAttentionROI.labelZh)]：\(plan.diagnosis) → \(plan.handlingAdvice)"
                metaAgentSpeedPolicy = plan.speedPolicy
                if plan.speedPolicy == "stop_interact" {
                    metaStopInteractUntil = Date().timeIntervalSinceReferenceDate + 0.85
                }
                metaAgentCallCount += 1
                metaAgentLastLatencyMs = latencyMs
                appendTimeline(source: "🧠 Meta-Agent", detail: "[\(plan.scene)/\(plan.moveDirection)] \(plan.diagnosis) → \(plan.handlingAdvice) (+\(plan.dynamicQuestions.count)題)", latencyMs: latencyMs)
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "meta_agent",
                    step: stepCounter,
                    model: "gemini-3.5-flash-lite",
                    scene: plan.scene,
                    latencyMs: latencyMs,
                    speedPolicy: plan.speedPolicy,
                    summary: "[\(plan.scene)/\(plan.moveDirection)] 診斷=\(plan.diagnosis) | 處理=\(plan.handlingAdvice) | +\(plan.dynamicQuestions.count)題 | btn=\(plan.recommendedButton)",
                    prompt: telemetry,
                    rawOutput: plan.dynamicQuestions.map { "\($0.name)(\($0.labelZh))" }.joined(separator: ", ")
                ))

                if isLiveControl && plan.recommendedButton != "none" {
                    let nowBtn = Date().timeIntervalSinceReferenceDate
                    switch plan.recommendedButton {
                    case "r_rotate_cw":
                        rightCrackingMode = .sweepingCW
                        appendTimeline(source: "🔓 右香菇頭解鎖", detail: "啟動 360° 連續順時針旋轉掃描紅點")
                    case "r_hold_here":
                        rightCrackingMode = .holdingCurrentAngle
                        appendTimeline(source: "🔓 右香菇頭解鎖", detail: "🔴 偵測紅點！定格按住當前角度")
                    case "l_rotate_cw":
                        leftCrackingMode = .sweepingCW
                        appendTimeline(source: "🔓 左香菇頭解鎖", detail: "啟動 360° 連續順時針旋轉掃描紅點")
                    case "l_hold_here":
                        leftCrackingMode = .holdingCurrentAngle
                        appendTimeline(source: "🔓 左香菇頭解鎖", detail: "🔴 偵測紅點！定格按住當前角度")
                    case "focus":
                        if nowBtn - lastFocusPressTime >= 15.0 {
                            lastFocusPressTime = nowBtn
                            activeKeyExpirations["focus"] = Date().addingTimeInterval(0.24)
                            syncControllerPacket60Hz()
                        }
                    default:
                        if plan.scene != "cracking_minigame" {
                            leftCrackingMode = .none
                            rightCrackingMode = .none
                        }
                        activeKeyExpirations[plan.recommendedButton] = Date().addingTimeInterval(0.24)
                        syncControllerPacket60Hz()
                    }
                } else if plan.scene != "cracking_minigame" {
                    leftCrackingMode = .none
                    rightCrackingMode = .none
                }
            } catch is CancellationError {
                break
            } catch {
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "meta_agent_error",
                    step: stepCounter,
                    model: "gemini-3.5-flash-lite",
                    scene: cachedVisionScene,
                    errorMsg: error.localizedDescription
                ))
            }

            let elapsed = Date().timeIntervalSinceReferenceDate - started
            let remaining = max(0.25, metaAgentIntervalSeconds - elapsed)
            try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
        }
    }

    // MARK: - Dual-Brain AI Loop

    private func runAILoop() async {
        let availableKeys = [
            "move_forward", "move_back", "move_left", "move_right",
            "l_rotate_cw", "l_rotate_ccw", "l_hold_here",
            "r_up", "r_down", "r_left", "r_right", "r_rotate_cw", "r_rotate_ccw", "r_hold_here",
            "r2", "l2", "cross", "circle", "square", "triangle",
            "l1", "r1", "l3", "r3", "focus", "options", "touchpad"
        ]

        while !Task.isCancelled && isAIRunning {
            let tickStart = Date().timeIntervalSinceReferenceDate
            let currentModel = model
            let isLocal = currentModel.lowercased().hasPrefix("local-") || currentModel.lowercased().contains("d1-omni")
            if !isLocal && apiKey == nil { break }

            // While Layer-0 QTE Reflex or Watchdog unstuck macro is active, pause 30 FPS driving/walking loop!
            if isQTEActive || isWatchdogUnstuckActive {
                try? await Task.sleep(nanoseconds: 50_000_000)
                continue
            }

            guard let cgImage = decoder.latestCGImage() else {
                try? await Task.sleep(nanoseconds: 50_000_000)
                continue
            }

            let skill = currentSkill
            let lGoal = longTermGoal
            let sGoal = shortTermGoal
            let mGoal = microGoal
            let currentLive = isLiveControl
            let currentHistory = history
            let currentPace = paceSeconds
            let nextStepNumber = stepCounter + 1

            // --- ROUTE 2: CLEAN CLOUD GEMINI ACTION MACRO PLANNER (`gemini-2.5-flash` + Layer 0 QTE Reflex) ---
            if currentModel == "gemini-macro-2.5-flash" {
                guard let key = apiKey else {
                    errorMessage = "找不到 GEMINI_API_KEY，無法啟動雲端 Gemini 動作巨集模式。"
                    break
                }
                if isHumanTakingOver {
                    try? await Task.sleep(nanoseconds: 80_000_000)
                    continue
                }
                guard let crispJPEG = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.72) else {
                    try? await Task.sleep(nanoseconds: 80_000_000)
                    continue
                }

                do {
                    let planner = GeminiMacroPlannerClient(apiKey: key, model: "gemini-3.5-flash-lite")
                    let (macro, usage, latencyMs) = try await planner.planMacro(
                        jpegData: crispJPEG,
                        longTermGoal: lGoal,
                        shortTermGoal: sGoal,
                        skill: skill,
                        recentHistory: currentHistory,
                        stepNumber: nextStepNumber,
                        onDebugSnapshot: { [weak self] snapshot in
                            Task { @MainActor [weak self] in
                                self?.recordDebugSnapshot(snapshot)
                            }
                        }
                    )

                    cachedVisionScene = macro.scene
                    stats = tokenTracker.record(usage: usage, model: "gemini-3.5-flash-lite", latencyMs: latencyMs)
                    let stepSummaries = macro.steps.prefix(4).map(\.summaryText)
                    currentDecisionSource = "☁️ Gemini 動作巨集 [\(macro.scene)]（\(latencyMs)ms • \(macro.steps.count)步）"
                    microGoal = macro.plan
                    microThought = "☁️ 觀察：\(macro.observation)"
                    fastLoopLatencyMs = latencyMs
                    fastLoopSummary = "[\(macro.scene)] \(macro.plan)"
                    drivingControlExplanation = "☁️ Gemini 巨集（\(latencyMs)ms）：\(stepSummaries.joined(separator: " → "))"

                    stepCounter += 1
                    let ev = WebDecisionEvent(
                        step: stepCounter,
                        timestamp: timeFormatter.string(from: Date()),
                        isLive: currentLive,
                        observation: "[\(macro.scene)] \(macro.observation)",
                        reasoning: "\(macro.plan) → \(stepSummaries.joined(separator: " → "))",
                        keys: stepSummaries,
                        duration: macro.steps.prefix(4).reduce(0.0) { $0 + min(1.8, max(0.08, $1.duration)) },
                        promptTokens: usage.promptTokens,
                        outputTokens: usage.outputTokens,
                        totalTokens: usage.totalTokens,
                        stepCostUSD: ModelPricing.forModel("gemini-3.5-flash-lite").costUSD(for: usage),
                        latencyMs: latencyMs
                    )
                    decisions.insert(ev, at: 0)
                    if decisions.count > 60 { decisions.removeLast() }

                    history.append(StepRecord(
                        step: stepCounter,
                        observation: macro.observation,
                        keys: stepSummaries,
                        duration: ev.duration
                    ))
                    if history.count > 5 { history.removeFirst() }

                    appendTimeline(source: "☁️ Gemini巨集", detail: "[\(macro.scene)] \(macro.plan) (\(macro.steps.count)步)", latencyMs: latencyMs)
                    errorMessage = nil

                    // Execute each timed DualSense step smoothly with instant abort on QTE or Human Takeover!
                    for step in macro.steps.prefix(4) {
                        if Task.isCancelled || !isAIRunning || isHumanTakingOver || isQTEActive { break }
                        let dur = min(1.8, max(0.08, step.duration))
                        let clampedLX = Int16((max(-1.0, min(1.0, step.lx)) * 32767.0).rounded())
                        let clampedLY = Int16((max(-1.0, min(1.0, step.ly)) * 32767.0).rounded())
                        let clampedRX = Int16((max(-1.0, min(1.0, step.rx)) * 32767.0).rounded())
                        let clampedRY = Int16((max(-1.0, min(1.0, step.ry)) * 32767.0).rounded())
                        let clampedR2 = UInt8(clamping: Int((max(0.0, min(1.0, step.r2)) * 255.0).rounded()))
                        let clampedL2 = UInt8(clamping: Int((max(0.0, min(1.0, step.l2)) * 255.0).rounded()))

                        lastAppliedR2 = Int(clampedR2)
                        lastAppliedL2 = Int(clampedL2)
                        lastAppliedLX = Int(clampedLX)
                        lastAppliedLY = Int(clampedLY)

                        if currentLive {
                            let releaseAt = Date().addingTimeInterval(dur + 0.04)
                            aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                                r2State: clampedR2,
                                l2State: clampedL2,
                                leftX: clampedLX,
                                leftY: clampedLY,
                                rightX: clampedRX,
                                rightY: clampedRY,
                                buttons: step.buttons,
                                pulseTimeout: dur + 0.04,
                                corneringCapped: false
                            )
                            aiAnalogExpiresAt = releaseAt
                            for b in step.buttons where availableKeys.contains(b) {
                                activeKeyExpirations[b] = releaseAt
                            }
                            syncControllerPacket60Hz()
                        }

                        // Sleep in 50ms slices so QTE / Human Takeover / Stop interrupts immediately!
                        var remaining = dur
                        while remaining > 0 {
                            if Task.isCancelled || !isAIRunning || isHumanTakingOver || isQTEActive { break }
                            let slice = min(0.05, remaining)
                            try? await Task.sleep(nanoseconds: UInt64((slice * 1_000_000_000).rounded()))
                            remaining -= slice
                        }
                    }

                    // Release cleanly between macro plans
                    if !isQTEActive && !isHumanTakingOver {
                        aiAnalogOutput = nil
                        aiAnalogExpiresAt = .distantPast
                        syncControllerPacket60Hz()
                    }
                } catch is CancellationError {
                    break
                } catch {
                    errorMessage = "Gemini 動作巨集失敗：\(error.localizedDescription)"
                    try? await Task.sleep(nanoseconds: 800_000_000)
                }
                continue
            }

            // --- LOCAL LEROBOT ACT 30Hz SYSTEM-1 PATH (`http://127.0.0.1:8788` on Apple M4 MPS, ~5ms!) ---
            if currentModel == "local-act-30hz" {
                if isHumanTakingOver {
                    actNeedsReset = true
                    try? await Task.sleep(nanoseconds: 33_000_000)
                    continue
                }
                if actNeedsReset {
                    if !(await actPolicyClient.isReady()) {
                        statusMessage = "⏳ 正在啟動本地 ACT 伺服器 (127.0.0.1:8788)..."
                        await Task.detached(priority: .utility) {
                            let proc = Process()
                            proc.executableURL = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/lerobot_ps5/.venv/bin/python")
                            proc.arguments = ["/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/lerobot_ps5/act_server.py"]
                            proc.standardOutput = FileHandle.nullDevice
                            proc.standardError = FileHandle.nullDevice
                            try? proc.run()
                        }.value
                        try? await Task.sleep(nanoseconds: 2_000_000_000)
                    }
                    await actPolicyClient.resetQueue()
                    actNeedsReset = false
                }

                do {
                    let actScene = ["driving", "on_foot", "flying", "combat"].contains(cachedVisionScene)
                        ? cachedVisionScene
                        : (cachedVisionScene == "cracking_minigame" ? "cracking" : "driving")
                    let out = try await actPolicyClient.predictStep(
                        cgImage: cgImage,
                        speedProxy: currentPixelDiff,
                        scene: actScene
                    )

                    if currentLive {
                        // Strict 110ms Heartbeat Idle Reset: if act_server stalls >110ms, controller auto-idles!
                        let heartbeatUntil = Date().addingTimeInterval(0.11)
                        aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                            r2State: out.r2State,
                            l2State: out.l2State,
                            leftX: out.leftX,
                            leftY: out.leftY,
                            rightX: out.rightX,
                            rightY: out.rightY,
                            buttons: Array(out.activeKeyNames),
                            pulseTimeout: 0.11,
                            corneringCapped: false
                        )
                        aiAnalogExpiresAt = heartbeatUntil
                        for k in out.activeKeyNames where k != "r2" && k != "l2" {
                            activeKeyExpirations[k] = heartbeatUntil
                        }
                        syncControllerPacket60Hz()
                    }

                    stepCounter += 1
                    let nowTs = Date().timeIntervalSinceReferenceDate
                    aiDecisionTimestamps.append(nowTs)
                    aiDecisionTimestamps.removeAll { nowTs - $0 > 1.5 }
                    aiActionFPS = Double(aiDecisionTimestamps.count) / 1.5

                    if stepCounter % 6 == 0 {
                        fastLoopLatencyMs = out.roundTripMs
                        lastAppliedR2 = Int(out.r2State)
                        lastAppliedL2 = Int(out.l2State)
                        lastAppliedLX = Int(out.leftX)
                        lastAppliedLY = Int(out.leftY)
                        currentDecisionSource = "🤖 本地 ACT 30Hz（\(String(format: "%.1f", out.serverLatencyMs))ms MPS • 110ms 心跳保護）"
                        fastLoopSummary = "🤖 ACT[\(actScene)] R2=\(out.r2State) L2=\(out.l2State) LX=\(out.leftX) 鍵=\(out.activeKeyNames.sorted().joined(separator: "+"))"
                        drivingControlExplanation = "🤖 System 1 ACT 30Hz 連續操控（推論 \(String(format: "%.1f", out.serverLatencyMs))ms / RTT \(out.roundTripMs)ms）：R2=\(Int(Double(out.r2State)/2.55))% L2=\(Int(Double(out.l2State)/2.55))% LX=\(Int(Double(out.leftX)/327.67))%"
                    }
                    errorMessage = nil
                } catch is CancellationError {
                    break
                } catch {
                    errorMessage = "ACT 30Hz 連線異常：\(error.localizedDescription)"
                    actNeedsReset = true
                    try? await Task.sleep(nanoseconds: 250_000_000)
                }

                // Pace strictly to 30 Hz (33.3ms)
                let elapsed = Date().timeIntervalSinceReferenceDate - tickStart
                let remaining = max(0.0, (1.0 / 30.0) - elapsed)
                if remaining > 0.001 {
                    try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
                } else {
                    await Task.yield()
                }
                continue
            }

            // ULTRA-FAST 30–50 FPS ZERO-COPY PATH:
            // Reads DirectCVFrame computed directly on CVPixelBuffer (<0.15ms, ZERO CGImage/screenshot overhead!)
            if currentModel == "local-hsv-pid-60fps" {
                let directCV = decoder.latestDirectCV()
                guard directCV.width > 0 else {
                    try? await Task.sleep(nanoseconds: 33_000_000)
                    continue
                }
                let pidOut = minimapPID.step(cv: directCV, dt: max(0.016, currentPace))

                // Instant 30-50 FPS lockpick red sweet-spot freeze
                if cachedVisionScene == "cracking_minigame" && directCV.redGlowRatio > 0.04 {
                    if leftCrackingMode == .sweepingCW || leftCrackingMode == .sweepingCCW { leftCrackingMode = .holdingCurrentAngle }
                    if rightCrackingMode == .sweepingCW || rightCrackingMode == .sweepingCCW { rightCrackingMode = .holdingCurrentAngle }
                }

                let throttleLabel = pidOut.l2Brake > 0 ? "tap_brake" : (pidOut.r2Throttle >= 200 ? "full_gas" : "cruise_half")
                let steerLabel = pidOut.leftX < -20000 ? "hard_left" : (pidOut.leftX < -6000 ? "slight_left" : (pidOut.leftX > 20000 ? "hard_right" : (pidOut.leftX > 6000 ? "slight_right" : "straight")))

                let nowForPolicy = Date().timeIntervalSinceReferenceDate
                let effectivePolicy = (metaAgentSpeedPolicy == "stop_interact" && nowForPolicy > metaStopInteractUntil) ? "normal" : metaAgentSpeedPolicy

                let analog: DrivingPhysicsGuard.AnalogControllerOutput
                let ane = lastANE
                if cachedVisionScene == "on_foot" || cachedVisionScene == "combat" {
                    var lx: Int16 = pidOut.gpsDetected ? pidOut.leftX : 0
                    var ly: Int16 = -28000
                    // Character Centering PID on Right Stick X from ANE Human Detection!
                    var rx: Int16 = ane.characterDetected ? ane.cameraCenterRightX : 0
                    switch metaMoveDirection {
                    case "slight_left":
                        lx = -18000; ly = -26000
                    case "slight_right":
                        lx = 18000; ly = -26000
                    case "back":
                        ly = 24000
                    case "turn_cam_left":
                        rx = -22000; ly = -18000
                    case "turn_cam_right":
                        rx = 22000; ly = -18000
                    case "none":
                        if effectivePolicy == "stop_interact" { lx = 0; ly = 0 }
                    default:
                        ly = -28000
                        // Obey directional cues in Tier-3 microGoal (e.g. "走向左側SUV" -> steer left!)
                        if lx == 0 {
                            if mGoal.contains("左") || mGoal.lowercased().contains("left") {
                                lx = -18000
                            } else if mGoal.contains("右") || mGoal.lowercased().contains("right") {
                                lx = 18000
                            }
                        }
                    }
                    // ANE 3D Depth Obstacle Avoidance on foot (prevents walking straight into glass windows/walls!)
                    if ane.depthAvailable && ane.frontCollisionRisk {
                        let avoidX = Int16(max(-26000, min(26000, (ane.depthSteerBias * 26000.0).rounded())))
                        lx = avoidX != 0 ? avoidX : -22000
                        rx = avoidX != 0 ? avoidX / 2 : -14000
                        ly = -16000
                    }
                    analog = DrivingPhysicsGuard.AnalogControllerOutput(
                        r2State: 0, l2State: 0,
                        leftX: lx, leftY: ly,
                        rightX: rx, rightY: 0,
                        buttons: [], pulseTimeout: 0.22, corneringCapped: false
                    )
                } else if cachedVisionScene == "cracking_minigame" {
                    // Automatically start smooth 360° Right Stick sweep when unlocking car door / safe
                    // so the Right Stick smoothly circles 360° instead of getting stuck pointing down!
                    if leftCrackingMode == .none && rightCrackingMode == .none {
                        rightCrackingMode = .sweepingCW
                    }
                    analog = DrivingPhysicsGuard.AnalogControllerOutput(
                        r2State: 0, l2State: 0,
                        leftX: 0, leftY: 0,
                        rightX: 0, rightY: 0,
                        buttons: [], pulseTimeout: 0.22, corneringCapped: false
                    )
                } else if cachedVisionScene == "menu_or_cutscene" {
                    // PS5 MENU SKILL MODE: Stop 30 FPS fast driving loop completely and let Local Jev (d1-omni-600M, $0)
                    // navigate PS5 Home / Title / Story / Pause / Phone using dedicated Menu Skill + ANE OCR!
                    currentDecisionSource = "📋 選單模式：已暫停 30 FPS 快迴圈，改由本地 Jev (PS5 選單 Skill) 導航中"
                    fastLoopSummary = "⏸️ 選單中已暫停快迴圈 → 本地 Jev 選單 Skill 接管"
                    if let cgForMenu = decoder.latestCGImage(),
                       let menuJPEG = try? FrameCapturer.encodeJPEG(image: cgForMenu, maxDimension: 512, quality: 0.55) {
                        do {
                            let localMenuClient = GeminiDecisionsClient(apiKey: "", model: "local-d1-omni-600m")
                            let menuRes = try await localMenuClient.decideMenuWithLocalJev(
                                fullFrameJPEG: menuJPEG,
                                ocrText: lastANE.promptText,
                                targetGameTitle: skill.gameTitle,
                                stepNumber: nextStepNumber,
                                onDebugSnapshot: { [weak self] snapshot in
                                    Task { @MainActor [weak self] in
                                        self?.recordDebugSnapshot(snapshot)
                                    }
                                }
                            )
                            stepCounter += 1
                            if menuRes.inGameplay {
                                cachedVisionScene = "on_foot"
                                appendTimeline(source: "📋 本地選單Skill", detail: "偵測到已進入遊戲實戰！恢復 30 FPS 快迴圈", latencyMs: menuRes.latencyMs)
                            } else if let key = menuRes.actionKey {
                                if currentLive {
                                    activeKeyExpirations[key] = Date().addingTimeInterval(0.16)
                                    syncControllerPacket60Hz()
                                }
                                let msg = "畫面=\(menuRes.screenType) → 按 [\(key)] (\(Int(menuRes.confidence * 100))%)"
                                appendTimeline(source: "📋 本地選單Skill", detail: msg, latencyMs: menuRes.latencyMs)
                                TelemetryDatabase.shared.log(TelemetryLogEntry(
                                    source: "local_menu_skill",
                                    step: stepCounter,
                                    model: "local-d1-menu-skill",
                                    scene: "menu_or_cutscene",
                                    latencyMs: menuRes.latencyMs,
                                    buttons: key,
                                    summary: msg
                                ))
                                let ev = WebDecisionEvent(
                                    step: stepCounter,
                                    timestamp: timeFormatter.string(from: Date()),
                                    isLive: currentLive,
                                    observation: "📋 [PS5選單Skill] \(msg)",
                                    reasoning: "本地 Jev 選單導航（\(menuRes.latencyMs)ms，$0）",
                                    keys: [key],
                                    duration: 0.16,
                                    promptTokens: 0, outputTokens: 0, totalTokens: 0,
                                    stepCostUSD: 0, latencyMs: menuRes.latencyMs
                                )
                                decisions.insert(ev, at: 0)
                                if decisions.count > 60 { decisions.removeLast() }
                            } else {
                                appendTimeline(source: "📋 本地選單Skill", detail: "畫面=\(menuRes.screenType) → 等待載入/過場", latencyMs: menuRes.latencyMs)
                            }
                        } catch {
                            errorMessage = "本地選單 Skill 重試中：\(error.localizedDescription)"
                        }
                    }
                    try? await Task.sleep(nanoseconds: 350_000_000)
                    continue
                } else {
                    var tunedR2 = pidOut.r2Throttle
                    var tunedL2 = pidOut.l2Brake
                    var tunedLX = pidOut.leftX
                    // Fuse M4 ANE 3D Road Depth (DepthAnythingV2) for forward obstacle avoidance!
                    if ane.depthAvailable {
                        let depthSteer = Int16(max(-28000, min(28000, (ane.depthSteerBias * 26000.0).rounded())))
                        if ane.frontCollisionRisk {
                            tunedR2 = min(tunedR2, 85)
                            tunedL2 = max(tunedL2, 110)
                            tunedLX = depthSteer
                        } else if !pidOut.gpsDetected {
                            tunedLX = depthSteer
                        } else {
                            // Blend 70% GPS PID + 30% 3D open-road depth
                            tunedLX = Int16((Double(pidOut.leftX) * 0.70 + Double(depthSteer) * 0.30).rounded())
                        }
                    }
                    var assistLY: Int16 = stuckLowDiffSeconds >= 0.8 ? -26000 : 0
                    switch effectivePolicy {
                    case "careful":
                        tunedR2 = min(tunedR2, 130)
                    case "fast_evade":
                        tunedR2 = max(tunedR2, 225)
                    case "stop_interact":
                        tunedR2 = 0
                        tunedL2 = 0
                        assistLY = 0
                    default:
                        break
                    }
                    analog = DrivingPhysicsGuard.AnalogControllerOutput(
                        r2State: tunedR2,
                        l2State: tunedL2,
                        leftX: tunedLX,
                        leftY: assistLY,
                        rightX: ane.characterDetected ? ane.cameraCenterRightX / 2 : 0,
                        rightY: 0,
                        buttons: [],
                        pulseTimeout: 0.22,
                        corneringCapped: tunedR2 <= 145
                    )
                }

                lastThrottleChoice = throttleLabel
                lastSteerChoice = steerLabel
                if currentLive {
                    aiAnalogOutput = analog
                    aiAnalogExpiresAt = Date().addingTimeInterval(analog.pulseTimeout)
                    syncControllerPacket60Hz()
                }

                stepCounter += 1
                let nowTs = Date().timeIntervalSinceReferenceDate
                aiDecisionTimestamps.append(nowTs)
                aiDecisionTimestamps.removeAll { nowTs - $0 > 1.5 }
                let measuredFPS = Double(aiDecisionTimestamps.count) / 1.5
                let loopMs = max(1, Int(((nowTs - tickStart) * 1000).rounded()))

                // Throttle SwiftUI @Published updates to ~5 Hz (every 6th tick) so SwiftUI layout
                // NEVER throttles the 30–50 FPS controller loop down to 13 FPS!
                if stepCounter % 6 == 0 {
                    lastDirectCV = directCV
                    aiActionFPS = measuredFPS
                    fastLoopLatencyMs = loopMs
                    lastAppliedR2 = Int(analog.r2State)
                    lastAppliedL2 = Int(analog.l2State)
                    lastAppliedLX = Int(analog.leftX)
                    lastAppliedLY = Int(analog.leftY)

                    let steerPct = Int((Double(analog.leftX) / 320.0).rounded())
                    let r2Pct = Int((Double(analog.r2State) / 2.55).rounded())
                    let l2Pct = Int((Double(analog.l2State) / 2.55).rounded())
                    if cachedVisionScene == "driving" {
                        if ane.frontCollisionRisk {
                            drivingControlExplanation = "🚨 3D 碰撞預警 (正前僅 \(Int(ane.depthCenterOpen*100))%) → 減速點煞 L2=\(l2Pct)% + 往較開闊側轉向 LX=\(steerPct)%"
                        } else if pidOut.gpsDetected {
                            drivingControlExplanation = "🛣️ GPS導航 (70%, 偏角 \(String(format: "%+.2f", pidOut.nearOffset))) ＋ 3D深度 (30%, 偏角 \(String(format: "%+.2f", ane.depthSteerBias))) → 融合轉向 \(steerPct)%，油門 R2=\(r2Pct)%\(analog.corneringCapped ? " [過彎限速]" : "")"
                        } else {
                            drivingControlExplanation = "🏎️ 自由巡航：依 3D 深度最開闊方向 (L:\(Int(ane.depthLeftOpen*100))% C:\(Int(ane.depthCenterOpen*100))% R:\(Int(ane.depthRightOpen*100))%) 轉向 \(steerPct)%，油門 R2=\(r2Pct)% [策略:\(effectivePolicy)]"
                        }
                    } else {
                        drivingControlExplanation = "🚶 步行模式 [方向:\(metaMoveDirection)] → 左搖桿 L=(\(analog.leftX),\(analog.leftY))，3D障礙=\(ane.frontCollisionRisk ? "閃避中" : "暢通")，角色置中 RX=\(analog.rightX)"
                    }

                    let modeWhy = cachedVisionScene == "driving"
                        ? (ane.frontCollisionRisk ? "ANE 3D 碰撞閃避" : (pidOut.gpsDetected ? "HSV+PID 沿 GPS + ANE 3D" : "ANE 3D 找開闊道路巡航"))
                        : "步行導航 [\(metaMoveDirection)] + ANE 角色置中"
                    currentDecisionSource = "⚡ 快迴圈 \(String(format: "%.0f", measuredFPS)) FPS（\(modeWhy)）"
                    fastLoopSummary = pidOut.gpsDetected
                        ? String(format: "HSV+PID GPS=%.2f R2=%d LX=%d", pidOut.nearOffset, analog.r2State, analog.leftX)
                        : "自由巡航 R2=\(analog.r2State) L=(\(analog.leftX),\(analog.leftY)) [\(effectivePolicy)]"
                    stats = tokenTracker.record(usage: .zero, model: currentModel, latencyMs: loopMs)
                    errorMessage = nil
                }

                if stepCounter % 10 == 0 {
                    let gpsInfo = pidOut.gpsDetected
                        ? String(format: "GPS偏角=%.2f 彎度=%.2f PID=%.2f", pidOut.nearOffset, pidOut.curvature, pidOut.pidSteer)
                        : "自由巡航（未設導航點）"
                    let summaryText = "🏎️ [\(cachedVisionScene)] \(gpsInfo) • R2=\(analog.r2State) • L=(\(analog.leftX),\(analog.leftY))\(pidOut.policeAlert ? " 🚨避警察" : "")"
                    TelemetryDatabase.shared.log(TelemetryLogEntry(
                        source: "fast_loop",
                        step: stepCounter,
                        model: currentModel,
                        scene: cachedVisionScene,
                        latencyMs: loopMs,
                        r2: Int(analog.r2State),
                        l2: Int(analog.l2State),
                        leftX: Int(analog.leftX),
                        leftY: Int(analog.leftY),
                        pixelDiff: currentPixelDiff,
                        stuckSeconds: stuckLowDiffSeconds,
                        watchdogActive: isWatchdogUnstuckActive,
                        speedPolicy: metaAgentSpeedPolicy,
                        summary: summaryText
                    ))
                    let ev = WebDecisionEvent(
                        step: stepCounter,
                        timestamp: timeFormatter.string(from: Date()),
                        isLive: currentLive,
                        observation: summaryText,
                        reasoning: "原生 HSV+PID 零延遲 \(loopMs)ms（實測 \(String(format: "%.1f", aiActionFPS)) FPS）",
                        keys: [throttleLabel, steerLabel],
                        duration: analog.pulseTimeout,
                        promptTokens: 0,
                        outputTokens: 0,
                        totalTokens: 0,
                        stepCostUSD: 0,
                        latencyMs: loopMs
                    )
                    decisions.insert(ev, at: 0)
                    if decisions.count > 60 { decisions.removeLast() }
                }

                if isMetaAgentEnabled && apiKey != nil && (nowTs - lastAutoAdviceTime >= 10.0) && !isRequestingAdvice {
                    lastAutoAdviceTime = nowTs
                    requestAIAdvice()
                }

                let elapsed = Date().timeIntervalSinceReferenceDate - tickStart
                let remaining = max(0.0, currentPace - elapsed)
                if remaining > 0.001 {
                    try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
                } else {
                    await Task.yield()
                }
                continue
            }

            // FAST PATH (16–20 FPS Dual-Speed Hybrid):
            // When using Local d1-omni-600M, run <1ms Swift CV + pure-text 2-question d1-omni-600M!
            // Background vision loop handles the stitched image & 3 cognition cards asynchronously.
            if isLocal {
                let cv = VisionPreprocessor.analyzeFastCV(previous: previousFastCVCGImage, current: cgImage)
                previousFastCVCGImage = cgImage

                // Instant 30+ FPS lockpick red sweet-spot freeze!
                if cachedVisionScene == "cracking_minigame" && cv.redGlowRatio > 0.04 {
                    if leftCrackingMode == .sweepingCW || leftCrackingMode == .sweepingCCW {
                        leftCrackingMode = .holdingCurrentAngle
                    }
                    if rightCrackingMode == .sweepingCW || rightCrackingMode == .sweepingCCW {
                        rightCrackingMode = .holdingCurrentAngle
                    }
                }

                do {
                    let fastClient = GeminiDecisionsClient(apiKey: "", model: currentModel)
                    let (throttle, steer, analog, latencyMs) = try await fastClient.decideFastTextOnly(
                        cv: cv,
                        cachedScene: cachedVisionScene,
                        stuckSeconds: stuckLowDiffSeconds,
                        shortTermGoal: sGoal,
                        stepNumber: nextStepNumber,
                        onDebugSnapshot: { [weak self] snapshot in
                            Task { @MainActor [weak self] in
                                self?.recordDebugSnapshot(snapshot)
                            }
                        }
                    )

                    lastThrottleChoice = throttle
                    lastSteerChoice = steer
                    if currentLive {
                        aiAnalogOutput = analog
                        aiAnalogExpiresAt = Date().addingTimeInterval(analog.pulseTimeout)
                        syncControllerPacket60Hz()
                    }

                    stats = tokenTracker.record(usage: .zero, model: currentModel, latencyMs: latencyMs)
                    fastLoopLatencyMs = latencyMs
                    fastLoopSummary = "4-bit純文字 油門=\(throttle) 轉向=\(steer) GPS=\(cv.gpsDirectionWord)"
                    stepCounter += 1
                    errorMessage = nil

                    let nowTs = Date().timeIntervalSinceReferenceDate
                    aiDecisionTimestamps.append(nowTs)
                    aiDecisionTimestamps.removeAll { nowTs - $0 > 1.5 }
                    aiActionFPS = Double(aiDecisionTimestamps.count) / 1.5

                    // Throttle UI decision list updates to ~5 Hz so SwiftUI never lags at 30-50 FPS
                    if stepCounter % 6 == 0 {
                        let ev = WebDecisionEvent(
                            step: stepCounter,
                            timestamp: timeFormatter.string(from: Date()),
                            isLive: currentLive,
                            observation: "⚡ [\(cachedVisionScene)] GPS=\(cv.gpsDirectionWord) • 油門=\(throttle) • 轉向=\(steer)\(cv.policeAlert ? " 🚨避警察" : "")",
                            reasoning: "本地 4-bit 快通道 \(latencyMs)ms（\(String(format: "%.1f", aiActionFPS)) FPS）",
                            keys: [throttle, steer],
                            duration: analog.pulseTimeout,
                            promptTokens: 0,
                            outputTokens: 0,
                            totalTokens: 0,
                            stepCostUSD: 0,
                            latencyMs: latencyMs
                        )
                        decisions.insert(ev, at: 0)
                        if decisions.count > 60 { decisions.removeLast() }
                    }

                    if isMetaAgentEnabled && apiKey != nil && (nowTs - lastAutoAdviceTime >= 10.0) && !isRequestingAdvice {
                        lastAutoAdviceTime = nowTs
                        requestAIAdvice()
                    }

                    let elapsed = Date().timeIntervalSinceReferenceDate - tickStart
                    let remaining = max(0.0, currentPace - elapsed)
                    if remaining > 0.001 {
                        try await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
                    } else {
                        await Task.yield()
                    }
                    continue
                } catch is CancellationError {
                    break
                } catch {
                    errorMessage = "本地 d1 連線中：\(error.localizedDescription)"
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    continue
                }
            }

            // CLOUD PATH (Google Jev / Gemini Flash-Lite)
            let isJevOrLocal = currentModel.lowercased().contains("decision")
            let cloudDepthHeatmap = isJevOrLocal ? anePerceptor.latestDepthHeatmap() : nil
            let stitched = isJevOrLocal ? VisionPreprocessor.makeCompositeDrivingFrame(
                from: cgImage,
                attention: currentAttentionROI,
                scene: cachedVisionScene,
                promptDetected: lastANE.promptDetected,
                depthHeatmap: cloudDepthHeatmap,
                quality: isLocal ? 0.55 : 0.65
            ) : nil
            guard let jpegData = stitched ?? (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.55)) else {
                try? await Task.sleep(nanoseconds: 50_000_000)
                continue
            }

            let prevJPEG = previousFrameJPEG
            previousFrameJPEG = jpegData

            let telemetry = DrivingTelemetry(
                lastThrottle: lastThrottleChoice,
                lastSteer: lastSteerChoice,
                pixelDiff: currentPixelDiff,
                pixelDiffLowSeconds: stuckLowDiffSeconds,
                watchdogActive: isWatchdogUnstuckActive
            )

            do {
                let result: DecisionWithUsage
                var jevMeta: JevDecisionMetadata?

                if isJevOrLocal {
                    let fastClient = GeminiDecisionsClient(
                        apiKey: apiKey ?? "",
                        model: currentModel,
                        resolution: isLocal ? "low" : "medium"
                    )
                    let (res, meta) = try await fastClient.decideFast(
                        jpegData: jpegData,
                        previousJPEGData: prevJPEG,
                        telemetry: telemetry,
                        anePerception: lastANE,
                        directCV: decoder.latestDirectCV(),
                        isCompositeImage: stitched != nil,
                        hasDepthPanel: cloudDepthHeatmap != nil,
                        stepNumber: nextStepNumber,
                        goal: lGoal,
                        shortTermGoal: sGoal,
                        microGoal: mGoal,
                        skill: skill,
                        availableKeys: availableKeys,
                        history: currentHistory,
                        extraQuestions: activeDynamicQuestions,
                        onDebugSnapshot: { [weak self] snapshot in
                            Task { @MainActor [weak self] in
                                self?.recordDebugSnapshot(snapshot)
                            }
                        }
                    )
                    result = res
                    jevMeta = meta
                } else {
                    guard let key = apiKey else { break }
                    let client = GeminiClient(apiKey: key, model: currentModel)
                    let combinedGoal = "[\(skill.gameTitle)] 長期: \(lGoal) | 短期(不可違反): \(sGoal) | 超短期(立即執行): \(mGoal) | 規則: \(skill.compactRulesSummary)"
                    result = try await client.decideNextActionWithUsage(
                        jpegData: jpegData,
                        goal: combinedGoal,
                        availableKeys: availableKeys,
                        history: currentHistory
                    )
                }

                let clampedDuration = SafetyGuard.clampDuration(result.decision.duration)

                if let meta = jevMeta {
                    lastThrottleChoice = meta.throttleChoice
                    lastSteerChoice = meta.steerChoice
                    lastObstacleBlocked = (meta.obstacleChoice == "blocked_wall")

                    if currentLive {
                        let analog = meta.analogOutput
                        aiAnalogOutput = analog
                        // Strict Pulse Timeout (0.18s ~ 0.35s): auto-releases throttle/sticks if API lags!
                        aiAnalogExpiresAt = Date().addingTimeInterval(analog.pulseTimeout)

                        // Update persistent L/R stick cracking sweep/freeze state
                        if analog.buttons.contains("l_sweep_cw") || analog.buttons.contains("l_rotate_cw") {
                            leftCrackingMode = .sweepingCW
                        } else if analog.buttons.contains("l_hold_here") {
                            leftCrackingMode = .holdingCurrentAngle
                        } else {
                            leftCrackingMode = .none
                        }

                        if analog.buttons.contains("r_rotate_cw") {
                            rightCrackingMode = .sweepingCW
                        } else if analog.buttons.contains("r_hold_here") {
                            rightCrackingMode = .holdingCurrentAngle
                        } else {
                            rightCrackingMode = .none
                        }

                        let releaseAt = Date().addingTimeInterval(analog.pulseTimeout)
                        for k in analog.buttons where availableKeys.contains(k) {
                            activeKeyExpirations[k] = releaseAt
                        }
                        syncControllerPacket60Hz()
                    }
                } else if currentLive {
                    aiAnalogOutput = nil
                    aiAnalogExpiresAt = .distantPast
                    let validKeys = result.decision.keys.filter { availableKeys.contains($0) }
                    if !validKeys.isEmpty {
                        let releaseAt = Date().addingTimeInterval(clampedDuration)
                        for k in validKeys {
                            activeKeyExpirations[k] = releaseAt
                        }
                    }
                    syncControllerPacket60Hz()
                }

                let displayKeys = result.decision.keys

                let pricing = ModelPricing.forModel(currentModel)
                let stepCost = pricing.costUSD(for: result.usage)
                stats = tokenTracker.record(usage: result.usage, model: currentModel, latencyMs: result.latencyMs)
                lastJev = jevMeta
                stepCounter += 1

                history.append(StepRecord(
                    step: stepCounter,
                    observation: result.decision.observation,
                    keys: displayKeys,
                    duration: clampedDuration
                ))
                if history.count > 5 { history.removeFirst() }

                let ev = WebDecisionEvent(
                    step: stepCounter,
                    timestamp: timeFormatter.string(from: Date()),
                    isLive: currentLive,
                    observation: result.decision.observation,
                    reasoning: result.decision.reasoning,
                    keys: displayKeys,
                    duration: clampedDuration,
                    promptTokens: result.usage.promptTokens,
                    outputTokens: result.usage.billableOutputTokens,
                    totalTokens: result.usage.totalTokens,
                    stepCostUSD: stepCost,
                    latencyMs: result.latencyMs
                )
                decisions.insert(ev, at: 0)
                if decisions.count > 60 { decisions.removeLast() }
                errorMessage = nil

                // Measure real-time AI Action FPS over rolling 1.5s window
                let nowTs = Date().timeIntervalSinceReferenceDate
                aiDecisionTimestamps.append(nowTs)
                aiDecisionTimestamps.removeAll { nowTs - $0 > 1.5 }
                aiActionFPS = Double(aiDecisionTimestamps.count) / 1.5

                // Periodically refresh short-term micro-goal via System-2 Thinking every >= 10s (time-based so 30-50 FPS never spams!)
                if isMetaAgentEnabled && apiKey != nil && (nowTs - lastAutoAdviceTime >= 10.0) && !isRequestingAdvice {
                    lastAutoAdviceTime = nowTs
                    requestAIAdvice()
                }

                // Frame-paced sleep: hit exact 20 / 30 / 50 FPS target when local inference is faster than target period
                let elapsed = Date().timeIntervalSinceReferenceDate - tickStart
                let remaining = max(0.0, currentPace - elapsed)
                if remaining > 0.001 {
                    let nanos = UInt64((remaining * 1_000_000_000).rounded())
                    try await Task.sleep(nanoseconds: nanos)
                } else {
                    await Task.yield()
                }
            } catch is CancellationError {
                break
            } catch {
                errorMessage = error.localizedDescription
                try? await Task.sleep(nanoseconds: 800_000_000)
            }
        }
    }
}
