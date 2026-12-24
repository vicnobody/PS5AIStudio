import AppKit
import AVFoundation
import CLibChiaki
import CoreGraphics
import Foundation
import Vision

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
    @Published public var resolutionPreset: Int = {
        let saved = UserDefaults.standard.integer(forKey: "ps5_stream_resolution_preset")
        return (1...4).contains(saved) ? saved : 2
    }() // 1=360p, 2=540p (default for fast local vision), 3=720p, 4=1080p

    public static func resolutionPresetLabel(_ preset: Int) -> String {
        switch preset {
        case 1: return "360p"
        case 2: return "540p"
        case 3: return "720p"
        case 4: return "1080p"
        default: return "540p"
        }
    }

    // 4-Tier Hierarchy:
    // Long-Term (User) > Short-Term (User) > Micro-Goal (Agent Thinking auto, never violates Short-Term) > Actions (Jev)
    @Published public var longTermGoal: String
    @Published public var shortTermGoal: String
    @Published public var microGoal: String = "觀察畫面並依短期目標準備下一步"
    @Published public var microThought: String = ""
    @Published public var chatDraft: String = ""
    @Published public var pendingProposal: AIProposal?
    @Published public var isRequestingAdvice: Bool = false

    /// Simplified 4-mode engine preset (default: Pure Local integrating Swift S0 + Local Jev + Local VLM).
    @Published public var enginePreset: StudioEnginePreset = .localWorldModelV2
    public enum AIExecutionProfile: String, Equatable, Sendable {
        case localOnly
        case localWorldModelV2
        case localPlusCloud
        case cloudJevAndFlash
    }
    public var aiExecutionProfile: AIExecutionProfile {
        switch enginePreset {
        case .pureLocal: return .localOnly
        case .localWorldModelV2: return .localWorldModelV2
        case .localPlusCloud: return .localPlusCloud
        case .cloudJevFlash: return .cloudJevAndFlash
        }
    }
    @Published public var currentSituation: GameplaySituation = .roaming
    @Published public var currentSituationConfidence: Double = 0.0
    @Published public var model: String = "local-vlm-menu-only"
    @Published public var paceSeconds: Double = 0.033 // 30 FPS target (options: 50/30/20/10/4 FPS)
    @Published public var isConnected: Bool = false
    @Published public var isConnecting: Bool = false
    @Published public var isWakingPS5: Bool = false
    @Published public var isScanningPS5: Bool = false
    @Published public var isAIRunning: Bool = false
    @Published public var isLiveControl: Bool = true
    @Published public var isAudioEnabled: Bool = false
    @Published public var hudHealthPct: Int = -1
    @Published public var hudHealthBars: Int = -1          // -1 = HUD hidden, 0...3 (GTA 6 quantized bars, max 3)
    @Published public var hudHealthMaxBars: Int = 2        // 2 or 3 (max 3 bars)
    @Published public var hudHealthBarsFloat: Double = -1.0 // -1.0 = hidden, 0.0...3.0
    @Published public var hudHealthCritical: Bool = false
    @Published public var hudStaminaPct: Int = 100
    @Published public var hudWantedStars: Int = 0
    @Published public var hudEdgeThreat: String = "none"
    @Published public var hudPerception: HUDPerceptionOutput = .empty
    @Published public var activeLayerADomain: IntentDomain = .d5ExploreMove
    @Published public var activeAtomicIntent: AtomicIntentID = .walkExplore
    @Published public var invariantOverrideReason: String = ""
    @Published public var activeTriggerGateProfile: TriggerGateProfile = .onFootSafe
    @Published public var v2GoalMode: String = UserDefaults.standard.string(forKey: "ps5ai.v2GoalMode") ?? "sell_car" {
        didSet {
            if v2GoalMode != oldValue {
                UserDefaults.standard.set(v2GoalMode, forKey: "ps5ai.v2GoalMode")
            }
        }
    }
    public let intentTracer = IntentChangeTracer()
    @Published public var recentIntentEvents: [IntentChangeEvent] = []
    @Published public var intentTraceLogPath: String = ""
    @Published public var menuShopCatalog: GTA6MenuShopCatalog = GTA6MenuShopCatalog.defaultSeeded()
    @Published public var mapSearchState: VLMMapSearchProgress = VLMMapSearchProgress()
    private var mapSearchTask: Task<Void, Never>?
    // Live Cash Goal Tracker ($107,444 -> +$1,000 autonomous earn verification)
    @Published public var cashStartUSD: Int = -1
    @Published public var cashCurrentUSD: Int = -1
    @Published public var cashTargetDeltaUSD: Int = 1000
    public var cashEarnedUSD: Int { (cashStartUSD >= 0 && cashCurrentUSD >= 0) ? (cashCurrentUSD - cashStartUSD) : 0 }
    public var cashGoalReached: Bool { cashTargetDeltaUSD > 0 && cashEarnedUSD >= cashTargetDeltaUSD }
    private var pendingCashJumpUSD: Int? = nil
    private var pendingCashJumpCount: Int = 0
    private var lastCashOCRTs: TimeInterval = 0
    private var lastCashPeekAt: TimeInterval = 0
    private var lastConfirmedPoliceFlashAt: TimeInterval = 0
    // Dedicated Layer-0 "PS5 Non-Gameplay -> Return to GTA 6" Guardian Loop
    @Published public var isReturningToGTA6: Bool = false
    @Published public var guardianScreenDomain: String = PS5ScreenDomain.gta6Gameplay.rawValue
    @Published public var guardianLastAction: String = "none"
    @Published public var guardianReasonZh: String = ""
    @Published public var guardianStepCount: Int = 0
    @Published public var guardianSucceeded: Bool = false
    @Published public var guardianSteps: [PS5GuardianStepRecord] = []
    private var guardianTask: Task<Void, Never>? = nil
    private var consecutivePS5OSDetections: Int = 0
    private var lastGuardianAutoTriggerAt: TimeInterval = 0
    private var lastWatchdogSquareQTEAt: TimeInterval = 0
    private var mashSquareCooldownUntil: TimeInterval = 0
    // Bug2 obstacle-boundary detour + GPS spike filter + DepthAnythingV2 wall avoider + R1 car-value scanner
    private var robBug2Tracker = RobStoreBug2Tracker()
    private var robGPSFilter = RobStoreGPSFilter()
    private var robDepthAvoider = RobStoreDepthWallAvoider()
    private var sellCarR1Scanner = SellCarR1ScanPolicy()
    private var carTrappedTracker = CarTrappedCompoundTracker()
    private var drivingGPSBurnoutTracker = DrivingGPSBurnoutTracker()
    private let cleanSellCarController = CleanSellCarController()
    public let worldModelS0Driver = WorldModelS0Driver()
    @Published public var lastWorldModelDriverOutput: WorldModelS0Driver.Output = .empty
    // Standalone V3 Local ML World-Model pipeline (100% isolated from .pureLocal & V1 WorldModelS0Driver)
    public let worldModelV3 = WorldModelV3Pipeline()
    @Published public var v3Output: V3PipelineOutput = .empty
    @Published public var v3GoalText: String = "steal_and_sell_car"
    @Published public var isV3RolloutRecording: Bool = false
    @Published public var v3RecordedFrameCount: Int = 0
    @Published public var v3LastRunPath: String = ""
    @Published public var v3LastSummary: V3RolloutSummary? = nil
    @Published public var v3StatusText: String = "⚪ 待命（切換至 V3 模式自動載入）"
    @Published public var v3DepthPreview: CGImage? = nil
    @Published public var v3SemSegPreview: CGImage? = nil
    // V3 Single Chain-of-Thought Purity & Anti-Regression Switches (synced with GET/POST /api/v3/config)
    @Published public var v3VLMAssistEnabled: Bool = true {
        didSet { worldModelV3.vlmAssistEnabled = v3VLMAssistEnabled }
    }
    @Published public var v3VLMMapAndSellOnly: Bool = true {
        didSet { worldModelV3.vlmMapAndSellOnly = v3VLMMapAndSellOnly }
    }
    @Published public var v3IntentStageLockEnabled: Bool = true {
        didSet { worldModelV3.intentStageLockEnabled = v3IntentStageLockEnabled }
    }
    // Item 1 (Pause-to-Plan) & Item 3 (Top-Down 45° RY Polarity Switch)
    // Default Pause-to-Plan OFF for instant live driving startup (user can toggle ON anytime in Dashboard!)
    @Published public var v3PausePlanEnabled: Bool = false
    @Published public var v3PausePlanPhase: V3PauseToPlanPhase = .idle
    @Published public var v3PausePlanGoalPrompt: String = V3PausePlanStep.defaultGoalPrompt
    @Published public var v3PausePlanSteps: [V3PausePlanStep] = V3PausePlanStep.defaultSteps(for: V3PausePlanStep.defaultGoalPrompt)
    @Published public var v3InvertCameraPitchY: Bool = false {
        didSet {
            worldModelV3.setInvertCameraPitchY(v3InvertCameraPitchY)
        }
    }
    @Published public var v3RuleEntries: [V3RuleStatusEntry] = []
    /// Lightweight ~3Hz pure-CPU (`usesCPUOnly = true`, 0% GPU) OCR feed for V3 Stage 3 QTE / Stage 6 Pay 'n' Spray sell menu.
    @Published public var v3LiveOCRLines: [String] = []
    @Published public var v3LiveOCRQTEType: String = "none"
    /// Minimal Core v0.1 dual-slot JavaScriptCore FSM host (Slot 1 static guards + Slot 2 hot-reloadable QTE/task scripts, 0% Metal GPU).
    public let minimalFSM = V3MinimalFSMController()
    private var minimalFSMLastTickTs: TimeInterval = 0
    private var v3LiveOCRLoopTask: Task<Void, Never>? = nil
    private var v3PausePlanTask: Task<Void, Never>? = nil
    private var v3LastUISyncAt: TimeInterval = 0
    // On-demand GPU MLX VLM assist for V3 (0% GPU normally; wakes ONLY on `needsVLMMenuAssist` or 2x ruleLoopBreaker!)
    @Published public var v3VLMAssistInFlight: Bool = false
    private var v3VLMOverrideButtonMask: UInt32 = 0
    private var v3VLMOverrideKeyName: String = ""
    private var v3VLMOverrideUntilTs: TimeInterval = 0
    private var v3PrevS1WasInVehicle: Bool = false
    private var v3LastAutoR3RecenterAt: TimeInterval = 0
    private let fastLoopGridDriver = OccupancyGridDriver(maxSpeedKmh: 150.0)
    @Published public var lastOccupancyGridDriverOutput: OccupancyGridDriver.Output? = nil
    @Published public var liveBEVLocalPlan: DrivingCVCore.BEVLocalPlan = .empty
    @Published public var topCompassCropImage: CGImage? = nil
    private var lastBEVPlanPublishAt: TimeInterval = 0
    private var lastTopCompassCropAt: TimeInterval = 0
    private var lastCleanSellCarTickAt: TimeInterval = 0
    private var lastSellCarDropOffMapAt: TimeInterval = 0
    private var sellCarNoRouteSince: TimeInterval = 0
    // Live 3Hz bottom-left GTA 6 Turn-by-Turn HUD Banner ("左轉 40 英尺" / "右轉 18 英尺" / "左迴轉 61 英尺")
    private var lastTurnBanner: GTA6TurnBanner? = nil
    private var lastTurnBannerAt: TimeInterval = 0
    private var lastTurnBannerScanAt: TimeInterval = 0
    private var turnBannerScanInFlight: Bool = false
    private var lastDoorPromptOCR: [String] = []
    private var lastDoorPromptOCRAt: TimeInterval = 0
    private var doorPromptScanInFlight: Bool = false
    private var lastRobArrivalExitAt: TimeInterval = 0
    // VLM Store Robbery Executor State (when v2GoalMode == "rob_store" & near/inside store)
    @Published public var vlmRobberyLocation: String = "outside"
    @Published public var vlmRobberyAction: String = "none"
    @Published public var vlmRobberyButton: String = "none"
    @Published public var vlmRobberySteerX: Double = 0.0
    @Published public var vlmRobberyReasonZh: String = ""
    private var vlmRobberyUpdatedAt: TimeInterval = 0
    private var isPollingVLMRobbery: Bool = false
    private var lastRobberyWeaponDrawAt: TimeInterval = 0
    private let atomicS0Executor = AtomicS0Executor()
    private var faultInjectedV2Until: TimeInterval = 0
    private var faultInjectedStarState: WantedStarState = .none
    private var faultInjectedHeat: HeatFlags = .none
    private var faultInjectedRedZone: Bool = false
    private var faultInjectedScreenType: String = ""
    private var faultInjectedUnderFire: Bool = false
    private var faultInjectedHP: Int = -1
    private var faultInjectedInBuilding: Bool = false
    private var faultInjectedClerkPresent: Bool = false
    @Published public var acousticAlert: AcousticAlertSnapshot = .quiet
    @Published public var liveCarGyroYawDeg: Double = 0.0
    @Published public var liveTurnSignal: Int = 0
    @Published public var liveHornActive: Bool = false
    @Published public var liveRearAnchored: Bool = false
    private let audioPlayer = NativeAudioPlayer(enabled: false)

    @Published public var streamFPS: Int = 0
    @Published public var renderFPS: Int = 0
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
    @Published public var lastMetaVLMSnapshot: JevDebugSnapshot? = nil
    @Published public var metaVLMDebugHistory: [JevDebugSnapshot] = []
    @Published public var isMetaAgentEnabled: Bool = true {
        didSet {
            if !isMetaAgentEnabled {
                metaAgentLoopTask?.cancel()
                metaAgentLoopTask = nil
                if enginePreset != .pureLocal {
                    localMetaVLMLoopTask?.cancel()
                    localMetaVLMLoopTask = nil
                    microGoal = ""
                }
                metaAgentSpeedPolicy = "normal"
                metaMoveDirection = "forward"
                metaSceneAuthorityUntil = 0
                metaStopInteractUntil = 0
                currentAttentionROI = .auto
                if enginePreset != .pureLocal || !isLocalMetaVLMEnabled {
                    microThought = "🧠 Meta 已暫停（歷史紀錄保留，已停止注入微目標）"
                }
            } else if isAIRunning {
                if apiKey != nil && enginePreset.allowsCloud && metaAgentLoopTask == nil {
                    activeDynamicQuestions = DynamicJevQuestion.defaultGTA6Pack
                    metaAgentLoopTask = Task { [weak self] in
                        await self?.runGoogleMetaAgentLoop()
                    }
                } else if shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                    localMetaVLMLoopTask = Task { [weak self] in
                        await self?.runLocalMetaVLMLoop()
                    }
                }
            }
        }
    }
    @Published public var metaAgentIntervalSeconds: Double = 5.0
    /// Strict rate-limit ceiling (minimum seconds between Cloud API queries when Cloud is enabled).
    @Published public var cloudMinIntervalSeconds: Double = 10.0 {
        didSet {
            UserDefaults.standard.set(cloudMinIntervalSeconds, forKey: "ps5_cloud_min_interval_sec")
        }
    }
    @Published public var lastCloudAuditSummary: String = ""
    @Published public var alignedDebugFrames: [AlignedDebugFrameEntry] = []

    // Local Generative VLM (MLX Qwen2.5-VL-3B etc.) for $0 local observation & Meta microGoal
    public static let defaultLocalMetaVLMModelID = "mlx-community/Qwen2.5-VL-3B-Instruct-6bit"
    private static let localMetaVLMDefaultsKey = "ps5_local_meta_vlm_model_id"
    @Published public var localMetaVLMModelID: String {
        didSet {
            UserDefaults.standard.set(localMetaVLMModelID, forKey: Self.localMetaVLMDefaultsKey)
            if !isLocalMetaVLMEnabled {
                localMetaVLMLoopTask?.cancel()
                localMetaVLMLoopTask = nil
                localMetaVLMStatus = "已關閉"
                if enginePreset == .pureLocal {
                    microGoal = ""
                }
            } else {
                if localMetaVLMStatus == "已關閉" {
                    localMetaVLMStatus = "待命"
                }
                if isAIRunning && shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                    localMetaVLMLoopTask = Task { [weak self] in
                        guard let self else { return }
                        if !self.vlmMenuOnlyGateEnabled {
                            _ = await self.ensureLocalJevOnline(forceRestart: false)
                        }
                        await self.runLocalMetaVLMLoop()
                    }
                }
            }
        }
    }
    @Published public var availableLocalMetaVLMs: [String] = []
    @Published public var localMetaVLMStatus: String = "💤 休眠中（僅進選單才開啟 VLM）"
    /// Strict user rule: VLM ONLY wakes up inside menus (pause/map/shop/PS5 system menu), staying 100% idle during 3D walking/driving!
    @Published public var vlmMenuOnlyGateEnabled: Bool = true
    @Published public var localMetaObservation: String = ""
    @Published public var localMetaLatencyMs: Double = 0
    @Published public var localMetaVLMIntervalSeconds: Double = 5.0 {
        didSet {
            UserDefaults.standard.set(localMetaVLMIntervalSeconds, forKey: "ps5_local_meta_vlm_interval")
        }
    }
    // System 2 Deliberator (Local text-only progress/stuck monitor + Cloud gemini-3.8-flash rescue)
    @Published public var system2State: System2State = .idle
    @Published public var system2History: [System2State] = []
    private var previousLocalVLMFrame: CGImage?

    public var isLocalMetaVLMEnabled: Bool {
        localMetaVLMModelID != "disabled" && !localMetaVLMModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var shouldRunLocalMetaVLM: Bool {
        guard isLocalMetaVLMEnabled else { return false }
        switch enginePreset {
        case .pureLocal, .localPlusCloud:
            return true
        case .cloudJevFlash, .localWorldModelV2:
            return false
        }
    }

    /// Effective microGoal passed to decideFast: active in `.pureLocal` when Local VLM is enabled,
    /// or in cloud modes when `isMetaAgentEnabled` is true. Returns nil otherwise so no stale MICRO= is sent.
    public var activeMicroGoal: String? {
        let trimmed = microGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        switch enginePreset {
        case .pureLocal:
            return isLocalMetaVLMEnabled ? trimmed : nil
        case .localWorldModelV2:
            return nil
        case .localPlusCloud, .cloudJevFlash:
            return isMetaAgentEnabled ? trimmed : nil
        }
    }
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
    @Published public var localJevHealthStatus: String = "⚪ 未檢查"
    @Published public var localJevTurboMode: Bool = false
    @Published public var isRecoveringLocalJev: Bool = false

    // MARK: - Decision Tree Trace Logger & Non-Live Shadow Prediction Mode
    public let decisionTraceLogger = DecisionTraceLogger()
    @Published public var isShadowPredictionEnabled: Bool = false
    @Published public var decisionTraceCount: Int = 0
    @Published public var decisionTraceFilePath: String = ""
    @Published public var shadowPredictedAction: ControllerActionSnapshot = ControllerActionSnapshot()
    @Published public var latestHumanAction: ControllerActionSnapshot = ControllerActionSnapshot(connected: false)
    @Published public var lastShadowDiff: ShadowActionDiff? = nil
    @Published public var shadowSampleCount: Int = 0
    @Published public var shadowAverageMatchPct: Double = 100.0
    @Published public var shadowTopDivergences: [(tag: String, count: Int)] = []
    @Published public var shadowStatusText: String = "待命（連線 PS5 後自動啟動）"
    @Published public var isRunningCausalEval: Bool = false
    @Published public var causalEvalStatus: String = "🔬 因果評測就緒"

    // MARK: - Auto-Waypoint Mission Queue & Arrival Tracker (Touchpad -> Pan -> Cross -> Circle -> Arrive -> Next)
    public struct MissionWaypoint: Sendable {
        public let name: String
        public let panX: Int16
        public let panY: Int16
    }
    public static let defaultMissionWaypoints: [MissionWaypoint] = [
        MissionWaypoint(name: "北向主幹道檢查點", panX: 0, panY: -22000),
        MissionWaypoint(name: "東北商業區廣場", panX: 22000, panY: -14000),
        MissionWaypoint(name: "東南濱海大道", panX: 24000, panY: 14000),
        MissionWaypoint(name: "西南街區路口", panX: -24000, panY: 14000),
        MissionWaypoint(name: "西北高架交流道", panX: -22000, panY: -14000)
    ]
    @Published public var autoWaypointHabitEnabled: Bool = true {
        didSet {
            UserDefaults.standard.set(autoWaypointHabitEnabled, forKey: "ps5_auto_waypoint_habit")
        }
    }
    @Published public var isSettingMapWaypoint: Bool = false
    @Published public var hasActiveGPSRoute: Bool = false
    @Published public var noGPSRouteSeconds: Double = 0.0
    @Published public var currentMissionIndex: Int = 0
    @Published public var currentMissionWaypointName: String = "北向主幹道檢查點"
    @Published public var completedWaypoints: [String] = []
    @Published public var missionElapsedSeconds: Double = 0.0

    // MARK: - Timed Verifiable Curriculum Ladder (Small Goal -> Verify -> Fail? Pause & Debug : Pass? Level Up!)
    @Published public var curriculumLevel: Int = 1 // 1..5
    @Published public var curriculumTitle: String = "🎯 L1 起步與安全移動（連續移動 ≥ 3s、零步行誤開槍）"
    @Published public var curriculumProgressText: String = "移動 0.0/3.0s • 剩餘 25s"
    @Published public var curriculumElapsedSeconds: Double = 0.0
    @Published public var curriculumTimeoutSeconds: Double = 25.0
    @Published public var curriculumPassedHistory: [String] = []
    @Published public var curriculumLastFailureReport: String = ""
    @Published public var curriculumAutoPauseOnFail: Bool = false // NEVER auto-stop AI on timeout — log debug & keep playing!
    private var curriculumLevelStartTime: TimeInterval = 0
    private var curriculumMoveSeconds: Double = 0.0
    private var curriculumRouteMoveSeconds: Double = 0.0
    private var curriculumDrivingMoveSeconds: Double = 0.0
    private var curriculumOnFootR2Violations: Int = 0

    private var missionStartTime: TimeInterval = 0
    private var waypointRouteEverSeen: Bool = false
    private var waypointNearTicks: Int = 0
    private var waypointMoveSeconds: Double = 0.0
    private var waypointMinDestDist: Double = 1.0
    private var waypointMissingRouteTicks: Int = 0
    private var lastAutoEnterCarTriangleTime: TimeInterval = 0
    private var lastAutoWaypointTriggerTime: TimeInterval = 0
    private var lastGPSHabitTickTime: TimeInterval = 0
    private var waypointMacroTask: Task<Void, Never>?
    private var waypointDirectionIndex: Int = 0
    private var shadowPredictionTask: Task<Void, Never>?
    private var shadowMatchSum: Double = 0.0
    private var shadowDivergenceCounts: [String: Int] = [:]
    private var lastLiveTraceLogTime: TimeInterval = 0
    private var lastHudSyncAt: TimeInterval = 0
    private var lastAudioHudSyncAt: TimeInterval = 0
    public let computeProfiler = ComputeTimelineProfiler()
    let resourceSampler = SystemResourceSampler()
    @Published public var isMiniTraceExpanded: Bool = true
    @Published public var isTraceDebuggerOpen: Bool = false
    @Published public var isManualTracePaused: Bool = false
    private var webComputeProfilingLeaseUntil: TimeInterval = 0
    private let v3InferQueue = DispatchQueue(label: "ps5.v3.infer", qos: .userInteractive)
    private final class V3EventFrameGate: @unchecked Sendable {
        let lock = NSLock()
        var handlerAttached: Bool = false
        var latestSeq: UInt64 = 0
        var latestPB: CVPixelBuffer? = nil
        var lastDispatchedSeq: UInt64 = 0
        var inFlight: Bool = false
        var autoRunActive: Bool = false
        var passivePreviewOnly: Bool = false
        var projDir: String = ""
        var explicitQTE: String = ""
        var latestMinimapVisible: Bool = false
        var mapSearchRunning: Bool = false
        var payNSpraySellMenu: Bool = false
        var isKeyClonerDoorMenu: Bool = false
        var isLockedDoorPrompt: Bool = false
        var isHoodOrTrunkPrompt: Bool = false
        var isPassengerSeatPrompt: Bool = false
    }
    private let v3FrameGate = V3EventFrameGate()

    private func attachV3H264FrameHandler(force: Bool = false) {
        let alreadyAttached = v3FrameGate.lock.withLock { () -> Bool in
            if !force && v3FrameGate.handlerAttached { return true }
            v3FrameGate.handlerAttached = true
            return false
        }
        guard !alreadyAttached else { return }
        let gate = v3FrameGate
        let dec = decoder
        let wmRef = worldModelV3
        let profRef = computeProfiler
        let queueRef = v3InferQueue
        decoder.setDecodedPixelBufferHandler { pb in
            gate.lock.withLock {
                gate.latestSeq &+= 1
                gate.latestPB = pb
            }
            Self.kickV3EventInference(gate: gate, decoder: dec, wm: wmRef, profiler: profRef, queue: queueRef)
        }
    }

    private func detachV3H264FrameHandler() {
        let wasAttached = v3FrameGate.lock.withLock { () -> Bool in
            v3FrameGate.autoRunActive = false
            v3FrameGate.latestPB = nil
            if !v3FrameGate.handlerAttached { return false }
            v3FrameGate.handlerAttached = false
            return true
        }
        if wasAttached {
            decoder.setDecodedPixelBufferHandler(nil)
        }
    }

    nonisolated private static func kickV3EventInference(
        gate: V3EventFrameGate,
        decoder dec: H264HardwareDecoder,
        wm wmRef: WorldModelV3Pipeline,
        profiler profRef: ComputeTimelineProfiler,
        queue queueRef: DispatchQueue
    ) {
        let shouldStart: Bool = gate.lock.withLock {
            guard gate.autoRunActive, !gate.inFlight, gate.latestPB != nil, gate.latestSeq != gate.lastDispatchedSeq else {
                return false
            }
            gate.inFlight = true
            return true
        }
        guard shouldStart else { return }
        queueRef.async {
            while true {
                let job: (pb: CVPixelBuffer, seq: UInt64, passive: Bool, projDir: String, explicitQTE: String, mapSearchRunning: Bool, payNSpraySellMenu: Bool, isKeyClonerDoorMenu: Bool, isLockedDoorPrompt: Bool, isHoodOrTrunkPrompt: Bool, isPassengerSeatPrompt: Bool)? = gate.lock.withLock {
                    guard gate.autoRunActive, let pb = gate.latestPB, gate.latestSeq != gate.lastDispatchedSeq else {
                        gate.inFlight = false
                        return nil
                    }
                    let seq = gate.latestSeq
                    gate.lastDispatchedSeq = seq
                    return (
                        pb, seq, gate.passivePreviewOnly, gate.projDir, gate.explicitQTE,
                        gate.mapSearchRunning, gate.payNSpraySellMenu,
                        gate.isKeyClonerDoorMenu, gate.isLockedDoorPrompt,
                        gate.isHoodOrTrunkPrompt, gate.isPassengerSeatPrompt
                    )
                }
                guard let job else { break }

                let nowTs = Date().timeIntervalSinceReferenceDate
                let liveCV = dec.latestDirectCV()
                // Strictly rely ONLY on genuine minimap interior signals (white player arrow OR GPS route line)!
                // Do NOT trust `compassHeadingDeg`/`compassCardinal` (white UI text like "8/9" or grass glare fakes them!).
                let minimapVisible = liveCV.purePursuitArrowDetected || liveCV.gpsDetected
                gate.lock.withLock { gate.latestMinimapVisible = minimapVisible }
                let detectedQTE: String = {
                    if job.explicitQTE != "none" && !job.explicitQTE.isEmpty {
                        if job.explicitQTE == "key_cloner" && job.isKeyClonerDoorMenu {
                            return ""
                        }
                        return job.explicitQTE
                    }
                    if liveCV.squarePinkRatio >= 0.008 {
                        return "mash_square"
                    }
                    if liveCV.redGlowRatio > 0.015 {
                        return "lockpick_r"
                    }
                    return ""
                }()
                let cvPausedMenu = !minimapVisible && liveCV.isSlowMoDesaturated && liveCV.pixelDiff < 0.001
                let liveNavSteer: Double? = {
                    if liveCV.purePursuitDetected {
                        return max(-1.0, min(1.0, liveCV.purePursuitSteer))
                    }
                    if liveCV.gpsDetected {
                        return max(-1.0, min(1.0, liveCV.nearOffset * 0.72 + liveCV.farOffset * 0.28))
                    }
                    return nil
                }()
                let hasMarkedSpray = wmRef.isSprayShopMarked(nowTs: nowTs)
                let ruleHints = V3RuleHints(
                    redGlowRatio: liveCV.redGlowRatio,
                    activeQTEType: detectedQTE,
                    minimapVisible: minimapVisible,
                    cvIsPausedMenu: cvPausedMenu,
                    gpsDetected: liveCV.purePursuitDetected || liveCV.gpsDetected,
                    navSteer: liveNavSteer,
                    hasMarkedSprayShop: hasMarkedSpray,
                    isMapSearchRunning: job.mapSearchRunning,
                    isPayNSpraySellMenu: job.payNSpraySellMenu,
                    isKeyClonerDoorMenu: job.isKeyClonerDoorMenu,
                    isLockedDoorPrompt: job.isLockedDoorPrompt,
                    isHoodOrTrunkPrompt: job.isHoodOrTrunkPrompt,
                    isPassengerSeatPrompt: job.isPassengerSeatPrompt
                )

                let stepT0 = CFAbsoluteTimeGetCurrent()
                let stepOut = wmRef.step(
                    pixelBuffer: job.pb,
                    nowTs: nowTs,
                    navHint: liveNavSteer,
                    humanTakeover: job.passive,
                    projectDir: job.projDir,
                    ruleHints: ruleHints,
                    frameId: job.seq
                )
                let stepWallMs = (CFAbsoluteTimeGetCurrent() - stepT0) * 1000.0
                if stepOut.valid {
                    let visMs = max(0.4, stepOut.s1.visionMs)
                    let wmMs = max(0.3, stepOut.s0.wmMs)
                    let cpuPostMs = max(0.4, min(25.0, stepWallMs - (visMs + wmMs)))
                    profRef.record(lane: "ANE", task: "V3 Vision", durationMs: visMs)
                    profRef.record(lane: "ANE", task: "V3 WorldModel", durationMs: wmMs)
                    profRef.record(lane: "CPU", task: "V3 S0+FSM", durationMs: cpuPostMs)
                    profRef.tickBlock("v3_vision")
                    profRef.tickBlock("v3_s1")
                    profRef.tickBlock("v3_s2")
                    profRef.tickBlock("v3_wm")
                    profRef.tickBlock("v3_fsm")
                    profRef.tickBlock("arbiter")
                    if stepOut.s1.qte != .none { profRef.tickBlock("v3_qte") }
                    if stepOut.safetyBrakeActive { profRef.tickBlock("v3_brake") }
                    if stepOut.needsVLMMenuAssist { profRef.tickBlock("v3_vlm") }
                    if stepOut.s1.state == .inVehicle {
                        profRef.tickBlock("br_driving")
                    } else {
                        profRef.tickBlock("br_onfoot")
                    }
                }
            }
        }
    }

    public func touchWebComputeProfilingLease(seconds: Double = 20.0) {
        let now = Date().timeIntervalSinceReferenceDate
        let wasExpired = (now >= webComputeProfilingLeaseUntil)
        webComputeProfilingLeaseUntil = max(webComputeProfilingLeaseUntil, now + seconds)
        if wasExpired || !computeProfiler.isProfilingEnabled() {
            syncTraceProfilingState()
        }
    }

    public func setMiniTraceExpanded(_ expanded: Bool) {
        isMiniTraceExpanded = expanded
        syncTraceProfilingState()
    }

    public func setTraceDebuggerOpen(_ open: Bool) {
        isTraceDebuggerOpen = open
        syncTraceProfilingState()
    }

    public func toggleManualTracePause() {
        isManualTracePaused.toggle()
        syncTraceProfilingState()
    }

    public func syncTraceProfilingState() {
        let webLeaseActive = Date().timeIntervalSinceReferenceDate < webComputeProfilingLeaseUntil
        let v3Live = (enginePreset == .localWorldModelV2 && isConnected)
        let shouldProfile = !isManualTracePaused && (isMiniTraceExpanded || isTraceDebuggerOpen || webLeaseActive || v3Live)
        computeProfiler.setProfilingEnabled(shouldProfile, clearHistory: false)
        if shouldProfile {
            resourceSampler.start(model: self)
        } else {
            resourceSampler.stop()
        }
    }

    // Unified Local Model Center (DepthAnythingV2 + YOLO11n + Local Jev MLX d1-omni-600M)
    @Published public var selectedLocalModelID: String = "LiquidAI/d1-omni-600M-MLX-8bit"
    @Published public var installedLocalModelName: String = ""
    @Published public var isLocalModelInstalled: Bool = false
    @Published public var isDepthModelInstalled: Bool = false
    @Published public var isDepthModelLoaded: Bool = false
    @Published public var isYoloModelInstalled: Bool = false
    @Published public var isYoloModelLoaded: Bool = false
    @Published public var isLocalModelInstalling: Bool = false
    @Published public var installingModelTarget: String = ""
    @Published public var localModelInstallLog: String = ""
    @Published public var isLocalModelServerOnline: Bool = false

    // Multi-Branch Mode Router, Safety Arbiter, R2 Safety Gate & Adaptive Perception Hz
    @Published public var activeBranch: AgentBranch = .onFootCV
    @Published public var lockedBranchID: String = "auto" // "auto" or AgentBranch.rawValue
    @Published public var activeBranchOutputSummary: String = "待命中"
    @Published public var lastBranchOutput: BranchOutput?
    @Published public var lastArbitratedPacket: ArbitratedControllerPacket?
    @Published public var r2GateBlocked: Bool = false
    @Published public var r2GateReason: String = "🔒 步行保護就緒（未確認載具鎖定 R2/L2）"
    @Published public var drivingEvidenceScore: Double = 0.0
    @Published public var tuningState: AITuningState = AITuningState()
    @Published public var moduleToggles: ModuleToggleConfig = ModuleToggleConfig()
    @Published public var latestCloudActionChunk: CloudActionChunk? = nil
    @Published public var cloudActionLatencyMs: Int = 0
    @Published public var isPausedForVLM: Bool = false
    @Published public var pauseForVLMStatus: String = ""
    @Published public var cameraRecenterStatus: String = "朝前對齊"
    @Published public var cameraRecenterCount: Int = 0
    @Published public var lastCameraRecenterSucceeded: Bool? = nil
    private var recentKeyframesForVLM: [CGImage] = []
    private var lastKeyframeSampleAt: TimeInterval = 0
    private var lastPauseForVLMAt: TimeInterval = 0
    private var lastDoubleTapR3At: TimeInterval = 0
    private let cameraRecenterPolicy = CameraRecenterPolicy()
    private var cloudActionChunkLoopTask: Task<Void, Never>?
    private var cloudEmaSteer: Double = 0.0
    private var cloudEmaThrottle: Double = 0.0
    private var cloudEmaBrake: Double = 0.0
    @Published public var needsAITuningAttention: Bool = false
    @Published public var isRecordingProofVideo: Bool = false
    @Published public var proofRecordingElapsedSec: Int = 0
    @Published public var proofRecordingMaxSec: Int = 20
    @Published public var autoRecordProofOnStartAI: Bool = true
    @Published public var curriculumElapsedSec: Double = 0.0
    @Published public var curriculumProgressPct: Int = 0
    @Published public var curriculumStatusText: String = "待命（選好關卡後按開始 AI 計時）"
    private let proofRecorder = AITuningProofRecorder()
    private var proofRecordTask: Task<Void, Never>?
    private var activeProofFilename: String?
    private var curriculumRunStartTime: TimeInterval = 0
    private var curriculumLastTickTime: TimeInterval = 0
    private var curriculumProgressAcc: Double = 0.0
    private var curriculumSubPhase: Int = 0
    private var curriculumLastInteractAt: TimeInterval = 0
    private var curriculumInteractAttemptCount: Int = 0
    private var curriculumLastTriangleAt: TimeInterval = 0
    private var curriculumDoorAnimUntil: TimeInterval = 0
    private var wedgedVehicleExitUntil: TimeInterval = 0
    private var lastMapMenuExitCircleAt: TimeInterval = 0
    private var curriculumPromptFirstSeenAt: TimeInterval = 0
    private var curriculumPromptActionStage: Int = 0
    private var curriculumLastSeatedAt: TimeInterval = 0
    private var curriculumDriveStallAcc: Double = 0.0
    private var curriculumTotalVehicleStallAcc: Double = 0.0
    private var curriculumEngineStarted: Bool = false
    private var curriculumEngineMoveAcc: Double = 0.0
    private var curriculumNoCharStaticAcc: Double = 0.0
    private var curriculumOnFootConfirmAcc: Double = 0.0
    private var onFootNoCarAcc: Double = 0.0
    private var curriculumLastCarSeenAt: TimeInterval = 0
    private var curriculumLastCarErrX: Double = 0.0
    private var curriculumLastCarW: Double = 0.0
    private var curriculumCompleted: Bool = false
    private var curriculumTelemetryRing: [(ts: TimeInterval, line: String)] = []
    private var curriculumLastTelemetrySampleAt: TimeInterval = 0
    private var carApproachTrackStartAt: TimeInterval = 0
    private var carApproachStartW: Double = 0.0
    private var carApproachBestW: Double = 0.0
    private var carApproachLastCx: Double = 0.5
    private var blacklistedCarSectors: [(cx: Double, expiresAt: TimeInterval)] = []
    private var pendingAutoArchiveSummary: (result: String, status: String, level: String, timeSec: Double, needsVisualJudge: Bool, telemetryLines: [String])? = nil
    @Published public var perceptionBudget: PerceptionBudget = .initialNormal
    private let branchRouter = BranchModeRouter(hysteresisFrames: 3)
    private let safetyArbiter = SafetyArbiter()
    private var lastDrivingLatched: Bool = false
    private var cutsceneEnteredAt: TimeInterval = 0
    private var lastIdleCameraWakeAt: TimeInterval = 0
    private var idleCameraWakeUntil: TimeInterval = 0
    private var lastVaultSquareTapAt: TimeInterval = 0
    private var lastS0RouteHeadingErr: Double? = nil
    private let perceptionScheduler = AdaptivePerceptionScheduler()
    private var lastFreshVisionSceneTime: TimeInterval = 0
    private var lastConfirmedDrivingTime: TimeInterval = 0
    private var lastScanRequestTime: TimeInterval = 0

    /// Multi-signal weighted Vehicle vs On-Foot evaluator with asymmetric hysteresis.
    /// Returns (score in -1.5...1.5, confirmedDriving, concise evidence summary).
    public func evaluateVehicleSafetyEvidence() -> (score: Double, confirmedDriving: Bool, summary: String) {
        var gi = VehicleGateInputs()
        gi.lockedBranchID = lockedBranchID
        gi.nowTs = Date().timeIntervalSinceReferenceDate
        let liveCVNow = decoder.latestDirectCV()
        gi.redGlowRatio = liveCVNow.redGlowRatio
        gi.squarePinkRatio = liveCVNow.squarePinkRatio
        gi.curriculumEngineStarted = curriculumEngineStarted
        gi.curriculumLastSeatedAt = curriculumLastSeatedAt
        gi.isQTEActive = isQTEActive
        gi.leftCrackingActive = leftCrackingMode != .none
        gi.rightCrackingActive = rightCrackingMode != .none
        gi.cachedVisionScene = cachedVisionScene
        gi.lastANE = lastANE
        gi.localMetaObservation = localMetaObservation + " " + microThought + " " + lastMetaHandling
        gi.lastFreshVisionSceneTime = lastFreshVisionSceneTime
        gi.lastJev = lastJev.map { VehicleGateJev(sceneState: $0.sceneState, routeChoice: $0.routeChoice) }
        gi.swiftS0Mode = swiftS0Mode
        gi.swiftS0ModeConf = swiftS0ModeConf
        gi.currentSituation = currentSituation
        gi.lastDrivingLatched = lastDrivingLatched
        gi.lastConfirmedDrivingTime = lastConfirmedDrivingTime
        gi.latestSwiftS0MotionEnergy = latestSwiftS0MotionEnergy
        gi.moduleToggles = moduleToggles
        return VehicleSafetyGate.evaluate(gi)
    }

    @Published public var fsdLiveHUDEnabled: Bool = false

    public func setFSDLiveHUDEnabled(_ enabled: Bool) {
        if fsdLiveHUDEnabled == enabled { return }
        fsdLiveHUDEnabled = enabled
        if enabled {
            decoder.setAIExtractionEnabled(true)
            if enginePreset != .localWorldModelV2 {
                anePerceptor.ensureModelsLoadedAsync(
                    loadDepth: moduleToggles.enableDepthAnything,
                    loadYolo: moduleToggles.enableYOLO
                ) { [weak self] in
                    Task { @MainActor in self?.refreshLocalModelStatus() }
                }
                if aneLoopTask == nil {
                    aneLoopTask = Task { [weak self] in
                        await self?.runANEPerceptionLoop()
                    }
                }
            }
        } else if !isAIRunning && !isRecordingEpisode && !isShadowPredictionEnabled && !isHumanTakingOver && !physicalControllerConnected {
            aneLoopTask?.cancel()
            aneLoopTask = nil
            if !isRecordingProofVideo {
                decoder.setAIExtractionEnabled(false)
            }
        }
    }

    public var liveIntentTargetLock: IntentTargetLock {
        MultiTileVisionEncoder.resolveIntentTarget(
            goalMode: v2GoalMode,
            atomicIntent: activeAtomicIntent.rawValue,
            shortTermGoal: shortTermGoal,
            multiTile: lastANE.multiTileVision,
            yoloObjects: lastANE.detectedObjects,
            fsdObstacles: lastANE.fsd.obstacles
        )
    }

    /// Decoupled, UI-ready BEV snapshot (`CoreContracts`) consumed by SwiftUI / Web UI without perception coupling.
    public var bevRenderSnapshot: BEVRenderSnapshot {
        let menuSuppressed = isPausedForVLM
            || activeBranch == .menuOCR
            || lastANE.cvMode == "menu_or_cutscene"
            || lastANE.cvMode == "menu_cv"
            || lastANE.multiTileVision.menuDetected
        return BEVSnapshotBuilder.build(
            ane: lastANE,
            cv: lastDirectCV,
            target: liveIntentTargetLock,
            leftStickX: leftStickX,
            isMenuSuppressed: menuSuppressed
        )
    }

    public var isConfirmedDriving: Bool {
        evaluateVehicleSafetyEvidence().confirmedDriving
    }

    /// Authoritative Menu-Intent VLM-Only Isolation:
    /// When true, ONLY VLM (`performVLMMenuNavigation` / `startVLMMapSearch` / `startReturnToGTA6`)
    /// is permitted to read the screen and press menu buttons; ALL other AI feedback & controllers
    /// (Jev, S0, UnifiedS0FSM, CleanSellCar, QTE, YOLO/Depth reflexes, analog sticks/triggers) are ignored.
    public var isMenuIntentVLMOnlyActive: Bool {
        let nowTs = Date().timeIntervalSinceReferenceDate
        let vlmFresh = localMetaUpdatedAt > 0 && (nowTs - localMetaUpdatedAt) <= 10.0
        // Do NOT feed minimap-triggered multiTile.menuDetected into full-screen menu isolation!
        // Rely on real Menu/Store OCR, active VLM macros, fresh VLM scene, and explicit Layer-A `.d1MenuMap`.
        return MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
            activeDomain: activeLayerADomain,
            activeBranchIsMenu: activeBranch == .menuOCR,
            mapSearchRunning: mapSearchState.isRunning,
            settingWaypoint: isSettingMapWaypoint,
            returningToGTA6: isReturningToGTA6,
            ocrLines: lastANE.allOCRTexts,
            vlmSceneState: localMetaSceneState,
            vlmSceneFresh: vlmFresh
        )
    }

    public var missingLocalModelCount: Int {
        var missing = 0
        if !isDepthModelInstalled { missing += 1 }
        if !isYoloModelInstalled { missing += 1 }
        if !isLocalModelInstalled { missing += 1 }
        return missing
    }

    public func resolvedProjectDir() -> String {
        if let dir = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String, !dir.isEmpty {
            return dir
        }
        return FileManager.default.currentDirectoryPath
    }

    public func refreshLocalModelStatus() {
        let fm = FileManager.default
        let root = resolvedProjectDir()
        let venvPy = "\(root)/local_d1/.venv/bin/python"
        let manifestPath = "\(root)/local_d1/installed_model.json"
        let hasVenv = fm.isExecutableFile(atPath: venvPy)

        var foundModel = ""
        if let data = fm.contents(atPath: manifestPath),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let mid = obj["model_id"] as? String {
            foundModel = mid
        }
        self.isLocalModelInstalled = hasVenv && !foundModel.isEmpty
        self.installedLocalModelName = foundModel

        self.isDepthModelInstalled = fm.fileExists(atPath: ANEPerceptor.defaultDepthModelPath)
            || fm.fileExists(atPath: ANEPerceptor.compiledDepthModelPath)
        self.isDepthModelLoaded = anePerceptor.hasDepthModel

        self.isYoloModelInstalled = fm.fileExists(atPath: ANEPerceptor.defaultYoloModelPath)
            || fm.fileExists(atPath: ANEPerceptor.compiledYoloModelPath)
        self.isYoloModelLoaded = anePerceptor.hasYoloModel

        Task { [weak self] in
            guard let self else { return }
            let online = await self.pingLocalJevHealth(timeoutSeconds: 1.5)
            self.isLocalModelServerOnline = online
            if online && self.missingLocalModelCount == 0 {
                self.localJevHealthStatus = "🟢 本地模型就緒（VLM + 3D + YOLO）"
            } else if online {
                self.localJevHealthStatus = "🟡 選單 VLM 在線（尚缺 \(self.missingLocalModelCount) 個模型）"
            } else if self.missingLocalModelCount == 0 {
                self.localJevHealthStatus = "🟡 模型已全安裝（待啟動選單 VLM）"
            } else {
                self.localJevHealthStatus = "⚪ 尚缺 \(self.missingLocalModelCount) 個本機模型"
            }
        }
    }

    public func installLocalModelTarget(_ target: String) {
        guard !isLocalModelInstalling else { return }
        let root = resolvedProjectDir()
        let scriptPath = "\(root)/scripts/install_models.sh"
        let modelID = selectedLocalModelID

        isLocalModelInstalling = true
        installingModelTarget = target
        let labelMap = ["all": "全部本機模型", "depth": "DepthAnythingV2 3D", "yolo": "YOLO11n", "jev": "本地 Jev (\(modelID))"]
        let displayLabel = labelMap[target] ?? target
        localModelInstallLog = "⬇️ 開始下載並安裝：\(displayLabel)...\n"
        localJevHealthStatus = "⬇️ 安裝中：\(displayLabel)..."
        statusMessage = "⬇️ 正在下載安裝 \(displayLabel)..."

        Task.detached(priority: .userInitiated) { [weak self] in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
            proc.arguments = [scriptPath, target, modelID]
            proc.currentDirectoryURL = URL(fileURLWithPath: root)

            var env = ProcessInfo.processInfo.environment
            let existingPath = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
            env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:\(existingPath)"
            proc.environment = env

            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe

            let weakRef = self
            pipe.fileHandleForReading.readabilityHandler = { handle in
                let data = handle.availableData
                guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
                Task { @MainActor in
                    guard let s = weakRef else { return }
                    s.localModelInstallLog += chunk
                    if s.localModelInstallLog.count > 6000 {
                        s.localModelInstallLog = String(s.localModelInstallLog.suffix(4500))
                    }
                }
            }

            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                let exitCode = proc.terminationStatus
                await MainActor.run {
                    guard let s = weakRef else { return }
                    s.isLocalModelInstalling = false
                    s.installingModelTarget = ""
                    if exitCode == 0 {
                        s.localModelInstallLog += "\n✅ \(displayLabel) 安裝完成！"
                        s.statusMessage = "✅ \(displayLabel) 安裝完成，正在熱載入..."
                        if target == "depth" || target == "yolo" || target == "all" {
                            s.anePerceptor.reloadModelsAsync {
                                Task { @MainActor in
                                    s.refreshLocalModelStatus()
                                }
                            }
                        }
                        s.refreshLocalModelStatus()
                        if target == "jev" || target == "all" {
                            Task {
                                _ = await s.ensureLocalJevOnline(forceRestart: true)
                                s.refreshLocalModelStatus()
                            }
                        }
                    } else {
                        s.localModelInstallLog += "\n❌ \(displayLabel) 安裝失敗（exit code \(exitCode)）"
                        s.localJevHealthStatus = "🔴 安裝失敗（\(displayLabel)）"
                        s.errorMessage = "\(displayLabel) 安裝失敗（exit code \(exitCode)），請檢視下方安裝日誌。"
                    }
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                await MainActor.run {
                    guard let s = weakRef else { return }
                    s.isLocalModelInstalling = false
                    s.installingModelTarget = ""
                    s.localModelInstallLog += "\n❌ 無法執行安裝腳本：\(error.localizedDescription)"
                    s.errorMessage = "無法執行安裝腳本：\(error.localizedDescription)"
                }
            }
        }
    }

    public func installAndDownloadLocalModel() {
        installLocalModelTarget("jev")
    }

    public func startOrRestartLocalModelServer() {
        Task { [weak self] in
            guard let self else { return }
            _ = await self.ensureLocalJevOnline(forceRestart: true)
            self.refreshLocalModelStatus()
        }
    }
    @Published public var lanWebURL: String = ""
    @Published public var isWebServerLiveStreaming: Bool = true
    @Published public var selectedDecisionNodeID: String? = nil
    @Published public var activeRoute: String = "local_general_cv" // "fast_driving_cv" | "local_general_cv" | "qte_reflex" | "escalate_cloud"
    @Published public var cloudEscalationCount: Int = 0
    public var isQTEActive: Bool { activeQTEType != "none" }

    // Training Mode: Physical DualSense Gamepad + 30 FPS Dataset Recorder
    @Published public var datasetsDirectoryPath: String = TrainingDatasetRecorder.defaultDatasetsPath
    @Published public var physicalControllerConnected: Bool = false
    @Published public var physicalControllerName: String = ""
    @Published public var isHumanTakingOver: Bool = false
    @Published public var isPureTrainingMode: Bool = false
    @Published public var isRecordingEpisode: Bool = false
    @Published public var recordingFrameCount: Int = 0
    @Published public var recordingDurationSeconds: Double = 0.0
    @Published public var autoRecordOnTakeover: Bool = true
    @Published public var pendingRecording: PendingTrainingRecording? = nil
    @Published public var pendingTitleDraft: String = ""
    @Published public var pendingCategoryDraft: String = "driving"
    @Published public var savedEpisodes: [TrainingEpisodeMeta] = []
    @Published public var trainingStatusMessage: String = ""
    @Published public var isDistillingS0: Bool = false
    @Published public var s0DistillSummary: String = ""
    @Published public var swiftS0Mode: String = "standby"
    @Published public var swiftS0ModeConf: Double = 0.0
    @Published public var swiftS0ExtractMicros: Double = 0.0
    @Published public var swiftS0InferMicros: Double = 0.0
    @Published public var jevRequestedVLMFPS: Double = 0.25
    @Published public var jevVLMFPSReason: String = "標準巡航 (4.0s/張)"
    @Published public var lastLocalMetaInputSummary: String = ""
    @Published public var minimapHasDestination: Bool = false
    @Published public var minimapDestBearingDeg: Double = 0
    @Published public var minimapDestDistanceNorm: Double = 0
    @Published public var minimapDestSummary: String = "無導航目標"
    @Published public var parallelSnapshot: ParallelDecisionSnapshot = .empty
    @Published public var recentSituationTransitions: [SituationTransitionEvent] = []
    private let swiftS0Engine = SwiftSystem0Engine()
    private let parallelEngine = SwiftParallelDecisionEngine()
    private var swiftS0TickCounter: UInt64 = 0
    private var padTickCounter: UInt64 = 0
    private var prevTickedBranch: AgentBranch? = nil
    @Published public var screenHUDState: ScreenHUDState = ScreenHUDState()
    @Published public var localMetaSceneState: String = "unknown"
    @Published public var localMetaCenterPrompt: String = "none"
    @Published public var localMetaUpdatedAt: TimeInterval = 0
    @Published public var committedMacroState: CommittedMacroState = CommittedMacroState()
    @Published public var latestTransitionSummary: String = ""
    @Published public var s0BodySummaryText: String = ""
    private lazy var transitionCollector = TransitionCollector(projectDir: self.resolvedProjectDir())
    private let s0BodyReporter = S0BodyWindowReporter()
    private var urgentJevWakeRequested: Bool = false
    private var urgentVLMWakeRequested: Bool = false

    public func branchForFSMName(_ fsm: String) -> AgentBranch {
        switch fsm {
        case "driving": return .driving
        case "interact_qte": return .reflexInterrupt
        case "menu_cutscene": return (localMetaSceneState == "cutscene") ? .cutsceneDialogue : .menuOCR
        case "combat": return .combat
        case "wanted_evasion": return .wantedEvasion
        default: return .onFootCV
        }
    }

    public func commitMacroState(fsm rawFSM: String, microGoalID: String, source: String, leaseSec: Double = 4.0) {
        let allowedFSM = moduleToggles.isFSMEnabled(rawFSM)
            ? rawFSM
            : (moduleToggles.enabledFSMNames.first ?? "on_foot")
        let mgID = JevPresetMicroGoal.catalog.contains(where: { $0.id == microGoalID && $0.fsm == allowedFSM })
            ? microGoalID
            : JevPresetMicroGoal.defaultGoal(for: allowedFSM).id
        let mgLabel = JevPresetMicroGoal.label(for: mgID)
        let now = Date().timeIntervalSinceReferenceDate
        committedMacroState = CommittedMacroState(
            fsm: allowedFSM,
            microGoalID: mgID,
            microGoalLabelZh: mgLabel,
            source: source,
            committedAt: now,
            leaseUntil: now + max(1.0, leaseSec)
        )
        if !mgLabel.isEmpty && microGoal != mgLabel {
            microGoal = mgLabel
        }
    }
    public private(set) var latestSwiftS0MotionEnergy: Double = 0.05
    private var hasLoadedSwiftS0Artifact: Bool = false
    @Published public var lastAppliedLX: Int = 0
    @Published public var lastAppliedLY: Int = 0
    @Published public var lastTxSummary: String = "R2=0 L2=0 L=(0,0) R=(0,0)"
    @Published public var unifiedTimeline: [UnifiedDecisionLogItem] = []
    @Published public var currentPixelDiff: Double = 0.0

    // Pluggable PolicyStudio (System 0 / Program Distillation / Hybrid / S1 ACT) Hot-Swap & Shadow Mode
    @Published public var policyStudioActiveBackend: String = "s0_handcraft"
    @Published public var policyStudioShadowBackend: String = "s0_distilled"
    @Published public var policyStudioShadowSummary: String = "👻 Shadow 待命（選擇 PolicyStudio 後即時對比）"

    public func applyPolicyStudioBackendSwitch() {
        let active = policyStudioActiveBackend
        let shadow = policyStudioShadowBackend
        Task { [weak self] in
            guard let self else { return }
            let ok = await self.actPolicyClient.switchBackend(active: active, shadow: shadow)
            if ok {
                self.statusMessage = "🧩 PolicyStudio 已熱切換：Active=\(active) | Shadow=\(shadow)（0.25s 平滑混合）"
            }
        }
    }

    public func reloadDistilledPolicy() {
        Task { [weak self] in
            guard let self else { return }
            let ok = await self.actPolicyClient.reloadDistilled()
            self.statusMessage = ok
                ? "♻️ 已熱重載最新蒸餾版本 s0_distilled/best.py"
                : "⚠️ 無法重載 s0_distilled（請確認 PolicyStudio 伺服器執行中）"
        }
    }
    @Published public var stuckLowDiffSeconds: Double = 0.0
    @Published public var isWatchdogUnstuckActive: Bool = false
    @Published public var watchdogMessage: String = ""
    @Published public var stats: TokenStatsSnapshot
    @Published public var decisions: [WebDecisionEvent] = []
    @Published public var statusMessage: String = "準備連線 PS5..."
    @Published public var errorMessage: String?

    public let decoder = H264HardwareDecoder()
    public let anePerceptor = ANEPerceptor(loadDepthModelAsync: false)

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
    private var webControlQueue: [(step: WebControllerStep, endsAt: TimeInterval)] = []
    private var leftCrackingMode: StickCrackingMode = .none
    private var rightCrackingMode: StickCrackingMode = .none
    private var leftRotateAngle: Double = 0
    private var rightRotateAngle: Double = 0
    private var controlLoopTask: Task<Void, Never>?
    private var aiLoopTask: Task<Void, Never>?
    private var visionLoopTask: Task<Void, Never>?
    private var aneLoopTask: Task<Void, Never>?
    private var metaAgentLoopTask: Task<Void, Never>?
    private var localMetaVLMLoopTask: Task<Void, Never>?
    private let system2Deliberator = System2Deliberator()
    private var system2LoopTask: Task<Void, Never>?
    private var isSystem2Thinking: Bool = false
    private var lastPromptEvalTime: TimeInterval = 0
    private var goalChangeDebounceTask: Task<Void, Never>?
    private var cachedVisionScene: String = "unknown"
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
    private var qteStartedAt: TimeInterval = 0
    private var lockpickFalseCooldownUntil: TimeInterval = 0
    private var lockpickHighMotionSeconds: Double = 0
    private var lockpickSweetSpotHoldSec: Double = 0
    private var lockpickPostGlowDropSec: Double = 0
    private var lastLockedDoorTriangleAt: TimeInterval = 0
    private var ignitionHotwireActive: Bool = false
    private var ignitionHotwireCooldownUntil: TimeInterval = 0
    private var seatedIdleNoMoveSec: Double = 0
    private var engineMovingConfirmSec: Double = 0
    private var deadEngineThrottleStallSec: Double = 0
    private var deadEngineHotwirePending: Bool = false
    private var doorMotionlessAccSec: Double = 0
    private var cameraRecoveryUntil: TimeInterval = 0
    private var manualButtonActiveUntil: TimeInterval = 0
    private var autoRecenterR3Until: TimeInterval = 0
    @Published public var liveTailLockActive: Bool = false
    @Published public var liveTailLockRx: Int16 = 0
    @Published public var liveMinimapArrowDeg: Double = 0.0
    @Published public var liveMinimapArrowDetected: Bool = false
    private var faultInjectedWantedUntil: TimeInterval = 0
    private var faultInjectedWantedStars: Int = 0
    private var faultInjectedPoliceCentroidX: Double = 0
    private var faultInjectedSpinUntil: TimeInterval = 0
    private var faultInjectedNpcAttackUntil: TimeInterval = 0
    private var prevHudHealthPctForSurvival: Int = -1
    private var lastCommandedLXNorm: Double = 0
    private var lastCommandedLYNorm: Double = 0
    private var lastCommandedRXNorm: Double = 0
    private let unifiedS0FSM = UnifiedS0FSMController()
    private var lastUnifiedS0TickAt: TimeInterval = 0
    @Published public var spinScore: Double = 0
    @Published public var spinStatusText: String = "🟢 正常"
    @Published public var spinBreakCount: Int = 0
    @Published public var targetCardinalHeading: String = "" // "" | "N" | "E" | "S" | "W"
    @Published public var minimapRoadSummary: String = ""
    @Published public var minimapStoreCount: Int = 0
    @Published public var lastFaultInjectionSummary: String = ""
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
        availableSkills.first(where: { $0.id == selectedSkillID }) ?? .allLoadedUnified
    }

    /// Context Library (CL) automatically selected by Jev L1 on the latest frame.
    public var activeContextLibrary: ContextLibraryID {
        if let raw = lastJev?.activeCLChoice, let cl = ContextLibraryID(rawValue: raw) {
            return cl
        }
        return .gta6OnFoot
    }

    public init(apiKey: String?, initialGoal: String? = nil) {
        self.apiKey = apiKey
        self.stats = tokenTracker.snapshot()

        let savedLocalVLM = UserDefaults.standard.string(forKey: Self.localMetaVLMDefaultsKey)
        let resolvedLocalVLM = (savedLocalVLM?.isEmpty == false) ? savedLocalVLM! : Self.defaultLocalMetaVLMModelID
        self.localMetaVLMModelID = resolvedLocalVLM
        self.availableLocalMetaVLMs = Self.scanLocalHuggingFaceMetaVLMs()
        if resolvedLocalVLM == "disabled" {
            self.localMetaVLMStatus = "已關閉"
        }

        let unified = GameSkill.loadUnified()
        self.availableSkills = [unified] + GameSkill.loadAll()
        self.selectedSkillID = unified.id
        let firstWP = Self.defaultMissionWaypoints[0].name
        self.currentMissionIndex = 0
        self.currentMissionWaypointName = firstWP
        self.missionStartTime = Date().timeIntervalSinceReferenceDate
        let savedLT = UserDefaults.standard.string(forKey: "ps5_user_long_term_goal")?.trimmingCharacters(in: .whitespacesAndNewlines)
        let savedST = UserDefaults.standard.string(forKey: "ps5_user_short_term_goal")?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.longTermGoal = (initialGoal?.isEmpty == false)
            ? initialGoal!
            : ((savedLT?.isEmpty == false) ? savedLT! : "📍 地圖巡迴挑戰：依序用最短時間抵達 5 個 Vice City 指定地點（步行衝刺或找車開過去皆可）")
        self.shortTermGoal = (savedST?.isEmpty == false)
            ? savedST!
            : "[站點 1/5] 最速前往「\(firstWP)」（可步行衝刺或上車高速趕路）"

        let loaded = ChiakiHostCredentials.loadFromChiakiPlist()
        self.credentials = loaded
        self.hostIP = ChiakiHostCredentials.loadSavedHostIP() ?? loaded?.hostIP ?? "192.168.1.100"
        self.consoleName = loaded?.nickname ?? "PS5"
        self.savedEpisodes = TrainingDatasetRecorder.loadSavedEpisodes(from: URL(fileURLWithPath: TrainingDatasetRecorder.defaultDatasetsPath))
        let catURL = URL(fileURLWithPath: resolvedProjectDir())
            .appendingPathComponent("data", isDirectory: true)
            .appendingPathComponent("gta6_menu_shop_catalog.json")
        self.menuShopCatalog = GTA6MenuShopCatalog.loadOrCreateDefault(at: catURL)
        self.minimalFSM.ensureInitialized(projectDir: resolvedProjectDir())

        if loaded == nil {
            self.errorMessage = "找不到 chiaki-ng 配對資料（~/Library/Preferences/com.chiaki.Chiaki.plist），請先完成一次 chiaki-ng 配對。"
        }

        decoder.onTelemetry = { [weak self] fps, res in
            let now = Date().timeIntervalSinceReferenceDate
            if let self {
                self.computeProfiler.recordVideoFrame(durationMs: self.decoder.latestHardwareDecodeMs())
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                // Throttle SwiftUI HUD updates to 1 Hz and ONLY mutate @Published when value actually changes!
                if now - self.lastTelemetryUpdate >= 1.0 || self.videoResolution != res {
                    self.lastTelemetryUpdate = now
                    if abs(self.streamFPS - fps) >= 2 || (fps == 0 && self.streamFPS != 0) {
                        self.streamFPS = fps
                    }
                    let rfps = self.decoder.currentRenderFPS()
                    if abs(self.renderFPS - rfps) >= 2 || (rfps == 0 && self.renderFPS != 0) {
                        self.renderFPS = rfps
                    }
                    if self.videoResolution != res {
                        self.videoResolution = res
                    }
                }
            }
        }
        decoder.onNeedsIDR = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let bridge = self.bridgePtr, self.isConnected else { return }
                chiaki_bridge_request_idr(bridge)
            }
        }

        // Load persisted AI Tuning mission & historical improvement trajectory + per-module toggles
        self.tuningState = AITuningStore.load(projectDir: self.resolvedProjectDir())
        self.moduleToggles = ModuleToggleStore.load(projectDir: self.resolvedProjectDir())
        // One-time migration to Lean 4-Stage 12-Node Architecture (purges saved legacy Jev/CloudS3/Audio toggles!)
        if !UserDefaults.standard.bool(forKey: "ps5aistudio.leanArchV1Migrated") {
            self.moduleToggles.enableLocalS1Jev = false
            self.moduleToggles.enableCloudS3Auditor = false
            self.moduleToggles.enableAcousticClassifier = false
            ModuleToggleStore.save(self.moduleToggles, projectDir: self.resolvedProjectDir())
            UserDefaults.standard.set(true, forKey: "ps5aistudio.leanArchV1Migrated")
        }

        // Start embedded LAN Web Mirror Server on port 8766 for phones/tablets/browsers on the same Wi-Fi!
        let lanServer = NativeLANWebServer(port: 8766, model: self)
        lanServer.start()
        self.lanWebServer = lanServer
        self.lanWebURL = lanServer.lanURLString

        // Automatically discover the paired PS5 on the current LAN subnet on startup
        self.discoverPS5OnLAN(silent: true)

        // Start 60Hz DualSense polling immediately so Bluetooth/USB controller status & HUD highlight work right away
        self.start60HzControllerLoop()

        // Default startup engine preset: Local ML World Model (V2.2) with Steal-to-Sell-Car Harness ready
        self.applyEnginePreset(.localWorldModelV2)
    }

    public func discoverPS5OnLAN(silent: Bool = false) {
        let now = Date().timeIntervalSinceReferenceDate
        guard !isScanningPS5, (now - lastScanRequestTime) >= 1.0 else { return }
        lastScanRequestTime = now
        isScanningPS5 = true
        if !silent {
            statusMessage = "🔍 正在掃描區網中的 PS5 主機..."
            errorMessage = nil
        }
        let expectedHostID = credentials?.hostID
        Task.detached(priority: .utility) { [weak self] in
            let found = ChiakiHostCredentials.discoverPS5OnLAN(expectedHostID: expectedHostID, timeoutSeconds: 1.5)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isScanningPS5 = false
                if let found {
                    if !self.isConnected {
                        self.hostIP = found.ip
                    }
                    if let name = found.hostName, !name.isEmpty {
                        self.consoleName = name
                    }
                    ChiakiHostCredentials.saveHostIP(found.ip)
                    let stateText = found.isStandby ? "待命中" : "開機中"
                    self.statusMessage = "🔍 已偵測到 \(found.hostName ?? self.consoleName)（\(found.ip) • \(stateText)）"
                } else if !silent {
                    self.statusMessage = "⚠️ 區網未偵測到 PS5，請確認與 Mac 在同一網路或手動輸入 IP。"
                }
            }
        }
    }

    public func applyEnginePreset(_ preset: StudioEnginePreset) {
        if preset != .localWorldModelV2 {
            detachV3H264FrameHandler()
        }
        enginePreset = preset
        switch preset {
        case .pureLocal:
            stopV3LightweightCPUTextLoop()
            model = "local-vlm-menu-only"
            isMetaAgentEnabled = false
            cloudActionChunkLoopTask?.cancel()
            cloudActionChunkLoopTask = nil
            moduleToggles.enableLocalS1Jev = false
            moduleToggles.enableCloudS3Auditor = false
            moduleToggles.enableLocalS2VLM = true
            moduleToggles.enableSwiftS0 = true
            saveModuleToggles()
            // Integrate Swift System 0 artifact into Pure Local automatically
            let s0URL = URL(fileURLWithPath: datasetsDirectoryPath).appendingPathComponent("s0_swift_model.json")
            _ = swiftS0Engine.loadArtifact(from: s0URL)
            if !isLocalMetaVLMEnabled {
                microGoal = ""
            }
            if isAIRunning && shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                localMetaVLMLoopTask = Task { [weak self] in
                    guard let self else { return }
                    if !self.vlmMenuOnlyGateEnabled {
                        _ = await self.ensureLocalJevOnline(forceRestart: false)
                    }
                    await self.runLocalMetaVLMLoop()
                }
            }
            statusMessage = isLocalMetaVLMEnabled
                ? "🏠 已切換為「1. 精簡純本地」模式（Swift S0 + 統一 BEV + 選單專屬 VLM，零雲端費用）"
                : "🏠 已切換為「1. 精簡純本地」模式（Swift S0 + 統一 BEV，零雲端費用）"
        case .localWorldModelV2:
            model = "local-world-model-v2"
            isMetaAgentEnabled = false
            cloudActionChunkLoopTask?.cancel()
            cloudActionChunkLoopTask = nil
            metaAgentLoopTask?.cancel()
            metaAgentLoopTask = nil
            localMetaVLMLoopTask?.cancel()
            localMetaVLMLoopTask = nil
            visionLoopTask?.cancel()
            visionLoopTask = nil
            system2LoopTask?.cancel()
            system2LoopTask = nil
            aiLoopTask?.cancel()
            aiLoopTask = nil
            aneLoopTask?.cancel()
            aneLoopTask = nil
            // Unload legacy Depth/YOLO/CLIP so Apple M4 ANE is 100% dedicated to V3 (8.199M · 5.45ms · 0% Metal GPU)
            anePerceptor.unloadModels()
            worldModelV3.resetSession()
            worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
            attachV3H264FrameHandler()
            startV3LightweightCPUTextLoop()
            v3GoalText = worldModelV3.currentGoalText
            v3StatusText = worldModelV3.statusSummary
            activeRoute = "local_world_model_v2"
            currentDecisionSource = "🧠 本地 ML 世界模型 V3 就緒（8.199M · 5.45ms · RoPE+32Mem · 0% GPU）"
            statusMessage = "🧠 已切換為「2. 本地 ML 世界模型 (V3)」模式（8.199M · 5.45ms · RoPE+32Mem • 零雲端 • ANE 專屬）"
            Task { @MainActor [weak self] in
                for _ in 0..<20 {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    guard let self else { return }
                    self.v3StatusText = self.worldModelV3.statusSummary
                    if self.worldModelV3.isLoaded || self.worldModelV3.loadError != nil { break }
                }
            }
        case .localPlusCloud:
            stopV3LightweightCPUTextLoop()
            model = "local-vlm-menu-only"
            cloudActionChunkLoopTask?.cancel()
            cloudActionChunkLoopTask = nil
            moduleToggles.enableLocalS1Jev = false
            moduleToggles.enableLocalS2VLM = true
            moduleToggles.enableSwiftS0 = true
            saveModuleToggles()
            if !isMetaAgentEnabled {
                microGoal = ""
            }
            if isAIRunning {
                if shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                    localMetaVLMLoopTask = Task { [weak self] in
                        guard let self else { return }
                        if !self.vlmMenuOnlyGateEnabled {
                            _ = await self.ensureLocalJevOnline(forceRestart: false)
                        }
                        await self.runLocalMetaVLMLoop()
                    }
                } else if !shouldRunLocalMetaVLM {
                    localMetaVLMLoopTask?.cancel()
                    localMetaVLMLoopTask = nil
                }
            }
            statusMessage = "⚡ 已切換為「2. 本地 + 雲端（糾錯）」模式（雲端上限每 \(Int(cloudMinIntervalSeconds))s 審計一次）"
        case .cloudJevFlash:
            stopV3LightweightCPUTextLoop()
            model = "gemini-decision-2"
            isMetaAgentEnabled = true
            localMetaVLMLoopTask?.cancel()
            localMetaVLMLoopTask = nil
            applyModuleTogglePreset("pure_cloud")
            if isAIRunning && cloudActionChunkLoopTask == nil {
                cloudActionChunkLoopTask = Task { [weak self] in
                    await self?.runCloudActionChunkLoop()
                }
            }
            statusMessage = "☁️ 已切換為「3. 純雲端 Gemini Decision 2 + Flash 直控按鍵」（已停用本地 S1/S2 釋放記憶體）"
        }
    }

    // MARK: - Standalone V3 Local ML World-Model Controls

    public func setV3PipelineConfig(
        vlmAssistEnabled: Bool? = nil,
        vlmMapAndSellOnly: Bool? = nil,
        intentStageLockEnabled: Bool? = nil,
        invertCameraPitchY: Bool? = nil
    ) {
        if let v = vlmAssistEnabled { v3VLMAssistEnabled = v }
        if let v = vlmMapAndSellOnly { v3VLMMapAndSellOnly = v }
        if let v = intentStageLockEnabled { v3IntentStageLockEnabled = v }
        if let v = invertCameraPitchY { v3InvertCameraPitchY = v }
        worldModelV3.updateConfig(
            vlmAssistEnabled: vlmAssistEnabled,
            vlmMapAndSellOnly: vlmMapAndSellOnly,
            intentStageLockEnabled: intentStageLockEnabled,
            invertCameraPitchY: invertCameraPitchY
        )
        if !worldModelV3.vlmAssistEnabled {
            localMetaVLMStatus = "🔇 已關閉（V3 單一思維鏈純 ANE · 0% GPU）"
        } else if worldModelV3.vlmMapAndSellOnly {
            localMetaVLMStatus = "💤 休眠中（V3 僅地圖/賣車按需喚醒 · 0% GPU）"
        }
        appendTimeline(
            source: "⚙️ V3 配置",
            detail: "vlmAssist=\(worldModelV3.vlmAssistEnabled) mapSellOnly=\(worldModelV3.vlmMapAndSellOnly) stageLock=\(worldModelV3.intentStageLockEnabled)"
        )
    }

    public func setV3Goal(_ goal: String) {
        let trimmed = goal.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = trimmed.isEmpty ? "find_car_and_cruise" : trimmed
        worldModelV3.setGoal(effective)
        v3GoalText = worldModelV3.currentGoalText
        v3StatusText = worldModelV3.statusSummary
        let snap = worldModelV3.planner.snapshot()
        statusMessage = "🎯 V3 目標已設為「\(snap.goalText)」（意圖鏈：\(snap.chain.map(\.titleZh).joined(separator: " → "))）"
        appendTimeline(source: "🧠 V3 S2目標", detail: "\(snap.goalText) [\(snap.presetKey)] → \(snap.activeNode.titleZh)")
    }

    public func setV3RuleMode(ruleId: String, mode: V3RuleMode) {
        if worldModelV3.ruleEngine.setMode(ruleId: ruleId, mode: mode) {
            v3RuleEntries = worldModelV3.ruleEngine.statusEntries()
            appendTimeline(source: "🧩 規則開關", detail: "\(ruleId) → \(mode.shortLabel)")
        }
    }

    public func resetV3RuleStats() {
        worldModelV3.ruleEngine.resetStats()
        v3RuleEntries = worldModelV3.ruleEngine.statusEntries()
    }

    @discardableResult
    public func startV3RolloutRecording() -> String? {
        if worldModelV3.isRecordingRollout, let existing = worldModelV3.currentRunFolderPath {
            isV3RolloutRecording = true
            v3LastRunPath = existing
            return existing
        }
        decoder.setAIExtractionEnabled(true)
        worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
        do {
            let runDir = try worldModelV3.startRolloutRecording(projectDir: resolvedProjectDir())
            isV3RolloutRecording = true
            v3RecordedFrameCount = 0
            v3LastRunPath = runDir
            errorMessage = nil
            statusMessage = "⏺ V3 實機試跑錄影＋RL 資料收集中：\(URL(fileURLWithPath: runDir).lastPathComponent)"
            appendTimeline(source: "⏺ V3 錄影開始", detail: runDir)
            return runDir
        } catch {
            isV3RolloutRecording = false
            errorMessage = "無法啟動 V3 錄影：\(error.localizedDescription)"
            return nil
        }
    }

    @discardableResult
    public func stopV3RolloutRecording() async -> V3RolloutSummary? {
        let summary = await worldModelV3.stopRolloutRecording()
        isV3RolloutRecording = false
        if let s = summary {
            v3LastSummary = s
            v3LastRunPath = s.folderPath
            v3RecordedFrameCount = s.frameCount
            statusMessage = String(
                format: "✅ V3 錄影已儲存：%d 幀 (%.1fs • ANE %.1fms • 人工接管 %d 幀) → %@",
                s.frameCount, s.durationSeconds, s.meanAneMs, s.humanTakeoverFrames,
                URL(fileURLWithPath: s.folderPath).lastPathComponent
            )
            appendTimeline(source: "⏹ V3 錄影完成", detail: "\(s.frameCount)幀 • \(s.videoPath)")
        } else {
            statusMessage = "⏹ V3 錄影已停止"
        }
        if !isAIRunning && !isRecordingEpisode && !fsdLiveHUDEnabled {
            decoder.setAIExtractionEnabled(false)
        }
        return summary
    }

    public func toggleV3RolloutRecording() {
        if isV3RolloutRecording || worldModelV3.isRecordingRollout {
            Task { @MainActor [weak self] in
                _ = await self?.stopV3RolloutRecording()
            }
        } else {
            _ = startV3RolloutRecording()
        }
    }

    public static func scanLocalHuggingFaceMetaVLMs() -> [String] {
        let fm = FileManager.default
        let hubURL = fm.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/hub")
        guard let entries = try? fm.contentsOfDirectory(atPath: hubURL.path) else {
            return [defaultLocalMetaVLMModelID]
        }

        let includeKeywords = ["vl", "vlm", "llava", "pixtral", "gemma-3", "gemma3", "gemma-4", "minicpm", "smolvlm", "internvl", "molmo", "paligemma", "idefics"]
        let excludeKeywords = ["d1-omni", "tts", "qwen-image", "image-edit", "speech", "flux", "sdxl", "diffusion", "birefnet", "sam3", "segformer", "clip-", "depth-anything", "yolo", "rmbg", "da3mono", "coreml-zoo"]

        var found: [String] = []
        for entry in entries where entry.hasPrefix("models--") {
            let stripped = String(entry.dropFirst("models--".count))
            let parts = stripped.components(separatedBy: "--")
            guard parts.count >= 2 else { continue }
            let modelID = parts[0] + "/" + parts.dropFirst().joined(separator: "--")
            let lower = modelID.lowercased()
            if excludeKeywords.contains(where: { lower.contains($0) }) { continue }
            let isVLM = includeKeywords.contains(where: { lower.contains($0) })
                || (lower.contains("qwen") && (lower.contains("vl") || lower.contains("omni")))
            if isVLM {
                found.append(modelID)
            }
        }
        return mergeLocalMetaVLMLists(found, serverModels: [])
    }

    private static func mergeLocalMetaVLMLists(_ localModels: [String], serverModels: [String]) -> [String] {
        var seen = Set<String>()
        var combined: [String] = []
        for id in (localModels + serverModels) {
            let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed != "disabled", !seen.contains(trimmed) else { continue }
            if trimmed.lowercased().contains("d1-omni") { continue }
            seen.insert(trimmed)
            combined.append(trimmed)
        }
        combined.sort { $0.localizedCaseInsensitiveCompare($1) == .orderedAscending }
        if let idx = combined.firstIndex(of: defaultLocalMetaVLMModelID) {
            combined.remove(at: idx)
            combined.insert(defaultLocalMetaVLMModelID, at: 0)
        } else if combined.isEmpty {
            combined = [defaultLocalMetaVLMModelID]
        }
        return combined
    }

    public func refreshAvailableLocalMetaVLMs() {
        let localModels = Self.scanLocalHuggingFaceMetaVLMs()
        availableLocalMetaVLMs = Self.mergeLocalMetaVLMLists(localModels, serverModels: [])

        Task { [weak self] in
            guard let self, let url = URL(string: "http://127.0.0.1:8787/v1/local_vlm/models") else { return }
            var req = URLRequest(url: url)
            req.timeoutInterval = 2.5
            guard let (data, resp) = try? await URLSession.shared.data(for: req),
                  let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return
            }
            let serverModels = (json["models"] as? [String]) ?? []
            let loadedMeta = json["loaded_meta_model"] as? String
            self.availableLocalMetaVLMs = Self.mergeLocalMetaVLMLists(localModels, serverModels: serverModels)
            if let loaded = loadedMeta, !loaded.isEmpty, loaded == self.localMetaVLMModelID,
               self.localMetaVLMStatus == "待命" {
                self.localMetaVLMStatus = "🟢 已載入"
            }
        }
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
        let clamped = max(1, min(4, newPreset))
        guard clamped != resolutionPreset else { return }
        resolutionPreset = clamped
        UserDefaults.standard.set(clamped, forKey: "ps5_stream_resolution_preset")
        let label = Self.resolutionPresetLabel(clamped)
        if isConnected || isConnecting {
            disconnect()
            statusMessage = "🔄 切換串流解析度至 \(label)（60 FPS）重新連線中..."
            Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 900_000_000)
                guard let self, !self.isConnected, !self.isConnecting else { return }
                self.connect(autoWake: false)
            }
        } else {
            statusMessage = "📺 串流解析度已設為 \(label)（下次連線生效）"
        }
    }

    public func wakePS5AndConnect() {
        guard !isWakingPS5 else { return }
        guard let creds = credentials else {
            errorMessage = "缺少 PS5 配對金鑰，無法送出喚醒封包。"
            return
        }
        ChiakiHostCredentials.saveHostIP(hostIP)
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
        ChiakiHostCredentials.saveHostIP(hostIP)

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
        let presetLabel = Self.resolutionPresetLabel(resolutionPreset)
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
                        Int32(resolutionPreset), // 1=360p, 2=540p, 3=720p, 4=1080p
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
        audioPlayer.setEnabled(isAudioEnabled)
        let audioCallback: ChiakiBridgeAudioCallback = { pcm, samplesPerChannel, channels, sampleRate, user in
            guard let pcm, let user else { return }
            let model = Unmanaged<NativePS5StudioModel>.fromOpaque(user).takeUnretainedValue()
            model.audioPlayer.enqueueInterleavedInt16(
                pcm: pcm,
                samplesPerChannel: samplesPerChannel,
                channels: channels,
                sampleRate: sampleRate
            )
            model.datasetRecorder.appendAudioPCM(
                pcm: pcm,
                samplesPerChannel: samplesPerChannel,
                channels: channels,
                sampleRate: sampleRate
            )
        }
        chiaki_bridge_set_audio_cb(bridge, audioCallback)
        guard chiaki_bridge_start(bridge) else {
            chiaki_bridge_destroy(bridge)
            bridgePtr = nil
            isConnecting = false
            errorMessage = "啟動 libchiaki 串流失敗。"
            return
        }

        start60HzControllerLoop()
    }

    public func toggleAudio() {
        isAudioEnabled.toggle()
        audioPlayer.setEnabled(isAudioEnabled)
    }

    public func disconnect() {
        stopAI()
        audioPlayer.stop()

        if let bridge = bridgePtr {
            bridgePtr = nil
            let idle = ChiakiBridgeControllerState(
                buttons: 0, l2_state: 0, r2_state: 0,
                left_x: 0, left_y: 0, right_x: 0, right_y: 0
            )
            _ = chiaki_bridge_set_controller(bridge, idle)
            // Tear down off the Main Thread so Cmd+Q / Disconnect never blocks on chiaki_session_join.
            // Keep `self` alive until `chiaki_bridge_destroy` joins all C callback threads so
            // `Unmanaged.passUnretained(self)` in audio/video/event callbacks can never UAF.
            DispatchQueue.global(qos: .userInitiated).async {
                withExtendedLifetime(self) {
                    chiaki_bridge_stop(bridge)
                    chiaki_bridge_destroy(bridge)
                }
            }
        }

        isConnected = false
        isConnecting = false
        streamFPS = 0
        renderFPS = 0
        videoResolution = "-"
        activeKeys = []
        leftStickX = 0
        leftStickY = 0
        statusMessage = "已中斷連線"
    }

    public func pressManual(_ key: String, duration: Double = 0.25) {
        let clamped = max(0.08, min(2.0, duration))
        let releaseAt = Date().addingTimeInterval(clamped)
        activeKeyExpirations[key] = releaseAt
        manualButtonActiveUntil = max(manualButtonActiveUntil, releaseAt.timeIntervalSinceReferenceDate)
        syncControllerPacket60Hz()
    }

    public func releaseManual(_ key: String) {
        activeKeyExpirations.removeValue(forKey: key)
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

    public func releaseAllManualControls() {
        activeKeyExpirations.removeAll()
        manualLeftStick = nil
        manualRightStick = nil
        manualButtonActiveUntil = 0
        webControlQueue.removeAll()
        syncControllerPacket60Hz()
    }

    /// Public Web Controller API: applies one or more timed DualSense steps (auto-releases cleanly on expiry).
    @discardableResult
    public func applyWebControllerSteps(_ steps: [WebControllerStep], replace: Bool = true) -> (accepted: Int, totalDurationSec: Double) {
        let nowTs = Date().timeIntervalSinceReferenceDate
        if replace {
            activeKeyExpirations.removeAll()
            manualLeftStick = nil
            manualRightStick = nil
            manualButtonActiveUntil = 0
            webControlQueue.removeAll()
        } else {
            webControlQueue.removeAll { $0.endsAt <= nowTs }
        }
        var cursor = webControlQueue.last?.endsAt ?? nowTs
        let maxEndTs = nowTs + 30.0
        var accepted = 0
        for s in steps {
            let remainingBudget = maxEndTs - cursor
            if remainingBudget < 0.02 { break }
            let effDur = min(s.durationSec, remainingBudget)
            let clampedStep = WebControllerStep(
                lx: s.lx, ly: s.ly, rx: s.rx, ry: s.ry,
                r2: s.r2, l2: s.l2, buttons: s.buttons, durationSec: effDur
            )
            cursor += effDur
            webControlQueue.append((step: clampedStep, endsAt: cursor))
            accepted += 1
        }
        syncControllerPacket60Hz()
        return (accepted, max(0, cursor - nowTs))
    }

    public func webControllerStatusDictionary() -> [String: Any] {
        let nowTs = Date().timeIntervalSinceReferenceDate
        webControlQueue.removeAll { $0.endsAt <= nowTs }
        let active = !webControlQueue.isEmpty
        let totalRem = max(0, (webControlQueue.last?.endsAt ?? nowTs) - nowTs)
        var dict: [String: Any] = [
            "active": active,
            "remainingSec": (totalRem * 1000).rounded() / 1000,
            "pendingSteps": webControlQueue.count,
            "connected": isConnected,
            "liveControl": isLiveControl,
            "humanTakeover": isHumanTakingOver,
            "aiRunning": isAIRunning
        ]
        if let first = webControlQueue.first {
            dict["currentStep"] = first.step.toDictionary()
            dict["currentStepRemainingSec"] = (max(0, first.endsAt - nowTs) * 1000).rounded() / 1000
        }
        return dict
    }

    public var currentActionChainSnapshot: ActionChainSnapshot {
        ActionChainSnapshot.build(
            goalMode: v2GoalMode,
            longTermGoal: longTermGoal,
            shortTermGoal: shortTermGoal,
            microGoal: microGoal,
            domain: activeLayerADomain,
            intent: activeAtomicIntent,
            inVehicle: isConfirmedDriving,
            isAIRunning: isAIRunning,
            isConnected: isConnected,
            vlmActive: isLocalMetaVLMEnabled && !localMetaObservation.isEmpty,
            jevActive: isAIRunning && moduleToggles.enableLocalS1Jev && !isHumanTakingOver,
            isQTEActive: isQTEActive,
            qteStatus: qteStatusText,
            isWatchdogActive: isWatchdogUnstuckActive,
            activeBranchZh: activeBranch.rawValue,
            activeActionZh: activeBranchOutputSummary.isEmpty ? currentDecisionSource : activeBranchOutputSummary,
            activeGate: activeTriggerGateProfile.rawValue,
            overrideReason: invariantOverrideReason,
            txSummary: lastTxSummary,
            recentEvents: recentIntentEvents,
            isMapSearching: mapSearchState.isRunning
        )
    }

    /// Called whenever the user edits the Long-Term or Short-Term Goal text fields.
    /// Persists user goals immediately and debounces 0.65s before triggering Agent Thinking to update `microGoal` (意圖).
    public func notifyGoalEdited() {
        UserDefaults.standard.set(longTermGoal, forKey: "ps5_user_long_term_goal")
        UserDefaults.standard.set(shortTermGoal, forKey: "ps5_user_short_term_goal")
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

    public func saveAITuning() {
        tuningState.updatedAt = AITuningStore.nowString()
        AITuningStore.save(tuningState, projectDir: resolvedProjectDir())
        if tuningState.isReadyForAI {
            needsAITuningAttention = false
            if let err = errorMessage, err.contains("AI 調適") {
                errorMessage = nil
            }
        }
        appendTimeline(source: "🧪 AI 調適", detail: "已更新調適任務：\(tuningState.currentGoal.prefix(50))")
    }

    public func clearCurrentAITuningFields() {
        tuningState.currentGoal = ""
        tuningState.currentObservation = ""
        tuningState.currentProposedFix = ""
        tuningState.currentExpectedOutcome = ""
        tuningState.currentProofVideoFilename = nil
        tuningState.updatedAt = AITuningStore.nowString()
        AITuningStore.save(tuningState, projectDir: resolvedProjectDir())
    }

    public func startProofRecording(durationSec: Int = 20) {
        guard !isRecordingProofVideo else { return }
        let clampedDur = max(5, min(240, durationSec))
        let filename = AITuningStore.makeProofFilename()
        guard let url = AITuningStore.proofFileURL(projectDir: resolvedProjectDir(), filename: filename) else { return }
        guard proofRecorder.start(
            outputURL: url,
            width: ProofHUDCompositor.defaultWidth,
            height: ProofHUDCompositor.defaultHeight
        ) else {
            appendTimeline(source: "🎥 錄影存證", detail: "啟動 H.264 錄影器失敗")
            return
        }
        isRecordingProofVideo = true
        proofRecordingElapsedSec = 0
        proofRecordingMaxSec = clampedDur
        activeProofFilename = filename
        appendTimeline(source: "🎥 錄影存證", detail: "開始錄製 \(clampedDur) 秒 1280×720 診斷合成佐證影片（\(filename)）")

        proofRecordTask?.cancel()
        proofRecordTask = Task { [weak self] in
            let startTs = Date().timeIntervalSinceReferenceDate
            while !Task.isCancelled {
                guard let self, self.isRecordingProofVideo else { break }
                let nowEl = max(0.0, Date().timeIntervalSinceReferenceDate - startTs)
                if let cg = self.decoder.latestCGImage() {
                    let cvSnap = self.decoder.latestDirectCV()
                    let aneSnap = self.lastANE
                    let overlay = ProofCompositeOverlaySnapshot(
                        depthHeatmap: self.anePerceptor.latestDepthHeatmap(),
                        fsd: aneSnap.fsd,
                        detectedObjects: aneSnap.detectedObjects,
                        depthAvailable: aneSnap.depthAvailable,
                        depthOpenL: aneSnap.depthAvailable ? aneSnap.depthLeftOpen : cvSnap.forwardLeftOpen,
                        depthOpenC: aneSnap.depthAvailable ? aneSnap.depthCenterOpen : cvSnap.forwardCenterOpen,
                        depthOpenR: aneSnap.depthAvailable ? aneSnap.depthRightOpen : cvSnap.forwardRightOpen,
                        depthLatencyMs: aneSnap.depthLatencyMs,
                        depthFPS: aneSnap.depthFPS,
                        yoloLatencyMs: aneSnap.objectLatencyMs,
                        videoFPS: self.renderFPS,
                        purePursuitDetected: cvSnap.purePursuitDetected,
                        purePursuitHeadingDeg: cvSnap.purePursuitHeadingDeg,
                        purePursuitArrowDeg: cvSnap.purePursuitArrowDeg,
                        purePursuitCTE: cvSnap.purePursuitCteM,
                        gpsDistanceMeters: aneSnap.gpsDistanceMeters,
                        wantedStars: cvSnap.topRightWantedStars,
                        cashCurrentUSD: self.cashCurrentUSD,
                        cashStartUSD: self.cashStartUSD,
                        cashTargetUSD: self.cashTargetDeltaUSD,
                        domainTag: self.activeLayerADomain.rawValue,
                        intentTag: self.activeAtomicIntent.rawValue,
                        cleanPhase: self.cleanSellCarController.phase.rawValue,
                        decisionSource: self.currentDecisionSource,
                        vlmSummary: self.localMetaObservation,
                        lxNorm: self.leftStickX,
                        lyNorm: self.leftStickY,
                        rxNorm: self.rightStickX,
                        r2: self.lastAppliedR2,
                        l2: self.lastAppliedL2,
                        activeButtonsText: self.activeKeys.sorted().joined(separator: "+"),
                        elapsedSec: nowEl,
                        waterPct: aneSnap.semanticScene.waterPct / 100.0,
                        waterAheadHazard: aneSnap.semanticScene.waterAheadHazard,
                        isInWater: self.cleanSellCarController.lastIsInWater,
                        ladderDetected: self.cleanSellCarController.lastLadderDetected,
                        squareQTEActive: self.cleanSellCarController.lastSquareQTEActive || (self.isQTEActive && self.activeQTEType == "mash_square"),
                        squarePinkRatio: cvSnap.squarePinkRatio,
                        enableBEVFeedback: self.moduleToggles.enableBEVFeedback,
                        depthBins15: aneSnap.depthBins15
                    )
                    self.proofRecorder.append(cgImage: cg, overlay: overlay)
                }
                let elapsed = Int(nowEl)
                if self.proofRecordingElapsedSec != elapsed {
                    self.proofRecordingElapsedSec = elapsed
                }
                if elapsed >= clampedDur {
                    self.stopProofRecording()
                    break
                }
                try? await Task.sleep(nanoseconds: 33_333_333) // 30 FPS smooth 1280×720 composite HUD proof MP4
            }
        }
    }

    public func selectCurriculumLevel(_ level: CurriculumLevel, applyTemplate: Bool = true) {
        tuningState.curriculumLevel = level.rawValue
        tuningState.currentTimeoutSeconds = level.defaultTimeoutSeconds
        if applyTemplate {
            tuningState.currentAuthor = "AGY"
            tuningState.currentGoal = level.defaultGoalZh
            let bestStr = tuningState.bestTimeByLevel[level.rawValue].map { String(format: "歷史最佳 %.1fs", $0) } ?? "尚未建立基準紀錄"
            tuningState.currentObservation = "切換至 \(level.titleZh)（\(bestStr)）。目前分支：\(activeBranch.shortTag)，安全閘：\(r2GateReason)。"
            tuningState.currentProposedFix = level.defaultFixZh
            tuningState.currentExpectedOutcome = "目標 < \(String(format: "%.1fs", level.targetSeconds))，限時 \(Int(level.defaultTimeoutSeconds))s（超時判失敗）"
        }
        curriculumElapsedSec = 0
        curriculumProgressPct = 0
        curriculumProgressAcc = 0
        curriculumSubPhase = 0
        curriculumLastInteractAt = 0
        curriculumInteractAttemptCount = 0
        curriculumLastTriangleAt = 0
        curriculumDoorAnimUntil = 0
        curriculumPromptFirstSeenAt = 0
        curriculumPromptActionStage = 0
        curriculumLastSeatedAt = 0
        curriculumDriveStallAcc = 0.0
        curriculumTotalVehicleStallAcc = 0.0
        curriculumEngineStarted = false
        curriculumEngineMoveAcc = 0.0
        curriculumNoCharStaticAcc = 0.0
        curriculumOnFootConfirmAcc = 0.0
        lastLockedDoorTriangleAt = 0
        ignitionHotwireActive = false
        ignitionHotwireCooldownUntil = 0
        seatedIdleNoMoveSec = 0
        engineMovingConfirmSec = 0
        deadEngineThrottleStallSec = 0
        deadEngineHotwirePending = false
        if lastANE.characterDetected || activeBranch != .driving {
            lastDrivingLatched = false
            lastConfirmedDrivingTime = 0
        }
        let projectRootForIntent = decisionTraceLogger.logsDirectoryURL.deletingLastPathComponent()
        intentTraceLogPath = intentTracer.startNewSession(baseDir: projectRootForIntent)
        recentIntentEvents = []
        sellCarR1Scanner.reset()
        carTrappedTracker.reset()
        robGPSFilter.reset()
        if !(v2GoalMode == "city_cruise" && cleanSellCarController.phase == .driveToDropOff) {
            cleanSellCarController.reset()
        }
        lastCleanSellCarTickAt = 0
        lastSellCarDropOffMapAt = 0
        resetActionIntentChainForNewRun()
        rightLockpickController.reset(startingAngle: rightRotateAngle)
        onFootNoCarAcc = 0.0
        curriculumCompleted = false
        curriculumTelemetryRing.removeAll()
        curriculumLastTelemetrySampleAt = 0
        carApproachTrackStartAt = 0
        carApproachStartW = 0.0
        carApproachBestW = 0.0
        blacklistedCarSectors.removeAll()
        curriculumStatusText = "待命：\(level.titleZh)（限時 \(Int(tuningState.currentTimeoutSeconds))s）"
        tuningState.updatedAt = AITuningStore.nowString()
        AITuningStore.save(tuningState, projectDir: resolvedProjectDir())
        appendTimeline(source: "🎓 課程關卡", detail: "切換至 \(level.titleZh) • 限時 \(Int(tuningState.currentTimeoutSeconds))s")
    }

    private func packageFailureBundle(
        videoURL: URL?,
        level: String,
        reason: String,
        telemetryLines: [String]
    ) -> String? {
        let projectRootURL = URL(fileURLWithPath: resolvedProjectDir(), isDirectory: true)
        guard let bundle = FailureBundleGenerator.write(
            videoURL: videoURL,
            level: level,
            reason: reason,
            telemetryLines: telemetryLines,
            baseDir: projectRootURL
        ) else { return nil }
        tuningState.lastFailureBundlePath = "logs/failure_bundles/\(bundle.jsonFilename)"
        let bundleTag = bundle.imageFilename.map { "\(bundle.jsonFilename) / \($0)" } ?? bundle.jsonFilename
        appendTimeline(source: "📦 失敗診斷包", detail: "已封裝 \(bundleTag)")
        return bundleTag
    }

    public func markCurrentCurriculumFailed(reason: String = "") {
        let lvl = tuningState.activeLevel
        let elapsed = curriculumRunStartTime > 0 ? max(0.0, Date().timeIntervalSinceReferenceDate - curriculumRunStartTime) : curriculumElapsedSec
        let finalT = (elapsed * 10).rounded() / 10.0
        curriculumCompleted = true
        let why = reason.trimmingCharacters(in: .whitespacesAndNewlines)
        let diag = why.isEmpty
            ? "[\(lvl.rawValue)] ❌ 任務失敗（耗時 \(String(format: "%.1fs", finalT)) / 限時 \(Int(tuningState.currentTimeoutSeconds))s，進度 \(curriculumProgressPct)%｜分支=\(activeBranch.shortTag)｜\(r2GateReason)）"
            : "[\(lvl.rawValue)] ❌ 任務失敗：\(why)（耗時 \(String(format: "%.1fs", finalT))，進度 \(curriculumProgressPct)%）"
        let telemetrySnapshot = curriculumTelemetryRing.map(\.line)
        curriculumStatusText = diag
        appendTimeline(source: "❌ 關卡失敗", detail: diag)
        if isRecordingProofVideo {
            pendingAutoArchiveSummary = (result: diag, status: "任務失敗", level: lvl.rawValue, timeSec: finalT, needsVisualJudge: false, telemetryLines: telemetrySnapshot)
            stopProofRecording()
        } else {
            tuningState.attemptCountByLevel[lvl.rawValue, default: 0] += 1
            tuningState.streakByLevel[lvl.rawValue] = 0
            var finalDiag = diag
            if let bundleTag = packageFailureBundle(videoURL: nil, level: lvl.rawValue, reason: diag, telemetryLines: telemetrySnapshot) {
                finalDiag += "｜失敗包：\(bundleTag)"
                curriculumStatusText = finalDiag
            }
            recordAITuningTrajectory(resultSummary: finalDiag, status: "任務失敗", completionTimeSec: finalT)
        }
    }

    public func stopProofRecording() {
        guard isRecordingProofVideo else { return }
        isRecordingProofVideo = false
        proofRecordTask?.cancel()
        proofRecordTask = nil
        let fname = activeProofFilename
        activeProofFilename = nil
        let pendingArchive = pendingAutoArchiveSummary
        pendingAutoArchiveSummary = nil
        proofRecorder.finish { [weak self] url, frames in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if let url, let fname, frames > 0 {
                    self.tuningState.currentProofVideoFilename = fname
                    self.tuningState.updatedAt = AITuningStore.nowString()
                    if let p = pendingArchive {
                        let initialStatus = p.needsVisualJudge ? "待視覺審核" : p.status
                        var initialResult = p.needsVisualJudge ? "⏳ 待本地 VLM 獨立視覺審核（\(p.result)）" : p.result
                        if !p.needsVisualJudge && p.status == "任務失敗" {
                            self.tuningState.attemptCountByLevel[p.level, default: 0] += 1
                            self.tuningState.streakByLevel[p.level] = 0
                            if let bundleTag = self.packageFailureBundle(
                                videoURL: url,
                                level: p.level,
                                reason: p.result,
                                telemetryLines: p.telemetryLines
                            ) {
                                initialResult += "｜失敗包：\(bundleTag)"
                                self.curriculumStatusText = initialResult
                            }
                        }
                        let entry = AITuningEntry(
                            timestamp: AITuningStore.nowString(),
                            author: self.tuningState.currentAuthor,
                            missionGoal: self.tuningState.currentGoal.trimmingCharacters(in: .whitespacesAndNewlines),
                            observation: self.tuningState.currentObservation.trimmingCharacters(in: .whitespacesAndNewlines),
                            proposedFix: self.tuningState.currentProposedFix.trimmingCharacters(in: .whitespacesAndNewlines),
                            resultSummary: initialResult,
                            status: initialStatus,
                            proofVideoFilename: fname,
                            curriculumLevel: p.level,
                            completionTimeSec: p.timeSec
                        )
                        let entryID = entry.id
                        self.tuningState.history.insert(entry, at: 0)
                        if p.needsVisualJudge {
                            self.curriculumStatusText = "⏳ 本地 VLM 獨立視覺審核中（\(fname)）..."
                            let lvlObj = CurriculumLevel.resolve(p.level)
                            let goalTxt = entry.missionGoal
                            let finalT = p.timeSec
                            let telemetrySnapshot = p.telemetryLines
                            let baseURL = "http://127.0.0.1:8787"
                            Task { [weak self] in
                                let verdict = await ProofVideoVisualVerifier.verify(
                                    videoURL: url,
                                    level: lvlObj,
                                    missionGoal: goalTxt,
                                    endpointBase: baseURL
                                )
                                await MainActor.run { [weak self] in
                                    guard let self else { return }
                                    guard let idx = self.tuningState.history.firstIndex(where: { $0.id == entryID }) else { return }
                                    if let v = verdict {
                                        self.tuningState.history[idx].annotatedEvidenceFilename = v.annotatedEvidenceFilename
                                        self.tuningState.history[idx].yoloSummary = v.yoloSummary
                                        self.tuningState.history[idx].flowSummary = v.flowSummary
                                        self.tuningState.history[idx].vlmSummary = v.vlmSummary
                                        self.tuningState.attemptCountByLevel[lvlObj.rawValue, default: 0] += 1
                                        if v.passed {
                                            self.tuningState.passCountByLevel[lvlObj.rawValue, default: 0] += 1
                                            self.tuningState.streakByLevel[lvlObj.rawValue, default: 0] += 1
                                            let prevBest = self.tuningState.bestTimeByLevel[lvlObj.rawValue]
                                            if prevBest == nil || finalT < prevBest! {
                                                self.tuningState.bestTimeByLevel[lvlObj.rawValue] = finalT
                                            }
                                            let msg = "[\(lvlObj.rawValue)] ✅ 視覺審核通過（\(String(format: "%.1fs", finalT))）｜裁判觀察：\(v.observedEndState)｜\(v.reasonZh)"
                                            self.tuningState.history[idx].status = "視覺審核通過"
                                            self.tuningState.history[idx].resultSummary = msg
                                            self.curriculumStatusText = msg
                                            self.appendTimeline(source: "👁️ 視覺裁判", detail: msg)
                                        } else {
                                            self.tuningState.streakByLevel[lvlObj.rawValue] = 0
                                            var msg = "[\(lvlObj.rawValue)] ❌ 視覺審核駁回（\(String(format: "%.1fs", finalT))）｜裁判觀察：\(v.observedEndState)｜\(v.reasonZh)"
                                            if let bundleTag = self.packageFailureBundle(
                                                videoURL: url,
                                                level: lvlObj.rawValue,
                                                reason: msg,
                                                telemetryLines: telemetrySnapshot
                                            ) {
                                                msg += "｜失敗包：\(bundleTag)"
                                            }
                                            self.tuningState.history[idx].status = "視覺審核駁回"
                                            self.tuningState.history[idx].resultSummary = msg
                                            self.curriculumStatusText = msg
                                            self.appendTimeline(source: "👁️ 視覺裁判", detail: msg)
                                        }
                                    } else {
                                        let msg = "[\(lvlObj.rawValue)] ⚠️ 視覺裁判離線（維持待審核）：\(p.result)"
                                        self.tuningState.history[idx].status = "待觀察"
                                        self.tuningState.history[idx].resultSummary = msg
                                        self.curriculumStatusText = msg
                                    }
                                    self.tuningState.updatedAt = AITuningStore.nowString()
                                    AITuningStore.save(self.tuningState, projectDir: self.resolvedProjectDir())
                                }
                            }
                        }
                    }
                    AITuningStore.save(self.tuningState, projectDir: self.resolvedProjectDir())
                    self.appendTimeline(source: "🎥 錄影存證", detail: "✅ 已存證 \(fname)（\(frames) 幀，已綁定歷史軌跡）")
                    _ = url
                } else {
                    if let p = pendingArchive {
                        var finalResult = p.result
                        if !p.needsVisualJudge && p.status == "任務失敗" {
                            self.tuningState.attemptCountByLevel[p.level, default: 0] += 1
                            self.tuningState.streakByLevel[p.level] = 0
                            if let bundleTag = self.packageFailureBundle(
                                videoURL: nil,
                                level: p.level,
                                reason: p.result,
                                telemetryLines: p.telemetryLines
                            ) {
                                finalResult += "｜失敗包：\(bundleTag)"
                                self.curriculumStatusText = finalResult
                            }
                        }
                        self.recordAITuningTrajectory(resultSummary: finalResult, status: p.status, completionTimeSec: p.timeSec)
                    }
                    self.appendTimeline(source: "🎥 錄影存證", detail: "⚠️ 佐證影片未錄到有效畫面")
                }
            }
        }
    }

    public func openProofVideo(_ filename: String) {
        guard let url = AITuningStore.proofFileURL(projectDir: resolvedProjectDir(), filename: filename),
              FileManager.default.fileExists(atPath: url.path) else { return }
        NSWorkspace.shared.open(url)
    }

    public func recordAITuningTrajectory(
        resultSummary: String,
        status: String,
        completionTimeSec: Double? = nil,
        proofVideoFilename: String? = nil,
        annotatedEvidenceFilename: String? = nil,
        curriculumLevel: String? = nil
    ) {
        guard tuningState.isReadyForAI else { return }
        let entry = AITuningEntry(
            timestamp: AITuningStore.nowString(),
            author: tuningState.currentAuthor,
            missionGoal: tuningState.currentGoal.trimmingCharacters(in: .whitespacesAndNewlines),
            observation: tuningState.currentObservation.trimmingCharacters(in: .whitespacesAndNewlines),
            proposedFix: tuningState.currentProposedFix.trimmingCharacters(in: .whitespacesAndNewlines),
            resultSummary: resultSummary.trimmingCharacters(in: .whitespacesAndNewlines),
            status: status.isEmpty ? "已驗證改善" : status,
            proofVideoFilename: proofVideoFilename ?? tuningState.currentProofVideoFilename,
            curriculumLevel: curriculumLevel ?? tuningState.curriculumLevel,
            completionTimeSec: completionTimeSec,
            annotatedEvidenceFilename: annotatedEvidenceFilename
        )
        tuningState.history.insert(entry, at: 0)
        tuningState.updatedAt = AITuningStore.nowString()
        AITuningStore.save(tuningState, projectDir: resolvedProjectDir())
        appendTimeline(source: "📈 改善軌跡", detail: "[\(entry.status)] \(entry.missionGoal.prefix(48))")
    }

    public func reloadAITuningFromDisk() {
        tuningState = AITuningStore.load(projectDir: resolvedProjectDir())
    }

    public func saveModuleToggles() {
        ModuleToggleStore.save(moduleToggles, projectDir: resolvedProjectDir())
        if moduleToggles.enableWorldModelDriving {
            worldModelS0Driver.ensureLoadedAsync(projectDir: resolvedProjectDir())
        }
    }

    public func preloadWorldModelDriver() {
        worldModelS0Driver.ensureLoadedAsync(projectDir: resolvedProjectDir())
    }

    public func updateModuleToggles(_ patch: [String: Bool]) {
        guard !patch.isEmpty else { return }
        moduleToggles.apply(patch)
        ModuleToggleStore.save(moduleToggles, projectDir: resolvedProjectDir())
        if moduleToggles.enableWorldModelDriving {
            worldModelS0Driver.ensureLoadedAsync(projectDir: resolvedProjectDir())
        }
        let summary = patch.sorted(by: { $0.key < $1.key }).map { "\($0.key)=\($0.value ? "ON" : "OFF")" }.joined(separator: ", ")
        appendTimeline(source: "🎛️ 模組開關", detail: summary)
    }

    public func applyModuleTogglePreset(_ name: String) {
        moduleToggles = ModuleToggleConfig.preset(name)
        ModuleToggleStore.save(moduleToggles, projectDir: resolvedProjectDir())
        appendTimeline(source: "🎛️ 模組預設", detail: "已套用預設：\(name)")
    }

    public func startAI(skipPauseToPlan: Bool = false, preserveIntentStage: Bool = false) {
        guard !isAIRunning else { return }
        if enginePreset == .localWorldModelV2 {
            needsAITuningAttention = false
            errorMessage = nil
            if !isConnected && !isConnecting {
                connect()
            }
            isAIRunning = true
            decoder.setAIExtractionEnabled(true)
            aiLoopTask?.cancel(); aiLoopTask = nil
            visionLoopTask?.cancel(); visionLoopTask = nil
            aneLoopTask?.cancel(); aneLoopTask = nil
            metaAgentLoopTask?.cancel(); metaAgentLoopTask = nil
            localMetaVLMLoopTask?.cancel(); localMetaVLMLoopTask = nil
            system2LoopTask?.cancel(); system2LoopTask = nil
            cloudActionChunkLoopTask?.cancel(); cloudActionChunkLoopTask = nil
            v3PausePlanTask?.cancel(); v3PausePlanTask = nil
            anePerceptor.unloadModels()
            worldModelV3.resetSession(preserveIntentStage: preserveIntentStage)
            worldModelV3.updateConfig(
                vlmAssistEnabled: v3VLMAssistEnabled,
                vlmMapAndSellOnly: v3VLMMapAndSellOnly,
                intentStageLockEnabled: v3IntentStageLockEnabled,
                invertCameraPitchY: v3InvertCameraPitchY
            )
            worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
            attachV3H264FrameHandler()
            startV3LightweightCPUTextLoop()
            v3GoalText = worldModelV3.currentGoalText
            v3StatusText = worldModelV3.statusSummary
            activeRoute = "local_world_model_v2"
            // Single-CoT gate: NEVER run Pause-to-Plan VLM if `vlmAssistEnabled == false` OR `vlmMapAndSellOnly == true`!
            if v3PausePlanEnabled && !skipPauseToPlan && worldModelV3.vlmAssistEnabled && !worldModelV3.vlmMapAndSellOnly {
                v3PausePlanPhase = .pausingGame
                currentDecisionSource = "⏸️ V3 Pause-to-Plan 啟動中（暫停→S2規劃→回實況→對齊步驟）"
                statusMessage = "⏸️ V3 執行 Pause-to-Plan 四段式啟動流程..."
                let promptToUse = v3PausePlanGoalPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? V3PausePlanStep.defaultGoalPrompt
                    : v3PausePlanGoalPrompt
                v3PausePlanTask = Task { @MainActor [weak self] in
                    await self?.runV3PauseToPlanStartup(goalPrompt: promptToUse)
                }
            } else {
                v3PausePlanPhase = .active
                currentDecisionSource = "🧠 V3 本地世界模型自主運行中（8.199M · 5.45ms · RoPE+32Mem · ANE 專屬）"
                statusMessage = "🧠 已啟動「2. 本地 ML 世界模型 (V3)」自主運行（8.199M · 5.45ms · 零 Depth/YOLO/雲端）"
                appendTimeline(source: "🧠 V3 啟動", detail: "目標：\(v3GoalText) • \(worldModelV3.computeUnitsLabel) • vlm=\(v3VLMAssistEnabled)/mapSellOnly=\(v3VLMMapAndSellOnly)/stageLock=\(v3IntentStageLockEnabled)")
            }
            return
        }
        // Required AI Tuning Gate: must have Goal, Observation, and Proposed Fix filled before starting AI!
        if !tuningState.isReadyForAI {
            let missing = tuningState.missingRequiredFields.joined(separator: "、")
            errorMessage = "⚠️ 請先填寫「🧪 AI 調適」必填欄位（\(missing)）才能啟動 AI！"
            needsAITuningAttention = true
            appendTimeline(source: "🧪 AI 調適", detail: "攔截啟動 AI：缺少必填欄位（\(missing)）")
            return
        }
        needsAITuningAttention = false
        let isLocal = model == "multi-branch-router"
            || model == "swift-system0-60hz"
            || model.lowercased().hasPrefix("local-")
            || model.lowercased().contains("d1-omni")
        if !isLocal && apiKey == nil {
            errorMessage = "找不到 GEMINI_API_KEY（或可改選本地模型 local-d1-omni-600m）。"
            return
        }
        if !isConnected && !isConnecting {
            connect()
        }
        isAIRunning = true
        decoder.setAIExtractionEnabled(true)
        audioPlayer.setAcousticAnalysisEnabled(moduleToggles.enableAcousticClassifier)
        anePerceptor.ensureModelsLoadedAsync(
            loadDepth: moduleToggles.enableDepthAnything,
            loadYolo: moduleToggles.enableYOLO
        )
        errorMessage = nil
        curriculumRunStartTime = Date().timeIntervalSinceReferenceDate
        curriculumLastTickTime = curriculumRunStartTime
        curriculumProgressAcc = 0.0
        curriculumSubPhase = 0
        curriculumLastInteractAt = 0
        curriculumInteractAttemptCount = 0
        curriculumLastTriangleAt = 0
        curriculumDoorAnimUntil = 0
        curriculumPromptFirstSeenAt = 0
        curriculumPromptActionStage = 0
        curriculumLastSeatedAt = 0
        curriculumDriveStallAcc = 0.0
        curriculumTotalVehicleStallAcc = 0.0
        curriculumEngineStarted = false
        curriculumEngineMoveAcc = 0.0
        curriculumNoCharStaticAcc = 0.0
        curriculumOnFootConfirmAcc = 0.0
        lastLockedDoorTriangleAt = 0
        ignitionHotwireActive = false
        ignitionHotwireCooldownUntil = 0
        seatedIdleNoMoveSec = 0
        engineMovingConfirmSec = 0
        deadEngineThrottleStallSec = 0
        deadEngineHotwirePending = false
        if lastANE.characterDetected || activeBranch != .driving {
            lastDrivingLatched = false
            lastConfirmedDrivingTime = 0
        }
        let projectRootForIntent = decisionTraceLogger.logsDirectoryURL.deletingLastPathComponent()
        intentTraceLogPath = intentTracer.startNewSession(baseDir: projectRootForIntent)
        recentIntentEvents = []
        sellCarR1Scanner.reset()
        carTrappedTracker.reset()
        robGPSFilter.reset()
        if !(v2GoalMode == "city_cruise" && cleanSellCarController.phase == .driveToDropOff) {
            cleanSellCarController.reset()
        }
        lastCleanSellCarTickAt = 0
        lastSellCarDropOffMapAt = 0
        resetActionIntentChainForNewRun()
        rightLockpickController.reset(startingAngle: rightRotateAngle)
        onFootNoCarAcc = 0.0
        curriculumElapsedSec = 0.0
        curriculumProgressPct = 0
        curriculumCompleted = false
        curriculumTelemetryRing.removeAll()
        curriculumLastTelemetrySampleAt = 0
        carApproachTrackStartAt = 0
        carApproachStartW = 0.0
        carApproachBestW = 0.0
        blacklistedCarSectors.removeAll()
        pendingAutoArchiveSummary = nil
        let lvl = tuningState.activeLevel
        let limitSec = max(5.0, tuningState.currentTimeoutSeconds)
        curriculumStatusText = "⏱ 計時中：\(lvl.titleZh)（目標 < \(String(format: "%.1fs", lvl.targetSeconds))｜限時 \(Int(limitSec))s）"
        if isRecordingProofVideo {
            stopProofRecording()
        }
        if autoRecordProofOnStartAI {
            startProofRecording(durationSec: (v2GoalMode == "sell_car") ? 240 : min(105, Int(limitSec) + 2))
        }

        aiLoopTask?.cancel()
        visionLoopTask?.cancel()
        aneLoopTask?.cancel()
        metaAgentLoopTask?.cancel()
        localMetaVLMLoopTask?.cancel()
        system2LoopTask?.cancel()
        cloudActionChunkLoopTask?.cancel()
        cloudActionChunkLoopTask = nil
        cloudEmaSteer = 0.0
        cloudEmaThrottle = 0.0
        cloudEmaBrake = 0.0
        aiLoopTask = Task { [weak self] in
            await self?.runAILoop()
        }
        aneLoopTask = Task { [weak self] in
            await self?.runANEPerceptionLoop()
        }
        let isMacroMode = (model == "gemini-macro-3.8-flash" || model == "gemini-macro-2.5-flash")
        if isLocal && model != "swift-system0-60hz" {
            visionLoopTask = Task { [weak self] in
                guard let self else { return }
                _ = await self.ensureLocalJevOnline(forceRestart: false)
                await self.runBackgroundVisionLoop()
            }
        }
        if !isMacroMode && isMetaAgentEnabled && apiKey != nil && enginePreset.allowsCloud {
            metaAgentLoopTask = Task { [weak self] in
                await self?.runGoogleMetaAgentLoop()
            }
        }
        if shouldRunLocalMetaVLM {
            localMetaVLMStatus = vlmMenuOnlyGateEnabled ? "💤 休眠中（僅進選單才開啟 VLM）" : "⏳ 啟動本地 VLM 中..."
            localMetaVLMLoopTask = Task { [weak self] in
                guard let self else { return }
                if !self.vlmMenuOnlyGateEnabled {
                    _ = await self.ensureLocalJevOnline(forceRestart: false)
                }
                await self.runLocalMetaVLMLoop()
            }
        }
        system2LoopTask = Task { [weak self] in
            guard let self else { return }
            if !self.vlmMenuOnlyGateEnabled || self.moduleToggles.enableLocalS1Jev {
                _ = await self.ensureLocalJevOnline(forceRestart: false)
            }
            await self.runSystem2Loop()
        }
        if enginePreset == .cloudJevFlash {
            cloudActionChunkLoopTask = Task { [weak self] in
                await self?.runCloudActionChunkLoop()
            }
        }
    }

    public func stopAI(cancelMapSearch: Bool = true) {
        isAIRunning = false
        if enginePreset == .localWorldModelV2 {
            stopV3LightweightCPUTextLoop()
            v3PausePlanTask?.cancel()
            v3PausePlanTask = nil
            v3PausePlanPhase = .idle
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = fsdLiveHUDEnabled
                v3FrameGate.passivePreviewOnly = true
            }
            decoder.setAIExtractionEnabled(isRecordingEpisode || isV3RolloutRecording || fsdLiveHUDEnabled)
            activeKeyExpirations.removeAll()
            aiAnalogOutput = nil
            aiAnalogExpiresAt = .distantPast
            currentDecisionSource = "⏸ V3 世界模型已暫停（模型保留於 ANE 待命）"
            statusMessage = "⏸ 已停止 V3 世界模型 AI 控制"
            appendTimeline(source: "⏸ V3 停止", detail: "模型維持就緒，隨時可一鍵再啟動")
            return
        }
        if cancelMapSearch {
            mapSearchTask?.cancel()
            mapSearchTask = nil
            if mapSearchState.isRunning {
                mapSearchState.isRunning = false
                mapSearchState.phaseZh = "已手動停止"
            }
        }
        decoder.setAIExtractionEnabled(isRecordingEpisode || fsdLiveHUDEnabled)
        audioPlayer.setAcousticAnalysisEnabled(false)
        aiLoopTask?.cancel()
        aiLoopTask = nil
        visionLoopTask?.cancel()
        visionLoopTask = nil
        aneLoopTask?.cancel()
        aneLoopTask = nil
        metaAgentLoopTask?.cancel()
        metaAgentLoopTask = nil
        localMetaVLMLoopTask?.cancel()
        localMetaVLMLoopTask = nil
        system2LoopTask?.cancel()
        system2LoopTask = nil
        cloudActionChunkLoopTask?.cancel()
        cloudActionChunkLoopTask = nil
        cloudEmaSteer = 0.0
        cloudEmaThrottle = 0.0
        cloudEmaBrake = 0.0
        // Auto-unload all heavy ANE CoreML + local MLX models when AI stops to save Mac memory!
        unloadAllAIModels(reason: "AI 已停止，自動卸載模型釋放記憶體（下次開啟 AI 自動重載）")
        activeKeyExpirations.removeAll()
        aiAnalogOutput = nil
        aiAnalogExpiresAt = .distantPast
        waypointMacroTask?.cancel()
        waypointMacroTask = nil
        isSettingMapWaypoint = false
        noGPSRouteSeconds = 0.0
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
    }

    public func recordDebugSnapshot(_ snapshot: JevDebugSnapshot) {
        lastJevDebug = snapshot
        debugHistory.insert(snapshot, at: 0)
        // Retain ALL text/JSON history without any 40-item cap; only trim heavy JPEG bytes on entries older than 60
        // so long sessions keep thousands of records with minimal RAM footprint.
        if debugHistory.count > 60 {
            let old = debugHistory[60]
            if !old.inputImageJPEG.isEmpty {
                debugHistory[60] = JevDebugSnapshot(
                    id: old.id, step: old.step, timestamp: old.timestamp, isLocal: old.isLocal,
                    endpoint: old.endpoint, model: old.model, latencyMs: old.latencyMs,
                    sentImageCount: old.sentImageCount, sentImageBytes: old.sentImageBytes,
                    questionCount: old.questionCount, questionNames: old.questionNames,
                    inputPromptText: old.inputPromptText, inputQuestionsJSON: old.inputQuestionsJSON,
                    inputImageJPEG: Data(), rawResponseJSON: old.rawResponseJSON
                )
            }
        }
        let isMetaSnapshot = snapshot.endpoint.contains("local_meta")
            || snapshot.model.lowercased().contains("meta")
            || snapshot.questionNames.contains("meta_diagnosis")
        if isMetaSnapshot {
            lastMetaVLMSnapshot = snapshot
            metaVLMDebugHistory.insert(snapshot, at: 0)
        }
        if snapshot.isLocal {
            localJevDebugHistory.insert(snapshot, at: 0)
            if localJevDebugHistory.count > 60 {
                let old = localJevDebugHistory[60]
                if !old.inputImageJPEG.isEmpty {
                    localJevDebugHistory[60] = JevDebugSnapshot(
                        id: old.id, step: old.step, timestamp: old.timestamp, isLocal: old.isLocal,
                        endpoint: old.endpoint, model: old.model, latencyMs: old.latencyMs,
                        sentImageCount: old.sentImageCount, sentImageBytes: old.sentImageBytes,
                        questionCount: old.questionCount, questionNames: old.questionNames,
                        inputPromptText: old.inputPromptText, inputQuestionsJSON: old.inputQuestionsJSON,
                        inputImageJPEG: Data(), rawResponseJSON: old.rawResponseJSON
                    )
                }
            }
        } else {
            cloudDebugHistory.insert(snapshot, at: 0)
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
            if isConnected && !isPureTrainingMode && enginePreset != .localWorldModelV2 && (isAIRunning || isRecordingEpisode) && aneLoopTask == nil {
                anePerceptor.ensureModelsLoadedAsync(
                    loadDepth: moduleToggles.enableDepthAnything,
                    loadYolo: moduleToggles.enableYOLO
                )
                aneLoopTask = Task { [weak self] in
                    await self?.runANEPerceptionLoop()
                }
            }
            if isConnected && enginePreset == .localWorldModelV2 {
                worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
                if isAIRunning || isV3RolloutRecording {
                    decoder.setAIExtractionEnabled(true)
                }
            }
            if isConnected && isAIRunning && isShadowPredictionEnabled {
                ensureShadowPredictionRunning()
            }
            if isConnected && isAIRunning && shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                localMetaVLMLoopTask = Task { [weak self] in
                    guard let self else { return }
                    _ = await self.ensureLocalJevOnline(forceRestart: false)
                    await self.runLocalMetaVLMLoop()
                }
            }
            statusMessage = "已直連 \(consoleName) (\(hostIP)) • 60 Hz DualSense 就緒"
        } else if type == Int32(CB_EVENT_QUIT) {
            isConnecting = false
            isConnected = false
            shadowPredictionTask?.cancel()
            shadowPredictionTask = nil
            stopAI()
            audioPlayer.stop()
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
                let tickStart = ContinuousClock.now
                self?.tickWatchdogIfNeeded()
                self?.syncControllerPacket60Hz()
                if self?.enginePreset == .localWorldModelV2 {
                    let elapsed = ContinuousClock.now - tickStart
                    let remain = Duration.nanoseconds(16_666_667) - elapsed
                    if remain > .milliseconds(1) {
                        try? await Task.sleep(for: remain)
                    } else {
                        await Task.yield()
                    }
                } else {
                    try? await Task.sleep(nanoseconds: 16_666_667) // 60 Hz
                }
            }
        }
    }

    /// Runs at 5 Hz (every 12 frames = 200ms) inside the 60 Hz loop to detect stuck vehicles/characters
    /// immediately — even if Gemini API is mid-request!
    private func tickWatchdogIfNeeded() {
        watchdogTickCounter += 1
        guard watchdogTickCounter % 12 == 0 else { return } // 5 Hz (0.20s)
        guard isAIRunning && isLiveControl && moduleToggles.enableWatchdogUnstuck else {
            if isWatchdogUnstuckActive {
                watchdog.reset()
                watchdogOverride = nil
                isWatchdogUnstuckActive = false
                watchdogMessage = ""
            }
            return
        }
        let diff: Double
        if swiftS0TickCounter > 0 {
            // Zero-copy 60Hz CVPixelBuffer motion energy (<0.02ms) — skips slow CGImage + CGContext rasterization!
            diff = latestSwiftS0MotionEnergy
        } else if let currentImg = decoder.latestCGImage() {
            defer { previousWatchdogCGImage = currentImg }
            if let prevImg = previousWatchdogCGImage {
                diff = VisionPreprocessor.computePixelDiff(previous: prevImg, current: currentImg)
            } else {
                diff = 0.1
            }
        } else {
            return
        }
        // Always update currentPixelDiff BEFORE any QTE early-return so fake-QTE camera-spin breaker gets live motion!
        currentPixelDiff = diff

        let isCommandingMovement =
            lastThrottleChoice == "full_gas"
            || lastThrottleChoice == "cruise_half"
            || (aiAnalogOutput?.r2State ?? 0) > 0
            || abs(aiAnalogOutput?.leftY ?? 0) > 5000

        // --- WATCHDOG -> QTE DIRECT HANDOFF (Eliminates dead-zone between Watchdog & QTE!) ---
        let nowTsWD = Date().timeIntervalSinceReferenceDate
        let liveCVForWD = decoder.latestDirectCV()
        let wdOCRJoined = lastANE.allOCRTexts.joined(separator: " ")
        let wdHasDoorPrompt = wdOCRJoined.contains("破窗") || wdOCRJoined.contains("勾門鎖") || wdOCRJoined.contains("門鎖")
        let inBoardingWindow = (nowTsWD - lastAutoEnterCarTriangleTime) < 10.0
            || nowTsWD < curriculumDoorAnimUntil
            || (nowTsWD - curriculumLastInteractAt) < 9.5
            || wdHasDoorPrompt
        let notMenuWD = (activeBranch != .menuOCR && cachedVisionScene != "menu_or_cutscene" && cachedVisionScene != "menu")
        let isDrivingWD = (lastDrivingLatched || activeBranch == .driving) && latestSwiftS0MotionEnergy >= 0.025

        if moduleToggles.enableP1QTE && notMenuWD && !isDrivingWD && v2GoalMode != "sell_car" && v2GoalMode != "city_cruise" {
            if let qteMatch = detectQTESignal(cv: liveCVForWD, nowTs: nowTsWD, isDriving: isDrivingWD) {
                if !isQTEActive {
                    computeProfiler.tickBlock("watchdog")
                    handoffToQTE(type: qteMatch.type, reason: "Watchdog 偵測 → \(qteMatch.reason)", nowTs: nowTsWD)
                }
                watchdog.reset()
                watchdogOverride = nil
                isWatchdogUnstuckActive = false
                watchdogMessage = ""
                return
            }
            // NOTE: NEVER blindly trigger lockpick_r just because △ was tapped before!
            // Entering an unlocked car has NO lockpick QTE — QTE may ONLY fire from genuine screen visual evidence in detectQTESignal().
            // If genuinely taking damage/grappled during close combat on foot (NEVER from static red walls via hudEdgeThreat!),
            // hand off to rapid □ mash with a strict 10s cooldown so it can NEVER infinite-loop!
            if !isQTEActive
                && watchdog.lowDiffSeconds >= 0.8
                && (nowTsWD - lastWatchdogSquareQTEAt) >= 10.0
                && (lastANE.lightweightCV.hud.takingDamage || (activeBranch == .combat && v2GoalMode != "rob_store")) {
                lastWatchdogSquareQTEAt = nowTsWD
                computeProfiler.tickBlock("watchdog")
                handoffToQTE(type: "mash_square", reason: "Watchdog：近戰/受擊卡住，主動進 15Hz 狂按□掙脫", nowTs: nowTsWD)
                watchdog.reset()
                watchdogOverride = nil
                isWatchdogUnstuckActive = false
                watchdogMessage = ""
                return
            }
        }

        // NEVER trigger reverse/unstuck Watchdog during lockpicking, QTE, boarding-car animation, or waypoint map macro!
        let inCrackingOrProtected = leftCrackingMode != .none
            || rightCrackingMode != .none
            || isQTEActive
            || isSettingMapWaypoint
            || isReturningToGTA6
            || inBoardingWindow
            || (isAIRunning && (lastDrivingLatched || activeBranch == .driving))
            || cachedVisionScene == "cracking_minigame"
            || (!lastANE.characterDetected && liveCVForWD.redGlowRatio >= 0.045)
            || liveCVForWD.squarePinkRatio >= 0.008
        if inCrackingOrProtected {
            watchdog.reset()
        }
        let cmd = inCrackingOrProtected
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
        if cmd != nil {
            computeProfiler.tickBlock("watchdog")
        }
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
        } else if cmd == nil && wasWatchdog && currentDecisionSource.contains("Watchdog") {
            currentDecisionSource = "🟢 主控恢復（\(activeBranch.shortTag)）"
        }
    }

    /// Unified QTE / Minigame signal classifier shared by Watchdog and Layer-0 QTE (zero dead zone!).
    private func detectQTESignal(cv: DirectCVFrame, nowTs: Double, isDriving: Bool) -> (type: String, reason: String)? {
        // NEVER trigger QTE while opening/panning the full-screen GTA 6 Map or Pause Menu!
        let allOCRJoinedQ = lastANE.allOCRTexts.joined(separator: " ")
        let allOCRLowerQ = allOCRJoinedQ.lowercased()
        let onMapOrPauseMenu = isSettingMapWaypoint
            || allOCRJoinedQ.contains("地圖")
            || allOCRJoinedQ.contains("設定目的地")
            || allOCRJoinedQ.contains("重新置中")
            || allOCRJoinedQ.contains("重新")
            || allOCRJoinedQ.contains("2D：")
            || allOCRJoinedQ.contains("圖例")
            || allOCRJoinedQ.contains("離開")
            || allOCRLowerQ.contains("set waypoint")
            || allOCRLowerQ.contains("recenter")
        if onMapOrPauseMenu { return nil }

        let ocrQTE = lastANE.qteType
        let promptBtn = lastANE.promptDetected ? lastANE.promptSuggestedButton.lowercased() : "none"
        let promptLower = lastANE.promptText.lowercased()
        let isDangerousPrompt = promptLower.contains("store") || promptLower.contains("buy") || promptLower.contains("purchase") || promptLower.contains("delete") || promptLower.contains("quit")
        // Combine ALL VLM/Meta text fields so cues in `microThought` (e.g. "目前處於解鎖...旋轉右搖桿") trigger QTE immediately!
        let vlmLower = "\(localMetaObservation) \(microThought) \(lastMetaHandling) \(microGoal)".lowercased()
        // A parked/lockpicked car has near-zero optical flow; suppress QTE when driving at speed OR engine already running!
        let movingFastInCar = (isDriving && latestSwiftS0MotionEnergy >= 0.025) || (isDriving && curriculumEngineStarted)

        let vlmSuggestsSquare = !movingFastInCar && (
            vlmLower.contains("方塊") || vlmLower.contains("按□") || vlmLower.contains("狂按")
            || vlmLower.contains("連按") || vlmLower.contains("掙脫") || vlmLower.contains("扭打")
            || vlmLower.contains("拉出車外") || vlmLower.contains("mash square") || vlmLower.contains("tap square")
        )
        let vlmSuggestsLockpickL = !movingFastInCar && (
            vlmLower.contains("旋轉左搖桿") || vlmLower.contains("轉動左搖桿") || vlmLower.contains("左搖桿開鎖")
        )
        let hasWeaponAmmoHUD = lastANE.topRightStatusTexts.contains { txt in
            let trimmed = txt.trimmingCharacters(in: .whitespacesAndNewlines)
            let digits = trimmed.filter(\.isNumber)
            return digits.count >= 2 && !trimmed.contains(":") && !trimmed.contains("%") && !trimmed.contains("$")
        }
        let inLockpickCooldown = (nowTs < lockpickFalseCooldownUntil)
        let vlmMentionsGunOrReticle = vlmLower.contains("準心") || vlmLower.contains("准心") || vlmLower.contains("手槍") || vlmLower.contains("持槍") || vlmLower.contains("彈藥") || vlmLower.contains("reticle") || vlmLower.contains("crosshair")

        let vlmSuggestsLockpickR = !movingFastInCar && !inLockpickCooldown && !hasWeaponAmmoHUD && !vlmMentionsGunOrReticle && (
            vlmLower.contains("勾鎖") || vlmLower.contains("開鎖") || vlmLower.contains("撬鎖")
            || vlmLower.contains("解鎖") || vlmLower.contains("旋轉右搖桿") || vlmLower.contains("轉動右搖桿")
            || vlmLower.contains("鎖環") || vlmLower.contains("lockpick") || vlmLower.contains("slim jim")
            || vlmLower.contains("hotwire") || vlmLower.contains("safe dial")
        )

        let doorPromptHasSmash = allOCRJoinedQ.contains("破窗") || allOCRJoinedQ.contains("勾門鎖") || allOCRJoinedQ.contains("門鎖")
        let sinceCarTri = lastAutoEnterCarTriangleTime > 0 ? (nowTs - lastAutoEnterCarTriangleTime) : 999.0
        let squareQTEPermitted = QTEIgnitionAndSafetyPolicy.allowSquareQTE(
            goalMode: v2GoalMode,
            sinceCarEnterTriangleSec: sinceCarTri,
            takingDamage: lastANE.lightweightCV.hud.takingDamage,
            squarePinkRatio: cv.squarePinkRatio,
            inCooldown: nowTs < mashSquareCooldownUntil
        )
        let allowSquarePromptQTE = !isDangerousPrompt && promptBtn == "square" && !doorPromptHasSmash && squareQTEPermitted
        let allowPinkSquareQTE = !movingFastInCar && !isDriving && !doorPromptHasSmash
            && cv.squarePinkRatio >= 0.008
            && squareQTEPermitted
        if (ocrQTE == "mash_square" && squareQTEPermitted)
            || allowPinkSquareQTE
            || allowSquarePromptQTE
            || (vlmSuggestsSquare && squareQTEPermitted) {
            return ("mash_square", "偵測 □ 方塊打架/掙脫 QTE (□脈衝=\(String(format: "%.1f%%", cv.squarePinkRatio * 100)))")
        }
        if ocrQTE == "lockpick_l" || vlmSuggestsLockpickL {
            return ("lockpick_l", "偵測 L 左搖桿開鎖 QTE")
        }
        // Stage-1 Door Lockpick: After pressing △ on a locked car (either OCR-confirmed "勾門鎖" OR unprompted parked SUV
        // where GTA 6 opens the pure-white (R) ring directly on the driver's window while Jason stands continuously motionless >=2.0s!)
        let sinceLockedDoorTri = lastLockedDoorTriangleAt > 0 ? (nowTs - lastLockedDoorTriangleAt) : 999.0
        let sinceAnyCarTri = curriculumLastTriangleAt > 0 ? (nowTs - curriculumLastTriangleAt) : 999.0
        if !isDriving && sinceAnyCarTri >= 0.0 && sinceAnyCarTri <= 8.5 && latestSwiftS0MotionEnergy < 0.007 {
            doorMotionlessAccSec = min(10.0, doorMotionlessAccSec + (1.0 / 60.0))
        } else if isDriving || latestSwiftS0MotionEnergy >= 0.010 || sinceAnyCarTri > 8.5 {
            doorMotionlessAccSec = 0
        }
        let hasCarNearForStage1 = lastANE.detectedObjects.contains { $0.isVehicle && $0.w >= 0.14 }
            || (curriculumLastCarSeenAt > 0 && (nowTs - curriculumLastCarSeenAt) <= 2.5 && curriculumLastCarW >= 0.16)
        if QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(
            isDriving: isDriving,
            inLockpickCooldown: inLockpickCooldown,
            hasWeaponAmmoHUD: hasWeaponAmmoHUD,
            sinceLockedDoorTriangleSec: sinceLockedDoorTri,
            sinceAnyCarTriangleSec: sinceAnyCarTri,
            motionEnergy: latestSwiftS0MotionEnergy,
            characterStillOutside: lastANE.characterDetected,
            continuousDoorStillSec: doorMotionlessAccSec,
            hasNearbyVehicle: hasCarNearForStage1
        ) {
            return ("lockpick_r", "🔓 階段1車門勾鎖：偵測 △ 門鎖靜止後主動旋轉 R 尋找紅光甜區")
        }
        // Stage-2 Ignition Hotwire: After sitting in ANY freshly stolen car (locked OR unlocked parked cars!),
        // GTA 6 shows a pure-white (R) ignition hotwire ring! STRICTLY requires `isDriving` (seated in vehicle)
        // so walking in dark shadows on foot NEVER falsely spins the camera into the sky!
        let openCForStage2 = lastANE.depthAvailable ? lastANE.depthCenterOpen : cv.forwardCenterOpen
        if QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(
            engineStarted: curriculumEngineStarted,
            inCooldown: nowTs < ignitionHotwireCooldownUntil || inLockpickCooldown,
            isSeatedInVehicle: isDriving || lastDrivingLatched,
            sinceCarEnterTriangleSec: sinceCarTri,
            characterDetectedOutside: lastANE.characterDetected,
            motionEnergy: latestSwiftS0MotionEnergy,
            seatedIdleSec: seatedIdleNoMoveSec,
            deadEngineDetected: deadEngineHotwirePending || (sinceCarTri >= 900.0 && openCForStage2 >= 0.28)
        ) {
            ignitionHotwireActive = true
            deadEngineHotwirePending = false
            return ("lockpick_r", "🔑 階段2車內點火：入座後引擎未動 → 主動旋轉 R 尋找點火紅光")
        }

        if ocrQTE == "lockpick_r"
            || (!movingFastInCar && !inLockpickCooldown && !hasWeaponAmmoHUD && !vlmMentionsGunOrReticle && !lastANE.characterDetected && localMetaSceneState != "on_foot" && (cachedVisionScene == "cracking_minigame" || localMetaCenterPrompt == "lockpick"))
            || (!inLockpickCooldown && !hasWeaponAmmoHUD && !movingFastInCar && !curriculumEngineStarted && (nowTs - curriculumLastSeatedAt) > 8.0 && !lastANE.characterDetected && localMetaSceneState != "on_foot" && cv.redGlowRatio >= 0.045)
            || (!movingFastInCar && !lastANE.characterDetected && vlmSuggestsLockpickR) {
            return ("lockpick_r", "偵測 R 右搖桿勾車鎖/解鎖 QTE (紅光=\(String(format: "%.1f%%", cv.redGlowRatio * 100)))")
        }
        if ocrQTE == "key_cloner" && !SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: lastANE.allOCRTexts) {
            return ("key_cloner", "偵測遙控器複製訊號 QTE")
        }
        // Never tap "circle" on random sidewalk OCR prompts (pressing ○ on foot puts Jason into slow crouch!),
        // and in `sell_car` or while driving NEVER emit `prompt_tap:triangle` (which ejects protagonist out of a moving car!).
        let blockSellCarHoodPrompt = ((v2GoalMode == "sell_car" || v2GoalMode == "city_cruise" || isDriving) && promptBtn == "triangle")
            || SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: v2GoalMode, ocrLines: lastANE.allOCRTexts)
        if !isDangerousPrompt && !blockSellCarHoodPrompt && ["triangle", "cross"].contains(promptBtn) {
            return ("prompt_tap:\(promptBtn)", "瞬時互動提示 \(promptBtn.uppercased())")
        }
        return nil
    }

    private func handoffToQTE(type: String, reason: String, nowTs: Double) {
        if type != activeQTEType {
            qteStartedAt = nowTs
            lockpickHighMotionSeconds = 0
            lockpickSweetSpotHoldSec = 0
            lockpickPostGlowDropSec = 0
        }
        if type == "lockpick_r" && activeQTEType != "lockpick_r" {
            rightLockpickController.reset(startingAngle: rightRotateAngle)
        } else if type == "lockpick_l" && activeQTEType != "lockpick_l" {
            leftLockpickController.reset(startingAngle: leftRotateAngle)
        }
        activeQTEType = type
        switch type {
        case "mash_square":
            qteHoldUntil = max(qteHoldUntil, nowTs + 0.95)
            qteStatusText = "⚡ System-0 QTE：15Hz 狂按 □ 方塊（\(reason)）"
        case "lockpick_r", "lockpick_l":
            // Give enough time for a full 360° fast sweep (~3.6s) + lock-in so it never aborts mid-pin!
            qteHoldUntil = max(qteHoldUntil, nowTs + 4.2)
            qteStatusText = "🔓 System-0 QTE：高速勾鎖掃描中（\(reason)）"
        case "key_cloner":
            qteHoldUntil = max(qteHoldUntil, nowTs + 1.2)
            qteStatusText = "📡 System-0 QTE：遙控器訊號對齊（\(reason)）"
        default:
            qteHoldUntil = max(qteHoldUntil, nowTs + 0.35)
            qteStatusText = "⚡ System-0 瞬時互動：\(reason)"
        }
        currentDecisionSource = qteStatusText
        appendTimeline(source: "⚡ QTE 接管", detail: qteStatusText)
    }

    /// Chaos / Fault-Injection harness for closed-loop testing (`POST /api/fault_inject`).
    /// Artificially triggers error states (e.g. fake lockpick deadlock, stale VLM prompt,
    /// fake driving on foot, fake wanted stars) so the closed-loop runner can verify recovery latency and non-relapse.
    @discardableResult
    public func injectFault(_ rawFault: String) -> String {
        let fault = rawFault.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let nowTs = Date().timeIntervalSinceReferenceDate
        let msg: String
        switch fault {
        case "fake_lockpick":
            lockpickFalseCooldownUntil = 0
            localMetaCenterPrompt = "lockpick"
            localMetaSceneState = "interact_prompt"
            localMetaObservation = "🧪[故障注入] 畫面中央出現假撬鎖環（實為無紅光測試）"
            handoffToQTE(type: "lockpick_r", reason: "🧪 故障注入：模擬假撬鎖死鎖", nowTs: nowTs)
            msg = "injected:fake_lockpick (qte=lockpick_r + vlmPrompt=lockpick)"
        case "stale_vlm_lockpick":
            lockpickFalseCooldownUntil = 0
            localMetaCenterPrompt = "lockpick"
            localMetaSceneState = "interact_prompt"
            localMetaObservation = "🧪[故障注入] VLM 殘留假撬鎖標籤"
            lastANE = .empty
            msg = "injected:stale_vlm_lockpick (vlmPrompt=lockpick, lastANE=empty)"
        case "fake_driving_on_foot":
            cachedVisionScene = "driving"
            commitMacroState(fsm: "driving", microGoalID: "drive_cruise_gps", source: "fault_inject", leaseSec: 2.5)
            msg = "injected:fake_driving_on_foot (scene=driving, fsm=driving)"
        case "fake_wanted_3stars":
            faultInjectedWantedUntil = nowTs + 10.0
            faultInjectedWantedStars = 3
            faultInjectedPoliceCentroidX = 0.65
            hudWantedStars = 3
            screenHUDState.wantedStars = 3
            if moduleToggles.enableFSMWantedEvasion {
                commitMacroState(fsm: "wanted_evasion", microGoalID: isConfirmedDriving ? "wanted_flee_driving" : "wanted_flee_on_foot", source: "fault_inject", leaseSec: 6.0)
            }
            urgentJevWakeRequested = true
            msg = "injected:fake_wanted_3stars (wantedStars=3, policeZone=R+0.65 for 10s)"
        case "fake_stuck_watchdog":
            stuckLowDiffSeconds = 3.2
            watchdogOverride = UnstuckCommand(
                l2State: 0, r2State: 0,
                leftX: 32000, leftY: 24000,
                remainingSeconds: 1.5,
                reason: "🧪 故障注入：模擬卡牆脫困"
            )
            isWatchdogUnstuckActive = true
            msg = "injected:fake_stuck_watchdog (stuck=3.2s)"
        case "fake_spin_in_place":
            faultInjectedSpinUntil = nowTs + 9.0
            unifiedS0FSM.spinDetector.reset()
            msg = "injected:fake_spin_in_place (continuous 360° circle for up to 9s until SpinInPlaceDetector breaks it)"
        case "fake_npc_attack":
            faultInjectedNpcAttackUntil = nowTs + 5.0
            hudEdgeThreat = "left"
            msg = "injected:fake_npc_attack (edgeThreat=left + damageVignette=0.28 for 5s)"
        case "fake_menu_under_fire":
            faultInjectedV2Until = nowTs + 6.0
            faultInjectedScreenType = "shop_menu"
            faultInjectedStarState = .solidWhite
            faultInjectedUnderFire = true
            faultInjectedHP = 72
            msg = "injected:fake_menu_under_fire (#062 shop_menu + solidWhite -> abort_menu_escape for 6s)"
        case "fake_grey_flash":
            faultInjectedV2Until = nowTs + 8.0
            faultInjectedStarState = .greyFlash
            faultInjectedWantedStars = 3
            hudWantedStars = 3
            msg = "injected:fake_grey_flash (3★ grey_flash -> hide_flash_stars stealthHideStop for 8s)"
        case "fake_intimidate_clerk":
            faultInjectedV2Until = nowTs + 8.0
            v2GoalMode = "rob_store"
            faultInjectedInBuilding = true
            faultInjectedClerkPresent = true
            msg = "injected:fake_intimidate_clerk (rob_store+clerk -> intimidate_clerk L2>200, R2==0 for 8s)"
        case "fake_cover_heal":
            faultInjectedV2Until = nowTs + 6.0
            faultInjectedUnderFire = true
            faultInjectedHP = 28
            msg = "injected:fake_cover_heal (hp=28% + under_fire -> cover_heal R1+L1+□ for 6s)"
        case "fake_hollow_red_zone":
            faultInjectedV2Until = nowTs + 8.0
            faultInjectedStarState = .hollow
            faultInjectedRedZone = true
            msg = "injected:fake_hollow_red_zone (hollow star + red_zone -> leave_red_zone for 8s)"
        case "clear_faults":
            activeQTEType = "none"
            qteHoldUntil = 0
            qteStartedAt = 0
            lockpickFalseCooldownUntil = 0
            lockpickHighMotionSeconds = 0
            cameraRecoveryUntil = 0
            qteStatusText = ""
            rightCrackingMode = .none
            leftCrackingMode = .none
            localMetaCenterPrompt = "none"
            if localMetaSceneState == "interact_prompt" { localMetaSceneState = "on_foot" }
            faultInjectedWantedUntil = 0
            faultInjectedWantedStars = 0
            faultInjectedPoliceCentroidX = 0
            faultInjectedSpinUntil = 0
            faultInjectedNpcAttackUntil = 0
            faultInjectedV2Until = 0
            faultInjectedStarState = .none
            faultInjectedHeat = .none
            faultInjectedRedZone = false
            faultInjectedScreenType = ""
            faultInjectedUnderFire = false
            faultInjectedHP = -1
            faultInjectedInBuilding = false
            faultInjectedClerkPresent = false
            v2GoalMode = "explore"
            hudWantedStars = 0
            screenHUDState.wantedStars = 0
            unifiedS0FSM.reset()
            atomicS0Executor.reset()
            msg = "cleared_all_faults"
        default:
            msg = "unknown_fault:\(fault) (supported: fake_lockpick, stale_vlm_lockpick, fake_driving_on_foot, fake_wanted_3stars, fake_stuck_watchdog, fake_spin_in_place, fake_npc_attack, clear_faults)"
        }
        lastFaultInjectionSummary = msg
        appendTimeline(source: "🧪 故障注入", detail: msg)
        return msg
    }

    /// Standalone 60Hz DualSense tick for `.localWorldModelV2`:
    /// Completely bypasses legacy CleanSellCar / atomicS0Executor / SwiftS0 / ANEPerceptor Depth+YOLO,
    /// runs ONLY V2.2-Final on M4 ANE (<=30Hz inference, 60Hz cached output), yields instantly to P0 DualSense,
    /// and feeds human takeover frames into V2.2 rollout recorder for DAgger/RL collection!
    private func syncControllerPacket60Hz_LocalWorldModelV2(now: Date) {
        padTickCounter &+= 1
        let nowTs = now.timeIntervalSinceReferenceDate
        if isConnected && streamFPS > 0 && decoder.latestPixelBuffer() != nil {
            if !computeProfiler.isProfilingEnabled() && !isManualTracePaused {
                syncTraceProfilingState()
            }
            computeProfiler.tickBlock("video")
        }
        activeKeyExpirations = activeKeyExpirations.filter { $0.value > now }
        var currentKeys = Set(activeKeyExpirations.keys)

        var buttons: UInt32 = 0
        var lx: Int16 = 0
        var ly: Int16 = 0
        var rx: Int16 = 0
        var ry: Int16 = 0
        var l2: UInt8 = 0
        var r2: UInt8 = 0

        // Apply manual remote buttons/sticks from Web/UI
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
        if currentKeys.contains("options") { buttons |= UInt32(CB_BTN_OPTIONS) }
        if currentKeys.contains("share") || currentKeys.contains("create") { buttons |= UInt32(CB_BTN_SHARE) }
        if currentKeys.contains("touchpad") { buttons |= UInt32(CB_BTN_TOUCHPAD) }
        if currentKeys.contains("ps") { buttons |= UInt32(CB_BTN_PS) }
        if currentKeys.contains("dpad_up") { buttons |= UInt32(CB_BTN_DPAD_UP) }
        if currentKeys.contains("dpad_down") { buttons |= UInt32(CB_BTN_DPAD_DOWN) }
        if currentKeys.contains("dpad_left") { buttons |= UInt32(CB_BTN_DPAD_LEFT) }
        if currentKeys.contains("dpad_right") { buttons |= UInt32(CB_BTN_DPAD_RIGHT) }
        if let manualL = manualLeftStick {
            lx = Int16((manualL.x * 32000).rounded())
            ly = Int16((manualL.y * 32000).rounded())
        }
        if let manualR = manualRightStick {
            rx = Int16((manualR.x * 32000).rounded())
            ry = Int16((manualR.y * 32000).rounded())
        }
        // Apply timed Web Controller API queue (supports analog L2/R2, sticks, buttons, auto-release on expiry)
        webControlQueue.removeAll { $0.endsAt <= nowTs }
        var hasWebControlStepNow = false
        if let curWeb = webControlQueue.first {
            hasWebControlStepNow = true
            let s = curWeb.step
            lx = Int16(clamping: Int((s.lx * 32767.0).rounded()))
            ly = Int16(clamping: Int((s.ly * 32767.0).rounded()))
            rx = Int16(clamping: Int((s.rx * 32767.0).rounded()))
            ry = Int16(clamping: Int((s.ry * 32767.0).rounded()))
            r2 = UInt8(clamping: Int((s.r2 * 255.0).rounded()))
            l2 = UInt8(clamping: Int((s.l2 * 255.0).rounded()))
            for b in s.buttons {
                currentKeys.insert(b)
                switch b {
                case "cross": buttons |= UInt32(CB_BTN_CROSS)
                case "circle": buttons |= UInt32(CB_BTN_CIRCLE)
                case "square": buttons |= UInt32(CB_BTN_SQUARE)
                case "triangle": buttons |= UInt32(CB_BTN_TRIANGLE)
                case "l1": buttons |= UInt32(CB_BTN_L1)
                case "r1": buttons |= UInt32(CB_BTN_R1)
                case "l2": if l2 == 0 { l2 = 255 }
                case "r2": if r2 == 0 { r2 = 255 }
                case "l3": buttons |= UInt32(CB_BTN_L3)
                case "r3": buttons |= UInt32(CB_BTN_R3)
                case "options": buttons |= UInt32(CB_BTN_OPTIONS)
                case "share", "create": buttons |= UInt32(CB_BTN_SHARE)
                case "touchpad": buttons |= UInt32(CB_BTN_TOUCHPAD)
                case "ps": buttons |= UInt32(CB_BTN_PS)
                case "dpad_up": buttons |= UInt32(CB_BTN_DPAD_UP)
                case "dpad_down": buttons |= UInt32(CB_BTN_DPAD_DOWN)
                case "dpad_left": buttons |= UInt32(CB_BTN_DPAD_LEFT)
                case "dpad_right": buttons |= UInt32(CB_BTN_DPAD_RIGHT)
                default: break
                }
            }
            let rem = max(0, curWeb.endsAt - nowTs)
            currentDecisionSource = String(format: "🕹️ Web Control API (%.2fs)", rem)
        }
        let hasManualRemoteInputNow = hasWebControlStepNow || (nowTs < manualButtonActiveUntil) || !activeKeyExpirations.isEmpty || manualLeftStick != nil || manualRightStick != nil

        // Poll P0 Physical DualSense Controller (always highest priority)
        let pad = physicalGamepad.poll()
        latestHumanAction = ControllerActionSnapshot(
            connected: pad.connected,
            active: pad.isActive,
            keys: Array(pad.activeKeyNames),
            lx: pad.leftX,
            ly: pad.leftY,
            rx: pad.rightX,
            ry: pad.rightY,
            l2: pad.l2State,
            r2: pad.r2State
        )
        if physicalControllerConnected != pad.connected || physicalControllerName != pad.controllerName {
            physicalControllerConnected = pad.connected
            physicalControllerName = pad.controllerName
        }
        if pad.shareJustPressed {
            if isPureTrainingMode {
                if isRecordingEpisode {
                    stopTrainingRecording()
                } else {
                    startTrainingRecording(autoTriggered: false)
                }
            } else {
                toggleV3RolloutRecording()
            }
        }

        // Pure Training Recording Mode: ZERO background AI / ANE / VLM inference for silky-smooth 60 FPS video!
        if isPureTrainingMode {
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = false
            }
            decoder.setAIExtractionEnabled(isRecordingEpisode)
            if pad.connected && pad.isActive {
                lastHumanActiveTime = nowTs
                if !isHumanTakingOver { isHumanTakingOver = true }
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
            }

            if isRecordingEpisode, let pb = decoder.latestPixelBuffer() {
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
                    scene: "training",
                    speedProxy: 0.0,
                    humanKeys: Array(currentKeys).sorted(),
                    aiPredicted: shadowPredictedAction,
                    shadowDiff: lastShadowDiff,
                    jevRoute: "pure_training",
                    jevActivity: "manual"
                )
                let cnt = datasetRecorder.currentFrameCount
                if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                    recordingFrameCount = cnt
                    recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
                }
            }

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
            }
            let normLX = Double(lx) / 32767.0
            let normLY = Double(ly) / 32767.0
            let normRX = Double(rx) / 32767.0
            let normRY = Double(ry) / 32767.0
            let r2Int = Int(r2)
            let l2Int = Int(l2)
            if abs(leftStickX - normLX) > 0.01 { leftStickX = normLX }
            if abs(leftStickY - normLY) > 0.01 { leftStickY = normLY }
            if abs(rightStickX - normRX) > 0.01 { rightStickX = normRX }
            if abs(rightStickY - normRY) > 0.01 { rightStickY = normRY }
            if lastAppliedR2 != r2Int { lastAppliedR2 = r2Int }
            if lastAppliedL2 != l2Int { lastAppliedL2 = l2Int }
            if activeKeys != currentKeys { activeKeys = currentKeys }
            return
        }

        attachV3H264FrameHandler()
        let (gatedPB, gatedSeq): (CVPixelBuffer?, UInt64) = v3FrameGate.lock.withLock {
            (v3FrameGate.latestPB, v3FrameGate.latestSeq)
        }
        let pbNow = gatedPB ?? decoder.latestPixelBuffer()
        let curFrameId: UInt64? = {
            if gatedSeq > 0 { return gatedSeq }
            if let pb = pbNow { return UInt64(bitPattern: Int64(ObjectIdentifier(pb).hashValue)) }
            return nil
        }()
        let projDir = resolvedProjectDir()
        var latestV3Out: V3PipelineOutput? = nil

        if pad.connected && pad.isActive {
            // P0 Physical DualSense Takeover:
            // - Human ALWAYS owns 100% of PS5 controller output
            // - VLM (MLX Assist / Map Search / Pause-to-Plan) is STRICTLY BLOCKED & cancelled
            // - ANE Vision + WorldModel KEEP RUNNING asynchronously (~50 FPS passive) so Depth/SemSeg/S1/Conf stay live!
            lastHumanActiveTime = nowTs
            if !webControlQueue.isEmpty { webControlQueue.removeAll() }
            if !isHumanTakingOver { isHumanTakingOver = true }
            if activeBranch != .humanTakeover { activeBranch = .humanTakeover }
            if v3PausePlanTask != nil {
                v3PausePlanTask?.cancel()
                v3PausePlanTask = nil
                v3PausePlanPhase = .idle
            }
            if mapSearchState.isRunning {
                mapSearchTask?.cancel()
                mapSearchTask = nil
                mapSearchState.isRunning = false
                mapSearchState.phaseZh = "🎮 手把接管已停用 VLM"
            }
            v3VLMOverrideUntilTs = 0
            v3VLMOverrideButtonMask = 0
            if localMetaVLMStatus != "🎮 手把介入中（VLM 已停用 · ANE Vision+WM 持續運行）" {
                localMetaVLMStatus = "🎮 手把介入中（VLM 已停用 · ANE Vision+WM 持續運行）"
            }
            buttons = pad.buttons
            l2 = pad.l2State
            r2 = pad.r2State
            lx = pad.leftX
            ly = pad.leftY
            rx = pad.rightX
            ry = pad.rightY
            currentKeys = pad.activeKeyNames
            currentDecisionSource = "🎮 P0 實體手把接管（\(pad.controllerName) • Vision+WM 持續推論 / VLM 停用）"
            computeProfiler.tickBlock("br_human")

            // Keep Vision + WorldModel running asynchronously on ANE (passive mode: never overrides human controls!)
            decoder.setAIExtractionEnabled(true)
            latestV3Out = worldModelV3.latestOutput
            let qteSnap = activeQTEType
            let needsReattach: Bool = v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = true
                v3FrameGate.passivePreviewOnly = true
                v3FrameGate.projDir = projDir
                v3FrameGate.explicitQTE = qteSnap
                if let pb = pbNow {
                    if v3FrameGate.latestPB == nil || (v3FrameGate.latestPB! !== pb) {
                        let missedCallback = (v3FrameGate.latestPB != nil)
                        v3FrameGate.latestPB = pb
                        v3FrameGate.latestSeq &+= 1
                        return missedCallback
                    }
                }
                return false
            }
            if needsReattach {
                attachV3H264FrameHandler(force: true)
            }
            Self.kickV3EventInference(
                gate: v3FrameGate,
                decoder: decoder,
                wm: worldModelV3,
                profiler: computeProfiler,
                queue: v3InferQueue
            )
        } else {
            if isHumanTakingOver && (nowTs - lastHumanActiveTime > 0.65) {
                isHumanTakingOver = false
                if localMetaVLMStatus.hasPrefix("🎮 手把介入中") {
                    localMetaVLMStatus = worldModelV3.vlmAssistEnabled
                        ? "💤 休眠中（V3 按需喚醒 · 0% GPU）"
                        : "🔇 已關閉（V3 單一思維鏈純 ANE · 0% GPU）"
                }
            }
            if hasManualRemoteInputNow {
                // UI Manual Controller Takeover: block VLM, keep ANE Vision + WorldModel running asynchronously!
                if v3PausePlanTask != nil {
                    v3PausePlanTask?.cancel()
                    v3PausePlanTask = nil
                    v3PausePlanPhase = .idle
                }
                v3VLMOverrideUntilTs = 0
                v3VLMOverrideButtonMask = 0
                decoder.setAIExtractionEnabled(true)
                latestV3Out = worldModelV3.latestOutput
                let qteSnap = activeQTEType
                let needsReattach: Bool = v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = true
                    v3FrameGate.passivePreviewOnly = true
                    v3FrameGate.projDir = projDir
                    v3FrameGate.explicitQTE = qteSnap
                    if let pb = pbNow {
                        if v3FrameGate.latestPB == nil || (v3FrameGate.latestPB! !== pb) {
                            let missedCallback = (v3FrameGate.latestPB != nil)
                            v3FrameGate.latestPB = pb
                            v3FrameGate.latestSeq &+= 1
                            return missedCallback
                        }
                    }
                    return false
                }
                if needsReattach {
                    attachV3H264FrameHandler(force: true)
                }
                Self.kickV3EventInference(
                    gate: v3FrameGate,
                    decoder: decoder,
                    wm: worldModelV3,
                    profiler: computeProfiler,
                    queue: v3InferQueue
                )
            } else if isAIRunning || fsdLiveHUDEnabled {
                let inPauseToPlanHandshake: Bool = (
                    v3PausePlanPhase == .pausingGame
                    || v3PausePlanPhase == .planningWithS2
                    || v3PausePlanPhase == .resumingGame
                    || v3PausePlanPhase == .aligningStep
                )
                let passivePreviewOnly = (!isAIRunning) || inPauseToPlanHandshake
                decoder.setAIExtractionEnabled(true)
                // 1. Instantly read latest cached V2.2 output (0ms main-thread stall!) to drive 60Hz DualSense packets smoothly
                let cachedOut = worldModelV3.latestOutput
                latestV3Out = cachedOut
                if isLiveControl && !passivePreviewOnly && minimalFSM.isActive {
                    let dtNow: Double = {
                        let raw = minimalFSMLastTickTs > 0 ? (nowTs - minimalFSMLastTickTs) : (1.0 / 60.0)
                        minimalFSMLastTickTs = nowTs
                        return min(max(raw, 1.0 / 120.0), 0.1)
                    }()
                    let mlAct = MinimalAction(
                        lx: Double(cachedOut.lx) / 32767.0,
                        ly: Double(cachedOut.ly) / 32767.0,
                        rx: Double(cachedOut.rx) / 32767.0,
                        ry: Double(cachedOut.ry) / 32767.0,
                        r2: Double(cachedOut.r2) / 255.0,
                        l2: Double(cachedOut.l2) / 255.0,
                        buttons: cachedOut.activeKeys,
                        tag: cachedOut.fsmOverride
                    )
                    let obs = MinimalObs(
                        s1: cachedOut.s1.state.rawValue,
                        motion: cachedOut.s1.motionEma,
                        zDelta: Double(cachedOut.v3.zDelta),
                        dt: dtNow,
                        engineRunning: worldModelV3.isVehicleEngineConfirmedRunning,
                        mlAct: mlAct,
                        rawFrame: pbNow
                    )
                    let dryRunNow = minimalFSM.isDryRun
                    if let fsmRes = minimalFSM.step(obs: obs) {
                        if !dryRunNow {
                            if fsmRes.emergencyStop {
                                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                                minimalFSMLastTickTs = 0
                                currentDecisionSource = "🛑 MinimalFSM 急停：\(fsmRes.stopReason ?? "guard")"
                                appendTimeline(source: "🛑 MinimalFSM", detail: "觸發靜態守護急停：\(fsmRes.stopReason ?? "unknown")")
                            } else if fsmRes.taskDone {
                                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                                minimalFSMLastTickTs = 0
                                currentDecisionSource = "✅ MinimalFSM 完成 [\(minimalFSM.currentEntrySkill)]"
                                appendTimeline(source: "✅ MinimalFSM", detail: "動態腳本完成：\(minimalFSM.currentEntrySkill)")
                            } else {
                                let act = fsmRes.action
                                lx = Int16(clamping: Int((max(-1.0, min(1.0, act.lx)) * 32767.0).rounded()))
                                ly = Int16(clamping: Int((max(-1.0, min(1.0, act.ly)) * 32767.0).rounded()))
                                rx = Int16(clamping: Int((max(-1.0, min(1.0, act.rx)) * 32767.0).rounded()))
                                ry = Int16(clamping: Int((max(-1.0, min(1.0, act.ry)) * 32767.0).rounded()))
                                r2 = UInt8(clamping: Int((max(0.0, min(1.0, act.r2)) * 255.0).rounded()))
                                l2 = UInt8(clamping: Int((max(0.0, min(1.0, act.l2)) * 255.0).rounded()))
                                var mask: UInt32 = 0
                                for bName in act.buttons {
                                    mask |= Self.buttonMaskForV3VLM(bName)
                                }
                                buttons = mask
                                currentKeys = Set(act.buttons)
                                currentDecisionSource = "⚡ MinimalFSM [\(act.tag)]"
                            }
                        } else if cachedOut.valid {
                            lx = cachedOut.lx; ly = cachedOut.ly; rx = cachedOut.rx; ry = cachedOut.ry
                            r2 = cachedOut.r2; l2 = cachedOut.l2; buttons = cachedOut.buttons; currentKeys = Set(cachedOut.activeKeys)
                        }
                    }
                } else if cachedOut.valid {
                    minimalFSMLastTickTs = 0
                    if isLiveControl && !passivePreviewOnly {
                        if nowTs < v3VLMOverrideUntilTs && v3VLMOverrideButtonMask != 0 {
                            // Execute short 0.24s button pulse decided by on-demand GPU MLX VLM assist!
                            lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
                            buttons = v3VLMOverrideButtonMask
                            currentKeys = v3VLMOverrideKeyName.isEmpty ? [] : [v3VLMOverrideKeyName]
                        } else {
                            lx = cachedOut.lx
                            ly = cachedOut.ly
                            rx = cachedOut.rx
                            ry = cachedOut.ry
                            r2 = cachedOut.r2
                            l2 = cachedOut.l2
                            buttons = cachedOut.buttons
                            currentKeys = Set(cachedOut.activeKeys)
                        }
                    }
                    let mappedBranch: AgentBranch = {
                        switch cachedOut.s1.state {
                        case .inVehicle: return .driving
                        case .menu, .map: return .menuOCR
                        case .cutscene, .loading: return .cutsceneDialogue
                        case .inCombat: return .combat
                        default: return .onFootCV
                        }
                    }()
                    if activeBranch != mappedBranch { activeBranch = mappedBranch }
                }
                // 2. H.264 1:1 Event-Driven Dispatch (up to 60 FPS, ZERO artificial throttle, self-healing if callback was ever cleared!)
                let ocrLinesNow = v3LiveOCRLines.isEmpty ? lastANE.allOCRTexts : v3LiveOCRLines
                let ocrJoinedNow = ocrLinesNow.joined(separator: " ")
                let isKeyClonerMenuNow = SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: ocrLinesNow)
                let isLockedDoorNow = CleanSellCarController.hasLockedDoorPrompt(ocrLinesNow)
                let isHoodOrTrunkNow = CleanSellCarController.isHoodOrTrunkPrompt(ocrLinesNow)
                let isPassengerSeatNow = CleanSellCarController.isPassengerSeatPrompt(ocrLinesNow)
                let qteSnap: String = {
                    if activeQTEType != "none" && !activeQTEType.isEmpty {
                        return activeQTEType
                    }
                    let ocrQTE = (v3LiveOCRQTEType != "none") ? v3LiveOCRQTEType : lastANE.qteType
                    if ocrQTE == "key_cloner" && isKeyClonerMenuNow {
                        return ""
                    }
                    return (ocrQTE != "none") ? ocrQTE : ""
                }()
                let mapSearchNow = mapSearchState.isRunning
                let payNSpraySellNow = MenuIntentVLMOnlyGate.isPayNSpraySellMenu(ocrLinesNow)
                    || ocrJoinedNow.contains("出售載具")
                    || ocrJoinedNow.contains("賣出載具")
                    || ocrJoinedNow.contains("Sell Vehicle")
                    || (ocrJoinedNow.contains("給點顏色") && (ocrJoinedNow.contains("修復") || ocrJoinedNow.contains("出售") || ocrJoinedNow.contains("噴漆")))
                if (ocrJoinedNow.contains("沒有興趣") || ocrJoinedNow.contains("不感興趣") || ocrJoinedNow.contains("無法出售"))
                    && worldModelV3.latestOutput.s2.presetKey == "steal_and_sell_car"
                    && worldModelV3.latestOutput.s1.state == .inVehicle {
                    worldModelV3.notifyUnsellableVehicle(nowTs: Date().timeIntervalSinceReferenceDate)
                    appendTimeline(source: "🚫 V3 Harness", detail: "OCR 偵測噴漆店拒收載具 → 自動下車換偷街車")
                }
                let needsReattach: Bool = v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = true
                    v3FrameGate.passivePreviewOnly = passivePreviewOnly
                    v3FrameGate.projDir = projDir
                    v3FrameGate.explicitQTE = qteSnap
                    v3FrameGate.mapSearchRunning = mapSearchNow
                    v3FrameGate.payNSpraySellMenu = payNSpraySellNow
                    v3FrameGate.isKeyClonerDoorMenu = isKeyClonerMenuNow
                    v3FrameGate.isLockedDoorPrompt = isLockedDoorNow
                    v3FrameGate.isHoodOrTrunkPrompt = isHoodOrTrunkNow
                    v3FrameGate.isPassengerSeatPrompt = isPassengerSeatNow
                    if let pb = pbNow {
                        if v3FrameGate.latestPB == nil || (v3FrameGate.latestPB! !== pb) {
                            let missedCallback = (v3FrameGate.latestPB != nil)
                            v3FrameGate.latestPB = pb
                            v3FrameGate.latestSeq &+= 1
                            return missedCallback
                        }
                    }
                    return false
                }
                if needsReattach {
                    attachV3H264FrameHandler(force: true)
                }
                Self.kickV3EventInference(
                    gate: v3FrameGate,
                    decoder: decoder,
                    wm: worldModelV3,
                    profiler: computeProfiler,
                    queue: v3InferQueue
                )
            } else if worldModelV3.isRecordingRollout, let pb = pbNow {
                v3FrameGate.lock.withLock { v3FrameGate.autoRunActive = false }
                // Allow recording V2.2 rollout even while AI is paused (captures human/idle shadow frames)
                latestV3Out = worldModelV3.recordHumanTakeoverFrame(
                    pixelBuffer: pb,
                    nowTs: nowTs,
                    lx: lx, ly: ly, rx: rx, ry: ry,
                    r2: r2, l2: l2,
                    buttons: buttons,
                    activeKeys: Array(currentKeys).sorted(),
                    projectDir: projDir,
                    frameId: curFrameId
                )
            } else {
                v3FrameGate.lock.withLock { v3FrameGate.autoRunActive = false }
            }
        }

        // Throttled ~10 Hz SwiftUI telemetry sync for V2.2 live panel (zero 60Hz redraw storm)
        if (nowTs - v3LastUISyncAt) >= 0.10 {
            v3LastUISyncAt = nowTs
            let recNow = worldModelV3.isRecordingRollout
            if isV3RolloutRecording != recNow { isV3RolloutRecording = recNow }
            let recCnt = worldModelV3.recordedFrameCount
            if v3RecordedFrameCount != recCnt { v3RecordedFrameCount = recCnt }
            let stText = worldModelV3.statusSummary
            if v3StatusText != stText { v3StatusText = stText }
            let goalNow = worldModelV3.currentGoalText
            if v3GoalText != goalNow { v3GoalText = goalNow }
            let rulesNow = worldModelV3.ruleEngine.statusEntries()
            if v3RuleEntries != rulesNow { v3RuleEntries = rulesNow }
            // Direct 60 FPS previews are rendered via worldModelV3.previewRelay (CALayer);
            // only populate @Published fallback once so SwiftUI avoids redundant image diffing!
            if v3DepthPreview == nil, let depthImg = worldModelV3.latestDepthPreview {
                v3DepthPreview = depthImg
            }
            if v3SemSegPreview == nil, let semImg = worldModelV3.latestSemSegPreview {
                v3SemSegPreview = semImg
            }
            if let out = latestV3Out, out.valid {
                v3Output = out
                if !isHumanTakingOver && !hasManualRemoteInputNow && isAIRunning {
                    if currentDecisionSource != out.explanationZh {
                        currentDecisionSource = out.explanationZh
                    }
                    let msInt = Int(out.totalAneMs.rounded())
                    if fastLoopLatencyMs != msInt { fastLoopLatencyMs = msInt }
                    let liveFPS = (worldModelV3.liveInferenceFPS * 10.0).rounded() / 10.0
                    if abs(aiActionFPS - liveFPS) >= 0.1 { aiActionFPS = liveFPS }
                    let summaryLine = String(
                        format: "🧠 V3 [%@ • %@] %.1fms | Risk=%.0f%% Conf=%.0f%% OOD=%.0f%% | %@",
                        out.s1.state.rawValue, out.s2.activeNode.id, out.totalAneMs,
                        out.s0.riskProbCal * 100, out.s0.actConf * 100, out.s0.oodConf * 100,
                        out.fsmOverride
                    )
                    if fastLoopSummary != summaryLine { fastLoopSummary = summaryLine }
                    if activeBranchOutputSummary != summaryLine { activeBranchOutputSummary = summaryLine }

                    // 1) Auto Double-Tap R3 camera recenter when newly seated in vehicle (fixes angled side-view chase cam!)
                    let inVehNow = (out.s1.state == .inVehicle)
                    if inVehNow && !v3PrevS1WasInVehicle && isLiveControl && (nowTs - v3LastAutoR3RecenterAt) >= 8.0 {
                        v3LastAutoR3RecenterAt = nowTs
                        triggerDoubleTapR3CameraRecenter(reason: "V3 上車自動雙按 R3 回正車尾鏡頭")
                    }
                    v3PrevS1WasInVehicle = inVehNow

                    // 2) Harness Stage 4: Auto-mark nearest Pay 'n' Spray on map when `steal_and_sell_car` enters `mark_paynspray_map`!
                    // Respects `vlmAssistEnabled` and never wakes VLM during or right after human controller input (1.5s cooldown).
                    let humanQuiet = !isHumanTakingOver && !hasManualRemoteInputNow && (nowTs - lastHumanActiveTime) >= 1.5
                    if worldModelV3.vlmAssistEnabled && humanQuiet && !mapSearchState.isRunning && worldModelV3.consumeMapMarkSprayShopRequest(nowTs: nowTs) {
                        appendTimeline(source: "🗺️ V3 Harness", detail: "已上車發動 → 自動啟動 VLM 地圖搜尋並標記最近「給點顏色噴漆店」")
                        startVLMMapSearch(query: "給點顏色噴漆店", autoCloseMap: true, resumeAIOnFinish: true)
                    }

                    // 3) On-demand GPU MLX VLM wake-up (strictly gated by `vlmAssistEnabled` & `vlmMapAndSellOnly`!).
                    // Completely dormant (0% GPU) during normal 55-60 FPS ANE driving/on-foot play or whenever human touches controller.
                    if worldModelV3.vlmAssistEnabled && humanQuiet && !mapSearchState.isRunning && !v3VLMAssistInFlight && isLocalMetaVLMEnabled,
                       let vlmReq = worldModelV3.consumeVLMAssistRequest(nowTs: nowTs) {
                        v3VLMAssistInFlight = true
                        let liveNow = isLiveControl
                        Task { [weak self] in
                            await self?.runV3LocalMLXVLMAssist(request: vlmReq, isLive: liveNow)
                        }
                    }
                }
            }
        }

        // Also feed legacy TrainingDatasetRecorder if user explicitly started Training Mode recording
        if isRecordingEpisode, let pb = pbNow {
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
                scene: v3Output.s1.state.rawValue,
                speedProxy: v3Output.s1.motionEma,
                humanKeys: Array(currentKeys).sorted(),
                aiPredicted: shadowPredictedAction,
                shadowDiff: lastShadowDiff,
                jevRoute: "v3_world_model",
                jevActivity: v3Output.s2.activeNode.id
            )
            let cnt = datasetRecorder.currentFrameCount
            if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                recordingFrameCount = cnt
                recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
            }
        }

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
            if abs(Int(lx)) > 1000 || abs(Int(ly)) > 1000 { computeProfiler.tickBlock("out_lstick") }
            if abs(Int(rx)) > 1000 || abs(Int(ry)) > 1000 { computeProfiler.tickBlock("out_rstick") }
            if r2 > 5 || l2 > 5 { computeProfiler.tickBlock("out_triggers") }
            if buttons != 0 { computeProfiler.tickBlock("out_buttons") }

            if isAIRunning && (nowTs - lastControllerLogTime >= 0.50) {
                lastControllerLogTime = nowTs
                lastTxSummary = "R2=\(r2) L2=\(l2) L=(\(lx),\(ly)) R=(\(rx),\(ry)) btn=\(Array(currentKeys).sorted().joined(separator: "+"))"
            }
        }

        let normLX = Double(lx) / 32767.0
        let normLY = Double(ly) / 32767.0
        let normRX = Double(rx) / 32767.0
        let normRY = Double(ry) / 32767.0
        if lastAppliedR2 != Int(r2) { lastAppliedR2 = Int(r2) }
        if lastAppliedL2 != Int(l2) { lastAppliedL2 = Int(l2) }
        if abs(lastAppliedLX - Int(lx)) > 400 || (lx == 0 && lastAppliedLX != 0) { lastAppliedLX = Int(lx) }
        if abs(lastAppliedLY - Int(ly)) > 400 || (ly == 0 && lastAppliedLY != 0) { lastAppliedLY = Int(ly) }
        if activeKeys != currentKeys { activeKeys = currentKeys }
        if abs(leftStickX - normLX) > 0.04 || (lx == 0 && leftStickX != 0) { leftStickX = normLX }
        if abs(leftStickY - normLY) > 0.04 || (ly == 0 && leftStickY != 0) { leftStickY = normLY }
        if abs(rightStickX - normRX) > 0.04 || (rx == 0 && rightStickX != 0) { rightStickX = normRX }
        if abs(rightStickY - normRY) > 0.04 || (ry == 0 && rightStickY != 0) { rightStickY = normRY }
    }

    private func syncControllerPacket60Hz() {
        let now = Date()
        if enginePreset == .localWorldModelV2 {
            syncControllerPacket60Hz_LocalWorldModelV2(now: now)
            return
        }
        padTickCounter &+= 1
        if isConnected && streamFPS > 0 && decoder.latestPixelBuffer() != nil {
            if !computeProfiler.isProfilingEnabled() && !isManualTracePaused {
                syncTraceProfilingState()
            }
            computeProfiler.tickBlock("video")
        }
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
        if currentKeys.contains("share") || currentKeys.contains("create") { buttons |= UInt32(CB_BTN_SHARE) }
        if currentKeys.contains("touchpad") { buttons |= UInt32(CB_BTN_TOUCHPAD) }
        if currentKeys.contains("ps") { buttons |= UInt32(CB_BTN_PS) }
        if currentKeys.contains("dpad_up") { buttons |= UInt32(CB_BTN_DPAD_UP) }
        if currentKeys.contains("dpad_down") { buttons |= UInt32(CB_BTN_DPAD_DOWN) }
        if currentKeys.contains("dpad_left") { buttons |= UInt32(CB_BTN_DPAD_LEFT) }
        if currentKeys.contains("dpad_right") { buttons |= UInt32(CB_BTN_DPAD_RIGHT) }

        // Apply active AI analog triggers (unless manual key overrides)
        if let analog = activeAnalog {
            if r2 == 0 { r2 = analog.r2State }
            if l2 == 0 { l2 = analog.l2State }
        }

        // Watchdog Unstuck Override takes priority over AI throttle/steering!
        if let override = watchdogOverride {
            if !isConfirmedDriving {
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
                if currentKeys.contains("dpad_up") {
                    buttons |= UInt32(CB_BTN_DPAD_UP)
                }
                if currentKeys.contains("dpad_down") {
                    buttons |= UInt32(CB_BTN_DPAD_DOWN)
                }
                if currentKeys.contains("dpad_left") {
                    buttons |= UInt32(CB_BTN_DPAD_LEFT)
                }
                if currentKeys.contains("dpad_right") {
                    buttons |= UInt32(CB_BTN_DPAD_RIGHT)
                }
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
        if !moduleToggles.enableP1QTE || v2GoalMode == "sell_car" || v2GoalMode == "city_cruise" {
            if isQTEActive {
                activeQTEType = "none"
                qteHoldUntil = 0
                qteStatusText = ""
            }
        } else if isAIRunning && isLiveControl {
            let nowTs = now.timeIntervalSinceReferenceDate
            let cv = decoder.latestDirectCV()
            let prevQTE = activeQTEType
            let notMenu = (activeBranch != .menuOCR && cachedVisionScene != "menu_or_cutscene" && cachedVisionScene != "menu")

            // Track stationary seated time & true driving confirmation for Stage-2 Ignition Hotwire detection
            // (NEVER let the 2-3s door-closing camera swing falsely latch curriculumEngineStarted = true!)
            let sinceDoorUnlockSec = lastLockedDoorTriangleAt > 0 ? (nowTs - lastLockedDoorTriangleAt) : 99.0
            let openCForEngine = lastANE.depthAvailable ? lastANE.depthCenterOpen : cv.forwardCenterOpen
            if isConfirmedDriving && !isQTEActive {
                if !curriculumEngineStarted {
                    if latestSwiftS0MotionEnergy < 0.014 {
                        seatedIdleNoMoveSec += (1.0 / 60.0)
                        engineMovingConfirmSec = 0
                    } else if (lastAppliedR2 >= 60 || lastAppliedL2 >= 60) && latestSwiftS0MotionEnergy >= 0.018 {
                        seatedIdleNoMoveSec = 0
                        engineMovingConfirmSec += (1.0 / 60.0)
                        if QTEIgnitionAndSafetyPolicy.shouldConfirmEngineStarted(
                            inVehicle: true,
                            throttleR2: lastAppliedR2,
                            brakeL2: lastAppliedL2,
                            motionEnergy: latestSwiftS0MotionEnergy,
                            sustainedMovingSec: engineMovingConfirmSec,
                            sinceDoorUnlockSec: sinceDoorUnlockSec
                        ) {
                            curriculumEngineStarted = true
                            deadEngineHotwirePending = false
                        }
                    } else {
                        // Camera swing while coasting / door closing -> do NOT latch engineStarted!
                        engineMovingConfirmSec = 0
                    }
                    deadEngineThrottleStallSec = 0
                } else {
                    // Engine thought to be started, yet car sits completely motionless in an open lot under R2/L2>=80 -> reopen Stage-2 (R) hotwire!
                    if (lastAppliedR2 >= 80 || lastAppliedL2 >= 80) && latestSwiftS0MotionEnergy < 0.010 && openCForEngine >= 0.28 {
                        deadEngineThrottleStallSec += (1.0 / 60.0)
                        if QTEIgnitionAndSafetyPolicy.shouldReopenDeadEngineHotwire(
                            inVehicle: true,
                            engineStarted: true,
                            inCooldown: nowTs < ignitionHotwireCooldownUntil || nowTs < lockpickFalseCooldownUntil,
                            throttleR2: lastAppliedR2,
                            stationaryUnderThrottleSec: deadEngineThrottleStallSec,
                            motionEnergy: latestSwiftS0MotionEnergy,
                            depthOpenC: openCForEngine,
                            brakeL2: lastAppliedL2
                        ) {
                            curriculumEngineStarted = false
                            deadEngineThrottleStallSec = 0
                            seatedIdleNoMoveSec = 1.6
                            deadEngineHotwirePending = true
                            appendTimeline(source: "🔑 重啟階段2點火", detail: "開闊場地踩油門 R2=\(lastAppliedR2) 靜止 >2s → 判定引擎未發動，觸發階段2 (R) 點火")
                        }
                    } else {
                        deadEngineThrottleStallSec = 0
                    }
                }
            } else if !isConfirmedDriving {
                seatedIdleNoMoveSec = 0
                engineMovingConfirmSec = 0
                deadEngineThrottleStallSec = 0
                deadEngineHotwirePending = false
                if ignitionHotwireActive { ignitionHotwireActive = false }
            }

            // --- TOP-PRIORITY FAKE-QTE CIRCUIT BREAKER (runs BEFORE `if let matched` so a stale VLM prompt can NEVER deadlock!) ---
            var circuitTrippedNow = false
            if activeQTEType == "lockpick_r" || activeQTEType == "lockpick_l" {
                let ctrl = (activeQTEType == "lockpick_r") ? rightLockpickController : leftLockpickController
                let hasAmmoHUDNow = lastANE.topRightStatusTexts.contains { txt in
                    let trimmed = txt.trimmingCharacters(in: .whitespacesAndNewlines)
                    let digits = trimmed.filter(\.isNumber)
                    return digits.count >= 2 && !trimmed.contains(":") && !trimmed.contains("%") && !trimmed.contains("$")
                }
                if ctrl.phase == .lockedHold || cv.redGlowRatio >= 0.025 {
                    lockpickSweetSpotHoldSec += (1.0 / 60.0)
                    lockpickPostGlowDropSec = 0
                } else if lockpickSweetSpotHoldSec >= 0.45 && cv.redGlowRatio < 0.005 {
                    lockpickPostGlowDropSec += (1.0 / 60.0)
                }
                let lockpickUnlockedNow = (lockpickSweetSpotHoldSec >= 0.45 && lockpickPostGlowDropSec >= 0.25 && !hasAmmoHUDNow)
                if cv.redGlowRatio < 0.004 && currentPixelDiff >= 0.018 {
                    lockpickHighMotionSeconds += (1.0 / 60.0)
                } else if cv.redGlowRatio >= 0.004 {
                    lockpickHighMotionSeconds = 0
                }
                let sweptEmptyFullCircle = ctrl.noGlowSweepRad > (Double.pi * 2.0 * 1.15)
                let isSpinningWorldCamera = !ignitionHotwireActive && lockpickHighMotionSeconds >= 1.10
                let qteElapsedSec = qteStartedAt > 0 ? (nowTs - qteStartedAt) : 0.0
                let hitHardCap = QTEIgnitionAndSafetyPolicy.shouldAbortStaleLockpick(
                    elapsedSec: qteElapsedSec,
                    sweetSpotHoldSec: lockpickSweetSpotHoldSec,
                    redGlowRatio: cv.redGlowRatio,
                    unlockedNow: lockpickUnlockedNow
                )
                let ammoHUDVeto = hasAmmoHUDNow && cv.redGlowRatio < 0.004 && lastANE.qteType != "lockpick_r" && lastANE.qteType != "lockpick_l"
                let drivingAbort = isConfirmedDriving && (!ignitionHotwireActive || latestSwiftS0MotionEnergy >= 0.025)
                if lockpickUnlockedNow || drivingAbort || sweptEmptyFullCircle || isSpinningWorldCamera || hitHardCap || ammoHUDVeto {
                    circuitTrippedNow = true
                    let exitReason: String
                    if lockpickUnlockedNow {
                        exitReason = ignitionHotwireActive
                            ? "車內點火紅光鎖定 \(String(format: "%.2fs", lockpickSweetSpotHoldSec)) 後啟動引擎！"
                            : "車門勾鎖紅光鎖定 \(String(format: "%.2fs", lockpickSweetSpotHoldSec)) 後解鎖成功！"
                    } else if drivingAbort {
                        exitReason = "已進車開始移動駕駛"
                    } else if ammoHUDVeto {
                        exitReason = "偵測持槍彈藥HUD（槍準心非鎖環）"
                    } else if isSpinningWorldCamera {
                        exitReason = "R轉動造成背景劇烈旋轉(pixelDiff=\(String(format: "%.3f", currentPixelDiff)))，是在轉鏡頭而非鎖芯"
                    } else if sweptEmptyFullCircle {
                        exitReason = ignitionHotwireActive ? "車內 360° 掃描無點火鎖環，直接放行油門" : "360° 空轉無紅光（非撬鎖環）"
                    } else if lockpickSweetSpotHoldSec >= 4.5 {
                        exitReason = "紅光持續鎖定 \(String(format: "%.1fs", lockpickSweetSpotHoldSec)) 未解鎖（紅車烤漆/尾燈誤判），立即熔斷"
                    } else {
                        exitReason = "11.5秒硬上限熔斷"
                    }
                    let wasHotwire = ignitionHotwireActive
                    activeQTEType = "none"
                    qteHoldUntil = 0
                    qteStartedAt = 0
                    lockpickHighMotionSeconds = 0
                    lockpickSweetSpotHoldSec = 0
                    lockpickPostGlowDropSec = 0
                    qteStatusText = ""
                    rightCrackingMode = .none
                    leftCrackingMode = .none
                    ignitionHotwireActive = false
                    seatedIdleNoMoveSec = 0
                    let realHotwireJustCompleted = lockpickUnlockedNow && !hitHardCap
                    if realHotwireJustCompleted {
                        if wasHotwire {
                            // Stage-2 Ignition Hotwire succeeded -> Engine is RUNNING!
                            lockpickFalseCooldownUntil = nowTs + 15.0
                            ignitionHotwireCooldownUntil = nowTs + 20.0
                            lastDrivingLatched = true
                            lastConfirmedDrivingTime = nowTs
                            curriculumEngineStarted = true
                            curriculumLastSeatedAt = nowTs
                            activeBranch = .driving
                            localMetaCenterPrompt = "none"
                            localMetaSceneState = "driving"
                            currentDecisionSource = "✅ 車內點火 QTE 成功 → 引擎發動並鎖定駕車"
                            appendTimeline(source: "✅ 點火發動成功", detail: "\(exitReason) → 開始駕駛巡航")
                        } else {
                            // Stage-1 Door Lockpick succeeded -> Brief 3.2s cooldown for door entry, keep curriculumEngineStarted=false so Stage-2 Ignition Hotwire can fire if needed!
                            lockpickFalseCooldownUntil = nowTs + 3.2
                            lastDrivingLatched = true
                            lastConfirmedDrivingTime = nowTs
                            curriculumLastSeatedAt = nowTs
                            activeBranch = .driving
                            localMetaCenterPrompt = "none"
                            localMetaSceneState = "driving"
                            currentDecisionSource = "✅ 車門勾鎖成功 → 入座準備點火駕車"
                            appendTimeline(source: "✅ 車門解鎖成功", detail: "\(exitReason) → 準備入座／階段2點火")
                        }
                    } else if wasHotwire {
                        ignitionHotwireCooldownUntil = nowTs + 15.0
                        curriculumEngineStarted = true
                        currentDecisionSource = "🚗 結束車內點火探測 → 恢復油門巡航"
                        appendTimeline(source: "🚗 點火探測結束", detail: exitReason)
                    } else if !isConfirmedDriving {
                        lockpickFalseCooldownUntil = nowTs + 12.0
                        lastAutoEnterCarTriangleTime = 0
                        lastLockedDoorTriangleAt = 0
                        curriculumLastTriangleAt = 0
                        cameraRecoveryUntil = nowTs + 1.35
                        if localMetaCenterPrompt == "lockpick" {
                            localMetaCenterPrompt = "none"
                        }
                        if localMetaSceneState == "interact_prompt" {
                            localMetaSceneState = "on_foot"
                        }
                        urgentVLMWakeRequested = true
                        currentDecisionSource = "🛡️ 假QTE熔斷回正：\(exitReason)"
                        appendTimeline(source: "🛡️ 假QTE熔斷", detail: "\(exitReason) → 冷卻12s + 0.7s鏡頭回正")
                    }
                }
            }

            if activeQTEType == "mash_square"
                && QTEIgnitionAndSafetyPolicy.shouldAbortMashSquare(
                    qteElapsedSec: nowTs - qteStartedAt,
                    squarePinkRatio: cv.squarePinkRatio,
                    takingDamage: lastANE.lightweightCV.hud.takingDamage
                ) {
                circuitTrippedNow = true
                activeQTEType = "none"
                qteHoldUntil = 0
                qteStatusText = "待命"
                mashSquareCooldownUntil = nowTs + 12.0
                currentDecisionSource = "🛡️ □ QTE 無脈衝超時 5.5s → 熔斷退出並冷卻 12s"
                appendTimeline(source: "🛡️ 假□QTE熔斷", detail: "□脈衝=0% 且無受擊持續 5.5s → 自動退出避免卡死")
            }

            if !circuitTrippedNow, notMenu, let matched = detectQTESignal(cv: cv, nowTs: nowTs, isDriving: isConfirmedDriving) {
                if activeQTEType != matched.type {
                    handoffToQTE(type: matched.type, reason: matched.reason, nowTs: nowTs)
                } else {
                    // Refresh hold timer while signal remains active (keep lockpick alive across pin transitions!)
                    switch matched.type {
                    case "mash_square":
                        qteHoldUntil = max(qteHoldUntil, nowTs + 0.90)
                        qteStatusText = "⚡ System-0 QTE：15Hz 狂按 □ 方塊（打架/拉人掙脫，Depth/YOLO 暫停）"
                    case "lockpick_r", "lockpick_l":
                        qteHoldUntil = max(qteHoldUntil, nowTs + 4.2)
                    case "key_cloner":
                        qteHoldUntil = max(qteHoldUntil, nowTs + 0.90)
                        qteStatusText = "📡 System-0 QTE：遙控器複製訊號對齊（Depth/YOLO 暫停）"
                    default:
                        qteHoldUntil = max(qteHoldUntil, nowTs + 0.30)
                        qteStatusText = "⚡ System-0 瞬時互動：立刻按 \(matched.type.dropFirst("prompt_tap:".count).uppercased())"
                    }
                }
            } else if activeQTEType == "lockpick_r" || activeQTEType == "lockpick_l" {
                let ctrl = (activeQTEType == "lockpick_r") ? rightLockpickController : leftLockpickController
                // Stay locked in lockpick while actively approaching/holding a red sweet spot;
                // exit immediately if car started driving OR swept >415° with zero glow!
                let sweptEmptyFullCircle = ctrl.noGlowSweepRad > (Double.pi * 2.0 * 1.15)
                let drivingDone = isConfirmedDriving && (!ignitionHotwireActive || latestSwiftS0MotionEnergy >= 0.025)
                if drivingDone || sweptEmptyFullCircle || nowTs > qteHoldUntil {
                    let exitReason = drivingDone ? "已進車開始駕駛" : (sweptEmptyFullCircle ? "360° 掃描無紅光，鎖已解開或非鎖環" : "逾時結束")
                    activeQTEType = "none"
                    qteStatusText = ""
                    rightCrackingMode = .none
                    leftCrackingMode = .none
                    ignitionHotwireActive = false
                    appendTimeline(source: "⚡ Layer 0 QTE", detail: "勾鎖 QTE 結束（\(exitReason)），恢復 Depth/YOLO 與主迴圈")
                } else if ctrl.phase != .search || cv.redGlowRatio >= 0.0045 {
                    qteHoldUntil = max(qteHoldUntil, nowTs + 2.5)
                }
            } else if nowTs > qteHoldUntil {
                if activeQTEType != "none" {
                    activeQTEType = "none"
                    qteStatusText = ""
                    rightCrackingMode = .none
                    leftCrackingMode = .none
                    appendTimeline(source: "⚡ Layer 0 QTE", detail: "QTE 結束，恢復 DepthAnything / YOLO 與快迴圈")
                }
            }

            if activeQTEType != "none" && prevQTE != activeQTEType {
                currentDecisionSource = qteStatusText
            }

            if activeQTEType != "none" {
                computeProfiler.tickBlock("qte")
                // Preempt ALL driving/walking/cancel inputs so 100% bandwidth serves the QTE!
                r2 = 0; l2 = 0; lx = 0; ly = 0; rx = 0; ry = 0
                currentKeys.remove("r2"); currentKeys.remove("l2")
                if !activeQTEType.hasPrefix("prompt_tap:") {
                    buttons &= ~(UInt32(CB_BTN_TRIANGLE) | UInt32(CB_BTN_CIRCLE))
                    currentKeys.remove("triangle"); currentKeys.remove("circle")
                }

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
                case let tap where tap.hasPrefix("prompt_tap:"):
                    let btn = String(tap.dropFirst("prompt_tap:".count))
                    qteTickCounter += 1
                    if (qteTickCounter / 3) % 2 == 0 {
                        switch btn {
                        case "triangle": buttons |= UInt32(CB_BTN_TRIANGLE); currentKeys.insert("triangle")
                        case "cross": buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross")
                        case "circle": buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                        case "l1": buttons |= UInt32(CB_BTN_L1); currentKeys.insert("l1")
                        case "r1": buttons |= UInt32(CB_BTN_R1); currentKeys.insert("r1")
                        default: break
                        }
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
            } else if nowTs < cameraRecoveryUntil {
                // 1.35s Camera Recovery after fake-QTE breaker: actively pitch camera UP (ry=-22000) from top-down concrete view
                // while gently walking forward so GTA 6 restores eye-level horizon immediately!
                r2 = 0; l2 = 0
                lx = 0; ly = -18000
                rx = 0; ry = -22000
                currentKeys.remove("l2"); currentKeys.remove("r2")
                currentDecisionSource = "📷 視角回正中（結束假QTE空轉・抬高視線）"
            }
        }

        // --- ULTRA-FAST PURE SWIFT ZERO-COPY SYSTEM 0 + 3-TRACK PARALLEL ARBITER (<0.2ms, ZERO Python/HTTP!) ---
        if !hasLoadedSwiftS0Artifact {
            hasLoadedSwiftS0Artifact = true
            let s0URL = URL(fileURLWithPath: datasetsDirectoryPath).appendingPathComponent("s0_swift_model.json")
            _ = swiftS0Engine.loadArtifact(from: s0URL)
        }
        var swiftS0RanThisTick = false
        if !isPureTrainingMode && isConnected && streamFPS > 0 && moduleToggles.enableSwiftS0 && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled), let pb = decoder.latestPixelBuffer() {
            let hasProtagonistNow = lastANE.characterDetected && lastANE.characterBoxH >= 0.24
            let obsCombined = localMetaObservation + " " + microThought
            let s1VetoParkedTruck = (lastANE.cvMode == "driving")
                && (!lastDrivingLatched || latestSwiftS0MotionEnergy < 0.018)
                && (lastJev?.sceneState == "on_foot"
                    || obsCombined.contains("停著的") || obsCombined.contains("停着的")
                    || obsCombined.contains("靠近車門") || obsCombined.contains("正在步行")
                    || obsCombined.contains("解鎖"))
            let effectiveS0CVHint = s1VetoParkedTruck ? "on_foot" : lastANE.cvMode
            let (s0State, s0Out) = swiftS0Engine.step(
                pixelBuffer: pb,
                dt: 1.0 / 60.0,
                cvModeHint: effectiveS0CVHint,
                hasProtagonistHint: hasProtagonistNow || s1VetoParkedTruck,
                qteActiveHint: isQTEActive
            )
            lastS0RouteHeadingErr = s0State.routeHeadingErr.isFinite ? Double(s0State.routeHeadingErr) : nil
            latestSwiftS0MotionEnergy = Double(s0State.motionEnergy)
            swiftS0TickCounter &+= 1
            swiftS0RanThisTick = true
            computeProfiler.tickBlock("swiftS0")
            if isAIRunning && !isHumanTakingOver {
                computeProfiler.tickBlock("s0Judge")
            }

            let hasPlayerCarNow = lastANE.detectedObjects.contains { obj in
                let cx = obj.x + obj.w * 0.5
                return obj.isVehicle && obj.w >= 0.22 && cx >= 0.26 && cx <= 0.74 && obj.y2 >= 0.56
            }
            let minTTC = lastANE.lightweightCV.approach.minTTCSeconds ?? 99.0
            let ev = SituationEvidence(
                s0State: s0State,
                s0Output: s0Out,
                aneCVMode: lastANE.cvMode,
                hasPlayerVehicle: hasPlayerCarNow,
                characterDetected: lastANE.characterDetected,
                characterBoxH: lastANE.characterBoxH,
                ocrTextCount: lastANE.ocrTextCount,
                frontCollisionRisk: lastANE.frontCollisionRisk,
                minTTCSeconds: minTTC,
                hpPct: hudHealthPct,
                wantedStars: hudWantedStars,
                edgeThreat: hudEdgeThreat,
                gunshotDetected: (v2GoalMode == "rob_store" ? (hudEdgeThreat != "none") : acousticAlert.gunshotDetected),
                cachedVisionScene: cachedVisionScene,
                jevActivity: lastJev?.activityChoice ?? "",
                localMetaObservation: localMetaObservation,
                isWatchdogActive: isWatchdogUnstuckActive,
                lockedBranchID: lockedBranchID
            )

            let track2Age = max(0, Date().timeIntervalSinceReferenceDate - lastFreshVisionSceneTime)
            let isS0Primary = (model == "swift-system0-60hz")
            let arb = parallelEngine.arbitrate(
                evidence: ev,
                isHumanTakingOver: isHumanTakingOver,
                isQTEActive: isQTEActive,
                isSwiftS0Primary: isS0Primary,
                track2LX: Float(lx) / 32767.0,
                track2LY: Float(ly) / 32767.0,
                track2RX: Float(rx) / 32767.0,
                track2R2: Float(r2) / 255.0,
                track2L2: Float(l2) / 255.0,
                track2AgeSeconds: track2Age,
                track2HasDiscreteButtons: !currentKeys.isEmpty
            )
            if isAIRunning && !isHumanTakingOver && !isQTEActive && !isWatchdogUnstuckActive {
                let fsmCadence: UInt64 = (activeBranch == .driving) ? 2 : 6
                if arb.didTransition || (padTickCounter % fsmCadence == 0) {
                    computeProfiler.tickBlock("fsm")
                }
            }

            // Do NOT let Swift S0's 2-class mode judge refresh lastConfirmedDrivingTime on its own
            // (prevents on-foot GPS/asphalt frames from unlocking the R2/L2 safety gate and aiming/shooting on foot!).
            if !hasPlayerCarNow && lastANE.cvMode == "on_foot" {
                lastConfirmedDrivingTime = 0
            }

            let hasManualRemoteInput = !activeKeyExpirations.isEmpty || manualLeftStick != nil || manualRightStick != nil
            if isAIRunning && !isHumanTakingOver && !hasManualRemoteInput && !isQTEActive && !isWatchdogUnstuckActive
                && (isS0Primary || arb.snapshot.isParallelFused || arb.snapshot.emergencyBrakeActive) {
                var outLX = Double(arb.lx)
                var outR2 = Double(arb.r2)
                var outL2 = Double(arb.l2)
                // Fuse real-time 214x120 Depth ground-plane residual obstacle avoidance & dead-end wall hard brake into S0 driving!
                let fsdLive = lastANE.fsd
                let fsdFresh = fsdLive.available && (Date().timeIntervalSinceReferenceDate - fsdLive.timestamp) < 1.2
                if fsdFresh && (activeBranch == .driving || activeBranch == .wantedEvasion || isConfirmedDriving) {
                    if abs(fsdLive.s0.obsAvoidShift) > 0.08 {
                        outLX = max(-1.0, min(1.0, outLX * 0.55 + fsdLive.s0.s0Steer * 0.45 + fsdLive.s0.obsAvoidShift * 0.35))
                    } else if fsdLive.lane.laneConfidence >= 0.48 && abs(outLX) < 0.35 {
                        outLX = max(-1.0, min(1.0, outLX * 0.72 + fsdLive.s0.s0Steer * 0.28))
                    }
                    if fsdLive.s0.s0Brake >= 0.35 || fsdLive.s0.isFlatWall || fsdLive.s0.minCorridorDistM < 6.0 {
                        outL2 = max(outL2, max(fsdLive.s0.s0Brake, 0.55))
                        outR2 = 0.0
                    } else if fsdLive.s0.safeSpeedCap < 0.85 {
                        outR2 = min(outR2, max(0.20, outR2 * fsdLive.s0.safeSpeedCap))
                    }
                }
                lx = Int16(max(-32767, min(32767, Int((outLX * 32767.0).rounded()))))
                ly = Int16(max(-32767, min(32767, Int((arb.ly * 32767.0).rounded()))))
                rx = Int16(max(-32767, min(32767, Int((arb.rx * 32767.0).rounded()))))
                ry = 0
                r2 = UInt8(max(0, min(255, Int((outR2 * 255.0).rounded()))))
                l2 = UInt8(max(0, min(255, Int((outL2 * 255.0).rounded()))))
            }

            // Throttle UI @Published updates to 3 Hz (every 20th tick @ 60Hz) + strict change guards to eliminate SwiftUI redraw storms!
            if swiftS0TickCounter % 20 == 0 || arb.didTransition {
                if swiftS0Mode != s0Out.mode { swiftS0Mode = s0Out.mode }
                if abs(swiftS0ModeConf - Double(s0Out.modeConfidence)) >= 0.02 { swiftS0ModeConf = Double(s0Out.modeConfidence) }
                if abs(swiftS0ExtractMicros - s0State.extractMicros) >= 25.0 { swiftS0ExtractMicros = s0State.extractMicros }
                if abs(swiftS0InferMicros - s0Out.inferMicros) >= 10.0 { swiftS0InferMicros = s0Out.inferMicros }
                computeProfiler.sampleCPUTick(micros: Double(s0State.extractMicros + s0Out.inferMicros))
                if minimapHasDestination != s0State.hasDestination { minimapHasDestination = s0State.hasDestination }
                if abs(minimapDestBearingDeg - Double(s0State.destBearingDeg)) > 2.0 { minimapDestBearingDeg = Double(s0State.destBearingDeg) }
                if abs(minimapDestDistanceNorm - Double(s0State.destDistanceNorm)) > 0.02 { minimapDestDistanceNorm = Double(s0State.destDistanceNorm) }
                if minimapDestSummary != s0State.destSummaryZh { minimapDestSummary = s0State.destSummaryZh }
                // Decoupled Super-Slow Local VLM cadence: >=12s normal, >=18s static/standby, yield on urgent driving/combat
                let (targetVlmFPS, vlmReason): (Double, String) = {
                    if !isAIRunning { return (1.0 / 18.0, "⏸ 待機超慢背景 (18s/張)") }
                    if isWatchdogUnstuckActive || hudWantedStars >= 1
                        || activeBranch == .combat || activeBranch == .wantedEvasion
                        || lastANE.frontCollisionRisk || lastAppliedL2 > 140 {
                        return (0.0, "⏭️ 讓出 GPU 給 S1 Jev（緊急駕駛/戰鬥）")
                    }
                    if currentPixelDiff < 0.008 {
                        return (1.0 / 18.0, "🌿 靜止超慢背景 (18s/張)")
                    }
                    return (1.0 / 12.0, "🧠 解耦超慢背景 (12s/張)")
                }()
                if abs(jevRequestedVLMFPS - targetVlmFPS) > 0.01 {
                    jevRequestedVLMFPS = targetVlmFPS
                }
                if jevVLMFPSReason != vlmReason {
                    jevVLMFPSReason = vlmReason
                }
                if parallelSnapshot.situation != arb.snapshot.situation || arb.didTransition || swiftS0TickCounter % 30 == 0 {
                    parallelSnapshot = arb.snapshot
                }
                if arb.didTransition {
                    recentSituationTransitions = parallelEngine.transitions()
                    if let latest = recentSituationTransitions.first {
                        appendTimeline(source: "🔀 情況跳轉", detail: "\(latest.from.displayZh) → \(latest.to.displayZh) (\(latest.reason))")
                    }
                }
                if (isS0Primary || arb.snapshot.isParallelFused) && isAIRunning && !isHumanTakingOver && !isQTEActive && !isWatchdogUnstuckActive {
                    if lastAppliedLX != Int(lx) { lastAppliedLX = Int(lx) }
                    if lastAppliedLY != Int(ly) { lastAppliedLY = Int(ly) }
                    if lastAppliedR2 != Int(r2) { lastAppliedR2 = Int(r2) }
                    if lastAppliedL2 != Int(l2) { lastAppliedL2 = Int(l2) }
                    if abs(leftStickX - Double(arb.lx)) >= 0.04 { leftStickX = Double(arb.lx) }
                    if abs(leftStickY - Double(arb.ly)) >= 0.04 { leftStickY = Double(arb.ly) }
                    if abs(rightStickX - Double(arb.rx)) >= 0.04 { rightStickX = Double(arb.rx) }
                    if rightStickY != 0 { rightStickY = 0 }
                    if aiActionFPS != 60.0 { aiActionFPS = 60.0 }
                    if fastLoopLatencyMs != 0 { fastLoopLatencyMs = 0 }
                    let nextFastSummary = String(
                        format: "🚀 Swift S0 [%@ %.0f%%] %.0fµs | L=(%+.2f,%+.2f) R=%+.2f R2=%.0f%%",
                        s0Out.mode, s0Out.modeConfidence * 100,
                        s0State.extractMicros + s0Out.inferMicros + arb.snapshot.arbiterMicros,
                        arb.lx, arb.ly, arb.rx, arb.r2 * 100
                    )
                    if fastLoopSummary != nextFastSummary { fastLoopSummary = nextFastSummary }
                    if activeBranchOutputSummary != fastLoopSummary {
                        activeBranchOutputSummary = fastLoopSummary
                    }
                    let wpName = currentMissionWaypointName
                    let idxNum = (currentMissionIndex % Self.defaultMissionWaypoints.count) + 1
                    let totalNum = Self.defaultMissionWaypoints.count
                    let modeIcon = (s0Out.mode == "driving") ? "🚗 開車全速" : "🏃 步行前衝"
                    drivingControlExplanation = "\(modeIcon)前往 [站點 \(idxNum)/\(totalNum) \(wpName)] | \(s0State.destSummaryZh) | L=(\(lx),\(ly)) R=(\(rx),0) R2=\(Int(Double(r2)/2.55))%"
                }
            }
        }

        // Refresh driving hysteresis timestamp whenever direct vehicle evidence is present
        let hasDirectVehicleNow = lastANE.cvMode == "driving" || lastANE.detectedObjects.contains { obj in
            let cx = obj.x + obj.w * 0.5
            return obj.isVehicle && obj.w >= 0.22 && cx >= 0.26 && cx <= 0.74 && obj.y2 >= 0.56
        }
        if hasDirectVehicleNow {
            lastConfirmedDrivingTime = Date().timeIntervalSinceReferenceDate
        }

        // Evaluate multi-signal Vehicle Safety Evidence once per tick & latch hysteresis
        let vehicleEval = evaluateVehicleSafetyEvidence()
        if abs(drivingEvidenceScore - vehicleEval.score) > 0.02 {
            drivingEvidenceScore = vehicleEval.score
        }
        lastDrivingLatched = vehicleEval.confirmedDriving
        if vehicleEval.confirmedDriving {
            lastConfirmedDrivingTime = Date().timeIntervalSinceReferenceDate
        }

        // Keep activeBranch & activeBranchOutputSummary live-synced (only mutate @Published on actual change — zero 60Hz SwiftUI churn!)
        let nowTick = Date().timeIntervalSinceReferenceDate
        let vlmMentionsCutscene = localMetaObservation.contains("過場")
            || localMetaObservation.contains("動畫")
            || localMetaObservation.contains("對話")
            || localMetaObservation.contains("字幕")
        let likelyIdleCamera = (lastANE.cvMode == "menu_or_cutscene" && lastANE.cvModeReason == "cinematic_letterbox")
            && !vlmMentionsCutscene
            && (lastANE.characterDetected || !lastANE.detectedObjects.isEmpty || !localMetaObservation.isEmpty)

        let nextSummary: String?
        if isHumanTakingOver {
            if activeBranch != .humanTakeover { activeBranch = .humanTakeover }
            cutsceneEnteredAt = 0
            nextSummary = "🎮 實體手把接管（最高優先）"
        } else if isQTEActive || isWatchdogUnstuckActive {
            if activeBranch != .reflexInterrupt { activeBranch = .reflexInterrupt }
            cutsceneEnteredAt = 0
            nextSummary = isQTEActive ? "⚡ QTE 反射中斷（\(activeQTEType)）" : "🚨 Watchdog 脫困中"
        } else if isCloudEscalating {
            if activeBranch != .cloudEscalation { activeBranch = .cloudEscalation }
            nextSummary = "☁️ 雲端策略救援中"
        } else if model != "multi-branch-router" && model != "swift-system0-60hz" {
            let locked = AgentBranch(rawValue: lockedBranchID)
            let inferred: AgentBranch
            let reason: String
            let visionSceneIsFresh = (nowTick - lastFreshVisionSceneTime) < 6.0
            let menuOCRJoined = lastANE.allOCRTexts.joined(separator: " ")
            let menuOCRLower = menuOCRJoined.lowercased()
            let hasMapMenuOCRKeywords = menuOCRJoined.contains("地圖")
                || menuOCRJoined.contains("設定目的地")
                || menuOCRJoined.contains("重新置中")
                || menuOCRJoined.contains("重新")
                || menuOCRJoined.contains("2D：")
                || menuOCRJoined.contains("圖例")
                || menuOCRLower.contains("set waypoint")
                || menuOCRLower.contains("recenter")
            let hasRealMenuOCRKeywords = hasMapMenuOCRKeywords
                || menuOCRJoined.contains("繼續")
                || menuOCRJoined.contains("設定")
                || menuOCRJoined.contains("選項")
                || menuOCRJoined.contains("離開")
                || menuOCRLower.contains("resume")
                || menuOCRLower.contains("settings")
                || menuOCRLower.contains("options")
            let activeCurriculumSuppressMenu = isAIRunning
                && curriculumRunStartTime > 0
                && !hasRealMenuOCRKeywords
                && (lastANE.characterDetected || lastANE.detectedObjects.count >= 1 || latestSwiftS0MotionEnergy > 0.012)
            let aneMenuFalsePositive = activeCurriculumSuppressMenu
                || (lastANE.detectedObjects.count >= 2)
                || (latestSwiftS0MotionEnergy > 0.015)
                || ((nowTick - lastConfirmedDrivingTime) < 4.0)
            let isMenuLikeNow = moduleToggles.enableMenuCutsceneGate && !activeCurriculumSuppressMenu && (
                (lastANE.cvMode == "menu_or_cutscene" && lastANE.cvModeReason != "cinematic_letterbox" && !aneMenuFalsePositive)
                || (visionSceneIsFresh && (cachedVisionScene == "menu" || cachedVisionScene == "menu_or_cutscene"))
            )
            let hasCombatEvidenceNow = hudWantedStars >= 1
                || acousticAlert.gunshotDetected
                || hudEdgeThreat != "none"
                || lastJev?.activityChoice == "combat_engagement"
                || lastJev?.routeChoice == "combat_action"
            let confirmedSeatedDrivingNow = (lastDrivingLatched || (curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 4.0)) && !hasRealMenuOCRKeywords && !MenuIntentVLMOnlyGate.hasMenuOrStoreOCR(lastANE.allOCRTexts)
            let menuVLMOnlyRoute = isMenuIntentVLMOnlyActive
            // Periodic live menu exit recovery: if we are NOT in a real menu anymore, release stale `.d1MenuMap` immediately!
            if !menuVLMOnlyRoute && activeLayerADomain == .d1MenuMap {
                activeLayerADomain = (v2GoalMode == "sell_car" && (confirmedSeatedDrivingNow || isConfirmedDriving)) ? .d3VehicleSell : .d5ExploreMove
                if cachedVisionScene == "menu" || cachedVisionScene == "menu_or_cutscene" {
                    cachedVisionScene = confirmedSeatedDrivingNow ? "driving" : "on_foot"
                }
            }
            if let locked {
                inferred = locked
                reason = "🔒 使用者鎖定分支：\(locked.shortTag)"
            } else if menuVLMOnlyRoute {
                cutsceneEnteredAt = 0
                inferred = .menuOCR
                if activeLayerADomain != .d1MenuMap { activeLayerADomain = .d1MenuMap }
                reason = "📋 選單意圖隔離（僅 VLM 控制，無視其他 AI/S0/Jev 回饋）"
            } else if confirmedSeatedDrivingNow && hudWantedStars == 0 {
                inferred = .driving
                reason = "🚗 已入座駕車鎖定（覆寫過時 VLM/選單狀態）"
            } else if isAIRunning && committedMacroState.isLeaseActive(now: nowTick) && moduleToggles.isFSMEnabled(committedMacroState.fsm) {
                // VLM+Jev Sticky Macro-State Lease: S0 obeys the committed brain state instead of flip-flopping frame-by-frame!
                inferred = branchForFSMName(committedMacroState.fsm)
                let rem = max(0.0, committedMacroState.leaseUntil - nowTick)
                reason = "🧠 大腦鎖定[\(committedMacroState.source)] \(committedMacroState.fsm) (\(String(format: "%.1fs", rem)))｜\(committedMacroState.microGoalLabelZh)"
            } else if moduleToggles.enableMenuCutsceneGate && lastANE.cvMode == "menu_or_cutscene" && lastANE.cvModeReason == "cinematic_letterbox" {
                if isAIRunning {
                    if cutsceneEnteredAt == 0 { cutsceneEnteredAt = nowTick }
                    let heldSec = nowTick - cutsceneEnteredAt
                    let wakeDelay: TimeInterval = likelyIdleCamera ? 1.8 : 3.5
                    if heldSec >= wakeDelay && (nowTick - lastIdleCameraWakeAt) >= 10.0 {
                        lastIdleCameraWakeAt = nowTick
                        idleCameraWakeUntil = nowTick + 0.42
                        appendTimeline(source: "🎥 電影鏡頭", detail: "偵測疑似 GTA 閒置電影鏡頭（\(String(format: "%.1fs", heldSec))），輕推搖桿喚醒（零按鍵）")
                    }
                    if nowTick < idleCameraWakeUntil {
                        inferred = .onFootCV
                        reason = "🎥 喚醒閒置電影鏡頭（輕推搖桿解除）"
                    } else {
                        inferred = .cutsceneDialogue
                        reason = likelyIdleCamera
                            ? "🎥 閒置電影鏡頭（待喚醒探測）"
                            : "🎬 過場黑邊偵測 → 靜音保護"
                    }
                } else {
                    // Standby: don't mislabel idle camera as a story cutscene when world/character is visible!
                    if likelyIdleCamera {
                        inferred = .onFootCV
                        reason = "🎥 疑似閒置電影鏡頭（啟動 AI 將自動輕推搖桿喚醒）"
                    } else {
                        inferred = .cutsceneDialogue
                        reason = "🎬 過場黑邊偵測 → 靜音保護"
                    }
                }
            } else if isMenuLikeNow {
                cutsceneEnteredAt = 0
                inferred = .menuOCR
                reason = "📋 VLM 選單偵測（cv=\(lastANE.cvMode), scene=\(cachedVisionScene)）→ 選單導航"
            } else if visionSceneIsFresh && cachedVisionScene == "cutscene" && vlmMentionsCutscene {
                if cutsceneEnteredAt == 0 { cutsceneEnteredAt = nowTick }
                inferred = .cutsceneDialogue
                reason = "🎬 過場／對話偵測 → 靜音保護"
            } else if visionSceneIsFresh && cachedVisionScene == "combat" && hasCombatEvidenceNow {
                cutsceneEnteredAt = 0
                inferred = .combat
                reason = "⚔️ 戰鬥情境 → 戰鬥分支（授權 R2）"
            } else if vehicleEval.confirmedDriving {
                cutsceneEnteredAt = 0
                inferred = .driving
                reason = "🚗 載具確認（分=\(String(format: "%+.2f", vehicleEval.score)): \(vehicleEval.summary)）→ 駕駛分支"
            } else {
                cutsceneEnteredAt = 0
                inferred = .onFootCV
                reason = "🚶 步行狀態（分=\(String(format: "%+.2f", vehicleEval.score)): \(vehicleEval.summary)）→ 步行分支（禁 R2）"
            }
            // Enforce permanent per-FSM module toggles: disabled FSMs can never execute
            let gatedInferred: AgentBranch = moduleToggles.isFSMEnabled(inferred.rawValue)
                ? inferred
                : branchForFSMName(moduleToggles.enabledFSMNames.first ?? "on_foot")
            if activeBranch != gatedInferred { activeBranch = gatedInferred }
            nextSummary = isAIRunning ? reason : "⏸ 待命（\(reason)）"
        } else {
            nextSummary = nil
        }
        if let nextSummary, activeBranchOutputSummary != nextSummary {
            activeBranchOutputSummary = nextSummary
        }
        let branchChanged = (prevTickedBranch != activeBranch)
        prevTickedBranch = activeBranch
        if isConnected && streamFPS > 0 {
            if isHumanTakingOver {
                let humanMoved = abs(Int(lx)) > 1000 || abs(Int(ly)) > 1000 || abs(Int(rx)) > 1000 || abs(Int(ry)) > 1000 || r2 > 5 || l2 > 5 || buttons != 0
                if humanMoved {
                    computeProfiler.tickBlock("br_human")
                }
            } else if isQTEActive || isWatchdogUnstuckActive {
                computeProfiler.tickBlock("br_reflex")
                if isAIRunning {
                    computeProfiler.tickBlock("arbiter")
                }
            } else if isAIRunning {
                switch activeBranch {
                case .driving:
                    if (swiftS0RanThisTick && (padTickCounter % 2 == 0 || branchChanged)) || (enginePreset == .cloudJevFlash && latestCloudActionChunk != nil && padTickCounter % 2 == 0) {
                        computeProfiler.tickBlock("br_driving")
                    }
                    computeProfiler.tickBlock("arbiter")
                case .onFootCV:
                    if (swiftS0RanThisTick || enginePreset == .cloudJevFlash || abs(Int(ly)) > 1000 || abs(Int(lx)) > 1000) && (branchChanged || padTickCounter % 6 == 0) {
                        computeProfiler.tickBlock("br_onfoot")
                    }
                    computeProfiler.tickBlock("arbiter")
                case .combat:
                    if branchChanged || padTickCounter % 2 == 0 {
                        computeProfiler.tickBlock("br_combat")
                    }
                    computeProfiler.tickBlock("arbiter")
                case .wantedEvasion:
                    if branchChanged || padTickCounter % 2 == 0 {
                        computeProfiler.tickBlock("br_wanted")
                    }
                    computeProfiler.tickBlock("arbiter")
                case .menuOCR:
                    if branchChanged || padTickCounter % 30 == 0 {
                        computeProfiler.tickBlock("br_menu")
                    }
                    computeProfiler.tickBlock("arbiter")
                case .cutsceneDialogue:
                    if branchChanged {
                        computeProfiler.tickBlock("br_cutscene")
                    }
                case .humanTakeover:
                    break
                case .reflexInterrupt:
                    computeProfiler.tickBlock("br_reflex")
                    computeProfiler.tickBlock("arbiter")
                case .cloudEscalation:
                    if branchChanged || padTickCounter % 6 == 0 {
                        computeProfiler.tickBlock(isConfirmedDriving ? "br_driving" : "br_onfoot")
                    }
                    computeProfiler.tickBlock("arbiter")
                }
            }
        }

        if let jev = lastJev, let sit = GameplaySituation(rawValue: jev.activityChoice) {
            if currentSituation != sit { currentSituation = sit }
            if abs(currentSituationConfidence - jev.activityConfidence) > 0.005 {
                currentSituationConfidence = jev.activityConfidence
            }
            if isAIRunning && !isHumanTakingOver
                && (sit == .fleeingPursuit || sit == .combatEngagement || (jev.perceptionHzChoice == "30hz_urgent" && activeBranch == .driving)) {
                perceptionScheduler.triggerBurst(duration: 1.5)
            }
        } else {
            let derivedSit: GameplaySituation
            switch activeBranch {
            case .driving: derivedSit = .drivingCruising
            case .wantedEvasion: derivedSit = .fleeingPursuit
            case .combat: derivedSit = .combatEngagement
            case .menuOCR: derivedSit = .menuPlanning
            case .cutsceneDialogue: derivedSit = .cutsceneWatching
            default: derivedSit = .roaming
            }
            if currentSituation != derivedSit { currentSituation = derivedSit }
        }

        // --- LAYER 4 LOCAL 60Hz ARBITER FOR PURE CLOUD MODE (EMA-Smoothed CloudActionChunk + Stale Fallback) ---
        if enginePreset == .cloudJevFlash && isAIRunning && !isHumanTakingOver && !isQTEActive && !isWatchdogUnstuckActive {
            let nowEpoch = Date().timeIntervalSince1970
            let openC = lastANE.depthAvailable ? lastANE.depthCenterOpen : 0.70
            let chunkHoldSec: Double = latestCloudActionChunk.map { max(0.35, min(2.8, Double($0.durationMs) / 1000.0)) } ?? 0.0
            if let chunk = latestCloudActionChunk, (nowEpoch - chunk.receivedAtEpochSec) <= chunkHoldSec {
                // EMA smoothing (alpha = 0.35) so 60Hz output never jerks
                cloudEmaSteer = cloudEmaSteer * 0.65 + chunk.steer * 0.35
                cloudEmaThrottle = cloudEmaThrottle * 0.65 + chunk.throttle * 0.35
                cloudEmaBrake = cloudEmaBrake * 0.65 + chunk.brake * 0.35

                switch chunk.skill {
                case "hotwire_r":
                    r2 = 0; l2 = 0; lx = 0; ly = 0; buttons = 0
                    let out = rightLockpickController.step(redGlow: decoder.latestDirectCV().redGlowRatio)
                    rx = out.x
                    ry = out.y
                    rightRotateAngle = rightLockpickController.angle
                case "break_window":
                    lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
                    if activeKeyExpirations["square"] == nil || (activeKeyExpirations["square"] ?? .distantPast) <= now {
                        activeKeyExpirations["square"] = now.addingTimeInterval(0.85)
                    }
                    buttons |= UInt32(CB_BTN_SQUARE)
                    currentKeys.insert("square")
                case "swim_exit":
                    buttons &= ~UInt32(CB_BTN_R1)
                    currentKeys.remove("r1")
                    lx = Int16((max(-1.0, min(1.0, cloudEmaSteer)) * 28000.0).rounded())
                    ly = -28000
                    rx = 0; ry = 0; r2 = 0; l2 = 0
                    if swiftS0TickCounter % 90 < 12 {
                        buttons |= UInt32(CB_BTN_SQUARE)
                        currentKeys.insert("square")
                    }
                case "direct":
                    let directLX = (chunk.leftX != 0) ? chunk.leftX : cloudEmaSteer
                    lx = Int16((max(-1.0, min(1.0, directLX)) * 31000.0).rounded())
                    ly = Int16((max(-1.0, min(1.0, chunk.leftY)) * 31000.0).rounded())
                    rx = Int16((max(-1.0, min(1.0, chunk.rightX)) * 24000.0).rounded())
                    ry = Int16((max(-1.0, min(1.0, chunk.rightY)) * 24000.0).rounded())
                    if chunk.sceneState == "driving" && openC >= 0.16 {
                        r2 = UInt8(clamping: Int((max(0.0, min(1.0, cloudEmaThrottle)) * 255.0).rounded()))
                        l2 = UInt8(clamping: Int((max(0.0, min(1.0, cloudEmaBrake)) * 255.0).rounded()))
                    } else if chunk.sceneState == "driving" && openC < 0.16 {
                        r2 = 0; l2 = 215
                    } else {
                        r2 = 0; l2 = 0
                    }
                case "drive_cruise", "k_turn_escape":
                    lx = Int16((max(-1.0, min(1.0, cloudEmaSteer)) * 32000.0).rounded())
                    ly = 0; rx = 0; ry = 0
                    if openC < 0.16 {
                        r2 = 0; l2 = 215
                    } else {
                        r2 = UInt8(clamping: Int((max(0.0, min(1.0, cloudEmaThrottle)) * 255.0).rounded()))
                        l2 = UInt8(clamping: Int((max(0.0, min(1.0, cloudEmaBrake)) * 255.0).rounded()))
                    }
                case "walk_to_car", "walk_forward":
                    lx = Int16((max(-1.0, min(1.0, cloudEmaSteer)) * 28000.0).rounded())
                    ly = -24000
                    rx = Int16((max(-0.6, min(0.6, cloudEmaSteer)) * 16000.0).rounded())
                    ry = 0; r2 = 0; l2 = 0
                default:
                    lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
                }

                // Direct button list generated by Gemini Decision 2 / Flash (PS button always blocked for safety)
                let directBtnList = chunk.buttons.isEmpty ? (chunk.holdButton == "none" ? [] : [chunk.holdButton]) : chunk.buttons
                for b in directBtnList {
                    switch b {
                    case "triangle": buttons |= UInt32(CB_BTN_TRIANGLE); currentKeys.insert("triangle")
                    case "square": buttons |= UInt32(CB_BTN_SQUARE); currentKeys.insert("square")
                    case "cross": buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross")
                    case "circle": buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                    case "l1": buttons |= UInt32(CB_BTN_L1); currentKeys.insert("l1")
                    case "r1": buttons |= UInt32(CB_BTN_R1); currentKeys.insert("r1")
                    case "l3": buttons |= UInt32(CB_BTN_L3); currentKeys.insert("l3")
                    case "r3": buttons |= UInt32(CB_BTN_R3); currentKeys.insert("r3")
                    case "dpad_up": buttons |= UInt32(CB_BTN_DPAD_UP); currentKeys.insert("dpad_up")
                    case "dpad_down": buttons |= UInt32(CB_BTN_DPAD_DOWN); currentKeys.insert("dpad_down")
                    case "dpad_left": buttons |= UInt32(CB_BTN_DPAD_LEFT); currentKeys.insert("dpad_left")
                    case "dpad_right": buttons |= UInt32(CB_BTN_DPAD_RIGHT); currentKeys.insert("dpad_right")
                    case "options": buttons |= UInt32(CB_BTN_OPTIONS); currentKeys.insert("options")
                    case "touchpad": buttons |= UInt32(CB_BTN_TOUCHPAD); currentKeys.insert("touchpad")
                    default: break
                    }
                }
            } else {
                // Stale Fallback (> 1.2s): smoothly decay EMA and zero sticks/triggers
                cloudEmaSteer *= 0.85
                cloudEmaThrottle *= 0.85
                cloudEmaBrake *= 0.85
                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
            }
            if activeBranch != .combat {
                buttons &= ~UInt32(CB_BTN_R1)
                currentKeys.remove("r1")
            }
        }

        // --- v2.0 TWO-LAYER INTENT GUARD (CV03 -> AI01 Layer A -> S005 IntentInvariantGuard -> S001 AtomicS0Executor) ---
        let hasManualRemoteInputNow = (nowTick < manualButtonActiveUntil) || manualLeftStick != nil || manualRightStick != nil
        var v2AtomicTookControl = false
        do {
            let cvV2 = decoder.latestDirectCV()
            let v2FaultActive = nowTick < faultInjectedV2Until
            let liveOCRJoinV2 = lastANE.allOCRTexts.joined(separator: " ")
            let isMapScreenV2 = (liveOCRJoinV2.contains("地圖") && !liveOCRJoinV2.contains("地圖已更新"))
                || liveOCRJoinV2.contains("設定目的地")
                || liveOCRJoinV2.contains("重新置中")
                || liveOCRJoinV2.contains("2D 視角")
                || liveOCRJoinV2.contains("2D：")
            let derivedScreenV2: String
            let wantsMapIndexSearch = (v2GoalMode == "rob_store" || v2GoalMode == "sell_car" || v2GoalMode == "evade_heat" || v2GoalMode == "shop_disguise")
                || cvV2.heatFlags.anyActive || (v2FaultActive && faultInjectedHeat.anyActive)
            if v2FaultActive && !faultInjectedScreenType.isEmpty {
                derivedScreenV2 = faultInjectedScreenType
            } else if isMapScreenV2 && wantsMapIndexSearch {
                derivedScreenV2 = "map_menu"
            } else if isMapScreenV2 || activeBranch == .menuOCR {
                derivedScreenV2 = "pause_menu"
            } else {
                derivedScreenV2 = "gameplay"
            }
            let ocrPoliceTextV2 = liveOCRJoinV2.contains("犯罪行為") || liveOCRJoinV2.contains("遭通報") || liveOCRJoinV2.contains("通緝") || liveOCRJoinV2.contains("警方")
            let policeCorroboratedV2 = cvV2.inMinimapRedZone || cvV2.policeZoneRatio >= 0.012 || cvV2.edgePoliceFlash || cvV2.policeAlert || ocrPoliceTextV2
            if policeCorroboratedV2 { lastConfirmedPoliceFlashAt = nowTick }
            let realPoliceRecentV2 = (nowTick - lastConfirmedPoliceFlashAt) <= 45.0
            let cashHudOverlayV2 = (lastANE.hudCashUSD != nil) || ((nowTick - lastCashPeekAt) <= 4.5)
            let trustedCVStarsV2 = (realPoliceRecentV2 && !(cashHudOverlayV2 && !cvV2.inMinimapRedZone && cvV2.policeZoneRatio < 0.015)) ? cvV2.topRightWantedStars : 0
            let effStarsV2 = v2FaultActive && faultInjectedStarState != .none
                ? max(1, max(hudWantedStars, faultInjectedWantedStars))
                : ((nowTick < faultInjectedWantedUntil) ? max(hudWantedStars, faultInjectedWantedStars) : trustedCVStarsV2)
            let effStarStateV2: WantedStarState = v2FaultActive && faultInjectedStarState != .none
                ? faultInjectedStarState
                : ((nowTick < faultInjectedWantedUntil) ? .solidWhite : (trustedCVStarsV2 > 0 ? cvV2.wantedStarState : .none))
            let effHeatV2: HeatFlags = v2FaultActive && faultInjectedHeat.anyActive ? faultInjectedHeat : (realPoliceRecentV2 ? cvV2.heatFlags : .none)
            let effRedZoneV2: Bool = (v2FaultActive && faultInjectedRedZone) || cvV2.inMinimapRedZone
            let effHPV2: Int = (v2FaultActive && faultInjectedHP >= 0) ? faultInjectedHP : cvV2.topLeftHealthPct
            let effHPBarsV2: Int = (v2FaultActive && faultInjectedHP >= 0) ? -1 : cvV2.topLeftHealthBars
            let effHPMaxBarsV2: Int = cvV2.topLeftHealthMaxBars
            let effHPBarsFloatV2: Double = (v2FaultActive && faultInjectedHP >= 0) ? -1.0 : cvV2.topLeftHealthBarsFloat
            let effHPCritV2: Bool = (v2FaultActive && faultInjectedHP >= 0) ? (faultInjectedHP <= 25) : cvV2.topLeftHealthCritical
            let effUnderFireV2: Bool = (v2FaultActive && faultInjectedUnderFire)
                || cvV2.damageVignette >= 0.18
                || (v2GoalMode != "rob_store" && acousticAlert.gunshotDetected)
            let liveHUDV2 = HUDPerceptionOutput(
                healthPct: effHPV2,
                healthBars: effHPBarsV2,
                healthMaxBars: effHPMaxBarsV2,
                healthBarsFloat: effHPBarsFloatV2,
                healthCritical: effHPCritV2,
                staminaPct: cvV2.topLeftStaminaPct,
                wantedStars: effStarsV2,
                starState: effStarStateV2,
                heat: effHeatV2,
                inMinimapRedZone: effRedZoneV2,
                edgeThreat: cvV2.edgeThreatDirection,
                redGlowRatio: cvV2.redGlowRatio,
                squarePinkRatio: cvV2.squarePinkRatio,
                cashUSD: cashCurrentUSD >= 0 ? cashCurrentUSD : nil
            )
            if hudPerception != liveHUDV2 { hudPerception = liveHUDV2 }

            let layerAOut = LayerADomainPlanner.plan(input: LayerAPlanInput(
                longTermGoal: longTermGoal,
                shortTermGoal: shortTermGoal,
                hud: liveHUDV2,
                stuckScore: min(1.0, stuckLowDiffSeconds / 3.0),
                inVehicle: vehicleEval.confirmedDriving,
                inBuilding: v2FaultActive && faultInjectedInBuilding
            ))
            let s005In = IntentGuardInput(
                goalMode: v2GoalMode,
                layerA: layerAOut,
                layerB: nil,
                hud: liveHUDV2,
                s0Mode: swiftS0Mode,
                screenType: derivedScreenV2,
                mapIndexOpen: liveOCRJoinV2.contains("圖例") || liveOCRJoinV2.contains("重新置中"),
                inVehicle: vehicleEval.confirmedDriving,
                inBuilding: v2FaultActive && faultInjectedInBuilding,
                hasGPS: cvV2.gpsDetected,
                nearDest: minimapHasDestination && minimapDestDistanceNorm < 0.18,
                nearCar: lastANE.detectedObjects.contains { $0.isVehicle && $0.w >= 0.20 },
                qteLockpick: activeQTEType == "lockpick_r" || activeQTEType == "lockpick_l" || (v2GoalMode == "sell_car" && cleanSellCarController.isCurrentlyLockpicking),
                qteBrawl: activeQTEType == "mash_square",
                isPhysicalPadActive: isHumanTakingOver,
                stuckSeconds: stuckLowDiffSeconds,
                underFire: effUnderFireV2,
                clerkHostile: false,
                clerkPresent: v2FaultActive && faultInjectedClerkPresent,
                currentIntent: activeAtomicIntent
            )
            let resolvedV2 = IntentInvariantGuard.resolve(s005In)
            if activeLayerADomain != resolvedV2.finalDomain { activeLayerADomain = resolvedV2.finalDomain }
            if activeAtomicIntent != resolvedV2.finalIntent { activeAtomicIntent = resolvedV2.finalIntent }
            let nextOverride = resolvedV2.overrideReason ?? ""
            if invariantOverrideReason != nextOverride { invariantOverrideReason = nextOverride }
            if activeTriggerGateProfile != resolvedV2.triggerGateProfile { activeTriggerGateProfile = resolvedV2.triggerGateProfile }

            // Both rob_store and sell_car own 0★ gameplay (prevents P0_WATCHDOG 1.5s .evade from hijacking △ car-door boarding!)
            let earnMissionOwnsGameplay = ((v2GoalMode == "rob_store" || v2GoalMode == "sell_car" || v2GoalMode == "city_cruise") && !v2FaultActive && effStarsV2 == 0 && !effUnderFireV2 && derivedScreenV2 == "gameplay")
            if isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow && !isQTEActive && !isSettingMapWaypoint && !isReturningToGTA6 && !earnMissionOwnsGameplay && enginePreset != .cloudJevFlash {
                let atomicOut = atomicS0Executor.step(
                    resolved: resolvedV2,
                    nowTs: nowTick,
                    hud: liveHUDV2,
                    inVehicle: vehicleEval.confirmedDriving,
                    screenType: derivedScreenV2,
                    depthOpenL: lastANE.depthAvailable ? lastANE.depthLeftOpen : cvV2.forwardLeftOpen,
                    depthOpenC: lastANE.depthAvailable ? lastANE.depthCenterOpen : cvV2.forwardCenterOpen,
                    depthOpenR: lastANE.depthAvailable ? lastANE.depthRightOpen : cvV2.forwardRightOpen,
                    policeEscapeSteerX: cvV2.policeEscapeSteerX,
                    minimapRoadSteerX: cvV2.minimapRoadSteerX
                )
                if atomicOut.tookControl {
                    v2AtomicTookControl = true
                    let gated = IntentSafetyGate.apply(
                        raw: atomicOut.raw,
                        profile: resolvedV2.triggerGateProfile,
                        confirmedDriving: vehicleEval.confirmedDriving
                    )
                    lx = gated.command.lx
                    ly = gated.command.ly
                    rx = gated.command.rx
                    ry = gated.command.ry
                    r2 = gated.command.r2
                    l2 = gated.command.l2
                    buttons = 0
                    currentKeys.removeAll()
                    for b in gated.command.buttons {
                        currentKeys.insert(b)
                        switch b {
                        case "cross": buttons |= UInt32(CB_BTN_CROSS)
                        case "circle": buttons |= UInt32(CB_BTN_CIRCLE)
                        case "square": buttons |= UInt32(CB_BTN_SQUARE)
                        case "triangle": buttons |= UInt32(CB_BTN_TRIANGLE)
                        case "l1": buttons |= UInt32(CB_BTN_L1)
                        case "r1": buttons |= UInt32(CB_BTN_R1)
                        case "touchpad": buttons |= UInt32(CB_BTN_TOUCHPAD)
                        case "options": buttons |= UInt32(CB_BTN_OPTIONS)
                        default: break
                        }
                    }
                    if r2 > 0 { currentKeys.insert("r2") }
                    if l2 > 0 { currentKeys.insert("l2") }
                    if !atomicOut.debugSummary.isEmpty && currentDecisionSource != atomicOut.debugSummary {
                        currentDecisionSource = atomicOut.debugSummary
                    }
                    if r2GateReason != gated.reasonZh { r2GateReason = gated.reasonZh }
                    if r2GateBlocked != gated.r2Blocked { r2GateBlocked = gated.r2Blocked }
                }
            }
        }

        let filteredRobDistM = robGPSFilter.update(rawDistM: lastANE.gpsDistanceMeters, now: nowTick)
        if isAIRunning && !isHumanTakingOver && !isQTEActive && !isSettingMapWaypoint && !isReturningToGTA6
            && v2GoalMode == "sell_car" && cleanSellCarController.phase == .driveToDropOff
            && !cashGoalReached && vehicleEval.confirmedDriving
            && (nowTick - curriculumRunStartTime) >= 6.0
            && (curriculumEngineStarted || seatedIdleNoMoveSec >= 1.5)
            && hudWantedStars == 0 {
            let cvSC = decoder.latestDirectCV()
            let hasDropOffRoute = SellCarApproachPolicy.hasActiveDropOffRoute(
                gpsDetected: cvSC.gpsDetected,
                gpsWaypointX: lastANE.gpsWaypointX,
                filteredGPSDistM: filteredRobDistM,
                rawGPSDistM: lastANE.gpsDistanceMeters
            )
            if hasDropOffRoute {
                sellCarNoRouteSince = 0
            } else {
                if sellCarNoRouteSince <= 0 { sellCarNoRouteSince = nowTick }
                if (nowTick - sellCarNoRouteSince) >= 4.5 && (nowTick - lastSellCarDropOffMapAt) >= 180.0 {
                    lastSellCarDropOffMapAt = nowTick
                    sellCarNoRouteSince = 0
                    startVLMMapSearch(query: "給點顏色噴漆店", autoCloseMap: true, resumeAIOnFinish: true)
                    appendTimeline(source: "🚗 自動標記賣車點", detail: "已入座且連續 4.5s 無導航線 → 啟動 VLM 地圖搜尋最近「給點顏色噴漆店」（完成後自動恢復 AI 駕駛）")
                }
            }
        } else {
            sellCarNoRouteSince = 0
        }
        // --- MENU-INTENT VLM-ONLY ISOLATION: When in a Menu/Map/Store screen, ignore ALL non-VLM AI controllers! ---
        let menuVLMOnlyNow = isMenuIntentVLMOnlyActive

        // --- ROB_STORE VEHICLE ARRIVAL EXIT: When driving within <=48m of the marked robbery store,
        // brake cleanly and tap △ to step out on foot instead of driving past the storefront! ---
        var unifiedS0TookControl = v2AtomicTookControl || menuVLMOnlyNow
        let robShouldExitCarNow = isAIRunning && !isHumanTakingOver && !isQTEActive && !menuVLMOnlyNow && !isSettingMapWaypoint && !isReturningToGTA6
            && (nowTick - lastRobArrivalExitAt) >= 6.0
            && RobStoreArrivalPolicy.shouldBrakeAndExitVehicle(
                goalMode: v2GoalMode,
                cashGoalReached: cashGoalReached,
                inVehicle: vehicleEval.confirmedDriving,
                gpsDistanceMeters: filteredRobDistM,
                wantedStars: hudWantedStars
            )
        let carTrappedInCompound = isAIRunning && !isHumanTakingOver && !isQTEActive && !menuVLMOnlyNow && !isSettingMapWaypoint && !isReturningToGTA6
            && (v2GoalMode == "sell_car" || v2GoalMode == "rob_store")
            && (nowTick - lastRobArrivalExitAt) >= 12.0
            && (nowTick - lastAutoEnterCarTriangleTime) >= 18.0
            && currentPixelDiff < 0.024
            && carTrappedTracker.update(
                now: nowTick,
                inVehicle: vehicleEval.confirmedDriving,
                gpsDistM: filteredRobDistM,
                wantedStars: hudWantedStars,
                windowSec: (v2GoalMode == "sell_car" ? 55.0 : 35.0)
            )
        if robShouldExitCarNow || carTrappedInCompound {
            unifiedS0TookControl = true
            lx = 0; ly = 0; rx = 0; ry = 0
            r2 = 0; l2 = 215
            buttons = 0
            currentKeys.removeAll()
            currentKeys.insert("l2")
            lastRobArrivalExitAt = nowTick
            lastDrivingLatched = false
            curriculumEngineStarted = false
            curriculumDoorAnimUntil = nowTick + 2.0
            wedgedVehicleExitUntil = nowTick + 14.0
            blacklistedCarSectors.append((cx: 0.50, expiresAt: nowTick + 30.0))
            activeKeyExpirations["triangle"] = now.addingTimeInterval(0.28)
            buttons |= UInt32(CB_BTN_TRIANGLE)
            currentKeys.insert("triangle")
            if carTrappedInCompound {
                currentDecisionSource = String(format: "🚨 車輛受困圍欄區 35s 無進展（剩 %.0fm）→ 按 △ 棄車跑上大馬路換高價車", filteredRobDistM ?? 0)
                appendTimeline(source: "🚨 受困棄車", detail: "駕車 35s 距離未減 50m（疑似圍欄/死巷）→ 按 △ 下車跑向主幹道重新 R1 掃描找車")
            } else {
                lastAutoEnterCarTriangleTime = nowTick
                currentDecisionSource = String(format: "🛑 抵達目標商店 %.0fm 內 → 煞停按 △ 下車進店搶劫", filteredRobDistM ?? 0)
            }
        }

        // --- WATER SWIMMING ESCAPE (G23): When GTA 6 shows "潛水"/"浮上水面", NEVER mistake swimming for driving
        // or spin 135° under pier pilings; sprint cleanly (`×`) toward open shore/dock and tap `□` to climb out! ---
        let swimOut = WaterSwimEscapePolicy.step(
            ocrLines: lastANE.allOCRTexts,
            openL: lastANE.depthAvailable ? lastANE.depthLeftOpen : 0.70,
            openC: lastANE.depthAvailable ? lastANE.depthCenterOpen : 0.70,
            openR: lastANE.depthAvailable ? lastANE.depthRightOpen : 0.70,
            minimapRoadSteerX: decoder.latestDirectCV().minimapRoadSteerX,
            hasMinimapRoad: (decoder.latestDirectCV().minimapRoadLeft + decoder.latestDirectCV().minimapRoadCenter + decoder.latestDirectCV().minimapRoadRight) >= 0.10,
            tickCounter: Int(padTickCounter)
        )
        if isAIRunning && !isHumanTakingOver && !isQTEActive && !menuVLMOnlyNow && !isSettingMapWaypoint && !isReturningToGTA6 && swimOut.isSwimming {
            unifiedS0TookControl = true
            lastDrivingLatched = false
            lx = swimOut.lx
            ly = swimOut.ly
            rx = swimOut.rx
            ry = 0
            r2 = 0
            l2 = 0
            buttons = 0
            currentKeys.removeAll()
            if swimOut.holdCross {
                buttons |= UInt32(CB_BTN_CROSS)
                currentKeys.insert("cross")
            }
            if swimOut.tapSquareClimb {
                buttons |= UInt32(CB_BTN_SQUARE)
                currentKeys.insert("square")
            }
            if currentDecisionSource != swimOut.reasonZh {
                currentDecisionSource = swimOut.reasonZh
            }
        }

        // --- CONSOLIDATED 60Hz UNIFIED S0-FSM CONTROLLER (Spin-In-Place Breakout + Wanted/NPC Survival + Climb-or-Detour + Minimap-Road Driving) ---
        // Never compete with CleanSellCarController when `v2GoalMode == "sell_car"` (eliminates K-Turn vs Clean reverse fighting!)
        if isAIRunning && !isHumanTakingOver && !isQTEActive && !isWatchdogUnstuckActive && !unifiedS0TookControl && !menuVLMOnlyNow
            && v2GoalMode != "sell_car" && v2GoalMode != "city_cruise"
            && activeBranch != .menuOCR && activeBranch != .cutsceneDialogue
            && enginePreset != .cloudJevFlash {
            let cvU = decoder.latestDirectCV()
            let dtU = lastUnifiedS0TickAt > 0 ? min(0.10, max(0.005, nowTick - lastUnifiedS0TickAt)) : (1.0 / 60.0)
            lastUnifiedS0TickAt = nowTick
            let fakeWantedActive = nowTick < faultInjectedWantedUntil
            let fakeSpinActive = nowTick < faultInjectedSpinUntil
            let fakeNpcActive = nowTick < faultInjectedNpcAttackUntil
            if fakeSpinActive {
                // Inject continuous circular spinning so SpinInPlaceDetector observes real GTA6 spinning video + compass yaw!
                lx = 26000; ly = -22000; rx = 25000; ry = 0; r2 = 0; l2 = 0
                lastCommandedLXNorm = 0.80
                lastCommandedRXNorm = 0.78
                unifiedS0TookControl = true
            }
            let effStars = fakeWantedActive ? max(hudWantedStars, faultInjectedWantedStars) : hudWantedStars
            let effPoliceAlert = fakeWantedActive || cvU.policeAlert
            let effPoliceRatio = fakeWantedActive ? max(cvU.policeZoneRatio, 0.28) : cvU.policeZoneRatio
            let effPoliceCX = fakeWantedActive ? faultInjectedPoliceCentroidX : cvU.policeCentroidX
            let effPoliceCY = fakeWantedActive ? -0.35 : cvU.policeCentroidY
            let effEscapeX = fakeWantedActive ? -0.85 : cvU.policeEscapeSteerX
            let isEarnGoal = (v2GoalMode == "rob_store" || v2GoalMode == "sell_car")
            let healthDropMin = (isEarnGoal && effStars == 0) ? 18 : 5
            let healthDroppedNow = (prevHudHealthPctForSurvival > 0 && hudHealthPct > 0 && (prevHudHealthPctForSurvival - hudHealthPct) >= healthDropMin)
            if hudHealthPct > 0 { prevHudHealthPctForSurvival = hudHealthPct }
            let effDamageVignette = fakeNpcActive ? max(cvU.damageVignette, 0.28) : ((isEarnGoal && !healthDroppedNow) ? 0.0 : cvU.damageVignette)
            let effEdgeThreat = fakeNpcActive ? "left" : ((isEarnGoal && !healthDroppedNow && effDamageVignette < 0.18) ? "none" : hudEdgeThreat)
            let liveMotionDiff = max(currentPixelDiff, cvU.pixelDiff)
            let ocrJoinU = lastANE.allOCRTexts.joined(separator: " ")
            let doorPromptVisibleU = ocrJoinU.contains("破窗") || ocrJoinU.contains("勾門鎖") || ocrJoinU.contains("門鎖")
            let hasNearbySellCarNow = (v2GoalMode == "sell_car")
                && lastANE.detectedObjects.contains { obj in
                    guard obj.isVehicle else { return false }
                    let lbl = obj.label.lowercased()
                    return (lbl == "car" || lbl == "truck" || lbl == "motorcycle") && obj.confidence >= 0.42 && obj.y2 >= 0.46
                }
            let suppressSellCarVault = SellCarApproachPolicy.shouldSuppressVault(
                goalMode: v2GoalMode,
                now: nowTick,
                lastCarSeenAt: curriculumLastCarSeenAt,
                hasNearbyVehicleNow: hasNearbySellCarNow,
                wantedStars: effStars
            )
            let strictDrivingConfirmed = vehicleEval.confirmedDriving
                && (activeBranch == .driving || lastDrivingLatched || (localMetaSceneState == "driving" && (nowTick - localMetaUpdatedAt) <= 10.0))
            let waitingForIgnitionHotwire = strictDrivingConfirmed && !curriculumEngineStarted && seatedIdleNoMoveSec < 2.2
            let boardingNow = (nowTick - lastAutoEnterCarTriangleTime) < 4.0
                || nowTick < curriculumDoorAnimUntil
                || doorPromptVisibleU
                || waitingForIgnitionHotwire
                || (!strictDrivingConfirmed && suppressSellCarVault)
            let gpsBurnoutNow = drivingGPSBurnoutTracker.update(
                now: nowTick,
                inVehicle: strictDrivingConfirmed,
                throttleR2: lastAppliedR2,
                gpsDistM: filteredRobDistM
            )
            let hasReachableCarForEscape = lastANE.detectedObjects.contains { obj in
                guard obj.isVehicle else { return false }
                let lbl = obj.label.lowercased()
                return (lbl == "car" || lbl == "truck" || lbl == "motorcycle") && obj.confidence >= 0.42 && obj.y2 >= 0.48
            } && nowTick >= wedgedVehicleExitUntil
            let sanitizedFSMForUnifiedS0 = (committedMacroState.fsm == "wanted_evasion" && effStars == 0 && effPoliceRatio < 0.02)
                ? (strictDrivingConfirmed ? "driving" : "on_foot")
                : committedMacroState.fsm
            // 3Hz asynchronous Vision OCR on GTA 6's bottom-left turn-by-turn banner (above minimap) while driving!
            if strictDrivingConfirmed && !turnBannerScanInFlight && (nowTick - lastTurnBannerScanAt) >= 0.33,
               let pbTurn = decoder.latestPixelBuffer() {
                lastTurnBannerScanAt = nowTick
                turnBannerScanInFlight = true
                Task.detached(priority: .userInitiated) { [weak self] in
                    let req = VNRecognizeTextRequest()
                    req.recognitionLevel = .accurate
                    req.recognitionLanguages = ["zh-Hant", "en-US"]
                    req.usesLanguageCorrection = false
                    req.minimumTextHeight = 0.012
                    // Bottom-left above minimap (Vision bottom-up y=0.14..0.38)
                    req.regionOfInterest = CGRect(x: 0.01, y: 0.14, width: 0.25, height: 0.24)
                    let handler = VNImageRequestHandler(cvPixelBuffer: pbTurn, orientation: .up, options: [:])
                    try? handler.perform([req])
                    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                    let parsed = GTA6TurnBannerParser.parse(ocrLines: lines)
                    let finishedAt = Date().timeIntervalSinceReferenceDate
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        self.turnBannerScanInFlight = false
                        if let p = parsed {
                            self.lastTurnBanner = p
                            self.lastTurnBannerAt = finishedAt
                        }
                    }
                }
            }
            let freshTurnBanner: GTA6TurnBanner? = (strictDrivingConfirmed && lastTurnBannerAt > 0 && (nowTick - lastTurnBannerAt) <= 1.15)
                ? lastTurnBanner
                : nil
            let uOut = unifiedS0FSM.step(UnifiedS0FSMController.Input(
                nowTs: nowTick,
                dt: dtU,
                fsm: (effStars >= 1 && moduleToggles.enableFSMWantedEvasion) ? "wanted_evasion" : sanitizedFSMForUnifiedS0,
                microGoalID: committedMacroState.microGoalID,
                isDrivingConfirmed: strictDrivingConfirmed,
                wantedStars: effStars,
                policeAlert: effPoliceAlert,
                policeZoneRatio: effPoliceRatio,
                policeCentroidX: effPoliceCX,
                policeCentroidY: effPoliceCY,
                policeEscapeSteerX: effEscapeX,
                depthOpenL: lastANE.depthAvailable ? lastANE.depthLeftOpen : cvU.forwardLeftOpen,
                depthOpenC: lastANE.depthAvailable ? lastANE.depthCenterOpen : cvU.forwardCenterOpen,
                depthOpenR: lastANE.depthAvailable ? lastANE.depthRightOpen : cvU.forwardRightOpen,
                gpsDetected: cvU.gpsDetected,
                gpsNearOffset: cvU.nearOffset,
                gpsFarOffset: cvU.farOffset,
                pixelDiff: liveMotionDiff,
                frontCollisionRisk: lastANE.frontCollisionRisk,
                damageVignette: effDamageVignette,
                edgeThreat: effEdgeThreat,
                gunshotDetected: (isEarnGoal ? (healthDroppedNow || effDamageVignette >= 0.18 || effEdgeThreat != "none") : acousticAlert.gunshotDetected),
                healthDropped: healthDroppedNow,
                minimapRoadLeft: cvU.minimapRoadLeft,
                minimapRoadCenter: cvU.minimapRoadCenter,
                minimapRoadRight: cvU.minimapRoadRight,
                minimapRoadSteerX: cvU.minimapRoadSteerX,
                compassYawDelta: cvU.compassYawDelta,
                lateralFlow: cvU.lateralFlow,
                prevCmdLX: lastCommandedLXNorm,
                prevCmdLY: lastCommandedLYNorm,
                prevCmdRX: lastCommandedRXNorm,
                boardingInProgress: boardingNow,
                lumaDescriptor: cvU.lumaDescriptor,
                minimapPatch: cvU.minimapPatch,
                targetCardinal: targetCardinalHeading,
                compassCardinal: !cvU.compassCardinal.isEmpty ? cvU.compassCardinal : lastANE.compassCardinal,
                compassCardinalX: !cvU.compassCardinal.isEmpty ? cvU.compassCardinalX : lastANE.compassCardinalX,
                nearReachableCar: hasReachableCarForEscape,
                gpsBurnoutStall: gpsBurnoutNow,
                turnBannerSteer: freshTurnBanner?.steerBias ?? 0.0,
                turnBannerFeet: freshTurnBanner?.distanceFeet ?? 9999.0,
                gpsDistanceMeters: filteredRobDistM
            ))
            if abs(spinScore - uOut.spinScore) > 0.03 { spinScore = uOut.spinScore }
            if spinStatusText != uOut.spinStatusZh { spinStatusText = uOut.spinStatusZh }
            if spinBreakCount != unifiedS0FSM.spinBreakCount { spinBreakCount = unifiedS0FSM.spinBreakCount }
            if uOut.spinDetectedThisTick {
                faultInjectedSpinUntil = 0
                appendTimeline(source: "🌀 原地打轉突圍", detail: uOut.spinStatusZh)
            }
            if uOut.tookControl {
                unifiedS0TookControl = true
                lx = uOut.lx
                ly = uOut.ly
                rx = uOut.rx
                ry = uOut.ry
                r2 = uOut.r2
                l2 = uOut.l2
                if uOut.tapSquare && !suppressSellCarVault {
                    buttons |= UInt32(CB_BTN_SQUARE)
                    currentKeys.insert("square")
                }
                if uOut.tapTriangle {
                    // NEVER jump back out of a freshly entered/unlocked car (< 18s after boarding/seating)!
                    let safeToAbandonDeadCar = (nowTick - lastAutoEnterCarTriangleTime) >= 18.0
                        && (nowTick - curriculumLastSeatedAt) >= 18.0
                    if safeToAbandonDeadCar {
                        r2 = 0; l2 = 0; lx = 0; ly = 0; rx = 0; ry = 0
                        buttons |= UInt32(CB_BTN_TRIANGLE)
                        currentKeys.insert("triangle")
                        activeKeyExpirations["triangle"] = now.addingTimeInterval(0.30)
                        lastDrivingLatched = false
                        curriculumEngineStarted = false
                        curriculumLastSeatedAt = 0
                        curriculumDriveStallAcc = 0
                        curriculumTotalVehicleStallAcc = 0
                        // NOTE: Do NOT set lastAutoEnterCarTriangleTime here (we're EXITING, not boarding!),
                        // so on-foot wall-detour activates immediately after the 2.0s door-exit animation!
                        curriculumDoorAnimUntil = nowTick + 2.0
                        wedgedVehicleExitUntil = nowTick + 12.0
                        blacklistedCarSectors.append((cx: 0.50, expiresAt: nowTick + 25.0))
                        appendTimeline(source: "🚨 卡死換車", detail: uOut.statusZh + "（遠離原車 12s＋封鎖 25s）")
                    }
                }
                if uOut.holdCross {
                    buttons |= UInt32(CB_BTN_CROSS)
                    currentKeys.insert("cross")
                }
                if !uOut.statusZh.isEmpty && currentDecisionSource != uOut.statusZh {
                    currentDecisionSource = uOut.statusZh
                }
            }
            lastCommandedLXNorm = Double(lx) / 32767.0
            lastCommandedLYNorm = Double(ly) / 32767.0
            lastCommandedRXNorm = Double(rx) / 32767.0
        } else {
            lastUnifiedS0TickAt = nowTick
        }

        // --- HARD MULTI-SIGNAL VEHICLE-vs-ON-FOOT SAFETY GATE (Prevents Accidental Gun Drawing L1/R1/L2/R2 On Foot & Drive-By R1!) ---
        let scoreTag = String(format: "%+.2f", vehicleEval.score)
        if isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow && !v2AtomicTookControl {
            if !moduleToggles.enableVehicleSafetyGate {
                if r2GateBlocked != false { r2GateBlocked = false }
                let bypassReason = "🔓 載具安全閘已停用（隔離測試模式放行 R2/L2）"
                if r2GateReason != bypassReason { r2GateReason = bypassReason }
            } else {
            var hadTriggerEvent = false
            let cloudConfirmedDriving = (enginePreset == .cloudJevFlash
                && latestCloudActionChunk?.sceneState == "driving"
                && (Date().timeIntervalSince1970 - (latestCloudActionChunk?.receivedAtEpochSec ?? 0)) <= 2.5)
            let confirmedVehicle = vehicleEval.confirmedDriving || cloudConfirmedDriving
            let hasRealCombatEvidence = hudWantedStars >= 1 || acousticAlert.gunshotDetected || hudEdgeThreat != "none"
            let combatAuthorized = (lockedBranchID == AgentBranch.combat.rawValue)
                || (activeBranch == .combat && moduleToggles.enableFSMCombat && hasRealCombatEvidence)
            if !confirmedVehicle && !combatAuthorized {
                let allowOnFootR1Scan = (v2GoalMode == "sell_car")
                let hadTrigger = (r2 > 0 || l2 > 0 || currentKeys.contains("r2") || currentKeys.contains("l2")
                    || (buttons & UInt32(CB_BTN_L1)) != 0
                    || currentKeys.contains("l1")
                    || (!allowOnFootR1Scan && ((buttons & UInt32(CB_BTN_R1)) != 0 || currentKeys.contains("r1"))))
                hadTriggerEvent = hadTrigger
                r2 = 0
                l2 = 0
                buttons &= ~UInt32(CB_BTN_L1)
                currentKeys.remove("r2")
                currentKeys.remove("l2")
                currentKeys.remove("l1")
                activeKeyExpirations.removeValue(forKey: "l1")
                if !allowOnFootR1Scan {
                    buttons &= ~UInt32(CB_BTN_R1)
                    currentKeys.remove("r1")
                    activeKeyExpirations.removeValue(forKey: "r1")
                }
                if lastAppliedR2 != 0 { lastAppliedR2 = 0 }
                if lastAppliedL2 != 0 { lastAppliedL2 = 0 }
                if r2GateBlocked != hadTrigger { r2GateBlocked = hadTrigger }
                let nextGateReason = hadTrigger
                    ? "🔒 已攔截步行拔槍/射擊 R2/L2/L1（分=\(scoreTag): \(vehicleEval.summary)）"
                    : (allowOnFootR1Scan
                        ? "🔍 賣車掃描放行 R1・禁拔槍 R2/L2/L1（分=\(scoreTag)）"
                        : "🔒 步行安全鎖定禁拔槍 R2/L2/L1/R1（分=\(scoreTag): \(vehicleEval.summary)）")
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            } else if confirmedVehicle && !combatAuthorized {
                // Driving safety: allow R2 gas / L2 brake, but block R1 (GTA 6 drive-by shooting out the window!)
                let blockedDriveBy = currentKeys.remove("r1") != nil
                hadTriggerEvent = blockedDriveBy || (r2 > 5 || l2 > 5)
                if r2GateBlocked != blockedDriveBy { r2GateBlocked = blockedDriveBy }
                let nextGateReason = blockedDriveBy
                    ? "🚗 載具安全（分=\(scoreTag)）已攔截 R1 車窗射擊"
                    : "🚗 載具放行 R2/L2（分=\(scoreTag): \(vehicleEval.summary)，禁 R1）"
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            } else {
                hadTriggerEvent = (r2 > 5 || l2 > 5)
                if r2GateBlocked != false { r2GateBlocked = false }
                let nextGateReason = "🎯 戰鬥授權 R2/L2（通緝=\(hudWantedStars)★ 槍聲=\(acousticAlert.gunshotDetected ? "有" : "無")）"
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            }
            if r2GateBlocked || hadTriggerEvent {
                computeProfiler.tickBlock("r2Gate")
            }
            }
        } else {
            if r2GateBlocked != false { r2GateBlocked = false }
            let standbyReason = vehicleEval.confirmedDriving
                ? "🚗 待命載具（分=\(scoreTag): \(vehicleEval.summary)）"
                : "🔒 待命步行保護（分=\(scoreTag): \(vehicleEval.summary)）"
            if r2GateReason != standbyReason { r2GateReason = standbyReason }
        }

        // --- AUTO-EXIT STUCK FULL-SCREEN MAP / PAUSE MENU (Press ○ cleanly every 1.25s when not running waypoint macro!) ---
        let liveMenuOCRJoined = lastANE.allOCRTexts.joined(separator: " ")
        let liveHasMapMenuOCR = liveMenuOCRJoined.contains("地圖")
            || liveMenuOCRJoined.contains("設定目的地")
            || liveMenuOCRJoined.contains("重新置中")
            || liveMenuOCRJoined.contains("重新")
            || liveMenuOCRJoined.contains("2D：")
            || liveMenuOCRJoined.contains("圖例")
            || liveMenuOCRJoined.lowercased().contains("set waypoint")
        // ONLY auto-press ○ on genuine confirmed Map OCR (never on spurious VLM/ANE menu flickers in 3D streets, which causes crouching!)
        if isAIRunning && !isHumanTakingOver && !isSettingMapWaypoint && !v2AtomicTookControl && liveHasMapMenuOCR {
            lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
            buttons &= ~(UInt32(CB_BTN_CROSS) | UInt32(CB_BTN_SQUARE) | UInt32(CB_BTN_TRIANGLE))
            currentKeys.remove("r2"); currentKeys.remove("l2")
            if activeQTEType != "none" {
                activeQTEType = "none"
                qteStatusText = ""
                rightCrackingMode = .none
                leftCrackingMode = .none
            }
            if (nowTick - lastMapMenuExitCircleAt) >= 1.25 {
                lastMapMenuExitCircleAt = nowTick
                activeKeyExpirations["circle"] = now.addingTimeInterval(0.20)
                appendTimeline(source: "🗺️ 自動關地圖", detail: "偵測停留在全螢幕地圖/選單 → 自動按 ○ 返回 3D 遊戲畫面")
            }
            if let exp = activeKeyExpirations["circle"], exp > now {
                buttons |= UInt32(CB_BTN_CIRCLE)
                currentKeys.insert("circle")
            }
        }

        // --- PROGRESSIVE CURRICULUM ACTION-SPACE MASK & 60Hz CLOSED-LOOP EVALUATOR (L0 -> L9) ---
        // Yield cleanly to CleanSellCarController (`sell_car`), UnifiedS0FSMController, Waypoint Map Macro, or Stuck-Menu Auto-Exit!
        if v2GoalMode != "sell_car" && isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow && !unifiedS0TookControl && !menuVLMOnlyNow && !isSettingMapWaypoint && !isReturningToGTA6 && activeBranch != .menuOCR && !liveHasMapMenuOCR && enginePreset != .cloudJevFlash && v2GoalMode != "city_cruise" {
            let lvl = tuningState.activeLevel
            let dt = (curriculumLastTickTime > 0) ? min(0.15, max(0.005, nowTick - curriculumLastTickTime)) : (1.0 / 60.0)
            curriculumLastTickTime = nowTick
            let openL = lastANE.depthAvailable ? lastANE.depthLeftOpen : 0.70
            let openR = lastANE.depthAvailable ? lastANE.depthRightOpen : 0.70
            let openC = lastANE.depthAvailable ? lastANE.depthCenterOpen : 0.70
            // On foot, the 3rd-person protagonist's own back occupies depthC! Only treat as genuinely blocked
            // when BOTH left & right flanks are closed OR optical flow is stuck.
            let genuineOnFootBlock = (openL < 0.24 && openR < 0.24) || stuckLowDiffSeconds > 1.3
            // Pick best non-protagonist YOLO target (prefer vehicle for L2/L7, vehicle or person for L1)
            blacklistedCarSectors.removeAll { $0.expiresAt <= nowTick }
            let isCarSectorBlacklisted: (Double) -> Bool = { cx in
                self.blacklistedCarSectors.contains { abs(cx - $0.cx) <= 0.14 && $0.expiresAt > nowTick }
            }
            let detectedObjs = lastANE.detectedObjects
            let findTargetObject: (Bool) -> DetectedSceneObject? = { vehiclesOnly in
                let candidates = detectedObjs.filter { obj in
                    let cx = obj.x + obj.w * 0.5
                    let isSelfProtagonist = !obj.isVehicle && obj.h >= 0.36 && cx >= 0.34 && cx <= 0.66 && (obj.y + obj.h) >= 0.75
                    if isSelfProtagonist { return false }
                    let lbl = obj.label.lowercased()
                    let isDriveableStreetVehicle = (lbl == "car" || lbl == "truck" || lbl == "motorcycle") && obj.confidence >= 0.44 && obj.y2 >= 0.50
                    return vehiclesOnly ? isDriveableStreetVehicle : (isDriveableStreetVehicle || lbl == "person")
                }
                return candidates.max(by: { ($0.w * $0.h) < ($1.w * $1.h) })
            }
            let findReachableCar: () -> DetectedSceneObject? = {
                let allReachable = detectedObjs.filter { obj in
                    guard obj.isVehicle else { return false }
                    let lbl = obj.label.lowercased()
                    guard (lbl == "car" || lbl == "truck" || lbl == "motorcycle") && obj.confidence >= 0.42 && obj.y2 >= 0.48 else {
                        return false
                    }
                    let cx = obj.x + obj.w * 0.5
                    return !isCarSectorBlacklisted(cx)
                }
                // Skip oversized detached cargo semi-trailers (w > 0.58 or top y < 0.22) when normal cars exist
                let drivable = allReachable.filter { obj in
                    let lbl = obj.label.lowercased()
                    if lbl == "truck" && (obj.w > 0.58 || obj.y < 0.22) { return false }
                    return true
                }
                let pool = drivable.isEmpty ? allReachable : drivable
                let score: (DetectedSceneObject) -> Double = { obj in
                    let area = obj.w * obj.h
                    return obj.label.lowercased() == "car" ? area * 2.0 : area
                }
                return pool.max(by: { score($0) < score($1) })
            }
            let checkCarApproachBlocked: (DetectedSceneObject) -> Bool = { car in
                let cx = car.x + car.w * 0.5
                let w = car.w
                if self.carApproachTrackStartAt <= 0 || abs(cx - self.carApproachLastCx) > 0.20 {
                    self.carApproachTrackStartAt = nowTick
                    self.carApproachStartW = w
                    self.carApproachBestW = w
                    self.carApproachLastCx = cx
                    return false
                }
                self.carApproachLastCx = cx
                if w > self.carApproachBestW + 0.025 {
                    self.carApproachBestW = w
                    self.carApproachStartW = w
                    self.carApproachTrackStartAt = nowTick
                    return false
                }
                let stallDur = nowTick - self.carApproachTrackStartAt
                let fenceDepthBlocked = (openC < 0.35 || openL < 0.35 || openR < 0.35) && w < 0.24 && stallDur >= 2.5
                let noGrowthStall = stallDur >= 4.0 && (self.carApproachBestW - self.carApproachStartW) < 0.025 && w < 0.28
                if noGrowthStall || fenceDepthBlocked {
                    self.blacklistedCarSectors.append((cx: cx, expiresAt: nowTick + 12.0))
                    self.carApproachTrackStartAt = 0
                    self.curriculumLastCarSeenAt = 0
                    self.appendTimeline(
                        source: "🚧 障礙車黑名單",
                        detail: String(
                            format: "封鎖無法靠近車輛扇區 cx=%.2f±0.14 (w=%.2f, 停滯=%.1fs, depth=%.0f/%.0f/%.0f%%) 12s",
                            cx, w, stallDur, openL * 100, openC * 100, openR * 100
                        )
                    )
                    return true
                }
                return false
            }

            // Helper: approach nearest reachable car with OCR-verified locked-door (□ 破窗 / △ 勾門鎖) boarding + full door-anim protection
            let driveEnterCarStep: () -> Void = {
                r2 = 0; l2 = 0
                currentKeys.remove("r2"); currentKeys.remove("l2")
                let holdingSquareNow = self.activeKeyExpirations["square"] != nil && (self.activeKeyExpirations["square"] ?? .distantPast) > now
                let holdingTriangleNow = self.activeKeyExpirations["triangle"] != nil && (self.activeKeyExpirations["triangle"] ?? .distantPast) > now
                if holdingSquareNow {
                    // Hold □ (破窗) cleanly without walking away from the door!
                    lx = 0; ly = 0; rx = 0; ry = 0
                    self.carApproachTrackStartAt = nowTick
                    self.lastAutoEnterCarTriangleTime = nowTick
                    buttons |= UInt32(CB_BTN_SQUARE)
                    currentKeys.insert("square")
                    return
                }
                if holdingTriangleNow {
                    // Hold/tap △ (上車 / 勾門鎖) cleanly without walking away from the door!
                    lx = 0; ly = 0; rx = 0; ry = 0
                    self.carApproachTrackStartAt = nowTick
                    self.lastAutoEnterCarTriangleTime = nowTick
                    buttons |= UInt32(CB_BTN_TRIANGLE)
                    currentKeys.insert("triangle")
                    return
                }
                let ocrJoined = self.lastANE.allOCRTexts.joined(separator: " ")
                let ocrLower = ocrJoined.lowercased()
                let hasBreakWindowPrompt = ocrJoined.contains("破窗") || ocrJoined.contains("勾門鎖")
                    || ocrJoined.contains("門鎖") || ocrJoined.contains("複製鑰匙")
                    || ocrLower.contains("break window")
                    || ocrLower.contains("smash") || ocrLower.contains("lockpick")
                if hasBreakWindowPrompt {
                    if self.curriculumPromptFirstSeenAt <= 0 {
                        self.curriculumPromptFirstSeenAt = nowTick
                        self.curriculumPromptActionStage = 0
                        self.curriculumInteractAttemptCount = 0
                        self.appendTimeline(source: "🔓 鎖車選單", detail: "OCR 偵測車門提示「\(ocrJoined.prefix(32))」→ 鎖定機位準備解鎖/破窗")
                    }
                } else if self.curriculumPromptFirstSeenAt > 0 && (nowTick - self.curriculumLastInteractAt) > 4.5 {
                    self.curriculumPromptFirstSeenAt = 0
                    self.curriculumPromptActionStage = 0
                }
                let triangleStalledInLockpick = self.curriculumLastTriangleAt > 0
                    && (nowTick - self.curriculumLastTriangleAt) >= 2.2
                    && !vehicleEval.confirmedDriving
                let clearlyStandingOutside = self.lastANE.characterDetected && self.lastANE.characterBoxH >= 0.28
                let safeToPressEnter = (nowTick - self.curriculumRunStartTime) > 1.2
                    && !vehicleEval.confirmedDriving
                    && (clearlyStandingOutside || hasBreakWindowPrompt || (nowTick - self.lastConfirmedDrivingTime) > 6.0)

                // PRIORITY 1: Real locked-door prompt (△ 勾門鎖 / □ 破窗) is visible on screen right now!
                // STRICT USER RULE: NEVER smash window (□ 破窗)! ALWAYS use △ 勾門鎖 -> Lockpick QTE!
                if hasBreakWindowPrompt && safeToPressEnter {
                    lx = 0; ly = 0; rx = 0; ry = 0
                    self.onFootNoCarAcc = 0.0
                    self.carApproachTrackStartAt = nowTick
                    self.lastAutoEnterCarTriangleTime = nowTick
                    let promptAge = nowTick - self.curriculumPromptFirstSeenAt
                    let sinceLastDoorAction = nowTick - self.curriculumLastInteractAt
                    let minWaitSec: Double = (self.curriculumPromptActionStage == 0) ? 1.50 : 2.6
                    if promptAge >= 0.35 && sinceLastDoorAction >= minWaitSec {
                        self.curriculumLastInteractAt = nowTick
                        self.curriculumLastTriangleAt = nowTick
                        self.lastLockedDoorTriangleAt = nowTick
                        self.lockpickFalseCooldownUntil = 0
                        self.curriculumDoorAnimUntil = nowTick + 5.0
                        self.curriculumPromptActionStage += 1
                        self.activeKeyExpirations["triangle"] = now.addingTimeInterval(0.32)
                        buttons |= UInt32(CB_BTN_TRIANGLE)
                        currentKeys.insert("triangle")
                        self.appendTimeline(source: "🔓 純勾鎖上車", detail: "偵測車門提示「\(ocrJoined.prefix(24))」→ 只按 △ 勾門鎖進兩段式 R 掃描（禁用 □ 破窗）")
                    }
                    return
                }

                // PRIORITY 1.05: Smart-key luxury cars ("△ 複製鑰匙 / □ 破窗") are now handled by PRIORITY 1 above
                // (video-proven in Sell-Car #35: pressing △ opens the pink-ring (R) cloner which our lockpick_r solves in ~5s with 0★!).

                // PRIORITY 1.1: Front-hood / trunk "打開/關閉" prompt in `sell_car` -> NEVER press △ (pops hood!); sidestep around to driver's side door!
                if SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: self.v2GoalMode, ocrLines: self.lastANE.allOCRTexts) {
                    let sideDir: Double = (openR >= openL) ? 1.0 : -1.0
                    lx = Int16((sideDir * 27000.0).rounded())
                    ly = -14000
                    rx = Int16((-sideDir * 12000.0).rounded())
                    ry = 0; r2 = 0; l2 = 0
                    buttons &= ~UInt32(CB_BTN_TRIANGLE)
                    currentKeys.remove("triangle")
                    self.currentDecisionSource = "🚪 偵測引擎蓋/後車廂「打開」→ 側繞至駕駛座車門"
                    return
                }

                // Never walk away during the door-opening / lockpick handoff animation! (ZERO □ window smash!)
                // Fast-abort dead wait after 1.5s if pixelDiff < 0.005 (static wheelless junkyard prop, no door anim started!)
                if nowTick < self.curriculumDoorAnimUntil {
                    let deadPropWait = (nowTick - self.curriculumLastTriangleAt) >= 1.5
                        && self.latestSwiftS0MotionEnergy < 0.005
                        && !hasBreakWindowPrompt
                        && !self.isQTEActive
                    if deadPropWait {
                        self.curriculumDoorAnimUntil = 0
                        self.currentDecisionSource = "🚧 靜態廢車無上車反應，提早結束等待"
                    } else {
                        self.lastAutoEnterCarTriangleTime = nowTick
                        lx = 0; ly = 0; rx = 0; ry = 0
                        self.carApproachTrackStartAt = nowTick
                        self.currentDecisionSource = "🔓 等待車門/勾鎖動畫"
                        return
                    }
                }

                // After abandoning a wedged/flipped vehicle, walk cleanly away toward open space + minimap road for 12s before boarding again!
                if nowTick < self.wedgedVehicleExitUntil {
                    let liveCVExit = self.decoder.latestDirectCV()
                    let facingWaterOrDeadEnd = liveCVExit.minimapRoadLeft < 0.08
                        && liveCVExit.minimapRoadCenter < 0.08
                        && liveCVExit.minimapRoadRight < 0.08
                    if facingWaterOrDeadEnd || openC < 0.48 {
                        let turnDir: Double = (openR >= openL) ? 1.0 : -1.0
                        lx = Int16((turnDir * 30000.0).rounded())
                        ly = openC < 0.36 ? 18000 : -14000
                        rx = Int16((turnDir * 24000.0).rounded())
                        ry = 0
                    } else {
                        let depthFlank = max(-0.55, min(0.55, (openR - openL) * 0.95))
                        let steer = max(-0.75, min(0.75, liveCVExit.minimapRoadSteerX * 0.55 + depthFlank * 0.45))
                        lx = Int16((steer * 30000.0).rounded())
                        ly = -31000
                        rx = Int16((steer * 14000.0).rounded())
                        ry = 0
                        if Int(nowTick * 4.0) % 2 == 0 {
                            buttons |= UInt32(CB_BTN_CROSS)
                            currentKeys.insert("cross")
                        }
                    }
                    return
                }

                // PRIORITY 1.5 (rob_store autonomous earning):
                // When near/inside target store (<=45m) or VLM sees doorway/interior, execute VLM-guided store entry & robbery!
                // When 45..280m from marked robbery store, sprint DIRECTLY along top-compass gpsWaypointX (skip random car detours!)
                let robDistM = filteredRobDistM ?? 9999.0
                let robWpX = self.lastANE.gpsWaypointX
                let robAtStoreNow = (self.v2GoalMode == "rob_store")
                    && !self.cashGoalReached
                    && (robDistM <= 26.0 || (robDistM <= 45.0 && (self.vlmRobberyLocation == "inside_store" || self.vlmRobberyLocation == "doorway")))
                if robAtStoreNow {
                    // Kick off async Qwen2.5-VL-3B tactical robbery step every 2.1s
                    if !self.isPollingVLMRobbery && (nowTick - self.vlmRobberyUpdatedAt) >= 2.1 {
                        self.triggerVLMRobberyStepAsync()
                    }
                    let act = self.vlmRobberyAction
                    let sx = max(-1.0, min(1.0, self.vlmRobberySteerX))
                    let ocrAll = self.lastANE.allOCRTexts.joined(separator: " ")
                    let hasLootPromptOCR = ocrAll.contains("拿取") || ocrAll.contains("搜刮") || ocrAll.contains("打開")
                        || ocrAll.contains("收銀") || ocrAll.contains("搶劫") || ocrAll.contains("出售")
                        || ocrAll.contains("砸") || ocrAll.contains("偷")
                    if hasLootPromptOCR || act == "loot_prompt" {
                        lx = Int16((sx * 14000.0).rounded())
                        ly = -12000
                        rx = Int16((sx * 12000.0).rounded())
                        r2 = 0; l2 = 0
                        let btn = self.vlmRobberyButton != "none" ? self.vlmRobberyButton : (self.lastANE.promptSuggestedButton != "none" ? self.lastANE.promptSuggestedButton.lowercased() : "triangle")
                        if (self.padTickCounter % 10) < 5 {
                            switch btn {
                            case "square": buttons |= UInt32(CB_BTN_SQUARE); currentKeys.insert("square")
                            case "cross": buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross")
                            case "r1": buttons |= UInt32(CB_BTN_R1); currentKeys.insert("r1")
                            case "circle": buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                            default: buttons |= UInt32(CB_BTN_TRIANGLE); currentKeys.insert("triangle")
                            }
                        }
                        self.currentDecisionSource = "💰 搶劫搜刮：\(self.vlmRobberyReasonZh.isEmpty ? "執行互動拿取現金(\(btn))" : self.vlmRobberyReasonZh)"
                        return
                    } else if act == "intimidate_clerk" {
                        // Aim gun (L2=235) at clerk behind counter to force register cash handover!
                        if (nowTick - self.lastRobberyWeaponDrawAt) > 6.0 {
                            self.lastRobberyWeaponDrawAt = nowTick
                            buttons |= UInt32(CB_BTN_L1); currentKeys.insert("l1")
                        }
                        lx = Int16((sx * 12000.0).rounded())
                        ly = -8000
                        rx = Int16((sx * 16000.0).rounded())
                        ry = 0
                        l2 = 235; r2 = 0
                        currentKeys.insert("l2")
                        self.currentDecisionSource = "🔫 威嚇店員(L2瞄準)：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "smash_case" {
                        lx = Int16((sx * 16000.0).rounded())
                        ly = -16000
                        rx = Int16((sx * 14000.0).rounded())
                        r2 = 0; l2 = 0
                        if (self.padTickCounter % 14) < 5 {
                            buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                        }
                        self.currentDecisionSource = "💎 砸窗搶奪(○/□)：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "escape_out" {
                        lx = Int16((sx * 26000.0).rounded())
                        ly = -31000
                        rx = Int16((sx * 16000.0).rounded())
                        r2 = 0; l2 = 0
                        if (self.padTickCounter % 12) < 9 { buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross") }
                        self.currentDecisionSource = "🏃 撤離商店：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "walk_door" || act == "approach_counter" {
                        if self.lastANE.depthAvailable && (self.lastANE.frontCollisionRisk || openC < 0.40) {
                            let avoid = self.robDepthAvoider.step(
                                now: nowTick,
                                depthAvailable: true,
                                openL: openL, openC: openC, openR: openR,
                                frontCollisionRisk: self.lastANE.frontCollisionRisk,
                                wpX: robWpX, distM: robDistM
                            )
                            lx = avoid.lx; ly = avoid.ly; rx = avoid.rx
                            r2 = 0; l2 = 0
                            self.currentDecisionSource = avoid.reasonZh
                            return
                        }
                        let depthFlank = max(-0.55, min(0.55, (openR - openL) * 1.10))
                        let steer = max(-0.85, min(0.85, sx * 0.65 + depthFlank * 0.35))
                        lx = Int16((steer * 24000.0).rounded())
                        ly = -22000
                        rx = Int16((steer * 16500.0).rounded())
                        r2 = 0; l2 = 0
                        self.currentDecisionSource = "🚪 進店逼近目標：\(self.vlmRobberyReasonZh)"
                        return
                    } else {
                        // turn_scan or waiting for first VLM step: align toward compass waypoint if outside
                        if let wpX = robWpX {
                            let err = max(-1.0, min(1.0, (wpX - 0.50) * 2.4))
                            lx = Int16((err * 24000.0).rounded())
                            ly = -24000
                            rx = Int16((err * 16000.0).rounded())
                        } else {
                            lx = 0; ly = -12000; rx = Int16((sx == 0 ? 16000 : sx * 18000).rounded())
                        }
                        r2 = 0; l2 = 0
                        self.currentDecisionSource = "👁️ VLM 搜尋入口/收銀機：\(self.vlmRobberyReasonZh)"
                        return
                    }
                } else if self.v2GoalMode == "rob_store" && !self.cashGoalReached && (robDistM < 900.0 || robDistM >= 9998.0) {
                    // Track 4.5s distance progress for Bug2 detour (auto-flips escape side if stuck twice!)
                    let bug2 = self.robBug2Tracker.update(now: nowTick, distM: robDistM, openL: openL, openR: openR, stallWindowSec: 4.5, detourDurationSec: 6.5)
                    let liveCVB = self.decoder.latestDirectCV()
                    let hasRoad = (liveCVB.minimapRoadLeft + liveCVB.minimapRoadCenter + liveCVB.minimapRoadRight) >= 0.12
                    if bug2.inDetour {
                        let rem = bug2.remainingSec
                        if rem > 5.2 {
                            lx = Int16((bug2.dir * 26500.0).rounded())
                            ly = -4500
                            rx = Int16((bug2.dir * 25500.0).rounded())
                            self.currentDecisionSource = String(format: "🚪 Bug2 繞障轉向中（剩 %.1fs・目標 %.0fm）", rem, robDistM)
                            return
                        } else if self.lastANE.depthAvailable && (self.lastANE.frontCollisionRisk || openC < 0.44) {
                            let avoid = self.robDepthAvoider.step(
                                now: nowTick,
                                depthAvailable: true,
                                openL: openL, openC: openC, openR: openR,
                                frontCollisionRisk: self.lastANE.frontCollisionRisk,
                                wpX: nil, distM: robDistM,
                                minimapRoadSteerX: liveCVB.minimapRoadSteerX,
                                hasMinimapRoad: hasRoad
                            )
                            lx = avoid.lx; ly = avoid.ly; rx = avoid.rx
                            self.currentDecisionSource = avoid.reasonZh
                            return
                        } else {
                            let depthFlank = max(-0.75, min(0.75, (openR - openL) * 1.30))
                            let roadHint = hasRoad ? liveCVB.minimapRoadSteerX * 0.35 : 0.0
                            let s = max(-0.85, min(0.85, depthFlank * 0.72 + roadHint))
                            lx = Int16((s * 28500.0).rounded())
                            ly = -28000
                            rx = Int16((s * 19500.0).rounded())
                            self.currentDecisionSource = String(format: "🚪 Bug2 繞牆尋路中（剩 %.1fs・目標 %.0fm）", rem, robDistM)
                            return
                        }
                    }
                    // Real-time 60Hz DepthAnythingV2 Wall-Avoidance + Top-Compass Store Sprint!
                    let nav = self.robDepthAvoider.step(
                        now: nowTick,
                        depthAvailable: self.lastANE.depthAvailable,
                        openL: openL, openC: openC, openR: openR,
                        frontCollisionRisk: self.lastANE.frontCollisionRisk,
                        wpX: robWpX, distM: robDistM,
                        minimapRoadSteerX: liveCVB.minimapRoadSteerX,
                        hasMinimapRoad: hasRoad
                    )
                    lx = nav.lx
                    ly = nav.ly
                    rx = nav.rx
                    self.currentDecisionSource = nav.reasonZh
                    return
                }

                if let car = findReachableCar() {
                    self.onFootNoCarAcc = 0.0
                    if SellCarApproachPolicy.shouldResetInteractAttempts(now: nowTick, lastInteractAt: self.curriculumLastInteractAt) {
                        self.curriculumInteractAttemptCount = 0
                    }
                    if SellCarApproachPolicy.shouldBlacklistFailedCar(
                        attemptCount: self.curriculumInteractAttemptCount,
                        confirmedDriving: vehicleEval.confirmedDriving
                    ) {
                        // Blacklist un-enterable / junkyard prop vehicle sector for 22s after 3 close failed △ attempts + sprint away toward road!
                        let blockedCx = car.x + car.w * 0.5
                        self.blacklistedCarSectors.append((cx: blockedCx, expiresAt: nowTick + 22.0))
                        self.curriculumInteractAttemptCount = 0
                        self.curriculumLastCarSeenAt = 0
                        self.curriculumLastCarW = 0
                        self.curriculumLastTriangleAt = 0
                        self.carApproachTrackStartAt = 0
                        self.wedgedVehicleExitUntil = nowTick + 5.5
                        self.currentDecisionSource = "🚧 棄置無法上車廢車 → 按 × 跑向馬路找新車"
                        self.appendTimeline(
                            source: "🚧 障礙車黑名單",
                            detail: String(format: "3 次近距離上車無反應（疑似靜態廢車），封鎖扇區 cx=%.2f±0.14 22s 並衝往馬路改找真車", blockedCx)
                        )
                        let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                        lx = Int16((openDir * 30000.0).rounded())
                        ly = -30000
                        rx = Int16((openDir * 16000.0).rounded())
                        buttons |= UInt32(CB_BTN_CROSS)
                        currentKeys.insert("cross")
                        return
                    }
                    if checkCarApproachBlocked(car) {
                        // Immediately steer toward the more open side to bypass fence/obstacle!
                        let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                        lx = Int16((openDir * 32000.0).rounded())
                        ly = -32767
                        rx = Int16((openDir * 16000.0).rounded())
                        return
                    }
                    // SELL_CAR: Before stealing a candidate car, hold R1 (~0.75s) at COVER-SAFE distance (w=12..18%) to scan vehicle value!
                    // NEVER press R1 at close range (w > 18%) where fast approaching cars snap Jason into bumper COVER crouch!
                    if self.v2GoalMode == "sell_car" && !self.cashGoalReached && car.w >= 0.12 && car.w <= 0.18 && car.y2 >= 0.50 {
                        let scanDec = self.sellCarR1Scanner.step(
                            now: nowTick,
                            carCx: car.x + car.w * 0.5,
                            carW: car.w,
                            ocrLines: self.lastANE.allOCRTexts,
                            walletCashUSD: self.cashCurrentUSD
                        )
                        switch scanDec {
                        case .holdR1Scan(let slx, let sly, let srx, _, _, let reason):
                            lx = slx; ly = sly; rx = srx; ry = 0; r2 = 0; l2 = 0
                            self.carApproachTrackStartAt = nowTick
                            self.curriculumLastCarSeenAt = nowTick
                            buttons |= UInt32(CB_BTN_R1)
                            currentKeys.insert("r1")
                            self.currentDecisionSource = reason
                            return
                        case .skipLowValueCar(let val, let reason):
                            let blockedCx = car.x + car.w * 0.5
                            self.blacklistedCarSectors.append((cx: blockedCx, expiresAt: nowTick + 22.0))
                            self.currentDecisionSource = reason
                            self.appendTimeline(source: "💸 跳過低價車", detail: "R1 掃描車價 $\(val) (< $1,000)，封鎖扇區 22s 改找高價車")
                            let openDir: Double = (openR >= openL) ? 0.72 : -0.72
                            lx = Int16((openDir * 30000.0).rounded())
                            ly = -30500
                            rx = Int16((openDir * 18000.0).rounded())
                            buttons |= UInt32(CB_BTN_CROSS)
                            currentKeys.insert("cross")
                            return
                        case .approveSteal(_, let reason):
                            self.currentDecisionSource = reason
                        }
                    }
                    let errX = (car.x + car.w * 0.5) - 0.5
                    self.curriculumLastCarSeenAt = nowTick
                    self.curriculumLastCarErrX = errX
                    self.curriculumLastCarW = car.w
                    // Proportional Visual-Servoing Speed Modulation:
                    // 1. Deadzoned smooth camera lock (avoid whipping past target)
                    rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.85, min(0.85, errX * 1.5)) * 18000.0).rounded())
                    lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.55, min(0.55, errX * 1.0)) * 28000.0).rounded())
                    // 2. Turn-First when off-center + Smooth Deceleration when close to door
                    let turnLy: Int16 = abs(errX) > 0.32 ? -6000 : (abs(errX) > 0.18 ? -16000 : -26000)
                    let distLy: Int16 = car.w >= 0.25 ? -9500 : (car.w >= 0.18 ? -17500 : -26000)
                    ly = max(turnLy, distLy) // Less negative = slower forward speed so we never overshoot out of frame!
                    self.currentDecisionSource = String(format: "🚗 鎖定路邊車輛逼近 (w=%.0f%%, err=%+.2f)", car.w * 100.0, errX)
                    let sinceInteract = nowTick - self.curriculumLastInteractAt
                    let inTriangleRange = SellCarApproachPolicy.isCloseEnoughToPressTriangle(
                        carW: car.w,
                        carY2: car.y2,
                        depthOpenPct: car.depthOpenPct,
                        hasDoorPrompt: hasBreakWindowPrompt
                    )
                    if safeToPressEnter && inTriangleRange {
                        if sinceInteract >= 2.8 {
                            // ALWAYS use △ (上車 / 勾門鎖 QTE) — ZERO □ window smash!
                            lx = 0; ly = 0; rx = 0; ry = 0
                            self.curriculumLastInteractAt = nowTick
                            self.lastAutoEnterCarTriangleTime = nowTick
                            self.curriculumLastTriangleAt = nowTick
                            self.curriculumDoorAnimUntil = nowTick + 4.2
                            self.curriculumInteractAttemptCount += 1
                            self.activeKeyExpirations["triangle"] = now.addingTimeInterval(0.28)
                            buttons |= UInt32(CB_BTN_TRIANGLE)
                            currentKeys.insert("triangle")
                            self.currentDecisionSource = "🔓 按 △ 嘗試上車/勾門鎖 (第 \(self.curriculumInteractAttemptCount) 次)"
                        }
                    }
                } else {
                    self.onFootNoCarAcc += dt
                    let lastSectorBlocked = isCarSectorBlacklisted(self.curriculumLastCarErrX + 0.5)
                    // G33: Check point-blank YOLO car dropout BEFORE Depth3D side-wall avoidance so the target
                    // van/pickup's own body NEVER tricks Depth3D into steering Jason away from the door!
                    if SellCarApproachPolicy.isPointBlankCarDropout(
                        now: nowTick,
                        lastCarSeenAt: self.curriculumLastCarSeenAt,
                        lastCarW: self.curriculumLastCarW,
                        isSectorBlacklisted: lastSectorBlocked
                    ) {
                        let sinceInteract = nowTick - self.curriculumLastInteractAt
                        if safeToPressEnter && sinceInteract >= 2.8 && SellCarApproachPolicy.shouldPressTriangleOnPointBlankDropout(
                            now: nowTick,
                            lastCarSeenAt: self.curriculumLastCarSeenAt,
                            lastCarW: self.curriculumLastCarW,
                            isSectorBlacklisted: lastSectorBlocked
                        ) {
                            lx = 0; ly = 0; rx = 0; ry = 0
                            self.curriculumLastInteractAt = nowTick
                            self.lastAutoEnterCarTriangleTime = nowTick
                            self.curriculumLastTriangleAt = nowTick
                            self.curriculumDoorAnimUntil = nowTick + 4.2
                            self.curriculumInteractAttemptCount += 1
                            self.activeKeyExpirations["triangle"] = now.addingTimeInterval(0.28)
                            buttons |= UInt32(CB_BTN_TRIANGLE)
                            currentKeys.insert("triangle")
                            self.currentDecisionSource = "🔓 近車盲區補按 △ 上車/勾門鎖 (第 \(self.curriculumInteractAttemptCount) 次)"
                            return
                        }
                        let errX = self.curriculumLastCarErrX
                        rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.6, min(0.6, errX * 1.2)) * 16000.0).rounded())
                        lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.45, min(0.45, errX * 0.9)) * 24000.0).rounded())
                        ly = abs(errX) > 0.25 ? -9000 : -15000
                        self.currentDecisionSource = String(format: "🚗 貼近目標車門續追（盲區記憶 w=%.0f%%）", self.curriculumLastCarW * 100.0)
                        return
                    }
                    let liveCVSearch = self.decoder.latestDirectCV()
                    let hasRoadSearch = (liveCVSearch.minimapRoadLeft + liveCVSearch.minimapRoadCenter + liveCVSearch.minimapRoadRight) >= 0.12
                    // Real-time 60Hz DepthAnythingV2 Wall-Avoidance while searching for roadside cars!
                    let wallAvoid = self.robDepthAvoider.stepCarSearch(
                        now: nowTick,
                        depthAvailable: self.lastANE.depthAvailable,
                        openL: openL, openC: openC, openR: openR,
                        frontCollisionRisk: self.lastANE.frontCollisionRisk,
                        minimapRoadSteerX: liveCVSearch.minimapRoadSteerX,
                        hasMinimapRoad: hasRoadSearch
                    )
                    if wallAvoid.isAvoidingWall {
                        lx = wallAvoid.lx
                        ly = wallAvoid.ly
                        rx = wallAvoid.rx
                        self.currentDecisionSource = wallAvoid.reasonZh
                        return
                    }
                    let closeUpHoodieWallClip = self.lastANE.characterDetected && openL < 0.32 && openR < 0.32
                    let needWallEscape = self.stuckLowDiffSeconds >= 1.8
                        || (openC < 0.25 && self.latestSwiftS0MotionEnergy < 0.010)
                        || closeUpHoodieWallClip
                    if needWallEscape {
                        // 3.0s Back-Out + 180° Corner/Wall Escape cycle (only when physically stuck!)
                        let escCycle = nowTick.truncatingRemainder(dividingBy: 3.0)
                        if escCycle < 1.5 {
                            ly = 32767
                            lx = 24000
                            rx = 26000
                        } else {
                            ly = -32767
                            lx = 0
                            rx = 18000
                        }
                    } else if (nowTick - self.curriculumLastCarSeenAt) < 1.8 && !lastSectorBlocked {
                        // Keep tracking remembered car direction gently across brief YOLO dropouts (never sprint past it!)
                        let errX = self.curriculumLastCarErrX
                        rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.6, min(0.6, errX * 1.2)) * 16000.0).rounded())
                        lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.45, min(0.45, errX * 0.9)) * 24000.0).rounded())
                        ly = abs(errX) > 0.25 ? -9000 : -16000
                    } else if !self.blacklistedCarSectors.isEmpty {
                        // Stay biased toward the main street (minimap road) while bypassing a blacklisted car sector!
                        let openDir: Double = (openR >= openL) ? 0.55 : -0.55
                        let steer = hasRoadSearch
                            ? max(-0.75, min(0.75, liveCVSearch.minimapRoadSteerX * 0.65 + openDir * 0.35))
                            : openDir
                        lx = Int16((steer * 28000.0).rounded())
                        ly = -28000
                        rx = Int16((steer * 12000.0).rounded())
                    } else if self.decoder.latestPixelBuffer() != nil {
                        // Use calibrated bottom-left Minimap Road to leave dead-ends/piers and walk toward main street traffic!
                        let liveCVWalk = liveCVSearch
                        let facingWaterOrDeadEnd = liveCVWalk.minimapRoadLeft < 0.08
                            && liveCVWalk.minimapRoadCenter < 0.08
                            && liveCVWalk.minimapRoadRight < 0.08
                        if facingWaterOrDeadEnd {
                            lx = 18000
                            ly = -16000
                            rx = 16500
                        } else {
                            let cycle = nowTick.truncatingRemainder(dividingBy: 4.5)
                            let flankSteer = max(-0.45, min(0.45, (openR - openL) * 0.95))
                            let roadWalkSteer = max(-0.65, min(0.65, liveCVWalk.minimapRoadSteerX * 0.50 + flankSteer * 0.50))
                            lx = Int16((roadWalkSteer * 29000.0).rounded())
                            ly = -29500
                            rx = (cycle >= 3.5) ? 7500 : Int16((roadWalkSteer * 9000.0).rounded())
                            self.currentDecisionSource = "🏃 沿馬路按 × 奔跑尋找路邊車"
                        }
                    } else {
                        // No vision frame decoded yet: stay neutral instead of blindly walking at LY=-0.85!
                        lx = 0; ly = 0; rx = 0
                    }
                }
            }

            // Dedicated Real-Time CV Collision-Free Driving Controller (used by L3a, L3b, L4, L4_60s):
            // - Always holds rx = 0, ry = 0 (rear chase-cam), never presses R1 or △
            // - Real-time YOLO ahead-vehicle avoidance blended with Depth Anything (openR - openL)
            // - Dynamic speed modulation (175 open / 135 moderate / 120 avoid / L2=160 brake) + 1.8s reverse-steer stuck recovery
            let driveCollisionFreeStep: (Bool) -> Void = { useGPS in
                rx = 0; ry = 0; buttons = 0
                currentKeys.remove("r1")
                currentKeys.remove("triangle")

                if self.latestSwiftS0MotionEnergy < 0.008 {
                    self.curriculumDriveStallAcc += dt
                } else {
                    self.curriculumDriveStallAcc = 0.0
                }
                if self.curriculumEngineStarted {
                    if self.latestSwiftS0MotionEnergy < 0.015 && (self.lastAppliedR2 > 40 || self.lastAppliedL2 > 40) {
                        self.curriculumTotalVehicleStallAcc += dt
                    } else if self.latestSwiftS0MotionEnergy >= 0.024 {
                        self.curriculumTotalVehicleStallAcc = 0.0
                    }
                    // Flipped / wrecked / wedged vehicle auto-recovery: try GTA rollover first (5.5..8.5s), then exit via △!
                    if self.curriculumTotalVehicleStallAcc >= 8.5 {
                        r2 = 0; l2 = 0; lx = 0; ly = 0; rx = 0; ry = 0
                        self.curriculumTotalVehicleStallAcc = 0.0
                        self.curriculumDriveStallAcc = 0.0
                        self.curriculumEngineStarted = false
                        self.lastDrivingLatched = false
                        self.curriculumLastSeatedAt = 0
                        self.lastAutoEnterCarTriangleTime = nowTick
                        self.curriculumDoorAnimUntil = nowTick + 2.8
                        self.activeKeyExpirations["triangle"] = now.addingTimeInterval(0.28)
                        buttons |= UInt32(CB_BTN_TRIANGLE)
                        currentKeys.insert("triangle")
                        self.appendTimeline(source: "🚨 翻車脫離", detail: "車輛翻覆／完全卡死 >8.5s → 自動按 △ 下車改找其他車輛")
                        return
                    } else if self.curriculumTotalVehicleStallAcc >= 5.5 {
                        r2 = 0; l2 = 0; lx = 32767; ly = 0; rx = 0; ry = 0; buttons = 0
                        return
                    }
                } else {
                    self.curriculumTotalVehicleStallAcc = 0.0
                }

                // Latch engine started immediately on ANY forward progress or confirmed driving/reversing motion
                if !self.curriculumEngineStarted {
                    if self.curriculumProgressAcc >= 0.15 {
                        self.curriculumEngineStarted = true
                    } else if (self.lastAppliedR2 > 40 || self.lastAppliedL2 > 40) && self.latestSwiftS0MotionEnergy >= 0.015 {
                        self.curriculumEngineMoveAcc += dt
                        if self.curriculumEngineMoveAcc >= 0.25 {
                            self.curriculumEngineStarted = true
                        }
                    } else {
                        self.curriculumEngineMoveAcc = max(0.0, self.curriculumEngineMoveAcc - dt * 0.5)
                    }
                }

                // Pre-Ignition Hotwire Mode: ONLY while !curriculumEngineStarted && stalled >= 1.0s!
                // Uses proven rightLockpickController (slow 360° scan -> 4x slowdown on red glow -> dead-still hold)
                // with r2=0, l2=0, lx=0, ly=0, followed by a 1.5s ignition-test throttle probe.
                if !self.curriculumEngineStarted && self.curriculumDriveStallAcc >= 1.0 {
                    let hotwireCycle = (nowTick - self.curriculumRunStartTime).truncatingRemainder(dividingBy: 7.0)
                    if hotwireCycle < 5.5 {
                        r2 = 0; l2 = 0; lx = 0; ly = 0; buttons = 0
                        let redGlow = self.decoder.latestDirectCV().redGlowRatio
                        let out = self.rightLockpickController.step(redGlow: redGlow)
                        rx = out.x
                        ry = out.y
                        self.rightRotateAngle = self.rightLockpickController.angle
                    } else {
                        // 1.5s ignition-test throttle probe (rx=0, ry=0) to confirm engine started
                        rx = 0; ry = 0; r2 = 200; l2 = 0; lx = 0; buttons = 0
                    }
                    return
                }

                // Post-Ignition Chase-Cam Lock: ALWAYS keep rx = 0, ry = 0!
                rx = 0; ry = 0

                // Real-time YOLO ahead-vehicle & wide-trailer detection (exclude ego car at bottom-center, y2 < 0.72)
                let aheadVehicles = detectedObjs.filter { obj in
                    guard obj.isVehicle else { return false }
                    let cx = obj.x + obj.w * 0.5
                    let y2 = obj.y + obj.h
                    return y2 < 0.72 && obj.w >= 0.08 && obj.w <= 0.72 && cx >= 0.18 && cx <= 0.82
                }
                let closestAhead = aheadVehicles.max(by: { ($0.w * $0.h) < ($1.w * $1.h) })

                let depthSteer = max(-0.82, min(0.82, (openR - openL) * 1.65))
                let liveCVDrive = self.decoder.latestDirectCV()
                let roadSteer = liveCVDrive.minimapRoadSteerX
                let blendedRoadSteer = max(-0.82, min(0.82, depthSteer * 0.55 + roadSteer * 0.45))
                let baseSteer: Double = (useGPS && self.minimapHasDestination)
                    ? max(-0.78, min(0.78, self.minimapDestBearingDeg / 75.0 * 0.70 + blendedRoadSteer * 0.30))
                    : blendedRoadSteer
                // Harbor / Water / Off-Road Dead-End Veto: if minimap shows ZERO road ahead (<8% on L/C/R), reverse-turn back to land!
                let minimapFacingWaterOrDeadEnd = self.curriculumEngineStarted
                    && liveCVDrive.minimapRoadLeft < 0.08
                    && liveCVDrive.minimapRoadCenter < 0.08
                    && liveCVDrive.minimapRoadRight < 0.08
                    && !self.minimapHasDestination
                let hardBlock = (openC < 0.16 && openL < 0.30 && openR < 0.30) || minimapFacingWaterOrDeadEnd
                let stalledNow = (nowTick - self.curriculumRunStartTime) >= 1.0 && self.curriculumDriveStallAcc >= 1.2

                // 1. Stuck / Curb 4.0s K-Turn Escape (2.2s full-lock reverse -> 1.8s committed opposite forward turn, rx=0, ry=0)
                if stalledNow || hardBlock {
                    let recoverCycle = (nowTick - self.curriculumRunStartTime).truncatingRemainder(dividingBy: 4.0)
                    if recoverCycle < 2.2 || hardBlock {
                        r2 = 0; l2 = 225
                        lx = (openR >= openL) ? -32000 : 32000
                    } else {
                        r2 = 185; l2 = 0
                        lx = (openR >= openL) ? 22000 : -22000
                    }
                    rx = 0; ry = 0
                    return
                }

                // 2. Real-Time YOLO Ahead-Vehicle & Wide-Trailer Avoidance
                if let ahead = closestAhead {
                    let acx = ahead.x + ahead.w * 0.5
                    let ay2 = ahead.y + ahead.h
                    if ahead.w >= 0.16 || ay2 >= 0.62 {
                        let avoidBias: Double
                        if ahead.w >= 0.20 {
                            avoidBias = (acx >= 0.5) ? -0.78 : 0.78
                        } else {
                            avoidBias = (acx < 0.5) ? 0.65 : -0.65
                        }
                        let blendedSteer = max(-0.85, min(0.85, avoidBias * 0.72 + depthSteer * 0.28))
                        lx = Int16((blendedSteer * 32000.0).rounded())
                        let blockingCenterLane = (acx >= 0.34 && acx <= 0.66 && ahead.w >= 0.28)
                        if blockingCenterLane || openC < 0.20 {
                            r2 = 0; l2 = 160
                        } else {
                            r2 = 155; l2 = 0
                        }
                        return
                    }
                }

                // 3. Dynamic Speed Modulation (smooth collision-free city cruise)
                lx = Int16((baseSteer * 32000.0).rounded())
                if openC < 0.20 {
                    r2 = 0; l2 = 160
                } else if openC >= 0.55 {
                    r2 = 148; l2 = 0
                } else if openC >= 0.35 {
                    r2 = 122; l2 = 0
                } else {
                    r2 = 100; l2 = 0
                }
            }

            // Track seated-in-unhotwired-car fallback ONLY when we recently interacted with a car or already confirmed driving!
            // Never trigger driving throttle from dark-night on-foot characterDetected dropouts!
            if !lastANE.characterDetected && latestSwiftS0MotionEnergy < 0.006 {
                curriculumNoCharStaticAcc += dt
            } else {
                curriculumNoCharStaticAcc = 0.0
            }
            let recentCarEntryEvidence = vehicleEval.confirmedDriving
                || lastDrivingLatched
                || (curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 8.0)
            let seatedHotwireFallback = !lastANE.characterDetected
                && curriculumNoCharStaticAcc >= 1.2
                && recentCarEntryEvidence
                && (nowTick - curriculumLastInteractAt) < 12.0

            // Track continuous on-foot protagonist detection: once curriculumEngineStarted == true,
            // keep driving latch across dark-night confirmedDriving dropouts unless characterDetected >= 2.0s!
            if lastANE.characterDetected {
                curriculumOnFootConfirmAcc += dt
                if curriculumOnFootConfirmAcc >= 2.0 {
                    curriculumEngineStarted = false
                }
            } else {
                curriculumOnFootConfirmAcc = 0.0
            }
            let engineRunningDrivingLatch = curriculumEngineStarted && curriculumOnFootConfirmAcc < 2.0

            // 1. Progressive Atomic Action-Space Masking & Fine-Grained Closed-Loop Policies (L0a -> L5)
            // ALWAYS yield stick control when Watchdog unstuck or QTE reflex is actively rescuing the character!
            if !isWatchdogUnstuckActive && !isQTEActive {
                switch lvl {
                case .l0aWalk5Steps:
                    // L0a: ONLY Left Stick straight forward! Zero R-stick, triggers, buttons.
                    rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
                    currentKeys.removeAll()
                    lx = 0; ly = -32767
                case .l0bWalk10Steps:
                    // L0b: ONLY Left Stick forward + subtle flank avoidance!
                    rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
                    currentKeys.removeAll()
                    if genuineOnFootBlock {
                        let steerDir: Double = (openR >= openL) ? 0.80 : -0.80
                        lx = Int16((steerDir * 32000.0).rounded())
                        ly = -22000
                    } else {
                        let flankBias = max(-0.22, min(0.22, (openR - openL) * 0.45))
                        lx = Int16((flankBias * 32000.0).rounded())
                        ly = -32767
                    }
                case .l1aPanFindCar:
                    // L1a: ONLY Right Stick horizontal scan (NO walking!) until a car is centered in view!
                    lx = 0; ly = 0; r2 = 0; l2 = 0; buttons = 0
                    currentKeys.removeAll()
                    if let car = findTargetObject(true) {
                        let errX = (car.x + car.w * 0.5) - 0.5
                        rx = Int16((max(-0.7, min(0.7, errX * 1.6)) * 22000.0).rounded())
                        ry = 0
                    } else {
                        rx = 12500; ry = 0 // Gentle smooth horizontal pan
                    }
                case .l1bApproachCar:
                    // L1b: L + R visual servoing to walk right up to an unblocked car and STOP (no △ press!)
                    r2 = 0; l2 = 0; buttons = 0
                    currentKeys.removeAll()
                    // After abandoning a wedged/flipped vehicle, walk cleanly away toward open space + minimap road for 12s before boarding again!
                if nowTick < self.wedgedVehicleExitUntil {
                    let liveCVExit = self.decoder.latestDirectCV()
                    let facingWaterOrDeadEnd = liveCVExit.minimapRoadLeft < 0.08
                        && liveCVExit.minimapRoadCenter < 0.08
                        && liveCVExit.minimapRoadRight < 0.08
                    if facingWaterOrDeadEnd || openC < 0.48 {
                        let turnDir: Double = (openR >= openL) ? 1.0 : -1.0
                        lx = Int16((turnDir * 30000.0).rounded())
                        ly = openC < 0.36 ? 18000 : -14000
                        rx = Int16((turnDir * 24000.0).rounded())
                        ry = 0
                    } else {
                        let depthFlank = max(-0.55, min(0.55, (openR - openL) * 0.95))
                        let steer = max(-0.75, min(0.75, liveCVExit.minimapRoadSteerX * 0.55 + depthFlank * 0.45))
                        lx = Int16((steer * 30000.0).rounded())
                        ly = -31000
                        rx = Int16((steer * 14000.0).rounded())
                        ry = 0
                        if Int(nowTick * 4.0) % 2 == 0 {
                            buttons |= UInt32(CB_BTN_CROSS)
                            currentKeys.insert("cross")
                        }
                    }
                    return
                }

                // PRIORITY 1.5 (rob_store autonomous earning):
                // When near/inside target store (<=45m) or VLM sees doorway/interior, execute VLM-guided store entry & robbery!
                // When 45..280m from marked robbery store, sprint DIRECTLY along top-compass gpsWaypointX (skip random car detours!)
                let robDistM = filteredRobDistM ?? 9999.0
                let robWpX = self.lastANE.gpsWaypointX
                let robAtStoreNow = (self.v2GoalMode == "rob_store")
                    && !self.cashGoalReached
                    && (robDistM <= 26.0 || (robDistM <= 45.0 && (self.vlmRobberyLocation == "inside_store" || self.vlmRobberyLocation == "doorway")))
                if robAtStoreNow {
                    // Kick off async Qwen2.5-VL-3B tactical robbery step every 2.1s
                    if !self.isPollingVLMRobbery && (nowTick - self.vlmRobberyUpdatedAt) >= 2.1 {
                        self.triggerVLMRobberyStepAsync()
                    }
                    let act = self.vlmRobberyAction
                    let sx = max(-1.0, min(1.0, self.vlmRobberySteerX))
                    let ocrAll = self.lastANE.allOCRTexts.joined(separator: " ")
                    let hasLootPromptOCR = ocrAll.contains("拿取") || ocrAll.contains("搜刮") || ocrAll.contains("打開")
                        || ocrAll.contains("收銀") || ocrAll.contains("搶劫") || ocrAll.contains("出售")
                        || ocrAll.contains("砸") || ocrAll.contains("偷")
                    if hasLootPromptOCR || act == "loot_prompt" {
                        lx = Int16((sx * 14000.0).rounded())
                        ly = -12000
                        rx = Int16((sx * 12000.0).rounded())
                        r2 = 0; l2 = 0
                        let btn = self.vlmRobberyButton != "none" ? self.vlmRobberyButton : (self.lastANE.promptSuggestedButton != "none" ? self.lastANE.promptSuggestedButton.lowercased() : "triangle")
                        if (self.padTickCounter % 10) < 5 {
                            switch btn {
                            case "square": buttons |= UInt32(CB_BTN_SQUARE); currentKeys.insert("square")
                            case "cross": buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross")
                            case "r1": buttons |= UInt32(CB_BTN_R1); currentKeys.insert("r1")
                            case "circle": buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                            default: buttons |= UInt32(CB_BTN_TRIANGLE); currentKeys.insert("triangle")
                            }
                        }
                        self.currentDecisionSource = "💰 搶劫搜刮：\(self.vlmRobberyReasonZh.isEmpty ? "執行互動拿取現金(\(btn))" : self.vlmRobberyReasonZh)"
                        return
                    } else if act == "intimidate_clerk" {
                        // Aim gun (L2=235) at clerk behind counter to force register cash handover!
                        if (nowTick - self.lastRobberyWeaponDrawAt) > 6.0 {
                            self.lastRobberyWeaponDrawAt = nowTick
                            buttons |= UInt32(CB_BTN_L1); currentKeys.insert("l1")
                        }
                        lx = Int16((sx * 12000.0).rounded())
                        ly = -8000
                        rx = Int16((sx * 16000.0).rounded())
                        ry = 0
                        l2 = 235; r2 = 0
                        currentKeys.insert("l2")
                        self.currentDecisionSource = "🔫 威嚇店員(L2瞄準)：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "smash_case" {
                        lx = Int16((sx * 16000.0).rounded())
                        ly = -16000
                        rx = Int16((sx * 14000.0).rounded())
                        r2 = 0; l2 = 0
                        if (self.padTickCounter % 14) < 5 {
                            buttons |= UInt32(CB_BTN_CIRCLE); currentKeys.insert("circle")
                        }
                        self.currentDecisionSource = "💎 砸窗搶奪(○/□)：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "escape_out" {
                        lx = Int16((sx * 26000.0).rounded())
                        ly = -31000
                        rx = Int16((sx * 16000.0).rounded())
                        r2 = 0; l2 = 0
                        if (self.padTickCounter % 12) < 9 { buttons |= UInt32(CB_BTN_CROSS); currentKeys.insert("cross") }
                        self.currentDecisionSource = "🏃 撤離商店：\(self.vlmRobberyReasonZh)"
                        return
                    } else if act == "walk_door" || act == "approach_counter" {
                        if self.lastANE.depthAvailable && (self.lastANE.frontCollisionRisk || openC < 0.40) {
                            let avoid = self.robDepthAvoider.step(
                                now: nowTick,
                                depthAvailable: true,
                                openL: openL, openC: openC, openR: openR,
                                frontCollisionRisk: self.lastANE.frontCollisionRisk,
                                wpX: robWpX, distM: robDistM
                            )
                            lx = avoid.lx; ly = avoid.ly; rx = avoid.rx
                            r2 = 0; l2 = 0
                            self.currentDecisionSource = avoid.reasonZh
                            return
                        }
                        let depthFlank = max(-0.55, min(0.55, (openR - openL) * 1.10))
                        let steer = max(-0.85, min(0.85, sx * 0.65 + depthFlank * 0.35))
                        lx = Int16((steer * 24000.0).rounded())
                        ly = -22000
                        rx = Int16((steer * 16500.0).rounded())
                        r2 = 0; l2 = 0
                        self.currentDecisionSource = "🚪 進店逼近目標：\(self.vlmRobberyReasonZh)"
                        return
                    } else {
                        // turn_scan or waiting for first VLM step: align toward compass waypoint if outside
                        if let wpX = robWpX {
                            let err = max(-1.0, min(1.0, (wpX - 0.50) * 2.4))
                            lx = Int16((err * 24000.0).rounded())
                            ly = -24000
                            rx = Int16((err * 16000.0).rounded())
                        } else {
                            lx = 0; ly = -12000; rx = Int16((sx == 0 ? 16000 : sx * 18000).rounded())
                        }
                        r2 = 0; l2 = 0
                        self.currentDecisionSource = "👁️ VLM 搜尋入口/收銀機：\(self.vlmRobberyReasonZh)"
                        return
                    }
                } else if self.v2GoalMode == "rob_store" && !self.cashGoalReached && (robDistM < 900.0 || robDistM >= 9998.0) {
                    // Track 4.5s distance progress for Bug2 detour (auto-flips escape side if stuck twice!)
                    let bug2 = self.robBug2Tracker.update(now: nowTick, distM: robDistM, openL: openL, openR: openR, stallWindowSec: 4.5, detourDurationSec: 6.5)
                    let liveCVB = self.decoder.latestDirectCV()
                    let hasRoad = (liveCVB.minimapRoadLeft + liveCVB.minimapRoadCenter + liveCVB.minimapRoadRight) >= 0.12
                    if bug2.inDetour {
                        let rem = bug2.remainingSec
                        if rem > 5.2 {
                            lx = Int16((bug2.dir * 26500.0).rounded())
                            ly = -4500
                            rx = Int16((bug2.dir * 25500.0).rounded())
                            self.currentDecisionSource = String(format: "🚪 Bug2 繞障轉向中（剩 %.1fs・目標 %.0fm）", rem, robDistM)
                            return
                        } else if self.lastANE.depthAvailable && (self.lastANE.frontCollisionRisk || openC < 0.44) {
                            let avoid = self.robDepthAvoider.step(
                                now: nowTick,
                                depthAvailable: true,
                                openL: openL, openC: openC, openR: openR,
                                frontCollisionRisk: self.lastANE.frontCollisionRisk,
                                wpX: nil, distM: robDistM,
                                minimapRoadSteerX: liveCVB.minimapRoadSteerX,
                                hasMinimapRoad: hasRoad
                            )
                            lx = avoid.lx; ly = avoid.ly; rx = avoid.rx
                            self.currentDecisionSource = avoid.reasonZh
                            return
                        } else {
                            let depthFlank = max(-0.75, min(0.75, (openR - openL) * 1.30))
                            let roadHint = hasRoad ? liveCVB.minimapRoadSteerX * 0.35 : 0.0
                            let s = max(-0.85, min(0.85, depthFlank * 0.72 + roadHint))
                            lx = Int16((s * 28500.0).rounded())
                            ly = -28000
                            rx = Int16((s * 19500.0).rounded())
                            self.currentDecisionSource = String(format: "🚪 Bug2 繞牆尋路中（剩 %.1fs・目標 %.0fm）", rem, robDistM)
                            return
                        }
                    }
                    // Real-time 60Hz DepthAnythingV2 Wall-Avoidance + Top-Compass Store Sprint!
                    let nav = self.robDepthAvoider.step(
                        now: nowTick,
                        depthAvailable: self.lastANE.depthAvailable,
                        openL: openL, openC: openC, openR: openR,
                        frontCollisionRisk: self.lastANE.frontCollisionRisk,
                        wpX: robWpX, distM: robDistM,
                        minimapRoadSteerX: liveCVB.minimapRoadSteerX,
                        hasMinimapRoad: hasRoad
                    )
                    lx = nav.lx
                    ly = nav.ly
                    rx = nav.rx
                    self.currentDecisionSource = nav.reasonZh
                    return
                }

                if let car = findReachableCar() {
                        if checkCarApproachBlocked(car) {
                            let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                            lx = Int16((openDir * 32000.0).rounded())
                            ly = -32767
                            rx = Int16((openDir * 16000.0).rounded())
                        } else if self.v2GoalMode == "sell_car" && !self.cashGoalReached && car.w >= 0.14 && car.w <= 0.22 && car.y2 >= 0.52 {
                            let scanDec = self.sellCarR1Scanner.step(
                                now: nowTick,
                                carCx: car.x + car.w * 0.5,
                                carW: car.w,
                                ocrLines: self.lastANE.allOCRTexts,
                                walletCashUSD: self.cashCurrentUSD
                            )
                            switch scanDec {
                            case .holdR1Scan(let slx, let sly, let srx, _, _, let reason):
                                lx = slx; ly = sly; rx = srx; ry = 0; r2 = 0; l2 = 0
                                buttons |= UInt32(CB_BTN_R1)
                                currentKeys.insert("r1")
                                self.currentDecisionSource = reason
                                return
                            case .skipLowValueCar(let val, let reason):
                                let blockedCx = car.x + car.w * 0.5
                                self.blacklistedCarSectors.append((cx: blockedCx, expiresAt: nowTick + 22.0))
                                self.currentDecisionSource = reason
                                self.appendTimeline(source: "💸 跳過低價車", detail: "R1 掃描車價 $\(val) (< $1,000)，封鎖扇區 22s 改找高價車")
                                let openDir: Double = (openR >= openL) ? 0.72 : -0.72
                                lx = Int16((openDir * 30000.0).rounded())
                                ly = -30500
                                rx = Int16((openDir * 18000.0).rounded())
                                buttons |= UInt32(CB_BTN_CROSS)
                                currentKeys.insert("cross")
                                return
                            case .approveSteal(_, let reason):
                                self.currentDecisionSource = reason
                                let errX = (car.x + car.w * 0.5) - 0.5
                                curriculumLastCarSeenAt = nowTick
                                curriculumLastCarErrX = errX
                                rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.85, min(0.85, errX * 1.5)) * 18000.0).rounded())
                                lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.55, min(0.55, errX * 1.0)) * 28000.0).rounded())
                                let turnLy: Int16 = abs(errX) > 0.32 ? -6000 : (abs(errX) > 0.18 ? -16000 : -26000)
                                let distLy: Int16 = car.w >= 0.22 ? -9500 : (car.w >= 0.14 ? -17000 : -26000)
                                ly = max(turnLy, distLy)
                            }
                        } else {
                            let errX = (car.x + car.w * 0.5) - 0.5
                            curriculumLastCarSeenAt = nowTick
                            curriculumLastCarErrX = errX
                            // Proportional Visual-Servoing Speed Modulation (Turn-First + Smooth Deceleration + Deadzoned Camera)
                            rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.85, min(0.85, errX * 1.5)) * 18000.0).rounded())
                            lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.55, min(0.55, errX * 1.0)) * 28000.0).rounded())
                            let turnLy: Int16 = abs(errX) > 0.32 ? -6000 : (abs(errX) > 0.18 ? -16000 : -26000)
                            let distLy: Int16 = car.w >= 0.22 ? -9500 : (car.w >= 0.14 ? -17000 : -26000)
                            ly = max(turnLy, distLy)
                        }
                    } else if (nowTick - curriculumLastCarSeenAt) < 1.8 && !isCarSectorBlacklisted(curriculumLastCarErrX + 0.5) {
                        let errX = curriculumLastCarErrX
                        rx = abs(errX) < 0.05 ? 0 : Int16((max(-0.6, min(0.6, errX * 1.2)) * 16000.0).rounded())
                        lx = abs(errX) < 0.05 ? 0 : Int16((max(-0.45, min(0.45, errX * 0.9)) * 24000.0).rounded())
                        ly = abs(errX) > 0.25 ? -9000 : -16000
                    } else if !blacklistedCarSectors.isEmpty {
                        let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                        lx = Int16((openDir * 32000.0).rounded())
                        ly = -32767
                        rx = Int16((openDir * 16000.0).rounded())
                    } else {
                        let liveCVSearch2 = self.decoder.latestDirectCV()
                        let hasRoadSearch2 = (liveCVSearch2.minimapRoadLeft + liveCVSearch2.minimapRoadCenter + liveCVSearch2.minimapRoadRight) >= 0.12
                        let wallAvoid2 = self.robDepthAvoider.stepCarSearch(
                            now: nowTick,
                            depthAvailable: self.lastANE.depthAvailable,
                            openL: openL, openC: openC, openR: openR,
                            frontCollisionRisk: self.lastANE.frontCollisionRisk,
                            minimapRoadSteerX: liveCVSearch2.minimapRoadSteerX,
                            hasMinimapRoad: hasRoadSearch2
                        )
                        if wallAvoid2.isAvoidingWall {
                            lx = wallAvoid2.lx
                            ly = wallAvoid2.ly
                            rx = wallAvoid2.rx
                            self.currentDecisionSource = wallAvoid2.reasonZh
                        } else {
                            let cycle = nowTick.truncatingRemainder(dividingBy: 4.0)
                            let flankSteer = max(-0.45, min(0.45, (openR - openL) * 0.95))
                            lx = Int16((flankSteer * 32000.0).rounded())
                            ly = -32767
                            rx = (cycle >= 3.0) ? 11000 : 0
                        }
                    }
                case .l2aEnterCarSeat:
                    // L2a: L + R + △ to enter a car and sit in driver seat!
                    if vehicleEval.confirmedDriving { curriculumLastSeatedAt = nowTick }
                    let l2aSeatedOrLatched = vehicleEval.confirmedDriving
                        || (!lastANE.characterDetected && curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 2.0)
                    if !l2aSeatedOrLatched {
                        driveEnterCarStep()
                    } else {
                        // Once seated (or brief entering-animation latch), hold still and ZERO △ so we never jump back out!
                        lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
                        currentKeys.removeAll()
                    }
                case .l2bStayInCar3s:
                    // L2b: Strictly zero buttons (prove we stay seated for 3s without accidental △ exit!)
                    lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
                    currentKeys.removeAll()
                case .l3aDriveForward3s:
                    // L3a: Smooth forward driving inside car (if on foot, enter car first).
                    currentKeys.remove("r1")
                    currentKeys.remove("triangle")
                    if vehicleEval.confirmedDriving { curriculumLastSeatedAt = nowTick }
                    let inCarOrHotwiring = vehicleEval.confirmedDriving || engineRunningDrivingLatch || seatedHotwireFallback || (!lastANE.characterDetected && curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 6.5)
                    if !inCarOrHotwiring {
                        curriculumDriveStallAcc = 0.0
                        driveEnterCarStep()
                    } else {
                        driveCollisionFreeStep(false)
                    }
                case .l3bSmoothDrive5s, .l4FollowGPS8s, .l4Drive60s:
                    // L3b / L4 / L4_60s: Real-time CV collision-free driving (enter car if on foot, block R1 & accidental △)
                    currentKeys.remove("r1")
                    currentKeys.remove("triangle")
                    if lvl == .l4FollowGPS8s && !minimapHasDestination && (nowTick - curriculumRunStartTime) >= 1.2 && (nowTick - lastAutoWaypointTriggerTime) >= 20.0 {
                        triggerAutoSetWaypoint(reason: "L4 關卡：自動設定 GPS 導航線")
                    }
                    if vehicleEval.confirmedDriving { curriculumLastSeatedAt = nowTick }
                    let inCarOrHotwiring = vehicleEval.confirmedDriving || engineRunningDrivingLatch || seatedHotwireFallback || (!lastANE.characterDetected && curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 6.5)
                    if !inCarOrHotwiring {
                        curriculumDriveStallAcc = 0.0
                        driveEnterCarStep()
                    } else {
                        driveCollisionFreeStep(lvl == .l4FollowGPS8s)
                    }
                case .l5OnFootMobility:
                    // Police Escape Vehicle Priority: even in L5, if wanted on foot and a reachable car is visible, hijack it to outrun cops!
                    if (hudWantedStars >= 1 || hudPerception.starState == .solidWhite) && findReachableCar() != nil && nowTick >= wedgedVehicleExitUntil {
                        driveEnterCarStep()
                        break
                    }
                    // L5: On-foot RUN/SPRINT (Cross ✕, NEVER L3 crouch!) + Depth3D obstacle avoidance
                    r2 = 0; l2 = 0
                    currentKeys.remove("r2"); currentKeys.remove("l2")
                    let steer = max(-0.78, min(0.78, (openR - openL) * 1.30))
                    lx = Int16((steer * 32000.0).rounded())
                    ly = -32767
                    rx = Int16((steer * 20000.0).rounded())
                    if (padTickCounter % 16) < 12 {
                        buttons |= UInt32(CB_BTN_CROSS)
                        currentKeys.insert("cross")
                    }
                }
            } else if isWatchdogUnstuckActive
                && (lvl == .l3aDriveForward3s || lvl == .l3bSmoothDrive5s || lvl == .l4FollowGPS8s || lvl == .l4Drive60s)
                && (vehicleEval.confirmedDriving || engineRunningDrivingLatch || seatedHotwireFallback) {
                if !curriculumEngineStarted {
                    // Suppress Watchdog L2=255 interrupt during pre-ignition hotwire so rightLockpickController finishes cleanly!
                    driveCollisionFreeStep(lvl == .l4FollowGPS8s)
                } else {
                    // Clean full-lock reverse K-turn (ZERO burnout: r2=0, l2=235, full steering, rx=0, ry=0)
                    r2 = 0; l2 = 235
                    lx = (openR >= openL) ? -32000 : 32000
                    ly = 0; rx = 0; ry = 0; buttons = 0
                    currentKeys.removeAll()
                    currentKeys.insert("l2")
                }
            } else if isWatchdogUnstuckActive && (lvl == .l2bStayInCar3s || (lvl == .l2aEnterCarSeat && vehicleEval.confirmedDriving)) {
                // L2b / seated L2a is intentionally stationary inside the car; never let watchdog reverse or eject.
                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0
                currentKeys.removeAll()
            } else if isWatchdogUnstuckActive && lvl == .l5OnFootMobility {
                r2 = 0; l2 = 0
                if (nowTick - curriculumLastInteractAt) >= 1.5 {
                    curriculumLastInteractAt = nowTick
                    activeKeyExpirations["square"] = now.addingTimeInterval(0.18)
                    buttons |= UInt32(CB_BTN_SQUARE)
                    currentKeys.insert("square")
                }
            }
            if lvl == .l3aDriveForward3s || lvl == .l3bSmoothDrive5s || lvl == .l4FollowGPS8s || lvl == .l4Drive60s {
                // Strip L1 always; strip R1 whenever driving (ZERO drive-by!) or outside sell_car on-foot R1 scanning!
                let allowSellCarOnFootR1 = (v2GoalMode == "sell_car" && !vehicleEval.confirmedDriving && !lastDrivingLatched)
                buttons &= ~UInt32(CB_BTN_L1)
                currentKeys.remove("l1")
                activeKeyExpirations.removeValue(forKey: "l1")
                if !allowSellCarOnFootR1 {
                    buttons &= ~UInt32(CB_BTN_R1)
                    currentKeys.remove("r1")
                    activeKeyExpirations.removeValue(forKey: "r1")
                }
                if curriculumEngineStarted && !robShouldExitCarNow {
                    // Never accidentally eject mid-drive once engine is running (except intentional rob_store arrival exit)!
                    buttons &= ~UInt32(CB_BTN_TRIANGLE)
                    currentKeys.remove("triangle")
                    activeKeyExpirations.removeValue(forKey: "triangle")
                }
            }
            // Final Post-Curriculum On-Foot Trigger Safety Invariant: ZERO R2/L2/L1 leaks while on foot (preserve R1 only for sell_car scan!)
            // PLUS Default-Run & Anti-Crouch Policy:
            //   On foot, ALWAYS RUN (Cross ✕) when moving forward, and NEVER toggle crouch (L3 / ○)
            //   unless stealth/hiding is genuinely needed (robbery stealth, hiding from police grey_flash, cover_heal)!
            let robInsideAllowActions = (v2GoalMode == "rob_store")
                && !cashGoalReached
                && ((lastANE.gpsDistanceMeters ?? 9999.0) <= 26.0 || ((lastANE.gpsDistanceMeters ?? 9999.0) <= 45.0 && (vlmRobberyLocation == "inside_store" || vlmRobberyLocation == "doorway")))
            if v2GoalMode == "sell_car" && !vehicleEval.confirmedDriving && hudWantedStars == 0 && !swimOut.isSwimming && !isQTEActive {
                // Unconditional 0★ sell_car anti-vault guard (even during 1-frame activeBranch == .driving blips beside parked SUVs!)
                buttons &= ~UInt32(CB_BTN_SQUARE)
                currentKeys.remove("square")
                activeKeyExpirations.removeValue(forKey: "square")
            }
            if !vehicleEval.confirmedDriving && !lastDrivingLatched && activeBranch != .driving && activeBranch != .wantedEvasion && activeBranch != .combat && !robInsideAllowActions {
                r2 = 0; l2 = 0
                buttons &= ~UInt32(CB_BTN_L1)
                currentKeys.remove("r2"); currentKeys.remove("l2"); currentKeys.remove("l1")
                if v2GoalMode != "sell_car" && v2GoalMode != "city_cruise" {
                    buttons &= ~UInt32(CB_BTN_R1)
                    currentKeys.remove("r1")
                }
                if v2GoalMode == "sell_car" && hudWantedStars == 0 && !swimOut.isSwimming && !isQTEActive {
                    // Final ironclad guard: NEVER climb/vault onto car roofs or over fences at 0★ in sell_car!
                    buttons &= ~UInt32(CB_BTN_SQUARE)
                    currentKeys.remove("square")
                    activeKeyExpirations.removeValue(forKey: "square")
                }
                let allowCrouchStealthNow = (activeAtomicIntent == .hideFlashStars)
                    || (activeAtomicIntent == .coverHeal)
                    || (activeAtomicIntent == .disableCCTVAlarm)
                    || (activeLayerADomain == .d4RobberyFence && activeAtomicIntent == .enterBuilding)
                    || (hudPerception.starState == .greyFlash)
                let inMenuOrMapOrQTE = isQTEActive || isSettingMapWaypoint || liveHasMapMenuOCR || activeBranch == .menuOCR || activeAtomicIntent == .abortMenuEscape
                if !allowCrouchStealthNow && !inMenuOrMapOrQTE {
                    // Block accidental L3 or ○ crouch toggles during normal exploration / approaching cars!
                    buttons &= ~(UInt32(CB_BTN_L3) | UInt32(CB_BTN_CIRCLE))
                    currentKeys.remove("l3"); currentKeys.remove("circle")
                    // Default RUN (pulsed Cross ✕) whenever moving briskly forward on foot (and not interacting with a car door)!
                    let nearDoorNow = (nowTick < curriculumDoorAnimUntil) || (nowTick - curriculumLastTriangleAt) < 2.0
                    if ly <= -18000 && !nearDoorNow && !currentKeys.contains("triangle") && !currentKeys.contains("square") {
                        if (padTickCounter % 18) < 13 {
                            buttons |= UInt32(CB_BTN_CROSS)
                            currentKeys.insert("cross")
                        }
                    }
                }
            }
            if lastAppliedR2 != Int(r2) { lastAppliedR2 = Int(r2) }
            if lastAppliedL2 != Int(l2) { lastAppliedL2 = Int(l2) }

            // 2. Real-Time Candidate Completion Evaluator (Stage 1 -> hands off MP4 to Stage 2 VLM Visual Judge!)
            if !curriculumCompleted && curriculumRunStartTime > 0 {
                let elapsed = max(0.0, nowTick - curriculumRunStartTime)
                var pct = curriculumProgressPct
                var passed = false

                switch lvl {
                case .l0aWalk5Steps:
                    let pushingWalk = (abs(Int(lx)) > 8000 || abs(Int(ly)) > 8000)
                    if pushingWalk && latestSwiftS0MotionEnergy > 0.004 && stuckLowDiffSeconds < 1.2 {
                        curriculumProgressAcc += dt * 2.5
                    }
                    pct = min(100, Int((curriculumProgressAcc / 5.0 * 100.0).rounded()))
                    passed = elapsed >= 2.0 && curriculumProgressAcc >= 5.0
                case .l0bWalk10Steps:
                    let pushingWalk = (abs(Int(lx)) > 8000 || abs(Int(ly)) > 8000)
                    if pushingWalk && latestSwiftS0MotionEnergy > 0.004 && stuckLowDiffSeconds < 1.2 {
                        curriculumProgressAcc += dt * 2.5
                    }
                    pct = min(100, Int((curriculumProgressAcc / 10.0 * 100.0).rounded()))
                    passed = elapsed >= 3.5 && curriculumProgressAcc >= 10.0
                case .l1aPanFindCar:
                    if let car = findTargetObject(true) {
                        let cx = car.x + car.w * 0.5
                        if cx >= 0.25 && cx <= 0.75 {
                            curriculumProgressAcc += dt
                        }
                    }
                    pct = min(100, Int((curriculumProgressAcc / 1.2 * 100.0).rounded()))
                    passed = elapsed >= 1.5 && curriculumProgressAcc >= 1.2
                case .l1bApproachCar:
                    if let car = findTargetObject(true), car.confidence >= 0.55 {
                        let cx = car.x + car.w * 0.5
                        let centered = (cx >= 0.20 && cx <= 0.80)
                        let closeness = max(car.w / 0.24, car.h / 0.22)
                        pct = min(100, Int((min(1.0, closeness) * (elapsed >= 1.8 ? 100.0 : 85.0)).rounded()))
                        passed = elapsed >= 1.8 && centered && (car.w >= 0.24 || car.depthOpenPct <= 42)
                    }
                case .l2aEnterCarSeat:
                    if vehicleEval.confirmedDriving && !lastANE.characterDetected {
                        curriculumProgressAcc += dt
                        pct = min(100, 75 + Int((curriculumProgressAcc / 2.4 * 25.0).rounded()))
                        passed = curriculumProgressAcc >= 2.4
                    } else {
                        curriculumProgressAcc = max(0, curriculumProgressAcc - dt * 0.4)
                        if let car = findTargetObject(true) {
                            pct = min(70, Int(((car.w / 0.24) * 70.0).rounded()))
                        }
                    }
                case .l2bStayInCar3s:
                    if vehicleEval.confirmedDriving {
                        curriculumProgressAcc += dt
                    } else {
                        curriculumProgressAcc = 0
                    }
                    pct = min(100, Int((curriculumProgressAcc / 3.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 3.0
                case .l3aDriveForward3s:
                    if vehicleEval.confirmedDriving && r2 > 40 && l2 == 0 && latestSwiftS0MotionEnergy >= 0.018 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 3.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 3.0
                case .l3bSmoothDrive5s:
                    let hardBlock = openC < 0.16 && openL < 0.30 && openR < 0.30
                    if vehicleEval.confirmedDriving && !hardBlock && r2 > 40 && latestSwiftS0MotionEnergy >= 0.014 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 5.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 5.0
                case .l4FollowGPS8s:
                    let hardBlock = openC < 0.16 && openL < 0.30 && openR < 0.30
                    if vehicleEval.confirmedDriving && minimapHasDestination && !hardBlock && r2 > 40 && l2 == 0 && latestSwiftS0MotionEnergy >= 0.014 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 8.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 8.0
                case .l4Drive60s:
                    let hardBlock = openC < 0.16 && openL < 0.30 && openR < 0.30
                    if (vehicleEval.confirmedDriving || engineRunningDrivingLatch) && !hardBlock && r2 > 40 && l2 == 0 && latestSwiftS0MotionEnergy >= 0.007 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 62.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 62.0
                case .l5OnFootMobility:
                    if !vehicleEval.confirmedDriving && latestSwiftS0MotionEnergy > 0.005 && stuckLowDiffSeconds < 1.2 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 10.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 10.0
                }

                if swiftS0TickCounter % 6 == 0 || passed {
                    curriculumElapsedSec = (elapsed * 10).rounded() / 10.0
                    curriculumProgressPct = pct
                }

                // Sample ~2Hz rolling 10-second curriculum telemetry ring for Failure Bundles
                if (nowTick - curriculumLastTelemetrySampleAt) >= 0.5 {
                    curriculumLastTelemetrySampleAt = nowTick
                    let keysStr = currentKeys.sorted().joined(separator: ",")
                    let sampleLine = String(
                        format: "t=%.1fs branch=%@ r2Gate=%@ motion=%.4f depth=%.2f/%.2f/%.2f yolo=%d keys=[%@] pct=%d%%",
                        elapsed,
                        activeBranch.shortTag,
                        r2GateReason,
                        latestSwiftS0MotionEnergy,
                        openL, openC, openR,
                        detectedObjs.count,
                        keysStr,
                        pct
                    )
                    curriculumTelemetryRing.append((ts: nowTick, line: sampleLine))
                    let cutoff = nowTick - 10.5
                    if let firstKeep = curriculumTelemetryRing.firstIndex(where: { $0.ts >= cutoff }), firstKeep > 0 {
                        curriculumTelemetryRing.removeFirst(firstKeep)
                    }
                }

                let timeoutLimit = max(5.0, tuningState.currentTimeoutSeconds)
                if passed {
                    curriculumCompleted = true
                    let finalT = (elapsed * 10).rounded() / 10.0
                    let resultMsg = "[\(lvl.rawValue)] 候選達標 \(String(format: "%.1fs", finalT)) / 限時 \(Int(timeoutLimit))s → 送交獨立 VLM 視覺裁判審核"
                    let telemetrySnapshot = curriculumTelemetryRing.map(\.line)
                    curriculumStatusText = "⏳ \(resultMsg)"
                    appendTimeline(source: "⏳ 待視覺審核", detail: resultMsg)
                    if isRecordingProofVideo && v2GoalMode != "sell_car" {
                        pendingAutoArchiveSummary = (result: resultMsg, status: "待視覺審核", level: lvl.rawValue, timeSec: finalT, needsVisualJudge: true, telemetryLines: telemetrySnapshot)
                        stopProofRecording()
                    } else {
                        recordAITuningTrajectory(resultSummary: resultMsg, status: "待觀察", completionTimeSec: finalT)
                    }
                } else if elapsed >= timeoutLimit {
                    curriculumCompleted = true
                    let finalT = (elapsed * 10).rounded() / 10.0
                    let failMsg = "[\(lvl.rawValue)] ❌ 超時失敗（\(String(format: "%.1fs", finalT)) / 限時 \(Int(timeoutLimit))s，進度 \(pct)%｜分支=\(activeBranch.shortTag)｜光流=\(String(format: "%.3f", latestSwiftS0MotionEnergy))｜\(r2GateReason)）"
                    let telemetrySnapshot = curriculumTelemetryRing.map(\.line)
                    curriculumStatusText = failMsg
                    appendTimeline(source: "❌ 關卡超時失敗", detail: failMsg)
                    if isRecordingProofVideo && v2GoalMode != "sell_car" {
                        pendingAutoArchiveSummary = (result: failMsg, status: "任務失敗", level: lvl.rawValue, timeSec: finalT, needsVisualJudge: false, telemetryLines: telemetrySnapshot)
                        stopProofRecording()
                    } else {
                        tuningState.attemptCountByLevel[lvl.rawValue, default: 0] += 1
                        tuningState.streakByLevel[lvl.rawValue] = 0
                        var finalFailMsg = failMsg
                        if let bundleTag = packageFailureBundle(videoURL: nil, level: lvl.rawValue, reason: failMsg, telemetryLines: telemetrySnapshot) {
                            finalFailMsg += "｜失敗包：\(bundleTag)"
                            curriculumStatusText = finalFailMsg
                        }
                        recordAITuningTrajectory(resultSummary: finalFailMsg, status: "任務失敗", completionTimeSec: finalT)
                    }
                }
            }
        }

        // Sync 60Hz zero-copy survival HUD (top-left HP/Stamina, top-right Wanted, 4-edge cues) + stereo gunshot alerts
        // Throttled HUD (5 Hz) & Audio (10 Hz) state sync — no need to burn 60-100 Hz on HUD/Audio!
        let liveCV = decoder.latestDirectCV()
        if (nowTick - lastHudSyncAt) >= 0.20 {
            lastHudSyncAt = nowTick
            let prevStars = hudWantedStars
            if isConnected && streamFPS > 0 && moduleToggles.enableOCRHudCV && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled) {
                computeProfiler.tickBlock("hud")
                computeProfiler.record(lane: "CPU", task: "HUD/CV", durationMs: 1.5)
            }
            if hudHealthPct != liveCV.topLeftHealthPct { hudHealthPct = liveCV.topLeftHealthPct }
            if hudHealthBars != liveCV.topLeftHealthBars { hudHealthBars = liveCV.topLeftHealthBars }
            if hudHealthMaxBars != liveCV.topLeftHealthMaxBars { hudHealthMaxBars = liveCV.topLeftHealthMaxBars }
            if abs(hudHealthBarsFloat - liveCV.topLeftHealthBarsFloat) >= 0.05 { hudHealthBarsFloat = liveCV.topLeftHealthBarsFloat }
            if hudHealthCritical != liveCV.topLeftHealthCritical { hudHealthCritical = liveCV.topLeftHealthCritical }
            if hudStaminaPct != liveCV.topLeftStaminaPct { hudStaminaPct = liveCV.topLeftStaminaPct }
            let liveOCRJoinHud = lastANE.allOCRTexts.joined(separator: " ")
            let policeCorroboratedHud = liveCV.inMinimapRedZone || liveCV.policeZoneRatio >= 0.012 || liveCV.edgePoliceFlash || liveCV.policeAlert
                || liveOCRJoinHud.contains("犯罪行為") || liveOCRJoinHud.contains("遭通報") || liveOCRJoinHud.contains("通緝")
            if policeCorroboratedHud { lastConfirmedPoliceFlashAt = nowTick }
            let realPoliceRecentHud = (nowTick - lastConfirmedPoliceFlashAt) <= 45.0
            let cashOverlayHud = (lastANE.hudCashUSD != nil) || ((nowTick - lastCashPeekAt) <= 4.5)
            let gatedLiveStars = (realPoliceRecentHud && !(cashOverlayHud && !liveCV.inMinimapRedZone && liveCV.policeZoneRatio < 0.015)) ? liveCV.topRightWantedStars : 0
            let effectiveWanted = (nowTick < faultInjectedWantedUntil)
                ? max(gatedLiveStars, faultInjectedWantedStars)
                : gatedLiveStars
            if hudWantedStars != effectiveWanted { hudWantedStars = effectiveWanted }
            if hudEdgeThreat != liveCV.edgeThreatDirection { hudEdgeThreat = liveCV.edgeThreatDirection }
            let storeDirTag = liveCV.minimapStoreCount > 0 ? (liveCV.nearestStoreSteerX < -0.20 ? "(左)" : (liveCV.nearestStoreSteerX > 0.20 ? "(右)" : "(前)")) : ""
            let roadStr = "小地圖路況 L=\(Int(liveCV.minimapRoadLeft * 100))% C=\(Int(liveCV.minimapRoadCenter * 100))% R=\(Int(liveCV.minimapRoadRight * 100))% 商店=\(liveCV.minimapStoreCount)\(storeDirTag) 指南針Δ=\(String(format: "%+.2f", liveCV.compassYawDelta))"
            if minimapRoadSummary != roadStr { minimapRoadSummary = roadStr }
            if minimapStoreCount != liveCV.minimapStoreCount { minimapStoreCount = liveCV.minimapStoreCount }

            // Sync live Cash USD from Vision OCR top-right HUD (require 3 DISTINCT OCR frames & reject 10x truncation glitches like $105,047 -> $105!)
            if let ocrCash = lastANE.hudCashUSD, lastANE.timestamp != lastCashOCRTs {
                lastCashOCRTs = lastANE.timestamp
                let isTruncationGlitch = (cashCurrentUSD >= 1000 && ocrCash < cashCurrentUSD / 5)
                if !isTruncationGlitch {
                    if cashCurrentUSD < 0 {
                        if let pend = pendingCashJumpUSD, abs(ocrCash - pend) <= 5 {
                            pendingCashJumpCount += 1
                            if pendingCashJumpCount >= 2 {
                                cashCurrentUSD = ocrCash
                                pendingCashJumpUSD = nil
                                pendingCashJumpCount = 0
                                if cashStartUSD < 0 { cashStartUSD = ocrCash }
                            }
                        } else {
                            pendingCashJumpUSD = ocrCash
                            pendingCashJumpCount = 1
                        }
                    } else if ocrCash == cashCurrentUSD {
                        pendingCashJumpUSD = nil
                        pendingCashJumpCount = 0
                    } else if let pend = pendingCashJumpUSD, abs(ocrCash - pend) <= 5 {
                        pendingCashJumpCount += 1
                        if pendingCashJumpCount >= 3 {
                            cashCurrentUSD = ocrCash
                            pendingCashJumpUSD = nil
                            pendingCashJumpCount = 0
                        }
                    } else {
                        pendingCashJumpUSD = ocrCash
                        pendingCashJumpCount = 1
                    }
                }
            }
            // Layer-0 PS5 OS Guardian Check: if PS5 dropped out of GTA 6 (Trophies / Home / Store / Control Center),
            // immediately pause gameplay AI and launch the dedicated Return-to-GTA6 recovery loop!
            let hasGameplayHUDNow = (lastANE.gpsDistanceMeters != nil)
                || !lastANE.compassCardinal.isEmpty
                || (liveCV.topLeftHealthBars >= 0)
                || (liveCV.minimapRoadCenter >= 0.08 || liveCV.minimapRoadLeft >= 0.08 || liveCV.minimapRoadRight >= 0.08)
            let detectedDomainNow = PS5GameSessionGuardianEngine.detectDomainFromOCR(
                ocrLines: lastANE.allOCRTexts,
                topRightTexts: lastANE.topRightStatusTexts,
                hasGameplayHUD: hasGameplayHUDNow
            )
            if guardianScreenDomain != detectedDomainNow.rawValue && !isReturningToGTA6 {
                guardianScreenDomain = detectedDomainNow.rawValue
            }
            if isAIRunning && !isSettingMapWaypoint && !isReturningToGTA6 && !mapSearchState.isRunning {
                if detectedDomainNow.isPS5OS {
                    consecutivePS5OSDetections += 1
                    if consecutivePS5OSDetections >= 3 && (nowTick - lastGuardianAutoTriggerAt) >= 15.0 {
                        consecutivePS5OSDetections = 0
                        lastGuardianAutoTriggerAt = nowTick
                        appendTimeline(source: "🛡️ 會話守護", detail: "偵測離開 GTA 6（\(detectedDomainNow.displayZh)）→ 自動啟動重返 GTA 6 迴圈！")
                        startReturnToGTA6(maxSteps: 22, resumeAIAfter: true)
                    }
                } else {
                    consecutivePS5OSDetections = 0
                }
            }

            // During rob_store / earn_money goals, gently tap dpad_down (every 4s until baseline read, then every 10s) to refresh exact top-right cash!
            let cashPeekInterval = (cashCurrentUSD < 0) ? 4.0 : 10.0
            if isAIRunning && v2GoalMode == "rob_store" && !isQTEActive && !isSettingMapWaypoint && !isReturningToGTA6 && !liveHasMapMenuOCR
                && activeBranch != .menuOCR && lastAppliedL2 == 0 && (nowTick - lastCashPeekAt) >= cashPeekInterval {
                lastCashPeekAt = nowTick
                pressManual("dpad_down", duration: 0.14)
            }

            // Merge HUD + Wanted + Center-Screen Prompt / QTE into unified ScreenHUDState
            var nextHUD = ScreenHUDState()
            nextHUD.healthPct = hudHealthPct
            nextHUD.healthBars = hudHealthBars
            nextHUD.healthMaxBars = hudHealthMaxBars
            nextHUD.healthBarsFloat = hudHealthBarsFloat
            nextHUD.healthCritical = hudHealthCritical
            nextHUD.staminaPct = hudStaminaPct
            nextHUD.wantedStars = hudWantedStars
            nextHUD.edgeThreat = hudEdgeThreat
            if activeQTEType != "none" {
                nextHUD.centerPromptButton = activeQTEType.replacingOccurrences(of: "prompt_tap:", with: "")
                nextHUD.centerPromptText = qteStatusText
                nextHUD.centerPromptConfidence = 0.95
            } else if lastANE.promptDetected && lastANE.promptSuggestedButton != "none" {
                nextHUD.centerPromptButton = lastANE.promptSuggestedButton.lowercased()
                nextHUD.centerPromptText = lastANE.promptText
                nextHUD.centerPromptConfidence = 0.85
            } else if localMetaCenterPrompt != "none" && (nowTick - localMetaUpdatedAt) <= 6.0 {
                nextHUD.centerPromptButton = localMetaCenterPrompt
                nextHUD.centerPromptText = "VLM中間互動提示"
                nextHUD.centerPromptConfidence = 0.72
            }
            if screenHUDState != nextHUD { screenHUDState = nextHUD }

            // Record 3-second S0 body telemetry & check stuck wakeup
            let hasCarBoxNow = lastANE.detectedObjects.contains { $0.isVehicle && $0.w >= 0.20 }
            let centerOpenNow = lastANE.depthAvailable ? lastANE.depthCenterOpen : 0.70
            s0BodyReporter.record(
                now: nowTick,
                motion: latestSwiftS0MotionEnergy,
                hasCarBox: hasCarBoxNow,
                centerOpen: centerOpenNow,
                stuckSec: stuckLowDiffSeconds
            )
            let bodySum = s0BodyReporter.summary(now: nowTick)
            if s0BodySummaryText != bodySum.promptLine { s0BodySummaryText = bodySum.promptLine }
            if isAIRunning && bodySum.needsBrainRecheck {
                urgentVLMWakeRequested = true
                urgentJevWakeRequested = true
            }
            // E3 Emergency Interrupt: wanted stars (or minimap red/blue police zone) immediately trigger Wanted Evasion!
            if isAIRunning && !isHumanTakingOver && hudWantedStars >= 1 && moduleToggles.enableFSMWantedEvasion {
                if hudWantedStars > prevStars || committedMacroState.fsm != "wanted_evasion" {
                    commitMacroState(
                        fsm: "wanted_evasion",
                        microGoalID: isConfirmedDriving ? "wanted_flee_driving" : "wanted_flee_on_foot",
                        source: "E3_wanted",
                        leaseSec: 4.5
                    )
                    urgentJevWakeRequested = true
                    urgentVLMWakeRequested = true
                }
            }
            if moduleToggles.enableCloudS3Auditor || moduleToggles.enableLocalS1Jev {
                let intrTag = isQTEActive ? "E1_QTE" : (hudWantedStars > prevStars ? "E3_WANTED" : "")
                transitionCollector.recordExecutionTick(
                    motion: latestSwiftS0MotionEnergy,
                    stuckSec: stuckLowDiffSeconds,
                    activeKeys: currentKeys,
                    interrupt: intrTag
                )
            }
        }
        let liveAcoustic = moduleToggles.enableAcousticClassifier ? audioPlayer.latestAcousticAlert() : .quiet
        if (nowTick - lastAudioHudSyncAt) >= 0.10 {
            lastAudioHudSyncAt = nowTick
            let hasAcousticAlert = liveAcoustic.gunshotDetected || liveAcoustic.sirenDetected || liveAcoustic.voiceDetected
            // Note: do NOT require `isAudioEnabled` here — Chiaki Opus PCM analysis still works even when local speakers are muted!
            if isConnected && moduleToggles.enableAcousticClassifier && hasAcousticAlert {
                computeProfiler.tickBlock("audio")
            }
            // E3 Audio Emergency Interrupt: gunshot or siren immediately breaks sticky lease & wakes Brain
            if isAIRunning && !isHumanTakingOver && (liveAcoustic.gunshotDetected || liveAcoustic.sirenDetected) {
                committedMacroState.leaseUntil = 0
                urgentJevWakeRequested = true
                urgentVLMWakeRequested = true
                if moduleToggles.enableCloudS3Auditor || moduleToggles.enableLocalS1Jev {
                    transitionCollector.recordExecutionTick(
                        motion: latestSwiftS0MotionEnergy,
                        stuckSec: stuckLowDiffSeconds,
                        activeKeys: currentKeys,
                        interrupt: liveAcoustic.gunshotDetected ? "E3_GUNSHOT" : "E3_SIREN"
                    )
                }
            }
            if acousticAlert != liveAcoustic { acousticAlert = liveAcoustic }
        }

        // Trigger instant <33ms ANE burst wake-up ONLY when AI is active (not idle/human takeover) on genuine urgent events
        let isDrivingBranch = (activeBranch == .driving || activeBranch == .wantedEvasion)
        if isAIRunning && !isHumanTakingOver
            && ((isDrivingBranch && l2 > 140)
                || currentPixelDiff > 0.14
                || liveAcoustic.gunshotDetected
                || liveAcoustic.sirenDetected
                || liveCV.topRightWantedStars >= 1
                || (liveCV.topLeftHealthPct > 0 && liveCV.topLeftHealthPct < 40)) {
            perceptionScheduler.triggerBurst(duration: 1.0)
        }

        // --- UNIFIED BEV LOCAL PATH PLANNER (Real Minimap GPS Polyline + BEV Obstacles -> BOTH HUD & S0 Feedback!) ---
        let bevGPSPtsNow: [DrivingCVCore.BEVRoutePoint] = {
            let n = min(liveCV.purePursuitBevLatM.count, liveCV.purePursuitBevDistM.count)
            guard n >= 2 else { return [] }
            var pts: [DrivingCVCore.BEVRoutePoint] = []
            pts.reserveCapacity(n)
            for i in 0..<n {
                pts.append(DrivingCVCore.BEVRoutePoint(latM: liveCV.purePursuitBevLatM[i], distM: liveCV.purePursuitBevDistM[i]))
            }
            return pts
        }()
        let bevObstaclesNow: [(latM: Double, distM: Double, halfW: Double)] = {
            var arr: [(latM: Double, distM: Double, halfW: Double)] = []
            let fsdFreshBEV = lastANE.fsd.available && (nowTick - lastANE.fsd.timestamp) < 1.5
            if fsdFreshBEV {
                for o in lastANE.fsd.obstacles where o.distM >= 0.8 && o.distM <= 28.0 {
                    arr.append((latM: o.lateralM, distM: o.distM, halfW: max(0.7, o.widthM * 0.5)))
                }
            } else {
                for o in liveCV.cvObstacles where o.distM >= 0.8 && o.distM <= 28.0 {
                    arr.append((latM: o.lateralM, distM: o.distM, halfW: 1.0))
                }
            }
            for e in lastANE.worldMemory where e.zForwardM >= 1.2 && e.zForwardM <= 26.0 && e.confidence >= 0.35 {
                arr.append((latM: e.xRightM, distM: e.zForwardM, halfW: 1.15))
            }
            return arr
        }()
        let bevPlanNow = DrivingCVCore.planBEVRouteWithObstacles(
            gpsPoints: bevGPSPtsNow,
            obstacles: bevObstaclesNow,
            fallbackSteer: liveCV.purePursuitDetected ? liveCV.purePursuitSteer : (liveCV.gpsDetected ? liveCV.nearOffset : 0.0),
            prevAvoidShiftM: liveBEVLocalPlan.avoidShiftM,
            egoSpeedMps: max(0.0, latestSwiftS0MotionEnergy * 145.0),
            minimapRoadGrid: liveCV.minimapBevGrid
        )
        if bevPlanNow.valid {
            computeProfiler.tickBlock("bevPlan")
        }
        if (nowTick - lastBEVPlanPublishAt) >= 0.066 {
            lastBEVPlanPublishAt = nowTick
            liveBEVLocalPlan = bevPlanNow
        }
        if isConnected && (nowTick - lastTopCompassCropAt) >= 0.20 {
            lastTopCompassCropAt = nowTick
            if let crop = decoder.latestTopCompassCropCGImage() {
                topCompassCropImage = crop
            }
        }

        // --- SINGLE-OWNER 4-STATE CLEAN SELL-CAR CONTROLLER (Zero Multi-Layer Fighting!) ---
        // When `v2GoalMode == "sell_car"` is active during live gameplay, `CleanSellCarController` holds
        // EXCLUSIVE ownership of DualSense output (findCar -> unlockDoor -> startEngine -> driveToDropOff),
        // bypassing all 5 conflicting legacy layers (V2 Atomic, Legacy QTE, CarTrapped, UnifiedS0, Curriculum)!
        // Human physical DualSense takeover right below still preempts everything cleanly.
        if (v2GoalMode == "sell_car" || v2GoalMode == "city_cruise")
            && isAIRunning
            && !isHumanTakingOver
            && !hasManualRemoteInputNow
            && !menuVLMOnlyNow
            && !isSettingMapWaypoint
            && !isReturningToGTA6
            && !swimOut.isSwimming
            && activeBranch != .menuOCR
            && activeBranch != .cutsceneDialogue {
            cleanSellCarController.cityCruiseMode = (v2GoalMode == "city_cruise")
            cleanSellCarController.enableInitScan360 = false
            let dtClean = lastCleanSellCarTickAt > 0 ? min(0.10, max(0.005, nowTick - lastCleanSellCarTickAt)) : (1.0 / 60.0)
            lastCleanSellCarTickAt = nowTick
            // Keep 3Hz native GTA 6 Turn-by-Turn HUD Banner OCR alive while driving to drop-off!
            if cleanSellCarController.phase == .driveToDropOff && !turnBannerScanInFlight && (nowTick - lastTurnBannerScanAt) >= 0.33,
               let pbTurnC = decoder.latestPixelBuffer() {
                lastTurnBannerScanAt = nowTick
                turnBannerScanInFlight = true
                Task.detached(priority: .userInitiated) { [weak self] in
                    let req = VNRecognizeTextRequest()
                    req.recognitionLevel = .accurate
                    req.recognitionLanguages = ["zh-Hant", "en-US"]
                    req.usesLanguageCorrection = false
                    req.minimumTextHeight = 0.012
                    req.regionOfInterest = CGRect(x: 0.01, y: 0.14, width: 0.25, height: 0.24)
                    let handler = VNImageRequestHandler(cvPixelBuffer: pbTurnC, orientation: .up, options: [:])
                    try? handler.perform([req])
                    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                    let parsed = GTA6TurnBannerParser.parse(ocrLines: lines)
                    let finishedAt = Date().timeIntervalSinceReferenceDate
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        self.turnBannerScanInFlight = false
                        if let p = parsed {
                            self.lastTurnBanner = p
                            self.lastTurnBannerAt = finishedAt
                        }
                    }
                }
            }
            let freshBannerClean: GTA6TurnBanner? = (cleanSellCarController.phase == .driveToDropOff && lastTurnBannerAt > 0 && (nowTick - lastTurnBannerAt) <= 1.15)
                ? lastTurnBanner
                : nil
            let cleanBurnoutNow = drivingGPSBurnoutTracker.update(
                now: nowTick,
                inVehicle: cleanSellCarController.phase == .driveToDropOff,
                throttleR2: lastAppliedR2,
                gpsDistM: filteredRobDistM
            )
            let cleanVehicles: [CleanSellCarController.VehicleBox] = lastANE.detectedObjects.compactMap { obj in
                guard obj.isVehicle else { return nil }
                let lbl = obj.label.lowercased()
                if cleanSellCarController.phase == .findCar && (lbl == "bus" || lbl == "train") {
                    return nil
                }
                let isTruckFlag = (cleanSellCarController.phase == .findCar) && (lbl == "truck")
                return CleanSellCarController.VehicleBox(
                    x: obj.x, y: obj.y, w: obj.w, h: obj.h,
                    confidence: obj.confidence, isCommercialTruck: isTruckFlag
                )
            }
            // Keep 3Hz native GTA 6 Door-Prompt, Vehicle-Name & Passenger-Seat ("換座位 →") OCR alive!
            let needBottomBandOCR = (cleanSellCarController.phase == .findCar && cleanVehicles.contains(where: { $0.w >= 0.20 }))
                || cleanSellCarController.phase == .startEngine
            if needBottomBandOCR
                && !doorPromptScanInFlight
                && (nowTick - lastDoorPromptOCRAt) >= 0.30,
               let pbDoor = decoder.latestPixelBuffer() {
                lastDoorPromptOCRAt = nowTick
                doorPromptScanInFlight = true
                Task.detached(priority: .userInitiated) { [weak self] in
                    let req = VNRecognizeTextRequest()
                    req.recognitionLevel = .accurate
                    req.recognitionLanguages = ["zh-Hant", "en-US"]
                    req.usesLanguageCorrection = false
                    req.minimumTextHeight = 0.014
                    // Bottom band (Vision bottom-up y=0.01..0.37 -> screen y=63%..99%, x=8%..100%):
                    // Catches bottom-left `△ 複製鑰匙` / `□ 破窗` AND bottom-right `換座位 →` & vehicle names!
                    req.regionOfInterest = CGRect(x: 0.08, y: 0.01, width: 0.92, height: 0.36)
                    let handler = VNImageRequestHandler(cvPixelBuffer: pbDoor, orientation: .up, options: [:])
                    try? handler.perform([req])
                    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                    let finishedAt = Date().timeIntervalSinceReferenceDate
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        self.doorPromptScanInFlight = false
                        self.lastDoorPromptOCR = lines
                        self.lastDoorPromptOCRAt = finishedAt
                    }
                }
            }
            let freshDoorOCR: [String] = (lastDoorPromptOCRAt > 0 && (nowTick - lastDoorPromptOCRAt) <= 1.2) ? lastDoorPromptOCR : []
            let fsdFreshClean = lastANE.fsd.available && (nowTick - lastANE.fsd.timestamp) < 1.5
            let cleanOut = cleanSellCarController.step(CleanSellCarController.Input(
                nowTs: nowTick,
                dt: dtClean,
                vehicles: cleanVehicles,
                characterDetected: lastANE.characterDetected,
                characterCenterX: lastANE.characterCenterX,
                characterBoxH: lastANE.characterBoxH,
                vlmObservation: (localMetaSceneState == "driving" && localMetaUpdatedAt > 0 && (nowTick - localMetaUpdatedAt) < 12.0)
                    ? "[driving] \(localMetaObservation)"
                    : localMetaObservation,
                ocrLines: lastANE.allOCRTexts + freshDoorOCR,
                depthOpenL: (moduleToggles.enableBEVFeedback && fsdFreshClean) ? lastANE.fsd.s0.leftOpen : (lastANE.depthAvailable ? lastANE.depthLeftOpen : liveCV.forwardLeftOpen),
                depthOpenC: (moduleToggles.enableBEVFeedback && fsdFreshClean) ? lastANE.fsd.s0.centerOpen : (lastANE.depthAvailable ? lastANE.depthCenterOpen : liveCV.forwardCenterOpen),
                depthOpenR: (moduleToggles.enableBEVFeedback && fsdFreshClean) ? lastANE.fsd.s0.rightOpen : (lastANE.depthAvailable ? lastANE.depthRightOpen : liveCV.forwardRightOpen),
                depthBins15: lastANE.depthBins15,
                enableBEVFeedback: moduleToggles.enableBEVFeedback,
                frontCollisionRisk: lastANE.frontCollisionRisk || (fsdFreshClean && (lastANE.fsd.s0.isFlatWall || lastANE.fsd.s0.minCorridorDistM < 6.0)),
                motionEnergy: max(latestSwiftS0MotionEnergy, liveCV.pixelDiff),
                ringGlow: liveCV.redGlowRatio,
                gpsDetected: liveCV.gpsDetected,
                gpsNearOffset: liveCV.nearOffset,
                gpsFarOffset: liveCV.farOffset,
                gpsDistanceMeters: filteredRobDistM,
                turnBannerSteer: freshBannerClean?.steerBias ?? 0.0,
                turnBannerFeet: freshBannerClean?.distanceFeet ?? 9999.0,
                minimapRoadSteerX: liveCV.minimapRoadSteerX,
                wantedStars: hudWantedStars,
                policeZoneRatio: liveCV.policeZoneRatio,
                policeEscapeSteerX: liveCV.policeEscapeSteerX,
                gpsBurnoutStall: cleanBurnoutNow,
                purePursuitDetected: liveCV.purePursuitDetected,
                purePursuitSteer: liveCV.purePursuitSteer,
                purePursuitHeadingDeg: liveCV.purePursuitHeadingDeg,
                purePursuitCteM: liveCV.purePursuitCteM,
                purePursuitTangentDeg: liveCV.purePursuitTangentDeg,
                purePursuitCurvatureDeg: liveCV.purePursuitCurvatureDeg,
                purePursuitArrowDeg: liveCV.purePursuitArrowDeg,
                purePursuitArrowDetected: liveCV.purePursuitArrowDetected,
                purePursuitLookaheadM: liveCV.purePursuitLookaheadM,
                roadOpenL: liveCV.roadOpenL,
                roadOpenC: liveCV.roadOpenC,
                roadOpenR: liveCV.roadOpenR,
                laneDetected: fsdFreshClean ? (lastANE.fsd.lane.laneConfidence >= 0.35) : liveCV.laneDetected,
                laneAimOffset: fsdFreshClean ? lastANE.fsd.lane.laneAimOffset : liveCV.laneAimOffset,
                laneConfidence: fsdFreshClean ? lastANE.fsd.lane.laneConfidence : liveCV.laneConfidence,
                obstacleAvoidShift: fsdFreshClean ? lastANE.fsd.s0.obsAvoidShift : liveCV.obstacleAvoidShift,
                bevPlanValid: moduleToggles.enableBEVFeedback ? bevPlanNow.valid : false,
                bevPlanSteer: moduleToggles.enableBEVFeedback ? bevPlanNow.bevSteer : 0.0,
                bevPlanAvoidShiftM: moduleToggles.enableBEVFeedback ? bevPlanNow.avoidShiftM : 0.0,
                bevPlanMinClearanceM: moduleToggles.enableBEVFeedback ? bevPlanNow.minClearanceM : 40.0,
                bevPlanBlockedAhead: moduleToggles.enableBEVFeedback ? bevPlanNow.blockedAhead : false,
                fsdSafeSpeedCap: fsdFreshClean ? lastANE.fsd.s0.safeSpeedCap : 1.0,
                fsdBrake: fsdFreshClean ? lastANE.fsd.s0.s0Brake : 0.0,
                fsdMinCorridorDistM: fsdFreshClean ? lastANE.fsd.s0.minCorridorDistM : 40.0,
                squarePinkRatio: liveCV.squarePinkRatio,
                takingDamage: lastANE.lightweightCV.hud.takingDamage || liveCV.damageVignette >= 0.08,
                waterPct: lastANE.semanticScene.waterPct / 100.0,
                waterAheadHazard: lastANE.semanticScene.waterAheadHazard,
                hasLadderHint: lastANE.occupancyGrid.stairsAhead
                    || lastANE.occupancyGrid.stairsCellCount >= 2
                    || lastANE.allOCRTexts.contains(where: { $0.contains("梯") || $0.contains("攀爬") || $0.contains("樓梯") })
                    || localMetaObservation.contains("梯子")
                    || localMetaObservation.contains("爬梯")
                    || localMetaObservation.contains("樓梯"),
                gpsWaypointX: lastANE.gpsWaypointX,
                skyRatio: liveCV.skyRatio,
                shortTermGoalActive: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid.shortTermGoalActive : false,
                shortTermGoalLabel: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid.shortTermGoalLabel : "",
                shortTermGoalLatM: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid.shortTermGoalLatM : 0.0,
                shortTermGoalDistM: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid.shortTermGoalDistM : 0.0,
                shortTermGoalSteerX: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid.shortTermGoalSteerX : 0.0,
                occupancyGrid: moduleToggles.enableBEVFeedback ? lastANE.occupancyGrid : .empty,
                navRoutePoints: bevGPSPtsNow,
                horizonAim: moduleToggles.enableBEVFeedback ? lastANE.horizonAim : .empty
            ))
            if let gdOut = cleanSellCarController.lastGridDriverOutput {
                lastOccupancyGridDriverOutput = gdOut
                let modeLabel: String = {
                    switch gdOut.mode {
                    case 1: return "MAX150"
                    case 2: return "入彎預煞"
                    case 3: return "BEV避障換道"
                    case 4: return "緊急防撞煞車"
                    default: return "高速巡航"
                    }
                }()
                let nextExplain = "🧭 OccupancyGridDriver[\(modeLabel)]：淨空 \(String(format: "%.1f", gdOut.freeDistM))m・車道偏 \(String(format: "%+.1f", gdOut.selectedOffsetM))m → LX=\(Int((gdOut.steerLx * 100.0).rounded()))% R2=\(Int((Double(cleanOut.r2) / 2.55).rounded()))% L2=\(Int((Double(cleanOut.l2) / 2.55).rounded()))%"
                if drivingControlExplanation != nextExplain {
                    drivingControlExplanation = nextExplain
                }
            }
            lx = cleanOut.lx
            ly = cleanOut.ly
            rx = cleanOut.rx
            ry = cleanOut.ry
            r2 = cleanOut.r2
            l2 = cleanOut.l2
            // Optional Native CoreML ANE World Model Driving Override (Exp D + P2-Exp C+, ~1.3ms):
            // CleanSellCar keeps handling car-grab, QTE lockpick/hotwire, map waypoint, menu escape, and reverse unstuck.
            // Once cruising forward on road (.driveToShop), WorldModelS0Driver takes over steering/throttle/0.5s safety brake!
            var worldModelTookOver = false
            let isCleanReversingUnstuck = (cleanOut.l2 >= 180 && cleanOut.r2 == 0)
            let canWorldModelDrive = moduleToggles.enableWorldModelDriving
                && cleanOut.intentStage == .driveToShop
                && cleanOut.isInVehicle
                && !cleanOut.isLockpicking
                && !mapSearchState.isRunning
                && !cleanOut.requestMapDropOff
                && !isCleanReversingUnstuck
            if canWorldModelDrive, let pbWM = decoder.latestPixelBuffer() {
                // Build unified 15-bin vehicle-width corridor + corner slowdown guard shared with CleanSellCarController!
                let wmBannerSteer = freshBannerClean?.steerBias ?? 0.0
                let wmBannerFeet = freshBannerClean?.distanceFeet ?? 9999.0
                let wmHasActiveBanner = abs(wmBannerSteer) >= 0.65 && wmBannerFeet > 0.0 && wmBannerFeet <= 44.0
                let wmHasPreBanner = abs(wmBannerSteer) >= 0.55 && wmBannerFeet > 44.0 && wmBannerFeet <= 140.0
                let wmRouteValid = wmHasActiveBanner || wmHasPreBanner || liveCV.purePursuitDetected || (lastANE.gpsWaypointX != nil)
                let wmRawRouteNorm: Double = {
                    if wmHasActiveBanner { return max(-1.0, min(1.0, wmBannerSteer)) }
                    if liveCV.purePursuitDetected { return max(-1.0, min(1.0, liveCV.purePursuitHeadingDeg / 48.0)) }
                    if let gx = lastANE.gpsWaypointX { return max(-1.0, min(1.0, gx)) }
                    return max(-0.50, min(0.50, liveCV.minimapRoadSteerX * 0.55))
                }()
                let wmRawBins: [Double] = (lastANE.depthAvailable && lastANE.depthBins15.count == 15)
                    ? lastANE.depthBins15
                    : (0..<15).map { b in
                        let u = Double(b) / 14.0
                        return u < 0.5
                            ? (liveCV.forwardLeftOpen * (1.0 - u * 2.0) + liveCV.forwardCenterOpen * (u * 2.0))
                            : (liveCV.forwardCenterOpen * (1.0 - (u - 0.5) * 2.0) + liveCV.forwardRightOpen * ((u - 0.5) * 2.0))
                    }
                let wmCorr = CleanSellCarController.computeCorridorGuidance(
                    rawBins: wmRawBins,
                    routeValid: wmRouteValid,
                    rawRouteNorm: wmRawRouteNorm,
                    headingMag: liveCV.purePursuitDetected ? abs(liveCV.purePursuitHeadingDeg) : 0.0,
                    curvMag: liveCV.purePursuitDetected ? liveCV.purePursuitCurvatureDeg : 0.0,
                    hasActiveBanner: wmHasActiveBanner,
                    hasPreBanner: wmHasPreBanner,
                    turnBannerFeet: wmBannerFeet
                )
                let wmGuard = WorldModelS0Driver.ControlSignalGuard(
                    corridorBins15: wmCorr.corridorBins15,
                    corridorAimNorm: wmCorr.aimNorm,
                    bestOpenDepth: wmCorr.bestOpenDepth,
                    frontCenterCorridor: wmCorr.frontCenterCorridor,
                    turnSideOpen: wmCorr.turnSideOpen,
                    approachingCorner: wmCorr.approachingCorner,
                    fastIntoSharpCorner: wmCorr.fastIntoSharpCorner,
                    dt: max(0.016, min(0.10, nowTick - lastCleanSellCarTickAt))
                )
                let navHintNow = max(-1.0, min(1.0, wmCorr.aimNorm))
                let obsCloseNow = (wmCorr.frontCenterCorridor < 0.36)
                    || (lastANE.depthAvailable && lastANE.depthCenterOpen < 0.24)
                    || (fsdFreshClean && lastANE.fsd.s0.minCorridorDistM < 6.5)
                let wmOut = worldModelS0Driver.step(
                    pixelBuffer: pbWM,
                    nowTs: nowTick,
                    navHint: navHintNow,
                    obstacleClose: obsCloseNow,
                    projectDir: resolvedProjectDir(),
                    signalGuard: wmGuard
                )
                if wmOut.valid {
                    worldModelTookOver = true
                    lastWorldModelDriverOutput = wmOut
                    lx = wmOut.lx
                    r2 = wmOut.r2
                    l2 = wmOut.l2
                    // Sync forward-facing camera tail-lock RX with WorldModel's smoothed steering!
                    let wmLock = cleanSellCarController.stepTailLockForExternalDriver(
                        arrowDeg: liveCV.purePursuitArrowDeg,
                        arrowDetected: liveCV.purePursuitArrowDetected,
                        dt: wmGuard.dt,
                        allowed: true,
                        steerFeedforward: wmOut.rawSteer
                    )
                    rx = wmLock.rx
                    if drivingControlExplanation != wmOut.explanationZh {
                        drivingControlExplanation = wmOut.explanationZh
                    }
                }
            } else if !cleanOut.isInVehicle || !moduleToggles.enableWorldModelDriving {
                if lastWorldModelDriverOutput.valid {
                    worldModelS0Driver.resetHistory()
                    lastWorldModelDriverOutput = .empty
                }
            }
            buttons = 0
            currentKeys.removeAll()
            if cleanOut.tapTriangle || cleanOut.holdTriangle {
                buttons |= UInt32(CB_BTN_TRIANGLE)
                currentKeys.insert("triangle")
                activeKeyExpirations["triangle"] = now.addingTimeInterval(0.28)
            } else {
                // C74: Purge any stale `"triangle"` expiration so nothing can ever eject protagonist out of a moving car!
                activeKeyExpirations.removeValue(forKey: "triangle")
            }
            if cleanOut.holdCross {
                buttons |= UInt32(CB_BTN_CROSS)
                currentKeys.insert("cross")
            }
            if cleanOut.holdR1 {
                buttons |= UInt32(CB_BTN_R1)
                currentKeys.insert("r1")
            }
            if cleanOut.tapCircle {
                buttons |= UInt32(CB_BTN_CIRCLE)
                currentKeys.insert("circle")
                activeKeyExpirations["circle"] = now.addingTimeInterval(0.30)
            }
            if cleanOut.tapSquare {
                buttons |= UInt32(CB_BTN_SQUARE)
                currentKeys.insert("square")
                activeKeyExpirations["square"] = now.addingTimeInterval(0.22)
            }
            if cleanOut.tapDpadRight {
                buttons |= UInt32(CB_BTN_DPAD_RIGHT)
                currentKeys.insert("dpad_right")
                activeKeyExpirations["dpad_right"] = now.addingTimeInterval(0.22)
            }
            if cleanOut.tapL3Horn {
                buttons |= UInt32(CB_BTN_L3)
                currentKeys.insert("l3")
                activeKeyExpirations["l3"] = now.addingTimeInterval(0.24)
            }
            if cleanOut.tapR3Recenter {
                // Clean discrete double-tap R3 pulse: NEVER extend via `activeKeyExpirations["r3"]` (+0.10s)
                // which previously bridged the 90ms gap and merged both taps into a single long rearview hold!
                buttons |= UInt32(CB_BTN_R3)
                currentKeys.insert("r3")
                activeKeyExpirations.removeValue(forKey: "r3")
            } else {
                activeKeyExpirations.removeValue(forKey: "r3")
            }
            if abs(liveCarGyroYawDeg - cleanOut.carGyroYawDeg) >= 0.8 { liveCarGyroYawDeg = cleanOut.carGyroYawDeg }
            if liveTurnSignal != cleanOut.turnSignal { liveTurnSignal = cleanOut.turnSignal }
            if liveHornActive != cleanOut.tapL3Horn { liveHornActive = cleanOut.tapL3Horn }
            if liveRearAnchored != cleanOut.rearViewAnchored { liveRearAnchored = cleanOut.rearViewAnchored }
            if liveTailLockActive != (worldModelTookOver ? (abs(Int(rx)) >= 2500) : cleanOut.tailLockActive) {
                liveTailLockActive = worldModelTookOver ? (abs(Int(rx)) >= 2500) : cleanOut.tailLockActive
            }
            if liveTailLockRx != rx { liveTailLockRx = rx }
            if abs(liveMinimapArrowDeg - liveCV.purePursuitArrowDeg) >= 0.5 { liveMinimapArrowDeg = liveCV.purePursuitArrowDeg }
            if liveMinimapArrowDetected != liveCV.purePursuitArrowDetected { liveMinimapArrowDetected = liveCV.purePursuitArrowDetected }
            if cleanOut.isLockpicking && activeBranch != .reflexInterrupt {
                activeBranch = .reflexInterrupt
            }
            // Authoritative Intent Sync & Instant Rollback for `sell_car`:
            // Whenever CleanSellCar fails to board/steal or loses the car, IMMEDIATELY roll back Layer-A/Layer-B intent
            // to `D5_EXPLORE_MOVE / walk_explore` instead of leaving stale downstream driving/map intents active!
            let (syncedDomain, syncedIntent): (IntentDomain, AtomicIntentID) = {
                switch cleanOut.intentStage {
                case .exploreFindCar, .rescanNearbyCar:
                    return (.d3VehicleSell, .scanCarWaink)
                case .approachCarDoor:
                    return (.d3VehicleSell, .approachCarDoor)
                case .lockpickDoor:
                    return (.d3VehicleSell, .solveLockpick)
                case .hotwireStartEngine:
                    return (.d3VehicleSell, .enterVehicle)
                case .driveToShop:
                    if mapSearchState.isRunning || cleanOut.requestMapDropOff || !cleanSellCarController.hasMarkedSprayShop {
                        return (.d1MenuMap, .mapFindSprayChop)
                    }
                    let ocrAllClean = lastANE.allOCRTexts.joined(separator: " ")
                    let atSellShopNow = (filteredRobDistM ?? 9999.0) <= 35.0
                        || ocrAllClean.contains("出售載具") || ocrAllClean.contains("賣出")
                    return atSellShopNow ? (.d3VehicleSell, .sellCarChopshop) : (.d3VehicleSell, .follow)
                case .escapeMenu:
                    return (.d1MenuMap, .abortMenuEscape)
                }
            }()
            if activeLayerADomain != syncedDomain { activeLayerADomain = syncedDomain }
            if activeAtomicIntent != syncedIntent { activeAtomicIntent = syncedIntent }
            let effectiveStatusZh = worldModelTookOver ? lastWorldModelDriverOutput.explanationZh : cleanOut.statusZh
            if currentDecisionSource != effectiveStatusZh {
                currentDecisionSource = effectiveStatusZh
            }
            let nextCleanGate = worldModelTookOver
                ? "🧠 世界模型新駕駛專控（\(lastWorldModelDriverOutput.intentKey) • \(String(format: "%.1f", lastWorldModelDriverOutput.inferenceMs))ms）"
                : (cleanOut.isInVehicle
                    ? "🚗 CleanSellCar 專控載具（\(cleanOut.phase.rawValue)）"
                    : (cleanOut.isLockpicking ? "🔓 CleanSellCar 專控解鎖（\(cleanOut.phase.rawValue)）" : "🚶 CleanSellCar 專控步行（\(cleanOut.phase.rawValue)）"))
            if r2GateReason != nextCleanGate { r2GateReason = nextCleanGate }
            if r2GateBlocked != !cleanOut.isInVehicle { r2GateBlocked = !cleanOut.isInVehicle }
            if cleanOut.requestMapDropOff {
                if v2GoalMode == "city_cruise" {
                    let quadrants: [(Int16, Int16, String)] = [
                        (-22000, -20000, "西北遠距主幹道 (>1.5km)"),
                        (22000, -20000, "東北遠距主幹道 (>1.5km)"),
                        (22000, 18000, "東南遠距主幹道 (>1.5km)"),
                        (-22000, 18000, "西南遠距主幹道 (>1.5km)")
                    ]
                    let q = quadrants[Int(Date().timeIntervalSinceReferenceDate) % quadrants.count]
                    triggerCustomCityWaypoint(panX: q.0, panY: q.1, panSec: 2.2, label: q.2)
                    appendTimeline(source: "🗺️ [純路線] 自動設定遠距導航點", detail: "偵測到無青綠 GPS 導航線（或已抵達）→ 自動開啟地圖設定「\(q.2)」")
                } else {
                    startVLMMapSearch(query: "給點顏色噴漆店", autoCloseMap: true, resumeAIOnFinish: true)
                    appendTimeline(source: "🚗 [Clean] 自動標記最近噴漆修車廠", detail: "已發動駕車且 4s 無導航線 → 啟動 VLM 地圖搜尋最近「給點顏色噴漆店」（不糾結遠處蘭迪，完成後自動恢復 AI）")
                }
            }
        } else {
            lastCleanSellCarTickAt = nowTick
        }

        // C74: Non-intrusive automatic double-tap R3 camera recenter (works in BOTH `sell_car` and `city_cruise`,
        // strictly guarded against L3 horn overlap so L3+R3 never triggers Focus slow-mo!).
        // Disabled in `sell_car` / `city_cruise` where RX closed-loop tail-lock owns rear camera alignment
        // (live PS5 proved R3 double-tap does NOT recenter sideways camera!).
        if nowTick < autoRecenterR3Until && v2GoalMode != "sell_car" && v2GoalMode != "city_cruise" && (buttons & UInt32(CB_BTN_L3)) == 0 && isAIRunning && !isPausedForVLM && !isHumanTakingOver && !menuVLMOnlyNow && activeBranch != .menuOCR {
            buttons |= UInt32(CB_BTN_R3)
            currentKeys.insert("r3")
        }

        // --- HARD MENU-INTENT STICK/TRIGGER SILENCE (VLM-Only Menu Authority) ---
        // When intent/screen is in a Menu/Map/Store, zero ALL analog sticks & triggers from S0/Jev/CleanSellCar
        // so ONLY discrete button presses issued by VLM (or manual human remote input) reach the PS5!
        if menuVLMOnlyNow && isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow && !isSettingMapWaypoint {
            lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
            aiAnalogOutput = nil
            aiAnalogExpiresAt = .distantPast
            if currentDecisionSource.isEmpty || !currentDecisionSource.contains("VLM") {
                currentDecisionSource = "📋 選單意圖鎖定（僅 VLM 控制，已靜音其他 AI/S0/Jev 回饋）"
            }
        }

        // --- HIGHEST PRIORITY: Physical DualSense Controller Passthrough & Human Takeover ---
        let nowTs = now.timeIntervalSinceReferenceDate
        let pad = physicalGamepad.poll()
        latestHumanAction = ControllerActionSnapshot(
            connected: pad.connected,
            active: pad.isActive,
            keys: Array(pad.activeKeyNames),
            lx: pad.leftX,
            ly: pad.leftY,
            rx: pad.rightX,
            ry: pad.rightY,
            l2: pad.l2State,
            r2: pad.r2State
        )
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
        // Track GPS navigation habit + Mission Waypoint Arrival Detection (~2Hz throttled)
        if nowTs - lastGPSHabitTickTime >= 0.50 {
            let dtHabit = lastGPSHabitTickTime > 0 ? min(2.0, nowTs - lastGPSHabitTickTime) : 0.50
            lastGPSHabitTickTime = nowTs
            let routeVisibleNow = liveCV.gpsDetected || minimapHasDestination
            if hasActiveGPSRoute != routeVisibleNow { hasActiveGPSRoute = routeVisibleNow }

            if isAIRunning && isConnected && !isSettingMapWaypoint {
                if missionStartTime <= 0 { missionStartTime = nowTs }
                let elapsed = max(0.0, nowTs - missionStartTime)
                missionElapsedSeconds = elapsed

                if routeVisibleNow {
                    waypointRouteEverSeen = true
                    waypointMissingRouteTicks = 0
                    if minimapHasDestination {
                        waypointMinDestDist = min(waypointMinDestDist, minimapDestDistanceNorm)
                    }
                } else if waypointRouteEverSeen {
                    waypointMissingRouteTicks += 1
                }
                if latestSwiftS0MotionEnergy >= 0.015 {
                    waypointMoveSeconds += dtHabit
                }

                // Pure-Local Auto-Enter-Vehicle (L3): when on foot and YOLO spots a nearby vehicle,
                // walk directly toward the car door and tap Triangle (△) — NEVER interrupt active lockpicking!
                let isLockpickingNow = isQTEActive
                    || leftCrackingMode != .none
                    || rightCrackingMode != .none
                    || cachedVisionScene == "cracking_minigame"
                    || liveCV.redGlowRatio >= 0.012
                    || liveCV.squarePinkRatio >= 0.008
                let allowAutoBoardInCurriculum = (v2GoalMode != "sell_car" && v2GoalMode != "city_cruise") && !["L0a", "L0b", "L1a", "L1b", "L5"].contains(tuningState.curriculumLevel)
                if moduleToggles.enableAutoBoardVehicle && allowAutoBoardInCurriculum && isLiveControl && !isHumanTakingOver && !isLockpickingNow && !isConfirmedDriving && activeBranch == .onFootCV {
                    let s1SeesCarPrompt = (lastJev?.situationLabel.contains("互動提示") == true)
                        && (localMetaObservation.contains("車") || localMetaObservation.contains("貨車"))
                    let s2WantsBoard = system2State.shouldBoardNearbyCar
                    if let targetCar = lastANE.detectedObjects
                        .filter({
                            let lbl = $0.label.lowercased()
                            return (lbl == "car" || lbl == "truck" || lbl == "motorcycle")
                                && $0.confidence >= 0.45 && $0.w >= 0.10 && $0.y2 >= 0.52
                        })
                        .max(by: { ($0.w * $0.h) < ($1.w * $1.h) }) {
                        let carCenterX = targetCar.x + targetCar.w * 0.5
                        let offset = max(-1.0, min(1.0, (carCenterX - 0.5) * 2.0))
                        let steerX = Int16(max(-30000, min(30000, Int((offset * 28000.0).rounded()))))
                        let camRX = Int16(max(-22000, min(22000, Int((offset * 18000.0).rounded()))))
                        let closeEnoughToBoard = (targetCar.distanceTag == "NEAR") || (targetCar.w >= 0.22) || (targetCar.y2 >= 0.68) || s1SeesCarPrompt
                        aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                            r2State: 0, l2State: 0,
                            leftX: steerX, leftY: -30000,
                            rightX: camRX, rightY: 0,
                            buttons: closeEnoughToBoard ? [] : ["cross"],
                            pulseTimeout: 0.65, corneringCapped: false
                        )
                        aiAnalogExpiresAt = Date().addingTimeInterval(0.65)
                        if closeEnoughToBoard && (nowTs - lastAutoEnterCarTriangleTime) >= 8.5 {
                            lastAutoEnterCarTriangleTime = nowTs
                            activeKeyExpirations["triangle"] = Date().addingTimeInterval(0.24)
                            currentDecisionSource = "🚗 靠近 \(targetCar.label) → 按 △ 上車（9s 保護開鎖/上車動畫）"
                            appendTimeline(source: "🚗 自動上車", detail: "偵測 \(targetCar.label) (寬=\(Int(targetCar.w * 100))%, \(targetCar.distanceTag), S2=\(s2WantsBoard)) → 衝刺靠近並按 △ 上車")
                        }
                    } else if s1SeesCarPrompt && (nowTs - lastAutoEnterCarTriangleTime) >= 8.0 {
                        lastAutoEnterCarTriangleTime = nowTs
                        activeKeyExpirations["triangle"] = Date().addingTimeInterval(0.18)
                        currentDecisionSource = "🚗 S1 偵測車輛互動提示 → 按 △ 上車"
                        appendTimeline(source: "🚗 自動上車", detail: "S1 Jev+VLM 偵測車輛旁互動提示 → 按 △ 上車")
                    }
                }

                // Strict Arrival Detection (pure local — prevents 12-15s false arrivals from minimap flicker):
                // 1) Minimap destination marker shrinks within < 0.20 of player arrow for 1.5s (3 ticks), OR
                // 2) Route was active, player moved >= 10s, elapsed >= 20s, actually approached (< 0.35), and route stayed cleared >= 3.0s!
                let nearDestNow = minimapHasDestination && minimapDestDistanceNorm < 0.20
                if waypointRouteEverSeen && elapsed >= 12.0 && nearDestNow {
                    waypointNearTicks += 1
                } else {
                    waypointNearTicks = 0
                }
                let arrivedByProximity = waypointNearTicks >= 3
                let arrivedByRouteClear = waypointRouteEverSeen
                    && elapsed >= 20.0
                    && waypointMoveSeconds >= 10.0
                    && waypointMinDestDist < 0.35
                    && waypointMissingRouteTicks >= 6
                if arrivedByProximity || arrivedByRouteClear {
                    let doneName = currentMissionWaypointName
                    let secInt = Int(elapsed.rounded())
                    completedWaypoints.append("✅ \(doneName) (\(secInt)s)")
                    currentMissionIndex += 1
                    let total = Self.defaultMissionWaypoints.count
                    let nextWP = Self.defaultMissionWaypoints[currentMissionIndex % total]
                    currentMissionWaypointName = nextWP.name
                    missionStartTime = nowTs
                    missionElapsedSeconds = 0
                    waypointRouteEverSeen = false
                    waypointNearTicks = 0
                    waypointMoveSeconds = 0
                    waypointMinDestDist = 1.0
                    waypointMissingRouteTicks = 0
                    noGPSRouteSeconds = 0

                    // NEVER overwrite user's `shortTermGoal`! Autonomous loops may ONLY update `microGoal` (超短期意圖).
                    let isUsingDefaultWaypointGoal = shortTermGoal.contains("站點") || shortTermGoal.contains(doneName) || shortTermGoal.contains(nextWP.name)
                    if isUsingDefaultWaypointGoal {
                        microGoal = "已抵達「\(doneName)」，按 Touchpad 標記下一站「\(nextWP.name)」並最速前往"
                    }
                    appendTimeline(source: "🏁 抵達站點", detail: "✅ 已完成「\(doneName)」（耗時 \(secInt)s，累計 \(completedWaypoints.count) 站）→ 下一站「\(nextWP.name)」")
                    let allowsMapHabit = (tuningState.activeLevel == .l4FollowGPS8s)
                    if allowsMapHabit && autoWaypointHabitEnabled && isLiveControl && !isHumanTakingOver && !isQTEActive {
                        triggerAutoSetWaypoint(reason: "🏁 已抵達「\(doneName)」，自動設定下一站「\(nextWP.name)」")
                    }
                } else {
                    // NEVER overwrite user's `shortTermGoal`! Only update `microGoal` (意圖) when user is following the default waypoint tour.
                    let isUsingDefaultWaypointGoal = shortTermGoal.contains("站點") || shortTermGoal.contains(currentMissionWaypointName)
                    if isUsingDefaultWaypointGoal {
                        let hasNearbyCar = lastANE.detectedObjects.contains { $0.isVehicle && ($0.distanceTag == "NEAR" || $0.distanceTag == "MID") }
                        if isConfirmedDriving {
                            microGoal = "沿小地圖導航線高速開往「\(currentMissionWaypointName)」"
                        } else if hasNearbyCar {
                            microGoal = "靠近路邊車輛按 △ 上車，最速前往「\(currentMissionWaypointName)」"
                        } else if routeVisibleNow {
                            microGoal = "沿小地圖方向（\(minimapDestSummary)）衝刺前往「\(currentMissionWaypointName)」"
                        }
                    }
                }

                // --- TIMED VERIFIABLE CURRICULUM VERIFIER (L1 -> L2 -> L3 -> L4 -> L5) ---
                if curriculumLevelStartTime <= 0 { curriculumLevelStartTime = nowTs }
                let lvElapsed = max(0.0, nowTs - curriculumLevelStartTime)
                curriculumElapsedSeconds = lvElapsed

                let isMovingNow = latestSwiftS0MotionEnergy >= 0.015
                if isMovingNow { curriculumMoveSeconds += dtHabit }
                if isMovingNow && routeVisibleNow { curriculumRouteMoveSeconds += dtHabit }
                if isMovingNow && isConfirmedDriving { curriculumDrivingMoveSeconds += dtHabit }
                if lastANE.cvMode == "on_foot" && !isConfirmedDriving && activeBranch != .combat && (lastAppliedR2 > 0 || lastAppliedL2 > 0) {
                    curriculumOnFootR2Violations += 1
                }

                let lvTimeout: Double
                let lvTitle: String
                let lvPassed: Bool
                let lvProg: String
                switch curriculumLevel {
                case 1:
                    lvTimeout = 25.0
                    lvTitle = "🎯 L1 起步與安全移動（移動 ≥ 3s、零步行誤開槍）"
                    lvPassed = (curriculumMoveSeconds >= 3.0) && (curriculumOnFootR2Violations == 0)
                    lvProg = String(format: "移動 %.1f/3.0s • 誤開槍 %d • 剩餘 %.0fs", curriculumMoveSeconds, curriculumOnFootR2Violations, max(0, lvTimeout - lvElapsed))
                case 2:
                    lvTimeout = 60.0
                    lvTitle = "🗺️ L2 地圖標記並沿導航前進（導航移動 ≥ 8s）"
                    lvPassed = waypointRouteEverSeen && (curriculumRouteMoveSeconds >= 8.0)
                    lvProg = String(format: "導航=%@ • 沿線移動 %.1f/8.0s • 剩餘 %.0fs", waypointRouteEverSeen ? "有" : "無", curriculumRouteMoveSeconds, max(0, lvTimeout - lvElapsed))
                case 3:
                    lvTimeout = 120.0
                    lvTitle = "🚗 L3 找到車輛上車並安全行駛 ≥ 10s"
                    lvPassed = (curriculumDrivingMoveSeconds >= 10.0)
                    lvProg = String(format: "駕駛移動 %.1f/10.0s • 剩餘 %.0fs", curriculumDrivingMoveSeconds, max(0, lvTimeout - lvElapsed))
                case 4:
                    lvTimeout = 180.0
                    lvTitle = "🏁 L4 抵達第一個指定地圖站點"
                    lvPassed = (completedWaypoints.count >= 1)
                    lvProg = String(format: "已抵達 %d/1 站 • 剩餘 %.0fs", completedWaypoints.count, max(0, lvTimeout - lvElapsed))
                default:
                    lvTimeout = 300.0
                    lvTitle = "🏆 L5 連續巡迴抵達 3 個指定地圖站點"
                    lvPassed = (completedWaypoints.count >= 3)
                    lvProg = String(format: "已抵達 %d/3 站 • 剩餘 %.0fs", completedWaypoints.count, max(0, lvTimeout - lvElapsed))
                }
                curriculumTimeoutSeconds = lvTimeout
                if curriculumTitle != lvTitle { curriculumTitle = lvTitle }
                curriculumProgressText = lvProg

                if lvPassed && !(curriculumLevel == 5 && curriculumPassedHistory.contains(where: { $0.contains("L5 通過") })) {
                    let doneTag = "✅ L\(curriculumLevel) 通過（耗時 \(Int(lvElapsed.rounded()))s）：\(lvTitle)"
                    curriculumPassedHistory.append(doneTag)
                    appendTimeline(source: "🎓 目標達成", detail: "\(doneTag) → 自動升級至 L\(min(5, curriculumLevel + 1))！")
                    if curriculumLevel < 5 {
                        curriculumLevel += 1
                    }
                    curriculumLevelStartTime = nowTs
                    curriculumElapsedSeconds = 0
                    curriculumMoveSeconds = 0
                    curriculumRouteMoveSeconds = 0
                    curriculumDrivingMoveSeconds = 0
                    curriculumOnFootR2Violations = 0
                    curriculumLastFailureReport = ""
                } else if lvElapsed >= lvTimeout {
                    let report = "⚠️ L\(curriculumLevel) 逾時（\(Int(lvElapsed))s/\(Int(lvTimeout))s）| 進度=\(lvProg) | cv=\(lastANE.cvMode) branch=\(activeBranch.rawValue) s0=\(swiftS0Mode) L=(\(lastAppliedLX),\(lastAppliedLY)) R2=\(lastAppliedR2) jev=\(localJevHealthStatus)"
                    curriculumLastFailureReport = report
                    appendTimeline(source: "🛠️ 逾時重試", detail: "\(report) → 記錄除錯並保持 AI 持續遊玩！")
                    curriculumLevelStartTime = nowTs
                    curriculumElapsedSeconds = 0
                    curriculumMoveSeconds = 0
                    curriculumRouteMoveSeconds = 0
                    curriculumDrivingMoveSeconds = 0
                    curriculumOnFootR2Violations = 0
                    if curriculumAutoPauseOnFail {
                        currentDecisionSource = "🛑 目標逾時自動暫停除錯（L\(curriculumLevel)）"
                        stopAI()
                    }
                }
            }

            let inBoardingFocus = (nowTs - lastAutoEnterCarTriangleTime) < 15.0
            let isLockpickingFocus = isQTEActive
                || leftCrackingMode != .none
                || rightCrackingMode != .none
                || cachedVisionScene == "cracking_minigame"
                || liveCV.redGlowRatio >= 0.010
                || liveCV.squarePinkRatio >= 0.008
            let hasNearbyTargetCar = !isConfirmedDriving && lastANE.detectedObjects.contains {
                $0.isVehicle && $0.confidence >= 0.42 && ($0.distanceTag == "NEAR" || $0.distanceTag == "MID") && $0.w >= 0.14
            }
            if routeVisibleNow || !isConnected || isHumanTakingOver || isQTEActive || isSettingMapWaypoint
                || isLockpickingFocus || inBoardingFocus || hasNearbyTargetCar
                || liveCV.topRightWantedStars >= 1 || activeBranch == .combat || activeBranch == .menuOCR || activeBranch == .cutsceneDialogue {
                noGPSRouteSeconds = 0.0
            } else {
                noGPSRouteSeconds += dtHabit
                let allowsMapHabit = (tuningState.activeLevel == .l4FollowGPS8s)
                if allowsMapHabit && autoWaypointHabitEnabled && isAIRunning && isLiveControl
                    && noGPSRouteSeconds >= 14.0
                    && (nowTs - lastAutoWaypointTriggerTime) >= 45.0 {
                    triggerAutoSetWaypoint(reason: "尚無導航線（\(Int(noGPSRouteSeconds))s），自動標記站點「\(currentMissionWaypointName)」")
                }
            }
        }
        if pad.connected && pad.isActive {
            lastHumanActiveTime = nowTs
            if !isHumanTakingOver {
                isHumanTakingOver = true
                currentDecisionSource = "🎮 實體手把接管（\(pad.controllerName)）"
            }
            // Keep DepthAnythingV2 + BEV v4 alive whenever the player is actively controlling the DualSense!
            if isConnected && moduleToggles.enableDepthAnything {
                decoder.setAIExtractionEnabled(true)
                if !anePerceptor.hasDepthModel {
                    anePerceptor.ensureModelsLoadedAsync(
                        loadDepth: moduleToggles.enableDepthAnything,
                        loadYolo: moduleToggles.enableYOLO
                    ) { [weak self] in
                        Task { @MainActor in self?.refreshLocalModelStatus() }
                    }
                }
                if aneLoopTask == nil {
                    aneLoopTask = Task { [weak self] in
                        await self?.runANEPerceptionLoop()
                    }
                }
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
                    speedProxy: currentPixelDiff,
                    humanKeys: Array(currentKeys).sorted(),
                    aiPredicted: shadowPredictedAction,
                    shadowDiff: lastShadowDiff,
                    jevRoute: lastJev?.routeChoice,
                    jevActivity: lastJev?.activityChoice
                )
                let cnt = datasetRecorder.currentFrameCount
                // Throttle SwiftUI @Published counter updates to ~10 Hz so UI never lags during 50 FPS recording!
                if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                    recordingFrameCount = cnt
                    recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
                }
            }
            // Manual-stop only: NEVER auto-stop recording when the player pauses controller input.
            // Recording continues until the user explicitly clicks Stop (or presses DualSense Share/Create).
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
            if abs(Int(lx)) > 1000 || abs(Int(ly)) > 1000 {
                computeProfiler.tickBlock("out_lstick")
            }
            if abs(Int(rx)) > 1000 || abs(Int(ry)) > 1000 {
                computeProfiler.tickBlock("out_rstick")
            }
            if r2 > 5 || l2 > 5 {
                computeProfiler.tickBlock("out_triggers")
            }
            if buttons != 0 {
                computeProfiler.tickBlock("out_buttons")
            }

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

        if lastAppliedR2 != Int(r2) { lastAppliedR2 = Int(r2) }
        if lastAppliedL2 != Int(l2) { lastAppliedL2 = Int(l2) }
        if abs(lastAppliedLX - Int(lx)) > 400 || (lx == 0 && lastAppliedLX != 0) { lastAppliedLX = Int(lx) }
        if abs(lastAppliedLY - Int(ly)) > 400 || (ly == 0 && lastAppliedLY != 0) { lastAppliedLY = Int(ly) }

        // --- 60Hz EVENT-DRIVEN INTENT & ACTION-CHANGE CAUSAL DEBUG TRACE (`logs/intent_trace_*.jsonl`) ---
        if isAIRunning && !isHumanTakingOver {
            let liveCVTr = decoder.latestDirectCV()
            let txNow = "R2=\(r2) L2=\(l2) L=(\(lx),\(ly)) R=(\(rx),\(ry)) btn=\(Array(currentKeys).sorted().joined(separator: "+"))"
            let effCompCard = !liveCVTr.compassCardinal.isEmpty ? liveCVTr.compassCardinal : lastANE.compassCardinal
            let actionDisplay = isQTEActive ? qteStatusText : (isWatchdogUnstuckActive ? watchdogMessage : currentDecisionSource)
            let snap = IntentSensorSnapshot(
                depthL: Int((lastANE.depthAvailable ? lastANE.depthLeftOpen : liveCVTr.forwardLeftOpen) * 100.0),
                depthC: Int((lastANE.depthAvailable ? lastANE.depthCenterOpen : liveCVTr.forwardCenterOpen) * 100.0),
                depthR: Int((lastANE.depthAvailable ? lastANE.depthRightOpen : liveCVTr.forwardRightOpen) * 100.0),
                wantedStars: hudPerception.wantedStars,
                starState: hudPerception.starState.rawValue,
                heatFlags: hudPerception.heat.activeSummaryZh,
                inMinimapRedZone: hudPerception.inMinimapRedZone,
                compassHeadingDeg: (liveCVTr.compassHeadingDeg * 10.0).rounded() / 10.0,
                compassCardinal: effCompCard,
                gpsDistanceMeters: ((lastANE.gpsDistanceMeters ?? -1.0) * 10.0).rounded() / 10.0,
                pixelDiff: (max(currentPixelDiff, liveCVTr.pixelDiff) * 10000.0).rounded() / 10000.0,
                redGlowRatio: (liveCVTr.redGlowRatio * 10000.0).rounded() / 10000.0,
                squarePinkRatio: (liveCVTr.squarePinkRatio * 10000.0).rounded() / 10000.0,
                qteType: isQTEActive ? activeQTEType : "none",
                confirmedDriving: vehicleEval.confirmedDriving,
                vehicleScore: (vehicleEval.score * 100.0).rounded() / 100.0,
                r2GateReason: r2GateReason,
                txSummary: txNow
            )
            if let ev = intentTracer.recordIfChanged(
                nowTs: nowTick,
                domain: activeLayerADomain.rawValue,
                intent: activeAtomicIntent.rawValue,
                branch: activeBranch.rawValue,
                action: actionDisplay,
                gate: activeTriggerGateProfile.rawValue,
                overrideReason: invariantOverrideReason,
                isQTEActive: isQTEActive,
                qteStatus: qteStatusText,
                isWatchdogActive: isWatchdogUnstuckActive,
                watchdogReason: watchdogMessage,
                isSettingMapWaypoint: isSettingMapWaypoint,
                branchSummary: activeBranchOutputSummary,
                sensors: snap
            ) {
                recentIntentEvents.insert(ev, at: 0)
                if recentIntentEvents.count > 120 {
                    recentIntentEvents.removeLast(recentIntentEvents.count - 120)
                }
            }
        }

        if activeKeys != currentKeys { activeKeys = currentKeys }
        if abs(leftStickX - normLX) > 0.04 || (lx == 0 && leftStickX != 0) { leftStickX = normLX }
        if abs(leftStickY - normLY) > 0.04 || (ly == 0 && leftStickY != 0) { leftStickY = normLY }
        if abs(rightStickX - normRX) > 0.04 || (rx == 0 && rightStickX != 0) { rightStickX = normRX }
        if abs(rightStickY - normRY) > 0.04 || (ry == 0 && rightStickY != 0) { rightStickY = normRY }
    }

    /// Zero-copy Apple Neural Engine (ANE) loop running directly on `CVPixelBuffer` (~25–30 FPS):
    /// - Character Centering (VNDetectHumanRectanglesRequest)
    /// - On-Screen Button Prompt OCR (VNRecognizeTextRequest) -> Jev goal-consistency check
    /// - 3D Road Depth (DepthAnythingV2SmallF16 CoreML on M4 ANE)
    @Published public var isDebugPreviewActive: Bool = false

    public func setDebugPreviewActive(_ active: Bool) {
        isDebugPreviewActive = active
        if active && isConnected && enginePreset != .localWorldModelV2 && aneLoopTask == nil {
            aneLoopTask = Task { [weak self] in
                await self?.runANEPerceptionLoop()
            }
        } else if !active && !isAIRunning && !isShadowPredictionEnabled {
            aneLoopTask?.cancel()
            aneLoopTask = nil
        }
    }

    /// Opens the GTA 6 PS5 Map (`Touchpad`), pans the cursor smoothly toward an exploration direction,
    /// places a Cyan GPS Waypoint (`Cross`), and returns to gameplay (`Circle`).
    public func triggerAutoSetWaypoint(
        reason: String = "手動開地圖設導航點",
        panDurationSec: Double = 0.55,
        customPan: (Int16, Int16, String)? = nil
    ) {
        guard isConnected, !isSettingMapWaypoint else { return }
        lastAutoWaypointTriggerTime = Date().timeIntervalSinceReferenceDate
        noGPSRouteSeconds = 0.0
        isSettingMapWaypoint = true
        appendTimeline(source: "🗺️ 設導航點", detail: reason)
        currentDecisionSource = "🗺️ 自動開地圖設導航點..."

        let wpList = Self.defaultMissionWaypoints
        let activeWP = wpList[currentMissionIndex % wpList.count]
        let pick: (Int16, Int16, String) = customPan ?? (activeWP.panX, activeWP.panY, activeWP.name)
        currentMissionWaypointName = pick.2
        waypointDirectionIndex = currentMissionIndex

        waypointMacroTask?.cancel()
        waypointMacroTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.setManualLeftStick(x: 0, y: 0, active: false)
                self.isSettingMapWaypoint = false
                self.waypointMacroTask = nil
            }
            // Step 1: Neutralize throttle/sticks briefly
            self.aiAnalogOutput = nil
            self.aiAnalogExpiresAt = .distantPast
            self.activeKeyExpirations.removeAll()
            self.syncControllerPacket60Hz()
            try? await Task.sleep(nanoseconds: 250_000_000)
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 2: Tap Touchpad to open GTA 6 Map
            self.pressManual("touchpad", duration: 0.18)
            try? await Task.sleep(nanoseconds: 950_000_000)
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 3: Optional map zoom-out (L2) for >1-mile far waypoints, then pan cursor with Left Stick!
            let clampedPan = max(0.35, min(4.5, panDurationSec))
            if clampedPan >= 1.65 {
                let zoomSec = 0.65
                self.aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 230,
                    leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                    buttons: [], pulseTimeout: zoomSec, corneringCapped: false
                )
                self.aiAnalogExpiresAt = Date().addingTimeInterval(zoomSec)
                self.syncControllerPacket60Hz()
                try? await Task.sleep(nanoseconds: UInt64((zoomSec + 0.12) * 1_000_000_000))
                self.aiAnalogOutput = nil
                self.aiAnalogExpiresAt = .distantPast
                self.syncControllerPacket60Hz()
                guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }
            }
            let panXNorm = max(-1.0, min(1.0, Double(pick.0) / 32767.0))
            let panYNorm = max(-1.0, min(1.0, Double(pick.1) / 32767.0))
            self.setManualLeftStick(x: panXNorm, y: panYNorm, active: true)
            try? await Task.sleep(nanoseconds: UInt64((clampedPan + 0.08) * 1_000_000_000))
            self.setManualLeftStick(x: 0, y: 0, active: false)
            self.aiAnalogOutput = nil
            self.aiAnalogExpiresAt = .distantPast
            self.syncControllerPacket60Hz()
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 4: Tap Cross (✕) to drop GPS Waypoint
            self.pressManual("cross", duration: 0.18)
            try? await Task.sleep(nanoseconds: 450_000_000)
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 5: Tap Circle (○) to close Map and return to gameplay (double-check OCR to guarantee closure!)
            self.pressManual("circle", duration: 0.20)
            try? await Task.sleep(nanoseconds: 550_000_000)
            let stillOnMap = self.lastANE.allOCRTexts.joined(separator: " ").contains("地圖")
                || self.lastANE.allOCRTexts.joined(separator: " ").contains("設定目的地")
            if stillOnMap, !Task.isCancelled, self.isConnected, !self.isHumanTakingOver {
                self.pressManual("circle", duration: 0.22)
                try? await Task.sleep(nanoseconds: 450_000_000)
            }
            self.appendTimeline(source: "🗺️ 設導航點", detail: "✅ 已設定「\(pick.2)」導航點並返回遊戲")
        }
    }

    /// Opens PS5 Map and drops a FAR (>1.2 km) GPS waypoint on Vice City's main road grid (without flying off into ocean!) for G10.
    public func triggerFarCruiseWaypoint() {
        triggerAutoSetWaypoint(
            reason: "🗺️ G10 長程巡航：開地圖設定 >1.5 公里遠距主幹道導航點",
            panDurationSec: 1.15,
            customPan: (20000, -18000, "遠距跨區主幹道（>1.5km）")
        )
    }

    /// Opens PS5 Map and drops a custom-direction >1-mile waypoint for 10× City Cruise runs.
    public func triggerCustomCityWaypoint(panX: Int16, panY: Int16, panSec: Double, label: String) {
        triggerAutoSetWaypoint(
            reason: "🗺️ 城市巡航：開地圖設定「\(label)」導航點",
            panDurationSec: panSec,
            customPan: (panX, panY, label)
        )
    }

    /// Opens PS5 Map and drops a GPS waypoint strictly OPPOSITE the police blue/red search zone (G07).
    public func triggerPoliceEscapeWaypoint() {
        let cv = decoder.latestDirectCV()
        let escX: Int16 = (cv.policeCentroidX >= 0) ? -20000 : 20000
        let escY: Int16 = (cv.policeCentroidY >= 0) ? -18000 : 18000
        triggerAutoSetWaypoint(
            reason: "🚨 G07 通緝脫逃：開地圖設定遠離警車藍紅圈的安全導航點",
            panDurationSec: 0.95,
            customPan: (escX, escY, "遠離藍圈安全撤離點")
        )
    }

    // MARK: - VLM Menu Text & Store Icon Catalog Builder + Slow VLM Map Searcher

    public var menuCatalogFileURL: URL {
        URL(fileURLWithPath: resolvedProjectDir())
            .appendingPathComponent("data", isDirectory: true)
            .appendingPathComponent("gta6_menu_shop_catalog.json")
    }

    public func stopReturnToGTA6() {
        guardianTask?.cancel()
        guardianTask = nil
        isReturningToGTA6 = false
    }

    private func queryVLMReturnGTA6(
        cgImage: CGImage,
        stepIndex: Int,
        lastAction: String,
        ocrLines: [String]
    ) async -> PS5GuardianVLMResponse? {
        guard let jpeg = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.72),
              let url = URL(string: "http://127.0.0.1:8787/v1/vlm_return_gta6") else { return nil }
        let modelID = isLocalMetaVLMEnabled ? localMetaVLMModelID : Self.defaultLocalMetaVLMModelID
        let bodyObj: [String: Any] = [
            "image_b64": jpeg.base64EncodedString(),
            "step_index": stepIndex,
            "last_action": lastAction,
            "ocr_lines": Array(ocrLines.prefix(28)),
            "model_id": modelID
        ]
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 30.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                return try? JSONDecoder().decode(PS5GuardianVLMResponse.self, from: data)
            }
        } catch {}
        return nil
    }

    /// Dedicated Layer-0 Autonomous Recovery Loop ("想辦法進去 GTA 6"):
    /// Continuously reads PS5 screen via Apple Vision OCR + Local Qwen2.5-VL-3B (`/v1/vlm_return_gta6`),
    /// backs out of PS5 Trophies/Store/News/Control Center, locates Grand Theft Auto VI on PS5 Home,
    /// launches/resumes GTA 6, and exits cleanly once 2 consecutive frames confirm live GTA 6 gameplay!
    public func startReturnToGTA6(maxSteps: Int = 22, resumeAIAfter: Bool = false) {
        guard isConnected else { return }
        guardianTask?.cancel()
        let wasAIRunning = isAIRunning
        if isAIRunning { stopAI(cancelMapSearch: false) }

        isReturningToGTA6 = true
        guardianSucceeded = false
        guardianStepCount = 0
        guardianSteps = []
        guardianLastAction = "init"
        guardianReasonZh = "🛡️ 啟動「自動重返 GTA 6 遊戲畫面」專屬守護迴圈..."
        currentDecisionSource = guardianReasonZh
        appendTimeline(source: "🛡️ 重返GTA6", detail: "開始自主診斷 PS5 畫面並導航回 GTA 6 遊戲世界（最多 \(maxSteps) 步）")

        guardianTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if !self.isAIRunning { self.decoder.setAIExtractionEnabled(false) }
                self.isReturningToGTA6 = false
                self.guardianTask = nil
                if (resumeAIAfter || wasAIRunning) && self.guardianSucceeded && !self.isAIRunning {
                    self.startAI()
                }
            }
            self.decoder.setAIExtractionEnabled(true)
            _ = await self.ensureLocalJevOnline()

            let t0 = Date().timeIntervalSinceReferenceDate
            var lastDomain: PS5ScreenDomain = .unknown
            var consecutiveSameDomain = 0
            var homeRightScans = 0
            var gameplayConfirmCount = 0
            var lastAct = ""

            for step in 1...max(4, maxSteps) {
                if Task.isCancelled { return }
                self.guardianStepCount = step

                guard let cg = await self.captureCrispMenuCGImage() else {
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    continue
                }
                let ocrPack = await Task.detached(priority: .userInitiated) {
                    NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cg)
                }.value
                let ocrLines = ocrPack.lines
                let liveCVNow = self.decoder.latestDirectCV()
                let hasHUDNow = (liveCVNow.topLeftHealthBars >= 0)
                    || (liveCVNow.minimapRoadCenter >= 0.10 || liveCVNow.minimapRoadLeft >= 0.10)
                    || ocrLines.contains(where: { $0.contains("英尺") || $0.contains("英里") })

                let vlm = await self.queryVLMReturnGTA6(
                    cgImage: cg,
                    stepIndex: step,
                    lastAction: lastAct,
                    ocrLines: ocrLines
                )

                let quickDom = PS5GameSessionGuardianEngine.detectDomainFromOCR(
                    ocrLines: ocrLines,
                    topRightTexts: [],
                    hasGameplayHUD: hasHUDNow
                )
                let curDom = quickDom != .unknown ? quickDom : (vlm.flatMap { PS5ScreenDomain(rawValue: $0.screen_type) } ?? .unknown)
                if curDom == lastDomain {
                    consecutiveSameDomain += 1
                } else {
                    consecutiveSameDomain = 0
                    lastDomain = curDom
                }

                let decision = PS5GameSessionGuardianEngine.decideNextStep(
                    ocrLines: ocrLines,
                    topRightTexts: [],
                    hasGameplayHUD: hasHUDNow,
                    vlm: vlm,
                    stepIndex: step,
                    consecutiveSameDomain: consecutiveSameDomain,
                    homeRightScans: homeRightScans
                )

                self.guardianScreenDomain = decision.domain.rawValue
                self.guardianLastAction = decision.action
                self.guardianReasonZh = decision.reasonZh
                self.currentDecisionSource = "🛡️ 重返GTA6[\(step)]: \(decision.reasonZh)"
                let rec = PS5GuardianStepRecord(
                    id: step,
                    tSec: ((Date().timeIntervalSinceReferenceDate - t0) * 10.0).rounded() / 10.0,
                    domain: decision.domain.rawValue,
                    vlmScreen: vlm?.screen_type ?? "none",
                    action: decision.action,
                    reasonZh: decision.reasonZh,
                    latencyMs: vlm?.latency_ms ?? 0
                )
                self.guardianSteps.append(rec)
                self.appendTimeline(source: "🛡️ 重返GTA6", detail: "[\(step)] \(decision.domain.displayZh) → \(decision.action)｜\(decision.reasonZh)")
                lastAct = decision.action

                if decision.confirmedGameplay {
                    gameplayConfirmCount += 1
                    if gameplayConfirmCount >= 2 {
                        self.guardianSucceeded = true
                        self.guardianReasonZh = "✅ 已成功重返 GTA 6 即時遊戲畫面（共 \(step) 步）！"
                        self.currentDecisionSource = self.guardianReasonZh
                        self.appendTimeline(source: "🛡️ 重返GTA6", detail: self.guardianReasonZh)
                        return
                    }
                    try? await Task.sleep(nanoseconds: 700_000_000)
                    continue
                } else {
                    gameplayConfirmCount = 0
                }

                if decision.domain == .ps5Home && decision.action == "dpad_right" {
                    homeRightScans += 1
                } else if decision.domain != .ps5Home {
                    homeRightScans = 0
                }

                // Execute the exact PS5 button cleanly
                switch decision.action {
                case "circle":
                    self.pressManual("circle", duration: 0.25)
                case "cross":
                    self.pressManual("cross", duration: 0.28)
                case "ps":
                    self.pressManual("ps", duration: 0.24)
                case "options":
                    self.pressManual("options", duration: 0.36)
                case "dpad_up":
                    self.pressManual("dpad_up", duration: 0.20)
                case "dpad_down":
                    self.pressManual("dpad_down", duration: 0.20)
                case "dpad_left":
                    self.pressManual("dpad_left", duration: 0.20)
                case "dpad_right":
                    self.pressManual("dpad_right", duration: 0.20)
                case "wait":
                    break
                default:
                    self.pressManual("circle", duration: 0.25)
                }

                // Wait for PS5 OS animation / game resume transition before next visual verification
                let waitNs: UInt64 = (decision.action == "cross" || decision.action == "ps" || decision.action == "wait")
                    ? 2_200_000_000
                    : 1_350_000_000
                try? await Task.sleep(nanoseconds: waitNs)
            }
            self.guardianReasonZh = "⚠️ 重返 GTA 6 達步數上限（\(maxSteps) 步），最後畫面：\(lastDomain.displayZh)"
            self.appendTimeline(source: "🛡️ 重返GTA6", detail: self.guardianReasonZh)
        }
    }

    public func resetActionIntentChainForNewRun(newGoalMode: String? = nil) {
        if let gm = newGoalMode {
            v2GoalMode = gm
        }
        let projectRootForIntent = decisionTraceLogger.logsDirectoryURL.deletingLastPathComponent()
        intentTraceLogPath = intentTracer.startNewSession(baseDir: projectRootForIntent)
        recentIntentEvents = []
        sellCarR1Scanner.reset()
        carTrappedTracker.reset()
        robGPSFilter.reset()
        if !(v2GoalMode == "city_cruise" && cleanSellCarController.phase == .driveToDropOff) {
            cleanSellCarController.reset()
        }
        lastCleanSellCarTickAt = 0
        lastSellCarDropOffMapAt = 0
        let initialIntent: AtomicIntentID = (v2GoalMode == "sell_car") ? .scanCarWaink : ((v2GoalMode == "rob_store") ? .mapFindStore : .walkExplore)
        activeAtomicIntent = initialIntent
    }

    public func resetCashGoal(targetUSD: Int = 1000) {
        cashTargetDeltaUSD = max(100, targetUSD)
        cashStartUSD = cashCurrentUSD >= 0 ? cashCurrentUSD : -1
        vlmRobberyLocation = "outside"
        vlmRobberyAction = "none"
        vlmRobberyButton = "none"
        vlmRobberySteerX = 0.0
        vlmRobberyReasonZh = ""
        vlmRobberyUpdatedAt = 0
        lastCashPeekAt = 0
        robBug2Tracker.reset()
        robGPSFilter.reset()
        robDepthAvoider.reset()
        sellCarR1Scanner.reset()
        carTrappedTracker.reset()
        robGPSFilter.reset()
        cleanSellCarController.reset()
        lastCleanSellCarTickAt = 0
        lastSellCarDropOffMapAt = 0
        resetActionIntentChainForNewRun()
        lastRobArrivalExitAt = 0
        appendTimeline(source: "💵 賺錢目標", detail: "啟動自主賺錢目標：目標淨賺 $\(cashTargetDeltaUSD)（目前基準=\(cashStartUSD >= 0 ? "$\(cashStartUSD)" : "偵測中")）")
        if isConnected {
            pressManual("dpad_down", duration: 0.16)
        }
    }

    private func triggerVLMRobberyStepAsync() {
        guard !isPollingVLMRobbery, isConnected else { return }
        isPollingVLMRobbery = true
        vlmRobberyUpdatedAt = Date().timeIntervalSinceReferenceDate
        let earned = cashEarnedUSD
        let target = cashTargetDeltaUSD
        let distM = lastANE.gpsDistanceMeters ?? -1.0
        let stars = hudWantedStars
        let ocr = lastANE.allOCRTexts
        let goal = shortTermGoal
        let modelID = isLocalMetaVLMEnabled ? localMetaVLMModelID : Self.defaultLocalMetaVLMModelID

        Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.isPollingVLMRobbery = false }
            guard let cg = await self.captureCrispMenuCGImage(),
                  let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 640, quality: 0.72),
                  let url = URL(string: "http://127.0.0.1:8787/v1/vlm_robbery_step") else { return }
            let bodyObj: [String: Any] = [
                "image_b64": jpeg.base64EncodedString(),
                "mission_target": goal,
                "earned_usd": earned,
                "target_usd": target,
                "distance_m": distM,
                "wanted_stars": stars,
                "ocr_lines": ocr,
                "model_id": modelID
            ]
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.timeoutInterval = 20.0
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode == 200,
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    self.vlmRobberyLocation = (obj["location"] as? String) ?? "outside"
                    self.vlmRobberyAction = (obj["action"] as? String) ?? "turn_scan"
                    self.vlmRobberyButton = (obj["button"] as? String) ?? "none"
                    self.vlmRobberySteerX = (obj["steer_x"] as? Double) ?? 0.0
                    self.vlmRobberyReasonZh = (obj["reason_zh"] as? String) ?? ""
                    self.vlmRobberyUpdatedAt = Date().timeIntervalSinceReferenceDate
                    self.appendTimeline(source: "💰 VLM搶劫", detail: "[\(self.vlmRobberyLocation)] \(self.vlmRobberyAction)(\(self.vlmRobberyButton), sx=\(String(format: "%+.2f", self.vlmRobberySteerX)))｜\(self.vlmRobberyReasonZh)")
                }
            } catch {}
        }
    }

    public func stopVLMMapSearch() {
        mapSearchTask?.cancel()
        mapSearchTask = nil
        if mapSearchState.isRunning {
            mapSearchState.isRunning = false
            mapSearchState.phase = VLMMapSearchPhase.idle.rawValue
            mapSearchState.phaseZh = "已手動停止"
            mapSearchState.resultSummary = "⏹ 已停止 VLM 選單搜尋／掃描"
            appendTimeline(source: "🗺️ VLM選單", detail: "⏹ 已手動停止 VLM 選單搜尋")
        }
    }

    /// Runs inline Apple Vision OCR (Traditional Chinese + English) AND scans the bright white GTA 6 selection bar
    /// on the left map sidebar (`x=0.055..0.255`) to identify the EXACT highlighted item + whether focus is on the 9-icon rail!
    private nonisolated static func recognizeMenuOCRAndHighlight(cgImage: CGImage) -> (lines: [String], highlightedItem: String, focusOnRail: Bool?) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.recognitionLanguages = ["zh-Hant", "zh-Hans", "en-US"]
        req.usesLanguageCorrection = true
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([req])
        let obs = req.results ?? []
        var lines: [String] = []
        lines.reserveCapacity(obs.count)
        for o in obs {
            if let s = o.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                lines.append(s)
            }
        }

        // Scan bright white horizontal selection bar on the left sidebar (top-down CGImage coordinates)
        let w = cgImage.width
        let h = cgImage.height
        guard w >= 120, h >= 80,
              let ctx = CGContext(
                data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else {
            return (lines, "", nil)
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let raw = ctx.data else { return (lines, "", nil) }
        let ptr = raw.assumingMemoryBound(to: UInt8.self)
        let bpr = w * 4

        let itemX0 = Int(Double(w) * 0.060)
        let itemX1 = Int(Double(w) * 0.250)
        let yStart = Int(Double(h) * 0.085)
        let yEnd = Int(Double(h) * 0.900)
        var bestRowY = -1
        var bestRowBrightRatio = 0.0
        for py in stride(from: yStart, to: yEnd, by: 2) {
            var bright = 0
            var total = 0
            for px in stride(from: itemX0, to: itemX1, by: 3) {
                let off = py * bpr + px * 4
                let r = Int(ptr[off]), g = Int(ptr[off + 1]), b = Int(ptr[off + 2])
                let luma = (r * 30 + g * 59 + b * 11) / 100
                if luma >= 155 { bright += 1 }
                total += 1
            }
            let ratio = total > 0 ? Double(bright) / Double(total) : 0.0
            if ratio > bestRowBrightRatio {
                bestRowBrightRatio = ratio
                bestRowY = py
            }
        }

        // Vision boundingBox uses bottom-left origin (y=0 bottom, y=1 top) -> convert top-down py!
        if bestRowBrightRatio >= 0.48 && bestRowY >= 0 {
            let visionCenterY = 1.0 - (Double(bestRowY) / Double(h))
            var bestText = ""
            var bestDist = 0.045
            for o in obs {
                let box = o.boundingBox
                // Must lie inside left sidebar text column (x <= 0.28)
                guard box.minX >= 0.02 && box.minX <= 0.26 else { continue }
                let dist = abs(Double(box.midY) - visionCenterY)
                if dist < bestDist, let s = o.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                    bestDist = dist
                    bestText = s
                }
            }
            return (lines, bestText, false)
        }
        // No bright white selection bar in the item column -> if sidebar is expanded, focus is on the narrow left 9-icon rail!
        let joined = lines.joined(separator: " ")
        let expanded = joined.contains("關閉選單") || joined.contains("風格") || joined.contains("載具") || joined.contains("武裝國度")
        return (lines, "", expanded ? true : nil)
    }

    private nonisolated static func encodeSidebar2xJPEG(cgImage: CGImage) -> Data? {
        let w = cgImage.width
        let h = cgImage.height
        let cropW = max(96, Int(Double(w) * 0.34))
        guard let cropped = cgImage.cropping(to: CGRect(x: 0, y: 0, width: cropW, height: h)) else { return nil }
        let outW = cropW * 2
        let outH = h * 2
        guard let ctx = CGContext(
            data: nil, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: outW, height: outH))
        guard let up = ctx.makeImage() else { return nil }
        return try? FrameCapturer.encodeJPEG(image: up, maxDimension: 960, quality: 0.85)
    }

    /// Saves a cropped PNG of the left map sidebar (icons + labels) into `data/shop_icons/<filename>`.
    private nonisolated static func saveSidebarIconCrop(cgImage: CGImage, to url: URL) -> Bool {
        let w = cgImage.width
        let h = cgImage.height
        let cropRect = CGRect(x: 0, y: 0, width: max(64, Int(Double(w) * 0.30)), height: h)
        guard let cropped = cgImage.cropping(to: cropRect) else { return false }
        let rep = NSBitmapImageRep(cgImage: cropped)
        guard let png = rep.representation(using: .png, properties: [:]) else { return false }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        do {
            try png.write(to: url, options: .atomic)
            return true
        } catch {
            return false
        }
    }

    /// Captures a guaranteed-FRESH full-resolution live CGImage from PS5 Chiaki decoder (never returns a stale cached frame).
    private func captureCrispMenuCGImage() async -> CGImage? {
        decoder.setAIExtractionEnabled(true)
        decoder.touchWebFrameLease(seconds: 30.0)
        let staleID = decoder.latestCGImage().map(ObjectIdentifier.init)
        for _ in 0..<15 {
            try? await Task.sleep(nanoseconds: 80_000_000)
            if let cg = decoder.latestCGImage() {
                if staleID == nil || ObjectIdentifier(cg) != staleID {
                    return cg
                }
            }
        }
        return decoder.latestCGImage()
    }

    /// Calls `POST http://127.0.0.1:8787/v1/vlm_map_search_step` on the local MLX VLM (`Qwen2.5-VL-3B-Instruct-6bit`).
    private func queryVLMMapSearchStep(
        cgImage: CGImage,
        target: ResolvedMapTarget,
        phase: VLMMapSearchPhase,
        stepIndex: Int,
        ocrLines: [String],
        useSidebar2x: Bool = false
    ) async -> VLMMapSearchStepResult? {
        let jpegOpt: Data? = useSidebar2x
            ? (Self.encodeSidebar2xJPEG(cgImage: cgImage) ?? (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.80)))
            : (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.80))
        guard let jpeg = jpegOpt,
              let url = URL(string: "http://127.0.0.1:8787/v1/vlm_map_search_step") else { return nil }
        let modelID = isLocalMetaVLMEnabled ? localMetaVLMModelID : Self.defaultLocalMetaVLMModelID
        let bodyObj: [String: Any] = [
            "image_b64": jpeg.base64EncodedString(),
            "target_query": target.rawQuery,
            "resolved_category": target.categoryTitleZh,
            "resolved_item": target.itemNameZh,
            "aliases": target.aliases,
            "phase": phase.rawValue,
            "step_index": stepIndex,
            "ocr_lines": ocrLines,
            "model_id": modelID
        ]
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 35.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                return try? JSONDecoder().decode(VLMMapSearchStepResult.self, from: data)
            }
        } catch {}
        return nil
    }

    /// Calls `POST http://127.0.0.1:8787/v1/vlm_extract_menu_catalog` on the local MLX VLM.
    private func queryVLMExtractCatalog(
        cgImage: CGImage,
        contextHint: String,
        ocrLines: [String],
        useSidebar2x: Bool = true
    ) async -> VLMMenuCatalogExtraction? {
        let jpegOpt: Data? = useSidebar2x
            ? (Self.encodeSidebar2xJPEG(cgImage: cgImage) ?? (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.82)))
            : (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.82))
        guard let jpeg = jpegOpt,
              let url = URL(string: "http://127.0.0.1:8787/v1/vlm_extract_menu_catalog") else { return nil }
        let modelID = isLocalMetaVLMEnabled ? localMetaVLMModelID : Self.defaultLocalMetaVLMModelID
        let bodyObj: [String: Any] = [
            "image_b64": jpeg.base64EncodedString(),
            "context_hint": contextHint,
            "ocr_lines": ocrLines,
            "model_id": modelID
        ]
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 40.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                return try? JSONDecoder().decode(VLMMenuCatalogExtraction.self, from: data)
            }
        } catch {}
        return nil
    }

    /// Opens the GTA 6 map menu and SLOWLY searches step-by-step with Local VLM (`Qwen2.5-VL-3B`) + Vision OCR
    /// until the requested target store/POI (e.g. "理髮廳" -> 風格 -> 美髮和美容) is marked as GPS destination!
    public func startVLMMapSearch(query: String, autoCloseMap: Bool = true, resumeAIOnFinish: Bool = false) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, isConnected else { return }
        mapSearchTask?.cancel()
        let wasCleanDrivingBeforeMap = (v2GoalMode == "sell_car"
            && (cleanSellCarController.phase == .driveToDropOff || cleanSellCarController.phase == .startEngine))
        let shouldAutoResumeAI = resumeAIOnFinish && isAIRunning
        if isAIRunning { stopAI(cancelMapSearch: false) }

        let target = menuShopCatalog.resolveQuery(trimmed)
        var st = VLMMapSearchProgress()
        st.isRunning = true
        st.mode = "search"
        st.targetQuery = trimmed
        st.resolvedLabel = target.displayLabelZh
        st.phase = VLMMapSearchPhase.openingPauseMenu.rawValue
        st.phaseZh = "啟動本地 VLM 準備搜尋"
        st.maxSteps = 34
        st.resultSummary = "⏳ 正在啟動本地 VLM 並慢速搜尋「\(target.displayLabelZh)」..."
        mapSearchState = st
        appendTimeline(source: "🗺️ VLM搜尋", detail: "啟動慢速選單搜尋「\(trimmed)」→ 對照圖鑑 \(target.displayLabelZh)")

        mapSearchTask = Task { @MainActor [weak self] in
            guard let self else { return }
            var detectedUnsellableVehicle = false
            defer {
                self.mapSearchState.isRunning = false
                self.mapSearchTask = nil
                let stampNow = Date().timeIntervalSinceReferenceDate
                if shouldAutoResumeAI && !Task.isCancelled && self.isConnected && !self.isAIRunning {
                    if detectedUnsellableVehicle {
                        self.appendTimeline(source: "🚫 自動換車", detail: "噴漆店回報「沒有興趣」→ 自動重啟 AI 並立刻下車改偷可賣轎車/休旅車")
                        self.startAI(skipPauseToPlan: true)
                        if self.enginePreset == .localWorldModelV2 {
                            self.worldModelV3.notifyUnsellableVehicle(nowTs: stampNow)
                        } else {
                            self.cleanSellCarController.abandonUnsellableVehicle(nowTs: stampNow)
                        }
                    } else {
                        self.appendTimeline(source: "🚀 自動恢復 AI", detail: "地圖標記「\(target.displayLabelZh)」完成 → 自動重啟 AI 執行駕駛任務（180s 內不重開地圖）")
                        self.startAI(skipPauseToPlan: true, preserveIntentStage: true)
                        // MUST set cooldown & advance Stage 4 -> Stage 5 AFTER startAI() while preserving stage audit history!
                        self.lastSellCarDropOffMapAt = stampNow
                        if self.enginePreset == .localWorldModelV2 {
                            self.worldModelV3.notifySprayShopMarked(nowTs: stampNow)
                        } else if wasCleanDrivingBeforeMap {
                            self.cleanSellCarController.resumeDrivingAfterMap(
                                nowTs: stampNow,
                                waypointConfirmed: self.mapSearchState.waypointConfirmed
                            )
                        }
                    }
                } else {
                    self.lastSellCarDropOffMapAt = stampNow
                    if !self.isAIRunning {
                        self.decoder.setAIExtractionEnabled(false)
                    }
                }
            }
            self.decoder.setAIExtractionEnabled(true)
            let online = await self.ensureLocalJevOnline()
            if !online {
                self.mapSearchState.phase = VLMMapSearchPhase.failed.rawValue
                self.mapSearchState.phaseZh = VLMMapSearchPhase.failed.labelZh
                self.mapSearchState.resultSummary = "❌ 本地 VLM 伺服器（127.0.0.1:8787）無法啟動"
                return
            }

            let t0 = Date().timeIntervalSinceReferenceDate
            var phase: VLMMapSearchPhase = .openingPauseMenu
            var inRailMode = true
            var enteredBranchList = false
            var waypointPressedCount = 0
            var lastActionWasOptions = false
            var lastKnownRailIndex: Int? = nil

            for step in 1...34 {
                if Task.isCancelled { return }
                self.mapSearchState.stepCount = step
                self.mapSearchState.phase = phase.rawValue
                self.mapSearchState.phaseZh = phase.labelZh

                guard let cg = await self.captureCrispMenuCGImage() else {
                    self.mapSearchState.resultSummary = "⚠️ 無法取得 PS5 即時畫面"
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    continue
                }
                let ocrPack = await Task.detached(priority: .userInitiated) {
                    NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cg)
                }.value
                let ocrLines = ocrPack.lines
                let ocrJoined = ocrLines.joined(separator: " ")
                let looksMapNow = ocrJoined.contains("設定目的地") || ocrJoined.contains("移除目的地")
                    || ocrJoined.contains("重新置中") || ocrJoined.contains("關閉選單")
                    || ocrJoined.contains("2D 視角") || ocrJoined.contains("傑森與露西亞")
                let looksPauseNow = (
                    ["地圖", "遊戲", "商店", "協助", "攝影工坊", "設定"].contains(where: { ocrJoined.contains($0) })
                    || (ocrJoined.contains("選擇") && ocrJoined.contains("返回"))
                ) && !looksMapNow
                let looksPhoneNow = (ocrJoined.contains("小提醒") || ocrJoined.contains("則通知") || ocrJoined.lowercased().contains("rydeme")) && !looksMapNow && !looksPauseNow

                // Fast Pay 'n' Spray Sellability & Personal-Vehicle Gate (proven in v49c, v50b & C59):
                // If Pay 'n' Spray map popup says "沒有興趣" OR names Jason's/Lucia's personal vehicle ("菲斯特艾斯創"),
                // IMMEDIATELY abort marking, close map, and eject to steal a street car instead!
                let isPersonalOnMapPopup = CleanSellCarController.isPersonalVehicle(ocrLines)
                if trimmed.contains("噴漆") && looksMapNow && (ocrJoined.contains("沒有興趣") || isPersonalOnMapPopup) && !detectedUnsellableVehicle {
                    detectedUnsellableVehicle = true
                    phase = .closingMap
                    self.appendTimeline(
                        source: isPersonalOnMapPopup ? "🚫 嚴禁賣個人車" : "🚫 賣車快篩",
                        detail: isPersonalOnMapPopup
                            ? "噴漆店彈窗顯示個人載具（菲斯特艾斯創）→ 嚴禁賣自己的車！立即按 ○ 關閉地圖下車換偷路邊街車！"
                            : "噴漆店彈窗顯示「沒有興趣」（非可收購載具）→ 立即按 ○ 關閉地圖換偷轎車/休旅車！"
                    )
                }
                if detectedUnsellableVehicle {
                    if !looksMapNow && !looksPauseNow {
                        self.mapSearchState.resultSummary = "🚫 噴漆店對此車沒有興趣 → 已返回遊戲準備換車"
                        return
                    }
                    self.pressManual("circle", duration: 0.24)
                    lastActionWasOptions = false
                    try? await Task.sleep(nanoseconds: 1_100_000_000)
                    continue
                }

                // Skip 3B VLM inference on pure gameplay/phone frames OR when Vision OCR already has crisp
                // category + white-bar highlighted item during list scrolling (cuts map search from 85s -> ~20s!).
                // NEVER skip VLM right after pressing OPTIONS (prevents open/close pause toggle loop if OCR misses faint text!).
                let ocrCatNow = self.menuShopCatalog.matchCategoryIndex(vlmTitle: "", ocrLines: ocrLines)
                // Fast collapsed-rail stepping (Run 1 #196 fix): when sidebar collapsed back to the 9-icon rail
                // and we already know `lastKnownRailIndex != target.categoryIndex`, step at 0.45s/click with 0 VLM calls!
                let fastCollapsedRailStep = looksMapNow
                    && !ocrJoined.contains("關閉選單")
                    && ocrCatNow == nil
                    && inRailMode
                    && lastKnownRailIndex != nil
                    && target.categoryIndex != nil
                    && lastKnownRailIndex != target.categoryIndex
                let fastOCRListScroll = looksMapNow
                    && phase == .selectingItem
                    && ocrJoined.contains("關閉選單")
                    && ocrCatNow != nil
                    && !ocrPack.highlightedItem.isEmpty
                    && !VLMMapSearchDecisionEngine.matchesTarget(ocrPack.highlightedItem, target: target)
                let vlm: VLMMapSearchStepResult
                if fastCollapsedRailStep {
                    vlm = VLMMapSearchStepResult(
                        screenType: "map_menu",
                        sidebarExpanded: false,
                        reasonZh: "收合圖示列極速步進 [\(lastKnownRailIndex!)] → [\(target.categoryIndex!)]（零 VLM 延遲）"
                    )
                } else if fastOCRListScroll, let catNow = ocrCatNow {
                    vlm = VLMMapSearchStepResult(
                        screenType: "map_menu",
                        sidebarExpanded: true,
                        categoryTitle: catNow.titleZh,
                        highlightedItem: ocrPack.highlightedItem,
                        reasonZh: "Vision OCR 高速捲動清單（\(catNow.titleZh)／\(ocrPack.highlightedItem)）"
                    )
                } else if looksMapNow || looksPauseNow || lastActionWasOptions {
                    vlm = await self.queryVLMMapSearchStep(
                        cgImage: cg,
                        target: target,
                        phase: phase,
                        stepIndex: step,
                        ocrLines: ocrLines,
                        useSidebar2x: looksMapNow && (ocrJoined.contains("關閉選單") || !ocrPack.highlightedItem.isEmpty)
                    ) ?? VLMMapSearchStepResult(
                        screenType: looksMapNow ? "map_menu" : "pause_menu",
                        sidebarExpanded: ocrJoined.contains("關閉選單"),
                        categoryTitle: self.menuShopCatalog.matchCategoryIndex(vlmTitle: "", ocrLines: ocrLines)?.titleZh ?? "",
                        highlightedItem: ocrPack.highlightedItem,
                        reasonZh: "VLM 逾時，以 Vision OCR 輔助推進"
                    )
                } else {
                    vlm = VLMMapSearchStepResult(
                        screenType: looksPhoneNow ? "phone_menu" : "gameplay",
                        reasonZh: looksPhoneNow ? "OCR 偵測手機介面，按 ○ 收起" : "OCR 確認遊戲畫面，按 OPTIONS 開啟選單"
                    )
                }

                let dec = VLMMapSearchDecisionEngine.decideNextStep(
                    catalog: self.menuShopCatalog,
                    target: target,
                    vlm: vlm,
                    ocrLines: ocrLines,
                    currentPhase: phase,
                    inRailMode: inRailMode,
                    enteredBranchList: enteredBranchList,
                    waypointPressedCount: waypointPressedCount,
                    autoCloseMap: autoCloseMap,
                    highlightedOCR: ocrPack.highlightedItem,
                    detectedFocusOnRail: fastCollapsedRailStep ? true : ocrPack.focusOnRail,
                    lastKnownRailIndex: lastKnownRailIndex
                )

                let el = ((Date().timeIntervalSinceReferenceDate - t0) * 10.0).rounded() / 10.0
                let shownCat = self.menuShopCatalog.matchCategoryIndex(vlmTitle: vlm.categoryTitle, ocrLines: ocrLines)?.titleZh ?? vlm.categoryTitle
                let shownHL = !ocrPack.highlightedItem.isEmpty ? ocrPack.highlightedItem : vlm.highlightedItem
                let rec = VLMMapSearchStepRecord(
                    id: step,
                    elapsedSec: el,
                    phase: dec.nextPhase.rawValue,
                    screenType: looksMapNow ? "map_menu" : (looksPauseNow ? "pause_menu" : (looksPhoneNow ? "phone_menu" : "gameplay")),
                    categoryTitle: shownCat,
                    highlightedItem: shownHL,
                    action: dec.action,
                    reasonZh: dec.reasonZh,
                    latencyMs: vlm.latencyMs
                )
                self.mapSearchState.steps.append(rec)
                if self.mapSearchState.steps.count > 40 { self.mapSearchState.steps.removeFirst() }
                self.mapSearchState.lastVLMObservation = "[\(rec.screenType)] 分類=\(shownCat.isEmpty ? "-" : shownCat) 反白=\(shownHL.isEmpty ? "-" : shownHL) \(vlm.popupTitle) \(vlm.popupDistance)"
                self.mapSearchState.lastAction = dec.action
                self.mapSearchState.phase = dec.nextPhase.rawValue
                self.mapSearchState.phaseZh = dec.nextPhase.labelZh
                if vlm.waypointConfirmed || ocrJoined.contains("移除目的地") {
                    self.mapSearchState.waypointConfirmed = true
                }
                self.appendTimeline(source: "🗺️ VLM搜尋#\(step)", detail: "\(dec.action.uppercased())｜\(dec.reasonZh)（\(Int(vlm.latencyMs))ms）")

                if dec.done {
                    self.mapSearchState.waypointConfirmed = dec.succeeded || self.mapSearchState.waypointConfirmed
                    self.mapSearchState.resultSummary = dec.reasonZh
                    return
                }

                phase = dec.nextPhase
                inRailMode = dec.inRailMode
                enteredBranchList = dec.enteredBranchList
                lastKnownRailIndex = dec.updatedRailIndex
                if dec.action == "cross" && (dec.nextPhase == .verifyingWaypoint) {
                    waypointPressedCount += 1
                }

                if dec.action != "wait" && dec.action != "none" {
                    let holdDur: Double = (dec.action == "options") ? 0.36 : ((dec.action == "cross" || dec.action == "circle") ? 0.24 : 0.18)
                    self.pressManual(dec.action, duration: holdDur)
                }
                lastActionWasOptions = (dec.action == "options")
                // Deliberately wait for menu animation & map pan to settle (0.45s for collapsed-rail rapid steps, 0.55s for fast OCR scroll!)
                let settleNs: UInt64 = fastCollapsedRailStep
                    ? 450_000_000
                    : (fastOCRListScroll
                        ? 550_000_000
                        : ((dec.action == "options" || dec.action == "cross" || dec.action == "circle") ? 1_450_000_000 : 900_000_000))
                try? await Task.sleep(nanoseconds: settleNs)
            }

            self.mapSearchState.phase = VLMMapSearchPhase.failed.rawValue
            self.mapSearchState.phaseZh = VLMMapSearchPhase.failed.labelZh
            self.mapSearchState.resultSummary = "⚠️ 達上限 28 步尚未完成標記，請檢視步驟紀錄"
        }
    }

    /// Uses Local VLM (`Qwen2.5-VL-3B`) + Vision OCR to scan the GTA 6 Pause Menu and ALL 9 Map Categories live,
    /// cropping real store icon rails into `data/shop_icons/` and persisting `data/gta6_menu_shop_catalog.json`.
    public func startVLMMenuCatalogScan() {
        guard isConnected else { return }
        mapSearchTask?.cancel()
        if isAIRunning { stopAI(cancelMapSearch: false) }

        var st = VLMMapSearchProgress()
        st.isRunning = true
        st.mode = "catalog_scan"
        st.targetQuery = "建立所有選單文字與商店標誌圖鑑"
        st.resolvedLabel = "📚 全 9 大分類 VLM 視覺掃描建檔"
        st.phase = VLMMapSearchPhase.openingPauseMenu.rawValue
        st.phaseZh = "啟動 VLM 建檔中"
        st.maxSteps = 14
        st.resultSummary = "⏳ 正在啟動本地 VLM 掃描 GTA 6 暫停選單與 9 大地圖商店分類..."
        mapSearchState = st
        appendTimeline(source: "📚 VLM圖鑑", detail: "啟動全選單文字與 9 大分類商店標誌 VLM 建檔掃描")

        mapSearchTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if !self.isAIRunning { self.decoder.setAIExtractionEnabled(false) }
                self.mapSearchState.isRunning = false
                self.mapSearchTask = nil
            }
            self.decoder.setAIExtractionEnabled(true)
            let online = await self.ensureLocalJevOnline()
            if !online {
                self.mapSearchState.phase = VLMMapSearchPhase.failed.rawValue
                self.mapSearchState.resultSummary = "❌ 本地 VLM 伺服器未啟動"
                return
            }

            let t0 = Date().timeIntervalSinceReferenceDate
            let iconsDir = URL(fileURLWithPath: self.resolvedProjectDir())
                .appendingPathComponent("data", isDirectory: true)
                .appendingPathComponent("shop_icons", isDirectory: true)
            let activeModel = self.isLocalMetaVLMEnabled ? self.localMetaVLMModelID : Self.defaultLocalMetaVLMModelID
            var totalMerged = 0
            var stepNum = 0

            @MainActor func logStep(phase: String, cat: String, hl: String, action: String, reason: String, ms: Double) {
                stepNum += 1
                self.mapSearchState.stepCount = stepNum
                let el = ((Date().timeIntervalSinceReferenceDate - t0) * 10.0).rounded() / 10.0
                self.mapSearchState.steps.append(VLMMapSearchStepRecord(
                    id: stepNum, elapsedSec: el, phase: phase, screenType: "map_menu",
                    categoryTitle: cat, highlightedItem: hl, action: action, reasonZh: reason, latencyMs: ms
                ))
                self.mapSearchState.lastVLMObservation = "分類=\(cat)｜\(reason)"
                self.mapSearchState.lastAction = action
                self.appendTimeline(source: "📚 VLM圖鑑#\(stepNum)", detail: reason)
            }

            // 1. Ensure Pause Menu is open (use 0.36s hold for PS5 OPTIONS, verify via OCR before proceeding!)
            for _ in 0..<3 {
                if let cgCur = await self.captureCrispMenuCGImage() {
                    let ocr = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cgCur).lines }.value
                    let joined = ocr.joined(separator: " ")
                    if joined.contains("設定目的地") || joined.contains("移除目的地") || joined.contains("重新置中") || joined.contains("關閉選單") {
                        break // Already on map screen!
                    }
                    if ["地圖", "遊戲", "商店", "協助", "攝影工坊", "設定"].filter({ joined.contains($0) }).count >= 2 {
                        let ext = await self.queryVLMExtractCatalog(cgImage: cgCur, contextHint: "GTA 6 暫停主選單（地圖/遊戲/商店/協助/攝影工坊/設定）", ocrLines: ocr, useSidebar2x: true)
                        let cropURL = iconsDir.appendingPathComponent("pause_menu.png")
                        _ = await Task.detached { NativePS5StudioModel.saveSidebarIconCrop(cgImage: cgCur, to: cropURL) }.value
                        logStep(
                            phase: "pause_menu", cat: "暫停主選單", hl: ext?.highlightedItem ?? "地圖", action: "cross",
                            reason: "擷取暫停選單 \(ext?.items.count ?? 6) 項（OCR: \(ocr.prefix(6).joined(separator: "、"))）",
                            ms: ext?.latencyMs ?? 0
                        )
                        break
                    }
                }
                self.pressManual("options", duration: 0.36)
                try? await Task.sleep(nanoseconds: 1_550_000_000)
            }

            // 2. Enter Map -> Expand left sidebar -> Return to left 9-icon rail so dpad_down previews every category!
            if let cgCheck = await self.captureCrispMenuCGImage() {
                let ocrCheck = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cgCheck).lines }.value
                let jCheck = ocrCheck.joined(separator: " ")
                if !jCheck.contains("設定目的地") && !jCheck.contains("移除目的地") && !jCheck.contains("重新置中") && !jCheck.contains("關閉選單") {
                    self.pressManual("cross", duration: 0.24)
                    try? await Task.sleep(nanoseconds: 1_650_000_000)
                }
            }
            if let cgMap = await self.captureCrispMenuCGImage() {
                let ocrMap = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cgMap).lines }.value
                if !ocrMap.joined(separator: " ").contains("關閉選單") {
                    self.pressManual("dpad_right", duration: 0.18)
                    try? await Task.sleep(nanoseconds: 1_050_000_000)
                }
            }
            // Return cursor to left 9-category icon rail (sidebar stays expanded!)
            self.pressManual("dpad_left", duration: 0.18)
            try? await Task.sleep(nanoseconds: 900_000_000)

            // 3. Sweep all 9 categories cyclically, running 2x-cropped VLM + OCR + cropping icon rail for each!
            var visitedCats = Set<Int>()
            for idx in 0..<9 {
                if Task.isCancelled { return }
                if let cg = await self.captureCrispMenuCGImage() {
                    let ocrPack = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cg) }.value
                    let ocr = ocrPack.lines
                    let ext = await self.queryVLMExtractCatalog(
                        cgImage: cg,
                        contextHint: "GTA 6 大地圖左側 9 大分類清單（第 \(idx + 1)/9 類）",
                        ocrLines: ocr,
                        useSidebar2x: true
                    )
                    let matched = self.menuShopCatalog.matchCategoryIndex(vlmTitle: ext?.categoryTitle ?? "", ocrLines: ocr)
                    let catIdx = matched?.index ?? idx
                    let catTitle = matched?.titleZh ?? (ext?.categoryTitle ?? "分類\(idx)")
                    visitedCats.insert(catIdx)

                    let cropName = "cat_\(catIdx)_\(catTitle).png"
                    let cropURL = iconsDir.appendingPathComponent(cropName)
                    let saved = await Task.detached { NativePS5StudioModel.saveSidebarIconCrop(cgImage: cg, to: cropURL) }.value
                    if let ext {
                        totalMerged += self.menuShopCatalog.mergeVLMExtraction(
                            ext,
                            ocrLines: ocr,
                            iconCropPath: saved ? "data/shop_icons/\(cropName)" : "",
                            vlmModel: activeModel
                        )
                    }
                    logStep(
                        phase: "catalog_scan", cat: catTitle, hl: !ocrPack.highlightedItem.isEmpty ? ocrPack.highlightedItem : (ext?.highlightedItem ?? ""),
                        action: idx < 8 ? "dpad_down" : "circle",
                        reason: "VLM 建檔「\(catTitle)」：擷取 \(ext?.items.count ?? 0) 個項目與圖示描述（\(Int(ext?.latencyMs ?? 0))ms）",
                        ms: ext?.latencyMs ?? 0
                    )
                }
                if idx < 8 {
                    self.pressManual("dpad_down", duration: 0.18)
                    try? await Task.sleep(nanoseconds: 900_000_000)
                }
            }

            // 4. Save updated JSON catalog and cleanly exit back to gameplay!
            try? self.menuShopCatalog.save(to: self.menuCatalogFileURL)
            self.pressManual("circle", duration: 0.24)
            try? await Task.sleep(nanoseconds: 1_100_000_000)
            self.pressManual("circle", duration: 0.24)
            try? await Task.sleep(nanoseconds: 1_100_000_000)

            self.mapSearchState.phase = VLMMapSearchPhase.succeeded.rawValue
            self.mapSearchState.phaseZh = "✅ 圖鑑建檔完成"
            self.mapSearchState.resultSummary = "✅ VLM 已掃描 \(visitedCats.count)/9 大分類、更新 \(totalMerged) 筆商店圖示與選單文字並存入 data/gta6_menu_shop_catalog.json（共 \(self.menuShopCatalog.totalShopEntries) 筆）"
            self.appendTimeline(source: "📚 VLM圖鑑", detail: self.mapSearchState.resultSummary)
        }
    }

    public func setShadowPredictionEnabled(_ enabled: Bool) {
        isShadowPredictionEnabled = enabled
        if enabled && isConnected {
            if aneLoopTask == nil {
                aneLoopTask = Task { [weak self] in
                    await self?.runANEPerceptionLoop()
                }
            }
            ensureShadowPredictionRunning()
        } else if !enabled {
            shadowPredictionTask?.cancel()
            shadowPredictionTask = nil
            shadowStatusText = "已暫停"
            if !isAIRunning && !isDebugPreviewActive {
                aneLoopTask?.cancel()
                aneLoopTask = nil
            }
        }
    }

    public func openCausalEvalReport() {
        let htmlURL = decisionTraceLogger.logsDirectoryURL.appendingPathComponent("causal_eval_report.html")
        if FileManager.default.fileExists(atPath: htmlURL.path) {
            NSWorkspace.shared.open(htmlURL)
        } else {
            NSWorkspace.shared.open(decisionTraceLogger.logsDirectoryURL)
        }
    }

    /// Runs the offline Causal World-Model Evaluation & Continuous Optimization loop
    /// (`eval_studio/run_causal_eval.py --all --optimize`) across all recorded PS5 datasets
    /// and reference videos, hot-reloads the promoted `s0_swift_model.json` into `SwiftSystem0Engine`,
    /// and opens the interactive 4-frame HTML visual debug report.
    public func runOfflineCausalOptimization(openReportWhenDone: Bool = true) {
        guard !isRunningCausalEval else { return }
        isRunningCausalEval = true
        causalEvalStatus = "🔬 因果評測 & 優化中..."
        appendTimeline(source: "🔬 因果優化", detail: "啟動全影片 t-k..t → t+1/t+H 因果評測與參數優化迴圈")

        let projectRoot = decisionTraceLogger.logsDirectoryURL.deletingLastPathComponent()
        let venvPython = projectRoot.appendingPathComponent("local_d1/.venv/bin/python").path
        let pythonPath = FileManager.default.fileExists(atPath: venvPython) ? venvPython : "/usr/bin/python3"
        let s0URL = URL(fileURLWithPath: datasetsDirectoryPath).appendingPathComponent("s0_swift_model.json")

        Task.detached(priority: .utility) { [weak self] in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: pythonPath)
            proc.currentDirectoryURL = projectRoot
            let fm = FileManager.default
            let rootEvalDir = projectRoot.appendingPathComponent("eval_studio", isDirectory: true)
            let archivedEvalDir = projectRoot.appendingPathComponent("archive/eval_studio", isDirectory: true)
            if !fm.fileExists(atPath: rootEvalDir.path) && fm.fileExists(atPath: archivedEvalDir.path) {
                var env = ProcessInfo.processInfo.environment
                let archiveDir = projectRoot.appendingPathComponent("archive", isDirectory: true).path
                env["PYTHONPATH"] = env["PYTHONPATH"].map { "\(archiveDir):\($0)" } ?? archiveDir
                proc.environment = env
            }
            proc.arguments = ["-m", "eval_studio.run_causal_eval", "--all", "--optimize", "--rounds", "80", "--max-frames", "65"]
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            var outputText = ""
            var exitCode: Int32 = -1
            do {
                try proc.run()
                proc.waitUntilExit()
                exitCode = proc.terminationStatus
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                outputText = String(data: data, encoding: .utf8) ?? ""
            } catch {
                outputText = error.localizedDescription
            }

            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isRunningCausalEval = false
                if exitCode == 0 {
                    _ = self.swiftS0Engine.loadArtifact(from: s0URL)
                    let optLine = outputText
                        .components(separatedBy: .newlines)
                        .first(where: { $0.contains("Optimized Composite:") }) ?? "評測完成"
                    self.causalEvalStatus = "✅ \(optLine.replacingOccurrences(of: "Optimized Composite:", with: "因果分:"))"
                    self.appendTimeline(source: "🔬 因果優化", detail: "\(self.causalEvalStatus)（已熱重載 S0 模型）")
                    if openReportWhenDone {
                        self.openCausalEvalReport()
                    }
                } else {
                    self.causalEvalStatus = "⚠️ 因果評測失敗 (exit \(exitCode))"
                    self.appendTimeline(source: "🔬 因果優化", detail: "失敗: \(outputText.suffix(120))")
                }
            }
        }
    }

    public func resetShadowStats() {
        shadowSampleCount = 0
        shadowMatchSum = 0.0
        shadowAverageMatchPct = 100.0
        shadowDivergenceCounts.removeAll()
        shadowTopDivergences = []
        lastShadowDiff = nil
    }

    public func ensureShadowPredictionRunning() {
        guard isConnected && isShadowPredictionEnabled else { return }
        if decisionTraceFilePath.isEmpty {
            decisionTraceFilePath = decisionTraceLogger.sessionFileURL.path
        }
        if shadowPredictionTask == nil {
            shadowPredictionTask = Task { [weak self] in
                await self?.runShadowPredictionLoop()
            }
        }
    }

    /// Writes a full end-to-end decision tree trace record into `logs/decision_trace_<session>.jsonl`
    /// and updates `logs/latest.jsonl` symlink for instant anomaly auditing.
    private func recordDecisionTreeTrace(
        mode: String,
        aiAction: ControllerActionSnapshot,
        jevMeta: JevDecisionMetadata?,
        r2SafetyBlocked: Bool,
        qteTriggered: Bool,
        shadowDiff: ShadowActionDiff? = nil
    ) {
        if decisionTraceFilePath.isEmpty {
            decisionTraceFilePath = decisionTraceLogger.sessionFileURL.path
        }
        let ane = lastANE
        let cv = decoder.latestDirectCV()
        let acoustic = audioPlayer.latestAcousticAlert()
        let acousticStr = acoustic.promptSummary

        let objs: [TraceObjectSummary] = ane.detectedObjects.prefix(8).map {
            TraceObjectSummary(
                label: $0.label,
                confidence: (Double($0.confidence) * 1000).rounded() / 1000,
                distanceTag: $0.distanceTag,
                x: (Double($0.x) * 1000).rounded() / 1000,
                y: (Double($0.y) * 1000).rounded() / 1000,
                w: (Double($0.w) * 1000).rounded() / 1000,
                h: (Double($0.h) * 1000).rounded() / 1000
            )
        }

        var probs: [String: [String: Double]] = [:]
        if let meta = jevMeta {
            if !meta.moveProbabilities.isEmpty { probs["move"] = meta.moveProbabilities }
            if !meta.buttonProbabilities.isEmpty { probs["button"] = meta.buttonProbabilities }
            probs["conf"] = [
                "route": meta.routeConfidence,
                "activity": meta.activityConfidence,
                "throttle": meta.throttleConfidence,
                "steer": meta.steerConfidence,
                "obstacle": meta.obstacleConfidence
            ]
        }
        let seqNum = decisionTraceLogger.nextSeq()
        let tsISO = decisionTraceLogger.currentTimestampISO()
        var savedFramePath: String? = nil
        if isDebugPreviewActive,
           let cg = decoder.latestCGImage(),
           let jpg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 480, quality: 0.60) {
            savedFramePath = decisionTraceLogger.saveAlignedFrame(jpg, seq: seqNum)
        }

        // Capture ALL System 0 (S0) output parameters for full auditability (<0.18ms pure Swift)
        @inline(__always) func r3(_ v: Double) -> Double { (v * 1000.0).rounded() / 1000.0 }
        @inline(__always) func r3f(_ v: Float) -> Double { (Double(v) * 1000.0).rounded() / 1000.0 }
        let pidSnap = minimapPID.step(cv: cv, dt: 0.033)
        let s0Pair: (SwiftSceneState, SwiftS0Output)
        if !isPureTrainingMode && moduleToggles.enableSwiftS0 && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled), let pb = decoder.latestPixelBuffer() {
            s0Pair = swiftS0Engine.step(pixelBuffer: pb, dt: 0.033)
        } else {
            s0Pair = (SwiftSceneState.empty, SwiftS0Output())
        }
        let s0State = s0Pair.0
        let s0Out = s0Pair.1
        let s0Snapshot = System0ParametersSnapshot(
            cvGpsDetected: cv.gpsDetected,
            cvNearOffset: r3(cv.nearOffset),
            cvFarOffset: r3(cv.farOffset),
            cvCurvature: r3(cv.curvature),
            cvBestOpenDirection: cv.bestOpenDirection,
            cvPoliceAlert: cv.policeAlert,
            cvRedGlowRatio: r3(cv.redGlowRatio),
            cvSquarePinkRatio: r3(cv.squarePinkRatio),
            cvHealthPct: Double(cv.topLeftHealthPct),
            cvStaminaPct: Double(cv.topLeftStaminaPct),
            cvWantedStars: cv.topRightWantedStars,
            cvEdgeThreat: cv.edgeThreatDirection,
            pidSteer: r3(pidSnap.pidSteer),
            pidR2Throttle: Int(pidSnap.r2Throttle),
            pidL2Brake: Int(pidSnap.l2Brake),
            pidLeftX: Int(pidSnap.leftX),
            swiftS0Policy: "\(s0Out.mode)(\(Int((s0Out.modeConfidence * 100).rounded()))%)",
            swiftS0Steer: r3f(s0Out.steer),
            swiftS0Throttle: r3f(s0Out.throttle),
            swiftS0Brake: r3f(s0Out.brake),
            swiftS0LeftY: r3f(s0Out.leftY),
            swiftS0Buttons: s0Out.canBypassVLM ? ["bypass_vlm"] : [],
            swiftS0InferMicros: (s0Out.inferMicros * 10.0).rounded() / 10.0,
            swiftS0RouteDxNear: r3f(s0State.routeDxNear),
            swiftS0RouteDxMid: r3f(s0State.routeDxMid),
            swiftS0RouteDxFar: r3f(s0State.routeDxFar),
            swiftS0RouteHeadingErr: r3f(s0State.routeHeadingErr),
            swiftS0FrontBlockScore: r3f(s0State.frontBlockScore),
            swiftS0EgoVehicleScore: r3f(s0State.egoVehicleScore),
            swiftS0CombatCueScore: r3f(s0State.combatCueScore),
            swiftS0MotionEnergy: r3f(s0State.motionEnergy),
            swiftS0StuckSeconds: r3f(s0State.stuckSeconds),
            qteActive: isQTEActive,
            qteType: activeQTEType,
            qteStatusText: qteStatusText,
            autoWaypointEnabled: autoWaypointHabitEnabled,
            hasActiveGPSRoute: hasActiveGPSRoute,
            noGPSRouteSeconds: r3(noGPSRouteSeconds),
            isSettingMapWaypoint: isSettingMapWaypoint,
            watchdogUnstuckActive: isWatchdogUnstuckActive,
            stuckLowDiffSeconds: r3(stuckLowDiffSeconds),
            watchdogMessage: watchdogMessage
        )

        let rec = DecisionTraceRecord(
            seq: seqNum,
            timestamp: tsISO,
            epochSec: Date().timeIntervalSince1970,
            mode: mode,
            enginePreset: enginePreset.rawValue,
            model: model,
            cvMode: ane.cvMode,
            perceptionHz: perceptionBudget.targetHz,
            depthLeftOpen: (ane.depthLeftOpen * 1000).rounded() / 1000,
            depthCenterOpen: (ane.depthCenterOpen * 1000).rounded() / 1000,
            depthRightOpen: (ane.depthRightOpen * 1000).rounded() / 1000,
            frontCollisionRisk: ane.frontCollisionRisk,
            detectedObjects: objs,
            ocrTexts: Array(ane.allOCRTexts.prefix(8)),
            topRightHUDTexts: Array(ane.topRightStatusTexts.prefix(6)),
            hpPct: Double(cv.topLeftHealthPct),
            staminaPct: Double(cv.topLeftStaminaPct),
            wantedStars: cv.topRightWantedStars,
            edgeThreat: cv.edgeThreatDirection,
            qteDetected: isQTEActive || ane.qteType != "none",
            qteKey: activeQTEType,
            acousticAlert: acousticStr,
            pixelDiff: (currentPixelDiff * 10000).rounded() / 10000,
            situation: currentSituation.rawValue,
            longTermGoal: longTermGoal,
            shortTermGoal: shortTermGoal,
            microGoal: microGoal,
            localMetaObservation: localMetaObservation,
            metaDiagnosis: lastMetaDiagnosis,
            metaHandling: lastMetaHandling,
            jevRoute: jevMeta?.routeChoice ?? "",
            jevActivity: jevMeta?.activityChoice ?? "",
            jevThrottle: jevMeta?.throttleChoice ?? lastThrottleChoice,
            jevSteer: jevMeta?.steerChoice ?? lastSteerChoice,
            jevButton: jevMeta?.buttonChoice ?? "",
            jevObstacle: jevMeta?.obstacleChoice ?? (lastObstacleBlocked ? "blocked_wall" : "clear"),
            jevScene: jevMeta?.sceneState ?? cachedVisionScene,
            jevLatencyMs: fastLoopLatencyMs,
            decisionSource: currentDecisionSource,
            jevProbabilities: probs,
            activeBranch: activeBranch.rawValue,
            branchReason: activeBranchOutputSummary,
            r2SafetyGateBlocked: r2SafetyBlocked,
            qteReflexTriggered: qteTriggered,
            watchdogActive: isWatchdogUnstuckActive,
            aiAction: aiAction,
            humanAction: latestHumanAction,
            shadowDiff: shadowDiff,
            frameImagePath: savedFramePath,
            cloudCorrections: lastCloudAuditSummary.isEmpty ? nil : lastCloudAuditSummary,
            s0Params: s0Snapshot
        )
        decisionTraceLogger.append(rec)
        decisionTraceCount += 1

        if isDebugPreviewActive {
            let entry = AlignedDebugFrameEntry(
                id: seqNum,
                timestamp: timeFormatter.string(from: Date()),
                mode: mode,
                frameImagePath: savedFramePath,
                situation: currentSituation.displayNameZh,
                activeBranch: activeBranch.displayNameZh,
                jevSummary: "CL=\(rec.jevRoute.isEmpty ? "-" : rec.jevRoute) • act=\(rec.jevActivity.isEmpty ? "-" : rec.jevActivity) • thr=\(rec.jevThrottle) • str=\(rec.jevSteer)",
                vlmObservation: localMetaObservation,
                aiActionLabel: aiAction.compactLabel,
                humanActionLabel: latestHumanAction.compactLabel,
                diffSummary: shadowDiff?.summary ?? "Live 控制",
                cloudCorrection: lastCloudAuditSummary,
                s0Summary: s0Snapshot.compactLine
            )
            alignedDebugFrames.insert(entry, at: 0)
            if alignedDebugFrames.count > 60 {
                alignedDebugFrames.removeLast()
            }
        }
    }

    /// Non-Live Shadow Prediction Loop:
    /// Keeps perception + local Jev running while the human plays manually (or while Live Control is OFF),
    /// predicts what DualSense buttons/sticks AI *would* press without sending any packet to PS5,
    /// compares against real human inputs, and logs every full decision tree to `logs/latest.jsonl`.
    private func runShadowPredictionLoop() async {
        shadowStatusText = "準備本地 Jev 影子預測..."
        let ready = await ensureLocalJevOnline(forceRestart: false)
        if !ready {
            shadowStatusText = "⚠️ 本地 Jev 未啟動（僅記錄感知）"
        }

        while !Task.isCancelled && isConnected && isShadowPredictionEnabled {
            // While Live AI is actively controlling PS5, keep recording 2Hz aligned frames + full live decision trace
            // so frame/decision logging NEVER pauses during Watchdog, Menu VLM, Waypoint, or 503 busy skips!
            if isAIRunning && isLiveControl {
                shadowStatusText = "Live AI 控制中（2Hz 持續記錄畫面與決策樹）"
                let activeKeysNow = Array(activeKeyExpirations.keys).sorted()
                let liveSnap = ControllerActionSnapshot(
                    connected: isConnected,
                    active: !activeKeysNow.isEmpty || lastAppliedR2 > 0 || lastAppliedL2 > 0 || abs(lastAppliedLX) > 3000 || abs(lastAppliedLY) > 3000,
                    keys: activeKeysNow,
                    lx: Int16(clamping: lastAppliedLX),
                    ly: Int16(clamping: lastAppliedLY),
                    rx: Int16(clamping: Int((rightStickX * 32767.0).rounded())),
                    ry: Int16(clamping: Int((rightStickY * 32767.0).rounded())),
                    l2: UInt8(clamping: lastAppliedL2),
                    r2: UInt8(clamping: lastAppliedR2)
                )
                let diff = latestHumanAction.active ? ShadowActionDiff.compare(ai: liveSnap, human: latestHumanAction, isDriving: cachedVisionScene == "driving") : nil
                recordDecisionTreeTrace(
                    mode: "live",
                    aiAction: liveSnap,
                    jevMeta: lastJev,
                    r2SafetyBlocked: r2GateBlocked,
                    qteTriggered: isQTEActive,
                    shadowDiff: diff
                )
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }

            guard let cgImage = decoder.latestCGImage(),
                  let jpegData = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 512, quality: 0.55) else {
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }

            let t0 = Date().timeIntervalSinceReferenceDate
            let directCV = decoder.latestDirectCV()
            lastDirectCV = directCV
            let ane = lastANE
            let humanSnap = latestHumanAction

            var predictedAI = ControllerActionSnapshot(connected: true, active: false)
            var jevMeta: JevDecisionMetadata? = nil
            var r2Blocked = false
            var isDrivingNow = (activeBranch == .driving)

            // 1. Run Local Jev (0 cloud cost) to predict next action
            if localJevHealthStatus.contains("就緒") || localJevHealthStatus.contains("🟢") || ready {
                let fastClient = GeminiDecisionsClient(
                    apiKey: "",
                    model: "local-d1-omni-600m",
                    resolution: "low"
                )
                let shadowAvailableKeys = [
                    "cross", "circle", "square", "triangle",
                    "l1", "r1", "l2", "r2", "l3", "r3",
                    "dpad_up", "dpad_down", "dpad_left", "dpad_right",
                    "options", "touchpad"
                ]
                if let (_, meta) = try? await fastClient.decideFast(
                    jpegData: jpegData,
                    previousJPEGData: nil,
                    telemetry: nil,
                    anePerception: ane,
                    directCV: directCV,
                    acousticSummary: audioPlayer.latestAcousticAlert().promptSummary,
                    isCompositeImage: false,
                    hasDepthPanel: false,
                    stepNumber: decisionTraceCount + 1,
                    goal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    microGoal: activeMicroGoal,
                    skill: currentSkill,
                    availableKeys: shadowAvailableKeys,
                    history: history,
                    extraQuestions: [],
                    onDebugSnapshot: nil
                ) {
                    jevMeta = meta
                    lastJev = meta
                    lastThrottleChoice = meta.throttleChoice
                    lastSteerChoice = meta.steerChoice
                    lastObstacleBlocked = (meta.obstacleChoice == "blocked_wall")
                    if let sit = GameplaySituation(rawValue: meta.activityChoice) {
                        currentSituation = sit
                    }

                    // Apply same Vehicle-vs-OnFoot R2 Safety Gate as Live mode
                    let confirmedDriving = (meta.sceneState == "driving" || meta.routeChoice == "fast_driving_cv" || meta.activityChoice == "driving") && !ane.characterDetected && meta.routeChoice != "combat_action"
                    let isCombatNow = (meta.routeChoice == "combat_action" || meta.sceneState == "combat" || meta.activityChoice == "combat")
                    isDrivingNow = confirmedDriving
                    let analog = meta.analogOutput
                    var safeR2 = analog.r2State
                    var safeL2 = analog.l2State
                    if !confirmedDriving && !isCombatNow && (safeR2 > 0 || safeL2 > 0) {
                        safeR2 = 0
                        safeL2 = 0
                        r2Blocked = true
                    }
                    // Keep ONLY real discrete DualSense buttons (never display strings like "l2(100%)" or "steer_L")
                    let validDiscrete: Set<String> = [
                        "cross", "circle", "square", "triangle",
                        "l1", "r1", "l3", "r3",
                        "dpad_up", "dpad_down", "dpad_left", "dpad_right",
                        "options", "touchpad"
                    ]
                    var predKeys = analog.buttons.filter { validDiscrete.contains($0) }
                    if isQTEActive && activeQTEType == "mash_square" && !predKeys.contains("square") {
                        predKeys.append("square")
                    }

                    predictedAI = ControllerActionSnapshot(
                        connected: true,
                        active: !predKeys.isEmpty || safeR2 > 20 || safeL2 > 20 || abs(Int(analog.leftX)) > 5000 || abs(Int(analog.leftY)) > 5000,
                        keys: predKeys,
                        lx: analog.leftX,
                        ly: analog.leftY,
                        rx: analog.rightX,
                        ry: analog.rightY,
                        l2: safeL2,
                        r2: safeR2
                    )
                }
            }

            shadowPredictedAction = predictedAI
            let diff = ShadowActionDiff.compare(ai: predictedAI, human: humanSnap, isDriving: isDrivingNow)
            lastShadowDiff = diff

            // Accumulate rolling statistics when human controller is connected & active (or AI predicts an action)
            if humanSnap.active || predictedAI.active {
                shadowSampleCount += 1
                shadowMatchSum += diff.matchScore
                shadowAverageMatchPct = (shadowMatchSum / Double(shadowSampleCount)) * 100.0
                for tag in diff.divergenceTags {
                    shadowDivergenceCounts[tag, default: 0] += 1
                }
                shadowTopDivergences = shadowDivergenceCounts
                    .sorted { $0.value > $1.value }
                    .prefix(4)
                    .map { (tag: $0.key, count: $0.value) }
            }

            let elapsedMs = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000).rounded())
            shadowStatusText = "👻 影子預測中 (\(elapsedMs)ms) • 一致率 \(Int(round(shadowAverageMatchPct)))%"

            recordDecisionTreeTrace(
                mode: isAIRunning ? "dry_run" : "shadow",
                aiAction: predictedAI,
                jevMeta: jevMeta,
                r2SafetyBlocked: r2Blocked,
                qteTriggered: isQTEActive,
                shadowDiff: diff
            )

            // Faster sampling (3.5 Hz) when human is actively playing, relaxed (2 Hz) when idle
            let targetPeriod: TimeInterval = humanSnap.active ? 0.28 : 0.50
            let elapsed = Date().timeIntervalSinceReferenceDate - t0
            let sleepSec = max(0.08, targetPeriod - elapsed)
            try? await Task.sleep(nanoseconds: UInt64(sleepSec * 1_000_000_000))
        }
        shadowPredictionTask = nil
    }

    private func runANEPerceptionLoop() async {
        // When running standalone V2.2-Final Local ML World-Model mode, skip ALL heavy legacy Depth/YOLO/CLIP/BEV
        // inference so Apple M4 ANE is 100% dedicated to V2.2-Final!
        if enginePreset == .localWorldModelV2 { return }
        let perceptor = anePerceptor
        let dec = decoder
        perceptor.setDedicatedDepthLoopActive(true)
        final class GPUFlowDepthBridge: @unchecked Sendable {
            let lock = NSLock()
            let queue = DispatchQueue(label: "com.ps5aistudio.gpu.flowdepth", qos: .userInteractive)
            var enabled = true
            var connectedLive = true
            var inFlight = false
            var pendingPB: CVPixelBuffer? = nil
        }
        let gpuBridge = GPUFlowDepthBridge()
        let profilerRef = computeProfiler
        dec.setDecodedPixelBufferHandler { pb in
            let shouldLaunch: Bool = gpuBridge.lock.withLock {
                guard gpuBridge.enabled else { return false }
                if gpuBridge.inFlight {
                    // Latest-frame-wins: keep only the newest frame so GPU never lags behind live video
                    gpuBridge.pendingPB = pb
                    return false
                }
                gpuBridge.inFlight = true
                return true
            }
            guard shouldLaunch else { return }
            func runOne(_ framePB: CVPixelBuffer) {
                gpuBridge.queue.async {
                    if perceptor.metalDepthWarper.hasValidAnchor {
                        let tNow = Date().timeIntervalSinceReferenceDate
                        let wRes = perceptor.warpDepthWithMetalGPU(pixelBuffer: framePB, now: tNow)
                        let liveNow = gpuBridge.lock.withLock { gpuBridge.connectedLive }
                        if wRes.updated && liveNow {
                            profilerRef.record(lane: "GPU", task: "GPU FlowDepth", durationMs: wRes.gpuMs)
                            profilerRef.tickBlock("depth3d")
                        }
                    }
                    let nextPB: CVPixelBuffer? = gpuBridge.lock.withLock {
                        if let p = gpuBridge.pendingPB, gpuBridge.enabled {
                            gpuBridge.pendingPB = nil
                            return p
                        }
                        gpuBridge.pendingPB = nil
                        gpuBridge.inFlight = false
                        return nil
                    }
                    if let nextPB {
                        runOne(nextPB)
                    }
                }
            }
            runOne(pb)
        }

        let dedicatedDepthTask = Task { [weak self] in
            // Adaptive 4 Hz ANE DepthAnythingV2 anchor loop (~12–15% ANE steady-state):
            // Refreshes crisp absolute depth every 250ms, OR wakes early (~95ms min cooldown)
            // when Metal GPU flow/disocclusion telemetry detects a fast camera whip-pan or scene cut!
            while !Task.isCancelled {
                guard let self else { break }
                if self.enginePreset == .localWorldModelV2 || self.isPureTrainingMode { break }
                let shouldRun = self.isAIRunning || self.isRecordingEpisode || self.isShadowPredictionEnabled || self.fsdLiveHUDEnabled || self.isHumanTakingOver || self.physicalControllerConnected
                if !shouldRun { break }
                let blocked = self.isPausedForVLM
                    || self.activeBranch == .menuOCR
                    || self.activeBranch == .cutsceneDialogue
                    || !self.moduleToggles.enableDepthAnything
                let isLive = self.isConnected && self.streamFPS > 0
                gpuBridge.lock.withLock {
                    gpuBridge.enabled = !blocked
                    gpuBridge.connectedLive = isLive
                }
                if blocked {
                    try? await Task.sleep(nanoseconds: 120_000_000)
                    continue
                }
                guard let pb = dec.latestPixelBuffer() else {
                    try? await Task.sleep(nanoseconds: 25_000_000)
                    continue
                }
                let tStart = Date().timeIntervalSinceReferenceDate
                let res = await Task.detached(priority: .userInitiated) {
                    perceptor.runDedicatedDepthStep(pixelBuffer: pb, now: tStart)
                }.value
                if res.updated && self.isConnected && self.streamFPS > 0 {
                    self.computeProfiler.record(lane: "ANE", task: "DepthV2", durationMs: Double(res.latencyMs))
                    self.computeProfiler.tickBlock("depth3d")
                }
                // Wait up to 155ms (~6.5 Hz crisp ANE DepthV2 anchor; Metal GPU warper interpolates live stream to 55-65 FPS
                // while keeping ANE headroom wide open for 30+ FPS async YOLO26n & 10 Hz YOLO26-Sem!)
                let basePeriod: TimeInterval = 0.155
                let minAdaptivePeriod: TimeInterval = 0.070
                while !Task.isCancelled {
                    let elapsed = Date().timeIntervalSinceReferenceDate - tStart
                    if elapsed >= basePeriod { break }
                    if elapsed >= minAdaptivePeriod && perceptor.metalDepthWarper.consumeEarlyAnchorRequest() {
                        break
                    }
                    let remain = min(0.020, basePeriod - elapsed)
                    if remain <= 0.002 { break }
                    try? await Task.sleep(nanoseconds: UInt64(remain * 1_000_000_000))
                }
            }
        }
        defer {
            dedicatedDepthTask.cancel()
            gpuBridge.lock.withLock {
                gpuBridge.enabled = false
                gpuBridge.pendingPB = nil
            }
            if enginePreset != .localWorldModelV2 {
                dec.setDecodedPixelBufferHandler(nil)
            }
            perceptor.setDedicatedDepthLoopActive(false)
        }
        var lastDepthRunTs: TimeInterval = 0
        var lastYoloRunTs: TimeInterval = 0
        var lastRecordedDepthTs: TimeInterval = 0
        var lastRecordedMultiTileTs: TimeInterval = 0
        var lastRecordedSemSegTs: TimeInterval = 0
        while !Task.isCancelled && !isPureTrainingMode && enginePreset != .localWorldModelV2 && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled || fsdLiveHUDEnabled || isHumanTakingOver || physicalControllerConnected) {
            if isPausedForVLM || activeBranch == .menuOCR {
                // Inside pause/menu: freeze all frame-based AI (Depth / YOLO / MobileCLIP / Flow / Traversability)
                try? await Task.sleep(nanoseconds: 200_000_000)
                continue
            }
            guard let pb = dec.latestPixelBuffer() else {
                try? await Task.sleep(nanoseconds: 40_000_000)
                continue
            }
            let kfNow = Date().timeIntervalSinceReferenceDate
            if (kfNow - lastKeyframeSampleAt) >= 1.5, let cg = dec.latestCGImage() {
                lastKeyframeSampleAt = kfNow
                recentKeyframesForVLM.append(cg)
                if recentKeyframesForVLM.count > 3 {
                    recentKeyframesForVLM.removeFirst(recentKeyframesForVLM.count - 3)
                }
            }
            if model == "gemini-macro-3.8-flash" || model == "gemini-macro-2.5-flash" {
                try? await Task.sleep(nanoseconds: 150_000_000)
                continue
            }

            let budget = perceptionScheduler.update(
                branch: activeBranch,
                pixelDiff: currentPixelDiff,
                frontCollisionRisk: lastANE.frontCollisionRisk,
                brakeL2: UInt8(clamping: lastAppliedL2),
                speedPolicy: metaAgentSpeedPolicy,
                isQTEActive: isQTEActive,
                isAIRunning: isAIRunning
            )
            let budgetChanged = (perceptionBudget != budget)
            if budgetChanged {
                perceptionBudget = budget
            }

            let t0 = Date().timeIntervalSinceReferenceDate
            // Target 42 Hz for BEV, FSD Road Obstacles & Async YOLO26n during active gameplay so ALL perception modules sustain >= 30 FPS!
            let (stateDepthHz, stateYoloHz): (Double, Double) = {
                switch activeBranch {
                case .reflexInterrupt, .menuOCR, .cutsceneDialogue:
                    return (0.0, 0.0)
                default:
                    return (42.0, 42.0)
                }
            }()
            let humanOrHudActive = fsdLiveHUDEnabled || isHumanTakingOver || physicalControllerConnected
            let effDepthHz = (stateDepthHz > 0) ? 42.0 : (humanOrHudActive ? 42.0 : 0.0)
            let effYoloHz = (stateYoloHz > 0) ? 42.0 : (humanOrHudActive ? 42.0 : 0.0)
            let depthPeriod = effDepthHz > 0 ? (1.0 / effDepthHz) : 999.0
            let yoloPeriod = effYoloHz > 0 ? (1.0 / effYoloHz) : 999.0
            let effectiveDepthPeriod = depthPeriod

            let depthDue = moduleToggles.enableDepthAnything && (budget.enableDepth || humanOrHudActive) && effDepthHz > 0 && (t0 - lastDepthRunTs) >= effectiveDepthPeriod
            let yoloDue = moduleToggles.enableYOLO && (budget.enableYOLO || humanOrHudActive) && effYoloHz > 0 && (t0 - lastYoloRunTs) >= yoloPeriod
            let inRecentBoardingOCR = (t0 - lastAutoEnterCarTriangleTime) < 15.0
                || (t0 - curriculumLastInteractAt) < 15.0
                || t0 < curriculumDoorAnimUntil
            // Periodic Menu Re-Verification: while in `.menuOCR` or `.d1MenuMap`, ALWAYS keep OCR alive so stale
            // menu text NEVER freezes forever, and periodically wake VLM to confirm whether we are truly still in a menu!
            let inMenuReverify = (activeBranch == .menuOCR || activeLayerADomain == .d1MenuMap)
            if inMenuReverify && isAIRunning && (t0 - localMetaUpdatedAt) >= 2.5 {
                urgentVLMWakeRequested = true
            }
            let runOCR = moduleToggles.enableOCRHudCV && (budget.enableOCR || inRecentBoardingOCR || inMenuReverify || activeBranch == .onFootCV || activeBranch == .reflexInterrupt)
            if !moduleToggles.enableDepthAnything && !moduleToggles.enableYOLO && !moduleToggles.enableOCRHudCV {
                if !lastANE.detectedObjects.isEmpty || lastANE.depthAvailable || !lastANE.allOCRTexts.isEmpty {
                    lastANE = .empty
                }
                try? await Task.sleep(nanoseconds: 60_000_000)
                continue
            }

            // Depth now runs asynchronously on `depthAsyncQueue` (non-blocking!), so Depth and YOLO can both
            // trigger without starving Depth FPS down to 8Hz!
            let runDepth = depthDue
            let runYOLO = yoloDue

            if runOCR || runDepth || runYOLO {
                if isConnected && streamFPS > 0 && isAIRunning && !isHumanTakingOver {
                    computeProfiler.tickBlock("hz")
                }
                let liveRightStickXNorm: Double = manualRightStick?.x ?? (isLiveControl ? rightStickX : 0.0)
                let liveRightStickYNorm: Double = manualRightStick?.y ?? (isLiveControl ? rightStickY : 0.0)
                let rightStickActive = abs(liveRightStickXNorm) > 0.08 || abs(liveRightStickYNorm) > 0.08
                let movingForward = (manualLeftStick?.y ?? 0.0) < -0.25 || lastAppliedR2 > 18 || lastAppliedLY < -4000
                let directCVNow = decoder.latestDirectCV()
                let liveHeadingDeg: Double = abs(directCVNow.compassHeadingDeg) > 0.5
                    ? directCVNow.compassHeadingDeg
                    : (abs(liveCarGyroYawDeg) > 0.5 ? liveCarGyroYawDeg : directCVNow.purePursuitHeadingDeg)
                let estSpeedMps: Double = isConfirmedDriving
                    ? max(0.0, (Double(lastAppliedR2) / 255.0) * 14.0 + min(6.0, latestSwiftS0MotionEnergy * 120.0))
                    : (movingForward ? 2.2 : 0.0)
                let navSteerForHorizon: Double? = {
                    if directCVNow.purePursuitDetected {
                        return max(-1.0, min(1.0, directCVNow.purePursuitSteer))
                    }
                    if directCVNow.gpsDetected {
                        return max(-1.0, min(1.0, directCVNow.nearOffset * 0.72 + directCVNow.farOffset * 0.28))
                    }
                    return nil
                }()
                let result = await Task.detached(priority: .userInitiated) {
                    perceptor.analyze(
                        pixelBuffer: pb,
                        runOCR: runOCR,
                        runDepth: runDepth,
                        runYOLO: runYOLO,
                        rightStickActive: rightStickActive,
                        rightStickX: liveRightStickXNorm,
                        movingForward: movingForward,
                        egoHeadingDeg: liveHeadingDeg,
                        egoForwardSpeedMps: estSpeedMps,
                        navSteerBias: navSteerForHorizon
                    )
                }.value
                lastANE = result
                let recenterNow = Date().timeIntervalSinceReferenceDate
                let inMenuNow = isPausedForVLM || activeBranch == .menuOCR || result.cvMode == "menu_or_cutscene" || result.multiTileVision.menuDetected
                let worldSnap = WorldStateSnapshot(
                    now: recenterNow,
                    isConnected: isConnected,
                    isAIRunning: isAIRunning,
                    isLiveControl: isLiveControl,
                    isHumanTakingOver: isHumanTakingOver,
                    isMenuOrPaused: inMenuNow,
                    isDriving: isConfirmedDriving || result.cvMode == "driving",
                    movingForward: movingForward,
                    rightStickActive: rightStickActive,
                    cameraAlignment: result.cameraAlignment.cameraAlignment,
                    cameraNeedsRecenter: result.cameraAlignment.needsRecenter,
                    cameraAlignmentSummaryZh: result.cameraAlignment.summaryZh,
                    carGyroYawDeg: liveCarGyroYawDeg
                )
                let recenterProposal = cameraRecenterPolicy.decide(world: worldSnap)
                if recenterProposal.active && recenterProposal.command == "double_tap_r3" {
                    triggerDoubleTapR3CameraRecenter(reason: recenterProposal.reasonZh)
                } else if !inMenuNow && result.cameraAlignment.needsRecenter && !isAIRunning {
                    cameraRecenterStatus = String(format: "⚠️ 鏡頭偏離 (對齊%d%%・可雙按R3)", Int((result.cameraAlignment.cameraAlignment * 100).rounded()))
                } else if !cameraRecenterStatus.hasPrefix("🎥") {
                    cameraRecenterStatus = String(format: "朝前對齊 (%d%%)", Int((result.cameraAlignment.cameraAlignment * 100).rounded()))
                }
                let doneTs = Date().timeIntervalSinceReferenceDate
                if runDepth && isConnected && streamFPS > 0 {
                    // ANE DepthV2 (4Hz adaptive) & GPU FlowDepth (60fps) are already profiled by dedicatedDepthTask / gpuDepthWarpTask
                    lastDepthRunTs = t0
                    _ = lastRecordedDepthTs
                }
                if runYOLO && isConnected && streamFPS > 0 {
                    lastYoloRunTs = t0
                    if result.objectLatencyMs > 0 {
                        computeProfiler.record(lane: "ANE", task: perceptor.activeYoloModelName, durationMs: Double(result.objectLatencyMs))
                        computeProfiler.tickBlock("yolo")
                    }
                }
                if isConnected && streamFPS > 0 {
                    let curMultiTileTs = perceptor.lastMultiTileUpdatedAt
                    if curMultiTileTs > lastRecordedMultiTileTs {
                        lastRecordedMultiTileTs = curMultiTileTs
                        if result.multiTileVision.modelLoaded && result.multiTileVision.latencyMs > 0 {
                            let clipOnlyMs = max(1, result.multiTileVision.latencyMs - result.multiTileVision.vitLatencyMs)
                            computeProfiler.record(lane: "ANE", task: "CLIP-S0", durationMs: Double(clipOnlyMs))
                            computeProfiler.tickBlock("clip")
                        }
                        if result.multiTileVision.vitModelLoaded && result.multiTileVision.vitLatencyMs > 0 {
                            computeProfiler.record(lane: "ANE", task: "FastViT", durationMs: Double(result.multiTileVision.vitLatencyMs))
                            computeProfiler.tickBlock("vit")
                        }
                    }
                    let curSemSegTs = perceptor.lastSemSegUpdatedAt
                    if curSemSegTs > lastRecordedSemSegTs {
                        lastRecordedSemSegTs = curSemSegTs
                        if result.semanticScene.modelLoaded && result.semanticScene.latencyMs > 0 {
                            computeProfiler.record(lane: "ANE", task: "YOLO26-Sem", durationMs: Double(result.semanticScene.latencyMs))
                            computeProfiler.tickBlock("semSeg")
                        }
                    }
                    if result.fsd.available && result.fsd.cvMs > 0 {
                        computeProfiler.record(lane: "CPU", task: "FSD 214×120", durationMs: result.fsd.cvMs)
                    }
                }
            } else if budgetChanged && isConnected && streamFPS > 0 && isAIRunning && !isHumanTakingOver {
                computeProfiler.tickBlock("hz")
            }

            let elapsed = Date().timeIntervalSinceReferenceDate - t0
            let nextDepthIn = (budget.enableDepth || fsdLiveHUDEnabled) ? max(0.002, effectiveDepthPeriod - (Date().timeIntervalSinceReferenceDate - lastDepthRunTs)) : 0.25
            let nextYoloIn = (budget.enableYOLO || fsdLiveHUDEnabled) ? max(0.002, yoloPeriod - (Date().timeIntervalSinceReferenceDate - lastYoloRunTs)) : 0.25
            let sleepSec = max(0.002, min(0.25, min(nextDepthIn, nextYoloIn)))
            _ = elapsed
            try? await Task.sleep(nanoseconds: UInt64(sleepSec * 1_000_000_000))
        }
    }

    /// Saves a lightweight rolling visual stream (`live_stream/latest_frame.jpg`, `latest_composite.jpg`,
    /// `latest_state.json`, and 10-frame ring buffer) every 1.5s so Antigravity can literally SEE the live
    /// PS5 gameplay + ANE/Jev/Meta decisions and self-improve the code!
    private func dumpLiveVisualSnapshotForSelfImprovement(cgImage: CGImage, compositeJPEG: Data) {
        let dir = "\(resolvedProjectDir())/live_stream"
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
        if isRecoveringLocalJev {
            // Wait for the in-flight server boot/recovery to finish instead of returning false and racing into Connection Refused!
            for _ in 0..<100 {
                if !isRecoveringLocalJev || Task.isCancelled { break }
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
            return await pingLocalJevHealth(timeoutSeconds: 2.0)
        }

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

        let root = resolvedProjectDir()
        let venvPy = "\(root)/local_d1/.venv/bin/python"
        let serverPy = "\(root)/local_d1/server.py"
        guard FileManager.default.isExecutableFile(atPath: venvPy) else {
            localJevHealthStatus = "⚪ 尚未安裝本地模型（請點「📦 本地模型」下載）"
            slowLoopSummary = localJevHealthStatus
            errorMessage = "尚未安裝本地 Jev 模型（local_d1/.venv 不存在）。請點擊右側「📦 本地模型」一鍵下載安裝。"
            return false
        }

        // Kill any hung/zombie local_d1/server.py and relaunch detached
        await Task.detached(priority: .utility) {
            let killProc = Process()
            killProc.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            killProc.arguments = ["-f", "local_d1/server.py"]
            try? killProc.run()
            killProc.waitUntilExit()
            try? await Task.sleep(nanoseconds: 600_000_000)

            let launchProc = Process()
            launchProc.executableURL = URL(fileURLWithPath: venvPy)
            launchProc.arguments = [serverPy]
            launchProc.currentDirectoryURL = URL(fileURLWithPath: root)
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

    /// Unload CoreML ANE models (DepthAnythingV2 + YOLO11n) and stop the local MLX server (`local_d1/server.py`)
    /// whenever AI is OFF so pure PS5 streaming uses minimal RAM/GPU. Models reload automatically on `startAI()`.
    public func unloadAllAIModels(reason: String) {
        anePerceptor.unloadModels()
        localJevHealthStatus = "💤 已自動卸載（開 AI 時重載）"
        localMetaVLMStatus = "💤 已卸載"
        slowLoopSummary = "💤 模型已卸載省記憶體"
        isLocalModelServerOnline = false
        appendTimeline(source: "💤 模型省記憶體", detail: reason)
        Task.detached(priority: .utility) {
            let killProc = Process()
            killProc.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            killProc.arguments = ["-f", "local_d1/server.py"]
            try? killProc.run()
            killProc.waitUntilExit()
        }
    }

    /// Stops ONLY the local MLX VLM server (`local_d1/server.py`) when leaving a menu so Metal GPU
    /// is immediately freed for Depth GPU warping / YOLO without unloading ANE CoreML models.
    public func stopLocalVLMServerOnly(reason: String) {
        isLocalModelServerOnline = false
        localMetaVLMStatus = "💤 已自動關閉 VLM（釋放 GPU 給 Depth）"
        localJevHealthStatus = "💤 VLM 選單休眠中"
        appendTimeline(source: "💤 關閉選單VLM", detail: reason)
        Task.detached(priority: .utility) {
            let killProc = Process()
            killProc.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            killProc.arguments = ["-f", "local_d1/server.py"]
            try? killProc.run()
            killProc.waitUntilExit()
        }
    }

    public func restartLocalJevManually() {
        Task { [weak self] in
            await self?.ensureLocalJevOnline(forceRestart: true)
        }
    }

    /// On-Demand Single-Shot Cloud Escalation (`gemini-3.8-flash`):
    /// Called ONLY when Local Jev Router decides a problem needs System-Two Cloud reasoning
    /// (menus, stuck situations, complex mission dialogs) — never runs continuously!
    public func escalateSingleShotToCloud(reason: String) async {
        guard enginePreset.allowsCloud, moduleToggles.enableCloudS3Auditor else { return }
        guard !isCloudEscalating, let key = apiKey else { return }
        guard let cgImage = decoder.latestCGImage(),
              let jpeg = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 640, quality: 0.60) else { return }

        isCloudEscalating = true
        defer { isCloudEscalating = false }

        currentDecisionSource = "☁️ 按需請教雲端 (\(reason))"
        appendTimeline(source: "☁️ 按需求助", detail: reason)

        do {
            let planner = GeminiMacroPlannerClient(apiKey: key, model: "gemini-3.8-flash")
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
            stats = tokenTracker.record(usage: usage, model: "gemini-3.8-flash", latencyMs: latencyMs)
            computeProfiler.tickBlock("cloudS3")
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

    public func setPureTrainingMode(_ enabled: Bool) {
        guard isPureTrainingMode != enabled else { return }
        isPureTrainingMode = enabled
        if enabled {
            if isAIRunning {
                stopAI(cancelMapSearch: true)
            }
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = false
                v3FrameGate.latestPB = nil
            }
            isShadowPredictionEnabled = false
            aneLoopTask?.cancel()
            aneLoopTask = nil
            visionLoopTask?.cancel()
            visionLoopTask = nil
            aiLoopTask?.cancel()
            aiLoopTask = nil
            localMetaVLMLoopTask?.cancel()
            localMetaVLMLoopTask = nil
            system2LoopTask?.cancel()
            system2LoopTask = nil
            cloudActionChunkLoopTask?.cancel()
            cloudActionChunkLoopTask = nil
            decoder.setAIExtractionEnabled(isRecordingEpisode)
            setMiniTraceExpanded(false)
            currentDecisionSource = "🎓 純淨訓練錄影模式（零背景 AI • 60 FPS 流暢畫面）"
        } else {
            decoder.setAIExtractionEnabled(isAIRunning || fsdLiveHUDEnabled || isRecordingEpisode || isV3RolloutRecording)
            if enginePreset == .localWorldModelV2 && isConnected {
                setMiniTraceExpanded(true)
                if isAIRunning || fsdLiveHUDEnabled {
                    attachV3H264FrameHandler(force: true)
                    v3FrameGate.lock.withLock {
                        v3FrameGate.autoRunActive = true
                        v3FrameGate.passivePreviewOnly = !isAIRunning
                    }
                }
            }
        }
    }

    public func startTrainingRecording(autoTriggered: Bool = false) {
        guard !isRecordingEpisode else { return }
        let baseURL = URL(fileURLWithPath: datasetsDirectoryPath)
        let cat: String
        if let locked = AgentBranch(rawValue: lockedBranchID) {
            cat = locked.datasetCategory
        } else if model == "multi-branch-router" {
            cat = activeBranch.datasetCategory
        } else {
            cat = ["driving", "on_foot", "flying", "combat"].contains(cachedVisionScene)
                ? cachedVisionScene
                : (cachedVisionScene == "cracking_minigame" ? "cracking" : "general")
        }
        do {
            try datasetRecorder.startRecording(in: baseURL, suggestedCategory: cat)
            isRecordingEpisode = true
            decoder.setAIExtractionEnabled(true)
            recordingTriggeredByAutoTakeover = autoTriggered
            recordingFrameCount = 0
            recordingDurationSeconds = 0
            pendingRecording = nil
            // In Pure Training Mode, NEVER start background AI / ANE / Shadow Prediction so video stays silky-smooth 60 FPS!
            if isPureTrainingMode {
                isShadowPredictionEnabled = false
                trainingStatusMessage = autoTriggered
                    ? "⚡ 手把自動接管錄製中（零背景 AI • 流暢模式）"
                    : "⏺ 純淨錄製中（零背景 AI • 60 FPS 流暢畫面）"
            } else {
                if isConnected {
                    if !isShadowPredictionEnabled {
                        isShadowPredictionEnabled = true
                    }
                    if aneLoopTask == nil {
                        aneLoopTask = Task { [weak self] in
                            await self?.runANEPerceptionLoop()
                        }
                    }
                    ensureShadowPredictionRunning()
                }
                trainingStatusMessage = autoTriggered
                    ? "⚡ 偵測到手把介入！自動錄製 50 FPS 畫面 + 人類vsAI影子預測按鍵..."
                    : "⏺ 錄製中（50 FPS 畫面 + 人類按鍵 + 👻 AI影子預測對照）..."
            }
            appendTimeline(source: "🎓 訓練錄製", detail: trainingStatusMessage)
        } catch {
            trainingStatusMessage = "❌ 開始錄製失敗：\(error.localizedDescription)"
        }
    }

    public func stopTrainingRecording() {
        guard isRecordingEpisode else { return }
        isRecordingEpisode = false
        if !isAIRunning {
            isShadowPredictionEnabled = false
        }
        decoder.setAIExtractionEnabled(isPureTrainingMode ? false : (isAIRunning || isRecordingProofVideo || fsdLiveHUDEnabled))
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

    public func distillSystem0FromVideos() {
        guard !isDistillingS0 else { return }
        isDistillingS0 = true
        s0DistillSummary = "🚀 純 Swift 硬體解碼 MP4 → 零拷貝特徵擷取 → 訓練模擬器與模式判斷器..."
        let dsURL = URL(fileURLWithPath: datasetsDirectoryPath)
        let outURL = dsURL.appendingPathComponent("s0_swift_model.json")
        let engineRef = self.swiftS0Engine

        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let art = try await SwiftVideoDistiller.distillFromDatasets(
                    datasetsDirectory: dsURL,
                    outputArtifactURL: outURL,
                    rounds: 40
                )
                engineRef.updateArtifact(art)
                let summary = String(
                    format: "✅ 純Swift蒸餾完成（%d幀/%d片）分數 %.3f→%.3f | 模擬 %.3f | 模式 %.1f%% | 讀幀 %.0fµs • 推論 %.1fµs",
                    art.transitions, art.episodes,
                    art.baselineScore, art.distilledScore,
                    art.simScore, art.modeAccuracy * 100.0,
                    art.meanExtractMicros, art.p99InferMicros
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDistillingS0 = false
                    self.s0DistillSummary = summary
                    self.appendTimeline(source: "🚀 Swift S0蒸餾", detail: summary)
                }
            } catch {
                let errMsg = "❌ 純 Swift 蒸餾失敗：\(error.localizedDescription)"
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDistillingS0 = false
                    self.s0DistillSummary = errMsg
                }
            }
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
            "l3", "r3", "focus", "options", "touchpad"
        ]

        var lastS1RunTs: TimeInterval = 0
        while !Task.isCancelled && isAIRunning {
            let loopStart = Date().timeIntervalSinceReferenceDate
            let currentModel = model
            let isLocal = currentModel.lowercased().hasPrefix("local-") || currentModel.lowercased().contains("d1-omni")
            guard isLocal && moduleToggles.enableLocalS1Jev else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }
            if isWatchdogUnstuckActive || isHumanTakingOver || isQTEActive || isMenuIntentVLMOnlyActive || activeBranch == .menuOCR || activeBranch == .cutsceneDialogue {
                computeProfiler.record(lane: "GPU", task: "d1略過(選單VLM專屬)", durationMs: 30.0, skipped: true)
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }
            // High-Hz S1 Jev (d1-omni ~35ms/call) pacing:
            // urgent/combat/driving ~10-12Hz (0.08s), walking ~7Hz (0.14s), static ~1.7Hz (0.60s)
            let desiredS1Period: TimeInterval = {
                if activeBranch == .combat || activeBranch == .wantedEvasion || lastANE.frontCollisionRisk || lastAppliedL2 > 140 {
                    return 0.08
                }
                if activeBranch == .driving {
                    return currentPixelDiff < 0.008 ? 0.60 : 0.08
                }
                return currentPixelDiff < 0.008 ? 0.60 : 0.14
            }()
            let waitBeforeNext = desiredS1Period - (loopStart - lastS1RunTs)
            if waitBeforeNext > 0.005 {
                let sleepNs = UInt64((max(0.012, min(0.080, waitBeforeNext)) * 1_000_000_000).rounded())
                try? await Task.sleep(nanoseconds: sleepNs)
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
                let vlmObsBrief = localMetaObservation.trimmingCharacters(in: .whitespacesAndNewlines)
                let bodyNow = s0BodyReporter.summary(now: Date().timeIntervalSinceReferenceDate)
                var richLines: [String] = []
                if !vlmObsBrief.isEmpty {
                    richLines.append("[VLM_OBS] state=\(localMetaSceneState) prompt=\(localMetaCenterPrompt) | \(vlmObsBrief.prefix(120))")
                }
                richLines.append("[HUD_PROMPT] \(screenHUDState.promptLine)")
                if moduleToggles.enableAcousticClassifier {
                    richLines.append("[AUDIO] \(acousticAlert.summaryZh)")
                }
                richLines.append("[S0_3S_BODY] \(bodyNow.promptLine)")
                richLines.append(contentsOf: transitionCollector.jevContextLines())

                let preferredFSM: String? = {
                    let vlmAge = Date().timeIntervalSinceReferenceDate - localMetaUpdatedAt
                    guard vlmAge <= 12.0 else { return nil }
                    switch localMetaSceneState {
                    case "driving": return "driving"
                    case "on_foot": return "on_foot"
                    case "interact_prompt": return "interact_qte"
                    case "menu", "cutscene": return "menu_cutscene"
                    default: return nil
                    }
                }()
                urgentJevWakeRequested = false

                let (res, meta) = try await fastClient.decideFast(
                    jpegData: stitched,
                    previousJPEGData: nil,
                    telemetry: telemetry,
                    anePerception: aneSnapshot,
                    directCV: cv,
                    acousticSummary: moduleToggles.enableAcousticClassifier ? acousticAlert.promptSummary : "",
                    isCompositeImage: true,
                    hasDepthPanel: depthHeatmap != nil,
                    fastMode: localJevTurboMode,
                    stepNumber: stepCounter,
                    goal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    microGoal: activeMicroGoal,
                    skill: currentSkill,
                    availableKeys: availableKeys,
                    history: history,
                    extraQuestions: visionQuestions,
                    moduleToggles: moduleToggles,
                    richContextLines: richLines,
                    preferredFSMHint: preferredFSM,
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
                // Discard any in-flight Jev feedback if we entered a menu while Jev was running!
                if isMenuIntentVLMOnlyActive {
                    continue
                }
                // Only let 600M slow vision change scene when Gemini 3.5 Meta-Agent hasn't recently asserted ground truth
                if Date().timeIntervalSinceReferenceDate > metaSceneAuthorityUntil {
                    cachedVisionScene = meta.sceneState
                    cachedVisionSceneConfidence = meta.moveConfidence
                    lastFreshVisionSceneTime = Date().timeIntervalSinceReferenceDate
                }
                lastObstacleBlocked = (meta.obstacleChoice == "blocked_wall")
                lastJev = meta
                // Commit VLM-anchored Jev FSM & Canonical Preset Micro-Goal with sticky lease (replaces free-text VLM microGoal!)
                let nowCommit = Date().timeIntervalSinceReferenceDate
                let vlmAge = localMetaUpdatedAt > 0 ? (nowCommit - localMetaUpdatedAt) : 999.0
                let anchoredFSM: String = {
                    if isQTEActive && moduleToggles.isFSMEnabled("interact_qte") {
                        return "interact_qte"
                    }
                    if hudWantedStars >= 1 && moduleToggles.isFSMEnabled("wanted_evasion") {
                        return "wanted_evasion"
                    }
                    if vlmAge <= 10.0 && (localMetaSceneState == "driving" || localMetaSceneState == "on_foot" || localMetaSceneState == "menu" || localMetaSceneState == "cutscene") {
                        let mappedVLM = (localMetaSceneState == "menu" || localMetaSceneState == "cutscene") ? "menu_cutscene" : localMetaSceneState
                        if moduleToggles.isFSMEnabled(mappedVLM) {
                            return mappedVLM
                        }
                    }
                    // Before first VLM frame arrives (or when VLM is stale), guard 600M Jev against hallucinating
                    // driving/interact_qte/wanted_evasion or flip-flopping during an active sticky lease.
                    let rawChoice = meta.targetFSMChoice
                    let physicallyPlausible: Bool
                    switch rawChoice {
                    case "driving":
                        physicallyPlausible = isConfirmedDriving
                    case "interact_qte":
                        physicallyPlausible = isQTEActive || screenHUDState.hasUrgentPrompt
                    case "wanted_evasion":
                        physicallyPlausible = screenHUDState.wantedStars >= 1
                    case "on_foot", "menu_cutscene", "combat":
                        physicallyPlausible = moduleToggles.isFSMEnabled(rawChoice)
                    default:
                        physicallyPlausible = false
                    }
                    let keepCommitted = committedMacroState.fsm != "wanted_evasion" || hudWantedStars >= 1
                    if !physicallyPlausible {
                        if keepCommitted && moduleToggles.isFSMEnabled(committedMacroState.fsm) {
                            return committedMacroState.fsm
                        }
                        return isConfirmedDriving ? "driving" : (moduleToggles.enabledFSMNames.first ?? "on_foot")
                    }
                    if keepCommitted && committedMacroState.isLeaseActive(now: nowCommit) && rawChoice != committedMacroState.fsm && moduleToggles.isFSMEnabled(committedMacroState.fsm) {
                        return committedMacroState.fsm
                    }
                    return rawChoice
                }()
                let leaseDuration: Double = (vlmAge <= 10.0) ? 4.5 : 3.5
                commitMacroState(fsm: anchoredFSM, microGoalID: meta.microGoalID, source: (vlmAge <= 10.0) ? "vlm+jev" : "jev_guarded", leaseSec: leaseDuration)

                // --- LOCAL JEV 40ms SMART ROUTER ---
                // Local Jev decides the active route; Cloud Gemini is ONLY called on-demand when escalated!
                let resolvedRoute: String
                if isQTEActive || meta.routeChoice == "qte_reflex" {
                    resolvedRoute = "qte_reflex"
                } else if meta.routeChoice == "ps5_home_nav" || meta.activeCLChoice == ContextLibraryID.ps5HomeMenu.rawValue {
                    resolvedRoute = "ps5_home_nav"
                } else if meta.routeChoice == "combat_action" || meta.activeCLChoice == ContextLibraryID.gta6Combat.rawValue {
                    resolvedRoute = "combat_action"
                } else if meta.routeChoice == "escalate_cloud" || stuckLowDiffSeconds >= 2.5 || meta.sceneState == "menu_or_cutscene" {
                    resolvedRoute = "escalate_cloud"
                } else if isConfirmedDriving && (meta.routeChoice == "fast_driving_cv" || lastANE.cvMode == "driving" || meta.sceneState == "driving") {
                    resolvedRoute = "fast_driving_cv"
                } else {
                    resolvedRoute = "local_general_cv"
                }
                if activeRoute != resolvedRoute {
                    activeRoute = resolvedRoute
                    appendTimeline(source: "🔀 Jev路由", detail: "切換管線 → \(resolvedRoute) (conf=\(Int(meta.routeConfidence * 100))%)")
                }

                // On-Demand Cloud Escalation (STRICTLY gated by enginePreset.allowsCloud — NEVER calls cloud in pure-local!)
                let nowEsc = Date().timeIntervalSinceReferenceDate
                if resolvedRoute == "escalate_cloud" && enginePreset.allowsCloud && apiKey != nil && !isCloudEscalating && (nowEsc - lastCloudEscalationTime >= 5.0) {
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
                lastS1RunTs = nowTs
                computeProfiler.record(lane: "GPU", task: "d1-omni", durationMs: Double(max(1, res.latencyMs)))
                computeProfiler.tickBlock("jevFast")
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
                    let lockpickCorroborated = isQTEActive
                        || lastANE.qteType == "lockpick_r"
                        || lastANE.qteType == "lockpick_l"
                        || localMetaCenterPrompt == "lockpick"
                        || committedMacroState.fsm == "interact_qte"
                    let isLockpicking = lockpickCorroborated && (
                        (meta.sceneState == "cracking_minigame")
                        || (meta.situationChoice == "lockpick_searching")
                        || (meta.situationChoice == "lockpick_red_sweetspot")
                    )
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
                        // C74: CleanSellCarController holds exclusive button ownership during `sell_car` gameplay;
                        // also never allow background slow VLM to inject `triangle` while driving or lockpicking!
                        if v2GoalMode == "sell_car" || v2GoalMode == "city_cruise" { continue }
                        if (isLockpicking || lastDrivingLatched) && (k == "triangle" || k == "circle") { continue }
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

            // Pace Jev to ~1.5-2Hz normally (leaving 75%+ Metal GPU headroom for VLM) or wake immediately on relay/event!
            let pacedPeriod = max(desiredS1Period, 0.55)
            let elapsed = Date().timeIntervalSinceReferenceDate - loopStart
            let remaining = max(0.0, pacedPeriod - elapsed)
            if remaining > 0.05 {
                let slices = max(1, Int((remaining / 0.08).rounded()))
                for _ in 0..<slices {
                    if urgentJevWakeRequested || Task.isCancelled { break }
                    try? await Task.sleep(nanoseconds: 80_000_000)
                }
            } else {
                await Task.yield()
            }
        }
    }

    /// Pause-for-VLM Rescue Flow:
    /// 1. Snapshot up to 3 recent keyframes.
    /// 2. Press `options` to enter the pause menu (freezes in-game time).
    /// 3. Pause ALL frame-based AI & hide overlays (`isPausedForVLM = true`).
    /// 4. Ask Cloud Flash VLM (or report graceful fallback) with a strict timeout.
    /// 5. Press `options` again to return to gameplay and resume AI cleanly.
    /// Dedicated decision node: double-taps `R3` to snap the GTA 6 camera back behind the car/character hood,
    /// then verifies 0.65s later whether `cameraAlignment` improved. Cooldown-guarded (>= 4.0s).
    public func triggerDoubleTapR3CameraRecenter(reason: String, forceManual: Bool = false) {
        guard isConnected, !isPausedForVLM else { return }
        if !forceManual && isHumanTakingOver { return }
        let nowTs = Date().timeIntervalSinceReferenceDate
        if !forceManual && (nowTs - lastDoubleTapR3At) < 1.8 { return }
        lastDoubleTapR3At = nowTs
        cameraRecenterPolicy.reset()
        let beforeAlign = lastANE.cameraAlignment.cameraAlignment
        cameraRecenterCount += 1
        cameraRecenterStatus = "🎥 雙按 R3 校正中 (\(reason))"
        appendTimeline(source: "🎥 雙按R3回正", detail: "原因：\(reason) • 校正前對齊=\(Int((beforeAlign * 100).rounded()))%")
        Task { @MainActor [weak self] in
            guard let self else { return }
            if forceManual {
                self.pressManual("r3", duration: 0.065)
            } else {
                // C74: Clean 70ms tap #1 -> 120ms full release -> 70ms tap #2 so PS5 always registers a true double-tap R3!
                self.autoRecenterR3Until = Date().timeIntervalSinceReferenceDate + 0.07
                self.syncControllerPacket60Hz()
            }
            try? await Task.sleep(nanoseconds: 190_000_000)
            guard !self.isPausedForVLM else { return }
            if !forceManual && self.isHumanTakingOver { return }
            if forceManual {
                self.pressManual("r3", duration: 0.065)
            } else {
                self.autoRecenterR3Until = Date().timeIntervalSinceReferenceDate + 0.07
                self.syncControllerPacket60Hz()
            }
            try? await Task.sleep(nanoseconds: 650_000_000)
            let afterAlign = self.lastANE.cameraAlignment.cameraAlignment
            let ok = afterAlign >= 0.72 || afterAlign >= beforeAlign + 0.08 || !self.lastANE.cameraAlignment.needsRecenter
            self.lastCameraRecenterSucceeded = ok
            self.cameraRecenterStatus = ok
                ? String(format: "✅ 雙按R3已回正 (%d%%→%d%%)", Int((beforeAlign * 100).rounded()), Int((afterAlign * 100).rounded()))
                : String(format: "⚠️ 雙按R3未完全回正 (%d%%→%d%%)", Int((beforeAlign * 100).rounded()), Int((afterAlign * 100).rounded()))
            self.appendTimeline(source: "🎥 雙按R3驗證", detail: self.cameraRecenterStatus)
        }
    }

    public func triggerPauseForVLMAnalysis(reason: String) {
        guard !isPausedForVLM else { return }
        let nowTs = Date().timeIntervalSinceReferenceDate
        guard (nowTs - lastPauseForVLMAt) >= 8.0 else { return }
        lastPauseForVLMAt = nowTs

        var frames = recentKeyframesForVLM
        if frames.isEmpty, let cg = decoder.latestCGImage() {
            frames = [cg]
        }
        isPausedForVLM = true
        pauseForVLMStatus = "⏸️ 已進選單暫停（\(frames.count) 張截圖分析中）..."
        currentDecisionSource = pauseForVLMStatus
        appendTimeline(source: "⏸️ 暫停問VLM", detail: "原因：\(reason) • 截取 \(frames.count) 張關鍵幀 → 按 OPTIONS 暫停時間並停掉畫面 AI")

        Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.pressManual("options", duration: 0.16)
                self.isPausedForVLM = false
                if self.pauseForVLMStatus.contains("分析中") {
                    self.pauseForVLMStatus = "已回到遊戲（恢復畫面 AI）"
                }
            }

            if self.isConnected {
                self.pressManual("options", duration: 0.16)
                try? await Task.sleep(nanoseconds: 650_000_000)
            }

            let key = self.apiKey ?? ""
            if !key.isEmpty, let latest = frames.last,
               let jpeg = try? FrameCapturer.encodeJPEG(image: latest, maxDimension: 512, quality: 0.65) {
                let clipSummary = self.lastANE.multiTileVision.reasonZh
                let travSummary = self.lastANE.traversability.reasonZh
                let stateText = "reason=\(reason) clip=\(clipSummary) trav=\(travSummary) frames=\(frames.count)"
                let client = GeminiDecisionsClient(apiKey: key, model: "gemini-2.5-flash")
                do {
                    let chunk = try await client.decideCloudActionChunk(
                        jpegData: jpeg,
                        shortTermGoal: "診斷目前遊戲卡住或異常原因並建議回到遊戲後的第一步：\(self.shortTermGoal)",
                        recentState: stateText
                    )
                    self.latestCloudActionChunk = chunk
                    self.pauseForVLMStatus = "✅ VLM 診斷完成：\(chunk.reasonZh)（建議：\(chunk.skill)）"
                    self.appendTimeline(source: "✅ 暫停問VLM", detail: self.pauseForVLMStatus)
                } catch {
                    self.pauseForVLMStatus = "⚠️ VLM 逾時/未理清（\(error.localizedDescription.prefix(50))），直接回遊戲"
                    self.appendTimeline(source: "⚠️ 暫停問VLM", detail: self.pauseForVLMStatus)
                }
            } else {
                try? await Task.sleep(nanoseconds: 900_000_000)
                self.pauseForVLMStatus = "ℹ️ 無可用 VLM 金鑰，已記錄 \(frames.count) 張截圖並返回遊戲"
                self.appendTimeline(source: "ℹ️ 暫停問VLM", detail: self.pauseForVLMStatus)
            }
        }
    }

    /// Pure Cloud Dual-Engine Direct Button Loop:
    /// - Fast lane (~3Hz): `gemini-decision-2` (0 output tokens, ~120–170ms) directly picks DualSense button/stick/trigger.
    /// - Strategic lane (~0.8Hz): `gemini-2.5-flash` generates richer direct button combos + Chinese reasoning.
    /// Active ONLY when `isAIRunning && isConnected && enginePreset == .cloudJevFlash && moduleToggles.enableCloudS3Auditor`.
    private func runCloudActionChunkLoop() async {
        var lastErrorLogAt: TimeInterval = 0
        var lastFlashAt: TimeInterval = 0
        while !Task.isCancelled && isAIRunning {
            guard isConnected,
                  enginePreset == .cloudJevFlash,
                  moduleToggles.enableCloudS3Auditor,
                  let key = apiKey, !key.isEmpty else {
                try? await Task.sleep(nanoseconds: 350_000_000)
                continue
            }
            let tickStart = Date().timeIntervalSinceReferenceDate
            if lastANE.sceneFingerprint.shouldSkipCloudOrVLM,
               let prevChunk = latestCloudActionChunk,
               (Date().timeIntervalSince1970 - prevChunk.receivedAtEpochSec) < 2.2 {
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }
            if let cg = decoder.latestCGImage(),
               let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 512, quality: 0.62) {
                let recentState = "branch=\(activeBranch.rawValue) depth=\(String(format: "%.2f/%.2f/%.2f", lastANE.depthLeftOpen, lastANE.depthCenterOpen, lastANE.depthRightOpen)) motion=\(String(format: "%.3f", latestSwiftS0MotionEnergy)) ocr=\(lastANE.allOCRTexts.prefix(3).joined(separator: ","))"
                let runFlashNow = (tickStart - lastFlashAt) >= 1.25
                if runFlashNow {
                    lastFlashAt = tickStart
                    let flashClient = GeminiDecisionsClient(apiKey: key, model: "gemini-2.5-flash")
                    do {
                        let chunk = try await flashClient.decideCloudActionChunk(
                            jpegData: jpeg,
                            shortTermGoal: shortTermGoal,
                            recentState: recentState
                        )
                        let latency = max(1, Int(((Date().timeIntervalSinceReferenceDate - tickStart) * 1000.0).rounded()))
                        latestCloudActionChunk = chunk
                        cloudActionLatencyMs = latency
                        cachedVisionScene = chunk.sceneState
                        lastFreshVisionSceneTime = Date().timeIntervalSinceReferenceDate
                        let btnTag = chunk.buttons.isEmpty ? chunk.skill : chunk.buttons.joined(separator: "+")
                        currentDecisionSource = "☁️ Flash直控 [\(btnTag) • 維持\(chunk.durationMs)ms] \(chunk.reasonZh) (\(latency)ms)"
                    } catch {
                        let errMsg = String(error.localizedDescription.prefix(80))
                        currentDecisionSource = "⚠️ Cloud Flash 錯誤: \(errMsg)"
                        let nowErr = Date().timeIntervalSinceReferenceDate
                        if (nowErr - lastErrorLogAt) >= 4.0 {
                            lastErrorLogAt = nowErr
                            appendTimeline(source: "⚠️ Cloud Flash", detail: errMsg)
                        }
                    }
                } else {
                    let d2Client = GeminiDecisionsClient(apiKey: key, model: "gemini-decision-2")
                    do {
                        let chunk = try await d2Client.decideCloudDirectButtons(
                            jpegData: jpeg,
                            shortTermGoal: shortTermGoal,
                            recentState: recentState
                        )
                        let latency = max(1, Int(((Date().timeIntervalSinceReferenceDate - tickStart) * 1000.0).rounded()))
                        latestCloudActionChunk = chunk
                        cloudActionLatencyMs = latency
                        cachedVisionScene = chunk.sceneState
                        lastFreshVisionSceneTime = Date().timeIntervalSinceReferenceDate
                        let btnTag = chunk.buttons.isEmpty ? "move" : chunk.buttons.joined(separator: "+")
                        currentDecisionSource = "⚡ D2直控 [\(btnTag)] \(chunk.reasonZh) (\(latency)ms)"
                    } catch {
                        let errMsg = String(error.localizedDescription.prefix(80))
                        let nowErr = Date().timeIntervalSinceReferenceDate
                        if (nowErr - lastErrorLogAt) >= 4.0 {
                            lastErrorLogAt = nowErr
                            appendTimeline(source: "⚠️ Decision-2", detail: errMsg)
                        }
                    }
                }
            }
            let elapsedNs = UInt64(max(0.0, (Date().timeIntervalSinceReferenceDate - tickStart) * 1_000_000_000))
            let targetNs: UInt64 = 320_000_000 // ~3Hz fast lane
            if elapsedNs < targetNs {
                try? await Task.sleep(nanoseconds: targetNs - elapsedNs)
            }
        }
    }

    /// Brain 3 — Live Google API Meta-Agent Loop (every 1s / 2s / 5s):
    /// Sends the latest Jev & controller logs to Google Gemini API (`gemini-3.5-flash-lite`)
    /// to dynamically decide: (1) what extra questions Jev should ask right now, and (2) how to handle the situation!
    private func runGoogleMetaAgentLoop() async {
        while !Task.isCancelled && isAIRunning {
            guard isMetaAgentEnabled, moduleToggles.enableCloudS3Auditor, let key = apiKey else {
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
                let objList = lastANE.detectedObjects.prefix(5).map { "\($0.label)(\(Int($0.confidence * 100))%)" }.joined(separator: ",")
                let beforeAfterLine = transitionCollector.latestEpisode()?.shortSummaryZh ?? "尚無完整 before→after 紀錄"
                let localAuditContext = """
                - 前後對照(before→after): \(beforeAfterLine)
                - 本地場景(scene): \(cachedVisionScene) (VLM=\(localMetaSceneState))
                - 本地活動(activity): \(currentSituation.rawValue)
                - 本地鎖定狀態機: \(committedMacroState.fsm) / 微目標=\(committedMacroState.microGoalLabelZh)
                - 本地通緝星數(wanted): \(hudWantedStars) 星
                - 血量/精力/中間提示: \(screenHUDState.promptLine)
                - 環境聲音(audio): \(audioPlayer.latestAcousticAlert().summaryZh)
                - S0 過去3秒身體回報: \(s0BodySummaryText)
                - GPS導航線: \(hasActiveGPSRoute ? "已鎖定" : "無路線(\(Int(noGPSRouteSeconds))s)")
                - 路由分支(branch): \(activeBranch.rawValue)
                - 偵測物件: \(objList.isEmpty ? "無" : objList)
                - 本地VLM純描述: \(localMetaObservation.isEmpty ? "無" : localMetaObservation)
                - 剛執行的AI動作: R2=\(lastAppliedR2) L2=\(lastAppliedL2) LX=\(lastAppliedLX) (\(currentDecisionSource))
                """
                let (plan, usage, latencyMs) = try await architect.analyzeLogsAndDesignQuestions(
                    longTermGoal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    currentMicroGoal: microGoal,
                    currentScene: cachedVisionScene,
                    activeSkillContext: dynamicSkillText,
                    recentLogLines: recentLogs,
                    telemetrySummary: telemetry,
                    localAuditContext: localAuditContext,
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
                computeProfiler.tickBlock("cloudS3")
                activeDynamicQuestions = plan.dynamicQuestions

                // Apply Cloud Multi-Question Fact-Checker Corrections!
                var corrections: [String] = []
                if !plan.isLocalSceneCorrect && !plan.correctedScene.isEmpty {
                    corrections.append("場景:\(cachedVisionScene)→\(plan.correctedScene)")
                    cachedVisionScene = plan.correctedScene
                } else {
                    cachedVisionScene = plan.scene
                }
                if !plan.isLocalWantedCorrect, let fixedStars = plan.correctedWantedStars {
                    let clampedStars = max(0, min(5, fixedStars))
                    corrections.append("通緝:\(hudWantedStars)★→\(clampedStars)★")
                    hudWantedStars = clampedStars
                }
                if !plan.isLocalActivityCorrect, !plan.correctedActivity.isEmpty,
                   let fixedSit = GameplaySituation(rawValue: plan.correctedActivity) {
                    corrections.append("狀態:\(currentSituation.rawValue)→\(fixedSit.rawValue)")
                    currentSituation = fixedSit
                }
                if !plan.isLocalBranchCorrect, !plan.correctedBranch.isEmpty,
                   let fixedBranch = AgentBranch(rawValue: plan.correctedBranch) {
                    corrections.append("分支:\(activeBranch.rawValue)→\(fixedBranch.rawValue)")
                    activeBranch = fixedBranch
                }
                if plan.isLocalActionWrong && !plan.wrongBehaviorReason.isEmpty {
                    corrections.append("⚠️行為異常:\(plan.wrongBehaviorReason)")
                }
                if plan.needsWaypointOnMap && isLiveControl && !isSettingMapWaypoint && !hasActiveGPSRoute {
                    corrections.append("🗺️觸發設導航點")
                    triggerAutoSetWaypoint(reason: "☁️ 雲端審計建議開地圖設導航點")
                }

                let auditHeader = corrections.isEmpty ? "✅ 本地資訊正確" : "🔧 雲端糾錯: \(corrections.joined(separator: " | "))"
                lastCloudAuditSummary = plan.auditSummaryZh.isEmpty ? auditHeader : "\(auditHeader) • \(plan.auditSummaryZh)"

                metaSceneAuthorityUntil = Date().timeIntervalSinceReferenceDate + 4.0
                metaMoveDirection = plan.moveDirection
                if let roi = AttentionROI(rawValue: plan.attentionFocus) {
                    currentAttentionROI = roi
                }
                lastMetaDiagnosis = plan.diagnosis
                lastMetaHandling = plan.handlingAdvice
                transitionCollector.updateCloudAdvice("\(plan.auditSummaryZh) \(plan.handlingAdvice)")
                urgentJevWakeRequested = true
                microGoal = plan.microGoal
                microThought = "☁️ 雲端審計：\(lastCloudAuditSummary) → \(plan.handlingAdvice)"
                metaAgentSpeedPolicy = plan.speedPolicy
                if plan.speedPolicy == "stop_interact" {
                    metaStopInteractUntil = Date().timeIntervalSinceReferenceDate + 0.85
                }
                metaAgentCallCount += 1
                metaAgentLastLatencyMs = latencyMs
                appendTimeline(source: "☁️ 雲端糾錯", detail: "\(lastCloudAuditSummary) (+\(plan.dynamicQuestions.count)題)", latencyMs: latencyMs)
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
            let enforcedMinInterval = max(metaAgentIntervalSeconds, cloudMinIntervalSeconds)
            let remaining = max(0.5, enforcedMinInterval - elapsed)
            try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
        }
    }

    /// Local Generative VLM Meta Loop ($0 cloud cost):
    /// Periodically sends a 512px frame + goals + HUD telemetry to `POST http://127.0.0.1:8787/v1/local_meta`
    /// to generate Traditional Chinese observations, activity analysis, Meta `microGoal`, and `handlingAdvice`.
    private func runLocalMetaVLMLoop() async {
        struct LocalMetaResponse: Decodable {
            let observation: String?
            let scene_state: String?
            let center_prompt: String?
            let activity: String?
            let microGoal: String?
            let handlingAdvice: String?
            let targetBranch: String?
            let system2Status: String?
            let goalProgressPct: String?
            let raw_text: String?
            let latency_ms: Double?
            let model_id: String?
            let skipped: Bool?
        }

        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss.SSS"

        var lastSuccessfulMetaTs: TimeInterval = 0
        var leftMenuAt: TimeInterval = 0
        while !Task.isCancelled && !isPureTrainingMode && enginePreset != .localWorldModelV2 && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled || fsdLiveHUDEnabled || isHumanTakingOver || physicalControllerConnected) {
            guard isConnected else {
                try? await Task.sleep(nanoseconds: 300_000_000)
                continue
            }
            if isHumanTakingOver || (Date().timeIntervalSinceReferenceDate - lastHumanActiveTime) < 1.5 {
                if localMetaVLMStatus != "🎮 手把介入中（VLM 暫停）" {
                    localMetaVLMStatus = "🎮 手把介入中（VLM 暫停）"
                }
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }
            guard shouldRunLocalMetaVLM && moduleToggles.enableLocalS2VLM else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }

            let nowLoop = Date().timeIntervalSinceReferenceDate
            // Hard User Rule (C80): VLM ONLY wakes up when inside a menu (pause/map/shop/sell/PS5 menu)!
            // During 3D walking & driving gameplay, keep VLM 100% asleep so 100% GPU/ANE goes to Depth + YOLO + SemanticEnvMap + S0!
            let ocrJoinedForVLM = lastANE.allOCRTexts.joined(separator: " ")
            let isCurrentlyInMenuForVLM = (activeBranch == .menuOCR)
                || (activeLayerADomain == .d1MenuMap)
                || isPausedForVLM
                || mapSearchState.isRunning
                || MenuIntentVLMOnlyGate.isPayNSpraySellMenu(lastANE.allOCRTexts)
                || ocrJoinedForVLM.contains("地圖")
                || ocrJoinedForVLM.contains("設定")
                || ocrJoinedForVLM.contains("出售載具")
                || ocrJoinedForVLM.contains("繼續遊戲")
            if vlmMenuOnlyGateEnabled && !isCurrentlyInMenuForVLM {
                if localMetaSceneState == "menu" {
                    localMetaSceneState = "gameplay"
                }
                if leftMenuAt <= 0 { leftMenuAt = nowLoop }
                // Auto-kill local_d1/server.py after 8s outside menus so Metal GPU is 100% free for Depth GPU & YOLO!
                if isLocalModelServerOnline && !moduleToggles.enableLocalS1Jev && (nowLoop - leftMenuAt) >= 8.0 {
                    stopLocalVLMServerOnly(reason: "離開選單超過 8 秒，自動關閉 VLM 釋放 GPU 給 Depth")
                } else {
                    localMetaVLMStatus = "💤 休眠中（僅進選單才開啟 VLM）"
                }
                try? await Task.sleep(nanoseconds: 800_000_000)
                continue
            }
            leftMenuAt = 0
            // Only boot/check local VLM server lazily AFTER we are genuinely inside a menu!
            if vlmMenuOnlyGateEnabled {
                _ = await ensureLocalJevOnline(forceRestart: false)
            }
            // Smart Skip #1: Yield 100% GPU to QTE Reflex (or Menu Navigation when menu-only gate is off)
            if (!vlmMenuOnlyGateEnabled && activeBranch == .menuOCR) || isQTEActive {
                localMetaVLMStatus = "⏭️ 讓出 GPU（選單/QTE）"
                computeProfiler.record(lane: "GPU", task: "VLM 略過", durationMs: 60.0, skipped: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                continue
            }
            // Smart Skip #1b: Yield immediately on urgent driving/combat so 3B VLM never interrupts S1 Jev on Metal GPU!
            let isUrgentDrivingOrCombat = isAIRunning && (
                activeBranch == .combat
                || activeBranch == .wantedEvasion
                || lastANE.frontCollisionRisk
                || lastAppliedL2 > 140
                || hudWantedStars >= 1
            )
            if isUrgentDrivingOrCombat {
                localMetaVLMStatus = "⏭️ 讓出 GPU（緊急駕駛/戰鬥）"
                computeProfiler.record(lane: "GPU", task: "VLM 緊急讓出", durationMs: 60.0, skipped: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                continue
            }
            // Smart Skip #2 & #3: Normal k=5.5s cadence (pure caption ~1.1s leaves ~80% GPU for Jev), or immediate on urgentVLMWakeRequested!
            let vlmInterval: TimeInterval = isAIRunning ? 5.5 : 10.0
            if !urgentVLMWakeRequested && (nowLoop - lastSuccessfulMetaTs) < vlmInterval && !localMetaObservation.isEmpty {
                try? await Task.sleep(nanoseconds: 350_000_000)
                continue
            }
            urgentVLMWakeRequested = false

            let started = nowLoop
            lastSuccessfulMetaTs = started
            let selectedModelID = localMetaVLMModelID

            // Pure-Caption 384px clean raw frame (ZERO short_term_goal / 4-in-1 hallucination pollution!)
            guard let cgImage = decoder.latestCGImage(),
                  let jpegData = try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 384, quality: 0.68) else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }
            previousLocalVLMFrame = cgImage

            localMetaVLMStatus = "🧠 純看圖描述中..."

            let payload: [String: Any] = [
                "image_b64": jpegData.base64EncodedString(),
                "model_id": selectedModelID,
                "pure_caption": true,
                "max_tokens": 90
            ]

            do {
                guard let url = URL(string: "http://127.0.0.1:8787/v1/local_meta") else { break }
                var req = URLRequest(url: url)
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.timeoutInterval = 45.0
                req.httpBody = try JSONSerialization.data(withJSONObject: payload)

                let (data, response) = try await URLSession.shared.data(for: req)
                guard !Task.isCancelled, isConnected, shouldRunLocalMetaVLM else { continue }

                guard let http = response as? HTTPURLResponse else {
                    localMetaVLMStatus = "⚠️ 無效回應"
                    continue
                }
                let rawRespString = String(data: data, encoding: .utf8) ?? ""
                guard (200..<300).contains(http.statusCode) else {
                    localMetaVLMStatus = http.statusCode == 503 ? "⏳ 伺服器忙碌" : "⚠️ HTTP \(http.statusCode)"
                    let sleepNs: UInt64 = http.statusCode == 503 ? 1_000_000_000 : 3_000_000_000
                    try? await Task.sleep(nanoseconds: sleepNs)
                    continue
                }

                let decoded = try JSONDecoder().decode(LocalMetaResponse.self, from: data)
                let measuredMs = (Date().timeIntervalSinceReferenceDate - started) * 1000.0
                let latencyMs = (decoded.latency_ms ?? 0) > 0 ? (decoded.latency_ms ?? measuredMs) : measuredMs
                let latencyInt = Int(latencyMs.rounded())
                let obs = (decoded.observation ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let vlmScene = (decoded.scene_state ?? decoded.activity ?? "on_foot").trimmingCharacters(in: .whitespacesAndNewlines)
                let vlmPrompt = (decoded.center_prompt ?? "none").trimmingCharacters(in: .whitespacesAndNewlines)
                let activity = (decoded.activity ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let usedModel = (decoded.model_id?.isEmpty == false) ? decoded.model_id! : selectedModelID

                localMetaObservation = obs
                localMetaSceneState = vlmScene
                localMetaCenterPrompt = vlmPrompt
                localMetaUpdatedAt = Date().timeIntervalSinceReferenceDate
                localMetaLatencyMs = latencyMs
                computeProfiler.record(lane: "GPU", task: "Qwen2.5-VL", durationMs: max(10.0, latencyMs))
                computeProfiler.tickBlock("localVLM")

                // Rollover Before(t) -> Decision -> After(t+k) TransitionEpisode & relay-wake Local Jev!
                if decoded.skipped != true && !obs.isEmpty {
                    let nowEp = Date().timeIntervalSince1970
                    let yoloBrief = lastANE.detectedObjects.prefix(5).map { "\($0.label)(\($0.zone))" }.joined(separator: ",")
                    let snap = TransitionSnapshot(
                        epochSec: nowEp,
                        vlmObservation: obs,
                        vlmSceneState: vlmScene,
                        centerPrompt: vlmPrompt,
                        hudSummary: screenHUDState.promptLine,
                        yoloSummary: yoloBrief.isEmpty ? "無" : yoloBrief,
                        audioSummary: acousticAlert.summaryZh,
                        bodySummary: s0BodySummaryText
                    )
                    let mappedFSM: String = {
                        switch vlmScene {
                        case "driving": return "driving"
                        case "interact_prompt": return "interact_qte"
                        case "menu", "cutscene": return "menu_cutscene"
                        default: return "on_foot"
                        }
                    }()
                    if (moduleToggles.enableCloudS3Auditor || moduleToggles.enableLocalS1Jev),
                       let finishedEp = transitionCollector.rollover(
                        snapshot: snap,
                        nextFSM: committedMacroState.fsm,
                        nextMicroGoalID: committedMacroState.microGoalID,
                        nextMicroGoalLabel: committedMacroState.microGoalLabelZh,
                        minElapsedSec: 4.0
                    ) {
                        latestTransitionSummary = finishedEp.shortSummaryZh
                    }
                    // When Local Jev is disabled (e.g. pure_vlm mode), VLM directly anchors CommittedMacroState
                    if !moduleToggles.enableLocalS1Jev {
                        commitMacroState(
                            fsm: mappedFSM,
                            microGoalID: JevPresetMicroGoal.defaultGoal(for: mappedFSM).id,
                            source: "vlm_only",
                            leaseSec: 5.5
                        )
                    } else {
                        // Relay-trigger Local Jev right after VLM releases Metal GPU lock!
                        urgentJevWakeRequested = true
                    }
                    computeProfiler.tickBlock("system2")
                    let prev = system2State
                    system2State = System2State(
                        id: UUID(),
                        status: "progressing",
                        goalProgressPct: prev.goalProgressPct,
                        distanceAssessment: obs,
                        stuckScore: prev.stuckScore,
                        stuckDiagnosis: prev.stuckDiagnosis,
                        microGoal: committedMacroState.microGoalLabelZh,
                        recommendedSkill: mappedFSM,
                        nextSteps: prev.nextSteps,
                        thinkingSource: "🏠 VLM純描述→Jev選微目標",
                        latencyMs: latencyInt,
                        timestamp: df.string(from: Date())
                    )
                }
                localMetaVLMStatus = "🟢 純描述就緒 (\(latencyInt)ms)"
                if !obs.isEmpty {
                    lastMetaDiagnosis = obs
                }
                let tag = vlmScene.isEmpty ? "on_foot" : vlmScene
                microThought = "🏠 VLM[\(tag)/prompt=\(vlmPrompt)]：\(obs)"
                metaAgentCallCount += 1
                metaAgentLastLatencyMs = latencyInt

                if let sit = GameplaySituation(rawValue: activity) {
                    if currentSituation != sit { currentSituation = sit }
                    currentSituationConfidence = max(currentSituationConfidence, 0.82)
                }

                let inputSummary = "[純主畫面 384px • 無目標污染] pure_caption=true max_tokens=90"
                lastLocalMetaInputSummary = inputSummary
                let snapshot = JevDebugSnapshot(
                    id: UUID(),
                    step: stepCounter,
                    timestamp: df.string(from: Date()),
                    isLocal: true,
                    endpoint: "http://127.0.0.1:8787/v1/local_meta",
                    model: usedModel,
                    latencyMs: latencyInt,
                    sentImageCount: 1,
                    sentImageBytes: jpegData.count,
                    questionCount: 1,
                    questionNames: ["local_meta_pure_caption"],
                    inputPromptText: inputSummary,
                    inputQuestionsJSON: "{}",
                    inputImageJPEG: jpegData,
                    rawResponseJSON: rawRespString
                )
                recordDebugSnapshot(snapshot)

                let detailText = "[\(tag)] \(obs.prefix(60))"
                appendTimeline(source: "🏠 VLM純描述", detail: detailText, latencyMs: latencyInt)
            } catch is CancellationError {
                break
            } catch {
                localMetaVLMStatus = "⚠️ \(error.localizedDescription.prefix(28))"
            }

            // Pure-caption 384px VLM (~1.2s) runs on k = 5.0s cadence (8.0s when truly static) so Before(t)→After(t+k)
            // TransitionEpisodes form continuously, while slicing sleep in 0.25s chunks so E1/E3 wakeups fire instantly.
            let isStaticNow = currentPixelDiff < 0.004
            let targetCadence: TimeInterval = max(4.5, min(isStaticNow ? 8.0 : 5.5, max(5.0, localMetaVLMIntervalSeconds)))
            let elapsed = Date().timeIntervalSinceReferenceDate - started
            let remaining = max(0.5, targetCadence - elapsed)
            let chunks = max(1, Int((remaining / 0.25).rounded()))
            for _ in 0..<chunks {
                if urgentVLMWakeRequested || Task.isCancelled { break }
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
        }
    }

    // MARK: - System 2 Deliberator Loop & Local VLM Menu Navigation

    public func triggerSystem2ThinkNow(forceCloud: Bool = false) {
        Task { [weak self] in
            guard let self else { return }
            await self.recordCurrentSystem2Step()
            await self.runSystem2ThinkOnce(forceCloud: forceCloud)
        }
    }

    private func recordCurrentSystem2Step() async {
        let step = System2StepRecord(
            timestamp: timeFormatter.string(from: Date()),
            situation: currentSituation.rawValue,
            activeBranch: activeBranch.rawValue,
            actionSummary: activeBranchOutputSummary,
            motionEnergy: currentPixelDiff,
            vlmObservation: localMetaObservation,
            microGoal: microGoal
        )
        await system2Deliberator.recordStep(step)
    }

    private func runSystem2ThinkOnce(forceCloud: Bool = false) async {
        guard !isSystem2Thinking else { return }
        isSystem2Thinking = true
        defer { isSystem2Thinking = false }

        let lGoal = longTermGoal
        let sGoal = shortTermGoal
        let hpLabel = hudHealthBars >= 0
            ? "\(hudHealthBars)/\(hudHealthMaxBars)格(\(String(format: "%.1f", max(0, hudHealthBarsFloat)))格·\(hudHealthPct)%\(hudHealthCritical ? " 危急紅血" : ""))"
            : "滿血(HUD隱藏)"
        let currentState = "MINIMAP_DEST=[\(minimapDestSummary)] (首要空間參照目標, dist=\(String(format: "%.2f", minimapDestDistanceNorm)), bearing=\(String(format: "%+.0f°", minimapDestBearingDeg))) branch=\(activeBranch.rawValue) sit=\(currentSituation.rawValue) scene=\(cachedVisionScene) cv=\(lastANE.cvMode) gps=\(hasActiveGPSRoute ? "ACTIVE" : "NONE(\(Int(noGPSRouteSeconds))s)") motion=\(String(format: "%.3f", currentPixelDiff)) stuck_s=\(String(format: "%.1f", stuckLowDiffSeconds)) hp=\(hpLabel) wanted=\(hudWantedStars)"
        let vlmObs = localMetaObservation
        let yoloLabels = lastANE.detectedObjects.prefix(6).map { $0.label }.joined(separator: ",")
        let yoloHudSummary = "YOLO=[\(yoloLabels)] HP=\(hpLabel) STAMINA=\(hudStaminaPct)% WANTED=\(hudWantedStars) EDGE=\(hudEdgeThreat)"
        let localModel = isLocalMetaVLMEnabled ? localMetaVLMModelID : nil
        let key = apiKey
        let allowCloud = enginePreset.allowsCloud

        let (preStuckScore, _) = await system2Deliberator.computeStuckScore()
        let needFrameForCloud = allowCloud && (key?.isEmpty == false) && (forceCloud || preStuckScore >= 0.65)
        var cloudJPEG: Data? = nil
        if needFrameForCloud, let cg = decoder.latestCGImage() {
            cloudJPEG = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 512, quality: 0.60)
        }

        let state = await system2Deliberator.deliberate(
            longTermGoal: lGoal,
            shortTermGoal: sGoal,
            currentState: currentState,
            vlmObservation: vlmObs,
            yoloHudSummary: yoloHudSummary,
            localModelID: localModel,
            apiKey: key,
            allowsCloud: allowCloud,
            forceCloud: forceCloud,
            jpegData: cloudJPEG
        )

        system2State = state
        computeProfiler.record(lane: "GPU", task: "System 2", durationMs: Double(max(10, state.latencyMs)))
        computeProfiler.tickBlock("system2")
        // Append to system2History (newest first, never auto-cleared!)
        system2History.insert(state, at: 0)

        if !state.microGoal.isEmpty {
            microGoal = state.microGoal
        }
        switch state.recommendedSkill {
        case "evade", "evade_break_los", "leave_red_zone", "ditch_hot_car":
            metaAgentSpeedPolicy = "fast_evade"
        case "hide_flash_stars", "stop", "park_getaway_ready", "shop_menu_select", "holster_weapon", "quick_shed_disguise", "swap_trunk_outfit":
            metaAgentSpeedPolicy = "stop_interact"
            metaStopInteractUntil = Date().timeIntervalSinceReferenceDate + 3.5
        case "unstuck_reverse", "approach_car_door", "enter_building", "disable_cctv_alarm", "loot_cash_goods", "change_clothes_shop", "change_hair_barber", "respray_paynspray", "sell_car_chopshop", "fence_stolen_goods":
            metaAgentSpeedPolicy = "careful"
        case "solve_lockpick":
            if moduleToggles.enableP1QTE && !isQTEActive {
                handoffToQTE(type: "lockpick_r", reason: "System 2 意圖：solve_lockpick", nowTs: Date().timeIntervalSinceReferenceDate)
            }
        case "solve_brawl_qte":
            if moduleToggles.enableP1QTE && !isQTEActive {
                handoffToQTE(type: "mash_square", reason: "System 2 意圖：solve_brawl_qte", nowTs: Date().timeIntervalSinceReferenceDate)
            }
        case "follow", "walk_explore":
            if metaAgentSpeedPolicy == "stop_interact" {
                metaAgentSpeedPolicy = "normal"
            }
        default:
            break
        }

        let stuckPct = Int((state.stuckScore * 100.0).rounded())
        let detail = "[\(state.status)] 進度 \(state.goalProgressPct)% • 卡住 \(stuckPct)% • \(state.distanceAssessment.prefix(48))\(state.microGoal.isEmpty ? "" : " → \(state.microGoal)")"
        appendTimeline(source: state.thinkingSource, detail: detail, latencyMs: state.latencyMs)
    }

    private func runSystem2Loop() async {
        // Brief startup settle so initial perception & VLM populate
        try? await Task.sleep(nanoseconds: 1_500_000_000)

        while !Task.isCancelled && isAIRunning {
            guard moduleToggles.enableLocalS2VLM else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }
            await recordCurrentSystem2Step()
            let (stuckScore, _) = await system2Deliberator.computeStuckScore()
            // Merged S2 optimization: when Local VLM (Qwen2.5-VL) is already running and not severely stuck (<0.70),
            // skip the redundant /v1/system2_think call so two 3B VLM loops NEVER fight over the Metal GPU!
            let isUrgentDrivingOrCombatS2 = activeBranch == .combat
                || activeBranch == .wantedEvasion
                || lastANE.frontCollisionRisk
                || lastAppliedL2 > 140
                || hudWantedStars >= 1
            let needStandaloneSystem2 = !shouldRunLocalMetaVLM || stuckScore >= 0.70
            if needStandaloneSystem2 && !isUrgentDrivingOrCombatS2 && activeBranch != .menuOCR && activeBranch != .cutsceneDialogue && !isQTEActive {
                await runSystem2ThinkOnce(forceCloud: false)
            } else if shouldRunLocalMetaVLM || isUrgentDrivingOrCombatS2 {
                computeProfiler.record(lane: "GPU", task: "S2合併略過", durationMs: 40.0, skipped: true)
            }

            let totalWaitSec: Double = (max(stuckScore, system2State.stuckScore) >= 0.65) ? 12.0 : 18.0
            // Sample step trajectory every 2s during wait so stuck detection has fine-grained motion history
            let slices = max(1, Int((totalWaitSec / 2.0).rounded()))
            let sliceNs = UInt64(((totalWaitSec / Double(slices)) * 1_000_000_000).rounded())
            for idx in 0..<slices {
                try? await Task.sleep(nanoseconds: sliceNs)
                guard !Task.isCancelled && isAIRunning else { return }
                if idx + 1 < slices {
                    await recordCurrentSystem2Step()
                }
            }
        }
    }

    /// Calls `POST http://127.0.0.1:8787/v1/vlm_menu_nav` with a 512px JPEG + `shortTermGoal`
    /// and presses the exact discrete DualSense button returned (`cross`, `circle`, `dpad_*`, `options`).
    @discardableResult
    private func performVLMMenuNavigation(isLive: Bool) async -> VLMMenuNavResponse? {
        currentDecisionSource = "📋 本地 VLM 選單導航中（僅 VLM 控制，其他 AI 已靜音）"
        fastLoopSummary = "📋 選單畫面 → 本地 VLM 專屬接管"

        guard let cgForMenu = decoder.latestCGImage() else {
            return nil
        }

        // Fast 15ms full-frame Vision OCR directly on `cgForMenu` so bottom-right map hints
        // ("關閉選單 ○", "移除目的地 ×", "重新置中 L3") and in-shop sell menus ("出售載具")
        // are read with 100% deterministic accuracy — completely immune to 3B VLM screen_type hallucinations!
        let fullMenuOCR: [String] = await Task.detached(priority: .userInitiated) {
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.recognitionLanguages = ["zh-Hant", "en-US"]
            req.usesLanguageCorrection = false
            req.minimumTextHeight = 0.015
            let handler = VNImageRequestHandler(cgImage: cgForMenu, orientation: .up, options: [:])
            try? handler.perform([req])
            return (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        }.value
        let combinedMenuOCR = lastANE.allOCRTexts + fullMenuOCR

        // Fast safety guard: if accidentally inside GTA 6 Store / GTA+ promo page, immediately press ○ to back out!
        if MenuIntentVLMOnlyGate.isStoreOrPromoOverlay(combinedMenuOCR) {
            if isLive {
                aiAnalogOutput = nil
                aiAnalogExpiresAt = .distantPast
                activeKeyExpirations["circle"] = Date().addingTimeInterval(0.22)
                syncControllerPacket60Hz()
            }
            activeBranchOutputSummary = "📋 VLM選單防誤點：偵測商店/促銷頁 → 按 ○ 返回"
            appendTimeline(source: "📋 本地VLM選單", detail: "偵測 GTA 6 商店/促銷畫面（終極版/GTA+）→ 直接按 ○ 返回", latencyMs: 15)
            return nil
        }

        // Fast-path stray full-screen Map / Pause exit when NOT running VLMMapSearch!
        // Prevents stalling or 3B VLM hallucinating "gameplay" on dark-ocean map screens.
        let menuJoined = combinedMenuOCR.joined(separator: " ")
        let isSellShopMenuNow = MenuIntentVLMOnlyGate.isPayNSpraySellMenu(combinedMenuOCR)
        let isStrayFullMap = !mapSearchState.isRunning && !isSettingMapWaypoint && !isSellShopMenuNow && (
            menuJoined.contains("關閉選單") || menuJoined.contains("重新置中") || menuJoined.contains("新增標記")
            || menuJoined.contains("設定目的地") || menuJoined.contains("移除目的地")
            || menuJoined.contains("2D 視角") || menuJoined.contains("蘭迪的願望清單")
            || (menuJoined.contains("非法行動") && menuJoined.contains("搶劫"))
        )
        if isStrayFullMap {
            if isLive {
                aiAnalogOutput = nil
                aiAnalogExpiresAt = .distantPast
                activeKeyExpirations["circle"] = Date().addingTimeInterval(0.24)
                syncControllerPacket60Hz()
            }
            activeBranchOutputSummary = "📋 選單全畫面OCR快退：非搜尋狀態停在大地圖 → 按 ○ 返回遊戲"
            appendTimeline(source: "📋 本地VLM選單", detail: "全畫面OCR偵測非搜尋大地圖（關閉選單 ○）→ 立即按 ○ 返回遊戲", latencyMs: 15)
            return nil
        }

        guard let menuJPEG = try? FrameCapturer.encodeJPEG(image: cgForMenu, maxDimension: 512, quality: 0.60) else {
            return nil
        }

        let goal: String
        if v2GoalMode == "sell_car" {
            if isSellShopMenuNow {
                let ocrPreview = fullMenuOCR.prefix(12).joined(separator: " | ")
                goal = "目前在給點顏色噴漆店/賣車選單（畫面文字：\(ocrPreview)）：請選擇「出售載具」(Sell Vehicle) 並按 cross (✕) 確認賣車賺錢；若已賣出完成請按 circle (○) 離開。"
            } else {
                goal = "若畫面是給點顏色噴漆店/修車廠店內選單(shop_menu)，請選擇「出售載具」(Sell Vehicle) 並按 cross (✕) 確認賣車；若畫面是大地圖(map_menu)或暫停選單(pause_menu)，請立刻按 circle (○) 關閉選單返回遊戲駕駛！"
            }
        } else {
            goal = shortTermGoal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? longTermGoal
                : shortTermGoal
        }
        let localModel = isLocalMetaVLMEnabled ? localMetaVLMModelID : nil

        do {
            let nav = try await System2Deliberator.requestVLMMenuNav(
                jpegData: menuJPEG,
                goal: goal,
                modelID: localModel
            )
            stepCounter += 1
            computeProfiler.record(lane: "GPU", task: "VLM 選單", durationMs: Double(max(10, nav.latencyMs)))
            if nav.isGameplay {
                cachedVisionScene = "on_foot"
                localMetaSceneState = "on_foot"
                localMetaUpdatedAt = Date().timeIntervalSinceReferenceDate
                if activeLayerADomain == .d1MenuMap {
                    activeLayerADomain = (v2GoalMode == "sell_car" && isConfirmedDriving) ? .d3VehicleSell : .d5ExploreMove
                }
                if activeBranch == .menuOCR {
                    activeBranch = isConfirmedDriving ? .driving : .onFootCV
                }
                activeBranchOutputSummary = "📋 VLM 確認已進入遊戲實戰，解除選單隔離"
                appendTimeline(source: "📋 本地VLM選單", detail: "偵測已進入遊戲實戰（\(nav.reason)）！解除選單隔離並恢復主迴圈", latencyMs: nav.latencyMs)
                return nav
            }

            var effectiveButton = nav.normalizedButton
            // In sell_car mode when VLMMapSearch is NOT running, a stray map_menu/pause_menu MUST exit via circle (○),
            // never wander around the map sidebar or toggle off an already-set Pay 'n' Spray waypoint!
            if v2GoalMode == "sell_car" && !mapSearchState.isRunning && !isSettingMapWaypoint && !isReturningToGTA6
                && (nav.screenType == "map_menu" || nav.screenType == "pause_menu") {
                effectiveButton = "circle"
            }

            if let button = effectiveButton {
                if isLive {
                    // Clear any stale analog stick so dpad_* / cross / circle register cleanly
                    aiAnalogOutput = nil
                    aiAnalogExpiresAt = .distantPast
                    activeKeyExpirations[button] = Date().addingTimeInterval(0.22)
                    syncControllerPacket60Hz()
                }
                let hi = nav.highlighted.isEmpty ? "" : " 焦點「\(nav.highlighted)」"
                let msg = "畫面=\(nav.screenType)\(hi) → 按 [\(button)]（\(nav.reason)）"
                activeBranchOutputSummary = "📋 VLM選單 → [\(button)] \(nav.highlighted)"
                appendTimeline(source: "📋 本地VLM選單", detail: msg, latencyMs: nav.latencyMs)
                TelemetryDatabase.shared.log(TelemetryLogEntry(
                    source: "local_vlm_menu_nav",
                    step: stepCounter,
                    model: localModel ?? "local-vlm-menu",
                    scene: "menu",
                    latencyMs: nav.latencyMs,
                    buttons: button,
                    summary: msg
                ))
                let ev = WebDecisionEvent(
                    step: stepCounter,
                    timestamp: timeFormatter.string(from: Date()),
                    isLive: isLive,
                    observation: "📋 [VLM選單] \(msg)",
                    reasoning: "本地 VLM 選單導航（\(nav.latencyMs)ms，$0）",
                    keys: [button],
                    duration: 0.16,
                    promptTokens: 0, outputTokens: 0, totalTokens: 0,
                    stepCostUSD: 0, latencyMs: nav.latencyMs
                )
                decisions.insert(ev, at: 0)
                if decisions.count > 60 { decisions.removeLast() }
            } else {
                let msg = "畫面=\(nav.screenType) → 等待（\(nav.reason)）"
                activeBranchOutputSummary = "📋 VLM選單 → 等待"
                appendTimeline(source: "📋 本地VLM選單", detail: msg, latencyMs: nav.latencyMs)
            }
            return nav
        } catch {
            errorMessage = "本地 VLM 選單導航重試中：\(error.localizedDescription)"
            return nil
        }
    }

    // MARK: - V3 Lightweight ~3Hz Pure-CPU Vision OCR Loop (Strict 0% Metal GPU, Zero Depth/YOLO/CLIP)

    /// Classifies QTE type from V3 pure-CPU OCR lines using the exact same keyword contract as `ANEPerceptor.detectQTEType`.
    public nonisolated static func classifyV3OCRQTEType(from lines: [String]) -> String {
        let allLower = lines.joined(separator: " ").lowercased()
        guard !allLower.isEmpty else { return "none" }
        let mashKeywords = ["mash", "tap", "struggle", "resist", "break free", "shove", "pull out", "連按", "方塊", "掙脫", "拉扯"]
        if mashKeywords.contains(where: { allLower.contains($0) }) { return "mash_square" }
        let clonerKeywords = [
            "cloner", "clone key", "signal", "frequency", "align", "jammer",
            "複製", "複製鑰匙", "遙控器", "訊號", "匹配", "對齊", "頻率"
        ]
        if clonerKeywords.contains(where: { allLower.contains($0) }) { return "key_cloner" }
        let lockLKeywords = ["rotate l", "left stick", "safe dial", "turn l", "保險箱"]
        if lockLKeywords.contains(where: { allLower.contains($0) }) { return "lockpick_l" }
        let lockRKeywords = [
            "rotate r", "right stick", "slim jim", "lockpick", "snap gun", "turn r",
            "撬鎖", "開鎖", "勾門鎖", "勾車鎖", "解鎖", "鎖芯", "旋轉",
            "找到正確", "保持不動", "微調", "接電", "點火", "轉動"
        ]
        if lockRKeywords.contains(where: { allLower.contains($0) }) { return "lockpick_r" }
        return "none"
    }

    private nonisolated static func runV3PureCPUOCR(cgImage: CGImage?, pixelBuffer: CVPixelBuffer?) -> (lines: [String], qteType: String) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .fast
        req.usesCPUOnly = true // Strictly 0% Metal GPU!
        req.recognitionLanguages = ["zh-Hant", "en-US"]
        req.usesLanguageCorrection = false

        let handler: VNImageRequestHandler
        if let cg = cgImage {
            handler = VNImageRequestHandler(cgImage: cg, options: [:])
        } else if let pb = pixelBuffer {
            handler = VNImageRequestHandler(cvPixelBuffer: pb, options: [:])
        } else {
            return ([], "none")
        }

        try? handler.perform([req])
        let obs = req.results ?? []
        var lines: [String] = []
        lines.reserveCapacity(obs.count)
        for o in obs {
            if let s = o.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                lines.append(s)
            }
        }
        return (lines, classifyV3OCRQTEType(from: lines))
    }

    private func startV3LightweightCPUTextLoop() {
        v3LiveOCRLoopTask?.cancel()
        v3LiveOCRLoopTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                guard self.enginePreset == .localWorldModelV2 && self.isAIRunning else { break }
                if !self.isPureTrainingMode && !self.isHumanTakingOver && !self.mapSearchState.isRunning {
                    let cg = self.decoder.latestCGImage()
                    let pb = (cg == nil) ? self.decoder.latestPixelBuffer() : nil
                    if cg != nil || pb != nil {
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let result = await Task.detached(priority: .utility) {
                            Self.runV3PureCPUOCR(cgImage: cg, pixelBuffer: pb)
                        }.value
                        let ocrMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                        if !Task.isCancelled && self.enginePreset == .localWorldModelV2 && self.isAIRunning {
                            self.v3LiveOCRLines = result.lines
                            self.v3LiveOCRQTEType = result.qteType
                            self.computeProfiler.record(lane: "CPU", task: "V3 PureCPU OCR", durationMs: max(0.5, ocrMs))
                        }
                    }
                }
                try? await Task.sleep(nanoseconds: 330_000_000) // ~3Hz lightweight CPU polling
            }
        }
    }

    private func stopV3LightweightCPUTextLoop() {
        v3LiveOCRLoopTask?.cancel()
        v3LiveOCRLoopTask = nil
        v3LiveOCRLines = []
        v3LiveOCRQTEType = "none"
    }

    // MARK: - V2.2 Item 1: Pause-to-Plan 4-Stage Startup Protocol (100% Local 127.0.0.1:8787)

    private func v3MinimapVisibleNow() -> Bool {
        let liveCV = decoder.latestDirectCV()
        let directVisible = liveCV.purePursuitArrowDetected || liveCV.gpsDetected
        let gatedVisible = v3FrameGate.lock.withLock { v3FrameGate.latestMinimapVisible }
        return directVisible || gatedVisible
    }

    @MainActor
    private func runV3PauseToPlanStartup(goalPrompt: String) async {
        defer {
            if !isAIRunning || enginePreset != .localWorldModelV2 {
                v3PausePlanPhase = .idle
            }
            v3PausePlanTask = nil
        }

        // Capture live gameplay frame BEFORE pausing so S2 sees the actual street/parking/interior scene
        let prePauseCG = decoder.latestCGImage()
        let prePauseOut = worldModelV3.latestOutput
        let prePauseMinimap = v3MinimapVisibleNow()
        let alreadyInMenu = (prePauseOut.valid && (prePauseOut.s1.state == .menu || prePauseOut.s1.state == .map))

        // Step 1: Pause & freeze the game world via OPTIONS (timeout <= 2.5s)
        v3PausePlanPhase = .pausingGame
        v3StatusText = v3PausePlanPhase.displayNameZh
        var sentOptionsToPause = false
        if isConnected && isLiveControl && !alreadyInMenu {
            pressManual("options", duration: 0.18)
            sentOptionsToPause = true
            let deadline = Date().timeIntervalSinceReferenceDate + 2.5
            while !Task.isCancelled && isAIRunning && Date().timeIntervalSinceReferenceDate < deadline {
                try? await Task.sleep(nanoseconds: 120_000_000)
                let s1 = worldModelV3.latestOutput.s1
                if worldModelV3.latestOutput.valid && (s1.state == .menu || !v3MinimapVisibleNow()) {
                    break
                }
            }
        }
        guard !Task.isCancelled, isAIRunning, enginePreset == .localWorldModelV2 else { return }

        // Step 2: While paused (0% S0 interference, 100% GPU free), call local 127.0.0.1:8787 S2 VLM to plan steps
        v3PausePlanPhase = .planningWithS2
        v3StatusText = v3PausePlanPhase.displayNameZh
        var plannedSteps = V3PausePlanStep.defaultSteps(for: goalPrompt)
        var s2SummaryNote = "套用結構化步驟鏈（\(plannedSteps.count) 步）"

        if isLocalMetaVLMEnabled,
           let cg = prePauseCG ?? decoder.latestCGImage(),
           let jpegData = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 512, quality: 0.62),
           let url = URL(string: "http://127.0.0.1:8787/v1/local_meta") {
            let localModel = localMetaVLMModelID.trimmingCharacters(in: .whitespacesAndNewlines)
            let payload: [String: Any] = [
                "image_b64": jpegData.base64EncodedString(),
                "long_term_goal": goalPrompt,
                "short_term_goal": "Pause-to-Plan 步驟規劃：請根據目前畫面輸出 JSON 陣列 [{\"stepId\":1,\"label\":\"...\",\"intentPrompt\":\"walk_explore|approach_car|interact_unlock|mark_paynspray_map|drive_straight|sell_car_menu\",\"targetClass\":\"vehicle|road|person\",\"doneCondition\":\"...\"}]",
                "scene_hint": "v3_pause_to_plan s1=\(prePauseOut.s1.state.rawValue) minimap=\(prePauseMinimap ? 1 : 0)",
                "max_tokens": 220,
                "model_id": localModel.isEmpty ? "mlx-community/Qwen2.5-VL-3B-Instruct-6bit" : localModel
            ]
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 6.5
            if let body = try? JSONSerialization.data(withJSONObject: payload) {
                req.httpBody = body
                let t0 = Date().timeIntervalSinceReferenceDate
                if let (data, resp) = try? await URLSession.shared.data(for: req),
                   let http = resp as? HTTPURLResponse,
                   (200..<300).contains(http.statusCode),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let latMs = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded())
                    computeProfiler.record(lane: "GPU", task: "V3 Pause-to-Plan S2", durationMs: Double(max(10, latMs)))
                    let obs = (json["observation"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let micro = (json["microGoal"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let advice = (json["handlingAdvice"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let combinedText = [obs, micro, advice].joined(separator: "\n")
                    let parsed = V3PausePlanStep.parseFromJSONText(combinedText, fallbackGoal: goalPrompt)
                    if !parsed.isEmpty {
                        plannedSteps = parsed
                    }
                    let shortObs = obs.isEmpty ? (micro.isEmpty ? "本地 S2 已確認場景" : micro) : String(obs.prefix(64))
                    s2SummaryNote = "本地 S2（\(latMs)ms）：\(shortObs)"
                }
            }
        }
        guard !Task.isCancelled, isAIRunning, enginePreset == .localWorldModelV2 else { return }

        // Step 3: Resume live gameplay (press CIRCLE / OPTIONS and verify minimapVisible <= 2.5s)
        v3PausePlanPhase = .resumingGame
        v3StatusText = v3PausePlanPhase.displayNameZh
        let curS1BeforeResume = worldModelV3.latestOutput.s1
        let needResume = sentOptionsToPause || (worldModelV3.latestOutput.valid && (curS1BeforeResume.state == .menu || curS1BeforeResume.state == .map || !v3MinimapVisibleNow()))
        if isConnected && isLiveControl && needResume {
            pressManual("circle", duration: 0.22)
            let resumeStart = Date().timeIntervalSinceReferenceDate
            var retriedOptions = false
            while !Task.isCancelled && isAIRunning && (Date().timeIntervalSinceReferenceDate - resumeStart) < 2.5 {
                try? await Task.sleep(nanoseconds: 140_000_000)
                let s1 = worldModelV3.latestOutput.s1
                if worldModelV3.latestOutput.valid && v3MinimapVisibleNow() && s1.state != .menu && s1.state != .map {
                    break
                }
                if !retriedOptions && (Date().timeIntervalSinceReferenceDate - resumeStart) > 1.25 {
                    retriedOptions = true
                    pressManual("options", duration: 0.18)
                }
            }
        }
        guard !Task.isCancelled, isAIRunning, enginePreset == .localWorldModelV2 else { return }

        // Step 4: Align `currentStepIndex` against live S1 GameState and launch 60Hz pure-ANE control!
        v3PausePlanPhase = .aligningStep
        v3StatusText = v3PausePlanPhase.displayNameZh
        let nowTs = Date().timeIntervalSinceReferenceDate
        worldModelV3.applyPausePlan(goalText: goalPrompt, steps: plannedSteps, nowTs: nowTs)
        v3PausePlanSteps = plannedSteps
        v3GoalText = worldModelV3.currentGoalText
        let stepSnap = worldModelV3.latestOutput.v3
        let stepIdxDisplay = max(1, stepSnap.pausePlanStepIndex + 1)
        let stepLabelDisplay = plannedSteps.indices.contains(stepSnap.pausePlanStepIndex)
            ? plannedSteps[stepSnap.pausePlanStepIndex].label
            : (plannedSteps.first?.label ?? "執行中")

        v3PausePlanPhase = .active
        v3StatusText = worldModelV3.statusSummary
        currentDecisionSource = "🧠 V3 運行中｜Step [\(stepIdxDisplay)/\(plannedSteps.count)] \(stepLabelDisplay)"
        statusMessage = "🧠 V3 Pause-to-Plan 完成（Step \(stepIdxDisplay)/\(plannedSteps.count)：\(stepLabelDisplay)）"
        appendTimeline(
            source: "🧠 V3 Pause-to-Plan",
            detail: "\(s2SummaryNote) → 對齊 Step [\(stepIdxDisplay)/\(plannedSteps.count)] \(stepLabelDisplay)（0% GPU 啟動）"
        )
    }

    // MARK: - V2.2 On-Demand GPU Local MLX VLM Escalation (0% GPU When Idle)

    private static func buttonMaskForV3VLM(_ buttonName: String) -> UInt32 {
        switch buttonName.lowercased() {
        case "cross": return UInt32(CB_BTN_CROSS)
        case "circle": return UInt32(CB_BTN_CIRCLE)
        case "square": return UInt32(CB_BTN_SQUARE)
        case "triangle": return UInt32(CB_BTN_TRIANGLE)
        case "options": return UInt32(CB_BTN_OPTIONS)
        case "dpad_up", "up": return UInt32(CB_BTN_DPAD_UP)
        case "dpad_down", "down": return UInt32(CB_BTN_DPAD_DOWN)
        case "dpad_left", "left": return UInt32(CB_BTN_DPAD_LEFT)
        case "dpad_right", "right": return UInt32(CB_BTN_DPAD_RIGHT)
        case "l1": return UInt32(CB_BTN_L1)
        case "r1": return UInt32(CB_BTN_R1)
        default: return 0
        }
    }

    private var v3LastAutoHardExampleTs: TimeInterval = 0

    /// Automatically logs VLM-detected S1 blind spots (e.g. Photo Mode / sub-menu misclassified as driving/on-foot)
    /// into `world_model/v3_hard_examples/{frames,labels.jsonl}` for V3 training & rule graduation.
    private func recordV3HardExampleFromVLM(
        jpegData: Data,
        s1Predicted: V3S1State,
        groundTruthS1: String,
        subLabel: String,
        button: String,
        vlmReason: String,
        minimapVisible: Bool
    ) {
        let nowTs = Date().timeIntervalSinceReferenceDate
        guard (nowTs - v3LastAutoHardExampleTs) >= 15.0 else { return }
        v3LastAutoHardExampleTs = nowTs
        let projDir = resolvedProjectDir()
        DispatchQueue.global(qos: .utility).async {
            let fm = FileManager.default
            let projURL = URL(fileURLWithPath: projDir)
            let wmRoot = projURL.appendingPathComponent("world_model", isDirectory: true)
            let legacyWmRoot = projURL.appendingPathComponent("world_model_v1", isDirectory: true)
            let chosenRoot = (fm.fileExists(atPath: wmRoot.path) || !fm.fileExists(atPath: legacyWmRoot.path)) ? wmRoot : legacyWmRoot
            let baseDir = chosenRoot.appendingPathComponent("v3_hard_examples", isDirectory: true)
            let framesDir = baseDir.appendingPathComponent("frames", isDirectory: true)
            try? FileManager.default.createDirectory(at: framesDir, withIntermediateDirectories: true)
            let df = DateFormatter()
            df.dateFormat = "yyyyMMdd_HHmmss"
            let stamp = df.string(from: Date())
            let safeSub = subLabel.replacingOccurrences(of: " ", with: "_")
            let fname = "\(stamp)_auto_\(safeSub).jpg"
            let frameURL = framesDir.appendingPathComponent(fname)
            try? jpegData.write(to: frameURL, options: .atomic)

            let iso = ISO8601DateFormatter().string(from: Date())
            let rec: [String: Any] = [
                "timestamp": iso,
                "imagePath": "frames/\(fname)",
                "source": "vlm_teacher_auto",
                "s1Predicted": s1Predicted.rawValue,
                "groundTruthS1": groundTruthS1,
                "subLabel": subLabel,
                "minimapVisible": minimapVisible,
                "expectedAction": ["button": button, "r2": 0.0, "l2": 0.0, "lx": 0.0, "ly": 0.0],
                "workaroundRule": "assist.no_minimap_menu_escape",
                "note": vlmReason,
                "sampleWeight": 6.0
            ]
            if let lineData = try? JSONSerialization.data(withJSONObject: rec),
               var line = String(data: lineData, encoding: .utf8) {
                line.append("\n")
                let labelsURL = baseDir.appendingPathComponent("labels.jsonl")
                if let fh = try? FileHandle(forWritingTo: labelsURL) {
                    fh.seekToEndOfFile()
                    fh.write(Data(line.utf8))
                    try? fh.close()
                } else {
                    try? Data(line.utf8).write(to: labelsURL, options: .atomic)
                }
            }
        }
    }

    private func runV3LocalMLXVLMAssist(request: WorldModelV3Pipeline.VLMAssistRequest, isLive: Bool) async {
        defer { v3VLMAssistInFlight = false }
        guard enginePreset == .localWorldModelV2, isAIRunning, worldModelV3.vlmAssistEnabled, !isPureTrainingMode, !isHumanTakingOver, (Date().timeIntervalSinceReferenceDate - lastHumanActiveTime) >= 1.5 else { return }
        guard let cg = decoder.latestCGImage(),
              let jpegData = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 512, quality: 0.60) else {
            return
        }

        let localModel = isLocalMetaVLMEnabled ? localMetaVLMModelID : nil
        localMetaVLMStatus = "🧠 V3 喚醒 GPU MLX VLM：\(request.reasonZh)"
        computeProfiler.tickBlock("v3_vlm")

        let promptGoal: String
        if request.activeNodeId == "sell_car_menu" {
            promptGoal = "目前在給點顏色噴漆店賣車選單：請選擇「出售載具」(Sell Vehicle) 並按 cross (✕) 確認賣車賺錢；若已賣出完成請按 circle (○) 離開返回遊戲。"
        } else if request.isMenuAssist {
            promptGoal = "退出選單返回遊戲（非搜尋商店）：目前 V3 世界模型停在暫停選單、地圖或攝影工坊，請按 circle (○) 關閉選單返回實況遊戲。"
        } else {
            promptGoal = "目前 V3 世界模型因「\(request.brokenRule)」連續卡住 \(request.consecutiveBreaks) 次（S1=\(request.s1State.rawValue)，節點=\(request.activeNodeId)）。若停在選單/地圖請按 circle (○) 退出返回遊戲，若已在實戰請回報 gameplay。"
        }

        do {
            let nav = try await System2Deliberator.requestVLMMenuNav(
                jpegData: jpegData,
                goal: promptGoal,
                modelID: localModel
            )
            computeProfiler.record(lane: "GPU", task: "V3 MLX VLM", durationMs: Double(max(10, nav.latencyMs)))
            computeProfiler.tickBlock("v3_vlm")

            guard enginePreset == .localWorldModelV2, isAIRunning, !isHumanTakingOver else {
                localMetaVLMStatus = "💤 休眠中（V3 按需喚醒 · 0% GPU）"
                return
            }

            if !nav.isGameplay, let btn = nav.normalizedButton {
                let mask = Self.buttonMaskForV3VLM(btn)
                if isLive && mask != 0 {
                    v3VLMOverrideButtonMask = mask
                    v3VLMOverrideKeyName = btn
                    v3VLMOverrideUntilTs = Date().timeIntervalSinceReferenceDate + 0.26
                }
                if request.activeNodeId == "sell_car_menu"
                    && (nav.reason.contains("沒有興趣") || nav.reason.contains("無法出售") || nav.reason.contains("個人載具")) {
                    worldModelV3.notifyUnsellableVehicle(nowTs: Date().timeIntervalSinceReferenceDate)
                    appendTimeline(source: "🚫 V3 VLM 賣車", detail: "VLM 偵測此車無法出售（\(nav.reason)）→ 自動下車換偷街車")
                }
                // Auto-log V3 Hard Example whenever local VLM catches a menu/photo-mode that S1 misclassified as gameplay!
                if request.s1State == .inVehicle || request.s1State == .onFoot || request.s1State == .indoors {
                    let isPhoto = nav.reason.contains("攝影") || nav.highlighted.contains("鏡頭") || nav.reason.contains("PHOTO_MODE")
                    recordV3HardExampleFromVLM(
                        jpegData: jpegData,
                        s1Predicted: request.s1State,
                        groundTruthS1: nav.screenType == "map_menu" ? "map" : "menu",
                        subLabel: isPhoto ? "photo_mode_studio" : nav.screenType,
                        button: btn,
                        vlmReason: nav.reason,
                        minimapVisible: v3MinimapVisibleNow()
                    )
                }
                let detail = "V3 GPU MLX VLM（\(request.reasonZh)）→ 畫面=\(nav.screenType) 按 [\(btn)]（\(nav.reason)）"
                v3StatusText = "🧠 VLM 協助：按 [\(btn)]"
                appendTimeline(source: "🧠 V3 MLX VLM", detail: detail, latencyMs: nav.latencyMs)
            } else if !request.isMenuAssist {
                // Rule loop breaker escalated during live gameplay -> pivot S2 intent chain ONLY when not in steal_and_sell_car!
                let curPreset = worldModelV3.latestOutput.s2.presetKey
                if curPreset == "steal_and_sell_car" {
                    let detail = "V3 GPU MLX VLM（\(request.reasonZh)）→ 維持 steal_and_sell_car 6階段任務不降級（\(nav.reason)）"
                    v3StatusText = "🧠 VLM 保持賣車任務"
                    appendTimeline(source: "🧠 V3 MLX VLM", detail: detail, latencyMs: nav.latencyMs)
                } else {
                    let nextGoal: String = {
                        if request.s1State == .inVehicle {
                            return "drive_cruise"
                        }
                        if request.activeNodeId == "enter_car" || request.activeNodeId == "approach_car" || request.brokenRule == "ENTER_CAR_TRIANGLE" {
                            return "on_foot_explore"
                        }
                        return (worldModelV3.currentGoalText == "on_foot_explore") ? "find_car_and_cruise" : "on_foot_explore"
                    }()
                    worldModelV3.setGoal(nextGoal)
                    v3GoalText = worldModelV3.currentGoalText
                    let detail = "V3 GPU MLX VLM（\(request.reasonZh)）→ 實戰脫困切換 S2 意圖鏈為「\(nextGoal)」（\(nav.reason)）"
                    v3StatusText = "🧠 VLM 切換 S2 → \(nextGoal)"
                    appendTimeline(source: "🧠 V3 MLX VLM", detail: detail, latencyMs: nav.latencyMs)
                }
            } else {
                appendTimeline(
                    source: "🧠 V3 MLX VLM",
                    detail: "V3 GPU MLX VLM 確認已在實戰畫面（\(nav.reason)），交還純 ANE 控制",
                    latencyMs: nav.latencyMs
                )
            }
            localMetaVLMStatus = "💤 休眠中（上次 V3 協助 \(nav.latencyMs)ms · 0% GPU）"
        } catch {
            localMetaVLMStatus = "💤 休眠中（V3 MLX VLM 略過：\(error.localizedDescription)）"
        }
    }

    // MARK: - Dual-Brain AI Loop

    private func runAILoop() async {
        let availableKeys = [
            "move_forward", "move_back", "move_left", "move_right",
            "l_rotate_cw", "l_rotate_ccw", "l_hold_here",
            "r_up", "r_down", "r_left", "r_right", "r_rotate_cw", "r_rotate_ccw", "r_hold_here",
            "r2", "l2", "cross", "circle", "square", "triangle",
            "l3", "r3", "focus", "options", "touchpad"
        ]

        while !Task.isCancelled && isAIRunning {
            let tickStart = Date().timeIntervalSinceReferenceDate
            let currentModel = model
            let isLocal = currentModel == "multi-branch-router"
                || currentModel == "swift-system0-60hz"
                || currentModel.lowercased().hasPrefix("local-")
                || currentModel.lowercased().contains("d1-omni")
            if !isLocal && apiKey == nil { break }

            // While Layer-0 QTE Reflex or Watchdog unstuck macro is active, pause 30 FPS driving/walking loop!
            if isQTEActive || isWatchdogUnstuckActive {
                try? await Task.sleep(nanoseconds: 50_000_000)
                continue
            }

            // Universal Menu-Intent VLM-Only Handler (applies to ALL lean modes including
            // `local-vlm-menu-only` with `enableLocalS1Jev = false` and `swift-system0-60hz`!):
            // Aligned 1:1 with the exact conditions under which `CleanSellCarController` yields to `.menuOCR`.
            let cvMenuNotDriving = lastANE.cvMode == "menu_or_cutscene"
                && lastANE.cvModeReason != "cinematic_letterbox"
                && !isConfirmedDriving
                && !((v2GoalMode == "sell_car" || v2GoalMode == "city_cruise") && cleanSellCarController.phase == .driveToDropOff)
            let menuNeedsVLMNow = isMenuIntentVLMOnlyActive
                || activeBranch == .menuOCR
                || activeLayerADomain == .d1MenuMap
                || cvMenuNotDriving
            if menuNeedsVLMNow && !isHumanTakingOver {
                if mapSearchState.isRunning || isSettingMapWaypoint || isReturningToGTA6 {
                    try? await Task.sleep(nanoseconds: 350_000_000)
                    continue
                }
                _ = await performVLMMenuNavigation(isLive: isLiveControl)
                try? await Task.sleep(nanoseconds: 550_000_000)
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

            // --- ROUTE 2: CLEAN CLOUD GEMINI ACTION MACRO PLANNER (`gemini-3.8-flash` + Layer 0 QTE Reflex) ---
            if currentModel == "gemini-macro-3.8-flash" || currentModel == "gemini-macro-2.5-flash" {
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
                    let planner = GeminiMacroPlannerClient(apiKey: key, model: "gemini-3.8-flash")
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
                    stats = tokenTracker.record(usage: usage, model: "gemini-3.8-flash", latencyMs: latencyMs)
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
                        stepCostUSD: ModelPricing.forModel("gemini-3.8-flash").costUSD(for: usage),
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

            // --- MULTI-BRANCH MODE ROUTER PATH (Driving S0 / On-Foot CV / Combat / Menu OCR / Wanted / Cloud Escalation) ---
            if currentModel == "multi-branch-router" {
                let locked = AgentBranch(rawValue: lockedBranchID)
                let gpsOut = minimapPID.step(cgImage: cgImage, dt: 0.033)
                let fastCV = FastCVTelemetry(
                    gpsOffset: gpsOut.nearOffset,
                    gpsConfidence: gpsOut.gpsDetected ? 0.9 : 0.0,
                    policeAlert: gpsOut.policeAlert,
                    redGlowRatio: decoder.latestDirectCV().redGlowRatio,
                    pixelDiff: currentPixelDiff
                )
                let confirmedDriving = isConfirmedDriving
                let visionFresh = (Date().timeIntervalSinceReferenceDate - lastFreshVisionSceneTime) < 3.5
                let routed = branchRouter.route(BranchRoutingInput(
                    ane: lastANE,
                    gps: gpsOut,
                    fastCV: fastCV,
                    cachedVisionScene: cachedVisionScene,
                    visionSceneIsFresh: visionFresh,
                    isConfirmedDriving: confirmedDriving,
                    isHumanTakingOver: isHumanTakingOver,
                    isReflexActive: isWatchdogUnstuckActive || lastANE.qteType != "none",
                    isCloudEscalating: isCloudEscalating,
                    lockedBranch: locked
                ))
                activeBranch = routed

                if routed == .humanTakeover {
                    activeBranchOutputSummary = "🎮 實體手把最高優先接管（已同步錄製）"
                    try? await Task.sleep(nanoseconds: 33_000_000)
                    continue
                }
                if routed == .reflexInterrupt {
                    activeBranchOutputSummary = "⚡ Layer-0 反射／脫困中斷執行中"
                    try? await Task.sleep(nanoseconds: 33_000_000)
                    continue
                }
                if routed == .cloudEscalation {
                    activeBranchOutputSummary = "☁️ 等待雲端大腦回覆高層策略..."
                    try? await Task.sleep(nanoseconds: 100_000_000)
                    continue
                }

                if routed == .menuOCR || cachedVisionScene == "menu" {
                    _ = await performVLMMenuNavigation(isLive: isLiveControl)
                    aiActionFPS = 2.0
                    try? await Task.sleep(nanoseconds: 550_000_000)
                    continue
                }

                let branchOutput: BranchOutput
                switch routed {
                case .driving:
                    let rawDrv = DrivingSystem0Policy.infer(gps: gpsOut, ane: lastANE, evadePolice: false)
                    let trust = lastANE.cameraAlignment.depthTrust
                    let routeErr = gpsOut.gpsDetected ? lastS0RouteHeadingErr : nil
                    var drvSteer = rawDrv.steer
                    var drvThrottle = rawDrv.throttle
                    var drvBrake = rawDrv.brake
                    var drvReason = rawDrv.reason
                    if trust < 0.50 {
                        // Unaligned camera: ignore Depth steering, steer by minimap routeHeadingErr (or GPS PID).
                        drvSteer = routeErr ?? (gpsOut.gpsDetected ? Double(gpsOut.leftX) / 32767.0 : 0.0)
                        drvReason += "+低信任忽略Depth(\(Int((trust * 100).rounded()))%)"
                    } else if trust < 0.70 {
                        let w = (trust - 0.50) / 0.20
                        let baseSteer = routeErr ?? (gpsOut.gpsDetected ? Double(gpsOut.leftX) / 32767.0 : 0.0)
                        drvSteer = baseSteer * (1.0 - w) + rawDrv.steer * w
                        drvReason += "+Depth過渡(\(Int((trust * 100).rounded()))%)"
                    } else if let flowTTC = lastANE.cameraAlignment.flowTTCSeconds, flowTTC <= 1.1 {
                        drvThrottle = 0.0
                        drvBrake = max(drvBrake, 0.85)
                        drvSteer = lastANE.depthSteerBias != 0 ? lastANE.depthSteerBias : drvSteer
                        drvReason += "+光流TTC急煞(\(String(format: "%.1f", flowTTC))s)"
                    }
                    // Enforce rx = 0, ry = 0 during normal cruising so GTA camera doesn't spin or flip Depth.
                    branchOutput = .driving(DrivingBranchOutput(
                        steer: max(-1.0, min(1.0, drvSteer)),
                        throttle: drvThrottle,
                        brake: drvBrake,
                        handbrake: rawDrv.handbrake,
                        cameraYaw: 0.0,
                        targetSpeed: drvThrottle,
                        reason: drvReason
                    ))
                case .wantedEvasion:
                    if confirmedDriving {
                        let rawDrv = DrivingSystem0Policy.infer(gps: gpsOut, ane: lastANE, evadePolice: true)
                        let trust = lastANE.cameraAlignment.depthTrust
                        let routeErr = gpsOut.gpsDetected ? lastS0RouteHeadingErr : nil
                        var drvSteer = rawDrv.steer
                        var drvThrottle = rawDrv.throttle
                        var drvBrake = rawDrv.brake
                        var drvReason = rawDrv.reason
                        if trust < 0.50 {
                            drvSteer = routeErr ?? (gpsOut.gpsDetected ? Double(gpsOut.leftX) / 32767.0 : 0.0)
                        } else if trust < 0.70 {
                            let w = (trust - 0.50) / 0.20
                            let baseSteer = routeErr ?? (gpsOut.gpsDetected ? Double(gpsOut.leftX) / 32767.0 : 0.0)
                            drvSteer = baseSteer * (1.0 - w) + rawDrv.steer * w
                        } else if let flowTTC = lastANE.cameraAlignment.flowTTCSeconds, flowTTC <= 1.1 {
                            drvThrottle = 0.0
                            drvBrake = max(drvBrake, 0.85)
                            drvReason += "+光流TTC急煞"
                        }
                        branchOutput = .wantedEvasion(DrivingBranchOutput(
                            steer: max(-1.0, min(1.0, drvSteer)),
                            throttle: drvThrottle,
                            brake: drvBrake,
                            handbrake: rawDrv.handbrake,
                            cameraYaw: 0.0,
                            targetSpeed: drvThrottle,
                            reason: drvReason
                        ))
                    } else {
                        branchOutput = .onFoot(OnFootCVPolicy.infer(ane: lastANE, evadePolice: true, gps: decoder.latestDirectCV()))
                    }
                case .onFootCV:
                    var footOut = OnFootCVPolicy.infer(ane: lastANE, evadePolice: false, gps: decoder.latestDirectCV())
                    let trav = lastANE.traversability
                    let nowTrav = Date().timeIntervalSinceReferenceDate
                    if trav.action != .walkClear && trav.confidence >= 0.55 && !isQTEActive && !isHumanTakingOver && cachedVisionScene != "menu" {
                        var moveX = footOut.moveX
                        var interact = footOut.interactButton
                        var reason = footOut.reason
                        switch trav.action {
                        case .vaultClimb:
                            reason += " | \(trav.action.displayZh): \(trav.reasonZh)"
                            if trav.shouldTapJump && (nowTrav - lastVaultSquareTapAt) >= 1.5 {
                                lastVaultSquareTapAt = nowTrav
                                interact = "square"
                                reason += " [按□翻越]"
                            }
                        case .climbStairs:
                            moveX = max(-1.0, min(1.0, moveX * 0.7 + trav.recommendedSteer * 0.3))
                            reason += " | \(trav.action.displayZh): \(trav.reasonZh)"
                        case .detourLeft, .detourRight:
                            moveX = max(-1.0, min(1.0, moveX * 0.4 + trav.recommendedSteer * 0.6))
                            reason += " | \(trav.action.displayZh): \(trav.reasonZh)"
                        case .walkClear:
                            break
                        }
                        footOut = OnFootBranchOutput(
                            moveX: moveX,
                            moveY: footOut.moveY,
                            sprint: footOut.sprint,
                            cameraYaw: footOut.cameraYaw,
                            interactButton: interact,
                            reason: reason
                        )
                    }
                    branchOutput = .onFoot(footOut)
                case .combat:
                    let camYaw = max(-1.0, min(1.0, Double(lastANE.cameraCenterRightX) / 32767.0))
                    branchOutput = .combat(CombatBranchOutput(
                        aimYaw: camYaw, aimPitch: 0.0,
                        aimL2: true, fireR2: abs(camYaw) < 0.25,
                        coverR1: false, reloadCircle: false,
                        reason: "目標鎖定戰鬥"
                    ))
                case .menuOCR:
                    branchOutput = .menu(MenuOCRClosedLoopPolicy.infer(ane: lastANE, shortTermGoal: shortTermGoal))
                case .cutsceneDialogue:
                    let nowWake = Date().timeIntervalSinceReferenceDate
                    if cutsceneEnteredAt == 0 { cutsceneEnteredAt = nowWake }
                    if (nowWake - cutsceneEnteredAt) >= 2.2 && (nowWake - lastIdleCameraWakeAt) >= 10.0 {
                        lastIdleCameraWakeAt = nowWake
                        idleCameraWakeUntil = nowWake + 0.42
                        appendTimeline(source: "🎥 電影鏡頭", detail: "疑似 GTA 閒置電影鏡頭，輕推搖桿喚醒（零按鍵）")
                    }
                    if nowWake < idleCameraWakeUntil {
                        branchOutput = .onFoot(OnFootBranchOutput(
                            moveX: 0.0, moveY: -0.28,
                            sprint: false, cameraYaw: 0.45, interactButton: nil,
                            reason: "🎥 輕推搖桿喚醒閒置電影鏡頭"
                        ))
                    } else {
                        branchOutput = .cutsceneHold(reason: "偵測過場或對話，靜音保護不亂按")
                    }
                default:
                    branchOutput = .cutsceneHold(reason: "待命")
                }

                let packet = safetyArbiter.arbitrate(output: branchOutput)
                lastBranchOutput = branchOutput
                lastArbitratedPacket = packet
                lastAppliedR2 = Int(packet.r2State)
                lastAppliedL2 = Int(packet.l2State)
                lastAppliedLX = Int(packet.leftX)
                activeBranchOutputSummary = packet.summary
                currentDecisionSource = "\(routed.displayNameZh) → \(packet.summary)"

                let liveNow = Date().timeIntervalSinceReferenceDate
                if liveNow - lastLiveTraceLogTime >= 0.20 {
                    lastLiveTraceLogTime = liveNow
                    let aiSnap = ControllerActionSnapshot(
                        connected: true,
                        active: !packet.activeKeys.isEmpty || packet.r2State > 0 || packet.l2State > 0 || abs(Int(packet.leftX)) > 3000 || abs(Int(packet.leftY)) > 3000,
                        keys: Array(packet.activeKeys),
                        lx: packet.leftX,
                        ly: packet.leftY,
                        rx: packet.rightX,
                        ry: packet.rightY,
                        l2: packet.l2State,
                        r2: packet.r2State
                    )
                    let diff = latestHumanAction.active ? ShadowActionDiff.compare(ai: aiSnap, human: latestHumanAction, isDriving: routed == .driving) : nil
                    recordDecisionTreeTrace(
                        mode: isLiveControl ? "live" : "dry_run",
                        aiAction: aiSnap,
                        jevMeta: lastJev,
                        r2SafetyBlocked: false,
                        qteTriggered: isQTEActive,
                        shadowDiff: diff
                    )
                }

                if isLiveControl {
                    let holdSec: TimeInterval = (routed == .menuOCR) ? 0.14 : 0.08
                    let exp = Date().addingTimeInterval(holdSec)
                    activeKeyExpirations = Dictionary(uniqueKeysWithValues: packet.activeKeys.map { ($0, exp) })
                    aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                        r2State: packet.r2State,
                        l2State: packet.l2State,
                        leftX: packet.leftX,
                        leftY: packet.leftY,
                        rightX: packet.rightX,
                        rightY: packet.rightY,
                        buttons: Array(packet.activeKeys),
                        pulseTimeout: holdSec,
                        corneringCapped: false
                    )
                    aiAnalogExpiresAt = exp
                    syncControllerPacket60Hz()
                }

                stepCounter += 1
                aiActionFPS = (routed == .menuOCR) ? 2.0 : 30.0
                let sleepNs: UInt64 = (routed == .menuOCR) ? 450_000_000 : 33_000_000
                try? await Task.sleep(nanoseconds: sleepNs)
                continue
            }

            // --- PURE SWIFT ZERO-COPY SYSTEM 0 60Hz PATH (driven directly inside syncControllerPacket60Hz at <0.2ms!) ---
            if currentModel == "swift-system0-60hz" {
                try? await Task.sleep(nanoseconds: 50_000_000)
                continue
            }

            // --- LOCAL POLICY STUDIO / LEROBOT ACT 30Hz PATH (`http://127.0.0.1:8788`) ---
            if currentModel == "local-act-30hz" || currentModel == "local-policy-studio-30hz" {
                let isPolicyStudio = (currentModel == "local-policy-studio-30hz")
                if isHumanTakingOver {
                    actNeedsReset = true
                    try? await Task.sleep(nanoseconds: 33_000_000)
                    continue
                }
                if actNeedsReset {
                    if !(await actPolicyClient.isReady()) {
                        statusMessage = isPolicyStudio
                            ? "⏳ 正在啟動 PolicyStudio 熱切換伺服器 (127.0.0.1:8788)..."
                            : "⏳ 正在啟動本地 ACT 伺服器 (127.0.0.1:8788)..."
                        let repoRoot = FileManager.default.currentDirectoryPath
                        await Task.detached(priority: .utility) {
                            let fm = FileManager.default
                            let proc = Process()
                            if isPolicyStudio {
                                let rootDir = "\(repoRoot)/policy_studio"
                                let hasRoot = fm.fileExists(atPath: rootDir)
                                let baseDir = hasRoot ? rootDir : "\(repoRoot)/archive/policy_studio"
                                let studioPy = "\(baseDir)/.venv/bin/python"
                                proc.executableURL = URL(fileURLWithPath: studioPy)
                                proc.arguments = ["-m", "policy_studio.server"]
                                proc.currentDirectoryURL = URL(fileURLWithPath: hasRoot ? repoRoot : "\(repoRoot)/archive")
                            } else {
                                let rootDir = "\(repoRoot)/lerobot_ps5"
                                let baseDir = fm.fileExists(atPath: rootDir) ? rootDir : "\(repoRoot)/archive/lerobot_ps5"
                                proc.executableURL = URL(fileURLWithPath: "\(baseDir)/.venv/bin/python")
                                proc.arguments = ["\(baseDir)/act_server.py"]
                            }
                            proc.standardOutput = FileHandle.nullDevice
                            proc.standardError = FileHandle.nullDevice
                            try? proc.run()
                        }.value
                        try? await Task.sleep(nanoseconds: 1_500_000_000)
                    }
                    await actPolicyClient.resetQueue()
                    if isPolicyStudio {
                        _ = await actPolicyClient.switchBackend(
                            active: policyStudioActiveBackend,
                            shadow: policyStudioShadowBackend
                        )
                    }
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

                    // Driving Heading Lock + ANE 3D Depth & YOLO Obstacle Guard for Local ACT / PolicyStudio:
                    // 1. Zero Right Stick (R) & block look-behind (R3) / weapon wheel (L1) while driving so GTA's
                    //    vehicle camera stays locked straight behind the car hood.
                    // 2. Fuse real-time DepthAnythingV2 + YOLO11n obstacle avoidance so ACT brakes & steers around
                    //    cars/poles/walls even if ACT's pixel policy missed them.
                    var safeR2 = out.r2State
                    var safeL2 = out.l2State
                    var safeLX = out.leftX
                    let safeLY = out.leftY
                    var safeRX = out.rightX
                    var safeRY = out.rightY
                    var safeKeys = out.activeKeyNames
                    var obstacleGuardTag = ""

                    if actScene == "driving" {
                        safeRX = 0 // Enforce rx = 0, ry = 0 during normal cruising so GTA camera doesn't spin or flip Depth
                        safeRY = 0
                        safeKeys.remove("r3") // Never trigger look-behind camera while driving
                        safeKeys.remove("l1") // Never spam weapon wheel while driving

                        let ane = lastANE
                        let trust = ane.cameraAlignment.depthTrust
                        if trust < 0.50 {
                            obstacleGuardTag = " 🧭低信任忽略Depth(\(Int((trust * 100).rounded()))%)"
                        } else if trust < 0.70 {
                            let w = (trust - 0.50) / 0.20
                            if ane.depthAvailable && ane.depthCenterOpen < 0.55 {
                                let biasLX = Int16(max(-26000, min(26000, (ane.depthSteerBias * 26000.0).rounded())))
                                let blend = 0.40 * w
                                safeLX = Int16((Double(safeLX) * (1.0 - blend) + Double(biasLX) * blend).rounded())
                                obstacleGuardTag = " ⚠️Depth過渡(\(Int((trust * 100).rounded()))%)"
                            }
                        } else if let flowTTC = ane.cameraAlignment.flowTTCSeconds, flowTTC <= 1.1 {
                            safeR2 = 0
                            safeL2 = max(safeL2, 200)
                            let avoidLX = Int16(max(-30000, min(30000, (ane.depthSteerBias * 30000.0).rounded())))
                            safeLX = avoidLX != 0 ? avoidLX : (safeLX >= 0 ? 24000 : -24000)
                            obstacleGuardTag = " 🛡️光流TTC急煞(\(String(format: "%.1f", flowTTC))s)"
                        } else if ane.frontCollisionRisk {
                            safeR2 = 0
                            safeL2 = max(safeL2, 185)
                            let avoidLX = Int16(max(-30000, min(30000, (ane.depthSteerBias * 30000.0).rounded())))
                            safeLX = avoidLX != 0 ? avoidLX : (safeLX >= 0 ? 24000 : -24000)
                            obstacleGuardTag = " 🛡️3D+YOLO緊急避障"
                        } else if ane.depthAvailable && ane.depthCenterOpen < 0.55 {
                            let maxGas = UInt8(clamping: Int((ane.depthCenterOpen / 0.55) * 195.0))
                            safeR2 = min(safeR2, maxGas)
                            let biasLX = Int16(max(-26000, min(26000, (ane.depthSteerBias * 26000.0).rounded())))
                            safeLX = Int16((Double(safeLX) * 0.60 + Double(biasLX) * 0.40).rounded())
                            obstacleGuardTag = " ⚠️前方減速微閃"
                        }
                    }

                    if currentLive {
                        // Strict 110ms Heartbeat Idle Reset: if act_server stalls >110ms, controller auto-idles!
                        let heartbeatUntil = Date().addingTimeInterval(0.11)
                        aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                            r2State: safeR2,
                            l2State: safeL2,
                            leftX: safeLX,
                            leftY: safeLY,
                            rightX: safeRX,
                            rightY: safeRY,
                            buttons: Array(safeKeys),
                            pulseTimeout: 0.11,
                            corneringCapped: !obstacleGuardTag.isEmpty
                        )
                        aiAnalogExpiresAt = heartbeatUntil
                        for k in safeKeys where k != "r2" && k != "l2" {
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
                        lastAppliedR2 = Int(safeR2)
                        lastAppliedL2 = Int(safeL2)
                        lastAppliedLX = Int(safeLX)
                        lastAppliedLY = Int(safeLY)
                        if let shSummary = out.shadowSummary {
                            policyStudioShadowSummary = shSummary
                        }
                        if isPolicyStudio {
                            let eff = out.effectiveBackend ?? policyStudioActiveBackend
                            let fbTag = out.usedFallback ? " [Fallback]" : ""
                            currentDecisionSource = "🧩 PolicyStudio[\(eff)]\(fbTag)\(obstacleGuardTag)（\(String(format: "%.1f", out.serverLatencyMs))ms • 鎖R視角）"
                            fastLoopSummary = "🧩 \(eff)[\(actScene)] R2=\(safeR2) L2=\(safeL2) LX=\(safeLX)\(obstacleGuardTag)"
                            drivingControlExplanation = "🧩 PolicyStudio \(eff)（推論 \(String(format: "%.2f", out.serverLatencyMs))ms / RTT \(out.roundTripMs)ms • 🔒禁轉R）\(obstacleGuardTag)：R2=\(Int(Double(safeR2)/2.55))% L2=\(Int(Double(safeL2)/2.55))% LX=\(Int(Double(safeLX)/327.67))%"
                        } else {
                            currentDecisionSource = "🤖 本地 ACT 30Hz\(obstacleGuardTag)（\(String(format: "%.1f", out.serverLatencyMs))ms • 🔒鎖車頭視角）"
                            fastLoopSummary = "🤖 ACT[\(actScene)] R2=\(safeR2) L2=\(safeL2) LX=\(safeLX) 鍵=\(safeKeys.sorted().joined(separator: "+"))\(obstacleGuardTag)"
                            drivingControlExplanation = "🤖 System 1 ACT 30Hz（推論 \(String(format: "%.1f", out.serverLatencyMs))ms / RTT \(out.roundTripMs)ms • 🔒禁轉R）\(obstacleGuardTag)：R2=\(Int(Double(safeR2)/2.55))% L2=\(Int(Double(safeL2)/2.55))% LX=\(Int(Double(safeLX)/327.67))%"
                        }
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
                var fastLoopGridActive = false
                var fastLoopGridOut: OccupancyGridDriver.Output? = nil
                if ane.cvMode == "menu_or_cutscene" && ane.cvModeReason == "ps5_system_overlay" {
                    // Instant pure-local recovery from PS5 Control Center overlay: tap Circle to dismiss overlay!
                    currentDecisionSource = "📋 偵測 PS5 控制中心疊層 → 按 ○ 關閉返回遊戲"
                    if currentLive {
                        aiAnalogOutput = nil
                        aiAnalogExpiresAt = .distantPast
                        activeKeyExpirations["circle"] = Date().addingTimeInterval(0.16)
                        syncControllerPacket60Hz()
                    }
                    try? await Task.sleep(nanoseconds: 650_000_000)
                    continue
                } else if ane.cvMode == "menu_or_cutscene" && ane.cvModeReason == "cinematic_letterbox" {
                    // GTA 6 Idle Cinematic Camera vs Real Story Cutscene:
                    // Never send cinematic_letterbox into VLM Menu Navigation! Gently nudge sticks to exit Idle Camera.
                    let nowWake = Date().timeIntervalSinceReferenceDate
                    if nowWake < idleCameraWakeUntil && currentLive {
                        aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                            r2State: 0, l2State: 0,
                            leftX: 0, leftY: -9000,
                            rightX: 14000, rightY: 0,
                            buttons: [],
                            pulseTimeout: 0.35,
                            corneringCapped: false
                        )
                        aiAnalogExpiresAt = Date().addingTimeInterval(0.35)
                        syncControllerPacket60Hz()
                    }
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    continue
                } else if isMenuIntentVLMOnlyActive || activeBranch == .menuOCR || (ane.cvMode == "menu_or_cutscene" && ane.cvModeReason != "cinematic_letterbox") || cachedVisionScene == "menu" || cachedVisionScene == "menu_or_cutscene" || lastJev?.sceneState == "menu_or_cutscene" {
                    // LOCAL VLM MENU NAVIGATION ONLY: All other AI/Jev/S0 feedback is silenced while in menu!
                    // If VLM Map Search or Session Guardian is already driving the menu, simply wait without double-pressing.
                    if mapSearchState.isRunning || isSettingMapWaypoint || isReturningToGTA6 {
                        try? await Task.sleep(nanoseconds: 350_000_000)
                        continue
                    }
                    _ = await performVLMMenuNavigation(isLive: currentLive)
                    try? await Task.sleep(nanoseconds: 550_000_000)
                    continue
                } else if cachedVisionScene == "on_foot" || cachedVisionScene == "combat" {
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
                } else {
                    var tunedR2 = pidOut.r2Throttle
                    var tunedL2 = pidOut.l2Brake
                    var tunedLX = pidOut.leftX

                    if cachedVisionScene == "driving" && OccupancyGridDriver.hasUsableMap(ane.occupancyGrid) {
                        let fallbackHorizonSteer = ane.horizonAim.available ? ane.horizonAim.aimSteer : ane.depthSteerBias
                        let navPts: [DrivingCVCore.BEVRoutePoint] = (liveBEVLocalPlan.gpsPoints.count >= 2)
                            ? liveBEVLocalPlan.gpsPoints
                            : OccupancyGridDriver.synthesizeNavRoute(
                                steerBias: (ane.horizonAim.available && ane.horizonAim.evadingVehicle)
                                    ? ane.horizonAim.aimSteer
                                    : (pidOut.gpsDetected ? pidOut.nearOffset : fallbackHorizonSteer),
                                horizonM: 36.0
                            )
                        let estSpeedMps = ane.occupancyGrid.voValid
                            ? max(ane.occupancyGrid.voSpeedMps, latestSwiftS0MotionEnergy * 145.0)
                            : (latestSwiftS0MotionEnergy * 145.0)
                        let estYawRateRad = ane.occupancyGrid.voValid
                            ? (ane.occupancyGrid.voYawRateDegPerSec * Double.pi / 180.0)
                            : 0.0
                        let gdOut = fastLoopGridDriver.step(
                            snapshot: ane.occupancyGrid,
                            navRoute: navPts,
                            speedMps: estSpeedMps,
                            yawRateRad: estYawRateRad,
                            dt: 1.0 / 30.0
                        )
                        fastLoopGridActive = true
                        fastLoopGridOut = gdOut
                        let finalGdSteer: Double = {
                            if ane.horizonAim.available && ane.horizonAim.evadingVehicle {
                                return max(-1.0, min(1.0, gdOut.steerLx * 0.45 + ane.horizonAim.aimSteer * 0.55))
                            }
                            if ane.horizonAim.available && ane.horizonAim.navAligned {
                                return max(-1.0, min(1.0, gdOut.steerLx * 0.80 + ane.horizonAim.aimSteer * 0.20))
                            }
                            return gdOut.steerLx
                        }()
                        tunedLX = Int16(max(-32767, min(32767, Int((finalGdSteer * 32767.0).rounded()))))
                        let canBrakeNow = (estSpeedMps >= 5.5 && latestSwiftS0MotionEnergy >= 0.032)
                        let horizonImmBrk = ane.horizonAim.available && ane.horizonAim.imminentCollision
                        if gdOut.brakeL2 >= 0.10 || horizonImmBrk {
                            tunedR2 = 0
                            let reqBrk = horizonImmBrk ? max(gdOut.brakeL2, 0.72) : gdOut.brakeL2
                            tunedL2 = canBrakeNow
                                ? UInt8(max(45, min(235, Int((reqBrk * 255.0).rounded()))))
                                : 0
                        } else {
                            tunedL2 = 0
                            let rawR2 = Int((gdOut.throttleR2 * 255.0).rounded())
                            let minFloor = (estSpeedMps < 4.0 && gdOut.freeDistM >= 5.0) ? 120 : 0
                            tunedR2 = UInt8(max(minFloor, min(255, rawR2)))
                        }
                    } else {
                        // Fuse M4 ANE 3D Road Depth (DepthAnythingV2) gated by cameraAlignment.depthTrust hysteresis!
                        let trust = ane.cameraAlignment.depthTrust
                        if ane.depthAvailable && trust >= 0.50 {
                            let depthSteer = Int16(max(-28000, min(28000, (ane.depthSteerBias * 26000.0).rounded())))
                            if trust >= 0.70, let flowTTC = ane.cameraAlignment.flowTTCSeconds, flowTTC <= 1.1 {
                                tunedR2 = 0
                                tunedL2 = max(tunedL2, 185)
                                tunedLX = depthSteer != 0 ? depthSteer : tunedLX
                            } else if trust >= 0.70 && ane.frontCollisionRisk {
                                tunedR2 = min(tunedR2, 85)
                                tunedL2 = max(tunedL2, 110)
                                tunedLX = depthSteer
                            } else if !pidOut.gpsDetected {
                                let w = trust >= 0.70 ? 1.0 : ((trust - 0.50) / 0.20)
                                tunedLX = Int16((Double(tunedLX) * (1.0 - w) + Double(depthSteer) * w).rounded())
                            } else {
                                // Linear ramp in 0.50..0.70; full 30% Depth blend at >= 0.70
                                let w = trust >= 0.70 ? 0.30 : (0.30 * ((trust - 0.50) / 0.20))
                                tunedLX = Int16((Double(pidOut.leftX) * (1.0 - w) + Double(depthSteer) * w).rounded())
                            }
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
                        rightX: 0,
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

                    let aiSnap = ControllerActionSnapshot(
                        connected: true,
                        active: !analog.buttons.isEmpty || analog.r2State > 0 || analog.l2State > 0 || abs(Int(analog.leftX)) > 3000 || abs(Int(analog.leftY)) > 3000,
                        keys: analog.buttons,
                        lx: analog.leftX,
                        ly: analog.leftY,
                        rx: analog.rightX,
                        ry: analog.rightY,
                        l2: analog.l2State,
                        r2: analog.r2State
                    )
                    let diff = latestHumanAction.active ? ShadowActionDiff.compare(ai: aiSnap, human: latestHumanAction, isDriving: cachedVisionScene == "driving") : nil
                    recordDecisionTreeTrace(
                        mode: currentLive ? "live" : "dry_run",
                        aiAction: aiSnap,
                        jevMeta: lastJev,
                        r2SafetyBlocked: false,
                        qteTriggered: isQTEActive,
                        shadowDiff: diff
                    )

                    let steerPct = Int((Double(analog.leftX) / 320.0).rounded())
                    let r2Pct = Int((Double(analog.r2State) / 2.55).rounded())
                    let l2Pct = Int((Double(analog.l2State) / 2.55).rounded())
                    if let gdOut = fastLoopGridOut {
                        lastOccupancyGridDriverOutput = gdOut
                    }
                    if cachedVisionScene == "driving" {
                        if fastLoopGridActive, let gdOut = fastLoopGridOut {
                            let modeStr = (gdOut.mode == 4) ? "緊急防撞" : (gdOut.mode == 3 ? "BEV繞障" : (gdOut.mode == 2 ? "入彎預煞" : (gdOut.mode == 1 ? "MAX150" : "巡航加速")))
                            drivingControlExplanation = "🧭 OccupancyGridDriver[\(modeStr)]：淨空 \(String(format: "%.1f", gdOut.freeDistM))m・車道偏 \(String(format: "%+.1f", gdOut.selectedOffsetM))m → LX=\(steerPct)% R2=\(r2Pct)% L2=\(l2Pct)%"
                        } else if ane.frontCollisionRisk {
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
                        ? (fastLoopGridActive ? "OccupancyGridDriver BEV 格點駕控" : (ane.frontCollisionRisk ? "ANE 3D 碰撞閃避" : (pidOut.gpsDetected ? "HSV+PID 沿 GPS + ANE 3D" : "ANE 3D 找開闊道路巡航")))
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

                if !moduleToggles.enableLocalS1Jev {
                    try? await Task.sleep(nanoseconds: 200_000_000)
                    continue
                }
                do {
                    let fastClient = GeminiDecisionsClient(apiKey: "", model: currentModel)
                    // Feed latest VLM observation/advice + lightweight CV state directly into Local Jev!
                    var vlmHintParts: [String] = []
                    if !lastMetaDiagnosis.isEmpty { vlmHintParts.append("vlm=\(lastMetaDiagnosis.prefix(50))") }
                    if !lastMetaHandling.isEmpty { vlmHintParts.append("advice=\(lastMetaHandling.prefix(40))") }
                    if !microGoal.isEmpty { vlmHintParts.append("micro=\(microGoal.prefix(35))") }
                    let lw = lastANE.lightweightCV.jevStateLine
                    if !lw.isEmpty { vlmHintParts.append(lw) }
                    let enrichedGoal = vlmHintParts.isEmpty ? sGoal : "\(sGoal) | \(vlmHintParts.joined(separator: " "))"

                    let (throttle, steer, analog, latencyMs) = try await fastClient.decideFastTextOnly(
                        cv: cv,
                        cachedScene: cachedVisionScene,
                        stuckSeconds: stuckLowDiffSeconds,
                        shortTermGoal: enrichedGoal,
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
                    let msg = error.localizedDescription
                    // HTTP 503 busy/yielding: show amber warning badge (NOT red error banner) so user sees GPU contention without UI jitter!
                    if msg.contains("503") || msg.lowercased().contains("busy") || msg.lowercased().contains("yielding") {
                        localJevHealthStatus = "⚠️ GPU 讓鎖給 VLM/S2 (503)"
                        try? await Task.sleep(nanoseconds: 250_000_000)
                        continue
                    }
                    errorMessage = "本地 d1 連線中：\(msg)"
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
                        acousticSummary: audioPlayer.latestAcousticAlert().promptSummary,
                        isCompositeImage: stitched != nil,
                        hasDepthPanel: cloudDepthHeatmap != nil,
                        stepNumber: nextStepNumber,
                        goal: lGoal,
                        shortTermGoal: sGoal,
                        microGoal: activeMicroGoal,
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

                let aiSnap = ControllerActionSnapshot(
                    connected: true,
                    active: !displayKeys.isEmpty || (jevMeta?.analogOutput.r2State ?? 0) > 0 || (jevMeta?.analogOutput.l2State ?? 0) > 0 || abs(Int(jevMeta?.analogOutput.leftX ?? 0)) > 3000,
                    keys: displayKeys,
                    lx: jevMeta?.analogOutput.leftX ?? 0,
                    ly: jevMeta?.analogOutput.leftY ?? 0,
                    rx: jevMeta?.analogOutput.rightX ?? 0,
                    ry: jevMeta?.analogOutput.rightY ?? 0,
                    l2: jevMeta?.analogOutput.l2State ?? 0,
                    r2: jevMeta?.analogOutput.r2State ?? 0
                )
                let diff = latestHumanAction.active ? ShadowActionDiff.compare(ai: aiSnap, human: latestHumanAction, isDriving: jevMeta?.sceneState == "driving") : nil
                recordDecisionTreeTrace(
                    mode: currentLive ? "live" : "dry_run",
                    aiAction: aiSnap,
                    jevMeta: jevMeta,
                    r2SafetyBlocked: false,
                    qteTriggered: isQTEActive,
                    shadowDiff: diff
                )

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
