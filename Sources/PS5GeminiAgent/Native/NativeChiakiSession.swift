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

    /// Simplified 3-mode engine preset (default: Pure Local integrating Swift S0 + Local Jev + Local VLM).
    @Published public var enginePreset: StudioEnginePreset = .pureLocal
    @Published public var currentSituation: GameplaySituation = .roaming
    @Published public var currentSituationConfidence: Double = 0.0
    @Published public var model: String = "local-d1-omni-600m"
    @Published public var paceSeconds: Double = 0.033 // 30 FPS target (options: 50/30/20/10/4 FPS)
    @Published public var isConnected: Bool = false
    @Published public var isConnecting: Bool = false
    @Published public var isWakingPS5: Bool = false
    @Published public var isScanningPS5: Bool = false
    @Published public var isAIRunning: Bool = false
    @Published public var isLiveControl: Bool = true
    @Published public var isAudioEnabled: Bool = true
    @Published public var hudHealthPct: Int = -1
    @Published public var hudStaminaPct: Int = 100
    @Published public var hudWantedStars: Int = 0
    @Published public var hudEdgeThreat: String = "none"
    @Published public var acousticAlert: AcousticAlertSnapshot = .quiet
    private let audioPlayer = NativeAudioPlayer(enabled: true)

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
                        _ = await self.ensureLocalJevOnline(forceRestart: false)
                        await self.runLocalMetaVLMLoop()
                    }
                }
            }
        }
    }
    @Published public var availableLocalMetaVLMs: [String] = []
    @Published public var localMetaVLMStatus: String = "待命"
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
        case .cloudJevFlash:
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
    public let computeProfiler = ComputeTimelineProfiler()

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
    private var curriculumLastSeatedAt: TimeInterval = 0
    private var curriculumDriveStallAcc: Double = 0.0
    private var curriculumLastCarSeenAt: TimeInterval = 0
    private var curriculumLastCarErrX: Double = 0.0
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
    private let perceptionScheduler = AdaptivePerceptionScheduler()
    private var lastFreshVisionSceneTime: TimeInterval = 0
    private var lastConfirmedDrivingTime: TimeInterval = 0
    private var lastScanRequestTime: TimeInterval = 0

    /// Multi-signal weighted Vehicle vs On-Foot evaluator with asymmetric hysteresis.
    /// Returns (score in -1.5...1.5, confirmedDriving, concise evidence summary).
    public func evaluateVehicleSafetyEvidence() -> (score: Double, confirmedDriving: Bool, summary: String) {
        if lockedBranchID == AgentBranch.driving.rawValue || lockedBranchID == AgentBranch.wantedEvasion.rawValue {
            return (1.0, true, "手動鎖定載具")
        }
        if lockedBranchID == AgentBranch.onFootCV.rawValue {
            return (-1.0, false, "手動鎖定步行")
        }
        let nowTs = Date().timeIntervalSinceReferenceDate
        var score: Double = 0.0
        var reasons: [String] = []

        // 1. Strict centered ego-vehicle check (calibrated to GTA 6 3rd-person car + large truck/van geometry)
        //    NEVER treat a truck being lockpicked from outside as "already driving"!
        let liveCVNow = decoder.latestDirectCV()
        let lockpickingOutside = isQTEActive
            || leftCrackingMode != .none
            || rightCrackingMode != .none
            || cachedVisionScene == "cracking_minigame"
            || liveCVNow.redGlowRatio >= 0.012
            || liveCVNow.squarePinkRatio >= 0.008
        if lockpickingOutside {
            return (-1.0, false, "🔓 撬車門開鎖中（專心解鎖，禁切駕駛/禁R2L2）")
        }
        let hasCenteredEgoCar = lastANE.detectedObjects.contains { obj in
            let cx = obj.x + obj.w * 0.5
            let standardCar = obj.isVehicle && obj.w >= 0.22 && obj.h >= 0.16 && cx >= 0.34 && cx <= 0.66 && obj.y >= 0.42 && obj.y2 >= 0.72
            let largeTruckOrVan = obj.isVehicle && obj.w >= 0.38 && obj.h >= 0.24 && cx >= 0.26 && cx <= 0.74 && obj.y2 >= 0.76
            return standardCar || largeTruckOrVan
        }
        if hasCenteredEgoCar {
            score += 0.52
            reasons.append("YOLO載具")
        }

        // 2. Standing protagonist check (Vision human + YOLO person near center)
        // HARD VETO: If the standing protagonist is clearly visible outside in the center frame,
        // we are ON FOOT even if a giant bus/SUV fills the background behind Jason!
        // When a large centered ego car IS present, tighten the center band (0.38..0.62, h>=0.36) so
        // companion Lucia entering the passenger door or sidewalk pedestrians never false-veto driving!
        let standingProtagonist = lastANE.characterDetected
            && (hasCenteredEgoCar
                ? (lastANE.characterBoxH >= 0.36 && lastANE.characterCenterX >= 0.38 && lastANE.characterCenterX <= 0.62)
                : (lastANE.characterBoxH >= 0.24 && lastANE.characterCenterX >= 0.28 && lastANE.characterCenterX <= 0.72))
        if standingProtagonist {
            score -= 0.75
            reasons.append("站立主角硬否決")
        }

        // S1 Semantic Veto against parked-truck false-driving:
        // When Jason is standing behind/beside a parked truck (occluded from YOLO), YOLO sees a huge truck
        // and reports cvMode="driving", while BOTH S1 models (d1-omni-600M + Qwen2.5-VL-3B) clearly see he is
        // on foot outside a parked vehicle! Let S1 veto false "driving" so he walks around & presses △ to board!
        let obsEarly = localMetaObservation
        let vlmDrivingEarly = obsEarly.contains("正在駕駛") || obsEarly.contains("正在開車") || obsEarly.contains("駕駛座") || obsEarly.contains("方向盤") || obsEarly.contains("車內")
        let vlmSaysOutsideParkedCar = !vlmDrivingEarly && (
            obsEarly.contains("停著的") || obsEarly.contains("停着的") || obsEarly.contains("靠近車門")
            || obsEarly.contains("按△上車") || obsEarly.contains("步行時") || obsEarly.contains("步行狀態")
        )
        if lastANE.cvMode == "driving" && vlmSaysOutsideParkedCar && (lastJev?.sceneState == "on_foot" || lastJev == nil) {
            return (-0.85, false, "👁️ S1否決停放貨車誤判駕駛（實為車外步行）")
        }

        // 3. ANE CV mode
        if lastANE.cvMode == "driving" {
            score += 0.28
            reasons.append("ANE駕駛")
        } else if lastANE.cvMode == "menu_or_cutscene" {
            let isLetterbox = (lastANE.cvModeReason == "cinematic_letterbox")
            let aneMenuFalsePositive = !isLetterbox && (lastANE.detectedObjects.count >= 2 || latestSwiftS0MotionEnergy > 0.015)
            if !aneMenuFalsePositive {
                score -= 0.45
                reasons.append(isLetterbox ? "電影黑邊" : "選單畫面")
            }
        }

        // 4. Swift S0 mode classifier (causal-optimized)
        if swiftS0Mode == "driving" && swiftS0ModeConf >= 0.60 {
            score += 0.28
            reasons.append("S0駕駛")
        } else if swiftS0Mode == "on_foot" && swiftS0ModeConf >= 0.65 {
            score -= 0.28
            reasons.append("S0步行")
        }

        // 5. Jev & cached vision scene
        let freshVisionDriving = (nowTs - lastFreshVisionSceneTime) < 4.5 && cachedVisionScene == "driving"
        let jevDrivingSignal = (currentSituation == .drivingCruising)
            || (lastJev?.sceneState == "driving")
            || (lastJev?.routeChoice == "fast_driving_cv")
        if freshVisionDriving || jevDrivingSignal {
            score += 0.22
            reasons.append("Jev駕駛")
        }

        // 6. Local VLM semantic confirmation (Qwen2.5-VL-3B updates every ~5s)
        // CRITICAL: While already latched in driving, ignore stale VLM on-foot text unless real-time 60Hz standingProtagonist is also seen!
        let obs = localMetaObservation
        let vlmDrivingSignal = obs.contains("正在駕駛") || obs.contains("正在開車") || obs.contains("駕駛座") || obs.contains("方向盤") || obs.contains("車內")
        let vlmOnFootSignal = !vlmDrivingSignal && (obs.contains("步行") || obs.contains("走路") || obs.contains("站") || obs.contains("人行道") || obs.contains("牆邊") || obs.contains("徒步"))
        if vlmDrivingSignal {
            score += 0.34
            reasons.append("VLM駕駛")
        } else if vlmOnFootSignal && (!lastDrivingLatched || standingProtagonist) {
            score -= 0.34
            reasons.append("VLM步行")
        }

        // Asymmetric hysteresis: enter driving >= +0.45 (NEVER if standingProtagonist!), stay driving while score >= -0.20 && !standingProtagonist
        let recentlyConfirmed = (nowTs - lastConfirmedDrivingTime) < 2.2
        let confirmed: Bool
        if standingProtagonist {
            confirmed = false
        } else if lastDrivingLatched || recentlyConfirmed {
            confirmed = score >= -0.20
        } else {
            confirmed = score >= 0.45
        }
        let summary = reasons.isEmpty ? "無明確載具訊號" : reasons.prefix(3).joined(separator: "+")
        return (score, confirmed, summary)
    }

    public var isConfirmedDriving: Bool {
        evaluateVehicleSafetyEvidence().confirmedDriving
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
                self.localJevHealthStatus = "🟢 全本機模型就緒（Jev + 3D + YOLO）"
            } else if online {
                self.localJevHealthStatus = "🟡 本地 Jev 在線（尚缺 \(self.missingLocalModelCount) 個模型）"
            } else if self.missingLocalModelCount == 0 {
                self.localJevHealthStatus = "🟡 模型已全安裝（待啟動本地 Jev）"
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
    private var latestSwiftS0MotionEnergy: Double = 0.05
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
        self.longTermGoal = (initialGoal?.isEmpty == false)
            ? initialGoal!
            : "📍 地圖巡迴挑戰：依序用最短時間抵達 5 個 Vice City 指定地點（步行衝刺或找車開過去皆可，抵達後自動切下一站並檢查完成）"
        self.shortTermGoal = "[站點 1/5] 最速前往「\(firstWP)」（可步行衝刺或上車高速趕路｜已完成 0/5）"

        let loaded = ChiakiHostCredentials.loadFromChiakiPlist()
        self.credentials = loaded
        self.hostIP = ChiakiHostCredentials.loadSavedHostIP() ?? loaded?.hostIP ?? "192.168.1.100"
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
        decoder.onNeedsIDR = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let bridge = self.bridgePtr, self.isConnected else { return }
                chiaki_bridge_request_idr(bridge)
            }
        }

        // Load persisted AI Tuning mission & historical improvement trajectory
        self.tuningState = AITuningStore.load(projectDir: self.resolvedProjectDir())

        // Start embedded LAN Web Mirror Server on port 8766 for phones/tablets/browsers on the same Wi-Fi!
        let lanServer = NativeLANWebServer(port: 8766, model: self)
        lanServer.start()
        self.lanWebServer = lanServer
        self.lanWebURL = lanServer.lanURLString

        // Automatically discover the paired PS5 on the current LAN subnet on startup
        self.discoverPS5OnLAN(silent: true)

        // Start 60Hz DualSense polling immediately so Bluetooth/USB controller status & HUD highlight work right away
        self.start60HzControllerLoop()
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
        enginePreset = preset
        switch preset {
        case .pureLocal:
            model = "local-d1-omni-600m"
            isMetaAgentEnabled = false
            // Integrate Swift System 0 artifact into Pure Local automatically
            let s0URL = URL(fileURLWithPath: datasetsDirectoryPath).appendingPathComponent("s0_swift_model.json")
            _ = swiftS0Engine.loadArtifact(from: s0URL)
            if !isLocalMetaVLMEnabled {
                microGoal = ""
            }
            if isAIRunning && shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                localMetaVLMLoopTask = Task { [weak self] in
                    guard let self else { return }
                    _ = await self.ensureLocalJevOnline(forceRestart: false)
                    await self.runLocalMetaVLMLoop()
                }
            }
            statusMessage = isLocalMetaVLMEnabled
                ? "🏠 已切換為「1. 純本地」模式（整合 Swift S0 + 本地 Jev + 本地 VLM，零雲端費用）"
                : "🏠 已切換為「1. 純本地」模式（整合 Swift S0 + 本地 Jev，零雲端費用）"
        case .localPlusCloud:
            model = "local-d1-omni-600m"
            if !isMetaAgentEnabled {
                microGoal = ""
            }
            if isAIRunning {
                if shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                    localMetaVLMLoopTask = Task { [weak self] in
                        guard let self else { return }
                        _ = await self.ensureLocalJevOnline(forceRestart: false)
                        await self.runLocalMetaVLMLoop()
                    }
                } else if !shouldRunLocalMetaVLM {
                    localMetaVLMLoopTask?.cancel()
                    localMetaVLMLoopTask = nil
                }
            }
            statusMessage = "⚡ 已切換為「2. 本地 + 雲端（糾錯）」模式（雲端上限每 \(Int(cloudMinIntervalSeconds))s 審計一次）"
        case .cloudJevFlash:
            model = "gemini-decision-1"
            isMetaAgentEnabled = true
            localMetaVLMLoopTask?.cancel()
            localMetaVLMLoopTask = nil
            statusMessage = "☁️ 已切換為「3. 雲端 Jev + Flash」模式（雲端上限每 \(Int(cloudMinIntervalSeconds))s 審計一次）"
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
        let clampedDur = max(5, min(60, durationSec))
        let filename = AITuningStore.makeProofFilename()
        guard let url = AITuningStore.proofFileURL(projectDir: resolvedProjectDir(), filename: filename) else { return }
        guard proofRecorder.start(outputURL: url, width: 854, height: 480) else {
            appendTimeline(source: "🎥 錄影存證", detail: "啟動 H.264 錄影器失敗")
            return
        }
        isRecordingProofVideo = true
        proofRecordingElapsedSec = 0
        proofRecordingMaxSec = clampedDur
        activeProofFilename = filename
        appendTimeline(source: "🎥 錄影存證", detail: "開始錄製 \(clampedDur) 秒佐證影片（\(filename)）")

        proofRecordTask?.cancel()
        proofRecordTask = Task { [weak self] in
            let startTs = Date().timeIntervalSinceReferenceDate
            while !Task.isCancelled {
                guard let self, self.isRecordingProofVideo else { break }
                if let cg = self.decoder.latestCGImage() {
                    self.proofRecorder.append(cgImage: cg)
                }
                let elapsed = Int(Date().timeIntervalSinceReferenceDate - startTs)
                if self.proofRecordingElapsedSec != elapsed {
                    self.proofRecordingElapsedSec = elapsed
                }
                if elapsed >= clampedDur {
                    self.stopProofRecording()
                    break
                }
                try? await Task.sleep(nanoseconds: 33_333_333) // 30 FPS smooth proof MP4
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
        curriculumLastSeatedAt = 0
        curriculumDriveStallAcc = 0.0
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
                                        if v.passed {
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

    public func recordAITuningTrajectory(resultSummary: String, status: String, completionTimeSec: Double? = nil) {
        guard tuningState.isReadyForAI else { return }
        let entry = AITuningEntry(
            timestamp: AITuningStore.nowString(),
            author: tuningState.currentAuthor,
            missionGoal: tuningState.currentGoal.trimmingCharacters(in: .whitespacesAndNewlines),
            observation: tuningState.currentObservation.trimmingCharacters(in: .whitespacesAndNewlines),
            proposedFix: tuningState.currentProposedFix.trimmingCharacters(in: .whitespacesAndNewlines),
            resultSummary: resultSummary.trimmingCharacters(in: .whitespacesAndNewlines),
            status: status.isEmpty ? "已驗證改善" : status,
            proofVideoFilename: tuningState.currentProofVideoFilename,
            curriculumLevel: tuningState.curriculumLevel,
            completionTimeSec: completionTimeSec
        )
        tuningState.history.insert(entry, at: 0)
        tuningState.updatedAt = AITuningStore.nowString()
        AITuningStore.save(tuningState, projectDir: resolvedProjectDir())
        appendTimeline(source: "📈 改善軌跡", detail: "[\(entry.status)] \(entry.missionGoal.prefix(48))")
    }

    public func reloadAITuningFromDisk() {
        tuningState = AITuningStore.load(projectDir: resolvedProjectDir())
    }

    public func startAI() {
        guard !isAIRunning else { return }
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
        errorMessage = nil
        curriculumRunStartTime = Date().timeIntervalSinceReferenceDate
        curriculumLastTickTime = curriculumRunStartTime
        curriculumProgressAcc = 0.0
        curriculumSubPhase = 0
        curriculumLastInteractAt = 0
        curriculumInteractAttemptCount = 0
        curriculumLastSeatedAt = 0
        curriculumDriveStallAcc = 0.0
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
        if autoRecordProofOnStartAI && !isRecordingProofVideo {
            startProofRecording(durationSec: min(60, Int(limitSec) + 2))
        }

        aiLoopTask?.cancel()
        visionLoopTask?.cancel()
        aneLoopTask?.cancel()
        metaAgentLoopTask?.cancel()
        localMetaVLMLoopTask?.cancel()
        system2LoopTask?.cancel()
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
            localMetaVLMLoopTask = Task { [weak self] in
                guard let self else { return }
                _ = await self.ensureLocalJevOnline(forceRestart: false)
                await self.runLocalMetaVLMLoop()
            }
        }
        system2LoopTask = Task { [weak self] in
            guard let self else { return }
            _ = await self.ensureLocalJevOnline(forceRestart: false)
            await self.runSystem2Loop()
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
        localMetaVLMLoopTask?.cancel()
        localMetaVLMLoopTask = nil
        system2LoopTask?.cancel()
        system2LoopTask = nil
        if isLocalMetaVLMEnabled {
            localMetaVLMStatus = "待命"
        }
        // Keep perception + Shadow Prediction + Local S2 VLM alive when still connected to PS5!
        if isConnected && (isShadowPredictionEnabled || isDebugPreviewActive) {
            aneLoopTask = Task { [weak self] in
                await self?.runANEPerceptionLoop()
            }
            if isShadowPredictionEnabled {
                ensureShadowPredictionRunning()
            }
            if shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
                localMetaVLMLoopTask = Task { [weak self] in
                    guard let self else { return }
                    _ = await self.ensureLocalJevOnline(forceRestart: false)
                    await self.runLocalMetaVLMLoop()
                }
            }
        }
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
            if isConnected && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled) && aneLoopTask == nil {
                aneLoopTask = Task { [weak self] in
                    await self?.runANEPerceptionLoop()
                }
            }
            if isConnected && isShadowPredictionEnabled {
                ensureShadowPredictionRunning()
            }
            if isConnected && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled) && shouldRunLocalMetaVLM && localMetaVLMLoopTask == nil {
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

        let isCommandingMovement =
            lastThrottleChoice == "full_gas"
            || lastThrottleChoice == "cruise_half"
            || (aiAnalogOutput?.r2State ?? 0) > 0
            || abs(aiAnalogOutput?.leftY ?? 0) > 5000

        // NEVER trigger Watchdog during lockpicking, QTE, boarding-car animation (8s after △), or waypoint map macro!
        let liveCVForWD = decoder.latestDirectCV()
        let inBoardingWindow = (Date().timeIntervalSinceReferenceDate - lastAutoEnterCarTriangleTime) < 8.0
        let inCrackingOrProtected = leftCrackingMode != .none
            || rightCrackingMode != .none
            || isQTEActive
            || isSettingMapWaypoint
            || inBoardingWindow
            || cachedVisionScene == "cracking_minigame"
            || liveCVForWD.redGlowRatio >= 0.010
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
        if isAIRunning && isLiveControl {
            let nowTs = now.timeIntervalSinceReferenceDate
            let cv = decoder.latestDirectCV()
            let ocrQTE = lastANE.qteType
            let prevQTE = activeQTEType

            let notMenu = (activeBranch != .menuOCR && cachedVisionScene != "menu_or_cutscene" && cachedVisionScene != "menu")
            let promptBtn = lastANE.promptDetected ? lastANE.promptSuggestedButton.lowercased() : "none"
            let promptLower = lastANE.promptText.lowercased()
            let isDangerousPrompt = promptLower.contains("store") || promptLower.contains("buy") || promptLower.contains("purchase") || promptLower.contains("delete") || promptLower.contains("quit")

            if ocrQTE == "mash_square"
                || (notMenu && !isConfirmedDriving && cv.squarePinkRatio >= 0.022)
                || (notMenu && !isDangerousPrompt && promptBtn == "square") {
                activeQTEType = "mash_square"
                qteHoldUntil = nowTs + 0.65
                qteStatusText = "⚡ System-0 QTE：15Hz 狂按 □ 方塊（拉路人/掙脫，Depth/YOLO 暫停）"
            } else if ocrQTE == "lockpick_l" {
                if activeQTEType != "lockpick_l" { leftLockpickController.reset(startingAngle: leftRotateAngle) }
                activeQTEType = "lockpick_l"
                qteHoldUntil = nowTs + 0.85
            } else if ocrQTE == "lockpick_r"
                || cachedVisionScene == "cracking_minigame"
                || (notMenu && !isConfirmedDriving && cv.redGlowRatio >= 0.016) {
                if activeQTEType != "lockpick_r" { rightLockpickController.reset(startingAngle: rightRotateAngle) }
                activeQTEType = "lockpick_r"
                qteHoldUntil = nowTs + 0.85
            } else if ocrQTE == "key_cloner" {
                activeQTEType = "key_cloner"
                qteHoldUntil = nowTs + 0.70
                qteStatusText = "📡 System-0 QTE：遙控器複製訊號對齊（Depth/YOLO 暫停）"
            } else if notMenu && !isDangerousPrompt && ["triangle", "cross", "circle", "l1", "r1"].contains(promptBtn) {
                activeQTEType = "prompt_tap:\(promptBtn)"
                qteHoldUntil = nowTs + 0.28
                qteStatusText = "⚡ System-0 瞬時互動：立刻按 \(promptBtn.uppercased())（\(lastANE.promptText.prefix(20))）"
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
            }
        }

        // --- ULTRA-FAST PURE SWIFT ZERO-COPY SYSTEM 0 + 3-TRACK PARALLEL ARBITER (<0.2ms, ZERO Python/HTTP!) ---
        if !hasLoadedSwiftS0Artifact {
            hasLoadedSwiftS0Artifact = true
            let s0URL = URL(fileURLWithPath: datasetsDirectoryPath).appendingPathComponent("s0_swift_model.json")
            _ = swiftS0Engine.loadArtifact(from: s0URL)
        }
        if (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled), let pb = decoder.latestPixelBuffer() {
            let hasProtagonistNow = lastANE.characterDetected && lastANE.characterBoxH >= 0.24
            let s1VetoParkedTruck = (lastANE.cvMode == "driving")
                && !lastDrivingLatched
                && (lastJev?.sceneState == "on_foot" || localMetaObservation.contains("停著的") || localMetaObservation.contains("停着的") || localMetaObservation.contains("靠近車門"))
            let effectiveS0CVHint = s1VetoParkedTruck ? "on_foot" : lastANE.cvMode
            let (s0State, s0Out) = swiftS0Engine.step(
                pixelBuffer: pb,
                dt: 1.0 / 60.0,
                cvModeHint: effectiveS0CVHint,
                hasProtagonistHint: hasProtagonistNow || s1VetoParkedTruck
            )
            latestSwiftS0MotionEnergy = Double(s0State.motionEnergy)
            swiftS0TickCounter &+= 1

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
                gunshotDetected: acousticAlert.gunshotDetected,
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

            // Do NOT let Swift S0's 2-class mode judge refresh lastConfirmedDrivingTime on its own
            // (prevents on-foot GPS/asphalt frames from unlocking the R2/L2 safety gate and aiming/shooting on foot!).
            if !hasPlayerCarNow && lastANE.cvMode == "on_foot" {
                lastConfirmedDrivingTime = 0
            }

            let hasManualRemoteInput = !activeKeyExpirations.isEmpty || manualLeftStick != nil || manualRightStick != nil
            if isAIRunning && !isHumanTakingOver && !hasManualRemoteInput && !isQTEActive && !isWatchdogUnstuckActive
                && (isS0Primary || arb.snapshot.isParallelFused || arb.snapshot.emergencyBrakeActive) {
                lx = Int16(max(-32767, min(32767, Int((arb.lx * 32767.0).rounded()))))
                ly = Int16(max(-32767, min(32767, Int((arb.ly * 32767.0).rounded()))))
                rx = Int16(max(-32767, min(32767, Int((arb.rx * 32767.0).rounded()))))
                ry = 0
                r2 = UInt8(max(0, min(255, Int((arb.r2 * 255.0).rounded()))))
                l2 = UInt8(max(0, min(255, Int((arb.l2 * 255.0).rounded()))))
            }

            // Throttle UI @Published updates to 10 Hz (every 6th tick @ 60Hz) to eliminate SwiftUI redraw storms!
            if swiftS0TickCounter % 6 == 0 || arb.didTransition {
                swiftS0Mode = s0Out.mode
                swiftS0ModeConf = Double(s0Out.modeConfidence)
                swiftS0ExtractMicros = s0State.extractMicros
                swiftS0InferMicros = s0Out.inferMicros
                computeProfiler.sampleCPUTick(micros: Double(s0State.extractMicros + s0Out.inferMicros))
                if minimapHasDestination != s0State.hasDestination { minimapHasDestination = s0State.hasDestination }
                if abs(minimapDestBearingDeg - Double(s0State.destBearingDeg)) > 2.0 { minimapDestBearingDeg = Double(s0State.destBearingDeg) }
                if abs(minimapDestDistanceNorm - Double(s0State.destDistanceNorm)) > 0.02 { minimapDestDistanceNorm = Double(s0State.destDistanceNorm) }
                if minimapDestSummary != s0State.destSummaryZh { minimapDestSummary = s0State.destSummaryZh }
                // Jev dynamically throttles or boosts Local VLM generation FPS based on scene urgency!
                let (targetVlmFPS, vlmReason): (Double, String) = {
                    if !isAIRunning { return (0.20, "待機 (5.0s/張)") }
                    if isWatchdogUnstuckActive || hudWantedStars >= 1
                        || currentSituation == .combatEngagement || currentSituation == .fleeingPursuit
                        || lastJev?.perceptionHzChoice == "30hz_urgent"
                        || lastJev?.routeChoice == "escalate_cloud" {
                        return (1.0, "⚡ Jev 加速：緊急/戰鬥/通緝/脫困 (1.0 FPS)")
                    }
                    if activeBranch == .menuOCR || (lastJev?.situationConfidence ?? 1.0) < 0.55 {
                        return (0.5, "🔍 Jev 加強：選單/低信心場景 (0.5 FPS)")
                    }
                    if s0Out.canBypassVLM && activeBranch == .driving && !arb.snapshot.emergencyBrakeActive {
                        return (0.125, "🌿 S0 穩定巡航省電 (0.125 FPS)")
                    }
                    return (0.25, "標準巡航 (0.25 FPS)")
                }()
                if abs(jevRequestedVLMFPS - targetVlmFPS) > 0.01 {
                    jevRequestedVLMFPS = targetVlmFPS
                }
                if jevVLMFPSReason != vlmReason {
                    jevVLMFPSReason = vlmReason
                }
                parallelSnapshot = arb.snapshot
                if arb.didTransition {
                    recentSituationTransitions = parallelEngine.transitions()
                    if let latest = recentSituationTransitions.first {
                        appendTimeline(source: "🔀 情況跳轉", detail: "\(latest.from.displayZh) → \(latest.to.displayZh) (\(latest.reason))")
                    }
                }
                if (isS0Primary || arb.snapshot.isParallelFused) && isAIRunning && !isHumanTakingOver && !isQTEActive && !isWatchdogUnstuckActive {
                    lastAppliedLX = Int(lx)
                    lastAppliedLY = Int(ly)
                    lastAppliedR2 = Int(r2)
                    lastAppliedL2 = Int(l2)
                    leftStickX = Double(arb.lx)
                    leftStickY = Double(arb.ly)
                    rightStickX = Double(arb.rx)
                    rightStickY = 0
                    aiActionFPS = 60.0
                    fastLoopLatencyMs = 0
                    fastLoopSummary = String(
                        format: "🚀 Swift S0 [%@ %.0f%%] %.0fµs | L=(%+.2f,%+.2f) R=%+.2f R2=%.0f%%",
                        s0Out.mode, s0Out.modeConfidence * 100,
                        s0State.extractMicros + s0Out.inferMicros + arb.snapshot.arbiterMicros,
                        arb.lx, arb.ly, arb.rx, arb.r2 * 100
                    )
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
            let aneMenuFalsePositive = (lastANE.detectedObjects.count >= 2)
                || (latestSwiftS0MotionEnergy > 0.015)
                || ((nowTick - lastConfirmedDrivingTime) < 4.0)
            let isMenuLikeNow = (lastANE.cvMode == "menu_or_cutscene" && lastANE.cvModeReason != "cinematic_letterbox" && !aneMenuFalsePositive)
                || (visionSceneIsFresh && (cachedVisionScene == "menu" || cachedVisionScene == "menu_or_cutscene"))
                || lastJev?.sceneState == "menu_or_cutscene"
                || currentSituation == .menuPlanning
            let hasCombatEvidenceNow = hudWantedStars >= 1
                || acousticAlert.gunshotDetected
                || hudEdgeThreat != "none"
                || lastJev?.activityChoice == "combat_engagement"
                || lastJev?.routeChoice == "combat_action"
            if let locked {
                inferred = locked
                reason = "🔒 使用者鎖定分支：\(locked.shortTag)"
            } else if lastANE.cvMode == "menu_or_cutscene" && lastANE.cvModeReason == "cinematic_letterbox" {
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
            if activeBranch != inferred { activeBranch = inferred }
            nextSummary = isAIRunning ? reason : "⏸ 待命（\(reason)）"
        } else {
            nextSummary = nil
        }
        if let nextSummary, activeBranchOutputSummary != nextSummary {
            activeBranchOutputSummary = nextSummary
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

        // --- HARD MULTI-SIGNAL VEHICLE-vs-ON-FOOT SAFETY GATE (Prevents Accidental Shooting On Foot & Drive-By R1!) ---
        let hasManualRemoteInputNow = !activeKeyExpirations.isEmpty || manualLeftStick != nil || manualRightStick != nil
        let scoreTag = String(format: "%+.2f", vehicleEval.score)
        if isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow {
            let confirmedVehicle = vehicleEval.confirmedDriving
            let hasRealCombatEvidence = hudWantedStars >= 1 || acousticAlert.gunshotDetected || hudEdgeThreat != "none"
            let combatAuthorized = (lockedBranchID == AgentBranch.combat.rawValue)
                || (activeBranch == .combat && hasRealCombatEvidence)
            if !confirmedVehicle && !combatAuthorized {
                let hadTrigger = (r2 > 0 || l2 > 0 || currentKeys.contains("r2") || currentKeys.contains("l2"))
                r2 = 0
                l2 = 0
                currentKeys.remove("r2")
                currentKeys.remove("l2")
                lastAppliedR2 = 0
                lastAppliedL2 = 0
                r2GateBlocked = hadTrigger
                let nextGateReason = hadTrigger
                    ? "🔒 已攔截非載具 R2/L2（分=\(scoreTag): \(vehicleEval.summary)）"
                    : "🔒 步行安全鎖定 R2/L2（分=\(scoreTag): \(vehicleEval.summary)）"
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            } else if confirmedVehicle && !combatAuthorized {
                // Driving safety: allow R2 gas / L2 brake, but block R1 (GTA 6 drive-by shooting out the window!)
                let blockedDriveBy = currentKeys.remove("r1") != nil
                r2GateBlocked = blockedDriveBy
                let nextGateReason = blockedDriveBy
                    ? "🚗 載具安全（分=\(scoreTag)）已攔截 R1 車窗射擊"
                    : "🚗 載具放行 R2/L2（分=\(scoreTag): \(vehicleEval.summary)，禁 R1）"
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            } else {
                r2GateBlocked = false
                let nextGateReason = "🎯 戰鬥授權 R2/L2（通緝=\(hudWantedStars)★ 槍聲=\(acousticAlert.gunshotDetected ? "有" : "無")）"
                if r2GateReason != nextGateReason { r2GateReason = nextGateReason }
            }
        } else {
            r2GateBlocked = false
            let standbyReason = vehicleEval.confirmedDriving
                ? "🚗 待命載具（分=\(scoreTag): \(vehicleEval.summary)）"
                : "🔒 待命步行保護（分=\(scoreTag): \(vehicleEval.summary)）"
            if r2GateReason != standbyReason { r2GateReason = standbyReason }
        }

        // --- PROGRESSIVE CURRICULUM ACTION-SPACE MASK & 60Hz CLOSED-LOOP EVALUATOR (L0 -> L9) ---
        if isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow {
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
                    return vehiclesOnly ? obj.isVehicle : (obj.isVehicle || obj.label.lowercased() == "person")
                }
                return candidates.max(by: { ($0.w * $0.h) < ($1.w * $1.h) })
            }
            let findReachableCar: () -> DetectedSceneObject? = {
                let candidates = detectedObjs.filter { obj in
                    guard obj.isVehicle else { return false }
                    let cx = obj.x + obj.w * 0.5
                    return !isCarSectorBlacklisted(cx)
                }
                return candidates.max(by: { ($0.w * $0.h) < ($1.w * $1.h) })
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

            // Helper: approach nearest reachable car with 1.8s target-lock memory + unreachable/fence-blocked sector blacklist
            let driveEnterCarStep: () -> Void = {
                r2 = 0; l2 = 0
                currentKeys.remove("r2"); currentKeys.remove("l2")
                let holdingSquareNow = self.activeKeyExpirations["square"] != nil && (self.activeKeyExpirations["square"] ?? .distantPast) > now
                if let car = findReachableCar() {
                    if holdingSquareNow {
                        self.carApproachTrackStartAt = nowTick
                    } else if checkCarApproachBlocked(car) {
                        // Immediately steer toward the more open side to bypass fence/obstacle!
                        let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                        lx = Int16((openDir * 32000.0).rounded())
                        ly = -32767
                        rx = Int16((openDir * 16000.0).rounded())
                        return
                    }
                    let errX = (car.x + car.w * 0.5) - 0.5
                    self.curriculumLastCarSeenAt = nowTick
                    self.curriculumLastCarErrX = errX
                    rx = Int16((max(-0.85, min(0.85, errX * 1.8)) * 24000.0).rounded())
                    lx = Int16((max(-0.60, min(0.60, errX * 1.2)) * 32000.0).rounded())
                    ly = -32767
                    // Anti-eject protection: NEVER press △/□ within 3.5s of confirmed driving OR during the first 1.8s of a run
                    // (gives the 6-signal gate time to confirm if we are already seated inside a car!).
                    let safeToPressEnter = (nowTick - self.lastConfirmedDrivingTime) > 3.5 && (nowTick - self.curriculumRunStartTime) > 1.8
                    let sinceInteract = nowTick - self.curriculumLastInteractAt
                    if safeToPressEnter && (car.w >= 0.16 || car.depthOpenPct <= 50) {
                        if holdingSquareNow {
                            // Hold □ cleanly without walking away from the door!
                            lx = 0; ly = 0; rx = 0; ry = 0
                            buttons |= UInt32(CB_BTN_SQUARE)
                            currentKeys.insert("square")
                        } else if sinceInteract >= 3.5 {
                            self.curriculumLastInteractAt = nowTick
                            // Deterministic alternation: always try △ first (unlocked/traffic car), then Hold □ 0.85s (locked parked car!)
                            let useSmashWindow = (self.curriculumInteractAttemptCount % 2 == 1)
                            self.curriculumInteractAttemptCount += 1
                            if useSmashWindow {
                                lx = 0; ly = 0; rx = 0; ry = 0
                                self.activeKeyExpirations["square"] = now.addingTimeInterval(0.85)
                                buttons |= UInt32(CB_BTN_SQUARE)
                                currentKeys.insert("square")
                            } else {
                                self.activeKeyExpirations["triangle"] = now.addingTimeInterval(0.22)
                                buttons |= UInt32(CB_BTN_TRIANGLE)
                                currentKeys.insert("triangle")
                            }
                        }
                    }
                } else if (nowTick - self.curriculumLastCarSeenAt) < 1.8 && !isCarSectorBlacklisted(self.curriculumLastCarErrX + 0.5) {
                    // Keep tracking remembered car direction across brief YOLO dropouts
                    let errX = self.curriculumLastCarErrX
                    rx = Int16((max(-0.5, min(0.5, errX * 1.0)) * 20000.0).rounded())
                    lx = Int16((max(-0.45, min(0.45, errX * 0.9)) * 32000.0).rounded())
                    ly = -32767
                } else if !self.blacklistedCarSectors.isEmpty {
                    // Steer toward the more open side while looking for an unblocked roadside car
                    let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                    lx = Int16((openDir * 32000.0).rounded())
                    ly = -32767
                    rx = Int16((openDir * 16000.0).rounded())
                } else {
                    // Walk straight along open road for 3.0s, then gentle 1.0s scan (never spin in circles!)
                    let cycle = nowTick.truncatingRemainder(dividingBy: 4.0)
                    let flankSteer = max(-0.45, min(0.45, (openR - openL) * 0.95))
                    lx = Int16((flankSteer * 32000.0).rounded())
                    ly = -32767
                    rx = (cycle >= 3.0) ? 11000 : 0
                }
            }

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
                    if let car = findReachableCar() {
                        if checkCarApproachBlocked(car) {
                            let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                            lx = Int16((openDir * 32000.0).rounded())
                            ly = -32767
                            rx = Int16((openDir * 16000.0).rounded())
                        } else {
                            let errX = (car.x + car.w * 0.5) - 0.5
                            curriculumLastCarSeenAt = nowTick
                            curriculumLastCarErrX = errX
                            rx = Int16((max(-0.85, min(0.85, errX * 1.8)) * 24000.0).rounded())
                            lx = Int16((max(-0.60, min(0.60, errX * 1.2)) * 32000.0).rounded())
                            ly = -32767
                        }
                    } else if (nowTick - curriculumLastCarSeenAt) < 1.8 && !isCarSectorBlacklisted(curriculumLastCarErrX + 0.5) {
                        let errX = curriculumLastCarErrX
                        rx = Int16((max(-0.5, min(0.5, errX * 1.0)) * 20000.0).rounded())
                        lx = Int16((max(-0.45, min(0.45, errX * 0.9)) * 32000.0).rounded())
                        ly = -32767
                    } else if !blacklistedCarSectors.isEmpty {
                        let openDir: Double = (openR >= openL) ? 0.65 : -0.65
                        lx = Int16((openDir * 32000.0).rounded())
                        ly = -32767
                        rx = Int16((openDir * 16000.0).rounded())
                    } else {
                        let cycle = nowTick.truncatingRemainder(dividingBy: 4.0)
                        let flankSteer = max(-0.45, min(0.45, (openR - openL) * 0.95))
                        lx = Int16((flankSteer * 32000.0).rounded())
                        ly = -32767
                        rx = (cycle >= 3.0) ? 11000 : 0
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
                    // L3a: Gentle straight throttle forward inside car (if on foot, enter car first).
                    // Keep 6.5s seated latch during GTA 6 stolen-car hotwire so we never accidentally press △ to exit!
                    currentKeys.remove("r1")
                    currentKeys.remove("triangle")
                    if vehicleEval.confirmedDriving { curriculumLastSeatedAt = nowTick }
                    let inCarOrHotwiring = vehicleEval.confirmedDriving || (!lastANE.characterDetected && curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 6.5)
                    if !inCarOrHotwiring {
                        curriculumDriveStallAcc = 0.0
                        driveEnterCarStep()
                    } else {
                        let steer = max(-0.45, min(0.45, (openR - openL) * 0.9))
                        lx = Int16((steer * 32000.0).rounded())
                        rx = 0; ry = 0; buttons = 0 // NEVER pitch camera top-down; let GTA 6 auto-center rear chase-cam!
                        if latestSwiftS0MotionEnergy < 0.008 {
                            curriculumDriveStallAcc += dt
                        } else {
                            curriculumDriveStallAcc = 0.0
                        }
                        if (nowTick - curriculumRunStartTime) >= 1.0 && (curriculumDriveStallAcc >= 1.2 || openC < 0.22) {
                            let stallCycle = (nowTick - curriculumRunStartTime).truncatingRemainder(dividingBy: 4.4)
                            if stallCycle < 2.2 {
                                // Reverse + turn out cleanly from nose-in parking curb
                                r2 = 0; l2 = 225
                                lx = (openR >= openL) ? -28000 : 28000
                            } else {
                                // Pull forward into open lane
                                r2 = 220; l2 = 0
                                lx = (openR >= openL) ? 14000 : -14000
                            }
                        } else {
                            r2 = 220; l2 = 0
                        }
                    }
                case .l3bSmoothDrive5s, .l4FollowGPS8s:
                    // L3b / L4: Smooth collision-free driving (enter car if on foot, block R1 & accidental △)
                    currentKeys.remove("r1")
                    currentKeys.remove("triangle")
                    if lvl == .l4FollowGPS8s && !minimapHasDestination && (nowTick - curriculumRunStartTime) >= 1.2 && (nowTick - lastAutoWaypointTriggerTime) >= 20.0 {
                        triggerAutoSetWaypoint(reason: "L4 關卡：自動設定 GPS 導航線")
                    }
                    if vehicleEval.confirmedDriving { curriculumLastSeatedAt = nowTick }
                    let inCarOrHotwiring = vehicleEval.confirmedDriving || (!lastANE.characterDetected && curriculumLastSeatedAt > 0 && (nowTick - curriculumLastSeatedAt) < 6.5)
                    if !inCarOrHotwiring {
                        curriculumDriveStallAcc = 0.0
                        driveEnterCarStep()
                    } else {
                        let hardBlock = openC < 0.16 && openL < 0.30 && openR < 0.30
                        let gpsSteer: Double = (lvl == .l4FollowGPS8s && minimapHasDestination)
                            ? max(-0.78, min(0.78, minimapDestBearingDeg / 75.0))
                            : max(-0.78, min(0.78, (openR - openL) * 1.35))
                        lx = Int16((gpsSteer * 32000.0).rounded())
                        rx = 0; ry = 0; buttons = 0 // NEVER pitch camera top-down; keep auto rear chase-cam!
                        if latestSwiftS0MotionEnergy < 0.008 {
                            curriculumDriveStallAcc += dt
                        } else {
                            curriculumDriveStallAcc = 0.0
                        }
                        if hardBlock {
                            r2 = 0; l2 = 215
                            lx = (openR >= openL) ? -28000 : 28000
                        } else if (nowTick - curriculumRunStartTime) >= 1.0 && (curriculumDriveStallAcc >= 1.2 || openC < 0.22) {
                            let stallCycle = (nowTick - curriculumRunStartTime).truncatingRemainder(dividingBy: 4.4)
                            if stallCycle < 2.2 {
                                r2 = 0; l2 = 225
                                lx = (openR >= openL) ? -28000 : 28000
                            } else {
                                r2 = max(r2, 220); l2 = 0
                                lx = (openR >= openL) ? 14000 : -14000
                            }
                        } else {
                            r2 = max(r2, 215); l2 = 0
                        }
                    }
                case .l5OnFootMobility:
                    // L5: On-foot sprint + obstacle avoidance (block triggers)
                    r2 = 0; l2 = 0
                    currentKeys.remove("r2"); currentKeys.remove("l2")
                    let steer = max(-0.78, min(0.78, (openR - openL) * 1.30))
                    lx = Int16((steer * 32000.0).rounded())
                    ly = -32767
                    rx = Int16((steer * 20000.0).rounded())
                    buttons |= UInt32(CB_BTN_L3)
                    currentKeys.insert("l3")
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
            lastAppliedR2 = Int(r2)
            lastAppliedL2 = Int(l2)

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
                    if vehicleEval.confirmedDriving {
                        curriculumProgressAcc += dt
                        pct = min(100, 75 + Int((curriculumProgressAcc / 1.8 * 25.0).rounded()))
                        passed = curriculumProgressAcc >= 1.8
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
                    if vehicleEval.confirmedDriving && minimapHasDestination && !hardBlock && r2 > 40 && latestSwiftS0MotionEnergy >= 0.014 {
                        curriculumProgressAcc += dt
                    }
                    pct = min(100, Int((curriculumProgressAcc / 8.0 * 100.0).rounded()))
                    passed = curriculumProgressAcc >= 8.0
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
                    if isRecordingProofVideo {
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
                    if isRecordingProofVideo {
                        pendingAutoArchiveSummary = (result: failMsg, status: "任務失敗", level: lvl.rawValue, timeSec: finalT, needsVisualJudge: false, telemetryLines: telemetrySnapshot)
                        stopProofRecording()
                    } else {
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
        let liveCV = decoder.latestDirectCV()
        let liveAcoustic = audioPlayer.latestAcousticAlert()
        if hudHealthPct != liveCV.topLeftHealthPct { hudHealthPct = liveCV.topLeftHealthPct }
        if hudStaminaPct != liveCV.topLeftStaminaPct { hudStaminaPct = liveCV.topLeftStaminaPct }
        if hudWantedStars != liveCV.topRightWantedStars { hudWantedStars = liveCV.topRightWantedStars }
        if hudEdgeThreat != liveCV.edgeThreatDirection { hudEdgeThreat = liveCV.edgeThreatDirection }
        if acousticAlert != liveAcoustic { acousticAlert = liveAcoustic }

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
            hasActiveGPSRoute = routeVisibleNow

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
                if isLiveControl && !isHumanTakingOver && !isLockpickingNow && !isConfirmedDriving && activeBranch == .onFootCV {
                    let s1SeesCarPrompt = (lastJev?.situationLabel.contains("互動提示") == true)
                        && (localMetaObservation.contains("車") || localMetaObservation.contains("貨車"))
                    let s2WantsBoard = system2State.shouldBoardNearbyCar
                    if let targetCar = lastANE.detectedObjects
                        .filter({ $0.isVehicle && $0.confidence >= 0.38 && $0.w >= 0.09 })
                        .max(by: { ($0.w * $0.h) < ($1.w * $1.h) }) {
                        let carCenterX = targetCar.x + targetCar.w * 0.5
                        let offset = max(-1.0, min(1.0, (carCenterX - 0.5) * 2.0))
                        let steerX = Int16(max(-30000, min(30000, Int((offset * 28000.0).rounded()))))
                        let camRX = Int16(max(-22000, min(22000, Int((offset * 18000.0).rounded()))))
                        aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                            r2State: 0, l2State: 0,
                            leftX: steerX, leftY: -30000,
                            rightX: camRX, rightY: 0,
                            buttons: [], pulseTimeout: 0.65, corneringCapped: false
                        )
                        aiAnalogExpiresAt = Date().addingTimeInterval(0.65)
                        let closeEnoughToBoard = (targetCar.distanceTag == "NEAR") || (targetCar.w >= 0.20) || (targetCar.y2 >= 0.64) || s1SeesCarPrompt
                        if closeEnoughToBoard && (nowTs - lastAutoEnterCarTriangleTime) >= 8.0 {
                            lastAutoEnterCarTriangleTime = nowTs
                            activeKeyExpirations["triangle"] = Date().addingTimeInterval(0.18)
                            currentDecisionSource = "🚗 靠近 \(targetCar.label) → 按 △ 上車（8s 保護開鎖/上車動畫）"
                            appendTimeline(source: "🚗 自動上車", detail: "偵測 \(targetCar.label) (寬=\(Int(targetCar.w * 100))%, \(targetCar.distanceTag), S2=\(s2WantsBoard)) → 靠近並按 △ 上車")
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

                    let nextSlot = (currentMissionIndex % total) + 1
                    shortTermGoal = "[站點 \(nextSlot)/\(total)] 最速前往「\(nextWP.name)」（可步行衝刺或上車高速趕路｜已完成 \(completedWaypoints.count) 站）"
                    microGoal = "按 Touchpad 開地圖標記「\(nextWP.name)」，步行衝刺或找車最速前往"
                    appendTimeline(source: "🏁 抵達站點", detail: "✅ 已完成「\(doneName)」（耗時 \(secInt)s，累計 \(completedWaypoints.count) 站）→ 自動切下一站「\(nextWP.name)」")
                    let allowsMapHabit = (tuningState.activeLevel == .l4FollowGPS8s)
                    if allowsMapHabit && autoWaypointHabitEnabled && isLiveControl && !isHumanTakingOver && !isQTEActive {
                        triggerAutoSetWaypoint(reason: "🏁 已抵達「\(doneName)」，自動設定下一站「\(nextWP.name)」")
                    }
                } else {
                    // Keep shortTermGoal & microGoal crisp and unambiguous for Local VLM / System 2 / Jev
                    let total = Self.defaultMissionWaypoints.count
                    let slot = (currentMissionIndex % total) + 1
                    let secInt = Int(elapsed.rounded())
                    let newShort = "[L\(curriculumLevel) | 站點 \(slot)/\(total)] \(curriculumTitle) → 前往「\(currentMissionWaypointName)」（已耗時 \(secInt)s｜完成 \(completedWaypoints.count) 站）"
                    if shortTermGoal != newShort { shortTermGoal = newShort }
                    let hasNearbyCar = lastANE.detectedObjects.contains { $0.isVehicle && ($0.distanceTag == "NEAR" || $0.distanceTag == "MID") }
                    if isConfirmedDriving {
                        microGoal = "沿小地圖導航線高速開往「\(currentMissionWaypointName)」"
                    } else if hasNearbyCar {
                        microGoal = "靠近路邊車輛按 △ 上車，最速前往「\(currentMissionWaypointName)」"
                    } else if routeVisibleNow {
                        microGoal = "沿小地圖方向（\(minimapDestSummary)）衝刺前往「\(currentMissionWaypointName)」"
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

                if lvPassed {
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
            if (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled), let pb = decoder.latestPixelBuffer() {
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
    @Published public var isDebugPreviewActive: Bool = false

    public func setDebugPreviewActive(_ active: Bool) {
        isDebugPreviewActive = active
        if active && isConnected && aneLoopTask == nil {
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
    public func triggerAutoSetWaypoint(reason: String = "手動開地圖設導航點") {
        guard isConnected, !isSettingMapWaypoint else { return }
        lastAutoWaypointTriggerTime = Date().timeIntervalSinceReferenceDate
        noGPSRouteSeconds = 0.0
        isSettingMapWaypoint = true
        appendTimeline(source: "🗺️ 設導航點", detail: reason)
        currentDecisionSource = "🗺️ 自動開地圖設導航點..."

        // Use the active Mission Waypoint's exact map pan direction (only advances on real arrival!)
        let wpList = Self.defaultMissionWaypoints
        let activeWP = wpList[currentMissionIndex % wpList.count]
        currentMissionWaypointName = activeWP.name
        let pick: (Int16, Int16, String) = (activeWP.panX, activeWP.panY, activeWP.name)
        waypointDirectionIndex = currentMissionIndex

        waypointMacroTask?.cancel()
        waypointMacroTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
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
            try? await Task.sleep(nanoseconds: 900_000_000)
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 3: Pan map cursor with Left Stick toward chosen Vice City sector
            let panUntil = Date().addingTimeInterval(0.55)
            self.aiAnalogOutput = DrivingPhysicsGuard.AnalogControllerOutput(
                r2State: 0, l2State: 0,
                leftX: pick.0, leftY: pick.1,
                rightX: 0, rightY: 0,
                buttons: [],
                pulseTimeout: 0.55,
                corneringCapped: false
            )
            self.aiAnalogExpiresAt = panUntil
            self.syncControllerPacket60Hz()
            try? await Task.sleep(nanoseconds: 600_000_000)
            self.aiAnalogOutput = nil
            self.aiAnalogExpiresAt = .distantPast
            self.syncControllerPacket60Hz()
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 4: Tap Cross (✕) to drop Cyan GPS Waypoint
            self.pressManual("cross", duration: 0.18)
            try? await Task.sleep(nanoseconds: 400_000_000)
            guard !Task.isCancelled, self.isConnected, !self.isHumanTakingOver else { return }

            // Step 5: Tap Circle (○) to close Map and return to gameplay
            self.pressManual("circle", duration: 0.18)
            try? await Task.sleep(nanoseconds: 350_000_000)
            self.appendTimeline(source: "🗺️ 設導航點", detail: "✅ 已設定「\(pick.2)」導航點並返回遊戲")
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
        if (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled), let pb = decoder.latestPixelBuffer() {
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
        let perceptor = anePerceptor
        let dec = decoder
        var lastDepthRunTs: TimeInterval = 0
        var lastYoloRunTs: TimeInterval = 0
        while !Task.isCancelled && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled) {
            guard let pb = dec.latestPixelBuffer() else {
                try? await Task.sleep(nanoseconds: 40_000_000)
                continue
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
            if perceptionBudget != budget {
                perceptionBudget = budget
            }

            let t0 = Date().timeIntervalSinceReferenceDate
            let depthPeriod = budget.depthHz > 0 ? (1.0 / budget.depthHz) : 999.0
            let yoloPeriod = budget.yoloHz > 0 ? (1.0 / budget.yoloHz) : 999.0
            // Static-scene Depth skip: when not driving and frame is motionless (<0.5% diff), refresh Depth at most once every 1.2s
            let staticNonDriving = (activeBranch != .driving && activeBranch != .wantedEvasion && currentPixelDiff < 0.005)
            let effectiveDepthPeriod = staticNonDriving ? max(depthPeriod, 1.2) : depthPeriod

            let depthDue = budget.enableDepth && (t0 - lastDepthRunTs) >= effectiveDepthPeriod
            let yoloDue = budget.enableYOLO && (t0 - lastYoloRunTs) >= yoloPeriod
            let runOCR = budget.enableOCR

            // Interleave Depth and YOLO on separate ticks so they NEVER collide on the single Apple ANE hardware queue!
            var runDepth = false
            var runYOLO = false
            if depthDue && yoloDue {
                let depthOverdue = (t0 - lastDepthRunTs) / max(0.05, effectiveDepthPeriod)
                let yoloOverdue = (t0 - lastYoloRunTs) / max(0.05, yoloPeriod)
                if depthOverdue >= yoloOverdue {
                    runDepth = true
                } else {
                    runYOLO = true
                }
            } else {
                runDepth = depthDue
                runYOLO = yoloDue
            }

            if runOCR || runDepth || runYOLO {
                let result = await Task.detached(priority: .userInitiated) {
                    perceptor.analyze(pixelBuffer: pb, runOCR: runOCR, runDepth: runDepth, runYOLO: runYOLO)
                }.value
                lastANE = result
                let doneTs = Date().timeIntervalSinceReferenceDate
                if runDepth {
                    lastDepthRunTs = doneTs
                    if result.depthAvailable && result.depthLatencyMs > 0 {
                        computeProfiler.record(lane: "ANE", task: "DepthV2", durationMs: Double(result.depthLatencyMs))
                    }
                }
                if runYOLO {
                    lastYoloRunTs = doneTs
                    if result.objectLatencyMs > 0 {
                        computeProfiler.record(lane: "ANE", task: "YOLO11n", durationMs: Double(result.objectLatencyMs))
                    }
                }
            }

            let elapsed = Date().timeIntervalSinceReferenceDate - t0
            let nextDepthIn = budget.enableDepth ? max(0.012, effectiveDepthPeriod - (Date().timeIntervalSinceReferenceDate - lastDepthRunTs)) : 0.25
            let nextYoloIn = budget.enableYOLO ? max(0.012, yoloPeriod - (Date().timeIntervalSinceReferenceDate - lastYoloRunTs)) : 0.25
            let sleepSec = max(0.015, min(0.25, min(nextDepthIn, nextYoloIn)))
            _ = elapsed
            try? await Task.sleep(nanoseconds: UInt64(sleepSec * 1_000_000_000))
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

    public func restartLocalJevManually() {
        Task { [weak self] in
            await self?.ensureLocalJevOnline(forceRestart: true)
        }
    }

    /// On-Demand Single-Shot Cloud Escalation (`gemini-3.8-flash`):
    /// Called ONLY when Local Jev Router decides a problem needs System-Two Cloud reasoning
    /// (menus, stuck situations, complex mission dialogs) — never runs continuously!
    public func escalateSingleShotToCloud(reason: String) async {
        guard enginePreset.allowsCloud else { return }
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
            recordingTriggeredByAutoTakeover = autoTriggered
            recordingFrameCount = 0
            recordingDurationSeconds = 0
            pendingRecording = nil
            // Ensure perception + non-Live Shadow Prediction are active during training recording
            // so every recorded frame captures BOTH human keys and AI predicted keys side-by-side!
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
            if isWatchdogUnstuckActive || isHumanTakingOver || isQTEActive || activeBranch == .menuOCR || activeBranch == .cutsceneDialogue {
                computeProfiler.record(lane: "GPU", task: "d1略過", durationMs: 30.0, skipped: true)
                try? await Task.sleep(nanoseconds: 250_000_000)
                continue
            }
            // Dynamic S1 Jev frequency pacing: urgent driving/combat ~4.5Hz, cruising ~2.6Hz, walking ~1.5Hz, static ~0.7Hz
            let desiredS1Period: TimeInterval = {
                if activeBranch == .combat || activeBranch == .wantedEvasion || lastANE.frontCollisionRisk || lastAppliedL2 > 140 {
                    return 0.22
                }
                if activeBranch == .driving {
                    return currentPixelDiff < 0.008 ? 0.90 : 0.38
                }
                return currentPixelDiff < 0.008 ? 1.40 : 0.65
            }()
            if (loopStart - lastFreshVisionSceneTime) < desiredS1Period {
                try? await Task.sleep(nanoseconds: 80_000_000)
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
                    microGoal: activeMicroGoal,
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
                    lastFreshVisionSceneTime = Date().timeIntervalSinceReferenceDate
                }
                lastObstacleBlocked = (meta.obstacleChoice == "blocked_wall")
                lastJev = meta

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
                computeProfiler.record(lane: "GPU", task: "d1-omni", durationMs: Double(max(1, res.latencyMs)))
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
                let objList = lastANE.detectedObjects.prefix(5).map { "\($0.label)(\(Int($0.confidence * 100))%)" }.joined(separator: ",")
                let localAuditContext = """
                - 本地場景(scene): \(cachedVisionScene)
                - 本地活動(activity): \(currentSituation.rawValue)
                - 本地通緝星數(wanted): \(hudWantedStars) 星
                - 血量/精力: HP=\(hudHealthPct >= 0 ? "\(hudHealthPct)%" : "N/A(未顯示)") STAMINA=\(hudStaminaPct)%
                - 環境聲音(audio): \(audioPlayer.latestAcousticAlert().summaryZh)
                - GPS導航線: \(hasActiveGPSRoute ? "已鎖定" : "無路線(\(Int(noGPSRouteSeconds))s)")
                - 路由分支(branch): \(activeBranch.rawValue)
                - 偵測物件: \(objList.isEmpty ? "無" : objList)
                - 本地VLM觀察: \(localMetaObservation.isEmpty ? "無" : localMetaObservation)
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
        while !Task.isCancelled && isConnected && (isAIRunning || isRecordingEpisode || isShadowPredictionEnabled) {
            guard shouldRunLocalMetaVLM else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }

            let nowLoop = Date().timeIntervalSinceReferenceDate
            // Smart Skip #1: Yield 100% GPU to Menu Navigation or QTE Reflex
            if activeBranch == .menuOCR || isQTEActive {
                localMetaVLMStatus = "⏭️ 讓出 GPU（選單/QTE）"
                computeProfiler.record(lane: "GPU", task: "VLM 略過", durationMs: 60.0, skipped: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                continue
            }
            // Smart Skip #2: Standby mode refreshes every 12s instead of hammering GPU every 5s
            if !isAIRunning && (nowLoop - lastSuccessfulMetaTs) < 12.0 && !localMetaObservation.isEmpty {
                localMetaVLMStatus = "⏸ 待命省電略過"
                computeProfiler.record(lane: "GPU", task: "VLM 待命略過", durationMs: 60.0, skipped: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                continue
            }
            // Smart Skip #3: Static scene skip when nothing moved (<0.8% pixel diff) and observation is fresh (<12s)
            if isAIRunning && currentPixelDiff < 0.008 && (nowLoop - lastSuccessfulMetaTs) < 12.0 && !localMetaObservation.isEmpty {
                localMetaVLMStatus = "⏭️ 畫面靜止略過"
                computeProfiler.record(lane: "GPU", task: "VLM 靜止略過", durationMs: 60.0, skipped: true)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                continue
            }

            let started = nowLoop
            lastSuccessfulMetaTs = started
            let selectedModelID = localMetaVLMModelID

            guard let cgImage = decoder.latestCGImage(),
                  let jpegData = VisionPreprocessor.makeLocalVLMTacticalSheet(
                    current: cgImage,
                    previous: previousLocalVLMFrame,
                    quality: 0.72
                  ) ?? (try? FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 512, quality: 0.65)) else {
                try? await Task.sleep(nanoseconds: 500_000_000)
                continue
            }
            previousLocalVLMFrame = cgImage

            let hpLabel = hudHealthPct >= 0 ? "\(hudHealthPct)%" : "N/A"
            let survivalSummary = "MINIMAP_DEST=[\(minimapDestSummary)] (首要參照目標) HP=\(hpLabel) STAMINA=\(hudStaminaPct)% WANTED=\(hudWantedStars) EDGE=\(hudEdgeThreat) AUDIO=\(audioPlayer.latestAcousticAlert().promptSummary) BRANCH=\(activeBranch.rawValue) GPS=\(hasActiveGPSRoute ? "ACTIVE" : "NONE(\(Int(noGPSRouteSeconds))s)") STUCK=\(String(format: "%.1fs", stuckLowDiffSeconds))"
            let topRightHud = lastANE.topRightStatusTexts.joined(separator: " | ")
            let sceneHint = cachedVisionScene
            let lGoal = longTermGoal
            let sGoal = shortTermGoal

            localMetaVLMStatus = "🧠 推理中..."

            let payload: [String: Any] = [
                "image_b64": jpegData.base64EncodedString(),
                "model_id": selectedModelID,
                "long_term_goal": lGoal,
                "short_term_goal": sGoal,
                "survival_summary": survivalSummary,
                "top_right_hud": topRightHud,
                "scene_hint": sceneHint,
                "max_tokens": 115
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
                let activity = (decoded.activity ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let nextMicro = (decoded.microGoal ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let advice = (decoded.handlingAdvice ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let usedModel = (decoded.model_id?.isEmpty == false) ? decoded.model_id! : selectedModelID

                localMetaObservation = obs
                localMetaLatencyMs = latencyMs
                computeProfiler.record(lane: "GPU", task: "Qwen2.5-VL", durationMs: max(10.0, latencyMs))
                // Merged S2 update: populate System 2 directly from the single VLM call (eliminates separate /v1/system2_think GPU contention!)
                if decoded.skipped != true {
                    let s2Status = (decoded.system2Status ?? "progressing").trimmingCharacters(in: .whitespacesAndNewlines)
                    let s2Pct = max(0, min(100, Int(decoded.goalProgressPct ?? "") ?? system2State.goalProgressPct))
                    let mg = (decoded.microGoal ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let prev = system2State
                    system2State = System2State(
                        id: UUID(),
                        status: s2Status.isEmpty ? prev.status : s2Status,
                        goalProgressPct: s2Pct,
                        distanceAssessment: prev.distanceAssessment,
                        stuckScore: prev.stuckScore,
                        stuckDiagnosis: prev.stuckDiagnosis,
                        microGoal: mg.isEmpty ? prev.microGoal : mg,
                        recommendedSkill: prev.recommendedSkill,
                        nextSteps: prev.nextSteps,
                        thinkingSource: "🏠 本地VLM合併S2",
                        latencyMs: latencyInt,
                        timestamp: df.string(from: Date())
                    )
                }
                localMetaVLMStatus = "🟢 本地就緒 (\(latencyInt)ms)"
                if !nextMicro.isEmpty {
                    microGoal = nextMicro
                }
                if !obs.isEmpty {
                    lastMetaDiagnosis = obs
                }
                if !advice.isEmpty {
                    lastMetaHandling = advice
                }
                let tag = activity.isEmpty ? sceneHint : activity
                microThought = "🏠 本地VLM[\(tag)]：\(obs)\(advice.isEmpty ? "" : " → \(advice)")"
                metaAgentCallCount += 1
                metaAgentLastLatencyMs = latencyInt

                if let sit = GameplaySituation(rawValue: activity) {
                    if currentSituation != sit { currentSituation = sit }
                    currentSituationConfidence = max(currentSituationConfidence, 0.82)
                }

                let inputSummary = "[4合1戰術圖] GOAL=\(lGoal) | SHORT=\(sGoal) | SURVIVAL=\(survivalSummary) | HUD=\(topRightHud) | SCENE=\(sceneHint)"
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
                    questionNames: ["local_meta"],
                    inputPromptText: inputSummary,
                    inputQuestionsJSON: "{}",
                    inputImageJPEG: jpegData,
                    rawResponseJSON: rawRespString
                )
                recordDebugSnapshot(snapshot)

                let detailText = "[\(tag)] \(obs.prefix(48))\(advice.isEmpty ? "" : " → \(advice.prefix(36))")"
                appendTimeline(source: "🏠 本地VLM", detail: detailText, latencyMs: latencyInt)
            } catch is CancellationError {
                break
            } catch {
                localMetaVLMStatus = "⚠️ \(error.localizedDescription.prefix(28))"
            }

            // Dynamic interval controlled by Jev's `jevRequestedVLMFPS` (1.0s @ 1.0 FPS urgent .. 8.0s @ 0.125 FPS calm)
            let jevInterval = 1.0 / max(0.125, min(1.0, jevRequestedVLMFPS))
            let interval = max(1.0, min(jevInterval, max(1.0, localMetaVLMIntervalSeconds)))
            let elapsed = Date().timeIntervalSinceReferenceDate - started
            let remaining = max(0.35, interval - elapsed)
            try? await Task.sleep(nanoseconds: UInt64((remaining * 1_000_000_000).rounded()))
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
        let hpLabel = hudHealthPct >= 0 ? "\(hudHealthPct)%" : "N/A"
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
        // Append to system2History (newest first, never auto-cleared!)
        system2History.insert(state, at: 0)

        if !state.microGoal.isEmpty {
            microGoal = state.microGoal
        }
        switch state.recommendedSkill {
        case "evade":
            metaAgentSpeedPolicy = "fast_evade"
        case "stop":
            metaAgentSpeedPolicy = "stop_interact"
            metaStopInteractUntil = Date().timeIntervalSinceReferenceDate + 3.0
        case "unstuck_reverse":
            metaAgentSpeedPolicy = "careful"
        case "follow":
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
            await recordCurrentSystem2Step()
            let (stuckScore, _) = await system2Deliberator.computeStuckScore()
            // Merged S2 optimization: when Local VLM (Qwen2.5-VL) is already running and not severely stuck (<0.70),
            // skip the redundant /v1/system2_think call so two 3B VLM loops NEVER fight over the Metal GPU!
            let needStandaloneSystem2 = !shouldRunLocalMetaVLM || stuckScore >= 0.70
            if needStandaloneSystem2 && activeBranch != .menuOCR && activeBranch != .cutsceneDialogue && !isQTEActive {
                await runSystem2ThinkOnce(forceCloud: false)
            } else if shouldRunLocalMetaVLM {
                computeProfiler.record(lane: "GPU", task: "S2合併略過", durationMs: 40.0, skipped: true)
            }

            let totalWaitSec: Double = (max(stuckScore, system2State.stuckScore) >= 0.65) ? 6.0 : 16.0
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
        currentDecisionSource = "📋 本地 VLM 選單導航中（免 OCR）"
        fastLoopSummary = "📋 選單畫面 → 本地 VLM 視覺導航接管"

        guard let cgForMenu = decoder.latestCGImage(),
              let menuJPEG = try? FrameCapturer.encodeJPEG(image: cgForMenu, maxDimension: 512, quality: 0.60) else {
            return nil
        }

        let goal = shortTermGoal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? longTermGoal
            : shortTermGoal
        let localModel = isLocalMetaVLMEnabled ? localMetaVLMModelID : nil

        do {
            let nav = try await System2Deliberator.requestVLMMenuNav(
                jpegData: menuJPEG,
                goal: goal,
                modelID: localModel
            )
            stepCounter += 1
            if nav.isGameplay {
                cachedVisionScene = "on_foot"
                activeBranchOutputSummary = "📋 VLM 確認已進入遊戲實戰，恢復控制"
                appendTimeline(source: "📋 本地VLM選單", detail: "偵測已進入遊戲實戰（\(nav.reason)）！恢復主迴圈", latencyMs: nav.latencyMs)
                return nav
            }

            if let button = nav.normalizedButton {
                if isLive {
                    // Clear any stale analog stick so dpad_* / cross / circle register cleanly
                    aiAnalogOutput = nil
                    aiAnalogExpiresAt = .distantPast
                    activeKeyExpirations[button] = Date().addingTimeInterval(0.16)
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
                    branchOutput = .driving(DrivingSystem0Policy.infer(gps: gpsOut, ane: lastANE, evadePolice: false))
                case .wantedEvasion:
                    if confirmedDriving {
                        branchOutput = .wantedEvasion(DrivingSystem0Policy.infer(gps: gpsOut, ane: lastANE, evadePolice: true))
                    } else {
                        branchOutput = .onFoot(OnFootCVPolicy.infer(ane: lastANE, evadePolice: true, gps: decoder.latestDirectCV()))
                    }
                case .onFootCV:
                    branchOutput = .onFoot(OnFootCVPolicy.infer(ane: lastANE, evadePolice: false, gps: decoder.latestDirectCV()))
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
                            let proc = Process()
                            if isPolicyStudio {
                                let studioPy = "\(repoRoot)/policy_studio/.venv/bin/python"
                                proc.executableURL = URL(fileURLWithPath: studioPy)
                                proc.arguments = ["-m", "policy_studio.server"]
                                proc.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
                            } else {
                                proc.executableURL = URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/lerobot_ps5/.venv/bin/python")
                                proc.arguments = ["/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/lerobot_ps5/act_server.py"]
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
                        safeRY = 0
                        safeKeys.remove("r3") // Never trigger look-behind camera while driving
                        safeKeys.remove("l1") // Never spam weapon wheel while driving

                        let ane = lastANE
                        if ane.frontCollisionRisk {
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

                        // Active R-stick camera alignment: smoothly pan RX to follow steering & open road
                        // so the car hood always stays facing straight ahead!
                        let steerNorm = Double(safeLX) / 32767.0
                        var camYaw = abs(steerNorm) > 0.10 ? steerNorm * 0.45 : 0.0
                        if ane.depthAvailable && abs(ane.depthSteerBias) > 0.25 {
                            camYaw += ane.depthSteerBias * 0.18
                        }
                        camYaw = max(-0.55, min(0.55, camYaw))
                        safeRX = Int16((camYaw * 32767.0).rounded())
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
                } else if activeBranch == .menuOCR || (ane.cvMode == "menu_or_cutscene" && ane.cvModeReason != "cinematic_letterbox") || cachedVisionScene == "menu" || cachedVisionScene == "menu_or_cutscene" || lastJev?.sceneState == "menu_or_cutscene" {
                    // LOCAL VLM MENU NAVIGATION: Pause 30 FPS driving/on-foot loop and let Local VLM visually
                    // read PS5 Home / Game Title / Pause / Confirm dialogs (no OCR needed) and press exact button.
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
