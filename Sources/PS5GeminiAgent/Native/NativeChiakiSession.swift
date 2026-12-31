import AppKit
import CLibChiaki
import CoreGraphics
import CoreVideo
import Foundation
import SwiftUI
import Vision

public struct UnifiedDecisionLogItem: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: String
    public let source: String
    public let detail: String
    public let latencyMs: Int
}

public struct LocalVLMMenuNavResult: Sendable {
    public let screenType: String
    public let highlighted: String
    public let action: String
    public let reason: String
    public let latencyMs: Int

    public var isGameplay: Bool {
        let s = screenType.lowercased()
        let a = action.lowercased()
        return s == "gameplay" || a == "gameplay" || a == "none"
    }

    public var normalizedButton: String? {
        let a = action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !a.isEmpty, a != "none", a != "wait", a != "gameplay" else { return nil }
        switch a {
        case "up": return "dpad_up"
        case "down": return "dpad_down"
        case "left": return "dpad_left"
        case "right": return "dpad_right"
        case "x": return "cross"
        case "o": return "circle"
        default: return a
        }
    }
}

@MainActor
public final class NativePS5StudioModel: ObservableObject {
    public static let defaultLocalMetaVLMModelID = "mlx-community/Qwen2.5-VL-3B-Instruct-6bit"

    // MARK: - Core Subsystems

    public let decoder = H264HardwareDecoder()
    public let audioPlayer = NativeAudioPlayer(enabled: false)
    public let physicalGamepad = PhysicalGamepadManager()
    public let computeProfiler = ComputeTimelineProfiler()
    let resourceSampler = SystemResourceSampler()
    public let worldModelV3 = WorldModelV3Pipeline()
    public let minimalFSM = V3MinimalFSMController()
    public let gpuFeatureRegistry = V3GPUFeatureRegistry()
    public let slidingWindowBuffer = V3SlidingWindowBuffer()
    public let liveClipRecorder = V3LiveClipRecorder()
    public let audioEventAnalyzer = V3AudioEventAnalyzer()
    private let datasetRecorder = TrainingDatasetRecorder()
    private var lanServer: NativeLANWebServer?

    // MARK: - Connection & Stream Telemetry

    @Published public var hostIP: String
    @Published public var consoleName: String
    @Published public var isConnected: Bool = false
    @Published public var isConnecting: Bool = false
    @Published public var isWakingPS5: Bool = false
    @Published public var isScanningPS5: Bool = false
    @Published public var isAudioEnabled: Bool = false
    @Published public var resolutionPreset: Int = 3 // 1=360p, 2=540p, 3=720p, 4=1080p
    @Published public var streamFPS: Int = 0
    @Published public var renderFPS: Int = 0
    @Published public var videoResolution: String = "-"
    @Published public var statusMessage: String = "準備連線至 PS5..."
    @Published public var errorMessage: String?
    @Published public var lanWebURL: String = ""
    @Published public var isWebServerLiveStreaming: Bool = true

    // MARK: - AI Mode & Goals

    @Published public var enginePreset: StudioEnginePreset = .localWorldModelV2
    @Published public var isAIRunning: Bool = false
    @Published public var isPerceptionRunning: Bool = false
    @Published public var isLiveControl: Bool = true
    @Published public var isPureTrainingMode: Bool = false
    @Published public var aiActionFPS: Double = 0
    @Published public var currentDecisionSource: String = "待命"
    @Published public var lastTxSummary: String = "無輸出"
    @Published public var longTermGoal: String
    @Published public var shortTermGoal: String
    @Published public var microGoal: String = ""
    @Published public var microThought: String = ""
    @Published public var unifiedTimeline: [UnifiedDecisionLogItem] = []

    // MARK: - V3 World Model State

    @Published public var v3Output: V3PipelineOutput = .empty
    @Published public var v3LiveVitality: V3LiveVitalitySnapshot = .initial
    @Published public var worldModelEnginePreference: WorldModelEngineSelection = .auto
    @Published public var activeWorldModelEngine: String = "v3"
    @Published public var activeLatentSpaceId: String = "vis_v31_64x18x32"
    @Published public var v4ModelAvailable: Bool = false
    @Published public var v4B3ModelAvailable: Bool = false
    @Published public var v5ModelAvailable: Bool = false
    @Published public var worldModelFallbackReason: String? = nil
    @Published public var isSwitchingWorldModelEngine: Bool = false
    @Published public var v3GoalText: String = "找一輛車並開去噴漆店賣掉"
    @Published public var v3StatusText: String = "⏳ V3 世界模型待載入..."
    @Published public var v3DepthPreview: CGImage? = nil
    @Published public var v3SemSegPreview: CGImage? = nil
    @Published public var isV3RolloutRecording: Bool = false
    @Published public var v3RecordedFrameCount: Int = 0
    @Published public var v3LastSummary: V3RolloutSummary? = nil
    @Published public var v3LastRunPath: String = ""
    @Published public var v3RuleEntries: [V3RuleStatusEntry] = []
    @Published public var v3VLMAssistEnabled: Bool = false {
        didSet { worldModelV3.vlmAssistEnabled = v3VLMAssistEnabled }
    }
    @Published public var v3VLMMapAndSellOnly: Bool = true {
        didSet { worldModelV3.vlmMapAndSellOnly = v3VLMMapAndSellOnly }
    }
    @Published public var v3IntentStageLockEnabled: Bool = true {
        didSet { worldModelV3.intentStageLockEnabled = v3IntentStageLockEnabled }
    }
    @Published public var v3InvertCameraPitchY: Bool = true {
        didSet {
            UserDefaults.standard.set(v3InvertCameraPitchY, forKey: "ps5_v3_invert_camera_pitch_y")
            worldModelV3.setInvertCameraPitchY(v3InvertCameraPitchY)
        }
    }
    @Published public var v3PausePlanEnabled: Bool = true
    @Published public var v3PausePlanGoalPrompt: String = "偷一輛車並開去噴漆店賣掉"
    @Published public var v3PausePlanPhase: V3PauseToPlanPhase = .idle
    @Published public var v3PausePlanSteps: [V3PausePlanStep] = []
    @Published public var v3VLMAssistInFlight: Bool = false
    @Published public var v3LiveOCRLines: [String] = []
    @Published public var v3LiveOCRQTEType: String = "none"
    /// Continuous ~3Hz background Vision OCR is OFF by default (0% idle CPU); QTE/prompts use ROI + CPU feature signatures, with optional `runOneShotV3OCR()`.
    @Published public var v3ContinuousOCREnabled: Bool = false {
        didSet {
            if v3ContinuousOCREnabled {
                if isAIRunning {
                    startV3LightweightCPUTextLoop()
                }
            } else {
                stopV3LightweightCPUTextLoop()
            }
        }
    }
    /// Pause-safe default: NEVER auto-start MinimalFSM/AI on fresh App restart unless explicitly enabled in-session via `/api/v3/config`!
    @Published public var autoStartMinimalFSM: Bool = false
    /// On-demand EventROI OCR toggle (strictly 0% when AI stopped or toggled OFF; throttled to <= 1.2 Hz on active event states only).
    @Published public var eventROIOcrEnabled: Bool = (UserDefaults.standard.object(forKey: "ps5_v3_event_roi_ocr_enabled") as? Bool) ?? true {
        didSet {
            UserDefaults.standard.set(eventROIOcrEnabled, forKey: "ps5_v3_event_roi_ocr_enabled")
            if !eventROIOcrEnabled {
                v3EventOCRCachedLines = []
                if !v3ContinuousOCREnabled { v3LiveOCRLines = [] }
            }
        }
    }
    /// Master toggle for continuous live Metal GPU EventROI feature matching (`false` = 0% GPU/CPU ROI matching).
    @Published public var continuousEventROIEnabled: Bool = (UserDefaults.standard.object(forKey: "ps5_v3_continuous_event_roi_enabled") as? Bool) ?? true {
        didSet {
            UserDefaults.standard.set(continuousEventROIEnabled, forKey: "ps5_v3_continuous_event_roi_enabled")
            minimalFSM.matcher.continuousEventROIEnabled = continuousEventROIEnabled
        }
    }
    @Published public var legacyRuleBasedEnabled: Bool = false
    @Published public var defaultMinimalFSMEntrySkill: String = "main_loop"

    /// Exposes whether the background continuous Vision OCR polling task is currently active (expected `false` by default).
    public var isV3ContinuousOCRLoopActive: Bool {
        v3LiveOCRLoopTask != nil
    }

    // MARK: - On-Demand Local MLX VLM & Map Menu Searcher

    @Published public var localMetaVLMModelID: String = defaultLocalMetaVLMModelID {
        didSet { UserDefaults.standard.set(localMetaVLMModelID, forKey: "ps5_local_meta_vlm_model_id") }
    }
    @Published public var availableLocalMetaVLMs: [String] = [defaultLocalMetaVLMModelID]
    @Published public var localMetaVLMStatus: String = "🔇 已關閉（V3 單一思維鏈純 ANE · 0% GPU）"
    @Published public var localMetaLatencyMs: Double = 0
    @Published public var localMetaObservation: String = ""
    @Published public var isPausedForVLM: Bool = false
    @Published public var pauseForVLMStatus: String = ""
    @Published public var menuShopCatalog: GTA6MenuShopCatalog = GTA6MenuShopCatalog.defaultSeeded()
    @Published public var mapSearchState: VLMMapSearchProgress = VLMMapSearchProgress()

    public var isLocalMetaVLMEnabled: Bool {
        let trimmed = localMetaVLMModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        return !trimmed.isEmpty && trimmed != "disabled"
    }

    public var menuCatalogFileURL: URL {
        URL(fileURLWithPath: resolvedProjectDir())
            .appendingPathComponent("data", isDirectory: true)
            .appendingPathComponent("gta6_menu_shop_catalog.json")
    }

    // MARK: - Controller & P0 Physical DualSense

    @Published public var activeKeys: Set<String> = []
    @Published public var leftStickX: Double = 0
    @Published public var leftStickY: Double = 0
    @Published public var rightStickX: Double = 0
    @Published public var rightStickY: Double = 0
    @Published public var lastAppliedR2: Int = 0
    @Published public var lastAppliedL2: Int = 0
    @Published public var lastAppliedLX: Int = 0
    @Published public var lastAppliedLY: Int = 0
    @Published public var physicalControllerConnected: Bool = false
    @Published public var physicalControllerName: String = "未連接實體手把"
    @Published public var isHumanTakingOver: Bool = false

    // MARK: - Pure Training Recording Mode

    @Published public var datasetsDirectoryPath: String {
        didSet { UserDefaults.standard.set(datasetsDirectoryPath, forKey: "ps5_training_datasets_dir") }
    }
    @Published public var isRecordingEpisode: Bool = false
    @Published public var recordingFrameCount: Int = 0
    @Published public var recordingDurationSeconds: Double = 0
    @Published public var autoRecordOnTakeover: Bool = true
    @Published public var pendingRecording: PendingTrainingRecording? = nil
    @Published public var pendingTitleDraft: String = ""
    @Published public var pendingCategoryDraft: String = "general"
    @Published public var savedEpisodes: [TrainingEpisodeMeta] = []
    @Published public var trainingStatusMessage: String = ""

    // MARK: - Internal Runtime State

    private let credentials: ChiakiHostCredentials?
    private var bridgePtr: OpaquePointer?
    private static var didGlobalInit = false

    private var controlLoopTask: Task<Void, Never>?
    private var v3LiveOCRLoopTask: Task<Void, Never>?
    private var v3PausePlanTask: Task<Void, Never>?
    private var mapSearchTask: Task<Void, Never>?

    private var activeKeyExpirations: [String: Date] = [:]
    private var manualLeftStick: (x: Double, y: Double)?
    private var manualRightStick: (x: Double, y: Double)?
    private var manualButtonActiveUntil: TimeInterval = 0
    private var webControlQueue: [(step: WebControllerStep, endsAt: TimeInterval)] = []

    private var lastHumanActiveTime: TimeInterval = 0
    private var lastScanRequestTime: TimeInterval = 0
    private var lastControllerLogTime: TimeInterval = 0
    private var lastDoubleTapR3At: TimeInterval = 0
    private var autoRecenterR3Until: TimeInterval = 0

    private var minimalFSMLastTickTs: TimeInterval = 0
    private var minimalFSMAutoRestartPendingAtTs: TimeInterval = 0
    private var minimalFSMAutoRestartCount: Int = 0
    // Stage-5.6 Event-Gated ROI OCR state (0% idle CPU during open cruising; 3.0s TTL cache)
    private var v3LastDestInMinimapAtTs: TimeInterval = 0
    private var v3EventOCRInFlight: Bool = false
    private var v3EventOCRLastStartTs: TimeInterval = 0
    private var v3EventOCRCachedLines: [String] = []
    private var v3EventOCRCacheExpiresAtTs: TimeInterval = 0
    private var slidingWindowLastTelemetryAt: TimeInterval = 0
    private var slidingWindowLastFrameAt: TimeInterval = 0
    private var slidingWindowLastFrameID: ObjectIdentifier? = nil
    private final class SlidingWindowFrameGate: @unchecked Sendable {
        let lock = NSLock()
        var inFlight: Bool = false
    }
    private let slidingWindowFrameGate = SlidingWindowFrameGate()
    private var v3LastUISyncAt: TimeInterval = 0
    private var v3LastWindowUISyncAt: TimeInterval = 0
    private var lastPadHUDPublishTs: TimeInterval = 0
    public var isNativeWindowVisible: Bool = false
    private var v3PrevS1WasInVehicle: Bool = false
    private var v3LastAutoR3RecenterAt: TimeInterval = 0
    private var v3VLMOverrideUntilTs: TimeInterval = 0
    private var v3VLMOverrideButtonMask: UInt32 = 0
    private var v3VLMOverrideKeyName: String = ""
    private var v3LastAutoHardExampleTs: TimeInterval = 0
    private var isRecoveringLocalVLM: Bool = false

    private var isMiniTraceExpanded: Bool = false
    private var webComputeProfilingLeaseUntil: TimeInterval = 0
    private let v3InferQueue = DispatchQueue(label: "ps5.v3.event_infer", qos: .userInteractive)

    private final class LiveClipTelemetryCache: @unchecked Sendable {
        let lock = NSLock()
        var latest: V3ClipFrameTelemetry = .empty
        var latestDict: [String: Any] = V3ClipFrameTelemetry.empty.toDictionary()

        func update(_ snap: V3ClipFrameTelemetry) {
            let dict = snap.toDictionary()
            lock.lock()
            latest = snap
            latestDict = dict
            lock.unlock()
        }

        func updateFromV3Step(_ out: V3PipelineOutput) {
            guard out.valid else { return }
            let mlAct = V3ClipActionSnapshot(
                lx: Double(out.lx) / 32767.0,
                ly: Double(out.ly) / 32767.0,
                rx: Double(out.rx) / 32767.0,
                ry: Double(out.ry) / 32767.0,
                r2: Double(out.r2) / 255.0,
                l2: Double(out.l2) / 255.0,
                buttons: out.activeKeys.sorted(),
                tag: out.fsmOverride
            )
            lock.lock()
            let cur = latest
            let divergence: Bool = {
                if let fsmAct = cur.fsmAction {
                    return V3ClipActionSnapshot.diverges(fsmAct, mlAct)
                }
                return V3ClipActionSnapshot.diverges(cur.appliedAction, mlAct)
            }()
            let qteClsInt: Int = {
                switch out.s1.qte {
                case .none: return 0
                case .doorPrompt: return 1
                case .lockpickHotwire: return 2
                case .menuConfirm: return 3
                }
            }()
            let merged = V3ClipFrameTelemetry(
                s1State: out.s1.state.rawValue,
                motionEma: out.s1.motionEma,
                upperHoodLCR: [
                    out.s1.upperHoodClearanceLeft,
                    out.s1.upperHoodClearanceCenter,
                    out.s1.upperHoodClearanceRight
                ],
                rawFrameDiff: out.s1.rawFrameDiff,
                actConf: out.s0.actConf,
                rawActConf: out.s0.rawActConf,
                oodConf: out.s0.oodConf,
                rawNeuralRiskProb: out.s0.rawNeuralRiskProb,
                fsmActive: cur.fsmActive,
                fsmDryRun: cur.fsmDryRun,
                fsmTag: cur.fsmTag,
                hfsmPhase: out.hfsmPhase ?? cur.hfsmPhase,
                hfsmCode: out.hfsmCode ?? cur.hfsmCode,
                hfsmLabel: out.hfsmLabel ?? cur.hfsmLabel,
                hfsmRetreatTo: out.hfsmRetreatTo ?? cur.hfsmRetreatTo,
                hfsmAdvanceTo: out.hfsmAdvanceTo ?? cur.hfsmAdvanceTo,
                hfsmTransition: out.hfsmTransition ?? cur.hfsmTransition,
                hfsmReason: out.hfsmReason ?? cur.hfsmReason,
                hfsmCallStack: !out.hfsmCallStack.isEmpty ? out.hfsmCallStack : cur.hfsmCallStack,
                hfsmReturnTo: out.hfsmReturnTo ?? cur.hfsmReturnTo,
                hfsmLoopPattern: (out.hfsmLoopAlert?.active == true ? out.hfsmLoopAlert?.pattern : nil) ?? cur.hfsmLoopPattern,
                fsmAction: cur.fsmAction,
                mlAct: mlAct,
                appliedAction: cur.appliedAction,
                divergenceDetected: divergence,
                egoSpeed: out.egoSpeed,
                closingRateC: out.closingRateC,
                depthCue6: out.depthCue6,
                corridorDepth9: out.s1.corridorDepth9,
                lowerWingDepthLR: out.s1.lowerWingDepthLR,
                roadSeg9: out.s1.corridorRoad9,
                poleProx9: out.s1.poleProx9,
                pillarCenterProx: out.s1.pillarCenterProx,
                minimapGpsConf: out.s1.minimapGpsConf,
                minimapNavSteer: out.s1.minimapNavSteer,
                minimapNearSteer: out.s1.minimapNav.minimapNearSteer,
                minimapFarSteer: out.s1.minimapNav.minimapFarSteer,
                minimapTurnAhead: out.s1.minimapNav.minimapTurnAhead,
                minimapDiff: out.s1.minimapDiff,
                stuckProb: out.s0.stuckProb,
                visionStuckProb: out.s1.visionStuckProb,
                flowMagMean: out.flowMagMean,
                flowYawRate: out.flowYawRate,
                flowFoeX: out.flowFoeX,
                flowDiv: out.flowDiv,
                qteCls: qteClsInt,
                qteProb: out.s1.qteConfidence,
                roadFrac: out.s1.roadFrac,
                vehFrac: out.s1.vehFrac,
                waterFrac: out.s1.waterFrac,
                lane: out.s1.lane,
                traffic: out.s1.traffic,
                route: out.s1.route,
                minimapGeo: out.s1.minimapGeo,
                bev25cm: out.bev25cm,
                dynamicTruth: out.dynamicTruth,
                audio: cur.audio,
                v3LiveOCRSample: cur.v3LiveOCRSample,
                modelVersion: out.modelVersion,
                wmSurprise: out.wmSurprise,
                zSurprise: Double(out.v3.zSurprise),
                stageDoneProb: out.stageDoneProb,
                neuralFlowYawRate: out.neuralFlowYawRate,
                topSkillName: out.topSkillName,
                topSkillProb: out.topSkillProb,
                actChunk: out.actChunk,
                skillProbs: out.skillProbs
            )
            latest = merged
            latestDict = merged.toDictionary()
            lock.unlock()
        }

        func snapshot() -> V3ClipFrameTelemetry {
            lock.lock()
            defer { lock.unlock() }
            return latest
        }

        func snapshotDictionary() -> [String: Any] {
            lock.lock()
            defer { lock.unlock() }
            return latestDict
        }
    }
    private let liveClipTelemetryCache = LiveClipTelemetryCache()

    // Single-Skill Unit Test Runner (`POST /api/v3/fsm/run_skill`)
    private var singleSkillRunTask: Task<Void, Never>? = nil
    private var singleSkillRunId: UUID? = nil
    private var isSingleSkillRunActive: Bool = false
    private var singleSkillClipActive: Bool = false
    private var singleSkillStartedAtTs: TimeInterval = 0
    private var singleSkillTargetName: String = ""
    private var singleSkillTimeoutSec: Double = 0
    private var singleSkillCompletionWaiters: [CheckedContinuation<[String: Any], Never>] = []
    public private(set) var lastFSMReturnValue: String? = nil
    public private(set) var lastSkillRunSummary: [String: Any]? = nil

    private final class V3EventFrameGate: @unchecked Sendable {
        let lock = NSLock()
        var handlerAttached: Bool = false
        var autoRunActive: Bool = false
        var inFlight: Bool = false
        var latestPB: CVPixelBuffer? = nil
        var latestSeq: UInt64 = 0
        var lastDispatchedSeq: UInt64 = 0
        var passivePreviewOnly: Bool = false
        var recordingActive: Bool = false
        var humanTakeoverActive: Bool = false
        var lastPassiveDispatchTs: TimeInterval = 0
        var lastWebV3AccessTs: TimeInterval = 0
        var projDir: String = ""
        var explicitQTE: String = ""
        var mapSearchRunning: Bool = false
        var payNSpraySellMenu: Bool = false
        var isKeyClonerDoorMenu: Bool = false
        var isLockedDoorPrompt: Bool = false
        var isHoodOrTrunkPrompt: Bool = false
        var isPassengerSeatPrompt: Bool = false
        var isOnFootNpcPrompt: Bool = false
        var isWaterSwimPrompt: Bool = false
        var isPauseOrMapMenuPrompt: Bool = false
    }
    private let v3FrameGate = V3EventFrameGate()

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    // MARK: - Init

    public init(
        initialGoal: String? = nil,
        initialEnginePreference: WorldModelEngineSelection? = nil,
        startBackgroundServices: Bool = true
    ) {
        let creds = ChiakiHostCredentials.loadFromChiakiPlist()
        self.credentials = creds
        self.hostIP = creds?.hostIP ?? "192.168.100.128"
        self.consoleName = creds?.nickname ?? "PS5"

        let savedRes = UserDefaults.standard.integer(forKey: "ps5_stream_resolution_preset")
        self.resolutionPreset = (1...4).contains(savedRes) ? savedRes : 3

        let defaultGoal = (initialGoal?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false)
            ? initialGoal!
            : "找一輛車並開去噴漆店賣掉"
        self.longTermGoal = defaultGoal
        self.shortTermGoal = defaultGoal
        self.v3GoalText = defaultGoal

        if let savedMetaModel = UserDefaults.standard.string(forKey: "ps5_local_meta_vlm_model_id"),
           !savedMetaModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            self.localMetaVLMModelID = savedMetaModel
        }
        if UserDefaults.standard.object(forKey: "ps5_v3_invert_camera_pitch_y") != nil {
            self.v3InvertCameraPitchY = UserDefaults.standard.bool(forKey: "ps5_v3_invert_camera_pitch_y")
        }

        let resolvedEnginePref: WorldModelEngineSelection = {
            if let explicit = initialEnginePreference {
                return explicit
            }
            if let saved = UserDefaults.standard.string(forKey: "ps5.worldModel.enginePreference"),
               let parsed = WorldModelEngineSelection.parse(saved) {
                return parsed
            }
            return .auto
        }()
        self.worldModelEnginePreference = resolvedEnginePref
        self.worldModelV3.requestedEnginePreference = resolvedEnginePref

        let defaultDatasetsDir: String = {
            if let saved = UserDefaults.standard.string(forKey: "ps5_training_datasets_dir"), !saved.isEmpty {
                return saved
            }
            let base = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? FileManager.default.homeDirectoryForCurrentUser
            return base.appendingPathComponent("PS5AIStudio_Datasets").path
        }()
        self.datasetsDirectoryPath = defaultDatasetsDir

        self.worldModelV3.setInvertCameraPitchY(self.v3InvertCameraPitchY)
        self.worldModelV3.vlmAssistEnabled = self.v3VLMAssistEnabled
        self.minimalFSM.matcher.continuousEventROIEnabled = self.continuousEventROIEnabled
        self.worldModelV3.vlmMapAndSellOnly = self.v3VLMMapAndSellOnly
        self.worldModelV3.intentStageLockEnabled = self.v3IntentStageLockEnabled
        let initV4Avail = self.worldModelV3.refreshV4Availability(projectDir: resolvedProjectDir())
        self.v4ModelAvailable = initV4Avail.v4Available
        self.v4B3ModelAvailable = initV4Avail.v4B3Available
        self.v5ModelAvailable = self.worldModelV3.isV5ModelAvailable
        self.activeLatentSpaceId = self.worldModelV3.latentSpaceId
        self.v3RuleEntries = self.worldModelV3.ruleEngine.statusEntries()

        self.minimalFSM.ensureInitialized(projectDir: resolvedProjectDir())
        self.gpuFeatureRegistry.attachProjectDir(resolvedProjectDir())
        let profForMatcher = self.computeProfiler
        self.minimalFSM.matcher.onGpuMatchTelemetry = { ms in
            profForMatcher.record(lane: "GPU", task: "V3 Metal EventROI", durationMs: ms)
        }
        self.menuShopCatalog = GTA6MenuShopCatalog.loadOrCreateDefault(at: menuCatalogFileURL)
        self.savedEpisodes = TrainingDatasetRecorder.loadSavedEpisodes(from: URL(fileURLWithPath: defaultDatasetsDir))

        var lastTelemetryUpdate: TimeInterval = 0
        self.decoder.onTelemetry = { [weak self] fps, res in
            let now = Date().timeIntervalSinceReferenceDate
            guard now - lastTelemetryUpdate >= 0.45 else { return }
            lastTelemetryUpdate = now
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.streamFPS != fps { self.streamFPS = fps }
                let rf = self.decoder.currentRenderFPS()
                if self.renderFPS != rf { self.renderFPS = rf }
                if self.videoResolution != res { self.videoResolution = res }
            }
        }
        self.decoder.onNeedsIDR = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let bridge = self.bridgePtr, self.isConnected else { return }
                chiaki_bridge_request_idr(bridge)
            }
        }
        self.attachV3H264FrameHandler()
        let profForSharpDepth = self.computeProfiler
        self.worldModelV3.setPerceptionRunning(false)
        self.worldModelV3.setSharpDepthProfilerCallback { ms in
            profForSharpDepth.record(lane: "ANE", task: "SharpDepth V2", durationMs: ms)
            profForSharpDepth.tickBlock("sharp_depth_v2")
        }

        if startBackgroundServices {
            let server = NativeLANWebServer(port: 8766, model: self)
            self.lanServer = server
            self.lanWebURL = server.lanURLString
            server.start()

            self.syncTraceProfilingState()
            self.start60HzControllerLoop()
            self.applyEnginePreset(.localWorldModelV2)
            self.discoverPS5OnLAN(silent: true)
        }
    }

    // MARK: - Helpers & Project Paths

    public func resolvedProjectDir() -> String {
        if let envRoot = ProcessInfo.processInfo.environment["PS5_STUDIO_ROOT"], !envRoot.isEmpty {
            return envRoot
        }
        if let bundleProjectDir = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String,
           !bundleProjectDir.isEmpty,
           FileManager.default.fileExists(atPath: bundleProjectDir) {
            return bundleProjectDir
        }
        return FileManager.default.currentDirectoryPath
    }

    public static func resolutionPresetLabel(_ preset: Int) -> String {
        switch preset {
        case 1: return "360p"
        case 2: return "540p"
        case 3: return "720p"
        case 4: return "1080p"
        default: return "720p"
        }
    }

    public func appendTimeline(source: String, detail: String, latencyMs: Int = 0) {
        let item = UnifiedDecisionLogItem(
            timestamp: Self.timeFormatter.string(from: Date()),
            source: source,
            detail: detail,
            latencyMs: latencyMs
        )
        unifiedTimeline.insert(item, at: 0)
        if unifiedTimeline.count > 80 {
            unifiedTimeline.removeLast(unifiedTimeline.count - 80)
        }
    }

    public func touchWebComputeProfilingLease(seconds: Double = 20.0) {
        let now = Date().timeIntervalSinceReferenceDate
        let wasExpired = (now >= webComputeProfilingLeaseUntil)
        let targetUntil = max(webComputeProfilingLeaseUntil, now + seconds)
        webComputeProfilingLeaseUntil = targetUntil
        if wasExpired || !computeProfiler.isProfilingEnabled() {
            syncTraceProfilingState()
        }
        // Automatically stop SystemResourceSampler once lease expires so idle headless CPU stays near 0%.
        let delayNs = UInt64(max(1.0, (targetUntil - now) + 1.0) * 1_000_000_000)
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: delayNs)
            guard let self else { return }
            if Date().timeIntervalSinceReferenceDate >= self.webComputeProfilingLeaseUntil {
                self.syncTraceProfilingState()
            }
        }
    }

    nonisolated public func touchWebV3PreviewLease() {
        let now = Date().timeIntervalSinceReferenceDate
        v3FrameGate.lock.withLock {
            v3FrameGate.lastWebV3AccessTs = now
        }
    }

    public func setMiniTraceExpanded(_ expanded: Bool) {
        isMiniTraceExpanded = expanded
        syncTraceProfilingState()
    }

    private func syncTraceProfilingState() {
        let now = Date().timeIntervalSinceReferenceDate
        let webActive = (now < webComputeProfilingLeaseUntil)
        let shouldProfile = !isPureTrainingMode && (isMiniTraceExpanded || webActive)
        computeProfiler.setProfilingEnabled(shouldProfile)
        if shouldProfile {
            resourceSampler.start(model: self)
        } else {
            resourceSampler.stop()
        }
    }

    // MARK: - Engine Preset & V3 World Model Controls

    public func applyEnginePreset(_ preset: StudioEnginePreset) {
        enginePreset = preset
        worldModelV3.resetSession()
        v3LiveVitality = worldModelV3.latestLiveVitality
        worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
        v3GoalText = worldModelV3.currentGoalText
        v3StatusText = worldModelV3.statusSummary
        v3RuleEntries = worldModelV3.ruleEngine.statusEntries()
        statusMessage = "🧠 V3 世界模型就緒（ANE + Minimal Core v0.1）"
        Task { @MainActor [weak self] in
            for _ in 0..<40 {
                try? await Task.sleep(nanoseconds: 250_000_000)
                guard let self else { return }
                self.syncWorldModelEnginePublishedState()
                self.v3StatusText = self.worldModelV3.statusSummary
                if self.worldModelV3.isLoaded || self.worldModelV3.loadError != nil { break }
            }
        }
    }

    public func syncWorldModelEnginePublishedState() {
        let req = worldModelV3.requestedEnginePreference
        let act = worldModelV3.activeEngine
        let latSpace = worldModelV3.latentSpaceId
        let v4 = worldModelV3.isV4ModelAvailable
        let v4B3 = worldModelV3.isV4B3ModelAvailable
        let v5 = worldModelV3.isV5ModelAvailable
        let fb = worldModelV3.fallbackReason
        if worldModelEnginePreference != req { worldModelEnginePreference = req }
        if activeWorldModelEngine != act { activeWorldModelEngine = act }
        if activeLatentSpaceId != latSpace { activeLatentSpaceId = latSpace }
        if v4ModelAvailable != v4 { v4ModelAvailable = v4 }
        if v4B3ModelAvailable != v4B3 { v4B3ModelAvailable = v4B3 }
        if v5ModelAvailable != v5 { v5ModelAvailable = v5 }
        if worldModelFallbackReason != fb { worldModelFallbackReason = fb }
    }

    public func refreshWorldModelEngineAvailability() {
        let avail = worldModelV3.refreshV4Availability(projectDir: resolvedProjectDir())
        let v5 = worldModelV3.isV5ModelAvailable
        if v4ModelAvailable != avail.v4Available { v4ModelAvailable = avail.v4Available }
        if v4B3ModelAvailable != avail.v4B3Available { v4B3ModelAvailable = avail.v4B3Available }
        if v5ModelAvailable != v5 { v5ModelAvailable = v5 }
    }

    public func setWorldModelEngine(_ preference: WorldModelEngineSelection) {
        worldModelEnginePreference = preference
        UserDefaults.standard.set(preference.rawValue, forKey: "ps5.worldModel.enginePreference")
        let projDir = resolvedProjectDir()
        let avail = worldModelV3.refreshV4Availability(projectDir: projDir)
        v4ModelAvailable = avail.v4Available
        v4B3ModelAvailable = avail.v4B3Available
        isSwitchingWorldModelEngine = true
        v3StatusText = "⏳ 切換世界模型引擎至 \(preference.shortTag)..."
        worldModelV3.switchEngine(preference: preference, projectDir: projDir) { [weak self] ok, fb in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isSwitchingWorldModelEngine = false
                self.syncWorldModelEnginePublishedState()
                self.v3StatusText = self.worldModelV3.statusSummary
                let activeVer = self.worldModelV3.modelVersionTag
                if ok {
                    if let fb, !fb.isEmpty {
                        self.statusMessage = "⚠️ V4.0 尚未就緒（\(fb)），已自動退回 \(activeVer)"
                        self.appendTimeline(source: "⚙️ 引擎退回", detail: "請求 \(preference.shortTag) → 自動退回 \(activeVer) (\(fb))")
                    } else {
                        self.statusMessage = "🧠 世界模型引擎已切換：\(activeVer)"
                        self.appendTimeline(source: "⚙️ 引擎切換", detail: "pref=\(preference.rawValue) → active=\(activeVer)")
                    }
                } else {
                    self.statusMessage = "❌ 世界模型引擎切換失敗：\(fb ?? "unknown")"
                    self.appendTimeline(source: "❌ 引擎切換", detail: "pref=\(preference.rawValue) 失敗：\(fb ?? "unknown")")
                }
            }
        }
    }

    public func setV3PipelineConfig(
        vlmAssistEnabled: Bool? = nil,
        vlmMapAndSellOnly: Bool? = nil,
        intentStageLockEnabled: Bool? = nil,
        invertCameraPitchY: Bool? = nil,
        worldModelEngine: WorldModelEngineSelection? = nil,
        sharpDepthV2Enabled: Bool? = nil
    ) {
        if let v = vlmAssistEnabled { v3VLMAssistEnabled = v }
        if let v = vlmMapAndSellOnly { v3VLMMapAndSellOnly = v }
        if let v = intentStageLockEnabled { v3IntentStageLockEnabled = v }
        if let v = invertCameraPitchY { v3InvertCameraPitchY = v }
        worldModelV3.updateConfig(
            vlmAssistEnabled: vlmAssistEnabled,
            vlmMapAndSellOnly: vlmMapAndSellOnly,
            intentStageLockEnabled: intentStageLockEnabled,
            invertCameraPitchY: invertCameraPitchY,
            sharpDepthV2Enabled: sharpDepthV2Enabled
        )
        if let eng = worldModelEngine {
            setWorldModelEngine(eng)
        }
        if !worldModelV3.vlmAssistEnabled {
            localMetaVLMStatus = "🔇 已關閉（V3 單一思維鏈純 ANE · 0% GPU）"
        } else if worldModelV3.vlmMapAndSellOnly {
            localMetaVLMStatus = "💤 休眠中（V3 僅地圖/賣車按需喚醒 · 0% GPU）"
        }
        appendTimeline(
            source: "⚙️ V3 配置",
            detail: "vlmAssist=\(worldModelV3.vlmAssistEnabled) mapSellOnly=\(worldModelV3.vlmMapAndSellOnly) stageLock=\(worldModelV3.intentStageLockEnabled) engine=\(worldModelEnginePreference.rawValue)->\(worldModelV3.activeEngine)"
        )
    }

    public func setV3Goal(_ goal: String) {
        let trimmed = goal.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = trimmed.isEmpty ? "find_car_and_cruise" : trimmed
        worldModelV3.setGoal(effective)
        v3GoalText = worldModelV3.currentGoalText
        longTermGoal = v3GoalText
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
        if !isPerceptionRunning && !isAIRunning && !isRecordingEpisode && !liveClipRecorder.isRecording {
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

    /// Starts a timed 0%-HUD, 0%-Metal-GPU native H.264 clip + telemetry recording.
    /// When `config.stepMode == true`, automatically starts AI and guarantees `stopAI()` + `minimalFSM.stop()` on completion or manual stop.
    public func startLiveClipRecording(config: V3LiveClipConfig) throws -> V3LiveClipStartResult {
        decoder.setAIExtractionEnabled(true)
        decoder.touchWebFrameLease(seconds: config.durationSec + 2.0)
        attachV3H264FrameHandler(force: true)

        let started = try liveClipRecorder.start(
            projectDir: resolvedProjectDir(),
            config: config,
            onDurationExpired: { [weak self] wasStepMode, _ in
                guard wasStepMode else { return }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.stopAI()
                    self.minimalFSM.stop()
                }
            },
            onFinished: { [weak self] meta in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if meta.stepMode {
                        if self.isAIRunning { self.stopAI() }
                        if self.minimalFSM.isActive { self.minimalFSM.stop() }
                    }
                    if !self.isPerceptionRunning && !self.isAIRunning && !self.isRecordingEpisode && !self.isV3RolloutRecording && !self.mapSearchState.isRunning {
                        self.decoder.setAIExtractionEnabled(false)
                    }
                    self.appendTimeline(
                        source: "🎞️ Clip 完成",
                        detail: "\(meta.label) [\(meta.sampleMode)] \(meta.frameCount)幀/\(String(format: "%.1f", meta.durationSec))s • div=\(meta.divergenceFrames)"
                    )
                }
            }
        )

        if config.stepMode {
            startAI(skipPauseToPlan: true)
        }
        appendTimeline(
            source: "🎞️ Clip 開始",
            detail: "\(config.label) [\(config.sampleMode)] \(String(format: "%.1f", config.durationSec))s @ \(config.fps)fps step=\(config.stepMode)"
        )
        return started
    }

    /// Immediately stops an active native clip recording, finalizes `clip.mp4` + `meta.json`,
    /// and enforces `stopAI()` + `minimalFSM.stop()` whenever `stepMode == true`.
    public func stopLiveClipRecording(stopReason: String = "manual_stop") async -> (meta: V3LiveClipMeta?, wasRecording: Bool, wasStepMode: Bool) {
        let wasStepModeNow = liveClipRecorder.currentStepMode
        if wasStepModeNow {
            stopAI()
            minimalFSM.stop()
        }
        let result = await liveClipRecorder.stop(stopReason: stopReason)
        if result.wasStepMode {
            if isAIRunning { stopAI() }
            if minimalFSM.isActive { minimalFSM.stop() }
        }
        if !isPerceptionRunning && !isAIRunning && !isRecordingEpisode && !isV3RolloutRecording && !mapSearchState.isRunning {
            decoder.setAIExtractionEnabled(false)
        }
        return result
    }

    // MARK: - Single-Skill Live Runner (`POST /api/v3/fsm/run_skill`) & AI Fixture Slot Loader (`POST /api/v3/fixture/load_ai_slot`)

    public enum SingleSkillRunError: LocalizedError {
        case invalidSkill(String)
        case pureTrainingModeActive
        case activationFailed(String)

        public var httpStatus: String {
            switch self {
            case .invalidSkill, .activationFailed:
                return "400 Bad Request"
            case .pureTrainingModeActive:
                return "409 Conflict"
            }
        }

        public var errorDescription: String? {
            switch self {
            case .invalidSkill(let msg), .activationFailed(let msg):
                return msg
            case .pureTrainingModeActive:
                return "Cannot run FSM skill while Pure Training Mode is enabled"
            }
        }
    }

    /// Extracts the latest top-level return value string from `recentTransitions` (`callee -> __entry__`) if present.
    private static func extractLatestEntryReturnValue(from transitions: [[String: Any]], skill: String? = nil) -> (value: String?, transition: [String: Any]?) {
        for trans in transitions.reversed() {
            let type = (trans["type"] as? String) ?? ""
            let to = (trans["to"] as? String) ?? ""
            let from = (trans["from"] as? String) ?? ""
            if type == "return" && to == "__entry__" {
                if let skill, !skill.isEmpty, from != skill { continue }
                let reason = (trans["reason"] as? String) ?? "done"
                return (reason, trans)
            }
        }
        return (nil, transitions.last)
    }

    /// Enriched MinimalFSM status dictionary including `lastReturnValue`, `skillRunActive`, and `lastSkillRun`.
    public func minimalFSMStatusWithRunnerDictionary() -> [String: Any] {
        var dict = minimalFSM.statusDictionary()
        let transitions = (dict["recentTransitions"] as? [[String: Any]]) ?? []
        let parsedRet = Self.extractLatestEntryReturnValue(from: transitions)
        if let ret = parsedRet.value ?? lastFSMReturnValue {
            dict["lastReturnValue"] = ret
        } else {
            dict["lastReturnValue"] = NSNull()
        }
        dict["skillRunActive"] = isSingleSkillRunActive
        if isSingleSkillRunActive {
            let elapsed = max(0.0, Date().timeIntervalSinceReferenceDate - singleSkillStartedAtTs)
            dict["activeSkillRun"] = [
                "skill": singleSkillTargetName,
                "elapsedSec": V3LiveClipRecorder.safeRound(elapsed, decimals: 3),
                "timeoutSec": V3LiveClipRecorder.safeRound(singleSkillTimeoutSec, decimals: 3),
                "recordingClip": singleSkillClipActive
            ]
        }
        if let summary = lastSkillRunSummary {
            dict["lastSkillRun"] = summary
        }
        return dict
    }

    /// Starts running ONLY a single registered SF (`entrySkill = skill`) with `stepMode`-like auto-stop on `taskDone` or `timeoutSec`.
    public func startSingleFSMSkillRun(
        skill rawSkill: String,
        cfg: [String: Any] = [:],
        timeoutSec rawTimeout: Double = 20.0,
        record60fpsLabel: String? = nil,
        dryRun: Bool = false
    ) async throws -> (runId: UUID, initialPayload: [String: Any]) {
        let skill = rawSkill.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !skill.isEmpty else {
            throw SingleSkillRunError.invalidSkill("Missing required non-empty string field 'skill'")
        }
        guard !isPureTrainingMode else {
            throw SingleSkillRunError.pureTrainingModeActive
        }

        // Cancel any previous single-skill run cleanly before starting the new one
        if isSingleSkillRunActive, let prevId = singleSkillRunId {
            await finishSingleFSMSkillRun(expectedRunId: prevId, reason: "superseded")
        }

        let timeoutSec = rawTimeout.isFinite ? max(0.5, min(120.0, rawTimeout)) : 20.0
        let projDir = resolvedProjectDir()
        let projURL = URL(fileURLWithPath: projDir)
        minimalFSM.ensureInitialized(projectDir: projDir)

        if !minimalFSM.hasCurrentScript {
            let loaded = minimalFSM.loadDefaultBundle(projectDir: projURL, entrySkill: skill, dryRun: dryRun)
            if !loaded.ok {
                let avail = minimalFSM.registeredSkills.joined(separator: ", ")
                throw SingleSkillRunError.activationFailed(loaded.error ?? "Failed to load skill '\(skill)' (registered: [\(avail)])")
            }
            if !cfg.isEmpty {
                let act = minimalFSM.activateCurrentScript(entrySkill: skill, entryCfg: cfg, dryRun: dryRun)
                if !act.ok {
                    throw SingleSkillRunError.activationFailed(act.error ?? "Failed to activate skill '\(skill)' with cfg")
                }
            }
        } else {
            let act = minimalFSM.activateCurrentScript(entrySkill: skill, entryCfg: cfg, dryRun: dryRun)
            if !act.ok {
                // Fallback: if a custom single-file script was previously loaded without `skill`, load the default bundle
                let loaded = minimalFSM.loadDefaultBundle(projectDir: projURL, entrySkill: skill, dryRun: dryRun)
                if !loaded.ok {
                    let avail = minimalFSM.registeredSkills.joined(separator: ", ")
                    throw SingleSkillRunError.activationFailed(act.error ?? loaded.error ?? "Skill '\(skill)' not registered (available: [\(avail)])")
                }
                if !cfg.isEmpty {
                    let actCfg = minimalFSM.activateCurrentScript(entrySkill: skill, entryCfg: cfg, dryRun: dryRun)
                    if !actCfg.ok {
                        throw SingleSkillRunError.activationFailed(actCfg.error ?? "Failed to activate skill '\(skill)'")
                    }
                }
            }
        }

        var startedClip: V3LiveClipStartResult? = nil
        if let rawClipLabel = record60fpsLabel?.trimmingCharacters(in: .whitespacesAndNewlines), !rawClipLabel.isEmpty {
            if liveClipRecorder.isBusy {
                _ = await stopLiveClipRecording(stopReason: "run_skill_restart")
            }
            let clipCfg = V3LiveClipConfig(
                durationSec: min(120.0, timeoutSec + 1.0),
                fps: 60,
                label: rawClipLabel,
                sampleMode: "audit",
                stepMode: false
            )
            startedClip = try startLiveClipRecording(config: clipCfg)
        }

        let runId = UUID()
        let startTs = Date().timeIntervalSinceReferenceDate
        singleSkillRunId = runId
        isSingleSkillRunActive = true
        singleSkillClipActive = (startedClip != nil)
        singleSkillStartedAtTs = startTs
        singleSkillTargetName = skill
        singleSkillTimeoutSec = timeoutSec
        minimalFSMLastTickTs = 0
        minimalFSMAutoRestartPendingAtTs = 0

        if !isAIRunning {
            startAI(skipPauseToPlan: true, preserveIntentStage: true)
        } else {
            decoder.setAIExtractionEnabled(true)
            attachV3H264FrameHandler(force: true)
            v3PausePlanPhase = .active
        }
        if controlLoopTask == nil {
            start60HzControllerLoop()
        }

        currentDecisionSource = "🧪 Single-SF [\(skill)]"
        appendTimeline(
            source: "🧪 Single-SF 啟動",
            detail: "skill=\(skill) timeout=\(String(format: "%.1f", timeoutSec))s clip=\(startedClip?.clipPath ?? "none")"
        )

        singleSkillRunTask?.cancel()
        singleSkillRunTask = Task { @MainActor [weak self] in
            let deadline = Date().timeIntervalSinceReferenceDate + timeoutSec
            while !Task.isCancelled {
                guard let self, self.isSingleSkillRunActive, self.singleSkillRunId == runId else { return }
                let st = self.minimalFSM.statusDictionary()
                let done = (st["taskDone"] as? Bool) ?? false
                let eStop = (st["emergencyStop"] as? Bool) ?? false
                let active = (st["active"] as? Bool) ?? false
                if eStop {
                    await self.finishSingleFSMSkillRun(expectedRunId: runId, reason: "emergency_stop")
                    return
                }
                if done || !active {
                    await self.finishSingleFSMSkillRun(expectedRunId: runId, reason: done ? "task_done" : "stopped")
                    return
                }
                if Date().timeIntervalSinceReferenceDate >= deadline {
                    await self.finishSingleFSMSkillRun(expectedRunId: runId, reason: "timeout")
                    return
                }
                try? await Task.sleep(nanoseconds: 25_000_000)
            }
        }

        var initial: [String: Any] = [
            "ok": true,
            "running": true,
            "skill": skill,
            "timeoutSec": V3LiveClipRecorder.safeRound(timeoutSec, decimals: 3),
            "dryRun": dryRun,
            "minimalFSM": minimalFSMStatusWithRunnerDictionary()
        ]
        if let c = startedClip {
            initial["clipPath"] = c.clipPath
            initial["clipDir"] = c.clipDir
            initial["telemetryPath"] = c.telemetryPath
            initial["metaPath"] = c.metaPath
            initial["clipFPS"] = c.config.fps
        }
        return (runId, initial)
    }

    public func awaitSingleFSMSkillRun(runId: UUID) async -> [String: Any] {
        if !isSingleSkillRunActive || singleSkillRunId != runId {
            return lastSkillRunSummary ?? ["ok": true, "minimalFSM": minimalFSMStatusWithRunnerDictionary()]
        }
        return await withCheckedContinuation { (cont: CheckedContinuation<[String: Any], Never>) in
            if !isSingleSkillRunActive || singleSkillRunId != runId {
                cont.resume(returning: lastSkillRunSummary ?? ["ok": true, "minimalFSM": minimalFSMStatusWithRunnerDictionary()])
            } else {
                singleSkillCompletionWaiters.append(cont)
            }
        }
    }

    private func finishSingleFSMSkillRun(expectedRunId: UUID, reason: String) async {
        guard isSingleSkillRunActive, singleSkillRunId == expectedRunId else { return }
        let skill = singleSkillTargetName
        let startedAt = singleSkillStartedAtTs
        let timeoutSec = singleSkillTimeoutSec
        let hadClip = singleSkillClipActive

        isSingleSkillRunActive = false
        singleSkillRunId = nil
        singleSkillClipActive = false
        singleSkillRunTask?.cancel()
        singleSkillRunTask = nil
        minimalFSMAutoRestartPendingAtTs = 0

        let preStopStatus = minimalFSM.statusDictionary()
        let elapsedSec = max(0.0, Date().timeIntervalSinceReferenceDate - startedAt)
        let transitions = (preStopStatus["recentTransitions"] as? [[String: Any]]) ?? []
        let stepCount = (preStopStatus["stepCount"] as? Int) ?? 0
        let taskDone = (preStopStatus["taskDone"] as? Bool) ?? (reason == "task_done")
        let emergencyStop = (preStopStatus["emergencyStop"] as? Bool) ?? (reason == "emergency_stop")
        let stopReason = (preStopStatus["stopReason"] as? String) ?? ""
        let timedOut = (reason == "timeout")

        let extracted = Self.extractLatestEntryReturnValue(from: transitions, skill: skill)
        let resolvedReturnValue: String = {
            if let v = extracted.value { return v }
            if timedOut { return "timeout" }
            if emergencyStop { return "emergency_stop:\(stopReason.isEmpty ? "guard" : stopReason)" }
            return reason
        }()
        lastFSMReturnValue = resolvedReturnValue

        // Enforce stepMode-like auto-stop of AI + MinimalFSM + DualSense controls
        if isAIRunning {
            stopAI()
        } else {
            minimalFSM.stop()
            releaseAllManualControls()
        }

        var clipMeta: V3LiveClipMeta? = nil
        if hadClip && liveClipRecorder.isBusy {
            let clipStopped = await stopLiveClipRecording(stopReason: "run_skill_\(reason)")
            clipMeta = clipStopped.meta
        }

        var summary: [String: Any] = [
            "ok": !emergencyStop,
            "running": false,
            "skill": skill,
            "finishReason": reason,
            "taskDone": taskDone,
            "timedOut": timedOut,
            "emergencyStop": emergencyStop,
            "stopReason": stopReason,
            "stepCount": stepCount,
            "elapsedSec": V3LiveClipRecorder.safeRound(elapsedSec, decimals: 3),
            "timeoutSec": V3LiveClipRecorder.safeRound(timeoutSec, decimals: 3),
            "lastReturnValue": resolvedReturnValue,
            "recentTransitions": transitions,
            "lastTransition": extracted.transition ?? NSNull()
        ]
        if let meta = clipMeta {
            summary["clipPath"] = meta.clipPath
            summary["telemetryPath"] = meta.telemetryPath
            summary["metaPath"] = meta.metaPath
            summary["clipFrameCount"] = meta.frameCount
            summary["clipFPS"] = meta.fps
            summary["clipMeta"] = meta.toDictionary()
        }
        lastSkillRunSummary = summary
        summary["minimalFSM"] = minimalFSMStatusWithRunnerDictionary()

        appendTimeline(
            source: "🧪 Single-SF 完成",
            detail: "skill=\(skill) reason=\(reason) ret=\(resolvedReturnValue) steps=\(stepCount) (\(String(format: "%.2f", elapsedSec))s)"
        )

        let waiters = singleSkillCompletionWaiters
        singleSkillCompletionWaiters.removeAll()
        for w in waiters {
            w.resume(returning: summary)
        }
    }

    /// Validates `slot` (`2..6` ONLY), stops any active AI/FSM, and enqueues the deterministic Pause -> Game -> Load Game sequence.
    public func loadAIFixtureSlot(_ slot: Int) throws -> [String: Any] {
        let steps = try AIFixtureSlotLoader.buildLoadSlotSteps(slot: slot)
        if isSingleSkillRunActive, let rid = singleSkillRunId {
            isSingleSkillRunActive = false
            singleSkillRunId = nil
            singleSkillRunTask?.cancel()
            singleSkillRunTask = nil
            let waiters = singleSkillCompletionWaiters
            singleSkillCompletionWaiters.removeAll()
            for w in waiters {
                w.resume(returning: ["ok": false, "running": false, "finishReason": "load_ai_slot_abort", "runId": rid.uuidString])
            }
        }
        if isAIRunning {
            stopAI()
        } else {
            minimalFSM.stop()
        }
        let queued = applyWebControllerSteps(steps, replace: true)
        statusMessage = "💾 正在載入 AI 測試存檔 Slot \(slot)（安全護欄：嚴格保護 Slot 1 與 Slots >= 7）"
        appendTimeline(
            source: "💾 Fixture 讀檔",
            detail: "Load AI Slot \(slot) • \(queued.accepted) steps (\(String(format: "%.2f", queued.totalDurationSec))s)"
        )
        return [
            "ok": true,
            "slot": slot,
            "action": "load_game_only",
            "neverSaves": true,
            "acceptedSteps": queued.accepted,
            "totalDurationSec": V3LiveClipRecorder.safeRound(queued.totalDurationSec, decimals: 3),
            "status": webControllerStatusDictionary()
        ]
    }

    // MARK: - Perception & AI Start / Stop (4-Way Coupled ANE Gating)

    /// Starts ANE / CoreML / BEV / OCR live perception WITHOUT starting AI control (`isAIRunning` stays unchanged).
    public func startPerception() {
        guard !isPureTrainingMode else {
            statusMessage = "🎬 目前為純錄影訓練模式，請先切換回正常模式再開啟感知。"
            return
        }
        if !isPerceptionRunning {
            isPerceptionRunning = true
        }
        worldModelV3.setPerceptionRunning(true)
        errorMessage = nil
        decoder.setAIExtractionEnabled(true)
        worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
        attachV3H264FrameHandler(force: true)
        let projDir = resolvedProjectDir()
        v3FrameGate.lock.withLock {
            v3FrameGate.autoRunActive = isConnected
            v3FrameGate.passivePreviewOnly = !isAIRunning
            v3FrameGate.projDir = projDir
        }
        if isConnected {
            Self.kickV3EventInference(
                gate: v3FrameGate,
                wm: worldModelV3,
                profiler: computeProfiler,
                queue: v3InferQueue,
                clipTelemetry: liveClipTelemetryCache,
                audioAnalyzer: audioEventAnalyzer
            )
        }
        if !isAIRunning {
            currentDecisionSource = "👁️ 感知預覽中（AI 待機）"
            statusMessage = "👁️ 已開啟感知（ANE / Depth / BEV 即時運行 · AI 待機）"
            appendTimeline(source: "👁️ 開啟感知", detail: "ANE / CoreML / BEV 感知已啟動（AI 保持待機）")
        }
    }

    /// Stops ALL ANE / CoreML / BEV / OCR perception (`0%` ANE). If AI is active, safely stops AI & releases controls too.
    public func stopPerception() {
        let wasAIRunning = isAIRunning || minimalFSM.isActive || mapSearchState.isRunning
        isPerceptionRunning = false
        worldModelV3.setPerceptionRunning(false)
        if wasAIRunning {
            stopAI(cancelMapSearch: true)
            return
        }
        stopV3LightweightCPUTextLoop()
        v3FrameGate.lock.withLock {
            v3FrameGate.autoRunActive = false
            v3FrameGate.passivePreviewOnly = true
            v3FrameGate.latestPB = nil
        }
        if !isRecordingEpisode && !isV3RolloutRecording && !liveClipRecorder.isRecording && !mapSearchState.isRunning {
            decoder.setAIExtractionEnabled(false)
        }
        aiActionFPS = 0
        currentDecisionSource = "已停止感知"
        statusMessage = "⏹ 已停止感知（ANE / CoreML / BEV 推論已關閉 · 0%）"
        appendTimeline(source: "⏹ 停止感知", detail: "ANE / CoreML / BEV / OCR 感知已全面停止（0% ANE）")
    }

    public func startAI(skipPauseToPlan: Bool = false, preserveIntentStage: Bool = false) {
        guard !isPureTrainingMode else {
            statusMessage = "🎬 目前為純錄影訓練模式，請先切換回「🧠 V3 世界模型」再啟動 AI。"
            return
        }
        // 4-way coupling: starting AI ALWAYS turns Perception ON first!
        if !isPerceptionRunning {
            isPerceptionRunning = true
        }
        worldModelV3.setPerceptionRunning(true)
        guard !isAIRunning else {
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = isConnected
                v3FrameGate.passivePreviewOnly = false
            }
            return
        }
        isAIRunning = true
        errorMessage = nil
        decoder.setAIExtractionEnabled(true)
        worldModelV3.resetSession(preserveIntentStage: preserveIntentStage)
        v3LiveVitality = worldModelV3.latestLiveVitality
        worldModelV3.updateConfig(
            vlmAssistEnabled: v3VLMAssistEnabled,
            vlmMapAndSellOnly: v3VLMMapAndSellOnly,
            intentStageLockEnabled: v3IntentStageLockEnabled,
            invertCameraPitchY: v3InvertCameraPitchY
        )
        worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
        v3GoalText = worldModelV3.currentGoalText
        v3StatusText = worldModelV3.statusSummary
        attachV3H264FrameHandler(force: true)
        v3FrameGate.lock.withLock {
            v3FrameGate.autoRunActive = isConnected
            v3FrameGate.passivePreviewOnly = false
            v3FrameGate.projDir = resolvedProjectDir()
        }
        if v3ContinuousOCREnabled {
            startV3LightweightCPUTextLoop()
        } else {
            stopV3LightweightCPUTextLoop()
        }

        if autoStartMinimalFSM && !minimalFSM.isActive {
            let projDir = resolvedProjectDir()
            minimalFSM.ensureInitialized(projectDir: projDir)
            minimalFSMLastTickTs = 0
            minimalFSMAutoRestartPendingAtTs = 0
            minimalFSMAutoRestartCount = 0
            let trimmedEntry = defaultMinimalFSMEntrySkill.trimmingCharacters(in: .whitespacesAndNewlines)
            let entrySkill = trimmedEntry.isEmpty ? "main_loop" : trimmedEntry

            let autoRes: (ok: Bool, error: String?)
            let autoModeLabel: String
            if minimalFSM.hasCurrentScript && (!minimalFSM.isDefaultBundleLoaded || minimalFSM.currentEntrySkill == entrySkill) {
                let reactivated = minimalFSM.activateCurrentScript()
                if reactivated.ok {
                    autoRes = reactivated
                    autoModeLabel = "已重新啟用已載入腳本"
                } else {
                    autoRes = minimalFSM.loadDefaultBundle(
                        projectDir: URL(fileURLWithPath: projDir),
                        entrySkill: entrySkill
                    )
                    autoModeLabel = "載入預設 SF Bundle"
                }
            } else {
                autoRes = minimalFSM.loadDefaultBundle(
                    projectDir: URL(fileURLWithPath: projDir),
                    entrySkill: entrySkill
                )
                autoModeLabel = "載入預設 SF Bundle"
            }

            if autoRes.ok {
                let stackPreview = minimalFSM.activeCallStack.isEmpty
                    ? minimalFSM.currentEntrySkill
                    : minimalFSM.activeCallStack.joined(separator: " ➔ ")
                v3StatusText = "⚡ SF: \(stackPreview) • 待步進"
                currentDecisionSource = "⚡ MinimalFSM [\(stackPreview)]"
                appendTimeline(
                    source: "⚡ MinimalFSM 自動啟動",
                    detail: "\(autoModeLabel) • entry=\(minimalFSM.currentEntrySkill) • skills=\(minimalFSM.registeredSkills.count) • stack=\(minimalFSM.activeCallStack.joined(separator: "→"))"
                )
            } else {
                appendTimeline(
                    source: "⚠️ MinimalFSM 啟動失敗",
                    detail: "entry=\(entrySkill) • \(autoRes.error ?? "unknown")（退回 V3 純神經網路待命）"
                )
            }
        }

        if v3PausePlanEnabled && !skipPauseToPlan && worldModelV3.vlmAssistEnabled && !worldModelV3.vlmMapAndSellOnly {
            let prompt = v3PausePlanGoalPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? v3GoalText
                : v3PausePlanGoalPrompt
            v3PausePlanTask?.cancel()
            v3PausePlanTask = Task { @MainActor [weak self] in
                await self?.runV3PauseToPlanStartup(goalPrompt: prompt)
            }
        } else {
            v3PausePlanPhase = .active
            statusMessage = "🧠 V3 世界模型 AI 已啟動（\(worldModelV3.computeUnitsLabel)）"
            appendTimeline(
                source: "🧠 V3 啟動",
                detail: "目標：\(v3GoalText) • \(worldModelV3.computeUnitsLabel) • vlm=\(v3VLMAssistEnabled)/mapSellOnly=\(v3VLMMapAndSellOnly)/stageLock=\(v3IntentStageLockEnabled)"
            )
        }
    }

    public func stopAI(cancelMapSearch: Bool = true) {
        isAIRunning = false
        // 4-way coupling: stopping AI ALWAYS stops Perception too (0% ANE at rest)!
        isPerceptionRunning = false
        worldModelV3.setPerceptionRunning(false)
        minimalFSM.stop()
        worldModelV3.setMinimalFSMFullSFTakeoverActive(false)
        minimalFSMLastTickTs = 0
        minimalFSMAutoRestartPendingAtTs = 0
        minimalFSMAutoRestartCount = 0
        v3PausePlanTask?.cancel()
        v3PausePlanTask = nil
        v3PausePlanPhase = .idle
        v3VLMOverrideUntilTs = 0
        v3VLMOverrideButtonMask = 0
        stopV3LightweightCPUTextLoop()
        if cancelMapSearch {
            stopVLMMapSearch()
        }
        v3FrameGate.lock.withLock {
            v3FrameGate.autoRunActive = false
            v3FrameGate.passivePreviewOnly = true
            v3FrameGate.latestPB = nil
        }
        if !isRecordingEpisode && !isV3RolloutRecording && !liveClipRecorder.isRecording && !mapSearchState.isRunning {
            decoder.setAIExtractionEnabled(false)
        }
        aiActionFPS = 0
        releaseAllManualControls()
        currentDecisionSource = "已停止 AI 與感知"
        statusMessage = "⏹ 已停止 AI 與感知（所有按鍵已歸零 • ANE 0%）"
    }

    // MARK: - Chiaki Connection, Discovery & Audio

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
                    if !self.isConnected { self.hostIP = found.ip }
                    if let name = found.hostName, !name.isEmpty { self.consoleName = name }
                    ChiakiHostCredentials.saveHostIP(found.ip)
                    let stateText = found.isStandby ? "待命中" : "開機中"
                    self.statusMessage = "🔍 已偵測到 \(found.hostName ?? self.consoleName)（\(found.ip) • \(stateText)）"
                } else if !silent {
                    self.statusMessage = "⚠️ 區網未偵測到 PS5，請確認與 Mac 在同一網路。"
                }
            }
        }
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
                    guard let morningPtr = morningRaw.bindMemory(to: UInt8.self).baseAddress else { return nil }
                    return chiaki_bridge_create(
                        hostC, regC, morningPtr, creds.isPS5,
                        Int32(resolutionPreset), 60,
                        videoCallback, eventCallback, selfPtr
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
                pcm: pcm, samplesPerChannel: samplesPerChannel,
                channels: channels, sampleRate: sampleRate
            )
            model.datasetRecorder.appendAudioPCM(
                pcm: pcm, samplesPerChannel: samplesPerChannel,
                channels: channels, sampleRate: sampleRate
            )
            model.liveClipRecorder.appendAudioPCM(
                pcm: pcm, samplesPerChannel: samplesPerChannel,
                channels: channels, sampleRate: sampleRate
            )
            model.audioEventAnalyzer.appendPCM(
                pcm: pcm, samplesPerChannel: samplesPerChannel,
                channels: channels, sampleRate: sampleRate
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
        if liveClipRecorder.isBusy {
            Task { @MainActor [weak self] in
                _ = await self?.stopLiveClipRecording(stopReason: "disconnected")
            }
        }
        stopAI()
        audioPlayer.stop()
        audioEventAnalyzer.reset()

        if let bridge = bridgePtr {
            bridgePtr = nil
            let idle = ChiakiBridgeControllerState(
                buttons: 0, l2_state: 0, r2_state: 0,
                left_x: 0, left_y: 0, right_x: 0, right_y: 0
            )
            _ = chiaki_bridge_set_controller(bridge, idle)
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

    private func handleChiakiEvent(type: Int32, reason: Int32, message: String) {
        TelemetryDatabase.shared.log(TelemetryLogEntry(
            source: "chiaki_event",
            summary: "type=\(type) reason=\(reason) msg=\(message)"
        ))
        if type == Int32(CB_EVENT_CONNECTED) {
            isConnecting = false
            isConnected = true
            errorMessage = nil
            worldModelV3.ensureLoadedAsync(projectDir: resolvedProjectDir())
            let needsExtraction = !isPureTrainingMode && (isPerceptionRunning || isAIRunning || isRecordingEpisode || isV3RolloutRecording || liveClipRecorder.isRecording)
            decoder.setAIExtractionEnabled(needsExtraction)
            if !isPureTrainingMode {
                attachV3H264FrameHandler(force: true)
            }
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = !isPureTrainingMode && (isPerceptionRunning || isAIRunning)
                v3FrameGate.passivePreviewOnly = !isAIRunning
            }
            statusMessage = "已直連 \(consoleName) (\(hostIP)) • 60 Hz DualSense 就緒（感知待機 0% ANE）"
        } else if type == Int32(CB_EVENT_QUIT) {
            isConnecting = false
            isConnected = false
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

    // MARK: - Manual & Public Web Controller API (`/api/control`)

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

    public func triggerDoubleTapR3CameraRecenter(reason: String, forceManual: Bool = false) {
        guard isConnected, !isPausedForVLM else { return }
        if !forceManual && isHumanTakingOver { return }
        let nowTs = Date().timeIntervalSinceReferenceDate
        if !forceManual && (nowTs - lastDoubleTapR3At) < 1.8 { return }
        lastDoubleTapR3At = nowTs
        appendTimeline(source: "🎥 雙按R3回正", detail: reason)
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.autoRecenterR3Until = Date().timeIntervalSinceReferenceDate + 0.07
            self.syncControllerPacket60Hz()
            try? await Task.sleep(nanoseconds: 190_000_000)
            guard !self.isPausedForVLM, (forceManual || !self.isHumanTakingOver) else { return }
            self.autoRecenterR3Until = Date().timeIntervalSinceReferenceDate + 0.07
            self.syncControllerPacket60Hz()
        }
    }

    // MARK: - H.264 1:1 Event-Driven V3 World Model Frame Gate

    private func attachV3H264FrameHandler(force: Bool = false) {
        let alreadyAttached = v3FrameGate.lock.withLock { () -> Bool in
            if !force && v3FrameGate.handlerAttached { return true }
            v3FrameGate.handlerAttached = true
            return false
        }
        guard !alreadyAttached else { return }
        let gate = v3FrameGate
        let wmRef = worldModelV3
        let profRef = computeProfiler
        let queueRef = v3InferQueue
        let clipRecRef = liveClipRecorder
        let clipTelemRef = liveClipTelemetryCache
        let audioRef = audioEventAnalyzer
        decoder.setDecodedPixelBufferHandler { pb in
            if clipRecRef.isRecording {
                clipRecRef.appendFrameIfDue(
                    pixelBuffer: pb,
                    nowTs: Date().timeIntervalSinceReferenceDate,
                    telemetry: clipTelemRef.snapshot()
                )
            }
            gate.lock.withLock {
                gate.latestSeq &+= 1
                gate.latestPB = pb
            }
            Self.kickV3EventInference(gate: gate, wm: wmRef, profiler: profRef, queue: queueRef, clipTelemetry: clipTelemRef, audioAnalyzer: audioRef)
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

    /// BEV V3.7 P0 Cockpit 3D Voxel throttle policy:
    ///   - `0.0s` (full native 30–60 FPS!) whenever a native Cockpit 3D/2D BEV viewport is attached OR human controller takeover is active.
    ///   - `0.10s` (`10 Hz`) when ONLY Web V3 tab was accessed within the last 4.0s.
    ///   - `0.50s` (`2 Hz`) ONLY when completely unsubscribed & idle.
    public nonisolated static func passivePreviewMinIntervalSec(
        hasNativeBEVSubscriber: Bool,
        isHumanTakingOver: Bool,
        nowTs: TimeInterval,
        lastWebV3AccessTs: TimeInterval
    ) -> TimeInterval {
        if hasNativeBEVSubscriber || isHumanTakingOver {
            return 0.0
        }
        return (nowTs - lastWebV3AccessTs < 4.0) ? 0.10 : 0.50
    }

    nonisolated private static func kickV3EventInference(
        gate: V3EventFrameGate,
        wm wmRef: WorldModelV3Pipeline,
        profiler profRef: ComputeTimelineProfiler,
        queue queueRef: DispatchQueue,
        clipTelemetry clipTelemRef: LiveClipTelemetryCache,
        audioAnalyzer audioRef: V3AudioEventAnalyzer
    ) {
        let hasNativeBEVSub = wmRef.previewRelay.hasLivePreviewSubscriber
        let shouldStart: Bool = gate.lock.withLock {
            guard gate.autoRunActive, !gate.inFlight, gate.latestPB != nil, gate.latestSeq != gate.lastDispatchedSeq else {
                return false
            }
            if gate.passivePreviewOnly && !gate.recordingActive {
                let now = Date().timeIntervalSinceReferenceDate
                let minInterval = Self.passivePreviewMinIntervalSec(
                    hasNativeBEVSubscriber: hasNativeBEVSub,
                    isHumanTakingOver: gate.humanTakeoverActive,
                    nowTs: now,
                    lastWebV3AccessTs: gate.lastWebV3AccessTs
                )
                if minInterval > 0.0 && (now - gate.lastPassiveDispatchTs) < minInterval {
                    return false
                }
            }
            gate.inFlight = true
            return true
        }
        guard shouldStart else { return }
        queueRef.async {
            while true {
                let keepGoing = autoreleasepool { () -> Bool in
                    let hasNativeBEVSubLoop = wmRef.previewRelay.hasLivePreviewSubscriber
                    let job: (pb: CVPixelBuffer, seq: UInt64, passive: Bool, projDir: String, explicitQTE: String, mapSearchRunning: Bool, payNSpraySellMenu: Bool, isKeyClonerDoorMenu: Bool, isLockedDoorPrompt: Bool, isHoodOrTrunkPrompt: Bool, isPassengerSeatPrompt: Bool, isOnFootNpcPrompt: Bool, isWaterSwimPrompt: Bool, isPauseOrMapMenuPrompt: Bool)? = gate.lock.withLock {
                        guard gate.autoRunActive, let pb = gate.latestPB, gate.latestSeq != gate.lastDispatchedSeq else {
                            gate.inFlight = false
                            return nil
                        }
                        if gate.passivePreviewOnly && !gate.recordingActive {
                            let now = Date().timeIntervalSinceReferenceDate
                            let minInterval = Self.passivePreviewMinIntervalSec(
                                hasNativeBEVSubscriber: hasNativeBEVSubLoop,
                                isHumanTakingOver: gate.humanTakeoverActive,
                                nowTs: now,
                                lastWebV3AccessTs: gate.lastWebV3AccessTs
                            )
                            if minInterval > 0.0 && (now - gate.lastPassiveDispatchTs) < minInterval {
                                gate.inFlight = false
                                return nil
                            }
                            gate.lastPassiveDispatchTs = now
                        }
                        let seq = gate.latestSeq
                        gate.lastDispatchedSeq = seq
                        return (
                            pb, seq, gate.passivePreviewOnly, gate.projDir, gate.explicitQTE,
                            gate.mapSearchRunning, gate.payNSpraySellMenu,
                            gate.isKeyClonerDoorMenu, gate.isLockedDoorPrompt,
                            gate.isHoodOrTrunkPrompt, gate.isPassengerSeatPrompt,
                            gate.isOnFootNpcPrompt, gate.isWaterSwimPrompt,
                            gate.isPauseOrMapMenuPrompt
                        )
                    }
                    guard let job else { return false }

                    let nowTs = Date().timeIntervalSinceReferenceDate
                    let prevOut = wmRef.latestOutput
                    let prevNonGameplay = prevOut.s1.state == .menu
                        || prevOut.s1.state == .map
                        || prevOut.s1.state == .loading
                        || prevOut.s1.state == .cutscene
                    let minimapVisible = prevOut.valid ? !prevNonGameplay : true
                    let gpsDetected = prevOut.valid && prevOut.s1.hasGpsAux
                    let navHint: Double? = gpsDetected ? prevOut.s1.navSteerAux : nil
                    let detectedQTE: String = {
                        if job.explicitQTE != "none" && !job.explicitQTE.isEmpty {
                            if job.explicitQTE == "key_cloner" && job.isKeyClonerDoorMenu { return "" }
                            return job.explicitQTE
                        }
                        return ""
                    }()
                    let hasMarkedSpray = wmRef.isSprayShopMarked(nowTs: nowTs)
                    let ruleHints = V3RuleHints(
                        redGlowRatio: 0.0,
                        activeQTEType: detectedQTE,
                        minimapVisible: minimapVisible,
                        cvIsPausedMenu: false,
                        gpsDetected: gpsDetected,
                        navSteer: navHint,
                        hasMarkedSprayShop: hasMarkedSpray,
                        isMapSearchRunning: job.mapSearchRunning,
                        isPayNSpraySellMenu: job.payNSpraySellMenu,
                        isKeyClonerDoorMenu: job.isKeyClonerDoorMenu,
                        isLockedDoorPrompt: job.isLockedDoorPrompt,
                        isHoodOrTrunkPrompt: job.isHoodOrTrunkPrompt,
                        isPassengerSeatPrompt: job.isPassengerSeatPrompt,
                        isOnFootNpcPrompt: job.isOnFootNpcPrompt,
                        isWaterSwimPrompt: job.isWaterSwimPrompt,
                        isPauseOrMapMenuPrompt: job.isPauseOrMapMenuPrompt
                    )

                    let stepT0 = CFAbsoluteTimeGetCurrent()
                    let audioNow = audioRef.currentSnapshot(nowTs: nowTs)
                    let stepOut = wmRef.step(
                        pixelBuffer: job.pb,
                        nowTs: nowTs,
                        navHint: navHint,
                        humanTakeover: job.passive,
                        projectDir: job.projDir,
                        ruleHints: ruleHints,
                        frameId: job.seq,
                        audioSnapshot: audioNow
                    )
                    let stepWallMs = (CFAbsoluteTimeGetCurrent() - stepT0) * 1000.0
                    if stepOut.valid {
                        clipTelemRef.updateFromV3Step(stepOut)
                        let visMs = max(0.4, stepOut.s1.visionMs)
                        let wmMs = max(0.3, stepOut.s0.wmMs)
                        let prepGpuMs = max(0.0, stepOut.s1.preprocessGpuMs)
                        let laneGpuMs = max(0.0, stepOut.s1.lane.gpuMs)
                        let cpuPostMs = max(0.1, min(25.0, stepWallMs - (visMs + wmMs + prepGpuMs + laneGpuMs)))
                        profRef.record(lane: "ANE", task: "V3 Vision", durationMs: visMs)
                        profRef.record(lane: "ANE", task: "V3 WorldModel", durationMs: wmMs)
                        if prepGpuMs > 0.01 {
                            profRef.record(lane: "GPU", task: "V3 Metal 視覺前處理", durationMs: prepGpuMs)
                        }
                        if laneGpuMs > 0.01 {
                            profRef.record(lane: "GPU", task: "V3 Metal 車道感測", durationMs: laneGpuMs)
                        }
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
                    }
                    return true
                }
                if !keepGoing { break }
            }
        }
    }

    // MARK: - 60 Hz Direct DualSense Packet Loop (V3 + Minimal Core v0.1 + Web Control + Pure Training)

    private func setDecisionSource(_ next: String) {
        if currentDecisionSource != next {
            currentDecisionSource = next
        }
    }

    private func setV3StatusText(_ next: String) {
        if v3StatusText != next {
            v3StatusText = next
        }
    }

    public func stopBackgroundControlLoop() {
        controlLoopTask?.cancel()
        controlLoopTask = nil
    }

    private func start60HzControllerLoop() {
        controlLoopTask?.cancel()
        controlLoopTask = Task { [weak self] in
            while !Task.isCancelled {
                let tickStart = ContinuousClock.now
                self?.syncControllerPacket60Hz()
                let elapsed = ContinuousClock.now - tickStart
                let remain = Duration.nanoseconds(16_666_667) - elapsed
                if remain > .milliseconds(1) {
                    try? await Task.sleep(for: remain)
                } else {
                    await Task.yield()
                }
            }
        }
    }

    private func syncControllerPacket60Hz() {
        let now = Date()
        let nowTs = now.timeIntervalSinceReferenceDate
        if isConnected && streamFPS > 0 {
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

        for k in currentKeys {
            switch k {
            case "l2": l2 = 255
            case "r2": r2 = 255
            case "focus":
                buttons |= UInt32(CB_BTN_L3) | UInt32(CB_BTN_R3)
                currentKeys.insert("l3")
                currentKeys.insert("r3")
            default:
                buttons |= Self.buttonMask(for: k)
            }
        }
        if nowTs < autoRecenterR3Until {
            buttons |= UInt32(CB_BTN_R3)
            currentKeys.insert("r3")
        }
        if let manualL = manualLeftStick {
            lx = Int16((manualL.x * 32000).rounded())
            ly = Int16((manualL.y * 32000).rounded())
        }
        if let manualR = manualRightStick {
            rx = Int16((manualR.x * 32000).rounded())
            ry = Int16((manualR.y * 32000).rounded())
        }

        // Public Web Controller API queue (`/api/control`)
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
                if b == "l2" { if l2 == 0 { l2 = 255 } }
                else if b == "r2" { if r2 == 0 { r2 = 255 } }
                else { buttons |= Self.buttonMask(for: b) }
            }
            let rem = max(0, curWeb.endsAt - nowTs)
            setDecisionSource(String(format: "🕹️ Web Control API (%.2fs)", rem))
        }
        let hasManualRemoteInputNow = hasWebControlStepNow || (nowTs < manualButtonActiveUntil) || !activeKeyExpirations.isEmpty || manualLeftStick != nil || manualRightStick != nil

        // Poll P0 Physical DualSense Controller (always highest priority)
        let pad = physicalGamepad.poll()
        if physicalControllerConnected != pad.connected || physicalControllerName != pad.controllerName {
            physicalControllerConnected = pad.connected
            physicalControllerName = pad.controllerName
        }
        if pad.shareJustPressed {
            if isPureTrainingMode {
                if isRecordingEpisode { stopTrainingRecording() }
                else { startTrainingRecording(autoTriggered: false) }
            } else {
                toggleV3RolloutRecording()
            }
        }

        // Pure Training Recording Mode: 0% background AI / ANE / VLM
        if isPureTrainingMode {
            v3FrameGate.lock.withLock { v3FrameGate.autoRunActive = false }
            decoder.setAIExtractionEnabled(isRecordingEpisode || liveClipRecorder.isRecording)
            if pad.connected && pad.isActive {
                lastHumanActiveTime = nowTs
                if !isHumanTakingOver { isHumanTakingOver = true }
                if !webControlQueue.isEmpty { webControlQueue.removeAll() }
                buttons = pad.buttons; l2 = pad.l2State; r2 = pad.r2State
                lx = pad.leftX; ly = pad.leftY; rx = pad.rightX; ry = pad.rightY
                currentKeys = pad.activeKeyNames
                if autoRecordOnTakeover && !isRecordingEpisode && pendingRecording == nil && isConnected {
                    startTrainingRecording(autoTriggered: true)
                }
            } else if isHumanTakingOver && (nowTs - lastHumanActiveTime > 0.65) {
                isHumanTakingOver = false
            }

            if isRecordingEpisode, let pb = decoder.latestPixelBuffer() {
                datasetRecorder.appendIfDue(
                    pixelBuffer: pb, buttons: buttons, l2: l2, r2: r2,
                    lx: lx, ly: ly, rx: rx, ry: ry,
                    humanTakeover: isHumanTakingOver, scene: "training", speedProxy: 0.0,
                    humanKeys: Array(currentKeys).sorted(), aiPredicted: nil, shadowDiff: nil,
                    jevRoute: "pure_training", jevActivity: "manual"
                )
                let cnt = datasetRecorder.currentFrameCount
                if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                    recordingFrameCount = cnt
                    recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
                }
            }
            liveClipTelemetryCache.update(
                self.buildLiveClipTelemetry(
                    v3Out: nil,
                    fsmActive: false,
                    fsmDryRun: false,
                    fsmStepResult: nil,
                    lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2,
                    appliedKeys: currentKeys
                )
            )
            // BEV V3.6b.1: Single source of truth — unconditionally feed every 60 Hz dispatched PS5 packet
            // (MinimalFSM, `/api/control`, P0 DualSense, manual UI, VLM override, pure neural, or neutral idle/hold)
            // into `worldModelV3.lastExecAct16` via dedicated uncontended `execActLock` (`~0 µs`).
            worldModelV3.recordExecutedAction(
                lx: lx, ly: ly, rx: rx, ry: ry,
                r2: r2, l2: l2, buttons: buttons, nowTs: nowTs
            )
            dispatchControllerPacket(buttons: buttons, l2: l2, r2: r2, lx: lx, ly: ly, rx: rx, ry: ry, currentKeys: &currentKeys, nowTs: nowTs)
            return
        }

        // V3 World Model + Minimal Core v0.1 Mode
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
        var fsmActiveThisTick: Bool = minimalFSM.isActive
        var fsmDryRunThisTick: Bool = minimalFSM.isDryRun
        var fsmStepResultThisTick: MinimalStepResult? = nil

        if pad.connected && pad.isActive {
            lastHumanActiveTime = nowTs
            if !webControlQueue.isEmpty { webControlQueue.removeAll() }
            if !isHumanTakingOver { isHumanTakingOver = true }
            if v3PausePlanTask != nil {
                v3PausePlanTask?.cancel(); v3PausePlanTask = nil; v3PausePlanPhase = .idle
            }
            if mapSearchState.isRunning {
                mapSearchTask?.cancel(); mapSearchTask = nil
                mapSearchState.isRunning = false
                mapSearchState.phaseZh = "🎮 手把接管已停用 VLM"
            }
            v3VLMOverrideUntilTs = 0
            v3VLMOverrideButtonMask = 0
            if localMetaVLMStatus != "🎮 手把介入中（VLM 已停用 · ANE Vision+WM 持續運行）" {
                localMetaVLMStatus = "🎮 手把介入中（VLM 已停用 · ANE Vision+WM 持續運行）"
            }
            buttons = pad.buttons; l2 = pad.l2State; r2 = pad.r2State
            lx = pad.leftX; ly = pad.leftY; rx = pad.rightX; ry = pad.rightY
            currentKeys = pad.activeKeyNames
            setDecisionSource("🎮 P0 實體手把接管（\(pad.controllerName)）")
            computeProfiler.tickBlock("br_human")

            latestV3Out = worldModelV3.latestOutput
            worldModelV3.recordExecutedAction(
                lx: lx, ly: ly, rx: rx, ry: ry,
                r2: r2, l2: l2, buttons: buttons, nowTs: nowTs
            )
            if isPerceptionRunning || isAIRunning || worldModelV3.isRecordingRollout {
                decoder.setAIExtractionEnabled(true)
                kickV3PassivePreview(pbNow: pbNow, projDir: projDir, humanTakeover: true)
            } else {
                v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = false
                    v3FrameGate.latestPB = nil
                }
            }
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
                worldModelV3.setMinimalFSMFullSFTakeoverActive(false)
                if v3PausePlanTask != nil {
                    v3PausePlanTask?.cancel(); v3PausePlanTask = nil; v3PausePlanPhase = .idle
                }
                v3VLMOverrideUntilTs = 0
                v3VLMOverrideButtonMask = 0
                latestV3Out = worldModelV3.latestOutput
                worldModelV3.recordExecutedAction(
                    lx: lx, ly: ly, rx: rx, ry: ry,
                    r2: r2, l2: l2, buttons: buttons, nowTs: nowTs
                )
                if isPerceptionRunning || isAIRunning || worldModelV3.isRecordingRollout {
                    decoder.setAIExtractionEnabled(true)
                    kickV3PassivePreview(pbNow: pbNow, projDir: projDir, humanTakeover: true)
                } else {
                    v3FrameGate.lock.withLock {
                        v3FrameGate.autoRunActive = false
                        v3FrameGate.latestPB = nil
                    }
                }
            } else if isAIRunning || (isPerceptionRunning && isConnected) {
                let inPauseToPlanHandshake = (
                    v3PausePlanPhase == .pausingGame
                    || v3PausePlanPhase == .planningWithS2
                    || v3PausePlanPhase == .resumingGame
                    || v3PausePlanPhase == .aligningStep
                )
                let passivePreviewOnly = (!isAIRunning) || inPauseToPlanHandshake
                decoder.setAIExtractionEnabled(true)

                let cachedOut = worldModelV3.latestOutput
                latestV3Out = cachedOut
                let allowLegacyRuleBasedOutput = !autoStartMinimalFSM || legacyRuleBasedEnabled
                let fullSFActiveNow = (isLiveControl || isSingleSkillRunActive) && !passivePreviewOnly && minimalFSM.isActiveFullSFTakeover
                worldModelV3.setMinimalFSMFullSFTakeoverActive(fullSFActiveNow)

                if (isLiveControl || isSingleSkillRunActive) && !passivePreviewOnly && minimalFSM.isActive {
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
                    let resolvedModelVersion = !cachedOut.modelVersion.isEmpty ? cachedOut.modelVersion : worldModelV3.modelVersionTag
                    let qteClsInt: Int = {
                        switch cachedOut.s1.qte {
                        case .none: return 0
                        case .doorPrompt: return 1
                        case .lockpickHotwire: return 2
                        case .menuConfirm: return 3
                        }
                    }()
                    let nearestVehArr: [Double] = {
                        if let v = cachedOut.s1.nearestVehicle {
                            return [v.cx, v.cy, v.w, v.h, v.confidence]
                        }
                        return []
                    }()
                    let liveVitalityNow = worldModelV3.latestLiveVitality
                    // Stage-5.6 Event-Gated ROI-only CPU OCR (0% idle CPU during open cruising; 3.0s TTL cache into ctx.obs.v3LiveOCRSample)
                    if cachedOut.s1.route.destInMinimap {
                        v3LastDestInMinimapAtTs = nowTs
                    }
                    let activeStackForOCR = minimalFSM.activeCallStack
                    let nearDestOCRWindow = (v3LastDestInMinimapAtTs > 0) && ((nowTs - v3LastDestInMinimapAtTs) <= 45.0)
                    let ocrDecision = Self.evaluateEventGatedROIOCRTrigger(
                        isAIRunning: isAIRunning,
                        eventROIOcrEnabled: eventROIOcrEnabled,
                        continuousOCREnabled: v3ContinuousOCREnabled,
                        s1State: cachedOut.s1.state,
                        activeCallStack: activeStackForOCR,
                        nearDestOCRWindow: nearDestOCRWindow,
                        flowMagMean: cachedOut.flowMagMean,
                        egoSpeed: cachedOut.egoSpeed,
                        motionEma: cachedOut.s1.motionEma
                    )
                    if ocrDecision.shouldRun && !v3EventOCRInFlight && (nowTs - v3EventOCRLastStartTs) >= ocrDecision.minIntervalSec, let pbForOCR = pbNow {
                        v3EventOCRInFlight = true
                        v3EventOCRLastStartTs = nowTs
                        // Stage-5.6.1 / 5.6.4b / 5.6.6 / #1373 / BEV V3.8g (#2565/#2575):
                        // - When `steal_car` / `qte_lockpick` / `inCombat` is active, include center door-prompt & combat grapple ROI
                        //   (`△ 複製鑰匙` / `鑰匙複製器` / `□ 破窗` / `勾門鎖` / `連按 □ 掙脫`) on GPU/ANE (`usesCPUOnly = false`)!
                        let scanMapCardNow = ocrDecision.includeMapCard
                        let scanShopPayoutNow = ocrDecision.includeShopAndPayout
                        let scanBottomRightOnlyNow = ocrDecision.bottomRightOnly
                        let scanStealDoorNow = ocrDecision.includeStealDoorPrompt
                        let scanCombatGrappleNow = ocrDecision.includeCombatGrappleToast
                        Task { @MainActor [weak self] in
                            let t0 = CFAbsoluteTimeGetCurrent()
                            let lines = await Task.detached(priority: .utility) {
                                Self.runV3EventGatedROIOCR(
                                    pixelBuffer: pbForOCR,
                                    includeMapCard: scanMapCardNow,
                                    includeShopAndPayout: scanShopPayoutNow,
                                    bottomRightOnly: scanBottomRightOnlyNow,
                                    includeStealDoorPrompt: scanStealDoorNow,
                                    includeCombatGrappleToast: scanCombatGrappleNow
                                )
                            }.value
                            let ocrMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                            guard let self else { return }
                            self.v3EventOCRInFlight = false
                            let doneTs = Date().timeIntervalSinceReferenceDate
                            if !lines.isEmpty {
                                self.v3EventOCRCachedLines = lines
                                self.v3EventOCRCacheExpiresAtTs = doneTs + 3.0
                                if !self.v3ContinuousOCREnabled {
                                    self.v3LiveOCRLines = lines
                                    self.v3LiveOCRQTEType = Self.classifyV3OCRQTEType(from: lines)
                                }
                            } else if doneTs >= self.v3EventOCRCacheExpiresAtTs {
                                self.v3EventOCRCachedLines = []
                                if !self.v3ContinuousOCREnabled {
                                    self.v3LiveOCRLines = []
                                    self.v3LiveOCRQTEType = "none"
                                }
                            }
                            self.computeProfiler.record(lane: "GPU", task: "V3 EventROI OCR", durationMs: max(0.5, ocrMs))
                        }
                    } else if !v3ContinuousOCREnabled && !v3EventOCRCachedLines.isEmpty && nowTs > v3EventOCRCacheExpiresAtTs {
                        v3EventOCRCachedLines = []
                        v3LiveOCRLines = []
                        v3LiveOCRQTEType = "none"
                    }
                    let ocrSampleForObs: [String] = v3ContinuousOCREnabled
                        ? Array(v3LiveOCRLines.prefix(20))
                        : (nowTs <= v3EventOCRCacheExpiresAtTs ? Array(v3EventOCRCachedLines.prefix(20)) : [])
                    let activeQTETypeForObs: String = {
                        let raw = v3ContinuousOCREnabled
                            ? v3LiveOCRQTEType
                            : (nowTs <= v3EventOCRCacheExpiresAtTs ? v3LiveOCRQTEType : "none")
                        if raw.isEmpty || raw == "none" { return "" }
                        if raw == "key_cloner" && V3OCRPromptClassifier.isKeyClonerDoorMenu(ocrLines: ocrSampleForObs) {
                            return ""
                        }
                        return raw
                    }()
                    let obs = MinimalObs(
                        s1: cachedOut.s1.state.rawValue,
                        motion: cachedOut.s1.motionEma,
                        zDelta: Double(cachedOut.v3.zDelta),
                        dt: dtNow,
                        engineRunning: worldModelV3.isVehicleEngineConfirmedRunning,
                        upperHoodLCR: [
                            cachedOut.s1.upperHoodClearanceLeft,
                            cachedOut.s1.upperHoodClearanceCenter,
                            cachedOut.s1.upperHoodClearanceRight
                        ],
                        rawFrameDiff: cachedOut.s1.rawFrameDiff,
                        minimapDiff: cachedOut.s1.minimapDiff,
                        actConf: cachedOut.s0.actConf,
                        rawActConf: cachedOut.s0.rawActConf,
                        oodConf: cachedOut.s0.oodConf,
                        rawNeuralRiskProb: cachedOut.s0.rawNeuralRiskProb,
                        egoSpeed: cachedOut.egoSpeed,
                        closingRateC: cachedOut.closingRateC,
                        depthCue6: cachedOut.depthCue6,
                        flowMagMean: cachedOut.flowMagMean,
                        flowYawRate: cachedOut.flowYawRate,
                        flowFoeX: cachedOut.flowFoeX,
                        flowDiv: cachedOut.flowDiv,
                        neuralFlowYawRate: cachedOut.neuralFlowYawRate,
                        wmSurprise: cachedOut.wmSurprise,
                        zSurprise: Double(cachedOut.v3.zSurprise),
                        highSurpriseOOD: cachedOut.v3.highSurpriseOOD,
                        stageDoneProb: cachedOut.stageDoneProb,
                        actChunk: cachedOut.actChunk,
                        skillProbs: cachedOut.skillProbs,
                        skillRouterTop: cachedOut.topSkillName,
                        skillRouterTopProb: cachedOut.topSkillProb,
                        modelVersion: resolvedModelVersion,
                        caps: worldModelV3.capabilities,
                        qteCls: qteClsInt,
                        activeQTEType: activeQTETypeForObs,
                        corridorDepth9: cachedOut.s1.corridorDepth9,
                        lowerWingDepthLR: cachedOut.s1.lowerWingDepthLR,
                        corridorRoad9: cachedOut.s1.corridorRoad9,
                        poleProx9: cachedOut.s1.poleProx9,
                        pillarCenterProx: cachedOut.s1.pillarCenterProx,
                        roadCenterX: cachedOut.s1.roadCenterX,
                        roadFrac: cachedOut.s1.roadFrac,
                        waterFrac: cachedOut.s1.waterFrac,
                        gpsDetected: cachedOut.s1.hasGpsAux || cachedOut.s1.minimapGpsConf >= 0.35,
                        navSteerAux: cachedOut.s1.navSteerAux,
                        minimapNavSteer: cachedOut.s1.minimapNavSteer,
                        minimapNearSteer: cachedOut.s1.minimapNav.minimapNearSteer,
                        minimapFarSteer: cachedOut.s1.minimapNav.minimapFarSteer,
                        minimapTurnAhead: cachedOut.s1.minimapNav.minimapTurnAhead,
                        minimapGpsConf: cachedOut.s1.minimapGpsConf,
                        gpsBehindVehicle: cachedOut.s1.minimapNav.gpsBehindVehicle,
                        gpsUturnNeeded: cachedOut.s1.minimapNav.gpsUturnNeeded,
                        nearestVeh: nearestVehArr,
                        vehFrac: cachedOut.s1.vehFrac,
                        lowerCenterVehFrac: cachedOut.s1.lowerCenterVehFrac,
                        liveScore: liveVitalityNow.liveScore,
                        liveScoreSlope10s: liveVitalityNow.liveScoreSlope10s,
                        scoreDropAlert: liveVitalityNow.scoreDropAlert,
                        survivalRecommended: liveVitalityNow.survivalRecommended,
                        lane: cachedOut.s1.lane,
                        traffic: cachedOut.s1.traffic,
                        route: cachedOut.s1.route,
                        minimapGeo: cachedOut.s1.minimapGeo,
                        bev25cm: cachedOut.bev25cm,
                        dynamicTruth: cachedOut.dynamicTruth,
                        vehicleFrameDepth: cachedOut.s1.vehicleFrameDepth,
                        audio: audioEventAnalyzer.currentSnapshot(nowTs: nowTs),
                        gpuFeatures: (isAIRunning && continuousEventROIEnabled) ? gpuFeatureRegistry.evaluateAll(frame: pbNow, matcher: minimalFSM.matcher, nowTs: nowTs) : [:],
                        v3LiveOCRSample: ocrSampleForObs,
                        mlAct: mlAct,
                        rawFrame: pbNow
                    )
                    let dryRunNow = minimalFSM.isDryRun
                    fsmActiveThisTick = true
                    fsmDryRunThisTick = dryRunNow
                    if let fsmRes = minimalFSM.step(obs: obs) {
                        fsmStepResultThisTick = fsmRes
                        worldModelV3.setFSMBevTarget(fsmRes.action.bevTarget, nowTs: nowTs)
                        worldModelV3.setFSMBevPath(fsmRes.action.bevPath, nowTs: nowTs)
                        let stackStr = fsmRes.callStack.isEmpty
                            ? minimalFSM.currentEntrySkill
                            : fsmRes.callStack.joined(separator: " ➔ ")
                        let guardNote = Self.formatMinimalFSMGuardBadge(fsmRes.guardFlags)
                        if !dryRunNow {
                            if fsmRes.emergencyStop {
                                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                                minimalFSMLastTickTs = 0
                                minimalFSMAutoRestartPendingAtTs = 0
                                let reason = fsmRes.stopReason ?? "guard"
                                setDecisionSource("🛑 MinimalFSM 急停：\(reason)")
                                setV3StatusText("🛑 GF 急停：\(reason)")
                                appendTimeline(source: "🛑 MinimalFSM", detail: "觸發靜態守護急停：\(reason)")
                                if isSingleSkillRunActive, let rid = singleSkillRunId {
                                    Task { @MainActor [weak self] in
                                        await self?.finishSingleFSMSkillRun(expectedRunId: rid, reason: "emergency_stop")
                                    }
                                }
                            } else if fsmRes.taskDone {
                                lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                                minimalFSMLastTickTs = 0
                                if isSingleSkillRunActive, let rid = singleSkillRunId {
                                    minimalFSMAutoRestartPendingAtTs = 0
                                    setDecisionSource("✅ Single-SF 完成 [\(minimalFSM.currentEntrySkill)]")
                                    setV3StatusText("✅ Single-SF 完成 [\(minimalFSM.currentEntrySkill)]")
                                    Task { @MainActor [weak self] in
                                        await self?.finishSingleFSMSkillRun(expectedRunId: rid, reason: "task_done")
                                    }
                                } else if isAIRunning && autoStartMinimalFSM && !liveClipRecorder.currentStepMode {
                                    minimalFSMAutoRestartCount += 1
                                    minimalFSMAutoRestartPendingAtTs = nowTs + 0.35
                                    if (fsmRes.guardFlags["fsmWatchdogTriggered"] as? Bool) == true {
                                        let wdReason = (fsmRes.guardFlags["fsmWatchdogReason"] as? String) ?? (fsmRes.stopReason ?? "FSM_WATCHDOG")
                                        setDecisionSource("🛡️ FSM Watchdog 保護回中，0.35s 後自動重啟")
                                        setV3StatusText("🛡️ FSM Watchdog：\(wdReason)")
                                        appendTimeline(
                                            source: "🛡️ FSM Watchdog",
                                            detail: "觸發防卡死保護（\(wdReason)），已回中安全搖桿並排程 0.35s 後重啟 [\(minimalFSM.currentEntrySkill)]"
                                        )
                                    } else {
                                        setDecisionSource("🔄 MinimalFSM 週期完成，0.35s 後自動重啟 [\(minimalFSM.currentEntrySkill)]")
                                        setV3StatusText("🔄 SF 週期重啟排程 [\(minimalFSM.currentEntrySkill)] #\(minimalFSMAutoRestartCount)")
                                        appendTimeline(
                                            source: "🔄 MinimalFSM 自動重啟排程",
                                            detail: "動態腳本完成 [\(minimalFSM.currentEntrySkill)]（第 \(minimalFSMAutoRestartCount) 次週期），冷卻 0.35s 後自動重啟，避免退回舊版 Swift ruleEngine"
                                        )
                                    }
                                } else {
                                    minimalFSMAutoRestartPendingAtTs = 0
                                    setDecisionSource("✅ MinimalFSM 完成 [\(minimalFSM.currentEntrySkill)]")
                                    setV3StatusText("✅ SF 完成 [\(minimalFSM.currentEntrySkill)]")
                                    appendTimeline(source: "✅ MinimalFSM", detail: "動態腳本完成：\(minimalFSM.currentEntrySkill)")
                                }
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
                                    mask |= Self.buttonMask(for: bName)
                                }
                                buttons = mask
                                currentKeys = Set(act.buttons)
                                setDecisionSource("⚡ MinimalFSM [\(stackStr)] • \(act.tag)\(guardNote)")
                            }
                            worldModelV3.recordExecutedAction(
                                lx: lx, ly: ly, rx: rx, ry: ry,
                                r2: r2, l2: l2, buttons: buttons, nowTs: nowTs
                            )
                        } else if allowLegacyRuleBasedOutput && cachedOut.valid {
                            lx = cachedOut.lx; ly = cachedOut.ly; rx = cachedOut.rx; ry = cachedOut.ry
                            r2 = cachedOut.r2; l2 = cachedOut.l2; buttons = cachedOut.buttons; currentKeys = Set(cachedOut.activeKeys)
                            setDecisionSource("👁️ MinimalFSM DryRun [\(stackStr)] • \(fsmRes.action.tag)\(guardNote)")
                        } else {
                            lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                            setDecisionSource("👁️ MinimalFSM DryRun [\(stackStr)] • \(fsmRes.action.tag)\(guardNote)")
                        }
                    }
                } else if isLiveControl && !passivePreviewOnly && minimalFSMAutoRestartPendingAtTs > 0 {
                    minimalFSMLastTickTs = 0
                    lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                    if !isAIRunning || !autoStartMinimalFSM || liveClipRecorder.currentStepMode {
                        minimalFSMAutoRestartPendingAtTs = 0
                    } else if nowTs >= minimalFSMAutoRestartPendingAtTs {
                        minimalFSMAutoRestartPendingAtTs = 0
                        let restartRes = minimalFSM.activateCurrentScript()
                        if restartRes.ok {
                            setDecisionSource("🔄 MinimalFSM 已自動重啟 [\(minimalFSM.currentEntrySkill)]")
                            appendTimeline(
                                source: "🔄 MinimalFSM 自動重啟",
                                detail: "entry=\(minimalFSM.currentEntrySkill) • cycle=#\(minimalFSMAutoRestartCount) • stack=\(minimalFSM.activeCallStack.joined(separator: "→"))"
                            )
                        } else {
                            setDecisionSource("⚠️ MinimalFSM 重啟失敗：\(restartRes.error ?? "unknown")")
                            appendTimeline(
                                source: "⚠️ MinimalFSM 自動重啟失敗",
                                detail: "entry=\(minimalFSM.currentEntrySkill) • \(restartRes.error ?? "unknown")"
                            )
                        }
                    } else {
                        setDecisionSource("🔄 MinimalFSM 自動重啟冷卻中 [\(minimalFSM.currentEntrySkill)]")
                    }
                } else if isLiveControl && !passivePreviewOnly && !allowLegacyRuleBasedOutput {
                    // Legacy Swift rule-based fallback disabled while autoStartMinimalFSM == true && !legacyRuleBasedEnabled:
                    // hold neutral zero whenever MinimalFSM is paused/stopped instead of leaking legacy ruleEngine output.
                    minimalFSMLastTickTs = 0
                    lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0; buttons = 0; currentKeys = []
                    if currentDecisionSource.isEmpty || !currentDecisionSource.hasPrefix("🛑") {
                        setDecisionSource("⏸ MinimalFSM 待命（舊版 Rule-Based 已關閉）")
                    }
                } else if cachedOut.valid {
                    minimalFSMLastTickTs = 0
                    if isLiveControl && !passivePreviewOnly {
                        if nowTs < v3VLMOverrideUntilTs && v3VLMOverrideButtonMask != 0 {
                            lx = 0; ly = 0; rx = 0; ry = 0; r2 = 0; l2 = 0
                            buttons = v3VLMOverrideButtonMask
                            currentKeys = v3VLMOverrideKeyName.isEmpty ? [] : [v3VLMOverrideKeyName]
                        } else {
                            lx = cachedOut.lx; ly = cachedOut.ly; rx = cachedOut.rx; ry = cachedOut.ry
                            r2 = cachedOut.r2; l2 = cachedOut.l2; buttons = cachedOut.buttons; currentKeys = Set(cachedOut.activeKeys)
                        }
                    }
                }

                // Feed pure-CPU OCR classifications into V3 Frame Gate
                let ocrLinesNow = v3LiveOCRLines
                let ocrJoinedNow = ocrLinesNow.joined(separator: " ")
                let isKeyClonerMenuNow = V3OCRPromptClassifier.isKeyClonerDoorMenu(ocrLines: ocrLinesNow)
                let isLockedDoorNow = V3OCRPromptClassifier.hasLockedDoorPrompt(ocrLinesNow)
                let isHoodOrTrunkNow = V3OCRPromptClassifier.isHoodOrTrunkPrompt(ocrLinesNow)
                let isPassengerSeatNow = V3OCRPromptClassifier.isSeatedVehiclePrompt(ocrLinesNow)
                let isOnFootNpcPromptNow = V3OCRPromptClassifier.isOnFootNpcInteractionPrompt(ocrLinesNow)
                let isWaterSwimPromptNow = V3OCRPromptClassifier.isWaterSwimPrompt(ocrLinesNow)
                let isPauseOrMapMenuPromptNow = V3OCRPromptClassifier.isPauseOrMapMenuPrompt(ocrLinesNow)
                let qteSnap: String = {
                    if v3LiveOCRQTEType == "key_cloner" && isKeyClonerMenuNow { return "" }
                    return (v3LiveOCRQTEType != "none") ? v3LiveOCRQTEType : ""
                }()
                let mapSearchNow = mapSearchState.isRunning
                let payNSpraySellNow = V3OCRPromptClassifier.isPayNSpraySellMenu(ocrLinesNow)
                    || (ocrJoinedNow.contains("給點顏色") && (ocrJoinedNow.contains("修復") || ocrJoinedNow.contains("出售") || ocrJoinedNow.contains("噴漆")))
                if (ocrJoinedNow.contains("沒有興趣") || ocrJoinedNow.contains("不感興趣") || ocrJoinedNow.contains("無法出售"))
                    && worldModelV3.latestOutput.s2.presetKey == "steal_and_sell_car"
                    && worldModelV3.latestOutput.s1.state == .inVehicle {
                    worldModelV3.notifyUnsellableVehicle(nowTs: nowTs)
                    appendTimeline(source: "🚫 V3 Harness", detail: "OCR 偵測噴漆店拒收載具 → 自動下車換偷街車")
                }

                // Feed live 60 Hz telemetry + FSM context into the 1 Hz Live Expected-Score Sparkline tracker (<0.05 ms CPU, 0% GPU)
                if cachedOut.valid {
                    let vitActiveTag = fsmStepResultThisTick?.action.tag ?? cachedOut.fsmOverride
                    let vitStack = fsmStepResultThisTick?.callStack ?? minimalFSM.activeCallStack
                    let vitTagLow = vitActiveTag.lowercased()
                    let ocrLow = ocrJoinedNow.lowercased()
                    let isWastedOCR = ocrLow.contains("wasted") || ocrJoinedNow.contains("陣亡") || ocrJoinedNow.contains("重傷昏迷")
                    let isBustedOCR = ocrLow.contains("busted") || ocrJoinedNow.contains("被捕")
                    let triPressedNow = (buttons & UInt32(CB_BTN_TRIANGLE)) != 0 || currentKeys.contains("triangle")
                    let isTriLeakNow = !isHumanTakingOver
                        && isAIRunning
                        && cachedOut.s1.state == .inVehicle
                        && (cachedOut.s1.motionEma >= 0.8 || cachedOut.s0.egoSpeed >= 0.25)
                        && triPressedNow
                        && !vitTagLow.contains("exit")
                        && !vitTagLow.contains("bailout_allowed")
                    let isIntentionalHoldNow = mapSearchNow
                        || payNSpraySellNow
                        || inPauseToPlanHandshake
                        || (l2 >= 180 && r2 == 0 && (cachedOut.s0.rawNeuralRiskProb > 0.35 || cachedOut.safetyBrakeActive))
                    let hasQteStepNow = !qteSnap.isEmpty
                        || cachedOut.s1.qte != .none
                        || payNSpraySellNow
                        || isKeyClonerMenuNow
                        || isPassengerSeatNow
                    _ = worldModelV3.updateLiveVitalityFromSession(
                        nowSec: nowTs,
                        output: cachedOut,
                        activeTag: vitActiveTag,
                        activeCallStack: vitStack,
                        isTriLeak: isTriLeakNow,
                        isWasted: isWastedOCR,
                        isBustedOCR: isBustedOCR,
                        isIntentionalBrakeOrMenu: isIntentionalHoldNow,
                        hasActiveQTEOrMenuStep: hasQteStepNow
                    )
                }

                let needsReattach: Bool = v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = true
                    v3FrameGate.passivePreviewOnly = passivePreviewOnly
                    v3FrameGate.recordingActive = isRecordingEpisode || isV3RolloutRecording || liveClipRecorder.isRecording
                    v3FrameGate.humanTakeoverActive = isHumanTakingOver
                    v3FrameGate.projDir = projDir
                    v3FrameGate.explicitQTE = qteSnap
                    v3FrameGate.mapSearchRunning = mapSearchNow
                    v3FrameGate.payNSpraySellMenu = payNSpraySellNow
                    v3FrameGate.isKeyClonerDoorMenu = isKeyClonerMenuNow
                    v3FrameGate.isLockedDoorPrompt = isLockedDoorNow
                    v3FrameGate.isHoodOrTrunkPrompt = isHoodOrTrunkNow
                    v3FrameGate.isPassengerSeatPrompt = isPassengerSeatNow
                    v3FrameGate.isOnFootNpcPrompt = isOnFootNpcPromptNow
                    v3FrameGate.isWaterSwimPrompt = isWaterSwimPromptNow
                    v3FrameGate.isPauseOrMapMenuPrompt = isPauseOrMapMenuPromptNow
                    if let pb = pbNow {
                        if v3FrameGate.latestPB == nil || (v3FrameGate.latestPB! !== pb) {
                            let missed = (v3FrameGate.latestPB != nil)
                            v3FrameGate.latestPB = pb
                            v3FrameGate.latestSeq &+= 1
                            return missed
                        }
                    }
                    return false
                }
                if needsReattach { attachV3H264FrameHandler(force: true) }
                Self.kickV3EventInference(gate: v3FrameGate, wm: worldModelV3, profiler: computeProfiler, queue: v3InferQueue, clipTelemetry: liveClipTelemetryCache, audioAnalyzer: audioEventAnalyzer)
            } else if worldModelV3.isRecordingRollout, let pb = pbNow {
                v3FrameGate.lock.withLock { v3FrameGate.autoRunActive = false }
                latestV3Out = worldModelV3.recordHumanTakeoverFrame(
                    pixelBuffer: pb, nowTs: nowTs,
                    lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2,
                    buttons: buttons, activeKeys: Array(currentKeys).sorted(),
                    projectDir: projDir, frameId: curFrameId,
                    audioSnapshot: audioEventAnalyzer.currentSnapshot(nowTs: nowTs)
                )
            } else {
                v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = false
                    v3FrameGate.passivePreviewOnly = true
                    v3FrameGate.latestPB = nil
                }
                if !isRecordingEpisode && !isV3RolloutRecording && !liveClipRecorder.isRecording && !mapSearchState.isRunning {
                    decoder.setAIExtractionEnabled(false)
                }
            }
        }

        // Throttled 10 Hz headless runtime sync + 4 Hz SwiftUI window telemetry sync (0 Hz SwiftUI diff when headless!)
        if (nowTs - v3LastUISyncAt) >= 0.10 {
            v3LastUISyncAt = nowTs
            let shouldSyncNativeWindow = isNativeWindowVisible && ((nowTs - v3LastWindowUISyncAt) >= 0.25)
            if shouldSyncNativeWindow {
                v3LastWindowUISyncAt = nowTs
            }
            let fsmSnapForUI = (fsmStepResultThisTick == nil) ? minimalFSM.statusDictionary() : [:]
            let fsmStackNow: [String] = fsmStepResultThisTick?.callStack
                ?? ((fsmSnapForUI["activeCallStack"] as? [String]) ?? [])
            let fsmTagNow: String = fsmStepResultThisTick?.action.tag
                ?? ((fsmSnapForUI["lastTag"] as? String) ?? "")
            let fsmFlagsNow: [String: Any] = fsmStepResultThisTick?.guardFlags
                ?? ((fsmSnapForUI["guardFlags"] as? [String: Any]) ?? [:])
            let fsmStopNow: Bool = fsmStepResultThisTick?.emergencyStop
                ?? ((fsmSnapForUI["emergencyStop"] as? Bool) ?? false)
            let fsmStopReasonNow: String = fsmStepResultThisTick?.stopReason
                ?? ((fsmSnapForUI["stopReason"] as? String) ?? "")
            let stText: String = {
                if isAIRunning && fsmStopNow {
                    return "🛑 GF 急停：\(fsmStopReasonNow.isEmpty ? "guard" : fsmStopReasonNow)"
                }
                if isAIRunning && (fsmActiveThisTick || minimalFSM.isActive), (!fsmStackNow.isEmpty || !fsmTagNow.isEmpty) {
                    let stackLabel = fsmStackNow.isEmpty ? minimalFSM.currentEntrySkill : fsmStackNow.joined(separator: " ➔ ")
                    let tagLabel = fsmTagNow.isEmpty ? "fsm" : fsmTagNow
                    let guardBadge = Self.formatMinimalFSMGuardBadge(fsmFlagsNow)
                    return "⚡ SF: \(stackLabel) • \(tagLabel)\(guardBadge)"
                }
                return worldModelV3.statusSummary
            }()
            setV3StatusText(stText)

            if shouldSyncNativeWindow {
                syncWorldModelEnginePublishedState()
                let recNow = worldModelV3.isRecordingRollout
                if isV3RolloutRecording != recNow { isV3RolloutRecording = recNow }
                let recCnt = worldModelV3.recordedFrameCount
                if v3RecordedFrameCount != recCnt { v3RecordedFrameCount = recCnt }
                let latestVitalitySnap = worldModelV3.latestLiveVitality
                if v3LiveVitality.sampleCount != latestVitalitySnap.sampleCount
                    || v3LiveVitality.lastTickSec != latestVitalitySnap.lastTickSec {
                    v3LiveVitality = latestVitalitySnap
                }
                let goalNow = worldModelV3.currentGoalText
                if v3GoalText != goalNow { v3GoalText = goalNow }
                let rulesNow = worldModelV3.ruleEngine.statusEntries()
                if v3RuleEntries != rulesNow { v3RuleEntries = rulesNow }
                if v3DepthPreview == nil, let depthImg = worldModelV3.latestDepthPreview {
                    v3DepthPreview = depthImg
                }
                if v3SemSegPreview == nil, let semImg = worldModelV3.latestSemSegPreview {
                    v3SemSegPreview = semImg
                }
            }

            if let out = latestV3Out, out.valid {
                if shouldSyncNativeWindow {
                    let fsmHFSMNow: V3HFSMState? = (isAIRunning && (fsmActiveThisTick || minimalFSM.isActive))
                        ? (fsmStepResultThisTick?.action.hfsm ?? minimalFSM.latestHFSM)
                        : nil
                    if !isHumanTakingOver && !hasManualRemoteInputNow && isAIRunning && fsmActiveThisTick && !fsmDryRunThisTick {
                        let activeTag = fsmStopNow
                            ? "GF_STOP:\(fsmStopReasonNow.isEmpty ? "guard" : fsmStopReasonNow)"
                            : (fsmTagNow.isEmpty ? minimalFSM.currentEntrySkill : fsmTagNow)
                        let stackLabel = fsmStackNow.isEmpty ? minimalFSM.currentEntrySkill : fsmStackNow.joined(separator: " ➔ ")
                        let guardBadge = Self.formatMinimalFSMGuardBadge(fsmFlagsNow)
                        let isFullSFUI = minimalFSM.isFullSFTakeoverConfigured
                        let hfsmSuffix = fsmHFSMNow.map { " [\($0.displayBadgeText)]" } ?? ""
                        let syncedExplain = isFullSFUI
                            ? "🤖 100% SF 接管 (V3.3 僅感知) | SF[\(stackLabel)]\(hfsmSuffix) \(activeTag)\(guardBadge) | Shadow \(out.explanationZh)"
                            : "SF[\(stackLabel)]\(hfsmSuffix) \(activeTag)\(guardBadge) | \(out.explanationZh)"
                        v3Output = V3PipelineOutput(
                            valid: out.valid,
                            lx: lx, ly: ly, rx: rx, ry: ry,
                            r2: r2, l2: l2,
                            buttons: buttons,
                            activeKeys: Array(currentKeys).sorted(),
                            s2: out.s2,
                            s1: out.s1,
                            s0: out.s0,
                            fsmOverride: activeTag,
                            safetyBrakeActive: (l2 >= 180 && r2 == 0),
                            lowConfCaution: isFullSFUI ? false : out.lowConfCaution,
                            fullSFTakeoverActive: isFullSFUI,
                            needsVLMMenuAssist: out.needsVLMMenuAssist,
                            humanTakeover: out.humanTakeover,
                            totalAneMs: out.totalAneMs,
                            rewardProxy: out.rewardProxy,
                            explanationZh: syncedExplain,
                            timestampSec: out.timestampSec,
                            v3: out.v3,
                            ruleAudit: V3RuleAuditSnapshot(
                                firedRules: fsmStackNow,
                                shadowRules: [],
                                actionSource: "sf:\(activeTag)"
                            ),
                            modelVersion: out.modelVersion,
                            bev25cm: out.bev25cm,
                            dynamicTruth: out.dynamicTruth,
                            hfsmPhase: fsmHFSMNow?.phase,
                            hfsmCode: fsmHFSMNow?.code,
                            hfsmLabel: fsmHFSMNow?.label,
                            hfsmRetreatTo: fsmHFSMNow?.retreatTo,
                            hfsmAdvanceTo: fsmHFSMNow?.advanceTo,
                            hfsmTransition: fsmHFSMNow?.transition,
                            hfsmReason: fsmHFSMNow?.reason,
                            hfsmCallStack: fsmHFSMNow?.callStack ?? [],
                            hfsmReturnTo: fsmHFSMNow?.returnTo,
                            hfsmDepth: fsmHFSMNow?.depth ?? 0,
                            hfsmTriedPlaybooks: fsmHFSMNow?.triedPlaybooks ?? [],
                            hfsmLoopAlert: fsmHFSMNow?.loopAlert
                        )
                    } else if let fsmHFSMNow {
                        v3Output = V3PipelineOutput(
                            valid: out.valid,
                            lx: out.lx, ly: out.ly, rx: out.rx, ry: out.ry,
                            r2: out.r2, l2: out.l2,
                            buttons: out.buttons,
                            activeKeys: out.activeKeys,
                            s2: out.s2,
                            s1: out.s1,
                            s0: out.s0,
                            fsmOverride: out.fsmOverride,
                            safetyBrakeActive: out.safetyBrakeActive,
                            lowConfCaution: out.lowConfCaution,
                            fullSFTakeoverActive: out.fullSFTakeoverActive,
                            needsVLMMenuAssist: out.needsVLMMenuAssist,
                            humanTakeover: out.humanTakeover,
                            totalAneMs: out.totalAneMs,
                            rewardProxy: out.rewardProxy,
                            explanationZh: out.explanationZh,
                            timestampSec: out.timestampSec,
                            v3: out.v3,
                            ruleAudit: out.ruleAudit,
                            modelVersion: out.modelVersion,
                            bev25cm: out.bev25cm,
                            dynamicTruth: out.dynamicTruth,
                            hfsmPhase: fsmHFSMNow.phase,
                            hfsmCode: fsmHFSMNow.code,
                            hfsmLabel: fsmHFSMNow.label,
                            hfsmRetreatTo: fsmHFSMNow.retreatTo,
                            hfsmAdvanceTo: fsmHFSMNow.advanceTo,
                            hfsmTransition: fsmHFSMNow.transition,
                            hfsmReason: fsmHFSMNow.reason,
                            hfsmCallStack: fsmHFSMNow.callStack,
                            hfsmReturnTo: fsmHFSMNow.returnTo,
                            hfsmDepth: fsmHFSMNow.depth,
                            hfsmTriedPlaybooks: fsmHFSMNow.triedPlaybooks,
                            hfsmLoopAlert: fsmHFSMNow.loopAlert
                        )
                    } else {
                        v3Output = out
                    }
                }
                if !isHumanTakingOver && !hasManualRemoteInputNow && isAIRunning {
                    let allowPureNeuralFallback = !autoStartMinimalFSM || legacyRuleBasedEnabled
                    if !fsmActiveThisTick && minimalFSMAutoRestartPendingAtTs <= 0 && allowPureNeuralFallback {
                        setDecisionSource(out.explanationZh)
                    }
                    let liveFPS = (worldModelV3.liveInferenceFPS * 10.0).rounded() / 10.0
                    if abs(aiActionFPS - liveFPS) >= 0.1 { aiActionFPS = liveFPS }

                    let inVehNow = (out.s1.state == .inVehicle)
                    if inVehNow && !v3PrevS1WasInVehicle && isLiveControl && (nowTs - v3LastAutoR3RecenterAt) >= 8.0 {
                        v3LastAutoR3RecenterAt = nowTs
                        triggerDoubleTapR3CameraRecenter(reason: "V3 上車自動雙按 R3 回正車尾鏡頭")
                    }
                    v3PrevS1WasInVehicle = inVehNow

                    let humanQuiet = !isHumanTakingOver && !hasManualRemoteInputNow && (nowTs - lastHumanActiveTime) >= 1.5
                    if worldModelV3.vlmAssistEnabled && humanQuiet && !mapSearchState.isRunning && worldModelV3.consumeMapMarkSprayShopRequest(nowTs: nowTs) {
                        appendTimeline(source: "🗺️ V3 Harness", detail: "已上車發動 → 自動啟動 VLM 地圖搜尋並標記最近「給點顏色噴漆店」")
                        startVLMMapSearch(query: "給點顏色噴漆店", autoCloseMap: true, resumeAIOnFinish: true)
                    }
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

        if isRecordingEpisode, let pb = pbNow {
            let recOut = latestV3Out ?? worldModelV3.latestOutput
            datasetRecorder.appendIfDue(
                pixelBuffer: pb, buttons: buttons, l2: l2, r2: r2,
                lx: lx, ly: ly, rx: rx, ry: ry,
                humanTakeover: isHumanTakingOver, scene: recOut.s1.state.rawValue,
                speedProxy: recOut.s1.motionEma, humanKeys: Array(currentKeys).sorted(),
                aiPredicted: nil, shadowDiff: nil,
                jevRoute: "v3_world_model", jevActivity: recOut.s2.activeNode.id
            )
            let cnt = datasetRecorder.currentFrameCount
            if cnt != recordingFrameCount && (cnt % 5 == 0 || cnt < 5) {
                recordingFrameCount = cnt
                recordingDurationSeconds = Double(cnt) / Double(datasetRecorder.targetFPS)
            }
        }

        liveClipTelemetryCache.update(
            self.buildLiveClipTelemetry(
                v3Out: latestV3Out ?? worldModelV3.latestOutput,
                fsmActive: fsmActiveThisTick,
                fsmDryRun: fsmDryRunThisTick,
                fsmStepResult: fsmStepResultThisTick,
                lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2,
                appliedKeys: currentKeys
            )
        )

        // Feed 30s Sliding Window Ring Buffer (~10 Hz telemetry + ~2 Hz CPU-only JPEG preview, 0% Metal GPU)
        let windowOut = latestV3Out ?? worldModelV3.latestOutput
        if isConnected || isAIRunning || windowOut.valid {
            let wallTs = Date().timeIntervalSince1970
            if (nowTs - slidingWindowLastTelemetryAt) >= 0.10 {
                slidingWindowLastTelemetryAt = nowTs
                let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
                let fsmStatus = minimalFSM.statusDictionary()
                let fsmLastTag: String = fsmStepResultThisTick?.action.tag ?? (fsmStatus["lastTag"] as? String ?? "")
                let fsmCallStack: [String] = fsmStepResultThisTick?.callStack ?? minimalFSM.activeCallStack
                let guardFlags: [String: Any] = fsmStepResultThisTick?.guardFlags ?? (fsmStatus["guardFlags"] as? [String: Any] ?? [:])
                let hfsmWindowNow: V3HFSMState? = fsmStepResultThisTick?.action.hfsm ?? (fsmActiveThisTick ? minimalFSM.latestHFSM : nil)
                var telemetrySample: [String: Any] = [
                    "ts": wallTs,
                    "s1State": windowOut.valid ? windowOut.s1.state.rawValue : "unknown",
                    "activeIntentNode": windowOut.s2.activeNode.id,
                    "motionEma": safeFinite(windowOut.s1.motionEma),
                    "rawFrameDiff": safeFinite(windowOut.s1.rawFrameDiff),
                    "egoSpeed": safeFinite(windowOut.egoSpeed),
                    "closingRateC": safeFinite(windowOut.closingRateC),
                    "rawNeuralRiskProb": safeFinite(windowOut.s0.rawNeuralRiskProb),
                    "stuckProb": safeFinite(windowOut.s0.stuckProb),
                    "gpsDetected": windowOut.s1.hasGpsAux,
                    "fsmActive": fsmActiveThisTick,
                    "fsmEntrySkill": minimalFSM.currentEntrySkill,
                    "fsmLastTag": fsmLastTag,
                    "fsmCallStack": fsmCallStack,
                    "guardFlags": guardFlags,
                    "actCont": [
                        "lx": Int(lx), "ly": Int(ly), "rx": Int(rx), "ry": Int(ry),
                        "r2": Int(r2), "l2": Int(l2), "buttons": Int(buttons),
                        "activeKeys": Array(currentKeys).sorted()
                    ],
                    "rawAct": [
                        "lx": (safeFinite(windowOut.s0.rawLx) * 1000).rounded() / 1000,
                        "ly": (safeFinite(windowOut.s0.rawLy) * 1000).rounded() / 1000,
                        "rx": (safeFinite(windowOut.s0.rawRx) * 1000).rounded() / 1000,
                        "ry": (safeFinite(windowOut.s0.rawRy) * 1000).rounded() / 1000,
                        "r2": (safeFinite(windowOut.s0.rawR2) * 1000).rounded() / 1000,
                        "l2": (safeFinite(windowOut.s0.rawL2) * 1000).rounded() / 1000
                    ],
                    "fsmOverride": windowOut.fsmOverride
                ]
                if let hfsmWindowNow {
                    telemetrySample["hfsm"] = hfsmWindowNow.toDictionary()
                    telemetrySample["hfsmPhase"] = hfsmWindowNow.phase
                    telemetrySample["hfsmCode"] = hfsmWindowNow.code
                    telemetrySample["hfsmLabel"] = hfsmWindowNow.label
                }
                slidingWindowBuffer.recordTelemetry(telemetrySample, timestamp: wallTs)
            }

            if (nowTs - slidingWindowLastFrameAt) >= 0.50, let pb = decoder.latestPixelBuffer() {
                let pbID = ObjectIdentifier(pb)
                if slidingWindowLastFrameID != pbID {
                    let frameGate = slidingWindowFrameGate
                    let canDispatch: Bool = frameGate.lock.withLock {
                        if frameGate.inFlight { return false }
                        frameGate.inFlight = true
                        return true
                    }
                    if canDispatch {
                        slidingWindowLastFrameAt = nowTs
                        slidingWindowLastFrameID = pbID
                        let frameTag: String = {
                            let s1 = windowOut.valid ? windowOut.s1.state.rawValue : "unknown"
                            let tag = fsmStepResultThisTick?.action.tag ?? ""
                            return tag.isEmpty ? s1 : "\(s1):\(tag)"
                        }()
                        let buf = slidingWindowBuffer
                        DispatchQueue.global(qos: .utility).async {
                            defer {
                                frameGate.lock.withLock { frameGate.inFlight = false }
                            }
                            if let encoded = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 426, quality: 0.45) {
                                buf.recordJPEGFrame(encoded.data, timestamp: wallTs, tag: frameTag)
                            }
                        }
                    }
                }
            }
        }

        // BEV V3.6b.1: Single source of truth — unconditionally feed every 60 Hz dispatched PS5 packet
        // (MinimalFSM, `/api/control`, P0 DualSense, manual UI, VLM override, pure neural, or neutral idle/hold)
        // into `worldModelV3.lastExecAct16` via dedicated uncontended `execActLock` (`~0 µs`).
        worldModelV3.recordExecutedAction(
            lx: lx, ly: ly, rx: rx, ry: ry,
            r2: r2, l2: l2, buttons: buttons, nowTs: nowTs
        )
        dispatchControllerPacket(buttons: buttons, l2: l2, r2: r2, lx: lx, ly: ly, rx: rx, ry: ry, currentKeys: &currentKeys, nowTs: nowTs)
    }

    private func buildLiveClipTelemetry(
        v3Out: V3PipelineOutput?,
        fsmActive: Bool,
        fsmDryRun: Bool,
        fsmStepResult: MinimalStepResult?,
        lx: Int16, ly: Int16, rx: Int16, ry: Int16,
        r2: UInt8, l2: UInt8,
        appliedKeys: Set<String>
    ) -> V3ClipFrameTelemetry {
        let out = v3Out ?? worldModelV3.latestOutput
        let mlAct = V3ClipActionSnapshot(
            lx: Double(out.lx) / 32767.0,
            ly: Double(out.ly) / 32767.0,
            rx: Double(out.rx) / 32767.0,
            ry: Double(out.ry) / 32767.0,
            r2: Double(out.r2) / 255.0,
            l2: Double(out.l2) / 255.0,
            buttons: out.activeKeys.sorted(),
            tag: out.fsmOverride
        )
        let fsmAct: V3ClipActionSnapshot? = fsmStepResult.map { res in
            V3ClipActionSnapshot(
                lx: res.action.lx,
                ly: res.action.ly,
                rx: res.action.rx,
                ry: res.action.ry,
                r2: res.action.r2,
                l2: res.action.l2,
                buttons: res.action.buttons.sorted(),
                tag: res.action.tag
            )
        }
        let fsmTag: String = fsmStepResult?.action.tag ?? (fsmActive ? minimalFSM.currentEntrySkill : "")
        let hfsmNow: V3HFSMState? = fsmStepResult?.action.hfsm ?? (fsmActive ? minimalFSM.latestHFSM : nil)
        let appliedAct = V3ClipActionSnapshot(
            lx: Double(lx) / 32767.0,
            ly: Double(ly) / 32767.0,
            rx: Double(rx) / 32767.0,
            ry: Double(ry) / 32767.0,
            r2: Double(r2) / 255.0,
            l2: Double(l2) / 255.0,
            buttons: Array(appliedKeys).sorted(),
            tag: currentDecisionSource
        )
        let divergence: Bool = {
            if let fsmAct {
                return V3ClipActionSnapshot.diverges(fsmAct, mlAct)
            }
            if isAIRunning && out.valid {
                return V3ClipActionSnapshot.diverges(appliedAct, mlAct)
            }
            return false
        }()

        let qteClsInt: Int = {
            switch out.s1.qte {
            case .none: return 0
            case .doorPrompt: return 1
            case .lockpickHotwire: return 2
            case .menuConfirm: return 3
            }
        }()

        return V3ClipFrameTelemetry(
            s1State: out.valid ? out.s1.state.rawValue : "unknown",
            motionEma: out.s1.motionEma,
            upperHoodLCR: [
                out.s1.upperHoodClearanceLeft,
                out.s1.upperHoodClearanceCenter,
                out.s1.upperHoodClearanceRight
            ],
            rawFrameDiff: out.s1.rawFrameDiff,
            actConf: out.s0.actConf,
            rawActConf: out.s0.rawActConf,
            oodConf: out.s0.oodConf,
            rawNeuralRiskProb: out.s0.rawNeuralRiskProb,
            fsmActive: fsmActive,
            fsmDryRun: fsmDryRun,
            fsmTag: fsmTag,
            hfsmPhase: hfsmNow?.phase,
            hfsmCode: hfsmNow?.code,
            hfsmLabel: hfsmNow?.label,
            hfsmRetreatTo: hfsmNow?.retreatTo,
            hfsmAdvanceTo: hfsmNow?.advanceTo,
            hfsmTransition: hfsmNow?.transition,
            hfsmReason: hfsmNow?.reason,
            hfsmCallStack: hfsmNow?.callStack ?? [],
            hfsmReturnTo: hfsmNow?.returnTo,
            hfsmLoopPattern: (hfsmNow?.loopAlert?.active == true) ? hfsmNow?.loopAlert?.pattern : nil,
            fsmAction: fsmAct,
            mlAct: mlAct,
            appliedAction: appliedAct,
            divergenceDetected: divergence,
            egoSpeed: out.egoSpeed,
            closingRateC: out.closingRateC,
            depthCue6: out.depthCue6,
            corridorDepth9: out.s1.corridorDepth9,
            lowerWingDepthLR: out.s1.lowerWingDepthLR,
            roadSeg9: out.s1.corridorRoad9,
            poleProx9: out.s1.poleProx9,
            pillarCenterProx: out.s1.pillarCenterProx,
            minimapGpsConf: out.s1.minimapGpsConf,
            minimapNavSteer: out.s1.minimapNavSteer,
            minimapNearSteer: out.s1.minimapNav.minimapNearSteer,
            minimapFarSteer: out.s1.minimapNav.minimapFarSteer,
            minimapTurnAhead: out.s1.minimapNav.minimapTurnAhead,
            minimapDiff: out.s1.minimapDiff,
            stuckProb: out.s0.stuckProb,
            visionStuckProb: out.s1.visionStuckProb,
            flowMagMean: out.flowMagMean,
            flowYawRate: out.flowYawRate,
            flowFoeX: out.flowFoeX,
            flowDiv: out.flowDiv,
            qteCls: qteClsInt,
            qteProb: out.s1.qteConfidence,
            roadFrac: out.s1.roadFrac,
            vehFrac: out.s1.vehFrac,
            waterFrac: out.s1.waterFrac,
            lane: out.s1.lane,
            traffic: out.s1.traffic,
            route: out.s1.route,
            minimapGeo: out.s1.minimapGeo,
            bev25cm: out.bev25cm,
            dynamicTruth: out.dynamicTruth,
            audio: audioEventAnalyzer.currentSnapshot(),
            v3LiveOCRSample: Array(v3LiveOCRLines.prefix(20)),
            modelVersion: !out.modelVersion.isEmpty ? out.modelVersion : worldModelV3.modelVersionTag,
            wmSurprise: out.wmSurprise,
            zSurprise: Double(out.v3.zSurprise),
            stageDoneProb: out.stageDoneProb,
            neuralFlowYawRate: out.neuralFlowYawRate,
            topSkillName: out.topSkillName,
            topSkillProb: out.topSkillProb,
            actChunk: out.actChunk,
            skillProbs: out.skillProbs
        )
    }

    private func kickV3PassivePreview(pbNow: CVPixelBuffer?, projDir: String, humanTakeover: Bool = false) {
        guard isPerceptionRunning || isAIRunning || worldModelV3.isRecordingRollout else { return }
        let needsReattach: Bool = v3FrameGate.lock.withLock {
            v3FrameGate.autoRunActive = true
            v3FrameGate.passivePreviewOnly = true
            v3FrameGate.humanTakeoverActive = humanTakeover
            v3FrameGate.projDir = projDir
            if let pb = pbNow {
                if v3FrameGate.latestPB == nil || (v3FrameGate.latestPB! !== pb) {
                    let missed = (v3FrameGate.latestPB != nil)
                    v3FrameGate.latestPB = pb
                    v3FrameGate.latestSeq &+= 1
                    return missed
                }
            }
            return false
        }
        if needsReattach { attachV3H264FrameHandler(force: true) }
        Self.kickV3EventInference(gate: v3FrameGate, wm: worldModelV3, profiler: computeProfiler, queue: v3InferQueue, clipTelemetry: liveClipTelemetryCache, audioAnalyzer: audioEventAnalyzer)
    }

    private func dispatchControllerPacket(
        buttons: UInt32, l2: UInt8, r2: UInt8,
        lx: Int16, ly: Int16, rx: Int16, ry: Int16,
        currentKeys: inout Set<String>, nowTs: TimeInterval
    ) {
        if r2 > 0 { currentKeys.insert("r2") }
        if l2 > 0 { currentKeys.insert("l2") }

        if let bridge = bridgePtr, isConnected {
            let state = ChiakiBridgeControllerState(
                buttons: buttons, l2_state: l2, r2_state: r2,
                left_x: lx, left_y: ly, right_x: rx, right_y: ry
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

        // Throttle SwiftUI @Published gamepad HUD state to 15 Hz (0.50s when headless) while DualSense HID stays pure 60 Hz!
        // Prevents 60 Hz NSHostingView.beginTransaction() layout storms across all 9 @ObservedObject views.
        let padHUDInterval: TimeInterval = isNativeWindowVisible ? (1.0 / 15.0) : 0.50
        if (nowTs - lastPadHUDPublishTs) >= padHUDInterval {
            lastPadHUDPublishTs = nowTs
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
    }

    private static func buttonMask(for name: String) -> UInt32 {
        switch name.lowercased() {
        case "cross": return UInt32(CB_BTN_CROSS)
        case "circle": return UInt32(CB_BTN_CIRCLE)
        case "square": return UInt32(CB_BTN_SQUARE)
        case "triangle": return UInt32(CB_BTN_TRIANGLE)
        case "l1": return UInt32(CB_BTN_L1)
        case "r1": return UInt32(CB_BTN_R1)
        case "l3": return UInt32(CB_BTN_L3)
        case "r3": return UInt32(CB_BTN_R3)
        case "options": return UInt32(CB_BTN_OPTIONS)
        case "share", "create": return UInt32(CB_BTN_SHARE)
        case "touchpad": return UInt32(CB_BTN_TOUCHPAD)
        case "ps": return UInt32(CB_BTN_PS)
        case "dpad_up", "up": return UInt32(CB_BTN_DPAD_UP)
        case "dpad_down", "down": return UInt32(CB_BTN_DPAD_DOWN)
        case "dpad_left", "left": return UInt32(CB_BTN_DPAD_LEFT)
        case "dpad_right", "right": return UInt32(CB_BTN_DPAD_RIGHT)
        default: return 0
        }
    }

    // MARK: - Pure Training Recording Mode & Dataset Management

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
            } else if isPerceptionRunning {
                stopPerception()
            }
            v3FrameGate.lock.withLock {
                v3FrameGate.autoRunActive = false
                v3FrameGate.latestPB = nil
            }
            decoder.setAIExtractionEnabled(isRecordingEpisode || liveClipRecorder.isRecording)
            setMiniTraceExpanded(false)
            currentDecisionSource = "🎬 純錄影訓練模式（零背景 AI • 60 FPS）"
        } else {
            let needsExtraction = isPerceptionRunning || isAIRunning || isRecordingEpisode || isV3RolloutRecording || liveClipRecorder.isRecording
            decoder.setAIExtractionEnabled(needsExtraction)
            if isConnected {
                setMiniTraceExpanded(true)
                attachV3H264FrameHandler(force: true)
                v3FrameGate.lock.withLock {
                    v3FrameGate.autoRunActive = isPerceptionRunning || isAIRunning
                    v3FrameGate.passivePreviewOnly = !isAIRunning
                }
            }
        }
    }

    public func startTrainingRecording(autoTriggered: Bool = false) {
        guard !isRecordingEpisode else { return }
        let baseURL = URL(fileURLWithPath: datasetsDirectoryPath)
        let cat = v3Output.valid ? v3Output.s1.state.rawValue : "general"
        do {
            try datasetRecorder.startRecording(in: baseURL, suggestedCategory: cat)
            isRecordingEpisode = true
            decoder.setAIExtractionEnabled(true)
            recordingFrameCount = 0
            recordingDurationSeconds = 0
            pendingRecording = nil
            trainingStatusMessage = autoTriggered
                ? "⚡ 手把自動接管錄製中（零背景 AI • 60 FPS）"
                : "⏺ 純淨錄製中（零背景 AI • 60 FPS）"
            appendTimeline(source: "🎬 訓練錄製", detail: trainingStatusMessage)
        } catch {
            trainingStatusMessage = "❌ 開始錄製失敗：\(error.localizedDescription)"
        }
    }

    public func stopTrainingRecording() {
        guard isRecordingEpisode else { return }
        isRecordingEpisode = false
        decoder.setAIExtractionEnabled(isPureTrainingMode ? false : (isPerceptionRunning || isAIRunning || isV3RolloutRecording || liveClipRecorder.isRecording))
        Task { [weak self] in
            guard let self else { return }
            if let pending = await self.datasetRecorder.stopRecording() {
                self.pendingRecording = pending
                self.pendingCategoryDraft = pending.suggestedCategory
                let df = DateFormatter()
                df.dateFormat = "HHmm"
                self.pendingTitleDraft = "GTA6示範_\(df.string(from: Date()))"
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
                pending: pending, title: pendingTitleDraft, category: pendingCategoryDraft, into: baseURL
            )
            pendingRecording = nil
            pendingTitleDraft = ""
            reloadSavedEpisodes()
            trainingStatusMessage = "✅ 已儲存「\(saved.title)」（\(saved.frameCount) 幀）至資料夾！"
            appendTimeline(source: "🎬 訓練存檔", detail: "已儲存「\(saved.title)」(\(saved.frameCount)幀)")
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

    private static func formatMinimalFSMGuardBadge(_ flags: [String: Any]) -> String {
        var badges: [String] = []
        if let stage = flags["actionMaskStage"] as? String, !stage.isEmpty {
            if let blocked = flags["actionMaskBlockedCount"] as? Int, blocked > 0 {
                badges.append("K6:\(stage)·擋\(blocked)")
            } else if let blockedNum = flags["actionMaskBlockedCount"] as? NSNumber, blockedNum.intValue > 0 {
                badges.append("K6:\(stage)·擋\(blockedNum.intValue)")
            } else {
                badges.append("K6:\(stage)")
            }
        }
        if (flags["k3NeedsHotwire"] as? Bool) == true {
            badges.append("K3:需點火")
        }
        return badges.isEmpty ? "" : " [" + badges.joined(separator: " | ") + "]"
    }

    // MARK: - V3 On-Demand One-Shot Pure-CPU Vision OCR (Continuous Polling Default OFF, 0% Idle CPU)

    /// BEV V3.8g (`#2565/#2575`): Pure deterministic decision for event-gated GPU/ANE ROI OCR.
    /// Triggers immediately on `s1State == .inCombat` on foot (`includeStealDoorPrompt: true, includeCombatGrappleToast: true`)
    /// so `"連按 □ 掙脫"` hits frame 1 while keeping 0% open-cruise overhead!
    public struct EventGatedROIOCRDecision: Equatable, Sendable {
        public let shouldRun: Bool
        public let minIntervalSec: Double
        public let includeMapCard: Bool
        public let includeShopAndPayout: Bool
        public let bottomRightOnly: Bool
        public let includeStealDoorPrompt: Bool
        public let includeCombatGrappleToast: Bool
    }

    public nonisolated static func evaluateEventGatedROIOCRTrigger(
        isAIRunning: Bool,
        eventROIOcrEnabled: Bool,
        continuousOCREnabled: Bool,
        s1State: V3S1State,
        activeCallStack: [String],
        nearDestOCRWindow: Bool,
        flowMagMean: Double,
        egoSpeed: Double,
        motionEma: Double
    ) -> EventGatedROIOCRDecision {
        let isShopOrMapSkillNow = activeCallStack.contains("sell_car_menu") || activeCallStack.contains("set_paynspray_waypoint")
        let isStealOrLockpickForOCR = activeCallStack.contains("steal_car") || activeCallStack.contains("qte_lockpick")
        let isOnFootCombatForOCR = (s1State == .inCombat) || activeCallStack.contains("qte_mash_square")
        let isMenuForOCR = (s1State == .menu)
        let isMapForOCR = (s1State == .map)
        let inVehicleContextForOCR = (s1State == .inVehicle)
            || activeCallStack.contains("opt_a_toggle_shield")
            || activeCallStack.contains("evade_police")
        let isStationaryVehicleForOCR = inVehicleContextForOCR
            && (flowMagMean < 0.025 || (egoSpeed < 0.12 && motionEma < 1.2))
        let fullEventOCRTrigger = nearDestOCRWindow || isMenuForOCR || isMapForOCR || isShopOrMapSkillNow
        let shouldRun = isAIRunning
            && eventROIOcrEnabled
            && !continuousOCREnabled
            && (fullEventOCRTrigger || isStationaryVehicleForOCR || isStealOrLockpickForOCR || isOnFootCombatForOCR)
        let minIntervalSec: Double = (isMapForOCR || isMenuForOCR || isShopOrMapSkillNow)
            ? 0.45
            : (isOnFootCombatForOCR ? 0.55 : (isStealOrLockpickForOCR ? 0.85 : 1.25))
        let includeMapCard = isMapForOCR
            || activeCallStack.contains("set_paynspray_waypoint")
            || activeCallStack.contains("navigate_menu_atlas")
        let includeShopAndPayout = fullEventOCRTrigger || isStationaryVehicleForOCR
        let bottomRightOnly = (!fullEventOCRTrigger) && (!isStealOrLockpickForOCR) && (!isOnFootCombatForOCR) && isStationaryVehicleForOCR
        let includeStealDoorPrompt = isStealOrLockpickForOCR || isOnFootCombatForOCR
        return EventGatedROIOCRDecision(
            shouldRun: shouldRun,
            minIntervalSec: minIntervalSec,
            includeMapCard: includeMapCard,
            includeShopAndPayout: includeShopAndPayout,
            bottomRightOnly: bottomRightOnly,
            includeStealDoorPrompt: includeStealDoorPrompt,
            includeCombatGrappleToast: isOnFootCombatForOCR
        )
    }

    public nonisolated static func classifyV3OCRQTEType(from lines: [String]) -> String {
        let joined = lines.joined(separator: " ")
        let allLower = joined.lowercased()
        guard !allLower.isEmpty else { return "none" }
        // BEV V3.8g (#2565/#2571/#2575): Explicit grapple / mash-square prompts match even alongside police HUD (`擺脫警方`),
        // while generic mash verbs (`連按`/`反覆按`/`快速按`/`mash`/`tap`) require a Square cue AND zero conflicting non-square/action words!
        let explicitGrappleKeywords = [
            "掙脫", "掙開", "掙扎", "拉扯",
            "struggle", "break free", "shove off", "mash square"
        ]
        if explicitGrappleKeywords.contains(where: { allLower.contains($0) })
            || allLower.range(of: #"\bresist\b"#, options: .regularExpression) != nil {
            return "mash_square"
        }

        let genericMashKeywords = ["連按", "反覆按", "快速按"]
        let squareCueKeywords = ["□", "口", "方塊", "正方形", "square"]
        let nonSquareConflictKeywords = [
            "✕", "×", "○", "◎", "△", "l1", "r1", "l2", "r2", "l3", "r3",
            "奔跑", "衝刺", "跑步", "游泳", "潛水", "啟動", "引擎", "點火", "接電",
            "換座位", "起身", "破窗", "擊破窗戶", "撬開", "複製鑰匙", "出售載具", "儲存遊戲",
            "警方", "警察", "通緝", "追捕", "追擊",
            "sprint", "swim", "engine", "stand up", "break window"
        ]
        let hasGenericMash = genericMashKeywords.contains(where: { allLower.contains($0) })
            || allLower.range(of: #"\b(mash|tap)\b"#, options: .regularExpression) != nil
        let hasSquareCue = squareCueKeywords.contains(where: { allLower.contains($0) })
        let hasConflict = nonSquareConflictKeywords.contains(where: { allLower.contains($0) })
            || allLower.range(of: #"\b[xo]\b"#, options: .regularExpression) != nil
        if hasGenericMash && hasSquareCue && !hasConflict { return "mash_square" }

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
        req.usesCPUOnly = true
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

    /// Stage-5.6 / 5.6.1 / 5.6.4b / 5.6.6 Event-Gated ROI-only GPU/ANE-Offloaded Vision OCR (`usesCPUOnly = false`, `0%` idle CPU during open cruising).
    /// Scans ONLY targeted ROIs (Vision bottom-up normalized coordinates):
    ///   - When `bottomRightOnly == true` (stationary `in_vehicle` passenger-seat check): scans ONLY bottom-right prompt ROI
    ///     (`x:[0.74..1.00], y:[0.005..0.185]` -> `換座位 ⇨`, `觀看 R3`, `給點顏色噴漆店`, `已元交您 $2,230`).
    ///   - Otherwise:
    ///     1) Optional right-center Pay 'n' Spray map card FIRST when `includeMapCard == true` (`x:[0.49..0.94], y:[0.25..0.72]`)
    ///     2) Top-left help toast + left Pay 'n' Spray shop menu column (`x:[0.00..0.44], y:[0.35..1.00]`)
    ///     3) Optional bottom-left shop row description (`x:[0.00..0.38], y:[0.01..0.25]`) + bottom-right prompt/payout (`x:[0.74..1.00], y:[0.005..0.185]`).
    public nonisolated static func runV3EventGatedROIOCR(
        pixelBuffer: CVPixelBuffer?,
        includeMapCard: Bool = false,
        includeShopAndPayout: Bool = true,
        bottomRightOnly: Bool = false,
        includeStealDoorPrompt: Bool = false,
        includeCombatGrappleToast: Bool = false
    ) -> [String] {
        guard let pb = pixelBuffer else { return [] }
        let makeReq: (CGRect) -> VNRecognizeTextRequest = { roi in
            let req = VNRecognizeTextRequest()
            // CRITICAL: macOS Vision .fast only supports Latin scripts; Traditional Chinese (zh-Hant) requires .accurate!
            // Stage-5.6.4b: Offload event-gated ROI OCR onto idle Apple Silicon GPU/ANE (`usesCPUOnly = false`)!
            req.recognitionLevel = .accurate
            req.usesCPUOnly = false
            req.recognitionLanguages = ["zh-Hant", "en-US"]
            req.usesLanguageCorrection = false
            req.regionOfInterest = roi
            return req
        }
        var reqs: [VNRecognizeTextRequest] = []
        if bottomRightOnly {
            // Stage-5.6.6 / BEV V3.8j (#2647): Bottom-right prompt ROI (`換座位 ⇨` / `觀看 R3` / payout toast /
            // 3-row NPC focus menu `平息 ✕ / 警告 □ / 遊客 L2`) for stationary in_vehicle / false-in-vehicle veto!
            reqs.append(makeReq(CGRect(x: 0.72, y: 0.005, width: 0.28, height: 0.26)))
        } else if includeStealDoorPrompt && !includeMapCard && !includeShopAndPayout {
            if includeCombatGrappleToast {
                // BEV V3.8g (#2565/#2575): On-foot combat grapple ROI covering BOTH lower-center/right action prompt
                // AND top-left GTA help toast (`連按 □ 掙脫`!) on GPU/ANE.
                reqs.append(makeReq(CGRect(x: 0.20, y: 0.04, width: 0.78, height: 0.84)))
                reqs.append(makeReq(CGRect(x: 0.00, y: 0.55, width: 0.44, height: 0.45)))
            } else {
                // #1373: Dedicated lightweight GPU/ANE steal/lockpick door-prompt & smartphone ROI (`△ 複製鑰匙` / `鑰匙複製器` / `□ 破窗` / `勾門鎖`)
                reqs.append(makeReq(CGRect(x: 0.26, y: 0.12, width: 0.72, height: 0.76)))
            }
        } else {
            if includeStealDoorPrompt {
                reqs.append(makeReq(includeCombatGrappleToast
                                    ? CGRect(x: 0.20, y: 0.04, width: 0.78, height: 0.84)
                                    : CGRect(x: 0.26, y: 0.12, width: 0.72, height: 0.76)))
            }
            if includeMapCard {
                // Put right-center Pay 'n' Spray popup card FIRST so 出售價值 & 註冊費 always appear at front of v3LiveOCRSample!
                reqs.append(makeReq(CGRect(x: 0.49, y: 0.25, width: 0.45, height: 0.47)))
            }
            reqs.append(makeReq(CGRect(x: 0.00, y: 0.35, width: 0.44, height: 0.65)))
            if includeShopAndPayout {
                // Stage-5.6.4b: Bottom-left shop row description (`出售載具賺錢` / `可出售` / `更換車牌...`)
                reqs.append(makeReq(CGRect(x: 0.00, y: 0.01, width: 0.38, height: 0.24)))
                // Stage-5.6.4b / 5.6.6 / BEV V3.8j (#2647): Bottom-right Pay 'n' Spray payout toast, passenger-seat & NPC focus menu (`平息/警告/遊客`)
                reqs.append(makeReq(CGRect(x: 0.72, y: 0.005, width: 0.28, height: 0.26)))
            }
        }
        let handler = VNImageRequestHandler(cvPixelBuffer: pb, options: [:])
        try? handler.perform(reqs)
        var out: [String] = []
        var seen = Set<String>()
        for req in reqs {
            for o in (req.results ?? []) {
                if let s = o.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines),
                   !s.isEmpty, !seen.contains(s) {
                    seen.insert(s)
                    out.append(s)
                    if out.count >= 24 { return out }
                }
            }
        }
        return out
    }

    /// Runs a single on-demand pure-CPU OCR pass on the current frame (0% idle CPU, no continuous background polling).
    @discardableResult
    public func runOneShotV3OCR(cgImage: CGImage? = nil, pixelBuffer: CVPixelBuffer? = nil) async -> (lines: [String], qteType: String) {
        let cg = cgImage ?? decoder.latestCGImage()
        let pb = (cg == nil) ? (pixelBuffer ?? decoder.latestPixelBuffer()) : nil
        guard cg != nil || pb != nil else {
            v3LiveOCRLines = []
            v3LiveOCRQTEType = "none"
            return ([], "none")
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        let result = await Task.detached(priority: .utility) {
            Self.runV3PureCPUOCR(cgImage: cg, pixelBuffer: pb)
        }.value
        let ocrMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        v3LiveOCRLines = result.lines
        v3LiveOCRQTEType = result.qteType
        computeProfiler.record(lane: "CPU", task: "V3 OneShot OCR", durationMs: max(0.5, ocrMs))
        return result
    }

    private func startV3LightweightCPUTextLoop() {
        guard v3ContinuousOCREnabled else {
            stopV3LightweightCPUTextLoop()
            return
        }
        v3LiveOCRLoopTask?.cancel()
        v3LiveOCRLoopTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self, self.isAIRunning, self.v3ContinuousOCREnabled else { break }
                if !self.isPureTrainingMode && !self.isHumanTakingOver && !self.mapSearchState.isRunning {
                    let cg = self.decoder.latestCGImage()
                    let pb = (cg == nil) ? self.decoder.latestPixelBuffer() : nil
                    if cg != nil || pb != nil {
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let result = await Task.detached(priority: .utility) {
                            Self.runV3PureCPUOCR(cgImage: cg, pixelBuffer: pb)
                        }.value
                        let ocrMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                        if !Task.isCancelled && self.isAIRunning && self.v3ContinuousOCREnabled {
                            self.v3LiveOCRLines = result.lines
                            self.v3LiveOCRQTEType = result.qteType
                            self.computeProfiler.record(lane: "CPU", task: "V3 PureCPU OCR", durationMs: max(0.5, ocrMs))
                        }
                    }
                }
                try? await Task.sleep(nanoseconds: 330_000_000)
            }
        }
    }

    private func stopV3LightweightCPUTextLoop() {
        v3LiveOCRLoopTask?.cancel()
        v3LiveOCRLoopTask = nil
        v3LiveOCRLines = []
        v3LiveOCRQTEType = "none"
        v3EventOCRCachedLines = []
        v3EventOCRCacheExpiresAtTs = 0
        v3EventOCRInFlight = false
    }

    // MARK: - On-Demand Local MLX VLM (`local_d1/server.py` :8787) & Map Menu Searcher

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
            if isVLM { found.append(modelID) }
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
            self.availableLocalMetaVLMs = Self.mergeLocalMetaVLMLists(localModels, serverModels: serverModels)
        }
    }

    private func pingLocalVLMHealth(timeoutSeconds: Double = 2.0) async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:8787/health") else { return false }
        var req = URLRequest(url: url)
        req.timeoutInterval = timeoutSeconds
        guard let (_, resp) = try? await URLSession.shared.data(for: req),
              let http = resp as? HTTPURLResponse else { return false }
        return (200..<300).contains(http.statusCode)
    }

    public func ensureLocalVLMOnline(forceRestart: Bool = false) async -> Bool {
        if isRecoveringLocalVLM {
            for _ in 0..<80 {
                if !isRecoveringLocalVLM || Task.isCancelled { break }
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
            return await pingLocalVLMHealth(timeoutSeconds: 2.0)
        }
        if !forceRestart, await pingLocalVLMHealth(timeoutSeconds: 2.0) {
            return true
        }
        isRecoveringLocalVLM = true
        defer { isRecoveringLocalVLM = false }

        let root = resolvedProjectDir()
        let venvPy = "\(root)/local_d1/.venv/bin/python"
        let serverPy = "\(root)/local_d1/server.py"
        guard FileManager.default.isExecutableFile(atPath: venvPy) else {
            localMetaVLMStatus = "⚪ 未安裝 local_d1/.venv"
            return false
        }
        localMetaVLMStatus = "🔄 按需啟動本地 MLX VLM (:8787)..."
        await Task.detached(priority: .utility) {
            let launchProc = Process()
            launchProc.executableURL = URL(fileURLWithPath: venvPy)
            launchProc.arguments = [serverPy]
            launchProc.currentDirectoryURL = URL(fileURLWithPath: root)
            launchProc.standardOutput = FileHandle.nullDevice
            launchProc.standardError = FileHandle.nullDevice
            try? launchProc.run()
        }.value

        for _ in 0..<40 {
            if Task.isCancelled { return false }
            try? await Task.sleep(nanoseconds: 500_000_000)
            if await pingLocalVLMHealth(timeoutSeconds: 1.5) {
                localMetaVLMStatus = "🟢 本地 VLM 已上線"
                return true
            }
        }
        return false
    }

    private static func requestLocalVLMMenuNav(
        jpegData: Data,
        goal: String,
        modelID: String?
    ) async throws -> LocalVLMMenuNavResult {
        guard let url = URL(string: "http://127.0.0.1:8787/v1/vlm_menu_nav") else {
            throw NSError(domain: "LocalVLM", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid URL"])
        }
        var body: [String: Any] = [
            "image_b64": jpegData.base64EncodedString(),
            "goal": goal
        ]
        if let mid = modelID, !mid.isEmpty { body["model_id"] = mid }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 18.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let t0 = Date().timeIntervalSinceReferenceDate
        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw NSError(domain: "LocalVLM", code: 2, userInfo: [NSLocalizedDescriptionKey: "HTTP error"])
        }
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        let latMs = Int(((json["latency_ms"] as? NSNumber)?.doubleValue ?? ((Date().timeIntervalSinceReferenceDate - t0) * 1000.0)).rounded())
        return LocalVLMMenuNavResult(
            screenType: (json["screen_type"] as? String) ?? "unknown",
            highlighted: (json["highlighted"] as? String) ?? "",
            action: (json["action"] as? String) ?? "none",
            reason: (json["reason"] as? String) ?? "",
            latencyMs: latMs
        )
    }

    private func runV3PauseToPlanStartup(goalPrompt: String) async {
        defer {
            if !isAIRunning { v3PausePlanPhase = .idle }
            v3PausePlanTask = nil
        }
        let prePauseCG = decoder.latestCGImage()
        let prePauseOut = worldModelV3.latestOutput
        let alreadyInMenu = (prePauseOut.valid && (prePauseOut.s1.state == .menu || prePauseOut.s1.state == .map))

        v3PausePlanPhase = .pausingGame
        v3StatusText = v3PausePlanPhase.displayNameZh
        var sentOptionsToPause = false
        if isConnected && isLiveControl && !alreadyInMenu {
            pressManual("options", duration: 0.18)
            sentOptionsToPause = true
            let deadline = Date().timeIntervalSinceReferenceDate + 2.5
            while !Task.isCancelled && isAIRunning && Date().timeIntervalSinceReferenceDate < deadline {
                try? await Task.sleep(nanoseconds: 120_000_000)
                if worldModelV3.latestOutput.valid && worldModelV3.latestOutput.s1.state == .menu { break }
            }
        }
        guard !Task.isCancelled, isAIRunning else { return }

        v3PausePlanPhase = .planningWithS2
        v3StatusText = v3PausePlanPhase.displayNameZh
        var plannedSteps = V3PausePlanStep.defaultSteps(for: goalPrompt)
        var s2SummaryNote = "套用結構化步驟鏈（\(plannedSteps.count) 步）"

        if isLocalMetaVLMEnabled,
           let cg = prePauseCG ?? decoder.latestCGImage(),
           let jpegData = H264HardwareDecoder.encodeJPEG(image: cg, maxDimension: 512, quality: 0.62),
           let url = URL(string: "http://127.0.0.1:8787/v1/local_meta") {
            let localModel = localMetaVLMModelID.trimmingCharacters(in: .whitespacesAndNewlines)
            let payload: [String: Any] = [
                "image_b64": jpegData.base64EncodedString(),
                "long_term_goal": goalPrompt,
                "short_term_goal": "Pause-to-Plan 步驟規劃：輸出 JSON 陣列 [{\"stepId\":1,\"label\":\"...\",\"intentPrompt\":\"walk_explore|approach_car|interact_unlock|mark_paynspray_map|drive_straight|sell_car_menu\",\"targetClass\":\"vehicle|road|person\",\"doneCondition\":\"...\"}]",
                "scene_hint": "v3_pause_to_plan s1=\(prePauseOut.s1.state.rawValue)",
                "max_tokens": 220,
                "model_id": localModel.isEmpty ? Self.defaultLocalMetaVLMModelID : localModel
            ]
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 6.5
            if let body = try? JSONSerialization.data(withJSONObject: payload) {
                req.httpBody = body
                let t0 = Date().timeIntervalSinceReferenceDate
                if let (data, resp) = try? await URLSession.shared.data(for: req),
                   let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let latMs = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded())
                    localMetaLatencyMs = Double(latMs)
                    computeProfiler.record(lane: "GPU", task: "V3 Pause-to-Plan S2", durationMs: Double(max(10, latMs)))
                    let obs = (json["observation"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let micro = (json["microGoal"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let advice = (json["handlingAdvice"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    localMetaObservation = obs
                    let parsed = V3PausePlanStep.parseFromJSONText([obs, micro, advice].joined(separator: "\n"), fallbackGoal: goalPrompt)
                    if !parsed.isEmpty { plannedSteps = parsed }
                    s2SummaryNote = "本地 S2（\(latMs)ms）：\(String(obs.prefix(64)))"
                }
            }
        }
        guard !Task.isCancelled, isAIRunning else { return }

        v3PausePlanPhase = .resumingGame
        v3StatusText = v3PausePlanPhase.displayNameZh
        let curS1BeforeResume = worldModelV3.latestOutput.s1
        let needResume = sentOptionsToPause || (worldModelV3.latestOutput.valid && (curS1BeforeResume.state == .menu || curS1BeforeResume.state == .map))
        if isConnected && isLiveControl && needResume {
            pressManual("circle", duration: 0.22)
            let resumeStart = Date().timeIntervalSinceReferenceDate
            var retriedOptions = false
            while !Task.isCancelled && isAIRunning && (Date().timeIntervalSinceReferenceDate - resumeStart) < 2.5 {
                try? await Task.sleep(nanoseconds: 140_000_000)
                let s1 = worldModelV3.latestOutput.s1
                if worldModelV3.latestOutput.valid && s1.state != .menu && s1.state != .map { break }
                if !retriedOptions && (Date().timeIntervalSinceReferenceDate - resumeStart) > 1.25 {
                    retriedOptions = true
                    pressManual("options", duration: 0.18)
                }
            }
        }
        guard !Task.isCancelled, isAIRunning else { return }

        v3PausePlanPhase = .aligningStep
        let nowTs = Date().timeIntervalSinceReferenceDate
        worldModelV3.applyPausePlan(goalText: goalPrompt, steps: plannedSteps, nowTs: nowTs)
        v3PausePlanSteps = plannedSteps
        v3GoalText = worldModelV3.currentGoalText
        v3PausePlanPhase = .active
        v3StatusText = worldModelV3.statusSummary
        appendTimeline(source: "🧠 V3 Pause-to-Plan", detail: "\(s2SummaryNote) → 對齊步驟啟動純 ANE 控制")
    }

    private func recordV3HardExampleFromVLM(
        jpegData: Data,
        s1Predicted: V3S1State,
        groundTruthS1: String,
        subLabel: String,
        button: String,
        vlmReason: String
    ) {
        let nowTs = Date().timeIntervalSinceReferenceDate
        guard (nowTs - v3LastAutoHardExampleTs) >= 15.0 else { return }
        v3LastAutoHardExampleTs = nowTs
        let projDir = resolvedProjectDir()
        DispatchQueue.global(qos: .utility).async {
            let baseDir = URL(fileURLWithPath: projDir)
                .appendingPathComponent("world_model", isDirectory: true)
                .appendingPathComponent("v3_hard_examples", isDirectory: true)
            let framesDir = baseDir.appendingPathComponent("frames", isDirectory: true)
            try? FileManager.default.createDirectory(at: framesDir, withIntermediateDirectories: true)
            let df = DateFormatter()
            df.dateFormat = "yyyyMMdd_HHmmss"
            let fname = "\(df.string(from: Date()))_auto_\(subLabel.replacingOccurrences(of: " ", with: "_")).jpg"
            try? jpegData.write(to: framesDir.appendingPathComponent(fname), options: .atomic)
            let rec: [String: Any] = [
                "timestamp": ISO8601DateFormatter().string(from: Date()),
                "imagePath": "frames/\(fname)",
                "source": "vlm_teacher_auto",
                "s1Predicted": s1Predicted.rawValue,
                "groundTruthS1": groundTruthS1,
                "subLabel": subLabel,
                "expectedAction": ["button": button, "r2": 0.0, "l2": 0.0, "lx": 0.0, "ly": 0.0],
                "note": vlmReason
            ]
            if let lineData = try? JSONSerialization.data(withJSONObject: rec),
               var line = String(data: lineData, encoding: .utf8) {
                line.append("\n")
                let labelsURL = baseDir.appendingPathComponent("labels.jsonl")
                if let fh = try? FileHandle(forWritingTo: labelsURL) {
                    fh.seekToEndOfFile(); fh.write(Data(line.utf8)); try? fh.close()
                } else {
                    try? Data(line.utf8).write(to: labelsURL, options: .atomic)
                }
            }
        }
    }

    private func runV3LocalMLXVLMAssist(request: WorldModelV3Pipeline.VLMAssistRequest, isLive: Bool) async {
        defer { v3VLMAssistInFlight = false }
        guard isAIRunning, worldModelV3.vlmAssistEnabled, !isPureTrainingMode, !isHumanTakingOver,
              (Date().timeIntervalSinceReferenceDate - lastHumanActiveTime) >= 1.5 else { return }
        guard let cg = decoder.latestCGImage(),
              let jpegData = H264HardwareDecoder.encodeJPEG(image: cg, maxDimension: 512, quality: 0.60) else { return }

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
            let nav = try await Self.requestLocalVLMMenuNav(jpegData: jpegData, goal: promptGoal, modelID: localModel)
            localMetaLatencyMs = Double(nav.latencyMs)
            localMetaObservation = "\(nav.screenType): \(nav.reason)"
            computeProfiler.record(lane: "GPU", task: "V3 MLX VLM", durationMs: Double(max(10, nav.latencyMs)))
            guard isAIRunning, !isHumanTakingOver else {
                localMetaVLMStatus = "💤 休眠中（V3 按需喚醒 · 0% GPU）"
                return
            }

            if !nav.isGameplay, let btn = nav.normalizedButton {
                let mask = Self.buttonMask(for: btn)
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
                if request.s1State == .inVehicle || request.s1State == .onFoot || request.s1State == .indoors {
                    recordV3HardExampleFromVLM(
                        jpegData: jpegData, s1Predicted: request.s1State,
                        groundTruthS1: nav.screenType == "map_menu" ? "map" : "menu",
                        subLabel: nav.screenType, button: btn, vlmReason: nav.reason
                    )
                }
                v3StatusText = "🧠 VLM 協助：按 [\(btn)]"
                appendTimeline(source: "🧠 V3 MLX VLM", detail: "畫面=\(nav.screenType) 按 [\(btn)]（\(nav.reason)）", latencyMs: nav.latencyMs)
            } else {
                appendTimeline(source: "🧠 V3 MLX VLM", detail: "確認實戰畫面（\(nav.reason)），交還純 ANE 控制", latencyMs: nav.latencyMs)
            }
            localMetaVLMStatus = "💤 休眠中（上次 V3 協助 \(nav.latencyMs)ms · 0% GPU）"
        } catch {
            localMetaVLMStatus = "💤 休眠中（V3 MLX VLM 略過：\(error.localizedDescription)）"
        }
    }

    // MARK: - VLM Map Menu Searcher & Catalog Scanner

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

        let w = cgImage.width, h = cgImage.height
        guard w >= 120, h >= 80,
              let ctx = CGContext(
                data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else { return (lines, "", nil) }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let raw = ctx.data else { return (lines, "", nil) }
        let ptr = raw.assumingMemoryBound(to: UInt8.self)
        let bpr = w * 4

        let itemX0 = Int(Double(w) * 0.060), itemX1 = Int(Double(w) * 0.250)
        let yStart = Int(Double(h) * 0.085), yEnd = Int(Double(h) * 0.900)
        var bestRowY = -1, bestRowBrightRatio = 0.0
        for py in stride(from: yStart, to: yEnd, by: 2) {
            var bright = 0, total = 0
            for px in stride(from: itemX0, to: itemX1, by: 3) {
                let off = py * bpr + px * 4
                let luma = (Int(ptr[off]) * 30 + Int(ptr[off + 1]) * 59 + Int(ptr[off + 2]) * 11) / 100
                if luma >= 155 { bright += 1 }
                total += 1
            }
            let ratio = total > 0 ? Double(bright) / Double(total) : 0.0
            if ratio > bestRowBrightRatio { bestRowBrightRatio = ratio; bestRowY = py }
        }

        if bestRowBrightRatio >= 0.48 && bestRowY >= 0 {
            let visionCenterY = 1.0 - (Double(bestRowY) / Double(h))
            var bestText = "", bestDist = 0.045
            for o in obs {
                let box = o.boundingBox
                guard box.minX >= 0.02 && box.minX <= 0.26 else { continue }
                let dist = abs(Double(box.midY) - visionCenterY)
                if dist < bestDist, let s = o.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                    bestDist = dist; bestText = s
                }
            }
            return (lines, bestText, false)
        }
        let joined = lines.joined(separator: " ")
        let expanded = joined.contains("關閉選單") || joined.contains("風格") || joined.contains("載具") || joined.contains("武裝國度")
        return (lines, "", expanded ? true : nil)
    }

    private nonisolated static func encodeSidebar2xJPEG(cgImage: CGImage) -> Data? {
        let w = cgImage.width, h = cgImage.height
        let cropW = max(96, Int(Double(w) * 0.34))
        guard let cropped = cgImage.cropping(to: CGRect(x: 0, y: 0, width: cropW, height: h)) else { return nil }
        let outW = cropW * 2, outH = h * 2
        guard let ctx = CGContext(
            data: nil, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: outW, height: outH))
        guard let up = ctx.makeImage() else { return nil }
        return H264HardwareDecoder.encodeJPEG(image: up, maxDimension: 960, quality: 0.85)
    }

    private nonisolated static func saveSidebarIconCrop(cgImage: CGImage, to url: URL) -> Bool {
        let w = cgImage.width, h = cgImage.height
        guard let cropped = cgImage.cropping(to: CGRect(x: 0, y: 0, width: max(64, Int(Double(w) * 0.30)), height: h)) else { return false }
        let rep = NSBitmapImageRep(cgImage: cropped)
        guard let png = rep.representation(using: .png, properties: [:]) else { return false }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        return (try? png.write(to: url, options: .atomic)) != nil
    }

    private func captureCrispMenuCGImage() async -> CGImage? {
        decoder.setAIExtractionEnabled(true)
        decoder.touchWebFrameLease(seconds: 30.0)
        let staleID = decoder.latestCGImage().map(ObjectIdentifier.init)
        for _ in 0..<15 {
            try? await Task.sleep(nanoseconds: 80_000_000)
            if let cg = decoder.latestCGImage(), (staleID == nil || ObjectIdentifier(cg) != staleID) {
                return cg
            }
        }
        return decoder.latestCGImage()
    }

    private func queryVLMMapSearchStep(
        cgImage: CGImage, target: ResolvedMapTarget, phase: VLMMapSearchPhase,
        stepIndex: Int, ocrLines: [String], useSidebar2x: Bool = false
    ) async -> VLMMapSearchStepResult? {
        let jpegOpt: Data? = useSidebar2x
            ? (Self.encodeSidebar2xJPEG(cgImage: cgImage) ?? H264HardwareDecoder.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.80))
            : H264HardwareDecoder.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.80)
        guard let jpeg = jpegOpt, let url = URL(string: "http://127.0.0.1:8787/v1/vlm_map_search_step") else { return nil }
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
        if let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse, http.statusCode == 200 {
            return try? JSONDecoder().decode(VLMMapSearchStepResult.self, from: data)
        }
        return nil
    }

    private func queryVLMExtractCatalog(
        cgImage: CGImage, contextHint: String, ocrLines: [String], useSidebar2x: Bool = true
    ) async -> VLMMenuCatalogExtraction? {
        let jpegOpt: Data? = useSidebar2x
            ? (Self.encodeSidebar2xJPEG(cgImage: cgImage) ?? H264HardwareDecoder.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.82))
            : H264HardwareDecoder.encodeJPEG(image: cgImage, maxDimension: 960, quality: 0.82)
        guard let jpeg = jpegOpt, let url = URL(string: "http://127.0.0.1:8787/v1/vlm_extract_menu_catalog") else { return nil }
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
        if let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse, http.statusCode == 200 {
            return try? JSONDecoder().decode(VLMMenuCatalogExtraction.self, from: data)
        }
        return nil
    }

    public func startVLMMapSearch(query: String, autoCloseMap: Bool = true, resumeAIOnFinish: Bool = false) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, isConnected else { return }
        mapSearchTask?.cancel()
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
                        self.appendTimeline(source: "🚫 自動換車", detail: "噴漆店回報「沒有興趣」→ 重啟 V3 AI 並下車換偷街車")
                        self.startAI(skipPauseToPlan: true)
                        self.worldModelV3.notifyUnsellableVehicle(nowTs: stampNow)
                    } else {
                        self.appendTimeline(source: "🚀 自動恢復 AI", detail: "地圖標記「\(target.displayLabelZh)」完成 → 恢復 V3 駕駛任務")
                        self.startAI(skipPauseToPlan: true, preserveIntentStage: true)
                        self.worldModelV3.notifySprayShopMarked(nowTs: stampNow)
                    }
                }
            }
            self.decoder.setAIExtractionEnabled(true)
            guard await self.ensureLocalVLMOnline() else {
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

                let isPersonalOnMapPopup = V3OCRPromptClassifier.isPersonalVehicle(ocrLines)
                if trimmed.contains("噴漆") && looksMapNow && (ocrJoined.contains("沒有興趣") || isPersonalOnMapPopup) && !detectedUnsellableVehicle {
                    detectedUnsellableVehicle = true
                    phase = .closingMap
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

                let ocrCatNow = self.menuShopCatalog.matchCategoryIndex(vlmTitle: "", ocrLines: ocrLines)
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
                    vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: false, reasonZh: "收合圖示列極速步進")
                } else if fastOCRListScroll, let catNow = ocrCatNow {
                    vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: catNow.titleZh, highlightedItem: ocrPack.highlightedItem, reasonZh: "Vision OCR 高速捲動")
                } else if looksMapNow || looksPauseNow || lastActionWasOptions {
                    vlm = await self.queryVLMMapSearchStep(
                        cgImage: cg, target: target, phase: phase, stepIndex: step, ocrLines: ocrLines,
                        useSidebar2x: looksMapNow && (ocrJoined.contains("關閉選單") || !ocrPack.highlightedItem.isEmpty)
                    ) ?? VLMMapSearchStepResult(
                        screenType: looksMapNow ? "map_menu" : "pause_menu",
                        sidebarExpanded: ocrJoined.contains("關閉選單"),
                        categoryTitle: ocrCatNow?.titleZh ?? "",
                        highlightedItem: ocrPack.highlightedItem,
                        reasonZh: "VLM 逾時，以 Vision OCR 輔助"
                    )
                } else {
                    vlm = VLMMapSearchStepResult(screenType: looksPhoneNow ? "phone_menu" : "gameplay", reasonZh: "OCR 確認畫面")
                }

                let dec = VLMMapSearchDecisionEngine.decideNextStep(
                    catalog: self.menuShopCatalog, target: target, vlm: vlm, ocrLines: ocrLines,
                    currentPhase: phase, inRailMode: inRailMode, enteredBranchList: enteredBranchList,
                    waypointPressedCount: waypointPressedCount, autoCloseMap: autoCloseMap,
                    highlightedOCR: ocrPack.highlightedItem,
                    detectedFocusOnRail: fastCollapsedRailStep ? true : ocrPack.focusOnRail,
                    lastKnownRailIndex: lastKnownRailIndex
                )

                let el = ((Date().timeIntervalSinceReferenceDate - t0) * 10.0).rounded() / 10.0
                let shownCat = self.menuShopCatalog.matchCategoryIndex(vlmTitle: vlm.categoryTitle, ocrLines: ocrLines)?.titleZh ?? vlm.categoryTitle
                let shownHL = !ocrPack.highlightedItem.isEmpty ? ocrPack.highlightedItem : vlm.highlightedItem
                let rec = VLMMapSearchStepRecord(
                    id: step, elapsedSec: el, phase: dec.nextPhase.rawValue,
                    screenType: looksMapNow ? "map_menu" : (looksPauseNow ? "pause_menu" : (looksPhoneNow ? "phone_menu" : "gameplay")),
                    categoryTitle: shownCat, highlightedItem: shownHL,
                    action: dec.action, reasonZh: dec.reasonZh, latencyMs: vlm.latencyMs
                )
                self.mapSearchState.steps.append(rec)
                if self.mapSearchState.steps.count > 40 { self.mapSearchState.steps.removeFirst() }
                self.mapSearchState.lastVLMObservation = "[\(rec.screenType)] 分類=\(shownCat.isEmpty ? "-" : shownCat) 反白=\(shownHL.isEmpty ? "-" : shownHL)"
                self.mapSearchState.lastAction = dec.action
                self.mapSearchState.phase = dec.nextPhase.rawValue
                self.mapSearchState.phaseZh = dec.nextPhase.labelZh
                if vlm.waypointConfirmed || ocrJoined.contains("移除目的地") {
                    self.mapSearchState.waypointConfirmed = true
                }
                self.appendTimeline(source: "🗺️ VLM搜尋#\(step)", detail: "\(dec.action.uppercased())｜\(dec.reasonZh)")

                if dec.done {
                    self.mapSearchState.waypointConfirmed = dec.succeeded || self.mapSearchState.waypointConfirmed
                    self.mapSearchState.resultSummary = dec.reasonZh
                    return
                }
                phase = dec.nextPhase
                inRailMode = dec.inRailMode
                enteredBranchList = dec.enteredBranchList
                lastKnownRailIndex = dec.updatedRailIndex
                if dec.action == "cross" && dec.nextPhase == .verifyingWaypoint { waypointPressedCount += 1 }
                if dec.action != "wait" && dec.action != "none" {
                    let holdDur: Double = (dec.action == "options") ? 0.36 : ((dec.action == "cross" || dec.action == "circle") ? 0.24 : 0.18)
                    self.pressManual(dec.action, duration: holdDur)
                }
                lastActionWasOptions = (dec.action == "options")
                let settleNs: UInt64 = fastCollapsedRailStep ? 450_000_000 : (fastOCRListScroll ? 550_000_000 : ((dec.action == "options" || dec.action == "cross" || dec.action == "circle") ? 1_450_000_000 : 900_000_000))
                try? await Task.sleep(nanoseconds: settleNs)
            }
            self.mapSearchState.phase = VLMMapSearchPhase.failed.rawValue
            self.mapSearchState.phaseZh = VLMMapSearchPhase.failed.labelZh
            self.mapSearchState.resultSummary = "⚠️ 達上限步數尚未完成標記"
        }
    }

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

        mapSearchTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.mapSearchState.isRunning = false
                self.mapSearchTask = nil
            }
            self.decoder.setAIExtractionEnabled(true)
            guard await self.ensureLocalVLMOnline() else {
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

            for _ in 0..<3 {
                if let cgCur = await self.captureCrispMenuCGImage() {
                    let ocr = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cgCur).lines }.value
                    let joined = ocr.joined(separator: " ")
                    if joined.contains("設定目的地") || joined.contains("移除目的地") || joined.contains("關閉選單") { break }
                    if ["地圖", "遊戲", "商店", "協助", "攝影工坊", "設定"].filter({ joined.contains($0) }).count >= 2 { break }
                }
                self.pressManual("options", duration: 0.36)
                try? await Task.sleep(nanoseconds: 1_550_000_000)
            }
            self.pressManual("cross", duration: 0.24)
            try? await Task.sleep(nanoseconds: 1_650_000_000)
            self.pressManual("dpad_right", duration: 0.18)
            try? await Task.sleep(nanoseconds: 1_050_000_000)
            self.pressManual("dpad_left", duration: 0.18)
            try? await Task.sleep(nanoseconds: 900_000_000)

            var visitedCats = Set<Int>()
            for idx in 0..<9 {
                if Task.isCancelled { return }
                if let cg = await self.captureCrispMenuCGImage() {
                    let ocrPack = await Task.detached { NativePS5StudioModel.recognizeMenuOCRAndHighlight(cgImage: cg) }.value
                    let ext = await self.queryVLMExtractCatalog(
                        cgImage: cg, contextHint: "GTA 6 大地圖左側 9 大分類清單（第 \(idx + 1)/9 類）",
                        ocrLines: ocrPack.lines, useSidebar2x: true
                    )
                    let matched = self.menuShopCatalog.matchCategoryIndex(vlmTitle: ext?.categoryTitle ?? "", ocrLines: ocrPack.lines)
                    let catIdx = matched?.index ?? idx
                    let catTitle = matched?.titleZh ?? (ext?.categoryTitle ?? "分類\(idx)")
                    visitedCats.insert(catIdx)
                    let cropName = "cat_\(catIdx)_\(catTitle).png"
                    let saved = await Task.detached { NativePS5StudioModel.saveSidebarIconCrop(cgImage: cg, to: iconsDir.appendingPathComponent(cropName)) }.value
                    if let ext {
                        totalMerged += self.menuShopCatalog.mergeVLMExtraction(
                            ext, ocrLines: ocrPack.lines,
                            iconCropPath: saved ? "data/shop_icons/\(cropName)" : "",
                            vlmModel: activeModel
                        )
                    }
                    stepNum += 1
                    self.mapSearchState.stepCount = stepNum
                    let el = ((Date().timeIntervalSinceReferenceDate - t0) * 10.0).rounded() / 10.0
                    self.mapSearchState.steps.append(VLMMapSearchStepRecord(
                        id: stepNum, elapsedSec: el, phase: "catalog_scan", screenType: "map_menu",
                        categoryTitle: catTitle, highlightedItem: ocrPack.highlightedItem,
                        action: idx < 8 ? "dpad_down" : "circle",
                        reasonZh: "VLM 建檔「\(catTitle)」(\(ext?.items.count ?? 0)項)", latencyMs: ext?.latencyMs ?? 0
                    ))
                }
                if idx < 8 {
                    self.pressManual("dpad_down", duration: 0.18)
                    try? await Task.sleep(nanoseconds: 900_000_000)
                }
            }
            try? self.menuShopCatalog.save(to: self.menuCatalogFileURL)
            self.pressManual("circle", duration: 0.24)
            try? await Task.sleep(nanoseconds: 1_100_000_000)
            self.pressManual("circle", duration: 0.24)
            self.mapSearchState.phase = VLMMapSearchPhase.succeeded.rawValue
            self.mapSearchState.phaseZh = "✅ 圖鑑建檔完成"
            self.mapSearchState.resultSummary = "✅ 已掃描 \(visitedCats.count)/9 大分類、更新 \(totalMerged) 筆（共 \(self.menuShopCatalog.totalShopEntries) 筆）"
        }
    }
}
