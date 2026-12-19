import AppKit
import SwiftUI
import Combine

/// Captures trackpad pinch (`magnify`) and scroll-wheel zoom over the Decision Tree canvas cleanly on macOS.
private struct GraphZoomEventCatcher: NSViewRepresentable {
    var onZoom: (_ factor: CGFloat, _ anchorPoint: CGPoint) -> Void

    func makeNSView(context: Context) -> MonitorView {
        let v = MonitorView()
        v.onZoom = onZoom
        return v
    }

    func updateNSView(_ nsView: MonitorView, context: Context) {
        nsView.onZoom = onZoom
    }

    final class MonitorView: NSView {
        var onZoom: ((_ factor: CGFloat, _ anchorPoint: CGPoint) -> Void)?
        private var magnifyMonitor: Any?
        private var scrollMonitor: Any?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            removeMonitors()
            guard window != nil else { return }

            magnifyMonitor = NSEvent.addLocalMonitorForEvents(matching: .magnify) { [weak self] event in
                guard let self, let win = self.window, event.window === win else { return event }
                let localPt = self.convert(event.locationInWindow, from: nil)
                guard self.bounds.contains(localPt) else { return event }
                let flipped = CGPoint(x: localPt.x, y: self.bounds.height - localPt.y)
                let factor = CGFloat(exp(Double(event.magnification) * 1.35))
                self.onZoom?(factor, flipped)
                return nil
            }

            scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                guard let self, let win = self.window, event.window === win else { return event }
                let localPt = self.convert(event.locationInWindow, from: nil)
                guard self.bounds.contains(localPt) else { return event }
                let dy = Double(event.scrollingDeltaY)
                guard abs(dy) > 0.25 else { return event }
                let flipped = CGPoint(x: localPt.x, y: self.bounds.height - localPt.y)
                let step = event.hasPreciseScrollingDeltas ? 0.004 : 0.06
                let clampedDy = max(-80.0, min(80.0, dy))
                let factor = CGFloat(exp(clampedDy * step))
                self.onZoom?(factor, flipped)
                return nil
            }
        }

        private func removeMonitors() {
            if let m = magnifyMonitor { NSEvent.removeMonitor(m); magnifyMonitor = nil }
            if let m = scrollMonitor { NSEvent.removeMonitor(m); scrollMonitor = nil }
        }

        override func viewWillMove(toWindow newWindow: NSWindow?) {
            if newWindow == nil { removeMonitors() }
            super.viewWillMove(toWindow: newWindow)
        }

        deinit { removeMonitors() }
    }
}

/// 5-Stage Hierarchical ComfyUI-Style Live Decision Node Graph for PS5 AI Studio.
///
/// Strict Left -> Right Architecture:
///   Stage 01: 感知輸入 (Perception — ANE/CPU)         — 6 nodes (H.264, Swift S0, DepthV2, YOLO11n, HUD, Audio)
///   Stage 02: 快迴圈語意融合 (Fast S1 Semantic)       — 4 nodes (Jev d1-omni, S0+YOLO+Jev Judge, QTE, Watchdog)
///   Stage 03: 即時路由與執行分支 (Routing & Branches) — 10 nodes (Utility FSM, Adaptive Hz, + 8 Execution Branches)
///   Stage 04: 安全仲裁與輸出 (Arbiter & 60Hz Pad)     — 6 nodes (Arbiter, R2/L2/R1 Gate, L-Stick, R-Stick, Triggers, Buttons)
///   Stage 05: 超慢脫鉤戰略層 (Decoupled 0.05-0.1Hz)   — 3 nodes (Local VLM, System 2, Cloud S3 — async, off fast path)
///
/// Visual Rules:
/// - Inactive nodes stay dim (0.45 opacity); only active nodes illuminate and glow.
/// - Stage 05 uses distinct dashed purple decoupled styling to show async super-slow execution.
/// - Every node displays live `Hz • N次` from `model.computeProfiler.blockStat(id)`.
/// - Bézier wires are ONLY rendered when live data is genuinely flowing.
/// - Clicking any node expands a 2-column Input | Output inspector drawer underneath.
struct JevDecisionFlowGraphView: View {
    let model: NativePS5StudioModel
    var inspectorOnly: Bool = false
    var fillHeight: Bool = false
    @State private var zoomScale: CGFloat = 0.85
    @State private var panOffset: CGSize = .zero
    @State private var panStartOffset: CGSize? = nil
    @State private var isPanning: Bool = false
    @State private var refreshTick: UInt64 = 0

    private static let nodeSelectionChanged = Notification.Name("ps5.decisionNodeSelectionChanged")
    private let refreshTimer = Timer.publish(every: 0.5, on: .main, in: .common).autoconnect()

    private var selectedNode: NodeID? {
        get { model.selectedDecisionNodeID.flatMap(NodeID.init(rawValue:)) }
    }

    private func setSelectedNode(_ id: NodeID?) {
        model.selectedDecisionNodeID = id?.rawValue
        refreshTick &+= 1
        NotificationCenter.default.post(name: Self.nodeSelectionChanged, object: nil)
    }

    // MARK: - 29 Nodes across 5 Hierarchical Stages (OCR Removed)

    private enum NodeID: String, CaseIterable, Identifiable {
        // Stage 01 (Col 0): Perception — 6 nodes
        case video, swiftS0, depth3d, yolo, hud, audio
        // Stage 02 (Col 1): Fast S1 Semantic Fusion — 4 nodes
        case jevFast, s0Judge, qteReflex, watchdog
        // Stage 03 (Col 2): Routing & Execution Branches — 10 nodes
        case utilityFSM, hzScheduler
        case brHuman, brReflex, brDriving, brOnFoot, brCombat, brWanted, brMenu, brCutscene
        // Stage 04 (Col 3): Arbiter & DualSense 60Hz Outputs — 6 nodes
        case arbiter, r2Gate, outLStick, outRStick, outTriggers, outButtons
        // Stage 05 (Col 4): Decoupled Super-Slow Strategic Layer — 3 nodes
        case localVLM, system2, cloudBrain

        var id: String { rawValue }

        /// Permanent English + 2-digit identifier for fast discussion & debugging (e.g. IN01, CV04, S002, FM01, KY03).
        var shortCode: String {
            switch self {
            // Stage 01 Input
            case .video: return "IN01"
            case .audio: return "IN02"
            case .brHuman: return "IN03"
            // Stage 02 ML / CV
            case .depth3d: return "CV01"
            case .yolo: return "CV02"
            case .hud: return "CV03"
            case .localVLM: return "CV04"
            // Stage 03 S2 / S1
            case .system2: return "AI01"
            case .cloudBrain: return "AI02"
            case .jevFast: return "AI03"
            case .watchdog: return "AI04"
            // Stage 04 S0
            case .swiftS0: return "S001"
            case .s0Judge: return "S002"
            case .qteReflex: return "S003"
            case .hzScheduler: return "S004"
            // Stage 05 FSM
            case .utilityFSM: return "FM00"
            case .brReflex: return "FM01"
            case .brDriving: return "FM02"
            case .brOnFoot: return "FM03"
            case .brCombat: return "FM04"
            case .brWanted: return "FM05"
            case .brMenu: return "FM06"
            case .brCutscene: return "FM07"
            // Stage 06 Key
            case .arbiter: return "KY01"
            case .r2Gate: return "KY02"
            case .outLStick: return "KY03"
            case .outRStick: return "KY04"
            case .outTriggers: return "KY05"
            case .outButtons: return "KY06"
            }
        }

        var displayLabel: String {
            switch self {
            case .video: return "H.264 視訊流"
            case .audio: return "3類環境音訊"
            case .brHuman: return "實體手把 P0"
            case .depth3d: return "DepthV2"
            case .yolo: return "YOLO11n"
            case .hud: return "HUD / 通緝"
            case .localVLM: return "本地 VLM"
            case .system2: return "System 2 目標"
            case .cloudBrain: return "雲端稽核 S3"
            case .jevFast: return "本地 Jev S1"
            case .watchdog: return "卡死看門狗"
            case .swiftS0: return "Swift S0"
            case .s0Judge: return "S0+YOLO+Jev 融合"
            case .qteReflex: return "QTE 反射"
            case .hzScheduler: return "動態頻率調度"
            case .utilityFSM: return "情境路由 FSM"
            case .brReflex: return "反射中斷"
            case .brDriving: return "駕駛控車"
            case .brOnFoot: return "步行探索"
            case .brCombat: return "戰鬥交火"
            case .brWanted: return "警星逃逸"
            case .brMenu: return "VLM 選單導航"
            case .brCutscene: return "劇情過場"
            case .arbiter: return "安全仲裁層"
            case .r2Gate: return "R2/L2 安全閘"
            case .outLStick: return "左搖桿"
            case .outRStick: return "右搖桿"
            case .outTriggers: return "板機"
            case .outButtons: return "DualSense 按鍵"
            }
        }

        var statBlockID: String {
            switch self {
            case .video: return "video"
            case .swiftS0: return "swiftS0"
            case .depth3d: return "depth3d"
            case .yolo: return "yolo"
            case .hud: return "hud"
            case .audio: return "audio"
            case .jevFast: return "jevFast"
            case .s0Judge: return "s0Judge"
            case .qteReflex: return "qte"
            case .watchdog: return "watchdog"
            case .utilityFSM: return "fsm"
            case .hzScheduler: return "hz"
            case .brHuman: return "br_human"
            case .brReflex: return "br_reflex"
            case .brDriving: return "br_driving"
            case .brOnFoot: return "br_onfoot"
            case .brCombat: return "br_combat"
            case .brWanted: return "br_wanted"
            case .brMenu: return "br_menu"
            case .brCutscene: return "br_cutscene"
            case .arbiter: return "arbiter"
            case .r2Gate: return "r2Gate"
            case .outLStick: return "out_lstick"
            case .outRStick: return "out_rstick"
            case .outTriggers: return "out_triggers"
            case .outButtons: return "out_buttons"
            case .localVLM: return "localVLM"
            case .system2: return "system2"
            case .cloudBrain: return "cloudS3"
            }
        }
    }

    private struct StageSpec {
        let col: Int
        let index: String
        let title: String
        let subtitle: String
        let icon: String
        let tint: Color
        let rowCount: Int
        let isDecoupled: Bool
    }

    private struct NodeSpec {
        let id: NodeID
        let col: Int
        let row: Int
        let title: String
        let icon: String
        let badge: String
        let line1: String
        let line2: String
        let statText: String
        let tint: Color
        let active: Bool
        let isDecoupled: Bool
        let progressBarValue: Double? // Optional 0...1 inline progress bar (used by System 2)
    }

    private struct WireSpec {
        let from: NodeID
        let to: NodeID
        let color: Color
        let active: Bool
        let gutterIndex: Int // Used for same-column clean left-gutter bus routing
    }

    private let stages: [StageSpec] = [
        StageSpec(col: 0, index: "01", title: "Input 輸入", subtitle: "Video / Audio / Pad", icon: "tray.and.arrow.down.fill", tint: .cyan, rowCount: 3, isDecoupled: false),
        StageSpec(col: 1, index: "02", title: "ML / CV 感知", subtitle: "0.1–15Hz ANE/VLM", icon: "eye.fill", tint: .teal, rowCount: 4, isDecoupled: false),
        StageSpec(col: 2, index: "03", title: "S2 / S1 大腦", subtitle: "0.1–5Hz 戰略與語意", icon: "brain.head.profile", tint: .purple, rowCount: 4, isDecoupled: true),
        StageSpec(col: 3, index: "04", title: "S0 極速核", subtitle: "30–60Hz 融合反射", icon: "bolt.fill", tint: .mint, rowCount: 4, isDecoupled: false),
        StageSpec(col: 4, index: "05", title: "FSM 分支", subtitle: "10–60Hz 情境決策", icon: "arrow.triangle.branch", tint: .orange, rowCount: 8, isDecoupled: false),
        StageSpec(col: 5, index: "06", title: "Key 輸出", subtitle: "60Hz 仲裁與手把", icon: "gamecontroller.fill", tint: .green, rowCount: 6, isDecoupled: false),
    ]

    // MARK: - Layout Geometry (Vertically Centered Columns)

    private let nodeW: CGFloat = 192
    private let nodeH: CGFloat = 74
    private let colGap: CGFloat = 96
    private let defaultRowGap: CGFloat = 18
    private let stageSparseRowGap: CGFloat = 34
    private let stageInputRowGap: CGFloat = 44
    private let headerH: CGFloat = 40
    private let headerGap: CGFloat = 16
    private let padX: CGFloat = 48
    private let padY: CGFloat = 36

    private let cardSurface = Color(red: 16.0 / 255.0, green: 22.0 / 255.0, blue: 36.0 / 255.0) // #101624
    private let canvasSurface = Color(red: 9.0 / 255.0, green: 13.0 / 255.0, blue: 22.0 / 255.0)
    private let outerSurface = Color(red: 12.0 / 255.0, green: 17.0 / 255.0, blue: 28.0 / 255.0)

    private var nodesAreaH: CGFloat {
        8 * nodeH + 7 * defaultRowGap
    }

    private var canvasW: CGFloat {
        padX * 2 + CGFloat(stages.count) * nodeW + CGFloat(stages.count - 1) * colGap
    }

    private var canvasH: CGFloat {
        padY * 2 + headerH + headerGap + nodesAreaH
    }

    private func columnX(_ col: Int) -> CGFloat {
        padX + CGFloat(col) * (nodeW + colGap)
    }

    private func rowGap(for col: Int) -> CGFloat {
        if col == 0 { return stageInputRowGap }
        if col == 1 || col == 2 || col == 3 { return stageSparseRowGap }
        return defaultRowGap
    }

    private func nodeOrigin(col: Int, row: Int) -> CGPoint {
        let count = stages[col].rowCount
        let gap = rowGap(for: col)
        let colContentH = CGFloat(count) * nodeH + CGFloat(max(0, count - 1)) * gap
        let topY = padY + headerH + headerGap + (nodesAreaH - colContentH) * 0.5
        return CGPoint(
            x: columnX(col),
            y: topY + CGFloat(row) * (nodeH + gap)
        )
    }

    private func inputSocket(for spec: NodeSpec) -> CGPoint {
        let o = nodeOrigin(col: spec.col, row: spec.row)
        return CGPoint(x: o.x, y: o.y + nodeH * 0.5)
    }

    private func outputSocket(for spec: NodeSpec) -> CGPoint {
        let o = nodeOrigin(col: spec.col, row: spec.row)
        return CGPoint(x: o.x + nodeW, y: o.y + nodeH * 0.5)
    }

    // MARK: - Live Activity States

    private var activeBranch: AgentBranch {
        if model.isHumanTakingOver { return .humanTakeover }
        if model.isQTEActive || model.isWatchdogUnstuckActive { return .reflexInterrupt }
        if model.activeRoute == "escalate_cloud" { return .cloudEscalation }
        return model.activeBranch
    }

    private func polarStickSummary(x: Double, y: Double) -> (arrow: String, deg: Int, r: Double) {
        let r = min(1.0, hypot(x, y))
        guard r >= 0.03 else { return ("•", 0, 0.0) }
        // Compass convention: 0° = Forward (y = -1), +90° = Right (x = +1), -90° = Left (x = -1), ±180° = Back (y = +1)
        let deg = Int((atan2(x, -y) * 180.0 / .pi).rounded())
        let arrow: String
        switch deg {
        case -22...22: arrow = "↑"
        case 23...67: arrow = "↗"
        case 68...112: arrow = "→"
        case 113...157: arrow = "↘"
        case -67 ... -23: arrow = "↖"
        case -112 ... -68: arrow = "←"
        case -157 ... -113: arrow = "↙"
        default: arrow = "↓"
        }
        return (arrow, deg, r)
    }

    private func formatPolarStick(x: Double, y: Double) -> String {
        let p = polarStickSummary(x: x, y: y)
        return String(format: "%@ %+d°  r=%.2f", p.arrow, p.deg, p.r)
    }

    private func liveHz(_ blockID: String) -> Double {
        model.computeProfiler.blockStat(blockID).hz
    }

    private var isVideoActive: Bool { model.isConnected && model.streamFPS > 0 }
    private var isS0Active: Bool {
        isVideoActive && (liveHz("swiftS0") > 0)
    }
    private var isHumanDirectActive: Bool {
        model.physicalControllerConnected && model.isHumanTakingOver
    }
    private var isDepthActive: Bool { isVideoActive && liveHz("depth3d") > 0 }
    private var isYoloActive: Bool { isVideoActive && liveHz("yolo") > 0 }
    private var isHUDActive: Bool {
        isVideoActive && model.moduleToggles.enableOCRHudCV && liveHz("hud") > 0
    }
    private var isAudioActive: Bool {
        model.isConnected && model.isAudioEnabled && model.moduleToggles.enableAcousticClassifier
            && (liveHz("audio") > 0 || model.acousticAlert.gunshotDetected || model.acousticAlert.sirenDetected || model.acousticAlert.voiceDetected)
    }

    private var isVLMActive: Bool {
        model.shouldRunLocalMetaVLM && model.isAIRunning && model.moduleToggles.enableLocalS2VLM
            && (liveHz("localVLM") > 0
                || model.localMetaVLMStatus.contains("推理")
                || model.localMetaVLMStatus.contains("就緒")
                || !model.localMetaObservation.isEmpty)
    }

    private var isSystem2Active: Bool {
        model.isAIRunning && (liveHz("system2") > 0 || (isVLMActive && model.system2State.status != "idle"))
    }

    private var isCloudActive: Bool {
        model.activeRoute == "escalate_cloud"
            || (model.enginePreset.allowsCloud && model.isAIRunning && liveHz("cloudS3") > 0)
    }

    private var isRouterActive: Bool {
        isVideoActive && !isHumanDirectActive && model.isAIRunning
            && (liveHz("fsm") > 0 || liveHz("arbiter") > 0 || model.isQTEActive || model.isWatchdogUnstuckActive)
    }

    private var isJevActive: Bool {
        model.isAIRunning && model.model != "swift-system0-60hz" && !model.isHumanTakingOver && !model.isQTEActive && liveHz("jevFast") > 0
    }

    private var hasLStickAction: Bool {
        (isRouterActive || isHumanDirectActive) && (abs(model.leftStickX) > 0.031 || abs(model.leftStickY) > 0.031 || abs(model.lastAppliedLX) > 1000)
    }

    private var hasRStickAction: Bool {
        (isRouterActive || isHumanDirectActive) && (abs(model.rightStickX) > 0.031 || abs(model.rightStickY) > 0.031)
    }

    private var hasTriggerAction: Bool {
        (isRouterActive || isHumanDirectActive) && (model.lastAppliedR2 > 5 || model.lastAppliedL2 > 5)
    }

    private var hasButtonAction: Bool {
        (isRouterActive || isHumanDirectActive) && !model.activeKeys.isEmpty
    }

    private var hasAnyAction: Bool {
        hasLStickAction || hasRStickAction || hasTriggerAction || hasButtonAction
    }

    private var activeBranchNodeID: NodeID {
        switch activeBranch {
        case .humanTakeover: return .brHuman
        case .reflexInterrupt: return .brReflex
        case .driving: return .brDriving
        case .onFootCV: return .brOnFoot
        case .combat: return .brCombat
        case .wantedEvasion: return .brWanted
        case .menuOCR: return .brMenu
        case .cutsceneDialogue: return .brCutscene
        case .cloudEscalation: return model.isConfirmedDriving ? .brDriving : .brOnFoot
        }
    }

    private func system2StatusTint(_ status: String, stuckScore: Double) -> Color {
        switch status {
        case "completed": return .mint
        case "progressing": return .indigo
        case "slow_progress": return .yellow
        case "stuck_loop", "blocked": return .red
        default: return stuckScore >= 0.65 ? .orange : .purple
        }
    }

    private func system2StatusLabel(_ status: String) -> String {
        switch status {
        case "progressing": return "推進中"
        case "slow_progress": return "緩慢推進"
        case "stuck_loop": return "卡住循環"
        case "blocked": return "受阻"
        case "completed": return "目標達成"
        default: return "待命"
        }
    }

    // MARK: - Block Stats Helper

    private func formatBlockStat(for id: NodeID, active: Bool) -> String {
        let stat = model.computeProfiler.blockStat(id.statBlockID)
        if !active && stat.hz == 0 {
            return stat.count > 0 ? "待機 • \(stat.count)次" : "待機"
        }
        let hzText: String
        if stat.hz >= 1.0 {
            hzText = String(format: "%.1fHz", stat.hz)
        } else if stat.hz > 0 {
            hzText = String(format: "%.2fHz", stat.hz)
        } else {
            hzText = "0.0Hz"
        }
        return "\(hzText) • \(stat.count)次"
    }

    private func makeNode(
        id: NodeID,
        col: Int,
        row: Int,
        title: String,
        icon: String,
        badge: String,
        line1: String,
        line2: String,
        tint: Color,
        active: Bool,
        isDecoupled: Bool = false,
        progressBarValue: Double? = nil
    ) -> NodeSpec {
        NodeSpec(
            id: id,
            col: col,
            row: row,
            title: title,
            icon: icon,
            badge: badge,
            line1: line1,
            line2: line2,
            statText: formatBlockStat(for: id, active: active),
            tint: tint,
            active: active,
            isDecoupled: isDecoupled,
            progressBarValue: progressBarValue
        )
    }

    // MARK: - Build 29 Nodes (Modular per-stage builders for fast Swift 6.2 type-checking)

    private func buildNodes() -> [NodeSpec] {
        buildStage1InputNodes()
            + buildStage2MLCVNodes()
            + buildStage3S2S1Nodes()
            + buildStage4S0Nodes()
            + buildStage5FSMNodes()
            + buildStage6KeyNodes()
    }

    /// Stage 01 (Col 0): Raw Inputs — Video, Audio, Physical Controller
    private func buildStage1InputNodes() -> [NodeSpec] {
        return [
            makeNode(
                id: .video, col: 0, row: 0,
                title: "H.264 視訊流", icon: "video.fill",
                badge: "\(model.streamFPS)fps",
                line1: "\(model.videoResolution) Zero-Copy",
                line2: model.isConnected ? "VideoToolbox GPU 解碼" : "串流未連線",
                tint: .cyan, active: isVideoActive
            ),
            makeNode(
                id: .audio, col: 0, row: 1,
                title: "3類環境音訊", icon: "waveform",
                badge: model.isAudioEnabled ? "ON" : "MUTE",
                line1: model.acousticAlert.summaryZh,
                line2: model.acousticAlert.gunshotDetected ? "槍聲方向 \(model.acousticAlert.direction)" : "背景聲學平靜",
                tint: model.acousticAlert.gunshotDetected ? .red : .blue, active: isAudioActive
            ),
            makeNode(
                id: .brHuman, col: 0, row: 2,
                title: "實體手把 (P0)", icon: "gamecontroller.fill",
                badge: isHumanDirectActive ? "直通中" : (model.physicalControllerConnected ? "連線" : "離線"),
                line1: model.physicalControllerConnected ? "DualSense 已連線" : "未連接實體手把",
                line2: isHumanDirectActive ? "跳過 AI 直通手把輸出" : "待機中",
                tint: .pink, active: isHumanDirectActive
            ),
        ]
    }

    /// Stage 02 (Col 1): ML / CV Perception — DepthV2, YOLO11n, HUD, Local VLM
    private func buildStage2MLCVNodes() -> [NodeSpec] {
        let b = model.perceptionBudget
        let hpText = model.hudHealthBars >= 0
            ? "HP \(model.hudHealthBars)/\(model.hudHealthMaxBars)格(\(String(format: "%.1f", max(0, model.hudHealthBarsFloat))))\(model.hudHealthCritical ? "!" : "")"
            : "HP 滿(隱藏)"
        return [
            makeNode(
                id: .depth3d, col: 1, row: 0,
                title: "DepthV2", icon: "cube.transparent",
                badge: b.enableDepth ? "\(Int(b.depthHz))Hz" : "OFF",
                line1: String(format: "L%.1f  C%.1f  R%.1f", model.lastANE.depthLeftOpen, model.lastANE.depthCenterOpen, model.lastANE.depthRightOpen),
                line2: model.lastANE.frontCollisionRisk ? "前方防撞預警" : "前方通路開闊",
                tint: .teal, active: isDepthActive
            ),
            makeNode(
                id: .yolo, col: 1, row: 1,
                title: "YOLO11n", icon: "viewfinder",
                badge: b.enableYOLO ? "\(Int(b.yoloHz))Hz" : "OFF",
                line1: "物件 \(model.lastANE.detectedObjects.count) • \(model.lastANE.objectLatencyMs)ms",
                line2: "CV \(model.lastANE.cvMode) • 主角 \(model.lastANE.characterDetected ? "Y" : "N")",
                tint: .orange, active: isYoloActive
            ),
            makeNode(
                id: .hud, col: 1, row: 2,
                title: "HUD / 通緝 / 提示", icon: "heart.text.square.fill",
                badge: model.screenHUDState.hasUrgentPrompt ? "⚡\(model.screenHUDState.centerPromptButton.uppercased())" : "★\(model.hudWantedStars)",
                line1: "\(hpText) • 提示 \(model.screenHUDState.centerPromptButton)",
                line2: "邊緣威脅 \(model.hudEdgeThreat)",
                tint: model.screenHUDState.hasUrgentPrompt ? .red : (model.hudWantedStars > 0 ? .yellow : .green),
                active: isHUDActive || model.screenHUDState.hasUrgentPrompt
            ),
            makeNode(
                id: .localVLM, col: 1, row: 3,
                title: "本地 VLM (純描述)", icon: "sparkles.rectangle.stack",
                badge: model.localMetaSceneState == "unknown" ? "384px" : model.localMetaSceneState,
                line1: "純看圖無目標污染 • \(Int(model.localMetaLatencyMs))ms",
                line2: model.localMetaObservation.isEmpty ? model.localMetaVLMStatus : String(model.localMetaObservation.prefix(20)),
                tint: .purple, active: isVLMActive, isDecoupled: true
            ),
        ]
    }

    /// Stage 03 (Col 2): S2 / S1 — Strategic & Semantic Brains
    private func buildStage3S2S1Nodes() -> [NodeSpec] {
        let s2 = model.system2State
        let s2Tint = system2StatusTint(s2.status, stuckScore: s2.stuckScore)
        let s2Line2: String = {
            if !s2.stuckDiagnosis.isEmpty && s2.stuckScore >= 0.5 {
                return String(s2.stuckDiagnosis.prefix(20))
            }
            if !s2.distanceAssessment.isEmpty {
                return String(s2.distanceAssessment.prefix(20))
            }
            return isSystem2Active ? system2StatusLabel(s2.status) : "待命 • 10-20s 異步思考"
        }()
        let progressVal: Double? = isSystem2Active ? Double(max(0, min(100, s2.goalProgressPct))) / 100.0 : nil
        let jevLine1 = model.lastJev.map { "\($0.targetFSMChoice) • \($0.microGoalLabelZh.prefix(12))" } ?? "制式微目標待命"
        return [
            makeNode(
                id: .system2, col: 2, row: 0,
                title: "Before/After 閉環", icon: "brain.head.profile",
                badge: model.committedMacroState.fsm,
                line1: model.latestTransitionSummary.isEmpty ? "t → t+k 反思收集待命" : String(model.latestTransitionSummary.prefix(20)),
                line2: s2Line2,
                tint: s2Tint, active: isSystem2Active, isDecoupled: true,
                progressBarValue: progressVal
            ),
            makeNode(
                id: .cloudBrain, col: 2, row: 1,
                title: "雲端反思 (S2/S3)", icon: "icloud.and.arrow.up",
                badge: !model.moduleToggles.enableCloudS3Auditor ? "已關閉" : (model.activeRoute == "escalate_cloud" ? "SOS" : "\(model.cloudDebugHistory.count)"),
                line1: (model.enginePreset.allowsCloud && model.moduleToggles.enableCloudS3Auditor) ? "吃 Before/After 回授 Jev" : "已永久關閉（選項裁剪）",
                line2: model.lastMetaHandling.isEmpty ? "異步反思待命" : String(model.lastMetaHandling.prefix(20)),
                tint: .indigo, active: isCloudActive && model.moduleToggles.enableCloudS3Auditor, isDecoupled: true
            ),
            makeNode(
                id: .jevFast, col: 2, row: 2,
                title: "本地 Jev (總指揮)", icon: "hare.fill",
                badge: !model.moduleToggles.enableLocalS1Jev ? "已關閉" : "\(model.slowLoopLatencyMs)ms",
                line1: jevLine1,
                line2: "啟用 \(model.moduleToggles.enabledFSMNames.count) 狀態機（動態裁剪）",
                tint: .blue, active: isJevActive && model.moduleToggles.enableLocalS1Jev
            ),
            makeNode(
                id: .watchdog, col: 2, row: 3,
                title: "卡死看門狗", icon: "exclamationmark.triangle.fill",
                badge: model.isWatchdogUnstuckActive ? "STUCK" : "OK",
                line1: String(format: "靜止 %.1fs", model.stuckLowDiffSeconds),
                line2: model.watchdogMessage.isEmpty ? "畫面動態正常" : String(model.watchdogMessage.prefix(18)),
                tint: .orange, active: model.isWatchdogUnstuckActive
            ),
        ]
    }

    /// Stage 04 (Col 3): S0 — 60Hz Ultra-Fast Reflex, Fusion & Hz Budget
    private func buildStage4S0Nodes() -> [NodeSpec] {
        let b = model.perceptionBudget
        return [
            makeNode(
                id: .swiftS0, col: 3, row: 0,
                title: "Swift S0", icon: "map.fill",
                badge: model.swiftS0ExtractMicros > 0 ? String(format: "%.0fµs", model.swiftS0ExtractMicros) : "0µs",
                line1: model.minimapHasDestination ? "📍 \(model.minimapDestSummary)" : "無導航目標",
                line2: "60Hz 零拷貝純像素控制",
                tint: .mint, active: isS0Active
            ),
            makeNode(
                id: .s0Judge, col: 3, row: 1,
                title: "S0+YOLO+Jev 融合", icon: "cpu",
                badge: "\(Int(model.swiftS0ModeConf * 100))%",
                line1: "判定 \(model.swiftS0Mode)",
                line2: String(format: "推論 %.0fµs • 3類融合", model.swiftS0InferMicros),
                tint: .mint, active: isS0Active && isRouterActive
            ),
            makeNode(
                id: .qteReflex, col: 3, row: 2,
                title: "QTE 反射", icon: "bolt.shield.fill",
                badge: model.isQTEActive ? "FIRE" : "IDLE",
                line1: "類型 \(model.activeQTEType)",
                line2: "60Hz 零延遲搶佔",
                tint: .red, active: model.isQTEActive
            ),
            makeNode(
                id: .hzScheduler, col: 3, row: 3,
                title: "動態頻率調度", icon: "speedometer",
                badge: "\(Int(b.targetHz))Hz",
                line1: b.tier.badgeText,
                line2: String(b.reason.prefix(18)),
                tint: .cyan, active: isVideoActive && isRouterActive
            ),
        ]
    }

    /// Stage 05 (Col 4): FSM — Utility Router & Execution Branches
    private func buildStage5FSMNodes() -> [NodeSpec] {
        let p = model.parallelSnapshot
        let tg = model.moduleToggles
        let cm = model.committedMacroState
        return [
            makeNode(
                id: .utilityFSM, col: 4, row: 0,
                title: "S0 鎖定狀態機", icon: "arrow.triangle.branch",
                badge: "T\(p.transitionCount)",
                line1: "鎖定 \(cm.fsm) [\(cm.source)]",
                line2: cm.microGoalLabelZh.isEmpty ? "VLM主控 + E0~E3插隊" : String(cm.microGoalLabelZh.prefix(18)),
                tint: .yellow, active: isRouterActive
            ),
            makeNode(
                id: .brReflex, col: 4, row: 1,
                title: "互動 / QTE", icon: "bolt.fill",
                badge: (tg.enableFSMInteractQTE && tg.enableP1QTE) ? "E1" : "已關閉",
                line1: (tg.enableFSMInteractQTE && tg.enableP1QTE) ? "畫面中間提示 / 勾鎖" : "已永久關閉（從Jev移除）",
                line2: "60Hz 緊急插隊",
                tint: .orange, active: tg.enableFSMInteractQTE && tg.enableP1QTE && isRouterActive && activeBranch == .reflexInterrupt
            ),
            makeNode(
                id: .brDriving, col: 4, row: 2,
                title: "駕駛控車", icon: "car.fill",
                badge: tg.enableFSMDriving ? "15/10Hz" : "已關閉",
                line1: tg.enableFSMDriving ? "LX + R2/L2 + E2急煞" : "已永久關閉（從Jev移除）",
                line2: model.isConfirmedDriving ? "載具已確認" : "載具待確認",
                tint: .cyan, active: tg.enableFSMDriving && isRouterActive && activeBranch == .driving
            ),
            makeNode(
                id: .brOnFoot, col: 4, row: 3,
                title: "步行探索", icon: "figure.walk",
                badge: tg.enableFSMOnFoot ? "5/8Hz" : "已關閉",
                line1: tg.enableFSMOnFoot ? "LY移動 + RX視角" : "已永久關閉（從Jev移除）",
                line2: "強制鎖定禁 R2/L2",
                tint: .green, active: tg.enableFSMOnFoot && isRouterActive && activeBranch == .onFootCV
            ),
            makeNode(
                id: .brCombat, col: 4, row: 4,
                title: "戰鬥交火", icon: "scope",
                badge: tg.enableFSMCombat ? "12Hz" : "已關閉",
                line1: tg.enableFSMCombat ? "L2 瞄準 + R2 射擊" : "已永久關閉（從Jev移除）",
                line2: tg.enableFSMCombat ? "掩體走位閃避" : "可於開關重新啟用",
                tint: .red, active: tg.enableFSMCombat && isRouterActive && activeBranch == .combat
            ),
            makeNode(
                id: .brWanted, col: 4, row: 5,
                title: "警星逃逸", icon: "light.beacon.max.fill",
                badge: tg.enableFSMWantedEvasion ? "12Hz" : "已關閉",
                line1: tg.enableFSMWantedEvasion ? "高速脫離搜索半徑" : "已永久關閉（從Jev移除）",
                line2: tg.enableFSMWantedEvasion ? "通緝等級 ★\(model.hudWantedStars)" : "可於開關重新啟用",
                tint: .yellow, active: tg.enableFSMWantedEvasion && isRouterActive && activeBranch == .wantedEvasion
            ),
            makeNode(
                id: .brMenu, col: 4, row: 6,
                title: "選單 / 地圖", icon: "list.bullet.rectangle.portrait",
                badge: (tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate) ? "0Hz" : "已關閉",
                line1: (tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate) ? "VLM 讀選單 / 設導航" : "已永久關閉（從Jev移除）",
                line2: "Depth/YOLO 0Hz 靜止",
                tint: .purple, active: tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate && isRouterActive && activeBranch == .menuOCR
            ),
            makeNode(
                id: .brCutscene, col: 4, row: 7,
                title: "過場靜音", icon: "film.fill",
                badge: (tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate) ? "0Hz" : "已關閉",
                line1: (tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate) ? "全按鍵強制歸零" : "已永久關閉（從Jev移除）",
                line2: "防誤觸跳過劇情",
                tint: .gray, active: tg.enableFSMMenuCutscene && tg.enableMenuCutsceneGate && isRouterActive && activeBranch == .cutsceneDialogue
            ),
        ]
    }

    /// Stage 06 (Col 5): Key — 60Hz Arbiter, Safety Gate & DualSense Outputs
    private func buildStage6KeyNodes() -> [NodeSpec] {
        let p = model.parallelSnapshot
        return [
            makeNode(
                id: .arbiter, col: 5, row: 0,
                title: "安全仲裁層", icon: "arrow.triangle.merge",
                badge: String(format: "%.0fµs", p.arbiterMicros),
                line1: p.isParallelFused ? "並行融合中" : p.winnerTrack,
                line2: p.emergencyBrakeActive ? "緊急防撞覆寫" : "0.2s 平滑跨軌",
                tint: p.emergencyBrakeActive ? .red : .mint,
                active: isRouterActive && activeBranch != .cutsceneDialogue
            ),
            makeNode(
                id: .r2Gate, col: 5, row: 1,
                title: "R2/L2/R1 安全閘", icon: "lock.shield.fill",
                badge: model.r2GateBlocked ? "BLOCK" : (model.isConfirmedDriving ? "OPEN" : "LOCK"),
                line1: model.isConfirmedDriving ? "載具油門放行" : "步行防誤射保護",
                line2: String(model.r2GateReason.prefix(18)),
                tint: model.r2GateBlocked ? .red : .green,
                active: isRouterActive && model.moduleToggles.enableVehicleSafetyGate && (model.r2GateBlocked || hasTriggerAction)
            ),
            makeNode(
                id: .outLStick, col: 5, row: 2,
                title: "左搖桿 (角度/r)", icon: "l.joystick.fill",
                badge: hasLStickAction ? "LIVE" : "0",
                line1: formatPolarStick(x: model.leftStickX, y: model.leftStickY),
                line2: String(format: "輸入 x=%+.2f y=%+.2f", model.leftStickX, model.leftStickY),
                tint: .cyan, active: hasLStickAction
            ),
            makeNode(
                id: .outRStick, col: 5, row: 3,
                title: "右搖桿 (角度/r)", icon: "r.joystick.fill",
                badge: hasRStickAction ? "LIVE" : "0",
                line1: formatPolarStick(x: model.rightStickX, y: model.rightStickY),
                line2: String(format: "輸入 x=%+.2f y=%+.2f", model.rightStickX, model.rightStickY),
                tint: .mint, active: hasRStickAction
            ),
            makeNode(
                id: .outTriggers, col: 5, row: 4,
                title: "板機", icon: "r2.rectangle.roundedtop.fill",
                badge: hasTriggerAction ? "LIVE" : "0%",
                line1: "R2 \(Int(Double(model.lastAppliedR2) / 2.55))% • L2 \(Int(Double(model.lastAppliedL2) / 2.55))%",
                line2: model.isConfirmedDriving ? "油門 / 煞車" : "射擊 / 舉槍",
                tint: .green, active: hasTriggerAction
            ),
            makeNode(
                id: .outButtons, col: 5, row: 5,
                title: "DualSense 按鍵", icon: "circle.grid.cross.fill",
                badge: hasButtonAction ? "\(model.activeKeys.count)鍵" : "0",
                line1: model.activeKeys.isEmpty ? "無按鍵" : Array(model.activeKeys).sorted().joined(separator: "+"),
                line2: model.isLiveControl ? "LIVE 實機輸出" : "DRY 模擬輸出",
                tint: .yellow, active: hasButtonAction
            ),
        ]
    }

    // MARK: - Active-Only Left -> Right Wires (+ Recursive Feedback Arcs)

    private func buildWires() -> [WireSpec] {
        let br = activeBranchNodeID
        return [
            // 01 Input -> 02 ML/CV (Slow/Mid Perception)
            WireSpec(from: .video, to: .depth3d, color: .teal, active: isVideoActive && isDepthActive, gutterIndex: 0),
            WireSpec(from: .video, to: .yolo, color: .orange, active: isVideoActive && isYoloActive, gutterIndex: 0),
            WireSpec(from: .video, to: .hud, color: .green, active: isVideoActive && isHUDActive, gutterIndex: 0),
            WireSpec(from: .video, to: .localVLM, color: .purple, active: isVideoActive && isVLMActive, gutterIndex: 0),

            // 01 Input fast bypasses -> 04 S0 / 05 FSM / 06 Key (Physical Pad goes DIRECTLY to output channels!)
            WireSpec(from: .video, to: .swiftS0, color: .cyan, active: isVideoActive && isS0Active, gutterIndex: 0),
            WireSpec(from: .video, to: .qteReflex, color: .red, active: isVideoActive && model.isQTEActive, gutterIndex: 0),
            WireSpec(from: .audio, to: .utilityFSM, color: .red, active: isAudioActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .brHuman, to: .outLStick, color: .pink, active: isHumanDirectActive && hasLStickAction, gutterIndex: 0),
            WireSpec(from: .brHuman, to: .outRStick, color: .pink, active: isHumanDirectActive && hasRStickAction, gutterIndex: 0),
            WireSpec(from: .brHuman, to: .outTriggers, color: .pink, active: isHumanDirectActive && hasTriggerAction, gutterIndex: 0),
            WireSpec(from: .brHuman, to: .outButtons, color: .pink, active: isHumanDirectActive && hasButtonAction, gutterIndex: 0),

            // 02 ML/CV -> 03 S2/S1
            WireSpec(from: .localVLM, to: .system2, color: .purple, active: isVLMActive && isSystem2Active, gutterIndex: 0),
            WireSpec(from: .localVLM, to: .jevFast, color: .green, active: isVLMActive && isJevActive, gutterIndex: 1),
            WireSpec(from: .localVLM, to: .qteReflex, color: .red, active: isVLMActive && model.isQTEActive, gutterIndex: 1),
            WireSpec(from: .depth3d, to: .jevFast, color: .teal, active: isDepthActive && isJevActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .jevFast, color: .orange, active: isYoloActive && isJevActive, gutterIndex: 0),
            WireSpec(from: .hud, to: .jevFast, color: .yellow, active: isHUDActive && isJevActive, gutterIndex: 0),

            // 03 S2/S1 internal & -> 04 S0 / 05 FSM
            WireSpec(from: .system2, to: .cloudBrain, color: .indigo, active: isSystem2Active && isCloudActive, gutterIndex: 0),
            WireSpec(from: .system2, to: .jevFast, color: .purple, active: isSystem2Active && isJevActive, gutterIndex: 1),
            WireSpec(from: .jevFast, to: .s0Judge, color: .blue, active: isJevActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .s0Judge, color: .orange, active: isYoloActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .watchdog, to: .qteReflex, color: .red, active: model.isQTEActive, gutterIndex: 0),
            WireSpec(from: .watchdog, to: .brReflex, color: .orange, active: model.isWatchdogUnstuckActive, gutterIndex: 0),

            // 04 S0 internal & -> 05 FSM
            WireSpec(from: .swiftS0, to: .s0Judge, color: .mint, active: isS0Active && isRouterActive, gutterIndex: 0),
            WireSpec(from: .s0Judge, to: .utilityFSM, color: .mint, active: isS0Active && isRouterActive, gutterIndex: 0),
            WireSpec(from: .hzScheduler, to: .utilityFSM, color: .cyan, active: isVideoActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .qteReflex, to: .brReflex, color: .red, active: model.isQTEActive, gutterIndex: 0),

            // 05 FSM internal & -> 06 Key
            WireSpec(from: .utilityFSM, to: br, color: .yellow, active: isRouterActive && br != .brHuman, gutterIndex: 0),
            WireSpec(from: br, to: .arbiter, color: .mint, active: isRouterActive && br != .brHuman, gutterIndex: 0),

            // 06 Key internal bus (AI Arbiter -> Gate & DualSense channels; skipped when human pad bypasses directly)
            WireSpec(from: .arbiter, to: .r2Gate, color: model.r2GateBlocked ? .red : .green, active: isRouterActive && (model.r2GateBlocked || hasTriggerAction), gutterIndex: 0),
            WireSpec(from: .arbiter, to: .outLStick, color: .cyan, active: isRouterActive && hasLStickAction, gutterIndex: 1),
            WireSpec(from: .arbiter, to: .outRStick, color: .mint, active: isRouterActive && hasRStickAction, gutterIndex: 2),
            WireSpec(from: .r2Gate, to: .outTriggers, color: .green, active: isRouterActive && hasTriggerAction && !model.r2GateBlocked, gutterIndex: 0),
            WireSpec(from: .arbiter, to: .outButtons, color: .yellow, active: isRouterActive && hasButtonAction, gutterIndex: 3),

            // Recursive Feedback Loops (Right -> Left curved return arcs)
            WireSpec(from: .hzScheduler, to: .localVLM, color: .cyan, active: isRouterActive && isVLMActive, gutterIndex: 0),
            WireSpec(from: .swiftS0, to: .watchdog, color: .orange, active: isS0Active && model.isWatchdogUnstuckActive, gutterIndex: 1),
        ]
    }

    // MARK: - Body

    var body: some View {
        if !model.moduleToggles.enableDecisionTreeUI && !inspectorOnly {
            HStack(spacing: 10) {
                Image(systemName: "eye.slash.fill")
                    .foregroundColor(.secondary)
                Text("🌳 決策樹 UI 已永久關閉（零重繪開銷 • 狀態已存檔）")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
                Button("重新開啟決策樹") {
                    model.moduleToggles.enableDecisionTreeUI = true
                    model.saveModuleToggles()
                }
                .buttonStyle(.bordered)
                .tint(.cyan)
                .controlSize(.mini)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color.white.opacity(0.03))
            .cornerRadius(8)
        } else if model.aiExecutionProfile == .cloudJevAndFlash {
            pureCloudTreeView
        } else {
            hybridFiveStageTreeView
        }
    }

    private var pureCloudTreeView: some View {
        let chunk = model.latestCloudActionChunk
        let ageSec: Double = chunk.map { max(0.0, Date().timeIntervalSince1970 - $0.receivedAtEpochSec) } ?? 999.0
        let isFresh = (chunk != nil && ageSec <= 1.2)
        let depthStr = String(
            format: "Depth L=%.2f C=%.2f R=%.2f %@",
            model.lastANE.depthLeftOpen,
            model.lastANE.depthCenterOpen,
            model.lastANE.depthRightOpen,
            model.lastANE.frontCollisionRisk ? "⚠️防撞預警" : "通路開闊"
        )
        let flashLine1: String = {
            guard let c = chunk else { return "等待 Cloud Flash 動作塊（2–3Hz）..." }
            return "scene=\(c.sceneState) • hint=\(c.promptHint) • skill=\(c.skill)"
        }()
        let flashLine2: String = {
            guard let c = chunk else { return "steer=0.00 • thr=0.00 • brk=0.00 • btn=none" }
            return String(
                format: "steer=%.2f • thr=%.2f • brk=%.2f • btn=%@ • %dms",
                c.steer, c.throttle, c.brake, c.holdButton, model.cloudActionLatencyMs
            )
        }()
        let flashReason = chunk?.reasonZh ?? "已停用本地 S1 600M 與本地 S2 3B，釋放 M4 GPU/RAM"
        let staleLabel = isFresh
            ? String(format: "🟢 FRESH（%.2fs ≤ 1.2s • EMA α=0.35 平滑輸出）", ageSec)
            : (chunk == nil ? "⚪ 待命（尚未收到雲端動作塊，輸出歸零）" : String(format: "🟠 STALE FALLBACK（%.2fs > 1.2s • 安全歸零）", ageSec))

        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Circle()
                    .fill(isFresh ? Color.cyan : Color.purple.opacity(0.65))
                    .frame(width: 8, height: 8)
                Text("☁️ 4-Tier 純雲端決策樹（已自動隱藏本地 S1 600M / S2 3B）")
                    .font(.system(size: 12.5, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                Text(model.isAIRunning ? "AI 執行中 • \(model.cloudActionLatencyMs)ms" : "待命")
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(Capsule().fill(Color.purple.opacity(0.22)))
                    .foregroundColor(Color(red: 0.84, green: 0.72, blue: 1.0))
            }

            VStack(alignment: .leading, spacing: 8) {
                pureCloudTierCard(
                    index: "T1",
                    title: "🎮 PS5 60Hz 串流 ＋ ⚡ 極輕量安全感測（光流／Depth 緊急防撞）",
                    badge: model.isConnected ? "\(model.streamFPS) FPS • \(model.videoResolution)" : "未連線",
                    line1: depthStr,
                    line2: "YOLO 物件 \(model.lastANE.detectedObjects.count) • 僅保留緊急防撞與安全感測",
                    tint: .cyan,
                    active: model.isConnected
                )
                pureCloudTierCard(
                    index: "T2",
                    title: "☁️ Cloud Flash 視覺路由 (2–3Hz)",
                    badge: "\(model.cloudActionLatencyMs)ms",
                    line1: flashLine1,
                    line2: "\(flashLine2)\n💬 \(flashReason)",
                    tint: .blue,
                    active: isFresh
                )
                pureCloudTierCard(
                    index: "T3",
                    title: "🧠 Cloud Thinking 糾錯與長程規劃 (0.15Hz)",
                    badge: "目標規劃",
                    line1: "🎯 短期目標：\(model.shortTermGoal.isEmpty ? "自由探索" : model.shortTermGoal)",
                    line2: "🧠 雲端診斷：\(model.lastMetaDiagnosis.isEmpty ? "監控中..." : model.lastMetaDiagnosis)",
                    tint: .purple,
                    active: !model.lastMetaDiagnosis.isEmpty || model.isAIRunning
                )
                pureCloudTierCard(
                    index: "T4",
                    title: "🛡️ 本地 60Hz 執行仲裁層 (Arbiter)",
                    badge: String(format: "%.0fHz", model.aiActionFPS),
                    line1: staleLabel,
                    line2: "🎮 實時輸出：\(model.lastTxSummary.isEmpty ? "歸零待命" : model.lastTxSummary)",
                    tint: isFresh ? .mint : .orange,
                    active: model.isAIRunning
                )
            }
        }
        .padding(12)
        .background(outerSurface)
        .cornerRadius(14)
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.purple.opacity(0.45), lineWidth: 1.0)
        )
    }

    private func pureCloudTierCard(
        index: String,
        title: String,
        badge: String,
        line1: String,
        line2: String,
        tint: Color,
        active: Bool
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text(index)
                    .font(.system(size: 10, weight: .black, design: .monospaced))
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(Capsule().fill(tint.opacity(0.26)))
                    .foregroundColor(tint)
                Text(title)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                Text(badge)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundColor(tint)
            }
            Text(line1)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundColor(.white.opacity(0.92))
            Text(line2)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundColor(.white.opacity(0.72))
                .lineLimit(3)
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(active ? tint.opacity(0.11) : Color.white.opacity(0.03))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(active ? tint.opacity(0.55) : Color.white.opacity(0.09), lineWidth: 1)
        )
    }

    private var hybridFiveStageTreeView: some View {
        let _ = refreshTick
        let nodes = buildNodes()
        let activeWires = buildWires().filter { $0.active }
        let activeNodeCount = nodes.filter { $0.active }.count
        let nodeMap = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) })

        if inspectorOnly {
            return AnyView(
                sidebarInspectorPanel(nodeMap: nodeMap)
                    .onReceive(refreshTimer) { _ in
                        if model.isAIRunning && selectedNode != nil { refreshTick &+= 1 }
                    }
                    .onReceive(NotificationCenter.default.publisher(for: Self.nodeSelectionChanged)) { _ in
                        refreshTick &+= 1
                    }
            )
        }

        return AnyView(VStack(alignment: .leading, spacing: 10) {
            topToolbar(activeNodeCount: activeNodeCount, totalNodes: nodes.count, activeWireCount: activeWires.count)

            GeometryReader { geo in
                let scaledW = canvasW * zoomScale
                let scaledH = canvasH * zoomScale
                let clampOffset: (CGSize) -> CGSize = { raw in
                    let minX = min(0, geo.size.width - scaledW) - 260
                    let maxX: CGFloat = 260
                    let minY = min(0, geo.size.height - scaledH) - 260
                    let maxY: CGFloat = 260
                    return CGSize(
                        width: max(minX, min(maxX, raw.width)),
                        height: max(minY, min(maxY, raw.height))
                    )
                }

                ZStack(alignment: .topLeading) {
                    Color.clear
                        .contentShape(Rectangle())
                        .onTapGesture(count: 2) {
                            withAnimation(.easeOut(duration: 0.18)) { panOffset = .zero }
                        }
                        .onTapGesture(count: 1) {
                            withAnimation(.easeInOut(duration: 0.14)) { setSelectedNode(nil) }
                        }
                        .gesture(
                            DragGesture(minimumDistance: 3)
                                .onChanged { value in
                                    if panStartOffset == nil {
                                        panStartOffset = panOffset
                                        isPanning = true
                                    }
                                    let base = panStartOffset ?? .zero
                                    panOffset = clampOffset(CGSize(
                                        width: base.width + value.translation.width,
                                        height: base.height + value.translation.height
                                    ))
                                }
                                .onEnded { _ in
                                    panStartOffset = nil
                                    isPanning = false
                                }
                        )

                    graphCanvas(nodes: nodes, activeWires: activeWires, nodeMap: nodeMap)
                        .scaleEffect(zoomScale, anchor: .topLeading)
                        .frame(width: scaledW, height: scaledH, alignment: .topLeading)
                        .offset(panOffset)

                    // Continuous trackpad pinch & mouse wheel Zoom In / Zoom Out centered at cursor
                    GraphZoomEventCatcher { factor, anchor in
                        let oldScale = zoomScale
                        let newScale = max(0.35, min(1.65, oldScale * factor))
                        guard abs(newScale - oldScale) > 0.0005 else { return }
                        let ratio = newScale / oldScale
                        let nextX = anchor.x - (anchor.x - panOffset.width) * ratio
                        let nextY = anchor.y - (anchor.y - panOffset.height) * ratio
                        zoomScale = newScale
                        panOffset = clampOffset(CGSize(width: nextX, height: nextY))
                    }
                    .allowsHitTesting(false)
                }
                .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
                .clipped()
                .onChange(of: zoomScale) { _, _ in
                    panOffset = clampOffset(panOffset)
                }
            }
            .frame(maxWidth: .infinity, minHeight: fillHeight ? 140 : nil, maxHeight: fillHeight ? .infinity : nil)
            .frame(height: fillHeight ? nil : min(640, canvasH * zoomScale + 12))
            .background(canvasSurface)
            .cornerRadius(fillHeight ? 0 : 12)
            .overlay(RoundedRectangle(cornerRadius: fillHeight ? 0 : 12).stroke(isPanning ? Color.cyan.opacity(0.35) : Color.clear, lineWidth: 0.8))
        }
        .padding(.vertical, fillHeight ? 0 : 4)
        .frame(maxWidth: .infinity, maxHeight: fillHeight ? .infinity : nil)
        .onReceive(refreshTimer) { _ in
            guard model.isConnected || model.isAIRunning else { return }
            refreshTick &+= 1
        }
        .onReceive(NotificationCenter.default.publisher(for: Self.nodeSelectionChanged)) { _ in
            refreshTick &+= 1
        })
    }

    private func sidebarInspectorPanel(nodeMap: [NodeID: NodeSpec]) -> some View {
        GeometryReader { geo in
            let totalH = max(240, geo.size.height - 12)
            VStack(alignment: .leading, spacing: 0) {
                if let sel = selectedNode, let spec = nodeMap[sel] {
                    sidebarNodeIODrawer(for: spec, availableHeight: totalH)
                } else {
                    emptySidebarInspector(availableHeight: totalH)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func emptySidebarInspector(availableHeight: CGFloat) -> some View {
        let headerH: CGFloat = 24
        let boxesH = max(160, availableHeight - headerH - 22)
        let inH = floor(boxesH * 0.28)
        let outH = floor(boxesH * 0.34)
        let nextH = max(60, boxesH - inH - outH)

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "hand.tap")
                    .font(.system(size: 10.5))
                    .foregroundColor(.cyan)
                Text("點選決策樹任一節點檢視")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(.white.opacity(0.85))
                Spacer()
            }
            .frame(height: headerH)

            fixedInspectorSection(title: "📥 輸入 (Input)", tint: .mint, height: inH) {
                Text("尚未選取節點")
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            fixedInspectorSection(title: "📤 輸出 (Output)", tint: .yellow, height: outH) {
                Text("點擊左側任一決策節點，在此固定高度顯示即時輸入、輸出與接續節點")
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            fixedInspectorSection(title: "🔀 接續節點 (Next Nodes)", tint: .cyan, height: nextH) {
                Text("點選節點後顯示可依條件啟動的下游節點清單")
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(cardSurface)
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.08), lineWidth: 0.7))
    }

    private func fixedInspectorSection<Content: View>(
        title: String,
        tint: Color,
        height: CGFloat,
        @ViewBuilder content: () -> Content
    ) -> some View {
        let headerH: CGFloat = 18
        let innerH = max(32, height - headerH - 12)
        return VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 9.2, weight: .bold))
                .foregroundColor(tint)
                .frame(height: headerH, alignment: .leading)
            ScrollView(.vertical, showsIndicators: true) {
                content()
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: innerH)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .topLeading)
        .background(Color.black.opacity(0.24))
        .cornerRadius(6)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(tint.opacity(0.26), lineWidth: 0.6))
        .clipped()
    }

    private struct ConditionalTrigger: Identifiable {
        let id: String
        let target: NodeID
        let fired: Bool
        let condition: String
    }

    private func sidebarNodeIODrawer(for spec: NodeSpec, availableHeight: CGFloat) -> some View {
        let stage = stages[spec.col]
        let (inText, outText) = nodeIO(for: spec.id)
        let triggers = conditionalTriggers(for: spec.id)
        let headerBlockH: CGFloat = 44
        let boxesH = max(168, availableHeight - headerBlockH - 30)
        let inH = floor(boxesH * 0.28)
        let outH = floor(boxesH * 0.34)
        let nextH = max(64, boxesH - inH - outH)

        return VStack(alignment: .leading, spacing: 6) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Text(spec.id.shortCode)
                        .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
                        .foregroundColor(.black)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(spec.tint)
                        .cornerRadius(4)
                    Text(spec.title)
                        .font(.system(size: 11.2, weight: .semibold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text(spec.statText)
                        .font(.system(size: 8.8, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.cyan)
                        .lineLimit(1)
                    Button {
                        setSelectedNode(nil)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 12.5))
                            .foregroundColor(.secondary)
                    }
                    .buttonStyle(.plain)
                }
                .frame(height: 20)

                HStack(spacing: 6) {
                    Text("Stage \(stage.index) • \(stage.title)")
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.white.opacity(0.06))
                        .cornerRadius(4)
                    HStack(spacing: 4) {
                        Circle()
                            .fill(spec.active ? Color.mint : Color.secondary.opacity(0.5))
                            .frame(width: 5.5, height: 5.5)
                        Text(spec.active ? "運作中" : "未觸發")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundColor(spec.active ? .mint : .secondary)
                    }
                    Spacer()
                }
                .frame(height: 18)
            }
            .frame(height: headerBlockH)

            // 1. TOP FIXED-HEIGHT BOX: Input
            fixedInspectorSection(title: "📥 輸入 (Input)", tint: .mint, height: inH) {
                Text(inText)
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.90))
                    .textSelection(.enabled)
            }

            // 2. MIDDLE FIXED-HEIGHT BOX: Output
            fixedInspectorSection(title: "📤 輸出 (Output)", tint: .yellow, height: outH) {
                Text(outText)
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.92))
                    .textSelection(.enabled)
            }

            // 3. BOTTOM FIXED-HEIGHT BOX: Next / Conditional Downstream Nodes
            fixedInspectorSection(title: "🔀 接續節點 (\(triggers.count) 項 • 點擊跳轉)", tint: .cyan, height: nextH) {
                if triggers.isEmpty {
                    Text("終端輸出節點（直接送往 PS5 DualSense）")
                        .font(.system(size: 9.2, design: .monospaced))
                        .foregroundColor(.secondary)
                } else {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(triggers) { tr in
                            Button {
                                setSelectedNode(tr.target)
                            } label: {
                                HStack(alignment: .top, spacing: 5) {
                                    Circle()
                                        .fill(tr.fired ? Color.mint : Color.gray.opacity(0.45))
                                        .frame(width: 5.5, height: 5.5)
                                        .padding(.top, 3)
                                    Text(tr.target.shortCode)
                                        .font(.system(size: 8.5, weight: .heavy, design: .monospaced))
                                        .foregroundColor(tr.fired ? .black : .white.opacity(0.75))
                                        .padding(.horizontal, 4)
                                        .padding(.vertical, 1)
                                        .background(tr.fired ? Color.mint : Color.white.opacity(0.10))
                                        .cornerRadius(3)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text("\(tr.target.displayLabel) \(tr.fired ? "• 已啟動" : "• 待命")")
                                            .font(.system(size: 9, weight: .semibold))
                                            .foregroundColor(tr.fired ? .mint : .white.opacity(0.80))
                                            .lineLimit(1)
                                        Text(tr.condition)
                                            .font(.system(size: 8.3, design: .monospaced))
                                            .foregroundColor(.secondary)
                                            .fixedSize(horizontal: false, vertical: true)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 5)
                                .padding(.vertical, 3)
                                .background(tr.fired ? Color.mint.opacity(0.08) : Color.white.opacity(0.025))
                                .cornerRadius(4)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(cardSurface)
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(spec.tint.opacity(0.42), lineWidth: 0.8))
    }

    private func topToolbar(activeNodeCount: Int, totalNodes: Int, activeWireCount: Int) -> some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Circle()
                    .fill(hasAnyAction ? Color.mint : Color.white.opacity(0.22))
                    .frame(width: 7, height: 7)
                Text("6-Stage 決策節點流")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(.white)
                    .lineLimit(1)
            }

            HStack(spacing: 5) {
                toolbarPill(icon: "square.grid.3x3.fill", text: "\(activeNodeCount)/\(totalNodes)", tint: .cyan)
                    .frame(width: 58)
                toolbarPill(icon: "point.topleft.down.curvedto.point.bottomright.up", text: "\(activeWireCount)", tint: .mint)
                    .frame(width: 44)
            }

            Spacer(minLength: 4)

            Text("拖曳平移 • 滾輪/雙指縮放 • 雙擊歸位")
                .font(.system(size: 9.5))
                .foregroundColor(.secondary)
                .lineLimit(1)

            // Continuous Zoom Out / Zoom In + Reset (replaces 70%/85%/100% segmented picker)
            HStack(spacing: 3) {
                Button {
                    zoomScale = max(0.35, zoomScale / 1.15)
                } label: {
                    Image(systemName: "minus.magnifyingglass")
                        .font(.system(size: 10, weight: .semibold))
                        .frame(width: 22, height: 20)
                        .background(Color.white.opacity(0.08))
                        .foregroundColor(.white)
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .help("縮小 Zoom Out")

                Text("\(Int((zoomScale * 100).rounded()))%")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.cyan)
                    .frame(width: 36, alignment: .center)

                Button {
                    zoomScale = min(1.65, zoomScale * 1.15)
                } label: {
                    Image(systemName: "plus.magnifyingglass")
                        .font(.system(size: 10, weight: .semibold))
                        .frame(width: 22, height: 20)
                        .background(Color.white.opacity(0.08))
                        .foregroundColor(.white)
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .help("放大 Zoom In")

                Button {
                    zoomScale = 0.85
                    panOffset = .zero
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 9.5, weight: .semibold))
                        .frame(width: 22, height: 20)
                        .background(Color.cyan.opacity(0.14))
                        .foregroundColor(.cyan)
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .help("重設縮放與位置")
            }
        }
        .padding(.horizontal, 8)
        .frame(height: 24)
        .background(Color.white.opacity(0.025))
    }

    private func graphCanvas(nodes: [NodeSpec], activeWires: [WireSpec], nodeMap: [NodeID: NodeSpec]) -> some View {
        TimelineView(.animation(minimumInterval: 1.0 / 6.0, paused: !model.isAIRunning || activeWires.isEmpty)) { timeline in
            let phase: CGFloat = activeWires.isEmpty
                ? 0
                : CGFloat(timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 10.0) * 32.0)

            ZStack(alignment: .topLeading) {
                dotGridAndDividersCanvas
                    .allowsHitTesting(false)

                ForEach(stages, id: \.col) { stage in
                    let colActive = nodes.filter { $0.col == stage.col && $0.active }.count
                    stageHeaderBanner(stage: stage, activeCount: colActive)
                        .position(x: columnX(stage.col) + nodeW * 0.5, y: padY + headerH * 0.5)
                        .allowsHitTesting(false)
                }

                activeWiresCanvas(activeWires: activeWires, nodeMap: nodeMap, phase: phase)
                    .allowsHitTesting(false)

                ForEach(nodes, id: \.id) { spec in
                    let origin = nodeOrigin(col: spec.col, row: spec.row)
                    comfyNodeCard(spec: spec, isSelected: selectedNode == spec.id)
                        .position(x: origin.x + nodeW * 0.5, y: origin.y + nodeH * 0.5)
                        .onTapGesture {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                setSelectedNode(selectedNode == spec.id ? nil : spec.id)
                            }
                        }
                }
            }
            .frame(width: canvasW, height: canvasH)
        }
    }

    private var dotGridAndDividersCanvas: some View {
        Canvas { ctx, size in
            let step: CGFloat = 24
            let dotColor = Color.white.opacity(0.05)
            var y: CGFloat = 12
            while y < size.height {
                var x: CGFloat = 12
                while x < size.width {
                    ctx.fill(Path(ellipseIn: CGRect(x: x, y: y, width: 1.6, height: 1.6)), with: .color(dotColor))
                    x += step
                }
                y += step
            }
        }
    }

    private func activeWiresCanvas(activeWires: [WireSpec], nodeMap: [NodeID: NodeSpec], phase: CGFloat) -> some View {
        Canvas { ctx, size in
            for wire in activeWires {
                guard let src = nodeMap[wire.from], let dst = nodeMap[wire.to] else { continue }
                var path = Path()
                let isFeedback = src.col > dst.col
                let isSkipStage = abs(dst.col - src.col) > 1
                let baseOpacity: Double = isFeedback ? 0.68 : (isSkipStage ? 0.62 : 0.95)

                if src.col == dst.col {
                    let srcOrigin = nodeOrigin(col: src.col, row: src.row)
                    let dstOrigin = nodeOrigin(col: dst.col, row: dst.row)
                    let p1 = CGPoint(x: srcOrigin.x, y: srcOrigin.y + nodeH * 0.5 + 8)
                    let p2 = CGPoint(x: dstOrigin.x, y: dstOrigin.y + nodeH * 0.5)
                    let gutterOffset = CGFloat(14 + wire.gutterIndex * 6)
                    path.move(to: p1)
                    path.addCurve(
                        to: p2,
                        control1: CGPoint(x: p1.x - gutterOffset, y: p1.y),
                        control2: CGPoint(x: p2.x - gutterOffset, y: p2.y)
                    )
                } else if isFeedback {
                    // Recursive feedback loop (Right -> Left): arc smoothly along the bottom corridor
                    let srcOrigin = nodeOrigin(col: src.col, row: src.row)
                    let dstOrigin = nodeOrigin(col: dst.col, row: dst.row)
                    let p1 = CGPoint(x: srcOrigin.x + nodeW * 0.5, y: srcOrigin.y + nodeH)
                    let p2 = CGPoint(x: dstOrigin.x + nodeW * 0.5, y: dstOrigin.y + nodeH)
                    let arcY = min(size.height - 6, max(p1.y, p2.y) + CGFloat(24 + wire.gutterIndex * 14))
                    path.move(to: p1)
                    path.addCurve(
                        to: p2,
                        control1: CGPoint(x: p1.x, y: arcY),
                        control2: CGPoint(x: p2.x, y: arcY)
                    )
                } else {
                    let p1 = outputSocket(for: src)
                    let p2 = inputSocket(for: dst)
                    let span = abs(p2.x - p1.x)
                    let dx = isSkipStage ? max(54, span * 0.40) : max(30, span * 0.52)
                    path.move(to: p1)
                    path.addCurve(
                        to: p2,
                        control1: CGPoint(x: p1.x + dx, y: p1.y),
                        control2: CGPoint(x: p2.x - dx, y: p2.y)
                    )
                }

                ctx.stroke(
                    path,
                    with: .color(wire.color.opacity(isFeedback || isSkipStage ? 0.14 : 0.24)),
                    lineWidth: isFeedback || isSkipStage ? 3.5 : 4.5
                )
                ctx.stroke(
                    path,
                    with: .color(wire.color.opacity(baseOpacity)),
                    style: StrokeStyle(
                        lineWidth: isFeedback ? 1.4 : (isSkipStage ? 1.5 : 1.9),
                        lineCap: .round,
                        dash: isFeedback ? [4, 4] : [7, 5],
                        dashPhase: isFeedback ? phase : -phase
                    )
                )
            }
        }
    }

    // MARK: - Subviews

    private func toolbarPill(icon: String, text: String, tint: Color) -> some View {
        HStack(spacing: 4) {
            Image(systemName: icon)
                .font(.system(size: 9, weight: .semibold))
                .foregroundColor(tint)
            Text(text)
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.white.opacity(0.88))
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(tint.opacity(0.12))
        .cornerRadius(6)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(tint.opacity(0.25), lineWidth: 0.6))
    }

    private func stageHeaderBanner(stage: StageSpec, activeCount: Int) -> some View {
        HStack(spacing: 7) {
            Text(stage.index)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(activeCount > 0 ? stage.tint : .secondary)
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(stage.tint.opacity(activeCount > 0 ? 0.16 : 0.06))
                .cornerRadius(4)

            VStack(alignment: .leading, spacing: 1) {
                Text(stage.title)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(.white.opacity(activeCount > 0 ? 0.94 : 0.62))
                    .lineLimit(1)
                Text(stage.subtitle)
                    .font(.system(size: 8.5, weight: .medium))
                    .foregroundColor(.secondary.opacity(0.85))
                    .lineLimit(1)
            }

            Spacer(minLength: 2)

            Text("\(activeCount)/\(stage.rowCount)")
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(activeCount > 0 ? stage.tint : .secondary.opacity(0.6))
        }
        .padding(.horizontal, 4)
        .frame(width: nodeW, height: headerH)
    }

    private func comfyNodeCard(spec: NodeSpec, isSelected: Bool) -> some View {
        ZStack {
            VStack(alignment: .leading, spacing: 0) {
                nodeHeaderStrip(spec: spec)

                Rectangle()
                    .fill(spec.active ? spec.tint.opacity(0.22) : Color.white.opacity(0.05))
                    .frame(height: 0.6)

                nodeBodyMetrics(spec: spec)

                Spacer(minLength: 0)

                if let progress = spec.progressBarValue {
                    nodeProgressBar(progress: progress, tint: spec.tint)
                }
            }
            .frame(width: nodeW, height: nodeH, alignment: .topLeading)
            .background(nodeCardBackground(active: spec.active, isDecoupled: spec.isDecoupled))
            .cornerRadius(9)
            .overlay(nodeCardBorder(spec: spec, isSelected: isSelected))
            .shadow(color: spec.active ? spec.tint.opacity(0.26) : .clear, radius: 8, y: 2)
            .opacity(spec.active || isSelected ? 1.0 : 0.45)

            // Left Input Pin Socket
            if spec.col > 0 {
                pinSocket(tint: spec.tint, active: spec.active)
                    .offset(x: -nodeW * 0.5)
            }
            // Right Output Pin Socket
            if spec.col < stages.count - 1 {
                pinSocket(tint: spec.tint, active: spec.active)
                    .offset(x: nodeW * 0.5)
            }
        }
        .contentShape(Rectangle())
    }

    private func nodeHeaderStrip(spec: NodeSpec) -> some View {
        HStack(spacing: 4) {
            Text(spec.id.shortCode)
                .font(.system(size: 8.0, weight: .heavy, design: .monospaced))
                .foregroundColor(spec.active ? .black : .white.opacity(0.70))
                .padding(.horizontal, 4)
                .padding(.vertical, 1)
                .background(spec.active ? spec.tint.opacity(0.92) : Color.white.opacity(0.10))
                .cornerRadius(3)
            Text(spec.title)
                .font(.system(size: 9.6, weight: .semibold))
                .foregroundColor(spec.active ? .white : .white.opacity(0.72))
                .lineLimit(1)
            Spacer(minLength: 2)
            Text(spec.badge)
                .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(spec.active ? .black : .secondary)
                .padding(.horizontal, 4.5)
                .padding(.vertical, 1.5)
                .background(spec.active ? spec.tint : Color.white.opacity(0.08))
                .cornerRadius(4)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4.5)
        .background(spec.active ? spec.tint.opacity(0.14) : Color.white.opacity(0.025))
    }

    private func nodeBodyMetrics(spec: NodeSpec) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(spec.line1)
                .font(.system(size: 8.6, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(spec.active ? .white.opacity(0.92) : .secondary)
                .lineLimit(1)
            Text(spec.line2)
                .font(.system(size: 8.0, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(spec.active ? spec.tint.opacity(0.92) : .secondary.opacity(0.75))
                .lineLimit(1)
            Text(spec.statText)
                .font(.system(size: 7.8, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(spec.isDecoupled ? .purple.opacity(0.95) : (spec.active ? .cyan.opacity(0.92) : .secondary.opacity(0.82)))
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.top, 3.5)
    }

    private func nodeProgressBar(progress: Double, tint: Color) -> some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Rectangle().fill(Color.white.opacity(0.08))
                Rectangle()
                    .fill(tint)
                    .frame(width: max(2, geo.size.width * CGFloat(progress)))
            }
        }
        .frame(height: 2.5)
    }

    private func nodeCardBackground(active: Bool, isDecoupled: Bool) -> some View {
        ZStack {
            cardSurface
            if isDecoupled {
                Color.purple.opacity(active ? 0.09 : 0.04)
            }
            LinearGradient(
                colors: [Color.white.opacity(active ? 0.045 : 0.015), .clear],
                startPoint: .top,
                endPoint: .bottom
            )
        }
    }

    private func nodeCardBorder(spec: NodeSpec, isSelected: Bool) -> some View {
        let strokeColor: Color = isSelected
            ? Color.white
            : (spec.active ? spec.tint.opacity(0.78) : (spec.isDecoupled ? Color.purple.opacity(0.35) : Color.white.opacity(0.09)))
        let style: StrokeStyle = spec.isDecoupled
            ? StrokeStyle(lineWidth: isSelected ? 1.6 : 1.0, dash: [5, 3])
            : StrokeStyle(lineWidth: isSelected ? 1.6 : 0.8)
        return RoundedRectangle(cornerRadius: 9).stroke(strokeColor, style: style)
    }

    private func pinSocket(tint: Color, active: Bool) -> some View {
        Circle()
            .fill(active ? tint : Color.white.opacity(0.22))
            .frame(width: 7.5, height: 7.5)
            .overlay(Circle().stroke(canvasSurface, lineWidth: 1.5))
            .shadow(color: active ? tint.opacity(0.65) : .clear, radius: 3)
    }

    // MARK: - Standard 2-Column Inspector Drawer

    private func nodeIODrawer(for spec: NodeSpec) -> some View {
        let (inText, outText) = nodeIO(for: spec.id)
        let stage = stages[spec.col]
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: spec.icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(spec.tint)
                Text(spec.title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white)
                Text("Stage \(stage.index) • \(stage.title)")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundColor(.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.white.opacity(0.06))
                    .cornerRadius(4)
                Text(spec.statText)
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.cyan)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.12))
                    .cornerRadius(4)
                Spacer()
                HStack(spacing: 4) {
                    Circle()
                        .fill(spec.active ? Color.mint : Color.secondary.opacity(0.5))
                        .frame(width: 6, height: 6)
                    Text(spec.active ? "運作中" : "未觸發")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(spec.active ? .mint : .secondary)
                }
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) { setSelectedNode(nil) }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 13))
                        .foregroundColor(.secondary)
                }
                .buttonStyle(.plain)
            }

            HStack(alignment: .top, spacing: 10) {
                ioColumnBox(title: "📥 輸入 (Input)", tint: .mint) {
                    ScrollView {
                        Text(inText)
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.white.opacity(0.90))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    .frame(height: 96)
                }

                ioColumnBox(title: "📤 輸出 (Output)", tint: .yellow) {
                    ScrollView {
                        Text(outText)
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.white.opacity(0.92))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    .frame(height: 96)
                }
            }
        }
        .padding(10)
        .background(cardSurface)
        .cornerRadius(10)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(spec.tint.opacity(0.45), lineWidth: 0.8))
    }

    // MARK: - Rich System 2 Progress & Strategy Inspector Drawer

    private func system2IODrawer(for spec: NodeSpec) -> some View {
        let s2 = model.system2State
        let pct = max(0, min(100, s2.goalProgressPct))
        let stuckPct = Int(max(0.0, min(1.0, s2.stuckScore)) * 100.0)
        let stuckColor: Color = s2.stuckScore >= 0.65 ? .red : (s2.stuckScore >= 0.35 ? .orange : .mint)
        let statusTint = system2StatusTint(s2.status, stuckScore: s2.stuckScore)

        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(spec.id.shortCode)
                    .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
                    .foregroundColor(.black)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(statusTint)
                    .cornerRadius(4)
                Image(systemName: "brain.head.profile")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(statusTint)
                Text("System 2 長期進度思考")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white)
                Text(s2.thinkingSource.isEmpty ? "本地 System 2" : s2.thinkingSource)
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(statusTint)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(statusTint.opacity(0.15))
                    .cornerRadius(4)
                if s2.latencyMs > 0 {
                    Text("\(s2.latencyMs)ms")
                        .font(.system(size: 9.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                Spacer()
                Text(system2StatusLabel(s2.status))
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(statusTint)
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) { setSelectedNode(nil) }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 13))
                        .foregroundColor(.secondary)
                }
                .buttonStyle(.plain)
            }

            HStack(alignment: .top, spacing: 10) {
                // Left: Input Context + Stuck Detector Gauge
                ioColumnBox(title: "📥 輸入 (Input • 目標與卡住訊號)", tint: .mint) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("卡住風險指數")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundColor(.secondary)
                            Spacer()
                            Text("\(stuckPct)%")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(stuckColor)
                        }
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.08))
                                Capsule()
                                    .fill(stuckColor)
                                    .frame(width: max(4, geo.size.width * CGFloat(max(0, min(1, s2.stuckScore)))))
                            }
                        }
                        .frame(height: 6)

                        ScrollView {
                            Text(
                                """
                                長期目標: \(model.longTermGoal)
                                短期目標: \(model.shortTermGoal)
                                當前分支: \(activeBranch.displayNameZh) (\(model.parallelSnapshot.situation.displayZh))
                                歷史思考: \(model.system2History.count) 筆\((s2.timestamp.isEmpty || s2.timestamp == "-") ? "" : " • 最新 \(s2.timestamp)")
                                """
                            )
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.white.opacity(0.88))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                        }
                        .frame(height: 86)
                    }
                }

                // Right: Goal Progress Bar + Distance Assessment + Stuck Diagnosis + Next Strategy Steps
                ioColumnBox(title: "📤 輸出 (Output • 目標進度與策略)", tint: .yellow) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("距離目標進度")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundColor(.secondary)
                            Spacer()
                            Text("\(pct)%")
                                .font(.system(size: 11, weight: .heavy, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(statusTint)
                        }
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.08))
                                Capsule()
                                    .fill(LinearGradient(colors: [.cyan, statusTint], startPoint: .leading, endPoint: .trailing))
                                    .frame(width: max(4, geo.size.width * CGFloat(pct) / 100.0))
                            }
                        }
                        .frame(height: 7)

                        ScrollView {
                            VStack(alignment: .leading, spacing: 5) {
                                Text("距離評估: \(s2.distanceAssessment.isEmpty ? "尚未評估" : s2.distanceAssessment)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.92))
                                Text("卡住診斷: \(s2.stuckDiagnosis.isEmpty ? "目前無卡住異常" : s2.stuckDiagnosis)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(s2.stuckScore >= 0.5 ? .orange : .white.opacity(0.85))
                                Text("建議技能: \(s2.recommendedSkill.isEmpty ? "--" : s2.recommendedSkill)  |  微目標: \(s2.microGoal.isEmpty ? model.microGoal : s2.microGoal)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.cyan.opacity(0.92))

                                if !s2.nextSteps.isEmpty {
                                    Text("下一步策略:")
                                        .font(.system(size: 9.5, weight: .bold))
                                        .foregroundColor(.yellow)
                                        .padding(.top, 2)
                                    ForEach(Array(s2.nextSteps.enumerated()), id: \.offset) { idx, step in
                                        Text("\(idx + 1). \(step)")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.white.opacity(0.90))
                                    }
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                        }
                        .frame(height: 86)
                    }
                }
            }
        }
        .padding(10)
        .background(cardSurface)
        .cornerRadius(10)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(statusTint.opacity(0.50), lineWidth: 0.8))
    }

    private func ioColumnBox<Content: View>(title: String, tint: Color, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title)
                .font(.system(size: 10, weight: .bold))
                .foregroundColor(tint)
            content()
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color.black.opacity(0.32))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.06), lineWidth: 0.6))
    }

    // MARK: - Node Input / Output Descriptions

    private func nodeIO(for id: NodeID) -> (String, String) {
        let p = model.parallelSnapshot
        let b = model.perceptionBudget
        switch id {
        case .video:
            return (
                "PS5 Remote Play H.264 (\(model.hostIP))",
                "解析度: \(model.videoResolution) @ \(model.streamFPS) FPS\n輸出: Zero-Copy BGRA CVPixelBuffer"
            )
        case .swiftS0:
            return (
                "Zero-Copy 60Hz CVPixelBuffer (BGRA)",
                "讀幀耗時: \(String(format: "%.0f µs", model.swiftS0ExtractMicros))\n模式: \(model.swiftS0Mode) (\(Int(model.swiftS0ModeConf * 100))%)\n輸出 18 維 SwiftSceneState 特徵"
            )
        case .depth3d:
            return (
                "CVPixelBuffer -> CoreML ANE (\(Int(b.depthHz))Hz)",
                String(format: "開闊度 L=%.2f C=%.2f R=%.2f\n前方碰撞風險: %@", model.lastANE.depthLeftOpen, model.lastANE.depthCenterOpen, model.lastANE.depthRightOpen, model.lastANE.frontCollisionRisk ? "是" : "否")
            )
        case .yolo:
            let objs = model.lastANE.detectedObjects.prefix(8).map { "\($0.label)(\(Int($0.confidence * 100))%)" }.joined(separator: ", ")
            return (
                "CVPixelBuffer -> YOLO11n ANE (\(Int(b.yoloHz))Hz)",
                "耗時: \(model.lastANE.objectLatencyMs)ms | CVMode: \(model.lastANE.cvMode)\n主角偵測: \(model.lastANE.characterDetected) (H=\(String(format: "%.2f", model.lastANE.characterBoxH)))\n物件: \(objs.isEmpty ? "無" : objs)"
            )
        case .hud:
            let hpDetail = model.hudHealthBars >= 0
                ? "\(model.hudHealthBars)/\(model.hudHealthMaxBars) 格 (\(String(format: "%.2f", max(0, model.hudHealthBarsFloat))) 格 · \(model.hudHealthPct)%\(model.hudHealthCritical ? " · 危急紅血" : ""))"
                : "滿血 (HUD 自動隱藏)"
            return (
                "60Hz Zero-Copy HUD ROI 掃描 (最多 3 格量化)",
                "HP: \(hpDetail)\n耐力: \(model.hudStaminaPct)% | 通緝星: ★\(model.hudWantedStars)\n邊緣威脅: \(model.hudEdgeThreat)"
            )
        case .audio:
            return (
                "Opus 48kHz Stereo 音訊緩衝",
                "摘要: \(model.acousticAlert.summaryZh)\n槍聲: \(model.acousticAlert.gunshotDetected ? model.acousticAlert.direction : "無") | 警笛: \(model.acousticAlert.sirenDetected ? "有" : "無")"
            )
        case .localVLM:
            return (
                model.lastLocalMetaInputSummary.isEmpty
                    ? "目標: \(model.shortTermGoal)\nJev 指派 FPS: \(String(format: "%.2f", model.jevRequestedVLMFPS)) (\(model.jevVLMFPSReason))"
                    : model.lastLocalMetaInputSummary,
                "狀態: \(model.localMetaVLMStatus) (\(Int(model.localMetaLatencyMs))ms)\n觀察: \(model.localMetaObservation)\n微目標: \(model.microGoal)\n建議: \(model.lastMetaHandling)"
            )
        case .system2:
            let s2 = model.system2State
            return (
                "長期目標: \(model.longTermGoal)\n短期目標: \(model.shortTermGoal)\n卡住分數: \(Int(s2.stuckScore * 100))%",
                "進度: \(s2.goalProgressPct)% (\(s2.status))\n距離評估: \(s2.distanceAssessment)\n卡住診斷: \(s2.stuckDiagnosis)\n下一步: \(s2.nextSteps.joined(separator: " → "))"
            )
        case .cloudBrain:
            return (
                "雲端許可: \(model.enginePreset.allowsCloud ? "允許" : "關閉") | Meta: \(model.isMetaAgentEnabled)\nSystem 2 升級門檻: stuck >= 68%",
                "雲端呼叫次數: \(model.cloudDebugHistory.count)\n救援中: \(model.activeRoute == "escalate_cloud")\n最新回覆: \(model.cloudDebugHistory.first?.rawResponseJSON.prefix(160) ?? "無")"
            )
        case .qteReflex:
            let cv = model.lastDirectCV
            return (
                String(format: "紅光=%.2f%% (門檻≥1.0%%) | □脈衝=%.2f%% (門檻≥0.8%%)\nS0模式=%@ | 動態=%.4f | VLM思考=%@",
                       cv.redGlowRatio * 100, cv.squarePinkRatio * 100, model.swiftS0Mode, model.latestSwiftS0MotionEnergy, String(model.microThought.prefix(36))),
                "觸發: \(model.isQTEActive) | 類型: \(model.activeQTEType)\n狀態: \(model.qteStatusText.isEmpty ? "待命" : model.qteStatusText)"
            )
        case .watchdog:
            return (
                String(format: "Swift S0 motionEnergy=%.4f @ 5Hz | 紅光=%.2f%% | □=%.2f%%",
                       model.latestSwiftS0MotionEnergy, model.lastDirectCV.redGlowRatio * 100, model.lastDirectCV.squarePinkRatio * 100),
                String(format: "低動態秒數: %.1fs (門檻 1.5s)\n觸發脫困: %@ | QTE轉交: %@\n訊息: %@",
                       model.stuckLowDiffSeconds, model.isWatchdogUnstuckActive ? "是" : "否", model.isQTEActive ? model.activeQTEType : "無", model.watchdogMessage.isEmpty ? "正常" : model.watchdogMessage)
            )
        case .s0Judge:
            return (
                "S0特徵 + YOLO(cvMode=\(model.lastANE.cvMode), 主角=\(model.lastANE.characterDetected)) + Jev(\(model.lastJev?.sceneState ?? "none")) + QTE(\(model.activeQTEType))",
                "防抖穩定模式: \(model.swiftS0Mode) (信心 \(Int(model.swiftS0ModeConf * 100))%)\n推論耗時: \(String(format: "%.1f µs", model.swiftS0InferMicros)) • 動態=\(String(format: "%.4f", model.latestSwiftS0MotionEnergy))"
            )
        case .utilityFSM:
            let scores = p.utilityScores.sorted(by: { $0.value > $1.value }).map { String(format: "%@=%.2f", $0.key, $0.value) }.joined(separator: ", ")
            let trans = model.recentSituationTransitions.prefix(3).map { "[\($0.timestamp)] \($0.from.displayZh)→\($0.to.displayZh)" }.joined(separator: "\n")
            return (
                "7 情境效用評分:\n\(scores.isEmpty ? "尚未計算" : scores)",
                "當前情境: \(p.situation.displayZh)\n跳轉次數: \(p.transitionCount)\n\(trans.isEmpty ? "尚無跳轉" : trans)"
            )
        case .jevFast:
            return (
                model.lastJevDebug?.inputPromptText ?? "引擎: \(model.model)\n目標: \(model.shortTermGoal)",
                model.lastJev.map {
                    "延遲: \(model.fastLoopLatencyMs)ms\n認知: \($0.situationLabel) | 意圖: \($0.intentLabel)\n路由: \($0.routeChoice) | 障礙: \($0.obstacleChoice) | 按鍵: \($0.buttonChoice)\n控VLM: \(String(format: "%.2f FPS", model.jevRequestedVLMFPS))"
                } ?? "待機"
            )
        case .hzScheduler:
            return (
                "情境: \(p.situation.displayZh) | 衝突風險: \(model.lastANE.frontCollisionRisk)",
                "檔位: \(b.tier.badgeText) (\(Int(b.targetHz))Hz)\nDepth=\(Int(b.depthHz))Hz  YOLO=\(Int(b.yoloHz))Hz  (OCR已移除)\n理由: \(b.reason)"
            )
        case .arbiter:
            return (
                "T0: \(p.track0State)\nT1: \(p.track1State)\nT2: \(p.track2State)",
                "勝出: \(p.winnerTrack)\n並行融合: \(p.isParallelFused) | 急煞: \(p.emergencyBrakeActive)\n耗時: \(String(format: "%.0f µs", p.arbiterMicros))"
            )
        case .r2Gate:
            return (
                "載具確認: \(model.isConfirmedDriving) | 分支: \(activeBranch.shortTag)",
                "攔截狀態: \(model.r2GateBlocked ? "已攔截" : "放行/鎖定中")\n說明: \(model.r2GateReason)"
            )
        case .outLStick:
            let p = polarStickSummary(x: model.leftStickX, y: model.leftStickY)
            return (
                "原始搖桿輸入 (x, y)：LX=\(String(format: "%+.2f", model.leftStickX))  LY=\(String(format: "%+.2f", model.leftStickY))",
                String(format: "極座標決策：%@ %+d° • r=%.2f\nChiaki raw LX=%d  LY=%d", p.arrow, p.deg, p.r, model.lastAppliedLX, model.lastAppliedLY)
            )
        case .outRStick:
            let p = polarStickSummary(x: model.rightStickX, y: model.rightStickY)
            return (
                "原始搖桿輸入 (x, y)：RX=\(String(format: "%+.2f", model.rightStickX))  RY=\(String(format: "%+.2f", model.rightStickY))",
                String(format: "極座標決策：%@ %+d° • r=%.2f", p.arrow, p.deg, p.r)
            )
        case .outTriggers:
            return (
                "經 R2/L2 安全閘門後輸出",
                "R2=\(model.lastAppliedR2)/255 (\(Int(Double(model.lastAppliedR2) / 2.55))%)\nL2=\(model.lastAppliedL2)/255 (\(Int(Double(model.lastAppliedL2) / 2.55))%)"
            )
        case .outButtons:
            return (
                "離散按鍵與 QTE 輸出",
                "目前按鍵: \(model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+"))\n控制模式: \(model.isLiveControl ? "LIVE" : "DRY")"
            )
        default:
            return (
                "目前分支: \(activeBranch.displayNameZh)",
                "理由: \(model.activeBranchOutputSummary)\n來源: \(model.currentDecisionSource)"
            )
        }
    }

    /// Lists every downstream decision node this node can conditionally activate, along with live condition status.
    private func conditionalTriggers(for id: NodeID) -> [ConditionalTrigger] {
        let cv = model.lastDirectCV
        let ane = model.lastANE
        let s2 = model.system2State
        let activeBranch = model.activeBranch
        let redPct = String(format: "%.2f%%", cv.redGlowRatio * 100)
        let pinkPct = String(format: "%.2f%%", cv.squarePinkRatio * 100)
        let vlmCombined = "\(model.localMetaObservation) \(model.microThought) \(model.lastMetaHandling)".lowercased()
        let vlmHasQTE = vlmCombined.contains("解鎖") || vlmCombined.contains("勾鎖") || vlmCombined.contains("開鎖")
            || vlmCombined.contains("旋轉右搖桿") || vlmCombined.contains("方塊") || vlmCombined.contains("掙脫")
            || vlmCombined.contains("lockpick")

        switch id {
        case .video:
            return [
                ConditionalTrigger(id: "v_cv01", target: .depth3d, fired: model.moduleToggles.enableDepthAnything && model.isAIRunning, condition: "AI啟動 且 DepthV2 開啟 (目前 \(ane.depthAvailable ? "已就緒" : "待命"))"),
                ConditionalTrigger(id: "v_cv02", target: .yolo, fired: model.moduleToggles.enableYOLO && model.isAIRunning, condition: "AI啟動 且 YOLO11n 開啟 (物件=\(ane.detectedObjects.count))"),
                ConditionalTrigger(id: "v_cv03", target: .hud, fired: model.moduleToggles.enableOCRHudCV && model.isConnected, condition: "已連線 且 HUD/CV 掃描開啟 (紅光=\(redPct), □=\(pinkPct))"),
                ConditionalTrigger(id: "v_cv04", target: .localVLM, fired: model.shouldRunLocalMetaVLM && model.isAIRunning, condition: "AI啟動 且 本地VLM啟用 (\(model.localMetaVLMStatus))"),
                ConditionalTrigger(id: "v_s001", target: .swiftS0, fired: model.moduleToggles.enableSwiftS0 && model.isAIRunning, condition: "零拷貝 PixelBuffer 就緒 (60Hz)")
            ]
        case .audio:
            return [
                ConditionalTrigger(id: "a_fm04", target: .brCombat, fired: model.acousticAlert.gunshotDetected, condition: "偵測槍聲 gunshot=\(model.acousticAlert.gunshotDetected) → 戰鬥交火"),
                ConditionalTrigger(id: "a_fm05", target: .brWanted, fired: model.acousticAlert.sirenDetected && model.hudWantedStars >= 1, condition: "警笛 siren=\(model.acousticAlert.sirenDetected) + 通緝★\(model.hudWantedStars) → 警星逃逸"),
                ConditionalTrigger(id: "a_s004", target: .hzScheduler, fired: model.acousticAlert.gunshotDetected || model.acousticAlert.sirenDetected, condition: "槍聲或警笛 → 喚醒 30Hz 高頻感知")
            ]
        case .brHuman:
            return [
                ConditionalTrigger(id: "h_ky03", target: .outLStick, fired: model.isHumanTakingOver, condition: "實體手把操作中 → P0 最高優先權直通左搖桿（繞過AI）"),
                ConditionalTrigger(id: "h_ky04", target: .outRStick, fired: model.isHumanTakingOver, condition: "實體手把操作中 → P0 直通右搖桿"),
                ConditionalTrigger(id: "h_ky05", target: .outTriggers, fired: model.isHumanTakingOver, condition: "實體手把操作中 → P0 直通 R2/L2 板機"),
                ConditionalTrigger(id: "h_ky06", target: .outButtons, fired: model.isHumanTakingOver, condition: "實體手把操作中 → P0 直通按鍵")
            ]
        case .depth3d:
            return [
                ConditionalTrigger(id: "d_s004", target: .hzScheduler, fired: ane.frontCollisionRisk, condition: "前方碰撞風險=\(ane.frontCollisionRisk) (中淨空 \(Int(ane.depthCenterOpen*100))%) → 急煞/升頻"),
                ConditionalTrigger(id: "d_ai03", target: .jevFast, fired: ane.depthAvailable, condition: "深度 L/C/R=\(Int(ane.depthLeftOpen*100))/\(Int(ane.depthCenterOpen*100))/\(Int(ane.depthRightOpen*100))% 餵入 S1"),
                ConditionalTrigger(id: "d_fm02", target: .brDriving, fired: activeBranch == .driving && ane.depthAvailable, condition: "駕駛分支中提供避障偏轉 \(String(format: "%+.2f", ane.depthSteerBias))")
            ]
        case .yolo:
            return [
                ConditionalTrigger(id: "y_s002", target: .s0Judge, fired: true, condition: "cvMode=\(ane.cvMode) 主角=\(ane.characterDetected) 物件=\(ane.detectedObjects.count) → 融合判定"),
                ConditionalTrigger(id: "y_ai03", target: .jevFast, fired: model.moduleToggles.enableLocalS1Jev, condition: "提供物件清單與主角框給本地 Jev S1"),
                ConditionalTrigger(id: "y_ky02", target: .r2Gate, fired: true, condition: "主角站立硬否決 / 載具置中評分 → 決定是否放行 R2/L2")
            ]
        case .hud:
            return [
                ConditionalTrigger(id: "hu_s003", target: .qteReflex, fired: cv.redGlowRatio >= 0.010 || cv.squarePinkRatio >= 0.008, condition: "紅光 \(redPct) ≥ 1.0% (勾鎖) 或 □脈衝 \(pinkPct) ≥ 0.8% (方塊) → 觸發 QTE"),
                ConditionalTrigger(id: "hu_fm05", target: .brWanted, fired: model.hudWantedStars >= 1, condition: "通緝星數 ★\(model.hudWantedStars) ≥ 1 → 警星逃逸"),
                ConditionalTrigger(id: "hu_fm04", target: .brCombat, fired: model.hudEdgeThreat != "none" || ane.lightweightCV.hud.takingDamage, condition: "邊緣紅傷=\(model.hudEdgeThreat) / 受擊=\(ane.lightweightCV.hud.takingDamage) → 戰鬥")
            ]
        case .localVLM:
            return [
                ConditionalTrigger(id: "vlm_ai03", target: .jevFast, fired: isVLMActive && model.moduleToggles.enableLocalS1Jev && (!model.microGoal.isEmpty || !model.localMetaObservation.isEmpty), condition: "注入 VLM 場景觀察與微目標「\(model.microGoal.prefix(20))」給 AI03 Jev 決策"),
                ConditionalTrigger(id: "vlm_ai01", target: .system2, fired: !model.localMetaObservation.isEmpty, condition: "合併輸出進度 \(s2.goalProgressPct)% 與微目標 → 更新 System 2"),
                ConditionalTrigger(id: "vlm_s003", target: .qteReflex, fired: vlmHasQTE, condition: "觀察/思考含「解鎖/勾鎖/旋轉右搖桿/方塊/掙脫」(\(vlmHasQTE ? "命中！" : "未命中")) → 觸發 QTE"),
                ConditionalTrigger(id: "vlm_ky02", target: .r2Gate, fired: true, condition: "VLM 場景語意（車外步行/停放車輛/解鎖）否決誤判駕駛"),
                ConditionalTrigger(id: "vlm_fm06", target: .brMenu, fired: activeBranch == .menuOCR, condition: "選單畫面時啟動無 OCR 視覺選單導航")
            ]
        case .system2:
            return [
                ConditionalTrigger(id: "s2_ai02", target: .cloudBrain, fired: model.enginePreset.allowsCloud && s2.stuckScore >= 0.65, condition: "允許雲端=\(model.enginePreset.allowsCloud) 且 卡住指數 \(Int(s2.stuckScore*100))% ≥ 65% → 雲端救援"),
                ConditionalTrigger(id: "s2_ai03", target: .jevFast, fired: !model.microGoal.isEmpty, condition: "下發微目標「\(model.microGoal.prefix(22))」給 S1"),
                ConditionalTrigger(id: "s2_s001", target: .swiftS0, fired: true, condition: "下發建議技能 [\(s2.recommendedSkill)] 調整速度與停止策略")
            ]
        case .cloudBrain:
            return [
                ConditionalTrigger(id: "c3_ai01", target: .system2, fired: model.metaAgentCallCount > 0, condition: "雲端稽核結果寫回長期策略與微目標 (累計 \(model.metaAgentCallCount) 次)"),
                ConditionalTrigger(id: "c3_ky01", target: .arbiter, fired: model.enginePreset == .cloudJevFlash, condition: "純雲端動作塊模式時直接驅動 60Hz EMA 仲裁層")
            ]
        case .jevFast:
            return [
                ConditionalTrigger(id: "j_s002", target: .s0Judge, fired: model.lastJev != nil, condition: "scene=\(model.lastJev?.sceneState ?? "none") 參與三路共識融合"),
                ConditionalTrigger(id: "j_fm00", target: .utilityFSM, fired: model.lastJev != nil, condition: "意圖=\(model.lastJev?.intentLabel ?? "none") 路由=\(model.lastJev?.routeChoice ?? "none")"),
                ConditionalTrigger(id: "j_cv04", target: .localVLM, fired: true, condition: "動態控制 VLM 請求頻率 \(String(format: "%.2fHz", model.jevRequestedVLMFPS))")
            ]
        case .watchdog:
            return [
                ConditionalTrigger(id: "wd_s003", target: .qteReflex, fired: model.isQTEActive || vlmHasQTE || cv.redGlowRatio >= 0.010 || cv.squarePinkRatio >= 0.008, condition: "卡住且偵測到紅光(\(redPct))/方塊(\(pinkPct))/VLM解鎖/按△後靜止 → 主動轉交 QTE 解鎖！"),
                ConditionalTrigger(id: "wd_fm01", target: .brReflex, fired: model.isWatchdogUnstuckActive, condition: "非 QTE 且畫面靜止 \(String(format: "%.1fs", model.stuckLowDiffSeconds)) ≥ 1.5s → 倒車轉向強制脫困")
            ]
        case .swiftS0:
            return [
                ConditionalTrigger(id: "s0_s002", target: .s0Judge, fired: true, condition: "60Hz 零拷貝特徵 + 防抖模式 \(model.swiftS0Mode) (\(Int(model.swiftS0ModeConf*100))%) → 融合判定"),
                ConditionalTrigger(id: "s0_s003", target: .qteReflex, fired: model.swiftS0Mode == "qte" || model.swiftS0Mode == "qte_cv", condition: "偵測到純 CV QTE (mode=\(model.swiftS0Mode)) → 立刻進 QTE 反射"),
                ConditionalTrigger(id: "s0_ky01", target: .arbiter, fired: model.isAIRunning, condition: "輸出 Track 1 60Hz 控制向量進安全仲裁層")
            ]
        case .s0Judge:
            return [
                ConditionalTrigger(id: "j2_s003", target: .qteReflex, fired: model.isQTEActive || model.swiftS0Mode == "qte" || model.swiftS0Mode == "qte_cv", condition: "mode=\(model.swiftS0Mode) / QTE=\(model.isQTEActive) → 優先搶佔進入 QTE"),
                ConditionalTrigger(id: "j2_fm00", target: .utilityFSM, fired: model.isAIRunning, condition: "防抖後穩定模式 \(model.swiftS0Mode) (\(Int(model.swiftS0ModeConf*100))%) → 驅動情境路由 FSM"),
                ConditionalTrigger(id: "j2_ky02", target: .r2Gate, fired: true, condition: "提供穩定駕駛/步行評分給 R2/L2 安全閘")
            ]
        case .qteReflex:
            return [
                ConditionalTrigger(id: "q_fm01", target: .brReflex, fired: model.isQTEActive, condition: "QTE=\(model.activeQTEType) 啟用中 → P1 最高優先權搶佔 (暫停 Depth/YOLO/Watchdog)"),
                ConditionalTrigger(id: "q_ky04", target: .outRStick, fired: model.activeQTEType == "lockpick_r" || model.activeQTEType == "key_cloner", condition: "lockpick_r (100°/s 掃描 → 19°/s 逼近 → 紅光死鎖) → 直驅右搖桿"),
                ConditionalTrigger(id: "q_ky06", target: .outButtons, fired: model.activeQTEType == "mash_square" || model.activeQTEType.hasPrefix("prompt_tap:"), condition: "mash_square → 15Hz 連點 □ 掙脫打架 / 瞬時按鍵提示")
            ]
        case .hzScheduler:
            let b = model.perceptionBudget
            return [
                ConditionalTrigger(id: "hz_cv01", target: .depth3d, fired: b.depthHz > 0, condition: "動態分配 DepthV2 頻率 \(Int(b.depthHz))Hz"),
                ConditionalTrigger(id: "hz_cv02", target: .yolo, fired: b.yoloHz > 0, condition: "動態分配 YOLO11n 頻率 \(Int(b.yoloHz))Hz"),
                ConditionalTrigger(id: "hz_fm00", target: .utilityFSM, fired: true, condition: "檔位 \(b.tier.badgeText) 同步節奏給 FSM")
            ]
        case .utilityFSM:
            return [
                ConditionalTrigger(id: "f_fm01", target: .brReflex, fired: activeBranch == .reflexInterrupt || model.isQTEActive || model.isWatchdogUnstuckActive, condition: "QTE(\(model.activeQTEType)) 或 Watchdog 啟動 → P1 反射搶佔"),
                ConditionalTrigger(id: "f_fm02", target: .brDriving, fired: activeBranch == .driving, condition: "載具確認=\(model.isConfirmedDriving) 且無通緝 → 駕駛控車"),
                ConditionalTrigger(id: "f_fm03", target: .brOnFoot, fired: activeBranch == .onFootCV, condition: "車外步行狀態（強制鎖禁 R2/L2）→ 步行探索"),
                ConditionalTrigger(id: "f_fm04", target: .brCombat, fired: activeBranch == .combat, condition: "受擊/槍聲/戰鬥分數達標 → 戰鬥交火"),
                ConditionalTrigger(id: "f_fm05", target: .brWanted, fired: activeBranch == .wantedEvasion, condition: "通緝 ★\(model.hudWantedStars) ≥ 1 → 警星逃逸"),
                ConditionalTrigger(id: "f_fm06", target: .brMenu, fired: activeBranch == .menuOCR, condition: "偵測選單介面 → VLM 選單導航"),
                ConditionalTrigger(id: "f_fm07", target: .brCutscene, fired: activeBranch == .cutsceneDialogue, condition: "黑邊過場動畫 → 劇情待機")
            ]
        case .brReflex, .brDriving, .brOnFoot, .brCombat, .brWanted, .brMenu, .brCutscene:
            let isCur: Bool = {
                switch id {
                case .brReflex: return activeBranch == .reflexInterrupt || model.isQTEActive || model.isWatchdogUnstuckActive
                case .brDriving: return activeBranch == .driving
                case .brOnFoot: return activeBranch == .onFootCV
                case .brCombat: return activeBranch == .combat
                case .brWanted: return activeBranch == .wantedEvasion
                case .brMenu: return activeBranch == .menuOCR
                case .brCutscene: return activeBranch == .cutsceneDialogue
                default: return false
                }
            }()
            return [
                ConditionalTrigger(id: "b_ky01", target: .arbiter, fired: isCur, condition: isCur ? "目前作用中分支 → 輸出動作指令至安全仲裁層" : "未選中此分支（待命）"),
                ConditionalTrigger(id: "b_ky02", target: .r2Gate, fired: isCur && (id == .brDriving || id == .brOnFoot || id == .brCombat || id == .brWanted), condition: "板機 R2/L2 須經安全閘門審核放行")
            ]
        case .arbiter:
            return [
                ConditionalTrigger(id: "ar_ky02", target: .r2Gate, fired: model.isAIRunning, condition: "Track 勝出 \(model.parallelSnapshot.winnerTrack) → 送交 R2/L2 安全閘審查"),
                ConditionalTrigger(id: "ar_ky03", target: .outLStick, fired: model.lastAppliedLX != 0 || model.lastAppliedLY != 0, condition: "輸出左搖桿極座標角度與振幅"),
                ConditionalTrigger(id: "ar_ky04", target: .outRStick, fired: abs(model.rightStickX) > 0.02 || abs(model.rightStickY) > 0.02, condition: "輸出右搖桿視角／勾鎖角度"),
                ConditionalTrigger(id: "ar_ky06", target: .outButtons, fired: !model.activeKeys.isEmpty, condition: "輸出按鍵指令（\(model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+"))）")
            ]
        case .r2Gate:
            return [
                ConditionalTrigger(id: "rg_ky05", target: .outTriggers, fired: !model.r2GateBlocked && (model.lastAppliedR2 > 0 || model.lastAppliedL2 > 0), condition: model.r2GateBlocked ? "🔒 已攔截（步行/QTE 禁開槍）→ R2=0 L2=0" : "✅ 放行板機 R2=\(model.lastAppliedR2) L2=\(model.lastAppliedL2)")
            ]
        case .outLStick, .outRStick, .outTriggers, .outButtons:
            return []
        }
    }
}
