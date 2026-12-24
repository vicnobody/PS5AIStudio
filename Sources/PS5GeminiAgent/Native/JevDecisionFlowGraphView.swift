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

/// 4-Stage 12-Node Lean ComfyUI-Style Live Decision Node Graph for PS5 AI Studio.
///
/// Pruned all redundant non-combat nodes (Before/After, Cloud S3, Local Jev S1, Audio IN02,
/// YOLO26-Sem, System 2, S0+YOLO+Jev Fusion, and legacy 8-branch FSM spaghetti) so ONLY
/// real combat-effective stages remain:
///   Stage 01: 感知輸入 (Input & ANE/CV)        — 6 nodes (IN01 H.264, IN03 實體手把 P0, CV01 3F DepthV2 TTC, CV02 YOLO+FastViT, CV03 HUD/小地圖/鎖環, CV05 MobileCLIP-S0)
///   Stage 02: 統一空間融合 (Unified BEV)       — 2 nodes (BEV01 統一 BEV 路徑規劃, WD01 脫困與 QTE 監控)
///   Stage 03: 雙模互斥大腦 (Dual-Mode Brain)   — 2 nodes (S001 60Hz S0 單一任務機 vs VLM01 選單專屬 OCR+VLM)
///   Stage 04: 仲裁與手把輸出 (Arbiter & Pad)   — 2 nodes (KY01 安全仲裁＋R2/L2安全閘, KY02 DualSense 60Hz 統一輸出)
///
/// Visual Rules:
/// - Zero outer stage framing boxes so any empty canvas area pans/drags smoothly.
/// - Inactive nodes stay dim (0.45 opacity); only active nodes illuminate and glow.
/// - Every node displays live `Hz • N次` from `model.computeProfiler.blockStat(id)`.
/// - Bézier wires are ONLY rendered when live data is genuinely flowing.
struct JevDecisionFlowGraphView: View {
    let model: NativePS5StudioModel
    var inspectorOnly: Bool = false
    var fillHeight: Bool = false
    @State private var zoomScale: CGFloat = 0.90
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

    // MARK: - 12 Core Nodes across 4 Lean Stages

    private enum NodeID: String, CaseIterable, Identifiable {
        // Stage 01 (Col 0): Input & ANE/CV Perception — 6 nodes
        case video, brHuman, depth3d, yolo, hud, clip
        // Stage 02 (Col 1): Unified BEV Spatial Fusion & Reflex Monitor — 2 nodes
        case bevPlan, watchdog
        // Stage 03 (Col 2): Dual-Mode Mutually Exclusive Brain — 2 nodes
        case swiftS0, localVLM
        // Stage 04 (Col 3): Safety Arbiter & 60Hz DualSense Output — 2 nodes
        case arbiter, outPad

        var id: String { rawValue }

        var shortCode: String {
            switch self {
            case .video: return "IN01"
            case .brHuman: return "IN03"
            case .depth3d: return "CV01"
            case .yolo: return "CV02"
            case .hud: return "CV03"
            case .clip: return "CV05"
            case .bevPlan: return "BEV01"
            case .watchdog: return "WD01"
            case .swiftS0: return "S001"
            case .localVLM: return "VLM01"
            case .arbiter: return "KY01"
            case .outPad: return "KY02"
            }
        }

        var displayLabel: String {
            switch self {
            case .video: return "H.264 視訊流"
            case .brHuman: return "實體手把 P0"
            case .depth3d: return "3F DepthV2 TTC"
            case .yolo: return "YOLO + FastViT"
            case .hud: return "HUD / 小地圖 / 鎖環"
            case .clip: return "MobileCLIP-S0"
            case .bevPlan: return "統一 BEV 路徑規劃"
            case .watchdog: return "脫困與 QTE 監控"
            case .swiftS0: return "60Hz S0 單一任務機"
            case .localVLM: return "選單專屬 OCR+VLM"
            case .arbiter: return "安全仲裁＋R2安全閘"
            case .outPad: return "DualSense 60Hz 輸出"
            }
        }

        var statBlockID: String {
            switch self {
            case .video: return "video"
            case .brHuman: return "br_human"
            case .depth3d: return "depth3d"
            case .yolo: return "yolo"
            case .hud: return "hud"
            case .clip: return "clip"
            case .bevPlan: return "bevPlan"
            case .watchdog: return "watchdog"
            case .swiftS0: return "swiftS0"
            case .localVLM: return "localVLM"
            case .arbiter: return "arbiter"
            case .outPad: return "out_lstick"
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
        let progressBarValue: Double?
    }

    private struct WireSpec {
        let from: NodeID
        let to: NodeID
        let color: Color
        let active: Bool
        let gutterIndex: Int
    }

    private let stages: [StageSpec] = [
        StageSpec(col: 0, index: "01", title: "感知與輸入", subtitle: "60Hz 串流 + ANE CV", icon: "eye.fill", tint: .cyan, rowCount: 6, isDecoupled: false),
        StageSpec(col: 1, index: "02", title: "統一 BEV 融合", subtitle: "空間規劃 + 反射監控", icon: "map.fill", tint: .teal, rowCount: 2, isDecoupled: false),
        StageSpec(col: 2, index: "03", title: "雙模互斥大腦", subtitle: "遊戲S0 ∥ 選單VLM", icon: "bolt.fill", tint: .mint, rowCount: 2, isDecoupled: false),
        StageSpec(col: 3, index: "04", title: "仲裁與手把輸出", subtitle: "60Hz 安全閘 + DualSense", icon: "gamecontroller.fill", tint: .green, rowCount: 2, isDecoupled: false),
    ]

    // MARK: - Layout Geometry (Vertically Centered Columns, Generous Drag Whitespace)

    private let nodeW: CGFloat = 212
    private let nodeH: CGFloat = 78
    private let colGap: CGFloat = 108
    private let denseRowGap: CGFloat = 16
    private let sparseRowGap: CGFloat = 68
    private let headerH: CGFloat = 40
    private let headerGap: CGFloat = 18
    private let padX: CGFloat = 48
    private let padY: CGFloat = 34

    private let cardSurface = Color(red: 16.0 / 255.0, green: 22.0 / 255.0, blue: 36.0 / 255.0)
    private let canvasSurface = Color(red: 9.0 / 255.0, green: 13.0 / 255.0, blue: 22.0 / 255.0)
    private let outerSurface = Color(red: 12.0 / 255.0, green: 17.0 / 255.0, blue: 28.0 / 255.0)

    private var nodesAreaH: CGFloat {
        6 * nodeH + 5 * denseRowGap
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
        col == 0 ? denseRowGap : sparseRowGap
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
        return model.activeBranch
    }

    private func polarStickSummary(x: Double, y: Double) -> (arrow: String, deg: Int, r: Double) {
        let r = min(1.0, hypot(x, y))
        guard r >= 0.03 else { return ("•", 0, 0.0) }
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
        return String(format: "%@ %+d° r=%.2f", p.arrow, p.deg, p.r)
    }

    private func liveHz(_ blockID: String) -> Double {
        model.computeProfiler.blockStat(blockID).hz
    }

    private var isVideoActive: Bool { model.isConnected && model.streamFPS > 0 }
    private var isHumanDirectActive: Bool { model.physicalControllerConnected && model.isHumanTakingOver }
    private var isDepthActive: Bool { isVideoActive && liveHz("depth3d") > 0 }
    private var isYoloActive: Bool { isVideoActive && (liveHz("yolo") > 0 || liveHz("vit") > 0) }
    private var isHUDActive: Bool { isVideoActive && model.moduleToggles.enableOCRHudCV && (liveHz("hud") > 0 || model.screenHUDState.hasUrgentPrompt) }
    private var isClipActive: Bool { isVideoActive && liveHz("clip") > 0 }
    private var isBEVActive: Bool { model.moduleToggles.enableBEVFeedback && isVideoActive && (model.liveBEVLocalPlan.valid || liveHz("bevPlan") > 0) }
    private var isWatchdogOrQTEActive: Bool { model.isQTEActive || model.isWatchdogUnstuckActive }

    private var isMenuVLMModeActive: Bool {
        model.isAIRunning && !isHumanDirectActive
            && (activeBranch == .menuOCR || model.localMetaSceneState == "menu")
    }

    private var isS0GameplayActive: Bool {
        isVideoActive && model.isAIRunning && !isHumanDirectActive && !isMenuVLMModeActive
            && (liveHz("swiftS0") > 0 || liveHz("arbiter") > 0 || model.isQTEActive)
    }

    private var isVLMActive: Bool {
        model.shouldRunLocalMetaVLM && model.isAIRunning && model.moduleToggles.enableLocalS2VLM
            && (isMenuVLMModeActive || liveHz("localVLM") > 0 || model.localMetaVLMStatus.contains("推理"))
    }

    private var isArbiterActive: Bool {
        isVideoActive && model.isAIRunning && !isHumanDirectActive && (isS0GameplayActive || isMenuVLMModeActive || model.r2GateBlocked)
    }

    private var hasLStickAction: Bool {
        (isArbiterActive || isHumanDirectActive) && (abs(model.leftStickX) > 0.031 || abs(model.leftStickY) > 0.031 || abs(model.lastAppliedLX) > 1000)
    }

    private var hasRStickAction: Bool {
        (isArbiterActive || isHumanDirectActive) && (abs(model.rightStickX) > 0.031 || abs(model.rightStickY) > 0.031)
    }

    private var hasTriggerAction: Bool {
        (isArbiterActive || isHumanDirectActive) && (model.lastAppliedR2 > 5 || model.lastAppliedL2 > 5)
    }

    private var hasButtonAction: Bool {
        (isArbiterActive || isHumanDirectActive) && !model.activeKeys.isEmpty
    }

    private var hasAnyAction: Bool {
        hasLStickAction || hasRStickAction || hasTriggerAction || hasButtonAction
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

    // MARK: - Build 12 Lean Nodes across 4 Stages

    private func buildNodes() -> [NodeSpec] {
        buildStage1PerceptionNodes()
            + buildStage2FusionNodes()
            + buildStage3DualBrainNodes()
            + buildStage4OutputNodes()
    }

    /// Stage 01 (Col 0): Input & ANE/CV Perception (6 nodes)
    private func buildStage1PerceptionNodes() -> [NodeSpec] {
        let b = model.perceptionBudget
        let hpText = model.hudHealthBars >= 0
            ? "HP \(model.hudHealthBars)/\(model.hudHealthMaxBars)格"
            : "HP滿"
        let vitTag = model.lastANE.multiTileVision.vitGlobalLabel.isEmpty
            ? "FastViT 待命"
            : "ViT: \(model.lastANE.multiTileVision.vitGlobalLabel)"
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
                id: .brHuman, col: 0, row: 1,
                title: "實體手把 (P0)", icon: "gamecontroller.fill",
                badge: isHumanDirectActive ? "直通中" : (model.physicalControllerConnected ? "連線" : "離線"),
                line1: model.physicalControllerConnected ? "DualSense 已連線" : "未連接實體手把",
                line2: isHumanDirectActive ? "最高優先權直通輸出" : "隨時接管待命",
                tint: .pink, active: isHumanDirectActive
            ),
            makeNode(
                id: .depth3d, col: 0, row: 2,
                title: "3F DepthV2 TTC", icon: "cube.transparent",
                badge: b.enableDepth ? "\(Int(b.depthHz))Hz" : "OFF",
                line1: String(format: "L%.1f  C%.1f  R%.1f", model.lastANE.depthLeftOpen, model.lastANE.depthCenterOpen, model.lastANE.depthRightOpen),
                line2: model.lastANE.frontCollisionRisk ? "⚠️ 前方 TTC 防撞預警" : "3 幀平滑深度通路開闊",
                tint: .teal, active: isDepthActive
            ),
            makeNode(
                id: .yolo, col: 0, row: 3,
                title: "YOLO + FastViT", icon: "viewfinder",
                badge: b.enableYOLO ? "\(Int(b.yoloHz))Hz" : "OFF",
                line1: "物件 \(model.lastANE.detectedObjects.count) • \(model.lastANE.objectLatencyMs)ms • 主角 \(model.lastANE.characterDetected ? "Y" : "N")",
                line2: String(vitTag.prefix(24)),
                tint: .orange, active: isYoloActive
            ),
            makeNode(
                id: .hud, col: 0, row: 4,
                title: "HUD / 小地圖 / 鎖環", icon: "heart.text.square.fill",
                badge: model.screenHUDState.hasUrgentPrompt ? "⚡\(model.screenHUDState.centerPromptButton.uppercased())" : "★\(model.hudWantedStars)",
                line1: "\(hpText) • GPS \(model.minimapHasDestination ? "有線" : "無線")",
                line2: model.screenHUDState.hasUrgentPrompt ? "畫面提示 \(model.screenHUDState.centerPromptButton)" : "60Hz 像素＋勾鎖紅光",
                tint: model.screenHUDState.hasUrgentPrompt ? .red : (model.hudWantedStars > 0 ? .yellow : .green),
                active: isHUDActive
            ),
            makeNode(
                id: .clip, col: 0, row: 5,
                title: "MobileCLIP-S0", icon: "eye.trianglebadge.exclamationmark",
                badge: isClipActive ? "\(model.lastANE.multiTileVision.latencyMs)ms" : "OFF",
                line1: isClipActive ? (model.lastANE.multiTileVision.topClipConcepts.first ?? "5切片零樣本語意") : "待機（未呼叫）",
                line2: model.liveIntentTargetLock.active
                    ? "🎯 \(String(model.liveIntentTargetLock.targetLabel.prefix(16)))"
                    : (model.lastANE.multiTileVision.isSemanticStuck ? "⚠️ 語意卡死偵測" : "18 類 GTA 語意輔助"),
                tint: .cyan, active: isClipActive
            ),
        ]
    }

    /// Stage 02 (Col 1): Unified BEV Spatial Fusion & Reflex Watchdog (2 nodes)
    private func buildStage2FusionNodes() -> [NodeSpec] {
        let bevEnabled = model.moduleToggles.enableBEVFeedback
        let plan = model.liveBEVLocalPlan
        let bevBadge: String = {
            if !bevEnabled { return "OFF" }
            if !plan.valid { return "待機" }
            if plan.blockedAhead { return "🚧受阻" }
            return String(format: "%+.1fm", plan.avoidShiftM)
        }()
        let bevLine1 = !bevEnabled
            ? "已關閉（不參與控制回饋）"
            : (plan.valid
                ? String(format: "偏移 %+.1fm • 淨空 %.1fm • 轉向 %+.2f", plan.avoidShiftM, min(40.0, plan.minClearanceM), plan.bevSteer)
                : "等待小地圖 GPS 與障礙物投影")
        let bevLine2 = !bevEnabled
            ? "目前改由 GPS 路線 + 最深 Depth 直餵 S0"
            : "記憶物件 \(model.lastANE.worldMemory.count) • 規劃點 \(plan.plannedPoints.count) → 直餵 S0"

        return [
            makeNode(
                id: .bevPlan, col: 1, row: 0,
                title: bevEnabled ? "統一 BEV 路徑規劃" : "BEV 路徑規劃 (停用)", icon: "map.fill",
                badge: bevBadge,
                line1: bevLine1,
                line2: bevLine2,
                tint: !bevEnabled ? .gray : (plan.blockedAhead ? .orange : .teal),
                active: isBEVActive
            ),
            makeNode(
                id: .watchdog, col: 1, row: 1,
                title: "脫困與 QTE 監控", icon: "bolt.shield.fill",
                badge: model.isQTEActive ? "QTE" : (model.isWatchdogUnstuckActive ? "STUCK" : "OK"),
                line1: model.isQTEActive
                    ? "⚡ 執行 QTE：\(model.activeQTEType)"
                    : String(format: "靜止 %.1fs • 紅光 %.1f%%", model.stuckLowDiffSeconds, model.lastDirectCV.redGlowRatio * 100),
                line2: model.isQTEActive ? "P1 最高優先權搶佔 (勾鎖/按鍵)" : (model.watchdogMessage.isEmpty ? "畫面動態正常" : String(model.watchdogMessage.prefix(20))),
                tint: model.isQTEActive ? .red : .orange,
                active: isWatchdogOrQTEActive
            ),
        ]
    }

    /// Stage 03 (Col 2): Dual-Mode Mutually Exclusive Brain (2 nodes)
    private func buildStage3DualBrainNodes() -> [NodeSpec] {
        return [
            makeNode(
                id: .swiftS0, col: 2, row: 0,
                title: "60Hz S0 單一任務機", icon: "bolt.fill",
                badge: isS0GameplayActive ? (model.isConfirmedDriving ? "駕駛" : "步行") : (isMenuVLMModeActive ? "互斥暫停" : "待機"),
                line1: "單一主控：\(model.activeBranch.displayNameZh) • \(String(format: "%.0fµs", model.swiftS0ExtractMicros))",
                line2: model.activeBranchOutputSummary.isEmpty
                    ? (model.minimapHasDestination ? "📍 \(model.minimapDestSummary)" : (model.moduleToggles.enableBEVFeedback ? "尋車→勾鎖→點火→BEV巡航" : "尋車→勾鎖→點火→純路線+深度"))
                    : String(model.activeBranchOutputSummary.prefix(22)),
                tint: .mint,
                active: isS0GameplayActive
            ),
            makeNode(
                id: .localVLM, col: 2, row: 1,
                title: "選單專屬 OCR+VLM", icon: "sparkles.rectangle.stack",
                badge: isMenuVLMModeActive ? "獨佔選單" : (model.localMetaSceneState == "unknown" ? "待命" : model.localMetaSceneState),
                line1: isMenuVLMModeActive
                    ? "地圖/選單專屬代理 • \(Int(model.localMetaLatencyMs))ms"
                    : "遊戲中與 S0 互斥（不經 Jev）",
                line2: model.localMetaObservation.isEmpty ? model.localMetaVLMStatus : String(model.localMetaObservation.prefix(22)),
                tint: .purple,
                active: isVLMActive,
                isDecoupled: true
            ),
        ]
    }

    /// Stage 04 (Col 3): Safety Arbiter & Unified 60Hz DualSense Output (2 nodes)
    private func buildStage4OutputNodes() -> [NodeSpec] {
        let p = model.parallelSnapshot
        let stickStr = "L:\(formatPolarStick(x: model.leftStickX, y: model.leftStickY))"
        let trigStr = "R2 \(Int(Double(model.lastAppliedR2) / 2.55))% L2 \(Int(Double(model.lastAppliedL2) / 2.55))%"
        let keyStr = model.activeKeys.isEmpty ? "無鍵" : Array(model.activeKeys).sorted().joined(separator: "+")
        return [
            makeNode(
                id: .arbiter, col: 3, row: 0,
                title: "安全仲裁＋R2安全閘", icon: "lock.shield.fill",
                badge: model.r2GateBlocked ? "BLOCK" : (model.isConfirmedDriving ? "OPEN" : "LOCK"),
                line1: p.emergencyBrakeActive ? "🛑 緊急防撞覆寫" : "\(p.winnerTrack) • \(String(format: "%.0fµs", p.arbiterMicros))",
                line2: model.r2GateBlocked ? String(model.r2GateReason.prefix(22)) : (model.isConfirmedDriving ? "載具油門放行 • 防卡牆" : "步行防誤射保護鎖定"),
                tint: model.r2GateBlocked || p.emergencyBrakeActive ? .red : .green,
                active: isArbiterActive
            ),
            makeNode(
                id: .outPad, col: 3, row: 1,
                title: "DualSense 60Hz 輸出", icon: "gamecontroller.fill",
                badge: model.isLiveControl ? (hasAnyAction ? "LIVE" : "IDLE") : "DRY",
                line1: "\(stickStr) • \(trigStr)",
                line2: "按鍵：\(keyStr)",
                tint: isHumanDirectActive ? .pink : .yellow,
                active: hasAnyAction
            ),
        ]
    }

    // MARK: - Active-Only Left -> Right Wires

    private func buildWires() -> [WireSpec] {
        return [
            // Stage 01 Perception -> Stage 02 Unified BEV & Watchdog/QTE
            WireSpec(from: .video, to: .bevPlan, color: .cyan, active: isVideoActive && isBEVActive, gutterIndex: 0),
            WireSpec(from: .depth3d, to: .bevPlan, color: .teal, active: isDepthActive && isBEVActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .bevPlan, color: .orange, active: isYoloActive && isBEVActive, gutterIndex: 0),
            WireSpec(from: .hud, to: .bevPlan, color: .green, active: isHUDActive && isBEVActive, gutterIndex: 0),
            WireSpec(from: .hud, to: .watchdog, color: .red, active: isHUDActive && isWatchdogOrQTEActive, gutterIndex: 1),
            WireSpec(from: .clip, to: .watchdog, color: .cyan, active: isClipActive && (model.lastANE.multiTileVision.isSemanticStuck || isWatchdogOrQTEActive), gutterIndex: 0),

            // P0 Physical Human Controller -> Direct Bypass to Stage 04 DualSense Output!
            WireSpec(from: .brHuman, to: .outPad, color: .pink, active: isHumanDirectActive && hasAnyAction, gutterIndex: 0),

            // Stage 01 Video -> Stage 03 Menu-Only VLM (mutually exclusive direct path!)
            WireSpec(from: .video, to: .localVLM, color: .purple, active: isVideoActive && isVLMActive, gutterIndex: 0),

            // Stage 02 Fusion -> Stage 03 60Hz S0 Single Task Controller
            WireSpec(from: .bevPlan, to: .swiftS0, color: .teal, active: isBEVActive && isS0GameplayActive, gutterIndex: 0),
            WireSpec(from: .depth3d, to: .swiftS0, color: .cyan, active: !model.moduleToggles.enableBEVFeedback && isDepthActive && isS0GameplayActive, gutterIndex: 1),
            WireSpec(from: .hud, to: .swiftS0, color: .green, active: !model.moduleToggles.enableBEVFeedback && isHUDActive && isS0GameplayActive, gutterIndex: 1),
            WireSpec(from: .watchdog, to: .swiftS0, color: .orange, active: isWatchdogOrQTEActive && isS0GameplayActive, gutterIndex: 0),

            // Stage 03 Dual-Mode Brain -> Stage 04 Safety Arbiter -> 60Hz Output
            WireSpec(from: .swiftS0, to: .arbiter, color: .mint, active: isS0GameplayActive && isArbiterActive, gutterIndex: 0),
            WireSpec(from: .localVLM, to: .arbiter, color: .purple, active: isMenuVLMModeActive && isArbiterActive, gutterIndex: 0),
            WireSpec(from: .arbiter, to: .outPad, color: .green, active: isArbiterActive && hasAnyAction, gutterIndex: 0),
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
            leanFourStageTreeView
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
                Text("☁️ 4-Tier 純雲端決策樹")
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
                    title: "🎮 PS5 60Hz 串流 ＋ ⚡ 極輕量安全感測",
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
                    title: "🧠 Cloud Thinking 糾錯與長程規劃",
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

    private var leanFourStageTreeView: some View {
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
            .frame(height: fillHeight ? nil : min(620, canvasH * zoomScale + 12))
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

    // MARK: - Inspector Sidebar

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
                Text("點選精簡決策樹任一節點檢視")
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
                Text("點擊左側 12 個核心節點，即時檢視輸入、輸出與下游路由")
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            fixedInspectorSection(title: "🔀 接續節點 (Next Nodes)", tint: .cyan, height: nextH) {
                Text("已移除冗餘節點（Jev / Before-After / Cloud S3 / Audio / 舊多分支）")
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
                        Text(spec.active ? "運作中" : "待機")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundColor(spec.active ? .mint : .secondary)
                    }
                    Spacer()
                }
                .frame(height: 18)
            }
            .frame(height: headerBlockH)

            fixedInspectorSection(title: "📥 輸入 (Input)", tint: .mint, height: inH) {
                Text(inText)
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.90))
                    .textSelection(.enabled)
            }

            fixedInspectorSection(title: "📤 輸出 (Output)", tint: .yellow, height: outH) {
                Text(outText)
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.92))
                    .textSelection(.enabled)
            }

            fixedInspectorSection(title: "🔀 接續節點 (\(triggers.count) 項 • 點擊跳轉)", tint: .cyan, height: nextH) {
                if triggers.isEmpty {
                    Text("終端輸出節點（直接送往 PS5 DualSense 60Hz）")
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

    // MARK: - Top Toolbar & Canvas

    private func topToolbar(activeNodeCount: Int, totalNodes: Int, activeWireCount: Int) -> some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Circle()
                    .fill(hasAnyAction ? Color.mint : Color.white.opacity(0.22))
                    .frame(width: 7, height: 7)
                Text("4-Stage 精簡核心決策流 (12 節點)")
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

            Text("拖曳空白處平移 • 滾輪/雙指縮放 • 雙擊歸位")
                .font(.system(size: 9.5))
                .foregroundColor(.secondary)
                .lineLimit(1)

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
                    zoomScale = 0.90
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
                dotGridCanvas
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

    private var dotGridCanvas: some View {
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
                let isSkipStage = abs(dst.col - src.col) > 1
                let baseOpacity: Double = isSkipStage ? 0.68 : 0.95

                if src.col == dst.col {
                    let srcOrigin = nodeOrigin(col: src.col, row: src.row)
                    let dstOrigin = nodeOrigin(col: dst.col, row: dst.row)
                    let p1 = CGPoint(x: srcOrigin.x + nodeW * 0.5, y: srcOrigin.y + nodeH)
                    let p2 = CGPoint(x: dstOrigin.x + nodeW * 0.5, y: dstOrigin.y)
                    path.move(to: p1)
                    path.addLine(to: p2)
                } else {
                    let p1 = outputSocket(for: src)
                    let p2 = inputSocket(for: dst)
                    let span = abs(p2.x - p1.x)
                    let dx = isSkipStage ? max(64, span * 0.38) : max(36, span * 0.52)
                    path.move(to: p1)
                    path.addCurve(
                        to: p2,
                        control1: CGPoint(x: p1.x + dx, y: p1.y),
                        control2: CGPoint(x: p2.x - dx, y: p2.y)
                    )
                }

                ctx.stroke(
                    path,
                    with: .color(wire.color.opacity(isSkipStage ? 0.16 : 0.26)),
                    lineWidth: isSkipStage ? 3.5 : 4.5
                )
                ctx.stroke(
                    path,
                    with: .color(wire.color.opacity(baseOpacity)),
                    style: StrokeStyle(
                        lineWidth: isSkipStage ? 1.6 : 2.0,
                        lineCap: .round,
                        dash: [7, 5],
                        dashPhase: -phase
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
            }
            .frame(width: nodeW, height: nodeH, alignment: .topLeading)
            .background(nodeCardBackground(active: spec.active, isDecoupled: spec.isDecoupled))
            .cornerRadius(9)
            .overlay(nodeCardBorder(spec: spec, isSelected: isSelected))
            .shadow(color: spec.active ? spec.tint.opacity(0.26) : .clear, radius: 8, y: 2)
            .opacity(spec.active || isSelected ? 1.0 : 0.45)

            if spec.col > 0 {
                pinSocket(tint: spec.tint, active: spec.active)
                    .offset(x: -nodeW * 0.5)
            }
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

    // MARK: - Node Input / Output Descriptions

    private func nodeIO(for id: NodeID) -> (String, String) {
        let p = model.parallelSnapshot
        let b = model.perceptionBudget
        let plan = model.liveBEVLocalPlan
        switch id {
        case .video:
            return (
                "PS5 Remote Play H.264 (\(model.hostIP))",
                "解析度: \(model.videoResolution) @ \(model.streamFPS) FPS\n輸出: Zero-Copy BGRA CVPixelBuffer"
            )
        case .brHuman:
            return (
                "實體 DualSense USB/藍牙輸入",
                "連線: \(model.physicalControllerConnected ? "已連線" : "未連線") | 接管中: \(model.isHumanTakingOver ? "是 (P0直通)" : "否")"
            )
        case .depth3d:
            return (
                "CVPixelBuffer → 3幀滑動環狀快取 DepthV2 ANE (\(Int(b.depthHz))Hz)",
                String(format: "開闊度 L=%.2f C=%.2f R=%.2f\nTTC 前方防撞預警: %@", model.lastANE.depthLeftOpen, model.lastANE.depthCenterOpen, model.lastANE.depthRightOpen, model.lastANE.frontCollisionRisk ? "是" : "否")
            )
        case .yolo:
            let objs = model.lastANE.detectedObjects.prefix(6).map { "\($0.label)(\(Int($0.confidence * 100))%)" }.joined(separator: ", ")
            let mt = model.lastANE.multiTileVision
            return (
                "CVPixelBuffer → \(model.anePerceptor.activeYoloModelName) + FastViT-T8 ANE (\(Int(b.yoloHz))Hz)",
                "耗時: \(model.lastANE.objectLatencyMs)ms | 主角: \(model.lastANE.characterDetected) (H=\(String(format: "%.2f", model.lastANE.characterBoxH)))\nFastViT: \(mt.vitGlobalLabel.isEmpty ? "無" : mt.vitGlobalLabel)\n物件: \(objs.isEmpty ? "無" : objs)"
            )
        case .hud:
            let hpDetail = model.hudHealthBars >= 0
                ? "\(model.hudHealthBars)/\(model.hudHealthMaxBars) 格 (\(model.hudHealthPct)%)"
                : "滿血 (HUD 自動隱藏)"
            let cv = model.lastDirectCV
            let topPol = cv.topCompassPoliceDetected
                ? String(format: "🚨 警力 %+.2f (%.1f%%)", cv.topCompassPoliceOffsetX, cv.topCompassPoliceRatio * 100)
                : "無"
            let topWp = cv.topCompassWaypointDetected
                ? String(format: "🎯 %+.2f", cv.topCompassWaypointOffsetX)
                : "無"
            return (
                "60Hz Zero-Copy HUD + 左下小地圖 + 上方指南針(警力/方位) + 勾鎖紅光 ROI",
                "HP: \(hpDetail) | 通緝: ★\(model.hudWantedStars)\n上方警力: \(topPol) | 上方目標: \(topWp)\n紅光: \(String(format: "%.2f%%", cv.redGlowRatio * 100)) | 提示: \(model.screenHUDState.centerPromptButton)"
            )
        case .clip:
            let mt = model.lastANE.multiTileVision
            let tgt = model.liveIntentTargetLock
            return (
                "5 切片 (全域+4象限) → MobileCLIP-S0 ANE",
                "耗時: \(mt.latencyMs)ms | 語意卡死: \(mt.isSemanticStuck ? "是" : "否")\nTop3: \(mt.topClipConcepts.joined(separator: " · "))\n目標鎖定: \(tgt.active ? "\(tgt.targetLabel) (\(String(format: "%.1fm", tgt.distM)))" : "無")"
            )
        case .bevPlan:
            return (
                "小地圖青綠 GPS 折線 (\(plan.gpsPoints.count)點) + Depth/YOLO/EgoWorldMemory (\(model.lastANE.worldMemory.count)物)",
                String(format: "有效: %@ | 受阻: %@\n避障偏移: %+.2fm | 最小淨空: %.2fm\nBEV 建議轉向: %+.2f（同時畫在 BEV HUD 並直餵 S0！）",
                       plan.valid ? "是" : "否", plan.blockedAhead ? "是" : "否",
                       plan.avoidShiftM, min(40.0, plan.minClearanceM), plan.bevSteer)
            )
        case .watchdog:
            return (
                String(format: "motionEnergy=%.4f | 紅光=%.2f%% | □=%.2f%%",
                       model.latestSwiftS0MotionEnergy, model.lastDirectCV.redGlowRatio * 100, model.lastDirectCV.squarePinkRatio * 100),
                String(format: "靜止秒數: %.1fs | 脫困中: %@\nQTE 狀態: %@ (%@)",
                       model.stuckLowDiffSeconds, model.isWatchdogUnstuckActive ? "是" : "否",
                       model.isQTEActive ? model.activeQTEType : "待命", model.qteStatusText)
            )
        case .swiftS0:
            return (
                "統一 BEV 路徑 + 60Hz HUD/小地圖/Depth + QTE/Watchdog（與選單 VLM 嚴格互斥）",
                "單一任務機: \(model.activeBranch.displayNameZh) (\(String(format: "%.0fµs", model.swiftS0ExtractMicros)))\n目的地: \(model.minimapHasDestination ? model.minimapDestSummary : "無")\n狀態: \(model.activeBranchOutputSummary)"
            )
        case .localVLM:
            return (
                model.lastLocalMetaInputSummary.isEmpty
                    ? "僅在選單/地圖畫面獨佔啟動（不經 Jev、零遊戲控車干擾）"
                    : model.lastLocalMetaInputSummary,
                "狀態: \(model.localMetaVLMStatus) (\(Int(model.localMetaLatencyMs))ms)\n場景: \(model.localMetaSceneState)\n觀察: \(model.localMetaObservation)"
            )
        case .arbiter:
            return (
                "單一來源仲裁：遊戲中=S001 / 選單中=VLM01 / 實體手把=P0直通",
                "勝出: \(p.winnerTrack) | 急煞: \(p.emergencyBrakeActive ? "是" : "否")\nR2安全閘: \(model.r2GateBlocked ? "已攔截" : (model.isConfirmedDriving ? "載具放行" : "步行鎖定"))\n理由: \(model.r2GateReason)"
            )
        case .outPad:
            let lp = polarStickSummary(x: model.leftStickX, y: model.leftStickY)
            let rp = polarStickSummary(x: model.rightStickX, y: model.rightStickY)
            return (
                "60Hz Chiaki DualSense 封包（LIVE=\(model.isLiveControl ? "實機" : "模擬")）",
                String(format: "L搖桿: %@ %+d° r=%.2f (raw %d,%d)\nR搖桿: %@ %+d° r=%.2f\n板機: R2=%d/255 L2=%d/255\n按鍵: %@",
                       lp.arrow, lp.deg, lp.r, model.lastAppliedLX, model.lastAppliedLY,
                       rp.arrow, rp.deg, rp.r,
                       model.lastAppliedR2, model.lastAppliedL2,
                       model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+"))
            )
        }
    }

    private func conditionalTriggers(for id: NodeID) -> [ConditionalTrigger] {
        let ane = model.lastANE
        switch id {
        case .video:
            return [
                ConditionalTrigger(id: "v_bev", target: .bevPlan, fired: isBEVActive, condition: "60Hz 串流驅動統一 BEV 空間規劃"),
                ConditionalTrigger(id: "v_vlm", target: .localVLM, fired: isVLMActive, condition: "進入選單/地圖時直連選單專屬 OCR+VLM"),
            ]
        case .brHuman:
            return [
                ConditionalTrigger(id: "h_pad", target: .outPad, fired: isHumanDirectActive, condition: "P0 最高優先權直接繞過所有 AI 節點送往 DualSense"),
            ]
        case .depth3d:
            return [
                ConditionalTrigger(id: "d_bev", target: .bevPlan, fired: isDepthActive && isBEVActive, condition: "3幀平滑深度障礙物 (L/C/R=\(Int(ane.depthLeftOpen*100))/\(Int(ane.depthCenterOpen*100))/\(Int(ane.depthRightOpen*100))%) 投影至 BEV"),
            ]
        case .yolo:
            return [
                ConditionalTrigger(id: "y_bev", target: .bevPlan, fired: isYoloActive && isBEVActive, condition: "載具/NPC 框＋FastViT 細分類寫入 BEV 動態記憶"),
            ]
        case .hud:
            return [
                ConditionalTrigger(id: "hu_bev", target: .bevPlan, fired: isHUDActive && isBEVActive, condition: "左下小地圖青綠 GPS 折線與箭頭即時投影至 BEV"),
                ConditionalTrigger(id: "hu_wd", target: .watchdog, fired: model.isQTEActive || model.screenHUDState.hasUrgentPrompt, condition: "勾鎖紅光 / 畫面中央互動提示觸發 P1 QTE"),
            ]
        case .clip:
            return [
                ConditionalTrigger(id: "cl_wd", target: .watchdog, fired: isClipActive && ane.multiTileVision.isSemanticStuck, condition: "高相似度卡死畫面 → 喚醒脫困看門狗"),
            ]
        case .bevPlan:
            return [
                ConditionalTrigger(id: "bev_s0", target: .swiftS0, fired: isBEVActive && isS0GameplayActive, condition: "輸出避障後最佳軌跡、淨空與轉向角直餵 60Hz S0"),
            ]
        case .watchdog:
            return [
                ConditionalTrigger(id: "wd_s0", target: .swiftS0, fired: isWatchdogOrQTEActive, condition: "P1 勾鎖 QTE 或 K-Turn 倒車脫困接管 S0"),
            ]
        case .swiftS0:
            return [
                ConditionalTrigger(id: "s0_arb", target: .arbiter, fired: isS0GameplayActive, condition: "遊戲內單一主控權 → 送交安全仲裁與 R2/L2 安全閘"),
            ]
        case .localVLM:
            return [
                ConditionalTrigger(id: "vlm_arb", target: .arbiter, fired: isMenuVLMModeActive, condition: "選單/地圖導航獨佔權 → 輸出游標與確認鍵"),
            ]
        case .arbiter:
            return [
                ConditionalTrigger(id: "arb_pad", target: .outPad, fired: isArbiterActive && hasAnyAction, condition: "通過安全檢查 → 60Hz 送往 PS5 DualSense"),
            ]
        case .outPad:
            return []
        }
    }
}
