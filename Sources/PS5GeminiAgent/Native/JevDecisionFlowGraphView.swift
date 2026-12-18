import SwiftUI

/// 5-Stage Hierarchical ComfyUI-Style Live Decision Node Graph for PS5 AI Studio.
///
/// Strict Left -> Right Architecture:
///   Stage 1: 感知輸入 (Perception)           — 6 nodes (H.264, Swift S0, Depth 3D, YOLO11n, HUD, Audio)
///   Stage 2: 語意與長期思考 (VLM + System 2)  — 3 nodes (Local VLM, System 2, Cloud Rescue)
///   Stage 3: 即時決策與路由 (Fast Decision)   — 6 nodes (QTE, Watchdog, S0 Judge, Utility FSM, Jev Fast, Adaptive Hz)
///   Stage 4: 執行分支 (Branches)             — 8 nodes (Human, Reflex, Driving, OnFoot, Combat, Wanted, VLM Menu, Cutscene)
///   Stage 5: 安全仲裁與輸出 (Arbiter & Out)   — 6 nodes (Arbiter, R2/L2 Gate, L-Stick, R-Stick, Triggers, Buttons)
///
/// Visual Rules:
/// - Inactive nodes stay dim (0.45 opacity); only active nodes illuminate and glow.
/// - Bézier wires are ONLY rendered when live data is genuinely flowing.
/// - Clicking any node expands a 2-column Input | Output inspector drawer underneath.
struct JevDecisionFlowGraphView: View {
    @ObservedObject var model: NativePS5StudioModel
    @State private var selectedNode: NodeID? = nil
    @State private var zoomScale: CGFloat = 0.85

    // MARK: - 29 Nodes across 5 Hierarchical Stages (OCR Removed)

    private enum NodeID: String, CaseIterable, Identifiable {
        // Stage 1 (Col 0): Perception — 6 nodes
        case video, swiftS0, depth3d, yolo, hud, audio
        // Stage 2 (Col 1): VLM + System 2 — 3 nodes
        case localVLM, system2, cloudBrain
        // Stage 3 (Col 2): Fast Decision — 6 nodes
        case qteReflex, watchdog, s0Judge, utilityFSM, jevFast, hzScheduler
        // Stage 4 (Col 3): Execution Branches — 8 nodes (priority order)
        case brHuman, brReflex, brDriving, brOnFoot, brCombat, brWanted, brMenu, brCutscene
        // Stage 5 (Col 4): Arbiter & DualSense Outputs — 6 nodes
        case arbiter, r2Gate, outLStick, outRStick, outTriggers, outButtons

        var id: String { rawValue }
    }

    private struct StageSpec {
        let col: Int
        let index: String
        let title: String
        let subtitle: String
        let icon: String
        let tint: Color
        let rowCount: Int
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
        let tint: Color
        let active: Bool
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
        StageSpec(col: 0, index: "01", title: "感知輸入", subtitle: "Perception", icon: "eye.fill", tint: .cyan, rowCount: 6),
        StageSpec(col: 1, index: "02", title: "語意與長期思考", subtitle: "VLM + System 2", icon: "brain.head.profile", tint: .purple, rowCount: 3),
        StageSpec(col: 2, index: "03", title: "即時決策與路由", subtitle: "Fast Decision", icon: "cpu.fill", tint: .blue, rowCount: 6),
        StageSpec(col: 3, index: "04", title: "執行分支", subtitle: "Branches", icon: "arrow.triangle.branch", tint: .orange, rowCount: 8),
        StageSpec(col: 4, index: "05", title: "安全仲裁與輸出", subtitle: "Arbiter & DualSense", icon: "gamecontroller.fill", tint: .mint, rowCount: 6),
    ]

    // MARK: - Layout Geometry (Vertically Centered Columns)

    private let nodeW: CGFloat = 186
    private let nodeH: CGFloat = 64
    private let colGap: CGFloat = 68
    private let defaultRowGap: CGFloat = 12
    private let stage2RowGap: CGFloat = 34
    private let headerH: CGFloat = 40
    private let headerGap: CGFloat = 16
    private let padX: CGFloat = 20
    private let padY: CGFloat = 14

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
        col == 1 ? stage2RowGap : defaultRowGap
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

    private var isVideoActive: Bool { model.isConnected && model.streamFPS > 0 }
    private var isS0Active: Bool { isVideoActive && model.swiftS0ExtractMicros > 0 }
    private var isDepthActive: Bool { isVideoActive && model.perceptionBudget.enableDepth && model.perceptionBudget.depthHz > 0 }
    private var isYoloActive: Bool { isVideoActive && model.perceptionBudget.enableYOLO && model.perceptionBudget.yoloHz > 0 }
    private var isHUDActive: Bool { isVideoActive && (model.hudHealthPct >= 0 || model.hudWantedStars > 0 || model.hudEdgeThreat != "none") }
    private var isAudioActive: Bool {
        model.isAudioEnabled && (model.acousticAlert.gunshotDetected || model.acousticAlert.sirenDetected || model.acousticAlert.voiceDetected)
    }

    private var isVLMActive: Bool {
        model.shouldRunLocalMetaVLM && model.isAIRunning
            && (!model.localMetaObservation.isEmpty || model.localMetaVLMStatus.contains("推理") || activeBranch == .menuOCR)
    }

    private var isSystem2Active: Bool {
        let s2 = model.system2State
        let hasDeliberated = !model.system2History.isEmpty || (s2.timestamp != "-" && !s2.timestamp.isEmpty) || s2.latencyMs > 0
        return model.isAIRunning && hasDeliberated
    }

    private var isCloudActive: Bool {
        model.activeRoute == "escalate_cloud"
            || (model.system2State.thinkingSource.contains("雲端") && isSystem2Active)
            || (model.isMetaAgentEnabled && model.enginePreset.allowsCloud && model.isAIRunning && !model.cloudDebugHistory.isEmpty)
    }

    private var isRouterActive: Bool {
        model.isAIRunning || model.isHumanTakingOver || model.isQTEActive || model.isWatchdogUnstuckActive
    }

    private var isJevActive: Bool {
        model.isAIRunning && model.model != "swift-system0-60hz" && !model.isHumanTakingOver && !model.isQTEActive
    }

    private var hasLStickAction: Bool {
        isRouterActive && (abs(model.leftStickX) > 0.03 || abs(model.leftStickY) > 0.03 || abs(model.lastAppliedLX) > 1000)
    }

    private var hasRStickAction: Bool {
        isRouterActive && (abs(model.rightStickX) > 0.03 || abs(model.rightStickY) > 0.03)
    }

    private var hasTriggerAction: Bool {
        isRouterActive && (model.lastAppliedR2 > 5 || model.lastAppliedL2 > 5)
    }

    private var hasButtonAction: Bool {
        isRouterActive && (!model.activeKeys.isEmpty || model.isQTEActive)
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

    // MARK: - Build 29 Nodes

    private func buildNodes() -> [NodeSpec] {
        let b = model.perceptionBudget
        let p = model.parallelSnapshot
        let s2 = model.system2State
        let hpText = model.hudHealthPct >= 0 ? "HP \(model.hudHealthPct)%" : "HP --"
        let s2Tint = system2StatusTint(s2.status, stuckScore: s2.stuckScore)
        let s2Line2: String = {
            if !s2.stuckDiagnosis.isEmpty && s2.stuckScore >= 0.5 {
                return String(s2.stuckDiagnosis.prefix(20))
            }
            if !s2.distanceAssessment.isEmpty {
                return String(s2.distanceAssessment.prefix(20))
            }
            return isSystem2Active ? system2StatusLabel(s2.status) : "待命 • 10s 週期思考"
        }()

        return [
            // Stage 1 (Col 0): 感知輸入 (Perception) — 6 nodes (OCR removed)
            NodeSpec(
                id: .video, col: 0, row: 0,
                title: "H.264 60fps", icon: "video.fill",
                badge: "\(model.streamFPS)fps",
                line1: "\(model.videoResolution) Zero-Copy",
                line2: model.isConnected ? "VideoToolbox GPU 解碼" : "串流未連線",
                tint: .cyan, active: isVideoActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .swiftS0, col: 0, row: 1,
                title: "小地圖 / 道路特徵", icon: "map.fill",
                badge: model.swiftS0ExtractMicros > 0 ? String(format: "%.0fµs", model.swiftS0ExtractMicros) : "0µs",
                line1: model.minimapHasDestination ? "📍 \(model.minimapDestSummary)" : "無導航目標",
                line2: "60Hz 零拷貝純像素特徵",
                tint: .mint, active: isS0Active, progressBarValue: nil
            ),
            NodeSpec(
                id: .depth3d, col: 0, row: 2,
                title: "Depth 3D", icon: "cube.transparent",
                badge: b.enableDepth ? "\(Int(b.depthHz))Hz" : "OFF",
                line1: String(format: "L%.1f  C%.1f  R%.1f", model.lastANE.depthLeftOpen, model.lastANE.depthCenterOpen, model.lastANE.depthRightOpen),
                line2: model.lastANE.frontCollisionRisk ? "前方防撞預警" : "前方通路開闊",
                tint: .teal, active: isDepthActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .yolo, col: 0, row: 3,
                title: "YOLO11n", icon: "viewfinder",
                badge: b.enableYOLO ? "\(Int(b.yoloHz))Hz" : "OFF",
                line1: "物件 \(model.lastANE.detectedObjects.count) • \(model.lastANE.objectLatencyMs)ms",
                line2: "CV \(model.lastANE.cvMode) • 主角 \(model.lastANE.characterDetected ? "Y" : "N")",
                tint: .orange, active: isYoloActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .hud, col: 0, row: 4,
                title: "HUD 血/星", icon: "heart.text.square.fill",
                badge: "★\(model.hudWantedStars)",
                line1: "\(hpText) • 耐力 \(model.hudStaminaPct)%",
                line2: "邊緣威脅 \(model.hudEdgeThreat)",
                tint: model.hudWantedStars > 0 ? .yellow : .green, active: isHUDActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .audio, col: 0, row: 5,
                title: "Audio 聲學", icon: "waveform",
                badge: model.isAudioEnabled ? "ON" : "MUTE",
                line1: model.acousticAlert.summaryZh,
                line2: model.acousticAlert.gunshotDetected ? "槍聲方向 \(model.acousticAlert.direction)" : "背景聲學平靜",
                tint: model.acousticAlert.gunshotDetected ? .red : .blue, active: isAudioActive, progressBarValue: nil
            ),

            // Stage 2 (Col 1): 語意與長期思考 (VLM + System 2) — 3 nodes
            NodeSpec(
                id: .localVLM, col: 1, row: 0,
                title: "本地 VLM", icon: "sparkles.rectangle.stack",
                badge: String(format: "%.2fHz", model.jevRequestedVLMFPS),
                line1: "選單/語意 • Jev控FPS",
                line2: model.localMetaObservation.isEmpty ? model.localMetaVLMStatus : String(model.localMetaObservation.prefix(20)),
                tint: .purple, active: isVLMActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .system2, col: 1, row: 1,
                title: "System 2 進度思考", icon: "brain.head.profile",
                badge: "\(s2.goalProgressPct)%",
                line1: "目標 \(s2.goalProgressPct)% • 卡住 \(Int(s2.stuckScore * 100))%",
                line2: s2Line2,
                tint: s2Tint, active: isSystem2Active,
                progressBarValue: isSystem2Active ? Double(max(0, min(100, s2.goalProgressPct))) / 100.0 : nil
            ),
            NodeSpec(
                id: .cloudBrain, col: 1, row: 2,
                title: "Cloud S1 / S2 雲端", icon: "icloud.and.arrow.up",
                badge: model.activeRoute == "escalate_cloud" ? "SOS" : "\(model.cloudDebugHistory.count)",
                line1: model.enginePreset.allowsCloud ? "S1: decision-1 • S2: 3.8-flash" : "純本地模式關閉",
                line2: model.system2State.thinkingSource.contains("雲端") ? "☁️ S2 深度反思中" : (model.activeRoute == "escalate_cloud" ? "☁️ S1 決策救援中" : "S1/S2 雙層按需待命"),
                tint: .indigo, active: isCloudActive, progressBarValue: nil
            ),

            // Stage 3 (Col 2): 即時決策與路由 (Fast Decision) — 6 nodes
            NodeSpec(
                id: .qteReflex, col: 2, row: 0,
                title: "Layer-0 QTE 反射", icon: "bolt.shield.fill",
                badge: model.isQTEActive ? "FIRE" : "IDLE",
                line1: "類型 \(model.activeQTEType)",
                line2: "60Hz 零延遲搶佔",
                tint: .red, active: model.isQTEActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .watchdog, col: 2, row: 1,
                title: "Watchdog 脫困", icon: "exclamationmark.triangle.fill",
                badge: model.isWatchdogUnstuckActive ? "STUCK" : "OK",
                line1: String(format: "靜止 %.1fs", model.stuckLowDiffSeconds),
                line2: model.watchdogMessage.isEmpty ? "畫面動態正常" : String(model.watchdogMessage.prefix(18)),
                tint: .orange, active: model.isWatchdogUnstuckActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .s0Judge, col: 2, row: 2,
                title: "S0 3類模式判斷", icon: "cpu",
                badge: "\(Int(model.swiftS0ModeConf * 100))%",
                line1: "判定 \(model.swiftS0Mode)",
                line2: String(format: "推論 %.0fµs • 3類線性", model.swiftS0InferMicros),
                tint: .mint, active: isS0Active && isRouterActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .utilityFSM, col: 2, row: 3,
                title: "Utility 7-情境跳轉", icon: "arrow.triangle.branch",
                badge: "T\(p.transitionCount)",
                line1: p.situation.displayZh,
                line2: "非對稱遲滯防抖路由",
                tint: .yellow, active: isRouterActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .jevFast, col: 2, row: 4,
                title: "Jev d1-omni 快迴圈", icon: "hare.fill",
                badge: "\(model.fastLoopLatencyMs)ms",
                line1: model.lastJev.map { "\($0.routeChoice) • \($0.buttonChoice)" } ?? "快迴圈待命",
                line2: String(format: "控VLM %.2f FPS", model.jevRequestedVLMFPS),
                tint: .blue, active: isJevActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .hzScheduler, col: 2, row: 5,
                title: "Adaptive Hz 排程", icon: "speedometer",
                badge: "\(Int(b.targetHz))Hz",
                line1: b.tier.badgeText,
                line2: String(b.reason.prefix(18)),
                tint: .cyan, active: isVideoActive && isRouterActive, progressBarValue: nil
            ),

            // Stage 4 (Col 3): 執行分支 (Branches) — 8 nodes ordered by priority
            NodeSpec(
                id: .brHuman, col: 3, row: 0,
                title: "人類接管", icon: "gamecontroller.fill",
                badge: "P0",
                line1: model.physicalControllerConnected ? "實體手把在線" : "未連接實體手把",
                line2: "最高優先權直通",
                tint: .pink, active: isRouterActive && activeBranch == .humanTakeover, progressBarValue: nil
            ),
            NodeSpec(
                id: .brReflex, col: 3, row: 1,
                title: "反射中斷", icon: "bolt.fill",
                badge: "P1",
                line1: "15Hz □ / 倒車脫困",
                line2: "60Hz 反射搶佔",
                tint: .orange, active: isRouterActive && activeBranch == .reflexInterrupt, progressBarValue: nil
            ),
            NodeSpec(
                id: .brDriving, col: 3, row: 2,
                title: "駕駛控車", icon: "car.fill",
                badge: "30-60Hz",
                line1: "LX + R2/L2 + RX回正",
                line2: model.isConfirmedDriving ? "載具已確認" : "載具待確認",
                tint: .cyan, active: isRouterActive && activeBranch == .driving, progressBarValue: nil
            ),
            NodeSpec(
                id: .brOnFoot, col: 3, row: 3,
                title: "步行探索", icon: "figure.walk",
                badge: "10Hz",
                line1: "LY移動 + RX視角",
                line2: "強制鎖定禁 R2/L2",
                tint: .green, active: isRouterActive && activeBranch == .onFootCV, progressBarValue: nil
            ),
            NodeSpec(
                id: .brCombat, col: 3, row: 4,
                title: "戰鬥交火", icon: "scope",
                badge: "30Hz",
                line1: "L2 瞄準 + R2 射擊",
                line2: "掩體走位閃避",
                tint: .red, active: isRouterActive && activeBranch == .combat, progressBarValue: nil
            ),
            NodeSpec(
                id: .brWanted, col: 3, row: 5,
                title: "警星逃逸", icon: "light.beacon.max.fill",
                badge: "30Hz",
                line1: "高速脫離搜索半徑",
                line2: "通緝等級 ★\(model.hudWantedStars)",
                tint: .yellow, active: isRouterActive && activeBranch == .wantedEvasion, progressBarValue: nil
            ),
            NodeSpec(
                id: .brMenu, col: 3, row: 6,
                title: "VLM 選單導航", icon: "list.bullet.rectangle.portrait",
                badge: "2Hz",
                line1: "Local VLM 視覺讀選單",
                line2: "D-Pad / ✕ / ○ (免OCR)",
                tint: .purple, active: isRouterActive && activeBranch == .menuOCR, progressBarValue: nil
            ),
            NodeSpec(
                id: .brCutscene, col: 3, row: 7,
                title: "過場靜音", icon: "film.fill",
                badge: "0Hz",
                line1: "全按鍵強制歸零",
                line2: "防誤觸跳過劇情",
                tint: .gray, active: isRouterActive && activeBranch == .cutsceneDialogue, progressBarValue: nil
            ),

            // Stage 5 (Col 4): 安全仲裁與輸出 (Arbiter & DualSense) — 6 nodes
            NodeSpec(
                id: .arbiter, col: 4, row: 0,
                title: "三軌並行仲裁", icon: "arrow.triangle.merge",
                badge: String(format: "%.0fµs", p.arbiterMicros),
                line1: p.isParallelFused ? "並行融合中" : p.winnerTrack,
                line2: p.emergencyBrakeActive ? "緊急防撞覆寫" : "0.2s 平滑跨軌",
                tint: p.emergencyBrakeActive ? .red : .mint, active: isRouterActive, progressBarValue: nil
            ),
            NodeSpec(
                id: .r2Gate, col: 4, row: 1,
                title: "R2/L2 安全閘", icon: "lock.shield.fill",
                badge: model.r2GateBlocked ? "BLOCK" : (model.isConfirmedDriving ? "OPEN" : "LOCK"),
                line1: model.isConfirmedDriving ? "載具油門放行" : "步行防誤射保護",
                line2: String(model.r2GateReason.prefix(18)),
                tint: model.r2GateBlocked ? .red : .green,
                active: isRouterActive && (model.r2GateBlocked || hasTriggerAction), progressBarValue: nil
            ),
            NodeSpec(
                id: .outLStick, col: 4, row: 2,
                title: "左搖桿 LX/LY", icon: "l.joystick.fill",
                badge: hasLStickAction ? "LIVE" : "0",
                line1: String(format: "LX %+.2f  LY %+.2f", model.leftStickX, model.leftStickY),
                line2: "轉向 / 步行移動",
                tint: .cyan, active: hasLStickAction, progressBarValue: nil
            ),
            NodeSpec(
                id: .outRStick, col: 4, row: 3,
                title: "右搖桿 RX/RY", icon: "r.joystick.fill",
                badge: hasRStickAction ? "LIVE" : "0",
                line1: String(format: "RX %+.2f  RY %+.2f", model.rightStickX, model.rightStickY),
                line2: "鏡頭回正 / 瞄準",
                tint: .mint, active: hasRStickAction, progressBarValue: nil
            ),
            NodeSpec(
                id: .outTriggers, col: 4, row: 4,
                title: "R2/L2 扳機", icon: "r2.rectangle.roundedtop.fill",
                badge: hasTriggerAction ? "LIVE" : "0%",
                line1: "R2 \(Int(Double(model.lastAppliedR2) / 2.55))% • L2 \(Int(Double(model.lastAppliedL2) / 2.55))%",
                line2: model.isConfirmedDriving ? "油門 / 煞車" : "射擊 / 舉槍",
                tint: .green, active: hasTriggerAction, progressBarValue: nil
            ),
            NodeSpec(
                id: .outButtons, col: 4, row: 5,
                title: "離散按鍵", icon: "circle.grid.cross.fill",
                badge: hasButtonAction ? "\(model.activeKeys.count)鍵" : "0",
                line1: model.activeKeys.isEmpty ? "無按鍵" : Array(model.activeKeys).sorted().joined(separator: "+"),
                line2: model.isLiveControl ? "LIVE 實機輸出" : "DRY 模擬輸出",
                tint: .yellow, active: hasButtonAction, progressBarValue: nil
            ),
        ]
    }

    // MARK: - Active-Only Left -> Right Wires

    private func buildWires() -> [WireSpec] {
        let br = activeBranchNodeID
        return [
            // Stage 1 -> Stage 2 (Perception -> VLM / System 2)
            WireSpec(from: .video, to: .localVLM, color: .purple, active: isVideoActive && isVLMActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .system2, color: .orange, active: isYoloActive && isSystem2Active, gutterIndex: 0),
            WireSpec(from: .hud, to: .system2, color: .green, active: isHUDActive && isSystem2Active, gutterIndex: 0),

            // Stage 2 internal escalation (System 2 -> Cloud Rescue via clean left gutter)
            WireSpec(from: .system2, to: .cloudBrain, color: .indigo, active: isSystem2Active && isCloudActive, gutterIndex: 0),

            // Stage 1 -> Stage 3 (Fast perception path -> Fast Decision)
            WireSpec(from: .video, to: .qteReflex, color: .red, active: isVideoActive && model.isQTEActive, gutterIndex: 0),
            WireSpec(from: .video, to: .hzScheduler, color: .cyan, active: isVideoActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .swiftS0, to: .s0Judge, color: .mint, active: isS0Active && isRouterActive, gutterIndex: 0),
            WireSpec(from: .swiftS0, to: .watchdog, color: .orange, active: isS0Active && model.isWatchdogUnstuckActive, gutterIndex: 0),
            WireSpec(from: .depth3d, to: .utilityFSM, color: .teal, active: isDepthActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .depth3d, to: .jevFast, color: .teal, active: isDepthActive && isJevActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .utilityFSM, color: .orange, active: isYoloActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .yolo, to: .jevFast, color: .orange, active: isYoloActive && isJevActive, gutterIndex: 0),
            WireSpec(from: .hud, to: .utilityFSM, color: .yellow, active: isHUDActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .audio, to: .utilityFSM, color: .red, active: isAudioActive && isRouterActive, gutterIndex: 0),

            // Stage 2 -> Stage 3 (VLM + System 2 + Cloud -> Fast Decision)
            WireSpec(from: .localVLM, to: .utilityFSM, color: .purple, active: isVLMActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .localVLM, to: .jevFast, color: .purple, active: isVLMActive && isJevActive, gutterIndex: 0),
            WireSpec(from: .system2, to: .utilityFSM, color: .indigo, active: isSystem2Active && isRouterActive, gutterIndex: 0),
            WireSpec(from: .system2, to: .jevFast, color: .indigo, active: isSystem2Active && isJevActive, gutterIndex: 0),
            WireSpec(from: .cloudBrain, to: .utilityFSM, color: .purple, active: isCloudActive && isRouterActive, gutterIndex: 0),
            WireSpec(from: .cloudBrain, to: .jevFast, color: .purple, active: isCloudActive && isJevActive, gutterIndex: 0),

            // Stage 3 -> Stage 4 (Fast Decision -> Active Branch)
            WireSpec(from: .qteReflex, to: .brReflex, color: .red, active: model.isQTEActive, gutterIndex: 0),
            WireSpec(from: .watchdog, to: .brReflex, color: .orange, active: model.isWatchdogUnstuckActive, gutterIndex: 0),
            WireSpec(from: .s0Judge, to: br, color: .mint, active: isS0Active && isRouterActive, gutterIndex: 0),
            WireSpec(from: .utilityFSM, to: br, color: .yellow, active: isRouterActive, gutterIndex: 0),
            WireSpec(from: .jevFast, to: br, color: .blue, active: isJevActive, gutterIndex: 0),

            // Stage 4 -> Stage 5 (Active Branch -> Arbiter)
            WireSpec(from: br, to: .arbiter, color: .mint, active: isRouterActive, gutterIndex: 0),

            // Stage 5 internal bus (Arbiter -> Gate & DualSense channels along clean left gutter)
            WireSpec(from: .arbiter, to: .r2Gate, color: model.r2GateBlocked ? .red : .green, active: isRouterActive && (model.r2GateBlocked || hasTriggerAction), gutterIndex: 0),
            WireSpec(from: .arbiter, to: .outLStick, color: .cyan, active: hasLStickAction, gutterIndex: 1),
            WireSpec(from: .arbiter, to: .outRStick, color: .mint, active: hasRStickAction, gutterIndex: 2),
            WireSpec(from: .r2Gate, to: .outTriggers, color: .green, active: hasTriggerAction && !model.r2GateBlocked, gutterIndex: 0),
            WireSpec(from: .arbiter, to: .outButtons, color: .yellow, active: hasButtonAction, gutterIndex: 3),
        ]
    }

    // MARK: - Body

    var body: some View {
        let nodes = buildNodes()
        let activeWires = buildWires().filter { $0.active }
        let activeNodeCount = nodes.filter { $0.active }.count
        let nodeMap = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) })

        return VStack(alignment: .leading, spacing: 10) {
            topToolbar(activeNodeCount: activeNodeCount, totalNodes: nodes.count, activeWireCount: activeWires.count)

            ScrollView([.horizontal, .vertical], showsIndicators: true) {
                graphCanvas(nodes: nodes, activeWires: activeWires, nodeMap: nodeMap)
                    .scaleEffect(zoomScale, anchor: .topLeading)
                    .frame(width: canvasW * zoomScale, height: canvasH * zoomScale, alignment: .topLeading)
            }
            .frame(height: min(600, canvasH * zoomScale + 8))
            .background(canvasSurface)
            .cornerRadius(12)
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.08), lineWidth: 0.8))

            // Click-to-Inspect 2-Column Input | Output Drawer
            if let sel = selectedNode, let spec = nodeMap[sel] {
                if spec.id == .system2 {
                    system2IODrawer(for: spec)
                        .transition(.opacity.combined(with: .move(edge: .top)))
                } else {
                    nodeIODrawer(for: spec)
                        .transition(.opacity.combined(with: .move(edge: .top)))
                }
            }
        }
        .padding(12)
        .background(outerSurface)
        .cornerRadius(14)
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(hasAnyAction ? Color.cyan.opacity(0.30) : Color.white.opacity(0.08), lineWidth: 0.8)
        )
    }

    private func topToolbar(activeNodeCount: Int, totalNodes: Int, activeWireCount: Int) -> some View {
        HStack(spacing: 10) {
            HStack(spacing: 6) {
                Circle()
                    .fill(hasAnyAction ? Color.mint : Color.white.opacity(0.22))
                    .frame(width: 8, height: 8)
                    .shadow(color: hasAnyAction ? Color.mint.opacity(0.6) : .clear, radius: 4)
                Text("5-Stage 決策節點流")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white)
            }

            HStack(spacing: 6) {
                toolbarPill(icon: "square.grid.3x3.fill", text: "\(activeNodeCount)/\(totalNodes) 活躍", tint: .cyan)
                toolbarPill(icon: "point.topleft.down.curvedto.point.bottomright.up", text: "\(activeWireCount) 連線", tint: .mint)
                if isSystem2Active {
                    toolbarPill(
                        icon: "brain.head.profile",
                        text: "S2 \(model.system2State.goalProgressPct)%",
                        tint: system2StatusTint(model.system2State.status, stuckScore: model.system2State.stuckScore)
                    )
                }
            }

            Spacer()

            Text("點擊任一節點展開輸入／輸出")
                .font(.system(size: 10))
                .foregroundColor(.secondary)
                .lineLimit(1)

            Picker("縮放", selection: $zoomScale) {
                Text("70%").tag(CGFloat(0.70))
                Text("85%").tag(CGFloat(0.85))
                Text("100%").tag(CGFloat(1.00))
            }
            .pickerStyle(.segmented)
            .frame(width: 148)
        }
    }

    private func graphCanvas(nodes: [NodeSpec], activeWires: [WireSpec], nodeMap: [NodeID: NodeSpec]) -> some View {
        TimelineView(.animation(minimumInterval: 1.0 / 24.0, paused: activeWires.isEmpty)) { timeline in
            let phase: CGFloat = activeWires.isEmpty
                ? 0
                : CGFloat(timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 10.0) * 32.0)

            ZStack(alignment: .topLeading) {
                dotGridAndDividersCanvas

                ForEach(stages, id: \.col) { stage in
                    let colActive = nodes.filter { $0.col == stage.col && $0.active }.count
                    stageHeaderBanner(stage: stage, activeCount: colActive)
                        .position(x: columnX(stage.col) + nodeW * 0.5, y: padY + headerH * 0.5)
                }

                activeWiresCanvas(activeWires: activeWires, nodeMap: nodeMap, phase: phase)

                ForEach(nodes, id: \.id) { spec in
                    let origin = nodeOrigin(col: spec.col, row: spec.row)
                    comfyNodeCard(spec: spec, isSelected: selectedNode == spec.id)
                        .position(x: origin.x + nodeW * 0.5, y: origin.y + nodeH * 0.5)
                        .onTapGesture {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                selectedNode = (selectedNode == spec.id) ? nil : spec.id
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

            for col in 0..<(stages.count - 1) {
                let dividerX = columnX(col) + nodeW + colGap * 0.5
                var divPath = Path()
                divPath.move(to: CGPoint(x: dividerX, y: padY))
                divPath.addLine(to: CGPoint(x: dividerX, y: size.height - padY))
                ctx.stroke(
                    divPath,
                    with: .color(Color.white.opacity(0.065)),
                    style: StrokeStyle(lineWidth: 0.8, dash: [4, 6])
                )
            }
        }
    }

    private func activeWiresCanvas(activeWires: [WireSpec], nodeMap: [NodeID: NodeSpec], phase: CGFloat) -> some View {
        Canvas { ctx, _ in
            for wire in activeWires {
                guard let src = nodeMap[wire.from], let dst = nodeMap[wire.to] else { continue }
                var path = Path()
                let isSkipStage = (dst.col - src.col) > 1
                let baseOpacity: Double = isSkipStage ? 0.62 : 0.95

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
                    with: .color(wire.color.opacity(isSkipStage ? 0.14 : 0.24)),
                    lineWidth: isSkipStage ? 3.5 : 4.5
                )
                ctx.stroke(
                    path,
                    with: .color(wire.color.opacity(baseOpacity)),
                    style: StrokeStyle(lineWidth: isSkipStage ? 1.5 : 1.9, lineCap: .round, dash: [7, 5], dashPhase: -phase)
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
        .padding(.horizontal, 9)
        .frame(width: nodeW, height: headerH)
        .background(
            LinearGradient(
                colors: [
                    stage.tint.opacity(activeCount > 0 ? 0.11 : 0.04),
                    cardSurface.opacity(0.85)
                ],
                startPoint: .leading,
                endPoint: .trailing
            )
        )
        .cornerRadius(8)
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(stage.tint.opacity(activeCount > 0 ? 0.28 : 0.08), lineWidth: 0.8)
        )
    }

    private func comfyNodeCard(spec: NodeSpec, isSelected: Bool) -> some View {
        ZStack {
            VStack(alignment: .leading, spacing: 0) {
                // Header strip
                HStack(spacing: 5) {
                    Image(systemName: spec.icon)
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(spec.active ? spec.tint : .secondary)
                        .frame(width: 13)
                    Text(spec.title)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(spec.active ? .white : .white.opacity(0.72))
                        .lineLimit(1)
                    Spacer(minLength: 2)
                    Text(spec.badge)
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(spec.active ? .black : .secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(spec.active ? spec.tint : Color.white.opacity(0.08))
                        .cornerRadius(4)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(spec.active ? spec.tint.opacity(0.14) : Color.white.opacity(0.025))

                Rectangle()
                    .fill(spec.active ? spec.tint.opacity(0.22) : Color.white.opacity(0.05))
                    .frame(height: 0.6)

                // Body metrics
                VStack(alignment: .leading, spacing: 2) {
                    Text(spec.line1)
                        .font(.system(size: 8.8, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(spec.active ? .white.opacity(0.92) : .secondary)
                        .lineLimit(1)
                    Text(spec.line2)
                        .font(.system(size: 8.2, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(spec.active ? spec.tint.opacity(0.92) : .secondary.opacity(0.75))
                        .lineLimit(1)
                }
                .padding(.horizontal, 8)
                .padding(.top, 4)

                Spacer(minLength: 0)

                // Optional inline progress bar (System 2 goal progress)
                if let progress = spec.progressBarValue {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle()
                                .fill(Color.white.opacity(0.08))
                            Rectangle()
                                .fill(spec.tint)
                                .frame(width: max(2, geo.size.width * CGFloat(progress)))
                        }
                    }
                    .frame(height: 2.5)
                }
            }
            .frame(width: nodeW, height: nodeH, alignment: .topLeading)
            .background(
                ZStack {
                    cardSurface
                    LinearGradient(
                        colors: [Color.white.opacity(spec.active ? 0.045 : 0.015), .clear],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                }
            )
            .cornerRadius(9)
            .overlay(
                RoundedRectangle(cornerRadius: 9)
                    .stroke(
                        isSelected ? Color.white : (spec.active ? spec.tint.opacity(0.75) : Color.white.opacity(0.09)),
                        lineWidth: isSelected ? 1.6 : 0.8
                    )
            )
            .shadow(color: spec.active ? spec.tint.opacity(0.26) : .clear, radius: 8, y: 2)
            .opacity(spec.active || isSelected ? 1.0 : 0.45)

            // Left Input Pin Socket (Stages 2..5)
            if spec.col > 0 {
                pinSocket(tint: spec.tint, active: spec.active)
                    .offset(x: -nodeW * 0.5)
            }
            // Right Output Pin Socket (Stages 1..4)
            if spec.col < stages.count - 1 {
                pinSocket(tint: spec.tint, active: spec.active)
                    .offset(x: nodeW * 0.5)
            }
        }
        .contentShape(Rectangle())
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
                    withAnimation(.easeInOut(duration: 0.14)) { selectedNode = nil }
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
            HStack(spacing: 8) {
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
                    withAnimation(.easeInOut(duration: 0.14)) { selectedNode = nil }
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
            return (
                "60Hz Zero-Copy HUD ROI 掃描",
                "HP: \(model.hudHealthPct >= 0 ? "\(model.hudHealthPct)%" : "-- (自動隱藏)")\n耐力: \(model.hudStaminaPct)% | 通緝星: ★\(model.hudWantedStars)\n邊緣威脅: \(model.hudEdgeThreat)"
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
            return (
                "鎖環紅光 / □ 脈衝 60Hz 感測",
                "觸發: \(model.isQTEActive) | 類型: \(model.activeQTEType)\n狀態: \(model.qteStatusText)"
            )
        case .watchdog:
            return (
                "Swift S0 Zero-Copy motionEnergy @ 5Hz",
                String(format: "低動態秒數: %.1fs\n觸發脫困: %@\n訊息: %@", model.stuckLowDiffSeconds, model.isWatchdogUnstuckActive ? "是" : "否", model.watchdogMessage)
            )
        case .s0Judge:
            return (
                "18 維 SwiftSceneState 特徵向量 (3類: combat / driving / on_foot)",
                "判定模式: \(model.swiftS0Mode) (信心 \(Int(model.swiftS0ModeConf * 100))%)\n推論耗時: \(String(format: "%.1f µs", model.swiftS0InferMicros))"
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
            return (
                "仲裁輸出 LX / LY",
                String(format: "LX=%+.2f (raw %d)\nLY=%+.2f", model.leftStickX, model.lastAppliedLX, model.leftStickY)
            )
        case .outRStick:
            return (
                "仲裁輸出 RX / RY (含車頭鏡頭回正)",
                String(format: "RX=%+.2f\nRY=%+.2f", model.rightStickX, model.rightStickY)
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
}
