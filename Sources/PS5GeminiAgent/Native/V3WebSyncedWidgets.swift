import AppKit
import Foundation
import SwiftUI

private enum V3SyncedPalette {
    static let cardSurface = Color(red: 0.068, green: 0.090, blue: 0.142)
    static let well = Color(red: 0.036, green: 0.048, blue: 0.076)
    static let deepWell = Color(red: 0.026, green: 0.036, blue: 0.058)
    static let roadPurple = Color(red: 0.68, green: 0.36, blue: 0.94)
    static let gpsPurple = Color(red: 0.84, green: 0.42, blue: 1.00)
}

private struct V3SyncedCard<Content: View>: View {
    let accent: Color
    let content: Content

    init(accent: Color = .white.opacity(0.18), @ViewBuilder content: () -> Content) {
        self.accent = accent
        self.content = content()
    }

    var body: some View {
        content
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(V3SyncedPalette.cardSurface)
            .cornerRadius(9)
            .overlay(
                RoundedRectangle(cornerRadius: 9)
                    .stroke(accent.opacity(0.34), lineWidth: 1)
            )
    }
}

// MARK: - 1. Vertical Top-3 S1 Game States Card (Synced with Web Tab 1 Left Column)

struct V3Top3VerticalS1Card: View {
    let s1: V3S1Perception
    let needsVLMMenuAssist: Bool

    private static let stateLabelsZh: [String] = [
        "📋 選單", "🗺️ 地圖", "⏳ 載入", "🚗 載具內", "🚶 步行",
        "🌊 水中", "⭐ 通緝", "❤️ 低血量", "🚨 被捕",
        "🎬 過場", "🔫 戰鬥", "🏠 室內", "❓ 未知"
    ]

    var body: some View {
        let top3 = s1.stateProbs13.enumerated()
            .map { (idx, p) -> (idx: Int, label: String, prob: Double) in
                let lbl = idx < Self.stateLabelsZh.count ? Self.stateLabelsZh[idx] : "#\(idx)"
                return (idx, lbl, max(0.0, min(1.0, p)))
            }
            .sorted { $0.prob > $1.prob }
            .prefix(3)

        V3SyncedCard(accent: .cyan) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 4) {
                    Text("🎯 遊戲狀態 Top-3")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer(minLength: 2)
                    Text(String(format: "動 %.2f", s1.motionEma))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(s1.motionEma < 0.85 ? .orange : .mint)
                }

                // Active S1 State + QTE pill
                HStack(spacing: 5) {
                    Text(s1.state.displayNameZh)
                        .font(.system(size: 11, weight: .bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.cyan.opacity(0.22))
                        .foregroundColor(.white)
                        .clipShape(Capsule())
                        .lineLimit(1)

                    if s1.qte != .none {
                        Text("⚡ \(s1.qte.displayNameZh)")
                            .font(.system(size: 9.5, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(Color.yellow.opacity(0.24))
                            .foregroundColor(.yellow)
                            .clipShape(Capsule())
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }

                // Vertical Top-3 bars (exact Web Tab 1 vertical column layout)
                VStack(spacing: 6) {
                    ForEach(Array(top3.enumerated()), id: \.offset) { rank, item in
                        let isTop = (rank == 0)
                        let pct = Int((item.prob * 100.0).rounded())
                        let barCol: Color = isTop ? .cyan : (item.prob >= 0.40 ? .mint : .secondary)
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text("#\(rank + 1) \(item.label)")
                                    .font(.system(size: 10, weight: isTop ? .bold : .semibold))
                                    .foregroundColor(isTop ? .white : .white.opacity(0.82))
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                                Text("\(pct)%")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(barCol)
                            }
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 3)
                                        .fill(Color.white.opacity(0.08))
                                    RoundedRectangle(cornerRadius: 3)
                                        .fill(barCol)
                                        .frame(width: max(2, geo.size.width * CGFloat(item.prob)))
                                }
                            }
                            .frame(height: 6)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 4)
                        .background(isTop ? Color.cyan.opacity(0.12) : V3SyncedPalette.well)
                        .cornerRadius(6)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(isTop ? Color.cyan.opacity(0.55) : Color.white.opacity(0.06), lineWidth: 0.8)
                        )
                    }
                }

                if needsVLMMenuAssist {
                    Text("⚠️ 選單停留過久，可由 VLM 協助脫離")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.yellow)
                        .lineLimit(2)
                }
            }
        }
    }
}

// MARK: - 2. Compact S0 Decision Confidence & Safety Monitor (Synced with Web Tab 1 Right Column)

struct V3CompactS0SafetyCard: View {
    let out: V3PipelineOutput
    var minimalFSMStatus: [String: Any] = [:]
    let isHumanTakeover: Bool

    private var activeSourceBadge: (text: String, color: Color) {
        if isHumanTakeover {
            return ("🎮 手把接管", .orange)
        }
        let fsmActive = (minimalFSMStatus["active"] as? Bool) ?? false
        if fsmActive {
            let lastTag = ((minimalFSMStatus["lastTag"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !lastTag.isEmpty && !lastTag.contains("neural_passthrough") {
                let clean = lastTag.replacingOccurrences(of: "pos:", with: "")
                return ("🧩 \(clean)", .mint)
            }
            if let leaf = (minimalFSMStatus["activeCallStack"] as? [String])?.last, !leaf.isEmpty {
                return ("🧩 \(leaf)", .cyan)
            }
        }
        let ov = out.fsmOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        if !ov.isEmpty && ov != "NONE" {
            return (ov, .mint)
        }
        return ("🧠 V3.3 ML", .cyan)
    }

    private func gaugeRow(title: String, val01: Double, displayText: String, color: Color) -> some View {
        let clamped = max(0.0, min(1.0, val01))
        return VStack(alignment: .leading, spacing: 2.5) {
            HStack {
                Text(title)
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(displayText)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(color)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(color)
                        .frame(width: max(2, geo.size.width * CGFloat(clamped)))
                }
            }
            .frame(height: 5.5)
        }
    }

    var body: some View {
        let s0 = out.s0
        let riskCol: Color = s0.riskProbCal > 0.55 ? .red : (s0.riskProbCal > 0.30 ? .orange : .green)
        let confCol: Color = s0.actConf < 0.65 ? .orange : .mint
        let oodCol: Color = s0.oodConf < 0.55 ? .yellow : .cyan
        let stuckCol: Color = s0.stuckProb > 0.55 ? .red : .secondary
        let src = activeSourceBadge

        V3SyncedCard(accent: out.safetyBrakeActive ? .red : (isHumanTakeover ? .orange : .mint)) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 4) {
                    Text("⚡ 決策信心與安全")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.mint)
                    Spacer(minLength: 2)
                    Text(src.text)
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(src.color.opacity(0.18))
                        .foregroundColor(src.color)
                        .cornerRadius(4)
                        .lineLimit(1)
                }

                gaugeRow(
                    title: "動作信心 ActConf",
                    val01: s0.actConf,
                    displayText: "\(Int((s0.actConf * 100).rounded()))%",
                    color: confCol
                )
                gaugeRow(
                    title: "場景熟悉 OOD",
                    val01: s0.oodConf,
                    displayText: "\(Int((s0.oodConf * 100).rounded()))%",
                    color: oodCol
                )
                gaugeRow(
                    title: "碰撞風險 Risk",
                    val01: s0.riskProbCal,
                    displayText: "\(Int((s0.riskProbCal * 100).rounded()))%",
                    color: riskCol
                )
                gaugeRow(
                    title: "卡死機率 Stuck",
                    val01: s0.stuckProb,
                    displayText: "\(Int((s0.stuckProb * 100).rounded()))%",
                    color: stuckCol
                )
                gaugeRow(
                    title: "🏎️ V3.3 時速 EgoSpeed",
                    val01: s0.egoSpeed,
                    displayText: String(format: "%.2f", s0.egoSpeed),
                    color: .cyan
                )

                Text(out.explanationZh.isEmpty ? "V3 世界模型 + Minimal SF 待命中" : out.explanationZh)
                    .font(.system(size: 8.8))
                    .foregroundColor(.secondary)
                    .lineLimit(2)
                    .padding(.top, 1)
            }
        }
    }
}

// MARK: - 3. Shared SF/GF Graph Metadata, Defensive Telemetry & Overrides Helper

private struct V3FSMTransitionEvent: Identifiable {
    let id: String
    let type: String   // "call" | "return" | "loop"
    let from: String
    let to: String
    let reason: String
    let step: Int
}

private struct V3K6StageMaskSpec {
    let stage: String
    let labelZh: String
    let allowAxes: [String]
    let allowButtons: [String]
}

private struct V3GraphNodeSpec: Identifiable {
    enum Kind {
        case sf(tier: Int)
        case gf(ruleId: String)
    }

    let id: String
    let shortTitle: String
    let titleZh: String
    let subtitle: String
    let file: String
    let kind: Kind
    let isLooping: Bool
    let loopBadge: String?
    let stages: [String]
    let normX: CGFloat
    let normY: CGFloat
    let boxW: CGFloat
    let boxH: CGFloat
}

private struct V3GraphCallReturnEdge: Identifiable {
    let id: String
    let caller: String
    let callee: String
    let callLabel: String
    let defaultReturnTag: String
    let isOptionalAtomicLink: Bool
}

private enum V3FSMGraphCatalog {
    static let graphEditorURL = URL(string: "http://127.0.0.1:8766/api/v3/fsm/graph.html")!

    static let loopingSkills: Set<String> = [
        "main_loop",
        "steal_and_sell_car",
        "opt_a_toggle_shield",
        "opt_a_driving_shield"
    ]

    static let builtInStageMasks: [String: V3K6StageMaskSpec] = [
        "door_prompt_triangle": .init(
            stage: "door_prompt_triangle",
            labelZh: "車門互動提示",
            allowAxes: [],
            allowButtons: ["triangle"]
        ),
        "qte_lockpick": .init(
            stage: "qte_lockpick",
            labelZh: "R環開鎖/點火 QTE",
            allowAxes: ["rx", "ry"],
            allowButtons: []
        ),
        "qte_mash_circle": .init(
            stage: "qte_mash_circle",
            labelZh: "K3 圓圈點火連按",
            allowAxes: [],
            allowButtons: ["circle"]
        ),
        "qte_mash_square": .init(
            stage: "qte_mash_square",
            labelZh: "方塊破窗/連按 QTE",
            allowAxes: [],
            allowButtons: ["square"]
        ),
        "switch_seat": .init(
            stage: "switch_seat",
            labelZh: "副駕換座位 ▷",
            allowAxes: [],
            allowButtons: ["dpad_left", "dpad_right"]
        ),
        "driving": .init(
            stage: "driving",
            labelZh: "三合一走廊駕駛",
            allowAxes: ["lx", "r2", "l2"],
            allowButtons: []
        ),
        "map_waypoint": .init(
            stage: "map_waypoint",
            labelZh: "地圖設噴漆店導航",
            allowAxes: [],
            allowButtons: ["touchpad", "options", "dpad_down", "dpad_up", "dpad_left", "dpad_right", "cross", "circle"]
        ),
        "sell_car_menu": .init(
            stage: "sell_car_menu",
            labelZh: "噴漆店賣車選單",
            allowAxes: [],
            allowButtons: ["dpad_down", "dpad_up", "cross", "circle"]
        ),
        "on_foot": .init(
            stage: "on_foot",
            labelZh: "步行尋車移動",
            allowAxes: ["lx", "ly", "rx"],
            allowButtons: ["cross"]
        )
    ]

    /// 4-Tier SF Hierarchy (11 canonical visual SF boxes covering all 12 registered skills incl. standalone `opt_a_driving_shield`) + 5 Slot 1 GF Envelope nodes.
    /// Sized for a spacious `840 × 580pt` base debug grid (`11.5–13pt` titles, zero truncated skill names, scaling cleanly to `135%` & `170%`).
    static let nodes: [V3GraphNodeSpec] = [
        // Tier 0: Outer Loop
        .init(
            id: "main_loop",
            shortTitle: "main_loop",
            titleZh: "🔄 頂層任務大迴圈",
            subtitle: "Top-level while(true) 持續委派任務，永不掉回舊版硬編碼 S0",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 0),
            isLooping: true,
            loopBadge: "↺ LOOP while(true)",
            stages: ["on_foot", "driving", "sell_car_menu"],
            normX: 0.45, normY: 0.085, boxW: 214, boxH: 52
        ),
        // Tier 1: Mission Chain
        .init(
            id: "steal_and_sell_car",
            shortTitle: "steal_and_sell_car",
            titleZh: "🎯 偷車→導航→開車→賣車鏈",
            subtitle: "4 階段任務主鏈：已上車自動跳過尋車、已有紫線 GPS 自動免開地圖",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 1),
            isLooping: true,
            loopBadge: "↺ continuous",
            stages: ["on_foot", "driving", "map_waypoint", "sell_car_menu"],
            normX: 0.45, normY: 0.255, boxW: 234, boxH: 52
        ),
        // Tier 2: Domain SFs (4 spacious columns)
        .init(
            id: "steal_car",
            shortTitle: "steal_car",
            titleZh: "🚗 偷車領域技能",
            subtitle: "喚醒鏡頭 → 長按△開門 → 呼叫 qte_lockpick / 破窗□ → K3 接線點火",
            file: "config/fsm/steal_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["door_prompt_triangle", "qte_lockpick", "qte_mash_square", "qte_mash_circle"],
            normX: 0.125, normY: 0.455, boxW: 184, boxH: 54
        ),
        .init(
            id: "set_paynspray_waypoint",
            shortTitle: "set_paynspray_waypoint",
            titleZh: "🗺️ 噴漆店 GPS 標記",
            subtitle: "零 VLM 確定性地圖巨集：自動開啟地圖標記最近「給點顏色」噴漆店",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["map_waypoint"],
            normX: 0.375, normY: 0.455, boxW: 192, boxH: 54
        ),
        .init(
            id: "opt_a_toggle_shield",
            shortTitle: "opt_a_toggle_shield",
            titleZh: "🛣️ 三合一走廊護盾",
            subtitle: "融合 9 格深度 + 9 格語意道路 + 小地圖紫線 GPS，含撞車急煞與副駕換座偵測（相容 opt_a_driving_shield）",
            file: "config/fsm/opt_a_toggle_shield.js",
            kind: .sf(tier: 2),
            isLooping: true,
            loopBadge: "↺ 60Hz",
            stages: ["driving", "switch_seat", "door_prompt_triangle"],
            normX: 0.625, normY: 0.455, boxW: 192, boxH: 54
        ),
        .init(
            id: "sell_car_menu",
            shortTitle: "sell_car_menu",
            titleZh: "💰 噴漆店賣車選單",
            subtitle: "進入噴漆店選單後 <=15s 自動方向鍵確認賣車，直到回到步行狀態",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["sell_car_menu", "on_foot"],
            normX: 0.875, normY: 0.455, boxW: 180, boxH: 54
        ),
        // Tier 3: Atomic SFs (5 columns)
        .init(
            id: "qte_lockpick",
            shortTitle: "qte_lockpick",
            titleZh: "🔓 R環開鎖 QTE",
            subtitle: "6 步純 CPU 視覺圓環 + 紅點峰值鎖定迴圈，支援防鏡頭空轉保護",
            file: "config/fsm/qte_lockpick.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_lockpick"],
            normX: 0.10, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "k3_hotwire",
            shortTitle: "k3_hotwire",
            titleZh: "🔑 K3 接線點火",
            subtitle: "接收 GF K3 未點火旗標或上車後自動執行 ○ 連按 + R 搖桿點火脈衝",
            file: "config/fsm/steal_car.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_circle"],
            normX: 0.30, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "switch_seat",
            shortTitle: "switch_seat",
            titleZh: "💺 換座位 ▷",
            subtitle: "純 CPU ROI 特徵比對右下「換座位 ▷」提示，靜止時觸發 dpad_right 切回駕駛座",
            file: "config/fsm/qte_switch_seat.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["switch_seat"],
            normX: 0.50, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "qte_mash_square",
            shortTitle: "qte_mash_square",
            titleZh: "⬜ 方塊連按/破窗",
            subtitle: "純 CPU SQUARE_ICON_SIG 模板比對驅動 □ 連按直到提示消失",
            file: "config/fsm/qte_mash_square.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_square"],
            normX: 0.70, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "qte_prompt_guard",
            shortTitle: "qte_prompt_guard",
            titleZh: "⚡ 互動提示守衛",
            subtitle: "通用 CV 特徵提示守衛（連按或長按模式），支援動態擷取簽章",
            file: "config/fsm/qte_prompt_guard.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["door_prompt_triangle", "qte_mash_square", "qte_mash_circle"],
            normX: 0.90, normY: 0.680, boxW: 148, boxH: 52
        ),
        // Slot 1: Immutable 60Hz GF Envelope (5 columns)
        .init(
            id: "gf_k2",
            shortTitle: "GF K2 · 30s零位移",
            titleZh: "🛑 K2 零位移急停 (30s)",
            subtitle: "Slot 1 靜態守衛：連續 >=30s 無有效位移 (motion < 0.35 & zDelta < 0.015) 強制急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K2"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.10, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k3",
            shortTitle: "GF K3 · 8s未點火",
            titleZh: "🔑 K3 未點火偵測 (8s)",
            subtitle: "Slot 1 靜態守衛：車內踩油門 (R2 > 0.5) 滿 8s 零速未發動 ──► 送出 k3NeedsHotwire 回饋喚醒 k3_hotwire",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K3"),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_circle"],
            normX: 0.30, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k4",
            shortTitle: "GF K4 · 30s水中",
            titleZh: "🌊 K4 水中卡死 (30s)",
            subtitle: "Slot 1 靜態守衛：s1 === in_water 且連續 >=30s 無游動推進時強制急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K4"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.50, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k5",
            shortTitle: "GF K5 · 30s單態上限",
            titleZh: "⏱️ K5 單態硬上限 (30s)",
            subtitle: "Slot 1 靜態守衛：非持續移動狀態下單一 tag 停留超過 30s 強制切斷急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K5"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.70, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k6",
            shortTitle: "GF K6 · 9階遮罩",
            titleZh: "🛡️ K6 9階動作遮罩 (60Hz)",
            subtitle: "Slot 1 靜態守衛：60Hz 每幀在 DualSense 輸出前套用 9 階段硬白名單，剝除非允許按鍵與搖桿軸",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K6"),
            isLooping: false,
            loopBadge: nil,
            stages: Array(builtInStageMasks.keys).sorted(),
            normX: 0.90, normY: 0.905, boxW: 148, boxH: 48
        )
    ]

    static let pairedEdges: [V3GraphCallReturnEdge] = [
        .init(
            id: "ml_to_mission",
            caller: "main_loop",
            callee: "steal_and_sell_car",
            callLabel: "CALL",
            defaultReturnTag: "round_done",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_steal",
            caller: "steal_and_sell_car",
            callee: "steal_car",
            callLabel: "S2",
            defaultReturnTag: "car_stolen",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_gps",
            caller: "steal_and_sell_car",
            callee: "set_paynspray_waypoint",
            callLabel: "S3b",
            defaultReturnTag: "gps_marked",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_corridor",
            caller: "steal_and_sell_car",
            callee: "opt_a_toggle_shield",
            callLabel: "20s",
            defaultReturnTag: "slice_done",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_sell",
            caller: "steal_and_sell_car",
            callee: "sell_car_menu",
            callLabel: "S4",
            defaultReturnTag: "car_sold",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_lockpick",
            caller: "steal_car",
            callee: "qte_lockpick",
            callLabel: "R環",
            defaultReturnTag: "unlocked",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_hotwire",
            caller: "steal_car",
            callee: "k3_hotwire",
            callLabel: "點火",
            defaultReturnTag: "ignited",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "corridor_to_seat",
            caller: "opt_a_toggle_shield",
            callee: "switch_seat",
            callLabel: "副駕",
            defaultReturnTag: "seat_switched",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_square",
            caller: "steal_car",
            callee: "qte_mash_square",
            callLabel: "破窗",
            defaultReturnTag: "window_broken",
            isOptionalAtomicLink: true
        ),
        .init(
            id: "corridor_to_prompt",
            caller: "opt_a_toggle_shield",
            callee: "qte_prompt_guard",
            callLabel: "提示",
            defaultReturnTag: "prompt_clear",
            isOptionalAtomicLink: true
        )
    ]

    static func canonicalNodeId(_ rawSkill: String) -> String {
        if rawSkill == "opt_a_driving_shield" {
            return "opt_a_toggle_shield"
        }
        return rawSkill
    }

    static func extractInt(_ raw: Any?, fallback: Int = 0) -> Int {
        if let i = raw as? Int { return i }
        if let n = raw as? NSNumber { return n.intValue }
        if let d = raw as? Double, d.isFinite { return Int(d.rounded()) }
        if let s = raw as? String, let i = Int(s) { return i }
        return fallback
    }

    static func extractDouble(_ raw: Any?, fallback: Double) -> Double {
        if let d = raw as? Double, d.isFinite { return d }
        if let n = raw as? NSNumber, n.doubleValue.isFinite { return n.doubleValue }
        if let i = raw as? Int { return Double(i) }
        if let f = raw as? Float, f.isFinite { return Double(f) }
        return fallback
    }

    static func extractCallCounts(_ raw: Any?) -> [String: Int] {
        if let typed = raw as? [String: Int] {
            return typed
        }
        if let numMap = raw as? [String: NSNumber] {
            var out: [String: Int] = [:]
            for (k, v) in numMap { out[k] = v.intValue }
            return out
        }
        if let anyMap = raw as? [String: Any] {
            var out: [String: Int] = [:]
            for (k, v) in anyMap {
                out[k] = extractInt(v, fallback: 0)
            }
            return out
        }
        return [:]
    }

    static func extractRecentTransitions(_ raw: Any?) -> [V3FSMTransitionEvent] {
        guard let list = raw as? [[String: Any]] else { return [] }
        var events: [V3FSMTransitionEvent] = []
        events.reserveCapacity(list.count)
        for (idx, item) in list.enumerated() {
            let type = ((item["type"] as? String) ?? (item["kind"] as? String) ?? "call").lowercased()
            let from = (item["from"] as? String)
                ?? (item["caller"] as? String)
                ?? (item["skill"] as? String)
                ?? ""
            let to = (item["to"] as? String)
                ?? (item["callee"] as? String)
                ?? (item["target"] as? String)
                ?? ""
            let reason = (item["reason"] as? String)
                ?? (item["outcome"] as? String)
                ?? (item["result"] as? String)
                ?? (item["tag"] as? String)
                ?? ""
            let step = extractInt(item["step"], fallback: idx)
            events.append(V3FSMTransitionEvent(
                id: "\(step)_\(idx)_\(type)_\(from)_\(to)",
                type: type,
                from: from,
                to: to,
                reason: reason,
                step: step
            ))
        }
        return events
    }

    static func shortInputSymbol(_ token: String) -> String {
        switch token.lowercased() {
        case "triangle": return "△"
        case "circle": return "○"
        case "square": return "□"
        case "cross": return "✕"
        case "dpad_up": return "▲"
        case "dpad_down": return "▼"
        case "dpad_left": return "◀"
        case "dpad_right": return "▶"
        case "touchpad": return "Touch"
        case "options": return "Opt"
        default: return token.uppercased()
        }
    }

    static func inferStage(guardFlags: [String: Any], s1: V3S1Perception, lastTag: String) -> String {
        if let explicit = guardFlags["actionMaskStage"] as? String,
           !explicit.isEmpty,
           explicit != "none" {
            return explicit
        }
        let lower = lastTag.lowercased()
        if lower.contains("switch_seat") { return "switch_seat" }
        if lower.contains("lockpick") { return "qte_lockpick" }
        if lower.contains("hotwire") || lower.contains("mash_circle") { return "qte_mash_circle" }
        if lower.contains("break_window") || lower.contains("mash_square") { return "qte_mash_square" }
        if lower.contains("hold_tri") || lower.contains("door_prompt") { return "door_prompt_triangle" }
        if lower.contains("paynspray") || lower.contains("waypoint") { return "map_waypoint" }
        if lower.contains("sell_menu") || lower.contains("sell_car") { return "sell_car_menu" }
        switch s1.state {
        case .inVehicle: return "driving"
        case .map: return "map_waypoint"
        case .menu: return "sell_car_menu"
        default: return "on_foot"
        }
    }

    static func stageMaskSpec(for stage: String, overrides: [String: Any]) -> V3K6StageMaskSpec {
        let base = builtInStageMasks[stage] ?? V3K6StageMaskSpec(
            stage: stage,
            labelZh: stage,
            allowAxes: [],
            allowButtons: []
        )
        guard let masks = overrides["stageMasks"] as? [String: Any],
              let dyn = masks[stage] as? [String: Any] else {
            return base
        }
        let axes = (dyn["allowAxes"] as? [String]) ?? base.allowAxes
        let buttons = (dyn["allowButtons"] as? [String]) ?? base.allowButtons
        return V3K6StageMaskSpec(
            stage: stage,
            labelZh: base.labelZh,
            allowAxes: axes,
            allowButtons: buttons
        )
    }

    static func currentDrivingThresholds(overrides: [String: Any]) -> (actConf: Double, oodConf: Double, cruiseR2: Double) {
        let nodeParams = overrides["nodeParams"] as? [String: Any]
        let toggleParams = (nodeParams?["opt_a_toggle_shield"] as? [String: Any])
            ?? (nodeParams?["opt_a_driving_shield"] as? [String: Any])
        let act = extractDouble(toggleParams?["takeoverActConf"], fallback: 0.80)
        let ood = extractDouble(toggleParams?["takeoverOodConf"], fallback: 0.78)
        let r2 = extractDouble(toggleParams?["corridorCruiseR2"], fallback: 0.65)
        return (act, ood, r2)
    }

    @MainActor
    @discardableResult
    static func applyDrivingTakeover(
        model: NativePS5StudioModel,
        takeoverActConf: Double,
        takeoverOodConf: Double,
        corridorCruiseR2: Double? = nil
    ) -> Bool {
        let projDir = model.resolvedProjectDir()
        var root = model.minimalFSM.currentOverridesDictionary(projectDir: projDir)
        if root["version"] == nil { root["version"] = 1 }
        var nodeParams = (root["nodeParams"] as? [String: Any]) ?? [:]
        for skill in ["opt_a_toggle_shield", "opt_a_driving_shield"] {
            var p = (nodeParams[skill] as? [String: Any]) ?? [:]
            p["takeoverActConf"] = (takeoverActConf * 100.0).rounded() / 100.0
            p["takeoverOodConf"] = (takeoverOodConf * 100.0).rounded() / 100.0
            if let r2 = corridorCruiseR2 {
                p["corridorCruiseR2"] = (r2 * 100.0).rounded() / 100.0
            }
            nodeParams[skill] = p
        }
        root["nodeParams"] = nodeParams
        let res = model.minimalFSM.applyOverrides(root, projectDir: projDir)
        return res.ok
    }

    @MainActor
    @discardableResult
    static func applyNodeParam(
        model: NativePS5StudioModel,
        nodeId: String,
        key: String,
        value: Double
    ) -> Bool {
        let projDir = model.resolvedProjectDir()
        var root = model.minimalFSM.currentOverridesDictionary(projectDir: projDir)
        if root["version"] == nil { root["version"] = 1 }
        var nodeParams = (root["nodeParams"] as? [String: Any]) ?? [:]
        let targets = (nodeId == "opt_a_toggle_shield")
            ? ["opt_a_toggle_shield", "opt_a_driving_shield"]
            : [nodeId]
        for t in targets {
            var p = (nodeParams[t] as? [String: Any]) ?? [:]
            p[key] = (value * 100.0).rounded() / 100.0
            nodeParams[t] = p
        }
        root["nodeParams"] = nodeParams
        return model.minimalFSM.applyOverrides(root, projectDir: projDir).ok
    }

    static func openBrowserGraphEditor() {
        NSWorkspace.shared.open(graphEditorURL)
    }
}

// MARK: - 4. Tab 0 Live SF Decision Chain, K6 Mask, 1-Click Takeover & 9-Bin 3-in-1 Corridor Card

struct V3LiveSFDecisionAndCorridorSummaryCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    var onOpenCallGraphTab: (() -> Void)? = nil
    var onOpenFullScreenCallGraph: (() -> Void)? = nil

    @State private var overrideFeedback: String = ""
    @State private var refreshNonce: Int = 0

    private enum TakeoverPreset {
        case fullSF
        case lowConf80
        case pureNeural
    }

    private func detectPreset(actConf: Double, oodConf: Double) -> TakeoverPreset? {
        if actConf >= 1.00 { return .fullSF }
        if actConf <= 0.01 && oodConf <= 0.01 { return .pureNeural }
        if abs(actConf - 0.80) <= 0.06 { return .lowConf80 }
        return nil
    }

    var body: some View {
        let _ = refreshNonce
        let fsm = model.minimalFSM.statusDictionary()
        let active = (fsm["active"] as? Bool) ?? false
        let entrySkill = (fsm["entrySkill"] as? String) ?? model.defaultMinimalFSMEntrySkill
        let rawStack = (fsm["activeCallStack"] as? [String]) ?? []
        let displayStack = !rawStack.isEmpty ? rawStack : [entrySkill.isEmpty ? "main_loop" : entrySkill]
        let callCounts = V3FSMGraphCatalog.extractCallCounts(fsm["callCounts"])
        let stepCount = V3FSMGraphCatalog.extractInt(fsm["stepCount"])
        let lastTag = ((fsm["lastTag"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let guardFlags = (fsm["guardFlags"] as? [String: Any]) ?? [:]
        let emergStop = (fsm["emergencyStop"] as? Bool) ?? false
        let stopReason = (fsm["stopReason"] as? String) ?? ""

        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let stageName = V3FSMGraphCatalog.inferStage(guardFlags: guardFlags, s1: out.s1, lastTag: lastTag)
        let maskSpec = V3FSMGraphCatalog.stageMaskSpec(for: stageName, overrides: overrides)
        let blockedCount = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedCount"])
        let thresholds = V3FSMGraphCatalog.currentDrivingThresholds(overrides: overrides)
        let activePreset = detectPreset(actConf: thresholds.actConf, oodConf: thresholds.oodConf)

        V3SyncedCard(accent: emergStop ? .red : (active ? .mint : .cyan)) {
            VStack(alignment: .leading, spacing: 8) {
                // Header Row
                HStack(spacing: 6) {
                    Text("🌳 即時 SF 決策與三合一走廊")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.mint)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    Text(
                        emergStop
                            ? "🔴 急停 \(stopReason)"
                            : (isHumanTakeover ? "🎮 手把接管" : (active ? "🟢 60Hz #\(stepCount)" : "⚪ 待命"))
                    )
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background((emergStop ? Color.red : (active ? Color.green : Color.gray)).opacity(0.20))
                    .foregroundColor(emergStop ? .red : (active ? .mint : .secondary))
                    .cornerRadius(4)
                    .lineLimit(1)

                    if let onOpenFullScreenCallGraph {
                        Button(action: onOpenFullScreenCallGraph) {
                            Text("🔍 全畫面呼叫圖")
                                .font(.system(size: 8.5, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.mini)
                    } else if let onOpenCallGraphTab {
                        Button(action: onOpenCallGraphTab) {
                            Text("呼叫圖 ➔")
                                .font(.system(size: 8.5, weight: .bold))
                        }
                        .buttonStyle(.bordered)
                        .tint(.cyan)
                        .controlSize(.mini)
                    }
                }

                // 1. Live Call Stack Breadcrumb + Active lastTag
                callStackBreadcrumbSection(
                    stack: displayStack,
                    isActive: active,
                    callCounts: callCounts,
                    lastTag: lastTag
                )

                // 2. Active GF K6 Stage Action Mask Row (Allowed Axes/Buttons Pills + Blocked Count)
                k6StageMaskRow(mask: maskSpec, blockedCount: blockedCount)

                // 3. Quick 1-Click Driving Takeover Mode Buttons
                quickTakeoverButtonsRow(
                    activePreset: activePreset,
                    thresholds: thresholds
                )

                Divider().background(Color.white.opacity(0.08))

                // 4. Live 9-Bin 3-in-1 Driving Corridor Bar (corridorDepth9 + corridorRoad9 + minimapNavSteer Purple GPS Arrow)
                V3NineBinCorridorBarView(
                    s1: out.s1,
                    finalSteerLX: (out.valid && !out.humanTakeover)
                        ? (Double(out.lx) / 32767.0)
                        : model.leftStickX,
                    finalR2: max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
                )
            }
        }
    }

    private func callStackBreadcrumbSection(
        stack: [String],
        isActive: Bool,
        callCounts: [String: Int],
        lastTag: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(Array(stack.enumerated()), id: \.offset) { idx, skill in
                        let isLeaf = (idx == stack.count - 1)
                        let hasLoop = V3FSMGraphCatalog.loopingSkills.contains(skill)
                        let cnt = callCounts[skill] ?? 0
                        let pillTint: Color = !isActive ? .gray : (isLeaf ? .mint : .cyan)

                        HStack(spacing: 3) {
                            Text(skill)
                                .font(.system(size: 9.2, weight: isLeaf ? .bold : .semibold, design: .monospaced))
                            if hasLoop {
                                Text("↺")
                                    .font(.system(size: 9.5, weight: .black))
                                    .foregroundColor(isActive ? .yellow : .secondary)
                            }
                            if cnt > 0 {
                                Text("#\(cnt)")
                                    .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.75))
                            }
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(pillTint.opacity(isLeaf && isActive ? 0.24 : 0.12))
                        .foregroundColor(isActive ? .white : .secondary)
                        .cornerRadius(5)
                        .overlay(
                            RoundedRectangle(cornerRadius: 5)
                                .stroke(pillTint.opacity(isLeaf && isActive ? 0.85 : 0.30), lineWidth: isLeaf ? 1.1 : 0.7)
                        )

                        if idx < stack.count - 1 {
                            Text("➔")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundColor(.cyan.opacity(0.85))
                        }
                    }
                }
            }

            HStack(spacing: 5) {
                Text("Tag:")
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                let shownTag = lastTag.isEmpty ? (out.fsmOverride.isEmpty || out.fsmOverride == "NONE" ? "neural_passthrough" : out.fsmOverride) : lastTag
                let intervened = shownTag.hasPrefix("pos:") || (!shownTag.contains("passthrough") && shownTag != "NONE")
                Text(shownTag)
                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background((intervened ? Color.mint : Color.cyan).opacity(0.18))
                    .foregroundColor(intervened ? .mint : .cyan)
                    .cornerRadius(3.5)
                    .lineLimit(1)

                Spacer(minLength: 2)

                if !overrideFeedback.isEmpty {
                    Text(overrideFeedback)
                        .font(.system(size: 8.2, weight: .bold))
                        .foregroundColor(.green)
                        .lineLimit(1)
                }
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5.5)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }

    private func k6StageMaskRow(mask: V3K6StageMaskSpec, blockedCount: Int) -> some View {
        HStack(spacing: 4) {
            Text("🛡️ K6")
                .font(.system(size: 8.5, weight: .black, design: .monospaced))
                .foregroundColor(.purple)

            Text(mask.stage)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(Color.purple.opacity(0.22))
                .foregroundColor(.white)
                .cornerRadius(3.5)
                .lineLimit(1)
                .help("GF K6 硬性動作遮罩階段：\(mask.labelZh)")

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 3) {
                    ForEach(mask.allowAxes, id: \.self) { ax in
                        Text(ax.uppercased())
                            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.cyan.opacity(0.20))
                            .foregroundColor(.cyan)
                            .cornerRadius(3)
                    }
                    ForEach(mask.allowButtons.prefix(6), id: \.self) { btn in
                        Text(V3FSMGraphCatalog.shortInputSymbol(btn))
                            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.mint.opacity(0.22))
                            .foregroundColor(.mint)
                            .cornerRadius(3)
                    }
                    if mask.allowButtons.count > 6 {
                        Text("+\(mask.allowButtons.count - 6)")
                            .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                            .foregroundColor(.mint)
                    }
                    if mask.allowAxes.isEmpty && mask.allowButtons.isEmpty {
                        Text("全封鎖")
                            .font(.system(size: 8.0, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }
            }

            Spacer(minLength: 2)

            Text("攔截 \(blockedCount)")
                .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background((blockedCount > 0 ? Color.orange : Color.white).opacity(blockedCount > 0 ? 0.22 : 0.06))
                .foregroundColor(blockedCount > 0 ? .orange : .secondary)
                .cornerRadius(3.5)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 4.5)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }

    private func quickTakeoverButtonsRow(
        activePreset: TakeoverPreset?,
        thresholds: (actConf: Double, oodConf: Double, cruiseR2: Double)
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🎛️ 走廊接管模式")
                    .font(.system(size: 8.8, weight: .bold))
                    .foregroundColor(.secondary)
                Spacer()
                Text(String(
                    format: "門檻 Act<%.0f%% · OOD<%.0f%%",
                    thresholds.actConf * 100.0,
                    thresholds.oodConf * 100.0
                ))
                .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.cyan.opacity(0.9))
            }

            HStack(spacing: 5) {
                takeoverPresetButton(
                    title: "🚀 100% SF 接管",
                    isSelected: activePreset == .fullSF,
                    tint: .mint
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 1.01,
                        takeoverOodConf: 1.01
                    ) {
                        overrideFeedback = "✓ 已切 100% SF"
                        refreshNonce += 1
                    }
                }

                takeoverPresetButton(
                    title: "⚖️ 低信心接管 80%",
                    isSelected: activePreset == .lowConf80,
                    tint: .cyan
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 0.80,
                        takeoverOodConf: 0.78
                    ) {
                        overrideFeedback = "✓ 已切 80% 混合"
                        refreshNonce += 1
                    }
                }

                takeoverPresetButton(
                    title: "🧠 純神經網路",
                    isSelected: activePreset == .pureNeural,
                    tint: .purple
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 0.0,
                        takeoverOodConf: 0.0
                    ) {
                        overrideFeedback = "✓ 已切純神經"
                        refreshNonce += 1
                    }
                }
            }
        }
    }

    private func takeoverPresetButton(
        title: String,
        isSelected: Bool,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 9.0, weight: isSelected ? .heavy : .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 4.5)
                .padding(.horizontal, 4)
                .background(isSelected ? tint.opacity(0.30) : V3SyncedPalette.well)
                .foregroundColor(isSelected ? .white : .white.opacity(0.80))
                .cornerRadius(5.5)
                .overlay(
                    RoundedRectangle(cornerRadius: 5.5)
                        .stroke(isSelected ? tint : Color.white.opacity(0.10), lineWidth: isSelected ? 1.3 : 0.7)
                )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - 4B. Live 9-Bin 3-in-1 Driving Corridor Bar (Depth9 + Road9 + Purple Minimap GPS Arrow)

struct V3NineBinCorridorBarView: View {
    let s1: V3S1Perception
    let finalSteerLX: Double
    let finalR2: Double

    private static let binLabels = ["L4", "L3", "L2", "L1", "C", "R1", "R2", "R3", "R4"]

    var body: some View {
        let depth9: [Double] = s1.corridorDepth9.count == 9
            ? s1.corridorDepth9
            : Array(repeating: 0.85, count: 9)
        let road9: [Double] = s1.corridorRoad9.count == 9
            ? s1.corridorRoad9
            : Array(repeating: 0.50, count: 9)

        let hasMinimapGps = abs(s1.minimapNavSteer) > 0.015
        let hasAnyGps = hasMinimapGps || s1.hasGpsAux
        let gpsSteer = max(-1.0, min(1.0, hasMinimapGps ? s1.minimapNavSteer : (s1.hasGpsAux ? s1.navSteerAux : 0.0)))
        let clampedLX = max(-1.0, min(1.0, finalSteerLX))

        // Highlight best drivable corridor bin (matching 3-in-1 SF fusion intuition)
        let bestBinIndex: Int = {
            var bestIdx = 4
            var bestScore = -999.0
            for i in 0..<9 {
                let az = (Double(i) - 4.0) / 4.0
                let d = max(0.0, min(1.0, depth9[i]))
                let r = max(0.0, min(1.0, road9[i]))
                if d < 0.35 { continue }
                let navBonus = hasAnyGps ? (1.0 - min(1.0, abs(az - gpsSteer))) * 0.40 : 0.0
                let centerBonus = (1.0 - abs(az) * 0.5) * 0.20
                let sc = d * 0.45 + r * 0.40 + navBonus + centerBonus
                if sc > bestScore {
                    bestScore = sc
                    bestIdx = i
                }
            }
            return bestIdx
        }()

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text("🛣️ 9 格三合一走廊 (Depth9 × Road9 × 紫線GPS)")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)

                Spacer(minLength: 2)

                Text(
                    hasAnyGps
                        ? String(format: "🟣GPS %+.2f · LX %+.2f", gpsSteer, clampedLX)
                        : String(format: "路心 %+.2f · LX %+.2f", s1.roadCenterX, clampedLX)
                )
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(hasAnyGps ? V3SyncedPalette.gpsPurple : .mint)
                .lineLimit(1)
            }

            // Purple Minimap GPS Arrow Track + Live LX Steer Marker
            GeometryReader { geo in
                let w = max(12, geo.size.width)
                let gpsX = CGFloat((gpsSteer + 1.0) * 0.5) * (w - 44) + 22
                let lxX = CGFloat((clampedLX + 1.0) * 0.5) * (w - 28) + 14

                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Color.white.opacity(0.05))
                        .frame(height: 14)

                    // Center reference tick
                    Rectangle()
                        .fill(Color.white.opacity(0.24))
                        .frame(width: 1, height: 14)
                        .position(x: w * 0.5, y: 7)

                    // Commanded LX steer marker (cyan triangle/pill)
                    Text("LX")
                        .font(.system(size: 7.2, weight: .black, design: .monospaced))
                        .padding(.horizontal, 3.5)
                        .padding(.vertical, 1)
                        .background(Color.cyan.opacity(0.28))
                        .foregroundColor(.cyan)
                        .cornerRadius(2.5)
                        .position(x: lxX, y: 7)

                    // Purple Minimap GPS route arrow
                    HStack(spacing: 2) {
                        Text(gpsSteer < -0.12 ? "◀" : (gpsSteer > 0.12 ? "▶" : "▼"))
                            .font(.system(size: 8, weight: .black))
                        Text(hasAnyGps ? "GPS" : "無GPS")
                            .font(.system(size: 7.5, weight: .black, design: .monospaced))
                    }
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1)
                    .background((hasAnyGps ? V3SyncedPalette.gpsPurple : Color.gray).opacity(hasAnyGps ? 0.34 : 0.18))
                    .foregroundColor(hasAnyGps ? V3SyncedPalette.gpsPurple : .secondary)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3)
                            .stroke(hasAnyGps ? V3SyncedPalette.gpsPurple : .clear, lineWidth: 0.9)
                    )
                    .cornerRadius(3)
                    .position(x: hasAnyGps ? gpsX : w * 0.5, y: 7)
                }
            }
            .frame(height: 15)

            // 9-Bin Depth + Semantic Road Dual-Layer Bars
            HStack(alignment: .bottom, spacing: 4) {
                ForEach(0..<9, id: \.self) { idx in
                    let d = max(0.0, min(1.0, depth9[idx]))
                    let r = max(0.0, min(1.0, road9[idx]))
                    let isBlocked = d < 0.35
                    let isBest = (idx == bestBinIndex) && !isBlocked
                    let depthCol: Color = isBlocked
                        ? .red
                        : (d < 0.55 ? .orange : (isBest ? .mint : .cyan))

                    VStack(spacing: 2) {
                        Text("\(Int((d * 100).rounded()))")
                            .font(.system(size: 7.5, weight: isBest ? .black : .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(isBlocked ? .red : (isBest ? .mint : .secondary))

                        GeometryReader { geo in
                            let h = geo.size.height
                            let w = geo.size.width
                            ZStack(alignment: .bottom) {
                                RoundedRectangle(cornerRadius: 3.5)
                                    .fill(V3SyncedPalette.deepWell)

                                // Outer bar: 9-bin Depth clearance
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(depthCol.opacity(isBest ? 0.52 : 0.34))
                                    .frame(height: max(2, h * CGFloat(d)))

                                // Inner core bar: 9-bin Semantic Road ratio (purple)
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(V3SyncedPalette.roadPurple.opacity(0.92))
                                    .frame(width: max(4, w * 0.46), height: max(r > 0.03 ? 2 : 0, h * CGFloat(r)))

                                // 35% minBinClearance threshold line
                                Rectangle()
                                    .fill(Color.red.opacity(0.42))
                                    .frame(height: 1)
                                    .offset(y: -(h * 0.35))
                            }
                        }
                        .frame(height: 36)
                        .overlay(
                            RoundedRectangle(cornerRadius: 3.5)
                                .stroke(
                                    isBest ? Color.mint : (isBlocked ? Color.red.opacity(0.75) : Color.white.opacity(0.08)),
                                    lineWidth: isBest ? 1.3 : 0.7
                                )
                        )

                        Text(Self.binLabels[idx])
                            .font(.system(size: 8.0, weight: isBest ? .black : .semibold, design: .monospaced))
                            .foregroundColor(isBest ? .mint : .secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .help(String(
                        format: "走廊格 %@ · 深度淨空 %.0f%% · 道路語意 %.0f%%",
                        Self.binLabels[idx], d * 100.0, r * 100.0
                    ))
                }
            }

            // Legend row
            HStack(spacing: 8) {
                HStack(spacing: 3) {
                    RoundedRectangle(cornerRadius: 1.5).fill(Color.cyan.opacity(0.65)).frame(width: 7, height: 7)
                    Text("外柱:淨空Depth9")
                }
                HStack(spacing: 3) {
                    RoundedRectangle(cornerRadius: 1.5).fill(V3SyncedPalette.roadPurple).frame(width: 7, height: 7)
                    Text("內芯:道路Road9")
                }
                HStack(spacing: 3) {
                    Circle().fill(V3SyncedPalette.gpsPurple).frame(width: 6, height: 6)
                    Text("紫線GPS導引")
                }
                Spacer(minLength: 2)
                Text(String(format: "油門 R2 %.0f%%", finalR2 * 100.0))
                    .monospacedDigit()
                    .foregroundColor(.green)
            }
            .font(.system(size: 7.8, weight: .semibold, design: .monospaced))
            .foregroundColor(.secondary)
        }
        .padding(7)
        .background(V3SyncedPalette.well)
        .cornerRadius(7)
    }
}

// MARK: - 5. Unified Mission Roadmap + Self-Perception Card (Synced with Web Tab 2 Top)

struct V3UnifiedRoadmapAndPerceptionCard: View {
    let modelVersionTag: String
    let plan: V3S2PlanSnapshot
    let out: V3PipelineOutput
    let stageRegressionCount: Int
    let minimalFSMStatus: [String: Any]
    let isHumanTakeover: Bool
    @Binding var customGoalDraft: String
    @Binding var onlyLitFilter: Bool
    let onSelectGoal: (String) -> Void

    private var controlOwnerText: (text: String, color: Color) {
        if isHumanTakeover { return ("🎮 人類手把接管", .orange) }
        if (minimalFSMStatus["active"] as? Bool) == true {
            if let leaf = (minimalFSMStatus["activeCallStack"] as? [String])?.last, !leaf.isEmpty {
                return ("🧩 SF: \(leaf)", .mint)
            }
            let entry = (minimalFSMStatus["entrySkill"] as? String) ?? "main_loop"
            return ("🧩 JS FSM (\(entry))", .mint)
        }
        return ("⚡ V3 策略主控", .cyan)
    }

    var body: some View {
        let total = max(1, plan.chain.count)
        let activeIdx = max(0, min(total - 1, plan.activeIndex))
        let pct = Int(((Double(activeIdx + 1) / Double(total)) * 100.0).rounded())
        let owner = controlOwnerText
        let s1 = out.s1
        let hasMinimapGps = abs(s1.minimapNavSteer) > 0.015

        V3SyncedCard(accent: .mint) {
            VStack(alignment: .leading, spacing: 8) {
                // Header
                HStack(spacing: 6) {
                    Text("🗺️ \(modelVersionTag.isEmpty ? "V3.3" : modelVersionTag) 任務路線 & S2 意識")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.cyan)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text("階段 \(activeIdx + 1)/\(total) · \(pct)% · 倒退 \(stageRegressionCount)")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(stageRegressionCount > 0 ? .orange : .mint)
                }

                // Inline Self-Perception Banner (`📍 自我感知`)
                HStack(spacing: 6) {
                    Text("📍 自我感知：")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(.pink)
                    Text(s1.state.displayNameZh)
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.white)
                    Text(String(format: "🏎️ %.2f", out.s0.egoSpeed))
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                    Text(
                        hasMinimapGps
                            ? String(format: "🟣GPS %+.2f", s1.minimapNavSteer)
                            : (s1.hasGpsAux ? String(format: "GPS %+.2f", s1.navSteerAux) : "GPS 無")
                    )
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor((hasMinimapGps || s1.hasGpsAux) ? V3SyncedPalette.gpsPurple : .secondary)
                    Spacer(minLength: 2)
                    Text(owner.text)
                        .font(.system(size: 9, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(owner.color.opacity(0.18))
                        .foregroundColor(owner.color)
                        .cornerRadius(4)
                        .lineLimit(1)
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 5)
                .background(V3SyncedPalette.well)
                .cornerRadius(6)

                // Progress bar
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 3).fill(Color.white.opacity(0.08))
                        RoundedRectangle(cornerRadius: 3)
                            .fill(LinearGradient(colors: [.cyan, .green], startPoint: .leading, endPoint: .trailing))
                            .frame(width: max(8, geo.size.width * CGFloat(activeIdx + 1) / CGFloat(total)))
                    }
                }
                .frame(height: 5)

                // Unified 6-Stage Roadmap Grid (2 columns x 3 rows for crisp readability in 480px cockpit)
                LazyVGrid(
                    columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)],
                    spacing: 6
                ) {
                    ForEach(Array(plan.chain.enumerated()), id: \.offset) { idx, node in
                        let isDone = idx < activeIdx
                        let isCur = idx == activeIdx
                        let tint: Color = isCur ? .green : (isDone ? .cyan : .gray)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 4) {
                                Text(isDone ? "✓ S\(idx + 1)" : (isCur ? "▶ S\(idx + 1)" : "○ S\(idx + 1)"))
                                    .font(.system(size: 9, weight: .black, design: .monospaced))
                                    .foregroundColor(tint)
                                Spacer(minLength: 2)
                                Text(isDone ? "完成" : (isCur ? "● 進行中" : "待命"))
                                    .font(.system(size: 8.5, weight: .bold))
                                    .foregroundColor(isCur ? .green : .secondary)
                            }
                            Text(node.titleZh)
                                .font(.system(size: 10, weight: isCur ? .bold : .medium))
                                .foregroundColor(isCur ? .white : .white.opacity(0.75))
                                .lineLimit(1)
                            Text(node.intentBankKey)
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundColor(.secondary)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(tint.opacity(isCur ? 0.22 : (isDone ? 0.10 : 0.04)))
                        .cornerRadius(6)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(tint.opacity(isCur ? 0.90 : 0.22), lineWidth: isCur ? 1.3 : 0.8)
                        )
                    }
                }

                // Inline Goal Input + Apply + Only-Lit Filter
                HStack(spacing: 6) {
                    TextField("任務目標 (如 steal_and_sell_car)", text: $customGoalDraft)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 10, design: .monospaced))
                        .onAppear {
                            if customGoalDraft.isEmpty { customGoalDraft = plan.goalText }
                        }

                    Button("💾 套用") {
                        let trimmed = customGoalDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty { onSelectGoal(trimmed) }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)
                    .controlSize(.small)

                    Button {
                        onlyLitFilter.toggle()
                    } label: {
                        Text(onlyLitFilter ? "✨ 僅亮燈:ON" : "✨ 僅看亮燈")
                            .font(.system(size: 9.5, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .tint(onlyLitFilter ? .yellow : .gray)
                    .controlSize(.small)
                }
            }
        }
    }
}

// MARK: - 6. Shared Runtime Snapshot & Zoomable High-Legibility SF/GF Call Graph Engine

enum V3CallGraphZoomPreset: String, CaseIterable, Identifiable {
    case z100 = "100%"
    case z135 = "135%"
    case z170 = "170%"

    var id: String { rawValue }

    var factor: CGFloat {
        switch self {
        case .z100: return 1.00
        case .z135: return 1.35
        case .z170: return 1.70
        }
    }
}

fileprivate struct V3GraphRuntimeSnapshot {
    let active: Bool
    let entrySkill: String
    let stepCount: Int
    let lastStepMs: Double
    let lastTag: String
    let emergencyStop: Bool
    let stopReason: String
    let activeStackCanonical: [String]
    let activeNodeSet: Set<String>
    let activeCallPairs: Set<String>
    let registeredCanonical: Set<String>
    let callCounts: [String: Int]
    let recentTransitions: [V3FSMTransitionEvent]
    let returnHighlightOutcomes: [String: String] // edge.id -> outcome reason
    let k3FlagActive: Bool
    let activeMaskStage: String
    let k6BlockedCount: Int
    let k6BlockedTicks: Int
    let lastMaskedInputs: [String]
    let triggeredGuards: Set<String>

    @MainActor
    static func capture(model: NativePS5StudioModel, out: V3PipelineOutput) -> V3GraphRuntimeSnapshot {
        let fsm = model.minimalFSM.statusDictionary()
        let active = (fsm["active"] as? Bool) ?? false
        let entrySkill = (fsm["entrySkill"] as? String) ?? model.defaultMinimalFSMEntrySkill
        let stepCount = V3FSMGraphCatalog.extractInt(fsm["stepCount"])
        let lastStepMs = V3FSMGraphCatalog.extractDouble(fsm["lastStepMs"], fallback: 0.0)
        let lastTag = ((fsm["lastTag"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let emergencyStop = (fsm["emergencyStop"] as? Bool) ?? false
        let stopReason = (fsm["stopReason"] as? String) ?? ""
        let guardFlags = (fsm["guardFlags"] as? [String: Any]) ?? [:]
        let rawRegistered = (fsm["registeredSkills"] as? [String]) ?? []
        let rawStack = (fsm["activeCallStack"] as? [String]) ?? []
        let rawCounts = V3FSMGraphCatalog.extractCallCounts(fsm["callCounts"])
        let transitions = V3FSMGraphCatalog.extractRecentTransitions(fsm["recentTransitions"])

        let stackCanon = rawStack.map { V3FSMGraphCatalog.canonicalNodeId($0) }
        var activeNodes = Set(stackCanon)
        if active && activeNodes.isEmpty && !entrySkill.isEmpty {
            activeNodes.insert(V3FSMGraphCatalog.canonicalNodeId(entrySkill))
        }

        var activePairs = Set<String>()
        if stackCanon.count >= 2 {
            for i in 0..<(stackCanon.count - 1) {
                activePairs.insert("\(stackCanon[i])->\(stackCanon[i + 1])")
            }
        }

        var countsCanon: [String: Int] = [:]
        for (k, v) in rawCounts {
            let ck = V3FSMGraphCatalog.canonicalNodeId(k)
            countsCanon[ck, default: 0] += v
        }

        var returnOutcomes: [String: String] = [:]
        for ev in transitions.suffix(10) where ev.type.contains("ret") {
            let a = V3FSMGraphCatalog.canonicalNodeId(ev.from)
            let b = V3FSMGraphCatalog.canonicalNodeId(ev.to)
            for edge in V3FSMGraphCatalog.pairedEdges {
                let matchesCalleeToCaller = (a == edge.callee && b == edge.caller)
                let matchesCallerToCallee = (a == edge.caller && b == edge.callee)
                let matchesCalleeOnly = (a == edge.callee && b.isEmpty)
                if matchesCalleeToCaller || matchesCallerToCallee || matchesCalleeOnly {
                    returnOutcomes[edge.id] = ev.reason.isEmpty ? edge.defaultReturnTag : ev.reason
                }
            }
        }

        let k1k5 = model.worldModelV3.latestWatchdogK1K5
        let k3Flag = ((guardFlags["k3NeedsHotwire"] as? Bool) ?? false) || k1k5.k3Alert
        let stage = V3FSMGraphCatalog.inferStage(guardFlags: guardFlags, s1: out.s1, lastTag: lastTag)
        let k6Blocked = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedCount"])
        let k6BlockedTicks = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedTicks"])
        let lastMasked = (guardFlags["lastMaskedInputs"] as? [String]) ?? []

        var trigGuards = Set<String>()
        if (emergencyStop && stopReason.contains("K2")) || k1k5.k2Alert { trigGuards.insert("gf_k2") }
        if k3Flag { trigGuards.insert("gf_k3") }
        if (emergencyStop && stopReason.contains("K4")) || k1k5.k4Alert { trigGuards.insert("gf_k4") }
        if (emergencyStop && stopReason.contains("K5")) || k1k5.k5Alert { trigGuards.insert("gf_k5") }
        if active || !stage.isEmpty { trigGuards.insert("gf_k6") }

        let regCanon = Set(rawRegistered.map { V3FSMGraphCatalog.canonicalNodeId($0) })

        return V3GraphRuntimeSnapshot(
            active: active,
            entrySkill: entrySkill,
            stepCount: stepCount,
            lastStepMs: lastStepMs,
            lastTag: lastTag,
            emergencyStop: emergencyStop,
            stopReason: stopReason,
            activeStackCanonical: stackCanon,
            activeNodeSet: activeNodes,
            activeCallPairs: activePairs,
            registeredCanonical: regCanon,
            callCounts: countsCanon,
            recentTransitions: transitions,
            returnHighlightOutcomes: returnOutcomes,
            k3FlagActive: k3Flag,
            activeMaskStage: stage,
            k6BlockedCount: k6Blocked,
            k6BlockedTicks: k6BlockedTicks,
            lastMaskedInputs: lastMasked,
            triggeredGuards: trigGuards
        )
    }
}

/// High-legibility Retina Vector Call Graph Canvas (`11.5–13pt` titles at 100%, scaling cleanly at 135% / 170%).
fileprivate struct V3CallGraphVectorStageView: View {
    let snap: V3GraphRuntimeSnapshot
    let zoomFactor: CGFloat
    let baseWidth: CGFloat
    let baseHeight: CGFloat
    let onlyLitFilter: Bool
    @Binding var selectedNodeId: String?

    var body: some View {
        let stageW = baseWidth * zoomFactor
        let stageH = baseHeight * zoomFactor

        ZStack {
            vectorEdgesAndTiersCanvas(snap: snap, z: zoomFactor)

            ForEach(V3FSMGraphCatalog.nodes) { node in
                let pos = CGPoint(x: node.normX * stageW, y: node.normY * stageH)
                graphNodeButton(node: node, snap: snap, z: zoomFactor)
                    .position(pos)
            }
        }
        .frame(width: stageW, height: stageH)
    }

    private func vectorEdgesAndTiersCanvas(snap: V3GraphRuntimeSnapshot, z: CGFloat) -> some View {
        let nodeLookup: [String: V3GraphNodeSpec] = Dictionary(
            uniqueKeysWithValues: V3FSMGraphCatalog.nodes.map { ($0.id, $0) }
        )

        return Canvas { ctx, canvasSize in
            let w = canvasSize.width
            let h = canvasSize.height

            // 1. Crisp tier header tags
            let tierGuides: [(yFrac: CGFloat, tag: String, col: Color)] = [
                (0.018, "TIER 0 · 外層常駐大迴圈", .yellow.opacity(0.75)),
                (0.182, "TIER 1 · 4階段任務主鏈", .cyan.opacity(0.75)),
                (0.368, "TIER 2 · 領域技能 Domain SFs", .mint.opacity(0.75)),
                (0.598, "TIER 3 · 原子技能 Atomic SFs", .teal.opacity(0.75))
            ]
            for tg in tierGuides {
                let txt = Text(tg.tag)
                    .font(.system(size: 9.5 * z, weight: .bold, design: .monospaced))
                    .foregroundColor(tg.col)
                ctx.draw(txt, at: CGPoint(x: 10 * z, y: tg.yFrac * h), anchor: .topLeading)
            }

            // 2. Slot 1 Immutable 60Hz GF Envelope Box at bottom
            let envTop = h * 0.802
            let envRect = CGRect(x: 8 * z, y: envTop, width: max(20, w - 16 * z), height: h - envTop - 8 * z)
            let envPath = Path(roundedRect: envRect, cornerRadius: 9 * z)
            ctx.fill(envPath, with: .color(Color.purple.opacity(0.08)))
            ctx.stroke(
                envPath,
                with: .color(Color.purple.opacity(0.55)),
                style: StrokeStyle(lineWidth: 1.3 * z, dash: [6 * z, 3.5 * z])
            )
            let envTitle = Text("🛡️ Slot 1 · 60Hz 唯讀安全護欄包絡 (GF K2–K6 強制過濾所有 DualSense 輸出)")
                .font(.system(size: 10.0 * z, weight: .bold, design: .monospaced))
                .foregroundColor(Color.purple.opacity(0.95))
            ctx.draw(envTitle, at: CGPoint(x: 14 * z, y: envTop + 5 * z), anchor: .topLeading)

            for xFrac in [0.10, 0.50, 0.70, 0.90] as [CGFloat] {
                var gfFeed = Path()
                gfFeed.move(to: CGPoint(x: xFrac * w, y: h * 0.730))
                gfFeed.addLine(to: CGPoint(x: xFrac * w, y: envTop))
                ctx.stroke(
                    gfFeed,
                    with: .color(Color.purple.opacity(0.24)),
                    style: StrokeStyle(lineWidth: 1.1 * z, dash: [3 * z, 3 * z])
                )
            }

            // 3. `↺ LOOP` cyclic self-arcs on `main_loop`, `steal_and_sell_car`, and `opt_a_toggle_shield`
            for loopNodeId in ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"] {
                guard let n = nodeLookup[loopNodeId] else { continue }
                let cx = n.normX * w
                let cy = n.normY * h
                let bw = n.boxW * z
                let isNodeLit = snap.activeNodeSet.contains(n.id)
                let loopCol: Color = isNodeLit ? .yellow : .yellow.opacity(0.62)
                let rightEdge = cx + bw * 0.5
                let startPt = CGPoint(x: rightEdge - 2 * z, y: cy - 11 * z)
                let endPt = CGPoint(x: rightEdge - 1 * z, y: cy + 11 * z)
                let bulge: CGFloat = ((n.id == "opt_a_toggle_shield") ? 22 : 42) * z

                var arc = Path()
                arc.move(to: startPt)
                arc.addCurve(
                    to: endPt,
                    control1: CGPoint(x: rightEdge + bulge, y: cy - 26 * z),
                    control2: CGPoint(x: rightEdge + bulge, y: cy + 26 * z)
                )
                if isNodeLit {
                    ctx.stroke(arc, with: .color(.yellow.opacity(0.26)), lineWidth: 5.0 * z)
                }
                ctx.stroke(
                    arc,
                    with: .color(loopCol),
                    style: StrokeStyle(lineWidth: (isNodeLit ? 2.4 : 1.5) * z, lineCap: .round)
                )
                drawArrowhead(
                    in: &ctx,
                    tip: endPt,
                    from: CGPoint(x: rightEdge + bulge * 0.65, y: cy + 18 * z),
                    color: loopCol,
                    size: 7.0 * z
                )

                if let badge = n.loopBadge, n.id != "opt_a_toggle_shield" {
                    let cnt = snap.callCounts[n.id] ?? 0
                    let labelStr = cnt > 0 ? "\(badge) · #\(cnt)輪" : badge
                    drawBadgePill(
                        in: &ctx,
                        canvasSize: canvasSize,
                        text: labelStr,
                        center: CGPoint(x: rightEdge + bulge * 0.85, y: cy),
                        anchorLeading: true,
                        fontSize: 9.8 * z,
                        textColor: isNodeLit ? .yellow : .yellow.opacity(0.88),
                        borderColor: loopCol.opacity(0.65),
                        z: z
                    )
                }
            }

            // 4. Paired `CALL ──►` (solid forward) & `◄── RETURN` (curved dashed with crisp pill outcome tag)
            for edge in V3FSMGraphCatalog.pairedEdges {
                guard let fromNode = nodeLookup[edge.caller],
                      let toNode = nodeLookup[edge.callee] else { continue }

                let p0 = CGPoint(x: fromNode.normX * w, y: fromNode.normY * h + (fromNode.boxH * z) * 0.5)
                let p1 = CGPoint(x: toNode.normX * w, y: toNode.normY * h - (toNode.boxH * z) * 0.5)
                let pairKey = "\(edge.caller)->\(edge.callee)"
                let isCallActive = snap.activeCallPairs.contains(pairKey)
                let isReturnLit = snap.returnHighlightOutcomes[edge.id] != nil
                let dimByFilter = onlyLitFilter && !isCallActive && !isReturnLit

                let dx = p1.x - p0.x
                let dy = max(20 * z, p1.y - p0.y)

                // Forward `CALL ──►` curve
                let callStart = CGPoint(x: p0.x - 10 * z, y: p0.y + 1 * z)
                let callEnd = CGPoint(x: p1.x - 10 * z, y: p1.y - 2 * z)
                let callCtrl1 = CGPoint(x: callStart.x + dx * 0.14 - 6 * z, y: callStart.y + dy * 0.45)
                let callCtrl2 = CGPoint(x: callEnd.x - dx * 0.14 - 6 * z, y: callEnd.y - dy * 0.45)

                var callPath = Path()
                callPath.move(to: callStart)
                callPath.addCurve(to: callEnd, control1: callCtrl1, control2: callCtrl2)

                let callColor: Color = isCallActive
                    ? .cyan
                    : (dimByFilter ? .white.opacity(0.08) : (edge.isOptionalAtomicLink ? .cyan.opacity(0.32) : .cyan.opacity(0.55)))

                if isCallActive {
                    ctx.stroke(callPath, with: .color(.cyan.opacity(0.34)), lineWidth: 6.0 * z)
                }
                ctx.stroke(
                    callPath,
                    with: .color(callColor),
                    style: StrokeStyle(
                        lineWidth: (isCallActive ? 2.8 : 1.55) * z,
                        lineCap: .round,
                        dash: edge.isOptionalAtomicLink && !isCallActive ? [4 * z, 3 * z] : []
                    )
                )
                drawArrowhead(
                    in: &ctx,
                    tip: callEnd,
                    from: callCtrl2,
                    color: callColor,
                    size: (isCallActive ? 8.2 : 6.4) * z
                )

                if isCallActive {
                    let callMidX = 0.125 * callStart.x + 0.375 * callCtrl1.x + 0.375 * callCtrl2.x + 0.125 * callEnd.x
                    let callMidY = 0.125 * callStart.y + 0.375 * callCtrl1.y + 0.375 * callCtrl2.y + 0.125 * callEnd.y
                    drawBadgePill(
                        in: &ctx,
                        canvasSize: canvasSize,
                        text: "CALL▸\(edge.callLabel)",
                        center: CGPoint(x: callMidX - 10 * z, y: callMidY - 7 * z),
                        anchorLeading: false,
                        fontSize: 9.2 * z,
                        textColor: .cyan,
                        borderColor: .cyan.opacity(0.85),
                        z: z
                    )
                }

                // Paired `◄── RETURN` dashed curve with dark-backed outcome pill
                if !edge.isOptionalAtomicLink || isReturnLit {
                    let retStart = CGPoint(x: p1.x + 11 * z, y: p1.y - 2 * z)
                    let retEnd = CGPoint(x: p0.x + 11 * z, y: p0.y + 2 * z)
                    let bow: CGFloat = (abs(dx) < 35 * z ? 26 : (dx >= 0 ? 18 : -18)) * z
                    let retCtrl1 = CGPoint(x: retStart.x - dx * 0.15 + bow, y: retStart.y - dy * 0.42)
                    let retCtrl2 = CGPoint(x: retEnd.x + dx * 0.15 + bow, y: retEnd.y + dy * 0.42)

                    var retPath = Path()
                    retPath.move(to: retStart)
                    retPath.addCurve(to: retEnd, control1: retCtrl1, control2: retCtrl2)

                    let retColor: Color = isReturnLit
                        ? .green
                        : (dimByFilter ? .white.opacity(0.06) : .green.opacity(0.48))

                    if isReturnLit {
                        ctx.stroke(retPath, with: .color(.green.opacity(0.32)), lineWidth: 5.5 * z)
                    }
                    ctx.stroke(
                        retPath,
                        with: .color(retColor),
                        style: StrokeStyle(
                            lineWidth: (isReturnLit ? 2.4 : 1.35) * z,
                            lineCap: .round,
                            dash: [5 * z, 3.5 * z]
                        )
                    )
                    drawArrowhead(
                        in: &ctx,
                        tip: retEnd,
                        from: retCtrl2,
                        color: retColor,
                        size: (isReturnLit ? 7.6 : 5.8) * z
                    )

                    if !dimByFilter {
                        let outcomeText = snap.returnHighlightOutcomes[edge.id] ?? edge.defaultReturnTag
                        let midX = 0.125 * retStart.x + 0.375 * retCtrl1.x + 0.375 * retCtrl2.x + 0.125 * retEnd.x
                        let midY = 0.125 * retStart.y + 0.375 * retCtrl1.y + 0.375 * retCtrl2.y + 0.125 * retEnd.y
                        drawBadgePill(
                            in: &ctx,
                            canvasSize: canvasSize,
                            text: "↩ \(outcomeText)",
                            center: CGPoint(x: midX + 6 * z, y: midY + 4 * z),
                            anchorLeading: false,
                            fontSize: (isReturnLit ? 10.0 : 9.2) * z,
                            textColor: isReturnLit ? .green : .green.opacity(0.90),
                            borderColor: isReturnLit ? .green : .green.opacity(0.38),
                            z: z
                        )
                    }
                }
            }

            // 5. GF K3 (Slot 1) ╍╍► `k3_hotwire` (Tier 3) Dashed Feedback Edge
            if let k3Node = nodeLookup["gf_k3"],
               let hwNode = nodeLookup["k3_hotwire"] {
                let start = CGPoint(x: k3Node.normX * w, y: k3Node.normY * h - (k3Node.boxH * z) * 0.5 - 2 * z)
                let end = CGPoint(x: hwNode.normX * w, y: hwNode.normY * h + (hwNode.boxH * z) * 0.5 + 2 * z)
                let isK3Lit = snap.k3FlagActive || snap.activeNodeSet.contains("k3_hotwire")
                let fbCol: Color = isK3Lit ? .orange : .orange.opacity(0.68)

                var fbPath = Path()
                fbPath.move(to: start)
                fbPath.addCurve(
                    to: end,
                    control1: CGPoint(x: start.x + 18 * z, y: start.y - 20 * z),
                    control2: CGPoint(x: end.x + 18 * z, y: end.y + 20 * z)
                )
                if isK3Lit {
                    ctx.stroke(fbPath, with: .color(.orange.opacity(0.34)), lineWidth: 5.5 * z)
                }
                ctx.stroke(
                    fbPath,
                    with: .color(fbCol),
                    style: StrokeStyle(lineWidth: (isK3Lit ? 2.5 : 1.6) * z, lineCap: .round, dash: [5 * z, 3 * z])
                )
                drawArrowhead(
                    in: &ctx,
                    tip: end,
                    from: CGPoint(x: end.x + 14 * z, y: end.y + 18 * z),
                    color: fbCol,
                    size: 7.2 * z
                )
                drawBadgePill(
                    in: &ctx,
                    canvasSize: canvasSize,
                    text: "⚡ k3NeedsHotwire",
                    center: CGPoint(x: start.x + 14 * z, y: (start.y + end.y) * 0.5 + 3 * z),
                    anchorLeading: true,
                    fontSize: 9.0 * z,
                    textColor: fbCol,
                    borderColor: fbCol.opacity(0.65),
                    z: z
                )
            }
        }
    }

    private func drawBadgePill(
        in ctx: inout GraphicsContext,
        canvasSize: CGSize,
        text: String,
        center: CGPoint,
        anchorLeading: Bool,
        fontSize: CGFloat,
        textColor: Color,
        borderColor: Color,
        z: CGFloat
    ) {
        let resolved = ctx.resolve(
            Text(text)
                .font(.system(size: fontSize, weight: .bold, design: .monospaced))
                .foregroundColor(textColor)
        )
        let sz = resolved.measure(in: canvasSize)
        let padX: CGFloat = 5.0 * z
        let padY: CGFloat = 2.0 * z
        let rectW = sz.width + padX * 2
        let rectH = sz.height + padY * 2
        let originX = anchorLeading ? center.x : (center.x - rectW * 0.5)
        let rect = CGRect(x: originX, y: center.y - rectH * 0.5, width: rectW, height: rectH)
        let pill = Path(roundedRect: rect, cornerRadius: 4.0 * z)
        ctx.fill(pill, with: .color(Color(red: 0.024, green: 0.034, blue: 0.056).opacity(0.92)))
        ctx.stroke(pill, with: .color(borderColor), lineWidth: 0.9 * z)
        ctx.draw(resolved, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
    }

    private func drawArrowhead(
        in ctx: inout GraphicsContext,
        tip: CGPoint,
        from ref: CGPoint,
        color: Color,
        size: CGFloat
    ) {
        let angle = atan2(tip.y - ref.y, tip.x - ref.x)
        let spread: CGFloat = 0.48
        let pLeft = CGPoint(
            x: tip.x - size * cos(angle - spread),
            y: tip.y - size * sin(angle - spread)
        )
        let pRight = CGPoint(
            x: tip.x - size * cos(angle + spread),
            y: tip.y - size * sin(angle + spread)
        )
        var head = Path()
        head.move(to: tip)
        head.addLine(to: pLeft)
        head.addLine(to: pRight)
        head.closeSubpath()
        ctx.fill(head, with: .color(color))
    }

    private func graphNodeButton(node: V3GraphNodeSpec, snap: V3GraphRuntimeSnapshot, z: CGFloat) -> some View {
        let isSelected = (selectedNodeId == node.id)
        let callCnt = snap.callCounts[node.id] ?? 0

        let (isLit, accentCol, subText, titleSize): (Bool, Color, String, CGFloat) = {
            switch node.kind {
            case .sf(let tier):
                let inStack = snap.activeNodeSet.contains(node.id)
                let isLeaf = (snap.activeStackCanonical.last == node.id) && snap.active
                let baseCol: Color = isLeaf ? .mint : (inStack ? .cyan : (tier <= 1 ? .blue : .teal))
                let tSize: CGFloat = (tier <= 1) ? 12.8 : (tier == 2 ? 12.0 : 11.5)
                let badge: String
                if isLeaf && !snap.lastTag.isEmpty {
                    let cleanTag = snap.lastTag.replacingOccurrences(of: "pos:", with: "")
                    badge = callCnt > 0 ? "▶ \(cleanTag) · #\(callCnt)" : "▶ \(cleanTag)"
                } else if callCnt > 0 {
                    badge = "\(node.titleZh) · #\(callCnt)"
                } else {
                    badge = node.titleZh
                }
                return (inStack, baseCol, badge, tSize)

            case .gf(let ruleId):
                let isAlert = snap.triggeredGuards.contains(node.id) && ruleId != "K6"
                if ruleId == "K6" {
                    let stg = snap.activeMaskStage.isEmpty ? "9-stage" : snap.activeMaskStage
                    let blk = snap.k6BlockedCount > 0 ? " · 攔\(snap.k6BlockedCount)" : ""
                    return (true, .purple, "階段: \(stg)\(blk)", 11.5)
                }
                let col: Color = isAlert ? .red : .purple.opacity(0.90)
                let st = isAlert ? "⚡ 觸發警報!" : (ruleId == "K3" ? "油門零速 8s 監控" : "30s 安全上限監控")
                return (isAlert, col, st, 11.5)
            }
        }()

        let dimmed = onlyLitFilter && !isLit && !isSelected

        return Button {
            withAnimation(.easeInOut(duration: 0.14)) {
                selectedNodeId = node.id
            }
        } label: {
            VStack(spacing: 3 * z) {
                HStack(spacing: 4 * z) {
                    Circle()
                        .fill(isLit ? accentCol : Color.white.opacity(0.32))
                        .frame(width: 7.5 * z, height: 7.5 * z)
                        .shadow(color: isLit ? accentCol : .clear, radius: 4 * z)

                    Text(node.shortTitle)
                        .font(.system(size: titleSize * z, weight: isLit ? .heavy : .bold, design: .monospaced))
                        .foregroundColor(isLit ? .white : .white.opacity(0.92))
                        .lineLimit(1)
                        .minimumScaleFactor(0.78)

                    if node.isLooping {
                        Text("↺")
                            .font(.system(size: 12.0 * z, weight: .black))
                            .foregroundColor(.yellow)
                    }

                    if callCnt > 0 {
                        Text("#\(callCnt)")
                            .font(.system(size: 9.5 * z, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4 * z)
                            .padding(.vertical, 1 * z)
                            .background(accentCol.opacity(0.28))
                            .foregroundColor(.white)
                            .cornerRadius(3.5 * z)
                    }
                }

                Text(subText)
                    .font(.system(size: 9.8 * z, weight: isLit ? .bold : .medium, design: .monospaced))
                    .foregroundColor(isLit ? accentCol : .white.opacity(0.72))
                    .lineLimit(1)
                    .minimumScaleFactor(0.78)
            }
            .padding(.horizontal, 7 * z)
            .frame(width: node.boxW * z, height: node.boxH * z)
            .background(
                RoundedRectangle(cornerRadius: 8 * z)
                    .fill(isLit ? accentCol.opacity(0.24) : V3SyncedPalette.cardSurface.opacity(0.96))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8 * z)
                    .stroke(
                        isSelected
                            ? Color.yellow
                            : (isLit ? accentCol : Color.white.opacity(0.18)),
                        lineWidth: (isSelected ? 2.2 : (isLit ? 1.7 : 0.9)) * z
                    )
            )
            .shadow(color: isLit ? accentCol.opacity(0.50) : .black.opacity(0.35), radius: 6 * z)
            .opacity(dimmed ? 0.30 : 1.0)
        }
        .buttonStyle(.plain)
        .help("\(node.titleZh) (\(node.id)) — 點擊查看詳情與即時覆寫滑桿")
    }
}

// MARK: - 6B. Shared Node Inspector & Live Override Controls Panel

fileprivate struct V3CallGraphNodeInspectorPanel: View {
    @ObservedObject var model: NativePS5StudioModel
    let node: V3GraphNodeSpec
    let snap: V3GraphRuntimeSnapshot
    let overrides: [String: Any]
    var allowClose: Bool = true
    var onClose: (() -> Void)? = nil

    @State private var drivingTakeoverSlider: Double = 0.80
    @State private var corridorCruiseR2Slider: Double = 0.65
    @State private var secondaryParamSlider: Double = 0.66
    @State private var sliderSavedNote: String = ""

    var body: some View {
        let callCnt = snap.callCounts[node.id] ?? 0
        let inStack = snap.activeNodeSet.contains(node.id)
        let thresholds = V3FSMGraphCatalog.currentDrivingThresholds(overrides: overrides)
        let nodeParams = (overrides["nodeParams"] as? [String: Any])?[node.id] as? [String: Any]

        let stageSpecs: [V3K6StageMaskSpec] = node.stages.map {
            V3FSMGraphCatalog.stageMaskSpec(for: $0, overrides: overrides)
        }
        let allowedAxes = Array(Set(stageSpecs.flatMap(\.allowAxes))).sorted()
        let allowedButtons = Array(Set(stageSpecs.flatMap(\.allowButtons))).sorted()

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(node.titleZh)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                Text(node.id)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.20))
                    .foregroundColor(.cyan)
                    .cornerRadius(4)

                Spacer(minLength: 2)

                Text("呼叫 #\(callCnt)")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(inStack ? .mint : .secondary)

                if allowClose, let onClose {
                    Button(action: onClose) {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundColor(.secondary)
                    }
                    .buttonStyle(.plain)
                }
            }

            Text(node.subtitle)
                .font(.system(size: 10))
                .foregroundColor(.white.opacity(0.84))
                .fixedSize(horizontal: false, vertical: true)

            // Allowed Axes & Buttons Pills (from GF K6 Stage Mask)
            HStack(spacing: 5) {
                Text("🛡️ K6 白名單:")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.purple)

                if allowedAxes.isEmpty && allowedButtons.isEmpty {
                    Text("急停保護 (全軸歸零)")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.orange)
                } else {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(allowedAxes, id: \.self) { ax in
                                Text("軸:\(ax.uppercased())")
                                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5.5)
                                    .padding(.vertical, 2)
                                    .background(Color.cyan.opacity(0.22))
                                    .foregroundColor(.cyan)
                                    .cornerRadius(4)
                            }
                            ForEach(allowedButtons, id: \.self) { btn in
                                Text("鍵:\(V3FSMGraphCatalog.shortInputSymbol(btn))")
                                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5.5)
                                    .padding(.vertical, 2)
                                    .background(Color.mint.opacity(0.22))
                                    .foregroundColor(.mint)
                                    .cornerRadius(4)
                            }
                        }
                    }
                }
                Spacer(minLength: 0)
            }

            // Live Threshold Sliders + Quick Presets
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("🎚️ 走廊駕駛接管門檻 (takeoverActConf)")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    Text(
                        drivingTakeoverSlider >= 1.00
                            ? "101% (100% SF 接管)"
                            : (drivingTakeoverSlider <= 0.01 ? "0% (純神經網路)" : String(format: "%.0f%%", drivingTakeoverSlider * 100.0))
                    )
                    .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.mint)
                }

                Slider(
                    value: $drivingTakeoverSlider,
                    in: 0.0...1.01,
                    step: 0.01
                ) { editing in
                    if !editing {
                        let ood = drivingTakeoverSlider >= 1.00
                            ? 1.01
                            : (drivingTakeoverSlider <= 0.01 ? 0.0 : max(0.0, drivingTakeoverSlider - 0.02))
                        if V3FSMGraphCatalog.applyDrivingTakeover(
                            model: model,
                            takeoverActConf: drivingTakeoverSlider,
                            takeoverOodConf: ood
                        ) {
                            sliderSavedNote = "✓ 已熱注入 JSContext"
                        }
                    }
                }
                .controlSize(.small)

                HStack(spacing: 5) {
                    Button("🚀 100% SF") {
                        drivingTakeoverSlider = 1.01
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 1.01, takeoverOodConf: 1.01) {
                            sliderSavedNote = "✓ 100% SF 接管"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.mint)
                    .controlSize(.mini)

                    Button("⚖️ 80% 混合") {
                        drivingTakeoverSlider = 0.80
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 0.80, takeoverOodConf: 0.78) {
                            sliderSavedNote = "✓ 80% 低信心接管"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                    .controlSize(.mini)

                    Button("🧠 純神經") {
                        drivingTakeoverSlider = 0.0
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 0.0, takeoverOodConf: 0.0) {
                            sliderSavedNote = "✓ 純神經網路"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.purple)
                    .controlSize(.mini)
                }

                if node.id == "opt_a_toggle_shield" {
                    HStack(spacing: 6) {
                        Text("巡航油門 R2")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.secondary)
                        Slider(value: $corridorCruiseR2Slider, in: 0.25...1.00, step: 0.05) { editing in
                            if !editing {
                                _ = V3FSMGraphCatalog.applyNodeParam(
                                    model: model,
                                    nodeId: "opt_a_toggle_shield",
                                    key: "corridorCruiseR2",
                                    value: corridorCruiseR2Slider
                                )
                                sliderSavedNote = "✓ 已更新巡航 R2"
                            }
                        }
                        .controlSize(.mini)
                        Text(String(format: "%.2f", corridorCruiseR2Slider))
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.green)
                            .frame(width: 34, alignment: .trailing)
                    }
                } else if node.id == "qte_lockpick" || node.id == "switch_seat" {
                    let paramKey = (node.id == "qte_lockpick") ? "weakScore" : "matchScore"
                    let paramTitle = (node.id == "qte_lockpick") ? "R環匹配門檻 weakScore" : "換座匹配門檻 matchScore"
                    HStack(spacing: 6) {
                        Text(paramTitle)
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.secondary)
                        Slider(value: $secondaryParamSlider, in: 0.35...0.92, step: 0.01) { editing in
                            if !editing {
                                _ = V3FSMGraphCatalog.applyNodeParam(
                                    model: model,
                                    nodeId: node.id,
                                    key: paramKey,
                                    value: secondaryParamSlider
                                )
                                sliderSavedNote = "✓ 已更新 \(paramKey)"
                            }
                        }
                        .controlSize(.mini)
                        Text(String(format: "%.2f", secondaryParamSlider))
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.yellow)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }
            .padding(7)
            .background(V3SyncedPalette.deepWell)
            .cornerRadius(6)

            HStack(spacing: 6) {
                Text(node.file)
                    .font(.system(size: 8.8, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                if !sliderSavedNote.isEmpty {
                    Text(sliderSavedNote)
                        .font(.system(size: 9.0, weight: .bold))
                        .foregroundColor(.green)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                Button {
                    V3FSMGraphCatalog.openBrowserGraphEditor()
                } label: {
                    Text("🌐 瀏覽器開啟完整節點編輯器")
                        .font(.system(size: 10, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
            }
        }
        .padding(9)
        .background(V3SyncedPalette.well)
        .cornerRadius(8)
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.yellow.opacity(0.45), lineWidth: 1.0)
        )
        .onAppear {
            syncSliders(nodeId: node.id, thresholds: thresholds, nodeParams: nodeParams)
        }
        .onChange(of: node.id) { _, newId in
            syncSliders(nodeId: newId, thresholds: thresholds, nodeParams: nodeParams)
        }
    }

    private func syncSliders(
        nodeId: String,
        thresholds: (actConf: Double, oodConf: Double, cruiseR2: Double),
        nodeParams: [String: Any]?
    ) {
        drivingTakeoverSlider = thresholds.actConf
        corridorCruiseR2Slider = thresholds.cruiseR2
        if nodeId == "qte_lockpick" {
            secondaryParamSlider = V3FSMGraphCatalog.extractDouble(nodeParams?["weakScore"], fallback: 0.66)
        } else if nodeId == "switch_seat" {
            secondaryParamSlider = V3FSMGraphCatalog.extractDouble(nodeParams?["matchScore"], fallback: 0.62)
        }
        sliderSavedNote = ""
    }
}

// MARK: - 6C. Tab 1 Spacious Zoomable SF/GF Live Call Graph Card (`>= 580pt` tall + Zoom `100% / 135% / 170%`)

struct V3MinimalFSMCallGraphCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    let onlyLitFilter: Bool
    var onOpenFullScreenDebug: (() -> Void)? = nil

    @State private var selectedNodeId: String? = "opt_a_toggle_shield"
    @State private var zoomPreset: V3CallGraphZoomPreset = .z100

    private let baseCanvasWidth: CGFloat = 840
    private let baseCanvasHeight: CGFloat = 580

    var body: some View {
        let snap = V3GraphRuntimeSnapshot.capture(model: model, out: out)
        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let z = zoomPreset.factor

        V3SyncedCard(accent: snap.emergencyStop ? .red : .cyan) {
            VStack(alignment: .leading, spacing: 8) {
                // Header + Zoom Controls + 1-Click Full-Screen Debug Workbench Button
                HStack(spacing: 6) {
                    Text("🕸️ SF / GF 即時呼叫圖 (LOOP · CALL · RETURN)")
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundColor(.cyan)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    // Smooth Zoom Pills (100% / 135% / 170%)
                    HStack(spacing: 2) {
                        ForEach(V3CallGraphZoomPreset.allCases) { preset in
                            Button {
                                withAnimation(.easeInOut(duration: 0.15)) {
                                    zoomPreset = preset
                                }
                            } label: {
                                Text(preset.rawValue)
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2.5)
                                    .background(zoomPreset == preset ? Color.cyan.opacity(0.30) : Color.white.opacity(0.06))
                                    .foregroundColor(zoomPreset == preset ? .cyan : .secondary)
                                    .cornerRadius(4)
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    if let onOpenFullScreenDebug {
                        Button(action: onOpenFullScreenDebug) {
                            HStack(spacing: 3) {
                                Image(systemName: "arrow.up.left.and.arrow.down.right")
                                    .font(.system(size: 9.5, weight: .bold))
                                Text("全畫面除錯")
                                    .font(.system(size: 10, weight: .bold))
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.small)
                        .help("展開 1180×800+ 全畫面 Call Graph + 即時轉移時間軸 + K6 攔截檢查器")
                    }

                    Button {
                        V3FSMGraphCatalog.openBrowserGraphEditor()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "globe")
                                .font(.system(size: 9.5))
                            Text("網頁編輯器")
                                .font(.system(size: 9.5, weight: .bold))
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.mint)
                    .controlSize(.small)
                }

                // Legend + Live Status Row
                HStack(spacing: 10) {
                    legendChip(symbol: "━━►", label: "CALL 呼叫", color: .cyan)
                    legendChip(symbol: "◄┈┈", label: "RETURN 回傳", color: .green)
                    legendChip(symbol: "↺", label: "LOOP 迴圈", color: .yellow)
                    legendChip(symbol: "╍╍►", label: "K3 點火回饋", color: .orange)
                    Spacer(minLength: 4)
                    Text(
                        snap.emergencyStop
                            ? "🔴 \(snap.stopReason)"
                            : (snap.active ? "🟢 深度 \(max(1, snap.activeStackCanonical.count)) · #\(snap.stepCount) (\(String(format: "%.2fms", snap.lastStepMs)))" : "⚪ 待命")
                    )
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(snap.emergencyStop ? .red : (snap.active ? .mint : .secondary))
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(V3SyncedPalette.well)
                .cornerRadius(6)

                // Spacious Scrollable Retina Vector Call Graph Canvas (>= 580pt tall)
                GeometryReader { outerGeo in
                    let effBaseW = max(baseCanvasWidth, outerGeo.size.width - 4)
                    ScrollView([.horizontal, .vertical], showsIndicators: true) {
                        V3CallGraphVectorStageView(
                            snap: snap,
                            zoomFactor: z,
                            baseWidth: effBaseW,
                            baseHeight: baseCanvasHeight,
                            onlyLitFilter: onlyLitFilter,
                            selectedNodeId: $selectedNodeId
                        )
                    }
                }
                .frame(height: min(760, max(580, (baseCanvasHeight * z).rounded())))
                .background(V3SyncedPalette.deepWell)
                .cornerRadius(8)
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.cyan.opacity(0.28), lineWidth: 1.0)
                )

                // Live `recentTransitions` & `callCounts` Debug Log Strip
                debugTransitionsAndCountsStrip(snap: snap)

                // Click-to-Expand Inline Node Detail & Live Override Tuner Card
                if let selId = selectedNodeId,
                   let selNode = V3FSMGraphCatalog.nodes.first(where: { $0.id == selId }) {
                    V3CallGraphNodeInspectorPanel(
                        model: model,
                        node: selNode,
                        snap: snap,
                        overrides: overrides,
                        allowClose: true,
                        onClose: { selectedNodeId = nil }
                    )
                }
            }
        }
    }

    private func legendChip(symbol: String, label: String, color: Color) -> some View {
        HStack(spacing: 3.5) {
            Text(symbol)
                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                .foregroundColor(color)
            Text(label)
                .font(.system(size: 9.5, weight: .semibold))
                .foregroundColor(.white.opacity(0.86))
        }
    }

    private func debugTransitionsAndCountsStrip(snap: V3GraphRuntimeSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("📡 即時 CALL / RETURN / LOOP 除錯軌跡")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.mint)

                let topCounts = snap.callCounts
                    .filter { $0.value > 0 }
                    .sorted { $0.value > $1.value }
                    .prefix(4)
                ForEach(Array(topCounts), id: \.key) { item in
                    Text("\(item.key)#\(item.value)")
                        .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.yellow.opacity(0.16))
                        .foregroundColor(.yellow)
                        .cornerRadius(3.5)
                }

                Spacer(minLength: 4)

                Text("K6:\(snap.activeMaskStage) · 攔截 \(snap.k6BlockedCount)")
                    .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                    .foregroundColor(snap.k6BlockedCount > 0 ? .orange : .purple)
            }

            if !snap.recentTransitions.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 5) {
                        ForEach(Array(snap.recentTransitions.suffix(8).reversed())) { ev in
                            let isRet = ev.type.contains("ret")
                            let isLoop = ev.type.contains("loop")
                            let col: Color = isRet ? .green : (isLoop ? .yellow : .cyan)
                            let text: String = {
                                if isLoop {
                                    return "[\(ev.step)] ↺ \(ev.to.isEmpty ? ev.from : ev.to) (\(ev.reason))"
                                } else if isRet {
                                    return "[\(ev.step)] ◄── RETURN \(ev.from) → \(ev.to) : \(ev.reason.isEmpty ? "ok" : ev.reason)"
                                } else {
                                    return "[\(ev.step)] CALL \(ev.from) ──► \(ev.to)"
                                }
                            }()
                            Text(text)
                                .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(col.opacity(0.18))
                                .foregroundColor(col)
                                .cornerRadius(4)
                        }
                    }
                }
            } else {
                let chain = snap.activeStackCanonical.isEmpty
                    ? "\(snap.entrySkill.isEmpty ? "main_loop" : snap.entrySkill) (待命)"
                    : snap.activeStackCanonical.joined(separator: " ➔ ")
                Text("呼叫鏈: \(chain) · Tag: \(snap.lastTag.isEmpty ? "neural_passthrough" : snap.lastTag)")
                    .font(.system(size: 9.2, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }
}

// MARK: - 7. Full-Window `1180×800+` Live Call Graph Debug Workbench Overlay

struct V3FullWindowCallGraphDebugView: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    @Binding var isPresented: Bool

    @State private var selectedNodeId: String? = "opt_a_toggle_shield"
    @State private var zoomPreset: V3CallGraphZoomPreset = .z100
    @State private var onlyLitFilter: Bool = false

    var body: some View {
        let snap = V3GraphRuntimeSnapshot.capture(model: model, out: out)
        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let z = zoomPreset.factor
        let maskSpec = V3FSMGraphCatalog.stageMaskSpec(for: snap.activeMaskStage, overrides: overrides)

        VStack(spacing: 0) {
            // Top Full-Window Debug Toolbar
            HStack(spacing: 10) {
                HStack(spacing: 6) {
                    Text("🕸️ Minimal FSM 全畫面呼叫圖除錯工作台")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundColor(.white)
                    Text(snap.active ? "🟢 LIVE 60Hz · Step #\(snap.stepCount)" : (snap.emergencyStop ? "🔴 急停 \(snap.stopReason)" : "⚪ 待命"))
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background((snap.emergencyStop ? Color.red : (snap.active ? Color.green : Color.gray)).opacity(0.24))
                        .foregroundColor(snap.emergencyStop ? .red : (snap.active ? .mint : .secondary))
                        .cornerRadius(5)
                }

                // Live Active Call Stack Breadcrumb in Toolbar
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        let stack = snap.activeStackCanonical.isEmpty ? [snap.entrySkill.isEmpty ? "main_loop" : snap.entrySkill] : snap.activeStackCanonical
                        ForEach(Array(stack.enumerated()), id: \.offset) { idx, sk in
                            Text(V3FSMGraphCatalog.loopingSkills.contains(sk) ? "\(sk) ↺" : sk)
                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2.5)
                                .background(idx == stack.count - 1 ? Color.mint.opacity(0.26) : Color.cyan.opacity(0.16))
                                .foregroundColor(.white)
                                .cornerRadius(4)
                            if idx < stack.count - 1 {
                                Text("➔")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundColor(.cyan)
                            }
                        }
                    }
                }

                Spacer(minLength: 8)

                // Zoom Controls (100% / 135% / 170%)
                HStack(spacing: 3) {
                    Text("縮放")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(.secondary)
                    ForEach(V3CallGraphZoomPreset.allCases) { preset in
                        Button {
                            withAnimation(.easeInOut(duration: 0.15)) {
                                zoomPreset = preset
                            }
                        } label: {
                            Text(preset.rawValue)
                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(zoomPreset == preset ? Color.cyan.opacity(0.32) : Color.white.opacity(0.08))
                                .foregroundColor(zoomPreset == preset ? .cyan : .white.opacity(0.8))
                                .cornerRadius(4.5)
                        }
                        .buttonStyle(.plain)
                    }
                }

                Button {
                    onlyLitFilter.toggle()
                } label: {
                    Text(onlyLitFilter ? "✨ 僅亮燈:ON" : "✨ 僅看亮燈")
                        .font(.system(size: 10.5, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(onlyLitFilter ? .yellow : .gray)
                .controlSize(.small)

                Button {
                    V3FSMGraphCatalog.openBrowserGraphEditor()
                } label: {
                    Text("🌐 網頁節點編輯器")
                        .font(.system(size: 10.5, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .controlSize(.small)

                Button {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        isPresented = false
                    }
                } label: {
                    Label("返回雙欄畫面", systemImage: "xmark.circle.fill")
                        .font(.system(size: 11, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(Color(red: 0.056, green: 0.076, blue: 0.122))

            Divider().background(Color.white.opacity(0.14))

            // Side-by-Side: Giant Call Graph Stage (Left) + Live Debug Inspector Column (Right 380pt)
            HStack(spacing: 0) {
                GeometryReader { stageGeo in
                    let baseW = max(860, stageGeo.size.width - 20)
                    let baseH = max(640, stageGeo.size.height - 20)
                    ScrollView([.horizontal, .vertical], showsIndicators: true) {
                        V3CallGraphVectorStageView(
                            snap: snap,
                            zoomFactor: z,
                            baseWidth: baseW,
                            baseHeight: baseH,
                            onlyLitFilter: onlyLitFilter,
                            selectedNodeId: $selectedNodeId
                        )
                        .padding(10)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(V3SyncedPalette.deepWell)

                Divider().background(Color.white.opacity(0.14))

                // Right Debug Inspector Column (380pt)
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 10) {
                        // 1. Live xPU Strip
                        V3LiveXPUStripView(model: model, out: out)

                        // 2. Selected Node Inline Override & Threshold Tuner
                        if let selId = selectedNodeId,
                           let selNode = V3FSMGraphCatalog.nodes.first(where: { $0.id == selId }) {
                            V3CallGraphNodeInspectorPanel(
                                model: model,
                                node: selNode,
                                snap: snap,
                                overrides: overrides,
                                allowClose: false
                            )
                        }

                        // 3. GF K6 Hard Action Mask & Blocked-Input Inspector
                        V3SyncedCard(accent: snap.k6BlockedCount > 0 ? .orange : .purple) {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text("🛡️ GF K6 動作遮罩攔截檢查器")
                                        .font(.system(size: 11.5, weight: .bold))
                                        .foregroundColor(.purple)
                                    Spacer()
                                    Text("階段: \(maskSpec.stage)")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                }

                                HStack(spacing: 6) {
                                    Text("累計攔截 \(snap.k6BlockedCount) 次 (\(snap.k6BlockedTicks) ticks)")
                                        .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                                        .foregroundColor(snap.k6BlockedCount > 0 ? .orange : .mint)
                                    Spacer()
                                    Text("Tag: \(snap.lastTag.isEmpty ? "none" : snap.lastTag)")
                                        .font(.system(size: 9.2, design: .monospaced))
                                        .foregroundColor(.cyan)
                                        .lineLimit(1)
                                }

                                if !snap.lastMaskedInputs.isEmpty {
                                    HStack(spacing: 4) {
                                        Text("本幀剝除:")
                                            .font(.system(size: 9.2, weight: .bold))
                                            .foregroundColor(.red)
                                        ForEach(snap.lastMaskedInputs, id: \.self) { item in
                                            Text(item)
                                                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                                                .padding(.horizontal, 5)
                                                .padding(.vertical, 1.5)
                                                .background(Color.red.opacity(0.24))
                                                .foregroundColor(.red)
                                                .cornerRadius(3.5)
                                        }
                                    }
                                }
                            }
                        }

                        // 4. Live `recentTransitions` Timeline & `callCounts` Leaderboard
                        V3SyncedCard(accent: .mint) {
                            VStack(alignment: .leading, spacing: 7) {
                                HStack {
                                    Text("📡 recentTransitions 即時時間軸")
                                        .font(.system(size: 11.5, weight: .bold))
                                        .foregroundColor(.mint)
                                    Spacer()
                                    Text("最近 \(snap.recentTransitions.count) 筆")
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }

                                if !snap.callCounts.isEmpty {
                                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 4) {
                                        ForEach(snap.callCounts.sorted(by: { $0.value > $1.value }), id: \.key) { k, v in
                                            HStack {
                                                Text(k)
                                                    .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                                                    .foregroundColor(.white.opacity(0.88))
                                                    .lineLimit(1)
                                                Spacer(minLength: 2)
                                                Text("#\(v)")
                                                    .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                                    .foregroundColor(.yellow)
                                            }
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 3.5)
                                            .background(V3SyncedPalette.deepWell)
                                            .cornerRadius(4.5)
                                        }
                                    }
                                }

                                Divider().background(Color.white.opacity(0.08))

                                if snap.recentTransitions.isEmpty {
                                    Text("尚無跨 SF 呼叫/回傳事件（啟動 AI 後即時記錄 CALL / RETURN / LOOP）")
                                        .font(.system(size: 9.5))
                                        .foregroundColor(.secondary)
                                } else {
                                    VStack(alignment: .leading, spacing: 4) {
                                        ForEach(Array(snap.recentTransitions.reversed())) { ev in
                                            let isRet = ev.type.contains("ret")
                                            let isLoop = ev.type.contains("loop")
                                            let col: Color = isRet ? .green : (isLoop ? .yellow : .cyan)
                                            HStack(spacing: 5) {
                                                Text("#\(ev.step)")
                                                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                                    .foregroundColor(.secondary)
                                                    .frame(width: 42, alignment: .leading)
                                                Text(isLoop ? "↺ LOOP" : (isRet ? "◄── RET" : "CALL ──►"))
                                                    .font(.system(size: 8.8, weight: .black, design: .monospaced))
                                                    .foregroundColor(col)
                                                    .frame(width: 58, alignment: .leading)
                                                Text(
                                                    isLoop
                                                        ? "\(ev.to.isEmpty ? ev.from : ev.to) · \(ev.reason)"
                                                        : "\(ev.from) → \(ev.to)\(ev.reason.isEmpty ? "" : " (\(ev.reason))")"
                                                )
                                                .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                                                .foregroundColor(.white.opacity(0.92))
                                                .lineLimit(1)
                                                Spacer(minLength: 0)
                                            }
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 4)
                                            .background(col.opacity(0.10))
                                            .cornerRadius(4.5)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .padding(10)
                }
                .frame(width: 384)
                .background(Color(red: 0.048, green: 0.064, blue: 0.102))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(red: 0.035, green: 0.048, blue: 0.078))
    }
}
