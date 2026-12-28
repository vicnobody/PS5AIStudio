import AppKit
import CoreGraphics
import QuartzCore
import SwiftUI

/// Dedicated V3 Local ML World-Model Cockpit Dashboard (`🧠 2. 本地 ML 世界模型 (V3)`).
/// Clean, scrollable, zero clutter from legacy Depth/YOLO/BEV/Jev UI, displaying all V3 EgoMemory+RoPE signals:
/// Hardware/ANE bar, CPU Depth + 8-class SemSeg previews + Traj5 FSD mini-canvas,
/// S2 Intent Chain, S1 13-GameState & QTE-4 matrix, S0 dual-stick/trigger/10-button + 3-layer confidence + Hybrid FSM,
/// and one-click RL/BC rollout video + JSONL recorder.
public struct WorldModelV3DashboardView: View {
    @ObservedObject public var model: NativePS5StudioModel
    private var externalTabBinding: Binding<Int>?
    private var externalWideBinding: Binding<Bool>?
    private var externalFullScreenGraphBinding: Binding<Bool>?

    @State private var internalSelectedTab: Int = 0 // 0 = 📊 模型輸出, 1 = 🌳 決策與意圖
    @State private var internalWideCallGraph: Bool = false
    @State private var internalFullScreenGraph: Bool = false
    @State private var customGoalDraft: String = ""
    @State private var showAdvTools: Bool = false
    @State private var showOnlyLitLamps: Bool = false
    @State private var showVLMDiagnostics: Bool = false

    public init(
        model: NativePS5StudioModel,
        selectedTabBinding: Binding<Int>? = nil,
        isWideCallGraphPanel: Binding<Bool>? = nil,
        isFullWindowCallGraphOpen: Binding<Bool>? = nil
    ) {
        self.model = model
        self.externalTabBinding = selectedTabBinding
        self.externalWideBinding = isWideCallGraphPanel
        self.externalFullScreenGraphBinding = isFullWindowCallGraphOpen
    }

    private var activeTabBinding: Binding<Int> {
        externalTabBinding ?? $internalSelectedTab
    }

    private var activeWideBinding: Binding<Bool> {
        externalWideBinding ?? $internalWideCallGraph
    }

    private var activeFullScreenGraphBinding: Binding<Bool> {
        externalFullScreenGraphBinding ?? $internalFullScreenGraph
    }

    public var body: some View {
        let out = model.v3Output
        let plan = out.valid ? out.s2 : model.worldModelV3.planner.snapshot()
        let isTakeover = model.isHumanTakingOver || out.humanTakeover
        let stageAudit = model.worldModelV3.planner.stageAuditSnapshot()
        let modelVer = !out.modelVersion.isEmpty ? out.modelVersion : model.worldModelV3.modelVersionTag
        let curTab = activeTabBinding.wrappedValue

        VStack(spacing: 0) {
            // 2-Tab Cockpit Switcher + 1-Click Wide / Full-Screen Call Graph Debug Controls
            HStack(spacing: 6) {
                ZeroLeakSegmentedPicker(
                    selection: activeTabBinding,
                    options: [
                        .init(value: 0, label: "📊 模型輸出"),
                        .init(value: 1, label: "🌳 決策與意圖")
                    ],
                    accent: .cyan,
                    fontSize: 10.5,
                    verticalPadding: 3.5
                )

                if curTab == 1 {
                    Button {
                        withAnimation(.easeInOut(duration: 0.16)) {
                            activeWideBinding.wrappedValue.toggle()
                        }
                    } label: {
                        Text(activeWideBinding.wrappedValue ? "⇄ 寬版:ON" : "⇄ 寬版")
                            .font(.system(size: 10, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .tint(activeWideBinding.wrappedValue ? .cyan : .gray)
                    .controlSize(.small)
                    .help("切換右側決策與呼叫圖寬欄預設寬度（亦可直接拖曳分隔線或縮放視窗，呼叫圖將自動重新排版）")
                }

                Button {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        activeFullScreenGraphBinding.wrappedValue = true
                    }
                } label: {
                    Text("🔍 全畫面呼叫圖")
                        .font(.system(size: 10, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
                .help("開啟大尺寸全畫面 SF/GF Call Graph 即時除錯工作台")
            }
            .padding(.horizontal, 10)
            .padding(.top, 8)
            .padding(.bottom, 5)
            .background(Color(red: 0.052, green: 0.070, blue: 0.112))

            // Always-Visible Compact ⚡ xPU Live Strip (Default ON at startup — no hidden toggle needed)
            V3LiveXPUStripView(model: model, out: out)
                .padding(.horizontal, 10)
                .padding(.bottom, 6)
                .background(Color(red: 0.052, green: 0.070, blue: 0.112))

            Divider().background(Color.white.opacity(0.10))

            ScrollView(.vertical, showsIndicators: true) {
                VStack(alignment: .leading, spacing: 10) {
                    let liveFinalR2 = max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
                    let liveFinalL2 = max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
                    if curTab == 0 {
                        // TAB 1: 📊 模型輸出 (Header + Lease Board + AI Causal Meaning + Top-3 S1 | S0 + Live SF Decision & 3-in-1 Corridor + Collapsible Adv Tools)
                        V3HeaderHardwareBar(
                            modelVersionTag: modelVer,
                            isV3Model: model.worldModelV3.isV3ModelLoaded,
                            isLoaded: model.worldModelV3.isLoaded,
                            isLoading: model.worldModelV3.isLoading || model.isSwitchingWorldModelEngine,
                            loadError: model.worldModelV3.loadError,
                            computeUnitsLabel: model.worldModelV3.computeUnitsLabel,
                            enginePreference: model.worldModelEnginePreference,
                            activeEngine: model.activeWorldModelEngine,
                            v4Available: model.v4ModelAvailable,
                            v4B3Available: model.v4B3ModelAvailable,
                            v5Available: model.v5ModelAvailable,
                            latentSpaceId: model.activeLatentSpaceId,
                            fallbackReason: model.worldModelFallbackReason,
                            audioInputEnabled: model.worldModelV3.wmExpectsAudioFeat8,
                            s0: out.s0,
                            visionMs: out.s1.visionMs,
                            wmMs: out.s0.wmMs,
                            totalAneMs: out.totalAneMs,
                            actualFPS: model.computeProfiler.blockStat("v3_wm").hz,
                            streamFPS: model.streamFPS,
                            s1State: out.s1.state,
                            motionEma: out.s1.motionEma,
                            flowMagMean: out.s0.flowMagMean,
                            finalR2: liveFinalR2,
                            finalL2: liveFinalL2,
                            egoSpeed: out.s0.egoSpeed,
                            closingRateC: out.s0.closingRateC,
                            stageRegressionCount: stageAudit.regressionCount,
                            isAIRunning: model.isAIRunning,
                            isMapSearchRunning: model.mapSearchState.isRunning,
                            isVLMAssistInFlight: model.v3VLMAssistInFlight,
                            isHumanTakeover: isTakeover,
                            statusText: model.v3StatusText,
                            onSelectEngine: { pref in
                                model.setWorldModelEngine(pref)
                            }
                        )

                        // Live Multi-Agent PS5 Sandbox Lease Queue Board
                        V3PS5SandboxLeaseBoardCard(
                            model: model,
                            isHumanTakeover: isTakeover
                        )

                        // Crystal-Clear 1-2 Line Traditional Chinese Causal Explanation Banner ("Why This Action Now?")
                        V3AICausalDecisionBanner(
                            model: model,
                            out: out,
                            isHumanTakeover: isTakeover
                        )

                        // 1-Minute 1 Hz CPU-Style Live Expected-Score Sparkline (`V(t) ∈ [0, 100]`)
                        V3LiveVitalityScoreCard(
                            snapshot: model.v3LiveVitality,
                            isHumanTakeover: isTakeover
                        )

                        // Side-by-Side: Vertical Top-3 S1 Game States | S0 Decision Confidence & Safety Monitor
                        HStack(alignment: .top, spacing: 8) {
                            V3Top3VerticalS1Card(
                                s1: out.s1,
                                needsVLMMenuAssist: out.needsVLMMenuAssist
                            )
                            .frame(maxWidth: .infinity)

                            V3CompactS0SafetyCard(
                                out: out,
                                minimalFSMStatus: model.minimalFSM.statusDictionary(),
                                isHumanTakeover: isTakeover,
                                finalR2: liveFinalR2,
                                finalL2: liveFinalL2
                            )
                            .frame(maxWidth: .infinity)
                        }

                        // Live Web-Synced SF Decision Chain, K6 Mask, 1-Click Takeover & 9-Bin 3-in-1 Driving Corridor Card
                        V3LiveSFDecisionAndCorridorSummaryCard(
                            model: model,
                            out: out,
                            isHumanTakeover: isTakeover,
                            onOpenCallGraphTab: {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    activeTabBinding.wrappedValue = 1
                                }
                            },
                            onOpenFullScreenCallGraph: {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    activeFullScreenGraphBinding.wrappedValue = true
                                }
                            }
                        )

                        // Step-2 Apple M4 Metal GPU 25cm Dual-Layer BEV Occupancy Mini-Radar (Shadow / Advisory Only)
                        V3BEV25cmMiniRadarCard(
                            previewRelay: model.worldModelV3.previewRelay,
                            bev: out.bev25cm
                        )

                        // Collapsible Advanced Engineering Controls (matches Web `🛠️ 進階工程控制`, folded by default)
                        V3CardContainer(accent: .purple.opacity(0.55)) {
                            DisclosureGroup(isExpanded: $showAdvTools) {
                                VStack(alignment: .leading, spacing: 8) {
                                    V3StatusIndicatorsBar(
                                        v3: out.v3,
                                        k1k5: model.worldModelV3.latestWatchdogK1K5,
                                        stageRegressionCount: stageAudit.regressionCount,
                                        liveInferenceFPS: model.worldModelV3.liveInferenceFPS,
                                        pausePhase: model.v3PausePlanPhase,
                                        invertCameraPitchY: $model.v3InvertCameraPitchY,
                                        vlmAssistEnabled: $model.v3VLMAssistEnabled,
                                        vlmMapAndSellOnly: $model.v3VLMMapAndSellOnly,
                                        intentStageLockEnabled: $model.v3IntentStageLockEnabled
                                    )
                                    V3RolloutRecorderCard(
                                        isRecording: model.isV3RolloutRecording,
                                        recordedFrames: model.worldModelV3.recorder.currentFrameCount,
                                        humanTakeoverFrames: model.worldModelV3.recorder.currentHumanTakeoverFrames,
                                        lowConfFrames: model.worldModelV3.recorder.currentLowConfFrames,
                                        safetyBrakeFrames: model.worldModelV3.recorder.currentSafetyBrakeFrames,
                                        liveRewardProxy: out.rewardProxy,
                                        lastRunPath: model.worldModelV3.lastRolloutSummary?.folderPath ?? "",
                                        lastSummary: model.worldModelV3.lastRolloutSummary,
                                        onToggleRecording: {
                                            model.toggleV3RolloutRecording()
                                        }
                                    )
                                }
                                .padding(.top, 6)
                            } label: {
                                HStack(spacing: 6) {
                                    Text("🛠️ 進階工程控制")
                                        .font(.system(size: 10.5, weight: .bold))
                                        .foregroundColor(.white.opacity(0.88))
                                    Text("(單一思維鏈 / VLM / 錄影收集)")
                                        .font(.system(size: 9, design: .monospaced))
                                        .foregroundColor(.secondary)
                                    Spacer()
                                }
                            }
                        }
                    } else {
                        // TAB 2: 🌳 決策與意圖 (Compact Lease Board + Causal Banner + Unified Mission Roadmap + Native Interactive SF/GF Live Call Graph)
                        V3PS5SandboxLeaseBoardCard(
                            model: model,
                            isHumanTakeover: isTakeover,
                            compact: true
                        )

                        V3AICausalDecisionBanner(
                            model: model,
                            out: out,
                            isHumanTakeover: isTakeover
                        )

                        V3UnifiedRoadmapAndPerceptionCard(
                            modelVersionTag: modelVer,
                            plan: plan,
                            out: out,
                            stageRegressionCount: stageAudit.regressionCount,
                            minimalFSMStatus: model.minimalFSM.statusDictionary(),
                            isHumanTakeover: isTakeover,
                            customGoalDraft: $customGoalDraft,
                            onlyLitFilter: $showOnlyLitLamps,
                            onSelectGoal: { goal in
                                model.setV3Goal(goal)
                            }
                        )

                        V3MinimalFSMCallGraphCard(
                            model: model,
                            out: out,
                            isHumanTakeover: isTakeover,
                            onlyLitFilter: showOnlyLitLamps,
                            onOpenFullScreenDebug: {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    activeFullScreenGraphBinding.wrappedValue = true
                                }
                            }
                        )

                        V3CardContainer(accent: .purple.opacity(0.4)) {
                            DisclosureGroup(isExpanded: $showVLMDiagnostics) {
                                V3VLMAndLLMOutputCard(
                                    model: model,
                                    needsVLMMenuAssist: out.needsVLMMenuAssist
                                )
                                .padding(.top, 6)
                            } label: {
                                Text("🧪 VLM / Minimal Core FSM 進階除錯面板")
                                    .font(.system(size: 10.5, weight: .bold))
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                }
                .padding(10)
            }
        }
        .background(V3Palette.rootBackground)
        .onAppear {
            model.setMiniTraceExpanded(true)
        }
    }
}

// MARK: - Studio Palette & Shared Style Tokens

private enum V3Palette {
    static let rootBackground = Color(red: 0.043, green: 0.059, blue: 0.090)
    static let cardSurface = Color(red: 0.068, green: 0.090, blue: 0.142)
    static let canvasWell = Color(red: 0.036, green: 0.048, blue: 0.076)
    static let borderSubtle = Color.white.opacity(0.10)

    /// Exact 8-class SemSeg colors matching `WorldModelV3Pipeline.semSegRGBLUT`.
    static let semClassColors: [Color] = [
        Color(red: 72.0 / 255.0, green: 76.0 / 255.0, blue: 88.0 / 255.0),   // 0: Other
        Color(red: 105.0 / 255.0, green: 188.0 / 255.0, blue: 240.0 / 255.0), // 1: Sky
        Color(red: 146.0 / 255.0, green: 82.0 / 255.0, blue: 184.0 / 255.0),  // 2: Road
        Color(red: 32.0 / 255.0, green: 168.0 / 255.0, blue: 245.0 / 255.0),  // 3: Vehicle
        Color(red: 134.0 / 255.0, green: 118.0 / 255.0, blue: 108.0 / 255.0), // 4: Wall/Bldg
        Color(red: 74.0 / 255.0, green: 178.0 / 255.0, blue: 86.0 / 255.0),   // 5: Vegetation
        Color(red: 36.0 / 255.0, green: 186.0 / 255.0, blue: 224.0 / 255.0),  // 6: Water
        Color(red: 238.0 / 255.0, green: 66.0 / 255.0, blue: 82.0 / 255.0)    // 7: Person
    ]

    static let semClassShortZh: [String] = [
        "其他", "天空", "道路", "車輛", "建築", "植栽", "水域", "行人"
    ]
}

private struct V3CardContainer<Content: View>: View {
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
            .background(V3Palette.cardSurface)
            .cornerRadius(9)
            .overlay(
                RoundedRectangle(cornerRadius: 9)
                    .stroke(accent.opacity(0.32), lineWidth: 1)
            )
    }
}

// MARK: - 1. Header & Hardware Bar

private struct V3HeaderHardwareBar: View {
    let modelVersionTag: String
    let isV3Model: Bool
    let isLoaded: Bool
    let isLoading: Bool
    let loadError: String?
    let computeUnitsLabel: String
    var enginePreference: WorldModelEngineSelection = .auto
    var activeEngine: String = "v3"
    var v4Available: Bool = false
    var v4B3Available: Bool = false
    var v5Available: Bool = false
    var latentSpaceId: String = "vis_v31_64x18x32"
    var fallbackReason: String? = nil
    var audioInputEnabled: Bool = false
    var s0: V3S0PolicyOutput = .empty
    let visionMs: Double
    let wmMs: Double
    let totalAneMs: Double
    let actualFPS: Double
    let streamFPS: Int
    let s1State: V3S1State
    let motionEma: Double
    let flowMagMean: Double
    let finalR2: Double
    let finalL2: Double
    let egoSpeed: Double
    let closingRateC: Double
    let stageRegressionCount: Int
    let isAIRunning: Bool
    let isMapSearchRunning: Bool
    let isVLMAssistInFlight: Bool
    let isHumanTakeover: Bool
    let statusText: String
    var onSelectEngine: ((WorldModelEngineSelection) -> Void)? = nil

    private var effectiveHz: Double {
        if actualFPS > 0.1 { return actualFPS }
        let sum = totalAneMs > 0.05 ? totalAneMs : (visionMs + wmMs)
        guard sum > 0.05 else { return 0.0 }
        return min(30.0, 1000.0 / sum)
    }

    private var vlmTuningActive: Bool {
        isMapSearchRunning || isVLMAssistInFlight
    }

    private var runPillText: String {
        if isHumanTakeover { return "🎮 P0 實體手把接管" }
        if isMapSearchRunning { return "⚡ 啟動 AI 中 (VLM 地圖搜尋)" }
        if isVLMAssistInFlight { return "⚡ 啟動 AI 中 (VLM 調適中)" }
        if isAIRunning { return "⚡ AI 執行中" }
        return "⚪ 待命中"
    }

    private var runPillColor: Color {
        if isHumanTakeover { return .orange }
        if vlmTuningActive { return .cyan }
        if isAIRunning { return .green }
        return .gray
    }

    var body: some View {
        V3CardContainer(accent: isHumanTakeover ? .orange : .mint) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 5) {
                            Text("🧠 \(modelVersionTag.isEmpty ? (isV3Model ? "V3.3-FlowWarp-PhysRisk" : "V3 (Fallback)") : modelVersionTag)")
                                .font(.system(size: 12.5, weight: .bold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                        }
                        HStack(spacing: 5) {
                            Text("ANE-Only (0% GPU)")
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(Color.green.opacity(0.22))
                                .foregroundColor(.green)
                                .cornerRadius(4)
                                .help("CoreML Compute Units: \(computeUnitsLabel)")

                            let spdInfo = V3MeaningInterpreter.calibratedSpeedInfo(
                                s1State: s1State,
                                motionEma: motionEma,
                                egoSpeed: egoSpeed,
                                flowMagMean: flowMagMean,
                                finalR2: finalR2,
                                finalL2: finalL2
                            )
                            Text(
                                spdInfo.isIdle
                                    ? spdInfo.shortBadgeZh
                                    : String(format: "%@ · 逼近 %+.2f", spdInfo.shortBadgeZh, closingRateC)
                            )
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(spdInfo.color)

                            if stageRegressionCount > 0 {
                                Text("倒退:\(stageRegressionCount)")
                                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(.orange)
                            }
                        }
                    }

                    Spacer(minLength: 4)

                    Text(runPillText)
                        .font(.system(size: 10.5, weight: .bold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(runPillColor.opacity(0.24))
                        .foregroundColor(isHumanTakeover || isAIRunning || vlmTuningActive ? .white : .secondary)
                        .overlay(
                            Capsule()
                                .stroke(runPillColor.opacity(0.85), lineWidth: 1)
                        )
                        .clipShape(Capsule())
                }

                // Engine Selector Row (`ZeroLeakSegmentedPicker` — safe on macOS 26 Tahoe!)
                HStack(spacing: 6) {
                    Text("引擎")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(.secondary)
                    let headerEngineOptions: [ZeroLeakSegmentedPicker<WorldModelEngineSelection>.Option] = (v5Available || enginePreference == .v5)
                        ? [
                            .init(value: .auto, label: "自動"),
                            .init(value: .v3, label: "V3.3"),
                            .init(value: .v4, label: v4Available ? "V4.0" : "V4(未裝)"),
                            .init(value: .v5, label: v5Available ? "V5" : "V5(未裝)")
                        ]
                        : [
                            .init(value: .auto, label: "自動"),
                            .init(value: .v3, label: "V3.3"),
                            .init(value: .v4, label: v4Available ? "V4.0" : "V4.0 (未裝)")
                        ]
                    ZeroLeakSegmentedPicker(
                        selection: Binding<WorldModelEngineSelection>(
                            get: { enginePreference },
                            set: { onSelectEngine?($0) }
                        ),
                        options: headerEngineOptions,
                        accent: activeEngine == "v5" ? .cyan : (activeEngine == "v4" ? .purple : .mint),
                        fontSize: 9.5,
                        verticalPadding: 2.0
                    )
                    .frame(maxWidth: headerEngineOptions.count == 4 ? 250 : 215)

                    if let fb = fallbackReason, !fb.isEmpty {
                        Text("⚠️ 退回 \(activeEngine.uppercased())")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.orange.opacity(0.22))
                            .foregroundColor(.orange)
                            .cornerRadius(4)
                            .help("請求引擎尚未就緒 (\(fb))，安全沿用 \(modelVersionTag) [\(latentSpaceId)]")
                    } else if activeEngine == "v5" {
                        Text("⚡ JEPA")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.cyan.opacity(0.24))
                            .foregroundColor(.cyan)
                            .cornerRadius(4)
                            .help("latentSpaceId: \(latentSpaceId)")
                    } else if activeEngine == "v4" {
                        Text(audioInputEnabled ? "🔊 audio8" : "⚡ B1" + (v4B3Available ? "+B3" : ""))
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.purple.opacity(0.24))
                            .foregroundColor(.purple)
                            .cornerRadius(4)
                            .help("latentSpaceId: \(latentSpaceId)")
                    }
                    Spacer(minLength: 0)
                }

                // Compact V4.0 Heads Readout (auto-hidden when running V3.3)
                if s0.hasV4Heads {
                    HStack(spacing: 6) {
                        if !s0.topSkillName.isEmpty {
                            Text(String(format: "🎯 %@ %.0f%%", s0.topSkillName, s0.topSkillProb * 100))
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .foregroundColor(.purple)
                                .lineLimit(1)
                        }
                        if s0.actChunk.count == 4 {
                            Text(String(format: "H4 LX:%+.2f→%+.2f", s0.actChunk[0][0], s0.actChunk[3][0]))
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundColor(.cyan)
                        }
                        Text(String(format: "Surp:%.3f Done:%.0f%%", s0.wmSurprise, s0.stageDoneProb * 100))
                            .font(.system(size: 8.5, design: .monospaced))
                            .foregroundColor(.secondary)
                        Spacer(minLength: 0)
                    }
                }

                // Live ANE Latency Breakdown Row
                HStack(spacing: 6) {
                    let displayTotal = totalAneMs > 0 ? totalAneMs : (visionMs + wmMs)
                    let latencyTint: Color = displayTotal <= 0.01 ? .secondary : (displayTotal <= 8.0 ? .mint : (displayTotal <= 12.5 ? .yellow : .orange))

                    Image(systemName: "bolt.horizontal.circle.fill")
                        .font(.system(size: 11))
                        .foregroundColor(latencyTint)

                    Text(String(
                        format: "Vision %.1fms + WM %.1fms = %.1fms",
                        visionMs, wmMs, displayTotal
                    ))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.92))

                    Spacer(minLength: 4)

                    Text(effectiveHz > 0 ? String(format: "%.1f FPS", effectiveHz) : "-- FPS")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(latencyTint.opacity(0.18))
                        .foregroundColor(latencyTint)
                        .cornerRadius(4)

                    if streamFPS > 0 {
                        Text("\(streamFPS)串流")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.cyan.opacity(0.88))
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(V3Palette.canvasWell)
                .cornerRadius(6)

                if let err = loadError, !err.isEmpty {
                    Text("⚠️ 載入錯誤：\(err)")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.red)
                        .lineLimit(2)
                } else if !statusText.isEmpty && !isLoaded {
                    Text(statusText)
                        .font(.system(size: 9.5))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
            }
        }
    }
}

// MARK: - 1B. V3 Telemetry & Safety Watchdog Status Bar (Item 5)

private struct V3StatusIndicatorsBar: View {
    let v3: V3TelemetrySnapshot
    let k1k5: V3RuntimeWatchdogK1K5.Snapshot
    let stageRegressionCount: Int
    let liveInferenceFPS: Double
    let pausePhase: V3PauseToPlanPhase
    @Binding var invertCameraPitchY: Bool
    @Binding var vlmAssistEnabled: Bool
    @Binding var vlmMapAndSellOnly: Bool
    @Binding var intentStageLockEnabled: Bool

    private var watchdogBadge: (label: String, color: Color) {
        if v3.badInputStall { return ("STALL", .red) }
        if v3.cameraSpinLoop { return ("SPIN", .orange) }
        if v3.badLoop { return ("LOOP", .red) }
        if v3.highSurpriseOOD { return ("OOD", .yellow) }
        return ("OK", .green)
    }

    private var pitchBadge: (label: String, color: Color) {
        if v3.isTopDown45 {
            return (v3.pitchCorrecting ? "TopDown45°↑" : "TopDown45°", .orange)
        }
        return ("Flat", .green)
    }

    private var stepBadgeText: String {
        let total = max(v3.pausePlanStepCount, 0)
        if total > 0 {
            let cur = min(total, max(1, v3.pausePlanStepIndex + 1))
            let lbl = v3.pausePlanStepLabel.isEmpty ? "" : " \(v3.pausePlanStepLabel)"
            return "Step [\(cur)/\(total)]\(lbl)"
        }
        return pausePhase == .idle ? "Step [待命]" : pausePhase.displayNameZh
    }

    private var objMemBadgeText: String {
        if let brg = v3.objMemTargetBearingDeg {
            return String(format: "%d/32 (%.0f°)", v3.objMemActiveCount, brg)
        }
        return "\(v3.objMemActiveCount)/32"
    }

    var body: some View {
        let wd = watchdogBadge
        let pt = pitchBadge
        let fpsTint: Color = liveInferenceFPS >= 45.0 ? .green : (liveInferenceFPS >= 25.0 ? .yellow : .secondary)

        V3CardContainer(accent: wd.color == .green && !v3.isTopDown45 ? .cyan : wd.color) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("🛡️ V3 遙測燈號 (Watchdog · Pitch · 32-Slot Mem)")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer(minLength: 4)
                    Toggle(isOn: $invertCameraPitchY) {
                        Text("反轉RY")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.white.opacity(0.85))
                    }
                    .toggleStyle(.checkbox)
                    .help("若俯瞰 45° 回正時鏡頭反而更往下壓，請勾選反轉 RY 俯仰極性")
                }

                // 5 Core Status Pills matching Local_App_Fixes_Handoff_For_Coding_AI.md Item 5
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 112), spacing: 5)],
                    alignment: .leading,
                    spacing: 5
                ) {
                    v3Pill(
                        title: "H.264 1:1",
                        value: liveInferenceFPS > 0.1 ? String(format: "%.1f FPS", liveInferenceFPS) : "-- FPS",
                        color: fpsTint
                    )
                    v3Pill(
                        title: "計畫",
                        value: stepBadgeText,
                        color: pausePhase == .active ? .purple : .cyan
                    )
                    v3Pill(
                        title: "Pitch",
                        value: pt.label,
                        color: pt.color
                    )
                    v3Pill(
                        title: "Watchdog",
                        value: wd.label,
                        color: wd.color
                    )
                    v3Pill(
                        title: "ObjMem",
                        value: objMemBadgeText,
                        color: v3.objMemActiveCount > 0 ? .teal : .secondary
                    )
                }

                // Single-CoT Purity Switches & Stage Lock Controls
                HStack(spacing: 10) {
                    Toggle(isOn: $vlmAssistEnabled) {
                        Text("VLM協助")
                            .font(.system(size: 9.0, weight: .semibold))
                            .foregroundColor(.white.opacity(0.86))
                    }
                    .toggleStyle(.checkbox)
                    .help("關閉則完全斷開本地 VLM，100% 純 ANE 單一思維鏈")

                    Toggle(isOn: $vlmMapAndSellOnly) {
                        Text("僅地圖/賣車VLM")
                            .font(.system(size: 9.0, weight: .semibold))
                            .foregroundColor(.white.opacity(0.86))
                    }
                    .toggleStyle(.checkbox)
                    .disabled(!vlmAssistEnabled)
                    .help("開啟時日常駕駛 0 VLM 干擾，僅 Stage 4 設地圖點 / Stage 6 賣車選單按需喚醒")

                    Toggle(isOn: $intentStageLockEnabled) {
                        Text("防倒退鎖")
                            .font(.system(size: 9.0, weight: .semibold))
                            .foregroundColor(.white.opacity(0.86))
                    }
                    .toggleStyle(.checkbox)
                    .help("已上車進入地圖/赴店階段需連續 >=4.5s 確定步行才允許倒退")

                    Spacer(minLength: 2)

                    Text("倒退:\(stageRegressionCount)")
                        .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                        .foregroundColor(stageRegressionCount == 0 ? .green : .orange)

                    Text(k1k5.anyAlert ? "K1-K5:\(k1k5.activeAlerts.count)警" : "K1-K5:OK")
                        .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                        .foregroundColor(k1k5.anyAlert ? .red : .mint)
                }

                // Compact live numeric diagnostics row
                HStack(spacing: 8) {
                    Text(String(format: "Δz=%.3f", v3.zDelta))
                    Text(String(format: "Surp=%.3f", v3.zSurprise))
                    Text(String(format: "Sky=%.0f%%", v3.skyTopFrac * 100.0))
                    Text(String(format: "DVR=%.2f", v3.depthVertRatio))
                    Text(String(format: "Pitch=%.2f", v3.camPitchEst))
                    Spacer(minLength: 2)
                    Text(String(format: "dt=%.0fms", v3.dtSec * 1000.0))
                }
                .font(.system(size: 9.0, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.secondary)
            }
        }
    }

    private func v3Pill(title: String, value: String, color: Color) -> some View {
        HStack(spacing: 4) {
            Circle()
                .fill(color)
                .frame(width: 6, height: 6)
            Text(title)
                .font(.system(size: 9.0, weight: .semibold))
                .foregroundColor(.secondary)
            Text(value)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(color == .secondary ? .white.opacity(0.8) : color)
                .lineLimit(1)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 3.5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(color.opacity(0.12))
        .overlay(
            RoundedRectangle(cornerRadius: 5)
                .stroke(color.opacity(0.32), lineWidth: 0.8)
        )
        .cornerRadius(5)
    }
}

// MARK: - 2. Live Perception Previews (Horizontal 3-Column Strip Below Game Video: Depth | SemSeg+Det | Traj5)
// `V3LiveCALayerImageView` now lives in `V3NativeVideoOverlayView.swift` so both the strip & AR video overlay share it.

struct V3PerceptionStripView: View {
    let previewRelay: V3PreviewLayerRelay
    let depthImage: CGImage?
    let semSegImage: CGImage?
    let s1: V3S1Perception
    let traj5: [[Double]]

    private func detColor(_ cls: Int) -> Color {
        switch cls {
        case 0: return .yellow   // vehicle
        case 1: return Color(red: 1.0, green: 0.35, blue: 0.45) // person
        default: return .cyan    // prop
        }
    }

    private func detShortZh(_ det: V3DetBox) -> String {
        switch det.classIndex {
        case 0: return "車"
        case 1: return "人"
        default: return "物"
        }
    }

    var body: some View {
        let vehCnt = s1.detections.filter { $0.classIndex == 0 }.count
        let perCnt = s1.detections.filter { $0.classIndex == 1 }.count
        let propCnt = s1.detections.filter { $0.classIndex == 2 }.count
        let livePreviewFPS = Int(previewRelay.livePreviewFPS.rounded())

        HStack(alignment: .top, spacing: 8) {
            // 1. Depth Map + L/C/R Clearance (Direct 60 FPS CALayer)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 4) {
                    Text("🌊 深度圖")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(.cyan)
                    if livePreviewFPS > 0 {
                        Text("\(livePreviewFPS)fps")
                            .font(.system(size: 8, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .padding(.horizontal, 4)
                            .padding(.vertical, 0.5)
                            .background(Color.cyan.opacity(0.20))
                            .foregroundColor(.cyan)
                            .cornerRadius(3)
                    }
                    Spacer(minLength: 2)
                    Text(String(format: "%.1fms", s1.visionMs))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }

                ZStack {
                    RoundedRectangle(cornerRadius: 5)
                        .fill(V3Palette.canvasWell)
                    if depthImage == nil && livePreviewFPS == 0 {
                        Text("等待深度圖...")
                            .font(.system(size: 9))
                            .foregroundColor(.secondary)
                    }
                    V3LiveCALayerImageView(relay: previewRelay, channel: .depth, pixelated: false)
                        .aspectRatio(16.0 / 9.0, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 5))
                }
                .frame(maxWidth: .infinity)
                .frame(height: 102)
                .overlay(
                    RoundedRectangle(cornerRadius: 5)
                        .stroke(s1.depthClearanceCenter < 0.20 ? Color.red.opacity(0.85) : Color.cyan.opacity(0.24), lineWidth: 1)
                )

                HStack(spacing: 4) {
                    V3ClearanceMiniBar(tag: "左", value: s1.depthClearanceLeft)
                    V3ClearanceMiniBar(tag: "中", value: s1.depthClearanceCenter)
                    V3ClearanceMiniBar(tag: "右", value: s1.depthClearanceRight)
                }
            }
            .padding(6)
            .frame(maxWidth: .infinity)
            .background(Color(red: 0.042, green: 0.056, blue: 0.088))
            .cornerRadius(7)
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.cyan.opacity(0.20), lineWidth: 0.8))

            // 2. SemSeg 8-Class + Live CenterNet Object Detection Overlay (Direct 60 FPS CALayer)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 4) {
                    Text("🧩 8類語意 + 偵測")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(.purple)
                    Spacer(minLength: 2)
                    Text("車\(vehCnt) 人\(perCnt) 物\(propCnt)")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(s1.detections.isEmpty ? .secondary : .yellow)
                }

                ZStack {
                    RoundedRectangle(cornerRadius: 5)
                        .fill(V3Palette.canvasWell)
                    ZStack {
                        if semSegImage == nil && livePreviewFPS == 0 {
                            Text("等待語意分割...")
                                .font(.system(size: 9))
                                .foregroundColor(.secondary)
                        }
                        V3LiveCALayerImageView(relay: previewRelay, channel: .semSeg, pixelated: true)

                        // Live CenterNet Object Detection Boxes aligned 1:1 to 16:9 SemSeg image
                        GeometryReader { geo in
                            let w = geo.size.width
                            let h = geo.size.height
                            ForEach(Array(s1.detections.prefix(6).enumerated()), id: \.offset) { _, det in
                                let bw = max(12, CGFloat(det.w) * w)
                                let bh = max(10, CGFloat(det.h) * h)
                                let bx = max(0, min(w - bw, CGFloat(det.cx) * w - bw * 0.5))
                                let by = max(0, min(h - bh, CGFloat(det.cy) * h - bh * 0.5))
                                let col = detColor(det.classIndex)
                                ZStack(alignment: .topLeading) {
                                    Rectangle()
                                        .stroke(col, lineWidth: det.classIndex == 0 ? 1.6 : 1.1)
                                        .background(col.opacity(0.08))
                                    Text("\(detShortZh(det))\(Int((det.confidence * 100).rounded()))")
                                        .font(.system(size: 7, weight: .black, design: .monospaced))
                                        .padding(.horizontal, 2)
                                        .background(col.opacity(0.88))
                                        .foregroundColor(.black)
                                }
                                .frame(width: bw, height: bh)
                                .offset(x: bx, y: by)
                            }
                        }
                    }
                    .aspectRatio(16.0 / 9.0, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 5))
                }
                .frame(maxWidth: .infinity)
                .frame(height: 102)
                .overlay(
                    RoundedRectangle(cornerRadius: 5)
                        .stroke(Color.purple.opacity(0.24), lineWidth: 1)
                )

                V3RoadCenterBar(roadCenterX: s1.roadCenterX, hasRoad: s1.hasRoad)
            }
            .padding(6)
            .frame(maxWidth: .infinity)
            .background(Color(red: 0.042, green: 0.056, blue: 0.088))
            .cornerRadius(7)
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.purple.opacity(0.20), lineWidth: 0.8))

            // 3. FSD Traj5 Future Trajectory + Detections Canvas
            VStack(alignment: .leading, spacing: 4) {
                V3Traj5MiniCanvasView(
                    traj5: traj5,
                    nearestVehicle: s1.nearestVehicle,
                    detections: s1.detections,
                    roadCenterX: s1.roadCenterX,
                    hasRoad: s1.hasRoad,
                    hasGpsAux: s1.hasGpsAux,
                    navSteerAux: s1.navSteerAux,
                    canvasHeight: 102
                )

                // Compact Nearest Vehicle / Detection summary bar matching column 1 & 2 bottom height
                HStack(spacing: 4) {
                    if let veh = s1.nearestVehicle {
                        Text(String(format: "🚗 最近車 %.0f%% · 寬%.0f%% · 深%.0f%%", veh.confidence * 100, veh.w * 100, s1.depthClearanceCenter * 100))
                            .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.yellow)
                            .lineLimit(1)
                    } else if let topDet = s1.detections.first {
                        Text(String(format: "📦 %@ %.0f%%（共 %d 物件）", topDet.label, topDet.confidence * 100, s1.detections.count))
                            .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                            .foregroundColor(.cyan)
                            .lineLimit(1)
                    } else {
                        Text("📦 CenterNet 待命（車/人/物）")
                            .font(.system(size: 8.2, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }
                .frame(height: 18)
                .padding(.horizontal, 5)
                .background((s1.nearestVehicle != nil ? Color.yellow : Color.white).opacity(0.08))
                .cornerRadius(4)
            }
            .padding(6)
            .frame(maxWidth: .infinity)
            .background(Color(red: 0.042, green: 0.056, blue: 0.088))
            .cornerRadius(7)
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.mint.opacity(0.20), lineWidth: 0.8))
        }
        .frame(height: 156)
        .padding(.horizontal, 10)
        .padding(.top, 6)
        .padding(.bottom, 2)
        .background(Color(red: 0.055, green: 0.074, blue: 0.118))
    }
}

private struct V3PerceptionPreviewsCard: View {
    let depthImage: CGImage?
    let semSegImage: CGImage?
    let s1: V3S1Perception
    let traj5: [[Double]]

    var body: some View {
        V3CardContainer(accent: .cyan) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("👁️ 即時 ANE 感知預覽 (144×256 CPU LUT)")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    Text(String(format: "Vision %.1fms", s1.visionMs))
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }

                // 2-Column Preview Grid
                HStack(alignment: .top, spacing: 8) {
                    V3DepthPreviewColumn(
                        image: depthImage,
                        leftClear: s1.depthClearanceLeft,
                        centerClear: s1.depthClearanceCenter,
                        rightClear: s1.depthClearanceRight
                    )
                    V3SemSegPreviewColumn(
                        image: semSegImage,
                        roadCenterX: s1.roadCenterX,
                        hasRoad: s1.hasRoad,
                        nearestVehicle: s1.nearestVehicle,
                        centerDepth: s1.depthClearanceCenter
                    )
                }

                // Compact 8-class SemSeg Legend
                V3SemSegLegendRow()

                // Compact FSD Traj5 Future Trajectory Mini-Canvas
                V3Traj5MiniCanvasView(
                    traj5: traj5,
                    nearestVehicle: s1.nearestVehicle,
                    detections: s1.detections,
                    roadCenterX: s1.roadCenterX,
                    hasRoad: s1.hasRoad,
                    hasGpsAux: s1.hasGpsAux,
                    navSteerAux: s1.navSteerAux
                )
            }
        }
    }
}

private struct V3DepthPreviewColumn: View {
    let image: CGImage?
    let leftClear: Double
    let centerClear: Double
    let rightClear: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text("V3 Depth-Large 蒸餾深度圖")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.white.opacity(0.92))
                    .lineLimit(1)
                Spacer(minLength: 2)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 6)
                    .fill(V3Palette.canvasWell)
                if let cg = image {
                    Image(decorative: cg, scale: 1.0)
                        .resizable()
                        .interpolation(.medium)
                        .aspectRatio(16.0 / 9.0, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else {
                    VStack(spacing: 3) {
                        Image(systemName: "cube.transparent")
                            .font(.system(size: 14))
                            .foregroundColor(.secondary.opacity(0.6))
                        Text("等待深度圖...")
                            .font(.system(size: 9))
                            .foregroundColor(.secondary)
                    }
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(centerClear < 0.20 ? Color.red.opacity(0.85) : Color.white.opacity(0.12), lineWidth: 1)
            )

            // 3-Zone Clearance Bars (Left / Center / Right)
            HStack(spacing: 4) {
                V3ClearanceMiniBar(tag: "左 L", value: leftClear)
                V3ClearanceMiniBar(tag: "中 C", value: centerClear)
                V3ClearanceMiniBar(tag: "右 R", value: rightClear)
            }
        }
        .frame(maxWidth: .infinity)
    }
}

private struct V3ClearanceMiniBar: View {
    let tag: String
    let value: Double

    private var clamped: Double { max(0.0, min(1.0, value)) }
    private var tint: Color {
        if clamped < 0.20 { return .red }
        if clamped < 0.38 { return .orange }
        return .mint
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 2) {
                Text(tag)
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                Spacer(minLength: 1)
                Text("\(Int((clamped * 100).rounded()))%")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(Color.white.opacity(0.09))
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(tint)
                        .frame(width: max(2, geo.size.width * clamped))
                }
            }
            .frame(height: 5)
        }
        .frame(maxWidth: .infinity)
    }
}

private struct V3SemSegPreviewColumn: View {
    let image: CGImage?
    let roadCenterX: Double
    let hasRoad: Bool
    let nearestVehicle: V3DetBox?
    let centerDepth: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text("V3 SemSeg 8類分割圖")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.white.opacity(0.92))
                    .lineLimit(1)
                Spacer(minLength: 2)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 6)
                    .fill(V3Palette.canvasWell)
                if let cg = image {
                    Image(decorative: cg, scale: 1.0)
                        .resizable()
                        .interpolation(.none)
                        .aspectRatio(16.0 / 9.0, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else {
                    VStack(spacing: 3) {
                        Image(systemName: "square.grid.3x3.fill")
                            .font(.system(size: 14))
                            .foregroundColor(.secondary.opacity(0.6))
                        Text("等待語意分割...")
                            .font(.system(size: 9))
                            .foregroundColor(.secondary)
                    }
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color.white.opacity(0.12), lineWidth: 1)
            )

            // RoadCenterX bar + Nearest Vehicle confidence/depth badge
            V3RoadCenterBar(roadCenterX: roadCenterX, hasRoad: hasRoad)

            HStack(spacing: 4) {
                if let veh = nearestVehicle {
                    Text(String(format: "🚗 %.0f%% · 寬%.0f%% · 深%.0f%%", veh.confidence * 100, veh.w * 100, centerDepth * 100))
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.yellow)
                        .lineLimit(1)
                } else {
                    Text("🚗 無近距目標車輛")
                        .font(.system(size: 8.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 5)
            .padding(.vertical, 2)
            .background((nearestVehicle != nil ? Color.yellow : Color.white).opacity(0.10))
            .cornerRadius(4)
        }
        .frame(maxWidth: .infinity)
    }
}

private struct V3RoadCenterBar: View {
    let roadCenterX: Double
    let hasRoad: Bool

    var body: some View {
        let clamped = max(-1.0, min(1.0, roadCenterX))
        let normPos = (clamped + 1.0) * 0.5
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 3) {
                Text("路中 roadCenterX")
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer(minLength: 2)
                Text(hasRoad ? String(format: "%+.2f", clamped) : "無道路")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(hasRoad ? Color(red: 0.78, green: 0.52, blue: 0.96) : .secondary)
            }
            GeometryReader { geo in
                let w = geo.size.width
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(Color.white.opacity(0.09))
                    // Center tick
                    Rectangle()
                        .fill(Color.white.opacity(0.30))
                        .frame(width: 1, height: 7)
                        .offset(x: w * 0.5 - 0.5)
                    if hasRoad {
                        Circle()
                            .fill(Color(red: 0.78, green: 0.52, blue: 0.96))
                            .frame(width: 7, height: 7)
                            .offset(x: max(0, min(w - 7, w * normPos - 3.5)))
                    }
                }
            }
            .frame(height: 7)
        }
    }
}

private struct V3SemSegLegendRow: View {
    var body: some View {
        let names = V3S1Perception.semClassNames8
        HStack(spacing: 4) {
            ForEach(0..<min(names.count, V3Palette.semClassColors.count), id: \.self) { idx in
                HStack(spacing: 2.5) {
                    Circle()
                        .fill(V3Palette.semClassColors[idx])
                        .frame(width: 6, height: 6)
                    Text(idx < V3Palette.semClassShortZh.count ? V3Palette.semClassShortZh[idx] : names[idx])
                        .font(.system(size: 8.5))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
                if idx < min(names.count, V3Palette.semClassColors.count) - 1 {
                    Spacer(minLength: 1)
                }
            }
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 3.5)
        .background(Color.white.opacity(0.04))
        .cornerRadius(5)
    }
}

private struct V3Traj5MiniCanvasView: View {
    let traj5: [[Double]]
    let nearestVehicle: V3DetBox?
    let detections: [V3DetBox]
    let roadCenterX: Double
    let hasRoad: Bool
    let hasGpsAux: Bool
    let navSteerAux: Double
    var canvasHeight: CGFloat = 82

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("🛣️ FSD Traj5 未來軌跡迷你畫布")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.mint)
                Spacer()
                if hasGpsAux {
                    Text(String(format: "GPS導引 %+.2f", navSteerAux))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.yellow)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.yellow.opacity(0.15))
                        .cornerRadius(4)
                }
                Text("\(traj5.count) pts · \(detections.count) det")
                    .font(.system(size: 8.5, design: .monospaced))
                    .foregroundColor(.secondary)
            }

            Canvas { ctx, size in
                let w = size.width
                let h = size.height

                // Perspective horizon & grid lines
                var gridPath = Path()
                for row in 1...3 {
                    let y = h * CGFloat(row) / 4.0
                    gridPath.move(to: CGPoint(x: 0, y: y))
                    gridPath.addLine(to: CGPoint(x: w, y: y))
                }
                // Perspective lane guides from bottom center toward horizon
                let vanish = CGPoint(x: w * 0.5, y: h * 0.16)
                for frac in [0.18, 0.5, 0.82] as [CGFloat] {
                    gridPath.move(to: CGPoint(x: w * frac, y: h))
                    gridPath.addLine(to: vanish)
                }
                ctx.stroke(gridPath, with: .color(.white.opacity(0.08)), lineWidth: 1)

                // Road center indicator on horizon
                if hasRoad {
                    let rx = w * CGFloat(max(0.06, min(0.94, roadCenterX * 0.42 + 0.5)))
                    var roadLine = Path()
                    roadLine.move(to: CGPoint(x: w * 0.5, y: h - 6))
                    roadLine.addLine(to: CGPoint(x: rx, y: h * 0.22))
                    ctx.stroke(
                        roadLine,
                        with: .color(Color(red: 0.78, green: 0.52, blue: 0.96).opacity(0.45)),
                        style: StrokeStyle(lineWidth: 1.5, dash: [4, 3])
                    )
                }

                // External detections only (exclude third-person protagonist / chase-cam ego car!)
                for det in detections where !det.isEgo {
                    if let nv = nearestVehicle, det == nv { continue }
                    let rect = CGRect(
                        x: CGFloat(det.cx - det.w * 0.5) * w,
                        y: CGFloat(det.cy - det.h * 0.5) * h,
                        width: max(8, CGFloat(det.w) * w),
                        height: max(8, CGFloat(det.h) * h)
                    )
                    ctx.stroke(Path(rect), with: .color(.cyan.opacity(0.42)), lineWidth: 1)
                }

                // Nearest external vehicle box
                if let veh = nearestVehicle, !veh.isEgo {
                    let rect = CGRect(
                        x: max(2, CGFloat(veh.cx - veh.w * 0.5) * w),
                        y: max(2, CGFloat(veh.cy - veh.h * 0.5) * h),
                        width: max(12, CGFloat(veh.w) * w),
                        height: max(10, CGFloat(veh.h) * h)
                    )
                    ctx.fill(Path(rect), with: .color(Color.yellow.opacity(0.14)))
                    ctx.stroke(Path(rect), with: .color(Color.yellow.opacity(0.92)), lineWidth: 1.8)
                }

                // Ego car anchor at bottom center
                let egoPoint = CGPoint(x: w * 0.5, y: h - 8)
                var egoTri = Path()
                egoTri.move(to: CGPoint(x: egoPoint.x, y: egoPoint.y - 6))
                egoTri.addLine(to: CGPoint(x: egoPoint.x - 6, y: egoPoint.y + 4))
                egoTri.addLine(to: CGPoint(x: egoPoint.x + 6, y: egoPoint.y + 4))
                egoTri.closeSubpath()
                ctx.fill(egoTri, with: .color(.white.opacity(0.90)))

                // 5-Point Future Trajectory Polyline (forward mapped: pt[1] from +0.78 bottom -> -0.35 horizon)
                let pts: [CGPoint] = traj5.compactMap { p in
                    guard p.count >= 2 else { return nil }
                    let px = CGFloat(max(0.08, min(0.92, p[0] * 0.42 + 0.5))) * w
                    let fwd = max(0.08, min(1.0, (0.78 - p[1]) / 1.12))
                    let py = (h - 10) - CGFloat(fwd) * (h - 18)
                    return CGPoint(x: px, y: py)
                }

                if !pts.isEmpty {
                    var trajPath = Path()
                    trajPath.move(to: egoPoint)
                    for pt in pts {
                        trajPath.addLine(to: pt)
                    }
                    ctx.stroke(
                        trajPath,
                        with: .color(Color(red: 0.18, green: 0.96, blue: 0.68).opacity(0.92)),
                        style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round)
                    )

                    for (i, pt) in pts.enumerated() {
                        let r: CGFloat = i == pts.count - 1 ? 4.2 : 3.2
                        let dotRect = CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)
                        ctx.fill(Path(ellipseIn: dotRect), with: .color(.mint))
                        ctx.stroke(Path(ellipseIn: dotRect), with: .color(.black.opacity(0.65)), lineWidth: 0.8)
                    }
                }
            }
            .frame(height: canvasHeight)
            .background(V3Palette.canvasWell)
            .cornerRadius(6)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color.mint.opacity(0.25), lineWidth: 1)
            )
        }
    }
}

// MARK: - 3. S2 Intent Chain Panel

private struct V3S2IntentChainCard: View {
    let plan: V3S2PlanSnapshot
    let activeIntentBankKey: String
    @Binding var customGoalDraft: String
    @Binding var pausePlanEnabled: Bool
    let pausePlanPhase: V3PauseToPlanPhase
    @Binding var pausePlanGoalPrompt: String
    let pausePlanSteps: [V3PausePlanStep]
    let activePauseStepIndex: Int
    let onSelectGoal: (String) -> Void

    private static let quickPresets: [(key: String, label: String, icon: String)] = [
        ("steal_and_sell_car", "💰 偷車→標記→開車→賣車", "dollarsign.circle.fill"),
        ("find_car_and_cruise", "找車上車兜風", "car.fill"),
        ("drive_cruise", "高速兜風", "road.lanes"),
        ("on_foot_explore", "步行探索", "figure.walk"),
        ("safe_stop", "安全停車", "hand.raised.fill")
    ]

    var body: some View {
        V3CardContainer(accent: .purple) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text("🧭 S2 意圖鏈面板 (Intent Chain)")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.purple)
                    Spacer()
                    Text("循環 #\(plan.cycleCount)")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.secondary)
                    Text(activeIntentBankKey)
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.purple.opacity(0.22))
                        .foregroundColor(Color(red: 0.85, green: 0.70, blue: 1.0))
                        .cornerRadius(4)
                }

                // Quick Goal Preset Capsules (2x2 clean grid so they fit both sidebar & wide mode)
                LazyVGrid(
                    columns: [GridItem(.flexible(), spacing: 5), GridItem(.flexible(), spacing: 5)],
                    spacing: 5
                ) {
                    ForEach(Self.quickPresets, id: \.key) { preset in
                        let isSelected = (plan.presetKey == preset.key)
                        Button {
                            onSelectGoal(preset.key)
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: preset.icon)
                                    .font(.system(size: 9.5))
                                Text(preset.label)
                                    .font(.system(size: 10.5, weight: isSelected ? .bold : .medium))
                                    .lineLimit(1)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 5)
                            .padding(.horizontal, 6)
                            .background(isSelected ? Color.purple.opacity(0.38) : Color.white.opacity(0.06))
                            .foregroundColor(isSelected ? .white : .white.opacity(0.82))
                            .overlay(
                                Capsule()
                                    .stroke(isSelected ? Color.purple : Color.white.opacity(0.14), lineWidth: 1)
                            )
                            .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }

                // Pause-to-Plan (Item 1) Startup Toggle + Editable Default Goal Prompt
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Toggle(isOn: $pausePlanEnabled) {
                            Text("⏸️ 啟動時 Pause-to-Plan（先暫停凍結再規劃）")
                                .font(.system(size: 10.0, weight: .semibold))
                                .foregroundColor(.white.opacity(0.90))
                        }
                        .toggleStyle(.checkbox)
                        Spacer(minLength: 4)
                        Text(pausePlanPhase.displayNameZh)
                            .font(.system(size: 9.0, weight: .semibold, design: .monospaced))
                            .foregroundColor(pausePlanPhase == .active ? .green : (pausePlanPhase == .idle ? .secondary : .orange))
                            .lineLimit(1)
                    }
                    TextField("預設啟動目標 Prompt（Pause-to-Plan 交給本地 S2 拆解步驟）", text: $pausePlanGoalPrompt)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 10.0))
                }
                .padding(7)
                .background(V3Palette.canvasWell)
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .stroke(Color.purple.opacity(0.24), lineWidth: 0.8)
                )
                .cornerRadius(6)

                // Custom Goal Text Field + Apply Button
                HStack(spacing: 6) {
                    TextField("自訂目標（例：找車開上公路、步行探索、停車）", text: $customGoalDraft)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 10.5))
                        .onSubmit {
                            applyCustomGoal()
                        }
                    Button("套用目標") {
                        applyCustomGoal()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.purple)
                    .controlSize(.small)
                    .disabled(customGoalDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }

                // Visual Horizontal Intent Chain Node Cards
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Array(plan.chain.enumerated()), id: \.element.id) { idx, node in
                            V3IntentNodeCard(
                                node: node,
                                index: idx,
                                activeIndex: plan.activeIndex,
                                lastProgress: plan.lastProgress,
                                elapsedSec: plan.elapsedInNodeSec,
                                stallSec: plan.stallSec
                            )
                            if idx < plan.chain.count - 1 {
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundColor(.white.opacity(0.30))
                            }
                        }
                    }
                    .padding(.vertical, 2)
                }

                // Active Node Timing + Status Note
                HStack(spacing: 8) {
                    Text(plan.statusNoteZh)
                        .font(.system(size: 10))
                        .foregroundColor(.white.opacity(0.86))
                        .lineLimit(2)
                    Spacer(minLength: 4)
                    VStack(alignment: .trailing, spacing: 1) {
                        Text(String(format: "耗時 %.1fs", plan.elapsedInNodeSec))
                            .font(.system(size: 9, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.cyan)
                        Text(String(format: "卡滯 %.1fs", plan.stallSec))
                            .font(.system(size: 9, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(plan.stallSec >= max(2.0, plan.activeNode.stallLimitSec * 0.6) ? .orange : .secondary)
                    }
                }
            }
        }
    }

    private func applyCustomGoal() {
        let trimmed = customGoalDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        onSelectGoal(trimmed)
        customGoalDraft = ""
    }
}

private struct V3IntentNodeCard: View {
    let node: V3IntentNode
    let index: Int
    let activeIndex: Int
    let lastProgress: V3IntentProgress
    let elapsedSec: Double
    let stallSec: Double

    private enum NodeStatus {
        case done, active, abandoned, pending
    }

    private var status: NodeStatus {
        if index < activeIndex { return .done }
        if index == activeIndex {
            return (lastProgress == .abandon && elapsedSec < 1.2) ? .abandoned : .active
        }
        return .pending
    }

    private var iconText: String {
        switch status {
        case .done: return "✅"
        case .active: return "🔵"
        case .abandoned: return "🟠"
        case .pending: return "⚪"
        }
    }

    private var borderTint: Color {
        switch status {
        case .done: return .green
        case .active: return .cyan
        case .abandoned: return .orange
        case .pending: return .gray
        }
    }

    var body: some View {
        let isActive = (index == activeIndex)
        let progressFrac: Double = (node.timeoutSec > 0 && node.timeoutSec < 900)
            ? max(0.0, min(1.0, elapsedSec / node.timeoutSec))
            : 0.0

        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) {
                Text(iconText)
                    .font(.system(size: 9.5))
                Text(node.titleZh)
                    .font(.system(size: 10, weight: isActive ? .bold : .medium))
                    .foregroundColor(isActive ? .white : (status == .done ? .green : .secondary))
                    .lineLimit(1)
            }

            Text(node.intentBankKey)
                .font(.system(size: 8.5, design: .monospaced))
                .foregroundColor(isActive ? .cyan : .secondary.opacity(0.8))
                .lineLimit(1)

            if isActive {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Color.white.opacity(0.10))
                        RoundedRectangle(cornerRadius: 2)
                            .fill(status == .abandoned ? Color.orange : Color.cyan)
                            .frame(width: max(3, geo.size.width * progressFrac))
                    }
                }
                .frame(height: 4)

                HStack(spacing: 4) {
                    Text(String(format: "%.1fs", elapsedSec))
                        .font(.system(size: 8, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.white.opacity(0.8))
                    Spacer(minLength: 2)
                    if stallSec > 0.2 {
                        Text(String(format: "停%.1fs", stallSec))
                            .font(.system(size: 8, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.orange)
                    }
                }
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .frame(minWidth: 104, alignment: .leading)
        .background(borderTint.opacity(isActive ? 0.20 : 0.07))
        .cornerRadius(7)
        .overlay(
            RoundedRectangle(cornerRadius: 7)
                .stroke(borderTint.opacity(isActive ? 0.90 : 0.25), lineWidth: isActive ? 1.2 : 0.8)
        )
    }
}

// MARK: - 4. S1 Perception Matrix (GameState-13 & QTE-4)

private struct V3S1PerceptionMatrixCard: View {
    let s1: V3S1Perception
    let needsVLMMenuAssist: Bool

    private static let stateShortLabels: [String: String] = [
        "is_menu": "選單",
        "is_map": "地圖",
        "is_loading": "載入",
        "is_in_vehicle": "駕駛",
        "is_on_foot": "步行",
        "is_in_water": "水域",
        "is_wanted": "通緝",
        "is_low_hp": "低血量",
        "is_busted": "落網",
        "is_cutscene": "過場",
        "is_in_combat": "交火",
        "is_indoors": "室內",
        "is_unknown": "未知"
    ]

    var body: some View {
        let activeSet = Set(s1.activeStates)

        V3CardContainer(accent: .cyan) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    Text("🎯 S1 狀態感知 Top 3 (GameState & QTE)")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    if s1.isDuplicateFrame {
                        Text("DUP")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.gray.opacity(0.25))
                            .foregroundColor(.secondary)
                            .cornerRadius(3)
                    }
                }

                // Current State Pill + motionEma + QTE-4 + needsVLMMenuAssist
                HStack(spacing: 6) {
                    Text(s1.state.displayNameZh)
                        .font(.system(size: 12.5, weight: .bold))
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Color.cyan.opacity(0.24))
                        .foregroundColor(.white)
                        .overlay(
                            Capsule()
                                .stroke(Color.cyan.opacity(0.85), lineWidth: 1)
                        )
                        .clipShape(Capsule())

                    // QTE-4 Badge
                    HStack(spacing: 4) {
                        Text("QTE:")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(s1.qte == .none ? .secondary : .yellow)
                        Text(s1.qte.displayNameZh)
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(s1.qte == .none ? .secondary : .white)
                        if s1.qte != .none || s1.qteConfidence > 0.01 {
                            Text(String(format: "%.0f%%", s1.qteConfidence * 100))
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(s1.qte == .none ? .secondary : .yellow)
                        }
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4)
                    .background((s1.qte == .none ? Color.white : Color.yellow).opacity(s1.qte == .none ? 0.06 : 0.22))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke((s1.qte == .none ? Color.white.opacity(0.12) : Color.yellow.opacity(0.85)), lineWidth: 0.9)
                    )
                    .cornerRadius(6)

                    Spacer(minLength: 2)

                    // motionEma
                    VStack(alignment: .trailing, spacing: 1) {
                        Text("motionEma")
                            .font(.system(size: 8, design: .monospaced))
                            .foregroundColor(.secondary)
                        Text(String(format: "%.2f", s1.motionEma))
                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(s1.motionEma < 0.85 ? .orange : .mint)
                    }
                }

                if needsVLMMenuAssist {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.system(size: 11))
                            .foregroundColor(.yellow)
                        Text("needsVLMMenuAssist：選單停留過久，建議由 VLM 協助脫離選單")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.yellow)
                        Spacer()
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Color.yellow.opacity(0.16))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.yellow.opacity(0.65), lineWidth: 1))
                    .cornerRadius(6)
                }

                // Top-3 Highest Probability Game States (clean 3-column single row!)
                let top3 = V3S1Perception.gameStateNames13.enumerated()
                    .map { (idx, name) -> (key: String, zh: String, prob: Double, isActive: Bool) in
                        let p = idx < s1.stateProbs13.count ? max(0.0, min(1.0, s1.stateProbs13[idx])) : 0.0
                        let act = activeSet.contains(name) || p >= 0.50
                        return (name, Self.stateShortLabels[name] ?? name, p, act)
                    }
                    .sorted { $0.prob > $1.prob }
                    .prefix(3)

                HStack(spacing: 6) {
                    ForEach(Array(top3.enumerated()), id: \.offset) { rank, item in
                        V3GameStateChip(
                            rawKey: item.key,
                            shortZh: "#\(rank + 1) \(item.zh)",
                            probability: item.prob,
                            isActive: item.isActive
                        )
                    }
                }
            }
        }
    }
}

// MARK: - 4b. VLM / LLM / Jev Output Card (Menu Reading, Strategic Reasoning, Local Jev)

private struct V3VLMAndLLMOutputCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let needsVLMMenuAssist: Bool

    private func cleanJSONSummary(_ raw: String) -> String {
        let trimmed = raw
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "  ", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.count <= 140 { return trimmed }
        return String(trimmed.prefix(140)) + "…"
    }

    var body: some View {
        let vlmActive = needsVLMMenuAssist || model.isPausedForVLM || !model.pauseForVLMStatus.isEmpty
        let ocrPreview = model.v3LiveOCRLines.prefix(4).joined(separator: " | ")
        let fsmSnap = model.minimalFSM.statusDictionary()
        let fsmActive = (fsmSnap["active"] as? Bool) ?? false
        let fsmSkill = (fsmSnap["entrySkill"] as? String) ?? ""

        V3CardContainer(accent: vlmActive ? .yellow : .purple) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    Text("💬 V3 狀態 / 按需本地 VLM / Minimal Core FSM")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.purple)
                    Spacer()
                    if vlmActive {
                        Text("⚡ 選單介入中")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.yellow.opacity(0.22))
                            .foregroundColor(.yellow)
                            .cornerRadius(4)
                    }
                }

                // 1. On-Demand Local MLX VLM (Menu Reading & Map Search)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Text("VLM")
                            .font(.system(size: 8.5, weight: .black, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.green.opacity(0.25))
                            .foregroundColor(.green)
                            .cornerRadius(3.5)
                        Text(model.localMetaVLMStatus)
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.white.opacity(0.86))
                            .lineLimit(1)
                        Spacer()
                        if model.localMetaLatencyMs > 0 {
                            Text("\(Int(model.localMetaLatencyMs.rounded()))ms")
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                    }

                    if !model.pauseForVLMStatus.isEmpty {
                        Text("📋 \(model.pauseForVLMStatus)")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundColor(.yellow)
                            .lineLimit(2)
                    } else if !model.localMetaObservation.isEmpty {
                        Text(cleanJSONSummary(model.localMetaObservation))
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(.white.opacity(0.82))
                            .lineLimit(2)
                    } else if !ocrPreview.isEmpty {
                        Text("OCR 畫面文字：\(ocrPreview)")
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(.cyan.opacity(0.88))
                            .lineLimit(2)
                    } else {
                        Text("待機中（進入選單／地圖或賣車選單時按需喚醒本地 MLX VLM，平常 0% GPU）")
                            .font(.system(size: 9.5))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    }
                }
                .padding(7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(V3Palette.canvasWell)
                .cornerRadius(6)

                // 2. V3 World Model Strategy / Thought
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Text("V3")
                            .font(.system(size: 8.5, weight: .black, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.purple.opacity(0.28))
                            .foregroundColor(.purple)
                            .cornerRadius(3.5)
                        Text("世界模型策略 / 微思考")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.secondary)
                        Spacer()
                    }
                    Text(!model.microThought.isEmpty ? model.microThought : model.v3StatusText)
                        .font(.system(size: 9.5))
                        .foregroundColor(.white.opacity(0.84))
                        .lineLimit(2)
                }
                .padding(7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(V3Palette.canvasWell)
                .cornerRadius(6)

                // 3. Minimal Core v0.1 Dual-Slot JS FSM
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Text("FSM")
                            .font(.system(size: 8.5, weight: .black, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.blue.opacity(0.28))
                            .foregroundColor(.cyan)
                            .cornerRadius(3.5)
                        Text(fsmActive ? "🟢 執行中：\(fsmSkill)" : "⚪ 待命（POST /api/v3/fsm/load 熱載入）")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.white.opacity(0.86))
                            .lineLimit(1)
                        Spacer()
                    }
                    Text("Slot 1 唯讀安全護欄 (K2–K5) + Slot 2 JavaScriptCore 熱載入協程 • 0% GPU")
                        .font(.system(size: 9.5))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
                .padding(7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(V3Palette.canvasWell)
                .cornerRadius(6)
            }
        }
    }
}

private struct V3GameStateChip: View {
    let rawKey: String
    let shortZh: String
    let probability: Double
    let isActive: Bool

    private var accentColor: Color {
        switch rawKey {
        case "is_wanted", "is_low_hp", "is_busted", "is_in_combat":
            return .red
        case "is_menu", "is_map", "is_loading", "is_cutscene":
            return .yellow
        case "is_in_vehicle":
            return .mint
        case "is_on_foot":
            return .cyan
        default:
            return .blue
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2.5) {
            HStack(spacing: 3) {
                Text(shortZh)
                    .font(.system(size: 9.5, weight: isActive ? .bold : .medium))
                    .foregroundColor(isActive ? .white : .white.opacity(0.75))
                    .lineLimit(1)
                Spacer(minLength: 1)
                Text("\(Int((probability * 100).rounded()))%")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(isActive ? accentColor : .secondary)
            }

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 2)
                        .fill(isActive ? accentColor : accentColor.opacity(0.45))
                        .frame(width: max(probability > 0.01 ? 2 : 0, geo.size.width * probability))
                }
            }
            .frame(height: 3.5)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(isActive ? accentColor.opacity(0.20) : Color.white.opacity(0.035))
        .cornerRadius(6)
        .overlay(
            RoundedRectangle(cornerRadius: 6)
                .stroke(isActive ? accentColor.opacity(0.88) : Color.white.opacity(0.08), lineWidth: isActive ? 1.1 : 0.7)
        )
        .help(rawKey)
    }
}

// MARK: - 5. S0 World Model Controls + DualSense Controller + 3-Layer Confidence + Hybrid FSM

private struct V3S0ControlAndFSMCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let output: V3PipelineOutput

    var body: some View {
        let s0 = output.s0
        let finalR2 = max(Double(output.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
        let finalL2 = max(Double(output.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
        let stickLX = (output.valid && !output.humanTakeover) ? Double(output.lx) / 32767.0 : model.leftStickX
        let stickLY = (output.valid && !output.humanTakeover) ? Double(output.ly) / 32767.0 : model.leftStickY
        let stickRX = (output.valid && !output.humanTakeover) ? Double(output.rx) / 32767.0 : model.rightStickX
        let stickRY = (output.valid && !output.humanTakeover) ? Double(output.ry) / 32767.0 : model.rightStickY
        let displayKeys: Set<String> = {
            var ks = model.activeKeys
            if output.valid && !output.humanTakeover {
                ks.formUnion(output.activeKeys)
            }
            if finalR2 > 0.08 { ks.insert("r2") }
            if finalL2 > 0.08 { ks.insert("l2") }
            return ks
        }()

        V3CardContainer(accent: output.safetyBrakeActive ? .red : .orange) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text("🎮 S0 混合 FSM 手把 · 3 層信心")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.orange)
                    Spacer()
                    Text(String(format: "WM %.1fms · %d/8", s0.wmMs, s0.validFrames))
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }

                // Authentic Interactive DualSense Controller (replaces twin-dial + 10-button bar)
                HStack {
                    Spacer(minLength: 0)
                    DualSenseControllerView(
                        activeKeys: displayKeys,
                        leftX: stickLX,
                        leftY: stickLY,
                        rightX: stickRX,
                        rightY: stickRY,
                        onPress: { key in model.pressManual(key) },
                        onLeftStickDrag: { x, y, active in model.setManualLeftStick(x: x, y: y, active: active) },
                        onRightStickDrag: { x, y, active in model.setManualRightStick(x: x, y: y, active: active) }
                    )
                    .scaleEffect(0.94)
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 118)

                // Dedicated Analog R2 油門 & L2 煞車 Progress Bars (Raw S0 purple tick vs Final FSM fill)
                HStack(spacing: 10) {
                    V3SingleTriggerBar(
                        title: "R2 油門",
                        rawValue: s0.rawR2,
                        finalValue: finalR2,
                        tint: .green
                    )
                    V3SingleTriggerBar(
                        title: "L2 煞車",
                        rawValue: s0.rawL2,
                        finalValue: finalL2,
                        tint: .red
                    )
                }

                Divider().background(Color.white.opacity(0.08))

                // 3-Layer Confidence & Safety Gauges (Shadow Diagnostics when 100% SF Takeover is active)
                let isFullSFTakeoverUI = output.fullSFTakeoverActive || (model.isAIRunning && model.minimalFSM.isActiveFullSFTakeover)
                V3ThreeLayerConfidenceSection(
                    riskProbCal: s0.riskProbCal,
                    stuckProb: s0.stuckProb,
                    actConf: s0.actConf,
                    oodConf: s0.oodConf,
                    latentRmse: s0.latentRmse,
                    safetyBrakeActive: output.safetyBrakeActive,
                    lowConfCaution: isFullSFTakeoverUI ? false : output.lowConfCaution,
                    fullSFTakeover: isFullSFTakeoverUI,
                    modelVersionTag: output.modelVersion
                )

                // Prominent FSM Status / Intervention Badge + Explanation
                V3FSMStatusBanner(
                    fsmOverride: output.fsmOverride,
                    humanTakeover: output.humanTakeover,
                    safetyBrakeActive: output.safetyBrakeActive,
                    lowConfCaution: isFullSFTakeoverUI ? false : output.lowConfCaution,
                    fullSFTakeover: isFullSFTakeoverUI,
                    modelVersionTag: output.modelVersion,
                    explanationZh: output.explanationZh
                )
            }
        }
    }
}

private struct V3StickVectorDial: View {
    let title: String
    let rawX: Double
    let rawY: Double
    let finalX: Double
    let finalY: Double
    let tint: Color

    var body: some View {
        VStack(spacing: 4) {
            Text(title)
                .font(.system(size: 9.5, weight: .bold))
                .foregroundColor(.white.opacity(0.88))

            Canvas { ctx, size in
                let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                let radius = min(size.width, size.height) * 0.44

                // Outer & inner rings
                let outerRect = CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)
                let innerRect = CGRect(x: center.x - radius * 0.5, y: center.y - radius * 0.5, width: radius, height: radius)
                ctx.fill(Path(ellipseIn: outerRect), with: .color(V3Palette.canvasWell))
                ctx.stroke(Path(ellipseIn: outerRect), with: .color(.white.opacity(0.22)), lineWidth: 1)
                ctx.stroke(Path(ellipseIn: innerRect), with: .color(.white.opacity(0.09)), lineWidth: 0.8)

                // Crosshair
                var cross = Path()
                cross.move(to: CGPoint(x: center.x - radius, y: center.y))
                cross.addLine(to: CGPoint(x: center.x + radius, y: center.y))
                cross.move(to: CGPoint(x: center.x, y: center.y - radius))
                cross.addLine(to: CGPoint(x: center.x, y: center.y + radius))
                ctx.stroke(cross, with: .color(.white.opacity(0.12)), lineWidth: 0.8)

                // Raw S0 dot (hollow purple ring)
                let rx = center.x + CGFloat(max(-1, min(1, rawX))) * radius
                let ry = center.y + CGFloat(max(-1, min(1, rawY))) * radius
                let rawDot = CGRect(x: rx - 4.0, y: ry - 4.0, width: 8.0, height: 8.0)
                ctx.stroke(Path(ellipseIn: rawDot), with: .color(Color.purple.opacity(0.95)), lineWidth: 1.6)

                // Final post-FSM vector line & solid dot
                let fx = center.x + CGFloat(max(-1, min(1, finalX))) * radius
                let fy = center.y + CGFloat(max(-1, min(1, finalY))) * radius
                var vec = Path()
                vec.move(to: center)
                vec.addLine(to: CGPoint(x: fx, y: fy))
                ctx.stroke(vec, with: .color(tint.opacity(0.88)), style: StrokeStyle(lineWidth: 2.0, lineCap: .round))

                let finalDot = CGRect(x: fx - 4.5, y: fy - 4.5, width: 9.0, height: 9.0)
                ctx.fill(Path(ellipseIn: finalDot), with: .color(tint))
                ctx.stroke(Path(ellipseIn: finalDot), with: .color(.black.opacity(0.65)), lineWidth: 0.8)
            }
            .frame(width: 82, height: 82)

            Text(String(format: "%+.2f, %+.2f", finalX, finalY))
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
        }
        .frame(maxWidth: .infinity)
    }
}

private struct V3TriggerBarsColumn: View {
    let rawR2: Double
    let finalR2: Double
    let rawL2: Double
    let finalL2: Double

    var body: some View {
        VStack(spacing: 8) {
            V3SingleTriggerBar(
                title: "R2 油門",
                rawValue: rawR2,
                finalValue: finalR2,
                tint: .green
            )
            V3SingleTriggerBar(
                title: "L2 煞車",
                rawValue: rawL2,
                finalValue: finalL2,
                tint: .red
            )
        }
        .frame(maxWidth: .infinity)
    }
}

struct V3SingleTriggerBar: View {
    let title: String
    let rawValue: Double
    let finalValue: Double
    let tint: Color

    var body: some View {
        let clampedFinal = max(0.0, min(1.0, finalValue))
        let clampedRaw = max(0.0, min(1.0, rawValue))
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 2) {
                Text(title)
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.white.opacity(0.88))
                Spacer(minLength: 2)
                Text("\(Int((clampedFinal * 100).rounded()))%")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
            }
            GeometryReader { geo in
                let w = geo.size.width
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 4)
                        .fill(V3Palette.canvasWell)
                    RoundedRectangle(cornerRadius: 4)
                        .fill(tint.opacity(0.85))
                        .frame(width: max(clampedFinal > 0.01 ? 3 : 0, w * clampedFinal))
                    // Raw S0 vertical reference tick
                    Rectangle()
                        .fill(Color.purple.opacity(0.95))
                        .frame(width: 2, height: 10)
                        .offset(x: max(0, min(w - 2, w * clampedRaw - 1)))
                }
            }
            .frame(height: 10)
            .overlay(
                RoundedRectangle(cornerRadius: 4)
                    .stroke(Color.white.opacity(0.10), lineWidth: 0.7)
            )
        }
    }
}

private struct V3ButtonProbBars10View: View {
    let probs10: [Double]
    let symbols10: [String]
    let names10: [String]
    let pressedKeys: Set<String>

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("10 鍵校準機率 (Calibrated Button Probs)")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.white.opacity(0.85))
                Spacer()
                Text("門檻 58%")
                    .font(.system(size: 8.5, design: .monospaced))
                    .foregroundColor(.secondary)
            }

            HStack(alignment: .bottom, spacing: 4) {
                ForEach(0..<10, id: \.self) { idx in
                    let prob = idx < probs10.count ? max(0.0, min(1.0, probs10[idx])) : 0.0
                    let name = idx < names10.count ? names10[idx] : "b\(idx)"
                    let symbol = idx < symbols10.count ? symbols10[idx] : name
                    let isPressed = pressedKeys.contains(name)
                    let barColor: Color = isPressed ? .mint : (prob >= 0.58 ? .yellow : .cyan.opacity(0.65))

                    VStack(spacing: 2.5) {
                        Text("\(Int((prob * 100).rounded()))")
                            .font(.system(size: 8, weight: isPressed ? .bold : .regular, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(isPressed ? .mint : .secondary)

                        GeometryReader { geo in
                            let h = geo.size.height
                            ZStack(alignment: .bottom) {
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(V3Palette.canvasWell)
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(barColor)
                                    .frame(height: max(prob > 0.02 ? 2 : 0, h * prob))
                                // 58% threshold tick
                                Rectangle()
                                    .fill(Color.white.opacity(0.28))
                                    .frame(height: 1)
                                    .offset(y: -(h * 0.58))
                            }
                        }
                        .frame(height: 36)
                        .overlay(
                            RoundedRectangle(cornerRadius: 3)
                                .stroke(isPressed ? Color.mint : Color.white.opacity(0.08), lineWidth: isPressed ? 1.1 : 0.6)
                        )

                        Text(symbol)
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 2)
                            .background(isPressed ? Color.mint.opacity(0.28) : Color.white.opacity(0.05))
                            .foregroundColor(isPressed ? .white : .secondary)
                            .cornerRadius(4)
                    }
                    .frame(maxWidth: .infinity)
                }
            }
        }
    }
}

struct V3ThreeLayerConfidenceSection: View {
    let riskProbCal: Double
    let stuckProb: Double
    let actConf: Double
    let oodConf: Double
    let latentRmse: Double
    let safetyBrakeActive: Bool
    let lowConfCaution: Bool
    var fullSFTakeover: Bool = false
    var modelVersionTag: String = ""

    private var shortVerLabel: String {
        if modelVersionTag.contains("V5") { return "V5.0" }
        if modelVersionTag.contains("V4") { return "V4.0" }
        return "V3.3"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            // Layer 1: Calibrated Risk05
            V3ConfidenceGaugeRow(
                title: "Calibrated Risk05",
                value: riskProbCal,
                valueText: String(format: "%.0f%% (卡滯 %.0f%%)", riskProbCal * 100, stuckProb * 100),
                tint: (safetyBrakeActive || riskProbCal > 0.52) ? .red : (riskProbCal > 0.30 ? .orange : .green),
                alertText: safetyBrakeActive ? "🚨 COLLISION BRAKE" : nil,
                alertColor: .red
            )

            // Layer 2: Action Confidence (Shadow diagnostic when 100% SF Takeover is active)
            V3ConfidenceGaugeRow(
                title: fullSFTakeover ? "Action Confidence (Shadow)" : "Action Confidence",
                value: actConf,
                valueText: String(format: "%.0f%%", actConf * 100),
                tint: fullSFTakeover ? .cyan : ((lowConfCaution || actConf < 0.78) ? .orange : .purple),
                alertText: fullSFTakeover ? "🤖 100% SF 接管 (\(shortVerLabel) 僅感知)" : (lowConfCaution ? "⚠️ LOW CONF 降速" : nil),
                alertColor: fullSFTakeover ? .cyan : .orange
            )

            // Layer 3: OOD World-Model Conf + latentRmse (Shadow diagnostic when 100% SF Takeover is active)
            V3ConfidenceGaugeRow(
                title: fullSFTakeover ? "OOD World-Model Conf (Shadow)" : "OOD World-Model Conf",
                value: oodConf,
                valueText: String(format: "%.0f%% · RMSE %.3f", oodConf * 100, latentRmse),
                tint: fullSFTakeover ? .cyan : (oodConf < 0.55 ? .orange : .cyan),
                alertText: nil,
                alertColor: .cyan
            )
        }
    }
}

private struct V3ConfidenceGaugeRow: View {
    let title: String
    let value: Double
    let valueText: String
    let tint: Color
    let alertText: String?
    let alertColor: Color

    var body: some View {
        let clamped = max(0.0, min(1.0, value))
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Text(title)
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundColor(.white.opacity(0.86))
                if let alert = alertText {
                    Text(alert)
                        .font(.system(size: 8.5, weight: .heavy, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(alertColor.opacity(0.92))
                        .foregroundColor(.white)
                        .cornerRadius(4)
                }
                Spacer(minLength: 2)
                Text(valueText)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3.5)
                        .fill(V3Palette.canvasWell)
                    RoundedRectangle(cornerRadius: 3.5)
                        .fill(tint)
                        .frame(width: max(clamped > 0.01 ? 3 : 0, geo.size.width * clamped))
                }
            }
            .frame(height: 7)
            .overlay(
                RoundedRectangle(cornerRadius: 3.5)
                    .stroke(alertText != nil ? alertColor.opacity(0.85) : Color.white.opacity(0.08), lineWidth: alertText != nil ? 1.0 : 0.6)
            )
        }
    }
}

private struct V3FSMStatusBanner: View {
    let fsmOverride: String
    let humanTakeover: Bool
    let safetyBrakeActive: Bool
    let lowConfCaution: Bool
    var fullSFTakeover: Bool = false
    var modelVersionTag: String = ""
    let explanationZh: String

    private var shortVerLabel: String {
        if modelVersionTag.contains("V5") { return "V5.0" }
        if modelVersionTag.contains("V4") { return "V4.0" }
        return "V3.3"
    }

    private var isNeuralPrimary: Bool {
        !humanTakeover && !fullSFTakeover && (fsmOverride.isEmpty || fsmOverride == "NONE")
    }

    private var badgeText: String {
        if humanTakeover || fsmOverride.contains("HUMAN") { return "🎮 HUMAN_TAKEOVER" }
        if fullSFTakeover { return "🤖 100% SF 接管 (\(shortVerLabel) 僅感知)" }
        if isNeuralPrimary { return "🧠 S0 神經主控" }
        return "🛡️ \(fsmOverride)"
    }

    private var badgeColor: Color {
        if humanTakeover || fsmOverride.contains("HUMAN") { return .green }
        if safetyBrakeActive || fsmOverride.contains("BRAKE") || fsmOverride.contains("STUCK") { return .red }
        if fullSFTakeover { return .cyan }
        if lowConfCaution || fsmOverride.contains("CAUTION") { return .orange }
        if isNeuralPrimary { return .cyan }
        return .yellow
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("FSM 狀態 / 介入原因")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
                Text(badgeText)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2.5)
                    .background(badgeColor.opacity(0.24))
                    .foregroundColor(badgeColor)
                    .overlay(
                        RoundedRectangle(cornerRadius: 5)
                            .stroke(badgeColor.opacity(0.80), lineWidth: 1)
                    )
                    .cornerRadius(5)
            }

            if !explanationZh.isEmpty {
                Text(explanationZh)
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.white.opacity(0.86))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(8)
        .background(badgeColor.opacity(0.08))
        .cornerRadius(7)
        .overlay(
            RoundedRectangle(cornerRadius: 7)
                .stroke(badgeColor.opacity(0.30), lineWidth: 0.9)
        )
    }
}

// MARK: - 6. RL / BC Rollout Recording & Data Collection Card

private struct V3RolloutRecorderCard: View {
    let isRecording: Bool
    let recordedFrames: Int
    let humanTakeoverFrames: Int
    let lowConfFrames: Int
    let safetyBrakeFrames: Int
    let liveRewardProxy: Double
    let lastRunPath: String
    let lastSummary: V3RolloutSummary?
    let onToggleRecording: () -> Void

    var body: some View {
        let durationSec = Double(recordedFrames) / 30.0
        V3CardContainer(accent: isRecording ? .red : .blue) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("🎥 RL / BC 實機試跑錄影與資料收集")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(isRecording ? .red : .blue)
                    Spacer()
                    if isRecording {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(Color.red)
                                .frame(width: 7, height: 7)
                            Text(String(format: "REC %.1fs", durationSec))
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(.red)
                        }
                    } else {
                        Text("live_hud.mp4 + rollout.jsonl")
                            .font(.system(size: 8.5, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }

                // One-Click Start/Stop Rollout Recording Button
                Button(action: onToggleRecording) {
                    HStack(spacing: 6) {
                        Image(systemName: isRecording ? "stop.circle.fill" : "record.circle.fill")
                            .font(.system(size: 14))
                        Text(
                            isRecording
                                ? "⏹ 停止並存檔（已錄 \(recordedFrames) 幀）"
                                : "⏺ 開始實機試跑錄影＋收集 RL 資料"
                        )
                        .font(.system(size: 11.5, weight: .bold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(isRecording ? .red : .blue)

                // Live Counters Grid
                LazyVGrid(
                    columns: [
                        GridItem(.flexible(), spacing: 5),
                        GridItem(.flexible(), spacing: 5),
                        GridItem(.flexible(), spacing: 5)
                    ],
                    spacing: 5
                ) {
                    V3CounterTile(label: "總幀數", value: "\(recordedFrames)", tint: .white)
                    V3CounterTile(label: "人工接管", value: "\(humanTakeoverFrames)", tint: humanTakeoverFrames > 0 ? .orange : .secondary)
                    V3CounterTile(label: "低信降速", value: "\(lowConfFrames)", tint: lowConfFrames > 0 ? .yellow : .secondary)
                    V3CounterTile(label: "安全急煞", value: "\(safetyBrakeFrames)", tint: safetyBrakeFrames > 0 ? .red : .secondary)
                    V3CounterTile(
                        label: "即時 Reward",
                        value: String(format: "%+.2f", liveRewardProxy),
                        tint: liveRewardProxy >= 0 ? .mint : .orange
                    )
                    V3CounterTile(
                        label: "均 Reward",
                        value: lastSummary.map { String(format: "%+.2f", $0.meanRewardProxy) } ?? "--",
                        tint: (lastSummary?.meanRewardProxy ?? 0) >= 0 ? .cyan : .orange
                    )
                }

                // Last Saved Run Folder Path (`live_hud.mp4` & `rollout.jsonl`)
                if !lastRunPath.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 5) {
                            Image(systemName: "folder.fill")
                                .font(.system(size: 10))
                                .foregroundColor(.mint)
                            Text(URL(fileURLWithPath: lastRunPath).lastPathComponent)
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .foregroundColor(.white.opacity(0.9))
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 4)
                            Button("📋") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(lastRunPath, forType: .string)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            .help("複製錄影資料夾路徑")

                            Button("📂 開啟") {
                                NSWorkspace.shared.open(URL(fileURLWithPath: lastRunPath))
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        Text("\(lastRunPath)/{live_hud.mp4, rollout.jsonl}")
                            .font(.system(size: 8.5, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                            .truncationMode(.head)
                    }
                    .padding(7)
                    .background(V3Palette.canvasWell)
                    .cornerRadius(6)
                }
            }
        }
    }
}

private struct V3CounterTile: View {
    let label: String
    let value: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 8.5))
                .foregroundColor(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .background(V3Palette.canvasWell)
        .cornerRadius(6)
        .overlay(
            RoundedRectangle(cornerRadius: 6)
                .stroke(Color.white.opacity(0.07), lineWidth: 0.7)
        )
    }
}

// MARK: - Step-2 Live 25cm Metal GPU 2D BEV Dual-Layer Occupancy Mini-Radar Card (Shadow / Advisory Only)

private struct V3BEV25cmMiniRadarCard: View {
    let previewRelay: V3PreviewLayerRelay
    let bev: V3BEV25cmSnapshot

    private var revDirLabel: String {
        switch bev.bestRevDir {
        case -1: return "↖左倒"
        case 1: return "↗右倒"
        default: return "↓直倒"
        }
    }

    private var ttcLabel: String {
        if bev.minTtcSec >= 90.0 { return "SAFE" }
        return String(format: "TTC %.1fs", bev.minTtcSec)
    }

    private var ttcColor: Color {
        if bev.minTtcSec < 1.5 { return .red }
        if bev.minTtcSec < 3.0 { return .orange }
        return .mint
    }

    private var depthShortBadge: String {
        bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
    }

    var body: some View {
        V3CardContainer(accent: .cyan.opacity(0.65)) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 5) {
                    Text("🧭 BEV V3.3 16m 3D-Voxel (48×64×8)")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.cyan)
                    Text("SHADOW")
                        .font(.system(size: 8, weight: .black, design: .monospaced))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(Color.purple.opacity(0.24))
                        .foregroundColor(.purple)
                        .cornerRadius(3)
                    if bev.bev3dVoxelActive {
                        Text("16m")
                            .font(.system(size: 8, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.cyan.opacity(0.22))
                            .foregroundColor(Color(red: 0.45, green: 0.88, blue: 1.0))
                            .cornerRadius(3)
                    }
                    if bev.minimapPriorActive {
                        Text("MAP")
                            .font(.system(size: 8, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.indigo.opacity(0.32))
                            .foregroundColor(Color(red: 0.72, green: 0.74, blue: 1.0))
                            .cornerRadius(3)
                    }
                    if bev.l5ContactLocked {
                        Text("L5")
                            .font(.system(size: 8, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.pink.opacity(0.28))
                            .foregroundColor(Color(red: 1.0, green: 0.35, blue: 0.88))
                            .cornerRadius(3)
                    }
                    if bev.corroboratedAebFlag {
                        Text("AEB")
                            .font(.system(size: 8, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.red.opacity(0.30))
                            .foregroundColor(.red)
                            .cornerRadius(3)
                    }
                    Text(ttcLabel)
                        .font(.system(size: 8, weight: .black, design: .monospaced))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(ttcColor.opacity(0.22))
                        .foregroundColor(ttcColor)
                        .cornerRadius(3)
                    if bev.wallPinZeroMotion {
                        Text("0.000m 鎖定")
                            .font(.system(size: 8, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.mint.opacity(0.20))
                            .foregroundColor(.mint)
                            .cornerRadius(3)
                    }
                    Spacer(minLength: 2)
                    Text(String(format: "GPU %.2fms", bev.bevGpuMs))
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(bev.bevGpuMs <= 0.80 ? .mint : .orange)
                }

                HStack(alignment: .top, spacing: 10) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 6)
                            .fill(Color(red: 0.035, green: 0.048, blue: 0.075))
                        V3LiveCALayerImageView(relay: previewRelay, channel: .bev25cm, pixelated: false)
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                    }
                    .frame(width: 122, height: 122)
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke((bev.frontStaticMax >= 0.45 || bev.minTtcSec < 1.5) ? Color.red.opacity(0.80) : Color.cyan.opacity(0.35), lineWidth: 1)
                    )

                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 6) {
                            V3CounterTile(
                                label: "前向最佳 Arc#\(bev.bestFwdArcIdx)",
                                value: String(format: "%.2fm", bev.bestFwdClearM),
                                tint: bev.bestFwdClearM >= 3.0 ? .cyan : (bev.bestFwdClearM >= 1.5 ? .yellow : .red)
                            )
                            V3CounterTile(
                                label: "倒車 \(revDirLabel)",
                                value: String(format: "%.2fm", bev.bestRevClearM),
                                tint: .mint
                            )
                        }
                        HStack(spacing: 6) {
                            V3CounterTile(
                                label: "左 / 右淨空",
                                value: String(format: "%.1f / %.1fm", bev.leftClearM, bev.rightClearM),
                                tint: .white
                            )
                            V3CounterTile(
                                label: "正前峰值 / 追蹤",
                                value: String(format: "%.0f%% · %dT", bev.frontStaticMax * 100.0, bev.tracks.count),
                                tint: bev.frontStaticMax >= 0.45 ? .red : (bev.tracks.isEmpty ? .green : .yellow)
                            )
                        }
                        HStack(spacing: 7) {
                            Text("■靜\(bev.staticCells)")
                                .foregroundColor(Color(red: 0.95, green: 0.30, blue: 0.30))
                            Text("■動\(bev.dynCells)")
                                .foregroundColor(.orange)
                            Text("■路\(bev.roadCells)")
                                .foregroundColor(.green)
                            if bev.farCells > 0 {
                                Text("■遠\(bev.farCells)")
                                    .foregroundColor(Color(red: 0.55, green: 0.85, blue: 1.0))
                            }
                            if bev.lowCurbCells > 0 {
                                Text("■緣\(bev.lowCurbCells)")
                                    .foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
                            }
                            if bev.overheadCells > 0 {
                                Text("■頂\(bev.overheadCells)")
                                    .foregroundColor(Color(red: 0.35, green: 0.85, blue: 1.0))
                            }
                            if bev.l5ContactCells > 0 {
                                Text("■碰\(bev.l5ContactCells)")
                                    .foregroundColor(Color(red: 1.0, green: 0.35, blue: 0.88))
                            }
                            if bev.minimapBldgCells > 0 {
                                Text("■圖\(bev.minimapBldgCells)")
                                    .foregroundColor(Color(red: 0.65, green: 0.66, blue: 1.0))
                            }
                            if bev.waterCells > 0 {
                                Text("■水\(bev.waterCells)")
                                    .foregroundColor(.blue)
                            }
                            Spacer(minLength: 2)
                            Text(String(format: "P%+.1f° %@%@", bev.pitchDeg, depthShortBadge, bev.predDwaBlockedArcs > 0 ? " ⚡P" : ""))
                                .foregroundColor(.secondary)
                        }
                        .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                }
            }
        }
    }
}
