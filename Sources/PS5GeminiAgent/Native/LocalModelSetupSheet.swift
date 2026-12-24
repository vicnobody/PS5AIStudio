import AppKit
import SwiftUI

/// Unified All-in-One Model & Interface Center:
/// Covers Perception (DepthAnythingV2 + YOLO11n), System 0 (Swift S0 + Causal Optimization),
/// System 1 (Local Jev d1-omni MLX), System 2 (Local Generative VLM Qwen2.5-VL),
/// System 3 (Cloud Fact-Checker & Rate Limit), and LAN/Remote Web Monitor.
struct LocalModelSetupSheet: View {
    @ObservedObject var model: NativePS5StudioModel
    let onDismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerBar
            Divider().background(Color.white.opacity(0.12))

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    moduleTogglesSection
                    perceptionSection
                    system0Section
                    system1JevSection
                    system2LocalVLMSection
                    system3CloudSection
                    remoteWebSection
                    installLogSection
                }
                .padding(.trailing, 4)
            }
            .frame(maxHeight: 540)

            footerBar
        }
        .padding(18)
        .frame(width: 680)
        .background(Color(red: 0.06, green: 0.08, blue: 0.13))
        .preferredColorScheme(.dark)
        .onAppear {
            model.refreshLocalModelStatus()
            model.refreshAvailableLocalMetaVLMs()
        }
    }

    // MARK: - Header & Footer

    private var headerBar: some View {
        HStack(spacing: 10) {
            Text("📦")
                .font(.system(size: 26))
            VStack(alignment: .leading, spacing: 2) {
                Text("PS5 AI Studio — 全系統模型與介面中心（S0 / S1 / S2 / S3）")
                    .font(.system(size: 15.5, weight: .bold))
                    .foregroundColor(.white)
                Text(
                    model.missingLocalModelCount == 0
                        ? "所有本機模型已就緒！可在此一站式管理感知、S0 因果優化、S1 Jev、S2 本地 VLM 與 S3 雲端。"
                        : "偵測到尚缺 \(model.missingLocalModelCount) 個本機模型，建議現在一鍵安裝。"
                )
                .font(.system(size: 11))
                .foregroundColor(.secondary)
            }
            Spacer()
        }
    }

    private var footerBar: some View {
        HStack {
            Button(model.missingLocalModelCount == 0 ? "關閉" : "稍後再裝") {
                onDismiss()
            }
            .buttonStyle(.bordered)

            Spacer()

            if model.missingLocalModelCount > 0 {
                Button(model.isLocalModelInstalling ? "下載安裝中..." : "⬇️ 一鍵全部下載安裝") {
                    model.installLocalModelTarget("all")
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .disabled(model.isLocalModelInstalling)
            } else {
                Button("✅ 全部就緒，返回主畫面") {
                    onDismiss()
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
            }
        }
    }

    // MARK: - Section 0: Per-Model & Per-Decision-Node Independent Toggles

    private var moduleTogglesSection: some View {
        let cols = [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)]
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                sectionTitle("🎛️ 各模型與決策點獨立開關（即時生效 • 支援單點隔離測試）", tint: .mint)
                Spacer()
                Button("全部開啟") {
                    model.applyModuleTogglePreset("all_on")
                }
                .buttonStyle(.bordered)
                .tint(.green)
                .controlSize(.mini)

                Button("純開車隔離") {
                    model.applyModuleTogglePreset("pure_driving")
                }
                .buttonStyle(.bordered)
                .tint(.cyan)
                .controlSize(.mini)

                Button("純步行隔離") {
                    model.applyModuleTogglePreset("pure_on_foot")
                }
                .buttonStyle(.bordered)
                .tint(.orange)
                .controlSize(.mini)

                Button("👁️ 純測 VLM") {
                    model.applyModuleTogglePreset("pure_vlm")
                }
                .buttonStyle(.bordered)
                .tint(.pink)
                .controlSize(.mini)

                Button("🎯 核心4狀態機") {
                    model.applyModuleTogglePreset("core_4fsm")
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .controlSize(.mini)

                Button("☁️ 純雲端") {
                    model.applyModuleTogglePreset("pure_cloud")
                }
                .buttonStyle(.bordered)
                .tint(.purple)
                .controlSize(.mini)
            }

            toggleGroupCard(title: "👁️ 感知模型（4 • 含合併 HUD+互動提示與音訊）", tint: .cyan, columns: cols) {
                moduleToggleCell("🎯 YOLO11n 物件偵測", keyPath: \.enableYOLO)
                moduleToggleCell("🛣️ DepthAnythingV2 深度", keyPath: \.enableDepthAnything)
                moduleToggleCell("❤️ 螢幕 HUD/通緝/中間提示", keyPath: \.enableOCRHudCV)
                moduleToggleCell("🔊 環境音訊（槍聲/警笛/人聲）", keyPath: \.enableAcousticClassifier)
            }

            toggleGroupCard(title: "🧠 決策大腦與顯示（5）", tint: .purple, columns: cols) {
                moduleToggleCell("⚡ Swift S0（60Hz）", keyPath: \.enableSwiftS0)
                moduleToggleCell("🤖 本地 S1 Jev（選狀態+微目標）", keyPath: \.enableLocalS1Jev)
                moduleToggleCell("👁️ 本地 VLM（純看圖描述）", keyPath: \.enableLocalS2VLM)
                moduleToggleCell("☁️ 雲端 S3 反思閉環", keyPath: \.enableCloudS3Auditor)
                moduleToggleCell("🌳 顯示決策樹 UI（可永久關閉）", keyPath: \.enableDecisionTreeUI)
                moduleToggleCell("🗺️ BEV 控制回饋（預設關閉）", keyPath: \.enableBEVFeedback)
                moduleToggleCell("🧠 世界模型新駕駛（Exp D+P2 1.3ms）", keyPath: \.enableWorldModelDriving)
            }

            toggleGroupCard(title: "🧭 S0 狀態機永久開關（6 • 關閉即從 Jev 選項移除）", tint: .orange, columns: cols) {
                moduleToggleCell("🚶 步行探索 (on_foot)", keyPath: \.enableFSMOnFoot)
                moduleToggleCell("🚗 駕駛控車 (driving)", keyPath: \.enableFSMDriving)
                moduleToggleCell("⚡ 互動／QTE (interact_qte)", keyPath: \.enableFSMInteractQTE)
                moduleToggleCell("📋 選單／過場靜音", keyPath: \.enableFSMMenuCutscene)
                moduleToggleCell("🔫 戰鬥交火 (combat)", keyPath: \.enableFSMCombat)
                moduleToggleCell("🚓 通緝逃逸 (wanted)", keyPath: \.enableFSMWantedEvasion)
            }

            toggleGroupCard(title: "🚦 安全保護閘（5）", tint: .yellow, columns: cols) {
                moduleToggleCell("🔓 P1 QTE / 點火反射", keyPath: \.enableP1QTE)
                moduleToggleCell("🐕 卡死看門狗脫困", keyPath: \.enableWatchdogUnstuck)
                moduleToggleCell("🔒 載具安全閘（防誤射）", keyPath: \.enableVehicleSafetyGate)
                moduleToggleCell("🎬 選單／過場保護閘", keyPath: \.enableMenuCutsceneGate)
                moduleToggleCell("🚗 自動靠近上車循環", keyPath: \.enableAutoBoardVehicle)
            }
        }
    }

    private func toggleGroupCard<Content: View>(
        title: String,
        tint: Color,
        columns: [GridItem],
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(tint)
            LazyVGrid(columns: columns, alignment: .leading, spacing: 6) {
                content()
            }
        }
        .padding(9)
        .background(Color.white.opacity(0.04))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(tint.opacity(0.22)))
    }

    private func moduleToggleCell(_ label: String, keyPath: WritableKeyPath<ModuleToggleConfig, Bool>) -> some View {
        let binding = Binding<Bool>(
            get: { model.moduleToggles[keyPath: keyPath] },
            set: { newValue in
                model.moduleToggles[keyPath: keyPath] = newValue
                model.saveModuleToggles()
            }
        )
        return Toggle(isOn: binding) {
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(binding.wrappedValue ? .white : .secondary)
                .lineLimit(1)
        }
        .toggleStyle(.switch)
        .controlSize(.mini)
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(binding.wrappedValue ? Color.green.opacity(0.09) : Color.white.opacity(0.02))
        )
    }

    // MARK: - Section 1: Perception (ANE CoreML)

    private var perceptionSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("👁️ 感知層（Apple Neural Engine CoreML）", tint: .cyan)
            setupItemRow(
                icon: "🛣️",
                title: "DepthAnythingV2 Small (CoreML ANE)",
                subtitle: "即時 3D 道路深度熱力圖與前方障礙閃避（~50 MB）",
                installed: model.isDepthModelInstalled,
                ready: model.isDepthModelLoaded,
                target: "depth"
            )
            setupItemRow(
                icon: "🎯",
                title: "YOLO11n 80 類物件偵測 (CoreML ANE)",
                subtitle: "車輛、行人、交通工具與右上角 HUD 偵測（~6 MB）",
                installed: model.isYoloModelInstalled,
                ready: model.isYoloModelLoaded,
                target: "yolo"
            )
        }
    }

    // MARK: - Section 2: System 0 (Swift S0 + Causal Optimization)

    private var system0Section: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("⚡ System 0（60Hz 極速反射 • Swift S0 • 自動設導航）", tint: .yellow)
            HStack(spacing: 10) {
                Text("🚀")
                    .font(.system(size: 18))
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Swift System 0 + 離線因果評測優化（s0_swift_model.json）")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.white)
                    Text(model.causalEvalStatus)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.mint)
                        .lineLimit(1)
                }
                Spacer()
                Button(model.isRunningCausalEval ? "優化中..." : "🔬 因果優化") {
                    model.runOfflineCausalOptimization(openReportWhenDone: true)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(model.isRunningCausalEval)

                Button("📊 報告") {
                    model.openCausalEvalReport()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            .padding(10)
            .background(Color.white.opacity(0.05))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.yellow.opacity(0.25)))
        }
    }

    // MARK: - Section 3: System 1 (Local Jev MLX)

    private var system1JevSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("⚡ System 1（本地 10Hz Jev L1→L2 決策樹 • MLX）", tint: .indigo)
            HStack(spacing: 10) {
                Text("⚡")
                    .font(.system(size: 18))
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("本地 Jev 路由腦")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.white)
                        Picker("", selection: $model.selectedLocalModelID) {
                            Text("8-bit (~750MB 推薦)").tag("LiquidAI/d1-omni-600M-MLX-8bit")
                            Text("d1-2B 4-bit (~1.2GB 進階)").tag("LiquidAI/d1-2B-MLX-4bit")
                            Text("fp16 (~1.2GB 高精度)").tag("LiquidAI/d1-omni-600M-MLX-fp16")
                        }
                        .labelsHidden()
                        .frame(width: 185)
                        .disabled(model.isLocalModelInstalling)
                    }
                    Text("自動載入 CL（PS5主選單 / GTA6 全領域）與 L1→L2 追問子樹")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }
                Spacer()
                statusPill(installed: model.isLocalModelInstalled, ready: model.isLocalModelServerOnline, readyLabel: "運行中")
                Button("🔄 重啟") {
                    model.restartLocalJevManually()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                Button(model.isLocalModelInstalled ? "重裝" : "安裝") {
                    model.installLocalModelTarget("jev")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(model.isLocalModelInstalling)
            }
            .padding(10)
            .background(Color.white.opacity(0.05))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.indigo.opacity(0.32)))
        }
    }

    // MARK: - Section 4: System 2 (Local Generative VLM)

    private var system2LocalVLMSection: some View {
        let options: [String] = {
            var list = model.availableLocalMetaVLMs
            if model.isLocalMetaVLMEnabled && !list.contains(model.localMetaVLMModelID) {
                list.insert(model.localMetaVLMModelID, at: 0)
            }
            return list
        }()

        return VStack(alignment: .leading, spacing: 6) {
            sectionTitle("🧠 System 2（本地生成式 VLM • 紫色 4 合 1 戰術圖 • $0 雲端）", tint: .mint)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("🧠")
                        .font(.system(size: 18))
                        .frame(width: 24)
                    Picker("", selection: $model.localMetaVLMModelID) {
                        ForEach(options, id: \.self) { id in
                            Text(id).tag(id)
                        }
                        Text("關閉本地 VLM").tag("disabled")
                    }
                    .labelsHidden()
                    .frame(maxWidth: .infinity)

                    Picker("", selection: $model.localMetaVLMIntervalSeconds) {
                        Text("3s").tag(3.0)
                        Text("5s").tag(5.0)
                        Text("8s").tag(8.0)
                        Text("10s").tag(10.0)
                    }
                    .labelsHidden()
                    .frame(width: 62)

                    Button {
                        model.refreshAvailableLocalMetaVLMs()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("重新掃描本機 HuggingFace 快取中的 MLX VLM")
                }

                HStack(spacing: 8) {
                    Text("狀態：\(model.localMetaVLMStatus)")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.mint)
                    if model.localMetaLatencyMs > 0 {
                        Text("(\(Int(model.localMetaLatencyMs.rounded()))ms)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                }
                if !model.localMetaObservation.isEmpty {
                    Text("最新觀察：\(model.localMetaObservation)")
                        .font(.system(size: 10.5))
                        .foregroundColor(.white.opacity(0.88))
                        .lineLimit(2)
                }
            }
            .padding(10)
            .background(Color.mint.opacity(0.08))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.mint.opacity(0.32)))
        }
    }

    // MARK: - Section 5: System 3 (Engine Preset & Cloud Auditor)

    private var system3CloudSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("☁️ System 3（執行模式與雲端 6 題糾錯審計）", tint: .blue)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("執行模式：")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.white)
                    Picker("", selection: Binding(
                        get: { model.enginePreset },
                        set: { model.applyEnginePreset($0) }
                    )) {
                        ForEach(StudioEnginePreset.allCases) { preset in
                            Text(preset.displayNameZh).tag(preset)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 240)

                    Spacer()

                    Text("雲端上限：")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                    Picker("", selection: $model.cloudMinIntervalSeconds) {
                        Text("5s").tag(5.0)
                        Text("10s").tag(10.0)
                        Text("15s").tag(15.0)
                        Text("30s").tag(30.0)
                        Text("60s").tag(60.0)
                    }
                    .labelsHidden()
                    .frame(width: 64)
                    .disabled(!model.enginePreset.allowsCloud)
                }

                if !model.lastCloudAuditSummary.isEmpty {
                    Text(model.lastCloudAuditSummary)
                        .font(.system(size: 10.5))
                        .foregroundColor(.cyan)
                        .lineLimit(2)
                }

                Divider().background(Color.white.opacity(0.10))

                HStack(spacing: 8) {
                    Text("🧠 V3 世界模型 (8.199M · 5.45ms)")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.mint)
                    Text("\(model.worldModelV22.statusSummary) • \(model.worldModelV22.computeUnitsLabel)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                    Spacer()
                    if model.enginePreset != .localWorldModelV2 {
                        Button("切換並載入 V3") {
                            model.applyEnginePreset(.localWorldModelV2)
                        }
                        .buttonStyle(.bordered)
                        .tint(.mint)
                        .controlSize(.mini)
                    } else {
                        Text("✅ V3 模式使用中")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.green)
                    }
                }
            }
            .padding(10)
            .background(Color.blue.opacity(0.08))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.blue.opacity(0.28)))
        }
    }

    // MARK: - Section 6: LAN & Remote Web Dashboard

    private var remoteWebSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("🌐 網頁儀表板（區網 & 外網 HTTPS Tunnel）", tint: .purple)
            HStack(spacing: 8) {
                Text("🌐")
                    .font(.system(size: 18))
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 2) {
                    Text("本機／區網即時儀表板：\(model.lanWebURL)")
                        .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                    Text("外網連線使用 cloudflared tunnel --url http://127.0.0.1:8766 即可在手機／外網瀏覽")
                        .font(.system(size: 10))
                        .foregroundColor(.secondary)
                }
                Spacer()
                Button("開啟網頁") {
                    if let url = URL(string: model.lanWebURL) {
                        NSWorkspace.shared.open(url)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            .padding(10)
            .background(Color.purple.opacity(0.08))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.purple.opacity(0.28)))
        }
    }

    // MARK: - Install Log & Reusable Helpers

    @ViewBuilder
    private var installLogSection: some View {
        if !model.localModelInstallLog.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("安裝進度日誌")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    if model.isLocalModelInstalling {
                        ProgressView()
                            .controlSize(.small)
                    }
                }
                ScrollView {
                    Text(model.localModelInstallLog)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.white.opacity(0.88))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 95)
                .padding(8)
                .background(Color.black.opacity(0.5))
                .cornerRadius(6)
            }
        }
    }

    private func sectionTitle(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .heavy))
            .foregroundColor(tint)
    }

    private func setupItemRow(
        icon: String,
        title: String,
        subtitle: String,
        installed: Bool,
        ready: Bool,
        target: String
    ) -> some View {
        HStack(spacing: 10) {
            Text(icon)
                .font(.system(size: 18))
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                Text(subtitle)
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
            }
            Spacer()
            statusPill(installed: installed, ready: ready, readyLabel: "ANE 就緒")
            Button(installed ? "重裝" : "安裝") {
                model.installLocalModelTarget(target)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(model.isLocalModelInstalling)
        }
        .padding(10)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.08)))
    }

    private func statusPill(installed: Bool, ready: Bool, readyLabel: String) -> some View {
        let text = ready ? "🟢 \(readyLabel)" : (installed ? "🟡 已安裝" : "🔴 未安裝")
        let color: Color = ready ? .green : (installed ? .yellow : .red)
        return Text(text)
            .font(.system(size: 10.5, weight: .bold))
            .foregroundColor(color)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(0.14))
            .cornerRadius(6)
    }
}
