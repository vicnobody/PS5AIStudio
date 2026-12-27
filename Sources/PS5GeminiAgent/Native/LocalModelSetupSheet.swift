import AppKit
import SwiftUI

/// Streamlined V3 Model & Web Console Center:
/// Covers V3 World Model (ANE CoreML), On-Demand Local MLX VLM (`local_d1/server.py`),
/// Minimal Core v0.1 Dual-Slot JS FSM, and LAN/Remote Web Console (`:8767` / `:8766`).
struct LocalModelSetupSheet: View {
    @ObservedObject var model: NativePS5StudioModel
    let onDismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerBar
            Divider().background(Color.white.opacity(0.12))

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    v3WorldModelSection
                    localVLMSection
                    remoteWebSection
                }
                .padding(.trailing, 4)
            }
            .frame(maxHeight: 480)

            footerBar
        }
        .padding(18)
        .frame(width: 620)
        .background(Color(red: 0.06, green: 0.08, blue: 0.13))
        .preferredColorScheme(.dark)
        .onAppear {
            model.refreshAvailableLocalMetaVLMs()
            model.refreshWorldModelEngineAvailability()
        }
    }

    private var headerBar: some View {
        HStack(spacing: 10) {
            Text("🧠")
                .font(.system(size: 24))
            VStack(alignment: .leading, spacing: 2) {
                Text("PS5 AI Studio — V3 世界模型與本地 VLM 設定")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundColor(.white)
                Text("精簡 V3 架構：ANE 世界模型 + Minimal Core v0.1 JS FSM + 按需本地 MLX 選單 VLM（0% 常駐 GPU）")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            Spacer()
        }
    }

    private var footerBar: some View {
        HStack {
            Spacer()
            Button("✅ 完成並關閉") {
                onDismiss()
            }
            .buttonStyle(.borderedProminent)
            .tint(.green)
        }
    }

    private var v3WorldModelSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("🧠 世界模型引擎 (V3.3 / V4.0 ANE CoreML + Minimal Core v0.1)", tint: model.activeWorldModelEngine == "v4" ? .purple : .mint)
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text(model.worldModelV3.modelVersionTag)
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.white)
                    Spacer()
                    Text(model.activeWorldModelEngine == "v4" ? "✅ V4.0 使用中" : "✅ V3.3 使用中")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(model.activeWorldModelEngine == "v4" ? .purple : .green)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background((model.activeWorldModelEngine == "v4" ? Color.purple : Color.green).opacity(0.16))
                        .cornerRadius(6)
                }

                HStack(spacing: 8) {
                    Text("引擎偏好：")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundColor(.secondary)
                    ZeroLeakSegmentedPicker(
                        selection: Binding<WorldModelEngineSelection>(
                            get: { model.worldModelEnginePreference },
                            set: { model.setWorldModelEngine($0) }
                        ),
                        options: [
                            .init(value: .auto, label: "自動"),
                            .init(value: .v3, label: "V3.3"),
                            .init(value: .v4, label: model.v4ModelAvailable ? "V4.0" : "V4(未裝)"),
                            .init(value: .v5, label: model.v5ModelAvailable ? "V5 JEPA" : "V5(未裝)")
                        ],
                        accent: model.activeWorldModelEngine == "v5" ? .cyan : (model.activeWorldModelEngine == "v4" ? .purple : .mint),
                        fontSize: 10.0,
                        verticalPadding: 3.0
                    )
                    .frame(maxWidth: 340)
                    Spacer()
                }

                if let fb = model.worldModelFallbackReason, !fb.isEmpty {
                    Text("⚠️ 請求引擎尚未就緒（\(fb)），已安全自動退回 \(model.worldModelV3.modelVersionTag)")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundColor(.orange)
                }

                HStack(spacing: 8) {
                    Text("V4.0 B1: \(model.v4ModelAvailable ? "✅" : "⏳未裝")")
                    Text("V4 B3: \(model.v4B3ModelAvailable ? "✅" : "—")")
                    Text("V5 JEPA: \(model.v5ModelAvailable ? "✅" : "⏳未裝")")
                    Text("audio8: \(model.worldModelV3.wmExpectsAudioFeat8 ? "✅" : "OFF")")
                    Text("space: \(model.activeLatentSpaceId)")
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(.secondary)

                Text("\(model.worldModelV3.statusSummary) • \(model.worldModelV3.computeUnitsLabel)")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.mint)
                    .lineLimit(2)
            }
            .padding(10)
            .background(Color.mint.opacity(0.08))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.mint.opacity(0.30)))
        }
    }

    private var localVLMSection: some View {
        let options: [String] = {
            var list = model.availableLocalMetaVLMs
            if model.isLocalMetaVLMEnabled && !list.contains(model.localMetaVLMModelID) {
                list.insert(model.localMetaVLMModelID, at: 0)
            }
            return list
        }()

        return VStack(alignment: .leading, spacing: 6) {
            sectionTitle("👁️ 按需本地 MLX VLM（地圖標記・賣車選單 • 127.0.0.1:8787）", tint: .cyan)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Picker("", selection: $model.localMetaVLMModelID) {
                        ForEach(options, id: \.self) { id in
                            Text(id).tag(id)
                        }
                        Text("關閉本地 VLM").tag("disabled")
                    }
                    .labelsHidden()
                    .frame(maxWidth: .infinity)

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
                        .foregroundColor(.cyan)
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
            .background(Color.cyan.opacity(0.08))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.28)))
        }
    }

    private var remoteWebSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("🌐 網頁控制台 (:8767) & 本機 API (:8766)", tint: .purple)
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("本機／區網 API：\(model.lanWebURL)（/help 完整文件）")
                        .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                    Text("網頁控制台：http://127.0.0.1:8767 • 公開手把 API：POST /api/control • FSM：POST /api/v3/fsm/*")
                        .font(.system(size: 10))
                        .foregroundColor(.secondary)
                }
                Spacer()
                Button("開啟網頁") {
                    if let url = URL(string: "http://127.0.0.1:8767") {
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

    private func sectionTitle(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .heavy))
            .foregroundColor(tint)
    }
}
