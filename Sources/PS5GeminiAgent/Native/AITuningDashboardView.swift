import AppKit
import SwiftUI

/// Dedicated AI Tuning & Debug Mission Panel for macOS Native Studio.
/// Displays AGY / User tuning goal, observations, proposed fixes (all REQUIRED before starting AI),
/// plus the full historical improvement trajectory.
struct AITuningDashboardView: View {
    @ObservedObject var model: NativePS5StudioModel
    @State private var archiveResultText: String = ""
    @State private var archiveStatus: String = "已驗證改善"
    @State private var historyFilter: String = "all" // "all" | "pass" | "fail"

    private let statusChoices = ["已驗證改善", "達標成功", "任務失敗", "改善中", "待觀察"]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                readinessHeader
                curriculumCard
                requiredFormCard
                archiveTrajectoryBar
                historyTrajectorySection
            }
            .padding(16)
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
    }

    private var readinessHeader: some View {
        let ready = model.tuningState.isReadyForAI
        return HStack(spacing: 12) {
            Image(systemName: ready ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                .font(.system(size: 22))
                .foregroundColor(ready ? .green : .orange)
            VStack(alignment: .leading, spacing: 3) {
                Text("🧪 AI 調適任務與改善軌跡（啟動 AI 必填）")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundColor(.white)
                if ready {
                    Text("✅ 必填欄位已齊備（發起者：\(model.tuningState.currentAuthor) • 更新：\(model.tuningState.updatedAt)）")
                        .font(.system(size: 11.5))
                        .foregroundColor(.green)
                } else {
                    Text("⚠️ 尚未完成必填欄位：\(model.tuningState.missingRequiredFields.joined(separator: "、"))（未填寫前無法啟動 AI）")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundColor(.orange)
                }
            }
            Spacer()
            Button("🔄 同步磁碟") {
                model.reloadAITuningFromDisk()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            if model.isRecordingProofVideo {
                Button("⏹ 停止佐證錄影 (\(model.proofRecordingElapsedSec)/\(model.proofRecordingMaxSec)s)") {
                    model.stopProofRecording()
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)
                .controlSize(.small)
            } else {
                Button("🎥 錄製 20s 佐證片") {
                    model.startProofRecording(durationSec: 20)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            if !model.isAIRunning {
                Button("▶ 儲存並啟動 AI") {
                    model.saveAITuning()
                    model.startAI()
                }
                .buttonStyle(.borderedProminent)
                .tint(ready ? .green : .gray)
                .disabled(!ready)
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(ready ? Color.green.opacity(0.10) : Color.orange.opacity(0.12))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(ready ? Color.green.opacity(0.45) : Color.orange.opacity(0.60), lineWidth: 1.2)
                )
        )
    }

    private var curriculumCard: some View {
        let lvl = model.tuningState.activeLevel
        let best = model.tuningState.bestTimeByLevel[lvl.rawValue]
        let lvlPass = model.tuningState.passCountByLevel[lvl.rawValue] ?? 0
        let lvlAttempt = model.tuningState.attemptCountByLevel[lvl.rawValue] ?? 0
        let lvlStreak = model.tuningState.streakByLevel[lvl.rawValue] ?? 0
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("🎓 漸進式課程訓練（從小目標開始，越快完成越好）")
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(.yellow)
                Spacer()
                Text("🔁 通過 \(lvlPass)/\(lvlAttempt) · 連勝 \(lvlStreak)/10")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill((lvlStreak >= 10 ? Color.green : Color.cyan).opacity(0.20)))
                    .foregroundColor(lvlStreak >= 10 ? .green : .cyan)
                if let best {
                    Text(String(format: "🏆 %@ 最佳：%.1fs", lvl.rawValue, best))
                        .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(Color.yellow.opacity(0.20)))
                        .foregroundColor(.yellow)
                }
                Text(String(format: "⏱ %.1fs / 限時 %.0fs", model.curriculumElapsedSec, model.tuningState.currentTimeoutSeconds))
                    .font(.system(size: 12, weight: .black, design: .monospaced))
                    .foregroundColor(model.curriculumElapsedSec <= lvl.targetSeconds ? .green : (model.curriculumElapsedSec < model.tuningState.currentTimeoutSeconds ? .orange : .red))
            }

            HStack(spacing: 8) {
                Text("⏳ 限時判定（秒）：")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundColor(.white.opacity(0.85))
                ForEach([15.0, 25.0, 45.0, 60.0, 95.0, 120.0], id: \.self) { sec in
                    Button("\(Int(sec))s") {
                        model.tuningState.currentTimeoutSeconds = sec
                        model.saveAITuning()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Int(model.tuningState.currentTimeoutSeconds) == Int(sec) ? .orange : Color(red: 0.14, green: 0.19, blue: 0.28))
                    .controlSize(.mini)
                }
                Spacer()
                Button("❌ 標記失敗並記錄") {
                    model.markCurrentCurriculumFailed()
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .controlSize(.mini)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(CurriculumLevel.allCases) { item in
                        let selected = item == lvl
                        Button(item.titleZh) {
                            model.selectCurriculumLevel(item, applyTemplate: true)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(selected ? .yellow : Color(red: 0.14, green: 0.19, blue: 0.28))
                        .foregroundColor(selected ? .black : .white)
                        .controlSize(.small)
                    }
                }
            }

            HStack(spacing: 10) {
                Text("🔒 動作空間：\(lvl.allowedControlsZh)")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundColor(.cyan)
                Spacer()
                Text(model.curriculumStatusText)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundColor(.white.opacity(0.88))
            }

            ProgressView(value: Double(model.curriculumProgressPct), total: 100.0)
                .tint(model.curriculumProgressPct >= 100 ? .green : .yellow)
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(Color.yellow.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(Color.yellow.opacity(0.35), lineWidth: 1)
                )
        )
    }

    private var requiredFormCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("📋 本次調適任務內容（AGY / 使用者共用）")
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(.cyan)
                Spacer()
                Picker("發起者", selection: $model.tuningState.currentAuthor) {
                    Text("🤖 AGY").tag("AGY")
                    Text("👤 使用者").tag("User")
                }
                .pickerStyle(.segmented)
                .frame(width: 150)

                Button("💾 儲存") {
                    model.saveAITuning()
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)

                Button("🧹 清空") {
                    model.clearCurrentAITuningFields()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            tuningField(
                label: "1. 調適任務目標",
                required: true,
                placeholder: "例如：驗證步行探索與上車安全閘切換穩定度...",
                text: $model.tuningState.currentGoal,
                minHeight: 54
            )

            tuningField(
                label: "2. 目前觀察 / 問題診斷",
                required: true,
                placeholder: "記錄目前在遊戲畫面、決策樹或 log 中觀察到的現象與根因...",
                text: $model.tuningState.currentObservation,
                minHeight: 68
            )

            tuningField(
                label: "3. 建議做法 / 本次修正",
                required: true,
                placeholder: "列出本次修改的邏輯、參數或驗證步驟...",
                text: $model.tuningState.currentProposedFix,
                minHeight: 74
            )

            Toggle("啟動 AI 時自動錄製 20 秒佐證影片（存於 logs/tuning_proofs/）", isOn: $model.autoRecordProofOnStartAI)
                .font(.system(size: 11.5))
                .foregroundColor(.white.opacity(0.85))
                .toggleStyle(.checkbox)

            if let proof = model.tuningState.currentProofVideoFilename, !proof.isEmpty {
                HStack(spacing: 8) {
                    Text("🎬 本輪已錄佐證影片：\(proof)")
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundColor(.green)
                    Button("▶ 播放證明影片") {
                        model.openProofVideo(proof)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }

            tuningField(
                label: "4. 預期驗證指標（選填）",
                required: false,
                placeholder: "例如：連續 3 分鐘無過場死鎖、誤開槍 0 次...",
                text: $model.tuningState.currentExpectedOutcome,
                minHeight: 42
            )
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(Color(red: 0.075, green: 0.106, blue: 0.173))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(Color.white.opacity(0.10), lineWidth: 1)
                )
        )
    }

    private func tuningField(
        label: String,
        required: Bool,
        placeholder: String,
        text: Binding<String>,
        minHeight: CGFloat
    ) -> some View {
        let isEmpty = text.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text(label)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                if required {
                    Text(isEmpty ? "* 必填（未填）" : "* 必填 ✓")
                        .font(.system(size: 10, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(isEmpty ? Color.red.opacity(0.25) : Color.green.opacity(0.22)))
                        .foregroundColor(isEmpty ? .red : .green)
                }
            }
            TextEditor(text: text)
                .font(.system(size: 12))
                .scrollContentBackground(.hidden)
                .padding(6)
                .frame(minHeight: minHeight, maxHeight: minHeight + 48)
                .background(
                    RoundedRectangle(cornerRadius: 8)
                        .fill(Color(red: 0.043, green: 0.063, blue: 0.106))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(required && isEmpty ? Color.red.opacity(0.70) : Color.white.opacity(0.14), lineWidth: 1)
                        )
                )
        }
    }

    private var archiveTrajectoryBar: some View {
        HStack(spacing: 8) {
            Text("📌 歸檔本次結果：")
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(.purple)
            TextField("簡述本次實測改善結果（例如：上車切換延遲降至 0.8s）", text: $archiveResultText)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 12))
            Picker("", selection: $archiveStatus) {
                ForEach(statusChoices, id: \.self) { s in
                    Text(s).tag(s)
                }
            }
            .labelsHidden()
            .frame(width: 115)
            Button("寫入軌跡") {
                model.recordAITuningTrajectory(
                    resultSummary: archiveResultText.isEmpty ? model.tuningState.currentExpectedOutcome : archiveResultText,
                    status: archiveStatus
                )
                archiveResultText = ""
            }
            .buttonStyle(.borderedProminent)
            .tint(.purple)
            .disabled(!model.tuningState.isReadyForAI)
        }
        .padding(11)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(Color.purple.opacity(0.10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.purple.opacity(0.35), lineWidth: 1)
                )
        )
    }

    private var historyTrajectorySection: some View {
        let filteredHistory: [AITuningEntry] = model.tuningState.history.filter { e in
            if historyFilter == "pass" { return e.status == "視覺審核通過" || e.status == "已驗證改善" || e.status == "達標成功" }
            if historyFilter == "fail" { return e.status == "視覺審核駁回" || e.status == "任務失敗" || e.status == "未改善" }
            return true
        }
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("📈 歷史成功與失敗軌跡")
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(.cyan)
                Text("✅ 成功 \(model.tuningState.passCount)")
                    .font(.system(size: 11, weight: .bold))
                    .padding(.horizontal, 7).padding(.vertical, 2)
                    .background(Capsule().fill(Color.green.opacity(0.22)))
                    .foregroundColor(.green)
                Text("❌ 失敗 \(model.tuningState.failCount)")
                    .font(.system(size: 11, weight: .bold))
                    .padding(.horizontal, 7).padding(.vertical, 2)
                    .background(Capsule().fill(Color.red.opacity(0.22)))
                    .foregroundColor(.red)
                Picker("", selection: $historyFilter) {
                    Text("全部").tag("all")
                    Text("✅ 成功組").tag("pass")
                    Text("❌ 失敗組").tag("fail")
                }
                .pickerStyle(.segmented)
                .frame(width: 210)
                Spacer()
                Text("logs/ai_tuning_state.json")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.secondary)
            }

            if filteredHistory.isEmpty {
                Text(historyFilter == "fail" ? "目前尚無失敗紀錄（超時或點擊「❌ 標記失敗」時將自動記錄失敗原因與佐證影片）。" : "尚無歷史紀錄。")
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
                    .padding(.vertical, 8)
            } else {
                ForEach(Array(filteredHistory.enumerated()), id: \.element.id) { idx, entry in
                    let isFail = (entry.status == "視覺審核駁回" || entry.status == "任務失敗" || entry.status == "未改善")
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text("#\(filteredHistory.count - idx)")
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Capsule().fill((isFail ? Color.red : Color.cyan).opacity(0.2)))
                                .foregroundColor(isFail ? .red : .cyan)
                            if let lvl = entry.curriculumLevel, !lvl.isEmpty {
                                Text(lvl)
                                    .font(.system(size: 10.5, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 6).padding(.vertical, 2)
                                    .background(Capsule().fill(Color.yellow.opacity(0.2)))
                                    .foregroundColor(.yellow)
                            }
                            Text(entry.author == "AGY" ? "🤖 AGY" : "👤 \(entry.author)")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundColor(.purple)
                            Text(entry.missionGoal)
                                .font(.system(size: 12.5, weight: .bold))
                                .foregroundColor(.white)
                                .lineLimit(2)
                            Spacer()
                            if let t = entry.completionTimeSec, t >= 0 {
                                Text(String(format: "⏱ %.1fs", t))
                                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(isFail ? .red : .green)
                            }
                            Text(entry.status)
                                .font(.system(size: 10.5, weight: .bold))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Capsule().fill(statusColor(entry.status).opacity(0.22)))
                                .foregroundColor(statusColor(entry.status))
                            Text(entry.timestamp)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                        Text("🔍 觀察：\(entry.observation)")
                            .font(.system(size: 11.5))
                            .foregroundColor(.white.opacity(0.85))
                        Text(isFail ? "🛠️ 當時做法：\(entry.proposedFix)" : "🛠️ 成功做法：\(entry.proposedFix)")
                            .font(.system(size: 11.5))
                            .foregroundColor(.white.opacity(0.85))
                        if !entry.resultSummary.isEmpty {
                            Text(isFail ? "❌ 失敗診斷：\(entry.resultSummary)" : "✅ 成功結果：\(entry.resultSummary)")
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundColor(isFail ? .red : .green)
                        }
                        if (entry.yoloSummary?.isEmpty == false)
                            || (entry.flowSummary?.isEmpty == false)
                            || (entry.vlmSummary?.isEmpty == false) {
                            VStack(alignment: .leading, spacing: 4) {
                                if let yolo = entry.yoloSummary, !yolo.isEmpty {
                                    Text("🎯 YOLO：\(yolo)")
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 7).padding(.vertical, 3)
                                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.cyan.opacity(0.14)))
                                        .foregroundColor(.cyan)
                                }
                                if let flow = entry.flowSummary, !flow.isEmpty {
                                    Text("🌊 光流：\(flow)")
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 7).padding(.vertical, 3)
                                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.blue.opacity(0.16)))
                                        .foregroundColor(Color(red: 0.58, green: 0.80, blue: 1.0))
                                }
                                if let vlm = entry.vlmSummary, !vlm.isEmpty {
                                    Text("👁️ VLM：\(vlm)")
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 7).padding(.vertical, 3)
                                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.purple.opacity(0.16)))
                                        .foregroundColor(Color(red: 0.85, green: 0.72, blue: 1.0))
                                }
                            }
                        }
                        if let evidenceName = entry.annotatedEvidenceFilename, !evidenceName.isEmpty,
                           let evidenceURL = AITuningStore.evidenceFileURL(projectDir: model.resolvedProjectDir(), filename: evidenceName),
                           let nsImg = NSImage(contentsOf: evidenceURL) {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack(spacing: 8) {
                                    Text("🖼️ YOLO+光流+VLM 驗證圖：\(evidenceName)")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(.yellow)
                                    Button("🔍 開啟原圖") {
                                        NSWorkspace.shared.open(evidenceURL)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                }
                                Button {
                                    NSWorkspace.shared.open(evidenceURL)
                                } label: {
                                    Image(nsImage: nsImg)
                                        .resizable()
                                        .aspectRatio(contentMode: .fit)
                                        .frame(maxWidth: 480, maxHeight: 280)
                                        .cornerRadius(8)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(Color.yellow.opacity(0.35), lineWidth: 1)
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        if let proof = entry.proofVideoFilename, !proof.isEmpty {
                            HStack(spacing: 8) {
                                Text("🎬 佐證影片：\(proof)")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                                Button("▶ 播放佐證影片") {
                                    model.openProofVideo(proof)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                        }
                    }
                    .padding(11)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(isFail ? Color.red.opacity(0.08) : Color(red: 0.075, green: 0.106, blue: 0.173))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10)
                                    .stroke(isFail ? Color.red.opacity(0.45) : Color.white.opacity(0.09), lineWidth: 1)
                            )
                    )
                }
            }
        }
    }

    private func statusColor(_ status: String) -> Color {
        switch status {
        case "視覺審核通過", "已驗證改善", "達標成功": return .green
        case "改善中", "待視覺審核": return .cyan
        case "視覺審核駁回", "任務失敗", "未改善": return .red
        default: return .orange
        }
    }
}
