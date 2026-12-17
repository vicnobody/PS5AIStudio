import AVFoundation
import AppKit
import SwiftUI

@MainActor
public final class NativeStudioWindowController {
    private var window: NSWindow?
    private let model: NativePS5StudioModel

    public init(apiKey: String?, initialGoal: String?) {
        self.model = NativePS5StudioModel(apiKey: apiKey, initialGoal: initialGoal)
    }

    public func runAppLoop() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        let rootView = NativeStudioView(model: model)
        let hostingController = NSHostingController(rootView: rootView)

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1480, height: 940),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.minSize = NSSize(width: 1060, height: 680)
        win.title = "PS5 AI Studio • Native libchiaki 60 FPS + AI Gameplay Studio"
        win.contentViewController = hostingController
        win.center()
        win.makeKeyAndOrderFront(nil)
        win.backgroundColor = NSColor(red: 0.043, green: 0.059, blue: 0.090, alpha: 1.0)
        self.window = win

        app.activate(ignoringOtherApps: true)

        NotificationCenter.default.addObserver(
            forName: NSWindow.willCloseNotification,
            object: win,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.model.disconnect()
                NSApplication.shared.terminate(nil)
            }
        }

        model.connect()
        app.run()
    }
}

/// Zero-copy GPU-backed AVSampleBufferDisplayLayer NSView for 60 FPS low-latency PS5 video.
private struct HardwareVideoLayerView: NSViewRepresentable {
    let decoder: H264HardwareDecoder

    func makeNSView(context: Context) -> VideoContainerNSView {
        let view = VideoContainerNSView()
        decoder.attachDisplayLayer(view.displayLayer)
        return view
    }

    func updateNSView(_ nsView: VideoContainerNSView, context: Context) {
        decoder.attachDisplayLayer(nsView.displayLayer)
    }
}

private final class VideoContainerNSView: NSView {
    let displayLayer = AVSampleBufferDisplayLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.cgColor
        displayLayer.videoGravity = .resizeAspect
        displayLayer.backgroundColor = NSColor.black.cgColor
        layer?.addSublayer(displayLayer)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        displayLayer.frame = bounds
        CATransaction.commit()
    }
}

public struct NativeStudioView: View {
    @ObservedObject var model: NativePS5StudioModel
    @State private var isSidebarVisible: Bool = true
    @State private var isActionsExpanded: Bool = true
    @State private var studioMode: Int = 1 // 0 = 精簡, 1 = Debug, 2 = 訓練模式

    public init(model: NativePS5StudioModel) {
        self.model = model
    }

    public var body: some View {
        VStack(spacing: 0) {
            topBar
            Divider().background(Color.white.opacity(0.12))

            HStack(spacing: 0) {
                ZStack {
                    // Keep HardwareVideoLayerView (AVSampleBufferDisplayLayer) mounted permanently
                    // so switching between Play / Debug / Training Mode is instant with ZERO black screen!
                    leftStage
                        .opacity(studioMode == 1 ? 0 : 1)
                        .allowsHitTesting(studioMode != 1)
                        .overlay(
                            RoundedRectangle(cornerRadius: 0)
                                .stroke(model.isRecordingEpisode ? Color.red : (model.isHumanTakingOver ? Color.green : Color.clear),
                                        lineWidth: model.isRecordingEpisode ? 4 : 2)
                                .allowsHitTesting(false)
                        )

                    if studioMode == 1 {
                        JevDebugInspectorSheet(
                            model: model,
                            onExport: { _ = model.exportJevDebugToTmp() },
                            onClose: { studioMode = 0 }
                        )
                    }
                }
                if studioMode == 2 {
                    Divider().background(Color.white.opacity(0.14))
                    trainingSidebar
                        .frame(width: 450)
                        .transition(.move(edge: .trailing))
                } else if isSidebarVisible {
                    Divider().background(Color.white.opacity(0.12))
                    rightSidebar
                        .frame(width: 370)
                        .transition(.move(edge: .trailing))
                }
            }

            Divider().background(Color.white.opacity(0.14))
            bottomUnifiedInputBar
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .preferredColorScheme(.dark)
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            HStack(spacing: 6) {
                Circle()
                    .fill(model.isAIRunning ? Color.red : (model.isConnected ? Color.green : Color.orange))
                    .frame(width: 9, height: 9)
                Text("PS5 AI STUDIO")
                    .font(.system(size: 13, weight: .bold))
            }

            if !model.lanWebURL.isEmpty {
                Button(action: {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.lanWebURL, forType: .string)
                    model.statusMessage = "已複製區網網址：\(model.lanWebURL)"
                }) {
                    Text("🌐 \(model.lanWebURL.replacingOccurrences(of: "http://", with: ""))")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.cyan.opacity(0.14))
                        .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .help("點擊複製區網網頁遙控網址（同 Wi-Fi 手機/電腦皆可開啟）")
            }

            TextField("PS5 IP", text: $model.hostIP)
                .textFieldStyle(.roundedBorder)
                .frame(width: 112)
                .disabled(model.isConnected)

            Picker("解析度", selection: Binding(
                get: { model.resolutionPreset },
                set: { model.applyResolutionChange($0) }
            )) {
                Text("540p").tag(2)
                Text("720p").tag(3)
            }
            .labelsHidden()
            .frame(width: 66)

            if model.isConnected {
                Button("中斷") { model.disconnect() }
            } else {
                Button(model.isConnecting ? "喚醒連線中..." : "⚡ 連線 PS5") { model.connect(autoWake: true) }
                    .disabled(model.isConnecting)
            }

            Divider().frame(height: 18)

            statPill("串流", "\(model.videoResolution) • \(model.streamFPS)fps", color: .cyan)
            statPill("AI", String(format: "%.1f fps", model.aiActionFPS), color: model.aiActionFPS >= 15 ? .green : .yellow)
            if model.isWatchdogUnstuckActive {
                statPill("WATCHDOG", "⚠️ 脫困中", color: .red)
            }

            Spacer(minLength: 6)

            Toggle(isOn: $model.isLiveControl) {
                Text(model.isLiveControl ? "LIVE" : "DRY")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(model.isLiveControl ? .red : .orange)
            }
            .toggleStyle(.switch)
            .fixedSize()

            if model.isAIRunning {
                Button("■ 停止 AI") { model.stopAI() }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
            } else {
                Button("▶ 開始 AI") { model.startAI() }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)
            }

            Picker("", selection: $studioMode) {
                Text("🎮 精簡").tag(0)
                Text("🔍 Debug").tag(1)
                Text("🎓 訓練模式").tag(2)
            }
            .pickerStyle(.segmented)
            .frame(width: 245)

            Button(isSidebarVisible ? "收折 ❯" : "❮ 展開") {
                withAnimation(.easeInOut(duration: 0.18)) {
                    isSidebarVisible.toggle()
                }
            }
            .font(.system(size: 11.5, weight: .semibold))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color(red: 0.071, green: 0.094, blue: 0.149))
    }

    // MARK: - 🎓 Training Mode Workbench (Physical DualSense + Folder Picker + Title Save + Episodes)

    private var trainingSidebar: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("🎓 訓練模式（30 FPS • LeRobot 相容）")
                    .font(.system(size: 14, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                if model.isRecordingEpisode {
                    Text("⏺ \(String(format: "%.1fs", model.recordingDurationSeconds)) • \(model.recordingFrameCount)幀")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.red)
                        .foregroundColor(.white)
                        .cornerRadius(5)
                }
            }

            // 1. Physical DualSense Status Card
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(model.physicalControllerConnected ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                    Text(model.physicalControllerConnected
                         ? "🎮 已連接實體手把：\(model.physicalControllerName)"
                         : "⚠️ 尚未偵測到實體手把（請以 USB-C/藍牙連 Mac）")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundColor(model.physicalControllerConnected ? .green : .orange)
                    Spacer()
                    if model.isHumanTakingOver {
                        Text("接管中")
                            .font(.system(size: 10, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.green)
                            .foregroundColor(.black)
                            .cornerRadius(4)
                    }
                }
                Text(String(format: "L=(%+.2f,%+.2f) R=(%+.2f,%+.2f) 鍵=%@",
                            model.leftStickX, model.leftStickY, model.rightStickX, model.rightStickY,
                            model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+")))
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
            .padding(9)
            .background(Color.white.opacity(0.05))
            .cornerRadius(8)

            // 2. Dataset Folder Picker Card
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("📁 儲存資料夾")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    Button("選擇資料夾...") { model.chooseDatasetsDirectory() }
                        .font(.system(size: 11))
                    Button("📂 Finder") { model.openDatasetsInFinder() }
                        .font(.system(size: 11))
                }
                Text(model.datasetsDirectoryPath)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(2)
                    .truncationMode(.middle)
            }
            .padding(9)
            .background(Color.white.opacity(0.05))
            .cornerRadius(8)

            // 3. Record / Stop & Auto-Takeover DAgger Toggle
            VStack(alignment: .leading, spacing: 7) {
                if model.isRecordingEpisode {
                    Button(action: { model.stopTrainingRecording() }) {
                        Label("⏹ 停止並輸入標題儲存", systemImage: "stop.circle.fill")
                            .font(.system(size: 13, weight: .bold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 5)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                } else {
                    Button(action: { model.startTrainingRecording(autoTriggered: false) }) {
                        Label("⏺ 開始錄製訓練片段（或按手把 Share 鍵）", systemImage: "record.circle")
                            .font(.system(size: 12.5, weight: .bold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 5)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)
                    .disabled(model.pendingRecording != nil)
                }

                Toggle(isOn: $model.autoRecordOnTakeover) {
                    Text("⚡ 按下實體手把時自動接管並開始錄製（DAgger）")
                        .font(.system(size: 11.5))
                }
                .toggleStyle(.switch)

                if !model.trainingStatusMessage.isEmpty {
                    Text(model.trainingStatusMessage)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.yellow)
                }
            }
            .padding(9)
            .background(Color.white.opacity(0.05))
            .cornerRadius(8)

            // 4. Post-Recording Title Input & Save Card
            if let pending = model.pendingRecording {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("✏️ 輸入錄影標題並儲存")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundColor(.green)
                        Spacer()
                        Text("\(pending.frameCount) 幀 • \(String(format: "%.1fs", pending.durationSeconds))")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundColor(.white)
                    }

                    TextField("輸入標題（如：市區開車左轉、搶車開鎖...）", text: $model.pendingTitleDraft)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 13))
                        .onSubmit { model.savePendingRecording() }

                    Picker("分類", selection: $model.pendingCategoryDraft) {
                        Text("🚗開車").tag("driving")
                        Text("🚶走路").tag("on_foot")
                        Text("🔓開鎖").tag("cracking")
                        Text("🚁飛行").tag("flying")
                        Text("⚔️戰鬥").tag("combat")
                        Text("🎮綜合").tag("general")
                    }
                    .pickerStyle(.segmented)

                    HStack(spacing: 8) {
                        Button(action: { model.savePendingRecording() }) {
                            Label("💾 儲存到資料夾", systemImage: "checkmark.circle.fill")
                                .font(.system(size: 12.5, weight: .bold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)

                        Button("🗑️ 捨棄") { model.discardPendingRecording() }
                            .buttonStyle(.bordered)
                    }
                }
                .padding(11)
                .background(Color.green.opacity(0.14))
                .cornerRadius(9)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.green, lineWidth: 1.5))
            }

            // 5. Saved Episodes Library
            let totalFrames = model.savedEpisodes.reduce(0) { $0 + $1.frameCount }
            HStack {
                Text("📚 已儲存資料（\(model.savedEpisodes.count) 段 • 共 \(totalFrames) 幀）")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.orange)
                Spacer()
                Button("🔄") { model.reloadSavedEpisodes() }
                    .font(.system(size: 11))
            }

            if model.savedEpisodes.isEmpty {
                VStack(spacing: 5) {
                    Text("此資料夾尚無錄製片段")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(.secondary)
                    Text("接上 PS5 手把後按「⏺ 開始錄製」或直接推搖桿（自動錄製），錄完輸入標題即可保存！")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding()
                .background(Color.white.opacity(0.03))
                .cornerRadius(8)
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(model.savedEpisodes) { ep in
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 5) {
                                        Text(ep.title)
                                            .font(.system(size: 12.5, weight: .bold))
                                            .foregroundColor(.white)
                                            .lineLimit(1)
                                        Text(ep.category)
                                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 1)
                                            .background(Color.orange.opacity(0.25))
                                            .foregroundColor(.orange)
                                            .cornerRadius(4)
                                    }
                                    Text("\(ep.frameCount) 幀 • \(String(format: "%.1fs", ep.durationSeconds)) • 人工介入 \(ep.interventionFrames) 幀")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }
                                Spacer()
                                Button("📂") {
                                    NSWorkspace.shared.open(URL(fileURLWithPath: ep.folderPath))
                                }
                                .buttonStyle(.borderless)
                                Button("🗑️") {
                                    model.deleteSavedEpisode(ep)
                                }
                                .buttonStyle(.borderless)
                            }
                            .padding(8)
                            .background(Color.white.opacity(0.05))
                            .cornerRadius(7)
                        }
                    }
                }
            }
        }
        .padding(12)
        .background(Color(red: 0.055, green: 0.075, blue: 0.115))
    }

    private func statPill(_ label: String, _ value: String, color: Color) -> some View {
        HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 11))
                .foregroundColor(.secondary)
            Text(value)
                .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                .foregroundColor(color)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Color.black.opacity(0.35))
        .cornerRadius(6)
    }

    private var leftStage: some View {
        VStack(spacing: 0) {
            ZStack {
                HardwareVideoLayerView(decoder: model.decoder)

                if !model.isConnected {
                    VStack(spacing: 10) {
                        ProgressView()
                        Text(model.isConnecting ? "正在透過 libchiaki 直連 PS5（零拷貝 GPU 60 FPS）..." : "等待 PS5 串流畫面")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundColor(.secondary)
                        Text("提示：PS5 同一時間只允許一個 Remote Play 連線，請勿同時開啟 chiaki-ng")
                            .font(.system(size: 12))
                            .foregroundColor(.orange.opacity(0.85))
                    }
                    .padding(20)
                    .background(Color.black.opacity(0.75))
                    .cornerRadius(12)
                }

                // Top-left live resolution + FPS badge overlay
                VStack {
                    HStack {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(model.isConnected ? Color.green : Color.orange)
                                .frame(width: 7, height: 7)
                            Text("\(model.videoResolution) • \(model.streamFPS) FPS • \(model.currentSkill.name)")
                                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color.black.opacity(0.62))
                        .cornerRadius(99)
                        Spacer()
                    }
                    .padding(12)

                    Spacer()

                    // Active keys overlay + Watchdog banner
                    VStack(alignment: .leading, spacing: 6) {
                        if model.isWatchdogUnstuckActive {
                            Text("🚨 \(model.watchdogMessage)")
                                .font(.system(size: 12.5, weight: .bold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(Color.orange.opacity(0.92))
                                .foregroundColor(.black)
                                .cornerRadius(8)
                        }
                        HStack {
                            ForEach(Array(model.activeKeys).sorted(), id: \.self) { key in
                                Text("🎮 \(key)")
                                    .font(.system(size: 12, weight: .bold))
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 4)
                                    .background(Color.blue.opacity(0.88))
                                    .foregroundColor(.white)
                                    .cornerRadius(6)
                            }
                            Spacer()
                        }
                    }
                    .padding(12)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider().background(Color.white.opacity(0.12))

            // DualSense Controller (with Hold-and-Drag L/R Analog Sticks + L2/R2) + Jev Probability Bar
            HStack(spacing: 14) {
                DualSenseControllerView(
                    activeKeys: model.activeKeys,
                    leftX: model.leftStickX,
                    leftY: model.leftStickY,
                    rightX: model.rightStickX,
                    rightY: model.rightStickY,
                    onPress: { key in model.pressManual(key) },
                    onLeftStickDrag: { x, y, active in model.setManualLeftStick(x: x, y: y, active: active) },
                    onRightStickDrag: { x, y, active in model.setManualRightStick(x: x, y: y, active: active) }
                )

                jevProbabilityCard
            }
            .padding(12)
            .background(Color(red: 0.071, green: 0.094, blue: 0.149))
        }
    }

    private var jevProbabilityCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("⚡ JEV 認知（必含三題）＋ 自由擴充動態題庫")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(.secondary)
                Spacer()
                if let jev = model.lastJev {
                    Text("⛽ \(jev.throttleChoice) • 🛞 \(jev.steerChoice) • 🚧 \(jev.obstacleChoice)\(jev.analogOutput.corneringCapped ? " [過彎限速]" : "")")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundColor(jev.obstacleChoice == "clear" ? .cyan : .orange)
                }
            }

            if let jev = model.lastJev {
                // Core 3-column Jev Cognition Cards (ALWAYS present): 認知狀況 | 動作意圖 | 預期收益
                HStack(spacing: 6) {
                    jevCognitionBox(
                        title: "🧠 認知狀況",
                        answer: jev.situationLabel,
                        score: jev.situationConfidence,
                        tint: .cyan
                    )
                    jevCognitionBox(
                        title: "🎯 動作意圖",
                        answer: jev.intentLabel,
                        score: jev.intentConfidence,
                        tint: .blue
                    )
                    jevCognitionBox(
                        title: "📈 預期收益",
                        answer: jev.expectedBenefitLabel,
                        score: jev.expectedBenefitConfidence,
                        tint: .green
                    )
                }

                // Unconstrained Dynamic Google Meta-Agent Jev Questions (3–10 wrapping grid!)
                if !jev.dynamicAnswers.isEmpty {
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 4) {
                        ForEach(jev.dynamicAnswers, id: \.name) { da in
                            HStack(spacing: 4) {
                                Text(da.labelZh)
                                    .font(.system(size: 9.5, weight: .bold))
                                    .foregroundColor(.purple)
                                    .lineLimit(1)
                                Text(da.choice)
                                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                                Text("\(Int((da.confidence * 100).rounded()))%")
                                    .font(.system(size: 9, design: .monospaced))
                                    .foregroundColor(.cyan)
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(Color.purple.opacity(0.16))
                            .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.purple.opacity(0.35)))
                            .cornerRadius(5)
                        }
                    }
                }
            } else {
                Text("按下「▶ 開始 AI 玩遊戲」後，這裡會即時顯示快／慢迴圈狀態、必含三題（認知狀況・動作意圖・預期收益）與 Google Meta-Agent 自由發想的所有動態題答案。")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, minHeight: 138, alignment: .topLeading)
        .background(Color.black.opacity(0.32))
        .cornerRadius(10)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.08)))
    }

    private func loopBadge(icon: String, metric: String, detail: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text(icon)
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(tint)
                Spacer(minLength: 2)
                Text(metric)
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.9))
                    .lineLimit(1)
            }
            Text(detail)
                .font(.system(size: 9.5))
                .foregroundColor(.secondary)
                .lineLimit(1)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tint.opacity(0.10))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(tint.opacity(0.32)))
        .cornerRadius(6)
    }

    private func jevCognitionBox(title: String, answer: String, score: Double, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(tint)
                Spacer()
                Text("\(Int((score * 100).rounded()))%")
                    .font(.system(size: 10.5, weight: .heavy, design: .monospaced))
                    .foregroundColor(tint)
            }
            Text(answer)
                .font(.system(size: 11.5, weight: .bold))
                .foregroundColor(.white)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.12))
                    Capsule()
                        .fill(tint)
                        .frame(width: max(3, geo.size.width * CGFloat(min(1, max(0, score)))))
                }
            }
            .frame(height: 4)
        }
        .padding(7)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tint.opacity(0.10))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(tint.opacity(0.35)))
    }

    private func mergedTopProbs(jev: JevDecisionMetadata) -> [(String, Double)] {
        var list: [(String, Double)] = []
        for (k, v) in jev.moveProbabilities where k != "none" {
            list.append((k.replacingOccurrences(of: "move_", with: "↕ "), v))
        }
        for (k, v) in jev.buttonProbabilities where k != "none" {
            list.append((k, v))
        }
        return Array(list.sorted { $0.1 > $1.1 }.prefix(6))
    }

    // MARK: - Right Sidebar: 4-Tier Goals + AI Proposal + Collapsible Actions

    private var rightSidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            // 0. Compact AI Engine Controls + Live 3-Loop & ANE Telemetry
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Picker("Skill", selection: Binding(
                        get: { model.selectedSkillID },
                        set: { model.selectSkill($0) }
                    )) {
                        ForEach(model.availableSkills) { skill in
                            Text("🎮 \(skill.name)").tag(skill.id)
                        }
                    }
                    .labelsHidden()

                    Picker("", selection: $model.paceSeconds) {
                        Text("50 FPS").tag(0.02)
                        Text("30 FPS").tag(0.033)
                        Text("20 FPS").tag(0.05)
                        Text("10 FPS").tag(0.10)
                        Text("4 FPS").tag(0.25)
                    }
                    .labelsHidden()
                    .frame(width: 78)
                }

                HStack(spacing: 6) {
                    Picker("", selection: $model.model) {
                        Text("☁️ Gemini 動作巨集 (推薦)").tag("gemini-macro-2.5-flash")
                        Text("🤖 本地 ACT 30Hz (5ms)").tag("local-act-30hz")
                        Text("🏎️ HSV+PID + d1 ($0)").tag("local-hsv-pid-60fps")
                        Text("⚡ d1-omni 4-bit ($0)").tag("local-d1-omni-600m")
                        Text("☁️ gemini-decision-1").tag("gemini-decision-1")
                        Text("☁️ gemini-3.5-flash").tag("gemini-3.5-flash-lite")
                    }
                    .labelsHidden()

                    Toggle(isOn: $model.isMetaAgentEnabled) {
                        Text("🧠Meta")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(model.isMetaAgentEnabled ? .purple : .secondary)
                    }
                    .toggleStyle(.checkbox)

                    Picker("", selection: $model.metaAgentIntervalSeconds) {
                        Text("1s").tag(1.0)
                        Text("2s").tag(2.0)
                        Text("5s").tag(5.0)
                    }
                    .labelsHidden()
                    .frame(width: 52)
                    .disabled(!model.isMetaAgentEnabled)
                }

                // Layer 0 QTE Reflex Preemption Banner (flashes whenever □ mash / L,R lockpick / Key Cloner takes over!)
                if model.isQTEActive {
                    HStack(spacing: 8) {
                        Text(model.qteStatusText)
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.white)
                        Spacer()
                        Text("60Hz 接管")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.black.opacity(0.35))
                            .foregroundColor(.yellow)
                            .cornerRadius(4)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.red.opacity(0.85))
                    .cornerRadius(7)
                }

                // Live 3-Loop Stacked Monitors
                VStack(spacing: 4) {
                    loopBadge(
                        icon: "⚡ 快迴圈",
                        metric: String(format: "%.1f FPS • %dms", model.aiActionFPS, model.fastLoopLatencyMs),
                        detail: model.fastLoopSummary,
                        tint: .green
                    )
                    loopBadge(
                        icon: "👁️ 慢迴圈",
                        metric: model.slowLoopLatencyMs > 0 ? String(format: "%.1f FPS • %dms • %d題", model.slowLoopFPS, model.slowLoopLatencyMs, model.slowLoopQuestionCount) : "待命",
                        detail: model.slowLoopSummary,
                        tint: .cyan
                    )
                    loopBadge(
                        icon: "🧠 Meta",
                        metric: !model.isMetaAgentEnabled
                            ? "已關閉"
                            : (model.metaAgentCallCount > 0 ? "#\(model.metaAgentCallCount) • \(model.metaAgentLastLatencyMs)ms • +\(model.activeDynamicQuestions.count)題" : "就緒"),
                        detail: !model.isMetaAgentEnabled
                            ? "純本地執行（已停止雲端 Meta / 定期策略請求）"
                            : (model.lastMetaHandling.isEmpty ? "策略：\(model.metaAgentSpeedPolicy)" : "\(model.lastMetaHandling) [\(model.metaAgentSpeedPolicy)]"),
                        tint: model.isMetaAgentEnabled ? .purple : .gray
                    )
                }

                // Compact ANE 3D Depth + Token & Cost Telemetry
                HStack(spacing: 6) {
                    if model.lastANE.depthAvailable {
                        statPill("3D", String(format: "L%d/C%d/R%d", Int(model.lastANE.depthLeftOpen * 100), Int(model.lastANE.depthCenterOpen * 100), Int(model.lastANE.depthRightOpen * 100)), color: model.lastANE.frontCollisionRisk ? .red : .mint)
                    }
                    statPill("變化", String(format: "%.1f%%", model.currentPixelDiff * 100), color: model.stuckLowDiffSeconds >= 0.8 ? .orange : .green)
                    statPill("費用", String(format: "$%.5f", model.stats.estimatedCostUSD), color: .green)
                    Spacer()
                    Button("歸零") { model.resetStats() }
                        .font(.system(size: 10.5))
                }
            }
            .padding(10)
            .background(Color(red: 0.055, green: 0.075, blue: 0.12))

            Divider().background(Color.white.opacity(0.12))

            // 1. 4-Tier Goal Hierarchy Panel
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("🎯 四層目標與即時指令")
                        .font(.system(size: 12.5, weight: .bold))
                    Spacer()
                    Button(model.isRequestingAdvice ? "思考中..." : "💡 立即思考") {
                        model.requestAIAdvice()
                    }
                    .font(.system(size: 11, weight: .semibold))
                    .disabled(model.isRequestingAdvice || !model.isConnected)
                }

                // Tier 1: Long-Term Goal (User)
                VStack(alignment: .leading, spacing: 3) {
                    Text("1. 長期目標（使用者）")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(.cyan)
                    TextField("輸入長期目標...", text: $model.longTermGoal)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12))
                        .onChange(of: model.longTermGoal) { _, _ in
                            model.notifyGoalEdited()
                        }
                }

                // Tier 2: Short-Term Goal (User)
                VStack(alignment: .leading, spacing: 3) {
                    Text("2. 短期目標（使用者 • 不可違反）")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(.green)
                    TextField("輸入短期目標...", text: $model.shortTermGoal)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12))
                        .onChange(of: model.shortTermGoal) { _, _ in
                            model.notifyGoalEdited()
                        }
                }

                // Tier 3: Micro-Goal (Agent Thinking, auto-executed, obeys Short-Term Goal)
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text("3. 超短期目標（Agent Thinking 自動執行）")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.purple)
                        Spacer()
                        if model.isRequestingAdvice {
                            ProgressView().controlSize(.mini)
                        }
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        Text(model.microGoal)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundColor(.primary)
                        if !model.microThought.isEmpty {
                            Text(model.microThought)
                                .font(.system(size: 11))
                                .foregroundColor(.secondary)
                        }
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.purple.opacity(0.14))
                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.purple.opacity(0.4)))
                    .cornerRadius(7)
                }
            }
            .padding(11)
            .background(Color(red: 0.071, green: 0.094, blue: 0.149))

            Divider().background(Color.white.opacity(0.1))

            // 2. Human-in-the-Loop AI Proposal Card (ONLY for Long/Short goal changes)
            if let proposal = model.pendingProposal {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("💡 AI 目標變更提案（待您核准）")
                            .font(.system(size: 11.5, weight: .bold))
                            .foregroundColor(.yellow)
                        Spacer()
                        Text(proposal.timestamp)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    Text("觀察：\(proposal.observation)")
                        .font(.system(size: 11.5))
                        .foregroundColor(.secondary)
                    if let shortProp = proposal.proposedShortTermGoal {
                        Text("建議短期目標 → \(shortProp)")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.green)
                    }
                    if let longProp = proposal.proposedLongTermGoal {
                        Text("建議長期目標 → \(longProp)")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.cyan)
                    }

                    HStack(spacing: 8) {
                        Button("✓ 核准套用") {
                            model.approveProposal()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                        .font(.system(size: 11.5, weight: .bold))

                        Button("✕ 維持我的規劃") {
                            model.dismissProposal()
                        }
                        .font(.system(size: 11.5))
                    }
                }
                .padding(10)
                .background(Color.yellow.opacity(0.11))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.yellow.opacity(0.45)))
                .cornerRadius(8)
                .padding(.horizontal, 10)
                .padding(.top, 8)
            }

            if let err = model.errorMessage {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("⚠️ 錯誤訊息")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.red)
                        Spacer()
                        Button("📋 複製錯誤") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(err, forType: .string)
                        }
                        .font(.system(size: 10.5, weight: .semibold))
                        .buttonStyle(.bordered)
                    }
                    Text(err)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundColor(Color(red: 1.0, green: 0.78, blue: 0.78))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(9)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.red.opacity(0.18))
                .cornerRadius(8)
                .padding(.horizontal, 10)
                .padding(.top, 8)
            }

            // 3. Tier 4: Collapsible Immediate Actions Stream
            Button(action: {
                withAnimation(.easeInOut(duration: 0.16)) {
                    isActionsExpanded.toggle()
                }
            }) {
                HStack {
                    Text(isActionsExpanded ? "▼ 4. 即時動作（按鍵指令流）" : "▶ 4. 即時動作（已摺疊）")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.primary)
                    Spacer()
                    Text("\(model.stats.requests) 步")
                        .font(.system(size: 11.5))
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isActionsExpanded {
                ScrollView {
                    LazyVStack(spacing: 7) {
                        if model.decisions.isEmpty {
                            Text("點擊上方「▶ 開始 AI 玩遊戲」，AI 會依「長期 > 短期 > 超短期 > 動作」自動遊玩。")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.top, 20)
                                .padding(.horizontal, 10)
                        } else {
                            ForEach(model.decisions, id: \.step) { ev in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text("#\(ev.step) • \(ev.timestamp)")
                                            .font(.system(size: 10.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                        Text(ev.isLive ? "LIVE" : "DRY")
                                            .font(.system(size: 9.5, weight: .bold))
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 1)
                                            .background(ev.isLive ? Color.red.opacity(0.25) : Color.orange.opacity(0.25))
                                            .foregroundColor(ev.isLive ? .red : .orange)
                                            .cornerRadius(99)
                                        Spacer()
                                        Text("\(ev.totalTokens) tok • \(ev.latencyMs)ms")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }

                                    HStack(spacing: 5) {
                                        if ev.keys.isEmpty {
                                            Text("wait")
                                                .font(.system(size: 11, weight: .bold))
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 2)
                                                .background(Color.gray.opacity(0.25))
                                                .cornerRadius(99)
                                        } else {
                                            ForEach(ev.keys, id: \.self) { k in
                                                Text(k)
                                                    .font(.system(size: 11, weight: .bold))
                                                    .padding(.horizontal, 7)
                                                    .padding(.vertical, 2)
                                                    .background(Color.blue.opacity(0.28))
                                                    .foregroundColor(.cyan)
                                                    .cornerRadius(99)
                                            }
                                        }
                                        Text(String(format: "%.2fs", ev.duration))
                                            .font(.system(size: 10.5))
                                            .foregroundColor(.secondary)
                                        Spacer()
                                        Text(String(format: "+$%.6f", ev.stepCostUSD))
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.green)
                                    }

                                    Text(ev.observation)
                                        .font(.system(size: 11.5))
                                        .foregroundColor(.primary)
                                }
                                .padding(9)
                                .background(Color.white.opacity(0.05))
                                .cornerRadius(8)
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07)))
                            }
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.bottom, 10)
                }
            } else {
                Spacer()
            }
        }
        .background(Color(red: 0.06, green: 0.08, blue: 0.125))
    }

    // MARK: - Bottom Unified Input Bar

    private var bottomUnifiedInputBar: some View {
        HStack(spacing: 10) {
            Text("💬 指令輸入")
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(.secondary)

            TextField("直接輸入新的短期目標（開頭加「長期：」改長期目標），送出後立即思考...", text: $model.chatDraft)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 13))
                .onSubmit {
                    model.submitChatInstruction()
                }

            Button("送出並立即思考") {
                model.submitChatInstruction()
            }
            .buttonStyle(.borderedProminent)
            .tint(.blue)
            .font(.system(size: 12, weight: .semibold))
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(Color(red: 0.071, green: 0.094, blue: 0.149))
    }
}

private struct JevDebugInspectorSheet: View {
    @ObservedObject var model: NativePS5StudioModel
    let onExport: () -> Void
    let onClose: () -> Void
    @State private var mainTab: Int = 0
    @State private var forceTabMode: Bool = false
    @State private var selectedID: UUID? = nil
    @State private var followLatest: Bool = true
    @State private var selectedJevTab: Int = 0
    @State private var copiedNotice: Bool = false

    private var activeSnapshot: JevDebugSnapshot? {
        if !followLatest, let id = selectedID, let found = model.debugHistory.first(where: { $0.id == id }) {
            return found
        }
        return model.debugHistory.first
    }

    var body: some View {
        GeometryReader { containerGeo in
            let availW = containerGeo.size.width
            // 3-Tier Automatic Responsive Layout:
            // - Wide (>= 960px & !forceTabMode): All-in-One Live Dashboard (16:9 Video + 16:9 3D + Driving + OCR/Objects + Local&Cloud Jev + Timeline)
            // - Medium (680..<960px or forceTabMode): Auto 4-Tab Mode
            // - Compact (< 680px): Priority-Filtered Mode (Priority 1: 16:9 Video, Priority 2: Driving/QTE, Priority 3: OCR & Top Objects)
            let isCompact = availW < 680
            let useTabs = !isCompact && (availW < 960 || forceTabMode)

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(isCompact ? "🔍 Debug（優先模式）" : "🔍 全系統視覺化 Debug Studio（自動比例 • 不變形）")
                            .font(.system(size: isCompact ? 13 : 14.5, weight: .bold))
                            .lineLimit(1)
                        Text("🎮 \(model.currentDecisionSource)")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.green)
                            .lineLimit(1)
                    }
                    Spacer()
                    if !isCompact {
                        Text("本地 Jev：\(model.localJevHealthStatus)")
                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.08))
                            .cornerRadius(6)
                        Button(model.isRecoveringLocalJev ? "⏳ 修復中..." : "🔄 重啟 Jev") {
                            model.restartLocalJevManually()
                        }
                        .disabled(model.isRecoveringLocalJev)
                        if availW >= 960 {
                            Button(forceTabMode ? "🧩 全展開總覽" : "📑 歷史分頁") {
                                forceTabMode.toggle()
                            }
                            .font(.system(size: 11, weight: .semibold))
                        }
                    }
                    if let s = activeSnapshot, !isCompact {
                        Button(copiedNotice ? "✓ 已複製" : "📋 複製") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(s.rawResponseJSON, forType: .string)
                            copiedNotice = true
                        }
                        Button("💾 匯出") { onExport() }
                    }
                    Button("精簡") { onClose() }
                        .keyboardShortcut(.cancelAction)
                }

                if isCompact {
                    // TIER 3: Priority-Filtered Compact Mode (renders P1 -> P2 -> P3 cleanly without distortion)
                    ScrollView {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("📐 視窗較小：自動優先渲染（16:9 拆解畫面 → 駕駛控制 → OCR/物件；拉大視窗自動展開 3D 與本地/雲端 Jev）")
                                .font(.system(size: 10.5))
                                .foregroundColor(.secondary)
                            annotatedFrameCard
                            drivingControlCard
                            ocrAndObjectsSection(stacked: true)
                        }
                    }
                } else if useTabs {
                    // TIER 2: Auto 4-Tab Mode (Medium window or user requested historical split-pane tabs)
                    Picker("Debug 檢視", selection: $mainTab) {
                        Text("🎛️ 綜合決策 & 3D").tag(0)
                        Text("⚡ 本地 Jev (\(model.localJevDebugHistory.count))").tag(1)
                        Text("☁️ 雲端 API (\(model.cloudDebugHistory.count))").tag(2)
                        Text("📜 全系統時間軸 (\(model.unifiedTimeline.count))").tag(3)
                    }
                    .pickerStyle(.segmented)

                    if mainTab == 0 {
                        liveOverviewTab(showAllInOneExtras: false)
                    } else if mainTab == 1 {
                        debugSplitPane(
                            items: model.localJevDebugHistory,
                            emptyHint: "尚無本地 Jev (M4 MLX 127.0.0.1:8787) 請求紀錄。"
                        )
                    } else if mainTab == 2 {
                        debugSplitPane(
                            items: model.cloudDebugHistory,
                            emptyHint: "尚無雲端 API（Cloud Jev / Google Meta-Agent）請求紀錄。"
                        )
                    } else {
                        unifiedTimelineTab
                    }
                } else {
                    // TIER 1: Wide Unified All-in-One Live Dashboard (NO tab switching required!)
                    liveOverviewTab(showAllInOneExtras: true)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(red: 0.055, green: 0.075, blue: 0.115))
            .preferredColorScheme(.dark)
        }
    }

    private func liveOverviewTab(showAllInOneExtras: Bool) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                // PRIORITY 1: SIDE-BY-SIDE STRICT 16:9 VISUALIZED PERCEPTION (ZERO DISTORTION!)
                HStack(alignment: .top, spacing: 10) {
                    annotatedFrameCard
                    depthHeatmapCard
                }

                // PRIORITY 2: VISUALIZED DRIVING CONTROL GAUGE + CRISP OCR & DETECTED OBJECT LIST
                drivingControlCard
                ocrAndObjectsSection(stacked: false)

                // PRIORITY 3 (Wide All-in-One): LIVE SIDE-BY-SIDE LOCAL JEV + CLOUD API INSPECTOR!
                if showAllInOneExtras {
                    HStack(alignment: .top, spacing: 10) {
                        liveSnapshotCard(
                            title: "⚡ 本地 Jev 即時輸出 (\(model.localJevDebugHistory.count))",
                            snapshot: model.localJevDebugHistory.first,
                            emptyText: "等待本地 d1-omni-600M (127.0.0.1:8787) 回傳...",
                            tint: .green
                        )
                        liveSnapshotCard(
                            title: "☁️ 雲端 API / Meta 即時輸出 (\(model.cloudDebugHistory.count))",
                            snapshot: model.cloudDebugHistory.first,
                            emptyText: model.isMetaAgentEnabled ? "等待 Google Cloud API / Meta-Agent 回傳..." : "🧠 Meta 已關閉（純本地運行中）",
                            tint: .purple
                        )
                    }

                    // PRIORITY 4 (Wide All-in-One): LIVE UNIFIED TIMELINE FEED
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("📜 全系統即時時間軸（最新 10 筆）")
                                .font(.system(size: 12, weight: .bold))
                                .foregroundColor(.cyan)
                            Spacer()
                            Button("展開完整歷史 ❯") {
                                mainTab = 3
                                forceTabMode = true
                            }
                            .font(.system(size: 10.5))
                        }
                        if model.unifiedTimeline.isEmpty {
                            Text("尚無決策事件")
                                .font(.system(size: 11))
                                .foregroundColor(.secondary)
                        } else {
                            VStack(alignment: .leading, spacing: 3) {
                                ForEach(model.unifiedTimeline.prefix(10)) { ev in
                                    HStack(spacing: 8) {
                                        Text(ev.timestamp)
                                            .font(.system(size: 10.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                            .frame(width: 60, alignment: .leading)
                                        Text(ev.source)
                                            .font(.system(size: 10.5, weight: .bold))
                                            .foregroundColor(.cyan)
                                            .frame(width: 104, alignment: .leading)
                                        Text(ev.detail)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundColor(.white)
                                            .lineLimit(1)
                                        Spacer()
                                        if ev.latencyMs > 0 {
                                            Text("\(ev.latencyMs)ms")
                                                .font(.system(size: 10, design: .monospaced))
                                                .foregroundColor(.orange)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .padding(10)
                    .background(Color.white.opacity(0.05))
                    .cornerRadius(8)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.28)))
                }
            }
        }
    }

    /// Strict 16:9 Live 50 FPS Annotated PS5 Frame (scales smoothly with window, ZERO distortion!)
    private var annotatedFrameCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("👁️ 即時拆解畫面 50 FPS 16:9（橘=車 • 綠=人 • 黃=POI • 青=ROI）")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer()
                Text("CV:\(model.lastANE.cvMode) • YOLO \(model.lastANE.objectLatencyMs)ms")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(.purple)
            }
            ZStack {
                Color.black
                TimelineView(.periodic(from: .now, by: 0.10)) { _ in
                    GeometryReader { geo in
                        ZStack(alignment: .topLeading) {
                            if let cg = model.decoder.latestCGImage() {
                                Image(nsImage: NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height)))
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: geo.size.width, height: geo.size.height)
                                    .clipped()
                            }

                            // Horizon Roll Line
                            if model.lastANE.horizonDetected {
                                Rectangle()
                                    .fill(Color.cyan.opacity(0.45))
                                    .frame(width: geo.size.width, height: 1.5)
                                    .rotationEffect(.degrees(model.lastANE.horizonAngleDeg))
                                    .offset(y: geo.size.height * 0.44)
                            }

                            // Dynamic Attention ROI cyan rectangle
                            let roi = model.currentAttentionROI.resolved(forScene: model.lastJev?.sceneState ?? "driving", promptDetected: false).normalizedRect
                            Rectangle()
                                .stroke(Color.cyan, style: StrokeStyle(lineWidth: 1.8, dash: [5, 3]))
                                .frame(width: geo.size.width * roi.width, height: geo.size.height * roi.height)
                                .offset(x: geo.size.width * roi.origin.x, y: geo.size.height * roi.origin.y)

                            // GTA 6 resting protagonist target line (x = 0.42)
                            Rectangle()
                                .fill(Color.yellow.opacity(0.35))
                                .frame(width: 1, height: geo.size.height)
                                .offset(x: geo.size.width * 0.42)

                            // Vision Attention Saliency POIs
                            ForEach(model.lastANE.saliencyPOIs.prefix(3)) { poi in
                                Rectangle()
                                    .stroke(Color.yellow.opacity(0.85), style: StrokeStyle(lineWidth: 1.3, dash: [3, 2]))
                                    .frame(width: max(8, geo.size.width * poi.w), height: max(8, geo.size.height * poi.h))
                                    .offset(x: geo.size.width * poi.x, y: geo.size.height * poi.y)
                            }

                            // YOLO11n CoreML Detected Objects
                            ForEach(model.lastANE.detectedObjects.prefix(8)) { obj in
                                let boxColor: Color = obj.isVehicle ? .orange : (obj.label == "person" ? .green : .mint)
                                ZStack(alignment: .topLeading) {
                                    Rectangle()
                                        .stroke(boxColor, lineWidth: 2.2)
                                    Text("\(obj.label) \(Int(obj.confidence * 100))% \(obj.distanceTag)")
                                        .font(.system(size: 11.5, weight: .heavy, design: .monospaced))
                                        .foregroundColor(.black)
                                        .padding(.horizontal, 4)
                                        .padding(.vertical, 1)
                                        .background(boxColor.opacity(0.95))
                                        .cornerRadius(3)
                                }
                                .frame(width: max(16, geo.size.width * obj.w), height: max(16, geo.size.height * obj.h))
                                .offset(x: geo.size.width * obj.x, y: geo.size.height * obj.y)
                            }

                            // Detected Character Bounding Box
                            if model.lastANE.characterDetected && model.lastANE.characterBoxW > 0 {
                                Rectangle()
                                    .stroke(Color.green, lineWidth: 2)
                                    .frame(width: geo.size.width * model.lastANE.characterBoxW, height: geo.size.height * model.lastANE.characterBoxH)
                                    .offset(x: geo.size.width * model.lastANE.characterBoxX, y: geo.size.height * model.lastANE.characterBoxY)
                            }
                        }
                    }
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.45)))
        }
        .frame(maxWidth: .infinity)
    }

    /// Strict 16:9 Live DepthAnythingV2 3D Heatmap (ZERO distortion!)
    private var depthHeatmapCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("🛣️ DepthAnythingV2 3D 熱力圖 16:9（紅黃=近 • 深藍=遠）")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.mint)
                    .lineLimit(1)
                Spacer()
                Text("\(model.lastANE.depthLatencyMs)ms")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            ZStack {
                Color.black
                GeometryReader { geo in
                    ZStack {
                        if let hm = model.anePerceptor.latestDepthHeatmap() {
                            Image(nsImage: NSImage(cgImage: hm, size: NSSize(width: hm.width, height: hm.height)))
                                .resizable()
                                .interpolation(.medium)
                                .aspectRatio(contentMode: .fill)
                                .frame(width: geo.size.width, height: geo.size.height)
                                .clipped()
                        } else {
                            Text("等待 M4 ANE DepthAnythingV2 深度圖...")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                        }

                        // 3-Zone Road Band Overlay (L / C / R openness %)
                        HStack(spacing: 2) {
                            depthZoneOverlay("左 L", model.lastANE.depthLeftOpen, danger: false)
                            depthZoneOverlay("中 C", model.lastANE.depthCenterOpen, danger: model.lastANE.frontCollisionRisk)
                            depthZoneOverlay("右 R", model.lastANE.depthRightOpen, danger: false)
                        }
                        .frame(width: geo.size.width * 0.84, height: geo.size.height * 0.42)
                        .offset(y: geo.size.height * 0.14)
                    }
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(model.lastANE.frontCollisionRisk ? Color.red : Color.mint.opacity(0.5), lineWidth: model.lastANE.frontCollisionRisk ? 2 : 1))
        }
        .frame(maxWidth: .infinity)
    }

    private func ocrAndObjectsSection(stacked: Bool) -> some View {
        // Icon / QTE Visual Sensor Card + Live Virtual DualSense Controller (replaces removed OCR card!)
        let sensorAndPadCard = VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("🎮 即時手把 (L/R 角度與壓下) & 圖示感測")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.yellow)
                Spacer()
                if model.isQTEActive {
                    Text("⚡ QTE: \(model.activeQTEType)")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.red.opacity(0.85))
                        .foregroundColor(.white)
                        .cornerRadius(4)
                }
            }
            HStack(spacing: 10) {
                DualSenseControllerView(
                    activeKeys: model.activeKeys,
                    leftX: model.leftStickX,
                    leftY: model.leftStickY,
                    rightX: model.rightStickX,
                    rightY: model.rightStickY,
                    onPress: { key in model.pressManual(key) },
                    onLeftStickDrag: { x, y, active in model.setManualLeftStick(x: x, y: y, active: active) },
                    onRightStickDrag: { x, y, active in model.setManualRightStick(x: x, y: y, active: active) }
                )
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(format: "🔴 鎖環紅光: %.2f%%", model.lastDirectCV.redGlowRatio * 100))
                        .foregroundColor(model.lastDirectCV.redGlowRatio >= 0.005 ? .red : .white)
                    Text(String(format: "🟪 □方塊脈衝: %.2f%%", model.lastDirectCV.squarePinkRatio * 100))
                        .foregroundColor(model.lastDirectCV.squarePinkRatio >= 0.022 ? .pink : .white)
                    Text(String(format: "🌤️ 天空占比: %d%%", Int(model.lastDirectCV.skyRatio * 100)))
                    Text("⏱️ 慢動作去飽和: \(model.lastDirectCV.isSlowMoDesaturated ? "是" : "否")")
                        .foregroundColor(model.lastDirectCV.isSlowMoDesaturated ? .orange : .secondary)
                    Text("🚨 警燈警報: \(model.lastDirectCV.policeAlert ? "有" : "無")")
                        .foregroundColor(model.lastDirectCV.policeAlert ? .red : .secondary)
                }
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.yellow.opacity(0.35)))

        let objCard = VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("📦 偵測物件清單（\(model.lastANE.detectedObjects.count) 個 • CV: \(model.lastANE.cvMode)）")
                    .font(.system(size: 12.5, weight: .bold))
                    .foregroundColor(.orange)
                Spacer()
                Text("YOLO \(model.lastANE.objectLatencyMs)ms")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            if model.lastANE.detectedObjects.isEmpty {
                Text("目前未偵測到明確物件（人／車／標誌）")
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(model.lastANE.detectedObjects.prefix(stacked ? 4 : 8).enumerated()), id: \.offset) { idx, obj in
                        let badgeColor: Color = obj.isVehicle ? .orange : (obj.label == "person" ? .green : .mint)
                        HStack(spacing: 6) {
                            Text("#\(idx + 1) \(obj.label)")
                                .font(.system(size: 12.5, weight: .bold, design: .monospaced))
                                .foregroundColor(.black)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(badgeColor)
                                .cornerRadius(4)
                            Text("\(Int(obj.confidence * 100))% • \(obj.zone)區 • \(obj.distanceTag) (\(obj.depthOpenPct)%)")
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundColor(.white)
                            Spacer()
                            Text("[\(Int(obj.x*100)),\(Int(obj.y*100)),\(Int(obj.x2*100)),\(Int(obj.y2*100))]")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                    }
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.orange.opacity(0.35)))

        return Group {
            if stacked {
                VStack(spacing: 8) { sensorAndPadCard; objCard }
            } else {
                HStack(alignment: .top, spacing: 10) { sensorAndPadCard; objCard }
            }
        }
    }

    private func liveSnapshotCard(title: String, snapshot: JevDebugSnapshot?, emptyText: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(tint)
                Spacer()
                if let s = snapshot {
                    Text("#\(s.step) • \(s.questionCount)題 • \(s.latencyMs)ms")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(s.latencyMs <= 1200 ? .green : .orange)
                }
            }
            if let s = snapshot {
                if let nsImage = NSImage(data: s.inputImageJPEG) {
                    Image(nsImage: nsImage)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity, maxHeight: 150)
                        .background(Color.black)
                        .cornerRadius(6)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("📥 Input Prompt:")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text(s.inputPromptText)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.white.opacity(0.92))
                            .textSelection(.enabled)
                        Divider().background(Color.white.opacity(0.1))
                        Text("📤 Output JSON:")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text(s.rawResponseJSON.prefix(900))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(tint.opacity(0.95))
                            .textSelection(.enabled)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 155)
            } else {
                Text(emptyText)
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, minHeight: 80, alignment: .center)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(tint.opacity(0.35)))
    }

    private var drivingControlCard: some View {
        // 2. VISUALIZED DRIVING CONTROL GAUGE (Steering Bar + R2/L2 Pedals + Exact Formula)
        VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Text("🏎️ 即時駕駛／移動控制視覺化")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.cyan)
                        Spacer()
                        Text(model.lastTxSummary)
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundColor(.white)
                    }

                    Text(model.drivingControlExplanation)
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundColor(.yellow)

                    HStack(spacing: 14) {
                        // Visual Steering Gauge (-100% Left <-> 0 <-> +100% Right)
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text("◀ 左轉")
                                Spacer()
                                Text("方向盤 LX = \(Int((Double(model.lastAppliedLX) / 320.0).rounded()))%")
                                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                    .foregroundColor(.cyan)
                                Spacer()
                                Text("右轉 ▶")
                            }
                            .font(.system(size: 9.5))
                            .foregroundColor(.secondary)

                            GeometryReader { geo in
                                let mid = geo.size.width / 2.0
                                let norm = max(-1.0, min(1.0, Double(model.lastAppliedLX) / 32000.0))
                                let gpsNorm = max(-1.0, min(1.0, model.lastDirectCV.nearOffset))
                                let depthNorm = max(-1.0, min(1.0, model.lastANE.depthSteerBias))
                                ZStack(alignment: .leading) {
                                    Capsule().fill(Color.white.opacity(0.12))
                                    // Center tick
                                    Rectangle().fill(Color.white.opacity(0.4)).frame(width: 2, height: 14).offset(x: mid - 1)
                                    // Final steering bar
                                    Capsule()
                                        .fill(Color.cyan)
                                        .frame(width: max(4, abs(norm) * mid), height: 10)
                                        .offset(x: norm >= 0 ? mid : (mid - abs(norm) * mid))
                                    // GPS target marker (yellow dot)
                                    if model.lastDirectCV.gpsDetected {
                                        Circle().fill(Color.yellow).frame(width: 8, height: 8).offset(x: mid + gpsNorm * mid - 4)
                                    }
                                    // 3D depth target marker (mint dot)
                                    if model.lastANE.depthAvailable {
                                        Circle().fill(Color.mint).frame(width: 8, height: 8).offset(x: mid + depthNorm * mid - 4)
                                    }
                                }
                            }
                            .frame(height: 14)
                            Text("圖例：青條=最終輸出 • 黃點=小地圖GPS • 綠點=3D最開闊方向")
                                .font(.system(size: 9.5))
                                .foregroundColor(.secondary)
                        }
                        .frame(maxWidth: .infinity)

                        // R2 Gas & L2 Brake Pedal Meters
                        VStack(spacing: 5) {
                            depthBar(label: "⛽ 油門 R2", value: Double(model.lastAppliedR2) / 255.0, color: .green)
                            depthBar(label: "🛑 煞車 L2", value: Double(model.lastAppliedL2) / 255.0, color: .red)
                        }
                        .frame(width: 240)
                    }
                }
                .padding(10)
                .background(Color.blue.opacity(0.14))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.4)))
                .cornerRadius(9)
    }

    private func depthZoneOverlay(_ title: String, _ openness: Double, danger: Bool) -> some View {
        VStack(spacing: 2) {
            Text(title)
                .font(.system(size: 10, weight: .bold))
            Text("\(Int((openness * 100).rounded()))%")
                .font(.system(size: 14, weight: .heavy, design: .monospaced))
            Text(danger ? "⚠️障礙" : (openness >= 0.50 ? "開闊" : "偏近"))
                .font(.system(size: 9.5, weight: .semibold))
        }
        .foregroundColor(.white)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(danger ? Color.red.opacity(0.45) : Color.black.opacity(0.32))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(danger ? Color.red : Color.white.opacity(0.45), lineWidth: danger ? 2 : 1))
        .cornerRadius(5)
    }

    private func debugCard<Content: View>(title: String, tint: Color, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(tint)
            content()
            Spacer(minLength: 0)
        }
        .padding(11)
        .frame(maxWidth: .infinity, minHeight: 155, alignment: .topLeading)
        .background(Color.black.opacity(0.36))
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(tint.opacity(0.4)))
        .cornerRadius(9)
    }

    private func depthBar(label: String, value: Double, color: Color) -> some View {
        HStack(spacing: 6) {
            Text(label)
                .font(.system(size: 10.5))
                .frame(width: 68, alignment: .leading)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.12))
                    Capsule().fill(color).frame(width: max(3, geo.size.width * CGFloat(min(1, max(0, value)))))
                }
            }
            .frame(height: 6)
            Text("\(Int((value * 100).rounded()))%")
                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                .frame(width: 34, alignment: .trailing)
        }
    }

    private func debugSplitPane(items: [JevDebugSnapshot], emptyHint: String) -> some View {
        let active: JevDebugSnapshot? = (!followLatest ? items.first(where: { $0.id == selectedID }) : nil) ?? items.first
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                if let s = active {
                    let kb = Double(s.sentImageBytes) / 1024.0
                    let modeLabel = s.isLocal ? "⚡ 本地 Apple M4 MLX" : "☁️ Google Cloud API"
                    let mediaLabel = s.sentImageCount > 0 ? String(format: "🖼️ 送圖 %d 張 (%.1f KB)", s.sentImageCount, kb) : "📝 純文字"
                    Text("\(modeLabel) • \(s.model) • \(mediaLabel) • ❓ \(s.questionCount) 題 • \(s.latencyMs)ms")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundColor(s.isLocal ? .green : .cyan)
                        .lineLimit(1)
                }
                Spacer()
                Toggle("自動追蹤最新", isOn: $followLatest)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11.5))
            }

            if let s = active {
                HStack(spacing: 10) {
                    ScrollView {
                        LazyVStack(spacing: 4) {
                            ForEach(items) { item in
                                let isSelected = (item.id == s.id)
                                Button(action: {
                                    followLatest = false
                                    selectedID = item.id
                                }) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack {
                                            Text("#\(item.step) \(item.model.contains("選單") ? "📋" : (item.model.contains("Meta") ? "🧠" : (item.isLocal ? "⚡" : "☁️")))")
                                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                                            Spacer()
                                            Text("\(item.latencyMs)ms")
                                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                                .foregroundColor(item.latencyMs <= 500 ? .green : .orange)
                                        }
                                        Text("\(item.timestamp) • \(item.sentImageCount)圖 • \(item.questionCount)題")
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }
                                    .padding(6)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(isSelected ? Color.blue.opacity(0.35) : Color.white.opacity(0.05))
                                    .cornerRadius(6)
                                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(isSelected ? Color.cyan : Color.clear))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .frame(width: 205)

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Endpoint: POST \(s.endpoint) • 題目(\(s.questionCount)): \(s.questionNames.joined(separator: ", "))")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)

                        if let nsImage = NSImage(data: s.inputImageJPEG) {
                            Image(nsImage: nsImage)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(maxHeight: 190)
                                .cornerRadius(8)
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(s.isLocal ? Color.green.opacity(0.5) : Color.cyan.opacity(0.5)))
                        }

                        Picker("內容", selection: $selectedJevTab) {
                            Text("📤 Output（原始 JSON + 機率）").tag(0)
                            Text("📥 Input Prompt + 動態 Skill").tag(1)
                            Text(s.isLocal ? "❓ Questions JSON（\(s.questionCount) 題）" : "⚙️ System Prompt / Questions").tag(2)
                        }
                        .pickerStyle(.segmented)

                        ScrollView {
                            Text(selectedJevTab == 0 ? s.rawResponseJSON : (selectedJevTab == 1 ? s.inputPromptText : s.inputQuestionsJSON))
                                .font(.system(size: 11, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(9)
                        }
                        .background(Color.black.opacity(0.45))
                        .cornerRadius(8)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.12)))
                    }
                }
            } else {
                Spacer()
                Text(emptyHint)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .center)
                Spacer()
            }
        }
    }

    private var unifiedTimelineTab: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 5) {
                if model.unifiedTimeline.isEmpty {
                    Text("尚無系統決策事件，啟動 AI 後會即時列出所有模組（快迴圈、選單 Skill、ANE 3D、按鈕 OCR、慢迴圈 Jev、Meta-Agent、Watchdog）的每一步決定。")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                        .padding(20)
                } else {
                    ForEach(model.unifiedTimeline) { item in
                        HStack(alignment: .top, spacing: 8) {
                            Text(item.timestamp)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(.secondary)
                                .frame(width: 64, alignment: .leading)
                            Text(item.source)
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundColor(.cyan)
                                .frame(width: 110, alignment: .leading)
                            Text(item.detail)
                                .font(.system(size: 11.5))
                                .foregroundColor(.white)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            if item.latencyMs > 0 {
                                Text("\(item.latencyMs)ms")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 6)
                        .background(Color.white.opacity(0.05))
                        .cornerRadius(6)
                    }
                }
            }
        }
    }
}

private struct DualSenseControllerView: View {
    let activeKeys: Set<String>
    let leftX: Double
    let leftY: Double
    let rightX: Double
    let rightY: Double
    let onPress: (String) -> Void
    let onLeftStickDrag: (Double, Double, Bool) -> Void
    let onRightStickDrag: (Double, Double, Bool) -> Void

    var body: some View {
        VStack(spacing: 6) {
            // Triggers L2 / R2 + Bumpers L1 / R1
            HStack(spacing: 112) {
                HStack(spacing: 4) {
                    bumper("L2", key: "l2", tint: .purple)
                    bumper("L1", key: "l1", tint: .blue)
                }
                HStack(spacing: 4) {
                    bumper("R1", key: "r1", tint: .blue)
                    bumper("R2", key: "r2", tint: .purple)
                }
            }

            HStack(spacing: 14) {
                // D-Pad
                VStack(spacing: 4) {
                    dpadButton("▲", key: "move_forward")
                    HStack(spacing: 4) {
                        dpadButton("◀", key: "move_left")
                        Color.clear.frame(width: 14, height: 14)
                        dpadButton("▶", key: "move_right")
                    }
                    dpadButton("▼", key: "move_back")
                }

                // Hold-and-Drag Left Analog Stick (L)
                AnalogStickPad(
                    label: "L",
                    x: leftX,
                    y: leftY,
                    isPressed: activeKeys.contains("l3") || activeKeys.contains("focus"),
                    onDrag: onLeftStickDrag,
                    onTap: { onPress("l3") }
                )

                // Touchpad + PS / Options
                VStack(spacing: 5) {
                    Button(action: { onPress("touchpad") }) {
                        Text("TOUCHPAD")
                            .font(.system(size: 8.5, weight: .bold))
                            .frame(width: 72, height: 32)
                            .background(activeKeys.contains("touchpad") ? Color.blue : Color.black.opacity(0.55))
                            .cornerRadius(6)
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.blue.opacity(0.5)))
                    }
                    .buttonStyle(.plain)

                    HStack(spacing: 5) {
                        miniBtn("PS", key: "ps")
                        miniBtn("FOCUS", key: "focus")
                        miniBtn("OPT", key: "options")
                    }
                }

                // Hold-and-Drag Right Analog Stick (R)
                AnalogStickPad(
                    label: "R",
                    x: rightX,
                    y: rightY,
                    isPressed: activeKeys.contains("r3") || activeKeys.contains("focus"),
                    onDrag: onRightStickDrag,
                    onTap: { onPress("r3") }
                )

                // Face Buttons: △ ○ ✕ □
                VStack(spacing: 4) {
                    faceButton("△", key: "triangle", color: .green)
                    HStack(spacing: 18) {
                        faceButton("□", key: "square", color: .pink)
                        faceButton("○", key: "circle", color: .red)
                    }
                    faceButton("✕", key: "cross", color: .blue)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(Color(red: 0.095, green: 0.13, blue: 0.20))
        .cornerRadius(16)
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.12)))
    }

    private func bumper(_ label: String, key: String, tint: Color) -> some View {
        let active = activeKeys.contains(key)
        return Button(action: { onPress(key) }) {
            Text(label)
                .font(.system(size: 10, weight: .bold))
                .frame(width: 34, height: 18)
                .background(active ? tint : Color.white.opacity(0.1))
                .cornerRadius(5)
                .shadow(color: active ? tint : .clear, radius: 6)
        }
        .buttonStyle(.plain)
    }

    private func dpadButton(_ label: String, key: String) -> some View {
        let active = activeKeys.contains(key)
        return Button(action: { onPress(key) }) {
            Text(label)
                .font(.system(size: 11, weight: .bold))
                .frame(width: 24, height: 21)
                .background(active ? Color.blue : Color.white.opacity(0.12))
                .foregroundColor(.white)
                .cornerRadius(5)
                .shadow(color: active ? .blue : .clear, radius: 6)
        }
        .buttonStyle(.plain)
    }

    private func faceButton(_ symbol: String, key: String, color: Color) -> some View {
        let active = activeKeys.contains(key)
        return Button(action: { onPress(key) }) {
            Text(symbol)
                .font(.system(size: 13, weight: .heavy))
                .frame(width: 26, height: 26)
                .background(active ? color : Color.black.opacity(0.45))
                .foregroundColor(active ? .white : color)
                .clipShape(Circle())
                .overlay(Circle().stroke(color, lineWidth: 1.5))
                .shadow(color: active ? color : .clear, radius: 8)
        }
        .buttonStyle(.plain)
    }

    private func miniBtn(_ label: String, key: String) -> some View {
        let active = activeKeys.contains(key)
        return Button(action: { onPress(key) }) {
            Text(label)
                .font(.system(size: 9, weight: .bold))
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(active ? Color.blue : Color.white.opacity(0.1))
                .cornerRadius(5)
        }
        .buttonStyle(.plain)
    }
}

/// Interactive 360° hold-and-drag analog thumbstick (L / R) for smooth lockpicking, steering, and aiming.
private struct AnalogStickPad: View {
    let label: String
    let x: Double
    let y: Double
    let isPressed: Bool
    let onDrag: (Double, Double, Bool) -> Void
    let onTap: () -> Void

    private let outerSize: CGFloat = 52
    private let knobSize: CGFloat = 24
    private let maxRadius: CGFloat = 15

    var body: some View {
        let mag = hypot(x, y)
        let isMoved = mag > 0.05
        let rawDeg = Int((atan2(y, x) * 180.0 / .pi).rounded())
        let deg360 = rawDeg < 0 ? rawDeg + 360 : rawDeg

        VStack(spacing: 2) {
            ZStack {
                Circle()
                    .fill(isPressed ? Color.red.opacity(0.35) : Color.black.opacity(0.65))
                    .frame(width: outerSize, height: outerSize)
                    .overlay(
                        Circle().stroke(
                            isPressed ? Color.red : (isMoved ? Color.cyan : Color.white.opacity(0.18)),
                            lineWidth: isPressed ? 2.8 : 1.5
                        )
                    )
                    .shadow(color: isPressed ? .red : .clear, radius: 7)

                // Directional push vector line from center to stick position
                if isMoved {
                    Path { p in
                        let c = outerSize / 2
                        p.move(to: CGPoint(x: c, y: c))
                        p.addLine(to: CGPoint(x: c + x * maxRadius, y: c + y * maxRadius))
                    }
                    .stroke(Color.cyan, lineWidth: 2.2)
                    .frame(width: outerSize, height: outerSize)
                }

                Circle()
                    .fill(isPressed ? Color.red : (isMoved ? Color.blue : Color.gray.opacity(0.5)))
                    .frame(width: knobSize, height: knobSize)
                    .overlay(
                        Text(isPressed ? "\(label)3" : label)
                            .font(.system(size: 10, weight: .heavy))
                            .foregroundColor(.white)
                    )
                    .shadow(color: isPressed ? .red : (isMoved ? .cyan : .clear), radius: 6)
                    .offset(x: x * maxRadius, y: y * maxRadius)
            }
            .contentShape(Circle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let center = outerSize / 2
                        let dx = value.location.x - center
                        let dy = value.location.y - center
                        let dist = hypot(dx, dy)
                        let clampedDist = min(dist, maxRadius)
                        let nx = dist > 0.5 ? (dx / dist) * (clampedDist / maxRadius) : 0
                        let ny = dist > 0.5 ? (dy / dist) * (clampedDist / maxRadius) : 0
                        onDrag(Double(nx), Double(ny), true)
                    }
                    .onEnded { value in
                        onDrag(0, 0, false)
                        let dist = hypot(value.translation.width, value.translation.height)
                        if dist < 3 {
                            onTap()
                        }
                    }
            )

            // Crisp live L/R angle & L3/R3 click readout right under each stick
            Text(isPressed ? "\(label)3壓下" : (isMoved ? "\(label):\(deg360)°" : "\(label) 中立"))
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundColor(isPressed ? .red : (isMoved ? .cyan : .secondary))
        }
    }
}
