import AVFoundation
import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
public final class NativeStudioWindowController: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: NSWindow?
    private var statusItem: NSStatusItem?
    private let model: NativePS5StudioModel

    public init(apiKey: String?, initialGoal: String?) {
        self.model = NativePS5StudioModel(apiKey: apiKey, initialGoal: initialGoal)
        super.init()
    }

    public func runAppLoop() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = self
        setupMainMenu(for: app)
        setupMenuBarStatusItem()

        let rootView = NativeStudioView(model: model)
        let hostingController = NSHostingController(rootView: rootView)

        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1680, height: 1020)
        let initW = min(1680.0, max(1280.0, screenFrame.width * 0.92))
        let initH = min(1020.0, max(820.0, screenFrame.height * 0.92))
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: initW, height: initH),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.minSize = NSSize(width: 1200, height: 760)
        win.title = "PS5 AI Studio • Native libchiaki 60 FPS + AI Gameplay Studio"
        win.contentViewController = hostingController
        win.isReleasedWhenClosed = false
        win.delegate = self
        // Apply initial resolution AFTER setting contentViewController so NSHostingController never shrinks the window!
        win.setContentSize(NSSize(width: initW, height: initH))
        win.center()
        win.makeKeyAndOrderFront(nil)
        win.backgroundColor = NSColor(red: 0.043, green: 0.059, blue: 0.090, alpha: 1.0)
        self.window = win

        app.activate(ignoringOtherApps: true)

        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: app,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.model.disconnect()
            }
        }

        model.connect()
        app.run()
    }

    // MARK: - Background-Resident Lifecycle (Closing window hides UI; keeps PS5 + Web API alive!)

    public func windowShouldClose(_ sender: NSWindow) -> Bool {
        sender.orderOut(nil)
        return false
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return false
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            showMainWindow()
        }
        return true
    }

    private func setupMenuBarStatusItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        item.button?.title = "🎮 PS5"
        item.button?.toolTip = "PS5 AI Studio（背景常駐中）"

        let menu = NSMenu(title: "PS5 AI Studio")
        let openWin = NSMenuItem(title: "顯示主視窗", action: #selector(handleShowMainWindow), keyEquivalent: "")
        openWin.target = self
        menu.addItem(openWin)

        let openWeb = NSMenuItem(title: "開啟 V3 網頁控制台 (:8767)", action: #selector(handleOpenWebConsole), keyEquivalent: "")
        openWeb.target = self
        menu.addItem(openWeb)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "完全結束 PS5 AI Studio（斷開 PS5）", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        menu.addItem(quitItem)

        item.menu = menu
        self.statusItem = item
    }

    @objc private func handleShowMainWindow() {
        showMainWindow()
    }

    @objc private func handleOpenWebConsole() {
        if let url = URL(string: "http://127.0.0.1:8767") {
            NSWorkspace.shared.open(url)
        }
    }

    public func showMainWindow() {
        guard let win = window else { return }
        win.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    private func setupMainMenu(for app: NSApplication) {
        let mainMenu = NSMenu()

        // App Menu (⌘H, ⌘Q)
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: "PS5 AI Studio")
        let showItem = NSMenuItem(title: "顯示主視窗", action: #selector(handleShowMainWindow), keyEquivalent: "1")
        showItem.target = self
        appMenu.addItem(showItem)
        appMenu.addItem(withTitle: "隱藏 PS5 AI Studio", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "完全結束 PS5 AI Studio（斷開 PS5）", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // Edit Menu (⌘Z, ⌘X, ⌘C, ⌘V, ⌘A)
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "編輯")
        editMenu.addItem(withTitle: "剪下", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷貝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "貼上", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全選", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // Window Menu (⌘W, ⌘M)
        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "視窗")
        windowMenu.addItem(withTitle: "隱藏視窗（背景繼續執行）", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowMenu.addItem(withTitle: "縮到最小", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        app.mainMenu = mainMenu
        app.windowsMenu = windowMenu
    }
}

/// Zero-copy GPU-backed AVSampleBufferDisplayLayer NSView for 60 FPS low-latency PS5 video.
private struct HardwareVideoLayerView: NSViewRepresentable {
    let decoder: H264HardwareDecoder
    var isActive: Bool = true

    func makeNSView(context: Context) -> VideoContainerNSView {
        let view = VideoContainerNSView()
        if isActive {
            decoder.attachDisplayLayer(view.displayLayer)
        }
        return view
    }

    func updateNSView(_ nsView: VideoContainerNSView, context: Context) {
        if isActive {
            decoder.attachDisplayLayer(nsView.displayLayer)
        } else {
            decoder.detachDisplayLayer(nsView.displayLayer)
        }
    }

    static func dismantleNSView(_ nsView: VideoContainerNSView, coordinator: ()) {
        // Weak reference in decoder auto-prunes on dealloc
        nsView.displayLayer.sampleBufferRenderer.flush(removingDisplayedImage: true, completionHandler: nil)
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
    @State private var isSidebarVisible: Bool = false // 決策節點 I/O 面板預設折疊，可隨時展開
    @State private var isActionsExpanded: Bool = false
    @State private var isEngineSectionExpanded: Bool = false
    @State private var isResourceChartExpanded: Bool = true
    @State private var isGoalEditorExpanded: Bool = false
    @State private var studioMode: Int = 0 // 0 = 實戰 & Debug (合一), 1 = 訓練錄影 (純淨畫面), 2 = AI調適
    @State private var showLocalModelPanel: Bool = false
    @State private var showStartupModelSheet: Bool = false
    @State private var showEngineMonitorSheet: Bool = false
    @State private var showMissionGoalsSheet: Bool = false
    @State private var didCheckStartupModels: Bool = false
    @State private var showDrivingLaneHUD: Bool = false

    public init(model: NativePS5StudioModel) {
        self.model = model
    }

    public var body: some View {
        let isPureTraining = (studioMode == 1)
        let isV22Mode = (model.enginePreset == .localWorldModelV2)
        let showLeftStage = isPureTraining || (studioMode == 0 && isV22Mode)
        VStack(spacing: 0) {
            topBar
            Divider().background(Color.white.opacity(0.10))

            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    ZStack {
                        // Keep HardwareVideoLayerView (AVSampleBufferDisplayLayer) mounted permanently
                        // so switching between Live/Debug, Pure Training, V2.2 Cockpit, and AI Tuning is instant with ZERO black screen!
                        leftStage
                            .opacity(showLeftStage ? 1 : 0)
                            .allowsHitTesting(showLeftStage)
                            .overlay(
                                RoundedRectangle(cornerRadius: 0)
                                    .stroke((model.isRecordingEpisode || (isV22Mode && model.isV22RolloutRecording)) ? Color.red : Color.clear,
                                            lineWidth: (model.isRecordingEpisode || (isV22Mode && model.isV22RolloutRecording)) ? 3 : 0)
                                    .allowsHitTesting(false)
                            )

                        if studioMode == 0 && !isV22Mode {
                            JevDebugInspectorSheet(
                                model: model,
                                onExport: { _ = model.exportJevDebugToTmp() },
                                onClose: { studioMode = 1 }
                            )
                        } else if studioMode == 2 {
                            AITuningDashboardView(model: model)
                        }
                    }
                }
                if !isPureTraining {
                    if isV22Mode {
                        Divider().background(Color.white.opacity(0.14))
                        WorldModelV22DashboardView(model: model)
                            .frame(width: 480)
                            .transition(.move(edge: .trailing))
                    } else if isSidebarVisible {
                        Divider().background(Color.white.opacity(0.12))
                        rightSidebar
                            .frame(width: 370)
                            .transition(.move(edge: .trailing))
                    }
                }
            }
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .onChange(of: studioMode) { _, newMode in
            model.setPureTrainingMode(newMode == 1)
        }
        .onChange(of: model.needsAITuningAttention) { _, needs in
            if needs {
                studioMode = 2
            }
        }
        .preferredColorScheme(.dark)
        .onAppear {
            model.setPureTrainingMode(studioMode == 1)
            model.refreshLocalModelStatus()
            model.refreshAvailableLocalMetaVLMs()
            if !didCheckStartupModels {
                didCheckStartupModels = true
                if model.missingLocalModelCount > 0 {
                    showStartupModelSheet = true
                }
            }
        }
        .sheet(isPresented: $showStartupModelSheet) {
            LocalModelSetupSheet(model: model, onDismiss: { showStartupModelSheet = false })
        }
        .sheet(isPresented: $showEngineMonitorSheet) {
            engineMonitorSheetView
        }
        .sheet(isPresented: $showMissionGoalsSheet) {
            missionGoalsSheetView
        }
    }

    private var missionGoalBanner: some View {
        HStack(spacing: 10) {
            Text("L\(model.curriculumLevel)")
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(Color.cyan.opacity(0.22))
                .foregroundColor(.cyan)
                .cornerRadius(6)

            Text(model.curriculumTitle)
                .font(.system(size: 12, weight: .semibold))
                .foregroundColor(.white)
                .lineLimit(1)

            Text("•")
                .foregroundColor(.gray)

            Text("📍 \(model.currentMissionWaypointName)")
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(.mint)
                .lineLimit(1)

            Spacer(minLength: 8)

            Text(model.curriculumProgressText)
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.yellow)
                .lineLimit(1)

            Text("✅ \(model.curriculumPassedHistory.count)")
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(model.curriculumPassedHistory.isEmpty ? Color.white.opacity(0.08) : Color.green.opacity(0.20))
                .foregroundColor(model.curriculumPassedHistory.isEmpty ? .gray : .green)
                .cornerRadius(6)
        }
        .padding(.horizontal, 14)
        .frame(maxWidth: .infinity, minHeight: 30, maxHeight: 30)
        .background(Color(red: 0.06, green: 0.09, blue: 0.14))
        .clipped()
    }

    private var localSystem2Footer: some View {
        let s2 = model.system2State
        let statusColor: Color = {
            switch s2.status {
            case "progressing", "completed": return .green
            case "slow_progress": return .yellow
            case "stuck_loop", "blocked": return .orange
            default: return .gray
            }
        }()
        return HStack(spacing: 10) {
            HStack(spacing: 5) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 7, height: 7)
                Text("🧠 地端 S2 思考")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.white)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Color.purple.opacity(0.22))
            .cornerRadius(6)

            Text("\(s2.status) \(s2.goalProgressPct)%")
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundColor(statusColor)

            Text(s2.stuckDiagnosis.isEmpty ? s2.distanceAssessment : "\(s2.distanceAssessment) ｜ \(s2.stuckDiagnosis)")
                .font(.system(size: 11))
                .foregroundColor(.white.opacity(0.88))
                .lineLimit(1)
                .truncationMode(.tail)

            Spacer(minLength: 6)

            if !s2.microGoal.isEmpty {
                Text("→ \(s2.microGoal)")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }

            Text("[\(s2.recommendedSkill)] \(s2.latencyMs)ms")
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(.gray)
                .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .frame(maxWidth: .infinity, minHeight: 24, maxHeight: 24)
        .background(Color(red: 0.055, green: 0.070, blue: 0.115))
        .clipped()
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            // Status light: Cyan = VLM tuning/map search, Amber/Orange = AI playing, Green = PS5 connected idle, Gray = disconnected
            let vlmTuningActive = model.mapSearchState.isRunning || model.v22VLMAssistInFlight
            let aiEffectivelyActive = model.isAIRunning || vlmTuningActive
            HStack(spacing: 7) {
                Circle()
                    .fill(vlmTuningActive ? Color.cyan : (model.isAIRunning ? Color.orange : (model.isConnected ? Color.green : Color.gray.opacity(0.55))))
                    .frame(width: 9, height: 9)
                    .shadow(color: vlmTuningActive ? Color.cyan.opacity(0.8) : (model.isAIRunning ? Color.orange.opacity(0.75) : .clear), radius: 4)
                Text("PS5 AI STUDIO")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.white)
                if vlmTuningActive {
                    Text(model.mapSearchState.isRunning ? "⚡ 啟動 AI 中 (VLM 地圖搜尋)" : "⚡ 啟動 AI 中 (VLM 調適中)")
                        .font(.system(size: 10.5, weight: .bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.cyan.opacity(0.24))
                        .foregroundColor(.white)
                        .overlay(
                            Capsule()
                                .stroke(Color.cyan.opacity(0.85), lineWidth: 1)
                        )
                        .clipShape(Capsule())
                }
                if model.isConnected {
                    Text("\(model.streamFPS) / \(model.renderFPS) FPS")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(model.renderFPS >= 50 ? .mint : (model.renderFPS >= 25 ? .yellow : .orange))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.white.opacity(0.08))
                        .cornerRadius(5)
                        .frame(width: 90)
                        .help("串流收包 FPS / 畫面實際渲染 FPS")
                }
            }

            if model.isConnected {
                Button("斷線") { model.disconnect() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            } else {
                Button(model.isConnecting || model.isScanningPS5 ? "連線中..." : "連線 PS5") {
                    model.discoverPS5OnLAN(silent: true)
                    model.connect(autoWake: true)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .controlSize(.small)
                .disabled(model.isConnecting)
            }

            Picker("", selection: Binding(
                get: { model.resolutionPreset },
                set: { model.applyResolutionChange($0) }
            )) {
                Text("360p").tag(1)
                Text("540p").tag(2)
                Text("720p").tag(3)
                Text("1080p").tag(4)
            }
            .labelsHidden()
            .controlSize(.small)
            .frame(width: 78)
            .help("調整 PS5 串流解析度（360p / 540p / 720p / 1080p，連線中切換將自動重連生效）")

            Button {
                model.toggleAudio()
            } label: {
                Image(systemName: model.isAudioEnabled ? "speaker.wave.2.fill" : "speaker.slash.fill")
                    .font(.system(size: 12))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help(model.isAudioEnabled ? "靜音遊戲音效" : "開啟遊戲音效")

            if !model.lanWebURL.isEmpty {
                Button {
                    model.isWebServerLiveStreaming.toggle()
                } label: {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(model.isWebServerLiveStreaming ? Color.green : Color.gray.opacity(0.6))
                            .frame(width: 6, height: 6)
                        Text("網頁即時")
                            .font(.system(size: 11, weight: .medium))
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help(model.isWebServerLiveStreaming ? "點擊暫停網頁即時串流與更新" : "點擊開啟網頁即時串流與更新")

                Button {
                    model.isWebServerLiveStreaming = true
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.lanWebURL, forType: .string)
                    if let url = URL(string: model.lanWebURL) {
                        NSWorkspace.shared.open(url)
                    }
                    model.statusMessage = "已開啟網頁即時串流並複製網址：\(model.lanWebURL)"
                } label: {
                    Image(systemName: "iphone.and.arrow.forward")
                        .font(.system(size: 12))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("開啟並複製手機／網頁遙控網址（\(model.lanWebURL)）")
            }

            Spacer(minLength: 8)

            Picker("", selection: Binding(
                get: { model.enginePreset },
                set: { model.applyEnginePreset($0) }
            )) {
                ForEach(StudioEnginePreset.allCases) { preset in
                    Text(preset.displayNameZh).tag(preset)
                }
            }
            .labelsHidden()
            .controlSize(.small)
            .frame(width: 215)
            .help("快速切換 AI 引擎模式（純本地 / V3 世界模型 / 雲端）")

            Button {
                showEngineMonitorSheet = true
            } label: {
                Text("⚙️ 引擎監控")
                    .font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(.cyan)
            .controlSize(.small)
            .help("開啟引擎設定、本地 VLM 模型、雲端糾錯頻率與迴圈監控")

            Button {
                showMissionGoalsSheet = true
            } label: {
                HStack(spacing: 4) {
                    if model.pendingProposal != nil {
                        Circle().fill(Color.yellow).frame(width: 6, height: 6)
                    }
                    Text("🎯 任務目標")
                        .font(.system(size: 11, weight: .semibold))
                }
            }
            .buttonStyle(.bordered)
            .tint(.purple)
            .controlSize(.small)
            .help("編輯長期與短期目標（AI 僅會自動更新超短期意圖，絕不覆寫您的目標）")

            Button {
                showStartupModelSheet = true
            } label: {
                HStack(spacing: 4) {
                    Text("🎛️ 模型開關")
                        .font(.system(size: 11, weight: .semibold))
                }
            }
            .buttonStyle(.bordered)
            .tint(.mint)
            .controlSize(.small)
            .help("開啟全系統模型中心與 13 個模型／決策點獨立開關")

            if aiEffectivelyActive {
                Button(vlmTuningActive && !model.isAIRunning ? "■ 停止 VLM/AI" : "■ 停止 AI") { model.stopAI() }
                    .buttonStyle(.borderedProminent)
                    .tint(vlmTuningActive ? .cyan : .orange)
                    .controlSize(.small)
            } else {
                let canStartNow = (model.enginePreset == .localWorldModelV2) || model.tuningState.isReadyForAI
                Button(canStartNow ? "▶ 開始 AI" : "填寫調適後啟動") {
                    model.startAI()
                }
                .buttonStyle(.borderedProminent)
                .tint(canStartNow ? .blue : .orange)
                .controlSize(.small)
            }

            Picker("", selection: $studioMode) {
                Text("實戰 & Debug").tag(0)
                Text("訓練錄影").tag(1)
                Text("AI 調適").tag(2)
            }
            .pickerStyle(.segmented)
            .frame(width: 260)

            if model.enginePreset != .localWorldModelV2 {
                Button {
                    withAnimation(.easeInOut(duration: 0.18)) {
                        isSidebarVisible.toggle()
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: isSidebarVisible ? "sidebar.right" : "sidebar.left")
                            .font(.system(size: 11.5))
                        Text("節點 I/O")
                            .font(.system(size: 10.5, weight: .semibold))
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help(isSidebarVisible ? "收折右側決策節點輸入/輸出面板" : "展開右側決策節點輸入/輸出面板")
            }
        }
        .padding(.horizontal, 12)
        .frame(maxWidth: .infinity, minHeight: 38, maxHeight: 38)
        .background(Color(red: 0.06, green: 0.08, blue: 0.125))
        .clipped()
    }

    // MARK: - 🎓 Training Mode Workbench (Physical DualSense + Folder Picker + Title Save + Episodes)

    private var trainingBottomBar: some View {
        let totalFrames = model.savedEpisodes.reduce(0) { $0 + $1.frameCount }
        return HStack(alignment: .top, spacing: 10) {
            // Column 1: Header + Physical DualSense Status + Dataset Folder
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("🎓 訓練錄影")
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundColor(.white)
                    Text("零背景 AI • 流暢")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.mint.opacity(0.20))
                        .foregroundColor(.mint)
                        .cornerRadius(4)
                    Spacer(minLength: 2)
                    if model.isRecordingEpisode {
                        Text("⏺ \(String(format: "%.1fs", model.recordingDurationSeconds)) • \(model.recordingFrameCount)幀")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.red)
                            .foregroundColor(.white)
                            .cornerRadius(4)
                    }
                }

                // Physical DualSense compact card
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(model.physicalControllerConnected ? Color.green : Color.orange)
                            .frame(width: 7, height: 7)
                        Text(model.physicalControllerConnected
                             ? "🎮 \(model.physicalControllerName)"
                             : "⚠️ 未偵測實體手把（請接 USB-C/藍牙）")
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundColor(model.physicalControllerConnected ? .green : .orange)
                            .lineLimit(1)
                        Spacer(minLength: 2)
                        if model.isHumanTakingOver {
                            Text("接管中")
                                .font(.system(size: 9, weight: .bold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(Color.green)
                                .foregroundColor(.black)
                                .cornerRadius(3.5)
                        }
                    }
                    Text(String(format: "L(%+.2f,%+.2f) R(%+.2f,%+.2f) 鍵:%@",
                                model.leftStickX, model.leftStickY, model.rightStickX, model.rightStickY,
                                model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+")))
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
                .padding(7)
                .background(Color.white.opacity(0.05))
                .cornerRadius(7)

                // Dataset Folder compact card
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Text("📁 儲存資料夾")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.cyan)
                        Spacer()
                        Button("選擇...") { model.chooseDatasetsDirectory() }
                            .font(.system(size: 10))
                            .controlSize(.small)
                        Button("📂 Finder") { model.openDatasetsInFinder() }
                            .font(.system(size: 10))
                            .controlSize(.small)
                    }
                    Text(model.datasetsDirectoryPath)
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .padding(7)
                .background(Color.white.opacity(0.05))
                .cornerRadius(7)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            // Column 2: Recording Controls OR Post-Recording Title/Save Card
            VStack(alignment: .leading, spacing: 6) {
                if let pending = model.pendingRecording {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("✏️ 輸入標題並儲存")
                                .font(.system(size: 11.5, weight: .bold))
                                .foregroundColor(.green)
                            Spacer()
                            Text("\(pending.frameCount) 幀 • \(String(format: "%.1fs", pending.durationSeconds))")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(.white)
                        }

                        TextField("輸入標題（如：市區開車左轉、搶車開鎖...）", text: $model.pendingTitleDraft)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 11.5))
                            .onSubmit { model.savePendingRecording() }

                        Picker("", selection: $model.pendingCategoryDraft) {
                            Text("🚗車").tag("driving")
                            Text("🚶步").tag("on_foot")
                            Text("🔓鎖").tag("cracking")
                            Text("🚁飛").tag("flying")
                            Text("⚔️戰").tag("combat")
                            Text("🎮綜").tag("general")
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()

                        HStack(spacing: 8) {
                            Button(action: { model.savePendingRecording() }) {
                                Label("💾 儲存到資料夾", systemImage: "checkmark.circle.fill")
                                    .font(.system(size: 11.5, weight: .bold))
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.green)

                            Button("🗑️ 捨棄") { model.discardPendingRecording() }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .background(Color.green.opacity(0.14))
                    .cornerRadius(8)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.green, lineWidth: 1.2))
                } else {
                    VStack(alignment: .leading, spacing: 6) {
                        if model.isRecordingEpisode {
                            Button(action: { model.stopTrainingRecording() }) {
                                Label("⏹ 停止並輸入標題儲存", systemImage: "stop.circle.fill")
                                    .font(.system(size: 12.5, weight: .bold))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 4)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.red)
                        } else {
                            Button(action: { model.startTrainingRecording(autoTriggered: false) }) {
                                Label("⏺ 開始錄製訓練片段（或按手把 Share 鍵）", systemImage: "record.circle")
                                    .font(.system(size: 12, weight: .bold))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 4)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.blue)
                        }

                        Toggle(isOn: $model.autoRecordOnTakeover) {
                            Text("⚡ 動實體手把自動接管並開始錄製（DAgger）")
                                .font(.system(size: 10.5))
                                .lineLimit(1)
                        }
                        .toggleStyle(.switch)
                        .controlSize(.small)

                        Button(action: { model.distillSystem0FromVideos() }) {
                            HStack(spacing: 5) {
                                if model.isDistillingS0 {
                                    ProgressView().controlSize(.mini)
                                }
                                Text(model.isDistillingS0 ? "🚀 蒸餾 System 0 中..." : "🚀 純 Swift 從錄影蒸餾 System 0（零Python）")
                                    .font(.system(size: 10.5, weight: .bold))
                                    .lineLimit(1)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 2)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.purple)
                        .disabled(model.isDistillingS0 || model.savedEpisodes.isEmpty)

                        if !model.trainingStatusMessage.isEmpty {
                            Text(model.trainingStatusMessage)
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.yellow)
                                .lineLimit(1)
                        } else if !model.s0DistillSummary.isEmpty {
                            Text(model.s0DistillSummary)
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundColor(.mint)
                                .lineLimit(1)
                        }
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .background(Color.white.opacity(0.05))
                    .cornerRadius(8)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            // Column 3: Saved Episodes Library (Scrollable)
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("📚 已儲存資料（\(model.savedEpisodes.count) 段 • 共 \(totalFrames) 幀）")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.orange)
                    Spacer()
                    Button("🔄") { model.reloadSavedEpisodes() }
                        .font(.system(size: 10.5))
                        .buttonStyle(.borderless)
                }

                if model.savedEpisodes.isEmpty {
                    VStack(spacing: 3) {
                        Text("尚無錄製片段")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.secondary)
                        Text("接上 PS5 手把按「⏺ 開始錄製」或直接推搖桿即可純淨錄影。")
                            .font(.system(size: 10))
                            .foregroundColor(.secondary)
                            .multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .padding(6)
                    .background(Color.white.opacity(0.03))
                    .cornerRadius(6)
                } else {
                    ScrollView {
                        LazyVStack(spacing: 4) {
                            ForEach(model.savedEpisodes) { ep in
                                HStack(spacing: 6) {
                                    VStack(alignment: .leading, spacing: 1.5) {
                                        HStack(spacing: 4) {
                                            Text(ep.title)
                                                .font(.system(size: 11, weight: .bold))
                                                .foregroundColor(.white)
                                                .lineLimit(1)
                                            Text(ep.category)
                                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                                .padding(.horizontal, 4)
                                                .padding(.vertical, 0.5)
                                                .background(Color.orange.opacity(0.25))
                                                .foregroundColor(.orange)
                                                .cornerRadius(3.5)
                                        }
                                        Text("\(ep.frameCount) 幀 • \(String(format: "%.1fs", ep.durationSeconds)) • 介入 \(ep.interventionFrames) 幀")
                                            .font(.system(size: 9.5, design: .monospaced))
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
                                .padding(.horizontal, 7)
                                .padding(.vertical, 5)
                                .background(Color.white.opacity(0.05))
                                .cornerRadius(6)
                            }
                        }
                    }
                }
            }
            .padding(8)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(Color.white.opacity(0.04))
            .cornerRadius(8)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 172)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(Color(red: 0.055, green: 0.075, blue: 0.115))
    }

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
            .frame(height: 22)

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
                        .lineLimit(1)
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
                .frame(height: 20)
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

                Divider().background(Color.white.opacity(0.10))

                // One-Click Pure Swift Video -> System 0 Distillation (ZERO Python, Hardware AVAssetReader)
                Button(action: { model.distillSystem0FromVideos() }) {
                    HStack(spacing: 6) {
                        if model.isDistillingS0 {
                            ProgressView().controlSize(.mini)
                        }
                        Text(model.isDistillingS0 ? "🚀 純 Swift 正在蒸餾 System 0..." : "🚀 純 Swift 從錄影蒸餾 System 0（零Python • <0.2ms）")
                            .font(.system(size: 11.5, weight: .bold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
                .tint(.purple)
                .disabled(model.isDistillingS0 || model.savedEpisodes.isEmpty)

                if !model.s0DistillSummary.isEmpty {
                    Text(model.s0DistillSummary)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.mint)
                        .lineLimit(3)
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
        let isPureTraining = (studioMode == 1)
        let isV22Mode = (model.enginePreset == .localWorldModelV2)
        let isVideoActive = isPureTraining || (studioMode == 0 && isV22Mode)
        return VStack(spacing: 0) {
            ZStack {
                HardwareVideoLayerView(decoder: model.decoder, isActive: isVideoActive)

                if !isPureTraining && !isV22Mode && showDrivingLaneHUD && model.isConnected && !model.isPausedForVLM && model.activeBranch != .menuOCR {
                    DrivingHUDLaneOverlayView(model: model, alwaysShowInDebug: true)
                }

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

                // Pure Training mode: ZERO overlays on top of the game video!
                if !isPureTraining {
                    // Top-left live resolution + FPS badge overlay
                    VStack {
                        HStack {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(model.isConnected ? Color.green : Color.orange)
                                    .frame(width: 7, height: 7)
                                Text("\(model.videoResolution) • \(model.streamFPS)/\(model.renderFPS) FPS • \(model.currentSkill.name)")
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
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider().background(Color.white.opacity(0.12))

            if isPureTraining {
                // Pure Training Mode: Full-width horizontal workspace dock at bottom (ZERO DualSense/Jev clutter, ZERO background AI!)
                trainingBottomBar
            } else if isV22Mode {
                // 1. Horizontal 3-Column ANE Perception Strip (Direct 60 FPS CALayer Depth | SemSeg+CenterNet Det | FSD Traj5)
                V22PerceptionStripView(
                    previewRelay: model.worldModelV22.previewRelay,
                    depthImage: model.v22DepthPreview,
                    semSegImage: model.v22SemSegPreview,
                    s1: model.v22Output.s1,
                    traj5: model.v22Output.s0.traj5
                )

                // 2. V2.2 Cockpit Bottom Dock:
                // Left Half  = Compact 3-Bar xPU (CPU/GPU/ANE with % @FPS) + Action Confidence (ActC / Risk05 / OOD / FSM)
                // Right Half = Interactive DualSense Controller + R2 油門 / L2 煞車 Analog Progress Bars
                v22BottomCockpitDock
            } else {
                // DualSense Controller (with Hold-and-Drag L/R Analog Sticks + L2/R2) + Jev Probability Bar
                // Fixed height prevents dynamic Jev text/answers from resizing the video layer above (no vertical jitter).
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
                .frame(height: 156)
                .padding(12)
                .background(Color(red: 0.071, green: 0.094, blue: 0.149))
            }
        }
    }

    private var v22BottomCockpitDock: some View {
        let out = model.v22Output
        let s0 = out.s0
        let finalR2 = max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
        let finalL2 = max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
        let isTakeover = model.isHumanTakingOver || out.humanTakeover
        let stickLX = (out.valid && !isTakeover) ? Double(out.lx) / 32767.0 : model.leftStickX
        let stickLY = (out.valid && !isTakeover) ? Double(out.ly) / 32767.0 : model.leftStickY
        let stickRX = (out.valid && !isTakeover) ? Double(out.rx) / 32767.0 : model.rightStickX
        let stickRY = (out.valid && !isTakeover) ? Double(out.ry) / 32767.0 : model.rightStickY
        let displayKeys: Set<String> = {
            var ks = model.activeKeys
            if out.valid && !isTakeover {
                ks.formUnion(out.activeKeys)
            }
            if finalR2 > 0.08 { ks.insert("r2") }
            if finalL2 > 0.08 { ks.insert("l2") }
            return ks
        }()
        let fsmText: String = {
            if isTakeover || out.fsmOverride.contains("HUMAN") { return "🎮 HUMAN" }
            if out.fsmOverride.isEmpty || out.fsmOverride == "NONE" { return "🧠 S0 主控" }
            return "🛡️ \(out.fsmOverride)"
        }()
        let fsmColor: Color = {
            if out.safetyBrakeActive { return .red }
            if isTakeover { return .orange }
            if out.fsmOverride.isEmpty || out.fsmOverride == "NONE" { return .mint }
            return .yellow
        }()

        return HStack(alignment: .center, spacing: 10) {
            // LEFT HALF (50%): Compact 3-Bar xPU (% @FPS) + Action Confidence / Safety
            VStack(spacing: 6) {
                CompactThreeBarXPUPanel(model: model)

                // Compact Action Confidence + Risk05 + OOD + FSM Card
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 5) {
                        Text("🎯 Action Confidence")
                            .font(.system(size: 9.5, weight: .bold))
                            .foregroundColor(.purple)
                        Text(fsmText)
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(fsmColor.opacity(0.22))
                            .foregroundColor(fsmColor)
                            .cornerRadius(3.5)
                            .lineLimit(1)
                        Spacer(minLength: 2)
                        Text(String(format: "WM %.1fms", s0.wmMs))
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.secondary)
                    }

                    compactConfRow(
                        label: "Action",
                        value: s0.actConf,
                        rightText: String(format: "%.0f%%", s0.actConf * 100),
                        tint: (out.lowConfCaution || s0.actConf < 0.78) ? .orange : .purple,
                        badge: out.lowConfCaution ? "LOW" : nil
                    )
                    compactConfRow(
                        label: "Risk05",
                        value: s0.riskProbCal,
                        rightText: String(format: "%.0f%% (卡%.0f%%)", s0.riskProbCal * 100, s0.stuckProb * 100),
                        tint: (out.safetyBrakeActive || s0.riskProbCal > 0.52) ? .red : (s0.riskProbCal > 0.30 ? .orange : .green),
                        badge: out.safetyBrakeActive ? "BRAKE" : nil
                    )
                    compactConfRow(
                        label: "OOD",
                        value: s0.oodConf,
                        rightText: String(format: "%.0f%% · %.2f", s0.oodConf * 100, s0.latentRmse),
                        tint: s0.oodConf < 0.55 ? .orange : .cyan,
                        badge: nil
                    )
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(red: 0.042, green: 0.056, blue: 0.088))
                .cornerRadius(7)
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke((out.safetyBrakeActive ? Color.red : Color.purple).opacity(0.26), lineWidth: 0.8)
                )
            }
            .frame(maxWidth: .infinity)

            // RIGHT HALF (50%): DualSense Controller + Analog R2 油門 / L2 煞車 Bars
            VStack(spacing: 5) {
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
                    .scaleEffect(0.88)
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 112)

                HStack(spacing: 10) {
                    V22SingleTriggerBar(
                        title: "R2 油門",
                        rawValue: s0.rawR2,
                        finalValue: finalR2,
                        tint: .green
                    )
                    V22SingleTriggerBar(
                        title: "L2 煞車",
                        rawValue: s0.rawL2,
                        finalValue: finalL2,
                        tint: .red
                    )
                }
                .padding(.horizontal, 4)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(red: 0.042, green: 0.056, blue: 0.088))
            .cornerRadius(7)
            .overlay(
                RoundedRectangle(cornerRadius: 7)
                    .stroke((out.safetyBrakeActive ? Color.red : Color.orange).opacity(0.24), lineWidth: 0.8)
            )
        }
        .frame(height: 170)
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(Color(red: 0.055, green: 0.074, blue: 0.118))
    }

    private func compactConfRow(label: String, value: Double, rightText: String, tint: Color, badge: String?) -> some View {
        let clamped = max(0.0, min(1.0, value))
        return HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundColor(.white.opacity(0.82))
                .frame(width: 42, alignment: .leading)

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(Color.white.opacity(0.06))
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(tint)
                        .frame(width: max(clamped > 0.01 ? 3 : 0, geo.size.width * clamped))
                }
            }
            .frame(height: 6)

            if let badge {
                Text(badge)
                    .font(.system(size: 7.5, weight: .black, design: .monospaced))
                    .padding(.horizontal, 3.5)
                    .padding(.vertical, 0.5)
                    .background(tint)
                    .foregroundColor(.white)
                    .cornerRadius(3)
            }

            Text(rightText)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
                .frame(width: 78, alignment: .trailing)
        }
        .frame(height: 13)
    }

    private var multiBranchRouterBar: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text(model.currentSituation.displayNameZh)
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.yellow)
                    .lineLimit(1)
                if model.currentSituationConfidence > 0 {
                    Text("\(Int((model.currentSituationConfidence * 100).rounded()))%")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                }
                Spacer()
                Picker("", selection: $model.lockedBranchID) {
                    Text("自動路由").tag("auto")
                    ForEach(AgentBranch.selectableBranches) { br in
                        Text("鎖定：\(br.shortTag)").tag(br.rawValue)
                    }
                }
                .labelsHidden()
                .frame(width: 108)
            }
            Text("情境建議：\(model.currentSituation.tacticHintZh)")
                .font(.system(size: 9.5))
                .foregroundColor(.white.opacity(0.85))
                .lineLimit(2)
            HStack(spacing: 6) {
                Text(model.hudHealthBars >= 0
                     ? "❤️\(model.hudHealthBars)/\(model.hudHealthMaxBars)格(\(String(format: "%.1f", max(0, model.hudHealthBarsFloat))))\(model.hudHealthCritical ? "!" : "")"
                     : "❤️滿(隱藏)")
                    .foregroundColor(model.hudHealthBars < 0 ? .secondary : ((model.hudHealthCritical || model.hudHealthBars <= 1) ? .red : .green))
                Text("⚡\(model.hudStaminaPct)%")
                    .foregroundColor(.cyan)
                Text("⭐\(model.hudWantedStars)")
                    .foregroundColor(model.hudWantedStars > 0 ? .yellow : .secondary)
                if model.acousticAlert.gunshotDetected {
                    Text("🔫槍聲(\(model.acousticAlert.direction))")
                        .foregroundColor(.red)
                }
                if model.acousticAlert.sirenDetected {
                    Text("🚨警笛(\(model.acousticAlert.sirenDirection))")
                        .foregroundColor(.blue)
                }
                if model.acousticAlert.voiceDetected {
                    Text("🗣️路人聲(\(model.acousticAlert.voiceDirection))")
                        .foregroundColor(.mint)
                }
                if model.hudEdgeThreat != "none" {
                    Text("🟥\(model.hudEdgeThreat)")
                        .foregroundColor(.orange)
                }
                Spacer()
            }
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))

            HStack(spacing: 6) {
                Text(model.activeBranch.shortTag)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                Text("•")
                    .foregroundColor(.secondary)
                Text(model.perceptionBudget.compactSensorLine)
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(Color.cyan.opacity(0.10))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.cyan.opacity(0.35)))
        .cornerRadius(7)
    }

    private var jevProbabilityCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            jevHeaderRow

            if let jev = model.lastJev {
                jevCoreCognitionRow(jev: jev)
                if !jev.dynamicAnswers.isEmpty {
                    ScrollView(.vertical, showsIndicators: false) {
                        jevDynamicAnswersGrid(answers: jev.dynamicAnswers)
                    }
                    .frame(maxHeight: .infinity)
                }
            } else {
                Text("按下「▶ 開始 AI 玩遊戲」後，這裡會即時顯示快／慢迴圈狀態、必含三題（認知狀況・動作意圖・預期收益）與 Google Meta-Agent 自由發想的所有動態題答案。")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, minHeight: 156, maxHeight: 156, alignment: .topLeading)
        .clipped()
        .background(Color.black.opacity(0.32))
        .cornerRadius(10)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.08)))
    }

    private var jevHeaderRow: some View {
        HStack(spacing: 6) {
            Text("⚡ \(model.activeBranch.displayNameZh)")
                .font(.system(size: 10.5, weight: .bold))
                .foregroundColor(.cyan)
                .lineLimit(1)
            Spacer()
            Text(model.perceptionBudget.compactSensorLine)
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundColor(.secondary)
            Text(model.r2GateBlocked ? "🔒R2已攔截" : (model.isConfirmedDriving ? "🚗載具R2" : "🔒步行禁R2"))
                .font(.system(size: 9.5, weight: .bold))
                .foregroundColor(model.r2GateBlocked ? .red : (model.isConfirmedDriving ? .cyan : .green))
        }
    }

    private func jevCoreCognitionRow(jev: JevDecisionMetadata) -> some View {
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
    }

    private func jevDynamicAnswersGrid(answers: [DynamicJevAnswer]) -> some View {
        let cols = [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())]
        return LazyVGrid(columns: cols, spacing: 4) {
            ForEach(answers, id: \.name) { da in
                jevDynamicAnswerCell(da)
            }
        }
    }

    private func jevDynamicAnswerCell(_ da: DynamicJevAnswer) -> some View {
        let pct = Int((da.confidence * 100).rounded())
        return HStack(spacing: 4) {
            Text(da.labelZh)
                .font(.system(size: 9.5, weight: .bold))
                .foregroundColor(.purple)
                .lineLimit(1)
            Text(da.choice)
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundColor(.white)
                .lineLimit(1)
            Spacer(minLength: 2)
            Text("\(pct)%")
                .font(.system(size: 9, design: .monospaced))
                .foregroundColor(.cyan)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 3)
        .background(Color.purple.opacity(0.16))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.purple.opacity(0.35)))
        .cornerRadius(5)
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
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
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
        .frame(maxWidth: .infinity, minHeight: 64, maxHeight: 64, alignment: .topLeading)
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

    private var localModelManagerCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text(model.localJevHealthStatus)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(model.missingLocalModelCount == 0 && model.isLocalModelServerOnline ? .green : .orange)
                    .lineLimit(1)
                Spacer()
                if model.isLocalModelInstalling {
                    ProgressView()
                        .controlSize(.mini)
                }
                if model.missingLocalModelCount > 0 && !model.isLocalModelInstalling {
                    Button("⬇️ 一鍵全裝") {
                        showLocalModelPanel = true
                        model.installLocalModelTarget("all")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.cyan)
                    .controlSize(.mini)
                }
                Button(showLocalModelPanel ? "收合" : "📦 模型中心") {
                    showLocalModelPanel.toggle()
                    model.refreshLocalModelStatus()
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }

            if showLocalModelPanel || model.missingLocalModelCount > 0 || model.isLocalModelInstalling {
                VStack(alignment: .leading, spacing: 4) {
                    modelStatusRow(
                        title: "🛣️ DepthAnythingV2 3D (~50MB)",
                        statusText: model.isDepthModelLoaded ? "🟢 ANE 就緒" : (model.isDepthModelInstalled ? "🟡 載入中" : "⚪ 未安裝"),
                        statusColor: model.isDepthModelLoaded ? .green : (model.isDepthModelInstalled ? .yellow : .secondary),
                        actionLabel: model.isDepthModelInstalled ? "重裝" : "下載",
                        target: "depth"
                    )
                    modelStatusRow(
                        title: "👁️ YOLO11n 物件偵測 (~6MB)",
                        statusText: model.isYoloModelLoaded ? "🟢 ANE 就緒" : (model.isYoloModelInstalled ? "🟡 載入中" : "⚪ 未安裝"),
                        statusColor: model.isYoloModelLoaded ? .green : (model.isYoloModelInstalled ? .yellow : .secondary),
                        actionLabel: model.isYoloModelInstalled ? "重裝" : "下載",
                        target: "yolo"
                    )
                    HStack(spacing: 5) {
                        Text("🧠 選單 VLM 伺服器 (Qwen2.5-VL • d1-omni 已移除)")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundColor(.white.opacity(0.9))
                            .lineLimit(1)
                        Spacer(minLength: 4)

                        Text(model.isLocalModelServerOnline ? "🟢 運行中" : (model.isLocalModelInstalled ? "🟡 待命" : "⚪ 未裝"))
                            .font(.system(size: 9, weight: .bold))
                            .foregroundColor(model.isLocalModelServerOnline ? .green : (model.isLocalModelInstalled ? .yellow : .secondary))

                        if model.isLocalModelInstalled && !model.isLocalModelInstalling {
                            Button(model.isLocalModelServerOnline ? "🔄" : "▶️") {
                                model.startOrRestartLocalModelServer()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                }

                if !model.localModelInstallLog.isEmpty {
                    ScrollView {
                        Text(model.localModelInstallLog)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundColor(.white.opacity(0.85))
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(height: 64)
                    .padding(5)
                    .background(Color.black.opacity(0.45))
                    .cornerRadius(5)
                }
            }
        }
        .padding(6)
        .background(Color.cyan.opacity(0.08))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.cyan.opacity(0.28)))
        .cornerRadius(7)
        .onAppear {
            model.refreshLocalModelStatus()
        }
    }

    private func modelStatusRow(
        title: String,
        statusText: String,
        statusColor: Color,
        actionLabel: String,
        target: String
    ) -> some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 9.5, weight: .semibold))
                .foregroundColor(.white.opacity(0.9))
                .lineLimit(1)
            Spacer()
            Text(statusText)
                .font(.system(size: 9, weight: .bold))
                .foregroundColor(statusColor)
            Button(actionLabel) {
                showLocalModelPanel = true
                model.installLocalModelTarget(target)
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(model.isLocalModelInstalling)
        }
    }

    private var policyStudioHotSwapBar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("主控:")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.cyan)
                Picker("", selection: $model.policyStudioActiveBackend) {
                    Text("s0_handcraft").tag("s0_handcraft")
                    Text("s0_distilled").tag("s0_distilled")
                    Text("s0_hybrid_residual").tag("s0_hybrid_residual")
                    Text("s1_act").tag("s1_act")
                }
                .labelsHidden()
                .onChange(of: model.policyStudioActiveBackend) { _, _ in
                    model.applyPolicyStudioBackendSwitch()
                }

                Text("Shadow:")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.purple)
                Picker("", selection: $model.policyStudioShadowBackend) {
                    Text("關閉").tag("off")
                    Text("s0_handcraft").tag("s0_handcraft")
                    Text("s0_distilled").tag("s0_distilled")
                    Text("s0_hybrid_residual").tag("s0_hybrid_residual")
                    Text("s1_act").tag("s1_act")
                }
                .labelsHidden()
                .onChange(of: model.policyStudioShadowBackend) { _, _ in
                    model.applyPolicyStudioBackendSwitch()
                }

                Button("↻ best.py") {
                    model.reloadDistilledPolicy()
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }
            Text(model.policyStudioShadowSummary)
                .font(.system(size: 9.5, design: .monospaced))
                .foregroundColor(.purple.opacity(0.9))
                .lineLimit(1)
        }
        .padding(6)
        .background(Color.purple.opacity(0.10))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.purple.opacity(0.32)))
        .cornerRadius(7)
    }

    // MARK: - Local Generative VLM Picker Section

    private func friendlyLocalVLMName(_ modelID: String) -> String {
        var short = modelID
        if let slash = short.lastIndex(of: "/") {
            short = String(short[short.index(after: slash)...])
        }
        short = short.replacingOccurrences(of: "-Instruct", with: "")
        for bits in ["4bit", "6bit", "8bit", "fp16", "bf16"] {
            if short.lowercased().hasSuffix("-\(bits)") {
                short = String(short.dropLast(bits.count + 1)) + " (\(bits))"
                break
            }
        }
        return short
    }

    private var cloudRateLimitAndAuditBar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("☁️ 雲端糾錯上限")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(.blue)
                Spacer()
                Text("最多每")
                    .font(.system(size: 9.5))
                    .foregroundColor(.secondary)
                Picker("", selection: $model.cloudMinIntervalSeconds) {
                    Text("5s").tag(5.0)
                    Text("10s").tag(10.0)
                    Text("15s").tag(15.0)
                    Text("30s").tag(30.0)
                    Text("60s").tag(60.0)
                }
                .labelsHidden()
                .controlSize(.mini)
                .frame(width: 54)
                Text("問一次")
                    .font(.system(size: 9.5))
                    .foregroundColor(.secondary)
            }
            if !model.lastCloudAuditSummary.isEmpty {
                Text(model.lastCloudAuditSummary)
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundColor(.white.opacity(0.88))
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(Color.blue.opacity(0.10))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.blue.opacity(0.32)))
    }

    private var autoWaypointHabitBar: some View {
        HStack(spacing: 6) {
            Toggle(isOn: $model.autoWaypointHabitEnabled) {
                Text("🗺️ 自動設導航")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(model.autoWaypointHabitEnabled ? .cyan : .secondary)
            }
            .toggleStyle(.checkbox)
            .help("漫遊或開車超過 12 秒沒有 GPS 導航線時，自動按 Touchpad 開地圖設點")

            Spacer()

            if model.isSettingMapWaypoint {
                Text("設定中...")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
            } else if model.hasActiveGPSRoute {
                Text("● GPS已鎖定")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.mint)
            } else {
                Text("無路線 \(Int(model.noGPSRouteSeconds))s")
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(.orange)
            }

            Button("設導航點") {
                model.triggerAutoSetWaypoint()
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(!model.isConnected || model.isSettingMapWaypoint)
            .help("立刻按 Touchpad 開地圖、移動游標按 ✕ 設下亮青色導航點並返回遊戲")
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(Color.cyan.opacity(0.08))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.cyan.opacity(0.28)))
    }

    private var localVLMPickerSection: some View {
        let isEnabled = model.isLocalMetaVLMEnabled
        let isActive = model.shouldRunLocalMetaVLM
        let options: [String] = {
            var list = model.availableLocalMetaVLMs
            if isEnabled && !list.contains(model.localMetaVLMModelID) {
                list.insert(model.localMetaVLMModelID, at: 0)
            }
            return list
        }()

        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text("🧠 本地生成 VLM")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(isActive ? .mint : (isEnabled ? .cyan : .secondary))
                Spacer()
                Text(model.localMetaVLMStatus)
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(isActive ? .mint : .secondary)
                    .lineLimit(1)
                if model.localMetaLatencyMs > 0 && !model.localMetaVLMStatus.contains("ms") {
                    Text("\(Int(model.localMetaLatencyMs.rounded()))ms")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.mint)
                }
                Button {
                    model.refreshAvailableLocalMetaVLMs()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10))
                }
                .buttonStyle(.borderless)
                .help("重新掃描本機 HuggingFace 快取與本地 VLM 伺服器模型清單")
            }

            HStack(spacing: 6) {
                Picker("", selection: $model.localMetaVLMModelID) {
                    ForEach(options, id: \.self) { id in
                        Text(friendlyLocalVLMName(id)).tag(id)
                    }
                    Text("關閉本地 VLM").tag("disabled")
                }
                .labelsHidden()
                .controlSize(.small)

                if isEnabled {
                    Picker("", selection: $model.localMetaVLMIntervalSeconds) {
                        Text("3s").tag(3.0)
                        Text("5s").tag(5.0)
                        Text("8s").tag(8.0)
                        Text("10s").tag(10.0)
                    }
                    .labelsHidden()
                    .controlSize(.small)
                    .frame(width: 56)
                    .help("本地 VLM 推論間隔秒數（送出紫色 4 合 1 戰術圖）")
                }
            }

            if !model.localMetaObservation.isEmpty {
                Text(model.localMetaObservation)
                    .font(.system(size: 10))
                    .foregroundColor(.white.opacity(0.86))
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(isActive ? Color.mint.opacity(0.10) : Color.white.opacity(0.04))
        .overlay(
            RoundedRectangle(cornerRadius: 7)
                .stroke(isActive ? Color.mint.opacity(0.40) : Color.white.opacity(0.10), lineWidth: 1)
        )
        .cornerRadius(7)
    }

    private var metaLoopBadgeView: some View {
        let isLocalMeta = model.shouldRunLocalMetaVLM
        let isCloudMeta = model.isMetaAgentEnabled && !isLocalMeta
        let iconText = isLocalMeta ? "🏠 本地VLM" : "🧠 Meta"
        let metricText: String
        let detailText: String
        let badgeTint: Color

        if isLocalMeta {
            metricText = model.localMetaVLMStatus
            detailText = model.lastMetaHandling.isEmpty
                ? (model.localMetaObservation.isEmpty ? "純本地 VLM 觀察與微目標就緒（$0 雲端費）" : model.localMetaObservation)
                : model.lastMetaHandling
            badgeTint = .mint
        } else if isCloudMeta {
            metricText = model.metaAgentCallCount > 0
                ? "#\(model.metaAgentCallCount) • \(model.metaAgentLastLatencyMs)ms • +\(model.activeDynamicQuestions.count)題"
                : "就緒"
            detailText = model.lastMetaHandling.isEmpty
                ? "策略：\(model.metaAgentSpeedPolicy)"
                : "\(model.lastMetaHandling) [\(model.metaAgentSpeedPolicy)]"
            badgeTint = .purple
        } else {
            metricText = "已關閉"
            detailText = "純本地執行（已停止雲端 Meta / 定期策略請求）"
            badgeTint = .gray
        }

        return loopBadge(
            icon: iconText,
            metric: metricText,
            detail: detailText,
            tint: badgeTint
        )
    }

    // MARK: - Right Sidebar: Zero-Jitter Fixed-Height Decision Node Inspector + Actions + Trace

    private var rightSidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            // 1. Compact Collapsible Immediate Actions Stream (fixed 30pt header; fixed 180pt drawer when expanded)
            Button(action: {
                withAnimation(.easeInOut(duration: 0.14)) {
                    isActionsExpanded.toggle()
                }
            }) {
                HStack(spacing: 8) {
                    Image(systemName: isActionsExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(.secondary)
                        .frame(width: 12)
                    Text("即時動作流")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundColor(.white)
                    Spacer()
                    Text("\(model.stats.requests) 步")
                        .font(.system(size: 10, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 12)
                .frame(height: 30)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .background(Color.white.opacity(isActionsExpanded ? 0.04 : 0.015))

            if isActionsExpanded {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        if model.decisions.isEmpty {
                            Text("點擊上方「▶ 開始 AI」，AI 會依目標自動遊玩並記錄動作。")
                                .font(.system(size: 11))
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.top, 16)
                                .padding(.horizontal, 10)
                        } else {
                            ForEach(model.decisions, id: \.step) { ev in
                                VStack(alignment: .leading, spacing: 3) {
                                    HStack {
                                        Text("#\(ev.step) • \(ev.timestamp)")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(.secondary)
                                        Text(ev.isLive ? "LIVE" : "DRY")
                                            .font(.system(size: 9, weight: .bold))
                                            .padding(.horizontal, 4)
                                            .padding(.vertical, 1)
                                            .background(ev.isLive ? Color.red.opacity(0.25) : Color.orange.opacity(0.25))
                                            .foregroundColor(ev.isLive ? .red : .orange)
                                            .cornerRadius(99)
                                        Spacer()
                                        Text("\(ev.latencyMs)ms")
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }
                                    HStack(spacing: 4) {
                                        if ev.keys.isEmpty {
                                            Text("wait")
                                                .font(.system(size: 10, weight: .bold))
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 1.5)
                                                .background(Color.gray.opacity(0.25))
                                                .cornerRadius(99)
                                        } else {
                                            ForEach(ev.keys, id: \.self) { k in
                                                Text(k)
                                                    .font(.system(size: 10, weight: .bold))
                                                    .padding(.horizontal, 6)
                                                    .padding(.vertical, 1.5)
                                                    .background(Color.blue.opacity(0.28))
                                                    .foregroundColor(.cyan)
                                                    .cornerRadius(99)
                                            }
                                        }
                                        Text(String(format: "%.2fs", ev.duration))
                                            .font(.system(size: 10))
                                            .foregroundColor(.secondary)
                                        Spacer()
                                    }
                                    Text(ev.observation)
                                        .font(.system(size: 10.5))
                                        .foregroundColor(.primary)
                                        .lineLimit(2)
                                }
                                .padding(7)
                                .background(Color.white.opacity(0.05))
                                .cornerRadius(7)
                            }
                        }
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                }
                .frame(height: 180)
                .background(Color.black.opacity(0.18))
            }

            if let err = model.errorMessage {
                Divider().background(Color.red.opacity(0.35))
                HStack(spacing: 6) {
                    Text("⚠️ \(err)")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(Color(red: 1.0, green: 0.78, blue: 0.78))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer(minLength: 2)
                    Button("複製") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(err, forType: .string)
                    }
                    .font(.system(size: 9, weight: .semibold))
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    Button("✕") { model.errorMessage = nil }
                        .font(.system(size: 9.5, weight: .bold))
                        .buttonStyle(.plain)
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 8)
                .frame(height: 26)
                .background(Color.red.opacity(0.16))
            }

            Divider().background(Color.white.opacity(0.08))

            // 2. Fixed-Height 3-Box Decision Node Inspector (Input / Output / Next Nodes — fills 100% remaining height with ZERO jitter!)
            JevDecisionFlowGraphView(model: model, inspectorOnly: true)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(Color(red: 0.06, green: 0.08, blue: 0.125))
    }

    // MARK: - Top-Bar Modal Sheets (Engine Monitor & Mission Goals)

    private var engineMonitorSheetView: some View {
        VStack(spacing: 0) {
            HStack {
                Text("⚙️ 引擎與監控設定")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                Text("\(model.enginePreset.shortTag) • \(model.localJevHealthStatus)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.cyan)
                Button("完成 / 關閉") {
                    showEngineMonitorSheet = false
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(Color(red: 0.06, green: 0.08, blue: 0.125))

            Divider().background(Color.white.opacity(0.12))

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        HStack(spacing: 5) {
                            Text("CL")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundColor(.secondary)
                            Text(model.activeContextLibrary.displayNameZh)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(.cyan)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.white.opacity(0.05))
                        .cornerRadius(7)

                        Picker("", selection: $model.paceSeconds) {
                            Text("50 FPS").tag(0.02)
                            Text("30 FPS").tag(0.033)
                            Text("20 FPS").tag(0.05)
                            Text("10 FPS").tag(0.10)
                            Text("4 FPS").tag(0.25)
                        }
                        .labelsHidden()
                        .frame(width: 90)
                    }

                    HStack(spacing: 8) {
                        Picker("", selection: Binding(
                            get: { model.enginePreset },
                            set: { model.applyEnginePreset($0) }
                        )) {
                            ForEach(StudioEnginePreset.allCases) { preset in
                                Text(preset.displayNameZh).tag(preset)
                            }
                        }
                        .labelsHidden()

                        Text("糾錯頻率")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(model.enginePreset.allowsCloud ? .cyan : .secondary.opacity(0.45))

                        Picker("", selection: $model.metaAgentIntervalSeconds) {
                            Text("1s").tag(1.0)
                            Text("2s").tag(2.0)
                            Text("5s").tag(5.0)
                            Text("10s").tag(10.0)
                        }
                        .labelsHidden()
                        .frame(width: 64)
                        .disabled(!model.enginePreset.allowsCloud)
                        .opacity(model.enginePreset.allowsCloud ? 1.0 : 0.45)
                        .help(model.enginePreset.allowsCloud ? "雲端糾錯頻率" : "僅在雲端糾錯模式啟用時可調整")
                    }

                    localVLMPickerSection
                    autoWaypointHabitBar

                    if model.enginePreset.allowsCloud {
                        cloudRateLimitAndAuditBar
                    }
                    if model.model == "local-policy-studio-30hz" {
                        policyStudioHotSwapBar
                    }
                    multiBranchRouterBar
                    localModelManagerCard

                    VStack(spacing: 5) {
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
                        metaLoopBadgeView
                    }

                    HStack(spacing: 8) {
                        if model.lastANE.depthAvailable {
                            statPill("3D", String(format: "L%d/C%d/R%d", Int(model.lastANE.depthLeftOpen * 100), Int(model.lastANE.depthCenterOpen * 100), Int(model.lastANE.depthRightOpen * 100)), color: model.lastANE.frontCollisionRisk ? .red : .mint)
                        }
                        statPill("變化", String(format: "%.1f%%", model.currentPixelDiff * 100), color: model.stuckLowDiffSeconds >= 0.8 ? .orange : .green)
                        statPill("費用", String(format: "$%.5f", model.stats.estimatedCostUSD), color: .green)
                        Spacer()
                        Button("歸零統計") { model.resetStats() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }
                .padding(16)
            }
        }
        .frame(width: 620, height: 620)
        .background(Color(red: 0.045, green: 0.060, blue: 0.095))
        .preferredColorScheme(.dark)
    }

    private var missionGoalsSheetView: some View {
        VStack(spacing: 0) {
            HStack {
                Text("🎯 長期與短期目標設定")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                Button(model.isRequestingAdvice ? "思考中..." : "🧠 立即思考") {
                    model.requestAIAdvice()
                }
                .buttonStyle(.bordered)
                .tint(.purple)
                .controlSize(.small)
                .disabled(model.isRequestingAdvice || !model.isConnected)

                Button("完成 / 關閉") {
                    showMissionGoalsSheet = false
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(Color(red: 0.06, green: 0.08, blue: 0.125))

            Divider().background(Color.white.opacity(0.12))

            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("長期目標（Long-Term Goal • 僅由您編輯）")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.cyan)
                        TextField("輸入長期目標...", text: $model.longTermGoal)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12.5))
                            .onChange(of: model.longTermGoal) { _, _ in
                                model.notifyGoalEdited()
                            }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("短期目標（Short-Term Goal • 僅由您編輯，AI 不會修改）")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.mint)
                        TextField("輸入短期目標...", text: $model.shortTermGoal)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12.5))
                            .onChange(of: model.shortTermGoal) { _, _ in
                                model.notifyGoalEdited()
                            }
                    }

                    Divider().background(Color.white.opacity(0.10))

                    VStack(alignment: .leading, spacing: 5) {
                        Text("🧠 AI 當前超短期意圖（Micro-Goal • 由 AI 依您的目標自動推算）")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.purple)
                        Text("意圖：\(model.microGoal.isEmpty ? "（待命中）" : model.microGoal)")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundColor(.cyan)
                        if !model.microThought.isEmpty {
                            Text(model.microThought)
                                .font(.system(size: 11))
                                .foregroundColor(.white.opacity(0.85))
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.white.opacity(0.05))
                                .cornerRadius(7)
                        }
                    }

                    if let proposal = model.pendingProposal {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("💡 AI 目標變更提案（待您核准）")
                                    .font(.system(size: 12, weight: .bold))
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
                                Button("✓ 核准套用") { model.approveProposal() }
                                    .buttonStyle(.borderedProminent)
                                    .tint(.green)
                                    .controlSize(.small)
                                Button("✕ 維持我的規劃") { model.dismissProposal() }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                            }
                        }
                        .padding(10)
                        .background(Color.yellow.opacity(0.11))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.yellow.opacity(0.45)))
                        .cornerRadius(8)
                    }
                }
                .padding(16)
            }
        }
        .frame(width: 560, height: 480)
        .background(Color(red: 0.045, green: 0.060, blue: 0.095))
        .preferredColorScheme(.dark)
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
        .frame(maxWidth: .infinity, minHeight: 46, maxHeight: 46)
        .background(Color(red: 0.071, green: 0.094, blue: 0.149))
        .clipped()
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
    private enum DebugPanelID: String, CaseIterable, Identifiable {
        case gameVideo
        case modelOutputs
        case intentChain
        case vlmLiveIO
        case flowGraph
        case splitTimeline

        var id: String { rawValue }

        static let defaultOrder: [DebugPanelID] = [
            .gameVideo, .flowGraph, .intentChain, .modelOutputs, .vlmLiveIO, .splitTimeline
        ]

        static func loadOrder() -> [DebugPanelID] {
            guard let saved = UserDefaults.standard.stringArray(forKey: "ps5aistudio.debugPanelOrder") else {
                return defaultOrder
            }
            var parsed = saved.compactMap { DebugPanelID(rawValue: $0) }
            for item in defaultOrder where !parsed.contains(item) {
                parsed.append(item)
            }
            return parsed
        }
    }

    private struct DebugPanelDropDelegate: DropDelegate {
        let target: DebugPanelID
        @Binding var order: [DebugPanelID]
        @Binding var dragged: DebugPanelID?
        let onSave: () -> Void

        func dropEntered(info: DropInfo) {
            guard let dragged, dragged != target,
                  let fromIdx = order.firstIndex(of: dragged),
                  let toIdx = order.firstIndex(of: target) else { return }
            withAnimation(.easeInOut(duration: 0.16)) {
                order.move(fromOffsets: IndexSet(integer: fromIdx), toOffset: toIdx > fromIdx ? toIdx + 1 : toIdx)
            }
            onSave()
        }

        func performDrop(info: DropInfo) -> Bool {
            dragged = nil
            onSave()
            return true
        }
    }

    // Clean Debug defaults: Pure 16:9 Game Video (ZERO driving HUD / lane / YOLO overlays & Depth heatmap OFF by default).
    @State private var showGameVideo: Bool = true
    @State private var showCVOverlay: Bool = false
    @State private var showLaneOverlay: Bool = false
    @State private var showYoloOverlay: Bool = false
    @State private var showModelOutputsPanel: Bool = true
    @State private var showFlowGraph: Bool = true
    @State private var showIntentChainPanel: Bool = true
    @State private var intentFilterMode: String = "all" // "all" | "major" | "s005"
    @State private var showObjectsPanel: Bool = true
    @State private var showJevIO: Bool = false
    @State private var showTimeline: Bool = false
    @State private var showAlignedFrames: Bool = false
    @State private var selectedAlignedSeq: Int? = nil
    @State private var panelOrder: [DebugPanelID] = DebugPanelID.loadOrder()
    @State private var draggedPanel: DebugPanelID? = nil
    @State private var closedPanels: Set<DebugPanelID> = [.flowGraph, .intentChain, .vlmLiveIO, .splitTimeline]
    @State private var heroRowHeight: CGFloat = {
        let saved = UserDefaults.standard.double(forKey: "ps5aistudio.heroRowHeight")
        return saved >= 170 ? CGFloat(saved) : 310
    }()
    @State private var heroHeightDragBase: CGFloat? = nil
    @State private var isHoveringHeightSplitter: Bool = false
    @State private var heroLeftWidthRatio: CGFloat = 0 // 0 = auto 16:9 from height; >0 = custom user ratio
    @State private var heroWidthDragBase: CGFloat? = nil
    @State private var isHoveringWidthSplitter: Bool = false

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
                if isCompact {
                    HStack(spacing: 6) {
                        Text("Debug")
                            .font(.system(size: 13, weight: .bold))
                        if model.isConnected {
                            Text("\(model.streamFPS)/\(model.renderFPS) FPS")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(.mint)
                        }
                        Spacer()
                        Button("精簡") { onClose() }
                            .keyboardShortcut(.cancelAction)
                    }
                }

                if isCompact {
                    // TIER 3: Priority-Filtered Compact Mode (Game Video on top + right CV overlay + collapsible panels)
                    ScrollView {
                        VStack(alignment: .leading, spacing: 10) {
                            panelToggleBar(showJevIOToggle: false)
                            if showGameVideo {
                                gameVideoWithRightCVOverlay
                            }
                            collapsiblePanel(title: "🔀 多分支決策流程圖 ＋ 契約總表", isExpanded: $showFlowGraph, tint: .cyan) {
                                ScrollView(.horizontal, showsIndicators: false) {
                                    JevDecisionFlowGraphView(model: model)
                                        .frame(minWidth: 860, minHeight: 340, maxHeight: 340)
                                }
                                .frame(height: 340)
                            }
                            collapsiblePanel(title: "📦 感測器／手把 ＋ 偵測物件清單", isExpanded: $showObjectsPanel, tint: .orange) {
                                ocrAndObjectsSection(stacked: true)
                            }
                        }
                    }
                } else if useTabs {
                    // TIER 2: Auto 4-Tab Mode (Medium window or user requested historical split-pane tabs)
                    Picker("Debug 檢視", selection: $mainTab) {
                        Text("🎛️ 綜合決策 & 3D").tag(0)
                        Text("⚡ 本地 Jev (\(model.localJevDebugHistory.count))").tag(1)
                        Text("☁️ 雲端 API (\(model.cloudDebugHistory.count))").tag(2)
                        Text("🧭 意圖因果 (\(model.recentIntentEvents.count))").tag(4)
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
                    } else if mainTab == 4 {
                        intentCausalTraceTab
                    } else {
                        unifiedTimelineTab
                    }
                } else {
                    // TIER 1: Wide Unified All-in-One Live Dashboard (NO tab switching required!)
                    liveOverviewTab(showAllInOneExtras: true)
                }
            }
            .padding(0)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(red: 0.043, green: 0.059, blue: 0.090))
            .preferredColorScheme(.dark)
            .onAppear { model.setDebugPreviewActive(true) }
            .onDisappear { model.setDebugPreviewActive(false) }
        }
    }

    private var filteredIntentEvents: [IntentChangeEvent] {
        model.recentIntentEvents.filter { ev in
            switch intentFilterMode {
            case "major":
                return ev.changedFields.contains(where: { $0 == "domain" || $0 == "intent" || $0 == "branch" || $0 == "gate" })
            case "s005":
                return ev.triggerSource.contains("S005") || ev.triggerSource.contains("QTE") || ev.triggerSource.contains("Watchdog")
            default:
                return true
            }
        }
    }

    private func stageColor(_ tint: String) -> Color {
        switch tint {
        case "cyan": return .cyan
        case "blue": return .blue
        case "orange": return .orange
        case "red": return .red
        case "purple": return .purple
        case "green": return .green
        default: return .gray
        }
    }

    /// Always-visible, fixed-height Goal -> Intent Action Chain + Pipeline Stage Progress Strip (Zero Layout Jitter)
    private var liveActionChainStrip: some View {
        let snap = model.currentActionChainSnapshot
        return VStack(alignment: .leading, spacing: 3) {
            // Row 1: Goal + Step-by-Step Intent Action Chain ("走到哪")
            HStack(spacing: 6) {
                Text(snap.goalModeZh)
                    .font(.system(size: 9.5, weight: .bold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.20))
                    .foregroundColor(.cyan)
                    .cornerRadius(4)
                    .fixedSize()

                Text("🎯 \(snap.shortTermGoal.isEmpty ? "自由探索" : snap.shortTermGoal)")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundColor(.white)
                    .lineLimit(1)
                    .frame(maxWidth: 210, alignment: .leading)

                Text("步進 \(min(snap.currentStepIndex + 1, max(1, snap.totalSteps)))/\(max(1, snap.totalSteps))")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.yellow)
                    .fixedSize()

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(Array(snap.steps.enumerated()), id: \.element.id) { idx, step in
                            let isAct = (step.status == "active" || step.status == "preempted")
                            let isDone = (step.status == "done")
                            let stepCol: Color = step.status == "preempted" ? .orange : (isAct ? .green : (isDone ? .cyan : .gray))
                            HStack(spacing: 3) {
                                Text(step.status == "preempted" ? "⚡" : (isAct ? "▶" : (isDone ? "✓" : "○")))
                                    .font(.system(size: 8.5, weight: .bold))
                                Text(step.titleZh)
                                    .font(.system(size: 9.5, weight: isAct ? .bold : .medium))
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(stepCol.opacity(isAct ? 0.28 : (isDone ? 0.14 : 0.08)))
                            .foregroundColor(isAct ? .white : (isDone ? .cyan : .secondary))
                            .overlay(
                                RoundedRectangle(cornerRadius: 5)
                                    .stroke(stepCol.opacity(isAct ? 0.95 : 0.25), lineWidth: isAct ? 1.2 : 0.7)
                            )
                            .cornerRadius(5)
                            .help("\(step.intentId) (\(step.s0Type)) · \(step.detailZh)")

                            if idx < snap.steps.count - 1 {
                                Text("→")
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundColor(isDone ? .cyan.opacity(0.8) : .secondary.opacity(0.45))
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                Button {
                    panelVisibilityBinding(.intentChain).wrappedValue.toggle()
                } label: {
                    Text(isPanelVisible(.intentChain) ? "收起除錯" : "🧭 切換除錯(\(model.recentIntentEvents.count))")
                        .font(.system(size: 9.5, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.orange.opacity(isPanelVisible(.intentChain) ? 0.30 : 0.16))
                        .foregroundColor(.orange)
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
            }
            .frame(height: 22)

            // Row 2: Live Pipeline Activation ("啟動到哪") + Latest Intent Change Flash
            HStack(spacing: 5) {
                ForEach(Array(snap.pipelineStages.enumerated()), id: \.element.id) { idx, st in
                    let col = stageColor(st.tint)
                    HStack(spacing: 3) {
                        Circle()
                            .fill(st.active ? col : Color.gray.opacity(0.35))
                            .frame(width: 5, height: 5)
                        Text(st.code)
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(st.active ? col : .secondary)
                        Text(st.valueZh)
                            .font(.system(size: 9, weight: .medium, design: .monospaced))
                            .foregroundColor(st.active ? .white : .secondary)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(col.opacity(st.active ? 0.14 : 0.05))
                    .cornerRadius(4)
                    .frame(maxWidth: idx == 5 ? 185 : 148, alignment: .leading)

                    if idx < snap.pipelineStages.count - 1 {
                        Text("›")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundColor(.secondary.opacity(0.5))
                    }
                }

                Spacer(minLength: 4)

                HStack(spacing: 4) {
                    Text("🔄")
                        .font(.system(size: 9))
                    Text(snap.lastTransitionSummary)
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.yellow)
                        .lineLimit(1)
                    if snap.lastTransitionAgeSec >= 0 {
                        Text(String(format: "(%.1fs前)", snap.lastTransitionAgeSec))
                            .font(.system(size: 8.5, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }
                .frame(maxWidth: 280, alignment: .trailing)
                .help(snap.lastTransitionReason.isEmpty ? snap.lastTransitionSummary : "[\(snap.lastTransitionSource)] \(snap.lastTransitionReason)")
            }
            .frame(height: 20)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, minHeight: 52, maxHeight: 52, alignment: .leading)
        .background(Color(red: 0.055, green: 0.078, blue: 0.125))
        .overlay(
            Rectangle()
                .frame(height: 1)
                .foregroundColor(Color.cyan.opacity(0.22)),
            alignment: .bottom
        )
    }

    private var intentCausalTraceTab: some View {
        let snap = model.currentActionChainSnapshot
        let events = filteredIntentEvents
        return VStack(alignment: .leading, spacing: 8) {
            // Top Summary: Goal -> Domain -> Intent -> Action -> Gate + Latest Transition Reason
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                    Text("🧭 目標・意圖動作鏈與即時切換除錯")
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundColor(.cyan)
                    Text("\(snap.goalModeZh) · 步驟 \(min(snap.currentStepIndex + 1, max(1, snap.totalSteps)))/\(max(1, snap.totalSteps))")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.blue.opacity(0.22))
                        .foregroundColor(.cyan)
                        .cornerRadius(4)
                    Spacer()
                    HStack(spacing: 4) {
                        filterPill("全部 (\(model.recentIntentEvents.count))", tag: "all")
                        filterPill("僅意圖/大類切換", tag: "major")
                        filterPill("僅搶佔/看門狗", tag: "s005")
                    }
                    if !model.intentTraceLogPath.isEmpty {
                        Text(URL(fileURLWithPath: model.intentTraceLogPath).lastPathComponent)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                    }
                }

                // Step-by-step Chain Detail Cards
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Array(snap.steps.enumerated()), id: \.element.id) { idx, step in
                            let isAct = (step.status == "active" || step.status == "preempted")
                            let isDone = (step.status == "done")
                            let col: Color = step.status == "preempted" ? .orange : (isAct ? .green : (isDone ? .cyan : .gray))
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 4) {
                                    Text("#\(idx + 1)")
                                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                                        .foregroundColor(col)
                                    Text(step.titleZh)
                                        .font(.system(size: 10.5, weight: .bold))
                                        .foregroundColor(isAct ? .white : (isDone ? .cyan : .secondary))
                                    Spacer(minLength: 2)
                                    Text(step.s0Type)
                                        .font(.system(size: 8.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }
                                Text(step.detailZh)
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundColor(isAct ? .yellow : .secondary)
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .frame(width: 146, alignment: .leading)
                            .background(col.opacity(isAct ? 0.22 : (isDone ? 0.10 : 0.05)))
                            .overlay(RoundedRectangle(cornerRadius: 7).stroke(col.opacity(isAct ? 0.9 : 0.28), lineWidth: isAct ? 1.4 : 0.8))
                            .cornerRadius(7)
                        }
                    }
                }

                if !snap.lastTransitionReason.isEmpty {
                    HStack(spacing: 6) {
                        Text("⚡ 最新切換 [\(snap.lastTransitionSource)]")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(.orange)
                        Text(snap.lastTransitionSummary)
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(.yellow)
                            .lineLimit(1)
                        Text("— \(snap.lastTransitionReason)")
                            .font(.system(size: 10.5))
                            .foregroundColor(.white.opacity(0.9))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.orange.opacity(0.10))
                    .cornerRadius(6)
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)

            if events.isEmpty {
                VStack(spacing: 8) {
                    Text(model.recentIntentEvents.isEmpty ? "尚未記錄意圖切換事件" : "此篩選條件下無紀錄")
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundColor(.secondary)
                    Text("啟動 AI 後，每次 Domain / 原子意圖 / 分支 / 動作 / 安全閘改變，都會即時更新並寫入 logs/intent_trace_*.jsonl。")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity, minHeight: 110)
                .padding(16)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 6) {
                        ForEach(events) { ev in
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("#\(ev.id) t=\(String(format: "%.1fs", ev.elapsedSec)) (\(ev.timestamp))")
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundColor(.cyan)
                                    Spacer()
                                    Text("\(ev.triggerSource)\(ev.changedFields.isEmpty ? "" : " · " + ev.changedFields.joined(separator: ","))")
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(ev.triggerSource.contains("S005") ? Color.orange.opacity(0.25) : Color.blue.opacity(0.22))
                                        .foregroundColor(ev.triggerSource.contains("S005") ? .orange : .cyan)
                                        .cornerRadius(4)
                                }
                                Text("大類: \(ev.fromDomain) → \(ev.toDomain)  |  意圖: \(ev.fromIntent) → \(ev.toIntent)  |  安全閘: \(ev.toGate)")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.yellow)
                                if ev.changedFields.contains("action") || ev.changedFields.contains("branch") {
                                    Text("分支: \(ev.fromBranch) → \(ev.toBranch)  |  動作: \(ev.fromAction) → \(ev.toAction)")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.green)
                                }
                                Text("💡 原因：\(ev.reasonZh)")
                                    .font(.system(size: 11.5))
                                    .foregroundColor(.white)
                                Text("📊 Depth=\(ev.sensors.depthL)/\(ev.sensors.depthC)/\(ev.sensors.depthR)% · ★=\(ev.sensors.wantedStars)(\(ev.sensors.starState)) · Heat=\(ev.sensors.heatFlags) · Comp=\(ev.sensors.compassCardinal)(\(ev.sensors.compassHeadingDeg)°) · diff=\(ev.sensors.pixelDiff) · TX: \(ev.sensors.txSummary)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                            .padding(8)
                            .background(Color.white.opacity(ev.eventType == "heartbeat" ? 0.03 : 0.06))
                            .cornerRadius(8)
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func filterPill(_ title: String, tag: String) -> some View {
        Button {
            intentFilterMode = tag
        } label: {
            Text(title)
                .font(.system(size: 9.5, weight: .bold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(intentFilterMode == tag ? Color.cyan.opacity(0.28) : Color.white.opacity(0.06))
                .foregroundColor(intentFilterMode == tag ? .cyan : .secondary)
                .cornerRadius(4)
        }
        .buttonStyle(.plain)
    }

    private func savePanelOrder() {
        UserDefaults.standard.set(panelOrder.map(\.rawValue), forKey: "ps5aistudio.debugPanelOrder")
    }

    private func movePanel(_ id: DebugPanelID, direction: Int) {
        guard let idx = panelOrder.firstIndex(of: id) else { return }
        let newIdx = idx + direction
        guard newIdx >= 0 && newIdx < panelOrder.count else { return }
        withAnimation(.easeInOut(duration: 0.16)) {
            panelOrder.swapAt(idx, newIdx)
        }
        savePanelOrder()
    }

    private func closePanel(_ id: DebugPanelID) {
        withAnimation(.easeInOut(duration: 0.16)) {
            _ = closedPanels.insert(id)
        }
    }

    private func isPanelVisible(_ id: DebugPanelID) -> Bool {
        !closedPanels.contains(id)
    }

    private func panelVisibilityBinding(_ id: DebugPanelID) -> Binding<Bool> {
        Binding(
            get: { !closedPanels.contains(id) },
            set: { visible in
                if visible {
                    closedPanels.remove(id)
                } else {
                    closedPanels.insert(id)
                }
            }
        )
    }

    @ViewBuilder
    private func renderOrderedPanel(_ id: DebugPanelID, showAllInOneExtras: Bool) -> some View {
        if isPanelVisible(id) {
            switch id {
            case .gameVideo:
                // Frameless game video — no redundant title bar or border!
                if showGameVideo {
                    gameVideoWithRightCVOverlay
                }
            case .modelOutputs:
                movableDebugPanel(id: .modelOutputs, title: "🎛️ 各模型獨立輸出 ＋ 偵測物件清單 ＋ CV 截圖", isExpanded: $showModelOutputsPanel, tint: .cyan) {
                    VStack(alignment: .leading, spacing: 8) {
                        ModelOutputsAndLayersPanel(
                            model: model,
                            showLaneOverlay: $showLaneOverlay,
                            showYoloOverlay: $showYoloOverlay,
                            showDepthSidePanel: $showCVOverlay
                        )
                        HStack(alignment: .top, spacing: 10) {
                            detectedObjectsCard(stacked: false)
                            VStack(alignment: .leading, spacing: 6) {
                                Text("🖼️ CV 截圖（Depth3D ＋ 上方指南針/警力方位 ＋ 右上角 HUD）")
                                    .font(.system(size: 11.5, weight: .bold))
                                    .foregroundColor(.cyan)
                                HStack(alignment: .top, spacing: 8) {
                                    depthHeatmapCard
                                        .frame(maxWidth: .infinity)
                                    VStack(alignment: .leading, spacing: 4) {
                                        topCompassCropStrip
                                        topRightHUDCropStrip
                                        Text(String(format: "🔴 鎖環紅光: %.2f%% • 🟪 □脈衝: %.2f%% • 🚨 警燈: %@", model.lastDirectCV.redGlowRatio * 100, model.lastDirectCV.squarePinkRatio * 100, model.lastDirectCV.policeAlert ? "有" : "無"))
                                            .font(.system(size: 9.2, design: .monospaced))
                                            .foregroundColor(model.lastDirectCV.policeAlert ? .red : .secondary)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                }
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity, minHeight: 224, maxHeight: 224, alignment: .topLeading)
                            .background(Color.white.opacity(0.05))
                            .cornerRadius(8)
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.28)))
                        }
                    }
                }
            case .vlmLiveIO:
                movableDebugPanel(id: .vlmLiveIO, title: "🧠 選單 VLM 即時輸出（純選單/地圖代理 • 已移除 d1-omni）", isExpanded: $showJevIO, tint: .green) {
                    HStack(alignment: .top, spacing: 8) {
                        liveSnapshotCard(
                            title: "🧠 選單專屬 VLM (\(model.metaVLMDebugHistory.count))",
                            snapshot: model.lastMetaVLMSnapshot,
                            emptyText: "選單/地圖時啟動本地 VLM（遊戲中靜默不干擾 S0）...",
                            tint: .cyan
                        )
                        liveSnapshotCard(
                            title: "☁️ 雲端 VLM (\(model.cloudDebugHistory.count))",
                            snapshot: model.cloudDebugHistory.first,
                            emptyText: model.isMetaAgentEnabled ? "等待 Google Cloud API / Meta 回傳..." : "已關閉（精簡純本地模式）",
                            tint: .purple
                        )
                    }
                }
            case .flowGraph:
                movableDebugPanel(id: .flowGraph, title: "🔀 多分支即時決策流程圖 ＋ 各分支契約總表", isExpanded: $showFlowGraph, tint: .blue) {
                    JevDecisionFlowGraphView(model: model)
                }
            case .intentChain:
                movableDebugPanel(id: .intentChain, title: "🧭 目標・意圖動作鏈 ＋ 即時更換除錯 (\(model.recentIntentEvents.count))", isExpanded: $showIntentChainPanel, tint: .orange) {
                    intentCausalTraceTab
                        .frame(minHeight: 260, maxHeight: 340)
                }
            case .splitTimeline:
                if showAllInOneExtras {
                    movableDebugPanel(id: .splitTimeline, title: "📜 歷史紀錄（⚡ 本地 vs ☁️ 雲端 • 全部保留）", isExpanded: $showTimeline, tint: .purple) {
                        splitLocalCloudTimelinePanel
                    }
                }
            }
        }
    }

    private func movableDebugPanel<Content: View>(
        id: DebugPanelID,
        title: String,
        isExpanded: Binding<Bool>,
        tint: Color,
        @ViewBuilder content: () -> Content
    ) -> some View {
        let idx = panelOrder.firstIndex(of: id) ?? 0
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "line.3.horizontal")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.secondary)
                    .help("按住拖曳調整面板位置")

                Button {
                    isExpanded.wrappedValue.toggle()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: isExpanded.wrappedValue ? "chevron.down" : "chevron.right")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(tint)
                            .frame(width: 12)
                        Text(title)
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.white)
                            .lineLimit(1)
                    }
                }
                .buttonStyle(.plain)

                Spacer()

                Button {
                    movePanel(id, direction: -1)
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 9.5, weight: .bold))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .disabled(idx == 0)
                .help("往上移")

                Button {
                    movePanel(id, direction: 1)
                } label: {
                    Image(systemName: "arrow.down")
                        .font(.system(size: 9.5, weight: .bold))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .disabled(idx >= panelOrder.count - 1)
                .help("往下移")

                Button {
                    closePanel(id)
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .bold))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .help("關閉此面板（可從上方「面板：」按鈕重新開啟）")
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(tint.opacity(0.09))

            if isExpanded.wrappedValue {
                content()
            }
        }
        .onDrag {
            draggedPanel = id
            return NSItemProvider(object: id.rawValue as NSString)
        }
        .onDrop(
            of: [.plainText],
            delegate: DebugPanelDropDelegate(
                target: id,
                order: $panelOrder,
                dragged: $draggedPanel,
                onSave: savePanelOrder
            )
        )
    }

    /// Layout A — Tesla FSD Cockpit:
    /// - Left Column (~60% width): Pixel-tight 16:9 Game Video (ZERO black bars!) stacked cleanly above 6-Stage Decision Tree.
    /// - Right Column (~40% width, FULL 100% height): 4-Row Telemetry Tower (Intent LEDs -> BEV+Gamepad+Depth3D -> Perception+Objects -> Full-Width xPU 60f).
    private func liveOverviewTab(showAllInOneExtras: Bool) -> some View {
        let showVideo = isPanelVisible(.gameVideo) && showGameVideo
        let showModels = isPanelVisible(.modelOutputs)
        let lowerPanelIDs = panelOrder.filter { id in
            id != .gameVideo && id != .modelOutputs && isPanelVisible(id) && (id != .splitTimeline || showAllInOneExtras)
        }
        let isPureFullHeightFlowGraph = (lowerPanelIDs == [.flowGraph])
        let hasLeftColumn = showVideo || !lowerPanelIDs.isEmpty

        return GeometryReader { geo in
            let totalW = max(320, geo.size.width)
            let totalH = max(320, geo.size.height)
            let toggleBarH: CGFloat = 24
            let availContentH = max(240, totalH - toggleBarH)
            let vSplitW: CGFloat = (hasLeftColumn && showModels) ? 5 : 0
            let defaultLeftRatio: CGFloat = 0.55
            let minLeftW = max(340, totalW * 0.42)
            let maxLeftW = max(minLeftW, totalW * 0.72)
            let leftW: CGFloat = {
                if !hasLeftColumn { return 0 }
                if !showModels { return totalW }
                let ratio = heroLeftWidthRatio > 0 ? heroLeftWidthRatio : defaultLeftRatio
                return min(maxLeftW, max(minLeftW, floor(totalW * ratio)))
            }()
            let rightW: CGFloat = showModels ? max(320, totalW - leftW - vSplitW) : 0

            // Compute exact 16:9 height from leftW so there are ZERO top/bottom black letterbox bars!
            // When Decision Tree is collapsed (`lowerPanelIDs.isEmpty`), reserve the bottom strip for our
            // 3-Pane Spatial Simulator Inspector (1. Minimap Crop | 2. Depth Mask | 3. Obstacle Mask)!
            let exact16x9H = floor(leftW * 9.0 / 16.0)
            let showSpatialMaskLab = showVideo && lowerPanelIDs.isEmpty
            let hSplitH: CGFloat = (showVideo && (!lowerPanelIDs.isEmpty || showSpatialMaskLab)) ? 6 : 0
            let maxVideoH = max(180, availContentH - (showSpatialMaskLab ? 190 : 180) - hSplitH)
            let clampedVideoH: CGFloat = {
                if !showVideo { return 0 }
                let targetH = (heroRowHeight > 0 && abs(heroRowHeight - 310) > 2) ? heroRowHeight : exact16x9H
                return min(maxVideoH, max(180, targetH))
            }()

            VStack(spacing: 0) {
                panelToggleBar(showJevIOToggle: showAllInOneExtras)
                    .frame(height: toggleBarH)

                HStack(spacing: 0) {
                    // LEFT COLUMN (~59%): Edge-to-Edge 16:9 Game Video + 6-Stage Decision Tree directly below
                    if hasLeftColumn {
                        VStack(spacing: 0) {
                            if showVideo {
                                ZStack {
                                    Color.black
                                    HardwareVideoLayerView(decoder: model.decoder, isActive: true)
                                        .clipped()
                                    if (showLaneOverlay || showYoloOverlay) && !model.isPausedForVLM && model.activeBranch != .menuOCR {
                                        DrivingHUDLaneOverlayView(
                                            model: model,
                                            alwaysShowInDebug: showLaneOverlay,
                                            showLaneLayer: showLaneOverlay,
                                            showYoloLayer: showYoloOverlay
                                        )
                                    }
                                }
                                .frame(width: leftW, height: clampedVideoH)
                                .background(Color.black)
                                .clipped()
                            }

                            if showVideo && (!lowerPanelIDs.isEmpty || showSpatialMaskLab) {
                                // Draggable Horizontal Height Splitter (double-click snaps to exact 16:9 zero-black-bar height)
                                ZStack {
                                    Rectangle()
                                        .fill(isHoveringHeightSplitter || heroHeightDragBase != nil
                                              ? Color.cyan.opacity(0.36)
                                              : Color.white.opacity(0.08))
                                    Capsule()
                                        .fill(isHoveringHeightSplitter || heroHeightDragBase != nil
                                              ? Color.cyan
                                              : Color.white.opacity(0.35))
                                        .frame(width: 48, height: 2.5)
                                }
                                .frame(width: leftW, height: hSplitH)
                                .contentShape(Rectangle())
                                .help("上下拖曳調整遊戲畫面與決策樹高度（雙擊回復精準 16:9 無黑邊）")
                                .onHover { hovering in
                                    if hovering && !isHoveringHeightSplitter {
                                        isHoveringHeightSplitter = true
                                        NSCursor.resizeUpDown.push()
                                    } else if !hovering && isHoveringHeightSplitter {
                                        isHoveringHeightSplitter = false
                                        NSCursor.pop()
                                    }
                                }
                                .onDisappear {
                                    if isHoveringHeightSplitter {
                                        isHoveringHeightSplitter = false
                                        NSCursor.pop()
                                    }
                                }
                                .onTapGesture(count: 2) {
                                    withAnimation(.easeInOut(duration: 0.16)) {
                                        heroRowHeight = 310 // sentinel for exact 16:9 auto-fit
                                    }
                                    UserDefaults.standard.set(Double(310), forKey: "ps5aistudio.heroRowHeight")
                                }
                                .gesture(
                                    DragGesture(minimumDistance: 1)
                                        .onChanged { value in
                                            if heroHeightDragBase == nil {
                                                heroHeightDragBase = clampedVideoH
                                            }
                                            let nextH = (heroHeightDragBase ?? clampedVideoH) + value.translation.height
                                            heroRowHeight = min(maxVideoH, max(180, nextH))
                                        }
                                        .onEnded { _ in
                                            heroHeightDragBase = nil
                                            UserDefaults.standard.set(Double(heroRowHeight), forKey: "ps5aistudio.heroRowHeight")
                                        }
                                )
                            }

                            if showSpatialMaskLab {
                                spatialMaskLabStrip(width: leftW, height: max(150, availContentH - clampedVideoH - hSplitH))
                            } else if isPureFullHeightFlowGraph {
                                JevDecisionFlowGraphView(model: model, fillHeight: true)
                                    .frame(width: leftW, height: max(120, availContentH - clampedVideoH - hSplitH))
                            } else if !lowerPanelIDs.isEmpty {
                                ScrollView {
                                    VStack(alignment: .leading, spacing: 4) {
                                        ForEach(lowerPanelIDs) { panelID in
                                            renderOrderedPanel(panelID, showAllInOneExtras: showAllInOneExtras)
                                        }
                                    }
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 4)
                                }
                                .frame(width: leftW, height: max(120, availContentH - clampedVideoH - hSplitH))
                            }
                        }
                        .frame(width: leftW, height: availContentH, alignment: .top)
                    }

                    // Draggable Vertical Width Splitter between Left Cockpit & Right Telemetry Tower
                    if hasLeftColumn && showModels {
                        ZStack {
                            Rectangle()
                                .fill(isHoveringWidthSplitter || heroWidthDragBase != nil
                                      ? Color.cyan.opacity(0.45)
                                      : Color.white.opacity(0.09))
                            Capsule()
                                .fill(isHoveringWidthSplitter || heroWidthDragBase != nil
                                      ? Color.cyan
                                      : Color.white.opacity(0.32))
                                .frame(width: 2, height: 40)
                        }
                        .frame(width: vSplitW, height: availContentH)
                        .contentShape(Rectangle())
                        .help("左右拖曳調整主畫面與右側情報塔寬度（雙擊回復 59/41 黃金比例）")
                        .onHover { hovering in
                            if hovering && !isHoveringWidthSplitter {
                                isHoveringWidthSplitter = true
                                NSCursor.resizeLeftRight.push()
                            } else if !hovering && isHoveringWidthSplitter {
                                isHoveringWidthSplitter = false
                                NSCursor.pop()
                            }
                        }
                        .onDisappear {
                            if isHoveringWidthSplitter {
                                isHoveringWidthSplitter = false
                                NSCursor.pop()
                            }
                        }
                        .onTapGesture(count: 2) {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                heroLeftWidthRatio = 0
                                heroRowHeight = 310
                            }
                        }
                        .gesture(
                            DragGesture(minimumDistance: 1)
                                .onChanged { value in
                                    if heroWidthDragBase == nil {
                                        heroWidthDragBase = leftW
                                    }
                                    let nextW = (heroWidthDragBase ?? leftW) + value.translation.width
                                    let clamped = min(maxLeftW, max(minLeftW, nextW))
                                    heroLeftWidthRatio = clamped / max(1, totalW)
                                }
                                .onEnded { _ in
                                    heroWidthDragBase = nil
                                }
                        )
                    }

                    // RIGHT COLUMN (~41%, FULL 100% HEIGHT): Tesla FSD Telemetry Tower
                    if showModels {
                        ModelOutputsAndLayersPanel(
                            model: model,
                            showLaneOverlay: $showLaneOverlay,
                            showYoloOverlay: $showYoloOverlay,
                            showDepthSidePanel: $showCVOverlay,
                            compactSideMode: true
                        )
                        .frame(width: rightW, height: availContentH)
                    }
                }
                .frame(width: totalW, height: availContentH, alignment: .topLeading)
            }
            .frame(width: totalW, height: totalH, alignment: .topLeading)
        }
    }

    /// Dedicated 3-Pane Spacious Spatial Perception & Mask Inspector docked right below the 16:9 Game Video
    /// when Decision Tree is collapsed (ALL OPEN by default!):
    /// 1. Live Minimap Crop (for 1:1 visual alignment check against +10m/-3m BEV)
    /// 2. Live Depth Mask (4Hz ANE + 60fps Metal GPU with bottom-left minimap masked)
    /// 3. Live Obstacle Mask (Self / Own Driving Vehicle excluded; Depth Walls vs YOLO Movable Obstacles color-coded!)
    private func spatialMaskLabStrip(width: CGFloat, height: CGFloat) -> some View {
        let pad: CGFloat = 6
        let gap: CGFloat = 6
        let cardW = max(140, floor((width - pad * 2 - gap * 2) / 3.0))
        let cardH = max(120, height - pad * 2)

        return TimelineView(.periodic(from: .now, by: 1.0 / 30.0)) { _ in
            let compFPS = model.anePerceptor.latestCompositeDepthFPS
            HStack(spacing: gap) {
                // 1. Live Bottom-Left Minimap Crop
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 4) {
                        Text("🗺️ 1. 小地圖截圖")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.cyan)
                        Spacer()
                        Text(String(format: "箭頭 %+.0f°", model.lastDirectCV.purePursuitArrowDeg))
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    .padding(.horizontal, 6)
                    .padding(.top, 4)

                    GeometryReader { g in
                        ZStack {
                            Color.black
                            if let mm = model.decoder.latestMinimapCropCG() {
                                Image(nsImage: NSImage(cgImage: mm, size: NSSize(width: mm.width, height: mm.height)))
                                    .resizable()
                                    .interpolation(.medium)
                                    .aspectRatio(contentMode: .fit)
                                    .frame(width: g.size.width, height: g.size.height)
                                // Subtle alignment crosshair at player arrow anchor (50%, 74%)
                                Circle()
                                    .stroke(Color.green.opacity(0.85), lineWidth: 1.2)
                                    .frame(width: 12, height: 12)
                                    .position(x: g.size.width * 0.50, y: g.size.height * 0.74)
                            } else {
                                Text("等待小地圖畫面...")
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                    .padding(.horizontal, 4)
                    .padding(.bottom, 4)
                }
                .frame(width: cardW, height: cardH)
                .background(Color(red: 0.055, green: 0.072, blue: 0.115))
                .cornerRadius(6)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.cyan.opacity(0.32), lineWidth: 0.8))

                // 2. Live Depth Mask (4Hz ANE + 60fps Metal GPU, bottom-left minimap masked)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 4) {
                        Text(String(format: "🧱 3. Depth 遮罩 • %.0ffps", compFPS))
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(.mint)
                        Spacer()
                        Text("小地圖屏蔽")
                            .font(.system(size: 8.5, weight: .semibold))
                            .foregroundColor(.mint.opacity(0.75))
                    }
                    .padding(.horizontal, 6)
                    .padding(.top, 4)

                    GeometryReader { g in
                        ZStack {
                            Color.black
                            if let hm = model.anePerceptor.latestDepthHeatmap() {
                                Image(nsImage: NSImage(cgImage: hm, size: NSSize(width: hm.width, height: hm.height)))
                                    .resizable()
                                    .interpolation(.medium)
                                    .aspectRatio(contentMode: .fit)
                                    .frame(width: g.size.width, height: g.size.height)
                            } else {
                                Text("等待 Depth 4Hz+GPU...")
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                    .padding(.horizontal, 4)
                    .padding(.bottom, 4)
                }
                .frame(width: cardW, height: cardH)
                .background(Color(red: 0.055, green: 0.072, blue: 0.115))
                .cornerRadius(6)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.mint.opacity(0.32), lineWidth: 0.8))

                // 3. Live Obstacle Mask (Self / Own Car Excluded + Immovable Wall vs YOLO Movable Prop!)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 4) {
                        Text("🚧 4. 障礙物遮罩")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.orange)
                        Spacer()
                        Text("🟥牆 🟧可移 🟩車 🩵自車排除")
                            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.80))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 6)
                    .padding(.top, 4)

                    GeometryReader { g in
                        ZStack {
                            Color.black
                            if let om = model.anePerceptor.latestObstacleMask() {
                                Image(nsImage: NSImage(cgImage: om, size: NSSize(width: om.width, height: om.height)))
                                    .resizable()
                                    .interpolation(.none)
                                    .aspectRatio(contentMode: .fit)
                                    .frame(width: g.size.width, height: g.size.height)
                            } else {
                                Text("等待障礙物遮罩...")
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                    .padding(.horizontal, 4)
                    .padding(.bottom, 4)
                }
                .frame(width: cardW, height: cardH)
                .background(Color(red: 0.055, green: 0.072, blue: 0.115))
                .cornerRadius(6)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.orange.opacity(0.34), lineWidth: 0.8))
            }
            .padding(pad)
            .frame(width: width, height: height, alignment: .center)
            .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        }
    }

    /// Full-bleed Top Row: Game Video (Left) + Dense Per-Model Outputs (Right), filling 100% width & adjustable height.
    @ViewBuilder
    private func heroVideoAndModelsRow(
        showVideo: Bool,
        showModels: Bool,
        totalWidth: CGFloat,
        rowHeight: CGFloat
    ) -> some View {
        if showVideo && showModels {
            let vSplitW: CGFloat = 5
            let auto16x9W = rowHeight * (16.0 / 9.0)
            let minLeftW = max(260, totalWidth * 0.34)
            let maxLeftW = max(minLeftW, totalWidth * 0.66)
            let leftW: CGFloat = heroLeftWidthRatio > 0
                ? min(maxLeftW, max(minLeftW, totalWidth * heroLeftWidthRatio))
                : min(maxLeftW, max(minLeftW, auto16x9W))
            let rightW = max(220, totalWidth - leftW - vSplitW)

            HStack(spacing: 0) {
                // LEFT: Edge-to-Edge Live 60 FPS Game Video
                ZStack {
                    Color.black
                    HardwareVideoLayerView(decoder: model.decoder, isActive: true)
                        .clipped()
                    if (showLaneOverlay || showYoloOverlay) && !model.isPausedForVLM && model.activeBranch != .menuOCR {
                        DrivingHUDLaneOverlayView(
                            model: model,
                            alwaysShowInDebug: showLaneOverlay,
                            showLaneLayer: showLaneOverlay,
                            showYoloLayer: showYoloOverlay
                        )
                    }
                }
                .aspectRatio(16.0 / 9.0, contentMode: .fit)
                .frame(width: leftW, height: rowHeight)
                .background(Color.black)
                .clipped()

                // Draggable Vertical Width Splitter (double-click snaps back to 16:9 auto-fit)
                ZStack {
                    Rectangle()
                        .fill(isHoveringWidthSplitter || heroWidthDragBase != nil
                              ? Color.cyan.opacity(0.45)
                              : Color.white.opacity(0.09))
                    Capsule()
                        .fill(isHoveringWidthSplitter || heroWidthDragBase != nil
                              ? Color.cyan
                              : Color.white.opacity(0.32))
                        .frame(width: 2, height: 32)
                }
                .frame(width: vSplitW, height: rowHeight)
                .contentShape(Rectangle())
                .help("左右拖曳調整遊戲畫面與模型輸出寬度比例（雙擊回復 16:9 滿版）")
                .onHover { hovering in
                    if hovering && !isHoveringWidthSplitter {
                        isHoveringWidthSplitter = true
                        NSCursor.resizeLeftRight.push()
                    } else if !hovering && isHoveringWidthSplitter {
                        isHoveringWidthSplitter = false
                        NSCursor.pop()
                    }
                }
                .onDisappear {
                    if isHoveringWidthSplitter {
                        isHoveringWidthSplitter = false
                        NSCursor.pop()
                    }
                }
                .onTapGesture(count: 2) {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        heroLeftWidthRatio = 0
                    }
                }
                .gesture(
                    DragGesture(minimumDistance: 1)
                        .onChanged { value in
                            if heroWidthDragBase == nil {
                                heroWidthDragBase = leftW
                            }
                            let nextW = (heroWidthDragBase ?? leftW) + value.translation.width
                            let clamped = min(maxLeftW, max(minLeftW, nextW))
                            heroLeftWidthRatio = clamped / max(1, totalWidth)
                        }
                        .onEnded { _ in
                            heroWidthDragBase = nil
                        }
                )

                // RIGHT: Ultra-Dense Full-Bleed Per-Model Outputs + Depth3D + HUD Crop + Detected Objects
                ModelOutputsAndLayersPanel(
                    model: model,
                    showLaneOverlay: $showLaneOverlay,
                    showYoloOverlay: $showYoloOverlay,
                    showDepthSidePanel: $showCVOverlay,
                    compactSideMode: true
                )
                .frame(width: rightW, height: rowHeight)
            }
        } else if showVideo {
            ZStack {
                Color.black
                HardwareVideoLayerView(decoder: model.decoder, isActive: true)
                    .clipped()
                if (showLaneOverlay || showYoloOverlay) && !model.isPausedForVLM && model.activeBranch != .menuOCR {
                    DrivingHUDLaneOverlayView(
                        model: model,
                        alwaysShowInDebug: showLaneOverlay,
                        showLaneLayer: showLaneOverlay,
                        showYoloLayer: showYoloOverlay
                    )
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .frame(width: totalWidth, height: rowHeight)
            .background(Color.black)
            .clipped()
        } else {
            ModelOutputsAndLayersPanel(
                model: model,
                showLaneOverlay: $showLaneOverlay,
                showYoloOverlay: $showYoloOverlay,
                showDepthSidePanel: $showCVOverlay,
                compactSideMode: true
            )
            .frame(width: totalWidth, height: rowHeight)
        }
    }

    private func panelToggleBar(showJevIOToggle: Bool) -> some View {
        HStack(spacing: 6) {
            Text("面板：")
                .font(.system(size: 10.5, weight: .bold))
                .foregroundColor(.secondary)
            panelTogglePill("🎮 遊戲畫面", isOn: panelVisibilityBinding(.gameVideo), tint: .cyan)
            panelTogglePill("🔀 決策樹", isOn: panelVisibilityBinding(.flowGraph), tint: .blue)
            panelTogglePill("🧭 意圖鏈/除錯", isOn: panelVisibilityBinding(.intentChain), tint: .orange)
            panelTogglePill("🎛️ 模型/物件/CV", isOn: panelVisibilityBinding(.modelOutputs), tint: .mint)
            panelTogglePill("🧠 VLM輸出", isOn: panelVisibilityBinding(.vlmLiveIO), tint: .green)
            Button {
                let next = !model.moduleToggles.enableBEVFeedback
                model.moduleToggles.enableBEVFeedback = next
                model.saveModuleToggles()
                model.setFSDLiveHUDEnabled(next)
            } label: {
                let bevOn = model.moduleToggles.enableBEVFeedback
                Text(bevOn ? "🗺️ BEV回饋 ON" : "🗺️ BEV回饋 OFF")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(bevOn ? .black : .white.opacity(0.65))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3.5)
                    .background(bevOn ? Color(red: 0.20, green: 0.95, blue: 0.65) : Color.white.opacity(0.06))
                    .cornerRadius(6)
            }
            .buttonStyle(.plain)
            .help("開啟/關閉 BEV 鳥瞰圖顯示與控制回饋（預設關閉：改用純 GPS 路線 + 最深 Depth 導引）")
            Button {
                let next = !model.moduleToggles.enableWorldModelDriving
                model.moduleToggles.enableWorldModelDriving = next
                model.saveModuleToggles()
                if next {
                    model.preloadWorldModelDriver()
                }
            } label: {
                let wmOn = model.moduleToggles.enableWorldModelDriving
                Text(wmOn ? "🧠 新駕駛 ON" : "🧠 新駕駛 OFF")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(wmOn ? .black : .white.opacity(0.65))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3.5)
                    .background(wmOn ? Color(red: 0.98, green: 0.78, blue: 0.22) : Color.white.opacity(0.06))
                    .cornerRadius(6)
            }
            .buttonStyle(.plain)
            .help("開啟/關閉原生 CoreML ANE 世界模型新駕駛（Exp D + P2-Exp C+ 1.3ms + 0.5s 碰撞前主動煞停）；找車/開鎖 QTE/設目標仍由現有系統負責")
            if showJevIOToggle {
                panelTogglePill("📜 歷史紀錄", isOn: panelVisibilityBinding(.splitTimeline), tint: .purple)
            }
            Spacer(minLength: 6)
            Text("VLM:\(model.localJevHealthStatus)")
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: 112, alignment: .leading)
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(Color.white.opacity(0.06))
                .cornerRadius(4)
            Button(model.isRecoveringLocalJev ? "修復中" : "🔄 VLM") {
                model.restartLocalJevManually()
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(model.isRecoveringLocalJev)
            Button(forceTabMode ? "總覽" : "歷史分頁") {
                forceTabMode.toggle()
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            Button("↺") {
                withAnimation(.easeInOut(duration: 0.18)) {
                    panelOrder = DebugPanelID.defaultOrder
                    closedPanels = [.intentChain, .vlmLiveIO, .splitTimeline]
                    showGameVideo = true
                    showModelOutputsPanel = true
                    showJevIO = true
                    showFlowGraph = true
                    showObjectsPanel = true
                    showTimeline = true
                    heroRowHeight = 310
                    heroLeftWidthRatio = 0
                }
                UserDefaults.standard.set(Double(310), forKey: "ps5aistudio.heroRowHeight")
                savePanelOrder()
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .help("重設版面與高度")
            Button("只看畫面") {
                closedPanels = [.modelOutputs, .flowGraph, .intentChain, .vlmLiveIO, .splitTimeline]
                showGameVideo = true
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            Button("精簡") { onClose() }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Color.white.opacity(0.04))
    }

    private func panelTogglePill(_ title: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            Text(title)
                .font(.system(size: 10, weight: .bold))
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(isOn.wrappedValue ? tint.opacity(0.24) : Color.white.opacity(0.06))
                .foregroundColor(isOn.wrappedValue ? tint : .secondary)
                .overlay(RoundedRectangle(cornerRadius: 5).stroke(isOn.wrappedValue ? tint.opacity(0.6) : Color.white.opacity(0.1)))
                .cornerRadius(5)
        }
        .buttonStyle(.plain)
    }

    private func collapsiblePanel<Content: View>(
        title: String,
        isExpanded: Binding<Bool>,
        tint: Color,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                isExpanded.wrappedValue.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isExpanded.wrappedValue ? "chevron.down" : "chevron.right")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(tint)
                        .frame(width: 12)
                    Text(title)
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.white)
                    Spacer()
                    Text(isExpanded.wrappedValue ? "收折" : "已隱藏（點擊展開）")
                        .font(.system(size: 9.5))
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(tint.opacity(0.10))
                .cornerRadius(6)
            }
            .buttonStyle(.plain)

            if isExpanded.wrappedValue {
                content()
            }
        }
    }

    /// Clean Top Hero Stage: Pure 60 FPS Game Video (removed cluttered FPS & frame-by-frame conclusion box).
    private var gameVideoWithRightCVOverlay: some View {
        VStack(alignment: .leading, spacing: 6) {
            annotatedFrameCard
                .frame(maxWidth: .infinity)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// 1-to-1 Frame ↔ Conclusion Inspector for Debug Mode
    private var alignedFrameInspectorCard: some View {
        let frames = model.alignedDebugFrames
        let activeEntry: AlignedDebugFrameEntry? = {
            if let sid = selectedAlignedSeq, let found = frames.first(where: { $0.id == sid }) {
                return found
            }
            return frames.first
        }()

        return VStack(alignment: .leading, spacing: 6) {
            if let entry = activeEntry {
                HStack(alignment: .top, spacing: 10) {
                    // Left: Exact 1-to-1 saved JPEG frame for this seq
                    Group {
                        if let path = entry.frameImagePath, let img = NSImage(contentsOfFile: path) {
                            Image(nsImage: img)
                                .resizable()
                                .aspectRatio(16.0 / 9.0, contentMode: .fit)
                                .frame(width: 200, height: 112)
                                .cornerRadius(6)
                        } else {
                            RoundedRectangle(cornerRadius: 6)
                                .fill(Color.black.opacity(0.5))
                                .frame(width: 200, height: 112)
                                .overlay(Text("無畫面").font(.system(size: 10)).foregroundColor(.secondary))
                        }
                    }

                    // Right: Exact aligned conclusion for THAT exact frame
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text("#\(entry.id)")
                                .font(.system(size: 10.5, weight: .heavy, design: .monospaced))
                                .foregroundColor(.cyan)
                            Text(entry.timestamp)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundColor(.secondary)
                            Text(entry.mode.uppercased())
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(entry.mode == "live" ? Color.green.opacity(0.25) : Color.purple.opacity(0.25))
                                .cornerRadius(4)
                            Text("\(entry.situation) • \(entry.activeBranch)")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundColor(.yellow)
                            Spacer()
                            if selectedAlignedSeq != nil {
                                Button("回最新") { selectedAlignedSeq = nil }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                            }
                        }

                        Text("Jev: \(entry.jevSummary)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.white.opacity(0.9))
                            .lineLimit(1)

                        HStack(spacing: 8) {
                            Text("人類: \(entry.humanActionLabel)")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(.green)
                            Text("AI: \(entry.aiActionLabel)")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(.cyan)
                            Text(entry.diffSummary)
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.orange)
                                .lineLimit(1)
                        }

                        if !entry.s0Summary.isEmpty {
                            Text("⚡ \(entry.s0Summary)")
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundColor(.yellow)
                                .lineLimit(1)
                        }
                        if !entry.vlmObservation.isEmpty {
                            Text("VLM: \(entry.vlmObservation)")
                                .font(.system(size: 10))
                                .foregroundColor(.mint)
                                .lineLimit(1)
                        }
                        if !entry.cloudCorrection.isEmpty {
                            Text(entry.cloudCorrection)
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.blue)
                                .lineLimit(1)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

                // Quick seq selector pills (newest 12 frames)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(frames.prefix(12)) { item in
                            let isSel = (item.id == entry.id)
                            Button {
                                selectedAlignedSeq = item.id
                            } label: {
                                Text("#\(item.id) \(item.timestamp)")
                                    .font(.system(size: 9.5, weight: isSel ? .bold : .regular, design: .monospaced))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 3)
                                    .background(isSel ? Color.cyan.opacity(0.32) : Color.white.opacity(0.06))
                                    .cornerRadius(4)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            } else {
                Text("尚無對齊幀紀錄（連線 PS5 後在 Debug 模式會自動把每一幀圖片與結論 1對1 存檔至 logs/frames_*/）")
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
            }
        }
        .padding(8)
        .background(Color.white.opacity(0.04))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.28)))
    }

    /// Non-Live Shadow Prediction Comparison + Persistent Decision Tree JSONL Trace Bar
    private var shadowPredictionAndTraceBar: some View {
        let shadowBinding = Binding<Bool>(
            get: { model.isShadowPredictionEnabled },
            set: { model.setShadowPredictionEnabled($0) }
        )
        return HStack(spacing: 10) {
            Toggle(isOn: shadowBinding) {
                Text("👻 非Live影子預測")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(.purple)
            }
            .toggleStyle(.switch)
            .controlSize(.mini)

            Divider().frame(height: 14)

            HStack(spacing: 4) {
                Text("人類:")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.secondary)
                Text(model.latestHumanAction.compactLabel)
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.green)
                    .lineLimit(1)
            }

            Text("vs")
                .font(.system(size: 9.5, weight: .bold))
                .foregroundColor(.secondary)

            HStack(spacing: 4) {
                Text("AI預測:")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.secondary)
                Text(model.shadowPredictedAction.compactLabel)
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
            }

            if model.shadowSampleCount > 0 {
                let pct = Int(round(model.shadowAverageMatchPct))
                Text("一致 \(pct)% (\(model.shadowSampleCount))")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(pct >= 75 ? .green : (pct >= 50 ? .yellow : .orange))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.white.opacity(0.08))
                    .cornerRadius(4)
            }

            if let topDiv = model.shadowTopDivergences.first {
                Text("⚠️ \(topDiv.tag) ×\(topDiv.count)")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundColor(.orange)
                    .lineLimit(1)
            }

            Spacer()

            Button {
                model.runOfflineCausalOptimization(openReportWhenDone: true)
            } label: {
                Text(model.isRunningCausalEval ? "🔬 優化中..." : "🔬 因果優化")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.cyan)
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(model.isRunningCausalEval)
            .help("對全部錄影與參考影片跑 t-k..t → t+1/t+H 因果預測評測與自動優化，完成後熱重載 S0 模型並開啟報告")

            Button {
                model.openCausalEvalReport()
            } label: {
                Text("📊 因果報告")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.yellow)
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .help("開啟 logs/causal_eval_report.html 互動式四幀因果 Debug 面板")

            Button {
                NSWorkspace.shared.open(model.decisionTraceLogger.logsDirectoryURL)
            } label: {
                Text("📝 決策樹Log: \(model.decisionTraceCount)筆")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(.mint)
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .help("開啟 logs/latest.jsonl 資料夾供事後分析決策樹")

            if model.shadowSampleCount > 0 {
                Button("重置") {
                    model.resetShadowStats()
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.purple.opacity(0.10))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.purple.opacity(0.32)))
    }

    /// Traditional CV Top-Right HUD crop preview + extracted status values (cash / ammo / timer / wanted).
    private var topCompassCropStrip: some View {
        let cv = model.lastDirectCV
        let bearingStr: String = {
            if !cv.compassCardinal.isEmpty && cv.compassHeadingDeg >= 0 {
                return "\(cv.compassCardinal) \(Int(cv.compassHeadingDeg.rounded()))°"
            }
            if cv.compassHeadingDeg >= 0 { return "\(Int(cv.compassHeadingDeg.rounded()))°" }
            return !cv.compassCardinal.isEmpty ? cv.compassCardinal : "--"
        }()
        let policeStr: String = {
            guard cv.topCompassPoliceDetected else { return "無警力威脅" }
            let side = cv.topCompassPoliceOffsetX <= -0.18 ? "左側" : (cv.topCompassPoliceOffsetX >= 0.18 ? "右側" : "正前方")
            let esc = cv.topCompassPoliceOffsetX >= 0 ? "往左逃" : "往右逃"
            return String(format: "🚨 %@ (%+.2f) → %@", side, cv.topCompassPoliceOffsetX, esc)
        }()
        let wpStr: String = cv.topCompassWaypointDetected
            ? String(format: "🎯 目標 %+.2f", cv.topCompassWaypointOffsetX)
            : "🎯 無上方標記"

        return HStack(spacing: 8) {
            ZStack {
                if let crop = model.topCompassCropImage {
                    Image(nsImage: NSImage(cgImage: crop, size: NSSize(width: crop.width, height: crop.height)))
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 172, height: 42)
                        .clipped()
                } else {
                    Text("上方指南針截圖等待中...")
                        .font(.system(size: 9.0))
                        .foregroundColor(.secondary)
                        .frame(width: 172, height: 42)
                        .background(Color.black.opacity(0.45))
                }

                // Live center reticle + detected waypoint / police bearing pins
                GeometryReader { g in
                    let w = g.size.width
                    let h = g.size.height
                    Rectangle()
                        .fill(Color.white.opacity(0.45))
                        .frame(width: 1, height: h)
                        .position(x: w * 0.5, y: h * 0.5)
                    if cv.topCompassWaypointDetected {
                        let wx = w * CGFloat(max(0.05, min(0.95, 0.5 + cv.topCompassWaypointOffsetX * 0.45)))
                        Rectangle()
                            .fill(Color.cyan)
                            .frame(width: 2.5, height: h * 0.55)
                            .position(x: wx, y: h * 0.65)
                    }
                    if cv.topCompassPoliceDetected {
                        let px = w * CGFloat(max(0.05, min(0.95, 0.5 + cv.topCompassPoliceOffsetX * 0.45)))
                        Capsule()
                            .fill(Color.red)
                            .frame(width: 12, height: 4.5)
                            .overlay(Capsule().stroke(Color.blue, lineWidth: 1))
                            .position(x: px, y: 6)
                    }
                }
                .frame(width: 172, height: 42)
                .allowsHitTesting(false)
            }
            .frame(width: 172, height: 42)
            .background(Color.black)
            .cornerRadius(5)
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(cv.topCompassPoliceDetected ? Color.red.opacity(0.85) : Color.cyan.opacity(0.55), lineWidth: 1))

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 5) {
                    Text("🧭 上方指南針")
                        .font(.system(size: 9.8, weight: .bold))
                        .foregroundColor(.cyan)
                    Text(bearingStr)
                        .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                    Spacer()
                    Text(wpStr)
                        .font(.system(size: 8.8, design: .monospaced))
                        .foregroundColor(cv.topCompassWaypointDetected ? .cyan : .secondary)
                }
                Text(policeStr)
                    .font(.system(size: 9.2, weight: cv.topCompassPoliceDetected ? .bold : .regular, design: .monospaced))
                    .foregroundColor(cv.topCompassPoliceDetected ? .red : .secondary)
                    .lineLimit(1)
            }
        }
        .padding(5)
        .background(Color.black.opacity(0.28))
        .cornerRadius(6)
    }

    private var topRightHUDCropStrip: some View {
        HStack(spacing: 8) {
            if let crop = model.anePerceptor.latestTopRightHUDCrop() {
                Image(nsImage: NSImage(cgImage: crop, size: NSSize(width: crop.width, height: crop.height)))
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
                    .frame(width: 148, height: 52)
                    .background(Color.black)
                    .cornerRadius(5)
                    .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.yellow.opacity(0.6), lineWidth: 1))
            } else {
                Text("右上 CV 截圖等待中...")
                    .font(.system(size: 9.5))
                    .foregroundColor(.secondary)
                    .frame(width: 148, height: 52)
                    .background(Color.black.opacity(0.4))
                    .cornerRadius(5)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text("📷 右上角 HUD 狀態")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.yellow)
                    Spacer()
                    let topRightYoloCount = model.lastANE.detectedObjects.filter { ($0.x + $0.w * 0.5) >= 0.76 && $0.y <= 0.16 }.count
                    let displayStars = max(model.hudWantedStars, topRightYoloCount > 0 && model.hudWantedStars > 0 ? model.hudWantedStars : model.hudWantedStars)
                    Text("⭐通緝:\(displayStars)\(topRightYoloCount > 0 ? " (YOLO:\(topRightYoloCount))" : "")")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(displayStars > 0 || topRightYoloCount > 0 ? .red : .secondary)
                }
                if model.lastANE.topRightStatusTexts.isEmpty {
                    Text("目前右上角無明確文字／數值")
                        .font(.system(size: 9.5))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                } else {
                    Text(model.lastANE.topRightStatusTexts.joined(separator: "  •  "))
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                        .lineLimit(2)
                }
            }
        }
        .padding(6)
        .background(Color.white.opacity(0.05))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.yellow.opacity(0.32)))
    }

    /// Strict 16:9 Live 50 FPS Annotated PS5 Frame (scales smoothly with window, ZERO distortion!)
    private var annotatedFrameCard: some View {
        VStack(alignment: .leading, spacing: 0) {
            ZStack {
                Color.black
                // Zero-copy 60 FPS GPU AVSampleBufferDisplayLayer + optional user-controlled overlays
                HardwareVideoLayerView(decoder: model.decoder, isActive: true)
                    .clipped()
                if (showLaneOverlay || showYoloOverlay) && !model.isPausedForVLM && model.activeBranch != .menuOCR {
                    DrivingHUDLaneOverlayView(
                        model: model,
                        alwaysShowInDebug: showLaneOverlay,
                        showLaneLayer: showLaneOverlay,
                        showYoloLayer: showYoloOverlay
                    )
                }
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
        }
        .frame(maxWidth: .infinity)
    }

    /// Strict 16:9 Live DepthAnythingV2 3D Heatmap (pure clean side-by-side, NO overlays!)
    private var depthHeatmapCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("🛣️ DepthAnythingV2 3D 熱力圖 16:9")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.mint)
                    .lineLimit(1)
                Spacer()
                Text("L:\(Int(model.lastANE.depthLeftOpen * 100))% C:\(Int(model.lastANE.depthCenterOpen * 100))% R:\(Int(model.lastANE.depthRightOpen * 100))% • \(model.lastANE.depthLatencyMs)ms")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(model.lastANE.frontCollisionRisk ? .red : .secondary)
            }
            ZStack {
                Color.black
                GeometryReader { geo in
                    if let hm = model.anePerceptor.latestDepthHeatmap() {
                        Image(nsImage: NSImage(cgImage: hm, size: NSSize(width: hm.width, height: hm.height)))
                            .resizable()
                            .interpolation(.medium)
                            .aspectRatio(contentMode: .fill)
                            .frame(width: geo.size.width, height: geo.size.height)
                            .clipped()
                    } else if !model.isDepthModelInstalled {
                        VStack(spacing: 8) {
                            Text("尚未安裝 DepthAnythingV2 3D 深度模型")
                                .font(.system(size: 11.5, weight: .bold))
                                .foregroundColor(.orange)
                            Button(model.isLocalModelInstalling ? "下載安裝中..." : "⬇️ 立即下載 DepthAnythingV2 (~50MB)") {
                                model.installLocalModelTarget("depth")
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.mint)
                            .controlSize(.small)
                            .disabled(model.isLocalModelInstalling)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        Text("等待 ANE DepthAnythingV2 深度圖...")
                            .font(.system(size: 12))
                            .foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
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

        let objCard = detectedObjectsCard(stacked: stacked)

        return Group {
            if stacked {
                VStack(spacing: 8) { sensorAndPadCard; objCard }
            } else {
                HStack(alignment: .top, spacing: 10) { sensorAndPadCard; objCard }
            }
        }
    }

    private func detectedObjectsCard(stacked: Bool) -> some View {
        let objects = Array(model.lastANE.detectedObjects.prefix(stacked ? 4 : 8))
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("📦 偵測物件清單（\(model.lastANE.detectedObjects.count) 個 • CV: \(model.lastANE.cvMode)）")
                    .font(.system(size: 12.5, weight: .bold))
                    .foregroundColor(.orange)
                Spacer()
                Text("YOLO \(model.lastANE.objectLatencyMs)ms")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            if objects.isEmpty {
                Text("目前未偵測到明確物件（人／車／標誌）")
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
                Spacer(minLength: 0)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(objects.enumerated()), id: \.offset) { idx, obj in
                            detectedObjectRow(idx: idx, obj: obj)
                        }
                    }
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, minHeight: 170, maxHeight: 170, alignment: .topLeading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.orange.opacity(0.35)))
    }

    private func detectedObjectRow(idx: Int, obj: DetectedSceneObject) -> some View {
        let badgeColor: Color = obj.isVehicle ? .orange : (obj.label == "person" ? .green : .mint)
        let confPct = Int(obj.confidence * 100)
        let coords = "[\(Int(obj.x * 100)),\(Int(obj.y * 100)),\(Int(obj.x2 * 100)),\(Int(obj.y2 * 100))]"
        return HStack(spacing: 6) {
            Text("#\(idx + 1) \(obj.label)")
                .font(.system(size: 12.5, weight: .bold, design: .monospaced))
                .foregroundColor(.black)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(badgeColor)
                .cornerRadius(4)
            Text("\(confPct)% • \(obj.zone)區 • \(obj.distanceTag) (\(obj.depthOpenPct)%)")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundColor(.white)
            Spacer()
            Text(coords)
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.secondary)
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
                    Text("\(s.model) • #\(s.step) • \(s.latencyMs)ms")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(s.latencyMs <= 1200 ? .green : .orange)
                        .lineLimit(1)
                    Button("📋") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(s.rawResponseJSON, forType: .string)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .help("複製完整 VLM 原始輸出")
                }
            }
            if let s = snapshot {
                ScrollView {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("📤 結論與輸出 (\(s.timestamp) • \(s.questionCount)題):")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(tint)
                        Text(s.rawResponseJSON.prefix(4000))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(tint.opacity(0.95))
                            .textSelection(.enabled)
                        Divider().background(Color.white.opacity(0.1))
                        Text("📥 Input Prompt:")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text(s.inputPromptText)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(.white.opacity(0.88))
                            .textSelection(.enabled)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 185)
            } else {
                Text(emptyText)
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, minHeight: 360, maxHeight: 360, alignment: .topLeading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(tint.opacity(0.35)))
    }

    private func isCloudTimelineEvent(_ ev: UnifiedDecisionLogItem) -> Bool {
        let src = ev.source.lowercased()
        return src.contains("雲端") || src.contains("cloud") || src.contains("gemini")
            || (src.contains("meta") && !src.contains("本地")) || src.contains("策略")
    }

    private var splitLocalCloudTimelinePanel: some View {
        let localEvents = model.unifiedTimeline.filter { !isCloudTimelineEvent($0) }
        let cloudEvents = model.unifiedTimeline.filter { isCloudTimelineEvent($0) }
        return HStack(alignment: .top, spacing: 10) {
            timelineColumnCard(title: "⚡ 本地歷史紀錄 (\(localEvents.count))", events: localEvents, emptyText: "尚無本地決策紀錄", tint: .green)
            timelineColumnCard(title: "☁️ 雲端歷史紀錄 (\(cloudEvents.count))", events: cloudEvents, emptyText: "尚無雲端 API / Meta 紀錄", tint: .purple)
        }
    }

    private func timelineColumnCard(title: String, events: [UnifiedDecisionLogItem], emptyText: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(tint)
                Spacer()
                Button("完整歷史 ❯") {
                    mainTab = 3
                    forceTabMode = true
                }
                .font(.system(size: 10))
                .buttonStyle(.borderless)
            }
            if events.isEmpty {
                Text(emptyText)
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        ForEach(events.prefix(30)) { ev in
                            HStack(spacing: 6) {
                                Text(ev.timestamp)
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                                    .frame(width: 54, alignment: .leading)
                                Text(ev.source)
                                    .font(.system(size: 9.5, weight: .bold))
                                    .foregroundColor(tint)
                                    .frame(width: 84, alignment: .leading)
                                    .lineLimit(1)
                                Text(ev.detail)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                                if ev.latencyMs > 0 {
                                    Text("\(ev.latencyMs)ms")
                                        .font(.system(size: 9, design: .monospaced))
                                        .foregroundColor(.orange)
                                }
                            }
                        }
                    }
                }
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, minHeight: 205, maxHeight: 205, alignment: .topLeading)
        .background(Color.white.opacity(0.05))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(tint.opacity(0.32)))
    }

    private var drivingControlCard: some View {
        // 2. POLYMORPHIC BRANCH CONTROL VISUALIZER (Only shows Gas/Brake/Wheel when in Driving branch!)
        VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Text("🎛️ 即時分支控制視覺化：\(model.activeBranch.displayNameZh)")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.cyan)
                        Spacer()
                        Text(model.perceptionBudget.tier.badgeText)
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundColor(.cyan)
                        Text(model.r2GateReason)
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(model.r2GateBlocked ? .red : .green)
                    }

                    Text("輸出契約：\(model.activeBranch.contract.outputContractZh)")
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white.opacity(0.85))

                    Text("即時決策：\(model.activeBranchOutputSummary)")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.yellow)

                    if model.activeBranch == .driving || (model.activeBranch == .wantedEvasion && model.isConfirmedDriving) {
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

                        // R2 Gas & L2 Brake Pedal Meters (only shown in Driving branch!)
                        VStack(spacing: 5) {
                            depthBar(label: "⛽ 油門 R2", value: Double(model.lastAppliedR2) / 255.0, color: .green)
                            depthBar(label: "🛑 煞車 L2", value: Double(model.lastAppliedL2) / 255.0, color: .red)
                        }
                        .frame(width: 240)
                    }
                    } else {
                        HStack(spacing: 12) {
                            Text(String(format: "L 搖桿: (%+.2f, %+.2f)", model.leftStickX, model.leftStickY))
                            Text(String(format: "R 搖桿: (%+.2f, %+.2f)", model.rightStickX, model.rightStickY))
                            Text("按鍵: \(model.activeKeys.isEmpty ? "無" : Array(model.activeKeys).sorted().joined(separator: "+"))")
                            Spacer()
                            Text("感知：\(model.perceptionBudget.compactSensorLine)")
                                .foregroundColor(.cyan)
                        }
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white)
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

struct DualSenseControllerView: View {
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
                    dpadButton("▲", key: "dpad_up", aliases: ["move_forward"])
                    HStack(spacing: 4) {
                        dpadButton("◀", key: "dpad_left", aliases: ["move_left"])
                        Color.clear.frame(width: 14, height: 14)
                        dpadButton("▶", key: "dpad_right", aliases: ["move_right"])
                    }
                    dpadButton("▼", key: "dpad_down", aliases: ["move_back"])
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

    private func dpadButton(_ label: String, key: String, aliases: [String] = []) -> some View {
        let active = activeKeys.contains(key) || aliases.contains(where: { activeKeys.contains($0) })
        return Button(action: { onPress(key) }) {
            Text(label)
                .font(.system(size: 11, weight: .bold))
                .frame(width: 24, height: 21)
                .background(active ? Color.cyan : Color.white.opacity(0.12))
                .foregroundColor(active ? .black : .white)
                .shadow(color: active ? .cyan.opacity(0.85) : .clear, radius: 6)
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
