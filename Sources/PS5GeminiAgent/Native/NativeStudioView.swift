import AVFoundation
import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
public final class NativeStudioWindowController: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuDelegate {
    private var window: NSWindow?
    private var statusItem: NSStatusItem?
    private var engineSubmenus: [NSMenu] = []
    private let model: NativePS5StudioModel

    public init(
        initialGoal: String? = nil,
        initialEnginePreference: WorldModelEngineSelection? = nil
    ) {
        self.model = NativePS5StudioModel(
            initialGoal: initialGoal,
            initialEnginePreference: initialEnginePreference
        )
        super.init()
    }

    public func runAppLoop() {
        let app = NSApplication.shared
        // Run headless (menu-bar accessory only) by default — never instantiate NSWindow/SwiftUI/AVSampleBufferDisplayLayer
        // unless the user explicitly clicks "顯示除錯主視窗" from the menu bar, saving significant CPU/WindowServer overhead.
        app.setActivationPolicy(.accessory)
        app.delegate = self
        setupMainMenu(for: app)
        setupMenuBarStatusItem()

        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: app,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.model.disconnect()
            }
        }

        model.refreshAvailableLocalMetaVLMs()
        model.connect()
        // Show main window when the App is launched unless `PS5_HEADLESS=1` is set; closing the window (`×` / Cmd+W)
        // destroys the window while keeping PS5 streaming + Web API (:8766/:8767) running in the menu bar (`🎮 PS5`).
        let headlessEnv = ProcessInfo.processInfo.environment["PS5_HEADLESS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let startHeadless = (headlessEnv == "1" || headlessEnv == "true" || headlessEnv == "yes")
        if !startHeadless {
            showMainWindow()
        } else {
            model.isNativeWindowVisible = false
            model.worldModelV3.setNativePreviewActive(false)
        }
        app.run()
    }

    // MARK: - Headless Menu-Bar Lifecycle (Closing debug window tears down SwiftUI completely; keeps PS5 + Web API alive!)

    public func windowShouldClose(_ sender: NSWindow) -> Bool {
        model.isNativeWindowVisible = false
        model.worldModelV3.setNativePreviewActive(false)
        sender.contentViewController = nil
        sender.orderOut(nil)
        if self.window === sender {
            self.window = nil
        }
        NSApplication.shared.setActivationPolicy(.accessory)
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
        item.button?.toolTip = "PS5 AI Studio [\(AppBuildInfo.badgeText)]（無介面背景常駐中）"

        let menu = NSMenu(title: "PS5 AI Studio")
        let openWeb = NSMenuItem(title: "開啟 V3 網頁控制台 (:8767)", action: #selector(handleOpenWebConsole), keyEquivalent: "")
        openWeb.target = self
        menu.addItem(openWeb)

        let openWin = NSMenuItem(title: "顯示原生除錯視窗（較耗 CPU）", action: #selector(handleShowMainWindow), keyEquivalent: "")
        openWin.target = self
        menu.addItem(openWin)

        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeWorldModelEngineSubmenuItem())
        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "完全結束 PS5 AI Studio（斷開 PS5）", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        menu.addItem(quitItem)

        item.menu = menu
        self.statusItem = item
    }

    private func makeWorldModelEngineSubmenuItem() -> NSMenuItem {
        let parent = NSMenuItem(title: "世界模型引擎 (V3 / V4)", action: nil, keyEquivalent: "")
        let sub = NSMenu(title: "世界模型引擎")
        sub.delegate = self

        let autoItem = NSMenuItem(title: "自動（優先 V4.0，缺少時退回 V3.3）", action: #selector(handleSelectEngineAuto), keyEquivalent: "")
        autoItem.target = self
        autoItem.representedObject = WorldModelEngineSelection.auto.rawValue
        sub.addItem(autoItem)

        let v3Item = NSMenuItem(title: "V3.3 FlowWarp + 11D PhysRisk", action: #selector(handleSelectEngineV3), keyEquivalent: "")
        v3Item.target = self
        v3Item.representedObject = WorldModelEngineSelection.v3.rawValue
        sub.addItem(v3Item)

        let v4Item = NSMenuItem(title: "V4.0 CausalFlow + ActionChunk", action: #selector(handleSelectEngineV4), keyEquivalent: "")
        v4Item.target = self
        v4Item.representedObject = WorldModelEngineSelection.v4.rawValue
        sub.addItem(v4Item)

        let v5Item = NSMenuItem(title: "V5.0 JEPA Stateful Vision + WorldModel", action: #selector(handleSelectEngineV5), keyEquivalent: "")
        v5Item.target = self
        v5Item.representedObject = WorldModelEngineSelection.v5.rawValue
        sub.addItem(v5Item)

        parent.submenu = sub
        engineSubmenus.append(sub)
        return parent
    }

    public func menuNeedsUpdate(_ menu: NSMenu) {
        guard engineSubmenus.contains(where: { $0 === menu }) else { return }
        model.refreshWorldModelEngineAvailability()
        let pref = model.worldModelEnginePreference
        let active = model.activeWorldModelEngine
        let v4Avail = model.v4ModelAvailable
        let v5Avail = model.v5ModelAvailable
        for item in menu.items {
            guard let raw = item.representedObject as? String,
                  let sel = WorldModelEngineSelection.parse(raw) else { continue }
            item.state = (pref == sel) ? .on : .off
            switch sel {
            case .auto:
                let actLabel = active == "v5" ? "V5.0 JEPA" : (active == "v4" ? "V4.0" : "V3.3")
                item.title = "自動（目前：\(actLabel)）"
            case .v3:
                item.title = "V3.3 FlowWarp + 11D PhysRisk"
            case .v4:
                item.title = v4Avail
                    ? "V4.0 CausalFlow + ActionChunk（已安裝）"
                    : "V4.0 CausalFlow（尚未安裝 → 自動退回 V3.3）"
            case .v5:
                item.title = v5Avail
                    ? "V5.0 JEPA Stateful Vision（已安裝）"
                    : "V5.0 JEPA（尚未安裝 → 自動退回）"
            }
        }
    }

    @objc private func handleSelectEngineAuto() {
        model.setWorldModelEngine(.auto)
    }

    @objc private func handleSelectEngineV3() {
        model.setWorldModelEngine(.v3)
    }

    @objc private func handleSelectEngineV4() {
        model.setWorldModelEngine(.v4)
    }

    @objc private func handleSelectEngineV5() {
        model.setWorldModelEngine(.v5)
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
        if window == nil {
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
            win.title = "PS5 AI Studio [\(AppBuildInfo.badgeText)] • Native libchiaki 60 FPS + Metal GPU + V3/V4/V5"
            win.contentViewController = hostingController
            win.isReleasedWhenClosed = false
            win.delegate = self
            win.setContentSize(NSSize(width: initW, height: initH))
            win.center()
            win.backgroundColor = NSColor(red: 0.043, green: 0.059, blue: 0.090, alpha: 1.0)
            self.window = win
        }
        model.isNativeWindowVisible = true
        model.worldModelV3.setNativePreviewActive(true)
        NSApplication.shared.setActivationPolicy(.regular)
        window?.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    private func setupMainMenu(for app: NSApplication) {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: "PS5 AI Studio")
        let showItem = NSMenuItem(title: "顯示主視窗", action: #selector(handleShowMainWindow), keyEquivalent: "1")
        showItem.target = self
        appMenu.addItem(showItem)
        appMenu.addItem(makeWorldModelEngineSubmenuItem())
        appMenu.addItem(withTitle: "隱藏 PS5 AI Studio", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "完全結束 PS5 AI Studio（斷開 PS5）", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "編輯")
        editMenu.addItem(withTitle: "剪下", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷貝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "貼上", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全選", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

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

/// Pure-SwiftUI segmented picker replacing `.pickerStyle(.segmented)` (`NSSegmentedControl` / `SystemSegmentedControl`)
/// to avoid the macOS 26 (Tahoe) `ObservationRegistrar` leak (`+14.7 MB/min` MALLOC_SMALL & O(N) Thread-0 layout stall).
struct ZeroLeakSegmentedPicker<SelectionValue: Hashable>: View {
    struct Option: Identifiable {
        let value: SelectionValue
        let label: String
        var id: SelectionValue { value }
    }

    @Binding var selection: SelectionValue
    let options: [Option]
    var accent: Color = .cyan
    var fontSize: CGFloat = 10.5
    var verticalPadding: CGFloat = 3.5

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options) { opt in
                let isSelected = (selection == opt.value)
                Button {
                    if selection != opt.value {
                        selection = opt.value
                    }
                } label: {
                    Text(opt.label)
                        .font(.system(size: fontSize, weight: isSelected ? .bold : .medium))
                        .lineLimit(1)
                        .minimumScaleFactor(0.82)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, verticalPadding)
                        .padding(.horizontal, 6)
                        .background(isSelected ? accent.opacity(0.30) : Color.clear)
                        .foregroundColor(isSelected ? .white : .white.opacity(0.74))
                        .clipShape(Capsule())
                        .overlay(
                            Capsule()
                                .stroke(isSelected ? accent.opacity(0.78) : Color.clear, lineWidth: 0.9)
                        )
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(Color.white.opacity(0.07))
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .stroke(Color.white.opacity(0.12), lineWidth: 0.7)
        )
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
    @State private var studioMode: Int = 0 // 0 = 🧠 V3 世界模型, 1 = 🎬 純錄影訓練模式
    @State private var showModelSetupSheet: Bool = false
    @State private var isResourceChartExpanded: Bool = true
    @State private var isVideoOverlayOn: Bool = false
    @State private var overlayDepthOn: Bool = true
    @State private var overlaySemOn: Bool = true
    @State private var overlayNavOn: Bool = true
    @State private var isPerceptionRowCollapsed: Bool = false
    @State private var dashboardSelectedTab: Int = 0
    @State private var isWideCallGraphSidebar: Bool = false
    @State private var customSidebarWidth: CGFloat? = nil
    @State private var sidebarDragStartWidth: CGFloat? = nil
    @State private var isHoveringSidebarDivider: Bool = false
    @State private var isDraggingSidebarDivider: Bool = false
    @AppStorage("ps5_studio_bottom_xpu_height") private var savedBottomXpuHeight: Double = 188.0
    @State private var bottomXpuDragStartHeight: CGFloat? = nil
    @State private var isHoveringVerticalDivider: Bool = false
    @State private var isDraggingVerticalDivider: Bool = false
    @State private var isFullWindowCallGraphOpen: Bool = false

    public init(model: NativePS5StudioModel) {
        self.model = model
    }

    public var body: some View {
        let isPureTraining = (studioMode == 1)
        VStack(spacing: 0) {
            topBar
            Divider().background(Color.white.opacity(0.10))

            GeometryReader { geo in
                let defaultSidebarWidth: CGFloat = {
                    if dashboardSelectedTab == 1 {
                        if isWideCallGraphSidebar {
                            return min(820, max(640, (geo.size.width * 0.52).rounded()))
                        } else {
                            return min(560, max(480, (geo.size.width * 0.37).rounded()))
                        }
                    }
                    return 480
                }()
                let minSidebarW: CGFloat = 410
                let maxSidebarW: CGFloat = max(520, min(920, geo.size.width - 360))
                let rightSidebarWidth: CGFloat = min(
                    maxSidebarW,
                    max(minSidebarW, customSidebarWidth ?? defaultSidebarWidth)
                )

                ZStack {
                    HStack(spacing: 0) {
                        leftStage
                            .overlay(
                                RoundedRectangle(cornerRadius: 0)
                                    .stroke(
                                        (model.isRecordingEpisode || model.isV3RolloutRecording) ? Color.red : Color.clear,
                                        lineWidth: (model.isRecordingEpisode || model.isV3RolloutRecording) ? 3 : 0
                                    )
                                    .allowsHitTesting(false)
                            )

                        if !isPureTraining {
                            sidebarResizeHandle(
                                currentWidth: rightSidebarWidth,
                                minWidth: minSidebarW,
                                maxWidth: maxSidebarW
                            )
                            WorldModelV3DashboardView(
                                model: model,
                                selectedTabBinding: $dashboardSelectedTab,
                                isWideCallGraphPanel: $isWideCallGraphSidebar,
                                isFullWindowCallGraphOpen: $isFullWindowCallGraphOpen
                            )
                            .frame(width: rightSidebarWidth)
                            .animation(
                                isDraggingSidebarDivider ? nil : .easeInOut(duration: 0.18),
                                value: rightSidebarWidth
                            )
                            .transition(.move(edge: .trailing))
                        }
                    }

                    if !isPureTraining && isFullWindowCallGraphOpen {
                        V3FullWindowCallGraphDebugView(
                            model: model,
                            out: model.v3Output,
                            isHumanTakeover: model.isHumanTakingOver || model.v3Output.humanTakeover,
                            isPresented: $isFullWindowCallGraphOpen
                        )
                        .transition(.opacity)
                        .zIndex(20)
                    }
                }
            }
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .onChange(of: studioMode) { _, newMode in
            model.setPureTrainingMode(newMode == 1)
            model.setMiniTraceExpanded(newMode == 0)
        }
        .onChange(of: isWideCallGraphSidebar) { _, _ in
            customSidebarWidth = nil
        }
        .preferredColorScheme(.dark)
        .onAppear {
            model.setPureTrainingMode(studioMode == 1)
            model.setMiniTraceExpanded(studioMode == 0)
            model.refreshAvailableLocalMetaVLMs()
        }
        .onDisappear {
            model.setMiniTraceExpanded(false)
        }
        .sheet(isPresented: $showModelSetupSheet) {
            LocalModelSetupSheet(model: model, onDismiss: { showModelSetupSheet = false })
        }
    }

    private func sidebarResizeHandle(
        currentWidth: CGFloat,
        minWidth: CGFloat,
        maxWidth: CGFloat
    ) -> some View {
        let highlighted = isHoveringSidebarDivider || isDraggingSidebarDivider
        return ZStack {
            Color.clear
            Rectangle()
                .fill(highlighted ? Color.cyan.opacity(0.75) : Color.white.opacity(0.14))
                .frame(width: highlighted ? 2 : 1)
            Capsule()
                .fill(highlighted ? Color.cyan : Color.white.opacity(0.28))
                .frame(width: 3, height: 34)
        }
        .frame(width: 7)
        .contentShape(Rectangle())
        .onContinuousHover { phase in
            switch phase {
            case .active:
                isHoveringSidebarDivider = true
                NSCursor.resizeLeftRight.set()
            case .ended:
                isHoveringSidebarDivider = false
                if !isDraggingSidebarDivider {
                    NSCursor.arrow.set()
                }
            }
        }
        .onTapGesture(count: 2) {
            withAnimation(.spring(response: 0.28, dampingFraction: 0.84)) {
                customSidebarWidth = nil
            }
        }
        .gesture(
            DragGesture(minimumDistance: 2, coordinateSpace: .global)
                .onChanged { value in
                    if sidebarDragStartWidth == nil {
                        sidebarDragStartWidth = currentWidth
                    }
                    isDraggingSidebarDivider = true
                    NSCursor.resizeLeftRight.set()
                    let startW = sidebarDragStartWidth ?? currentWidth
                    let proposed = startW - value.translation.width
                    customSidebarWidth = min(maxWidth, max(minWidth, proposed.rounded()))
                }
                .onEnded { _ in
                    sidebarDragStartWidth = nil
                    isDraggingSidebarDivider = false
                    if isHoveringSidebarDivider {
                        NSCursor.resizeLeftRight.set()
                    } else {
                        NSCursor.arrow.set()
                    }
                }
        )
        .help("拖曳調整右側面板寬度（雙擊還原預設寬度），SF 呼叫圖會隨寬度即時重新排版")
    }

    private func horizontalVideoXpuResizeHandle(
        currentBottomHeight: CGFloat,
        minHeight: CGFloat,
        maxHeight: CGFloat
    ) -> some View {
        let highlighted = isHoveringVerticalDivider || isDraggingVerticalDivider
        return ZStack {
            Color(red: 0.045, green: 0.062, blue: 0.100)
            Rectangle()
                .fill(highlighted ? Color.cyan.opacity(0.80) : Color.white.opacity(0.14))
                .frame(height: highlighted ? 2 : 1)
            Capsule()
                .fill(highlighted ? Color.cyan : Color.white.opacity(0.32))
                .frame(width: 44, height: 3.5)
        }
        .frame(height: 8)
        .frame(maxWidth: .infinity)
        .contentShape(Rectangle())
        .onContinuousHover { phase in
            switch phase {
            case .active:
                isHoveringVerticalDivider = true
                NSCursor.resizeUpDown.set()
            case .ended:
                isHoveringVerticalDivider = false
                if !isDraggingVerticalDivider {
                    NSCursor.arrow.set()
                }
            }
        }
        .onTapGesture(count: 2) {
            withAnimation(.spring(response: 0.24, dampingFraction: 0.86)) {
                savedBottomXpuHeight = 188.0
            }
        }
        .gesture(
            DragGesture(minimumDistance: 2, coordinateSpace: .global)
                .onChanged { value in
                    if bottomXpuDragStartHeight == nil {
                        bottomXpuDragStartHeight = currentBottomHeight
                    }
                    isDraggingVerticalDivider = true
                    NSCursor.resizeUpDown.set()
                    let startH = bottomXpuDragStartHeight ?? currentBottomHeight
                    let proposed = startH - value.translation.height
                    savedBottomXpuHeight = Double(min(maxHeight, max(minHeight, proposed.rounded())))
                }
                .onEnded { _ in
                    bottomXpuDragStartHeight = nil
                    isDraggingVerticalDivider = false
                    if isHoveringVerticalDivider {
                        NSCursor.resizeUpDown.set()
                    } else {
                        NSCursor.arrow.set()
                    }
                }
        )
        .help("上下拖曳調整遊戲畫面與底部 xPU 監控面板比例（雙擊還原預設高度，自動記住偏好）")
    }

    private var topBar: some View {
        let vlmTuningActive = model.mapSearchState.isRunning || model.v3VLMAssistInFlight
        let aiEffectivelyActive = model.isAIRunning || vlmTuningActive
        return HStack(spacing: 10) {
            HStack(spacing: 7) {
                Circle()
                    .fill(vlmTuningActive ? Color.cyan : (model.isAIRunning ? Color.orange : (model.isConnected ? Color.green : Color.gray.opacity(0.55))))
                    .frame(width: 9, height: 9)
                    .shadow(color: vlmTuningActive ? Color.cyan.opacity(0.8) : (model.isAIRunning ? Color.orange.opacity(0.75) : .clear), radius: 4)
                Text("PS5 AI STUDIO")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.white)
                Text(AppBuildInfo.badgeText)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.16))
                    .foregroundColor(Color(red: 0.49, green: 0.83, blue: 0.99))
                    .overlay(Capsule().stroke(Color.cyan.opacity(0.55), lineWidth: 0.8))
                    .clipShape(Capsule())
                    .help("目前執行中的 PS5 AI Studio Release 版本與編譯時間")
                let topBarEngineOptions: [ZeroLeakSegmentedPicker<String>.Option] = (model.v5ModelAvailable || model.worldModelEnginePreference == .v5)
                    ? [.init(value: "v3", label: "V3"), .init(value: "v4", label: "V4"), .init(value: "v5", label: "V5")]
                    : [.init(value: "v3", label: "V3"), .init(value: "v4", label: "V4")]
                ZeroLeakSegmentedPicker(
                    selection: Binding<String>(
                        get: {
                            if model.worldModelEnginePreference == .v5 || model.activeWorldModelEngine == "v5" { return "v5" }
                            return (model.worldModelEnginePreference == .v4 || model.activeWorldModelEngine == "v4") ? "v4" : "v3"
                        },
                        set: { next in
                            model.setWorldModelEngine(WorldModelEngineSelection.parse(next) ?? .v3)
                        }
                    ),
                    options: topBarEngineOptions,
                    accent: model.activeWorldModelEngine == "v5" ? .cyan : (model.activeWorldModelEngine == "v4" ? .purple : .mint),
                    fontSize: 9.5,
                    verticalPadding: 2.0
                )
                .frame(width: topBarEngineOptions.count == 3 ? 104 : 72)
                .help(
                    model.worldModelFallbackReason != nil
                        ? "請求 V4.0，但尚未找到 V4 模型（自動退回 \(model.worldModelV3.modelVersionTag)）"
                        : "切換世界模型引擎（目前：\(model.worldModelV3.modelVersionTag)）"
                )
                if model.worldModelFallbackReason != nil {
                    Text("↩V3")
                        .font(.system(size: 9, weight: .black, design: .monospaced))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1.5)
                        .background(Color.orange.opacity(0.24))
                        .foregroundColor(.orange)
                        .cornerRadius(4)
                        .help("V4.0 .mlmodelc 尚未安裝，已安全自動退回 V3.3")
                }
                if vlmTuningActive {
                    Text(model.mapSearchState.isRunning ? "⚡ VLM 地圖搜尋中" : "⚡ 按需 VLM 介入中")
                        .font(.system(size: 10.5, weight: .bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.cyan.opacity(0.24))
                        .foregroundColor(.white)
                        .overlay(Capsule().stroke(Color.cyan.opacity(0.85), lineWidth: 1))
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
            .help("調整 PS5 串流解析度（360p / 540p / 720p / 1080p）")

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
                .help(model.isWebServerLiveStreaming ? "點擊暫停網頁即時串流" : "點擊開啟網頁即時串流")

                Button {
                    model.isWebServerLiveStreaming = true
                    if let url = URL(string: "http://127.0.0.1:8767") {
                        NSWorkspace.shared.open(url)
                    }
                } label: {
                    Image(systemName: "iphone.and.arrow.forward")
                        .font(.system(size: 12))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("開啟 V3 網頁控制台 (:8767)")
            }

            Spacer(minLength: 8)

            Button {
                showModelSetupSheet = true
            } label: {
                Text("🧠 模型設定")
                    .font(.system(size: 11, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(.mint)
            .controlSize(.small)

            if aiEffectivelyActive {
                Button(vlmTuningActive && !model.isAIRunning ? "■ 停止 VLM/AI" : "■ 停止 AI") { model.stopAI() }
                    .buttonStyle(.borderedProminent)
                    .tint(vlmTuningActive ? .cyan : .orange)
                    .controlSize(.small)
            } else {
                Button("▶ 開始 V3 AI") {
                    model.startAI()
                }
                .buttonStyle(.borderedProminent)
                .tint(.blue)
                .controlSize(.small)
            }

            ZeroLeakSegmentedPicker(
                selection: $studioMode,
                options: [
                    .init(value: 0, label: "🧠 V3 世界模型"),
                    .init(value: 1, label: "🎬 訓練錄影")
                ],
                accent: .blue,
                fontSize: 10.5,
                verticalPadding: 3.5
            )
            .frame(width: 220)
        }
        .padding(.horizontal, 12)
        .frame(maxWidth: .infinity, minHeight: 38, maxHeight: 38)
        .background(Color(red: 0.06, green: 0.08, blue: 0.125))
        .clipped()
    }

    private var leftStage: some View {
        let isPureTraining = (studioMode == 1)
        let out = model.v3Output
        let s1 = out.s1
        return GeometryReader { stageGeo in
            let minBottomXpuH: CGFloat = 112
            let perceptionHeaderReserve: CGFloat = isPerceptionRowCollapsed ? 42 : 138
            let maxBottomXpuH: CGFloat = max(210, stageGeo.size.height - 210 - perceptionHeaderReserve)
            let clampedXpuH: CGFloat = min(maxBottomXpuH, max(minBottomXpuH, CGFloat(savedBottomXpuHeight)))

            VStack(spacing: 0) {
                ZStack {
                    HardwareVideoLayerView(decoder: model.decoder, isActive: true)

                    if !isPureTraining && isVideoOverlayOn && model.isConnected {
                        V3NativeVideoOverlayView(
                            previewRelay: model.worldModelV3.previewRelay,
                            output: out,
                            showDepthFog: overlayDepthOn,
                            showSemSeg: overlaySemOn,
                            showNavCorridor: overlayNavOn
                        )
                    }

                    if !model.isConnected {
                        VStack(spacing: 10) {
                            ProgressView()
                            Text(model.isConnecting ? "正在透過 libchiaki 直連 PS5（零拷貝 GPU 60 FPS）..." : "等待 PS5 串流畫面")
                                .font(.system(size: 14, weight: .medium))
                                .foregroundColor(.secondary)
                            Text("提示：PS5 同一時間只允許一個 Remote Play 連線，請勿同時開啟 chiaki-ng")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary.opacity(0.8))
                            if let err = model.errorMessage, !err.isEmpty {
                                Text(err)
                                    .font(.system(size: 11.5))
                                    .foregroundColor(.orange)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .background(Color.orange.opacity(0.14))
                                    .cornerRadius(6)
                            }
                        }
                        .padding(24)
                        .background(Color.black.opacity(0.75))
                        .cornerRadius(12)
                    }
                }
                .frame(maxWidth: .infinity, minHeight: 160, maxHeight: .infinity)

                if isPureTraining {
                    Divider().background(Color.white.opacity(0.12))
                    trainingBottomBar
                } else {
                    horizontalVideoXpuResizeHandle(
                        currentBottomHeight: clampedXpuH,
                        minHeight: minBottomXpuH,
                        maxHeight: maxBottomXpuH
                    )
                    // Perception Strip Control Bar (synced with Web UI: 🎨 疊加到圖層 auto-collapses the 3-card strip!)
                    HStack(spacing: 6) {
                        Text("🌊 視覺感知圖層")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.cyan)
                        Text(String(
                            format: "L%.0f/C%.0f/R%.0f%% · 路心 %+.2f · %@",
                            s1.depthClearanceLeft * 100,
                            s1.depthClearanceCenter * 100,
                            s1.depthClearanceRight * 100,
                            s1.roadCenterX,
                            s1.hasGpsAux ? String(format: "GPS %+.2f", s1.navSteerAux) : "GPS 無"
                        ))
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)

                        Spacer(minLength: 4)

                        if isVideoOverlayOn {
                            Button(action: { overlayDepthOn.toggle() }) {
                                Text("🌊 Depth")
                                    .font(.system(size: 9.5, weight: .bold))
                            }
                            .buttonStyle(.bordered)
                            .tint(overlayDepthOn ? .cyan : .gray)
                            .controlSize(.mini)

                            Button(action: { overlaySemOn.toggle() }) {
                                Text("🎨 SemSeg")
                                    .font(.system(size: 9.5, weight: .bold))
                            }
                            .buttonStyle(.bordered)
                            .tint(overlaySemOn ? .purple : .gray)
                            .controlSize(.mini)

                            Button(action: { overlayNavOn.toggle() }) {
                                Text("🧭 方位")
                                    .font(.system(size: 9.5, weight: .bold))
                            }
                            .buttonStyle(.bordered)
                            .tint(overlayNavOn ? .mint : .gray)
                            .controlSize(.mini)
                        }

                        Button {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                isVideoOverlayOn.toggle()
                                if isVideoOverlayOn {
                                    isPerceptionRowCollapsed = true
                                }
                            }
                        } label: {
                            Text(isVideoOverlayOn ? "🎨 疊加到圖層: ON" : "🎨 疊加到圖層")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(isVideoOverlayOn ? .cyan : .blue.opacity(0.75))
                        .controlSize(.mini)

                        Button {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                isPerceptionRowCollapsed.toggle()
                            }
                        } label: {
                            Text(isPerceptionRowCollapsed ? "▼ 展開" : "▲ 收合")
                                .font(.system(size: 9.5, weight: .semibold))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color(red: 0.052, green: 0.070, blue: 0.112))

                    if !isPerceptionRowCollapsed {
                        V3PerceptionStripView(
                            previewRelay: model.worldModelV3.previewRelay,
                            depthImage: model.worldModelV3.latestDepthPreview,
                            semSegImage: model.worldModelV3.latestSemSegPreview,
                            s1: s1,
                            traj5: out.s0.traj5
                        )
                    }

                    Divider().background(Color.white.opacity(0.10))
                    SystemResourceChartPanelView(model: model, isExpanded: $isResourceChartExpanded, fixedHeight: clampedXpuH)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(Color(red: 0.048, green: 0.064, blue: 0.102))
                }
            }
        }
    }

    // MARK: - 🎬 Pure Training Recording Workbench (Physical DualSense + Folder Picker + Title Save + Episodes)

    private var trainingBottomBar: some View {
        let totalFrames = model.savedEpisodes.reduce(0) { $0 + $1.frameCount }
        return HStack(alignment: .top, spacing: 10) {
            // Column 1: Header + Physical DualSense Status + Dataset Folder
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("🎬 純錄影訓練模式")
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundColor(.white)
                    Text("零背景 AI • 60 FPS")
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

                        ZeroLeakSegmentedPicker(
                            selection: $model.pendingCategoryDraft,
                            options: [
                                .init(value: "driving", label: "🚗車"),
                                .init(value: "on_foot", label: "🚶步"),
                                .init(value: "cracking", label: "🔓鎖"),
                                .init(value: "flying", label: "🚁飛"),
                                .init(value: "combat", label: "⚔️戰"),
                                .init(value: "general", label: "🎮綜")
                            ],
                            accent: .green,
                            fontSize: 9.5,
                            verticalPadding: 3.0
                        )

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

                        if !model.trainingStatusMessage.isEmpty {
                            Text(model.trainingStatusMessage)
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.yellow)
                                .lineLimit(2)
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
                VStack(spacing: 4) {
                    dpadButton("▲", key: "dpad_up", aliases: ["move_forward"])
                    HStack(spacing: 4) {
                        dpadButton("◀", key: "dpad_left", aliases: ["move_left"])
                        Color.clear.frame(width: 14, height: 14)
                        dpadButton("▶", key: "dpad_right", aliases: ["move_right"])
                    }
                    dpadButton("▼", key: "dpad_down", aliases: ["move_back"])
                }

                AnalogStickPad(
                    label: "L",
                    x: leftX,
                    y: leftY,
                    isPressed: activeKeys.contains("l3") || activeKeys.contains("focus"),
                    onDrag: onLeftStickDrag,
                    onTap: { onPress("l3") }
                )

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

                AnalogStickPad(
                    label: "R",
                    x: rightX,
                    y: rightY,
                    isPressed: activeKeys.contains("r3") || activeKeys.contains("focus"),
                    onDrag: onRightStickDrag,
                    onTap: { onPress("r3") }
                )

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

/// Interactive 360° hold-and-drag analog thumbstick (L / R).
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

            Text(isPressed ? "\(label)3壓下" : (isMoved ? "\(label):\(deg360)°" : "\(label) 中立"))
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundColor(isPressed ? .red : (isMoved ? .cyan : .secondary))
        }
    }
}
