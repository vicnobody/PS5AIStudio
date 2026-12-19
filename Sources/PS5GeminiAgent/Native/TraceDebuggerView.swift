import AppKit
import SwiftUI

/// Manages the dedicated, resizable macOS window for the 10-minute interactive XPU Trace Debugger.
/// Closing this window only hides/releases the debugger without terminating the main PS5 AI Studio app.
@MainActor
public final class TraceDebuggerWindowController: NSObject, NSWindowDelegate {
    public static let shared = TraceDebuggerWindowController()

    private var window: NSWindow?
    private weak var boundModel: NativePS5StudioModel?

    public var isOpen: Bool {
        window?.isVisible == true
    }

    public func open(model: NativePS5StudioModel) {
        self.boundModel = model
        if let existing = window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            model.setTraceDebuggerOpen(true)
            return
        }

        let contentView = TraceDebuggerRootView(model: model)
        let hosting = NSHostingController(rootView: contentView)

        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let initW = min(1460.0, max(1080.0, screenFrame.width * 0.84))
        let initH = min(760.0, max(580.0, screenFrame.height * 0.72))

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: initW, height: initH),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.minSize = NSSize(width: 960, height: 540)
        win.title = "🔬 XPU Trace Debugger • 10 分鐘詳細追蹤 (CPU / GPU / ANE)"
        win.contentViewController = hosting
        win.setContentSize(NSSize(width: initW, height: initH))
        win.center()
        win.backgroundColor = NSColor(red: 0.040, green: 0.052, blue: 0.082, alpha: 1.0)
        win.isReleasedWhenClosed = false
        win.delegate = self
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        self.window = win
        model.setTraceDebuggerOpen(true)
    }

    public func close() {
        window?.close()
    }

    public func windowWillClose(_ notification: Notification) {
        boundModel?.setTraceDebuggerOpen(false)
        window = nil
    }
}

/// Captures macOS trackpad pinch, scroll-wheel zoom (vertical / Option+scroll), and horizontal pan cleanly.
private struct TimelineWheelEventCatcher: NSViewRepresentable {
    var onZoom: (_ factor: Double, _ anchorFrac: Double) -> Void
    var onPanFrac: (_ deltaFrac: Double) -> Void

    func makeNSView(context: Context) -> WheelMonitorView {
        let v = WheelMonitorView()
        v.onZoom = onZoom
        v.onPanFrac = onPanFrac
        return v
    }

    func updateNSView(_ nsView: WheelMonitorView, context: Context) {
        nsView.onZoom = onZoom
        nsView.onPanFrac = onPanFrac
    }

    final class WheelMonitorView: NSView {
        var onZoom: ((_ factor: Double, _ anchorFrac: Double) -> Void)?
        var onPanFrac: ((_ deltaFrac: Double) -> Void)?
        private var scrollMonitor: Any?
        private var magnifyMonitor: Any?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            removeMonitors()
            guard window != nil else { return }

            scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                guard let self, let win = self.window, event.window === win else { return event }
                let localPt = self.convert(event.locationInWindow, from: nil)
                guard self.bounds.contains(localPt), self.bounds.width > 1 else { return event }

                let anchorFrac = max(0.0, min(1.0, Double(localPt.x / self.bounds.width)))
                let dx = Double(event.scrollingDeltaX)
                let dy = Double(event.scrollingDeltaY)

                if abs(dy) >= abs(dx) && abs(dy) > 0.2 {
                    // Scroll up -> Zoom in (shorter window); Scroll down -> Zoom out (longer window)
                    let scaleStep = event.hasPreciseScrollingDeltas ? 0.0045 : 0.08
                    let clampedDy = max(-80.0, min(80.0, dy))
                    let factor = exp(-clampedDy * scaleStep)
                    self.onZoom?(factor, anchorFrac)
                    return nil
                } else if abs(dx) > 0.2 {
                    // Two-finger horizontal pan along timeline
                    let deltaFrac = -dx / max(240.0, Double(self.bounds.width))
                    self.onPanFrac?(deltaFrac)
                    return nil
                }
                return event
            }

            magnifyMonitor = NSEvent.addLocalMonitorForEvents(matching: .magnify) { [weak self] event in
                guard let self, let win = self.window, event.window === win else { return event }
                let localPt = self.convert(event.locationInWindow, from: nil)
                guard self.bounds.contains(localPt), self.bounds.width > 1 else { return event }
                let anchorFrac = max(0.0, min(1.0, Double(localPt.x / self.bounds.width)))
                let factor = exp(-Double(event.magnification) * 1.6)
                self.onZoom?(factor, anchorFrac)
                return nil
            }
        }

        private func removeMonitors() {
            if let m = scrollMonitor {
                NSEvent.removeMonitor(m)
                scrollMonitor = nil
            }
            if let m = magnifyMonitor {
                NSEvent.removeMonitor(m)
                magnifyMonitor = nil
            }
        }

        override func viewWillMove(toWindow newWindow: NSWindow?) {
            if newWindow == nil {
                removeMonitors()
            }
            super.viewWillMove(toWindow: newWindow)
        }

        deinit {
            removeMonitors()
        }
    }
}

private struct PackedSpan: Identifiable {
    let span: ComputeSpan
    let row: Int
    let isOverlap: Bool
    var id: UInt64 { span.id }
}

private struct TaskStatRow: Identifiable {
    let id: String
    let lane: String
    let task: String
    let count: Int
    let avgMs: Double
    let p95Ms: Double
    let maxMs: Double
    let totalMs: Double
    let busyPct: Double
    let skippedCount: Int
    let overlapCount: Int
}

struct TraceDebuggerRootView: View {
    @ObservedObject var model: NativePS5StudioModel

    // Viewport state (epoch seconds)
    private let minVisibleSec: Double = 0.25
    private let maxVisibleSec: Double = 600.0
    @State private var visibleDuration: Double = 10.0
    @State private var viewEndEpoch: Double = Date().timeIntervalSince1970
    @State private var isFollowingLive: Bool = true
    @State private var nowEpoch: Double = Date().timeIntervalSince1970

    // Filters
    @State private var showCPU: Bool = true
    @State private var showGPU: Bool = true
    @State private var showANE: Bool = true
    @State private var showH264: Bool = true
    @State private var showSkipped: Bool = true
    @State private var highlightedTask: String? = nil

    // Interaction state
    @State private var hoveredEpoch: Double? = nil
    @State private var hoveredLane: String? = nil
    @State private var hoveredSpan: ComputeSpan? = nil
    @State private var selectedSpan: ComputeSpan? = nil
    @State private var dragStartViewEnd: Double? = nil
    @State private var brushRangeFrac: (Double, Double)? = nil

    // Cached snapshot refreshed on timer or viewport change
    @State private var summary = ComputeHistorySummary(
        spanCount: 0, sampleCount: 0, earliestEpoch: nil, latestEpoch: nil, isProfiling: true, windowSeconds: 600.0
    )
    @State private var visibleSpans: [ComputeSpan] = []
    @State private var visibleSamples: [ComputeTelemetrySample] = []
    @State private var minimapSpans: [ComputeSpan] = []
    @State private var minimapSamples: [ComputeTelemetrySample] = []
    @State private var cpuPacked: [PackedSpan] = []
    @State private var gpuAIPacked: [PackedSpan] = []
    @State private var gpuH264Spans: [ComputeSpan] = []
    @State private var anePacked: [PackedSpan] = []
    @State private var taskStats: [TaskStatRow] = []

    @State private var refreshTimer: Timer? = nil

    private let zoomPresets: [(label: String, sec: Double)] = [
        ("0.5s", 0.5),
        ("2s", 2.0),
        ("10s", 10.0),
        ("30s", 30.0),
        ("1m", 60.0),
        ("5m", 300.0),
        ("10m", 600.0)
    ]

    private let labelColWidth: CGFloat = 104

    private var viewStartEpoch: Double {
        viewEndEpoch - visibleDuration
    }

    private var historyFloorEpoch: Double {
        let minAllowed = nowEpoch - maxVisibleSec
        if let e = summary.earliestEpoch {
            return max(minAllowed, min(e, nowEpoch - 1.0))
        }
        return nowEpoch - max(10.0, visibleDuration)
    }

    var body: some View {
        VStack(spacing: 0) {
            toolbarView
            Divider().background(Color.white.opacity(0.10))
            minimapScrubberView
            Divider().background(Color.white.opacity(0.10))
            timelineViewportView
            Divider().background(Color.white.opacity(0.12))
            inspectorFooterView
        }
        .background(Color(red: 0.038, green: 0.050, blue: 0.078))
        .preferredColorScheme(.dark)
        .onAppear {
            reloadData(updateNow: true)
            refreshTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { _ in
                Task { @MainActor in
                    reloadData(updateNow: true)
                }
            }
        }
        .onDisappear {
            refreshTimer?.invalidate()
            refreshTimer = nil
        }
    }

    // MARK: - Top Toolbar

    private var toolbarView: some View {
        HStack(spacing: 8) {
            // Live / Frozen indicator
            Button {
                isFollowingLive.toggle()
                if isFollowingLive {
                    nowEpoch = Date().timeIntervalSince1970
                    viewEndEpoch = nowEpoch
                }
                reloadData(updateNow: isFollowingLive)
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(isFollowingLive ? Color.red : Color.orange)
                        .frame(width: 7, height: 7)
                    Text(isFollowingLive ? "LIVE 跟隨" : "⏸ 鎖定檢視")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background((isFollowingLive ? Color.red : Color.orange).opacity(0.18))
                .foregroundColor(isFollowingLive ? .red : .orange)
                .cornerRadius(5)
            }
            .buttonStyle(.plain)
            .help(isFollowingLive ? "點擊鎖定畫面以便仔細檢視" : "點擊恢復即時跟隨最新時間")

            if !isFollowingLive {
                Button {
                    isFollowingLive = true
                    nowEpoch = Date().timeIntervalSince1970
                    viewEndEpoch = nowEpoch
                    reloadData(updateNow: true)
                } label: {
                    Label("跳至最新", systemImage: "forward.end.fill")
                        .font(.system(size: 10, weight: .semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 4)
                        .background(Color.cyan.opacity(0.18))
                        .foregroundColor(.cyan)
                        .cornerRadius(5)
                }
                .buttonStyle(.plain)
                .keyboardShortcut("0", modifiers: .command)
            }

            Divider().frame(height: 18)

            // Zoom controls
            HStack(spacing: 3) {
                Button {
                    zoomBy(factor: 2.0, anchorFrac: 0.5)
                } label: {
                    Image(systemName: "minus.magnifyingglass")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 24, height: 22)
                        .background(Color.white.opacity(0.08))
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .keyboardShortcut("-", modifiers: .command)
                .help("拉遠時間軸 Zoom Out (⌘-)")

                Text(formatDurationLabel(visibleDuration))
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.cyan)
                    .frame(width: 52, alignment: .center)

                Button {
                    zoomBy(factor: 0.5, anchorFrac: 0.5)
                } label: {
                    Image(systemName: "plus.magnifyingglass")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 24, height: 22)
                        .background(Color.white.opacity(0.08))
                        .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .keyboardShortcut("=", modifiers: .command)
                .help("拉近時間軸 Zoom In (⌘+)")
            }

            // Quick window presets
            HStack(spacing: 3) {
                ForEach(zoomPresets, id: \.label) { preset in
                    let isSelected = abs(visibleDuration - preset.sec) / max(0.1, preset.sec) < 0.08
                    Button {
                        setVisibleDuration(preset.sec, anchorFrac: isFollowingLive ? 1.0 : 0.5)
                    } label: {
                        Text(preset.label)
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(isSelected ? Color.cyan.opacity(0.32) : Color.white.opacity(0.06))
                            .foregroundColor(isSelected ? .cyan : .white.opacity(0.75))
                            .cornerRadius(4)
                    }
                    .buttonStyle(.plain)
                }
            }

            Divider().frame(height: 18)

            // Lane / series toggles
            HStack(spacing: 4) {
                filterPill("CPU", isOn: $showCPU, tint: .cyan)
                filterPill("GPU", isOn: $showGPU, tint: .mint)
                filterPill("ANE", isOn: $showANE, tint: .purple)
                filterPill("H.264", isOn: $showH264, tint: .blue)
                filterPill("略過", isOn: $showSkipped, tint: .yellow)
            }

            Spacer(minLength: 6)

            // Buffer stats + Record/Pause + Clear
            let retainedSec = max(0, (summary.latestEpoch ?? nowEpoch) - (summary.earliestEpoch ?? nowEpoch))
            Text("保留 \(formatDurationLabel(retainedSec)) • \(summary.spanCount) spans")
                .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.secondary)

            Button {
                model.toggleManualTracePause()
                reloadData(updateNow: true)
            } label: {
                let rec = !model.isManualTracePaused
                HStack(spacing: 4) {
                    Image(systemName: rec ? "record.circle" : "pause.circle")
                        .font(.system(size: 10.5))
                    Text(rec ? "採樣中" : "已暫停")
                        .font(.system(size: 10, weight: .semibold))
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 4)
                .background((rec ? Color.mint : Color.gray).opacity(0.18))
                .foregroundColor(rec ? .mint : .secondary)
                .cornerRadius(5)
            }
            .buttonStyle(.plain)
            .help("暫停或恢復背景 CPU/GPU/ANE 採樣（暫停不清除已保留紀錄）")

            Button {
                model.computeProfiler.clearHistory()
                selectedSpan = nil
                hoveredSpan = nil
                highlightedTask = nil
                reloadData(updateNow: true)
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
                    .frame(width: 24, height: 22)
                    .background(Color.white.opacity(0.06))
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .help("清空過去 10 分鐘的 Trace 緩衝")
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .frame(height: 36)
        .background(Color(red: 0.052, green: 0.068, blue: 0.105))
    }

    private func filterPill(_ title: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Button {
            isOn.wrappedValue.toggle()
            recomputePackedData()
        } label: {
            Text(title)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(isOn.wrappedValue ? tint.opacity(0.24) : Color.white.opacity(0.04))
                .foregroundColor(isOn.wrappedValue ? tint : .secondary.opacity(0.55))
                .cornerRadius(4)
        }
        .buttonStyle(.plain)
    }

    // MARK: - 10-Minute Overview Minimap Scrubber

    private var minimapScrubberView: some View {
        let mapEnd = nowEpoch
        let mapStart = mapEnd - maxVisibleSec // full 10-minute axis

        return HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 2) {
                Text("10m 總覽")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.85))
                Text("拖曳跳轉時間")
                    .font(.system(size: 8, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 8)
            .frame(width: labelColWidth, alignment: .leading)

            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let h = geo.size.height

                ZStack(alignment: .leading) {
                    Canvas { ctx, size in
                        // Background grid (every 1 minute = 60s)
                        for m in 1..<10 {
                            let x = size.width * (Double(m) / 10.0)
                            var p = Path()
                            p.move(to: CGPoint(x: x, y: 0))
                            p.addLine(to: CGPoint(x: x, y: size.height))
                            ctx.stroke(p, with: .color(Color.white.opacity(0.06)), lineWidth: 0.5)
                        }

                        // Coalesced lane activity bars (CPU top, GPU mid, ANE bottom)
                        let buckets = min(400, max(60, Int(size.width / 2)))
                        let bucketSec = maxVisibleSec / Double(buckets)
                        var cpuHit = [Bool](repeating: false, count: buckets)
                        var gpuHit = [Bool](repeating: false, count: buckets)
                        var aneHit = [Bool](repeating: false, count: buckets)

                        for sp in minimapSpans where !sp.skipped && sp.task != "H.264 解碼" {
                            let b0 = max(0, min(buckets - 1, Int((sp.startTime - mapStart) / bucketSec)))
                            let b1 = max(b0, min(buckets - 1, Int((sp.endTime - mapStart) / bucketSec)))
                            for b in b0...b1 {
                                switch sp.lane {
                                case "CPU": cpuHit[b] = true
                                case "GPU": gpuHit[b] = true
                                case "ANE": aneHit[b] = true
                                default: break
                                }
                            }
                        }

                        let bw = size.width / Double(buckets)
                        let bandH = (size.height - 6) / 3.0
                        for b in 0..<buckets {
                            let x = Double(b) * bw
                            if cpuHit[b] {
                                ctx.fill(Path(CGRect(x: x, y: 2, width: max(1.2, bw), height: bandH - 1)), with: .color(Color.cyan.opacity(0.45)))
                            }
                            if gpuHit[b] {
                                ctx.fill(Path(CGRect(x: x, y: 2 + bandH, width: max(1.2, bw), height: bandH - 1)), with: .color(Color.mint.opacity(0.55)))
                            }
                            if aneHit[b] {
                                ctx.fill(Path(CGRect(x: x, y: 2 + bandH * 2, width: max(1.2, bw), height: bandH - 1)), with: .color(Color.purple.opacity(0.55)))
                            }
                        }

                        // Highlight frame-drop / UI-lag spikes (>45ms gap or >33ms UI lag) as red vertical ticks!
                        for sample in minimapSamples {
                            if sample.maxFrameGapMs >= 45.0 || sample.mainLagMs >= 33.0 {
                                let frac = (sample.timestamp - mapStart) / maxVisibleSec
                                if frac >= 0 && frac <= 1 {
                                    let x = size.width * frac
                                    ctx.fill(Path(CGRect(x: x - 0.75, y: 0, width: 1.5, height: size.height)), with: .color(Color.red.opacity(0.85)))
                                }
                            }
                        }

                        // CPU % thin sparkline
                        if minimapSamples.count >= 2 {
                            var cpuPath = Path()
                            var started = false
                            for sample in minimapSamples {
                                let frac = (sample.timestamp - mapStart) / maxVisibleSec
                                guard frac >= 0 && frac <= 1 else { continue }
                                let x = size.width * frac
                                let norm = min(1.0, max(0.0, sample.appCPUPct / 200.0))
                                let y = size.height - 2 - norm * (size.height - 4)
                                if !started {
                                    cpuPath.move(to: CGPoint(x: x, y: y))
                                    started = true
                                } else {
                                    cpuPath.addLine(to: CGPoint(x: x, y: y))
                                }
                            }
                            ctx.stroke(cpuPath, with: .color(Color.white.opacity(0.35)), lineWidth: 1.0)
                        }
                    }

                    // Active zoomed viewport indicator box
                    let v0 = max(0.0, min(1.0, (viewStartEpoch - mapStart) / maxVisibleSec))
                    let v1 = max(v0, min(1.0, (viewEndEpoch - mapStart) / maxVisibleSec))
                    let boxX = w * v0
                    let boxW = max(6.0, w * (v1 - v0))

                    Rectangle()
                        .fill(Color.cyan.opacity(0.18))
                        .overlay(
                            Rectangle()
                                .stroke(Color.cyan.opacity(0.9), lineWidth: 1.2)
                        )
                        .frame(width: boxW, height: h - 2)
                        .offset(x: min(w - boxW, max(0, boxX)))
                        .allowsHitTesting(false)

                    // Minute labels (-10m ... now)
                    HStack {
                        Text("-10m")
                        Spacer()
                        Text("-8m")
                        Spacer()
                        Text("-6m")
                        Spacer()
                        Text("-4m")
                        Spacer()
                        Text("-2m")
                        Spacer()
                        Text("now")
                    }
                    .font(.system(size: 8, design: .monospaced))
                    .foregroundColor(.white.opacity(0.45))
                    .padding(.horizontal, 4)
                    .frame(maxHeight: .infinity, alignment: .bottom)
                    .allowsHitTesting(false)
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            let frac = max(0.0, min(1.0, Double(value.location.x / w)))
                            let targetCenter = mapStart + frac * maxVisibleSec
                            isFollowingLive = false
                            setViewEnd(targetCenter + visibleDuration * 0.5)
                        }
                )
            }
            .background(Color.black.opacity(0.28))
        }
        .frame(height: 44)
    }

    // MARK: - Main Interactive Timeline Viewport

    private var timelineViewportView: some View {
        VStack(spacing: 0) {
            // Adaptive Time Ruler Row
            HStack(spacing: 0) {
                HStack(spacing: 4) {
                    Text("軌道 / 時間軸")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 8)
                .frame(width: labelColWidth, alignment: .leading)

                GeometryReader { geo in
                    timeRulerCanvas(width: geo.size.width, height: geo.size.height)
                }
            }
            .frame(height: 24)
            .background(Color(red: 0.048, green: 0.062, blue: 0.095))

            Divider().background(Color.white.opacity(0.08))

            // Synchronized Lanes + Wheel/Pinch/Pan/Brush overlay
            GeometryReader { outerGeo in
                let trackW = max(1, outerGeo.size.width - labelColWidth)
                let visibleLaneCount = (showCPU ? 1 : 0) + (showGPU ? 1 : 0) + (showANE ? 1 : 0) + 1 // +1 for MEM/FrameHealth
                let totalH = max(240, outerGeo.size.height)
                let memLaneH: CGFloat = max(62, min(88, totalH * 0.20))
                let remainingH = max(140, totalH - memLaneH)
                let gpuWeight: CGFloat = showGPU ? 1.45 : 0
                let cpuWeight: CGFloat = showCPU ? 0.90 : 0
                let aneWeight: CGFloat = showANE ? 1.00 : 0
                let weightSum = max(0.1, gpuWeight + cpuWeight + aneWeight)
                let cpuH = showCPU ? remainingH * (cpuWeight / weightSum) : 0
                let gpuH = showGPU ? remainingH * (gpuWeight / weightSum) : 0
                let aneH = showANE ? remainingH * (aneWeight / weightSum) : 0
                let _ = visibleLaneCount

                ZStack(alignment: .topLeading) {
                    VStack(spacing: 0) {
                        if showCPU {
                            traceLaneRow(
                                title: "CPU",
                                subtitle: "SwiftS0 / HUD",
                                tint: .cyan,
                                readout: latestReadoutForLane("CPU"),
                                height: cpuH,
                                trackWidth: trackW
                            ) { size in
                                drawPackedLane(
                                    packed: cpuPacked,
                                    lane: "CPU",
                                    size: size,
                                    tint: .cyan,
                                    showH264Strip: false,
                                    curveMode: .cpuPct
                                )
                            }
                            Divider().background(Color.white.opacity(0.07))
                        }

                        if showGPU {
                            traceLaneRow(
                                title: "GPU",
                                subtitle: showH264 ? "MLX + H.264" : "MLX VLM / Jev",
                                tint: .mint,
                                readout: latestReadoutForLane("GPU"),
                                height: gpuH,
                                trackWidth: trackW
                            ) { size in
                                drawPackedLane(
                                    packed: gpuAIPacked,
                                    lane: "GPU",
                                    size: size,
                                    tint: .mint,
                                    showH264Strip: showH264,
                                    curveMode: .gpuPct
                                )
                            }
                            Divider().background(Color.white.opacity(0.07))
                        }

                        if showANE {
                            traceLaneRow(
                                title: "ANE",
                                subtitle: "Depth / YOLO",
                                tint: .purple,
                                readout: latestReadoutForLane("ANE"),
                                height: aneH,
                                trackWidth: trackW
                            ) { size in
                                drawPackedLane(
                                    packed: anePacked,
                                    lane: "ANE",
                                    size: size,
                                    tint: .purple,
                                    showH264Strip: false,
                                    curveMode: .none
                                )
                            }
                            Divider().background(Color.white.opacity(0.07))
                        }

                        // MEM + Frame Gap + Main Thread UI Lag synchronized telemetry track
                        traceLaneRow(
                            title: "MEM/幀",
                            subtitle: "RAM / 幀距 / UI",
                            tint: .orange,
                            readout: latestReadoutForLane("MEM"),
                            height: memLaneH,
                            trackWidth: trackW
                        ) { size in
                            memAndFrameHealthCanvas(size: size)
                        }
                    }

                    // Crosshair + Shift-Brush Selection + Gesture Layer positioned over track area
                    ZStack(alignment: .topLeading) {
                        // Crosshair vertical line
                        if let hEpoch = hoveredEpoch {
                            let frac = (hEpoch - viewStartEpoch) / visibleDuration
                            if frac >= 0 && frac <= 1 {
                                let x = trackW * frac
                                Rectangle()
                                    .fill(Color.yellow.opacity(0.75))
                                    .frame(width: 1, height: totalH)
                                    .offset(x: x)
                                    .allowsHitTesting(false)

                                // Compact floating time + sample badge at top
                                Text(crosshairHeaderText(at: hEpoch))
                                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                                    .foregroundColor(.black)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.yellow.opacity(0.92))
                                    .cornerRadius(4)
                                    .offset(x: min(max(4, x + 6), max(4, trackW - 250)), y: 4)
                                    .allowsHitTesting(false)
                            }
                        }

                        // Shift-drag zoom brush highlight
                        if let (b0, b1) = brushRangeFrac {
                            let x0 = trackW * min(b0, b1)
                            let bw = max(2, trackW * abs(b1 - b0))
                            Rectangle()
                                .fill(Color.cyan.opacity(0.22))
                                .overlay(Rectangle().stroke(Color.cyan, lineWidth: 1))
                                .frame(width: bw, height: totalH)
                                .offset(x: x0)
                                .allowsHitTesting(false)
                        }

                        // Transparent interactive surface for wheel/pinch, hover, click, pan, and shift-brush zoom
                        TimelineWheelEventCatcher(
                            onZoom: { factor, anchorFrac in
                                zoomBy(factor: factor, anchorFrac: anchorFrac)
                            },
                            onPanFrac: { deltaFrac in
                                panBy(seconds: deltaFrac * visibleDuration)
                            }
                        )
                        .onContinuousHover { phase in
                            switch phase {
                            case .active(let loc):
                                let frac = max(0.0, min(1.0, Double(loc.x / trackW)))
                                let epoch = viewStartEpoch + frac * visibleDuration
                                hoveredEpoch = epoch
                                let hit = hitTestSpan(atEpoch: epoch, y: loc.y, cpuH: cpuH, gpuH: gpuH, aneH: aneH)
                                hoveredLane = hit.lane
                                hoveredSpan = hit.span
                            case .ended:
                                hoveredEpoch = nil
                                hoveredLane = nil
                                hoveredSpan = nil
                            }
                        }
                        .gesture(
                            DragGesture(minimumDistance: 0)
                                .onChanged { value in
                                    let isShift = NSEvent.modifierFlags.contains(.shift)
                                    if isShift {
                                        let f0 = max(0.0, min(1.0, Double(value.startLocation.x / trackW)))
                                        let f1 = max(0.0, min(1.0, Double(value.location.x / trackW)))
                                        brushRangeFrac = (f0, f1)
                                    } else if abs(value.translation.width) > 3 {
                                        brushRangeFrac = nil
                                        if dragStartViewEnd == nil {
                                            dragStartViewEnd = viewEndEpoch
                                        }
                                        let dxSec = (Double(value.translation.width) / Double(trackW)) * visibleDuration
                                        isFollowingLive = false
                                        setViewEnd((dragStartViewEnd ?? viewEndEpoch) - dxSec)
                                    }
                                }
                                .onEnded { value in
                                    if let (b0, b1) = brushRangeFrac {
                                        brushRangeFrac = nil
                                        let fMin = min(b0, b1)
                                        let fMax = max(b0, b1)
                                        if fMax - fMin > 0.015 {
                                            let newStart = viewStartEpoch + fMin * visibleDuration
                                            let newEnd = viewStartEpoch + fMax * visibleDuration
                                            isFollowingLive = false
                                            visibleDuration = max(minVisibleSec, min(maxVisibleSec, newEnd - newStart))
                                            setViewEnd(newEnd)
                                        }
                                    } else if dragStartViewEnd == nil && abs(value.translation.width) <= 3 {
                                        // Click -> select span under cursor!
                                        let frac = max(0.0, min(1.0, Double(value.location.x / trackW)))
                                        let epoch = viewStartEpoch + frac * visibleDuration
                                        let hit = hitTestSpan(atEpoch: epoch, y: value.location.y, cpuH: cpuH, gpuH: gpuH, aneH: aneH)
                                        if let sp = hit.span {
                                            selectedSpan = sp
                                            isFollowingLive = false
                                        } else {
                                            selectedSpan = nil
                                        }
                                    }
                                    dragStartViewEnd = nil
                                }
                        )
                    }
                    .frame(width: trackW, height: totalH)
                    .offset(x: labelColWidth)
                }
            }
        }
    }

    private enum CurveOverlayMode {
        case none, cpuPct, gpuPct
    }

    private func traceLaneRow<Content: View>(
        title: String,
        subtitle: String,
        tint: Color,
        readout: String,
        height: CGFloat,
        trackWidth: CGFloat,
        @ViewBuilder content: @escaping (CGSize) -> Content
    ) -> some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 4) {
                    Circle().fill(tint).frame(width: 6, height: 6)
                    Text(title)
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                }
                Text(subtitle)
                    .font(.system(size: 8.5, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                Text(readout)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
                    .lineLimit(1)
            }
            .padding(.horizontal, 8)
            .frame(width: labelColWidth, height: height, alignment: .leading)
            .background(Color(red: 0.044, green: 0.058, blue: 0.090))

            Divider().background(Color.white.opacity(0.06))

            content(CGSize(width: trackWidth, height: height))
                .frame(width: trackWidth, height: height)
        }
        .frame(height: height)
    }

    // MARK: - Canvas Renderers

    private func timeRulerCanvas(width: CGFloat, height: CGFloat) -> some View {
        Canvas { ctx, size in
            let ticks = computeRulerTicks(start: viewStartEpoch, duration: visibleDuration)
            let df = DateFormatter()
            df.dateFormat = visibleDuration <= 5.0 ? "HH:mm:ss.S" : "HH:mm:ss"

            for tickEpoch in ticks {
                let frac = (tickEpoch - viewStartEpoch) / visibleDuration
                guard frac >= 0 && frac <= 1 else { continue }
                let x = size.width * frac

                var line = Path()
                line.move(to: CGPoint(x: x, y: size.height - 6))
                line.addLine(to: CGPoint(x: x, y: size.height))
                ctx.stroke(line, with: .color(Color.white.opacity(0.35)), lineWidth: 1)

                let relSec = tickEpoch - nowEpoch
                let relLabel = formatRelativeTime(relSec, highRes: visibleDuration <= 5.0)
                let absLabel = df.string(from: Date(timeIntervalSince1970: tickEpoch))
                let text = Text("\(relLabel) (\(absLabel))")
                    .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                    .foregroundColor(Color.white.opacity(0.68))
                ctx.draw(text, at: CGPoint(x: x + 4, y: 8), anchor: .leading)
            }
        }
    }

    private func drawPackedLane(
        packed: [PackedSpan],
        lane: String,
        size: CGSize,
        tint: Color,
        showH264Strip: Bool,
        curveMode: CurveOverlayMode
    ) -> some View {
        Canvas { ctx, sz in
            // Subtle vertical grid aligned with ruler ticks
            let ticks = computeRulerTicks(start: viewStartEpoch, duration: visibleDuration)
            for tickEpoch in ticks {
                let frac = (tickEpoch - viewStartEpoch) / visibleDuration
                guard frac > 0 && frac < 1 else { continue }
                let x = sz.width * frac
                var g = Path()
                g.move(to: CGPoint(x: x, y: 0))
                g.addLine(to: CGPoint(x: x, y: sz.height))
                ctx.stroke(g, with: .color(Color.white.opacity(0.05)), lineWidth: 0.5)
            }

            let h264StripH: CGFloat = showH264Strip ? 16 : 0
            let mainH = max(24, sz.height - h264StripH - 6)

            // Draw subtle CPU% or GPU% telemetry overlay curve behind spans
            if curveMode != .none && visibleSamples.count >= 2 {
                var curvePath = Path()
                var started = false
                for s in visibleSamples {
                    let frac = (s.timestamp - viewStartEpoch) / visibleDuration
                    let x = sz.width * frac
                    let val: Double
                    switch curveMode {
                    case .cpuPct: val = min(1.0, max(0.0, s.appCPUPct / 200.0))
                    case .gpuPct: val = min(1.0, max(0.0, (s.gpuPct ?? 0.0) / 100.0))
                    case .none: val = 0
                    }
                    let y = 3 + mainH * (1.0 - val)
                    if !started {
                        curvePath.move(to: CGPoint(x: x, y: y))
                        started = true
                    } else {
                        curvePath.addLine(to: CGPoint(x: x, y: y))
                    }
                }
                ctx.stroke(curvePath, with: .color(tint.opacity(0.28)), lineWidth: 1.2)
            }

            // Determine stacked sub-row geometry
            let maxRow = max(0, packed.map(\.row).max() ?? 0)
            let rowCount = min(6, maxRow + 1)
            let rowGap: CGFloat = 2
            let rowH = max(11, min(24, (mainH - CGFloat(rowCount - 1) * rowGap) / CGFloat(rowCount)))

            // Pixel-column coalescing cache when zoomed far out
            var lastDrawnPixelByRowTask: [String: Int] = [:]

            for item in packed {
                let sp = item.span
                let row = min(5, item.row)
                let f0 = max(0.0, min(1.0, (sp.startTime - viewStartEpoch) / visibleDuration))
                let f1 = max(f0, min(1.0, (sp.endTime - viewStartEpoch) / visibleDuration))
                guard f1 > 0.0 && f0 < 1.0 else { continue }

                let x0 = sz.width * f0
                let rawW = sz.width * (f1 - f0)
                let segW = max(2.0, rawW)

                let isSelected = (selectedSpan?.id == sp.id)
                let isHovered = (hoveredSpan?.id == sp.id)
                let isDimmed = (highlightedTask != nil && highlightedTask != sp.task)

                if rawW < 1.5 && !isSelected && !isHovered {
                    let pxKey = "\(row)_\(sp.task)"
                    let px = Int(x0)
                    if lastDrawnPixelByRowTask[pxKey] == px { continue }
                    lastDrawnPixelByRowTask[pxKey] = px
                }

                let y = 3 + CGFloat(row) * (rowH + rowGap)
                let rect = CGRect(x: x0, y: y, width: segW, height: rowH)
                let baseCol = spanColor(task: sp.task, lane: lane, skipped: sp.skipped, fallback: tint)
                let alpha: Double = isDimmed ? 0.16 : (sp.skipped ? 0.42 : (isSelected || isHovered ? 0.96 : 0.78))

                let path = Path(roundedRect: rect, cornerRadius: segW >= 6 ? 2.5 : 0.5)
                ctx.fill(path, with: .color(baseCol.opacity(alpha)))

                if isSelected {
                    ctx.stroke(path, with: .color(.white), lineWidth: 1.6)
                } else if isHovered {
                    ctx.stroke(path, with: .color(.yellow), lineWidth: 1.2)
                } else if item.isOverlap && !sp.skipped {
                    ctx.stroke(path, with: .color(.red.opacity(0.9)), lineWidth: 1.0)
                } else if sp.skipped {
                    ctx.stroke(path, with: .color(Color.yellow.opacity(0.55)), style: StrokeStyle(lineWidth: 0.8, dash: [3, 2]))
                }

                if segW >= 34 && !isDimmed {
                    let labelStr = segW >= 78
                        ? String(format: "%@ %.1fms", sp.task, sp.durationMs)
                        : sp.task
                    let txt = Text(labelStr)
                        .font(.system(size: min(9.5, rowH - 3), weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                    ctx.draw(txt, at: CGPoint(x: x0 + 4, y: y + rowH * 0.5), anchor: .leading)
                }
            }

            // Dedicated H.264 per-frame hardware decode strip at bottom of GPU lane (pixel-coalesced at wide zoom!)
            if showH264Strip {
                let stripY = sz.height - h264StripH - 1
                var sep = Path()
                sep.move(to: CGPoint(x: 0, y: stripY - 1))
                sep.addLine(to: CGPoint(x: sz.width, y: stripY - 1))
                ctx.stroke(sep, with: .color(Color.white.opacity(0.08)), lineWidth: 0.5)

                let h264Dimmed = (highlightedTask != nil && highlightedTask != "H.264 解碼")
                let colCount = max(1, Int(sz.width))
                if gpuH264Spans.count > colCount {
                    // Coalesce into 1px columns keeping peak duration
                    var colMaxMs = [Double](repeating: 0, count: colCount)
                    for sp in gpuH264Spans {
                        let f0 = (sp.startTime - viewStartEpoch) / visibleDuration
                        guard f0 >= 0 && f0 < 1 else { continue }
                        let px = max(0, min(colCount - 1, Int(f0 * Double(colCount))))
                        if sp.durationMs > colMaxMs[px] { colMaxMs[px] = sp.durationMs }
                    }
                    for px in 0..<colCount where colMaxMs[px] > 0 {
                        let ms = colMaxMs[px]
                        let col = ms >= 6.0 ? Color.orange : Color(red: 0.20, green: 0.62, blue: 0.96)
                        let hFrac = min(1.0, max(0.35, ms / 8.0))
                        let bh = (h264StripH - 3) * hFrac
                        ctx.fill(
                            Path(CGRect(x: CGFloat(px), y: stripY + (h264StripH - 2 - bh), width: 1.2, height: bh)),
                            with: .color(col.opacity(h264Dimmed ? 0.14 : 0.68))
                        )
                    }
                } else {
                    for sp in gpuH264Spans {
                        let f0 = max(0.0, min(1.0, (sp.startTime - viewStartEpoch) / visibleDuration))
                        let f1 = max(f0, min(1.0, (sp.endTime - viewStartEpoch) / visibleDuration))
                        let x0 = sz.width * f0
                        let bw = max(1.4, sz.width * (f1 - f0))
                        let isSel = (selectedSpan?.id == sp.id)
                        let isHov = (hoveredSpan?.id == sp.id)
                        let col = sp.durationMs >= 6.0 ? Color.orange : Color(red: 0.20, green: 0.62, blue: 0.96)
                        let rect = CGRect(x: x0, y: stripY + 2, width: bw, height: h264StripH - 4)
                        ctx.fill(Path(rect), with: .color(col.opacity(h264Dimmed ? 0.14 : (isSel || isHov ? 0.98 : 0.72))))
                        if isSel || isHov {
                            ctx.stroke(Path(rect), with: .color(isSel ? .white : .yellow), lineWidth: 1.0)
                        }
                    }
                }

                let tag = Text("H.264 硬體解碼 (\(gpuH264Spans.count) 幀)")
                    .font(.system(size: 8, weight: .semibold, design: .monospaced))
                    .foregroundColor(Color.cyan.opacity(0.65))
                ctx.draw(tag, at: CGPoint(x: 4, y: stripY + h264StripH * 0.5), anchor: .leading)
            }
        }
    }

    private func memAndFrameHealthCanvas(size: CGSize) -> some View {
        Canvas { ctx, sz in
            let ticks = computeRulerTicks(start: viewStartEpoch, duration: visibleDuration)
            for tickEpoch in ticks {
                let frac = (tickEpoch - viewStartEpoch) / visibleDuration
                guard frac > 0 && frac < 1 else { continue }
                let x = sz.width * frac
                var g = Path()
                g.move(to: CGPoint(x: x, y: 0))
                g.addLine(to: CGPoint(x: x, y: sz.height))
                ctx.stroke(g, with: .color(Color.white.opacity(0.05)), lineWidth: 0.5)
            }

            guard visibleSamples.count >= 2 else {
                let empty = Text("累積取樣中…")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.6))
                ctx.draw(empty, at: CGPoint(x: 10, y: sz.height * 0.5), anchor: .leading)
                return
            }

            let maxMem = max(512.0, (visibleSamples.map(\.appFootprintMB).max() ?? 512.0) * 1.15)
            let maxMsScale = 80.0

            // Memory area + line (orange)
            var memLine = Path()
            var memFill = Path()
            var gapLine = Path()
            var lagLine = Path()

            var firstX: CGFloat = 0
            var lastX: CGFloat = 0
            var started = false

            for s in visibleSamples {
                let frac = (s.timestamp - viewStartEpoch) / visibleDuration
                let x = sz.width * frac
                let memY = sz.height - 4 - CGFloat(min(1.0, max(0.0, s.appFootprintMB / maxMem))) * (sz.height - 14)
                let gapY = sz.height - 4 - CGFloat(min(1.0, max(0.0, s.maxFrameGapMs / maxMsScale))) * (sz.height - 14)
                let lagY = sz.height - 4 - CGFloat(min(1.0, max(0.0, s.mainLagMs / maxMsScale))) * (sz.height - 14)

                if !started {
                    firstX = x
                    memLine.move(to: CGPoint(x: x, y: memY))
                    memFill.move(to: CGPoint(x: x, y: sz.height - 2))
                    memFill.addLine(to: CGPoint(x: x, y: memY))
                    gapLine.move(to: CGPoint(x: x, y: gapY))
                    lagLine.move(to: CGPoint(x: x, y: lagY))
                    started = true
                } else {
                    memLine.addLine(to: CGPoint(x: x, y: memY))
                    memFill.addLine(to: CGPoint(x: x, y: memY))
                    gapLine.addLine(to: CGPoint(x: x, y: gapY))
                    lagLine.addLine(to: CGPoint(x: x, y: lagY))
                }
                lastX = x

                // Red dot on severe frame-drop (>45ms) or UI lag (>33ms)
                if s.maxFrameGapMs >= 45.0 {
                    ctx.fill(Path(ellipseIn: CGRect(x: x - 2.5, y: gapY - 2.5, width: 5, height: 5)), with: .color(.red))
                }
                if s.mainLagMs >= 33.0 {
                    ctx.fill(Path(ellipseIn: CGRect(x: x - 2.5, y: lagY - 2.5, width: 5, height: 5)), with: .color(.yellow))
                }
            }
            if started {
                memFill.addLine(to: CGPoint(x: lastX, y: sz.height - 2))
                memFill.addLine(to: CGPoint(x: firstX, y: sz.height - 2))
                memFill.closeSubpath()
                ctx.fill(memFill, with: .color(Color.orange.opacity(0.14)))
                ctx.stroke(memLine, with: .color(Color.orange.opacity(0.8)), lineWidth: 1.2)
                ctx.stroke(gapLine, with: .color(Color.cyan.opacity(0.85)), lineWidth: 1.2)
                ctx.stroke(lagLine, with: .color(Color.yellow.opacity(0.80)), lineWidth: 1.1)
            }

            // Inline legend
            let legend = Text("■ App RAM (MB)   ■ 幀距 Gap (ms)   ■ UI Lag (ms)   ● 異常尖峰")
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .foregroundColor(Color.white.opacity(0.60))
            ctx.draw(legend, at: CGPoint(x: 6, y: 8), anchor: .leading)
        }
    }

    // MARK: - Bottom Inspector + Visible Window Stats Table

    private var inspectorFooterView: some View {
        HStack(spacing: 0) {
            // Left: Selected / Hovered Span Detailed Inspector
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text(selectedSpan != nil ? "📌 已鎖定 Span 詳情" : "🔎 游標檢視（點擊任意區塊鎖定）")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(selectedSpan != nil ? .cyan : .secondary)
                    Spacer()
                    if selectedSpan != nil {
                        Button("取消鎖定") {
                            selectedSpan = nil
                        }
                        .font(.system(size: 9.5, weight: .semibold))
                        .buttonStyle(.plain)
                        .foregroundColor(.orange)
                    }
                }

                if let active = selectedSpan ?? hoveredSpan {
                    let df = DateFormatter()
                    let _ = (df.dateFormat = "HH:mm:ss.SSS")
                    let startStr = df.string(from: Date(timeIntervalSince1970: active.startTime))
                    let endStr = df.string(from: Date(timeIntervalSince1970: active.endTime))
                    let concurrent = concurrentSpans(with: active)

                    HStack(spacing: 8) {
                        Text(active.lane)
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(spanColor(task: active.task, lane: active.lane, skipped: active.skipped, fallback: .cyan).opacity(0.28))
                            .foregroundColor(.white)
                            .cornerRadius(4)
                        Text(active.task)
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundColor(.white)
                        Text(String(format: "%.2f ms", active.durationMs))
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundColor(active.durationMs >= 100 ? .orange : .mint)
                        if active.skipped {
                            Text("⏭️ 略過/讓出")
                                .font(.system(size: 9.5, weight: .bold))
                                .foregroundColor(.yellow)
                        }
                    }

                    Text(SystemResourceSampler.describeTaskPublic(active.task))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.white.opacity(0.82))
                        .lineLimit(1)

                    Text("時間：\(startStr) → \(endStr)（相對 now \(formatRelativeTime(active.startTime - nowEpoch, highRes: true))）")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.secondary)

                    if !concurrent.isEmpty {
                        let summaryLine = concurrent.prefix(4).map {
                            String(format: "[%@] %@(%.1fms)", $0.lane, $0.task, $0.durationMs)
                        }.joined(separator: "  ")
                        Text("同時執行中：\(summaryLine)")
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(.cyan.opacity(0.88))
                            .lineLimit(2)
                    } else {
                        Text("同時執行中：無其他重疊任務")
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundColor(.secondary.opacity(0.7))
                    }
                } else {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("操作說明：")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundColor(.white.opacity(0.75))
                        Text("• 滾輪上下 / 雙指縮放 / ⌘+ ⌘-：以滑鼠游標為中心 Zoom In / Zoom Out（0.25s ～ 10m）")
                        Text("• 滑鼠左右拖曳 / 雙指橫移：平移瀏覽過去 10 分鐘歷史")
                        Text("• 按住 Shift + 拖曳：框選任意時間區間直接放大檢視")
                        Text("• 點擊上方 10m 總覽紅線：直接跳轉至掉幀 / UI 卡頓尖峰")
                    }
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundColor(.secondary)
                }

                Spacer(minLength: 0)
            }
            .padding(10)
            .frame(minWidth: 380, maxWidth: 480, alignment: .leading)

            Divider().background(Color.white.opacity(0.10))

            // Right: Visible Viewport Per-Task Aggregation Table
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("📊 當前視窗區間統計（\(formatDurationLabel(visibleDuration))）")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.white.opacity(0.9))
                    if let hi = highlightedTask {
                        Button("顯示全部 (取消篩選 \(hi))") {
                            highlightedTask = nil
                        }
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(.yellow)
                        .buttonStyle(.plain)
                    }
                    Spacer()
                    Text("點選列可高亮對應任務")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundColor(.secondary)
                }

                // Header
                HStack(spacing: 6) {
                    Text("軌道").frame(width: 34, alignment: .leading)
                    Text("工作項目").frame(maxWidth: .infinity, alignment: .leading)
                    Text("次數").frame(width: 46, alignment: .trailing)
                    Text("Avg").frame(width: 52, alignment: .trailing)
                    Text("P95").frame(width: 52, alignment: .trailing)
                    Text("Max").frame(width: 52, alignment: .trailing)
                    Text("佔比").frame(width: 46, alignment: .trailing)
                    Text("略/重").frame(width: 42, alignment: .trailing)
                }
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundColor(.secondary)
                .padding(.horizontal, 4)

                ScrollView(.vertical, showsIndicators: true) {
                    LazyVStack(spacing: 2) {
                        ForEach(taskStats) { row in
                            let isHi = (highlightedTask == row.task)
                            Button {
                                highlightedTask = isHi ? nil : row.task
                            } label: {
                                HStack(spacing: 6) {
                                    Text(row.lane)
                                        .foregroundColor(laneTint(row.lane))
                                        .frame(width: 34, alignment: .leading)
                                    Text(row.task)
                                        .foregroundColor(.white)
                                        .lineLimit(1)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                    Text("\(row.count)")
                                        .foregroundColor(.white.opacity(0.85))
                                        .frame(width: 46, alignment: .trailing)
                                    Text(String(format: "%.1fms", row.avgMs))
                                        .foregroundColor(.cyan)
                                        .frame(width: 52, alignment: .trailing)
                                    Text(String(format: "%.1fms", row.p95Ms))
                                        .foregroundColor(row.p95Ms >= 100 ? .orange : .mint)
                                        .frame(width: 52, alignment: .trailing)
                                    Text(String(format: "%.1fms", row.maxMs))
                                        .foregroundColor(row.maxMs >= 200 ? .red : .white.opacity(0.8))
                                        .frame(width: 52, alignment: .trailing)
                                    Text(String(format: "%.1f%%", row.busyPct))
                                        .foregroundColor(.white.opacity(0.85))
                                        .frame(width: 46, alignment: .trailing)
                                    Text("\(row.skippedCount)/\(row.overlapCount)")
                                        .foregroundColor((row.overlapCount > 0) ? .red : .secondary)
                                        .frame(width: 42, alignment: .trailing)
                                }
                                .font(.system(size: 9.5, weight: isHi ? .bold : .medium, design: .monospaced))
                                .monospacedDigit()
                                .padding(.horizontal, 4)
                                .padding(.vertical, 2.5)
                                .background(isHi ? Color.cyan.opacity(0.22) : Color.white.opacity(0.025))
                                .cornerRadius(3)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity)
        }
        .frame(height: 162)
        .background(Color(red: 0.044, green: 0.056, blue: 0.088))
    }

    // MARK: - Viewport & Data Logic

    private func reloadData(updateNow: Bool) {
        if updateNow {
            nowEpoch = Date().timeIntervalSince1970
            if isFollowingLive {
                viewEndEpoch = nowEpoch
            }
        }
        summary = model.computeProfiler.historySummary(now: nowEpoch)

        // Query full 10m buffer for minimap (excluding H.264 spans so minimap stays O(few thousand))
        let mapStart = nowEpoch - maxVisibleSec
        minimapSamples = model.computeProfiler.telemetrySamples(from: mapStart, to: nowEpoch)
        minimapSpans = model.computeProfiler.spans(from: mapStart, to: nowEpoch, includeSkipped: false)
            .filter { $0.task != "H.264 解碼" }

        // Query active zoomed viewport
        visibleSpans = model.computeProfiler.spans(from: viewStartEpoch, to: viewEndEpoch, includeSkipped: showSkipped)
        visibleSamples = model.computeProfiler.telemetrySamples(from: viewStartEpoch, to: viewEndEpoch)
        recomputePackedData()
    }

    private func recomputePackedData() {
        let cpuRaw = visibleSpans.filter { $0.lane == "CPU" }
        let gpuAIRaw = visibleSpans.filter { $0.lane == "GPU" && $0.task != "H.264 解碼" }
        let h264Raw = showH264 ? visibleSpans.filter { $0.lane == "GPU" && $0.task == "H.264 解碼" } : []
        let aneRaw = visibleSpans.filter { $0.lane == "ANE" }

        cpuPacked = Self.packSpans(cpuRaw)
        gpuAIPacked = Self.packSpans(gpuAIRaw)
        gpuH264Spans = h264Raw
        anePacked = Self.packSpans(aneRaw)
        taskStats = Self.computeStats(
            spans: visibleSpans.filter { showH264 || $0.task != "H.264 解碼" },
            windowSec: visibleDuration
        )
    }

    private static func packSpans(_ spans: [ComputeSpan]) -> [PackedSpan] {
        let sorted = spans.sorted { $0.startTime < $1.startTime }
        var rowEndTimes: [Double] = []
        var out: [PackedSpan] = []
        out.reserveCapacity(sorted.count)

        var lastNonSkippedEnd: Double = -.infinity
        for sp in sorted {
            let isOverlap = !sp.skipped && (sp.startTime < lastNonSkippedEnd - 0.002)
            if !sp.skipped {
                lastNonSkippedEnd = max(lastNonSkippedEnd, sp.endTime)
            }
            var assignedRow = -1
            for r in 0..<rowEndTimes.count {
                if sp.startTime >= rowEndTimes[r] - 0.001 {
                    assignedRow = r
                    rowEndTimes[r] = sp.endTime
                    break
                }
            }
            if assignedRow == -1 {
                if rowEndTimes.count < 6 {
                    assignedRow = rowEndTimes.count
                    rowEndTimes.append(sp.endTime)
                } else {
                    // Reuse earliest-ending row
                    let minIdx = rowEndTimes.enumerated().min(by: { $0.element < $1.element })?.offset ?? 0
                    assignedRow = minIdx
                    rowEndTimes[minIdx] = max(rowEndTimes[minIdx], sp.endTime)
                }
            }
            out.append(PackedSpan(span: sp, row: assignedRow, isOverlap: isOverlap))
        }
        return out
    }

    private static func computeStats(spans: [ComputeSpan], windowSec: Double) -> [TaskStatRow] {
        struct Acc {
            let lane: String
            let task: String
            var durations: [Double] = []
            var skippedCount: Int = 0
            var overlapCount: Int = 0
            var lastEnd: Double = -.infinity
        }
        var grouped: [String: Acc] = [:]
        for sp in spans.sorted(by: { $0.startTime < $1.startTime }) {
            let key = "\(sp.lane)|\(sp.task)"
            var acc = grouped[key] ?? Acc(lane: sp.lane, task: sp.task)
            if sp.skipped {
                acc.skippedCount += 1
            } else {
                if sp.startTime < acc.lastEnd - 0.002 {
                    acc.overlapCount += 1
                }
                acc.lastEnd = max(acc.lastEnd, sp.endTime)
                acc.durations.append(sp.durationMs)
            }
            grouped[key] = acc
        }
        let winMs = max(1.0, windowSec * 1000.0)
        return grouped.values.map { acc in
            let sorted = acc.durations.sorted()
            let count = sorted.count
            let total = sorted.reduce(0, +)
            let avg = count > 0 ? total / Double(count) : 0
            let p95 = count > 0 ? sorted[min(count - 1, Int(Double(count - 1) * 0.95))] : 0
            let maxV = sorted.last ?? 0
            let busy = min(100.0, (total / winMs) * 100.0)
            return TaskStatRow(
                id: "\(acc.lane)|\(acc.task)",
                lane: acc.lane,
                task: acc.task,
                count: count,
                avgMs: avg,
                p95Ms: p95,
                maxMs: maxV,
                totalMs: total,
                busyPct: busy,
                skippedCount: acc.skippedCount,
                overlapCount: acc.overlapCount
            )
        }.sorted { a, b in
            if abs(a.totalMs - b.totalMs) > 0.1 { return a.totalMs > b.totalMs }
            return a.count > b.count
        }
    }

    private func zoomBy(factor: Double, anchorFrac: Double) {
        let clampedAnchor = max(0.0, min(1.0, anchorFrac))
        let anchorEpoch = viewStartEpoch + clampedAnchor * visibleDuration
        let nextDur = max(minVisibleSec, min(maxVisibleSec, visibleDuration * factor))
        if abs(nextDur - visibleDuration) < 0.001 { return }
        if factor != 1.0 && clampedAnchor < 0.98 {
            isFollowingLive = false
        }
        visibleDuration = nextDur
        let newEnd = isFollowingLive ? nowEpoch : (anchorEpoch + (1.0 - clampedAnchor) * nextDur)
        setViewEnd(newEnd)
    }

    private func setVisibleDuration(_ newDur: Double, anchorFrac: Double) {
        let clamped = max(minVisibleSec, min(maxVisibleSec, newDur))
        let anchorEpoch = viewStartEpoch + anchorFrac * visibleDuration
        visibleDuration = clamped
        if isFollowingLive {
            setViewEnd(nowEpoch)
        } else {
            setViewEnd(anchorEpoch + (1.0 - anchorFrac) * clamped)
        }
    }

    private func panBy(seconds: Double) {
        isFollowingLive = false
        setViewEnd(viewEndEpoch + seconds)
    }

    private func setViewEnd(_ proposedEnd: Double) {
        let minEnd = (nowEpoch - maxVisibleSec) + visibleDuration
        let clamped = max(minEnd, min(nowEpoch, proposedEnd))
        viewEndEpoch = clamped
        reloadData(updateNow: false)
    }

    private func hitTestSpan(atEpoch epoch: Double, y: CGFloat, cpuH: CGFloat, gpuH: CGFloat, aneH: CGFloat) -> (lane: String?, span: ComputeSpan?) {
        let tol = visibleDuration * 0.004
        var cursorY: CGFloat = 0

        if showCPU {
            if y >= cursorY && y < cursorY + cpuH {
                return ("CPU", findSpanInPacked(cpuPacked, atEpoch: epoch, localY: y - cursorY, laneH: cpuH, tolerance: tol))
            }
            cursorY += cpuH
        }
        if showGPU {
            if y >= cursorY && y < cursorY + gpuH {
                let localY = y - cursorY
                let h264StripH: CGFloat = showH264 ? 16 : 0
                if showH264 && localY >= gpuH - h264StripH - 2 {
                    let hitH264 = gpuH264Spans.first { epoch >= $0.startTime - tol && epoch <= $0.endTime + tol }
                    return ("GPU", hitH264)
                }
                return ("GPU", findSpanInPacked(gpuAIPacked, atEpoch: epoch, localY: localY, laneH: gpuH - h264StripH, tolerance: tol))
            }
            cursorY += gpuH
        }
        if showANE {
            if y >= cursorY && y < cursorY + aneH {
                return ("ANE", findSpanInPacked(anePacked, atEpoch: epoch, localY: y - cursorY, laneH: aneH, tolerance: tol))
            }
        }
        return ("MEM", nil)
    }

    private func findSpanInPacked(_ packed: [PackedSpan], atEpoch epoch: Double, localY: CGFloat, laneH: CGFloat, tolerance: Double) -> ComputeSpan? {
        let maxRow = max(0, packed.map(\.row).max() ?? 0)
        let rowCount = min(6, maxRow + 1)
        let rowGap: CGFloat = 2
        let mainH = max(24, laneH - 6)
        let rowH = max(11, min(24, (mainH - CGFloat(rowCount - 1) * rowGap) / CGFloat(rowCount)))
        let targetRow = max(0, min(5, Int((localY - 3) / max(1, rowH + rowGap))))

        if let exact = packed.first(where: { $0.row == targetRow && epoch >= $0.span.startTime - tolerance && epoch <= $0.span.endTime + tolerance }) {
            return exact.span
        }
        return packed.first(where: { epoch >= $0.span.startTime - tolerance && epoch <= $0.span.endTime + tolerance })?.span
    }

    private func concurrentSpans(with target: ComputeSpan) -> [ComputeSpan] {
        visibleSpans.filter { sp in
            sp.id != target.id
                && sp.task != "H.264 解碼"
                && !sp.skipped
                && sp.endTime >= target.startTime
                && sp.startTime <= target.endTime
        }
    }

    private func nearestSample(at epoch: Double) -> ComputeTelemetrySample? {
        guard !visibleSamples.isEmpty else { return nil }
        return visibleSamples.min { abs($0.timestamp - epoch) < abs($1.timestamp - epoch) }
    }

    private func crosshairHeaderText(at epoch: Double) -> String {
        let rel = formatRelativeTime(epoch - nowEpoch, highRes: true)
        if let s = nearestSample(at: epoch) {
            let gpuStr = s.gpuPct.map { String(format: "GPU %.0f%%", $0) } ?? "GPU --"
            return String(format: "%@ | CPU %.0f%% | %@ | RAM %.0fMB | 幀距 %.0fms",
                          rel, s.appCPUPct, gpuStr, s.appFootprintMB, s.maxFrameGapMs)
        }
        return rel
    }

    private func latestReadoutForLane(_ lane: String) -> String {
        let s = hoveredEpoch.flatMap { nearestSample(at: $0) } ?? visibleSamples.last
        guard let s else { return "--" }
        switch lane {
        case "CPU": return String(format: "%.0f%%", s.appCPUPct)
        case "GPU": return s.gpuPct.map { String(format: "%.0f%%", $0) } ?? "--"
        case "ANE": return s.aneHz >= 0.1 ? String(format: "%.1fHz", s.aneHz) : "待機"
        case "MEM": return String(format: "%.0fMB • %.0fms", s.appFootprintMB, s.maxFrameGapMs)
        default: return "--"
        }
    }

    private func computeRulerTicks(start: Double, duration: Double) -> [Double] {
        let candidates: [Double] = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120]
        let step = candidates.first { duration / $0 <= 9.0 } ?? 120.0
        let firstTick = ceil(start / step) * step
        var ticks: [Double] = []
        var t = firstTick
        let end = start + duration
        while t <= end {
            ticks.append(t)
            t += step
        }
        return ticks
    }

    private func formatDurationLabel(_ sec: Double) -> String {
        if sec < 1.0 { return String(format: "%.0fms", sec * 1000.0) }
        if sec < 60.0 {
            return sec.truncatingRemainder(dividingBy: 1.0) < 0.05
                ? String(format: "%.0fs", sec)
                : String(format: "%.1fs", sec)
        }
        let m = Int(sec) / 60
        let s = Int(sec) % 60
        return s == 0 ? "\(m)m" : "\(m)m\(s)s"
    }

    private func formatRelativeTime(_ deltaSec: Double, highRes: Bool) -> String {
        let absSec = abs(deltaSec)
        let sign = deltaSec <= -0.005 ? "-" : ""
        if absSec < 60.0 {
            return highRes
                ? String(format: "%@%.2fs", sign, absSec)
                : String(format: "%@%.1fs", sign, absSec)
        }
        let m = Int(absSec) / 60
        let s = absSec - Double(m * 60)
        return highRes
            ? String(format: "%@%dm%04.1fs", sign, m, s)
            : String(format: "%@%dm%02.0fs", sign, m, s)
    }

    private func laneTint(_ lane: String) -> Color {
        switch lane {
        case "CPU": return .cyan
        case "GPU": return .mint
        case "ANE": return .purple
        default: return .orange
        }
    }

    private func spanColor(task: String, lane: String, skipped: Bool, fallback: Color) -> Color {
        if skipped { return .yellow }
        let lower = task.lowercased()
        if lower.contains("h.264") { return Color(red: 0.20, green: 0.62, blue: 0.96) }
        if lower.contains("depth") { return .purple }
        if lower.contains("yolo") { return .indigo }
        if lower.contains("qwen") || lower.contains("vlm") { return .green }
        if lower.contains("d1") || lower.contains("jev") { return .blue }
        if lower.contains("s2") || lower.contains("system") { return .pink }
        if lower.contains("swift") || lower.contains("s0") { return .cyan }
        if lower.contains("hud") { return .teal }
        if lower.contains("錄影") { return .pink }
        if lower.contains("web") { return .teal }
        return laneTint(lane)
    }
}
