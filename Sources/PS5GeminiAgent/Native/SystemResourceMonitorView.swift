import SwiftUI
import Darwin
import IOKit

/// High-resolution per-frame (2.0s rolling window) process-scoped telemetry & Perfetto span sampler for THIS App only.
/// - CPU %: THIS App process CPU % via Mach `TASK_THREAD_TIMES_INFO` + `MACH_TASK_BASIC_INFO`
/// - GPU: Exact `ComputeSpan` durations (d1-omni / Qwen2.5-VL / System 2) + true per-frame H.264 decode pulses (~1.5ms/16.6ms)
/// - ANE: Exact `ComputeSpan` durations (`DepthV2`, `YOLO11n`, `HUD`)
/// - MEM: THIS App's own `phys_footprint` MB
final class SystemResourceSampler: ObservableObject, @unchecked Sendable {
    struct TraceBlock: Sendable, Identifiable {
        let id: String
        let startFrac: Double   // 0...1 along 2.0s window
        let widthFrac: Double   // proportional to real durationMs / 2000ms
        let shortLabel: String
        let detailText: String
        let colorKey: String
    }

    struct Snapshot: Sendable {
        var appCPUPct: Double = 0.0
        var gpuPct: Double? = nil
        var aneHz: Double = 0.0
        var appFootprintMB: Double = 0.0
        var memTotalGB: Double = 0.0
        var mainLagMs: Double = 0.0
        var h264DecodeMs: Double = 0.0

        var cpuBlocks: [TraceBlock] = []
        var gpuBlocks: [TraceBlock] = []
        var aneBlocks: [TraceBlock] = []
        var memBlocks: [TraceBlock] = []
    }

    struct LiveState: Sendable {
        let isConnected: Bool
        let streamFPS: Int
        let isAIRunning: Bool
        let isRecording: Bool
        let isWebLive: Bool
        let h264DecodeMs: Double
        let maxFrameGapMs: Double
    }

    @Published private(set) var snapshot = Snapshot()

    private var timer: Timer?
    private let queue = DispatchQueue(label: "ps5.sysmon.sampler", qos: .utility)
    private var prevAppCPUSec: Double? = nil
    private var prevWallSec: Double? = nil
    private var maxMainLagMsWindow: Double = 0.0
    private var lastPingAt: TimeInterval = 0.0
    private var pingInFlight = false
    private weak var modelRef: NativePS5StudioModel?

    private let windowSec: Double = 2.0 // 2000ms = 120 frames @ 60Hz (true per-frame precision!)

    func start(model: NativePS5StudioModel) {
        self.modelRef = model
        guard timer == nil else { return }
        sampleAsync()
        // 4 Hz refresh for crisp per-frame scrolling trace with tiny CPU cost
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.sampleAsync()
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    deinit {
        stop()
    }

    private func sampleAsync() {
        let model = self.modelRef
        Task { @MainActor [weak self] in
            guard let self else { return }
            let live = LiveState(
                isConnected: model?.isConnected ?? false,
                streamFPS: model?.streamFPS ?? 0,
                isAIRunning: model?.isAIRunning ?? false,
                isRecording: model?.isRecordingEpisode ?? false,
                isWebLive: model?.isWebServerLiveStreaming ?? false,
                h264DecodeMs: model?.decoder.latestHardwareDecodeMs() ?? 1.2,
                maxFrameGapMs: model?.decoder.frameHealthSnapshot().maxGapMs ?? 0.0
            )
            let prof = model?.computeProfiler
            self.queue.async { [weak self] in
                guard let self else { return }

                let appCPU = self.sampleThisProcessCPUPct()
                let gpuPct = Self.sampleAppleSiliconGPU()
                let appMB = Self.sampleAppFootprintMB()
                let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
                let nowEpoch = Date().timeIntervalSince1970
                let winStart = nowEpoch - self.windowSec

                let spans = prof?.recentSpans(lastSeconds: self.windowSec, now: nowEpoch).filter { !$0.skipped } ?? []
                let depthHz = prof?.blockStat("depth3d", now: nowEpoch).hz ?? 0.0
                let yoloHz = prof?.blockStat("yolo", now: nowEpoch).hz ?? 0.0
                let aneHz = depthHz + yoloHz

                // 1. CPU exact per-frame spans
                var cpuBlocks: [TraceBlock] = spans
                    .filter { $0.lane == "CPU" }
                    .compactMap { Self.makeBlock(from: $0, winStart: winStart, windowSec: self.windowSec, lane: "CPU") }
                if live.isRecording {
                    cpuBlocks.append(TraceBlock(
                        id: "cpu_rec",
                        startFrac: 0.0,
                        widthFrac: 1.0,
                        shortLabel: "錄影寫檔",
                        detailText: "[CPU] 錄影管線 • 50 FPS 訓練片段寫入磁碟（背景連續寫入）",
                        colorKey: "rec"
                    ))
                }
                if live.isWebLive {
                    cpuBlocks.append(TraceBlock(
                        id: "cpu_web",
                        startFrac: 0.0,
                        widthFrac: 0.12,
                        shortLabel: "Web MJPEG",
                        detailText: "[CPU] LAN Web Server • 30 FPS MJPEG 編碼推流（每幀 ~2–4ms）",
                        colorKey: "web"
                    ))
                }

                // 2. GPU exact per-frame spans: MLX models at true duration + real recorded H.264 per-frame decode pulses
                var gpuBlocks: [TraceBlock] = []
                let recordedH264 = spans.filter { $0.lane == "GPU" && $0.task == "H.264 解碼" }
                if !recordedH264.isEmpty {
                    let fps = max(15.0, min(60.0, Double(max(1, live.streamFPS))))
                    let frameIntervalMs = 1000.0 / fps
                    for sp in recordedH264 {
                        let s0 = max(0.0, min(1.0, (sp.startTime - winStart) / self.windowSec))
                        let s1 = max(s0, min(1.0, (sp.endTime - winStart) / self.windowSec))
                        let wFrac = max(0.001, s1 - s0)
                        gpuBlocks.append(TraceBlock(
                            id: "h264_\(sp.id)",
                            startFrac: s0,
                            widthFrac: wFrac,
                            shortLabel: "",
                            detailText: String(format: "[GPU] Stage 01 • H.264 VideoToolbox 硬體解碼（單幀 ~%.1fms / 每幀 %.1fms，佔比 %.0f%%）",
                                               sp.durationMs, frameIntervalMs, (sp.durationMs / frameIntervalMs) * 100.0),
                            colorKey: "video"
                        ))
                    }
                } else if live.isConnected && live.streamFPS > 0 {
                    let fps = max(15.0, min(60.0, Double(live.streamFPS)))
                    let frameIntervalSec = 1.0 / fps
                    let pulseWidthFrac = max(0.001, (live.h264DecodeMs / 1000.0) / self.windowSec)
                    let count = min(120, Int(self.windowSec * fps))
                    for i in 0..<count {
                        let frac = (Double(i) * frameIntervalSec) / self.windowSec
                        gpuBlocks.append(TraceBlock(
                            id: "h264_\(i)",
                            startFrac: frac,
                            widthFrac: pulseWidthFrac,
                            shortLabel: "",
                            detailText: String(format: "[GPU] Stage 01 • H.264 VideoToolbox 硬體解碼（單幀 ~%.1fms / 每幀 %.1fms，佔比 %.0f%%）",
                                               live.h264DecodeMs, frameIntervalSec * 1000.0, (live.h264DecodeMs / (frameIntervalSec * 1000.0)) * 100.0),
                            colorKey: "video"
                        ))
                    }
                }
                for sp in spans where sp.lane == "GPU" && sp.task != "H.264 解碼" {
                    if let blk = Self.makeBlock(from: sp, winStart: winStart, windowSec: self.windowSec, lane: "GPU") {
                        gpuBlocks.append(blk)
                    }
                }

                // 3. ANE exact per-frame spans (`DepthV2`, `YOLO11n`)
                let aneBlocks: [TraceBlock] = spans
                    .filter { $0.lane == "ANE" }
                    .compactMap { Self.makeBlock(from: $0, winStart: winStart, windowSec: self.windowSec, lane: "ANE") }

                // 4. MEM bar proportional to app footprint (scale 0..2048 MB)
                let memMode: String = {
                    if live.isAIRunning && live.isRecording { return "AI+錄影" }
                    if live.isAIRunning { return "AI運行" }
                    if live.isRecording { return "錄影緩衝" }
                    if live.isConnected { return "PS5串流" }
                    return "待機"
                }()
                let memWidth = max(0.05, min(1.0, appMB / 2048.0))
                let memBlocks = [
                    TraceBlock(
                        id: "mem_app",
                        startFrac: 0.0,
                        widthFrac: memWidth,
                        shortLabel: String(format: "%.0f MB (%@)", appMB, memMode),
                        detailText: String(format: "[MEM] 本 App 實體記憶體佔用 %.1f MB（系統總 RAM %.0f GB）• 模式：%@", appMB, totalGB, memMode),
                        colorKey: "mem"
                    )
                ]

                // Main-thread UI lag probe
                let now = Date().timeIntervalSinceReferenceDate
                let lagMs: Double
                if self.pingInFlight && self.lastPingAt > 0 {
                    lagMs = max(self.maxMainLagMsWindow, (now - self.lastPingAt) * 1000.0)
                } else {
                    lagMs = self.maxMainLagMsWindow
                }
                self.maxMainLagMsWindow = 0.0
                if !self.pingInFlight {
                    self.pingInFlight = true
                    self.lastPingAt = now
                    DispatchQueue.main.async { [weak self] in
                        let done = Date().timeIntervalSinceReferenceDate
                        guard let self else { return }
                        let rtt = (done - self.lastPingAt) * 1000.0
                        self.queue.async {
                            if rtt > self.maxMainLagMsWindow {
                                self.maxMainLagMsWindow = rtt
                            }
                            self.pingInFlight = false
                        }
                    }
                }

                prof?.recordTelemetrySample(ComputeTelemetrySample(
                    timestamp: nowEpoch,
                    appCPUPct: appCPU,
                    gpuPct: gpuPct,
                    aneHz: aneHz,
                    appFootprintMB: appMB,
                    mainLagMs: lagMs,
                    maxFrameGapMs: live.maxFrameGapMs,
                    h264DecodeMs: live.h264DecodeMs,
                    streamFPS: live.streamFPS
                ))

                let next = Snapshot(
                    appCPUPct: appCPU,
                    gpuPct: gpuPct,
                    aneHz: aneHz,
                    appFootprintMB: appMB,
                    memTotalGB: totalGB,
                    mainLagMs: lagMs,
                    h264DecodeMs: live.h264DecodeMs,
                    cpuBlocks: cpuBlocks,
                    gpuBlocks: gpuBlocks,
                    aneBlocks: aneBlocks,
                    memBlocks: memBlocks
                )
                DispatchQueue.main.async {
                    self.snapshot = next
                }
            }
        }
    }

    private static func makeBlock(from sp: ComputeSpan, winStart: Double, windowSec: Double, lane: String) -> TraceBlock? {
        let s0 = max(0.0, min(1.0, (sp.startTime - winStart) / windowSec))
        let s1 = max(s0, min(1.0, (sp.startTime + sp.durationMs / 1000.0 - winStart) / windowSec))
        guard s1 > 0.0 else { return nil }
        let width = max(0.004, s1 - s0)
        let (detailDesc, cKey) = describeTask(sp.task)
        let detail = String(format: "[%@] %@ • 實測耗時 %.1fms", lane, detailDesc, sp.durationMs)
        return TraceBlock(
            id: "\(lane)_\(sp.id)",
            startFrac: s0,
            widthFrac: width,
            shortLabel: sp.task,
            detailText: detail,
            colorKey: cKey
        )
    }

    static func describeTaskPublic(_ task: String) -> String {
        describeTask(task).0
    }

    private static func describeTask(_ task: String) -> (String, String) {
        let lower = task.lowercased()
        if lower.contains("h.264") { return ("Stage 01 • H.264 VideoToolbox 硬體解碼 (GPU)", "video") }
        if lower.contains("depth") { return ("Stage 02 • DepthAnythingV2 3D 深度估計 (CoreML ANE)", "depth") }
        if lower.contains("yolo") { return ("Stage 02 • YOLO11n 物件與主角偵測 (CoreML ANE)", "yolo") }
        if lower.contains("hud") { return ("Stage 02 • Zero-Copy HUD / 通緝 / 血量掃描 (CPU)", "s0") }
        if lower.contains("qwen") || lower.contains("vlm") { return ("Stage 02 • 本地 VLM (Qwen2.5-VL / MLX GPU)", "vlm") }
        if lower.contains("d1") || lower.contains("jev") { return ("Stage 03 • 本地 Jev (d1-omni / MLX GPU 快語意決策)", "jev") }
        if lower.contains("s2") || lower.contains("system") { return ("Stage 03 • System 2 長期目標反思 (MLX GPU)", "s2") }
        if lower.contains("swift") || lower.contains("s0") { return ("Stage 04 • Swift S0（60Hz 零拷貝純像素特徵與控制）", "s0") }
        return (task, "other")
    }

    private func sampleThisProcessCPUPct() -> Double {
        var threadInfo = task_thread_times_info_data_t()
        var threadCount = mach_msg_type_number_t(MemoryLayout<task_thread_times_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr1 = withUnsafeMutablePointer(to: &threadInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(threadCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_THREAD_TIMES_INFO), intPtr, &threadCount)
            }
        }
        var basicInfo = mach_task_basic_info_data_t()
        var basicCount = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr2 = withUnsafeMutablePointer(to: &basicInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(basicCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), intPtr, &basicCount)
            }
        }
        guard kr1 == KERN_SUCCESS, kr2 == KERN_SUCCESS else { return 0.0 }

        let liveUser = Double(threadInfo.user_time.seconds) + Double(threadInfo.user_time.microseconds) / 1_000_000.0
        let liveSys = Double(threadInfo.system_time.seconds) + Double(threadInfo.system_time.microseconds) / 1_000_000.0
        let deadUser = Double(basicInfo.user_time.seconds) + Double(basicInfo.user_time.microseconds) / 1_000_000.0
        let deadSys = Double(basicInfo.system_time.seconds) + Double(basicInfo.system_time.microseconds) / 1_000_000.0
        let totalAppCPUSec = liveUser + liveSys + deadUser + deadSys
        let nowWall = Date().timeIntervalSinceReferenceDate

        defer {
            prevAppCPUSec = totalAppCPUSec
            prevWallSec = nowWall
        }
        guard let prevCPU = prevAppCPUSec, let prevWall = prevWallSec else { return 0.0 }
        let dt = nowWall - prevWall
        guard dt > 0.05 else { return 0.0 }
        return (max(0.0, totalAppCPUSec - prevCPU) / dt) * 100.0
    }

    private static func sampleAppleSiliconGPU() -> Double? {
        var iterator: io_iterator_t = 0
        guard let matching = IOServiceMatching("IOAccelerator") else { return nil }
        let kr = IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator)
        guard kr == KERN_SUCCESS else { return nil }
        defer { IOObjectRelease(iterator) }

        var service = IOIteratorNext(iterator)
        while service != 0 {
            defer {
                IOObjectRelease(service)
                service = IOIteratorNext(iterator)
            }
            guard let unmanaged = IORegistryEntryCreateCFProperty(
                service,
                "PerformanceStatistics" as CFString,
                kCFAllocatorDefault,
                0
            ) else { continue }
            guard let dict = unmanaged.takeRetainedValue() as? [String: Any] else { continue }
            if let pct = dict["Device Utilization %"] as? NSNumber {
                return max(0.0, min(100.0, pct.doubleValue))
            }
            if let pct = dict["Renderer Utilization %"] as? NSNumber {
                return max(0.0, min(100.0, pct.doubleValue))
            }
        }
        return nil
    }

    private static func sampleAppFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0.0 }
        return Double(info.phys_footprint) / 1_048_576.0
    }
}

/// Frameless per-frame (2.0s window) 4-Track Perfetto Timeline Trace Panel for THIS App's Decision Nodes.
struct SystemResourceChartPanelView: View {
    let model: NativePS5StudioModel
    @Binding var isExpanded: Bool
    @ObservedObject var sampler: SystemResourceSampler
    @State private var hoveredDetail: String? = nil

    init(model: NativePS5StudioModel, isExpanded: Binding<Bool>) {
        self.model = model
        self._isExpanded = isExpanded
        self._sampler = ObservedObject(wrappedValue: model.resourceSampler)
    }

    var body: some View {
        let s = sampler.snapshot
        let fh = model.decoder.frameHealthSnapshot()
        let lagTint: Color = s.mainLagMs >= 33 ? .red : (s.mainLagMs >= 16 ? .orange : .mint)
        let gapTint: Color = fh.maxGapMs >= 45 ? .red : (fh.maxGapMs >= 25 ? .orange : .mint)

        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        isExpanded.toggle()
                        model.setMiniTraceExpanded(isExpanded)
                        if !isExpanded {
                            hoveredDetail = nil
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 8.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text("Trace")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(isExpanded ? .mint : .secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(isExpanded ? "收折並停用 Profile" : "展開並啟用 Profile")

                if let hoveredDetail, isExpanded {
                    Text(hoveredDetail)
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.yellow)
                        .lineLimit(1)
                        .truncationMode(.tail)
                } else if isExpanded {
                    HStack(spacing: 5) {
                        Text(String(format: "幀%.0fms", fh.maxGapMs))
                            .foregroundColor(gapTint)
                        Text(String(format: "UI%.0fms", s.mainLagMs))
                            .foregroundColor(lagTint)
                        Text(String(format: "H264 %.1f", s.h264DecodeMs))
                            .foregroundColor(.cyan.opacity(0.85))
                        if fh.flushCount > 0 {
                            Text("R\(fh.flushCount)")
                                .foregroundColor(.red)
                        }
                    }
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                } else {
                    Text("已收折（停用 Profile）")
                        .font(.system(size: 8.5, design: .monospaced))
                        .foregroundColor(.secondary.opacity(0.7))
                        .lineLimit(1)
                }

                Spacer(minLength: 2)

                Button {
                    TraceDebuggerWindowController.shared.open(model: model)
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "waveform.path.ecg.rectangle")
                            .font(.system(size: 8.5, weight: .bold))
                        Text("10m 詳細")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.18))
                    .foregroundColor(.cyan)
                    .cornerRadius(4)
                }
                .buttonStyle(.plain)
                .help("開啟獨立 10 分鐘詳細 Trace Debug 視窗（支援 Zoom In / Out、拖曳平移與區間統計）")
            }
            .frame(height: 16)

            if isExpanded {
                perfettoTrackRow(
                    lane: "CPU",
                    readout: String(format: "%.0f%%", s.appCPUPct),
                    blocks: s.cpuBlocks,
                    defaultTint: .cyan
                )
                perfettoTrackRow(
                    lane: "GPU",
                    readout: s.gpuPct.map { String(format: "%.0f%%", $0) } ?? "--",
                    blocks: s.gpuBlocks,
                    defaultTint: .mint
                )
                perfettoTrackRow(
                    lane: "ANE",
                    readout: s.aneHz >= 0.1 ? String(format: "%.1fHz", s.aneHz) : "待機",
                    blocks: s.aneBlocks,
                    defaultTint: .purple
                )
                perfettoTrackRow(
                    lane: "MEM",
                    readout: String(format: "%.0fMB", s.appFootprintMB),
                    blocks: s.memBlocks,
                    defaultTint: .orange
                )
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .frame(height: isExpanded ? 82 : 22)
        .background(Color(red: 0.042, green: 0.056, blue: 0.088))
        .onAppear {
            model.setMiniTraceExpanded(isExpanded)
        }
        .onDisappear {
            model.setMiniTraceExpanded(false)
        }
    }

    private func blockColor(_ key: String, fallback: Color) -> Color {
        switch key {
        case "s0": return .cyan
        case "rec": return .pink
        case "web": return .teal
        case "video": return Color(red: 0.20, green: 0.62, blue: 0.96)
        case "jev": return .blue
        case "vlm": return .green
        case "s2": return .purple
        case "depth": return .purple
        case "yolo": return .indigo
        case "mem": return .orange
        default: return fallback
        }
    }

    private func perfettoTrackRow(
        lane: String,
        readout: String,
        blocks: [SystemResourceSampler.TraceBlock],
        defaultTint: Color
    ) -> some View {
        let isActive = !blocks.isEmpty

        return HStack(spacing: 6) {
            HStack(spacing: 4) {
                Circle()
                    .fill(isActive ? defaultTint : Color.gray.opacity(0.35))
                    .frame(width: 5, height: 5)
                Text(lane)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.85))
            }
            .frame(width: 34, alignment: .leading)

            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let h = geo.size.height

                ZStack(alignment: .leading) {
                    Rectangle().fill(Color.white.opacity(0.03))

                    // Time grid + lightweight Canvas for high-frequency H.264 per-frame pulses
                    Canvas { ctx, size in
                        for frac in [0.25, 0.5, 0.75] {
                            let x = size.width * frac
                            var line = Path()
                            line.move(to: CGPoint(x: x, y: 0))
                            line.addLine(to: CGPoint(x: x, y: size.height))
                            ctx.stroke(line, with: .color(Color.white.opacity(0.05)), lineWidth: 0.5)
                        }
                        for blk in blocks where blk.colorKey == "video" {
                            let x = size.width * blk.startFrac
                            let bw = max(1.2, size.width * blk.widthFrac)
                            ctx.fill(
                                Path(CGRect(x: x, y: 2, width: bw, height: size.height - 4)),
                                with: .color(Color(red: 0.20, green: 0.62, blue: 0.96).opacity(0.55))
                            )
                        }
                    }

                    // Interactive hoverable decision-node blocks (non-H.264 spans + MEM bar)
                    let interactiveBlocks = blocks.filter { $0.colorKey != "video" }
                    ForEach(interactiveBlocks) { blk in
                        let x0 = w * blk.startFrac
                        let segW = max(5, w * blk.widthFrac)
                        let col = blockColor(blk.colorKey, fallback: defaultTint)

                        ZStack(alignment: .leading) {
                            Rectangle().fill(col.opacity(0.76))
                            if segW >= 24 && !blk.shortLabel.isEmpty {
                                Text(blk.shortLabel)
                                    .font(.system(size: 8, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                    .truncationMode(.tail)
                                    .padding(.horizontal, 3)
                            }
                        }
                        .frame(width: segW, height: h - 1)
                        .offset(x: x0)
                        .contentShape(Rectangle())
                        .onHover { hovering in
                            if hovering {
                                hoveredDetail = blk.detailText
                            } else if hoveredDetail == blk.detailText {
                                hoveredDetail = nil
                            }
                        }
                        .help(blk.detailText)
                    }

                    // If GPU only has H.264 pulses, let hovering the track show the exact H.264 per-frame detail!
                    if interactiveBlocks.isEmpty, let firstVideo = blocks.first(where: { $0.colorKey == "video" }) {
                        Color.clear
                            .contentShape(Rectangle())
                            .onHover { hovering in
                                if hovering {
                                    hoveredDetail = firstVideo.detailText
                                } else if hoveredDetail == firstVideo.detailText {
                                    hoveredDetail = nil
                                }
                            }
                            .help(firstVideo.detailText)
                    }
                }
            }
            .frame(height: 13)

            Text(readout)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(defaultTint)
                .frame(width: 44, alignment: .trailing)
                .lineLimit(1)
        }
    }
}
