import SwiftUI
import Darwin
import IOKit

/// Process-scoped 60-frame stacked workload & dynamic memory composition sampler for PS5 AI Studio.
/// - CPU / GPU / ANE: Computes 60-frame (1.0s = 1000ms budget) average workload share stacked by task
///   across 4 rolling windows: `1s`, `5s`, `10s`, `1m` (60s).
/// - MEM: Real dynamic stacked memory composition via Mach `TASK_VM_INFO` + `proc_pid_rusage`:
///   App Swift/UI internal, CoreML/VideoToolbox/Metal, local MLX server (`local_d1`), Web Gateway (`8767`), and compressed RAM.
final class SystemResourceSampler: ObservableObject, @unchecked Sendable {
    enum WorkloadWindow: String, CaseIterable, Identifiable, Sendable {
        case s1  = "1s"
        case s5  = "5s"
        case s10 = "10s"
        case m1  = "1m"

        var id: String { rawValue }
        var seconds: Double {
            switch self {
            case .s1: return 1.0
            case .s5: return 5.0
            case .s10: return 10.0
            case .m1: return 60.0
            }
        }
    }

    struct WorkloadSegment: Sendable, Identifiable {
        let id: String
        let task: String
        let msPer60Frames: Double  // Average busy ms per 60 frames (= per 1.0s)
        let pctOfBudget: Double    // (msPer60Frames / 1000.0) * 100.0
        let msPerFrame: Double     // msPer60Frames / 60.0
        let callsPer60f: Double    // Invocations per 60 frames
        let colorKey: String
        let detailText: String

        func toDictionary() -> [String: Any] {
            [
                "task": task,
                "msPer60f": round(msPer60Frames * 10) / 10,
                "pct": round(pctOfBudget * 10) / 10,
                "msPerFrame": round(msPerFrame * 100) / 100,
                "callsPer60f": round(callsPer60f * 10) / 10,
                "colorKey": colorKey,
                "detail": detailText
            ]
        }
    }

    struct LaneStackedSummary: Sendable {
        let lane: String
        let windowKey: String
        let totalPct: Double
        let totalMsPer60f: Double
        let segments: [WorkloadSegment]

        func toDictionary() -> [String: Any] {
            [
                "lane": lane,
                "window": windowKey,
                "totalPct": round(totalPct * 10) / 10,
                "totalMsPer60f": round(totalMsPer60f * 10) / 10,
                "segments": segments.map { $0.toDictionary() }
            ]
        }
    }

    struct MemoryComponent: Sendable, Identifiable {
        let id: String
        let label: String
        let mb: Double
        let shareOfAIPct: Double
        let shareOfSysPct: Double
        let colorKey: String
        let detailText: String

        func toDictionary() -> [String: Any] {
            [
                "id": id,
                "label": label,
                "mb": round(mb * 10) / 10,
                "shareOfAIPct": round(shareOfAIPct * 10) / 10,
                "shareOfSysPct": round(shareOfSysPct * 10) / 10,
                "colorKey": colorKey,
                "detail": detailText
            ]
        }
    }

    struct TaskLatencyRow: Sendable, Identifiable {
        let id: String
        let lane: String          // "ANE" | "GPU" | "CPU"
        let task: String
        let detail: String
        let colorKey: String
        let avgMs: Double         // True mean per-invocation latency (ms)
        let p95Ms: Double         // 95th percentile latency (ms)
        let maxMs: Double         // Max latency (ms)
        let hz: Double            // Invocations per second in window
        let sharePct: Double      // 60-frame (1000ms) budget share %
        let count: Int

        func toDictionary() -> [String: Any] {
            [
                "lane": lane,
                "task": task,
                "detail": detail,
                "colorKey": colorKey,
                "avgMs": round(avgMs * 100) / 100,
                "p95Ms": round(p95Ms * 100) / 100,
                "maxMs": round(maxMs * 100) / 100,
                "hz": round(hz * 10) / 10,
                "sharePct": round(sharePct * 10) / 10,
                "count": count
            ]
        }
    }

    struct Snapshot: Sendable {
        var appCPUPct: Double = 0.0
        var gpuPct: Double? = nil
        var aneHz: Double = 0.0
        var appFootprintMB: Double = 0.0
        var aiStackTotalMB: Double = 0.0
        var memTotalGB: Double = 0.0
        var mainLagMs: Double = 0.0
        var h264DecodeMs: Double = 0.0

        // 4 rolling windows ("1s", "5s", "10s", "1m") -> per-lane 60-frame stacked workload summaries
        var cpuByWindow: [String: LaneStackedSummary] = [:]
        var gpuByWindow: [String: LaneStackedSummary] = [:]
        var aneByWindow: [String: LaneStackedSummary] = [:]
        // 4 rolling windows -> ALL tasks listed with true average/p95/max latency & Hz
        var tasksByWindow: [String: [TaskLatencyRow]] = [:]
        var memComponents: [MemoryComponent] = []
    }

    struct LiveState: Sendable {
        let isConnected: Bool
        let streamFPS: Int
        let isAIRunning: Bool
        let isRecording: Bool
        let isWebLive: Bool
        let isNativeWindowVisible: Bool
        let h264DecodeMs: Double
        let maxFrameGapMs: Double
    }

    @Published private(set) var snapshot = Snapshot()

    private var timer: Timer?
    private let queue = DispatchQueue(label: "ps5.sysmon.sampler", qos: .utility)
    private let snapLock = NSLock()
    private var latestThreadSafeSnapshot = Snapshot()
    private var prevAppCPUSec: Double? = nil
    private var prevWallSec: Double? = nil
    private var maxMainLagMsWindow: Double = 0.0
    private var lastPingAt: TimeInterval = 0.0
    private var pingInFlight = false
    private weak var modelRef: NativePS5StudioModel?

    // Cached external helper PIDs refreshed every ~5s without stalling sampling
    private var lastPidScanAt: TimeInterval = 0.0
    private var cachedMlxPids: [pid_t] = []
    private var cachedGatewayPids: [pid_t] = []

    // Rolling CPU% samples (1m) so CPU stacked bar reconciles tracked + untracked Swift/UI CPU accurately
    private var cpuPctHistory: [(ts: Double, pct: Double)] = []

    func start(model: NativePS5StudioModel) {
        self.modelRef = model
        guard timer == nil else { return }
        sampleAsync()
        // 2 Hz refresh (500ms) is smooth for 1s/5s/10s/1m stacked averages with minimal CPU overhead
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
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

    /// Thread-safe JSON export of the 4-window 60-frame stacked workloads and dynamic memory composition for LAN Web Server.
    func webStackedSummaryDictionary() -> [String: Any] {
        let snap = snapLock.withLock { latestThreadSafeSnapshot }
        var byWindow: [String: Any] = [:]
        for w in WorkloadWindow.allCases {
            let k = w.rawValue
            byWindow[k] = [
                "CPU": (snap.cpuByWindow[k] ?? LaneStackedSummary(lane: "CPU", windowKey: k, totalPct: 0, totalMsPer60f: 0, segments: [])).toDictionary(),
                "GPU": (snap.gpuByWindow[k] ?? LaneStackedSummary(lane: "GPU", windowKey: k, totalPct: 0, totalMsPer60f: 0, segments: [])).toDictionary(),
                "ANE": (snap.aneByWindow[k] ?? LaneStackedSummary(lane: "ANE", windowKey: k, totalPct: 0, totalMsPer60f: 0, segments: [])).toDictionary()
            ]
        }
        return [
            "windows": WorkloadWindow.allCases.map(\.rawValue),
            "stacked60f": byWindow,
            "memoryComposition": [
                "aiStackTotalMB": round(snap.aiStackTotalMB * 10) / 10,
                "appFootprintMB": round(snap.appFootprintMB * 10) / 10,
                "systemTotalGB": round(snap.memTotalGB * 10) / 10,
                "components": snap.memComponents.map { $0.toDictionary() }
            ]
        ]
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
                isNativeWindowVisible: model?.isNativeWindowVisible ?? false,
                h264DecodeMs: model?.decoder.latestHardwareDecodeMs() ?? 1.2,
                maxFrameGapMs: model?.decoder.frameHealthSnapshot().maxGapMs ?? 0.0
            )
            let prof = model?.computeProfiler
            self.queue.async { [weak self] in
                guard let self else { return }

                let nowEpoch = Date().timeIntervalSince1970
                let appCPU = self.sampleThisProcessCPUPct()
                let gpuPct = Self.sampleAppleSiliconGPU()
                let appMem = Self.sampleAppMemoryBreakdown()
                let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
                let totalSysMB = totalGB * 1024.0

                // Record rolling CPU% history for 1s/5s/10s/1m reconciliation
                self.cpuPctHistory.append((ts: nowEpoch, pct: appCPU))
                let cpuCutoff = nowEpoch - 62.0
                if let firstValid = self.cpuPctHistory.firstIndex(where: { $0.ts >= cpuCutoff }), firstValid > 0 {
                    self.cpuPctHistory.removeFirst(firstValid)
                }

                // Refresh external local MLX & Web Gateway PIDs every 5s
                if nowEpoch - self.lastPidScanAt >= 5.0 {
                    self.lastPidScanAt = nowEpoch
                    self.cachedMlxPids = Self.findPids(matching: "local_d1/server.py")
                    self.cachedGatewayPids = Self.findPids(matching: "ps5_web_gateway.py")
                }
                let mlxMB = self.cachedMlxPids.reduce(0.0) { $0 + Self.pidPhysFootprintMB($1) }
                let gwMB = self.cachedGatewayPids.reduce(0.0) { $0 + Self.pidPhysFootprintMB($1) }

                // Fetch 60s spans once from profiler (covers 1s, 5s, 10s, 1m in a single lock acquisition!)
                let spans60s = prof?.recentSpans(lastSeconds: 60.0, now: nowEpoch, includeSkipped: false) ?? []
                let depthHz = prof?.blockStat("depth3d", now: nowEpoch).hz ?? 0.0
                let yoloHz = prof?.blockStat("yolo", now: nowEpoch).hz ?? 0.0
                let aneHz = depthHz + yoloHz

                var cpuByWin: [String: LaneStackedSummary] = [:]
                var gpuByWin: [String: LaneStackedSummary] = [:]
                var aneByWin: [String: LaneStackedSummary] = [:]
                var tasksByWin: [String: [TaskLatencyRow]] = [:]

                for w in WorkloadWindow.allCases {
                    let wSec = w.seconds
                    let cutoff = nowEpoch - wSec
                    let winSpans = spans60s.filter { $0.endTime >= cutoff }

                    // Average App CPU% over this window (normalized to 0..100% single-core scale or multi-core capped)
                    let cpuHistSlice = self.cpuPctHistory.filter { $0.ts >= cutoff }
                    let avgAppCPUPct = cpuHistSlice.isEmpty ? appCPU : (cpuHistSlice.reduce(0.0) { $0 + $1.pct } / Double(cpuHistSlice.count))

                    let gpuHasWeb = winSpans.contains { $0.lane == "GPU" && $0.task == "Web推流 (Metal)" }
                    cpuByWin[w.rawValue] = Self.buildStackedLane(
                        lane: "CPU",
                        windowKey: w.rawValue,
                        windowSec: wSec,
                        cutoff: cutoff,
                        nowEpoch: nowEpoch,
                        spans: winSpans.filter { $0.lane == "CPU" },
                        extraOtherPct: avgAppCPUPct,
                        live: live,
                        gpuHandlesWeb: gpuHasWeb || V3MetalJPEGEncoder.shared.isMetalBacked
                    )
                    gpuByWin[w.rawValue] = Self.buildStackedLane(
                        lane: "GPU",
                        windowKey: w.rawValue,
                        windowSec: wSec,
                        cutoff: cutoff,
                        nowEpoch: nowEpoch,
                        spans: winSpans.filter { $0.lane == "GPU" },
                        extraOtherPct: nil,
                        live: live
                    )
                    aneByWin[w.rawValue] = Self.buildStackedLane(
                        lane: "ANE",
                        windowKey: w.rawValue,
                        windowSec: wSec,
                        cutoff: cutoff,
                        nowEpoch: nowEpoch,
                        spans: winSpans.filter { $0.lane == "ANE" },
                        extraOtherPct: nil,
                        live: live
                    )
                    tasksByWin[w.rawValue] = Self.buildAllTaskLatencies(
                        windowSec: wSec,
                        cutoff: cutoff,
                        nowEpoch: nowEpoch,
                        spans: winSpans,
                        live: live
                    )
                }

                // Dynamic Stacked Memory Composition (real components in MB)
                let aiTotalMB = max(1.0, appMem.internalMB + appMem.metalCoreMLMB + appMem.compressedMB + mlxMB + gwMB)
                var memParts: [MemoryComponent] = []
                func addMem(id: String, label: String, mb: Double, colorKey: String, desc: String) {
                    guard mb >= 1.0 else { return }
                    let aiShare = (mb / aiTotalMB) * 100.0
                    let sysShare = totalSysMB > 0 ? (mb / totalSysMB) * 100.0 : 0.0
                    memParts.append(MemoryComponent(
                        id: id,
                        label: label,
                        mb: mb,
                        shareOfAIPct: aiShare,
                        shareOfSysPct: sysShare,
                        colorKey: colorKey,
                        detailText: String(format: "[MEM] %@: %@ (佔 AI %.1f%% • 佔系統 %.1f%%)", desc, Self.formatMB(mb), aiShare, sysShare)
                    ))
                }
                addMem(id: "mem_mlx", label: "MLX模型", mb: mlxMB, colorKey: "vlm", desc: "本地 MLX 伺服器 (local_d1: Qwen2.5-VL / d1-omni)")
                addMem(id: "mem_app", label: "App本體", mb: appMem.internalMB, colorKey: "s0", desc: "PS5 AI Studio Swift / UI / 畫面與歷史緩衝")
                addMem(id: "mem_metal", label: "CoreML/Metal", mb: appMem.metalCoreMLMB, colorKey: "depth", desc: "CoreML ANE (DepthV2/YOLO11n) & VideoToolbox IOSurface")
                addMem(id: "mem_gw", label: "Web閘道", mb: gwMB, colorKey: "web", desc: "8767 獨立 Web Gateway (Python FastAPI)")
                addMem(id: "mem_comp", label: "壓縮頁", mb: appMem.compressedMB, colorKey: "mem", desc: "macOS 壓縮記憶體頁")
                memParts.sort { $0.mb > $1.mb }

                // Main-thread UI lag probe
                let nowRef = Date().timeIntervalSinceReferenceDate
                let lagMs: Double
                if self.pingInFlight && self.lastPingAt > 0 {
                    lagMs = max(self.maxMainLagMsWindow, (nowRef - self.lastPingAt) * 1000.0)
                } else {
                    lagMs = self.maxMainLagMsWindow
                }
                self.maxMainLagMsWindow = 0.0
                if !self.pingInFlight {
                    self.pingInFlight = true
                    self.lastPingAt = nowRef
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
                    appFootprintMB: appMem.totalFootprintMB,
                    mainLagMs: lagMs,
                    maxFrameGapMs: live.maxFrameGapMs,
                    h264DecodeMs: live.h264DecodeMs,
                    streamFPS: live.streamFPS
                ))

                let next = Snapshot(
                    appCPUPct: appCPU,
                    gpuPct: gpuPct,
                    aneHz: aneHz,
                    appFootprintMB: appMem.totalFootprintMB,
                    aiStackTotalMB: aiTotalMB,
                    memTotalGB: totalGB,
                    mainLagMs: lagMs,
                    h264DecodeMs: live.h264DecodeMs,
                    cpuByWindow: cpuByWin,
                    gpuByWindow: gpuByWin,
                    aneByWindow: aneByWin,
                    tasksByWindow: tasksByWin,
                    memComponents: memParts
                )
                self.snapLock.withLock {
                    self.latestThreadSafeSnapshot = next
                }
                DispatchQueue.main.async {
                    self.snapshot = next
                }
            }
        }
    }

    private static func buildStackedLane(
        lane: String,
        windowKey: String,
        windowSec: Double,
        cutoff: Double,
        nowEpoch: Double,
        spans: [ComputeSpan],
        extraOtherPct: Double?,
        live: LiveState,
        gpuHandlesWeb: Bool = false
    ) -> LaneStackedSummary {
        var taskBusyMs: [String: Double] = [:]
        var taskCounts: [String: Int] = [:]

        for sp in spans {
            // Clip span duration accurately to the active window [cutoff, nowEpoch]
            let s0 = max(cutoff, sp.startTime)
            let s1 = min(nowEpoch, sp.endTime)
            let clippedMs = max(0.0, (s1 - s0) * 1000.0)
            guard clippedMs > 0 else { continue }
            taskBusyMs[sp.task, default: 0.0] += clippedMs
            taskCounts[sp.task, default: 0] += 1
        }

        // If GPU has active PS5 video stream but H.264 spans weren't recorded in profiler yet, estimate from live decode ms
        if lane == "GPU" && taskBusyMs["H.264 解碼"] == nil && live.isConnected && live.streamFPS > 0 {
            let estPerSecMs = Double(live.streamFPS) * live.h264DecodeMs
            taskBusyMs["H.264 解碼"] = estPerSecMs * windowSec
            taskCounts["H.264 解碼"] = Int(Double(live.streamFPS) * windowSec)
        }

        // 60 frames @ 60Hz = 1.0s = 1000.0ms budget per lane
        var segments: [WorkloadSegment] = []
        var trackedPctSum = 0.0
        for (task, totalMs) in taskBusyMs {
            let msPer60f = totalMs / windowSec
            let pct = (msPer60f / 1000.0) * 100.0
            guard pct >= 0.05 else { continue }
            trackedPctSum += pct
            let callsPer60f = Double(taskCounts[task] ?? 0) / windowSec
            let (desc, cKey) = describeTask(task)
            let detail = String(
                format: "[%@ • %@均/60f] %@: %.1f%% (%.1fms/60f • %.2fms/幀 • %.1f次/60f)",
                lane, windowKey, desc, pct, msPer60f, msPer60f / 60.0, callsPer60f
            )
            segments.append(WorkloadSegment(
                id: "\(lane)_\(windowKey)_\(task)",
                task: task,
                msPer60Frames: msPer60f,
                pctOfBudget: pct,
                msPerFrame: msPer60f / 60.0,
                callsPer60f: callsPer60f,
                colorKey: cKey,
                detailText: detail
            ))
        }

        // For CPU, show recording / Web MJPEG / SwiftUI & Chiaki network overhead so stacked bar matches real process CPU%
        if lane == "CPU", let procPct = extraOtherPct {
            let coreCount = max(1.0, Double(ProcessInfo.processInfo.processorCount))
            // Normalize macOS multi-core CPU% to 100% of one full 60f core budget (cap at 100% if single-core, or show real%)
            let normalizedTotal = min(100.0, procPct / max(1.0, min(4.0, coreCount * 0.25)))
            var remaining = max(0.0, normalizedTotal - trackedPctSum)
            if live.isRecording && remaining > 1.0 {
                let recPct = min(remaining, 12.0)
                remaining -= recPct
                let ms60 = recPct * 10.0
                segments.append(WorkloadSegment(
                    id: "CPU_\(windowKey)_錄影寫檔",
                    task: "錄影寫檔",
                    msPer60Frames: ms60,
                    pctOfBudget: recPct,
                    msPerFrame: ms60 / 60.0,
                    callsPer60f: 50.0,
                    colorKey: "rec",
                    detailText: String(format: "[CPU • %@均/60f] 錄影寫檔管線: %.1f%% (%.0fms/60f)", windowKey, recPct, ms60)
                ))
            }
            if live.isWebLive && !gpuHandlesWeb && remaining > 0.8 {
                let webPct = min(remaining, 6.0)
                remaining -= webPct
                let ms60 = webPct * 10.0
                segments.append(WorkloadSegment(
                    id: "CPU_\(windowKey)_Web推流",
                    task: "Web推流",
                    msPer60Frames: ms60,
                    pctOfBudget: webPct,
                    msPerFrame: ms60 / 60.0,
                    callsPer60f: 30.0,
                    colorKey: "web",
                    detailText: String(format: "[CPU • %@均/60f] LAN Web 串流封裝: %.1f%% (%.0fms/60f)", windowKey, webPct, ms60)
                ))
            }
            if remaining >= 0.5 {
                let ms60 = remaining * 10.0
                let residualTask = live.isNativeWindowVisible ? "Chiaki 收包/音訊 + UI" : "Chiaki 收包/音訊"
                let residualDetail = live.isNativeWindowVisible
                    ? String(format: "[CPU • %@均/60f] Chiaki UDP收包/Opus音訊/H.264封裝 + SwiftUI 介面: %.1f%% (進程總CPU %.0f%%)", windowKey, remaining, procPct)
                    : String(format: "[CPU • %@均/60f] 無介面模式 · Chiaki UDP收包/Opus音訊/H.264封裝 & :8766 HTTP: %.1f%% (進程總CPU %.0f%%)", windowKey, remaining, procPct)
                segments.append(WorkloadSegment(
                    id: "CPU_\(windowKey)_UI/Chiaki",
                    task: residualTask,
                    msPer60Frames: ms60,
                    pctOfBudget: remaining,
                    msPerFrame: ms60 / 60.0,
                    callsPer60f: 60.0,
                    colorKey: "other",
                    detailText: residualDetail
                ))
            }
        }

        segments.sort { $0.pctOfBudget > $1.pctOfBudget }
        let totalPct = segments.reduce(0.0) { $0 + $1.pctOfBudget }
        let totalMs = segments.reduce(0.0) { $0 + $1.msPer60Frames }
        return LaneStackedSummary(
            lane: lane,
            windowKey: windowKey,
            totalPct: totalPct,
            totalMsPer60f: totalMs,
            segments: segments
        )
    }

    private static func buildAllTaskLatencies(
        windowSec: Double,
        cutoff: Double,
        nowEpoch: Double,
        spans: [ComputeSpan],
        live: LiveState
    ) -> [TaskLatencyRow] {
        struct Acc {
            let lane: String
            let task: String
            var durations: [Double] = []
            var clippedBusyMs: Double = 0.0
        }
        var grouped: [String: Acc] = [:]
        for sp in spans {
            let key = "\(sp.lane)|\(sp.task)"
            var acc = grouped[key] ?? Acc(lane: sp.lane, task: sp.task)
            acc.durations.append(sp.durationMs)
            let s0 = max(cutoff, sp.startTime)
            let s1 = min(nowEpoch, sp.endTime)
            acc.clippedBusyMs += max(0.0, (s1 - s0) * 1000.0)
            grouped[key] = acc
        }

        func buildRows() -> [TaskLatencyRow] {
            var rows: [TaskLatencyRow] = []
            rows.reserveCapacity(grouped.count + 1)
            for (key, acc) in grouped {
                let cnt = acc.durations.count
                guard cnt > 0 else { continue }
                let sorted = acc.durations.sorted()
                let avg = acc.durations.reduce(0.0, +) / Double(cnt)
                let p95Idx = min(cnt - 1, max(0, Int(Double(cnt - 1) * 0.95)))
                let p95 = sorted[p95Idx]
                let mx = sorted[cnt - 1]
                let msPer60f = acc.clippedBusyMs / max(0.1, windowSec)
                let (desc, cKey) = describeTask(acc.task)
                rows.append(TaskLatencyRow(
                    id: key,
                    lane: acc.lane,
                    task: acc.task,
                    detail: desc,
                    colorKey: cKey,
                    avgMs: avg,
                    p95Ms: p95,
                    maxMs: mx,
                    hz: Double(cnt) / max(0.1, windowSec),
                    sharePct: (msPer60f / 1000.0) * 100.0,
                    count: cnt
                ))
            }
            return rows
        }

        var out = buildRows()

        // Include live H.264 GPU decode row when connected even if spans aren't logged per-frame
        let h264Key = "GPU|H.264 解碼"
        if grouped[h264Key] == nil && live.isConnected && live.streamFPS > 0 {
            let estCount = max(1, Int((Double(live.streamFPS) * windowSec).rounded()))
            let (desc, cKey) = describeTask("H.264 解碼")
            let msPer60f = Double(live.streamFPS) * live.h264DecodeMs
            out.append(TaskLatencyRow(
                id: h264Key,
                lane: "GPU",
                task: "H.264 解碼",
                detail: desc,
                colorKey: cKey,
                avgMs: live.h264DecodeMs,
                p95Ms: live.h264DecodeMs,
                maxMs: live.h264DecodeMs,
                hz: Double(live.streamFPS),
                sharePct: (msPer60f / 1000.0) * 100.0,
                count: estCount
            ))
        }

        return sortTaskRows(out)
    }

    private static func sortTaskRows(_ rows: [TaskLatencyRow]) -> [TaskLatencyRow] {
        func laneOrder(_ l: String) -> Int {
            switch l {
            case "ANE": return 0
            case "GPU": return 1
            case "CPU": return 2
            default: return 3
            }
        }
        return rows.sorted { a, b in
            if a.lane != b.lane { return laneOrder(a.lane) < laneOrder(b.lane) }
            if abs(a.sharePct - b.sharePct) > 0.2 { return a.sharePct > b.sharePct }
            return a.avgMs > b.avgMs
        }
    }

    static func formatMB(_ mb: Double) -> String {
        if mb >= 1024.0 {
            return String(format: "%.2f GB", mb / 1024.0)
        }
        return String(format: "%.0f MB", mb)
    }

    static func formatMBCompact(_ mb: Double) -> String {
        if mb >= 1024.0 {
            return String(format: "%.1fG", mb / 1024.0)
        }
        return String(format: "%.0fM", mb)
    }

    static func describeTaskPublic(_ task: String) -> String {
        describeTask(task).0
    }

    private static func describeTask(_ task: String) -> (String, String) {
        let lower = task.lowercased()
        if lower.contains("sharpdepth") { return ("V2 SHARP • SharpDepthM4_V2 Metric Depth (0.8–80m CoreML Pure-ANE)", "depth") }
        if lower.contains("v3 vision") || lower.contains("v2.2 vision") { return ("V3 • VisionV3 編碼器 (Depth + 8類語意 + S1-13 + 車輛偵測 CoreML ANE)", "depth") }
        if lower.contains("v3 worldmodel") || lower.contains("v2.2 worldmodel") || lower.contains("v2.2-final") { return ("V3 • WorldModelV3 世界模型 (RoPE + 32Mem + Policy + Traj5 CoreML ANE)", "yolo") }
        if lower.contains("metal 視覺前處理") { return ("Stage 01b • Metal GPU 視覺前處理 (縮放 + FP16 NCHW + 光流陀螺儀 + 動態偵測)", "depth") }
        if lower.contains("metal 車道感測") { return ("Stage 02b • Metal GPU 720p 車道線與路緣感測 (obs.lane)", "yolo") }
        if lower.contains("metal eventroi") { return ("Stage 02c • Metal GPU Event ROI 特徵匹配 (cv.match / gpuFeatures)", "ocr") }
        if lower.contains("web推流 (metal)") { return ("Stage 05 • Metal GPU Web 串流縮放與 JPEG 編碼", "web") }
        if lower.contains("v3 s0") || lower.contains("v2.2 s0") { return ("V3 • S0 Hybrid FSM + 狀態機與安全仲裁 (純 CPU)", "s0") }
        if lower.contains("h.264") { return ("Stage 01 • H.264 VideoToolbox 硬體解碼 (GPU)", "video") }
        if lower.contains("flowdepth") { return ("Stage 02 • Metal GPU 60fps 光流深度補幀＋RGB雙邊修邊 (GPU)", "depth") }
        if lower.contains("depth") { return ("Stage 02 • DepthAnythingV2 4Hz 絕對深度錨點 (CoreML ANE)", "depth") }
        if lower.contains("sem") { return ("Stage 02 • YOLO26-Sem ADE20K 150類水域/天空/路面語意分割 (CoreML ANE)", "ocr") }
        if lower.contains("yolo26") { return ("Stage 02 • YOLO26n 物件與主角偵測 (CoreML ANE)", "yolo") }
        if lower.contains("yolo") { return ("Stage 02 • YOLO11n 物件與主角偵測 (CoreML ANE)", "yolo") }
        if lower.contains("clip") { return ("Stage 02 • MobileCLIP-S0 5切片零樣本語意 (CoreML ANE)", "web") }
        if lower.contains("vit") { return ("Stage 02 • FastViT-T8 1000類細粒度辨識 (CoreML ANE)", "vlm") }
        if lower.contains("fsd") { return ("Stage 02 • FSD 214×120 深度殘差與車道 (CPU)", "s0") }
        if lower.contains("ocr") { return ("Stage 02 • Apple Vision OCR (ANE)", "ocr") }
        if lower.contains("hud") { return ("Stage 02 • Zero-Copy HUD / 通緝 / 血量掃描 (CPU)", "s0") }
        if lower.contains("qwen") || lower.contains("vlm") { return ("Stage 02 • 本地 VLM (Qwen2.5-VL / MLX GPU)", "vlm") }
        if lower.contains("d1") || lower.contains("jev") { return ("Stage 03 • 本地 Jev (d1-omni / MLX GPU)", "jev") }
        if lower.contains("s2") || lower.contains("system") { return ("Stage 03 • System 2 長期目標反思 (MLX GPU)", "s2") }
        if lower.contains("swift") || lower.contains("s0") { return ("Stage 04 • Swift S0 (60Hz 零拷貝控制)", "s0") }
        if lower.contains("錄影") { return ("錄影寫檔管線", "rec") }
        if lower.contains("web") { return ("Web 串流推流", "web") }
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

    private static func sampleAppMemoryBreakdown() -> (totalFootprintMB: Double, internalMB: Double, metalCoreMLMB: Double, compressedMB: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0, 0, 0) }
        let total = Double(info.phys_footprint) / 1_048_576.0
        let internalMB = Double(info.internal) / 1_048_576.0
        let compressedMB = Double(info.compressed) / 1_048_576.0
        let metalCoreMLMB = max(0.0, total - internalMB - compressedMB)
        return (total, internalMB, metalCoreMLMB, compressedMB)
    }

    private static func findPids(matching pattern: String) -> [pid_t] {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        proc.arguments = ["-f", pattern]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            return []
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        guard let str = String(data: data, encoding: .utf8) else { return [] }
        return str.split(whereSeparator: \.isNewline).compactMap { pid_t($0.trimmingCharacters(in: .whitespaces)) }
    }

    private static func pidPhysFootprintMB(_ pid: pid_t) -> Double {
        var rinfo = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &rinfo) { ptr in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { _ in
                proc_pid_rusage(pid, RUSAGE_INFO_V4, UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: rusage_info_t?.self))
            }
        }
        guard rc == 0 else { return 0.0 }
        return Double(rinfo.ri_phys_footprint) / 1_048_576.0
    }
}

/// 60-Frame Stacked Workload (1s / 5s / 10s / 1m) + Dynamic Stacked Memory Composition Panel for macOS App.
struct SystemResourceChartPanelView: View {
    let model: NativePS5StudioModel
    @Binding var isExpanded: Bool
    let fixedHeight: CGFloat?
    @ObservedObject var sampler: SystemResourceSampler
    @State private var selectedWindow: SystemResourceSampler.WorkloadWindow = .s5
    @State private var showAllFourWindows: Bool = false
    @State private var showTaskList: Bool = true
    @State private var hoveredDetail: String? = nil

    init(model: NativePS5StudioModel, isExpanded: Binding<Bool>, fixedHeight: CGFloat? = nil) {
        self.model = model
        self._isExpanded = isExpanded
        self.fixedHeight = fixedHeight
        self._sampler = ObservedObject(wrappedValue: model.resourceSampler)
    }

    var body: some View {
        let s = sampler.snapshot
        let wKey = selectedWindow.rawValue
        let cpuSum = s.cpuByWindow[wKey] ?? .init(lane: "CPU", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])
        let gpuSum = s.gpuByWindow[wKey] ?? .init(lane: "GPU", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])
        let aneSum = s.aneByWindow[wKey] ?? .init(lane: "ANE", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])
        let taskRows = s.tasksByWindow[wKey] ?? []
        let baseExpandedH: CGFloat = showAllFourWindows ? 204 : 114
        let panelHeight: CGFloat = !isExpanded ? 24 : (fixedHeight ?? (baseExpandedH + (showTaskList ? 116 : 0)))

        VStack(alignment: .leading, spacing: 3) {
            // Header: Title + 1s/5s/10s/1m Window Picker + 4-Window Compare + 10m Trace Button
            HStack(spacing: 4) {
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        isExpanded.toggle()
                        if isExpanded {
                            model.setMiniTraceExpanded(true)
                        }
                        if !isExpanded { hoveredDetail = nil }
                    }
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 8.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text("xPU 60f")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundColor(isExpanded ? .mint : .secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                if isExpanded {
                    HStack(spacing: 2) {
                        ForEach(SystemResourceSampler.WorkloadWindow.allCases) { w in
                            Button {
                                selectedWindow = w
                                showAllFourWindows = false
                            } label: {
                                Text(w.rawValue)
                                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 4.5)
                                    .padding(.vertical, 1.5)
                                    .background(!showAllFourWindows && selectedWindow == w ? Color.cyan.opacity(0.28) : Color.white.opacity(0.06))
                                    .foregroundColor(!showAllFourWindows && selectedWindow == w ? .cyan : .secondary)
                                    .cornerRadius(3.5)
                            }
                            .buttonStyle(.plain)
                        }
                        Button {
                            withAnimation(.easeInOut(duration: 0.14)) {
                                showAllFourWindows.toggle()
                            }
                        } label: {
                            Text("4窗")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 4.5)
                                .padding(.vertical, 1.5)
                                .background(showAllFourWindows ? Color.orange.opacity(0.28) : Color.white.opacity(0.06))
                                .foregroundColor(showAllFourWindows ? .orange : .secondary)
                                .cornerRadius(3.5)
                        }
                        .buttonStyle(.plain)
                        .help("同時對比 1s / 5s / 10s / 1m 的 60f 平均 Workload 堆疊")

                        Button {
                            withAnimation(.easeInOut(duration: 0.14)) {
                                showTaskList.toggle()
                            }
                        } label: {
                            Text("清單(\(taskRows.count))")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 4.5)
                                .padding(.vertical, 1.5)
                                .background(showTaskList ? Color.mint.opacity(0.26) : Color.white.opacity(0.06))
                                .foregroundColor(showTaskList ? .mint : .secondary)
                                .cornerRadius(3.5)
                        }
                        .buttonStyle(.plain)
                        .help("條列此區間所有工作與平均延遲 (avg / P95 / Hz)")
                    }
                } else {
                    let memMB = s.aiStackTotalMB > 1 ? s.aiStackTotalMB : s.appFootprintMB
                    Text(String(
                        format: "即時監控中 · CPU %.0f%% · GPU 0%% · ANE %.0f%% · MEM %@",
                        cpuSum.totalPct,
                        aneSum.totalPct,
                        SystemResourceSampler.formatMBCompact(memMB)
                    ))
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.mint.opacity(0.88))
                    .lineLimit(1)
                }

                Spacer(minLength: 2)
            }
            .frame(height: 17)

            if isExpanded {
                if let fixedH = fixedHeight {
                    let barsBudget: CGFloat = showAllFourWindows ? 156 : 70
                    let tableH = max(56, fixedH - barsBudget - 38)
                    if showAllFourWindows {
                        multiWindowLaneBlock(lane: "CPU", map: s.cpuByWindow, tint: .cyan)
                        multiWindowLaneBlock(lane: "GPU", map: s.gpuByWindow, tint: .mint)
                        multiWindowLaneBlock(lane: "ANE", map: s.aneByWindow, tint: .purple)
                    } else {
                        stackedWorkloadRow(summary: cpuSum, defaultTint: .cyan)
                        stackedWorkloadRow(summary: gpuSum, defaultTint: .mint)
                        stackedWorkloadRow(summary: aneSum, defaultTint: .purple)
                    }
                    stackedMemoryRow(components: s.memComponents, totalAIMB: s.aiStackTotalMB, sysGB: s.memTotalGB)
                    if showTaskList {
                        taskLatencyTable(rows: taskRows, windowKey: wKey, height: tableH)
                    }
                } else {
                    if showAllFourWindows {
                        multiWindowLaneBlock(lane: "CPU", map: s.cpuByWindow, tint: .cyan)
                        multiWindowLaneBlock(lane: "GPU", map: s.gpuByWindow, tint: .mint)
                        multiWindowLaneBlock(lane: "ANE", map: s.aneByWindow, tint: .purple)
                    } else {
                        stackedWorkloadRow(summary: cpuSum, defaultTint: .cyan)
                        stackedWorkloadRow(summary: gpuSum, defaultTint: .mint)
                        stackedWorkloadRow(summary: aneSum, defaultTint: .purple)
                    }

                    // Row 4: Dynamic Stacked Memory Composition Bar
                    stackedMemoryRow(components: s.memComponents, totalAIMB: s.aiStackTotalMB, sysGB: s.memTotalGB)

                    // Row 5 (Default ON when expanded): All Tasks & Average Latency Table (fixed 112px height, scrollable)
                    if showTaskList {
                        taskLatencyTable(rows: taskRows, windowKey: wKey, height: 110)
                    }
                }

                // Bottom single-line hover / top-workload legend (strictly fixed height)
                HStack(spacing: 4) {
                    if let hoveredDetail {
                        Text(hoveredDetail)
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(.yellow)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    } else {
                        let topItems = ([gpuSum, aneSum, cpuSum].flatMap(\.segments).prefix(4))
                        if topItems.isEmpty {
                            Text(String(format: "每 60 幀 (1s) 堆疊佔比 • 幀距 %.0fms • 滑鼠移上色塊看明細", model.decoder.frameHealthSnapshot().maxGapMs))
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundColor(.secondary)
                                .lineLimit(1)
                        } else {
                            ForEach(Array(topItems)) { seg in
                                HStack(spacing: 2) {
                                    RoundedRectangle(cornerRadius: 1.5)
                                        .fill(blockColor(seg.colorKey, fallback: .cyan))
                                        .frame(width: 6, height: 6)
                                    Text(String(format: "%@ %.0f%%", seg.task, seg.pctOfBudget))
                                        .font(.system(size: 8, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.white.opacity(0.82))
                                        .lineLimit(1)
                                }
                            }
                        }
                    }
                    Spacer(minLength: 0)
                }
                .frame(height: 13)
            }
        }
        .padding(.horizontal, fixedHeight != nil ? 5 : 8)
        .padding(.vertical, fixedHeight != nil ? 3 : 4)
        .frame(height: panelHeight)
        .background(Color(red: 0.042, green: 0.056, blue: 0.088))
        .cornerRadius(fixedHeight != nil ? 5 : 0)
        .overlay(
            RoundedRectangle(cornerRadius: fixedHeight != nil ? 5 : 0)
                .stroke(Color.mint.opacity(fixedHeight != nil ? 0.22 : 0.0), lineWidth: 0.7)
        )
        .clipped()
        .onAppear { model.setMiniTraceExpanded(true) }
    }

    private func laneBadgeColor(_ lane: String) -> Color {
        switch lane {
        case "ANE": return .purple
        case "GPU": return .mint
        case "CPU": return .cyan
        default: return .orange
        }
    }

    private func formatLatencyMs(_ ms: Double) -> String {
        if ms >= 100.0 { return String(format: "%.0fms", ms) }
        if ms >= 10.0 { return String(format: "%.1fms", ms) }
        return String(format: "%.2fms", ms)
    }

    private func taskLatencyTable(rows: [SystemResourceSampler.TaskLatencyRow], windowKey: String, height: CGFloat = 110) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            // Table header
            HStack(spacing: 4) {
                Text("裝置").frame(width: 30, alignment: .leading)
                Text("全部工作 (\(windowKey) 區間 • \(rows.count) 項)").frame(maxWidth: .infinity, alignment: .leading)
                Text("平均延遲").frame(width: 56, alignment: .trailing)
                Text("P95").frame(width: 48, alignment: .trailing)
                Text("頻率").frame(width: 42, alignment: .trailing)
                Text("60f佔比").frame(width: 44, alignment: .trailing)
                Text("次數").frame(width: 34, alignment: .trailing)
            }
            .font(.system(size: 7.8, weight: .bold, design: .monospaced))
            .foregroundColor(.secondary)
            .padding(.horizontal, 5)
            .padding(.top, 3)

            Divider().background(Color.white.opacity(0.08))

            if rows.isEmpty {
                HStack {
                    Text("目前 \(windowKey) 區間尚無執行紀錄（連線 PS5、開啟環境模擬或啟動 AI 後立即條列所有工作與平均延遲）")
                        .font(.system(size: 8.2, design: .monospaced))
                        .foregroundColor(.secondary.opacity(0.8))
                        .lineLimit(2)
                    Spacer()
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 6)
                Spacer(minLength: 0)
            } else {
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(spacing: 1.5) {
                        ForEach(rows) { row in
                            let lCol = laneBadgeColor(row.lane)
                            HStack(spacing: 4) {
                                Text(row.lane)
                                    .font(.system(size: 7.2, weight: .black, design: .monospaced))
                                    .foregroundColor(.black)
                                    .frame(width: 28, height: 12)
                                    .background(lCol.opacity(0.92))
                                    .cornerRadius(2.5)
                                HStack(spacing: 3) {
                                    RoundedRectangle(cornerRadius: 1.5)
                                        .fill(blockColor(row.colorKey, fallback: lCol))
                                        .frame(width: 6, height: 6)
                                    Text(row.task)
                                        .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                        .lineLimit(1)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)

                                Text(formatLatencyMs(row.avgMs))
                                    .font(.system(size: 8.4, weight: .black, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(row.avgMs >= 100 ? .orange : (row.avgMs >= 30 ? .yellow : .mint))
                                    .frame(width: 56, alignment: .trailing)

                                Text(formatLatencyMs(row.p95Ms))
                                    .font(.system(size: 8.0, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(.white.opacity(0.75))
                                    .frame(width: 48, alignment: .trailing)

                                Text(String(format: "%.1fHz", row.hz))
                                    .font(.system(size: 8.0, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(.cyan.opacity(0.9))
                                    .frame(width: 42, alignment: .trailing)

                                Text(String(format: "%.1f%%", row.sharePct))
                                    .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(row.sharePct >= 50 ? .orange : .white.opacity(0.85))
                                    .frame(width: 44, alignment: .trailing)

                                Text("\(row.count)")
                                    .font(.system(size: 7.8, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(.secondary)
                                    .frame(width: 34, alignment: .trailing)
                            }
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.white.opacity(0.025))
                            .cornerRadius(3)
                            .contentShape(Rectangle())
                            .onHover { hovering in
                                let info = String(format: "[%@] %@ • 平均 %@ • P95 %@ • 最大 %@ • %.1fHz (%d次)",
                                                  row.lane, row.detail,
                                                  formatLatencyMs(row.avgMs), formatLatencyMs(row.p95Ms), formatLatencyMs(row.maxMs),
                                                  row.hz, row.count)
                                if hovering { hoveredDetail = info }
                                else if hoveredDetail == info { hoveredDetail = nil }
                            }
                            .help(row.detail)
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
        }
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .topLeading)
        .background(Color.black.opacity(0.28))
        .cornerRadius(4)
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.white.opacity(0.08), lineWidth: 0.7))
    }

    private func blockColor(_ key: String, fallback: Color) -> Color {
        switch key {
        case "s0": return .cyan
        case "rec": return .pink
        case "web": return .teal
        case "video": return Color(red: 0.22, green: 0.64, blue: 0.98)
        case "jev": return .blue
        case "vlm": return .green
        case "s2": return .purple
        case "depth": return Color(red: 0.68, green: 0.38, blue: 0.96)
        case "yolo": return .indigo
        case "ocr": return Color(red: 0.96, green: 0.32, blue: 0.48)
        case "mem": return .orange
        case "other": return Color(red: 0.42, green: 0.52, blue: 0.68)
        default: return fallback
        }
    }

    private func stackedWorkloadRow(summary: SystemResourceSampler.LaneStackedSummary, defaultTint: Color) -> some View {
        let total = summary.totalPct
        let scaleMax = max(100.0, total)
        let pctTint: Color = total >= 95 ? .red : (total >= 75 ? .orange : defaultTint)

        return HStack(spacing: 5) {
            HStack(spacing: 3) {
                Circle()
                    .fill(total > 0.1 ? defaultTint : Color.gray.opacity(0.35))
                    .frame(width: 5, height: 5)
                Text(summary.lane)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.88))
            }
            .frame(width: 32, alignment: .leading)

            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let h = geo.size.height
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Color.white.opacity(0.05))
                    // Subtle 25 / 50 / 75% budget ticks
                    ForEach([0.25, 0.5, 0.75], id: \.self) { frac in
                        Rectangle()
                            .fill(Color.white.opacity(0.08))
                            .frame(width: 0.5, height: h)
                            .offset(x: w * frac)
                    }
                    HStack(spacing: 1) {
                        ForEach(summary.segments) { seg in
                            let segW = max(3, w * (seg.pctOfBudget / scaleMax))
                            let col = blockColor(seg.colorKey, fallback: defaultTint)
                            ZStack(alignment: .leading) {
                                Rectangle().fill(col.opacity(0.86))
                                if segW >= 36 {
                                    Text(String(format: "%@ %.0f%%", seg.task, seg.pctOfBudget))
                                        .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                        .lineLimit(1)
                                        .padding(.horizontal, 2.5)
                                }
                            }
                            .frame(width: segW, height: h - 1)
                            .contentShape(Rectangle())
                            .onHover { hovering in
                                if hovering { hoveredDetail = seg.detailText }
                                else if hoveredDetail == seg.detailText { hoveredDetail = nil }
                            }
                            .help(seg.detailText)
                        }
                        Spacer(minLength: 0)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 3))
                }
            }
            .frame(height: 14)

            Text(total > 0.1 ? String(format: "%.0f%%", total) : "0%")
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(pctTint)
                .frame(width: 34, alignment: .trailing)
        }
    }

    private func multiWindowLaneBlock(lane: String, map: [String: SystemResourceSampler.LaneStackedSummary], tint: Color) -> some View {
        HStack(alignment: .center, spacing: 5) {
            Text(lane)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundColor(tint)
                .frame(width: 28, alignment: .leading)

            VStack(spacing: 1.5) {
                ForEach(SystemResourceSampler.WorkloadWindow.allCases) { w in
                    let sum = map[w.rawValue] ?? .init(lane: lane, windowKey: w.rawValue, totalPct: 0, totalMsPer60f: 0, segments: [])
                    let scaleMax = max(100.0, sum.totalPct)
                    HStack(spacing: 3) {
                        Text(w.rawValue)
                            .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                            .foregroundColor(.secondary)
                            .frame(width: 20, alignment: .leading)
                        GeometryReader { geo in
                            let bw = max(1, geo.size.width)
                            ZStack(alignment: .leading) {
                                RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.05))
                                HStack(spacing: 0.5) {
                                    ForEach(sum.segments) { seg in
                                        let segW = max(2, bw * (seg.pctOfBudget / scaleMax))
                                        Rectangle()
                                            .fill(blockColor(seg.colorKey, fallback: tint).opacity(0.88))
                                            .frame(width: segW, height: geo.size.height)
                                            .onHover { hovering in
                                                if hovering { hoveredDetail = seg.detailText }
                                                else if hoveredDetail == seg.detailText { hoveredDetail = nil }
                                            }
                                            .help(seg.detailText)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .clipShape(RoundedRectangle(cornerRadius: 2))
                            }
                        }
                        .frame(height: 8.5)
                        Text(String(format: "%3.0f%%", sum.totalPct))
                            .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(sum.totalPct >= 80 ? .orange : tint)
                            .frame(width: 28, alignment: .trailing)
                    }
                }
            }
        }
        .padding(.vertical, 1)
    }

    private func stackedMemoryRow(components: [SystemResourceSampler.MemoryComponent], totalAIMB: Double, sysGB: Double) -> some View {
        HStack(spacing: 5) {
            HStack(spacing: 3) {
                Circle()
                    .fill(Color.orange)
                    .frame(width: 5, height: 5)
                Text("MEM")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.88))
            }
            .frame(width: 32, alignment: .leading)

            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let h = geo.size.height
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Color.white.opacity(0.05))
                    HStack(spacing: 1) {
                        ForEach(components) { comp in
                            let segW = max(4, w * (comp.shareOfAIPct / 100.0))
                            let col = blockColor(comp.colorKey, fallback: .orange)
                            ZStack(alignment: .leading) {
                                Rectangle().fill(col.opacity(0.84))
                                if segW >= 42 {
                                    Text("\(comp.label) \(SystemResourceSampler.formatMBCompact(comp.mb))")
                                        .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                        .lineLimit(1)
                                        .padding(.horizontal, 2.5)
                                }
                            }
                            .frame(width: segW, height: h - 1)
                            .contentShape(Rectangle())
                            .onHover { hovering in
                                if hovering { hoveredDetail = comp.detailText }
                                else if hoveredDetail == comp.detailText { hoveredDetail = nil }
                            }
                            .help(comp.detailText)
                        }
                        Spacer(minLength: 0)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 3))
                }
            }
            .frame(height: 14)

            Text(SystemResourceSampler.formatMBCompact(totalAIMB))
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.orange)
                .frame(width: 34, alignment: .trailing)
                .help(String(format: "AI 總記憶體 %@ / 系統 %.0f GB", SystemResourceSampler.formatMB(totalAIMB), sysGB))
        }
    }
}

/// Ultra-compact 3-Bar xPU Monitor (CPU / GPU / ANE only, half-width friendly, displaying `XX% @YYfps`).
struct CompactThreeBarXPUPanel: View {
    let model: NativePS5StudioModel
    @ObservedObject var sampler: SystemResourceSampler
    @State private var selectedWindow: SystemResourceSampler.WorkloadWindow = .s5
    @State private var hoveredDetail: String? = nil

    init(model: NativePS5StudioModel) {
        self.model = model
        self._sampler = ObservedObject(wrappedValue: model.resourceSampler)
    }

    private func blockColor(_ key: String, fallback: Color) -> Color {
        switch key {
        case "s0": return .cyan
        case "rec": return .pink
        case "web": return .teal
        case "video": return Color(red: 0.22, green: 0.64, blue: 0.98)
        case "jev": return .blue
        case "vlm": return .green
        case "s2": return .purple
        case "depth": return Color(red: 0.68, green: 0.38, blue: 0.96)
        case "yolo": return .indigo
        case "ocr": return Color(red: 0.96, green: 0.32, blue: 0.48)
        case "mem": return .orange
        case "other": return Color(red: 0.42, green: 0.52, blue: 0.68)
        default: return fallback
        }
    }

    private func laneFPS(for lane: String, summary: SystemResourceSampler.LaneStackedSummary) -> Double {
        if lane == "ANE" {
            let segMax = summary.segments.map(\.callsPer60f).max() ?? 0.0
            if segMax >= 0.5 { return segMax }
            let v3Hz = model.computeProfiler.blockStat("v3_wm").hz
            if v3Hz >= 0.5 { return v3Hz }
            return sampler.snapshot.aneHz
        } else if lane == "GPU" {
            if let h264 = summary.segments.first(where: { $0.task.lowercased().contains("h.264") }) {
                return h264.callsPer60f
            }
            let segMax = summary.segments.map(\.callsPer60f).max() ?? 0.0
            if segMax >= 0.5 { return segMax }
            return model.isConnected ? Double(model.streamFPS) : 0.0
        } else {
            let realSegMax = summary.segments
                .filter { $0.task != "UI/串流" && $0.task != "Chiaki 收包/音訊" && $0.task != "Chiaki 收包/音訊 + UI" && $0.task != "Web推流" && $0.task != "錄影寫檔" }
                .map(\.callsPer60f)
                .max() ?? 0.0
            if realSegMax >= 0.5 { return realSegMax }
            return model.isConnected ? Double(model.streamFPS) : 0.0
        }
    }

    private func formatFPS(_ fps: Double) -> String {
        if fps >= 10.0 { return String(format: "@%.0ffps", fps) }
        if fps >= 0.1 { return String(format: "@%.1ffps", fps) }
        return "@0fps"
    }

    private func compactBarRow(summary: SystemResourceSampler.LaneStackedSummary, defaultTint: Color) -> some View {
        let total = summary.totalPct
        let scaleMax = max(100.0, total)
        let pctTint: Color = total >= 95 ? .red : (total >= 75 ? .orange : defaultTint)
        let fps = laneFPS(for: summary.lane, summary: summary)

        return HStack(spacing: 5) {
            HStack(spacing: 3) {
                Circle()
                    .fill(total > 0.1 ? defaultTint : Color.gray.opacity(0.35))
                    .frame(width: 5, height: 5)
                Text(summary.lane)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.90))
            }
            .frame(width: 32, alignment: .leading)

            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let h = geo.size.height
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Color.white.opacity(0.06))
                    ForEach([0.25, 0.5, 0.75], id: \.self) { frac in
                        Rectangle()
                            .fill(Color.white.opacity(0.08))
                            .frame(width: 0.5, height: h)
                            .offset(x: w * frac)
                    }
                    HStack(spacing: 1) {
                        ForEach(summary.segments) { seg in
                            let segW = max(3, w * (seg.pctOfBudget / scaleMax))
                            let col = blockColor(seg.colorKey, fallback: defaultTint)
                            ZStack(alignment: .leading) {
                                Rectangle().fill(col.opacity(0.86))
                                if segW >= 38 {
                                    Text(String(format: "%@ %.0f%%", seg.task, seg.pctOfBudget))
                                        .font(.system(size: 7.2, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                        .lineLimit(1)
                                        .padding(.horizontal, 2)
                                }
                            }
                            .frame(width: segW, height: h - 1)
                            .contentShape(Rectangle())
                            .onHover { hovering in
                                if hovering { hoveredDetail = seg.detailText }
                                else if hoveredDetail == seg.detailText { hoveredDetail = nil }
                            }
                            .help(seg.detailText)
                        }
                        Spacer(minLength: 0)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 3))
                }
            }
            .frame(height: 13)

            HStack(spacing: 3) {
                Text(total > 0.1 ? String(format: "%.0f%%", total) : "0%")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(pctTint)
                Text(formatFPS(fps))
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.76))
            }
            .frame(width: 82, alignment: .trailing)
        }
    }

    var body: some View {
        let s = sampler.snapshot
        let wKey = selectedWindow.rawValue
        let cpuSum = s.cpuByWindow[wKey] ?? .init(lane: "CPU", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])
        let gpuSum = s.gpuByWindow[wKey] ?? .init(lane: "GPU", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])
        let aneSum = s.aneByWindow[wKey] ?? .init(lane: "ANE", windowKey: wKey, totalPct: 0, totalMsPer60f: 0, segments: [])

        VStack(alignment: .leading, spacing: 3.5) {
            HStack(spacing: 4) {
                Text("⚡ xPU")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.mint)
                HStack(spacing: 2) {
                    ForEach([SystemResourceSampler.WorkloadWindow.s1, .s5, .s10], id: \.self) { w in
                        Button {
                            selectedWindow = w
                        } label: {
                            Text(w.rawValue)
                                .font(.system(size: 8, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1)
                                .background(selectedWindow == w ? Color.cyan.opacity(0.28) : Color.white.opacity(0.06))
                                .foregroundColor(selectedWindow == w ? .cyan : .secondary)
                                .cornerRadius(3)
                        }
                        .buttonStyle(.plain)
                    }
                }
                if let hoveredDetail {
                    Text(hoveredDetail)
                        .font(.system(size: 8, weight: .semibold, design: .monospaced))
                        .foregroundColor(.yellow)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                Spacer(minLength: 2)
            }
            .frame(height: 15)

            compactBarRow(summary: cpuSum, defaultTint: .cyan)
            compactBarRow(summary: gpuSum, defaultTint: .mint)
            compactBarRow(summary: aneSum, defaultTint: .purple)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(Color(red: 0.042, green: 0.056, blue: 0.088))
        .cornerRadius(7)
        .overlay(
            RoundedRectangle(cornerRadius: 7)
                .stroke(Color.mint.opacity(0.22), lineWidth: 0.8)
        )
        .onAppear { model.setMiniTraceExpanded(true) }
    }
}

/// Always-visible compact ⚡ xPU Live Strip pinned in the main V3 cockpit header:
/// Displays CPU %, AI Metal GPU % (0% in pure ANE/CPU pipeline), ANE ms + FPS, Stream FPS, and Memory footprint.
struct V3LiveXPUStripView: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    @ObservedObject var sampler: SystemResourceSampler

    init(model: NativePS5StudioModel, out: V3PipelineOutput) {
        self.model = model
        self.out = out
        self._sampler = ObservedObject(wrappedValue: model.resourceSampler)
    }

    private func metricPill(
        label: String,
        value: String,
        tint: Color,
        fillFrac: Double? = nil,
        helpText: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 3) {
                Text(label)
                    .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                    .foregroundColor(.secondary)
                Spacer(minLength: 1)
                Text(value)
                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
                    .lineLimit(1)
            }
            if let frac = fillFrac {
                GeometryReader { geo in
                    let clamped = max(0.0, min(1.0, frac))
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(Color.white.opacity(0.08))
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(tint.opacity(0.88))
                            .frame(width: clamped > 0.005 ? max(2, geo.size.width * CGFloat(clamped)) : 0)
                    }
                }
                .frame(height: 3)
            }
        }
        .padding(.horizontal, 5.5)
        .padding(.vertical, 3.5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(5)
        .overlay(
            RoundedRectangle(cornerRadius: 5)
                .stroke(tint.opacity(0.26), lineWidth: 0.7)
        )
        .help(helpText)
    }

    var body: some View {
        let s = sampler.snapshot
        let cpuSum = s.cpuByWindow["5s"] ?? s.cpuByWindow["1s"]
        let cpuPct: Double = {
            if let c = cpuSum, c.totalPct > 0.1 { return c.totalPct }
            let cores = max(1.0, Double(ProcessInfo.processInfo.processorCount))
            return min(100.0, s.appCPUPct / max(1.0, min(4.0, cores * 0.25)))
        }()

        // AI Metal GPU share (excludes dedicated VideoToolbox H.264 media decoder engine)
        let gpuSum = s.gpuByWindow["5s"] ?? s.gpuByWindow["1s"]
        let aiGpuPct: Double = (gpuSum?.segments ?? [])
            .filter { !$0.task.lowercased().contains("h.264") }
            .reduce(0.0) { $0 + $1.pctOfBudget }

        let aneMsRaw = out.totalAneMs > 0.01 ? out.totalAneMs : (out.s1.visionMs + out.s0.wmMs)
        let wmHz = model.computeProfiler.blockStat("v3_wm").hz
        let aneFPS: Double = {
            if wmHz > 0.1 { return wmHz }
            if model.worldModelV3.liveInferenceFPS > 0.1 { return model.worldModelV3.liveInferenceFPS }
            if aneMsRaw > 0.1 { return min(60.0, 1000.0 / aneMsRaw) }
            return 0.0
        }()
        let aneSum = s.aneByWindow["5s"] ?? s.aneByWindow["1s"]
        let aneBudgetFrac = (aneSum?.totalPct ?? (aneMsRaw * aneFPS / 10.0)) / 100.0

        let memMB = s.aiStackTotalMB > 1.0 ? s.aiStackTotalMB : s.appFootprintMB
        let sysTotalMB = max(1024.0, s.memTotalGB * 1024.0)

        HStack(spacing: 4) {
            HStack(spacing: 3) {
                Image(systemName: "bolt.fill")
                    .font(.system(size: 8.5, weight: .black))
                    .foregroundColor(.mint)
                Text("xPU")
                    .font(.system(size: 9.0, weight: .black, design: .monospaced))
                    .foregroundColor(.mint)
            }
            .padding(.horizontal, 5)
            .padding(.vertical, 4)
            .background(Color.mint.opacity(0.16))
            .cornerRadius(5)
            .help("xPU 即時硬體佔用條（預設常駐開啟）")

            metricPill(
                label: "CPU",
                value: String(format: "%.0f%%", cpuPct),
                tint: cpuPct >= 80 ? .orange : .cyan,
                fillFrac: cpuPct / 100.0,
                helpText: String(format: "60f 單核預算 CPU 佔用 %.1f%%（進程總 CPU %.1f%%）", cpuPct, s.appCPUPct)
            )

            metricPill(
                label: "GPU",
                value: aiGpuPct < 0.5 ? "0%" : String(format: "%.0f%%", aiGpuPct),
                tint: aiGpuPct < 0.5 ? .green : .yellow,
                fillFrac: aiGpuPct / 100.0,
                helpText: String(
                    format: "AI Metal GPU 佔用 %.1f%%（V3 純 ANE+CPU 0%% GPU；VideoToolbox 硬體解碼 %.1fms/幀）",
                    aiGpuPct,
                    s.h264DecodeMs
                )
            )

            metricPill(
                label: "ANE",
                value: aneMsRaw > 0.05
                    ? String(format: "%.1fms·%.0ff", aneMsRaw, aneFPS)
                    : "待命",
                tint: .purple,
                fillFrac: aneBudgetFrac,
                helpText: String(
                    format: "CoreML ANE 推論延遲 %.2fms (Vision %.1fms + WM %.1fms) @ %.1f FPS",
                    aneMsRaw, out.s1.visionMs, out.s0.wmMs, aneFPS
                )
            )

            metricPill(
                label: "FPS",
                value: model.isConnected ? "\(model.streamFPS)" : "--",
                tint: model.streamFPS >= 50 ? .mint : (model.streamFPS >= 25 ? .yellow : .secondary),
                fillFrac: Double(min(60, max(0, model.streamFPS))) / 60.0,
                helpText: "PS5 libchiaki 串流收包 FPS: \(model.streamFPS) / 畫面渲染 FPS: \(model.renderFPS)"
            )

            metricPill(
                label: "RAM",
                value: memMB > 1 ? SystemResourceSampler.formatMBCompact(memMB) : "--",
                tint: .orange,
                fillFrac: min(1.0, memMB / max(4096.0, sysTotalMB * 0.25)),
                helpText: String(
                    format: "AI 總記憶體 %@（App 本體 %@ / 系統 %.0f GB）",
                    SystemResourceSampler.formatMB(memMB),
                    SystemResourceSampler.formatMB(s.appFootprintMB),
                    s.memTotalGB
                )
            )
        }
        .onAppear {
            model.setMiniTraceExpanded(true)
        }
    }
}
