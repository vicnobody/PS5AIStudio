import Foundation

public struct ComputeSpan: Sendable, Identifiable {
    public let id: UInt64
    public let lane: String       // "GPU" | "ANE" | "CPU"
    public let task: String       // Short model name e.g. "Qwen2.5-VL", "d1-omni", "DepthV2", "YOLO11n", "SwiftS0", "H.264 解碼"
    public let startTime: Double  // epoch seconds
    public let durationMs: Double
    public let skipped: Bool

    public var endTime: Double {
        startTime + durationMs / 1000.0
    }
}

public struct ComputeTelemetrySample: Sendable {
    public let timestamp: Double     // epoch seconds
    public let appCPUPct: Double
    public let gpuPct: Double?
    public let aneHz: Double
    public let appFootprintMB: Double
    public let mainLagMs: Double
    public let maxFrameGapMs: Double
    public let h264DecodeMs: Double
    public let streamFPS: Int
}

public struct ComputeHistorySummary: Sendable {
    public let spanCount: Int
    public let sampleCount: Int
    public let earliestEpoch: Double?
    public let latestEpoch: Double?
    public let isProfiling: Bool
    public let windowSeconds: Double
}

/// Thread-safe 10-minute (600s) rolling XPU (GPU / ANE / CPU) timeline & telemetry profiler,
/// plus per-block live Hz (5-second rolling window) and cumulative execution counters.
public final class ComputeTimelineProfiler: @unchecked Sendable {
    public static let canonicalBlockIDs: [String] = [
        "video", "swiftS0", "depth3d", "yolo", "hud", "audio",
        "jevFast", "s0Judge", "qte", "watchdog",
        "fsm", "hz",
        "br_human", "br_reflex", "br_driving", "br_onfoot", "br_combat", "br_wanted", "br_menu", "br_cutscene",
        "arbiter", "r2Gate",
        "out_lstick", "out_rstick", "out_triggers", "out_buttons",
        "localVLM", "system2", "cloudS3"
    ]

    private let lock = NSLock()
    private var spans: [ComputeSpan] = []
    private var telemetrySamples: [ComputeTelemetrySample] = []
    private var nextSpanID: UInt64 = 1
    private var profilingEnabled: Bool = true
    public let windowSeconds: Double = 600.0 // 10 minutes rolling trace history
    private let maxStoredSpans: Int = 90_000
    private let maxStoredSamples: Int = 3_000

    private var lastCpuTickSample: Double = 0
    private var lastVideoFrameRecord: Double = 0
    private var totalSkippedCount: Int = 0

    // Per-block live Hz & cumulative execution counter state
    private let blockWindowSeconds: Double = 5.0
    private let profilerStartTime: Double = Date().timeIntervalSince1970
    private var blockCounts: [String: Int] = [:]
    private var blockTimestamps: [String: [Double]] = [:]

    public init() {
        spans.reserveCapacity(4096)
        telemetrySamples.reserveCapacity(600)
    }

    public func setProfilingEnabled(_ enabled: Bool, clearHistory: Bool = false) {
        lock.lock()
        profilingEnabled = enabled
        if clearHistory {
            spans.removeAll(keepingCapacity: false)
            telemetrySamples.removeAll(keepingCapacity: false)
            totalSkippedCount = 0
        }
        lock.unlock()
    }

    public func isProfilingEnabled() -> Bool {
        lock.lock()
        let v = profilingEnabled
        lock.unlock()
        return v
    }

    public func clearHistory() {
        lock.lock()
        spans.removeAll(keepingCapacity: true)
        telemetrySamples.removeAll(keepingCapacity: true)
        totalSkippedCount = 0
        lock.unlock()
    }

    /// Records a single execution tick for a canonical pipeline block (thread-safe).
    public func tickBlock(_ id: String, now: Double = Date().timeIntervalSince1970) {
        lock.lock()
        blockCounts[id, default: 0] += 1
        var ts = blockTimestamps[id] ?? []
        ts.append(now)
        let cutoff = now - blockWindowSeconds
        if ts.count > 1200 {
            ts.removeFirst(ts.count - 1000)
        }
        var dropIdx = 0
        while dropIdx < ts.count && ts[dropIdx] < cutoff {
            dropIdx += 1
        }
        if dropIdx > 0 {
            ts.removeFirst(dropIdx)
        }
        blockTimestamps[id] = ts
        lock.unlock()
    }

    private func blockStatLocked(_ id: String, now: Double) -> (hz: Double, count: Int) {
        let count = blockCounts[id] ?? 0
        guard var ts = blockTimestamps[id], !ts.isEmpty else {
            return (0.0, count)
        }
        let cutoff = now - blockWindowSeconds
        var dropIdx = 0
        while dropIdx < ts.count && ts[dropIdx] < cutoff {
            dropIdx += 1
        }
        if dropIdx > 0 {
            ts.removeFirst(dropIdx)
            blockTimestamps[id] = ts
        }
        guard !ts.isEmpty else {
            return (0.0, count)
        }
        let effectiveWindow = max(1.0, min(blockWindowSeconds, now - profilerStartTime))
        let rawHz = Double(ts.count) / effectiveWindow
        let roundedHz = round(rawHz * 10.0) / 10.0
        return (roundedHz, count)
    }

    /// Returns live rolling-5s Hz (rounded to 1 decimal) and cumulative count for a single block ID.
    public func blockStat(_ id: String, now: Double = Date().timeIntervalSince1970) -> (hz: Double, count: Int) {
        lock.lock()
        let result = blockStatLocked(id, now: now)
        lock.unlock()
        return result
    }

    /// Returns `["hz": Double, "count": Int]` for every tracked and canonical block ID.
    public func blockStatsDictionary(now: Double = Date().timeIntervalSince1970) -> [String: [String: Any]] {
        lock.lock()
        var allIDs = Set(Self.canonicalBlockIDs)
        for key in blockCounts.keys {
            allIDs.insert(key)
        }
        var out: [String: [String: Any]] = [:]
        out.reserveCapacity(allIDs.count)
        for id in allIDs {
            let stat = blockStatLocked(id, now: now)
            out[id] = [
                "hz": stat.hz,
                "count": stat.count
            ]
        }
        lock.unlock()
        return out
    }

    public func record(lane: String, task: String, durationMs: Double, endTime: Double = Date().timeIntervalSince1970, skipped: Bool = false) {
        let clampedMs = max(0.3, min(30_000.0, durationMs))
        let start = endTime - (clampedMs / 1000.0)
        lock.lock()
        guard profilingEnabled else {
            lock.unlock()
            return
        }
        let span = ComputeSpan(id: nextSpanID, lane: lane, task: task, startTime: start, durationMs: clampedMs, skipped: skipped)
        nextSpanID &+= 1
        spans.append(span)
        if skipped { totalSkippedCount += 1 }
        pruneSpansLocked(now: endTime)
        lock.unlock()
    }

    /// Lightweight per-frame H.264 GPU decode span recorder (~60Hz max, O(1) amortized).
    public func recordVideoFrame(durationMs: Double, endTime: Double = Date().timeIntervalSince1970) {
        lock.lock()
        guard profilingEnabled else {
            lock.unlock()
            return
        }
        // Guard against duplicate bursts within <10ms
        guard endTime - lastVideoFrameRecord >= 0.010 else {
            lock.unlock()
            return
        }
        lastVideoFrameRecord = endTime
        let clampedMs = max(0.3, min(40.0, durationMs))
        let span = ComputeSpan(
            id: nextSpanID,
            lane: "GPU",
            task: "H.264 解碼",
            startTime: endTime - (clampedMs / 1000.0),
            durationMs: clampedMs,
            skipped: false
        )
        nextSpanID &+= 1
        spans.append(span)
        pruneSpansLocked(now: endTime)
        lock.unlock()
    }

    public func sampleCPUTick(micros: Double, now: Double = Date().timeIntervalSince1970) {
        lock.lock()
        guard profilingEnabled else {
            lock.unlock()
            return
        }
        if now - lastCpuTickSample >= 0.25 {
            lastCpuTickSample = now
            // Estimate active Swift S0 CPU work within the 250ms slice (~15 ticks @ 60Hz)
            let activeMs = max(0.8, min(220.0, (micros * 15.0) / 1000.0))
            let span = ComputeSpan(
                id: nextSpanID,
                lane: "CPU",
                task: "SwiftS0",
                startTime: now - (activeMs / 1000.0),
                durationMs: activeMs,
                skipped: false
            )
            nextSpanID &+= 1
            spans.append(span)
            pruneSpansLocked(now: now)
        }
        lock.unlock()
    }

    public func recordTelemetrySample(_ sample: ComputeTelemetrySample) {
        lock.lock()
        guard profilingEnabled else {
            lock.unlock()
            return
        }
        telemetrySamples.append(sample)
        let cutoff = sample.timestamp - windowSeconds
        if telemetrySamples.count > maxStoredSamples {
            telemetrySamples.removeFirst(telemetrySamples.count - maxStoredSamples)
        }
        if let first = telemetrySamples.first, first.timestamp < cutoff {
            var dropIdx = 0
            while dropIdx < telemetrySamples.count && telemetrySamples[dropIdx].timestamp < cutoff {
                dropIdx += 1
            }
            if dropIdx >= 32 {
                telemetrySamples.removeFirst(dropIdx)
            }
        }
        lock.unlock()
    }

    private func pruneSpansLocked(now: Double) {
        if spans.count > maxStoredSpans {
            spans.removeFirst(spans.count - (maxStoredSpans - 4096))
        }
        let cutoff = now - windowSeconds
        guard let first = spans.first, first.endTime < cutoff else { return }
        // Amortized O(1): only shift prefix when >= 512 expired spans accumulate
        if spans.count >= 512 && spans[511].endTime < cutoff {
            var lo = 512
            var hi = spans.count
            while lo < hi {
                let mid = (lo + hi) >> 1
                if spans[mid].endTime < cutoff {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            spans.removeFirst(lo)
        }
    }

    /// Fast O(log N + K) range query for spans overlapping `[fromEpoch, toEpoch]`.
    public func spans(from fromEpoch: Double, to toEpoch: Double, includeSkipped: Bool = true) -> [ComputeSpan] {
        lock.lock()
        defer { lock.unlock() }
        guard !spans.isEmpty, toEpoch >= fromEpoch else { return [] }
        // Spans are appended in endTime order (max duration <= 30s), so search from `fromEpoch - 30s`
        let searchFloor = fromEpoch - 30.0
        var lo = 0
        var hi = spans.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if spans[mid].endTime < searchFloor {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        var out: [ComputeSpan] = []
        out.reserveCapacity(min(2048, max(32, spans.count - lo)))
        for idx in lo..<spans.count {
            let sp = spans[idx]
            if sp.startTime > toEpoch && sp.endTime > toEpoch + 30.0 {
                break
            }
            if sp.endTime >= fromEpoch && sp.startTime <= toEpoch {
                if includeSkipped || !sp.skipped {
                    out.append(sp)
                }
            }
        }
        return out
    }

    public func recentSpans(lastSeconds: Double = 10.0, now: Double = Date().timeIntervalSince1970, includeSkipped: Bool = true) -> [ComputeSpan] {
        spans(from: now - lastSeconds, to: now, includeSkipped: includeSkipped)
    }

    public func telemetrySamples(from fromEpoch: Double, to toEpoch: Double) -> [ComputeTelemetrySample] {
        lock.lock()
        defer { lock.unlock() }
        guard !telemetrySamples.isEmpty else { return [] }
        var lo = 0
        var hi = telemetrySamples.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if telemetrySamples[mid].timestamp < fromEpoch - 1.0 {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        var out: [ComputeTelemetrySample] = []
        for idx in lo..<telemetrySamples.count {
            let s = telemetrySamples[idx]
            if s.timestamp > toEpoch + 1.0 { break }
            out.append(s)
        }
        return out
    }

    public func historySummary(now: Double = Date().timeIntervalSince1970) -> ComputeHistorySummary {
        lock.lock()
        let spanCount = spans.count
        let sampleCount = telemetrySamples.count
        let earliestSpan = spans.first?.startTime
        let earliestSample = telemetrySamples.first?.timestamp
        let latestSpan = spans.last?.endTime
        let latestSample = telemetrySamples.last?.timestamp
        let isProf = profilingEnabled
        lock.unlock()

        let earliest: Double? = {
            switch (earliestSpan, earliestSample) {
            case let (a?, b?): return min(a, b)
            case let (a?, nil): return a
            case let (nil, b?): return b
            case (nil, nil): return nil
            }
        }()
        let latest: Double? = {
            switch (latestSpan, latestSample) {
            case let (a?, b?): return max(a, b)
            case let (a?, nil): return a
            case let (nil, b?): return b
            case (nil, nil): return nil
            }
        }()
        return ComputeHistorySummary(
            spanCount: spanCount,
            sampleCount: sampleCount,
            earliestEpoch: earliest,
            latestEpoch: latest,
            isProfiling: isProf,
            windowSeconds: windowSeconds
        )
    }

    /// Web-friendly compact JSON snapshot (capped to last 60s and excluding per-frame H.264 spam so LAN Web stays fast).
    public func snapshotDictionary(now: Double = Date().timeIntervalSince1970) -> [String: Any] {
        let webWindowSec = 60.0
        let windowStart = now - webWindowSec
        let recent = spans(from: windowStart, to: now, includeSkipped: true).filter { $0.task != "H.264 解碼" }
        let copy = recent.count > 600 ? Array(recent.suffix(600)) : recent
        lock.lock()
        let skippedTotal = totalSkippedCount
        lock.unlock()

        var laneBusyMs: [String: Double] = ["GPU": 0, "ANE": 0, "CPU": 0]
        var laneLastEnd: [String: Double] = [:]
        var overlapCount = 0

        let items: [[String: Any]] = copy.map { s in
            var isOverlap = false
            if !s.skipped {
                laneBusyMs[s.lane, default: 0] += s.durationMs
                if let prevEnd = laneLastEnd[s.lane], s.startTime < prevEnd - 0.005 {
                    isOverlap = true
                    overlapCount += 1
                }
                let sEnd = s.endTime
                laneLastEnd[s.lane] = max(laneLastEnd[s.lane] ?? 0, sEnd)
            }
            return [
                "lane": s.lane,
                "task": s.task,
                "startEpoch": round(s.startTime * 1000) / 1000,
                "relStartSec": round((s.startTime - windowStart) * 100) / 100,
                "durMs": round(s.durationMs * 10) / 10,
                "skipped": s.skipped,
                "overlap": isOverlap
            ]
        }

        let elapsedWindowMs = max(1000.0, min(webWindowSec, max(1.0, (copy.last?.startTime ?? now) - (copy.first?.startTime ?? (now - 1.0)) + 1.0)) * 1000.0)
        let gpuPct = min(100.0, round((laneBusyMs["GPU", default: 0] / elapsedWindowMs) * 1000) / 10)
        let anePct = min(100.0, round((laneBusyMs["ANE", default: 0] / elapsedWindowMs) * 1000) / 10)
        let cpuPct = min(100.0, round((laneBusyMs["CPU", default: 0] / elapsedWindowMs) * 1000) / 10)

        return [
            "windowSec": webWindowSec,
            "windowStartEpoch": windowStart,
            "nowEpoch": now,
            "spanCount": items.count,
            "skippedCount": skippedTotal,
            "overlapCount": overlapCount,
            "utilizationPct": [
                "GPU": gpuPct,
                "ANE": anePct,
                "CPU": cpuPct
            ],
            "spans": items
        ]
    }
}
