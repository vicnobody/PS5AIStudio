import Foundation

public struct ComputeSpan: Sendable {
    public let lane: String       // "GPU" | "ANE" | "CPU"
    public let task: String       // Short model name e.g. "Qwen2.5-VL", "d1-omni", "DepthV2", "YOLO11n", "SwiftS0"
    public let startTime: Double  // epoch seconds
    public let durationMs: Double
    public let skipped: Bool
}

/// Thread-safe 2-minute (120s) rolling XPU (GPU / ANE / CPU) utilization & contention profiler.
public final class ComputeTimelineProfiler: @unchecked Sendable {
    private let lock = NSLock()
    private var spans: [ComputeSpan] = []
    private let windowSeconds: Double = 120.0
    private var lastCpuTickSample: Double = 0
    private var totalSkippedCount: Int = 0

    public init() {}

    public func record(lane: String, task: String, durationMs: Double, endTime: Double = Date().timeIntervalSince1970, skipped: Bool = false) {
        let clampedMs = max(0.5, min(30_000.0, durationMs))
        let start = endTime - (clampedMs / 1000.0)
        let span = ComputeSpan(lane: lane, task: task, startTime: start, durationMs: clampedMs, skipped: skipped)
        lock.lock()
        spans.append(span)
        if skipped { totalSkippedCount += 1 }
        pruneLocked(now: endTime)
        lock.unlock()
    }

    public func sampleCPUTick(micros: Double, now: Double = Date().timeIntervalSince1970) {
        lock.lock()
        if now - lastCpuTickSample >= 0.5 {
            lastCpuTickSample = now
            let activeMs = max(2.0, min(480.0, (micros * 30.0) / 1000.0))
            spans.append(ComputeSpan(lane: "CPU", task: "SwiftS0", startTime: now - 0.5, durationMs: activeMs, skipped: false))
            pruneLocked(now: now)
        }
        lock.unlock()
    }

    private func pruneLocked(now: Double) {
        let cutoff = now - windowSeconds
        if spans.count > 2600 {
            spans.removeFirst(spans.count - 2200)
        }
        while let first = spans.first, (first.startTime + first.durationMs / 1000.0) < cutoff {
            spans.removeFirst()
        }
    }

    public func snapshotDictionary(now: Double = Date().timeIntervalSince1970) -> [String: Any] {
        lock.lock()
        pruneLocked(now: now)
        let copy = spans
        let skippedTotal = totalSkippedCount
        lock.unlock()

        let windowStart = now - windowSeconds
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
                let sEnd = s.startTime + s.durationMs / 1000.0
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

        let elapsedWindowMs = max(1000.0, min(windowSeconds, max(1.0, (copy.last?.startTime ?? now) - (copy.first?.startTime ?? (now - 1.0)) + 1.0)) * 1000.0)
        let gpuPct = min(100.0, round((laneBusyMs["GPU", default: 0] / elapsedWindowMs) * 1000) / 10)
        let anePct = min(100.0, round((laneBusyMs["ANE", default: 0] / elapsedWindowMs) * 1000) / 10)
        let cpuPct = min(100.0, round((laneBusyMs["CPU", default: 0] / elapsedWindowMs) * 1000) / 10)

        return [
            "windowSec": windowSeconds,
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
