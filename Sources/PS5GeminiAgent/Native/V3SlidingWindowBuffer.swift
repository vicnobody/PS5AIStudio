// V3SlidingWindowBuffer.swift — Thread-safe 30-second sliding-window ring buffer (0% Metal GPU)
// Captures rolling telemetry samples and JPEG frame snapshots in bounded memory,
// exposing live snapshots (`GET /api/v3/debug/window`) and on-demand disk dumps (`POST /api/v3/debug/window/dump`).

import Foundation

public final class V3SlidingWindowBuffer: @unchecked Sendable {
    private struct TelemetryEntry {
        let timestamp: TimeInterval
        let payload: [String: Any]
    }

    private struct FrameEntry {
        let timestamp: TimeInterval
        let tag: String
        let data: Data
    }

    public let windowSeconds: TimeInterval
    public let maxTelemetrySamples: Int
    public let maxFrameSnapshots: Int

    private let lock = NSLock()
    private var telemetrySamples: [TelemetryEntry] = []
    private var frameSnapshots: [FrameEntry] = []

    public init(
        windowSeconds: TimeInterval = 30.0,
        maxTelemetrySamples: Int = 600,
        maxFrameSnapshots: Int = 90
    ) {
        self.windowSeconds = max(1.0, windowSeconds.isFinite ? windowSeconds : 30.0)
        self.maxTelemetrySamples = max(1, maxTelemetrySamples)
        self.maxFrameSnapshots = max(1, maxFrameSnapshots)
    }

    /// Record a single telemetry sample into the bounded sliding window.
    public func recordTelemetry(
        _ sample: [String: Any],
        timestamp: TimeInterval = Date().timeIntervalSince1970
    ) {
        let safeTs = timestamp.isFinite ? timestamp : Date().timeIntervalSince1970
        var sanitized = Self.sanitizeDictionary(sample)
        sanitized["ts"] = safeTs

        lock.lock()
        telemetrySamples.append(TelemetryEntry(timestamp: safeTs, payload: sanitized))
        evictLocked(referenceTs: latestTimestampLocked(fallback: safeTs))
        lock.unlock()
    }

    /// Record an already-encoded JPEG frame snapshot into the bounded sliding window (0% Metal GPU).
    public func recordJPEGFrame(
        _ jpegData: Data,
        timestamp: TimeInterval = Date().timeIntervalSince1970,
        tag: String = ""
    ) {
        guard !jpegData.isEmpty else { return }
        let safeTs = timestamp.isFinite ? timestamp : Date().timeIntervalSince1970

        lock.lock()
        frameSnapshots.append(FrameEntry(timestamp: safeTs, tag: tag, data: jpegData))
        evictLocked(referenceTs: latestTimestampLocked(fallback: safeTs))
        lock.unlock()
    }

    /// Returns a JSON-safe snapshot of the last `lastSeconds` inside the sliding window along with summary stats.
    public func snapshotDictionary(lastSeconds: TimeInterval = 30.0) -> [String: Any] {
        let effectiveSec = clampedWindow(lastSeconds)
        let (samples, frames) = filteredEntries(lastSeconds: effectiveSec)
        let (startTs, endTs) = timestampBounds(samples: samples, frames: frames)
        let summary = Self.buildSummary(samples: samples, frames: frames)

        return [
            "ok": true,
            "windowSec": Self.round3(effectiveSec),
            "maxWindowSec": Self.round3(windowSeconds),
            "sampleCount": samples.count,
            "frameCount": frames.count,
            "startTs": startTs,
            "endTs": endTs,
            "spanSec": Self.round3(max(0.0, endTs - startTs)),
            "samples": samples.map { $0.payload },
            "summary": summary
        ]
    }

    /// Writes the last `lastSeconds` to `<outputRoot>/YYYYMMDD_HHMMSS_window<N>s/` with:
    /// - `telemetry_window.jsonl`
    /// - `summary.json`
    /// - `frames/frame_XXXX.jpg`
    /// Runs completely on CPU / Foundation I/O (0% Metal GPU) without holding the buffer lock during disk writes.
    public func dumpToDisk(
        lastSeconds: TimeInterval = 30.0,
        outputRoot: URL,
        reason: String = ""
    ) -> [String: Any] {
        let effectiveSec = clampedWindow(lastSeconds)
        let (samples, frames) = filteredEntries(lastSeconds: effectiveSec)
        let (startTs, endTs) = timestampBounds(samples: samples, frames: frames)
        let spanSec = Self.round3(max(0.0, endTs - startTs))
        let summary = Self.buildSummary(samples: samples, frames: frames)

        let fm = FileManager.default
        let secInt = max(1, Int(effectiveSec.rounded()))
        let baseName = "\(Self.timestampFolderPrefix(Date()))_window\(secInt)s"
        var folderURL = outputRoot.appendingPathComponent(baseName, isDirectory: true)
        if fm.fileExists(atPath: folderURL.path) {
            let ms = Int((Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 1.0)) * 1000.0)
            folderURL = outputRoot.appendingPathComponent("\(baseName)_\(String(format: "%03d", max(0, ms)))", isDirectory: true)
        }
        let framesDirURL = folderURL.appendingPathComponent("frames", isDirectory: true)
        let telemetryURL = folderURL.appendingPathComponent("telemetry_window.jsonl")
        let summaryURL = folderURL.appendingPathComponent("summary.json")

        do {
            try fm.createDirectory(at: framesDirURL, withIntermediateDirectories: true)

            // 1. Write telemetry_window.jsonl
            var jsonlData = Data()
            for entry in samples {
                if let lineData = try? JSONSerialization.data(withJSONObject: entry.payload, options: [.sortedKeys]) {
                    jsonlData.append(lineData)
                    jsonlData.append(0x0A) // '\n'
                }
            }
            try jsonlData.write(to: telemetryURL, options: .atomic)

            // 2. Write frames/frame_XXXX.jpg
            var frameManifest: [[String: Any]] = []
            frameManifest.reserveCapacity(frames.count)
            for (idx, frame) in frames.enumerated() {
                let filename = String(format: "frame_%04d.jpg", idx)
                let frameURL = framesDirURL.appendingPathComponent(filename)
                try frame.data.write(to: frameURL, options: .atomic)
                frameManifest.append([
                    "index": idx,
                    "filename": filename,
                    "relativePath": "frames/\(filename)",
                    "ts": frame.timestamp,
                    "tag": frame.tag,
                    "bytes": frame.data.count
                ])
            }

            // 3. Write summary.json
            let summaryDoc: [String: Any] = [
                "ok": true,
                "createdAt": Date().timeIntervalSince1970,
                "windowSec": Self.round3(effectiveSec),
                "maxWindowSec": Self.round3(windowSeconds),
                "sampleCount": samples.count,
                "frameCount": frames.count,
                "startTs": startTs,
                "endTs": endTs,
                "spanSec": spanSec,
                "reason": reason,
                "folderName": folderURL.lastPathComponent,
                "folderPath": folderURL.path,
                "telemetryPath": telemetryURL.path,
                "summaryPath": summaryURL.path,
                "framesDir": framesDirURL.path,
                "frames": frameManifest,
                "summary": summary
            ]
            let summaryBytes = try JSONSerialization.data(
                withJSONObject: summaryDoc,
                options: [.prettyPrinted, .sortedKeys]
            )
            try summaryBytes.write(to: summaryURL, options: .atomic)

            return [
                "ok": true,
                "folderName": folderURL.lastPathComponent,
                "folderPath": folderURL.path,
                "telemetryPath": telemetryURL.path,
                "summaryPath": summaryURL.path,
                "framesDir": framesDirURL.path,
                "windowSec": Self.round3(effectiveSec),
                "sampleCount": samples.count,
                "frameCount": frames.count,
                "startTs": startTs,
                "endTs": endTs,
                "spanSec": spanSec,
                "reason": reason,
                "summary": summary
            ]
        } catch {
            return [
                "ok": false,
                "error": error.localizedDescription,
                "outputRoot": outputRoot.path,
                "windowSec": Self.round3(effectiveSec),
                "sampleCount": samples.count,
                "frameCount": frames.count,
                "reason": reason
            ]
        }
    }

    // MARK: - Internal Eviction & Filtering

    private func clampedWindow(_ lastSeconds: TimeInterval) -> TimeInterval {
        let safe = lastSeconds.isFinite ? lastSeconds : windowSeconds
        return max(0.1, min(safe, windowSeconds))
    }

    private func latestTimestampLocked(fallback: TimeInterval) -> TimeInterval {
        var latest = fallback
        if let t = telemetrySamples.last?.timestamp, t > latest { latest = t }
        if let f = frameSnapshots.last?.timestamp, f > latest { latest = f }
        return latest
    }

    private func evictLocked(referenceTs: TimeInterval) {
        let cutoff = referenceTs - windowSeconds - 1e-9

        if !telemetrySamples.isEmpty {
            telemetrySamples.removeAll { $0.timestamp < cutoff }
            if telemetrySamples.count > maxTelemetrySamples {
                telemetrySamples.removeFirst(telemetrySamples.count - maxTelemetrySamples)
            }
        }

        if !frameSnapshots.isEmpty {
            frameSnapshots.removeAll { $0.timestamp < cutoff }
            if frameSnapshots.count > maxFrameSnapshots {
                frameSnapshots.removeFirst(frameSnapshots.count - maxFrameSnapshots)
            }
        }
    }

    private func filteredEntries(lastSeconds: TimeInterval) -> ([TelemetryEntry], [FrameEntry]) {
        lock.lock()
        let samplesCopy = telemetrySamples
        let framesCopy = frameSnapshots
        lock.unlock()

        var latestTs: TimeInterval = -.infinity
        for s in samplesCopy where s.timestamp > latestTs { latestTs = s.timestamp }
        for f in framesCopy where f.timestamp > latestTs { latestTs = f.timestamp }
        guard latestTs.isFinite else { return ([], []) }

        let cutoff = latestTs - lastSeconds - 1e-9
        let filteredSamples = samplesCopy
            .filter { $0.timestamp >= cutoff }
            .sorted { $0.timestamp < $1.timestamp }
        let filteredFrames = framesCopy
            .filter { $0.timestamp >= cutoff }
            .sorted { $0.timestamp < $1.timestamp }
        return (filteredSamples, filteredFrames)
    }

    private func timestampBounds(samples: [TelemetryEntry], frames: [FrameEntry]) -> (TimeInterval, TimeInterval) {
        var minTs: TimeInterval = .infinity
        var maxTs: TimeInterval = -.infinity
        for s in samples {
            if s.timestamp < minTs { minTs = s.timestamp }
            if s.timestamp > maxTs { maxTs = s.timestamp }
        }
        for f in frames {
            if f.timestamp < minTs { minTs = f.timestamp }
            if f.timestamp > maxTs { maxTs = f.timestamp }
        }
        if !minTs.isFinite || !maxTs.isFinite {
            return (0.0, 0.0)
        }
        return (minTs, maxTs)
    }

    // MARK: - Summary Computation

    private static func buildSummary(samples: [TelemetryEntry], frames: [FrameEntry]) -> [String: Any] {
        var egoSpeeds: [Double] = []
        var risks: [Double] = []
        var motions: [Double] = []
        var frameDiffs: [Double] = []
        var s1Histogram: [String: Int] = [:]
        var fsmTagHistogram: [String: Int] = [:]
        var guardTriggers: [String: Int] = [:]

        egoSpeeds.reserveCapacity(samples.count)
        risks.reserveCapacity(samples.count)
        motions.reserveCapacity(samples.count)
        frameDiffs.reserveCapacity(samples.count)

        for entry in samples {
            let p = entry.payload
            if let v = extractNumber(p, keys: ["egoSpeed"]) {
                egoSpeeds.append(v)
            }
            if let v = extractNumber(p, keys: ["rawNeuralRiskProb", "riskProb", "risk"]) {
                risks.append(v)
            }
            if let v = extractNumber(p, keys: ["motionEma", "motion"]) {
                motions.append(v)
            }
            if let v = extractNumber(p, keys: ["rawFrameDiff"]) {
                frameDiffs.append(v)
            }

            if let s1 = extractString(p, keys: ["s1State", "s1"]), !s1.isEmpty {
                s1Histogram[s1, default: 0] += 1
            }

            let fsmObj = p["minimalFSM"] as? [String: Any]
            if let tag = extractString(p, keys: ["fsmLastTag", "lastTag", "tag"])
                ?? (fsmObj.flatMap { extractString($0, keys: ["lastTag", "tag"]) }),
               !tag.isEmpty {
                fsmTagHistogram[tag, default: 0] += 1
            }

            let flagsDict = (p["guardFlags"] as? [String: Any])
                ?? (fsmObj?["guardFlags"] as? [String: Any])
            if let flagsDict {
                for (k, rawVal) in flagsDict {
                    if isTruthyFlag(rawVal) {
                        guardTriggers[k, default: 0] += 1
                    }
                }
            }

            let emergencyStop = (p["emergencyStop"] as? Bool)
                ?? (fsmObj?["emergencyStop"] as? Bool)
                ?? false
            if emergencyStop {
                guardTriggers["emergencyStop", default: 0] += 1
                if let reason = extractString(p, keys: ["stopReason"])
                    ?? (fsmObj.flatMap { extractString($0, keys: ["stopReason"]) }),
                   !reason.isEmpty {
                    guardTriggers[reason, default: 0] += 1
                }
            }
        }

        let totalFrameBytes = frames.reduce(0) { $0 + $1.data.count }
        return [
            "egoSpeed": metricStats(egoSpeeds),
            "risk": metricStats(risks),
            "motion": metricStats(motions),
            "rawFrameDiff": metricStats(frameDiffs),
            "s1StateHistogram": s1Histogram,
            "fsmTagHistogram": fsmTagHistogram,
            "guardTriggers": guardTriggers,
            "totalFrameBytes": totalFrameBytes
        ]
    }

    private static func metricStats(_ values: [Double]) -> [String: Any] {
        guard !values.isEmpty else {
            return ["min": 0.0, "max": 0.0, "avg": 0.0, "count": 0]
        }
        var minV = Double.infinity
        var maxV = -Double.infinity
        var sum = 0.0
        for v in values {
            if v < minV { minV = v }
            if v > maxV { maxV = v }
            sum += v
        }
        let avg = sum / Double(values.count)
        return [
            "min": round4(minV),
            "max": round4(maxV),
            "avg": round4(avg),
            "count": values.count
        ]
    }

    private static func extractNumber(_ dict: [String: Any], keys: [String]) -> Double? {
        for key in keys {
            guard let raw = dict[key] else { continue }
            if raw is Bool { continue }
            if let d = raw as? Double, d.isFinite { return d }
            if let f = raw as? Float, f.isFinite { return Double(f) }
            if let i = raw as? Int { return Double(i) }
            if let n = raw as? NSNumber {
                // Avoid treating CFBoolean as numeric
                if CFGetTypeID(n) == CFBooleanGetTypeID() { continue }
                let d = n.doubleValue
                if d.isFinite { return d }
            }
        }
        return nil
    }

    private static func extractString(_ dict: [String: Any], keys: [String]) -> String? {
        for key in keys {
            if let s = dict[key] as? String {
                let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }

    private static func isTruthyFlag(_ value: Any) -> Bool {
        if let b = value as? Bool { return b }
        if let n = value as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue }
            return n.doubleValue.isFinite && n.doubleValue != 0.0
        }
        if let s = value as? String {
            let low = s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            return !low.isEmpty && low != "false" && low != "0" && low != "none"
        }
        return false
    }

    // MARK: - JSON Sanitization & Formatting

    private static func sanitizeDictionary(_ dict: [String: Any]) -> [String: Any] {
        var out: [String: Any] = [:]
        out.reserveCapacity(dict.count)
        for (k, v) in dict {
            out[k] = sanitizeValue(v)
        }
        return out
    }

    private static func sanitizeValue(_ value: Any) -> Any {
        if value is NSNull { return NSNull() }
        if let b = value as? Bool { return b }
        if let s = value as? String { return s }
        if let i = value as? Int { return i }
        if let d = value as? Double { return d.isFinite ? d : 0.0 }
        if let f = value as? Float { return f.isFinite ? Double(f) : 0.0 }
        if let n = value as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue }
            let d = n.doubleValue
            return d.isFinite ? n : 0.0
        }
        if let arr = value as? [Any] {
            return arr.map { sanitizeValue($0) }
        }
        if let dict = value as? [String: Any] {
            return sanitizeDictionary(dict)
        }
        return String(describing: value)
    }

    private static func round3(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 1000.0).rounded() / 1000.0
    }

    private static func round4(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return (v * 10000.0).rounded() / 10000.0
    }

    private static func timestampFolderPrefix(_ date: Date) -> String {
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        return fmt.string(from: date)
    }
}
