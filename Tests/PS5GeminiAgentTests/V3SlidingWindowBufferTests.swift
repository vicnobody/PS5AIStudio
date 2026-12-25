#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import Foundation
@testable import PS5GeminiAgent

final class V3SlidingWindowBufferTests: XCTestCase {

    func testWindowEvictionDropsSamplesAndFramesOlderThan30Seconds() throws {
        let buffer = V3SlidingWindowBuffer(windowSeconds: 30.0, maxTelemetrySamples: 600, maxFrameSnapshots: 90)
        let baseTs: TimeInterval = 1_700_000_000.0

        // Record 41 samples from t=0..40s (1 Hz) and 41 frames from t=0..40s
        for sec in 0...40 {
            let ts = baseTs + Double(sec)
            buffer.recordTelemetry(
                [
                    "s1State": "in_vehicle",
                    "egoSpeed": Double(sec) * 0.02,
                    "rawNeuralRiskProb": 0.1,
                    "motionEma": 0.5,
                    "fsmLastTag": "cruise"
                ],
                timestamp: ts
            )
            let frameBytes = Data([0xFF, 0xD8, 0xFF, UInt8(sec & 0xFF), 0xFF, 0xD9])
            buffer.recordJPEGFrame(frameBytes, timestamp: ts, tag: "f\(sec)")
        }

        // Only t=10..40 (inclusive, 31 entries) should remain inside the 30s window
        let fullSnap = buffer.snapshotDictionary(lastSeconds: 30.0)
        XCTAssertEqual(fullSnap["ok"] as? Bool, true)
        XCTAssertEqual(fullSnap["sampleCount"] as? Int, 31)
        XCTAssertEqual(fullSnap["frameCount"] as? Int, 31)
        XCTAssertEqual((fullSnap["startTs"] as? Double) ?? 0.0, baseTs + 10.0, accuracy: 1e-6)
        XCTAssertEqual((fullSnap["endTs"] as? Double) ?? 0.0, baseTs + 40.0, accuracy: 1e-6)
        XCTAssertEqual((fullSnap["spanSec"] as? Double) ?? 0.0, 30.0, accuracy: 1e-3)

        // Sub-window query (last 10 seconds -> t=30..40, 11 entries)
        let subSnap = buffer.snapshotDictionary(lastSeconds: 10.0)
        XCTAssertEqual(subSnap["sampleCount"] as? Int, 11)
        XCTAssertEqual(subSnap["frameCount"] as? Int, 11)
        XCTAssertEqual((subSnap["startTs"] as? Double) ?? 0.0, baseTs + 30.0, accuracy: 1e-6)
        XCTAssertEqual((subSnap["endTs"] as? Double) ?? 0.0, baseTs + 40.0, accuracy: 1e-6)
    }

    func testBoundedCapsEnforceMaxTelemetryAndMaxFrameCounts() throws {
        let buffer = V3SlidingWindowBuffer(windowSeconds: 30.0, maxTelemetrySamples: 15, maxFrameSnapshots: 5)
        let baseTs: TimeInterval = 1_700_001_000.0

        // Insert 50 samples & 20 frames all within 5 seconds (well inside 30s window)
        for i in 0..<50 {
            let ts = baseTs + Double(i) * 0.1
            buffer.recordTelemetry(["seq": i, "egoSpeed": Double(i) * 0.01], timestamp: ts)
        }
        for i in 0..<20 {
            let ts = baseTs + Double(i) * 0.2
            buffer.recordJPEGFrame(Data([0xFF, 0xD8, UInt8(i), 0xFF, 0xD9]), timestamp: ts, tag: "frame_\(i)")
        }

        let snap = buffer.snapshotDictionary(lastSeconds: 30.0)
        XCTAssertEqual(snap["sampleCount"] as? Int, 15, "Telemetry count must be capped at maxTelemetrySamples=15")
        XCTAssertEqual(snap["frameCount"] as? Int, 5, "Frame count must be capped at maxFrameSnapshots=5")

        let samples = try XCTUnwrap(snap["samples"] as? [[String: Any]])
        XCTAssertEqual(samples.count, 15)
        XCTAssertEqual(samples.first?["seq"] as? Int, 35, "Oldest samples must be evicted first")
        XCTAssertEqual(samples.last?["seq"] as? Int, 49)
    }

    func testSummaryStatsHistogramsGuardTriggersAndNaNSanitization() throws {
        let buffer = V3SlidingWindowBuffer(windowSeconds: 30.0)
        let baseTs: TimeInterval = 1_700_002_000.0

        buffer.recordTelemetry([
            "s1State": "in_vehicle",
            "egoSpeed": 0.20,
            "rawNeuralRiskProb": 0.10,
            "motionEma": 1.00,
            "fsmLastTag": "opt_a_cruise",
            "guardFlags": ["k3NeedsHotwire": false]
        ], timestamp: baseTs + 1.0)

        buffer.recordTelemetry([
            "s1State": "in_vehicle",
            "egoSpeed": 0.60,
            "rawNeuralRiskProb": 0.50,
            "motionEma": 3.00,
            "fsmLastTag": "opt_a_cruise",
            "guardFlags": ["k3NeedsHotwire": true]
        ], timestamp: baseTs + 2.0)

        buffer.recordTelemetry([
            "s1State": "on_foot",
            "egoSpeed": 0.40,
            "rawNeuralRiskProb": 0.90,
            "motionEma": 2.00,
            "fsmLastTag": "lockpick_sweep",
            "guardFlags": ["k3NeedsHotwire": true, "k5Warn": 1],
            "emergencyStop": true,
            "stopReason": "K2_ZERO_MOTION_STOP",
            "badNaN": Double.nan,
            "badInf": Double.infinity
        ], timestamp: baseTs + 3.0)

        let snap = buffer.snapshotDictionary(lastSeconds: 30.0)
        // Ensure entire snapshot serializes strictly to JSON without throwing
        let encoded = try JSONSerialization.data(withJSONObject: snap, options: [])
        XCTAssertGreaterThan(encoded.count, 50)

        let summary = try XCTUnwrap(snap["summary"] as? [String: Any])
        let ego = try XCTUnwrap(summary["egoSpeed"] as? [String: Any])
        XCTAssertEqual((ego["min"] as? Double) ?? -1, 0.20, accuracy: 1e-4)
        XCTAssertEqual((ego["max"] as? Double) ?? -1, 0.60, accuracy: 1e-4)
        XCTAssertEqual((ego["avg"] as? Double) ?? -1, 0.40, accuracy: 1e-4)
        XCTAssertEqual(ego["count"] as? Int, 3)

        let risk = try XCTUnwrap(summary["risk"] as? [String: Any])
        XCTAssertEqual((risk["min"] as? Double) ?? -1, 0.10, accuracy: 1e-4)
        XCTAssertEqual((risk["max"] as? Double) ?? -1, 0.90, accuracy: 1e-4)
        XCTAssertEqual((risk["avg"] as? Double) ?? -1, 0.50, accuracy: 1e-4)

        let motion = try XCTUnwrap(summary["motion"] as? [String: Any])
        XCTAssertEqual((motion["min"] as? Double) ?? -1, 1.00, accuracy: 1e-4)
        XCTAssertEqual((motion["max"] as? Double) ?? -1, 3.00, accuracy: 1e-4)
        XCTAssertEqual((motion["avg"] as? Double) ?? -1, 2.00, accuracy: 1e-4)

        let tagHist = try XCTUnwrap(summary["fsmTagHistogram"] as? [String: Int])
        XCTAssertEqual(tagHist["opt_a_cruise"], 2)
        XCTAssertEqual(tagHist["lockpick_sweep"], 1)

        let guards = try XCTUnwrap(summary["guardTriggers"] as? [String: Int])
        XCTAssertEqual(guards["k3NeedsHotwire"], 2)
        XCTAssertEqual(guards["k5Warn"], 1)
        XCTAssertEqual(guards["emergencyStop"], 1)
        XCTAssertEqual(guards["K2_ZERO_MOTION_STOP"], 1)
    }

    func testDumpToDiskCreatesExpectedFolderJSONLSummaryAndFrames() throws {
        let buffer = V3SlidingWindowBuffer(windowSeconds: 30.0, maxTelemetrySamples: 600, maxFrameSnapshots: 90)
        let baseTs: TimeInterval = 1_700_003_000.0

        for i in 0..<4 {
            buffer.recordTelemetry([
                "s1State": "in_vehicle",
                "egoSpeed": 0.25 + Double(i) * 0.1,
                "rawNeuralRiskProb": 0.15 + Double(i) * 0.05,
                "motionEma": 1.2 + Double(i) * 0.2,
                "fsmLastTag": "steal_drive"
            ], timestamp: baseTs + Double(i))
        }
        let jpg0 = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xAA, 0xFF, 0xD9])
        let jpg1 = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xBB, 0xFF, 0xD9])
        buffer.recordJPEGFrame(jpg0, timestamp: baseTs + 1.0, tag: "t1")
        buffer.recordJPEGFrame(jpg1, timestamp: baseTs + 2.5, tag: "t2")

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("V3SlidingWindowBufferTests_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let result = buffer.dumpToDisk(lastSeconds: 30.0, outputRoot: tempRoot, reason: "unit_test_dump")
        XCTAssertEqual(result["ok"] as? Bool, true)
        XCTAssertEqual(result["sampleCount"] as? Int, 4)
        XCTAssertEqual(result["frameCount"] as? Int, 2)
        XCTAssertEqual(result["reason"] as? String, "unit_test_dump")

        let folderName = try XCTUnwrap(result["folderName"] as? String)
        XCTAssertTrue(folderName.contains("_window30s"), "Folder name should match YYYYMMDD_HHMMSS_window30s: \(folderName)")

        let telemetryPath = try XCTUnwrap(result["telemetryPath"] as? String)
        let summaryPath = try XCTUnwrap(result["summaryPath"] as? String)
        let framesDir = try XCTUnwrap(result["framesDir"] as? String)

        XCTAssertTrue(FileManager.default.fileExists(atPath: telemetryPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: summaryPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: framesDir))

        // Verify JSONL lines parse cleanly
        let jsonlText = try String(contentsOfFile: telemetryPath, encoding: .utf8)
        let lines = jsonlText.split(separator: "\n")
        XCTAssertEqual(lines.count, 4)
        for line in lines {
            let obj = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
            XCTAssertNotNil(obj)
            XCTAssertEqual(obj?["s1State"] as? String, "in_vehicle")
        }

        // Verify summary.json parses cleanly and has expected counts
        let summaryData = try Data(contentsOf: URL(fileURLWithPath: summaryPath))
        let summaryDoc = try XCTUnwrap(try JSONSerialization.jsonObject(with: summaryData) as? [String: Any])
        XCTAssertEqual(summaryDoc["sampleCount"] as? Int, 4)
        XCTAssertEqual(summaryDoc["frameCount"] as? Int, 2)
        XCTAssertEqual(summaryDoc["reason"] as? String, "unit_test_dump")

        // Verify frames/frame_0000.jpg and frames/frame_0001.jpg match exact bytes
        let f0Path = URL(fileURLWithPath: framesDir).appendingPathComponent("frame_0000.jpg")
        let f1Path = URL(fileURLWithPath: framesDir).appendingPathComponent("frame_0001.jpg")
        XCTAssertEqual(try Data(contentsOf: f0Path), jpg0)
        XCTAssertEqual(try Data(contentsOf: f1Path), jpg1)
    }

    func testConcurrentThreadSafetyUnderMultiThreadedAccess() throws {
        let buffer = V3SlidingWindowBuffer(windowSeconds: 30.0, maxTelemetrySamples: 100, maxFrameSnapshots: 30)
        let group = DispatchGroup()
        let baseTs: TimeInterval = 1_700_004_000.0

        for worker in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                for i in 0..<80 {
                    let ts = baseTs + Double(i) * 0.05 + Double(worker) * 0.001
                    buffer.recordTelemetry(["worker": worker, "egoSpeed": 0.5, "motionEma": 1.0], timestamp: ts)
                    if i % 4 == 0 {
                        buffer.recordJPEGFrame(Data([0xFF, 0xD8, UInt8(worker), UInt8(i & 0xFF), 0xFF, 0xD9]), timestamp: ts)
                    }
                    if i % 10 == 0 {
                        _ = buffer.snapshotDictionary(lastSeconds: 15.0)
                    }
                }
                group.leave()
            }
        }
        group.wait()

        let snap = buffer.snapshotDictionary(lastSeconds: 30.0)
        XCTAssertEqual(snap["ok"] as? Bool, true)
        XCTAssertLessThanOrEqual((snap["sampleCount"] as? Int) ?? 999, 100)
        XCTAssertLessThanOrEqual((snap["frameCount"] as? Int) ?? 999, 30)
        XCTAssertGreaterThan((snap["sampleCount"] as? Int) ?? 0, 0)
        XCTAssertGreaterThan((snap["frameCount"] as? Int) ?? 0, 0)
    }

    func testHelpDocsIncludeSlidingWindowAndFSMGraphEndpoints() throws {
        let indexMd = WebControllerHelpDocs.indexMarkdown(port: 8766)
        let fsmMd = WebControllerHelpDocs.fsmMarkdown(port: 8766)
        let statusMd = WebControllerHelpDocs.statusMarkdown(port: 8766)

        for ep in ["/api/v3/debug/window", "/api/v3/debug/window/dump", "/api/v3/fsm/graph"] {
            XCTAssertTrue(indexMd.contains(ep), "Missing \(ep) in /help markdown")
            XCTAssertTrue(statusMd.contains(ep), "Missing \(ep) in /help/status markdown")
        }
        XCTAssertTrue(fsmMd.contains("/api/v3/fsm/graph"), "Missing /api/v3/fsm/graph in /help/fsm markdown")

        let statusJSON = WebControllerHelpDocs.statusJSON(port: 8766)
        let statusData = try JSONSerialization.data(withJSONObject: statusJSON, options: [])
        let statusText = String(data: statusData, encoding: .utf8) ?? ""
        XCTAssertTrue(statusText.contains("\\/api\\/v3\\/debug\\/window") || statusText.contains("/api/v3/debug/window"))
        XCTAssertTrue(statusText.contains("\\/api\\/v3\\/debug\\/window\\/dump") || statusText.contains("/api/v3/debug/window/dump"))
        XCTAssertTrue(statusText.contains("\\/api\\/v3\\/fsm\\/graph") || statusText.contains("/api/v3/fsm/graph"))

        let fsmJSON = WebControllerHelpDocs.fsmJSON(port: 8766)
        let fsmData = try JSONSerialization.data(withJSONObject: fsmJSON, options: [])
        let fsmText = String(data: fsmData, encoding: .utf8) ?? ""
        XCTAssertTrue(fsmText.contains("\\/api\\/v3\\/fsm\\/graph") || fsmText.contains("/api/v3/fsm/graph"))
    }
}

#if !canImport(XCTest)
@Suite("V3SlidingWindowBufferTests")
struct V3SlidingWindowBufferSwiftTestingSuite {
    @Test func windowEvictionDropsSamplesAndFramesOlderThan30Seconds() throws {
        try V3SlidingWindowBufferTests().testWindowEvictionDropsSamplesAndFramesOlderThan30Seconds()
    }
    @Test func boundedCapsEnforceMaxTelemetryAndMaxFrameCounts() throws {
        try V3SlidingWindowBufferTests().testBoundedCapsEnforceMaxTelemetryAndMaxFrameCounts()
    }
    @Test func summaryStatsHistogramsGuardTriggersAndNaNSanitization() throws {
        try V3SlidingWindowBufferTests().testSummaryStatsHistogramsGuardTriggersAndNaNSanitization()
    }
    @Test func dumpToDiskCreatesExpectedFolderJSONLSummaryAndFrames() throws {
        try V3SlidingWindowBufferTests().testDumpToDiskCreatesExpectedFolderJSONLSummaryAndFrames()
    }
    @Test func concurrentThreadSafetyUnderMultiThreadedAccess() throws {
        try V3SlidingWindowBufferTests().testConcurrentThreadSafetyUnderMultiThreadedAccess()
    }
    @Test func helpDocsIncludeSlidingWindowAndFSMGraphEndpoints() throws {
        try V3SlidingWindowBufferTests().testHelpDocsIncludeSlidingWindowAndFSMGraphEndpoints()
    }
}

@_cdecl("ps5_run_sliding_window_tests")
public func ps5_run_sliding_window_tests() -> Int32 {
    let suite = V3SlidingWindowBufferTests()
    let cases: [(String, () throws -> Void)] = [
        ("V3SlidingWindowBufferTests.testWindowEvictionDropsSamplesAndFramesOlderThan30Seconds", { try suite.testWindowEvictionDropsSamplesAndFramesOlderThan30Seconds() }),
        ("V3SlidingWindowBufferTests.testBoundedCapsEnforceMaxTelemetryAndMaxFrameCounts", { try suite.testBoundedCapsEnforceMaxTelemetryAndMaxFrameCounts() }),
        ("V3SlidingWindowBufferTests.testSummaryStatsHistogramsGuardTriggersAndNaNSanitization", { try suite.testSummaryStatsHistogramsGuardTriggersAndNaNSanitization() }),
        ("V3SlidingWindowBufferTests.testDumpToDiskCreatesExpectedFolderJSONLSummaryAndFrames", { try suite.testDumpToDiskCreatesExpectedFolderJSONLSummaryAndFrames() }),
        ("V3SlidingWindowBufferTests.testConcurrentThreadSafetyUnderMultiThreadedAccess", { try suite.testConcurrentThreadSafetyUnderMultiThreadedAccess() }),
        ("V3SlidingWindowBufferTests.testHelpDocsIncludeSlidingWindowAndFSMGraphEndpoints", { try suite.testHelpDocsIncludeSlidingWindowAndFSMGraphEndpoints() }),
    ]
    var passed = 0
    var failed = 0
    for (name, fn) in cases {
        let t0 = Date().timeIntervalSinceReferenceDate
        do {
            try fn()
            let ms = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000).rounded())
            print("✅ PASS [\(ms)ms] \(name)")
            passed += 1
        } catch {
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    print("=== V3SlidingWindowBufferTests SUMMARY: \(passed) passed, \(failed) failed (total \(cases.count)) ===")
    fflush(stdout)
    return failed == 0 ? 0 : 1
}
#endif
