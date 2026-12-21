import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// Lightweight semantic fingerprint snapshot computed via macOS Vision's built-in
/// `VNGenerateImageFeaturePrintRequest` (ANE, ~1.5–4 ms, zero extra model download).
public struct SceneFingerprintSnapshot: Sendable, Codable, Equatable {
    public var available: Bool
    public var distanceFromPrev: Float
    public var minRecentDistance: Float
    public var isStuckLoop: Bool
    public var shouldSkipCloudOrVLM: Bool
    public var latencyMs: Int
    public var reasonZh: String

    public init(
        available: Bool = false,
        distanceFromPrev: Float = 1.0,
        minRecentDistance: Float = 1.0,
        isStuckLoop: Bool = false,
        shouldSkipCloudOrVLM: Bool = false,
        latencyMs: Int = 0,
        reasonZh: String = "待命"
    ) {
        self.available = available
        self.distanceFromPrev = distanceFromPrev
        self.minRecentDistance = minRecentDistance
        self.isStuckLoop = isStuckLoop
        self.shouldSkipCloudOrVLM = shouldSkipCloudOrVLM
        self.latencyMs = latencyMs
        self.reasonZh = reasonZh
    }

    public static let empty = SceneFingerprintSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "available": available,
            "distanceFromPrev": Double(round(distanceFromPrev * 1000) / 1000),
            "minRecentDistance": Double(round(minRecentDistance * 1000) / 1000),
            "isStuckLoop": isStuckLoop,
            "shouldSkipCloudOrVLM": shouldSkipCloudOrVLM,
            "latencyMs": latencyMs,
            "reasonZh": reasonZh
        ]
    }
}

/// Uses Apple's built-in ANE `VNGenerateImageFeaturePrintRequest` to:
/// 1) Deduplicate visually unchanged frames before sending them to Cloud (`gemini-decision-2`/`flash`) or local VLM.
/// 2) Detect stuck/oscillating visual loops more reliably than raw pixel diffs.
public final class SceneFingerprintAnalyzer: @unchecked Sendable {
    private let lock = NSLock()
    private var previousPrint: VNFeaturePrintObservation?
    private var recentPrints: [VNFeaturePrintObservation] = []
    private var consecutiveUnchangedTicks: Int = 0
    private var lastSampleTime: TimeInterval = 0

    /// Minimum interval between feature-print evaluations (default 1 Hz to avoid contending with Depth/YOLO on ANE).
    public var minIntervalSeconds: TimeInterval = 1.0
    /// Feature distance below this threshold is considered visually identical (lighting/compression noise tolerant).
    public var dedupDistanceThreshold: Float = 0.14
    /// Feature distance below this against an older frame (>=2 steps back) flags an oscillating stuck loop.
    public var loopDistanceThreshold: Float = 0.18
    private let maxRecentHistory = 8

    public init() {}

    public func reset() {
        lock.withLock {
            previousPrint = nil
            recentPrints.removeAll()
            consecutiveUnchangedTicks = 0
            lastSampleTime = 0
        }
    }

    public func analyze(pixelBuffer: CVPixelBuffer, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> SceneFingerprintSnapshot {
        let shouldRun = lock.withLock { (now - lastSampleTime) >= minIntervalSeconds }
        guard shouldRun else {
            return lock.withLock {
                SceneFingerprintSnapshot(
                    available: previousPrint != nil,
                    distanceFromPrev: 0,
                    minRecentDistance: 1.0,
                    isStuckLoop: false,
                    shouldSkipCloudOrVLM: consecutiveUnchangedTicks >= 2,
                    latencyMs: 0,
                    reasonZh: consecutiveUnchangedTicks >= 2 ? "快取去重(畫面無變化)" : "節流略過"
                )
            }
        }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        return runPrint(handler: handler, now: now)
    }

    public func analyze(cgImage: CGImage, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> SceneFingerprintSnapshot {
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        return runPrint(handler: handler, now: now)
    }

    private func runPrint(handler: VNImageRequestHandler, now: TimeInterval) -> SceneFingerprintSnapshot {
        let t0 = Date().timeIntervalSinceReferenceDate
        let req = VNGenerateImageFeaturePrintRequest()
        req.imageCropAndScaleOption = .scaleFill
        do {
            try handler.perform([req])
        } catch {
            return .empty
        }
        guard let obs = req.results?.first as? VNFeaturePrintObservation else {
            return .empty
        }
        let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))

        return lock.withLock {
            lastSampleTime = now
            var distPrev: Float = 1.0
            var minOlderDist: Float = 1.0

            if let prev = previousPrint {
                var d: Float = 1.0
                if (try? obs.computeDistance(&d, to: prev)) != nil {
                    distPrev = d
                }
            }

            // Compare against older frames (skip index count-1 which is `previousPrint`) to catch oscillating loops.
            if recentPrints.count >= 3 {
                for older in recentPrints.dropLast(2) {
                    var d: Float = 1.0
                    if (try? obs.computeDistance(&d, to: older)) != nil {
                        minOlderDist = min(minOlderDist, d)
                    }
                }
            }

            let unchanged = previousPrint != nil && distPrev < dedupDistanceThreshold
            if unchanged {
                consecutiveUnchangedTicks += 1
            } else {
                consecutiveUnchangedTicks = 0
            }

            let isLoop = recentPrints.count >= 4 && (minOlderDist < loopDistanceThreshold || consecutiveUnchangedTicks >= 6)
            let shouldSkip = unchanged && consecutiveUnchangedTicks >= 2 && !isLoop

            previousPrint = obs
            recentPrints.append(obs)
            if recentPrints.count > maxRecentHistory {
                recentPrints.removeFirst(recentPrints.count - maxRecentHistory)
            }

            let reason: String
            if isLoop {
                reason = String(format: "偵測畫面迴圈/卡死 (d=%.2f)", min(distPrev, minOlderDist))
            } else if shouldSkip {
                reason = String(format: "畫面未實質變化 (d=%.2f)，略過雲端/VLM", distPrev)
            } else {
                reason = String(format: "場景更新 (d=%.2f)", distPrev)
            }

            return SceneFingerprintSnapshot(
                available: true,
                distanceFromPrev: distPrev,
                minRecentDistance: minOlderDist,
                isStuckLoop: isLoop,
                shouldSkipCloudOrVLM: shouldSkip,
                latencyMs: ms,
                reasonZh: reason
            )
        }
    }

    public static func runSelfTest() -> [String: Any] {
        func makeSolidImage(r: UInt8, g: UInt8, b: UInt8, stripe: Bool) -> CGImage? {
            let w = 64, h = 64
            var data = [UInt8](repeating: 255, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let idx = (y * w + x) * 4
                    if stripe && (y / 8) % 2 == 0 {
                        data[idx] = 255 &- r
                        data[idx + 1] = 255 &- g
                        data[idx + 2] = 255 &- b
                    } else {
                        data[idx] = r
                        data[idx + 1] = g
                        data[idx + 2] = b
                    }
                    data[idx + 3] = 255
                }
            }
            guard let provider = CGDataProvider(data: Data(data) as CFData) else { return nil }
            return CGImage(
                width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            )
        }

        let analyzer = SceneFingerprintAnalyzer()
        analyzer.minIntervalSeconds = 0.0
        guard let imgA = makeSolidImage(r: 20, g: 40, b: 180, stripe: false),
              let imgB = makeSolidImage(r: 220, g: 180, b: 30, stripe: true) else {
            return ["passed": false, "error": "failed to build synthetic images"]
        }

        let s1 = analyzer.analyze(cgImage: imgA, now: 1.0)
        let s2 = analyzer.analyze(cgImage: imgA, now: 2.0)
        let s3 = analyzer.analyze(cgImage: imgA, now: 3.0)
        let s4 = analyzer.analyze(cgImage: imgB, now: 4.0)

        let dedupOK = s3.available && s3.shouldSkipCloudOrVLM && s3.distanceFromPrev < 0.05
        let changeOK = s4.available && !s4.shouldSkipCloudOrVLM && s4.distanceFromPrev > s3.distanceFromPrev
        let ok = s1.available && dedupOK && changeOK

        return [
            "passed": ok,
            "sameFrameDist": Double(round(s2.distanceFromPrev * 1000) / 1000),
            "thirdSameFrameSkipped": s3.shouldSkipCloudOrVLM,
            "changedFrameDist": Double(round(s4.distanceFromPrev * 1000) / 1000),
            "changedFrameSkipped": s4.shouldSkipCloudOrVLM,
            "latencyMs": s1.latencyMs
        ]
    }
}
