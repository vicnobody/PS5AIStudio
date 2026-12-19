import Foundation

/// Multi-Signal Spin / Circling-In-Place Detector (CPU < 0.1ms, zero GPU/ANE).
/// Solves the blind spot of naive `pixelDiff` stuck detectors: spinning in place creates
/// HUGE frame-to-frame pixelDiff and optical flow, yet ZERO net spatial progress!
///
/// Fuses 4 physically invariant signals:
///   1. Visual Loop Closure: 10s ring buffer of 16x12 world luma descriptors — detects when
///      current high-motion frame suddenly matches an older frame from 1.8s..9.0s ago!
///   2. Top Compass + Yaw/Flow Curl Integral: integrates top-compass yaw shift, lateral optical flow,
///      and commanded stick yaw over a 4.5s window to catch sustained 1-way circling.
///   3. Steering Ping-Pong Oscillation: detects rapid L/R steering reversals with high visual revisit.
///   4. Minimap Translation Stall: high full-screen motion while 8x8 minimap patch barely translates.
public final class SpinInPlaceDetector {

    public struct Sample: Sendable {
        public let nowTs: TimeInterval
        public let pixelDiff: Double          // Frame-to-frame motion (0.0..1.0)
        public let lateralFlow: Double        // -1.0..+1.0
        public let compassYawDelta: Double    // -1.0..+1.0 from top compass strip
        public let cmdLX: Double              // -1.0..+1.0 normalized left stick X
        public let cmdRX: Double              // -1.0..+1.0 normalized right stick X
        public let lumaDescriptor: [UInt8]    // 192B (16x12) world appearance
        public let minimapPatch: [UInt8]      // 64B (8x8) minimap patch

        public init(
            nowTs: TimeInterval,
            pixelDiff: Double,
            lateralFlow: Double,
            compassYawDelta: Double,
            cmdLX: Double,
            cmdRX: Double,
            lumaDescriptor: [UInt8],
            minimapPatch: [UInt8]
        ) {
            self.nowTs = nowTs
            self.pixelDiff = pixelDiff
            self.lateralFlow = lateralFlow
            self.compassYawDelta = compassYawDelta
            self.cmdLX = cmdLX
            self.cmdRX = cmdRX
            self.lumaDescriptor = lumaDescriptor
            self.minimapPatch = minimapPatch
        }
    }

    public struct Evaluation: Sendable {
        public let isSpinning: Bool
        public let spinScore: Double              // 0.0..1.0 combined confidence
        public let loopClosureSimilarity: Double  // 0.0..1.0 peak similarity to frame 1.8s..9.0s ago
        public let loopClosureAgeSec: Double      // Seconds back of matching historical frame
        public let cumulativeYaw: Double          // Signed yaw curl over window (+ right, - left)
        public let oscillationFlips: Int          // Rapid steering sign flips in 4.5s window
        public let minimapDrift: Double           // 0.0..1.0 spatial translation of minimap patch
        public let dominantSpinDir: Double        // +1.0 spinning right, -1.0 spinning left, 0 oscillating
        public let reasonZh: String
    }

    private struct VisualKeyFrame {
        let ts: TimeInterval
        let world: [UInt8]
        let minimap: [UInt8]
    }

    private struct MotionPoint {
        let ts: TimeInterval
        let pixelDiff: Double
        let yawRate: Double
        let steerSign: Int // -1, 0, +1
    }

    private var keyFrames: [VisualKeyFrame] = []
    private var motionWindow: [MotionPoint] = []
    private var lastKeyFrameTs: TimeInterval = 0
    private var sustainedSpinSeconds: Double = 0
    private var lastUpdateTs: TimeInterval = 0
    private var cooldownUntil: TimeInterval = 0

    public init() {}

    public func reset() {
        keyFrames.removeAll()
        motionWindow.removeAll()
        lastKeyFrameTs = 0
        sustainedSpinSeconds = 0
        lastUpdateTs = 0
        cooldownUntil = 0
    }

    /// Suppress re-triggering during and right after a `.breakSpin` recovery maneuver.
    public func startCooldown(until ts: TimeInterval) {
        cooldownUntil = max(cooldownUntil, ts)
        sustainedSpinSeconds = 0
        keyFrames.removeAll()
        motionWindow.removeAll()
    }

    public func update(_ s: Sample) -> Evaluation {
        let dt = lastUpdateTs > 0 ? min(0.25, max(0.005, s.nowTs - lastUpdateTs)) : 0.05
        lastUpdateTs = s.nowTs

        // Fuse yaw velocity: top compass gyro (most trustworthy when non-zero) + lateral flow + stick yaw
        let stickYaw = max(-1.0, min(1.0, s.cmdRX * 0.75 + s.cmdLX * 0.55))
        let fusedYaw: Double
        if abs(s.compassYawDelta) >= 0.10 {
            fusedYaw = max(-1.0, min(1.0, s.compassYawDelta * 0.60 + stickYaw * 0.30 - s.lateralFlow * 0.10))
        } else {
            fusedYaw = max(-1.0, min(1.0, stickYaw * 0.70 - s.lateralFlow * 0.30))
        }
        let sign: Int = fusedYaw > 0.22 ? 1 : (fusedYaw < -0.22 ? -1 : 0)

        motionWindow.append(MotionPoint(ts: s.nowTs, pixelDiff: s.pixelDiff, yawRate: fusedYaw, steerSign: sign))
        let windowCutoff = s.nowTs - 4.5
        if let firstValid = motionWindow.firstIndex(where: { $0.ts >= windowCutoff }) {
            if firstValid > 0 { motionWindow.removeFirst(firstValid) }
        }

        // Record visual keyframes every 0.35s over a 10s ring buffer
        if s.lumaDescriptor.count >= 64 && (s.nowTs - lastKeyFrameTs) >= 0.35 {
            lastKeyFrameTs = s.nowTs
            keyFrames.append(VisualKeyFrame(ts: s.nowTs, world: s.lumaDescriptor, minimap: s.minimapPatch))
            let kfCutoff = s.nowTs - 10.0
            if let idx = keyFrames.firstIndex(where: { $0.ts >= kfCutoff }), idx > 0 {
                keyFrames.removeFirst(idx)
            }
        }

        // Compute average motion over last 3.0s
        let recentMotion = motionWindow.filter { s.nowTs - $0.ts <= 3.0 }
        let avgMotion = recentMotion.isEmpty
            ? s.pixelDiff
            : recentMotion.reduce(0.0) { $0 + $1.pixelDiff } / Double(recentMotion.count)

        // CRITICAL ANTI-FALSE-POSITIVE GUARD: Static/paused screen is Watchdog's job, NEVER spin-in-place!
        if avgMotion < 0.014 || s.nowTs < cooldownUntil {
            sustainedSpinSeconds = max(0, sustainedSpinSeconds - dt * 2.5)
            return Evaluation(
                isSpinning: false, spinScore: 0,
                loopClosureSimilarity: 0, loopClosureAgeSec: 0,
                cumulativeYaw: 0, oscillationFlips: 0, minimapDrift: 1.0,
                dominantSpinDir: 0, reasonZh: "🟢 正常（靜止或冷卻期）"
            )
        }

        // 1. Visual Loop Closure: compare current 16x12 world descriptor vs frames 1.8s..9.5s ago
        var bestSim = 0.0
        var bestAge = 0.0
        if s.lumaDescriptor.count >= 64 {
            for kf in keyFrames {
                let age = s.nowTs - kf.ts
                if age >= 1.8 && age <= 9.5 && kf.world.count == s.lumaDescriptor.count {
                    let mad = Self.meanAbsDiffNormalized(s.lumaDescriptor, kf.world)
                    let sim = max(0.0, 1.0 - mad)
                    if sim > bestSim {
                        bestSim = sim
                        bestAge = age
                    }
                }
            }
        }

        // 2. Minimap Translation Drift (prefer >= 2.4s ago, fallback >= 1.1s ago for fast wall/burnout stall detection!)
        var minimapDrift = 0.5
        if s.minimapPatch.count == 64 {
            if let oldMM = keyFrames.last(where: { (s.nowTs - $0.ts) >= 2.4 && $0.minimap.count == 64 })
                ?? keyFrames.last(where: { (s.nowTs - $0.ts) >= 1.1 && $0.minimap.count == 64 }) {
                minimapDrift = Self.meanAbsDiffNormalized(s.minimapPatch, oldMM.minimap)
            }
        }

        // 3. Yaw Curl Integral & Sign Consistency over 4.5s window
        var signedYawIntegral = 0.0
        var absYawIntegral = 0.0
        var prevNonZeroSign = 0
        var flips = 0
        for i in 0..<motionWindow.count {
            let p = motionWindow[i]
            let stepDt = (i > 0) ? min(0.25, max(0.005, p.ts - motionWindow[i - 1].ts)) : 0.05
            signedYawIntegral += p.yawRate * stepDt
            absYawIntegral += abs(p.yawRate) * stepDt
            if p.steerSign != 0 {
                if prevNonZeroSign != 0 && p.steerSign != prevNonZeroSign {
                    flips += 1
                }
                prevNonZeroSign = p.steerSign
            }
        }
        let signConsistency = absYawIntegral > 0.15 ? abs(signedYawIntegral) / absYawIntegral : 0.0

        // 4. Fuse all 4 signals into a clean spin confidence score [0.0..1.0]
        //    CRITICAL: Standing still watching a bus drive past has high visual similarity + 0 minimap drift + ~0 yaw!
        //    Require genuine turning or steering oscillation (`hasActualTurning`) so stationary car-boarding/traffic NEVER false-trips!
        let hasActualTurning = (abs(signedYawIntegral) >= 0.55) || (flips >= 3)
        //    Case A: Visual Loop Closure (revisited exact same view from 1.8s..9.5s ago while actually turning!)
        let loopClosureHit = hasActualTurning && (bestSim >= 0.90 && avgMotion >= 0.018)
        //    Case B: Sustained 1-way yaw circling (e.g. >= 1.65s-equiv net yaw with >= 70% consistency)
        let sustainedCurlHit = (abs(signedYawIntegral) >= 1.65 && signConsistency >= 0.70 && (bestSim >= 0.80 || minimapDrift < 0.065 || abs(signedYawIntegral) >= 2.25))
        //    Case C: Rapid L/R ping-pong oscillation in place (>= 4 reversals + high visual revisit or low minimap drift)
        let oscillationHit = (flips >= 4 && (bestSim >= 0.84 || minimapDrift < 0.055))

        var score = 0.0
        if hasActualTurning {
            if bestSim >= 0.82 { score += min(0.50, (bestSim - 0.82) * 3.5) }
            if abs(signedYawIntegral) >= 1.0 { score += min(0.45, (abs(signedYawIntegral) - 1.0) * 0.30 * max(0.4, signConsistency)) }
            if flips >= 3 { score += min(0.35, Double(flips - 2) * 0.15) }
            if minimapDrift < 0.05 && avgMotion >= 0.020 { score += 0.25 }
            score = min(1.0, score)
        }

        if hasActualTurning && (loopClosureHit || sustainedCurlHit || oscillationHit || score >= 0.72) {
            sustainedSpinSeconds += dt
        } else {
            sustainedSpinSeconds = max(0, sustainedSpinSeconds - dt * 1.5)
        }

        // Require brief confirmation (0.30s) OR strong visual loop closure + curl so transient bumps never false-trigger
        let triggered = hasActualTurning && ((sustainedSpinSeconds >= 0.30) || (loopClosureHit && abs(signedYawIntegral) >= 1.25))
        let domDir: Double = abs(signedYawIntegral) >= 0.5 ? (signedYawIntegral > 0 ? 1.0 : -1.0) : 0.0

        let reason: String
        if triggered {
            if loopClosureHit {
                reason = "🌀 原地打轉（視覺閉環相似度=\(Int(bestSim * 100))% 回到 \(String(format: "%.1fs", bestAge)) 前畫面・累計偏航=\(String(format: "%+.2f", signedYawIntegral))）"
            } else if oscillationHit {
                reason = "🌀 原地左右震盪（4.5s 內翻轉 \(flips) 次・小地圖位移=\(String(format: "%.3f", minimapDrift))）"
            } else {
                reason = "🌀 持續單向轉圈（累計偏航=\(String(format: "%+.2f", signedYawIntegral))・一致性=\(Int(signConsistency * 100))%・小地圖位移=\(String(format: "%.3f", minimapDrift))）"
            }
        } else {
            reason = "🟢 正常前進（閉環=\(Int(bestSim * 100))% 偏航=\(String(format: "%+.2f", signedYawIntegral))）"
        }

        return Evaluation(
            isSpinning: triggered,
            spinScore: score,
            loopClosureSimilarity: bestSim,
            loopClosureAgeSec: bestAge,
            cumulativeYaw: signedYawIntegral,
            oscillationFlips: flips,
            minimapDrift: minimapDrift,
            dominantSpinDir: domDir,
            reasonZh: reason
        )
    }

    public static func meanAbsDiffNormalized(_ a: [UInt8], _ b: [UInt8]) -> Double {
        let n = min(a.count, b.count)
        guard n > 0 else { return 1.0 }
        var sum = 0
        for i in 0..<n {
            sum += abs(Int(a[i]) - Int(b[i]))
        }
        return Double(sum) / (Double(n) * 255.0)
    }
}
