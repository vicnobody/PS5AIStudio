// SharpDepthM4V2Sidecar.swift — Pure-ANE Metric Depth (`0.80–80.0m`) + Confidence Sidecar
// ========================================================================================
// Runs `SharpDepthM4_V2.mlmodelc` (`convnext_pico`, ~17.89 MB FP16, ~14.5 ms/frame) strictly on
// Apple Neural Engine (`MLComputeUnits.cpuAndNeuralEngine`, 0% Metal GPU!) on a dedicated
// non-blocking background queue at ~14 Hz (`minIntervalSec = 0.070`), staggered against
// `FlashOccM4Sidecar` (~8 Hz) via `ANESidecarArbiter` (0% overlap + 5ms breathing gap).
//
// Tensor Contract (`export_v2_coreml_ane.py` / `train_v2_sharp_fullblood_gcp.py`):
//   - Input  `image`       : Float16 [1, 3, 288, 512] RGB in [0.0, 1.0] (ImageNet norm inside model)
//   - Output `depth_m`     : Float16 [1, 1, 288, 512] native GTA metric depth Z in [0.80m, 80.0m]
//                            (hfov = 68.0°, f_px = 379.54 @ 512w -> 189.77 @ 256w; NO 1.33, NO IPM k_scale hack)
//   - Output `confidence`  : Float16 [1, 1, 288, 512] in [0.0, 1.0] (low at flying-pixel edges & reflections)
//   - Output `disp_compat` : Float16 [1, 1, 144, 256] = 4.5 / clamp(depth_m_144, 4.5, 80.0)
//
// Safety Invariants:
//   - Strictly honors `perceptionRunning`: when disabled, 0 submissions -> true 0 Hz / 0% ANE!
//   - Graceful fallback if `.mlmodelc` is absent on disk (0 errors, seamless DAV2/V1_SHARP fallback).

import CoreML
import Foundation

// MARK: - Immutable Thread-Safe Sidecar Snapshot

private enum SharpDepthSnapshotIdGen {
    private static let lock = NSLock()
    private static var counter: UInt64 = 0
    static func next() -> UInt64 {
        lock.lock()
        counter &+= 1
        let id = counter == 0 ? 1 : counter
        lock.unlock()
        return id
    }
}

public struct SharpDepthM4V2Snapshot: Sendable {
    public let snapshotId: UInt64            // Monotonic non-zero ID for zero-copy repeat-frame dedup in Metal BEV
    public let depthM144x256: [Float]        // 36,864 floats, metric meters in [0.80, 80.0]
    public let confidence144x256: [Float]    // 36,864 floats in [0.0, 1.0]
    public let dispCompat144x256: [Float]    // 36,864 floats in [0.05625, 1.0]
    public let validRatio: Double            // Fraction of pixels with confidence >= 0.40
    public let appliedConfThresh: Float      // 0.40 nominal, smooth adaptive down to 0.25 in dark scenes
    public let latencyMs: Double             // Pure-ANE prediction wall time in milliseconds
    public let timestamp: Double             // Reference timestamp (seconds)
    public let allFinite: Bool               // True iff every depth_m, confidence & disp_compat value was finite

    public init(
        depthM144x256: [Float],
        confidence144x256: [Float],
        dispCompat144x256: [Float],
        validRatio: Double,
        appliedConfThresh: Float,
        latencyMs: Double,
        timestamp: Double,
        allFinite: Bool
    ) {
        self.snapshotId = SharpDepthSnapshotIdGen.next()
        self.depthM144x256 = depthM144x256
        self.confidence144x256 = confidence144x256
        self.dispCompat144x256 = dispCompat144x256
        self.validRatio = validRatio.isFinite ? max(0.0, min(1.0, validRatio)) : 0.0
        self.appliedConfThresh = appliedConfThresh.isFinite ? max(0.05, min(0.95, appliedConfThresh)) : SharpDepthM4V2Sidecar.defaultConfThresh
        self.latencyMs = latencyMs.isFinite ? max(0.0, latencyMs) : 0.0
        self.timestamp = timestamp.isFinite ? timestamp : 0.0
        self.allFinite = allFinite
    }

    public func isFresh(nowTs: Double, maxAgeSec: Double = SharpDepthM4V2Sidecar.maxFreshAgeSec) -> Bool {
        guard allFinite,
              depthM144x256.count == SharpDepthM4V2Sidecar.outPixels,
              confidence144x256.count == SharpDepthM4V2Sidecar.outPixels else {
            return false
        }
        let age = nowTs - timestamp
        return age >= -0.08 && age <= maxAgeSec
    }

    /// Builds a `[1, 1, 144, 256]` FP16 `MLMultiArray` from `dispCompat144x256` for Cockpit Depth preview rendering.
    public func makeDispCompatMultiArray() -> MLMultiArray? {
        guard dispCompat144x256.count == SharpDepthM4V2Sidecar.outPixels,
              let arr = try? MLMultiArray(
                shape: [1, 1, NSNumber(value: SharpDepthM4V2Sidecar.outH), NSNumber(value: SharpDepthM4V2Sidecar.outW)],
                dataType: .float16
              ) else {
            return nil
        }
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        let dst = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        dispCompat144x256.withUnsafeBufferPointer { srcBuf in
            guard let src = srcBuf.baseAddress else { return }
            for r in 0..<SharpDepthM4V2Sidecar.outH {
                let srcRow = r * SharpDepthM4V2Sidecar.outW
                let dstRow = r * sH
                for c in 0..<SharpDepthM4V2Sidecar.outW {
                    dst[dstRow + c * sW] = Float16(src[srcRow + c])
                }
            }
        }
        return arr
    }
}

// MARK: - Shared Pure-ANE Sidecar Arbiter (`#3051` Fix #1)

/// Lightweight non-blocking ANE slot arbiter shared by `SharpDepthM4V2Sidecar` (~14 Hz) and
/// `FlashOccM4Sidecar` (~8 Hz) inside `WorldModelV3Pipeline`.
/// Eliminates the `41.5%` bimodal ANE queue collision observed in `Epoch #347` (`#3050`),
/// enforcing 0% concurrent overlap plus a configurable breathing gap (`minGapSec = 0.005s`)
/// so foreground `VisionV31 + WorldModel` retain clean ANE headroom between sidecars.
public final class ANESidecarArbiter: @unchecked Sendable {
    public struct Diagnostics: Sendable, Equatable {
        public let maxConcurrentActive: Int
        public let currentActiveCount: Int
        public let totalAcquires: Int
        public let totalSkipsBusy: Int
        public let totalSkipsGap: Int
        public let totalSkipsFairness: Int
        public let activeOwner: String?
    }

    private let lock = NSLock()
    public let minGapSec: Double
    private let maxLeaseSec: Double
    private let fairnessWindowSec: Double

    private var activeOwner: String? = nil
    private var activeAcquireTs: Double = -1e9
    private var lastReleaseTs: Double = -1e9
    private var lastReleasedOwner: String? = nil
    private var waitingOwner: String? = nil
    private var currentActiveCount: Int = 0
    private var maxConcurrentActive: Int = 0
    private var totalAcquires: Int = 0
    private var totalSkipsBusy: Int = 0
    private var totalSkipsGap: Int = 0
    private var totalSkipsFairness: Int = 0

    public init(minGapSec: Double = 0.005, maxLeaseSec: Double = 2.0, fairnessWindowSec: Double = 0.050) {
        self.minGapSec = max(0.0, min(0.25, minGapSec))
        self.maxLeaseSec = max(0.25, min(10.0, maxLeaseSec))
        self.fairnessWindowSec = max(0.0, min(0.5, fairnessWindowSec))
    }

    /// Non-blocking attempt to claim the shared ANE sidecar slot.
    /// Returns `false` immediately if another sidecar owns ANE, if still inside `minGapSec`,
    /// or if a peer sidecar that previously missed a turn is owed the next turn within `fairnessWindowSec` (zero starvation).
    public func tryAcquire(owner: String, nowTs: Double) -> Bool {
        lock.withLock {
            if let cur = activeOwner {
                let heldFor = nowTs - activeAcquireTs
                if heldFor >= 0.0 && heldFor < maxLeaseSec {
                    if cur != owner {
                        waitingOwner = owner
                    }
                    totalSkipsBusy &+= 1
                    return false
                }
                // Defensive stale-lease recovery only (normal path always releases in defer)
                activeOwner = nil
                currentActiveCount = 0
            }
            if nowTs >= lastReleaseTs && (nowTs - lastReleaseTs) < minGapSec {
                if waitingOwner == nil, let prev = lastReleasedOwner, prev != owner {
                    waitingOwner = owner
                }
                totalSkipsGap &+= 1
                return false
            }
            if let waiter = waitingOwner, waiter != owner {
                let sinceRelease = nowTs - lastReleaseTs
                if sinceRelease >= 0.0 && sinceRelease < (minGapSec + fairnessWindowSec) {
                    totalSkipsFairness &+= 1
                    return false
                }
                // Waiting peer did not claim within fairnessWindowSec (e.g., disabled); expire cleanly.
                waitingOwner = nil
            }
            activeOwner = owner
            activeAcquireTs = nowTs
            if waitingOwner == owner {
                waitingOwner = nil
            }
            currentActiveCount &+= 1
            if currentActiveCount > maxConcurrentActive {
                maxConcurrentActive = currentActiveCount
            }
            totalAcquires &+= 1
            return true
        }
    }

    /// Releases an acquired slot without imposing a breathing gap (used ONLY if dispatch aborts before ANE execution).
    public func cancelAcquire(owner: String) {
        lock.withLock {
            if activeOwner == owner {
                activeOwner = nil
                currentActiveCount = max(0, currentActiveCount - 1)
            }
        }
    }

    /// Releases the shared ANE sidecar slot after inference completes, starting the `minGapSec` breathing gap.
    public func release(owner: String, nowTs: Double) {
        lock.withLock {
            if activeOwner == owner {
                activeOwner = nil
                currentActiveCount = max(0, currentActiveCount - 1)
                lastReleasedOwner = owner
                if nowTs.isFinite {
                    lastReleaseTs = max(lastReleaseTs, nowTs)
                }
            }
        }
    }

    public func reset() {
        lock.withLock {
            activeOwner = nil
            activeAcquireTs = -1e9
            lastReleaseTs = -1e9
            lastReleasedOwner = nil
            waitingOwner = nil
            currentActiveCount = 0
            maxConcurrentActive = 0
            totalAcquires = 0
            totalSkipsBusy = 0
            totalSkipsGap = 0
            totalSkipsFairness = 0
        }
    }

    public var diagnostics: Diagnostics {
        lock.withLock {
            Diagnostics(
                maxConcurrentActive: maxConcurrentActive,
                currentActiveCount: currentActiveCount,
                totalAcquires: totalAcquires,
                totalSkipsBusy: totalSkipsBusy,
                totalSkipsGap: totalSkipsGap,
                totalSkipsFairness: totalSkipsFairness,
                activeOwner: activeOwner
            )
        }
    }
}

// MARK: - SharpDepthM4_V2 Async Pure-ANE Sidecar

public final class SharpDepthM4V2Sidecar: @unchecked Sendable {
    public static let modelFileName = "SharpDepthM4_V2.mlmodelc"
    public static let sidecarVersionTag = "v2_sharp_ane"

    // Exact SharpDepthM4_V2 tensor geometry
    public static let imgH: Int = 288
    public static let imgW: Int = 512
    public static let imgPlaneSize: Int = 288 * 512      // 147,456
    public static let imgElemCount: Int = 3 * 288 * 512  // 442,368
    public static let outH: Int = 144
    public static let outW: Int = 256
    public static let outPixels: Int = 144 * 256         // 36,864

    // Exact metric depth & confidence contract (`#3034`)
    public static let zMinM: Float = 0.80
    public static let zMaxM: Float = 80.0
    public static let dispCompatKRef: Float = 4.50
    public static let dispCompatMinZ: Float = 4.50
    public static let dispCompatMinVal: Float = 4.50 / 80.0 // 0.05625
    public static let hfovDeg: Double = 68.0
    public static let fPx512: Double = 256.0 / tan(68.0 * Double.pi / 360.0) // 379.5356
    public static let fPx256: Double = 128.0 / tan(68.0 * Double.pi / 360.0) // 189.7678
    public static let defaultConfThresh: Float = 0.40
    public static let darkAdaptiveConfThresh: Float = 0.25
    public static let darkValidRatioTrigger: Double = 0.20
    public static let defaultMetricVehicleCamHeightM: Double = 1.69 // True 1.00x metric chase-cam height (legacy 2.25m = 1.69m * 1.33 DAV2 inflation!)
    public static let minMetricCamHeightM: Double = 1.30
    public static let maxMetricCamHeightM: Double = 2.55
    public static let garageCeilingMinZUpM: Float = 2.10
    public static let garagePillarMinZUpM: Float = 0.20
    public static let garagePillarMaxZUpM: Float = 2.00
    public static let maxFreshAgeSec: Double = 0.25

    // MARK: - Model Discovery (Bundle Resources -> Repo Asset -> Graceful Fallback)

    public static func resolveModelURL(projectDir: String? = nil, explicitURL: URL? = nil) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let explicitURL {
            candidates.append(explicitURL)
        }
        if let resURL = Bundle.main.resourceURL {
            candidates.append(
                resURL
                    .appendingPathComponent("Models", isDirectory: true)
                    .appendingPathComponent(modelFileName, isDirectory: true)
            )
            candidates.append(resURL.appendingPathComponent(modelFileName, isDirectory: true))
        }
        if let projectDir, !projectDir.isEmpty {
            let projURL = URL(fileURLWithPath: projectDir, isDirectory: true)
            candidates.append(
                projURL
                    .appendingPathComponent("world_model/v32_geobev/coreml_sharp_depth_v2/\(modelFileName)", isDirectory: true)
            )
            candidates.append(
                projURL
                    .appendingPathComponent("models/\(modelFileName)", isDirectory: true)
            )
        }
        if let bundleProj = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String,
           !bundleProj.isEmpty {
            let projURL = URL(fileURLWithPath: bundleProj, isDirectory: true)
            candidates.append(
                projURL
                    .appendingPathComponent("world_model/v32_geobev/coreml_sharp_depth_v2/\(modelFileName)", isDirectory: true)
            )
        }
        for url in candidates {
            if fm.fileExists(atPath: url.appendingPathComponent("coremldata.bin").path)
                || fm.fileExists(atPath: url.appendingPathComponent("model.mil").path) {
                return url
            }
        }
        return nil
    }

    // MARK: - Pure Mathematical Helpers (Shared Between Live Runtime & Unit Tests)

    /// Smooth dark-scene adaptive confidence threshold:
    ///   - Nominal scenes (`validRatio(conf >= 0.40) >= 0.20`): strict `0.40`.
    ///   - Very dark scenes (`validRatio(conf >= 0.40) < 0.20`): smoothly relaxes from `0.40` down to `0.25`.
    @inline(__always)
    public static func resolveAdaptiveConfThresh(validRatioAt040: Double) -> Float {
        guard validRatioAt040.isFinite else { return defaultConfThresh }
        if validRatioAt040 >= darkValidRatioTrigger {
            return defaultConfThresh
        }
        let t = max(0.0, min(1.0, (darkValidRatioTrigger - validRatioAt040) / 0.15))
        return Float(Double(defaultConfThresh) - Double(defaultConfThresh - darkAdaptiveConfThresh) * t)
    }

    /// Resolves effective true `1.00x` metric camera height `h_cam_eff` (never legacy `1.33x`-inflated `2.25m`!).
    @inline(__always)
    public static func resolvedMetricCamHeightM(isOnFoot: Bool, camHeightM: Double? = nil) -> Double {
        if let h = camHeightM, h.isFinite {
            return max(minMetricCamHeightM, min(maxMetricCamHeightM, h))
        }
        return isOnFoot ? Double(V3MetalBEVOccupancySensor.camHeightOnFootM) : defaultMetricVehicleCamHeightM
    }

    /// Lightweight online road-plane camera height calibration (`h_cam = median(((v - v_hor) / fy) * Z_road)`)
    /// matching Track 1's proven 8/8 offline BEV A/B geometry (`eval_bev_sharp_depth_v2_ab.py`):
    /// eliminates `+0.40..0.55m` ground-offset road false-walls on low sports cars (`SELL #6`, `h~1.60m`)
    /// and indoor garages (`E241`, `h~1.54m`) when feeding true `1.00x` metric `SharpDepthM4_V2`!
    /// Runs only when a new 20–30 Hz snapshot arrives (< 0.015 ms CPU, 0% Metal GPU).
    public static func estimateRoadPlaneCamHeight(
        snapshot: SharpDepthM4V2Snapshot,
        semArr: MLMultiArray?,
        vHorPx: Double,
        pitchRad: Double,
        prevHCam: Double,
        isOnFoot: Bool
    ) -> Double {
        let clampedPrev = resolvedMetricCamHeightM(isOnFoot: isOnFoot, camHeightM: prevHCam)
        guard snapshot.allFinite,
              snapshot.depthM144x256.count == outPixels,
              snapshot.confidence144x256.count == outPixels,
              pitchRad >= -0.34906585,
              vHorPx.isFinite,
              let semArr else {
            return clampedPrev
        }
        let ndim = semArr.shape.count
        guard ndim >= 3 else { return clampedPrev }
        let cIdx = ndim == 4 ? 1 : 0
        let hIdx = ndim == 4 ? 2 : 1
        let wIdx = ndim == 4 ? 3 : 2
        let numC = semArr.shape[cIdx].intValue
        guard numC >= 6,
              semArr.shape[hIdx].intValue >= outH,
              semArr.shape[wIdx].intValue >= outW else {
            return clampedPrev
        }
        let sC = semArr.strides[cIdx].intValue
        let sH = semArr.strides[hIdx].intValue
        let sW = semArr.strides[wIdx].intValue
        let isFP16 = (semArr.dataType == .float16)
        let p16 = semArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let p32 = semArr.dataPointer.assumingMemoryBound(to: Float.self)

        let rStart = max(69, Int(ceil(vHorPx + 8.0)))
        let rEnd = min(outH - 4, 136)
        guard rStart <= rEnd else { return clampedPrev }

        let fy = Double(V3MetalBEVOccupancySensor.fyPx)
        let confThr = snapshot.appliedConfThresh
        var samples: [Double] = []
        samples.reserveCapacity(256)

        // Fast 6x12 strided road-plane scan (~200 candidates max, 0 exp() calls -> <0.06ms even in -Onone Debug, <0.003ms in Release!)
        snapshot.depthM144x256.withUnsafeBufferPointer { zBuf in
            snapshot.confidence144x256.withUnsafeBufferPointer { cBuf in
                guard let zPtr = zBuf.baseAddress, let cPtr = cBuf.baseAddress else { return }
                let sC0 = 0
                let sC1 = sC
                let sC2 = 2 * sC
                let sC3 = 3 * sC
                let sC4 = 4 * sC
                let sC5 = 5 * sC
                let hasC67 = numC >= 8
                let sC6 = 6 * sC
                let sC7 = 7 * sC
                var r = rStart
                while r <= rEnd {
                    let dyOverFy = (Double(r) - vHorPx) / fy
                    let rowBase = r * outW
                    let semRowOff = r * sH
                    var c = 20
                    while c < (outW - 20) {
                        let px = rowBase + c
                        if cPtr[px] >= confThr {
                            let z = Double(zPtr[px])
                            if z >= 4.0 && z <= 36.0 {
                                // Fast logit-margin check for SEM_ROAD (ch 2): roadLogit >= maxOther + 0.85 (~>= 0.55 softmax prob, 0 exp() calls!)
                                let baseOff = semRowOff + c * sW
                                let roadOk: Bool
                                if isFP16 {
                                    let rl = Float(p16[baseOff + sC2]) - 0.85
                                    roadOk = (Float(p16[baseOff + sC0]) <= rl)
                                          && (Float(p16[baseOff + sC1]) <= rl)
                                          && (Float(p16[baseOff + sC3]) <= rl)
                                          && (Float(p16[baseOff + sC4]) <= rl)
                                          && (Float(p16[baseOff + sC5]) <= rl)
                                          && (!hasC67 || (Float(p16[baseOff + sC6]) <= rl && Float(p16[baseOff + sC7]) <= rl))
                                } else {
                                    let rl = p32[baseOff + sC2] - 0.85
                                    roadOk = (p32[baseOff + sC0] <= rl)
                                          && (p32[baseOff + sC1] <= rl)
                                          && (p32[baseOff + sC3] <= rl)
                                          && (p32[baseOff + sC4] <= rl)
                                          && (p32[baseOff + sC5] <= rl)
                                          && (!hasC67 || (p32[baseOff + sC6] <= rl && p32[baseOff + sC7] <= rl))
                                }
                                if roadOk {
                                    let hSample = dyOverFy * z
                                    if hSample >= 1.15 && hSample <= 2.75 {
                                        samples.append(hSample)
                                    }
                                }
                            }
                        }
                        c += 12
                    }
                    r += 6
                }
            }
        }

        guard samples.count >= 15 else { return clampedPrev }
        samples.sort()
        let hMed = samples[samples.count / 2]
        guard hMed >= 1.25 && hMed <= 2.60 else { return clampedPrev }
        let smoothed = clampedPrev + 0.30 * (hMed - clampedPrev)
        return max(minMetricCamHeightM, min(maxMetricCamHeightM, smoothed))
    }

    /// Exact pitch-compensated 3D height `z_up` (meters above road/floor plane) for a pixel `(u, v)` at `256×144`
    /// with metric camera depth `zMetric` (`0.80..80.0m`), exact algebraic inverse of `V3MetalBEVOccupancySensor.projectVoxelToPixel`.
    @inline(__always)
    public static func computeMetricZUp(
        vPx144: Double,
        zMetricM: Double,
        pitchRad: Double,
        vHorPx: Double,
        isOnFoot: Bool,
        camHeightM: Double? = nil
    ) -> Double {
        let camH = resolvedMetricCamHeightM(isOnFoot: isOnFoot, camHeightM: camHeightM)
        let fy = Double(V3MetalBEVOccupancySensor.fyPx)
        if pitchRad >= -0.34906585 {
            return camH - ((vPx144 - vHorPx) / fy) * zMetricM
        }
        let alpha = max(0.34906585, min(1.22173048, -pitchRad))
        let ca = cos(alpha)
        let sa = sin(alpha)
        let hCam = camH + 3.85 * sa
        let cyNorm = (vPx144 - 144.0 * 0.41) / fy
        return hCam - zMetricM * (sa + cyNorm * ca)
    }

    /// Checks whether a `FlashOccM4` neural obstacle cell (`code == 76` car or `code == 88` pole) is an indoor-garage
    /// ceiling/floating ghost that contradicts `SharpDepthM4_V2`'s confirmed clear drivable corridor below `2.00m`.
    public static func shouldSuppressFlashOccCell(
        fwdM: Double,
        latM: Double,
        zMask: UInt8,
        snapshot: SharpDepthM4V2Snapshot,
        pitchRad: Double,
        vHorPx: Double,
        isOnFoot: Bool,
        camHeightM: Double? = nil
    ) -> Bool {
        guard snapshot.allFinite,
              snapshot.depthM144x256.count == outPixels,
              snapshot.confidence144x256.count == outPixels else {
            return false
        }
        // Any pure ceiling-only zMask (bits 6..7 only, zero bits 0..5) is always a ceiling ghost!
        if (zMask & 0x3F) == 0 && (zMask & 0xC0) != 0 {
            return true
        }
        let camH = resolvedMetricCamHeightM(isOnFoot: isOnFoot, camHeightM: camHeightM)
        let camBack: Double = isOnFoot ? Double(V3MetalBEVOccupancySensor.camBehindOnFootM) : Double(V3MetalBEVOccupancySensor.camBehindEgoM)
        let fx = Double(V3MetalBEVOccupancySensor.fxPx)
        let fy = Double(V3MetalBEVOccupancySensor.fyPx)
        let cx = Double(V3MetalBEVOccupancySensor.cxPx)

        // Probe representative drivable corridor body height (`hM = 0.70m` and `1.25m`, squarely inside `[0.20..2.00m]`)
        // at `(latM, fwdM)`.
        let probeHeights: [Double] = [0.70, 1.25]
        var confirmedClearSamples = 0
        var confirmedCeilingOnlySamples = 0
        var validSamples = 0

        for hM in probeHeights {
            let uProj: Double
            let vProj: Double
            let zCam: Double
            if pitchRad >= -0.34906585 {
                zCam = fwdM + camBack
                guard zCam >= 1.2 else { continue }
                uProj = cx + fx * (latM / zCam)
                vProj = vHorPx + fy * ((camH - hM) / zCam)
            } else {
                let alpha = max(0.34906585, min(1.22173048, -pitchRad))
                let ca = cos(alpha)
                let sa = sin(alpha)
                let hCam = camH + 3.85 * sa
                let dBoom = camBack * ca
                let dzFwd = fwdM + dBoom
                let dyDown = hCam - hM
                zCam = dzFwd * ca + dyDown * sa
                guard zCam >= 1.2 else { continue }
                let cy = -dzFwd * sa + dyDown * ca
                uProj = cx + fx * (latM / zCam)
                vProj = 144.0 * 0.41 + fy * (cy / zCam)
            }
            let ui = Int(round(uProj))
            let vi = Int(round(vProj))
            guard ui >= 0 && ui < outW && vi >= 0 && vi < outH else { continue }
            let px = vi * outW + ui
            let conf = snapshot.confidence144x256[px]
            let zObs = Double(snapshot.depthM144x256[px])
            guard conf >= snapshot.appliedConfThresh, zObs.isFinite else { continue }
            validSamples += 1
            let zUp = computeMetricZUp(vPx144: Double(vi), zMetricM: zObs, pitchRad: pitchRad, vHorPx: vHorPx, isOnFoot: isOnFoot, camHeightM: camH)
            if zObs > (zCam + 1.50) {
                // SharpDepthM4_V2 sees clear open space well beyond this FlashOcc ghost cell!
                confirmedClearSamples += 1
            } else if zUp > Double(garageCeilingMinZUpM) {
                // Projected point actually lands on an overhead ceiling slab > 2.10m, not an obstacle below 2.00m!
                confirmedCeilingOnlySamples += 1
            }
        }
        if validSamples == 0 { return false }
        return (confirmedClearSamples == validSamples) || (confirmedCeilingOnlySamples == validSamples)
    }

    // MARK: - Instance State

    private let stateLock = NSLock()
    private let inferenceQueue = DispatchQueue(label: "com.ps5aistudio.bev.sharpdepth.v2.ane", qos: .utility)
    private let arbiter: ANESidecarArbiter?

    /// Minimum interval between async Pure-ANE submissions (`0.070s` = `~14 Hz`, ~23% ANE duty cycle, 0% GPU!).
    public let minIntervalSec: Double

    // Protected by `stateLock`
    private var model: MLModel?
    private var loadedURL: URL?
    private var isLoadingFlag: Bool = false
    private var inFlightFlag: Bool = false
    private var perceptionAllowedFlag: Bool = true
    private var lastSubmitTs: Double = -1e9
    private var latestSnap: SharpDepthM4V2Snapshot?
    private var generation: UInt64 = 0
    private var lastLoadError: String?
    private var inferTimestamps: [Double] = []
    private var onInferenceCompleteCallback: ((Double) -> Void)?

    // Double-buffered RGB FP16 staging for race-free latest-frame-wins submission (`0` per-frame allocs!)
    private var activeRGBStagingArr: MLMultiArray?
    private var pendingRGBStagingArr: MLMultiArray?
    private var hasPendingFrame: Bool = false
    private var pendingTs: Double = 0.0

    public init(minIntervalSec: Double = 0.070, arbiter: ANESidecarArbiter? = nil) {
        self.minIntervalSec = max(0.025, min(0.50, minIntervalSec))
        self.arbiter = arbiter
        self.activeRGBStagingArr = try? MLMultiArray(shape: [1, 3, NSNumber(value: Self.imgH), NSNumber(value: Self.imgW)], dataType: .float16)
        self.pendingRGBStagingArr = try? MLMultiArray(shape: [1, 3, NSNumber(value: Self.imgH), NSNumber(value: Self.imgW)], dataType: .float16)
    }

    public var isLoaded: Bool {
        stateLock.withLock { model != nil }
    }

    public var loadedModelPath: String? {
        stateLock.withLock { loadedURL?.path }
    }

    public var loadErrorDescription: String? {
        stateLock.withLock { lastLoadError }
    }

    public var latestSnapshot: SharpDepthM4V2Snapshot? {
        stateLock.withLock { latestSnap }
    }

    public func latestFreshSnapshot(nowTs: Double, maxAgeSec: Double = SharpDepthM4V2Sidecar.maxFreshAgeSec) -> SharpDepthM4V2Snapshot? {
        stateLock.withLock {
            guard perceptionAllowedFlag, let snap = latestSnap, snap.isFresh(nowTs: nowTs, maxAgeSec: maxAgeSec) else {
                return nil
            }
            return snap
        }
    }

    /// True rolling 1-second Pure-ANE inference rate (`0.0 Hz` when idle or `perceptionRunning == false`).
    public var liveHz: Double {
        let nowTs = Date().timeIntervalSinceReferenceDate
        return stateLock.withLock {
            guard perceptionAllowedFlag else {
                inferTimestamps.removeAll(keepingCapacity: true)
                return 0.0
            }
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            } else if let last = inferTimestamps.last, last < cutoff {
                inferTimestamps.removeAll(keepingCapacity: true)
            }
            return Double(inferTimestamps.count)
        }
    }

    /// Strictly gates Pure-ANE submissions on `perceptionRunning` (`false` -> 0 submissions, 0 Hz / 0% ANE!).
    public func setPerceptionAllowed(_ allowed: Bool) {
        stateLock.withLock {
            perceptionAllowedFlag = allowed
            if !allowed {
                hasPendingFrame = false
                inferTimestamps.removeAll(keepingCapacity: true)
            }
        }
    }

    public var isPerceptionAllowed: Bool {
        stateLock.withLock { perceptionAllowedFlag }
    }

    public func setOnInferenceComplete(_ callback: ((Double) -> Void)?) {
        stateLock.withLock { onInferenceCompleteCallback = callback }
    }

    /// Synchronously loads `SharpDepthM4_V2.mlmodelc` strictly on Pure-ANE (`.cpuAndNeuralEngine`, 0% Metal GPU!).
    @discardableResult
    public func loadSyncIfAvailable(projectDir: String? = nil, explicitURL: URL? = nil) -> Bool {
        let already: Bool = stateLock.withLock {
            if model != nil {
                if let explicitURL, loadedURL != explicitURL { return false }
                return true
            }
            return false
        }
        if already { return true }

        guard let url = Self.resolveModelURL(projectDir: projectDir, explicitURL: explicitURL) else {
            stateLock.withLock {
                model = nil
                loadedURL = nil
                isLoadingFlag = false
                lastLoadError = nil
            }
            return false
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine // Strictly 0% Metal GPU!
        do {
            let loaded = try MLModel(contentsOf: url, configuration: cfg)
            stateLock.withLock {
                self.model = loaded
                self.loadedURL = url
                self.isLoadingFlag = false
                self.lastLoadError = nil
                self.generation &+= 1
                self.latestSnap = nil
                self.lastSubmitTs = -1e9
                self.hasPendingFrame = false
            }
            print("[SharpDepthM4V2Sidecar] ✅ Loaded \(url.lastPathComponent) (CPU_AND_NE, 0% GPU, ~\(Int((1.0 / minIntervalSec).rounded()))Hz metric depth)")
            return true
        } catch {
            stateLock.withLock {
                self.model = nil
                self.loadedURL = nil
                self.isLoadingFlag = false
                self.lastLoadError = error.localizedDescription
            }
            print("[SharpDepthM4V2Sidecar] ⚠️ Graceful fallback (failed to load \(url.lastPathComponent)): \(error.localizedDescription)")
            return false
        }
    }

    /// Non-blocking async loader invoked at pipeline startup.
    public func loadAsyncIfAvailable(projectDir: String? = nil, explicitURL: URL? = nil) {
        let shouldStart: Bool = stateLock.withLock {
            if model != nil || isLoadingFlag { return false }
            isLoadingFlag = true
            return true
        }
        guard shouldStart else { return }
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            _ = self.loadSyncIfAvailable(projectDir: projectDir, explicitURL: explicitURL)
        }
    }

    /// Clears cached snapshot and pending frames cleanly on session reset.
    public func reset() {
        stateLock.withLock {
            generation &+= 1
            latestSnap = nil
            lastSubmitTs = -1e9
            hasPendingFrame = false
            inferTimestamps.removeAll(keepingCapacity: true)
        }
    }

    /// Non-blocking latest-frame-wins Pure-ANE submission (`~14 Hz` default, staggered via `ANESidecarArbiter` when provided).
    /// Returns `true` when dispatched immediately (or queued when un-arbitrated); returns `false` when
    /// model is unloaded, `perceptionRunning == false`, within rate-limit interval, or another ANE sidecar holds the slot/breathing gap.
    @discardableResult
    public func submitIfDue(rgbArray512x288: MLMultiArray, nowTs: Double) -> Bool {
        if let arbiter {
            // Fast pre-check under stateLock WITHOUT holding stateLock across arbiter acquisition (zero lock inversion!)
            let eligible: Bool = stateLock.withLock {
                guard perceptionAllowedFlag, model != nil, !inFlightFlag else { return false }
                return (nowTs - lastSubmitTs >= minIntervalSec || nowTs < lastSubmitTs)
            }
            guard eligible else { return false }
            guard arbiter.tryAcquire(owner: Self.sidecarVersionTag, nowTs: nowTs) else { return false }

            let claimed: (MLModel, UInt64, MLMultiArray)? = stateLock.withLock {
                guard perceptionAllowedFlag, let m = model, !inFlightFlag, let dst = activeRGBStagingArr else {
                    return nil
                }
                inFlightFlag = true
                lastSubmitTs = nowTs
                hasPendingFrame = false
                return (m, generation, dst)
            }
            guard let (activeModel, gen, dstRGB) = claimed else {
                arbiter.cancelAcquire(owner: Self.sidecarVersionTag)
                return false
            }
            guard Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: dstRGB) else {
                stateLock.withLock { inFlightFlag = false }
                arbiter.cancelAcquire(owner: Self.sidecarVersionTag)
                return false
            }
            dispatchArbitratedInference(model: activeModel, rgbFP16: dstRGB, ts: nowTs, gen: gen, arbiter: arbiter)
            return true
        }

        enum Action {
            case skip
            case dispatchNow(MLModel, UInt64, MLMultiArray)
            case stagePending
        }
        let action: Action = stateLock.withLock {
            guard perceptionAllowedFlag, let m = model else { return .skip }
            if !inFlightFlag {
                if nowTs - lastSubmitTs < minIntervalSec && nowTs >= lastSubmitTs {
                    return .skip
                }
                guard let dst = activeRGBStagingArr else { return .skip }
                inFlightFlag = true
                lastSubmitTs = nowTs
                hasPendingFrame = false
                return .dispatchNow(m, generation, dst)
            }
            // Latest-frame-wins while an ANE prediction is already in flight
            guard let pend = pendingRGBStagingArr,
                  Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: pend) else {
                return .skip
            }
            hasPendingFrame = true
            pendingTs = nowTs
            return .stagePending
        }

        switch action {
        case .skip:
            return false
        case .stagePending:
            return true
        case .dispatchNow(let activeModel, let gen, let dstRGB):
            guard Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: dstRGB) else {
                stateLock.withLock { inFlightFlag = false }
                return false
            }
            dispatchInferenceLoop(model: activeModel, rgbFP16: dstRGB, ts: nowTs, gen: gen)
            return true
        }
    }

    private func dispatchArbitratedInference(
        model: MLModel,
        rgbFP16: MLMultiArray,
        ts: Double,
        gen: UInt64,
        arbiter: ANESidecarArbiter
    ) {
        let submitWall = CFAbsoluteTimeGetCurrent()
        inferenceQueue.async { [weak self] in
            defer {
                let elapsedSec = max(0.0, CFAbsoluteTimeGetCurrent() - submitWall)
                self?.stateLock.withLock {
                    self?.inFlightFlag = false
                    self?.hasPendingFrame = false
                }
                arbiter.release(owner: Self.sidecarVersionTag, nowTs: ts + elapsedSec)
            }
            guard let self else { return }
            let snap = Self.runSinglePrediction(model: model, rgbFP16: rgbFP16, timestamp: ts)
            let wallDone = Date().timeIntervalSinceReferenceDate
            let cb: ((Double) -> Void)? = self.stateLock.withLock {
                if let snap {
                    if self.generation == gen && self.perceptionAllowedFlag {
                        self.latestSnap = snap
                    }
                    self.inferTimestamps.append(wallDone)
                    let cutoff = wallDone - 1.0
                    if let firstKeep = self.inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                        self.inferTimestamps.removeFirst(firstKeep)
                    }
                    return self.onInferenceCompleteCallback
                }
                return nil
            }
            if let snap, let cb {
                cb(snap.latencyMs)
            }
        }
    }

    private func dispatchInferenceLoop(model: MLModel, rgbFP16: MLMultiArray, ts: Double, gen: UInt64) {
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            var curModel = model
            var curRGB = rgbFP16
            var curTs = ts
            var curGen = gen

            while true {
                let snap = Self.runSinglePrediction(model: curModel, rgbFP16: curRGB, timestamp: curTs)
                let wallDone = Date().timeIntervalSinceReferenceDate
                let cb: ((Double) -> Void)? = self.stateLock.withLock {
                    if let snap {
                        if self.generation == curGen && self.perceptionAllowedFlag {
                            self.latestSnap = snap
                        }
                        self.inferTimestamps.append(wallDone)
                        let cutoff = wallDone - 1.0
                        if let firstKeep = self.inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                            self.inferTimestamps.removeFirst(firstKeep)
                        }
                        return self.onInferenceCompleteCallback
                    }
                    return nil
                }
                if let snap, let cb {
                    cb(snap.latencyMs)
                }

                // Latest-frame-wins drain: if a newer frame arrived while we were running on ANE, immediately process it!
                let nextJob: (MLModel, MLMultiArray, Double, UInt64)? = self.stateLock.withLock {
                    guard self.perceptionAllowedFlag,
                          self.hasPendingFrame,
                          let m = self.model,
                          let pend = self.pendingRGBStagingArr,
                          (self.pendingTs - self.lastSubmitTs >= self.minIntervalSec || self.pendingTs < self.lastSubmitTs) else {
                        self.inFlightFlag = false
                        self.hasPendingFrame = false
                        return nil
                    }
                    // Swap active & pending buffers under lock so caller can immediately stage next frame into the old active buffer!
                    let oldActive = self.activeRGBStagingArr
                    self.activeRGBStagingArr = pend
                    self.pendingRGBStagingArr = oldActive
                    self.hasPendingFrame = false
                    self.lastSubmitTs = self.pendingTs
                    return (m, pend, self.pendingTs, self.generation)
                }
                if let (nm, nrgb, nts, ngen) = nextJob {
                    curModel = nm
                    curRGB = nrgb
                    curTs = nts
                    curGen = ngen
                    continue
                }
                break
            }
        }
    }

    /// Synchronous Pure-ANE prediction for deterministic unit tests and latency benchmarks.
    public func inferSync(rgbArray512x288: MLMultiArray, nowTs: Double = Date().timeIntervalSinceReferenceDate) -> SharpDepthM4V2Snapshot? {
        let activeJob: (MLModel, UInt64)? = stateLock.withLock {
            guard let m = model else { return nil }
            return (m, generation)
        }
        guard let (m, gen) = activeJob else { return nil }
        return inferenceQueue.sync {
            guard let dstRGB = activeRGBStagingArr,
                  Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: dstRGB) else {
                return nil
            }
            let snap = Self.runSinglePrediction(model: m, rgbFP16: dstRGB, timestamp: nowTs)
            if let snap {
                let wallDone = Date().timeIntervalSinceReferenceDate
                stateLock.withLock {
                    if self.generation == gen {
                        self.latestSnap = snap
                    }
                    self.inferTimestamps.append(wallDone)
                }
            }
            return snap
        }
    }

    /// Waits for any in-flight async ANE inference to complete (deterministic tests only).
    public func waitUntilIdle() {
        inferenceQueue.sync {}
    }

    // MARK: - Core Pure-ANE Prediction & Confidence-Aware 2×2 Downsample

    private static func runSinglePrediction(model: MLModel, rgbFP16: MLMultiArray, timestamp: Double) -> SharpDepthM4V2Snapshot? {
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: rgbFP16)
        ]) else {
            return nil
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let output = try? model.prediction(from: provider) else {
            return nil
        }
        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        guard let depthArr = output.featureValue(for: "depth_m")?.multiArrayValue,
              let confArr = output.featureValue(for: "confidence")?.multiArrayValue else {
            return nil
        }
        let dispArr = output.featureValue(for: "disp_compat")?.multiArrayValue
        return downsampleAndPack(
            depthArr: depthArr,
            confArr: confArr,
            dispCompatArr: dispArr,
            latencyMs: latencyMs,
            timestamp: timestamp
        )
    }

    /// Downsamples `288×512` FP16/FP32 `depth_m` + `confidence` -> `144×256` metric arrays with confidence-aware
    /// flying-pixel protection, computes `validRatio(conf >= 0.40)` and dark-scene adaptive `appliedConfThresh`.
    public static func downsampleAndPack(
        depthArr: MLMultiArray,
        confArr: MLMultiArray,
        dispCompatArr: MLMultiArray?,
        latencyMs: Double,
        timestamp: Double
    ) -> SharpDepthM4V2Snapshot {
        var depth144 = [Float](repeating: zMaxM, count: outPixels)
        var conf144 = [Float](repeating: 0.0, count: outPixels)
        var disp144 = [Float](repeating: dispCompatMinVal, count: outPixels)
        var allFinite = true

        let dShape = depthArr.shape.map(\.intValue)
        let dH = dShape.count >= 4 ? dShape[2] : (dShape.count >= 2 ? dShape[dShape.count - 2] : 0)
        let dW = dShape.count >= 4 ? dShape[3] : (dShape.count >= 1 ? dShape[dShape.count - 1] : 0)
        let dSH = depthArr.strides.count >= 2 ? depthArr.strides[depthArr.strides.count - 2].intValue : dW
        let dSW = depthArr.strides.count >= 1 ? depthArr.strides[depthArr.strides.count - 1].intValue : 1

        let cSH = confArr.strides.count >= 2 ? confArr.strides[confArr.strides.count - 2].intValue : dW
        let cSW = confArr.strides.count >= 1 ? confArr.strides[confArr.strides.count - 1].intValue : 1

        let dIsFP16 = (depthArr.dataType == .float16)
        let cIsFP16 = (confArr.dataType == .float16)
        let dPtr16 = depthArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let dPtr32 = depthArr.dataPointer.assumingMemoryBound(to: Float.self)
        let cPtr16 = confArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let cPtr32 = confArr.dataPointer.assumingMemoryBound(to: Float.self)

        @inline(__always)
        func readDepth(_ r: Int, _ c: Int) -> Float {
            let off = r * dSH + c * dSW
            return dIsFP16 ? Float(dPtr16[off]) : dPtr32[off]
        }

        @inline(__always)
        func readConf(_ r: Int, _ c: Int) -> Float {
            let off = r * cSH + c * cSW
            return cIsFP16 ? Float(cPtr16[off]) : cPtr32[off]
        }

        var valid40Count = 0
        var totalSamples = 0

        if dH == imgH && dW == imgW {
            totalSamples = imgH * imgW
            depth144.withUnsafeMutableBufferPointer { dOut in
                conf144.withUnsafeMutableBufferPointer { cOut in
                    guard let dDst = dOut.baseAddress, let cDst = cOut.baseAddress else { return }
                    for r in 0..<outH {
                        let r0 = r &<< 1
                        let r1 = r0 &+ 1
                        let rowBase = r * outW
                        for c in 0..<outW {
                            let c0 = c &<< 1
                            let c1 = c0 &+ 1

                            let z00 = readDepth(r0, c0); let z01 = readDepth(r0, c1)
                            let z10 = readDepth(r1, c0); let z11 = readDepth(r1, c1)
                            let k00 = readConf(r0, c0);  let k01 = readConf(r0, c1)
                            let k10 = readConf(r1, c0);  let k11 = readConf(r1, c1)

                            if !z00.isFinite || !z01.isFinite || !z10.isFinite || !z11.isFinite
                                || !k00.isFinite || !k01.isFinite || !k10.isFinite || !k11.isFinite {
                                allFinite = false
                            }

                            let ck00 = k00.isFinite ? max(Float(0.0), min(Float(1.0), k00)) : 0.0
                            let ck01 = k01.isFinite ? max(Float(0.0), min(Float(1.0), k01)) : 0.0
                            let ck10 = k10.isFinite ? max(Float(0.0), min(Float(1.0), k10)) : 0.0
                            let ck11 = k11.isFinite ? max(Float(0.0), min(Float(1.0), k11)) : 0.0

                            if ck00 >= defaultConfThresh { valid40Count &+= 1 }
                            if ck01 >= defaultConfThresh { valid40Count &+= 1 }
                            if ck10 >= defaultConfThresh { valid40Count &+= 1 }
                            if ck11 >= defaultConfThresh { valid40Count &+= 1 }

                            let cz00 = z00.isFinite ? max(zMinM, min(zMaxM, z00)) : zMaxM
                            let cz01 = z01.isFinite ? max(zMinM, min(zMaxM, z01)) : zMaxM
                            let cz10 = z10.isFinite ? max(zMinM, min(zMaxM, z10)) : zMaxM
                            let cz11 = z11.isFinite ? max(zMinM, min(zMaxM, z11)) : zMaxM

                            // Confidence-weighted 2x2 metric downsample: rejects bimodal flying subpixels while preserving sharp pillars!
                            let wSum = ck00 + ck01 + ck10 + ck11
                            let zMean: Float = (wSum > 0.05)
                                ? ((cz00 * ck00 + cz01 * ck01 + cz10 * ck10 + cz11 * ck11) / wSum)
                                : (0.25 * (cz00 + cz01 + cz10 + cz11))
                            let cMean: Float = 0.25 * wSum

                            let p = rowBase + c
                            dDst[p] = max(zMinM, min(zMaxM, zMean))
                            cDst[p] = cMean
                        }
                    }
                }
            }
        } else if dH == outH && dW == outW {
            totalSamples = outPixels
            for r in 0..<outH {
                let rowBase = r * outW
                for c in 0..<outW {
                    let z = readDepth(r, c)
                    let k = readConf(r, c)
                    if !z.isFinite || !k.isFinite { allFinite = false }
                    let ck = k.isFinite ? max(Float(0.0), min(Float(1.0), k)) : 0.0
                    let cz = z.isFinite ? max(zMinM, min(zMaxM, z)) : zMaxM
                    if ck >= defaultConfThresh { valid40Count &+= 1 }
                    depth144[rowBase + c] = cz
                    conf144[rowBase + c] = ck
                }
            }
        } else {
            allFinite = false
        }

        // Read `disp_compat [1, 1, 144, 256]` directly if present, else compute exact formula `4.5 / clamp(z, 4.5, 80.0)`.
        if let dispArr = dispCompatArr,
           dispArr.shape.count >= 4,
           dispArr.shape[2].intValue == outH,
           dispArr.shape[3].intValue == outW {
            let sH = dispArr.strides[2].intValue
            let sW = dispArr.strides[3].intValue
            let isFP16 = (dispArr.dataType == .float16)
            let p16 = dispArr.dataPointer.assumingMemoryBound(to: Float16.self)
            let p32 = dispArr.dataPointer.assumingMemoryBound(to: Float.self)
            disp144.withUnsafeMutableBufferPointer { dstBuf in
                guard let dst = dstBuf.baseAddress else { return }
                for r in 0..<outH {
                    let rOff = r * sH
                    let rowBase = r * outW
                    for c in 0..<outW {
                        let v = isFP16 ? Float(p16[rOff + c * sW]) : p32[rOff + c * sW]
                        if !v.isFinite { allFinite = false }
                        dst[rowBase + c] = v.isFinite ? max(dispCompatMinVal, min(Float(1.0), v)) : dispCompatMinVal
                    }
                }
            }
        } else {
            for i in 0..<outPixels {
                let z = max(dispCompatMinZ, min(zMaxM, depth144[i]))
                disp144[i] = max(dispCompatMinVal, min(Float(1.0), dispCompatKRef / z))
            }
        }

        let validRatio = totalSamples > 0 ? (Double(valid40Count) / Double(totalSamples)) : 0.0
        let appliedThresh = resolveAdaptiveConfThresh(validRatioAt040: validRatio)

        return SharpDepthM4V2Snapshot(
            depthM144x256: depth144,
            confidence144x256: conf144,
            dispCompat144x256: disp144,
            validRatio: validRatio,
            appliedConfThresh: appliedThresh,
            latencyMs: latencyMs,
            timestamp: timestamp,
            allFinite: allFinite
        )
    }

    // MARK: - Fast Strided-Safe RGB Tensor Copy (`[1, 3, 288, 512]` -> Private FP16 Staging)

    private static func copyRGBMultiArray(from src: MLMultiArray, toFP16 dst: MLMultiArray) -> Bool {
        guard src.shape.count >= 4,
              src.shape[1].intValue == 3,
              src.shape[2].intValue == imgH,
              src.shape[3].intValue == imgW,
              dst.shape.count >= 4,
              dst.dataType == .float16 else { return false }

        let sC = src.strides[1].intValue
        let sH = src.strides[2].intValue
        let sW = src.strides[3].intValue
        let dC = dst.strides[1].intValue
        let dH = dst.strides[2].intValue
        let dW = dst.strides[3].intValue

        if src.dataType == .float16
            && sW == 1 && sH == imgW && sC == imgPlaneSize
            && dW == 1 && dH == imgW && dC == imgPlaneSize {
            memcpy(dst.dataPointer, src.dataPointer, imgElemCount * MemoryLayout<Float16>.stride)
            return true
        }

        let dstPtr = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        if src.dataType == .float16 {
            let srcPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<3 {
                let scOff = c * sC
                let dcOff = c * dC
                for r in 0..<imgH {
                    let srOff = scOff + r * sH
                    let drOff = dcOff + r * dH
                    for col in 0..<imgW {
                        dstPtr[drOff + col * dW] = srcPtr[srOff + col * sW]
                    }
                }
            }
            return true
        } else if src.dataType == .float32 {
            let srcPtr = src.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<3 {
                let scOff = c * sC
                let dcOff = c * dC
                for r in 0..<imgH {
                    let srOff = scOff + r * sH
                    let drOff = dcOff + r * dH
                    for col in 0..<imgW {
                        dstPtr[drOff + col * dW] = Float16(srcPtr[srOff + col * sW])
                    }
                }
            }
            return true
        }
        return false
    }
}
