import CoreGraphics
import CoreVideo
import Foundation

// MARK: - Phase 1: Lightweight OC-SORT / ByteTrack Multi-Object Tracker

/// A tracked scene object emitted by `OCSortTracker` with stable ID, velocity, and monocular TTC.
public struct LightweightTrack: Sendable, Codable, Equatable {
    public let trackId: Int
    public let label: String
    /// Top-left normalized bounding box in [0, 1].
    public let box: CGRect
    /// Center X velocity in normalized screen units per second.
    public let vx: Double
    /// Center Y velocity in normalized screen units per second.
    public let vy: Double
    public let confidence: Double
    public let age: Int
    public let hits: Int
    public let timeSinceUpdate: Int
    public let ttcSeconds: Double?

    public init(
        trackId: Int,
        label: String,
        box: CGRect,
        vx: Double,
        vy: Double,
        confidence: Double,
        age: Int,
        hits: Int,
        timeSinceUpdate: Int,
        ttcSeconds: Double?
    ) {
        self.trackId = trackId
        self.label = label
        self.box = box
        self.vx = vx
        self.vy = vy
        self.confidence = confidence
        self.age = age
        self.hits = hits
        self.timeSinceUpdate = timeSinceUpdate
        self.ttcSeconds = ttcSeconds
    }

    public func toDictionary() -> [String: Any] {
        var dict: [String: Any] = [
            "trackId": trackId,
            "label": label,
            "x": Double(box.origin.x),
            "y": Double(box.origin.y),
            "w": Double(box.size.width),
            "h": Double(box.size.height),
            "vx": vx,
            "vy": vy,
            "confidence": confidence,
            "age": age,
            "hits": hits,
            "timeSinceUpdate": timeSinceUpdate
        ]
        if let ttcSeconds {
            dict["ttcSeconds"] = ttcSeconds
        }
        return dict
    }
}

/// Pure-Swift constant-velocity multi-object tracker combining ByteTrack's two-stage
/// confidence IoU matching with OC-SORT observation-direction consistency bonus.
/// Target runtime: < 1.0 ms per frame with zero external dependencies.
public final class OCSortTracker: @unchecked Sendable {
    private struct InternalTrack {
        let trackId: Int
        var label: String
        // Constant-velocity state (cx, cy, w, h, vx, vy) in normalized [0, 1] coordinates.
        var cx: Double
        var cy: Double
        var w: Double
        var h: Double
        var vx: Double
        var vy: Double
        var confidence: Double
        var age: Int
        var hits: Int
        var timeSinceUpdate: Int
        var lastObservedCenter: CGPoint
        var previousObservedCenter: CGPoint?
        var obsVelX: Double
        var obsVelY: Double
        var smoothedScaleGrowth: Double
        var ttcSeconds: Double?

        var box: CGRect {
            let x = max(0.0, min(1.0, cx - w * 0.5))
            let y = max(0.0, min(1.0, cy - h * 0.5))
            let cw = max(0.001, min(1.0 - x, w))
            let ch = max(0.001, min(1.0 - y, h))
            return CGRect(x: x, y: y, width: cw, height: ch)
        }

        var predictedBox: CGRect {
            box
        }

        mutating func predict(dt: Double, camShiftX: Double = 0.0) {
            let clampedDt = max(0.001, min(0.25, dt))
            // Apply camera yaw optical shift + object motion so 30 FPS boxes stay glued to moving scene!
            cx = max(-0.08, min(1.08, cx + camShiftX + vx * clampedDt))
            cy = max(0.0, min(1.0, cy + vy * clampedDt))
            // Dampen velocity gently during coasting frames to prevent runaway drift
            if timeSinceUpdate > 0 {
                vx *= 0.85
                vy *= 0.85
            }
            age += 1
            timeSinceUpdate += 1
        }

        mutating func update(with det: DetectedSceneObject, dt: Double) {
            let clampedDt = max(0.001, min(0.25, dt))
            let detCx = det.x + det.w * 0.5
            let detCy = det.y + det.h * 0.5
            let detW = max(0.001, det.w)
            let detH = max(0.001, det.h)

            let prevScale = max(0.0001, sqrt(max(0.000001, w * h)))
            let newScale = max(0.0001, sqrt(max(0.000001, detW * detH)))

            let elapsedFrames = max(1, timeSinceUpdate)
            let effDt = clampedDt * Double(elapsedFrames)

            // Observation-centric velocity from actual detections (OC-SORT VDC).
            let rawObsVx = (detCx - Double(lastObservedCenter.x)) / effDt
            let rawObsVy = (detCy - Double(lastObservedCenter.y)) / effDt
            obsVelX = obsVelX * 0.35 + rawObsVx * 0.65
            obsVelY = obsVelY * 0.35 + rawObsVy * 0.65
            previousObservedCenter = lastObservedCenter
            lastObservedCenter = CGPoint(x: detCx, y: detCy)

            // Alpha-beta filter update for constant-velocity state.
            let alpha = 0.68
            let beta = 0.35
            let rx = detCx - cx
            let ry = detCy - cy
            cx = max(0.0, min(1.0, cx + alpha * rx))
            cy = max(0.0, min(1.0, cy + alpha * ry))
            vx = vx * (1.0 - beta) + rawObsVx * beta
            vy = vy * (1.0 - beta) + rawObsVy * beta
            w = w * 0.35 + detW * 0.65
            h = h * 0.35 + detH * 0.65

            // Monocular TTC from apparent bounding-box scale expansion rate: TTC = scale / (dScale/dt).
            let scaleGrowthRate = (newScale - prevScale) / (prevScale * effDt)
            smoothedScaleGrowth = smoothedScaleGrowth * 0.45 + scaleGrowthRate * 0.55
            if smoothedScaleGrowth > 0.08 && newScale > 0.04 {
                ttcSeconds = min(15.0, max(0.05, 1.0 / smoothedScaleGrowth))
            } else {
                ttcSeconds = nil
            }

            label = det.label
            confidence = det.confidence
            hits += 1
            timeSinceUpdate = 0
        }

        func toPublic() -> LightweightTrack {
            LightweightTrack(
                trackId: trackId,
                label: label,
                box: box,
                vx: vx,
                vy: vy,
                confidence: confidence,
                age: age,
                hits: hits,
                timeSinceUpdate: timeSinceUpdate,
                ttcSeconds: ttcSeconds
            )
        }
    }

    private let lock = NSLock()
    private var tracks: [InternalTrack] = []
    private var nextTrackId: Int = 1

    public let highScoreThreshold: Double
    public let lowScoreThreshold: Double
    public let iouThresholdStage1: Double
    public let iouThresholdStage2: Double
    public let maxAge: Int
    public let directionBonusWeight: Double

    public init(
        highScoreThreshold: Double = 0.45,
        lowScoreThreshold: Double = 0.15,
        iouThresholdStage1: Double = 0.22,
        iouThresholdStage2: Double = 0.18,
        maxAge: Int = 12,
        directionBonusWeight: Double = 0.16
    ) {
        self.highScoreThreshold = highScoreThreshold
        self.lowScoreThreshold = lowScoreThreshold
        self.iouThresholdStage1 = iouThresholdStage1
        self.iouThresholdStage2 = iouThresholdStage2
        self.maxAge = max(1, maxAge)
        self.directionBonusWeight = directionBonusWeight
    }

    public func reset() {
        lock.withLock {
            tracks.removeAll(keepingCapacity: true)
            nextTrackId = 1
        }
    }

    /// Updates tracker with current frame detections + optional horizontal camera optical shift (`camShiftX`)
    /// and returns 30+ FPS smoothly locked tracks (coasting confirmed tracks for up to 6 missed frames with zero flicker!).
    public func update(detections: [DetectedSceneObject], dt: Double, camShiftX: Double = 0.0) -> [LightweightTrack] {
        let clampedDt = max(0.001, min(0.25, dt.isFinite ? dt : (1.0 / 30.0)))

        return lock.withLock {
            // 1. Predict all existing tracks forward by dt + camera pan shift.
            for i in tracks.indices {
                tracks[i].predict(dt: clampedDt, camShiftX: camShiftX)
            }

            // 2. Partition detections into ByteTrack high / low confidence tiers.
            var highIndices: [Int] = []
            var lowIndices: [Int] = []
            highIndices.reserveCapacity(detections.count)
            for (idx, det) in detections.enumerated() {
                if det.confidence >= highScoreThreshold {
                    highIndices.append(idx)
                } else if det.confidence >= lowScoreThreshold {
                    lowIndices.append(idx)
                }
            }

            var matchedTrackIndices = Set<Int>()
            var matchedDetIndices = Set<Int>()

            // 3. Stage 1: High-confidence detections matched using IoU + OC-SORT direction consistency bonus.
            let stage1Matches = matchGreedy(
                trackIndices: Array(tracks.indices),
                detIndices: highIndices,
                detections: detections,
                minIoU: iouThresholdStage1,
                useDirectionBonus: true
            )
            for (ti, di) in stage1Matches {
                tracks[ti].update(with: detections[di], dt: clampedDt)
                matchedTrackIndices.insert(ti)
                matchedDetIndices.insert(di)
            }

            // 4. Stage 2: Remaining unmatched tracks matched against low-confidence detections (ByteTrack).
            let remainingTracks = tracks.indices.filter { !matchedTrackIndices.contains($0) }
            if !remainingTracks.isEmpty && !lowIndices.isEmpty {
                let stage2Matches = matchGreedy(
                    trackIndices: remainingTracks,
                    detIndices: lowIndices,
                    detections: detections,
                    minIoU: iouThresholdStage2,
                    useDirectionBonus: false
                )
                for (ti, di) in stage2Matches {
                    tracks[ti].update(with: detections[di], dt: clampedDt)
                    matchedTrackIndices.insert(ti)
                    matchedDetIndices.insert(di)
                }
            }

            // 5. Spawn new tracks for unmatched high-confidence detections.
            for di in highIndices where !matchedDetIndices.contains(di) {
                let det = detections[di]
                let cx = det.x + det.w * 0.5
                let cy = det.y + det.h * 0.5
                let newTrack = InternalTrack(
                    trackId: nextTrackId,
                    label: det.label,
                    cx: cx,
                    cy: cy,
                    w: max(0.001, det.w),
                    h: max(0.001, det.h),
                    vx: 0.0,
                    vy: 0.0,
                    confidence: det.confidence,
                    age: 1,
                    hits: 1,
                    timeSinceUpdate: 0,
                    lastObservedCenter: CGPoint(x: cx, y: cy),
                    previousObservedCenter: nil,
                    obsVelX: 0.0,
                    obsVelY: 0.0,
                    smoothedScaleGrowth: 0.0,
                    ttcSeconds: nil
                )
                nextTrackId += 1
                tracks.append(newTrack)
            }

            // 6. Prune stale tracks beyond maxAge or panned completely off-screen.
            tracks.removeAll { $0.timeSinceUpdate > maxAge || $0.cx < -0.02 || $0.cx > 1.02 }

            // 7. Return live tracks + confirmed coasting tracks (up to 6 frames ~0.20s @ 30fps) for rock-solid locked boxes!
            return tracks
                .filter { $0.timeSinceUpdate == 0 || ($0.hits >= 2 && $0.timeSinceUpdate <= 6) }
                .map { $0.toPublic() }
        }
    }

    private func matchGreedy(
        trackIndices: [Int],
        detIndices: [Int],
        detections: [DetectedSceneObject],
        minIoU: Double,
        useDirectionBonus: Bool
    ) -> [(Int, Int)] {
        guard !trackIndices.isEmpty, !detIndices.isEmpty else { return [] }

        struct Candidate {
            let trackIdx: Int
            let detIdx: Int
            let score: Double
        }

        var candidates: [Candidate] = []
        candidates.reserveCapacity(min(trackIndices.count * detIndices.count, 64))

        for ti in trackIndices {
            let track = tracks[ti]
            let predBox = track.predictedBox
            for di in detIndices {
                let det = detections[di]
                // Require matching class category (exact label or both vehicles).
                guard isCompatibleLabel(track.label, det.label) else { continue }
                let detBox = CGRect(x: det.x, y: det.y, width: det.w, height: det.h)
                let iou = Self.computeIoU(predBox, detBox)
                guard iou >= minIoU else { continue }

                var score = iou
                if useDirectionBonus {
                    score += directionConsistencyBonus(track: track, det: det)
                }
                candidates.append(Candidate(trackIdx: ti, detIdx: di, score: score))
            }
        }

        candidates.sort { $0.score > $1.score }
        var usedTracks = Set<Int>()
        var usedDets = Set<Int>()
        var matches: [(Int, Int)] = []
        for cand in candidates {
            if usedTracks.contains(cand.trackIdx) || usedDets.contains(cand.detIdx) {
                continue
            }
            usedTracks.insert(cand.trackIdx)
            usedDets.insert(cand.detIdx)
            matches.append((cand.trackIdx, cand.detIdx))
        }
        return matches
    }

    private func directionConsistencyBonus(track: InternalTrack, det: DetectedSceneObject) -> Double {
        let obsSpeed = hypot(track.obsVelX, track.obsVelY)
        guard track.hits >= 2, obsSpeed > 0.015 else { return 0.0 }

        let detCx = det.x + det.w * 0.5
        let detCy = det.y + det.h * 0.5
        let dx = detCx - Double(track.lastObservedCenter.x)
        let dy = detCy - Double(track.lastObservedCenter.y)
        let candDist = hypot(dx, dy)
        guard candDist > 0.002 else { return 0.0 }

        let cosine = (track.obsVelX * dx + track.obsVelY * dy) / (obsSpeed * candDist)
        let confidenceScale = min(1.0, obsSpeed / 0.25)
        return cosine * directionBonusWeight * confidenceScale
    }

    private func isCompatibleLabel(_ a: String, _ b: String) -> Bool {
        if a.caseInsensitiveCompare(b) == .orderedSame { return true }
        let vehicles: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle", "boat"]
        return vehicles.contains(a.lowercased()) && vehicles.contains(b.lowercased())
    }

    @inline(__always)
    public static func computeIoU(_ a: CGRect, _ b: CGRect) -> Double {
        let ix1 = max(a.minX, b.minX)
        let iy1 = max(a.minY, b.minY)
        let ix2 = min(a.maxX, b.maxX)
        let iy2 = min(a.maxY, b.maxY)
        let iw = max(0.0, ix2 - ix1)
        let ih = max(0.0, iy2 - iy1)
        let inter = Double(iw * ih)
        if inter <= 0.0 { return 0.0 }
        let areaA = Double(max(0.0, a.width) * max(0.0, a.height))
        let areaB = Double(max(0.0, b.width) * max(0.0, b.height))
        let union = areaA + areaB - inter
        return union > 0.0 ? (inter / union) : 0.0
    }

    public static func runSelfTest() -> [String: Any] {
        let tracker = OCSortTracker()
        let dt = 1.0 / 30.0

        func makeDet(x: Double, y: Double, w: Double = 0.12, h: Double = 0.12, conf: Double = 0.85) -> DetectedSceneObject {
            DetectedSceneObject(
                label: "car",
                confidence: conf,
                x: x,
                y: y,
                w: w,
                h: h,
                zone: "C",
                distanceTag: "MID",
                depthOpenPct: 50
            )
        }

        let f1 = tracker.update(detections: [makeDet(x: 0.40, y: 0.40)], dt: dt)
        let initialId = f1.first?.trackId ?? -1
        _ = tracker.update(detections: [makeDet(x: 0.41, y: 0.40)], dt: dt)
        // 3 frames of occlusion
        _ = tracker.update(detections: [], dt: dt)
        _ = tracker.update(detections: [], dt: dt)
        _ = tracker.update(detections: [], dt: dt)
        // Reappear with small forward shift
        let f6 = tracker.update(detections: [makeDet(x: 0.44, y: 0.40)], dt: dt)
        let reappearedId = f6.first?.trackId ?? -2

        let occlusionPassed = (initialId > 0 && initialId == reappearedId)
        return [
            "passed": occlusionPassed,
            "initialTrackId": initialId,
            "reappearedTrackId": reappearedId,
            "reappearedHits": f6.first?.hits ?? 0
        ]
    }
}

// MARK: - Phase 2: Sparse Optical Flow, FOE, Flow TTC & Camera Alignment Gate

/// Camera alignment and non-YOLO radial expansion TTC state.
public struct CameraAlignmentState: Sendable, Codable, Equatable {
    /// Focus of Expansion X coordinate normalized to [0, 1] (ideal straight ahead = 0.5).
    public let foeX: Double
    /// Optical flow alignment score in [0, 1].
    public let flowAlignment: Double
    /// Ego-vehicle bounding-box horizontal alignment score in [0, 1].
    public let carBoxAlignment: Double
    /// Monocular Time-To-Collision from radial expansion in center ROI (walls, poles, guardrails).
    public let flowTTCSeconds: Double?
    /// EMA-smoothed overall camera alignment confidence in [0, 1].
    public let cameraAlignment: Double
    /// Hysteresis-gated trust factor for DepthAnythingV2 steering:
    /// `< 0.50 => 0.0`, `>= 0.70 => cameraAlignment`, linear ramp in `0.50...0.70`.
    public let depthTrust: Double
    /// True when driving forward with neutral right stick and alignment remains low.
    public let needsRecenter: Bool
    /// Concise Traditional Chinese status summary for HUD/telemetry.
    public let summaryZh: String

    public init(
        foeX: Double,
        flowAlignment: Double,
        carBoxAlignment: Double,
        flowTTCSeconds: Double?,
        cameraAlignment: Double,
        depthTrust: Double,
        needsRecenter: Bool,
        summaryZh: String
    ) {
        self.foeX = foeX
        self.flowAlignment = flowAlignment
        self.carBoxAlignment = carBoxAlignment
        self.flowTTCSeconds = flowTTCSeconds
        self.cameraAlignment = cameraAlignment
        self.depthTrust = depthTrust
        self.needsRecenter = needsRecenter
        self.summaryZh = summaryZh
    }

    public static let neutral = CameraAlignmentState(
        foeX: 0.5,
        flowAlignment: 0.75,
        carBoxAlignment: 0.75,
        flowTTCSeconds: nil,
        cameraAlignment: 0.75,
        depthTrust: 0.75,
        needsRecenter: false,
        summaryZh: "視角校準待命中"
    )

    /// Hysteresis gate mapping `cameraAlignment` to `depthTrust`.
    @inline(__always)
    public static func computeDepthTrust(cameraAlignment: Double) -> Double {
        if cameraAlignment < 0.50 { return 0.0 }
        if cameraAlignment >= 0.70 { return min(1.0, cameraAlignment) }
        let ratio = (cameraAlignment - 0.50) / 0.20
        return ratio * 0.70
    }

    public func toDictionary() -> [String: Any] {
        var dict: [String: Any] = [
            "foeX": foeX,
            "flowAlignment": flowAlignment,
            "carBoxAlignment": carBoxAlignment,
            "cameraAlignment": cameraAlignment,
            "depthTrust": depthTrust,
            "needsRecenter": needsRecenter,
            "summaryZh": summaryZh
        ]
        if let flowTTCSeconds {
            dict["flowTTCSeconds"] = flowTTCSeconds
        }
        return dict
    }
}

/// Pure-Swift sparse block-matching optical flow analyzer operating on a downsampled luma grid (default 64x36).
/// Computes Focus of Expansion (FOE), radial expansion TTC, camera alignment, and Depth trust gate in < 2 ms CPU.
public final class SparseOpticalFlowAnalyzer: @unchecked Sendable {
    private let lock = NSLock()
    private let targetWidth: Int
    private let targetHeight: Int
    private var prevLuma: [UInt8] = []
    private var prevWidth: Int = 0
    private var prevHeight: Int = 0
    private var smoothedAlignment: Double?
    private var smoothedFoeX: Double = 0.5
    private var rightStickCooldownSec: Double = 0.0
    private var lowAlignmentDurationSec: Double = 0.0

    public init(targetWidth: Int = 64, targetHeight: Int = 36) {
        self.targetWidth = max(32, targetWidth)
        self.targetHeight = max(18, targetHeight)
    }

    public func reset() {
        lock.withLock {
            prevLuma.removeAll(keepingCapacity: true)
            prevWidth = 0
            prevHeight = 0
            smoothedAlignment = nil
            smoothedFoeX = 0.5
            rightStickCooldownSec = 0.0
            lowAlignmentDurationSec = 0.0
        }
    }

    /// Analyze a `CVPixelBuffer` (32BGRA or 32RGBA) by downsampling directly to a tiny luma grid.
    public func analyze(
        pixelBuffer: CVPixelBuffer,
        dt: Double,
        egoVehicleCenterX: Double?,
        rightStickActive: Bool,
        movingForward: Bool
    ) -> CameraAlignmentState {
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        let isRGBA = (fmt == kCVPixelFormatType_32RGBA)
        guard isBGRA || isRGBA else {
            return .neutral
        }

        let w = targetWidth
        let h = targetHeight
        var grid = [UInt8](repeating: 0, count: w * h)

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        if srcW >= 16, srcH >= 16, let base = CVPixelBufferGetBaseAddress(pixelBuffer) {
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            for gy in 0..<h {
                let sy = (gy * srcH) / h
                let rowOff = sy * bpr
                let outRow = gy * w
                for gx in 0..<w {
                    let sx = (gx * srcW) / w
                    let off = rowOff + sx * 4
                    let r: Int
                    let g: Int
                    let b: Int
                    if isBGRA {
                        b = Int(ptr[off])
                        g = Int(ptr[off + 1])
                        r = Int(ptr[off + 2])
                    } else {
                        r = Int(ptr[off])
                        g = Int(ptr[off + 1])
                        b = Int(ptr[off + 2])
                    }
                    // Fast BT.601 integer luma approximation.
                    grid[outRow + gx] = UInt8((r * 77 + g * 150 + b * 29) >> 8)
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)

        return analyzeGrid(
            luma: grid,
            width: w,
            height: h,
            dt: dt,
            egoVehicleCenterX: egoVehicleCenterX,
            rightStickActive: rightStickActive,
            movingForward: movingForward
        )
    }

    /// Testable entry point operating directly on a row-major 8-bit luma grid.
    public func analyzeGrid(
        luma: [UInt8],
        width: Int,
        height: Int,
        dt: Double,
        egoVehicleCenterX: Double?,
        rightStickActive: Bool,
        movingForward: Bool
    ) -> CameraAlignmentState {
        let clampedDt = max(0.005, min(0.25, dt.isFinite ? dt : (1.0 / 30.0)))
        guard width >= 24, height >= 16, luma.count >= width * height else {
            return .neutral
        }

        return lock.withLock {
            // Track right-stick cooldown so manual camera whips suppress depth steering.
            if rightStickActive {
                rightStickCooldownSec = 1.2
            } else {
                rightStickCooldownSec = max(0.0, rightStickCooldownSec - clampedDt)
            }

            let carBoxAlignment: Double
            if let egoX = egoVehicleCenterX {
                carBoxAlignment = max(0.0, min(1.0, 1.0 - abs(egoX - 0.5) / 0.30))
            } else {
                carBoxAlignment = 0.75
            }

            // First frame or resized buffer: seed history and return neutral state.
            if prevWidth != width || prevHeight != height || prevLuma.count != luma.count {
                prevLuma = luma
                prevWidth = width
                prevHeight = height
                let initAlign = smoothedAlignment ?? carBoxAlignment
                let trust = CameraAlignmentState.computeDepthTrust(cameraAlignment: initAlign)
                return CameraAlignmentState(
                    foeX: smoothedFoeX,
                    flowAlignment: initAlign,
                    carBoxAlignment: carBoxAlignment,
                    flowTTCSeconds: nil,
                    cameraAlignment: initAlign,
                    depthTrust: trust,
                    needsRecenter: false,
                    summaryZh: "光流初始化中"
                )
            }

            struct FlowVec {
                let nx: Double
                let ny: Double
                let dxPx: Double
                let dyPx: Double
                let dxNorm: Double
                let dyNorm: Double
            }

            let halfPatch = 2   // 5x5 patch
            let searchRadius = 4 // ±4 px shift
            let stepX = max(5, width / 10)
            let stepY = max(4, height / 7)
            let marginX = halfPatch + searchRadius
            let marginY = halfPatch + searchRadius

            var vectors: [FlowVec] = []
            vectors.reserveCapacity(64)

            if width > marginX * 2 + 1 && height > marginY * 2 + 1 {
                var gy = marginY
                while gy < height - marginY {
                    var gx = marginX
                    while gx < width - marginX {
                        if let (dxPx, dyPx) = matchBlock(
                            prev: prevLuma,
                            curr: luma,
                            width: width,
                            height: height,
                            cx: gx,
                            cy: gy,
                            halfPatch: halfPatch,
                            searchRadius: searchRadius
                        ) {
                            let nx = Double(gx) / Double(max(1, width - 1))
                            let ny = Double(gy) / Double(max(1, height - 1))
                            vectors.append(FlowVec(
                                nx: nx,
                                ny: ny,
                                dxPx: dxPx,
                                dyPx: dyPx,
                                dxNorm: dxPx / Double(width),
                                dyNorm: dyPx / Double(height)
                            ))
                        }
                        gx += stepX
                    }
                    gy += stepY
                }
            }

            // Update previous frame buffer.
            prevLuma = luma

            // Filter to non-trivial motion vectors.
            let moving = vectors.filter { hypot($0.dxPx, $0.dyPx) >= 0.35 }

            var foeX = smoothedFoeX
            var flowAlignment = smoothedAlignment ?? 0.75
            var flowTTCSeconds: Double?

            if moving.count >= 4 {
                // 1. Pan dominance: pure horizontal camera whip gives panDominance ≈ 1.0,
                // symmetric radial expansion gives panDominance ≈ 0.0.
                let sumDx = moving.reduce(0.0) { $0 + $1.dxPx }
                let sumAbsDx = moving.reduce(0.0) { $0 + abs($1.dxPx) }
                let meanDx = sumDx / Double(moving.count)
                let meanAbsDx = sumAbsDx / Double(moving.count)
                let panDominance = abs(meanDx) / max(0.08, meanAbsDx)

                // 2. Radial outward ratio around ideal straight-ahead center (0.5, 0.5).
                var outwardCount = 0
                var radialSum = 0.0
                for v in moving {
                    let rx = v.nx - 0.5
                    let ry = v.ny - 0.5
                    let dot = rx * v.dxNorm + ry * v.dyNorm
                    if dot > 0 { outwardCount += 1 }
                    let rLen = hypot(rx, ry)
                    let fLen = hypot(v.dxNorm, v.dyNorm)
                    if rLen > 0.03 && fLen > 1e-6 {
                        radialSum += dot / (rLen * fLen)
                    }
                }
                let radialCoherence = max(0.0, radialSum / Double(moving.count))
                let outwardRatio = Double(outwardCount) / Double(moving.count)

                // 3. Weighted 2x2 least-squares Focus of Expansion (FOE) intersection.
                // Each flow line through (nx, ny) with tangent (dx, dy) has normal (-dy, dx).
                var sAA = 0.0
                var sAB = 0.0
                var sBB = 0.0
                var sAC = 0.0
                var sBC = 0.0
                for v in moving {
                    let w = hypot(v.dxNorm, v.dyNorm)
                    let a = -v.dyNorm
                    let b = v.dxNorm
                    let c = a * v.nx + b * v.ny
                    sAA += w * a * a
                    sAB += w * a * b
                    sBB += w * b * b
                    sAC += w * a * c
                    sBC += w * b * c
                }
                let det = sAA * sBB - sAB * sAB
                let trace = sAA + sBB
                let isWellConditioned = trace > 1e-9 && (det / (trace * trace)) > 0.04

                if isWellConditioned {
                    let rawFoeX = (sBB * sAC - sAB * sBC) / det
                    foeX = max(0.0, min(1.0, rawFoeX))
                } else if panDominance > 0.65 {
                    // Pure lateral pan: push FOE to extreme side opposite motion.
                    foeX = meanDx >= 0.0 ? 0.0 : 1.0
                } else {
                    foeX = 0.5
                }

                let foeScore = max(0.0, 1.0 - min(1.0, abs(foeX - 0.5) / 0.35))
                let panScore = max(0.0, 1.0 - panDominance * 1.15)
                let radialScore = max(0.0, min(1.0, radialCoherence * 0.75 + outwardRatio * 0.35))

                if panDominance > 0.70 && radialCoherence < 0.30 {
                    // Decisive lateral camera pan / whip.
                    flowAlignment = min(0.28, 0.45 * foeScore + 0.55 * panScore)
                } else {
                    flowAlignment = max(0.0, min(1.0, 0.35 * foeScore + 0.35 * panScore + 0.30 * radialScore))
                }

                // 4. Center-ROI radial expansion TTC (non-YOLO walls, poles, guardrails).
                var expansionRates: [Double] = []
                expansionRates.reserveCapacity(moving.count)
                for v in moving {
                    guard v.nx >= 0.20, v.nx <= 0.80, v.ny >= 0.18, v.ny <= 0.82 else { continue }
                    let rx = v.nx - 0.5
                    let ry = v.ny - 0.5
                    let r2 = rx * rx + ry * ry
                    guard r2 >= 0.0025 else { continue }
                    let dot = rx * v.dxNorm + ry * v.dyNorm
                    if dot > 0 {
                        let rate = dot / (r2 * clampedDt)
                        if rate.isFinite && rate > 0.15 && rate < 30.0 {
                            expansionRates.append(rate)
                        }
                    }
                }
                if expansionRates.count >= 3 && panDominance < 0.65 {
                    expansionRates.sort()
                    let medianRate = expansionRates[expansionRates.count / 2]
                    if medianRate > 0.15 {
                        flowTTCSeconds = min(15.0, max(0.05, 1.0 / medianRate))
                    }
                }
            } else {
                // Stationary / low-motion frame: preserve previous alignment smoothly.
                flowAlignment = smoothedAlignment ?? (movingForward ? 0.65 : 0.75)
                foeX = smoothedFoeX
            }

            // Fuse flow alignment and ego-vehicle bbox alignment.
            let rawCombined: Double
            if egoVehicleCenterX != nil {
                rawCombined = 0.75 * flowAlignment + 0.25 * carBoxAlignment
            } else {
                rawCombined = flowAlignment
            }

            // Suppress alignment during active manual camera movement or brief release cooldown.
            let penalizedCombined: Double
            if rightStickActive {
                penalizedCombined = min(rawCombined, 0.35)
            } else if rightStickCooldownSec > 0.0 {
                let factor = 1.0 - 0.45 * min(1.0, rightStickCooldownSec / 1.2)
                penalizedCombined = rawCombined * factor
            } else {
                penalizedCombined = rawCombined
            }

            // EMA smoothing: react faster to sudden drops (camera whips) than recovery.
            let nextAligned: Double
            if let prev = smoothedAlignment {
                let alpha = penalizedCombined < prev ? 0.55 : 0.35
                nextAligned = prev * (1.0 - alpha) + penalizedCombined * alpha
            } else {
                nextAligned = penalizedCombined
            }
            smoothedAlignment = max(0.0, min(1.0, nextAligned))
            smoothedFoeX = smoothedFoeX * 0.6 + foeX * 0.4

            let finalAlign = smoothedAlignment ?? 0.75
            let depthTrust = CameraAlignmentState.computeDepthTrust(cameraAlignment: finalAlign)

            // Needs recenter check: never press R3, only signal gentle forward auto-follow recovery.
            if movingForward && !rightStickActive && finalAlign < 0.50 {
                lowAlignmentDurationSec += clampedDt
            } else if finalAlign >= 0.60 || !movingForward || rightStickActive {
                lowAlignmentDurationSec = 0.0
            }
            let needsRecenter = lowAlignmentDurationSec >= 1.5

            let summaryZh: String
            if let ttc = flowTTCSeconds, ttc <= 1.2, finalAlign >= 0.60 {
                summaryZh = String(format: "前方膨脹接近 TTC %.1fs (FOE %.2f)", ttc, smoothedFoeX)
            } else if finalAlign < 0.50 {
                summaryZh = String(format: "視角偏移/甩鏡，停用深度轉向 (FOE %.2f)", smoothedFoeX)
            } else if finalAlign < 0.70 {
                summaryZh = String(format: "視角回正中 (信任 %.0f%%, FOE %.2f)", depthTrust * 100, smoothedFoeX)
            } else {
                summaryZh = String(format: "視角對齊正常 (信任 %.0f%%, FOE %.2f)", depthTrust * 100, smoothedFoeX)
            }

            return CameraAlignmentState(
                foeX: smoothedFoeX,
                flowAlignment: flowAlignment,
                carBoxAlignment: carBoxAlignment,
                flowTTCSeconds: flowTTCSeconds,
                cameraAlignment: finalAlign,
                depthTrust: depthTrust,
                needsRecenter: needsRecenter,
                summaryZh: summaryZh
            )
        }
    }

    /// Block-matching SAD search with sub-pixel parabolic refinement.
    private func matchBlock(
        prev: [UInt8],
        curr: [UInt8],
        width: Int,
        height: Int,
        cx: Int,
        cy: Int,
        halfPatch: Int,
        searchRadius: Int
    ) -> (Double, Double)? {
        // Compute patch texture energy so uniform flat areas do not emit noisy vectors.
        var sum = 0
        let count = (halfPatch * 2 + 1) * (halfPatch * 2 + 1)
        for dy in -halfPatch...halfPatch {
            let row = (cy + dy) * width
            for dx in -halfPatch...halfPatch {
                sum += Int(prev[row + cx + dx])
            }
        }
        let mean = sum / count
        var madSum = 0
        for dy in -halfPatch...halfPatch {
            let row = (cy + dy) * width
            for dx in -halfPatch...halfPatch {
                madSum += abs(Int(prev[row + cx + dx]) - mean)
            }
        }
        if Double(madSum) / Double(count) < 2.2 {
            return nil
        }

        let side = searchRadius * 2 + 1
        var bestSAD = Int.max
        var bestDx = 0
        var bestDy = 0
        var zeroSAD = 0

        // Search only valid shifts and keep neighbor SADs via small stack/array for sub-pixel refinement.
        var sadGrid = [Int](repeating: Int.max, count: side * side)
        for sy in -searchRadius...searchRadius {
            for sx in -searchRadius...searchRadius {
                var sad = 0
                var aborted = false
                for py in -halfPatch...halfPatch {
                    let prevRow = (cy + py) * width
                    let currRow = (cy + py + sy) * width
                    for px in -halfPatch...halfPatch {
                        let a = Int(prev[prevRow + cx + px])
                        let b = Int(curr[currRow + cx + px + sx])
                        sad += abs(a - b)
                        if sad >= bestSAD && (sx != 0 || sy != 0) {
                            aborted = true
                            break
                        }
                    }
                    if aborted {
                        break
                    }
                }
                if !aborted {
                    sadGrid[(sy + searchRadius) * side + (sx + searchRadius)] = sad
                    if sx == 0 && sy == 0 {
                        zeroSAD = sad
                    }
                    if sad < bestSAD {
                        bestSAD = sad
                        bestDx = sx
                        bestDy = sy
                    }
                }
            }
        }

        // Reject matches with negligible improvement over zero shift when zero shift is already near-exact.
        if bestDx != 0 || bestDy != 0 {
            if zeroSAD - bestSAD < count * 2 {
                return (0.0, 0.0)
            }
        }

        var fx = Double(bestDx)
        var fy = Double(bestDy)

        // Sub-pixel 1D parabolic refinement when interior neighbor SADs are available.
        let gx = bestDx + searchRadius
        let gy = bestDy + searchRadius
        if gx > 0 && gx < side - 1 {
            let l = sadGrid[gy * side + (gx - 1)]
            let c = bestSAD
            let r = sadGrid[gy * side + (gx + 1)]
            if l < Int.max && r < Int.max {
                let denom = Double(l - 2 * c + r)
                if denom > 1e-3 {
                    fx += max(-0.5, min(0.5, 0.5 * Double(l - r) / denom))
                }
            }
        }
        if gy > 0 && gy < side - 1 {
            let u = sadGrid[(gy - 1) * side + gx]
            let c = bestSAD
            let d = sadGrid[(gy + 1) * side + gx]
            if u < Int.max && d < Int.max {
                let denom = Double(u - 2 * c + d)
                if denom > 1e-3 {
                    fy += max(-0.5, min(0.5, 0.5 * Double(u - d) / denom))
                }
            }
        }

        return (fx, fy)
    }

    // MARK: - Built-in Self-Test Suite

    public static func runSelfTest() -> [String: Any] {
        let trackerResult = OCSortTracker.runSelfTest()
        let trackerPassed = (trackerResult["passed"] as? Bool) ?? false

        let w = 64
        let h = 36
        let dt = 1.0 / 30.0

        // Synthetic textured image helper with deterministic smooth sinusoidal pattern (good block-matching gradients).
        func makeFrame(shiftX: Double, scale: Double) -> [UInt8] {
            var buf = [UInt8](repeating: 0, count: w * h)
            let cx = Double(w) * 0.5
            let cy = Double(h) * 0.5
            for y in 0..<h {
                for x in 0..<w {
                    let sx = ((Double(x) - cx) / scale) + cx - shiftX
                    let sy = ((Double(y) - cy) / scale) + cy
                    let v1 = sin(sx * 0.55) * cos(sy * 0.55)
                    let v2 = sin((sx + sy) * 0.31) * 0.6
                    let v3 = cos((sx - sy * 1.2) * 0.43) * 0.5
                    let norm = (v1 + v2 + v3 + 2.1) / 4.2
                    buf[y * w + x] = UInt8(max(0, min(255, Int(norm * 255.0))))
                }
            }
            return buf
        }

        // Test 2: Pure horizontal pan -> cameraAlignment < 0.5 and depthTrust == 0.0
        let panAnalyzer = SparseOpticalFlowAnalyzer(targetWidth: w, targetHeight: h)
        var panState = CameraAlignmentState.neutral
        for i in 0..<6 {
            let frame = makeFrame(shiftX: Double(i) * 2.0, scale: 1.0)
            panState = panAnalyzer.analyzeGrid(
                luma: frame,
                width: w,
                height: h,
                dt: dt,
                egoVehicleCenterX: nil,
                rightStickActive: false,
                movingForward: true
            )
        }
        let panPassed = (panState.cameraAlignment < 0.5 && panState.depthTrust == 0.0)

        // Test 3: Radial expansion from center -> cameraAlignment >= 0.7 and flowTTCSeconds finite/low
        let radialAnalyzer = SparseOpticalFlowAnalyzer(targetWidth: w, targetHeight: h)
        var radialState = CameraAlignmentState.neutral
        for i in 0..<6 {
            let scale = pow(1.06, Double(i))
            let frame = makeFrame(shiftX: 0.0, scale: scale)
            radialState = radialAnalyzer.analyzeGrid(
                luma: frame,
                width: w,
                height: h,
                dt: dt,
                egoVehicleCenterX: 0.5,
                rightStickActive: false,
                movingForward: true
            )
        }
        let radialTTC = radialState.flowTTCSeconds
        let radialPassed = (
            radialState.cameraAlignment >= 0.7 &&
            radialTTC != nil &&
            radialTTC!.isFinite &&
            radialTTC! <= 3.0
        )

        return [
            "passed": trackerPassed && panPassed && radialPassed,
            "trackerOcclusion": trackerResult,
            "pureHorizontalPan": [
                "passed": panPassed,
                "cameraAlignment": panState.cameraAlignment,
                "depthTrust": panState.depthTrust,
                "foeX": panState.foeX,
                "summaryZh": panState.summaryZh
            ],
            "radialExpansion": [
                "passed": radialPassed,
                "cameraAlignment": radialState.cameraAlignment,
                "depthTrust": radialState.depthTrust,
                "foeX": radialState.foeX,
                "flowTTCSeconds": radialTTC as Any,
                "summaryZh": radialState.summaryZh
            ]
        ]
    }
}
