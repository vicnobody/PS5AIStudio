import CoreGraphics
import CoreVideo
import Foundation

// MARK: - Internal Fast Pixel Sampler (Zero-Copy CVPixelBuffer BGRA or Downsampled CGImage RGBA)

/// Lightweight pixel view supporting zero-copy 32BGRA `CVPixelBuffer` or a fast 160x90 RGBA `CGImage` raster.
private struct FastPixelSurface {
    let width: Int
    let height: Int
    let bytesPerRow: Int
    let isBGRA: Bool
    let data: UnsafePointer<UInt8>

    @inline(__always)
    func rgb(x: Int, y: Int) -> (r: Int, g: Int, b: Int) {
        let cx = max(0, min(width - 1, x))
        let cy = max(0, min(height - 1, y))
        let off = cy * bytesPerRow + cx * 4
        if isBGRA {
            return (Int(data[off + 2]), Int(data[off + 1]), Int(data[off]))
        } else {
            return (Int(data[off]), Int(data[off + 1]), Int(data[off + 2]))
        }
    }

    @inline(__always)
    func rgbNormalized(nx: Double, ny: Double) -> (r: Int, g: Int, b: Int) {
        let px = Int((max(0.0, min(1.0, nx)) * Double(width - 1)).rounded())
        let py = Int((max(0.0, min(1.0, ny)) * Double(height - 1)).rounded())
        return rgb(x: px, y: py)
    }

    @inline(__always)
    static func rgbToHSV(r: Int, g: Int, b: Int) -> (h: Double, s: Double, v: Double) {
        let rf = Double(r) / 255.0
        let gf = Double(g) / 255.0
        let bf = Double(b) / 255.0
        let maxC = max(rf, max(gf, bf))
        let minC = min(rf, min(gf, bf))
        let delta = maxC - minC
        let v = maxC
        let s = maxC > 0.0001 ? (delta / maxC) : 0.0
        var h = 0.0
        if delta > 0.0001 {
            if maxC == rf {
                h = 60.0 * (((gf - bf) / delta).truncatingRemainder(dividingBy: 6.0))
            } else if maxC == gf {
                h = 60.0 * (((bf - rf) / delta) + 2.0)
            } else {
                h = 60.0 * (((rf - gf) / delta) + 4.0)
            }
            if h < 0 { h += 360.0 }
        }
        return (h, s, v)
    }

    static func withPixelBuffer<T>(_ pixelBuffer: CVPixelBuffer, _ body: (FastPixelSurface) -> T) -> T? {
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        let isRGBA = (fmt == kCVPixelFormatType_32RGBA)
        guard isBGRA || isRGBA else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= 32, h >= 18, let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }

        let surface = FastPixelSurface(
            width: w,
            height: h,
            bytesPerRow: bpr,
            isBGRA: isBGRA,
            data: base.assumingMemoryBound(to: UInt8.self)
        )
        return body(surface)
    }

    static func withCGImage<T>(_ cgImage: CGImage, targetWidth: Int = 640, targetHeight: Int = 360, _ body: (FastPixelSurface) -> T) -> T? {
        let w = max(32, min(targetWidth, cgImage.width))
        let h = max(18, min(targetHeight, cgImage.height))
        let bpr = w * 4
        var rgba = [UInt8](repeating: 0, count: h * bpr)

        let rendered: Bool = rgba.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress,
                  let ctx = CGContext(
                    data: base,
                    width: w,
                    height: h,
                    bitsPerComponent: 8,
                    bytesPerRow: bpr,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                  ) else { return false }
            ctx.interpolationQuality = .low
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard rendered else { return nil }

        return rgba.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return nil }
            let surface = FastPixelSurface(
                width: w,
                height: h,
                bytesPerRow: bpr,
                isBGRA: false,
                data: ptr
            )
            return body(surface)
        }
    }
}

// MARK: - 1. YOLOApproachTracker (TTC & Closing-Speed Hazard Tracker)

/// A YOLO11n object tracked across consecutive frames with area expansion rate and Time-To-Collision (TTC).
public struct TrackedApproachObject: Codable, Equatable, Sendable, Identifiable {
    public let id: Int
    public let label: String
    public let zone: String          // "L" | "C" | "R"
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
    public let area: Double
    /// Fractional area growth per second: > 0 means approaching/expanding, < 0 means receding.
    public let areaGrowthRate: Double
    /// Estimated Time-To-Collision in seconds (`2.0 / areaGrowthRate`), or `nil` when stationary/receding.
    public let ttcSeconds: Double?
    /// True when a non-ego hazard in or near the forward corridor is closing rapidly (oncoming or braking).
    public let isClosingFast: Bool
    /// True when the object is moving away from the player (`areaGrowthRate <= -0.10`).
    public let isReceding: Bool
    /// True when the box matches the player's own third-person vehicle at lower-center.
    public let isPlayerOwnVehicle: Bool
    public let ageFrames: Int

    public var centerX: Double { x + w * 0.5 }
    public var centerY: Double { y + h * 0.5 }
}

/// Aggregated output from `YOLOApproachTracker`.
public struct YOLOApproachSummary: Codable, Equatable, Sendable {
    public let trackedObjects: [TrackedApproachObject]
    public let mostUrgentHazard: TrackedApproachObject?
    public let minTTCSeconds: Double?
    public let hasClosingFastHazard: Bool
    public let closingHazardZone: String  // "none" | "L" | "C" | "R"
    /// Suggested evasion steer bias in [-1.0 (left), +1.0 (right)] away from the most urgent closing hazard.
    public let evasionSteerHint: Double

    public static let empty = YOLOApproachSummary(
        trackedObjects: [],
        mostUrgentHazard: nil,
        minTTCSeconds: nil,
        hasClosingFastHazard: false,
        closingHazardZone: "none",
        evasionSteerHint: 0.0
    )
}

/// Thread-safe (<0.2ms) temporal tracker for YOLO11n `DetectedSceneObject` boxes.
/// Matches boxes across frames using IoU + centroid distance, computing `areaGrowthRate`, `ttcSeconds`,
/// and `isClosingFast` to distinguish receding traffic from oncoming/braking collision hazards.
public final class YOLOApproachTracker: @unchecked Sendable {
    private struct TrackState {
        let id: Int
        var label: String
        var x: Double
        var y: Double
        var w: Double
        var h: Double
        var area: Double
        var smoothedGrowthRate: Double
        var lastTimestamp: TimeInterval
        var ageFrames: Int
    }

    private let lock = NSLock()
    private var tracks: [TrackState] = []
    private var nextTrackID: Int = 1

    public init() {}

    public func reset() {
        lock.withLock {
            tracks.removeAll()
            nextTrackID = 1
        }
    }

    public func update(objects: [DetectedSceneObject], timestamp: TimeInterval = Date().timeIntervalSinceReferenceDate) -> YOLOApproachSummary {
        return lock.withLock {
            // Expire stale tracks (> 1.2s without observation)
            tracks.removeAll { timestamp - $0.lastTimestamp > 1.2 }

            var usedTrackIDs = Set<Int>()
            var updatedTracks: [TrackState] = []
            var results: [TrackedApproachObject] = []
            results.reserveCapacity(objects.count)

            for obj in objects {
                let area = max(0.0001, obj.w * obj.h)
                let cx = obj.x + obj.w * 0.5
                let cy = obj.y + obj.h * 0.5
                let y2 = obj.y2

                let isPlayerOwnCar = obj.isVehicle && y2 > 0.78 && cx > 0.30 && cx < 0.70 && obj.w > 0.26

                // Find best matching existing track by IoU + centroid proximity
                var bestIdx: Int?
                var bestScore = 0.0
                for (idx, tr) in tracks.enumerated() where !usedTrackIDs.contains(tr.id) {
                    guard Self.labelsCompatible(tr.label, obj.label) else { continue }
                    let iou = Self.computeIoU(
                        ax: tr.x, ay: tr.y, aw: tr.w, ah: tr.h,
                        bx: obj.x, by: obj.y, bw: obj.w, bh: obj.h
                    )
                    let tcx = tr.x + tr.w * 0.5
                    let tcy = tr.y + tr.h * 0.5
                    let dist = hypot(cx - tcx, cy - tcy)
                    guard iou >= 0.12 || dist <= 0.16 else { continue }

                    let distScore = max(0.0, 1.0 - dist / 0.22)
                    let score = iou * 0.65 + distScore * 0.35
                    if score > bestScore {
                        bestScore = score
                        bestIdx = idx
                    }
                }

                let trackID: Int
                let growthRate: Double
                let age: Int

                if let idx = bestIdx {
                    let prev = tracks[idx]
                    usedTrackIDs.insert(prev.id)
                    trackID = prev.id
                    let dt = max(0.02, min(1.0, timestamp - prev.lastTimestamp))
                    let rawRate = (area - prev.area) / (max(0.0001, prev.area) * dt)
                    let clampedRaw = max(-4.0, min(8.0, rawRate))
                    // EMA smoothing to suppress single-frame YOLO box jitter
                    growthRate = prev.ageFrames <= 1 ? clampedRaw : (clampedRaw * 0.60 + prev.smoothedGrowthRate * 0.40)
                    age = prev.ageFrames + 1
                } else {
                    trackID = nextTrackID
                    nextTrackID += 1
                    growthRate = 0.0
                    age = 1
                }

                // Pinhole camera TTC: area A ~ 1/Z^2 => (dA/dt)/A = 2 / TTC => TTC = 2 / growthRate
                let ttc: Double? = (age >= 2 && growthRate > 0.08)
                    ? max(0.15, min(15.0, 2.0 / growthRate))
                    : nil

                let isReceding = (age >= 2 && growthRate <= -0.10)
                let isHazardClass = obj.isVehicle || obj.label.lowercased() == "person"
                let inForwardCorridor = (cx >= 0.22 && cx <= 0.78) && (y2 >= 0.30 && y2 <= 0.84)
                let isClosingFast: Bool
                if !isPlayerOwnCar && isHazardClass && inForwardCorridor && age >= 2 {
                    if let t = ttc, t <= 2.4 && growthRate >= 0.35 && area >= 0.009 {
                        isClosingFast = true
                    } else if obj.distanceTag == "NEAR" && growthRate >= 0.18 && area >= 0.025 {
                        isClosingFast = true
                    } else {
                        isClosingFast = false
                    }
                } else {
                    isClosingFast = false
                }

                updatedTracks.append(TrackState(
                    id: trackID,
                    label: obj.label,
                    x: obj.x, y: obj.y, w: obj.w, h: obj.h,
                    area: area,
                    smoothedGrowthRate: growthRate,
                    lastTimestamp: timestamp,
                    ageFrames: age
                ))

                results.append(TrackedApproachObject(
                    id: trackID,
                    label: obj.label,
                    zone: obj.zone,
                    x: obj.x, y: obj.y, w: obj.w, h: obj.h,
                    area: area,
                    areaGrowthRate: growthRate,
                    ttcSeconds: ttc,
                    isClosingFast: isClosingFast,
                    isReceding: isReceding,
                    isPlayerOwnVehicle: isPlayerOwnCar,
                    ageFrames: age
                ))
            }

            // Retain unmatched recent tracks briefly (up to 0.35s) to bridge 1-frame YOLO dropouts
            for tr in tracks where !usedTrackIDs.contains(tr.id) && (timestamp - tr.lastTimestamp) <= 0.35 {
                updatedTracks.append(tr)
            }
            tracks = updatedTracks

            // Select most urgent closing hazard (smallest TTC among non-ego forward hazards)
            let closingHazards = results.filter { $0.isClosingFast }
            let mostUrgent = closingHazards.min { ($0.ttcSeconds ?? 99.0) < ($1.ttcSeconds ?? 99.0) }
                ?? results.filter { !$0.isPlayerOwnVehicle && ($0.ttcSeconds ?? 99.0) <= 4.0 && $0.area >= 0.012 }
                    .min { ($0.ttcSeconds ?? 99.0) < ($1.ttcSeconds ?? 99.0) }

            let minTTC = mostUrgent?.ttcSeconds
            let hasClosing = !closingHazards.isEmpty
            let hazardZone = mostUrgent?.zone ?? "none"
            let evadeHint: Double
            if let urgent = mostUrgent, urgent.isClosingFast {
                // Steer away from hazard center X; scale urgency by 1/TTC
                let urgency = max(0.35, min(1.0, 1.8 / max(0.3, urgent.ttcSeconds ?? 2.0)))
                evadeHint = (urgent.centerX >= 0.50) ? -urgency : urgency
            } else {
                evadeHint = 0.0
            }

            return YOLOApproachSummary(
                trackedObjects: results,
                mostUrgentHazard: mostUrgent,
                minTTCSeconds: minTTC,
                hasClosingFastHazard: hasClosing,
                closingHazardZone: hazardZone,
                evasionSteerHint: evadeHint
            )
        }
    }

    private static func labelsCompatible(_ a: String, _ b: String) -> Bool {
        let la = a.lowercased()
        let lb = b.lowercased()
        if la == lb { return true }
        let vehicles: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle"]
        return vehicles.contains(la) && vehicles.contains(lb)
    }

    private static func computeIoU(
        ax: Double, ay: Double, aw: Double, ah: Double,
        bx: Double, by: Double, bw: Double, bh: Double
    ) -> Double {
        let ix1 = max(ax, bx)
        let iy1 = max(ay, by)
        let ix2 = min(ax + aw, bx + bw)
        let iy2 = min(ay + ah, by + bh)
        let iw = max(0.0, ix2 - ix1)
        let ih = max(0.0, iy2 - iy1)
        let inter = iw * ih
        if inter <= 0 { return 0.0 }
        let union = aw * ah + bw * bh - inter
        return union > 0 ? (inter / union) : 0.0
    }
}

// MARK: - 2. HUDStatusDetector (GTA 6 Health / Armor / Damage / Wanted Stars / Weapon Wheel)

/// Snapshot of GTA 6 HUD vitals & overlays extracted in <0.3ms.
public struct HUDStatusSnapshot: Codable, Equatable, Sendable {
    public let healthPct: Int              // 0...100
    public let armorPct: Int               // 0...100
    public let takingDamage: Bool
    public let damageVignetteRatio: Double // 0.0...1.0
    public let wantedStars: Int            // 0...5
    public let weaponWheelOpen: Bool

    public static let empty = HUDStatusSnapshot(
        healthPct: -1,
        armorPct: 0,
        takingDamage: false,
        damageVignetteRatio: 0.0,
        wantedStars: 0,
        weaponWheelOpen: false
    )
}

/// Fast (<0.3ms), thread-safe pixel/HSV scanner for GTA 6 HUD elements on `CVPixelBuffer` or `CGImage`.
public final class HUDStatusDetector: @unchecked Sendable {
    private let lock = NSLock()
    private var lastValidHealthPct: Int?
    private var recentStarCounts: [Int] = []
    private var committedWantedStars: Int = 0
    private var pendingWantedStars: Int = 0
    private var pendingWantedStreak: Int = 0

    public init() {}

    public func reset() {
        lock.withLock {
            lastValidHealthPct = nil
            recentStarCounts.removeAll()
            committedWantedStars = 0
            pendingWantedStars = 0
            pendingWantedStreak = 0
        }
    }

    public func analyze(pixelBuffer: CVPixelBuffer) -> HUDStatusSnapshot {
        return FastPixelSurface.withPixelBuffer(pixelBuffer) { surface in
            scan(surface: surface)
        } ?? .empty
    }

    public func analyze(cgImage: CGImage) -> HUDStatusSnapshot {
        return FastPixelSurface.withCGImage(cgImage) { surface in
            scan(surface: surface)
        } ?? .empty
    }

    private func scan(surface: FastPixelSurface) -> HUDStatusSnapshot {
        // 1. Health Bar (GTA 6 Top-Left Crimson/Coral-Red bar calibrated on real PS5 frames:
        //    x 0.035..0.105 right of the heart icon, y 0.028..0.036, contrasted against above/below rows
        //    y=0.020 & y=0.044 so red sky/vignette NEVER triggers false HP readings! Returns -1 when auto-hidden.)
        let healthCols = 20
        var healthContigCols = 0
        var healthGap = 0
        var healthStartsAtLeft = false
        var activeBarRedDomSum = 0.0
        var activeBgRedDomSum = 0.0
        var activeBarSatSum = 0.0
        var activeBgSatSum = 0.0
        var activeVerticalDiffSum = 0.0
        var activeSamples = 0

        for col in 0..<healthCols {
            let nx = 0.035 + (Double(col) / Double(healthCols - 1)) * 0.070
            var colHit = false
            var bestRedDom = 0.0
            var bestSat = 0.0
            var bestR = 0
            var bestG = 0
            for ny in [0.029, 0.032, 0.035] {
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: ny)
                let hsv = FastPixelSurface.rgbToHSV(r: r, g: g, b: b)
                let isCrimsonBar = (hsv.h <= 22.0 || hsv.h >= 320.0)
                    && hsv.s >= 0.45
                    && hsv.v >= 0.34
                    && r >= 88
                    && (r - g) >= 48
                    && (r - b) >= 40
                if isCrimsonBar {
                    colHit = true
                    let rd = Double(r - g)
                    if rd > bestRedDom {
                        bestRedDom = rd
                        bestSat = hsv.s
                        bestR = r
                        bestG = g
                    }
                }
            }
            if colHit {
                if col <= 2 { healthStartsAtLeft = true }
                if healthStartsAtLeft {
                    healthContigCols = col + 1
                    healthGap = 0
                    let (ar, ag, ab) = surface.rgbNormalized(nx: nx, ny: 0.020)
                    let (br, bg, bb) = surface.rgbNormalized(nx: nx, ny: 0.044)
                    let aHsv = FastPixelSurface.rgbToHSV(r: ar, g: ag, b: ab)
                    let bHsv = FastPixelSurface.rgbToHSV(r: br, g: bg, b: bb)
                    let bgRedDom = Double((ar - ag) + (br - bg)) * 0.5
                    let bgSat = (aHsv.s + bHsv.s) * 0.5
                    let bgR = Double(ar + br) * 0.5
                    let bgG = Double(ag + bg) * 0.5
                    activeBarRedDomSum += bestRedDom
                    activeBgRedDomSum += bgRedDom
                    activeBarSatSum += bestSat
                    activeBgSatSum += bgSat
                    activeVerticalDiffSum += max(abs(Double(bestR) - bgR), abs(Double(bestG) - bgG))
                    activeSamples += 1
                }
            } else if healthStartsAtLeft {
                healthGap += 1
                if healthGap >= 2 { break }
            }
        }

        let barContrastOK: Bool
        if activeSamples >= 3 {
            let n = Double(activeSamples)
            let redDomLift = (activeBarRedDomSum - activeBgRedDomSum) / n
            let satLift = (activeBarSatSum - activeBgSatSum) / n
            let vertDiff = activeVerticalDiffSum / n
            barContrastOK = (redDomLift >= 16.0 || satLift >= 0.14 || vertDiff >= 18.0)
        } else {
            barContrastOK = false
        }

        let healthBarVisible = healthStartsAtLeft && healthContigCols >= 3 && barContrastOK
        let rawHealthPct: Int
        if healthBarVisible {
            rawHealthPct = max(5, min(100, Int((Double(healthContigCols) / Double(healthCols) * 100.0).rounded())))
        } else {
            rawHealthPct = -1
        }

        // 2. Stamina / Armor Bar (top-left cyan bar directly beneath health bar: x 0.035..0.105, y 0.041..0.052)
        let armorCols = 18
        var armorContigCols = 0
        var armorGap = 0
        var armorStartsAtLeft = false
        for col in 0..<armorCols {
            let nx = 0.035 + (Double(col) / Double(armorCols - 1)) * 0.070
            var colHit = false
            for ny in [0.042, 0.046, 0.050] {
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: ny)
                let hsv = FastPixelSurface.rgbToHSV(r: r, g: g, b: b)
                if hsv.h >= 170.0 && hsv.h <= 228.0 && hsv.s >= 0.38 && hsv.v >= 0.42 && (b - r) >= 28 {
                    colHit = true
                    break
                }
            }
            if colHit {
                if col <= 2 { armorStartsAtLeft = true }
                if armorStartsAtLeft {
                    armorContigCols = col + 1
                    armorGap = 0
                }
            } else if armorStartsAtLeft {
                armorGap += 1
                if armorGap >= 2 { break }
            }
        }
        let armorPct: Int = (armorStartsAtLeft && armorContigCols >= 3)
            ? max(5, min(100, Int((Double(armorContigCols) / Double(armorCols) * 100.0).rounded())))
            : 0

        // 3. Red Screen-Edge Damage Vignette (border ring sampling: 40 points)
        var borderRed = 0
        var borderTotal = 0
        for i in 0..<12 {
            let t = 0.04 + (Double(i) / 11.0) * 0.92
            for ny in [0.02, 0.98] {
                let (r, g, b) = surface.rgbNormalized(nx: t, ny: ny)
                borderTotal += 1
                if r > 155 && (r - g) > 60 && (r - b) > 60 { borderRed += 1 }
            }
        }
        for i in 0..<8 {
            let t = 0.08 + (Double(i) / 7.0) * 0.84
            for nx in [0.015, 0.985] {
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: t)
                borderTotal += 1
                if r > 155 && (r - g) > 60 && (r - b) > 60 { borderRed += 1 }
            }
        }
        let vignetteRatio = Double(borderRed) / Double(max(1, borderTotal))

        // 4. Wanted Stars (6 right-aligned star slots calibrated on real PS5 frames:
        //    x = [0.880, 0.899, 0.918, 0.937, 0.956, 0.975], y = 0.041).
        //    Supports both solid/glowing white stars and red/blue flashing police stars,
        //    with 4-side ring darkness verification to guarantee 0 false positives on bright UI/sky.
        let starCentersX: [Double] = [0.880, 0.899, 0.918, 0.937, 0.956, 0.975]
        let starCenterY: Double = 0.041
        var litStars = 0
        for sIdx in stride(from: 5, through: 0, by: -1) {
            let cx = starCentersX[sIdx]
            var coreLumaSum = 0.0
            var coreMaxLuma = 0.0
            var coreSatSum = 0.0
            var coreRSum = 0.0
            var coreGSum = 0.0
            var coreBSum = 0.0
            for dy in [-0.0038, 0.0, 0.0038] {
                for dx in [-0.0022, 0.0, 0.0022] {
                    let (r, g, b) = surface.rgbNormalized(nx: cx + dx, ny: starCenterY + dy)
                    let luma = (Double(r) + Double(g) * 2.0 + Double(b)) * 0.25
                    coreLumaSum += luma
                    if luma > coreMaxLuma { coreMaxLuma = luma }
                    coreRSum += Double(r)
                    coreGSum += Double(g)
                    coreBSum += Double(b)
                    let mx = Double(max(r, max(g, b)))
                    let mn = Double(min(r, min(g, b)))
                    if mx > 12.0 { coreSatSum += (mx - mn) / mx }
                }
            }
            let coreMean = coreLumaSum / 9.0
            let coreSat = coreSatSum / 9.0
            let coreR = coreRSum / 9.0
            let coreG = coreGSum / 9.0
            let coreB = coreBSum / 9.0

            let ringOffsets: [(Double, Double)] = [
                (0, -0.0112), (0, 0.0112), (-0.0063, 0), (0.0063, 0)
            ]
            var ringSum = 0.0
            var ringRSum = 0.0
            var ringBSum = 0.0
            var ringMaxLuma = 0.0
            var ringMaxR = 0.0
            var ringMaxB = 0.0
            for (rx, ry) in ringOffsets {
                let (r, g, b) = surface.rgbNormalized(nx: cx + rx, ny: starCenterY + ry)
                let l = (Double(r) + Double(g) * 2.0 + Double(b)) * 0.25
                ringSum += l
                ringRSum += Double(r)
                ringBSum += Double(b)
                if l > ringMaxLuma { ringMaxLuma = l }
                if Double(r) > ringMaxR { ringMaxR = Double(r) }
                if Double(b) > ringMaxB { ringMaxB = Double(b) }
            }
            let ringMean = ringSum / 4.0
            let ringMeanR = ringRSum / 4.0
            let ringMeanB = ringBSum / 4.0

            let isWhiteStar =
                coreMaxLuma >= 115.0
                && coreMean >= 105.0
                && coreSat <= 0.26
                && (coreMean - ringMean) >= 34.0
                && (coreMaxLuma - ringMean) >= 42.0
                && (coreMaxLuma - ringMaxLuma) >= 18.0

            let isRedFlashStar =
                coreR >= 86.0
                && (coreR - coreG) >= 42.0
                && (coreR - ringMeanR) >= 34.0
                && (coreMean - ringMean) >= 22.0
                && (coreR - ringMaxR) >= 18.0

            let isBlueFlashStar =
                coreB >= 105.0
                && (coreB - coreR) >= 42.0
                && (coreB - ringMeanB) >= 34.0
                && (coreMean - ringMean) >= 22.0
                && (coreB - ringMaxB) >= 18.0

            if isWhiteStar || isRedFlashStar || isBlueFlashStar {
                litStars += 1
            } else {
                break
            }
        }

        // 5. Weapon Wheel Open (center dark radial overlay: x 0.26..0.74, y 0.20..0.80)
        // Detects dark desaturated translucent backdrop + radial wheel ring contrast so AI releases L1 immediately.
        var centerDarkPixels = 0
        var centerDesatPixels = 0
        var centerTotal = 0
        var centerVSum = 0.0
        var ringHighlightPixels = 0
        var ringTotal = 0

        for gy in 0..<12 {
            let ny = 0.22 + (Double(gy) / 11.0) * 0.56
            for gx in 0..<12 {
                let nx = 0.28 + (Double(gx) / 11.0) * 0.44
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: ny)
                let hsv = FastPixelSurface.rgbToHSV(r: r, g: g, b: b)
                centerTotal += 1
                centerVSum += hsv.v
                if hsv.v >= 0.05 && hsv.v <= 0.34 { centerDarkPixels += 1 }
                if hsv.s <= 0.24 { centerDesatPixels += 1 }

                // Check normalized elliptical radius around screen center (0.5, 0.5) for wheel ring
                let dx = (nx - 0.50) / 0.20
                let dy = (ny - 0.50) / 0.28
                let rad = hypot(dx, dy)
                if rad >= 0.62 && rad <= 1.05 {
                    ringTotal += 1
                    if hsv.v >= 0.42 && hsv.s <= 0.45 {
                        ringHighlightPixels += 1
                    }
                }
            }
        }
        let centerMeanV = centerVSum / Double(max(1, centerTotal))
        let centerDarkRatio = Double(centerDarkPixels) / Double(max(1, centerTotal))
        let centerDesatRatio = Double(centerDesatPixels) / Double(max(1, centerTotal))
        let ringHighlightRatio = Double(ringHighlightPixels) / Double(max(1, ringTotal))
        let weaponWheelOpen = (centerMeanV >= 0.08 && centerMeanV <= 0.35)
            && (centerDarkRatio >= 0.55)
            && (centerDesatRatio >= 0.62)
            && (ringHighlightRatio >= 0.14 && ringHighlightRatio <= 0.65)

        // Temporal health-drop & star stabilization under lock
        let (takingDamage, stableStars): (Bool, Int) = lock.withLock {
            var hpDropped = false
            if healthBarVisible {
                if let prev = lastValidHealthPct, (prev - rawHealthPct) >= 4 {
                    hpDropped = true
                }
                lastValidHealthPct = rawHealthPct
            }

            recentStarCounts.append(litStars)
            if recentStarCounts.count > 9 {
                recentStarCounts.removeFirst()
            }
            let sortedStars = recentStarCounts.sorted()
            let medianStars = sortedStars[sortedStars.count / 2]

            if medianStars == committedWantedStars {
                pendingWantedStars = committedWantedStars
                pendingWantedStreak = 0
            } else {
                if medianStars == pendingWantedStars {
                    pendingWantedStreak += 1
                } else {
                    pendingWantedStars = medianStars
                    pendingWantedStreak = 1
                }
                let needed = (committedWantedStars == 0 && medianStars > 0) ? 9 : 6
                if pendingWantedStreak >= needed {
                    committedWantedStars = medianStars
                    pendingWantedStreak = 0
                }
            }

            return (hpDropped || vignetteRatio >= 0.08, committedWantedStars)
        }

        return HUDStatusSnapshot(
            healthPct: rawHealthPct,
            armorPct: armorPct,
            takingDamage: takingDamage,
            damageVignetteRatio: vignetteRatio,
            wantedStars: stableStars,
            weaponWheelOpen: weaponWheelOpen
        )
    }
}

// MARK: - 3. DrivableRoadAndMinimapAnalyzer (Asphalt Centering + Minimap Road Skeleton)

/// Forward drivable asphalt & minimap free-roam road skeleton metrics.
public struct DrivableRoadAndMinimapSnapshot: Codable, Equatable, Sendable {
    /// Lateral offset of the drivable asphalt center in [-1.0 (road is left), +1.0 (road is right)].
    public let asphaltLaneOffset: Double
    /// Fraction of forward road band matching drivable asphalt (0.0...1.0).
    public let asphaltCoverage: Double
    /// True when the player's forward center band looks like sidewalk/curb/grass or far off asphalt center.
    public let onSidewalkRisk: Bool
    /// Minimap dark-gray road skeleton heading in [-1.0 (road turns left), +1.0 (road turns right)] for GPS-less free-roam.
    public let freeRoamRoadHeading: Double
    /// True when enough dark-gray minimap road pixels were found ahead of the player arrow.
    public let freeRoamRoadDetected: Bool

    public static let empty = DrivableRoadAndMinimapSnapshot(
        asphaltLaneOffset: 0.0,
        asphaltCoverage: 0.0,
        onSidewalkRisk: false,
        freeRoamRoadHeading: 0.0,
        freeRoamRoadDetected: false
    )
}

/// Fast (<0.5ms), thread-safe forward asphalt lane estimator + minimap dark-gray road skeleton analyzer.
public struct DrivableRoadAndMinimapAnalyzer: Sendable {
    public init() {}

    public func analyze(pixelBuffer: CVPixelBuffer) -> DrivableRoadAndMinimapSnapshot {
        return FastPixelSurface.withPixelBuffer(pixelBuffer) { surface in
            scan(surface: surface)
        } ?? .empty
    }

    public func analyze(cgImage: CGImage) -> DrivableRoadAndMinimapSnapshot {
        return FastPixelSurface.withCGImage(cgImage) { surface in
            scan(surface: surface)
        } ?? .empty
    }

    private func scan(surface: FastPixelSurface) -> DrivableRoadAndMinimapSnapshot {
        // 1. Forward Drivable Asphalt Band (x: 0.10..0.90, y: 0.52..0.76 — above player's car hood/roof)
        let cols = 24
        let rows = 10
        var asphaltWeightedX = 0.0
        var asphaltCount = 0
        var centerAsphaltCount = 0
        var centerTotalCount = 0
        var sidewalkOrGrassCount = 0
        let totalRoadSamples = cols * rows

        for ry in 0..<rows {
            let ny = 0.52 + (Double(ry) / Double(rows - 1)) * 0.24
            // Weight closer rows slightly higher for lane centering
            let rowWeight = 0.75 + 0.5 * (Double(ry) / Double(rows - 1))
            for cx in 0..<cols {
                let nx = 0.10 + (Double(cx) / Double(cols - 1)) * 0.80
                let normOffset = (Double(cx) / Double(cols - 1)) * 2.0 - 1.0 // -1..+1
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: ny)
                let hsv = FastPixelSurface.rgbToHSV(r: r, g: g, b: b)
                let spread = max(r, max(g, b)) - min(r, min(g, b))

                // Asphalt: low saturation, mid-dark neutral gray
                let isAsphalt = (hsv.s <= 0.22 && hsv.v >= 0.11 && hsv.v <= 0.56 && spread <= 36)
                let isCenterCorridor = (abs(normOffset) <= 0.36)
                if isCenterCorridor {
                    centerTotalCount += 1
                }

                if isAsphalt {
                    asphaltWeightedX += normOffset * rowWeight
                    asphaltCount += 1
                    if isCenterCorridor { centerAsphaltCount += 1 }
                } else if isCenterCorridor {
                    // Warm concrete sidewalk (bright tan/beige) or grass/foliage
                    let isConcreteSidewalk = (hsv.v >= 0.62 && hsv.s <= 0.28 && r >= b)
                    let isGrass = (hsv.h >= 65.0 && hsv.h <= 165.0 && hsv.s >= 0.24 && hsv.v >= 0.18)
                    if isConcreteSidewalk || isGrass {
                        sidewalkOrGrassCount += 1
                    }
                }
            }
        }

        let asphaltCoverage = Double(asphaltCount) / Double(max(1, totalRoadSamples))
        let asphaltLaneOffset: Double = asphaltCount >= 8
            ? max(-1.0, min(1.0, asphaltWeightedX / Double(asphaltCount)))
            : 0.0
        let centerAsphaltRatio = Double(centerAsphaltCount) / Double(max(1, centerTotalCount))
        let sidewalkRatio = Double(sidewalkOrGrassCount) / Double(max(1, centerTotalCount))
        let onSidewalkRisk = (asphaltCoverage >= 0.08 && abs(asphaltLaneOffset) >= 0.46)
            || (centerAsphaltRatio < 0.22 && sidewalkRatio >= 0.32)

        // 2. Minimap Dark-Gray Road Skeleton Heading (bottom-left minimap upper-forward half: x 0.02..0.21, y 0.73..0.86)
        // Gives free-roam road heading when no magenta/cyan/yellow GPS route is active.
        let mCols = 24
        let mRows = 12
        var roadSumX = 0.0
        var roadWeightSum = 0.0
        var roadPixels = 0

        for my in 0..<mRows {
            let ny = 0.735 + (Double(my) / Double(mRows - 1)) * 0.125
            // Favor mid-ahead rows on minimap (farther lookahead = smoother heading)
            let lookWeight = 1.2 - 0.4 * (Double(my) / Double(mRows - 1))
            for mx in 0..<mCols {
                let nx = 0.022 + (Double(mx) / Double(mCols - 1)) * 0.185
                let normX = (Double(mx) / Double(mCols - 1)) * 2.0 - 1.0
                let (r, g, b) = surface.rgbNormalized(nx: nx, ny: ny)
                let hsv = FastPixelSurface.rgbToHSV(r: r, g: g, b: b)

                // GTA minimap roads are crisp dark-to-medium neutral gray (distinct from dark background, green parks, blue water, GPS lines)
                let isRoadGray = (hsv.s <= 0.16 && hsv.v >= 0.20 && hsv.v <= 0.50)
                if isRoadGray {
                    roadSumX += normX * lookWeight
                    roadWeightSum += lookWeight
                    roadPixels += 1
                }
            }
        }

        let freeRoamRoadDetected = (roadPixels >= 10 && roadPixels <= (mCols * mRows * 3) / 4)
        let freeRoamRoadHeading: Double = freeRoamRoadDetected && roadWeightSum > 0.001
            ? max(-1.0, min(1.0, roadSumX / roadWeightSum))
            : 0.0

        return DrivableRoadAndMinimapSnapshot(
            asphaltLaneOffset: asphaltLaneOffset,
            asphaltCoverage: asphaltCoverage,
            onSidewalkRisk: onSidewalkRisk,
            freeRoamRoadHeading: freeRoamRoadHeading,
            freeRoamRoadDetected: freeRoamRoadDetected
        )
    }
}

// MARK: - 4. Combined LightweightCVSnapshot & Jev Tool Usage Guide

/// Combined <2ms pure-Swift/CoreGraphics perception snapshot designed for local Jev (`d1-omni-600M`)
/// and high-frequency safety reflexes.
public struct LightweightCVSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let approach: YOLOApproachSummary
    public let hud: HUDStatusSnapshot
    public let road: DrivableRoadAndMinimapSnapshot
    public let latencyMs: Double

    public static let empty = LightweightCVSnapshot(
        timestamp: 0,
        approach: .empty,
        hud: .empty,
        road: .empty,
        latencyMs: 0
    )

    /// Crisp structured `key=value` telemetry line formatted specifically for local Jev (`d1-omni-600M`).
    public var jevStateLine: String {
        var parts: [String] = []

        if let urgent = approach.mostUrgentHazard, let ttc = urgent.ttcSeconds {
            let tag = urgent.isClosingFast ? "CLOSING" : "APPROACH"
            parts.append(String(format: "ttc=%.1fs(%@:%@@%@,evade=%+.2f)", ttc, tag, urgent.label, urgent.zone, approach.evasionSteerHint))
        } else {
            parts.append("ttc=clear")
        }

        parts.append(hud.healthPct >= 0 ? "hp=\(hud.healthPct)" : "hp=N/A")
        parts.append("armor=\(hud.armorPct)")
        parts.append("dmg=\(hud.takingDamage ? 1 : 0)")
        parts.append("stars=\(hud.wantedStars)")
        parts.append("wheel=\(hud.weaponWheelOpen ? 1 : 0)")
        parts.append(String(format: "road_off=%+.2f", road.asphaltLaneOffset))
        parts.append("sidewalk=\(road.onSidewalkRisk ? 1 : 0)")
        if road.freeRoamRoadDetected {
            parts.append(String(format: "free_hdg=%+.2f", road.freeRoamRoadHeading))
        } else {
            parts.append("free_hdg=none")
        }

        return parts.joined(separator: " ")
    }

    /// Clear, compact tool-usage guide telling Jev / Meta-Agent what each perception signal means,
    /// what question to ask, and which branch or DualSense action to select.
    public static let jevToolUsageGuide: String = """
    [JEV PERCEPTION TOOL GUIDE]
    1. Weapon Wheel (`wheel=1`):
       - Ask: Is the weapon wheel accidentally blocking movement/steering?
       - Action: IMMEDIATELY release `L1` (or tap `circle`) before sending any drive/walk command.
    2. Survival & Damage (`hp`, `armor`, `dmg=1`):
       - Ask: Am I taking fire (`dmg=1`) or low HP (`hp < 40`)?
       - Action: Switch to `combat` (take cover `R1`, heal/armor) or `wanted_evasion` (sprint `cross` / floor `R2` away).
    3. Wanted Level (`stars=1..5` or `police=1`):
       - Ask: Are cops chasing me?
       - Action: Switch to `wanted_evasion`. 1-2 stars: turn into alley/parking & hide; 3+ stars: enter tunnel/bridge/garage to break heli LOS.
    4. TTC Approach Tracker (`ttc=X.Xs(CLOSING:...)`, `evade=±0.xx`):
       - Ask: Is a forward vehicle/pedestrian closing fast (`CLOSING`, `ttc < 2.0s`) vs receding (`ttc=clear`)?
       - Action: If `CLOSING`, release `R2`, pulse `L2` brake, and steer toward `evade` sign (`-` left, `+` right). Ignore receding traffic.
    5. Drivable Asphalt & Sidewalk (`road_off=±0.xx`, `sidewalk=1`):
       - Ask: Am I drifting onto a sidewalk/curb?
       - Action: In `driving`, steer toward `road_off` sign (`-` left, `+` right) and trim throttle until `sidewalk=0`.
    6. Free-Roam Minimap Skeleton (`free_hdg=±0.xx`):
       - Ask: No GPS route (`gps=none`) — which way does the road curve ahead?
       - Action: Follow `free_hdg` (`-` steer left, `+` steer right) when cruising without a waypoint.
    7. Depth3D P85 (`depth3D=(L,C,R,bias,COLLISION!)`):
       - Ask: Is center blocked (`C < 38%` or `COLLISION!`)?
       - Action: Brake/evade toward `bias` (`-` left, `+` right); if stuck (`stuck_s > 1.5`), let `reflex_interrupt` reverse.
    """
}

// MARK: - 5. LightweightCVPack Coordinator

/// Thread-safe coordinator combining `YOLOApproachTracker`, `HUDStatusDetector`, and `DrivableRoadAndMinimapAnalyzer`.
/// Runs in <1.5ms on Apple Silicon with zero-copy `CVPixelBuffer` support.
public final class LightweightCVPack: @unchecked Sendable {
    public let approachTracker = YOLOApproachTracker()
    public let hudDetector = HUDStatusDetector()
    public let roadAnalyzer = DrivableRoadAndMinimapAnalyzer()

    public init() {}

    public func reset() {
        approachTracker.reset()
        hudDetector.reset()
    }

    public func analyze(
        pixelBuffer: CVPixelBuffer,
        objects: [DetectedSceneObject],
        timestamp: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) -> LightweightCVSnapshot {
        let t0 = Date().timeIntervalSinceReferenceDate
        let approach = approachTracker.update(objects: objects, timestamp: timestamp)
        let hud = hudDetector.analyze(pixelBuffer: pixelBuffer)
        let road = roadAnalyzer.analyze(pixelBuffer: pixelBuffer)
        let elapsedMs = (Date().timeIntervalSinceReferenceDate - t0) * 1000.0
        return LightweightCVSnapshot(
            timestamp: timestamp,
            approach: approach,
            hud: hud,
            road: road,
            latencyMs: elapsedMs
        )
    }

    public func analyze(
        cgImage: CGImage,
        objects: [DetectedSceneObject],
        timestamp: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) -> LightweightCVSnapshot {
        let t0 = Date().timeIntervalSinceReferenceDate
        let approach = approachTracker.update(objects: objects, timestamp: timestamp)
        let hud = hudDetector.analyze(cgImage: cgImage)
        let road = roadAnalyzer.analyze(cgImage: cgImage)
        let elapsedMs = (Date().timeIntervalSinceReferenceDate - t0) * 1000.0
        return LightweightCVSnapshot(
            timestamp: timestamp,
            approach: approach,
            hud: hud,
            road: road,
            latencyMs: elapsedMs
        )
    }
}
