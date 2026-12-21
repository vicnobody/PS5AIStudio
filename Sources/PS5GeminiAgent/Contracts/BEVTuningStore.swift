import Foundation

/// Hot-reloadable BEV, road-width, and obstacle detection tuning parameters.
/// Edit `config/bev_tuning.json` on disk OR `POST /api/bev_tuning` — takes effect on the
/// very next perception frame with ZERO Swift recompilation!
public struct BEVTuningConfig: Sendable, Codable, Equatable {
    /// Pinhole horizontal scale factor (`2 * tan(HFOV/2)`). Default `1.20` (~62-68° GTA 6 FOV).
    public var pinholeScale: Double
    /// Camera offset behind ego vehicle/player bumper in meters (chase cam ~5.0m).
    public var cameraOffsetM: Double
    /// Minimum calibrated physical road/lane width in meters (narrow alleys/garages).
    public var laneWidthMinM: Double
    /// Maximum calibrated physical road/lane width in meters (multi-lane highways).
    public var laneWidthMaxM: Double
    /// Blend weight on pinhole-projected width vs prior width ratio (`0..1`).
    public var pinholeWidthWeight: Double
    /// Temporal EMA smoothing alpha for lane rails (`0.1..0.9`, higher = faster response).
    public var laneEmaAlpha: Double
    /// Off-screen world memory retention TTL in seconds (`1.5..30.0`).
    public var worldMemoryTTLSec: Double
    /// Right-stick yaw rate in rad/s for 60 FPS BEV dead-reckoning (`0.4..3.5`, GTA 6 calibrated ~0.725).
    public var rStickYawRateRadPerSec: Double
    /// Minimum DepthAnythingV2 residual above ground plane to classify as a protruding collidable obstacle (`0.03..0.18`).
    public var obstacleGroundResThresh: Double
    /// 2D ray-casting free-space clearing log-odds decrement along unobstructed camera sightlines (`0.0..1.5`).
    public var rayClearStrength: Double
    /// Temporal EMA alpha for p02/p98 robust depth normalization anchor (`0.05..0.80`).
    public var depthNormEmaAlpha: Double

    public static let `default` = BEVTuningConfig(
        pinholeScale: 1.20,
        cameraOffsetM: 5.0,
        laneWidthMinM: 2.4,
        laneWidthMaxM: 11.5,
        pinholeWidthWeight: 0.65,
        laneEmaAlpha: 0.36,
        worldMemoryTTLSec: 24.0,
        rStickYawRateRadPerSec: 0.725,
        obstacleGroundResThresh: 0.075,
        rayClearStrength: 0.55,
        depthNormEmaAlpha: 0.25
    )

    public init(
        pinholeScale: Double,
        cameraOffsetM: Double,
        laneWidthMinM: Double,
        laneWidthMaxM: Double,
        pinholeWidthWeight: Double,
        laneEmaAlpha: Double,
        worldMemoryTTLSec: Double,
        rStickYawRateRadPerSec: Double,
        obstacleGroundResThresh: Double = 0.075,
        rayClearStrength: Double = 0.55,
        depthNormEmaAlpha: Double = 0.25
    ) {
        self.pinholeScale = pinholeScale
        self.cameraOffsetM = cameraOffsetM
        self.laneWidthMinM = laneWidthMinM
        self.laneWidthMaxM = laneWidthMaxM
        self.pinholeWidthWeight = pinholeWidthWeight
        self.laneEmaAlpha = laneEmaAlpha
        self.worldMemoryTTLSec = worldMemoryTTLSec
        self.rStickYawRateRadPerSec = rStickYawRateRadPerSec
        self.obstacleGroundResThresh = obstacleGroundResThresh
        self.rayClearStrength = rayClearStrength
        self.depthNormEmaAlpha = depthNormEmaAlpha
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = BEVTuningConfig.default
        self.pinholeScale = try c.decodeIfPresent(Double.self, forKey: .pinholeScale) ?? d.pinholeScale
        self.cameraOffsetM = try c.decodeIfPresent(Double.self, forKey: .cameraOffsetM) ?? d.cameraOffsetM
        self.laneWidthMinM = try c.decodeIfPresent(Double.self, forKey: .laneWidthMinM) ?? d.laneWidthMinM
        self.laneWidthMaxM = try c.decodeIfPresent(Double.self, forKey: .laneWidthMaxM) ?? d.laneWidthMaxM
        self.pinholeWidthWeight = try c.decodeIfPresent(Double.self, forKey: .pinholeWidthWeight) ?? d.pinholeWidthWeight
        self.laneEmaAlpha = try c.decodeIfPresent(Double.self, forKey: .laneEmaAlpha) ?? d.laneEmaAlpha
        self.worldMemoryTTLSec = try c.decodeIfPresent(Double.self, forKey: .worldMemoryTTLSec) ?? d.worldMemoryTTLSec
        self.rStickYawRateRadPerSec = try c.decodeIfPresent(Double.self, forKey: .rStickYawRateRadPerSec) ?? d.rStickYawRateRadPerSec
        self.obstacleGroundResThresh = try c.decodeIfPresent(Double.self, forKey: .obstacleGroundResThresh) ?? d.obstacleGroundResThresh
        self.rayClearStrength = try c.decodeIfPresent(Double.self, forKey: .rayClearStrength) ?? d.rayClearStrength
        self.depthNormEmaAlpha = try c.decodeIfPresent(Double.self, forKey: .depthNormEmaAlpha) ?? d.depthNormEmaAlpha
    }

    public func clamped() -> BEVTuningConfig {
        BEVTuningConfig(
            pinholeScale: max(0.70, min(2.00, pinholeScale)),
            cameraOffsetM: max(1.0, min(10.0, cameraOffsetM)),
            laneWidthMinM: max(1.5, min(5.0, laneWidthMinM)),
            laneWidthMaxM: max(5.0, min(18.0, laneWidthMaxM)),
            pinholeWidthWeight: max(0.0, min(1.0, pinholeWidthWeight)),
            laneEmaAlpha: max(0.10, min(0.90, laneEmaAlpha)),
            worldMemoryTTLSec: max(1.5, min(30.0, worldMemoryTTLSec)),
            rStickYawRateRadPerSec: max(0.35, min(3.5, rStickYawRateRadPerSec)),
            obstacleGroundResThresh: max(0.030, min(0.180, obstacleGroundResThresh)),
            rayClearStrength: max(0.0, min(1.50, rayClearStrength)),
            depthNormEmaAlpha: max(0.05, min(0.80, depthNormEmaAlpha))
        )
    }

    public func toDictionary() -> [String: Any] {
        [
            "pinholeScale": round(pinholeScale * 1000) / 1000,
            "cameraOffsetM": round(cameraOffsetM * 100) / 100,
            "laneWidthMinM": round(laneWidthMinM * 100) / 100,
            "laneWidthMaxM": round(laneWidthMaxM * 100) / 100,
            "pinholeWidthWeight": round(pinholeWidthWeight * 100) / 100,
            "laneEmaAlpha": round(laneEmaAlpha * 100) / 100,
            "worldMemoryTTLSec": round(worldMemoryTTLSec * 100) / 100,
            "rStickYawRateRadPerSec": round(rStickYawRateRadPerSec * 1000) / 1000,
            "obstacleGroundResThresh": round(obstacleGroundResThresh * 1000) / 1000,
            "rayClearStrength": round(rayClearStrength * 100) / 100,
            "depthNormEmaAlpha": round(depthNormEmaAlpha * 100) / 100
        ]
    }
}

/// Thread-safe singleton store that hot-reloads `config/bev_tuning.json` whenever its
/// modification timestamp changes (checked at most every 0.5s — zero I/O overhead on 60 FPS loops).
public final class BEVTuningStore: @unchecked Sendable {
    public static let shared = BEVTuningStore()
    public static var defaultFilePath: String {
        if let envRoot = ProcessInfo.processInfo.environment["PS5_STUDIO_ROOT"], !envRoot.isEmpty {
            return "\(envRoot)/config/bev_tuning.json"
        }
        if let projectDir = Bundle.main.infoDictionary?["PS5StudioProjectDir"] as? String,
           !projectDir.isEmpty,
           FileManager.default.fileExists(atPath: projectDir) {
            return "\(projectDir)/config/bev_tuning.json"
        }
        return "\(FileManager.default.currentDirectoryPath)/config/bev_tuning.json"
    }

    private let lock = NSLock()
    private var config: BEVTuningConfig = .default
    private var lastStatCheckAt: TimeInterval = 0
    private var lastFileMtime: Date? = nil

    private init() {
        _ = reloadIfChanged(force: true)
    }

    /// Fast lock-protected read used by `FSDPerceptionEngine`, `EgoWorldMemory`, and `BEVDeadReckoningTransform`.
    public var current: BEVTuningConfig {
        let now = Date().timeIntervalSinceReferenceDate
        let shouldCheck = lock.withLock { () -> Bool in
            if (now - lastStatCheckAt) >= 0.5 {
                lastStatCheckAt = now
                return true
            }
            return false
        }
        if shouldCheck {
            _ = reloadIfChanged(force: false)
        }
        return lock.withLock { config }
    }

    @discardableResult
    public func reloadIfChanged(force: Bool = false) -> Bool {
        let url = URL(fileURLWithPath: Self.defaultFilePath)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let mtime = attrs[.modificationDate] as? Date else {
            return false
        }
        let needsRead = lock.withLock { force || lastFileMtime != mtime }
        guard needsRead else { return false }
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode(BEVTuningConfig.self, from: data) else {
            return false
        }
        let safe = decoded.clamped()
        lock.withLock {
            config = safe
            lastFileMtime = mtime
        }
        return true
    }

    /// Updates tuning values from API/UI and persists immediately to `config/bev_tuning.json`.
    @discardableResult
    public func update(from dict: [String: Any]) -> BEVTuningConfig {
        var next = lock.withLock { config }
        if let v = dict["pinholeScale"] as? Double { next.pinholeScale = v }
        if let v = dict["cameraOffsetM"] as? Double { next.cameraOffsetM = v }
        if let v = dict["laneWidthMinM"] as? Double { next.laneWidthMinM = v }
        if let v = dict["laneWidthMaxM"] as? Double { next.laneWidthMaxM = v }
        if let v = dict["pinholeWidthWeight"] as? Double { next.pinholeWidthWeight = v }
        if let v = dict["laneEmaAlpha"] as? Double { next.laneEmaAlpha = v }
        if let v = dict["worldMemoryTTLSec"] as? Double { next.worldMemoryTTLSec = v }
        if let v = dict["rStickYawRateRadPerSec"] as? Double { next.rStickYawRateRadPerSec = v }
        if let v = dict["obstacleGroundResThresh"] as? Double { next.obstacleGroundResThresh = v }
        if let v = dict["rayClearStrength"] as? Double { next.rayClearStrength = v }
        if let v = dict["depthNormEmaAlpha"] as? Double { next.depthNormEmaAlpha = v }
        let safe = next.clamped()
        save(safe)
        return safe
    }

    public func resetToDefaults() -> BEVTuningConfig {
        save(.default)
        return .default
    }

    private func save(_ value: BEVTuningConfig) {
        let url = URL(fileURLWithPath: Self.defaultFilePath)
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(value) {
            try? data.write(to: url, options: .atomic)
        }
        let mtime = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        lock.withLock {
            config = value
            lastFileMtime = mtime
        }
    }
}
