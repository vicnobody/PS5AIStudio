import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

public struct VehicleFineLabel: Sendable, Codable, Equatable {
    public var rawLabel: String
    public var zhLabel: String
    public var confidence: Double
    public var updatedAt: TimeInterval

    public func toDictionary() -> [String: Any] {
        [
            "rawLabel": rawLabel,
            "zhLabel": zhLabel,
            "confidence": round(confidence * 1000) / 1000,
            "updatedAt": round(updatedAt * 100) / 100
        ]
    }
}

/// Lazily loads `FastViTT8F16.mlmodelc` on ANE (`.cpuAndNeuralEngine`) to assign
/// fine-grained vehicle subtypes to YOLO-tracked vehicle boxes, cached & majority-voted
/// per `trackId` so each car is only classified when new, stale, or much closer.
public final class FastViTVehicleClassifier: @unchecked Sendable {
    private let lock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var mlModel: MLModel?
    private var attemptedLoad = false
    private var loadedModelName = ""

    private struct CacheEntry {
        var best: VehicleFineLabel
        var area: Double
        var votes: [String: Double]
    }

    private var cache: [Int: CacheEntry] = [:]

    /// Curated ImageNet-1000 vehicle whitelist mapped to concise Traditional Chinese labels.
    /// Matching checks lowercase substring against the first alias (or full label).
    private static let whitelist: [(needle: String, zh: String)] = [
        ("police van", "警用廂車"),
        ("ambulance", "救護車"),
        ("fire engine", "消防車"),
        ("sports car", "跑車"),
        ("convertible", "敞篷車"),
        ("racer", "賽車"),
        ("limousine", "禮車"),
        ("cab", "計程車"),
        ("taxi", "計程車"),
        ("jeep", "越野車"),
        ("beach wagon", "旅行車"),
        ("minivan", "休旅廂車"),
        ("pickup", "皮卡"),
        ("tow truck", "拖吊車"),
        ("moving van", "搬家貨車"),
        ("trailer truck", "聯結貨車"),
        ("garbage truck", "垃圾車"),
        ("school bus", "校車"),
        ("minibus", "小巴"),
        ("trolleybus", "公車"),
        ("forklift", "叉車"),
        ("tractor", "牽引車"),
        ("harvester", "工程車"),
        ("moped", "輕型機車"),
        ("motor scooter", "速克達"),
        ("mountain bike", "腳踏車"),
        ("speedboat", "快艇"),
        ("motorboat", "汽艇")
    ]

    public static func matchWhitelist(_ rawLabel: String) -> String? {
        let low = rawLabel.lowercased()
        for (needle, zh) in whitelist {
            if low.hasPrefix(needle) || low.contains(", \(needle)") || low == needle {
                return zh
            }
        }
        return nil
    }

    public init() {}

    public var isLoaded: Bool {
        lock.withLock { mlModel != nil }
    }

    public func unload() {
        lock.withLock {
            mlModel = nil
            attemptedLoad = false
            loadedModelName = ""
            cache.removeAll()
        }
    }

    public func loadIfPresent() {
        lock.withLock {
            if attemptedLoad || mlModel != nil { return }
            attemptedLoad = true
            var candidates: [URL] = []
            if let envRoot = ProcessInfo.processInfo.environment["PS5_STUDIO_ROOT"], !envRoot.isEmpty {
                candidates.append(URL(fileURLWithPath: envRoot).appendingPathComponent("models/FastViTT8F16.mlmodelc"))
                candidates.append(URL(fileURLWithPath: envRoot).appendingPathComponent("models/FastViTT8F16.mlpackage"))
            }
            if let projectDir = Bundle.main.infoDictionary?["PS5StudioProjectDir"] as? String, !projectDir.isEmpty {
                candidates.append(URL(fileURLWithPath: projectDir).appendingPathComponent("models/FastViTT8F16.mlmodelc"))
                candidates.append(URL(fileURLWithPath: projectDir).appendingPathComponent("models/FastViTT8F16.mlpackage"))
            }
            candidates.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("models/FastViTT8F16.mlmodelc"))
            candidates.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("models/FastViTT8F16.mlpackage"))
            guard let url = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
                return
            }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            let loadURL: URL
            if url.pathExtension.lowercased() == "mlpackage",
               let compiled = try? MLModel.compileModel(at: url) {
                loadURL = compiled
            } else {
                loadURL = url
            }
            if let model = try? MLModel(contentsOf: loadURL, configuration: cfg) {
                mlModel = model
                loadedModelName = url.lastPathComponent
            }
        }
    }

    public func cachedLabel(for trackId: Int) -> VehicleFineLabel? {
        lock.withLock { cache[trackId]?.best }
    }

    public func allCachedLabels() -> [Int: VehicleFineLabel] {
        lock.withLock { cache.mapValues { $0.best } }
    }

    /// Runs `FastViT-T8` on at most `maxPerFrame` vehicle tracks that need classification/refresh.
    /// Returns `[trackId: VehicleFineLabel]` including cached results for active tracks.
    public func classifyTracks(
        pixelBuffer: CVPixelBuffer,
        tracks: [LightweightTrack],
        now: TimeInterval,
        maxPerFrame: Int = 2
    ) -> [Int: VehicleFineLabel] {
        let model: MLModel? = lock.withLock { mlModel }
        guard let model else {
            return lock.withLock {
                var out: [Int: VehicleFineLabel] = [:]
                for t in tracks {
                    if let c = cache[t.trackId]?.best { out[t.trackId] = c }
                }
                return out
            }
        }

        let vehicleLabels: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle", "boat"]
        let candidates = tracks
            .filter { vehicleLabels.contains($0.label.lowercased()) && $0.box.width > 0.04 && $0.box.height > 0.04 }
            .sorted { ($0.box.width * $0.box.height) > ($1.box.width * $1.box.height) }

        var toRun: [LightweightTrack] = []
        lock.withLock {
            let activeIds = Set(tracks.map { $0.trackId })
            // Keep stale cache briefly for off-screen re-association, prune only after 20s
            cache = cache.filter { activeIds.contains($0.key) || (now - $0.value.best.updatedAt) < 20.0 }
            for t in candidates {
                let area = Double(t.box.width * t.box.height)
                if let entry = cache[t.trackId] {
                    let stale = (now - entry.best.updatedAt) >= 0.85
                    let grew = area >= entry.area * 1.28
                    if !stale && !grew { continue }
                }
                toRun.append(t)
                if toRun.count >= maxPerFrame { break }
            }
        }

        let imgW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let imgH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let fullCI = CIImage(cvPixelBuffer: pixelBuffer)

        for t in toRun {
            // Convert top-left normalized box to CoreImage bottom-left pixel rect with small margin
            let padX = t.box.width * 0.08
            let padY = t.box.height * 0.08
            let x1 = max(0, (t.box.minX - padX) * imgW)
            let x2 = min(imgW, (t.box.maxX + padX) * imgW)
            let topY = max(0, (t.box.minY - padY) * imgH)
            let botY = min(imgH, (t.box.maxY + padY) * imgH)
            let ciRect = CGRect(x: x1, y: max(0, imgH - botY), width: max(16, x2 - x1), height: max(16, botY - topY))

            guard let cropPB = renderSquare256(source: fullCI, cropRect: ciRect) else { continue }
            guard let input = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: cropPB)]),
                  let out = try? model.prediction(from: input) else { continue }

            // Search top probabilities in `classLabel_probs` for the highest-scoring vehicle whitelist match.
            var pickedRaw: String? = nil
            var pickedZh: String? = nil
            var pickedProb: Double = 0
            if let probs = out.featureValue(for: "classLabel_probs")?.dictionaryValue as? [String: Double] {
                for (lbl, p) in probs where p > pickedProb && p >= 0.04 {
                    if let zh = Self.matchWhitelist(lbl) {
                        pickedRaw = lbl
                        pickedZh = zh
                        pickedProb = p
                    }
                }
            }
            if pickedRaw == nil, let topLbl = out.featureValue(for: "classLabel")?.stringValue,
               let zh = Self.matchWhitelist(topLbl) {
                pickedRaw = topLbl
                pickedZh = zh
                pickedProb = 0.25
            }
            guard let raw = pickedRaw, let zh = pickedZh else { continue }
            let area = Double(t.box.width * t.box.height)

            lock.withLock {
                var entry = cache[t.trackId] ?? CacheEntry(
                    best: VehicleFineLabel(rawLabel: raw, zhLabel: zh, confidence: pickedProb, updatedAt: now),
                    area: area,
                    votes: [:]
                )
                // Decay previous votes slightly so changing views can update cleanly
                for k in entry.votes.keys {
                    entry.votes[k] = (entry.votes[k] ?? 0) * 0.72
                }
                entry.votes[zh, default: 0] += pickedProb
                entry.area = max(entry.area, area)
                if let topVote = entry.votes.max(by: { $0.value < $1.value }) {
                    entry.best = VehicleFineLabel(
                        rawLabel: raw,
                        zhLabel: topVote.key,
                        confidence: min(1.0, max(pickedProb, entry.best.confidence * 0.85)),
                        updatedAt: now
                    )
                }
                cache[t.trackId] = entry
            }
        }

        return lock.withLock {
            var out: [Int: VehicleFineLabel] = [:]
            for t in tracks {
                if let c = cache[t.trackId]?.best { out[t.trackId] = c }
            }
            return out
        }
    }

    private func renderSquare256(source: CIImage, cropRect: CGRect) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, 256, 256, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let targetPB = pb else { return nil }
        let sx = 256.0 / max(1.0, cropRect.width)
        let sy = 256.0 / max(1.0, cropRect.height)
        let cropped = source
            .cropped(to: cropRect)
            .transformed(by: CGAffineTransform(translationX: -cropRect.origin.x, y: -cropRect.origin.y))
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        ciContext.render(cropped, to: targetPB)
        return targetPB
    }
}

public struct WorldMemoryEntity: Sendable, Codable, Equatable {
    public let trackId: Int
    public var yoloLabel: String
    public var fineLabelZh: String
    public var fineLabelRaw: String
    public var fineConf: Double
    public var clipTag: String
    /// Relative lateral coordinate in meters (+ right, - left).
    public var xRightM: Double
    /// Relative forward coordinate in meters (+ ahead, - behind).
    public var zForwardM: Double
    public var ttcSeconds: Double?
    public var confidence: Double
    public var visible: Bool
    public var lastSeenAt: TimeInterval

    public var distanceM: Double {
        hypot(xRightM, zForwardM)
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "trackId": trackId,
            "yoloLabel": yoloLabel,
            "fineLabelZh": fineLabelZh,
            "fineLabelRaw": fineLabelRaw,
            "fineConf": round(fineConf * 1000) / 1000,
            "clipTag": clipTag,
            "xRightM": round(xRightM * 100) / 100,
            "zForwardM": round(zForwardM * 100) / 100,
            "distanceM": round(distanceM * 100) / 100,
            "confidence": round(confidence * 1000) / 1000,
            "visible": visible,
            "lastSeenAt": round(lastSeenAt * 100) / 100
        ]
        if let ttc = ttcSeconds {
            d["ttcSeconds"] = round(ttc * 100) / 100
        } else {
            d["ttcSeconds"] = NSNull()
        }
        return d
    }
}

/// Ego-centric 2D/BEV world memory that persists YOLO + FastViT-T8 vehicle labels
/// across brief occlusions and camera/vehicle turns using inverse 2D rotation (`Δyaw`)
/// and forward translation (`Δz`).
/// Pure 60 FPS dead-reckoning transform applied between real ANE perception snapshots.
/// Immediately rotates/translates all remembered BEV points from live DualSense `R` (camera yaw),
/// `L` (steer / walk), and `R2/L2` (throttle / reverse) inputs so the circular BEV stays fluid at 60 FPS
/// without waiting for DepthAnything / YOLO to finish their next frame.
public struct BEVDeadReckoningTransform: Sendable, Equatable {
    public let deltaYawRad: Double
    public let deltaForwardM: Double
    public let cosYaw: Double
    public let sinYaw: Double
    public let headingOffsetDeg: Double
    public let dtSec: Double

    public static let identity = BEVDeadReckoningTransform(
        deltaYawRad: 0, deltaForwardM: 0, cosYaw: 1, sinYaw: 0, headingOffsetDeg: 0, dtSec: 0
    )

    public static func compute(
        snapshotTimestamp: TimeInterval,
        now: TimeInterval,
        rightStickX: Double,
        leftStickX: Double,
        leftStickY: Double,
        r2: Int,
        l2: Int,
        isDriving: Bool,
        maxExtrapolateSec: Double = 0.65
    ) -> BEVDeadReckoningTransform {
        guard snapshotTimestamp > 0 else { return .identity }
        let dt = max(0.0, min(maxExtrapolateSec, now - snapshotTimestamp))
        guard dt > 0.0005 else { return .identity }

        let rx = abs(rightStickX) > 0.05 ? max(-1.0, min(1.0, rightStickX)) : 0.0
        let lx = abs(leftStickX) > 0.05 ? max(-1.0, min(1.0, leftStickX)) : 0.0
        let ly = abs(leftStickY) > 0.08 ? max(-1.0, min(1.0, leftStickY)) : 0.0

        // Speed estimate (driving: R2 throttle / L2 brake-reverse; on-foot: -leftStickY = forward)
        let speedMps: Double
        if isDriving {
            speedMps = (Double(max(0, min(255, r2))) / 255.0) * 14.0
                - (Double(max(0, min(255, l2))) / 255.0) * 6.0
        } else if ly < 0 {
            speedMps = -ly * 3.8
        } else if ly > 0 {
            speedMps = -ly * 2.4
        } else {
            speedMps = 0.0
        }

        // Right stick X immediately feeds back camera yaw (hot-tunable via config/bev_tuning.json);
        // when driving with speed, left stick steering also gently contributes yaw.
        let yawRate = BEVTuningStore.shared.current.rStickYawRateRadPerSec
        let rYawRate = rx * yawRate
        let lYawRate = (isDriving && abs(speedMps) > 0.5) ? (lx * 0.85 * min(1.0, abs(speedMps) / 10.0)) : 0.0
        let dYaw = (rYawRate + lYawRate) * dt
        let dFwd = speedMps * dt
        return BEVDeadReckoningTransform(
            deltaYawRad: dYaw,
            deltaForwardM: dFwd,
            cosYaw: cos(dYaw),
            sinYaw: sin(dYaw),
            headingOffsetDeg: dYaw * 180.0 / .pi,
            dtSec: dt
        )
    }

    /// Transforms an ego-relative `(latM, distM)` point into the extrapolated current-frame pose.
    /// Turning right (`deltaYawRad > 0`) shifts stationary world objects to the left (`-latM`).
    public func apply(latM: Double, distM: Double) -> (latM: Double, distM: Double) {
        let nx = latM * cosYaw - distM * sinYaw
        let nz = latM * sinYaw + distM * cosYaw - deltaForwardM
        return (nx, nz)
    }
}

public final class EgoWorldMemory: @unchecked Sendable {
    private let lock = NSLock()
    private var entities: [Int: WorldMemoryEntity] = [:]
    // Persist remembered surrounding cars/people for 24s across 360° scans & off-screen wall detours!
    private let ttlSeconds: TimeInterval = 24.0

    public init() {}

    public func reset() {
        lock.withLock { entities.removeAll() }
    }

    /// Updates memory with ego motion (`deltaYawRad > 0` = turning right, `deltaForwardM > 0` = moving forward)
    /// and merges current frame's visible tracks, FastViT-T8 vehicle subtypes, and optional CLIP/FSD context.
    public func update(
        tracks: [LightweightTrack],
        detectedObjects: [DetectedSceneObject],
        vehicleLabels: [Int: VehicleFineLabel],
        fsdObstacles: [FSDDetectedObstacle],
        clipTopTag: String,
        deltaYawRad: Double,
        deltaForwardM: Double,
        now: TimeInterval
    ) -> [WorldMemoryEntity] {
        let cosY = cos(deltaYawRad)
        let sinY = sin(deltaYawRad)

        return lock.withLock {
            // 1. Apply inverse ego-motion transform to every remembered entity (including off-screen ones!)
            // Turning right (+deltaYawRad) shifts stationary world points to the left (-x).
            let liveTTL = max(6.0, BEVTuningStore.shared.current.worldMemoryTTLSec)
            for id in Array(entities.keys) {
                guard var e = entities[id] else { continue }
                let age = now - e.lastSeenAt
                if age > liveTTL {
                    entities.removeValue(forKey: id)
                    continue
                }
                let x = e.xRightM
                let z = e.zForwardM
                e.xRightM = x * cosY - z * sinY
                e.zForwardM = x * sinY + z * cosY - deltaForwardM
                e.visible = false
                e.confidence = max(0.05, e.confidence * 0.965)
                entities[id] = e
            }

            // 2. Merge visible tracks with best distance estimate from FSD or YOLO depthOpenPct
            //    Skip player's own 3rd-person body (person) and player's own car so ego never self-blocks in BEV!
            let vehicleSet: Set<String> = ["car", "truck", "bus", "motorcycle", "bicycle"]
            for t in tracks {
                let lblLow = t.label.lowercased()
                let cx = Double(t.box.midX)
                let y2 = Double(t.box.maxY)
                let bw = Double(t.box.width)
                let bh = Double(t.box.height)
                if lblLow == "person" && cx >= 0.16 && cx <= 0.72 && y2 >= 0.70 && bh >= 0.26 {
                    continue
                }
                if vehicleSet.contains(lblLow) && cx >= 0.28 && cx <= 0.72 && y2 >= 0.72 && bw >= 0.14 {
                    continue
                }
                let estDist: Double = {
                    // Prefer matched FSD obstacle inside same X band
                    if let fsd = fsdObstacles.first(where: { abs($0.cx - cx) < 0.14 && $0.distM > 0.5 && $0.distM < 60 }) {
                        return fsd.distM
                    }
                    if let obj = detectedObjects.first(where: {
                        abs(($0.x + $0.w * 0.5) - cx) < 0.10 && $0.label.lowercased() == t.label.lowercased()
                    }) {
                        return max(1.5, Double(100 - obj.depthOpenPct) * 0.30)
                    }
                    return max(2.0, 22.0 - Double(t.box.height) * 28.0)
                }()
                // Horizontal FOV approximation ~68 deg => lateral offset ~ dist * (cx-0.5) * 1.35
                let lateral = estDist * (cx - 0.5) * 1.35
                let forward = max(0.5, estDist)
                let fine = vehicleLabels[t.trackId]

                if var existing = entities[t.trackId] {
                    // Rapid visual recalibration on visible tracks (0.18 old + 0.82 live) so BEV never drifts behind (R) turns
                    existing.xRightM = existing.xRightM * 0.18 + lateral * 0.82
                    existing.zForwardM = existing.zForwardM * 0.18 + forward * 0.82
                    existing.yoloLabel = t.label
                    if let fine {
                        existing.fineLabelZh = fine.zhLabel
                        existing.fineLabelRaw = fine.rawLabel
                        existing.fineConf = fine.confidence
                    }
                    if !clipTopTag.isEmpty && existing.clipTag.isEmpty {
                        existing.clipTag = clipTopTag
                    }
                    existing.ttcSeconds = t.ttcSeconds
                    existing.confidence = min(1.0, max(existing.confidence, t.confidence))
                    existing.visible = true
                    existing.lastSeenAt = now
                    entities[t.trackId] = existing
                } else {
                    // Try re-associating an off-screen entity near predicted (lateral, forward) with same class
                    var reassociatedId: Int? = nil
                    for (oid, oe) in entities where !oe.visible && oe.yoloLabel.lowercased() == t.label.lowercased() {
                        if hypot(oe.xRightM - lateral, oe.zForwardM - forward) <= 4.5 {
                            reassociatedId = oid
                            break
                        }
                    }
                    let inherited = reassociatedId.flatMap { entities.removeValue(forKey: $0) }
                    entities[t.trackId] = WorldMemoryEntity(
                        trackId: t.trackId,
                        yoloLabel: t.label,
                        fineLabelZh: fine?.zhLabel ?? inherited?.fineLabelZh ?? "",
                        fineLabelRaw: fine?.rawLabel ?? inherited?.fineLabelRaw ?? "",
                        fineConf: fine?.confidence ?? inherited?.fineConf ?? 0,
                        clipTag: !clipTopTag.isEmpty ? clipTopTag : (inherited?.clipTag ?? ""),
                        xRightM: lateral,
                        zForwardM: forward,
                        ttcSeconds: t.ttcSeconds,
                        confidence: max(t.confidence, inherited?.confidence ?? 0),
                        visible: true,
                        lastSeenAt: now
                    )
                }
            }

            return entities.values
                .sorted { $0.distanceM < $1.distanceM }
        }
    }

    public func snapshot() -> [WorldMemoryEntity] {
        lock.withLock { entities.values.sorted { $0.distanceM < $1.distanceM } }
    }

    /// Returns the nearest remembered interactable vehicle in 360° world memory (EVEN IF currently off-screen!),
    /// powering the Short-Term Goal Loop (e.g., walk around red walls toward a remembered car behind/beside ego).
    public func nearestRememberedVehicle(maxDistM: Double = 14.0) -> WorldMemoryEntity? {
        let vehSet: Set<String> = ["car", "truck", "bus", "motorcycle"]
        return lock.withLock {
            entities.values
                .filter { vehSet.contains($0.yoloLabel.lowercased()) && $0.distanceM >= 1.0 && $0.distanceM <= maxDistM }
                .min { $0.distanceM < $1.distanceM }
        }
    }

    public static func runSelfTest() -> [String: Any] {
        let mem = EgoWorldMemory()
        let t0: TimeInterval = 100.0
        let track = LightweightTrack(
            trackId: 7,
            label: "car",
            box: CGRect(x: 0.45, y: 0.45, width: 0.10, height: 0.15),
            vx: 0, vy: 0, confidence: 0.90, age: 3, hits: 3, timeSinceUpdate: 0, ttcSeconds: 2.1
        )
        let fine = VehicleFineLabel(rawLabel: "sports car", zhLabel: "跑車", confidence: 0.82, updatedAt: t0)
        let obj = DetectedSceneObject(
            label: "car", confidence: 0.90,
            x: 0.45, y: 0.45, w: 0.10, h: 0.15,
            zone: "C", distanceTag: "MID", depthOpenPct: 67
        )
        _ = mem.update(
            tracks: [track], detectedObjects: [obj], vehicleLabels: [7: fine],
            fsdObstacles: [], clipTopTag: "car_rear_drive",
            deltaYawRad: 0, deltaForwardM: 0, now: t0
        )

        // Turn right by 30 deg (+pi/6) and drive forward 2m with object leaving screen
        let afterTurn = mem.update(
            tracks: [], detectedObjects: [], vehicleLabels: [:],
            fsdObstacles: [], clipTopTag: "",
            deltaYawRad: .pi / 6.0, deltaForwardM: 2.0, now: t0 + 0.5
        )
        let kept = afterTurn.first(where: { $0.trackId == 7 })
        let labelPersisted = kept?.fineLabelZh == "跑車"
        let movedLeft = (kept?.xRightM ?? 0) < -3.0
        let offscreenRetained = (kept != nil) && (kept?.visible == false)

        // After configured TTL, entity expires
        let liveTTL = max(6.0, BEVTuningStore.shared.current.worldMemoryTTLSec)
        let afterExpire = mem.update(
            tracks: [], detectedObjects: [], vehicleLabels: [:],
            fsdObstacles: [], clipTopTag: "",
            deltaYawRad: 0, deltaForwardM: 0, now: t0 + liveTTL + 2.0
        )
        let expiredCleanly = afterExpire.isEmpty

        let whitelistOk = (FastViTVehicleClassifier.matchWhitelist("police van") == "警用廂車")
            && (FastViTVehicleClassifier.matchWhitelist("golden retriever") == nil)

        // Verify 60 FPS dead-reckoning R-stick + throttle feedback using live yawRate config
        let yawRate = BEVTuningStore.shared.current.rStickYawRateRadPerSec
        let expectedHeadingDeg = (yawRate * 0.25) * 180.0 / .pi
        let dr = BEVDeadReckoningTransform.compute(
            snapshotTimestamp: t0, now: t0 + 0.25,
            rightStickX: 1.0, leftStickX: 0.0, leftStickY: 0.0,
            r2: 255, l2: 0, isDriving: true
        )
        let drPt = dr.apply(latM: 0.0, distM: 10.0)
        let rStickFeedbackOk = drPt.latM < -1.0 && drPt.distM < 8.0 && dr.headingOffsetDeg > max(5.0, expectedHeadingDeg * 0.8)

        let passed = labelPersisted && movedLeft && offscreenRetained && expiredCleanly && whitelistOk && rStickFeedbackOk
        return [
            "passed": passed,
            "labelPersisted": labelPersisted,
            "movedLeftOnRightTurn": movedLeft,
            "offscreenRetained": offscreenRetained,
            "expiredCleanly": expiredCleanly,
            "whitelistOk": whitelistOk,
            "rStickFeedbackOk": rStickFeedbackOk,
            "drLatAfterRightStick": round(drPt.latM * 100) / 100,
            "drDistAfterThrottle": round(drPt.distM * 100) / 100,
            "drHeadingDeg": round(dr.headingOffsetDeg * 10) / 10,
            "afterTurnXRightM": kept.map { round($0.xRightM * 100) / 100 } ?? 0,
            "afterTurnZForwardM": kept.map { round($0.zForwardM * 100) / 100 } ?? 0
        ]
    }
}
