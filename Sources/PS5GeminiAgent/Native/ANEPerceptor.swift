import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation
import Vision

/// A detected game-world object (person, car, truck, bike, boat, aircraft, traffic light, animal)
/// decomposed in <6ms on Apple M4 ANE via YOLO11n CoreML.
public struct DetectedSceneObject: Codable, Equatable, Sendable, Identifiable {
    public var id: String { "\(label)_\(Int(x * 100))_\(Int(y * 100))" }
    public let label: String
    public let confidence: Double
    /// Top-left normalized bounding box in [0, 1].
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
    public let zone: String        // "L" | "C" | "R"
    public let distanceTag: String // "NEAR" | "MID" | "FAR"
    public let depthOpenPct: Int   // 0 (touching) ... 100 (far away)

    public var x2: Double { min(1.0, x + w) }
    public var y2: Double { min(1.0, y + h) }

    public var isVehicle: Bool {
        ["car", "truck", "bus", "motorcycle", "bicycle", "boat", "airplane", "train"].contains(label.lowercased())
    }
}

/// A salient Point of Interest (POI) region found by Vision Attention Saliency on Apple M4 ANE.
public struct ScenePOI: Codable, Equatable, Sendable, Identifiable {
    public var id: String { "\(label)_\(Int(x * 100))_\(Int(y * 100))" }
    public let label: String
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
}

/// Real-time 150-class ADE20K semantic scene surface snapshot from `yolo26n-sem-ade20k_fast64.mlmodelc` (~5.6ms on ANE).
/// Detects large-area regions that bounding-box YOLO cannot: water, sea, river, lake, sky, road, sidewalk, grass/terrain, walls/buildings, and trees.
public struct SemanticSceneSnapshot: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let modelLoaded: Bool
    public let latencyMs: Int
    public let waterPct: Double          // water(21) + sea(26) + river(60) + pool(109) + waterfall(113) + lake(128)
    public let seaPct: Double            // sea(26)
    public let skyPct: Double            // sky(2)
    public let roadPct: Double           // road(6)
    public let sidewalkPct: Double       // sidewalk(11)
    public let grassTerrainPct: Double   // grass(9) + earth(13) + field(29) + sand(46) + hill(68)
    public let buildingWallPct: Double   // wall(0) + building(1) + house(25) + skyscraper(48)
    public let treeVegPct: Double        // tree(4) + plant(17) + palm(72)
    public let waterAheadHazard: Bool    // >= 14% water/sea/river/lake in forward bottom-center driving corridor
    public let summaryZh: String

    public static let empty = SemanticSceneSnapshot(
        timestamp: 0, modelLoaded: false, latencyMs: 0,
        waterPct: 0, seaPct: 0, skyPct: 0, roadPct: 0, sidewalkPct: 0,
        grassTerrainPct: 0, buildingWallPct: 0, treeVegPct: 0,
        waterAheadHazard: false, summaryZh: ""
    )

    public func toDictionary() -> [String: Any] {
        [
            "timestamp": timestamp,
            "modelLoaded": modelLoaded,
            "latencyMs": latencyMs,
            "waterPct": round(waterPct * 10) / 10,
            "seaPct": round(seaPct * 10) / 10,
            "skyPct": round(skyPct * 10) / 10,
            "roadPct": round(roadPct * 10) / 10,
            "sidewalkPct": round(sidewalkPct * 10) / 10,
            "grassTerrainPct": round(grassTerrainPct * 10) / 10,
            "buildingWallPct": round(buildingWallPct * 10) / 10,
            "treeVegPct": round(treeVegPct * 10) / 10,
            "waterAheadHazard": waterAheadHazard,
            "summaryZh": summaryZh
        ]
    }
}

/// Combined real-time Apple Neural Engine (ANE) perception snapshot computed directly on `CVPixelBuffer`
/// with ZERO screenshot / JPEG overhead!
public struct ANEPerceptionResult: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    // 1. Character Centering (VNDetectHumanRectanglesRequest on ANE)
    public let characterDetected: Bool
    public let characterCenterX: Double       // 0.0 (left) ... 0.5 (center) ... 1.0 (right)
    public let characterCenterY: Double       // 0.0 (bottom) ... 1.0 (top)
    public let characterBoxX: Double          // Normalized top-left box for visual debug overlay
    public let characterBoxY: Double
    public let characterBoxW: Double
    public let characterBoxH: Double
    public let cameraCenterRightX: Int16      // Right-stick X PID to keep character centered!
    public let humanCount: Int

    // 2. On-Screen Button Prompt OCR + Dedicated QTE / Minigame Detector (VNRecognizeTextRequest on ANE)
    public let promptDetected: Bool
    public let promptText: String
    public let promptSuggestedButton: String  // "triangle" | "cross" | "circle" | "square" | "l1" | "r1" | "focus" | "none"
    public let ocrTextCount: Int
    public let allOCRTexts: [String]          // Full list of crisp OCR strings detected on screen for readable Debug HUD
    /// Dedicated Layer-0 QTE / Minigame classification:
    /// "none" | "mash_square" (carjack/grapple struggle) | "lockpick_r" | "lockpick_l" | "key_cloner"
    public let qteType: String

    // 3. 3D Road Depth (DepthAnythingV2SmallF16 CoreML on ANE)
    public let depthAvailable: Bool
    public let depthLeftOpen: Double          // 0.0 (close obstacle) ... 1.0 (far open road)
    public let depthCenterOpen: Double
    public let depthRightOpen: Double
    public let depthGrid3x3: [Double]         // 9-cell openness [TL,TC,TR, ML,MC,MR, BL,BC,BR]
    public let depthBins15: [Double]          // 15 horizontal forward road-band depth openness bins (0=close obstacle .. 1=deepest open)
    public let depthSteerBias: Double         // -1.0 (steer left) ... +1.0 (steer right) toward deepest open path
    public let frontCollisionRisk: Bool
    public let depthFPS: Double               // Rolling real-time DepthAnythingV2 completion FPS
    public let depthTTCSeconds: Double        // 3-frame stacked inverse-depth TTC from [D(t-2), D(t-1), D(t)] (99.0 = clear)

    // 4. Full Scene Decomposition: Objects (YOLO11n CoreML), Horizon/Lines, Saliency POIs & CV Action Mode
    public let detectedObjects: [DetectedSceneObject]
    public let saliencyPOIs: [ScenePOI]
    public let horizonDetected: Bool
    public let horizonAngleDeg: Double        // Roll tilt in degrees (useful for helicopter/plane & steep turns)
    public let cvMode: String                 // "driving" | "on_foot" | "flying" | "cracking_minigame" | "menu_or_cutscene" | "unknown"
    public let cvModeConfidence: Double
    public let cvModeReason: String

    public let visionLatencyMs: Int
    public let depthLatencyMs: Int
    public let objectLatencyMs: Int

    // 5. Lightweight CV Pack (<1.5ms: YOLO TTC Approach Tracker, HUD Health/Stars/WeaponWheel, Asphalt & Minimap Road Skeleton)
    public let lightweightCV: LightweightCVSnapshot
    // 6. Traditional CV Top-Right HUD Crop OCR values (cash / ammo / timer / distance / wanted info)
    public let topRightStatusTexts: [String]
    // 7. Top Compass Cardinal Heading ("N" | "E" | "S" | "W" | "") + normalized X (0.50 = dead center) + GPS Distance (meters) + Waypoint X + Cash USD
    public let compassCardinal: String
    public let compassCardinalX: Double
    public let gpsDistanceMeters: Double?
    public let gpsWaypointX: Double?
    public let hudCashUSD: Int?
    // 8. OC-SORT Lightweight Object Tracks, Sparse Optical Flow Camera Alignment & Traversability
    public let trackedObjects: [LightweightTrack]
    public let cameraAlignment: CameraAlignmentState
    public let traversability: TraversabilitySnapshot
    // 9. ANE Scene Fingerprint (dedup / loop detection) & 5-tile Batched Vision Encoder (FastViT/MobileCLIP ready)
    public let sceneFingerprint: SceneFingerprintSnapshot
    public let multiTileVision: MultiTileVisionSnapshot
    // 10. High-precision 214x120 Depth ground-plane residual obstacles + 12-band perspective lane corridor + S0 drop-in
    public let fsd: FSDPerceptionSnapshot
    // 11. Ego-centric BEV world memory with FastViT-T8 vehicle subtypes & yaw-compensated persistence
    public let worldMemory: [WorldMemoryEntity]
    // 12. YOLO26n-sem ADE20K 150-class semantic surface segmentation (water/sea/sky/road/sidewalk/terrain/wall/tree/stairs)
    public let semanticScene: SemanticSceneSnapshot
    // 13. Heading-Up Minimap VO + Rolling 60m×60m Log-Odds Bird's-Eye Occupancy Grid (red unclimbable walls, water, stairs & detour)
    public let occupancyGrid: OccupancyGridSnapshot
    // 14. Horizon + ADE20K SemSeg + Auto Temporal-Static Ego Mask + Nav-Coupled Dark-Depth Aim (always evades blocking cars!)
    public let horizonAim: HorizonDepthAimSnapshot

    public static let empty = ANEPerceptionResult(
        timestamp: 0,
        characterDetected: false, characterCenterX: 0.42, characterCenterY: 0.5,
        characterBoxX: 0, characterBoxY: 0, characterBoxW: 0, characterBoxH: 0,
        cameraCenterRightX: 0, humanCount: 0,
        promptDetected: false, promptText: "", promptSuggestedButton: "none", ocrTextCount: 0,
        allOCRTexts: [],
        qteType: "none",
        depthAvailable: false, depthLeftOpen: 1, depthCenterOpen: 1, depthRightOpen: 1,
        depthGrid3x3: [1, 1, 1, 1, 1, 1, 1, 1, 1],
        depthBins15: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        depthSteerBias: 0, frontCollisionRisk: false,
        depthFPS: 0, depthTTCSeconds: 99.0,
        detectedObjects: [], saliencyPOIs: [],
        horizonDetected: false, horizonAngleDeg: 0,
        cvMode: "unknown", cvModeConfidence: 0, cvModeReason: "",
        visionLatencyMs: 0, depthLatencyMs: 0, objectLatencyMs: 0,
        lightweightCV: .empty,
        topRightStatusTexts: [],
        compassCardinal: "",
        compassCardinalX: 0.5,
        gpsDistanceMeters: nil,
        gpsWaypointX: nil,
        hudCashUSD: nil,
        trackedObjects: [],
        cameraAlignment: .neutral,
        traversability: .clear,
        sceneFingerprint: .empty,
        multiTileVision: .empty,
        fsd: .empty,
        worldMemory: [],
        semanticScene: .empty,
        occupancyGrid: .empty,
        horizonAim: .empty
    )

    public var compactCVSummary: String {
        var parts: [String] = []
        if cvMode != "unknown" {
            parts.append("mode=\(cvMode)(\(Int(cvModeConfidence * 100))%)")
        }
        if !detectedObjects.isEmpty {
            let objList = detectedObjects.prefix(4).map { "\($0.label)@\($0.zone)(\($0.distanceTag))" }.joined(separator: ",")
            parts.append("obj=[\(objList)]")
        }
        if characterDetected {
            let offset = characterCenterX - 0.42
            let pos = abs(offset) < 0.08 ? "center" : (offset < 0 ? "left" : "right")
            parts.append(String(format: "char=%@(x=%.2f,n=%d)", pos, characterCenterX, humanCount))
        }
        if depthAvailable {
            parts.append(String(format: "depth3D=(L:%d%%,C:%d%%,R:%d%%,bias=%.2f%@)",
                                Int(depthLeftOpen * 100), Int(depthCenterOpen * 100), Int(depthRightOpen * 100),
                                depthSteerBias, frontCollisionRisk ? ",COLLISION!" : ""))
        }
        if promptDetected {
            parts.append("prompt=\"\(promptText.prefix(40))\"(btn=\(promptSuggestedButton))")
        }
        if lightweightCV.timestamp > 0 {
            parts.append(lightweightCV.jevStateLine)
        }
        if semanticScene.modelLoaded && !semanticScene.summaryZh.isEmpty {
            parts.append("sem=[\(semanticScene.summaryZh)\(semanticScene.waterAheadHazard ? " ⚠️WATER_AHEAD" : "")]")
        }
        if occupancyGrid.detourActive && !occupancyGrid.detourReasonZh.isEmpty {
            parts.append(String(format: "occ=[%@ steer=%+.2f redWalls=%d]", occupancyGrid.detourReasonZh, occupancyGrid.detourSteerX, occupancyGrid.redWallCount))
        } else if occupancyGrid.stairsAhead {
            parts.append("occ=[🪜STAIRS_PASSABLE]")
        }
        if horizonAim.available && !horizonAim.summaryZh.isEmpty {
            parts.append("horizon=[\(horizonAim.summaryZh)]")
        }
        return parts.joined(separator: " ")
    }
}

/// Zero-copy Apple Neural Engine (ANE) Perceptor & Scene Decomposer:
/// - `VNDetectHumanRectanglesRequest`: keeps player character centered in frame via Right Stick PID
/// - `VNRecognizeTextRequest(.fast)`: detects on-screen button prompts for Jev goal-consistency approval
/// - `VNDetectHorizonRequest` + `VNGenerateAttentionBasedSaliencyImageRequest`: horizon roll & top POIs
/// - `yolo11n.mlpackage` (CoreML ANE): <6ms 80-class object detection (cars, trucks, bikes, people, boats, aircraft)
/// - `DepthAnythingV2SmallF16.mlpackage` (CoreML ANE): 3D road depth & forward obstacle avoidance
public final class ANEPerceptor: @unchecked Sendable {
    public static var modelsDirectory: String {
        if let dir = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String, !dir.isEmpty {
            return "\(dir)/models"
        }
        return "\(FileManager.default.currentDirectoryPath)/models"
    }

    public static var defaultDepthModelPath: String { "\(modelsDirectory)/DepthAnythingV2SmallF16.mlpackage" }
    public static var compiledDepthModelPath: String { "\(modelsDirectory)/DepthAnythingV2SmallF16.mlmodelc" }
    public static var compiledYolo26ModelPath: String { "\(modelsDirectory)/yolo26n.mlmodelc" }
    public static var defaultYoloModelPath: String { "\(modelsDirectory)/yolo11n.mlpackage" }
    public static var compiledYoloModelPath: String { "\(modelsDirectory)/yolo11n.mlmodelc" }
    public static var compiledSemSegModelPath: String { "\(modelsDirectory)/yolo26n-sem-ade20k_fast64.mlmodelc" }

    private let lock = NSLock()
    private var vnDepthModel: VNCoreMLModel?
    private var isDepthLoaded = false
    private var vnYoloModel: VNCoreMLModel?
    private var isYoloLoaded = false
    private var loadedYoloModelName: String = "YOLO26n"
    private var vnSemSegModel: VNCoreMLModel?
    private var isSemSegLoaded = false
    private var lastSemSegAt: TimeInterval = 0
    private var cachedSemSeg: SemanticSceneSnapshot = .empty
    private var cachedSemSegClassMap: [UInt8]? = nil
    private var latestHeatmapCG: CGImage?
    private var latestTopRightCropCG: CGImage?
    private var lastTopRightScanTime: TimeInterval = 0
    private var cachedTopRightTexts: [String] = []
    private let topRightCIContext = CIContext(options: [.useSoftwareRenderer: false])
    private var lastOCRTime: TimeInterval = 0
    private var cachedPromptDetected = false
    private var cachedPromptText = ""
    private var cachedPromptButton = "none"
    private var cachedOCRTextCount = 0
    private var cachedAllOCRTexts: [String] = []
    private var cachedQTEType = "none"
    private var lastCompassOCRTime: TimeInterval = 0
    private var cachedCompassCardinal: String = ""
    private var cachedCompassCardinalX: Double = 0.5
    private var cachedGPSDistanceMeters: Double? = nil
    private var cachedGPSWaypointX: Double? = nil
    private var lastGPSWaypointXAt: TimeInterval = 0
    private var lastGPSDistUpdatedAt: TimeInterval = 0
    private var pendingGPSJumpMeters: Double? = nil
    private var cachedDepthAvailable: Bool = false
    private var cachedDepthLeft: Double = 1.0
    private var cachedDepthCenter: Double = 1.0
    private var cachedDepthRight: Double = 1.0
    private var cachedDepthGrid: [Double] = [Double](repeating: 1.0, count: 9)
    private var cachedDepthBias: Double = 0.0
    private var cachedCollisionRisk: Bool = false
    private var cachedDepth214x120: [Float]? = nil
    // 3-frame sliding ring buffer [D(t-2), D(t-1), D(t)] for flicker-free Median-of-3 D_smooth
    // updated asynchronously (~20Hz / 50ms) so the 30Hz TTC + YOLO safety path NEVER blocks on 27.5ms Depth!
    private let depthAsyncQueue = DispatchQueue(label: "com.ps5aistudio.depth.async", qos: .userInitiated)
    private let yoloAsyncQueue = DispatchQueue(label: "com.ps5aistudio.yolo.async", qos: .userInteractive)
    private let slowVisionQueue = DispatchQueue(label: "com.ps5aistudio.slowvision.async", qos: .utility)
    private let slowSemanticQueue = DispatchQueue(label: "com.ps5aistudio.slowsem.async", qos: .utility)
    private var isDepthInFlight: Bool = false
    private var isYoloInFlight: Bool = false
    private var dedicatedDepthLoopActive: Bool = false
    private var isSlowVisionInFlight: Bool = false
    private var isSlowSemanticInFlight: Bool = false
    private var lastSlowVisionAt: TimeInterval = 0
    private var cachedVisionMs: Int = 0
    private var cachedHorizonDet: Bool = false
    private var cachedHorizonDeg: Double = 0.0
    private var cachedSaliencyPOIs: [ScenePOI] = []
    private var cachedCharDetected: Bool = false
    private var cachedCharX: Double = 0.42
    private var cachedCharY: Double = 0.5
    private var cachedBoxX: Double = 0.0
    private var cachedBoxY: Double = 0.0
    private var cachedBoxW: Double = 0.0
    private var cachedBoxH: Double = 0.0
    private var cachedCamRX: Int16 = 0
    private var cachedHumanCount: Int = 0
    private var lastDepthDispatchAt: TimeInterval = 0
    private var lastDepthCompletedAt: TimeInterval = 0
    private var lastDepthLatencyMs: Int = 0
    private var depth214Ring: [[Float]] = []
    private var depthTimestampsRing: [TimeInterval] = []
    private var recentDepthDoneTimes: [TimeInterval] = []
    private var cachedDepthFPS: Double = 0.0
    private var cachedDepthTTCSeconds: Double = 99.0
    private var depthGridRing: [[Double]] = []
    private var depthTripletRing: [(Double, Double, Double, Double)] = []
    private var cachedFSD: FSDPerceptionSnapshot = .empty
    private var cachedDetectedObjects: [DetectedSceneObject] = []
    private var cachedDetectedObjectsAt: TimeInterval = 0
    private var cachedYoloLatencyMs: Int = 0
    public let fsdEngine = FSDPerceptionEngine()
    public let lightweightCVPack = LightweightCVPack()
    public let tracker = OCSortTracker()
    public let flowAnalyzer = SparseOpticalFlowAnalyzer()
    public let traversabilityAnalyzer = TraversabilityAnalyzer()
    public let sceneFingerprintAnalyzer = SceneFingerprintAnalyzer()
    public let multiTileEncoder = MultiTileVisionEncoder()
    public let vehicleClassifier = FastViTVehicleClassifier()
    public let egoWorldMemory = EgoWorldMemory()
    public let occupancyMapper = OccupancyBEVMapper()
    public let horizonBEVEngine = HorizonDepthSemBEVEngine()
    public let metalDepthWarper = MetalDepthFlowWarper()
    private var lastTrackingTime: TimeInterval = 0
    private var prevEgoHeadingForBEV: Double? = nil
    private var lastMultiTileAt: TimeInterval = 0
    private var cachedMultiTile: MultiTileVisionSnapshot = .empty
    private var cachedSceneFingerprint: SceneFingerprintSnapshot = .empty
    private var lastVehicleClassifyAt: TimeInterval = 0
    private var cachedVehicleLabels: [Int: VehicleFineLabel] = [:]

    public init(loadDepthModelAsync: Bool = false) {
        if loadDepthModelAsync {
            reloadModelsAsync()
        }
    }

    /// Release CoreML ANE models (DepthAnythingV2 + YOLO11n) & cached heatmaps from memory when AI is OFF.
    public func unloadModels() {
        lock.withLock {
            vnDepthModel = nil
            isDepthLoaded = false
            vnYoloModel = nil
            isYoloLoaded = false
            vnSemSegModel = nil
            isSemSegLoaded = false
            lastSemSegAt = 0
            cachedSemSeg = .empty
            cachedSemSegClassMap = nil
            latestHeatmapCG = nil
            latestTopRightCropCG = nil
            lastTrackingTime = 0
            cachedDepth214x120 = nil
            isDepthInFlight = false
            dedicatedDepthLoopActive = false
            lastDepthDispatchAt = 0
            lastDepthCompletedAt = 0
            lastDepthLatencyMs = 0
            lastMultiTileAt = 0
            cachedMultiTile = .empty
            cachedSceneFingerprint = .empty
            lastVehicleClassifyAt = 0
            cachedVehicleLabels.removeAll()
            depth214Ring.removeAll()
            depthTimestampsRing.removeAll()
            recentDepthDoneTimes.removeAll()
            cachedDepthFPS = 0.0
            cachedDepthTTCSeconds = 99.0
            depthGridRing.removeAll()
            depthTripletRing.removeAll()
            cachedFSD = .empty
        }
        fsdEngine.reset()
        tracker.reset()
        flowAnalyzer.reset()
        sceneFingerprintAnalyzer.reset()
        multiTileEncoder.unload()
        vehicleClassifier.unload()
        egoWorldMemory.reset()
        occupancyMapper.reset()
        horizonBEVEngine.reset()
        metalDepthWarper.reset()
    }

    /// Lazily load only the enabled CoreML ANE models on demand when AI starts.
    public func ensureModelsLoadedAsync(loadDepth: Bool = true, loadYolo: Bool = true, completion: (@Sendable () -> Void)? = nil) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            if loadDepth { self.loadDepthModelIfPresent() }
            if loadYolo {
                self.loadYoloModelIfPresent()
                self.loadSemSegModelIfPresent()
            } else if loadDepth {
                self.loadSemSegModelIfPresent()
            }
            completion?()
        }
    }

    public func reloadModelsAsync(completion: (@Sendable () -> Void)? = nil) {
        ensureModelsLoadedAsync(loadDepth: true, loadYolo: true, completion: completion)
    }

    /// Marks whether the dedicated free-running ANE Depth loop is driving DepthAnythingV2 directly.
    public func setDedicatedDepthLoopActive(_ active: Bool) {
        lock.withLock { dedicatedDepthLoopActive = active }
    }

    /// Dedicated free-running ANE Depth anchor step (targets adaptive 4 Hz; Metal GPU warper interpolates to 60 FPS in between).
    /// Runs `DepthAnythingV2SmallF16` exclusively on `.cpuAndNeuralEngine` without waiting for YOLO/OCR/CLIP/FSD.
    /// Returns `(updated: Bool, latencyMs: Int, depthFPS: Double)`.
    public func runDedicatedDepthStep(pixelBuffer: CVPixelBuffer, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> (updated: Bool, latencyMs: Int, depthFPS: Double) {
        let vnModel: VNCoreMLModel? = lock.withLock {
            if isDepthInFlight { return nil }
            guard let m = vnDepthModel else { return nil }
            isDepthInFlight = true
            lastDepthDispatchAt = now
            return m
        }
        guard let vnModel else { return (false, 0, 0) }
        defer { lock.withLock { isDepthInFlight = false } }

        let tDepth = Date().timeIntervalSinceReferenceDate
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        let depthReq = VNCoreMLRequest(model: vnModel)
        depthReq.imageCropAndScaleOption = .scaleFill
        try? handler.perform([depthReq])
        let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - tDepth) * 1000).rounded()))
        if let depthPB = Self.extractDepthPixelBuffer(from: depthReq) {
            let smoothed = self.ingestDepthPixelBufferIntoRing(
                depthPB,
                sourceRGBPixelBuffer: pixelBuffer,
                latencyMs: ms,
                now: Date().timeIntervalSinceReferenceDate
            )
            return (true, ms, smoothed.depthFPS)
        }
        return (false, ms, 0)
    }

    /// Runs ~0.6–1.2 ms Metal GPU composite optical-flow depth warping + RGB-guided joint bilateral refinement
    /// from the latest 4 Hz ANE DepthV2 anchor onto the live `CVPixelBuffer` (targets 30–60 FPS).
    public func warpDepthWithMetalGPU(
        pixelBuffer: CVPixelBuffer,
        now: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) -> (updated: Bool, gpuMs: Double, meanFlowPx: Double, disoccRatio: Double, needsEarlyAnchor: Bool) {
        guard metalDepthWarper.hasValidAnchor else {
            return (false, 0, 0, 0, false)
        }
        guard let warped = metalDepthWarper.warp(pixelBuffer: pixelBuffer, now: now) else {
            return (false, 0, 0, 0, false)
        }
        lock.withLock {
            recentDepthDoneTimes.append(now)
            recentDepthDoneTimes.removeAll { (now - $0) > 2.0 }
            let liveFPS: Double
            if recentDepthDoneTimes.count >= 2, let firstTs = recentDepthDoneTimes.first {
                let span = max(0.25, now - firstTs)
                liveFPS = Double(recentDepthDoneTimes.count - 1) / span
            } else {
                liveFPS = cachedDepthFPS
            }
            depth214Ring.append(warped.depth214x120)
            depthTimestampsRing.append(now)
            if depth214Ring.count > 3 {
                depth214Ring.removeFirst(depth214Ring.count - 3)
                depthTimestampsRing.removeFirst(depthTimestampsRing.count - 3)
            }
            let depthTTC = Self.compute3FrameDepthTTC(ring: depth214Ring, timestamps: depthTimestampsRing)
            let sCollision = warped.centerOpen < 0.24 || (warped.collisionRisk && warped.centerOpen < 0.34) || depthTTC <= 1.25
            let effCenter = depthTTC <= 1.25 ? min(warped.centerOpen, 0.20) : warped.centerOpen

            cachedDepthAvailable = true
            cachedDepthLeft = warped.leftOpen
            cachedDepthCenter = effCenter
            cachedDepthRight = warped.rightOpen
            cachedDepthGrid = warped.grid3x3
            cachedDepthBias = warped.steerBias
            cachedCollisionRisk = sCollision
            cachedDepth214x120 = warped.depth214x120
            cachedDepthFPS = liveFPS
            cachedDepthTTCSeconds = depthTTC
            lastDepthCompletedAt = now
            if let hm = warped.heatmap { latestHeatmapCG = hm }
        }
        return (true, warped.gpuMs, warped.meanFlowPx, warped.disocclusionRatio, warped.needsEarlyAnchor)
    }

    public func loadDepthModelSync() {
        loadDepthModelIfPresent()
        loadYoloModelIfPresent()
        loadSemSegModelIfPresent()
    }

    private func loadYoloModelIfPresent() {
        if lock.withLock({ isYoloLoaded && vnYoloModel != nil }) { return }
        let fm = FileManager.default
        let yolo26URL = URL(fileURLWithPath: Self.compiledYolo26ModelPath)
        let compiledURL = URL(fileURLWithPath: Self.compiledYoloModelPath)
        let pkgURL = URL(fileURLWithPath: Self.defaultYoloModelPath)

        let modelURLToLoad: URL
        let resolvedName: String
        if fm.fileExists(atPath: yolo26URL.path) {
            modelURLToLoad = yolo26URL
            resolvedName = "YOLO26n"
        } else if fm.fileExists(atPath: compiledURL.path) {
            modelURLToLoad = compiledURL
            resolvedName = "YOLO11n"
        } else if fm.fileExists(atPath: pkgURL.path) {
            do {
                let tempCompiled = try MLModel.compileModel(at: pkgURL)
                try? fm.removeItem(at: compiledURL)
                try fm.copyItem(at: tempCompiled, to: compiledURL)
                modelURLToLoad = compiledURL
                resolvedName = "YOLO11n"
            } catch {
                return
            }
        } else {
            return
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU // Run YOLO on M1 Max 32-core GPU so DepthAnythingV2 owns the ANE exclusively!
        guard let mlModel = try? MLModel(contentsOf: modelURLToLoad, configuration: config),
              let vnModel = try? VNCoreMLModel(for: mlModel) else {
            return
        }

        lock.withLock {
            self.vnYoloModel = vnModel
            self.isYoloLoaded = true
            self.loadedYoloModelName = resolvedName
        }
    }

    public var hasYoloModel: Bool {
        lock.withLock { isYoloLoaded }
    }

    public var activeYoloModelName: String {
        lock.withLock { loadedYoloModelName }
    }

    private func loadSemSegModelIfPresent() {
        if lock.withLock({ isSemSegLoaded && vnSemSegModel != nil }) { return }
        let fm = FileManager.default
        let semURL = URL(fileURLWithPath: Self.compiledSemSegModelPath)
        guard fm.fileExists(atPath: semURL.path) else { return }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU // Keep SemSeg off ANE so it never stalls DepthAnythingV2!
        guard let mlModel = try? MLModel(contentsOf: semURL, configuration: config),
              let vnModel = try? VNCoreMLModel(for: mlModel) else {
            return
        }
        lock.withLock {
            self.vnSemSegModel = vnModel
            self.isSemSegLoaded = true
        }
    }

    public var hasSemSegModel: Bool {
        lock.withLock { isSemSegLoaded }
    }

    public var lastMultiTileUpdatedAt: TimeInterval {
        lock.withLock { lastMultiTileAt }
    }

    public var lastSemSegUpdatedAt: TimeInterval {
        lock.withLock { lastSemSegAt }
    }

    public var lastDepthCompletedUpdatedAt: TimeInterval {
        lock.withLock { lastDepthCompletedAt }
    }

    /// Run `yolo26n-sem-ade20k_fast64.mlmodelc` (~5.6ms ANE) and decode [1, 64, 64] ADE20K class map into
    /// large-area surface percentages (water/sea/sky/road/sidewalk/grass/building/tree) + forward water hazard.
    /// Water classes are gated by `waterPhysicalAllowed` (Independent Physical Water Referee) so shadowed asphalt,
    /// blue-painted walls, overpasses, and dry city roads never trigger false water obstacles!
    private static func decodeADE20KClassMap(
        _ array: MLMultiArray,
        latencyMs: Int,
        now: TimeInterval,
        waterPhysicalAllowed: Bool = false
    ) -> (SemanticSceneSnapshot, [UInt8]) {
        let shape = array.shape.map { $0.intValue }
        let h: Int
        let w: Int
        if shape.count == 3 {
            h = shape[1]; w = shape[2]
        } else if shape.count == 2 {
            h = shape[0]; w = shape[1]
        } else {
            return (.empty, [])
        }
        let total = h * w
        guard total > 0, array.count >= total else { return (.empty, []) }

        var rawMap = [UInt8](repeating: 255, count: total)
        var waterCnt = 0
        var seaCnt = 0
        var skyCnt = 0
        var roadCnt = 0
        var sidewalkCnt = 0
        var grassCnt = 0
        var wallBldgCnt = 0
        var treeCnt = 0
        var stairsCnt = 0
        var fwdWaterCnt = 0
        var fwdTotal = 0

        let yStart = Int(Double(h) * 0.56)
        let yEnd = Int(Double(h) * 0.94)
        let xStart = Int(Double(w) * 0.28)
        let xEnd = Int(Double(w) * 0.72)

        @inline(__always)
        func tally(_ cls: Int, _ idx: Int, _ y: Int, _ x: Int) {
            let isWaterCls = (cls == 26 || cls == 21 || cls == 60 || cls == 109 || cls == 113 || cls == 128)
            rawMap[idx] = (isWaterCls && !waterPhysicalAllowed) ? 255 : UInt8(clamping: cls)
            let inFwd = (y >= yStart && y < yEnd && x >= xStart && x < xEnd)
            if inFwd { fwdTotal += 1 }
            switch cls {
            case 26: // sea
                if waterPhysicalAllowed {
                    seaCnt += 1
                    waterCnt += 1
                    if inFwd { fwdWaterCnt += 1 }
                }
            case 21, 60, 109, 113, 128: // water, river, swimming pool, waterfall, lake
                if waterPhysicalAllowed {
                    waterCnt += 1
                    if inFwd { fwdWaterCnt += 1 }
                }
            case 53, 59, 96, 121: // stairs, stairway, escalator, step
                stairsCnt += 1
            case 2: // sky
                skyCnt += 1
            case 6: // road
                roadCnt += 1
            case 11: // sidewalk
                sidewalkCnt += 1
            case 9, 13, 29, 46, 68: // grass, earth, field, sand, hill
                grassCnt += 1
            case 0, 1, 25, 48: // wall, building, house, skyscraper
                wallBldgCnt += 1
            case 4, 17, 72: // tree, plant, palm
                treeCnt += 1
            default:
                break
            }
        }

        if array.dataType == .int32 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Int32.self)
            for y in 0..<h {
                let rowOff = y * w
                for x in 0..<w {
                    tally(Int(ptr[rowOff + x]), rowOff + x, y, x)
                }
            }
        } else if array.dataType == .float16 {
            let ptr = array.dataPointer.assumingMemoryBound(to: UInt16.self)
            for y in 0..<h {
                let rowOff = y * w
                for x in 0..<w {
                    tally(Int(Float16(bitPattern: ptr[rowOff + x])), rowOff + x, y, x)
                }
            }
        } else if array.dataType == .float32 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for y in 0..<h {
                let rowOff = y * w
                for x in 0..<w {
                    tally(Int(ptr[rowOff + x]), rowOff + x, y, x)
                }
            }
        } else {
            return (.empty, [])
        }

        let inv = 100.0 / Double(total)
        let waterPct = Double(waterCnt) * inv
        let seaPct = Double(seaCnt) * inv
        let skyPct = Double(skyCnt) * inv
        let roadPct = Double(roadCnt) * inv
        let sidewalkPct = Double(sidewalkCnt) * inv
        let grassPct = Double(grassCnt) * inv
        let wallPct = Double(wallBldgCnt) * inv
        let treePct = Double(treeCnt) * inv
        let stairsPct = Double(stairsCnt) * inv
        let fwdWaterPct = fwdTotal > 0 ? (Double(fwdWaterCnt) * 100.0 / Double(fwdTotal)) : 0.0
        let waterHazard = fwdWaterPct >= 14.0

        var tags: [(String, Double)] = []
        if stairsPct >= 1.2 { tags.append(("🪜樓梯", stairsPct)) }
        if roadPct >= 3.0 { tags.append(("路", roadPct)) }
        if sidewalkPct >= 3.0 { tags.append(("人行道", sidewalkPct)) }
        if waterPct >= 2.0 { tags.append((seaPct >= waterPct * 0.5 ? "海/水" : "水", waterPct)) }
        if skyPct >= 3.0 { tags.append(("天", skyPct)) }
        if wallPct >= 5.0 { tags.append(("建築", wallPct)) }
        if treePct >= 4.0 { tags.append(("樹", treePct)) }
        if grassPct >= 4.0 { tags.append(("草地", grassPct)) }
        tags.sort { $0.1 > $1.1 }
        let summary = tags.prefix(4).map { String(format: "%@%.0f%%", $0.0, $0.1) }.joined(separator: " ")

        let snap = SemanticSceneSnapshot(
            timestamp: now,
            modelLoaded: true,
            latencyMs: latencyMs,
            waterPct: waterPct,
            seaPct: seaPct,
            skyPct: skyPct,
            roadPct: roadPct,
            sidewalkPct: sidewalkPct,
            grassTerrainPct: grassPct,
            buildingWallPct: wallPct,
            treeVegPct: treePct,
            waterAheadHazard: waterHazard,
            summaryZh: summary.isEmpty ? "無顯著區域" : summary
        )
        return (snap, rawMap)
    }

    private func loadDepthModelIfPresent() {
        if lock.withLock({ isDepthLoaded && vnDepthModel != nil }) { return }
        let fm = FileManager.default
        let compiledURL = URL(fileURLWithPath: Self.compiledDepthModelPath)
        let pkgURL = URL(fileURLWithPath: Self.defaultDepthModelPath)

        let modelURLToLoad: URL
        if fm.fileExists(atPath: compiledURL.path) {
            modelURLToLoad = compiledURL
        } else if fm.fileExists(atPath: pkgURL.path) {
            do {
                let tempCompiled = try MLModel.compileModel(at: pkgURL)
                try? fm.removeItem(at: compiledURL)
                try fm.copyItem(at: tempCompiled, to: compiledURL)
                modelURLToLoad = compiledURL
            } catch {
                return
            }
        } else {
            return
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine // Pin to M4 ANE so M4 GPU stays 100% free for MLX d1-omni-600M!
        guard let mlModel = try? MLModel(contentsOf: modelURLToLoad, configuration: config),
              let vnModel = try? VNCoreMLModel(for: mlModel) else {
            return
        }

        lock.withLock {
            self.vnDepthModel = vnModel
            self.isDepthLoaded = true
        }
    }

    public var hasDepthModel: Bool {
        lock.withLock { isDepthLoaded }
    }

    public func latestDepthHeatmap() -> CGImage? {
        lock.withLock { latestHeatmapCG }
    }

    public func latestObstacleMask() -> CGImage? {
        fsdEngine.latestObstacleMask()
    }

    public var latestCompositeDepthFPS: Double {
        lock.withLock { cachedDepthFPS }
    }

    public func latestTopRightHUDCrop() -> CGImage? {
        lock.withLock { latestTopRightCropCG }
    }

    /// Traditional CV crop of the Top-Right HUD status region (x: 72%..99%, y: 1%..22%) + fast OCR (~2ms, 2.5Hz).
    private func cropAndReadTopRightHUD(pixelBuffer: CVPixelBuffer?, cgImage: CGImage?, now: TimeInterval) -> [String] {
        let shouldScan: Bool = lock.withLock {
            if now - lastTopRightScanTime >= 0.40 {
                lastTopRightScanTime = now
                return true
            }
            return false
        }
        guard shouldScan else {
            return lock.withLock { cachedTopRightTexts }
        }

        let cropped: CGImage?
        if let pb = pixelBuffer {
            let w = Double(CVPixelBufferGetWidth(pb))
            let h = Double(CVPixelBufferGetHeight(pb))
            guard w >= 160, h >= 90 else { return lock.withLock { cachedTopRightTexts } }
            let ciImg = CIImage(cvPixelBuffer: pb)
            // CIImage origin is bottom-left: top 0.5%..19% corresponds to y: 0.81*h .. 0.995*h
            let cropRect = CGRect(
                x: w * 0.74,
                y: h * 0.81,
                width: w * 0.255,
                height: h * 0.185
            )
            let upscaled = ciImg.cropped(to: cropRect).transformed(by: CGAffineTransform(scaleX: 2.0, y: 2.0))
            cropped = topRightCIContext.createCGImage(upscaled, from: upscaled.extent)
        } else if let cg = cgImage {
            let w = Double(cg.width)
            let h = Double(cg.height)
            guard w >= 160, h >= 90 else { return lock.withLock { cachedTopRightTexts } }
            // CGImage.cropping origin is top-left
            let cropRect = CGRect(
                x: w * 0.74,
                y: h * 0.005,
                width: w * 0.255,
                height: h * 0.185
            )
            if let rawCrop = cg.cropping(to: cropRect) {
                let ciUp = CIImage(cgImage: rawCrop).transformed(by: CGAffineTransform(scaleX: 2.0, y: 2.0))
                cropped = topRightCIContext.createCGImage(ciUp, from: ciUp.extent) ?? rawCrop
            } else {
                cropped = nil
            }
        } else {
            cropped = nil
        }

        guard let cropCG = cropped else {
            return lock.withLock { cachedTopRightTexts }
        }

        var texts: [String] = []
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.recognitionLanguages = ["en-US"]
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.025
        let hnd = VNImageRequestHandler(cgImage: cropCG, orientation: .up, options: [:])
        try? hnd.perform([req])
        if let obs = req.results {
            for item in obs.prefix(8) {
                if let top = item.topCandidates(1).first {
                    let s = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !s.isEmpty { texts.append(s) }
                }
            }
        }

        lock.withLock {
            latestTopRightCropCG = cropCG
            cachedTopRightTexts = texts
        }
        return texts
    }

    /// Runs zero-copy ANE perception directly on a `CVPixelBuffer` (or `CGImage` for offline file tests).
    /// Respects the adaptive `runOCR` / `runDepth` / `runYOLO` budget flags from `AdaptivePerceptionScheduler`.
    public func analyze(pixelBuffer: CVPixelBuffer, runOCR: Bool = false, runDepth: Bool = true, runYOLO: Bool = true, rightStickActive: Bool = false, rightStickX: Double = 0.0, movingForward: Bool = true, egoHeadingDeg: Double = 0.0, egoForwardSpeedMps: Double = 0.0, navSteerBias: Double? = nil) -> ANEPerceptionResult {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        return runRequests(with: handler, pixelBuffer: pixelBuffer, cgImage: nil, runOCR: runOCR, runDepth: runDepth, runYOLO: runYOLO, rightStickActive: rightStickActive, rightStickX: rightStickX, movingForward: movingForward, egoHeadingDeg: egoHeadingDeg, egoForwardSpeedMps: egoForwardSpeedMps, navSteerBias: navSteerBias)
    }

    public func analyze(cgImage: CGImage, runOCR: Bool = false, runDepth: Bool = true, runYOLO: Bool = true, rightStickActive: Bool = false, rightStickX: Double = 0.0, movingForward: Bool = true, egoHeadingDeg: Double = 0.0, egoForwardSpeedMps: Double = 0.0, navSteerBias: Double? = nil) -> ANEPerceptionResult {
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        return runRequests(with: handler, pixelBuffer: nil, cgImage: cgImage, runOCR: runOCR, runDepth: runDepth, runYOLO: runYOLO, rightStickActive: rightStickActive, rightStickX: rightStickX, movingForward: movingForward, egoHeadingDeg: egoHeadingDeg, egoForwardSpeedMps: egoForwardSpeedMps, navSteerBias: navSteerBias)
    }

    private func runRequests(with handler: VNImageRequestHandler, pixelBuffer: CVPixelBuffer?, cgImage: CGImage?, runOCR: Bool, runDepth: Bool, runYOLO: Bool, rightStickActive: Bool = false, rightStickX: Double = 0.0, movingForward: Bool = true, egoHeadingDeg: Double = 0.0, egoForwardSpeedMps: Double = 0.0, navSteerBias: Double? = nil) -> ANEPerceptionResult {
        let tVisionStart = Date().timeIntervalSinceReferenceDate
        let now = tVisionStart

        // In QTE Interrupt Mode (runDepth == false && runYOLO == false), run ONLY fast prompt OCR every 0.20s!
        let isQTEFastMode = (!runDepth && !runYOLO)
        let ocrInterval = isQTEFastMode ? 0.20 : 0.45

        // Helper closure to execute heavy Vision/OCR requests (human/horizon/saliency/4x accurate OCR/top-right HUD)
        // On live CVPixelBuffer streams in non-QTE mode, we dispatch this asynchronously on `slowVisionQueue` (~3-4 Hz)
        // so the fast DepthV2 + YOLO26n + FSD loop NEVER stalls at 2 Hz waiting for 300ms Apple Vision OCR!
        let executeVisionAndOCR: (VNImageRequestHandler, CVPixelBuffer?, CGImage?, TimeInterval, Bool) -> Void = { [weak self] hnd, pbArg, cgArg, ts, includeTopRight in
            guard let self else { return }
            let tV = Date().timeIntervalSinceReferenceDate
            let humanReq = VNDetectHumanRectanglesRequest()
            humanReq.upperBodyOnly = false
            let horizonReq = VNDetectHorizonRequest()
            let saliencyReq = VNGenerateAttentionBasedSaliencyImageRequest()
            var reqs: [VNRequest] = isQTEFastMode ? [] : [humanReq, horizonReq, saliencyReq]

            let doOCR = runOCR && (ts - self.lock.withLock { self.lastOCRTime } >= ocrInterval)
            var tReq: VNRecognizeTextRequest?
            if doOCR {
                let tr = VNRecognizeTextRequest()
                tr.recognitionLevel = isQTEFastMode ? .accurate : .fast
                tr.recognitionLanguages = ["zh-Hant", "zh-Hans", "en-US"]
                tr.usesLanguageCorrection = false
                tr.minimumTextHeight = 0.020
                tr.regionOfInterest = CGRect(x: 0.08, y: 0.14, width: 0.84, height: 0.62)
                tReq = tr
                reqs.append(tr)
            }
            let doCompass = !isQTEFastMode && (ts - self.lock.withLock { self.lastCompassOCRTime } >= 0.45)
            var cReq: VNRecognizeTextRequest?
            var tdReq: VNRecognizeTextRequest?
            var dReq: VNRecognizeTextRequest?
            if doCompass {
                let cr = VNRecognizeTextRequest()
                cr.recognitionLevel = .fast
                cr.recognitionLanguages = ["en-US"]
                cr.usesLanguageCorrection = false
                cr.minimumTextHeight = 0.005
                cr.regionOfInterest = CGRect(x: 0.24, y: 0.925, width: 0.52, height: 0.072)
                cReq = cr
                reqs.append(cr)

                let tdr = VNRecognizeTextRequest()
                // C77: Apple Vision `.fast` cannot decode Traditional Chinese "英里/英尺"; `.accurate` (~34ms on slowVisionQueue)
                // reads BOTH top-compass "0.14 英里" AND mid-screen 3D floating "203 英尺" hovering right over the Pay 'n' Spray garage door!
                tdr.recognitionLevel = .accurate
                tdr.recognitionLanguages = ["zh-Hant", "en-US"]
                tdr.usesLanguageCorrection = false
                tdr.minimumTextHeight = 0.008
                tdr.regionOfInterest = CGRect(x: 0.12, y: 0.38, width: 0.76, height: 0.58)
                tdReq = tdr
                reqs.append(tdr)

                let dr = VNRecognizeTextRequest()
                dr.recognitionLevel = .fast
                dr.recognitionLanguages = ["zh-Hant", "en-US"]
                dr.usesLanguageCorrection = false
                dr.minimumTextHeight = 0.010
                dr.regionOfInterest = CGRect(x: 0.01, y: 0.01, width: 0.26, height: 0.30)
                dReq = dr
                reqs.append(dr)
            }

            if !reqs.isEmpty {
                try? hnd.perform(reqs)
            }
            let vMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tV) * 1000).rounded()))

            if !isQTEFastMode {
                var hDet = false
                var hDeg = 0.0
                if let hObs = horizonReq.results?.first {
                    hDet = true
                    hDeg = Double(hObs.angle) * 180.0 / .pi
                }
                var outPois: [ScenePOI] = []
                if let salObs = saliencyReq.results?.first, let boxes = salObs.salientObjects {
                    for (idx, b) in boxes.prefix(3).enumerated() {
                        let bb = b.boundingBox
                        outPois.append(ScenePOI(label: "POI\(idx + 1)", x: Double(bb.minX), y: Double(1.0 - bb.maxY), w: Double(bb.width), h: Double(bb.height)))
                    }
                }
                let humans = humanReq.results ?? []
                var bestChar: VNHumanObservation?
                var bestDist = Double.greatestFiniteMagnitude
                for h in humans where h.confidence >= 0.35 {
                    let cx = Double(h.boundingBox.midX)
                    let cy = Double(h.boundingBox.midY)
                    let dist = hypot(cx - 0.50, (cy - 0.38) * 1.2)
                    if dist < bestDist { bestDist = dist; bestChar = h }
                }
                let cDet = (bestChar != nil)
                let cX = bestChar.map { Double($0.boundingBox.midX) } ?? 0.42
                let cY = bestChar.map { Double($0.boundingBox.midY) } ?? 0.5
                let bX = bestChar.map { Double($0.boundingBox.minX) } ?? 0
                let bY = bestChar.map { Double(1.0 - $0.boundingBox.maxY) } ?? 0
                let bW = bestChar.map { Double($0.boundingBox.width) } ?? 0
                let bH = bestChar.map { Double($0.boundingBox.height) } ?? 0
                let errX = cX - 0.42
                let cRX: Int16 = (cDet && abs(errX) > 0.11)
                    ? Int16(max(-18000, min(18000, (errX * 36000.0).rounded())))
                    : 0
                self.lock.withLock {
                    self.cachedVisionMs = vMs
                    self.cachedHorizonDet = hDet
                    self.cachedHorizonDeg = hDeg
                    self.cachedSaliencyPOIs = outPois
                    self.cachedCharDetected = cDet
                    self.cachedCharX = cX
                    self.cachedCharY = cY
                    self.cachedBoxX = bX
                    self.cachedBoxY = bY
                    self.cachedBoxW = bW
                    self.cachedBoxH = bH
                    self.cachedCamRX = cRX
                    self.cachedHumanCount = humans.count
                }
            }
            if let tr = tReq {
                let obs = tr.results ?? []
                let extracted = Self.extractActionPrompt(from: obs)
                let qte = Self.detectQTEType(from: obs)
                let rawLines = obs.compactMap { $0.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { $0.count >= 2 }
                    .prefix(12)
                self.lock.withLock {
                    self.lastOCRTime = ts
                    self.cachedPromptDetected = extracted.detected
                    self.cachedPromptText = extracted.text
                    self.cachedPromptButton = extracted.button
                    self.cachedOCRTextCount = obs.count
                    self.cachedAllOCRTexts = Array(rawLines)
                    self.cachedQTEType = qte
                }
            }
            if let cr = cReq {
                var foundCard = ""
                var foundCardX = 0.5
                var bestCenterDist = 999.0
                for ob in (cr.results ?? []) {
                    let rawFull = (ob.topCandidates(1).first?.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
                    let cleaned = rawFull.filter { $0.isLetter || "北東南西".contains($0) }
                    let mapped: String
                    if cleaned == "N" || cleaned == "北" { mapped = "N" }
                    else if cleaned == "E" || cleaned == "東" { mapped = "E" }
                    else if cleaned == "S" || cleaned == "南" { mapped = "S" }
                    else if cleaned == "W" || cleaned == "西" { mapped = "W" }
                    else { continue }
                    let fullX = 0.24 + Double(ob.boundingBox.midX) * 0.52
                    let d = abs(fullX - 0.50)
                    if d < bestCenterDist { bestCenterDist = d; foundCard = mapped; foundCardX = fullX }
                }
                var parsedDistM: Double? = nil
                var parsedWaypointX: Double? = nil
                for obs in (tdReq?.results ?? []) {
                    guard let txt = obs.topCandidates(1).first?.string else { continue }
                    if let m = Self.parseGPSDistanceMeters(from: txt) {
                        parsedDistM = m
                        parsedWaypointX = 0.12 + Double(obs.boundingBox.midX) * 0.76
                        break
                    }
                }
                if parsedDistM == nil {
                    for txt in (dReq?.results ?? []).compactMap({ $0.topCandidates(1).first?.string }) {
                        if let m = Self.parseGPSDistanceMeters(from: txt) { parsedDistM = m; break }
                    }
                }
                self.lock.withLock {
                    self.lastCompassOCRTime = ts
                    if !foundCard.isEmpty {
                        self.cachedCompassCardinal = foundCard
                        self.cachedCompassCardinalX = foundCardX
                    }
                    if let parsedWaypointX {
                        self.cachedGPSWaypointX = parsedWaypointX
                        self.lastGPSWaypointXAt = ts
                    } else if (ts - self.lastGPSWaypointXAt) > 2.2 {
                        self.cachedGPSWaypointX = nil
                    }
                    if let parsedDistM {
                        if let prev = self.cachedGPSDistanceMeters,
                           (ts - self.lastGPSDistUpdatedAt) < 5.0,
                           abs(parsedDistM - prev) > 650.0 {
                            if let pend = self.pendingGPSJumpMeters, abs(parsedDistM - pend) <= 250.0 {
                                self.cachedGPSDistanceMeters = parsedDistM
                                self.lastGPSDistUpdatedAt = ts
                                self.pendingGPSJumpMeters = nil
                            } else {
                                self.pendingGPSJumpMeters = parsedDistM
                            }
                        } else {
                            self.cachedGPSDistanceMeters = parsedDistM
                            self.lastGPSDistUpdatedAt = ts
                            self.pendingGPSJumpMeters = nil
                        }
                    }
                }
            }
            if includeTopRight && !isQTEFastMode {
                _ = self.cropAndReadTopRightHUD(pixelBuffer: pbArg, cgImage: cgArg, now: ts)
            }
        }

        if let pbLive = pixelBuffer, !isQTEFastMode {
            let shouldDispatchSlowVision: Bool = lock.withLock {
                if !isSlowVisionInFlight && (now - lastSlowVisionAt) >= 0.25 {
                    isSlowVisionInFlight = true
                    lastSlowVisionAt = now
                    return true
                }
                return false
            }
            if shouldDispatchSlowVision {
                slowVisionQueue.async { [weak self] in
                    guard let self else { return }
                    let bgHandler = VNImageRequestHandler(cvPixelBuffer: pbLive, orientation: .up, options: [:])
                    executeVisionAndOCR(bgHandler, pbLive, nil, Date().timeIntervalSinceReferenceDate, true)
                    self.lock.withLock { self.isSlowVisionInFlight = false }
                }
            }
        } else {
            // QTE fast mode or offline cgImage unit tests: run synchronously
            executeVisionAndOCR(handler, pixelBuffer, cgImage, now, false)
        }

        let (visionMs, horizonDet, horizonDeg, pois, charDetected, charX, charY, boxX, boxY, boxW, boxH, camRX, humanCount): (Int, Bool, Double, [ScenePOI], Bool, Double, Double, Double, Double, Double, Double, Int16, Int) = lock.withLock {
            (cachedVisionMs, cachedHorizonDet, cachedHorizonDeg, cachedSaliencyPOIs, cachedCharDetected, cachedCharX, cachedCharY, cachedBoxX, cachedBoxY, cachedBoxW, cachedBoxH, cachedCamRX, cachedHumanCount)
        }
        let (compCard, compCardX, gpsDistM, gpsWpX): (String, Double, Double?, Double?) = lock.withLock {
            let freshWpX = (now - lastGPSWaypointXAt) <= 2.5 ? cachedGPSWaypointX : nil
            return (cachedCompassCardinal, cachedCompassCardinalX, cachedGPSDistanceMeters, freshWpX)
        }
        let (pDet, pText, pBtn, ocrCount, allOCR, detectedQTE): (Bool, String, String, Int, [String], String) = runOCR
            ? lock.withLock {
                (cachedPromptDetected, cachedPromptText, cachedPromptButton, cachedOCRTextCount, cachedAllOCRTexts, cachedQTEType)
            }
            : (false, "", "none", 0, [], "none")

        // 3. 3D Road Depth on ANE (DepthAnythingV2SmallF16 CoreML) — Non-blocking ~20Hz async schedule
        //    with 3-frame sliding ring buffer [D(t-2), D(t-1), D(t)] -> Median-of-3 D_smooth!
        //    High-frequency 30Hz TTC + Optical Flow + YOLO11n NEVER blocks on the 27.5ms Depth call.
        var (depthAvail, dLeft, dCenter, dRight, dGrid, dBias, collisionRisk, depth214, depthCompletedAt, depthMs, liveDepthFPS, liveDepthTTC): (Bool, Double, Double, Double, [Double], Double, Bool, [Float]?, TimeInterval, Int, Double, Double) = lock.withLock {
            (cachedDepthAvailable, cachedDepthLeft, cachedDepthCenter, cachedDepthRight, cachedDepthGrid, cachedDepthBias, cachedCollisionRisk, cachedDepth214x120, lastDepthCompletedAt, lastDepthLatencyMs, cachedDepthFPS, cachedDepthTTCSeconds)
        }
        var depthUpdatedThisTick = false

        let usingDedicatedDepth = lock.withLock { dedicatedDepthLoopActive }
        if usingDedicatedDepth {
            // Dedicated 25-30 Hz ANE Depth loop is already updating the 3-frame median ring buffer asynchronously.
            depthUpdatedThisTick = depthAvail && (now - depthCompletedAt) <= 0.12
        } else if runDepth, let vnModel = lock.withLock({ vnDepthModel }) {
            let canRunAsync = depthAvail && (pixelBuffer != nil)
            if !canRunAsync {
                // Cold-start frame #1 (or single-shot CGImage offline test): synchronous bootstrap
                let tDepth = Date().timeIntervalSinceReferenceDate
                let depthReq = VNCoreMLRequest(model: vnModel)
                depthReq.imageCropAndScaleOption = .scaleFill
                try? handler.perform([depthReq])
                let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - tDepth) * 1000).rounded()))
                if let pb = Self.extractDepthPixelBuffer(from: depthReq) {
                    let smoothed = self.ingestDepthPixelBufferIntoRing(pb, sourceRGBPixelBuffer: pixelBuffer, latencyMs: ms, now: now)
                    depthAvail = true
                    depthUpdatedThisTick = true
                    dLeft = smoothed.leftOpen
                    dCenter = smoothed.centerOpen
                    dRight = smoothed.rightOpen
                    dGrid = smoothed.grid3x3
                    dBias = smoothed.steerBias
                    collisionRisk = smoothed.collisionRisk
                    depth214 = smoothed.depth214x120
                    depthCompletedAt = now
                    depthMs = ms
                    liveDepthFPS = smoothed.depthFPS
                    liveDepthTTC = smoothed.depthTTCSeconds
                }
            } else if let pbForAsync = pixelBuffer {
                // Steady-state non-blocking ~20Hz background Depth update (gated mainly by `!isDepthInFlight` backpressure)
                let shouldDispatch: Bool = lock.withLock {
                    if !isDepthInFlight && (now - lastDepthDispatchAt) >= 0.025 {
                        isDepthInFlight = true
                        lastDepthDispatchAt = now
                        return true
                    }
                    return false
                }
                if shouldDispatch {
                    depthAsyncQueue.async { [weak self] in
                        guard let self else { return }
                        let tDepth = Date().timeIntervalSinceReferenceDate
                        let asyncHandler = VNImageRequestHandler(cvPixelBuffer: pbForAsync, orientation: .up, options: [:])
                        let depthReq = VNCoreMLRequest(model: vnModel)
                        depthReq.imageCropAndScaleOption = .scaleFill
                        try? asyncHandler.perform([depthReq])
                        let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - tDepth) * 1000).rounded()))
                        if let depthPB = Self.extractDepthPixelBuffer(from: depthReq) {
                            _ = self.ingestDepthPixelBufferIntoRing(depthPB, sourceRGBPixelBuffer: pbForAsync, latencyMs: ms, now: Date().timeIntervalSinceReferenceDate)
                        }
                        self.lock.withLock { self.isDepthInFlight = false }
                    }
                }
                // Check if background Depth completed since last FSD tick
                depthUpdatedThisTick = (now - depthCompletedAt) <= 0.09
            }
        }
        let depthAgeSec: TimeInterval = depthAvail && depthCompletedAt > 0 ? max(0.0, now - depthCompletedAt) : 0.0

        // 4. YOLO26n/11n CoreML Object Detection on ANE (<6ms):
        //    On live CVPixelBuffer streams, dispatch asynchronously on `yoloAsyncQueue` so BEV + FSD 3D Obstacles
        //    NEVER stall waiting for ANE DepthV2 queue contention -> sustains 30–45 FPS across BEV, Obstacles & YOLO!
        var detectedObjects: [DetectedSceneObject] = []
        var objMs = 0
        if runYOLO, let yoloModel = lock.withLock({ vnYoloModel }) {
            let canRunYoloAsync = (pixelBuffer != nil) && lock.withLock { cachedDetectedObjectsAt > 0 }
            let dGridSnap = dGrid
            let depthAvailSnap = depthAvail

            func parseYoloResults(_ obsList: [VNRecognizedObjectObservation]) -> [DetectedSceneObject] {
                var out: [DetectedSceneObject] = []
                out.reserveCapacity(min(12, obsList.count))
                for obs in obsList where obs.confidence >= 0.28 {
                    guard let topLabel = obs.labels.first else { continue }
                    let bb = obs.boundingBox
                    let tx = Double(bb.minX)
                    let ty = Double(1.0 - bb.maxY)
                    let tw = Double(bb.width)
                    let th = Double(bb.height)
                    let cx = tx + tw * 0.5
                    let cy = ty + th * 0.5
                    let zone = cx < 0.36 ? "L" : (cx > 0.64 ? "R" : "C")
                    let gx = min(2, max(0, Int(cx * 3.0)))
                    let gy = min(2, max(0, Int(cy * 3.0)))
                    let cellDepth = dGridSnap[gy * 3 + gx]
                    let area = tw * th
                    let distTag: String
                    if area >= 0.08 || (depthAvailSnap && cellDepth < 0.36 && area >= 0.020) {
                        distTag = "NEAR"
                    } else if area >= 0.016 || (depthAvailSnap && cellDepth < 0.58) {
                        distTag = "MID"
                    } else {
                        distTag = "FAR"
                    }
                    out.append(DetectedSceneObject(
                        label: topLabel.identifier,
                        confidence: Double(obs.confidence),
                        x: tx, y: ty, w: tw, h: th,
                        zone: zone,
                        distanceTag: distTag,
                        depthOpenPct: Int((cellDepth * 100).rounded())
                    ))
                }
                out.sort { ($0.w * $0.h) > ($1.w * $1.h) }
                if out.count > 10 { out = Array(out.prefix(10)) }
                return out
            }

            if canRunYoloAsync, let pbYolo = pixelBuffer {
                let shouldDispatchYolo: Bool = lock.withLock {
                    if !isYoloInFlight {
                        isYoloInFlight = true
                        return true
                    }
                    return false
                }
                if shouldDispatchYolo {
                    yoloAsyncQueue.async { [weak self] in
                        guard let self else { return }
                        let tObj = Date().timeIntervalSinceReferenceDate
                        let yHnd = VNImageRequestHandler(cvPixelBuffer: pbYolo, orientation: .up, options: [:])
                        let yoloReq = VNCoreMLRequest(model: yoloModel)
                        yoloReq.imageCropAndScaleOption = .scaleFill
                        try? yHnd.perform([yoloReq])
                        let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - tObj) * 1000).rounded()))
                        let parsed = (yoloReq.results as? [VNRecognizedObjectObservation]).map(parseYoloResults) ?? []
                        let doneAt = Date().timeIntervalSinceReferenceDate
                        self.lock.withLock {
                            self.cachedDetectedObjects = parsed
                            self.cachedDetectedObjectsAt = doneAt
                            self.cachedYoloLatencyMs = ms
                            self.isYoloInFlight = false
                        }
                    }
                }
                let (prevObjs, prevAt, prevMs) = lock.withLock { (cachedDetectedObjects, cachedDetectedObjectsAt, cachedYoloLatencyMs) }
                if (now - prevAt) <= 0.65 {
                    detectedObjects = prevObjs
                }
                objMs = prevMs
            } else {
                // Synchronous cold-start frame #1 or offline CGImage test
                let tObj = Date().timeIntervalSinceReferenceDate
                let yoloReq = VNCoreMLRequest(model: yoloModel)
                yoloReq.imageCropAndScaleOption = .scaleFill
                try? handler.perform([yoloReq])
                objMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tObj) * 1000).rounded()))
                if let obsList = yoloReq.results as? [VNRecognizedObjectObservation] {
                    detectedObjects = parseYoloResults(obsList)
                }
                lock.withLock {
                    cachedDetectedObjects = detectedObjects
                    cachedDetectedObjectsAt = now
                    cachedYoloLatencyMs = objMs
                }
            }
        } else {
            let (prevObjs, prevAt) = lock.withLock { (cachedDetectedObjects, cachedDetectedObjectsAt) }
            if (now - prevAt) <= 0.65 {
                detectedObjects = prevObjs
            }
        }

        // 4b. Fuse YOLO11n Forward-Lane Obstacles into Depth3D Collision Risk & Evasion Steer Bias!
        // Excludes the player's own third-person car (bottom-center large box) and catches oncoming cars,
        // parked vehicles, pedestrians, and bikes in the forward driving corridor well before impact.
        for obj in detectedObjects {
            let cx = obj.x + obj.w * 0.5
            let isPlayerOwnCar = obj.isVehicle && obj.y2 > 0.78 && cx > 0.30 && cx < 0.70 && obj.w > 0.26
            if isPlayerOwnCar { continue }
            // Exclude the third-person protagonist's own body (large near-bottom person in over-the-shoulder view)
            // so walking on foot NEVER self-triggers frontCollisionRisk=true & depthCenterOpen=0.20!
            let isPlayerOwnBody = obj.label.lowercased() == "person"
                && obj.y2 >= 0.72 && obj.h >= 0.30 && cx >= 0.14 && cx <= 0.80
            if isPlayerOwnBody { continue }

            let inForwardLane = (cx >= 0.35 && cx <= 0.65) && (obj.y2 >= 0.58 && obj.y2 <= 0.80)
            guard inForwardLane else { continue }

            let isHazard = obj.isVehicle || obj.label.lowercased() == "person"
            let area = obj.w * obj.h
            let depthCorroborates = !depthAvail || dCenter < 0.45
            if isHazard && depthCorroborates && (area >= 0.080 || (obj.distanceTag == "NEAR" && area >= 0.050)) {
                collisionRisk = true
                dCenter = min(dCenter, 0.20)
                // Steer away from obstacle center X toward the more open side
                let avoidDir: Double = (cx >= 0.50) ? -0.80 : 0.80
                dBias = max(-1.0, min(1.0, dBias * 0.35 + avoidDir * 0.65))
            } else if isHazard && (obj.distanceTag == "MID" || area >= 0.025) {
                dCenter = min(dCenter, 0.48)
                let gentleAvoid: Double = (cx >= 0.50) ? -0.40 : 0.40
                dBias = max(-1.0, min(1.0, dBias * 0.65 + gentleAvoid * 0.35))
            }
        }

        // 4c. Run Lightweight CV Pack (<1.5ms: YOLO TTC Approach Tracker, HUD Health/Stars/WeaponWheel, Asphalt & Minimap Road Skeleton)
        let lightweightCV: LightweightCVSnapshot
        if let pixelBuffer {
            lightweightCV = lightweightCVPack.analyze(pixelBuffer: pixelBuffer, objects: detectedObjects, timestamp: now)
        } else if let cgImage {
            lightweightCV = lightweightCVPack.analyze(cgImage: cgImage, objects: detectedObjects, timestamp: now)
        } else {
            lightweightCV = .empty
        }
        // Depth-age TTC safety compensation: at 60-80 km/h, a 50-100ms cached depth frame shifts 1-2m ahead,
        // so tighten TTC threshold proportionally to `depthAgeSec` for zero late-braking.
        let depthAgeTTCComp = depthAvail ? min(0.18, depthAgeSec) : 0.0
        if lightweightCV.approach.hasClosingFastHazard
            && (!depthAvail || dCenter < 0.48)
            && (lightweightCV.approach.minTTCSeconds ?? 99.0) <= (1.20 + depthAgeTTCComp) {
            collisionRisk = true
            dCenter = min(dCenter, 0.22)
            dBias = max(-1.0, min(1.0, dBias * 0.40 + lightweightCV.approach.evasionSteerHint * 0.60))
        }

        // 4d. Instant CV Action-Mode Classifier (computed BEFORE FSD so own-vehicle mask ONLY activates while driving
        //     and IMMEDIATELY clears the moment the player exits the car onto foot!)
        let layoutCues = Self.detectSceneLayoutCues(pixelBuffer: pixelBuffer, cgImage: cgImage)
        let (cvMode, cvModeConf, cvModeReason) = Self.classifyActionMode(
            objects: detectedObjects,
            characterDetected: charDetected,
            characterBoxH: boxH,
            horizonDetected: horizonDet,
            horizonAngleDeg: horizonDeg,
            promptText: pText,
            ocrTextCount: ocrCount,
            layoutCues: layoutCues
        )

        // 4e-0. Pure 15-bin horizontal forward road-band depth openness profile (0.0=close obstacle .. 1.0=deepest far road)
        // Computed directly from raw 214x120 DepthAnythingV2 (<0.05ms) strictly above third-person car roof (y=32%..60%)!
        var depthBins15 = [Double](repeating: 0.5, count: 15)
        if depthAvail, let d214 = depth214, d214.count >= FSDPerceptionEngine.gridW * FSDPerceptionEngine.gridH {
            let gw = FSDPerceptionEngine.gridW
            let gh = FSDPerceptionEngine.gridH
            let y0 = Int(Double(gh) * 0.32)
            let y1 = Int(Double(gh) * 0.60)
            let xStart = Int(Double(gw) * 0.08)
            let xEnd = Int(Double(gw) * 0.92)
            let xSpan = max(15, xEnd - xStart)
            var minF: Float = .greatestFiniteMagnitude
            var maxF: Float = -.greatestFiniteMagnitude
            for gy in y0...y1 {
                let row = gy * gw
                for gx in xStart..<xEnd {
                    let v = d214[row + gx]
                    if v.isFinite {
                        if v < minF { minF = v }
                        if v > maxF { maxF = v }
                    }
                }
            }
            let spanF = max(1e-4, maxF - minF)
            var colVals: [Double] = []
            colVals.reserveCapacity(180)
            for b in 0..<15 {
                let bx0 = xStart + (b * xSpan) / 15
                let bx1 = max(bx0 + 1, xStart + ((b + 1) * xSpan) / 15)
                colVals.removeAll(keepingCapacity: true)
                for gy in stride(from: y0, through: y1, by: 2) {
                    let row = gy * gw
                    for gx in stride(from: bx0, to: bx1, by: 2) {
                        let v = d214[row + gx]
                        if v.isFinite {
                            // DepthAnythingV2 outputs inverse depth (larger = closer obstacle) -> openness = 1 - norm
                            let closeness = max(0.0, min(1.0, Double((v - minF) / spanF)))
                            colVals.append(closeness)
                        }
                    }
                }
                if !colVals.isEmpty {
                    colVals.sort()
                    // 75th-percentile closeness catches partial lane blockers (parked car/pillar) while rejecting single-pixel noise
                    let p75 = colVals[min(colVals.count - 1, (colVals.count * 3) / 4)]
                    depthBins15[b] = max(0.0, min(1.0, 1.0 - p75))
                }
            }
        } else {
            // Fallback from 3-zone openness when full 214x120 depth is unavailable
            for b in 0..<15 {
                let u = Double(b) / 14.0
                if u < 0.5 {
                    let t = u * 2.0
                    depthBins15[b] = dLeft * (1.0 - t) + dCenter * t
                } else {
                    let t = (u - 0.5) * 2.0
                    depthBins15[b] = dCenter * (1.0 - t) + dRight * t
                }
            }
        }

        // 4e. High-Precision 214x120 Depth Ground-Plane Residual Obstacles + 12-Band Perspective Lane Corridor (<2.5ms)
        // Use real Heading-Up Minimap VO speed when valid so BEV acceleration stays synchronized without jumps!
        let prevOcc = occupancyMapper.latestSnapshot()
        let syncedSpeedMps = prevOcc.voValid ? prevOcc.voSpeedMps : egoForwardSpeedMps
        var fsdSnap: FSDPerceptionSnapshot = lock.withLock { cachedFSD }
        if !isQTEFastMode, depthAvail, let d214 = depth214, (depthUpdatedThisTick || runYOLO) {
            let semMapForFSD = lock.withLock { cachedSemSegClassMap }
            fsdSnap = fsdEngine.process(
                depthGrid: d214,
                pixelBuffer: pixelBuffer,
                cgImage: cgImage,
                yoloObjects: detectedObjects,
                timestamp: now,
                egoHeadingDeg: egoHeadingDeg,
                egoForwardSpeedMps: syncedSpeedMps,
                semClassMap64: semMapForFSD,
                isDriving: (cvMode == "driving")
            )
            lock.withLock { cachedFSD = fsdSnap }
            // Fuse high-precision corridor openness & dead-end/imminent obstacle alert directly into ANE depth outputs!
            if fsdSnap.available {
                dLeft = min(dLeft, fsdSnap.s0.leftOpen)
                dCenter = min(dCenter, fsdSnap.s0.centerOpen)
                dRight = min(dRight, fsdSnap.s0.rightOpen)
                if fsdSnap.s0.isFlatWall || fsdSnap.s0.frontBlockScore >= 0.72 || fsdSnap.s0.minCorridorDistM < 6.0 {
                    collisionRisk = true
                }
                if abs(fsdSnap.s0.obsAvoidShift) > 0.12 {
                    dBias = max(-1.0, min(1.0, dBias * 0.45 + fsdSnap.s0.obsAvoidShift * 0.90))
                }
            }
        }

        // 4f. YOLO26n-sem ADE20K 150-class Semantic Scene Segmentation (~5.6ms ANE, async on slowSemanticQueue at 4 Hz!)
        let semScene: SemanticSceneSnapshot = lock.withLock { cachedSemSeg }

        // 4g. Horizon + ADE20K SemSeg + Auto Temporal-Static Ego Mask + Nav-Coupled Dark-Depth Aim (<1.2ms CPU)
        var horizonAimSnap: HorizonDepthAimSnapshot = horizonBEVEngine.latestSnapshot()
        var horizonBEVSamples: [HorizonProjectedBEVSample] = []
        if !isQTEFastMode, depthAvail, let d214 = depth214 {
            let semMapNow = lock.withLock { cachedSemSegClassMap }
            let isDrivingNow = (cvMode == "driving")
            let isMovingNow = movingForward || syncedSpeedMps >= 1.2
            let waterAllowedNow: Bool = {
                if let pb = pixelBuffer {
                    return OccupancyBEVMapper.evaluatePhysicalWaterReferee(pixelBuffer: pb, isDriving: isDrivingNow).allowed
                }
                return false
            }()
            let hRes = horizonBEVEngine.process(
                depth214: d214,
                pixelBuffer: pixelBuffer,
                semClassMap64: semMapNow,
                yoloObjects: detectedObjects,
                navSteerBias: navSteerBias,
                isDriving: isDrivingNow,
                isMoving: isMovingNow,
                waterPhysicalAllowed: waterAllowedNow,
                timestamp: now
            )
            horizonAimSnap = hRes.snapshot
            if isDrivingNow {
                horizonBEVSamples = hRes.bevSamples
                if horizonAimSnap.imminentCollision {
                    collisionRisk = true
                }
                if horizonAimSnap.evadingVehicle {
                    dBias = max(-1.0, min(1.0, horizonAimSnap.aimSteer))
                } else if horizonAimSnap.available {
                    dBias = max(-1.0, min(1.0, dBias * 0.35 + horizonAimSnap.aimSteer * 0.65))
                }
            }
        }

        // 5b. Traditional CV Top-Right HUD Crop (refreshed asynchronously inside slowVisionQueue on live streams!)
        let topRightTexts = (pixelBuffer != nil)
            ? lock.withLock { cachedTopRightTexts }
            : cropAndReadTopRightHUD(pixelBuffer: pixelBuffer, cgImage: cgImage, now: now)
        let parsedCashUSD = Self.parseHUDCashUSD(from: topRightTexts)

        // 6. Lightweight OC-SORT Tracker + Sparse Optical Flow Camera Alignment + Traversability + Fingerprint + Multi-Tile Encoder
        let trackedObjects: [LightweightTrack]
        let cameraAlignment: CameraAlignmentState
        let traversability: TraversabilitySnapshot
        let sceneFingerprint: SceneFingerprintSnapshot
        let multiTileVision: MultiTileVisionSnapshot
        let worldMemory: [WorldMemoryEntity]
        let occupancyGrid: OccupancyGridSnapshot
        if isQTEFastMode {
            trackedObjects = []
            cameraAlignment = .neutral
            traversability = .clear
            sceneFingerprint = .empty
            multiTileVision = .empty
            worldMemory = egoWorldMemory.snapshot()
            occupancyGrid = occupancyMapper.latestSnapshot()
        } else {
            let dt: Double = lock.withLock {
                let prev = lastTrackingTime
                lastTrackingTime = now
                if prev <= 0 { return 0.067 }
                return max(0.01, min(0.50, now - prev))
            }
            // Compute calibrated camera yaw delta first so 30+ FPS OC-SORT tracks warp smoothly with screen rotation!
            let preHeadingDeltaRad: Double = lock.withLock {
                guard let prevH = prevEgoHeadingForBEV, abs(egoHeadingDeg) > 0.01 else { return 0.0 }
                var dDeg = egoHeadingDeg - prevH
                while dDeg > 180 { dDeg -= 360 }
                while dDeg < -180 { dDeg += 360 }
                return abs(dDeg) <= 32.0 ? (dDeg * .pi / 180.0) : 0.0
            }
            // Empirically calibrated GTA 6 (R) right-stick yaw rate: +37.4°/1.5s @ RX=0.60 => 41.5°/s = 0.725 rad/s!
            let preRStickYawRad = abs(rightStickX) >= 0.08 ? (rightStickX * 0.725 * dt) : 0.0
            let preYawRad = abs(preHeadingDeltaRad) > 0.002
                ? (abs(preRStickYawRad) > 0.001 ? (0.78 * preHeadingDeltaRad + 0.22 * preRStickYawRad) : preHeadingDeltaRad)
                : preRStickYawRad
            // Horizontal FOV ~66° (1.15 rad): panning right (+yaw) shifts image features LEFT (-camShiftX)
            let trackCamShiftX = max(-0.18, min(0.18, -preYawRad / 1.15))
            trackedObjects = tracker.update(detections: detectedObjects, dt: dt, camShiftX: trackCamShiftX)
            let egoVehicleCenterX: Double? = (cvMode == "driving")
                ? detectedObjects
                    .filter { $0.isVehicle && $0.y2 >= 0.72 && ($0.x + $0.w * 0.5) >= 0.25 && ($0.x + $0.w * 0.5) <= 0.75 }
                    .max(by: { ($0.w * $0.h) < ($1.w * $1.h) })
                    .map { $0.x + $0.w * 0.5 }
                : nil
            if let pixelBuffer {
                cameraAlignment = flowAnalyzer.analyze(
                    pixelBuffer: pixelBuffer,
                    dt: dt,
                    egoVehicleCenterX: egoVehicleCenterX,
                    rightStickActive: rightStickActive,
                    movingForward: movingForward
                )
            } else {
                cameraAlignment = .neutral
            }
            if depthAvail {
                traversability = traversabilityAnalyzer.analyze(
                    depthLeft: dLeft,
                    depthCenter: dCenter,
                    depthRight: dRight,
                    depthGrid3x3: dGrid,
                    pixelBuffer: pixelBuffer
                )
            } else {
                traversability = .clear
            }
            if let pixelBuffer {
                // Keep cached fingerprint & dispatch slow semantic tasks into `slowSemanticQueue`
                // strictly when ANE is idle (`!isDepthInFlight`) so DepthAnythingV2 runs uncontended at ~20 Hz!
                let (prevFP, prevCLIP, prevViT, shouldDispatchSlowSem, needCLIP, needViT, needSem, semModel) = lock.withLock { () -> (SceneFingerprintSnapshot, MultiTileVisionSnapshot, [Int: VehicleFineLabel], Bool, Bool, Bool, Bool, VNCoreMLModel?) in
                    let aneFree = !isDepthInFlight
                    let runC = aneFree && (now - lastMultiTileAt) >= 0.60
                    let runV = aneFree && (now - lastVehicleClassifyAt) >= 0.60
                    let runS = (vnSemSegModel != nil) && (now - lastSemSegAt) >= 0.10
                    if !isSlowSemanticInFlight && (runC || runV || runS) {
                        isSlowSemanticInFlight = true
                        return (cachedSceneFingerprint, cachedMultiTile, cachedVehicleLabels, true, runC, runV, runS, vnSemSegModel)
                    }
                    return (cachedSceneFingerprint, cachedMultiTile, cachedVehicleLabels, false, false, false, false, nil)
                }
                sceneFingerprint = prevFP
                multiTileVision = prevCLIP
                let vehicleLabels = prevViT
                if shouldDispatchSlowSem {
                    let detSnapshot = detectedObjects
                    let trkSnapshot = trackedObjects
                    let isDrivingSnapshot = (cvMode == "driving")
                    slowSemanticQueue.async { [weak self] in
                        guard let self else { return }
                        let tsNow = Date().timeIntervalSinceReferenceDate
                        let freshFP = self.sceneFingerprintAnalyzer.analyze(pixelBuffer: pixelBuffer, now: tsNow)
                        self.lock.withLock { self.cachedSceneFingerprint = freshFP }
                        if needSem, let semModel {
                            let tSem = Date().timeIntervalSinceReferenceDate
                            let sHnd = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
                            let semReq = VNCoreMLRequest(model: semModel)
                            semReq.imageCropAndScaleOption = .scaleFill
                            try? sHnd.perform([semReq])
                            let semMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tSem) * 1000).rounded()))
                            if let feat = (semReq.results as? [VNCoreMLFeatureValueObservation])?.first,
                               let arr = feat.featureValue.multiArrayValue {
                                let waterRef = OccupancyBEVMapper.evaluatePhysicalWaterReferee(
                                    pixelBuffer: pixelBuffer,
                                    isDriving: isDrivingSnapshot
                                )
                                let (decoded, rawMap) = Self.decodeADE20KClassMap(
                                    arr,
                                    latencyMs: semMs,
                                    now: tsNow,
                                    waterPhysicalAllowed: waterRef.allowed
                                )
                                self.lock.withLock {
                                    self.cachedSemSeg = decoded
                                    self.cachedSemSegClassMap = rawMap
                                    self.lastSemSegAt = tsNow
                                }
                            }
                        }
                        if needCLIP {
                            self.multiTileEncoder.loadEncoderIfPresent()
                            let freshCLIP = self.multiTileEncoder.encodeBatch(pixelBuffer: pixelBuffer, candidateObjects: detSnapshot)
                            self.lock.withLock {
                                self.cachedMultiTile = freshCLIP
                                self.lastMultiTileAt = tsNow
                            }
                        }
                        if needViT {
                            self.vehicleClassifier.loadIfPresent()
                            let freshViT = self.vehicleClassifier.classifyTracks(
                                pixelBuffer: pixelBuffer,
                                tracks: trkSnapshot,
                                now: tsNow,
                                maxPerFrame: 2
                            )
                            self.lock.withLock {
                                self.cachedVehicleLabels = freshViT
                                self.lastVehicleClassifyAt = tsNow
                            }
                        }
                        self.lock.withLock { self.isSlowSemanticInFlight = false }
                    }
                }
                // Calibrated camera Δyaw for BEV WorldMemory (live-measured GTA 6 RX=0.60 -> +37.4°/1.5s => 0.725 rad/s):
                // NEVER fall back to noisy `foeYawRad` while stationary (previously caused +35° phantom spin jitter while standing still!).
                let headingDeltaRad: Double = lock.withLock {
                    defer { if abs(egoHeadingDeg) > 0.01 { prevEgoHeadingForBEV = egoHeadingDeg } }
                    guard let prevH = prevEgoHeadingForBEV, abs(egoHeadingDeg) > 0.01 else { return 0.0 }
                    var dDeg = egoHeadingDeg - prevH
                    while dDeg > 180 { dDeg -= 360 }
                    while dDeg < -180 { dDeg += 360 }
                    // Deadzone < 0.85° eliminates single-pixel compass OCR shimmer while standing still!
                    return (abs(dDeg) >= 0.85 && abs(dDeg) <= 28.0) ? (dDeg * .pi / 180.0) : 0.0
                }
                let yawRateRad = BEVTuningStore.shared.current.rStickYawRateRadPerSec
                let rStickYawRad = abs(rightStickX) >= 0.08 ? (rightStickX * yawRateRad * dt) : 0.0
                let estDeltaYaw: Double = {
                    if abs(rStickYawRad) > 0.001 {
                        return abs(headingDeltaRad) > 0.005 ? (0.55 * headingDeltaRad + 0.45 * rStickYawRad) : rStickYawRad
                    }
                    if abs(headingDeltaRad) > 0.015 {
                        return headingDeltaRad
                    }
                    return 0.0
                }()
                let semClassMapNow = lock.withLock { cachedSemSegClassMap }
                // Short-Term Goal Loop: fetch nearest remembered vehicle from 360° World Memory (EVEN IF off-screen!)
                let stgGoalTuple: (label: String, latM: Double, distM: Double)? = (cvMode != "driving")
                    ? egoWorldMemory.nearestRememberedVehicle(maxDistM: 12.0).map {
                        (label: $0.fineLabelZh.isEmpty ? $0.yoloLabel.uppercased() : $0.fineLabelZh, latM: $0.xRightM, distM: $0.zForwardM)
                    }
                    : nil
                let occSnap = occupancyMapper.update(
                    pixelBuffer: pixelBuffer,
                    depth214: depth214,
                    yoloObjects: detectedObjects,
                    semClassMap64: semClassMapNow,
                    traversability: traversability,
                    fsdObstacles: fsdSnap.obstacles,
                    isDriving: cvMode == "driving",
                    movingForward: movingForward,
                    throttleNorm: cvMode == "driving"
                        ? min(1.0, max(0.0, egoForwardSpeedMps / 16.0))
                        : min(1.0, max(0.0, egoForwardSpeedMps / 2.2)),
                    compassDeltaYawDeg: estDeltaYaw * 180.0 / .pi,
                    now: now,
                    shortTermGoal: stgGoalTuple,
                    horizonSamples: horizonBEVSamples
                )
                occupancyGrid = occSnap
                // While driving, follow bottom-left minimap GPS strictly — do NOT let BEV detour hijack driving steering!
                if cvMode != "driving" && occSnap.detourActive && !occSnap.stairsAhead {
                    dBias = max(-1.0, min(1.0, dBias * 0.45 + occSnap.detourSteerX * 0.55))
                }
                let effectiveSpeedMps = occSnap.voValid ? occSnap.voSpeedMps : (egoForwardSpeedMps > 0.1 ? egoForwardSpeedMps : (cvMode == "driving" ? 10.0 : 2.2))
                let estDeltaZ = (occSnap.voValid || movingForward) ? max(0.0, effectiveSpeedMps * dt) : 0.0
                worldMemory = egoWorldMemory.update(
                    tracks: trackedObjects,
                    detectedObjects: detectedObjects,
                    vehicleLabels: vehicleLabels,
                    fsdObstacles: fsdSnap.obstacles,
                    clipTopTag: multiTileVision.topPrompts.first?.labelZh ?? "",
                    deltaYawRad: estDeltaYaw,
                    deltaForwardM: estDeltaZ,
                    now: now
                )
            } else {
                sceneFingerprint = .empty
                multiTileVision = .empty
                occupancyGrid = occupancyMapper.latestSnapshot()
                worldMemory = egoWorldMemory.update(
                    tracks: trackedObjects,
                    detectedObjects: detectedObjects,
                    vehicleLabels: vehicleClassifier.allCachedLabels(),
                    fsdObstacles: fsdSnap.obstacles,
                    clipTopTag: "",
                    deltaYawRad: 0,
                    deltaForwardM: 0,
                    now: now
                )
            }
        }

        return ANEPerceptionResult(
            timestamp: now,
            characterDetected: charDetected,
            characterCenterX: charX,
            characterCenterY: charY,
            characterBoxX: boxX,
            characterBoxY: boxY,
            characterBoxW: boxW,
            characterBoxH: boxH,
            cameraCenterRightX: camRX,
            humanCount: humanCount,
            promptDetected: pDet,
            promptText: pText,
            promptSuggestedButton: pBtn,
            ocrTextCount: ocrCount,
            allOCRTexts: allOCR,
            qteType: detectedQTE,
            depthAvailable: depthAvail,
            depthLeftOpen: dLeft,
            depthCenterOpen: dCenter,
            depthRightOpen: dRight,
            depthGrid3x3: dGrid,
            depthBins15: depthBins15,
            depthSteerBias: dBias,
            frontCollisionRisk: collisionRisk,
            depthFPS: liveDepthFPS,
            depthTTCSeconds: liveDepthTTC,
            detectedObjects: detectedObjects,
            saliencyPOIs: pois,
            horizonDetected: horizonDet,
            horizonAngleDeg: horizonDeg,
            cvMode: cvMode,
            cvModeConfidence: cvModeConf,
            cvModeReason: cvModeReason,
            visionLatencyMs: visionMs,
            depthLatencyMs: depthMs,
            objectLatencyMs: objMs,
            lightweightCV: lightweightCV,
            topRightStatusTexts: topRightTexts,
            compassCardinal: compCard,
            compassCardinalX: compCardX,
            gpsDistanceMeters: gpsDistM,
            gpsWaypointX: gpsWpX,
            hudCashUSD: parsedCashUSD,
            trackedObjects: trackedObjects,
            cameraAlignment: cameraAlignment,
            traversability: traversability,
            sceneFingerprint: sceneFingerprint,
            multiTileVision: multiTileVision,
            fsd: fsdSnap,
            worldMemory: worldMemory,
            semanticScene: semScene,
            occupancyGrid: occupancyGrid,
            horizonAim: horizonAimSnap
        )
    }

    /// Parses GTA 6 top-right wallet balance (e.g. "$107,444") while ignoring Lucia's "$0", small ammo/price fragments,
    /// and trailing-artifact typos like "$106,6391" (enforcing exact 3-digit comma grouping when commas are present).
    public static func parseHUDCashUSD(from texts: [String]) -> Int? {
        var best: Int? = nil
        for raw in texts {
            let s = raw.replacingOccurrences(of: " ", with: "")
                .replacingOccurrences(of: "S", with: "$")
            guard let dollarIdx = s.firstIndex(of: "$") else { continue }
            let after = s[s.index(after: dollarIdx)...]
            var token = ""
            for ch in after {
                if ch.isNumber || ch == "," {
                    token.append(ch)
                } else {
                    break
                }
            }
            guard !token.isEmpty else { continue }
            if token.contains(",") {
                let groups = token.split(separator: ",", omittingEmptySubsequences: false)
                guard groups.count >= 2,
                      !groups[0].isEmpty, groups[0].count <= 3,
                      groups.dropFirst().allSatisfy({ $0.count == 3 }) else {
                    continue
                }
            }
            let digits = token.replacingOccurrences(of: ",", with: "")
            guard !digits.isEmpty, let val = Int(digits), val >= 10, val <= 999_999_999 else { continue }
            if best == nil || val > best! {
                best = val
            }
        }
        return best
    }

    private static func parseGPSDistanceMeters(from raw: String) -> Double? {
        let s = raw.replacingOccurrences(of: " ", with: "").lowercased()
        let pattern = #"([0-9]+(?:\.[0-9]+)?)(km|公里|英里|mi|英尺|ft|yd|碼|公尺|米|m)"#
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)),
              let numRange = Range(match.range(at: 1), in: s),
              let unitRange = Range(match.range(at: 2), in: s),
              let val = Double(s[numRange]) else {
            return nil
        }
        let unit = String(s[unitRange])
        if unit == "km" || unit == "公里" { return val * 1000.0 }
        if unit == "mi" || unit == "英里" { return val * 1609.34 }
        if unit == "ft" || unit == "英尺" { return val * 0.3048 }
        if unit == "yd" || unit == "碼" { return val * 0.9144 }
        return val
    }

    private struct SceneLayoutCues {
        let isCinematicLetterbox: Bool
        let isPS5SystemOverlay: Bool
        let isGTAMenuBackdrop: Bool
        let isPauseMapHeader: Bool
        let isConfirmDialog: Bool

        static let none = SceneLayoutCues(
            isCinematicLetterbox: false,
            isPS5SystemOverlay: false,
            isGTAMenuBackdrop: false,
            isPauseMapHeader: false,
            isConfirmDialog: false
        )
    }

    /// Ultra-fast (<0.15ms) sparse pixel check for cinematic black letterbox bars, PS5 system overlays,
    /// GTA 6 Vice City purple/magenta menus (language-independent, catches zh-Hant), and the Pause Map header.
    private static func detectSceneLayoutCues(pixelBuffer: CVPixelBuffer?, cgImage: CGImage?) -> SceneLayoutCues {
        func evaluate(width w: Int, height h: Int, sample: (Double, Double) -> (r: Int, g: Int, b: Int)) -> SceneLayoutCues {
            guard w >= 64, h >= 36 else { return .none }
            @inline(__always)
            func luma(_ c: (r: Int, g: Int, b: Int)) -> Int { (c.r + c.g * 2 + c.b) >> 2 }

            // 1. Cinematic letterbox bars: pure flat black at top (ny=0.015) and bottom (ny=0.985) with bright content inside
            var topSum = 0, topMax = 0, botSum = 0, botMax = 0
            var innerTopSum = 0, innerBotSum = 0, midSum = 0
            for i in 0..<12 {
                let nx = 0.08 + (Double(i) / 11.0) * 0.84
                let tl = luma(sample(nx, 0.015))
                let bl = luma(sample(nx, 0.985))
                topSum += tl; if tl > topMax { topMax = tl }
                botSum += bl; if bl > botMax { botMax = bl }
                innerTopSum += luma(sample(nx, 0.075))
                innerBotSum += luma(sample(nx, 0.925))
                midSum += luma(sample(nx, 0.50))
            }
            let topMean = topSum / 12
            let botMean = botSum / 12
            let innerTopMean = innerTopSum / 12
            let innerBotMean = innerBotSum / 12
            let midMean = midSum / 12
            let isLetterbox = (topMean <= 10 && topMax <= 22 && botMean <= 10 && botMax <= 22)
                && (midMean >= 30)
                && ((innerTopMean - topMean) >= 18 || (innerBotMean - botMean) >= 18)

            // 2. PS5 Control Center / Home overlay: dark bottom dock + dark bottom-left corner + bright icons/cards above.
            //    Check BEFORE cinematic letterbox so dark night sky + PS5 black dock is NEVER misclassified as cutscene!
            var dockDark = 0
            for i in 0..<20 {
                let nx = 0.05 + (Double(i) / 19.0) * 0.90
                let l1 = luma(sample(nx, 0.91))
                let l2 = luma(sample(nx, 0.97))
                if l1 <= 18 && l2 <= 18 { dockDark += 1 }
            }
            var miniCornerSum = 0
            for gy in 0..<3 {
                for gx in 0..<3 {
                    let nx = 0.03 + Double(gx) * 0.05
                    let ny = 0.84 + Double(gy) * 0.05
                    miniCornerSum += luma(sample(nx, ny))
                }
            }
            let miniCornerMean = miniCornerSum / 9
            var cardBandSum = 0
            for i in 0..<10 {
                let nx = 0.08 + (Double(i) / 9.0) * 0.84
                cardBandSum += luma(sample(nx, 0.62))
            }
            let cardBandMean = cardBandSum / 10
            let isPS5Overlay = dockDark >= 14 && miniCornerMean <= 22 && cardBandMean >= 24

            // 3. GTA 6 Vice City purple/magenta settings & dialog backdrop (works in any UI language)
            var purpleCount = 0
            let gridN = 24
            for gy in 0..<4 {
                let ny = 0.14 + (Double(gy) / 3.0) * 0.72
                for gx in 0..<6 {
                    let nx = 0.08 + (Double(gx) / 5.0) * 0.84
                    let c = sample(nx, ny)
                    if c.r >= 70 && c.b >= 68 && (c.r - c.g) >= 18 && (c.b - c.g) >= 10 && abs(c.r - c.b) <= 80 {
                        purpleCount += 1
                    }
                }
            }
            let isGTAMenuPurple = (purpleCount * 100 / gridN) >= 45

            // 3b. GTA 6 Left-Sidebar Pause Menu (dark uniform left column x=0.04..0.24 + bright white selected row)
            var sbLumas: [Int] = []
            sbLumas.reserveCapacity(24)
            var sbSum = 0
            for gy in 0..<8 {
                let ny = 0.28 + (Double(gy) / 7.0) * 0.62
                for nx in [0.04, 0.14, 0.24] {
                    let lv = luma(sample(nx, ny))
                    sbLumas.append(lv)
                    sbSum += lv
                }
            }
            let sbMean = Double(sbSum) / Double(max(1, sbLumas.count))
            var sbVarSum = 0.0
            for lv in sbLumas {
                let d = Double(lv) - sbMean
                sbVarSum += d * d
            }
            let sbStd = sqrt(sbVarSum / Double(max(1, sbLumas.count)))
            var sbHighlightRows = 0
            for gy in 0..<12 {
                let ny = 0.18 + (Double(gy) / 11.0) * 0.40
                let l0 = luma(sample(0.04, ny))
                let l1 = luma(sample(0.10, ny))
                let l2 = luma(sample(0.16, ny))
                let l3 = luma(sample(0.22, ny))
                if min(min(l0, l1), min(l2, l3)) >= 140 {
                    sbHighlightRows += 1
                }
            }
            let isLeftSidebarPauseMenu = !isLetterbox && !isPS5Overlay
                && sbMean >= 22.0 && sbMean <= 68.0
                && sbStd <= 18.0
                && sbHighlightRows >= 1
            let isGTAMenu = isGTAMenuPurple || isLeftSidebarPauseMenu

            // 4. GTA 6 Pause Map dark top header bar (ny=0.035 uniform dark slate) over day OR night blue/purple map
            var headerHit = 0
            var headerLumas: [Int] = []
            headerLumas.reserveCapacity(14)
            var headerSum = 0
            var belowHeaderSum = 0
            for i in 0..<14 {
                let nx = 0.06 + (Double(i) / 13.0) * 0.88
                let hc = sample(nx, 0.035)
                let hl = luma(hc)
                headerLumas.append(hl)
                headerSum += hl
                if hl >= 15 && hl <= 88 && abs(hc.r - hc.b) <= 40 && abs(hc.r - hc.g) <= 32 {
                    headerHit += 1
                }
                belowHeaderSum += luma(sample(nx, 0.14))
            }
            let headerMean = headerSum / 14
            let belowHeaderMean = belowHeaderSum / 14
            var hdrVarSum = 0.0
            for hl in headerLumas {
                let d = Double(hl - headerMean)
                hdrVarSum += d * d
            }
            let headerStd = sqrt(hdrVarSum / 14.0)
            var mapBlueCount = 0
            for gy in 0..<6 {
                let ny = 0.15 + (Double(gy) / 5.0) * 0.65
                for gx in 0..<8 {
                    let nx = 0.10 + (Double(gx) / 7.0) * 0.75
                    let mc = sample(nx, ny)
                    if mc.b > mc.r + 10 && mc.b >= 55 {
                        mapBlueCount += 1
                    }
                }
            }
            let isDayPauseMap = (headerHit >= 11) && (belowHeaderMean >= 120) && (belowHeaderMean - headerMean >= 55)
            let isNightPauseMap = (headerHit >= 11) && (headerStd <= 12.0) && (mapBlueCount >= 12)
            let isPauseMap = isDayPauseMap || isNightPauseMap

            // 5. Modal Confirm Dialog / GTA Title / Pause overlay: uniformly dark outer scrim with distinct centered panel
            let outerPoints: [(Double, Double)] = [
                (0.04, 0.06), (0.96, 0.06),
                (0.04, 0.50), (0.96, 0.50),
                (0.04, 0.94), (0.96, 0.94)
            ]
            var outerSum = 0
            var outerMax = 0
            for (ox, oy) in outerPoints {
                let ol = luma(sample(ox, oy))
                outerSum += ol
                if ol > outerMax { outerMax = ol }
            }
            let outerMean = outerSum / outerPoints.count
            var centerSum = 0
            for gy in 0..<3 {
                let ny = 0.40 + Double(gy) * 0.10
                for gx in 0..<3 {
                    let nx = 0.34 + Double(gx) * 0.16
                    centerSum += luma(sample(nx, ny))
                }
            }
            let centerMean = centerSum / 9
            let isConfirmDialog = !isLetterbox && !isPS5Overlay
                && outerMax <= 26 && outerMean <= 18
                && centerMean >= 30 && (centerMean - outerMean) >= 18

            return SceneLayoutCues(
                isCinematicLetterbox: isLetterbox,
                isPS5SystemOverlay: isPS5Overlay,
                isGTAMenuBackdrop: isGTAMenu,
                isPauseMapHeader: isPauseMap,
                isConfirmDialog: isConfirmDialog
            )
        }

        if let pb = pixelBuffer {
            let fmt = CVPixelBufferGetPixelFormatType(pb)
            let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
            let isRGBA = (fmt == kCVPixelFormatType_32RGBA)
            guard isBGRA || isRGBA else { return .none }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let w = CVPixelBufferGetWidth(pb)
            let h = CVPixelBufferGetHeight(pb)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return .none }
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            return evaluate(width: w, height: h) { nx, ny in
                let px = max(0, min(w - 1, Int((nx * Double(w - 1)).rounded())))
                let py = max(0, min(h - 1, Int((ny * Double(h - 1)).rounded())))
                let off = py * bpr + px * 4
                return isBGRA ? (Int(ptr[off + 2]), Int(ptr[off + 1]), Int(ptr[off])) : (Int(ptr[off]), Int(ptr[off + 1]), Int(ptr[off + 2]))
            }
        } else if let cg = cgImage {
            let w = min(160, max(64, cg.width))
            let h = min(90, max(36, cg.height))
            let bpr = w * 4
            var rgba = [UInt8](repeating: 0, count: h * bpr)
            let ok: Bool = rgba.withUnsafeMutableBytes { rawBuf in
                guard let base = rawBuf.baseAddress,
                      let ctx = CGContext(
                        data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                      ) else { return false }
                ctx.interpolationQuality = .low
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            guard ok else { return .none }
            return evaluate(width: w, height: h) { nx, ny in
                let px = max(0, min(w - 1, Int((nx * Double(w - 1)).rounded())))
                let py = max(0, min(h - 1, Int((ny * Double(h - 1)).rounded())))
                let off = py * bpr + px * 4
                return (Int(rgba[off]), Int(rgba[off + 1]), Int(rgba[off + 2]))
            }
        }
        return .none
    }

    /// Ultra-fast (<0.1ms) CV Action-Mode Classifier using decomposed YOLO objects, protagonist box, horizon roll, OCR, and layout cues.
    private static func classifyActionMode(
        objects: [DetectedSceneObject],
        characterDetected: Bool,
        characterBoxH: Double,
        horizonDetected: Bool,
        horizonAngleDeg: Double,
        promptText: String,
        ocrTextCount: Int,
        layoutCues: SceneLayoutCues = .none
    ) -> (mode: String, confidence: Double, reason: String) {
        let lowerPrompt = promptText.lowercased()
        if lowerPrompt.contains("rotate") || lowerPrompt.contains("lockpick") || lowerPrompt.contains("slim jim") || lowerPrompt.contains("safe") {
            return ("cracking_minigame", 0.90, "prompt_lockpick")
        }

        // 1. Visual Menu / Cutscene / PS5 System Overlay cues FIRST (check PS5 Overlay BEFORE letterbox
        //    so night sky + PS5 bottom dock never traps the AI in cutscene_dialogue!)
        if layoutCues.isPS5SystemOverlay {
            return ("menu_or_cutscene", 0.94, "ps5_system_overlay")
        }
        if layoutCues.isCinematicLetterbox {
            return ("menu_or_cutscene", 0.92, "cinematic_letterbox")
        }
        if layoutCues.isGTAMenuBackdrop {
            return ("menu_or_cutscene", 0.92, "gta_menu_backdrop")
        }

        // 2. Check for aircraft/helicopter or strong banking horizon roll
        if objects.contains(where: { $0.label.lowercased() == "airplane" && $0.w >= 0.16 }) {
            return ("flying", 0.88, "aircraft_detected")
        }
        if horizonDetected && abs(horizonAngleDeg) >= 7.5 && !characterDetected {
            return ("flying", 0.74, String(format: "horizon_bank_%.1fdeg", horizonAngleDeg))
        }

        // 3. Check for player vehicle occupying lower-center driving position.
        //    Tightened geometry prevents parked cars/trucks viewed on foot (wide w>0.74 or higher botY<0.84)
        //    from triggering false driving, while still allowing narrow rear-view vehicles anchored at botY>=0.86.
        let playerVehicle = objects.first { obj in
            let lbl = obj.label.lowercased()
            let midX = obj.x + obj.w * 0.5
            let botY = obj.y + obj.h
            if lbl == "train" {
                return obj.w >= 0.21 && obj.w <= 0.72 && midX >= 0.34 && midX <= 0.66 && botY >= 0.85
            }
            let isDriveVehicle = (lbl == "car" || lbl == "truck" || lbl == "bus" || lbl == "motorcycle")
            guard isDriveVehicle else { return false }
            let standardEgo = obj.w >= 0.22 && obj.w <= 0.74 && obj.h >= 0.16 && midX >= 0.32 && midX <= 0.68 && botY >= 0.85 && obj.y >= 0.38
            let narrowRearEgo = obj.w >= 0.19 && obj.w < 0.22 && obj.h >= 0.20 && midX >= 0.36 && midX <= 0.64 && botY >= 0.86
            let tallTruckEgo = (lbl == "truck" || lbl == "bus") && obj.w >= 0.38 && obj.w <= 0.92 && obj.h >= 0.60 && midX >= 0.34 && midX <= 0.66 && botY >= 0.92
            return standardEgo || narrowRearEgo || tallTruckEgo
        }

        // 4. Standing/walking third-person protagonist check:
        //    Fuses BOTH Vision VNDetectHumanRectangles AND YOLO11n "person" in the protagonist zone
        //    (catches close-up / head-and-shoulders / occluded on-foot views where Vision human detector misses!).
        let yoloProtagonist = objects.first { obj in
            guard obj.label.lowercased() == "person" && obj.confidence >= 0.38 else { return false }
            let midX = obj.x + obj.w * 0.5
            let botY = obj.y + obj.h
            return obj.h >= 0.24 && midX >= 0.20 && midX <= 0.72 && botY >= 0.62
        }

        let bestHumanH = max(characterDetected ? characterBoxH : 0.0, yoloProtagonist?.h ?? 0.0)
        let hasProtagonist = (characterDetected && characterBoxH >= 0.24) || (yoloProtagonist != nil)

        let isStandingProtagonist: Bool = {
            guard hasProtagonist else { return false }
            if playerVehicle != nil {
                // If a tall standing human (h >= 0.36) is clearly visible outside/beside a car
                // (e.g., walking past a bus or lockpicking a car door), treat as on_foot — NOT driving!
                return bestHumanH >= 0.36
            }
            return bestHumanH >= 0.24
        }()

        if isStandingProtagonist {
            let reason = (characterDetected && characterBoxH >= 0.24) ? "protagonist_standing" : "yolo_protagonist"
            return ("on_foot", 0.88, reason)
        }

        if playerVehicle != nil {
            return ("driving", 0.92, "center_vehicle_box")
        }

        if objects.contains(where: { $0.label.lowercased() == "boat" && $0.w >= 0.20 }) {
            return ("driving", 0.84, "boat_detected")
        }

        // 5. Visual Pause Map header or Confirm Dialog / Title modal (no OCR required!)
        if layoutCues.isPauseMapHeader && !hasProtagonist {
            return ("menu_or_cutscene", 0.88, "pause_map_header")
        }
        if layoutCues.isConfirmDialog && !hasProtagonist {
            return ("menu_or_cutscene", 0.86, "confirm_dialog")
        }

        return ("unknown", 0.35, "ambiguous")
    }

    /// Scans OCR text observations for GTA interactive prompts (enter vehicle, open door, talk, loot, phone, menus).
    private static func extractActionPrompt(from observations: [VNRecognizedTextObservation]) -> (detected: Bool, text: String, button: String) {
        let promptKeywords: [(keyword: String, button: String)] = [
            ("enter", "triangle"), ("exit", "triangle"), ("open", "triangle"), ("loot", "triangle"),
            ("talk", "triangle"), ("rob", "triangle"), ("pick up", "triangle"), ("interact", "triangle"),
            ("上車", "triangle"), ("下車", "triangle"), ("開門", "triangle"), ("互動", "triangle"), ("拿取", "triangle"),
            ("focus", "focus"), ("l3", "focus"), ("r3", "focus"),
            ("hold", "triangle"), ("press", "cross"), ("continue", "cross"), ("confirm", "cross"), ("skip", "cross"),
            ("確定", "cross"), ("繼續", "cross"), ("跳過", "cross"),
            ("back", "circle"), ("cancel", "circle"), ("close", "circle"), ("返回", "circle"), ("關閉", "circle"),
            ("take cover", "r1"), ("study", "r1")
        ]

        var matchedTexts: [String] = []
        var chosenButton = "none"

        for obs in observations {
            guard let top = obs.topCandidates(1).first else { continue }
            let raw = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard raw.count >= 2 else { continue }
            let lower = raw.lowercased()

            // Focus on HUD prompt regions (top-left help, bottom-center/right prompts)
            let box = obs.boundingBox
            let inPromptZone = (box.midY < 0.30) || (box.midY > 0.72 && box.midX < 0.48)
            guard inPromptZone else { continue }

            for (kw, btn) in promptKeywords {
                if lower.contains(kw) {
                    matchedTexts.append(raw)
                    if chosenButton == "none" { chosenButton = btn }
                    break
                }
            }
        }

        if matchedTexts.isEmpty {
            return (false, "", "none")
        }
        return (true, matchedTexts.prefix(2).joined(separator: " | "), chosenButton)
    }

    /// Dedicated Layer-0 QTE / Minigame OCR classifier (carjacking mash □, L/R lockpick, Key Cloner signal match).
    private static func detectQTEType(from observations: [VNRecognizedTextObservation]) -> String {
        let allLower = observations.compactMap { $0.topCandidates(1).first?.string.lowercased() }.joined(separator: " ")
        guard !allLower.isEmpty else { return "none" }

        // 1. Rapid Mash □ Square (carjacking struggle / grappling / resisting)
        let mashKeywords = ["mash", "tap", "struggle", "resist", "break free", "shove", "pull out", "連按", "方塊", "掙脫", "拉扯"]
        if mashKeywords.contains(where: { allLower.contains($0) }) {
            return "mash_square"
        }

        // 2. Key Cloner / Signal Hack minigame
        let clonerKeywords = ["cloner", "clone key", "signal", "frequency", "align", "jammer", "複製", "遙控器", "訊號"]
        if clonerKeywords.contains(where: { allLower.contains($0) }) {
            return "key_cloner"
        }

        // 3. Safe / Lockpick L or R stick rotation
        let lockLKeywords = ["rotate l", "left stick", "safe dial", "turn l", "保險箱"]
        if lockLKeywords.contains(where: { allLower.contains($0) }) {
            return "lockpick_l"
        }
        let lockRKeywords = ["rotate r", "right stick", "slim jim", "lockpick", "snap gun", "turn r", "撬鎖", "開鎖"]
        if lockRKeywords.contains(where: { allLower.contains($0) }) {
            return "lockpick_r"
        }

        return "none"
    }

    @inline(__always)
    private static func extractDepthPixelBuffer(from req: VNCoreMLRequest) -> CVPixelBuffer? {
        if let pixelObs = req.results?.first as? VNPixelBufferObservation {
            return pixelObs.pixelBuffer
        } else if let featObs = req.results?.first as? VNCoreMLFeatureValueObservation,
                  let pb = featObs.featureValue.imageBufferValue {
            return pb
        }
        return nil
    }

    @inline(__always)
    public static func median3(_ a: Float, _ b: Float, _ c: Float) -> Float {
        max(min(a, b), min(max(a, b), c))
    }

    @inline(__always)
    public static func median3(_ a: Double, _ b: Double, _ c: Double) -> Double {
        max(min(a, b), min(max(a, b), c))
    }

    /// Computes flicker-free `D_smooth` from the 3-frame sliding ring buffer `[D(t-2), D(t-1), D(t)]`.
    /// - 1 frame: raw `D(t)`
    /// - 2 frames: EMA `0.62 * D(t) + 0.38 * D(t-1)`
    /// - 3 frames: exact per-pixel Median-of-3 (100% immune to single-frame headlight/shadow depth spikes!)
    public static func smoothDepth214Ring(_ ring: [[Float]]) -> [Float] {
        guard let latest = ring.last else { return [] }
        let n = latest.count
        if ring.count == 1 { return latest }
        if ring.count == 2 {
            let prev = ring[0]
            guard prev.count == n else { return latest }
            var out = [Float](repeating: 0, count: n)
            for i in 0..<n {
                out[i] = 0.62 * latest[i] + 0.38 * prev[i]
            }
            return out
        }
        let d0 = ring[ring.count - 3]
        let d1 = ring[ring.count - 2]
        let d2 = latest
        guard d0.count == n, d1.count == n else { return latest }
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            out[i] = median3(d0[i], d1[i], d2[i])
        }
        return out
    }

    /// Computes scale-free Time-To-Collision directly from 3 stacked inverse-depth frames `[D(t-2), D(t-1), D(t)]`.
    /// Because `DepthAnythingV2` outputs inverse depth `d ∝ 1/Z`, the scale factor cancels out exactly:
    /// `TTC = d0 * (t2 - t0) / (d2 - d0)`!
    /// Requires monotonic closing (`d1 >= d0 - 0.004 && d2 > d1`) so single-frame glare spikes NEVER false-trigger.
    public static func compute3FrameDepthTTC(ring: [[Float]], timestamps: [TimeInterval]) -> Double {
        guard ring.count >= 3, timestamps.count >= 3 else { return 99.0 }
        let dw = FSDPerceptionEngine.gridW
        let dh = FSDPerceptionEngine.gridH
        let expected = dw * dh
        let f0 = ring[ring.count - 3]
        let f1 = ring[ring.count - 2]
        let f2 = ring[ring.count - 1]
        guard f0.count == expected, f1.count == expected, f2.count == expected else { return 99.0 }
        let dt = timestamps[timestamps.count - 1] - timestamps[timestamps.count - 3]
        guard dt >= 0.03 && dt <= 0.80 else { return 99.0 }

        let y0 = Int(Double(dh) * 0.46), y1 = Int(Double(dh) * 0.72)
        let x0 = Int(Double(dw) * 0.35), x1 = Int(Double(dw) * 0.65)
        func corridorP75(_ grid: [Float]) -> Double {
            var vals: [Float] = []
            vals.reserveCapacity(((y1 - y0) / 2 + 1) * ((x1 - x0) / 2 + 1))
            var y = y0
            while y < y1 {
                let row = y * dw
                var x = x0
                while x < x1 {
                    vals.append(grid[row + x])
                    x += 2
                }
                y += 2
            }
            guard !vals.isEmpty else { return 0.0 }
            vals.sort()
            return Double(vals[min(vals.count - 1, Int(Double(vals.count) * 0.75))])
        }

        let d0 = corridorP75(f0)
        let d1 = corridorP75(f1)
        let d2 = corridorP75(f2)
        // Require monotonic 3-frame approach + meaningful closing delta + close enough inverse depth
        guard d0 > 0.05, d1 >= (d0 - 0.004), d2 > d1, (d2 - d0) >= 0.025, d2 >= 0.35 else {
            return 99.0
        }
        let ttc = (d0 * dt) / (d2 - d0)
        return max(0.15, min(10.0, ttc))
    }

    /// Pushes a newly completed DepthAnythingV2 frame into the 3-frame sliding ring buffer `[D(t-2), D(t-1), D(t)]`
    /// and updates the lock-protected `D_smooth` cache, rolling `depthFPS`, 3-frame stacked `depthTTCSeconds`,
    /// and uploads the crisp anchor frame to `metalDepthWarper` for 60 FPS GPU composite warping.
    private func ingestDepthPixelBufferIntoRing(
        _ pb: CVPixelBuffer,
        sourceRGBPixelBuffer: CVPixelBuffer? = nil,
        latencyMs: Int,
        now: TimeInterval
    ) -> (leftOpen: Double, centerOpen: Double, rightOpen: Double, grid3x3: [Double], steerBias: Double, collisionRisk: Bool, depth214x120: [Float], depthFPS: Double, depthTTCSeconds: Double) {
        let stats = Self.analyzeDepthPixelBuffer(pb)
        let useMetalAnchorMode = (sourceRGBPixelBuffer != nil && metalDepthWarper.isAvailable)
        if let srcRGB = sourceRGBPixelBuffer, metalDepthWarper.isAvailable {
            metalDepthWarper.ingestAnchorDepth(stats.depth214x120, pixelBuffer: srcRGB, timestamp: now)
        }
        return lock.withLock {
            depth214Ring.append(stats.depth214x120)
            depthTimestampsRing.append(now)
            if depth214Ring.count > 3 {
                depth214Ring.removeFirst(depth214Ring.count - 3)
                depthTimestampsRing.removeFirst(depthTimestampsRing.count - 3)
            }

            recentDepthDoneTimes.append(now)
            recentDepthDoneTimes.removeAll { (now - $0) > 2.0 }
            let liveFPS: Double
            if recentDepthDoneTimes.count >= 2, let firstTs = recentDepthDoneTimes.first {
                let span = max(0.25, now - firstTs)
                liveFPS = Double(recentDepthDoneTimes.count - 1) / span
            } else {
                liveFPS = latencyMs > 0 ? min(20.0, 1000.0 / Double(latencyMs)) : 0.0
            }

            let depthTTC = Self.compute3FrameDepthTTC(ring: depth214Ring, timestamps: depthTimestampsRing)

            depthGridRing.append(stats.grid3x3)
            if depthGridRing.count > 3 { depthGridRing.removeFirst(depthGridRing.count - 3) }

            depthTripletRing.append((stats.leftOpen, stats.centerOpen, stats.rightOpen, stats.steerBias))
            if depthTripletRing.count > 3 { depthTripletRing.removeFirst(depthTripletRing.count - 3) }

            // In 4Hz-anchor + 60fps-GPU-warp mode, keep the fresh crisp anchor directly instead of 3-frame lagging median
            let smooth214 = useMetalAnchorMode ? stats.depth214x120 : Self.smoothDepth214Ring(depth214Ring)

            let smoothGrid: [Double]
            if depthGridRing.count >= 3 {
                let g0 = depthGridRing[0], g1 = depthGridRing[1], g2 = depthGridRing[2]
                smoothGrid = (0..<9).map { Self.median3(g0[$0], g1[$0], g2[$0]) }
            } else if depthGridRing.count == 2 {
                let g0 = depthGridRing[0], g1 = depthGridRing[1]
                smoothGrid = (0..<9).map { 0.62 * g1[$0] + 0.38 * g0[$0] }
            } else {
                smoothGrid = stats.grid3x3
            }

            let sLeft: Double
            let sCenter: Double
            let sRight: Double
            let sBias: Double
            if depthTripletRing.count >= 3 {
                let t0 = depthTripletRing[0], t1 = depthTripletRing[1], t2 = depthTripletRing[2]
                sLeft = Self.median3(t0.0, t1.0, t2.0)
                sCenter = Self.median3(t0.1, t1.1, t2.1)
                sRight = Self.median3(t0.2, t1.2, t2.2)
                sBias = Self.median3(t0.3, t1.3, t2.3)
            } else if depthTripletRing.count == 2 {
                let t0 = depthTripletRing[0], t1 = depthTripletRing[1]
                sLeft = 0.62 * t1.0 + 0.38 * t0.0
                sCenter = 0.62 * t1.1 + 0.38 * t0.1
                sRight = 0.62 * t1.2 + 0.38 * t0.2
                sBias = 0.62 * t1.3 + 0.38 * t0.3
            } else {
                sLeft = stats.leftOpen; sCenter = stats.centerOpen; sRight = stats.rightOpen; sBias = stats.steerBias
            }
            let sCollision = sCenter < 0.24 || (stats.collisionRisk && sCenter < 0.34) || depthTTC <= 1.25
            let effCenter = depthTTC <= 1.25 ? min(sCenter, 0.20) : sCenter

            cachedDepthAvailable = true
            cachedDepthLeft = sLeft
            cachedDepthCenter = effCenter
            cachedDepthRight = sRight
            cachedDepthGrid = smoothGrid
            cachedDepthBias = sBias
            cachedCollisionRisk = sCollision
            cachedDepth214x120 = smooth214
            cachedDepthFPS = liveFPS
            cachedDepthTTCSeconds = depthTTC
            lastDepthCompletedAt = now
            lastDepthLatencyMs = latencyMs
            if let hm = stats.heatmap { latestHeatmapCG = hm }

            return (sLeft, effCenter, sRight, smoothGrid, sBias, sCollision, smooth214, liveFPS, depthTTC)
        }
    }

    /// Reads the `DepthAnythingV2SmallF16` output depth `CVPixelBuffer` (OneComponent16Half or 32Float)
    /// in the forward road band (rows 45%..85%) and computes Left / Center / Right 3D openness!
    /// Note: Depth Anything V2 outputs inverse depth (higher value = CLOSER obstacle, lower value = FARTHER open road).
    private static func analyzeDepthPixelBuffer(_ pb: CVPixelBuffer) -> (leftOpen: Double, centerOpen: Double, rightOpen: Double, grid3x3: [Double], steerBias: Double, collisionRisk: Bool, heatmap: CGImage?, depth214x120: [Float]) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let d214Count = FSDPerceptionEngine.gridW * FSDPerceptionEngine.gridH
        guard w >= 16, h >= 16, let base = CVPixelBufferGetBaseAddress(pb) else {
            return (1, 1, 1, [1, 1, 1, 1, 1, 1, 1, 1, 1], 0, false, nil, [Float](repeating: 0, count: d214Count))
        }

        let isFloat16 = (fmt == kCVPixelFormatType_OneComponent16Half)
        let isFloat32 = (fmt == kCVPixelFormatType_OneComponent32Float)

        func readDepth(x: Int, y: Int) -> Double {
            let rowPtr = base.advanced(by: y * bpr)
            if isFloat16 {
                let val = rowPtr.assumingMemoryBound(to: Float16.self)[x]
                return Double(val)
            } else if isFloat32 {
                let val = rowPtr.assumingMemoryBound(to: Float32.self)[x]
                return Double(val)
            } else {
                let val = rowPtr.assumingMemoryBound(to: UInt8.self)[x]
                return Double(val) / 255.0
            }
        }

        // Extract full 214x120 raw float inverse-depth grid for FSD ground-plane residual & obstacle detection (<0.25ms)
        // Mask out GTA 6 bottom-left minimap HUD (x < 27%, y >= 65%) so the minimap NEVER spawns phantom left obstacles!
        let fsdW = FSDPerceptionEngine.gridW
        let fsdH = FSDPerceptionEngine.gridH
        let mmX1Fsd = Int(Double(fsdW) * 0.27)
        let mmY0Fsd = Int(Double(fsdH) * 0.65)
        var depth214 = [Float](repeating: 0, count: d214Count)
        var validMinF: Float = .greatestFiniteMagnitude
        for gy in 0..<fsdH {
            let py = min(h - 1, (gy * h) / fsdH)
            let rowBase = gy * fsdW
            for gx in 0..<fsdW {
                if gy >= mmY0Fsd && gx < mmX1Fsd { continue }
                let px = min(w - 1, (gx * w) / fsdW)
                let d = readDepth(x: px, y: py)
                let fv = d.isFinite ? Float(d) : 0
                depth214[rowBase + gx] = fv
                if fv < validMinF { validMinF = fv }
            }
        }
        let neutralMinF: Float = validMinF.isFinite ? validMinF : 0
        for gy in mmY0Fsd..<fsdH {
            let rowBase = gy * fsdW
            for gx in 0..<mmX1Fsd {
                depth214[rowBase + gx] = neutralMinF
            }
        }

        // Render a crisp 96x54 colorized Inferno heatmap (<0.3ms) + compute 3-zone road depth
        // Exclude bottom-left minimap ROI (x < 27%, y >= 65%) from min/max normalization & grid stats!
        let hmW = 96, hmH = 54
        let mmX1Hm = Int(Double(hmW) * 0.27)
        let mmY0Hm = Int(Double(hmH) * 0.65)
        var minD = Double.greatestFiniteMagnitude
        var maxD = -Double.greatestFiniteMagnitude
        var rawGrid = [Double](repeating: 0, count: hmW * hmH)
        for gy in 0..<hmH {
            let py = min(h - 1, (gy * h) / hmH)
            for gx in 0..<hmW {
                if gy >= mmY0Hm && gx < mmX1Hm { continue }
                let px = min(w - 1, (gx * w) / hmW)
                let d = readDepth(x: px, y: py)
                if d.isFinite {
                    rawGrid[gy * hmW + gx] = d
                    if d < minD { minD = d }
                    if d > maxD { maxD = d }
                }
            }
        }
        if !minD.isFinite { minD = 0 }
        if !maxD.isFinite { maxD = 1 }
        let span = max(0.0001, maxD - minD)

        var rgba = [UInt8](repeating: 255, count: hmW * hmH * 4)
        var zoneVals: [[Double]] = [[], [], []]
        zoneVals[0].reserveCapacity(500)
        zoneVals[1].reserveCapacity(500)
        zoneVals[2].reserveCapacity(500)
        var topBandVals: [Double] = []
        topBandVals.reserveCapacity(900)
        var gridCloseness = [Double](repeating: 0, count: 9)
        var gridCnt = [Int](repeating: 0, count: 9)

        for gy in 0..<hmH {
            // Forward road corridor strictly ABOVE the player's own third-person car roof/trunk (30%..59% height)
            let inRoadBand = (gy >= 16 && gy <= 32)
            let inTopSkyBand = (gy >= 2 && gy <= 11)
            let rowCell = min(2, (gy * 3) / hmH)
            for gx in 0..<hmW {
                let idx = (gy * hmW + gx) * 4
                if gy >= mmY0Hm && gx < mmX1Hm {
                    // Visually mask out bottom-left minimap region on Depth heatmap
                    rgba[idx] = 10
                    rgba[idx + 1] = 15
                    rgba[idx + 2] = 24
                    rgba[idx + 3] = 255
                    continue
                }
                let t = max(0.0, min(1.0, (rawGrid[gy * hmW + gx] - minD) / span)) // 1.0=CLOSE(red/yellow), 0.0=FAR(deep blue)
                let colCell = min(2, (gx * 3) / hmW)
                let gIdx = rowCell * 3 + colCell
                gridCloseness[gIdx] += t
                gridCnt[gIdx] += 1
                if inTopSkyBand && gx >= 14 && gx <= 82 {
                    topBandVals.append(t)
                }
                if inRoadBand && gx >= 10 && gx <= 85 {
                    let z = gx < 36 ? 0 : (gx < 60 ? 1 : 2)
                    zoneVals[z].append(t)
                }
                // Colorize: Far(0.0)=Deep Navy -> Mid(0.5)=Magenta/Purple -> Close(1.0)=Bright Orange/Yellow
                let r: UInt8
                let g: UInt8
                let b: UInt8
                if t < 0.35 {
                    let u = t / 0.35
                    r = UInt8(clamping: Int(15 + u * 85))
                    g = UInt8(clamping: Int(20 + u * 25))
                    b = UInt8(clamping: Int(75 + u * 115))
                } else if t < 0.70 {
                    let u = (t - 0.35) / 0.35
                    r = UInt8(clamping: Int(100 + u * 135))
                    g = UInt8(clamping: Int(45 + u * 55))
                    b = UInt8(clamping: Int(190 - u * 130))
                } else {
                    let u = (t - 0.70) / 0.30
                    r = UInt8(clamping: Int(235 + u * 20))
                    g = UInt8(clamping: Int(100 + u * 145))
                    b = UInt8(clamping: Int(60 - u * 40))
                }
                rgba[idx] = r
                rgba[idx + 1] = g
                rgba[idx + 2] = b
                rgba[idx + 3] = 255
            }
        }

        let heatmapCG: CGImage? = rgba.withUnsafeMutableBytes { rawPtr in
            guard let basePtr = rawPtr.baseAddress,
                  let ctx = CGContext(
                    data: basePtr,
                    width: hmW,
                    height: hmH,
                    bitsPerComponent: 8,
                    bytesPerRow: hmW * 4,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                  ) else { return nil }
            return ctx.makeImage()
        }

        // Blend 60% 85th-percentile peak closeness + 40% mean so thin obstacles (poles, pedestrians, oncoming cars)
        // are NEVER washed out by surrounding asphalt!
        func zoneMetrics(_ vals: [Double]) -> (openness: Double, peakCloseness: Double) {
            guard !vals.isEmpty else { return (1.0, 0.0) }
            let sorted = vals.sorted()
            let meanVal = vals.reduce(0.0, +) / Double(vals.count)
            let p85 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.85))]
            let blended = 0.60 * p85 + 0.40 * meanVal
            return (max(0.0, min(1.0, 1.0 - blended)), p85)
        }

        let leftM = zoneMetrics(zoneVals[0])
        let centerM = zoneMetrics(zoneVals[1])
        let rightM = zoneMetrics(zoneVals[2])
        let topMeanT = topBandVals.isEmpty ? 0.0 : (topBandVals.reduce(0.0, +) / Double(topBandVals.count))
        let leftOpen = leftM.openness
        // Flat-wall anti-normalization guard:
        // DepthAnythingV2 per-frame min-max stretches a close flat wall (where no sky/far road exists)
        // to look falsely "open" (0.55..0.70). When the top sky band (rows 4%..20%) is ALSO close (topMeanT >= 0.48),
        // penalize centerOpen so face-first walls always trigger immediate Depth3D avoidance!
        var centerOpen = centerM.openness
        if topMeanT >= 0.48 && centerOpen < 0.72 {
            let wallCap = max(0.14, 0.86 - topMeanT)
            centerOpen = min(centerOpen, wallCap)
        }
        let rightOpen = rightM.openness
        let grid3x3 = (0..<9).map { i in
            max(0.0, min(1.0, 1.0 - (gridCloseness[i] / Double(max(1, gridCnt[i])))))
        }

        let rawBias = (rightOpen - leftOpen) * 2.1
        let steerBias = max(-1.0, min(1.0, rawBias))
        // Avoid false-positive collision triggers from the player's own 3rd-person car roof/bumper:
        // flag imminent front collision when center lane is genuinely blocked (<20%), very close (<26% + peak > 0.90),
        // OR flat wall occupies the entire upper + center frame (topMeanT >= 0.56 && centerOpen < 0.36).
        let collisionRisk = (centerOpen < 0.20)
            || (centerOpen < 0.26 && centerM.peakCloseness > 0.90)
            || (topMeanT >= 0.56 && centerOpen < 0.36)
        return (leftOpen, centerOpen, rightOpen, grid3x3, steerBias, collisionRisk, heatmapCG, depth214)
    }
}
