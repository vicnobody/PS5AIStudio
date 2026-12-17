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
    public let depthSteerBias: Double         // -1.0 (steer left) ... +1.0 (steer right) toward deepest open path
    public let frontCollisionRisk: Bool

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
        depthSteerBias: 0, frontCollisionRisk: false,
        detectedObjects: [], saliencyPOIs: [],
        horizonDetected: false, horizonAngleDeg: 0,
        cvMode: "unknown", cvModeConfidence: 0, cvModeReason: "",
        visionLatencyMs: 0, depthLatencyMs: 0, objectLatencyMs: 0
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
            parts.append(String(format: "depth3D=(L:%d%%,C:%d%%,R:%d%%,bias=%.2f%s)",
                                Int(depthLeftOpen * 100), Int(depthCenterOpen * 100), Int(depthRightOpen * 100),
                                depthSteerBias, frontCollisionRisk ? ",COLLISION!" : ""))
        }
        if promptDetected {
            parts.append("prompt=\"\(promptText.prefix(40))\"(btn=\(promptSuggestedButton))")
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
    public static let defaultDepthModelPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/models/DepthAnythingV2SmallF16.mlpackage"
    public static let compiledDepthModelPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/models/DepthAnythingV2SmallF16.mlmodelc"
    public static let defaultYoloModelPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/models/yolo11n.mlpackage"
    public static let compiledYoloModelPath = "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/models/yolo11n.mlmodelc"

    private let lock = NSLock()
    private var vnDepthModel: VNCoreMLModel?
    private var isDepthLoaded = false
    private var vnYoloModel: VNCoreMLModel?
    private var isYoloLoaded = false
    private var latestHeatmapCG: CGImage?
    private var lastOCRTime: TimeInterval = 0
    private var cachedPromptDetected = false
    private var cachedPromptText = ""
    private var cachedPromptButton = "none"
    private var cachedOCRTextCount = 0
    private var cachedAllOCRTexts: [String] = []
    private var cachedQTEType = "none"

    public init(loadDepthModelAsync: Bool = true) {
        if loadDepthModelAsync {
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.loadDepthModelIfPresent()
                self?.loadYoloModelIfPresent()
            }
        }
    }

    public func loadDepthModelSync() {
        loadDepthModelIfPresent()
        loadYoloModelIfPresent()
    }

    private func loadYoloModelIfPresent() {
        let fm = FileManager.default
        let compiledURL = URL(fileURLWithPath: Self.compiledYoloModelPath)
        let pkgURL = URL(fileURLWithPath: Self.defaultYoloModelPath)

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
            self.vnYoloModel = vnModel
            self.isYoloLoaded = true
        }
    }

    public var hasYoloModel: Bool {
        lock.withLock { isYoloLoaded }
    }

    private func loadDepthModelIfPresent() {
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

    /// Runs zero-copy ANE perception directly on a `CVPixelBuffer` (or `CGImage` for offline file tests).
    /// OCR has been disabled per user preference to eliminate ANE/CPU overhead and rely on 50-60 FPS visual/icon CV!
    public func analyze(pixelBuffer: CVPixelBuffer, runOCR: Bool = false, runDepth: Bool = true, runYOLO: Bool = true) -> ANEPerceptionResult {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        return runRequests(with: handler, runOCR: false, runDepth: runDepth, runYOLO: runYOLO)
    }

    public func analyze(cgImage: CGImage, runOCR: Bool = false, runDepth: Bool = true, runYOLO: Bool = true) -> ANEPerceptionResult {
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        return runRequests(with: handler, runOCR: false, runDepth: runDepth, runYOLO: runYOLO)
    }

    private func runRequests(with handler: VNImageRequestHandler, runOCR: Bool, runDepth: Bool, runYOLO: Bool) -> ANEPerceptionResult {
        let tVisionStart = Date().timeIntervalSinceReferenceDate
        let now = tVisionStart

        // In QTE Interrupt Mode (runDepth == false && runYOLO == false), run ONLY ultra-fast OCR every 0.08s!
        let isQTEFastMode = (!runDepth && !runYOLO)
        let ocrInterval = isQTEFastMode ? 0.08 : 0.22

        let humanReq = VNDetectHumanRectanglesRequest()
        humanReq.upperBodyOnly = false
        let horizonReq = VNDetectHorizonRequest()
        let saliencyReq = VNGenerateAttentionBasedSaliencyImageRequest()

        var requests: [VNRequest] = isQTEFastMode ? [] : [humanReq, horizonReq, saliencyReq]

        // 2. Fast Prompt & QTE OCR on ANE
        let shouldDoOCR = runOCR && (now - lock.withLock { lastOCRTime } >= ocrInterval)
        var textReq: VNRecognizeTextRequest?
        if shouldDoOCR {
            let tr = VNRecognizeTextRequest()
            tr.recognitionLevel = .fast
            tr.usesLanguageCorrection = false
            tr.minimumTextHeight = 0.018
            textReq = tr
            requests.append(tr)
        }

        if !requests.isEmpty {
            try? handler.perform(requests)
        }
        let visionMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tVisionStart) * 1000).rounded()))

        // Parse Horizon Roll Angle
        var horizonDet = false
        var horizonDeg = 0.0
        if let hObs = horizonReq.results?.first {
            horizonDet = true
            horizonDeg = Double(hObs.angle) * 180.0 / .pi
        }

        // Parse Attention-Based Saliency POIs (convert bottom-left Vision coords -> top-left normalized)
        var pois: [ScenePOI] = []
        if let salObs = saliencyReq.results?.first, let boxes = salObs.salientObjects {
            for (idx, b) in boxes.prefix(3).enumerated() {
                let bb = b.boundingBox
                pois.append(ScenePOI(
                    label: "POI\(idx + 1)",
                    x: Double(bb.minX),
                    y: Double(1.0 - bb.maxY),
                    w: Double(bb.width),
                    h: Double(bb.height)
                ))
            }
        }

        // Parse character box closest to lower-middle (where GTA third-person protagonist stands)
        let humans = humanReq.results ?? []
        var bestChar: VNHumanObservation?
        var bestDist = Double.greatestFiniteMagnitude
        for h in humans where h.confidence >= 0.35 {
            let cx = Double(h.boundingBox.midX)
            let cy = Double(h.boundingBox.midY)
            // Protagonist is typically near x=0.5, y=0.38 (Vision origin is bottom-left)
            let dist = hypot(cx - 0.50, (cy - 0.38) * 1.2)
            if dist < bestDist {
                bestDist = dist
                bestChar = h
            }
        }

        let charDetected = (bestChar != nil)
        let charX = bestChar.map { Double($0.boundingBox.midX) } ?? 0.42
        let charY = bestChar.map { Double($0.boundingBox.midY) } ?? 0.5
        // Convert Vision bottom-left boundingBox to top-left normalized coordinates for SwiftUI overlay
        let boxX = bestChar.map { Double($0.boundingBox.minX) } ?? 0
        let boxY = bestChar.map { Double(1.0 - $0.boundingBox.maxY) } ?? 0
        let boxW = bestChar.map { Double($0.boundingBox.width) } ?? 0
        let boxH = bestChar.map { Double($0.boundingBox.height) } ?? 0
        // GTA 6 third-person over-the-shoulder resting X is ~0.42 (NOT 0.50!).
        // Use a wide ±0.11 deadzone (0.31...0.53) so the camera NEVER drifts left in circles while walking straight!
        let errX = charX - 0.42
        let camRX: Int16 = (charDetected && abs(errX) > 0.11)
            ? Int16(max(-18000, min(18000, (errX * 36000.0).rounded())))
            : 0

        // Parse OCR prompt text & dedicated QTE / Minigame classification
        if let tr = textReq {
            let obs = tr.results ?? []
            let extracted = Self.extractActionPrompt(from: obs)
            let qte = Self.detectQTEType(from: obs)
            let rawLines = obs.compactMap { $0.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { $0.count >= 2 }
                .prefix(12)
            lock.withLock {
                lastOCRTime = now
                cachedPromptDetected = extracted.detected
                cachedPromptText = extracted.text
                cachedPromptButton = extracted.button
                cachedOCRTextCount = obs.count
                cachedAllOCRTexts = Array(rawLines)
                cachedQTEType = qte
            }
        }
        let (pDet, pText, pBtn, ocrCount, allOCR, detectedQTE) = lock.withLock {
            (cachedPromptDetected, cachedPromptText, cachedPromptButton, cachedOCRTextCount, cachedAllOCRTexts, cachedQTEType)
        }

        // 3. 3D Road Depth on ANE (DepthAnythingV2SmallF16 CoreML)
        var depthAvail = false
        var dLeft = 1.0, dCenter = 1.0, dRight = 1.0, dBias = 0.0
        var dGrid = [Double](repeating: 1.0, count: 9)
        var collisionRisk = false
        var depthMs = 0

        if runDepth, let vnModel = lock.withLock({ vnDepthModel }) {
            let tDepth = Date().timeIntervalSinceReferenceDate
            let depthReq = VNCoreMLRequest(model: vnModel)
            depthReq.imageCropAndScaleOption = .scaleFill
            try? handler.perform([depthReq])
            depthMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tDepth) * 1000).rounded()))

            if let pixelObs = depthReq.results?.first as? VNPixelBufferObservation {
                let stats = Self.analyzeDepthPixelBuffer(pixelObs.pixelBuffer)
                depthAvail = true
                dLeft = stats.leftOpen
                dCenter = stats.centerOpen
                dRight = stats.rightOpen
                dGrid = stats.grid3x3
                dBias = stats.steerBias
                collisionRisk = stats.collisionRisk
                if let hm = stats.heatmap { lock.withLock { latestHeatmapCG = hm } }
            } else if let featObs = depthReq.results?.first as? VNCoreMLFeatureValueObservation,
                      let pb = featObs.featureValue.imageBufferValue {
                let stats = Self.analyzeDepthPixelBuffer(pb)
                depthAvail = true
                dLeft = stats.leftOpen
                dCenter = stats.centerOpen
                dRight = stats.rightOpen
                dGrid = stats.grid3x3
                dBias = stats.steerBias
                collisionRisk = stats.collisionRisk
                if let hm = stats.heatmap { lock.withLock { latestHeatmapCG = hm } }
            }
        }

        // 4. YOLO11n CoreML Object Detection on ANE (<6ms: people, cars, trucks, bikes, boats, aircraft)
        var detectedObjects: [DetectedSceneObject] = []
        var objMs = 0
        if runYOLO, let yoloModel = lock.withLock({ vnYoloModel }) {
            let tObj = Date().timeIntervalSinceReferenceDate
            let yoloReq = VNCoreMLRequest(model: yoloModel)
            yoloReq.imageCropAndScaleOption = .scaleFill
            try? handler.perform([yoloReq])
            objMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tObj) * 1000).rounded()))

            if let obsList = yoloReq.results as? [VNRecognizedObjectObservation] {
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
                    let cellDepth = dGrid[gy * 3 + gx]
                    let area = tw * th
                    let distTag: String
                    if area >= 0.08 || (depthAvail && cellDepth < 0.36 && area >= 0.020) {
                        distTag = "NEAR"
                    } else if area >= 0.016 || (depthAvail && cellDepth < 0.58) {
                        distTag = "MID"
                    } else {
                        distTag = "FAR"
                    }
                    detectedObjects.append(DetectedSceneObject(
                        label: topLabel.identifier,
                        confidence: Double(obs.confidence),
                        x: tx, y: ty, w: tw, h: th,
                        zone: zone,
                        distanceTag: distTag,
                        depthOpenPct: Int((cellDepth * 100).rounded())
                    ))
                }
                detectedObjects.sort { ($0.w * $0.h) > ($1.w * $1.h) }
                if detectedObjects.count > 10 {
                    detectedObjects = Array(detectedObjects.prefix(10))
                }
            }
        }

        // 5. Instant CV Action-Mode Classifier (driving / flying / on_foot / cracking_minigame / menu_or_cutscene)
        let (cvMode, cvModeConf, cvModeReason) = Self.classifyActionMode(
            objects: detectedObjects,
            characterDetected: charDetected,
            characterBoxH: boxH,
            horizonDetected: horizonDet,
            horizonAngleDeg: horizonDeg,
            promptText: pText,
            ocrTextCount: ocrCount
        )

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
            humanCount: humans.count,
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
            depthSteerBias: dBias,
            frontCollisionRisk: collisionRisk,
            detectedObjects: detectedObjects,
            saliencyPOIs: pois,
            horizonDetected: horizonDet,
            horizonAngleDeg: horizonDeg,
            cvMode: cvMode,
            cvModeConfidence: cvModeConf,
            cvModeReason: cvModeReason,
            visionLatencyMs: visionMs,
            depthLatencyMs: depthMs,
            objectLatencyMs: objMs
        )
    }

    /// Ultra-fast (<0.1ms) CV Action-Mode Classifier using decomposed YOLO objects, protagonist box, horizon roll, and OCR.
    private static func classifyActionMode(
        objects: [DetectedSceneObject],
        characterDetected: Bool,
        characterBoxH: Double,
        horizonDetected: Bool,
        horizonAngleDeg: Double,
        promptText: String,
        ocrTextCount: Int
    ) -> (mode: String, confidence: Double, reason: String) {
        let lowerPrompt = promptText.lowercased()
        if lowerPrompt.contains("rotate") || lowerPrompt.contains("lockpick") || lowerPrompt.contains("slim jim") || lowerPrompt.contains("safe") {
            return ("cracking_minigame", 0.90, "prompt_lockpick")
        }

        // Check for aircraft/helicopter or strong banking horizon roll
        if objects.contains(where: { $0.label.lowercased() == "airplane" && $0.w >= 0.16 }) {
            return ("flying", 0.88, "aircraft_detected")
        }
        if horizonDetected && abs(horizonAngleDeg) >= 7.5 && !characterDetected {
            return ("flying", 0.74, String(format: "horizon_bank_%.1fdeg", horizonAngleDeg))
        }

        // Check for player vehicle occupying lower-center driving position
        let hasCenterPlayerVehicle = objects.contains { obj in
            let lbl = obj.label.lowercased()
            let isDriveVehicle = (lbl == "car" || lbl == "truck" || lbl == "bus" || lbl == "motorcycle")
            let midX = obj.x + obj.w * 0.5
            let botY = obj.y + obj.h
            return isDriveVehicle && obj.w >= 0.22 && midX >= 0.28 && midX <= 0.72 && botY >= 0.56
        }
        if hasCenterPlayerVehicle {
            return ("driving", 0.91, "center_vehicle_box")
        }

        if objects.contains(where: { $0.label.lowercased() == "boat" && $0.w >= 0.20 }) {
            return ("driving", 0.84, "boat_detected")
        }

        // Standing/walking third-person protagonist
        if characterDetected && characterBoxH >= 0.20 {
            return ("on_foot", 0.86, "protagonist_standing")
        }

        // Menu / settings / map screen (dense text, no protagonist or player vehicle)
        if ocrTextCount >= 6 && !characterDetected && !hasCenterPlayerVehicle {
            return ("menu_or_cutscene", 0.80, "dense_ui_text(\(ocrTextCount))")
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
            ("cover", "r1"), ("study", "r1"), ("r1", "r1"), ("l1", "l1")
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

    /// Reads the `DepthAnythingV2SmallF16` output depth `CVPixelBuffer` (OneComponent16Half or 32Float)
    /// in the forward road band (rows 45%..85%) and computes Left / Center / Right 3D openness!
    /// Note: Depth Anything V2 outputs inverse depth (higher value = CLOSER obstacle, lower value = FARTHER open road).
    private static func analyzeDepthPixelBuffer(_ pb: CVPixelBuffer) -> (leftOpen: Double, centerOpen: Double, rightOpen: Double, grid3x3: [Double], steerBias: Double, collisionRisk: Bool, heatmap: CGImage?) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard w >= 16, h >= 16, let base = CVPixelBufferGetBaseAddress(pb) else {
            return (1, 1, 1, [1, 1, 1, 1, 1, 1, 1, 1, 1], 0, false, nil)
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

        // Render a crisp 96x54 colorized Inferno heatmap (<0.3ms) + compute 3-zone road depth
        let hmW = 96, hmH = 54
        var minD = Double.greatestFiniteMagnitude
        var maxD = -Double.greatestFiniteMagnitude
        var rawGrid = [Double](repeating: 0, count: hmW * hmH)
        for gy in 0..<hmH {
            let py = min(h - 1, (gy * h) / hmH)
            for gx in 0..<hmW {
                let px = min(w - 1, (gx * w) / hmW)
                let d = readDepth(x: px, y: py)
                if d.isFinite {
                    rawGrid[gy * hmW + gx] = d
                    if d < minD { minD = d }
                    if d > maxD { maxD = d }
                }
            }
        }
        let span = max(0.0001, maxD - minD)

        var rgba = [UInt8](repeating: 255, count: hmW * hmH * 4)
        var zoneCloseness = [0.0, 0.0, 0.0]
        var zoneCnt = [0, 0, 0]
        var gridCloseness = [Double](repeating: 0, count: 9)
        var gridCnt = [Int](repeating: 0, count: 9)

        for gy in 0..<hmH {
            let inRoadBand = (gy >= 24 && gy <= 46) // 44%..85% height
            let rowCell = min(2, (gy * 3) / hmH)
            for gx in 0..<hmW {
                let t = max(0.0, min(1.0, (rawGrid[gy * hmW + gx] - minD) / span)) // 1.0=CLOSE(red/yellow), 0.0=FAR(deep blue)
                let colCell = min(2, (gx * 3) / hmW)
                let gIdx = rowCell * 3 + colCell
                gridCloseness[gIdx] += t
                gridCnt[gIdx] += 1
                if inRoadBand && gx >= 8 && gx <= 87 {
                    let z = gx < 35 ? 0 : (gx < 61 ? 1 : 2)
                    zoneCloseness[z] += t
                    zoneCnt[z] += 1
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
                let idx = (gy * hmW + gx) * 4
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

        let leftOpen = max(0, min(1, 1.0 - (zoneCloseness[0] / Double(max(1, zoneCnt[0])))))
        let centerOpen = max(0, min(1, 1.0 - (zoneCloseness[1] / Double(max(1, zoneCnt[1])))))
        let rightOpen = max(0, min(1, 1.0 - (zoneCloseness[2] / Double(max(1, zoneCnt[2])))))
        let grid3x3 = (0..<9).map { i in
            max(0.0, min(1.0, 1.0 - (gridCloseness[i] / Double(max(1, gridCnt[i])))))
        }

        let rawBias = (rightOpen - leftOpen) * 1.8
        let steerBias = max(-1.0, min(1.0, rawBias))
        let collisionRisk = (centerOpen < 0.28)
        return (leftOpen, centerOpen, rightOpen, grid3x3, steerBias, collisionRisk, heatmapCG)
    }
}
