import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

/// Defines a normalized multi-tile crop layout (5 tiles: 1 global + 4 overlapping quadrants)
/// for batched MobileCLIP-S0 / FastViT encoding on M1 Max.
public struct VisionTileSpec: Sendable, Codable, Equatable {
    public let name: String
    public let rect: CGRect // Normalized (0..1) in top-left origin coordinates

    public static let defaultFiveTiles: [VisionTileSpec] = [
        VisionTileSpec(name: "global", rect: CGRect(x: 0.0, y: 0.0, width: 1.0, height: 1.0)),
        VisionTileSpec(name: "top_left", rect: CGRect(x: 0.0, y: 0.0, width: 0.56, height: 0.56)),
        VisionTileSpec(name: "top_right", rect: CGRect(x: 0.44, y: 0.0, width: 0.56, height: 0.56)),
        VisionTileSpec(name: "bottom_left", rect: CGRect(x: 0.0, y: 0.44, width: 0.56, height: 0.56)),
        VisionTileSpec(name: "bottom_right", rect: CGRect(x: 0.44, y: 0.44, width: 0.56, height: 0.56))
    ]
}

public struct CLIPPromptScore: Sendable, Codable, Equatable {
    public let key: String
    public let labelZh: String
    public let score: Double      // 0..1 softmax probability (or max tile score)
    public let bestTile: String

    public func toDictionary() -> [String: Any] {
        [
            "key": key,
            "labelZh": labelZh,
            "score": round(score * 1000) / 1000,
            "bestTile": bestTile
        ]
    }
}

public struct ObjectSemanticTag: Sendable, Codable, Equatable {
    public var yoloLabel: String
    public var vitLabel: String
    public var vitConf: Double
    public var clipTopLabelZh: String

    public init(yoloLabel: String, vitLabel: String, vitConf: Double = 0.0, clipTopLabelZh: String) {
        self.yoloLabel = yoloLabel
        self.vitLabel = vitLabel
        self.vitConf = vitConf
        self.clipTopLabelZh = clipTopLabelZh
    }

    public func toDictionary() -> [String: Any] {
        [
            "yoloLabel": yoloLabel,
            "vitLabel": vitLabel,
            "vitConf": round(vitConf * 1000) / 1000,
            "clipLabelZh": clipTopLabelZh
        ]
    }
}

public struct IntentTargetLock: Sendable, Codable, Equatable {
    public var active: Bool
    public var targetLabel: String
    public var source: String
    public var x1: Double
    public var y1: Double
    public var x2: Double
    public var y2: Double
    public var anchorX: Double
    public var anchorY: Double
    public var lateralM: Double
    public var distM: Double
    public var clipScore: Double
    public var intentQueryZh: String

    public var steerToTarget: Double {
        max(-1.0, min(1.0, (anchorX - 0.5) * 2.0))
    }

    public static let none = IntentTargetLock(
        active: false, targetLabel: "", source: "",
        x1: 0, y1: 0, x2: 0, y2: 0, anchorX: 0.5, anchorY: 0.5,
        lateralM: 0, distM: 0, clipScore: 0, intentQueryZh: ""
    )

    public func toDictionary() -> [String: Any] {
        [
            "active": active,
            "targetLabel": targetLabel,
            "source": source,
            "x1": round(x1 * 1000) / 1000,
            "y1": round(y1 * 1000) / 1000,
            "x2": round(x2 * 1000) / 1000,
            "y2": round(y2 * 1000) / 1000,
            "anchorX": round(anchorX * 1000) / 1000,
            "anchorY": round(anchorY * 1000) / 1000,
            "lateralM": round(lateralM * 100) / 100,
            "distM": round(distM * 100) / 100,
            "clipScore": round(clipScore * 1000) / 1000,
            "intentQueryZh": intentQueryZh
        ]
    }
}

public struct MultiTileVisionSnapshot: Sendable, Codable, Equatable {
    public var modelLoaded: Bool
    public var modelName: String
    public var tileCount: Int
    public var hottestTile: String
    public var tileChangeEnergy: [Double]
    public var promptInputs: [String]
    public var topPrompts: [CLIPPromptScore]
    public var menuDetected: Bool
    public var latencyMs: Int
    public var reasonZh: String
    public var vitModelLoaded: Bool
    public var vitLatencyMs: Int
    public var vitGlobalLabel: String
    public var vitGlobalConf: Double
    public var vitTileLabels: [String]
    public var objectTags: [ObjectSemanticTag]
    public var globalVisualSim: Double
    public var isSemanticStuck: Bool

    public var topClipConcepts: [String] {
        topPrompts.prefix(4).map { String(format: "%@ %d%%", $0.labelZh, Int(($0.score * 100).rounded())) }
    }
    public var tileTopLabels: [String] {
        topPrompts.prefix(5).map { $0.labelZh }
    }
    public var tileTopScores: [Double] {
        topPrompts.prefix(5).map { $0.score }
    }
    public var globalTopConcept: String {
        topPrompts.first?.key ?? ""
    }

    public init(
        modelLoaded: Bool = false,
        modelName: String = "builtin_luma_tiles",
        tileCount: Int = 5,
        hottestTile: String = "global",
        tileChangeEnergy: [Double] = [0, 0, 0, 0, 0],
        promptInputs: [String] = [],
        topPrompts: [CLIPPromptScore] = [],
        menuDetected: Bool = false,
        latencyMs: Int = 0,
        reasonZh: String = "待命",
        vitModelLoaded: Bool = false,
        vitLatencyMs: Int = 0,
        vitGlobalLabel: String = "",
        vitGlobalConf: Double = 0.0,
        vitTileLabels: [String] = [],
        objectTags: [ObjectSemanticTag] = [],
        globalVisualSim: Double = 0.0,
        isSemanticStuck: Bool = false
    ) {
        self.modelLoaded = modelLoaded
        self.modelName = modelName
        self.tileCount = tileCount
        self.hottestTile = hottestTile
        self.tileChangeEnergy = tileChangeEnergy
        self.promptInputs = promptInputs
        self.topPrompts = topPrompts
        self.menuDetected = menuDetected
        self.latencyMs = latencyMs
        self.reasonZh = reasonZh
        self.vitModelLoaded = vitModelLoaded
        self.vitLatencyMs = vitLatencyMs
        self.vitGlobalLabel = vitGlobalLabel
        self.vitGlobalConf = vitGlobalConf
        self.vitTileLabels = vitTileLabels
        self.objectTags = objectTags
        self.globalVisualSim = globalVisualSim
        self.isSemanticStuck = isSemanticStuck
    }

    public static let empty = MultiTileVisionSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "modelLoaded": modelLoaded,
            "modelName": modelName,
            "tileCount": tileCount,
            "hottestTile": hottestTile,
            "tileChangeEnergy": tileChangeEnergy.map { round($0 * 1000) / 1000 },
            "promptInputs": promptInputs,
            "topPrompts": topPrompts.map { $0.toDictionary() },
            "topClipConcepts": topClipConcepts,
            "tileTopLabels": tileTopLabels,
            "menuDetected": menuDetected,
            "latencyMs": latencyMs,
            "reasonZh": reasonZh,
            "vitModelLoaded": vitModelLoaded,
            "vitLatencyMs": vitLatencyMs,
            "vitGlobalLabel": vitGlobalLabel,
            "vitGlobalConf": round(vitGlobalConf * 1000) / 1000,
            "vitTileLabels": vitTileLabels,
            "objectTags": objectTags.map { $0.toDictionary() },
            "globalVisualSim": round(globalVisualSim * 1000) / 1000,
            "isSemanticStuck": isSemanticStuck
        ]
    }
}

private struct PrecomputedPromptFile: Decodable {
    struct Entry: Decodable {
        let key: String
        let labelZh: String
        let embedding: [Float]
    }
    let model: String
    let dim: Int
    let entries: [Entry]
}

/// Multi-tile batched vision encoder supporting `mobileclip_s0_image` (with precomputed
/// fixed GTA 6 keyword embeddings from `models/mobileclip_s0_gta6_prompts.json`) on ANE.
///
/// Why fixed keywords + 5-tile batch on M1 Max:
/// - Text embeddings are precomputed once (zero runtime text encoder cost).
/// - 5 overlapping `256×256` tiles run together in one ANE batch (~8.9ms total end-to-end).
/// - Gracefully falls back to 5-tile luma change energy if the model file is missing.
public final class MultiTileVisionEncoder: @unchecked Sendable {
    private let lock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var mlModel: MLModel?
    private var vitModel: MLModel?
    private var loadedModelName: String = "builtin_luma_tiles"
    private var prompts: [(key: String, labelZh: String, emb: [Float])] = []
    private var prevTileMeans: [Double] = Array(repeating: -1.0, count: VisionTileSpec.defaultFiveTiles.count)
    private var lastAttemptedLoad: Bool = false

    public let tiles: [VisionTileSpec]

    public init(tiles: [VisionTileSpec] = VisionTileSpec.defaultFiveTiles) {
        self.tiles = tiles
    }

    public func unload() {
        lock.withLock {
            mlModel = nil
            vitModel = nil
            loadedModelName = "builtin_luma_tiles"
            prevTileMeans = Array(repeating: -1.0, count: tiles.count)
            lastAttemptedLoad = false
        }
    }

    /// Lazily discover and load `mobileclip_s0_image` (preferred) or `FastViT` from `models/`,
    /// plus `models/mobileclip_s0_gta6_prompts.json` fixed keyword embeddings.
    public func loadEncoderIfPresent(modelsDirectory: String = ANEPerceptor.modelsDirectory, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) {
        let alreadyChecked = lock.withLock { lastAttemptedLoad }
        if alreadyChecked { return }
        lock.withLock { lastAttemptedLoad = true }

        let fm = FileManager.default
        // 1. Load precomputed fixed GTA 6 text embeddings (18 prompts, 512-dim normalized)
        let promptURL = URL(fileURLWithPath: modelsDirectory).appendingPathComponent("mobileclip_s0_gta6_prompts.json")
        if let data = try? Data(contentsOf: promptURL),
           let decoded = try? JSONDecoder().decode(PrecomputedPromptFile.self, from: data) {
            let loadedPrompts = decoded.entries.map { entry -> (String, String, [Float]) in
                let norm = sqrt(entry.embedding.reduce(Float(0)) { $0 + $1 * $1 })
                let unit = norm > 1e-6 ? entry.embedding.map { $0 / norm } : entry.embedding
                return (entry.key, entry.labelZh, unit)
            }
            lock.withLock { self.prompts = loadedPrompts }
        }

        // 2. Discover Core ML image encoder (prefer compiled mobileclip_s0_image.mlmodelc)
        guard let entries = try? fm.contentsOfDirectory(atPath: modelsDirectory) else { return }
        let preferredOrder = [
            "mobileclip_s0_image.mlmodelc",
            "mobileclip_s0_image.mlpackage",
            "FastViTT8F16.mlmodelc",
            "FastViTT8F16.mlpackage"
        ]
        let candidate = preferredOrder.first(where: { entries.contains($0) }) ?? entries.first { name in
            let lower = name.lowercased()
            let isEncoder = (lower.contains("mobileclip") && lower.contains("image")) || lower.contains("fastvit")
            return isEncoder && (lower.hasSuffix(".mlmodelc") || lower.hasSuffix(".mlpackage"))
        }
        guard let candidate else { return }

        let fullURL = URL(fileURLWithPath: modelsDirectory).appendingPathComponent(candidate)
        let loadURL: URL
        if candidate.lowercased().hasSuffix(".mlpackage") {
            let compiledURL = fullURL.deletingPathExtension().appendingPathExtension("mlmodelc")
            if fm.fileExists(atPath: compiledURL.path) {
                loadURL = compiledURL
            } else if let tmp = try? MLModel.compileModel(at: fullURL) {
                try? fm.removeItem(at: compiledURL)
                try? fm.copyItem(at: tmp, to: compiledURL)
                loadURL = compiledURL
            } else {
                return
            }
        } else {
            loadURL = fullURL
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        if let model = try? MLModel(contentsOf: loadURL, configuration: cfg) {
            lock.withLock {
                self.mlModel = model
                self.loadedModelName = candidate
            }
        }

        // 3. Also load FastViT-T8 alongside MobileCLIP-S0 (shares the exact same 256x256 tile batch on ANE)
        if let vitCandidate = ["FastViTT8F16.mlmodelc", "FastViTT8F16.mlpackage"].first(where: { entries.contains($0) }),
           vitCandidate != candidate {
            let vURL = URL(fileURLWithPath: modelsDirectory).appendingPathComponent(vitCandidate)
            var vLoadURL = vURL
            if vitCandidate.lowercased().hasSuffix(".mlpackage") {
                let cURL = vURL.deletingPathExtension().appendingPathExtension("mlmodelc")
                if fm.fileExists(atPath: cURL.path) {
                    vLoadURL = cURL
                } else if let tmp = try? MLModel.compileModel(at: vURL) {
                    try? fm.removeItem(at: cURL)
                    try? fm.copyItem(at: tmp, to: cURL)
                    vLoadURL = cURL
                }
            }
            if let vModel = try? MLModel(contentsOf: vLoadURL, configuration: cfg) {
                lock.withLock { self.vitModel = vModel }
            }
        }
    }

    public func encodeBatch(
        pixelBuffer: CVPixelBuffer,
        candidateObjects: [DetectedSceneObject] = []
    ) -> MultiTileVisionSnapshot {
        let t0 = Date().timeIntervalSinceReferenceDate
        let (modelRef, vitRef, modelName, promptTable) = lock.withLock { (mlModel, vitModel, loadedModelName, prompts) }
        let promptLabels = promptTable.map(\.labelZh)

        if let modelRef,
           let inputEntry = modelRef.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
           let constraint = inputEntry.value.imageConstraint,
           let features = buildBatchFeatures(pixelBuffer: pixelBuffer, inputName: inputEntry.key, constraint: constraint) {
            let batchProvider = MLArrayBatchProvider(array: features)

            // Run FastViT-T8 on the SAME 256x256 tile batch (zero extra crop cost!)
            var vitLoaded = false
            var vitMs = 0
            var vitTileLabels: [String] = []
            var vitGlobalLbl = ""
            var vitGlobalCf = 0.0
            if let vitRef {
                let tVit = Date().timeIntervalSinceReferenceDate
                if let vitOut = try? vitRef.predictions(fromBatch: batchProvider), vitOut.count > 0 {
                    vitLoaded = true
                    vitMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - tVit) * 1000.0).rounded()))
                    for i in 0..<vitOut.count {
                        let fp = vitOut.features(at: i)
                        let rawLbl = fp.featureValue(for: "classLabel")?.stringValue ?? ""
                        let cleanLbl = rawLbl.split(separator: ",").first.map { String($0).trimmingCharacters(in: .whitespaces) } ?? rawLbl
                        let probs = fp.featureValue(for: "classLabel_probs")?.dictionaryValue as? [String: NSNumber]
                        let cf = probs?[rawLbl]?.doubleValue ?? 0.0
                        vitTileLabels.append(cleanLbl)
                        if i == 0 {
                            vitGlobalLbl = cleanLbl
                            vitGlobalCf = cf
                        }
                    }
                }
            }

            if let batchOut = try? modelRef.predictions(fromBatch: batchProvider) {
                let energies = computeTileChangeEnergy(pixelBuffer: pixelBuffer)
                let hot = hottestTileName(from: energies)
                let scoredPrompts = scorePrompts(batchOut: batchOut, promptTable: promptTable)
                let menuHit = scoredPrompts.prefix(2).contains {
                    ($0.key == "pause_or_map_menu" || $0.key == "in_shop_menu") && $0.score >= 0.32
                }
                let topClipLabel = scoredPrompts.first?.labelZh ?? ""
                var objTags: [ObjectSemanticTag] = []
                for obj in candidateObjects.prefix(3) {
                    let cx = obj.x + obj.w * 0.5
                    let cy = obj.y + obj.h * 0.5
                    let qIdx = (cy < 0.5 ? (cx < 0.5 ? 1 : 2) : (cx < 0.5 ? 3 : 4))
                    let vLbl = (qIdx < vitTileLabels.count && !vitTileLabels[qIdx].isEmpty) ? vitTileLabels[qIdx] : vitGlobalLbl
                    objTags.append(ObjectSemanticTag(yoloLabel: obj.label, vitLabel: vLbl, vitConf: vitGlobalCf, clipTopLabelZh: topClipLabel))
                }
                let maxEng = energies.max() ?? 0.0
                let isStuck = maxEng < 0.008 && energies.count >= 5
                let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))
                let summary: String
                if let top = scoredPrompts.first {
                    let second = scoredPrompts.count > 1 ? " • \(scoredPrompts[1].labelZh) \(Int((scoredPrompts[1].score * 100).rounded()))%" : ""
                    let vitPart = vitLoaded && !vitGlobalLbl.isEmpty ? " + ViT:\(vitGlobalLbl)" : ""
                    summary = "\(top.labelZh) \(Int((top.score * 100).rounded()))%\(second)\(vitPart) [\(top.bestTile)]"
                } else {
                    summary = "CoreML 批次編碼 \(tiles.count) 張 (\(hot))"
                }
                return MultiTileVisionSnapshot(
                    modelLoaded: true,
                    modelName: modelName,
                    tileCount: tiles.count,
                    hottestTile: hot,
                    tileChangeEnergy: energies,
                    promptInputs: promptLabels,
                    topPrompts: Array(scoredPrompts.prefix(6)),
                    menuDetected: menuHit,
                    latencyMs: ms,
                    reasonZh: summary,
                    vitModelLoaded: vitLoaded,
                    vitLatencyMs: vitMs,
                    vitGlobalLabel: vitGlobalLbl,
                    vitGlobalConf: vitGlobalCf,
                    vitTileLabels: vitTileLabels,
                    objectTags: objTags,
                    globalVisualSim: max(0.0, min(1.0, 1.0 - maxEng)),
                    isSemanticStuck: isStuck
                )
            }
        }

        let energies = computeTileChangeEnergy(pixelBuffer: pixelBuffer)
        let hot = hottestTileName(from: energies)
        let ms = max(0, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))
        return MultiTileVisionSnapshot(
            modelLoaded: false,
            modelName: "builtin_luma_tiles",
            tileCount: tiles.count,
            hottestTile: hot,
            tileChangeEnergy: energies,
            promptInputs: promptLabels,
            topPrompts: [],
            menuDetected: false,
            latencyMs: ms,
            reasonZh: "5 區塊能量掃描（變化最高: \(hot)）"
        )
    }

    private func scorePrompts(batchOut: MLBatchProvider, promptTable: [(key: String, labelZh: String, emb: [Float])]) -> [CLIPPromptScore] {
        guard !promptTable.isEmpty, batchOut.count > 0 else { return [] }
        let nPrompts = promptTable.count
        var bestLogit = [Float](repeating: -999.0, count: nPrompts)
        var bestTile = [String](repeating: "global", count: nPrompts)
        var globalLogits = [Float](repeating: 0.0, count: nPrompts)
        var gotAny = false

        for tileIdx in 0..<min(batchOut.count, tiles.count) {
            let feat = batchOut.features(at: tileIdx)
            guard let arr = feat.featureValue(for: "final_emb_1")?.multiArrayValue else { continue }
            let count = arr.count
            guard count > 0 else { continue }
            var emb = [Float](repeating: 0, count: count)
            for i in 0..<count {
                emb[i] = arr[i].floatValue
            }
            let norm = sqrt(emb.reduce(Float(0)) { $0 + $1 * $1 })
            guard norm > 1e-6 else { continue }
            let inv = 1.0 / norm
            for i in 0..<count { emb[i] *= inv }
            gotAny = true

            let tileName = tiles[tileIdx].name
            for p in 0..<nPrompts {
                let target = promptTable[p].emb
                let dim = min(count, target.count)
                var dot: Float = 0
                for i in 0..<dim { dot += emb[i] * target[i] }
                if tileIdx == 0 {
                    globalLogits[p] = dot
                }
                // Favor global slightly so quadrant noise doesn't hijack overall state,
                // while still letting strong quadrant hits surface.
                let weighted = (tileIdx == 0) ? dot : (dot * 0.96)
                if weighted > bestLogit[p] {
                    bestLogit[p] = weighted
                    bestTile[p] = tileName
                }
            }
        }
        guard gotAny else { return [] }

        // CLIP logit scale (~22 for readable calibrated softmax across 18 GTA 6 classes)
        let logitScale: Float = 22.0
        var maxLogit: Float = -999.0
        var fused = [Float](repeating: 0, count: nPrompts)
        for p in 0..<nPrompts {
            let v = (bestLogit[p] * 0.6 + globalLogits[p] * 0.4) * logitScale
            fused[p] = v
            if v > maxLogit { maxLogit = v }
        }
        var exps = [Float](repeating: 0, count: nPrompts)
        var sumExp: Float = 0
        for p in 0..<nPrompts {
            let e = exp(fused[p] - maxLogit)
            exps[p] = e
            sumExp += e
        }
        guard sumExp > 0 else { return [] }

        let scores: [CLIPPromptScore] = (0..<nPrompts).map { p in
            CLIPPromptScore(
                key: promptTable[p].key,
                labelZh: promptTable[p].labelZh,
                score: Double(exps[p] / sumExp),
                bestTile: bestTile[p]
            )
        }
        return scores.sorted { $0.score > $1.score }
    }

    private func buildBatchFeatures(pixelBuffer: CVPixelBuffer, inputName: String, constraint: MLImageConstraint) -> [MLFeatureProvider]? {
        var providers: [MLFeatureProvider] = []
        providers.reserveCapacity(tiles.count)
        let baseW = CVPixelBufferGetWidth(pixelBuffer)
        let baseH = CVPixelBufferGetHeight(pixelBuffer)
        guard baseW > 16, baseH > 16 else { return nil }

        let targetW = max(32, constraint.pixelsWide)
        let targetH = max(32, constraint.pixelsHigh)
        let srcCI = CIImage(cvPixelBuffer: pixelBuffer)

        for tile in tiles {
            let cropRect = CGRect(
                x: tile.rect.minX * CGFloat(baseW),
                y: (1.0 - tile.rect.maxY) * CGFloat(baseH),
                width: tile.rect.width * CGFloat(baseW),
                height: tile.rect.height * CGFloat(baseH)
            )
            let cropped = srcCI.cropped(to: cropRect)
            let sx = CGFloat(targetW) / max(1, cropRect.width)
            let sy = CGFloat(targetH) / max(1, cropRect.height)
            let transformed = cropped
                .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))
                .transformed(by: CGAffineTransform(scaleX: sx, y: sy))

            var outPB: CVPixelBuffer?
            let attrs: [CFString: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey: true
            ]
            guard CVPixelBufferCreate(
                kCFAllocatorDefault,
                targetW,
                targetH,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary,
                &outPB
            ) == kCVReturnSuccess, let tilePB = outPB else {
                continue
            }
            ciContext.render(transformed, to: tilePB)
            let fv = MLFeatureValue(pixelBuffer: tilePB)
            if let fp = try? MLDictionaryFeatureProvider(dictionary: [inputName: fv]) {
                providers.append(fp)
            }
        }
        return providers.count == tiles.count ? providers : nil
    }

    private func computeTileChangeEnergy(pixelBuffer: CVPixelBuffer) -> [Double] {
        guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else {
            return Array(repeating: 0.0, count: tiles.count)
        }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        guard w > 8, h > 8 else { return Array(repeating: 0.0, count: tiles.count) }

        let isPlanar = CVPixelBufferIsPlanar(pixelBuffer)
        let ptr = isPlanar ? CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) : CVPixelBufferGetBaseAddress(pixelBuffer)
        let bpr = isPlanar ? CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0) : CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = ptr?.assumingMemoryBound(to: UInt8.self) else {
            return Array(repeating: 0.0, count: tiles.count)
        }
        let bpp = isPlanar ? 1 : 4

        var means = [Double](repeating: 0.0, count: tiles.count)
        for (i, tile) in tiles.enumerated() {
            let x0 = max(0, min(w - 1, Int(tile.rect.minX * CGFloat(w))))
            let x1 = max(x0 + 1, min(w, Int(tile.rect.maxX * CGFloat(w))))
            let y0 = max(0, min(h - 1, Int(tile.rect.minY * CGFloat(h))))
            let y1 = max(y0 + 1, min(h, Int(tile.rect.maxY * CGFloat(h))))
            let sx = max(1, (x1 - x0) / 10)
            let sy = max(1, (y1 - y0) / 10)
            var sum: Double = 0
            var cnt: Double = 0
            var y = y0
            while y < y1 {
                let row = base + y * bpr
                var x = x0
                while x < x1 {
                    let px = row + x * bpp
                    let luma = isPlanar
                        ? Double(px[0])
                        : (0.114 * Double(px[0]) + 0.587 * Double(px[1]) + 0.299 * Double(px[2]))
                    sum += luma
                    cnt += 1
                    x += sx
                }
                y += sy
            }
            means[i] = cnt > 0 ? (sum / cnt) / 255.0 : 0.0
        }

        return lock.withLock {
            var energies = [Double](repeating: 0.0, count: tiles.count)
            for i in 0..<tiles.count {
                if prevTileMeans[i] >= 0 {
                    energies[i] = min(1.0, abs(means[i] - prevTileMeans[i]) * 2.5)
                }
                prevTileMeans[i] = means[i]
            }
            return energies
        }
    }

    private func hottestTileName(from energies: [Double]) -> String {
        guard let bestIdx = energies.enumerated().max(by: { $0.element < $1.element })?.offset,
              bestIdx < tiles.count else { return "global" }
        return tiles[bestIdx].name
    }

    public static func resolveIntentTarget(
        goalMode: String,
        atomicIntent: String,
        shortTermGoal: String,
        multiTile: MultiTileVisionSnapshot,
        yoloObjects: [DetectedSceneObject],
        fsdObstacles: [FSDDetectedObstacle]
    ) -> IntentTargetLock {
        let wantKeys: [String]
        let queryZh: String
        switch goalMode {
        case "sell_car":
            wantKeys = ["garage_bay_open", "sellable_car", "car_rear_drive", "garage_door_closed"]
            queryZh = "賣車/車庫目標"
        case "evade_police":
            wantKeys = ["police_car", "open_road_lane"]
            queryZh = "警車規避"
        default:
            wantKeys = []
            queryZh = shortTermGoal.isEmpty ? atomicIntent : shortTermGoal
        }
        guard !wantKeys.isEmpty,
              let best = multiTile.topPrompts.first(where: { wantKeys.contains($0.key) && $0.score >= 0.14 }) else {
            return .none
        }
        if let obs = fsdObstacles.first(where: { $0.inCorridor && $0.distM > 1.0 && $0.distM < 35.0 }) {
            return IntentTargetLock(
                active: true,
                targetLabel: best.labelZh,
                source: "CLIP+FSD",
                x1: obs.x1, y1: obs.y1, x2: obs.x2, y2: obs.y2,
                anchorX: obs.cx, anchorY: obs.y2,
                lateralM: obs.lateralM, distM: obs.distM,
                clipScore: best.score, intentQueryZh: queryZh
            )
        }
        if let y = yoloObjects.first(where: { $0.isVehicle }) {
            let cx = 0.5 * (y.x + y.x2)
            return IntentTargetLock(
                active: true,
                targetLabel: best.labelZh,
                source: "CLIP+YOLO",
                x1: y.x, y1: y.y, x2: y.x2, y2: y.y2,
                anchorX: cx, anchorY: y.y2,
                lateralM: (cx - 0.5) * 10.0, distM: max(2.0, Double(100 - y.depthOpenPct) * 0.25),
                clipScore: best.score, intentQueryZh: queryZh
            )
        }
        let tileSpec = VisionTileSpec.defaultFiveTiles.first(where: { $0.name == best.bestTile }) ?? VisionTileSpec.defaultFiveTiles[0]
        let r = tileSpec.rect
        let cx = Double(r.midX)
        let cy = Double(r.midY)
        return IntentTargetLock(
            active: true,
            targetLabel: best.labelZh,
            source: "CLIP_TILE",
            x1: Double(r.minX), y1: Double(r.minY), x2: Double(r.maxX), y2: Double(r.maxY),
            anchorX: cx, anchorY: cy,
            lateralM: (cx - 0.5) * 12.0, distM: 12.0,
            clipScore: best.score, intentQueryZh: queryZh
        )
    }

    public static func runSelfTest() -> [String: Any] {
        let enc = MultiTileVisionEncoder()
        enc.loadEncoderIfPresent()
        let (modelLoaded, modelName, promptCount, promptLabels) = enc.lock.withLock {
            (enc.mlModel != nil, enc.loadedModelName, enc.prompts.count, enc.prompts.map(\.labelZh))
        }
        let okCount = enc.tiles.count == 5
        let okOverlap = enc.tiles.dropFirst().allSatisfy { $0.rect.width > 0.5 && $0.rect.height > 0.5 }
        let okPrompts = !modelLoaded || promptCount > 0
        return [
            "passed": okCount && okOverlap && okPrompts,
            "tileCount": enc.tiles.count,
            "tileNames": enc.tiles.map(\.name),
            "modelLoaded": modelLoaded,
            "modelName": modelName,
            "promptCount": promptCount,
            "samplePrompts": Array(promptLabels.prefix(6))
        ]
    }
}
