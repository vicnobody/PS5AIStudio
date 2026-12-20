import Accelerate
import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

/// Defines a normalized multi-tile crop layout (5 tiles: 1 global + 4 overlapping quadrants)
/// for batched MobileCLIP-S0 / FastViT-T8 encoding on Apple Neural Engine (ANE).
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

public struct MultiTileVisionSnapshot: Sendable, Codable, Equatable {
    public var modelLoaded: Bool
    public var modelName: String
    public var tileCount: Int
    public var hottestTile: String
    public var tileChangeEnergy: [Double] // 0..1 per tile matching VisionTileSpec.defaultFiveTiles
    public var latencyMs: Int
    public var reasonZh: String
    public var computeUnits: String
    public var tileTopLabels: [String]
    public var tileTopScores: [Double]
    public var globalTopConcept: String
    public var globalVisualSim: Double
    public var isSemanticStuck: Bool
    public var rearAnchorSim: Double
    public var semanticScores: [String: Double]

    public init(
        modelLoaded: Bool = false,
        modelName: String = "builtin_luma_tiles",
        tileCount: Int = 5,
        hottestTile: String = "global",
        tileChangeEnergy: [Double] = [0, 0, 0, 0, 0],
        latencyMs: Int = 0,
        reasonZh: String = "待機（未載入 MobileCLIP/FastViT，使用 5 區塊輕量能量備援）",
        computeUnits: String = "cpuAndNeuralEngine",
        tileTopLabels: [String] = [],
        tileTopScores: [Double] = [],
        globalTopConcept: String = "",
        globalVisualSim: Double = 0.0,
        isSemanticStuck: Bool = false,
        rearAnchorSim: Double = 0.0,
        semanticScores: [String: Double] = [:]
    ) {
        self.modelLoaded = modelLoaded
        self.modelName = modelName
        self.tileCount = tileCount
        self.hottestTile = hottestTile
        self.tileChangeEnergy = tileChangeEnergy
        self.latencyMs = latencyMs
        self.reasonZh = reasonZh
        self.computeUnits = computeUnits
        self.tileTopLabels = tileTopLabels
        self.tileTopScores = tileTopScores
        self.globalTopConcept = globalTopConcept
        self.globalVisualSim = globalVisualSim
        self.isSemanticStuck = isSemanticStuck
        self.rearAnchorSim = rearAnchorSim
        self.semanticScores = semanticScores
    }

    public static let empty = MultiTileVisionSnapshot()

    public func toDictionary() -> [String: Any] {
        var roundedSem: [String: Double] = [:]
        for (k, v) in semanticScores {
            roundedSem[k] = (v * 1000.0).rounded() / 1000.0
        }
        return [
            "modelLoaded": modelLoaded,
            "modelName": modelName,
            "tileCount": tileCount,
            "hottestTile": hottestTile,
            "tileChangeEnergy": tileChangeEnergy.map { ($0 * 1000.0).rounded() / 1000.0 },
            "latencyMs": latencyMs,
            "reasonZh": reasonZh,
            "computeUnits": computeUnits,
            "tileTopLabels": tileTopLabels,
            "tileTopScores": tileTopScores.map { ($0 * 1000.0).rounded() / 1000.0 },
            "globalTopConcept": globalTopConcept,
            "globalVisualSim": (globalVisualSim * 1000.0).rounded() / 1000.0,
            "isSemanticStuck": isSemanticStuck,
            "rearAnchorSim": (rearAnchorSim * 1000.0).rounded() / 1000.0,
            "semanticScores": roundedSem
        ]
    }
}

private struct MobileCLIPPromptEntry: Codable {
    let key: String
    let labelZh: String
    let embedding: [Float]
}

private struct MobileCLIPPromptBank: Codable {
    let model: String
    let dim: Int
    let entries: [MobileCLIPPromptEntry]
}

/// Multi-tile batched ANE vision encoder running `mobileclip_s0_image.mlmodelc` (preferred, 512-dim Zero-Shot
/// semantic embeddings + cosine stuck/loop & rear-view anchor tracking) or `FastViTT8F16.mlmodelc` fallback.
///
/// Key properties:
/// - Runs strictly on `.cpuAndNeuralEngine` (ANE) by default so GPU remains free for Metal rendering,
///   DepthAnythingV2, and local MLX VLM.
/// - Reuses a `CVPixelBufferPool` to avoid per-frame IOSurface allocation overhead during 5-tile cropping.
/// - Zero-shot semantic matching against precomputed `models/mobileclip_s0_gta6_prompts.json` runs in <0.05ms
///   via Accelerate `vDSP_dotpr` — complementing YOLO11n's precise bounding boxes with fine-grained GTA 6
///   semantics (open garage bay vs closed shutter, forklift blocker, sellable car vs truck/van, traffic lights,
///   rear-view camera alignment, and instant semantic stuck/loop detection).
public final class MultiTileVisionEncoder: @unchecked Sendable {
    private let lock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private var mlModel: MLModel?
    private var loadedModelName: String = "builtin_luma_tiles"
    private var loadedComputeUnitsLabel: String = "cpuAndNeuralEngine"
    private var promptEntries: [MobileCLIPPromptEntry] = []
    private var embeddingDim: Int = 512

    // Reusable tile pixel buffer pool keyed by (targetW, targetH)
    private var tilePool: CVPixelBufferPool?
    private var tilePoolSize: (Int, Int) = (0, 0)

    // Temporal semantic memory (5 tiles) + global stuck/loop ring buffer + rear-view anchor
    private var prevTileEmbeddings: [[Float]] = []
    private var globalEmbeddingHistory: [[Float]] = []
    private var consecutiveHighSimTicks: Int = 0
    private var rearAnchorEmbedding: [Float]? = nil
    private var latestGlobalEmbedding: [Float]? = nil
    private var latestBottomEmbedding: [Float]? = nil

    private var prevTileMeans: [Double] = Array(repeating: -1.0, count: VisionTileSpec.defaultFiveTiles.count)
    private var lastAttemptedLoad: Bool = false

    public let tiles: [VisionTileSpec]

    public init(tiles: [VisionTileSpec] = VisionTileSpec.defaultFiveTiles) {
        self.tiles = tiles
    }

    public func unload() {
        lock.withLock {
            mlModel = nil
            loadedModelName = "builtin_luma_tiles"
            promptEntries = []
            tilePool = nil
            tilePoolSize = (0, 0)
            prevTileEmbeddings = []
            globalEmbeddingHistory = []
            consecutiveHighSimTicks = 0
            rearAnchorEmbedding = nil
            latestGlobalEmbedding = nil
            latestBottomEmbedding = nil
            prevTileMeans = Array(repeating: -1.0, count: tiles.count)
            lastAttemptedLoad = false
        }
    }

    /// Captures the latest bottom/global tile embedding as the rear-view camera anchor right after boarding a car.
    public func captureRearAnchor() {
        lock.withLock {
            if let emb = latestBottomEmbedding ?? latestGlobalEmbedding {
                rearAnchorEmbedding = emb
            }
        }
    }

    public func clearRearAnchor() {
        lock.withLock {
            rearAnchorEmbedding = nil
        }
    }

    public func resetTemporalState() {
        lock.withLock {
            prevTileEmbeddings = []
            globalEmbeddingHistory = []
            consecutiveHighSimTicks = 0
            prevTileMeans = Array(repeating: -1.0, count: tiles.count)
        }
    }

    /// Lazily discover and load `mobileclip_s0_image.mlmodelc/.mlpackage` (preferred) or `FastViT*.mlmodelc/.mlpackage`
    /// in `models/`, plus precomputed GTA 6 zero-shot text embeddings if available.
    public func loadEncoderIfPresent(
        modelsDirectory: String = ANEPerceptor.modelsDirectory,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) {
        let alreadyChecked = lock.withLock { lastAttemptedLoad }
        if alreadyChecked { return }
        lock.withLock { lastAttemptedLoad = true }

        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: modelsDirectory) else { return }

        // Prefer compiled .mlmodelc and MobileCLIP-S0 image encoder first (512-dim zero-shot embeddings).
        let candidates = entries.filter { name in
            let lower = name.lowercased()
            let isClipImage = lower.contains("mobileclip") && !lower.contains("text")
            let isFastViT = lower.contains("fastvit")
            return (isClipImage || isFastViT) && (lower.hasSuffix(".mlmodelc") || lower.hasSuffix(".mlpackage"))
        }.sorted { a, b in
            func rank(_ n: String) -> Int {
                let l = n.lowercased()
                var score = 0
                if l.contains("mobileclip_s0_image") { score += 100 }
                else if l.contains("mobileclip") { score += 80 }
                else if l.contains("fastvit") { score += 40 }
                if l.hasSuffix(".mlmodelc") { score += 10 }
                return score
            }
            return rank(a) > rank(b)
        }

        guard let candidate = candidates.first else { return }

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
        guard let model = try? MLModel(contentsOf: loadURL, configuration: cfg) else { return }

        // Load precomputed MobileCLIP-S0 GTA 6 prompt embeddings if present.
        var loadedPrompts: [MobileCLIPPromptEntry] = []
        var dim = 512
        if candidate.lowercased().contains("mobileclip") {
            let promptPath = URL(fileURLWithPath: modelsDirectory).appendingPathComponent("mobileclip_s0_gta6_prompts.json")
            if let data = try? Data(contentsOf: promptPath),
               let bank = try? JSONDecoder().decode(MobileCLIPPromptBank.self, from: data),
               !bank.entries.isEmpty {
                loadedPrompts = bank.entries
                dim = bank.dim
            }
        }

        let cuLabel: String
        switch computeUnits {
        case .cpuAndNeuralEngine: cuLabel = "ANE"
        case .cpuAndGPU: cuLabel = "GPU"
        case .cpuOnly: cuLabel = "CPU"
        case .all: cuLabel = "ALL"
        @unknown default: cuLabel = "ANE"
        }

        lock.withLock {
            self.mlModel = model
            self.loadedModelName = candidate
            self.loadedComputeUnitsLabel = cuLabel
            self.promptEntries = loadedPrompts
            self.embeddingDim = dim
        }
    }

    /// Runs batched 5-tile ANE analysis on `pixelBuffer`.
    /// Extracts real 512-dim MobileCLIP embeddings (or FastViT top class labels), computes semantic cosine change
    /// energy, zero-shot GTA 6 scene tags per tile, stuck/loop detection, and rear-view anchor similarity.
    public func encodeBatch(pixelBuffer: CVPixelBuffer) -> MultiTileVisionSnapshot {
        let t0 = Date().timeIntervalSinceReferenceDate
        let (modelRef, modelName, cuLabel, prompts, embDim) = lock.withLock {
            (mlModel, loadedModelName, loadedComputeUnitsLabel, promptEntries, embeddingDim)
        }

        if let modelRef,
           let inputEntry = modelRef.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
           let constraint = inputEntry.value.imageConstraint,
           let features = buildBatchFeatures(pixelBuffer: pixelBuffer, inputName: inputEntry.key, constraint: constraint) {
            let batchProvider = MLArrayBatchProvider(array: features)
            if let batchOut = try? modelRef.predictions(fromBatch: batchProvider),
               batchOut.count == tiles.count {

                // Check if model outputs MultiArray embeddings (MobileCLIP-S0) vs classLabel dictionary (FastViT-T8).
                if let embeddings = extractNormalizedEmbeddings(batchOut: batchOut, expectedDim: embDim) {
                    return finalizeEmbeddingSnapshot(
                        embeddings: embeddings,
                        prompts: prompts,
                        modelName: modelName,
                        cuLabel: cuLabel,
                        t0: t0
                    )
                }

                // FastViT-T8 classifier path: extract top ImageNet label + confidence per tile + luma change energy.
                var topLabels: [String] = []
                var topScores: [Double] = []
                for i in 0..<batchOut.count {
                    let fp = batchOut.features(at: i)
                    let label = fp.featureValue(for: "classLabel")?.stringValue ?? ""
                    let probs = fp.featureValue(for: "classLabel_probs")?.dictionaryValue as? [String: NSNumber]
                    let score = probs?[label]?.doubleValue ?? 0.0
                    topLabels.append(label)
                    topScores.append(score)
                }
                let energies = computeTileChangeEnergy(pixelBuffer: pixelBuffer)
                let hot = hottestTileName(from: energies)
                let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))
                let globalLabel = topLabels.first ?? ""
                return MultiTileVisionSnapshot(
                    modelLoaded: true,
                    modelName: modelName,
                    tileCount: tiles.count,
                    hottestTile: hot,
                    tileChangeEnergy: energies,
                    latencyMs: ms,
                    reasonZh: "ANE 5切片 \(modelName) [\(globalLabel)] (\(ms)ms)",
                    computeUnits: cuLabel,
                    tileTopLabels: topLabels,
                    tileTopScores: topScores,
                    globalTopConcept: globalLabel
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
            latencyMs: ms,
            reasonZh: "5 區塊能量掃描（變化最高: \(hot)）"
        )
    }

    private func extractNormalizedEmbeddings(batchOut: MLBatchProvider, expectedDim: Int) -> [[Float]]? {
        guard batchOut.count > 0 else { return nil }
        let firstFP = batchOut.features(at: 0)
        guard let outName = firstFP.featureNames.first(where: { firstFP.featureValue(for: $0)?.type == .multiArray }) else {
            return nil
        }

        var result: [[Float]] = []
        result.reserveCapacity(batchOut.count)
        for i in 0..<batchOut.count {
            guard let arr = batchOut.features(at: i).featureValue(for: outName)?.multiArrayValue else {
                return nil
            }
            let count = arr.count
            guard count >= expectedDim else { return nil }
            var vec = [Float](repeating: 0, count: expectedDim)
            if arr.dataType == .float32 {
                let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                for j in 0..<expectedDim { vec[j] = ptr[j] }
            } else if arr.dataType == .float16 {
                let ptr = arr.dataPointer.bindMemory(to: UInt16.self, capacity: count)
                for j in 0..<expectedDim { vec[j] = Float(Float16(bitPattern: ptr[j])) }
            } else {
                for j in 0..<expectedDim { vec[j] = arr[j].floatValue }
            }
            var normSq: Float = 0
            vDSP_dotpr(vec, 1, vec, 1, &normSq, vDSP_Length(expectedDim))
            var invNorm = 1.0 / max(1e-6, sqrt(normSq))
            vDSP_vsmul(vec, 1, &invNorm, &vec, 1, vDSP_Length(expectedDim))
            result.append(vec)
        }
        return result
    }

    private func finalizeEmbeddingSnapshot(
        embeddings: [[Float]],
        prompts: [MobileCLIPPromptEntry],
        modelName: String,
        cuLabel: String,
        t0: TimeInterval
    ) -> MultiTileVisionSnapshot {
        let count = embeddings.count
        let dim = embeddings[0].count

        // 1. Zero-shot semantic classification per tile via vDSP dot product (<0.03ms total for 5 tiles x 18 concepts)
        var tileTopLabels = [String](repeating: "", count: count)
        var tileTopScores = [Double](repeating: 0.0, count: count)
        var maxConceptScores: [String: Double] = [:]
        var globalTopKey = ""
        var globalTopLabelZh = ""

        if !prompts.isEmpty {
            for i in 0..<count {
                let tileEmb = embeddings[i]
                var bestIdx = 0
                var bestDot: Float = -2.0
                for (pIdx, p) in prompts.enumerated() where p.embedding.count == dim {
                    var dot: Float = 0
                    vDSP_dotpr(tileEmb, 1, p.embedding, 1, &dot, vDSP_Length(dim))
                    let d = Double(dot)
                    if let existing = maxConceptScores[p.key] {
                        if d > existing { maxConceptScores[p.key] = d }
                    } else {
                        maxConceptScores[p.key] = d
                    }
                    if dot > bestDot {
                        bestDot = dot
                        bestIdx = pIdx
                    }
                }
                tileTopLabels[i] = prompts[bestIdx].labelZh
                tileTopScores[i] = Double(bestDot)
                if i == 0 {
                    globalTopKey = prompts[bestIdx].key
                    globalTopLabelZh = prompts[bestIdx].labelZh
                }
            }
        }

        // 2. Semantic temporal change energy, stuck/loop detection, and rear-view anchor similarity
        let (energies, globalSimPrev, isStuck, rearSim) = lock.withLock { () -> ([Double], Double, Bool, Double) in
            var eng = [Double](repeating: 0.0, count: count)
            var gSim: Double = 0.0

            if prevTileEmbeddings.count == count {
                for i in 0..<count where prevTileEmbeddings[i].count == dim {
                    var dot: Float = 0
                    vDSP_dotpr(embeddings[i], 1, prevTileEmbeddings[i], 1, &dot, vDSP_Length(dim))
                    let sim = Double(max(-1.0, min(1.0, dot)))
                    if i == 0 { gSim = sim }
                    // Cosine distance scaled so real visual change maps smoothly into 0..1
                    eng[i] = min(1.0, max(0.0, (1.0 - sim) * 5.0))
                }
            }
            prevTileEmbeddings = embeddings

            // Average bottom_left (3) + bottom_right (4) for rear-view car anchor comparison
            let globalEmb = embeddings[0]
            latestGlobalEmbedding = globalEmb
            var bottomEmb = globalEmb
            if count >= 5 {
                var avg = [Float](repeating: 0, count: dim)
                vDSP_vadd(embeddings[3], 1, embeddings[4], 1, &avg, 1, vDSP_Length(dim))
                var nSq: Float = 0
                vDSP_dotpr(avg, 1, avg, 1, &nSq, vDSP_Length(dim))
                var inv = 1.0 / max(1e-6, sqrt(nSq))
                vDSP_vsmul(avg, 1, &inv, &avg, 1, vDSP_Length(dim))
                bottomEmb = avg
            }
            latestBottomEmbedding = bottomEmb

            // Stuck / visual loop detection
            if gSim > 0.975 {
                consecutiveHighSimTicks += 1
            } else {
                consecutiveHighSimTicks = 0
            }
            var maxOlderLoopSim: Double = 0.0
            if globalEmbeddingHistory.count >= 5 {
                for older in globalEmbeddingHistory.dropLast(3) where older.count == dim {
                    var dot: Float = 0
                    vDSP_dotpr(globalEmb, 1, older, 1, &dot, vDSP_Length(dim))
                    maxOlderLoopSim = max(maxOlderLoopSim, Double(dot))
                }
            }
            globalEmbeddingHistory.append(globalEmb)
            if globalEmbeddingHistory.count > 24 {
                globalEmbeddingHistory.removeFirst(globalEmbeddingHistory.count - 24)
            }
            let stuck = (consecutiveHighSimTicks >= 6) || (globalEmbeddingHistory.count >= 8 && maxOlderLoopSim > 0.968)

            // Rear-view anchor similarity
            var rSim: Double = 0.0
            if let anchor = rearAnchorEmbedding, anchor.count == dim {
                var dot: Float = 0
                vDSP_dotpr(bottomEmb, 1, anchor, 1, &dot, vDSP_Length(dim))
                rSim = Double(max(0.0, min(1.0, dot)))
            }

            return (eng, gSim, stuck, rSim)
        }

        let hot = hottestTileName(from: energies)
        let ms = max(1, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))
        let tagSummary = globalTopLabelZh.isEmpty ? hot : "\(globalTopLabelZh) | 動:\(hot)"
        let stuckSuffix = isStuck ? " ⚠️語意卡死" : ""

        return MultiTileVisionSnapshot(
            modelLoaded: true,
            modelName: modelName,
            tileCount: count,
            hottestTile: hot,
            tileChangeEnergy: energies,
            latencyMs: ms,
            reasonZh: "ANE 5切片(\(cuLabel)) \(tagSummary)\(stuckSuffix) (\(ms)ms)",
            computeUnits: cuLabel,
            tileTopLabels: tileTopLabels,
            tileTopScores: tileTopScores,
            globalTopConcept: globalTopKey,
            globalVisualSim: globalSimPrev,
            isSemanticStuck: isStuck,
            rearAnchorSim: rearSim,
            semanticScores: maxConceptScores
        )
    }

    private func getOrCreateTilePool(width: Int, height: Int) -> CVPixelBufferPool? {
        return lock.withLock {
            if let existing = tilePool, tilePoolSize == (width, height) {
                return existing
            }
            let poolAttrs: [CFString: Any] = [
                kCVPixelBufferPoolMinimumBufferCountKey: tiles.count + 2
            ]
            let pbAttrs: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey: width,
                kCVPixelBufferHeightKey: height,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
                kCVPixelBufferMetalCompatibilityKey: true
            ]
            var pool: CVPixelBufferPool?
            let status = CVPixelBufferPoolCreate(kCFAllocatorDefault, poolAttrs as CFDictionary, pbAttrs as CFDictionary, &pool)
            guard status == kCVReturnSuccess, let pool else { return nil }
            tilePool = pool
            tilePoolSize = (width, height)
            return pool
        }
    }

    private func buildBatchFeatures(pixelBuffer: CVPixelBuffer, inputName: String, constraint: MLImageConstraint) -> [MLFeatureProvider]? {
        var providers: [MLFeatureProvider] = []
        providers.reserveCapacity(tiles.count)
        let baseW = CVPixelBufferGetWidth(pixelBuffer)
        let baseH = CVPixelBufferGetHeight(pixelBuffer)
        guard baseW > 16, baseH > 16 else { return nil }

        let targetW = max(32, constraint.pixelsWide)
        let targetH = max(32, constraint.pixelsHigh)
        let pool = getOrCreateTilePool(width: targetW, height: targetH)
        let srcCI = CIImage(cvPixelBuffer: pixelBuffer)

        for tile in tiles {
            // CoreImage uses bottom-left origin; flip Y from top-left normalized tile rect.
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
            if let pool {
                CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outPB)
            } else {
                let attrs: [CFString: Any] = [
                    kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
                    kCVPixelBufferMetalCompatibilityKey: true
                ]
                CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    targetW,
                    targetH,
                    kCVPixelFormatType_32BGRA,
                    attrs as CFDictionary,
                    &outPB
                )
            }
            guard let tilePB = outPB else { continue }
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

    public static func runSelfTest() -> [String: Any] {
        let enc = MultiTileVisionEncoder()
        enc.loadEncoderIfPresent()
        let okCount = enc.tiles.count == 5
        let okOverlap = enc.tiles.dropFirst().allSatisfy { $0.rect.width > 0.5 && $0.rect.height > 0.5 }
        let (loaded, name, promptCount) = enc.lock.withLock { (enc.mlModel != nil, enc.loadedModelName, enc.promptEntries.count) }
        return [
            "passed": okCount && okOverlap,
            "tileCount": enc.tiles.count,
            "tileNames": enc.tiles.map(\.name),
            "modelLoaded": loaded,
            "modelName": name,
            "promptCount": promptCount
        ]
    }
}
