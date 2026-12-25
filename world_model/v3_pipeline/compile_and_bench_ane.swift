#!/usr/bin/env swift
// compile_and_bench_ane.swift
// Zero-Xcode native macOS CoreML.framework compiler (.mlpackage -> .mlmodelc)
// + 250-iteration Apple Neural Engine (CPU_AND_NE, 0% Metal GPU) latency & NaN gatekeeper.
//
// Usage:
//   swift world_model/v3_pipeline/compile_and_bench_ane.swift <input.mlpackage|input.mlmodelc> [--out <dest.mlmodelc>] [--iters 250]

import CoreML
import Foundation

struct BenchResult: Codable {
    let inputPath: String
    let compiledPath: String
    let computeUnits: String
    let warmupIters: Int
    let benchIters: Int
    let minMs: Double
    let p50Ms: Double
    let p95Ms: Double
    let meanMs: Double
    let fpsP50: Double
    let allOutputsFinite: Bool
    let inputShapes: [String: [Int]]
    let outputShapes: [String: [Int]]
}

func parseArgs() -> (input: String, out: String?, iters: Int, warmup: Int) {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let first = args.first, !first.hasPrefix("--") else {
        fputs("Usage: swift compile_and_bench_ane.swift <path.mlpackage|path.mlmodelc> [--out <dest.mlmodelc>] [--iters 250]\n", stderr)
        exit(2)
    }
    var outPath: String? = nil
    var iters = 250
    var warmup = 30
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--out":
            if i + 1 < args.count { outPath = args[i + 1]; i += 1 }
        case "--iters":
            if i + 1 < args.count, let v = Int(args[i + 1]) { iters = max(1, v); i += 1 }
        case "--warmup":
            if i + 1 < args.count, let v = Int(args[i + 1]) { warmup = max(0, v); i += 1 }
        default:
            break
        }
        i += 1
    }
    return (first, outPath, iters, warmup)
}

func makeZeroFeatureProvider(for desc: MLModelDescription) throws -> (MLDictionaryFeatureProvider, [String: [Int]]) {
    var dict: [String: MLFeatureValue] = [:]
    var shapes: [String: [Int]] = [:]
    for (name, featDesc) in desc.inputDescriptionsByName {
        guard let c = featDesc.multiArrayConstraint else {
            throw NSError(domain: "CompileAndBenchANE", code: 10, userInfo: [NSLocalizedDescriptionKey: "Unsupported non-MultiArray input: \(name)"])
        }
        let shapeNums = c.shape.map { $0.intValue > 0 ? $0 : NSNumber(value: 1) }
        shapes[name] = shapeNums.map { $0.intValue }
        let arr = try MLMultiArray(shape: shapeNums, dataType: c.dataType)
        let byteCount: Int
        switch c.dataType {
        case .int8: byteCount = arr.count
        case .float16: byteCount = arr.count * 2
        case .float32, .int32: byteCount = arr.count * 4
        case .double: byteCount = arr.count * 8
        @unknown default: byteCount = arr.count * 2
        }
        memset(arr.dataPointer, 0, byteCount)
        // Set valid_mask / dt_next / rope_cos to non-degenerate values if present
        if name == "valid_mask" || name == "obj_mem_mask" || name == "rope_cos" {
            for idx in 0..<arr.count { arr[idx] = NSNumber(value: 1.0) }
        } else if name == "dt_next" {
            for idx in 0..<arr.count { arr[idx] = NSNumber(value: 0.033) }
        }
        dict[name] = MLFeatureValue(multiArray: arr)
    }
    return (try MLDictionaryFeatureProvider(dictionary: dict), shapes)
}

func checkOutputsFinite(_ out: MLFeatureProvider) -> (Bool, [String: [Int]]) {
    var allFinite = true
    var shapes: [String: [Int]] = [:]
    for name in out.featureNames {
        guard let arr = out.featureValue(for: name)?.multiArrayValue else { continue }
        shapes[name] = arr.shape.map { $0.intValue }
        let checkCount = min(arr.count, 4096)
        for idx in 0..<checkCount {
            let v = arr[idx].doubleValue
            if !v.isFinite {
                allFinite = false
                break
            }
        }
    }
    return (allFinite, shapes)
}

do {
    let opts = parseArgs()
    let fm = FileManager.default
    let inputURL = URL(fileURLWithPath: opts.input).standardizedFileURL
    guard fm.fileExists(atPath: inputURL.path) else {
        fputs("ERROR: Input model does not exist: \(inputURL.path)\n", stderr)
        exit(1)
    }

    let compiledURL: URL
    let needsTempCleanup: Bool
    if inputURL.pathExtension == "mlmodelc" {
        if let out = opts.out {
            let destURL = URL(fileURLWithPath: out).standardizedFileURL
            if destURL.path != inputURL.path {
                if fm.fileExists(atPath: destURL.path) { try fm.removeItem(at: destURL) }
                try fm.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.copyItem(at: inputURL, to: destURL)
            }
            compiledURL = destURL
        } else {
            compiledURL = inputURL
        }
        needsTempCleanup = false
    } else {
        // Native CoreML.framework compilation — ZERO Xcode.app / xcrun coremlcompiler required!
        let tmpCompiled = try MLModel.compileModel(at: inputURL)
        if let out = opts.out {
            let destURL = URL(fileURLWithPath: out).standardizedFileURL
            if fm.fileExists(atPath: destURL.path) { try fm.removeItem(at: destURL) }
            try fm.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.moveItem(at: tmpCompiled, to: destURL)
            compiledURL = destURL
            needsTempCleanup = false
        } else {
            compiledURL = tmpCompiled
            needsTempCleanup = true
        }
    }
    defer {
        if needsTempCleanup { try? fm.removeItem(at: compiledURL) }
    }

    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine  // Strictly 0% Metal GPU!
    let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
    let (feed, inShapes) = try makeZeroFeatureProvider(for: model.modelDescription)

    var lastOut: MLFeatureProvider? = nil
    for _ in 0..<opts.warmup {
        lastOut = try model.prediction(from: feed)
    }

    var timesMs: [Double] = []
    timesMs.reserveCapacity(opts.iters)
    for _ in 0..<opts.iters {
        let t0 = DispatchTime.now().uptimeNanoseconds
        lastOut = try model.prediction(from: feed)
        let dtMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        timesMs.append(dtMs)
    }

    timesMs.sort()
    let minMs = timesMs.first ?? 0.0
    let p50Ms = timesMs[timesMs.count / 2]
    let p95Ms = timesMs[min(timesMs.count - 1, Int(Double(timesMs.count) * 0.95))]
    let meanMs = timesMs.reduce(0.0, +) / Double(max(1, timesMs.count))
    let (finite, outShapes) = lastOut.map(checkOutputsFinite) ?? (false, [:])

    let res = BenchResult(
        inputPath: inputURL.path,
        compiledPath: compiledURL.path,
        computeUnits: "CPU_AND_NE (0% Metal GPU)",
        warmupIters: opts.warmup,
        benchIters: opts.iters,
        minMs: (minMs * 1000).rounded() / 1000,
        p50Ms: (p50Ms * 1000).rounded() / 1000,
        p95Ms: (p95Ms * 1000).rounded() / 1000,
        meanMs: (meanMs * 1000).rounded() / 1000,
        fpsP50: ((1000.0 / max(0.001, p50Ms)) * 10).rounded() / 10,
        allOutputsFinite: finite,
        inputShapes: inShapes,
        outputShapes: outShapes
    )
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try enc.encode(res)
    print(String(data: data, encoding: .utf8)!)
    if !finite { exit(3) }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
