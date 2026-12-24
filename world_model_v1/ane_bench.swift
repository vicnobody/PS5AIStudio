import Foundation
import CoreML

// 原生 Swift M4 Apple Neural Engine (ANE) 延遲精準壓測工具
// 用法: ./ane_bench <model.mlmodelc> <input_name> <iters>
guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: ane_bench <model.mlmodelc> <input_name> <iters>\n", stderr)
    exit(1)
}
let path = CommandLine.arguments[1]
let inName = CommandLine.arguments[2]
let iters = Int(CommandLine.arguments[3]) ?? 300

let cfg = MLModelConfiguration()
cfg.computeUnits = .all
let model = try MLModel(contentsOf: URL(fileURLWithPath: path), configuration: cfg)

let arr = try MLMultiArray(shape: [1, 3, 144, 256], dataType: .float16)
let provider = try MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)])

// Warmup 40 iterations
for _ in 0..<40 {
    _ = try model.prediction(from: provider)
}

var times = [Double]()
times.reserveCapacity(iters)
for _ in 0..<iters {
    let t0 = CFAbsoluteTimeGetCurrent()
    _ = try model.prediction(from: provider)
    times.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
}
times.sort()
let p50 = times[iters / 2]
let p95 = times[Int(Double(iters) * 0.95)]
let p99 = times[Int(Double(iters) * 0.99)]
let mean = times.reduce(0, +) / Double(iters)
print(String(format: "[ANE_BENCH] %@ | n=%d | p50=%.3f ms | mean=%.3f ms | p95=%.3f ms | p99=%.3f ms | FPS=%.1f",
             URL(fileURLWithPath: path).lastPathComponent, iters, p50, mean, p95, p99, 1000.0 / p50))
