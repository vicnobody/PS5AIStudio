#!/usr/bin/env python3
"""
Real-Road Obstacle Detection Benchmark & Visual Audit (Production Swift `FSDPerceptionEngine`).
Runs real CoreML DepthAnythingV2 + YOLO26n + ADE20K-Sem64 on real GTA 6 general-road frames,
feeds them directly into production `FSDPerceptionEngine.swift`, prints detected obstacles,
and renders a 2x4 annotated montage so every improvement is visually and quantitatively verified!
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FSD_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/FSDPerceptionEngine.swift"
MODELS_DIR = ROOT / "models"

SWIFT_HARNESS = r"""
import Foundation
import CoreML
import Vision
import CoreGraphics
import CoreVideo
import ImageIO

public struct DetectedSceneObject: Codable, Equatable, Sendable {
    public let label: String
    public let confidence: Double
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
    public var x2: Double { x + w }
    public var y2: Double { y + h }
}

func loadCGImage(_ path: String) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func decodeDepth214x120(_ arr: MLMultiArray) -> [Float] {
    let shape = arr.shape.map { $0.intValue }
    let srcH = shape.count >= 2 ? shape[shape.count - 2] : 120
    let srcW = shape.count >= 1 ? shape[shape.count - 1] : 214
    let dstW = 214, dstH = 120
    var out = [Float](repeating: 0, count: dstW * dstH)
    var minV: Float = .greatestFiniteMagnitude
    var maxV: Float = -.greatestFiniteMagnitude

    @inline(__always)
    func readVal(_ idx: Int) -> Float {
        switch arr.dataType {
        case .float16:
            let p = arr.dataPointer.assumingMemoryBound(to: UInt16.self)
            return Float(Float16(bitPattern: p[idx]))
        case .float32:
            return arr.dataPointer.assumingMemoryBound(to: Float.self)[idx]
        default:
            return 0
        }
    }

    for y in 0..<dstH {
        let sy = min(srcH - 1, (y * srcH) / dstH)
        for x in 0..<dstW {
            let sx = min(srcW - 1, (x * srcW) / dstW)
            let v = readVal(sy * srcW + sx)
            out[y * dstW + x] = v
            if v.isFinite {
                if v < minV { minV = v }
                if v > maxV { maxV = v }
            }
        }
    }
    let span = max(1e-4 as Float, maxV - minV)
    for i in 0..<out.count {
        out[i] = max(0, min(1, (out[i] - minV) / span))
    }
    return out
}

func decodeSem64x64(_ arr: MLMultiArray) -> [UInt8] {
    let shape = arr.shape.map { $0.intValue }
    let h = shape.count == 3 ? shape[1] : shape[0]
    let w = shape.count == 3 ? shape[2] : shape[1]
    var out = [UInt8](repeating: 255, count: 64 * 64)
    for y in 0..<64 {
        let sy = min(h - 1, (y * h) / 64)
        for x in 0..<64 {
            let sx = min(w - 1, (x * w) / 64)
            let idx = sy * w + sx
            let cls: Int
            switch arr.dataType {
            case .int32:
                cls = Int(arr.dataPointer.assumingMemoryBound(to: Int32.self)[idx])
            case .float16:
                cls = Int(Float16(bitPattern: arr.dataPointer.assumingMemoryBound(to: UInt16.self)[idx]))
            case .float32:
                cls = Int(arr.dataPointer.assumingMemoryBound(to: Float.self)[idx])
            default:
                cls = 255
            }
            out[y * 64 + x] = UInt8(clamping: cls)
        }
    }
    return out
}

@main
struct RoadObstacleBench {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 4 else { exit(2) }
        let modelsDir = URL(fileURLWithPath: args[1])
        let samplesPath = args[2]
        let outJsonPath = args[3]
        let passSem = (args.count >= 5 && args[4] == "--with-sem")

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let depthM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("DepthAnythingV2SmallF16.mlmodelc"), configuration: cfg))
        let yoloM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n.mlmodelc"), configuration: cfg))
        let semM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfg))

        let rawData = try Data(contentsOf: URL(fileURLWithPath: samplesPath))
        let samples = try JSONSerialization.jsonObject(with: rawData) as! [[String]]
        var results: [[String: Any]] = []

        for pair in samples {
            let name = pair[0], path = pair[1]
            guard let cg = loadCGImage(path) else { continue }
            let hnd = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
            let dReq = VNCoreMLRequest(model: depthM); dReq.imageCropAndScaleOption = .scaleFill
            let yReq = VNCoreMLRequest(model: yoloM); yReq.imageCropAndScaleOption = .scaleFill
            let sReq = VNCoreMLRequest(model: semM); sReq.imageCropAndScaleOption = .scaleFill
            try hnd.perform([dReq, yReq, sReq])

            var depth214 = [Float](repeating: 0.2, count: 214 * 120)
            if let obs = (dReq.results as? [VNCoreMLFeatureValueObservation])?.first,
               let arr = obs.featureValue.multiArrayValue {
                depth214 = decodeDepth214x120(arr)
            } else if let pixObs = (dReq.results as? [VNPixelBufferObservation])?.first {
                let pb = pixObs.pixelBuffer
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
                let bpr = CVPixelBufferGetBytesPerRow(pb)
                let fmt = CVPixelBufferGetPixelFormatType(pb)
                if let base = CVPixelBufferGetBaseAddress(pb) {
                    var minV: Float = .greatestFiniteMagnitude, maxV: Float = -.greatestFiniteMagnitude
                    for dy in 0..<120 {
                        let sy = min(h - 1, (dy * h) / 120)
                        for dx in 0..<214 {
                            let sx = min(w - 1, (dx * w) / 214)
                            let v: Float
                            if fmt == kCVPixelFormatType_OneComponent16Half {
                                let p = base.advanced(by: sy * bpr).assumingMemoryBound(to: UInt16.self)
                                v = Float(Float16(bitPattern: p[sx]))
                            } else if fmt == kCVPixelFormatType_OneComponent32Float {
                                let p = base.advanced(by: sy * bpr).assumingMemoryBound(to: Float.self)
                                v = p[sx]
                            } else {
                                let p = base.advanced(by: sy * bpr).assumingMemoryBound(to: UInt8.self)
                                v = Float(p[sx]) / 255.0
                            }
                            depth214[dy * 214 + dx] = v
                            if v.isFinite {
                                if v < minV { minV = v }
                                if v > maxV { maxV = v }
                            }
                        }
                    }
                    let span = max(1e-4 as Float, maxV - minV)
                    for i in 0..<depth214.count { depth214[i] = max(0, min(1, (depth214[i] - minV) / span)) }
                }
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            }

            var yoloObjs: [DetectedSceneObject] = []
            if let objs = yReq.results as? [VNRecognizedObjectObservation] {
                for o in objs {
                    guard let top = o.labels.first, top.confidence >= 0.20 else { continue }
                    let bb = o.boundingBox
                    // Vision origin is bottom-left -> convert to top-left normalized
                    yoloObjs.append(DetectedSceneObject(
                        label: top.identifier,
                        confidence: Double(top.confidence),
                        x: Double(bb.origin.x),
                        y: Double(1.0 - bb.origin.y - bb.height),
                        w: Double(bb.width),
                        h: Double(bb.height)
                    ))
                }
            }

            var sem64: [UInt8]? = nil
            if let feat = (sReq.results as? [VNCoreMLFeatureValueObservation])?.first,
               let arr = feat.featureValue.multiArrayValue {
                sem64 = decodeSem64x64(arr)
            }

            let engine = FSDPerceptionEngine()
            // CALL_SITE_MARKER
            let snap = engine.process(
                depthGrid: depth214,
                pixelBuffer: nil,
                cgImage: cg,
                yoloObjects: yoloObjs,
                timestamp: 100.0,
                egoHeadingDeg: 0.0,
                egoForwardSpeedMps: 14.0
            )
            _ = passSem
            _ = sem64

            let obsArr = snap.obstacles.map { o -> [String: Any] in
                return [
                    "source": o.source,
                    "label": o.label,
                    "distM": (o.distM * 10).rounded() / 10,
                    "lateralM": (o.lateralM * 10).rounded() / 10,
                    "widthM": (o.widthM * 10).rounded() / 10,
                    "x1": o.x1, "y1": o.y1, "x2": o.x2, "y2": o.y2,
                    "inCorridor": o.inCorridor,
                    "threat": o.threat
                ]
            }
            results.append([
                "name": name,
                "path": path,
                "cvMs": snap.cvMs,
                "isFlatWall": snap.s0.isFlatWall,
                "minCorridorDistM": snap.s0.minCorridorDistM,
                "obstacles": obsArr,
                "egoBox": snap.egoBox
            ])
        }

        let outData = try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted])
        try outData.write(to: URL(fileURLWithPath: outJsonPath))
    }
}
"""


def render_montage(results, out_img_path, title_prefix):
    tiles = []
    tw, th = 640, 360
    for r in results:
        im = cv2.imread(r["path"])
        if im is None:
            continue
        im = cv2.resize(im, (tw, th))
        # Draw egoBox in subtle cyan dashed style
        eb = r.get("egoBox") or []
        if len(eb) == 4:
            cv2.rectangle(im, (int(eb[0]*tw), int(eb[1]*th)), (int(eb[2]*tw), int(eb[3]*th)), (200, 180, 60), 1)
        for o in r["obstacles"]:
            x1, y1 = int(o["x1"] * tw), int(o["y1"] * th)
            x2, y2 = int(o["x2"] * tw), int(o["y2"] * th)
            src = o["source"]
            if src == "YOLO+DEPTH":
                col = (0, 220, 100)  # Green for YOLO+Depth
            elif src == "SEM+DEPTH":
                col = (0, 165, 255)  # Orange for Sem+Depth road obstacle
            else:
                col = (50, 70, 255)  # Red for Depth structural / wall
            thick = 2 if o.get("inCorridor") else 1
            cv2.rectangle(im, (x1, y1), (x2, y2), col, thick)
            lbl = f"{o['label']} {o['distM']:.1f}m"
            cv2.putText(im, lbl, (x1 + 2, max(14, y1 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        hdr = f"{title_prefix} | {r['name']} | Obs:{len(r['obstacles'])} MinD:{r['minCorridorDistM']:.1f}m ({r['cvMs']:.1f}ms)"
        cv2.rectangle(im, (0, 0), (tw, 24), (20, 24, 32), -1)
        cv2.putText(im, hdr, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return
    cols = 2
    rows = (len(tiles) + 1) // 2
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r*cols:(r+1)*cols]) for r in range(rows)])
    cv2.imwrite(out_img_path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="/tmp/road_gt_samples.json")
    ap.add_argument("--out-img", default="/tmp/road_obstacles_bench.jpg")
    ap.add_argument("--out-json", default="/tmp/road_obstacles_bench.json")
    ap.add_argument("--tag", default="BASELINE")
    ap.add_argument("--pass-sem", action="store_true")
    args = ap.parse_args()

    src_swift = SWIFT_HARNESS
    if args.pass_sem:
        src_swift = src_swift.replace(
            "egoForwardSpeedMps: 14.0\n            )",
            "egoForwardSpeedMps: 14.0,\n                semClassMap64: sem64\n            )"
        )

    with tempfile.TemporaryDirectory(prefix="fsd_road_bench_") as td:
        ms = Path(td) / "main.swift"
        ob = Path(td) / "bench"
        ms.write_text(src_swift, encoding="utf-8")
        c = subprocess.run(
            ["swiftc", "-O", "-parse-as-library", str(ms), str(FSD_SWIFT), "-o", str(ob)],
            capture_output=True, text=True
        )
        if c.returncode != 0:
            print("Compile failed:\n", c.stderr)
            return 1
        r = subprocess.run([str(ob), str(MODELS_DIR), args.samples, args.out_json] + (["--with-sem"] if args.pass_sem else []), capture_output=True, text=True)
        if r.returncode != 0:
            print("Run failed:\n", r.stderr, r.stdout)
            return 1

    results = json.loads(Path(args.out_json).read_text())
    render_montage(results, args.out_img, args.tag)
    print(f"=== {args.tag} Road Obstacle Benchmark ({len(results)} frames) ===")
    total_obs = 0
    for r in results:
        total_obs += len(r["obstacles"])
        obs_str = ", ".join(f"{o['label']}({o['source'][:3]}:{o['distM']}m)" for o in r["obstacles"])
        print(f"  {r['name']:22s} | cnt={len(r['obstacles']):2d} | minD={r['minCorridorDistM']:4.1f}m | {obs_str}")
    print(f"Total obstacles across {len(results)} road frames: {total_obs} | Montage: {args.out_img}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
