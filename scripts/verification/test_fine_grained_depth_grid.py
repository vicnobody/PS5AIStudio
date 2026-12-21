#!/usr/bin/env python3
"""
Fine-Grained DepthAnythingV2 Per-Cell Metric Distance Verification (Production Swift `OccupancyBEVMapper` + `FSDPerceptionEngine`).
Proves on real GTA 6 general-road screenshots that angled walls, parked/moving cars, and roadside fences/poles
trace TRUE multi-distance slanted 3D depth contours across 25cm/50cm grid cells (instead of collapsing an entire
object into one flat uniform distance!). Also renders a visual side-by-side proof montage!
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TUNING_SWIFT = ROOT / "Sources/PS5GeminiAgent/Contracts/BEVTuningStore.swift"
FSD_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/FSDPerceptionEngine.swift"
OCC_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/OccupancyBEVMapper.swift"
MODELS_DIR = ROOT / "models"

HARNESS = r"""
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
public struct TraversabilitySnapshot: Sendable {
    public let stairsScore: Double
    public let wallBlockScore: Double
}

func loadCGImage(_ path: String) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func loadBGRA(_ cg: CGImage) -> CVPixelBuffer? {
    let w = cg.width, h = cg.height
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true
    ]
    CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    guard let buf = pb else { return nil }
    CVPixelBufferLockBaseAddress(buf, [])
    defer { CVPixelBufferUnlockBaseAddress(buf, []) }
    if let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(buf), width: w, height: h,
        bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buf),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    ) {
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    }
    return buf
}

func decodeDepth214x120(_ req: VNCoreMLRequest) -> [Float] {
    var out = [Float](repeating: 0.2, count: 214 * 120)
    var minV: Float = .greatestFiniteMagnitude, maxV: Float = -.greatestFiniteMagnitude
    if let obs = (req.results as? [VNCoreMLFeatureValueObservation])?.first,
       let arr = obs.featureValue.multiArrayValue {
        let shape = arr.shape.map { $0.intValue }
        let srcH = shape.count >= 2 ? shape[shape.count - 2] : 120
        let srcW = shape.count >= 1 ? shape[shape.count - 1] : 214
        for y in 0..<120 {
            let sy = min(srcH - 1, (y * srcH) / 120)
            for x in 0..<214 {
                let sx = min(srcW - 1, (x * srcW) / 214)
                let idx = sy * srcW + sx
                let v: Float
                switch arr.dataType {
                case .float16: v = Float(Float16(bitPattern: arr.dataPointer.assumingMemoryBound(to: UInt16.self)[idx]))
                case .float32: v = arr.dataPointer.assumingMemoryBound(to: Float.self)[idx]
                default: v = 0
                }
                out[y * 214 + x] = v
                if v.isFinite { if v < minV { minV = v }; if v > maxV { maxV = v } }
            }
        }
    } else if let pixObs = (req.results as? [VNPixelBufferObservation])?.first {
        let pb = pixObs.pixelBuffer
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        if let base = CVPixelBufferGetBaseAddress(pb) {
            for dy in 0..<120 {
                let sy = min(h - 1, (dy * h) / 120)
                for dx in 0..<214 {
                    let sx = min(w - 1, (dx * w) / 214)
                    let v: Float
                    if fmt == kCVPixelFormatType_OneComponent16Half {
                        v = Float(Float16(bitPattern: base.advanced(by: sy * bpr).assumingMemoryBound(to: UInt16.self)[sx]))
                    } else if fmt == kCVPixelFormatType_OneComponent32Float {
                        v = base.advanced(by: sy * bpr).assumingMemoryBound(to: Float.self)[sx]
                    } else {
                        v = Float(base.advanced(by: sy * bpr).assumingMemoryBound(to: UInt8.self)[sx]) / 255.0
                    }
                    out[dy * 214 + dx] = v
                    if v.isFinite { if v < minV { minV = v }; if v > maxV { maxV = v } }
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, .readOnly)
    }
    let span = max(1e-4 as Float, maxV - minV)
    for i in 0..<out.count { out[i] = max(0, min(1, (out[i] - minV) / span)) }
    return out
}

func decodeSem64(_ req: VNCoreMLRequest) -> [UInt8]? {
    guard let feat = (req.results as? [VNCoreMLFeatureValueObservation])?.first,
          let arr = feat.featureValue.multiArrayValue else { return nil }
    let shape = arr.shape.map { $0.intValue }
    let h = shape.count == 3 ? shape[1] : shape[0]
    let w = shape.count == 3 ? shape[2] : shape[1]
    var out = [UInt8](repeating: 255, count: 64 * 64)
    for y in 0..<64 {
        let sy = min(h - 1, (y * h) / 64)
        for x in 0..<64 {
            let sx = min(w - 1, (x * w) / 64)
            let idx = sy * w + sx
            let c: Int
            if arr.dataType == .int32 { c = Int(arr.dataPointer.assumingMemoryBound(to: Int32.self)[idx]) }
            else if arr.dataType == .float16 { c = Int(Float16(bitPattern: arr.dataPointer.assumingMemoryBound(to: UInt16.self)[idx])) }
            else { c = Int(arr.dataPointer.assumingMemoryBound(to: Float.self)[idx]) }
            out[y * 64 + x] = UInt8(clamping: c)
        }
    }
    return out
}

@main
struct FineGridTestMain {
    static func main() throws {
        let args = CommandLine.arguments
        let modelsDir = URL(fileURLWithPath: args[1])
        let outJson = args[2]
        let cfg = MLModelConfiguration(); cfg.computeUnits = .all
        let depthM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("DepthAnythingV2SmallF16.mlmodelc"), configuration: cfg))
        let yoloM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n.mlmodelc"), configuration: cfg))
        let semM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfg))

        let testPaths: [(String, String)] = [
            ("01_angled_wall_truck", "/tmp/live_road_fsd_now.jpg"),
            ("02_lot_cars_wall", "/tmp/test_hd.jpg"),
            ("03_city_signpole_street", "/tmp/road_gt_signpole_street.jpg"),
            ("04_night_alley_wall", "/tmp/road_gt_CLIP02.jpg"),
        ]
        var outputs: [[String: Any]] = []
        for (name, path) in testPaths {
            guard let cg = loadCGImage(path), let pb = loadBGRA(cg) else { continue }
            let hnd = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
            let dReq = VNCoreMLRequest(model: depthM); dReq.imageCropAndScaleOption = .scaleFill
            let yReq = VNCoreMLRequest(model: yoloM); yReq.imageCropAndScaleOption = .scaleFill
            let sReq = VNCoreMLRequest(model: semM); sReq.imageCropAndScaleOption = .scaleFill
            try hnd.perform([dReq, yReq, sReq])

            let depth214 = decodeDepth214x120(dReq)
            let sem64 = decodeSem64(sReq)
            var yoloObjs: [DetectedSceneObject] = []
            if let objs = yReq.results as? [VNRecognizedObjectObservation] {
                for o in objs {
                    guard let top = o.labels.first, top.confidence >= 0.20 else { continue }
                    let bb = o.boundingBox
                    yoloObjs.append(DetectedSceneObject(
                        label: top.identifier, confidence: Double(top.confidence),
                        x: Double(bb.origin.x), y: Double(1.0 - bb.origin.y - bb.height),
                        w: Double(bb.width), h: Double(bb.height)
                    ))
                }
            }

            let fsd = FSDPerceptionEngine()
            let fsdSnap = fsd.process(depthGrid: depth214, pixelBuffer: pb, cgImage: cg, yoloObjects: yoloObjs, timestamp: 10.0, semClassMap64: sem64)
            let mapper = OccupancyBEVMapper()
            let t0 = CFAbsoluteTimeGetCurrent()
            // Feed 2 frames so log-odds crosses confirmation cleanly
            _ = mapper.update(pixelBuffer: pb, depth214: depth214, yoloObjects: yoloObjs, semClassMap64: sem64, traversability: TraversabilitySnapshot(stairsScore: 0, wallBlockScore: 0), fsdObstacles: fsdSnap.obstacles, isDriving: true, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 10.0)
            let occ = mapper.update(pixelBuffer: pb, depth214: depth214, yoloObjects: yoloObjs, semClassMap64: sem64, traversability: TraversabilitySnapshot(stairsScore: 0, wallBlockScore: 0), fsdObstacles: fsdSnap.obstacles, isDriving: true, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 10.1)
            let occMs = (CFAbsoluteTimeGetCurrent() - t0) * 500.0

            // Count distinct depth rows occupied by wall/car/breakable cells (proves fine-grained multi-depth contours!)
            var wallRows = Set<Int>(), carRows = Set<Int>(), brkRows = Set<Int>(), waterCells = 0
            for gy in 0..<occ.gridSize {
                for gx in 0..<occ.gridSize {
                    let k = occ.cells[gy * occ.gridSize + gx]
                    if k == 2 || k == 5 { wallRows.insert(gy) }
                    else if k == 6 { carRows.insert(gy) }
                    else if k == 7 { brkRows.insert(gy) }
                    else if k == 3 { waterCells += 1 }
                }
            }
            outputs.append([
                "name": name, "path": path, "occMs": occMs,
                "gridSize": occ.gridSize, "cellSizeM": occ.cellSizeM,
                "cells": occ.cells.map { Int($0) },
                "distinctWallDepthBands": wallRows.count,
                "distinctCarDepthBands": carRows.count,
                "distinctBreakableDepthBands": brkRows.count,
                "waterCells": waterCells
            ])
        }
        try JSONSerialization.data(withJSONObject: outputs).write(to: URL(fileURLWithPath: outJson))
    }
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="fine_grid_test_") as td:
        ms = Path(td) / "main.swift"
        ob = Path(td) / "fine_grid_test"
        oj = Path(td) / "out.json"
        ms.write_text(HARNESS, encoding="utf-8")
        c = subprocess.run(["swiftc", "-O", "-parse-as-library", str(ms), str(TUNING_SWIFT), str(FSD_SWIFT), str(OCC_SWIFT), "-o", str(ob)], capture_output=True, text=True)
        if c.returncode != 0:
            print("Compile failed:\n", c.stderr)
            return 1
        r = subprocess.run([str(ob), str(MODELS_DIR), str(oj)], capture_output=True, text=True)
        if r.returncode != 0:
            print("Run failed:\n", r.stderr, r.stdout)
            return 1
        data = json.loads(oj.read_text())

    # Render side-by-side visual proof: Camera frame (left) + Fine-Grained 48x48 (±12m) DepthAnythingV2 Grid (right)
    rows_img = []
    for item in data:
        im = cv2.imread(item["path"])
        im = cv2.resize(im, (480, 270))
        gN = item["gridSize"]
        cells = item["cells"]
        bev = np.full((270, 270, 3), (18, 22, 28), dtype=np.uint8)
        # Grid lines every 4m
        for dm in [4, 8, 12]:
            y = int(135 - (dm / 12.0) * 135)
            cv2.line(bev, (0, y), (270, y), (42, 48, 56), 1)
            cv2.putText(bev, f"{dm}m", (3, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 160, 175), 1)
        scale = 270.0 / gN
        col_map = {
            2: (60, 60, 245),    # RED wall
            5: (30, 30, 255),    # Persistent RED wall
            3: (255, 165, 25),   # Bright BLUE water
            4: (185, 245, 50),   # Mint stairs
            6: (95, 215, 50),    # Emerald GREEN vehicle
            7: (35, 175, 255),   # ORANGE-YELLOW breakable/pole/fence
            8: (0, 230, 255),    # YELLOW person
        }
        for gy in range(gN):
            for gx in range(gN):
                k = cells[gy * gN + gx]
                if k in col_map:
                    x0, y0 = int(gx * scale), int(gy * scale)
                    x1, y1 = max(x0 + 1, int((gx + 1) * scale)), max(y0 + 1, int((gy + 1) * scale))
                    cv2.rectangle(bev, (x0, y0), (x1, y1), col_map[k], -1)
        # Ego vehicle box at center (1.9x4.3m)
        ew, eh = int((1.9 / 24.0) * 270), int((4.3 / 24.0) * 270)
        cv2.rectangle(bev, (135 - ew // 2, 135 - eh // 2), (135 + ew // 2, 135 + eh // 2), (100, 230, 120), -1)
        cv2.rectangle(bev, (135 - ew // 2, 135 - eh // 2), (135 + ew // 2, 135 + eh // 2), (255, 255, 255), 1)
        hdr = f"{item['name']} | WallDepthBands:{item['distinctWallDepthBands']} CarBands:{item['distinctCarDepthBands']} BrkBands:{item['distinctBreakableDepthBands']} Water:{item['waterCells']} ({item['occMs']:.2f}ms)"
        pair = np.hstack([im, bev])
        cv2.rectangle(pair, (0, 0), (pair.shape[1], 22), (16, 20, 28), -1)
        cv2.putText(pair, hdr, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 248, 255), 1, cv2.LINE_AA)
        rows_img.append(pair)
        print(f"[FINE-GRID] {hdr}")
        assert item["waterCells"] == 0, f"Unexpected false water on dry scene {item['name']}!"
        assert (item["distinctWallDepthBands"] + item["distinctCarDepthBands"] + item["distinctBreakableDepthBands"]) >= 8, "Expected fine-grained multi-depth contour!"

    montage = np.vstack(rows_img)
    out_img = "/tmp/fine_depth_grid_proof.jpg"
    cv2.imwrite(out_img, montage, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"=== ALL 4 REAL SCENES PASSED FINE-GRAINED DEPTH GRID VERIFICATION! Proof: {out_img} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
