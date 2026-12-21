#!/usr/bin/env python3
"""
1944_1221 Parking Lot Walkthrough Exam (Zero Red-Cell Collision Test)
=====================================================================
Runs the EXACT production Swift BEV stack (`BEVTuningStore.swift` + `FSDPerceptionEngine.swift`
+ `OccupancyBEVMapper.swift`) with real CoreML ANE models (`DepthAnythingV2SmallF16`, `yolo26n`,
`yolo26n-sem-ade20k_fast64`) over the entire 42.74s walkthrough video:
  `datasets/20261221_194430_GTA6操作_停車場1944_1221/`

Exam Rule:
  "照著畫面走一遍，不能碰到任何你認為是紅色的格子"
  Checks every frame (10 Hz = 428 frames covering 0.00s..42.72s):
    1. BODY_RED_HIT       : Any RED obstacle cell (kind 2 or 5) inside ego walking body box
                            (dist in [-0.25m, +0.50m], lat in [-0.375m, +0.375m]).
    2. STEP_RED_WALKTHRU  : Player is actively walking forward (ly < -0.25 AND ground optical flow > 0.35)
                            while RED cells occupy immediate next-step corridor (dist in [0.50m, 1.00m], |lat| <= 0.375m).
    3. Also tracks FALSE_WATER (kind 3), WorldFlip%, ABA 3-frame oscillation%, OBB detections, and CPU ms.

Outputs:
  - Standard H.264 (`avc1`) 3-panel exam video: `logs/tuning_proofs/exam_1944_1221_walk_<tag>.mp4`
  - Exam keyframe & collision diagnostic montage: `logs/tuning_proofs/exam_1944_1221_walk_<tag>_strip.jpg`
  - JSON detailed report: `logs/tuning_proofs/exam_1944_1221_walk_<tag>.json`
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
DATASET_DIR = ROOT / "datasets/20261221_194430_GTA6操作_停車場1944_1221"
PROOFS_DIR = ROOT / "logs/tuning_proofs"
ARTIFACT_DIR = Path("/Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca")

TUNING_SWIFT = ROOT / "Sources/PS5GeminiAgent/Contracts/BEVTuningStore.swift"
FSD_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/FSDPerceptionEngine.swift"
OCC_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/OccupancyBEVMapper.swift"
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
struct ExamWalkMain {
    static func main() throws {
        let args = CommandLine.arguments
        let modelsDir = URL(fileURLWithPath: args[1])
        let manifestPath = args[2]
        let outJson = args[3]

        let cfg = MLModelConfiguration(); cfg.computeUnits = .all
        let depthM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("DepthAnythingV2SmallF16.mlmodelc"), configuration: cfg))
        let yoloM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n.mlmodelc"), configuration: cfg))
        let semM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfg))

        let manifestData = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
        let frames = (try JSONSerialization.jsonObject(with: manifestData) as? [[String: Any]]) ?? []
        let bevCfg = BEVTuningStore.shared.current

        let fsd = FSDPerceptionEngine()
        let mapper = OccupancyBEVMapper()
        var frOuts: [[String: Any]] = []
        var prevTs = -1.0

        for f in frames {
            guard let path = f["path"] as? String,
                  let cg = loadCGImage(path),
                  let pb = loadBGRA(cg) else { continue }
            let ts = (f["ts"] as? Double) ?? 0.0
            let dt = (prevTs >= 0.0) ? max(0.02, min(0.35, ts - prevTs)) : 0.10
            prevTs = ts
            let lx = (f["lx"] as? Double) ?? 0.0
            let ly = (f["ly"] as? Double) ?? 0.0
            let rx = (f["rx"] as? Double) ?? 0.0
            let moveMag = hypot(lx, ly)
            let moving = (ly < -0.20) || (moveMag > 0.25)
            let throttle = min(1.0, max(0.0, max(-ly, moveMag)))
            let stickDeltaYawDeg = abs(rx) > 0.08 ? (rx * bevCfg.rStickYawRateRadPerSec * dt * 180.0 / Double.pi) : 0.0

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
                    guard let top = o.labels.first, top.confidence >= 0.22 else { continue }
                    let bb = o.boundingBox
                    yoloObjs.append(DetectedSceneObject(
                        label: top.identifier, confidence: Double(top.confidence),
                        x: Double(bb.origin.x), y: Double(1.0 - bb.origin.y - bb.height),
                        w: Double(bb.width), h: Double(bb.height)
                    ))
                }
            }

            let fsdSnap = fsd.process(depthGrid: depth214, pixelBuffer: pb, cgImage: cg, yoloObjects: yoloObjs, timestamp: ts, semClassMap64: sem64, isDriving: false)
            let t0 = CFAbsoluteTimeGetCurrent()
            let occ = mapper.update(
                pixelBuffer: pb,
                depth214: depth214,
                yoloObjects: yoloObjs,
                semClassMap64: sem64,
                traversability: TraversabilitySnapshot(stairsScore: 0, wallBlockScore: 0),
                fsdObstacles: fsdSnap.obstacles,
                isDriving: false,
                movingForward: moving,
                throttleNorm: throttle,
                compassDeltaYawDeg: stickDeltaYawDeg,
                now: ts,
                moveLatNorm: lx
            )
            let occMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

            var sparse: [[Int]] = []
            sparse.reserveCapacity(256)
            var waterCells = 0, redCells = 0, carCells = 0, orangeCells = 0, purpleCells = 0
            for idx in 0..<occ.cells.count {
                let k = occ.cells[idx]
                if k != 0 {
                    sparse.append([idx, Int(k)])
                    if k == 3 { waterCells += 1 }
                    else if k == 2 || k == 5 { redCells += 1 }
                    else if k == 6 { carCells += 1 }
                    else if k == 7 { orangeCells += 1 }
                    else if k == 8 { purpleCells += 1 }
                }
            }
            frOuts.append([
                "frame": (f["frame"] as? Int) ?? 0,
                "path": path,
                "ts": ts,
                "lx": lx, "ly": ly, "rx": rx,
                "occMs": occMs,
                "gridSize": occ.gridSize,
                "cellSizeM": occ.cellSizeM,
                "voValid": occ.voValid,
                "voSpeedMps": occ.voSpeedMps,
                "egoYawDeg": occ.egoYawDeg,
                "worldFlipRate": occ.worldFlipRate,
                "worldOscRate": occ.worldOscRate,
                "worldOcc": occ.worldOccupiedSparse,
                "waterCells": waterCells,
                "redCells": redCells,
                "carCells": carCells,
                "orangeCells": orangeCells,
                "purpleCells": purpleCells,
                "objects": occ.objects.map { $0.toDictionary() },
                "sparse": sparse,
                "yoloBoxes": yoloObjs.map { ["l": $0.label, "c": $0.confidence, "x": $0.x, "y": $0.y, "w": $0.w, "h": $0.h] }
            ])
        }
        try JSONSerialization.data(withJSONObject: frOuts).write(to: URL(fileURLWithPath: outJson))
    }
}
"""


def compute_ground_flow(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    p_sm = cv2.resize(prev_gray, (240, 135))
    c_sm = cv2.resize(curr_gray, (240, 135))
    y0, y1 = int(135 * 0.62), int(135 * 0.92)
    x0, x1 = int(240 * 0.28), int(240 * 0.92)
    flow = cv2.calcOpticalFlowFarneback(p_sm[y0:y1, x0:x1], c_sm[y0:y1, x0:x1], None, 0.5, 2, 11, 2, 5, 1.1, 0)
    return float(np.percentile(flow[:, :, 1], 72))


def cell_to_ego_meters(r: int, c: int, gs: int, cs: float):
    # r=0 is farthest forward, r=gs-1 is farthest back; center is gs/2
    # OccupancyBEVMapper uses half = gs/2; ego at (half, half)
    # Wait: let's match OccupancyBEVMapper exact grid indexing:
    # local row r: distM = (half - 0.5 - r) * cs? Wait: let's check exact convention:
    # In OccupancyBEVMapper: col = Int(floor(lat / cs)) + half, row = half - 1 - Int(floor(dist / cs))
    # So dist center of row r is (half - 0.5 - r) * cs, lat center of col c is (c - half + 0.5) * cs.
    half = gs // 2
    dist_m = (half - 0.5 - r) * cs
    lat_m = (c - half + 0.5) * cs
    return dist_m, lat_m


KIND_COLORS_BGR = {
    1: (22, 27, 35),     # Confirmed walkable road (subtle blank-like dark slate)
    2: (45, 45, 245),    # Red obstacle
    5: (30, 30, 220),    # Immovable red wall/building
    3: (245, 195, 50),   # Water (bright blue)
    6: (61, 112, 168),   # Car (brown, matching PS5 AI Studio App)
    7: (40, 175, 250),   # Breakable obstacle (orange)
    8: (235, 105, 215),  # Pedestrian/police (magenta)
}


def render_exam_frame(fr: dict, stats: dict, traj_xy: list, hit_xy: list) -> np.ndarray:
    """
    16:9 Full-Screen Parking-Lot Blueprint Layout (1600 x 900) — Grid & Lot Map First!
      - Left  (780 x 900): Giant crisp 25cm Local Ego-Up BEV Grid (+-3.5m, 26px/cell) with rotated rigid OBBs
      - Top-R (820 x 360): Native 640x360 Game Camera + Right Telemetry Badge (180x360)
      - Bot-R (820 x 540): Large HD World Parking-Lot Map (+-12m, 480x480 crisp grid + rotated car boxes + path) + Exam Scorecard
    """
    body_red = fr["bodyRedHits"] > 0
    body_car = fr["bodyCarHits"] > 0
    step_hit = fr["stepRedWalkthru"]
    is_fail = body_red or body_car or step_hit

    # ---- LEFT HERO PANEL (780 x 900): GIANT 25cm LOCAL BEV GRID ----
    bev_w, bev_h = 780, 900
    bev = np.full((bev_h, bev_w, 3), (14, 18, 24), dtype=np.uint8)

    cv2.rectangle(bev, (0, 0), (bev_w, 42), (10, 14, 20), -1)
    if body_red:
        st_txt = f"RED WALL HIT! ({fr['bodyRedHits']} cells)"
        st_col = (60, 60, 255)
    elif body_car:
        st_txt = f"CAR BODY WALKTHRU! ({fr['bodyCarHits']} brown cells)"
        st_col = (40, 145, 255)
    elif step_hit:
        st_txt = f"NEXT-STEP RED ({fr['stepRedCells']} ahead)"
        st_col = (40, 175, 255)
    else:
        st_txt = "CLEAR - 0 RED / 0 CAR HIT"
        st_col = (75, 235, 115)
    cv2.putText(bev, f"LOCAL 25cm BEV (+-3.5m) | t={fr['ts']:5.2f}s | {st_txt}", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, st_col, 2, cv2.LINE_AA)

    gs = int(fr["gridSize"])
    cs = float(fr["cellSizeM"])
    half = gs // 2
    show_r = 14
    px_per_cell = 26  # 28 * 26 = 728px
    cx, cy = bev_w // 2, 464

    g_min_x = cx - show_r * px_per_cell
    g_max_x = cx + show_r * px_per_cell
    g_min_y = cy - show_r * px_per_cell
    g_max_y = cy + show_r * px_per_cell
    for gi in range(-show_r, show_r + 1):
        is_meter = (gi % 4 == 0)
        col_g = (48, 56, 68) if is_meter else (24, 29, 38)
        th = 2 if gi == 0 else 1
        x = cx + gi * px_per_cell
        y = cy + gi * px_per_cell
        cv2.line(bev, (x, g_min_y), (x, g_max_y), col_g, th)
        cv2.line(bev, (g_min_x, y), (g_max_x, y), col_g, th)
        if is_meter and gi != 0:
            m_val = gi // 4
            cv2.putText(bev, f"{m_val:+d}m", (x - 14, g_max_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (135, 150, 170), 1, cv2.LINE_AA)

    for m in (1, 2, 3):
        rad = int(round((m / cs) * px_per_cell))
        cv2.circle(bev, (cx, cy), rad, (54, 66, 82), 1, cv2.LINE_AA)
        cv2.putText(bev, f"{m}m", (cx + 5, cy - rad + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 168, 190), 1, cv2.LINE_AA)

    body_hit_coords = set(tuple(p) for p in fr["bodyHitCoords"])
    car_hit_coords = set(tuple(p) for p in fr["carHitCoords"])
    step_hit_coords = set(tuple(p) for p in fr["stepHitCoords"])
    for idx, k in fr["sparse"]:
        r = idx // gs
        c = idx % gs
        dc = c - half
        dr = r - half
        if abs(dc) > show_r or abs(dr) > show_r:
            continue
        x1 = cx + dc * px_per_cell
        y1 = cy + dr * px_per_cell
        color = KIND_COLORS_BGR.get(k, (100, 100, 100))
        cv2.rectangle(bev, (x1 + 2, y1 + 2), (x1 + px_per_cell - 2, y1 + px_per_cell - 2), color, -1)
        if (r, c) in body_hit_coords:
            cv2.rectangle(bev, (x1, y1), (x1 + px_per_cell, y1 + px_per_cell), (255, 255, 255), 3)
        elif (r, c) in car_hit_coords:
            cv2.rectangle(bev, (x1, y1), (x1 + px_per_cell, y1 + px_per_cell), (0, 215, 255), 3)
        elif (r, c) in step_hit_coords:
            cv2.rectangle(bev, (x1, y1), (x1 + px_per_cell, y1 + px_per_cell), (0, 235, 255), 2)

    # Draw properly ROTATED structured rigid OBB footprints!
    ppm_local = px_per_cell / cs
    for o in fr.get("objects") or []:
        lat = float(o.get("centerLatM", 0.0))
        dist = float(o.get("centerDistM", 0.0))
        ol = float(o.get("lengthM", 0.5))
        ow = float(o.get("widthM", 0.5))
        if abs(lat) > 4.8 or abs(dist) > 4.8:
            continue
        yr = math.radians(float(o.get("yawDeg", 0.0)))
        hl, hw = ol * 0.5 * ppm_local, ow * 0.5 * ppm_local
        ux, uy = math.sin(yr), -math.cos(yr)
        vx, vy = math.cos(yr), math.sin(yr)
        ocx = cx + lat * ppm_local
        ocy = cy - dist * ppm_local
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        cat = str(o.get("category", "")).upper()
        is_veh_obb = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        bcol = (135, 195, 245) if is_veh_obb else (120, 120, 255)
        cv2.polylines(bev, [pts], True, bcol, 2, cv2.LINE_AA)
        lx_txt = max(g_min_x + 4, min(g_max_x - 120, int(ocx) - 42))
        ly_txt = max(58, min(g_max_y - 10, int(ocy) - 4))
        cv2.putText(bev, f"{cat} {ol:.1f}x{ow:.1f}m", (lx_txt, ly_txt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 248, 255), 1, cv2.LINE_AA)

    # Next-Step Lookahead Corridor & Ego Body Collision Box
    nx1 = int(round(cx - (0.375 / cs) * px_per_cell))
    nx2 = int(round(cx + (0.375 / cs) * px_per_cell))
    ny1 = int(round(cy - (1.00 / cs) * px_per_cell))
    ny2 = int(round(cy - (0.50 / cs) * px_per_cell))
    cv2.rectangle(bev, (nx1, ny1), (nx2, ny2), (0, 225, 255) if step_hit else (85, 165, 195), 2)

    bx1 = int(round(cx - (0.375 / cs) * px_per_cell))
    bx2 = int(round(cx + (0.375 / cs) * px_per_cell))
    by1 = int(round(cy - (0.50 / cs) * px_per_cell))
    by2 = int(round(cy + (0.25 / cs) * px_per_cell))
    cv2.rectangle(bev, (bx1, by1), (bx2, by2), (60, 60, 255) if (body_red or body_car) else (80, 255, 130), 3)

    pts_ego = np.array([[cx, cy - 14], [cx - 10, cy + 10], [cx, cy + 4], [cx + 10, cy + 10]], np.int32)
    cv2.fillPoly(bev, [pts_ego], (255, 255, 255))

    cv2.rectangle(bev, (0, 868), (bev_w, 900), (10, 14, 20), -1)
    cv2.putText(bev, "RED=Wall  BROWN=RigidCar  ORG=Prop  BLU=Water  BLANK=Road",
                (14, 889), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 225, 240), 1, cv2.LINE_AA)
    if is_fail:
        cv2.rectangle(bev, (0, 0), (bev_w - 1, bev_h - 1), (45, 45, 255), 5)

    # ---- RIGHT COLUMN (820 x 900) ----
    # Top-Right (820 x 360): Native 640x360 Camera + 180x360 Live Status Strip
    cam_w, cam_h = 640, 360
    img = cv2.imread(fr["path"])
    img = cv2.resize(img, (cam_w, cam_h))
    for b in fr.get("yoloBoxes") or []:
        x1, y1 = int(b["x"] * cam_w), int(b["y"] * cam_h)
        x2, y2 = int((b["x"] + b["w"]) * cam_w), int((b["y"] + b["h"]) * cam_h)
        is_car = b["l"] in ("car", "truck", "bus", "motorcycle")
        col = (115, 175, 235) if is_car else (225, 210, 95)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{b['l']} {b['c']:.2f}", (x1 + 2, max(15, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (cam_w, 26), (10, 14, 20), -1)
    cv2.putText(img, f"CAMERA 1944_1221 | LY:{fr['ly']:+.2f} LX:{fr['lx']:+.2f} RX:{fr['rx']:+.2f} | Flow:{fr['flowFwd']:+.2f}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 242, 255), 1, cv2.LINE_AA)

    side_top = np.full((cam_h, 180, 3), (12, 16, 22), dtype=np.uint8)
    cv2.line(side_top, (0, 0), (0, cam_h), (48, 60, 76), 1)
    verdict = "PASSING" if (stats["bodyHitFrames"] == 0 and stats["carHitFrames"] == 0 and stats["stepHitFrames"] == 0 and stats["purpleFrames"] == 0) else "CHECK!"
    vcol = (75, 240, 120) if verdict == "PASSING" else (60, 80, 255)
    cv2.putText(side_top, "PARKING LOT", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (185, 210, 235), 1, cv2.LINE_AA)
    cv2.putText(side_top, verdict, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, vcol, 2, cv2.LINE_AA)
    s_lines = [
        (f"t = {fr['ts']:4.1f}s", (225, 235, 248)),
        (f"Yaw: {fr['egoYawDeg']:+5.1f}d", (195, 218, 240)),
        (f"RedHit : {stats['bodyHitFrames']}", (75, 240, 120) if stats["bodyHitFrames"] == 0 else (60, 60, 255)),
        (f"CarHit : {stats['carHitFrames']}", (75, 240, 120) if stats["carHitFrames"] == 0 else (40, 155, 255)),
        (f"StepRed: {stats['stepHitFrames']}", (75, 240, 120) if stats["stepHitFrames"] == 0 else (40, 175, 255)),
        (f"Purple : {stats['purpleFrames']}", (75, 240, 120) if stats["purpleFrames"] == 0 else (235, 105, 215)),
        (f"Water  : {stats['waterFrames']}", (75, 240, 120) if stats["waterFrames"] == 0 else (245, 195, 50)),
        (f"Cars   : {fr['rigidCarCount']}", (135, 195, 245)),
        (f"Flip   : {stats['avgFlipPct']:4.1f}%", (195, 215, 235)),
        (f"3fOsc  : {stats['avgOscPct']:4.2f}%", (195, 215, 235)),
        (f"CPU    : {stats['avgMs']:4.2f}ms", (195, 215, 235)),
    ]
    for i, (txt, col) in enumerate(s_lines):
        cv2.putText(side_top, txt, (14, 96 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    top_right = np.hstack([img, side_top])

    # Bottom-Right (820 x 540): HUGE HD PARKING-LOT WORLD BLUEPRINT (480x480!)
    bot_w, bot_h = 820, 540
    bot = np.full((bot_h, bot_w, 3), (12, 16, 22), dtype=np.uint8)
    cv2.line(bot, (0, 0), (bot_w, 0), (52, 64, 80), 2)
    cv2.putText(bot, "WORLD PARKING-LOT BIRD'S-EYE BLUEPRINT (+-12m, North-Locked Rigid Cars)", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 238, 252), 1, cv2.LINE_AA)

    # 96x96 @ 5px/cell = 480x480 HD world map!
    wx0, wy0 = 16, 42
    wpx = 5
    map_sz = 96 * wpx
    cv2.rectangle(bot, (wx0, wy0), (wx0 + map_sz, wy0 + map_sz), (18, 22, 30), -1)
    # 2m world grid lines (every 8 cells)
    for g in range(0, 97, 8):
        col_l = (40, 48, 60) if g == 48 else (26, 32, 42)
        cv2.line(bot, (wx0 + g * wpx, wy0), (wx0 + g * wpx, wy0 + map_sz), col_l, 1)
        cv2.line(bot, (wx0, wy0 + g * wpx), (wx0 + map_sz, wy0 + g * wpx), col_l, 1)

    for item in fr.get("worldOcc") or []:
        if isinstance(item, list) and len(item) >= 3:
            wc, wr, wk = int(item[0]), int(item[1]), int(item[2])
        else:
            continue
        if 0 <= wc < 96 and 0 <= wr < 96:
            col = KIND_COLORS_BGR.get(wk, (90, 90, 90))
            cv2.rectangle(bot, (wx0 + wc * wpx, wy0 + wr * wpx),
                          (wx0 + (wc + 1) * wpx - 1, wy0 + (wr + 1) * wpx - 1), col, -1)

    # Overlay crisp rotated rigid car outlines in world frame!
    wcx, wcy = wx0 + 48 * wpx, wy0 + 48 * wpx
    w_ppm = wpx / cs
    yaw_ego_rad = math.radians(float(fr["egoYawDeg"]))
    for o in fr.get("objects") or []:
        cat = str(o.get("category", "")).upper()
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        if not is_veh:
            continue
        owx, owy = float(o.get("worldX", 0.0)), float(o.get("worldY", 0.0))
        if abs(owx) > 11.8 or abs(owy) > 11.8:
            continue
        ol, ow = float(o.get("lengthM", 4.35)), float(o.get("widthM", 1.85))
        w_ang = math.radians(float(o.get("yawDeg", 0.0))) + yaw_ego_rad
        hl, hw = ol * 0.5 * w_ppm, ow * 0.5 * w_ppm
        ux, uy = math.sin(w_ang), -math.cos(w_ang)
        vx, vy = math.cos(w_ang), math.sin(w_ang)
        ocx = wcx + owx * w_ppm
        ocy = wcy - owy * w_ppm
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        cv2.polylines(bot, [pts], True, (150, 210, 255), 1, cv2.LINE_AA)

    # Walked trajectory (bright green)
    if len(traj_xy) >= 2:
        cur_x, cur_y = traj_xy[-1]
        for i in range(1, len(traj_xy)):
            x0, y0 = traj_xy[i - 1]
            x1, y1 = traj_xy[i]
            px0 = int(round(wcx + ((x0 - cur_x) / cs) * wpx))
            py0 = int(round(wcy - ((y0 - cur_y) / cs) * wpx))
            px1 = int(round(wcx + ((x1 - cur_x) / cs) * wpx))
            py1 = int(round(wcy - ((y1 - cur_y) / cs) * wpx))
            if wx0 <= px0 < wx0 + map_sz and wy0 <= py0 < wy0 + map_sz and wx0 <= px1 < wx0 + map_sz and wy0 <= py1 < wy0 + map_sz:
                cv2.line(bot, (px0, py0), (px1, py1), (80, 255, 130), 2, cv2.LINE_AA)
        for hx, hy in hit_xy:
            px = int(round(wcx + ((hx - cur_x) / cs) * wpx))
            py = int(round(wcy - ((hy - cur_y) / cs) * wpx))
            if wx0 <= px < wx0 + map_sz and wy0 <= py < wy0 + map_sz:
                cv2.drawMarker(bot, (px, py), (50, 50, 255), cv2.MARKER_TILTED_CROSS, 11, 2)

    # Camera heading arrow & FOV cone on world map
    for ed in (-34.0, 34.0):
        er = yaw_ego_rad + math.radians(ed)
        cv2.line(bot, (wcx, wcy), (int(wcx + math.sin(er) * 7.5 * w_ppm), int(wcy - math.cos(er) * 7.5 * w_ppm)), (55, 85, 105), 1, cv2.LINE_AA)
    ax = int(round(wcx + math.sin(yaw_ego_rad) * 20))
    ay = int(round(wcy - math.cos(yaw_ego_rad) * 20))
    cv2.circle(bot, (wcx, wcy), 6, (80, 255, 130), -1)
    cv2.arrowedLine(bot, (wcx, wcy), (ax, ay), (255, 255, 255), 2, tipLength=0.4)
    cv2.rectangle(bot, (wx0, wy0), (wx0 + map_sz, wy0 + map_sz), (68, 82, 98), 1)

    # Right-side Parking Lot Object List & Stability Card (x=512..810)
    tx = 514
    cv2.putText(bot, "DETECTED RIGID CARS", (tx, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (175, 205, 230), 1, cv2.LINE_AA)
    cv2.line(bot, (tx, 74), (bot_w - 14, 74), (48, 58, 72), 1)
    vehs = [o for o in (fr.get("objects") or []) if str(o.get("category", "")).upper() in ("CAR", "VAN", "TRUCK", "MOTO")]
    vehs.sort(key=lambda o: math.hypot(float(o.get("centerLatM", 0)), float(o.get("centerDistM", 0))))
    for k_i, o in enumerate(vehs[:12]):
        cat = str(o.get("category", "CAR")).upper()
        ol, ow = float(o.get("lengthM", 0)), float(o.get("widthM", 0))
        d_m = math.hypot(float(o.get("centerLatM", 0)), float(o.get("centerDistM", 0)))
        oid = int(o.get("id", 0)) - 10000
        lck = "LOCK" if o.get("isLocked") else "NEW "
        col_v = (135, 195, 245) if o.get("isLocked") else (160, 175, 190)
        cv2.putText(bot, f"#{oid:<2d} {cat:<5s} {ol:.1f}x{ow:.1f}m {d_m:4.1f}m [{lck}]",
                    (tx, 100 + k_i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_v, 1, cv2.LINE_AA)

    cv2.line(bot, (tx, 412), (bot_w - 14, 412), (48, 58, 72), 1)
    cv2.putText(bot, "LOT GEOMETRY AUDIT:", (tx, 438), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 210, 230), 1, cv2.LINE_AA)
    cv2.putText(bot, f"Car Size Std : {stats['carSizeStdCm']:4.1f} cm", (tx, 464), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 240, 130), 1, cv2.LINE_AA)
    cv2.putText(bot, f"Zero Red/Car : {stats['bodyHitFrames']} / {stats['carHitFrames']}", (tx, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (90, 240, 130) if (stats["bodyHitFrames"] == 0 and stats["carHitFrames"] == 0) else (60, 80, 255), 1, cv2.LINE_AA)
    cv2.putText(bot, f"Zero Purple  : {stats['purpleFrames']} frames", (tx, 516), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (90, 240, 130) if stats["purpleFrames"] == 0 else (235, 105, 215), 1, cv2.LINE_AA)

    right_col = np.vstack([top_right, bot])
    return np.hstack([bev, right_col])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run1"
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 5  # 50fps / 5 = 10 Hz (428 frames)

    PROOFS_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = PROOFS_DIR / f"exam_1944_1221_walk_{tag}.mp4"
    out_strip = PROOFS_DIR / f"exam_1944_1221_walk_{tag}_strip.jpg"
    out_json = PROOFS_DIR / f"exam_1944_1221_walk_{tag}.json"

    actions_path = DATASET_DIR / "actions.jsonl"
    video_path = DATASET_DIR / "frames.mp4"
    action_rows = [json.loads(l) for l in actions_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    with tempfile.TemporaryDirectory(prefix="exam_1944_") as td:
        td_path = Path(td)
        ms = td_path / "main.swift"
        ob = td_path / "exam_walk_eval"
        mf = td_path / "manifest.json"
        oj = td_path / "out.json"

        t0 = time.time()
        ms.write_text(SWIFT_HARNESS, encoding="utf-8")
        cmd = ["swiftc", "-O", "-parse-as-library", str(ms), str(TUNING_SWIFT), str(FSD_SWIFT), str(OCC_SWIFT), "-o", str(ob)]
        c = subprocess.run(cmd, capture_output=True, text=True)
        if c.returncode != 0:
            print(f"❌ Swift compile failed:\n{c.stderr}")
            return 1
        print(f"✅ Compiled Production Swift BEV Exam Runner in {time.time() - t0:.2f}s")

        # Extract strided frames from frames.mp4
        cap = cv2.VideoCapture(str(video_path))
        manifest = []
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % stride == 0 and idx < len(action_rows):
                ar = action_rows[idx]
                act = ar["action"]
                p = td_path / f"f_{idx:05d}.jpg"
                cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                manifest.append({
                    "frame": idx,
                    "path": str(p),
                    "ts": float(ar["timestampSec"]),
                    "lx": float(act[0]),
                    "ly": float(act[1]),
                    "rx": float(act[2]),
                })
            idx += 1
        cap.release()
        print(f"📦 Extracted {len(manifest)} frames (@ {50.0/stride:.1f} Hz) covering 0.00s..{manifest[-1]['ts']:.2f}s")

        mf.write_text(json.dumps(manifest), encoding="utf-8")
        t_run = time.time()
        r = subprocess.run([str(ob), str(MODELS_DIR), str(mf), str(oj)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"❌ CoreML/BEV Eval failed:\n{r.stderr}\n{r.stdout}")
            return 1
        print(f"✅ Evaluated {len(manifest)} frames with CoreML ANE + Production BEV in {time.time() - t_run:.2f}s")

        frames = json.loads(oj.read_text(encoding="utf-8"))

        # Compute optical flow + strict RED & BROWN-CAR collision + PURPLE audit per frame
        prev_gray = None
        body_hit_frames = 0
        car_hit_frames = 0
        step_hit_frames = 0
        water_frames = 0
        purple_frames = 0
        body_hit_events = []
        car_hit_events = []
        step_hit_events = []
        car_dims_by_id = {}

        w_occ_sets = []
        aba_rates = []
        flips = []
        ms_list = []

        wx, wy = 0.0, 0.0
        traj_xy = [(0.0, 0.0)]
        hit_xy = []
        prev_ts = frames[0]["ts"] if frames else 0.0

        for i, fr in enumerate(frames):
            img_g = cv2.imread(fr["path"], cv2.IMREAD_GRAYSCALE)
            flow_fwd = compute_ground_flow(prev_gray, img_g) if prev_gray is not None else 0.0
            prev_gray = img_g
            fr["flowFwd"] = flow_fwd

            gs = int(fr["gridSize"])
            cs = float(fr["cellSizeM"])
            body_hits = []
            car_hits = []
            step_hits = []
            for cell_idx, k in fr["sparse"]:
                rr = cell_idx // gs
                cc = cell_idx % gs
                dist_m, lat_m = cell_to_ego_meters(rr, cc, gs, cs)
                if k in (2, 5):
                    if -0.25 <= dist_m <= 0.50 and abs(lat_m) <= 0.375:
                        body_hits.append([rr, cc])
                    elif 0.50 < dist_m <= 1.00 and abs(lat_m) <= 0.375:
                        step_hits.append([rr, cc])
                elif k == 6:
                    # Ego body MUST NOT walk through brown rigid cars either!
                    if -0.25 <= dist_m <= 0.375 and abs(lat_m) <= 0.375:
                        car_hits.append([rr, cc])

            fr["bodyRedHits"] = len(body_hits)
            fr["bodyHitCoords"] = body_hits
            fr["bodyCarHits"] = len(car_hits)
            fr["carHitCoords"] = car_hits
            fr["stepRedCells"] = len(step_hits)
            fr["stepHitCoords"] = step_hits

            veh_objs = [o for o in (fr.get("objects") or []) if str(o.get("category", "")).upper() in ("CAR", "VAN", "TRUCK", "MOTO")]
            fr["rigidCarCount"] = len(veh_objs)
            for o in veh_objs:
                car_dims_by_id.setdefault(o["id"], []).append((float(o["lengthM"]), float(o["widthM"])))

            walking_now = (fr["ly"] < -0.25) and (flow_fwd > 0.35)
            step_walkthru = walking_now and (len(step_hits) >= 1)
            fr["stepRedWalkthru"] = step_walkthru

            if len(body_hits) > 0:
                body_hit_frames += 1
                body_hit_events.append({"idx": i, "frame": fr["frame"], "ts": round(fr["ts"], 2), "cells": len(body_hits)})
            if len(car_hits) > 0:
                car_hit_frames += 1
                car_hit_events.append({"idx": i, "frame": fr["frame"], "ts": round(fr["ts"], 2), "cells": len(car_hits)})
            if step_walkthru:
                step_hit_frames += 1
                step_hit_events.append({"idx": i, "frame": fr["frame"], "ts": round(fr["ts"], 2), "cells": len(step_hits)})
            if int(fr["waterCells"]) > 0:
                water_frames += 1
            if int(fr.get("purpleCells", 0)) > 0:
                purple_frames += 1

            wset = set((int(x[0]), int(x[1])) for x in (fr.get("worldOcc") or []) if isinstance(x, list) and len(x) >= 2)
            w_occ_sets.append(wset)
            if len(w_occ_sets) >= 3:
                s0, s1, s2 = w_occ_sets[-3], w_occ_sets[-2], w_occ_sets[-1]
                union = s0 | s1 | s2
                if union:
                    aba = ((s0 & s2) - s1) | (s1 - (s0 | s2))
                    aba_rates.append(len(aba) / len(union) * 100.0)
                else:
                    aba_rates.append(0.0)
            flips.append(float(fr["worldFlipRate"]) * 100.0)
            ms_list.append(float(fr["occMs"]))

            # Integrate 2D camera-relative walked trajectory for visualization
            dt = max(0.0, fr["ts"] - prev_ts)
            prev_ts = fr["ts"]
            spd = max(0.0, float(fr["voSpeedMps"]))
            raw_fwd = max(0.0, -fr["ly"])
            raw_lat = fr["lx"]
            dmag = math.hypot(raw_lat, raw_fwd)
            if spd > 0.05 and dmag > 0.12:
                df = raw_fwd / dmag
                dl = raw_lat / dmag
                yaw_rad = math.radians(float(fr["egoYawDeg"]))
                wx += (df * math.sin(yaw_rad) + dl * math.cos(yaw_rad)) * spd * dt
                wy += (df * math.cos(yaw_rad) - dl * math.sin(yaw_rad)) * spd * dt
            traj_xy.append((wx, wy))
            if len(body_hits) > 0 or len(car_hits) > 0 or step_walkthru:
                hit_xy.append((wx, wy))

        car_dim_stds = []
        for vals in car_dims_by_id.values():
            if len(vals) >= 4:
                car_dim_stds.append(0.5 * (float(np.std([v[0] for v in vals])) + float(np.std([v[1] for v in vals]))))
        car_size_std_cm = round(float(np.mean(car_dim_stds)) * 100.0, 1) if car_dim_stds else 0.0

        # Render 16:9 Full-Screen H.264 (avc1) Exam Video (1600 x 900, Grid + HD Parking Lot Map!)
        fps_out = 50.0 / stride
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), fps_out, (1600, 900))
        running_body = 0
        running_car = 0
        running_step = 0
        running_water = 0
        running_purple = 0
        rendered_samples = []
        fail_samples = []

        for i, fr in enumerate(frames):
            if fr["bodyRedHits"] > 0: running_body += 1
            if fr["bodyCarHits"] > 0: running_car += 1
            if fr["stepRedWalkthru"]: running_step += 1
            if int(fr["waterCells"]) > 0: running_water += 1
            if int(fr.get("purpleCells", 0)) > 0: running_purple += 1
            st = {
                "curIdx": i,
                "totalFrames": len(frames),
                "bodyHitFrames": running_body,
                "carHitFrames": running_car,
                "stepHitFrames": running_step,
                "waterFrames": running_water,
                "purpleFrames": running_purple,
                "carSizeStdCm": car_size_std_cm,
                "avgFlipPct": float(np.mean(flips[: i + 1])),
                "avgOscPct": float(np.mean(aba_rates[: max(1, i - 1)])) if aba_rates else 0.0,
                "avgMs": float(np.mean(ms_list[: i + 1])),
            }
            rf = render_exam_frame(fr, st, traj_xy[: i + 2], hit_xy[: running_body + running_car + running_step])
            vw.write(rf)

            if i in (int(len(frames) * 0.15), int(len(frames) * 0.45), int(len(frames) * 0.72), int(len(frames) * 0.96)):
                rendered_samples.append(rf)
            if (fr["bodyRedHits"] > 0 or fr["bodyCarHits"] > 0 or fr["stepRedWalkthru"]) and len(fail_samples) < 4:
                if not fail_samples or (i - fail_samples[-1][0]) >= 12:
                    fail_samples.append((i, rf))
        vw.release()

        strip_frames = [f[1] for f in fail_samples] if fail_samples else rendered_samples
        if strip_frames:
            tiles = [cv2.resize(k, (800, 450)) for k in strip_frames[:4]]
            while len(tiles) < 4:
                tiles.append(rendered_samples[-1] if rendered_samples else np.zeros((450, 800, 3), dtype=np.uint8))
                tiles[-1] = cv2.resize(tiles[-1], (800, 450))
            montage = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
            cv2.imwrite(str(out_strip), montage, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if ARTIFACT_DIR.exists():
            shutil.copy2(out_mp4, ARTIFACT_DIR / out_mp4.name)
            if out_strip.exists():
                shutil.copy2(out_strip, ARTIFACT_DIR / out_strip.name)

        n = len(frames)
        report = {
            "exam": "1944_1221_GTA6_ParkingLot_Blueprint",
            "tag": tag,
            "framesEvaluated": n,
            "durationSec": round(frames[-1]["ts"], 2) if frames else 0.0,
            "passed": (body_hit_frames == 0 and car_hit_frames == 0 and step_hit_frames == 0 and water_frames == 0 and purple_frames == 0),
            "bodyRedHitFrames": body_hit_frames,
            "bodyCarHitFrames": car_hit_frames,
            "stepRedWalkthruFrames": step_hit_frames,
            "falseWaterFrames": water_frames,
            "falsePurpleFrames": purple_frames,
            "carSizeStdCm": car_size_std_cm,
            "uniqueRigidCarsTracked": len(car_dims_by_id),
            "avgWorldFlipPct": round(float(np.mean(flips[2:])) if len(flips) > 2 else 0.0, 2),
            "avgAbaOscPct": round(float(np.mean(aba_rates)) if aba_rates else 0.0, 2),
            "avgOccMs": round(float(np.mean(ms_list)), 2),
            "bodyHitEventsSample": body_hit_events[:15],
            "carHitEventsSample": car_hit_events[:15],
            "stepHitEventsSample": step_hit_events[:15],
            "video": str(out_mp4),
            "strip": str(out_strip),
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\n" + "=" * 76)
        print(f"  PARKING-LOT EXAM [1944_1221 / {tag}]: {'✅ PASS (0 RED / 0 CAR / 0 PURPLE!)' if report['passed'] else '❌ FAIL'}")
        print("=" * 76)
        print(f"  Evaluated Frames       : {n} frames ({report['durationSec']}s @ {fps_out:.1f}Hz)")
        print(f"  Body RED Collisions    : {body_hit_frames} frames")
        print(f"  Body BROWN-CAR Hits    : {car_hit_frames} frames")
        print(f"  Next-Step RED Walkthru : {step_hit_frames} frames")
        print(f"  False Purple / Water   : {purple_frames} / {water_frames} frames")
        print(f"  Rigid Car Size Std     : {car_size_std_cm:.1f} cm ({len(car_dims_by_id)} rigid cars tracked)")
        print(f"  Avg WorldFlip / ABA Osc: {report['avgWorldFlipPct']}% / {report['avgAbaOscPct']}%")
        print(f"  Avg BEV CPU Latency    : {report['avgOccMs']} ms")
        print(f"  H.264 16:9 Video       : {out_mp4}")
        print(f"  HTTP Stream            : http://127.0.0.1:8766/api/proof/{out_mp4.name}")
        if body_hit_events:
            print("  Body RED hits:", body_hit_events[:8])
        if car_hit_events:
            print("  Body CAR hits:", car_hit_events[:8])
        if step_hit_events:
            print("  Step RED hits:", step_hit_events[:8])
        return 0


if __name__ == "__main__":
    sys.exit(main())
