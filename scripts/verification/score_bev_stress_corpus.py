#!/usr/bin/env python3
"""
BEV Physical-Reality Stress Test Scorer & Offline Tuning Evaluator!

Compiles the real production Swift BEV pipeline (`BEVTuningStore.swift` + `FSDPerceptionEngine.swift`
+ `OccupancyBEVMapper.swift`) in ~14s via `swiftc -O`, evaluates every scenario in `datasets/bev_stress_corpus/`,
and applies strict physical-reality penalties based on fixed video trajectories + independent optical-flow ground truth:

  1. FALSE WALL PENALTY     : Marked immovable RED wall (kind 2/5) ahead, yet player/car smoothly walked/drove right through it!
  2. MISSED BLOCK PENALTY   : Marked BLANK walkable ahead, yet player/car pushed forward & physically stalled (blocked by obstacle)!
  3. FALSE / MISSED WATER   : Marked WATER (kind 3) on dry land (zero tolerance!), or missed real harbor water!
  4. HIGH-FREQ JITTER       : World-grid A->B->A 3-frame oscillation rate + excessive cell flip rate (strictest on 360° spin)!
  5. LOOP & OBB STABILITY   : 360° loop-closure angle/IoU + structured building/car OBB dimension stability + real-time <2ms CPU!

Outputs:
  - Per-scenario 3-panel scored proof MP4s in `logs/tuning_proofs/bev_stress_proofs/`
  - Summary visual scorecard montage: `/tmp/bev_stress_scorecard.jpg`
  - Machine-readable JSON report: `logs/tuning_proofs/bev_stress_report.json`
"""
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
CORPUS_DIR = ROOT / "datasets/bev_stress_corpus"
PROOFS_DIR = ROOT / "logs/tuning_proofs/bev_stress_proofs"
REPORT_JSON = ROOT / "logs/tuning_proofs/bev_stress_report.json"
SCORECARD_JPG = Path("/tmp/bev_stress_scorecard.jpg")

TUNING_SWIFT = ROOT / "Sources/PS5GeminiAgent/Contracts/BEVTuningStore.swift"
FSD_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/FSDPerceptionEngine.swift"
OCC_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/OccupancyBEVMapper.swift"
MODELS_DIR = ROOT / "models"

SWIFT_EVAL_HARNESS = r"""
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
struct BEVStressEvalMain {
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
        let scenarios = (try JSONSerialization.jsonObject(with: manifestData) as? [[String: Any]]) ?? []
        let bevCfg = BEVTuningStore.shared.current

        var outScenarios: [[String: Any]] = []
        for sc in scenarios {
            let name = (sc["name"] as? String) ?? "unknown"
            let frames = (sc["frames"] as? [[String: Any]]) ?? []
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
                let isDrv = (f["isDriving"] as? Bool) ?? false
                let ly = (f["ly"] as? Double) ?? 0.0
                let rx = (f["rx"] as? Double) ?? 0.0
                let r2 = (f["r2"] as? Double) ?? 0.0
                let moving = isDrv ? (r2 > 0.15) : (ly < -0.25)
                let throttle = isDrv ? r2 : max(0.0, -ly)
                // Pass calibrated right-stick yaw hint when recorded (0.0 for pure visual-odometry curated videos)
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

                let fsdSnap = fsd.process(depthGrid: depth214, pixelBuffer: pb, cgImage: cg, yoloObjects: yoloObjs, timestamp: ts, semClassMap64: sem64, isDriving: isDrv)
                let t0 = CFAbsoluteTimeGetCurrent()
                let occ = mapper.update(
                    pixelBuffer: pb,
                    depth214: depth214,
                    yoloObjects: yoloObjs,
                    semClassMap64: sem64,
                    traversability: TraversabilitySnapshot(stairsScore: 0, wallBlockScore: 0),
                    fsdObstacles: fsdSnap.obstacles,
                    isDriving: isDrv,
                    movingForward: moving,
                    throttleNorm: throttle,
                    compassDeltaYawDeg: stickDeltaYawDeg,
                    now: ts
                )
                let occMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let waterRef = OccupancyBEVMapper.evaluatePhysicalWaterReferee(pixelBuffer: pb, isDriving: isDrv)

                // Pack sparse non-zero cells [idx, kind] to keep JSON compact and fast
                var sparse: [[Int]] = []
                sparse.reserveCapacity(200)
                var waterCells = 0, wallCells = 0, carCells = 0
                for idx in 0..<occ.cells.count {
                    let k = occ.cells[idx]
                    if k != 0 {
                        sparse.append([idx, Int(k)])
                        if k == 3 { waterCells += 1 }
                        else if k == 2 || k == 5 { wallCells += 1 }
                        else if k == 6 { carCells += 1 }
                    }
                }
                let yoloCars = yoloObjs.filter { ["car","truck","bus","motorcycle"].contains($0.label.lowercased()) }.count
                frOuts.append([
                    "path": path,
                    "ts": ts,
                    "isDriving": isDrv,
                    "ly": ly, "rx": rx, "r2": r2,
                    "phase": (f["phase"] as? String) ?? "",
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
                    "waterRefAllowed": waterRef.allowed,
                    "wallCells": wallCells,
                    "carCells": carCells,
                    "yoloCars": yoloCars,
                    "objects": occ.objects.map { $0.toDictionary() },
                    "sparse": sparse,
                    "yoloBoxes": yoloObjs.map { ["l": $0.label, "x": $0.x, "y": $0.y, "w": $0.w, "h": $0.h] }
                ])
            }
            outScenarios.append([
                "name": name,
                "expectWater": (sc["expectWater"] as? Bool) ?? false,
                "isDriving": (sc["isDriving"] as? Bool) ?? false,
                "frames": frOuts
            ])
        }
        try JSONSerialization.data(withJSONObject: outScenarios).write(to: URL(fileURLWithPath: outJson))
    }
}
"""


def compute_independent_ground_flow(prev_gray: np.ndarray, curr_gray: np.ndarray):
    """
    Independent Physical-Reality Motion Sensor (Farneback optical flow on lower ground ROI, excluding minimap & ego):
      - Returns (forward_expansion_score, lateral_pan_px)
      - Forward walking/driving creates downward (+dy) & outward radial optical flow on ground!
      - Blocked/stalled pushing forward creates near-zero ground optical flow (~0.0..0.25)!
    """
    h, w = prev_gray.shape
    # Small fast resolution for <2ms Farneback
    p_sm = cv2.resize(prev_gray, (240, 135))
    c_sm = cv2.resize(curr_gray, (240, 135))
    # Lower ground band (y: 62%..92%, x: 28%..92% avoids minimap at left & ego center)
    y0, y1 = int(135 * 0.62), int(135 * 0.92)
    x0, x1 = int(240 * 0.28), int(240 * 0.92)
    flow = cv2.calcOpticalFlowFarneback(p_sm[y0:y1, x0:x1], c_sm[y0:y1, x0:x1], None, 0.5, 2, 11, 2, 5, 1.1, 0)
    # Exclude ego body/car center column in ROI
    fx = flow[:, :, 0]
    fy = flow[:, :, 1]
    # Forward motion makes ground move DOWNWARD (+fy > 0); compute 70th percentile downward flow
    fwd_score = float(np.percentile(fy, 72))
    # Sky/horizon band lateral pan (y: 12%..34%) to detect pure turning vs straight motion
    hy0, hy1 = int(135 * 0.12), int(135 * 0.34)
    hflow = cv2.calcOpticalFlowFarneback(p_sm[hy0:hy1, 20:220], c_sm[hy0:hy1, 20:220], None, 0.5, 2, 11, 2, 5, 1.1, 0)
    pan_x = float(np.median(hflow[:, :, 0]))
    return fwd_score, pan_x


def unpack_grid(fr: dict) -> np.ndarray:
    gN = int(fr["gridSize"])
    g = np.zeros((gN, gN), dtype=np.uint8)
    for idx, k in fr.get("sparse") or []:
        g[idx // gN, idx % gN] = k
    return g


def count_corridor(grid: np.ndarray, cM: float, lat_lim: float, d_min: float, d_max: float, kinds: set) -> int:
    gN = grid.shape[0]
    half = gN * 0.5
    cnt = 0
    for gy in range(gN):
        dist = (half - (gy + 0.5)) * cM
        if dist < d_min or dist > d_max:
            continue
        for gx in range(gN):
            lat = ((gx + 0.5) - half) * cM
            if abs(lat) <= lat_lim and int(grid[gy, gx]) in kinds:
                cnt += 1
    return cnt


def score_scenario(sc: dict) -> dict:
    name = sc["name"]
    expect_water = bool(sc.get("expectWater", False))
    is_drv = bool(sc.get("isDriving", False))
    frames = sc["frames"]
    n = len(frames)
    if n < 3:
        return {"name": name, "score": 0.0, "passed": False, "reason": "too_few_frames"}

    # 1. Compute independent physical optical flow ground-truth motion per frame
    fwd_flows = [0.0] * n
    pan_flows = [0.0] * n
    prev_gray = None
    for i, f in enumerate(frames):
        img = cv2.imread(f["path"], cv2.IMREAD_GRAYSCALE)
        if img is not None and prev_gray is not None:
            fwd_flows[i], pan_flows[i] = compute_independent_ground_flow(prev_gray, img)
        prev_gray = img
        f["flowFwd"] = fwd_flows[i]
        f["flowPanX"] = pan_flows[i]

    grids = [unpack_grid(f) for f in frames]
    occ_masks = [np.isin(g, [2, 5, 6, 7, 8]) for g in grids]

    # 2. Evaluate all 5 Physical-Reality Penalty Rules frame-by-frame
    false_wall_frames = 0
    missed_block_events = 0
    false_water_frames = 0
    real_water_hits = 0
    aba_osc_rates = [float(f.get("worldOscRate", 0.0)) for f in frames[2:]]
    world_flips = [float(f.get("worldFlipRate", 0.0)) for f in frames]
    occ_ms_list = [float(f.get("occMs", 0.0)) for f in frames]

    stalled_run = 0
    in_stall_incident = False
    is_spin_scenario = ("spin360" in name)

    for i, f in enumerate(frames):
        flags = []
        g = grids[i]
        cM = float(f["cellSizeM"])
        ly = float(f.get("ly", 0.0))
        r2 = float(f.get("r2", 0.0))
        pushing_fwd = (r2 >= 0.30) if is_drv else (ly <= -0.45)

        # Rule 1: FALSE WALL (marked immovable RED wall 2/5 directly ahead in path, yet video proves we smoothly moved straight through!)
        if not is_spin_scenario and i + 8 < n:
            wall_ahead = count_corridor(g, cM, lat_lim=0.55 if not is_drv else 0.90, d_min=0.75, d_max=2.25 if not is_drv else 4.0, kinds={2, 5})
            if wall_ahead >= 2:
                # Require currently moving (not already impacted/stalled at 0.00!) AND sustained median forward flow over next ~1s
                fut_fwd = fwd_flows[i + 1 : min(n, i + 10)]
                fut_pan = [abs(x) for x in pan_flows[i + 1 : min(n, i + 10)]]
                med_fut_fwd = float(np.median(fut_fwd)) if fut_fwd else 0.0
                min_fut_fwd = float(np.min(fut_fwd[:5])) if len(fut_fwd) >= 5 else 0.0
                avg_fut_pan = float(np.mean(fut_pan)) if fut_pan else 0.0
                move_thresh = 1.6 if is_drv else 0.95
                if pushing_fwd and fwd_flows[i] >= 0.35 and min_fut_fwd >= 0.25 and med_fut_fwd >= move_thresh and avg_fut_pan < 5.5:
                    false_wall_frames += 1
                    flags.append("FALSE_WALL")

        # Rule 2: MISSED BLOCK (pushing forward, yet optical flow proves physically blocked/stalled for >=0.7s, AND BEV says BLANK ahead!)
        if not is_spin_scenario and pushing_fwd:
            stall_thresh = 0.25 if is_drv else 0.22
            if fwd_flows[i] < stall_thresh and abs(pan_flows[i]) < 2.0:
                stalled_run += 1
            else:
                stalled_run = 0
                in_stall_incident = False
            if stalled_run >= 7:
                any_obs_ahead = count_corridor(g, cM, lat_lim=0.95 if not is_drv else 1.25, d_min=0.35, d_max=2.5 if not is_drv else 4.5, kinds={2, 5, 6, 7, 8})
                if any_obs_ahead == 0:
                    flags.append("MISSED_BLOCK")
                    if not in_stall_incident:
                        missed_block_events += 1
                        in_stall_incident = True
        else:
            stalled_run = 0
            in_stall_incident = False

        # Rule 3: FALSE WATER / REAL WATER RECALL
        w_cells = int(f.get("waterCells", 0))
        if not expect_water:
            if w_cells > 0:
                false_water_frames += 1
                flags.append("FALSE_WATER")
        else:
            if w_cells > 0 or bool(f.get("waterRefAllowed", False)):
                real_water_hits += 1
            else:
                flags.append("MISSED_WATER")

        # Rule 4: HIGH-FREQ 3-FRAME A->B->A WORLD-FRAME OSCILLATION JITTER (true world coords, rotation-invariant!)
        if i >= 2:
            osc_rate = float(f.get("worldOscRate", 0.0))
            if osc_rate > 0.06:
                flags.append(f"JITTER:{osc_rate*100:.1f}%")

        f["penaltyFlags"] = flags

    # Rule 5: 360° Loop-Closure & Structured OBB Dimension Stability
    yaws = [float(f.get("egoYawDeg", 0.0)) for f in frames]
    # Unwrap yaw to compute total cumulative rotation
    unwrapped = [yaws[0]]
    for k in range(1, len(yaws)):
        d = yaws[k] - yaws[k - 1]
        while d > 180.0:
            d -= 360.0
        while d < -180.0:
            d += 360.0
        unwrapped.append(unwrapped[-1] + d)
    cum_yaw_deg = abs(unwrapped[-1] - unwrapped[0])

    loop_iou = 1.0
    if is_spin_scenario and n >= 20:
        # True World-Frame 360° Loop-Closure IoU: compare the 96x96 WORLD-ANCHORED occupancy at start-hold (frame 10)
        # vs end-hold (frame n-3) in the SAME fixed North-Up world grid (tolerates ±1 cell = 25cm sensor quantization)!
        def unpack_world(fr_dict):
            m = np.zeros((96, 96), dtype=np.uint8)
            for item in fr_dict.get("worldOcc") or []:
                if len(item) >= 3 and int(item[2]) in (2, 5, 6, 7):
                    m[int(item[1]), int(item[0])] = 1
            return m
        w_start = unpack_world(frames[min(10, n // 4)])
        w_end = unpack_world(frames[max(0, n - 3)])
        # Measure how well the initial start-view features are preserved on the world map after a full 360° spin!
        k5 = np.ones((5, 5), np.uint8)
        w_e_dil = cv2.dilate(w_end, k5) > 0
        start_cnt = int(np.sum(w_start > 0))
        preserved = int(np.sum((w_start > 0) & w_e_dil))
        loop_iou = (preserved / start_cnt) if start_cnt > 0 else 1.0

    # OBB steady-state dimension stability across frames per locked persistent track ID
    by_id = {}
    for f in frames:
        for o in f.get("objects") or []:
            if not bool(o.get("isLocked", False)):
                continue
            oid = int(o["id"])
            by_id.setdefault(oid, []).append((float(o["lengthM"]), float(o["widthM"])))
    dim_stds = []
    for oid, vals in by_id.items():
        if len(vals) >= 4:
            ls = [v[0] for v in vals]
            ws = [v[1] for v in vals]
            dim_stds.append(0.5 * (float(np.std(ls)) + float(np.std(ws))))
    avg_obb_dim_std = float(np.mean(dim_stds)) if dim_stds else 0.0

    # Aggregate raw metrics
    false_wall_pct = (false_wall_frames / max(1, n)) * 100.0
    false_water_pct = (false_water_frames / max(1, n)) * 100.0
    real_water_recall = (real_water_hits / max(1, n)) * 100.0 if expect_water else 100.0
    avg_world_flip_pct = float(np.mean(world_flips[2:])) * 100.0 if len(world_flips) > 2 else 0.0
    avg_aba_osc_pct = float(np.mean(aba_osc_rates)) * 100.0 if aba_osc_rates else 0.0
    avg_occ_ms = float(np.mean(occ_ms_list))
    car_vis = [f for f in frames if int(f.get("yoloCars", 0)) > 0]
    car_hit = [f for f in car_vis if int(f.get("carCells", 0)) >= 4]
    car_recall = (len(car_hit) / len(car_vis) * 100.0) if car_vis else 100.0

    # Strict Deduction Scorecard (100.0 base)
    pen_false_wall = min(35.0, false_wall_pct * 2.5)
    pen_missed_block = min(35.0, missed_block_events * 10.0)
    if not expect_water:
        pen_water = min(40.0, false_water_pct * 15.0)
    else:
        pen_water = min(40.0, max(0.0, 80.0 - real_water_recall) * 0.8)

    if is_spin_scenario:
        pen_jitter = min(30.0, max(0.0, avg_aba_osc_pct - 2.0) * 3.0 + max(0.0, avg_world_flip_pct - 4.5) * 1.6)
        pen_loop = min(20.0, max(0.0, 0.70 - loop_iou) * 40.0 + max(0.0, abs(cum_yaw_deg - 360.0) - 35.0) * 0.12)
    else:
        pen_jitter = min(25.0, max(0.0, avg_aba_osc_pct - 3.5) * 2.5 + max(0.0, avg_world_flip_pct - 10.0) * 0.9)
        pen_loop = min(15.0, max(0.0, avg_obb_dim_std - 0.40) * 20.0)

    pen_perf = 10.0 if avg_occ_ms > 2.0 else 0.0
    total_pen = pen_false_wall + pen_missed_block + pen_water + pen_jitter + pen_loop + pen_perf
    final_score = max(0.0, round(100.0 - total_pen, 1))
    passed = (
        final_score >= 85.0
        and (false_water_frames == 0 if not expect_water else real_water_recall >= 70.0)
        and missed_block_events == 0
        and false_wall_pct < 3.0
        and avg_occ_ms < 2.0
    )

    return {
        "name": name,
        "frames": n,
        "score": final_score,
        "passed": passed,
        "avgOccMs": round(avg_occ_ms, 2),
        "falseWallFrames": false_wall_frames,
        "falseWallPct": round(false_wall_pct, 2),
        "missedBlockEvents": missed_block_events,
        "falseWaterFrames": false_water_frames,
        "realWaterRecallPct": round(real_water_recall, 1),
        "avgWorldFlipPct": round(avg_world_flip_pct, 2),
        "avgAbaOscPct": round(avg_aba_osc_pct, 2),
        "cumYawDeg": round(cum_yaw_deg, 1),
        "loopIoU": round(loop_iou, 3),
        "obbDimStdM": round(avg_obb_dim_std, 3),
        "carRecallPct": round(car_recall, 1),
        "penalties": {
            "falseWall": round(pen_false_wall, 1),
            "missedBlock": round(pen_missed_block, 1),
            "water": round(pen_water, 1),
            "jitter": round(pen_jitter, 1),
            "loopAndOBB": round(pen_loop, 1),
            "perf": round(pen_perf, 1),
        },
    }


def render_scored_frame(fr: dict, sc_res: dict) -> np.ndarray:
    img = cv2.imread(fr["path"])
    img = cv2.resize(img, (960, 540))
    for b in fr.get("yoloBoxes") or []:
        x1, y1 = int(b["x"] * 960), int(b["y"] * 540)
        x2, y2 = int((b["x"] + b["w"]) * 960), int((b["y"] + b["h"]) * 540)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 240, 120), 2)
        cv2.putText(img, b["l"], (x1 + 2, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 240, 120), 1, cv2.LINE_AA)

    flags = fr.get("penaltyFlags") or []
    badge_col = (40, 195, 80) if not flags else (40, 45, 245)
    badge_txt = "PASS OK" if not flags else ("PENALTY: " + " | ".join(flags))
    cv2.rectangle(img, (0, 0), (960, 28), (12, 16, 22), -1)
    cv2.putText(img, f"{sc_res['name']} | SCORE: {sc_res['score']:.1f}/100 | {badge_txt}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, badge_col, 1, cv2.LINE_AA)
    bar = f"t={fr['ts']:4.1f}s | FlowFwd:{fr.get('flowFwd',0):+.2f} | Yaw:{fr.get('egoYawDeg',0):+.1f}deg | Flip:{fr.get('worldFlipRate',0)*100:.1f}% | Wall:{fr.get('wallCells',0)} Car:{fr.get('carCells',0)} Water:{fr.get('waterCells',0)} | {fr.get('occMs',0):.2f}ms"
    cv2.rectangle(img, (0, 514), (960, 540), (14, 18, 24), -1)
    cv2.putText(img, bar, (8, 532), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 248, 255), 1, cv2.LINE_AA)

    # Center Panel: Ego-Up 25cm/50cm BEV + Structured OBB Dimensions
    w, h = 440, 540
    bev = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    gN = int(fr["gridSize"])
    cM = float(fr["cellSizeM"])
    halfG = gN * 0.5
    max_m = max(6.0, halfG * cM)
    cx, cy = w // 2, int(h * 0.55)
    ppm = (min(w, h) * 0.44) / max_m
    step_m = 2 if max_m <= 8.0 else 4
    for m in range(-int(max_m), int(max_m) + 1, step_m):
        gx, gy = int(cx + m * ppm), int(cy - m * ppm)
        col = (52, 60, 72) if m == 0 else (34, 39, 46)
        cv2.line(bev, (gx, 32), (gx, h - 24), col, 1)
        cv2.line(bev, (10, gy), (w - 10, gy), col, 1)

    col_map = {2: (55, 55, 245), 5: (25, 25, 255), 3: (255, 165, 25), 4: (180, 245, 70), 6: (61, 112, 168), 7: (30, 175, 255), 8: (0, 230, 255)}
    cell_px = max(3, int(cM * ppm) + 1)
    for idx, k in fr.get("sparse") or []:
        if k not in col_map:
            continue
        gy, gx = idx // gN, idx % gN
        lat_m = ((gx + 0.5) - halfG) * cM
        dist_m = (halfG - (gy + 0.5)) * cM
        px, py = int(cx + lat_m * ppm), int(cy - dist_m * ppm)
        cv2.rectangle(bev, (px - cell_px // 2, py - cell_px // 2), (px + cell_px // 2, py + cell_px // 2), col_map[k], -1)

    for obj in fr.get("objects") or []:
        lat_m, dist_m = float(obj["centerLatM"]), float(obj["centerDistM"])
        if abs(lat_m) > max_m + 1.0 or abs(dist_m) > max_m + 1.0:
            continue
        w_m, l_m = float(obj["widthM"]), float(obj["lengthM"])
        yr = math.radians(float(obj["yawDeg"]))
        cat = str(obj["category"])
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        hl, hw = l_m * 0.5 * ppm, w_m * 0.5 * ppm
        ux, uy = math.sin(yr), -math.cos(yr)
        vx, vy = math.cos(yr), math.sin(yr)
        ocx, ocy = cx + lat_m * ppm, cy - dist_m * ppm
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        col = (105, 165, 225) if is_veh else (120, 120, 255)
        cv2.polylines(bev, [pts], True, col, 2, cv2.LINE_AA)
        cv2.putText(bev, f"{cat} {l_m:.1f}x{w_m:.1f}m", (max(6, min(w - 115, int(ocx) - 34)), max(42, int(ocy) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)

    cv2.circle(bev, (cx, cy), 8, (80, 240, 120), -1)
    cv2.arrowedLine(bev, (cx, cy), (cx, cy - 18), (255, 255, 255), 2, tipLength=0.4)
    cv2.rectangle(bev, (0, 0), (w, 28), (12, 16, 22), -1)
    cv2.putText(bev, f"BEV Ego-Up ({int(cM*100)}cm) | Flip:{fr.get('worldFlipRate',0)*100:.1f}%", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 255, 190), 1, cv2.LINE_AA)

    # Right Panel: North-Up World Blueprint
    bw, bh = 360, 540
    bp = np.full((bh, bw, 3), (12, 16, 24), dtype=np.uint8)
    bcx, bcy = bw // 2, int(bh * 0.52)
    bppm = (min(bw, bh) * 0.44) / 10.0
    for m in range(-10, 11, 2):
        gx, gy = int(bcx + m * bppm), int(bcy - m * bppm)
        col = (44, 52, 66) if m == 0 else (26, 31, 40)
        cv2.line(bp, (gx, 32), (gx, bh - 24), col, 1)
        cv2.line(bp, (8, gy), (bw - 8, gy), col, 1)
    yaw_d = float(fr.get("egoYawDeg", 0.0))
    yr = math.radians(yaw_d)
    for ed in (-38.0, 38.0):
        er = math.radians(yaw_d + ed)
        cv2.line(bp, (bcx, bcy), (int(bcx + math.sin(er) * 9.0 * bppm), int(bcy - math.cos(er) * 9.0 * bppm)), (50, 75, 95), 1, cv2.LINE_AA)
    for obj in fr.get("objects") or []:
        wx, wy = float(obj["worldX"]), float(obj["worldY"])
        if abs(wx) > 11.0 or abs(wy) > 11.0:
            continue
        w_m, l_m = float(obj["widthM"]), float(obj["lengthM"])
        owr = math.radians(float(obj["yawDeg"]) + yaw_d)
        cat = str(obj["category"])
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        hl, hw = l_m * 0.5 * bppm, w_m * 0.5 * bppm
        ux, uy = math.sin(owr), -math.cos(owr)
        vx, vy = math.cos(owr), math.sin(owr)
        ocx, ocy = bcx + wx * bppm, bcy - wy * bppm
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        cv2.fillPoly(bp, [pts], (42, 74, 112) if is_veh else (45, 40, 125))
        cv2.polylines(bp, [pts], True, (105, 165, 225) if is_veh else (100, 120, 255), 2 if obj.get("isLocked") else 1, cv2.LINE_AA)
    cv2.circle(bp, (bcx, bcy), 7, (70, 235, 130), -1)
    cv2.arrowedLine(bp, (bcx, bcy), (int(bcx + math.sin(yr) * 20), int(bcy - math.cos(yr) * 20)), (255, 255, 255), 2, tipLength=0.4)
    cv2.rectangle(bp, (0, 0), (bw, 28), (12, 16, 22), -1)
    cv2.putText(bp, f"WORLD BLUEPRINT | Yaw:{yaw_d:+.1f}deg", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 215, 255), 1, cv2.LINE_AA)
    return np.hstack([img, bev, bp])


def main() -> int:
    write_videos = ("--videos" in sys.argv)
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)
    meta_files = sorted(CORPUS_DIR.glob("stress_*.json"))
    if not meta_files:
        print(f"❌ No stress_*.json found in {CORPUS_DIR}")
        return 1

    with tempfile.TemporaryDirectory(prefix="bev_stress_eval_") as td:
        td_path = Path(td)
        ms = td_path / "main.swift"
        ob = td_path / "bev_stress_eval"
        mf = td_path / "manifest.json"
        oj = td_path / "out.json"

        t0 = time.time()
        ms.write_text(SWIFT_EVAL_HARNESS, encoding="utf-8")
        cmd = ["swiftc", "-O", "-parse-as-library", str(ms), str(TUNING_SWIFT), str(FSD_SWIFT), str(OCC_SWIFT), "-o", str(ob)]
        c = subprocess.run(cmd, capture_output=True, text=True)
        if c.returncode != 0:
            print(f"❌ Compile failed:\n{c.stderr}")
            return 1
        print(f"✅ Compiled Production BEV Stress Evaluator in {time.time()-t0:.2f}s")

        # Extract frames at 10 FPS (or native 6 FPS for harbor water) into tempdir
        manifest = []
        for mp in meta_files:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            vpath = Path(meta["video"])
            if not vpath.exists():
                continue
            sc_dir = td_path / meta["name"]
            sc_dir.mkdir()
            cap = cv2.VideoCapture(str(vpath))
            fr_list = []
            for fm in meta["frames"]:
                ok, fr = cap.read()
                if not ok:
                    break
                p = sc_dir / f"f_{fm['frame']:04d}.jpg"
                cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                fr_list.append({**fm, "path": str(p)})
            cap.release()
            manifest.append({
                "name": meta["name"],
                "isDriving": meta.get("isDriving", False),
                "expectWater": meta.get("expectWater", False),
                "frames": fr_list,
            })

        mf.write_text(json.dumps(manifest), encoding="utf-8")
        t_run = time.time()
        r = subprocess.run([str(ob), str(MODELS_DIR), str(mf), str(oj)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"❌ Eval failed:\n{r.stderr}\n{r.stdout}")
            return 1
        print(f"✅ Evaluated {sum(len(m['frames']) for m in manifest)} frames across {len(manifest)} stress scenarios in {time.time()-t_run:.2f}s\n")
        evaluated = json.loads(oj.read_text(encoding="utf-8"))

        results = []
        montage_rows = []
        for sc in evaluated:
            res = score_scenario(sc)
            results.append(res)
            mark = "✅ PASS" if res["passed"] else "❌ FAIL"
            p = res["penalties"]
            print(
                f"  {mark} {res['name']:<30s} | Score={res['score']:5.1f} | {res['avgOccMs']:.2f}ms | "
                f"FWall={res['falseWallPct']:4.1f}%(-{p['falseWall']}) MBlk={res['missedBlockEvents']}(-{p['missedBlock']}) "
                f"Water={res['falseWaterFrames']}f/{res['realWaterRecallPct']:.0f}%(-{p['water']}) "
                f"Flip={res['avgWorldFlipPct']:4.1f}% Osc={res['avgAbaOscPct']:4.1f}%(-{p['jitter']}) "
                f"Yaw={res['cumYawDeg']:5.1f}° IoU={res['loopIoU']:.2f} OBBstd={res['obbDimStdM']:.2f}m(-{p['loopAndOBB']})"
            )

            # Pick 1 representative mid-frame for visual scorecard montage
            frs = sc["frames"]
            if frs:
                mid = frs[len(frs) // 2]
                montage_rows.append(cv2.resize(render_scored_frame(mid, res), (1100, 338)))
                if write_videos:
                    out_mp4 = PROOFS_DIR / f"{sc['name']}_scored.mp4"
                    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), 8.0, (1760, 540))
                    for f in frs:
                        vw.write(render_scored_frame(f, res))
                    vw.release()

        if montage_rows:
            cv2.imwrite(str(SCORECARD_JPG), np.vstack(montage_rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

        avg_score = round(sum(r["score"] for r in results) / max(1, len(results)), 1)
        all_pass = all(r["passed"] for r in results) and avg_score >= 90.0
        summary = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "avgScore": avg_score,
            "allPassed": all_pass,
            "passedCount": sum(1 for r in results if r["passed"]),
            "totalScenarios": len(results),
            "scenarios": results,
        }
        REPORT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n=== OVERALL BEV STRESS SCORECARD: {summary['passedCount']}/{summary['totalScenarios']} PASSED | AVG SCORE = {avg_score:.1f}/100 ===")
        print(f"Report: {REPORT_JSON} | Scorecard Image: {SCORECARD_JPG}")
        return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
