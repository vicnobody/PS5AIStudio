#!/usr/bin/env python3
"""
PS5AIStudio — Local Past-Data Real GTA 6 Replay Simulator (Accelerated Offline CoreML ANE Pipeline).

Replays REAL past recorded GTA 6 Driving & Walking footage from `logs/tuning_proofs/`
directly through our PRODUCTION CoreML models + PRODUCTION Swift `SemanticEnvMapAndS0.swift`:
  - `models/DepthAnythingV2SmallF16.mlmodelc`      (ANE 3D Depth)
  - `models/yolo26n.mlmodelc`                      (Vehicles & Pedestrians)
  - `models/yolo26n-sem-ade20k_fast64.mlmodelc`    (ADE20K Road / Sidewalk / Building / Water)
  - `Sources/PS5GeminiAgent/Native/SemanticEnvMapAndS0.swift`

Produces:
  - `logs/tuning_proofs/replay_real_gta6_env_map_s0.mp4`         (1600x720 @ 10fps H.264)
  - `logs/tuning_proofs/replay_real_gta6_env_map_keyframes.jpg`  (2x2 visual verification sheet)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import compress_h264_mp4

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent/Native"
MODELS = ROOT / "models"
OUT_DIR = ROOT / "logs/tuning_proofs"

SWIFT_COREML_REPLAY = r'''
import Foundation
import CoreML
import Vision
import CoreVideo
import AppKit

struct ReplayJob: Codable {
    let imagePath: String
    let isDriving: Bool
    let tSec: Double
    let estForwardStepM: Double
    let estDeltaYawRad: Double
}

struct YoloBoxOut: Codable {
    let label: String
    let x: Double, y: Double, w: Double, h: Double, conf: Double
}

struct ReplayFrameOut: Codable {
    let tSec: Double
    let isDriving: Bool
    let latencyMs: Double
    let yoloBoxes: [YoloBoxOut]
    let depth64x36: [UInt8]      // compact normalized inverse depth heatmap [0..255]
    let sem64x64: [UInt8]        // ADE20K class map (0..150)
    let mapGrid: [UInt8]         // 80x80 SemanticEnvMap cells
    let mapEntities: [[Double]]  // [kind, latM, fwdM, yaw, hl, hw, vLat, vFwd]
    let depthHitPoints: [[Double]]
    let selectedArc: [[Double]]
    let safeArcs: [[[Double]]]
    let steer: Double, throttle: Double, brake: Double
    let emergencyStop: Bool
    let minBldg: Double, minCar: Double, minPed: Double
    let bldgCells: Int, roadCells: Int, sidewalkCells: Int
    let reasonZh: String
}

func loadCGImage(_ path: String) -> CGImage? {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
    return cg
}

func extractDepth214(_ pb: CVPixelBuffer) -> ([Float], [UInt8]) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else {
        return ([Float](repeating: 0.3, count: 214 * 120), [UInt8](repeating: 80, count: 64 * 36))
    }

    var raw = [Float](repeating: 0, count: 214 * 120)
    var minV: Float = 1e9
    var maxV: Float = -1e9
    for dy in 0..<120 {
        let sy = min(h - 1, (dy * h) / 120)
        for dx in 0..<214 {
            let sx = min(w - 1, (dx * w) / 214)
            let v: Float
            if fmt == kCVPixelFormatType_OneComponent32Float {
                v = base.advanced(by: sy * bpr).assumingMemoryBound(to: Float.self)[sx]
            } else if fmt == kCVPixelFormatType_OneComponent16Half {
                let u = base.advanced(by: sy * bpr).assumingMemoryBound(to: Float16.self)[sx]
                v = Float(u)
            } else {
                v = Float(base.advanced(by: sy * bpr).assumingMemoryBound(to: UInt8.self)[sx]) / 255.0
            }
            let fv = v.isFinite ? v : 0.0
            raw[dy * 214 + dx] = fv
            if fv < minV { minV = fv }
            if fv > maxV { maxV = fv }
        }
    }
    let span = max(1e-4, maxV - minV)
    for i in 0..<raw.count {
        raw[i] = max(0.0, min(1.0, (raw[i] - minV) / span))
    }
    // Downsample 64x36 uint8 for visualization
    var hm = [UInt8](repeating: 0, count: 64 * 36)
    for y in 0..<36 {
        let sy = (y * 120) / 36
        for x in 0..<64 {
            let sx = (x * 214) / 64
            hm[y * 64 + x] = UInt8(clamping: Int((raw[sy * 214 + sx] * 255.0).rounded()))
        }
    }
    return (raw, hm)
}

func extractSem64(_ arr: MLMultiArray) -> [UInt8] {
    var out = [UInt8](repeating: 255, count: 64 * 64)
    let count = min(arr.count, 64 * 64)
    if arr.dataType == .int32 {
        let p = arr.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<count { out[i] = UInt8(clamping: Int(p[i])) }
    } else if arr.dataType == .float32 {
        let p = arr.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<count { out[i] = UInt8(clamping: Int(p[i].rounded())) }
    } else if arr.dataType == .float16 {
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<count { out[i] = UInt8(clamping: Int(Float(p[i]).rounded())) }
    }
    return out
}

// CLI: <modelsDir> <jobsJson> <outJson>
let args = CommandLine.arguments
let modelsDir = args[1]
let jobsPath = args[2]
let outPath = args[3]

let jobs = try! JSONDecoder().decode([ReplayJob].self, from: Data(contentsOf: URL(fileURLWithPath: jobsPath)))

let cfgDepth = MLModelConfiguration(); cfgDepth.computeUnits = .cpuAndNeuralEngine
let depthML = try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/DepthAnythingV2SmallF16.mlmodelc"), configuration: cfgDepth)
let vnDepth = try! VNCoreMLModel(for: depthML)

let cfgGpu = MLModelConfiguration(); cfgGpu.computeUnits = .cpuAndGPU
let yoloML = try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n.mlmodelc"), configuration: cfgGpu)
let vnYolo = try! VNCoreMLModel(for: yoloML)

let semML = try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfgGpu)
let vnSem = try! VNCoreMLModel(for: semML)

let envMap = SemanticEnvMap()
let s0 = UnifiedCollisionFreeS0()
var prevDriving: Bool? = nil
var outputs: [ReplayFrameOut] = []
outputs.reserveCapacity(jobs.count)

for (idx, job) in jobs.enumerated() {
    if prevDriving != nil && prevDriving != job.isDriving {
        envMap.reset()
        s0.reset()
    }
    prevDriving = job.isDriving

    guard let cg = loadCGImage(job.imagePath) else { continue }
    let t0 = CFAbsoluteTimeGetCurrent()

    let reqDepth = VNCoreMLRequest(model: vnDepth); reqDepth.imageCropAndScaleOption = .scaleFill
    let reqYolo = VNCoreMLRequest(model: vnYolo); reqYolo.imageCropAndScaleOption = .scaleFill
    let reqSem = VNCoreMLRequest(model: vnSem); reqSem.imageCropAndScaleOption = .scaleFill

    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try? handler.perform([reqDepth, reqYolo, reqSem])

    var depth214: [Float]? = nil
    var depth64: [UInt8] = [UInt8](repeating: 0, count: 64 * 36)
    if let obs = reqDepth.results?.first as? VNPixelBufferObservation {
        let (d214, hm) = extractDepth214(obs.pixelBuffer)
        depth214 = d214
        depth64 = hm
    }

    var sem64: [UInt8] = [UInt8](repeating: 255, count: 64 * 64)
    if let obs = reqSem.results?.first as? VNCoreMLFeatureValueObservation,
       let arr = obs.featureValue.multiArrayValue {
        sem64 = extractSem64(arr)
    }

    var boxes: [YoloBoxOut] = []
    var tupleBoxes: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = []
    if let objs = reqYolo.results as? [VNRecognizedObjectObservation] {
        for o in objs {
            guard let top = o.labels.first, top.confidence >= 0.30 else { continue }
            let bb = o.boundingBox
            // Vision boundingBox is bottom-left origin -> convert to top-left normalized coords!
            let x = Double(bb.minX)
            let y = Double(1.0 - bb.maxY)
            let w = Double(bb.width)
            let h = Double(bb.height)
            boxes.append(YoloBoxOut(label: top.identifier, x: x, y: y, w: w, h: h, conf: Double(top.confidence)))
            tupleBoxes.append((top.identifier, x, y, w, h, Double(top.confidence)))
        }
    }

    let rays = envMap.ingestLivePerception(
        depth214: depth214,
        semClassMap64: sem64,
        yoloBoxes: tupleBoxes,
        forwardStepM: job.estForwardStepM,
        deltaYawRad: job.estDeltaYawRad,
        isDriving: job.isDriving,
        nowTs: job.tSec
    )

    let out = s0.step(map: envMap, input: UnifiedS0Input(
        mode: job.isDriving ? .driving : .walking,
        nowTs: job.tSec,
        dt: 0.10,
        goalLatM: 0.0,
        goalFwdM: 28.0,
        roadHeadingRad: 0.0,
        laneCenterOffsetM: 0.0,
        currentSpeedMps: job.isDriving ? max(2.5, job.estForwardStepM * 10.0) : max(1.0, job.estForwardStepM * 10.0),
        currentYawRateRadS: job.estDeltaYawRad * 10.0,
        depthRays: rays
    ))

    let snap = envMap.makeSnapshot(nowTs: job.tSec)
    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    let safeArcs = out.candidateArcs.filter(\.safe).prefix(9).map(\.points)

    outputs.append(ReplayFrameOut(
        tSec: job.tSec,
        isDriving: job.isDriving,
        latencyMs: dtMs,
        yoloBoxes: boxes,
        depth64x36: depth64,
        sem64x64: sem64,
        mapGrid: snap.cells,
        mapEntities: snap.entities.map { [Double($0.kind.rawValue), $0.latM, $0.fwdM, $0.yawRad, $0.halfLengthM, $0.halfWidthM, $0.vLatMps, $0.vFwdMps] },
        depthHitPoints: snap.depthHitPoints,
        selectedArc: out.selectedTrajectory,
        safeArcs: safeArcs,
        steer: out.steerNorm,
        throttle: out.throttleNorm,
        brake: out.brakeNorm,
        emergencyStop: out.emergencyStop,
        minBldg: min(99.0, out.minClearanceBuildingM),
        minCar: min(99.0, out.minClearanceCarM),
        minPed: min(99.0, out.minClearancePersonM),
        bldgCells: snap.buildingCellCount,
        roadCells: snap.roadCellCount,
        sidewalkCells: snap.sidewalkCellCount,
        reasonZh: out.reasonZh
    ))

    if (idx + 1) % 60 == 0 || idx + 1 == jobs.count {
        print(String(format: "  Processed %d/%d real GTA 6 frames (last=%.1fms | bldg=%d road=%d sw=%d ents=%d)",
                     idx + 1, jobs.count, dtMs, snap.buildingCellCount, snap.roadCellCount, snap.sidewalkCellCount, snap.entities.count))
    }
}

let enc = JSONEncoder()
try! enc.encode(outputs).write(to: URL(fileURLWithPath: outPath))
print("REPLAY_DONE frames=\(outputs.count)")
'''


def extract_clip_frames(video_path: Path, start_s: float, duration_s: float, sample_fps: float,
                        out_dir: Path, prefix: str, is_driving: bool) -> List[Dict[str, Any]]:
    """Extract frames at `sample_fps` and compute optical-flow yaw/forward odometry hint from the real clip."""
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_samples = int(duration_s * sample_fps)
    jobs: List[Dict[str, Any]] = []
    prev_gray = None

    for i in range(n_samples):
        t_vid = start_s + i / sample_fps
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_vid * src_fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        img_p = out_dir / f"{prefix}_{i:04d}.jpg"
        cv2.imwrite(str(img_p), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Fast visual odometry hint from real frame-to-frame optical flow (horizontal shift -> dYaw, bottom motion -> forward step)
        gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        est_dyaw = 0.0
        est_fwd = 0.85 if is_driving else 0.22
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            # Mid-upper band horizontal flow -> camera yaw rotation (+flow_x means world moves right -> camera turned left -> negative dYaw)
            med_dx = float(np.median(flow[20:55, 25:135, 0]))
            est_dyaw = max(-0.18, min(0.18, -med_dx * 0.012))
            # Lower road band vertical flow magnitude -> forward speed cue
            med_dy = float(np.median(flow[58:84, 45:115, 1]))
            if is_driving:
                est_fwd = max(0.05, min(2.2, max(0.0, med_dy) * 0.28 + 0.25))
            else:
                est_fwd = max(0.02, min(0.45, max(0.0, med_dy) * 0.10 + 0.12))
        prev_gray = gray
        jobs.append({
            "imagePath": str(img_p),
            "isDriving": is_driving,
            "tSec": round(i / sample_fps, 3),
            "estForwardStepM": round(est_fwd, 4),
            "estDeltaYawRad": round(est_dyaw, 4),
        })
    cap.release()
    return jobs


def sem_color_overlay(sem64: np.ndarray) -> np.ndarray:
    """Colorize 64x64 ADE20K class map into BGR semantic overlay."""
    out = np.full((64, 64, 3), (20, 22, 28), dtype=np.uint8)
    # Road (6, 52, 61) -> slate blue-grey
    out[np.isin(sem64, [6, 52, 61])] = (115, 110, 95)
    # Sidewalk / Stairs / Walkable Alley Earth & Grass (9, 11, 13, 29, 46, 53, 59, 91, 94, 96, 121) -> green
    out[np.isin(sem64, [9, 11, 13, 29, 46, 53, 59, 91, 94, 96, 121])] = (75, 175, 95)
    # Building / Wall / Fence / Tree (0, 1, 4, 17, 25, 32, 34, 38, 48, 72) -> brick red
    out[np.isin(sem64, [0, 1, 4, 17, 25, 32, 34, 38, 48, 72])] = (60, 75, 205)
    # Water (21, 26, 60, 109, 113, 128) -> ocean blue
    out[np.isin(sem64, [21, 26, 60, 109, 113, 128])] = (225, 135, 35)
    # Car / Vehicle (20, 80, 83, 102) -> yellow
    out[np.isin(sem64, [20, 80, 83, 102])] = (45, 215, 245)
    # Person (12) -> cyan
    out[sem64 == 12] = (235, 235, 60)
    return out


def render_real_replay_video(jobs: List[Dict[str, Any]], outs: List[Dict[str, Any]], out_mp4: Path, out_sheet: Path) -> None:
    W, H = 1600, 720
    FPS = 10
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    cell_lut = np.array([
        [18, 20, 26],     # 0: unknown
        [82, 92, 112],    # 1: road
        [52, 128, 78],    # 2: sidewalk
        [54, 66, 196],    # 3: building / wall
        [145, 175, 175],  # 4: crosswalk
        [205, 130, 35],   # 5: water
    ], dtype=np.uint8)

    keyframe_indices = [
        min(len(outs) - 1, 35),
        min(len(outs) - 1, 115),
        min(len(outs) - 1, 225),
        min(len(outs) - 1, max(0, len(outs) - 25)),
    ]
    saved_kf: List[np.ndarray] = []

    for i, (job, fr) in enumerate(zip(jobs, outs)):
        canvas = np.full((H, W, 3), (14, 17, 23), dtype=np.uint8)
        is_drv = fr["isDriving"]

        # Header
        cv2.rectangle(canvas, (0, 0), (W, 46), (22, 27, 38), -1)
        m_lbl = "REAL GTA 6 DRIVING CLIP (proof_063229.mp4)" if is_drv else "REAL GTA 6 WALKING CLIP (proof_063901.mp4)"
        hdr = f"LOCAL PAST-DATA REPLAY: {m_lbl}  |  t={fr['tSec']:4.1f}s  |  CoreML(Depth+YOLO+Sem)+S0: {fr['latencyMs']:4.1f}ms"
        cv2.putText(canvas, hdr, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (105, 245, 185), 2, cv2.LINE_AA)

        # ---- TOP-LEFT: Real GTA 6 Frame + YOLO Car/Person Boxes + S0 Steer Overlay (820x440) ----
        raw = cv2.imread(job["imagePath"])
        gx, gy, gw, gh = 14, 56, 820, 440
        g_img = cv2.resize(raw, (gw, gh))

        for b in fr["yoloBoxes"]:
            lbl = b["label"].lower()
            bx0, by0 = int(b["x"] * gw), int(b["y"] * gh)
            bx1, by1 = int((b["x"] + b["w"]) * gw), int((b["y"] + b["h"]) * gh)
            if lbl in ("car", "truck", "bus", "motorcycle"):
                col = (55, 225, 245)
                tag = f"CAR {b['conf']*100:.0f}%"
            elif lbl == "person":
                col = (245, 225, 65)
                tag = f"PERSON {b['conf']*100:.0f}%"
            else:
                continue
            cv2.rectangle(g_img, (bx0, by0), (bx1, by1), col, 2)
            cv2.putText(g_img, tag, (bx0, max(16, by0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # S0 Safe Steering Vector Arrow at bottom-center of real gameplay
        base_pt = (gw // 2, gh - 26)
        tip_x = int(gw // 2 + fr["steer"] * 125)
        tip_y = gh - (45 if fr["emergencyStop"] else 115)
        arr_col = (70, 75, 255) if fr["emergencyStop"] else (85, 255, 145)
        cv2.arrowedLine(g_img, base_pt, (tip_x, tip_y), arr_col, 4, tipLength=0.28)
        st_lbl = "S0 EMERGENCY BRAKE / YIELD" if fr["emergencyStop"] else f"S0 SAFE STEER {fr['steer']:+.2f} | GAS {fr['throttle']*100:.0f}% | BRK {fr['brake']*100:.0f}%"
        cv2.rectangle(g_img, (8, 8), (520, 36), (14, 18, 26), -1)
        cv2.putText(g_img, st_lbl, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, arr_col, 2, cv2.LINE_AA)

        canvas[gy:gy + gh, gx:gx + gw] = g_img
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (70, 84, 110), 1)

        # ---- BOTTOM-LEFT: Real DepthAnythingV2 Heatmap + Real ADE20K SemSeg + S0 Telemetry (820x204) ----
        by0_p, bh_p = 506, 202
        # Depth Heatmap (290x180)
        d_arr = np.array(fr["depth64x36"], dtype=np.uint8).reshape((36, 64))
        d_col = cv2.applyColorMap(cv2.resize(d_arr, (290, 172), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        canvas[by0_p + 24:by0_p + 196, 14:304] = d_col
        cv2.putText(canvas, "DepthAnythingV2 (Real ANE)", (18, by0_p + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 200, 120), 1, cv2.LINE_AA)

        # ADE20K Semantic Segmentation (290x172)
        s_arr = np.array(fr["sem64x64"], dtype=np.uint8).reshape((64, 64))
        s_col = cv2.resize(sem_color_overlay(s_arr), (290, 172), interpolation=cv2.INTER_NEAREST)
        canvas[by0_p + 24:by0_p + 196, 314:604] = s_col
        cv2.putText(canvas, "YOLO26-Sem ADE20K (Road/SW/Bldg)", (318, by0_p + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (130, 235, 175), 1, cv2.LINE_AA)

        # Telemetry Card (220x196)
        tx0 = 614
        cv2.rectangle(canvas, (tx0, by0_p), (834, by0_p + bh_p), (22, 27, 38), -1)
        cv2.rectangle(canvas, (tx0, by0_p), (834, by0_p + bh_p), (68, 82, 108), 1)
        lines = [
            f"MODE: {'DRIVING S0' if is_drv else 'WALKING S0'}",
            f"Map Road Cells: {fr['roadCells']}",
            f"Map SW Cells:   {fr['sidewalkCells']}",
            f"Map Bldg Cells: {fr['bldgCells']}",
            f"Tracked Ents:   {len(fr['mapEntities'])}",
            f"Clr Bldg: {fr['minBldg']:4.1f}m",
            f"Clr Car:  {fr['minCar']:4.1f}m",
            f"Clr Ped:  {fr['minPed']:4.1f}m",
        ]
        for li, ltxt in enumerate(lines):
            cv2.putText(canvas, ltxt, (tx0 + 10, by0_p + 24 + li * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 232, 245) if li > 0 else (110, 245, 195), 1, cv2.LINE_AA)

        # ---- RIGHT: Live Persistent 80x80 Semantic Environment Map (736x652) ----
        rx0, ry0, rw, rh = 848, 56, 738, 652
        cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (18, 20, 26), -1)
        cv2.putText(canvas, "LIVE PERSISTENT SEMANTIC ENVIRONMENT MAP (Built 100% from Real GTA 6 Depth+Sem+YOLO)",
                    (rx0 + 10, ry0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (115, 245, 215), 1, cv2.LINE_AA)

        map_sz = 560
        mx0, my0 = rx0 + (rw - map_sz) // 2, ry0 + 34
        grid_arr = np.array(fr["mapGrid"], dtype=np.uint8).reshape((80, 80))
        g_vis = cv2.resize(cell_lut[np.clip(grid_arr, 0, 5)], (map_sz, map_sz), interpolation=cv2.INTER_NEAREST)
        canvas[my0:my0 + map_sz, mx0:mx0 + map_sz] = g_vis

        def e2m(lat_m: float, fwd_m: float) -> Tuple[int, int]:
            return (int(mx0 + ((lat_m + 30.0) / 60.0) * map_sz), int(my0 + ((42.0 - fwd_m) / 60.0) * map_sz))

        ppm = map_sz / 60.0
        ego_p = e2m(0.0, 0.0)
        for rm in (10.0, 20.0, 30.0):
            cv2.circle(canvas, ego_p, int(rm * ppm), (55, 65, 82), 1, cv2.LINE_AA)

        # Depth hit points
        for hp in fr["depthHitPoints"]:
            pt = e2m(hp[0], hp[1])
            if mx0 <= pt[0] < mx0 + map_sz and my0 <= pt[1] < my0 + map_sz:
                cv2.circle(canvas, pt, 2, (235, 110, 255), -1)

        # S0 candidate safe arcs + selected neon-green trajectory!
        for arc in fr["safeArcs"]:
            if len(arc) >= 2:
                apts = np.array([e2m(pt[0], pt[1]) for pt in arc], dtype=np.int32)
                cv2.polylines(canvas, [apts], False, (90, 160, 125), 1, cv2.LINE_AA)
        if len(fr["selectedArc"]) >= 2:
            spts = np.array([e2m(pt[0], pt[1]) for pt in fr["selectedArc"]], dtype=np.int32)
            cv2.polylines(canvas, [spts], False, (80, 255, 145), 3, cv2.LINE_AA)

        # Tracked real GTA 6 Cars & Pedestrians!
        for ent in fr["mapEntities"]:
            kind, lat_m, fwd_m, _, hl, hw, vl, vf = ent
            pt = e2m(lat_m, fwd_m)
            if not (mx0 <= pt[0] < mx0 + map_sz and my0 <= pt[1] < my0 + map_sz):
                continue
            if int(kind) == 2:
                bw = max(6, int(hw * ppm))
                bh = max(10, int(hl * ppm))
                cv2.rectangle(canvas, (pt[0] - bw, pt[1] - bh), (pt[0] + bw, pt[1] + bh), (45, 205, 240), -1)
                cv2.rectangle(canvas, (pt[0] - bw, pt[1] - bh), (pt[0] + bw, pt[1] + bh), (255, 255, 255), 1)
                cv2.putText(canvas, f"CAR {fwd_m:.0f}m", (pt[0] + bw + 3, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 245, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, pt, int(1.1 * ppm), (45, 210, 255), 1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 5, (35, 230, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, f"PED {fwd_m:.0f}m", (pt[0] + 7, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 245, 255), 1, cv2.LINE_AA)

        # Ego box
        if is_drv:
            cv2.rectangle(canvas, (ego_p[0] - 9, ego_p[1] - 18), (ego_p[0] + 9, ego_p[1] + 18), (80, 245, 130), -1)
            cv2.rectangle(canvas, (ego_p[0] - 9, ego_p[1] - 18), (ego_p[0] + 9, ego_p[1] + 18), (255, 255, 255), 1)
        else:
            cv2.circle(canvas, ego_p, 6, (80, 245, 130), -1, cv2.LINE_AA)
            cv2.arrowedLine(canvas, ego_p, (ego_p[0], ego_p[1] - 16), (255, 255, 255), 2, tipLength=0.35)

        # Legend footer inside right panel
        ly = my0 + map_sz + 18
        leg = [
            ((54, 66, 196), "Building/Wall"), ((82, 92, 112), "Road"), ((52, 128, 78), "Sidewalk"),
            ((205, 130, 35), "Water"), ((45, 205, 240), "Real Car"), ((35, 230, 255), "Real Person"),
            ((80, 255, 145), "S0 Safe Path"),
        ]
        for li, (lcol, ltxt) in enumerate(leg):
            lx = rx0 + 16 + (li % 4) * 180
            lyy = ly + (li // 4) * 20
            cv2.rectangle(canvas, (lx, lyy), (lx + 12, lyy + 12), lcol, -1)
            cv2.putText(canvas, ltxt, (lx + 18, lyy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 242), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (70, 84, 110), 1)
        writer.write(canvas)
        if i in keyframe_indices:
            saved_kf.append(cv2.resize(canvas, (800, 360)))

    writer.release()
    compress_h264_mp4(out_mp4)

    if len(saved_kf) >= 4:
        top = np.hstack([saved_kf[0], saved_kf[1]])
        bot = np.hstack([saved_kf[2], saved_kf[3]])
        cv2.imwrite(str(out_sheet), np.vstack([top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    drv_vid = OUT_DIR / "proof_20261221_063229.mp4"
    wlk_vid = OUT_DIR / "proof_20261221_063901.mp4"
    if not drv_vid.exists() or not wlk_vid.exists():
        print(f"Missing past GTA 6 videos: {drv_vid}, {wlk_vid}")
        return 1

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        print("🎞️ Extracting real GTA 6 Driving (20s busy avenue) + Walking (16s streets/alleys) past frames...")
        jobs_drv = extract_clip_frames(drv_vid, start_s=115.0, duration_s=20.0, sample_fps=10.0,
                                       out_dir=td_path, prefix="drv", is_driving=True)
        jobs_wlk = extract_clip_frames(wlk_vid, start_s=65.0, duration_s=16.0, sample_fps=10.0,
                                       out_dir=td_path, prefix="wlk", is_driving=False)
        all_jobs = jobs_drv + jobs_wlk
        jobs_json = td_path / "jobs.json"
        out_json = td_path / "replay_out.json"
        jobs_json.write_text(json.dumps(all_jobs), encoding="utf-8")
        print(f"   Extracted {len(jobs_drv)} driving + {len(jobs_wlk)} walking = {len(all_jobs)} real GTA 6 frames in {time.time() - t0:.1f}s")

        harness = td_path / "main.swift"
        binary = td_path / "coreml_env_replay"
        harness.write_text(SWIFT_COREML_REPLAY, encoding="utf-8")
        print("🔨 Compiling Native Swift CoreML (DepthAnythingV2 + YOLO26n + ADE20K) + SemanticEnvMapAndS0 Replay Runner...")
        subprocess.run(["swiftc", "-O", str(NATIVE / "SemanticEnvMapAndS0.swift"), str(harness), "-o", str(binary)], check=True)

        t_inf = time.time()
        print("⚡ Running real CoreML ANE/GPU inference + SemanticEnvMap + S0 on past GTA 6 frames...")
        subprocess.run([str(binary), str(MODELS), str(jobs_json), str(out_json)], check=True)
        outs = json.loads(out_json.read_text(encoding="utf-8"))
        dt_inf = time.time() - t_inf
        print(f"✅ Processed {len(outs)} real GTA 6 frames in {dt_inf:.1f}s ({len(outs)/max(0.1,dt_inf):.1f} FPS offline acceleration!)")

        out_mp4 = OUT_DIR / "replay_real_gta6_env_map_s0.mp4"
        out_sheet = OUT_DIR / "replay_real_gta6_env_map_keyframes.jpg"
        render_real_replay_video(all_jobs, outs, out_mp4, out_sheet)
        print(f"🎬 Saved Real GTA 6 Replay Video: {out_mp4}")
        print(f"🖼️ Saved Keyframe Sheet:          {out_sheet}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
