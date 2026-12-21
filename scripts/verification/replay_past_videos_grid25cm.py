#!/usr/bin/env python3
"""
PS5AIStudio — Offline Past-Video Accelerated 25cm Dual-Frequency (LF Static / HF Dynamic) Grid Inference.

Replays MULTIPLE real past GTA 6 recordings from `logs/tuning_proofs/` through:
  1. Dense Farneback Optical-Flow Ego-Compensated Residual (High-Frequency motion cue)
  2. Production CoreML ANE/GPU:
     - `models/DepthAnythingV2SmallF16.mlmodelc`      (ANE 3D Depth)
     - `models/yolo26n.mlmodelc`                      (GPU Cars & People)
     - `models/yolo26n-sem-ade20k_fast64.mlmodelc`    (GPU Static Obstacles vs Roads)
  3. Production Swift `LocalCellGridMap.swift`:
     - 25cm/cell Grid (`±3.0m` 24×24 Core + `±9.0m` 72×72 Context)
     - Roads/Open Space LEFT BLANK (uncolored)
     - RED Low-Frequency Static Obstacles + Boundary Edge-Trace Points
     - Multi-Cell Cars (LF Stationary Interactable vs HF Moving Traffic)
     - Civilians (Yellow), Police (Red/Blue), Hostiles (Orange)

Produces:
  - `logs/tuning_proofs/replay_real_gta6_grid25cm_lf_hf.mp4`
  - `logs/tuning_proofs/replay_real_gta6_grid25cm_keyframes.jpg`
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import compress_h264_mp4
from sim_grid25cm_interact_and_edge import (
    BG_CELL_BLANK,
    COL_CAR_DOOR,
    COL_CAR_HF,
    COL_CAR_LF,
    COL_CIV,
    COL_HOSTILE,
    COL_NAV_GREEN,
    COL_POLICE_B,
    COL_RED_OBS,
    COL_WATER_LTBLUE,
    draw_control_sliders_bar,
    draw_grid_panel,
)

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources/PS5GeminiAgent/Native"
MODELS = ROOT / "models"
OUT_DIR = ROOT / "logs/tuning_proofs"

SWIFT_COREML_GRID25 = r'''
import Foundation
import CoreML
import Vision
import CoreVideo
import AppKit

struct ReplayJob: Codable {
    let clipId: Int
    let clipLabel: String
    let imagePath: String
    let isDriving: Bool
    let isWanted: Bool
    let tSec: Double
    let estForwardStepM: Double
    let estDeltaYawRad: Double
    let hfFlow64x36: [Float]
}

struct YoloBoxOut: Codable {
    let label: String
    let x: Double, y: Double, w: Double, h: Double, conf: Double
}

struct GridReplayFrameOut: Codable {
    let clipId: Int
    let clipLabel: String
    let imagePath: String
    let tSec: Double
    let isDriving: Bool
    let isWanted: Bool
    let latencyMs: Double
    let yoloBoxes: [YoloBoxOut]
    let depth64x36: [UInt8]
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let fullGridN: Int
    let fullCells: [UInt8]
    let fullFreq: [UInt8]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
    let edgeTrace: [[Double]]
    let lfObsCells: Int
    let hfDynCells: Int
    let totalCars: Int
    let interactableCars: Int
    let redStabilityIoU: Double
    let steerNorm: Double
    let throttleNorm: Double
    let brakeNorm: Double
    let speedMps: Double
    let shortTargetLatM: Double
    let shortTargetFwdM: Double
    let steerTargetOverlapPct: Double
    let selfScore: EnvGridSelfScore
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
                v = Float(base.advanced(by: sy * bpr).assumingMemoryBound(to: Float16.self)[sx])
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

let grid = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
var clipScorer = EnvGridSelfScorer()
var clipInteractCarsSeen = 0
var clipPeopleSeen = 0
var prevClipId = -1
var outputs: [GridReplayFrameOut] = []
outputs.reserveCapacity(jobs.count)

for (idx, job) in jobs.enumerated() {
    if job.clipId != prevClipId {
        grid.reset()
        clipScorer = EnvGridSelfScorer()
        clipInteractCarsSeen = 0
        clipPeopleSeen = 0
        prevClipId = job.clipId
    }
    guard let cg = loadCGImage(job.imagePath) else { continue }
    let t0 = CFAbsoluteTimeGetCurrent()

    let reqDepth = VNCoreMLRequest(model: vnDepth); reqDepth.imageCropAndScaleOption = .scaleFill
    let reqYolo = VNCoreMLRequest(model: vnYolo); reqYolo.imageCropAndScaleOption = .scaleFill
    let reqSem = VNCoreMLRequest(model: vnSem); reqSem.imageCropAndScaleOption = .scaleFill

    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try? handler.perform([reqDepth, reqYolo, reqSem])

    var depth214 = [Float](repeating: 0.25, count: 214 * 120)
    var depth64 = [UInt8](repeating: 0, count: 64 * 36)
    if let obs = reqDepth.results?.first as? VNPixelBufferObservation {
        let (d214, hm) = extractDepth214(obs.pixelBuffer)
        depth214 = d214; depth64 = hm
    }

    var sem64 = [UInt8](repeating: 255, count: 64 * 64)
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
            let x = Double(bb.minX), y = Double(1.0 - bb.maxY)
            let w = Double(bb.width), h = Double(bb.height)
            boxes.append(YoloBoxOut(label: top.identifier, x: x, y: y, w: w, h: h, conf: Double(top.confidence)))
            tupleBoxes.append((top.identifier, x, y, w, h, Double(top.confidence)))
        }
    }

    grid.ingestRealPerception(
        forwardStepM: job.estForwardStepM,
        lateralStepM: 0.0,
        deltaYawRad: job.estDeltaYawRad,
        depth214x120: depth214,
        sem64x64: sem64,
        hfFlow64x36: job.hfFlow64x36,
        yoloDetections: tupleBoxes,
        isDriving: job.isDriving,
        isWanted: job.isWanted,
        nowTs: job.tSec
    )

    // Plan live path: if walking and an interactable LF car is seen, plan path straight to its door cell;
    // otherwise plan forward blank-cell corridor avoiding red obstacles & moving cars!
    let recs = grid.entityRecords()
    let edgePts = grid.extractObstacleEdgeCells(maxDistM: 6.0)
    var goalLat = 0.0, goalFwd = 6.5
    var allowCarGoal = false
    if !job.isDriving {
        if let targetCar = recs.filter({ $0.kind == .vehicle && $0.interactable })
            .min(by: { hypot($0.doorLatM, $0.doorFwdM) < hypot($1.doorLatM, $1.doorFwdM) }) {
            goalLat = targetCar.doorLatM
            goalFwd = targetCar.doorFwdM
            allowCarGoal = true
        }
    }
    let path = grid.planCellPath(goalLatM: goalLat, goalFwdM: goalFwd, allowCarInteractGoal: allowCarGoal)
    let snap = grid.snapshot(timestamp: job.tSec, plannedPath: path, edgeTracePoints: edgePts)
    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    clipScorer.recordFrame(grid: grid, droveBoardedCarStepM: 0.0)
    clipInteractCarsSeen = max(clipInteractCarsSeen, snap.interactableCarsCount)
    for pr in recs where pr.kind == .person {
        clipPeopleSeen += 1
        let res = grid.attemptUnlockAndBoard(entityId: pr.id)
        clipScorer.recordPersonUnlockAttempt(result: res)
    }
    let liveScore = clipScorer.evaluate(
        isOfflineVideoOnly: true,
        observedInteractableCars: clipInteractCarsSeen,
        observedPeople: clipPeopleSeen
    )

    // Short-term target point + Ego steering/throttle/brake control signals for bottom slider bar & green nav overlay
    var shortT = (lat: goalLat, fwd: min(3.5, goalFwd))
    let lookD = job.isDriving ? 3.2 : 1.9
    for pt in path {
        if hypot(pt.latM, pt.fwdM) >= lookD {
            shortT = (pt.latM, pt.fwdM); break
        }
    }
    let targAng = atan2(shortT.lat, max(0.35, shortT.fwd))
    let cmdSteer = max(-1.0, min(1.0, targAng / 0.85))
    let nearBlocked = grid.isMoveBlockedByRedObstacle(stepLatM: shortT.lat * 0.45, stepFwdM: min(1.4, shortT.fwd * 0.45), bodyRadiusM: 0.30)
    let cmdBrake = nearBlocked ? 0.85 : 0.0
    let cmdThrottle = nearBlocked ? 0.0 : (job.isDriving ? max(0.25, min(0.85, 0.78 - abs(cmdSteer) * 0.35)) : 0.45)
    let estSpeedMps = max(0.0, job.estForwardStepM * 6.0)
    let alignPct = max(0.0, min(100.0, (1.0 - abs(cmdSteer * 0.85 - targAng) / 0.90) * 100.0))

    outputs.append(GridReplayFrameOut(
        clipId: job.clipId,
        clipLabel: job.clipLabel,
        imagePath: job.imagePath,
        tSec: job.tSec,
        isDriving: job.isDriving,
        isWanted: job.isWanted,
        latencyMs: dtMs,
        yoloBoxes: boxes,
        depth64x36: depth64,
        nearGridN: snap.nearGridN,
        nearCells: snap.nearCells,
        nearFreq: snap.nearFreqLayer,
        fullGridN: snap.fullGridN,
        fullCells: snap.fullCells,
        fullFreq: snap.fullFreqLayer,
        entities: snap.entities,
        plannedPath: snap.plannedPath,
        edgeTrace: snap.edgeTracePoints,
        lfObsCells: snap.lfStaticObstacleCells,
        hfDynCells: snap.hfDynamicCells,
        totalCars: snap.totalCarsDetected,
        interactableCars: snap.interactableCarsCount,
        redStabilityIoU: grid.lastRedStabilityIoU,
        steerNorm: cmdSteer,
        throttleNorm: cmdThrottle,
        brakeNorm: cmdBrake,
        speedMps: estSpeedMps,
        shortTargetLatM: shortT.lat,
        shortTargetFwdM: shortT.fwd,
        steerTargetOverlapPct: alignPct,
        selfScore: liveScore
    ))

    if (idx + 1) % 60 == 0 || idx + 1 == jobs.count {
        print(String(format: "  [%d/%d] %.1fms | LF_red=%d HF_dyn=%d cars=%d(int=%d)",
                     idx + 1, jobs.count, dtMs, snap.lfStaticObstacleCells, snap.hfDynamicCells, snap.totalCarsDetected, snap.interactableCarsCount))
    }
}

try! JSONEncoder().encode(outputs).write(to: URL(fileURLWithPath: outPath))
print("GRID25_REPLAY_DONE frames=\(outputs.count)")
'''


def extract_clip(
    clip_id: int,
    clip_label: str,
    video_path: Path,
    start_s: float,
    duration_s: float,
    sample_fps: float,
    out_dir: Path,
    is_driving: bool,
    is_wanted: bool,
    crop_tl_hud: bool = False,
) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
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
        if crop_tl_hud and frame.shape[1] >= 1200 and frame.shape[0] >= 700:
            # 1280x720 4-pane HUD composite -> top-left gameplay region is [0:518, 0:920]
            frame = frame[0:518, 0:920]

        img_p = out_dir / f"c{clip_id}_{i:04d}.jpg"
        cv2.imwrite(str(img_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)
        est_dyaw = 0.0
        est_fwd = 0.65 if is_driving else 0.16
        hf_flow_64x36 = [0.0] * (64 * 36)

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            med_dx = float(np.median(flow[16:44, 20:108, 0]))
            med_dy = float(np.median(flow[44:66, 36:92, 1]))
            est_dyaw = max(-0.18, min(0.18, -med_dx * 0.014))
            if is_driving:
                est_fwd = max(0.05, min(2.0, max(0.0, med_dy) * 0.25 + 0.22))
            else:
                est_fwd = max(0.02, min(0.42, max(0.0, med_dy) * 0.10 + 0.10))

            # Ego-compensated optical-flow residual -> highlights TRUE High-Frequency moving objects!
            res_dx = flow[:, :, 0] - np.median(flow[:, :, 0])
            res_dy = flow[:, :, 1] - np.median(flow[:, :, 1])
            mag = np.sqrt(res_dx * res_dx + res_dy * res_dy)
            # Downsample to 64x36 and normalize to 0..1 (residual >= 3.2 px/frame => 1.0 HF moving)
            mag_s = cv2.resize(mag, (64, 36), interpolation=cv2.INTER_AREA)
            norm_f = np.clip((mag_s - 0.85) / 2.6, 0.0, 1.0)
            hf_flow_64x36 = [round(float(v), 3) for v in norm_f.flatten()]

        prev_gray = gray
        jobs.append({
            "clipId": clip_id,
            "clipLabel": clip_label,
            "imagePath": str(img_p),
            "isDriving": is_driving,
            "isWanted": is_wanted,
            "tSec": round(i / sample_fps, 3),
            "estForwardStepM": round(est_fwd, 4),
            "estDeltaYawRad": round(est_dyaw, 4),
            "hfFlow64x36": hf_flow_64x36,
        })
    cap.release()
    return jobs


def render_replay_video(frames: List[Dict[str, Any]], jobs_by_path: Dict[str, Dict[str, Any]], out_mp4: Path, out_kf: Path) -> None:
    if not frames:
        return
    # Clean 1280x780 layout: Left = Real GTA 6 Gameplay (Green Nav Highlight) + Depth/Flow;
    # Right = Single LARGE ±3.0m (24x24 @ 25cm) BEV (backed by 12m internal memory!);
    # Bottom = Driving Control Signal Sliders Bar!
    W, H = 1280, 780
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (W, H))

    best_kf: Dict[int, Tuple[int, np.ndarray]] = {}

    for idx, fr in enumerate(frames):
        canvas = np.full((H, W, 3), (12, 14, 19), dtype=np.uint8)

        # Top bar
        sc = fr["selfScore"]
        cv2.rectangle(canvas, (0, 0), (W, 48), (20, 24, 34), -1)
        cv2.putText(
            canvas,
            f"REAL GTA 6 -> +/-3m BEV (12m Mem) | Score {sc['totalScore']:.1f}/100 [{sc['grade']}] | {fr['clipLabel']} | WallIoU={fr['redStabilityIoU']*100:.0f}% | {fr['latencyMs']:.0f}ms",
            (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 250, 255), 2, cv2.LINE_AA
        )

        # Left column: Real GTA 6 Gameplay (580x326) with Highlighted GREEN Navigation Route on-screen!
        raw = cv2.imread(fr["imagePath"])
        if raw is None:
            raw = np.zeros((326, 580, 3), dtype=np.uint8)
        cam = cv2.resize(raw, (580, 326), interpolation=cv2.INTER_AREA)

        # Highlight GPS/Navigation Route in Neon GREEN on BOTH minimap (bottom-left) AND forward road perspective!
        # 1) Perspective forward green navigation ribbon projected from plannedPath
        if len(fr["plannedPath"]) >= 2:
            ribbon_pts = []
            for pt in fr["plannedPath"]:
                lat_m, fwd_m = pt[0], pt[1]
                if 0.6 <= fwd_m <= 8.5:
                    u = 0.5 + (lat_m / max(1.2, fwd_m * 1.15)) * 0.48
                    v = 0.94 - min(0.42, (fwd_m - 0.6) * 0.052)
                    px = int(max(10, min(570, u * 580)))
                    py = int(max(150, min(318, v * 326)))
                    ribbon_pts.append((px, py))
            if len(ribbon_pts) >= 2:
                overlay = cam.copy()
                for i in range(len(ribbon_pts) - 1):
                    cv2.line(overlay, ribbon_pts[i], ribbon_pts[i + 1], (60, 235, 95), 12, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.35, cam, 0.65, 0, cam)
                for i in range(len(ribbon_pts) - 1):
                    cv2.line(cam, ribbon_pts[i], ribbon_pts[i + 1], COL_NAV_GREEN, 3, cv2.LINE_AA)
                # Short-term green target marker on gameplay screen
                tx, ty = ribbon_pts[min(len(ribbon_pts) - 1, 3)]
                cv2.circle(cam, (tx, ty), 8, COL_NAV_GREEN, 2, cv2.LINE_AA)

        # 2) Highlight cyan/teal GPS route pixels inside bottom-left GTA 6 minimap in neon GREEN
        mm = cam[222:318, 12:142]
        hsv_mm = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
        gps_mask = cv2.inRange(hsv_mm, (75, 90, 120), (112, 255, 255))
        mm[gps_mask > 0] = COL_NAV_GREEN
        cam[222:318, 12:142] = mm

        # Overlay YOLO detections with clear car/person/police colors
        for b in fr["yoloBoxes"]:
            x1 = int(b["x"] * 580); y1 = int(b["y"] * 326)
            x2 = int((b["x"] + b["w"]) * 580); y2 = int((b["y"] + b["h"]) * 326)
            lbl = b["label"].lower()
            if lbl in ("car", "truck", "bus", "motorcycle"):
                col = COL_CAR_LF
            elif lbl in ("person", "pedestrian"):
                col = COL_POLICE_B if fr["isWanted"] else COL_CIV
            else:
                col = (180, 180, 190)
            cv2.rectangle(cam, (x1, y1), (x2, y2), col, 2)
            tag = f"{b['label']} {b['conf']:.2f}"
            cv2.putText(cam, tag, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(cam, tag, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        canvas[56:56 + 326, 12:12 + 580] = cam
        cv2.rectangle(canvas, (12, 56), (12 + 580, 56 + 326), (85, 100, 125), 2)

        # Depth Heatmap (bottom-left-1)
        d_arr = np.array(fr["depth64x36"], dtype=np.uint8).reshape((36, 64))
        d_col = cv2.applyColorMap(cv2.resize(d_arr, (286, 160), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        cv2.putText(d_col, "ANE DepthAnythingV2 (LF Walls)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[392:392 + 160, 12:12 + 286] = d_col

        # HF Flow Residual Map (bottom-left-2)
        job_meta = jobs_by_path.get(fr["imagePath"])
        hf_arr = np.array(job_meta["hfFlow64x36"], dtype=np.float32).reshape((36, 64)) if job_meta else np.zeros((36, 64), dtype=np.float32)
        hf_u8 = np.clip(hf_arr * 255.0, 0, 255).astype(np.uint8)
        hf_col = cv2.applyColorMap(cv2.resize(hf_u8, (286, 160), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_TURBO)
        cv2.putText(hf_col, "HF Motion Residual (Moving Obj)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[392:392 + 160, 306:306 + 286] = hf_col

        # Bottom-left compact telemetry box
        cv2.rectangle(canvas, (12, 562), (592, 688), (20, 23, 31), -1)
        cv2.rectangle(canvas, (12, 562), (592, 688), (62, 74, 96), 1)
        mode_s = "DRIVING" if fr["isDriving"] else "WALKING"
        if fr["isWanted"]:
            mode_s += " + WANTED (POLICE)"
        cv2.putText(canvas, f"Mode: {mode_s}   |   Grid: 25cm/cell (Road = BLANK)", (24, 588), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"LF Static RED Obs: {fr['lfObsCells']} cells   |   HF Dynamic Layer: {fr['hfDynCells']} cells",
            (24, 616), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 250), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"Self-Score: WallStab {sc['staticObstacleStabilityScore']:.1f}/25 | Block {sc['obstacleBlockingScore']:.1f}/25 | CarInt {sc['carBoardToDriveScore']:.1f}/25 | NoUnlockPed {sc['personNonUnlockableScore']:.1f}/25",
            (24, 644), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (105, 255, 155), 1, cv2.LINE_AA
        )
        # Mini inline color key
        keys = [
            (COL_WATER_LTBLUE, "LTB:Water"),
            (COL_RED_OBS, "RED:Obs"),
            (COL_NAV_GREEN, "GRN:Nav"),
            (COL_CAR_LF, "CYN:Car"),
            (COL_CIV, "YEL:Ped"),
            (COL_POLICE_B, "RB:Cop"),
        ]
        kx = 24
        for col, txt in keys:
            cv2.rectangle(canvas, (kx, 660), (kx + 12, 674), col, -1)
            cv2.putText(canvas, txt, (kx + 16, 672), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (205, 215, 230), 1, cv2.LINE_AA)
            kx += 92

        st_pt = (fr["shortTargetLatM"], fr["shortTargetFwdM"])

        # Right Main Panel: Single LARGE crisp ±3.0m (24x24 @ 25cm/cell) BEV (backed by 12m internal memory!)
        p_near = draw_grid_panel(
            panel_size=504,
            grid_n=fr["nearGridN"],
            cells=fr["nearCells"],
            freq=fr["nearFreq"],
            half_extent_m=3.0,
            entities=fr["entities"],
            planned_path=fr["plannedPath"],
            edge_trace=fr["edgeTrace"],
            frame_idx=idx,
            title="BEV +/-3.0m (24x24 @ 25cm | Memory: +/-12m)",
            subtitle="Road=BLANK | Water=LT-BLUE | Obs=RED | Green=Nav+Target | White=Steer Arc",
            show_cell_coords=True,
            is_driving_boarded=fr["isDriving"],
            steer_norm=fr["steerNorm"],
            short_target=st_pt,
        )
        bx_off = 610
        canvas[54:54 + p_near.shape[0], bx_off:bx_off + p_near.shape[1]] = p_near

        # Compact entity summary strip directly under the single ±3m BEV
        cv2.rectangle(canvas, (610, 646), (W - 14, 690), (20, 23, 31), -1)
        cv2.rectangle(canvas, (610, 646), (W - 14, 690), (62, 74, 96), 1)
        ent_summary = []
        for e in fr["entities"][:4]:
            if e["kind"] == 2:
                fs = "HF" if e["frequency"] == 2 else "LF-INT"
                ent_summary.append(f"CAR#{e['id']}[{fs}]({e['latM']:+.1f},{e['fwdM']:+.1f})")
            else:
                rl = "COP" if e["personRole"] == 1 else ("AGG" if e["personRole"] == 2 else "PED")
                ent_summary.append(f"{rl}#{e['id']}[NO-INT]({e['latM']:+.1f},{e['fwdM']:+.1f})")
        ent_line = "12m Mem: " + ("  |  ".join(ent_summary) if ent_summary else "Clear Road")
        cv2.putText(canvas, ent_line[:86], (622, 673), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (230, 236, 248), 1, cv2.LINE_AA)

        # Bottom Driving Control Signal Sliders Bar
        draw_control_sliders_bar(
            canvas, y_top=696,
            steer_norm=fr["steerNorm"],
            throttle_norm=fr["throttleNorm"],
            brake_norm=fr["brakeNorm"],
            speed_mps=fr["speedMps"],
            overlap_pct=fr["steerTargetOverlapPct"],
            mode_tag="DRIVING" if fr["isDriving"] else "WALKING",
        )

        writer.write(canvas)

        cid = fr["clipId"]
        score = fr["totalCars"] * 12 + len(fr["entities"]) * 6 + min(40, fr["lfObsCells"]) + (15 if fr["tSec"] >= 2.0 else 0)
        if cid not in best_kf or score > best_kf[cid][0]:
            best_kf[cid] = (score, canvas.copy())

    writer.release()
    compress_h264_mp4(out_mp4)

    tiles = []
    for cid in [1, 2, 3, 4]:
        if cid in best_kf:
            tiles.append(cv2.resize(best_kf[cid][1], (640, 390), interpolation=cv2.INTER_AREA))
    while len(tiles) < 4:
        tiles.append(np.zeros((390, 640, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(str(out_kf), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clip_specs = [
        (1, "C1: Walking & Parked Cars (063901)", OUT_DIR / "proof_20261221_063901.mp4", 4.0, 14.0, 6.0, False, False, False),
        (2, "C2: Driving & Traffic (063229)", OUT_DIR / "proof_20261221_063229.mp4", 15.0, 14.0, 6.0, True, False, False),
        (3, "C3: Real Police Encounter (075201)", OUT_DIR / "proof_20261221_075201.mp4", 10.0, 10.0, 6.0, True, True, True),
        (4, "C4: Urban Walk & Walls (064302)", OUT_DIR / "proof_20261221_064302.mp4", 10.0, 12.0, 6.0, False, False, False),
    ]

    with tempfile.TemporaryDirectory(prefix="replay_grid25_") as td:
        tdir = Path(td)
        frames_dir = tdir / "frames"
        frames_dir.mkdir()
        jobs: List[Dict[str, Any]] = []
        for spec in clip_specs:
            cid, label, vpath, s0, dur, fps, drv, want, crop_hud = spec
            if not vpath.exists():
                continue
            jobs.extend(extract_clip(cid, label, vpath, s0, dur, fps, frames_dir, drv, want, crop_hud))

        if not jobs:
            print("No past GTA 6 videos found in logs/tuning_proofs/")
            return 1

        jobs_path = tdir / "jobs.json"
        out_json = tdir / "out.json"
        jobs_path.write_text(json.dumps(jobs), encoding="utf-8")

        swift_src = tdir / "main.swift"
        swift_bin = tdir / "replay_grid25"
        swift_src.write_text(SWIFT_COREML_GRID25, encoding="utf-8")

        t0 = time.time()
        c_res = subprocess.run([
            "swiftc", "-O",
            str(NATIVE / "SemanticEnvMapAndS0.swift"),
            str(NATIVE / "LocalCellGridMap.swift"),
            str(swift_src),
            "-o", str(swift_bin),
        ], capture_output=True, text=True)
        if c_res.returncode != 0:
            print("Swift compile error:\n" + c_res.stderr[-1200:])
            return 1

        r_res = subprocess.run([str(swift_bin), str(MODELS), str(jobs_path), str(out_json)], capture_output=True, text=True)
        if r_res.returncode != 0:
            print("CoreML replay error:\n" + r_res.stderr[-1000:])
            return 1

        frames_out = json.loads(out_json.read_text(encoding="utf-8"))
        dt = time.time() - t0
        avg_ms = sum(f["latencyMs"] for f in frames_out) / max(1, len(frames_out))
        max_cars = max((f["totalCars"] for f in frames_out), default=0)
        max_lf = max((f["lfObsCells"] for f in frames_out), default=0)
        max_hf = max((f["hfDynCells"] for f in frames_out), default=0)
        by_clip: Dict[int, Dict[str, Any]] = {}
        for f in frames_out:
            by_clip[f["clipId"]] = f
        clip_scores = " | ".join(
            f"C{cid}:{fr['selfScore']['totalScore']:.1f}[{fr['selfScore']['grade']}](IoU={fr['selfScore']['avgRedStabilityIoU']*100:.0f}%,intCar={fr['interactableCars']})"
            for cid, fr in sorted(by_clip.items())
        )
        print(f"Real GTA 6 Past-Video 25cm Grid Replay: {len(frames_out)} frames in {dt:.1f}s (avg {avg_ms:.1f}ms/frame | maxCars={max_cars} maxLF_red={max_lf} maxHF_dyn={max_hf})")
        print(f"Real-Video Self-Scores: {clip_scores}")

        jobs_by_path = {j["imagePath"]: j for j in jobs}
        out_mp4 = OUT_DIR / "replay_real_gta6_grid25cm_lf_hf.mp4"
        out_kf = OUT_DIR / "replay_real_gta6_grid25cm_keyframes.jpg"
        render_replay_video(frames_out, jobs_by_path, out_mp4, out_kf)
        print(f"Saved: {out_mp4.name} & {out_kf.name}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
