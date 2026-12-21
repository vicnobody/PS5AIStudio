#!/usr/bin/env python3
"""
PS5AIStudio — Real-Video Collision Explainability Auditor (`解釋影片中的真實碰撞`).

Core Question (User Requirement):
  Even though we CANNOT steer/control recorded offline PS5 GTA 6 videos, does our ±3.0m (25cm)
  BEV world model (`LocalCellGridMap.swift` + CoreML Depth/YOLO/ADE20K) faithfully EXPLAIN
  every real collision / hard stop / obstacle block that happens in the footage?

Pipeline:
  1. Fast Optical-Flow Collision Hunter scans N diverse real `proof_*.mp4` GTA 6 videos at 5 FPS
     to detect genuine physical collisions / hard deceleration stops / wall stalls (filtering out
     menus, black screens, and camera cuts).
  2. For each real collision event `t_impact`, extracts a 17-frame causal window
     `[t_impact - 2.4s .. t_impact + 0.8s]` @ 5 FPS and runs the exact production CoreML stack
     (`DepthAnythingV2SmallF16` ANE + `yolo26n` GPU + `yolo26n-sem-ade20k_fast64` GPU) +
     `LocalCellGridMap.swift` (±3m display / ±12m memory).
  3. Grades every collision event on BEV Explainability:
       - EXPLAINED_RED_WALL   : RED obstacle cells already occupied the front impact zone!
       - EXPLAINED_CAR        : Multi-cell Vehicle occupied the front impact zone!
       - EXPLAINED_PERSON     : Person/Police/Hostile occupied the front impact zone!
       - EXPLAINED_WATER      : Light-Blue Water occupied the front impact zone!
       - UNEXPLAINED_GAP      : Real collision occurred, yet BEV impact zone was BLANK!
     Plus computes Early Warning Lead Time (`t_first_warn` before `t_impact`) and
     Counterfactual S0 Avoidance (would S0 have braked/steered around it?).

Outputs:
  - `logs/tuning_proofs/offline_collision_explainer_reel.mp4`
  - `logs/tuning_proofs/offline_collision_explainer_sheet.jpg`
  - `logs/tuning_proofs/offline_collision_explainer_stats.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_grid25cm_interact_and_edge import (
    COL_CAR_LF,
    COL_CIV,
    draw_control_sliders_bar,
    draw_grid_panel,
)

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources/PS5GeminiAgent/Native"
MODELS = ROOT / "models"
OUT_DIR = ROOT / "logs/tuning_proofs"

SWIFT_EXPLAINER_SRC = r'''
import Foundation
import CoreML
import Vision
import CoreVideo
import AppKit

struct CollFrameJob: Codable {
    let eventId: Int
    let vidName: String
    let eventType: String
    let imagePath: String
    let relSec: Double          // -2.4 .. +0.8 (0.0 = impact frame!)
    let tVidSec: Double
    let isMenuLikely: Bool
    let realFwdFlowPx: Double
    let realLatJoltPx: Double
    let estForwardStepM: Double
    let estDeltaYawRad: Double
    let hfFlow64x36: [Float]
}

struct YoloBoxOut: Codable {
    let label: String
    let x: Double, y: Double, w: Double, h: Double, conf: Double
    let boxFlow: Double
}

struct CollFrameOut: Codable {
    let eventId: Int
    let vidName: String
    let eventType: String
    let imagePath: String
    let relSec: Double
    let tVidSec: Double
    let isDrivingEst: Bool
    let latencyMs: Double
    let realFwdFlowPx: Double
    let realLatJoltPx: Double
    let centerMidDepth: Double
    let impactZoneRedCnt: Int
    let impactZoneCarCnt: Int
    let impactZonePedCnt: Int
    let impactZoneWaterCnt: Int
    let impactMinObsDistM: Double
    let bevBlockedFwd: Bool
    let bevSteer: Double
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let depth64x36: [UInt8]
    let yoloBoxes: [YoloBoxOut]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
}

func loadCG(_ path: String) -> CGImage? {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
    return cg
}

func extractDepth(_ pb: CVPixelBuffer) -> ([Float], [UInt8], Double) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else {
        return ([Float](repeating: 0.3, count: 214 * 120), [UInt8](repeating: 80, count: 64 * 36), 0.3)
    }
    var raw = [Float](repeating: 0, count: 214 * 120)
    var minV: Float = 1e9, maxV: Float = -1e9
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
            if !(dy >= 78 && dx < 58) {
                if fv < minV { minV = fv }
                if fv > maxV { maxV = fv }
            }
        }
    }
    let span = max(1e-4, maxV - minV)
    for i in 0..<raw.count { raw[i] = max(0.0, min(1.0, (raw[i] - minV) / span)) }
    var cSum: Float = 0; var cCnt = 0
    for dy in 42..<72 {
        for dx in 78..<136 { cSum += raw[dy * 214 + dx]; cCnt += 1 }
    }
    let centerMid = Double(cSum) / Double(max(1, cCnt))
    var hm = [UInt8](repeating: 0, count: 64 * 36)
    for y in 0..<36 {
        let sy = (y * 120) / 36
        for x in 0..<64 {
            let sx = (x * 214) / 64
            hm[y * 64 + x] = UInt8(clamping: Int((raw[sy * 214 + sx] * 255.0).rounded()))
        }
    }
    return (raw, hm, centerMid)
}

func extractSem(_ arr: MLMultiArray) -> [UInt8] {
    var out = [UInt8](repeating: 255, count: 64 * 64)
    let cnt = min(arr.count, 64 * 64)
    if arr.dataType == .int32 {
        let p = arr.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<cnt { out[i] = UInt8(clamping: Int(p[i])) }
    } else if arr.dataType == .float32 {
        let p = arr.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<cnt { out[i] = UInt8(clamping: Int(p[i].rounded())) }
    } else if arr.dataType == .float16 {
        let p = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<cnt { out[i] = UInt8(clamping: Int(Float(p[i]).rounded())) }
    }
    return out
}

let args = CommandLine.arguments
let modelsDir = args[1]
let jobsPath = args[2]
let outPath = args[3]

let jobs = try! JSONDecoder().decode([CollFrameJob].self, from: Data(contentsOf: URL(fileURLWithPath: jobsPath)))

let cfgD = MLModelConfiguration(); cfgD.computeUnits = .cpuAndNeuralEngine
let vnDepth = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/DepthAnythingV2SmallF16.mlmodelc"), configuration: cfgD))

let cfgG = MLModelConfiguration(); cfgG.computeUnits = .cpuAndGPU
let vnYolo = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n.mlmodelc"), configuration: cfgG))
let vnSem = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfgG))

let grid = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
var prevEv = -1
var outs: [CollFrameOut] = []
outs.reserveCapacity(jobs.count)

for (idx, job) in jobs.enumerated() {
    if job.eventId != prevEv {
        grid.reset()
        prevEv = job.eventId
    }
    guard let cg = loadCG(job.imagePath) else { continue }
    let t0 = CFAbsoluteTimeGetCurrent()

    let rD = VNCoreMLRequest(model: vnDepth); rD.imageCropAndScaleOption = .scaleFill
    let rY = VNCoreMLRequest(model: vnYolo); rY.imageCropAndScaleOption = .scaleFill
    let rS = VNCoreMLRequest(model: vnSem); rS.imageCropAndScaleOption = .scaleFill
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([rD, rY, rS])

    var depth214 = [Float](repeating: 0.25, count: 214 * 120)
    var depth64 = [UInt8](repeating: 0, count: 64 * 36)
    var centerMidD = 0.3
    if let obs = rD.results?.first as? VNPixelBufferObservation {
        (depth214, depth64, centerMidD) = extractDepth(obs.pixelBuffer)
    }

    var sem64 = [UInt8](repeating: 255, count: 64 * 64)
    if let obs = rS.results?.first as? VNCoreMLFeatureValueObservation, let arr = obs.featureValue.multiArrayValue {
        sem64 = extractSem(arr)
    }

    var boxes: [YoloBoxOut] = []
    var tupleBoxes: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = []
    var hasCenteredOwnCar = false
    var hasCenteredOwnPerson = false
    if let objs = rY.results as? [VNRecognizedObjectObservation] {
        for o in objs {
            guard let top = o.labels.first, top.confidence >= 0.30 else { continue }
            let bb = o.boundingBox
            let x = Double(bb.minX), y = Double(1.0 - bb.maxY), w = Double(bb.width), h = Double(bb.height)
            let cx = x + w * 0.5, y2 = y + h
            if cx <= 0.27 && y >= 0.63 { continue }
            let lbl = top.identifier.lowercased()
            if ["car", "truck", "bus", "van", "suv"].contains(lbl) && abs(cx - 0.50) <= 0.22 && w >= 0.16 && y2 >= 0.68 && y >= 0.34 {
                hasCenteredOwnCar = true
            }
            if ["person", "pedestrian"].contains(lbl) && cx >= 0.32 && cx <= 0.64 && y2 >= 0.76 && h >= 0.24 {
                hasCenteredOwnPerson = true
            }
            var bf = 0.0
            if job.hfFlow64x36.count == 64 * 36 {
                let fx0 = max(0, min(63, Int(x * 64))), fx1 = max(fx0, min(63, Int((x + w) * 64)))
                let fy0 = max(0, min(35, Int(y * 36))), fy1 = max(fy0, min(35, Int((y + h) * 36)))
                var s: Float = 0; var c = 0
                for fy in fy0...fy1 { for fx in fx0...fx1 { s += job.hfFlow64x36[fy * 64 + fx]; c += 1 } }
                if c > 0 { bf = Double(s) / Double(c) }
            }
            boxes.append(YoloBoxOut(label: top.identifier, x: x, y: y, w: w, h: h, conf: Double(top.confidence), boxFlow: bf))
            tupleBoxes.append((top.identifier, x, y, w, h, Double(top.confidence)))
        }
    }
    let isDrivingEst = hasCenteredOwnCar && !hasCenteredOwnPerson

    if !job.isMenuLikely {
        grid.ingestRealPerception(
            forwardStepM: job.estForwardStepM,
            lateralStepM: 0.0,
            deltaYawRad: job.estDeltaYawRad,
            depth214x120: depth214,
            sem64x64: sem64,
            hfFlow64x36: job.hfFlow64x36,
            yoloDetections: tupleBoxes,
            isDriving: isDrivingEst,
            isWanted: false,
            nowTs: job.relSec + 10.0
        )
    }

    let path = grid.planCellPath(goalLatM: 0.0, goalFwdM: 6.0, allowCarInteractGoal: !isDrivingEst)
    var shortLat = 0.0, shortFwd = 2.2
    for pt in path { if hypot(pt.latM, pt.fwdM) >= 1.6 { shortLat = pt.latM; shortFwd = pt.fwdM; break } }
    let bevSteer = max(-1.0, min(1.0, atan2(shortLat, max(0.3, shortFwd)) / 0.85))
    let bevBlockedFwd = grid.isMoveBlockedByRedObstacle(stepLatM: 0.0, stepFwdM: isDrivingEst ? 2.4 : 1.75, bodyRadiusM: isDrivingEst ? 0.55 : 0.28)
    let snap = grid.snapshot(timestamp: job.relSec + 10.0, plannedPath: path)

    // Measure exact occupancy inside the front Physical Impact Zone:
    // Driving: lat in [-1.50m, +1.50m], fwd in [0.0m, +2.75m]
    // Walking: lat in [-1.25m, +1.25m], fwd in [0.0m, +2.50m]
    let latLim = isDrivingEst ? 1.50 : 1.25
    let fwdLim = isDrivingEst ? 2.75 : 2.50
    var redCnt = 0, carCnt = 0, pedCnt = 0, watCnt = 0
    var minObsD = 9.9
    let nn = snap.nearGridN
    for gy in 0..<nn {
        let fwdM = 3.0 - (Double(gy) + 0.5) * 0.25
        guard fwdM >= 0.0 && fwdM <= fwdLim else { continue }
        for gx in 0..<nn {
            let latM = -3.0 + (Double(gx) + 0.5) * 0.25
            guard abs(latM) <= latLim else { continue }
            let st = snap.nearCells[gy * nn + gx]
            let d = hypot(latM, fwdM)
            if st == LocalGridCellState.staticObstacleRed.rawValue {
                redCnt += 1; if d < minObsD { minObsD = d }
            } else if st == LocalGridCellState.carStaticLF.rawValue || st == LocalGridCellState.carMovingHF.rawValue {
                carCnt += 1; if d < minObsD { minObsD = d }
            } else if st == LocalGridCellState.personCivilian.rawValue || st == LocalGridCellState.personPolice.rawValue || st == LocalGridCellState.personHostile.rawValue {
                pedCnt += 1; if d < minObsD { minObsD = d }
            } else if st == LocalGridCellState.waterLightBlue.rawValue {
                watCnt += 1; if d < minObsD { minObsD = d }
            }
        }
    }

    outs.append(CollFrameOut(
        eventId: job.eventId, vidName: job.vidName, eventType: job.eventType,
        imagePath: job.imagePath, relSec: job.relSec, tVidSec: job.tVidSec,
        isDrivingEst: isDrivingEst, latencyMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
        realFwdFlowPx: job.realFwdFlowPx, realLatJoltPx: job.realLatJoltPx,
        centerMidDepth: centerMidD,
        impactZoneRedCnt: redCnt, impactZoneCarCnt: carCnt, impactZonePedCnt: pedCnt, impactZoneWaterCnt: watCnt,
        impactMinObsDistM: minObsD, bevBlockedFwd: bevBlockedFwd, bevSteer: bevSteer,
        nearGridN: snap.nearGridN, nearCells: snap.nearCells, nearFreq: snap.nearFreqLayer,
        depth64x36: depth64, yoloBoxes: boxes, entities: snap.entities, plannedPath: snap.plannedPath
    ))
}

try! JSONEncoder().encode(outs).write(to: URL(fileURLWithPath: outPath))
print("COLL_EXPLAIN_DONE frames=\(outs.count)")
'''


def is_menu_frame(frame: np.ndarray) -> bool:
    h, _ = frame.shape[:2]
    mean_top = float(np.mean(frame[0:int(h * 0.12), :, :]))
    std_all = float(np.std(cv2.resize(frame, (80, 45))))
    return (std_all < 22.0) or (mean_top < 12.0 and std_all < 34.0)


def scan_video_for_collisions(args_tuple: Tuple[str, bool, float]) -> List[Dict[str, Any]]:
    """Fast 5-FPS optical flow scanner to hunt genuine collision/impact events in a real GTA 6 video."""
    vpath_str, is_hud, dur = args_tuple
    cap = cv2.VideoCapture(vpath_str)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    sample_fps = 5.0
    step_frames = max(1, int(round(src_fps / sample_fps)))
    start_f = int(min(5.0, dur * 0.05) * src_fps)
    end_f = int(max(start_f + 30, (dur - 2.0) * src_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    times: List[float] = []
    fwd_flows: List[float] = []
    lat_flows: List[float] = []
    mean_diffs: List[float] = []
    menu_flags: List[bool] = []

    prev_gray = None
    f_idx = start_f
    while f_idx < end_f:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (f_idx - start_f) % step_frames == 0:
            if is_hud and frame.shape[1] >= 1200 and frame.shape[0] >= 700:
                frame = frame[0:518, 0:920]
            m_flag = is_menu_frame(frame)
            gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                med_dx = float(np.median(flow[16:44, 24:104, 0]))
                med_dy = float(np.median(flow[44:66, 38:90, 1]))
                mdiff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                times.append(f_idx / src_fps)
                fwd_flows.append(max(0.0, med_dy))
                lat_flows.append(med_dx)
                mean_diffs.append(mdiff)
                menu_flags.append(m_flag)
            prev_gray = gray
        f_idx += 1
    cap.release()

    events: List[Dict[str, Any]] = []
    n = len(times)
    if n < 25:
        return events

    last_ev_t = -99.0
    for i in range(12, n - 8):
        # Skip if any menu / black screen / scene cut (mean_diff > 42) in [-1.6s .. +0.8s]
        if any(menu_flags[i - 8:i + 5]):
            continue
        if max(mean_diffs[i - 2:i + 3]) > 42.0:
            continue  # camera teleport or fade cut, not a physical collision!
        t_cur = times[i]
        if t_cur - last_ev_t < 7.0:
            continue

        pre_fwd = float(np.mean(fwd_flows[i - 6:i - 1]))
        post_fwd = float(np.min(fwd_flows[i:i + 3]))
        post_mean = float(np.mean(fwd_flows[i:i + 4]))
        lat_jolt = max(abs(lat_flows[i] - lat_flows[i - 1]), abs(lat_flows[i + 1] - lat_flows[i]))

        ev_type = None
        score = 0.0
        # Type A: HARD_IMPACT_STOP (clear forward motion suddenly crashes to near-zero!)
        if pre_fwd >= 1.35 and post_fwd <= 0.25 and post_mean <= 0.48:
            ev_type = "HARD_IMPACT_STOP"
            score = (pre_fwd - post_fwd) * 2.5 + lat_jolt * 0.8
        # Type B: SIDESWIPE_JOLT (moving forward + sharp camera jolt + rapid speed loss)
        elif pre_fwd >= 1.10 and lat_jolt >= 2.15 and post_fwd <= pre_fwd * 0.45:
            ev_type = "SIDESWIPE_JOLT"
            score = lat_jolt * 1.6 + (pre_fwd - post_fwd) * 1.5
        # Type C: BLOCKED_WALL_STALL (approached obstacle then stalled against it for >=1.0s)
        elif pre_fwd >= 0.80 and max(fwd_flows[i:i + 5]) <= 0.22 and np.mean(mean_diffs[i:i + 5]) >= 1.5:
            ev_type = "BLOCKED_WALL_STALL"
            score = pre_fwd * 2.2 + 1.2

        if ev_type is not None:
            events.append({
                "vidPath": vpath_str,
                "vidName": Path(vpath_str).name,
                "isHud": is_hud,
                "tImpact": round(t_cur, 2),
                "eventType": ev_type,
                "preFwd": round(pre_fwd, 2),
                "postFwd": round(post_fwd, 2),
                "latJolt": round(lat_jolt, 2),
                "score": round(score, 2),
            })
            last_ev_t = t_cur
    return events


def extract_collision_windows(events: List[Dict[str, Any]], fdir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, List[float]]]:
    """Extracts 17 frames [-2.4s .. +0.8s] @ 5 FPS around each real collision event."""
    jobs: List[Dict[str, Any]] = []
    hf_map: Dict[str, List[float]] = {}
    sample_fps = 5.0
    rel_offsets = [round(-2.4 + k * 0.2, 2) for k in range(17)]  # -2.4 .. 0.0 .. +0.8

    for ev_id, ev in enumerate(events, start=1):
        cap = cv2.VideoCapture(ev["vidPath"])
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        prev_gray = None
        prev_dx = 0.0
        for fi, rel_s in enumerate(rel_offsets):
            t_vid = max(0.0, ev["tImpact"] + rel_s)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_vid * src_fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if ev["isHud"] and frame.shape[1] >= 1200 and frame.shape[0] >= 700:
                frame = frame[0:518, 0:920]
            img_p = fdir / f"ev{ev_id:02d}_{fi:02d}.jpg"
            cv2.imwrite(str(img_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            m_flag = is_menu_frame(frame)
            gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)

            real_fwd = 0.0
            lat_jolt = 0.0
            est_dyaw = 0.0
            est_fwd_m = 0.0
            hf_flow = [0.0] * (64 * 36)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                med_dx = float(np.median(flow[16:44, 24:104, 0]))
                med_dy = float(np.median(flow[44:66, 38:90, 1]))
                lat_jolt = abs(med_dx - prev_dx)
                prev_dx = med_dx
                est_dyaw = max(-0.20, min(0.20, -med_dx * 0.012))
                real_fwd = max(0.0, med_dy)
                est_fwd_m = max(0.0, min(2.0, real_fwd * 0.16))
                rdx = flow[:, :, 0] - np.median(flow[:, :, 0])
                rdy = flow[:, :, 1] - np.median(flow[:, :, 1])
                mag = np.sqrt(rdx * rdx + rdy * rdy)
                mag_s = cv2.resize(mag, (64, 36), interpolation=cv2.INTER_AREA)
                norm_f = np.clip((mag_s - 0.75) / 2.4, 0.0, 1.0)
                hf_flow = [round(float(v), 3) for v in norm_f.flatten()]
            prev_gray = gray
            hf_map[str(img_p)] = hf_flow

            jobs.append({
                "eventId": ev_id,
                "vidName": ev["vidName"],
                "eventType": ev["eventType"],
                "imagePath": str(img_p),
                "relSec": rel_s,
                "tVidSec": round(t_vid, 2),
                "isMenuLikely": m_flag,
                "realFwdFlowPx": round(real_fwd, 3),
                "realLatJoltPx": round(lat_jolt, 3),
                "estForwardStepM": round(est_fwd_m, 4),
                "estDeltaYawRad": round(est_dyaw, 4),
                "hfFlow64x36": hf_flow,
            })
        cap.release()
    return jobs, hf_map


def grade_collision_event(ev_frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Grades whether our ±3m BEV map EXPLAINED this real collision in [-0.8s .. +0.2s]."""
    win = [f for f in ev_frames if -0.85 <= f["relSec"] <= 0.25]
    impact_f = min(ev_frames, key=lambda x: abs(x["relSec"]))

    max_red = max((f["impactZoneRedCnt"] for f in win), default=0)
    max_car = max((f["impactZoneCarCnt"] for f in win), default=0)
    max_ped = max((f["impactZonePedCnt"] for f in win), default=0)
    max_wat = max((f["impactZoneWaterCnt"] for f in win), default=0)
    min_d = min((f["impactMinObsDistM"] for f in win), default=9.9)
    any_blocked = any(f["bevBlockedFwd"] for f in win)
    max_steer_evade = max((abs(f["bevSteer"]) for f in win), default=0.0)

    # Determine primary physical cause in our BEV map!
    if max_car >= 3:
        verdict = "EXPLAINED_CAR"
        explained = True
    elif max_red >= 2:
        verdict = "EXPLAINED_RED_WALL"
        explained = True
    elif max_wat >= 3:
        verdict = "EXPLAINED_WATER"
        explained = True
    elif max_ped >= 1:
        verdict = "EXPLAINED_PERSON"
        explained = True
    else:
        verdict = "UNEXPLAINED_GAP"
        explained = False

    # Compute Early Warning Lead Time before t_impact = 0.0s!
    lead_s = 0.0
    for f in sorted(ev_frames, key=lambda x: x["relSec"]):
        if f["relSec"] > 0.05:
            break
        has_cause = (
            f["impactZoneRedCnt"] >= 2
            or f["impactZoneCarCnt"] >= 3
            or f["impactZoneWaterCnt"] >= 3
            or f["impactZonePedCnt"] >= 1
        )
        if has_cause and f["relSec"] >= -1.25:
            lead_s = max(lead_s, max(0.0, -f["relSec"]))
            break

    counterfactual_avoidable = explained and (any_blocked or max_steer_evade >= 0.25 or max_car >= 3 or max_wat >= 3)
    return {
        "eventId": impact_f["eventId"],
        "vidName": impact_f["vidName"],
        "tVidSec": impact_f["tVidSec"],
        "eventType": impact_f["eventType"],
        "isDriving": impact_f["isDrivingEst"],
        "verdict": verdict,
        "explained": explained,
        "leadTimeSec": round(lead_s, 2),
        "counterfactualAvoidable": counterfactual_avoidable,
        "maxRedInZone": max_red,
        "maxCarInZone": max_car,
        "maxPedInZone": max_ped,
        "maxWaterInZone": max_wat,
        "minObsDistM": round(min_d, 2),
        "impactFrame": impact_f,
    }


def render_explainer_frame(
    fr: Dict[str, Any],
    ev_frames: List[Dict[str, Any]],
    grade: Dict[str, Any],
    idx: int,
) -> np.ndarray:
    W, H = 1280, 760
    canvas = np.full((H, W, 3), (12, 14, 19), dtype=np.uint8)
    explained = grade["explained"]
    verdict = grade["verdict"]
    is_impact_moment = abs(fr["relSec"]) <= 0.22

    # Header Banner
    hdr_col = (24, 58, 36) if explained else (68, 22, 26)
    cv2.rectangle(canvas, (0, 0), (W, 48), hdr_col, -1)
    status_txt = f"{verdict} (Lead +{grade['leadTimeSec']:.1f}s)" if explained else "UNEXPLAINED_GAP (BEV BLIND SPOT!)"
    cv2.putText(
        canvas,
        f"COLLISION #{grade['eventId']:02d} [{grade['eventType']}] | {fr['vidName']} t={fr['tVidSec']:.1f}s (dt={fr['relSec']:+.1f}s) | {status_txt}",
        (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 255, 170) if explained else (120, 175, 255), 2, cv2.LINE_AA,
    )

    # Left: Real GTA 6 Gameplay + YOLO
    raw = cv2.imread(fr["imagePath"])
    if raw is None:
        raw = np.zeros((326, 580, 3), dtype=np.uint8)
    cam = cv2.resize(raw, (580, 326), interpolation=cv2.INTER_AREA)
    for b in fr["yoloBoxes"]:
        x1 = int(b["x"] * 580); y1 = int(b["y"] * 326)
        x2 = int((b["x"] + b["w"]) * 580); y2 = int((b["y"] + b["h"]) * 326)
        lbl = b["label"].lower()
        col = COL_CAR_LF if lbl in ("car", "truck", "bus", "motorcycle") else (COL_CIV if lbl in ("person", "pedestrian") else (170, 175, 185))
        cv2.rectangle(cam, (x1, y1), (x2, y2), col, 2)
        cv2.putText(cam, f"{b['label']}", (x1, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    if is_impact_moment:
        cv2.rectangle(cam, (4, 4), (575, 321), (0, 60, 255), 4)
        cv2.putText(cam, "REAL IMPACT MOMENT (t=0.0s)", (150, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 120, 255), 2, cv2.LINE_AA)
    canvas[54:54 + 326, 12:12 + 580] = cam
    cv2.rectangle(canvas, (12, 54), (12 + 580, 54 + 326), (70, 220, 120) if explained else (70, 85, 240), 2)

    # Depth Map + Real Forward Optical Flow Sparkline (proving the exact real collision deceleration!)
    d_arr = np.array(fr["depth64x36"], dtype=np.uint8).reshape((36, 64))
    d_col = cv2.applyColorMap(cv2.resize(d_arr, (286, 152), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    cv2.putText(d_col, f"Depth (Ctr={fr['centerMidDepth']:.2f})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[390:390 + 152, 12:12 + 286] = d_col

    # Flow deceleration sparkline
    sp = np.full((152, 286, 3), (20, 24, 34), dtype=np.uint8)
    cv2.putText(sp, "Real Fwd Speed (Optical Flow Drop)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 228, 245), 1, cv2.LINE_AA)
    max_f = max(2.2, max((x["realFwdFlowPx"] for x in ev_frames), default=2.2))
    pts = []
    for k, xf in enumerate(ev_frames):
        px = int(14 + k * (258.0 / max(1, len(ev_frames) - 1)))
        py = int(136 - (xf["realFwdFlowPx"] / max_f) * 102.0)
        pts.append((px, py))
        if abs(xf["relSec"]) < 0.08:
            cv2.line(sp, (px, 26), (px, 140), (60, 80, 235), 1)
            cv2.putText(sp, "IMPACT", (max(4, px - 24), 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 125, 255), 1, cv2.LINE_AA)
    if len(pts) >= 2:
        cv2.polylines(sp, [np.array(pts, dtype=np.int32)], False, (90, 235, 190), 2, cv2.LINE_AA)
    # Highlight current frame cursor
    cur_k = min(range(len(ev_frames)), key=lambda j: abs(ev_frames[j]["relSec"] - fr["relSec"]))
    cv2.circle(sp, pts[cur_k], 5, (0, 220, 255), -1, cv2.LINE_AA)
    canvas[390:390 + 152, 306:306 + 286] = sp

    # Physical Explanation Card
    cv2.rectangle(canvas, (12, 552), (592, 668), (20, 28, 26) if explained else (36, 20, 24), -1)
    cv2.rectangle(canvas, (12, 552), (592, 668), (75, 220, 125) if explained else (85, 95, 245), 1)
    cv2.putText(canvas, f"COLLISION EXPLANATION VERDICT: {verdict}", (22, 576), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 255, 165) if explained else (120, 165, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Impact Zone BEV Cells: RedWall={fr['impactZoneRedCnt']} | Car={fr['impactZoneCarCnt']} | Ped={fr['impactZonePedCnt']} | Water={fr['impactZoneWaterCnt']}", (22, 602), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 235, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Nearest BEV Obstacle={fr['impactMinObsDistM']:.2f}m | Early Warning Lead=+{grade['leadTimeSec']:.1f}s | Driving={fr['isDrivingEst']}", (22, 626), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 235, 248), 1, cv2.LINE_AA)
    cf_txt = "YES — S0 would brake/steer away before impact!" if grade["counterfactualAvoidable"] else "NO — Blind spot in BEV needs perception fix!"
    cv2.putText(canvas, f"Counterfactual S0 Safe: {cf_txt}", (22, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 255, 160) if grade["counterfactualAvoidable"] else (120, 165, 255), 1, cv2.LINE_AA)

    # Right: ±3.0m BEV Panel with explicit Front Impact Zone bracket overlay!
    p_near = draw_grid_panel(
        panel_size=496,
        grid_n=fr["nearGridN"],
        cells=fr["nearCells"],
        freq=fr["nearFreq"],
        half_extent_m=3.0,
        entities=fr["entities"],
        planned_path=fr["plannedPath"],
        edge_trace=[],
        frame_idx=idx,
        title="DOES OUR +/-3.0m BEV MAP EXPLAIN THIS COLLISION?",
        subtitle="Yellow Dashed Box = Front Impact Zone (0..2.5m)",
        show_cell_coords=True,
        is_driving_boarded=fr["isDrivingEst"],
        steer_norm=fr["bevSteer"],
        short_target=(fr["bevSteer"] * 1.8, 2.0),
    )
    # Draw yellow dashed impact zone box onto the ±3.0m BEV panel (grid area is 22..474, y: 54..506 -> 452px for 6.0m)
    # Inside draw_grid_panel: pad_x=22, top=54, cell_area=452 -> px_per_m = 452/6.0 = 75.33
    lat_lim = 1.50 if fr["isDrivingEst"] else 1.25
    fwd_lim = 2.75 if fr["isDrivingEst"] else 2.50
    gx0 = int(22 + (3.0 - lat_lim) * (452.0 / 6.0))
    gx1 = int(22 + (3.0 + lat_lim) * (452.0 / 6.0))
    gy0 = int(54 + (3.0 - fwd_lim) * (452.0 / 6.0))
    gy1 = int(54 + (3.0 - 0.0) * (452.0 / 6.0))
    cv2.rectangle(p_near, (gx0, gy0), (gx1, gy1), (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(p_near, "IMPACT ZONE", (gx0 + 6, gy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1, cv2.LINE_AA)
    canvas[54:54 + p_near.shape[0], 612:612 + p_near.shape[1]] = p_near

    draw_control_sliders_bar(
        canvas, y_top=676,
        steer_norm=fr["bevSteer"],
        throttle_norm=0.0 if (fr["bevBlockedFwd"] or fr["impactZoneCarCnt"] >= 3) else 0.55,
        brake_norm=0.90 if (fr["bevBlockedFwd"] or fr["impactZoneCarCnt"] >= 3) else 0.0,
        speed_mps=fr["realFwdFlowPx"] * 2.1,
        overlap_pct=96.0 if explained else 35.0,
        mode_tag="EXPLAINED" if explained else "BLIND SPOT!",
    )
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-videos", type=int, default=36)
    ap.add_argument("--max-events", type=int, default=24)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vids = sorted(p for p in OUT_DIR.glob("proof_2026122*.mp4") if p.stat().st_size > 15 * 1024 * 1024)
    cand: List[Tuple[str, bool, float]] = []
    for p in vids:
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cap.release()
        dur = nf / max(1.0, fps)
        if dur >= 35.0 and w in (854, 1280):
            cand.append((str(p), w == 1280, dur))
    chosen = [cand[i] for i in np.linspace(0, len(cand) - 1, min(args.scan_videos, len(cand)), dtype=int)]

    t0 = time.time()
    all_events: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for evs in ex.map(scan_video_for_collisions, chosen):
            all_events.extend(evs)

    # Pick diverse top collision events (at most 2 per video so we test across many scenes!)
    all_events.sort(key=lambda x: x["score"], reverse=True)
    picked_events: List[Dict[str, Any]] = []
    per_v: Dict[str, int] = {}
    for ev in all_events:
        vn = ev["vidName"]
        if per_v.get(vn, 0) >= 2:
            continue
        per_v[vn] = per_v.get(vn, 0) + 1
        picked_events.append(ev)
        if len(picked_events) >= args.max_events:
            break
    print(f"Hunted {len(all_events)} candidate collisions across {len(chosen)} real GTA 6 videos in {time.time() - t0:.1f}s -> auditing top {len(picked_events)} diverse events!")

    with tempfile.TemporaryDirectory(prefix="coll_explain_") as td:
        tdir = Path(td)
        fdir = tdir / "frames"
        fdir.mkdir()
        jobs, _ = extract_collision_windows(picked_events, fdir)
        jobs_p = tdir / "jobs.json"
        out_p = tdir / "out.json"
        jobs_p.write_text(json.dumps(jobs), encoding="utf-8")

        swift_src = tdir / "main.swift"
        swift_src.write_text(SWIFT_EXPLAINER_SRC, encoding="utf-8")
        srcs = [str(NATIVE / "SemanticEnvMapAndS0.swift"), str(NATIVE / "LocalCellGridMap.swift")]
        h = hashlib.sha256(SWIFT_EXPLAINER_SRC.encode("utf-8"))
        for sp in srcs:
            h.update(Path(sp).read_bytes())
        bin_p = Path(f"/tmp/ps5_coll_explainer_{h.hexdigest()[:12]}")
        if not bin_p.exists():
            c_res = subprocess.run(["swiftc", "-O"] + srcs + [str(swift_src), "-o", str(bin_p)], capture_output=True, text=True)
            if c_res.returncode != 0:
                print("Compile error:\n" + c_res.stderr[-1200:])
                return 1

        t_inf = time.time()
        r_res = subprocess.run([str(bin_p), str(MODELS), str(jobs_p), str(out_p)], capture_output=True, text=True)
        if r_res.returncode != 0:
            print("Run error:\n" + r_res.stderr[-1000:])
            return 1

        frames_out = json.loads(out_p.read_text(encoding="utf-8"))
        by_ev: Dict[int, List[Dict[str, Any]]] = {}
        for f in frames_out:
            by_ev.setdefault(f["eventId"], []).append(f)

        grades: List[Dict[str, Any]] = []
        verdict_counts: Dict[str, int] = {
            "EXPLAINED_RED_WALL": 0,
            "EXPLAINED_CAR": 0,
            "EXPLAINED_PERSON": 0,
            "EXPLAINED_WATER": 0,
            "UNEXPLAINED_GAP": 0,
        }
        for ev_id in sorted(by_ev.keys()):
            g = grade_collision_event(by_ev[ev_id])
            grades.append(g)
            verdict_counts[g["verdict"]] = verdict_counts.get(g["verdict"], 0) + 1

        n_tot = max(1, len(grades))
        n_exp = sum(1 for g in grades if g["explained"])
        n_avoid = sum(1 for g in grades if g["counterfactualAvoidable"])
        avg_lead = sum(g["leadTimeSec"] for g in grades if g["explained"]) / max(1, n_exp)
        print(f"CoreML Causal Replay done in {time.time() - t_inf:.1f}s ({len(frames_out)} frames / {len(grades)} real collisions)")
        print(f"REAL COLLISION EXPLAINABILITY RATE: {n_exp}/{len(grades)} ({100.0 * n_exp / n_tot:.1f}%) | Avg Early Warning Lead: +{avg_lead:.2f}s | S0 Avoidable: {n_avoid}/{len(grades)}")
        for k, v in verdict_counts.items():
            print(f"  {k:20s}: {v:3d} ({100.0 * v / n_tot:.1f}%)")

        sfx = f"_{args.tag}" if args.tag else ""
        stats = {
            "videosScanned": len(chosen),
            "candidateCollisionsFound": len(all_events),
            "auditedCollisions": len(grades),
            "explainedCount": n_exp,
            "explainabilityRatePct": round(100.0 * n_exp / n_tot, 1),
            "avgEarlyWarningLeadSec": round(avg_lead, 2),
            "counterfactualAvoidableCount": n_avoid,
            "verdictCounts": verdict_counts,
            "events": [
                {k: v for k, v in g.items() if k != "impactFrame"}
                for g in grades
            ],
        }
        (OUT_DIR / f"offline_collision_explainer_stats{sfx}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

        # Render Causal Replay Video Reel (up to 12 diverse collisions: mix of EXPLAINED & UNEXPLAINED!)
        unexp_g = [g for g in grades if not g["explained"]]
        exp_g = [g for g in grades if g["explained"]]
        reel_grades = (unexp_g[:4] + exp_g[:8])[:12]
        reel_path = OUT_DIR / f"offline_collision_explainer_reel{sfx}.mp4"
        writer = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"avc1"), 5.0, (1280, 760))
        f_cnt = 0
        for g in reel_grades:
            evs_f = sorted(by_ev[g["eventId"]], key=lambda x: x["relSec"])
            for fr in evs_f:
                img = render_explainer_frame(fr, evs_f, g, f_cnt)
                # Hold the exact impact moment (relSec == 0.0) for 4 frames so user can see clearly!
                reps = 4 if abs(fr["relSec"]) < 0.08 else 1
                for _ in range(reps):
                    writer.write(img)
                    f_cnt += 1
        writer.release()

        # Render Top-8 Contact Sheet (at impact moment t=0.0s, mixing explained causes + unexplained gaps!)
        sheet_grades: List[Dict[str, Any]] = []
        for v_key in ["EXPLAINED_RED_WALL", "EXPLAINED_CAR", "EXPLAINED_WATER", "UNEXPLAINED_GAP"]:
            cands = [g for g in grades if g["verdict"] == v_key and g not in sheet_grades]
            sheet_grades.extend(cands[:2])
        for g in grades:
            if len(sheet_grades) >= 8:
                break
            if g not in sheet_grades:
                sheet_grades.append(g)

        tiles: List[np.ndarray] = []
        for idx, g in enumerate(sheet_grades[:8]):
            evs_f = sorted(by_ev[g["eventId"]], key=lambda x: x["relSec"])
            tile = render_explainer_frame(g["impactFrame"], evs_f, g, idx)
            tiles.append(cv2.resize(tile, (640, 380), interpolation=cv2.INTER_AREA))
        while len(tiles) < 8:
            tiles.append(np.zeros((380, 640, 3), dtype=np.uint8))
        sheet = np.vstack([
            np.hstack([tiles[0], tiles[1]]),
            np.hstack([tiles[2], tiles[3]]),
            np.hstack([tiles[4], tiles[5]]),
            np.hstack([tiles[6], tiles[7]]),
        ])
        sheet_path = OUT_DIR / f"offline_collision_explainer_sheet{sfx}.jpg"
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"Saved: {reel_path.name} ({len(reel_grades)} collisions) & {sheet_path.name}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
