#!/usr/bin/env python3
"""
PS5AIStudio — Large-Scale Offline Reality-vs-BEV Conflict Auditor (20 Real GTA 6 Videos / ~2,000 Frames).

Scans 20 diverse REAL PS5 GTA 6 recordings from `logs/tuning_proofs/proof_*.mp4` through:
  - Real Farneback Optical Flow (measuring what ACTUALLY happened on screen)
  - Real GTA 6 Bottom-Left Minimap GPS Route Direction Extractor
  - Production CoreML ANE/GPU:
      * `models/DepthAnythingV2SmallF16.mlmodelc`      (ANE Depth)
      * `models/yolo26n.mlmodelc`                      (GPU Vehicles & People)
      * `models/yolo26n-sem-ade20k_fast64.mlmodelc`    (GPU Road / Wall / Water / Stairs)
  - Production Swift `LocalCellGridMap.swift` (±3.0m 24x24 @ 25cm/cell BEV, ±12.0m memory)

Automatically catches 5 objective Reality-vs-BEV Imagination Conflicts:
  C1_PHANTOM_RED_WALL     — Screen moves forward smoothly, yet BEV draws blocking RED wall ahead!
  C2_MISSED_REAL_WALL     — Screen is stalled against close high-depth wall, yet BEV ahead is blank!
  C3_SELF_OR_CAR_FREQ     — Ego's own car/body leaks into BEV, OR visually parked car misclassified HF-MOVING!
  C4_WATER_STAIRS_MISS    — ADE20K detects real water (>=10%) or stairs (>=2.5%), yet ±3m BEV missed it!
  C5_NAV_VS_STEER_FIGHT   — Real minimap GPS route turns L/R, yet BEV steering points opposite direction!

Outputs:
  - `logs/tuning_proofs/offline_conflict_audit_reel.mp4`
  - `logs/tuning_proofs/offline_conflict_top8_sheet.jpg`
  - `logs/tuning_proofs/offline_conflict_stats.json`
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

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

SWIFT_AUDIT_SRC = r'''
import Foundation
import CoreML
import Vision
import CoreVideo
import AppKit

struct AuditJob: Codable {
    let vidId: Int
    let vidName: String
    let imagePath: String
    let tSec: Double
    let isMenuLikely: Bool
    let waterPhysicalAllowed: Bool
    let realFwdFlowPx: Double
    let estForwardStepM: Double
    let estDeltaYawRad: Double
    let minimapNavDir: Double       // -1..+1 (0 if no minimap GPS)
    let minimapHasGPS: Bool
    let hfFlow64x36: [Float]
}

struct YoloOut: Codable {
    let label: String
    let x: Double, y: Double, w: Double, h: Double, conf: Double
    let boxFlow: Double
}

struct AuditFrameOut: Codable {
    let vidId: Int
    let vidName: String
    let imagePath: String
    let tSec: Double
    let isMenuLikely: Bool
    let isDrivingEst: Bool
    let latencyMs: Double
    let realFwdFlowPx: Double
    let centerMidDepth: Double
    let adeWaterPct: Double
    let adeStairsPct: Double
    let minimapHasGPS: Bool
    let minimapNavDir: Double
    let bevSteer: Double
    let bevBlockedFwd: Bool
    let nearRedAheadCnt: Int
    let nearWaterCnt: Int
    let nearStairsCnt: Int
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let depth64x36: [UInt8]
    let yoloBoxes: [YoloOut]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
    let conflicts: [String]         // list of conflict codes triggered on this frame
    let conflictDetail: String
    let severity: Double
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
            if !(dy >= 78 && dx < 58) { // exclude bottom-left minimap from min/max
                if fv < minV { minV = fv }
                if fv > maxV { maxV = fv }
            }
        }
    }
    let span = max(1e-4, maxV - minV)
    for i in 0..<raw.count { raw[i] = max(0.0, min(1.0, (raw[i] - minV) / span)) }
    // Center mid-band inverse depth (y in 42..72, x in 78..136) -> close wall indicator!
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

let jobs = try! JSONDecoder().decode([AuditJob].self, from: Data(contentsOf: URL(fileURLWithPath: jobsPath)))

let cfgD = MLModelConfiguration(); cfgD.computeUnits = .cpuAndNeuralEngine
let vnDepth = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/DepthAnythingV2SmallF16.mlmodelc"), configuration: cfgD))

let cfgG = MLModelConfiguration(); cfgG.computeUnits = .cpuAndGPU
let vnYolo = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n.mlmodelc"), configuration: cfgG))
let vnSem = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfgG))

let grid = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
var prevVid = -1
var outs: [AuditFrameOut] = []
outs.reserveCapacity(jobs.count)

let waterCls: Set<UInt8> = [21, 26, 60, 109, 113, 128]
let stairsCls: Set<UInt8> = [53, 59, 96, 121]

for (idx, job) in jobs.enumerated() {
    if job.vidId != prevVid {
        grid.reset()
        prevVid = job.vidId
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

    // Measure ADE20K water & stairs coverage (excluding bottom-left minimap)
    var wPix = 0, stPix = 0, totPix = 0
    for sy in 14..<62 {
        for sx in 0..<64 {
            if sy >= 42 && sx < 18 { continue }
            totPix += 1
            let c = sem64[sy * 64 + sx]
            if waterCls.contains(c) { wPix += 1 }
            if stairsCls.contains(c) { stPix += 1 }
        }
    }
    let adeWaterPct = Double(wPix) * 100.0 / Double(max(1, totPix))
    let adeStairsPct = Double(stPix) * 100.0 / Double(max(1, totPix))

    // YOLO boxes + local optical-flow residual inside each box
    var boxes: [YoloOut] = []
    var tupleBoxes: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = []
    var hasCenteredOwnCar = false
    var hasCenteredOwnPerson = false
    if let objs = rY.results as? [VNRecognizedObjectObservation] {
        for o in objs {
            guard let top = o.labels.first, top.confidence >= 0.30 else { continue }
            let bb = o.boundingBox
            let x = Double(bb.minX), y = Double(1.0 - bb.maxY), w = Double(bb.width), h = Double(bb.height)
            let cx = x + w * 0.5, y2 = y + h
            if cx <= 0.27 && y >= 0.63 { continue } // ignore minimap icon FPs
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
            boxes.append(YoloOut(label: top.identifier, x: x, y: y, w: w, h: h, conf: Double(top.confidence), boxFlow: bf))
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
            waterPhysicalAllowed: job.waterPhysicalAllowed,
            nowTs: job.tSec
        )
    }

    let path = grid.planCellPath(goalLatM: job.minimapHasGPS ? (job.minimapNavDir * 2.4) : 0.0, goalFwdM: 6.0, allowCarInteractGoal: !isDrivingEst && !job.minimapHasGPS)
    var shortLat = 0.0, shortFwd = 2.2
    for pt in path { if hypot(pt.latM, pt.fwdM) >= 1.8 { shortLat = pt.latM; shortFwd = pt.fwdM; break } }
    let bevSteer = max(-1.0, min(1.0, atan2(shortLat, max(0.3, shortFwd)) / 0.85))
    let bevBlockedFwd = grid.isMoveBlockedByRedObstacle(stepLatM: 0.0, stepFwdM: 1.75, bodyRadiusM: 0.28)
    let snap = grid.snapshot(timestamp: job.tSec, plannedPath: path)

    // Count red/water/stairs cells inside ±3m BEV
    var nearRedAhead = 0, nearWater = 0, nearStairs = 0
    for gy in 0..<snap.nearGridN {
        for gx in 0..<snap.nearGridN {
            let st = snap.nearCells[gy * snap.nearGridN + gx]
            if st == LocalGridCellState.staticObstacleRed.rawValue && gy < 12 && gx >= 8 && gx <= 15 { nearRedAhead += 1 }
            else if st == LocalGridCellState.waterLightBlue.rawValue { nearWater += 1 }
            else if st == LocalGridCellState.stairsClimbable.rawValue { nearStairs += 1 }
        }
    }

    // ---- OBJECTIVE REALITY-VS-BEV CONFLICT DETECTION ----
    var conflicts: [String] = []
    var details: [String] = []
    var severity = 0.0

    if !job.isMenuLikely {
        // C1: PHANTOM RED WALL — screen is smoothly moving forward (realFwdFlowPx >= 1.15), yet BEV says RED wall blocks 0..1.75m ahead!
        if job.realFwdFlowPx >= 1.15 && bevBlockedFwd && nearRedAhead >= 3 {
            conflicts.append("C1_PHANTOM_RED_WALL")
            details.append(String(format: "假紅牆:實機前進流=%.1fpx但BEV前紅格=%d", job.realFwdFlowPx, nearRedAhead))
            severity += 3.0 + Double(nearRedAhead) * 0.2
        }
        // C2: MISSED REAL WALL — screen stalled (fwdFlow < 0.20) facing very close wall (centerMidD >= 0.74) with no close car/person, yet BEV ahead has 0 RED cells!
        let closeEntityAhead = snap.entities.contains { abs($0.latM) <= 1.8 && $0.fwdM >= 0.3 && $0.fwdM <= 3.0 }
        if job.realFwdFlowPx < 0.20 && centerMidD >= 0.74 && !closeEntityAhead && nearRedAhead == 0 {
            conflicts.append("C2_MISSED_REAL_WALL")
            details.append(String(format: "漏真牆:實機頂近牆(D=%.2f,流=%.2f)但BEV前0紅格", centerMidD, job.realFwdFlowPx))
            severity += 3.5 + (centerMidD - 0.70) * 10.0
        }
        // C3a: SELF CAR / BODY LEAK — external entity plotted inside ego's own center footprint!
        let selfLeaks = snap.entities.filter { abs($0.latM) < 0.70 && $0.fwdM > -0.4 && $0.fwdM < 1.25 }
        if !selfLeaks.isEmpty {
            conflicts.append("C3_SELF_LEAK")
            details.append(String(format: "自車/自身誤入BEV:%d個(最近%.1fm)", selfLeaks.count, selfLeaks[0].fwdM))
            severity += 2.8
        }
        // C3b: PARKED CAR MISLABELED AS HF-MOVING — YOLO box visually stationary (boxFlow <= 0.14), yet BEV tracked it as HF-MOVING!
        let staticCarBoxes = boxes.filter { ["car", "truck", "van", "suv"].contains($0.label.lowercased()) && $0.boxFlow <= 0.14 && !($0.w >= 0.16 && ($0.y + $0.h) >= 0.68 && abs($0.x + $0.w * 0.5 - 0.5) <= 0.22) }
        let hfCars = snap.entities.filter { $0.kind == .vehicle && $0.frequency == .highFreqDynamic }
        if !staticCarBoxes.isEmpty && !hfCars.isEmpty && staticCarBoxes.count >= hfCars.count {
            conflicts.append("C3_PARKED_AS_HF")
            details.append(String(format: "靜止車誤判HF移動:光流=%.2f卻標v=%.1fm/s", staticCarBoxes[0].boxFlow, hfCars[0].speedMps))
            severity += 2.4
        }
        // C4: WATER / STAIRS MISS — ADE20K detects physically verified real water (>=10%) or stairs (>=2.5%), yet ±3m BEV painted 0!
        if job.waterPhysicalAllowed && adeWaterPct >= 10.0 && nearWater == 0 {
            conflicts.append("C4_WATER_MISS")
            details.append(String(format: "漏水域:ADE20K水=%.0f%%但BEV水格=0", adeWaterPct))
            severity += 3.2
        }
        if adeStairsPct >= 2.5 && nearStairs == 0 {
            conflicts.append("C4_STAIRS_MISS")
            details.append(String(format: "漏樓梯:ADE20K梯=%.1f%%但BEV梯格=0", adeStairsPct))
            severity += 3.6
        }
        // C5: MINIMAP GPS VS BEV STEER FIGHT — minimap shows clear turn (|dir| >= 0.28), BEV steers opposite!
        if job.minimapHasGPS && abs(job.minimapNavDir) >= 0.28 && (job.minimapNavDir * bevSteer) < -0.10 {
            conflicts.append("C5_NAV_STEER_FIGHT")
            details.append(String(format: "導航轉向打架:小地圖=%+.2f vs BEV=%+.2f", job.minimapNavDir, bevSteer))
            severity += 2.6
        }
    }

    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    outs.append(AuditFrameOut(
        vidId: job.vidId, vidName: job.vidName, imagePath: job.imagePath, tSec: job.tSec,
        isMenuLikely: job.isMenuLikely, isDrivingEst: isDrivingEst, latencyMs: dtMs,
        realFwdFlowPx: job.realFwdFlowPx, centerMidDepth: centerMidD,
        adeWaterPct: adeWaterPct, adeStairsPct: adeStairsPct,
        minimapHasGPS: job.minimapHasGPS, minimapNavDir: job.minimapNavDir,
        bevSteer: bevSteer, bevBlockedFwd: bevBlockedFwd,
        nearRedAheadCnt: nearRedAhead, nearWaterCnt: nearWater, nearStairsCnt: nearStairs,
        nearGridN: snap.nearGridN, nearCells: snap.nearCells, nearFreq: snap.nearFreqLayer,
        depth64x36: depth64, yoloBoxes: boxes, entities: snap.entities, plannedPath: snap.plannedPath,
        conflicts: conflicts, conflictDetail: details.joined(separator: " | "), severity: severity
    ))

    if (idx + 1) % 200 == 0 || idx + 1 == jobs.count {
        print(String(format: "  Audited %d/%d real GTA 6 frames (last=%.1fms)", idx + 1, jobs.count, dtMs))
    }
}

try! JSONEncoder().encode(outs).write(to: URL(fileURLWithPath: outPath))
print("AUDIT_DONE frames=\(outs.count)")
'''


def analyze_minimap_and_menu(frame: np.ndarray) -> Tuple[bool, bool, float]:
    """Quickly checks: (1) is this frame a fullscreen menu/pause screen? (2) minimap GPS direction (-1..+1)."""
    h, w = frame.shape[:2]
    # Bottom-left GTA 6 minimap ROI
    mm = frame[int(h * 0.68):int(h * 0.96), int(w * 0.02):int(w * 0.24)]
    hsv_mm = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
    # Fullscreen pause/map menus don't have the small dark rectangular minimap border or have very uniform dark/blue full-screen tint
    mean_top = float(np.mean(frame[0:int(h * 0.12), :, :]))
    std_all = float(np.std(cv2.resize(frame, (80, 45))))
    # Also detect bright cyan/purple GTA 6 GPS route inside minimap
    gps_cyan = cv2.inRange(hsv_mm, (75, 95, 115), (112, 255, 255))
    gps_purp = cv2.inRange(hsv_mm, (125, 85, 115), (162, 255, 255))
    gps_mask = cv2.bitwise_or(gps_cyan, gps_purp)
    # Look at upper half of minimap (ahead of ego arrow) to determine left/right turn direction
    mh, mw = gps_mask.shape
    upper = gps_mask[int(mh * 0.08):int(mh * 0.58), :]
    ys, xs = np.where(upper > 0)
    has_gps = len(xs) >= 18
    nav_dir = 0.0
    if has_gps:
        mean_x = float(np.mean(xs)) / max(1.0, float(mw))
        nav_dir = max(-1.0, min(1.0, (mean_x - 0.50) * 2.4))

    # Menu heuristic: very low spatial variance OR solid black loading screen
    is_menu = (std_all < 22.0) or (mean_top < 12.0 and std_all < 34.0)
    return is_menu, has_gps, nav_dir


def extract_20_videos(out_frames_dir: Path, max_videos: int = 20, frames_per_vid: int = 100) -> List[Dict[str, Any]]:
    vids = sorted(p for p in OUT_DIR.glob("proof_2026122*.mp4") if p.stat().st_size > 15 * 1024 * 1024)
    clean, hud = [], []
    for p in vids:
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        cap.release()
        dur = nf / max(1.0, fps)
        if dur < 30.0:
            continue
        if w == 854:
            clean.append((p, dur, False))
        elif w == 1280:
            hud.append((p, dur, True))

    n_clean = min(max_videos - 3, len(clean))
    n_hud = min(max_videos - n_clean, len(hud))
    chosen = [clean[i] for i in np.linspace(0, len(clean) - 1, n_clean, dtype=int)]
    if n_hud > 0:
        chosen += [hud[i] for i in np.linspace(0, len(hud) - 1, n_hud, dtype=int)]

    jobs: List[Dict[str, Any]] = []
    sample_fps = 2.0
    for vid_id, (vpath, dur, is_hud) in enumerate(chosen, start=1):
        cap = cv2.VideoCapture(str(vpath))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        start_s = min(6.0, max(0.0, dur * 0.08))
        n_take = min(frames_per_vid, int((dur - start_s - 1.0) * sample_fps))
        prev_gray = None
        for fi in range(max(1, n_take)):
            t_vid = start_s + fi / sample_fps
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_vid * src_fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if is_hud and frame.shape[1] >= 1200 and frame.shape[0] >= 700:
                frame = frame[0:518, 0:920]

            img_p = out_frames_dir / f"v{vid_id:02d}_{fi:04d}.jpg"
            cv2.imwrite(str(img_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            is_menu, has_gps, nav_dir = analyze_minimap_and_menu(frame)
            h_f, w_f = frame.shape[:2]
            mm_f = frame[int(h_f * 0.72):int(h_f * 0.94), int(w_f * 0.03):int(w_f * 0.21)]
            mb_f, mg_f, mr_f = mm_f[:, :, 0].astype(np.float32), mm_f[:, :, 1].astype(np.float32), mm_f[:, :, 2].astype(np.float32)
            mm_wat_f = float(np.mean(((mb_f > mr_f + 8.0) & (mg_f > mr_f + 4.0)) | ((mb_f > mr_f + 12.0) & (mb_f > mg_f + 4.0))))
            water_phys_ok = mm_wat_f >= 0.08
            if not water_phys_ok:
                roi_f = frame[int(h_f * 0.55):int(h_f * 0.92), int(w_f * 0.55):int(w_f * 0.95)]
                gr_f = cv2.cvtColor(roi_f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gx_f = float(np.mean(np.abs(cv2.Sobel(gr_f, cv2.CV_32F, 1, 0, ksize=3))))
                gy_f = float(np.mean(np.abs(cv2.Sobel(gr_f, cv2.CV_32F, 0, 1, ksize=3))))
                rb_f, rg_f, rr_f = roi_f[:, :, 0].astype(np.float32), roi_f[:, :, 1].astype(np.float32), roi_f[:, :, 2].astype(np.float32)
                cyan_f = float(np.mean((rb_f > rr_f + 24.0) & (rg_f > rr_f + 12.0) & (rb_f > 110.0)))
                water_phys_ok = ((gy_f / max(0.1, gx_f)) >= 2.25 and mm_wat_f >= 0.03) or (cyan_f >= 0.05)
            gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)
            real_fwd_flow = 0.0
            est_dyaw = 0.0
            est_fwd_m = 0.0
            hf_flow = [0.0] * (64 * 36)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                med_dx = float(np.median(flow[16:44, 24:104, 0]))
                med_dy = float(np.median(flow[44:66, 38:90, 1]))
                est_dyaw = max(-0.22, min(0.22, -med_dx * 0.014))
                real_fwd_flow = max(0.0, med_dy)
                est_fwd_m = max(0.0, min(2.4, real_fwd_flow * 0.25))
                rdx = flow[:, :, 0] - np.median(flow[:, :, 0])
                rdy = flow[:, :, 1] - np.median(flow[:, :, 1])
                mag = np.sqrt(rdx * rdx + rdy * rdy)
                mag_s = cv2.resize(mag, (64, 36), interpolation=cv2.INTER_AREA)
                norm_f = np.clip((mag_s - 0.85) / 2.6, 0.0, 1.0)
                hf_flow = [round(float(v), 3) for v in norm_f.flatten()]
            prev_gray = gray

            jobs.append({
                "vidId": vid_id,
                "vidName": vpath.name,
                "imagePath": str(img_p),
                "tSec": round(fi / sample_fps, 2),
                "isMenuLikely": is_menu,
                "waterPhysicalAllowed": water_phys_ok,
                "realFwdFlowPx": round(real_fwd_flow, 3),
                "estForwardStepM": round(est_fwd_m, 4),
                "estDeltaYawRad": round(est_dyaw, 4),
                "minimapNavDir": round(nav_dir, 3),
                "minimapHasGPS": has_gps,
                "hfFlow64x36": hf_flow,
            })
        cap.release()
    return jobs


def render_conflict_frame(fr: Dict[str, Any], hf_flow_arr: List[float], idx: int) -> np.ndarray:
    W, H = 1280, 760
    canvas = np.full((H, W, 3), (12, 14, 19), dtype=np.uint8)

    # Top Conflict Alert Banner
    c_tags = ", ".join(fr["conflicts"]) if fr["conflicts"] else "CLEAN"
    is_conf = bool(fr["conflicts"])
    cv2.rectangle(canvas, (0, 0), (W, 48), (45, 22, 26) if is_conf else (20, 26, 36), -1)
    cv2.putText(
        canvas,
        f"OFFLINE CONFLICT AUDIT  |  {fr['vidName']} t={fr['tSec']:.1f}s  |  [{c_tags}]",
        (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 180, 255) if not is_conf else (120, 220, 255), 2, cv2.LINE_AA
    )

    # Left: Real GTA 6 Gameplay + YOLO + Depth + HF Flow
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
        cv2.putText(cam, f"{b['label']} f={b['boxFlow']:.2f}", (x1, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    canvas[54:54 + 326, 12:12 + 580] = cam
    cv2.rectangle(canvas, (12, 54), (12 + 580, 54 + 326), (75, 85, 230) if is_conf else (85, 100, 125), 2)

    # Depth & HF Flow mini panels
    d_arr = np.array(fr["depth64x36"], dtype=np.uint8).reshape((36, 64))
    d_col = cv2.applyColorMap(cv2.resize(d_arr, (286, 152), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    cv2.putText(d_col, f"Depth (Ctr={fr['centerMidDepth']:.2f})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[390:390 + 152, 12:12 + 286] = d_col

    hf_u8 = np.clip(np.array(hf_flow_arr, dtype=np.float32).reshape((36, 64)) * 255.0, 0, 255).astype(np.uint8)
    hf_col = cv2.applyColorMap(cv2.resize(hf_u8, (286, 152), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_TURBO)
    cv2.putText(hf_col, f"HF Flow (Fwd={fr['realFwdFlowPx']:.2f}px)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[390:390 + 152, 306:306 + 286] = hf_col

    # Diagnosis Box
    cv2.rectangle(canvas, (12, 552), (592, 668), (24, 22, 30), -1)
    cv2.rectangle(canvas, (12, 552), (592, 668), (85, 95, 235) if is_conf else (62, 74, 96), 1)
    cv2.putText(canvas, f"CONFLICT DIAGNOSIS (Severity={fr['severity']:.1f}):", (22, 576), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 155, 255) if is_conf else (120, 255, 160), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Real: FwdFlow={fr['realFwdFlowPx']:.2f}px | DepthCtr={fr['centerMidDepth']:.2f} | Water={fr['adeWaterPct']:.1f}% | Stairs={fr['adeStairsPct']:.1f}%", (22, 602), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 235, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"BEV:  BlockedFwd={fr['bevBlockedFwd']} (RedAhead={fr['nearRedAheadCnt']}) | Water={fr['nearWaterCnt']} | Stairs={fr['nearStairsCnt']}", (22, 626), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 235, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Nav:  MinimapGPS={fr['minimapHasGPS']} ({fr['minimapNavDir']:+.2f}) vs BEV Steer ({fr['bevSteer']:+.2f}) | Driving={fr['isDrivingEst']}", (22, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 255, 160), 1, cv2.LINE_AA)

    # Right: Single ±3.0m BEV (24x24 @ 25cm/cell)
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
        title="WHAT OUR MODEL IMAGINED: BEV +/-3.0m (25cm)",
        subtitle="Compare directly against Real GTA 6 Screen on Left!",
        show_cell_coords=True,
        is_driving_boarded=fr["isDrivingEst"],
        steer_norm=fr["bevSteer"],
        short_target=(fr["bevSteer"] * 1.8, 2.0),
    )
    canvas[54:54 + p_near.shape[0], 612:612 + p_near.shape[1]] = p_near

    # Bottom Control Sliders Bar
    draw_control_sliders_bar(
        canvas, y_top=676,
        steer_norm=fr["bevSteer"],
        throttle_norm=0.0 if fr["bevBlockedFwd"] else 0.55,
        brake_norm=0.85 if fr["bevBlockedFwd"] else 0.0,
        speed_mps=fr["realFwdFlowPx"] * 1.8,
        overlap_pct=max(0.0, min(100.0, (1.0 - abs(fr["bevSteer"] - fr["minimapNavDir"])) * 100.0)) if fr["minimapHasGPS"] else 95.0,
        mode_tag="CONFLICT!" if is_conf else "MATCH",
    )
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=20)
    ap.add_argument("--frames-per-video", type=int, default=100)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="conflict_audit_") as td:
        tdir = Path(td)
        fdir = tdir / "frames"
        fdir.mkdir()

        t0 = time.time()
        jobs = extract_20_videos(fdir, max_videos=args.videos, frames_per_vid=args.frames_per_video)
        print(f"Extracted {len(jobs)} real GTA 6 frames from {args.videos} videos in {time.time() - t0:.1f}s")

        jobs_path = tdir / "jobs.json"
        out_json = tdir / "out.json"
        jobs_path.write_text(json.dumps(jobs), encoding="utf-8")

        swift_src = tdir / "main.swift"
        swift_src.write_text(SWIFT_AUDIT_SRC, encoding="utf-8")
        srcs = [str(NATIVE / "SemanticEnvMapAndS0.swift"), str(NATIVE / "LocalCellGridMap.swift")]
        h = hashlib.sha256(SWIFT_AUDIT_SRC.encode("utf-8"))
        for sp in srcs:
            h.update(Path(sp).read_bytes())
        bin_p = Path(f"/tmp/ps5_conflict_audit_{h.hexdigest()[:12]}")
        if not bin_p.exists():
            c_res = subprocess.run(["swiftc", "-O"] + srcs + [str(swift_src), "-o", str(bin_p)], capture_output=True, text=True)
            if c_res.returncode != 0:
                print("Compile error:\n" + c_res.stderr[-1200:])
                return 1

        t_inf = time.time()
        r_res = subprocess.run([str(bin_p), str(MODELS), str(jobs_path), str(out_json)], capture_output=True, text=True)
        if r_res.returncode != 0:
            print("Audit run error:\n" + r_res.stderr[-1000:])
            return 1

        frames_out = json.loads(out_json.read_text(encoding="utf-8"))
        inf_sec = time.time() - t_inf
        gameplay_frames = [f for f in frames_out if not f["isMenuLikely"]]
        menu_frames = len(frames_out) - len(gameplay_frames)

        # Aggregate conflict counts
        cat_counts: Dict[str, int] = {
            "C1_PHANTOM_RED_WALL": 0,
            "C2_MISSED_REAL_WALL": 0,
            "C3_SELF_LEAK": 0,
            "C3_PARKED_AS_HF": 0,
            "C4_WATER_MISS": 0,
            "C4_STAIRS_MISS": 0,
            "C5_NAV_STEER_FIGHT": 0,
        }
        any_conflict_frames = []
        per_vid: Dict[str, Dict[str, int]] = {}
        for f in gameplay_frames:
            vn = f["vidName"]
            per_vid.setdefault(vn, {"total": 0, "conflicts": 0})
            per_vid[vn]["total"] += 1
            if f["conflicts"]:
                per_vid[vn]["conflicts"] += 1
                any_conflict_frames.append(f)
                for c in f["conflicts"]:
                    cat_counts[c] = cat_counts.get(c, 0) + 1

        avg_ms = sum(f["latencyMs"] for f in frames_out) / max(1, len(frames_out))
        print(f"CoreML Audit Done: {len(frames_out)} frames ({len(gameplay_frames)} 3D gameplay + {menu_frames} menu) in {inf_sec:.1f}s (avg {avg_ms:.1f}ms/f)")
        print(f"Total Conflict Frames: {len(any_conflict_frames)}/{len(gameplay_frames)} ({100.0*len(any_conflict_frames)/max(1,len(gameplay_frames)):.1f}%)")
        for k, v in cat_counts.items():
            print(f"  {k:22s}: {v:4d} ({100.0*v/max(1,len(gameplay_frames)):.1f}%)")

        # Save JSON stats
        stats = {
            "videosAudited": args.videos,
            "totalFrames": len(frames_out),
            "gameplayFrames": len(gameplay_frames),
            "menuFrames": menu_frames,
            "avgCoreMLMs": round(avg_ms, 2),
            "conflictFrames": len(any_conflict_frames),
            "conflictRatePct": round(100.0 * len(any_conflict_frames) / max(1, len(gameplay_frames)), 2),
            "categoryCounts": cat_counts,
            "perVideo": per_vid,
        }
        (OUT_DIR / "offline_conflict_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

        # Build Conflict Highlight Reel (Top 140 worst conflict frames, diverse across videos & categories)
        jobs_map = {j["imagePath"]: j["hfFlow64x36"] for j in jobs}
        sorted_conf = sorted(any_conflict_frames, key=lambda x: x["severity"], reverse=True)
        # Pick up to 10 worst frames per video so reel is diverse across all 20 videos!
        picked: List[Dict[str, Any]] = []
        v_used: Dict[str, int] = {}
        for f in sorted_conf:
            vn = f["vidName"]
            if v_used.get(vn, 0) >= 8:
                continue
            v_used[vn] = v_used.get(vn, 0) + 1
            picked.append(f)
            if len(picked) >= 120:
                break
        picked.sort(key=lambda x: (x["vidId"], x["tSec"]))

        reel_path = OUT_DIR / "offline_conflict_audit_reel.mp4"
        writer = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"avc1"), 4.0, (1280, 760))
        for i, fr in enumerate(picked):
            img = render_conflict_frame(fr, jobs_map.get(fr["imagePath"], [0.0] * (64 * 36)), i)
            writer.write(img)
        writer.release()

        # Build Top-8 Contact Sheet picking #1 worst representative of each conflict category!
        top8: List[np.ndarray] = []
        used_paths = set()
        for cat in ["C1_PHANTOM_RED_WALL", "C2_MISSED_REAL_WALL", "C3_SELF_LEAK", "C3_PARKED_AS_HF", "C4_WATER_MISS", "C4_STAIRS_MISS", "C5_NAV_STEER_FIGHT"]:
            cand = [f for f in sorted_conf if cat in f["conflicts"] and f["imagePath"] not in used_paths]
            if cand:
                used_paths.add(cand[0]["imagePath"])
                top8.append(cv2.resize(render_conflict_frame(cand[0], jobs_map.get(cand[0]["imagePath"], [0.0] * (64 * 36)), len(top8)), (640, 380), interpolation=cv2.INTER_AREA))
        for f in sorted_conf:
            if len(top8) >= 8:
                break
            if f["imagePath"] not in used_paths:
                used_paths.add(f["imagePath"])
                top8.append(cv2.resize(render_conflict_frame(f, jobs_map.get(f["imagePath"], [0.0] * (64 * 36)), len(top8)), (640, 380), interpolation=cv2.INTER_AREA))
        while len(top8) < 8:
            top8.append(np.zeros((380, 640, 3), dtype=np.uint8))
        sheet = np.vstack([
            np.hstack([top8[0], top8[1]]),
            np.hstack([top8[2], top8[3]]),
            np.hstack([top8[4], top8[5]]),
            np.hstack([top8[6], top8[7]]),
        ])
        sheet_path = OUT_DIR / "offline_conflict_top8_sheet.jpg"
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"Saved: {reel_path.name} ({len(picked)} conflict frames) & {sheet_path.name}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
