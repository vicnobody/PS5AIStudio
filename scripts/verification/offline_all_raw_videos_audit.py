#!/usr/bin/env python3
"""
PS5AIStudio — Full-Corpus Pure-Raw Offline Reality-vs-BEV & Collision Explainability Auditor
(ALL ~520 Pure Raw 854×480 GTA 6 Videos — ZERO HUD Overlay Interference!).

Strictly excludes all 1280×720 HUD-overlaid composite videos; audits ONLY original raw PS5 gameplay
captures (`854×480` with the native bottom-left GTA 6 minimap).

Two-Stage Full-Corpus Architecture:
  Stage 1 (8-Core Parallel Fast Optical-Flow + Minimap Scan across ALL 520 raw videos):
    - Scans EVERY single raw 854×480 video at 3 FPS using fast `cap.grab()` skip-decoding (~2-3 min).
    - Hunts ALL genuine physical collision / hard-stop / sideswipe / wall-stall events across all 520 videos.
    - Extracts:
        (A) Full-Corpus Stratified Sample: `frames_per_video` (default 10) evenly spaced frames from
            EVERY SINGLE raw video (520 × 10 ≈ 5,200 pure-raw frames, 100% video coverage!).
        (B) Top `max_collisions` (default 100) Diverse Real Collision Causal Windows
            (`t_impact - 2.0s .. t_impact + 0.8s @ 5 FPS` = 15 frames each → 1,500 causal frames,
            max 1 event per video so 100 completely distinct raw scenes are audited!).
  Stage 2 (Production Swift CoreML Batch Audit: DepthAnythingV2 ANE + YOLO26n GPU + ADE20K GPU + LocalCellGridMap.swift):
    - Evaluates all ~6,700 pure-raw frames through the exact production perception & ±3.0m (25cm) BEV pipeline.
    - Computes:
        1. Full-Corpus 520-Video Conflict Breakdown (C1..C5) + Per-Video Scorecard.
        2. 100-Collision Pure-Raw Causal Explainability Rate, Avg Early Warning Lead, & S0 Avoidable Rate.
  Stage 3 (Proof Videos & Contact Sheets):
    - `logs/tuning_proofs/all_raw_520_audit_stats.json`
    - `logs/tuning_proofs/all_raw_520_collision_explainer_reel.mp4`
    - `logs/tuning_proofs/all_raw_520_collision_sheet.jpg`
    - `logs/tuning_proofs/all_raw_520_conflict_reel.mp4`
    - `logs/tuning_proofs/all_raw_520_conflict_sheet.jpg`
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
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from offline_collision_explainer_audit import (
    grade_collision_event,
    is_menu_frame,
    render_explainer_frame,
)
from offline_reality_conflict_audit import (
    analyze_minimap_and_menu,
    render_conflict_frame,
)

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources/PS5GeminiAgent/Native"
MODELS = ROOT / "models"
OUT_DIR = ROOT / "logs/tuning_proofs"

SWIFT_CORPUS_SRC = r'''
import Foundation
import CoreML
import Vision
import CoreVideo
import AppKit

struct UnifiedJob: Codable {
    let jobKind: String          // "CORPUS" or "COLLISION"
    let groupId: Int             // vidId for CORPUS, eventId for COLLISION
    let vidName: String
    let eventType: String
    let imagePath: String
    let tSec: Double             // video timestamp for CORPUS; relSec (-2.0..+0.8) for COLLISION
    let tVidSec: Double
    let isMenuLikely: Bool
    let realFwdFlowPx: Double
    let realLatJoltPx: Double
    let estForwardStepM: Double
    let estDeltaYawRad: Double
    let minimapNavDir: Double
    let minimapHasGPS: Bool
    let hfFlow64x36: [Float]
}

struct BoxOut: Codable {
    let label: String
    let x: Double, y: Double, w: Double, h: Double, conf: Double
    let boxFlow: Double
}

struct CorpusFrameOut: Codable {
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
    let conflicts: [String]
    let conflictDetail: String
    let severity: Double
    // Heavy visual arrays only populated for conflict frames to keep JSON super lean & fast!
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let depth64x36: [UInt8]
    let yoloBoxes: [BoxOut]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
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
    let impactZoneStairsCnt: Int
    let impactMinObsDistM: Double
    let bevBlockedFwd: Bool
    let bevSteer: Double
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let depth64x36: [UInt8]
    let yoloBoxes: [BoxOut]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
}

struct UnifiedOutput: Codable {
    let corpusFrames: [CorpusFrameOut]
    let collisionFrames: [CollFrameOut]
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

let jobs = try! JSONDecoder().decode([UnifiedJob].self, from: Data(contentsOf: URL(fileURLWithPath: jobsPath)))

let cfgD = MLModelConfiguration(); cfgD.computeUnits = .cpuAndNeuralEngine
let vnDepth = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/DepthAnythingV2SmallF16.mlmodelc"), configuration: cfgD))

let cfgG = MLModelConfiguration(); cfgG.computeUnits = .cpuAndGPU
let vnYolo = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n.mlmodelc"), configuration: cfgG))
let vnSem = try! VNCoreMLModel(for: try! MLModel(contentsOf: URL(fileURLWithPath: "\(modelsDir)/yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfgG))

let grid = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
var prevKind = ""
var prevGroup = -1
var corpusOuts: [CorpusFrameOut] = []
var collOuts: [CollFrameOut] = []
corpusOuts.reserveCapacity(jobs.count)
collOuts.reserveCapacity(2000)

let waterCls: Set<UInt8> = [21, 26, 60, 109, 113, 128]
let stairsCls: Set<UInt8> = [53, 59, 96, 121]
let tStartAll = CFAbsoluteTimeGetCurrent()

for (idx, job) in jobs.enumerated() {
    if job.jobKind != prevKind || job.groupId != prevGroup {
        grid.reset()
        prevKind = job.jobKind
        prevGroup = job.groupId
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

    var boxes: [BoxOut] = []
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
            boxes.append(BoxOut(label: top.identifier, x: x, y: y, w: w, h: h, conf: Double(top.confidence), boxFlow: bf))
            tupleBoxes.append((top.identifier, x, y, w, h, Double(top.confidence)))
        }
    }
    let isDrivingEst = hasCenteredOwnCar && !hasCenteredOwnPerson
    let nowTs = (job.jobKind == "COLLISION") ? (job.tSec + 10.0) : job.tSec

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
            nowTs: nowTs
        )
    }

    let path = grid.planCellPath(
        goalLatM: job.minimapHasGPS ? (job.minimapNavDir * 2.4) : 0.0,
        goalFwdM: 6.0,
        allowCarInteractGoal: !isDrivingEst && !job.minimapHasGPS
    )
    var shortLat = 0.0, shortFwd = 2.2
    for pt in path { if hypot(pt.latM, pt.fwdM) >= 1.65 { shortLat = pt.latM; shortFwd = pt.fwdM; break } }
    let bevSteer = max(-1.0, min(1.0, atan2(shortLat, max(0.3, shortFwd)) / 0.85))
    let bevBlockedFwd = grid.isMoveBlockedByRedObstacle(stepLatM: 0.0, stepFwdM: isDrivingEst ? 2.4 : 1.75, bodyRadiusM: isDrivingEst ? 0.55 : 0.28)
    let snap = grid.snapshot(timestamp: nowTs, plannedPath: path)
    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    if job.jobKind == "CORPUS" {
        var nearRedAhead = 0, nearWater = 0, nearStairs = 0
        for gy in 0..<snap.nearGridN {
            for gx in 0..<snap.nearGridN {
                let st = snap.nearCells[gy * snap.nearGridN + gx]
                if st == LocalGridCellState.staticObstacleRed.rawValue && gy < 12 && gx >= 8 && gx <= 15 { nearRedAhead += 1 }
                else if st == LocalGridCellState.waterLightBlue.rawValue { nearWater += 1 }
                else if st == LocalGridCellState.stairsClimbable.rawValue { nearStairs += 1 }
            }
        }
        var conflicts: [String] = []
        var details: [String] = []
        var severity = 0.0
        if !job.isMenuLikely {
            if job.realFwdFlowPx >= 1.15 && bevBlockedFwd && nearRedAhead >= 3 {
                conflicts.append("C1_PHANTOM_RED_WALL")
                details.append(String(format: "假紅牆:實機前進流=%.1fpx但BEV前紅格=%d", job.realFwdFlowPx, nearRedAhead))
                severity += 3.0 + Double(nearRedAhead) * 0.2
            }
            let closeEntityAhead = snap.entities.contains { abs($0.latM) <= 1.8 && $0.fwdM >= 0.3 && $0.fwdM <= 3.0 }
            if job.realFwdFlowPx < 0.20 && centerMidD >= 0.74 && !closeEntityAhead && nearRedAhead == 0 {
                conflicts.append("C2_MISSED_REAL_WALL")
                details.append(String(format: "漏真牆:實機頂近牆(D=%.2f)但BEV前0紅格", centerMidD))
                severity += 3.5 + (centerMidD - 0.70) * 10.0
            }
            let selfLeaks = snap.entities.filter { abs($0.latM) < 0.70 && $0.fwdM > -0.4 && $0.fwdM < 1.25 }
            if !selfLeaks.isEmpty {
                conflicts.append("C3_SELF_LEAK")
                details.append(String(format: "自車/自身誤入BEV:%d個", selfLeaks.count))
                severity += 2.8
            }
            let staticCarBoxes = boxes.filter { ["car", "truck", "van", "suv"].contains($0.label.lowercased()) && $0.boxFlow <= 0.14 && !($0.w >= 0.16 && ($0.y + $0.h) >= 0.68 && abs($0.x + $0.w * 0.5 - 0.5) <= 0.22) }
            let hfCars = snap.entities.filter { $0.kind == .vehicle && $0.frequency == .highFreqDynamic }
            if !staticCarBoxes.isEmpty && !hfCars.isEmpty && staticCarBoxes.count >= hfCars.count {
                conflicts.append("C3_PARKED_AS_HF")
                details.append(String(format: "靜止車誤判HF:光流=%.2f標v=%.1fm/s", staticCarBoxes[0].boxFlow, hfCars[0].speedMps))
                severity += 2.4
            }
            if adeWaterPct >= 10.0 && nearWater == 0 {
                conflicts.append("C4_WATER_MISS")
                details.append(String(format: "漏水域:ADE=%.0f%%但BEV=0", adeWaterPct))
                severity += 3.2
            }
            if adeStairsPct >= 2.5 && nearStairs == 0 {
                conflicts.append("C4_STAIRS_MISS")
                details.append(String(format: "漏樓梯:ADE=%.1f%%但BEV=0", adeStairsPct))
                severity += 3.6
            }
            if job.minimapHasGPS && abs(job.minimapNavDir) >= 0.28 && (job.minimapNavDir * bevSteer) < -0.10 {
                conflicts.append("C5_NAV_STEER_FIGHT")
                details.append(String(format: "導航轉向打架:小地圖=%+.2f vs BEV=%+.2f", job.minimapNavDir, bevSteer))
                severity += 2.6
            }
        }
        let keepVis = !conflicts.isEmpty
        corpusOuts.append(CorpusFrameOut(
            vidId: job.groupId, vidName: job.vidName, imagePath: job.imagePath, tSec: job.tVidSec,
            isMenuLikely: job.isMenuLikely, isDrivingEst: isDrivingEst, latencyMs: dtMs,
            realFwdFlowPx: job.realFwdFlowPx, centerMidDepth: centerMidD,
            adeWaterPct: adeWaterPct, adeStairsPct: adeStairsPct,
            minimapHasGPS: job.minimapHasGPS, minimapNavDir: job.minimapNavDir,
            bevSteer: bevSteer, bevBlockedFwd: bevBlockedFwd,
            nearRedAheadCnt: nearRedAhead, nearWaterCnt: nearWater, nearStairsCnt: nearStairs,
            conflicts: conflicts, conflictDetail: details.joined(separator: " | "), severity: severity,
            nearGridN: snap.nearGridN,
            nearCells: keepVis ? snap.nearCells : [],
            nearFreq: keepVis ? snap.nearFreqLayer : [],
            depth64x36: keepVis ? depth64 : [],
            yoloBoxes: keepVis ? boxes : [],
            entities: keepVis ? snap.entities : [],
            plannedPath: keepVis ? snap.plannedPath : []
        ))
    } else {
        let latLim = isDrivingEst ? 1.50 : 1.25
        let fwdLim = isDrivingEst ? 2.75 : 2.50
        var redCnt = 0, carCnt = 0, pedCnt = 0, watCnt = 0, stCnt = 0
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
                if st == LocalGridCellState.staticObstacleRed.rawValue { redCnt += 1; if d < minObsD { minObsD = d } }
                else if st == LocalGridCellState.carStaticLF.rawValue || st == LocalGridCellState.carMovingHF.rawValue { carCnt += 1; if d < minObsD { minObsD = d } }
                else if st == LocalGridCellState.personCivilian.rawValue || st == LocalGridCellState.personPolice.rawValue || st == LocalGridCellState.personHostile.rawValue { pedCnt += 1; if d < minObsD { minObsD = d } }
                else if st == LocalGridCellState.waterLightBlue.rawValue { watCnt += 1; if d < minObsD { minObsD = d } }
                else if st == LocalGridCellState.stairsClimbable.rawValue { stCnt += 1; if d < minObsD { minObsD = d } }
            }
        }
        collOuts.append(CollFrameOut(
            eventId: job.groupId, vidName: job.vidName, eventType: job.eventType,
            imagePath: job.imagePath, relSec: job.tSec, tVidSec: job.tVidSec,
            isDrivingEst: isDrivingEst, latencyMs: dtMs,
            realFwdFlowPx: job.realFwdFlowPx, realLatJoltPx: job.realLatJoltPx,
            centerMidDepth: centerMidD,
            impactZoneRedCnt: redCnt, impactZoneCarCnt: carCnt, impactZonePedCnt: pedCnt,
            impactZoneWaterCnt: watCnt, impactZoneStairsCnt: stCnt,
            impactMinObsDistM: minObsD, bevBlockedFwd: bevBlockedFwd, bevSteer: bevSteer,
            nearGridN: snap.nearGridN, nearCells: snap.nearCells, nearFreq: snap.nearFreqLayer,
            depth64x36: depth64, yoloBoxes: boxes, entities: snap.entities, plannedPath: snap.plannedPath
        ))
    }

    if (idx + 1) % 400 == 0 || idx + 1 == jobs.count {
        let elapsed = CFAbsoluteTimeGetCurrent() - tStartAll
        let fps = Double(idx + 1) / max(0.1, elapsed)
        print(String(format: "  CoreML Full-Corpus Progress: %d/%d frames (%.1f FPS, elapsed %.0fs)", idx + 1, jobs.count, fps, elapsed))
        fflush(stdout)
    }
}

try! JSONEncoder().encode(UnifiedOutput(corpusFrames: corpusOuts, collisionFrames: collOuts)).write(to: URL(fileURLWithPath: outPath))
print("FULL_CORPUS_DONE corpus=\(corpusOuts.count) collision=\(collOuts.count)")
'''


def scan_raw_video_worker(task: Tuple[int, str, str, int]) -> Dict[str, Any]:
    """
    Scans ONE pure-raw 854×480 video at ~3 FPS using fast `cap.grab()` skipping:
      - Verifies resolution == 854×480 (pure raw, ZERO HUD overlay!).
      - Detects genuine collisions / hard stops / wall stalls across the ENTIRE duration.
      - Extracts `sample_k` evenly-spaced frames (with optical flow & minimap GPS) to disk for CoreML.
    """
    vid_id, vpath_str, frames_dir_str, sample_k = task
    vpath = Path(vpath_str)
    fdir = Path(frames_dir_str)
    cap = cv2.VideoCapture(vpath_str)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if w != 854 or h != 480 or nf < 60:
        cap.release()
        return {"skipped": True, "vidName": vpath.name}

    dur = nf / max(1.0, src_fps)
    sample_fps = 3.0
    step = max(1, int(round(src_fps / sample_fps)))

    times: List[float] = []
    fwd_flows: List[float] = []
    lat_flows: List[float] = []
    mean_diffs: List[float] = []
    menu_flags: List[bool] = []
    step_indices: List[int] = []

    prev_gray = None
    f_idx = 0
    while f_idx < nf:
        if f_idx % step == 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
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
                step_indices.append(f_idx)
            prev_gray = gray
        else:
            if not cap.grab():
                break
        f_idx += 1

    # Detect genuine collision events on this raw video
    events: List[Dict[str, Any]] = []
    n = len(times)
    last_ev_t = -99.0
    for i in range(7, n - 5):
        if any(menu_flags[i - 4:i + 3]):
            continue
        if max(mean_diffs[i - 1:i + 2]) > 42.0:
            continue
        t_cur = times[i]
        if t_cur < 3.0 or t_cur > dur - 2.0 or (t_cur - last_ev_t) < 8.0:
            continue
        pre_fwd = float(np.mean(fwd_flows[i - 4:i]))
        post_fwd = float(np.min(fwd_flows[i:i + 2]))
        post_mean = float(np.mean(fwd_flows[i:i + 3]))
        lat_jolt = max(abs(lat_flows[i] - lat_flows[i - 1]), abs(lat_flows[i + 1] - lat_flows[i]))

        ev_type = None
        score = 0.0
        if pre_fwd >= 1.35 and post_fwd <= 0.28 and post_mean <= 0.50:
            ev_type = "HARD_IMPACT_STOP"
            score = (pre_fwd - post_fwd) * 2.5 + lat_jolt * 0.8
        elif pre_fwd >= 1.10 and lat_jolt >= 2.25 and post_fwd <= pre_fwd * 0.45:
            ev_type = "SIDESWIPE_JOLT"
            score = lat_jolt * 1.6 + (pre_fwd - post_fwd) * 1.5
        elif pre_fwd >= 0.85 and max(fwd_flows[i:i + 3]) <= 0.22 and float(np.mean(mean_diffs[i:i + 3])) >= 1.5:
            ev_type = "BLOCKED_WALL_STALL"
            score = pre_fwd * 2.2 + 1.2

        if ev_type is not None:
            events.append({
                "vidPath": vpath_str,
                "vidName": vpath.name,
                "tImpact": round(t_cur, 2),
                "eventType": ev_type,
                "preFwd": round(pre_fwd, 2),
                "postFwd": round(post_fwd, 2),
                "latJolt": round(lat_jolt, 2),
                "score": round(score, 2),
            })
            last_ev_t = t_cur

    # Extract `sample_k` evenly-spaced temporal pairs (for accurate real optical flow!) across the video
    corpus_jobs: List[Dict[str, Any]] = []
    start_s = min(3.0, dur * 0.08)
    end_s = max(start_s + 0.5, dur - 1.5)
    n_take = min(sample_k, max(2, int((end_s - start_s) * 1.5)))
    sample_ts = np.linspace(start_s, end_s, n_take)
    dt_pair = 0.35

    for si, ts in enumerate(sample_ts):
        f_prev = max(0, int((ts - dt_pair) * src_fps))
        f_cur = min(nf - 1, int(ts * src_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_prev)
        ok0, fr0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_cur)
        ok1, fr1 = cap.read()
        if not ok1 or fr1 is None:
            continue
        img_p = fdir / f"c{vid_id:04d}_{si:02d}.jpg"
        cv2.imwrite(str(img_p), fr1, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        is_menu, has_gps, nav_dir = analyze_minimap_and_menu(fr1)

        real_fwd = 0.0
        est_dyaw = 0.0
        est_fwd_m = 0.0
        hf_flow = [0.0] * (64 * 36)
        if ok0 and fr0 is not None:
            g0 = cv2.cvtColor(cv2.resize(fr0, (128, 72)), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.resize(fr1, (128, 72)), cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            med_dx = float(np.median(flow[16:44, 24:104, 0]))
            med_dy = float(np.median(flow[44:66, 38:90, 1]))
            est_dyaw = max(-0.22, min(0.22, -med_dx * 0.014))
            real_fwd = max(0.0, med_dy)
            est_fwd_m = max(0.0, min(2.4, real_fwd * 0.20))
            rdx = flow[:, :, 0] - np.median(flow[:, :, 0])
            rdy = flow[:, :, 1] - np.median(flow[:, :, 1])
            mag = np.sqrt(rdx * rdx + rdy * rdy)
            mag_s = cv2.resize(mag, (64, 36), interpolation=cv2.INTER_AREA)
            norm_f = np.clip((mag_s - 0.80) / 2.5, 0.0, 1.0)
            hf_flow = [round(float(v), 3) for v in norm_f.flatten()]

        corpus_jobs.append({
            "jobKind": "CORPUS",
            "groupId": vid_id,
            "vidName": vpath.name,
            "eventType": "CORPUS",
            "imagePath": str(img_p),
            "tSec": round(float(si) * 0.5, 2),
            "tVidSec": round(float(ts), 2),
            "isMenuLikely": is_menu,
            "realFwdFlowPx": round(real_fwd, 3),
            "realLatJoltPx": 0.0,
            "estForwardStepM": round(est_fwd_m, 4),
            "estDeltaYawRad": round(est_dyaw, 4),
            "minimapNavDir": round(nav_dir, 3),
            "minimapHasGPS": has_gps,
            "hfFlow64x36": hf_flow,
        })

    cap.release()
    return {
        "skipped": False,
        "vidId": vid_id,
        "vidName": vpath.name,
        "framesTotal": nf,
        "durationSec": round(dur, 1),
        "events": events,
        "corpusJobs": corpus_jobs,
    }


def extract_collision_window_worker(task: Tuple[int, Dict[str, Any], str]) -> List[Dict[str, Any]]:
    """Extracts 15 frames [-2.0s .. +0.8s @ 5 FPS] for one pure-raw real collision event."""
    ev_id, ev, fdir_str = task
    fdir = Path(fdir_str)
    cap = cv2.VideoCapture(ev["vidPath"])
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    rel_offsets = [round(-2.0 + k * 0.2, 2) for k in range(15)]
    prev_gray = None
    prev_dx = 0.0
    jobs: List[Dict[str, Any]] = []

    for fi, rel_s in enumerate(rel_offsets):
        t_vid = max(0.0, ev["tImpact"] + rel_s)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_vid * src_fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        img_p = fdir / f"ev{ev_id:03d}_{fi:02d}.jpg"
        cv2.imwrite(str(img_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        is_menu, has_gps, nav_dir = analyze_minimap_and_menu(frame)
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

        jobs.append({
            "jobKind": "COLLISION",
            "groupId": ev_id,
            "vidName": ev["vidName"],
            "eventType": ev["eventType"],
            "imagePath": str(img_p),
            "tSec": rel_s,
            "tVidSec": round(t_vid, 2),
            "isMenuLikely": is_menu,
            "realFwdFlowPx": round(real_fwd, 3),
            "realLatJoltPx": round(lat_jolt, 3),
            "estForwardStepM": round(est_fwd_m, 4),
            "estDeltaYawRad": round(est_dyaw, 4),
            "minimapNavDir": round(nav_dir, 3),
            "minimapHasGPS": has_gps,
            "hfFlow64x36": hf_flow,
        })
    cap.release()
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--max-collisions", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_vids = sorted(p for p in OUT_DIR.glob("proof_*.mp4") if p.stat().st_size >= 100_000)
    print(f"Found {len(all_vids)} candidate proof_*.mp4 files; filtering strictly to PURE RAW 854x480 (ZERO HUD overlay)...")
    sys.stdout.flush()

    with tempfile.TemporaryDirectory(prefix="all_raw_520_") as td:
        tdir = Path(td)
        fdir = tdir / "frames"
        fdir.mkdir()

        t0 = time.time()
        tasks = [(i + 1, str(p), str(fdir), args.frames_per_video) for i, p in enumerate(all_vids)]
        raw_videos_scanned = 0
        hud_skipped = 0
        total_raw_frames_in_corpus = 0
        total_raw_sec = 0.0
        all_events: List[Dict[str, Any]] = []
        corpus_jobs: List[Dict[str, Any]] = []

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, res in enumerate(ex.map(scan_raw_video_worker, tasks), start=1):
                if res.get("skipped"):
                    hud_skipped += 1
                    continue
                raw_videos_scanned += 1
                total_raw_frames_in_corpus += res["framesTotal"]
                total_raw_sec += res["durationSec"]
                all_events.extend(res["events"])
                corpus_jobs.extend(res["corpusJobs"])
                if k % 100 == 0 or k == len(tasks):
                    print(f"  Stage 1 Fast Scan: {k}/{len(tasks)} checked | Pure-Raw={raw_videos_scanned} (SkippedHUD/Short={hud_skipped}) | CollisionsFound={len(all_events)} | {time.time() - t0:.1f}s")
                    sys.stdout.flush()

        # Select Top `max_collisions` DIVERSE real collisions (max 1 per raw video so 100 distinct scenes!)
        all_events.sort(key=lambda x: x["score"], reverse=True)
        picked_events: List[Dict[str, Any]] = []
        used_vids = set()
        for ev in all_events:
            if ev["vidName"] in used_vids:
                continue
            used_vids.add(ev["vidName"])
            picked_events.append(ev)
            if len(picked_events) >= args.max_collisions:
                break

        print(f"Stage 1 Complete in {time.time() - t0:.1f}s: {raw_videos_scanned} PURE RAW 854x480 videos ({total_raw_frames_in_corpus:,} total frames / {total_raw_sec/3600.0:.2f} hrs)")
        print(f"  Hunted {len(all_events)} candidate collisions -> extracting causal windows for Top {len(picked_events)} distinct-video collisions...")
        sys.stdout.flush()

        t_ext = time.time()
        coll_jobs: List[Dict[str, Any]] = []
        ev_tasks = [(i + 1, ev, str(fdir)) for i, ev in enumerate(picked_events)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for cjs in ex.map(extract_collision_window_worker, ev_tasks):
                coll_jobs.extend(cjs)
        print(f"  Extracted {len(coll_jobs)} causal collision frames in {time.time() - t_ext:.1f}s")
        sys.stdout.flush()

        all_jobs = corpus_jobs + coll_jobs
        jobs_map = {j["imagePath"]: j["hfFlow64x36"] for j in all_jobs}
        jobs_p = tdir / "jobs.json"
        out_p = tdir / "out.json"
        jobs_p.write_text(json.dumps(all_jobs), encoding="utf-8")

        # Compile & run unified Swift CoreML binary
        swift_src = tdir / "main.swift"
        swift_src.write_text(SWIFT_CORPUS_SRC, encoding="utf-8")
        srcs = [str(NATIVE / "SemanticEnvMapAndS0.swift"), str(NATIVE / "LocalCellGridMap.swift")]
        h = hashlib.sha256(SWIFT_CORPUS_SRC.encode("utf-8"))
        for sp in srcs:
            h.update(Path(sp).read_bytes())
        bin_p = Path(f"/tmp/ps5_all_raw_audit_{h.hexdigest()[:12]}")
        if not bin_p.exists():
            c_res = subprocess.run(["swiftc", "-O"] + srcs + [str(swift_src), "-o", str(bin_p)], capture_output=True, text=True)
            if c_res.returncode != 0:
                print("Compile error:\n" + c_res.stderr[-1200:])
                return 1

        print(f"Stage 2 CoreML Inference starting on {len(all_jobs)} pure-raw frames ({len(corpus_jobs)} corpus + {len(coll_jobs)} collision)...")
        sys.stdout.flush()
        t_inf = time.time()
        proc = subprocess.Popen([str(bin_p), str(MODELS), str(jobs_p), str(out_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            sys.stdout.flush()
        _, err_txt = proc.communicate()
        if proc.returncode != 0:
            print("CoreML run error:\n" + err_txt[-1000:])
            return 1

        parsed = json.loads(out_p.read_text(encoding="utf-8"))
        corpus_out = parsed["corpusFrames"]
        coll_out = parsed["collisionFrames"]
        inf_sec = time.time() - t_inf

        # 1. Aggregate Full-Corpus Conflict Stats
        gameplay_frames = [f for f in corpus_out if not f["isMenuLikely"]]
        menu_frames = len(corpus_out) - len(gameplay_frames)
        cat_counts: Dict[str, int] = {
            "C1_PHANTOM_RED_WALL": 0,
            "C2_MISSED_REAL_WALL": 0,
            "C3_SELF_LEAK": 0,
            "C3_PARKED_AS_HF": 0,
            "C4_WATER_MISS": 0,
            "C4_STAIRS_MISS": 0,
            "C5_NAV_STEER_FIGHT": 0,
        }
        any_conf = []
        per_vid: Dict[str, Dict[str, int]] = {}
        for f in gameplay_frames:
            vn = f["vidName"]
            per_vid.setdefault(vn, {"total": 0, "conflicts": 0})
            per_vid[vn]["total"] += 1
            if f["conflicts"]:
                per_vid[vn]["conflicts"] += 1
                any_conf.append(f)
                for c in f["conflicts"]:
                    cat_counts[c] = cat_counts.get(c, 0) + 1

        clean_vids_zero_conf = sum(1 for v in per_vid.values() if v["conflicts"] == 0)
        avg_ms = sum(f["latencyMs"] for f in corpus_out) / max(1, len(corpus_out))

        # 2. Grade ALL 100 Pure-Raw Real Collisions
        by_ev: Dict[int, List[Dict[str, Any]]] = {}
        for f in coll_out:
            by_ev.setdefault(f["eventId"], []).append(f)
        grades: List[Dict[str, Any]] = []
        v_counts: Dict[str, int] = {
            "EXPLAINED_RED_WALL": 0,
            "EXPLAINED_CAR": 0,
            "EXPLAINED_PERSON": 0,
            "EXPLAINED_WATER": 0,
            "UNEXPLAINED_GAP": 0,
        }
        for ev_id in sorted(by_ev.keys()):
            g = grade_collision_event(by_ev[ev_id])
            grades.append(g)
            v_counts[g["verdict"]] = v_counts.get(g["verdict"], 0) + 1

        n_coll = max(1, len(grades))
        n_exp = sum(1 for g in grades if g["explained"])
        n_avoid = sum(1 for g in grades if g["counterfactualAvoidable"])
        avg_lead = sum(g["leadTimeSec"] for g in grades if g["explained"]) / max(1, n_exp)

        print("=" * 78)
        print(f"FULL-CORPUS PURE-RAW AUDIT COMPLETE ({raw_videos_scanned} RAW 854x480 VIDEOS | {total_raw_frames_in_corpus:,} FRAMES / {total_raw_sec/3600.0:.2f} HRS)")
        print(f"  CoreML Processed: {len(all_jobs)} pure-raw frames in {inf_sec:.1f}s (avg {avg_ms:.1f}ms/f)")
        print(f"  [A] 520-VIDEO CONFLICT RATE: {len(any_conf)}/{len(gameplay_frames)} ({100.0*len(any_conf)/max(1,len(gameplay_frames)):.2f}%) | Clean-0-Conflict Videos: {clean_vids_zero_conf}/{len(per_vid)}")
        for k, v in cat_counts.items():
            print(f"      {k:22s}: {v:4d} ({100.0*v/max(1,len(gameplay_frames)):.2f}%)")
        print(f"  [B] {len(grades)}-COLLISION PURE-RAW EXPLAINABILITY: {n_exp}/{len(grades)} ({100.0*n_exp/n_coll:.1f}%) | Avg Lead: +{avg_lead:.2f}s | S0 Avoidable: {n_avoid}/{len(grades)}")
        for k, v in v_counts.items():
            print(f"      {k:22s}: {v:4d} ({100.0*v/n_coll:.1f}%)")
        print("=" * 78)

        # Save JSON summary
        worst_vids = sorted(
            [{"vidName": vn, **d, "conflictRatePct": round(100.0 * d["conflicts"] / max(1, d["total"]), 1)} for vn, d in per_vid.items()],
            key=lambda x: (-x["conflicts"], x["vidName"]),
        )[:25]
        stats = {
            "pureRawVideosAudited": raw_videos_scanned,
            "hudOrShortVideosSkipped": hud_skipped,
            "totalCorpusFrames": total_raw_frames_in_corpus,
            "totalCorpusHours": round(total_raw_sec / 3600.0, 2),
            "coremlFramesAudited": len(all_jobs),
            "corpusGameplayFrames": len(gameplay_frames),
            "corpusMenuFrames": menu_frames,
            "avgCoreMLMs": round(avg_ms, 2),
            "conflictFrames": len(any_conf),
            "conflictRatePct": round(100.0 * len(any_conf) / max(1, len(gameplay_frames)), 2),
            "zeroConflictVideosCount": clean_vids_zero_conf,
            "categoryCounts": cat_counts,
            "top25WorstVideos": worst_vids,
            "candidateCollisionsHunted": len(all_events),
            "auditedCollisions": len(grades),
            "explainedCollisions": n_exp,
            "explainabilityRatePct": round(100.0 * n_exp / n_coll, 1),
            "avgEarlyWarningLeadSec": round(avg_lead, 2),
            "counterfactualAvoidableCount": n_avoid,
            "collisionVerdictCounts": v_counts,
            "collisionEvents": [{k: v for k, v in g.items() if k != "impactFrame"} for g in grades],
        }
        (OUT_DIR / "all_raw_520_audit_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

        # Stage 3A: Render Pure-Raw Collision Causal Replay Video (Top 20: 6 unexplained + 14 explained diverse!)
        unexp_g = [g for g in grades if not g["explained"]]
        exp_wall = [g for g in grades if g["verdict"] == "EXPLAINED_RED_WALL"]
        exp_car = [g for g in grades if g["verdict"] == "EXPLAINED_CAR"]
        exp_wat = [g for g in grades if g["verdict"] == "EXPLAINED_WATER"]
        exp_ped = [g for g in grades if g["verdict"] == "EXPLAINED_PERSON"]
        reel_grades = (exp_car[:5] + exp_wall[:5] + exp_wat[:3] + exp_ped[:2] + unexp_g[:5])[:20]

        coll_reel = OUT_DIR / "all_raw_520_collision_explainer_reel.mp4"
        w_coll = cv2.VideoWriter(str(coll_reel), cv2.VideoWriter_fourcc(*"avc1"), 5.0, (1280, 760))
        fc = 0
        for g in reel_grades:
            evs_f = sorted(by_ev[g["eventId"]], key=lambda x: x["relSec"])
            for fr in evs_f:
                img = render_explainer_frame(fr, evs_f, g, fc)
                reps = 4 if abs(fr["relSec"]) < 0.08 else 1
                for _ in range(reps):
                    w_coll.write(img)
                    fc += 1
        w_coll.release()

        # Contact Sheet for Top-8 Pure-Raw Collisions (2 CAR + 2 WALL + 2 WATER + 2 UNEXPLAINED)
        sheet_g = (exp_car[:2] + exp_wall[:2] + exp_wat[:2] + unexp_g[:2])
        for g in grades:
            if len(sheet_g) >= 8:
                break
            if g not in sheet_g:
                sheet_g.append(g)
        c_tiles = []
        for idx, g in enumerate(sheet_g[:8]):
            evs_f = sorted(by_ev[g["eventId"]], key=lambda x: x["relSec"])
            c_tiles.append(cv2.resize(render_explainer_frame(g["impactFrame"], evs_f, g, idx), (640, 380), interpolation=cv2.INTER_AREA))
        while len(c_tiles) < 8:
            c_tiles.append(np.zeros((380, 640, 3), dtype=np.uint8))
        cv2.imwrite(
            str(OUT_DIR / "all_raw_520_collision_sheet.jpg"),
            np.vstack([np.hstack([c_tiles[0], c_tiles[1]]), np.hstack([c_tiles[2], c_tiles[3]]), np.hstack([c_tiles[4], c_tiles[5]]), np.hstack([c_tiles[6], c_tiles[7]])]),
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )

        # Stage 3B: Render Pure-Raw Conflict Reel (Top 140 diverse across videos) & Top-8 Sheet
        sorted_conf = sorted(any_conf, key=lambda x: x["severity"], reverse=True)
        picked_c: List[Dict[str, Any]] = []
        v_used: Dict[str, int] = {}
        for f in sorted_conf:
            vn = f["vidName"]
            if v_used.get(vn, 0) >= 3:
                continue
            v_used[vn] = v_used.get(vn, 0) + 1
            picked_c.append(f)
            if len(picked_c) >= 140:
                break
        picked_c.sort(key=lambda x: (x["vidId"], x["tSec"]))

        conf_reel = OUT_DIR / "all_raw_520_conflict_reel.mp4"
        w_conf = cv2.VideoWriter(str(conf_reel), cv2.VideoWriter_fourcc(*"avc1"), 4.0, (1280, 760))
        for i, fr in enumerate(picked_c):
            w_conf.write(render_conflict_frame(fr, jobs_map.get(fr["imagePath"], [0.0] * (64 * 36)), i))
        w_conf.release()

        top8_c: List[np.ndarray] = []
        used_p = set()
        for cat in ["C1_PHANTOM_RED_WALL", "C2_MISSED_REAL_WALL", "C3_SELF_LEAK", "C3_PARKED_AS_HF", "C4_WATER_MISS", "C4_STAIRS_MISS", "C5_NAV_STEER_FIGHT"]:
            cand = [f for f in sorted_conf if cat in f["conflicts"] and f["imagePath"] not in used_p]
            if cand:
                used_p.add(cand[0]["imagePath"])
                top8_c.append(cv2.resize(render_conflict_frame(cand[0], jobs_map.get(cand[0]["imagePath"], [0.0] * (64 * 36)), len(top8_c)), (640, 380), interpolation=cv2.INTER_AREA))
        for f in sorted_conf:
            if len(top8_c) >= 8:
                break
            if f["imagePath"] not in used_p:
                used_p.add(f["imagePath"])
                top8_c.append(cv2.resize(render_conflict_frame(f, jobs_map.get(f["imagePath"], [0.0] * (64 * 36)), len(top8_c)), (640, 380), interpolation=cv2.INTER_AREA))
        while len(top8_c) < 8:
            top8_c.append(np.zeros((380, 640, 3), dtype=np.uint8))
        cv2.imwrite(
            str(OUT_DIR / "all_raw_520_conflict_sheet.jpg"),
            np.vstack([np.hstack([top8_c[0], top8_c[1]]), np.hstack([top8_c[2], top8_c[3]]), np.hstack([top8_c[4], top8_c[5]]), np.hstack([top8_c[6], top8_c[7]])]),
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )

        print("Saved ALL 520-video pure-raw proof reels, contact sheets, and stats JSON!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
