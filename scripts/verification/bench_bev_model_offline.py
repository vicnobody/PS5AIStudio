#!/usr/bin/env python3
"""
Fast (~3s compile!) Standalone Production Swift BEV Model Offline Benchmark & Visual Proof Suite!

Compiles ONLY `BEVTuningStore.swift` + `FSDPerceptionEngine.swift` + `OccupancyBEVMapper.swift` via `swiftc -O`,
then runs:
  Part A: 6 strict geometric/physics unit tests (rotation +90°, forward +2m, 2D ray-casting free-space clearing
          while keeping rear 360° memory, direct close-range YOLO+Depth car projection, isolated-noise & fake-stairs
          suppression, and Heading-Up minimap VO right-turn sign check).
  Part B: Continuous real GTA 6 walking -> boarding video replay (cropped live camera from `walk_360_bev_debug_proof.mp4`),
          evaluating real CoreML DepthAnythingV2 + YOLO26n + YOLO26n-sem -> `OccupancyBEVMapper`, outputting
          4-keyframe before/after comparison strip `/tmp/bev_v2_walk_after_strip.jpg` + full MP4!
  Part C: Continuous real GTA 6 raw city driving video replay (`goal_10x_1mile/run_01_raw.mp4`),
          outputting 4-keyframe strip `/tmp/bev_v2_drive_strip.jpg` + quantitative scorecard!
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
TUNING_SWIFT = ROOT / "Sources/PS5GeminiAgent/Contracts/BEVTuningStore.swift"
FSD_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/FSDPerceptionEngine.swift"
OCC_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/OccupancyBEVMapper.swift"
MODELS_DIR = ROOT / "models"

WALK_VIDEO = ROOT / "logs/tuning_proofs/walk_360_bev_debug_proof.mp4"
DRIVE_VIDEO = ROOT / "logs/tuning_proofs/proof_20261221_164012.mp4"
OUT_WALK_STRIP = Path("/tmp/bev_v3_walk_blueprint_strip.jpg")
OUT_DRIVE_STRIP = Path("/tmp/bev_v3_drive_blueprint_strip.jpg")
OUT_WALK_MP4 = ROOT / "logs/tuning_proofs/bev_v3_blueprint_walk_proof.mp4"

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

func makeSyntheticMinimapFrame(roadAngleDeg: Double, shiftDownPx: Double = 0.0) -> CVPixelBuffer? {
    let w = 640, h = 360
    var pb: CVPixelBuffer?
    CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pb)
    guard let buf = pb else { return nil }
    CVPixelBufferLockBaseAddress(buf, [])
    defer { CVPixelBufferUnlockBaseAddress(buf, []) }
    guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
    let bpr = CVPixelBufferGetBytesPerRow(buf)
    let ptr = base.assumingMemoryBound(to: UInt8.self)
    // Fill dark neutral background (50, 50, 50)
    for y in 0..<h {
        let row = y * bpr
        for x in 0..<w {
            let o = row + x * 4
            ptr[o] = 48; ptr[o+1] = 48; ptr[o+2] = 48; ptr[o+3] = 255
        }
    }
    // Draw a crisp T-intersection road skeleton inside GTA 6 bottom-left minimap ROI:
    // x in [2.6%..16.4%], y in [75.2%..92.0%]
    let x0 = Double(w) * 0.026, roiW = Double(w) * 0.138
    let y0 = Double(h) * 0.752, roiH = Double(h) * 0.168
    let cx = x0 + roiW * 0.5, cy = y0 + roiH * 0.5
    let rad = roadAngleDeg * Double.pi / 180.0
    let cA = cos(rad), sA = sin(rad)
    for py in Int(y0)..<Int(y0 + roiH) {
        let row = py * bpr
        for px in Int(x0)..<Int(x0 + roiW) {
            // Unrotate by roadAngleDeg around (cx, cy) to draw rotated T-road
            let dx = Double(px) - cx
            let dy = Double(py) - cy - shiftDownPx
            let ux = dx * cA + dy * sA
            let uy = -dx * sA + dy * cA
            let onVert = abs(ux) <= 4.0 && uy >= -26.0 && uy <= 26.0
            let onHoriz = abs(uy + 12.0) <= 4.0 && ux >= -26.0 && ux <= 26.0
            if onVert || onHoriz {
                let o = row + px * 4
                ptr[o] = 175; ptr[o+1] = 175; ptr[o+2] = 175; ptr[o+3] = 255
            }
        }
    }
    return buf
}

func cellCentroid(_ snap: OccupancyGridSnapshot, kind: UInt8) -> (count: Int, latM: Double, distM: Double) {
    let n = snap.gridSize
    let half = Double(n) * 0.5
    var cnt = 0, sLat = 0.0, sDist = 0.0
    for gy in 0..<n {
        for gx in 0..<n {
            if snap.cells[gy * n + gx] == kind {
                cnt += 1
                sLat += ((Double(gx) + 0.5) - half) * snap.cellSizeM
                sDist += (half - (Double(gy) + 0.5)) * snap.cellSizeM
            }
        }
    }
    if cnt == 0 { return (0, 0, 0) }
    return (cnt, sLat / Double(cnt), sDist / Double(cnt))
}

func runSyntheticGeometryTests() -> [[String: Any]] {
    var results: [[String: Any]] = []
    let noTrav = TraversabilitySnapshot(stairsScore: 0, wallBlockScore: 0)

    // Test 1: Right turn +90° must rotate a straight-ahead car (0, +4m) to straight-LEFT (-4m, 0)!
    do {
        let m = OccupancyBEVMapper()
        let car = FSDDetectedObstacle(
            id: 1, source: "YOLO+DEPTH", label: "CAR", confidence: 0.9,
            x1: 0.42, y1: 0.45, x2: 0.58, y2: 0.65, contour: [],
            distM: 4.0, lateralM: 0.0, widthM: 1.8, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [car], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
        // Turn right +90° in 10 smooth steps (9° each) without re-seeing the car
        var snap = m.latestSnapshot()
        for step in 1...10 {
            snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 9.0, now: 1.0 + Double(step) * 0.05)
        }
        let c = cellCentroid(snap, kind: 6)
        let ok = c.count >= 1 && abs(c.latM - (-4.0)) <= 0.85 && abs(c.distM - 0.0) <= 0.85
        results.append(["name": "01_right_turn_90deg", "pass": ok, "detail": String(format: "cnt=%d lat=%.2fm (exp -4.0) dist=%.2fm (exp 0.0)", c.count, c.latM, c.distM)])
    }

    // Test 2: Moving forward +2.0m must shift a static wall from +5.0m to +3.0m!
    do {
        let m = OccupancyBEVMapper()
        let wall = FSDDetectedObstacle(
            id: 2, source: "DEPTH", label: "WALL", confidence: 0.9,
            x1: 0.35, y1: 0.40, x2: 0.65, y2: 0.65, contour: [],
            distM: 5.0, lateralM: 0.0, widthM: 2.5, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [wall], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [wall], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.1)
        // Walk forward (~2.2m/s fallback for ~0.95s -> ~2.0m)
        var snap = m.latestSnapshot()
        for step in 1...10 {
            snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: true, throttleNorm: 0.5, compassDeltaYawDeg: 0, now: 1.1 + Double(step) * 0.10)
        }
        let c = cellCentroid(snap, kind: 2)
        let ok = c.count >= 2 && c.distM < 4.3 && c.distM > 1.8
        results.append(["name": "02_forward_motion_shift", "pass": ok, "detail": String(format: "cnt=%d dist=%.2fm (moved closer from 5.0m)", c.count, c.distM)])
    }

    // Test 3: 2D Ray-Casting Free-Space Clearing erases stale front ghost while PRESERVING rear 360° memory!
    do {
        let m = OccupancyBEVMapper()
        let frontGhost = FSDDetectedObstacle(
            id: 3, source: "DEPTH", label: "WALL", confidence: 0.9,
            x1: 0.62, y1: 0.48, x2: 0.74, y2: 0.64, contour: [],
            distM: 3.0, lateralM: 0.85, widthM: 1.2, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        // Stamp front wall, spin 180° so it becomes REAR memory, then stamp another front ghost
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [frontGhost], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [frontGhost], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.1)
        for s in 1...18 {
            _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 10.0, now: 1.1 + Double(s) * 0.04)
        }
        // Now stamp a ghost right in front at +3.0m
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [frontGhost], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 2.0)
        // Feed 4 clear-road frames (flat road depth ramp + road semantic cls=6) -> front ghost MUST vanish, rear wall MUST survive!
        var flatDepth = [Float](repeating: 0.05, count: 214 * 120)
        for y in 0..<120 {
            let yn = Float(y) / 119.0
            let v: Float = yn < 0.42 ? 0.05 : min(0.95, max(0.08, (yn - 0.36) * 1.45))
            for x in 0..<214 { flatDepth[y * 214 + x] = v }
        }
        var roadSem = [UInt8](repeating: 2, count: 64 * 64)
        for y in 26..<64 { for x in 0..<64 { roadSem[y * 64 + x] = 6 } }
        var snap = m.latestSnapshot()
        for k in 1...4 {
            snap = m.update(pixelBuffer: nil, depth214: flatDepth, yoloObjects: [], semClassMap64: roadSem, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 2.1 + Double(k) * 0.1)
        }
        var frontWall = 0, rearWall = 0
        let n = snap.gridSize, half = n / 2
        for gy in 0..<n {
            for gx in 0..<n {
                if snap.cells[gy * n + gx] == 2 {
                    if gy < half - 2 { frontWall += 1 }
                    else if gy > half + 2 { rearWall += 1 }
                }
            }
        }
        let ok = (frontWall == 0 && rearWall >= 2)
        results.append(["name": "03_raycast_clear_front_keep_rear", "pass": ok, "detail": "frontGhost=\(frontWall) (exp 0), rearMemory=\(rearWall) (exp >=2)"])
    }

    // Test 4: Direct YOLO+Depth Close-Range Car Contour (even when fsdObstacles is EMPTY!)
    do {
        let m = OccupancyBEVMapper()
        var synthDepth = [Float](repeating: 0.05, count: 214 * 120)
        for y in 0..<120 {
            let yn = Float(y) / 119.0
            let v: Float = yn < 0.42 ? 0.05 : min(0.92, max(0.08, (yn - 0.36) * 1.35))
            for x in 0..<214 { synthDepth[y * 214 + x] = v }
        }
        // Put a prominent red van protruding on the right-front (x: 0.56..0.84, y: 0.44..0.72) at close depth ~0.46
        for y in 52..<86 {
            for x in 120..<180 { synthDepth[y * 214 + x] = 0.46 }
        }
        var sem = [UInt8](repeating: 2, count: 64 * 64)
        for y in 26..<64 { for x in 0..<64 { sem[y * 64 + x] = 6 } }
        let yoloCar = DetectedSceneObject(label: "car", confidence: 0.88, x: 0.56, y: 0.44, w: 0.28, h: 0.28)
        let snap = m.update(pixelBuffer: nil, depth214: synthDepth, yoloObjects: [yoloCar], semClassMap64: sem, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
        let c = cellCentroid(snap, kind: 6)
        let ok = c.count >= 6 && c.latM > 0.3 && c.distM >= 0.8 && c.distM <= 5.5
        results.append(["name": "04_direct_yolo_depth_car", "pass": ok, "detail": String(format: "carCells=%d lat=%.2fm (>0.3) dist=%.2fm (0.8..5.5)", c.count, c.latM, c.distM)])
    }

    // Test 5: No fake stairs flood when blocked with traversability.stairsScore=0.50 & zero semantic stairs!
    do {
        let m = OccupancyBEVMapper()
        let fakeStairTrav = TraversabilitySnapshot(stairsScore: 0.55, wallBlockScore: 0.80)
        let snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: fakeStairTrav, fsdObstacles: [], isDriving: false, movingForward: true, throttleNorm: 0.8, compassDeltaYawDeg: 0, now: 2.0)
        let ok = (snap.stairsCellCount == 0)
        results.append(["name": "05_no_fake_stairs_flood", "pass": ok, "detail": "stairsCellCount=\(snap.stairsCellCount) (exp 0)"])
    }

    // Test 6: Heading-Up Minimap VO rotation sign check (right turn +6° rotates map features CCW by 6° -> VO yawRate > 0!)
    do {
        let m = OccupancyBEVMapper()
        if let pb1 = makeSyntheticMinimapFrame(roadAngleDeg: 0.0),
           let pb2 = makeSyntheticMinimapFrame(roadAngleDeg: -6.0) { // CCW -6° in screen coords = right turn +6°!
            _ = m.update(pixelBuffer: pb1, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
            let snap2 = m.update(pixelBuffer: pb2, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.1)
            let ok = snap2.voValid && snap2.voYawRateDegPerSec > 5.0
            results.append(["name": "06_minimap_vo_right_turn_sign", "pass": ok, "detail": String(format: "voValid=%@ conf=%.2f yawRate=%.1f deg/s (exp > +5.0)", snap2.voValid ? "true" : "false", snap2.voConfidence, snap2.voYawRateDegPerSec)])
        } else {
            results.append(["name": "06_minimap_vo_right_turn_sign", "pass": false, "detail": "failed to build synthetic minimap"])
        }
    }

    // Test 7: Full 360° in-place spin (36 x 10°) MUST preserve a thin front wall with ZERO resampling erosion!
    do {
        let m = OccupancyBEVMapper()
        let wall = FSDDetectedObstacle(
            id: 7, source: "DEPTH", label: "WALL", confidence: 0.9,
            x1: 0.40, y1: 0.42, x2: 0.60, y2: 0.62, contour: [],
            distM: 4.0, lateralM: 0.0, widthM: 2.0, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        _ = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [wall], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
        let before = cellCentroid(m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [wall], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.1), kind: 2)
        var snap = m.latestSnapshot()
        var maxFlip = 0.0
        for step in 1...36 {
            snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 10.0, now: 1.1 + Double(step) * 0.04)
            maxFlip = max(maxFlip, snap.worldFlipRate)
        }
        let after = cellCentroid(snap, kind: 2)
        let ok = after.count >= before.count - 1 && abs(after.latM - before.latM) <= 0.25 && abs(after.distM - before.distM) <= 0.25
        results.append(["name": "07_full_360_lossless_spin", "pass": ok, "detail": String(format: "before=(%d,%.2f,%.2f) after=(%d,%.2f,%.2f)", before.count, before.latM, before.distM, after.count, after.latM, after.distM)])
        let flipOk = (maxFlip <= 0.02)
        results.append(["name": "08_360_spin_zero_cell_flip", "pass": flipOk, "detail": String(format: "maxWorldFlipRate=%.2f%% (exp <= 2.0%%)", maxFlip * 100.0)])
    }

    // Test 9: Visual Horizon Panoramic Yaw Odometry (textured skyline shifted left = camera right turn +6.0°, NO minimap/compass!)
    do {
        func makeSkylineFrame(shiftPx: Int) -> CVPixelBuffer? {
            let w = 640, h = 360
            var pb: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pb)
            guard let buf = pb else { return nil }
            CVPixelBufferLockBaseAddress(buf, [])
            defer { CVPixelBufferUnlockBaseAddress(buf, []) }
            guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
            let bpr = CVPixelBufferGetBytesPerRow(buf)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<h {
                let row = y * bpr
                for x in 0..<w {
                    let o = row + x * 4
                    let sx = x + shiftPx // positive shiftPx shifts skyline LEFT -> simulates camera turning RIGHT!
                    var v: UInt8 = 180
                    if y >= 55 && y <= 150 {
                        // Crisp vertical skyscraper silhouettes
                        let inTower1 = (sx >= 130 && sx <= 185 && y >= 70)
                        let inTower2 = (sx >= 260 && sx <= 330 && y >= 60)
                        let inTower3 = (sx >= 420 && sx <= 490 && y >= 85)
                        v = (inTower1 || inTower2 || inTower3) ? 45 : 210
                    } else if y > 150 {
                        v = 65
                    }
                    ptr[o] = v; ptr[o+1] = v; ptr[o+2] = v; ptr[o+3] = 255
                }
            }
            return buf
        }
        let m = OccupancyBEVMapper()
        // At w=640, 88% crop = 563.2px covers ~54.5° (HFOV ~61.9° * 0.88), so shiftPx = +55px ~ +5.3° right turn!
        if let pb1 = makeSkylineFrame(shiftPx: 0), let pb2 = makeSkylineFrame(shiftPx: 55) {
            _ = m.update(pixelBuffer: pb1, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0)
            let snap2 = m.update(pixelBuffer: pb2, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.1)
            let ok = snap2.egoYawDeg >= 3.5 && snap2.egoYawDeg <= 7.5
            results.append(["name": "09_visual_horizon_yaw_odometry", "pass": ok, "detail": String(format: "measuredYaw=%.2f° (exp ~5.3°, no compass/minimap!)", snap2.egoYawDeg)])
        } else {
            results.append(["name": "09_visual_horizon_yaw_odometry", "pass": false, "detail": "failed to build skyline frame"])
        }
    }

    // Test 10: Structured Building & Vehicle OBB Dimensions (25cm clusters -> real-scale CAR & WALL/BUILDING boxes, preserved across 360°!)
    do {
        let m = OccupancyBEVMapper()
        let wall = FSDDetectedObstacle(
            id: 10, source: "DEPTH", label: "WALL", confidence: 0.95,
            x1: 0.25, y1: 0.40, x2: 0.75, y2: 0.62, contour: [],
            distM: 5.5, lateralM: -1.5, widthM: 4.5, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        let car = FSDDetectedObstacle(
            id: 11, source: "YOLO+DEPTH", label: "CAR", confidence: 0.95,
            x1: 0.55, y1: 0.45, x2: 0.78, y2: 0.68, contour: [],
            distM: 3.5, lateralM: 2.2, widthM: 2.0, threat: "ORANGE",
            inCorridor: true, ttcSeconds: nil
        )
        var snap = m.latestSnapshot()
        for k in 0..<4 {
            snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [wall, car], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 0, now: 1.0 + Double(k) * 0.1)
        }
        let objsBefore = snap.objects
        let carBefore = objsBefore.first { $0.category == "CAR" || $0.category == "VAN" }
        let wallBefore = objsBefore.first { $0.category == "WALL" || $0.category == "BUILDING" }
        // Spin full 360° -> both OBB footprints MUST stay locked with same IDs & identical world coords/sizes!
        for step in 1...36 {
            snap = m.update(pixelBuffer: nil, depth214: nil, yoloObjects: [], semClassMap64: nil, traversability: noTrav, fsdObstacles: [], isDriving: false, movingForward: false, throttleNorm: 0, compassDeltaYawDeg: 10.0, now: 1.4 + Double(step) * 0.04)
        }
        let carAfter = snap.objects.first { $0.id == carBefore?.id }
        let wallAfter = snap.objects.first { $0.id == wallBefore?.id }
        let okCar = (carBefore != nil && carAfter != nil && carAfter!.lengthM >= 3.8 && carAfter!.widthM >= 1.7 && abs(carAfter!.worldX - carBefore!.worldX) <= 0.35)
        let okWall = (wallBefore != nil && wallAfter != nil && wallAfter!.lengthM >= 3.5 && abs(wallAfter!.worldY - wallBefore!.worldY) <= 0.35)
        let detStr = "car=\(carAfter.map { String(format: "%@(%.1fx%.1fm)", $0.category, $0.lengthM, $0.widthM) } ?? "nil") wall=\(wallAfter.map { String(format: "%@(%.1fx%.1fm)", $0.category, $0.lengthM, $0.widthM) } ?? "nil")"
        results.append(["name": "10_structured_obb_dims_360", "pass": okCar && okWall, "detail": detStr])
    }

    return results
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
struct BEVOfflineBenchMain {
    static func main() throws {
        let args = CommandLine.arguments
        let modelsDir = URL(fileURLWithPath: args[1])
        let manifestPath = args[2]
        let outJson = args[3]

        let unitResults = runSyntheticGeometryTests()

        let cfg = MLModelConfiguration(); cfg.computeUnits = .all
        let depthM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("DepthAnythingV2SmallF16.mlmodelc"), configuration: cfg))
        let yoloM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n.mlmodelc"), configuration: cfg))
        let semM = try VNCoreMLModel(for: MLModel(contentsOf: modelsDir.appendingPathComponent("yolo26n-sem-ade20k_fast64.mlmodelc"), configuration: cfg))

        let manifestData = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
        let sequences = (try JSONSerialization.jsonObject(with: manifestData) as? [[String: Any]]) ?? []

        var seqOutputs: [[String: Any]] = []
        for seq in sequences {
            let seqName = (seq["name"] as? String) ?? "seq"
            let frames = (seq["frames"] as? [[String: Any]]) ?? []
            let fsd = FSDPerceptionEngine()
            let mapper = OccupancyBEVMapper()
            var frameResults: [[String: Any]] = []
            var totalOccMs = 0.0

            for f in frames {
                guard let path = f["path"] as? String,
                      let cg = loadCGImage(path),
                      let pb = loadBGRA(cg) else { continue }
                let ts = (f["ts"] as? Double) ?? 0.0
                let isDrv = (f["isDriving"] as? Bool) ?? false
                let moving = (f["movingForward"] as? Bool) ?? false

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
                    throttleNorm: isDrv ? 0.55 : 0.35,
                    compassDeltaYawDeg: 0.0,
                    now: ts
                )
                let occMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                totalOccMs += occMs

                var carCells = 0, wallCells = 0, brkCells = 0, freeCells = 0, waterCells = 0, stairsCells = 0, pedCells = 0
                for k in occ.cells {
                    switch k {
                    case 1: freeCells += 1
                    case 2, 5: wallCells += 1
                    case 3: waterCells += 1
                    case 4: stairsCells += 1
                    case 6: carCells += 1
                    case 7: brkCells += 1
                    case 8: pedCells += 1
                    default: break
                    }
                }
                let yoloCarCount = yoloObjs.filter { ["car", "truck", "bus", "motorcycle"].contains($0.label.lowercased()) }.count
                frameResults.append([
                    "path": path,
                    "ts": ts,
                    "isDriving": isDrv,
                    "occMs": occMs,
                    "gridSize": occ.gridSize,
                    "cellSizeM": occ.cellSizeM,
                    "voValid": occ.voValid,
                    "voSpeedMps": occ.voSpeedMps,
                    "voYawDegS": occ.voYawRateDegPerSec,
                    "egoYawDeg": occ.egoYawDeg,
                    "worldFlipRate": occ.worldFlipRate,
                    "objects": occ.objects.map { $0.toDictionary() },
                    "yoloCarCount": yoloCarCount,
                    "carCells": carCells,
                    "wallCells": wallCells,
                    "brkCells": brkCells,
                    "freeCells": freeCells,
                    "waterCells": waterCells,
                    "stairsCells": stairsCells,
                    "pedCells": pedCells,
                    "yoloBoxes": yoloObjs.map { ["l": $0.label, "x": $0.x, "y": $0.y, "w": $0.w, "h": $0.h] },
                    "cells": occ.cells.map { Int($0) }
                ])
            }
            seqOutputs.append([
                "name": seqName,
                "avgOccMs": frameResults.isEmpty ? 0.0 : (totalOccMs / Double(frameResults.count)),
                "frames": frameResults
            ])
        }

        let finalObj: [String: Any] = [
            "unitTests": unitResults,
            "sequences": seqOutputs
        ]
        try JSONSerialization.data(withJSONObject: finalObj).write(to: URL(fileURLWithPath: outJson))
    }
}
"""


def extract_video_frames(video_path: Path, out_dir: Path, crop_left_960: bool, max_frames: int, stride: int, drive_switch_ts: float = 9999.0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    frames = []
    idx = 0
    saved = 0
    while saved < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            if crop_left_960 and fr.shape[1] >= 1200:
                # Left panel is 960x540; strip bottom 26px status text bar so CoreML sees clean game pixels
                fr = fr[:512, :960]
                fr = cv2.resize(fr, (960, 540))
            ts = idx / fps
            p = out_dir / f"f_{saved:04d}.jpg"
            cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append({
                "path": str(p),
                "ts": round(ts, 3),
                "isDriving": bool(ts >= drive_switch_ts),
                "movingForward": True,
            })
            saved += 1
        idx += 1
    cap.release()
    return frames


def draw_bev_panel(fr_meta: dict, w: int = 440, h: int = 540) -> np.ndarray:
    canvas = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    gN = int(fr_meta["gridSize"])
    cM = float(fr_meta["cellSizeM"])
    halfG = gN * 0.5
    max_m = max(6.0, halfG * cM)
    cx, cy = w // 2, int(h * 0.55)
    px_per_m = (min(w, h) * 0.44) / max_m

    step_m = 2 if max_m <= 8.0 else 4
    for m in range(-int(max_m), int(max_m) + 1, step_m):
        gx = int(cx + m * px_per_m)
        gy = int(cy - m * px_per_m)
        col = (52, 60, 72) if m == 0 else (34, 39, 46)
        cv2.line(canvas, (gx, 32), (gx, h - 24), col, 1)
        cv2.line(canvas, (10, gy), (w - 10, gy), col, 1)
        if m > 0:
            cv2.putText(canvas, f"+{m}m", (12, max(44, gy - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 160, 175), 1)

    col_map = {
        2: (55, 55, 245),    # RED solid wall
        5: (25, 25, 255),    # Persistent RED wall
        3: (255, 165, 25),   # Bright BLUE water
        4: (180, 245, 70),   # Mint stairs
        6: (75, 220, 65),    # GREEN vehicle
        7: (30, 175, 255),   # ORANGE breakable/pole/fence
        8: (0, 230, 255),    # YELLOW person
    }
    cells = fr_meta["cells"]
    cell_px = max(3, int(cM * px_per_m) + 1)
    for idx, k in enumerate(cells):
        if k not in col_map:
            continue
        gy = idx // gN
        gx = idx % gN
        lat_m = ((gx + 0.5) - halfG) * cM
        dist_m = (halfG - (gy + 0.5)) * cM
        px = int(cx + lat_m * px_per_m)
        py = int(cy - dist_m * px_per_m)
        cv2.rectangle(canvas, (px - cell_px // 2, py - cell_px // 2), (px + cell_px // 2, py + cell_px // 2), col_map[k], -1)

    # Draw structured world-locked Building / Wall & Vehicle OBB outlines with true meter dimensions!
    for obj in (fr_meta.get("objects") or []):
        lat_m = float(obj.get("centerLatM", 0.0))
        dist_m = float(obj.get("centerDistM", 0.0))
        if abs(lat_m) > max_m + 1.0 or abs(dist_m) > max_m + 1.0:
            continue
        w_m = float(obj.get("widthM", 1.0))
        l_m = float(obj.get("lengthM", 2.0))
        yaw_rad = math.radians(float(obj.get("yawDeg", 0.0)))
        cat = str(obj.get("category", "WALL"))
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        # Box half-extents: major axis along yaw_rad (0 = up/-Y on canvas, +90° = right/+X)
        hl = l_m * 0.5 * px_per_m
        hw = w_m * 0.5 * px_per_m
        ux, uy = math.sin(yaw_rad), -math.cos(yaw_rad)
        vx, vy = math.cos(yaw_rad), math.sin(yaw_rad)
        ocx, ocy = cx + lat_m * px_per_m, cy - dist_m * px_per_m
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        col = (120, 255, 140) if is_veh else (120, 120, 255)
        cv2.polylines(canvas, [pts], True, col, 2, cv2.LINE_AA)
        tag = f"{cat} {l_m:.1f}x{w_m:.1f}m"
        cv2.putText(canvas, tag, (max(6, min(w - 115, int(ocx) - 36)), max(42, int(ocy) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    is_drv = bool(fr_meta["isDriving"])
    if is_drv:
        ew, eh = max(14, int(1.9 * px_per_m)), max(26, int(4.3 * px_per_m))
        cv2.rectangle(canvas, (cx - ew // 2, cy - eh // 2), (cx + ew // 2, cy + eh // 2), (80, 205, 110), -1)
        cv2.rectangle(canvas, (cx - ew // 2, cy - eh // 2), (cx + ew // 2, cy + eh // 2), (255, 255, 255), 1)
    else:
        cv2.circle(canvas, (cx, cy), 8, (80, 240, 120), -1)
        cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), 1)
    cv2.arrowedLine(canvas, (cx, cy), (cx, cy - 18), (255, 255, 255), 2, tipLength=0.4)

    mode_s = "DRIVE 50cm" if is_drv else "WALK 25cm"
    flip_pct = float(fr_meta.get("worldFlipRate", 0.0)) * 100.0
    yaw_d = float(fr_meta.get("egoYawDeg", 0.0))
    hdr = f"BEV v3 {mode_s} | Yaw:{yaw_d:+.0f}deg Flip:{flip_pct:.1f}% Obj:{len(fr_meta.get('objects') or [])} {fr_meta['occMs']:.2f}ms"
    cv2.rectangle(canvas, (0, 0), (w, 28), (12, 16, 22), -1)
    cv2.putText(canvas, hdr, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 255, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, "OBB: GREEN=Car(LxWm) RED=Bldg/Wall(LxWm) BLANK=Walk", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 210, 220), 1, cv2.LINE_AA)
    return canvas


def draw_world_blueprint_panel(fr_meta: dict, w: int = 360, h: int = 540) -> np.ndarray:
    """North-Up World-Fixed CAD Blueprint View: stationary buildings & cars stay NAILED to world coords while ego arrow rotates!"""
    canvas = np.full((h, w, 3), (12, 16, 24), dtype=np.uint8)
    max_m = 10.0
    cx, cy = w // 2, int(h * 0.52)
    px_per_m = (min(w, h) * 0.44) / max_m
    for m in range(-10, 11, 2):
        gx = int(cx + m * px_per_m)
        gy = int(cy - m * px_per_m)
        col = (44, 52, 66) if m == 0 else (26, 31, 40)
        cv2.line(canvas, (gx, 32), (gx, h - 24), col, 1)
        cv2.line(canvas, (8, gy), (w - 8, gy), col, 1)

    yaw_deg = float(fr_meta.get("egoYawDeg", 0.0))
    yaw_rad = math.radians(yaw_deg)
    # Draw camera FOV cone rotated by egoYawDeg in world-fixed blueprint
    for edge_deg in (-38.0, +38.0):
        er = math.radians(yaw_deg + edge_deg)
        cv2.line(canvas, (cx, cy), (int(cx + math.sin(er) * 9.0 * px_per_m), int(cy - math.cos(er) * 9.0 * px_per_m)), (50, 75, 95), 1, cv2.LINE_AA)

    for obj in (fr_meta.get("objects") or []):
        wx = float(obj.get("worldX", 0.0))
        wy = float(obj.get("worldY", 0.0))
        if abs(wx) > max_m + 1.5 or abs(wy) > max_m + 1.5:
            continue
        w_m = float(obj.get("widthM", 1.0))
        l_m = float(obj.get("lengthM", 2.0))
        obj_world_yaw = math.radians(float(obj.get("yawDeg", 0.0)) + yaw_deg)
        cat = str(obj.get("category", "WALL"))
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        locked = bool(obj.get("isLocked", False))
        hl = l_m * 0.5 * px_per_m
        hw = w_m * 0.5 * px_per_m
        ux, uy = math.sin(obj_world_yaw), -math.cos(obj_world_yaw)
        vx, vy = math.cos(obj_world_yaw), math.sin(obj_world_yaw)
        ocx, ocy = cx + wx * px_per_m, cy - wy * px_per_m
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        fill_col = (35, 110, 50) if is_veh else (45, 40, 125)
        line_col = (100, 255, 130) if is_veh else (100, 120, 255)
        cv2.fillPoly(canvas, [pts], fill_col)
        cv2.polylines(canvas, [pts], True, line_col, 2 if locked else 1, cv2.LINE_AA)
        tag = f"#{obj.get('id',0)} {cat} {l_m:.1f}x{w_m:.1f}m"
        cv2.putText(canvas, tag, (max(6, min(w - 125, int(ocx) - 40)), max(42, int(ocy) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (235, 245, 255), 1, cv2.LINE_AA)

    # Rotating EGO arrow in fixed world blueprint!
    cv2.circle(canvas, (cx, cy), 7, (70, 235, 130), -1)
    nx, ny = int(cx + math.sin(yaw_rad) * 20), int(cy - math.cos(yaw_rad) * 20)
    cv2.arrowedLine(canvas, (cx, cy), (nx, ny), (255, 255, 255), 2, tipLength=0.4)

    cv2.rectangle(canvas, (0, 0), (w, 28), (12, 16, 22), -1)
    cv2.putText(canvas, f"WORLD BLUEPRINT (North-Up) | EgoYaw:{yaw_deg:+.1f}deg", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Static BLDG/CAR stay NAILED while Ego rotates!", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (175, 195, 215), 1, cv2.LINE_AA)
    return canvas


def render_pair(fr_meta: dict) -> np.ndarray:
    img = cv2.imread(fr_meta["path"])
    img = cv2.resize(img, (960, 540))
    for b in fr_meta.get("yoloBoxes") or []:
        x1, y1 = int(b["x"] * 960), int(b["y"] * 540)
        x2, y2 = int((b["x"] + b["w"]) * 960), int((b["y"] + b["h"]) * 540)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 240, 120), 2)
        cv2.putText(img, b["l"], (x1 + 2, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 240, 120), 1, cv2.LINE_AA)
    bar = f"t={fr_meta['ts']:4.1f}s | {'DRIVE' if fr_meta['isDriving'] else 'WALK'} | VO:{'LOCK' if fr_meta['voValid'] else 'OFF'} {fr_meta['voSpeedMps']:.1f}m/s | YoloCars:{fr_meta['yoloCarCount']} -> BevCarCells:{fr_meta['carCells']} | Wall:{fr_meta['wallCells']} Stairs:{fr_meta['stairsCells']}"
    cv2.rectangle(img, (0, 514), (960, 540), (14, 18, 24), -1)
    cv2.putText(img, bar, (8, 532), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 248, 255), 1, cv2.LINE_AA)
    bev = draw_bev_panel(fr_meta, 440, 540)
    bp = draw_world_blueprint_panel(fr_meta, 360, 540)
    return np.hstack([img, bev, bp])


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bev_v2_bench_") as td:
        td_path = Path(td)
        ms = td_path / "main.swift"
        ob = td_path / "bev_v2_bench"
        mf = td_path / "manifest.json"
        oj = td_path / "out.json"

        t_c0 = time.time()
        ms.write_text(SWIFT_HARNESS, encoding="utf-8")
        cmd = ["swiftc", "-O", "-parse-as-library", str(ms), str(TUNING_SWIFT), str(FSD_SWIFT), str(OCC_SWIFT), "-o", str(ob)]
        c = subprocess.run(cmd, capture_output=True, text=True)
        compile_s = time.time() - t_c0
        if c.returncode != 0:
            print(f"❌ Standalone BEV compile FAILED ({compile_s:.1f}s):\n{c.stderr}")
            return 1
        print(f"✅ Standalone Production BEV Swift compiled in {compile_s:.2f}s!")

        sequences = []
        if WALK_VIDEO.exists():
            w_dir = td_path / "walk_frames"
            w_dir.mkdir()
            # 10 fps source -> stride 2 = 5 fps (0.2s/frame!) so Visual Horizon Yaw tracks every real turn smoothly!
            w_frames = extract_video_frames(WALK_VIDEO, w_dir, crop_left_960=True, max_frames=125, stride=2, drive_switch_ts=22.5)
            sequences.append({"name": "walk_360_to_board_van", "frames": w_frames})
        if DRIVE_VIDEO.exists():
            d_dir = td_path / "drive_frames"
            d_dir.mkdir()
            d_frames = extract_video_frames(DRIVE_VIDEO, d_dir, crop_left_960=False, max_frames=32, stride=25, drive_switch_ts=0.0)
            sequences.append({"name": "city_cruise_raw_drive", "frames": d_frames})

        mf.write_text(json.dumps(sequences), encoding="utf-8")
        t_r0 = time.time()
        r = subprocess.run([str(ob), str(MODELS_DIR), str(mf), str(oj)], capture_output=True, text=True)
        run_s = time.time() - t_r0
        if r.returncode != 0:
            print(f"❌ Run failed:\n{r.stderr}\n{r.stdout}")
            return 1
        data = json.loads(oj.read_text())

        print(f"\n=== PART A: SYNTHETIC GEOMETRY & PHYSICS UNIT TESTS (run={run_s:.2f}s) ===")
        all_unit_ok = True
        for u in data["unitTests"]:
            mark = "✅ PASS" if u["pass"] else "❌ FAIL"
            if not u["pass"]:
                all_unit_ok = False
            print(f"  {mark}  {u['name']:<32s} | {u['detail']}")

        print("\n=== PART B & C: REAL GTA 6 CONTINUOUS VIDEO BEV v2 BENCHMARK ===")
        for seq in data["sequences"]:
            frs = seq["frames"]
            if not frs:
                continue
            avg_ms = seq["avgOccMs"]
            max_water = max(f["waterCells"] for f in frs)
            max_stairs = max(f["stairsCells"] for f in frs)
            car_vis_frames = [f for f in frs if f["yoloCarCount"] > 0]
            car_hit_frames = [f for f in car_vis_frames if f["carCells"] >= 4]
            car_recall = (len(car_hit_frames) / len(car_vis_frames) * 100.0) if car_vis_frames else 100.0
            avg_wall = sum(f["wallCells"] for f in frs) / len(frs)
            avg_free = sum(f["freeCells"] for f in frs) / len(frs)
            avg_flip = sum(float(f.get("worldFlipRate", 0.0)) for f in frs) / len(frs) * 100.0
            yaws = [float(f.get("egoYawDeg", 0.0)) for f in frs]
            yaw_span = (max(yaws) - min(yaws)) if yaws else 0.0
            locked_objs = max((sum(1 for o in (f.get("objects") or []) if o.get("isLocked")) for f in frs), default=0)
            print(f"  [{seq['name']}] frames={len(frs)} | avgOccMs={avg_ms:.2f}ms ({1000.0/max(0.05,avg_ms):.0f} Hz) | carRecall={car_recall:.1f}% ({len(car_hit_frames)}/{len(car_vis_frames)}) | avgWorldFlip={avg_flip:.1f}% | visualYawSpan={yaw_span:.1f}deg | peakLockedOBBs={locked_objs} | maxWater={max_water} | maxStairs={max_stairs}")

            if seq["name"] == "walk_360_to_board_van":
                # Pick timestamps closest to 2.2s, 8.5s, 17.4s, 25.3s for exact 1:1 comparison with walk360_strip.jpg!
                targets = [2.2, 8.5, 17.4, 25.3]
                picks = [min(frs, key=lambda f: abs(f["ts"] - t)) for t in targets]
                strip = np.vstack([render_pair(p) for p in picks])
                cv2.imwrite(str(OUT_WALK_STRIP), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print(f"    -> Walk 4-keyframe 3-panel blueprint strip saved: {OUT_WALK_STRIP}")
                # Also write continuous MP4 proof (Camera + Ego-Up BEV + World-Fixed Blueprint)
                writer = cv2.VideoWriter(str(OUT_WALK_MP4), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (960 + 440 + 360, 540))
                for f in frs:
                    writer.write(render_pair(f))
                writer.release()
                print(f"    -> Walk continuous 3-panel MP4 saved: {OUT_WALK_MP4}")
            elif seq["name"] == "city_cruise_raw_drive":
                step = max(1, len(frs) // 4)
                picks = [frs[min(len(frs) - 1, i * step)] for i in range(4)]
                strip = np.vstack([render_pair(p) for p in picks])
                cv2.imwrite(str(OUT_DRIVE_STRIP), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print(f"    -> Drive 4-keyframe strip saved: {OUT_DRIVE_STRIP}")

        return 0 if all_unit_ok else 2


if __name__ == "__main__":
    sys.exit(main())
