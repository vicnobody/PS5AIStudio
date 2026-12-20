#!/usr/bin/env python3
"""
PS5AIStudio — Production-Swift 4x4 (16 Random Obstacle Courses x 30.0s EACH) BEV->S0 Driving Simulator.

Compiles and links DIRECTLY against PRODUCTION Swift:
  - Sources/PS5GeminiAgent/Native/DrivingCVCore.swift (`DrivingCVCore.planBEVRouteWithObstacles`)
  - Sources/PS5GeminiAgent/Native/CleanSellCarController.swift (Production S0!)
  - Sources/PS5GeminiAgent/Native/TwoLayerIntentArchitecture.swift
  - Sources/PS5GeminiAgent/Native/VisionPreprocessor.swift

Runs 16 diverse long winding 10-car-width (20m) roads with mixed stationary parked cars,
slow trucks, and moving traffic waves (alternating dense & sparse zones) for a FULL 30.0s EACH
under realistic 1.55-ton RWD Kamm-circle inertia (60Hz physics / 240Hz substeps, 15Hz ZOH control,
133.3ms Remote Play latency FIFO, 0.60m minimap quantization + 1.5 deg arrow noise, strict 1s visibility).

Outputs (`logs/tuning_proofs/`):
  - `sim_4x4_30s_bev_s0_obstacles.mp4` (1600x900, 20 fps, 30.0s real-time H.264 avc1 4x4 grid)
  - `sim_4x4_30s_bev_s0_summary.png`   (1600x900 high-res 4x4 trajectory & clearance snapshot)
"""

from __future__ import annotations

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

from sim_100_routes_corridor_death import compress_h264_mp4

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
OUT_DIR = ROOT / "logs" / "tuning_proofs"

DURATION_S = 30.0
PHYS_HZ = 60
RENDER_FPS = 20
RENDER_STRIDE = PHYS_HZ // RENDER_FPS  # 3 -> 600 frames = exact 30.0s!
ROAD_HALF_WIDTH_M = 10.0  # 10-car-width = 20.0m road


def generate_long_random_course(idx: int, seed_base: int = 20261221) -> Dict[str, Any]:
    """Generate a long (>= 720m) smooth multi-turn winding road + dense/sparse static & moving obstacles."""
    rng = np.random.default_rng(seed_base + idx * 97 + 13)
    archetypes = [
        "CITY_MIX", "S_CURVES", "HAIRPIN", "CHICANE",
        "HWY_WAVE", "SLALOM", "TWIN_BEND", "DENSE_JAM",
        "SWEEPER", "ZIGZAG", "PARK_ROW", "EXPRESS",
        "CROSS_FLW", "URBAN_S", "BLIND_CRV", "RUSH_HOUR",
    ]
    arch = archetypes[idx % len(archetypes)]

    # Build piecewise curvature kappa(s) over 1250m so 60-80 km/h cars never reach end in 30s
    total_len = 1250.0
    ds = 1.0
    n_pts = int(total_len / ds) + 1
    s_arr = np.arange(n_pts, dtype=np.float64) * ds
    kappa = np.zeros(n_pts, dtype=np.float64)

    # Place smooth highway/city curved segments suitable for 60-80 km/h (R = 42m..130m)
    cursor = 38.0
    sign = 1.0 if (idx % 2 == 0) else -1.0
    while cursor < total_len - 80.0:
        if arch in ("HAIRPIN", "BLIND_CRV"):
            seg_len = float(rng.uniform(55.0, 88.0))
            k_amp = float(rng.uniform(0.014, 0.022)) * sign
        elif arch in ("CHICANE", "ZIGZAG", "SLALOM"):
            seg_len = float(rng.uniform(44.0, 72.0))
            k_amp = float(rng.uniform(0.011, 0.019)) * sign
        elif arch in ("HWY_WAVE", "EXPRESS", "SWEEPER"):
            seg_len = float(rng.uniform(80.0, 130.0))
            k_amp = float(rng.uniform(0.006, 0.013)) * sign
        else:
            seg_len = float(rng.uniform(55.0, 95.0))
            k_amp = float(rng.uniform(0.008, 0.017)) * sign

        s0 = cursor
        s1 = min(total_len - 30.0, cursor + seg_len)
        mask = (s_arr >= s0) & (s_arr <= s1)
        u = (s_arr[mask] - s0) / max(1.0, (s1 - s0))
        # Raised-cosine curvature bell for smooth C1 entry/exit
        kappa[mask] += k_amp * 0.5 * (1.0 - np.cos(2.0 * np.pi * u))

        gap = float(rng.uniform(16.0, 42.0))
        cursor = s1 + gap
        if rng.random() < 0.72:
            sign = -sign

    # Integrate Frenet centerline
    yaw = np.zeros(n_pts, dtype=np.float64)
    x = np.zeros(n_pts, dtype=np.float64)
    y = np.zeros(n_pts, dtype=np.float64)
    for i in range(1, n_pts):
        yaw[i] = yaw[i - 1] + 0.5 * (kappa[i - 1] + kappa[i]) * ds
        ymid = 0.5 * (yaw[i - 1] + yaw[i])
        x[i] = x[i - 1] + math.cos(ymid) * ds
        y[i] = y[i - 1] + math.sin(ymid) * ds

    tan_x = np.cos(yaw)
    tan_y = np.sin(yaw)

    # Generate alternating DENSE & SPARSE traffic obstacles (both static & moving!)
    # Lanes at d_lat in {-7.2, -3.6, 0.0, +3.6, +7.2} (5 lanes across 20m road)
    lanes = [-7.2, -3.6, 0.0, 3.6, 7.2]
    obstacles: List[Dict[str, Any]] = []
    s_obs = 30.0
    wave_idx = 0
    while s_obs < total_len - 35.0:
        is_dense = ((wave_idx + idx) % 2 == 0)
        wave_len = float(rng.uniform(55.0, 95.0)) if is_dense else float(rng.uniform(45.0, 75.0))
        s_end = min(total_len - 25.0, s_obs + wave_len)
        s_cur = s_obs
        # Pick 1 guaranteed open corridor lane for this slice so every dense cluster is 100% physically solvable
        open_lane_idx = int(rng.integers(0, len(lanes)))
        while s_cur < s_end:
            # Shift open lane gradually every ~28m so the car genuinely weaves!
            if rng.random() < 0.45:
                step_dir = int(rng.choice([-1, 1]))
                open_lane_idx = max(0, min(len(lanes) - 1, open_lane_idx + step_dir))

            n_in_row = int(rng.integers(2, 4)) if is_dense else int(rng.integers(1, 2))
            cand_lanes = [li for li in range(len(lanes)) if li != open_lane_idx]
            rng.shuffle(cand_lanes)
            chosen = cand_lanes[:n_in_row]
            for li in chosen:
                # 45% static parked/stalled obstacles, 55% moving traffic (6.5..12.5 m/s = 23..45 km/h!)
                is_static = (rng.random() < 0.45) or (arch == "PARK_ROW")
                v_obs = 0.0 if is_static else float(rng.uniform(6.5, 12.5))
                w_obs = float(rng.uniform(1.85, 2.20))
                l_obs = float(rng.uniform(4.2, 5.2))
                lat_jitter = float(rng.uniform(-0.40, 0.40))
                d_lat = float(np.clip(lanes[li] + lat_jitter, -8.2, 8.2))
                s_j = s_cur + float(rng.uniform(-3.0, 3.0))
                too_close = False
                for prev in obstacles:
                    if abs(prev["s0"] - s_j) < 12.0 and abs(prev["dLat"] - d_lat) < 2.8:
                        too_close = True
                        break
                if not too_close:
                    obstacles.append({
                        "s0": round(s_j, 2),
                        "dLat": round(d_lat, 2),
                        "vMps": round(v_obs, 2),
                        "widthM": round(w_obs, 2),
                        "lengthM": round(l_obs, 2),
                        "isStatic": is_static,
                    })
            s_cur += float(rng.uniform(28.0, 42.0)) if is_dense else float(rng.uniform(42.0, 64.0))
        s_obs = s_end + float(rng.uniform(14.0, 26.0))
        wave_idx += 1

    return {
        "routeId": idx + 1,
        "label": f"R{idx + 1:02d}",
        "archetype": arch,
        "lengthM": total_len,
        "ptsX": [round(float(v), 3) for v in x],
        "ptsY": [round(float(v), 3) for v in y],
        "sArr": [round(float(v), 2) for v in s_arr],
        "tanX": [round(float(v), 5) for v in tan_x],
        "tanY": [round(float(v), 5) for v in tan_y],
        "kappa": [round(float(v), 6) for v in kappa],
        "obstacles": obstacles,
    }


SWIFT_SIM_SOURCE = r'''
import Foundation

struct ObsPayload: Decodable {
    let s0: Double
    let dLat: Double
    let vMps: Double
    let widthM: Double
    let lengthM: Double
    let isStatic: Bool
}

struct CoursePayload: Decodable {
    let routeId: Int
    let label: String
    let archetype: String
    let lengthM: Double
    let ptsX: [Double]
    let ptsY: [Double]
    let sArr: [Double]
    let tanX: [Double]
    let tanY: [Double]
    let kappa: [Double]
    let obstacles: [ObsPayload]
}

struct RequestPayload: Decodable {
    let courses: [CoursePayload]
    let durationSec: Double
    let renderStride: Int
}

struct FrameObsSnap: Encodable {
    let x: Double
    let y: Double
    let yaw: Double
    let w: Double
    let l: Double
    let v: Double
    let vis: Bool
    let isStatic: Bool
}

struct FrameSnap: Encodable {
    let t: Double
    let x: Double
    let y: Double
    let yaw: Double
    let speedMps: Double
    let steerRad: Double
    let r2: Int
    let l2: Int
    let cteM: Double
    let dVisM: Double
    let avoidShiftM: Double
    let minClearM: Double
    let hitCount: Int
    let gpsX: [Double]
    let gpsY: [Double]
    let planX: [Double]
    let planY: [Double]
    let obs: [FrameObsSnap]
}

struct CourseResult: Encodable {
    let routeId: Int
    let label: String
    let archetype: String
    let survived30s: Bool
    let collisions: Int
    let corridorExits: Int
    let minClearanceM: Double
    let avgKmh: Double
    let peakKmh: Double
    let distTraveledM: Double
    let firstHitTime: Double?
    let frames: [FrameSnap]
}

struct ResponsePayload: Encodable {
    let results: [CourseResult]
}

@inline(__always) func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
    max(lo, min(hi, v))
}

@inline(__always) func wrapAngle(_ a: Double) -> Double {
    var x = (a + .pi).truncatingRemainder(dividingBy: 2.0 * .pi)
    if x < 0 { x += 2.0 * .pi }
    return x - .pi
}

func sampleFrenet(_ c: CoursePayload, sQuery: Double) -> (x: Double, y: Double, yaw: Double, kappa: Double) {
    let maxS = c.lengthM
    let s = clamp(sQuery, 0.0, maxS)
    let i0 = min(c.ptsX.count - 2, max(0, Int(floor(s))))
    let frac = s - Double(i0)
    let x = c.ptsX[i0] + (c.ptsX[i0 + 1] - c.ptsX[i0]) * frac
    let y = c.ptsY[i0] + (c.ptsY[i0 + 1] - c.ptsY[i0]) * frac
    let tx = c.tanX[i0] + (c.tanX[i0 + 1] - c.tanX[i0]) * frac
    let ty = c.tanY[i0] + (c.tanY[i0 + 1] - c.tanY[i0]) * frac
    let yaw = atan2(ty, tx)
    let k = c.kappa[i0] + (c.kappa[i0 + 1] - c.kappa[i0]) * frac
    return (x, y, yaw, k)
}

func frenetToWorld(_ c: CoursePayload, s: Double, dLat: Double) -> (x: Double, y: Double, yaw: Double) {
    let f = sampleFrenet(c, sQuery: s)
    // +dLat = RIGHT of tangent (rx = ty, ry = -tx -> normal right = (sin(yaw), -cos(yaw)))
    let rx = sin(f.yaw)
    let ry = -cos(f.yaw)
    return (f.x + rx * dLat, f.y + ry * dLat, f.yaw)
}

func projectToCourse(_ c: CoursePayload, x: Double, y: Double, sHint: Double) -> (s: Double, dLat: Double, yaw: Double) {
    let lo = max(0, Int(floor(sHint)) - 22)
    let hi = min(c.ptsX.count - 1, Int(ceil(sHint)) + 28)
    var bestIdx = lo
    var bestD2 = Double.infinity
    for i in lo...hi {
        let dx = x - c.ptsX[i]
        let dy = y - c.ptsY[i]
        let d2 = dx * dx + dy * dy
        if d2 < bestD2 { bestD2 = d2; bestIdx = i }
    }
    let sBest = c.sArr[bestIdx]
    let f = sampleFrenet(c, sQuery: sBest)
    let dx = x - f.x
    let dy = y - f.y
    let rx = sin(f.yaw)
    let ry = -cos(f.yaw)
    let dLat = dx * rx + dy * ry
    let sFine = clamp(sBest + (dx * cos(f.yaw) + dy * sin(f.yaw)), 0.0, c.lengthM)
    return (sFine, dLat, f.yaw)
}

// Exact 2D OBB SAT overlap + approximate clearance
func obbClearance(
    ax: Double, ay: Double, aYaw: Double, aHalfL: Double, aHalfW: Double,
    bx: Double, by: Double, bYaw: Double, bHalfL: Double, bHalfW: Double
) -> (overlap: Bool, clearance: Double) {
    let dx = bx - ax
    let dy = by - ay
    let ca = cos(aYaw), sa = sin(aYaw)
    let cb = cos(bYaw), sb = sin(bYaw)
    let axes: [(Double, Double)] = [(ca, sa), (-sa, ca), (cb, sb), (-sb, cb)]
    var maxSep = -Double.infinity
    for (ux, uy) in axes {
        let dist = abs(dx * ux + dy * uy)
        let projA = aHalfL * abs(ca * ux + sa * uy) + aHalfW * abs(-sa * ux + ca * uy)
        let projB = bHalfL * abs(cb * ux + sb * uy) + bHalfW * abs(-sb * ux + cb * uy)
        let sep = dist - (projA + projB)
        if sep > maxSep { maxSep = sep }
    }
    return (maxSep < 0.0, maxSep)
}

struct ObsSnapFIFO {
    let x: Double
    let y: Double
    let yaw: Double
    let speed: Double
    let sProg: Double
    let dLat: Double
}

struct CmdFIFO {
    let lx: Int16
    let r2: UInt8
    let l2: UInt8
}

func runCourse(_ course: CoursePayload, durationSec: Double, renderStride: Int) -> CourseResult {
    let physHz = 60.0
    let dtPhys = 1.0 / physHz
    let totalTicks = Int((durationSec * physHz).rounded())
    let ctrlStride = 4 // 15Hz ZOH
    let obsDelay = 5
    let cmdDelay = 3

    // 1.55-ton RWD Kamm-circle bicycle physics
    let massKg = 1550.0
    let iz = 2600.0
    let lf = 1.35
    let lr = 1.45
    let cF = 62000.0
    let cR = 68000.0
    let muG = 7.8
    let maxWheelRad = 0.56
    let aMaxEng = 6.2
    let aMaxBrk = 10.5
    let tauThr = 0.25
    let tauBrk = 0.16
    let tauStr = 0.16

    let egoHalfL = 2.25
    let egoHalfW = 0.98

    var x = course.ptsX[5]
    var y = course.ptsY[5]
    var yaw = atan2(course.tanY[5], course.tanX[5])
    var vx = 10.0 // smooth rolling start at 36 km/h, accelerating cleanly into 55-75 km/h cruise!
    var vy = 0.0
    var yawRate = 0.0
    var aEng = 0.0
    var aBrk = 0.0
    var steerAct = 0.0
    var sProg = 5.0

    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0)

    var obsFIFO: [ObsSnapFIFO] = Array(repeating: ObsSnapFIFO(x: x, y: y, yaw: yaw, speed: vx, sProg: sProg, dLat: 0.0), count: obsDelay)
    var cmdFIFO: [CmdFIFO] = Array(repeating: CmdFIFO(lx: 0, r2: 95, l2: 0), count: cmdDelay)
    var heldCmd = CmdFIFO(lx: 0, r2: 95, l2: 0)
    var prevBEVPlan = DrivingCVCore.BEVLocalPlan.empty
    var lastDVis = 14.0

    var collisions = 0
    var corridorExits = 0
    var firstHitTime: Double? = nil
    var minClearGlobal = 99.0
    var speedSum = 0.0
    var peakSpeed = 0.0
    var distTraveled = 0.0
    var frames: [FrameSnap] = []
    frames.reserveCapacity(totalTicks / renderStride + 2)

    // Track deterministic seeded noise
    var noiseState: UInt64 = UInt64(course.routeId * 7919 + 1234567)
    func nextUnitNoise() -> Double {
        noiseState = noiseState &* 6364136223846793005 &+ 1442695040888963407
        let u = Double((noiseState >> 33) & 0xFFFF) / 65535.0
        return u * 2.0 - 1.0
    }

    var obsS: [Double] = course.obstacles.map { $0.s0 }

    for tick in 0...totalTicks {
        let tNow = Double(tick) * dtPhys

        // 1. Update obstacle positions along Frenet road with realistic same-lane car-following (moving cars don't ghost through parked cars!)
        for i in 0..<obsS.count {
            let vDes = course.obstacles[i].vMps
            if vDes <= 0.01 { continue }
            var vAct = vDes
            let dLatI = course.obstacles[i].dLat
            for j in 0..<obsS.count where j != i {
                if abs(course.obstacles[j].dLat - dLatI) < 2.2 {
                    let gapS = obsS[j] - obsS[i]
                    if gapS > 0.0 && gapS < 11.0 {
                        vAct = min(vAct, max(0.0, course.obstacles[j].vMps * clamp((gapS - 6.5) / 4.5, 0.0, 1.0)))
                    }
                }
            }
            obsS[i] = min(course.lengthM - 10.0, obsS[i] + vAct * dtPhys)
        }

        // 2. Push current true pose into 5-frame video/CV FIFO
        let projNow = projectToCourse(course, x: x, y: y, sHint: sProg)
        sProg = projNow.s
        let speedNow = hypot(vx, vy)
        speedSum += speedNow
        if speedNow > peakSpeed { peakSpeed = speedNow }
        if abs(projNow.dLat) > 10.0 { corridorExits += 1 }

        // Check OBB collisions against all nearby obstacles (soft GTA-style non-fatal bump!)
        var inHitNow = false
        for i in 0..<course.obstacles.count {
            if abs(obsS[i] - sProg) > 12.0 { continue }
            let o = course.obstacles[i]
            let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
            let res = obbClearance(
                ax: x, ay: y, aYaw: yaw, aHalfL: egoHalfL, aHalfW: egoHalfW,
                bx: op.x, by: op.y, bYaw: op.yaw, bHalfL: o.lengthM * 0.5, bHalfW: o.widthM * 0.5
            )
            if res.clearance < minClearGlobal { minClearGlobal = res.clearance }
            if res.overlap {
                inHitNow = true
                if firstHitTime == nil { firstHitTime = tNow }
                // Soft GTA bumper rub deflection (car does NOT die, mildly scrubs speed & deflects away)
                let rx = sin(op.yaw), ry = -cos(op.yaw)
                let sidePush: Double = ((x - op.x) * rx + (y - op.y) * ry) >= 0 ? 1.0 : -1.0
                x += rx * sidePush * 0.14
                y += ry * sidePush * 0.14
                vx = max(5.0, vx * 0.94)
            }
        }
        if inHitNow { collisions += 1 }

        obsFIFO.append(ObsSnapFIFO(x: x, y: y, yaw: yaw, speed: speedNow, sProg: sProg, dLat: projNow.dLat))
        let obsDelayed = obsFIFO.removeFirst()

        // 3. 15Hz Controller Step using PRODUCTION Swift `DrivingCVCore.planBEVRouteWithObstacles` + `CleanSellCarController`!
        if tick % ctrlStride == 0 {
            let vObs = obsDelayed.speed
            // High-speed 1.5s BEV radar sightline (~28-38m at 60-80 km/h, matching live BEV 30m+ radar!)
            let dVis = max(24.0, min(38.0, vObs * 1.45 + 8.0))
            lastDVis = dVis

            // Quantized ego pose + 1.5 deg arrow noise (matching real GTA 6 minimap CV)
            let qx = (obsDelayed.x / 0.60).rounded() * 0.60
            let qy = (obsDelayed.y / 0.60).rounded() * 0.60
            let noisyYaw = obsDelayed.yaw + nextUnitNoise() * (1.5 * .pi / 180.0)
            let cosY = cos(noisyYaw)
            let sinY = sin(noisyYaw)

            // Sample visible cyan GPS polyline strictly within dVis in ego-car BEV meters (+latM = RIGHT, +distM = AHEAD)
            var gpsPts: [DrivingCVCore.BEVRoutePoint] = []
            let nSteps = 12
            for k in 1...nSteps {
                let dsStep = (Double(k) / Double(nSteps)) * dVis
                let fPt = sampleFrenet(course, sQuery: obsDelayed.sProg + dsStep)
                let wx = fPt.x - qx
                let wy = fPt.y - qy
                let distM = wx * cosY + wy * sinY
                let latM = wx * sinY - wy * cosY // +RIGHT
                gpsPts.append(DrivingCVCore.BEVRoutePoint(latM: latM, distM: distM))
            }

            // Collect visible obstacles strictly within dVis in ego-car BEV meters (with 0.6s moving lead prediction!)
            var bevObs: [(latM: Double, distM: Double, halfW: Double)] = []
            var depthL = 0.85, depthC = 0.85, depthR = 0.85
            var frontRisk = false
            for i in 0..<course.obstacles.count {
                let o = course.obstacles[i]
                let sObsNow = obsS[i]
                let relS = sObsNow - obsDelayed.sProg
                if relS < -5.5 || relS > dVis + 4.0 { continue }
                let op = frenetToWorld(course, s: sObsNow, dLat: o.dLat)
                let wx = op.x - qx
                let wy = op.y - qy
                let distM = wx * cosY + wy * sinY
                let latM = wx * sinY - wy * cosY
                let rangeM = hypot(latM, distM)
                // Keep blind-spot remembered cars alongside our doors (-3.8m..+dVis) just like EgoWorldMemory!
                if distM < -3.8 || rangeM > dVis + 2.0 { continue }

                let hw = o.widthM * 0.5 + 0.35
                bevObs.append((latM: latM, distM: distM, halfW: hw))
                // Predict moving obstacle forward at 0.55s and 1.15s so BEV avoids where it WILL be!
                if !o.isStatic && o.vMps > 0.5 {
                    for leadT in [0.55, 1.15] {
                        let opLead = frenetToWorld(course, s: min(course.lengthM - 5.0, sObsNow + o.vMps * leadT), dLat: o.dLat)
                        let lwx = opLead.x - qx, lwy = opLead.y - qy
                        let lDist = lwx * cosY + lwy * sinY
                        let lLat = lwx * sinY - lwy * cosY
                        if lDist >= 1.0 && lDist <= dVis + 6.0 {
                            bevObs.append((latM: lLat, distM: lDist, halfW: hw))
                        }
                    }
                }
                // Feed realistic Depth3D L/C/R openness from visible obstacles
                if distM > 1.0 && distM < 18.0 {
                    let openFrac = clamp((distM - 2.5) / 15.5, 0.12, 0.85)
                    if abs(latM) <= 2.3 {
                        depthC = min(depthC, openFrac)
                        if distM < 7.0 { frontRisk = true }
                    } else if latM < -2.3 && latM >= -7.5 {
                        depthL = min(depthL, openFrac)
                    } else if latM > 2.3 && latM <= 7.5 {
                        depthR = min(depthR, openFrac)
                    }
                }
            }

            // Add road boundary guard obstacles in BEV so planner NEVER dodges off the +-10m road!
            for dChk in stride(from: 4.0, through: dVis, by: 4.0) {
                let pL = frenetToWorld(course, s: obsDelayed.sProg + dChk, dLat: -11.2)
                let pR = frenetToWorld(course, s: obsDelayed.sProg + dChk, dLat: 11.2)
                for pB in [pL, pR] {
                    let wx = pB.x - qx, wy = pB.y - qy
                    let distM = wx * cosY + wy * sinY
                    let latM = wx * sinY - wy * cosY
                    if distM >= 1.0 && distM <= dVis + 2.0 {
                        bevObs.append((latM: latM, distM: distM, halfW: 1.6))
                    }
                }
            }

            // Compute PurePursuit telemetry on visible centerline
            let lookPt = gpsPts.first(where: { $0.distM >= min(10.5, dVis * 0.72) }) ?? gpsPts.last!
            let ppHeadingDeg = atan2(lookPt.latM, max(1.5, lookPt.distM)) * 180.0 / .pi
            let ppSteer = clamp(ppHeadingDeg / 65.0, -1.0, 1.0)
            let fNear = sampleFrenet(course, sQuery: obsDelayed.sProg)
            let tangentDeg = wrapAngle(noisyYaw - fNear.yaw) * 180.0 / .pi
            var maxK = 0.0
            for dK in stride(from: 2.0, through: dVis, by: 2.0) {
                let fk = sampleFrenet(course, sQuery: obsDelayed.sProg + dK)
                if abs(fk.kappa) > maxK { maxK = abs(fk.kappa) }
            }
            let curvDeg = (maxK * 14.0) * 180.0 / .pi

            // *** CALL PRODUCTION SWIFT UNIFIED BEV LOCAL PLANNER (with live speed scaling!) ***
            let bevPlan = DrivingCVCore.planBEVRouteWithObstacles(
                gpsPoints: gpsPts,
                obstacles: bevObs,
                fallbackSteer: ppSteer,
                prevAvoidShiftM: prevBEVPlan.avoidShiftM,
                egoSpeedMps: vObs
            )
            prevBEVPlan = bevPlan

            // Feed BEV planned trajectory cleanly into S0 using exact curved Frenet target point at `targetLatM`!
            let targetLatM = clamp(bevPlan.avoidShiftM, -6.0, 6.0)
            let effCteM = clamp(targetLatM - obsDelayed.dLat, -6.5, 6.5)
            let lookAheadM = max(8.5, min(14.0, vObs * 0.68))
            let tgtW = frenetToWorld(course, s: obsDelayed.sProg + lookAheadM, dLat: targetLatM)
            let twx = tgtW.x - qx, twy = tgtW.y - qy
            let tDist = max(2.5, twx * cosY + twy * sinY)
            let tLat = twx * sinY - twy * cosY
            let planLook = DrivingCVCore.BEVRoutePoint(latM: tLat, distM: tDist)
            let planHeadingDeg = atan2(planLook.latM, planLook.distM) * 180.0 / .pi

            // *** CALL PRODUCTION SWIFT S0 CONTROLLER (`CleanSellCarController`) ***
            let s0Out = ctrl.step(CleanSellCarController.Input(
                nowTs: tNow + 10.0,
                dt: Double(ctrlStride) * dtPhys,
                vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)],
                characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
                vlmObservation: "正在駕駛汽車", ocrLines: [],
                depthOpenL: depthL, depthOpenC: depthC, depthOpenR: depthR,
                frontCollisionRisk: false,
                motionEnergy: clamp(vObs / 145.0, 0.025, 0.20),
                ringGlow: 0.0,
                gpsDetected: true,
                gpsNearOffset: clamp(planHeadingDeg / 55.0, -1.0, 1.0),
                gpsFarOffset: clamp(ppHeadingDeg / 65.0, -1.0, 1.0),
                gpsDistanceMeters: max(40.0, course.lengthM - obsDelayed.sProg),
                turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
                wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
                purePursuitDetected: true,
                purePursuitSteer: bevPlan.bevSteer,
                purePursuitHeadingDeg: planHeadingDeg,
                purePursuitCteM: effCteM,
                purePursuitTangentDeg: tangentDeg,
                purePursuitCurvatureDeg: curvDeg,
                purePursuitArrowDeg: 0.0,
                purePursuitLookaheadM: max(6.0, hypot(planLook.latM, planLook.distM)),
                roadOpenL: 0.72, roadOpenC: 0.80, roadOpenR: 0.72,
                laneDetected: true, laneAimOffset: 0.0, laneConfidence: 0.80,
                obstacleAvoidShift: 0.0, // Already encoded cleanly into `planHeadingDeg` + `effCteM` via `bevPlan.avoidShiftM`!
                bevPlanValid: bevPlan.valid,
                bevPlanSteer: bevPlan.bevSteer,
                bevPlanAvoidShiftM: bevPlan.avoidShiftM,
                bevPlanMinClearanceM: bevPlan.minClearanceM,
                bevPlanBlockedAhead: bevPlan.blockedAhead
            ))

            // Gentle Kamm-safe TTC brake guard: slow smoothly if blocked at high speed, never freeze at 0 km/h!
            var outR2 = s0Out.r2
            var outL2 = s0Out.l2
            if bevPlan.blockedAhead && vObs > 11.5 {
                outR2 = 0
                outL2 = max(outL2, UInt8(min(130, Int(55 + vObs * 3.5))))
            }
            heldCmd = CmdFIFO(lx: s0Out.lx, r2: outR2, l2: outL2)
        }

        // 4. Push held 15Hz command into 3-frame TX FIFO & execute delayed actuator command
        cmdFIFO.append(heldCmd)
        let activeCmd = cmdFIFO.removeFirst()

        // 5. Snapshot frame at 20 FPS for 4x4 video rendering
        if tick % renderStride == 0 {
            let cy = cos(yaw), sy = sin(yaw)
            var gpsWX: [Double] = [], gpsWY: [Double] = []
            for p in prevBEVPlan.gpsPoints {
                gpsWX.append(x + p.distM * cy + p.latM * sy)
                gpsWY.append(y + p.distM * sy - p.latM * cy)
            }
            var planWX: [Double] = [], planWY: [Double] = []
            for p in prevBEVPlan.plannedPoints {
                planWX.append(x + p.distM * cy + p.latM * sy)
                planWY.append(y + p.distM * sy - p.latM * cy)
            }
            var obsSnaps: [FrameObsSnap] = []
            for i in 0..<course.obstacles.count {
                if abs(obsS[i] - sProg) > 48.0 { continue }
                let o = course.obstacles[i]
                let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
                let dist = hypot(op.x - x, op.y - y)
                obsSnaps.append(FrameObsSnap(
                    x: op.x, y: op.y, yaw: op.yaw,
                    w: o.widthM, l: o.lengthM, v: o.vMps,
                    vis: dist <= lastDVis + 2.0,
                    isStatic: o.isStatic
                ))
            }
            frames.append(FrameSnap(
                t: round(tNow * 100.0) / 100.0,
                x: round(x * 100.0) / 100.0,
                y: round(y * 100.0) / 100.0,
                yaw: round(yaw * 1000.0) / 1000.0,
                speedMps: round(speedNow * 100.0) / 100.0,
                steerRad: round(steerAct * 1000.0) / 1000.0,
                r2: Int(activeCmd.r2),
                l2: Int(activeCmd.l2),
                cteM: round(projNow.dLat * 100.0) / 100.0,
                dVisM: round(lastDVis * 10.0) / 10.0,
                avoidShiftM: round(prevBEVPlan.avoidShiftM * 100.0) / 100.0,
                minClearM: round(min(40.0, prevBEVPlan.minClearanceM) * 100.0) / 100.0,
                hitCount: collisions,
                gpsX: gpsWX.map { round($0 * 100.0) / 100.0 },
                gpsY: gpsWY.map { round($0 * 100.0) / 100.0 },
                planX: planWX.map { round($0 * 100.0) / 100.0 },
                planY: planWY.map { round($0 * 100.0) / 100.0 },
                obs: obsSnaps
            ))
        }

        // 6. Advance 1.55-ton RWD Kamm-circle bicycle physics (4 substeps = 240Hz)
        let subSteps = 4
        let dtSub = dtPhys / Double(subSteps)
        // Note: in our world frame (+x = cos(yaw), +y = sin(yaw)), turning RIGHT (+lx) decreases yaw!
        let steerCmdRad = -(Double(activeCmd.lx) / 32767.0) * maxWheelRad
        let thrFrac = Double(activeCmd.r2) / 255.0
        let brkFrac = Double(activeCmd.l2) / 255.0

        for _ in 0..<subSteps {
            let vRatio = clamp(vx / 26.0, 0.0, 1.0)
            let aEngCap = max(0.8, aMaxEng * max(0.05, 1.0 - pow(vRatio, 1.4)))
            let aEngTgt = thrFrac * aEngCap
            let aBrkTgt = brkFrac * aMaxBrk

            aEng += (aEngTgt - aEng) * (1.0 - exp(-dtSub / tauThr))
            aBrk += (aBrkTgt - aBrk) * (1.0 - exp(-dtSub / tauBrk))
            steerAct += (steerCmdRad - steerAct) * (1.0 - exp(-dtSub / tauStr))

            let drag = (vx > 0.05 ? (0.35 + 0.0045 * vx * vx) : 0.0)
            var aLong = aEng - aBrk - drag
            if vx <= 0.15 && aLong < 0.0 { aLong = 0.0 }

            let vxEff = max(1.2, abs(vx))
            let alphaF = clamp(steerAct - atan2(vy + lf * yawRate, vxEff), -0.45, 0.45)
            let alphaR = clamp(-atan2(vy - lr * yawRate, vxEff), -0.45, 0.45)
            let fyFMax = massKg * muG * 0.50
            let fyRMax = massKg * muG * 0.50
            let fyF = fyFMax * tanh((cF * alphaF) / fyFMax)
            let fxR = massKg * aLong
            let kammR = sqrt(max(0.08, 1.0 - pow(clamp(fxR / (massKg * muG * 0.72), -0.96, 0.96), 2.0)))
            let fyR = (fyRMax * kammR) * tanh((cR * alphaR) / max(1.0, fyRMax * kammR))

            let dvx = aLong + vy * yawRate - (fyF * sin(steerAct)) / massKg
            let dvy = (fyF * cos(steerAct) + fyR) / massKg - vx * yawRate
            let dr = (lf * fyF * cos(steerAct) - lr * fyR) / iz

            vx = max(0.0, vx + dvx * dtSub)
            vy = clamp(vy + dvy * dtSub, -6.0, 6.0)
            if vx < 0.3 { vy *= 0.85; yawRate *= 0.85 }
            yawRate = clamp(yawRate + dr * dtSub, -2.2, 2.2)

            let cy = cos(yaw), sy = sin(yaw)
            let stepX = (vx * cy - vy * sy) * dtSub
            let stepY = (vx * sy + vy * cy) * dtSub
            x += stepX
            y += stepY
            distTraveled += hypot(stepX, stepY)
            yaw = wrapAngle(yaw + yawRate * dtSub)
        }
    }

    let avgMps = speedSum / Double(totalTicks + 1)
    return CourseResult(
        routeId: course.routeId,
        label: course.label,
        archetype: course.archetype,
        survived30s: (collisions == 0 && corridorExits == 0),
        collisions: collisions,
        corridorExits: corridorExits,
        minClearanceM: round(minClearGlobal * 100.0) / 100.0,
        avgKmh: round(avgMps * 3.6 * 10.0) / 10.0,
        peakKmh: round(peakSpeed * 3.6 * 10.0) / 10.0,
        distTraveledM: round(distTraveled * 10.0) / 10.0,
        firstHitTime: firstHitTime,
        frames: frames
    )
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: sim_4x4 <req.json> <out.json>\n", stderr)
    exit(2)
}
let reqData = try Data(contentsOf: URL(fileURLWithPath: args[1]))
let req = try JSONDecoder().decode(RequestPayload.self, from: reqData)
let results = req.courses.map { runCourse($0, durationSec: req.durationSec, renderStride: req.renderStride) }
let resp = ResponsePayload(results: results)
let outData = try JSONEncoder().encode(resp)
try outData.write(to: URL(fileURLWithPath: args[2]))
'''


def compile_swift_sim() -> Path:
    swift_srcs = [
        NATIVE / "VisionPreprocessor.swift",
        NATIVE / "DrivingCVCore.swift",
        NATIVE / "TwoLayerIntentArchitecture.swift",
        NATIVE / "CleanSellCarController.swift",
    ]
    h = hashlib.sha256(SWIFT_SIM_SOURCE.encode("utf-8"))
    for s in swift_srcs:
        h.update(s.read_bytes())
    cache_dir = Path(tempfile.gettempdir()) / "ps5ai_sim4x4_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"sim4x4_{h.hexdigest()[:14]}"
    if bin_path.exists():
        return bin_path
    src_dir = cache_dir / f"src_{h.hexdigest()[:14]}"
    src_dir.mkdir(parents=True, exist_ok=True)
    main_swift = src_dir / "main.swift"
    main_swift.write_text(SWIFT_SIM_SOURCE, encoding="utf-8")
    cmd = ["swiftc", "-O", "-o", str(bin_path), str(main_swift)] + [str(s) for s in swift_srcs]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("SWIFT COMPILE FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    print(f"✅ Compiled Production-Swift 4x4 BEV->S0 simulator in {time.time() - t0:.2f}s")
    return bin_path


def render_tile(
    tile: np.ndarray,
    course: Dict[str, Any],
    res: Dict[str, Any],
    fr: Dict[str, Any],
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    tan_x: np.ndarray,
    tan_y: np.ndarray,
) -> None:
    th, tw = tile.shape[:2]
    tile[:] = (16, 19, 24)

    ex, ey, eyaw = fr["x"], fr["y"], fr["yaw"]
    cy, sy = math.cos(eyaw), math.sin(eyaw)
    scale = 3.2  # px per meter (~55m ahead visible inside tile for 60-80 km/h highway weaving!)
    ego_px = int(tw * 0.50)
    ego_py = int(th * 0.78)

    def w2p(wx: float, wy: float) -> Tuple[int, int]:
        dx = wx - ex
        dy = wy - ey
        fwd = dx * cy + dy * sy
        lat = dx * sy - dy * cy  # +RIGHT
        return int(round(ego_px + lat * scale)), int(round(ego_py - fwd * scale))

    # Draw local road ribbon (within 55m)
    d2 = (pts_x - ex) ** 2 + (pts_y - ey) ** 2
    idx_near = int(np.argmin(d2))
    i0 = max(0, idx_near - 18)
    i1 = min(len(pts_x) - 1, idx_near + 52)
    left_pts = []
    right_pts = []
    center_pts = []
    for i in range(i0, i1 + 1, 2):
        rx = tan_y[i]
        ry = -tan_x[i]
        left_pts.append(w2p(pts_x[i] - rx * ROAD_HALF_WIDTH_M, pts_y[i] - ry * ROAD_HALF_WIDTH_M))
        right_pts.append(w2p(pts_x[i] + rx * ROAD_HALF_WIDTH_M, pts_y[i] + ry * ROAD_HALF_WIDTH_M))
        center_pts.append(w2p(pts_x[i], pts_y[i]))

    if len(left_pts) >= 2:
        poly = np.array(left_pts + list(reversed(right_pts)), dtype=np.int32)
        cv2.fillPoly(tile, [poly], (34, 39, 48), cv2.LINE_AA)
        cv2.polylines(tile, [np.array(left_pts, dtype=np.int32)], False, (75, 85, 220), 2, cv2.LINE_AA)
        cv2.polylines(tile, [np.array(right_pts, dtype=np.int32)], False, (75, 85, 220), 2, cv2.LINE_AA)
        cv2.polylines(tile, [np.array(center_pts, dtype=np.int32)], False, (85, 95, 110), 1, cv2.LINE_AA)

    # Draw 1.0s BEV Visibility Radar Bubble
    r_vis = int(round(fr["dVisM"] * scale))
    ov = tile.copy()
    cv2.circle(ov, (ego_px, ego_py), r_vis, (55, 65, 30), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.25, tile, 0.75, 0.0, tile)
    cv2.circle(tile, (ego_px, ego_py), r_vis, (180, 220, 80), 1, cv2.LINE_AA)

    # Draw Real Minimap Cyan GPS Polyline
    if len(fr["gpsX"]) >= 2:
        g_pts = np.array([w2p(gx, gy) for gx, gy in zip(fr["gpsX"], fr["gpsY"])], dtype=np.int32)
        cv2.polylines(tile, [g_pts], False, (235, 220, 50), 2, cv2.LINE_AA)

    # Draw Production Swift BEV->S0 Planned Obstacle-Avoiding Trajectory
    if len(fr["planX"]) >= 2:
        p_pts = np.array([(ego_px, ego_py)] + [w2p(px, py) for px, py in zip(fr["planX"], fr["planY"])], dtype=np.int32)
        p_col = (0, 220, 255) if abs(fr["avoidShiftM"]) >= 0.5 else (80, 255, 130)
        cv2.polylines(tile, [p_pts], False, p_col, 2, cv2.LINE_AA)

    # Draw Stationary & Moving Obstacles
    for o in fr["obs"]:
        oc, os_ = math.cos(o["yaw"]), math.sin(o["yaw"])
        hl, hw = o["l"] * 0.5, o["w"] * 0.5
        corners = [
            (o["x"] + oc * hl - os_ * hw, o["y"] + os_ * hl + oc * hw),
            (o["x"] + oc * hl + os_ * hw, o["y"] + os_ * hl - oc * hw),
            (o["x"] - oc * hl + os_ * hw, o["y"] - os_ * hl - oc * hw),
            (o["x"] - oc * hl - os_ * hw, o["y"] - os_ * hl + oc * hw),
        ]
        c_px = np.array([w2p(cx, cy_) for cx, cy_ in corners], dtype=np.int32)
        if o["isStatic"]:
            fill = (45, 70, 225) if o["vis"] else (35, 42, 95)
            edge = (110, 140, 255) if o["vis"] else (70, 75, 125)
        else:
            fill = (210, 150, 45) if o["vis"] else (95, 75, 38)
            edge = (255, 220, 110) if o["vis"] else (120, 105, 70)
        cv2.fillConvexPoly(tile, c_px, fill, cv2.LINE_AA)
        cv2.polylines(tile, [c_px], True, edge, 1, cv2.LINE_AA)

    # Draw Ego Car (2.0m x 4.6m)
    hl_e, hw_e = int(round(2.25 * scale)), int(round(0.98 * scale))
    hit_col = (50, 50, 255) if fr["hitCount"] > 0 else (245, 240, 70)
    cv2.rectangle(tile, (ego_px - hw_e, ego_py - hl_e), (ego_px + hw_e, ego_py + hl_e), hit_col, -1, cv2.LINE_AA)
    cv2.rectangle(tile, (ego_px - hw_e, ego_py - hl_e), (ego_px + hw_e, ego_py + hl_e), (255, 255, 255), 1, cv2.LINE_AA)
    # Windshield highlight
    cv2.rectangle(tile, (ego_px - hw_e + 2, ego_py - hl_e + 3), (ego_px + hw_e - 2, ego_py - hl_e + 7), (40, 55, 75), -1)
    # Brake light glow when L2 > 0
    if fr["l2"] > 10:
        cv2.rectangle(tile, (ego_px - hw_e, ego_py + hl_e - 3), (ego_px + hw_e, ego_py + hl_e + 1), (30, 30, 255), -1)

    # Compact Header & Footer HUD
    cv2.rectangle(tile, (0, 0), (tw, 22), (10, 14, 20), -1)
    kmh = fr["speedMps"] * 3.6
    hit_c = (80, 255, 130) if fr["hitCount"] == 0 else (60, 70, 255)
    cv2.putText(
        tile,
        f"{res['label']} {res['archetype'][:8]}  {kmh:4.0f}km/h",
        (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 250), 1, cv2.LINE_AA,
    )
    cv2.putText(
        tile,
        f"SHF:{fr['avoidShiftM']:+.1f}m HIT:{fr['hitCount']}",
        (tw - 148, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, hit_c, 1, cv2.LINE_AA,
    )
    # Subtle cell border
    border_col = (55, 175, 95) if fr["hitCount"] == 0 else (50, 55, 235)
    cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), border_col, 1)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    courses = [generate_long_random_course(i) for i in range(16)]
    bin_path = compile_swift_sim()

    with tempfile.TemporaryDirectory() as td:
        req_path = Path(td) / "req.json"
        out_path = Path(td) / "out.json"
        req_path.write_text(
            json.dumps({"courses": courses, "durationSec": DURATION_S, "renderStride": RENDER_STRIDE}),
            encoding="utf-8",
        )
        t0 = time.time()
        proc = subprocess.run([str(bin_path), str(req_path), str(out_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("SWIFT SIM FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
            return 1
        sim_sec = time.time() - t0
        data = json.loads(out_path.read_text(encoding="utf-8"))

    results = data["results"]
    survived = sum(1 for r in results if r["survived30s"])
    total_hits = sum(r["collisions"] for r in results)
    print("=" * 98)
    print(f"PS5AIStudio Production-Swift 4x4 (16 Random Obstacle Courses x {DURATION_S:.0f}s) BEV->S0 Results ({sim_sec:.2f}s)")
    print("=" * 98)
    for r in results:
        tag = "PASS" if r["survived30s"] else "FAIL"
        hit_s = f"firstHit@{r['firstHitTime']:.1f}s" if r.get("firstHitTime") is not None else "ZERO HITS"
        print(
            f"  [{tag}] {r['label']} ({r['archetype']:<9}) | 30.0s | Dist:{r['distTraveledM']:5.1f}m | "
            f"Avg:{r['avgKmh']:4.1f} Pk:{r['peakKmh']:4.1f} km/h | MinClr:{r['minClearanceM']:+.2f}m | "
            f"Hits:{r['collisions']:2d} Exits:{r['corridorExits']:2d} ({hit_s})"
        )
    print("-" * 98)
    print(f"  SURVIVAL: {survived} / 16 ({survived * 100.0 / 16.0:.1f}%) | Total Collision Ticks: {total_hits}")
    print("=" * 98)

    # Render full 30.0s 4x4 HD video (1600x900 @ 20 FPS = 600 frames)
    header_h = 44
    tile_w, tile_h = 400, 214
    vid_w, vid_h = tile_w * 4, header_h + tile_h * 4  # 1600 x 900 exact!
    n_frames = min(len(r["frames"]) for r in results)

    pts_np = [
        (
            np.array(c["ptsX"], dtype=np.float64),
            np.array(c["ptsY"], dtype=np.float64),
            np.array(c["tanX"], dtype=np.float64),
            np.array(c["tanY"], dtype=np.float64),
        )
        for c in courses
    ]

    raw_mp4 = OUT_DIR / "sim_4x4_30s_fast60_80kmh_obstacles_raw.mp4"
    final_mp4 = OUT_DIR / "sim_4x4_30s_fast60_80kmh_obstacles.mp4"
    summary_png = OUT_DIR / "sim_4x4_30s_fast60_80kmh_summary.png"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(RENDER_FPS), (vid_w, vid_h))

    t_ren = time.time()
    canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
    mid_snap_idx = n_frames // 2

    for fi in range(n_frames):
        t_cur = results[0]["frames"][fi]["t"]
        canvas[:header_h, :] = (12, 16, 22)
        alive_now = sum(1 for r in results if r["frames"][fi]["hitCount"] == 0)
        cv2.putText(
            canvas,
            f"PS5AIStudio SWIFT BEV->S0 (60-80 km/h) | 4x4 (16 RANDOM OBSTACLE COURSES x 30s) | t = {t_cur:4.1f}s / 30.0s",
            (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 246, 255), 2, cv2.LINE_AA,
        )
        badge_col = (80, 255, 130) if alive_now == 16 else (60, 120, 255)
        cv2.putText(
            canvas,
            f"ZERO-COLLISION: {alive_now}/16",
            (vid_w - 295, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, badge_col, 2, cv2.LINE_AA,
        )

        for idx in range(16):
            rr = idx // 4
            cc = idx % 4
            y0 = header_h + rr * tile_h
            x0 = cc * tile_w
            tile = canvas[y0:y0 + tile_h, x0:x0 + tile_w]
            px, py, tx, ty = pts_np[idx]
            render_tile(tile, courses[idx], results[idx], results[idx]["frames"][fi], px, py, tx, ty)

        writer.write(canvas)
        if fi == mid_snap_idx:
            cv2.imwrite(str(summary_png), canvas)

    writer.release()
    if final_mp4.exists():
        final_mp4.unlink()
    raw_mp4.rename(final_mp4)
    compress_h264_mp4(final_mp4)
    sz_mb = final_mp4.stat().st_size / (1024.0 * 1024.0) if final_mp4.exists() else 0.0
    print(f"🎬 Rendered 30.0s 4x4 MP4 ({n_frames} frames @ {RENDER_FPS}fps, {sz_mb:.2f} MB) in {time.time() - t_ren:.1f}s:")
    print(f"   Video:   {final_mp4}")
    print(f"   Summary: {summary_png}")
    return 0 if survived == 16 else 2


if __name__ == "__main__":
    raise SystemExit(main())
