#!/usr/bin/env python3
"""
PS5AIStudio — PRODUCTION-SWIFT-LINKED 100-Random-Track S0 Verification Suite.

Compiles and executes the ACTUAL PRODUCTION SWIFT `CleanSellCarController.swift`
(ZERO Python mock controller!) directly across 100 procedural random multi-turn tracks
(seed=20261220, 100% identical to `sim_1sec_horizon_blind.py`) under:
  - 60 Hz RWD Kamm-circle full-inertia dynamic bicycle physics (240 Hz substeps:
    m=1550 kg, Iz=2600 kg*m^2, L=2.8 m, mu*g=7.8 m/s^2, tau_thr=0.25s,
    tau_brk=0.16s, tau_str=0.16s, tau_cam=0.65s)
  - 15 Hz Zero-Order-Hold controller execution (`CTRL_STRIDE=4`, dt=66.7 ms)
  - 133.3 ms (8-frame) FIFO latency (5-frame video/CV + 3-frame command)
  - 0.60 m minimap quantization + 1.5 deg player-arrow CV noise
  - Strict 1.0-second-only visibility horizon (`d_vis = max(7.0, v_obs * 1.0)`)
  - Strict instant-death corridor: +/-3.2 m (1-lane) AND +/-4.5 m (2-lane)

Outputs (`logs/tuning_proofs/`):
  - `sim_swift_s0_100tracks_grid.png`  (10x10 high-res grid of all 100 random tracks)
  - `sim_swift_s0_100tracks_proof.mp4` (30fps H.264 avc1 replay of hardest tracks)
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
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import (
    CORRIDOR_PRIMARY_M,
    CORRIDOR_STRICT_M,
    MPS_TO_MPH,
    RouteData,
    compress_h264_mp4,
    draw_car_body,
    draw_r2_l2_bar,
    generate_100_routes,
    make_transform,
)
from sim_1sec_horizon_blind import (
    VIS_HORIZON_S,
    VIS_MIN_M,
    BlindSimFrame,
    compute_corner_stopping_distance,
    draw_fog_radar_inset,
    draw_horizon_bars,
    draw_live_1sec_visibility_overlay,
    _draw_dashed_polyline,
)

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# ---------------------------------------------------------------------------
# Embedded Swift Main Driver (compiles directly against Production Swift S0!)
# ---------------------------------------------------------------------------
SWIFT_DRIVER_SOURCE = r'''
import Foundation

// MARK: - JSON Schema (100% identical 100 tracks from Python generate_100_routes(seed=20261220))

struct RoutePayload: Decodable {
    let routeId: Int
    let label: String
    let archetype: String
    let lengthM: Double
    let spawnX: Double
    let spawnY: Double
    let spawnYaw: Double
    let spawnCamYaw: Double
    let ptsX: [Double]
    let ptsY: [Double]
    let sArr: [Double]
    let tanX: [Double]
    let tanY: [Double]
}

struct SimRequest: Decodable {
    let routes: [RoutePayload]
    let gridStride: Int
    let recordRouteIds: [Int]
    let recordStride: Int
    let curvMode: String // "kappa14" (default, 14m-chord convention) or "raw_tip"
}

struct RecordedFrame: Encodable {
    let t: Double
    let x: Double
    let y: Double
    let yaw: Double
    let vx: Double
    let vy: Double
    let speed: Double
    let yawRate: Double
    let steerRad: Double
    let camYaw: Double
    let aLong: Double
    let slipDeg: Double
    let cteM: Double
    let sProg: Double
    let lx: Int
    let r2: Int
    let l2: Int
    let dVisM: Double
    let dStopM: Double
    let kappaTip: Double
    let curvDeg: Double
    let tipAlert: Bool
    let statusZh: String
}

struct TracePoint: Encodable {
    let x: Double
    let y: Double
    let t: Double
    let cteM: Double
}

struct RouteRunSummary: Encodable {
    let routeId: Int
    let label: String
    let archetype: String
    let halfWidthM: Double
    let status: String
    let survived: Bool
    let elapsedSec: Double
    let distRatio: Double
    let meanCteM: Double
    let maxCteM: Double
    let postSpawnMaxCteM: Double
    let avgMph: Double
    let maxMph: Double
    let peakSlipDeg: Double
    let brakeActivePct: Double
    let reverseTicks: Int
    let deathX: Double?
    let deathY: Double?
    let deathSpeedMps: Double
    let deathSlipDeg: Double
    let deathCteM: Double
    let deathLx: Int
    let deathR2: Int
    let deathL2: Int
    let deathCurvDeg: Double
    let deathHeadingDeg: Double
    let deathStatusZh: String
    let trace: [TracePoint]
    let frames: [RecordedFrame]
}

struct SimResponse: Encodable {
    let results32: [RouteRunSummary]
    let results45: [RouteRunSummary]
    let elapsedWallSec: Double
}

// MARK: - Exact 60Hz RWD Kamm-Circle Full-Inertia Constants

let PHYS_HZ: Double = 60.0
let DT_PHYS: Double = 1.0 / PHYS_HZ
let PHYS_SUBSTEPS: Int = 4
let DT_SUB: Double = DT_PHYS / Double(PHYS_SUBSTEPS)

let CTRL_STRIDE: Int = 4
let DT_CTRL: Double = Double(CTRL_STRIDE) * DT_PHYS // 15 Hz = 66.67 ms ZOH

let OBS_DELAY_FRAMES: Int = 5  // 83.3 ms video/CV delay
let CMD_DELAY_FRAMES: Int = 3  // 50.0 ms LAN + PS5 poll delay (total 8 frames = 133.3 ms)

let A_MAX_ENGINE: Double = 6.2
let V_MAX_ENGINE: Double = 26.0
let TAU_THROTTLE_S: Double = 0.25
let A_MAX_BRAKE: Double = 10.5
let TAU_BRAKE_S: Double = 0.16
let DRAG_ROLL: Double = 0.35
let DRAG_AERO: Double = 0.0045

let MASS_KG: Double = 1550.0
let WHEELBASE_M: Double = 2.8
let L_F: Double = 1.30
let L_R: Double = 1.50
let H_CG: Double = 0.50
let I_Z: Double = 2600.0
let GRAVITY: Double = 9.81
let MU_F: Double = 7.6 / GRAVITY
let MU_R: Double = 8.0 / GRAVITY
let C_F: Double = 44000.0
let C_R: Double = 50000.0

let MAX_WHEEL_DEG: Double = 36.0
let MAX_WHEEL_RAD: Double = MAX_WHEEL_DEG * Double.pi / 180.0
let TAU_STEER_S: Double = 0.16
let TAU_CAM_S: Double = 0.65

let MINIMAP_POS_QUANT_M: Double = 0.60
let ARROW_NOISE_DEG: Double = 1.5
let ARROW_NOISE_RAD: Double = ARROW_NOISE_DEG * Double.pi / 180.0
let VIS_HORIZON_S: Double = 1.0
let VIS_MIN_M: Double = 7.0
let STRIP_DS_M: Double = 0.5
let MPS_TO_MPH: Double = 2.23693629

let ALPHA_THROTTLE_SUB: Double = 1.0 - exp(-DT_SUB / TAU_THROTTLE_S)
let ALPHA_BRAKE_SUB: Double = 1.0 - exp(-DT_SUB / TAU_BRAKE_S)
let ALPHA_STEER_SUB: Double = 1.0 - exp(-DT_SUB / TAU_STEER_S)
let ALPHA_CAM_SUB: Double = 1.0 - exp(-DT_SUB / TAU_CAM_S)

@inline(__always)
func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
    return v < lo ? lo : (v > hi ? hi : v)
}

@inline(__always)
func wrapAngle(_ a: Double) -> Double {
    var r = (a + Double.pi).truncatingRemainder(dividingBy: 2.0 * Double.pi)
    if r < 0.0 { r += 2.0 * Double.pi }
    return r - Double.pi
}

@inline(__always)
func rotate2D(_ x: Double, _ y: Double, _ angleRad: Double) -> (Double, Double) {
    let c = cos(angleRad)
    let s = sin(angleRad)
    return (x * c - y * s, x * s + y * c)
}

// Deterministic SplitMix64 + Box-Muller Gaussian RNG (reproducible per route)
struct DeterministicRNG {
    var state: UInt64
    var hasSpare: Bool = false
    var spare: Double = 0.0

    init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
    }

    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextUniform() -> Double {
        return Double(nextUInt64() >> 11) * (1.0 / 9007199254740992.0)
    }

    mutating func nextNormal(sigma: Double) -> Double {
        if hasSpare {
            hasSpare = false
            return spare * sigma
        }
        var u1 = nextUniform()
        if u1 < 1e-12 { u1 = 1e-12 }
        let u2 = nextUniform()
        let r = sqrt(-2.0 * log(u1))
        let theta = 2.0 * Double.pi * u2
        spare = r * sin(theta)
        hasSpare = true
        return r * cos(theta) * sigma
    }
}

// MARK: - Route Geometry & Quantized Minimap Projection

func projectToRoute(x: Double, y: Double, route: RoutePayload, hintIdx: Int) -> (idx: Int, sProj: Double, signedCte: Double, projX: Double, projY: Double) {
    let n = route.ptsX.count
    let lo = max(0, hintIdx - 25)
    let hi = min(n - 1, hintIdx + 60)
    var bestK = lo
    var bestD2 = Double.infinity
    for k in lo...hi {
        let dx = route.ptsX[k] - x
        let dy = route.ptsY[k] - y
        let d2 = dx * dx + dy * dy
        if d2 < bestD2 {
            bestD2 = d2
            bestK = k
        }
    }
    let idx = bestK
    var bestDist2 = Double.infinity
    var bestS = route.sArr[idx]
    var bestPx = route.ptsX[idx]
    var bestPy = route.ptsY[idx]
    var bestTx = route.tanX[idx]
    var bestTy = route.tanY[idx]

    for segI in [idx - 1, idx] {
        if segI < 0 || segI >= n - 1 { continue }
        let ax = route.ptsX[segI], ay = route.ptsY[segI]
        let bx = route.ptsX[segI + 1], by = route.ptsY[segI + 1]
        let vx = bx - ax, vy = by - ay
        let segL2 = vx * vx + vy * vy
        if segL2 < 1e-12 { continue }
        let t = clamp(((x - ax) * vx + (y - ay) * vy) / segL2, 0.0, 1.0)
        let px = ax + t * vx
        let py = ay + t * vy
        let dd2 = (x - px) * (x - px) + (y - py) * (y - py)
        if dd2 < bestDist2 {
            bestDist2 = dd2
            let segLen = sqrt(segL2)
            bestS = route.sArr[segI] + t * segLen
            bestPx = px; bestPy = py
            bestTx = vx / segLen; bestTy = vy / segLen
        }
    }
    let signedCte = (x - bestPx) * (-bestTy) + (y - bestPy) * bestTx
    return (idx, bestS, signedCte, bestPx, bestPy)
}

@inline(__always)
func samplePointAtS(route: RoutePayload, sQuery: Double) -> (Double, Double) {
    let sClamped = clamp(sQuery, 0.0, route.lengthM)
    let idxF = sClamped / 0.5
    let i0 = Int(floor(idxF))
    let n = route.ptsX.count
    if i0 >= n - 1 {
        return (route.ptsX[n - 1], route.ptsY[n - 1])
    }
    let frac = idxF - Double(i0)
    let rx = route.ptsX[i0] + frac * (route.ptsX[i0 + 1] - route.ptsX[i0])
    let ry = route.ptsY[i0] + frac * (route.ptsY[i0 + 1] - route.ptsY[i0])
    return (rx, ry)
}

@inline(__always)
func worldToMinimapQuantized(wx: Double, wy: Double, carX: Double, carY: Double, camYaw: Double) -> (Double, Double) {
    let dx = wx - carX
    let dy = wy - carY
    let c = cos(-camYaw)
    let s = sin(-camYaw)
    let xMmRaw = dx * c - dy * s
    let yMmRaw = dx * s + dy * c
    let q = MINIMAP_POS_QUANT_M
    let xMm = (xMmRaw / q).rounded() * q
    let yMm = (yMmRaw / q).rounded() * q
    return (xMm, yMm)
}

// MARK: - Strict 1.0-Second Visibility Strip Packet & Least-Squares Tip Curvature

struct DelayedObs {
    let tick: Int
    let x: Double
    let y: Double
    let yaw: Double
    let camYaw: Double
    let speed: Double
    let sCurr: Double
    let arrowRad: Double
}

struct VisibleStrip1s {
    let dVisM: Double
    let sRels: [Double]
    let ptsX: [Double]
    let ptsY: [Double]
    let sEndRel: Double
}

func extract1SecVisibleStrip(route: RoutePayload, obs: DelayedObs, vObs: Double) -> VisibleStrip1s {
    let dVis = max(VIS_MIN_M, vObs * VIS_HORIZON_S)
    let rem = max(0.0, route.lengthM - obs.sCurr)
    let sEndRel = min(dVis, rem)
    let sStartRel = -min(2.0, obs.sCurr)
    let nSteps = max(2, Int(ceil((sEndRel - sStartRel) / STRIP_DS_M)))

    var sRels: [Double] = []
    var ptsX: [Double] = []
    var ptsY: [Double] = []
    sRels.reserveCapacity(nSteps + 1)
    ptsX.reserveCapacity(nSteps + 1)
    ptsY.reserveCapacity(nSteps + 1)

    for i in 0...nSteps {
        let sRel = sStartRel + (sEndRel - sStartRel) * (Double(i) / Double(nSteps))
        let sQ = clamp(obs.sCurr + sRel, 0.0, route.lengthM)
        let (wx, wy) = samplePointAtS(route: route, sQuery: sQ)
        let (xmm, ymm) = worldToMinimapQuantized(wx: wx, wy: wy, carX: obs.x, carY: obs.y, camYaw: obs.camYaw)
        let (bx, by) = rotate2D(xmm, ymm, -obs.arrowRad)
        sRels.append(sRel)
        ptsX.append(bx)
        ptsY.append(by)
    }
    return VisibleStrip1s(dVisM: dVis, sRels: sRels, ptsX: ptsX, ptsY: ptsY, sEndRel: sEndRel)
}

func sampleStripBodyPt(_ strip: VisibleStrip1s, sRelQuery: Double) -> (Double, Double) {
    let n = strip.sRels.count
    if sRelQuery <= strip.sRels[0] { return (strip.ptsX[0], strip.ptsY[0]) }
    if sRelQuery >= strip.sRels[n - 1] { return (strip.ptsX[n - 1], strip.ptsY[n - 1]) }
    let span = strip.sRels[n - 1] - strip.sRels[0]
    if span < 1e-6 { return (strip.ptsX[n - 1], strip.ptsY[n - 1]) }
    let u = ((sRelQuery - strip.sRels[0]) / span) * Double(n - 1)
    let idx = Int(u)
    if idx >= n - 1 { return (strip.ptsX[n - 1], strip.ptsY[n - 1]) }
    let frac = u - Double(idx)
    let rx = strip.ptsX[idx] + (strip.ptsX[idx + 1] - strip.ptsX[idx]) * frac
    let ry = strip.ptsY[idx] + (strip.ptsY[idx + 1] - strip.ptsY[idx]) * frac
    return (rx, ry)
}

// Fast 3x3 Gaussian elimination for degree-2 polynomial fit x(u), y(u)
func solve3x3(_ m: [[Double]], _ b: [Double]) -> [Double]? {
    var a = m
    var rhs = b
    for col in 0..<3 {
        var piv = col
        var maxV = abs(a[col][col])
        for r in (col + 1)..<3 {
            if abs(a[r][col]) > maxV {
                maxV = abs(a[r][col])
                piv = r
            }
        }
        if maxV < 1e-12 { return nil }
        if piv != col {
            a.swapAt(col, piv)
            rhs.swapAt(col, piv)
        }
        let diag = a[col][col]
        for r in (col + 1)..<3 {
            let f = a[r][col] / diag
            for c in col..<3 { a[r][c] -= f * a[col][c] }
            rhs[r] -= f * rhs[col]
        }
    }
    var x = [0.0, 0.0, 0.0]
    for r in stride(from: 2, through: 0, by: -1) {
        var s = rhs[r]
        for c in (r + 1)..<3 { s -= a[r][c] * x[c] }
        x[r] = s / a[r][r]
    }
    return x
}

func fitStripQuadraticCurvature(sArr: [Double], xArr: [Double], yArr: [Double], startIdx: Int, sEval: Double) -> (kappa: Double, ang: Double) {
    let n = sArr.count - startIdx
    if n < 4 { return (0.0, 0.0) }
    var s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0
    var bx0 = 0.0, bx1 = 0.0, bx2 = 0.0
    var by0 = 0.0, by1 = 0.0, by2 = 0.0
    for i in startIdx..<sArr.count {
        let u = sArr[i] - sEval
        let u2 = u * u
        let x = xArr[i]
        let y = yArr[i]
        s0 += 1.0
        s1 += u
        s2 += u2
        s3 += u2 * u
        s4 += u2 * u2
        bx0 += x; bx1 += u * x; bx2 += u2 * x
        by0 += y; by1 += u * y; by2 += u2 * y
    }
    let mat = [
        [s0, s1, s2],
        [s1, s2 + 1e-6, s3],
        [s2, s3, s4 + 1e-6]
    ]
    guard let cx = solve3x3(mat, [bx0, bx1, bx2]),
          let cy = solve3x3(mat, [by0, by1, by2]) else {
        return (0.0, 0.0)
    }
    let dx = cx[1], ddx = 2.0 * cx[2]
    let dy = cy[1], ddy = 2.0 * cy[2]
    let spd2 = dx * dx + dy * dy
    if spd2 < 1e-4 { return (0.0, 0.0) }
    let kappa = clamp((dx * ddy - dy * ddx) / pow(spd2, 1.5), -0.30, 0.30)
    let ang = atan2(dy, dx)
    return (kappa, ang)
}

// MARK: - 60Hz Dynamic Bicycle Physics Stepper (240Hz Substeps)

struct VehicleState {
    var x: Double
    var y: Double
    var yaw: Double
    var vx: Double
    var vy: Double
    var yawRate: Double
    var deltaWheel: Double
    var aEng: Double
    var aBrk: Double
    var camYaw: Double
}

func stepDynamicVehicle(_ st: inout VehicleState, lxApplied: Int, r2Applied: Int, l2Applied: Int) -> Double {
    let deltaTarget = -(Double(lxApplied) / 32767.0) * MAX_WHEEL_RAD
    let r2Frac = clamp(Double(r2Applied) / 255.0, 0.0, 1.0)
    let l2Frac = clamp(Double(l2Applied) / 255.0, 0.0, 1.0)

    let vxStart = st.vx
    let fzFStat = MASS_KG * GRAVITY * (L_R / WHEELBASE_M)
    let fzRStat = MASS_KG * GRAVITY * (L_F / WHEELBASE_M)
    var axInertial = st.aEng - (st.vx > 0.05 ? st.aBrk : 0.0) - (st.vx > 0.02 ? (DRAG_ROLL + DRAG_AERO * st.vx * st.vx) : 0.0)

    for _ in 0..<PHYS_SUBSTEPS {
        // 1. Steering servo lag (tau = 0.16s)
        st.deltaWheel += (deltaTarget - st.deltaWheel) * ALPHA_STEER_SUB

        // 2. Engine spool-up (tau = 0.25s) & brake hydraulic lag (tau = 0.16s)
        let vRatio = clamp(st.vx / V_MAX_ENGINE, 0.0, 1.0)
        let aEngTarget = r2Frac * A_MAX_ENGINE * (1.0 - pow(vRatio, 1.4))
        st.aEng += (aEngTarget - st.aEng) * ALPHA_THROTTLE_SUB

        let aBrkTarget = l2Frac * A_MAX_BRAKE
        st.aBrk += (aBrkTarget - st.aBrk) * ALPHA_BRAKE_SUB

        let aDrag = st.vx > 0.02 ? -(DRAG_ROLL + DRAG_AERO * st.vx * st.vx) : 0.0
        let aBrkEff = st.vx > 0.05 ? -st.aBrk : 0.0

        // 3. Longitudinal weight transfer
        let dfz = MASS_KG * clamp(axInertial, -10.5, 6.2) * (H_CG / WHEELBASE_M)
        let fzF = clamp(fzFStat - dfz, 0.45 * fzFStat, 1.55 * fzFStat)
        let fzR = clamp(fzRStat + dfz, 0.45 * fzRStat, 1.55 * fzRStat)

        // 4. Kamm friction circle (65/35 brake bias + RWD drive)
        let brkNow = st.vx > 0.05 ? st.aBrk : 0.0
        let fxF = -0.65 * MASS_KG * brkNow
        let fxR = MASS_KG * st.aEng - 0.35 * MASS_KG * brkNow
        let fTotF = MU_F * fzF
        let fTotR = MU_R * fzR
        let uF = min(0.96, abs(fxF) / max(1.0, 1.08 * fTotF))
        let uR = min(0.96, abs(fxR) / max(1.0, 1.08 * fTotR))
        let fYfMax = fTotF * sqrt(max(0.08, 1.0 - uF * uF))
        let fYrMax = fTotR * sqrt(max(0.08, 1.0 - uR * uR))

        // 5. Load-dependent Pacejka-like lateral tire forces
        let cfEff = C_F * (fzF / fzFStat)
        let crEff = C_R * (fzR / fzRStat)
        let vxSlip = max(st.vx, 1.2)
        let alphaF = st.deltaWheel - atan2(st.vy + L_F * st.yawRate, vxSlip)
        let alphaR = -atan2(st.vy - L_R * st.yawRate, vxSlip)
        let fYf = fYfMax * tanh((cfEff * alphaF) / max(1.0, fYfMax))
        let fYr = fYrMax * tanh((crEff * alphaR) / max(1.0, fYrMax))

        let cosD = cos(st.deltaWheel)
        let sinD = sin(st.deltaWheel)

        // 6. Dynamic bicycle Newton-Euler equations
        axInertial = st.aEng + aBrkEff + aDrag - (fYf * sinD) / MASS_KG
        let dvx = axInertial + st.vy * st.yawRate
        let dvy = (fYf * cosD + fYr) / MASS_KG - st.vx * st.yawRate
        let dr = (L_F * fYf * cosD - L_R * fYr) / I_Z

        var vxNext = st.vx + dvx * DT_SUB
        if st.vx <= 0.08 && l2Applied > 0 && r2Applied == 0 {
            vxNext = 0.0
        }
        vxNext = max(0.0, vxNext)

        // Low-speed kinematic blend below 2.5 m/s
        let wDyn = clamp((vxNext - 0.5) / 2.0, 0.0, 1.0)
        let rKin = (vxNext / WHEELBASE_M) * tan(st.deltaWheel)
        st.vy = wDyn * (st.vy + dvy * DT_SUB)
        st.yawRate = wDyn * (st.yawRate + dr * DT_SUB) + (1.0 - wDyn) * rKin
        st.vx = vxNext

        // 7. World midpoint kinematics
        let yawMid = st.yaw + 0.5 * st.yawRate * DT_SUB
        let cm = cos(yawMid), sm = sin(yawMid)
        st.x += (st.vx * cm - st.vy * sm) * DT_SUB
        st.y += (st.vx * sm + st.vy * cm) * DT_SUB
        st.yaw = wrapAngle(st.yaw + st.yawRate * DT_SUB)

        // 8. Chase-cam lag (tau = 0.65s)
        st.camYaw = wrapAngle(st.camYaw + wrapAngle(st.yaw - st.camYaw) * ALPHA_CAM_SUB)
    }
    return (st.vx - vxStart) / DT_PHYS
}

func computeCornerStoppingDistance(_ vMps: Double, tLag: Double = 0.30, aBrkSafe: Double = 4.5, vCornerWorst: Double = 4.2) -> Double {
    if vMps <= vCornerWorst { return vMps * tLag }
    return vMps * tLag + (vMps * vMps - vCornerWorst * vCornerWorst) / (2.0 * aBrkSafe)
}

// MARK: - Closed-Loop Production Swift CleanSellCarController Simulation

func simulateRouteProductionSwift(
    route: RoutePayload,
    halfWidthM: Double,
    gridStride: Int,
    recordFull: Bool,
    recordStride: Int,
    curvMode: String
) -> RouteRunSummary {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0)
    let egoBox = CleanSellCarController.VehicleBox(x: 0.28, y: 0.48, w: 0.44, h: 0.42, confidence: 0.90)

    var st = VehicleState(
        x: route.spawnX,
        y: route.spawnY,
        yaw: route.spawnYaw,
        vx: 0.0,
        vy: 0.0,
        yawRate: 0.0,
        deltaWheel: 0.0,
        aEng: 0.0,
        aBrk: 0.0,
        camYaw: route.spawnCamYaw
    )

    var rng = DeterministicRNG(seed: UInt64(30000 + route.routeId * 43 + 7))
    var obsQueue: [DelayedObs] = []
    obsQueue.reserveCapacity(OBS_DELAY_FRAMES + 2)
    var cmdQueue: [(Int, Int, Int)] = Array(repeating: (0, 0, 0), count: CMD_DELAY_FRAMES)

    var lxHold = 0, r2Hold = 0, l2Hold = 0
    var statusZhHold = ""
    var kappaTipHold = 0.0
    var curvDegHold = 0.0
    var headingDegHold = 0.0
    var tipAlertHold = false
    var tipKappaFilt = 0.0

    var hintIdx = 0
    var prevSTrue = 0.0
    let maxTime = max(160.0, route.lengthM / 1.5)
    let maxTicks = Int(maxTime * PHYS_HZ)

    var cteSum = 0.0
    var cteMax = 0.0
    var postSpawnMaxCte = 0.0
    var vSum = 0.0
    var vMaxSeen = 0.0
    var peakSlipDeg = 0.0
    var brakeTicks = 0
    var reverseTicks = 0
    var ticks = 0
    var aLongLast = 0.0

    var status = "TIMEOUT"
    var deathX: Double? = nil
    var deathY: Double? = nil
    var deathSpeed = 0.0
    var deathSlip = 0.0
    var deathCte = 0.0
    var deathLx = 0, deathR2 = 0, deathL2 = 0
    var deathCurv = 0.0, deathHeading = 0.0
    var deathStatus = ""

    var trace: [TracePoint] = []
    if gridStride > 0 { trace.reserveCapacity(maxTicks / gridStride + 4) }
    var frames: [RecordedFrame] = []
    if recordFull && recordStride > 0 { frames.reserveCapacity(maxTicks / recordStride + 4) }

    let endX = route.ptsX[route.ptsX.count - 1]
    let endY = route.ptsY[route.ptsY.count - 1]

    for tick in 0..<maxTicks {
        let t = Double(tick) * DT_PHYS
        let proj = projectToRoute(x: st.x, y: st.y, route: route, hintIdx: hintIdx)
        hintIdx = proj.idx
        let sCurr = proj.sProj
        let cteTrue = proj.signedCte
        let absCte = abs(cteTrue)
        let speed = hypot(st.vx, st.vy)
        let slipDeg = st.vx > 1.0 ? (atan2(st.vy, max(st.vx, 0.5)) * 180.0 / Double.pi) : 0.0

        ticks += 1
        cteSum += absCte
        if absCte > cteMax { cteMax = absCte }
        if t > 3.0 && absCte > postSpawnMaxCte { postSpawnMaxCte = absCte }
        vSum += speed
        if speed > vMaxSeen { vMaxSeen = speed }
        if abs(slipDeg) > peakSlipDeg { peakSlipDeg = abs(slipDeg) }
        prevSTrue = sCurr

        let dVisTrue = max(VIS_MIN_M, speed * VIS_HORIZON_S)
        let dStopTrue = computeCornerStoppingDistance(speed)

        // Instant-death corridor rule
        if absCte > halfWidthM {
            status = "DEAD"
            deathX = st.x; deathY = st.y
            deathSpeed = speed; deathSlip = slipDeg; deathCte = cteTrue
            deathLx = lxHold; deathR2 = r2Hold; deathL2 = l2Hold
            deathCurv = curvDegHold; deathHeading = headingDegHold
            deathStatus = statusZhHold
            if gridStride > 0 {
                trace.append(TracePoint(x: st.x, y: st.y, t: t, cteM: cteTrue))
            }
            if recordFull && recordStride > 0 {
                frames.append(RecordedFrame(
                    t: t, x: st.x, y: st.y, yaw: st.yaw, vx: st.vx, vy: st.vy,
                    speed: speed, yawRate: st.yawRate, steerRad: st.deltaWheel, camYaw: st.camYaw,
                    aLong: aLongLast, slipDeg: slipDeg, cteM: cteTrue, sProg: sCurr,
                    lx: lxHold, r2: r2Hold, l2: l2Hold, dVisM: dVisTrue, dStopM: dStopTrue,
                    kappaTip: kappaTipHold, curvDeg: curvDegHold, tipAlert: tipAlertHold, statusZh: statusZhHold
                ))
            }
            break
        }

        // Arrival check
        let distToEnd = hypot(st.x - endX, st.y - endY)
        if (route.lengthM - sCurr <= 6.0) || (distToEnd <= 6.5 && sCurr >= route.lengthM * 0.94) {
            status = "ARRIVED"
            if gridStride > 0 {
                trace.append(TracePoint(x: st.x, y: st.y, t: t, cteM: cteTrue))
            }
            if recordFull && recordStride > 0 {
                frames.append(RecordedFrame(
                    t: t, x: st.x, y: st.y, yaw: st.yaw, vx: st.vx, vy: st.vy,
                    speed: speed, yawRate: st.yawRate, steerRad: st.deltaWheel, camYaw: st.camYaw,
                    aLong: aLongLast, slipDeg: slipDeg, cteM: cteTrue, sProg: sCurr,
                    lx: lxHold, r2: r2Hold, l2: l2Hold, dVisM: dVisTrue, dStopM: dStopTrue,
                    kappaTip: kappaTipHold, curvDeg: curvDegHold, tipAlert: tipAlertHold, statusZh: statusZhHold
                ))
            }
            break
        }

        // Push delayed observation (5-frame video/CV FIFO + 1.5 deg arrow noise)
        let arrowNoise = rng.nextNormal(sigma: ARROW_NOISE_RAD)
        let arrowRadNow = wrapAngle(st.yaw - st.camYaw + arrowNoise)
        obsQueue.append(DelayedObs(
            tick: tick, x: st.x, y: st.y, yaw: st.yaw, camYaw: st.camYaw,
            speed: speed, sCurr: sCurr, arrowRad: arrowRadNow
        ))
        if obsQueue.count > OBS_DELAY_FRAMES + 1 {
            obsQueue.removeFirst()
        }
        let obsDelayed = obsQueue[0]

        // 15Hz Production Swift CleanSellCarController Execution (STRICT 1.0s Visibility Only!)
        if tick % CTRL_STRIDE == 0 {
            let vObs = obsDelayed.speed
            let strip = extract1SecVisibleStrip(route: route, obs: obsDelayed, vObs: vObs)
            let dAvail = max(1.5, strip.sEndRel)

            // 1. Visibility-Clamped Lookahead point strictly inside [0, d_vis]
            let lNearRaw = clamp(3.8 + 0.44 * vObs, 5.0, 9.5)
            let lNear = min(lNearRaw, max(2.5, 0.94 * dAvail))
            let (nx, ny) = sampleStripBodyPt(strip, sRelQuery: min(strip.sEndRel, lNear))
            // DrivingCVCore sign convention: + = RIGHT, - = LEFT!
            // In body frame (+x forward, +y left): right has ny < 0 -> -atan2(ny, nx) > 0!
            let ppHeadingDeg = -atan2(ny, nx) * 180.0 / Double.pi
            let ppSteer = clamp(ppHeadingDeg / 65.0, -1.0, 1.0)
            let ppLookaheadM = max(3.5, hypot(nx, ny))

            // 2. Local CTE & tangent strictly from 1.0s visible strip
            let (r0x, r0y) = sampleStripBodyPt(strip, sRelQuery: -2.0)
            let (r1x, r1y) = sampleStripBodyPt(strip, sRelQuery: min(strip.sEndRel, min(3.8, dAvail)))
            let tbxRaw = r1x - r0x
            let tbyRaw = r1y - r0y
            let tnorm = hypot(tbxRaw, tbyRaw)
            let ppCteM: Double
            let ppTangentDeg: Double
            if tnorm > 0.2 {
                let tbx = tbxRaw / tnorm
                let tby = tbyRaw / tnorm
                // + = route RIGHT of car (car LEFT of route), matching DrivingCVCore.cteM!
                ppCteM = (-r0x) * (-tby) + (-r0y) * tbx
                // + = tangent points RIGHT relative to car nose!
                ppTangentDeg = -atan2(tby, tbx) * 180.0 / Double.pi
            } else {
                ppCteM = -r0y
                ppTangentDeg = 0.0
            }

            // 3. Denoised Horizon-Edge Curvature strictly inside the 1.0s visible strip
            let (_, angNearFit) = fitStripQuadraticCurvature(
                sArr: strip.sRels, xArr: strip.ptsX, yArr: strip.ptsY, startIdx: 0, sEval: 0.0
            )
            let (kMid, _) = fitStripQuadraticCurvature(
                sArr: strip.sRels, xArr: strip.ptsX, yArr: strip.ptsY, startIdx: 0, sEval: 0.50 * dAvail
            )
            let (kTipFull, angTipFit) = fitStripQuadraticCurvature(
                sArr: strip.sRels, xArr: strip.ptsX, yArr: strip.ptsY, startIdx: 0, sEval: strip.sEndRel
            )

            // Outer tip sub-window [0.30*d_vis .. 1.0*d_vis]
            let tipThresholdS = 0.30 * dAvail
            var tipStartIdx = 0
            while tipStartIdx < strip.sRels.count && strip.sRels[tipStartIdx] < tipThresholdS {
                tipStartIdx += 1
            }
            let kOuterTip: Double
            let angOuterTip: Double
            if (strip.sRels.count - tipStartIdx) >= 5 {
                let res = fitStripQuadraticCurvature(
                    sArr: strip.sRels, xArr: strip.ptsX, yArr: strip.ptsY, startIdx: tipStartIdx, sEval: strip.sEndRel
                )
                kOuterTip = res.kappa
                angOuterTip = res.ang
            } else {
                kOuterTip = kTipFull
                angOuterTip = angTipFit
            }

            let dAngTipRad = abs(wrapAngle(angOuterTip - angNearFit))
            let kTanTip: Double = dAngTipRad > 0.14
                ? (dAngTipRad - 0.07) / max(2.5, 0.85 * dAvail)
                : 0.0
            let kTipRaw = max(
                abs(kMid),
                max(abs(kTipFull),
                    max(kTanTip, min(abs(kOuterTip), 1.50 * max(abs(kTipFull), kTanTip) + 0.015)))
            )
            if kTipRaw > tipKappaFilt {
                tipKappaFilt = 0.25 * tipKappaFilt + 0.75 * kTipRaw
            } else {
                tipKappaFilt = 0.75 * tipKappaFilt + 0.25 * kTipRaw
            }
            let kappaTip = max(abs(kMid), max(kTanTip, tipKappaFilt))
            let pTipX = strip.ptsX[strip.ptsX.count - 1]
            let pTipY = strip.ptsY[strip.ptsY.count - 1]
            let thetaTipBody = abs(atan2(pTipY, max(0.5, pTipX)))

            let dAngTipDeg = dAngTipRad * 180.0 / Double.pi
            let kappa14Deg = kappaTip * 14.0 * 180.0 / Double.pi
            let ppCurvatureDeg: Double
            if curvMode == "raw_tip" {
                ppCurvatureDeg = min(180.0, max(dAngTipDeg, thetaTipBody * 180.0 / Double.pi))
            } else {
                // Default: curvature converted to CleanSellCarController's 14m-chord degree convention
                ppCurvatureDeg = min(180.0, max(dAngTipDeg, kappa14Deg))
            }

            kappaTipHold = kappaTip
            curvDegHold = ppCurvatureDeg
            headingDegHold = ppHeadingDeg
            tipAlertHold = (kappaTip > 0.032) || (thetaTipBody > 0.38) || (dAngTipRad > 0.42)

            let remDistM = max(0.0, route.lengthM - obsDelayed.sCurr)
            let motionEnergy = vObs / 145.0

            let inp = CleanSellCarController.Input(
                nowTs: t,
                dt: DT_CTRL,
                vehicles: [egoBox],
                characterDetected: false,
                characterCenterX: 0.5,
                characterBoxH: 0.0,
                vlmObservation: "玩家正駕駛跑車",
                ocrLines: [],
                depthOpenL: 0.75,
                depthOpenC: 0.80,
                depthOpenR: 0.75,
                frontCollisionRisk: false,
                motionEnergy: motionEnergy,
                ringGlow: 0.0,
                gpsDetected: true,
                gpsNearOffset: ppSteer,
                gpsFarOffset: ppSteer,
                gpsDistanceMeters: remDistM,
                turnBannerSteer: 0.0,
                turnBannerFeet: 9999.0,
                minimapRoadSteerX: 0.0,
                wantedStars: 0,
                policeZoneRatio: 0.0,
                policeEscapeSteerX: 0.0,
                gpsBurnoutStall: false,
                purePursuitDetected: true,
                purePursuitSteer: ppSteer,
                purePursuitHeadingDeg: ppHeadingDeg,
                purePursuitCteM: ppCteM,
                purePursuitTangentDeg: ppTangentDeg,
                purePursuitCurvatureDeg: ppCurvatureDeg,
                purePursuitArrowDeg: obsDelayed.arrowRad * 180.0 / Double.pi,
                purePursuitLookaheadM: ppLookaheadM,
                roadOpenL: 0.55,
                roadOpenC: 0.70,
                roadOpenR: 0.55
            )
            let out = ctrl.step(inp)
            lxHold = Int(out.lx)
            r2Hold = Int(out.r2)
            l2Hold = Int(out.l2)
            statusZhHold = out.statusZh
        }

        if l2Hold > 10 { brakeTicks += 1 }
        if statusZhHold.contains("倒車") { reverseTicks += 1 }

        // Push held 15Hz command into 3-frame command FIFO
        cmdQueue.append((lxHold, r2Hold, l2Hold))
        let (lxApplied, r2Applied, l2Applied) = cmdQueue.removeFirst()

        if gridStride > 0 && (tick % gridStride == 0) {
            trace.append(TracePoint(x: st.x, y: st.y, t: t, cteM: cteTrue))
        }
        if recordFull && recordStride > 0 && (tick % recordStride == 0) {
            frames.append(RecordedFrame(
                t: t, x: st.x, y: st.y, yaw: st.yaw, vx: st.vx, vy: st.vy,
                speed: speed, yawRate: st.yawRate, steerRad: st.deltaWheel, camYaw: st.camYaw,
                aLong: aLongLast, slipDeg: slipDeg, cteM: cteTrue, sProg: sCurr,
                lx: lxApplied, r2: r2Applied, l2: l2Applied, dVisM: dVisTrue, dStopM: dStopTrue,
                kappaTip: kappaTipHold, curvDeg: curvDegHold, tipAlert: tipAlertHold, statusZh: statusZhHold
            ))
        }

        // Advance 60Hz full-inertia RWD dynamic bicycle physics (240Hz substeps)
        aLongLast = stepDynamicVehicle(&st, lxApplied: lxApplied, r2Applied: r2Applied, l2Applied: l2Applied)
    }

    let elapsed = Double(ticks) * DT_PHYS
    let distRatio = status == "ARRIVED" ? 1.0 : clamp(prevSTrue / max(1.0, route.lengthM), 0.0, 1.0)
    let meanCte = cteSum / Double(max(1, ticks))
    let avgMph = (vSum / Double(max(1, ticks))) * MPS_TO_MPH
    let maxMph = vMaxSeen * MPS_TO_MPH
    let brakePct = 100.0 * Double(brakeTicks) / Double(max(1, ticks))

    return RouteRunSummary(
        routeId: route.routeId,
        label: route.label,
        archetype: route.archetype,
        halfWidthM: halfWidthM,
        status: status,
        survived: status == "ARRIVED",
        elapsedSec: elapsed,
        distRatio: distRatio,
        meanCteM: meanCte,
        maxCteM: cteMax,
        postSpawnMaxCteM: postSpawnMaxCte,
        avgMph: avgMph,
        maxMph: maxMph,
        peakSlipDeg: peakSlipDeg,
        brakeActivePct: brakePct,
        reverseTicks: reverseTicks,
        deathX: deathX,
        deathY: deathY,
        deathSpeedMps: deathSpeed,
        deathSlipDeg: deathSlip,
        deathCteM: deathCte,
        deathLx: deathLx,
        deathR2: deathR2,
        deathL2: deathL2,
        deathCurvDeg: deathCurv,
        deathHeadingDeg: deathHeading,
        deathStatusZh: deathStatus,
        trace: trace,
        frames: frames
    )
}

// MARK: - Main Entry Point

guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: swift_s0_100 <input_json> <output_json>\n", stderr)
    exit(2)
}
let inPath = CommandLine.arguments[1]
let outPath = CommandLine.arguments[2]

do {
    let t0 = Date().timeIntervalSinceReferenceDate
    let raw = try Data(contentsOf: URL(fileURLWithPath: inPath))
    let req = try JSONDecoder().decode(SimRequest.self, from: raw)
    let recSet = Set(req.recordRouteIds)

    var res32 = [RouteRunSummary?](repeating: nil, count: req.routes.count)
    var res45 = [RouteRunSummary?](repeating: nil, count: req.routes.count)

    DispatchQueue.concurrentPerform(iterations: req.routes.count) { idx in
        let rt = req.routes[idx]
        res32[idx] = simulateRouteProductionSwift(
            route: rt,
            halfWidthM: 3.2,
            gridStride: req.gridStride,
            recordFull: recSet.contains(rt.routeId),
            recordStride: req.recordStride,
            curvMode: req.curvMode
        )
        res45[idx] = simulateRouteProductionSwift(
            route: rt,
            halfWidthM: 4.5,
            gridStride: 0,
            recordFull: false,
            recordStride: 0,
            curvMode: req.curvMode
        )
    }

    let wall = Date().timeIntervalSinceReferenceDate - t0
    let resp = SimResponse(
        results32: res32.compactMap { $0 },
        results45: res45.compactMap { $0 },
        elapsedWallSec: wall
    )
    let encoded = try JSONEncoder().encode(resp)
    try encoded.write(to: URL(fileURLWithPath: outPath))
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
'''


# ---------------------------------------------------------------------------
# Compilation & Execution Helpers
# ---------------------------------------------------------------------------
def get_swift_sources(controller_override: Optional[Path] = None) -> List[Path]:
    ctrl_path = controller_override if controller_override is not None else (NATIVE / "CleanSellCarController.swift")
    srcs = [
        p for p in [
            NATIVE / "ANEPerceptor.swift",
            NATIVE / "OccupancyBEVMapper.swift",
            NATIVE / "MetalDepthFlowWarper.swift",
            NATIVE / "FSDPerceptionEngine.swift",
            NATIVE / "VehicleLabelAndWorldMemory.swift",
            NATIVE / "TrackingAndFlow.swift",
            NATIVE / "TraversabilityAnalyzer.swift",
            NATIVE / "SceneFingerprintAnalyzer.swift",
            NATIVE / "MultiTileVisionEncoder.swift",
            NATIVE / "LightweightCVModules.swift",
            NATIVE / "VisionPreprocessor.swift",
            NATIVE / "TwoLayerIntentArchitecture.swift",
            ctrl_path,
        ] if p.exists()
    ]
    missing = [p for p in srcs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Swift sources: {missing}")
    return srcs


def compile_swift_s0_binary(controller_override: Optional[Path] = None, force_rebuild: bool = False) -> Tuple[Path, float, bool]:
    srcs = get_swift_sources(controller_override)
    h = hashlib.sha256()
    for p in srcs:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    h.update(SWIFT_DRIVER_SOURCE.encode("utf-8"))
    key = h.hexdigest()[:16]

    cache_dir = Path(tempfile.gettempdir()) / "ps5aistudio_swift_s0_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"swift_s0_100_{key}"

    if bin_path.exists() and not force_rebuild:
        return bin_path, 0.0, True

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        main_swift = Path(td) / "main.swift"
        main_swift.write_text(SWIFT_DRIVER_SOURCE, encoding="utf-8")
        tmp_bin = Path(td) / "swift_s0_100"
        cmd = ["swiftc", "-O"] + [str(p) for p in srcs] + [str(main_swift), "-o", str(tmp_bin)]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            raise RuntimeError(f"Swift compilation failed (rc={comp.returncode}):\n{comp.stderr}")
        bin_path.write_bytes(tmp_bin.read_bytes())
        bin_path.chmod(0o755)
    return bin_path, time.time() - t0, False


def serialize_routes_request(
    routes: List[RouteData],
    grid_stride: int,
    record_route_ids: List[int],
    record_stride: int,
    curv_mode: str,
) -> Dict[str, Any]:
    payload_routes = []
    for r in routes:
        payload_routes.append({
            "routeId": int(r.route_id),
            "label": r.label,
            "archetype": r.archetype,
            "lengthM": float(r.length_m),
            "spawnX": float(r.spawn_x),
            "spawnY": float(r.spawn_y),
            "spawnYaw": float(r.spawn_yaw),
            "spawnCamYaw": float(r.spawn_cam_yaw),
            "ptsX": [float(v) for v in r.pts[:, 0]],
            "ptsY": [float(v) for v in r.pts[:, 1]],
            "sArr": [float(v) for v in r.s_arr],
            "tanX": [float(v) for v in r.tangents[:, 0]],
            "tanY": [float(v) for v in r.tangents[:, 1]],
        })
    return {
        "routes": payload_routes,
        "gridStride": int(grid_stride),
        "recordRouteIds": [int(i) for i in record_route_ids],
        "recordStride": int(record_stride),
        "curvMode": curv_mode,
    }


def run_swift_s0_100_tracks(
    routes: List[RouteData],
    controller_override: Optional[Path] = None,
    grid_stride: int = 6,
    record_route_ids: Optional[List[int]] = None,
    record_stride: int = 2,
    curv_mode: str = "kappa14",
    force_rebuild: bool = False,
) -> Tuple[Dict[str, Any], float, bool]:
    bin_path, compile_sec, cached = compile_swift_s0_binary(controller_override, force_rebuild=force_rebuild)
    req = serialize_routes_request(
        routes=routes,
        grid_stride=grid_stride,
        record_route_ids=record_route_ids or [],
        record_stride=record_stride,
        curv_mode=curv_mode,
    )
    with tempfile.TemporaryDirectory() as td:
        in_json = Path(td) / "in.json"
        out_json = Path(td) / "out.json"
        in_json.write_text(json.dumps(req), encoding="utf-8")
        proc = subprocess.run([str(bin_path), str(in_json), str(out_json)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Swift S0 execution failed (rc={proc.returncode}):\n{proc.stderr}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
    return data, compile_sec, cached


# ---------------------------------------------------------------------------
# Visual Proof Rendering: 10x10 Grid PNG & 30fps H.264 MP4 Replay
# ---------------------------------------------------------------------------
def render_swift_s0_100grid_png(
    routes: List[RouteData],
    res32: List[Dict[str, Any]],
    res45: List[Dict[str, Any]],
    out_path: Path,
    tag_label: str = "PRODUCTION SWIFT S0 (CleanSellCarController.swift)",
):
    cell_w, cell_h = 200, 200
    cols, rows = 10, 10
    banner_h = 186
    img_w = cols * cell_w
    img_h = banner_h + rows * cell_h
    img = np.full((img_h, img_w, 3), (14, 17, 23), dtype=np.uint8)

    ok32 = sum(1 for r in res32 if r["survived"])
    ok45 = sum(1 for r in res45 if r["survived"])
    mean_cte = float(np.mean([r["meanCteM"] for r in res32]))
    p95_cte = float(np.percentile([r["maxCteM"] for r in res32], 95))
    max_cte = float(np.max([r["maxCteM"] for r in res32]))
    ps_max_cte = float(np.max([r["postSpawnMaxCteM"] for r in res32]))
    avg_mph = float(np.mean([r["avgMph"] for r in res32]))
    max_mph = float(np.max([r["maxMph"] for r in res32]))
    pk_slip = float(np.max([r["peakSlipDeg"] for r in res32]))
    brk_pct = float(np.mean([r["brakeActivePct"] for r in res32]))
    rev_routes = sum(1 for r in res32 if r["reverseTicks"] > 0)

    cv2.rectangle(img, (0, 0), (img_w, banner_h), (14, 20, 30), -1)
    cv2.putText(
        img,
        f"PS5AIStudio - {tag_label} | 100 RANDOM TRACKS (STRICT 1.0s VISIBILITY)",
        (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (220, 246, 255), 2, cv2.LINE_AA,
    )
    ok_col = (95, 250, 125) if ok32 == 100 else ((0, 215, 255) if ok32 >= 90 else (75, 95, 255))
    cv2.putText(
        img,
        f"STRICT  +-3.2m (1-Lane Instant-Death): {ok32:3d}/100 SURVIVED ({100-ok32:2d} DEAD)   |   PRIMARY +-4.5m (2-Lane): {ok45:3d}/100 SURVIVED",
        (22, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ok_col, 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"TELEMETRY (+-3.2m): MeanCTE={mean_cte:.2f}m | P95MaxCTE={p95_cte:.2f}m | WorstCTE={max_cte:.2f}m | PostSpawnMax={ps_max_cte:.2f}m",
        (22, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 232, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"DYNAMICS: Avg={avg_mph:.1f} MPH | Peak={max_mph:.1f} MPH | PeakSlip={pk_slip:.1f} deg | BrakeActive={brk_pct:.1f}% | FalseReverses={rev_routes}/100 routes",
        (22, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (205, 224, 238), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "DIRECT swiftc -O LINK: CleanSellCarController.step(...) | 60Hz RWD Kamm-Circle (240Hz sub) | 15Hz ZOH | 133ms FIFO | 0.60m quant | 1.5d arrow | d_vis=max(7m, v*1s)",
        (22, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 205, 225), 1, cv2.LINE_AA,
    )

    for i in range(100):
        rt = routes[i]
        r32 = res32[i]
        r_idx = i // cols
        c_idx = i % cols
        x0 = c_idx * cell_w
        y0 = banner_h + r_idx * cell_h

        cell = np.full((cell_h, cell_w, 3), (17, 21, 28), dtype=np.uint8)
        xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], cell_w, cell_h, pad_l=8, pad_r=8, pad_t=22, pad_b=18)

        left_32 = rt.pts + rt.normals * CORRIDOR_STRICT_M
        right_32 = rt.pts - rt.normals * CORRIDOR_STRICT_M
        l_px = np.array([xf(float(p[0]), float(p[1])) for p in left_32[::6]] + [xf(float(left_32[-1, 0]), float(left_32[-1, 1]))], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in right_32[::6]] + [xf(float(right_32[-1, 0]), float(right_32[-1, 1]))], dtype=np.int32)
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.pts[::6]] + [xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))], dtype=np.int32)
        cv2.polylines(cell, [c_px], False, (34, 39, 48), thickness=max(3, int(round(6.4 * sc))), lineType=cv2.LINE_AA)
        cv2.polylines(cell, [l_px], False, (58, 60, 150), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(cell, [r_px], False, (58, 60, 150), thickness=1, lineType=cv2.LINE_AA)

        tr = r32["trace"]
        if len(tr) > 1:
            t_pts = np.array([xf(p["x"], p["y"]) for p in tr], dtype=np.int32)
            t_col = (85, 248, 120) if r32["survived"] else (60, 75, 255)
            cv2.polylines(cell, [t_pts], False, t_col, thickness=2, lineType=cv2.LINE_AA)

        if (not r32["survived"]) and (r32["deathX"] is not None):
            dxp, dyp = xf(r32["deathX"], r32["deathY"])
            cv2.line(cell, (dxp - 6, dyp - 6), (dxp + 6, dyp + 6), (55, 70, 255), 2, cv2.LINE_AA)
            cv2.line(cell, (dxp - 6, dyp + 6), (dxp + 6, dyp - 6), (55, 70, 255), 2, cv2.LINE_AA)

        st_col = (85, 248, 120) if r32["survived"] else (65, 75, 255)
        st_tag = "OK" if r32["survived"] else "DEAD"
        cv2.putText(cell, f"{rt.label} {rt.archetype[:4]}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(cell, st_tag, (cell_w - 28 if r32["survived"] else cell_w - 40, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, st_col, 1, cv2.LINE_AA)

        cv2.putText(
            cell,
            f"Max:{r32['maxCteM']:.2f}m {r32['avgMph']:.0f}mph",
            (5, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 215, 180) if r32["survived"] else (150, 165, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            cell,
            f"{r32['peakSlipDeg']:.0f}d",
            (cell_w - 28, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (165, 190, 210), 1, cv2.LINE_AA,
        )

        border_c = (45, 82, 54) if r32["survived"] else (55, 55, 175)
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border_c, 1)
        img[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def _to_blind_frame(f: Dict[str, Any]) -> BlindSimFrame:
    return BlindSimFrame(
        t=f["t"], x=f["x"], y=f["y"], yaw=f["yaw"], vx=f["vx"], vy=f["vy"],
        speed=f["speed"], yaw_rate=f["yawRate"], steer_rad=f["steerRad"], cam_yaw=f["camYaw"],
        a_long=f["aLong"], slip_deg=f["slipDeg"], cte_m=f["cteM"], s_prog=f["sProg"],
        lx=f["lx"], r2=f["r2"], l2=f["l2"], v_target=0.0, d_vis_m=f["dVisM"], d_stop_m=f["dStopM"],
        kappa_tip=f["kappaTip"], tip_alert=f["tipAlert"],
    )


def render_swift_s0_proof_mp4(
    routes: List[RouteData],
    res32: List[Dict[str, Any]],
    showcase_ids: List[int],
    out_path: Path,
    tag_label: str = "PRODUCTION SWIFT S0 (CleanSellCarController.swift)",
):
    """Render 30fps H.264 2x2 montage MP4 showing Production Swift S0 conquering 4 hardest random tracks."""
    out_w, out_h = 1280, 720
    hdr_h = 62
    pane_w = out_w // 2
    pane_h = (out_h - hdr_h) // 2
    fps = 30
    hw_vis = CORRIDOR_STRICT_M

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    # Build 2x2 layout of the 4 selected hardest routes
    selected = []
    for rid in showcase_ids[:4]:
        rt = routes[rid]
        r32 = res32[rid]
        frs = [_to_blind_frame(f) for f in r32["frames"]]
        raw_frs = r32["frames"]
        xf, sc = make_transform(
            [rt.left_edge_45, rt.right_edge_45],
            pane_w, pane_h, pad_l=16, pad_r=16, pad_t=36, pad_b=64,
        )
        bg = np.full((pane_h, pane_w, 3), (12, 15, 20), dtype=np.uint8)
        left_32 = rt.pts + rt.normals * hw_vis
        right_32 = rt.pts - rt.normals * hw_vis
        l_px = np.array([xf(float(p[0]), float(p[1])) for p in left_32[::3]] + [xf(float(left_32[-1, 0]), float(left_32[-1, 1]))], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in right_32[::3]] + [xf(float(right_32[-1, 0]), float(right_32[-1, 1]))], dtype=np.int32)
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.pts[::3]] + [xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))], dtype=np.int32)
        _draw_dashed_polyline(bg, l_px, (52, 54, 118), thickness=1, dash_px=6.0, gap_px=6.0)
        _draw_dashed_polyline(bg, r_px, (52, 54, 118), thickness=1, dash_px=6.0, gap_px=6.0)
        _draw_dashed_polyline(bg, c_px, (68, 76, 90), thickness=1, dash_px=5.0, gap_px=8.0)

        # Start & Finish markers
        sx, sy = xf(float(rt.pts[0, 0]), float(rt.pts[0, 1]))
        ex, ey = xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))
        cv2.circle(bg, (sx, sy), 5, (235, 200, 60), -1, cv2.LINE_AA)
        cv2.circle(bg, (ex, ey), 7, (70, 240, 110), 2, cv2.LINE_AA)
        selected.append((rt, r32, frs, raw_frs, xf, sc, bg))

    ok32 = sum(1 for r in res32 if r["survived"])
    max_len = max((len(s[2]) for s in selected), default=1)
    # Dynamic playback speed so 4-track montage is a crisp ~22-24 seconds (~700 frames) + 2s hold at end
    step_f = max(3, int(math.ceil(max_len / (fps * 22.0))))
    play_indices = list(range(0, max_len, step_f)) + [max_len - 1] * (fps * 2)

    for fi in play_indices:
        frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        frame[0:hdr_h, :] = (14, 20, 30)
        cv2.putText(
            frame,
            f"{tag_label} | {ok32}/100 SURVIVED (+-3.2m) | 4 HARDEST TRACKS REPLAY ({step_f}x)",
            (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 246, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "DIRECT swiftc -O CleanSellCarController.swift | 60Hz RWD+Kamm | 15Hz ZOH | 133ms FIFO | Strict 1.0s Visibility Only | +-3.2m Instant-Death",
            (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (155, 205, 225), 1, cv2.LINE_AA,
        )

        for p_idx, (rt, r32, frs, raw_frs, xf, sc, bg) in enumerate(selected):
            canvas = bg.copy()
            k = min(fi, len(frs) - 1)
            fr = frs[k]
            car_done = (fi >= len(frs) - 1)
            car_dead = (not r32["survived"]) and car_done
            car_arrived = r32["survived"] and car_done

            # Driven trail
            if k > 1:
                pts_tr = np.array([xf(f.x, f.y) for f in frs[: k + 1 : 2]], dtype=np.int32)
                tr_col = (70, 235, 115) if r32["survived"] else (65, 85, 245)
                cv2.polylines(canvas, [pts_tr], False, tr_col, 2, cv2.LINE_AA)

            # Live 1.0s visibility overlay (cyan glowing strip + radar circle)
            draw_live_1sec_visibility_overlay(canvas, rt, fr, xf, sc, hw_vis)

            # Car body
            cx, cy = xf(fr.x, fr.y)
            car_col = (85, 245, 115) if r32["survived"] else (65, 90, 255)
            draw_car_body(
                canvas, cx, cy, fr.yaw,
                max(11.0, min(17.0, 4.8 * sc)),
                max(5.5, min(8.5, 2.3 * sc)),
                car_col, braking=(fr.l2 > 15),
            )
            if car_dead:
                cv2.line(canvas, (cx - 10, cy - 10), (cx + 10, cy + 10), (50, 65, 255), 3, cv2.LINE_AA)
                cv2.line(canvas, (cx - 10, cy + 10), (cx + 10, cy - 10), (50, 65, 255), 3, cv2.LINE_AA)

            # Mini follow-cam fog radar inset (top-right inside pane)
            draw_fog_radar_inset(
                canvas, rt, fr,
                pane_w - 152, 34, 144, 118,
                hw_vis, car_col, car_dead,
            )

            # Pane top bar
            cv2.rectangle(canvas, (0, 0), (pane_w, 28), (14, 18, 25), -1)
            st_str = "DEAD" if car_dead else ("ARRIVED" if car_arrived else "DRIVING")
            st_col = (65, 80, 255) if car_dead else ((90, 250, 120) if car_arrived else (95, 235, 255))
            cv2.putText(
                canvas,
                f"{rt.label} ({rt.archetype}, {rt.length_m:.0f}m) | t={fr.t:4.1f}s | {st_str}",
                (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, st_col, 1, cv2.LINE_AA,
            )

            # Pane footer HUD
            fy = pane_h - 56
            cv2.rectangle(canvas, (0, fy), (pane_w, pane_h), (11, 14, 20), -1)
            cv2.line(canvas, (0, fy), (pane_w, fy), (50, 62, 78), 1)
            mph = fr.speed * MPS_TO_MPH
            cte_col = (95, 245, 120) if abs(fr.cte_m) < 1.6 else ((0, 215, 255) if abs(fr.cte_m) < 2.6 else (65, 80, 255))
            cv2.putText(
                canvas,
                f"SPD:{fr.speed:4.1f}m/s ({mph:4.1f}MPH)  CTE:{fr.cte_m:+.2f}m  SLIP:{fr.slip_deg:+4.1f}d  d_vis:{fr.d_vis_m:4.1f}m d_stop:{fr.d_stop_m:4.1f}m",
                (10, fy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cte_col, 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"LX:{fr.lx:+6d}  R2:{fr.r2:3d}  L2:{fr.l2:3d}  Curv:{raw_frs[k]['curvDeg']:4.1f}d",
                (10, fy + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 210, 228), 1, cv2.LINE_AA,
            )
            draw_r2_l2_bar(canvas, pane_w - 190, fy + 32, 178, 14, fr.r2, fr.l2)
            cv2.rectangle(canvas, (0, 0), (pane_w - 1, pane_h - 1), (52, 64, 80), 1)

            row_i = p_idx // 2
            col_i = p_idx % 2
            y_pos = hdr_h + row_i * pane_h
            x_pos = col_i * pane_w
            frame[y_pos : y_pos + pane_h, x_pos : x_pos + pane_w] = canvas

        writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Summary Printer & CLI
# ---------------------------------------------------------------------------
def print_report(
    res32: List[Dict[str, Any]],
    res45: List[Dict[str, Any]],
    compile_sec: float,
    cached: bool,
    wall_sec: float,
    controller_path: Path,
    curv_mode: str,
):
    def summarize(tag: str, res: List[Dict[str, Any]]):
        ok = sum(1 for r in res if r["survived"])
        dead = sum(1 for r in res if r["status"] == "DEAD")
        timeout = sum(1 for r in res if r["status"] == "TIMEOUT")
        mean_cte = float(np.mean([r["meanCteM"] for r in res]))
        p95_cte = float(np.percentile([r["maxCteM"] for r in res], 95))
        max_cte = float(np.max([r["maxCteM"] for r in res]))
        ps_max = float(np.max([r["postSpawnMaxCteM"] for r in res]))
        ps_med = float(np.median([r["postSpawnMaxCteM"] for r in res]))
        avg_mph = float(np.mean([r["avgMph"] for r in res]))
        max_mph = float(np.max([r["maxMph"] for r in res]))
        pk_slip = float(np.max([r["peakSlipDeg"] for r in res]))
        brk_pct = float(np.mean([r["brakeActivePct"] for r in res]))
        rev_cnt = sum(1 for r in res if r["reverseTicks"] > 0)
        print(
            f"  {tag:<26} | Alive:{ok:3d}/100 (Dead:{dead:2d} TO:{timeout:2d}) | "
            f"MeanCTE:{mean_cte:.2f} P95Max:{p95_cte:.2f} Max:{max_cte:.2f}m | "
            f"PostSpawnMax:{ps_max:.2f}m (Med:{ps_med:.2f}m) | "
            f"Avg:{avg_mph:4.1f} Pk:{max_mph:4.1f}MPH | Slip:{pk_slip:4.1f}d Brk:{brk_pct:4.1f}% Rev:{rev_cnt}"
        )

    print("=" * 168)
    print(
        f"PS5AIStudio PRODUCTION-SWIFT-LINKED S0 100-Random-Track Verification "
        f"(Compile:{'CACHED' if cached else f'{compile_sec:.2f}s'} | 200 Swift Sims:{wall_sec:.2f}s | curvMode={curv_mode})"
    )
    print(f"Controller: {controller_path}")
    print("Physics: 60Hz RWD Kamm-Circle (240Hz sub) | 15Hz ZOH | 133.3ms (8f) FIFO | 0.60m quant | 1.5d arrow | Strict 1.0s Visibility Only")
    print("-" * 168)
    summarize("Swift S0 (+-3.2m Strict)", res32)
    summarize("Swift S0 (+-4.5m Primary)", res45)
    print("-" * 168)

    fails32 = [r for r in res32 if not r["survived"]]
    if fails32:
        print(f"  +-3.2m FAILURES ({len(fails32)}/100):")
        for f in fails32[:25]:
            print(
                f"    {f['label']} ({f['archetype']:<7}) {f['status']:<7} @{f['elapsedSec']:5.1f}s ({f['distRatio']*100:4.1f}%) | "
                f"v={f['deathSpeedMps']:4.1f}m/s slip={f['deathSlipDeg']:+5.1f}d CTE={f['deathCteM']:+5.2f}m | "
                f"LX={f['deathLx']:+6d} R2={f['deathR2']:3d} L2={f['deathL2']:3d} curv={f['deathCurvDeg']:4.1f}d hdg={f['deathHeadingDeg']:+5.1f}d | "
                f"revTicks={f['reverseTicks']} | {f['deathStatusZh']}"
            )
        if len(fails32) > 25:
            print(f"    ... and {len(fails32) - 25} more failures")
    else:
        print("  +-3.2m FAILURES (0/100): 100 / 100 (100.0%) PERFECT SURVIVAL WITH ZERO CRASHES & ZERO SPINOUTS!")

    # Top 5 tightest survivors (highest postSpawnMaxCteM)
    surv32 = sorted([r for r in res32 if r["survived"]], key=lambda x: x["postSpawnMaxCteM"], reverse=True)
    if surv32:
        print("  Tightest Survivors (+-3.2m, sorted by PostSpawnMaxCTE):")
        for s in surv32[:5]:
            print(
                f"    {s['label']} ({s['archetype']:<7}) PostSpawnMaxCTE={s['postSpawnMaxCteM']:.2f}m "
                f"MaxCTE={s['maxCteM']:.2f}m MeanCTE={s['meanCteM']:.2f}m PkSlip={s['peakSlipDeg']:.1f}d "
                f"Avg={s['avgMph']:.1f}MPH Pk={s['maxMph']:.1f}MPH Brk={s['brakeActivePct']:.1f}%"
            )
    print("=" * 168)


def main() -> int:
    parser = argparse.ArgumentParser(description="Production-Swift-Linked 100-Random-Track S0 Verification Suite")
    parser.add_argument("--controller", type=str, default=None, help="Optional alternate CleanSellCarController.swift path (e.g. /tmp test copy)")
    parser.add_argument("--curv-mode", choices=["kappa14", "raw_tip"], default="kappa14", help="Curvature degree mapping from 1.0s visible strip")
    parser.add_argument("--render", action="store_true", help="Render 10x10 PNG grid and 30fps H.264 proof MP4 into logs/tuning_proofs/")
    parser.add_argument("--tag", type=str, default="PRODUCTION SWIFT S0 (CleanSellCarController.swift)", help="Banner label for visual proof artifacts")
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore cached Swift binary and recompile")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to dump raw summary JSON")
    args = parser.parse_args()

    ctrl_override = Path(args.controller).resolve() if args.controller else None
    ctrl_display = ctrl_override if ctrl_override else (NATIVE / "CleanSellCarController.swift")

    routes = generate_100_routes(seed=20261220)

    # First pass (fast): run all 100 tracks on +-3.2m & +-4.5m to collect stats + grid traces
    # If --render, pick 4 hardest tracks (diverse archetypes: HAIRPIN, CITY_90, CHICANE, MIXED)
    if args.render:
        # Run stats pass first (takes ~0.2s in compiled Swift!) to pick the 4 hardest routes dynamically
        data0, comp_sec, cached = run_swift_s0_100_tracks(
            routes=routes,
            controller_override=ctrl_override,
            grid_stride=0,
            record_route_ids=[],
            record_stride=0,
            curv_mode=args.curv_mode,
            force_rebuild=args.force_rebuild,
        )
        r32_0 = data0["results32"]
        # Pick 1 hardest route from each of HAIRPIN, CITY_90, CHICANE, MIXED
        showcase_ids: List[int] = []
        for arch in ["HAIRPIN", "CITY_90", "CHICANE", "MIXED"]:
            cands = [r for r in r32_0 if r["archetype"] == arch]
            cands.sort(key=lambda x: (0 if not x["survived"] else 1, -x["postSpawnMaxCteM"]))
            if cands:
                showcase_ids.append(cands[0]["routeId"])
        data, _, _ = run_swift_s0_100_tracks(
            routes=routes,
            controller_override=ctrl_override,
            grid_stride=6,
            record_route_ids=showcase_ids,
            record_stride=2,
            curv_mode=args.curv_mode,
            force_rebuild=False,
        )
    else:
        showcase_ids = []
        data, comp_sec, cached = run_swift_s0_100_tracks(
            routes=routes,
            controller_override=ctrl_override,
            grid_stride=6,
            record_route_ids=[],
            record_stride=0,
            curv_mode=args.curv_mode,
            force_rebuild=args.force_rebuild,
        )

    res32 = data["results32"]
    res45 = data["results45"]
    print_report(res32, res45, comp_sec, cached, data["elapsedWallSec"], ctrl_display, args.curv_mode)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "ok32": sum(1 for r in res32 if r["survived"]),
            "ok45": sum(1 for r in res45 if r["survived"]),
            "results32": [{k: v for k, v in r.items() if k not in ("trace", "frames")} for r in res32],
            "results45": [{k: v for k, v in r.items() if k not in ("trace", "frames")} for r in res45],
        }, indent=2), encoding="utf-8")

    if args.render:
        t_ren = time.time()
        p_png = OUT_DIR / "sim_swift_s0_100tracks_grid.png"
        p_mp4 = OUT_DIR / "sim_swift_s0_100tracks_proof.mp4"
        render_swift_s0_100grid_png(routes, res32, res45, p_png, tag_label=args.tag)
        render_swift_s0_proof_mp4(routes, res32, showcase_ids, p_mp4, tag_label=args.tag)
        print(f"Rendered visual proof artifacts in {time.time() - t_ren:.2f}s:")
        print(f"  PNG (10x10 100-Route) : {p_png} ({p_png.stat().st_size / 1024:.1f} KB)")
        print(f"  MP4 (30fps H.264)     : {p_mp4} ({p_mp4.stat().st_size / (1024 * 1024):.2f} MB)")

    ok32 = sum(1 for r in res32 if r["survived"])
    return 0 if ok32 == 100 else 1


if __name__ == "__main__":
    sys.exit(main())
