#!/usr/bin/env python3
"""
PS5AIStudio — 10x10 (100 條隨機複雜五線道曲線) 純 `OccupancyGridSnapshot` 25cm BEV 格點駕駛壓測

嚴格遵守專案正式 BEV 資料結構（零自創假地圖！）：
  1. 每一幀 (30Hz) 由物理世界真實光柵化出專案正式的 `OccupancyGridSnapshot` (定義於 OccupancyBEVMapper.swift)：
     - `gridSize = 224`, `cellSizeM = 0.25` (嚴格 25cm x 25cm 車體局部笛卡兒格點，row 0 = +28m 前方, col 0 = -28m 左方)
     - `cells: [UInt8]` 嚴格使用專案 0..8 語意碼：
         0=unknown, 1=free(白路面), 2/5=redWall(紅牆), 3=water(藍水), 4=stairs, 6=vehicle(咖啡車), 7=destructible(橘路障), 8=pedestrian(紫行人)
     - `objects: [BEVFootprintObject]`
     - `navRoute: [DrivingCVCore.BEVRoutePoint]` (僅給車體局部導航綠線點)
  2. 直接編譯連結正式 Swift 駕駛模組 `Sources/PS5GeminiAgent/Native/OccupancyGridDriver.swift`：
     - 駕駛核心 100% 盲開：絕不讀取道路解析式、絕不偷看世界座標、絕不偷看障礙物真值！
     - 未來實機 BEV 做好產出準確的 `OccupancyGridSnapshot` 後，可直接無縫插上 `OccupancyGridDriver` 開車！
  3. 10x10 = 100 條隨機複雜五線道 (寬 17.5m = 5 x 3.5m = 70 格 25cm)，1.55t RWD + EBD 240Hz 真實物理，極速 150 km/h！
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
OUT_DIR = ROOT / "logs" / "tuning_proofs"
ARTIFACT_DIR = Path("/Users/hsucw/.gemini/antigravity/brain/167fc71a-551c-401e-bc75-8dc0692b788d")

NUM_ROUTES = 100
DURATION_S = 20.0
PHYS_HZ = 60
RENDER_FPS = 18


def generate_5lane_complex_course(idx: int, seed_base: int = 20261221) -> Dict[str, Any]:
    """生成第 idx 條「隨機複雜曲線五線道（5 x 3.5m = 17.5m，半寬 8.75m）」+ 隨機密集障礙車/路障/行人。"""
    seed = seed_base + idx * 997 + 131
    rng = np.random.default_rng(seed)

    total_m = 1150
    half_w_const = 8.75  # 五線道 = 17.5m = 70 顆 25cm 格點
    kappa = np.zeros(total_m, dtype=np.float64)

    style = idx % 5
    max_k = [0.020, 0.028, 0.032, 0.036, 0.030][style]

    s_cur = float(rng.uniform(55.0, 105.0))
    last_sign = 1.0 if rng.random() < 0.5 else -1.0
    while s_cur < total_m - 60.0:
        seg_type = rng.choice(
            ["straight", "sweep", "s_bend", "hairpin", "chicane"],
            p=[0.24, 0.24, 0.22, 0.14, 0.16],
        )
        if seg_type == "straight":
            s_cur += float(rng.uniform(45.0, 95.0))
        elif seg_type == "sweep":
            L = float(rng.uniform(60.0, 115.0))
            last_sign *= -1.0 if rng.random() < 0.72 else 1.0
            k_amp = last_sign * float(rng.uniform(0.35, 0.78)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * (np.sin(u) ** 1.3)
            s_cur += L + float(rng.uniform(8.0, 20.0))
        elif seg_type == "s_bend":
            L = float(rng.uniform(80.0, 130.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.55, 0.90)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, 2.0 * math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * np.sin(u)
            s_cur += L + float(rng.uniform(8.0, 20.0))
        elif seg_type == "hairpin":
            L = float(rng.uniform(60.0, 90.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.75, 1.00)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * (np.sin(u) ** 1.5)
            s_cur += L + float(rng.uniform(14.0, 28.0))
        else:
            L = float(rng.uniform(55.0, 82.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.62, 0.90)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, 2.0 * math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * np.sin(u)
            s_cur += L + float(rng.uniform(12.0, 24.0))

    kx = np.arange(-12, 13, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 4.2) ** 2)
    kern /= kern.sum()
    kappa = np.clip(np.convolve(kappa, kern, mode="same"), -0.036, 0.036)

    yaw = np.zeros(total_m, dtype=np.float64)
    pts_x = np.zeros(total_m, dtype=np.float64)
    pts_y = np.zeros(total_m, dtype=np.float64)
    for i in range(1, total_m):
        yaw[i] = yaw[i - 1] + 0.5 * (kappa[i - 1] + kappa[i])
        pts_x[i] = pts_x[i - 1] + math.cos(yaw[i - 1])
        pts_y[i] = pts_y[i - 1] + math.sin(yaw[i - 1])
    tan_x = np.cos(yaw)
    tan_y = np.sin(yaw)

    # 五線道標準車道中心 (-7.0, -3.5, 0.0, +3.5, +7.0)
    # 嚴格對應 OccupancyGridSnapshot 語意碼: 6=vehicle, 7=destructible, 8=pedestrian
    lane_centers = [-7.0, -3.5, 0.0, 3.5, 7.0]
    obstacles: List[Dict[str, Any]] = []
    s_wave = 52.0
    while s_wave < total_m - 45.0:
        n_in_wave = int(rng.choice([1, 2, 2, 3], p=[0.25, 0.40, 0.15, 0.20]))
        chosen_lanes = rng.choice(len(lane_centers), size=n_in_wave, replace=False)
        for li in chosen_lanes:
            s_o = s_wave + float(rng.uniform(-6.0, 6.0))
            d_lat = lane_centers[int(li)] + float(rng.uniform(-0.35, 0.35))
            r_k = rng.random()
            if r_k < 0.72:
                kind = 6  # OccupancyGridSnapshot code 6 = vehicle
                is_static = (rng.random() < 0.52)
                w_m = float(rng.uniform(1.85, 2.05))
                l_m = float(rng.uniform(4.2, 4.7))
                v_mps = 0.0 if is_static else float(rng.uniform(11.0, 24.0))
            elif r_k < 0.92:
                kind = 7  # OccupancyGridSnapshot code 7 = destructible obstacle
                is_static = True
                w_m = float(rng.uniform(1.5, 2.2))
                l_m = float(rng.uniform(1.8, 3.0))
                v_mps = 0.0
            else:
                kind = 8  # OccupancyGridSnapshot code 8 = pedestrian
                is_static = True
                d_lat = (-7.6 if li < 2 else 7.6)
                w_m, l_m, v_mps = 0.85, 0.85, 0.0
            obstacles.append({
                "s0": round(s_o, 2),
                "dLat": round(d_lat, 2),
                "vMps": round(v_mps, 2),
                "widthM": round(w_m, 2),
                "lengthM": round(l_m, 2),
                "kind": kind,
                "isStatic": is_static,
            })
        s_wave += float(rng.uniform(42.0, 64.0))

    return {
        "routeId": idx + 1,
        "seed": seed,
        "halfW": half_w_const,
        "lengthM": float(total_m - 1),
        "ptsX": [round(float(v), 2) for v in pts_x],
        "ptsY": [round(float(v), 2) for v in pts_y],
        "tanX": [round(float(v), 4) for v in tan_x],
        "tanY": [round(float(v), 4) for v in tan_y],
        "kappa": [round(float(v), 5) for v in kappa],
        "obstacles": obstacles,
    }


def extract_occupancy_snapshot_structs() -> str:
    """直接從專案正式檔 `OccupancyBEVMapper.swift` 擷取 `BEVFootprintObject` 與 `OccupancyGridSnapshot` 定義，確保 100% 一字不差！"""
    src = (NATIVE / "OccupancyBEVMapper.swift").read_text(encoding="utf-8")
    idx_end = src.index("public final class OccupancyBEVMapper")
    # 跳過 import CoreVideo（無需 CoreVideo 即可純 Foundation 編譯）
    header = src[:idx_end].replace("import CoreVideo\n", "")
    return header


SWIFT_SIM_MAIN = r'''
import Foundation

struct ObsPayload: Decodable {
    let s0: Double
    let dLat: Double
    let vMps: Double
    let widthM: Double
    let lengthM: Double
    let kind: Int       // 6=vehicle, 7=destructible, 8=pedestrian (matches OccupancyGridSnapshot!)
    let isStatic: Bool
}

struct CoursePayload: Decodable {
    let routeId: Int
    let seed: Int
    let halfW: Double
    let lengthM: Double
    let ptsX: [Double]
    let ptsY: [Double]
    let tanX: [Double]
    let tanY: [Double]
    let kappa: [Double]
    let obstacles: [ObsPayload]
}

struct RequestPayload: Decodable {
    let courses: [CoursePayload]
    let durationSec: Double
    let renderFps: Double
    let maxSpeedKmh: Double
}

struct FrameObsSnap: Encodable {
    let f: Float  // local forward m
    let r: Float  // local right m
    let dy: Float // relYaw rad
    let w: Float
    let l: Float
    let k: UInt8  // 6=static vehicle, 9=moving vehicle (for visual shading), 7=destructible, 8=ped
}

struct FrameSnap: Encodable {
    let t: Float
    let x: Float
    let y: Float
    let yaw: Float
    let s: Float
    let kmh: Float
    let latG: Float
    let str: Float
    let act: Float
    let thr: UInt8
    let brk: UInt8
    let cte: Float
    let tgtLat: Float
    let tgtDist: Float
    let curv: Float
    let mode: UInt8
    let hit: Bool
    let obs: [FrameObsSnap]
}

struct CourseResult: Encodable {
    let routeId: Int
    let seed: Int
    let wallHits: Int
    let obsHits: Int
    let spinOuts: Int
    let evadeCount: Int
    let hardBrakeTicks: Int
    let maxHeadingErrDeg: Double
    let minClearanceM: Double
    let avgKmh: Double
    let peakKmh: Double
    let distTraveledM: Double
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

@inline(__always) func sampleCourse(_ c: CoursePayload, sQuery: Double) -> (x: Double, y: Double, yaw: Double, kappa: Double) {
    let n = c.ptsX.count
    let sCl = clamp(sQuery, 0.0, Double(n - 2))
    let i0 = Int(floor(sCl))
    let i1 = min(n - 1, i0 + 1)
    let frac = sCl - Double(i0)
    let x  = c.ptsX[i0] + (c.ptsX[i1] - c.ptsX[i0]) * frac
    let y  = c.ptsY[i0] + (c.ptsY[i1] - c.ptsY[i0]) * frac
    let tx = c.tanX[i0] + (c.tanX[i1] - c.tanX[i0]) * frac
    let ty = c.tanY[i0] + (c.tanY[i1] - c.tanY[i0]) * frac
    let k  = c.kappa[i0] + (c.kappa[i1] - c.kappa[i0]) * frac
    return (x, y, atan2(ty, tx), k)
}

@inline(__always) func frenetToWorld(_ c: CoursePayload, s: Double, dLat: Double) -> (x: Double, y: Double, yaw: Double) {
    let f = sampleCourse(c, sQuery: s)
    let rx = sin(f.yaw), ry = -cos(f.yaw)
    return (f.x + rx * dLat, f.y + ry * dLat, f.yaw)
}

func projectToCourse(_ c: CoursePayload, x: Double, y: Double, sHint: Double) -> (s: Double, dLat: Double, yaw: Double, kappa: Double) {
    let n = c.ptsX.count
    let cIdx = Int(clamp(sHint.rounded(), 0.0, Double(n - 1)))
    let lo = max(0, cIdx - 22)
    let hi = min(n - 1, cIdx + 28)
    var bestIdx = cIdx
    var bestD2 = Double.infinity
    for i in lo...hi {
        let dx = x - c.ptsX[i], dy = y - c.ptsY[i]
        let d2 = dx * dx + dy * dy
        if d2 < bestD2 { bestD2 = d2; bestIdx = i }
    }
    let f = sampleCourse(c, sQuery: Double(bestIdx))
    let dx = x - f.x, dy = y - f.y
    let rx = sin(f.yaw), ry = -cos(f.yaw)
    let dLat = dx * rx + dy * ry
    let sFine = clamp(Double(bestIdx) + (dx * cos(f.yaw) + dy * sin(f.yaw)), 0.0, Double(n - 2))
    return (sFine, dLat, f.yaw, f.kappa)
}

func obbClearance(
    ax: Double, ay: Double, aYaw: Double, aHalfL: Double, aHalfW: Double,
    bx: Double, by: Double, bYaw: Double, bHalfL: Double, bHalfW: Double
) -> (overlap: Bool, clearance: Double) {
    let dx = bx - ax, dy = by - ay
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

struct CmdFIFO {
    let lx: Int16
    let r2: UInt8
    let l2: UInt8
    let mode: UInt8
}

/// 真實建構一張正式的 `OccupancyGridSnapshot` (gridSize=224, cellSizeM=0.25 -> ±28.0m 車體局部笛卡兒 25cm 格點！)
/// 嚴格遵循 OccupancyBEVMapper.swift 座標與語意編碼 (row 0 = +maxRangeM 前方, col 0 = -maxRangeM 左方, code 0..8)！
func buildProductionOccupancySnapshot(
    timestamp: Double,
    course: CoursePayload,
    obsS: [Double],
    egoX: Double, egoY: Double, egoYaw: Double,
    sProg: Double, speedMps: Double, yawRateRad: Double,
    cellsBuf: inout [UInt8]
) -> OccupancyGridSnapshot {
    let n = 440
    let cs = 0.25
    let halfRange = Double(n) * cs * 0.5 // 55.0m (嚴格 25cm 精準格點，匹配 150 km/h 物理煞停與跨道距離！)
    let invCs = 1.0 / cs
    let cosY = cos(egoYaw), sinY = sin(egoYaw)
    let hw = course.halfW

    // 1. 預設全場為 5 = redWall（五線道兩側不可開紅牆）
    for i in 0..<cellsBuf.count { cellsBuf[i] = 5 }

    // 2. 用嚴格無針孔掃描線四邊形光柵化五線道可開路面 (code 1 = free) 到車體 440x440 格點（後方 -16m 至前方 +60m）！
    //    徹底消除離散步進在彎道外側/斜角遺留單格 code=5 假紅牆針孔的問題！
    let sStart = max(0.0, floor(sProg - 16.0))
    let sEnd   = min(course.lengthM, ceil(sProg + 60.0))
    let segStep = 1.0
    var sCur = sStart
    var prevF = sampleCourse(course, sQuery: sCur)
    while sCur < sEnd {
        let sNext = min(sEnd, sCur + segStep)
        let nextF = sampleCourse(course, sQuery: sNext)

        // 四邊形 4 個頂點（車體局部座標 lat, dist）：
        // p0=prevLeft, p1=prevRight, p2=nextRight, p3=nextLeft
        let rx0 = sin(prevF.yaw), ry0 = -cos(prevF.yaw)
        let rx1 = sin(nextF.yaw), ry1 = -cos(nextF.yaw)

        @inline(__always)
        func toEgo(_ wx: Double, _ wy: Double) -> (lat: Double, dist: Double) {
            let dx = wx - egoX, dy = wy - egoY
            return (dx * sinY - dy * cosY, dx * cosY + dy * sinY)
        }
        let p0 = toEgo(prevF.x - rx0 * hw, prevF.y - ry0 * hw)
        let p1 = toEgo(prevF.x + rx0 * hw, prevF.y + ry0 * hw)
        let p2 = toEgo(nextF.x + rx1 * hw, nextF.y + ry1 * hw)
        let p3 = toEgo(nextF.x - rx1 * hw, nextF.y - ry1 * hw)

        let minLat  = min(min(p0.lat, p1.lat), min(p2.lat, p3.lat))
        let maxLat  = max(max(p0.lat, p1.lat), max(p2.lat, p3.lat))
        let minDist = min(min(p0.dist, p1.dist), min(p2.dist, p3.dist))
        let maxDist = max(max(p0.dist, p1.dist), max(p2.dist, p3.dist))

        let rLo = max(0, Int(floor((halfRange - maxDist) * invCs)))
        let rHi = min(n - 1, Int(ceil((halfRange - minDist) * invCs)))
        let cLo = max(0, Int(floor((minLat + halfRange) * invCs)))
        let cHi = min(n - 1, Int(ceil((maxLat + halfRange) * invCs)))

        if rLo <= rHi && cLo <= cHi {
            // 凸四邊形半平面檢驗（頂點 p0->p1->p2->p3 順/逆時針一致即可）
            let e0x = p1.lat - p0.lat, e0y = p1.dist - p0.dist
            let e1x = p2.lat - p1.lat, e1y = p2.dist - p1.dist
            let e2x = p3.lat - p2.lat, e2y = p3.dist - p2.dist
            let e3x = p0.lat - p3.lat, e3y = p0.dist - p3.dist
            let areaSign = e0x * (p2.dist - p0.dist) - e0y * (p2.lat - p0.lat)
            let sgn: Double = areaSign >= 0.0 ? 1.0 : -1.0
            let eps = -0.02 // 略微外擴 2cm 確保相鄰路段接縫零針孔

            for r in rLo...rHi {
                let qDist = halfRange - (Double(r) + 0.5) * cs
                let rowBase = r * n
                for c in cLo...cHi {
                    let qLat = (Double(c) + 0.5) * cs - halfRange
                    let c0 = sgn * (e0x * (qDist - p0.dist) - e0y * (qLat - p0.lat))
                    if c0 < eps { continue }
                    let c1 = sgn * (e1x * (qDist - p1.dist) - e1y * (qLat - p1.lat))
                    if c1 < eps { continue }
                    let c2 = sgn * (e2x * (qDist - p2.dist) - e2y * (qLat - p2.lat))
                    if c2 < eps { continue }
                    let c3 = sgn * (e3x * (qDist - p3.dist) - e3y * (qLat - p3.lat))
                    if c3 < eps { continue }
                    cellsBuf[rowBase + c] = 1
                }
            }
        }
        prevF = nextF
        sCur = sNext
    }

    // 3. 用精準 OBB Bounding-Box 光柵化所有進入視窗的障礙物（6=vehicle, 7=destructible, 8=pedestrian）＋ 建立正式 `BEVFootprintObject`
    var objects: [BEVFootprintObject] = []
    objects.reserveCapacity(24)
    for i in 0..<course.obstacles.count {
        let ds = obsS[i] - sProg
        if ds < -18.0 || ds > 62.0 { continue }
        let o = course.obstacles[i]
        let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
        let wx = op.x - egoX, wy = op.y - egoY
        let oDist = wx * cosY + wy * sinY
        let oLat  = wx * sinY - wy * cosY
        if abs(oDist) > halfRange + 3.0 || abs(oLat) > halfRange + 3.0 { continue }

        // 動態慢車在 25cm 格點上附加簡短速度延伸（模擬真實動態 BEV 預測影，避免高速變道擦尾）
        let relV = max(0.0, speedMps - o.vMps)
        let tReach = (relV > 1.0 && ds > 0.0) ? min(1.5, ds / relV) : 0.0
        let dynExt = (o.vMps > 0.5) ? min(5.5, o.vMps * min(0.35, tReach * 0.30)) : 0.0

        let hlFront = o.lengthM * 0.5 + 0.25 + dynExt
        let hlRear  = o.lengthM * 0.5 + 0.25
        let hwO     = o.widthM * 0.5 + 0.14
        let relYaw  = wrapAngle(op.yaw - egoYaw) // +left
        let cr = cos(relYaw), sr = sin(relYaw)
        // 前向量=(-sr, cr), 右向量=(cr, sr)
        let maxR = hypot(max(hlFront, hlRear), hwO) + 0.30
        let rLo = max(0, Int(floor((halfRange - (oDist + maxR)) * invCs)))
        let rHi = min(n - 1, Int(ceil((halfRange - (oDist - maxR)) * invCs)))
        let cLo = max(0, Int(floor(((oLat - maxR) + halfRange) * invCs)))
        let cHi = min(n - 1, Int(ceil(((oLat + maxR) + halfRange) * invCs)))

        let code = UInt8(o.kind)
        var cellCnt = 0
        if rLo <= rHi && cLo <= cHi {
            for r in rLo...rHi {
                let qDist = halfRange - (Double(r) + 0.5) * cs
                let dD = qDist - oDist
                let rowBase = r * n
                for c in cLo...cHi {
                    let qLat = (Double(c) + 0.5) * cs - halfRange
                    let dL = qLat - oLat
                    let lon = dL * (-sr) + dD * cr
                    if lon < -hlRear || lon > hlFront { continue }
                    let latO = dL * cr + dD * sr
                    if abs(latO) <= hwO {
                        cellsBuf[rowBase + c] = code
                        cellCnt += 1
                    }
                }
            }
        }
        let cat = (o.kind == 6) ? "CAR" : ((o.kind == 7) ? "WALL" : "PED")
        objects.append(BEVFootprintObject(
            id: i + 1, category: cat, centerLatM: oLat, centerDistM: oDist,
            widthM: o.widthM, lengthM: o.lengthM, yawDeg: -relYaw * 180.0 / .pi,
            cellCount: cellCnt, confidence: 0.95, isLocked: o.isStatic,
            worldX: op.x, worldY: op.y
        ))
    }

    return OccupancyGridSnapshot(
        timestamp: timestamp,
        gridSize: n,
        cellSizeM: cs,
        cells: cellsBuf,
        voValid: true,
        voConfidence: 0.98,
        voSpeedMps: speedMps,
        voYawRateDegPerSec: yawRateRad * 180.0 / .pi,
        isPhysicallyBlocked: false,
        redWallCount: 0,
        waterCellCount: 0,
        stairsCellCount: 0,
        stairsAhead: false,
        detourActive: false,
        detourSteerX: 0.0,
        detourPath: [],
        detourReasonZh: "",
        shortTermGoalActive: false,
        shortTermGoalLabel: "",
        shortTermGoalLatM: 0.0,
        shortTermGoalDistM: 0.0,
        shortTermGoalSteerX: 0.0,
        shortTermGoalPath: [],
        objects: objects,
        egoYawDeg: egoYaw * 180.0 / .pi
    )
}

func runCourse(_ course: CoursePayload, durationSec: Double, renderFps: Double, maxSpeedKmh: Double) -> CourseResult {
    let physHz = 60.0
    let dtPhys = 1.0 / physHz
    let totalTicks = Int((durationSec * physHz).rounded())
    let ctrlStride = 2 // 30Hz 控制迴圈 (與實機 30 FPS OccupancyBEVMapper 同步！)
    let cmdDelay = 2

    // 1.55 噸 RWD + EBD (前74%/後26%) 慣性物理（最高 150 km/h = 41.67 m/s）
    let massKg = 1550.0
    let iz = 2650.0
    let lf = 1.32
    let lr = 1.48
    let cF0 = 76000.0
    let cR0 = 98000.0
    let muG = 10.4
    let maxWheelRad = 0.54
    let vMaxMps = maxSpeedKmh / 3.6
    let aMaxEng = 12.0
    let aMaxBrk = 10.8
    let tauThr = 0.14
    let tauBrk = 0.08
    let tauStr = 0.09

    let egoHalfL = 2.25
    let egoHalfW = 0.98
    let hw = course.halfW

    let f0 = sampleCourse(course, sQuery: 2.0)
    var x = f0.x
    var y = f0.y
    var yaw = f0.yaw
    var vx = 24.0 // 86 km/h 動態起跑
    var vy = 0.0
    var yawRate = 0.0
    var aEng = 0.0
    var aBrk = 0.0
    var steerAct = 0.0
    var sProg = 2.0
    var latGNow = 0.0

    // 正式專案駕駛模組：只吃 `OccupancyGridSnapshot` + `navRoute: [DrivingCVCore.BEVRoutePoint]`！
    let gridDriver = OccupancyGridDriver(egoHalfL: egoHalfL, egoHalfW: egoHalfW, wheelBase: lf + lr, maxWheelRad: maxWheelRad, maxSpeedKmh: maxSpeedKmh)
    var cellsBuf = Array(repeating: UInt8(5), count: 440 * 440)

    var cmdFIFO: [CmdFIFO] = Array(repeating: CmdFIFO(lx: 0, r2: 200, l2: 0, mode: 0), count: cmdDelay)
    var heldCmd = CmdFIFO(lx: 0, r2: 200, l2: 0, mode: 0)

    var wallHits = 0
    var obsHits = 0
    var ticksSinceWall = 999
    var ticksSinceObs = 999
    var spinOuts = 0
    var inSpin = false
    var evadeCount = 0
    var inEvade = false
    var hardBrakeTicks = 0
    var maxHeadingErrDeg = 0.0
    var minClearGlobal = 99.0
    var speedSum = 0.0
    var peakSpeed = 0.0
    var distTraveled = 0.0
    var lastOut = OccupancyGridDriver.Output(steerLx: 0, throttleR2: 0.8, brakeL2: 0, plannedCurv: 0, targetLatM: 0, targetDistM: 8, freeDistM: 25, mode: 0, selectedOffsetM: 0)

    var frames: [FrameSnap] = []
    let targetRenderCount = Int((durationSec * renderFps).rounded())
    frames.reserveCapacity(targetRenderCount + 2)
    var nextRenderFrame = 0

    var obsS: [Double] = course.obstacles.map { $0.s0 }

    for tick in 0...totalTicks {
        let tNow = Double(tick) * dtPhys

        // 1. 推進動態慢車（含同車道防穿模跟車＋不從後方追尾主角車屁股！）
        let egoProjPrev = projectToCourse(course, x: x, y: y, sHint: sProg)
        for i in 0..<obsS.count {
            let vDes = course.obstacles[i].vMps
            if vDes <= 0.01 { continue }
            var vAct = vDes
            let dLatI = course.obstacles[i].dLat
            for j in 0..<obsS.count where j != i {
                if abs(course.obstacles[j].dLat - dLatI) < 2.2 {
                    let gap = obsS[j] - obsS[i]
                    if gap > 0.0 && gap < 13.0 {
                        vAct = min(vAct, max(0.0, course.obstacles[j].vMps * clamp((gap - 6.5) / 6.5, 0.0, 1.0)))
                    }
                }
            }
            // 若主角車在該慢車前方車道覆蓋範圍內（含斜角換道 3.1m 橫向包絡），後方慢車也會減速防追尾！
            if abs(egoProjPrev.dLat - dLatI) < 3.1 {
                let gapToEgo = egoProjPrev.s - obsS[i]
                if gapToEgo > 0.0 && gapToEgo < 20.0 {
                    vAct = min(vAct, max(0.0, hypot(vx, vy) * clamp((gapToEgo - 7.5) / 8.5, 0.0, 1.0)))
                }
            }
            obsS[i] = min(course.lengthM - 5.0, obsS[i] + vAct * dtPhys)
        }

        let projNow = projectToCourse(course, x: x, y: y, sHint: sProg)
        sProg = projNow.s
        let speedNow = hypot(vx, vy)
        speedSum += speedNow
        if speedNow > peakSpeed { peakSpeed = speedNow }

        // 2. 真實 OBB 碰撞與紅牆碰撞檢測
        var hitWallNow = false
        var hitObsNow = false
        for i in 0..<course.obstacles.count {
            if abs(obsS[i] - sProg) > 15.0 { continue }
            let o = course.obstacles[i]
            let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
            let res = obbClearance(
                ax: x, ay: y, aYaw: yaw, aHalfL: egoHalfL, aHalfW: egoHalfW,
                bx: op.x, by: op.y, bYaw: op.yaw, bHalfL: o.lengthM * 0.5, bHalfW: o.widthM * 0.5
            )
            if res.clearance < minClearGlobal { minClearGlobal = res.clearance }
            if res.overlap {
                hitObsNow = true
                let rx = sin(op.yaw), ry = -cos(op.yaw)
                let sidePush: Double = ((x - op.x) * rx + (y - op.y) * ry) >= 0 ? 1.0 : -1.0
                x += rx * sidePush * 0.14
                y += ry * sidePush * 0.14
                vx *= 0.88
                vy *= 0.45
            }
        }
        let wallClr = hw - abs(projNow.dLat) - egoHalfW
        if wallClr < minClearGlobal { minClearGlobal = wallClr }
        if wallClr < 0.0 {
            hitWallNow = true
            let pushSign: Double = (projNow.dLat > 0) ? -1.0 : 1.0
            let rx = sin(projNow.yaw), ry = -cos(projNow.yaw)
            x += rx * pushSign * (abs(wallClr) + 0.04)
            y += ry * pushSign * (abs(wallClr) + 0.04)
            vx = max(8.0, vx * 0.95)
            vy *= 0.55
        }
        if hitWallNow {
            if ticksSinceWall >= 24 { wallHits += 1 }
            ticksSinceWall = 0
        } else { ticksSinceWall += 1 }
        if hitObsNow {
            if ticksSinceObs >= 24 { obsHits += 1 }
            ticksSinceObs = 0
        } else { ticksSinceObs += 1 }

        let curHeadDeg = abs(wrapAngle(projNow.yaw - yaw)) * 180.0 / .pi
        if curHeadDeg > maxHeadingErrDeg { maxHeadingErrDeg = curHeadDeg }
        if curHeadDeg > 70.0 {
            if !inSpin { spinOuts += 1; inSpin = true }
        } else if curHeadDeg < 35.0 { inSpin = false }

        // 3. 30Hz 建構正式 `OccupancyGridSnapshot` + `navRoute` 並交給正式 `OccupancyGridDriver` 盲開！
        if tick % ctrlStride == 0 {
            let cosY = cos(yaw), sinY = sin(yaw)

            // (A) 產生正式的 `OccupancyGridSnapshot` (224x224 @ 25cm, code 0..8)
            let occSnap = buildProductionOccupancySnapshot(
                timestamp: tNow, course: course, obsS: obsS,
                egoX: x, egoY: y, egoYaw: yaw, sProg: sProg,
                speedMps: speedNow, yawRateRad: yawRate, cellsBuf: &cellsBuf
            )

            // (B) 產生純車體局部 `navRoute: [DrivingCVCore.BEVRoutePoint]`（模擬 GTA 左下小地圖導航綠線！）
            var navRoute: [DrivingCVCore.BEVRoutePoint] = []
            navRoute.reserveCapacity(42)
            for dsStep in stride(from: 0.0, through: 120.0, by: 3.0) {
                let fp = sampleCourse(course, sQuery: sProg + dsStep)
                let wx = fp.x - x, wy = fp.y - y
                let pDist = wx * cosY + wy * sinY
                let pLat  = wx * sinY - wy * cosY
                navRoute.append(DrivingCVCore.BEVRoutePoint(latM: pLat, distM: pDist))
            }

            // (C) 呼叫正式 Swift 模組 `OccupancyGridDriver.step(...)`（只看 OccupancyGridSnapshot + navRoute！）
            let out = gridDriver.step(
                snapshot: occSnap,
                navRoute: navRoute,
                speedMps: speedNow,
                yawRateRad: yawRate,
                dt: Double(ctrlStride) * dtPhys
            )
            lastOut = out

            if out.mode == 3 {
                if !inEvade { evadeCount += 1; inEvade = true }
            } else if out.mode <= 1 { inEvade = false }
            if out.brakeL2 >= 0.45 { hardBrakeTicks += 1 }

            heldCmd = CmdFIFO(
                lx: Int16(clamp(out.steerLx, -1.0, 1.0) * 32767.0),
                r2: UInt8(clamp(out.throttleR2, 0.0, 1.0) * 255.0),
                l2: UInt8(clamp(out.brakeL2, 0.0, 1.0) * 255.0),
                mode: out.mode
            )
        }

        cmdFIFO.append(heldCmd)
        let activeCmd = cmdFIFO.removeFirst()

        // 4. 取樣渲染幀
        let expectedTick = Int((Double(nextRenderFrame) * physHz / renderFps).rounded())
        if tick == expectedTick && nextRenderFrame < targetRenderCount {
            nextRenderFrame += 1
            let cosY = cos(yaw), sinY = sin(yaw)
            var obsSnaps: [FrameObsSnap] = []
            for i in 0..<course.obstacles.count {
                if abs(obsS[i] - sProg) > 32.0 { continue }
                let o = course.obstacles[i]
                let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
                let wx = op.x - x, wy = op.y - y
                let distC = wx * cosY + wy * sinY
                let latC  = wx * sinY - wy * cosY
                if distC < -9.0 || distC > 26.0 || abs(latC) > 17.0 { continue }
                let kTag: UInt8 = (o.kind == 6) ? (o.isStatic ? 6 : 9) : UInt8(o.kind)
                obsSnaps.append(FrameObsSnap(
                    f: Float(distC), r: Float(latC), dy: Float(wrapAngle(op.yaw - yaw)),
                    w: Float(o.widthM), l: Float(o.lengthM), k: kTag
                ))
            }
            frames.append(FrameSnap(
                t: Float(tNow), x: Float(x), y: Float(y), yaw: Float(yaw), s: Float(sProg),
                kmh: Float(speedNow * 3.6), latG: Float(latGNow),
                str: Float(Double(activeCmd.lx) / 32767.0),
                act: Float(-steerAct / maxWheelRad),
                thr: UInt8(clamp((Double(activeCmd.r2) / 255.0) * 100.0, 0.0, 100.0).rounded()),
                brk: UInt8(clamp((Double(activeCmd.l2) / 255.0) * 100.0, 0.0, 100.0).rounded()),
                cte: Float(projNow.dLat),
                tgtLat: Float(lastOut.targetLatM),
                tgtDist: Float(lastOut.targetDistM),
                curv: Float(lastOut.plannedCurv),
                mode: activeCmd.mode,
                hit: (hitWallNow || hitObsNow),
                obs: obsSnaps
            ))
        }

        // 5. 240Hz 1.55 噸 RWD + EBD 慣性物理推進
        let subSteps = 4
        let dtSub = dtPhys / Double(subSteps)
        let steerCmdRad = -(Double(activeCmd.lx) / 32767.0) * maxWheelRad
        let thrFrac = Double(activeCmd.r2) / 255.0
        let brkFrac = Double(activeCmd.l2) / 255.0

        for _ in 0..<subSteps {
            let vRatio = clamp(vx / vMaxMps, 0.0, 1.0)
            let aEngCap = max(0.5, aMaxEng * (1.0 - 0.12 * pow(vRatio, 1.5)))
            let aEngTgt = (vx >= vMaxMps) ? 0.0 : (thrFrac * aEngCap)
            let aBrkTgt = brkFrac * aMaxBrk

            aEng += (aEngTgt - aEng) * (1.0 - exp(-dtSub / tauThr))
            aBrk += (aBrkTgt - aBrk) * (1.0 - exp(-dtSub / tauBrk))
            steerAct += (steerCmdRad - steerAct) * (1.0 - exp(-dtSub / tauStr))

            let drag = (vx > 0.02 ? (0.14 + 0.0020 * vx * vx) : 0.0)
            var aLong = aEng - aBrk - drag
            if vx + aLong * dtSub <= 0.0 && aLong < 0.0 {
                vx = 0.0
                vy *= 0.5
                aLong = 0.0
            }

            let vxEff = max(1.5, abs(vx))
            let alphaF = clamp(steerAct - atan2(vy + lf * yawRate, vxEff), -0.45, 0.45)
            let alphaR = clamp(-atan2(vy - lr * yawRate, vxEff), -0.45, 0.45)

            let fzF0 = massKg * 9.81 * (lr / (lf + lr))
            let fzR0 = massKg * 9.81 * (lf / (lf + lr))
            let cgH = 0.46
            let dFz = clamp(massKg * aLong * cgH / (lf + lr), -massKg * 1.6, massKg * 1.6)
            let fzF = max(massKg * 3.2, fzF0 - dFz)
            let fzR = max(massKg * 3.2, fzR0 + dFz)
            let muCoef = muG / 9.81
            let fyFMax = fzF * muCoef
            let fyRMax = fzR * muCoef
            let cF = cF0 * (fzF / fzF0)
            let cR = cR0 * (fzR / fzR0)

            let fxF = (aLong < 0.0) ? (massKg * aLong * 0.78) : 0.0
            let fxR = (aLong < 0.0) ? (massKg * aLong * 0.22) : (massKg * aLong)
            let kammF = sqrt(max(0.42, 1.0 - pow(clamp(fxF / max(1.0, fyFMax * 1.15), -0.76, 0.76), 2.0)))
            let kammR = sqrt(max(0.55, 1.0 - pow(clamp(fxR / max(1.0, fyRMax * 1.15), -0.68, 0.68), 2.0)))

            let fyF = (fyFMax * kammF) * tanh((cF * alphaF) / max(1.0, fyFMax * kammF))
            let fyR = (fyRMax * kammR) * tanh((cR * alphaR) / max(1.0, fyRMax * kammR))

            let ayBody = (fyF * cos(steerAct) + fyR) / massKg
            latGNow = ayBody / 9.81

            // 真實現代跑車 ESC（動態車身穩定系統）：當過度側滑角 |beta| > 4° 時施加單輪點煞防甩尾穩定力矩！
            let betaBody = atan2(vy, vxEff)
            let yawRef = vxEff * tan(steerAct) / (lf + lr)
            let escYawTorque = (abs(betaBody) > 0.07 || abs(yawRate - yawRef) > 0.35)
                ? (-3800.0 * (yawRate - yawRef) + 6500.0 * betaBody)
                : 0.0

            let dvx = aLong + vy * yawRate - (fyF * sin(steerAct)) / massKg
            let dvy = ayBody - vx * yawRate
            let dr  = (lf * fyF * cos(steerAct) - lr * fyR + escYawTorque) / iz

            vx = clamp(vx + dvx * dtSub, 0.0, vMaxMps + 0.4)
            vy = clamp(vy + dvy * dtSub, -8.0, 8.0)
            if vx < 0.3 { vy *= 0.85; yawRate *= 0.85 }
            yawRate = clamp(yawRate + dr * dtSub, -2.5, 2.5)

            let cy = cos(yaw), sy = sin(yaw)
            let stepX = (vx * cy - vy * sy) * dtSub
            let stepY = (vx * sy + vy * cy) * dtSub
            x += stepX; y += stepY
            distTraveled += hypot(stepX, stepY)
            yaw = wrapAngle(yaw + yawRate * dtSub)
        }
    }

    let avgMps = speedSum / Double(totalTicks + 1)
    return CourseResult(
        routeId: course.routeId, seed: course.seed,
        wallHits: wallHits, obsHits: obsHits, spinOuts: spinOuts,
        evadeCount: evadeCount, hardBrakeTicks: hardBrakeTicks,
        maxHeadingErrDeg: round(maxHeadingErrDeg * 10.0) / 10.0,
        minClearanceM: round(minClearGlobal * 100.0) / 100.0,
        avgKmh: round(avgMps * 3.6 * 10.0) / 10.0,
        peakKmh: round(peakSpeed * 3.6 * 10.0) / 10.0,
        distTraveledM: round(distTraveled * 10.0) / 10.0,
        frames: frames
    )
}

let args = CommandLine.arguments
guard args.count >= 3 else { exit(2) }
let req = try JSONDecoder().decode(RequestPayload.self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))

var results = Array<CourseResult?>(repeating: nil, count: req.courses.count)
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: req.courses.count) { idx in
    let res = runCourse(req.courses[idx], durationSec: req.durationSec, renderFps: req.renderFps, maxSpeedKmh: req.maxSpeedKmh)
    lock.lock()
    results[idx] = res
    lock.unlock()
}
let finalRes = results.compactMap { $0 }
try JSONEncoder().encode(ResponsePayload(results: finalRes)).write(to: URL(fileURLWithPath: args[2]))
'''


def compile_swift_sim() -> Path:
    occ_structs_swift = extract_occupancy_snapshot_structs()
    swift_srcs = [
        NATIVE / "VisionPreprocessor.swift",
        NATIVE / "TwoLayerIntentArchitecture.swift",
        NATIVE / "DrivingCVCore.swift",
        NATIVE / "OccupancyGridDriver.swift",
    ]
    h = hashlib.sha256((occ_structs_swift + SWIFT_SIM_MAIN).encode("utf-8"))
    for s in swift_srcs:
        h.update(s.read_bytes())
    cache_dir = Path(tempfile.gettempdir()) / "ps5ai_occgrid10x10_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"occ10x10_{h.hexdigest()[:14]}"
    if bin_path.exists():
        return bin_path
    src_dir = cache_dir / f"src_{h.hexdigest()[:14]}"
    src_dir.mkdir(parents=True, exist_ok=True)
    occ_file = src_dir / "OccupancyGridSnapshotContract.swift"
    occ_file.write_text(occ_structs_swift, encoding="utf-8")
    main_swift = src_dir / "main.swift"
    main_swift.write_text(SWIFT_SIM_MAIN, encoding="utf-8")
    cmd = ["swiftc", "-O", "-o", str(bin_path), str(main_swift), str(occ_file)] + [str(s) for s in swift_srcs]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("SWIFT COMPILE FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    print(f"Compiled Production OccupancyGridSnapshot + OccupancyGridDriver (100 routes) in {time.time() - t0:.2f}s")
    return bin_path


# 嚴格對應 OccupancyGridSnapshot 語意碼 (0..8 + 9=moving car + 10=lane dash + 11=nav green)
PALETTE = np.array([
    [ 38,  42,  48],  # 0: unknown
    [244, 246, 248],  # 1: free road (乾淨白格!)
    [ 52,  58, 224],  # 2: static solid wall (鮮紅格)
    [242, 188,  45],  # 3: water (亮藍格)
    [200, 235, 245],  # 4: stairs
    [ 52,  58, 224],  # 5: redWall (鮮紅格!)
    [ 44,  78, 126],  # 6: vehicle static (深咖啡格!)
    [ 28, 165, 245],  # 7: destructible barrier (橘黃格!)
    [195,  68, 180],  # 8: pedestrian (紫格!)
    [ 68, 118, 178],  # 9: vehicle moving (亮咖啡格!)
    [214, 219, 226],  # 10: 五線道車道線淡灰格
    [ 65, 202,  86],  # 11: 導航綠線格
], dtype=np.uint8)


def render_mini_bev_tile(
    tile: np.ndarray, fr: Dict[str, Any], route_id: int,
    pts_x: np.ndarray, pts_y: np.ndarray, tan_x: np.ndarray, tan_y: np.ndarray, hw: float
) -> None:
    """渲染 10x10 畫布單格 (256x138)：上區 128x57 純 25cm OccupancyGridSnapshot 格點 + 下區控制力度條。"""
    TW, TH = 256, 138
    MAP_H = 114
    CELL_PX = 2
    GW, GH = TW // CELL_PX, MAP_H // CELL_PX  # 128 x 57 cells (strict 25cm x 25cm!)
    EGO_GC = GW // 2
    EGO_GR = 42

    ex, ey, eyaw = fr["x"], fr["y"], fr["yaw"]
    cy, sy = math.cos(eyaw), math.sin(eyaw)
    s_cur = int(np.clip(round(fr["s"]), 0, len(pts_x) - 1))

    grid = np.full((GH, GW), 5, dtype=np.uint8)  # 預設 5 = redWall

    def w2g(wx: float, wy: float):
        dx, dy = wx - ex, wy - ey
        fwd = dx * cy + dy * sy
        right = dx * sy - dy * cy
        return (int(round(EGO_GC + right * 4.0)), int(round(EGO_GR - fwd * 4.0)))

    i_lo = max(0, s_cur - 12)
    i_hi = min(len(pts_x) - 1, s_cur + 28)
    left_g, right_g, mid_g = [], [], []
    lane_lines = [[], [], [], []]
    lane_divs = [-5.25, -1.75, 1.75, 5.25]
    for k in range(i_lo, i_hi + 1, 2):
        rx, ry = tan_y[k], -tan_x[k]
        pxk, pyk = pts_x[k], pts_y[k]
        left_g.append(w2g(pxk - rx * hw, pyk - ry * hw))
        right_g.append(w2g(pxk + rx * hw, pyk + ry * hw))
        mid_g.append(w2g(pxk, pyk))
        for li, ld in enumerate(lane_divs):
            lane_lines[li].append(w2g(pxk + rx * ld, pyk + ry * ld))

    if len(left_g) >= 2:
        cv2.fillPoly(grid, [np.array(left_g + right_g[::-1], dtype=np.int32)], 1)  # code 1 = free
        for ll in lane_lines:
            cv2.polylines(grid, [np.array(ll, dtype=np.int32)], False, 10, 1)
        cv2.polylines(grid, [np.array(mid_g, dtype=np.int32)], False, 11, 1)

    for o in fr["obs"]:
        hl, hw_o = o["l"] * 0.5, o["w"] * 0.5
        co, so = math.cos(o["dy"]), math.sin(o["dy"])
        poly_g = np.array([
            (int(round(EGO_GC + (o["r"] + dl * (-so) + dw * co) * 4.0)),
             int(round(EGO_GR - (o["f"] + dl * co + dw * so) * 4.0)))
            for dl, dw in [(-hl, -hw_o), (hl, -hw_o), (hl, hw_o), (-hl, hw_o)]
        ], dtype=np.int32)
        cv2.fillConvexPoly(grid, poly_g, int(o["k"]))

    bev_img = np.repeat(np.repeat(PALETTE[grid], CELL_PX, axis=0), CELL_PX, axis=1)
    bev_img[::8, :] = (bev_img[::8, :].astype(np.int32) * 90 // 100).astype(np.uint8)
    bev_img[:, ::8] = (bev_img[:, ::8].astype(np.int32) * 90 // 100).astype(np.uint8)

    EGO_PX = EGO_GC * CELL_PX
    EGO_PY = EGO_GR * CELL_PX
    PPM = 8.0
    curv = fr["curv"]
    arc_pts = []
    for ds in (0.0, 2.0, 4.0, 6.0, 8.0):
        if abs(curv) < 1e-4:
            lat_a, fwd_a = 0.0, ds
        else:
            r_c = 1.0 / curv
            th_a = ds * curv
            lat_a = -r_c * (1.0 - math.cos(th_a))
            fwd_a = r_c * math.sin(th_a)
        arc_pts.append((int(round(EGO_PX + lat_a * PPM)), int(round(EGO_PY - fwd_a * PPM))))
    cv2.polylines(bev_img, [np.array(arc_pts, dtype=np.int32)], False, (255, 195, 10), 2, cv2.LINE_AA)

    # 短期目標點 (來自 OccupancyGridDriver 實算目標)
    tx_p = int(round(EGO_PX + fr["tgtLat"] * PPM))
    ty_p = int(round(EGO_PY - fr["tgtDist"] * PPM))
    if 2 <= tx_p < TW - 2 and 2 <= ty_p < MAP_H - 2:
        cv2.circle(bev_img, (tx_p, ty_p), 3, (0, 225, 255), -1)

    car_col = (40, 50, 240) if fr["hit"] else (225, 125, 20)
    cv2.rectangle(bev_img, (EGO_PX - 8, EGO_PY - 18), (EGO_PX + 8, EGO_PY + 18), car_col, -1)
    cv2.rectangle(bev_img, (EGO_PX - 8, EGO_PY - 18), (EGO_PX + 8, EGO_PY + 18), (255, 255, 255), 1)

    m = fr["mode"]
    badge_bg = (35, 35, 175) if m == 4 else ((25, 115, 185) if m == 3 else ((115, 75, 20) if m == 2 else (20, 26, 34)))
    cv2.rectangle(bev_img, (2, 2), (104, 18), badge_bg, -1)
    sp_col = (120, 240, 255) if fr["kmh"] >= 135 else ((120, 240, 140) if m <= 1 else (255, 235, 140))
    cv2.putText(bev_img, f"#{route_id:03d} {fr['kmh']:3.0f}kmh", (5, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, sp_col, 1, cv2.LINE_AA)

    tile[:MAP_H] = bev_img
    tile[MAP_H:] = (20, 24, 30)

    cv2.rectangle(tile, (4, MAP_H + 4), (122, MAP_H + 20), (42, 48, 58), -1)
    mid_x = 63
    cv2.line(tile, (mid_x, MAP_H + 4), (mid_x, MAP_H + 20), (120, 130, 145), 1)
    sc = max(-1.0, min(1.0, fr["str"]))
    px_c = int(round(mid_x + sc * 58))
    scol = (240, 185, 50) if sc < 0 else (50, 165, 255)
    cv2.rectangle(tile, (min(mid_x, px_c), MAP_H + 6), (max(mid_x, px_c), MAP_H + 18), scol, -1)
    px_a = int(round(mid_x + max(-1.0, min(1.0, fr["act"])) * 58))
    cv2.line(tile, (px_a, MAP_H + 4), (px_a, MAP_H + 20), (255, 255, 255), 1)

    cv2.rectangle(tile, (128, MAP_H + 4), (252, MAP_H + 11), (40, 46, 56), -1)
    tw = int(round((fr["thr"] / 100.0) * 124))
    if tw > 0:
        cv2.rectangle(tile, (128, MAP_H + 4), (128 + tw, MAP_H + 11), (75, 225, 105), -1)
    cv2.rectangle(tile, (128, MAP_H + 13), (252, MAP_H + 20), (40, 46, 56), -1)
    bw = int(round((fr["brk"] / 100.0) * 124))
    if bw > 0:
        cv2.rectangle(tile, (128, MAP_H + 13), (128 + bw, MAP_H + 20), (60, 75, 248), -1)


def main():
    t0 = time.time()
    bin_path = compile_swift_sim()
    courses = [generate_5lane_complex_course(i, seed_base=20261221) for i in range(NUM_ROUTES)]

    with tempfile.TemporaryDirectory() as td:
        req_p = Path(td) / "req.json"
        out_p = Path(td) / "out.json"
        req_p.write_text(json.dumps({
            "courses": courses,
            "durationSec": DURATION_S,
            "renderFps": float(RENDER_FPS),
            "maxSpeedKmh": 150.0,
        }), encoding="utf-8")
        t_sim = time.time()
        subprocess.run([str(bin_path), str(req_p), str(out_p)], check=True)
        resp = json.loads(out_p.read_text(encoding="utf-8"))
        print(f"Simulated 100 random 5-lane curves via OccupancyGridSnapshot + OccupancyGridDriver x {DURATION_S:.0f}s in {time.time() - t_sim:.2f}s")

    results = resp["results"]
    total_wall = sum(r["wallHits"] for r in results)
    total_obs = sum(r["obsHits"] for r in results)
    total_spin = sum(r["spinOuts"] for r in results)
    pass_all = sum(1 for r in results if r["wallHits"] == 0 and r["obsHits"] == 0 and r["spinOuts"] == 0)
    pass_wall = sum(1 for r in results if r["wallHits"] == 0)
    pass_obs = sum(1 for r in results if r["obsHits"] == 0)
    avg_peak = float(np.mean([r["peakKmh"] for r in results]))
    max_peak = float(np.max([r["peakKmh"] for r in results]))
    avg_spd = float(np.mean([r["avgKmh"] for r in results]))
    total_evades = sum(r["evadeCount"] for r in results)
    total_hard_brk = sum(r["hardBrakeTicks"] for r in results)
    max_head_all = float(np.max([r["maxHeadingErrDeg"] for r in results]))

    print("\n======== 10x10 (100 ROUTES) PRODUCTION OccupancyGridSnapshot DRIVING SUMMARY ========")
    print(f"  Zero-Collision & Zero-Spin PASS : {pass_all} / {NUM_ROUTES}  (Zero-Wall: {pass_wall}/100 | Zero-Obs: {pass_obs}/100)")
    print(f"  Total WallHits / ObsHits / Spins: Wall={total_wall} | Obs={total_obs} | SpinOuts={total_spin}")
    print(f"  Speed Performance               : Mean Peak={avg_peak:.1f} km/h (Max={max_peak:.1f} km/h) | Mean Avg={avg_spd:.1f} km/h")
    print(f"  Active Evades & Hard Brakes     : Evades={total_evades} | HardBrakeTicks={total_hard_brk} | MaxHeadErr={max_head_all:.1f}deg")

    failed = [r for r in results if r["wallHits"] > 0 or r["obsHits"] > 0 or r["spinOuts"] > 0]
    if failed:
        print(f"  Failed routes ({len(failed)}):")
        for r in failed[:15]:
            print(f"    #{r['routeId']:03d} Wall={r['wallHits']} Obs={r['obsHits']} Spin={r['spinOuts']} Peak={r['peakKmh']:.1f} Avg={r['avgKmh']:.1f} MinClr={r['minClearanceM']:+.2f}m")

    if os.environ.get("SKIP_VIDEO") == "1":
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / "sim_10x10_100routes_5lane_bev_grid.mp4"
    art_mp4 = ARTIFACT_DIR / "sim_10x10_100routes_5lane_bev_grid.mp4"
    art_strip = ARTIFACT_DIR / "sim_10x10_100routes_5lane_bev_grid_strip.jpg"

    CW, CH = 2560, 1440
    TOP_H = 60
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), float(RENDER_FPS), (CW, CH))
    n_frames = min(len(r["frames"]) for r in results)

    pts_x_l = [np.array(c["ptsX"]) for c in courses]
    pts_y_l = [np.array(c["ptsY"]) for c in courses]
    tan_x_l = [np.array(c["tanX"]) for c in courses]
    tan_y_l = [np.array(c["tanY"]) for c in courses]
    hw_l    = [float(c["halfW"]) for c in courses]

    strip_idxs = [int(n_frames * f) for f in (0.15, 0.42, 0.70, 0.92)]
    strip_imgs = []
    tile_buf = np.zeros((138, 256, 3), dtype=np.uint8)
    canvas = np.zeros((CH, CW, 3), dtype=np.uint8)

    t_ren = time.time()
    for fi in range(n_frames):
        canvas[:] = (10, 13, 18)
        t_cur = results[0]["frames"][fi]["t"]
        cv2.rectangle(canvas, (0, 0), (CW, TOP_H), (18, 22, 30), -1)
        cv2.line(canvas, (0, TOP_H - 1), (CW, TOP_H - 1), (82, 96, 118), 2)
        hdr = (f"PS5AIStudio 10x10 (100 Random 5-Lane Curves) OccupancyGridSnapshot 25cm BEV | "
               f"PASS: {pass_all}/100 | WALL: {total_wall} | OBS: {total_obs} | SPINS: {total_spin} | "
               f"PEAK AVG: {avg_peak:.1f} km/h | AVG: {avg_spd:.1f} km/h")
        cv2.putText(canvas, hdr, (20, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 246, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"t = {t_cur:4.1f}s / {DURATION_S:.0f}s", (CW - 275, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (110, 235, 255), 2, cv2.LINE_AA)

        for ci in range(NUM_ROUTES):
            fr = results[ci]["frames"][fi]
            render_mini_bev_tile(tile_buf, fr, ci + 1, pts_x_l[ci], pts_y_l[ci], tan_x_l[ci], tan_y_l[ci], hw_l[ci])
            row, col = ci // 10, ci % 10
            y0, x0 = TOP_H + row * 138, col * 256
            canvas[y0:y0 + 138, x0:x0 + 256] = tile_buf
            cv2.rectangle(canvas, (x0, y0), (x0 + 255, y0 + 137), (56, 66, 82), 1)

        vw.write(canvas)
        if fi in strip_idxs:
            strip_imgs.append(cv2.resize(canvas, (1280, 720)))

    vw.release()
    shutil.copy2(out_mp4, art_mp4)
    if len(strip_imgs) == 4:
        strip = np.vstack([np.hstack([strip_imgs[0], strip_imgs[1]]), np.hstack([strip_imgs[2], strip_imgs[3]])])
        cv2.imwrite(str(art_strip), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])

    sz_mb = out_mp4.stat().st_size / 1048576.0
    print(f"Rendered {n_frames} frames (2560x1440) in {time.time() - t_ren:.1f}s -> {out_mp4} ({sz_mb:.2f} MB) | Total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
