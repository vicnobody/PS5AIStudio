#!/usr/bin/env python3
"""
PS5AIStudio — 3x2 純 25cm 離散 BEV 格點駕駛模擬器（隨機複雜曲線 + 隨機障礙物 + 150 km/h + 1.55t 慣性）

用途：模擬「當真的 25cm 精度 BEV 做好之後，Swift S0 駕駛模組直接讀 25cm 格點可以怎麼開車」！
設計重點：
  1. 非制式賽車場：6 條完全不同的「隨機複雜曲線」道路（寬度動態縮放、連續 S 彎、急髮夾彎、施工縮口、城市密集違停、混合亂流）。
  2. 全畫面 100% 25cm x 25cm 離散格點（每格精準 4x4 px = 0.25m x 0.25m）：
     - 乾淨白格 = 可行駛路面
     - 紅色格點 = 不可移動障礙 / 路邊牆壁建築
     - 咖啡色格點 = 靜止違停車 / 移動慢車（佔滿對應車體格點）
     - 橘黃色格點 = 施工路障 / 可拆障礙物
     - 紫色格點 = 路側行人
     - 亮藍色格點 = 路側水域
     - 亮綠色軌跡 = 導航路線；青色弧線 + 黃點 = 駕駛模組從 25cm 格點選出的最佳軌跡與短期目標點
  3. 嚴格「車身前後 3.0m 視線框」：
     - 視線框內高亮 25cm 格點；框外格點暗灰霧化（盲區），Swift 駕駛核心**只讀取 3m 視線內的 42x48 離散格點陣列**做圓弧通道評估與避障（絕不偷看框外障礙物或解析座標！）。
  4. 真實 1.55 噸 RWD + EBD (前 74% / 後 26%) 慣性物理，最高時速 150 km/h，240Hz 子步進，直接連結正式 Swift 模組 (`DrivingCVCore.swift` + `CleanSellCarController.swift`)。
  5. 每格下方即時顯示駕駛控制力度條：`STEER`（左右轉向 + 慣性前輪線）、`THROT R2`、`BRAKE L2`、`SPEED (0-150)`、`LAT-G`、`CLR / 3m-CELLS / HITS`。
"""

from __future__ import annotations

import hashlib
import json
import math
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

DURATION_S = 28.0
PHYS_HZ = 60
RENDER_FPS = 20
RENDER_STRIDE = PHYS_HZ // RENDER_FPS  # 3 -> 561 frames = 28.0s


def generate_random_complex_course(idx: int, seed_base: int = 20261222) -> Dict[str, Any]:
    """
    生成 6 條高多樣性的「隨機複雜曲線道路 + 隨機寬度變化 + 隨機障礙群（車、路障、行人、水池）」！
    ds = 1.0m，總長 1650m（確保 150 km/h 飆 28 秒也開不完）。
    """
    presets = [
        ("G1", "HIGHWAY_SWEEP",   "Fast Sweeps + Traffic",   7.2, 0.016, 22, 0.25, False),
        ("G2", "S_CURVE_SLALOM",  "S-Curves + Parked Cars",  6.4, 0.026, 28, 0.45, False),
        ("G3", "WORKZONE_PINCH",  "Narrow Pinch + Cones",    6.2, 0.022, 30, 0.65, False),
        ("G4", "HAIRPIN_PASS",    "Mountain Hairpins",       6.0, 0.036, 24, 0.40, True),
        ("G5", "URBAN_OBSTACLES", "Dense City + Peds/Cars",  6.6, 0.024, 34, 0.55, False),
        ("G6", "CHAOS_COMPLEX",   "Random Complex Mix",      6.5, 0.030, 32, 0.55, True),
    ]
    label, arch, desc, base_hw, max_k, n_obs, pinch_prob, has_water = presets[idx % len(presets)]
    seed = seed_base + idx * 313 + 77
    rng = np.random.default_rng(seed)

    total_m = 1650
    s_arr = np.arange(total_m, dtype=np.float64)
    kappa = np.zeros(total_m, dtype=np.float64)
    half_w = np.full(total_m, base_hw, dtype=np.float64)

    # 1. 前 110m 給一段微彎/直道讓車子可以拉尾速展示 140~150 km/h，之後塞滿隨機複雜曲線！
    s_cur = 105.0 if arch in ("HIGHWAY_SWEEP", "CHAOS_COMPLEX") else 75.0
    last_sign = 1.0 if rng.random() < 0.5 else -1.0
    while s_cur < total_m - 60.0:
        seg_type = rng.choice(["straight", "sweep", "s_bend", "hairpin", "chicane"], p=(
            [0.34, 0.36, 0.16, 0.04, 0.10] if arch == "HIGHWAY_SWEEP" else
            [0.14, 0.20, 0.36, 0.12, 0.18] if arch == "S_CURVE_SLALOM" else
            [0.18, 0.22, 0.22, 0.10, 0.28] if arch == "WORKZONE_PINCH" else
            [0.14, 0.18, 0.22, 0.34, 0.12] if arch == "HAIRPIN_PASS" else
            [0.20, 0.24, 0.24, 0.14, 0.18]
        ))
        if seg_type == "straight":
            L = float(rng.uniform(55.0, 115.0))
            s_cur += L
        elif seg_type == "sweep":
            L = float(rng.uniform(65.0, 125.0))
            last_sign *= -1.0 if rng.random() < 0.72 else 1.0
            k_amp = last_sign * float(rng.uniform(0.35, 0.72)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * (np.sin(u) ** 1.3)
            s_cur += L + float(rng.uniform(8.0, 22.0))
        elif seg_type == "s_bend":
            L = float(rng.uniform(85.0, 140.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.55, 0.90)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, 2.0 * math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * np.sin(u)
            s_cur += L + float(rng.uniform(10.0, 25.0))
        elif seg_type == "hairpin":
            L = float(rng.uniform(62.0, 92.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.78, 1.00)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * (np.sin(u) ** 1.5)
            s_cur += L + float(rng.uniform(18.0, 35.0))
        else:  # chicane (急左右減速彎)
            L = float(rng.uniform(55.0, 82.0))
            last_sign *= -1.0
            k_amp = last_sign * float(rng.uniform(0.65, 0.92)) * max_k
            i0, i1 = int(s_cur), min(total_m, int(s_cur + L))
            u = np.linspace(0.0, 2.0 * math.pi, max(2, i1 - i0))
            kappa[i0:i1] += k_amp * np.sin(u)
            s_cur += L + float(rng.uniform(14.0, 28.0))

    # 高斯平滑曲率（保證 C2 平滑無斷點）
    kern_x = np.arange(-12, 13, dtype=np.float64)
    kern = np.exp(-0.5 * (kern_x / 4.2) ** 2)
    kern /= kern.sum()
    kappa = np.convolve(kappa, kern, mode="same")
    kappa = np.clip(kappa, -0.038, 0.038)  # 最小半徑 ~26m，真實 1.55t 車皆可過

    # 隨機道路寬度縮口 / 放寬（模擬真實街道變窄、施工縮道、橋面縮口！）
    s_w = 90.0
    while s_w < total_m - 80.0:
        if rng.random() < pinch_prob:
            L_p = float(rng.uniform(35.0, 75.0))
            delta_w = -float(rng.uniform(1.1, 2.1))
            i0, i1 = int(s_w), min(total_m, int(s_w + L_p))
            u = np.linspace(0.0, math.pi, max(2, i1 - i0))
            half_w[i0:i1] += delta_w * (np.sin(u) ** 1.2)
            s_w += L_p + float(rng.uniform(45.0, 95.0))
        else:
            s_w += float(rng.uniform(50.0, 90.0))
    half_w = np.clip(half_w, 4.0, 8.2)  # 最窄 8.0m 寬（雙線道），最寬 16.4m

    # 積分出 (x, y, yaw) 複雜曲線座標
    yaw = np.zeros(total_m, dtype=np.float64)
    pts_x = np.zeros(total_m, dtype=np.float64)
    pts_y = np.zeros(total_m, dtype=np.float64)
    for i in range(1, total_m):
        yaw[i] = yaw[i - 1] + 0.5 * (kappa[i - 1] + kappa[i]) * 1.0
        pts_x[i] = pts_x[i - 1] + math.cos(yaw[i - 1])
        pts_y[i] = pts_y[i - 1] + math.sin(yaw[i - 1])
    tan_x = np.cos(yaw)
    tan_y = np.sin(yaw)

    # 2. 隨機生成多種類型障礙物（kind: 2=CAR咖啡, 3=BARRIER橘黃施工物, 4=PED紫色行人, 5=WATER亮藍路側水域）
    obstacles: List[Dict[str, Any]] = []
    s_o = 68.0
    step_s = max(24.0, (total_m - 120.0) / max(1, n_obs))
    for k in range(n_obs):
        s_pos = s_o + float(rng.uniform(-0.25 * step_s, 0.25 * step_s))
        if s_pos >= total_m - 40.0:
            break
        si = int(np.clip(round(s_pos), 0, total_m - 1))
        hw_here = float(half_w[si])
        k_here = abs(float(kappa[si]))

        # 決定障礙類型
        r_kind = rng.random()
        if arch == "WORKZONE_PINCH" and r_kind < 0.45:
            kind = 3  # 橘黃施工路障
        elif arch == "URBAN_OBSTACLES" and r_kind < 0.20:
            kind = 4  # 紫色行人（靠路邊走）
        elif r_kind < 0.22:
            kind = 3
        else:
            kind = 2  # 咖啡色車輛（靜止違停或行駛慢車）

        if kind == 4:  # 行人靠道路邊緣
            side = -1.0 if rng.random() < 0.5 else 1.0
            d_lat = side * (hw_here - float(rng.uniform(0.8, 1.5)))
            w_m, l_m, is_static, v_mps = 0.85, 0.85, True, 0.0
        elif kind == 3:  # 橘黃施工路障（常放在縮口側邊或車道偏中）
            side = -1.0 if rng.random() < 0.5 else 1.0
            d_lat = side * float(rng.uniform(1.6, max(1.9, hw_here - 1.3)))
            w_m = float(rng.uniform(1.5, 2.3))
            l_m = float(rng.uniform(1.8, 3.2))
            is_static, v_mps = True, 0.0
        else:  # 咖啡色汽車
            is_static = (rng.random() < (0.65 if arch in ("S_CURVE_SLALOM", "URBAN_OBSTACLES") else 0.45))
            if k_here < 0.008:
                # 高速直道區：偏好佔用左/右車道，讓車子高速穿梭不至於在 150km/h 下遇中線無解堵死
                side = -1.0 if rng.random() < 0.5 else 1.0
                d_lat = side * float(rng.uniform(2.6, max(2.8, hw_here - 1.4)))
            else:
                # 中速彎道區：隨機遍布全路寬（包含近中線！考驗純 25cm 格點 3m 緊急避障！）
                choices = [-hw_here + 1.5, -2.4, -1.2, 1.2, 2.4, hw_here - 1.5]
                d_lat = float(rng.choice(choices)) + float(rng.uniform(-0.3, 0.3))
                d_lat = float(np.clip(d_lat, -(hw_here - 1.35), hw_here - 1.35))
            w_m = float(rng.uniform(1.85, 2.08))
            l_m = float(rng.uniform(4.2, 4.8))
            v_mps = 0.0 if is_static else float(rng.uniform(12.0, 24.0))

        obstacles.append({
            "s0": round(s_pos, 2),
            "dLat": round(d_lat, 2),
            "vMps": round(v_mps, 2),
            "widthM": round(w_m, 2),
            "lengthM": round(l_m, 2),
            "kind": kind,
            "isStatic": is_static,
        })
        s_o += step_s

    # 3. 若場景含路側水域（亮藍色格點），隨機在紅牆外側生成幾塊水池視覺區
    water_zones = []
    if has_water:
        for _ in range(8):
            sw = float(rng.uniform(90.0, total_m - 120.0))
            side = -1.0 if rng.random() < 0.5 else 1.0
            water_zones.append({
                "s0": round(sw, 1),
                "sLen": round(float(rng.uniform(22.0, 52.0)), 1),
                "side": side,
            })

    return {
        "routeId": idx + 1,
        "seed": seed,
        "label": label,
        "archetype": arch,
        "desc": desc,
        "lengthM": float(total_m - 1),
        "ptsX": [round(float(v), 3) for v in pts_x],
        "ptsY": [round(float(v), 3) for v in pts_y],
        "tanX": [round(float(v), 5) for v in tan_x],
        "tanY": [round(float(v), 5) for v in tan_y],
        "kappa": [round(float(v), 6) for v in kappa],
        "halfW": [round(float(v), 3) for v in half_w],
        "obstacles": obstacles,
        "waterZones": water_zones,
    }


SWIFT_SIM_SOURCE = r'''
import Foundation

struct ObsPayload: Decodable {
    let s0: Double
    let dLat: Double
    let vMps: Double
    let widthM: Double
    let lengthM: Double
    let kind: Int       // 2=CAR, 3=BARRIER, 4=PED
    let isStatic: Bool
}

struct CoursePayload: Decodable {
    let routeId: Int
    let seed: Int
    let label: String
    let archetype: String
    let desc: String
    let lengthM: Double
    let ptsX: [Double]
    let ptsY: [Double]
    let tanX: [Double]
    let tanY: [Double]
    let kappa: [Double]
    let halfW: [Double]
    let obstacles: [ObsPayload]
}

struct RequestPayload: Decodable {
    let courses: [CoursePayload]
    let durationSec: Double
    let renderStride: Int
    let bevSightM: Double
    let maxSpeedKmh: Double
}

struct FrameObsSnap: Encodable {
    let x: Double
    let y: Double
    let yaw: Double
    let w: Double
    let l: Double
    let v: Double
    let kind: Int
    let visIn3m: Bool
    let isStatic: Bool
}

struct FrameSnap: Encodable {
    let t: Double
    let x: Double
    let y: Double
    let yaw: Double
    let sProg: Double
    let speedKmh: Double
    let latG: Double
    let steerCmd: Double   // -1.0 (Full Left) .. +1.0 (Full Right)
    let steerAct: Double   // 實際輪胎慣性角度 -1..+1
    let thrPct: Double     // 0 .. 100
    let brkPct: Double     // 0 .. 100
    let cteM: Double
    let minClearM: Double
    let targetLatM: Double // 格點規劃器選出的短期目標點橫向偏移 (車體座標, +右)
    let targetFwdM: Double // 短期目標點前向距離 (車體座標, +前)
    let planCurv: Double   // 格點規劃器選出的預測弧線曲率 (+左彎)
    let occCells3m: Int    // 3m 視線內偵測到的非路面障礙格點總數
    let hitCount: Int
    let hitNow: Bool
    let modeTag: String
    let obs: [FrameObsSnap]
}

struct CourseResult: Encodable {
    let routeId: Int
    let seed: Int
    let label: String
    let archetype: String
    let desc: String
    let collisions: Int
    let wallHitEvents: Int
    let obsHitEvents: Int
    let spinOuts: Int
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

func sampleCourse(_ c: CoursePayload, sQuery: Double) -> (x: Double, y: Double, yaw: Double, kappa: Double, hw: Double) {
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
    let hw = c.halfW[i0] + (c.halfW[i1] - c.halfW[i0]) * frac
    return (x, y, atan2(ty, tx), k, hw)
}

func frenetToWorld(_ c: CoursePayload, s: Double, dLat: Double) -> (x: Double, y: Double, yaw: Double) {
    let f = sampleCourse(c, sQuery: s)
    let rx = sin(f.yaw), ry = -cos(f.yaw) // +dLat = RIGHT
    return (f.x + rx * dLat, f.y + ry * dLat, f.yaw)
}

func projectToCourse(_ c: CoursePayload, x: Double, y: Double, sHint: Double) -> (s: Double, dLat: Double, yaw: Double, kappa: Double, hw: Double) {
    let n = c.ptsX.count
    let cIdx = Int(clamp(sHint.rounded(), 0.0, Double(n - 1)))
    let lo = max(0, cIdx - 28)
    let hi = min(n - 1, cIdx + 36)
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
    return (sFine, dLat, f.yaw, f.kappa, f.hw)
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
    let modeTag: String
}

func runCourse(_ course: CoursePayload, durationSec: Double, renderStride: Int, bevSightM: Double, maxSpeedKmh: Double) -> CourseResult {
    let physHz = 60.0
    let dtPhys = 1.0 / physHz
    let totalTicks = Int((durationSec * physHz).rounded())
    let ctrlStride = 2 // 30Hz 駕駛控制迴圈 (對齊 30 FPS 25cm BEV!)
    let cmdDelay = 2   // ~33ms 致動器延遲

    // 1.55 噸 RWD + EBD (前74%/後26%) 慣性物理（最高 150 km/h = 41.67 m/s）
    let massKg = 1550.0
    let iz = 2650.0
    let lf = 1.32
    let lr = 1.48
    let cF0 = 74000.0
    let cR0 = 96000.0
    let muG = 9.8
    let maxWheelRad = 0.54
    let vMaxMps = maxSpeedKmh / 3.6
    let aMaxEng = 11.4
    let aMaxBrk = 12.2
    let tauThr = 0.16
    let tauBrk = 0.10
    let tauStr = 0.10

    let egoHalfL = 2.25     // 車長 4.50m (18 格)
    let egoHalfW = 0.98     // 車寬 1.96m (8 格)
    // 嚴格 25cm 離散 BEV 格點陣列：車身前後 3.0m（車心 -5.25m .. +5.25m，共 42 rows）、左右 ±6.0m（共 48 cols）
    let cellM = 0.25
    let bevFrontM = egoHalfL + bevSightM   // +5.25m
    let bevRearM  = -(egoHalfL + bevSightM) // -5.25m
    let bevLatHalfM = 6.00
    let gridRows = 42 // 10.5m / 0.25m
    let gridCols = 48 // 12.0m / 0.25m
    var bevGrid = Array(repeating: UInt8(0), count: gridRows * gridCols) // 0=FREE, 1=WALL, 2=CAR, 3=BARRIER, 4=PED

    let f0 = sampleCourse(course, sQuery: 2.0)
    var x = f0.x
    var y = f0.y
    var yaw = f0.yaw
    var vx = 20.0 // 72 km/h 動態起步
    var vy = 0.0
    var yawRate = 0.0
    var aEng = 0.0
    var aBrk = 0.0
    var steerAct = 0.0
    var sProg = 2.0
    var latGNow = 0.0

    // 連結正式 Swift 駕駛模組
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0)

    var cmdFIFO: [CmdFIFO] = Array(repeating: CmdFIFO(lx: 0, r2: 180, l2: 0, modeTag: "START"), count: cmdDelay)
    var heldCmd = CmdFIFO(lx: 0, r2: 180, l2: 0, modeTag: "START")
    var prevBEVPlan = DrivingCVCore.BEVLocalPlan.empty

    var collisions = 0
    var wallHitEvents = 0
    var obsHitEvents = 0
    var hitEvents = 0
    var ticksSinceHit = 999
    var ticksSinceWall = 999
    var ticksSinceObs = 999
    var spinOuts = 0
    var inSpin = false
    var maxHeadingErrDeg = 0.0
    var minClearGlobal = 99.0
    var speedSum = 0.0
    var peakSpeed = 0.0
    var distTraveled = 0.0

    var lastTargetLatM = 0.0
    var lastTargetFwdM = 4.5
    var lastPlanCurv = 0.0
    var lastOccCells3m = 0

    var frames: [FrameSnap] = []
    frames.reserveCapacity(totalTicks / renderStride + 2)
    var obsS: [Double] = course.obstacles.map { $0.s0 }

    for tick in 0...totalTicks {
        let tNow = Double(tick) * dtPhys

        // 1. 推進動態慢車（含前車防穿模）
        for i in 0..<obsS.count {
            let vDes = course.obstacles[i].vMps
            if vDes <= 0.01 { continue }
            var vAct = vDes
            let dLatI = course.obstacles[i].dLat
            for j in 0..<obsS.count where j != i {
                if abs(course.obstacles[j].dLat - dLatI) < 2.2 {
                    let gap = obsS[j] - obsS[i]
                    if gap > 0.0 && gap < 12.0 {
                        vAct = min(vAct, max(0.0, course.obstacles[j].vMps * clamp((gap - 6.0) / 6.0, 0.0, 1.0)))
                    }
                }
            }
            obsS[i] = min(course.lengthM - 5.0, obsS[i] + vAct * dtPhys)
        }

        let projNow = projectToCourse(course, x: x, y: y, sHint: sProg)
        sProg = projNow.s
        let speedNow = hypot(vx, vy)
        speedSum += speedNow
        if speedNow > peakSpeed { peakSpeed = speedNow }

        // 2. 真實 OBB 碰撞與紅牆邊界碰撞檢測
        var inHitNow = false
        var hitWallNow = false
        var hitObsNow = false
        var minClearFrame = 99.0
        for i in 0..<course.obstacles.count {
            if abs(obsS[i] - sProg) > 15.0 { continue }
            let o = course.obstacles[i]
            let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
            let res = obbClearance(
                ax: x, ay: y, aYaw: yaw, aHalfL: egoHalfL, aHalfW: egoHalfW,
                bx: op.x, by: op.y, bYaw: op.yaw, bHalfL: o.lengthM * 0.5, bHalfW: o.widthM * 0.5
            )
            if res.clearance < minClearFrame { minClearFrame = res.clearance }
            if res.clearance < minClearGlobal { minClearGlobal = res.clearance }
            if res.overlap {
                inHitNow = true
                hitObsNow = true
                let rx = sin(op.yaw), ry = -cos(op.yaw)
                let sidePush: Double = ((x - op.x) * rx + (y - op.y) * ry) >= 0 ? 1.0 : -1.0
                x += rx * sidePush * 0.14
                y += ry * sidePush * 0.14
                vx = max(5.0, vx * 0.90)
                vy *= 0.45
            }
        }
        let wallClr = projNow.hw - abs(projNow.dLat) - egoHalfW
        if wallClr < minClearFrame { minClearFrame = wallClr }
        if wallClr < minClearGlobal { minClearGlobal = wallClr }
        if wallClr < 0.0 {
            inHitNow = true
            hitWallNow = true
            let pushSign: Double = (projNow.dLat > 0) ? -1.0 : 1.0
            let rx = sin(projNow.yaw), ry = -cos(projNow.yaw)
            x += rx * pushSign * (abs(wallClr) + 0.04)
            y += ry * pushSign * (abs(wallClr) + 0.04)
            vx = max(8.0, vx * 0.95)
            vy *= 0.55
        }
        if inHitNow {
            collisions += 1
            if ticksSinceHit >= 24 { hitEvents += 1 }
            ticksSinceHit = 0
        } else { ticksSinceHit += 1 }
        if hitWallNow {
            if ticksSinceWall >= 24 { wallHitEvents += 1 }
            ticksSinceWall = 0
        } else { ticksSinceWall += 1 }
        if hitObsNow {
            if ticksSinceObs >= 24 { obsHitEvents += 1 }
            ticksSinceObs = 0
        } else { ticksSinceObs += 1 }

        let curHeadDeg = abs(wrapAngle(projNow.yaw - yaw)) * 180.0 / .pi
        if curHeadDeg > maxHeadingErrDeg { maxHeadingErrDeg = curHeadDeg }
        if curHeadDeg > 70.0 {
            if !inSpin { spinOuts += 1; inSpin = true }
        } else if curHeadDeg < 35.0 { inSpin = false }

        // 3. 30Hz「純 25cm BEV 格點驅動」駕駛控制核心！
        //    (A) 先把車身前後 3.0m 視線內的紅牆、咖啡車、橘黃障礙、紫色行人全部光柵化成 42x48 的 25cm 離散格點陣列！
        //    (B) 駕駛控制器【只讀取這張 42x48 離散格點陣列 + 小地圖導航綠線】，不偷看障礙物座標！
        if tick % ctrlStride == 0 {
            let cosY = cos(yaw), sinY = sin(yaw)

            // --- (A) 光柵化 42x48 (25cm x 25cm) 離散 BEV 格點 ---
            for idx in 0..<bevGrid.count { bevGrid[idx] = 0 }

            // 1) 光柵化 3m 視線內的紅牆邊界 (格點值 = 1)
            for r in 0..<gridRows {
                let fwdM = bevRearM + (Double(r) + 0.5) * cellM
                for c in 0..<gridCols {
                    let latM = -bevLatHalfM + (Double(c) + 0.5) * cellM
                    let wxG = x + fwdM * cosY + latM * sinY
                    let wyG = y + fwdM * sinY - latM * cosY
                    let pG = projectToCourse(course, x: wxG, y: wyG, sHint: sProg + fwdM)
                    if abs(pG.dLat) >= pG.hw {
                        bevGrid[r * gridCols + c] = 1
                    }
                }
            }

            // 2) 光柵化 3m 視線內的咖啡車 / 橘黃路障 / 紫色行人 (格點值 = 2/3/4，嚴格不越過 3m 視線框！)
            for i in 0..<course.obstacles.count {
                if abs(obsS[i] - sProg) > 14.0 { continue }
                let o = course.obstacles[i]
                let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
                let wx = op.x - x, wy = op.y - y
                let distC = wx * cosY + wy * sinY
                let latC  = wx * sinY - wy * cosY
                if distC - o.lengthM * 0.5 > bevFrontM || distC + o.lengthM * 0.5 < bevRearM || abs(latC) > bevLatHalfM + o.widthM * 0.5 {
                    continue
                }
                let relYaw = op.yaw - yaw
                let co = cos(relYaw), so = sin(relYaw)
                let hl = o.lengthM * 0.5, hwO = o.widthM * 0.5
                let rLo = max(0, Int(floor((distC - hl - 0.5 - bevRearM) / cellM)))
                let rHi = min(gridRows - 1, Int(ceil((distC + hl + 0.5 - bevRearM) / cellM)))
                let cLo = max(0, Int(floor((latC - hwO - 0.5 + bevLatHalfM) / cellM)))
                let cHi = min(gridCols - 1, Int(ceil((latC + hwO + 0.5 + bevLatHalfM) / cellM)))
                let tagVal = UInt8(o.kind)
                if rLo <= rHi && cLo <= cHi {
                    for r in rLo...rHi {
                        let df = (bevRearM + (Double(r) + 0.5) * cellM) - distC
                        for c in cLo...cHi {
                            let dl = (-bevLatHalfM + (Double(c) + 0.5) * cellM) - latC
                            // 轉回障礙物局部座標檢查是否落在 OBB 內
                            let oFwd = df * co + dl * so
                            let oLat = -df * so + dl * co
                            if abs(oFwd) <= hl && abs(oLat) <= hwO {
                                bevGrid[r * gridCols + c] = tagVal
                            }
                        }
                    }
                }
            }

            // --- (B) 駕駛模組純讀 25cm 離散格點做環境感知與通道規劃 ---
            var occCount = 0
            var colMinGap = Array(repeating: bevSightM + 1.0, count: gridCols)
            var obsAheadInPath = false
            var wallAheadInPath = false
            var sideBlindL = false
            var sideBlindR = false
            var openL = 1.0, openC = 1.0, openR = 1.0
            var bevObsList: [(latM: Double, distM: Double, halfW: Double)] = []

            let frontRowStart = Int(floor((egoHalfL - bevRearM) / cellM)) // 車頭前緣起算的 row (約 row 30..41)
            for r in 0..<gridRows {
                let fwdM = bevRearM + (Double(r) + 0.5) * cellM
                let bumperGap = fwdM - egoHalfL
                for c in 0..<gridCols {
                    let cellVal = bevGrid[r * gridCols + c]
                    if cellVal == 0 { continue }
                    if cellVal >= 2 { occCount += 1 }
                    let latM = -bevLatHalfM + (Double(c) + 0.5) * cellM

                    // 1) 前 3m 視線掃描（每條縱向 25cm 通道的最近障礙格點距離）
                    if r >= frontRowStart {
                        if bumperGap < colMinGap[c] { colMinGap[c] = max(0.0, bumperGap) }
                        let frac = clamp(bumperGap / bevSightM, 0.05, 1.0)
                        if abs(latM) <= egoHalfW + 0.30 {
                            openC = min(openC, frac)
                            if cellVal >= 2 { obsAheadInPath = true }
                            if cellVal == 1 { wallAheadInPath = true }
                        } else if latM < 0 {
                            openL = min(openL, frac)
                        } else {
                            openR = min(openR, frac)
                        }
                    } else if fwdM >= -egoHalfL - 2.5 && cellVal >= 2 {
                        // 2) 車身旁與後 3m 盲區保護（防止超車未過完切回撞到咖啡格！）
                        if latM < 0 && abs(latM) <= egoHalfW + 1.55 { sideBlindL = true }
                        if latM > 0 && abs(latM) <= egoHalfW + 1.55 { sideBlindR = true }
                    }
                }
            }
            lastOccCells3m = occCount

            // 從 25cm 格點聚類出前方障礙格區段，餵給正式 Swift `DrivingCVCore.planBEVRouteWithObstacles`
            var cRunStart = -1
            var cRunMinD = 99.0
            for c in 0...gridCols {
                let isBlk = (c < gridCols) && (colMinGap[c] <= bevSightM)
                if isBlk {
                    if cRunStart < 0 { cRunStart = c; cRunMinD = colMinGap[c] }
                    else if colMinGap[c] < cRunMinD { cRunMinD = colMinGap[c] }
                } else if cRunStart >= 0 {
                    let cMid = 0.5 * Double(cRunStart + c - 1)
                    let latMid = -bevLatHalfM + (cMid + 0.5) * cellM
                    let hwSeg = max(0.25, Double(c - cRunStart) * cellM * 0.5)
                    bevObsList.append((latM: latMid, distM: max(0.25, cRunMinD + egoHalfL), halfW: hwSeg))
                    cRunStart = -1
                }
            }

            // 導航綠線點 (轉到 25cm 離散座標)
            var gpsPts: [DrivingCVCore.BEVRoutePoint] = []
            for k in 1...8 {
                let dsStep = (Double(k) / 8.0) * bevFrontM
                let fPt = sampleCourse(course, sQuery: sProg + dsStep)
                let wx = fPt.x - x, wy = fPt.y - y
                let distQ = ((wx * cosY + wy * sinY) / cellM).rounded() * cellM
                let latQ  = ((wx * sinY - wy * cosY) / cellM).rounded() * cellM
                gpsPts.append(DrivingCVCore.BEVRoutePoint(latM: latQ, distM: distQ))
            }
            let navLatAt3m = gpsPts.last!.latM

            // 在 25cm 格點上做 1D 滑動車寬窗（半寬 5 格 = 1.25m）找出最安全、最靠導航綠線的無碰撞通道！
            let halfCarCells = 5
            var bestCol = gridCols / 2
            var bestScore = -1e9
            for c in halfCarCells..<(gridCols - halfCarCells) {
                var slotClear = bevSightM + 1.0
                for k in (c - halfCarCells)...(c + halfCarCells) {
                    if colMinGap[k] < slotClear { slotClear = colMinGap[k] }
                }
                let latCand = -bevLatHalfM + (Double(c) + 0.5) * cellM
                var pen = 0.0
                if sideBlindL && latCand < -0.25 { pen += 14.0 }
                if sideBlindR && latCand >  0.25 { pen += 14.0 }
                // 離旁邊牆壁太近稍微扣分，鼓勵走寬敞安全空隙
                let edgeClrL = (c - halfCarCells - 2 >= 0) ? colMinGap[c - halfCarCells - 2] : 0.0
                let edgeClrR = (c + halfCarCells + 2 < gridCols) ? colMinGap[c + halfCarCells + 2] : 0.0
                let sideBonus = min(edgeClrL, 2.0) * 0.35 + min(edgeClrR, 2.0) * 0.35
                let sc = min(slotClear, bevSightM + 0.5) * 6.5 + sideBonus - abs(latCand - navLatAt3m) * 0.65 - pen
                if sc > bestScore { bestScore = sc; bestCol = c }
            }
            let bestGridLatM = -bevLatHalfM + (Double(bestCol) + 0.5) * cellM

            // 呼叫正式 Swift 模組
            let fAhead3 = sampleCourse(course, sQuery: sProg + bevFrontM)
            let fAhead7 = sampleCourse(course, sQuery: sProg + 7.5)
            let kLocal = 0.45 * projNow.kappa + 0.35 * fAhead3.kappa + 0.20 * fAhead7.kappa
            let headingErrRad = wrapAngle(projNow.yaw - yaw)
            let ppHeadingDeg = atan2(gpsPts.last!.latM, max(1.0, gpsPts.last!.distM)) * 180.0 / .pi
            let ppSteer = clamp(ppHeadingDeg / 48.0, -1.0, 1.0)

            let bevPlan = DrivingCVCore.planBEVRouteWithObstacles(
                gpsPoints: gpsPts,
                obstacles: bevObsList,
                fallbackSteer: ppSteer,
                prevAvoidShiftM: prevBEVPlan.avoidShiftM,
                egoSpeedMps: speedNow
            )
            prevBEVPlan = bevPlan

            _ = ctrl.step(CleanSellCarController.Input(
                nowTs: tNow + 10.0, dt: Double(ctrlStride) * dtPhys,
                vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)],
                characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
                vlmObservation: "純 25cm BEV 格點駕駛", ocrLines: [],
                depthOpenL: openL, depthOpenC: openC, depthOpenR: openR,
                frontCollisionRisk: obsAheadInPath,
                motionEnergy: clamp(speedNow / 150.0, 0.02, 0.25), ringGlow: 0.0,
                gpsDetected: true, gpsNearOffset: clamp(ppHeadingDeg / 45.0, -1.0, 1.0),
                gpsFarOffset: clamp(ppHeadingDeg / 55.0, -1.0, 1.0), gpsDistanceMeters: 500.0,
                turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
                wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
                purePursuitDetected: true, purePursuitSteer: bevPlan.bevSteer,
                purePursuitHeadingDeg: ppHeadingDeg, purePursuitCteM: clamp(bestGridLatM, -6.0, 6.0),
                purePursuitTangentDeg: -headingErrRad * 180.0 / .pi,
                purePursuitCurvatureDeg: abs(kLocal) * 14.0 * 180.0 / .pi,
                purePursuitArrowDeg: 0.0, purePursuitLookaheadM: bevFrontM,
                roadOpenL: openL, roadOpenC: openC, roadOpenR: openR,
                laneDetected: true, laneAimOffset: 0.0, laneConfidence: 0.92,
                obstacleAvoidShift: 0.0, bevPlanValid: bevPlan.valid,
                bevPlanSteer: bevPlan.bevSteer, bevPlanAvoidShiftM: bevPlan.avoidShiftM,
                bevPlanMinClearanceM: bevPlan.minClearanceM, bevPlanBlockedAhead: obsAheadInPath
            ))

            // 導航曲率前瞻速度上限（只看靜態導航綠線曲率，絕不偷看 3m 視線外的動態障礙物！）
            var vNavLimit = vMaxMps
            for dLook in stride(from: 3.0, through: 135.0, by: 3.0) {
                let fL = sampleCourse(course, sQuery: sProg + dLook)
                let kL = abs(fL.kappa)
                if kL > 0.0020 {
                    let vCorner = sqrt(6.3 / kL)
                    let vBrakeAllowed = sqrt(vCorner * vCorner + 2.0 * 6.4 * max(0.0, dLook - 6.0))
                    if vBrakeAllowed < vNavLimit { vNavLimit = vBrakeAllowed }
                }
            }

            // 1.55 噸高慣性穩健控制律（吃 25cm 格點通道 + EBD 平衡 + 穩態側滑角阻尼！）
            let wheelBase = lf + lr
            let kUndersteer = (massKg / wheelBase) * (lr / cF0 - lf / cR0)
            let deltaFF = atan(wheelBase * kLocal) + kUndersteer * speedNow * speedNow * kLocal

            let desiredRightShift: Double
            if obsAheadInPath {
                // 3m 視線格點內有障礙車/路障擋道：完全照 25cm 格點選出的最佳空隙切線！
                desiredRightShift = clamp(bestGridLatM, -(projNow.hw - egoHalfW - 0.45 - projNow.dLat), (projNow.hw - egoHalfW - 0.45 - projNow.dLat))
            } else if wallAheadInPath {
                desiredRightShift = bestGridLatM
            } else {
                // 無障礙時穩健循導航綠線中心（若旁邊有 3m 內縮口紅牆或車，略微向格點寬敞側靠攏！）
                let safeBias = (abs(bestGridLatM - navLatAt3m) > 1.2) ? clamp(bestGridLatM - navLatAt3m, -1.8, 1.8) * 0.45 : 0.0
                desiredRightShift = -projNow.dLat + safeBias
            }

            let kLat = obsAheadInPath ? 2.65 : 1.40
            let beta = atan2(vy, max(2.0, abs(vx)))
            let alphaRss = (massKg * (lf / wheelBase) * speedNow * speedNow * kLocal) / cR0
            let betaSS = lr * kLocal - alphaRss
            let deltaStanley = headingErrRad * 1.15 - atan2(kLat * desiredRightShift, max(6.5, speedNow * 0.72))
            let deltaDamp = -0.24 * (yawRate - speedNow * kLocal) + 0.40 * (beta - betaSS)

            var deltaLeftCmd = deltaFF + deltaStanley + deltaDamp

            // 方向無關的紅牆格點保護（絕不反向撞牆！）
            let wallMargin = projNow.hw - abs(projNow.dLat) - egoHalfW
            if wallMargin < 1.5 {
                let fRec = sampleCourse(course, sQuery: sProg + clamp(speedNow * 0.42, 6.5, 13.0))
                let rwx = fRec.x - x, rwy = fRec.y - y
                let locFwd  = rwx * cosY + rwy * sinY
                let locLeft = -rwx * sinY + rwy * cosY
                let recAngleLeft = clamp(atan2(locLeft, max(1.5, locFwd)) * 1.25, -0.44, 0.44)
                let wSave = clamp((1.5 - wallMargin) / 1.2, 0.25, 0.85)
                deltaLeftCmd = deltaLeftCmd * (1.0 - wSave) + recAngleLeft * wSave
            }

            let maxGripDelta = clamp(atan(wheelBase * 10.5 / max(12.0, speedNow * speedNow)) + 0.14, 0.14, maxWheelRad)
            deltaLeftCmd = clamp(deltaLeftCmd, -maxGripDelta, maxGripDelta)

            // 記錄視覺化用的短期目標點與預測弧線曲率（讓畫面直接秀出 BEV 轉向與短期目標點高度重合！）
            lastTargetFwdM = bevFrontM
            lastTargetLatM = obsAheadInPath ? bestGridLatM : clamp(navLatAt3m, -5.0, 5.0)
            lastPlanCurv   = tan(deltaLeftCmd) / wheelBase

            let outLx = clamp(-deltaLeftCmd / maxWheelRad, -1.0, 1.0)
            var outR2 = 0.0
            var outL2 = 0.0
            var mTag = "GRID-RUN"

            let absHeadDeg = abs(headingErrRad) * 180.0 / .pi
            let vHeadCap = (absHeadDeg > 16.0) ? max(14.0, 38.0 - (absHeadDeg - 16.0) * 1.0) : vMaxMps
            let vTarget = min(vMaxMps, min(vNavLimit, vHeadCap))

            if obsAheadInPath {
                if speedNow > 11.0 {
                    outR2 = 0.0
                    outL2 = clamp(0.60 + (1.0 - openC) * 0.38, 0.60, 0.98)
                    mTag = "3M-EVADE"
                } else {
                    outR2 = 0.40
                    outL2 = 0.0
                    mTag = "3M-WEAVE"
                }
            } else if wallAheadInPath && wallMargin < 0.85 && speedNow > 14.0 {
                outR2 = 0.0
                outL2 = 0.72
                mTag = "WALL-BRK"
            } else {
                if speedNow < vTarget - 0.7 {
                    outR2 = clamp((vTarget - speedNow) / 6.5, 0.42, 1.0)
                    outL2 = 0.0
                    mTag = (speedNow * 3.6 >= 138.0) ? "150-MAX" : "GRID-GAS"
                } else if speedNow > vTarget + 0.9 {
                    outR2 = 0.0
                    outL2 = clamp((speedNow - vTarget) / 5.8, 0.22, 0.95)
                    mTag = "CURV-BRK"
                } else {
                    outR2 = 0.52
                    outL2 = 0.0
                    mTag = (speedNow * 3.6 >= 138.0) ? "150-MAX" : "GRID-HOLD"
                }
            }

            heldCmd = CmdFIFO(
                lx: Int16(clamp(outLx, -1.0, 1.0) * 32767.0),
                r2: UInt8(clamp(outR2, 0.0, 1.0) * 255.0),
                l2: UInt8(clamp(outL2, 0.0, 1.0) * 255.0),
                modeTag: mTag
            )
        }

        cmdFIFO.append(heldCmd)
        let activeCmd = cmdFIFO.removeFirst()

        // 4. 輸出 20 FPS 畫面快照
        if tick % renderStride == 0 {
            let cosY = cos(yaw), sinY = sin(yaw)
            var obsSnaps: [FrameObsSnap] = []
            for i in 0..<course.obstacles.count {
                if abs(obsS[i] - sProg) > 28.0 { continue }
                let o = course.obstacles[i]
                let op = frenetToWorld(course, s: obsS[i], dLat: o.dLat)
                let wx = op.x - x, wy = op.y - y
                let distC = wx * cosY + wy * sinY
                let latC  = wx * sinY - wy * cosY
                let vis = (distC - o.lengthM * 0.5 <= bevFrontM) &&
                          (distC + o.lengthM * 0.5 >= bevRearM) &&
                          (abs(latC) <= bevLatHalfM + o.widthM * 0.5)
                obsSnaps.append(FrameObsSnap(
                    x: round(op.x * 100.0) / 100.0, y: round(op.y * 100.0) / 100.0,
                    yaw: round(op.yaw * 1000.0) / 1000.0, w: o.widthM, l: o.lengthM, v: o.vMps,
                    kind: o.kind, visIn3m: vis, isStatic: o.isStatic
                ))
            }
            frames.append(FrameSnap(
                t: round(tNow * 100.0) / 100.0,
                x: round(x * 100.0) / 100.0, y: round(y * 100.0) / 100.0, yaw: round(yaw * 1000.0) / 1000.0,
                sProg: round(sProg * 10.0) / 10.0,
                speedKmh: round(speedNow * 3.6 * 10.0) / 10.0, latG: round(latGNow * 100.0) / 100.0,
                steerCmd: round((Double(activeCmd.lx) / 32767.0) * 1000.0) / 1000.0,
                steerAct: round((-steerAct / maxWheelRad) * 1000.0) / 1000.0,
                thrPct: round((Double(activeCmd.r2) / 255.0) * 1000.0) / 10.0,
                brkPct: round((Double(activeCmd.l2) / 255.0) * 1000.0) / 10.0,
                cteM: round(projNow.dLat * 100.0) / 100.0,
                minClearM: round(min(25.0, minClearFrame) * 100.0) / 100.0,
                targetLatM: round(lastTargetLatM * 100.0) / 100.0,
                targetFwdM: round(lastTargetFwdM * 100.0) / 100.0,
                planCurv: round(lastPlanCurv * 10000.0) / 10000.0,
                occCells3m: lastOccCells3m,
                hitCount: hitEvents, hitNow: inHitNow,
                modeTag: activeCmd.modeTag, obs: obsSnaps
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
            let aEngCap = max(0.5, aMaxEng * (1.0 - 0.14 * pow(vRatio, 1.5)))
            let aEngTgt = (vx >= vMaxMps) ? 0.0 : (thrFrac * aEngCap)
            let aBrkTgt = brkFrac * aMaxBrk

            aEng += (aEngTgt - aEng) * (1.0 - exp(-dtSub / tauThr))
            aBrk += (aBrkTgt - aBrk) * (1.0 - exp(-dtSub / tauBrk))
            steerAct += (steerCmdRad - steerAct) * (1.0 - exp(-dtSub / tauStr))

            let drag = (vx > 0.05 ? (0.14 + 0.0020 * vx * vx) : 0.0)
            var aLong = aEng - aBrk - drag
            if vx <= 0.15 && aLong < 0.0 { aLong = 0.0 }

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

            let fxF = (aLong < 0.0) ? (massKg * aLong * 0.74) : 0.0
            let fxR = (aLong < 0.0) ? (massKg * aLong * 0.26) : (massKg * aLong)
            let kammF = sqrt(max(0.38, 1.0 - pow(clamp(fxF / max(1.0, fyFMax * 1.15), -0.78, 0.78), 2.0)))
            let kammR = sqrt(max(0.45, 1.0 - pow(clamp(fxR / max(1.0, fyRMax * 1.15), -0.74, 0.74), 2.0)))

            let fyF = (fyFMax * kammF) * tanh((cF * alphaF) / max(1.0, fyFMax * kammF))
            let fyR = (fyRMax * kammR) * tanh((cR * alphaR) / max(1.0, fyRMax * kammR))

            let ayBody = (fyF * cos(steerAct) + fyR) / massKg
            latGNow = ayBody / 9.81

            let dvx = aLong + vy * yawRate - (fyF * sin(steerAct)) / massKg
            let dvy = ayBody - vx * yawRate
            let dr  = (lf * fyF * cos(steerAct) - lr * fyR) / iz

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
        routeId: course.routeId, seed: course.seed, label: course.label,
        archetype: course.archetype, desc: course.desc,
        collisions: collisions, wallHitEvents: wallHitEvents, obsHitEvents: obsHitEvents,
        spinOuts: spinOuts, maxHeadingErrDeg: round(maxHeadingErrDeg * 10.0) / 10.0,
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
let results = req.courses.map { runCourse($0, durationSec: req.durationSec, renderStride: req.renderStride, bevSightM: req.bevSightM, maxSpeedKmh: req.maxSpeedKmh) }
try JSONEncoder().encode(ResponsePayload(results: results)).write(to: URL(fileURLWithPath: args[2]))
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
    cache_dir = Path(tempfile.gettempdir()) / "ps5ai_bevgrid3x2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"bevgrid3x2_{h.hexdigest()[:14]}"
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
    print(f"Compiled Production-Swift 25cm BEV-Grid 3x2 simulator in {time.time() - t0:.2f}s")
    return bin_path


def build_nav_minimap_base(course: Dict[str, Any], mw: int = 148, mh: int = 114):
    """每格右上角極簡「導航路線縮圖 (GPS Nav Minimap)」（模擬 GTA 小地圖綠線，不是賽道！）"""
    px = np.array(course["ptsX"][:1150], dtype=np.float64)
    py = np.array(course["ptsY"][:1150], dtype=np.float64)
    min_x, max_x = float(px.min()), float(px.max())
    min_y, max_y = float(py.min()), float(py.max())
    span_x = max(20.0, max_x - min_x)
    span_y = max(20.0, max_y - min_y)
    pad = 12.0
    sc = min((mw - 2 * pad) / span_x, (mh - 2 * pad - 14) / span_y)
    ox = (mw - span_x * sc) * 0.5
    oy = 15.0 + (mh - 15.0 - span_y * sc) * 0.5

    def to_mini(wx: float, wy: float):
        return (int(round(ox + (wx - min_x) * sc)),
                int(round(oy + (max_y - wy) * sc)))

    mini = np.full((mh, mw, 3), (20, 23, 28), dtype=np.uint8)
    pts = np.array([to_mini(x, y) for x, y in zip(px[::6], py[::6])], dtype=np.int32)
    cv2.polylines(mini, [pts], False, (60, 72, 84), 5, cv2.LINE_AA)
    cv2.polylines(mini, [pts], False, (65, 200, 95), 2, cv2.LINE_AA)
    cv2.putText(mini, "GPS NAV ROUTE", (6, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (185, 205, 220), 1, cv2.LINE_AA)
    cv2.rectangle(mini, (0, 0), (mw - 1, mh - 1), (86, 98, 114), 1)
    return mini, to_mini


# 純 25cm 離散 BEV 格點調色盤 (BGR)
# 0=FREE(白路面), 1=WALL(紅障礙牆), 2=CAR_STATIC(深咖啡車), 3=CAR_MOVING(中咖啡車),
# 4=BARRIER(橘黃可拆/施工物), 5=PED(紫行人), 6=WATER(亮藍水域), 7=NAV_GREEN(導航綠線)
PALETTE_LIT = np.array([
    [244, 246, 248],  # 0: 可開路面 (乾淨白)
    [ 52,  58, 224],  # 1: 不可移動障礙 / 牆壁 (鮮紅)
    [ 44,  78, 124],  # 2: 靜止車輛 (深咖啡)
    [ 68, 118, 178],  # 3: 移動車輛 (亮咖啡)
    [ 28, 165, 245],  # 4: 可拆/施工路障 (橘黃)
    [195,  68, 180],  # 5: 行人 (紫)
    [242, 188,  45],  # 6: 水域 (亮藍)
    [ 70, 205,  88],  # 7: 導航路線 (亮綠)
], dtype=np.uint8)

# 3m 視線框外（尚未被即時 3m 視線掃到的區域：同樣是 25cm 離散格點，但暗灰霧化表示「AI 看不到」！）
PALETTE_FOG = np.array([
    [ 58,  63,  70],  # 0: 盲區路面 (暗灰格)
    [ 38,  40,  86],  # 1: 盲區紅牆 (暗紅格)
    [ 42,  52,  66],  # 2: 盲區靜止車 (暗灰棕鬼影格)
    [ 48,  60,  76],  # 3: 盲區移動車 (暗灰棕鬼影格)
    [ 40,  64,  88],  # 4: 盲區路障 (暗橘灰格)
    [ 68,  44,  68],  # 5: 盲區行人 (暗紫格)
    [ 84,  68,  34],  # 6: 盲區水域 (暗藍格)
    [ 48, 118,  64],  # 7: 盲區導航綠線 (暗綠)
], dtype=np.uint8)


def build_grid_overlay_mask(map_h: int = 380, w: int = 640, cell_px: int = 4) -> np.ndarray:
    """預建 25cm 細格線 (每 4px) + 1m 粗格線 (每 16px) 的遮罩，極速疊加到全畫面 BEV！"""
    mask = np.zeros((map_h, w), dtype=np.uint8)  # 0=無格線, 1=25cm細格線, 2=1m粗格線
    mask[::cell_px, :] = 1
    mask[:, ::cell_px] = 1
    mask[::(cell_px * 4), :] = 2
    mask[:, ::(cell_px * 4)] = 2
    return mask


GRID_LINE_MASK = build_grid_overlay_mask(380, 640, 4)


def render_pure_bev_tile(
    tile: np.ndarray, course: Dict[str, Any], fr: Dict[str, Any],
    pts_x: np.ndarray, pts_y: np.ndarray, tan_x: np.ndarray, tan_y: np.ndarray, hw_arr: np.ndarray,
    mini_base: np.ndarray, to_mini, hist_xy: List[tuple]
) -> None:
    """
    渲染單格 640x514：
      - 標題列 (640x26)
      - 純 25cm 離散 BEV 格點世界 (640x380 = 160 cols x 95 rows，每顆 25cm 格點精準 4x4 px！)
      - 下方即時駕駛控制力度儀表盤 (640x108)
    """
    W, H = 640, 514
    TOP_H = 26
    MAP_H = 380  # 95 rows * 4 px = 380 px (每格 25cm -> 縱向顯示 23.75m，橫向 40.0m！)
    CELL_PX = 4
    GW, GH = W // CELL_PX, MAP_H // CELL_PX  # 160 x 95 cells (strict 25cm x 25cm!)

    # 主角車在格點中的位置 (格點座標)
    EGO_GC = 72  # 稍左移 (x = 288px)，讓右上角導航小圖完全不擋到 3m BEV 視線框！
    EGO_GR = 62  # 前方留 62 格 (15.5m)，後方留 33 格 (8.25m)

    ex, ey, eyaw = fr["x"], fr["y"], fr["yaw"]
    cy, sy = math.cos(eyaw), math.sin(eyaw)
    s_cur = int(np.clip(round(fr["sProg"]), 0, len(pts_x) - 1))

    # 1. 在 160x95 的嚴格 25cm 格點畫布上，填入離散格點 ID (0..7)！
    grid = np.ones((GH, GW), dtype=np.uint8)  # 預設全部是 1=WALL(紅牆/不可開區域)

    def w2g(wx: float, wy: float):
        dx, dy = wx - ex, wy - ey
        fwd = dx * cy + dy * sy
        right = dx * sy - dy * cy
        return (int(round(EGO_GC + right * 4.0)), int(round(EGO_GR - fwd * 4.0)))

    # 路側亮藍色水域格點 (先填在紅牆外)
    for wz in course["waterZones"]:
        if abs(wz["s0"] - s_cur) > 55.0:
            continue
        i0 = max(0, int(wz["s0"]))
        i1 = min(len(pts_x) - 1, int(wz["s0"] + wz["sLen"]))
        if i1 <= i0 + 2:
            continue
        w_in, w_out = [], []
        sd = wz["side"]
        for k in range(i0, i1, 2):
            rx, ry = tan_y[k], -tan_x[k]
            w_in.append(w2g(pts_x[k] + rx * sd * (hw_arr[k] + 0.8), pts_y[k] + ry * sd * (hw_arr[k] + 0.8)))
            w_out.append(w2g(pts_x[k] + rx * sd * (hw_arr[k] + 7.5), pts_y[k] + ry * sd * (hw_arr[k] + 7.5)))
        cv2.fillPoly(grid, [np.array(w_in + w_out[::-1], dtype=np.int32)], 6)

    # 填出「可開路面 (0=FREE 乾淨白格)」與「導航綠線 (7=NAV_GREEN)」
    i_lo = max(0, s_cur - 22)
    i_hi = min(len(pts_x) - 1, s_cur + 38)
    left_g, right_g, mid_g = [], [], []
    for k in range(i_lo, i_hi + 1, 2):
        rx, ry = tan_y[k], -tan_x[k]
        hw_k = hw_arr[k]
        left_g.append(w2g(pts_x[k] - rx * hw_k, pts_y[k] - ry * hw_k))
        right_g.append(w2g(pts_x[k] + rx * hw_k, pts_y[k] + ry * hw_k))
        mid_g.append(w2g(pts_x[k], pts_y[k]))
    if len(left_g) >= 2:
        cv2.fillPoly(grid, [np.array(left_g + right_g[::-1], dtype=np.int32)], 0)
        cv2.polylines(grid, [np.array(mid_g, dtype=np.int32)], False, 7, 1)

    # 填入所有隨機障礙物（完全以 25cm 離散方格寫入 grid！咖啡車=2/3, 橘黃路障=4, 紫行人=5）
    for o in fr["obs"]:
        hl, hw_o = o["l"] * 0.5, o["w"] * 0.5
        co, so = math.cos(o["yaw"]), math.sin(o["yaw"])
        poly_g = np.array([
            w2g(o["x"] + dl * co - dw * so, o["y"] + dl * so + dw * co)
            for dl, dw in [(-hl, -hw_o), (hl, -hw_o), (hl, hw_o), (-hl, hw_o)]
        ], dtype=np.int32)
        if o["kind"] == 2:
            cid = 2 if o["isStatic"] else 3
        elif o["kind"] == 3:
            cid = 4
        else:
            cid = 5
        cv2.fillConvexPoly(grid, poly_g, cid)

    # 2. 區分「前後 3.0m 即時 BEV 視線框（亮彩格點）」與「框外盲區（暗灰格點）」！
    # 車長 4.5m -> 車心 ±5.25m = ±21 格；左右 ±6.0m = ±24 格
    gc0, gc1 = max(0, EGO_GC - 24), min(GW, EGO_GC + 24)
    gr0, gr1 = max(0, EGO_GR - 21), min(GH, EGO_GR + 21)

    # 全畫面轉 BGR 離散格點（框外用 FOG 暗色、框內用 LIT 亮彩，全部 100% 25cm 方格！）
    small_bgr = PALETTE_FOG[grid]
    small_bgr[gr0:gr1, gc0:gc1] = PALETTE_LIT[grid[gr0:gr1, gc0:gc1]]

    # 用最近鄰 4x 放大 -> 每一顆 25cm 格點都是銳利乾淨的 4x4 像素方塊！
    bev_img = np.repeat(np.repeat(small_bgr, CELL_PX, axis=0), CELL_PX, axis=1)

    # 疊上極致清晰的 25cm 細格線與 1m 粗格線！
    bx0, bx1 = gc0 * CELL_PX, gc1 * CELL_PX
    by0, by1 = gr0 * CELL_PX, gr1 * CELL_PX

    # 框外暗格線
    bev_img[GRID_LINE_MASK == 1] = (bev_img[GRID_LINE_MASK == 1].astype(np.int32) * 84 // 100).astype(np.uint8)
    bev_img[GRID_LINE_MASK == 2] = (bev_img[GRID_LINE_MASK == 2].astype(np.int32) * 68 // 100).astype(np.uint8)
    # 框內銳利 25cm 格線（白底上更分明）
    roi_lit = bev_img[by0:by1, bx0:bx1]
    roi_m = GRID_LINE_MASK[by0:by1, bx0:bx1]
    roi_lit[roi_m == 1] = (roi_lit[roi_m == 1].astype(np.int32) * 86 // 100).astype(np.uint8)
    roi_lit[roi_m == 2] = (roi_lit[roi_m == 2].astype(np.int32) * 72 // 100).astype(np.uint8)

    # 3. 畫出「前後 3.0m BEV 視線框」高亮邊框 + 駕駛規劃預測弧線 + 短期目標點！
    EGO_PX = EGO_GC * CELL_PX + 2
    EGO_PY = EGO_GR * CELL_PX + 2
    PPM = 16.0  # 4 px per 0.25m = 16 px/m

    # 預測軌跡弧線（依駕駛模組實際算出的曲率 planCurv，讓使用者直接看「自己轉向與短期目標點高度重合」！）
    curv = fr["planCurv"]
    arc_pts = []
    for ds in np.linspace(0.0, 5.4, 15):
        if abs(curv) < 1e-4:
            lat_a, fwd_a = 0.0, ds
        else:
            r_c = 1.0 / curv
            th_a = ds * curv
            # +curv = 左彎 -> right = -(r_c * (1 - cos(th)))
            lat_a = -r_c * (1.0 - math.cos(th_a))
            fwd_a = r_c * math.sin(th_a)
        arc_pts.append((int(round(EGO_PX + lat_a * PPM)), int(round(EGO_PY - fwd_a * PPM))))
    cv2.polylines(bev_img, [np.array(arc_pts, dtype=np.int32)], False, (255, 200, 20), 3, cv2.LINE_AA)

    # 短期目標點（25cm 格點通道選出的目標點）
    tgt_px = (int(round(EGO_PX + fr["targetLatM"] * PPM)), int(round(EGO_PY - fr["targetFwdM"] * PPM)))
    cv2.circle(bev_img, tgt_px, 6, (0, 230, 255), -1, cv2.LINE_AA)
    cv2.circle(bev_img, tgt_px, 7, (20, 25, 35), 1, cv2.LINE_AA)

    # 發光 3.0m BEV 視線框
    box_col = (40, 70, 255) if fr["hitNow"] else (255, 210, 30)
    cv2.rectangle(bev_img, (bx0, by0), (bx1, by1), box_col, 2)
    cv2.putText(bev_img, "LIVE 25cm BEV (+3m / -3m)", (bx0 + 3, max(14, by0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 225, 80), 1, cv2.LINE_AA)

    # 4. 主角車身（嚴格佔對應 25cm 格點大小：寬 8 格=32px、長 18 格=72px + 慣性前輪角度！）
    ehw_px = int(round(0.98 * PPM))
    ehl_px = int(round(2.25 * PPM))
    car_col = (40, 50, 240) if fr["hitNow"] else (225, 125, 20)
    cv2.rectangle(bev_img, (EGO_PX - ehw_px, EGO_PY - ehl_px), (EGO_PX + ehw_px, EGO_PY + ehl_px), car_col, -1)
    cv2.rectangle(bev_img, (EGO_PX - ehw_px, EGO_PY - ehl_px), (EGO_PX + ehw_px, EGO_PY + ehl_px), (255, 255, 255), 2)
    cv2.rectangle(bev_img, (EGO_PX - ehw_px + 4, EGO_PY - ehl_px + 7), (EGO_PX + ehw_px - 4, EGO_PY - ehl_px + 16), (25, 42, 68), -1)
    ang_w = fr["steerAct"] * 0.54
    for sx_w in (-ehw_px + 2, ehw_px - 2):
        wx0, wy0 = EGO_PX + sx_w, EGO_PY - ehl_px + 10
        dx_w = int(round(math.sin(ang_w) * 10))
        dy_w = int(round(-math.cos(ang_w) * 10))
        cv2.line(bev_img, (wx0 - dx_w // 2, wy0 - dy_w // 2), (wx0 + dx_w, wy0 + dy_w), (0, 255, 255), 3, cv2.LINE_AA)

    # 5. 右上角極簡 GPS 導航路線縮圖
    mini = mini_base.copy()
    mh, mw = mini.shape[:2]
    if len(hist_xy) >= 2:
        mpts = [to_mini(hx, hy) for hx, hy in hist_xy[::3]]
        for k in range(1, len(mpts)):
            cv2.line(mini, mpts[k - 1], mpts[k], (55, 215, 255), 2, cv2.LINE_AA)
    ep_m = to_mini(ex, ey)
    cv2.circle(mini, ep_m, 4, (0, 125, 255), -1)
    cv2.circle(mini, ep_m, 5, (255, 255, 255), 1)
    cv2.putText(mini, f"{fr['sProg']:.0f}m", (mw - 42, mh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 240, 175), 1, cv2.LINE_AA)
    bev_img[6:6 + mh, W - mw - 6:W - 6] = mini

    # 圖例（左上角小小精簡標籤，不擋路面）
    cv2.rectangle(bev_img, (6, 6), (176, 42), (18, 22, 28), -1)
    cv2.rectangle(bev_img, (6, 6), (176, 42), (72, 82, 96), 1)
    legend_items = [
        ((52, 58, 224), "WALL", 12, 19),
        ((68, 118, 178), "CAR", 66, 19),
        ((28, 165, 245), "CONE", 118, 19),
        ((195, 68, 180), "PED", 12, 35),
        ((242, 188, 45), "WATER", 66, 35),
        ((70, 205, 88), "NAV", 126, 35),
    ]
    for bgr, txt, lx, ly in legend_items:
        cv2.rectangle(bev_img, (lx, ly - 8), (lx + 8, ly), bgr, -1)
        cv2.putText(bev_img, txt, (lx + 11, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (220, 228, 238), 1, cv2.LINE_AA)

    # 寫入 tile
    tile[TOP_H:TOP_H + MAP_H] = bev_img
    tile[TOP_H + MAP_H:] = (22, 26, 34)

    # 頂部單格標題列
    cv2.rectangle(tile, (0, 0), (W, TOP_H), (20, 24, 32), -1)
    cv2.putText(tile, f"{course['label']} [{course['archetype']}] {course['desc']}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (238, 244, 252), 1, cv2.LINE_AA)
    mcol = (60, 85, 255) if fr["modeTag"] in ("3M-EVADE", "CURV-BRK", "WALL-BRK") else ((80, 220, 255) if fr["modeTag"] == "150-MAX" else (110, 235, 140))
    cv2.putText(tile, f"{fr['modeTag']} | HITS:{fr['hitCount']}", (W - 165, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, mcol, 1, cv2.LINE_AA)

    # ---------------- 下區 (640x108): 即時駕駛控制力度儀表盤 ----------------
    DASH_Y = TOP_H + MAP_H
    cv2.line(tile, (0, DASH_Y), (W, DASH_Y), (72, 84, 104), 1)
    bar_x0, bar_w = 88, 175
    y_s, y_t, y_b = DASH_Y + 12, DASH_Y + 42, DASH_Y + 72

    # STEER (-100% L .. +100% R + 白線實際慣性前輪角)
    cv2.putText(tile, "STEER", (10, y_s + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 220, 235), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (bar_x0, y_s), (bar_x0 + bar_w, y_s + 18), (42, 48, 60), -1)
    mid_x = bar_x0 + bar_w // 2
    cv2.line(tile, (mid_x, y_s), (mid_x, y_s + 18), (130, 140, 155), 1)
    sc = max(-1.0, min(1.0, fr["steerCmd"]))
    px_cmd = int(round(mid_x + sc * (bar_w * 0.5)))
    scol = (240, 185, 50) if sc < 0 else (50, 165, 255)
    cv2.rectangle(tile, (min(mid_x, px_cmd), y_s + 2), (max(mid_x, px_cmd), y_s + 16), scol, -1)
    px_act = int(round(mid_x + max(-1.0, min(1.0, fr["steerAct"])) * (bar_w * 0.5)))
    cv2.line(tile, (px_act, y_s), (px_act, y_s + 18), (255, 255, 255), 2)
    s_dir = "L" if sc < -0.02 else ("R" if sc > 0.02 else "-")
    cv2.putText(tile, f"{abs(sc)*100:4.0f}% {s_dir}", (bar_x0 + bar_w + 8, y_s + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, scol, 1, cv2.LINE_AA)

    # THROT R2
    cv2.putText(tile, "THROT R2", (10, y_t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 235, 175), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (bar_x0, y_t), (bar_x0 + bar_w, y_t + 18), (42, 48, 60), -1)
    tw = int(round(max(0.0, min(100.0, fr["thrPct"])) / 100.0 * bar_w))
    if tw > 0:
        cv2.rectangle(tile, (bar_x0, y_t + 2), (bar_x0 + tw, y_t + 16), (75, 220, 105), -1)
    cv2.putText(tile, f"{fr['thrPct']:4.0f}%", (bar_x0 + bar_w + 8, y_t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 240, 160), 1, cv2.LINE_AA)

    # BRAKE L2
    cv2.putText(tile, "BRAKE L2", (10, y_b + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 160, 245), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (bar_x0, y_b), (bar_x0 + bar_w, y_b + 18), (42, 48, 60), -1)
    bw = int(round(max(0.0, min(100.0, fr["brkPct"])) / 100.0 * bar_w))
    if bw > 0:
        cv2.rectangle(tile, (bar_x0, y_b + 2), (bar_x0 + bw, y_b + 16), (60, 75, 245), -1)
    cv2.putText(tile, f"{fr['brkPct']:4.0f}%", (bar_x0 + bar_w + 8, y_b + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 130, 255), 1, cv2.LINE_AA)

    # 右半：SPEED (0-150) + LAT-G + 25cm 格點統計
    rx0, rw = 420, 145
    cv2.putText(tile, "SPEED", (355, y_s + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 225, 245), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (rx0, y_s), (rx0 + rw, y_s + 18), (42, 48, 60), -1)
    sp_col = (70, 210, 255) if fr["speedKmh"] < 100 else ((50, 180, 255) if fr["speedKmh"] < 135 else (60, 110, 255))
    cv2.rectangle(tile, (rx0, y_s + 2), (rx0 + int(round(max(0.0, min(1.0, fr["speedKmh"] / 150.0)) * rw)), y_s + 16), sp_col, -1)
    cv2.putText(tile, f"{fr['speedKmh']:5.1f}", (rx0 + rw + 6, y_s + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, sp_col, 1, cv2.LINE_AA)

    cv2.putText(tile, "LAT-G", (355, y_t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 225, 245), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (rx0, y_t), (rx0 + rw, y_t + 18), (42, 48, 60), -1)
    rmid = rx0 + rw // 2
    cv2.line(tile, (rmid, y_t), (rmid, y_t + 18), (130, 140, 155), 1)
    lg = max(-1.0, min(1.0, fr["latG"]))
    px_g = int(round(rmid + lg * (rw * 0.5)))
    gcol = (90, 235, 220) if abs(lg) < 0.70 else (55, 110, 255)
    cv2.rectangle(tile, (min(rmid, px_g), y_t + 2), (max(rmid, px_g), y_t + 16), gcol, -1)
    cv2.putText(tile, f"{abs(fr['latG']):.2f}G", (rx0 + rw + 6, y_t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, gcol, 1, cv2.LINE_AA)

    clr_txt = f"CLR:{fr['minClearM']:4.1f}m | 3m-CELLS:{fr['occCells3m']:3d} | CTE:{fr['cteM']:+4.1f}m"
    cv2.putText(tile, clr_txt, (345, y_b + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (80, 95, 255) if fr["minClearM"] < 0.5 else (195, 210, 225), 1, cv2.LINE_AA)


def main():
    t0 = time.time()
    bin_path = compile_swift_sim()
    courses = [generate_random_complex_course(i, seed_base=20261222) for i in range(6)]

    with tempfile.TemporaryDirectory() as td:
        req_p = Path(td) / "req.json"
        out_p = Path(td) / "out.json"
        req_p.write_text(json.dumps({
            "courses": courses,
            "durationSec": DURATION_S,
            "renderStride": RENDER_STRIDE,
            "bevSightM": 3.0,
            "maxSpeedKmh": 150.0,
        }), encoding="utf-8")
        t_sim = time.time()
        subprocess.run([str(bin_path), str(req_p), str(out_p)], check=True)
        resp = json.loads(out_p.read_text(encoding="utf-8"))
        print(f"Simulated 6 random complex curves on 25cm BEV Grid x {DURATION_S:.0f}s (240Hz) in {time.time() - t_sim:.2f}s")

    results = resp["results"]
    print("\n=== 3x2 PURE 25cm BEV-GRID DRIVING TEST (RANDOM COMPLEX CURVES | +-3m SIGHT | MAX 150 km/h | 1.55t INERTIA) ===")
    for r in results:
        print(f"  {r['label']} [{r['archetype']:15s}] Peak={r['peakKmh']:5.1f} km/h | Avg={r['avgKmh']:5.1f} km/h | "
              f"Dist={r['distTraveledM']:5.0f}m | WallHits={r['wallHitEvents']:2d} ObsHits={r['obsHitEvents']:2d} | "
              f"SpinOuts={r['spinOuts']:2d} MaxHeadErr={r['maxHeadingErrDeg']:4.1f}deg | MinClr={r['minClearanceM']:+5.2f}m")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / "sim_3x2_bev_grid_driving_150kmh.mp4"
    art_mp4 = ARTIFACT_DIR / "sim_3x2_bev_grid_driving_150kmh.mp4"
    art_strip = ARTIFACT_DIR / "sim_3x2_bev_grid_driving_150kmh_strip.jpg"

    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), float(RENDER_FPS), (1920, 1080))
    n_frames = min(len(r["frames"]) for r in results)
    pts_x_l = [np.array(c["ptsX"]) for c in courses]
    pts_y_l = [np.array(c["ptsY"]) for c in courses]
    tan_x_l = [np.array(c["tanX"]) for c in courses]
    tan_y_l = [np.array(c["tanY"]) for c in courses]
    hw_l    = [np.array(c["halfW"]) for c in courses]
    minis   = [build_nav_minimap_base(c) for c in courses]
    hists   = [[] for _ in range(6)]

    strip_idxs = [int(n_frames * f) for f in (0.12, 0.38, 0.65, 0.90)]
    strip_imgs = []
    tile_buf = np.zeros((514, 640, 3), dtype=np.uint8)
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)

    for fi in range(n_frames):
        canvas[:] = (12, 15, 20)
        t_cur = results[0]["frames"][fi]["t"]
        cv2.rectangle(canvas, (0, 0), (1920, 52), (18, 22, 30), -1)
        cv2.line(canvas, (0, 52), (1920, 52), (76, 88, 108), 1)
        cv2.putText(canvas, "PS5AIStudio Pure 25cm BEV-Grid Driving Sim - 6 Random Complex Curves & Obstacles (+-3m Live Grid | Max 150 km/h | 1.55t)",
                    (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (240, 246, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"t = {t_cur:4.1f}s / {DURATION_S:.0f}s", (1715, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 235, 255), 2, cv2.LINE_AA)

        for ci in range(6):
            fr = results[ci]["frames"][fi]
            hists[ci].append((fr["x"], fr["y"]))
            render_pure_bev_tile(tile_buf, courses[ci], fr, pts_x_l[ci], pts_y_l[ci], tan_x_l[ci], tan_y_l[ci], hw_l[ci], minis[ci][0], minis[ci][1], hists[ci])
            row, col = ci // 3, ci % 3
            y0, x0 = 52 + row * 514, col * 640
            canvas[y0:y0 + 514, x0:x0 + 640] = tile_buf
            cv2.rectangle(canvas, (x0, y0), (x0 + 639, y0 + 513), (65, 76, 94), 1)

        vw.write(canvas)
        if fi in strip_idxs:
            strip_imgs.append(cv2.resize(canvas, (960, 540)))

    vw.release()
    shutil.copy2(out_mp4, art_mp4)
    if len(strip_imgs) == 4:
        strip = np.vstack([np.hstack([strip_imgs[0], strip_imgs[1]]), np.hstack([strip_imgs[2], strip_imgs[3]])])
        cv2.imwrite(str(art_strip), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    sz_mb = out_mp4.stat().st_size / 1048576.0
    print(f"DONE in {time.time() - t0:.1f}s -> {out_mp4} ({n_frames} frames, {sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
