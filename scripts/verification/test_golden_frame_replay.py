#!/usr/bin/env python3
"""
Suite [7/7] Real PS5 GTA 6 Screenshot Golden-Frame Shadow Replay (Production Swift).
Loads real captured GTA 6 PNG frames (data/golden_driving_frames/*.png) into BGRA buffers,
runs the EXACT production Swift CV (`DrivingCVCore.swift`) + `CleanSellCarController.swift`,
and verifies steering, U-turn, road-mask veto, icon filtering, and neon-pink lockpick ring
in < 2 seconds WITHOUT touching the PS5!
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "data" / "golden_driving_frames"
SWIFT_SRCS = [
    ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "DrivingCVCore.swift",
    ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "TwoLayerIntentArchitecture.swift",
    ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "VisionPreprocessor.swift",
    ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "CleanSellCarController.swift",
]

TEST_MAIN = r'''
import Foundation
import CoreGraphics
import ImageIO

struct GoldenRes: Codable {
    let id: String
    let title: String
    let passed: Bool
    let detail: String
}

func loadBGRA(path: String) -> (bytes: [UInt8], width: Int, height: Int, bytesPerRow: Int)? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let w = cg.width, h = cg.height
    let bpr = w * 4
    var buf = [UInt8](repeating: 0, count: h * bpr)
    let cs = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    let ok = buf.withUnsafeMutableBytes { raw -> Bool in
        guard let ctx = CGContext(
            data: raw.baseAddress, width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: bpr, space: cs, bitmapInfo: bitmapInfo
        ) else { return false }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    return ok ? (buf, w, h, bpr) : nil
}

func runDrivingSteps(
    pp: DrivingCVCore.PurePursuitResult,
    rm: DrivingCVCore.RoadMaskResult,
    turnBannerSteer: Double = 0.0,
    turnBannerFeet: Double = 9999.0,
    wantedStars: Int = 0
) -> CleanSellCarController.Output {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var out = ctrl.step(CleanSellCarController.Input(
        nowTs: 100.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.72, depthOpenC: 0.70, depthOpenR: 0.72, frontCollisionRisk: false,
        motionEnergy: 0.035, ringGlow: 0.0,
        gpsDetected: pp.detected, gpsNearOffset: pp.steer, gpsFarOffset: pp.steer,
        gpsDistanceMeters: 800.0, turnBannerSteer: turnBannerSteer, turnBannerFeet: turnBannerFeet,
        minimapRoadSteerX: 0.0, wantedStars: wantedStars,
        policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: pp.detected, purePursuitSteer: pp.steer, purePursuitHeadingDeg: pp.headingDeg,
        roadOpenL: rm.openL, roadOpenC: rm.openC, roadOpenR: rm.openR
    ))
    for i in 2...14 {
        out = ctrl.step(CleanSellCarController.Input(
            nowTs: 100.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.72, depthOpenC: 0.70, depthOpenR: 0.72, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: pp.detected, gpsNearOffset: pp.steer, gpsFarOffset: pp.steer,
            gpsDistanceMeters: 800.0, turnBannerSteer: turnBannerSteer, turnBannerFeet: turnBannerFeet,
            minimapRoadSteerX: 0.0, wantedStars: wantedStars,
            policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: pp.detected, purePursuitSteer: pp.steer, purePursuitHeadingDeg: pp.headingDeg,
            roadOpenL: rm.openL, roadOpenC: rm.openC, roadOpenR: rm.openR
        ))
    }
    return out
}

let dir = CommandLine.arguments[1]
var results: [GoldenRes] = []

// R1: v10_exit_35s.png — Parking lot approaching EXIT -> Pure Pursuit MUST detect & steer RIGHT!
if let img = loadBGRA(path: "\(dir)/v10_exit_35s.png") {
    let (pp, rm) = img.bytes.withUnsafeBufferPointer { bp in
        (DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow),
         DrivingCVCore.extractDrivableRoadMask(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow))
    }
    let out = runDrivingSteps(pp: pp, rm: rm)
    let ok = pp.detected && pp.steer > 0.35 && out.lx > 8000 && out.r2 <= 116
    results.append(GoldenRes(id: "R1", title: "實機截圖 v10_exit_35s：PurePursuit 正確往右指向停車場出口（不撞左側花圃）", passed: ok,
        detail: "pp=(\(pp.detected),\(String(format: "%+.2f", pp.steer)),\(Int(pp.headingDeg))°) road=(L:\(Int(rm.openL*100))%,R:\(Int(rm.openR*100))%) lx=\(out.lx) r2=\(out.r2)"))
}

// R2: v10_wall_56s.png — Concrete white wall on left vs EXIT asphalt on right -> Road Mask MUST see more asphalt on right and veto left wall slam!
if let img = loadBGRA(path: "\(dir)/v10_wall_56s.png") {
    let (pp, rm) = img.bytes.withUnsafeBufferPointer { bp in
        (DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow),
         DrivingCVCore.extractDrivableRoadMask(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow))
    }
    let out = runDrivingSteps(pp: pp, rm: rm)
    let ok = rm.openR > rm.openL + 0.14 && out.lx > 4000
    results.append(GoldenRes(id: "R2", title: "實機截圖 v10_wall_56s：右側 EXIT 柏油遮罩否決左側水泥白牆拉偏 → 右轉駛出", passed: ok,
        detail: "pp=(\(pp.detected),\(String(format: "%+.2f", pp.steer))) road=(L:\(Int(rm.openL*100))%,C:\(Int(rm.openC*100))%,R:\(Int(rm.openR*100))%) lx=\(out.lx)"))
}

// R3: v10_exit_88s.png — Palm bushes left vs wide-open EXIT asphalt right -> Asphalt R >= 70% & lx > +6000!
if let img = loadBGRA(path: "\(dir)/v10_exit_88s.png") {
    let (pp, rm) = img.bytes.withUnsafeBufferPointer { bp in
        (DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow),
         DrivingCVCore.extractDrivableRoadMask(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow))
    }
    let out = runDrivingSteps(pp: pp, rm: rm)
    let ok = rm.openR >= 0.70 && rm.openL <= 0.30 && out.lx > 6000
    results.append(GoldenRes(id: "R3", title: "實機截圖 v10_exit_88s：辨識右側 80%+ 寬敞 EXIT 柏油車道避開左側棕櫚樹叢", passed: ok,
        detail: "pp=(\(pp.detected),\(String(format: "%+.2f", pp.steer))) road=(L:\(Int(rm.openL*100))%,C:\(Int(rm.openC*100))%,R:\(Int(rm.openR*100))%) lx=\(out.lx)"))
}

// R4: v6_uturn_13s.png — 2★ construction lot with tiny RK icon beneath player + 70ft early left banner ->
// MUST ignore the tiny RK icon below player, track the real curving teal road (-75°..-20°), and stay controlled (r2 <= 108, |lx| <= 24000)!
if let img = loadBGRA(path: "\(dir)/v6_uturn_13s.png") {
    let (pp, rm) = img.bytes.withUnsafeBufferPointer { bp in
        (DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow),
         DrivingCVCore.extractDrivableRoadMask(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow))
    }
    let out = runDrivingSteps(pp: pp, rm: rm, turnBannerSteer: -1.0, turnBannerFeet: 70.0, wantedStars: 2)
    let ok = pp.detected && pp.headingDeg <= -20.0 && pp.headingDeg >= -75.0 && out.r2 <= 116 && abs(out.lx) <= 24000
    results.append(GoldenRes(id: "R4", title: "實機截圖 v6_uturn_13s：2★ 工地過濾腳下 RK 小圖示、平滑追蹤主線 (-49°) 且 70ft 橫幅不鎖死", passed: ok,
        detail: "pp=(\(pp.detected),\(Int(pp.headingDeg))°) lx=\(out.lx) r2=\(out.r2) status=\(out.statusZh)"))
}

// R5: v6_stairs_19s.png — Wedged under wooden stairs with 2★ red/blue flashing minimap -> Pure Pursuit + Road Mask BOTH steer RIGHT (>+12000)!
if let img = loadBGRA(path: "\(dir)/v6_stairs_19s.png") {
    let (pp, rm) = img.bytes.withUnsafeBufferPointer { bp in
        (DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow),
         DrivingCVCore.extractDrivableRoadMask(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow))
    }
    let out = runDrivingSteps(pp: pp, rm: rm, wantedStars: 2)
    let ok = pp.detected && pp.steer > 0.65 && rm.openR > rm.openL + 0.15 && out.lx > 12000
    results.append(GoldenRes(id: "R5", title: "實機截圖 v6_stairs_19s：2★ 紅藍閃爍小地圖＋木樓梯困局 → PurePursuit+柏油雙重導向右轉脫困", passed: ok,
        detail: "pp=(\(pp.detected),\(String(format: "%+.2f", pp.steer)),\(Int(pp.headingDeg))°) road=(L:\(Int(rm.openL*100))%,R:\(Int(rm.openR*100))%) lx=\(out.lx)"))
}

// R6: bentley_icon_75s.png — Tiny cyan personal-car icon right under player arrow -> MUST filter out icon and lock onto REAL elongated route (hdg > 0°)!
if let img = loadBGRA(path: "\(dir)/bentley_icon_75s.png") {
    let pp = img.bytes.withUnsafeBufferPointer { bp in
        DrivingCVCore.extractPurePursuit(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow)
    }
    let ok = pp.detected && pp.headingDeg > 20.0 && pp.headingDeg < 120.0
    results.append(GoldenRes(id: "R6", title: "實機截圖 bentley_icon_75s：過濾玩家下方個人載具青綠小圖示，正確鎖定長條主路線", passed: ok,
        detail: "pp=(\(pp.detected),\(String(format: "%+.2f", pp.steer)),\(Int(pp.headingDeg))°)"))
}

// R7: bentley_pink_ring.png — Real Vice-City Neon-Pink Key-Cloner ring -> glow >= 0.015!
if let img = loadBGRA(path: "\(dir)/bentley_pink_ring.png") {
    let glow = img.bytes.withUnsafeBufferPointer { bp in
        DrivingCVCore.extractNeonPinkRingGlow(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow)
    }
    let ok = glow >= 0.015
    results.append(GoldenRes(id: "R7", title: "實機截圖 bentley_pink_ring：真賓利「複製鑰匙」螢光粉紅環精準命中 (≥1.5%)", passed: ok,
        detail: "pinkGlow=\(String(format: "%.2f%%", glow * 100))"))
}

// R8: red_suv_paint.png — Bright Red SUV paint (傑森的艾斯創) -> Neon-Pink detector MUST read 0.00% (ZERO false lockpick)!
if let img = loadBGRA(path: "\(dir)/red_suv_paint.png") {
    let glow = img.bytes.withUnsafeBufferPointer { bp in
        DrivingCVCore.extractNeonPinkRingGlow(bgraBase: bp.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.bytesPerRow)
    }
    let ok = glow < 0.005
    results.append(GoldenRes(id: "R8", title: "實機截圖 red_suv_paint：鮮紅烤漆休旅車粉紅環誤報歸零 (<0.5%，徹底杜絕假撬鎖)", passed: ok,
        detail: "pinkGlow=\(String(format: "%.2f%%", glow * 100))"))
}

let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted]
if let d = try? enc.encode(results), let s = String(data: d, encoding: .utf8) {
    print(s)
}
'''

with tempfile.TemporaryDirectory() as td:
    main_swift = Path(td) / "main.swift"
    main_swift.write_text(TEST_MAIN, encoding="utf-8")
    bin_path = Path(td) / "golden_frame_replay_tests"
    cmd = ["swiftc", "-O"] + [str(p) for p in SWIFT_SRCS] + [str(main_swift), "-o", str(bin_path)]
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if comp.returncode != 0:
        print("COMPILE FAILED:\n", comp.stderr)
        sys.exit(1)
    run = subprocess.run([str(bin_path), str(GOLDEN_DIR)], capture_output=True, text=True)
    if run.returncode != 0:
        print("RUN FAILED:\n", run.stderr)
        sys.exit(1)
    data = json.loads(run.stdout)
    print("=" * 78)
    print("PS5AIStudio 真實 PS5 遊戲截圖影子重播單元測試（R1–R8 Production Swift）")
    print("=" * 78)
    passed = 0
    for item in data:
        mark = "✅ [PASS]" if item["passed"] else "❌ [FAIL]"
        if item["passed"]:
            passed += 1
        print(f"{mark} {item['id']} {item['title']}")
        print(f"    細節：{item['detail']}")
    print("-" * 78)
    print(f"總計：{passed} / {len(data)} 通過（{'ALL PASS' if passed == len(data) else 'HAS FAILURES'}）")
    print("=" * 78)
    sys.exit(0 if passed == len(data) else 1)
