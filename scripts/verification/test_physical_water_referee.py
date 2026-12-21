#!/usr/bin/env python3
"""
Deterministic & Real-Screenshot Verification for Production Swift `OccupancyBEVMapper.evaluatePhysicalWaterReferee`.
Compiles the real production Swift file directly and tests:
  1. Dry road + bright cyan GPS navigation route line (must VETO)
  2. Blue-painted vertical building wall + translucent minimap bleed-through (must VETO)
  3. Driving on an elevated bridge over bay water (must VETO false water-ahead)
  4. Real harbor/bay water with horizontal wave ripples (must ALLOW)
  5. Optional real PS5 screenshots in /tmp if present (100% parity with live capture)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OCC_SWIFT = ROOT / "Sources/PS5GeminiAgent/Native/OccupancyBEVMapper.swift"

HARNESS_SWIFT = r"""
import Foundation
import CoreVideo
import CoreGraphics
import ImageIO

// Minimal stub types so OccupancyBEVMapper.swift compiles standalone against production code!
public struct DetectedSceneObject: Sendable {
    public let label: String
    public let confidence: Double
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
}
public struct TraversabilitySnapshot: Sendable {
    public let stairsScore: Double
    public let wallBlockScore: Double
}
public struct FSDDetectedObstacle: Sendable {
    public let source: String
    public let label: String
    public let x1: Double
    public let y1: Double
    public let x2: Double
    public let y2: Double
    public let distM: Double
    public let lateralM: Double
    public let widthM: Double
}

func makeBGRA(width: Int = 960, height: Int = 540, fill: (Int, Int) -> (UInt8, UInt8, UInt8)) -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, nil, &pb)
    let buf = pb!
    CVPixelBufferLockBaseAddress(buf, [])
    defer { CVPixelBufferUnlockBaseAddress(buf, []) }
    let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
    let bpr = CVPixelBufferGetBytesPerRow(buf)
    for y in 0..<height {
        let row = y * bpr
        for x in 0..<width {
            let (b, g, r) = fill(x, y)
            let off = row + x * 4
            base[off + 0] = b
            base[off + 1] = g
            base[off + 2] = r
            base[off + 3] = 255
        }
    }
    return buf
}

func loadBGRA(_ path: String) -> CVPixelBuffer? {
    guard FileManager.default.fileExists(atPath: path),
          let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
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
        data: CVPixelBufferGetBaseAddress(buf),
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(buf),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    ) {
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    }
    return buf
}

@main
struct WaterRefereeTestMain {
    static func main() {
        var passed = 0
        var total = 0

        func check(_ name: String, _ pb: CVPixelBuffer, isDriving: Bool, expect: Bool) {
            total += 1
            let t0 = CFAbsoluteTimeGetCurrent()
            let r = OccupancyBEVMapper.evaluatePhysicalWaterReferee(pixelBuffer: pb, isDriving: isDriving)
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let ok = (r.allowed == expect)
            if ok { passed += 1 }
            let tag = ok ? "PASS" : "FAIL"
            let padName = name.padding(toLength: 30, withPad: " ", startingAt: 0)
            let mmStr = String(format: "%5.1f%%", r.mmWaterPct * 100.0)
            let ggStr = String(format: "%4.2f", r.gyGx)
            let msStr = String(format: "%.2fms", ms)
            print("[\(tag)] \(padName) -> allowed=\(r.allowed) (expect=\(expect)) mm=\(mmStr) gy/gx=\(ggStr) (\(msStr))")
        }

        // 1. Dry road + bright cyan GPS navigation line
        check("SYN:dry_road_cyan_gps", makeBGRA { x, y in
            if x >= 20 && x <= 210 && y >= 400 && y <= 515 {
                if abs(x - 110) <= 6 { return (205, 235, 55) }
                return (125, 125, 125)
            }
            return (90, 92, 95)
        }, isDriving: true, expect: false)

        // 2. Blue-painted vertical wall + translucent minimap bleed-through
        check("SYN:blue_wall_minimap_bleed", makeBGRA { x, y in
            if x >= 20 && x <= 210 && y >= 400 && y <= 515 { return (206, 196, 164) }
            let stripe: UInt8 = (x % 24 < 3) ? 140 : 195
            return (stripe, UInt8(Int(stripe) - 18), 85)
        }, isDriving: false, expect: false)

        // 3. Bridge over bay water while driving (asphalt ahead -> must veto water obstacle)
        check("SYN:driving_bridge_over_bay", makeBGRA { x, y in
            if x >= 20 && x <= 210 && y >= 400 && y <= 515 { return (152, 141, 95) }
            let tex: UInt8 = ((x + y) % 7 == 0) ? 102 : 96
            return (tex, tex, tex)
        }, isDriving: true, expect: false)

        // 4. Real harbor water with horizontal ripples
        check("SYN:real_harbor_ripples", makeBGRA { x, y in
            if x >= 20 && x <= 210 && y >= 400 && y <= 515 { return (152, 141, 95) }
            let wave: UInt8 = ((y / 2) % 2 == 0) ? 145 : 85
            return (wave, wave, UInt8(max(30, Int(wave) - 25)))
        }, isDriving: false, expect: true)

        // 5. Real captured PS5 screenshots (when available locally)
        let realCases: [(String, String, Bool, Bool)] = [
            ("REAL:live_cur(blue_door)", "/tmp/live_current_check.jpg", false, false),
            ("REAL:test_hd(gps_cyan)", "/tmp/test_hd.jpg", true, false),
            ("REAL:r1_75(blue_paint_wall)", "/tmp/r1_75.jpg", false, false),
            ("REAL:r1_05(busted_bw)", "/tmp/r1_05.jpg", false, false),
            ("REAL:daylight_loading", "/tmp/daylight_loaded.jpg", false, false),
            ("REAL:r1_92(city_road)", "/tmp/r1_92.jpg", true, false),
            ("REAL:harbor_raw86(TRUE_WET)", "/tmp/real_harbor_raw86.jpg", false, true),
        ]
        for (lbl, p, drv, exp) in realCases {
            if let pb = loadBGRA(p) {
                check(lbl, pb, isDriving: drv, expect: exp)
            }
        }

        print("=== Production Swift PhysicalWaterReferee: \(passed)/\(total) PASSED ===")
        exit(passed == total ? 0 : 1)
    }
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="water_ref_test_") as td:
        main_swift = Path(td) / "main.swift"
        out_bin = Path(td) / "water_ref_test"
        main_swift.write_text(HARNESS_SWIFT, encoding="utf-8")
        cmd = [
            "swiftc", "-O", "-parse-as-library",
            str(main_swift),
            str(ROOT / "Sources/PS5GeminiAgent/Contracts/BEVTuningStore.swift"),
            str(OCC_SWIFT),
            "-o", str(out_bin),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("Compile failed:\n", res.stderr)
            return 1
        run = subprocess.run([str(out_bin)], text=True)
        return run.returncode


if __name__ == "__main__":
    sys.exit(main())
