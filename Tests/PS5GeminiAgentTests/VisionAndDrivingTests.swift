import CoreGraphics
import Foundation
import Testing
@testable import PS5GeminiAgent

@Suite("VisionPreprocessor & Driving Guard Tests")
struct VisionAndDrivingTests {
    private func makeSolidCGImage(width: Int, height: Int, r: CGFloat, g: CGFloat, b: CGFloat) -> CGImage {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        ctx.setFillColor(red: r, green: g, blue: b, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return ctx.makeImage()!
    }

    @Test("Pixel diff is 0 for identical frames and high for contrasting frames")
    func pixelDiffAccuracy() {
        let blackA = makeSolidCGImage(width: 320, height: 180, r: 0, g: 0, b: 0)
        let blackB = makeSolidCGImage(width: 320, height: 180, r: 0, g: 0, b: 0)
        let white = makeSolidCGImage(width: 320, height: 180, r: 1, g: 1, b: 1)

        #expect(VisionPreprocessor.computePixelDiff(previous: blackA, current: blackB) == 0.0)
        #expect(VisionPreprocessor.computePixelDiff(previous: blackA, current: white) > 0.9)
    }

    @Test("Composite driving frame stitches minimap + road view into valid JPEG")
    func compositeFrameProducesValidJPEG() {
        let img = makeSolidCGImage(width: 1280, height: 720, r: 0.2, g: 0.4, b: 0.6)
        let data = VisionPreprocessor.makeCompositeDrivingFrame(from: img, quality: 0.65)
        #expect(data != nil)
        if let data {
            #expect(data.count > 1000)
            // JPEG SOI magic bytes 0xFF 0xD8
            #expect(data[0] == 0xFF)
            #expect(data[1] == 0xD8)
        }
    }

    @Test("Cornering throttle cap limits R2 during hard turns while preserving simultaneous steering")
    func corneringThrottleCap() {
        let out = DrivingPhysicsGuard.computeOutput(
            scene: "driving",
            throttle: "full_gas",
            steer: "hard_left",
            obstacle: "clear",
            button: "none"
        )
        #expect(out.leftX == -30500)
        #expect(out.r2State == DrivingPhysicsGuard.hardTurnMaxR2)
        #expect(out.r2State <= 128)
        #expect(out.corneringCapped == true)
    }

    @Test("Blocked wall obstacle cuts gas to moderate protective brake, and allows full reverse when requested")
    func obstacleOverridesGasToReverse() {
        let out = DrivingPhysicsGuard.computeOutput(
            scene: "driving",
            throttle: "full_gas",
            steer: "straight",
            obstacle: "blocked_wall",
            button: "none"
        )
        #expect(out.r2State == 0)
        #expect(out.l2State == 110)

        let revOut = DrivingPhysicsGuard.computeOutput(
            scene: "driving",
            throttle: "reverse",
            steer: "straight",
            obstacle: "blocked_wall",
            button: "none"
        )
        #expect(revOut.r2State == 0)
        #expect(revOut.l2State == 255)
    }

    @Test("StuckWatchdog triggers reverse macro after 1.5s of low pixel diff and releases after 0.85s")
    func watchdogTriggerAndRelease() {
        var dog = StuckWatchdog(pixelDiffThreshold: 0.016, triggerSeconds: 1.5, reverseDuration: 0.85)

        // 7 ticks * 0.2s = 1.4s -> not triggered yet
        for _ in 0..<7 {
            let cmd = dog.update(dt: 0.2, pixelDiff: 0.005, isCommandingMovement: true)
            #expect(cmd == nil)
        }

        // 8th tick -> 1.6s >= 1.5s -> triggers unstuck macro!
        let triggered = dog.update(dt: 0.2, pixelDiff: 0.005, isCommandingMovement: true)
        #expect(triggered != nil)
        #expect(triggered?.r2State == 0)
        #expect(triggered?.l2State == 255)
        #expect(abs(Int(triggered?.leftX ?? 0)) == 32000)

        // Advance past reverseDuration (0.85s) -> hands control back to AI
        _ = dog.update(dt: 0.5, pixelDiff: 0.005, isCommandingMovement: true)
        let finished = dog.update(dt: 0.4, pixelDiff: 0.005, isCommandingMovement: true)
        #expect(finished == nil)
        #expect(dog.isUnstuckActive == false)
    }

    @Test("MinimapHSVPIDController detects GTA yellow/purple GPS line in HSV and steers smoothly toward it")
    func hsvPIDSteersTowardYellowGPSRoute() {
        // Create a 640x360 synthetic frame with a bright GTA yellow GPS route on the LEFT side of the bottom-left minimap
        let w = 640, h = 360
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        ctx.setFillColor(red: 0.1, green: 0.1, blue: 0.12, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))

        // Note: CGContext origin is bottom-left! Bottom-left minimap in top-down coords (y: 0.72...0.97)
        // corresponds to CGContext y: 0.03*h ... 0.28*h. Draw yellow route on the LEFT half of the minimap.
        ctx.setFillColor(red: 0.96, green: 0.82, blue: 0.12, alpha: 1.0)
        ctx.fill(CGRect(x: 20, y: 45, width: 22, height: 42))

        let img = ctx.makeImage()!
        var pid = MinimapHSVPIDController()
        let out = pid.step(cgImage: img, dt: 0.033)

        #expect(out.gpsDetected == true)
        #expect(out.nearOffset < -0.15)
        #expect(out.leftX < -5000)
        #expect(out.r2Throttle > 0)
    }

    @Test("TelemetryDatabase persists timestamped log rows into SQLite")
    func telemetryDatabaseWritesRows() {
        let tmpPath = "/tmp/ps5_gemini_test_\(UUID().uuidString).sqlite"
        defer { try? FileManager.default.removeItem(atPath: tmpPath) }

        let db = TelemetryDatabase(path: tmpPath)
        db.log(TelemetryLogEntry(
            source: "fast_loop",
            step: 1,
            model: "local-hsv-pid-60fps",
            scene: "on_foot",
            latencyMs: 2,
            r2: 0,
            leftY: -28000,
            summary: "unit test row"
        ))
        db.flushSync()
        #expect(db.rowCount() == 1)
    }

    @Test("LockpickPrecisionController ignores faint noise, slows on warm approach, backtracks on overshoot, and locks dead-center")
    func lockpickPrecisionControllerClosedLoop() {
        var ctrl = LockpickPrecisionController()
        ctrl.reset(startingAngle: 0.0)

        // 1. Search phase with zero / sub-threshold noise (< 0.010) advances steadily
        let s1 = ctrl.step(redGlow: 0.0)
        #expect(s1.phase == .search)
        #expect(ctrl.angle > 0.01)
        let sNoise = ctrl.step(redGlow: 0.008)
        #expect(sNoise.phase == .search)

        // 2. Genuine warm red glow (>= 0.010) triggers 5x slowdown (fineApproach)
        let s2 = ctrl.step(redGlow: 0.012)
        #expect(s2.phase == .fineApproach)
        let aBeforeClimb = ctrl.angle
        _ = ctrl.step(redGlow: 0.020) // New peak (>= 1.4 * approachThreshold)!
        let peakAngle = ctrl.peakAngle
        #expect(ctrl.angle - aBeforeClimb < 0.01)

        // 3. Glow drops below 80% of peak after overshoot -> reverses into backtrackToPeak
        let s3 = ctrl.step(redGlow: 0.011)
        #expect(s3.phase == .backtrackToPeak)

        // 4. Reaches peakAngle -> locks dead-center in lockedHold with zero drift
        let s4 = ctrl.step(redGlow: 0.018)
        #expect(s4.phase == .lockedHold)
        #expect(abs(ctrl.angle - peakAngle) < 0.001)
    }
}
