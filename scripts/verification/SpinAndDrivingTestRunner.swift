import Foundation

struct TestCaseResult: Encodable {
    let id: String
    let group: String
    let title: String
    let passed: Bool
    let detail: String
}

final class TestSuite {
    private(set) var results: [TestCaseResult] = []

    func run(id: String, group: String, title: String, _ body: () -> (Bool, String)) {
        let (ok, detail) = body()
        results.append(TestCaseResult(id: id, group: group, title: title, passed: ok, detail: detail))
    }

    func emitJSONAndExit() -> Never {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(results), let json = String(data: data, encoding: .utf8) {
            print(json)
        } else {
            fputs("Failed to encode test results as JSON\n", stderr)
            exit(2)
        }
        let allPassed = results.allSatisfy { $0.passed }
        exit(allPassed ? 0 : 1)
    }
}

/// Deterministic SplitMix64 hash for non-periodic synthetic visual scenes.
func splitMix64(_ x: UInt64) -> UInt64 {
    var z = x &+ 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}

/// Deterministic 192B (16x12) world descriptor that progresses continuously along a straight street:
/// smoothly interpolates between unique deterministic street blocks every 0.8s so adjacent frames
/// vary smoothly while frames >= 1.8s apart never repeat (non-periodic, low loop-closure similarity).
func linearWalkDescriptor(stepIndex: Int) -> [UInt8] {
    let blockTicks = 48.0 // 0.8s per distinct city block at 60Hz
    let pos = Double(stepIndex) / blockTicks
    let b0 = UInt64(floor(pos))
    let b1 = b0 &+ 1
    let alpha = pos - floor(pos)

    var buf = [UInt8](repeating: 0, count: 192)
    for i in 0..<192 {
        let h0 = Double(splitMix64((b0 &* 1009) &+ UInt64(i) &+ 17) & 0xFF)
        let h1 = Double(splitMix64((b1 &* 1009) &+ UInt64(i) &+ 17) & 0xFF)
        let v = h0 * (1.0 - alpha) + h1 * alpha
        buf[i] = UInt8(max(0, min(255, Int(v.rounded()))))
    }
    return buf
}

/// Deterministic 64B (8x8) minimap patch translating continuously into new city blocks.
func translatingMinimapPatch(stepIndex: Int) -> [UInt8] {
    let blockTicks = 60.0 // 1.0s per minimap grid shift
    let pos = Double(stepIndex) / blockTicks
    let b0 = UInt64(floor(pos))
    let b1 = b0 &+ 1
    let alpha = pos - floor(pos)

    var buf = [UInt8](repeating: 0, count: 64)
    for i in 0..<64 {
        let h0 = Double(splitMix64((b0 &* 2027) &+ UInt64(i) &+ 999) & 0xFF)
        let h1 = Double(splitMix64((b1 &* 2027) &+ UInt64(i) &+ 999) & 0xFF)
        let v = h0 * (1.0 - alpha) + h1 * alpha
        buf[i] = UInt8(max(0, min(255, Int(v.rounded()))))
    }
    return buf
}

/// Deterministic periodic 360-degree panorama descriptor that loops back to the exact same appearance
/// every `periodSec` seconds (simulates spinning in place 360 degrees).
func periodicSpinDescriptor(elapsedSec: Double, periodSec: Double = 2.5) -> [UInt8] {
    var buf = [UInt8](repeating: 0, count: 192)
    let theta = (elapsedSec / periodSec) * 2.0 * Double.pi
    for i in 0..<192 {
        let x = Double(i % 16)
        let y = Double(i / 16)
        let v = 127.5
            + 75.0 * sin(x * 0.42 + theta)
            + 40.0 * cos(y * 0.50 - theta * 2.0)
        buf[i] = UInt8(max(0, min(255, Int(v.rounded()))))
    }
    return buf
}

/// Stationary 64B minimap patch (player spinning or oscillating in place with zero translation).
func staticMinimapPatch() -> [UInt8] {
    var buf = [UInt8](repeating: 0, count: 64)
    for i in 0..<64 {
        buf[i] = UInt8((i * 19 + 40) % 256)
    }
    return buf
}

/// Stationary 192B world descriptor (paused/frozen screen or oscillating over nearly identical view).
func staticWorldDescriptor(jitterAmp: Int = 0, phaseSign: Int = 1) -> [UInt8] {
    var buf = [UInt8](repeating: 0, count: 192)
    for i in 0..<192 {
        let base = (i * 29 + 73) % 240 + 8
        let val = base + jitterAmp * phaseSign * ((i % 2 == 0) ? 1 : -1)
        buf[i] = UInt8(max(0, min(255, val)))
    }
    return buf
}

func makeInput(
    nowTs: TimeInterval,
    dt: Double = 1.0 / 60.0,
    fsm: String = "on_foot",
    microGoalID: String = "explore",
    isDrivingConfirmed: Bool = false,
    wantedStars: Int = 0,
    policeAlert: Bool = false,
    policeZoneRatio: Double = 0.0,
    policeCentroidX: Double = 0.0,
    policeCentroidY: Double = 0.0,
    policeEscapeSteerX: Double = 0.0,
    depthOpenL: Double = 0.65,
    depthOpenC: Double = 0.72,
    depthOpenR: Double = 0.65,
    gpsDetected: Bool = false,
    gpsNearOffset: Double = 0.0,
    gpsFarOffset: Double = 0.0,
    pixelDiff: Double = 0.04,
    frontCollisionRisk: Bool = false,
    damageVignette: Double = 0.0,
    edgeThreat: String = "none",
    gunshotDetected: Bool = false,
    healthDropped: Bool = false,
    minimapRoadLeft: Double = 0.33,
    minimapRoadCenter: Double = 0.33,
    minimapRoadRight: Double = 0.33,
    minimapRoadSteerX: Double = 0.0,
    compassYawDelta: Double = 0.0,
    lateralFlow: Double = 0.0,
    prevCmdLX: Double = 0.0,
    prevCmdRX: Double = 0.0,
    lumaDescriptor: [UInt8] = [],
    minimapPatch: [UInt8] = []
) -> UnifiedS0FSMController.Input {
    UnifiedS0FSMController.Input(
        nowTs: nowTs,
        dt: dt,
        fsm: fsm,
        microGoalID: microGoalID,
        isDrivingConfirmed: isDrivingConfirmed,
        wantedStars: wantedStars,
        policeAlert: policeAlert,
        policeZoneRatio: policeZoneRatio,
        policeCentroidX: policeCentroidX,
        policeCentroidY: policeCentroidY,
        policeEscapeSteerX: policeEscapeSteerX,
        depthOpenL: depthOpenL,
        depthOpenC: depthOpenC,
        depthOpenR: depthOpenR,
        gpsDetected: gpsDetected,
        gpsNearOffset: gpsNearOffset,
        gpsFarOffset: gpsFarOffset,
        pixelDiff: pixelDiff,
        frontCollisionRisk: frontCollisionRisk,
        damageVignette: damageVignette,
        edgeThreat: edgeThreat,
        gunshotDetected: gunshotDetected,
        healthDropped: healthDropped,
        minimapRoadLeft: minimapRoadLeft,
        minimapRoadCenter: minimapRoadCenter,
        minimapRoadRight: minimapRoadRight,
        minimapRoadSteerX: minimapRoadSteerX,
        compassYawDelta: compassYawDelta,
        lateralFlow: lateralFlow,
        prevCmdLX: prevCmdLX,
        prevCmdRX: prevCmdRX,
        lumaDescriptor: lumaDescriptor,
        minimapPatch: minimapPatch
    )
}

@main
struct SpinAndDrivingTestRunner {
    static func main() {
        let suite = TestSuite()
        let dt = 1.0 / 60.0

        // =====================================================================
        // S1: 正常直線步行（描述符持續變化、compassYawDelta≈0）6s 零誤報
        // =====================================================================
        suite.run(
            id: "S1",
            group: "S1",
            title: "正常直線步行 6 秒（描述符持續變化、compassYawDelta≈0）isSpinning 全程為 false"
        ) {
            let detector = SpinInPlaceDetector()
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 10.0
            var everSpinning = false
            var maxScore = 0.0
            var maxSim = 0.0
            var fsmBrokeSpin = false

            for i in 0..<360 { // 6.0s at 60 Hz
                t += dt
                let desc = linearWalkDescriptor(stepIndex: i)
                let mm = translatingMinimapPatch(stepIndex: i)
                let yawJitter = (i % 2 == 0) ? 0.01 : -0.01
                let ev = detector.update(SpinInPlaceDetector.Sample(
                    nowTs: t,
                    pixelDiff: 0.038,
                    lateralFlow: 0.0,
                    compassYawDelta: yawJitter,
                    cmdLX: 0.0,
                    cmdRX: 0.0,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))
                if ev.isSpinning { everSpinning = true }
                maxScore = max(maxScore, ev.spinScore)
                maxSim = max(maxSim, ev.loopClosureSimilarity)

                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    pixelDiff: 0.038,
                    compassYawDelta: yawJitter,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))
                if out.obstaclePhase == .breakSpin || out.spinDetectedThisTick {
                    fsmBrokeSpin = true
                }
            }

            let ok = !everSpinning && !fsmBrokeSpin && fsm.spinBreakCount == 0
            let detail = ok
                ? String(format: "6.0s (360 ticks) 直線步行 isSpinning 全程 false、spinBreakCount=0（峰值 spinScore=%.3f, loopSim=%.3f）", maxScore, maxSim)
                : String(format: "失敗：everSpinning=%@ fsmBrokeSpin=%@ spinBreakCount=%d maxScore=%.3f maxSim=%.3f", "\(everSpinning)", "\(fsmBrokeSpin)", fsm.spinBreakCount, maxScore, maxSim)
            return (ok, detail)
        }

        // =====================================================================
        // S2: 畫面靜止／暫停（avgMotion=0.004、描述符完全一樣）6s 零誤報
        // =====================================================================
        suite.run(
            id: "S2",
            group: "S2",
            title: "畫面靜止／暫停 6 秒（avgMotion=0.004、描述符相同）isSpinning 全程為 false"
        ) {
            let detector = SpinInPlaceDetector()
            let fsm = UnifiedS0FSMController()
            let frozenDesc = staticWorldDescriptor()
            let frozenMM = staticMinimapPatch()
            var t: TimeInterval = 20.0
            var everSpinning = false
            var nonZeroScore = false
            var fsmBrokeSpin = false

            for _ in 0..<360 { // 6.0s at 60 Hz
                t += dt
                let ev = detector.update(SpinInPlaceDetector.Sample(
                    nowTs: t,
                    pixelDiff: 0.004,
                    lateralFlow: 0.0,
                    compassYawDelta: 0.0,
                    cmdLX: 0.0,
                    cmdRX: 0.8, // Even with stick input, static screen must NEVER be classified as spinning!
                    lumaDescriptor: frozenDesc,
                    minimapPatch: frozenMM
                ))
                if ev.isSpinning { everSpinning = true }
                if ev.spinScore > 0.0 { nonZeroScore = true }

                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.70, depthOpenC: 0.70, depthOpenR: 0.70,
                    pixelDiff: 0.004,
                    prevCmdRX: 0.8,
                    lumaDescriptor: frozenDesc,
                    minimapPatch: frozenMM
                ))
                if out.obstaclePhase == .breakSpin || out.spinDetectedThisTick {
                    fsmBrokeSpin = true
                }
            }

            let ok = !everSpinning && !nonZeroScore && !fsmBrokeSpin && fsm.spinBreakCount == 0
            let detail = ok
                ? "6.0s (360 ticks) 靜止畫面（pixelDiff=0.004、描述符完全相同）isSpinning 全程 false、spinScore 全程 0.0、spinBreakCount=0"
                : "失敗：everSpinning=\(everSpinning) nonZeroScore=\(nonZeroScore) fsmBrokeSpin=\(fsmBrokeSpin) spinBreakCount=\(fsm.spinBreakCount)"
            return (ok, detail)
        }

        // =====================================================================
        // S3: 原地 360° 轉圈 → 觸發 isSpinning + .breakSpin（前 0.45s 反向開闊、後 1.75s 直線衝刺、5.5s 冷卻不重觸）
        // =====================================================================
        suite.run(
            id: "S3",
            group: "S3",
            title: "原地 360° 轉圈（高 pixelDiff=0.045 + compassYawDelta=+0.5 + 2.5s 視覺閉環）→ .breakSpin 兩階段動作與 5.5s 冷卻"
        ) {
            let detector = SpinInPlaceDetector()
            let fsm = UnifiedS0FSMController()
            let mm = staticMinimapPatch()
            let t0: TimeInterval = 50.0
            var t = t0

            var detectorTriggered = false
            var detectorPeakSim = 0.0
            var detectorDominantDir = 0.0

            var breakTriggerTs: TimeInterval = -1
            var phase1Checked = false
            var phase1AllOppositeLeft = true   // spinning right (+1) -> opposite open side is left (lx < 0, rx < 0)
            var phase1AllSprint = true
            var phase2Checked = false
            var phase2AllStraightSprint = true // rx=0, lx=0, ly=-31000, holdCross=true, r2=0, l2=0
            var breakEndedTs: TimeInterval = -1
            var retriggeredInCooldown = false

            // Run up to 12 seconds total to observe trigger (~2.5-2.9s), 2.2s breakSpin, and 5.5s cooldown
            for _ in 0..<720 {
                t += dt
                let elapsed = t - t0
                let desc = periodicSpinDescriptor(elapsedSec: elapsed, periodSec: 2.5)

                if !detectorTriggered {
                    let ev = detector.update(SpinInPlaceDetector.Sample(
                        nowTs: t,
                        pixelDiff: 0.045,
                        lateralFlow: -0.35,
                        compassYawDelta: 0.50,
                        cmdLX: 0.20,
                        cmdRX: 0.70,
                        lumaDescriptor: desc,
                        minimapPatch: mm
                    ))
                    detectorPeakSim = max(detectorPeakSim, ev.loopClosureSimilarity)
                    if ev.isSpinning {
                        detectorTriggered = true
                        detectorDominantDir = ev.dominantSpinDir
                    }
                }

                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.75, depthOpenC: 0.72, depthOpenR: 0.65,
                    pixelDiff: 0.045,
                    compassYawDelta: 0.50,
                    lateralFlow: -0.35,
                    prevCmdLX: 0.20,
                    prevCmdRX: 0.70,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))

                if out.spinDetectedThisTick {
                    if breakTriggerTs < 0 {
                        breakTriggerTs = t
                    } else if (t - breakTriggerTs) < 5.5 {
                        retriggeredInCooldown = true
                    }
                }

                if breakTriggerTs > 0 {
                    let sinceTrig = t - breakTriggerTs
                    if sinceTrig < 0.44 {
                        phase1Checked = true
                        if !(out.obstaclePhase == .breakSpin && out.lx < 0 && out.rx < 0) {
                            phase1AllOppositeLeft = false
                        }
                        if !(out.ly == -31000 && out.holdCross && out.r2 == 0 && out.l2 == 0) {
                            phase1AllSprint = false
                        }
                    } else if sinceTrig >= 0.46 && sinceTrig < 2.18 {
                        phase2Checked = true
                        if !(out.obstaclePhase == .breakSpin && out.rx == 0 && out.lx == 0 && out.ly == -31000 && out.holdCross && out.r2 == 0 && out.l2 == 0) {
                            phase2AllStraightSprint = false
                        }
                    } else if sinceTrig >= 2.25 && sinceTrig < 5.45 {
                        if breakEndedTs < 0 && out.obstaclePhase == .clear {
                            breakEndedTs = t
                        }
                        if out.obstaclePhase == .breakSpin || out.spinDetectedThisTick {
                            retriggeredInCooldown = true
                        }
                    }
                    if sinceTrig >= 5.45 {
                        break
                    }
                }
            }

            let ok = detectorTriggered
                && detectorPeakSim >= 0.90
                && detectorDominantDir > 0
                && breakTriggerTs > 0
                && phase1Checked && phase1AllOppositeLeft && phase1AllSprint
                && phase2Checked && phase2AllStraightSprint
                && breakEndedTs > 0
                && !retriggeredInCooldown
                && fsm.spinBreakCount == 1
            let detail = ok
                ? String(format: "%.2fs 觸發 isSpinning=true（閉環相似度=%.3f, dir=%+.0f）→ .breakSpin 前 0.45s 轉向左開闊側(lx<0,rx<0)、後 1.75s 鎖定 rx=0,lx=0,ly=-31000,holdCross=true；5.5s 冷卻期內 0 次重觸 (spinBreakCount=1)", breakTriggerTs - t0, detectorPeakSim, detectorDominantDir)
                : String(format: "失敗：detTrig=%@ sim=%.3f dir=%.1f trigTs=%.2f p1=(%@,%@,%@) p2=(%@,%@) end=%.2f retrig=%@ cnt=%d", "\(detectorTriggered)", detectorPeakSim, detectorDominantDir, breakTriggerTs - t0, "\(phase1Checked)", "\(phase1AllOppositeLeft)", "\(phase1AllSprint)", "\(phase2Checked)", "\(phase2AllStraightSprint)", breakEndedTs - t0, "\(retriggeredInCooldown)", fsm.spinBreakCount)
            return (ok, detail)
        }

        // =====================================================================
        // S4: 左右快速來回震盪（每 0.4s 切換 cmdLX=+0.9/-0.9，視覺高相似度）→ oscillationFlips >= 4 + .breakSpin
        // =====================================================================
        suite.run(
            id: "S4",
            group: "S4",
            title: "左右快速來回震盪（每 0.4s 切 cmdLX=+0.9/-0.9、視覺高相似）→ oscillationFlips >= 4 並觸發 .breakSpin"
        ) {
            let detector = SpinInPlaceDetector()
            let fsm = UnifiedS0FSMController()
            let mm = staticMinimapPatch()
            let t0: TimeInterval = 100.0
            var t = t0

            var maxFlips = 0
            var detTriggered = false
            var detTriggeredFlips = 0
            var fsmBreakSpin = false
            var fsmBreakAt: TimeInterval = -1

            for _ in 0..<300 { // up to 5.0s
                t += dt
                let elapsed = t - t0
                let halfPeriodIdx = Int(elapsed / 0.40)
                let sign: Double = (halfPeriodIdx % 2 == 0) ? 1.0 : -1.0
                let cmdLX = sign * 0.90
                // Oscillating between two very similar views (MAD ~ 0.02 -> sim ~ 0.98)
                let desc = staticWorldDescriptor(jitterAmp: 4, phaseSign: sign > 0 ? 1 : -1)

                let ev = detector.update(SpinInPlaceDetector.Sample(
                    nowTs: t,
                    pixelDiff: 0.036,
                    lateralFlow: 0.0,
                    compassYawDelta: 0.0,
                    cmdLX: cmdLX,
                    cmdRX: 0.0,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))
                maxFlips = max(maxFlips, ev.oscillationFlips)
                if ev.isSpinning && !detTriggered {
                    detTriggered = true
                    detTriggeredFlips = ev.oscillationFlips
                }

                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.65, depthOpenC: 0.72, depthOpenR: 0.65,
                    pixelDiff: 0.036,
                    prevCmdLX: cmdLX,
                    prevCmdRX: 0.0,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))
                if out.obstaclePhase == .breakSpin && !fsmBreakSpin {
                    fsmBreakSpin = true
                    fsmBreakAt = t
                }
                if detTriggered && fsmBreakSpin { break }
            }

            let ok = detTriggered && detTriggeredFlips >= 4 && maxFlips >= 4 && fsmBreakSpin && fsm.spinBreakCount >= 1
            let detail = ok
                ? String(format: "偵測 oscillationFlips=%d (>=4) 並於 %.2fs 觸發 isSpinning=true 與 UnifiedS0FSM .breakSpin", detTriggeredFlips, fsmBreakAt - t0)
                : "失敗：detTriggered=\(detTriggered) flips=\(detTriggeredFlips) maxFlips=\(maxFlips) fsmBreakSpin=\(fsmBreakSpin)"
            return (ok, detail)
        }

        // =====================================================================
        // S5: 駕車原地畫甜甜圈（isDrivingConfirmed=true + 持續右打死 + 視覺閉環）→ .breakSpin 直線脫離 (rx=0, r2=185)
        // =====================================================================
        suite.run(
            id: "S5",
            group: "S5",
            title: "駕車原地畫甜甜圈（isDrivingConfirmed=true + 持續右打死 + 視覺閉環）→ .breakSpin 輸出直線脫離 (rx=0, r2=185)"
        ) {
            let fsm = UnifiedS0FSMController()
            let mm = staticMinimapPatch()
            let t0: TimeInterval = 150.0
            var t = t0

            var triggerTs: TimeInterval = -1
            var allBreakRxZeroAndR2_185 = true
            var straightPhaseChecked = false
            var straightPhaseLxZero = true

            for _ in 0..<420 { // up to 7.0s
                t += dt
                let elapsed = t - t0
                let desc = periodicSpinDescriptor(elapsedSec: elapsed, periodSec: 2.5)
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    depthOpenL: 0.72, depthOpenC: 0.75, depthOpenR: 0.70,
                    pixelDiff: 0.052,
                    frontCollisionRisk: false,
                    compassYawDelta: 0.60,
                    lateralFlow: -0.40,
                    prevCmdLX: 1.0, // Full right steering lock (donuts!)
                    prevCmdRX: 0.0,
                    lumaDescriptor: desc,
                    minimapPatch: mm
                ))

                if out.spinDetectedThisTick && triggerTs < 0 {
                    triggerTs = t
                }
                if triggerTs > 0 {
                    let sinceTrig = t - triggerTs
                    if sinceTrig < 2.18 {
                        if !(out.obstaclePhase == .breakSpin && out.rx == 0 && out.r2 == 185 && out.l2 == 0) {
                            allBreakRxZeroAndR2_185 = false
                        }
                        if sinceTrig >= 0.57 {
                            straightPhaseChecked = true
                            if out.lx != 0 { straightPhaseLxZero = false }
                        }
                    } else {
                        break
                    }
                }
            }

            let ok = triggerTs > 0 && allBreakRxZeroAndR2_185 && straightPhaseChecked && straightPhaseLxZero
            let detail = ok
                ? String(format: "%.2fs 觸發駕車 .breakSpin，全程 rx=0, r2=185, l2=0，且 0.55s 後直線脫離階段 lx=0", triggerTs - t0)
                : String(format: "失敗：triggerTs=%.2f rx0_r2_185=%@ straightChecked=%@ straightLx0=%@", triggerTs - t0, "\(allBreakRxZeroAndR2_185)", "\(straightPhaseChecked)", "\(straightPhaseLxZero)")
            return (ok, detail)
        }

        // =====================================================================
        // S6: 路人／槍擊威脅存活逃跑（damageVignette=0.25, edgeThreat="left", wantedStars=0）→ 向右衝刺 + 5s 生存保護
        // =====================================================================
        suite.run(
            id: "S6",
            group: "S6",
            title: "路人／槍擊威脅存活逃跑（damageVignette=0.25, edgeThreat='left', wantedStars=0）→ 向右衝刺逃離並維持 5 秒生存保護"
        ) {
            let fsm = UnifiedS0FSMController()
            let t0: TimeInterval = 200.0
            var t = t0

            // Tick 0: Initial threat hit (wantedStars=0)
            let hitOut = fsm.step(makeInput(
                nowTs: t, dt: dt, fsm: "on_foot",
                isDrivingConfirmed: false,
                wantedStars: 0,
                policeAlert: false,
                depthOpenL: 0.65, depthOpenC: 0.75, depthOpenR: 0.65,
                pixelDiff: 0.04,
                damageVignette: 0.25,
                edgeThreat: "left"
            ))
            let immediateOk = hitOut.tookControl
                && hitOut.lx > 0
                && hitOut.ly == -31000
                && hitOut.holdCross
                && hitOut.r2 == 0
                && hitOut.l2 == 0

            // Keep stepping with damageVignette=0, edgeThreat="none" for 4.95s -> must stay protected & sprinting right!
            var sustainedAllProtected = true
            var sustainedAllRightAndNoWeapons = true
            var sprintPulseCount = hitOut.holdCross ? 1 : 0
            var sustainedTicks = 0
            var peakLx = hitOut.lx

            while (t - t0) < 4.95 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    isDrivingConfirmed: false,
                    wantedStars: 0,
                    policeAlert: false,
                    depthOpenL: 0.65, depthOpenC: 0.75, depthOpenR: 0.65,
                    pixelDiff: 0.04,
                    damageVignette: 0.0,
                    edgeThreat: "none",
                    lumaDescriptor: linearWalkDescriptor(stepIndex: sustainedTicks),
                    minimapPatch: translatingMinimapPatch(stepIndex: sustainedTicks)
                ))
                sustainedTicks += 1
                if !out.tookControl { sustainedAllProtected = false }
                if !(out.lx > 0 && out.ly == -31000 && out.r2 == 0 && out.l2 == 0) {
                    sustainedAllRightAndNoWeapons = false
                }
                if out.holdCross { sprintPulseCount += 1 }
                peakLx = max(peakLx, out.lx)
            }

            // Step past 5.0s (t = t0 + 5.05) -> protection must expire cleanly!
            let after5s = fsm.step(makeInput(
                nowTs: t0 + 5.05, dt: dt, fsm: "on_foot",
                isDrivingConfirmed: false,
                wantedStars: 0,
                policeAlert: false,
                depthOpenL: 0.65, depthOpenC: 0.75, depthOpenR: 0.65,
                pixelDiff: 0.04,
                damageVignette: 0.0,
                edgeThreat: "none"
            ))
            let expiredAfter5s = !after5s.tookControl

            let ok = immediateOk && sustainedAllProtected && sustainedAllRightAndNoWeapons && sprintPulseCount > 150 && expiredAfter5s
            let detail = ok
                ? "受擊瞬間接管向右衝刺（lx=\(hitOut.lx)→峰值 +\(peakLx), ly=-31000, holdCross=true, r2=0, l2=0）；4.95s 內 \(sustainedTicks) ticks 全程維持生存保護（衝刺脈衝 \(sprintPulseCount) ticks）；5.05s 後自動解除"
                : "失敗：immediate=\(immediateOk)(lx=\(hitOut.lx),ly=\(hitOut.ly),cross=\(hitOut.holdCross)) prot=\(sustainedAllProtected) rightNoWep=\(sustainedAllRightAndNoWeapons) expired5s=\(expiredAfter5s)"
            return (ok, detail)
        }

        // =====================================================================
        // S7.1: 無 GPS 依小地圖路況＋Depth3D 安全向右平滑轉彎巡航
        // =====================================================================
        suite.run(
            id: "S7.1",
            group: "S7",
            title: "無 GPS 依小地圖路況＋Depth3D 向右平滑轉彎巡航（minimapRoadSteerX=+0.60, openR=0.80, openL=0.30）"
        ) {
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 300.0
            var allTookControl = true
            var allLxPositive = true
            var allSmoothNonDecreasing = true
            var allR2AtLeast150 = true
            var allL2Zero = true
            var prevLx: Int16 = 0
            var minR2: UInt8 = 255
            var maxR2: UInt8 = 0
            var firstLx: Int16 = 0
            var finalLx: Int16 = 0

            for i in 0..<25 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.30, depthOpenC: 0.75, depthOpenR: 0.80,
                    gpsDetected: false,
                    pixelDiff: 0.05,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.60,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: i),
                    minimapPatch: translatingMinimapPatch(stepIndex: i)
                ))
                if !out.tookControl { allTookControl = false }
                if !(out.lx > 0) { allLxPositive = false }
                if out.lx < prevLx { allSmoothNonDecreasing = false }
                if out.r2 < 150 { allR2AtLeast150 = false }
                if out.l2 != 0 { allL2Zero = false }
                if i == 0 { firstLx = out.lx }
                prevLx = out.lx
                finalLx = out.lx
                minR2 = min(minR2, out.r2)
                maxR2 = max(maxR2, out.r2)
            }

            let ok = allTookControl && allLxPositive && allSmoothNonDecreasing && allR2AtLeast150 && allL2Zero
            let detail = ok
                ? "25 ticks 全程平滑向右轉彎（lx: +\(firstLx) → +\(finalLx) 單調平滑）、r2 範圍 [\(minR2), \(maxR2)] (>=150)、l2=0、tookControl=true"
                : "失敗：took=\(allTookControl) lxPos=\(allLxPositive) smooth=\(allSmoothNonDecreasing) r2>=150:\(allR2AtLeast150)(min=\(minR2)) l2==0:\(allL2Zero)"
            return (ok, detail)
        }

        // =====================================================================
        // S7.2: 無 GPS 安全巡航遇到 depthOpenC=0.18 必須煞車閃避（r2=0, l2=185）
        // =====================================================================
        suite.run(
            id: "S7.2",
            group: "S7",
            title: "無 GPS 巡航前方遇障 depthOpenC=0.18 必須立即煞車閃避（r2=0, l2=185）"
        ) {
            let fsm = UnifiedS0FSMController()
            let out = fsm.step(makeInput(
                nowTs: 350.0, dt: dt, fsm: "driving",
                isDrivingConfirmed: true,
                wantedStars: 0,
                depthOpenL: 0.30, depthOpenC: 0.18, depthOpenR: 0.80,
                gpsDetected: false,
                pixelDiff: 0.04,
                frontCollisionRisk: false,
                minimapRoadSteerX: 0.60
            ))

            let ok = out.tookControl && out.r2 == 0 && out.l2 == 185 && out.obstaclePhase == .detour && out.lx > 0
            let detail = ok
                ? "depthOpenC=0.18 立即輸出 r2=\(out.r2), l2=\(out.l2), lx=+\(out.lx), phase=.\(out.obstaclePhase.rawValue)"
                : "失敗：took=\(out.tookControl) r2=\(out.r2) l2=\(out.l2) lx=\(out.lx) phase=.\(out.obstaclePhase.rawValue)"
            return (ok, detail)
        }

        // =====================================================================
        // S7.3: 駕車卡死 1.2s 必須進入 .kTurnReverse（r2=0, l2=225）
        // =====================================================================
        suite.run(
            id: "S7.3",
            group: "S7",
            title: "駕車前方卡死 1.2s 必須進入 .kTurnReverse 倒車脫困（r2=0, l2=225）"
        ) {
            let fsm = UnifiedS0FSMController()
            let t0: TimeInterval = 400.0
            var t = t0
            var enteredKTurn = false
            var enteredAt: TimeInterval = -1
            var kTurnOut: UnifiedS0FSMController.Output? = nil

            for _ in 0..<75 { // 1.25s at 60 Hz (threshold is 1.15s, must enter within 1.2s)
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.30, depthOpenC: 0.15, depthOpenR: 0.80,
                    gpsDetected: false,
                    pixelDiff: 0.005,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.60
                ))
                if out.obstaclePhase == .kTurnReverse {
                    enteredKTurn = true
                    enteredAt = t
                    kTurnOut = out
                    break
                }
            }

            let out = kTurnOut
            let elapsed = enteredAt - t0
            // Also verify Phase 2 (1.80s..3.00s) opposite-lock rollout (r2=155, l2=0, opposite lx sign)!
            var sawPhase2Rollout = false
            var phase2Lx: Int16 = 0
            for _ in 0..<130 { // ~2.16s after entry
                t += dt
                let o2 = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.30, depthOpenC: 0.15, depthOpenR: 0.80,
                    gpsDetected: false,
                    pixelDiff: 0.005,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.60
                ))
                if o2.obstaclePhase == .kTurnReverse && o2.r2 == 155 && o2.l2 == 0 && o2.lx > 0 {
                    sawPhase2Rollout = true
                    phase2Lx = o2.lx
                    break
                }
            }
            let ok = enteredKTurn
                && elapsed <= 1.20
                && (out?.r2 == 0)
                && (out?.l2 == 235)
                && (out?.tookControl == true)
                && ((out?.lx ?? 0) < 0) // openR > openL -> reverse steer left (-30000) to swing nose right!
                && sawPhase2Rollout
            let detail = ok
                ? String(format: "卡死 %.2fs (<=1.20s) 進入兩段式 .kTurnReverse：階段1倒車(l2=%d, lx=%d) → 階段2反打前駛對齊鏡頭(r2=155, lx=+%d)", elapsed, out!.l2, out!.lx, phase2Lx)
                : String(format: "失敗：entered=%@ elapsed=%.2fs r2=%d l2=%d lx=%d phase2=%@", "\(enteredKTurn)", elapsed, out?.r2 ?? 255, out?.l2 ?? 0, out?.lx ?? 0, "\(sawPhase2Rollout)")
            return (ok, detail)
        }

        // =====================================================================
        // S7.4: 車輛連卡 3 次 K-Turn 自動按 △ 下車換車 + 中途 2.0s 真實移動重置計數不誤觸
        // =====================================================================
        suite.run(
            id: "S7.4",
            group: "S7",
            title: "車輛連卡 3 次 K-Turn 自動按 △ 下車換車（tapTriangle=true, r2=0, l2=0）；中途 2.0s 正常移動重置計數不誤觸"
        ) {
            // Part 1: 3 consecutive 3.0s K-turns without sustained movement -> triggers tapTriangle=true, r2=0, l2=0
            let fsm1 = UnifiedS0FSMController()
            var t1: TimeInterval = 500.0
            var kTurnEntries1 = 0
            var prevInKTurn1 = false
            var earlyTriangle1 = false
            var abandonOut: UnifiedS0FSMController.Output? = nil

            for _ in 0..<720 { // up to 12.0s (each stuck+3.0s K-turn cycle ~4.2s; 3rd trigger ~9.6s)
                t1 += dt
                let out = fsm1.step(makeInput(
                    nowTs: t1, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.25, depthOpenC: 0.14, depthOpenR: 0.75,
                    gpsDetected: false,
                    pixelDiff: 0.005,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.40
                ))
                let inKTurn = (out.obstaclePhase == .kTurnReverse)
                if inKTurn && !prevInKTurn1 {
                    kTurnEntries1 += 1
                }
                prevInKTurn1 = inKTurn

                if out.tapTriangle {
                    if kTurnEntries1 < 2 {
                        earlyTriangle1 = true
                    }
                    abandonOut = out
                    break
                }
            }

            let part1Ok = !earlyTriangle1
                && kTurnEntries1 == 2 // K-Turn #1 and #2 entered .kTurnReverse; #3 immediately abandons via △
                && abandonOut != nil
                && abandonOut!.tapTriangle
                && abandonOut!.r2 == 0
                && abandonOut!.l2 == 0
                && abandonOut!.lx == 0
                && abandonOut!.ly == 0
                && abandonOut!.tookControl

            // Part 2: 2 consecutive K-turns -> 2.0s real movement (pixelDiff=0.035) resets counter -> 2 more K-turns must NOT trigger tapTriangle!
            let fsm2 = UnifiedS0FSMController()
            var t2: TimeInterval = 600.0
            var kTurnEntriesBeforeMove = 0
            var prevInKTurn2 = false
            var sawTriangleBeforeReset = false
            var finishedSecondKTurn = false

            // Drive through 2 K-turn cycles and wait until K-Turn #2 completes back to .clear
            for _ in 0..<600 {
                t2 += dt
                let out = fsm2.step(makeInput(
                    nowTs: t2, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.25, depthOpenC: 0.14, depthOpenR: 0.75,
                    gpsDetected: false,
                    pixelDiff: 0.005,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.40
                ))
                if out.tapTriangle { sawTriangleBeforeReset = true }
                let inKTurn = (out.obstaclePhase == .kTurnReverse)
                if inKTurn && !prevInKTurn2 {
                    kTurnEntriesBeforeMove += 1
                }
                if prevInKTurn2 && !inKTurn && kTurnEntriesBeforeMove == 2 {
                    finishedSecondKTurn = true
                    prevInKTurn2 = false
                    break
                }
                prevInKTurn2 = inKTurn
            }

            // Sustain 2.0s (120 ticks) of real forward driving (pixelDiff=0.035 >= 0.022, > 1.8s threshold)
            var sawTriangleDuringMove = false
            for i in 0..<120 {
                t2 += dt
                let out = fsm2.step(makeInput(
                    nowTs: t2, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.55, depthOpenC: 0.75, depthOpenR: 0.60,
                    gpsDetected: false,
                    pixelDiff: 0.035,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.10,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: i),
                    minimapPatch: translatingMinimapPatch(stepIndex: i)
                ))
                if out.tapTriangle { sawTriangleDuringMove = true }
            }

            // Now get stuck again for 2 full K-turns after reset -> must enter .kTurnReverse twice with ZERO tapTriangle!
            var kTurnEntriesAfterReset = 0
            var sawTriangleAfterResetTwoKTurns = false
            prevInKTurn2 = false
            for _ in 0..<600 {
                t2 += dt
                let out = fsm2.step(makeInput(
                    nowTs: t2, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 0,
                    depthOpenL: 0.25, depthOpenC: 0.14, depthOpenR: 0.75,
                    gpsDetected: false,
                    pixelDiff: 0.005,
                    frontCollisionRisk: false,
                    minimapRoadSteerX: 0.40
                ))
                if out.tapTriangle {
                    sawTriangleAfterResetTwoKTurns = true
                    break
                }
                let inKTurn = (out.obstaclePhase == .kTurnReverse)
                if inKTurn && !prevInKTurn2 {
                    kTurnEntriesAfterReset += 1
                }
                if prevInKTurn2 && !inKTurn && kTurnEntriesAfterReset == 2 {
                    break
                }
                prevInKTurn2 = inKTurn
            }

            let part2Ok = finishedSecondKTurn
                && kTurnEntriesBeforeMove == 2
                && !sawTriangleBeforeReset
                && !sawTriangleDuringMove
                && kTurnEntriesAfterReset == 2
                && !sawTriangleAfterResetTwoKTurns

            let ok = part1Ok && part2Ok
            let detail = ok
                ? "連卡 2 次兩段式 K-Turn 後第 3 次立即輸出 tapTriangle=true, r2=0, l2=0, lx=0, ly=0；中途 2.0s pixelDiff=0.035 正常移動成功重置計數，後續再卡 2 次 K-Turn 全程未誤觸 tapTriangle"
                : "失敗：part1=\(part1Ok)(kTurns=\(kTurnEntries1), early=\(earlyTriangle1), tri=\(abandonOut?.tapTriangle ?? false), r2=\(abandonOut?.r2 ?? 255), l2=\(abandonOut?.l2 ?? 255)) part2=\(part2Ok)(before=\(kTurnEntriesBeforeMove), fin2=\(finishedSecondKTurn), triBefore=\(sawTriangleBeforeReset), triMove=\(sawTriangleDuringMove), after=\(kTurnEntriesAfterReset), triAfter=\(sawTriangleAfterResetTwoKTurns))"
            return (ok, detail)
        }

        // =====================================================================
        // S8: 指南針東南西北定航步行（G02：目標 N，目前 W→右轉對準，對準 N@50%→全速直走）
        // =====================================================================
        suite.run(
            id: "S8",
            group: "S8",
            title: "指南針東南西北定航步行（G02：W→右轉尋 N，N@50%→穩定全速直走，遇障自動側移）"
        ) {
            let fsm = UnifiedS0FSMController()
            let t0: TimeInterval = 700.0
            let turnOut = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t0, dt: dt, fsm: "on_foot", microGoalID: "roam",
                isDrivingConfirmed: false, wantedStars: 0, policeAlert: false,
                policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.5, minimapRoadCenter: 0.5, minimapRoadRight: 0.5, minimapRoadSteerX: 0,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.5, prevCmdRX: 0,
                boardingInProgress: false, lumaDescriptor: linearWalkDescriptor(stepIndex: 1),
                minimapPatch: translatingMinimapPatch(stepIndex: 1),
                targetCardinal: "N", compassCardinal: "W", compassCardinalX: 0.50
            ))
            let alignedOut = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t0 + dt, dt: dt, fsm: "on_foot", microGoalID: "roam",
                isDrivingConfirmed: false, wantedStars: 0, policeAlert: false,
                policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.5, minimapRoadCenter: 0.5, minimapRoadRight: 0.5, minimapRoadSteerX: 0,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.9, prevCmdRX: 0,
                boardingInProgress: false, lumaDescriptor: linearWalkDescriptor(stepIndex: 2),
                minimapPatch: translatingMinimapPatch(stepIndex: 2),
                targetCardinal: "N", compassCardinal: "N", compassCardinalX: 0.50
            ))
            let ok = turnOut.tookControl && turnOut.rx > 10000 && alignedOut.tookControl && abs(alignedOut.rx) < 1000 && alignedOut.ly <= -28000 && alignedOut.r2 == 0
            let detail = ok
                ? "面向 W 目標 N 輸出右轉 rx=+\(turnOut.rx)；鎖定 N@50% 輸出全速直走 ly=\(alignedOut.ly), rx=\(alignedOut.rx), r2=0"
                : "失敗：turnRx=\(turnOut.rx) alignedLy=\(alignedOut.ly) alignedRx=\(alignedOut.rx)"
            return (ok, detail)
        }

        // =====================================================================
        // S9: 防面牆原地跳躍誤判翻越成功（pixelDiff=0.04 但小地圖零位移 → 必須轉 135° .detour！）
        // =====================================================================
        suite.run(
            id: "S9",
            group: "S9",
            title: "防面牆原地跳躍誤判（pixelDiff=0.04 但小地圖停滯 → .verifyClimb 不誤通關，強制 135° 退步繞開）"
        ) {
            let fsm = UnifiedS0FSMController()
            let mm = staticMinimapPatch()
            var t: TimeInterval = 800.0
            var sawTryClimb = false
            var sawDetour = false
            var detourBackOutLy: Int16 = 0
            var detourSpinRx: Int16 = 0
            for i in 0..<220 { // 3.67s (1.1s minimap keyframe + 0.95s stall + 0.42s tryClimb + 0.55s verifyClimb -> detour!)
                t += dt
                let out = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "on_foot", microGoalID: "roam",
                    isDrivingConfirmed: false, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.68, depthOpenC: 0.44, depthOpenR: 0.22,
                    gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                    pixelDiff: 0.040, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.3, minimapRoadCenter: 0.3, minimapRoadRight: 0.3, minimapRoadSteerX: 0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.90, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: staticWorldDescriptor(jitterAmp: 2, phaseSign: (i % 2 == 0) ? 1 : -1),
                    minimapPatch: mm
                ))
                if out.obstaclePhase == .tryClimb { sawTryClimb = true }
                if out.obstaclePhase == .detour {
                    sawDetour = true
                    detourBackOutLy = out.ly
                    detourSpinRx = out.rx
                    break
                }
            }
            let ok = sawTryClimb && sawDetour && detourBackOutLy > 15000 && detourSpinRx < -20000
            let detail = ok
                ? "面牆原地跳（depthC=44%, diff=0.040, 小地圖停滯）成功觸發 tryClimb → verifyClimb 攔截不誤通關 → 轉左側 135° 退步繞開 (ly=+\(detourBackOutLy), rx=\(detourSpinRx))"
                : "失敗：sawTryClimb=\(sawTryClimb) sawDetour=\(sawDetour) ly=\(detourBackOutLy) rx=\(detourSpinRx)"
            return (ok, detail)
        }

        // =====================================================================
        // S10: 警察逃逸車輛優先（步行通緝且附近有車 → 禮讓搶車；無車時沿馬路奔跑 × 不蹲伏）
        // =====================================================================
        suite.run(
            id: "S10",
            group: "S10",
            title: "警察逃逸優先搶車（步行通緝 nearReachableCar=true 禮讓搶車；無車時按 × 沿馬路衝刺找車）"
        ) {
            let fsm = UnifiedS0FSMController()
            let t0: TimeInterval = 900.0
            let withCar = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t0, dt: dt, fsm: "wanted_evasion", microGoalID: "evade",
                isDrivingConfirmed: false, wantedStars: 2, policeAlert: true,
                policeZoneRatio: 0.25, policeCentroidX: -0.3, policeCentroidY: 0.2, policeEscapeSteerX: 0.4,
                depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.3, minimapRoadCenter: 0.6, minimapRoadRight: 0.7, minimapRoadSteerX: 0.45,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.9, prevCmdRX: 0,
                boardingInProgress: false,
                lumaDescriptor: linearWalkDescriptor(stepIndex: 1),
                minimapPatch: translatingMinimapPatch(stepIndex: 1),
                nearReachableCar: true
            ))
            var noCar = withCar
            for stepIdx in 1...6 {
                noCar = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t0 + Double(stepIdx) * dt, dt: dt, fsm: "wanted_evasion", microGoalID: "evade",
                    isDrivingConfirmed: false, wantedStars: 2, policeAlert: true,
                    policeZoneRatio: 0.02, policeCentroidX: 0.0, policeCentroidY: 0.0, policeEscapeSteerX: 0.0,
                    depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                    gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                    pixelDiff: 0.03, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.2, minimapRoadCenter: 0.4, minimapRoadRight: 0.85, minimapRoadSteerX: 0.75,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.9, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: stepIdx + 1),
                    minimapPatch: translatingMinimapPatch(stepIndex: stepIdx + 1),
                    nearReachableCar: false
                ))
            }
            let ok = (!withCar.tookControl)
                && noCar.tookControl && noCar.holdCross && noCar.r2 == 0 && noCar.lx > 8000 && noCar.ly < -25000
            let detail = ok
                ? "有車時 tookControl=false（禮讓搶車）；無車時按 × 衝刺並朝右側馬路偏轉 (lx=+\(noCar.lx), ly=\(noCar.ly), r2=0)"
                : "失敗：withCar.tookControl=\(withCar.tookControl) noCar=(\(noCar.tookControl), cross=\(noCar.holdCross), lx=\(noCar.lx), ly=\(noCar.ly))"
            return (ok, detail)
        }

        // =====================================================================
        // S11: 防殘留 wanted_evasion 在 0★/0% 劫持步行找車（必須有實時警星或紅藍區才觸發逃跑）
        // =====================================================================
        suite.run(
            id: "S11",
            group: "S11",
            title: "殘留 fsm=wanted_evasion 但 0★/0% 紅藍區不得劫持步行找車；一旦恢復警星或紅藍區即立刻逃跑"
        ) {
            let fsm = UnifiedS0FSMController()
            let t0: TimeInterval = 950.0
            let staleOut = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t0, dt: dt, fsm: "wanted_evasion", microGoalID: "wanted_flee_on_foot",
                isDrivingConfirmed: false, wantedStars: 0, policeAlert: false,
                policeZoneRatio: 0.0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.4, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0.1,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.9, prevCmdRX: 0,
                boardingInProgress: false,
                lumaDescriptor: linearWalkDescriptor(stepIndex: 1),
                minimapPatch: translatingMinimapPatch(stepIndex: 1),
                nearReachableCar: false
            ))
            let realStarOut = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t0 + dt, dt: dt, fsm: "wanted_evasion", microGoalID: "wanted_flee_on_foot",
                isDrivingConfirmed: false, wantedStars: 1, policeAlert: true,
                policeZoneRatio: 0.12, policeCentroidX: -0.2, policeCentroidY: 0.1, policeEscapeSteerX: 0.5,
                depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
                gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.4, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0.1,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: -0.9, prevCmdRX: 0,
                boardingInProgress: false,
                lumaDescriptor: linearWalkDescriptor(stepIndex: 2),
                minimapPatch: translatingMinimapPatch(stepIndex: 2),
                nearReachableCar: false
            ))
            let ok = !staleOut.tookControl && realStarOut.tookControl && realStarOut.statusZh.contains("通緝步行逃跑")
            let detail = ok
                ? "0★/0% 殘留 wanted_evasion 不劫持 (tookControl=false)；1★/12% 紅藍區立即觸發通緝步行逃跑 (tookControl=true)"
                : "失敗：staleOut.tookControl=\(staleOut.tookControl) (\(staleOut.statusZh)) realStarOut.tookControl=\(realStarOut.tookControl) (\(realStarOut.statusZh))"
            return (ok, detail)
        }

        // =====================================================================
        // S12: 通緝駕車遇 T 字路口青綠 GPS 急轉（即使小地圖紅藍閃爍 50% 仍須順 GPS 減速過彎不直衝撞牆）
        // =====================================================================
        suite.run(
            id: "S12",
            group: "S12",
            title: "通緝駕車有青綠 GPS 路線遇 90° 右轉必須減速右切過彎（不因紅藍閃爍忽略 GPS 以 R2=230 直衝撞牆）"
        ) {
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 1000.0
            var lastOut: UnifiedS0FSMController.Output? = nil
            for stepIdx in 1...6 {
                t += dt
                lastOut = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "wanted_evasion", microGoalID: "evade",
                    isDrivingConfirmed: true, wantedStars: 1, policeAlert: true,
                    policeZoneRatio: 0.50, policeCentroidX: 0.2, policeCentroidY: 0.1, policeEscapeSteerX: -0.3,
                    depthOpenL: 0.55, depthOpenC: 0.50, depthOpenR: 0.60,
                    gpsDetected: true, gpsNearOffset: 0.85, gpsFarOffset: 0.85,
                    pixelDiff: 0.04, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.0, minimapRoadCenter: 0.0, minimapRoadRight: 0.0, minimapRoadSteerX: 0.0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: stepIdx),
                    minimapPatch: translatingMinimapPatch(stepIndex: stepIdx)
                ))
            }
            let out = lastOut!
            let ok = out.tookControl && out.lx > 12000 && out.r2 <= 155 && out.l2 == 0
            let detail = ok
                ? "1★ 紅藍區 50% + 青綠 GPS 右轉 (+0.85) 正確減速右切過彎 (lx=+\(out.lx), r2=\(out.r2), l2=0)"
                : "失敗：lx=\(out.lx) r2=\(out.r2) l2=\(out.l2) status=\(out.statusZh)"
            return (ok, detail)
        }

        // =====================================================================
        // S13: K-Turn 期間與結束後 8s 冷卻不得誤觸駕車 .breakSpin，且有 GPS 時階段2對齊 GPS 路線
        // =====================================================================
        suite.run(
            id: "S13",
            group: "S13",
            title: "K-Turn 鏡頭擺動絕不誤觸駕車 .breakSpin 衝牆，且有青綠 GPS 時階段2於 0.6s 內順 GPS 對齊車道"
        ) {
            let fsm = UnifiedS0FSMController()
            let mm = staticMinimapPatch()
            var t: TimeInterval = 1100.0
            var enteredKTurn = false
            var sawBreakSpinDuringOrAfter = false
            var phase2SteerLeftForGPS = false
            // Trigger K-Turn (1.2s stuck)
            for _ in 0..<80 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true, wantedStars: 0,
                    depthOpenL: 0.25, depthOpenC: 0.14, depthOpenR: 0.80,
                    gpsDetected: true, gpsNearOffset: -0.70, gpsFarOffset: -0.70,
                    pixelDiff: 0.004, frontCollisionRisk: true,
                    minimapPatch: mm
                ))
                if out.obstaclePhase == .kTurnReverse { enteredKTurn = true; break }
            }
            // Run through 2.75s K-Turn + 2.0s post-K-Turn with periodic spin frames (simulating camera swing!)
            let kStart = t
            for i in 0..<285 {
                t += dt
                let desc = periodicSpinDescriptor(elapsedSec: Double(i) * dt, periodSec: 2.2)
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true, wantedStars: 0,
                    depthOpenL: 0.65, depthOpenC: 0.65, depthOpenR: 0.65,
                    gpsDetected: true, gpsNearOffset: -0.70, gpsFarOffset: -0.70,
                    pixelDiff: 0.045, compassYawDelta: 0.55, lateralFlow: -0.35,
                    prevCmdLX: -0.9, prevCmdRX: 0.0,
                    lumaDescriptor: desc, minimapPatch: mm
                ))
                if out.obstaclePhase == .breakSpin { sawBreakSpinDuringOrAfter = true }
                let el = t - kStart
                if el > 2.15 && el < 2.65 && out.obstaclePhase == .kTurnReverse && out.lx < -10000 {
                    phase2SteerLeftForGPS = true
                }
            }
            let ok = enteredKTurn && !sawBreakSpinDuringOrAfter && phase2SteerLeftForGPS
            let detail = ok
                ? "K-Turn 階段2順青綠 GPS 左轉對齊 (lx<-10000)，且 K-Turn 與結束後冷卻期 0 次誤觸 .breakSpin"
                : "失敗：enteredKTurn=\(enteredKTurn) sawBreakSpin=\(sawBreakSpinDuringOrAfter) phase2GPS=\(phase2SteerLeftForGPS)"
            return (ok, detail)
        }

        // =====================================================================
        // S14: GPS 遠距前瞻過彎（gpsFarOffset=-0.80 預告左彎、gpsNearOffset=-0.10 仍直行 → 提前減速並提早向左切彎）
        // =====================================================================
        suite.run(
            id: "S14",
            group: "S14",
            title: "GPS 遠距前瞻過彎（gpsFarOffset=-0.80 預告前方左彎 → 提早降油門至 ≤130 並開始向左切彎避免衝過路口）"
        ) {
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 1200.0
            var lastOut: UnifiedS0FSMController.Output? = nil
            for stepIdx in 1...6 {
                t += dt
                lastOut = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "driving", microGoalID: "follow",
                    isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0.0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.65, depthOpenC: 0.70, depthOpenR: 0.65,
                    gpsDetected: true, gpsNearOffset: -0.10, gpsFarOffset: -0.80,
                    pixelDiff: 0.04, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0.0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: stepIdx),
                    minimapPatch: translatingMinimapPatch(stepIndex: stepIdx)
                ))
            }
            let out = lastOut!
            let ok = out.tookControl && out.lx < -5000 && out.r2 <= 130 && out.l2 == 0
            let detail = ok
                ? "gpsFarOffset=-0.80 提早預判左彎並減速左切 (lx=\(out.lx), r2=\(out.r2), l2=0)"
                : "失敗：lx=\(out.lx) r2=\(out.r2) l2=\(out.l2) status=\(out.statusZh)"
            return (ok, detail)
        }

        // =====================================================================
        // S15: GTA 6 原生轉向橫幅優先控制（「左轉 35 英尺」→ 降速至 ≤105 並強左切過彎；抵達投放點 ≤30m 慢速滑進車庫）
        // =====================================================================
        suite.run(
            id: "S15",
            group: "S15",
            title: "HUD 轉向橫幅「左轉 35 英尺」優先降速強左切過彎；距投放點 ≤30m 自動降速至 95 緩進交車"
        ) {
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 1300.0
            var turnOut: UnifiedS0FSMController.Output? = nil
            for stepIdx in 1...5 {
                t += dt
                turnOut = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "driving", microGoalID: "follow",
                    isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0.0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.65, depthOpenC: 0.70, depthOpenR: 0.65,
                    gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0,
                    pixelDiff: 0.04, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0.0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: stepIdx),
                    minimapPatch: translatingMinimapPatch(stepIndex: stepIdx),
                    turnBannerSteer: -1.0, turnBannerFeet: 35.0, gpsDistanceMeters: 420.0
                ))
            }
            let arriveOut = fsm.step(UnifiedS0FSMController.Input(
                nowTs: t + dt, dt: dt, fsm: "driving", microGoalID: "follow",
                isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                policeZoneRatio: 0.0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                depthOpenL: 0.65, depthOpenC: 0.70, depthOpenR: 0.65,
                gpsDetected: true, gpsNearOffset: 0.05, gpsFarOffset: 0.05,
                pixelDiff: 0.03, frontCollisionRisk: false,
                damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0.0,
                compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                boardingInProgress: false,
                lumaDescriptor: linearWalkDescriptor(stepIndex: 7),
                minimapPatch: translatingMinimapPatch(stepIndex: 7),
                turnBannerSteer: 0.0, turnBannerFeet: 9999.0, gpsDistanceMeters: 22.0
            ))
            let to = turnOut!
            let ok = to.tookControl && to.lx < -15000 && to.r2 <= 105 && arriveOut.r2 == 95
            let detail = ok
                ? "左轉 35ft 強左切降速 (lx=\(to.lx), r2=\(to.r2))；距蘭迪 22m 自動慢速滑進 (r2=\(arriveOut.r2))"
                : "失敗：turn=(lx:\(to.lx), r2:\(to.r2)) arrive=(r2:\(arriveOut.r2))"
            return (ok, detail)
        }

        // =====================================================================
        // S16: 回歸防護 — K-Turn 結束時即使 gpsDetected 閃爍 false，只要 gpsDistanceMeters 有效仍啟動 8s 打轉冷卻；
        //      且 HUD 轉向橫幅遇同側障礙 (depthOpenL<0.30) 自動閃避不硬撞路邊停放廂型車
        // =====================================================================
        suite.run(
            id: "S16",
            group: "S16",
            title: "回歸防護：K-Turn 結束時僅有 gpsDistanceMeters 亦啟動 8s 打轉冷卻（不衝上高架斜坡）；HUD 左轉遇左側廂型車阻擋先閃避再切入"
        ) {
            let fsm = UnifiedS0FSMController()
            var t: TimeInterval = 1400.0
            let mm = staticMinimapPatch()
            // 1. Trigger K-Turn on burnout with gpsDetected=false, gpsDistanceMeters=950m
            var enteredKTurn = false
            for _ in 0..<80 {
                t += dt
                let out = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "driving", microGoalID: "follow",
                    isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.65, depthOpenC: 0.14, depthOpenR: 0.65,
                    gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                    pixelDiff: 0.005, frontCollisionRisk: true,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false, lumaDescriptor: [], minimapPatch: mm,
                    gpsDistanceMeters: 950.0
                ))
                if out.obstaclePhase == .kTurnReverse { enteredKTurn = true; break }
            }
            // 2. Complete K-Turn (3.3s without gpsDetected) + 2.5s post-K-Turn camera swing -> MUST NOT fire .breakSpin!
            var falseBreakSpin = false
            for i in 0..<350 {
                t += dt
                let desc = periodicSpinDescriptor(elapsedSec: Double(i) * dt, periodSec: 2.2)
                let out = fsm.step(UnifiedS0FSMController.Input(
                    nowTs: t, dt: dt, fsm: "driving", microGoalID: "follow",
                    isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.65, depthOpenC: 0.65, depthOpenR: 0.65,
                    gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                    pixelDiff: 0.045, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0,
                    compassYawDelta: 0.55, lateralFlow: -0.35, prevCmdLX: -0.9, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false, lumaDescriptor: desc, minimapPatch: mm,
                    gpsDistanceMeters: 950.0
                ))
                if out.obstaclePhase == .breakSpin { falseBreakSpin = true }
            }
            // 3. Blocked-left turn banner ("左轉 46ft" while parked van blocks depthOpenL=0.18, right open=0.82) -> do NOT yank hard left!
            let fsm2 = UnifiedS0FSMController()
            var blockedOut: UnifiedS0FSMController.Output? = nil
            for stepIdx in 1...5 {
                blockedOut = fsm2.step(UnifiedS0FSMController.Input(
                    nowTs: 1500.0 + Double(stepIdx) * dt, dt: dt, fsm: "driving", microGoalID: "follow",
                    isDrivingConfirmed: true, wantedStars: 0, policeAlert: false,
                    policeZoneRatio: 0, policeCentroidX: 0, policeCentroidY: 0, policeEscapeSteerX: 0,
                    depthOpenL: 0.18, depthOpenC: 0.55, depthOpenR: 0.82,
                    gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0,
                    pixelDiff: 0.04, frontCollisionRisk: false,
                    damageVignette: 0, edgeThreat: "none", gunshotDetected: false, healthDropped: false,
                    minimapRoadLeft: 0.5, minimapRoadCenter: 0.6, minimapRoadRight: 0.5, minimapRoadSteerX: 0,
                    compassYawDelta: 0, lateralFlow: 0, prevCmdLX: 0, prevCmdLY: 0, prevCmdRX: 0,
                    boardingInProgress: false,
                    lumaDescriptor: linearWalkDescriptor(stepIndex: stepIdx),
                    minimapPatch: translatingMinimapPatch(stepIndex: stepIdx),
                    turnBannerSteer: -1.0, turnBannerFeet: 46.0, gpsDistanceMeters: 900.0
                ))
            }
            let bo = blockedOut!
            let ok = enteredKTurn && !falseBreakSpin && bo.lx >= 0
            let detail = ok
                ? "有 gpsDistanceMeters=950m 時 K-Turn 與結束後 0 次誤觸 .breakSpin；左側廂型車阻擋(18%)時不硬左撞 (lx=\(bo.lx))"
                : "失敗：enteredKTurn=\(enteredKTurn) falseBreakSpin=\(falseBreakSpin) blockedLx=\(bo.lx)"
            return (ok, detail)
        }

        suite.emitJSONAndExit()
    }
}
