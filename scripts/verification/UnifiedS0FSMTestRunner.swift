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
    depthOpenC: Double = 0.70,
    depthOpenR: Double = 0.65,
    gpsDetected: Bool = false,
    gpsNearOffset: Double = 0.0,
    gpsFarOffset: Double = 0.0,
    pixelDiff: Double = 0.04,
    frontCollisionRisk: Bool = false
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
        frontCollisionRisk: frontCollisionRisk
    )
}

@main
struct UnifiedS0FSMTestRunner {
    static func main() {
        let suite = TestSuite()

        // =====================================================================
        // U1: LockpickPrecisionController
        // =====================================================================
        suite.run(
            id: "U1.1",
            group: "U1",
            title: "LockpickPrecisionController 忽略 0.002 超商紅字雜訊（不進 lockedHold/fineApproach）"
        ) {
            var ctrl = LockpickPrecisionController()
            ctrl.reset(startingAngle: 0.0)
            var violatedPhase: String? = nil
            var violatedTick: Int = -1
            for tick in 1...300 {
                let res = ctrl.step(redGlow: 0.002)
                if res.phase == .lockedHold || res.phase == .fineApproach || res.phase == .backtrackToPeak {
                    violatedPhase = res.phase.rawValue
                    violatedTick = tick
                    break
                }
            }
            // Boundary below approachThreshold (0.010): 0.0099 must also stay in .search
            var ctrlBoundary = LockpickPrecisionController()
            ctrlBoundary.reset(startingAngle: 0.0)
            let bRes = ctrlBoundary.step(redGlow: 0.0099)

            let ok = (violatedPhase == nil)
                && (ctrl.phase == .search)
                && (!ctrl.hasSeenGlowThisSession)
                && (ctrl.peakGlow == 0.0)
                && (bRes.phase == .search)
            let detail = ok
                ? String(format: "300 ticks 輸入 0.002 全程維持 .search，hasSeenGlow=false，peakGlow=%.4f；邊界 0.0099 亦維持 .search", ctrl.peakGlow)
                : "失敗：tick=\(violatedTick) phase=\(violatedPhase ?? ctrl.phase.rawValue) hasSeenGlow=\(ctrl.hasSeenGlowThisSession) boundary=\(bRes.phase.rawValue)"
            return (ok, detail)
        }

        suite.run(
            id: "U1.2",
            group: "U1",
            title: "LockpickPrecisionController 輸入 0.035 真紅光必須鎖定 lockedHold（含漸進與回退鎖定）"
        ) {
            // Case A: Direct lock from .search on 0.035
            var ctrl = LockpickPrecisionController()
            ctrl.reset(startingAngle: 1.0)
            let first = ctrl.step(redGlow: 0.035)
            let lockedPeak = ctrl.peakAngle
            var driftDetected = false
            for _ in 1...30 {
                let r = ctrl.step(redGlow: 0.035)
                if r.phase != .lockedHold || r.x != first.x || r.y != first.y || abs(ctrl.angle - lockedPeak) > 1e-9 {
                    driftDetected = true
                    break
                }
            }

            // Case B: Ramp 0.015 (fineApproach) -> 0.035 (lockedHold)
            var ctrlRamp = LockpickPrecisionController()
            ctrlRamp.reset(startingAngle: 0.5)
            let r1 = ctrlRamp.step(redGlow: 0.015)
            let r2 = ctrlRamp.step(redGlow: 0.035)

            // Case C: Overshoot -> backtrackToPeak -> lockedHold
            var ctrlBack = LockpickPrecisionController()
            ctrlBack.reset(startingAngle: 0.2)
            _ = ctrlBack.step(redGlow: 0.018) // -> fineApproach
            _ = ctrlBack.step(redGlow: 0.022) // updates peak
            let ov = ctrlBack.step(redGlow: 0.012) // < 0.022 * 0.80 -> backtrackToPeak
            var convergedToLock = false
            for _ in 1...10 {
                let s = ctrlBack.step(redGlow: 0.020)
                if s.phase == .lockedHold {
                    convergedToLock = true
                    break
                }
            }

            let ok = (first.phase == .lockedHold)
                && ctrl.hasSeenGlowThisSession
                && abs(ctrl.peakGlow - 0.035) < 1e-9
                && ctrl.noGlowSweepRad == 0.0
                && !driftDetected
                && (r1.phase == .fineApproach)
                && (r2.phase == .lockedHold)
                && (ov.phase == .backtrackToPeak)
                && convergedToLock
            let detail = ok
                ? String(format: "直接輸入 0.035 立即鎖定 lockedHold 且連續 30 ticks 零漂移 (x=%d, y=%d, peakGlow=%.3f)；漸進 0.015->0.035 轉 fineApproach->lockedHold；過衝成功觸發 backtrackToPeak->lockedHold", first.x, first.y, ctrl.peakGlow)
                : "失敗：first=\(first.phase.rawValue) drift=\(driftDetected) ramp=\(r1.phase.rawValue)->\(r2.phase.rawValue) overshoot=\(ov.phase.rawValue) converged=\(convergedToLock)"
            return (ok, detail)
        }

        suite.run(
            id: "U1.3",
            group: "U1",
            title: "LockpickPrecisionController 空轉超過 415° 必須觸發 noGlowSweepRad > 2π*1.15"
        ) {
            var ctrl = LockpickPrecisionController()
            ctrl.reset(startingAngle: 0.0)
            let threshold = 2.0 * Double.pi * 1.15 // 7.225663... rad = 414.0 deg
            let targetRad415 = 415.0 * Double.pi / 180.0 // 7.243116... rad

            // Step 240 ticks (~398.8 deg < 414 deg): must NOT have exceeded threshold yet
            for _ in 1...240 {
                _ = ctrl.step(redGlow: 0.002)
            }
            let sweepAt240 = ctrl.noGlowSweepRad
            let belowBefore414 = sweepAt240 <= threshold

            // Step until swept > 415 deg (10 more ticks -> 250 ticks = 7.25 rad = 415.39 deg)
            var totalTicks = 240
            while ctrl.noGlowSweepRad <= targetRad415 && totalTicks < 400 {
                _ = ctrl.step(redGlow: 0.002)
                totalTicks += 1
            }
            let sweepDeg = ctrl.noGlowSweepRad * 180.0 / Double.pi
            let ok = belowBefore414
                && (ctrl.noGlowSweepRad > threshold)
                && (ctrl.noGlowSweepRad > targetRad415)
                && (ctrl.phase == .search)
                && (!ctrl.hasSeenGlowThisSession)
            let detail = ok
                ? String(format: "240 ticks 時 %.3f rad (<= 2π*1.15)；空轉 %d ticks 後達 %.3f rad (%.2f°) > 2π*1.15 (%.3f rad)，且 phase=.search、hasSeenGlow=false", sweepAt240, totalTicks, ctrl.noGlowSweepRad, sweepDeg, threshold)
                : String(format: "失敗：at240=%.3f final=%.3f rad (%.2f°) threshold=%.3f phase=%@", sweepAt240, ctrl.noGlowSweepRad, sweepDeg, threshold, ctrl.phase.rawValue)
            return (ok, detail)
        }

        // =====================================================================
        // U2: UnifiedS0FSMController 障礙物「先試爬 □ → 爬不過就繞開」
        // =====================================================================
        suite.run(
            id: "U2.1",
            group: "U2",
            title: "步行遇障連續 1.0s → 進入 .tryClimb(tapSquare=true) → .verifyClimb 失敗 → 切換 .detour 往右側開闊邊 (openR > openL)"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 10.0

            var enteredTryClimb = false
            var sawTapSquareTrue = false
            var sawNonZeroTriggers = false
            var enteredTryClimbAt: TimeInterval = -1

            // Phase 0 -> 1: Blocked for 1.0s (60 ticks at 60Hz)
            for _ in 0..<60 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.005
                ))
                if out.r2 != 0 || out.l2 != 0 { sawNonZeroTriggers = true }
                if out.obstaclePhase == .tryClimb {
                    if !enteredTryClimb {
                        enteredTryClimb = true
                        enteredTryClimbAt = t
                    }
                    if out.tapSquare { sawTapSquareTrue = true }
                }
            }

            // Continue stepping through .tryClimb (0.42s) into .verifyClimb
            var enteredVerifyClimb = false
            var verifyTapSquareTrue = false
            for _ in 0..<40 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.006
                ))
                if out.r2 != 0 || out.l2 != 0 { sawNonZeroTriggers = true }
                if out.obstaclePhase == .verifyClimb {
                    enteredVerifyClimb = true
                    if out.tapSquare { verifyTapSquareTrue = true }
                    break
                }
            }

            // Stay in .verifyClimb with pixelDiff=0.006 for >0.55s -> must transition to .detour rightward (lx > 0)
            var enteredDetour = false
            var detourLx: Int16 = 0
            var detourRx: Int16 = 0
            for _ in 0..<50 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.006
                ))
                if out.r2 != 0 || out.l2 != 0 { sawNonZeroTriggers = true }
                if out.obstaclePhase == .detour {
                    enteredDetour = true
                    detourLx = out.lx
                    detourRx = out.rx
                    break
                }
            }

            let ok = enteredTryClimb
                && sawTapSquareTrue
                && enteredVerifyClimb
                && !verifyTapSquareTrue
                && enteredDetour
                && detourLx > 0
                && detourRx > 0
                && !sawNonZeroTriggers
            let detail = ok
                ? String(format: "卡住 %.2fs 進入 .tryClimb(tapSquare=true) → .verifyClimb(pixelDiff=0.006) → .detour 往右繞開 (lx=%d, rx=%d, r2=0, l2=0)", enteredTryClimbAt - 10.0, detourLx, detourRx)
                : "失敗：tryClimb=\(enteredTryClimb) tapSquare=\(sawTapSquareTrue) verify=\(enteredVerifyClimb) detour=\(enteredDetour) lx=\(detourLx) rx=\(detourRx) triggers=\(sawNonZeroTriggers)"
            return (ok, detail)
        }

        suite.run(
            id: "U2.2",
            group: "U2",
            title: "4.5s 冷卻窗內不重複試爬，且二次繞開仍卡住自動反轉方向（右 → 左）"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 20.0

            // Drive through first .tryClimb -> .verifyClimb -> first .detour (openR=0.80 > openL=0.20 -> right lx > 0)
            var firstDetourStart: TimeInterval = -1
            var firstDetourLx: Int16 = 0
            for _ in 0..<180 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.006
                ))
                if out.obstaclePhase == .detour {
                    firstDetourStart = t
                    firstDetourLx = out.lx
                    break
                }
            }

            // Keep blocked for 4.3s (< 4.5s cooldown window):
            // 1) Must NEVER re-enter .tryClimb or emit tapSquare=true
            // 2) First detour finishes (~1.35s) -> .clear -> stuck ~0.95s -> second .detour directly with REVERSED lx (< 0)!
            var sawTryClimbInCooldown = false
            var sawTapSquareInCooldown = false
            var sawClearAfterFirstDetour = false
            var secondDetourEntered = false
            var secondDetourAt: TimeInterval = -1
            var secondDetourLx: Int16 = 0
            var secondDetourRx: Int16 = 0

            let cooldownCheckEnd = firstDetourStart + 4.30
            while t < cooldownCheckEnd {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.005
                ))
                if out.obstaclePhase == .tryClimb { sawTryClimbInCooldown = true }
                if out.tapSquare { sawTapSquareInCooldown = true }
                if !sawClearAfterFirstDetour && out.obstaclePhase == .clear {
                    sawClearAfterFirstDetour = true
                }
                if sawClearAfterFirstDetour && !secondDetourEntered && out.obstaclePhase == .detour {
                    secondDetourEntered = true
                    secondDetourAt = t
                    secondDetourLx = out.lx
                    secondDetourRx = out.rx
                }
            }

            // Also verify after 4.5s cooldown expires, a subsequent blocked episode can tryClimb again
            var allowedTryClimbAfterCooldown = false
            for _ in 0..<180 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.20, depthOpenC: 0.15, depthOpenR: 0.80,
                    pixelDiff: 0.005
                ))
                if out.obstaclePhase == .tryClimb && out.tapSquare {
                    allowedTryClimbAfterCooldown = true
                    break
                }
            }

            let ok = (firstDetourStart > 0)
                && (firstDetourLx > 0)
                && !sawTryClimbInCooldown
                && !sawTapSquareInCooldown
                && sawClearAfterFirstDetour
                && secondDetourEntered
                && (secondDetourLx < 0)
                && (secondDetourRx < 0)
                && ((secondDetourAt - firstDetourStart) < 4.5)
                && allowedTryClimbAfterCooldown
            let detail = ok
                ? String(format: "首次繞開向右 (lx=%d)；4.3s 冷卻窗內 0 次 tryClimb / 0 次 tapSquare；%.2fs 時二次卡住直接繞開並反轉向左 (lx=%d, rx=%d)；4.5s 冷卻期滿後恢復可試爬", firstDetourLx, secondDetourAt - firstDetourStart, secondDetourLx, secondDetourRx)
                : "失敗：firstLx=\(firstDetourLx) tryInCD=\(sawTryClimbInCooldown) sqInCD=\(sawTapSquareInCooldown) clear=\(sawClearAfterFirstDetour) second=\(secondDetourEntered) secondLx=\(secondDetourLx) afterCD=\(allowedTryClimbAfterCooldown)"
            return (ok, detail)
        }

        suite.run(
            id: "U2.3",
            group: "U2",
            title: "開闊側在左 (openL > openR) 時首次往左繞開，二次卡住反轉往右繞開"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 50.0

            var firstDetourLx: Int16 = 0
            var firstDetourStart: TimeInterval = -1
            for _ in 0..<180 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.85, depthOpenC: 0.15, depthOpenR: 0.18,
                    pixelDiff: 0.006
                ))
                if out.obstaclePhase == .detour {
                    firstDetourLx = out.lx
                    firstDetourStart = t
                    break
                }
            }

            var sawClear = false
            var secondDetourLx: Int16 = 0
            var sawTryClimbInCooldown = false
            while t < firstDetourStart + 4.20 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.85, depthOpenC: 0.15, depthOpenR: 0.18,
                    pixelDiff: 0.005
                ))
                if out.obstaclePhase == .tryClimb || out.tapSquare { sawTryClimbInCooldown = true }
                if !sawClear && out.obstaclePhase == .clear { sawClear = true }
                if sawClear && secondDetourLx == 0 && out.obstaclePhase == .detour {
                    secondDetourLx = out.lx
                }
            }

            let ok = (firstDetourLx < 0) && (secondDetourLx > 0) && !sawTryClimbInCooldown
            let detail = ok
                ? "openL=0.85 > openR=0.18 首次往左繞開 (lx=\(firstDetourLx))，4.5s 內無重複試爬，二次卡住反轉往右 (lx=\(secondDetourLx))"
                : "失敗：firstLx=\(firstDetourLx) secondLx=\(secondDetourLx) tryInCD=\(sawTryClimbInCooldown)"
            return (ok, detail)
        }

        suite.run(
            id: "U2.4",
            group: "U2",
            title: "試爬成功（.verifyClimb 時 pixelDiff >= 0.022 且 depthOpenC >= 0.28）立刻恢復 .clear"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 80.0
            var reachedVerify = false
            for _ in 0..<120 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "on_foot",
                    depthOpenL: 0.30, depthOpenC: 0.15, depthOpenR: 0.70,
                    pixelDiff: 0.005
                ))
                if out.obstaclePhase == .verifyClimb {
                    reachedVerify = true
                    break
                }
            }
            t += dt
            _ = fsm.step(makeInput(
                nowTs: t, dt: dt, fsm: "on_foot",
                depthOpenL: 0.50, depthOpenC: 0.45, depthOpenR: 0.50,
                pixelDiff: 0.032
            ))
            let phaseAfterClear = fsm.obstaclePhase
            let ok = reachedVerify && (phaseAfterClear == .clear)
            let detail = ok
                ? "進入 .verifyClimb 後輸入 pixelDiff=0.032, depthOpenC=0.45，成功恢復 .clear（不誤進 .detour）"
                : "失敗：reachedVerify=\(reachedVerify) phaseAfterClear=\(phaseAfterClear.rawValue)"
            return (ok, detail)
        }

        // =====================================================================
        // U3: UnifiedS0FSMController 通緝逃離紅藍區（步行與駕車）
        // =====================================================================
        suite.run(
            id: "U3.1",
            group: "U3",
            title: "步行通緝逃離紅藍區（wantedStars=3, policeCentroidX=+0.65, policeEscapeSteerX=-0.85）"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 100.0

            var allTookControl = true
            var allLxNegative = true
            var allLySprintForward = true
            var allTriggersZero = true
            var holdCrossTrueCount = 0
            var first12HoldCrossAllTrue = true
            var finalLx: Int16 = 0
            var finalLy: Int16 = 0

            for tick in 1...18 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "wanted_evasion",
                    isDrivingConfirmed: false,
                    wantedStars: 3,
                    policeAlert: true,
                    policeZoneRatio: 0.18,
                    policeCentroidX: 0.65,
                    policeCentroidY: 0.0,
                    policeEscapeSteerX: -0.85,
                    depthOpenL: 0.65, depthOpenC: 0.72, depthOpenR: 0.65,
                    pixelDiff: 0.04
                ))
                if !out.tookControl { allTookControl = false }
                if !(out.lx < 0) { allLxNegative = false }
                if !(out.ly < -25000) { allLySprintForward = false }
                if out.r2 != 0 || out.l2 != 0 { allTriggersZero = false }
                if out.holdCross { holdCrossTrueCount += 1 }
                if tick <= 12 && !out.holdCross { first12HoldCrossAllTrue = false }
                finalLx = out.lx
                finalLy = out.ly
            }

            // Also verify when fsm="on_foot" with wantedStars=3 triggers the same evasion
            let fsm2 = UnifiedS0FSMController()
            let outOnFootWanted = fsm2.step(makeInput(
                nowTs: 200.0, dt: dt, fsm: "on_foot",
                isDrivingConfirmed: false,
                wantedStars: 3,
                policeAlert: true,
                policeZoneRatio: 0.18,
                policeCentroidX: 0.65,
                policeCentroidY: 0.0,
                policeEscapeSteerX: -0.85,
                depthOpenL: 0.65, depthOpenC: 0.72, depthOpenR: 0.65,
                pixelDiff: 0.04
            ))
            let onFootWantedOk = outOnFootWanted.tookControl
                && outOnFootWanted.lx < 0
                && outOnFootWanted.ly < -25000
                && outOnFootWanted.holdCross
                && outOnFootWanted.r2 == 0
                && outOnFootWanted.l2 == 0

            let ok = allTookControl
                && allLxNegative
                && allLySprintForward
                && allTriggersZero
                && first12HoldCrossAllTrue
                && (holdCrossTrueCount == 13)
                && onFootWantedOk
            let detail = ok
                ? "18 ticks 全程 lx<0（收斂至 \(finalLx)）、ly=\(finalLy) (< -25000)、前 12 ticks holdCross=true（週期 13/18 衝刺）、r2=0, l2=0；fsm='on_foot'+3★ 同樣觸發"
                : "失敗：took=\(allTookControl) lxNeg=\(allLxNegative)(\(finalLx)) ly=\(finalLy) trig0=\(allTriggersZero) cross12=\(first12HoldCrossAllTrue) crossCnt=\(holdCrossTrueCount) onFootWanted=\(onFootWantedOk)"
            return (ok, detail)
        }

        suite.run(
            id: "U3.2",
            group: "U3",
            title: "駕車通緝逃離紅藍區（isDrivingConfirmed=true, wantedStars=2, policeCentroidX=-0.60, policeEscapeSteerX=+0.85）"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0
            var t: TimeInterval = 300.0

            var allTookControl = true
            var allLxPositive = true
            var allR2AtLeast190 = true
            var allL2Zero = true
            var minR2: UInt8 = 255
            var maxR2: UInt8 = 0
            var finalLx: Int16 = 0

            for _ in 1...20 {
                t += dt
                let out = fsm.step(makeInput(
                    nowTs: t, dt: dt, fsm: "driving",
                    isDrivingConfirmed: true,
                    wantedStars: 2,
                    policeAlert: true,
                    policeZoneRatio: 0.18,
                    policeCentroidX: -0.60,
                    policeCentroidY: 0.0,
                    policeEscapeSteerX: 0.85,
                    depthOpenL: 0.60, depthOpenC: 0.72, depthOpenR: 0.60,
                    pixelDiff: 0.05,
                    frontCollisionRisk: false
                ))
                if !out.tookControl { allTookControl = false }
                if !(out.lx > 0) { allLxPositive = false }
                if out.r2 < 190 { allR2AtLeast190 = false }
                if out.l2 != 0 { allL2Zero = false }
                if out.r2 < minR2 { minR2 = out.r2 }
                if out.r2 > maxR2 { maxR2 = out.r2 }
                finalLx = out.lx
            }

            let ok = allTookControl && allLxPositive && allR2AtLeast190 && allL2Zero
            let detail = ok
                ? "20 ticks 全程 lx>0（收斂至 +\(finalLx)）、r2 範圍 [\(minR2), \(maxR2)] (>= 190)、l2=0、tookControl=true"
                : "失敗：took=\(allTookControl) lxPos=\(allLxPositive)(\(finalLx)) r2>=190:\(allR2AtLeast190)(min=\(minR2)) l2==0:\(allL2Zero)"
            return (ok, detail)
        }

        suite.run(
            id: "U3.3",
            group: "U3",
            title: "駕車通緝前方遇障急煞（depthOpenC < 0.16 必須 r2=0, l2>=200；>=0.16 恢復加速）"
        ) {
            let fsm = UnifiedS0FSMController()
            let dt = 1.0 / 60.0

            // Imminent wall: depthOpenC = 0.12 (< 0.16)
            let brakeOut = fsm.step(makeInput(
                nowTs: 400.0, dt: dt, fsm: "wanted_evasion",
                isDrivingConfirmed: true,
                wantedStars: 2,
                policeAlert: true,
                policeZoneRatio: 0.18,
                policeCentroidX: -0.60,
                policeCentroidY: 0.0,
                policeEscapeSteerX: 0.85,
                depthOpenL: 0.40, depthOpenC: 0.12, depthOpenR: 0.70,
                pixelDiff: 0.05,
                frontCollisionRisk: false
            ))

            // Boundary just below 0.16: depthOpenC = 0.159
            let boundaryBrake = fsm.step(makeInput(
                nowTs: 400.02, dt: dt, fsm: "wanted_evasion",
                isDrivingConfirmed: true,
                wantedStars: 2,
                policeAlert: true,
                policeZoneRatio: 0.18,
                policeCentroidX: -0.60,
                policeCentroidY: 0.0,
                policeEscapeSteerX: 0.85,
                depthOpenL: 0.40, depthOpenC: 0.159, depthOpenR: 0.70,
                pixelDiff: 0.05,
                frontCollisionRisk: false
            ))

            // Boundary just above 0.16: depthOpenC = 0.161 -> resume throttle
            let boundaryGo = fsm.step(makeInput(
                nowTs: 400.04, dt: dt, fsm: "wanted_evasion",
                isDrivingConfirmed: true,
                wantedStars: 2,
                policeAlert: true,
                policeZoneRatio: 0.18,
                policeCentroidX: -0.60,
                policeCentroidY: 0.0,
                policeEscapeSteerX: 0.85,
                depthOpenL: 0.40, depthOpenC: 0.161, depthOpenR: 0.70,
                pixelDiff: 0.05,
                frontCollisionRisk: false
            ))

            let ok = brakeOut.tookControl
                && (brakeOut.r2 == 0)
                && (brakeOut.l2 >= 200)
                && (brakeOut.obstaclePhase == .detour)
                && (boundaryBrake.r2 == 0)
                && (boundaryBrake.l2 >= 200)
                && (boundaryGo.r2 >= 190)
                && (boundaryGo.l2 == 0)
            let detail = ok
                ? "depthOpenC=0.12 → r2=\(brakeOut.r2), l2=\(brakeOut.l2) (>=200), phase=.detour；邊界 0.159 急煞 (r2=0, l2=\(boundaryBrake.l2))；邊界 0.161 恢復加速 (r2=\(boundaryGo.r2), l2=0)"
                : "失敗：brake(r2=\(brakeOut.r2), l2=\(brakeOut.l2), phase=\(brakeOut.obstaclePhase.rawValue)) b0.159(r2=\(boundaryBrake.r2), l2=\(boundaryBrake.l2)) b0.161(r2=\(boundaryGo.r2), l2=\(boundaryGo.l2))"
            return (ok, detail)
        }

        suite.emitJSONAndExit()
    }
}
