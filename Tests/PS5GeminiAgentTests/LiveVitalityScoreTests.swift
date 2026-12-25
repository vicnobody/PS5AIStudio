#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import AppKit
import Foundation
import SwiftUI
@testable import PS5GeminiAgent

final class LiveVitalityScoreTests: XCTestCase {
    private var projectRootURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    // MARK: - 1. Cruising (>= 75) & Active Non-Driving SF (35..55)

    func testCruisingScoresHighWithAndWithoutGPSAndNonDrivingSF() {
        let tracker = V3LiveVitalityScoreTracker()

        // Cruising in vehicle WITHOUT GPS: S_progress=45, S_safety=23.5, S_stage=10 -> 78.5 >= 75
        let noGps = tracker.tick(
            nowSec: 1.0,
            s1State: .inVehicle,
            motion: 3.8,
            rawNeuralRiskProb: 0.10,
            uC: 0.75,
            gpsDetected: false,
            activeTag: "corridor_sf_drive"
        )
        XCTAssertGreaterThanOrEqual(noGps.liveScore, 75.0)
        XCTAssertEqual(noGps.liveScoreReasonZh, "✅ 穩定行駛巡航")
        XCTAssertFalse(noGps.survivalRecommended)
        XCTAssertFalse(noGps.scoreDropAlert)

        // Cruising WITH GPS over several seconds climbs above 90
        var withGps = noGps
        for sec in 2...12 {
            withGps = tracker.tick(
                nowSec: Double(sec),
                s1State: .inVehicle,
                motion: 4.0,
                rawNeuralRiskProb: 0.05,
                uC: 0.85,
                gpsDetected: true,
                activeTag: "corridor_sf_drive"
            )
        }
        XCTAssertGreaterThanOrEqual(withGps.liveScore, 92.0)
        XCTAssertEqual(withGps.liveScoreReasonZh, "✅ 走廊巡航 +GPS")
        XCTAssertEqual(withGps.sStage, 15.0, accuracy: 1e-6)

        // Active non-driving SF (e.g., qte_lockpick / lock_and_approach / sell_car_menu) gives S_progress in 35..55
        let sfTracker = V3LiveVitalityScoreTracker()
        for skillTag in ["lock_and_approach", "qte_lockpick", "switch_seat", "navigate_menu_atlas", "steal_car", "sell_car_menu"] {
            sfTracker.reset()
            let snap = sfTracker.tick(
                nowSec: 1.0,
                s1State: .onFoot,
                motion: 1.0,
                rawNeuralRiskProb: 0.10,
                uC: 0.70,
                activeTag: skillTag,
                hasActiveQTEOrMenuStep: true
            )
            XCTAssertGreaterThanOrEqual(snap.sProgress, 35.0, "Non-driving SF \(skillTag) S_progress should be >= 35")
            XCTAssertLessThanOrEqual(snap.sProgress, 55.0, "Non-driving SF \(skillTag) S_progress should be <= 55")
            XCTAssertEqual(snap.sStage, 6.0, accuracy: 1e-6)
        }
    }

    // MARK: - 2. Wall-Stall Drop (< 40 within 5s) & 1 Hz Rate Gating

    func testWallStallDropsBelow40Within5SecondsAndIgnoresSubSecondTicks() {
        let tracker = V3LiveVitalityScoreTracker()

        // Establish healthy cruise at ~96
        var snap = tracker.tick(
            nowSec: 0.0,
            s1State: .inVehicle,
            motion: 4.0,
            rawNeuralRiskProb: 0.05,
            uC: 0.85,
            gpsDetected: true,
            activeTag: "corridor_sf_drive"
        )
        XCTAssertGreaterThanOrEqual(snap.liveScore, 90.0)
        XCTAssertEqual(snap.liveScoreHistory60.count, 1)

        // Sub-second 60Hz calls must NOT append extra ring points
        for frame in 1...30 {
            let subSnap = tracker.tick(
                nowSec: Double(frame) / 60.0,
                s1State: .inVehicle,
                motion: 4.0,
                rawNeuralRiskProb: 0.05,
                uC: 0.85,
                gpsDetected: true
            )
            XCTAssertEqual(subSnap.liveScoreHistory60.count, 1)
        }

        // Now wall-pin for 5 consecutive seconds (motion < 0.35)
        for sec in 1...5 {
            snap = tracker.tick(
                nowSec: Double(sec),
                s1State: .inVehicle,
                motion: 0.05,
                rawNeuralRiskProb: 0.25,
                uC: 0.20,
                gpsDetected: true,
                activeTag: "corridor_sf_drive"
            )
            XCTAssertEqual(snap.stalledSec, sec)
        }
        XCTAssertLessThan(snap.liveScore, 40.0, "Wall stall must drop V(t) < 40 within 5s, got \(snap.liveScore)")
        XCTAssertTrue(snap.survivalRecommended)
        XCTAssertTrue(snap.liveScoreReasonZh.contains("卡柱不動 5s (-50)"), "Unexpected reason: \(snap.liveScoreReasonZh)")
        XCTAssertEqual(snap.liveScoreHistory60.count, 6)
        XCTAssertLessThan(snap.liveScoreSlope10s, -12.0)
    }

    // MARK: - 3. Hard Red-Card Slam: is_busted / Wasted / TriLeak (<= 5)

    func testHardRedCardsSlamImmediatelyToFiveOrBelow() {
        // Case A: is_busted
        let bustedTracker = V3LiveVitalityScoreTracker()
        _ = bustedTracker.tick(nowSec: 1.0, s1State: .inVehicle, motion: 4.0, rawNeuralRiskProb: 0.02, uC: 0.90, gpsDetected: true)
        XCTAssertGreaterThanOrEqual(bustedTracker.latest.liveScore, 95.0)
        let bustedSnap = bustedTracker.tick(nowSec: 2.0, s1State: .busted, motion: 0.0, isBusted: true)
        XCTAssertEqual(bustedSnap.liveScoreRaw, 0.0, accuracy: 1e-6)
        XCTAssertLessThanOrEqual(bustedSnap.liveScore, 5.0)
        XCTAssertTrue(bustedSnap.survivalRecommended)
        XCTAssertTrue(bustedSnap.liveScoreReasonZh.contains("Busted"))

        // Case B: Wasted
        let wastedTracker = V3LiveVitalityScoreTracker()
        _ = wastedTracker.tick(nowSec: 1.0, s1State: .inVehicle, motion: 4.0, rawNeuralRiskProb: 0.02, uC: 0.90, gpsDetected: true)
        let wastedSnap = wastedTracker.tick(nowSec: 2.0, s1State: .onFoot, motion: 0.0, isWasted: true)
        XCTAssertEqual(wastedSnap.liveScoreRaw, 0.0, accuracy: 1e-6)
        XCTAssertLessThanOrEqual(wastedSnap.liveScore, 5.0)
        XCTAssertTrue(wastedSnap.liveScoreReasonZh.contains("Wasted"))

        // Case C: Sub-second TriLeak latched and slammed on next 1 Hz tick
        let triTracker = V3LiveVitalityScoreTracker()
        _ = triTracker.tick(nowSec: 1.0, s1State: .inVehicle, motion: 4.0, rawNeuralRiskProb: 0.02, uC: 0.90, gpsDetected: true)
        _ = triTracker.tick(nowSec: 1.4, s1State: .inVehicle, motion: 3.5, isTriLeak: true) // mid-second 60Hz spike
        let triSnap = triTracker.tick(nowSec: 2.0, s1State: .inVehicle, motion: 2.0, isTriLeak: false)
        XCTAssertEqual(triSnap.liveScoreRaw, 0.0, accuracy: 1e-6)
        XCTAssertLessThanOrEqual(triSnap.liveScore, 5.0)
        XCTAssertTrue(triSnap.liveScoreReasonZh.contains("TriLeak"))
    }

    // MARK: - 4. Survival SF Bounce (+20) V-Recovery

    func testSurvivalSFBounceAdds20PulseForCrispVRecovery() {
        let survivalTags = ["ego_stuck_rev", "bumper_unstuck", "switch_seat", "k3_hotwire"]
        for tag in survivalTags {
            let withBounce = V3LiveVitalityScoreTracker()
            let baseline = V3LiveVitalityScoreTracker()

            // Drive into wall-stall on both trackers
            for sec in 0...5 {
                let isCruise = (sec == 0)
                _ = withBounce.tick(
                    nowSec: Double(sec),
                    s1State: .inVehicle,
                    motion: isCruise ? 3.5 : 0.0,
                    rawNeuralRiskProb: isCruise ? 0.05 : 0.25,
                    uC: isCruise ? 0.85 : 0.20,
                    gpsDetected: false
                )
                _ = baseline.tick(
                    nowSec: Double(sec),
                    s1State: .inVehicle,
                    motion: isCruise ? 3.5 : 0.0,
                    rawNeuralRiskProb: isCruise ? 0.05 : 0.25,
                    uC: isCruise ? 0.85 : 0.20,
                    gpsDetected: false
                )
            }
            let stalledScore = withBounce.latest.liveScore
            XCTAssertLessThan(stalledScore, 35.0)

            // Recover motion >= 0.5 with survival SF tag vs neutral tag
            let recBounce = withBounce.tick(
                nowSec: 6.0,
                s1State: .inVehicle,
                motion: 0.85,
                rawNeuralRiskProb: 0.20,
                uC: 0.50,
                gpsDetected: false,
                activeTag: tag
            )
            let recBase = baseline.tick(
                nowSec: 6.0,
                s1State: .inVehicle,
                motion: 0.85,
                rawNeuralRiskProb: 0.20,
                uC: 0.50,
                gpsDetected: false,
                activeTag: "corridor_sf_drive"
            )

            XCTAssertEqual(recBounce.survivalBounce, 20.0, accuracy: 1e-6, "Tag \(tag) should trigger +20 bounce")
            XCTAssertGreaterThan(recBounce.liveScore, stalledScore, "V-recovery must rise above stalled valley for \(tag)")
            XCTAssertGreaterThan(recBounce.liveScoreRaw, recBase.liveScoreRaw + 19.9, "Raw score must include +20 pulse for \(tag)")
            XCTAssertGreaterThan(recBounce.liveScore, recBase.liveScore + 6.9, "EMA V(t) must reflect +7.0 immediate boost for \(tag)")
            XCTAssertEqual(recBounce.liveScoreReasonZh, "🛡️ 活命 SF 脫困反彈 (+20)")
        }
    }

    // MARK: - 5. 60-Point Ring Buffer Cap & 10s Slope

    func test60PointSlidingRingCapAndExact10sSlope() {
        let tracker = V3LiveVitalityScoreTracker()
        for sec in 0..<85 {
            let motion = sec < 70 ? 4.0 : 0.0
            let uC = sec < 70 ? 0.85 : 0.20
            _ = tracker.tick(
                nowSec: Double(sec),
                s1State: .inVehicle,
                motion: motion,
                rawNeuralRiskProb: 0.05,
                uC: uC,
                gpsDetected: true
            )
        }
        let snap = tracker.latest
        XCTAssertEqual(snap.liveScoreHistory60.count, 60, "History must cap strictly at 60 1Hz samples")
        XCTAssertEqual(snap.sampleCount, 85)
        let expectedSlope = snap.liveScoreHistory60[59] - snap.liveScoreHistory60[49]
        XCTAssertEqual(snap.liveScoreSlope10s, expectedSlope, accuracy: 1e-9)
        XCTAssertEqual(snap.liveScore, snap.liveScoreHistory60[59], accuracy: 1e-9)
    }

    // MARK: - 6. scoreDropAlert Trigger at 15s Continuous V(t) < 30

    func testScoreDropAlertTriggersAt15ContinuousSecondsBelow30() {
        let tracker = V3LiveVitalityScoreTracker()
        // Start directly below 30 (e.g., water + stalled)
        var snap = tracker.tick(
            nowSec: 1.0,
            s1State: .inWater,
            motion: 0.0,
            rawNeuralRiskProb: 0.75,
            uC: 0.20,
            isInWater: true
        )
        XCTAssertLessThan(snap.liveScore, 30.0)
        XCTAssertEqual(snap.consecutiveLowSec, 1)
        XCTAssertFalse(snap.scoreDropAlert)

        for sec in 2...14 {
            snap = tracker.tick(
                nowSec: Double(sec),
                s1State: .inWater,
                motion: 0.0,
                rawNeuralRiskProb: 0.75,
                uC: 0.20,
                isInWater: true
            )
            XCTAssertEqual(snap.consecutiveLowSec, sec)
            XCTAssertFalse(snap.scoreDropAlert, "Must NOT alert before 15s (sec=\(sec))")
        }

        // 15th continuous second < 30 triggers scoreDropAlert
        snap = tracker.tick(
            nowSec: 15.0,
            s1State: .inWater,
            motion: 0.0,
            rawNeuralRiskProb: 0.75,
            uC: 0.20,
            isInWater: true
        )
        XCTAssertEqual(snap.consecutiveLowSec, 15)
        XCTAssertTrue(snap.scoreDropAlert)
        XCTAssertTrue(snap.survivalRecommended)

        // Recovering above 30 clears consecutiveLowSec & scoreDropAlert
        for sec in 16...24 {
            snap = tracker.tick(
                nowSec: Double(sec),
                s1State: .inVehicle,
                motion: 4.0,
                rawNeuralRiskProb: 0.05,
                uC: 0.85,
                gpsDetected: true
            )
        }
        XCTAssertGreaterThanOrEqual(snap.liveScore, 30.0)
        XCTAssertEqual(snap.consecutiveLowSec, 0)
        XCTAssertFalse(snap.scoreDropAlert)
    }

    // MARK: - 7. Wanted/LowHP (-40), Unintended Pause > 3s (-50), Intentional Menu Exempt

    func testWantedPenaltyAndUnintendedPauseMenuPenalty() {
        let tracker = V3LiveVitalityScoreTracker()
        let wantedSnap = tracker.tick(
            nowSec: 1.0,
            s1State: .inVehicle,
            motion: 3.5,
            rawNeuralRiskProb: 0.10,
            uC: 0.80,
            gpsDetected: true,
            isWanted: true
        )
        XCTAssertEqual(wantedSnap.pStall, 40.0, accuracy: 1e-6)
        XCTAssertEqual(wantedSnap.liveScoreReasonZh, "🚨 警星/遇險 (-40)")

        // Unintended pause menu > 3s adds -50
        let pauseTracker = V3LiveVitalityScoreTracker()
        for sec in 1...3 {
            let s = pauseTracker.tick(nowSec: Double(sec), s1State: .menu, motion: 0.0, isUnintendedPauseMenu: true)
            XCTAssertEqual(s.unintendedPauseSec, sec)
            XCTAssertLessThan(s.pStall, 50.0, "Unintended pause <= 3s should not yet apply -50")
        }
        let pause4 = pauseTracker.tick(nowSec: 4.0, s1State: .menu, motion: 0.0, isUnintendedPauseMenu: true)
        XCTAssertEqual(pause4.unintendedPauseSec, 4)
        XCTAssertGreaterThanOrEqual(pause4.pStall, 50.0)
        XCTAssertTrue(pause4.liveScoreReasonZh.contains("誤開暫停選單 4s (-50)"))

        // Intentional sell_car_menu / waypoint menu must NOT incur stall or pause penalty
        let menuTracker = V3LiveVitalityScoreTracker()
        for sec in 1...5 {
            let s = menuTracker.tick(
                nowSec: Double(sec),
                s1State: .menu,
                motion: 0.0,
                activeTag: "sell_car_menu",
                isIntentionalBrakeOrMenu: true,
                hasActiveQTEOrMenuStep: true
            )
            XCTAssertEqual(s.stalledSec, 0)
            XCTAssertEqual(s.unintendedPauseSec, 0)
            XCTAssertEqual(s.pStall, 0.0, accuracy: 1e-6)
        }
    }

    // MARK: - 8. Backend `/api/v3/status`, `ctx.obs`, and `/help/fsm` Integration

    func testPipelineStatusAndMinimalFSMHostExposeVitalityFields() throws {
        // 1) WorldModelV3Pipeline statusDictionary publishes all required fields
        let pipeline = WorldModelV3Pipeline()
        _ = pipeline.liveVitalityTracker.tick(
            nowSec: 10.0,
            s1State: .inVehicle,
            motion: 3.8,
            rawNeuralRiskProb: 0.08,
            uC: 0.85,
            gpsDetected: true,
            activeTag: "corridor_sf_drive"
        )
        let status = pipeline.statusDictionary()
        let liveScore = try XCTUnwrap(status["liveScore"] as? Double)
        let liveScoreRaw = try XCTUnwrap(status["liveScoreRaw"] as? Double)
        let slope10s = try XCTUnwrap(status["liveScoreSlope10s"] as? Double)
        let hist60 = try XCTUnwrap(status["liveScoreHistory60"] as? [Double])
        let reasonZh = try XCTUnwrap(status["liveScoreReasonZh"] as? String)
        let dropAlert = try XCTUnwrap(status["scoreDropAlert"] as? Bool)
        let survRec = try XCTUnwrap(status["survivalRecommended"] as? Bool)
        XCTAssertGreaterThanOrEqual(liveScore, 90.0)
        XCTAssertGreaterThanOrEqual(liveScoreRaw, 90.0)
        XCTAssertEqual(slope10s, 0.0, accuracy: 1e-6)
        XCTAssertEqual(hist60.count, 1)
        XCTAssertEqual(reasonZh, "✅ 走廊巡航 +GPS")
        XCTAssertFalse(dropAlert)
        XCTAssertFalse(survRec)

        // 2) V3MinimalFSMHost exposes obs.liveScore, obs.liveScoreSlope10s, obs.scoreDropAlert, obs.survivalRecommended to JS
        let guardsJS = try String(
            contentsOf: projectRootURL.appendingPathComponent("config/fsm/static_guards.js"),
            encoding: .utf8
        )
        let inspectJS = """
        registerSkill("inspect_vitality_obs", function*(ctx) {
          while (true) {
            const o = ctx.obs;
            yield {
              lx: 0,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: o.liveScore / 100.0,
              l2: o.survivalRecommended ? 1.0 : 0.0,
              tag: [
                Number(o.liveScore).toFixed(1),
                Number(o.liveScoreSlope10s).toFixed(1),
                o.scoreDropAlert ? "ALERT" : "OK",
                o.survivalRecommended ? "SURV" : "NORM"
              ].join("|")
            };
          }
        });
        """
        final class NoopMatcher: MinimalCVMatcher {
            func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double { 0.0 }
        }
        let host = V3MinimalFSMHost(staticGuardsSource: guardsJS, matcher: NoopMatcher())
        try host.hotReload(taskScripts: [inspectJS], entrySkill: "inspect_vitality_obs").get()

        let obs = MinimalObs(
            s1: "in_vehicle",
            motion: 0.1,
            zDelta: 0.02,
            dt: 1.0 / 60.0,
            engineRunning: true,
            liveScore: 24.5,
            liveScoreSlope10s: -31.2,
            scoreDropAlert: true,
            survivalRecommended: true,
            mlAct: MinimalAction(),
            rawFrame: nil
        )
        let stepRes = host.step(obs: obs)
        XCTAssertEqual(stepRes.action.tag, "24.5|-31.2|ALERT|SURV")
        XCTAssertEqual(stepRes.action.r2, 0.245, accuracy: 1e-4)
        XCTAssertEqual(stepRes.action.l2, 1.0, accuracy: 1e-6)

        // 3) /help/fsm JSON & Markdown document all 4 obs vitality fields
        let fsmJson = WebControllerHelpDocs.fsmJSON(port: 8766)
        let obsSchema = try XCTUnwrap(fsmJson["obsSchema"] as? [String: String])
        let fsmMd = WebControllerHelpDocs.fsmMarkdown(port: 8766)
        for key in ["liveScore", "liveScoreSlope10s", "scoreDropAlert", "survivalRecommended"] {
            XCTAssertNotNil(obsSchema[key], "Missing \(key) in /help/fsm?format=json")
            XCTAssertTrue(fsmMd.contains("`\(key)`"), "Missing `\(key)` in /help/fsm markdown")
        }
    }

    // MARK: - 9. Optional Native SwiftUI Sparkline Visual Preview Export (env-gated)

    @MainActor
    func testRenderNativeSparklinePreviewIfRequested() throws {
        guard let outPath = ProcessInfo.processInfo.environment["RENDER_VITALITY_SPARKLINE_PNG"],
              !outPath.isEmpty else {
            return
        }

        // Scenario 1: 60s realistic trajectory (cruise -> wall stall -> survival V-bounce -> +GPS cruise)
        let healthyTracker = V3LiveVitalityScoreTracker()
        for sec in 0..<60 {
            if sec < 24 {
                _ = healthyTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 3.6 + 0.3 * sin(Double(sec) * 0.4), rawNeuralRiskProb: 0.08, uC: 0.84, gpsDetected: true, activeTag: "corridor_sf_drive")
            } else if sec < 30 {
                _ = healthyTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 0.05, rawNeuralRiskProb: 0.45, uC: 0.18, gpsDetected: true, activeTag: "corridor_sf_drive")
            } else if sec < 34 {
                _ = healthyTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 1.4, rawNeuralRiskProb: 0.15, uC: 0.55, gpsDetected: true, activeTag: "bumper_unstuck")
            } else {
                _ = healthyTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 3.9, rawNeuralRiskProb: 0.06, uC: 0.88, gpsDetected: true, activeTag: "corridor_sf_drive")
            }
        }
        let healthySnap = healthyTracker.latest

        // Scenario 2: Mid-recovery survival V-bounce (amber zone)
        let bounceTracker = V3LiveVitalityScoreTracker()
        for sec in 0..<60 {
            if sec < 52 {
                _ = bounceTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 3.4, rawNeuralRiskProb: 0.10, uC: 0.78, gpsDetected: false, activeTag: "corridor_sf_drive")
            } else if sec < 58 {
                _ = bounceTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 0.04, rawNeuralRiskProb: 0.35, uC: 0.20, gpsDetected: false, activeTag: "corridor_sf_drive")
            } else {
                _ = bounceTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 1.35, rawNeuralRiskProb: 0.14, uC: 0.58, gpsDetected: false, activeTag: "ego_stuck_rev")
            }
        }
        let bounceSnap = bounceTracker.latest

        // Scenario 3: Sustained drop alert (< 30 for >= 15s, red zone + alert banner)
        let alertTracker = V3LiveVitalityScoreTracker()
        for sec in 0..<60 {
            if sec < 40 {
                _ = alertTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 3.5, rawNeuralRiskProb: 0.08, uC: 0.82, gpsDetected: true, activeTag: "corridor_sf_drive")
            } else {
                _ = alertTracker.tick(nowSec: Double(sec), s1State: .inVehicle, motion: 0.02, rawNeuralRiskProb: 0.72, uC: 0.12, gpsDetected: true, activeTag: "corridor_sf_drive")
            }
        }
        let alertSnap = alertTracker.latest

        let showcase = VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("📈 Native SwiftUI 60s Live Vitality Sparkline")
                    .font(.system(size: 13.0, weight: .black))
                    .foregroundColor(.white)
                Spacer()
                Text("0% GPU · <0.05ms CPU · 1Hz Ring")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
            }
            V3LiveVitalityScoreCard(snapshot: healthySnap)
            V3LiveVitalityScoreCard(snapshot: bounceSnap)
            V3LiveVitalityScoreCard(snapshot: alertSnap)
        }
        .padding(16)
        .frame(width: 580)
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .environment(\.colorScheme, .dark)

        let renderer = ImageRenderer(content: showcase)
        renderer.scale = 2.0
        guard let cgImg = renderer.cgImage else {
            XCTFail("ImageRenderer returned nil CGImage")
            return
        }
        let nsImg = NSImage(cgImage: cgImg, size: NSSize(width: cgImg.width / 2, height: cgImg.height / 2))
        guard let tiff = nsImg.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else {
            XCTFail("Failed to encode PNG from ImageRenderer")
            return
        }
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try png.write(to: url, options: .atomic)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outPath), "Rendered preview PNG missing at \(outPath)")
    }
}

#if !canImport(XCTest)
@Suite("LiveVitalityScoreTests")
struct LiveVitalityScoreSwiftTestingBridge {
    @Test func cruisingScoresHighWithAndWithoutGPSAndNonDrivingSF() {
        LiveVitalityScoreTests().testCruisingScoresHighWithAndWithoutGPSAndNonDrivingSF()
    }

    @Test func wallStallDropsBelow40Within5SecondsAndIgnoresSubSecondTicks() {
        LiveVitalityScoreTests().testWallStallDropsBelow40Within5SecondsAndIgnoresSubSecondTicks()
    }

    @Test func hardRedCardsSlamImmediatelyToFiveOrBelow() {
        LiveVitalityScoreTests().testHardRedCardsSlamImmediatelyToFiveOrBelow()
    }

    @Test func survivalSFBounceAdds20PulseForCrispVRecovery() {
        LiveVitalityScoreTests().testSurvivalSFBounceAdds20PulseForCrispVRecovery()
    }

    @Test func sixtyPointSlidingRingCapAndExact10sSlope() {
        LiveVitalityScoreTests().test60PointSlidingRingCapAndExact10sSlope()
    }

    @Test func scoreDropAlertTriggersAt15ContinuousSecondsBelow30() {
        LiveVitalityScoreTests().testScoreDropAlertTriggersAt15ContinuousSecondsBelow30()
    }

    @Test func wantedPenaltyAndUnintendedPauseMenuPenalty() {
        LiveVitalityScoreTests().testWantedPenaltyAndUnintendedPauseMenuPenalty()
    }

    @Test func pipelineStatusAndMinimalFSMHostExposeVitalityFields() throws {
        try LiveVitalityScoreTests().testPipelineStatusAndMinimalFSMHostExposeVitalityFields()
    }

    @Test @MainActor func renderNativeSparklinePreviewIfRequested() throws {
        try LiveVitalityScoreTests().testRenderNativeSparklinePreviewIfRequested()
    }
}

@_cdecl("ps5_run_live_vitality_score_tests")
public func ps5_run_live_vitality_score_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("LiveVitalityScoreTests.testCruisingScoresHighWithAndWithoutGPSAndNonDrivingSF", {
            LiveVitalityScoreTests().testCruisingScoresHighWithAndWithoutGPSAndNonDrivingSF()
        }),
        ("LiveVitalityScoreTests.testWallStallDropsBelow40Within5SecondsAndIgnoresSubSecondTicks", {
            LiveVitalityScoreTests().testWallStallDropsBelow40Within5SecondsAndIgnoresSubSecondTicks()
        }),
        ("LiveVitalityScoreTests.testHardRedCardsSlamImmediatelyToFiveOrBelow", {
            LiveVitalityScoreTests().testHardRedCardsSlamImmediatelyToFiveOrBelow()
        }),
        ("LiveVitalityScoreTests.testSurvivalSFBounceAdds20PulseForCrispVRecovery", {
            LiveVitalityScoreTests().testSurvivalSFBounceAdds20PulseForCrispVRecovery()
        }),
        ("LiveVitalityScoreTests.test60PointSlidingRingCapAndExact10sSlope", {
            LiveVitalityScoreTests().test60PointSlidingRingCapAndExact10sSlope()
        }),
        ("LiveVitalityScoreTests.testScoreDropAlertTriggersAt15ContinuousSecondsBelow30", {
            LiveVitalityScoreTests().testScoreDropAlertTriggersAt15ContinuousSecondsBelow30()
        }),
        ("LiveVitalityScoreTests.testWantedPenaltyAndUnintendedPauseMenuPenalty", {
            LiveVitalityScoreTests().testWantedPenaltyAndUnintendedPauseMenuPenalty()
        }),
        ("LiveVitalityScoreTests.testPipelineStatusAndMinimalFSMHostExposeVitalityFields", {
            try LiveVitalityScoreTests().testPipelineStatusAndMinimalFSMHostExposeVitalityFields()
        }),
    ]
    var failed = 0
    for (name, fn) in cases {
        do {
            try fn()
            print("✅ PASS \(name)")
        } catch {
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    fflush(stdout)
    return failed == 0 ? 0 : 1
}

@_cdecl("ps5_render_live_vitality_sparkline_png")
public func ps5_render_live_vitality_sparkline_png() -> Int32 {
    do {
        try MainActor.assumeIsolated {
            _ = NSApplication.shared
            try LiveVitalityScoreTests().testRenderNativeSparklinePreviewIfRequested()
        }
        return 0
    } catch {
        fputs("❌ Failed to render sparkline PNG: \(error)\n", stderr)
        return 1
    }
}
#endif
