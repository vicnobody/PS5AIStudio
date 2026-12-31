import AppKit
import Foundation
import SwiftUI

private enum V3SyncedPalette {
    static let cardSurface = Color(red: 0.068, green: 0.090, blue: 0.142)
    static let well = Color(red: 0.036, green: 0.048, blue: 0.076)
    static let deepWell = Color(red: 0.026, green: 0.036, blue: 0.058)
    static let roadPurple = Color(red: 0.68, green: 0.36, blue: 0.94)
    static let gpsPurple = Color(red: 0.84, green: 0.42, blue: 1.00)
    static let gpsCyan = Color(red: 0.16, green: 0.85, blue: 0.98)
}

private struct V3SyncedCard<Content: View>: View {
    let accent: Color
    let content: Content

    init(accent: Color = .white.opacity(0.18), @ViewBuilder content: () -> Content) {
        self.accent = accent
        self.content = content()
    }

    var body: some View {
        content
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(V3SyncedPalette.cardSurface)
            .cornerRadius(9)
            .overlay(
                RoundedRectangle(cornerRadius: 9)
                    .stroke(accent.opacity(0.34), lineWidth: 1)
            )
    }
}

// MARK: - 0. High-Signal Meaning Interpreter, Causal Banner, Live Agent Lease Board & cv.match Hit Card

struct V3CalibratedSpeedSnapshot {
    let calibrated01: Double
    let rawEgoSpeed: Double
    let shortBadgeZh: String
    let gaugeTextZh: String
    let color: Color
    let isIdle: Bool
}

struct V3GpsAndMinimapSyncSnapshot {
    let hasAnyGps: Bool
    let hasMinimapRoute: Bool
    let isCyanWaypoint: Bool
    let navSteer: Double
    let gpsBadgeZh: String
    let gpsShortPinZh: String
    let gpsLegendZh: String
    let gpsColor: Color
    let syncDelta: Double
    let syncPillZh: String
    let syncColor: Color
}

struct V3CVMatchSnapshot {
    let hasProbe: Bool
    let matched: Bool
    let score: Double
    let patchNCC: Double
    let computeMs: Double
    let peakX: Double
    let peakY: Double
    let brightCoreRatio: Double
    let radialContrast: Double
}

struct V3CausalMeaningSnapshot {
    let categoryBadgeZh: String
    let headlineZh: String
    let sublineZh: String
    let accentColor: Color
}

enum V3MeaningInterpreter {
    static func calibratedSpeedInfo(
        s1State: V3S1State,
        motionEma: Double,
        egoSpeed: Double,
        flowMagMean: Double,
        finalR2: Double,
        finalL2: Double = 0.0
    ) -> V3CalibratedSpeedSnapshot {
        let raw = egoSpeed.isFinite ? max(0.0, egoSpeed) : 0.0
        switch s1State {
        case .map, .menu, .loading, .cutscene:
            return V3CalibratedSpeedSnapshot(
                calibrated01: 0.0,
                rawEgoSpeed: raw,
                shortBadgeZh: String(format: "⏸️ 介面靜止 (raw %.2f)", raw),
                gaugeTextZh: String(format: "⏸️ 介面靜止 (raw %.2f)", raw),
                color: .secondary,
                isIdle: true
            )
        default:
            break
        }

        let isStationary = (motionEma < 0.35 && finalR2 < 0.05 && flowMagMean < 0.015)
            || (raw < 0.23 && motionEma < 0.22 && finalR2 < 0.05)
        if isStationary {
            return V3CalibratedSpeedSnapshot(
                calibrated01: 0.0,
                rawEgoSpeed: raw,
                shortBadgeZh: String(format: "🛑 靜止怠速 (raw %.2f)", raw),
                gaugeTextZh: String(format: "🛑 靜止怠速 (raw %.2f)", raw),
                color: .orange,
                isIdle: true
            )
        }

        if s1State == .onFoot {
            let walkVal = max(0.06, min(1.0, max(raw - 0.08, min(1.0, motionEma * 0.26))))
            return V3CalibratedSpeedSnapshot(
                calibrated01: walkVal,
                rawEgoSpeed: raw,
                shortBadgeZh: String(format: "🚶 步行移動 %.2f", walkVal),
                gaugeTextZh: String(format: "🚶 步行 %.2f (raw %.2f)", walkVal, raw),
                color: .mint,
                isIdle: false
            )
        }

        if finalL2 > 0.32 && finalR2 < 0.08 {
            let revVal = max(0.06, min(1.0, max(0.0, raw - 0.08)))
            return V3CalibratedSpeedSnapshot(
                calibrated01: revVal,
                rawEgoSpeed: raw,
                shortBadgeZh: String(format: "⏪ 煞車/倒車 (raw %.2f)", raw),
                gaugeTextZh: String(format: "⏪ 煞車/倒車 (raw %.2f)", raw),
                color: .yellow,
                isIdle: false
            )
        }

        let cal = max(0.04, min(1.0, (raw - 0.11) / 0.89))
        let prefix = cal < 0.22 ? "🚗 慢行起步" : "🏎️ 行駛中"
        return V3CalibratedSpeedSnapshot(
            calibrated01: cal,
            rawEgoSpeed: raw,
            shortBadgeZh: String(format: "%@ %.2f", prefix, cal),
            gaugeTextZh: String(format: "%@ %.2f (raw %.2f)", prefix, cal, raw),
            color: .cyan,
            isIdle: false
        )
    }

    static func gpsAndMinimapSyncInfo(s1: V3S1Perception) -> V3GpsAndMinimapSyncSnapshot {
        let mn = s1.minimapNav
        let colorRaw = mn.gpsRouteColor.lowercased()
        let isCyan = colorRaw.contains("cyan") || colorRaw.contains("blue") || colorRaw.contains("teal")
        let hasMinimapRoute = mn.gpsRouteDetected || s1.minimapGpsConf >= 0.25 || abs(s1.minimapNavSteer) > 0.015
        let hasAnyGps = hasMinimapRoute || s1.hasGpsAux
        let rawSteer: Double = {
            if mn.gpsRouteDetected { return mn.correctedNavSteer }
            if s1.minimapGpsConf >= 0.25 || abs(s1.minimapNavSteer) > 0.015 { return s1.minimapNavSteer }
            if s1.hasGpsAux { return s1.navSteerAux }
            return 0.0
        }()
        let navSteer = rawSteer.isFinite ? max(-1.0, min(1.0, rawSteer)) : 0.0

        let gpsBadgeZh: String
        let gpsShortPinZh: String
        let gpsLegendZh: String
        let gpsColor: Color
        if hasMinimapRoute && isCyan {
            gpsBadgeZh = String(format: "🔵青線GPS %+.2f", navSteer)
            gpsShortPinZh = "青線GPS"
            gpsLegendZh = "青線玩家導航"
            gpsColor = V3SyncedPalette.gpsCyan
        } else if hasMinimapRoute {
            gpsBadgeZh = String(format: "🟣紫線GPS %+.2f", navSteer)
            gpsShortPinZh = "紫線GPS"
            gpsLegendZh = "紫線任務GPS"
            gpsColor = V3SyncedPalette.gpsPurple
        } else if s1.hasGpsAux {
            gpsBadgeZh = String(format: "🧭導航GPS %+.2f", navSteer)
            gpsShortPinZh = "導航GPS"
            gpsLegendZh = "雙色GPS導引"
            gpsColor = V3SyncedPalette.gpsCyan
        } else {
            gpsBadgeZh = "⚪無GPS"
            gpsShortPinZh = "無GPS"
            gpsLegendZh = "雙色GPS待命"
            gpsColor = .secondary
        }

        let syncDelta: Double
        let syncPillZh: String
        let syncColor: Color
        if !hasAnyGps {
            syncDelta = 0.0
            syncPillZh = "⚪ 無導航"
            syncColor = .secondary
        } else if !s1.hasRoad && s1.roadFrac < 0.05 {
            syncDelta = abs(navSteer)
            syncPillZh = "🟠 3D無路 (依小地圖)"
            syncColor = .orange
        } else {
            let corridorX: [Double] = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88]
            let hasR9 = s1.corridorRoad9.count == 9
            let hasD9 = s1.corridorDepth9.count == 9
            let rcx = max(-1.0, min(1.0, s1.roadCenterX))
            var drWeights = [Double](repeating: 0.0, count: 9)
            for i in 0..<9 {
                let xi = corridorX[i]
                let rVal: Double = hasR9
                    ? max(0.0, min(1.0, s1.corridorRoad9[i]))
                    : 0.65 * exp(-((xi - rcx) * (xi - rcx)) / (2.0 * 0.45 * 0.45))
                let dRaw: Double = hasD9 ? max(0.0, min(1.0, s1.corridorDepth9[i])) : 0.75
                let dVal: Double = dRaw < 0.30 ? 0.0 : dRaw
                drWeights[i] = dVal * rVal
            }
            let wTot = drWeights.reduce(0.0, +)
            let x3d: Double = wTot > 1e-5
                ? zip(corridorX, drWeights).reduce(0.0) { $0 + $1.0 * $1.1 } / wTot
                : rcx
            let delta = abs(navSteer - x3d)
            syncDelta = delta

            var navKernelW = 0.0
            var navFeasSum = 0.0
            for i in 0..<9 {
                let dx = corridorX[i] - navSteer
                let kw = exp(-(dx * dx) / (2.0 * 0.28 * 0.28))
                navKernelW += kw
                navFeasSum += kw * drWeights[i]
            }
            let rawNavFeas = navKernelW > 1e-6 ? (navFeasSum / navKernelW) : 0.0
            let corridorFeas = max(0.0, min(1.0, rawNavFeas / 0.42))
            let headingAgree = max(0.0, min(1.0, 1.0 - delta / 1.10))

            var camAlign = 1.0
            if mn.arrowDetected {
                let absA = abs(mn.arrowHeadingDeg.truncatingRemainder(dividingBy: 360.0))
                let wrappedA = absA > 180.0 ? 360.0 - absA : absA
                if wrappedA > 30.0 {
                    camAlign = max(0.0, min(1.0, cos(min(90.0, wrappedA) * Double.pi / 180.0)))
                }
            }
            let syncScore = max(0.0, min(1.0, camAlign * (0.55 * headingAgree + 0.45 * corridorFeas)))
            let centerOpen = ((drWeights[3] + drWeights[4] + drWeights[5]) / 3.0) >= 0.24
            let scorePct = Int((syncScore * 100.0).rounded())

            if syncScore >= 0.68 {
                syncPillZh = String(format: "🟢 同步一致 (%d%%·Δ%.2f)", scorePct, delta)
                syncColor = .green
            } else if syncScore >= 0.35 && abs(navSteer) >= 0.28 && centerOpen {
                syncPillZh = String(format: "🟡 路口預轉彎 (%d%%·等3D缺口)", scorePct)
                syncColor = .yellow
            } else {
                syncPillZh = String(format: "🔴 鏡頭/高架失步 (%d%%·3D主控)", scorePct)
                syncColor = .red
            }
        }

        return V3GpsAndMinimapSyncSnapshot(
            hasAnyGps: hasAnyGps,
            hasMinimapRoute: hasMinimapRoute,
            isCyanWaypoint: isCyan,
            navSteer: navSteer,
            gpsBadgeZh: gpsBadgeZh,
            gpsShortPinZh: gpsShortPinZh,
            gpsLegendZh: gpsLegendZh,
            gpsColor: gpsColor,
            syncDelta: syncDelta,
            syncPillZh: syncPillZh,
            syncColor: syncColor
        )
    }

    static func cvMatchSnapshot(from minimalFSMStatus: [String: Any]) -> V3CVMatchSnapshot {
        let lm = (minimalFSMStatus["lastMatch"] as? [String: Any]) ?? [:]
        let score = V3FSMGraphCatalog.extractDouble(lm["score"], fallback: 0.0)
        let ncc = V3FSMGraphCatalog.extractDouble(lm["patchNCC"], fallback: 0.0)
        let ms = V3FSMGraphCatalog.extractDouble(lm["computeMs"], fallback: 0.0)
        let px = V3FSMGraphCatalog.extractDouble(lm["peakX"], fallback: 0.0)
        let py = V3FSMGraphCatalog.extractDouble(lm["peakY"], fallback: 0.0)
        let bc = V3FSMGraphCatalog.extractDouble(lm["brightCoreRatio"], fallback: 0.0)
        let rc = V3FSMGraphCatalog.extractDouble(lm["radialContrast"], fallback: 0.0)
        let matched = (lm["matched"] as? Bool) ?? (score >= 0.65)
        return V3CVMatchSnapshot(
            hasProbe: score > 0.001,
            matched: matched,
            score: max(0.0, min(1.0, score)),
            patchNCC: ncc,
            computeMs: max(0.0, ms),
            peakX: px,
            peakY: py,
            brightCoreRatio: bc,
            radialContrast: rc
        )
    }

    static func friendlyTagZh(_ rawTag: String) -> String {
        let clean = rawTag.trimmingCharacters(in: .whitespacesAndNewlines)
        if clean.isEmpty || clean == "NONE" || clean.contains("neural_passthrough") {
            return "🧠 世界模型神經直通"
        }
        let lower = clean.lowercased()
        if lower.contains("corridor_sf_drive") || lower.contains("opt_a_drive_pass") { return "🛣️ 三合一走廊巡航" }
        if lower.contains("steal_getaway") { return "🚗 點火後穩定起步" }
        if lower.contains("ego_stuck_rev") { return "⏪ 受阻倒車脫困" }
        if lower.contains("side_keepout") { return "🚧 側向防擦撞修正" }
        if lower.contains("pullout_creep") { return "🚗 起步緩行切出" }
        if lower.contains("ood_caution") { return "⚠️ 陌生場景降速" }
        if lower.contains("k3_engine_off") || lower.contains("hotwire") || lower.contains("mash_circle") { return "🔑 K3 接線點火" }
        if lower.contains("lockpick_hold_peak") { return "🎯 R環紅點鎖定推桿" }
        if lower.contains("lockpick_wait_ring") || lower.contains("lockpick") { return "🔓 掃描 R環開鎖" }
        if lower.contains("switch_seat") { return "💺 副駕換回駕駛座" }
        if lower.contains("set_paynspray_waypoint_wait") { return "🗺️ 地圖動畫穩定等待" }
        if lower.contains("set_paynspray_waypoint") || lower.contains("menu_atlas") { return "🗺️ 噴漆店選單導航" }
        if lower.contains("sell_menu") { return "💰 噴漆店賣車確認" }
        if lower.contains("hold_tri") || lower.contains("door_prompt") { return "🚗 長按△開門上車" }
        if lower.contains("break_window") || lower.contains("mash_square") { return "⬜ 連按□破窗/互動" }
        if lower.contains("wake_cam") { return "🎥 喚醒視角掃描" }
        if lower.contains("lock_dock_at_door") { return "🚪 已精準停靠車門" }
        if lower.contains("lock_sidestep") { return "🚧 步行繞開障礙柱" }
        if lower.contains("lock_approach_flank") { return "🎯 PD視覺伺服貼近車門" }
        if lower.contains("lock_acquire_target") { return "🔍 走廊掃視鎖定目標車" }
        if lower.contains("sysid_pack") { return "🧪 V4.0 SysID 物理激發採集" }
        if lower.contains("scan_for_car") || lower.contains("approach") || lower.contains("target") { return "🎯 步行鎖車接近" }
        return "🧩 " + clean.replacingOccurrences(of: "pos:", with: "")
    }

    private static func roadBiasZh(_ rcx: Double, hasRoad: Bool) -> String {
        guard hasRoad else { return "無明顯道路語意" }
        if abs(rcx) <= 0.08 {
            return String(format: "路心居中 (%+.2f)", rcx)
        } else if rcx > 0 {
            return String(format: "路心%@(%.2f)", rcx > 0.24 ? "偏右 " : "微右 +", rcx)
                .replacingOccurrences(of: "+-", with: "-")
        } else {
            return String(format: "路心%@(%+.2f)", rcx < -0.24 ? "偏左 " : "微左 ", rcx)
        }
    }

    private static func signedPct(_ v: Double) -> String {
        String(format: "%+.0f%%", max(-1.0, min(1.0, v)) * 100.0)
    }

    static func causalExplanation(
        out: V3PipelineOutput,
        minimalFSMStatus: [String: Any],
        isAIRunning: Bool,
        isHumanTakeover: Bool,
        finalLX: Double,
        finalLY: Double,
        finalRX: Double,
        finalRY: Double,
        finalR2: Double,
        finalL2: Double,
        activeKeys: Set<String>
    ) -> V3CausalMeaningSnapshot {
        let s1 = out.s1
        let fsmActive = (minimalFSMStatus["active"] as? Bool) ?? false
        let emergStop = (minimalFSMStatus["emergencyStop"] as? Bool) ?? false
        let stopReason = ((minimalFSMStatus["stopReason"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let lastTag = ((minimalFSMStatus["lastTag"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let entrySkill = ((minimalFSMStatus["entrySkill"] as? String) ?? "main_loop")
        let stack = (minimalFSMStatus["activeCallStack"] as? [String]) ?? []
        let leafSkill = stack.last ?? (fsmActive ? entrySkill : "")
        let guardFlags = (minimalFSMStatus["guardFlags"] as? [String: Any]) ?? [:]
        let maskedInputs = (guardFlags["lastMaskedInputs"] as? [String]) ?? []
        let k6Stage = (guardFlags["actionMaskStage"] as? String) ?? ""
        let k6BlockedCount = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedCount"])
        let k3NeedsHotwire = (guardFlags["k3NeedsHotwire"] as? Bool) ?? false

        let cvMatch = cvMatchSnapshot(from: minimalFSMStatus)
        let gpsSync = gpsAndMinimapSyncInfo(s1: s1)
        let speedInfo = calibratedSpeedInfo(
            s1State: s1.state,
            motionEma: s1.motionEma,
            egoSpeed: out.s0.egoSpeed,
            flowMagMean: out.s0.flowMagMean,
            finalR2: finalR2,
            finalL2: finalL2
        )

        let centerDepth: Double = s1.corridorDepth9.count == 9
            ? s1.corridorDepth9[4]
            : s1.depthClearanceCenter
        let centerClrPct = Int((max(0.0, min(1.0, centerDepth)) * 100.0).rounded())
        let roadDesc = roadBiasZh(s1.roadCenterX, hasRoad: s1.hasRoad)

        let k6MaskSuffix: String = {
            if !maskedInputs.isEmpty {
                return "（🛡️ K6 已攔截雜訊鍵: \(maskedInputs.joined(separator: ", "))）"
            }
            return ""
        }()

        let pressedSymbols = activeKeys
            .filter { $0 != "r2" && $0 != "l2" }
            .sorted()
            .map { V3FSMGraphCatalog.shortInputSymbol($0) }
        let pressedButtonsText = pressedSymbols.isEmpty ? "" : pressedSymbols.joined(separator: "+")

        let stackChainZh: String = {
            let chain = stack.isEmpty ? (entrySkill.isEmpty ? "main_loop" : entrySkill) : stack.joined(separator: " ➔ ")
            let tagMeaning = friendlyTagZh(lastTag)
            let k6Note = (!k6Stage.isEmpty && k6Stage != "none")
                ? " · 🛡️ K6[\(k6Stage)] 累計攔截 \(k6BlockedCount)"
                : ""
            return "呼叫鏈: \(chain) · 狀態: \(tagMeaning)\(k6Note)"
        }()

        // 1. Emergency Stop
        if emergStop {
            let rsnZh: String = {
                if stopReason.contains("K2") { return "K2 連續 30s 零有效位移" }
                if stopReason.contains("K4") { return "K4 水域卡死滿 30s" }
                if stopReason.contains("K5") { return "K5 單一狀態停留逾 30s" }
                return stopReason.isEmpty ? "安全守衛觸發" : stopReason
            }()
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🛑 護欄急停",
                headlineZh: "🛑 Slot 1 安全護欄強制急停（\(rsnZh)）→ 已切斷全部搖桿與油門輸出",
                sublineZh: stackChainZh,
                accentColor: .red
            )
        }

        // 2. Human Takeover
        if isHumanTakeover {
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🎮 手把接管",
                headlineZh: "🎮 P0 實體手把接管中：玩家手動操控最高優先 → AI 暫停輸出（\(s1.state.displayNameZh) · \(speedInfo.shortBadgeZh)）",
                sublineZh: "前方淨空 \(centerClrPct)% · \(gpsSync.gpsBadgeZh) · 小地圖同步: \(gpsSync.syncPillZh)",
                accentColor: .orange
            )
        }

        // 3. Standby
        if !isAIRunning && !fsmActive {
            let gpsNote = gpsSync.hasAnyGps ? "\(gpsSync.gpsBadgeZh) (\(gpsSync.syncPillZh))" : "尚未設定 GPS 路線"
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "⚪ 待命觀測",
                headlineZh: "⚪ AI 待命中：目前辨識為「\(s1.state.displayNameZh)」· \(speedInfo.shortBadgeZh) · 前方淨空 \(centerClrPct)% · \(gpsNote)",
                sublineZh: "點擊「▶ 啟動 AI」將由 \(entrySkill.isEmpty ? "main_loop" : entrySkill) 自動接手任務閉迴路",
                accentColor: .cyan
            )
        }

        let lowerTag = lastTag.lowercased()
        let lowerLeaf = leafSkill.lowercased()

        // 4. QTE Lockpick / K3 Hotwire / Switch Seat / Mash Square / Door Triangle
        if lowerLeaf.contains("lockpick") || lowerTag.contains("lockpick") || s1.qte == .lockpickHotwire {
            let scoreStr = cvMatch.hasProbe ? String(format: "score=%.2f", cvMatch.score) : String(format: "信心 %.0f%%", s1.qteConfidence * 100)
            let actDesc = (abs(finalRX) > 0.05 || abs(finalRY) > 0.05)
                ? String(format: "右搖桿推向甜蜜點 (RX=%+.2f, RY=%+.2f)", finalRX, finalRY)
                : "等待圓環紅點浮現並鎖定峰值"
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🔑 點火/開鎖 QTE",
                headlineZh: "🔑 車內點火 QTE：掃描 (R) 圓環紅區甜蜜點 (\(scoreStr)) → \(actDesc)\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .yellow
            )
        }

        if k3NeedsHotwire || lowerLeaf.contains("hotwire") || lowerTag.contains("hotwire") || lowerTag.contains("k3_engine_off") || k6Stage == "qte_mash_circle" {
            let btnTxt = pressedButtonsText.isEmpty ? "○ 連按 + R 搖桿脈衝" : "按鍵 \(pressedButtonsText)"
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🔑 K3 接線點火",
                headlineZh: "🔑 K3 未點火救援：偵測車內踩油門仍零速（引擎未發動）→ 執行 \(btnTxt) 接線發動引擎\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .orange
            )
        }

        if lowerLeaf.contains("switch_seat") || lowerTag.contains("switch_seat") || k6Stage == "switch_seat" {
            let matchTxt = cvMatch.hasProbe ? " (視覺匹配 \(Int((cvMatch.score * 100).rounded()))%)" : ""
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "💺 副駕換座",
                headlineZh: "💺 副駕自動換座：偵測右下角「換座位 ▷」提示\(matchTxt) → 點按 ▶ 方向鍵切回駕駛座\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .mint
            )
        }

        if lowerLeaf.contains("mash_square") || lowerTag.contains("break_window") || lowerTag.contains("mash_square") || k6Stage == "qte_mash_square" {
            let matchTxt = cvMatch.hasProbe ? " (score=\(Int((cvMatch.score * 100).rounded()))%)" : ""
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "⬜ 破窗/連按 QTE",
                headlineZh: "⬜ 方塊互動 QTE：視覺偵測 □ 提示\(matchTxt) → 連按 □ 破窗/解鎖進入車內\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .pink
            )
        }

        if lowerTag.contains("hold_tri") || lowerTag.contains("door_prompt") || k6Stage == "door_prompt_triangle" || s1.qte == .doorPrompt {
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🚗 車門上車",
                headlineZh: "🚗 車門互動上車：已貼近車門觸發 △ 提示 → 長按 △ 開門入座（鎖定視角防亂轉）\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .mint
            )
        }

        // 5. Closed-Loop Map Waypoint & Menu Visual Navigation
        if lowerLeaf.contains("paynspray") || lowerLeaf.contains("menu") || lowerTag.contains("paynspray") || lowerTag.contains("sell_menu") || k6Stage == "map_waypoint" || k6Stage == "sell_car_menu" || s1.state == .map || s1.state == .menu {
            let isSell = lowerLeaf.contains("sell_car") || lowerTag.contains("sell_menu") || k6Stage == "sell_car_menu"
            let matchNote = cvMatch.hasProbe
                ? "視覺匹配 \(Int((cvMatch.score * 100).rounded()))%"
                : (s1.state == .map ? "全螢幕地圖已開啟" : "選單畫面辨識中")
            let actionNote: String = {
                if !pressedButtonsText.isEmpty {
                    return isSell
                        ? "送出「\(pressedButtonsText)」確認噴漆店賣車交易"
                        : "點按「\(pressedButtonsText)」選取「🚗 載具 → 給點顏色噴漆店」"
                }
                if lowerTag.contains("wait") {
                    return "等待 0.65s 選單游標穩定後執行下一步點選"
                }
                return isSell ? "自動導覽噴漆店賣車選單" : "自動標記最近「給點顏色噴漆店」導航點"
            }()
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: isSell ? "💰 噴漆店賣車" : "🗺️ 閉迴路地圖導航",
                headlineZh: "\(isSell ? "💰 噴漆店賣車選單" : "🗺️ 閉迴路地圖導航")：\(matchNote) → \(actionNote)\(k6MaskSuffix)",
                sublineZh: stackChainZh,
                accentColor: .cyan
            )
        }

        // 6. On-Foot Target Lock & Approach
        let extVeh: V3DetBox? = {
            if let nv = s1.nearestVehicle, !nv.isEgo { return nv }
            return s1.detections.first(where: { !$0.isEgo && $0.classIndex == 0 })
        }()
        if s1.state == .onFoot || lowerLeaf.contains("steal_car") || lowerLeaf.contains("approach") || k6Stage == "on_foot" {
            if let veh = extVeh {
                let areaPct = max(1, Int((veh.w * veh.h * 100.0).rounded()))
                let aimDir = veh.cx < 0.44 ? "微向左修正對準車門" : (veh.cx > 0.56 ? "微向右修正對準車門" : "正對目標車門直線接近")
                return V3CausalMeaningSnapshot(
                    categoryBadgeZh: "🎯 步行鎖車",
                    headlineZh: String(
                        format: "🎯 步行鎖車接近：偵測前方車輛 (cx=%.2f, 佔比 %d%%) → %@ (LX=%@, LY=%@)%@",
                        veh.cx, areaPct, aimDir, signedPct(finalLX), signedPct(finalLY), k6MaskSuffix
                    ),
                    sublineZh: stackChainZh,
                    accentColor: .yellow
                )
            } else if s1.lowerCenterVehFrac >= 0.08 || s1.vehFrac >= 0.08 {
                let vfPct = Int((max(s1.lowerCenterVehFrac, s1.vehFrac) * 100.0).rounded())
                return V3CausalMeaningSnapshot(
                    categoryBadgeZh: "🎯 貼近車身",
                    headlineZh: "🎯 步行貼近車體：近距車身語意佔比 \(vfPct)%（前方淨空 \(centerClrPct)%）→ 沿車側尋找 △ 車門提示\(k6MaskSuffix)",
                    sublineZh: stackChainZh,
                    accentColor: .yellow
                )
            } else {
                return V3CausalMeaningSnapshot(
                    categoryBadgeZh: "🚶 步行尋車",
                    headlineZh: "🚶 步行尋車掃描：前方淨空 \(centerClrPct)% × \(roadDesc) → 推進並平滑掃視周邊可駕駛車輛 (LX=\(signedPct(finalLX)), LY=\(signedPct(finalLY)))\(k6MaskSuffix)",
                    sublineZh: stackChainZh,
                    accentColor: .cyan
                )
            }
        }

        // 7. 3-in-1 Corridor Driving (Default In-Vehicle / opt_a_toggle_shield)
        let gpsFactorZh: String = {
            if gpsSync.hasMinimapRoute && gpsSync.isCyanWaypoint {
                return String(format: "青線導航 (%+.2f)", gpsSync.navSteer)
            } else if gpsSync.hasMinimapRoute {
                return String(format: "紫線導航 (%+.2f)", gpsSync.navSteer)
            } else if gpsSync.hasAnyGps {
                return String(format: "導航啟用 (%+.2f)", gpsSync.navSteer)
            }
            return "沿道路自由巡航"
        }()

        if out.safetyBrakeActive || lowerTag.contains("stuck_rev") || (finalL2 > 0.25 && finalR2 < 0.08) {
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🚨 防撞/倒車脫困",
                headlineZh: String(
                    format: "🚨 走廊防撞脫困：前方淨空 %d%% × 風險 %.0f%% → 煞車/倒車 L2=%.0f%%、反打方向盤 LX=%@%@",
                    centerClrPct, out.s0.riskProbCal * 100.0, finalL2 * 100.0, signedPct(finalLX), k6MaskSuffix
                ),
                sublineZh: "\(stackChainZh) · 小地圖同步: \(gpsSync.syncPillZh)",
                accentColor: .red
            )
        }

        if lowerTag.contains("steal_getaway") {
            return V3CausalMeaningSnapshot(
                categoryBadgeZh: "🚗 點火起步",
                headlineZh: String(
                    format: "🚗 點火起步過渡：維持 2.5s 鏡頭回正穩定直行 (前方淨空 %d%%) → 方向盤 LX=%@、油門 R2=%.0f%%%@",
                    centerClrPct, signedPct(finalLX), finalR2 * 100.0, k6MaskSuffix
                ),
                sublineZh: stackChainZh,
                accentColor: .mint
            )
        }

        return V3CausalMeaningSnapshot(
            categoryBadgeZh: "🚗 三合一走廊巡航",
            headlineZh: String(
                format: "🚗 三合一走廊巡航：前方淨空 %d%% × %@ × %@ → 方向盤 LX=%@、油門 R2=%.0f%%%@",
                centerClrPct, roadDesc, gpsFactorZh, signedPct(finalLX), finalR2 * 100.0, k6MaskSuffix
            ),
            sublineZh: "\(stackChainZh) · 小地圖↔3D: \(gpsSync.syncPillZh)",
            accentColor: .mint
        )
    }
}

// MARK: - 0A. 「🧠 AI 決策因果白話解讀（Why This Action Now?）」Banner

struct V3AICausalDecisionBanner: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool

    var body: some View {
        let fsm = model.minimalFSM.statusDictionary()
        let useAI = out.valid && !isHumanTakeover
        let finalLX = useAI ? Double(out.lx) / 32767.0 : model.leftStickX
        let finalLY = useAI ? Double(out.ly) / 32767.0 : model.leftStickY
        let finalRX = useAI ? Double(out.rx) / 32767.0 : model.rightStickX
        let finalRY = useAI ? Double(out.ry) / 32767.0 : model.rightStickY
        let finalR2 = max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
        let finalL2 = max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
        let mergedKeys: Set<String> = {
            var ks = model.activeKeys
            if useAI { ks.formUnion(out.activeKeys) }
            return ks
        }()

        let meaning = V3MeaningInterpreter.causalExplanation(
            out: out,
            minimalFSMStatus: fsm,
            isAIRunning: model.isAIRunning,
            isHumanTakeover: isHumanTakeover,
            finalLX: finalLX,
            finalLY: finalLY,
            finalRX: finalRX,
            finalRY: finalRY,
            finalR2: finalR2,
            finalL2: finalL2,
            activeKeys: mergedKeys
        )

        let liveHFSM: V3HFSMState? = (model.isAIRunning || (fsm["active"] as? Bool) == true)
            ? (out.hfsm ?? model.minimalFSM.latestHFSM ?? V3HFSMState.parse(from: fsm["hfsm"]))
            : nil

        V3SyncedCard(accent: meaning.accentColor) {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text("🧠 AI 決策因果白話解讀 (Why This Action Now?)")
                        .font(.system(size: 10.8, weight: .bold))
                        .foregroundColor(meaning.accentColor)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    if let liveHFSM {
                        let hCol: Color = liveHFSM.isInterrupt ? .red : .cyan
                        Text(liveHFSM.isInterrupt ? "⚡ \(liveHFSM.displayBadgeText)" : liveHFSM.displayBadgeText)
                            .font(.system(size: 8.6, weight: .black, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(hCol.opacity(liveHFSM.isInterrupt ? 0.34 : 0.22))
                            .foregroundColor(.white)
                            .clipShape(Capsule())
                            .lineLimit(1)
                    }
                    Text(meaning.categoryBadgeZh)
                        .font(.system(size: 8.8, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(meaning.accentColor.opacity(0.22))
                        .foregroundColor(.white)
                        .clipShape(Capsule())
                        .lineLimit(1)
                }

                Text(meaning.headlineZh)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(.white.opacity(0.96))
                    .fixedSize(horizontal: false, vertical: true)
                    .lineLimit(3)

                Text(meaning.sublineZh)
                    .font(.system(size: 8.8, weight: .medium, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
        }
    }
}

// MARK: - 0B. 「🎮 PS5 沙盒操控租約佇列（Live Agent Lease Board）」Widget

private struct V3PS5LeaseStateFileSnapshot {
    struct Holder {
        let agent: String
        let purposeZh: String
        let remainingSec: Double
        let ttlSec: Double
        let isExpired: Bool
    }

    struct Waiter: Identifiable {
        var id: String { agent }
        let agent: String
        let purposeZh: String
        let waitingSec: Double
    }

    let filePresent: Bool
    let holder: Holder?
    let bootGuardHolderHint: String?
    let queue: [Waiter]
    let utilizationPct: Double
    let totalSessions: Int
    let lastCompletedSummary: String

    static let empty = V3PS5LeaseStateFileSnapshot(
        filePresent: false,
        holder: nil,
        bootGuardHolderHint: nil,
        queue: [],
        utilizationPct: 0.0,
        totalSessions: 0,
        lastCompletedSummary: ""
    )

    static func agentRoleZh(_ agent: String, rawPurpose: String) -> String {
        let lower = agent.lowercased()
        let rolePrefix: String = {
            if lower.contains("menu-atlas") { return "選單圖鑑擷取" }
            if lower.contains("target-approach") { return "步行鎖車接近" }
            if lower.contains("minimap-sync") { return "小地圖↔3D同步校準" }
            if lower.contains("sysid-pack") { return "V4.0自動SysID數據採集" }
            if lower.contains("live-sf-pilot") { return "60FPS實機任務試跑" }
            if lower.contains("sf-optimizer") { return "SF狀態機熱更新" }
            if lower.contains("verifier") { return "終端驗收稽核" }
            return ""
        }()
        let trimmed = rawPurpose.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return rolePrefix.isEmpty ? "PS5 沙盒實機任務" : rolePrefix
        }
        if !rolePrefix.isEmpty && !trimmed.contains(rolePrefix) {
            let shortRaw = trimmed.count > 34 ? String(trimmed.prefix(34)) + "…" : trimmed
            return "\(rolePrefix) (\(shortRaw))"
        }
        return trimmed.count > 44 ? String(trimmed.prefix(44)) + "…" : trimmed
    }

    private static func parseEpoch(_ anyVal: Any?) -> Double? {
        if let d = anyVal as? Double, d.isFinite { return d }
        if let n = anyVal as? NSNumber { return n.doubleValue }
        if let i = anyVal as? Int { return Double(i) }
        if let s = anyVal as? String, !s.isEmpty {
            if let num = Double(s) { return num }
            let isoFrac = ISO8601DateFormatter()
            isoFrac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            if let dt = isoFrac.date(from: s) { return dt.timeIntervalSince1970 }
            let isoPlain = ISO8601DateFormatter()
            if let dt = isoPlain.date(from: s) { return dt.timeIntervalSince1970 }
        }
        return nil
    }

    static func load(projectDir: String, nowEpoch: Double = Date().timeIntervalSince1970) -> V3PS5LeaseStateFileSnapshot {
        let leaseURL = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("world_model/v3_live_audit/ps5_sandbox_lease.json")
        guard FileManager.default.fileExists(atPath: leaseURL.path),
              let data = try? Data(contentsOf: leaseURL),
              !data.isEmpty,
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return .empty
        }

        var parsedHolder: Holder? = nil
        var activeElapsedForUtil: Double = 0.0
        if let active = (root["activeLease"] as? [String: Any]) ?? (root["active_lease"] as? [String: Any]) {
            let agent = ((active["agent"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if !agent.isEmpty {
                let rawPurpose = (active["purpose"] as? String) ?? ""
                let ttl = max(1.0, V3FSMGraphCatalog.extractDouble(active["ttlSec"] ?? active["ttl"], fallback: 120.0))
                let acqEpoch = parseEpoch(active["acquiredAtEpoch"] ?? active["acquiredAt"])
                let expEpoch = parseEpoch(active["expiresAtEpoch"] ?? active["expiresAt"])
                let rem: Double = {
                    if let exp = expEpoch {
                        return max(0.0, exp - nowEpoch)
                    }
                    return max(0.0, V3FSMGraphCatalog.extractDouble(active["remainingSec"], fallback: ttl))
                }()
                let expired = (expEpoch != nil) && (nowEpoch > (expEpoch! + 1.5))
                if let acq = acqEpoch {
                    let effEnd = expEpoch.map { min(nowEpoch, $0) } ?? nowEpoch
                    activeElapsedForUtil = max(0.0, effEnd - acq)
                }
                parsedHolder = Holder(
                    agent: agent,
                    purposeZh: agentRoleZh(agent, rawPurpose: rawPurpose),
                    remainingSec: rem,
                    ttlSec: ttl,
                    isExpired: expired
                )
            }
        }

        var waiters: [Waiter] = []
        if let rawQueue = root["queue"] as? [Any] {
            for item in rawQueue {
                if let dict = item as? [String: Any] {
                    let ag = ((dict["agent"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !ag.isEmpty else { continue }
                    let purp = (dict["purpose"] as? String) ?? ""
                    let enq = parseEpoch(dict["enqueuedAtEpoch"] ?? dict["enqueuedAt"])
                    let waitSec = enq.map { max(0.0, nowEpoch - $0) }
                        ?? V3FSMGraphCatalog.extractDouble(dict["waitingSec"], fallback: 0.0)
                    waiters.append(Waiter(
                        agent: ag,
                        purposeZh: agentRoleZh(ag, rawPurpose: purp),
                        waitingSec: waitSec
                    ))
                } else if let str = item as? String, !str.isEmpty {
                    waiters.append(Waiter(agent: str, purposeZh: agentRoleZh(str, rawPurpose: ""), waitingSec: 0))
                }
            }
        }

        let bootGuard = (root["bootGuard"] as? [String: Any]) ?? [:]
        let bootHint: String? = ((bootGuard["active"] as? Bool) == true)
            ? ((bootGuard["holderHint"] as? String) ?? "live-sf-pilot (執行中)")
            : nil

        let stats = (root["stats"] as? [String: Any]) ?? [:]
        let history = (root["history"] as? [[String: Any]]) ?? []
        let totalSessions = max(history.count, V3FSMGraphCatalog.extractInt(stats["totalSessions"], fallback: history.count))

        let utilPct: Double = {
            if let started = parseEpoch(root["brokerStartedAtEpoch"] ?? root["brokerStartedAt"]) {
                let uptime = max(0.0, nowEpoch - started)
                let completedSec = V3FSMGraphCatalog.extractDouble(stats["completedActiveSec"], fallback: -1.0)
                if uptime > 0.5 && completedSec >= 0.0 {
                    return min(100.0, max(0.0, ((completedSec + activeElapsedForUtil) / uptime) * 100.0))
                }
            }
            return min(100.0, max(0.0, V3FSMGraphCatalog.extractDouble(
                stats["sandboxUtilizationPct"] ?? root["sandboxUtilizationPct"],
                fallback: 0.0
            )))
        }()

        let lastSummary: String = {
            guard let last = history.last else { return "" }
            let ag = (last["agent"] as? String) ?? ""
            let dur = V3FSMGraphCatalog.extractDouble(last["durationSec"], fallback: 0.0)
            guard !ag.isEmpty else { return "" }
            return String(format: "上一棒: %@ (%.0fs)", ag, dur)
        }()

        return V3PS5LeaseStateFileSnapshot(
            filePresent: true,
            holder: (parsedHolder?.isExpired == true) ? nil : parsedHolder,
            bootGuardHolderHint: bootHint,
            queue: waiters,
            utilizationPct: utilPct,
            totalSessions: totalSessions,
            lastCompletedSummary: lastSummary
        )
    }
}

struct V3PS5SandboxLeaseBoardCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let isHumanTakeover: Bool
    var compact: Bool = false

    @State private var leaseSnap: V3PS5LeaseStateFileSnapshot = .empty

    private let pollTimer = Timer.publish(every: 1.0, on: .main, in: .common).autoconnect()

    var body: some View {
        let holder = leaseSnap.holder
        let hasActiveLease = (holder != nil)
        let utilPct = leaseSnap.utilizationPct
        let utilColor: Color = utilPct >= 65 ? .green : (utilPct >= 25 ? .cyan : .secondary)
        let cardAccent: Color = hasActiveLease ? .green : (leaseSnap.bootGuardHolderHint != nil || model.isAIRunning ? .cyan : .gray)

        V3SyncedCard(accent: cardAccent) {
            VStack(alignment: .leading, spacing: compact ? 4.5 : 6) {
                HStack(spacing: 6) {
                    Text("🎮 PS5 沙盒操控租約佇列 (Live Agent Lease)")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundColor(.cyan)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    Text(String(format: "沙盒利用率 %.0f%%", utilPct))
                        .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(utilColor.opacity(0.18))
                        .foregroundColor(utilColor == .secondary ? .white.opacity(0.8) : utilColor)
                        .cornerRadius(4)

                    if leaseSnap.totalSessions > 0 {
                        Text("已交棒 \(leaseSnap.totalSessions) 輪")
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }

                // Current Holder Row
                if let h = holder {
                    VStack(alignment: .leading, spacing: 3.5) {
                        HStack(spacing: 5) {
                            Text("🟢 操控中: \(h.agent)")
                                .font(.system(size: 10.2, weight: .bold, design: .monospaced))
                                .foregroundColor(.green)
                            Text("— \(h.purposeZh)")
                                .font(.system(size: 9.8, weight: .semibold))
                                .foregroundColor(.white.opacity(0.92))
                                .lineLimit(1)
                            Spacer(minLength: 4)
                            Text(String(format: "剩餘 %.0fs", h.remainingSec))
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(h.remainingSec < 20 ? .orange : .mint)
                        }
                        if !compact {
                            GeometryReader { geo in
                                let frac = max(0.02, min(1.0, h.remainingSec / max(1.0, h.ttlSec)))
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 2.5).fill(Color.white.opacity(0.08))
                                    RoundedRectangle(cornerRadius: 2.5)
                                        .fill(h.remainingSec < 20 ? Color.orange : Color.green)
                                        .frame(width: geo.size.width * CGFloat(frac))
                                }
                            }
                            .frame(height: 4.5)
                        }
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 5)
                    .background(Color.green.opacity(0.12))
                    .cornerRadius(6)
                } else if let bootHolder = leaseSnap.bootGuardHolderHint {
                    HStack(spacing: 5) {
                        Text("🟢 操控中: \(bootHolder)")
                            .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                            .foregroundColor(.mint)
                            .lineLimit(1)
                        Spacer(minLength: 2)
                        Text("保護執行中")
                            .font(.system(size: 8.8, weight: .bold))
                            .foregroundColor(.cyan)
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4.5)
                    .background(Color.cyan.opacity(0.12))
                    .cornerRadius(6)
                } else if isHumanTakeover {
                    HStack(spacing: 5) {
                        Text("🎮 實體手把接管中 — 無外部 Swarm Agent 鎖定租約")
                            .font(.system(size: 9.6, weight: .semibold))
                            .foregroundColor(.orange)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4.5)
                    .background(Color.orange.opacity(0.12))
                    .cornerRadius(6)
                } else if model.isAIRunning {
                    HStack(spacing: 5) {
                        Text("⚡ 本地 AI 執行中（無外部租約鎖定 · FIFO 佇列隨時可接棒）")
                            .font(.system(size: 9.6, weight: .semibold))
                            .foregroundColor(.cyan)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4.5)
                    .background(Color.cyan.opacity(0.10))
                    .cornerRadius(6)
                } else {
                    HStack(spacing: 5) {
                        Text("⚪ 沙盒空閒可立即申請（目前無 Agent 佔用 PS5 控制權）")
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                        if !leaseSnap.lastCompletedSummary.isEmpty {
                            Text(leaseSnap.lastCompletedSummary)
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundColor(.secondary)
                                .lineLimit(1)
                        }
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4.5)
                    .background(V3SyncedPalette.well)
                    .cornerRadius(6)
                }

                // FIFO Waiting Queue Row
                HStack(spacing: 5) {
                    if leaseSnap.queue.isEmpty {
                        Text("⏳ 排隊中: 無等待佇列 (0)")
                            .font(.system(size: 9.0, weight: .medium, design: .monospaced))
                            .foregroundColor(.secondary)
                    } else {
                        let chainStr = leaseSnap.queue.map(\.agent).joined(separator: " → ")
                        Text("⏳ 排隊中 (\(leaseSnap.queue.count)): \(chainStr)")
                            .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                            .foregroundColor(.yellow)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }
            }
        }
        .onAppear {
            reloadLeaseSnapshot()
        }
        .onReceive(pollTimer) { _ in
            reloadLeaseSnapshot()
        }
    }

    private func reloadLeaseSnapshot() {
        leaseSnap = V3PS5LeaseStateFileSnapshot.load(projectDir: model.resolvedProjectDir())
    }
}

// MARK: - 0C. Live `cv.match` 視覺特徵命中卡

struct V3LiveCVMatchHitCard: View {
    let minimalFSMStatus: [String: Any]
    var lastTag: String = ""

    var body: some View {
        let cm = V3MeaningInterpreter.cvMatchSnapshot(from: minimalFSMStatus)
        let scorePct = Int((cm.score * 100.0).rounded())
        let badgeColor: Color = !cm.hasProbe ? .gray : (cm.matched ? .green : (cm.score >= 0.45 ? .yellow : .gray))
        let badgeText: String = !cm.hasProbe ? "⚪ 待命" : (cm.matched ? "🟢 命中 HIT" : "⚪ 未達門檻")

        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 5) {
                Text(
                    cm.hasProbe
                        ? String(
                            format: "👁️ 視覺特徵匹配: score %d%% (NCC %.2f, 耗時 %.2fms)",
                            scorePct, cm.patchNCC, cm.computeMs
                        )
                        : "👁️ 視覺特徵匹配 (cv.match): 待命（0% OCR 純 CPU 特徵比對就緒）"
                )
                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(cm.hasProbe ? (cm.matched ? .mint : .white.opacity(0.88)) : .secondary)
                .lineLimit(1)

                Spacer(minLength: 4)

                Text(badgeText)
                    .font(.system(size: 8.2, weight: .heavy, design: .monospaced))
                    .padding(.horizontal, 5.5)
                    .padding(.vertical, 1.5)
                    .background(badgeColor.opacity(cm.matched ? 0.28 : 0.16))
                    .foregroundColor(cm.matched ? .green : (cm.hasProbe && cm.score >= 0.45 ? .yellow : .secondary))
                    .overlay(
                        RoundedRectangle(cornerRadius: 4)
                            .stroke(badgeColor.opacity(cm.matched ? 0.80 : 0.30), lineWidth: 0.8)
                    )
                    .cornerRadius(4)
            }

            if cm.hasProbe {
                HStack(spacing: 6) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 2.5)
                                .fill(Color.white.opacity(0.08))
                            RoundedRectangle(cornerRadius: 2.5)
                                .fill(cm.matched ? Color.green : (cm.score >= 0.45 ? Color.yellow : Color.gray))
                                .frame(width: max(3, geo.size.width * CGFloat(cm.score)))
                        }
                    }
                    .frame(height: 5)

                    Text(String(format: "峰值(%.2f, %.2f) · 亮芯 %.0f%%", cm.peakX, cm.peakY, cm.brightCoreRatio * 100.0))
                        .font(.system(size: 8.0, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .background(cm.matched ? Color.green.opacity(0.10) : V3SyncedPalette.well)
        .cornerRadius(6)
        .overlay(
            RoundedRectangle(cornerRadius: 6)
                .stroke(cm.matched ? Color.green.opacity(0.45) : Color.white.opacity(0.06), lineWidth: 0.8)
        )
    }
}

// MARK: - 1. Vertical Top-3 S1 Game States Card (Synced with Web Tab 1 Left Column)

struct V3Top3VerticalS1Card: View {
    let s1: V3S1Perception
    let needsVLMMenuAssist: Bool

    private static let stateLabelsZh: [String] = [
        "📋 選單", "🗺️ 地圖", "⏳ 載入", "🚗 載具內", "🚶 步行",
        "🌊 水中", "⭐ 通緝", "❤️ 低血量", "🚨 被捕",
        "🎬 過場", "🔫 戰鬥", "🏠 室內", "❓ 未知"
    ]

    var body: some View {
        let top3 = s1.stateProbs13.enumerated()
            .map { (idx, p) -> (idx: Int, label: String, prob: Double) in
                let lbl = idx < Self.stateLabelsZh.count ? Self.stateLabelsZh[idx] : "#\(idx)"
                return (idx, lbl, max(0.0, min(1.0, p)))
            }
            .sorted { $0.prob > $1.prob }
            .prefix(3)

        V3SyncedCard(accent: .cyan) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 4) {
                    Text("🎯 遊戲狀態 Top-3")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer(minLength: 2)
                    Text(String(format: "動 %.2f", s1.motionEma))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(s1.motionEma < 0.85 ? .orange : .mint)
                }

                // Active S1 State + QTE pill
                HStack(spacing: 5) {
                    Text(s1.state.displayNameZh)
                        .font(.system(size: 11, weight: .bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.cyan.opacity(0.22))
                        .foregroundColor(.white)
                        .clipShape(Capsule())
                        .lineLimit(1)

                    if s1.qte != .none {
                        Text("⚡ \(s1.qte.displayNameZh)")
                            .font(.system(size: 9.5, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(Color.yellow.opacity(0.24))
                            .foregroundColor(.yellow)
                            .clipShape(Capsule())
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }

                // Vertical Top-3 bars (exact Web Tab 1 vertical column layout)
                VStack(spacing: 6) {
                    ForEach(Array(top3.enumerated()), id: \.offset) { rank, item in
                        let isTop = (rank == 0)
                        let pct = Int((item.prob * 100.0).rounded())
                        let barCol: Color = isTop ? .cyan : (item.prob >= 0.40 ? .mint : .secondary)
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text("#\(rank + 1) \(item.label)")
                                    .font(.system(size: 10, weight: isTop ? .bold : .semibold))
                                    .foregroundColor(isTop ? .white : .white.opacity(0.82))
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                                Text("\(pct)%")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(barCol)
                            }
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 3)
                                        .fill(Color.white.opacity(0.08))
                                    RoundedRectangle(cornerRadius: 3)
                                        .fill(barCol)
                                        .frame(width: max(2, geo.size.width * CGFloat(item.prob)))
                                }
                            }
                            .frame(height: 6)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 4)
                        .background(isTop ? Color.cyan.opacity(0.12) : V3SyncedPalette.well)
                        .cornerRadius(6)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(isTop ? Color.cyan.opacity(0.55) : Color.white.opacity(0.06), lineWidth: 0.8)
                        )
                    }
                }

                if needsVLMMenuAssist {
                    Text("⚠️ 選單停留過久，可由 VLM 協助脫離")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.yellow)
                        .lineLimit(2)
                }
            }
        }
    }
}

// MARK: - 2. Compact S0 Decision Confidence & Safety Monitor (Synced with Web Tab 1 Right Column)

struct V3CompactS0SafetyCard: View {
    let out: V3PipelineOutput
    var minimalFSMStatus: [String: Any] = [:]
    let isHumanTakeover: Bool
    var finalR2: Double = 0.0
    var finalL2: Double = 0.0

    private var activeSourceBadge: (text: String, color: Color) {
        if isHumanTakeover {
            return ("🎮 手把接管", .orange)
        }
        let fsmActive = (minimalFSMStatus["active"] as? Bool) ?? false
        if fsmActive {
            let lastTag = ((minimalFSMStatus["lastTag"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !lastTag.isEmpty && !lastTag.contains("neural_passthrough") {
                return (V3MeaningInterpreter.friendlyTagZh(lastTag), .mint)
            }
            if let leaf = (minimalFSMStatus["activeCallStack"] as? [String])?.last, !leaf.isEmpty {
                return ("🧩 \(leaf)", .cyan)
            }
        }
        let ov = out.fsmOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        if !ov.isEmpty && ov != "NONE" {
            return (V3MeaningInterpreter.friendlyTagZh(ov), .mint)
        }
        let shortVer = out.modelVersion.contains("V4") ? "V4.0" : "V3.3"
        return ("🧠 \(shortVer) ML", out.modelVersion.contains("V4") ? .purple : .cyan)
    }

    private func gaugeRow(title: String, val01: Double, displayText: String, color: Color) -> some View {
        let clamped = max(0.0, min(1.0, val01))
        return VStack(alignment: .leading, spacing: 2.5) {
            HStack {
                Text(title)
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(displayText)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(color)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(color)
                        .frame(width: max(2, geo.size.width * CGFloat(clamped)))
                }
            }
            .frame(height: 5.5)
        }
    }

    var body: some View {
        let s0 = out.s0
        let riskCol: Color = s0.riskProbCal > 0.55 ? .red : (s0.riskProbCal > 0.30 ? .orange : .green)
        let confCol: Color = s0.actConf < 0.65 ? .orange : .mint
        let oodCol: Color = s0.oodConf < 0.55 ? .yellow : .cyan
        let stuckCol: Color = s0.stuckProb > 0.55 ? .red : .secondary
        let src = activeSourceBadge

        V3SyncedCard(accent: out.safetyBrakeActive ? .red : (isHumanTakeover ? .orange : .mint)) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 4) {
                    Text("⚡ 決策信心與安全")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.mint)
                    Spacer(minLength: 2)
                    Text(src.text)
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(src.color.opacity(0.18))
                        .foregroundColor(src.color)
                        .cornerRadius(4)
                        .lineLimit(1)
                }

                gaugeRow(
                    title: "動作信心 ActConf",
                    val01: s0.actConf,
                    displayText: "\(Int((s0.actConf * 100).rounded()))%",
                    color: confCol
                )
                gaugeRow(
                    title: "場景熟悉 OOD",
                    val01: s0.oodConf,
                    displayText: "\(Int((s0.oodConf * 100).rounded()))%",
                    color: oodCol
                )
                gaugeRow(
                    title: "碰撞風險 Risk",
                    val01: s0.riskProbCal,
                    displayText: "\(Int((s0.riskProbCal * 100).rounded()))%",
                    color: riskCol
                )
                gaugeRow(
                    title: "卡死機率 Stuck",
                    val01: s0.stuckProb,
                    displayText: "\(Int((s0.stuckProb * 100).rounded()))%",
                    color: stuckCol
                )
                let effR2 = max(finalR2, Double(out.r2) / 255.0)
                let effL2 = max(finalL2, Double(out.l2) / 255.0)
                let spdInfo = V3MeaningInterpreter.calibratedSpeedInfo(
                    s1State: out.s1.state,
                    motionEma: out.s1.motionEma,
                    egoSpeed: s0.egoSpeed,
                    flowMagMean: s0.flowMagMean,
                    finalR2: effR2,
                    finalL2: effL2
                )
                gaugeRow(
                    title: "🏎️ 校準動態速度",
                    val01: spdInfo.calibrated01,
                    displayText: spdInfo.gaugeTextZh,
                    color: spdInfo.color
                )

                Text(out.explanationZh.isEmpty ? "V3 世界模型 + Minimal SF 待命中" : out.explanationZh)
                    .font(.system(size: 8.8))
                    .foregroundColor(.secondary)
                    .lineLimit(2)
                    .padding(.top, 1)
            }
        }
    }
}

// MARK: - 3. Shared SF/GF Graph Metadata, Defensive Telemetry & Overrides Helper

struct V3FSMTransitionEvent: Identifiable {
    let id: String
    let type: String   // "call" | "return" | "loop"
    let from: String
    let to: String
    let reason: String
    let step: Int
}

struct V3K6StageMaskSpec {
    let stage: String
    let labelZh: String
    let allowAxes: [String]
    let allowButtons: [String]
}

struct V3GraphNodeSpec: Identifiable {
    enum Kind {
        case sf(tier: Int)
        case gf(ruleId: String)
    }

    let id: String
    let shortTitle: String
    let titleZh: String
    let subtitle: String
    let file: String
    let kind: Kind
    let isLooping: Bool
    let loopBadge: String?
    let stages: [String]
    let normX: CGFloat
    let normY: CGFloat
    let boxW: CGFloat
    let boxH: CGFloat
}

struct V3GraphCallReturnEdge: Identifiable {
    let id: String
    let caller: String
    let callee: String
    let callLabel: String
    let defaultReturnTag: String
    let isOptionalAtomicLink: Bool
}

enum V3FSMGraphCatalog {
    static let graphEditorURL = URL(string: "http://127.0.0.1:8766/api/v3/fsm/graph.html")!

    static let loopingSkills: Set<String> = [
        "main_loop",
        "steal_and_sell_car",
        "opt_a_toggle_shield",
        "opt_a_driving_shield"
    ]

    static let builtInStageMasks: [String: V3K6StageMaskSpec] = [
        "door_prompt_triangle": .init(
            stage: "door_prompt_triangle",
            labelZh: "車門互動提示",
            allowAxes: [],
            allowButtons: ["triangle"]
        ),
        "qte_lockpick": .init(
            stage: "qte_lockpick",
            labelZh: "R環開鎖/點火 QTE",
            allowAxes: ["rx", "ry"],
            allowButtons: []
        ),
        "qte_mash_circle": .init(
            stage: "qte_mash_circle",
            labelZh: "K3 圓圈點火連按",
            allowAxes: [],
            allowButtons: ["circle"]
        ),
        "qte_mash_square": .init(
            stage: "qte_mash_square",
            labelZh: "方塊破窗/連按 QTE",
            allowAxes: [],
            allowButtons: ["square"]
        ),
        "switch_seat": .init(
            stage: "switch_seat",
            labelZh: "副駕換座位 ▷",
            allowAxes: [],
            allowButtons: ["dpad_left", "dpad_right"]
        ),
        "driving": .init(
            stage: "driving",
            labelZh: "三合一走廊駕駛",
            allowAxes: ["lx", "r2", "l2"],
            allowButtons: []
        ),
        "map_waypoint": .init(
            stage: "map_waypoint",
            labelZh: "地圖設噴漆店導航",
            allowAxes: [],
            allowButtons: ["touchpad", "options", "dpad_down", "dpad_up", "dpad_left", "dpad_right", "cross", "circle"]
        ),
        "sell_car_menu": .init(
            stage: "sell_car_menu",
            labelZh: "噴漆店賣車選單",
            allowAxes: [],
            allowButtons: ["dpad_down", "dpad_up", "cross", "circle"]
        ),
        "on_foot": .init(
            stage: "on_foot",
            labelZh: "步行尋車移動",
            allowAxes: ["lx", "ly", "rx"],
            allowButtons: ["cross"]
        )
    ]

    /// 4-Tier SF Hierarchy (11 canonical visual SF boxes covering all 12 registered skills incl. standalone `opt_a_driving_shield`) + 5 Slot 1 GF Envelope nodes.
    /// Sized for a spacious `840 × 580pt` base debug grid (`11.5–13pt` titles, zero truncated skill names, scaling cleanly to `135%` & `170%`).
    static let nodes: [V3GraphNodeSpec] = [
        // Tier 0: Outer Loop
        .init(
            id: "main_loop",
            shortTitle: "main_loop",
            titleZh: "🔄 頂層任務大迴圈",
            subtitle: "Top-level while(true) 持續委派任務，永不掉回舊版硬編碼 S0",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 0),
            isLooping: true,
            loopBadge: "↺ LOOP while(true)",
            stages: ["on_foot", "driving", "sell_car_menu"],
            normX: 0.45, normY: 0.085, boxW: 214, boxH: 52
        ),
        // Tier 1: Mission Chain
        .init(
            id: "steal_and_sell_car",
            shortTitle: "steal_and_sell_car",
            titleZh: "🎯 偷車→導航→開車→賣車鏈",
            subtitle: "4 階段任務主鏈：已上車自動跳過尋車、已有紫線 GPS 自動免開地圖",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 1),
            isLooping: true,
            loopBadge: "↺ continuous",
            stages: ["on_foot", "driving", "map_waypoint", "sell_car_menu"],
            normX: 0.45, normY: 0.255, boxW: 234, boxH: 52
        ),
        // Tier 2: Domain SFs (4 spacious columns)
        .init(
            id: "steal_car",
            shortTitle: "steal_car",
            titleZh: "🚗 偷車領域技能",
            subtitle: "喚醒鏡頭 → 長按△開門 → 呼叫 qte_lockpick / 破窗□ → K3 接線點火",
            file: "config/fsm/steal_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["door_prompt_triangle", "qte_lockpick", "qte_mash_square", "qte_mash_circle"],
            normX: 0.125, normY: 0.455, boxW: 184, boxH: 54
        ),
        .init(
            id: "set_paynspray_waypoint",
            shortTitle: "set_paynspray_waypoint",
            titleZh: "🗺️ 噴漆店 GPS 標記",
            subtitle: "零 VLM 確定性地圖巨集：自動開啟地圖標記最近「給點顏色」噴漆店",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["map_waypoint"],
            normX: 0.375, normY: 0.455, boxW: 192, boxH: 54
        ),
        .init(
            id: "opt_a_toggle_shield",
            shortTitle: "opt_a_toggle_shield",
            titleZh: "🛣️ 三合一走廊護盾",
            subtitle: "融合 9 格深度 + 9 格語意道路 + 小地圖紫線 GPS，含撞車急煞與副駕換座偵測（相容 opt_a_driving_shield）",
            file: "config/fsm/opt_a_toggle_shield.js",
            kind: .sf(tier: 2),
            isLooping: true,
            loopBadge: "↺ 60Hz",
            stages: ["driving", "switch_seat", "door_prompt_triangle"],
            normX: 0.625, normY: 0.455, boxW: 192, boxH: 54
        ),
        .init(
            id: "sell_car_menu",
            shortTitle: "sell_car_menu",
            titleZh: "💰 噴漆店賣車選單",
            subtitle: "進入噴漆店選單後 <=15s 自動方向鍵確認賣車，直到回到步行狀態",
            file: "config/fsm/steal_and_sell_car.js",
            kind: .sf(tier: 2),
            isLooping: false,
            loopBadge: nil,
            stages: ["sell_car_menu", "on_foot"],
            normX: 0.875, normY: 0.455, boxW: 180, boxH: 54
        ),
        // Tier 3: Atomic SFs (5 columns)
        .init(
            id: "qte_lockpick",
            shortTitle: "qte_lockpick",
            titleZh: "🔓 R環開鎖 QTE",
            subtitle: "6 步純 CPU 視覺圓環 + 紅點峰值鎖定迴圈，支援防鏡頭空轉保護",
            file: "config/fsm/qte_lockpick.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_lockpick"],
            normX: 0.10, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "k3_hotwire",
            shortTitle: "k3_hotwire",
            titleZh: "🔑 K3 接線點火",
            subtitle: "接收 GF K3 未點火旗標或上車後自動執行 ○ 連按 + R 搖桿點火脈衝",
            file: "config/fsm/steal_car.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_circle"],
            normX: 0.30, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "switch_seat",
            shortTitle: "switch_seat",
            titleZh: "💺 換座位 ▷",
            subtitle: "純 CPU ROI 特徵比對右下「換座位 ▷」提示，靜止時觸發 dpad_right 切回駕駛座",
            file: "config/fsm/qte_switch_seat.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["switch_seat"],
            normX: 0.50, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "qte_mash_square",
            shortTitle: "qte_mash_square",
            titleZh: "⬜ 方塊連按/破窗",
            subtitle: "純 CPU SQUARE_ICON_SIG 模板比對驅動 □ 連按直到提示消失",
            file: "config/fsm/qte_mash_square.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_square"],
            normX: 0.70, normY: 0.680, boxW: 148, boxH: 52
        ),
        .init(
            id: "qte_prompt_guard",
            shortTitle: "qte_prompt_guard",
            titleZh: "⚡ 互動提示守衛",
            subtitle: "通用 CV 特徵提示守衛（連按或長按模式），支援動態擷取簽章",
            file: "config/fsm/qte_prompt_guard.js",
            kind: .sf(tier: 3),
            isLooping: false,
            loopBadge: nil,
            stages: ["door_prompt_triangle", "qte_mash_square", "qte_mash_circle"],
            normX: 0.90, normY: 0.680, boxW: 148, boxH: 52
        ),
        // Slot 1: Immutable 60Hz GF Envelope (5 columns)
        .init(
            id: "gf_k2",
            shortTitle: "GF K2 · 30s零位移",
            titleZh: "🛑 K2 零位移急停 (30s)",
            subtitle: "Slot 1 靜態守衛：連續 >=30s 無有效位移 (motion < 0.35 & zDelta < 0.015) 強制急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K2"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.10, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k3",
            shortTitle: "GF K3 · 8s未點火",
            titleZh: "🔑 K3 未點火偵測 (8s)",
            subtitle: "Slot 1 靜態守衛：車內踩油門 (R2 > 0.5) 滿 8s 零速未發動 ──► 送出 k3NeedsHotwire 回饋喚醒 k3_hotwire",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K3"),
            isLooping: false,
            loopBadge: nil,
            stages: ["qte_mash_circle"],
            normX: 0.30, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k4",
            shortTitle: "GF K4 · 30s水中",
            titleZh: "🌊 K4 水中卡死 (30s)",
            subtitle: "Slot 1 靜態守衛：s1 === in_water 且連續 >=30s 無游動推進時強制急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K4"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.50, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k5",
            shortTitle: "GF K5 · 30s單態上限",
            titleZh: "⏱️ K5 單態硬上限 (30s)",
            subtitle: "Slot 1 靜態守衛：非持續移動狀態下單一 tag 停留超過 30s 強制切斷急停",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K5"),
            isLooping: false,
            loopBadge: nil,
            stages: [],
            normX: 0.70, normY: 0.905, boxW: 148, boxH: 48
        ),
        .init(
            id: "gf_k6",
            shortTitle: "GF K6 · 9階遮罩",
            titleZh: "🛡️ K6 9階動作遮罩 (60Hz)",
            subtitle: "Slot 1 靜態守衛：60Hz 每幀在 DualSense 輸出前套用 9 階段硬白名單，剝除非允許按鍵與搖桿軸",
            file: "config/fsm/static_guards.js",
            kind: .gf(ruleId: "K6"),
            isLooping: false,
            loopBadge: nil,
            stages: Array(builtInStageMasks.keys).sorted(),
            normX: 0.90, normY: 0.905, boxW: 148, boxH: 48
        )
    ]

    static let pairedEdges: [V3GraphCallReturnEdge] = [
        .init(
            id: "ml_to_mission",
            caller: "main_loop",
            callee: "steal_and_sell_car",
            callLabel: "CALL",
            defaultReturnTag: "round_done",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_steal",
            caller: "steal_and_sell_car",
            callee: "steal_car",
            callLabel: "S2",
            defaultReturnTag: "car_stolen",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_gps",
            caller: "steal_and_sell_car",
            callee: "set_paynspray_waypoint",
            callLabel: "S3b",
            defaultReturnTag: "gps_marked",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_corridor",
            caller: "steal_and_sell_car",
            callee: "opt_a_toggle_shield",
            callLabel: "20s",
            defaultReturnTag: "slice_done",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "mission_to_sell",
            caller: "steal_and_sell_car",
            callee: "sell_car_menu",
            callLabel: "S4",
            defaultReturnTag: "car_sold",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_lockpick",
            caller: "steal_car",
            callee: "qte_lockpick",
            callLabel: "R環",
            defaultReturnTag: "unlocked",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_hotwire",
            caller: "steal_car",
            callee: "k3_hotwire",
            callLabel: "點火",
            defaultReturnTag: "ignited",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "corridor_to_seat",
            caller: "opt_a_toggle_shield",
            callee: "switch_seat",
            callLabel: "副駕",
            defaultReturnTag: "seat_switched",
            isOptionalAtomicLink: false
        ),
        .init(
            id: "steal_to_square",
            caller: "steal_car",
            callee: "qte_mash_square",
            callLabel: "破窗",
            defaultReturnTag: "window_broken",
            isOptionalAtomicLink: true
        ),
        .init(
            id: "corridor_to_prompt",
            caller: "opt_a_toggle_shield",
            callee: "qte_prompt_guard",
            callLabel: "提示",
            defaultReturnTag: "prompt_clear",
            isOptionalAtomicLink: true
        )
    ]

    static func canonicalNodeId(_ rawSkill: String) -> String {
        if rawSkill == "opt_a_driving_shield" {
            return "opt_a_toggle_shield"
        }
        return rawSkill
    }

    static func extractInt(_ raw: Any?, fallback: Int = 0) -> Int {
        if let i = raw as? Int { return i }
        if let n = raw as? NSNumber { return n.intValue }
        if let d = raw as? Double, d.isFinite { return Int(d.rounded()) }
        if let s = raw as? String, let i = Int(s) { return i }
        return fallback
    }

    static func extractDouble(_ raw: Any?, fallback: Double) -> Double {
        if let d = raw as? Double, d.isFinite { return d }
        if let n = raw as? NSNumber, n.doubleValue.isFinite { return n.doubleValue }
        if let i = raw as? Int { return Double(i) }
        if let f = raw as? Float, f.isFinite { return Double(f) }
        return fallback
    }

    static func extractCallCounts(_ raw: Any?) -> [String: Int] {
        if let typed = raw as? [String: Int] {
            return typed
        }
        if let numMap = raw as? [String: NSNumber] {
            var out: [String: Int] = [:]
            for (k, v) in numMap { out[k] = v.intValue }
            return out
        }
        if let anyMap = raw as? [String: Any] {
            var out: [String: Int] = [:]
            for (k, v) in anyMap {
                out[k] = extractInt(v, fallback: 0)
            }
            return out
        }
        return [:]
    }

    static func extractRecentTransitions(_ raw: Any?) -> [V3FSMTransitionEvent] {
        guard let list = raw as? [[String: Any]] else { return [] }
        var events: [V3FSMTransitionEvent] = []
        events.reserveCapacity(list.count)
        for (idx, item) in list.enumerated() {
            let type = ((item["type"] as? String) ?? (item["kind"] as? String) ?? "call").lowercased()
            let from = (item["from"] as? String)
                ?? (item["caller"] as? String)
                ?? (item["skill"] as? String)
                ?? ""
            let to = (item["to"] as? String)
                ?? (item["callee"] as? String)
                ?? (item["target"] as? String)
                ?? ""
            let reason = (item["reason"] as? String)
                ?? (item["outcome"] as? String)
                ?? (item["result"] as? String)
                ?? (item["tag"] as? String)
                ?? ""
            let step = extractInt(item["step"], fallback: idx)
            events.append(V3FSMTransitionEvent(
                id: "\(step)_\(idx)_\(type)_\(from)_\(to)",
                type: type,
                from: from,
                to: to,
                reason: reason,
                step: step
            ))
        }
        return events
    }

    static func shortInputSymbol(_ token: String) -> String {
        switch token.lowercased() {
        case "triangle": return "△"
        case "circle": return "○"
        case "square": return "□"
        case "cross": return "✕"
        case "dpad_up": return "▲"
        case "dpad_down": return "▼"
        case "dpad_left": return "◀"
        case "dpad_right": return "▶"
        case "touchpad": return "Touch"
        case "options": return "Opt"
        default: return token.uppercased()
        }
    }

    static func inferStage(guardFlags: [String: Any], s1: V3S1Perception, lastTag: String) -> String {
        if let explicit = guardFlags["actionMaskStage"] as? String,
           !explicit.isEmpty,
           explicit != "none" {
            return explicit
        }
        let lower = lastTag.lowercased()
        if lower.contains("switch_seat") { return "switch_seat" }
        if lower.contains("lockpick") { return "qte_lockpick" }
        if lower.contains("hotwire") || lower.contains("mash_circle") { return "qte_mash_circle" }
        if lower.contains("break_window") || lower.contains("mash_square") { return "qte_mash_square" }
        if lower.contains("hold_tri") || lower.contains("door_prompt") { return "door_prompt_triangle" }
        if lower.contains("paynspray") || lower.contains("waypoint") { return "map_waypoint" }
        if lower.contains("sell_menu") || lower.contains("sell_car") { return "sell_car_menu" }
        switch s1.state {
        case .inVehicle: return "driving"
        case .map: return "map_waypoint"
        case .menu: return "sell_car_menu"
        default: return "on_foot"
        }
    }

    static func stageMaskSpec(for stage: String, overrides: [String: Any]) -> V3K6StageMaskSpec {
        let base = builtInStageMasks[stage] ?? V3K6StageMaskSpec(
            stage: stage,
            labelZh: stage,
            allowAxes: [],
            allowButtons: []
        )
        guard let masks = overrides["stageMasks"] as? [String: Any],
              let dyn = masks[stage] as? [String: Any] else {
            return base
        }
        let axes = (dyn["allowAxes"] as? [String]) ?? base.allowAxes
        let buttons = (dyn["allowButtons"] as? [String]) ?? base.allowButtons
        return V3K6StageMaskSpec(
            stage: stage,
            labelZh: base.labelZh,
            allowAxes: axes,
            allowButtons: buttons
        )
    }

    static func currentDrivingThresholds(overrides: [String: Any]) -> (actConf: Double, oodConf: Double, cruiseR2: Double) {
        let nodeParams = overrides["nodeParams"] as? [String: Any]
        let toggleParams = (nodeParams?["opt_a_toggle_shield"] as? [String: Any])
            ?? (nodeParams?["opt_a_driving_shield"] as? [String: Any])
        let act = extractDouble(toggleParams?["takeoverActConf"], fallback: 0.80)
        let ood = extractDouble(toggleParams?["takeoverOodConf"], fallback: 0.78)
        let r2 = extractDouble(toggleParams?["corridorCruiseR2"], fallback: 0.65)
        return (act, ood, r2)
    }

    @MainActor
    @discardableResult
    static func applyDrivingTakeover(
        model: NativePS5StudioModel,
        takeoverActConf: Double,
        takeoverOodConf: Double,
        corridorCruiseR2: Double? = nil
    ) -> Bool {
        let projDir = model.resolvedProjectDir()
        var root = model.minimalFSM.currentOverridesDictionary(projectDir: projDir)
        if root["version"] == nil { root["version"] = 1 }
        var nodeParams = (root["nodeParams"] as? [String: Any]) ?? [:]
        for skill in ["opt_a_toggle_shield", "opt_a_driving_shield"] {
            var p = (nodeParams[skill] as? [String: Any]) ?? [:]
            p["takeoverActConf"] = (takeoverActConf * 100.0).rounded() / 100.0
            p["takeoverOodConf"] = (takeoverOodConf * 100.0).rounded() / 100.0
            if let r2 = corridorCruiseR2 {
                p["corridorCruiseR2"] = (r2 * 100.0).rounded() / 100.0
            }
            nodeParams[skill] = p
        }
        root["nodeParams"] = nodeParams
        let res = model.minimalFSM.applyOverrides(root, projectDir: projDir)
        return res.ok
    }

    @MainActor
    @discardableResult
    static func applyNodeParam(
        model: NativePS5StudioModel,
        nodeId: String,
        key: String,
        value: Double
    ) -> Bool {
        let projDir = model.resolvedProjectDir()
        var root = model.minimalFSM.currentOverridesDictionary(projectDir: projDir)
        if root["version"] == nil { root["version"] = 1 }
        var nodeParams = (root["nodeParams"] as? [String: Any]) ?? [:]
        let targets = (nodeId == "opt_a_toggle_shield")
            ? ["opt_a_toggle_shield", "opt_a_driving_shield"]
            : [nodeId]
        for t in targets {
            var p = (nodeParams[t] as? [String: Any]) ?? [:]
            p[key] = (value * 100.0).rounded() / 100.0
            nodeParams[t] = p
        }
        root["nodeParams"] = nodeParams
        return model.minimalFSM.applyOverrides(root, projectDir: projDir).ok
    }

    static func openBrowserGraphEditor() {
        NSWorkspace.shared.open(graphEditorURL)
    }
}

// MARK: - 4. Tab 0 Live SF Decision Chain, K6 Mask, 1-Click Takeover & 9-Bin 3-in-1 Corridor Card

struct V3LiveSFDecisionAndCorridorSummaryCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    var onOpenCallGraphTab: (() -> Void)? = nil
    var onOpenFullScreenCallGraph: (() -> Void)? = nil

    @State private var overrideFeedback: String = ""
    @State private var refreshNonce: Int = 0

    private enum TakeoverPreset {
        case fullSF
        case lowConf80
        case pureNeural
    }

    private func detectPreset(actConf: Double, oodConf: Double) -> TakeoverPreset? {
        if actConf >= 1.00 { return .fullSF }
        if actConf <= 0.01 && oodConf <= 0.01 { return .pureNeural }
        if abs(actConf - 0.80) <= 0.06 { return .lowConf80 }
        return nil
    }

    var body: some View {
        let _ = refreshNonce
        let fsm = model.minimalFSM.statusDictionary()
        let active = (fsm["active"] as? Bool) ?? false
        let entrySkill = (fsm["entrySkill"] as? String) ?? model.defaultMinimalFSMEntrySkill
        let rawStack = (fsm["activeCallStack"] as? [String]) ?? []
        let displayStack = !rawStack.isEmpty ? rawStack : [entrySkill.isEmpty ? "main_loop" : entrySkill]
        let callCounts = V3FSMGraphCatalog.extractCallCounts(fsm["callCounts"])
        let stepCount = V3FSMGraphCatalog.extractInt(fsm["stepCount"])
        let lastTag = ((fsm["lastTag"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let guardFlags = (fsm["guardFlags"] as? [String: Any]) ?? [:]
        let emergStop = (fsm["emergencyStop"] as? Bool) ?? false
        let stopReason = (fsm["stopReason"] as? String) ?? ""

        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let stageName = V3FSMGraphCatalog.inferStage(guardFlags: guardFlags, s1: out.s1, lastTag: lastTag)
        let maskSpec = V3FSMGraphCatalog.stageMaskSpec(for: stageName, overrides: overrides)
        let blockedCount = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedCount"])
        let thresholds = V3FSMGraphCatalog.currentDrivingThresholds(overrides: overrides)
        let activePreset = detectPreset(actConf: thresholds.actConf, oodConf: thresholds.oodConf)

        V3SyncedCard(accent: emergStop ? .red : (active ? .mint : .cyan)) {
            VStack(alignment: .leading, spacing: 8) {
                // Header Row
                HStack(spacing: 6) {
                    Text("🌳 即時 SF 決策與三合一走廊")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.mint)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    Text(
                        emergStop
                            ? "🔴 急停 \(stopReason)"
                            : (isHumanTakeover ? "🎮 手把接管" : (active ? "🟢 60Hz #\(stepCount)" : "⚪ 待命"))
                    )
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background((emergStop ? Color.red : (active ? Color.green : Color.gray)).opacity(0.20))
                    .foregroundColor(emergStop ? .red : (active ? .mint : .secondary))
                    .cornerRadius(4)
                    .lineLimit(1)

                    if let onOpenFullScreenCallGraph {
                        Button(action: onOpenFullScreenCallGraph) {
                            Text("🔍 全畫面呼叫圖")
                                .font(.system(size: 8.5, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.mini)
                    } else if let onOpenCallGraphTab {
                        Button(action: onOpenCallGraphTab) {
                            Text("呼叫圖 ➔")
                                .font(.system(size: 8.5, weight: .bold))
                        }
                        .buttonStyle(.bordered)
                        .tint(.cyan)
                        .controlSize(.mini)
                    }
                }

                // 1. Live Call Stack Breadcrumb + Active lastTag
                callStackBreadcrumbSection(
                    stack: displayStack,
                    isActive: active,
                    callCounts: callCounts,
                    lastTag: lastTag
                )

                // 2. Active GF K6 Stage Action Mask Row (Allowed Axes/Buttons Pills + Blocked Count)
                k6StageMaskRow(mask: maskSpec, blockedCount: blockedCount)

                // 2B. Live `cv.match` Pure-CPU Visual Feature Hit Card
                V3LiveCVMatchHitCard(minimalFSMStatus: fsm, lastTag: lastTag)

                // 3. Quick 1-Click Driving Takeover Mode Buttons
                quickTakeoverButtonsRow(
                    activePreset: activePreset,
                    thresholds: thresholds
                )

                Divider().background(Color.white.opacity(0.08))

                // 4. Live 9-Bin 3-in-1 Driving Corridor Bar (corridorDepth9 + corridorRoad9 + minimapNavSteer Purple GPS Arrow)
                V3NineBinCorridorBarView(
                    s1: out.s1,
                    finalSteerLX: (out.valid && !out.humanTakeover)
                        ? (Double(out.lx) / 32767.0)
                        : model.leftStickX,
                    finalR2: max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
                )
            }
        }
    }

    private func callStackBreadcrumbSection(
        stack: [String],
        isActive: Bool,
        callCounts: [String: Int],
        lastTag: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(Array(stack.enumerated()), id: \.offset) { idx, skill in
                        let isLeaf = (idx == stack.count - 1)
                        let hasLoop = V3FSMGraphCatalog.loopingSkills.contains(skill)
                        let cnt = callCounts[skill] ?? 0
                        let pillTint: Color = !isActive ? .gray : (isLeaf ? .mint : .cyan)

                        HStack(spacing: 3) {
                            Text(skill)
                                .font(.system(size: 9.2, weight: isLeaf ? .bold : .semibold, design: .monospaced))
                            if hasLoop {
                                Text("↺")
                                    .font(.system(size: 9.5, weight: .black))
                                    .foregroundColor(isActive ? .yellow : .secondary)
                            }
                            if cnt > 0 {
                                Text("#\(cnt)")
                                    .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.75))
                            }
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(pillTint.opacity(isLeaf && isActive ? 0.24 : 0.12))
                        .foregroundColor(isActive ? .white : .secondary)
                        .cornerRadius(5)
                        .overlay(
                            RoundedRectangle(cornerRadius: 5)
                                .stroke(pillTint.opacity(isLeaf && isActive ? 0.85 : 0.30), lineWidth: isLeaf ? 1.1 : 0.7)
                        )

                        if idx < stack.count - 1 {
                            Text("➔")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundColor(.cyan.opacity(0.85))
                        }
                    }
                }
            }

            HStack(spacing: 5) {
                Text("動作:")
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                let shownTag = lastTag.isEmpty ? (out.fsmOverride.isEmpty || out.fsmOverride == "NONE" ? "neural_passthrough" : out.fsmOverride) : lastTag
                let intervened = shownTag.hasPrefix("pos:") || (!shownTag.contains("passthrough") && shownTag != "NONE")
                Text(V3MeaningInterpreter.friendlyTagZh(shownTag))
                    .font(.system(size: 8.8, weight: .bold))
                    .padding(.horizontal, 5.5)
                    .padding(.vertical, 1.5)
                    .background((intervened ? Color.mint : Color.cyan).opacity(0.20))
                    .foregroundColor(intervened ? .mint : .cyan)
                    .cornerRadius(3.5)
                    .lineLimit(1)

                Text(shownTag)
                    .font(.system(size: 8.0, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                Spacer(minLength: 2)

                if !overrideFeedback.isEmpty {
                    Text(overrideFeedback)
                        .font(.system(size: 8.2, weight: .bold))
                        .foregroundColor(.green)
                        .lineLimit(1)
                }
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5.5)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }

    private func k6StageMaskRow(mask: V3K6StageMaskSpec, blockedCount: Int) -> some View {
        HStack(spacing: 4) {
            Text("🛡️ K6")
                .font(.system(size: 8.5, weight: .black, design: .monospaced))
                .foregroundColor(.purple)

            Text(mask.stage)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(Color.purple.opacity(0.22))
                .foregroundColor(.white)
                .cornerRadius(3.5)
                .lineLimit(1)
                .help("GF K6 硬性動作遮罩階段：\(mask.labelZh)")

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 3) {
                    ForEach(mask.allowAxes, id: \.self) { ax in
                        Text(ax.uppercased())
                            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.cyan.opacity(0.20))
                            .foregroundColor(.cyan)
                            .cornerRadius(3)
                    }
                    ForEach(mask.allowButtons.prefix(6), id: \.self) { btn in
                        Text(V3FSMGraphCatalog.shortInputSymbol(btn))
                            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.mint.opacity(0.22))
                            .foregroundColor(.mint)
                            .cornerRadius(3)
                    }
                    if mask.allowButtons.count > 6 {
                        Text("+\(mask.allowButtons.count - 6)")
                            .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                            .foregroundColor(.mint)
                    }
                    if mask.allowAxes.isEmpty && mask.allowButtons.isEmpty {
                        Text("全封鎖")
                            .font(.system(size: 8.0, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                }
            }

            Spacer(minLength: 2)

            Text("攔截 \(blockedCount)")
                .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background((blockedCount > 0 ? Color.orange : Color.white).opacity(blockedCount > 0 ? 0.22 : 0.06))
                .foregroundColor(blockedCount > 0 ? .orange : .secondary)
                .cornerRadius(3.5)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 4.5)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }

    private func quickTakeoverButtonsRow(
        activePreset: TakeoverPreset?,
        thresholds: (actConf: Double, oodConf: Double, cruiseR2: Double)
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🎛️ 走廊接管模式")
                    .font(.system(size: 8.8, weight: .bold))
                    .foregroundColor(.secondary)
                Spacer()
                Text(String(
                    format: "門檻 Act<%.0f%% · OOD<%.0f%%",
                    thresholds.actConf * 100.0,
                    thresholds.oodConf * 100.0
                ))
                .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.cyan.opacity(0.9))
            }

            HStack(spacing: 5) {
                takeoverPresetButton(
                    title: "🚀 100% SF 接管",
                    isSelected: activePreset == .fullSF,
                    tint: .mint
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 1.01,
                        takeoverOodConf: 1.01
                    ) {
                        overrideFeedback = "✓ 已切 100% SF"
                        refreshNonce += 1
                    }
                }

                takeoverPresetButton(
                    title: "⚖️ 低信心接管 80%",
                    isSelected: activePreset == .lowConf80,
                    tint: .cyan
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 0.80,
                        takeoverOodConf: 0.78
                    ) {
                        overrideFeedback = "✓ 已切 80% 混合"
                        refreshNonce += 1
                    }
                }

                takeoverPresetButton(
                    title: "🧠 純神經網路",
                    isSelected: activePreset == .pureNeural,
                    tint: .purple
                ) {
                    if V3FSMGraphCatalog.applyDrivingTakeover(
                        model: model,
                        takeoverActConf: 0.0,
                        takeoverOodConf: 0.0
                    ) {
                        overrideFeedback = "✓ 已切純神經"
                        refreshNonce += 1
                    }
                }
            }
        }
    }

    private func takeoverPresetButton(
        title: String,
        isSelected: Bool,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 9.0, weight: isSelected ? .heavy : .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 4.5)
                .padding(.horizontal, 4)
                .background(isSelected ? tint.opacity(0.30) : V3SyncedPalette.well)
                .foregroundColor(isSelected ? .white : .white.opacity(0.80))
                .cornerRadius(5.5)
                .overlay(
                    RoundedRectangle(cornerRadius: 5.5)
                        .stroke(isSelected ? tint : Color.white.opacity(0.10), lineWidth: isSelected ? 1.3 : 0.7)
                )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - 4B. Live 9-Bin 3-in-1 Driving Corridor Bar (Depth9 + Road9 + Purple Minimap GPS Arrow)

struct V3NineBinCorridorBarView: View {
    let s1: V3S1Perception
    let finalSteerLX: Double
    let finalR2: Double

    private static let binLabels = ["L4", "L3", "L2", "L1", "C", "R1", "R2", "R3", "R4"]

    var body: some View {
        let depth9: [Double] = s1.corridorDepth9.count == 9
            ? s1.corridorDepth9
            : Array(repeating: 0.85, count: 9)
        let road9: [Double] = s1.corridorRoad9.count == 9
            ? s1.corridorRoad9
            : Array(repeating: 0.50, count: 9)

        let gpsSync = V3MeaningInterpreter.gpsAndMinimapSyncInfo(s1: s1)
        let hasAnyGps = gpsSync.hasAnyGps
        let gpsSteer = gpsSync.navSteer
        let gpsAccent = gpsSync.gpsColor
        let clampedLX = max(-1.0, min(1.0, finalSteerLX))

        // Highlight best drivable corridor bin (matching 3-in-1 SF fusion intuition)
        let bestBinIndex: Int = {
            var bestIdx = 4
            var bestScore = -999.0
            for i in 0..<9 {
                let az = (Double(i) - 4.0) / 4.0
                let d = max(0.0, min(1.0, depth9[i]))
                let r = max(0.0, min(1.0, road9[i]))
                if d < 0.35 { continue }
                let navBonus = hasAnyGps ? (1.0 - min(1.0, abs(az - gpsSteer))) * 0.40 : 0.0
                let centerBonus = (1.0 - abs(az) * 0.5) * 0.20
                let sc = d * 0.45 + r * 0.40 + navBonus + centerBonus
                if sc > bestScore {
                    bestScore = sc
                    bestIdx = i
                }
            }
            return bestIdx
        }()

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text("🛣️ 9 格三合一走廊 (Depth9 × Road9 × 雙色GPS)")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)

                Spacer(minLength: 2)

                Text(
                    hasAnyGps
                        ? String(format: "%@ · LX %+.2f", gpsSync.gpsBadgeZh, clampedLX)
                        : String(format: "路心 %+.2f · LX %+.2f", s1.roadCenterX, clampedLX)
                )
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(hasAnyGps ? gpsAccent : .mint)
                .lineLimit(1)
            }

            // Minimap <-> 3D Road-Center Sync Alignment Row
            HStack(spacing: 5) {
                Text("🧭 小地圖↔3D同步:")
                    .font(.system(size: 8.2, weight: .semibold))
                    .foregroundColor(.secondary)
                Text(gpsSync.syncPillZh)
                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 5.5)
                    .padding(.vertical, 1.5)
                    .background(gpsSync.syncColor.opacity(0.18))
                    .foregroundColor(gpsSync.syncColor == .secondary ? .secondary : gpsSync.syncColor)
                    .cornerRadius(4)
                Spacer(minLength: 2)
                Text(String(format: "路心 %+.2f · 路面 %.0f%%", s1.roadCenterX, s1.roadFrac * 100.0))
                    .font(.system(size: 8.0, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.secondary)
            }

            // Dual-Color (Purple / Cyan) Minimap GPS Arrow Track + Live LX Steer Marker
            GeometryReader { geo in
                let w = max(12, geo.size.width)
                let gpsX = CGFloat((gpsSteer + 1.0) * 0.5) * (w - 44) + 22
                let lxX = CGFloat((clampedLX + 1.0) * 0.5) * (w - 28) + 14

                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Color.white.opacity(0.05))
                        .frame(height: 14)

                    // Center reference tick
                    Rectangle()
                        .fill(Color.white.opacity(0.24))
                        .frame(width: 1, height: 14)
                        .position(x: w * 0.5, y: 7)

                    // Commanded LX steer marker (cyan triangle/pill)
                    Text("LX")
                        .font(.system(size: 7.2, weight: .black, design: .monospaced))
                        .padding(.horizontal, 3.5)
                        .padding(.vertical, 1)
                        .background(Color.cyan.opacity(0.28))
                        .foregroundColor(.cyan)
                        .cornerRadius(2.5)
                        .position(x: lxX, y: 7)

                    // Dual-Color Minimap GPS route arrow (Cyan player waypoint or Purple mission route)
                    HStack(spacing: 2) {
                        Text(gpsSteer < -0.12 ? "◀" : (gpsSteer > 0.12 ? "▶" : "▼"))
                            .font(.system(size: 8, weight: .black))
                        Text(gpsSync.gpsShortPinZh)
                            .font(.system(size: 7.5, weight: .black, design: .monospaced))
                    }
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1)
                    .background((hasAnyGps ? gpsAccent : Color.gray).opacity(hasAnyGps ? 0.34 : 0.18))
                    .foregroundColor(hasAnyGps ? gpsAccent : .secondary)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3)
                            .stroke(hasAnyGps ? gpsAccent : .clear, lineWidth: 0.9)
                    )
                    .cornerRadius(3)
                    .position(x: hasAnyGps ? gpsX : w * 0.5, y: 7)
                }
            }
            .frame(height: 15)

            // 9-Bin Depth + Semantic Road Dual-Layer Bars
            HStack(alignment: .bottom, spacing: 4) {
                ForEach(0..<9, id: \.self) { idx in
                    let d = max(0.0, min(1.0, depth9[idx]))
                    let r = max(0.0, min(1.0, road9[idx]))
                    let isBlocked = d < 0.35
                    let isBest = (idx == bestBinIndex) && !isBlocked
                    let depthCol: Color = isBlocked
                        ? .red
                        : (d < 0.55 ? .orange : (isBest ? .mint : .cyan))

                    VStack(spacing: 2) {
                        Text("\(Int((d * 100).rounded()))")
                            .font(.system(size: 7.5, weight: isBest ? .black : .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(isBlocked ? .red : (isBest ? .mint : .secondary))

                        GeometryReader { geo in
                            let h = geo.size.height
                            let w = geo.size.width
                            ZStack(alignment: .bottom) {
                                RoundedRectangle(cornerRadius: 3.5)
                                    .fill(V3SyncedPalette.deepWell)

                                // Outer bar: 9-bin Depth clearance
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(depthCol.opacity(isBest ? 0.52 : 0.34))
                                    .frame(height: max(2, h * CGFloat(d)))

                                // Inner core bar: 9-bin Semantic Road ratio (purple)
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(V3SyncedPalette.roadPurple.opacity(0.92))
                                    .frame(width: max(4, w * 0.46), height: max(r > 0.03 ? 2 : 0, h * CGFloat(r)))

                                // 35% minBinClearance threshold line
                                Rectangle()
                                    .fill(Color.red.opacity(0.42))
                                    .frame(height: 1)
                                    .offset(y: -(h * 0.35))
                            }
                        }
                        .frame(height: 36)
                        .overlay(
                            RoundedRectangle(cornerRadius: 3.5)
                                .stroke(
                                    isBest ? Color.mint : (isBlocked ? Color.red.opacity(0.75) : Color.white.opacity(0.08)),
                                    lineWidth: isBest ? 1.3 : 0.7
                                )
                        )

                        Text(Self.binLabels[idx])
                            .font(.system(size: 8.0, weight: isBest ? .black : .semibold, design: .monospaced))
                            .foregroundColor(isBest ? .mint : .secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .help(String(
                        format: "走廊格 %@ · 深度淨空 %.0f%% · 道路語意 %.0f%%",
                        Self.binLabels[idx], d * 100.0, r * 100.0
                    ))
                }
            }

            // Legend row
            HStack(spacing: 8) {
                HStack(spacing: 3) {
                    RoundedRectangle(cornerRadius: 1.5).fill(Color.cyan.opacity(0.65)).frame(width: 7, height: 7)
                    Text("外柱:淨空Depth9")
                }
                HStack(spacing: 3) {
                    RoundedRectangle(cornerRadius: 1.5).fill(V3SyncedPalette.roadPurple).frame(width: 7, height: 7)
                    Text("內芯:道路Road9")
                }
                HStack(spacing: 3) {
                    Circle().fill(hasAnyGps ? gpsAccent : V3SyncedPalette.gpsPurple).frame(width: 6, height: 6)
                    Text(gpsSync.gpsLegendZh)
                }
                Spacer(minLength: 2)
                Text(String(format: "油門 R2 %.0f%%", finalR2 * 100.0))
                    .monospacedDigit()
                    .foregroundColor(.green)
            }
            .font(.system(size: 7.8, weight: .semibold, design: .monospaced))
            .foregroundColor(.secondary)
        }
        .padding(7)
        .background(V3SyncedPalette.well)
        .cornerRadius(7)
    }
}

// MARK: - 5. Unified Mission Roadmap + Self-Perception Card (Synced with Web Tab 2 Top)

struct V3UnifiedRoadmapAndPerceptionCard: View {
    let modelVersionTag: String
    let plan: V3S2PlanSnapshot
    let out: V3PipelineOutput
    let stageRegressionCount: Int
    let minimalFSMStatus: [String: Any]
    let isHumanTakeover: Bool
    @Binding var customGoalDraft: String
    @Binding var onlyLitFilter: Bool
    let onSelectGoal: (String) -> Void

    private var controlOwnerText: (text: String, color: Color) {
        if isHumanTakeover { return ("🎮 人類手把接管", .orange) }
        if (minimalFSMStatus["active"] as? Bool) == true {
            if let leaf = (minimalFSMStatus["activeCallStack"] as? [String])?.last, !leaf.isEmpty {
                return ("🧩 SF: \(leaf)", .mint)
            }
            let entry = (minimalFSMStatus["entrySkill"] as? String) ?? "main_loop"
            return ("🧩 JS FSM (\(entry))", .mint)
        }
        return ("⚡ V3 策略主控", .cyan)
    }

    var body: some View {
        let total = max(1, plan.chain.count)
        let fsmActiveNow = (minimalFSMStatus["active"] as? Bool) == true
        let liveHFSM: V3HFSMState? = fsmActiveNow
            ? (out.hfsm ?? V3HFSMState.parse(from: minimalFSMStatus["hfsm"]))
            : nil
        let activeIdx: Int = {
            if let phase = liveHFSM?.phase, phase >= 1, phase <= total {
                return phase - 1
            }
            return max(0, min(total - 1, plan.activeIndex))
        }()
        let pct = Int(((Double(activeIdx + 1) / Double(total)) * 100.0).rounded())
        let owner = controlOwnerText
        let s1 = out.s1
        let gpsSync = V3MeaningInterpreter.gpsAndMinimapSyncInfo(s1: s1)
        let spdInfo = V3MeaningInterpreter.calibratedSpeedInfo(
            s1State: s1.state,
            motionEma: s1.motionEma,
            egoSpeed: out.s0.egoSpeed,
            flowMagMean: out.s0.flowMagMean,
            finalR2: Double(out.r2) / 255.0,
            finalL2: Double(out.l2) / 255.0
        )

        V3SyncedCard(accent: .mint) {
            VStack(alignment: .leading, spacing: 8) {
                // Header
                HStack(spacing: 6) {
                    Text("🗺️ \(modelVersionTag.isEmpty ? "V3.3" : modelVersionTag) 任務路線 & S2 意識")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.cyan)
                        .lineLimit(1)
                    if let liveHFSM {
                        let hCol: Color = liveHFSM.isInterrupt ? .red : .mint
                        Text(liveHFSM.isInterrupt ? "⚡ \(liveHFSM.displayBadgeText)" : liveHFSM.displayBadgeText)
                            .font(.system(size: 8.6, weight: .black, design: .monospaced))
                            .padding(.horizontal, 5.5)
                            .padding(.vertical, 1.5)
                            .background(hCol.opacity(liveHFSM.isInterrupt ? 0.34 : 0.22))
                            .foregroundColor(liveHFSM.isInterrupt ? .white : hCol)
                            .cornerRadius(4)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 4)
                    Text("階段 \(activeIdx + 1)/\(total) · \(pct)% · 倒退 \(stageRegressionCount)")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(stageRegressionCount > 0 ? .orange : .mint)
                }

                // Inline Self-Perception Banner (`📍 自我感知` + Honest Speed + Dual-Color GPS + Minimap-3D Sync)
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text("📍 自我感知：")
                            .font(.system(size: 9.5, weight: .bold))
                            .foregroundColor(.pink)
                        Text(s1.state.displayNameZh)
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.white)
                        Text(spdInfo.shortBadgeZh)
                            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                            .foregroundColor(spdInfo.color)
                            .lineLimit(1)
                        Spacer(minLength: 2)
                        Text(owner.text)
                            .font(.system(size: 9, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(owner.color.opacity(0.18))
                            .foregroundColor(owner.color)
                            .cornerRadius(4)
                            .lineLimit(1)
                    }
                    HStack(spacing: 6) {
                        Text(gpsSync.gpsBadgeZh)
                            .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                            .foregroundColor(gpsSync.gpsColor)
                        Text("· 小地圖↔3D:")
                            .font(.system(size: 8.5))
                            .foregroundColor(.secondary)
                        Text(gpsSync.syncPillZh)
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(gpsSync.syncColor.opacity(0.18))
                            .foregroundColor(gpsSync.syncColor == .secondary ? .secondary : gpsSync.syncColor)
                            .cornerRadius(3.5)
                        Spacer(minLength: 0)
                    }
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 5)
                .background(V3SyncedPalette.well)
                .cornerRadius(6)

                // Progress bar
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 3).fill(Color.white.opacity(0.08))
                        RoundedRectangle(cornerRadius: 3)
                            .fill(LinearGradient(colors: [.cyan, .green], startPoint: .leading, endPoint: .trailing))
                            .frame(width: max(8, geo.size.width * CGFloat(activeIdx + 1) / CGFloat(total)))
                    }
                }
                .frame(height: 5)

                // Unified 6-Stage Roadmap Grid (2 columns x 3 rows for crisp readability in 480px cockpit)
                LazyVGrid(
                    columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)],
                    spacing: 6
                ) {
                    ForEach(Array(plan.chain.enumerated()), id: \.offset) { idx, node in
                        let isDone = idx < activeIdx
                        let isCur = idx == activeIdx
                        let tint: Color = isCur ? .green : (isDone ? .cyan : .gray)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 4) {
                                Text(isDone ? "✓ S\(idx + 1)" : (isCur ? "▶ S\(idx + 1)" : "○ S\(idx + 1)"))
                                    .font(.system(size: 9, weight: .black, design: .monospaced))
                                    .foregroundColor(tint)
                                Spacer(minLength: 2)
                                Text(isDone ? "完成" : (isCur ? "● 進行中" : "待命"))
                                    .font(.system(size: 8.5, weight: .bold))
                                    .foregroundColor(isCur ? .green : .secondary)
                            }
                            Text(node.titleZh)
                                .font(.system(size: 10, weight: isCur ? .bold : .medium))
                                .foregroundColor(isCur ? .white : .white.opacity(0.75))
                                .lineLimit(1)
                            Text((isCur && liveHFSM != nil && !(liveHFSM!.isInterrupt)) ? liveHFSM!.displayBadgeText : node.intentBankKey)
                                .font(.system(size: 8, weight: (isCur && liveHFSM != nil) ? .bold : .regular, design: .monospaced))
                                .foregroundColor((isCur && liveHFSM != nil && !(liveHFSM!.isInterrupt)) ? .mint : .secondary)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(tint.opacity(isCur ? 0.22 : (isDone ? 0.10 : 0.04)))
                        .cornerRadius(6)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(tint.opacity(isCur ? 0.90 : 0.22), lineWidth: isCur ? 1.3 : 0.8)
                        )
                    }
                }

                // Inline Goal Input + Apply + Only-Lit Filter
                HStack(spacing: 6) {
                    TextField("任務目標 (如 steal_and_sell_car)", text: $customGoalDraft)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 10, design: .monospaced))
                        .onAppear {
                            if customGoalDraft.isEmpty { customGoalDraft = plan.goalText }
                        }

                    Button("💾 套用") {
                        let trimmed = customGoalDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty { onSelectGoal(trimmed) }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)
                    .controlSize(.small)

                    Button {
                        onlyLitFilter.toggle()
                    } label: {
                        Text(onlyLitFilter ? "✨ 僅亮燈:ON" : "✨ 僅看亮燈")
                            .font(.system(size: 9.5, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .tint(onlyLitFilter ? .yellow : .gray)
                    .controlSize(.small)
                }
            }
        }
    }
}

// MARK: - 6. Shared Runtime Snapshot & Dynamic GUI-Responsive SF/GF Call Graph Engine

enum V3CallGraphLayoutMode: String, CaseIterable, Identifiable {
    case adaptiveTiers = "adaptive"
    case verticalSpine = "spine"
    case focusActive = "focus"

    var id: String { rawValue }

    var pillTitle: String {
        switch self {
        case .adaptiveTiers: return "📐 自適應階層"
        case .verticalSpine: return "🧬 縱向脊柱"
        case .focusActive: return "🎯 聚焦執行中"
        }
    }

    var helpSummary: String {
        switch self {
        case .adaptiveTiers:
            return "依視窗/側邊欄實際寬度自動折行分層 (1–4 欄)，零水平溢位"
        case .verticalSpine:
            return "左側由上而下排列任務主脊柱，右側橫向展開各階段原子子技能 (零交叉線)"
        case .focusActive:
            return "置中放大目前 activeCallStack 與直接子技能/回傳目標，將待命 SF 摺疊於下方"
        }
    }
}

struct V3GraphRuntimeSnapshot {
    let active: Bool
    let entrySkill: String
    let stepCount: Int
    let lastStepMs: Double
    let lastTag: String
    let emergencyStop: Bool
    let stopReason: String
    let activeStackCanonical: [String]
    let activeNodeSet: Set<String>
    let activeCallPairs: Set<String>
    let registeredCanonical: Set<String>
    let callCounts: [String: Int]
    let recentTransitions: [V3FSMTransitionEvent]
    let returnHighlightOutcomes: [String: String] // edge.id -> outcome reason
    let k3FlagActive: Bool
    let activeMaskStage: String
    let k6BlockedCount: Int
    let k6BlockedTicks: Int
    let lastMaskedInputs: [String]
    let triggeredGuards: Set<String>

    static func synthetic(
        active: Bool = false,
        entrySkill: String = "main_loop",
        activeStack: [String] = [],
        k3FlagActive: Bool = false
    ) -> V3GraphRuntimeSnapshot {
        let canon = activeStack.map { V3FSMGraphCatalog.canonicalNodeId($0) }
        var pairs = Set<String>()
        if canon.count >= 2 {
            for i in 0..<(canon.count - 1) {
                pairs.insert("\(canon[i])->\(canon[i + 1])")
            }
        }
        return V3GraphRuntimeSnapshot(
            active: active,
            entrySkill: entrySkill,
            stepCount: active ? 42 : 0,
            lastStepMs: active ? 0.12 : 0.0,
            lastTag: active ? "corridor_sf_drive" : "",
            emergencyStop: false,
            stopReason: "",
            activeStackCanonical: canon,
            activeNodeSet: Set(canon),
            activeCallPairs: pairs,
            registeredCanonical: Set(V3FSMGraphCatalog.nodes.map(\.id)),
            callCounts: [:],
            recentTransitions: [],
            returnHighlightOutcomes: [:],
            k3FlagActive: k3FlagActive,
            activeMaskStage: active ? "driving" : "on_foot",
            k6BlockedCount: 0,
            k6BlockedTicks: 0,
            lastMaskedInputs: [],
            triggeredGuards: k3FlagActive ? ["gf_k3", "gf_k6"] : ["gf_k6"]
        )
    }

    @MainActor
    static func capture(model: NativePS5StudioModel, out: V3PipelineOutput) -> V3GraphRuntimeSnapshot {
        let fsm = model.minimalFSM.statusDictionary()
        let active = (fsm["active"] as? Bool) ?? false
        let entrySkill = (fsm["entrySkill"] as? String) ?? model.defaultMinimalFSMEntrySkill
        let stepCount = V3FSMGraphCatalog.extractInt(fsm["stepCount"])
        let lastStepMs = V3FSMGraphCatalog.extractDouble(fsm["lastStepMs"], fallback: 0.0)
        let lastTag = ((fsm["lastTag"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let emergencyStop = (fsm["emergencyStop"] as? Bool) ?? false
        let stopReason = (fsm["stopReason"] as? String) ?? ""
        let guardFlags = (fsm["guardFlags"] as? [String: Any]) ?? [:]
        let rawRegistered = (fsm["registeredSkills"] as? [String]) ?? []
        let rawStack = (fsm["activeCallStack"] as? [String]) ?? []
        let rawCounts = V3FSMGraphCatalog.extractCallCounts(fsm["callCounts"])
        let transitions = V3FSMGraphCatalog.extractRecentTransitions(fsm["recentTransitions"])

        let stackCanon = rawStack.map { V3FSMGraphCatalog.canonicalNodeId($0) }
        var activeNodes = Set(stackCanon)
        if active && activeNodes.isEmpty && !entrySkill.isEmpty {
            activeNodes.insert(V3FSMGraphCatalog.canonicalNodeId(entrySkill))
        }

        var activePairs = Set<String>()
        if stackCanon.count >= 2 {
            for i in 0..<(stackCanon.count - 1) {
                activePairs.insert("\(stackCanon[i])->\(stackCanon[i + 1])")
            }
        }

        var countsCanon: [String: Int] = [:]
        for (k, v) in rawCounts {
            let ck = V3FSMGraphCatalog.canonicalNodeId(k)
            countsCanon[ck, default: 0] += v
        }

        var returnOutcomes: [String: String] = [:]
        for ev in transitions.suffix(10) where ev.type.contains("ret") {
            let a = V3FSMGraphCatalog.canonicalNodeId(ev.from)
            let b = V3FSMGraphCatalog.canonicalNodeId(ev.to)
            for edge in V3FSMGraphCatalog.pairedEdges {
                let matchesCalleeToCaller = (a == edge.callee && b == edge.caller)
                let matchesCallerToCallee = (a == edge.caller && b == edge.callee)
                let matchesCalleeOnly = (a == edge.callee && b.isEmpty)
                if matchesCalleeToCaller || matchesCallerToCallee || matchesCalleeOnly {
                    returnOutcomes[edge.id] = ev.reason.isEmpty ? edge.defaultReturnTag : ev.reason
                }
            }
        }

        let k1k5 = model.worldModelV3.latestWatchdogK1K5
        let k3Flag = ((guardFlags["k3NeedsHotwire"] as? Bool) ?? false) || k1k5.k3Alert
        let stage = V3FSMGraphCatalog.inferStage(guardFlags: guardFlags, s1: out.s1, lastTag: lastTag)
        let k6Blocked = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedCount"])
        let k6BlockedTicks = V3FSMGraphCatalog.extractInt(guardFlags["actionMaskBlockedTicks"])
        let lastMasked = (guardFlags["lastMaskedInputs"] as? [String]) ?? []

        var trigGuards = Set<String>()
        if (emergencyStop && stopReason.contains("K2")) || k1k5.k2Alert { trigGuards.insert("gf_k2") }
        if k3Flag { trigGuards.insert("gf_k3") }
        if (emergencyStop && stopReason.contains("K4")) || k1k5.k4Alert { trigGuards.insert("gf_k4") }
        if (emergencyStop && stopReason.contains("K5")) || k1k5.k5Alert { trigGuards.insert("gf_k5") }
        if active || !stage.isEmpty { trigGuards.insert("gf_k6") }

        let regCanon = Set(rawRegistered.map { V3FSMGraphCatalog.canonicalNodeId($0) })

        return V3GraphRuntimeSnapshot(
            active: active,
            entrySkill: entrySkill,
            stepCount: stepCount,
            lastStepMs: lastStepMs,
            lastTag: lastTag,
            emergencyStop: emergencyStop,
            stopReason: stopReason,
            activeStackCanonical: stackCanon,
            activeNodeSet: activeNodes,
            activeCallPairs: activePairs,
            registeredCanonical: regCanon,
            callCounts: countsCanon,
            recentTransitions: transitions,
            returnHighlightOutcomes: returnOutcomes,
            k3FlagActive: k3Flag,
            activeMaskStage: stage,
            k6BlockedCount: k6Blocked,
            k6BlockedTicks: k6BlockedTicks,
            lastMaskedInputs: lastMasked,
            triggeredGuards: trigGuards
        )
    }
}

// MARK: - 6A. Dynamic Container-Responsive Zero-Overlap Layout Engine (3 Hierarchical Modes) & Vector Canvas

enum V3LoopArcAnchor: Equatable {
    case none
    case right(bulge: CGFloat, showBadge: Bool)
    case topRight
}

struct V3NodeLayoutPlacement: Equatable {
    let id: String
    let center: CGPoint
    let width: CGFloat
    let height: CGFloat
    let scale: CGFloat
    let isCompactIdle: Bool
    let loopAnchor: V3LoopArcAnchor
    let loopBadgePos: CGPoint?
    let loopBadgeSize: CGSize

    var rect: CGRect {
        CGRect(
            x: center.x - width * 0.5,
            y: center.y - height * 0.5,
            width: width,
            height: height
        )
    }
}

struct V3SectionBandSpec: Identifiable, Equatable {
    let id: String
    let rect: CGRect
    let title: String
    let accentRole: String // "yellow" | "cyan" | "mint" | "teal" | "purple" | "gray"
    let isDashedEnvelope: Bool

    var color: Color {
        switch accentRole {
        case "yellow": return .yellow
        case "cyan": return .cyan
        case "mint": return .mint
        case "teal": return .teal
        case "purple": return .purple
        default: return .gray
        }
    }
}

struct V3ComputedEdge: Identifiable, Equatable {
    let id: String
    let caller: String
    let callee: String
    let callLabel: String
    let defaultReturnTag: String
    let isOptionalAtomicLink: Bool
    let callStart: CGPoint
    let callCtrl1: CGPoint
    let callCtrl2: CGPoint
    let callEnd: CGPoint
    let callPoints: [CGPoint] // non-empty when routed as orthogonal rounded gutter lane
    let callBadgePos: CGPoint?
    let callBadgeSize: CGSize
    let showReturn: Bool
    let retStart: CGPoint
    let retCtrl1: CGPoint
    let retCtrl2: CGPoint
    let retEnd: CGPoint
    let retPoints: [CGPoint] // non-empty when routed as orthogonal rounded gutter lane
    let retBadgePos: CGPoint?
    let retBadgeSize: CGSize
}

struct V3SpineStageGuide: Identifiable, Equatable {
    let id: String
    let start: CGPoint
    let end: CGPoint
    let label: String
}

struct V3K3FeedbackGeometry: Equatable {
    let start: CGPoint
    let ctrl1: CGPoint
    let ctrl2: CGPoint
    let end: CGPoint
    let points: [CGPoint]
    let badgePos: CGPoint?
    let badgeSize: CGSize
}

struct V3CallGraphComputedLayout {
    let mode: V3CallGraphLayoutMode
    let stageWidth: CGFloat
    let stageHeight: CGFloat
    let maxCols: Int
    let layoutSignature: String
    let sectionBands: [V3SectionBandSpec]
    let nodePlacements: [String: V3NodeLayoutPlacement]
    let edges: [V3ComputedEdge]
    let spineGuides: [V3SpineStageGuide]
    let k3Feedback: V3K3FeedbackGeometry?
}

fileprivate struct V3AnimatedBezierCurveShape: Shape {
    var start: CGPoint
    var ctrl1: CGPoint
    var ctrl2: CGPoint
    var end: CGPoint

    typealias PointPair = AnimatablePair<CGPoint.AnimatableData, CGPoint.AnimatableData>
    var animatableData: AnimatablePair<PointPair, PointPair> {
        get {
            AnimatablePair(
                AnimatablePair(start.animatableData, ctrl1.animatableData),
                AnimatablePair(ctrl2.animatableData, end.animatableData)
            )
        }
        set {
            start.animatableData = newValue.first.first
            ctrl1.animatableData = newValue.first.second
            ctrl2.animatableData = newValue.second.first
            end.animatableData = newValue.second.second
        }
    }

    func path(in _: CGRect) -> Path {
        var p = Path()
        p.move(to: start)
        p.addCurve(to: end, control1: ctrl1, control2: ctrl2)
        return p
    }
}

fileprivate struct V3RoundedPolylineShape: Shape {
    let points: [CGPoint]
    var cornerRadius: CGFloat = 10

    func path(in _: CGRect) -> Path {
        var clean: [CGPoint] = []
        for pt in points {
            if let last = clean.last {
                if hypot(pt.x - last.x, pt.y - last.y) > 0.5 {
                    clean.append(pt)
                }
            } else {
                clean.append(pt)
            }
        }
        var p = Path()
        guard clean.count >= 2 else { return p }
        p.move(to: clean[0])
        if clean.count == 2 {
            p.addLine(to: clean[1])
            return p
        }
        for i in 1..<(clean.count - 1) {
            let prev = clean[i - 1]
            let cur = clean[i]
            let next = clean[i + 1]
            let v1x = cur.x - prev.x, v1y = cur.y - prev.y
            let v2x = next.x - cur.x, v2y = next.y - cur.y
            let l1 = hypot(v1x, v1y), l2 = hypot(v2x, v2y)
            if l1 < 0.5 || l2 < 0.5 { continue }
            let r = min(cornerRadius, min(l1, l2) * 0.42)
            let pA = CGPoint(x: cur.x - (v1x / l1) * r, y: cur.y - (v1y / l1) * r)
            let pB = CGPoint(x: cur.x + (v2x / l2) * r, y: cur.y + (v2y / l2) * r)
            p.addLine(to: pA)
            p.addQuadCurve(to: pB, control: cur)
        }
        p.addLine(to: clean[clean.count - 1])
        return p
    }
}

fileprivate struct V3AnimatedArrowheadShape: Shape {
    var tip: CGPoint
    var ref: CGPoint
    var size: CGFloat

    var animatableData: AnimatablePair<
        AnimatablePair<CGPoint.AnimatableData, CGPoint.AnimatableData>,
        CGFloat
    > {
        get {
            AnimatablePair(AnimatablePair(tip.animatableData, ref.animatableData), size)
        }
        set {
            tip.animatableData = newValue.first.first
            ref.animatableData = newValue.first.second
            size = newValue.second
        }
    }

    func path(in _: CGRect) -> Path {
        let dx = tip.x - ref.x
        let dy = tip.y - ref.y
        let angle = hypot(dx, dy) > 0.001 ? atan2(dy, dx) : (.pi * 0.5)
        let spread: CGFloat = 0.48
        let pLeft = CGPoint(
            x: tip.x - size * cos(angle - spread),
            y: tip.y - size * sin(angle - spread)
        )
        let pRight = CGPoint(
            x: tip.x - size * cos(angle + spread),
            y: tip.y - size * sin(angle + spread)
        )
        var head = Path()
        head.move(to: tip)
        head.addLine(to: pLeft)
        head.addLine(to: pRight)
        head.closeSubpath()
        return head
    }
}

enum V3CallGraphLayoutEngine {
    static let tier0Ids = ["main_loop"]
    static let tier1Ids = ["steal_and_sell_car"]
    static let tier2Ids = ["steal_car", "set_paynspray_waypoint", "opt_a_toggle_shield", "sell_car_menu"]
    static let tier3Ids = ["qte_lockpick", "k3_hotwire", "switch_seat", "qte_mash_square", "qte_prompt_guard"]
    static let gfIds = ["gf_k2", "gf_k3", "gf_k4", "gf_k5", "gf_k6"]

    // Hard zero-overlap geometry invariants (strictly >= 28pt H-gap and >= 56pt V-gap!)
    static let minHorizontalGap: CGFloat = 32
    static let minVerticalRowGap: CGFloat = 62
    static let minVerticalTierGap: CGFloat = 78
    static let minCardWidth: CGFloat = 186
    static let sidePad: CGFloat = 14
    static let bandInnerPad: CGFloat = 14

    static func adaptiveMaxCols(for availW: CGFloat) -> Int {
        if availW >= 720 { return 4 }
        if availW >= 500 { return 3 }
        return 2
    }

    static func recommendedCardViewportHeight(
        mode: V3CallGraphLayoutMode,
        availWidth: CGFloat,
        snap: V3GraphRuntimeSnapshot
    ) -> CGFloat {
        // Fit-to-view auto-scales cleanly inside a comfortable cockpit viewport; 100% button + drag-pan explores full scale!
        switch mode {
        case .focusActive: return 540
        case .verticalSpine: return 620
        case .adaptiveTiers: return availWidth >= 700 ? 600 : 560
        }
    }

    static func compute(
        mode: V3CallGraphLayoutMode,
        availWidth: CGFloat,
        availHeight: CGFloat,
        snap: V3GraphRuntimeSnapshot
    ) -> V3CallGraphComputedLayout {
        let cleanW = max(320, floor(availWidth))
        let cleanH = max(360, floor(availHeight))
        switch mode {
        case .adaptiveTiers:
            return computeAdaptiveTiers(availW: cleanW, availH: cleanH)
        case .verticalSpine:
            return computeVerticalSpine(availW: cleanW, availH: cleanH)
        case .focusActive:
            return computeFocusActive(availW: cleanW, availH: cleanH, snap: snap)
        }
    }

    /// Splits items into rows of at most `maxCols` columns while balancing row counts (e.g. 5 items at maxCols 4 -> 3 + 2).
    private static func balancedRows(_ ids: [String], maxCols: Int) -> [[String]] {
        let cap = max(1, maxCols)
        guard ids.count > cap else { return ids.isEmpty ? [] : [ids] }
        let numRows = Int(ceil(Double(ids.count) / Double(cap)))
        let baseCount = ids.count / numRows
        let remainder = ids.count % numRows
        var result: [[String]] = []
        var cursor = 0
        for r in 0..<numRows {
            let take = baseCount + (r < remainder ? 1 : 0)
            result.append(Array(ids[cursor..<(cursor + take)]))
            cursor += take
        }
        return result
    }

    private static func bezierPoint(
        t: CGFloat,
        p0: CGPoint,
        c1: CGPoint,
        c2: CGPoint,
        p1: CGPoint
    ) -> CGPoint {
        let u = 1.0 - t
        let w0 = u * u * u
        let w1 = 3.0 * u * u * t
        let w2 = 3.0 * u * t * t
        let w3 = t * t * t
        return CGPoint(
            x: w0 * p0.x + w1 * c1.x + w2 * c2.x + w3 * p1.x,
            y: w0 * p0.y + w1 * c1.y + w2 * c2.y + w3 * p1.y
        )
    }

    private static func estimateBadgeSize(text: String, fontSize: CGFloat = 8.6) -> CGSize {
        var units: CGFloat = 0
        for scalar in text.unicodeScalars {
            units += scalar.value > 0x2E7F ? 1.55 : 0.68
        }
        let w = max(54, min(164, ceil(units * fontSize + 14)))
        let h: CGFloat = 17
        return CGSize(width: w, height: h)
    }

    private static func hasNodeInVerticalBand(
        topY: CGFloat,
        botY: CGFloat,
        ignoreA: String,
        ignoreB: String,
        placements: [String: V3NodeLayoutPlacement]
    ) -> Bool {
        guard botY > topY + 6 else { return false }
        for (id, p) in placements {
            if id == ignoreA || id == ignoreB { continue }
            let r = p.rect
            if r.minY < botY - 4 && r.maxY > topY + 4 {
                return true
            }
        }
        return false
    }

    private static func hasHorizontalBlocker(
        nodeId: String,
        targetX: CGFloat,
        placements: [String: V3NodeLayoutPlacement]
    ) -> Bool {
        guard let a = placements[nodeId] else { return false }
        let ar = a.rect
        let loX = targetX < ar.minX ? targetX : ar.maxX
        let hiX = targetX < ar.minX ? ar.minX : targetX
        for (id, b) in placements where id != nodeId {
            let br = b.rect
            let yOv = min(ar.maxY, br.maxY) - max(ar.minY, br.minY) > -6
            if yOv && br.minX < hiX - 2 && br.maxX > loX + 2 {
                return true
            }
        }
        return false
    }

    private static func findClearHorizontalCorridorY(
        preferredY: CGFloat,
        x1: CGFloat,
        x2: CGFloat,
        ignoreId: String,
        dir: CGFloat,
        placements: [String: V3NodeLayoutPlacement]
    ) -> CGFloat {
        let loX = min(x1, x2) + 2
        let hiX = max(x1, x2) - 2
        var y = preferredY
        for _ in 0..<12 {
            var blocker: CGRect? = nil
            for (id, p) in placements where id != ignoreId {
                let r = p.rect
                if r.minX < hiX && r.maxX > loX && y >= r.minY - 6 && y <= r.maxY + 6 {
                    blocker = r
                    break
                }
            }
            guard let b = blocker else { return y }
            y = dir >= 0 ? (b.maxY + 16) : (b.minY - 16)
        }
        return y
    }

    private static func buildInitialObstacles(
        placements: [String: V3NodeLayoutPlacement],
        bands: [V3SectionBandSpec]
    ) -> [CGRect] {
        var obs: [CGRect] = []
        obs.reserveCapacity(placements.count + bands.count + 24)
        for p in placements.values {
            obs.append(p.rect.insetBy(dx: -6, dy: -6))
        }
        for band in bands {
            // Protect each section band's header title strip
            let headerH: CGFloat = band.isDashedEnvelope ? 24 : 22
            obs.append(CGRect(x: band.rect.minX + 4, y: band.rect.minY, width: min(band.rect.width - 8, 420), height: headerH))
        }
        return obs
    }

    private static func placeBadgeNoOverlap(
        desired: CGPoint,
        size: CGSize,
        obstacles: inout [CGRect],
        stageW: CGFloat,
        stageH: CGFloat,
        maxRadius: CGFloat = 136
    ) -> CGPoint? {
        let minCx = sidePad + size.width * 0.5 + 4
        let maxCx = max(minCx, stageW - sidePad - size.width * 0.5 - 4)
        let minCy = 10 + size.height * 0.5
        let maxCy = max(minCy, stageH - 10 - size.height * 0.5)
        let baseX = min(maxCx, max(minCx, desired.x))
        let baseY = min(maxCy, max(minCy, desired.y))

        let dySteps: [CGFloat] = [0, -12, 12, -22, 22, -34, 34, -46, 46]
        let dxSteps: [CGFloat] = [0, -24, 24, -48, 48, -76, 76, -104, 104, -132, 132]
        var cands: [(dx: CGFloat, dy: CGFloat, dist: CGFloat)] = []
        cands.reserveCapacity(dySteps.count * dxSteps.count)
        for dy in dySteps {
            for dx in dxSteps {
                let d = hypot(dx, dy * 1.25)
                if d <= maxRadius {
                    cands.append((dx, dy, d))
                }
            }
        }
        cands.sort { $0.dist < $1.dist }

        for c in cands {
            let cx = min(maxCx, max(minCx, baseX + c.dx))
            let cy = min(maxCy, max(minCy, baseY + c.dy))
            let rect = CGRect(
                x: cx - size.width * 0.5,
                y: cy - size.height * 0.5,
                width: size.width,
                height: size.height
            )
            var hit = false
            for ob in obstacles where rect.intersects(ob) {
                hit = true
                break
            }
            if !hit {
                obstacles.append(rect.insetBy(dx: -4, dy: -4))
                return CGPoint(x: cx, y: cy)
            }
        }
        return nil
    }

    private static func resolveLoopBadges(
        placements: inout [String: V3NodeLayoutPlacement],
        obstacles: inout [CGRect],
        stageW: CGFloat,
        stageH: CGFloat
    ) {
        let loopSpecById = Dictionary(uniqueKeysWithValues: V3FSMGraphCatalog.nodes.map { ($0.id, $0) })
        for loopId in ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"] {
            guard let p = placements[loopId],
                  case .right(let bulge, let showBadge) = p.loopAnchor,
                  showBadge,
                  let badgeTxt = loopSpecById[loopId]?.loopBadge else { continue }
            let sz = estimateBadgeSize(text: "\(badgeTxt) · #99", fontSize: 8.6)
            let desired = CGPoint(
                x: p.center.x + p.width * 0.5 + bulge + sz.width * 0.5 + 8,
                y: p.center.y
            )
            let pos = placeBadgeNoOverlap(
                desired: desired,
                size: sz,
                obstacles: &obstacles,
                stageW: stageW,
                stageH: stageH,
                maxRadius: 96
            )
            placements[loopId] = V3NodeLayoutPlacement(
                id: p.id,
                center: p.center,
                width: p.width,
                height: p.height,
                scale: p.scale,
                isCompactIdle: p.isCompactIdle,
                loopAnchor: p.loopAnchor,
                loopBadgePos: pos,
                loopBadgeSize: sz
            )
        }
    }

    // MARK: Mode 1 — 📐 Adaptive Tiers (Non-Overlapping 2–4 Column Balanced Hierarchy with Expanding Canvas)

    private static func computeAdaptiveTiers(
        availW: CGFloat,
        availH: CGFloat
    ) -> V3CallGraphComputedLayout {
        let maxCols = adaptiveMaxCols(for: availW)
        let colGap: CGFloat = minHorizontalGap // 32pt (>= 28pt)
        let subRowGap: CGFloat = minVerticalRowGap // 62pt (>= 56pt)
        let bandHeaderH: CGFloat = 24
        let bandPadBottom: CGFloat = 14
        let interBandGap: CGFloat = 34 // card-to-card across bands = 14 + 34 + 24 = 72pt (>= 56pt!)

        let leftGutter: CGFloat = 112
        let rightGutter: CGFloat = 158
        let chromeW = (sidePad + bandInnerPad) * 2 + leftGutter + rightGutter
        let requiredW = chromeW + CGFloat(maxCols) * minCardWidth + CGFloat(maxCols - 1) * colGap
        let stageW = max(availW, ceil(requiredW))
        let usableBandW = stageW - sidePad * 2
        let nodesLeftBound = sidePad + bandInnerPad + leftGutter
        let nodesRightBound = stageW - sidePad - bandInnerPad - rightGutter
        let nodesRegionW = max(minCardWidth, nodesRightBound - nodesLeftBound)
        let nodesCenterX = (nodesLeftBound + nodesRightBound) * 0.5

        let rowsT2 = balancedRows(tier2Ids, maxCols: maxCols)
        let rowsT3 = balancedRows(tier3Ids, maxCols: maxCols)
        let gfMinW: CGFloat = 172
        let gfCols = max(2, min(5, Int(floor((nodesRegionW + colGap) / (gfMinW + colGap)))))
        let rowsGF = balancedRows(gfIds, maxCols: gfCols)

        let hT0: CGFloat = 52
        let hT1: CGFloat = 52
        let hT2: CGFloat = 54
        let hT3: CGFloat = 52
        let hGF: CGFloat = 46

        var placements: [String: V3NodeLayoutPlacement] = [:]
        var bands: [V3SectionBandSpec] = []

        func layoutBand(
            id: String,
            title: String,
            accentRole: String,
            isDashed: Bool,
            topY: CGFloat,
            rows: [[String]],
            cardH: CGFloat,
            minW: CGFloat,
            maxCardW: CGFloat
        ) -> CGFloat {
            let maxRowCols = max(1, rows.map(\.count).max() ?? 1)
            let rawCardW = floor((nodesRegionW - CGFloat(maxRowCols - 1) * colGap) / CGFloat(maxRowCols))
            let cardW = min(maxCardW, max(minW, rawCardW))
            let headerH = bandHeaderH + (isDashed ? 4 : 0)
            let totalBandH = headerH
                + CGFloat(rows.count) * cardH
                + CGFloat(max(0, rows.count - 1)) * subRowGap
                + (isDashed ? 16 : bandPadBottom)

            let bandRect = CGRect(x: sidePad, y: topY, width: usableBandW, height: totalBandH)
            bands.append(
                V3SectionBandSpec(
                    id: id,
                    rect: bandRect,
                    title: title,
                    accentRole: accentRole,
                    isDashedEnvelope: isDashed
                )
            )

            for (rIdx, row) in rows.enumerated() {
                let rowTotalW = CGFloat(row.count) * cardW + CGFloat(max(0, row.count - 1)) * colGap
                let startX = nodesCenterX - rowTotalW * 0.5
                let cy = topY + headerH + CGFloat(rIdx) * (cardH + subRowGap) + cardH * 0.5
                for (cIdx, nodeId) in row.enumerated() {
                    let cx = startX + CGFloat(cIdx) * (cardW + colGap) + cardW * 0.5
                    let loopAnchor: V3LoopArcAnchor
                    if nodeId == "main_loop" || nodeId == "steal_and_sell_car" {
                        loopAnchor = .right(bulge: 26, showBadge: true)
                    } else if nodeId == "opt_a_toggle_shield" {
                        loopAnchor = .topRight
                    } else {
                        loopAnchor = .none
                    }
                    placements[nodeId] = V3NodeLayoutPlacement(
                        id: nodeId,
                        center: CGPoint(x: cx, y: cy),
                        width: cardW,
                        height: cardH,
                        scale: 1.0,
                        isCompactIdle: false,
                        loopAnchor: loopAnchor,
                        loopBadgePos: nil,
                        loopBadgeSize: .zero
                    )
                }
            }
            return topY + totalBandH
        }

        var yCursor: CGFloat = 14
        yCursor = layoutBand(
            id: "tier0",
            title: "TIER 0 · 外層常駐大迴圈 (Outer Loop)",
            accentRole: "yellow",
            isDashed: false,
            topY: yCursor,
            rows: [tier0Ids],
            cardH: hT0,
            minW: 224,
            maxCardW: 268
        )
        yCursor += interBandGap

        yCursor = layoutBand(
            id: "tier1",
            title: "TIER 1 · 4階段任務主鏈 (Mission Orchestrator)",
            accentRole: "cyan",
            isDashed: false,
            topY: yCursor,
            rows: [tier1Ids],
            cardH: hT1,
            minW: 238,
            maxCardW: 280
        )
        yCursor += interBandGap

        yCursor = layoutBand(
            id: "tier2",
            title: "TIER 2 · 領域技能 Domain SFs (\(maxCols) 欄平衡階層)",
            accentRole: "mint",
            isDashed: false,
            topY: yCursor,
            rows: rowsT2,
            cardH: hT2,
            minW: minCardWidth,
            maxCardW: 236
        )
        yCursor += interBandGap

        yCursor = layoutBand(
            id: "tier3",
            title: "TIER 3 · 原子技能 Atomic SFs",
            accentRole: "teal",
            isDashed: false,
            topY: yCursor,
            rows: rowsT3,
            cardH: hT3,
            minW: minCardWidth,
            maxCardW: 220
        )
        yCursor += interBandGap

        let finalY = layoutBand(
            id: "slot1_gf",
            title: "🛡️ Slot 1 · 60Hz 唯讀安全護欄包絡 (GF K2–K6 強制過濾 DualSense 輸出)",
            accentRole: "purple",
            isDashed: true,
            topY: yCursor,
            rows: rowsGF,
            cardH: hGF,
            minW: gfMinW,
            maxCardW: 214
        )
        let stageH = max(finalY + 18, availH)

        var obstacles = buildInitialObstacles(placements: placements, bands: bands)
        resolveLoopBadges(placements: &placements, obstacles: &obstacles, stageW: stageW, stageH: stageH)

        let computedEdges = buildRoutingEdges(
            edges: V3FSMGraphCatalog.pairedEdges,
            placements: placements,
            nodesLeftBound: nodesLeftBound,
            nodesRightBound: nodesRightBound,
            stageW: stageW,
            stageH: stageH,
            obstacles: &obstacles
        )

        let k3Fb = buildGutterK3Feedback(
            placements: placements,
            nodesRightBound: nodesRightBound,
            stageW: stageW,
            stageH: stageH,
            obstacles: &obstacles
        )

        let qW = Int((stageW / 8.0).rounded())
        let qH = Int((stageH / 8.0).rounded())
        let sig = "adaptive:\(maxCols):\(qW)x\(qH)"

        return V3CallGraphComputedLayout(
            mode: .adaptiveTiers,
            stageWidth: stageW,
            stageHeight: stageH,
            maxCols: maxCols,
            layoutSignature: sig,
            sectionBands: bands,
            nodePlacements: placements,
            edges: computedEdges,
            spineGuides: [],
            k3Feedback: k3Fb
        )
    }

    // MARK: Mode 2 — 🧬 Vertical Mission Spine (Left Spine + Spacious Horizontal Atomic Branch Corridor)

    private static func computeVerticalSpine(
        availW: CGFloat,
        availH: CGFloat
    ) -> V3CallGraphComputedLayout {
        let leftGutter: CGFloat = 134
        let rightGutter: CGFloat = 166
        let spineW: CGFloat = 224
        let branchGap: CGFloat = 196
        let atomicW: CGFloat = 204
        let chromeW = (sidePad + bandInnerPad) * 2 + leftGutter + rightGutter
        let requiredW = chromeW + spineW + branchGap + atomicW
        let stageW = max(availW, ceil(requiredW))
        let usableBandW = stageW - sidePad * 2
        let nodesLeftBound = sidePad + bandInnerPad + leftGutter
        let nodesRightBound = stageW - sidePad - bandInnerPad - rightGutter
        let nodesRegionW = max(spineW + branchGap + atomicW, nodesRightBound - nodesLeftBound)
        let nodesCenterX = (nodesLeftBound + nodesRightBound) * 0.5

        let pairW = spineW + branchGap + atomicW
        let spineLeftX = nodesCenterX - pairW * 0.5
        let spineX = spineLeftX + spineW * 0.5
        let atomicX = spineLeftX + spineW + branchGap + atomicW * 0.5

        let colGap: CGFloat = minHorizontalGap // 32pt
        let gfMinW: CGFloat = 172
        let gfMaxCols = max(2, min(5, Int(floor((nodesRegionW + colGap) / (gfMinW + colGap)))))
        let rowsGF = balancedRows(gfIds, maxCols: gfMaxCols)

        let spineCardH: CGFloat = 52
        let atomicCardH: CGFloat = 48
        let atomicRowGap: CGFloat = 60 // strictly >= 56pt!
        let stageGap: CGFloat = 68     // strictly >= 56pt!
        let gfCardH: CGFloat = 46
        let gfRowGap: CGFloat = 62     // strictly >= 56pt!

        let stealBranchH = 3 * atomicCardH + 2 * atomicRowGap
        let corridorBranchH = 2 * atomicCardH + 1 * atomicRowGap

        var placements: [String: V3NodeLayoutPlacement] = [:]
        var bands: [V3SectionBandSpec] = []

        let spineBandTop: CGFloat = 14
        let spineTopHeaderH: CGFloat = 30
        var y = spineBandTop + spineTopHeaderH

        // 0. main_loop
        placements["main_loop"] = V3NodeLayoutPlacement(
            id: "main_loop",
            center: CGPoint(x: spineX, y: y + spineCardH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .right(bulge: 26, showBadge: true),
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += spineCardH + stageGap

        // 1. steal_and_sell_car
        placements["steal_and_sell_car"] = V3NodeLayoutPlacement(
            id: "steal_and_sell_car",
            center: CGPoint(x: spineX, y: y + spineCardH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .right(bulge: 26, showBadge: true),
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += spineCardH + stageGap

        // 2. steal_car + [qte_lockpick, k3_hotwire, qte_mash_square]
        let stealBandTop = y
        let stealAtomicIds = ["qte_lockpick", "k3_hotwire", "qte_mash_square"]
        for (idx, aid) in stealAtomicIds.enumerated() {
            let ay = stealBandTop + CGFloat(idx) * (atomicCardH + atomicRowGap) + atomicCardH * 0.5
            placements[aid] = V3NodeLayoutPlacement(
                id: aid,
                center: CGPoint(x: atomicX, y: ay),
                width: atomicW,
                height: atomicCardH,
                scale: 1.0,
                isCompactIdle: false,
                loopAnchor: .none,
                loopBadgePos: nil,
                loopBadgeSize: .zero
            )
        }
        placements["steal_car"] = V3NodeLayoutPlacement(
            id: "steal_car",
            center: CGPoint(x: spineX, y: stealBandTop + stealBranchH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .none,
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += stealBranchH + stageGap

        // 3. set_paynspray_waypoint
        placements["set_paynspray_waypoint"] = V3NodeLayoutPlacement(
            id: "set_paynspray_waypoint",
            center: CGPoint(x: spineX, y: y + spineCardH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .none,
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += spineCardH + stageGap

        // 4. opt_a_toggle_shield + [switch_seat, qte_prompt_guard]
        let corridorBandTop = y
        let corridorAtomicIds = ["switch_seat", "qte_prompt_guard"]
        for (idx, aid) in corridorAtomicIds.enumerated() {
            let ay = corridorBandTop + CGFloat(idx) * (atomicCardH + atomicRowGap) + atomicCardH * 0.5
            placements[aid] = V3NodeLayoutPlacement(
                id: aid,
                center: CGPoint(x: atomicX, y: ay),
                width: atomicW,
                height: atomicCardH,
                scale: 1.0,
                isCompactIdle: false,
                loopAnchor: .none,
                loopBadgePos: nil,
                loopBadgeSize: .zero
            )
        }
        placements["opt_a_toggle_shield"] = V3NodeLayoutPlacement(
            id: "opt_a_toggle_shield",
            center: CGPoint(x: spineX, y: corridorBandTop + corridorBranchH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .topRight,
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += corridorBranchH + stageGap

        // 5. sell_car_menu
        placements["sell_car_menu"] = V3NodeLayoutPlacement(
            id: "sell_car_menu",
            center: CGPoint(x: spineX, y: y + spineCardH * 0.5),
            width: spineW,
            height: spineCardH,
            scale: 1.0,
            isCompactIdle: false,
            loopAnchor: .none,
            loopBadgePos: nil,
            loopBadgeSize: .zero
        )
        y += spineCardH + 18

        let spineBandRect = CGRect(x: sidePad, y: spineBandTop, width: usableBandW, height: y - spineBandTop)
        bands.append(
            V3SectionBandSpec(
                id: "vertical_spine_stage",
                rect: spineBandRect,
                title: "🧬 左側縱向任務脊柱 (Top→Bottom) · 右側橫向展開原子子技能 (CALL ──► / ◄── RETURN)",
                accentRole: "cyan",
                isDashedEnvelope: false
            )
        )

        // 6. Slot 1 GF Envelope Footer
        let gfTop = y + 32 // card-to-card >= 18 + 32 + 28 = 78pt (>= 56pt!)
        let gfHeaderH: CGFloat = 28
        let gfBandH = gfHeaderH + CGFloat(rowsGF.count) * gfCardH + CGFloat(max(0, rowsGF.count - 1)) * gfRowGap + 16
        let gfBandRect = CGRect(x: sidePad, y: gfTop, width: usableBandW, height: gfBandH)
        bands.append(
            V3SectionBandSpec(
                id: "slot1_gf",
                rect: gfBandRect,
                title: "🛡️ Slot 1 · 60Hz 唯讀安全護欄包絡 (GF K2–K6)",
                accentRole: "purple",
                isDashedEnvelope: true
            )
        )

        let gfMaxRowCols = max(1, rowsGF.map(\.count).max() ?? 1)
        let gfCardW = min(206, max(gfMinW, floor((nodesRegionW - CGFloat(gfMaxRowCols - 1) * colGap) / CGFloat(gfMaxRowCols))))
        for (rIdx, row) in rowsGF.enumerated() {
            let rowTotalW = CGFloat(row.count) * gfCardW + CGFloat(max(0, row.count - 1)) * colGap
            let startX = nodesCenterX - rowTotalW * 0.5
            let cy = gfTop + gfHeaderH + CGFloat(rIdx) * (gfCardH + gfRowGap) + gfCardH * 0.5
            for (cIdx, gid) in row.enumerated() {
                let cx = startX + CGFloat(cIdx) * (gfCardW + colGap) + gfCardW * 0.5
                placements[gid] = V3NodeLayoutPlacement(
                    id: gid,
                    center: CGPoint(x: cx, y: cy),
                    width: gfCardW,
                    height: gfCardH,
                    scale: 1.0,
                    isCompactIdle: false,
                    loopAnchor: .none,
                    loopBadgePos: nil,
                    loopBadgeSize: .zero
                )
            }
        }

        let stageH = max(gfBandRect.maxY + 18, availH)

        // Sequential Spine Progression Guides down `spineX`
        var spineGuides: [V3SpineStageGuide] = []
        let spineOrder: [(from: String, to: String, tag: String)] = [
            ("steal_car", "set_paynspray_waypoint", "① 偷車完成 ↓ ② 導航"),
            ("set_paynspray_waypoint", "opt_a_toggle_shield", "② GPS標記 ↓ ③ 走廊護盾"),
            ("opt_a_toggle_shield", "sell_car_menu", "③ 抵達店門 ↓ ④ 賣車")
        ]
        for item in spineOrder {
            if let a = placements[item.from], let b = placements[item.to] {
                spineGuides.append(
                    V3SpineStageGuide(
                        id: "\(item.from)->\(item.to)",
                        start: CGPoint(x: spineX, y: a.rect.maxY + 2),
                        end: CGPoint(x: spineX, y: b.rect.minY - 3),
                        label: item.tag
                    )
                )
            }
        }

        var obstacles = buildInitialObstacles(placements: placements, bands: bands)
        resolveLoopBadges(placements: &placements, obstacles: &obstacles, stageW: stageW, stageH: stageH)

        // Build non-crossing Spine + Left-Rail + Horizontal Right-Branch Edges with AABB badge solver!
        let missionStagesOrder = ["steal_car", "set_paynspray_waypoint", "opt_a_toggle_shield", "sell_car_menu"]
        var computedEdges: [V3ComputedEdge] = []

        for edge in V3FSMGraphCatalog.pairedEdges {
            guard let fromP = placements[edge.caller],
                  let toP = placements[edge.callee] else { continue }

            let callText = "CALL▸\(edge.callLabel)"
            let retText = "↩ \(edge.defaultReturnTag)"
            let callSz = estimateBadgeSize(text: callText, fontSize: 8.8)
            let retSz = estimateBadgeSize(text: retText, fontSize: 8.5)

            if edge.caller == "main_loop" && edge.callee == "steal_and_sell_car" {
                let cStart = CGPoint(x: fromP.center.x - 14, y: fromP.rect.maxY + 1)
                let cEnd = CGPoint(x: toP.center.x - 14, y: toP.rect.minY - 2)
                let dy = max(24, cEnd.y - cStart.y)
                let cc1 = CGPoint(x: cStart.x, y: cStart.y + dy * 0.42)
                let cc2 = CGPoint(x: cEnd.x, y: cEnd.y - dy * 0.42)

                let rStart = CGPoint(x: toP.center.x + 14, y: toP.rect.minY - 2)
                let rEnd = CGPoint(x: fromP.center.x + 14, y: fromP.rect.maxY + 2)
                let rc1 = CGPoint(x: rStart.x + 18, y: rStart.y - dy * 0.42)
                let rc2 = CGPoint(x: rEnd.x + 18, y: rEnd.y + dy * 0.42)

                let cBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: cStart.x - callSz.width * 0.5 - 10, y: cStart.y + dy * 0.34),
                    size: callSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )
                let rBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: rStart.x + retSz.width * 0.5 + 18, y: cStart.y + dy * 0.66),
                    size: retSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )

                computedEdges.append(
                    V3ComputedEdge(
                        id: edge.id,
                        caller: edge.caller,
                        callee: edge.callee,
                        callLabel: edge.callLabel,
                        defaultReturnTag: edge.defaultReturnTag,
                        isOptionalAtomicLink: edge.isOptionalAtomicLink,
                        callStart: cStart,
                        callCtrl1: cc1,
                        callCtrl2: cc2,
                        callEnd: cEnd,
                        callPoints: [],
                        callBadgePos: cBadge,
                        callBadgeSize: callSz,
                        showReturn: true,
                        retStart: rStart,
                        retCtrl1: rc1,
                        retCtrl2: rc2,
                        retEnd: rEnd,
                        retPoints: [],
                        retBadgePos: rBadge,
                        retBadgeSize: retSz
                    )
                )
            } else if edge.caller == "steal_and_sell_car",
                      let stageIdx = missionStagesOrder.firstIndex(of: edge.callee) {
                // Concentric Orthogonal Left-Gutter Dispatch & Return Rails (0% card crossing!)
                let railX = max(sidePad + 14, spineLeftX - 24 - CGFloat(stageIdx) * 16)
                let retRailX = max(sidePad + 8, railX - 6)
                let depY = fromP.rect.minY + 12 + CGFloat(stageIdx) * 9
                let arrCallY = toP.rect.minY + 16
                let arrRetY = toP.rect.maxY - 14

                let callPts = [
                    CGPoint(x: fromP.rect.minX - 1, y: depY),
                    CGPoint(x: railX, y: depY),
                    CGPoint(x: railX, y: arrCallY),
                    CGPoint(x: toP.rect.minX - 2, y: arrCallY)
                ]
                let retPts = [
                    CGPoint(x: toP.rect.minX - 2, y: arrRetY),
                    CGPoint(x: retRailX, y: arrRetY),
                    CGPoint(x: retRailX, y: depY + 4),
                    CGPoint(x: fromP.rect.minX - 1, y: depY + 4)
                ]

                let cBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: max(sidePad + callSz.width * 0.5 + 4, spineLeftX - callSz.width * 0.5 - 12), y: toP.rect.minY - 14),
                    size: callSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )
                let rBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: max(sidePad + retSz.width * 0.5 + 4, spineLeftX - retSz.width * 0.5 - 12), y: toP.rect.maxY + 14),
                    size: retSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )

                computedEdges.append(
                    V3ComputedEdge(
                        id: edge.id,
                        caller: edge.caller,
                        callee: edge.callee,
                        callLabel: edge.callLabel,
                        defaultReturnTag: edge.defaultReturnTag,
                        isOptionalAtomicLink: edge.isOptionalAtomicLink,
                        callStart: callPts.first!,
                        callCtrl1: callPts[1],
                        callCtrl2: callPts[2],
                        callEnd: callPts.last!,
                        callPoints: callPts,
                        callBadgePos: cBadge,
                        callBadgeSize: callSz,
                        showReturn: true,
                        retStart: retPts.first!,
                        retCtrl1: retPts[1],
                        retCtrl2: retPts[2],
                        retEnd: retPts.last!,
                        retPoints: retPts,
                        retBadgePos: rBadge,
                        retBadgeSize: retSz
                    )
                )
            } else {
                // Spacious Horizontal Right-Branching Domain Caller ──► Atomic Callee
                let siblings: [String] = (edge.caller == "steal_car") ? stealAtomicIds : corridorAtomicIds
                let slotIdx = siblings.firstIndex(of: edge.callee) ?? 0
                let slotCenterOffset = (CGFloat(slotIdx) - CGFloat(siblings.count - 1) * 0.5) * 14.0

                let callerRight = fromP.rect.maxX
                let calleeLeft = toP.rect.minX
                let dx = max(80, calleeLeft - callerRight)

                let cStart = CGPoint(x: callerRight + 2, y: fromP.center.y + slotCenterOffset - 6)
                let cEnd = CGPoint(x: calleeLeft - 2, y: toP.center.y - 8)
                let cc1 = CGPoint(x: cStart.x + dx * 0.45, y: cStart.y)
                let cc2 = CGPoint(x: cEnd.x - dx * 0.45, y: cEnd.y)

                let rStart = CGPoint(x: calleeLeft - 2, y: toP.center.y + 8)
                let rEnd = CGPoint(x: callerRight + 2, y: fromP.center.y + slotCenterOffset + 6)
                let rc1 = CGPoint(x: rStart.x - dx * 0.45, y: rStart.y + 4)
                let rc2 = CGPoint(x: rEnd.x + dx * 0.45, y: rEnd.y + 4)

                let callMid = bezierPoint(t: 0.50, p0: cStart, c1: cc1, c2: cc2, p1: cEnd)
                let retMid = bezierPoint(t: 0.50, p0: rStart, c1: rc1, c2: rc2, p1: rEnd)

                let cBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: callMid.x, y: callMid.y - 12),
                    size: callSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )
                let showRet = !edge.isOptionalAtomicLink
                let rBadge = showRet ? placeBadgeNoOverlap(
                    desired: CGPoint(x: retMid.x, y: retMid.y + 13),
                    size: retSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                ) : nil

                computedEdges.append(
                    V3ComputedEdge(
                        id: edge.id,
                        caller: edge.caller,
                        callee: edge.callee,
                        callLabel: edge.callLabel,
                        defaultReturnTag: edge.defaultReturnTag,
                        isOptionalAtomicLink: edge.isOptionalAtomicLink,
                        callStart: cStart,
                        callCtrl1: cc1,
                        callCtrl2: cc2,
                        callEnd: cEnd,
                        callPoints: [],
                        callBadgePos: cBadge,
                        callBadgeSize: callSz,
                        showReturn: showRet,
                        retStart: rStart,
                        retCtrl1: rc1,
                        retCtrl2: rc2,
                        retEnd: rEnd,
                        retPoints: [],
                        retBadgePos: rBadge,
                        retBadgeSize: retSz
                    )
                )
            }
        }

        let k3Fb = buildGutterK3Feedback(
            placements: placements,
            nodesRightBound: nodesRightBound,
            stageW: stageW,
            stageH: stageH,
            obstacles: &obstacles
        )

        let qW = Int((stageW / 8.0).rounded())
        let qH = Int((stageH / 8.0).rounded())
        let sig = "spine:\(gfMaxCols):\(qW)x\(qH)"

        return V3CallGraphComputedLayout(
            mode: .verticalSpine,
            stageWidth: stageW,
            stageHeight: stageH,
            maxCols: 2,
            layoutSignature: sig,
            sectionBands: bands,
            nodePlacements: placements,
            edges: computedEdges,
            spineGuides: spineGuides,
            k3Feedback: k3Fb
        )
    }

    // MARK: Mode 3 — 🎯 Focus Active Stack (Centers Running Stack + Direct Callees, Non-Overlapping Idle Shelf & GF Strip)

    private static func computeFocusActive(
        availW: CGFloat,
        availH: CGFloat,
        snap: V3GraphRuntimeSnapshot
    ) -> V3CallGraphComputedLayout {
        let knownSFSet = Set(tier0Ids + tier1Ids + tier2Ids + tier3Ids)

        var stackIds: [String] = []
        for rawId in snap.activeStackCanonical {
            let cid = V3FSMGraphCatalog.canonicalNodeId(rawId)
            if knownSFSet.contains(cid), !stackIds.contains(cid) {
                stackIds.append(cid)
            }
        }
        if stackIds.isEmpty {
            let entryCanon = V3FSMGraphCatalog.canonicalNodeId(
                snap.entrySkill.isEmpty ? "main_loop" : snap.entrySkill
            )
            stackIds.append(knownSFSet.contains(entryCanon) ? entryCanon : "main_loop")
            if stackIds == ["main_loop"] {
                stackIds.append("steal_and_sell_car")
            }
        }

        let activeLeaf = stackIds.last ?? "main_loop"
        let stackSet = Set(stackIds)

        var subFocusIds: [String] = []
        for edge in V3FSMGraphCatalog.pairedEdges where edge.caller == activeLeaf {
            if knownSFSet.contains(edge.callee), !stackSet.contains(edge.callee), !subFocusIds.contains(edge.callee) {
                subFocusIds.append(edge.callee)
            }
        }
        for ev in snap.recentTransitions.suffix(5) where ev.type.contains("ret") {
            let fId = V3FSMGraphCatalog.canonicalNodeId(ev.from)
            let tId = V3FSMGraphCatalog.canonicalNodeId(ev.to)
            if stackSet.contains(tId), knownSFSet.contains(fId), !stackSet.contains(fId), !subFocusIds.contains(fId) {
                subFocusIds.append(fId)
            } else if stackSet.contains(fId), knownSFSet.contains(tId), !stackSet.contains(tId), !subFocusIds.contains(tId) {
                subFocusIds.append(tId)
            }
        }

        let focusSet = stackSet.union(subFocusIds)
        let allSFOrdered = tier0Ids + tier1Ids + tier2Ids + tier3Ids
        let foldedIdleIds = allSFOrdered.filter { !focusSet.contains($0) }

        let colGap: CGFloat = minHorizontalGap // 32pt
        let subRowGap: CGFloat = minVerticalRowGap // 62pt
        let stackStepGap: CGFloat = 72 // >= 56pt
        let leftGutter: CGFloat = 104
        let rightGutter: CGFloat = 156

        let maxCols = adaptiveMaxCols(for: availW)
        let chromeW = (sidePad + bandInnerPad) * 2 + leftGutter + rightGutter
        let requiredW = chromeW + CGFloat(maxCols) * minCardWidth + CGFloat(maxCols - 1) * colGap
        let stageW = max(availW, ceil(requiredW))
        let usableBandW = stageW - sidePad * 2
        let nodesLeftBound = sidePad + bandInnerPad + leftGutter
        let nodesRightBound = stageW - sidePad - bandInnerPad - rightGutter
        let nodesRegionW = max(minCardWidth, nodesRightBound - nodesLeftBound)
        let nodesCenterX = (nodesLeftBound + nodesRightBound) * 0.5

        let subRows = balancedRows(subFocusIds, maxCols: maxCols)
        let idleMinW: CGFloat = 164
        let idleMaxCols = max(2, min(4, Int(floor((nodesRegionW + colGap) / (idleMinW + colGap)))))
        let idleRows = balancedRows(foldedIdleIds, maxCols: idleMaxCols)
        let gfMinW: CGFloat = 172
        let gfMaxCols = max(2, min(5, Int(floor((nodesRegionW + colGap) / (gfMinW + colGap)))))
        let gfRows = balancedRows(gfIds, maxCols: gfMaxCols)

        let stackCardH: CGFloat = 54
        let leafCardH: CGFloat = 58
        let subCardH: CGFloat = 50
        let idlePillH: CGFloat = 34
        let gfCardH: CGFloat = 44

        var placements: [String: V3NodeLayoutPlacement] = [:]
        var bands: [V3SectionBandSpec] = []

        // 1. Spotlight Band
        let spotTop: CGFloat = 14
        var yCursor = spotTop + 30

        for (idx, sid) in stackIds.enumerated() {
            let isLeaf = (idx == stackIds.count - 1)
            let cW = min(isLeaf ? 286 : 262, max(210, nodesRegionW - 24))
            let cH = isLeaf ? leafCardH : stackCardH
            let cy = yCursor + cH * 0.5
            let loopAnchor: V3LoopArcAnchor
            if sid == "main_loop" || sid == "steal_and_sell_car" {
                loopAnchor = .right(bulge: 26, showBadge: true)
            } else if sid == "opt_a_toggle_shield" {
                loopAnchor = .right(bulge: 24, showBadge: true)
            } else {
                loopAnchor = .none
            }
            placements[sid] = V3NodeLayoutPlacement(
                id: sid,
                center: CGPoint(x: nodesCenterX, y: cy),
                width: cW,
                height: cH,
                scale: isLeaf ? 1.04 : 1.0,
                isCompactIdle: false,
                loopAnchor: loopAnchor,
                loopBadgePos: nil,
                loopBadgeSize: .zero
            )
            yCursor += cH + (idx < stackIds.count - 1 ? stackStepGap : 0)
        }

        if !subRows.isEmpty {
            yCursor += 74 // strictly >= 56pt gap between active leaf and direct callees!
            let maxRowCols = max(1, subRows.map(\.count).max() ?? 1)
            let subCardW = min(224, max(minCardWidth, floor((nodesRegionW - CGFloat(maxRowCols - 1) * colGap) / CGFloat(maxRowCols))))
            for (rIdx, row) in subRows.enumerated() {
                let rowW = CGFloat(row.count) * subCardW + CGFloat(max(0, row.count - 1)) * colGap
                let startX = nodesCenterX - rowW * 0.5
                let cy = yCursor + CGFloat(rIdx) * (subCardH + subRowGap) + subCardH * 0.5
                for (cIdx, subId) in row.enumerated() {
                    let cx = startX + CGFloat(cIdx) * (subCardW + colGap) + subCardW * 0.5
                    placements[subId] = V3NodeLayoutPlacement(
                        id: subId,
                        center: CGPoint(x: cx, y: cy),
                        width: subCardW,
                        height: subCardH,
                        scale: 1.0,
                        isCompactIdle: false,
                        loopAnchor: subId == "opt_a_toggle_shield" ? .topRight : .none,
                        loopBadgePos: nil,
                        loopBadgeSize: .zero
                    )
                }
            }
            yCursor += CGFloat(subRows.count) * subCardH + CGFloat(max(0, subRows.count - 1)) * subRowGap
        }

        let spotRect = CGRect(x: sidePad, y: spotTop, width: usableBandW, height: (yCursor + 18) - spotTop)
        bands.append(
            V3SectionBandSpec(
                id: "focus_spotlight",
                rect: spotRect,
                title: snap.active
                    ? "🎯 聚焦執行中堆疊 (60Hz Live Focus · 深度 \(stackIds.count) · 直接子技能 \(subFocusIds.count))"
                    : "🎯 聚焦預覽模式 (待命 · 啟動 AI 後自動放大即時 activeCallStack)",
                accentRole: "mint",
                isDashedEnvelope: false
            )
        )

        var nextBandTop = spotRect.maxY + 26 // card-to-card >= 18 + 26 + 26 = 70pt (>= 56pt!)

        // 2. Folded Idle SFs Shelf
        if !idleRows.isEmpty {
            let idleHeaderH: CGFloat = 26
            let idleRowGap: CGFloat = 60 // strictly >= 56pt!
            let idleBandH = idleHeaderH + CGFloat(idleRows.count) * idlePillH + CGFloat(max(0, idleRows.count - 1)) * idleRowGap + 14
            let idleRect = CGRect(x: sidePad, y: nextBandTop, width: usableBandW, height: idleBandH)
            bands.append(
                V3SectionBandSpec(
                    id: "folded_idle_sfs",
                    rect: idleRect,
                    title: "📦 待命摺疊技能 (\(foldedIdleIds.count) 個閒置 SF · 點擊仍可檢視/熱調參數)",
                    accentRole: "gray",
                    isDashedEnvelope: false
                )
            )
            let maxIdleCols = max(1, idleRows.map(\.count).max() ?? 1)
            let pillW = min(204, max(idleMinW, floor((nodesRegionW - CGFloat(maxIdleCols - 1) * colGap) / CGFloat(maxIdleCols))))
            for (rIdx, row) in idleRows.enumerated() {
                let rowW = CGFloat(row.count) * pillW + CGFloat(max(0, row.count - 1)) * colGap
                let startX = nodesCenterX - rowW * 0.5
                let cy = nextBandTop + idleHeaderH + CGFloat(rIdx) * (idlePillH + idleRowGap) + idlePillH * 0.5
                for (cIdx, idleId) in row.enumerated() {
                    let cx = startX + CGFloat(cIdx) * (pillW + colGap) + pillW * 0.5
                    placements[idleId] = V3NodeLayoutPlacement(
                        id: idleId,
                        center: CGPoint(x: cx, y: cy),
                        width: pillW,
                        height: idlePillH,
                        scale: 0.94,
                        isCompactIdle: true,
                        loopAnchor: .none,
                        loopBadgePos: nil,
                        loopBadgeSize: .zero
                    )
                }
            }
            nextBandTop = idleRect.maxY + 26
        }

        // 3. Slot 1 GF Guard Strip
        let gfHeaderH: CGFloat = 28
        let gfBandH = gfHeaderH + CGFloat(gfRows.count) * gfCardH + CGFloat(max(0, gfRows.count - 1)) * subRowGap + 16
        let gfRect = CGRect(x: sidePad, y: nextBandTop, width: usableBandW, height: gfBandH)
        bands.append(
            V3SectionBandSpec(
                id: "slot1_gf",
                rect: gfRect,
                title: "🛡️ Slot 1 · 60Hz 唯讀安全護欄 (GF K2–K6)",
                accentRole: "purple",
                isDashedEnvelope: true
            )
        )
        let maxGfCols = max(1, gfRows.map(\.count).max() ?? 1)
        let gfW = min(204, max(gfMinW, floor((nodesRegionW - CGFloat(maxGfCols - 1) * colGap) / CGFloat(maxGfCols))))
        for (rIdx, row) in gfRows.enumerated() {
            let rowW = CGFloat(row.count) * gfW + CGFloat(max(0, row.count - 1)) * colGap
            let startX = nodesCenterX - rowW * 0.5
            let cy = nextBandTop + gfHeaderH + CGFloat(rIdx) * (gfCardH + subRowGap) + gfCardH * 0.5
            for (cIdx, gid) in row.enumerated() {
                let cx = startX + CGFloat(cIdx) * (gfW + colGap) + gfW * 0.5
                placements[gid] = V3NodeLayoutPlacement(
                    id: gid,
                    center: CGPoint(x: cx, y: cy),
                    width: gfW,
                    height: gfCardH,
                    scale: 0.96,
                    isCompactIdle: false,
                    loopAnchor: .none,
                    loopBadgePos: nil,
                    loopBadgeSize: .zero
                )
            }
        }

        let stageH = max(gfRect.maxY + 18, availH)
        var obstacles = buildInitialObstacles(placements: placements, bands: bands)
        resolveLoopBadges(placements: &placements, obstacles: &obstacles, stageW: stageW, stageH: stageH)

        let focusEdges = V3FSMGraphCatalog.pairedEdges.filter {
            focusSet.contains($0.caller) && focusSet.contains($0.callee)
        }
        let computedEdges = buildRoutingEdges(
            edges: focusEdges,
            placements: placements,
            nodesLeftBound: nodesLeftBound,
            nodesRightBound: nodesRightBound,
            stageW: stageW,
            stageH: stageH,
            obstacles: &obstacles
        )

        let k3Fb: V3K3FeedbackGeometry? = (focusSet.contains("k3_hotwire") || snap.k3FlagActive)
            ? buildGutterK3Feedback(
                placements: placements,
                nodesRightBound: nodesRightBound,
                stageW: stageW,
                stageH: stageH,
                obstacles: &obstacles
            )
            : nil

        let qW = Int((stageW / 8.0).rounded())
        let qH = Int((stageH / 8.0).rounded())
        let focusKey = stackIds.joined(separator: ">") + "|" + subFocusIds.joined(separator: ",")
        let sig = "focus:\(focusKey):\(qW)x\(qH)"

        return V3CallGraphComputedLayout(
            mode: .focusActive,
            stageWidth: stageW,
            stageHeight: stageH,
            maxCols: maxCols,
            layoutSignature: sig,
            sectionBands: bands,
            nodePlacements: placements,
            edges: computedEdges,
            spineGuides: [],
            k3Feedback: k3Fb
        )
    }

    // MARK: Shared Zero-Crossing Edge Router (Direct Corridor Curves + Outer Gutter Orthogonal Lanes)

    private static func buildRoutingEdges(
        edges: [V3GraphCallReturnEdge],
        placements: [String: V3NodeLayoutPlacement],
        nodesLeftBound: CGFloat,
        nodesRightBound: CGFloat,
        stageW: CGFloat,
        stageH: CGFloat,
        obstacles: inout [CGRect]
    ) -> [V3ComputedEdge] {
        let centerX = (nodesLeftBound + nodesRightBound) * 0.5
        var directByCaller: [String: [V3GraphCallReturnEdge]] = [:]
        var leftGutterEdges: [V3GraphCallReturnEdge] = []
        var rightGutterEdges: [V3GraphCallReturnEdge] = []
        var isDirectMap: [String: Bool] = [:]

        for edge in edges {
            guard let fromP = placements[edge.caller], let toP = placements[edge.callee] else { continue }
            let direct = (toP.rect.minY >= fromP.rect.maxY + 36)
                && !hasNodeInVerticalBand(
                    topY: fromP.rect.maxY,
                    botY: toP.rect.minY,
                    ignoreA: edge.caller,
                    ignoreB: edge.callee,
                    placements: placements
                )
            isDirectMap[edge.id] = direct
            if direct {
                directByCaller[edge.caller, default: []].append(edge)
            } else if toP.center.x <= centerX {
                leftGutterEdges.append(edge)
            } else {
                rightGutterEdges.append(edge)
            }
        }

        for (caller, list) in directByCaller {
            directByCaller[caller] = list.sorted { a, b in
                (placements[a.callee]?.center.x ?? 0) < (placements[b.callee]?.center.x ?? 0)
            }
        }
        leftGutterEdges.sort { a, b in
            let da = abs((placements[a.callee]?.center.y ?? 0) - (placements[a.caller]?.center.y ?? 0))
            let db = abs((placements[b.callee]?.center.y ?? 0) - (placements[b.caller]?.center.y ?? 0))
            return da < db
        }
        rightGutterEdges.sort { a, b in
            let da = abs((placements[a.callee]?.center.y ?? 0) - (placements[a.caller]?.center.y ?? 0))
            let db = abs((placements[b.callee]?.center.y ?? 0) - (placements[b.caller]?.center.y ?? 0))
            return da < db
        }

        var result: [V3ComputedEdge] = []
        result.reserveCapacity(edges.count)

        for edge in edges {
            guard let fromP = placements[edge.caller],
                  let toP = placements[edge.callee] else { continue }

            let callText = "CALL▸\(edge.callLabel)"
            let retText = "↩ \(edge.defaultReturnTag)"
            let callSz = estimateBadgeSize(text: callText, fontSize: 8.8)
            let retSz = estimateBadgeSize(text: retText, fontSize: 8.5)
            let showRet = !edge.isOptionalAtomicLink

            if isDirectMap[edge.id] == true {
                let siblings = directByCaller[edge.caller] ?? [edge]
                let sIdx = siblings.firstIndex(where: { $0.id == edge.id }) ?? 0
                let spreadFrac: CGFloat = siblings.count <= 1
                    ? 0
                    : ((CGFloat(sIdx) / CGFloat(siblings.count - 1)) - 0.5) * 0.44
                let portOffsetX = fromP.width * spreadFrac

                let p0 = CGPoint(x: fromP.center.x + portOffsetX, y: fromP.rect.maxY)
                let p1 = CGPoint(x: toP.center.x, y: toP.rect.minY)
                let dx = p1.x - p0.x
                let dy = max(36, p1.y - p0.y)

                let callStart = CGPoint(x: p0.x - 7, y: p0.y + 1)
                let callEnd = CGPoint(x: p1.x - 7, y: p1.y - 2)
                let callCtrl1 = CGPoint(x: callStart.x, y: callStart.y + dy * 0.42)
                let callCtrl2 = CGPoint(x: callEnd.x, y: callEnd.y - dy * 0.42)

                let retStart = CGPoint(x: p1.x + 8, y: p1.y - 2)
                let retEnd = CGPoint(x: p0.x + 8, y: p0.y + 2)
                let bow: CGFloat = abs(dx) < 30 ? 18 : 10
                let retCtrl1 = CGPoint(x: retStart.x + bow, y: retStart.y - dy * 0.42)
                let retCtrl2 = CGPoint(x: retEnd.x + bow, y: retEnd.y + dy * 0.42)

                let callMid = bezierPoint(t: 0.34, p0: callStart, c1: callCtrl1, c2: callCtrl2, p1: callEnd)
                let retMid = bezierPoint(t: 0.30, p0: retStart, c1: retCtrl1, c2: retCtrl2, p1: retEnd)

                let cBadge = placeBadgeNoOverlap(
                    desired: CGPoint(x: callMid.x - (abs(dx) < 30 ? callSz.width * 0.5 + 8 : 4), y: p0.y + dy * 0.30),
                    size: callSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )
                let rBadge = showRet ? placeBadgeNoOverlap(
                    desired: CGPoint(x: retMid.x + (abs(dx) < 30 ? retSz.width * 0.5 + 12 : 4), y: p0.y + dy * 0.68),
                    size: retSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                ) : nil

                result.append(
                    V3ComputedEdge(
                        id: edge.id,
                        caller: edge.caller,
                        callee: edge.callee,
                        callLabel: edge.callLabel,
                        defaultReturnTag: edge.defaultReturnTag,
                        isOptionalAtomicLink: edge.isOptionalAtomicLink,
                        callStart: callStart,
                        callCtrl1: callCtrl1,
                        callCtrl2: callCtrl2,
                        callEnd: callEnd,
                        callPoints: [],
                        callBadgePos: cBadge,
                        callBadgeSize: callSz,
                        showReturn: showRet,
                        retStart: retStart,
                        retCtrl1: retCtrl1,
                        retCtrl2: retCtrl2,
                        retEnd: retEnd,
                        retPoints: [],
                        retBadgePos: rBadge,
                        retBadgeSize: retSz
                    )
                )
            } else {
                // Orthogonal rounded gutter lane (100% outside EVERY node rect!)
                let isLeft = leftGutterEdges.contains(where: { $0.id == edge.id })
                let laneIdx = isLeft
                    ? (leftGutterEdges.firstIndex(where: { $0.id == edge.id }) ?? 0)
                    : (rightGutterEdges.firstIndex(where: { $0.id == edge.id }) ?? 0)
                let baseLaneX = isLeft
                    ? max(sidePad + 14, nodesLeftBound - 22 - CGFloat(laneIdx) * 14)
                    : min(stageW - sidePad - 14, nodesRightBound + 22 + CGFloat(laneIdx) * 14)
                let retLaneX = isLeft ? max(sidePad + 8, baseLaneX - 5) : min(stageW - sidePad - 8, baseLaneX + 5)

                func buildGutterPath(railX: CGFloat, isRet: Bool) -> [CGPoint] {
                    var pts: [CGPoint] = []
                    let callerBlk = hasHorizontalBlocker(nodeId: edge.caller, targetX: railX, placements: placements)
                    let calleeBlk = hasHorizontalBlocker(nodeId: edge.callee, targetX: railX, placements: placements)

                    if !callerBlk {
                        let depX = isLeft ? (fromP.rect.minX - 1) : (fromP.rect.maxX + 1)
                        let depY = fromP.rect.minY + 14 + CGFloat(laneIdx % 3) * 10 + (isRet ? 5 : 0)
                        pts.append(CGPoint(x: depX, y: depY))
                        pts.append(CGPoint(x: railX, y: depY))
                    } else {
                        let escX = fromP.rect.minX + fromP.width * (isLeft ? 0.30 : 0.70) + (isRet ? 5 : -5)
                        let escY = findClearHorizontalCorridorY(
                            preferredY: fromP.rect.maxY + 14 + CGFloat(laneIdx % 3) * 8 + (isRet ? 4 : 0),
                            x1: escX,
                            x2: railX,
                            ignoreId: edge.caller,
                            dir: 1,
                            placements: placements
                        )
                        pts.append(CGPoint(x: escX, y: fromP.rect.maxY + 1))
                        pts.append(CGPoint(x: escX, y: escY))
                        pts.append(CGPoint(x: railX, y: escY))
                    }

                    if !calleeBlk {
                        let arrX = isLeft ? (toP.rect.minX - 2) : (toP.rect.maxX + 2)
                        let arrY = toP.rect.minY + (isRet ? 36 : 16)
                        pts.append(CGPoint(x: railX, y: arrY))
                        pts.append(CGPoint(x: arrX, y: arrY))
                    } else {
                        let entX = toP.rect.minX + toP.width * (isLeft ? 0.30 : 0.70) + (isRet ? 5 : -5)
                        let entY = findClearHorizontalCorridorY(
                            preferredY: toP.rect.minY - 16 - CGFloat(laneIdx % 3) * 8 - (isRet ? 4 : 0),
                            x1: entX,
                            x2: railX,
                            ignoreId: edge.callee,
                            dir: -1,
                            placements: placements
                        )
                        pts.append(CGPoint(x: railX, y: entY))
                        pts.append(CGPoint(x: entX, y: entY))
                        pts.append(CGPoint(x: entX, y: toP.rect.minY - 2))
                    }
                    return isRet ? pts.reversed() : pts
                }

                let callPts = buildGutterPath(railX: baseLaneX, isRet: false)
                let retPts = buildGutterPath(railX: retLaneX, isRet: true)

                let cAnchor = CGPoint(
                    x: isLeft ? (baseLaneX + callSz.width * 0.5 + 6) : (baseLaneX - callSz.width * 0.5 - 6),
                    y: toP.rect.minY - 14
                )
                let cBadge = placeBadgeNoOverlap(
                    desired: cAnchor,
                    size: callSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                )
                let rBadge = showRet ? placeBadgeNoOverlap(
                    desired: CGPoint(x: toP.center.x, y: toP.rect.minY - 14),
                    size: retSz,
                    obstacles: &obstacles,
                    stageW: stageW,
                    stageH: stageH
                ) : nil

                result.append(
                    V3ComputedEdge(
                        id: edge.id,
                        caller: edge.caller,
                        callee: edge.callee,
                        callLabel: edge.callLabel,
                        defaultReturnTag: edge.defaultReturnTag,
                        isOptionalAtomicLink: edge.isOptionalAtomicLink,
                        callStart: callPts.first!,
                        callCtrl1: callPts[min(1, callPts.count - 1)],
                        callCtrl2: callPts[max(0, callPts.count - 2)],
                        callEnd: callPts.last!,
                        callPoints: callPts,
                        callBadgePos: cBadge,
                        callBadgeSize: callSz,
                        showReturn: showRet,
                        retStart: retPts.first!,
                        retCtrl1: retPts[min(1, retPts.count - 1)],
                        retCtrl2: retPts[max(0, retPts.count - 2)],
                        retEnd: retPts.last!,
                        retPoints: retPts,
                        retBadgePos: rBadge,
                        retBadgeSize: retSz
                    )
                )
            }
        }
        return result
    }

    private static func buildGutterK3Feedback(
        placements: [String: V3NodeLayoutPlacement],
        nodesRightBound: CGFloat,
        stageW: CGFloat,
        stageH: CGFloat,
        obstacles: inout [CGRect]
    ) -> V3K3FeedbackGeometry? {
        guard let k3 = placements["gf_k3"], let hw = placements["k3_hotwire"] else { return nil }
        let railX = min(stageW - sidePad - 16, nodesRightBound + 54)
        let depX = k3.center.x
        let depY = findClearHorizontalCorridorY(
            preferredY: k3.rect.minY - 18,
            x1: depX,
            x2: railX,
            ignoreId: "gf_k3",
            dir: -1,
            placements: placements
        )
        var pts: [CGPoint] = [
            CGPoint(x: depX, y: k3.rect.minY - 2),
            CGPoint(x: depX, y: depY),
            CGPoint(x: railX, y: depY)
        ]
        if !hasHorizontalBlocker(nodeId: "k3_hotwire", targetX: railX, placements: placements) {
            pts.append(CGPoint(x: railX, y: hw.center.y))
            pts.append(CGPoint(x: hw.rect.maxX + 2, y: hw.center.y))
        } else {
            let entX = hw.center.x + 14
            let entY = findClearHorizontalCorridorY(
                preferredY: hw.rect.maxY + 18,
                x1: entX,
                x2: railX,
                ignoreId: "k3_hotwire",
                dir: 1,
                placements: placements
            )
            pts.append(CGPoint(x: railX, y: entY))
            pts.append(CGPoint(x: entX, y: entY))
            pts.append(CGPoint(x: entX, y: hw.rect.maxY + 2))
        }
        let bSz = estimateBadgeSize(text: "⚡ k3NeedsHotwire", fontSize: 8.6)
        let midY = (depY + hw.center.y) * 0.5
        let bPos = placeBadgeNoOverlap(
            desired: CGPoint(x: railX - bSz.width * 0.5 - 8, y: midY),
            size: bSz,
            obstacles: &obstacles,
            stageW: stageW,
            stageH: stageH
        )
        return V3K3FeedbackGeometry(
            start: pts.first!,
            ctrl1: pts[min(1, pts.count - 1)],
            ctrl2: pts[max(0, pts.count - 2)],
            end: pts.last!,
            points: pts,
            badgePos: bPos,
            badgeSize: bSz
        )
    }
}

// MARK: - 6A-2. Interactive Pan & Zoom Call Graph Viewport (True Fit-to-View + 100% Scale + Drag-Pan + Pinch/Button Zoom)

fileprivate struct V3InteractiveCallGraphViewport: View {
    let snap: V3GraphRuntimeSnapshot
    let layoutMode: V3CallGraphLayoutMode
    let onlyLitFilter: Bool
    @Binding var zoom: CGFloat
    @Binding var isFitMode: Bool
    @Binding var panOffset: CGSize
    @Binding var selectedNodeId: String?

    @State private var dragTranslation: CGSize = .zero
    @State private var gestureZoomScale: CGFloat = 1.0
    @State private var isDraggingBackground: Bool = false
    @State private var isHoveringBackground: Bool = false
    @State private var hoveredNodeId: String? = nil

    static let minZoom: CGFloat = 0.22
    static let maxZoom: CGFloat = 2.25

    var body: some View {
        GeometryReader { geo in
            let viewportW = max(300, geo.size.width)
            let viewportH = max(340, geo.size.height)
            let layout = V3CallGraphLayoutEngine.compute(
                mode: layoutMode,
                availWidth: viewportW,
                availHeight: viewportH,
                snap: snap
            )
            let fitScale = min(
                1.0,
                max(
                    Self.minZoom,
                    min((viewportW - 16) / max(1, layout.stageWidth), (viewportH - 16) / max(1, layout.stageHeight))
                )
            )
            let baseZoom = isFitMode ? fitScale : zoom
            let effectiveZoom = min(Self.maxZoom, max(Self.minZoom, baseZoom * gestureZoomScale))
            let totalPan = CGSize(
                width: panOffset.width + dragTranslation.width,
                height: panOffset.height + dragTranslation.height
            )
            let isTransformed = !isFitMode
                || abs(totalPan.width) > 2.0
                || abs(totalPan.height) > 2.0

            ZStack(alignment: .center) {
                // Layer 0: Interactive Background Drag-Pan & Double-Tap Fit Surface
                ZStack {
                    V3SyncedPalette.deepWell
                    blueprintGridCanvas(pan: totalPan, zoom: effectiveZoom)
                        .allowsHitTesting(false)
                }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case .active:
                        isHoveringBackground = true
                        syncCanvasCursor()
                    case .ended:
                        isHoveringBackground = false
                        if !isDraggingBackground {
                            NSCursor.arrow.set()
                        }
                    }
                }
                .onTapGesture(count: 2) {
                    resetToFit()
                }
                .gesture(
                    DragGesture(minimumDistance: 4, coordinateSpace: .local)
                        .onChanged { value in
                            if !isDraggingBackground {
                                if isFitMode {
                                    zoom = fitScale
                                    isFitMode = false
                                }
                                isDraggingBackground = true
                            }
                            dragTranslation = value.translation
                            NSCursor.closedHand.set()
                        }
                        .onEnded { value in
                            let proposed = CGSize(
                                width: panOffset.width + value.translation.width,
                                height: panOffset.height + value.translation.height
                            )
                            panOffset = clampPan(
                                proposed,
                                stageSize: CGSize(width: layout.stageWidth, height: layout.stageHeight),
                                viewportSize: CGSize(width: viewportW, height: viewportH),
                                zoom: effectiveZoom
                            )
                            dragTranslation = .zero
                            isDraggingBackground = false
                            syncCanvasCursor()
                        }
                )

                // Layer 1: Zero-Overlap Responsive Graph Stage (Centered, True Fit or 100%+ Pannable!)
                ZStack(alignment: .topLeading) {
                    sectionBandsLayer(layout: layout)
                        .allowsHitTesting(false)

                    animatedEdgesLayer(layout: layout, snap: snap)
                        .allowsHitTesting(false)

                    ForEach(V3FSMGraphCatalog.nodes) { node in
                        if let placement = layout.nodePlacements[node.id] {
                            graphNodeButton(
                                node: node,
                                placement: placement,
                                snap: snap
                            )
                            .position(placement.center)
                        }
                    }
                }
                .frame(width: layout.stageWidth, height: layout.stageHeight)
                .animation(.spring(response: 0.28, dampingFraction: 0.84), value: layout.layoutSignature)
                .scaleEffect(effectiveZoom, anchor: .center)
                .offset(x: totalPan.width, y: totalPan.height)

                // Layer 2: Subtle Floating Pan/Zoom Affordance Pill (Bottom-Right)
                VStack {
                    Spacer(minLength: 0)
                    HStack(spacing: 6) {
                        Spacer(minLength: 0)
                        HStack(spacing: 5) {
                            Image(systemName: isDraggingBackground ? "hand.draw.fill" : "hand.raised.fill")
                                .font(.system(size: 9.0, weight: .bold))
                                .foregroundColor(.cyan)
                            Text(
                                isFitMode
                                    ? "拖曳平移 · Fit \(Int((effectiveZoom * 100).rounded()))% · \(Int(layout.stageWidth))×\(Int(layout.stageHeight))"
                                    : "拖曳平移 · 雙擊 Fit · \(Int((effectiveZoom * 100).rounded()))%"
                            )
                            .font(.system(size: 8.8, weight: .semibold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.75))

                            if isTransformed {
                                Button {
                                    resetToFit()
                                } label: {
                                    Text("🎯 Fit")
                                        .font(.system(size: 8.8, weight: .bold))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.cyan.opacity(0.28))
                                        .foregroundColor(.cyan)
                                        .cornerRadius(4)
                                }
                                .buttonStyle(.plain)
                            } else if fitScale < 0.96 {
                                Button {
                                    withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
                                        isFitMode = false
                                        zoom = 1.0
                                        panOffset = CGSize(
                                            width: 0,
                                            height: max(0, (layout.stageHeight - viewportH) * 0.5 - 12)
                                        )
                                    }
                                } label: {
                                    Text("100%")
                                        .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.mint.opacity(0.24))
                                        .foregroundColor(.mint)
                                        .cornerRadius(4)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color(red: 0.024, green: 0.034, blue: 0.058).opacity(0.88))
                        .cornerRadius(6)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(Color.cyan.opacity(0.24), lineWidth: 0.8)
                        )
                    }
                    .padding(8)
                }
            }
            .frame(width: viewportW, height: viewportH, alignment: .center)
            .clipped()
            .simultaneousGesture(
                MagnificationGesture()
                    .onChanged { val in
                        if isFitMode {
                            zoom = fitScale
                            isFitMode = false
                        }
                        let clamped = min(Self.maxZoom, max(Self.minZoom, zoom * val))
                        gestureZoomScale = clamped / max(0.01, zoom)
                    }
                    .onEnded { val in
                        zoom = min(Self.maxZoom, max(Self.minZoom, zoom * val))
                        gestureZoomScale = 1.0
                    }
            )
        }
        .onDisappear {
            NSCursor.arrow.set()
        }
    }

    private func resetToFit() {
        withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
            panOffset = .zero
            dragTranslation = .zero
            isFitMode = true
            zoom = 1.0
            gestureZoomScale = 1.0
        }
    }

    private func clampPan(
        _ raw: CGSize,
        stageSize: CGSize,
        viewportSize: CGSize,
        zoom: CGFloat
    ) -> CGSize {
        let halfOverflowX = max(0, (stageSize.width * zoom - viewportSize.width) * 0.5)
        let halfOverflowY = max(0, (stageSize.height * zoom - viewportSize.height) * 0.5)
        let maxX = max(80, halfOverflowX + 72)
        let maxY = max(80, halfOverflowY + 72)
        return CGSize(
            width: min(maxX, max(-maxX, raw.width)),
            height: min(maxY, max(-maxY, raw.height))
        )
    }

    private func syncCanvasCursor() {
        if isDraggingBackground {
            NSCursor.closedHand.set()
        } else if hoveredNodeId != nil {
            NSCursor.pointingHand.set()
        } else if isHoveringBackground {
            NSCursor.openHand.set()
        } else {
            NSCursor.arrow.set()
        }
    }

    private func blueprintGridCanvas(pan: CGSize, zoom: CGFloat) -> some View {
        Canvas { ctx, size in
            let step = max(18, 28 * zoom)
            let offsetX = pan.width.truncatingRemainder(dividingBy: step)
            let offsetY = pan.height.truncatingRemainder(dividingBy: step)
            let dotColor = Color.cyan.opacity(0.11)
            var x = offsetX - step
            while x < size.width + step {
                var y = offsetY - step
                while y < size.height + step {
                    let rect = CGRect(x: x - 0.9, y: y - 0.9, width: 1.8, height: 1.8)
                    ctx.fill(Path(ellipseIn: rect), with: .color(dotColor))
                    y += step
                }
                x += step
            }
        }
    }

    private func sectionBandsLayer(layout: V3CallGraphComputedLayout) -> some View {
        ZStack(alignment: .topLeading) {
            ForEach(layout.sectionBands) { band in
                ZStack(alignment: .topLeading) {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(band.color.opacity(band.isDashedEnvelope ? 0.08 : 0.035))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(
                                    band.color.opacity(band.isDashedEnvelope ? 0.55 : 0.20),
                                    style: StrokeStyle(
                                        lineWidth: band.isDashedEnvelope ? 1.25 : 0.9,
                                        dash: band.isDashedEnvelope ? [6, 3.5] : []
                                    )
                                )
                        )

                    Text(band.title)
                        .font(.system(size: 9.4, weight: .bold, design: .monospaced))
                        .foregroundColor(band.color.opacity(band.isDashedEnvelope ? 0.95 : 0.85))
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                        .padding(.horizontal, 9)
                        .padding(.top, 4.5)
                }
                .frame(width: band.rect.width, height: band.rect.height)
                .position(x: band.rect.midX, y: band.rect.midY)
            }
        }
    }

    private func animatedEdgesLayer(
        layout: V3CallGraphComputedLayout,
        snap: V3GraphRuntimeSnapshot
    ) -> some View {
        ZStack(alignment: .topLeading) {
            // 1. Sequential Spine Guides (in Vertical Spine mode)
            ForEach(layout.spineGuides) { guide in
                V3AnimatedBezierCurveShape(
                    start: guide.start,
                    ctrl1: CGPoint(x: guide.start.x, y: (guide.start.y + guide.end.y) * 0.5),
                    ctrl2: CGPoint(x: guide.end.x, y: (guide.start.y + guide.end.y) * 0.5),
                    end: guide.end
                )
                .stroke(
                    Color.mint.opacity(0.32),
                    style: StrokeStyle(lineWidth: 1.3, lineCap: .round, dash: [3, 3])
                )

                V3AnimatedArrowheadShape(
                    tip: guide.end,
                    ref: guide.start,
                    size: 5.8
                )
                .fill(Color.mint.opacity(0.45))
            }

            // 2. `↺ LOOP` Self-Arcs on looping SFs
            ForEach(["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], id: \.self) { loopId in
                if let nodeSpec = V3FSMGraphCatalog.nodes.first(where: { $0.id == loopId }),
                   let p = layout.nodePlacements[loopId],
                   p.loopAnchor != .none {
                    loopArcView(nodeSpec: nodeSpec, placement: p, snap: snap)
                }
            }

            // 3. Paired `CALL ──►` & `◄── RETURN` Animatable Curves + Outcome Pills
            ForEach(layout.edges) { edge in
                pairedEdgeView(edge: edge, snap: snap)
            }

            // 4. `gf_k3` ╍╍► `k3_hotwire` Dashed Gutter Feedback Lane (0 card crossings!)
            if let fb = layout.k3Feedback {
                let isK3Lit = snap.k3FlagActive || snap.activeNodeSet.contains("k3_hotwire")
                let fbCol: Color = isK3Lit ? .orange : .orange.opacity(0.66)

                if !fb.points.isEmpty {
                    if isK3Lit {
                        V3RoundedPolylineShape(points: fb.points)
                            .stroke(Color.orange.opacity(0.32), lineWidth: 5.2)
                    }
                    V3RoundedPolylineShape(points: fb.points)
                        .stroke(
                            fbCol,
                            style: StrokeStyle(lineWidth: isK3Lit ? 2.3 : 1.5, lineCap: .round, dash: [5, 3])
                        )
                    let tip = fb.points[fb.points.count - 1]
                    let ref = fb.points[max(0, fb.points.count - 2)]
                    V3AnimatedArrowheadShape(tip: tip, ref: ref, size: 6.8)
                        .fill(fbCol)
                } else {
                    if isK3Lit {
                        V3AnimatedBezierCurveShape(
                            start: fb.start,
                            ctrl1: fb.ctrl1,
                            ctrl2: fb.ctrl2,
                            end: fb.end
                        )
                        .stroke(Color.orange.opacity(0.32), lineWidth: 5.2)
                    }
                    V3AnimatedBezierCurveShape(
                        start: fb.start,
                        ctrl1: fb.ctrl1,
                        ctrl2: fb.ctrl2,
                        end: fb.end
                    )
                    .stroke(
                        fbCol,
                        style: StrokeStyle(lineWidth: isK3Lit ? 2.3 : 1.5, lineCap: .round, dash: [5, 3])
                    )
                    V3AnimatedArrowheadShape(tip: fb.end, ref: fb.ctrl2, size: 6.8)
                        .fill(fbCol)
                }

                if let bPos = fb.badgePos {
                    edgeBadgePill(
                        text: "⚡ k3NeedsHotwire",
                        textColor: fbCol,
                        borderColor: fbCol.opacity(0.65),
                        fontSize: 8.6
                    )
                    .position(bPos)
                }
            }
        }
    }

    @ViewBuilder
    private func loopArcView(
        nodeSpec: V3GraphNodeSpec,
        placement: V3NodeLayoutPlacement,
        snap: V3GraphRuntimeSnapshot
    ) -> some View {
        let isLit = snap.activeNodeSet.contains(nodeSpec.id)
        let loopCol: Color = isLit ? .yellow : .yellow.opacity(0.62)

        switch placement.loopAnchor {
        case .none:
            EmptyView()

        case .right(let bulge, let showBadge):
            let rightEdge = placement.center.x + placement.width * 0.5
            let startPt = CGPoint(x: rightEdge - 2, y: placement.center.y - 10)
            let endPt = CGPoint(x: rightEdge - 1, y: placement.center.y + 10)
            let c1 = CGPoint(x: rightEdge + bulge, y: placement.center.y - 24)
            let c2 = CGPoint(x: rightEdge + bulge, y: placement.center.y + 24)

            ZStack {
                if isLit {
                    V3AnimatedBezierCurveShape(start: startPt, ctrl1: c1, ctrl2: c2, end: endPt)
                        .stroke(Color.yellow.opacity(0.25), lineWidth: 4.8)
                }
                V3AnimatedBezierCurveShape(start: startPt, ctrl1: c1, ctrl2: c2, end: endPt)
                    .stroke(loopCol, style: StrokeStyle(lineWidth: isLit ? 2.3 : 1.5, lineCap: .round))
                V3AnimatedArrowheadShape(
                    tip: endPt,
                    ref: CGPoint(x: rightEdge + bulge * 0.65, y: placement.center.y + 16),
                    size: 6.6
                )
                .fill(loopCol)

                if showBadge, let badge = nodeSpec.loopBadge, let bPos = placement.loopBadgePos {
                    let cnt = snap.callCounts[nodeSpec.id] ?? 0
                    let labelStr = cnt > 0 ? "\(badge) · #\(cnt)" : badge
                    edgeBadgePill(
                        text: labelStr,
                        textColor: isLit ? .yellow : .yellow.opacity(0.88),
                        borderColor: loopCol.opacity(0.65),
                        fontSize: 8.6
                    )
                    .position(bPos)
                }
            }

        case .topRight:
            let topEdge = placement.center.y - placement.height * 0.5
            let rightX = placement.center.x + placement.width * 0.34
            let startPt = CGPoint(x: rightX - 10, y: topEdge + 1)
            let endPt = CGPoint(x: rightX + 10, y: topEdge + 1)
            let c1 = CGPoint(x: rightX - 16, y: topEdge - 16)
            let c2 = CGPoint(x: rightX + 16, y: topEdge - 16)

            ZStack {
                if isLit {
                    V3AnimatedBezierCurveShape(start: startPt, ctrl1: c1, ctrl2: c2, end: endPt)
                        .stroke(Color.yellow.opacity(0.25), lineWidth: 4.2)
                }
                V3AnimatedBezierCurveShape(start: startPt, ctrl1: c1, ctrl2: c2, end: endPt)
                    .stroke(loopCol, style: StrokeStyle(lineWidth: isLit ? 2.0 : 1.35, lineCap: .round))
                V3AnimatedArrowheadShape(tip: endPt, ref: c2, size: 5.8)
                    .fill(loopCol)
            }
        }
    }

    @ViewBuilder
    private func pairedEdgeView(
        edge: V3ComputedEdge,
        snap: V3GraphRuntimeSnapshot
    ) -> some View {
        let pairKey = "\(edge.caller)->\(edge.callee)"
        let isCallActive = snap.activeCallPairs.contains(pairKey)
        let returnReason = snap.returnHighlightOutcomes[edge.id]
        let isReturnLit = (returnReason != nil)
        let dimByFilter = onlyLitFilter && !isCallActive && !isReturnLit

        let callColor: Color = isCallActive
            ? .cyan
            : (dimByFilter
                ? .white.opacity(0.08)
                : (edge.isOptionalAtomicLink ? .cyan.opacity(0.32) : .cyan.opacity(0.56)))

        ZStack {
            // Forward `CALL ──►` Curve or Orthogonal Gutter Lane
            if !edge.callPoints.isEmpty {
                if isCallActive {
                    V3RoundedPolylineShape(points: edge.callPoints)
                        .stroke(Color.cyan.opacity(0.34), lineWidth: 5.8)
                }
                V3RoundedPolylineShape(points: edge.callPoints)
                    .stroke(
                        callColor,
                        style: StrokeStyle(
                            lineWidth: isCallActive ? 2.7 : 1.5,
                            lineCap: .round,
                            dash: (edge.isOptionalAtomicLink && !isCallActive) ? [4, 3] : []
                        )
                    )
                V3AnimatedArrowheadShape(
                    tip: edge.callPoints[edge.callPoints.count - 1],
                    ref: edge.callPoints[max(0, edge.callPoints.count - 2)],
                    size: isCallActive ? 8.0 : 6.2
                )
                .fill(callColor)
            } else {
                if isCallActive {
                    V3AnimatedBezierCurveShape(
                        start: edge.callStart,
                        ctrl1: edge.callCtrl1,
                        ctrl2: edge.callCtrl2,
                        end: edge.callEnd
                    )
                    .stroke(Color.cyan.opacity(0.34), lineWidth: 5.8)
                }

                V3AnimatedBezierCurveShape(
                    start: edge.callStart,
                    ctrl1: edge.callCtrl1,
                    ctrl2: edge.callCtrl2,
                    end: edge.callEnd
                )
                .stroke(
                    callColor,
                    style: StrokeStyle(
                        lineWidth: isCallActive ? 2.7 : 1.5,
                        lineCap: .round,
                        dash: (edge.isOptionalAtomicLink && !isCallActive) ? [4, 3] : []
                    )
                )

                V3AnimatedArrowheadShape(
                    tip: edge.callEnd,
                    ref: edge.callCtrl2,
                    size: isCallActive ? 8.0 : 6.2
                )
                .fill(callColor)
            }

            if isCallActive, let cPos = edge.callBadgePos {
                edgeBadgePill(
                    text: "CALL▸\(edge.callLabel)",
                    textColor: .cyan,
                    borderColor: .cyan.opacity(0.85),
                    fontSize: 8.8
                )
                .position(cPos)
            }

            // Paired `◄── RETURN` Dashed Curve or Gutter Lane + Non-Overlapping Outcome Pill
            if edge.showReturn || isReturnLit {
                let retColor: Color = isReturnLit
                    ? .green
                    : (dimByFilter ? .white.opacity(0.06) : .green.opacity(0.48))

                if !edge.retPoints.isEmpty {
                    if isReturnLit {
                        V3RoundedPolylineShape(points: edge.retPoints)
                            .stroke(Color.green.opacity(0.32), lineWidth: 5.2)
                    }
                    V3RoundedPolylineShape(points: edge.retPoints)
                        .stroke(
                            retColor,
                            style: StrokeStyle(
                                lineWidth: isReturnLit ? 2.3 : 1.3,
                                lineCap: .round,
                                dash: [5, 3.5]
                            )
                        )
                    V3AnimatedArrowheadShape(
                        tip: edge.retPoints[edge.retPoints.count - 1],
                        ref: edge.retPoints[max(0, edge.retPoints.count - 2)],
                        size: isReturnLit ? 7.4 : 5.6
                    )
                    .fill(retColor)
                } else {
                    if isReturnLit {
                        V3AnimatedBezierCurveShape(
                            start: edge.retStart,
                            ctrl1: edge.retCtrl1,
                            ctrl2: edge.retCtrl2,
                            end: edge.retEnd
                        )
                        .stroke(Color.green.opacity(0.32), lineWidth: 5.2)
                    }

                    V3AnimatedBezierCurveShape(
                        start: edge.retStart,
                        ctrl1: edge.retCtrl1,
                        ctrl2: edge.retCtrl2,
                        end: edge.retEnd
                    )
                    .stroke(
                        retColor,
                        style: StrokeStyle(
                            lineWidth: isReturnLit ? 2.3 : 1.3,
                            lineCap: .round,
                            dash: [5, 3.5]
                        )
                    )

                    V3AnimatedArrowheadShape(
                        tip: edge.retEnd,
                        ref: edge.retCtrl2,
                        size: isReturnLit ? 7.4 : 5.6
                    )
                    .fill(retColor)
                }

                if !dimByFilter, let rPos = edge.retBadgePos {
                    let outcomeText = returnReason ?? edge.defaultReturnTag
                    edgeBadgePill(
                        text: "↩ \(outcomeText)",
                        textColor: isReturnLit ? .green : .green.opacity(0.90),
                        borderColor: isReturnLit ? .green : .green.opacity(0.38),
                        fontSize: isReturnLit ? 9.3 : 8.5
                    )
                    .position(rPos)
                }
            }
        }
    }

    private func edgeBadgePill(
        text: String,
        textColor: Color,
        borderColor: Color,
        fontSize: CGFloat
    ) -> some View {
        Text(text)
            .font(.system(size: fontSize, weight: .bold, design: .monospaced))
            .foregroundColor(textColor)
            .lineLimit(1)
            .padding(.horizontal, 5)
            .padding(.vertical, 1.8)
            .background(Color(red: 0.024, green: 0.034, blue: 0.056).opacity(0.93))
            .cornerRadius(4)
            .overlay(
                RoundedRectangle(cornerRadius: 4)
                    .stroke(borderColor, lineWidth: 0.85)
            )
    }

    private func graphNodeButton(
        node: V3GraphNodeSpec,
        placement: V3NodeLayoutPlacement,
        snap: V3GraphRuntimeSnapshot
    ) -> some View {
        let isSelected = (selectedNodeId == node.id)
        let callCnt = snap.callCounts[node.id] ?? 0
        let s = placement.scale

        let (isLit, accentCol, subText, titleSize): (Bool, Color, String, CGFloat) = {
            switch node.kind {
            case .sf(let tier):
                let inStack = snap.activeNodeSet.contains(node.id)
                let isLeaf = (snap.activeStackCanonical.last == node.id) && snap.active
                let baseCol: Color = isLeaf ? .mint : (inStack ? .cyan : (tier <= 1 ? .blue : .teal))
                let tSize: CGFloat = (tier <= 1) ? 12.2 : (tier == 2 ? 11.6 : 11.2)
                let badge: String
                if isLeaf && !snap.lastTag.isEmpty {
                    let cleanTag = snap.lastTag.replacingOccurrences(of: "pos:", with: "")
                    badge = callCnt > 0 ? "▶ \(cleanTag) · #\(callCnt)" : "▶ \(cleanTag)"
                } else if callCnt > 0 {
                    badge = "\(node.titleZh) · #\(callCnt)"
                } else {
                    badge = node.titleZh
                }
                return (inStack, baseCol, badge, tSize)

            case .gf(let ruleId):
                let isAlert = snap.triggeredGuards.contains(node.id) && ruleId != "K6"
                if ruleId == "K6" {
                    let stg = snap.activeMaskStage.isEmpty ? "9-stage" : snap.activeMaskStage
                    let blk = snap.k6BlockedCount > 0 ? " · 攔\(snap.k6BlockedCount)" : ""
                    return (true, .purple, "階段: \(stg)\(blk)", 11.0)
                }
                let col: Color = isAlert ? .red : .purple.opacity(0.90)
                let st = isAlert ? "⚡ 觸發警報!" : (ruleId == "K3" ? "油門零速 8s 監控" : "30s 安全上限監控")
                return (isAlert, col, st, 11.0)
            }
        }()

        let dimmed = onlyLitFilter && !isLit && !isSelected

        return Button {
            withAnimation(.easeInOut(duration: 0.14)) {
                selectedNodeId = node.id
            }
        } label: {
            Group {
                if placement.isCompactIdle {
                    // Compact Folded Idle Pill (Focus Mode)
                    HStack(spacing: 4) {
                        Circle()
                            .fill(Color.white.opacity(0.30))
                            .frame(width: 6, height: 6)
                        Text(node.shortTitle)
                            .font(.system(size: 10.2, weight: .semibold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.84))
                            .lineLimit(1)
                            .minimumScaleFactor(0.72)
                        if node.isLooping {
                            Text("↺")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundColor(.yellow.opacity(0.85))
                        }
                        if callCnt > 0 {
                            Text("#\(callCnt)")
                                .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                .foregroundColor(.cyan)
                        }
                    }
                    .padding(.horizontal, 6)
                } else {
                    VStack(spacing: 2.5 * s) {
                        HStack(spacing: 4 * s) {
                            Circle()
                                .fill(isLit ? accentCol : Color.white.opacity(0.32))
                                .frame(width: 7.2 * s, height: 7.2 * s)
                                .shadow(color: isLit ? accentCol : .clear, radius: 4 * s)

                            Text(node.shortTitle)
                                .font(.system(size: titleSize * s, weight: isLit ? .heavy : .bold, design: .monospaced))
                                .foregroundColor(isLit ? .white : .white.opacity(0.93))
                                .lineLimit(1)
                                .minimumScaleFactor(0.70)

                            if node.isLooping {
                                Text("↺")
                                    .font(.system(size: 11.5 * s, weight: .black))
                                    .foregroundColor(.yellow)
                            }

                            if callCnt > 0 {
                                Text("#\(callCnt)")
                                    .font(.system(size: 9.2 * s, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 1)
                                    .background(accentCol.opacity(0.28))
                                    .foregroundColor(.white)
                                    .cornerRadius(3.5)
                            }
                        }

                        Text(subText)
                            .font(.system(size: 9.4 * s, weight: isLit ? .bold : .medium, design: .monospaced))
                            .foregroundColor(isLit ? accentCol : .white.opacity(0.74))
                            .lineLimit(1)
                            .minimumScaleFactor(0.74)
                    }
                    .padding(.horizontal, 7)
                }
            }
            .frame(width: placement.width, height: placement.height)
            .background(
                RoundedRectangle(cornerRadius: placement.isCompactIdle ? 6 : 8)
                    .fill(
                        isLit
                            ? accentCol.opacity(0.24)
                            : V3SyncedPalette.cardSurface.opacity(placement.isCompactIdle ? 0.78 : 0.96)
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: placement.isCompactIdle ? 6 : 8)
                    .stroke(
                        isSelected
                            ? Color.yellow
                            : (isLit ? accentCol : Color.white.opacity(placement.isCompactIdle ? 0.14 : 0.20)),
                        lineWidth: isSelected ? 2.2 : (isLit ? 1.7 : 0.9)
                    )
            )
            .shadow(color: isLit ? accentCol.opacity(0.48) : .black.opacity(0.32), radius: isLit ? 6 : 3)
            .opacity(dimmed ? 0.30 : 1.0)
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            if hovering {
                hoveredNodeId = node.id
            } else if hoveredNodeId == node.id {
                hoveredNodeId = nil
            }
            syncCanvasCursor()
        }
        .help("\(node.titleZh) (\(node.id)) — 點擊查看詳情與即時覆寫滑桿")
    }
}

// MARK: - 6B. Shared Node Inspector & Live Override Controls Panel

fileprivate struct V3CallGraphNodeInspectorPanel: View {
    @ObservedObject var model: NativePS5StudioModel
    let node: V3GraphNodeSpec
    let snap: V3GraphRuntimeSnapshot
    let overrides: [String: Any]
    var allowClose: Bool = true
    var onClose: (() -> Void)? = nil

    @State private var drivingTakeoverSlider: Double = 0.80
    @State private var corridorCruiseR2Slider: Double = 0.65
    @State private var secondaryParamSlider: Double = 0.66
    @State private var sliderSavedNote: String = ""

    var body: some View {
        let callCnt = snap.callCounts[node.id] ?? 0
        let inStack = snap.activeNodeSet.contains(node.id)
        let thresholds = V3FSMGraphCatalog.currentDrivingThresholds(overrides: overrides)
        let nodeParams = (overrides["nodeParams"] as? [String: Any])?[node.id] as? [String: Any]

        let stageSpecs: [V3K6StageMaskSpec] = node.stages.map {
            V3FSMGraphCatalog.stageMaskSpec(for: $0, overrides: overrides)
        }
        let allowedAxes = Array(Set(stageSpecs.flatMap(\.allowAxes))).sorted()
        let allowedButtons = Array(Set(stageSpecs.flatMap(\.allowButtons))).sorted()

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(node.titleZh)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                Text(node.id)
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.20))
                    .foregroundColor(.cyan)
                    .cornerRadius(4)

                Spacer(minLength: 2)

                Text("呼叫 #\(callCnt)")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(inStack ? .mint : .secondary)

                if allowClose, let onClose {
                    Button(action: onClose) {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundColor(.secondary)
                    }
                    .buttonStyle(.plain)
                }
            }

            Text(node.subtitle)
                .font(.system(size: 10))
                .foregroundColor(.white.opacity(0.84))
                .fixedSize(horizontal: false, vertical: true)

            // Allowed Axes & Buttons Pills (from GF K6 Stage Mask)
            HStack(spacing: 5) {
                Text("🛡️ K6 白名單:")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.purple)

                if allowedAxes.isEmpty && allowedButtons.isEmpty {
                    Text("急停保護 (全軸歸零)")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(.orange)
                } else {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(allowedAxes, id: \.self) { ax in
                                Text("軸:\(ax.uppercased())")
                                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5.5)
                                    .padding(.vertical, 2)
                                    .background(Color.cyan.opacity(0.22))
                                    .foregroundColor(.cyan)
                                    .cornerRadius(4)
                            }
                            ForEach(allowedButtons, id: \.self) { btn in
                                Text("鍵:\(V3FSMGraphCatalog.shortInputSymbol(btn))")
                                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5.5)
                                    .padding(.vertical, 2)
                                    .background(Color.mint.opacity(0.22))
                                    .foregroundColor(.mint)
                                    .cornerRadius(4)
                            }
                        }
                    }
                }
                Spacer(minLength: 0)
            }

            // Live Threshold Sliders + Quick Presets
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("🎚️ 走廊駕駛接管門檻 (takeoverActConf)")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    Text(
                        drivingTakeoverSlider >= 1.00
                            ? "101% (100% SF 接管)"
                            : (drivingTakeoverSlider <= 0.01 ? "0% (純神經網路)" : String(format: "%.0f%%", drivingTakeoverSlider * 100.0))
                    )
                    .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.mint)
                }

                Slider(
                    value: $drivingTakeoverSlider,
                    in: 0.0...1.01,
                    step: 0.01
                ) { editing in
                    if !editing {
                        let ood = drivingTakeoverSlider >= 1.00
                            ? 1.01
                            : (drivingTakeoverSlider <= 0.01 ? 0.0 : max(0.0, drivingTakeoverSlider - 0.02))
                        if V3FSMGraphCatalog.applyDrivingTakeover(
                            model: model,
                            takeoverActConf: drivingTakeoverSlider,
                            takeoverOodConf: ood
                        ) {
                            sliderSavedNote = "✓ 已熱注入 JSContext"
                        }
                    }
                }
                .controlSize(.small)

                HStack(spacing: 5) {
                    Button("🚀 100% SF") {
                        drivingTakeoverSlider = 1.01
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 1.01, takeoverOodConf: 1.01) {
                            sliderSavedNote = "✓ 100% SF 接管"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.mint)
                    .controlSize(.mini)

                    Button("⚖️ 80% 混合") {
                        drivingTakeoverSlider = 0.80
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 0.80, takeoverOodConf: 0.78) {
                            sliderSavedNote = "✓ 80% 低信心接管"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                    .controlSize(.mini)

                    Button("🧠 純神經") {
                        drivingTakeoverSlider = 0.0
                        if V3FSMGraphCatalog.applyDrivingTakeover(model: model, takeoverActConf: 0.0, takeoverOodConf: 0.0) {
                            sliderSavedNote = "✓ 純神經網路"
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.purple)
                    .controlSize(.mini)
                }

                if node.id == "opt_a_toggle_shield" {
                    HStack(spacing: 6) {
                        Text("巡航油門 R2")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.secondary)
                        Slider(value: $corridorCruiseR2Slider, in: 0.25...1.00, step: 0.05) { editing in
                            if !editing {
                                _ = V3FSMGraphCatalog.applyNodeParam(
                                    model: model,
                                    nodeId: "opt_a_toggle_shield",
                                    key: "corridorCruiseR2",
                                    value: corridorCruiseR2Slider
                                )
                                sliderSavedNote = "✓ 已更新巡航 R2"
                            }
                        }
                        .controlSize(.mini)
                        Text(String(format: "%.2f", corridorCruiseR2Slider))
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.green)
                            .frame(width: 34, alignment: .trailing)
                    }
                } else if node.id == "qte_lockpick" || node.id == "switch_seat" {
                    let paramKey = (node.id == "qte_lockpick") ? "weakScore" : "matchScore"
                    let paramTitle = (node.id == "qte_lockpick") ? "R環匹配門檻 weakScore" : "換座匹配門檻 matchScore"
                    HStack(spacing: 6) {
                        Text(paramTitle)
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(.secondary)
                        Slider(value: $secondaryParamSlider, in: 0.35...0.92, step: 0.01) { editing in
                            if !editing {
                                _ = V3FSMGraphCatalog.applyNodeParam(
                                    model: model,
                                    nodeId: node.id,
                                    key: paramKey,
                                    value: secondaryParamSlider
                                )
                                sliderSavedNote = "✓ 已更新 \(paramKey)"
                            }
                        }
                        .controlSize(.mini)
                        Text(String(format: "%.2f", secondaryParamSlider))
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.yellow)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }
            .padding(7)
            .background(V3SyncedPalette.deepWell)
            .cornerRadius(6)

            HStack(spacing: 6) {
                Text(node.file)
                    .font(.system(size: 8.8, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                if !sliderSavedNote.isEmpty {
                    Text(sliderSavedNote)
                        .font(.system(size: 9.0, weight: .bold))
                        .foregroundColor(.green)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                Button {
                    V3FSMGraphCatalog.openBrowserGraphEditor()
                } label: {
                    Text("🌐 瀏覽器開啟完整節點編輯器")
                        .font(.system(size: 10, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
            }
        }
        .padding(9)
        .background(V3SyncedPalette.well)
        .cornerRadius(8)
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.yellow.opacity(0.45), lineWidth: 1.0)
        )
        .onAppear {
            syncSliders(nodeId: node.id, thresholds: thresholds, nodeParams: nodeParams)
        }
        .onChange(of: node.id) { _, newId in
            syncSliders(nodeId: newId, thresholds: thresholds, nodeParams: nodeParams)
        }
    }

    private func syncSliders(
        nodeId: String,
        thresholds: (actConf: Double, oodConf: Double, cruiseR2: Double),
        nodeParams: [String: Any]?
    ) {
        drivingTakeoverSlider = thresholds.actConf
        corridorCruiseR2Slider = thresholds.cruiseR2
        if nodeId == "qte_lockpick" {
            secondaryParamSlider = V3FSMGraphCatalog.extractDouble(nodeParams?["weakScore"], fallback: 0.66)
        } else if nodeId == "switch_seat" {
            secondaryParamSlider = V3FSMGraphCatalog.extractDouble(nodeParams?["matchScore"], fallback: 0.62)
        }
        sliderSavedNote = ""
    }
}

// MARK: - 6C. Tab 2 Dynamic Container-Responsive SF/GF Live Call Graph Card (3 Modes + Drag-Pan + Pinch/Button Zoom)

struct V3MinimalFSMCallGraphCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    let onlyLitFilter: Bool
    var onOpenFullScreenDebug: (() -> Void)? = nil

    @AppStorage("v3.callGraphLayoutMode") private var layoutModeRaw: String = V3CallGraphLayoutMode.adaptiveTiers.rawValue
    @State private var selectedNodeId: String? = "opt_a_toggle_shield"
    @State private var zoom: CGFloat = 1.0
    @State private var isFitMode: Bool = true
    @State private var panOffset: CGSize = .zero
    @State private var measuredCardWidth: CGFloat = 460

    private var layoutMode: V3CallGraphLayoutMode {
        V3CallGraphLayoutMode(rawValue: layoutModeRaw) ?? .adaptiveTiers
    }

    var body: some View {
        let snap = V3GraphRuntimeSnapshot.capture(model: model, out: out)
        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let idealViewportH = V3CallGraphLayoutEngine.recommendedCardViewportHeight(
            mode: layoutMode,
            availWidth: measuredCardWidth,
            snap: snap
        )

        V3SyncedCard(accent: snap.emergencyStop ? .red : .cyan) {
            VStack(alignment: .leading, spacing: 8) {
                // Row 1: Title + Zoom (− / Fit / +) + Full-Window Workbench & Web Editor Buttons
                HStack(spacing: 6) {
                    Text("🕸️ SF / GF 即時呼叫圖")
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundColor(.cyan)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    zoomControlCluster

                    if let onOpenFullScreenDebug {
                        Button(action: onOpenFullScreenDebug) {
                            HStack(spacing: 3) {
                                Image(systemName: "arrow.up.left.and.arrow.down.right")
                                    .font(.system(size: 9.5, weight: .bold))
                                Text("全畫面")
                                    .font(.system(size: 10, weight: .bold))
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.small)
                        .help("展開全畫面自適應 Call Graph + 即時轉移時間軸 + K6 攔截檢查器")
                    }

                    Button {
                        V3FSMGraphCatalog.openBrowserGraphEditor()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "globe")
                                .font(.system(size: 9.5))
                            Text("網頁")
                                .font(.system(size: 9.5, weight: .bold))
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.mint)
                    .controlSize(.small)
                    .help("於瀏覽器開啟完整網頁版節點編輯器")
                }

                // Row 2: 3-Mode Hierarchical Layout Switcher Pills (`📐 自適應階層` / `🧬 縱向脊柱` / `🎯 聚焦執行中`)
                HStack(spacing: 5) {
                    ForEach(V3CallGraphLayoutMode.allCases) { mode in
                        let isActive = (layoutMode == mode)
                        Button {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.84)) {
                                layoutModeRaw = mode.rawValue
                                panOffset = .zero
                                isFitMode = true
                                zoom = 1.0
                            }
                        } label: {
                            Text(mode.pillTitle)
                                .font(.system(size: 10.0, weight: .bold))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .frame(maxWidth: .infinity)
                                .background(
                                    isActive
                                        ? Color.cyan.opacity(0.28)
                                        : Color.white.opacity(0.06)
                                )
                                .foregroundColor(isActive ? .cyan : .white.opacity(0.78))
                                .cornerRadius(6)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6)
                                        .stroke(
                                            isActive ? Color.cyan.opacity(0.75) : Color.white.opacity(0.08),
                                            lineWidth: isActive ? 1.1 : 0.7
                                        )
                                )
                        }
                        .buttonStyle(.plain)
                        .help(mode.helpSummary)
                    }
                }

                // Row 3: Legend + Live Status Row
                HStack(spacing: 8) {
                    legendChip(symbol: "━━►", label: "CALL", color: .cyan)
                    legendChip(symbol: "◄┈┈", label: "RETURN", color: .green)
                    legendChip(symbol: "↺", label: "LOOP", color: .yellow)
                    legendChip(symbol: "╍╍►", label: "K3回饋", color: .orange)
                    Spacer(minLength: 4)
                    Text(
                        snap.emergencyStop
                            ? "🔴 \(snap.stopReason)"
                            : (snap.active
                                ? "🟢 深度 \(max(1, snap.activeStackCanonical.count)) · #\(snap.stepCount) (\(String(format: "%.2fms", snap.lastStepMs)))"
                                : "⚪ 待命")
                    )
                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(snap.emergencyStop ? .red : (snap.active ? .mint : .secondary))
                    .lineLimit(1)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(V3SyncedPalette.well)
                .cornerRadius(6)

                // Dynamic GeometryReader Call Graph Canvas (Zero passive scrollbars; direct background click-drag pan!)
                GeometryReader { outerGeo in
                    V3InteractiveCallGraphViewport(
                        snap: snap,
                        layoutMode: layoutMode,
                        onlyLitFilter: onlyLitFilter,
                        zoom: $zoom,
                        isFitMode: $isFitMode,
                        panOffset: $panOffset,
                        selectedNodeId: $selectedNodeId
                    )
                    .onAppear {
                        if outerGeo.size.width > 100 {
                            measuredCardWidth = outerGeo.size.width
                        }
                    }
                    .onChange(of: outerGeo.size.width) { _, newW in
                        if newW > 100 && abs(newW - measuredCardWidth) > 2 {
                            measuredCardWidth = newW
                        }
                    }
                }
                .frame(height: idealViewportH)
                .animation(.spring(response: 0.28, dampingFraction: 0.84), value: idealViewportH)
                .background(V3SyncedPalette.deepWell)
                .cornerRadius(8)
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.cyan.opacity(0.28), lineWidth: 1.0)
                )

                // Live `recentTransitions` & `callCounts` Debug Log Strip
                debugTransitionsAndCountsStrip(snap: snap)

                // Click-to-Expand Inline Node Detail & Live Override Tuner Card
                if let selId = selectedNodeId,
                   let selNode = V3FSMGraphCatalog.nodes.first(where: { $0.id == selId }) {
                    V3CallGraphNodeInspectorPanel(
                        model: model,
                        node: selNode,
                        snap: snap,
                        overrides: overrides,
                        allowClose: true,
                        onClose: { selectedNodeId = nil }
                    )
                }
            }
        }
    }

    private var zoomControlCluster: some View {
        let is100 = !isFitMode && abs(zoom - 1.0) < 0.02
        return HStack(spacing: 2) {
            Button {
                withAnimation(.spring(response: 0.22, dampingFraction: 0.85)) {
                    isFitMode = false
                    zoom = max(V3InteractiveCallGraphViewport.minZoom, zoom - 0.15)
                }
            } label: {
                Text("−")
                    .font(.system(size: 11, weight: .black, design: .monospaced))
                    .frame(width: 20, height: 20)
                    .background(Color.white.opacity(0.07))
                    .foregroundColor(.white.opacity(0.88))
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .help("縮小畫布")

            Button {
                withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
                    panOffset = .zero
                    isFitMode = true
                    zoom = 1.0
                }
            } label: {
                Text("🎯 Fit")
                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .frame(height: 20)
                    .background(isFitMode ? Color.cyan.opacity(0.28) : Color.white.opacity(0.07))
                    .foregroundColor(isFitMode ? .cyan : .secondary)
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .help("自動縮放完整圖譜適應視窗（亦可雙擊畫布背景）")

            Button {
                withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
                    isFitMode = false
                    zoom = 1.0
                    panOffset = .zero
                }
            } label: {
                Text("100%")
                    .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 5)
                    .frame(height: 20)
                    .background(is100 ? Color.mint.opacity(0.26) : Color.white.opacity(0.07))
                    .foregroundColor(is100 ? .mint : .secondary)
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .help("100% 可讀比例（可滑鼠拖曳平移檢視所有節點）")

            Button {
                withAnimation(.spring(response: 0.22, dampingFraction: 0.85)) {
                    isFitMode = false
                    zoom = min(V3InteractiveCallGraphViewport.maxZoom, zoom + 0.15)
                }
            } label: {
                Text("+")
                    .font(.system(size: 11, weight: .black, design: .monospaced))
                    .frame(width: 20, height: 20)
                    .background(Color.white.opacity(0.07))
                    .foregroundColor(.white.opacity(0.88))
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .help("放大畫布")
        }
    }

    private func legendChip(symbol: String, label: String, color: Color) -> some View {
        HStack(spacing: 3.5) {
            Text(symbol)
                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                .foregroundColor(color)
            Text(label)
                .font(.system(size: 9.5, weight: .semibold))
                .foregroundColor(.white.opacity(0.86))
        }
    }

    private func debugTransitionsAndCountsStrip(snap: V3GraphRuntimeSnapshot) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("📡 即時 CALL / RETURN / LOOP 除錯軌跡")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.mint)

                let topCounts = snap.callCounts
                    .filter { $0.value > 0 }
                    .sorted { $0.value > $1.value }
                    .prefix(4)
                ForEach(Array(topCounts), id: \.key) { item in
                    Text("\(item.key)#\(item.value)")
                        .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.yellow.opacity(0.16))
                        .foregroundColor(.yellow)
                        .cornerRadius(3.5)
                }

                Spacer(minLength: 4)

                Text("K6:\(snap.activeMaskStage) · 攔截 \(snap.k6BlockedCount)")
                    .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                    .foregroundColor(snap.k6BlockedCount > 0 ? .orange : .purple)
            }

            if !snap.recentTransitions.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 5) {
                        ForEach(Array(snap.recentTransitions.suffix(8).reversed())) { ev in
                            let isRet = ev.type.contains("ret")
                            let isLoop = ev.type.contains("loop")
                            let col: Color = isRet ? .green : (isLoop ? .yellow : .cyan)
                            let text: String = {
                                if isLoop {
                                    return "[\(ev.step)] ↺ \(ev.to.isEmpty ? ev.from : ev.to) (\(ev.reason))"
                                } else if isRet {
                                    return "[\(ev.step)] ◄── RETURN \(ev.from) → \(ev.to) : \(ev.reason.isEmpty ? "ok" : ev.reason)"
                                } else {
                                    return "[\(ev.step)] CALL \(ev.from) ──► \(ev.to)"
                                }
                            }()
                            Text(text)
                                .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(col.opacity(0.18))
                                .foregroundColor(col)
                                .cornerRadius(4)
                        }
                    }
                }
            } else {
                let chain = snap.activeStackCanonical.isEmpty
                    ? "\(snap.entrySkill.isEmpty ? "main_loop" : snap.entrySkill) (待命)"
                    : snap.activeStackCanonical.joined(separator: " ➔ ")
                Text("呼叫鏈: \(chain) · Tag: \(snap.lastTag.isEmpty ? "neural_passthrough" : snap.lastTag)")
                    .font(.system(size: 9.2, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(V3SyncedPalette.well)
        .cornerRadius(6)
    }
}

// MARK: - 7. Full-Window `1180×800+` Live Call Graph Debug Workbench Overlay

struct V3FullWindowCallGraphDebugView: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool
    @Binding var isPresented: Bool

    @AppStorage("v3.callGraphLayoutMode") private var layoutModeRaw: String = V3CallGraphLayoutMode.adaptiveTiers.rawValue
    @State private var selectedNodeId: String? = "opt_a_toggle_shield"
    @State private var zoom: CGFloat = 1.0
    @State private var isFitMode: Bool = true
    @State private var panOffset: CGSize = .zero
    @State private var onlyLitFilter: Bool = false

    private var layoutMode: V3CallGraphLayoutMode {
        V3CallGraphLayoutMode(rawValue: layoutModeRaw) ?? .adaptiveTiers
    }

    var body: some View {
        let snap = V3GraphRuntimeSnapshot.capture(model: model, out: out)
        let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: model.resolvedProjectDir())
        let maskSpec = V3FSMGraphCatalog.stageMaskSpec(for: snap.activeMaskStage, overrides: overrides)
        let is100 = !isFitMode && abs(zoom - 1.0) < 0.02

        VStack(spacing: 0) {
            // Top Full-Window Debug Toolbar
            HStack(spacing: 9) {
                HStack(spacing: 6) {
                    Text("🕸️ Minimal FSM 全畫面呼叫圖除錯工作台")
                        .font(.system(size: 13.5, weight: .bold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                    Text(snap.active ? "🟢 LIVE 60Hz · #\(snap.stepCount)" : (snap.emergencyStop ? "🔴 急停 \(snap.stopReason)" : "⚪ 待命"))
                        .font(.system(size: 10.2, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background((snap.emergencyStop ? Color.red : (snap.active ? Color.green : Color.gray)).opacity(0.24))
                        .foregroundColor(snap.emergencyStop ? .red : (snap.active ? .mint : .secondary))
                        .cornerRadius(5)
                }

                // 3-Mode Hierarchical Layout Switcher Pills
                HStack(spacing: 4) {
                    ForEach(V3CallGraphLayoutMode.allCases) { mode in
                        let isActive = (layoutMode == mode)
                        Button {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.84)) {
                                layoutModeRaw = mode.rawValue
                                panOffset = .zero
                                isFitMode = true
                                zoom = 1.0
                            }
                        } label: {
                            Text(mode.pillTitle)
                                .font(.system(size: 10.2, weight: .bold))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3.5)
                                .background(isActive ? Color.cyan.opacity(0.30) : Color.white.opacity(0.07))
                                .foregroundColor(isActive ? .cyan : .white.opacity(0.82))
                                .cornerRadius(5)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 5)
                                        .stroke(isActive ? Color.cyan.opacity(0.75) : Color.white.opacity(0.08), lineWidth: 0.9)
                                )
                        }
                        .buttonStyle(.plain)
                        .help(mode.helpSummary)
                    }
                }

                // Live Active Call Stack Breadcrumb in Toolbar
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        let stack = snap.activeStackCanonical.isEmpty
                            ? [snap.entrySkill.isEmpty ? "main_loop" : snap.entrySkill]
                            : snap.activeStackCanonical
                        ForEach(Array(stack.enumerated()), id: \.offset) { idx, sk in
                            Text(V3FSMGraphCatalog.loopingSkills.contains(sk) ? "\(sk) ↺" : sk)
                                .font(.system(size: 10.0, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2.5)
                                .background(idx == stack.count - 1 ? Color.mint.opacity(0.26) : Color.cyan.opacity(0.16))
                                .foregroundColor(.white)
                                .cornerRadius(4)
                            if idx < stack.count - 1 {
                                Text("➔")
                                    .font(.system(size: 9.5, weight: .bold))
                                    .foregroundColor(.cyan)
                            }
                        }
                    }
                }

                Spacer(minLength: 6)

                // Zoom Controls (− / 🎯 Fit / 100% / +)
                HStack(spacing: 3) {
                    Button {
                        withAnimation(.spring(response: 0.22, dampingFraction: 0.85)) {
                            isFitMode = false
                            zoom = max(V3InteractiveCallGraphViewport.minZoom, zoom - 0.15)
                        }
                    } label: {
                        Text("−")
                            .font(.system(size: 11.5, weight: .black, design: .monospaced))
                            .frame(width: 22, height: 22)
                            .background(Color.white.opacity(0.08))
                            .foregroundColor(.white)
                            .cornerRadius(4.5)
                    }
                    .buttonStyle(.plain)

                    Button {
                        withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
                            panOffset = .zero
                            isFitMode = true
                            zoom = 1.0
                        }
                    } label: {
                        Text("🎯 Fit")
                            .font(.system(size: 10.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 8)
                            .frame(height: 22)
                            .background(isFitMode ? Color.cyan.opacity(0.32) : Color.white.opacity(0.08))
                            .foregroundColor(isFitMode ? .cyan : .white.opacity(0.82))
                            .cornerRadius(4.5)
                    }
                    .buttonStyle(.plain)
                    .help("自動縮放完整圖譜適應視窗 (亦可雙擊畫布背景)")

                    Button {
                        withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
                            isFitMode = false
                            zoom = 1.0
                            panOffset = .zero
                        }
                    } label: {
                        Text("100%")
                            .font(.system(size: 10.0, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 7)
                            .frame(height: 22)
                            .background(is100 ? Color.mint.opacity(0.28) : Color.white.opacity(0.08))
                            .foregroundColor(is100 ? .mint : .white.opacity(0.82))
                            .cornerRadius(4.5)
                    }
                    .buttonStyle(.plain)
                    .help("100% 原始可讀比例 (拖曳背景平移全圖)")

                    Button {
                        withAnimation(.spring(response: 0.22, dampingFraction: 0.85)) {
                            isFitMode = false
                            zoom = min(V3InteractiveCallGraphViewport.maxZoom, zoom + 0.15)
                        }
                    } label: {
                        Text("+")
                            .font(.system(size: 11.5, weight: .black, design: .monospaced))
                            .frame(width: 22, height: 22)
                            .background(Color.white.opacity(0.08))
                            .foregroundColor(.white)
                            .cornerRadius(4.5)
                    }
                    .buttonStyle(.plain)
                }

                Button {
                    onlyLitFilter.toggle()
                } label: {
                    Text(onlyLitFilter ? "✨ 僅亮燈:ON" : "✨ 僅看亮燈")
                        .font(.system(size: 10.2, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(onlyLitFilter ? .yellow : .gray)
                .controlSize(.small)

                Button {
                    V3FSMGraphCatalog.openBrowserGraphEditor()
                } label: {
                    Text("🌐 網頁編輯器")
                        .font(.system(size: 10.2, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .controlSize(.small)

                Button {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        isPresented = false
                    }
                } label: {
                    Label("返回雙欄畫面", systemImage: "xmark.circle.fill")
                        .font(.system(size: 11, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(Color(red: 0.056, green: 0.076, blue: 0.122))

            Divider().background(Color.white.opacity(0.14))

            // Side-by-Side: Dynamic Container-Responsive Drag-Pan Call Graph Stage (Left) + Live Debug Inspector Column (Right 384pt)
            HStack(spacing: 0) {
                V3InteractiveCallGraphViewport(
                    snap: snap,
                    layoutMode: layoutMode,
                    onlyLitFilter: onlyLitFilter,
                    zoom: $zoom,
                    isFitMode: $isFitMode,
                    panOffset: $panOffset,
                    selectedNodeId: $selectedNodeId
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(V3SyncedPalette.deepWell)

                Divider().background(Color.white.opacity(0.14))

                // Right Debug Inspector Column (380pt)
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 10) {
                        // 1. Live xPU Strip
                        V3LiveXPUStripView(model: model, out: out)

                        // 2. Selected Node Inline Override & Threshold Tuner
                        if let selId = selectedNodeId,
                           let selNode = V3FSMGraphCatalog.nodes.first(where: { $0.id == selId }) {
                            V3CallGraphNodeInspectorPanel(
                                model: model,
                                node: selNode,
                                snap: snap,
                                overrides: overrides,
                                allowClose: false
                            )
                        }

                        // 2B. Live `cv.match` Visual Feature Hit Card
                        V3LiveCVMatchHitCard(
                            minimalFSMStatus: model.minimalFSM.statusDictionary(),
                            lastTag: snap.lastTag
                        )

                        // 3. GF K6 Hard Action Mask & Blocked-Input Inspector
                        V3SyncedCard(accent: snap.k6BlockedCount > 0 ? .orange : .purple) {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text("🛡️ GF K6 動作遮罩攔截檢查器")
                                        .font(.system(size: 11.5, weight: .bold))
                                        .foregroundColor(.purple)
                                    Spacer()
                                    Text("階段: \(maskSpec.stage)")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundColor(.white)
                                }

                                HStack(spacing: 6) {
                                    Text("累計攔截 \(snap.k6BlockedCount) 次 (\(snap.k6BlockedTicks) ticks)")
                                        .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                                        .foregroundColor(snap.k6BlockedCount > 0 ? .orange : .mint)
                                    Spacer()
                                    Text("Tag: \(snap.lastTag.isEmpty ? "none" : snap.lastTag)")
                                        .font(.system(size: 9.2, design: .monospaced))
                                        .foregroundColor(.cyan)
                                        .lineLimit(1)
                                }

                                if !snap.lastMaskedInputs.isEmpty {
                                    HStack(spacing: 4) {
                                        Text("本幀剝除:")
                                            .font(.system(size: 9.2, weight: .bold))
                                            .foregroundColor(.red)
                                        ForEach(snap.lastMaskedInputs, id: \.self) { item in
                                            Text(item)
                                                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                                                .padding(.horizontal, 5)
                                                .padding(.vertical, 1.5)
                                                .background(Color.red.opacity(0.24))
                                                .foregroundColor(.red)
                                                .cornerRadius(3.5)
                                        }
                                    }
                                }
                            }
                        }

                        // 4. Live `recentTransitions` Timeline & `callCounts` Leaderboard
                        V3SyncedCard(accent: .mint) {
                            VStack(alignment: .leading, spacing: 7) {
                                HStack {
                                    Text("📡 recentTransitions 即時時間軸")
                                        .font(.system(size: 11.5, weight: .bold))
                                        .foregroundColor(.mint)
                                    Spacer()
                                    Text("最近 \(snap.recentTransitions.count) 筆")
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }

                                if !snap.callCounts.isEmpty {
                                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 4) {
                                        ForEach(snap.callCounts.sorted(by: { $0.value > $1.value }), id: \.key) { k, v in
                                            HStack {
                                                Text(k)
                                                    .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                                                    .foregroundColor(.white.opacity(0.88))
                                                    .lineLimit(1)
                                                Spacer(minLength: 2)
                                                Text("#\(v)")
                                                    .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                                    .foregroundColor(.yellow)
                                            }
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 3.5)
                                            .background(V3SyncedPalette.deepWell)
                                            .cornerRadius(4.5)
                                        }
                                    }
                                }

                                Divider().background(Color.white.opacity(0.08))

                                if snap.recentTransitions.isEmpty {
                                    Text("尚無跨 SF 呼叫/回傳事件（啟動 AI 後即時記錄 CALL / RETURN / LOOP）")
                                        .font(.system(size: 9.5))
                                        .foregroundColor(.secondary)
                                } else {
                                    VStack(alignment: .leading, spacing: 4) {
                                        ForEach(Array(snap.recentTransitions.reversed())) { ev in
                                            let isRet = ev.type.contains("ret")
                                            let isLoop = ev.type.contains("loop")
                                            let col: Color = isRet ? .green : (isLoop ? .yellow : .cyan)
                                            HStack(spacing: 5) {
                                                Text("#\(ev.step)")
                                                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                                    .foregroundColor(.secondary)
                                                    .frame(width: 42, alignment: .leading)
                                                Text(isLoop ? "↺ LOOP" : (isRet ? "◄── RET" : "CALL ──►"))
                                                    .font(.system(size: 8.8, weight: .black, design: .monospaced))
                                                    .foregroundColor(col)
                                                    .frame(width: 58, alignment: .leading)
                                                Text(
                                                    isLoop
                                                        ? "\(ev.to.isEmpty ? ev.from : ev.to) · \(ev.reason)"
                                                        : "\(ev.from) → \(ev.to)\(ev.reason.isEmpty ? "" : " (\(ev.reason))")"
                                                )
                                                .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                                                .foregroundColor(.white.opacity(0.92))
                                                .lineLimit(1)
                                                Spacer(minLength: 0)
                                            }
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 4)
                                            .background(col.opacity(0.10))
                                            .cornerRadius(4.5)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .padding(10)
                }
                .frame(width: 384)
                .background(Color(red: 0.048, green: 0.064, blue: 0.102))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(red: 0.035, green: 0.048, blue: 0.078))
    }
}

// MARK: - 5. 1-Minute 1 Hz CPU-Style Live Expected-Score Sparkline Card (`V(t) ∈ [0, 100]`)

public struct V3LiveVitalityScoreCard: View {
    public let snapshot: V3LiveVitalitySnapshot
    public var isHumanTakeover: Bool

    @State private var survivalPulse: Bool = false

    public init(snapshot: V3LiveVitalitySnapshot, isHumanTakeover: Bool = false) {
        self.snapshot = snapshot
        self.isHumanTakeover = isHumanTakeover
    }

    private static let greenCol = Color(red: 0.14, green: 0.86, blue: 0.46)
    private static let amberCol = Color(red: 0.98, green: 0.68, blue: 0.16)
    private static let redCol = Color(red: 0.96, green: 0.28, blue: 0.34)
    private static let cyanCol = Color(red: 0.16, green: 0.84, blue: 0.98)
    private static let mutedLabelCol = Color(red: 0.68, green: 0.76, blue: 0.86)
    private static let dimAxisCol = Color(red: 0.58, green: 0.67, blue: 0.79)

    private var scoreColor: Color {
        if snapshot.liveScore >= 70.0 { return Self.greenCol }
        if snapshot.liveScore >= 40.0 { return Self.amberCol }
        return Self.redCol
    }

    private var slopeDisplay: (text: String, color: Color) {
        let s = snapshot.liveScoreSlope10s
        if s >= 1.5 {
            return (String(format: "▲ +%.1f", s), Self.greenCol)
        } else if s <= -1.5 {
            return (String(format: "▼ %.1f", s), Self.redCol)
        } else {
            return (String(format: "▶ %+.1f", s), Self.mutedLabelCol)
        }
    }

    private var needsSurvivalBanner: Bool {
        snapshot.liveScore < 40.0 || snapshot.survivalRecommended
    }

    public var body: some View {
        let col = scoreColor
        let slope = slopeDisplay
        let scoreInt = Int(snapshot.liveScore.rounded())
        let pts = snapshot.liveScoreHistory60.isEmpty
            ? [snapshot.liveScore]
            : snapshot.liveScoreHistory60

        V3SyncedCard(accent: snapshot.scoreDropAlert ? Self.redCol : col) {
            VStack(alignment: .leading, spacing: 7) {
                // Header: Title + Reason Pill + Big Score Badge + 10s Slope
                HStack(alignment: .center, spacing: 6) {
                    VStack(alignment: .leading, spacing: 3.5) {
                        HStack(spacing: 5) {
                            Text("📈 即時戰力預期曲線")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundColor(col)
                                .lineLimit(1)
                            Text("60s · 1Hz")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(Color.white.opacity(0.10))
                                .foregroundColor(Self.mutedLabelCol)
                                .cornerRadius(4)
                            if isHumanTakeover {
                                Text("🎮 手把")
                                    .font(.system(size: 8.2, weight: .bold))
                                    .padding(.horizontal, 4.5)
                                    .padding(.vertical, 1.5)
                                    .background(Color.orange.opacity(0.22))
                                    .foregroundColor(.orange)
                                    .cornerRadius(4)
                            }
                        }

                        // Live Chinese Reason Pill
                        Text(snapshot.liveScoreReasonZh)
                            .font(.system(size: 9.5, weight: .bold))
                            .foregroundColor(.white.opacity(0.96))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(col.opacity(0.18))
                            .overlay(
                                Capsule().stroke(col.opacity(0.55), lineWidth: 0.9)
                            )
                            .clipShape(Capsule())
                            .lineLimit(1)
                    }

                    Spacer(minLength: 4)

                    // Right: Big Live Score Badge + 10s Slope
                    HStack(alignment: .center, spacing: 7) {
                        VStack(alignment: .trailing, spacing: 2) {
                            HStack(spacing: 2) {
                                Text(slope.text)
                                    .font(.system(size: 9.8, weight: .heavy, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(slope.color)
                                Text("/10s")
                                    .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                                    .foregroundColor(Self.dimAxisCol)
                            }
                            Text(String(format: "raw %.0f", snapshot.liveScoreRaw))
                                .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(Self.dimAxisCol)
                        }

                        HStack(alignment: .lastTextBaseline, spacing: 1.5) {
                            Text("\(scoreInt)")
                                .font(.system(size: 22, weight: .black, design: .rounded))
                                .monospacedDigit()
                                .foregroundColor(col)
                            Text("/100")
                                .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                .foregroundColor(Self.mutedLabelCol)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(col.opacity(0.14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 7)
                                .stroke(col.opacity(0.62), lineWidth: 1.2)
                        )
                        .cornerRadius(7)
                    }
                }

                // macOS Activity-Monitor CPU-Style 60s Sparkline Plot (Pure Vector Canvas, 0% Metal GPU)
                VStack(spacing: 3) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 7)
                            .fill(V3SyncedPalette.deepWell)
                        RoundedRectangle(cornerRadius: 7)
                            .stroke(Color.white.opacity(0.10), lineWidth: 1)

                        Canvas { ctx, size in
                            let leftPad: CGFloat = 25
                            let rightPad: CGFloat = 8
                            let topPad: CGFloat = 7
                            let bottomPad: CGFloat = 7
                            let plotW = max(10, size.width - leftPad - rightPad)
                            let plotH = max(10, size.height - topPad - bottomPad)

                            func yFor(_ val: Double) -> CGFloat {
                                let clamped = max(0.0, min(100.0, val))
                                return topPad + plotH * CGFloat(1.0 - clamped / 100.0)
                            }

                            let y100 = yFor(100)
                            let y70 = yFor(70)
                            let y40 = yFor(40)
                            let y0 = yFor(0)

                            // Subtle zone bands (>70 healthy green tint, <40 danger red tint)
                            ctx.fill(
                                Path(CGRect(x: leftPad, y: y100, width: plotW, height: y70 - y100)),
                                with: .color(Self.greenCol.opacity(0.045))
                            )
                            ctx.fill(
                                Path(CGRect(x: leftPad, y: y40, width: plotW, height: y0 - y40)),
                                with: .color(Self.redCol.opacity(0.055))
                            )

                            // Vertical 15s time grid lines (-60s, -45s, -30s, -15s, NOW)
                            for q in 0...4 {
                                let gx = leftPad + plotW * CGFloat(q) / 4.0
                                var vLine = Path()
                                vLine.move(to: CGPoint(x: gx, y: y100))
                                vLine.addLine(to: CGPoint(x: gx, y: y0))
                                ctx.stroke(
                                    vLine,
                                    with: .color(Color.white.opacity(q == 4 ? 0.14 : 0.06)),
                                    style: StrokeStyle(lineWidth: 0.75)
                                )
                            }

                            // Horizontal top/bottom bounds
                            for yb in [y100, y0] {
                                var hLine = Path()
                                hLine.move(to: CGPoint(x: leftPad, y: yb))
                                hLine.addLine(to: CGPoint(x: leftPad + plotW, y: yb))
                                ctx.stroke(hLine, with: .color(Color.white.opacity(0.08)), lineWidth: 0.75)
                            }

                            // Dashed threshold lines: Y=70 (green) & Y=40 (red)
                            var thr70 = Path()
                            thr70.move(to: CGPoint(x: leftPad, y: y70))
                            thr70.addLine(to: CGPoint(x: leftPad + plotW, y: y70))
                            ctx.stroke(
                                thr70,
                                with: .color(Self.greenCol.opacity(0.62)),
                                style: StrokeStyle(lineWidth: 1.0, dash: [4, 3])
                            )

                            var thr40 = Path()
                            thr40.move(to: CGPoint(x: leftPad, y: y40))
                            thr40.addLine(to: CGPoint(x: leftPad + plotW, y: y40))
                            ctx.stroke(
                                thr40,
                                with: .color(Self.redCol.opacity(0.68)),
                                style: StrokeStyle(lineWidth: 1.0, dash: [4, 3])
                            )

                            // Y-axis micro-labels (100, 70, 40, 0)
                            let yTicks: [(String, CGFloat, Color)] = [
                                ("100", y100, Color.white.opacity(0.45)),
                                ("70", y70, Self.greenCol.opacity(0.88)),
                                ("40", y40, Self.redCol.opacity(0.92)),
                                ("0", y0, Color.white.opacity(0.42))
                            ]
                            for (lbl, yy, c) in yTicks {
                                let resolved = ctx.resolve(
                                    Text(lbl)
                                        .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                                        .foregroundColor(c)
                                )
                                ctx.draw(resolved, at: CGPoint(x: leftPad - 4, y: yy), anchor: .trailing)
                            }

                            // Right-aligned 60-slot curve (-60s → NOW)
                            let maxSlots = 60
                            let count = min(maxSlots, pts.count)
                            let slice = Array(pts.suffix(count))
                            var cgPts: [CGPoint] = []
                            cgPts.reserveCapacity(count)
                            for i in 0..<count {
                                let slot = (maxSlots - count) + i
                                let x = leftPad + plotW * CGFloat(slot) / CGFloat(maxSlots - 1)
                                let y = yFor(slice[i])
                                cgPts.append(CGPoint(x: x, y: y))
                            }

                            if cgPts.count >= 2 {
                                var linePath = Path()
                                linePath.move(to: cgPts[0])
                                for p in cgPts.dropFirst() {
                                    linePath.addLine(to: p)
                                }

                                var fillPath = linePath
                                fillPath.addLine(to: CGPoint(x: cgPts[cgPts.count - 1].x, y: y0))
                                fillPath.addLine(to: CGPoint(x: cgPts[0].x, y: y0))
                                fillPath.closeSubpath()

                                ctx.fill(
                                    fillPath,
                                    with: .linearGradient(
                                        Gradient(colors: [
                                            col.opacity(0.38),
                                            col.opacity(0.14),
                                            col.opacity(0.02)
                                        ]),
                                        startPoint: CGPoint(x: 0, y: y100),
                                        endPoint: CGPoint(x: 0, y: y0)
                                    )
                                )

                                // Outer glow stroke + sharp core stroke
                                ctx.stroke(
                                    linePath,
                                    with: .color(col.opacity(0.26)),
                                    style: StrokeStyle(lineWidth: 5.0, lineCap: .round, lineJoin: .round)
                                )
                                ctx.stroke(
                                    linePath,
                                    with: .color(col),
                                    style: StrokeStyle(lineWidth: 2.0, lineCap: .round, lineJoin: .round)
                                )
                            }

                            // Glowing endpoint beacon at NOW
                            if let lastPt = cgPts.last {
                                let halo = Path(ellipseIn: CGRect(x: lastPt.x - 6, y: lastPt.y - 6, width: 12, height: 12))
                                ctx.fill(halo, with: .color(col.opacity(0.30)))
                                let dot = Path(ellipseIn: CGRect(x: lastPt.x - 3, y: lastPt.y - 3, width: 6, height: 6))
                                ctx.fill(dot, with: .color(.white))
                                ctx.stroke(dot, with: .color(col), lineWidth: 1.6)
                            }
                        }
                    }
                    .frame(height: 92)

                    // X-axis timeline labels (-60s → NOW)
                    HStack {
                        Text("-60s")
                        Spacer()
                        Text("-45s")
                        Spacer()
                        Text("-30s")
                        Spacer()
                        Text("-15s")
                        Spacer()
                        Text("NOW")
                            .foregroundColor(Self.cyanCol)
                            .fontWeight(.bold)
                    }
                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                    .foregroundColor(Self.dimAxisCol)
                    .padding(.leading, 25)
                    .padding(.trailing, 4)
                }

                // Bottom row: Component sub-scores + Survival SF Pulse Indicator
                HStack(spacing: 5) {
                    Text(String(format: "進度 %.0f/60", snapshot.sProgress))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.cyan)
                    Text("·")
                        .foregroundColor(Self.dimAxisCol)
                    Text(String(format: "安全 %.0f/25", snapshot.sSafety))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(.mint)
                    Text("·")
                        .foregroundColor(Self.dimAxisCol)
                    Text(String(format: "階段 %.0f/15", snapshot.sStage))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(Color(red: 0.78, green: 0.58, blue: 0.98))

                    if snapshot.pStall > 0.5 {
                        Text(String(format: "懲罰 -%.0f", snapshot.pStall))
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(Self.redCol)
                    }
                    if snapshot.survivalBounce > 0.5 {
                        Text(String(format: "+%.0f 反彈", snapshot.survivalBounce))
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(Self.greenCol)
                    }

                    Spacer(minLength: 4)

                    if needsSurvivalBanner {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(Self.redCol)
                                .frame(width: 6, height: 6)
                                .opacity(survivalPulse ? 1.0 : 0.35)
                            Text("🛡️ 建議觸發活命 SF")
                                .font(.system(size: 8.8, weight: .heavy))
                                .foregroundColor(.white)
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2.5)
                        .background(Self.redCol.opacity(survivalPulse ? 0.42 : 0.22))
                        .overlay(
                            Capsule().stroke(Self.redCol.opacity(0.85), lineWidth: 1)
                        )
                        .clipShape(Capsule())
                        .onAppear {
                            withAnimation(.easeInOut(duration: 0.85).repeatForever(autoreverses: true)) {
                                survivalPulse = true
                            }
                        }
                    }
                }

                // Diagnostic Alert Banner when V(t) < 30 continuously >= 15s
                if snapshot.scoreDropAlert {
                    HStack(spacing: 6) {
                        Text("🚨 連續低分警報")
                            .font(.system(size: 9.2, weight: .black))
                            .foregroundColor(.white)
                        Text("V(t) < 30 已持續 \(snapshot.consecutiveLowSec)s · 疑似卡死/落水/誤開選單，請觸發活命 SF")
                            .font(.system(size: 8.8, weight: .semibold))
                            .foregroundColor(Color(red: 1.0, green: 0.84, blue: 0.84))
                            .lineLimit(2)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Self.redCol.opacity(0.24))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(Self.redCol.opacity(0.75), lineWidth: 1)
                    )
                    .cornerRadius(6)
                }
            }
        }
    }
}
