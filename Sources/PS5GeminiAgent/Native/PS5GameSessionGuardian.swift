import Foundation

/// Deterministic screen-domain classification & step planner for the dedicated
/// "PS5 Non-Gameplay → Return to GTA 6" Guardian Loop (`PS5GameSessionGuardian`).
///
/// Designed so the main gameplay AI NEVER mashes sticks or triggers Watchdog on
/// PS5 OS screens (Home / Trophies / Store / News / Control Center) or GTA 6 title/pause screens.
public enum PS5ScreenDomain: String, Codable, Sendable, Equatable {
    case gta6Gameplay       = "gta6_gameplay"
    case ps5TrophiesSubpage = "ps5_trophies_or_subpage"
    case ps5StoreOrNews     = "ps5_store_or_news"
    case ps5ControlCenter   = "ps5_control_center"
    case ps5Home            = "ps5_home"
    case gta6PauseMenu      = "gta6_pause_menu"
    case gta6TitleScreen    = "gta6_title_screen"
    case gta6Loading        = "gta6_loading"
    case unknown            = "unknown"

    public var isPS5OS: Bool {
        switch self {
        case .ps5TrophiesSubpage, .ps5StoreOrNews, .ps5ControlCenter, .ps5Home:
            return true
        default:
            return false
        }
    }

    public var displayZh: String {
        switch self {
        case .gta6Gameplay:       return "🎮 GTA 6 遊戲畫面"
        case .ps5TrophiesSubpage: return "🏆 PS5 獎盃/子選單"
        case .ps5StoreOrNews:     return "🛒 PS5 商店/廣告覆蓋"
        case .ps5ControlCenter:   return "⚙️ PS5 控制中心"
        case .ps5Home:            return "🏠 PS5 主頁/歡迎中心"
        case .gta6PauseMenu:      return "⏸️ GTA 6 暫停選單"
        case .gta6TitleScreen:    return "🎬 GTA 6 標題畫面"
        case .gta6Loading:        return "⏳ GTA 6 讀取中"
        case .unknown:            return "❓ 未知畫面"
        }
    }
}

public struct PS5GuardianStepRecord: Codable, Sendable, Identifiable {
    public let id: Int
    public let tSec: Double
    public let domain: String
    public let vlmScreen: String
    public let action: String
    public let reasonZh: String
    public let latencyMs: Double
}

public struct PS5GuardianVLMResponse: Codable, Sendable {
    public let screen_type: String
    public let gta6_tile_highlighted: Bool
    public let action: String
    public let reason_zh: String
    public let latency_ms: Double
}

public struct PS5GuardianDecision: Sendable, Equatable {
    public let domain: PS5ScreenDomain
    public let action: String   // "done" | "circle" | "cross" | "ps" | "dpad_up" | "dpad_down" | "dpad_left" | "dpad_right" | "options" | "wait"
    public let reasonZh: String
    public let confirmedGameplay: Bool
}

public enum PS5GameSessionGuardianEngine {

    /// Fast deterministic OCR-based PS5 OS vs GTA 6 screen domain detector.
    /// Runs at 2–5Hz inside gameplay loop with ~0.1ms CPU cost to catch accidental exits to PS5 OS immediately!
    public static func detectDomainFromOCR(
        ocrLines: [String],
        topRightTexts: [String],
        hasGameplayHUD: Bool
    ) -> PS5ScreenDomain {
        let joined = (ocrLines + topRightTexts).joined(separator: " ")
        let upper = joined.uppercased()

        // 1. PS5 Trophies / Sort / Subpages (strongest unmistakable PS5 OS markers)
        let trophyMarkers = ["所有獎盃", "隱藏的獎盃", "排序方式", "遊戲預設值", "珍貴度", "未贏取", "獲得日期", "白金", "已獲得", "TROPHIES"]
        if trophyMarkers.contains(where: { joined.contains($0) || upper.contains($0) }) {
            return .ps5TrophiesSubpage
        }

        // 2. PS5 Store / Sale Ad / Official News Overlay
        let storeMarkers = ["PLAYSTATION STORE", "SAVE UP TO", "官方最新消息", "PS PLUS", "EARLY ACCESS", "LORDS OF THE FALLEN", "DYING LIGHT"]
        if storeMarkers.contains(where: { upper.contains($0) || joined.contains($0) }) {
            return .ps5StoreOrNews
        }

        // 3. PS5 Control Center (bottom bar / Switcher / Activity Cards over game)
        let ccMarkers = ["切換器", "PS5操作提示", "傑森與露西亞", "遊戲基地", "控制中心"]
        if ccMarkers.contains(where: { joined.contains($0) }) {
            return .ps5ControlCenter
        }

        // 4. PS5 Home Screen / Welcome Hub (XMB)
        let hasClock = upper.contains("PM") || upper.contains("AM")
        let homeMarkers = ["歡迎中心", "電池電量", "主機儲存", "最近遊玩", "玩遊戲", "繼續遊戲", "媒體"]
        let homeHits = homeMarkers.filter { joined.contains($0) }.count
        if homeHits >= 2 || (homeHits >= 1 && (hasClock || joined.contains("遊戲") || upper.contains("GRAND THEFT AUTO VI"))) {
            return .ps5Home
        }
        // Top-right PS5 system clock (e.g. "PM9:07") without any GTA 6 gameplay HUD -> PS5 OS overlay!
        if hasClock && !hasGameplayHUD && !joined.contains("$") && !joined.contains("英尺") && !joined.contains("英里") {
            return .ps5ControlCenter
        }

        // 5. GTA 6 Title Screen / Story Mode Menu
        if (joined.contains("故事模式") || joined.contains("按任意鍵")) && !hasGameplayHUD {
            return .gta6TitleScreen
        }

        // 6. GTA 6 Pause / Map Menu
        let pauseMarkers = ["設定目的地", "移除目的地", "重新置中", "統計資料", "簡報", "線上模式", "返回遊戲"]
        if pauseMarkers.contains(where: { joined.contains($0) }) {
            return .gta6PauseMenu
        }

        if hasGameplayHUD {
            return .gta6Gameplay
        }
        return .unknown
    }

    /// Grounded decision engine fusing deterministic OCR classification with local Qwen2.5-VL-3B visual diagnosis.
    /// Anti-hallucination rule: NEVER accept VLM `gta6_gameplay` if deterministic OCR detects PS5 OS keywords!
    public static func decideNextStep(
        ocrLines: [String],
        topRightTexts: [String],
        hasGameplayHUD: Bool,
        vlm: PS5GuardianVLMResponse?,
        stepIndex: Int,
        consecutiveSameDomain: Int,
        homeRightScans: Int
    ) -> PS5GuardianDecision {
        let ocrDomain = detectDomainFromOCR(ocrLines: ocrLines, topRightTexts: topRightTexts, hasGameplayHUD: hasGameplayHUD)
        let joined = (ocrLines + topRightTexts).joined(separator: " ")
        let upper = joined.uppercased()
        let vlmDomain = vlm.flatMap { PS5ScreenDomain(rawValue: $0.screen_type) } ?? .unknown

        // Rule 1: Hard OCR Override — if OCR unmistakably sees PS5 OS, NEVER let VLM claim gta6_gameplay!
        let effectiveDomain: PS5ScreenDomain
        if ocrDomain.isPS5OS {
            effectiveDomain = ocrDomain
        } else if ocrDomain == .gta6PauseMenu || ocrDomain == .gta6TitleScreen {
            effectiveDomain = ocrDomain
        } else if vlmDomain != .unknown {
            effectiveDomain = vlmDomain
        } else {
            effectiveDomain = ocrDomain
        }

        // Rule 2: Confirm we are genuinely back in live GTA 6 gameplay!
        if effectiveDomain == .gta6Gameplay && !ocrDomain.isPS5OS && ocrDomain != .gta6PauseMenu {
            return PS5GuardianDecision(
                domain: .gta6Gameplay,
                action: "done",
                reasonZh: "✅ 已視覺＋OCR 確認回到 GTA 6 即時遊玩畫面",
                confirmedGameplay: true
            )
        }

        // Rule 3: PS5 Trophies / Subpage / Store Ad -> Circle backs out; if stuck >= 3 steps, toggle PS button!
        if effectiveDomain == .ps5TrophiesSubpage || effectiveDomain == .ps5StoreOrNews {
            if consecutiveSameDomain >= 3 {
                return PS5GuardianDecision(
                    domain: effectiveDomain,
                    action: "ps",
                    reasonZh: "🔘 連按 ○ 仍停留在 \(effectiveDomain.displayZh) → 按 PS 鍵切換回主頁/控制中心",
                    confirmedGameplay: false
                )
            }
            return PS5GuardianDecision(
                domain: effectiveDomain,
                action: "circle",
                reasonZh: "↩️ 偵測到 \(effectiveDomain.displayZh) → 按 ○ 返回上一層",
                confirmedGameplay: false
            )
        }

        // Rule 4: PS5 Control Center overlay
        if effectiveDomain == .ps5ControlCenter {
            // If Switcher is open and GTA 6 is highlighted, press Cross; otherwise press PS once to dismiss overlay!
            if (joined.contains("繼續遊戲") || (vlm?.gta6_tile_highlighted == true && joined.contains("切換器"))) {
                return PS5GuardianDecision(
                    domain: .ps5ControlCenter,
                    action: "cross",
                    reasonZh: "🎮 控制中心已對準 GTA 6 → 按 × 立即切回遊戲",
                    confirmedGameplay: false
                )
            }
            if consecutiveSameDomain >= 2 {
                return PS5GuardianDecision(
                    domain: .ps5ControlCenter,
                    action: "circle",
                    reasonZh: "↩️ 控制中心持續顯示 → 按 ○ 關閉覆蓋層",
                    confirmedGameplay: false
                )
            }
            return PS5GuardianDecision(
                domain: .ps5ControlCenter,
                action: "ps",
                reasonZh: "🔘 偵測到 PS5 控制中心覆蓋層 → 按 PS 鍵關閉並回到遊戲",
                confirmedGameplay: false
            )
        }

        // Rule 5: PS5 Home Screen / Welcome Hub
        // On PS5 Home, pressing Circle (○) ONCE always snaps focus cleanly onto the game icon row (歡迎中心),
        // whether the cursor was trapped on top tabs ("遊戲"/"媒體") OR down inside widgets ("獎盃"/"電池電量")!
        if effectiveDomain == .ps5Home {
            let seesPlayOrResume = joined.contains("繼續遊戲") || joined.contains("玩遊戲")
            let seesGTA6Title = upper.contains("GRAND THEFT AUTO VI") || joined.contains("俠盜獵車手")
            let onWelcomeHub = joined.contains("歡迎中心") && !seesPlayOrResume

            if seesPlayOrResume && (seesGTA6Title || vlm?.gta6_tile_highlighted == true) {
                return PS5GuardianDecision(
                    domain: .ps5Home,
                    action: "cross",
                    reasonZh: "🚀 PS5 主頁已選中 Grand Theft Auto VI（\(joined.contains("繼續遊戲") ? "繼續遊戲" : "玩遊戲")）→ 按 × 立即進入 GTA 6！",
                    confirmedGameplay: false
                )
            }
            if homeRightScans == 0 && consecutiveSameDomain == 0 {
                return PS5GuardianDecision(
                    domain: .ps5Home,
                    action: "circle",
                    reasonZh: "↩️ PS5 主頁先按 ○ 將焦點歸位至上方遊戲圖示列（歡迎中心）",
                    confirmedGameplay: false
                )
            }
            if onWelcomeHub || !(vlm?.gta6_tile_highlighted ?? false) {
                // Sweep right across the top game bar (tile 1 is usually GTA 6!), then wrap left if needed
                let dir = (homeRightScans < 7) ? "dpad_right" : "dpad_left"
                return PS5GuardianDecision(
                    domain: .ps5Home,
                    action: dir,
                    reasonZh: dir == "dpad_right"
                        ? "➡️ PS5 主頁遊戲列向右尋找 Grand Theft Auto VI 圖示（第 \(homeRightScans + 1) 格）"
                        : "⬅️ 向左回掃 PS5 主頁遊戲列尋找 Grand Theft Auto VI 圖示",
                    confirmedGameplay: false
                )
            }
            // VLM says GTA 6 tile is highlighted -> press Cross!
            return PS5GuardianDecision(
                domain: .ps5Home,
                action: "cross",
                reasonZh: "🚀 VLM 確認焦點已對準 GTA 6 → 按 × 進入遊戲",
                confirmedGameplay: false
            )
        }

        // Rule 6: GTA 6 Pause / Map Menu -> Circle to resume gameplay
        if effectiveDomain == .gta6PauseMenu {
            let act = (consecutiveSameDomain >= 3) ? "options" : "circle"
            return PS5GuardianDecision(
                domain: .gta6PauseMenu,
                action: act,
                reasonZh: act == "options" ? "⏯️ 連按 ○ 未退出暫停選單 → 按 OPTIONS 返回遊戲" : "↩️ 偵測到 GTA 6 暫停選單 → 按 ○ 返回即時遊玩",
                confirmedGameplay: false
            )
        }

        // Rule 7: GTA 6 Title Screen -> Cross to enter Story Mode
        if effectiveDomain == .gta6TitleScreen {
            return PS5GuardianDecision(
                domain: .gta6TitleScreen,
                action: "cross",
                reasonZh: "▶️ 偵測到 GTA 6 標題畫面 → 按 × 進入故事模式",
                confirmedGameplay: false
            )
        }

        // Rule 8: Loading -> Wait cleanly
        if effectiveDomain == .gta6Loading {
            return PS5GuardianDecision(
                domain: .gta6Loading,
                action: "wait",
                reasonZh: "⏳ GTA 6 載入中，保持靜止等待進入世界",
                confirmedGameplay: false
            )
        }

        // Fallback: use VLM action or safe Circle
        let fallbackAct = vlm?.action ?? (stepIndex % 3 == 2 ? "ps" : "circle")
        return PS5GuardianDecision(
            domain: .unknown,
            action: fallbackAct == "done" ? "wait" : fallbackAct,
            reasonZh: vlm?.reason_zh ?? "🔍 畫面未確認為 GTA 6 → 嘗試 \(fallbackAct) 恢復遊戲畫面",
            confirmedGameplay: false
        )
    }
}

/// Deterministic vehicle-exit policy when approaching a marked robbery store by car.
/// Prevents S0-FSM driving cruise from driving past the storefront or wedging in alleys once within 48m!
public enum RobStoreArrivalPolicy {
    public static func shouldBrakeAndExitVehicle(
        goalMode: String,
        cashGoalReached: Bool,
        inVehicle: Bool,
        gpsDistanceMeters: Double?,
        wantedStars: Int
    ) -> Bool {
        guard goalMode == "rob_store", !cashGoalReached, inVehicle, wantedStars == 0 else { return false }
        guard let dist = gpsDistanceMeters, dist >= 0.0, dist <= 48.0 else { return false }
        return true
    }
}

/// Deterministic Bug2 obstacle-detour scheduler with strict post-detour sprint cooldown so
/// Bug2 NEVER re-triggers back-to-back without first letting top-compass sprint run!
public struct RobStoreBug2Tracker: Sendable {
    public var anchorM: Double = -1.0
    public var anchorAt: TimeInterval = 0
    public var detourUntil: TimeInterval = 0
    public var detourDir: Double = 1.0
    public var wasInDetour: Bool = false

    public init() {}

    public mutating func reset() {
        anchorM = -1.0
        anchorAt = 0
        detourUntil = 0
        wasInDetour = false
    }

    /// Returns `(inDetour, remainingSec, dir)`.
    public mutating func update(
        now: TimeInterval,
        distM: Double,
        openL: Double,
        openR: Double,
        stallWindowSec: Double = 7.0,
        detourDurationSec: Double = 6.5
    ) -> (inDetour: Bool, remainingSec: Double, dir: Double) {
        if distM >= 9998.0 {
            return (false, 0, detourDir)
        }
        if now < detourUntil {
            wasInDetour = true
            let rem = detourUntil - now
            if rem < (detourDurationSec - 2.5) && anchorM > 0 && distM <= anchorM - 12.0 {
                detourUntil = 0
                wasInDetour = false
                anchorM = distM
                anchorAt = now
                return (false, 0, detourDir)
            }
            return (true, rem, detourDir)
        }
        if wasInDetour {
            // Just finished a detour -> reset anchor & give normal compass sprint a full fresh stallWindowSec!
            wasInDetour = false
            anchorM = distM
            anchorAt = now
            return (false, 0, detourDir)
        }
        if anchorM < 0 || distM <= anchorM - 5.0 {
            anchorM = distM
            anchorAt = now
            return (false, 0, detourDir)
        }
        if (now - anchorAt) >= stallWindowSec {
            detourUntil = now + detourDurationSec
            wasInDetour = true
            if abs(openR - openL) >= 0.08 {
                detourDir = (openR >= openL) ? 1.0 : -1.0
            } else {
                detourDir = -detourDir
            }
            anchorM = distM
            anchorAt = now
            return (true, detourDurationSec, detourDir)
        }
        return (false, 0, detourDir)
    }
}
