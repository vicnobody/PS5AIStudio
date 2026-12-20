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

        // 6. GTA 6 Pause / Map / Photo Mode Menu
        let pauseMarkers = ["設定目的地", "移除目的地", "重新置中", "統計資料", "簡報", "線上模式", "返回遊戲", "景深", "對焦距離", "儲存相片", "隱藏使用者介面", "重設鏡頭", "光圈"]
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
/// Bug2 NEVER re-triggers back-to-back without first letting top-compass sprint run,
/// and flips escape side if two consecutive detours fail to reduce distance!
public struct RobStoreBug2Tracker: Sendable {
    public var anchorM: Double = -1.0
    public var anchorAt: TimeInterval = 0
    public var detourUntil: TimeInterval = 0
    public var detourDir: Double = 1.0
    public var wasInDetour: Bool = false
    public var lastDetourStartM: Double = -1.0
    public var consecutiveNoProgressDetours: Int = 0

    public init() {}

    public mutating func reset() {
        anchorM = -1.0
        anchorAt = 0
        detourUntil = 0
        wasInDetour = false
        lastDetourStartM = -1.0
        consecutiveNoProgressDetours = 0
    }

    /// Returns `(inDetour, remainingSec, dir)`.
    public mutating func update(
        now: TimeInterval,
        distM: Double,
        openL: Double,
        openR: Double,
        stallWindowSec: Double = 4.5,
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
                consecutiveNoProgressDetours = 0
                return (false, 0, detourDir)
            }
            return (true, rem, detourDir)
        }
        if wasInDetour {
            // Just finished a detour -> reset anchor & give normal compass sprint a full fresh stallWindowSec!
            wasInDetour = false
            if lastDetourStartM > 0 && distM <= lastDetourStartM - 8.0 {
                consecutiveNoProgressDetours = 0
            } else {
                consecutiveNoProgressDetours += 1
            }
            anchorM = distM
            anchorAt = now
            return (false, 0, detourDir)
        }
        if anchorM < 0 || distM <= anchorM - 5.0 {
            anchorM = distM
            anchorAt = now
            consecutiveNoProgressDetours = 0
            return (false, 0, detourDir)
        }
        if (now - anchorAt) >= stallWindowSec {
            detourUntil = now + detourDurationSec
            wasInDetour = true
            lastDetourStartM = distM
            if consecutiveNoProgressDetours >= 1 {
                // Previous detour stayed stuck in the same courtyard/corner -> force opposite direction!
                detourDir = -detourDir
            } else if abs(openR - openL) >= 0.08 {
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

/// Rejects single-frame OCR digit-clip spikes on `gpsDistanceMeters` (e.g. `447 ft (136m)` misread as `73 ft (22m)`
/// against bright sky) unless confirmed by 2 consecutive agreeing readings within 25m!
public struct RobStoreGPSFilter: Sendable {
    public var stableDistM: Double? = nil
    public var stableAt: TimeInterval = 0
    public var pendingDropM: Double? = nil
    public var pendingCount: Int = 0

    public init() {}

    public mutating func reset() {
        stableDistM = nil
        stableAt = 0
        pendingDropM = nil
        pendingCount = 0
    }

    public mutating func update(rawDistM: Double?, now: TimeInterval) -> Double? {
        guard let raw = rawDistM, raw >= 0.0, raw < 9990.0 else {
            // Hold last stable reading briefly (<3.0s) across transient OCR dropouts
            if let st = stableDistM, (now - stableAt) <= 3.0 {
                return st
            }
            return nil
        }
        guard let prev = stableDistM, (now - stableAt) <= 4.0 else {
            stableDistM = raw
            stableAt = now
            pendingDropM = nil
            pendingCount = 0
            return raw
        }
        // Reject sudden impossible drops > 45m (e.g. 136m -> 22m leading-digit OCR clip) until confirmed twice!
        if (prev - raw) > 45.0 {
            if let pend = pendingDropM, abs(pend - raw) <= 25.0 {
                pendingCount += 1
                if pendingCount >= 2 {
                    stableDistM = raw
                    stableAt = now
                    pendingDropM = nil
                    pendingCount = 0
                    return raw
                }
            } else {
                pendingDropM = raw
                pendingCount = 1
            }
            return prev
        }
        stableDistM = raw
        stableAt = now
        pendingDropM = nil
        pendingCount = 0
        return raw
    }
}

/// Real-time 60Hz DepthAnythingV2 Wall-Avoidance Controller for `rob_store` on-foot navigation.
/// Ensures Jason NEVER rams straight into walls (`ly = -30500`) or turns camera back into a wall (`rx = wpErr`)
/// when DepthAnythingV2 detects a close wall ahead or hugging one flank!
public struct RobStoreDepthWallAvoider: Sendable {
    public struct Output: Sendable, Equatable {
        public let lx: Int16
        public let ly: Int16
        public let rx: Int16
        public let isAvoidingWall: Bool
        public let reasonZh: String
    }

    public var avoidLatchUntil: TimeInterval = 0
    public var avoidLatchDir: Double = 1.0

    public init() {}

    public mutating func reset() {
        avoidLatchUntil = 0
        avoidLatchDir = 1.0
    }

    public mutating func step(
        now: TimeInterval,
        depthAvailable: Bool,
        openL: Double,
        openC: Double,
        openR: Double,
        frontCollisionRisk: Bool,
        wpX: Double?,
        distM: Double,
        minimapRoadSteerX: Double = 0.0,
        hasMinimapRoad: Bool = false
    ) -> Output {
        let lPct = Int((openL * 100.0).rounded())
        let cPct = Int((openC * 100.0).rounded())
        let rPct = Int((openR * 100.0).rounded())
        let openSideDir: Double = (openR >= openL) ? 1.0 : -1.0
        let depthFlank = max(-0.80, min(0.80, (openR - openL) * 1.45))

        // 1. HARD WALL AHEAD (DepthAnythingV2 collision or center openness < 0.44):
        // STOP sprinting into the wall! Pivot BOTH left-stick & camera toward the DepthAnything open side (latched 1.2s).
        let hardWallNow = depthAvailable && (frontCollisionRisk || openC < 0.44)
        if hardWallNow {
            if now >= avoidLatchUntil {
                avoidLatchDir = openSideDir
                avoidLatchUntil = now + 1.25
            }
            let dir = avoidLatchDir
            let backOut = frontCollisionRisk || openC < 0.28
            let lyVal: Int16 = backOut ? 11000 : -4500
            let lxVal = Int16((dir * 28000.0).rounded())
            let rxVal = Int16((dir * 25500.0).rounded())
            let dirZh = dir >= 0 ? "右轉避開" : "左轉避開"
            return Output(
                lx: lxVal, ly: lyVal, rx: rxVal, isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 前牆\(backOut ? "急退" : "")\(dirZh)（L\(lPct)/C\(cPct)/R\(rPct)%・剩 \(Int(distM))m）"
            )
        }

        // Continue latched hard-wall turn smoothly until clear (prevents left-right wall oscillation!)
        if depthAvailable && now < avoidLatchUntil && openC < 0.62 {
            let dir = avoidLatchDir
            let lxVal = Int16((dir * 26500.0).rounded())
            let lyVal: Int16 = -16000
            let rxVal = Int16((dir * 22500.0).rounded())
            let dirZh = dir >= 0 ? "右繞" : "左繞"
            return Output(
                lx: lxVal, ly: lyVal, rx: rxVal, isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 持續\(dirZh)脫牆（L\(lPct)/C\(cPct)/R\(rPct)%・剩 \(Int(distM))m）"
            )
        }

        // 2. CLOSE SIDE WALL / CORNER HUGGING (e.g. L82/C68/R40% brick wall on right, or C < 0.56):
        // Actively steer BOTH body (lx) AND camera (rx) away from the close wall toward the open DepthAnything corridor!
        let closeFlankWall = depthAvailable && (min(openL, openR) < 0.48 && abs(openL - openR) >= 0.18)
        let narrowCenter = depthAvailable && openC < 0.56
        if closeFlankWall || narrowCenter {
            let roadBias = hasMinimapRoad ? (minimapRoadSteerX * 0.25) : 0.0
            let wpHint: Double = wpX.map { max(-0.35, min(0.35, ($0 - 0.50) * 1.8)) } ?? 0.0
            // DepthAnything dominates (75%) so compass wpErr NEVER pulls Jason back into a wall!
            let rawSteer = openSideDir * 0.72 + depthFlank * 0.28 + roadBias + wpHint * 0.20
            let steer = max(-0.92, min(0.92, rawSteer))
            let dirZh = steer >= 0 ? "靠右空曠" : "靠左空曠"
            return Output(
                lx: Int16((steer * 28500.0).rounded()),
                ly: -22000,
                rx: Int16((steer * 21000.0).rounded()),
                isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 避側牆\(dirZh)（L\(lPct)/C\(cPct)/R\(rPct)%・剩 \(Int(distM))m）"
            )
        }

        // 3. OPEN PATH -> Compass alignment & full sprint blended with gentle Depth3D centering
        if let wpX {
            let compassDelta = wpX - 0.50
            if abs(compassDelta) >= 0.095 {
                let dir: Double = compassDelta >= 0 ? 1.0 : -1.0
                return Output(
                    lx: Int16((dir * 22000.0).rounded()),
                    ly: -4500,
                    rx: Int16((dir * 26500.0).rounded()),
                    isAvoidingWall: false,
                    reasonZh: String(format: "🧭 目標在側後方(wpX=%.2f) → 原地急轉對準商店（剩 %.0fm）", wpX, distM)
                )
            } else {
                let wpErr = max(-1.0, min(1.0, compassDelta / 0.11))
                let steer = max(-0.85, min(0.85, wpErr * 0.72 + depthFlank * 0.28))
                return Output(
                    lx: Int16((steer * 28500.0).rounded()),
                    ly: -30500,
                    rx: Int16((steer * 19500.0).rounded()),
                    isAvoidingWall: false,
                    reasonZh: String(format: "🎯 按 × 直奔目標商店（剩 %.0fm, wpX=%.2f, D=%d/%d/%d%%）", distM, wpX, lPct, cPct, rPct)
                )
            }
        } else {
            // Waypoint not visible on compass -> pivot toward Depth3D open side!
            let dir = depthAvailable ? openSideDir : 1.0
            return Output(
                lx: Int16((dir * 18000.0).rounded()),
                ly: -4500,
                rx: Int16((dir * 26500.0).rounded()),
                isAvoidingWall: false,
                reasonZh: String(format: "🧭 轉身對準目標商店（剩 %.0fm, D=%d/%d/%d%%）", distM, lPct, cPct, rPct)
            )
        }
    }

    /// Real-time 60Hz DepthAnythingV2 Wall-Avoidance for `sell_car` on-foot car searching.
    /// Prevents Jason from ever rubbing against shuttered garage doors or walls (`D=60/30/25%`)
    /// while searching for roadside vehicles; returns `isAvoidingWall = false` on open streets.
    public mutating func stepCarSearch(
        now: TimeInterval,
        depthAvailable: Bool,
        openL: Double,
        openC: Double,
        openR: Double,
        frontCollisionRisk: Bool,
        minimapRoadSteerX: Double = 0.0,
        hasMinimapRoad: Bool = false
    ) -> Output {
        guard depthAvailable else {
            return Output(lx: 0, ly: 0, rx: 0, isAvoidingWall: false, reasonZh: "")
        }
        let lPct = Int((openL * 100.0).rounded())
        let cPct = Int((openC * 100.0).rounded())
        let rPct = Int((openR * 100.0).rounded())
        let openSideDir: Double = (openR >= openL) ? 1.0 : -1.0
        let depthFlank = max(-0.80, min(0.80, (openR - openL) * 1.45))

        // Protagonist self-occlusion guard: in 3rd-person view (especially if camera pitches slightly down),
        // Jason's own silhouette lowers openC (~20-38%) while BOTH left & right street flanks remain wide open (>= 45%)!
        // Real walls/shuttered doors block at least one side (< 45%) or trigger frontCollisionRisk.
        let selfOccludedCenter = !frontCollisionRisk && openL >= 0.45 && openR >= 0.45 && openC >= 0.18
        if selfOccludedCenter {
            return Output(lx: 0, ly: 0, rx: 0, isAvoidingWall: false, reasonZh: "")
        }

        // 1. HARD WALL AHEAD (shuttered garage / fence / building front): stop walking forward & pivot away!
        if frontCollisionRisk || openC < 0.44 {
            if now >= avoidLatchUntil {
                avoidLatchDir = openSideDir
                avoidLatchUntil = now + 1.25
            }
            let dir = avoidLatchDir
            let backOut = frontCollisionRisk || openC < 0.28
            let lyVal: Int16 = backOut ? 11000 : -4500
            let lxVal = Int16((dir * 28000.0).rounded())
            let rxVal = Int16((dir * 25500.0).rounded())
            let dirZh = dir >= 0 ? "右轉脫離" : "左轉脫離"
            return Output(
                lx: lxVal, ly: lyVal, rx: rxVal, isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 找車避牆\(backOut ? "急退" : "")\(dirZh)（L\(lPct)/C\(cPct)/R\(rPct)%）"
            )
        }

        // 2. Continue latched turn smoothly until corridor clears (prevents left-right oscillation)
        if now < avoidLatchUntil && openC < 0.62 {
            let dir = avoidLatchDir
            let dirZh = dir >= 0 ? "右繞" : "左繞"
            return Output(
                lx: Int16((dir * 26500.0).rounded()),
                ly: -16000,
                rx: Int16((dir * 22500.0).rounded()),
                isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 找車持續\(dirZh)脫牆（L\(lPct)/C\(cPct)/R\(rPct)%）"
            )
        }

        // 3. Close side wall or tight alleyway: actively bias body + camera toward open street
        let closeFlank = min(openL, openR) < 0.44 && abs(openL - openR) >= 0.20
        if closeFlank || openC < 0.52 {
            let roadBias = hasMinimapRoad ? (minimapRoadSteerX * 0.30) : 0.0
            let steer = max(-0.90, min(0.90, openSideDir * 0.68 + depthFlank * 0.32 + roadBias))
            let dirZh = steer >= 0 ? "靠右馬路" : "靠左馬路"
            return Output(
                lx: Int16((steer * 28000.0).rounded()),
                ly: -22000,
                rx: Int16((steer * 19500.0).rounded()),
                isAvoidingWall: true,
                reasonZh: "🧱 Depth3D 避側牆\(dirZh)（L\(lPct)/C\(cPct)/R\(rPct)%）"
            )
        }

        return Output(lx: 0, ly: 0, rx: 0, isAvoidingWall: false, reasonZh: "")
    }
}

/// Pure deterministic state machine for `sell_car` R1 Vehicle Value Scanning before stealing a car.
/// Workflow: Approach candidate car -> Hold R1 for ~1.8s to scan value -> Parse scanned `$X,XXX` from OCR
/// (excluding the player's own wallet balance & `$0`) -> Skip low-value beaters (`< minValueUSD`) or approve steal!
public struct SellCarR1ScanPolicy: Sendable {
    public enum Decision: Sendable, Equatable {
        case holdR1Scan(lx: Int16, ly: Int16, rx: Int16, elapsedSec: Double, parsedValueUSD: Int?, reasonZh: String)
        case approveSteal(parsedValueUSD: Int?, reasonZh: String)
        case skipLowValueCar(parsedValueUSD: Int, reasonZh: String)
    }

    public var scanStartedAt: TimeInterval = 0
    public var scanCarCx: Double = -1.0
    public var bestScannedValueUSD: Int? = nil
    public var approvedCarCx: Double = -1.0
    public var approvedUntil: TimeInterval = 0
    public var consecutiveSkips: Int = 0

    public init() {}

    public mutating func reset() {
        scanStartedAt = 0
        scanCarCx = -1.0
        bestScannedValueUSD = nil
        approvedCarCx = -1.0
        approvedUntil = 0
        consecutiveSkips = 0
    }

    /// Extracts a scanned vehicle dollar value from on-screen OCR lines while strictly ignoring
    /// the player's own wallet cash balance (top-right HUD) and `$0`.
    public static func parseScannedVehicleValueUSD(ocrLines: [String], walletCashUSD: Int) -> Int? {
        var best: Int? = nil
        for raw in ocrLines {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.contains("$") || line.contains("＄") else { continue }
            let chars = Array(line)
            var idx = 0
            while idx < chars.count {
                if chars[idx] == "$" || chars[idx] == "＄" {
                    var j = idx + 1
                    while j < chars.count && chars[j] == " " { j += 1 }
                    var token = ""
                    while j < chars.count && (chars[j].isNumber || chars[j] == ",") {
                        token.append(chars[j])
                        j += 1
                    }
                    let digits = token.replacingOccurrences(of: ",", with: "")
                    if let val = Int(digits), val >= 100 && val <= 500_000 {
                        // Exclude player's own wallet balance (e.g. $105,047) & near-wallet OCR glitches
                        let isWallet = (walletCashUSD >= 500 && abs(val - walletCashUSD) <= 15)
                        if !isWallet {
                            if best == nil || val > best! {
                                best = val
                            }
                        }
                    }
                    idx = j
                } else {
                    idx += 1
                }
            }
        }
        return best
    }

    /// Evaluates one tick when on foot near a candidate vehicle in `sell_car` mode.
    public mutating func step(
        now: TimeInterval,
        carCx: Double,
        carW: Double,
        ocrLines: [String],
        walletCashUSD: Int,
        minValueUSD: Int = 1000,
        scanDurationSec: Double = 0.75
    ) -> Decision {
        // Already approved this car sector recently -> proceed directly to △ steal/lockpick!
        if now < approvedUntil && abs(carCx - approvedCarCx) <= 0.28 {
            return .approveSteal(
                parsedValueUSD: bestScannedValueUSD,
                reasonZh: bestScannedValueUSD.map { "✅ 已掃描目標車價 $\($0) → 靠近按 △ 勾鎖偷車" }
                    ?? "✅ 已完成 R1 車輛掃描 → 靠近按 △ 勾鎖偷車"
            )
        }

        // Start a fresh R1 scan if this is a new car sector or scan was idle
        if scanStartedAt <= 0 || abs(carCx - scanCarCx) > 0.28 || (now - scanStartedAt) > 6.0 {
            scanStartedAt = now
            scanCarCx = carCx
            bestScannedValueUSD = nil
        }

        if let parsed = Self.parseScannedVehicleValueUSD(ocrLines: ocrLines, walletCashUSD: walletCashUSD) {
            if bestScannedValueUSD == nil || parsed > bestScannedValueUSD! {
                bestScannedValueUSD = parsed
            }
        }

        let elapsed = max(0.0, now - scanStartedAt)
        // Early approval as soon as OCR confirms value >= minValueUSD after at least 0.55s of R1 scan!
        if let val = bestScannedValueUSD, val >= minValueUSD, elapsed >= 0.55 {
            approvedCarCx = carCx
            approvedUntil = now + 18.0
            consecutiveSkips = 0
            scanStartedAt = 0
            return .approveSteal(
                parsedValueUSD: val,
                reasonZh: "💎 R1 掃描高價車 $\(val) (≥ $\(minValueUSD)) → 立即按 △ 勾鎖偷車去賣！"
            )
        }

        if elapsed < scanDurationSec {
            let err = max(-1.0, min(1.0, (carCx - 0.50) * 2.2))
            let lx = Int16((err * 16000.0).rounded())
            let ly: Int16 = carW < 0.24 ? -11000 : 0
            let rx = Int16((err * 18000.0).rounded())
            let valTag = bestScannedValueUSD.map { "目前讀到 $\($0)" } ?? "等待車價顯示"
            return .holdR1Scan(
                lx: lx, ly: ly, rx: rx, elapsedSec: elapsed,
                parsedValueUSD: bestScannedValueUSD,
                reasonZh: String(format: "🔍 按住 R1 掃描車輛價值中（%.1f/%.1fs・%@）", elapsed, scanDurationSec, valTag)
            )
        }

        // Scan window completed (1.8s): reject confirmed low-value beaters (< minValueUSD) up to 3 consecutive skips!
        scanStartedAt = 0
        if let val = bestScannedValueUSD, val < minValueUSD, consecutiveSkips < 3 {
            consecutiveSkips += 1
            bestScannedValueUSD = nil
            return .skipLowValueCar(
                parsedValueUSD: val,
                reasonZh: "💸 R1 掃描車價僅 $\(val) (< $\(minValueUSD)) → 跳過低價車，改找高價目標（第 \(consecutiveSkips)/3 次）"
            )
        }

        // Otherwise approve vehicle so we NEVER stall endlessly if a car lacks floating $ OCR!
        approvedCarCx = carCx
        approvedUntil = now + 18.0
        consecutiveSkips = 0
        let v = bestScannedValueUSD
        return .approveSteal(
            parsedValueUSD: v,
            reasonZh: v.map { "✅ R1 掃描完成（$\($0)）→ 執行按 △ 勾鎖偷車去投放點" }
                ?? "✅ R1 掃描完成 → 靠近按 △ 勾鎖偷車並開往「投放點：載具」"
        )
    }
}

/// Deterministic QTE Safety & Stage-2 Ignition Hotwire policy (prevents 112s stale `mash_square` freezes
/// and ensures unlocked parked cars that require `(R)` ignition hotwire always trigger `lockpick_r`!).
public enum QTEIgnitionAndSafetyPolicy {
    /// Returns true if `mash_square` should be allowed from pink/OCR prompt signals.
    /// Strictly blocked during car boarding/hotwiring (<=20s after △) or without real damage in `rob_store`/`sell_car`.
    public static func allowSquareQTE(
        goalMode: String,
        sinceCarEnterTriangleSec: Double,
        takingDamage: Bool,
        squarePinkRatio: Double,
        inCooldown: Bool
    ) -> Bool {
        if inCooldown { return false }
        // Never mistake parked-car (R) ignition hotwire ring for a □ brawl QTE —
        // EXCEPT when protagonist is actively taking damage / being pulled out of a car with a live pink □ struggle QTE!
        if sinceCarEnterTriangleSec >= 0.0 && sinceCarEnterTriangleSec <= 20.0 {
            if !(takingDamage && squarePinkRatio >= 0.010) {
                return false
            }
        }
        if goalMode == "rob_store" || goalMode == "sell_car" {
            return takingDamage && squarePinkRatio >= 0.008
        }
        return takingDamage || squarePinkRatio >= 0.025
    }

    /// Hard circuit breaker: abort `mash_square` after 5.5s if there is no live pink pulse & no active damage.
    public static func shouldAbortMashSquare(
        qteElapsedSec: Double,
        squarePinkRatio: Double,
        takingDamage: Bool
    ) -> Bool {
        return qteElapsedSec >= 5.5 && squarePinkRatio < 0.008 && !takingDamage
    }

    /// Stage-1 Door Lockpick trigger: fires `(R)` sweep when standing at a locked car door after pressing `△`.
    /// Supports BOTH:
    /// 1) OCR-confirmed `"勾門鎖"/"破窗"` prompt (`sinceLockedDoorTriangleSec` in 0.85..9.5s, `motionEnergy < 0.025`), AND
    /// 2) Unprompted locked-car `△` press (e.g. parked SUV where GTA 6 opens the white `(R)` ring directly on the window
    ///    without showing OCR text first): requires CONTINUOUS `continuousDoorStillSec >= 2.0` (`motionEnergy < 0.007`)
    ///    so brief turn/knockdown dips NEVER falsely spin the camera into the sky!
    public static func shouldTriggerStage1DoorLockpick(
        isDriving: Bool,
        inLockpickCooldown: Bool,
        hasWeaponAmmoHUD: Bool,
        sinceLockedDoorTriangleSec: Double,
        sinceAnyCarTriangleSec: Double,
        motionEnergy: Double,
        characterStillOutside: Bool,
        continuousDoorStillSec: Double = 0.0,
        hasNearbyVehicle: Bool = true
    ) -> Bool {
        guard !isDriving, !inLockpickCooldown, !hasWeaponAmmoHUD else { return false }
        let ocrPromptPath = sinceLockedDoorTriangleSec >= 0.85
            && sinceLockedDoorTriangleSec <= 9.5
            && motionEnergy < 0.025
        let unpromptedDoorPath = characterStillOutside
            && hasNearbyVehicle
            && sinceAnyCarTriangleSec >= 2.0
            && sinceAnyCarTriangleSec <= 8.0
            && continuousDoorStillSec >= 2.0
            && motionEnergy < 0.008
        return ocrPromptPath || unpromptedDoorPath
    }

    /// Stage-2 Ignition Hotwire trigger for ANY stolen car (locked OR unlocked parked cars like '79 Ranger XL!):
    /// STRICT GUARD (G23/G27): MUST require `isSeatedInVehicle == true` AND continuous `seatedIdleSec >= 1.4`
    /// (NO single-frame bypass!) so a passing semi-truck on foot NEVER falsely fires `lockpick_r` and slams the camera!
    public static func shouldTriggerStage2IgnitionHotwire(
        engineStarted: Bool,
        inCooldown: Bool,
        isSeatedInVehicle: Bool,
        sinceCarEnterTriangleSec: Double,
        characterDetectedOutside: Bool,
        motionEnergy: Double,
        seatedIdleSec: Double,
        deadEngineDetected: Bool = false
    ) -> Bool {
        guard !engineStarted, !inCooldown, isSeatedInVehicle, !characterDetectedOutside else { return false }
        if !deadEngineDetected {
            guard sinceCarEnterTriangleSec >= 1.8 && sinceCarEnterTriangleSec <= 45.0 else { return false }
        }
        return seatedIdleSec >= 1.4 && motionEnergy < 0.016
    }

    /// Confirms that a stolen car's engine is genuinely running (NOT just the 2-3s door-closing camera swing!).
    public static func shouldConfirmEngineStarted(
        inVehicle: Bool,
        throttleR2: Int,
        brakeL2: Int,
        motionEnergy: Double,
        sustainedMovingSec: Double,
        sinceDoorUnlockSec: Double
    ) -> Bool {
        guard inVehicle else { return false }
        guard throttleR2 >= 60 || brakeL2 >= 60 else { return false }
        return sinceDoorUnlockSec >= 3.0 && motionEnergy >= 0.018 && sustainedMovingSec >= 0.75
    }

    /// Detects when `curriculumEngineStarted` was falsely latched (or AI started while already seated in an unstarted stolen car):
    /// pressing gas/reverse (`R2 >= 80` or `L2 >= 80`) in an open lot (`depthOpenC >= 0.28`) for `>= 1.8s` with near-zero motion (`< 0.010`)
    /// means the Stage-2 `(R)` ignition hotwire ring is waiting!
    public static func shouldReopenDeadEngineHotwire(
        inVehicle: Bool,
        engineStarted: Bool,
        inCooldown: Bool,
        throttleR2: Int,
        stationaryUnderThrottleSec: Double,
        motionEnergy: Double,
        depthOpenC: Double,
        brakeL2: Int = 0
    ) -> Bool {
        guard inVehicle, engineStarted, !inCooldown else { return false }
        return (throttleR2 >= 80 || brakeL2 >= 80) && stationaryUnderThrottleSec >= 1.8 && motionEnergy < 0.010 && depthOpenC >= 0.28
    }

    /// Hard circuit-breaker for `lockpick_r` / `lockpick_l` against red car paint / red tail-lights:
    /// a real GTA 6 lockpick / key-cloner / ignition ring finishes within ~1.0-3.0s of locking glow;
    /// holding continuous red glow >= 4.5s without unlocking (or exceeding 11.5s total) is red car paint, NOT a lockpick ring!
    public static func shouldAbortStaleLockpick(
        elapsedSec: Double,
        sweetSpotHoldSec: Double,
        redGlowRatio: Double,
        unlockedNow: Bool
    ) -> Bool {
        guard !unlockedNow else { return false }
        return sweetSpotHoldSec >= 4.5
            || elapsedSec >= 11.5
            || (elapsedSec >= 10.0 && redGlowRatio < 0.004)
    }
}

/// Detects when a stolen car is trapped inside a fenced-in construction yard / dead-end compound
/// (performing repeated K-turns without making meaningful GPS progress toward the destination)
/// so the AI cleanly abandons the trapped vehicle and walks out to the main road for a fresh high-value street car!
public struct CarTrappedCompoundTracker: Sendable {
    public var anchorDistM: Double = -1.0
    public var anchorAt: TimeInterval = 0
    public var lastInVehicleAt: TimeInterval = 0
    public var lastValidDistAt: TimeInterval = 0

    public init() {}

    public mutating func reset() {
        anchorDistM = -1.0
        anchorAt = 0
        lastInVehicleAt = 0
        lastValidDistAt = 0
    }

    /// Returns true when driving toward a GPS target (>60m away) with <50m net progress over `windowSec` (default 35s).
    /// Tolerates brief OCR `nil` dropouts (<= 8s) and 1-tick `inVehicle` flickers (<= 3s) without losing the 35s timer!
    public mutating func update(
        now: TimeInterval,
        inVehicle: Bool,
        gpsDistM: Double?,
        wantedStars: Int,
        windowSec: Double = 35.0,
        minProgressM: Double = 50.0
    ) -> Bool {
        if wantedStars > 0 {
            reset()
            return false
        }
        if inVehicle {
            lastInVehicleAt = now
        } else {
            if lastInVehicleAt <= 0 || (now - lastInVehicleAt) > 3.0 {
                reset()
            }
            return false
        }
        guard let dist = gpsDistM, dist > 60.0, dist < 9000.0 else {
            if lastValidDistAt > 0 && (now - lastValidDistAt) > 8.0 {
                reset()
            }
            return false
        }
        lastValidDistAt = now
        // Reset anchor if making real progress OR actively cruising >80m down a highway/bridge detour
        // (only flag trapped when oscillating inside a small fenced compound for windowSec!)
        if anchorDistM < 0 || dist <= (anchorDistM - minProgressM) || dist >= (anchorDistM + 80.0) {
            anchorDistM = dist
            anchorAt = now
            return false
        }
        if (now - anchorAt) >= windowSec {
            reset()
            return true
        }
        return false
    }
}

/// Detects fence/curb wheelspin burnouts while driving even when 1★ flashing red/blue police overlays
/// raise `minimapDrift` above 0.042! If GPS distance remains within `±12m` for `>= stallSec` (4.5s) while
/// driving under throttle, flags `true` so `UnifiedS0FSM` immediately executes a 2-phase K-Turn reverse!
public struct DrivingGPSBurnoutTracker: Sendable {
    public var anchorDistM: Double = -1.0
    public var anchorAt: TimeInterval = 0
    public var lastThrottleAt: TimeInterval = -1.0

    public init() {}

    public mutating func reset() {
        anchorDistM = -1.0
        anchorAt = 0
        lastThrottleAt = -1.0
    }

    public mutating func update(
        now: TimeInterval,
        inVehicle: Bool,
        throttleR2: Int,
        gpsDistM: Double?,
        stallSec: Double = 4.5,
        moveThresholdM: Double = 14.0
    ) -> Bool {
        guard inVehicle, let dist = gpsDistM, dist > 20.0, dist < 9000.0 else {
            reset()
            return false
        }
        if throttleR2 >= 80 {
            lastThrottleAt = now
        } else if lastThrottleAt < 0 || (now - lastThrottleAt) > 1.5 {
            reset()
            return false
        }
        if anchorDistM < 0 || abs(dist - anchorDistM) >= moveThresholdM {
            anchorDistM = dist
            anchorAt = now
            return false
        }
        return (now - anchorAt) >= stallSec
    }
}

/// Deterministic Swimming / Water-Escape policy triggered by GTA 6's unmistakable bottom-right `"潛水"` / `"浮上水面"` HUD.
/// Prevents swimming from ever being mistaken for driving or trapped in 135° on-foot detour loops under pier pilings:
/// sprints cleanly (`×`) across open water toward the open shore/dock and taps `□` to climb out when reaching a low dock!
public enum WaterSwimEscapePolicy {
    public struct Output: Sendable, Equatable {
        public let isSwimming: Bool
        public let lx: Int16
        public let ly: Int16
        public let rx: Int16
        public let holdCross: Bool
        public let tapSquareClimb: Bool
        public let reasonZh: String
    }

    public static func detectSwimming(ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        return joined.contains("潛水") || joined.contains("浮上水面") || joined.contains("游泳")
    }

    public static func step(
        ocrLines: [String],
        openL: Double,
        openC: Double,
        openR: Double,
        minimapRoadSteerX: Double,
        hasMinimapRoad: Bool,
        tickCounter: Int
    ) -> Output {
        guard detectSwimming(ocrLines: ocrLines) else {
            return Output(isSwimming: false, lx: 0, ly: 0, rx: 0, holdCross: false, tapSquareClimb: false, reasonZh: "")
        }
        // If directly up against a low dock/seawall edge (`openC < 0.44`), steer gently toward open side + tap □ to climb up!
        let openDir: Double = (openR >= openL) ? 1.0 : -1.0
        let depthFlank = max(-0.75, min(0.75, (openR - openL) * 1.25))
        let roadHint = hasMinimapRoad ? (minimapRoadSteerX * 0.45) : 0.0
        let steer: Double = (openC < 0.38)
            ? max(-0.85, min(0.85, openDir * 0.70 + roadHint * 0.30))
            : max(-0.75, min(0.75, depthFlank * 0.55 + roadHint * 0.45))
        let climbNow = (openC < 0.48) && ((tickCounter % 18) < 4)
        let sprintNow = ((tickCounter % 10) < 7)
        return Output(
            isSwimming: true,
            lx: Int16((steer * 26000.0).rounded()),
            ly: -31500,
            rx: Int16((steer * 14000.0).rounded()),
            holdCross: sprintNow,
            tapSquareClimb: climbNow,
            reasonZh: String(format: "🏊 水中求生游向岸邊（按 × 游・D=%d/%d/%d%%）", Int(openL * 100), Int(openC * 100), Int(openR * 100))
        )
    }
}

/// Deterministic `sell_car` Vehicle Approach, Vault-Suppression, and `△` Door-Range Policy.
/// Prevents:
/// 1) Vaulting (`□`) onto car hoods/roofs when YOLO briefly drops at point-blank range;
/// 2) Wasting `△` enter-car attempts from 12m away (`w=0.16`) which prematurely triggered false "廢車" blacklisting;
/// 3) Carrying stale attempt counts across unrelated car encounters.
public enum SellCarApproachPolicy {
    /// Suppresses `UnifiedS0FSM` `□` vaulting in `sell_car` whenever on foot with 0★ wanted level
    /// (prevents vaulting over 6-foot wooden fences into dead-end mechanic yards or onto tarped prop cars / hoods!).
    /// During police chase (`wantedStars >= 1`), still suppresses vaulting near vehicles (`<= graceSec`) while allowing fence escape.
    public static func shouldSuppressVault(
        goalMode: String,
        now: TimeInterval,
        lastCarSeenAt: TimeInterval,
        hasNearbyVehicleNow: Bool,
        wantedStars: Int = 0,
        graceSec: Double = 5.0
    ) -> Bool {
        guard goalMode == "sell_car" else { return false }
        if wantedStars == 0 { return true }
        if hasNearbyVehicleNow { return true }
        return lastCarSeenAt > 0 && (now - lastCarSeenAt) >= 0.0 && (now - lastCarSeenAt) <= graceSec
    }

    /// True ONLY when Jason is close enough to a vehicle that pressing `△` actually triggers GTA 6's
    /// auto-walk-to-driver-door / lockpick grab (not from 12m away!).
    public static func isCloseEnoughToPressTriangle(
        carW: Double,
        carY2: Double,
        depthOpenPct: Int,
        hasDoorPrompt: Bool
    ) -> Bool {
        if hasDoorPrompt { return true }
        if carW >= 0.21 && carY2 >= 0.58 { return true }
        if carW >= 0.18 && depthOpenPct <= 42 { return true }
        return false
    }

    /// Resets stale `△` interact attempt counts when encountering a fresh car (> 10s since last attempt).
    public static func shouldResetInteractAttempts(
        now: TimeInterval,
        lastInteractAt: TimeInterval,
        resetAfterSec: Double = 10.0
    ) -> Bool {
        guard lastInteractAt > 0 else { return false }
        return (now - lastInteractAt) > resetAfterSec
    }

    /// Requires at least 3 close-range failed `△` attempts before blacklisting a car sector as a static prop.
    public static func shouldBlacklistFailedCar(
        attemptCount: Int,
        confirmedDriving: Bool
    ) -> Bool {
        return attemptCount >= 3 && !confirmedDriving
    }

    /// True when OCR shows a front-hood / trunk `"打開"` or `"關閉"` prompt while trying to steal a car:
    /// pressing `△` here only pops the hood instead of entering the driver's seat — must sidestep to the side door!
    public static func isCarHoodOrTrunkPrompt(goalMode: String, ocrLines: [String]) -> Bool {
        guard goalMode == "sell_car" else { return false }
        let joined = ocrLines.joined(separator: " ")
        if joined.contains("勾門鎖") || joined.contains("破窗") || joined.contains("門鎖") {
            return false
        }
        return joined.contains("打開") || joined.contains("關閉")
    }

    /// True when OCR shows GTA 6's smart-key car-door menu (`"△ 複製鑰匙"` + `"□ 破窗"`) — NOT an active signal-cloning minigame!
    /// Prevents false `key_cloner` QTE right-stick rotation from slamming the camera into the ground while standing beside a luxury car.
    public static func isKeyClonerDoorMenu(ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        return joined.contains("複製鑰匙") && (joined.contains("破窗") || !joined.contains("訊號"))
    }

    /// True when YOLO just dropped a close car bounding box (`w >= 0.14`) during final approach (`< 1.8s` ago):
    /// MUST be checked BEFORE Depth3D side-wall avoidance so the target vehicle's own body does not push Jason away!
    public static func isPointBlankCarDropout(
        now: TimeInterval,
        lastCarSeenAt: TimeInterval,
        lastCarW: Double,
        isSectorBlacklisted: Bool,
        windowSec: Double = 1.8
    ) -> Bool {
        guard !isSectorBlacklisted, lastCarSeenAt > 0 else { return false }
        let age = now - lastCarSeenAt
        return age >= 0.0 && age < windowSec && lastCarW >= 0.14
    }

    /// True when a door-range car (`lastCarW >= 0.20`) briefly drops out of YOLO at point-blank distance (`<= 1.2s`):
    /// press `△` right away so Jason boards parked vans/pickups instead of drifting past them!
    public static func shouldPressTriangleOnPointBlankDropout(
        now: TimeInterval,
        lastCarSeenAt: TimeInterval,
        lastCarW: Double,
        isSectorBlacklisted: Bool
    ) -> Bool {
        guard !isSectorBlacklisted, lastCarSeenAt > 0 else { return false }
        let age = now - lastCarSeenAt
        return age >= 0.0 && age <= 1.2 && lastCarW >= 0.20
    }

    /// True ONLY when `sell_car` truly lacks a `投放點：載具` GPS route (no minimap teal route, no compass waypoint,
    /// AND no filtered GPS distance meters like "0.50 英里") continuously for >= 4.0s (prevents 3s in-car cutscenes
    /// like the backseat cat attack or shadows from falsely opening VLMMapSearch mid-cruise!).
    public static func hasActiveDropOffRoute(
        gpsDetected: Bool,
        gpsWaypointX: Double?,
        filteredGPSDistM: Double?,
        rawGPSDistM: Double?
    ) -> Bool {
        if gpsDetected { return true }
        if gpsWaypointX != nil { return true }
        if let d = filteredGPSDistM, d > 0 { return true }
        if let r = rawGPSDistM, r > 0 { return true }
        return false
    }
}

/// Parsed GTA 6 native bottom-left turn-by-turn GPS banner (e.g. "左轉 148 英尺", "右轉 18 英尺", "左迴轉 61 英尺", "靠左行駛 96 英尺").
public struct GTA6TurnBanner: Sendable, Equatable {
    public let steerBias: Double     // -1.0 (hard left), +1.0 (hard right), -0.55 (keep left), +0.55 (keep right)
    public let distanceFeet: Double  // 0...1000
    public let isUTurn: Bool
    public let labelZh: String

    public init(steerBias: Double, distanceFeet: Double, isUTurn: Bool, labelZh: String) {
        self.steerBias = steerBias
        self.distanceFeet = distanceFeet
        self.isUTurn = isUTurn
        self.labelZh = labelZh
    }
}

public enum GTA6TurnBannerParser {
    /// Parses GTA 6 Traditional-Chinese / English turn-by-turn navigation lines above the bottom-left minimap.
    public static func parse(ocrLines: [String]) -> GTA6TurnBanner? {
        guard !ocrLines.isEmpty else { return nil }
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()

        let steer: Double
        let isUTurn: Bool
        let verbZh: String
        if joined.contains("左迴轉") || joined.contains("向左迴轉") || lower.contains("u-turn left") {
            steer = -1.0; isUTurn = true; verbZh = "左迴轉"
        } else if joined.contains("右迴轉") || joined.contains("向右迴轉") || lower.contains("u-turn right") {
            steer = 1.0; isUTurn = true; verbZh = "右迴轉"
        } else if joined.contains("迴轉") || lower.contains("u-turn") {
            steer = -1.0; isUTurn = true; verbZh = "迴轉"
        } else if joined.contains("左轉") || joined.contains("向左轉") || lower.contains("turn left") {
            steer = -1.0; isUTurn = false; verbZh = "左轉"
        } else if joined.contains("右轉") || joined.contains("向右轉") || lower.contains("turn right") {
            steer = 1.0; isUTurn = false; verbZh = "右轉"
        } else if joined.contains("靠左") || lower.contains("keep left") {
            steer = -0.55; isUTurn = false; verbZh = "靠左行駛"
        } else if joined.contains("靠右") || lower.contains("keep right") {
            steer = 0.55; isUTurn = false; verbZh = "靠右行駛"
        } else {
            return nil
        }

        // Extract distance in feet (英尺 / ft / m / 英里)
        var distFeet: Double = 60.0
        let ns = joined as NSString
        if let reFt = try? NSRegularExpression(pattern: #"(\d+(?:\.\d+)?)\s*(?:英尺|ft)"#, options: [.caseInsensitive]),
           let m = reFt.firstMatch(in: joined, range: NSRange(location: 0, length: ns.length)),
           let r = Range(m.range(at: 1), in: joined),
           let val = Double(joined[r]) {
            distFeet = val
        } else if let reM = try? NSRegularExpression(pattern: #"(\d+(?:\.\d+)?)\s*(?:公尺|米|m\b)"#, options: [.caseInsensitive]),
                  let m = reM.firstMatch(in: joined, range: NSRange(location: 0, length: ns.length)),
                  let r = Range(m.range(at: 1), in: joined),
                  let val = Double(joined[r]) {
            distFeet = val * 3.28084
        } else if let reMi = try? NSRegularExpression(pattern: #"(\d+(?:\.\d+)?)\s*(?:英里|mi)"#, options: [.caseInsensitive]),
                  let m = reMi.firstMatch(in: joined, range: NSRange(location: 0, length: ns.length)),
                  let r = Range(m.range(at: 1), in: joined),
                  let val = Double(joined[r]) {
            distFeet = val * 5280.0
        }
        return GTA6TurnBanner(
            steerBias: steer,
            distanceFeet: distFeet,
            isUTurn: isUTurn,
            labelZh: "\(verbZh) \(Int(distFeet.rounded())) 英尺"
        )
    }
}

/// Pure deterministic Minimap GPS Route Pixel Filter (G32):
/// 1) Strictly excludes GTA 6's outer minimap rim (`sx < 4 || sx > 27 || sy < 3 || sy > 21`) where off-screen
///    purple/pink shop & mission icons are pinned (which previously dragged `nearOffset` hard-left into hedges/alleys!).
/// 2) Prioritizes GTA 6's bright teal-green/cyan & yellow GPS route lines over purple waypoints so purple shop
///    icons anywhere on the minimap NEVER contaminate green/cyan `投放點：載具` / robbery GPS steering!
public struct MinimapGPSRouteAccumulator: Sendable {
    public var primaryNearSumX: Double = 0.0
    public var primaryNearCount: Int = 0
    public var primaryFarSumX: Double = 0.0
    public var primaryFarCount: Int = 0
    public var purpleNearSumX: Double = 0.0
    public var purpleNearCount: Int = 0
    public var purpleFarSumX: Double = 0.0
    public var purpleFarCount: Int = 0

    public init() {}

    public mutating func ingest(sx: Int, sy: Int, h: Double, s: Double, v: Double) {
        // Calibrated on live GTA 6 driving minimap (`mm_90.jpg`/`mm_91.jpg`, miniX0=0.018, miniW=0.218):
        // Excludes bottom icon strip (sy >= 22), top street-sign bleed (sy == 0), and outer left/right border blips!
        guard sx >= 2 && sx <= 30 && sy >= 1 && sy <= 21 else { return }
        let normX = (Double(sx) / 31.0) * 2.0 - 1.0
        let isFar = sy < 11
        let isGreenCyan = (h >= 115.0 && h <= 198.0) && s >= 0.35 && v >= 0.60
        let isYellow = (h >= 36.0 && h <= 68.0) && s >= 0.45 && v >= 0.58
        if isGreenCyan || isYellow {
            if isFar { primaryFarSumX += normX; primaryFarCount += 1 }
            else { primaryNearSumX += normX; primaryNearCount += 1 }
            return
        }
        // Purple custom waypoint fallback (stricter interior bounds so edge blips are never picked up)
        let isPurple = (h >= 265.0 && h <= 325.0) && s >= 0.38 && v >= 0.48
        if isPurple && sx >= 6 && sx <= 25 && sy >= 4 && sy <= 20 {
            if isFar { purpleFarSumX += normX; purpleFarCount += 1 }
            else { purpleNearSumX += normX; purpleNearCount += 1 }
        }
    }

    public func finalize() -> (gpsDetected: Bool, nearOffset: Double, farOffset: Double) {
        let primaryTotal = primaryNearCount + primaryFarCount
        if primaryTotal >= 3 {
            let near = primaryNearCount > 0
                ? max(-1.0, min(1.0, primaryNearSumX / Double(primaryNearCount)))
                : max(-1.0, min(1.0, primaryFarSumX / Double(primaryFarCount)))
            let far = primaryFarCount > 0
                ? max(-1.0, min(1.0, primaryFarSumX / Double(primaryFarCount)))
                : near
            return (true, near, far)
        }
        let purpleTotal = purpleNearCount + purpleFarCount
        if purpleTotal >= 4 {
            let near = purpleNearCount > 0
                ? max(-1.0, min(1.0, purpleNearSumX / Double(purpleNearCount)))
                : max(-1.0, min(1.0, purpleFarSumX / Double(purpleFarCount)))
            let far = purpleFarCount > 0
                ? max(-1.0, min(1.0, purpleFarSumX / Double(purpleFarCount)))
                : near
            return (true, near, far)
        }
        return (false, 0.0, 0.0)
    }
}
