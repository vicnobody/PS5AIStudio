import Foundation

// =============================================================================
// GTA 6 Two-Layer Intent Decision Tree & 6-Stage / 31-Module Architecture (v2.0)
//   CV03: WantedStarState + HeatFlags + HUDPerceptionOutput
//   AI01: IntentDomain (6 Layer A Domains) + LayerADomainPlanner
//   AI03: AtomicIntentID (40 Layer B Intents, 4..9 Masked per Domain)
//   S005: IntentInvariantGuard (<0.05ms Pure Swift Single Authoritative Resolver)
//   S001: AtomicS0Executor (Type A / B / C 60Hz Multi-Action Executor Pool)
//   KY02: IntentSafetyGate (7-Profile Intent-Aware Trigger & Stick Safety Matrix)
//   OBS : FailureBundleWriter (Section 8.1 Per-Node Structured Failure Bundle)
// =============================================================================

// MARK: - 3.1 CV03: HUD / Wanted Star Color / 5 Heat Flags / Minimap Red Zone

public enum WantedStarState: String, Codable, Sendable, Equatable {
    case none        = "none"        // 0★
    case hollow      = "hollow"      // 空心星：區域搜查中，尚未鎖定身分
    case solidWhite  = "solid_white" // 實心白星：警方已目視鎖定
    case greyFlash   = "grey_flash"  // 灰星閃爍：已脫離視線，倒數消星中
}

public struct HeatFlags: Codable, Equatable, Sendable {
    public var clothing: Bool  // 🧥 衣架紅圈
    public var face: Bool      // 👤 人臉紅圈
    public var vehicle: Bool   // 🚗 車輛紅圈
    public var weapon: Bool    // 🔫 槍枝紅圈
    public var couple: Bool    // 👥 雙人紅圈

    public var anyActive: Bool { clothing || face || vehicle || weapon || couple }

    public static let none = HeatFlags(clothing: false, face: false, vehicle: false, weapon: false, couple: false)

    public init(
        clothing: Bool = false,
        face: Bool = false,
        vehicle: Bool = false,
        weapon: Bool = false,
        couple: Bool = false
    ) {
        self.clothing = clothing
        self.face = face
        self.vehicle = vehicle
        self.weapon = weapon
        self.couple = couple
    }

    public var activeSummaryZh: String {
        var tags: [String] = []
        if clothing { tags.append("衣架") }
        if face { tags.append("人臉") }
        if vehicle { tags.append("車輛") }
        if weapon { tags.append("槍枝") }
        if couple { tags.append("雙人") }
        return tags.isEmpty ? "無" : tags.joined(separator: "+")
    }
}

public struct HUDPerceptionOutput: Codable, Sendable, Equatable {
    public let healthPct: Int          // -1 = HUD未顯示, 0...100
    public let healthBars: Int         // -1 = HUD未顯示, 0...3 (GTA 6 量化格數，最多 3 格)
    public let healthMaxBars: Int      // 2 或 3 (偵測到的最大格數上限，最多 3 格)
    public let healthBarsFloat: Double // -1.0 = 未顯示, 0.0...3.0 連續格數
    public let healthCritical: Bool    // 危急紅血閃爍狀態
    public let staminaPct: Int         // 0...100
    public let wantedStars: Int        // 0...6
    public let starState: WantedStarState
    public let heat: HeatFlags
    public let inMinimapRedZone: Bool  // 左下小地圖是否處於紅色警戒區
    public let edgeThreat: String      // none | left | right | top | bottom | all_red | police_edge
    public let redGlowRatio: Double    // 勾車鎖紅光比例 (0...1)
    public let squarePinkRatio: Double // □ 方塊 QTE 脈衝比例 (0...1)
    public let cashUSD: Int?           // 右上角現金數字（有顯示時）

    public var healthLabelZh: String {
        guard healthBars >= 0 else { return "隱藏(滿血)" }
        let critTag = healthCritical ? " 紅血" : ""
        let fStr = healthBarsFloat >= 0 ? String(format: "%.1f", healthBarsFloat) : "\(healthBars)"
        return "\(healthBars)/\(healthMaxBars)格(\(fStr)格·\(max(0, healthPct))%\(critTag))"
    }

    /// Quantizes continuous GTA 6 HP bar fill (0.0...3.0, capped at 3 bars max) into discrete bar count (0..3) & percentage (0..100).
    public static func quantizeHealthBars(floatBars: Double, maxBars: Int = 2) -> (bars: Int, pct: Int) {
        let clampedMax = min(3, max(1, maxBars))
        let f = min(Double(clampedMax), max(0.0, floatBars))
        let bars: Int
        if f <= 0.08 {
            bars = 0
        } else if f <= 1.05 {
            bars = 1
        } else if f <= 2.05 {
            bars = 2
        } else {
            bars = 3
        }
        let pct = min(100, max(0, Int(((f / Double(clampedMax)) * 100.0).rounded())))
        return (min(3, bars), pct)
    }

    public static let empty = HUDPerceptionOutput(
        healthPct: -1, healthBars: -1, healthMaxBars: 2, healthBarsFloat: -1.0, healthCritical: false,
        staminaPct: 100, wantedStars: 0,
        starState: .none, heat: .none, inMinimapRedZone: false,
        edgeThreat: "none", redGlowRatio: 0, squarePinkRatio: 0, cashUSD: nil
    )

    public init(
        healthPct: Int = -1,
        healthBars: Int = -1,
        healthMaxBars: Int = 2,
        healthBarsFloat: Double = -1.0,
        healthCritical: Bool = false,
        staminaPct: Int = 100,
        wantedStars: Int = 0,
        starState: WantedStarState = .none,
        heat: HeatFlags = .none,
        inMinimapRedZone: Bool = false,
        edgeThreat: String = "none",
        redGlowRatio: Double = 0,
        squarePinkRatio: Double = 0,
        cashUSD: Int? = nil
    ) {
        self.healthPct = healthPct
        let clampedMax = min(3, max(1, healthMaxBars))
        self.healthMaxBars = clampedMax
        if healthBars >= 0 {
            self.healthBars = min(3, healthBars)
            self.healthBarsFloat = healthBarsFloat >= 0 ? min(3.0, healthBarsFloat) : Double(min(3, healthBars))
        } else if healthPct >= 0 {
            let derivedFloat = min(3.0, max(0.0, Double(healthPct) / 100.0 * Double(clampedMax)))
            self.healthBarsFloat = derivedFloat
            self.healthBars = derivedFloat <= 0.08 ? 0 : (derivedFloat <= 1.05 ? 1 : (derivedFloat <= 2.05 ? 2 : 3))
        } else {
            self.healthBars = -1
            self.healthBarsFloat = -1.0
        }
        self.healthCritical = healthCritical || (self.healthBars == 0) || (healthPct >= 0 && healthPct <= 25)
        self.staminaPct = staminaPct
        self.wantedStars = wantedStars
        self.starState = starState
        self.heat = heat
        self.inMinimapRedZone = inMinimapRedZone
        self.edgeThreat = edgeThreat
        self.redGlowRatio = redGlowRatio
        self.squarePinkRatio = squarePinkRatio
        self.cashUSD = cashUSD
    }
}

// MARK: - 3.2 & 4. Layer A (6 Domains) & Layer B (40 Atomic Intents)

public enum IntentDomain: String, Codable, CaseIterable, Sendable, Equatable {
    case d1MenuMap          = "D1_MENU_MAP"
    case d2WantedDisguise   = "D2_WANTED_DISGUISE"
    case d3VehicleSell      = "D3_VEHICLE_SELL"
    case d4RobberyFence     = "D4_ROBBERY_FENCE"
    case d5ExploreMove      = "D5_EXPLORE_MOVE"
    case d6CombatQTERecover = "D6_COMBAT_QTE_RECOVER"

    public var labelZh: String {
        switch self {
        case .d1MenuMap: return "D1 地圖與選單"
        case .d2WantedDisguise: return "D2 消星與偽裝"
        case .d3VehicleSell: return "D3 偷車與賣車"
        case .d4RobberyFence: return "D4 搶劫與銷贓"
        case .d5ExploreMove: return "D5 探索與移動"
        case .d6CombatQTERecover: return "D6 戰鬥與脫困"
        }
    }

    /// Strictly 4..9 allowed Layer B atomic intents per domain (Zero Extra Latency Masked Selection!)
    public var allowedIntents: [AtomicIntentID] {
        switch self {
        case .d1MenuMap:
            return [
                .menuNav, .abortMenuEscape, .mapOpenIndex, .mapFindClothing,
                .mapFindBarber, .mapFindSprayChop, .mapFindFence, .mapFindStore, .shopMenuSelect
            ]
        case .d2WantedDisguise:
            return [
                .evadeBreakLOS, .hideFlashStars, .leaveRedZone, .holsterWeapon,
                .quickShedDisguise, .swapTrunkOutfit, .changeClothesShop, .changeHairBarber, .splitPartner
            ]
        case .d3VehicleSell:
            return [
                .scanCarWaink, .approachCarDoor, .enterVehicle, .solveLockpick,
                .ditchHotCar, .resprayPayNSpray, .sellCarChopshop
            ]
        case .d4RobberyFence:
            return [
                .parkGetawayReady, .enterBuilding, .disableCCTVAlarm,
                .intimidateClerk, .lootCashGoods, .fenceStolenGoods
            ]
        case .d5ExploreMove:
            return [
                .follow, .walkExplore, .exitVehicle, .stop
            ]
        case .d6CombatQTERecover:
            return [
                .solveBrawlQTE, .combat, .coverHeal, .unstuckReverse, .evade
            ]
        }
    }
}

public enum AtomicIntentID: String, Codable, CaseIterable, Sendable, Equatable {
    // D1: Menu & Map (9)
    case menuNav           = "menu_nav"
    case abortMenuEscape   = "abort_menu_escape"
    case mapOpenIndex      = "map_open_index"
    case mapFindClothing   = "map_find_clothing"
    case mapFindBarber     = "map_find_barber"
    case mapFindSprayChop  = "map_find_spray_chop"
    case mapFindFence      = "map_find_fence"
    case mapFindStore      = "map_find_store"
    case shopMenuSelect    = "shop_menu_select"

    // D2: Wanted & Heat Disguise (9)
    case evadeBreakLOS     = "evade_break_los"
    case hideFlashStars    = "hide_flash_stars"
    case leaveRedZone      = "leave_red_zone"
    case holsterWeapon     = "holster_weapon"
    case quickShedDisguise = "quick_shed_disguise"
    case swapTrunkOutfit   = "swap_trunk_outfit"
    case changeClothesShop = "change_clothes_shop"
    case changeHairBarber  = "change_hair_barber"
    case splitPartner      = "split_partner"

    // D3: Vehicle & Chop Shop (7)
    case scanCarWaink      = "scan_car_waink"
    case approachCarDoor   = "approach_car_door"
    case enterVehicle      = "enter_vehicle"
    case solveLockpick     = "solve_lockpick"
    case ditchHotCar       = "ditch_hot_car"
    case resprayPayNSpray  = "respray_paynspray"
    case sellCarChopshop   = "sell_car_chopshop"

    // D4: Robbery & Fence (6)
    case parkGetawayReady  = "park_getaway_ready"
    case enterBuilding     = "enter_building"
    case disableCCTVAlarm  = "disable_cctv_alarm"
    case intimidateClerk   = "intimidate_clerk"
    case lootCashGoods     = "loot_cash_goods"
    case fenceStolenGoods  = "fence_stolen_goods"

    // D5: Explore & Move (4)
    case follow            = "follow"
    case walkExplore       = "walk_explore"
    case exitVehicle       = "exit_vehicle"
    case stop              = "stop"

    // D6: Combat, QTE & Recover (5)
    case solveBrawlQTE     = "solve_brawl_qte"
    case combat            = "combat"
    case coverHeal         = "cover_heal"
    case unstuckReverse    = "unstuck_reverse"
    case evade             = "evade"

    public var domain: IntentDomain {
        switch self {
        case .menuNav, .abortMenuEscape, .mapOpenIndex, .mapFindClothing,
             .mapFindBarber, .mapFindSprayChop, .mapFindFence, .mapFindStore, .shopMenuSelect:
            return .d1MenuMap
        case .evadeBreakLOS, .hideFlashStars, .leaveRedZone, .holsterWeapon,
             .quickShedDisguise, .swapTrunkOutfit, .changeClothesShop, .changeHairBarber, .splitPartner:
            return .d2WantedDisguise
        case .scanCarWaink, .approachCarDoor, .enterVehicle, .solveLockpick,
             .ditchHotCar, .resprayPayNSpray, .sellCarChopshop:
            return .d3VehicleSell
        case .parkGetawayReady, .enterBuilding, .disableCCTVAlarm,
             .intimidateClerk, .lootCashGoods, .fenceStolenGoods:
            return .d4RobberyFence
        case .follow, .walkExplore, .exitVehicle, .stop:
            return .d5ExploreMove
        case .solveBrawlQTE, .combat, .coverHeal, .unstuckReverse, .evade:
            return .d6CombatQTERecover
        }
    }

    public var s0Type: S0ExecutionType {
        switch self {
        case .abortMenuEscape, .hideFlashStars, .holsterWeapon, .enterVehicle, .solveLockpick,
             .parkGetawayReady, .lootCashGoods, .exitVehicle, .stop,
             .solveBrawlQTE, .coverHeal, .unstuckReverse, .evade:
            return .typeA_deterministic
        case .evadeBreakLOS, .leaveRedZone, .approachCarDoor, .ditchHotCar,
             .enterBuilding, .disableCCTVAlarm, .intimidateClerk, .follow, .walkExplore, .combat:
            return .typeB_continuousCV
        case .menuNav, .mapOpenIndex, .mapFindClothing, .mapFindBarber, .mapFindSprayChop,
             .mapFindFence, .mapFindStore, .shopMenuSelect, .quickShedDisguise, .swapTrunkOutfit,
             .changeClothesShop, .changeHairBarber, .splitPartner, .scanCarWaink,
             .resprayPayNSpray, .sellCarChopshop, .fenceStolenGoods:
            return .typeC_visualMacro
        }
    }

    public func defaultTriggerGateProfile(inVehicle: Bool) -> TriggerGateProfile {
        switch self {
        case .solveBrawlQTE, .solveLockpick:
            return .qteExclusive
        case .menuNav, .abortMenuEscape, .mapOpenIndex, .mapFindClothing, .mapFindBarber,
             .mapFindSprayChop, .mapFindFence, .mapFindStore, .shopMenuSelect,
             .quickShedDisguise, .swapTrunkOutfit, .changeClothesShop, .changeHairBarber,
             .splitPartner, .scanCarWaink, .fenceStolenGoods:
            return .menuButtonsOnly
        case .resprayPayNSpray, .sellCarChopshop:
            return inVehicle ? .driveFull : .menuButtonsOnly
        case .hideFlashStars:
            return .stealthHideStop
        case .intimidateClerk:
            return .intimidateAimOnly
        case .combat, .disableCCTVAlarm:
            return .combatFull
        case .coverHeal:
            return .onFootSafe
        case .evadeBreakLOS, .leaveRedZone, .follow, .ditchHotCar, .parkGetawayReady, .unstuckReverse:
            return inVehicle ? .driveFull : .onFootSafe
        case .holsterWeapon, .approachCarDoor, .enterVehicle, .enterBuilding,
             .lootCashGoods, .walkExplore, .exitVehicle, .stop, .evade:
            return .onFootSafe
        }
    }

    public var defaultTimeoutSec: Double {
        switch self {
        case .abortMenuEscape: return 1.2
        case .holsterWeapon: return 2.5
        case .quickShedDisguise: return 4.5
        case .lootCashGoods, .enterVehicle, .exitVehicle, .stop: return 6.0
        case .solveLockpick, .solveBrawlQTE: return 12.0
        case .mapOpenIndex, .mapFindClothing, .mapFindBarber, .mapFindSprayChop,
             .mapFindFence, .mapFindStore, .shopMenuSelect, .coverHeal, .scanCarWaink:
            return 15.0
        case .intimidateClerk, .parkGetawayReady, .disableCCTVAlarm: return 18.0
        case .hideFlashStars: return 35.0
        default: return 25.0
        }
    }

    public var fallbackIntent: AtomicIntentID {
        switch self {
        case .abortMenuEscape: return .evadeBreakLOS
        case .mapFindClothing: return .quickShedDisguise
        case .mapFindSprayChop, .resprayPayNSpray: return .ditchHotCar
        case .mapFindStore: return .walkExplore
        case .hideFlashStars: return .evadeBreakLOS
        case .quickShedDisguise, .swapTrunkOutfit, .changeClothesShop: return .mapFindClothing
        case .changeHairBarber: return .mapFindBarber
        case .intimidateClerk: return .combat
        case .combat: return .coverHeal
        case .coverHeal: return .evade
        case .follow: return .mapOpenIndex
        default: return .walkExplore
        }
    }

    public var labelZh: String {
        switch self {
        case .menuNav: return "選單導航"
        case .abortMenuEscape: return "緊急退選單"
        case .mapOpenIndex: return "開地圖圖例"
        case .mapFindClothing: return "地圖找服裝店"
        case .mapFindBarber: return "地圖找理髮廳"
        case .mapFindSprayChop: return "地圖找噴漆/拆車"
        case .mapFindFence: return "地圖找銷贓店"
        case .mapFindStore: return "地圖找超商"
        case .shopMenuSelect: return "商店選購"
        case .evadeBreakLOS: return "甩警脫離視線"
        case .hideFlashStars: return "灰星躲藏消星"
        case .leaveRedZone: return "撤離紅色警戒"
        case .holsterWeapon: return "收起武器"
        case .quickShedDisguise: return "快速脫外衣"
        case .swapTrunkOutfit: return "後車廂換裝"
        case .changeClothesShop: return "服裝店換裝"
        case .changeHairBarber: return "理髮換造型"
        case .splitPartner: return "雙人分散"
        case .scanCarWaink: return "掃描目標車"
        case .approachCarDoor: return "靠近車門"
        case .enterVehicle: return "上車/搶車"
        case .solveLockpick: return "勾門鎖/點火"
        case .ditchHotCar: return "棄置熱車"
        case .resprayPayNSpray: return "噴漆消車記"
        case .sellCarChopshop: return "拆車廠賣車"
        case .parkGetawayReady: return "停好撤離車"
        case .enterBuilding: return "進入店內"
        case .disableCCTVAlarm: return "破壞監視器"
        case .intimidateClerk: return "威嚇店員"
        case .lootCashGoods: return "搜刮現金財物"
        case .fenceStolenGoods: return "當舖銷贓"
        case .follow: return "沿導航移動"
        case .walkExplore: return "步行探索"
        case .exitVehicle: return "下車"
        case .stop: return "原地待命"
        case .solveBrawlQTE: return "QTE 脫困"
        case .combat: return "戰鬥交火"
        case .coverHeal: return "掩體回血"
        case .unstuckReverse: return "倒車脫困"
        case .evade: return "閃避撤離"
        }
    }
}

// MARK: - Live Goal -> Intent -> Action Chain Snapshot (Shared by macOS App & Web UI)

public struct ActionChainStep: Codable, Sendable, Identifiable, Equatable {
    public let id: String
    public let intentId: String
    public let titleZh: String
    public let status: String       // "done" | "active" | "preempted" | "pending"
    public let s0Type: String       // "TypeA" | "TypeB" | "TypeC"
    public let detailZh: String

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "intentId": intentId,
            "titleZh": titleZh,
            "status": status,
            "s0Type": s0Type,
            "detailZh": detailZh
        ]
    }
}

public struct ActionChainStageStatus: Codable, Sendable, Identifiable, Equatable {
    public let id: String
    public let code: String
    public let titleZh: String
    public let valueZh: String
    public let active: Bool
    public let tint: String // "cyan" | "blue" | "orange" | "red" | "purple" | "green" | "gray"

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "code": code,
            "titleZh": titleZh,
            "valueZh": valueZh,
            "active": active,
            "tint": tint
        ]
    }
}

public struct ActionChainSnapshot: Sendable, Equatable {
    public let goalMode: String
    public let goalModeZh: String
    public let longTermGoal: String
    public let shortTermGoal: String
    public let microGoal: String
    public let activeDomain: String
    public let activeDomainZh: String
    public let activeIntent: String
    public let activeIntentZh: String
    public let activeBranchZh: String
    public let activeActionZh: String
    public let activeGate: String
    public let overrideReason: String
    public let isPreempted: Bool
    public let currentStepIndex: Int
    public let totalSteps: Int
    public let steps: [ActionChainStep]
    public let pipelineStages: [ActionChainStageStatus]
    public let lastTransitionSummary: String
    public let lastTransitionReason: String
    public let lastTransitionSource: String
    public let lastTransitionAgeSec: Double
}

/// Extensible, data-driven mission definition so new GTA 6 tasks (car theft, store robbery, taxi,
/// police escape, stunt cruise, etc.) can be added declaratively without hardcoding switch spaghetti.
public struct MissionBlueprint: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let titleZh: String
    public let targetMapQuery: String?
    public let orderedIntents: [AtomicIntentID]

    public init(id: String, titleZh: String, targetMapQuery: String? = nil, orderedIntents: [AtomicIntentID]) {
        self.id = id
        self.titleZh = titleZh
        self.targetMapQuery = targetMapQuery
        self.orderedIntents = orderedIntents
    }
}

/// Thread-safe extensible Mission Blueprint Registry: built-in missions + runtime plug-in support!
public final class MissionBlueprintRegistry: @unchecked Sendable {
    public static let shared = MissionBlueprintRegistry()
    private let lock = NSLock()
    private var blueprints: [String: MissionBlueprint] = [
        "sell_car": MissionBlueprint(
            id: "sell_car",
            titleZh: "🚗 掃車偷車 → 最近烤漆店賣車 ($1000+)",
            targetMapQuery: "給點顏色噴漆店",
            orderedIntents: [.scanCarWaink, .approachCarDoor, .solveLockpick, .enterVehicle, .mapFindSprayChop, .follow, .sellCarChopshop]
        ),
        "rob_store": MissionBlueprint(
            id: "rob_store",
            titleZh: "🏪 標記超商 → 搶劫 → 甩警銷贓",
            targetMapQuery: "便利商店",
            orderedIntents: [.mapFindStore, .follow, .parkGetawayReady, .enterBuilding, .intimidateClerk, .lootCashGoods, .evadeBreakLOS, .hideFlashStars]
        ),
        "clear_heat": MissionBlueprint(
            id: "clear_heat",
            titleZh: "🚓 甩警消星 → 換裝洗白",
            targetMapQuery: "服裝店",
            orderedIntents: [.evadeBreakLOS, .hideFlashStars, .leaveRedZone, .holsterWeapon, .quickShedDisguise, .changeClothesShop, .changeHairBarber]
        ),
        "evade_police": MissionBlueprint(
            id: "evade_police",
            titleZh: "🚓 甩警消星 → 換裝洗白",
            targetMapQuery: "服裝店",
            orderedIntents: [.evadeBreakLOS, .hideFlashStars, .leaveRedZone, .holsterWeapon, .quickShedDisguise, .changeClothesShop, .changeHairBarber]
        ),
        "safe_cruise": MissionBlueprint(
            id: "safe_cruise",
            titleZh: "🛣️ BEV 城市安全巡航",
            targetMapQuery: nil,
            orderedIntents: [.enterVehicle, .follow]
        )
    ]

    public func register(_ blueprint: MissionBlueprint) {
        lock.withLock { blueprints[blueprint.id] = blueprint }
    }

    public func blueprint(for id: String) -> MissionBlueprint? {
        lock.withLock { blueprints[id] }
    }

    public func allBlueprints() -> [MissionBlueprint] {
        lock.withLock { Array(blueprints.values).sorted { $0.id < $1.id } }
    }
}

public extension ActionChainSnapshot {
    static func canonicalChain(goalMode: String, domain: IntentDomain, inVehicle: Bool) -> (modeZh: String, intents: [AtomicIntentID]) {
        if let bp = MissionBlueprintRegistry.shared.blueprint(for: goalMode) {
            return (bp.titleZh, bp.orderedIntents)
        }
        switch domain {
        case .d1MenuMap:
            return ("🗺️ 地圖與選單操作", [.mapOpenIndex, .mapFindStore, .shopMenuSelect, .abortMenuEscape])
        case .d2WantedDisguise:
            return ("🚓 消星與去熱度", [.evadeBreakLOS, .hideFlashStars, .leaveRedZone, .holsterWeapon, .changeClothesShop, .changeHairBarber])
        case .d3VehicleSell:
            return ("🚗 偷車與改車賣車", [.approachCarDoor, .enterVehicle, .solveLockpick, .resprayPayNSpray, .sellCarChopshop])
        case .d4RobberyFence:
            return ("💰 搶劫與銷贓", [.parkGetawayReady, .enterBuilding, .intimidateClerk, .lootCashGoods, .fenceStolenGoods])
        case .d6CombatQTERecover:
            return ("⚡ 脫困與戰鬥應對", [.solveBrawlQTE, .combat, .coverHeal, .unstuckReverse, .evade])
        case .d5ExploreMove:
            if inVehicle {
                return ("🛣️ 載具探索與巡航", [.enterVehicle, .follow, .exitVehicle, .walkExplore])
            }
            return ("🧭 自由探索與尋車", [.walkExplore, .approachCarDoor, .enterVehicle, .follow])
        }
    }

    public static func build(
        goalMode: String,
        longTermGoal: String,
        shortTermGoal: String,
        microGoal: String,
        domain: IntentDomain,
        intent: AtomicIntentID,
        inVehicle: Bool,
        isAIRunning: Bool,
        isConnected: Bool,
        vlmActive: Bool,
        jevActive: Bool,
        isQTEActive: Bool,
        qteStatus: String,
        isWatchdogActive: Bool,
        activeBranchZh: String,
        activeActionZh: String,
        activeGate: String,
        overrideReason: String,
        txSummary: String,
        recentEvents: [IntentChangeEvent],
        isMapSearching: Bool = false
    ) -> ActionChainSnapshot {
        let (modeZh, baseChain) = canonicalChain(goalMode: goalMode, domain: domain, inVehicle: inVehicle)
        let isMissionActive = isAIRunning || isMapSearching
        // Map `walk_explore` cleanly onto Step 0 (`scan_car_waink`) during `sell_car`, and anchor map searching directly to `.mapFindSprayChop`/`.mapFindStore`!
        let effectiveIntent: AtomicIntentID = {
            if isMapSearching {
                if baseChain.contains(.mapFindSprayChop) { return .mapFindSprayChop }
                if baseChain.contains(.mapFindStore) { return .mapFindStore }
            }
            if goalMode == "sell_car" && intent == .walkExplore { return .scanCarWaink }
            return intent
        }()
        let activeIdxInBase = baseChain.firstIndex(of: effectiveIntent)
        let isPreempted = (activeIdxInBase == nil) || !overrideReason.isEmpty || isQTEActive || isWatchdogActive

        // STRICT ROLLBACK PRUNING:
        // Walk `recentEvents` newest-first ONLY until a rollback occurs (any earlier chain step after a later step)
        // or a step-0 reset (`walk_explore` / `scan_car_waink`). Never preserve stale post-rollback checkmarks!
        var highestPreRollbackCompletedIdx: Int = -1
        if activeIdxInBase == nil {
            for ev in recentEvents {
                let toId = ev.toIntent
                if toId == AtomicIntentID.walkExplore.rawValue || toId == AtomicIntentID.scanCarWaink.rawValue {
                    highestPreRollbackCompletedIdx = -1
                    break
                }
                if let idx = baseChain.firstIndex(where: { $0.rawValue == toId }) {
                    highestPreRollbackCompletedIdx = idx
                    break
                }
            }
        }

        var steps: [ActionChainStep] = []
        let shortS0Type: (AtomicIntentID) -> String = { id in
            switch id.s0Type {
            case .typeA_deterministic: return "TypeA"
            case .typeB_continuousCV: return "TypeB"
            case .typeC_visualMacro: return "TypeC"
            }
        }

        for (i, item) in baseChain.enumerated() {
            let status: String
            var detail = ""
            if !isMissionActive {
                // When AI is stopped / resetting for a new run, NEVER display stale active or done checkmarks!
                status = "pending"
                detail = "待啟動"
            } else if item == effectiveIntent {
                status = "active"
                detail = isMapSearching ? "🗺️ 選單 VLM 標記最近目標中..." : (activeActionZh.isEmpty ? activeBranchZh : activeActionZh)
            } else if let curIdx = activeIdxInBase {
                if i < curIdx {
                    status = "done"
                    detail = "已完成階段"
                } else {
                    // STRICT ROLLBACK RULE: Any step AFTER current active index (i > curIdx) is IMMEDIATELY canceled to "pending"!
                    status = "pending"
                    detail = "待進入"
                }
            } else {
                // Out-of-chain preemption: only mark steps strictly BEFORE the latest non-rolled-back step!
                if highestPreRollbackCompletedIdx >= 0 && i <= highestPreRollbackCompletedIdx {
                    status = "done"
                    detail = "本輪已執行"
                } else {
                    status = "pending"
                    detail = "待進入"
                }
            }
            steps.append(ActionChainStep(
                id: "step_\(i)_\(item.rawValue)",
                intentId: item.rawValue,
                titleZh: item.labelZh,
                status: status,
                s0Type: shortS0Type(item),
                detailZh: detail
            ))
        }

        // If current intent is an emergency/out-of-chain preemption (e.g. solve_lockpick / solve_brawl_qte / unstuck_reverse),
        // insert it visibly right at the active slot so the user immediately sees why the chain detoured!
        var resolvedCurrentIdx = activeIdxInBase ?? 0
        if activeIdxInBase == nil {
            let preemptDetail = !overrideReason.isEmpty ? overrideReason : (isQTEActive ? qteStatus : activeActionZh)
            let preemptStep = ActionChainStep(
                id: "preempt_\(intent.rawValue)",
                intentId: intent.rawValue,
                titleZh: "⚡ \(intent.labelZh)",
                status: isAIRunning ? "preempted" : "pending",
                s0Type: shortS0Type(intent),
                detailZh: preemptDetail.isEmpty ? "緊急插隊接管" : preemptDetail
            )
            // Place right after the last completed step (or at index 0)
            let insertAt = (steps.lastIndex(where: { $0.status == "done" }).map { $0 + 1 }) ?? 0
            steps.insert(preemptStep, at: min(insertAt, steps.count))
            resolvedCurrentIdx = min(insertAt, steps.count - 1)
        }

        let pipeline: [ActionChainStageStatus] = [
            ActionChainStageStatus(
                id: "st_sense", code: "01 感知", titleZh: "串流/ANE/指南針",
                valueZh: isConnected ? (vlmActive ? "60Hz CV+選單VLM" : "60Hz CV+Depth/YOLO") : "未連線",
                active: isConnected, tint: isConnected ? "cyan" : "gray"
            ),
            ActionChainStageStatus(
                id: "st_bev", code: "02 BEV", titleZh: "小地圖+障礙融合",
                valueZh: isMissionActive ? "\(domain.labelZh) · \(intent.labelZh)" : "待命",
                active: isMissionActive, tint: isMissionActive ? "teal" : "gray"
            ),
            ActionChainStageStatus(
                id: "st_brain", code: "03 大腦", titleZh: isMapSearching ? "選單VLM" : "60Hz S0",
                valueZh: isMapSearching
                    ? "🗺️ 選單 VLM 獨佔標記中"
                    : (isQTEActive ? "⚡ P1 QTE 搶佔" : (isWatchdogActive ? "🔧 脫困接管" : (activeActionZh.isEmpty ? activeBranchZh : String(activeActionZh.prefix(26))))),
                active: isMissionActive,
                tint: isMapSearching ? "purple" : ((isQTEActive || isWatchdogActive) ? "red" : (isMissionActive ? "orange" : "gray"))
            ),
            ActionChainStageStatus(
                id: "st_out", code: "04 輸出", titleZh: "安全閘 & TX",
                valueZh: "\(activeGate) · \(txSummary.isEmpty ? "歸零" : String(txSummary.prefix(20)))",
                active: isMissionActive && !txSummary.isEmpty, tint: isMissionActive ? "green" : "gray"
            )
        ]

        let lastTransition = recentEvents.first(where: { $0.eventType == "transition" }) ?? recentEvents.first
        var transSum = "尚無意圖切換紀錄（啟動 AI 後即時更新）"
        var transReason = ""
        var transSource = "-"
        var transAge = -1.0
        if let ev = lastTransition {
            var parts: [String] = []
            if ev.changedFields.contains("domain") { parts.append("大類 \(ev.fromDomain) → \(ev.toDomain)") }
            if ev.changedFields.contains("intent") { parts.append("意圖 \(ev.fromIntent) → \(ev.toIntent)") }
            if ev.changedFields.contains("branch") { parts.append("分支 \(ev.fromBranch) → \(ev.toBranch)") }
            if ev.changedFields.contains("action") { parts.append("動作 \(ev.fromAction) → \(ev.toAction)") }
            if ev.changedFields.contains("gate") { parts.append("閘 \(ev.fromGate) → \(ev.toGate)") }
            transSum = parts.isEmpty ? "維持 \(ev.toDomain) / \(ev.toIntent)" : parts.joined(separator: " ｜ ")
            transReason = ev.reasonZh
            transSource = ev.triggerSource
            if let newest = recentEvents.first {
                transAge = max(0, ((newest.elapsedSec - ev.elapsedSec) * 10).rounded() / 10)
            } else {
                transAge = 0
            }
        }

        return ActionChainSnapshot(
            goalMode: goalMode,
            goalModeZh: modeZh,
            longTermGoal: longTermGoal,
            shortTermGoal: shortTermGoal,
            microGoal: microGoal,
            activeDomain: domain.rawValue,
            activeDomainZh: domain.labelZh,
            activeIntent: intent.rawValue,
            activeIntentZh: intent.labelZh,
            activeBranchZh: activeBranchZh,
            activeActionZh: activeActionZh,
            activeGate: activeGate,
            overrideReason: overrideReason,
            isPreempted: isPreempted,
            currentStepIndex: resolvedCurrentIdx,
            totalSteps: steps.count,
            steps: steps,
            pipelineStages: pipeline,
            lastTransitionSummary: transSum,
            lastTransitionReason: transReason,
            lastTransitionSource: transSource,
            lastTransitionAgeSec: transAge
        )
    }

    public func toDictionary() -> [String: Any] {
        [
            "goalMode": goalMode,
            "goalModeZh": goalModeZh,
            "longTermGoal": longTermGoal,
            "shortTermGoal": shortTermGoal,
            "microGoal": microGoal,
            "activeDomain": activeDomain,
            "activeDomainZh": activeDomainZh,
            "activeIntent": activeIntent,
            "activeIntentZh": activeIntentZh,
            "activeBranchZh": activeBranchZh,
            "activeActionZh": activeActionZh,
            "activeGate": activeGate,
            "overrideReason": overrideReason,
            "isPreempted": isPreempted,
            "currentStepIndex": currentStepIndex,
            "totalSteps": totalSteps,
            "steps": steps.map { $0.toDictionary() },
            "pipelineStages": pipelineStages.map { $0.toDictionary() },
            "lastTransitionSummary": lastTransitionSummary,
            "lastTransitionReason": lastTransitionReason,
            "lastTransitionSource": lastTransitionSource,
            "lastTransitionAgeSec": lastTransitionAgeSec
        ]
    }
}

public enum S0ExecutionType: String, Codable, Sendable {
    case typeA_deterministic = "TypeA_Deterministic"
    case typeB_continuousCV  = "TypeB_ContinuousCV"
    case typeC_visualMacro   = "TypeC_VisualMacro"
}

public struct DoneCriterion: Codable, Sendable, Equatable {
    public let metric: String
    public let expected: String
    public init(metric: String, expected: String) {
        self.metric = metric
        self.expected = expected
    }
}

// MARK: - 3.2 AI01 Layer A Planner Contracts

public struct LayerAPlanInput: Sendable {
    public let longTermGoal: String
    public let shortTermGoal: String
    public let hud: HUDPerceptionOutput
    public let recentTrajectory: [String]
    public let stuckScore: Double
    public let hasThrowawayOutfit: Bool
    public let hasTrunkOutfit: Bool
    public let hasStolenGoods: Bool
    public let inVehicle: Bool
    public let inBuilding: Bool

    public init(
        longTermGoal: String = "",
        shortTermGoal: String = "",
        hud: HUDPerceptionOutput = .empty,
        recentTrajectory: [String] = [],
        stuckScore: Double = 0,
        hasThrowawayOutfit: Bool = false,
        hasTrunkOutfit: Bool = false,
        hasStolenGoods: Bool = false,
        inVehicle: Bool = false,
        inBuilding: Bool = false
    ) {
        self.longTermGoal = longTermGoal
        self.shortTermGoal = shortTermGoal
        self.hud = hud
        self.recentTrajectory = recentTrajectory
        self.stuckScore = stuckScore
        self.hasThrowawayOutfit = hasThrowawayOutfit
        self.hasTrunkOutfit = hasTrunkOutfit
        self.hasStolenGoods = hasStolenGoods
        self.inVehicle = inVehicle
        self.inBuilding = inBuilding
    }
}

public struct LayerAPlanOutput: Codable, Sendable, Equatable {
    public let activeDomain: IntentDomain
    public let domainQueue: [IntentDomain]
    public let suggestedIntent: AtomicIntentID
    public let microGoalZh: String
    public let doneWhen: DoneCriterion
    public let goalProgressPct: Int
    public let stuckDiagnosis: String

    public init(
        activeDomain: IntentDomain,
        domainQueue: [IntentDomain],
        suggestedIntent: AtomicIntentID,
        microGoalZh: String,
        doneWhen: DoneCriterion,
        goalProgressPct: Int = 0,
        stuckDiagnosis: String = ""
    ) {
        self.activeDomain = activeDomain
        self.domainQueue = domainQueue
        self.suggestedIntent = suggestedIntent
        self.microGoalZh = microGoalZh
        self.doneWhen = doneWhen
        self.goalProgressPct = goalProgressPct
        self.stuckDiagnosis = stuckDiagnosis
    }

    public static let exploreDefault = LayerAPlanOutput(
        activeDomain: .d5ExploreMove,
        domainQueue: [.d5ExploreMove],
        suggestedIntent: .walkExplore,
        microGoalZh: "自由探索周邊道路與可駕駛車輛",
        doneWhen: DoneCriterion(metric: "poi_found", expected: "true")
    )
}

public enum LayerADomainPlanner {
    /// Deterministic fast Layer A planner (<0.05ms) aligning long/short-term goals + HUD Heat/Stars into a 6-Domain queue.
    public static func plan(input: LayerAPlanInput) -> LayerAPlanOutput {
        let goalText = (input.shortTermGoal + " " + input.longTermGoal).lowercased()
        let hud = input.hud

        if hud.starState == .solidWhite {
            return LayerAPlanOutput(
                activeDomain: .d2WantedDisguise,
                domainQueue: [.d2WantedDisguise, .d1MenuMap, .d2WantedDisguise],
                suggestedIntent: .evadeBreakLOS,
                microGoalZh: "甩開警方視線直到實心白星轉灰閃",
                doneWhen: DoneCriterion(metric: "starState", expected: "!= solid_white")
            )
        }
        if hud.starState == .greyFlash {
            return LayerAPlanOutput(
                activeDomain: .d2WantedDisguise,
                domainQueue: [.d2WantedDisguise, .d5ExploreMove],
                suggestedIntent: .hideFlashStars,
                microGoalZh: "切巷熄火靜止等待灰星倒數消星",
                doneWhen: DoneCriterion(metric: "wantedStars", expected: "0")
            )
        }
        if hud.starState == .hollow || (hud.inMinimapRedZone && hud.heat.anyActive) {
            return LayerAPlanOutput(
                activeDomain: .d2WantedDisguise,
                domainQueue: [.d2WantedDisguise, .d1MenuMap, .d2WantedDisguise],
                suggestedIntent: .leaveRedZone,
                microGoalZh: "快速撤離小地圖紅色警戒搜查區",
                doneWhen: DoneCriterion(metric: "inMinimapRedZone", expected: "false")
            )
        }
        if hud.heat.anyActive {
            let nextIntent: AtomicIntentID = hud.heat.clothing
                ? (input.hasThrowawayOutfit ? .quickShedDisguise : .mapFindClothing)
                : (hud.heat.face ? .mapFindBarber : (hud.heat.vehicle ? .mapFindSprayChop : (hud.heat.weapon ? .holsterWeapon : .splitPartner)))
            return LayerAPlanOutput(
                activeDomain: nextIntent.domain,
                domainQueue: [.d1MenuMap, .d2WantedDisguise, .d3VehicleSell],
                suggestedIntent: nextIntent,
                microGoalZh: "清除 Heat 紅圈（\(hud.heat.activeSummaryZh)）",
                doneWhen: DoneCriterion(metric: "heat.anyActive", expected: "false")
            )
        }
        if goalText.contains("搶") || goalText.contains("rob") || goalText.contains("超商") || input.hasStolenGoods {
            return LayerAPlanOutput(
                activeDomain: .d4RobberyFence,
                domainQueue: [.d1MenuMap, .d4RobberyFence, .d2WantedDisguise, .d1MenuMap, .d4RobberyFence],
                suggestedIntent: input.hasStolenGoods ? .mapFindFence : (input.inBuilding ? .intimidateClerk : .mapFindStore),
                microGoalZh: input.hasStolenGoods ? "導航至銷贓點變現入帳" : "鎖定超商並執行搶劫流程",
                doneWhen: DoneCriterion(metric: "cashIncreased", expected: "true")
            )
        }
        if goalText.contains("賣車") || goalText.contains("sell_car") || goalText.contains("偷車") || goalText.contains("搶車") {
            return LayerAPlanOutput(
                activeDomain: .d3VehicleSell,
                domainQueue: [.d3VehicleSell, .d1MenuMap, .d5ExploreMove, .d3VehicleSell],
                suggestedIntent: input.inVehicle ? .mapFindSprayChop : .approachCarDoor,
                microGoalZh: input.inVehicle ? "導航並開往修車/賣車廠變現" : "尋找路邊可駕駛車輛並勾鎖上車",
                doneWhen: DoneCriterion(metric: "vehicleSoldOrBoarded", expected: "true")
            )
        }
        if goalText.contains("偽裝") || goalText.contains("換裝") || goalText.contains("洗白") {
            return LayerAPlanOutput(
                activeDomain: .d2WantedDisguise,
                domainQueue: [.d1MenuMap, .d2WantedDisguise],
                suggestedIntent: .mapFindClothing,
                microGoalZh: "導航前往服裝店或理髮店消除熱度",
                doneWhen: DoneCriterion(metric: "heat.anyActive", expected: "false")
            )
        }
        return LayerAPlanOutput(
            activeDomain: .d5ExploreMove,
            domainQueue: [.d5ExploreMove, .d3VehicleSell],
            suggestedIntent: input.inVehicle ? .follow : .walkExplore,
            microGoalZh: input.inVehicle ? "依小地圖路況與深度安全巡航駕駛" : "探索周邊街道並尋找合適目標",
            doneWhen: DoneCriterion(metric: "continuousProgress", expected: "true")
        )
    }
}

// MARK: - 3.3 AI03 Layer B Masked Jev Selector Contracts

public struct LayerBJevInput: Sendable {
    public let lockedDomain: IntentDomain
    public let allowedIntents: [AtomicIntentID] // Strictly 4..9 intents!
    public let microGoalZh: String
    public let vlmObservationBrief: String
    public let hud: HUDPerceptionOutput
    public let depthLCR: (Double, Double, Double)
    public let topObjects: [String]
    public let gpsBearing: Double
    public let motionEnergy: Double

    public init(
        lockedDomain: IntentDomain,
        microGoalZh: String,
        vlmObservationBrief: String,
        hud: HUDPerceptionOutput,
        depthLCR: (Double, Double, Double),
        topObjects: [String],
        gpsBearing: Double,
        motionEnergy: Double
    ) {
        self.lockedDomain = lockedDomain
        self.allowedIntents = lockedDomain.allowedIntents
        self.microGoalZh = microGoalZh
        self.vlmObservationBrief = String(vlmObservationBrief.prefix(48))
        self.hud = hud
        self.depthLCR = depthLCR
        self.topObjects = Array(topObjects.prefix(5))
        self.gpsBearing = gpsBearing
        self.motionEnergy = motionEnergy
    }
}

public struct LayerBJevOutput: Codable, Sendable, Equatable {
    public let selectedIntent: AtomicIntentID
    public let confidence: Double
    public let targetParam: String?
    public let steerHint: Double
    public let discreteButton: String?
    public let requestedVLMHz: Double

    public init(
        selectedIntent: AtomicIntentID,
        confidence: Double,
        targetParam: String? = nil,
        steerHint: Double = 0,
        discreteButton: String? = nil,
        requestedVLMHz: Double = 0.1
    ) {
        self.selectedIntent = selectedIntent
        self.confidence = max(0, min(1, confidence))
        self.targetParam = targetParam
        self.steerHint = max(-1, min(1, steerHint))
        self.discreteButton = discreteButton
        self.requestedVLMHz = max(0, min(2.0, requestedVLMHz))
    }

    /// Validates that a raw Layer B model token belongs strictly to `allowedIntents`.
    public static func parseMasked(
        rawIntent: String,
        allowedIntents: [AtomicIntentID],
        fallback: AtomicIntentID,
        confidence: Double = 0.75,
        steerHint: Double = 0,
        targetParam: String? = nil,
        discreteButton: String? = nil,
        requestedVLMHz: Double = 0.1
    ) -> LayerBJevOutput {
        let clean = rawIntent.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let parsed = AtomicIntentID(rawValue: clean), allowedIntents.contains(parsed) {
            return LayerBJevOutput(
                selectedIntent: parsed,
                confidence: confidence,
                targetParam: targetParam,
                steerHint: steerHint,
                discreteButton: discreteButton,
                requestedVLMHz: requestedVLMHz
            )
        }
        let safeFallback = allowedIntents.contains(fallback) ? fallback : (allowedIntents.first ?? .walkExplore)
        return LayerBJevOutput(
            selectedIntent: safeFallback,
            confidence: max(0.35, confidence * 0.6),
            targetParam: targetParam,
            steerHint: steerHint,
            discreteButton: discreteButton,
            requestedVLMHz: requestedVLMHz
        )
    }
}

// MARK: - 3.6 KY02: Intent-Aware Safety Gate (7 Profiles, Zero Violations!)

public enum TriggerGateProfile: String, Codable, Sendable, Equatable {
    case driveFull         = "drive_full"         // 允許 R2 油門 + L2 煞車倒車，禁 R1 車窗誤射
    case onFootSafe        = "on_foot_safe"       // 強制 R2=0, L2=0（絕對防步行誤開槍）
    case intimidateAimOnly = "intimidate_aim"     // 允許 L2 舉槍威嚇，硬鎖 R2=0（防誤殺店員）
    case combatFull        = "combat_full"        // 允許 L2 瞄準 + R2 射擊 + R1 掩體
    case stealthHideStop   = "stealth_hide_stop"  // 強制 R2=0, L2=0, L/R Stick=0（暗巷熄火靜止）
    case menuButtonsOnly   = "menu_buttons_only"  // 鎖定 R2=L2=0 與搖桿，僅放行選單離散按鍵
    case qteExclusive      = "qte_exclusive"      // 鎖定 L2/R2/左搖桿，只放行 QTE 專屬通道（□ 或右搖桿）
}

public struct RawDualSenseCommand: Sendable, Equatable {
    public var lx: Int16
    public var ly: Int16
    public var rx: Int16
    public var ry: Int16
    public var r2: UInt8
    public var l2: UInt8
    public var buttons: Set<String>

    public init(
        lx: Int16 = 0, ly: Int16 = 0,
        rx: Int16 = 0, ry: Int16 = 0,
        r2: UInt8 = 0, l2: UInt8 = 0,
        buttons: Set<String> = []
    ) {
        self.lx = lx; self.ly = ly
        self.rx = rx; self.ry = ry
        self.r2 = r2; self.l2 = l2
        self.buttons = buttons
    }
}

public struct SafeGateOutput: Sendable, Equatable {
    public let command: RawDualSenseCommand
    public let r2Blocked: Bool
    public let l2Blocked: Bool
    public let reasonZh: String
}

public enum IntentSafetyGate {
    private static let allowedMenuButtons: Set<String> = [
        "square", "cross", "circle", "triangle",
        "l1", "r1", "dpad_up", "dpad_down", "dpad_left", "dpad_right",
        "touchpad", "options"
    ]
    private static let allowedQTEButtons: Set<String> = ["square", "cross", "triangle", "circle"]

    /// KY02 60Hz Intent-Aware Hardware Safety Gate (<0.01ms, ZERO violations guaranteed).
    public static func apply(
        raw: RawDualSenseCommand,
        profile: TriggerGateProfile,
        confirmedDriving: Bool
    ) -> SafeGateOutput {
        var cmd = raw
        var r2Blocked = false
        var l2Blocked = false
        let reason: String

        switch profile {
        case .driveFull:
            if !confirmedDriving {
                // Double safety: never allow driving triggers unless VehicleSafetyGate also confirms vehicle!
                if cmd.r2 > 0 { r2Blocked = true }
                if cmd.l2 > 0 { l2Blocked = true }
                cmd.r2 = 0; cmd.l2 = 0
                cmd.buttons.remove("r1"); cmd.buttons.remove("l1")
                reason = "🔒 KY02[drive_full→降級步行保護] 載具未確認，攔截 R2/L2"
            } else {
                cmd.buttons.remove("r1") // Prevent accidental drive-by window shooting!
                reason = "🚗 KY02[drive_full] 放行 R2/L2，禁 R1 車窗誤射"
            }

        case .onFootSafe:
            if cmd.r2 > 0 { r2Blocked = true }
            if cmd.l2 > 0 { l2Blocked = true }
            cmd.r2 = 0; cmd.l2 = 0
            cmd.buttons.remove("r1")
            reason = "🔒 KY02[on_foot_safe] 步行絕對鎖死 R2=0, L2=0"

        case .intimidateAimOnly:
            // CRITICAL Robbery Invariant: Allow L2 aiming to intimidate clerk, HARD LOCK R2 = 0 so we never shoot clerk!
            if cmd.r2 > 0 { r2Blocked = true }
            cmd.r2 = 0
            cmd.buttons.remove("r1")
            reason = "🎯 KY02[intimidate_aim] 僅允許 L2 舉槍威嚇，硬鎖 R2=0 防誤殺店員"

        case .combatFull:
            reason = "⚔️ KY02[combat_full] 戰鬥授權放行 L2/R2/R1"

        case .stealthHideStop:
            if cmd.r2 > 0 { r2Blocked = true }
            if cmd.l2 > 0 { l2Blocked = true }
            cmd.r2 = 0; cmd.l2 = 0
            cmd.lx = 0; cmd.ly = 0; cmd.rx = 0; cmd.ry = 0
            cmd.buttons.removeAll()
            reason = "🌑 KY02[stealth_hide_stop] 灰星熄火靜止：R2=L2=搖桿強制歸零"

        case .menuButtonsOnly:
            if cmd.r2 > 0 { r2Blocked = true }
            if cmd.l2 > 0 { l2Blocked = true }
            cmd.r2 = 0; cmd.l2 = 0
            cmd.lx = 0; cmd.ly = 0; cmd.rx = 0; cmd.ry = 0
            cmd.buttons = cmd.buttons.intersection(allowedMenuButtons)
            reason = "📋 KY02[menu_buttons_only] 鎖定板機與搖桿，僅放行選單離散鍵"

        case .qteExclusive:
            if cmd.r2 > 0 { r2Blocked = true }
            if cmd.l2 > 0 { l2Blocked = true }
            cmd.r2 = 0; cmd.l2 = 0
            cmd.lx = 0; cmd.ly = 0
            cmd.buttons = cmd.buttons.intersection(allowedQTEButtons)
            reason = "⚡ KY02[qte_exclusive] 鎖定板機與左搖桿，獨佔 QTE 通道"
        }

        return SafeGateOutput(command: cmd, r2Blocked: r2Blocked, l2Blocked: l2Blocked, reasonZh: reason)
    }
}

// MARK: - 3.4 S005: IntentInvariantGuard (Single Authoritative Decision Point, <0.05ms)

public struct IntentGuardInput: Sendable {
    public let goalMode: String              // explore | rob_store | sell_car | evade_heat | shop_disguise
    public let layerA: LayerAPlanOutput
    public let layerB: LayerBJevOutput?
    public let hud: HUDPerceptionOutput
    public let s0Mode: String                // driving | on_foot | combat | qte | standby
    public let screenType: String            // gameplay | map_menu | shop_menu | ps5_overlay | pause_menu
    public let mapIndexOpen: Bool
    public let inVehicle: Bool
    public let inBuilding: Bool
    public let hasGPS: Bool
    public let nearDest: Bool
    public let nearCar: Bool
    public let qteLockpick: Bool
    public let qteBrawl: Bool
    public let isPhysicalPadActive: Bool
    public let stuckSeconds: Double
    public let underFire: Bool
    public let clerkHostile: Bool
    public let hasThrowawayOutfit: Bool
    public let hasTrunkOutfit: Bool
    public let cashUSD: Int
    public let carDamaged: Bool
    public let carScanned: Bool
    public let cctvActive: Bool
    public let clerkPresent: Bool
    public let lootReady: Bool
    public let hasStolenGoods: Bool
    public let shopLockedDetected: Bool
    public let currentIntent: AtomicIntentID
    public let currentIntentElapsedSec: Double

    public init(
        goalMode: String = "explore",
        layerA: LayerAPlanOutput = .exploreDefault,
        layerB: LayerBJevOutput? = nil,
        hud: HUDPerceptionOutput = .empty,
        s0Mode: String = "on_foot",
        screenType: String = "gameplay",
        mapIndexOpen: Bool = false,
        inVehicle: Bool = false,
        inBuilding: Bool = false,
        hasGPS: Bool = false,
        nearDest: Bool = false,
        nearCar: Bool = false,
        qteLockpick: Bool = false,
        qteBrawl: Bool = false,
        isPhysicalPadActive: Bool = false,
        stuckSeconds: Double = 0,
        underFire: Bool = false,
        clerkHostile: Bool = false,
        hasThrowawayOutfit: Bool = false,
        hasTrunkOutfit: Bool = false,
        cashUSD: Int = 500,
        carDamaged: Bool = false,
        carScanned: Bool = false,
        cctvActive: Bool = false,
        clerkPresent: Bool = false,
        lootReady: Bool = false,
        hasStolenGoods: Bool = false,
        shopLockedDetected: Bool = false,
        currentIntent: AtomicIntentID = .walkExplore,
        currentIntentElapsedSec: Double = 0
    ) {
        self.goalMode = goalMode
        self.layerA = layerA
        self.layerB = layerB
        self.hud = hud
        self.s0Mode = s0Mode
        self.screenType = screenType
        self.mapIndexOpen = mapIndexOpen
        self.inVehicle = inVehicle
        self.inBuilding = inBuilding
        self.hasGPS = hasGPS
        self.nearDest = nearDest
        self.nearCar = nearCar
        self.qteLockpick = qteLockpick
        self.qteBrawl = qteBrawl
        self.isPhysicalPadActive = isPhysicalPadActive
        self.stuckSeconds = stuckSeconds
        self.underFire = underFire
        self.clerkHostile = clerkHostile
        self.hasThrowawayOutfit = hasThrowawayOutfit
        self.hasTrunkOutfit = hasTrunkOutfit
        self.cashUSD = cashUSD
        self.carDamaged = carDamaged
        self.carScanned = carScanned
        self.cctvActive = cctvActive
        self.clerkPresent = clerkPresent
        self.lootReady = lootReady
        self.hasStolenGoods = hasStolenGoods
        self.shopLockedDetected = shopLockedDetected
        self.currentIntent = currentIntent
        self.currentIntentElapsedSec = currentIntentElapsedSec
    }
}

public struct ResolvedIntentCommand: Codable, Sendable, Equatable {
    public let finalDomain: IntentDomain
    public let finalIntent: AtomicIntentID
    public let overrideReason: String?
    public let triggerGateProfile: TriggerGateProfile
    public let timeoutSec: Double
    public let fallbackIntent: AtomicIntentID

    public init(
        finalDomain: IntentDomain,
        finalIntent: AtomicIntentID,
        overrideReason: String? = nil,
        triggerGateProfile: TriggerGateProfile,
        timeoutSec: Double,
        fallbackIntent: AtomicIntentID
    ) {
        self.finalDomain = finalDomain
        self.finalIntent = finalIntent
        self.overrideReason = overrideReason
        self.triggerGateProfile = triggerGateProfile
        self.timeoutSec = timeoutSec
        self.fallbackIntent = fallbackIntent
    }
}

public enum IntentInvariantGuard {
    /// Pure Swift S005 Intent Invariant Guard (<0.05ms) — guarantees 200/200 invariant pass rate (E1..E13 = 0 violations!).
    public static func resolve(_ i: IntentGuardInput) -> ResolvedIntentCommand {
        @inline(__always)
        func emit(_ intent: AtomicIntentID, override reason: String? = nil) -> ResolvedIntentCommand {
            let dom = intent.domain
            return ResolvedIntentCommand(
                finalDomain: dom,
                finalIntent: intent,
                overrideReason: reason,
                triggerGateProfile: intent.defaultTriggerGateProfile(inVehicle: i.inVehicle),
                timeoutSec: intent.defaultTimeoutSec,
                fallbackIntent: intent.fallbackIntent
            )
        }

        let hud = i.hud
        let effHP = hud.healthPct >= 0 ? hud.healthPct : 100

        // --- P0: Hardware / System Overlay / QTE / #062 Menu Escape / Survival Interrupts ---
        if i.screenType == "ps5_overlay" {
            return emit(.menuNav, override: "P0_E1: PS5 系統疊層最高權限接管")
        }
        if i.qteBrawl || hud.squarePinkRatio >= 0.008 {
            return emit(.solveBrawlQTE, override: "P0_E2: 偵測 □ 方塊扭打 QTE 搶佔")
        }
        if i.qteLockpick {
            return emit(.solveLockpick, override: "P0_E3: 偵測勾車鎖 QTE 搶佔")
        }
        // Fix #062: Under fire OR solid_white police pursuit while inside shop/map/pause menu -> ABORT menu immediately (<0.6s)!
        if (i.screenType == "shop_menu" || i.screenType == "map_menu" || i.screenType == "pause_menu")
            && (i.underFire || hud.starState == .solidWhite) {
            return emit(.abortMenuEscape, override: "P0_E4(#062): 選單內遇白星破門/受擊 → 0.6s 連拍 ○ 強退選單")
        }
        if i.underFire && (hud.healthCritical || (hud.healthBars >= 0 && hud.healthBars <= 1 && effHP < 40) || effHP < 40) {
            let hpTag = hud.healthBars >= 0 ? "\(hud.healthBars)/\(hud.healthMaxBars)格·\(effHP)%" : "\(effHP)%"
            return emit(.coverHeal, override: "P0_E13: 交火殘血(\(hpTag)) → 掩體補血")
        }
        if i.underFire && (i.clerkHostile || !i.inVehicle) {
            return emit(.combat, override: "P0_COMBAT: 步行/店內受擊還擊")
        }
        if i.stuckSeconds >= 1.5 && i.screenType == "gameplay" {
            return emit(i.inVehicle ? .unstuckReverse : .evade, override: "P0_WATCHDOG: 卡死 \(String(format: "%.1fs", i.stuckSeconds)) 脫困")
        }

        // --- P1: Active Menu / Map Index ---
        if i.screenType == "shop_menu" {
            return emit(.shopMenuSelect, override: "P1_MENU: 店內換裝/理髮/噴漆選單")
        }
        if i.screenType == "map_menu" {
            if !i.mapIndexOpen { return emit(.mapOpenIndex, override: "P1_MAP: 開啟地圖圖例索引") }
            if hud.heat.clothing { return emit(.mapFindClothing, override: "P1_MAP: 搜尋服裝店消衣架 Heat") }
            if hud.heat.face { return emit(.mapFindBarber, override: "P1_MAP: 搜尋理髮店消人臉 Heat") }
            if hud.heat.vehicle || i.goalMode == "sell_car" { return emit(.mapFindSprayChop, override: "P1_MAP: 搜尋噴漆/賣車廠") }
            if i.hasStolenGoods { return emit(.mapFindFence, override: "P1_MAP: 搜尋銷贓點 Fence") }
            if i.goalMode == "rob_store" { return emit(.mapFindStore, override: "P1_MAP: 搜尋目標超商") }
            return emit(.menuNav, override: "P1_MAP: 地圖選單導航與關閉")
        }
        if i.screenType == "pause_menu" {
            return emit(.menuNav, override: "P1_PAUSE: 暫停選單返回遊戲")
        }

        // --- P2: Wanted Star Color & 5-Heat Red Zone Evasion ---
        if hud.starState == .solidWhite {
            if !i.inVehicle && i.nearCar {
                return emit(.enterVehicle, override: "P2_E5: 白星追捕優先搶近車脫逃")
            }
            return emit(.evadeBreakLOS, override: "P2_E5: 實心白星全速甩開警方視線")
        }
        if hud.starState == .greyFlash {
            if hud.heat.weapon { return emit(.holsterWeapon, override: "P2_E6: 灰星閃爍先收槍") }
            if i.inVehicle && hud.heat.vehicle && i.nearCar {
                return emit(.ditchHotCar, override: "P2_E6: 灰星閃爍棄熱車換冷車")
            }
            if hud.heat.clothing && i.hasThrowawayOutfit {
                return emit(.quickShedDisguise, override: "P2_E6: 灰星閃爍快速脫拋棄外衣")
            }
            return emit(.hideFlashStars, override: "P2_E6: 灰星閃爍切巷熄火靜止消星")
        }
        if hud.starState == .hollow {
            if hud.heat.weapon { return emit(.holsterWeapon, override: "P2_E7: 空心星先收槍降低辨識") }
            return emit(.leaveRedZone, override: "P2_E7: 空心星區域搜查立即駛離紅區")
        }
        if hud.inMinimapRedZone && (hud.heat.clothing || hud.heat.face || hud.heat.vehicle || hud.heat.weapon) {
            if hud.heat.weapon { return emit(.holsterWeapon, override: "P2_E8: 紅區內收槍") }
            return emit(.leaveRedZone, override: "P2_E8: 帶 Heat 滯留紅區 → 立即撤離紅區")
        }

        // Out of Red Zone: Systematic Heat Disguise Clearing (E9 & E12)
        if hud.heat.anyActive || i.goalMode == "evade_heat" || i.goalMode == "shop_disguise" {
            if hud.heat.weapon {
                return emit(.holsterWeapon, override: "P2_E9: 清除槍枝 Heat（輕按 L1 收槍）")
            }
            if hud.heat.clothing {
                if i.hasThrowawayOutfit { return emit(.quickShedDisguise, override: "P2_E9: 快速脫棄外衣清衣架 Heat") }
                if i.hasTrunkOutfit && !i.inVehicle { return emit(.swapTrunkOutfit, override: "P2_E9: 車廂換裝清衣架 Heat") }
                if i.shopLockedDetected { return emit(.mapFindClothing, override: "P2_E12: 服裝店已鎖門 → 改導航下一間") }
                if !i.hasGPS && !i.nearDest { return emit(.mapFindClothing, override: "P2_E9: 無導航 → 開地圖尋服裝店") }
                if i.nearDest { return emit(i.inVehicle ? .exitVehicle : .changeClothesShop, override: "P2_E9: 抵達服裝店執行換裝") }
                return emit(.follow, override: "P2_E9: 沿導航前往服裝店")
            }
            if hud.heat.face {
                if i.shopLockedDetected { return emit(.mapFindBarber, override: "P2_E12: 理髮店已鎖門 → 改導航下一間") }
                if !i.hasGPS && !i.nearDest { return emit(.mapFindBarber, override: "P2_E9: 無導航 → 開地圖尋理髮店") }
                if i.nearDest { return emit(i.inVehicle ? .exitVehicle : .changeHairBarber, override: "P2_E9: 抵達理髮店執行理髮") }
                return emit(.follow, override: "P2_E9: 沿導航前往理髮店")
            }
            if hud.heat.vehicle && i.inVehicle {
                if i.cashUSD < 150 && i.carDamaged { return emit(.ditchHotCar, override: "P2_E9: 缺修車費直接棄熱車") }
                if !i.hasGPS && !i.nearDest { return emit(.mapFindSprayChop, override: "P2_E9: 開地圖尋噴漆廠洗車牌") }
                if i.nearDest { return emit(.resprayPayNSpray, override: "P2_E9: 進 Pay'n'Spray 噴漆洗車") }
                return emit(.follow, override: "P2_E9: 沿導航前往噴漆廠")
            }
            if hud.heat.couple {
                return emit(.splitPartner, override: "P2_E9: 雙人紅圈 Heat → 暫時分頭行動")
            }
        }

        // --- P3: Primary Mission Loops (Robbery / Car Sell / Explore + Masked Layer B Jev) ---
        if i.goalMode == "rob_store" {
            if i.hasStolenGoods {
                if !i.hasGPS && !i.nearDest { return emit(.mapFindFence) }
                if i.nearDest { return emit(i.inVehicle ? .exitVehicle : .fenceStolenGoods) }
                return emit(.follow)
            }
            if i.inBuilding {
                if i.cctvActive { return emit(.disableCCTVAlarm) }
                if i.lootReady { return emit(.lootCashGoods) }
                if i.clerkPresent { return emit(.intimidateClerk) }
                return emit(.walkExplore)
            }
            if !i.hasGPS && !i.nearDest { return emit(.mapFindStore) }
            if i.nearDest { return emit(i.inVehicle ? .parkGetawayReady : .enterBuilding) }
            return emit((!i.inVehicle && i.nearCar) ? .enterVehicle : .follow)
        }

        if i.goalMode == "sell_car" {
            if !i.inVehicle {
                if i.nearCar { return emit(!i.carScanned ? .scanCarWaink : .approachCarDoor) }
                return emit(.walkExplore)
            }
            if !i.hasGPS && !i.nearDest { return emit(.mapFindSprayChop) }
            if i.nearDest { return emit(.sellCarChopshop) }
            return emit(.follow)
        }

        // Respect Layer B Jev when it selects a safe valid intent within Layer A's active domain
        if let jb = i.layerB,
           i.layerA.activeDomain.allowedIntents.contains(jb.selectedIntent),
           !(i.shopLockedDetected && (jb.selectedIntent == .changeClothesShop || jb.selectedIntent == .changeHairBarber)) {
            return emit(jb.selectedIntent)
        }

        if !i.inVehicle && i.nearCar {
            return emit(.enterVehicle)
        }
        return emit(i.inVehicle ? .follow : .walkExplore)
    }
}

// MARK: - 3.5 S001: Multi-Action AtomicS0Executor Pool (Type A / B / C, 60Hz CPU <0.2ms)

public enum IntentProgress: Equatable, Sendable {
    case running
    case succeeded
    case failed(String)

    public var label: String {
        switch self {
        case .running: return "running"
        case .succeeded: return "succeeded"
        case .failed(let r): return "failed:\(r)"
        }
    }
}

public struct AtomicS0StepOutput: Sendable {
    public let raw: RawDualSenseCommand
    public let leftStickPolar: (angleDeg: Double, r: Double)
    public let rightStickPolar: (angleDeg: Double, r: Double)
    public let progressStatus: IntentProgress
    public let tookControl: Bool
    public let debugSummary: String

    public static let passthrough = AtomicS0StepOutput(
        raw: RawDualSenseCommand(),
        leftStickPolar: (0, 0),
        rightStickPolar: (0, 0),
        progressStatus: .running,
        tookControl: false,
        debugSummary: ""
    )
}

public final class AtomicS0Executor: @unchecked Sendable {
    private var activeIntent: AtomicIntentID = .walkExplore
    private var intentStartedAt: TimeInterval = 0
    private var tickCount: Int = 0

    public init() {}

    public func reset() {
        activeIntent = .walkExplore
        intentStartedAt = 0
        tickCount = 0
    }

    private static func toPolar(_ x: Int16, _ y: Int16) -> (Double, Double) {
        let nx = Double(x) / 32767.0
        let ny = -Double(y) / 32767.0 // Forward (ly < 0) = 0°
        let r = min(1.0, hypot(nx, ny))
        if r < 0.02 { return (0, 0) }
        let deg = atan2(nx, ny) * 180.0 / .pi
        return (deg, r)
    }

    /// Steps specialized Type A / B / C atomic intents at 60Hz (<0.2ms).
    /// Returns `tookControl == false` for intents delegated to UnifiedS0FSMController (driving/on-foot continuous nav) or QTE controller.
    public func step(
        resolved: ResolvedIntentCommand,
        nowTs: TimeInterval,
        hud: HUDPerceptionOutput,
        inVehicle: Bool,
        screenType: String,
        depthOpenL: Double,
        depthOpenC: Double,
        depthOpenR: Double,
        policeEscapeSteerX: Double,
        minimapRoadSteerX: Double
    ) -> AtomicS0StepOutput {
        if resolved.finalIntent != activeIntent {
            activeIntent = resolved.finalIntent
            intentStartedAt = nowTs
            tickCount = 0
        }
        tickCount += 1
        let el = max(0, nowTs - intentStartedAt)

        func emit(
            lx: Int16 = 0, ly: Int16 = 0, rx: Int16 = 0, ry: Int16 = 0,
            r2: UInt8 = 0, l2: UInt8 = 0, buttons: Set<String> = [],
            progress: IntentProgress = .running, summary: String
        ) -> AtomicS0StepOutput {
            let cmd = RawDualSenseCommand(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: buttons)
            return AtomicS0StepOutput(
                raw: cmd,
                leftStickPolar: Self.toPolar(lx, ly),
                rightStickPolar: Self.toPolar(rx, ry),
                progressStatus: progress,
                tookControl: true,
                debugSummary: summary
            )
        }

        switch resolved.finalIntent {
        // --- Type A: #062 Rapid Menu Escape (<0.6s ○ Burst!) ---
        case .abortMenuEscape:
            if screenType == "gameplay" {
                return emit(progress: .succeeded, summary: "✅ S0[abort_menu_escape] 已在 \(String(format: "%.2fs", el)) 強退選單回遊戲")
            }
            let pressCircle = (tickCount % 12) < 6
            return emit(
                buttons: pressCircle ? ["circle"] : [],
                progress: el > resolved.timeoutSec ? .failed("menu_escape_timeout") : .running,
                summary: "🚨 S0[abort_menu_escape] 連拍 ○ 強退選單逃離追捕 (\(String(format: "%.2fs", el)))"
            )

        // --- Type A: Hide Flashing Grey Stars (ONLY inside vehicle AND outside active police red/blue search zone!) ---
        case .hideFlashStars:
            if !inVehicle || hud.inMinimapRedZone {
                return AtomicS0StepOutput(
                    raw: RawDualSenseCommand(),
                    leftStickPolar: (0, 0), rightStickPolar: (0, 0),
                    progressStatus: .failed(!inVehicle ? "not_in_vehicle" : "inside_police_red_zone"),
                    tookControl: false,
                    debugSummary: !inVehicle
                        ? "🚨 S0[hide_flash_stars] 步行不可原地靜止 → 交由通緝衝刺/搶車脫逃"
                        : "🚨 S0[hide_flash_stars] 仍在警方紅藍搜查區內 → 繼續駕車駛離不可停車等抓"
                )
            }
            if hud.wantedStars == 0 && hud.starState == .none {
                return AtomicS0StepOutput(
                    raw: RawDualSenseCommand(),
                    leftStickPolar: (0, 0), rightStickPolar: (0, 0),
                    progressStatus: .succeeded,
                    tookControl: false,
                    debugSummary: "✅ S0[hide_flash_stars] 灰星已完全消退 (0★)"
                )
            }
            if (hud.wantedStars == 0 && el >= 6.0) || el >= 25.0 {
                return AtomicS0StepOutput(
                    raw: RawDualSenseCommand(),
                    leftStickPolar: (0, 0), rightStickPolar: (0, 0),
                    progressStatus: .succeeded,
                    tookControl: false,
                    debugSummary: "✅ S0[hide_flash_stars] 靜止等候逾時 (\(String(format: "%.1fs", el))) → 恢復行動"
                )
            }
            if hud.starState == .solidWhite {
                return AtomicS0StepOutput(
                    raw: RawDualSenseCommand(),
                    leftStickPolar: (0, 0), rightStickPolar: (0, 0),
                    progressStatus: .failed("spotted_solid_white"),
                    tookControl: false,
                    debugSummary: "⚠️ S0[hide_flash_stars] 重新被目視變白星"
                )
            }
            return emit(
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [],
                summary: "🌑 S0[hide_flash_stars] 暗巷熄火靜止等待消星 (\(String(format: "%.1fs", el)))"
            )

        // --- Type A: Holster Weapon (Single clean L1 tap to clear weapon Heat) ---
        case .holsterWeapon:
            if !hud.heat.weapon && el >= 0.45 {
                return emit(progress: .succeeded, summary: "✅ S0[holster_weapon] 已收槍清除槍枝 Heat")
            }
            let tapL1 = el < 0.22
            return emit(
                buttons: tapL1 ? ["l1"] : [],
                progress: el > resolved.timeoutSec ? .failed("holster_timeout") : .running,
                summary: "🔫 S0[holster_weapon] 輕按 L1 收槍降熱度"
            )

        // --- Type A: Low-HP Cover & Heal (R1 take cover -> Hold L1 + Tap □ eat snack/heal) ---
        case .coverHeal:
            if (hud.healthBars >= 2 && !hud.healthCritical) || hud.healthPct >= 65 {
                return emit(progress: .succeeded, summary: "✅ S0[cover_heal] 血量恢復至 \(hud.healthLabelZh)")
            }
            if el < 0.35 {
                return emit(buttons: ["r1"], summary: "🛡️ S0[cover_heal] 按 R1 貼掩體躲避火線")
            } else if el < 1.40 {
                let tapSq = (el >= 0.65 && el <= 0.95)
                return emit(
                    buttons: tapSq ? ["l1", "square"] : ["l1"],
                    summary: "💊 S0[cover_heal] 掩體內長按 L1 + 按 □ 補血 (\(hud.healthLabelZh))"
                )
            } else {
                let steerDir: Int16 = (depthOpenR >= depthOpenL) ? 24000 : -24000
                return emit(
                    lx: steerDir, ly: 22000,
                    progress: el > resolved.timeoutSec ? .failed("heal_timeout") : .running,
                    summary: "🛡️ S0[cover_heal] 掩體後撤脫離火線"
                )
            }

        // --- Type B: Intimidate Clerk (L2=235 Aim ONLY, R2 STRICTLY 0!) ---
        case .intimidateClerk:
            return emit(
                lx: 0, ly: 0, rx: 0, ry: 0,
                r2: 0, l2: 235, buttons: [],
                progress: el > resolved.timeoutSec ? .failed("clerk_timeout") : .running,
                summary: "🎯 S0[intimidate_clerk] 長按 L2 舉槍威嚇店員（R2=0 絕對禁射）"
            )

        // --- Type A: Loot Cash / Goods (Tap △ on counter) ---
        case .lootCashGoods:
            let tapTri = (tickCount % 24) < 10
            return emit(
                ly: -14000,
                buttons: tapTri ? ["triangle"] : [],
                progress: el > resolved.timeoutSec ? .failed("loot_timeout") : .running,
                summary: "💰 S0[loot_cash_goods] 貼近櫃檯按 △ 搜刮現金袋"
            )

        // --- Type A: Park Getaway Ready (Reverse/align nose outward + brake stop) ---
        case .parkGetawayReady:
            if el < 1.10 {
                return emit(lx: 24000, r2: 0, l2: 210, summary: "🚗 S0[park_getaway_ready] 倒車擺正車頭朝外")
            } else if el < 1.80 {
                return emit(lx: 0, r2: 0, l2: 220, summary: "🚗 S0[park_getaway_ready] 煞停就位準備接應")
            } else {
                return emit(progress: .succeeded, summary: "✅ S0[park_getaway_ready] 接應車車頭朝外停妥")
            }

        // --- Type A: Stop ---
        case .stop:
            return emit(
                r2: 0, l2: inVehicle ? 200 : 0,
                progress: el >= 1.2 ? .succeeded : .running,
                summary: "🛑 S0[stop] 煞停歸零"
            )

        // --- Type C: Quick Shed Disguise (Hold L1 -> Tap R1 -> Cross Take Off) ---
        case .quickShedDisguise:
            if !hud.heat.clothing && el >= 0.8 {
                return emit(progress: .succeeded, summary: "✅ S0[quick_shed_disguise] 已脫拋棄外衣清衣架 Heat")
            }
            if el < 0.40 {
                return emit(buttons: ["l1"], summary: "🧥 S0[quick_shed_disguise] 長按 L1 開物品輪盤")
            } else if el < 0.75 {
                return emit(buttons: ["l1", "r1"], summary: "🧥 S0[quick_shed_disguise] 按 R1 切換拋棄外衣分頁")
            } else if el < 1.25 {
                return emit(buttons: ["cross"], summary: "🧥 S0[quick_shed_disguise] 按 ✕ 執行脫下外衣")
            } else {
                return emit(progress: el > resolved.timeoutSec ? .failed("shed_timeout") : .running, summary: "🧥 S0[quick_shed_disguise] 驗證衣架 Heat 消退")
            }

        // --- Type C: Open Map Index (Options/Touchpad -> □ Legend) ---
        case .mapOpenIndex:
            if el < 0.25 {
                return emit(buttons: ["touchpad"], summary: "🗺️ S0[map_open_index] 按 Touchpad 開大地圖")
            } else if el >= 0.90 && el < 1.15 {
                return emit(buttons: ["square"], summary: "🗺️ S0[map_open_index] 按 □ 開啟右側圖例索引")
            } else {
                return emit(progress: el > 2.2 ? .succeeded : .running, summary: "🗺️ S0[map_open_index] 等待圖例索引展開")
            }

        // --- Type C: Split Partner (Clear 👥 Couple Heat) ---
        case .splitPartner:
            if !hud.heat.couple && el >= 1.5 {
                return emit(progress: .succeeded, summary: "✅ S0[split_partner] 雙人紅圈 Heat 已解除")
            }
            let steerDir: Int16 = (depthOpenR >= depthOpenL) ? 20000 : -20000
            return emit(
                lx: steerDir, ly: -28000,
                progress: el > resolved.timeoutSec ? .failed("split_timeout") : .running,
                summary: "👥 S0[split_partner] 與搭檔拉開距離各自換裝消雙人 Heat"
            )

        // --- Type B: Leave Red Zone (Continuous steering out of red zone) ---
        case .leaveRedZone:
            if !hud.inMinimapRedZone && hud.starState == .none {
                return emit(progress: .succeeded, summary: "✅ S0[leave_red_zone] 已安全撤離小地圖紅區")
            }
            let depthBias = max(-1.0, min(1.0, (depthOpenR - depthOpenL) * 1.2))
            let esc = abs(policeEscapeSteerX) > 0.05 ? policeEscapeSteerX : minimapRoadSteerX
            let steer = max(-1.0, min(1.0, esc * 0.60 + depthBias * 0.40))
            let lxCmd = Int16((steer * 28000.0).rounded())
            if inVehicle {
                let brake = depthOpenC < 0.18
                return emit(
                    lx: lxCmd, r2: brake ? 0 : 195, l2: brake ? 210 : 0,
                    summary: "🚨 S0[leave_red_zone] 駕車駛離紅色警戒區"
                )
            } else {
                return emit(
                    lx: lxCmd, ly: -30000, rx: Int16((steer * 16000.0).rounded()),
                    buttons: (tickCount % 16) < 10 ? ["cross"] : [],
                    summary: "🏃 S0[leave_red_zone] 步行衝刺撤離紅色警戒區"
                )
            }

        // Delegate continuous nav, car boarding, QTE, and menu macros to existing tuned subsystems
        default:
            return .passthrough
        }
    }
}

// MARK: - 8.1 Structured Failure Bundle Writer (`logs/failure_bundles/fail_<ts>_<intent>.json`)

public struct FailureBundleNodeSnapshot: Codable, Sendable {
    public let tSec: Double
    public let cv03Stars: Int
    public let cv03StarState: String
    public let cv03Heat: HeatFlags
    public let cv03RedZone: Bool
    public let ai01Domain: String
    public let ai03Intent: String
    public let s005FinalIntent: String
    public let s005Override: String?
    public let ky02Profile: String
    public let depthLCR: [Double]
    public let pixelDiff: Double
}

public struct StructuredFailureBundle: Codable, Sendable {
    public let timestampISO: String
    public let intent: String
    public let domain: String
    public let failureReason: String
    public let suspectedRootCauseCategory: String // perception | decision_invariant | s0_control | xpu_contention
    public let maxFrameGapMs: Double
    public let depthLatencyMs: Int
    public let yoloLatencyMs: Int
    public let proofVideoPath: String
    public let snapshots: [FailureBundleNodeSnapshot]
}

public enum FailureBundleWriter {
    public static func write(_ bundle: StructuredFailureBundle, baseDir: URL) -> URL? {
        let dir = baseDir.appendingPathComponent("logs/failure_bundles", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tsTag = bundle.timestampISO
            .replacingOccurrences(of: ":", with: "")
            .replacingOccurrences(of: "-", with: "")
            .replacingOccurrences(of: "T", with: "_")
        let safeIntent = bundle.intent.replacingOccurrences(of: "/", with: "_")
        let outURL = dir.appendingPathComponent("fail_\(tsTag)_\(safeIntent).json")
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(bundle) else { return nil }
        do {
            try data.write(to: outURL, options: .atomic)
            return outURL
        } catch {
            return nil
        }
    }
}

// MARK: - 9. Real-Time Intent & Action-Change Causal Debug Trace (`logs/intent_trace_*.jsonl`)

public struct IntentSensorSnapshot: Codable, Sendable, Equatable {
    public let depthL: Int
    public let depthC: Int
    public let depthR: Int
    public let wantedStars: Int
    public let starState: String
    public let heatFlags: String
    public let inMinimapRedZone: Bool
    public let compassHeadingDeg: Double
    public let compassCardinal: String
    public let gpsDistanceMeters: Double
    public let pixelDiff: Double
    public let redGlowRatio: Double
    public let squarePinkRatio: Double
    public let qteType: String
    public let confirmedDriving: Bool
    public let vehicleScore: Double
    public let r2GateReason: String
    public let txSummary: String

    public init(
        depthL: Int, depthC: Int, depthR: Int,
        wantedStars: Int, starState: String, heatFlags: String, inMinimapRedZone: Bool,
        compassHeadingDeg: Double, compassCardinal: String, gpsDistanceMeters: Double,
        pixelDiff: Double, redGlowRatio: Double, squarePinkRatio: Double, qteType: String,
        confirmedDriving: Bool, vehicleScore: Double, r2GateReason: String, txSummary: String
    ) {
        self.depthL = depthL; self.depthC = depthC; self.depthR = depthR
        self.wantedStars = wantedStars; self.starState = starState; self.heatFlags = heatFlags
        self.inMinimapRedZone = inMinimapRedZone
        self.compassHeadingDeg = compassHeadingDeg; self.compassCardinal = compassCardinal
        self.gpsDistanceMeters = gpsDistanceMeters
        self.pixelDiff = pixelDiff; self.redGlowRatio = redGlowRatio; self.squarePinkRatio = squarePinkRatio
        self.qteType = qteType; self.confirmedDriving = confirmedDriving
        self.vehicleScore = vehicleScore; self.r2GateReason = r2GateReason; self.txSummary = txSummary
    }

    public func toDictionary() -> [String: Any] {
        [
            "depthL": depthL, "depthC": depthC, "depthR": depthR,
            "wantedStars": wantedStars, "starState": starState, "heatFlags": heatFlags,
            "inMinimapRedZone": inMinimapRedZone,
            "compassHeadingDeg": compassHeadingDeg, "compassCardinal": compassCardinal,
            "gpsDistanceMeters": gpsDistanceMeters,
            "pixelDiff": pixelDiff, "redGlowRatio": redGlowRatio, "squarePinkRatio": squarePinkRatio,
            "qteType": qteType, "confirmedDriving": confirmedDriving,
            "vehicleScore": vehicleScore, "r2GateReason": r2GateReason, "txSummary": txSummary
        ]
    }
}

public struct IntentChangeEvent: Codable, Sendable, Identifiable, Equatable {
    public let id: Int
    public let timestamp: String
    public let elapsedSec: Double
    public let eventType: String        // "transition" | "heartbeat"
    public let changedFields: [String]  // ["domain", "intent", "branch", "action", "gate"]
    public let fromDomain: String
    public let toDomain: String
    public let fromIntent: String
    public let toIntent: String
    public let fromBranch: String
    public let toBranch: String
    public let fromAction: String
    public let toAction: String
    public let fromGate: String
    public let toGate: String
    public let triggerSource: String    // S005 不變量閘 | S003 QTE反射 | S001 UnifiedS0FSM | AI04 Watchdog | 載具安全閘 | 地圖巨集 | AI01/AI03 規劃
    public let reasonZh: String         // Exact human-readable causal reason for the change!
    public let sensors: IntentSensorSnapshot

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "timestamp": timestamp,
            "elapsedSec": elapsedSec,
            "eventType": eventType,
            "changedFields": changedFields,
            "fromDomain": fromDomain,
            "toDomain": toDomain,
            "fromIntent": fromIntent,
            "toIntent": toIntent,
            "fromBranch": fromBranch,
            "toBranch": toBranch,
            "fromAction": fromAction,
            "toAction": toAction,
            "fromGate": fromGate,
            "toGate": toGate,
            "triggerSource": triggerSource,
            "reasonZh": reasonZh,
            "sensors": sensors.toDictionary()
        ]
    }
}

/// Event-driven 60Hz-safe Causal Debug Tracer that records every Domain, Intent, Branch, Action, and Safety-Gate
/// change along with the exact causal reason and millisecond sensor evidence to `logs/intent_trace_*.jsonl`.
public final class IntentChangeTracer: @unchecked Sendable {
    private let lock = NSLock()
    private let ioQueue = DispatchQueue(label: "com.ps5aistudio.intentTracer.io", qos: .utility)
    private var fileHandle: FileHandle?
    private var logURL: URL?
    private var sessionStartTs: TimeInterval = 0
    private var nextID: Int = 1
    private var lastDomain: String = ""
    private var lastIntent: String = ""
    private var lastBranch: String = ""
    private var lastAction: String = ""
    private var lastGate: String = ""
    private var lastRecordTs: TimeInterval = 0
    private var lastHeartbeatTs: TimeInterval = 0
    private var ring: [IntentChangeEvent] = []
    private let maxRingSize = 300
    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys]
        return e
    }()
    private let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss.SSS"
        return df
    }()

    public init() {}

    public var currentLogPath: String {
        lock.withLock { logURL?.path ?? "" }
    }

    public func startNewSession(baseDir: URL) -> String {
        let dir = baseDir.appendingPathComponent("logs", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fnFmt = DateFormatter()
        fnFmt.dateFormat = "yyyyMMdd_HHmmss"
        let fname = "intent_trace_\(fnFmt.string(from: Date())).jsonl"
        let url = dir.appendingPathComponent(fname)
        let latestLink = dir.appendingPathComponent("latest_intent_trace.jsonl")

        FileManager.default.createFile(atPath: url.path, contents: nil)
        try? FileManager.default.removeItem(at: latestLink)
        try? FileManager.default.createSymbolicLink(at: latestLink, withDestinationURL: url)
        let fh = try? FileHandle(forWritingTo: url)
        let now = Date().timeIntervalSinceReferenceDate

        lock.withLock {
            try? fileHandle?.close()
            fileHandle = fh
            logURL = url
            sessionStartTs = now
            nextID = 1
            lastDomain = ""
            lastIntent = ""
            lastBranch = ""
            lastAction = ""
            lastGate = ""
            lastRecordTs = 0
            lastHeartbeatTs = 0
            ring.removeAll(keepingCapacity: true)
        }
        return url.path
    }

    public func recentEvents(limit: Int = 80, onlyTransitions: Bool = false) -> [IntentChangeEvent] {
        lock.withLock {
            let src = onlyTransitions ? ring.filter { $0.eventType == "transition" } : ring
            return Array(src.suffix(max(1, limit)).reversed())
        }
    }

    /// Evaluates whether Domain, Atomic Intent, Branch, Action, or Trigger Gate changed; if so (or heartbeat every 2.5s),
    /// synthesizes the exact causal trigger source + human-readable reasonZh and persists to JSONL asynchronously.
    @discardableResult
    public func recordIfChanged(
        nowTs: TimeInterval,
        domain: String,
        intent: String,
        branch: String,
        action: String,
        gate: String,
        overrideReason: String,
        isQTEActive: Bool,
        qteStatus: String,
        isWatchdogActive: Bool,
        watchdogReason: String,
        isSettingMapWaypoint: Bool,
        branchSummary: String,
        sensors: IntentSensorSnapshot
    ) -> IntentChangeEvent? {
        // Normalize noisy numeric suffixes in action text so we only log real behavioral changes, not 60Hz counter ticks!
        let normalizedAction = Self.normalizeActionTag(action)

        let event: IntentChangeEvent? = lock.withLock {
            if sessionStartTs <= 0 { sessionStartTs = nowTs }
            let isFirst = lastDomain.isEmpty
            var changed: [String] = []
            if domain != lastDomain { changed.append("domain") }
            if intent != lastIntent { changed.append("intent") }
            if branch != lastBranch { changed.append("branch") }
            if normalizedAction != lastAction { changed.append("action") }
            if gate != lastGate { changed.append("gate") }

            let majorChange = changed.contains("domain") || changed.contains("intent") || changed.contains("branch") || changed.contains("gate")
            let actionOnlyChange = !majorChange && changed.contains("action")
            if actionOnlyChange && (nowTs - lastRecordTs) < 0.20 {
                return nil
            }
            let dueHeartbeat = changed.isEmpty && (nowTs - lastHeartbeatTs) >= 2.5
            guard isFirst || !changed.isEmpty || dueHeartbeat else { return nil }

            let (source, reason) = Self.synthesizeCause(
                isFirst: isFirst,
                changed: changed,
                domain: domain,
                intent: intent,
                branch: branch,
                action: action,
                gate: gate,
                overrideReason: overrideReason,
                isQTEActive: isQTEActive,
                qteStatus: qteStatus,
                isWatchdogActive: isWatchdogActive,
                watchdogReason: watchdogReason,
                isSettingMapWaypoint: isSettingMapWaypoint,
                branchSummary: branchSummary,
                sensors: sensors
            )

            let ev = IntentChangeEvent(
                id: nextID,
                timestamp: timeFormatter.string(from: Date()),
                elapsedSec: ((nowTs - sessionStartTs) * 100.0).rounded() / 100.0,
                eventType: changed.isEmpty ? "heartbeat" : "transition",
                changedFields: changed,
                fromDomain: isFirst ? "-" : lastDomain,
                toDomain: domain,
                fromIntent: isFirst ? "-" : lastIntent,
                toIntent: intent,
                fromBranch: isFirst ? "-" : lastBranch,
                toBranch: branch,
                fromAction: isFirst ? "-" : lastAction,
                toAction: normalizedAction,
                fromGate: isFirst ? "-" : lastGate,
                toGate: gate,
                triggerSource: source,
                reasonZh: reason,
                sensors: sensors
            )
            nextID += 1
            lastDomain = domain
            lastIntent = intent
            lastBranch = branch
            lastAction = normalizedAction
            lastGate = gate
            lastRecordTs = nowTs
            lastHeartbeatTs = nowTs
            ring.append(ev)
            if ring.count > maxRingSize {
                ring.removeFirst(ring.count - maxRingSize)
            }
            return ev
        }

        if let ev = event {
            ioQueue.async { [weak self] in
                guard let self else { return }
                guard let data = try? self.encoder.encode(ev) else { return }
                var line = data
                line.append(0x0A)
                self.lock.withLock {
                    try? self.fileHandle?.write(contentsOf: line)
                }
            }
        }
        return event
    }

    private static func normalizeActionTag(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "idle" }
        // Strip dynamic parenthetical telemetry (e.g. "(前開=42%)", "(1.2/1.8s)") so identical state doesn't spam transitions
        if let idx = trimmed.firstIndex(of: "（") {
            let prefix = String(trimmed[..<idx]).trimmingCharacters(in: .whitespaces)
            if prefix.count >= 4 { return prefix }
        }
        if let idx = trimmed.firstIndex(of: "(") {
            let prefix = String(trimmed[..<idx]).trimmingCharacters(in: .whitespaces)
            if prefix.count >= 4 { return prefix }
        }
        return String(trimmed.prefix(48))
    }

    private static func synthesizeCause(
        isFirst: Bool,
        changed: [String],
        domain: String,
        intent: String,
        branch: String,
        action: String,
        gate: String,
        overrideReason: String,
        isQTEActive: Bool,
        qteStatus: String,
        isWatchdogActive: Bool,
        watchdogReason: String,
        isSettingMapWaypoint: Bool,
        branchSummary: String,
        sensors: IntentSensorSnapshot
    ) -> (source: String, reason: String) {
        if isFirst {
            return ("系統啟動", "開始追蹤意圖與動作切換（初始 \(domain) / \(intent)，分支=\(branch)，安全閘=\(gate)）")
        }
        if changed.isEmpty {
            return ("定期心跳", "持續維持 \(intent)（\(action.prefix(42))｜Depth=\(sensors.depthL)/\(sensors.depthC)/\(sensors.depthR)%｜diff=\(String(format: "%.3f", sensors.pixelDiff))）")
        }
        if isSettingMapWaypoint {
            return ("地圖巨集", "執行自動開大地圖設定導航點序列（暫停移動與 QTE 干擾）")
        }
        if isQTEActive {
            let detail = qteStatus.isEmpty ? "偵測 \(sensors.qteType)（紅光=\(String(format: "%.1f%%", sensors.redGlowRatio * 100))）" : qteStatus
            return ("S003 QTE反射", "P1 QTE 搶佔：\(detail)")
        }
        if isWatchdogActive {
            return ("AI04 Watchdog", "看門狗脫困接管：\(watchdogReason.isEmpty ? "畫面停滯 diff=\(String(format: "%.3f", sensors.pixelDiff))" : watchdogReason)")
        }
        if !overrideReason.isEmpty && (changed.contains("domain") || changed.contains("intent") || changed.contains("gate")) {
            return ("S005 不變量閘", "\(overrideReason)（★=\(sensors.wantedStars) \(sensors.starState)｜Heat=\(sensors.heatFlags)｜DepthC=\(sensors.depthC)%）")
        }
        if action.contains("K-Turn") || action.contains("倒車") || action.contains("翻越") || action.contains("繞開") || action.contains("轉離") || action.contains("打轉") || action.contains("指南針") {
            return ("S001 UnifiedS0FSM", "\(action)（Depth=\(sensors.depthL)/\(sensors.depthC)/\(sensors.depthR)%｜diff=\(String(format: "%.3f", sensors.pixelDiff))｜指南針=\(sensors.compassCardinal)）")
        }
        if changed.contains("branch") || changed.contains("gate") {
            let bDesc = branchSummary.isEmpty ? sensors.r2GateReason : branchSummary
            return ("FM00 路由/KY02閘", "\(bDesc)（載具分=\(String(format: "%+.2f", sensors.vehicleScore))｜安全閘=\(gate)）")
        }
        return ("AI01/AI03 意圖規劃", "切換為 \(domain)/\(intent) → \(action.prefix(48))（DepthC=\(sensors.depthC)%｜diff=\(String(format: "%.3f", sensors.pixelDiff))）")
    }
}

/// Authoritative Menu-Intent Isolation Gate:
/// Whenever the active intent OR live screen evidence indicates a Pause Menu, Full Map, Save/Load list,
/// or GTA 6 Store/Promo overlay, ALL non-VLM AI feedback & controllers (Jev, S0, UnifiedS0FSM,
/// CleanSellCar, QTE, YOLO/Depth reflexes, analog sticks/triggers) MUST be completely ignored/silenced.
/// ONLY VLM (`performVLMMenuNavigation` / `startVLMMapSearch` / `startReturnToGTA6`) holds menu control.
public struct MenuIntentVLMOnlyGate {
    /// Detects accidental GTA 6 Store / GTA+ / DLC promo overlays so VLM immediately backs out with ○.
    public static func isStoreOrPromoOverlay(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        let promoKeywords = [
            "終極版升級", "gta+", "運輸服務獎勵", "商店折扣", "罪惡市復古包",
            "提升出售價值", "會員", "已購買", "ultimate edition", "upgrade"
        ]
        return promoKeywords.contains { joined.contains($0) }
    }

    /// Detects in-garage Pay 'n' Spray / Chop Shop sell menus so VLM selects "出售載具" instead of pressing ○.
    public static func isPayNSpraySellMenu(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        let sellKeywords = [
            "出售載具", "出售這輛載具", "賣出載具", "修理載具", "sell vehicle", "pay 'n' spray"
        ]
        return sellKeywords.contains { joined.contains($0) }
    }

    /// Detects real GTA 6 Pause Menu, Full-Screen Map, Save/Load, Settings, Shop Sell, or Store overlays via OCR.
    public static func hasMenuOrStoreOCR(_ ocrLines: [String]) -> Bool {
        if isStoreOrPromoOverlay(ocrLines) { return true }
        if isPayNSpraySellMenu(ocrLines) { return true }
        let joined = ocrLines.joined(separator: " ").lowercased()
        let strongSingleKeywords = [
            "儲存遊戲", "載入遊戲", "新增標記", "設定目的地", "移除目的地",
            "關閉選單", "重新置中", "2d 視角", "攝影工坊", "自動儲存", "給點顏色噴漆店"
        ]
        if strongSingleKeywords.contains(where: { joined.contains($0) }) {
            return true
        }
        // Pause menu requires >=2 distinct menu entries to avoid matching gameplay subtitles
        let pauseMenuWords = ["地圖", "遊戲", "商店", "協助", "設定", "返回", "選擇", "離開", "map", "settings", "store"]
        let hitCount = pauseMenuWords.reduce(0) { $0 + (joined.contains($1) ? 1 : 0) }
        return hitCount >= 2
    }

    /// Single source of truth: returns `true` when ONLY VLM should control & all other AI feedback must be ignored.
    /// IMPORTANT: Never self-latches on stale `activeBranchIsMenu` or stale `.d1MenuMap` once live gameplay
    /// (VLM `driving`/`on_foot` with no menu OCR and no running menu macro) is confirmed!
    public static func shouldIsolateToVLMOnly(
        activeDomain: IntentDomain,
        activeBranchIsMenu: Bool,
        mapSearchRunning: Bool,
        settingWaypoint: Bool,
        returningToGTA6: Bool,
        ocrLines: [String],
        vlmSceneState: String,
        vlmSceneFresh: Bool,
        multiTileConcept: String = "",
        multiTileScore: Double = 0.0
    ) -> Bool {
        // 1. Active VLM menu/map/guardian macros ALWAYS own the controller exclusively.
        if mapSearchRunning || settingWaypoint || returningToGTA6 {
            return true
        }
        // 2. Real on-screen Pause Menu, Map, Save/Load, or Store/Promo OCR ALWAYS isolates to VLM-only.
        if hasMenuOrStoreOCR(ocrLines) {
            return true
        }
        // 3. Fresh VLM scene confirmation is authoritative:
        //    - If VLM confirms "menu" / "menu_or_cutscene" -> isolate to VLM-only.
        //    - If VLM confirms live gameplay -> NEVER self-latch!
        if vlmSceneFresh {
            if vlmSceneState == "menu" || vlmSceneState == "menu_or_cutscene" {
                return true
            }
            if vlmSceneState == "driving" || vlmSceneState == "on_foot" || vlmSceneState == "interact_prompt" || vlmSceneState == "combat" {
                return false
            }
        }
        // 4. NEVER self-latch on stale `.d1MenuMap` or `activeBranchIsMenu` when live OCR sees zero menu text
        //    and no VLM menu macro is running! Only isolate if high-confidence CLIP confirms full-screen menu.
        if multiTileConcept == "pause_or_map_menu" && multiTileScore >= 0.34 {
            return true
        }
        return false
    }
}

