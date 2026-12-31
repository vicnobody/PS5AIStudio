import Foundation

// MARK: - 1. GTA 6 VLM Menu Text & Store Icon Catalog (`data/gta6_menu_shop_catalog.json`)

public struct MenuTextEntry: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var labelZh: String
    public var labelEn: String
    public var buttonHint: String
    public var descriptionZh: String
    public var screenContext: String // "pause_menu" | "map_top_tab" | "map_bottom_prompt"

    public init(
        id: String,
        labelZh: String,
        labelEn: String = "",
        buttonHint: String = "",
        descriptionZh: String = "",
        screenContext: String = "pause_menu"
    ) {
        self.id = id
        self.labelZh = labelZh
        self.labelEn = labelEn
        self.buttonHint = buttonHint
        self.descriptionZh = descriptionZh
        self.screenContext = screenContext
    }
}

public struct ShopIconCatalogEntry: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var nameZh: String
    public var nameEn: String
    public var categoryIndex: Int
    public var categoryTitleZh: String
    public var itemOrderHint: Int
    public var hasSubmenu: Bool
    public var iconEmoji: String
    public var iconDescriptionZh: String
    public var iconColor: String
    public var iconCropPath: String
    public var aliases: [String]
    public var vlmNotes: String
    public var observedCount: Int
    public var lastSeenISO: String

    public init(
        id: String,
        nameZh: String,
        nameEn: String = "",
        categoryIndex: Int,
        categoryTitleZh: String,
        itemOrderHint: Int = 0,
        hasSubmenu: Bool = true,
        iconEmoji: String = "📍",
        iconDescriptionZh: String = "",
        iconColor: String = "white",
        iconCropPath: String = "",
        aliases: [String] = [],
        vlmNotes: String = "",
        observedCount: Int = 1,
        lastSeenISO: String = ""
    ) {
        self.id = id
        self.nameZh = nameZh
        self.nameEn = nameEn
        self.categoryIndex = categoryIndex
        self.categoryTitleZh = categoryTitleZh
        self.itemOrderHint = itemOrderHint
        self.hasSubmenu = hasSubmenu
        self.iconEmoji = iconEmoji
        self.iconDescriptionZh = iconDescriptionZh
        self.iconColor = iconColor
        self.iconCropPath = iconCropPath
        self.aliases = aliases
        self.vlmNotes = vlmNotes
        self.observedCount = observedCount
        self.lastSeenISO = lastSeenISO
    }
}

public struct MapCategoryCatalogEntry: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "cat_\(index)" }
    public var index: Int
    public var titleZh: String
    public var titleEn: String
    public var railIconEmoji: String
    public var railIconDescriptionZh: String
    public var aliases: [String]
    public var items: [ShopIconCatalogEntry]

    public init(
        index: Int,
        titleZh: String,
        titleEn: String,
        railIconEmoji: String,
        railIconDescriptionZh: String,
        aliases: [String] = [],
        items: [ShopIconCatalogEntry] = []
    ) {
        self.index = index
        self.titleZh = titleZh
        self.titleEn = titleEn
        self.railIconEmoji = railIconEmoji
        self.railIconDescriptionZh = railIconDescriptionZh
        self.aliases = aliases
        self.items = items
    }
}

public struct ResolvedMapTarget: Codable, Sendable, Equatable {
    public let rawQuery: String
    public let categoryIndex: Int?         // 0..8 if known in catalog
    public let categoryTitleZh: String     // e.g. "風格"
    public let itemNameZh: String          // e.g. "美髮和美容"
    public let itemOrderHint: Int?         // Approximate row index inside category
    public let hasSubmenu: Bool            // True if item has ">" branch list
    public let iconEmoji: String
    public let iconDescriptionZh: String
    public let aliases: [String]
    public let matchedCatalogID: String?

    public var displayLabelZh: String {
        if !categoryTitleZh.isEmpty && !itemNameZh.isEmpty {
            return "\(iconEmoji) \(categoryTitleZh) → \(itemNameZh)"
        }
        return "\(iconEmoji) \(rawQuery)"
    }
}

public struct VLMExtractedCatalogItem: Codable, Sendable, Equatable {
    public let name: String
    public let iconDesc: String
    public let hasSubmenu: Bool

    enum CodingKeys: String, CodingKey {
        case name
        case iconDesc = "icon_desc"
        case hasSubmenu = "has_submenu"
    }

    public init(name: String, iconDesc: String = "", hasSubmenu: Bool = false) {
        self.name = name
        self.iconDesc = iconDesc
        self.hasSubmenu = hasSubmenu
    }
}

public struct VLMMenuCatalogExtraction: Codable, Sendable, Equatable {
    public let screenType: String
    public let sidebarExpanded: Bool
    public let categoryTitle: String
    public let highlightedItem: String
    public let highlightedHasSubmenu: Bool
    public let popupTitle: String
    public let popupDistance: String
    public let popupDescription: String
    public let waypointSet: Bool
    public let items: [VLMExtractedCatalogItem]
    public let bottomPrompts: [String]
    public let latencyMs: Double

    enum CodingKeys: String, CodingKey {
        case screenType = "screen_type"
        case sidebarExpanded = "sidebar_expanded"
        case categoryTitle = "category_title"
        case highlightedItem = "highlighted_item"
        case highlightedHasSubmenu = "highlighted_has_submenu"
        case popupTitle = "popup_title"
        case popupDistance = "popup_distance"
        case popupDescription = "popup_description"
        case waypointSet = "waypoint_set"
        case items
        case bottomPrompts = "bottom_prompts"
        case latencyMs = "latency_ms"
    }

    public init(
        screenType: String = "map_menu",
        sidebarExpanded: Bool = false,
        categoryTitle: String = "",
        highlightedItem: String = "",
        highlightedHasSubmenu: Bool = false,
        popupTitle: String = "",
        popupDistance: String = "",
        popupDescription: String = "",
        waypointSet: Bool = false,
        items: [VLMExtractedCatalogItem] = [],
        bottomPrompts: [String] = [],
        latencyMs: Double = 0
    ) {
        self.screenType = screenType
        self.sidebarExpanded = sidebarExpanded
        self.categoryTitle = categoryTitle
        self.highlightedItem = highlightedItem
        self.highlightedHasSubmenu = highlightedHasSubmenu
        self.popupTitle = popupTitle
        self.popupDistance = popupDistance
        self.popupDescription = popupDescription
        self.waypointSet = waypointSet
        self.items = items
        self.bottomPrompts = bottomPrompts
        self.latencyMs = latencyMs
    }
}

public struct GTA6MenuShopCatalog: Codable, Sendable, Equatable {
    public var version: String
    public var updatedAtISO: String
    public var vlmModelUsed: String
    public var pauseMenuItems: [MenuTextEntry]
    public var mapTopTabs: [MenuTextEntry]
    public var mapControlPrompts: [MenuTextEntry]
    public var categories: [MapCategoryCatalogEntry]

    public var totalShopEntries: Int {
        categories.reduce(0) { $0 + $1.items.count }
    }

    public static func isoNow() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        return fmt.string(from: Date())
    }

    /// Default GTA 6 Traditional Chinese Menu Text & Store Icon Catalog directly verified on live PS5 frames.
    public static func defaultSeeded(vlmModel: String = "mlx-community/Qwen2.5-VL-3B-Instruct-6bit") -> GTA6MenuShopCatalog {
        let now = isoNow()
        let pauseItems: [MenuTextEntry] = [
            MenuTextEntry(id: "pause_map", labelZh: "地圖", labelEn: "Map", buttonHint: "cross", descriptionZh: "開啟雷歐奈達大地圖與左側 9 大分類商店清單", screenContext: "pause_menu"),
            MenuTextEntry(id: "pause_game", labelZh: "遊戲", labelEn: "Game", buttonHint: "cross", descriptionZh: "存檔、讀檔、重玩任務與新遊戲", screenContext: "pause_menu"),
            MenuTextEntry(id: "pause_store", labelZh: "商店", labelEn: "Store", buttonHint: "blocked", descriptionZh: "PS Store 實體消費商店（安全閘禁止點擊）", screenContext: "pause_menu"),
            MenuTextEntry(id: "pause_help", labelZh: "協助", labelEn: "Help", buttonHint: "cross", descriptionZh: "操作說明與新手教學", screenContext: "pause_menu"),
            MenuTextEntry(id: "pause_photo", labelZh: "攝影工坊", labelEn: "Photo Mode", buttonHint: "square", descriptionZh: "進入遊戲拍照模式", screenContext: "pause_menu"),
            MenuTextEntry(id: "pause_settings", labelZh: "設定", labelEn: "Settings", buttonHint: "cross", descriptionZh: "控制、鏡頭、顯示與輔助設定", screenContext: "pause_menu")
        ]
        let topTabs: [MenuTextEntry] = [
            MenuTextEntry(id: "tab_chars", labelZh: "傑森與露西亞", labelEn: "Jason & Lucia", buttonHint: "l1", descriptionZh: "雙主角狀態與屬性", screenContext: "map_top_tab"),
            MenuTextEntry(id: "tab_map", labelZh: "地圖", labelEn: "Map", buttonHint: "active", descriptionZh: "互動式大地圖與商店索引", screenContext: "map_top_tab"),
            MenuTextEntry(id: "tab_brief", labelZh: "摘要", labelEn: "Brief", buttonHint: "r1", descriptionZh: "對話與通知歷史摘要", screenContext: "map_top_tab"),
            MenuTextEntry(id: "tab_progress", labelZh: "進度", labelEn: "Progress", buttonHint: "r1", descriptionZh: "任務與收集完成進度", screenContext: "map_top_tab")
        ]
        let bottomPrompts: [MenuTextEntry] = [
            MenuTextEntry(id: "prompt_recenter", labelZh: "重新置中", labelEn: "Recenter", buttonHint: "l3", descriptionZh: "將地圖游標移回主角位置", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_2d", labelZh: "2D 視角", labelEn: "2D View", buttonHint: "r3", descriptionZh: "切換 2D / 3D 地圖視角", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_poi", labelZh: "新增標記", labelEn: "Add Marker", buttonHint: "square", descriptionZh: "在地圖上釘選自訂記號（非開圖例）", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_waypoint", labelZh: "設定目的地", labelEn: "Set Waypoint", buttonHint: "cross", descriptionZh: "設為 GPS 導航路線終點", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_clear_wp", labelZh: "移除目的地", labelEn: "Clear Waypoint", buttonHint: "cross", descriptionZh: "已設定目的地狀態（確認標記成功之指標）", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_close_menu", labelZh: "關閉選單", labelEn: "Close Menu", buttonHint: "circle", descriptionZh: "收起左側分類選單或退出地圖", screenContext: "map_bottom_prompt"),
            MenuTextEntry(id: "prompt_exit", labelZh: "離開", labelEn: "Exit", buttonHint: "circle", descriptionZh: "關閉大地圖返回遊戲畫面", screenContext: "map_bottom_prompt")
        ]

        let cats: [MapCategoryCatalogEntry] = [
            MapCategoryCatalogEntry(
                index: 0, titleZh: "個人", titleEn: "Personal",
                railIconEmoji: "🔺", railIconDescriptionZh: "白色實心向上玩家箭頭圖示",
                aliases: ["個人", "家", "安全屋", "公寓", "倉儲", "我的車", "personal", "safehouse"],
                items: [
                    ShopIconCatalogEntry(id: "personal_jason", nameZh: "傑森", nameEn: "Jason", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 0, hasSubmenu: false, iconEmoji: "🧑", iconDescriptionZh: "主角傑森定位箭頭", iconColor: "white", aliases: ["傑森", "jason"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_lucia", nameZh: "露西亞", nameEn: "Lucia", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 1, hasSubmenu: false, iconEmoji: "👩", iconDescriptionZh: "主角露西亞定位圓點", iconColor: "cyan", aliases: ["露西亞", "lucia"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_jason_car", nameZh: "傑森的載具", nameEn: "Jason's Vehicle", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 2, hasSubmenu: false, iconEmoji: "🚙", iconDescriptionZh: "綠色小汽車圖示", iconColor: "green", aliases: ["傑森的載具", "我的車", "個人載具"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_lucia_car", nameZh: "露西亞的載具", nameEn: "Lucia's Vehicle", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 3, hasSubmenu: false, iconEmoji: "🚗", iconDescriptionZh: "淺綠色小汽車圖示", iconColor: "green", aliases: ["露西亞的載具"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_apt201", nameZh: "海濱公寓 201 號", nameEn: "Oceanfront Apt 201", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 4, hasSubmenu: false, iconEmoji: "🏠", iconDescriptionZh: "綠色房屋安全屋圖示", iconColor: "green", aliases: ["海濱公寓", "公寓", "安全屋", "家", "睡覺", "存檔", "safehouse"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_storage", nameZh: "大屋倉儲", nameEn: "Big House Storage", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 5, hasSubmenu: false, iconEmoji: "🏚️", iconDescriptionZh: "綠色倉庫圖示", iconColor: "green", aliases: ["大屋倉儲", "倉庫", "倉儲"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_impound", nameZh: "被扣押的載具", nameEn: "Impounded Vehicle", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 6, hasSubmenu: true, iconEmoji: "🚨", iconDescriptionZh: "扣押車輛圖示", iconColor: "white", aliases: ["被扣押的載具", "扣車場", "拖吊場"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_garage", nameZh: "車庫", nameEn: "Garage", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 7, hasSubmenu: true, iconEmoji: "🅿️", iconDescriptionZh: "綠色車庫圖示", iconColor: "green", aliases: ["車庫", "個人車庫", "garage"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "personal_deposit", nameZh: "現金存款", nameEn: "Cash Deposit", categoryIndex: 0, categoryTitleZh: "個人", itemOrderHint: 8, hasSubmenu: true, iconEmoji: "💵", iconDescriptionZh: "現金鈔票存款圖示", iconColor: "green", aliases: ["現金存款", "銀行", "存錢", "atm", "提款機"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 1, titleZh: "故事", titleEn: "Story",
                railIconEmoji: "📖", railIconDescriptionZh: "白色展開書本圖示（主線故事任務）",
                aliases: ["故事", "主線", "任務", "story", "mission"],
                items: [
                    ShopIconCatalogEntry(id: "story_main", nameZh: "主線任務", nameEn: "Main Story", categoryIndex: 1, categoryTitleZh: "故事", itemOrderHint: 0, hasSubmenu: false, iconEmoji: "❗", iconDescriptionZh: "粉紅/彩色人物字母圓徽任務點", iconColor: "pink", aliases: ["主線任務", "主線", "任務", "前往古董店", "story"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 2, titleZh: "搶劫", titleEn: "Robberies",
                railIconEmoji: "💰", railIconDescriptionZh: "白色錢袋圖示（搶劫與犯罪差事）",
                aliases: ["搶劫", "搶案", "銀行搶劫", "差事", "robbery", "heist"],
                items: [
                    ShopIconCatalogEntry(id: "rob_illegal", nameZh: "非法行動", nameEn: "Illegal Ops", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 5, hasSubmenu: true, iconEmoji: "🏴", iconDescriptionZh: "綠色非法行動據點圖示", iconColor: "green", aliases: ["非法行動", "幫派據點"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_bank", nameZh: "銀行差事", nameEn: "Bank Job", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 6, hasSubmenu: true, iconEmoji: "🏦", iconDescriptionZh: "綠色錢袋/銀行圖示", iconColor: "green", aliases: ["銀行差事", "搶銀行", "bank"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_bigbank", nameZh: "大銀行差事", nameEn: "Major Bank Heist", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 7, hasSubmenu: true, iconEmoji: "💰", iconDescriptionZh: "綠色大型銀行金庫圖示（$100,000-$150,000）", iconColor: "green", aliases: ["大銀行差事", "大銀行", "全福銀行"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_payday", nameZh: "發薪日借貸", nameEn: "Payday Loan", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 8, hasSubmenu: true, iconEmoji: "💵", iconDescriptionZh: "綠色鈔票借貸所圖示（$5,000-$15,000 現金）", iconColor: "green", aliases: ["發薪日借貸", "發新日借貸", "發薪日", "發新日", "發薪日借貸所", "借貸所", "借貸", "高利貸", "賺錢", "payday"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_smash", nameZh: "砸窗搶劫", nameEn: "Smash & Grab", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 9, hasSubmenu: true, iconEmoji: "💎", iconDescriptionZh: "綠色當舖/珠寶砸窗搶劫圖示（$1,000-$10,000）", iconColor: "green", aliases: ["砸窗搶劫", "搶商店", "速金貸", "珠寶搶劫", "smash"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_atm", nameZh: "可拖走的提款機", nameEn: "Towable ATM", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 10, hasSubmenu: true, iconEmoji: "🏧", iconDescriptionZh: "綠色可拖走提款機圖示", iconColor: "green", aliases: ["可拖走的提款機", "提款機", "atm"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_armed", nameZh: "持械搶劫", nameEn: "Armed Robbery", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 11, hasSubmenu: true, iconEmoji: "🔫", iconDescriptionZh: "綠色面罩持械搶劫圖示（$100-$1,000 低保全）", iconColor: "green", aliases: ["持械搶劫", "搶劫超商", "搶超商", "羅恩小吃停", "robbery"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "rob_drop_vehicle", nameZh: "投放點：載具", nameEn: "Vehicle Drop-off", categoryIndex: 2, categoryTitleZh: "搶劫", itemOrderHint: 12, hasSubmenu: false, iconEmoji: "🚗", iconDescriptionZh: "車輛投放賣車點（偷車掃價後直開交車賺錢，24H 開放）", iconColor: "white", aliases: ["投放點：載具", "投放點:載具", "投放點載具", "載具投放點", "賣車投放點", "賣車", "蘭迪", "摩西", "sell_car", "sell car", "chop shop"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 3, titleZh: "活動", titleEn: "Activities",
                railIconEmoji: "🏋️", railIconDescriptionZh: "白色啞鈴圖示（小遊戲、競速與靶場活動）",
                aliases: ["活動", "競速", "賽車", "靶場", "釣魚", "打獵", "activity", "race"],
                items: [
                    ShopIconCatalogEntry(id: "act_fishing", nameZh: "釣大魚", nameEn: "Fishing", categoryIndex: 3, categoryTitleZh: "活動", itemOrderHint: 0, hasSubmenu: false, iconEmoji: "🎣", iconDescriptionZh: "紫色魚竿圖示", iconColor: "purple", aliases: ["釣大魚", "釣魚", "fishing"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "act_race", nameZh: "競速", nameEn: "Racing", categoryIndex: 3, categoryTitleZh: "活動", itemOrderHint: 2, hasSubmenu: true, iconEmoji: "🏁", iconDescriptionZh: "黑白方格旗競速圖示", iconColor: "white", aliases: ["競速", "賽車", "單車挑戰賽", "賽道", "race"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "act_range", nameZh: "靶場競技", nameEn: "Shooting Range", categoryIndex: 3, categoryTitleZh: "活動", itemOrderHint: 7, hasSubmenu: false, iconEmoji: "🎯", iconDescriptionZh: "靶心射擊場圖示", iconColor: "white", aliases: ["靶場", "靶場競技", "射擊場", "練槍"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 4, titleZh: "探索", titleEn: "Exploration",
                railIconEmoji: "🔍", railIconDescriptionZh: "白色放大鏡圖示（探索、特技點與收藏家）",
                aliases: ["探索", "特技", "收藏家", "跳傘", "潛水", "exploration"],
                items: [
                    ShopIconCatalogEntry(id: "exp_stunt", nameZh: "飛車特技", nameEn: "Stunt Jump", categoryIndex: 4, categoryTitleZh: "探索", itemOrderHint: 5, hasSubmenu: true, iconEmoji: "🏎️", iconDescriptionZh: "飛車跳台圖示", iconColor: "white", aliases: ["飛車特技", "特技跳台"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "exp_pawn", nameZh: "當舖", nameEn: "Pawn Shop", categoryIndex: 4, categoryTitleZh: "探索", itemOrderHint: 8, hasSubmenu: true, iconEmoji: "💍", iconDescriptionZh: "綠色當舖徽章圖示", iconColor: "green", aliases: ["當舖", "銷贓", "賣贓物", "pawn", "fence"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 5, titleZh: "載具", titleEn: "Vehicles",
                railIconEmoji: "🚗", railIconDescriptionZh: "白色汽車正面圖示（改車、噴漆、加油與大眾運輸）",
                aliases: ["載具", "車", "修車", "改車", "噴漆", "加油", "洗車", "vehicle", "car"],
                items: [
                    ShopIconCatalogEntry(id: "veh_mod", nameZh: "改裝商店", nameEn: "Mod Shop", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 0, hasSubmenu: true, iconEmoji: "🔧", iconDescriptionZh: "白色汽車與扳手改裝圖示", iconColor: "white", aliases: ["改裝商店", "改車廠", "改車", "修車", "mod shop", "mechanic"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_spray", nameZh: "給點顏色噴漆店", nameEn: "Pay 'n' Spray", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 1, hasSubmenu: true, iconEmoji: "🎨", iconDescriptionZh: "白色噴漆罐圖示（消星改色修車）", iconColor: "white", aliases: ["給點顏色噴漆店", "噴漆店", "噴漆", "改色", "烤漆", "pay n spray", "respray"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_gas", nameZh: "加油站", nameEn: "Gas Station", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 2, hasSubmenu: true, iconEmoji: "⛽", iconDescriptionZh: "白色加油機圖示", iconColor: "white", aliases: ["加油站", "加油", "gas station"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_wash", nameZh: "洗車中心", nameEn: "Car Wash", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 3, hasSubmenu: true, iconEmoji: "🧼", iconDescriptionZh: "白色洗車泡泡圖示", iconColor: "white", aliases: ["洗車中心", "洗車", "car wash"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_charge", nameZh: "充電站", nameEn: "EV Charger", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 4, hasSubmenu: true, iconEmoji: "🔌", iconDescriptionZh: "白色閃電充電樁圖示", iconColor: "white", aliases: ["充電站", "電動車充電"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_garage", nameZh: "車庫", nameEn: "Vehicle Garage", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 5, hasSubmenu: true, iconEmoji: "🅿️", iconDescriptionZh: "白色車庫圖示", iconColor: "white", aliases: ["載具車庫", "車庫"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_drop_randy", nameZh: "蘭迪", nameEn: "Randy Drop-off", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 6, hasSubmenu: false, iconEmoji: "📦", iconDescriptionZh: "車輛投放賣車點（蘭迪）", iconColor: "white", aliases: ["蘭迪", "賣車投放點"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_drop_moses", nameZh: "摩西", nameEn: "Moses Drop-off", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 7, hasSubmenu: false, iconEmoji: "💵", iconDescriptionZh: "車輛收購與改裝投放點（摩西）", iconColor: "white", aliases: ["摩西", "賣車廠", "賣車", "sell car"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_bus", nameZh: "公車站", nameEn: "Bus Stop", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 8, hasSubmenu: true, iconEmoji: "🚌", iconDescriptionZh: "白色公車圖示", iconColor: "white", aliases: ["公車站", "巴士"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "veh_train", nameZh: "列車站", nameEn: "Train Station", categoryIndex: 5, categoryTitleZh: "載具", itemOrderHint: 9, hasSubmenu: true, iconEmoji: "🚆", iconDescriptionZh: "白色列車地鐵圖示", iconColor: "white", aliases: ["列車站", "地鐵", "火車站"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 6, titleZh: "武裝國度", titleEn: "Ammu-Nation",
                railIconEmoji: "🔫", railIconDescriptionZh: "白色手槍圖示（武器與彈藥商店）",
                aliases: ["武裝國度", "武器店", "槍店", "買槍", "彈藥", "護甲", "gun shop", "ammu-nation", "weapon"],
                items: [
                    ShopIconCatalogEntry(id: "gun_all", nameZh: "全部", nameEn: "All Weapons", categoryIndex: 6, categoryTitleZh: "武裝國度", itemOrderHint: 0, hasSubmenu: true, iconEmoji: "🔫", iconDescriptionZh: "白色盾牌手槍圖示（全部武器店）", iconColor: "white", aliases: ["武器店", "槍店", "武裝國度", "買槍", "買子彈", "gun shop", "weapon"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "gun_daily", nameZh: "日常", nameEn: "Everyday Arms", categoryIndex: 6, categoryTitleZh: "武裝國度", itemOrderHint: 1, hasSubmenu: true, iconEmoji: "🔫", iconDescriptionZh: "一般日常武器店圖示", iconColor: "white", aliases: ["日常武器店"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "gun_high", nameZh: "高級", nameEn: "High-End Arms", categoryIndex: 6, categoryTitleZh: "武裝國度", itemOrderHint: 2, hasSubmenu: true, iconEmoji: "💣", iconDescriptionZh: "高級重武器店圖示", iconColor: "white", aliases: ["高級武器店", "重武器"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "gun_hunt", nameZh: "狩獵", nameEn: "Hunting", categoryIndex: 6, categoryTitleZh: "武裝國度", itemOrderHint: 3, hasSubmenu: true, iconEmoji: "🦌", iconDescriptionZh: "狩獵步槍商店圖示", iconColor: "white", aliases: ["狩獵武器店", "獵槍"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "gun_pawn", nameZh: "當舖", nameEn: "Pawn Weapons", categoryIndex: 6, categoryTitleZh: "武裝國度", itemOrderHint: 4, hasSubmenu: true, iconEmoji: "🏪", iconDescriptionZh: "武器當舖圖示", iconColor: "white", aliases: ["武器當舖", "當舖"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 7, titleZh: "風格", titleEn: "Style",
                railIconEmoji: "👕", railIconDescriptionZh: "白色短袖 T 恤圖示（服飾、理髮、刺青與造型）",
                aliases: ["風格", "服裝店", "服飾店", "衣服", "買衣服", "換裝", "理髮廳", "美髮", "刺青", "style", "clothing", "barber"],
                items: [
                    ShopIconCatalogEntry(id: "style_casual", nameZh: "休閒與街頭", nameEn: "Casual & Streetwear", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 0, hasSubmenu: true, iconEmoji: "👕", iconDescriptionZh: "白色 T 恤圖示（休閒街頭服飾店）", iconColor: "white", aliases: ["休閒與街頭", "服裝店", "服飾店", "衣服店", "換裝", "買衣服", "clothing", "clothes"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_sport", nameZh: "運動服飾", nameEn: "Sportswear", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 1, hasSubmenu: true, iconEmoji: "🏃", iconDescriptionZh: "白色運動背心圖示", iconColor: "white", aliases: ["運動服飾", "運動服"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_formal", nameZh: "正式服飾", nameEn: "Formal Wear", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 2, hasSubmenu: true, iconEmoji: "🤵", iconDescriptionZh: "白色西裝領帶圖示", iconColor: "white", aliases: ["正式服飾", "西裝店", "正裝"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_swim", nameZh: "紀念品與游泳服飾", nameEn: "Souvenirs & Swimwear", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 3, hasSubmenu: true, iconEmoji: "🩳", iconDescriptionZh: "白色海灘紀念品服飾圖示", iconColor: "white", aliases: ["紀念品與游泳服飾", "泳衣", "紀念品"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_thrift", nameZh: "舊物", nameEn: "Thrift Store", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 4, hasSubmenu: true, iconEmoji: "🧥", iconDescriptionZh: "白色二手舊物衣架圖示（便宜換裝消熱度）", iconColor: "white", aliases: ["舊物", "二手衣", "便宜衣服", "thrift"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_shoes", nameZh: "鞋履", nameEn: "Footwear", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 5, hasSubmenu: true, iconEmoji: "👟", iconDescriptionZh: "白色球鞋圖示", iconColor: "white", aliases: ["鞋履", "鞋店", "買鞋", "shoes"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_barber", nameZh: "美髮和美容", nameEn: "Hair & Beauty (Barber)", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 6, hasSubmenu: true, iconEmoji: "💈", iconDescriptionZh: "白色交叉剪刀圖示（理髮廳／美髮美容院）", iconColor: "white", aliases: ["美髮和美容", "理髮廳", "理髮店", "髮廊", "剪頭髮", "剪髮", "美髮", "美容", "換髮型", "barber", "barbershop", "hair", "salon"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_tattoo", nameZh: "刺青", nameEn: "Tattoo Parlor", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 7, hasSubmenu: true, iconEmoji: "🖋️", iconDescriptionZh: "白色刺青機圖示", iconColor: "white", aliases: ["刺青", "紋身", "刺青店", "tattoo"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "style_electronics", nameZh: "電子產品", nameEn: "Electronics", categoryIndex: 7, categoryTitleZh: "風格", itemOrderHint: 8, hasSubmenu: true, iconEmoji: "📱", iconDescriptionZh: "白色手機／電子產品圖示", iconColor: "white", aliases: ["電子產品", "3c", "手機店", "electronics"], lastSeenISO: now)
                ]
            ),
            MapCategoryCatalogEntry(
                index: 8, titleZh: "食物與飲料", titleEn: "Food & Drink",
                railIconEmoji: "🍴", railIconDescriptionZh: "白色刀叉餐具圖示（便利商店、餐廳、咖啡與酒吧）",
                aliases: ["食物與飲料", "食物", "餐廳", "吃飯", "超商", "便利商店", "酒吧", "咖啡", "food", "drink"],
                items: [
                    ShopIconCatalogEntry(id: "food_convenience", nameZh: "便利商店", nameEn: "Convenience Store", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 0, hasSubmenu: true, iconEmoji: "🏪", iconDescriptionZh: "白色購物籃／便利商店圖示（買零食補血）", iconColor: "white", aliases: ["便利商店", "超商", "商店", "零食", "補血", "24/7", "convenience", "store"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "food_fast", nameZh: "速食", nameEn: "Fast Food", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 1, hasSubmenu: true, iconEmoji: "🍔", iconDescriptionZh: "白色漢堡／速食圖示", iconColor: "white", aliases: ["速食", "速食店", "漢堡", "fast food"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "food_cafe", nameZh: "咖啡廳與外帶", nameEn: "Cafe & Takeout", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 2, hasSubmenu: true, iconEmoji: "☕", iconDescriptionZh: "白色咖啡杯圖示", iconColor: "white", aliases: ["咖啡廳與外帶", "咖啡廳", "咖啡店", "外帶", "cafe", "coffee"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "food_liquor", nameZh: "酒行", nameEn: "Liquor Store", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 3, hasSubmenu: true, iconEmoji: "🍾", iconDescriptionZh: "白色酒瓶圖示", iconColor: "white", aliases: ["酒行", "酒類專賣店", "liquor"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "food_bar", nameZh: "酒吧", nameEn: "Bar", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 4, hasSubmenu: true, iconEmoji: "🍸", iconDescriptionZh: "白色調酒杯圖示", iconColor: "white", aliases: ["酒吧", "夜店", "喝酒", "bar", "club"], lastSeenISO: now),
                    ShopIconCatalogEntry(id: "food_street", nameZh: "街頭小吃", nameEn: "Street Food", categoryIndex: 8, categoryTitleZh: "食物與飲料", itemOrderHint: 5, hasSubmenu: true, iconEmoji: "🌮", iconDescriptionZh: "白色餐車／街頭小吃圖示", iconColor: "white", aliases: ["街頭小吃", "小吃", "攤販", "street food"], lastSeenISO: now)
                ]
            )
        ]

        return GTA6MenuShopCatalog(
            version: "2.0-vlm-gta6",
            updatedAtISO: now,
            vlmModelUsed: vlmModel,
            pauseMenuItems: pauseItems,
            mapTopTabs: topTabs,
            mapControlPrompts: bottomPrompts,
            categories: cats
        )
    }

    /// Resolves any user natural-language query (e.g. "理髮廳", "剪頭髮", "改車廠", "便利商店") to the exact GTA 6 category & store item.
    public func resolveQuery(_ rawQuery: String) -> ResolvedMapTarget {
        let cleaned = rawQuery
            .replacingOccurrences(of: "標記", with: "")
            .replacingOccurrences(of: "導航到", with: "")
            .replacingOccurrences(of: "前往", with: "")
            .replacingOccurrences(of: "找", with: "")
            .replacingOccurrences(of: "去", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let q = (cleaned.isEmpty ? rawQuery : cleaned).lowercased()

        // 1. Exact item name or alias match
        var bestItem: ShopIconCatalogEntry?
        var bestScore = 0
        for cat in categories {
            for item in cat.items {
                var score = 0
                let nameLow = item.nameZh.lowercased()
                let enLow = item.nameEn.lowercased()
                if q == nameLow || (!enLow.isEmpty && q == enLow) {
                    score = 100
                } else if item.aliases.contains(where: { $0.lowercased() == q }) {
                    score = 95
                } else if q.contains(nameLow) || nameLow.contains(q) {
                    score = 80
                } else if item.aliases.contains(where: { let a = $0.lowercased(); return a.count >= 2 && (q.contains(a) || a.contains(q)) }) {
                    score = 72
                }
                if score > bestScore {
                    bestScore = score
                    bestItem = item
                }
            }
        }
        if let item = bestItem, bestScore >= 70 {
            var allAliases = Set(item.aliases)
            allAliases.insert(item.nameZh)
            if !item.nameEn.isEmpty { allAliases.insert(item.nameEn) }
            allAliases.insert(cleaned.isEmpty ? rawQuery : cleaned)
            return ResolvedMapTarget(
                rawQuery: rawQuery,
                categoryIndex: item.categoryIndex,
                categoryTitleZh: item.categoryTitleZh,
                itemNameZh: item.nameZh,
                itemOrderHint: item.itemOrderHint,
                hasSubmenu: item.hasSubmenu,
                iconEmoji: item.iconEmoji,
                iconDescriptionZh: item.iconDescriptionZh,
                aliases: Array(allAliases).sorted(),
                matchedCatalogID: item.id
            )
        }

        // 2. Category-level fallback match
        for cat in categories {
            let tLow = cat.titleZh.lowercased()
            if q == tLow || q.contains(tLow) || cat.aliases.contains(where: { q.contains($0.lowercased()) }) {
                let firstItem = cat.items.first
                return ResolvedMapTarget(
                    rawQuery: rawQuery,
                    categoryIndex: cat.index,
                    categoryTitleZh: cat.titleZh,
                    itemNameZh: firstItem?.nameZh ?? cat.titleZh,
                    itemOrderHint: firstItem?.itemOrderHint ?? 0,
                    hasSubmenu: firstItem?.hasSubmenu ?? true,
                    iconEmoji: firstItem?.iconEmoji ?? cat.railIconEmoji,
                    iconDescriptionZh: firstItem?.iconDescriptionZh ?? cat.railIconDescriptionZh,
                    aliases: Array(Set([cleaned, cat.titleZh] + cat.aliases)).sorted(),
                    matchedCatalogID: firstItem?.id
                )
            }
        }

        // 3. Unknown custom query — let VLM scan freely
        return ResolvedMapTarget(
            rawQuery: rawQuery,
            categoryIndex: nil,
            categoryTitleZh: "",
            itemNameZh: cleaned.isEmpty ? rawQuery : cleaned,
            itemOrderHint: nil,
            hasSubmenu: true,
            iconEmoji: "📍",
            iconDescriptionZh: "由 VLM 視覺比對目標項目",
            aliases: [cleaned.isEmpty ? rawQuery : cleaned],
            matchedCatalogID: nil
        )
    }

    /// Identifies category index (0..8) from VLM category title or Vision OCR sidebar lines.
    public func matchCategoryIndex(vlmTitle: String, ocrLines: [String]) -> (index: Int, titleZh: String)? {
        let candidates = [vlmTitle] + ocrLines
        for raw in candidates {
            let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !s.isEmpty else { continue }
            for cat in categories {
                if s == cat.titleZh {
                    return (cat.index, cat.titleZh)
                }
            }
        }
        // Prefix/contains match on shorter header-like strings
        for raw in candidates {
            let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard s.count >= 2 && s.count <= 10 else { continue }
            for cat in categories {
                if s.contains(cat.titleZh) || (cat.titleZh.count >= 2 && cat.titleZh.contains(s)) {
                    return (cat.index, cat.titleZh)
                }
            }
        }
        return nil
    }

    /// Shortest cyclic step direction on the 9-category left icon rail.
    public static func shortestRailMove(from currentIdx: Int, to targetIdx: Int, total: Int = 9) -> (key: String, steps: Int) {
        guard total > 0 else { return ("wait", 0) }
        let cur = ((currentIdx % total) + total) % total
        let dst = ((targetIdx % total) + total) % total
        if cur == dst { return ("none", 0) }
        let downSteps = (dst - cur + total) % total
        let upSteps = (cur - dst + total) % total
        if downSteps <= upSteps {
            return ("dpad_down", downSteps)
        } else {
            return ("dpad_up", upSteps)
        }
    }

    /// Merges live VLM-extracted menu text & store icon descriptions back into the persistent catalog.
    @discardableResult
    public mutating func mergeVLMExtraction(
        _ ext: VLMMenuCatalogExtraction,
        ocrLines: [String] = [],
        iconCropPath: String = "",
        vlmModel: String = ""
    ) -> Int {
        var addedOrUpdated = 0
        let now = Self.isoNow()
        if !vlmModel.isEmpty { vlmModelUsed = vlmModel }

        // Hard anti-hallucination gate: require map_menu screen AND real Vision OCR menu grounding!
        let ocrJoined = ocrLines.joined(separator: " ")
        let ocrGroundedMap = ocrJoined.contains("關閉選單") || ocrJoined.contains("設定目的地")
            || ocrJoined.contains("移除目的地") || ocrJoined.contains("重新置中")
            || ocrLines.count >= 4
        guard ext.screenType == "map_menu", ocrGroundedMap else {
            return 0
        }

        guard let catMatch = matchCategoryIndex(vlmTitle: ext.categoryTitle, ocrLines: ocrLines),
              let catPos = categories.firstIndex(where: { $0.index == catMatch.index }) else {
            return 0
        }

        for (idx, it) in ext.items.enumerated() {
            let cleanName = it.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard cleanName.count >= 2 else { continue }
            if let existingIdx = categories[catPos].items.firstIndex(where: {
                $0.nameZh == cleanName || $0.aliases.contains(cleanName) || cleanName.contains($0.nameZh)
            }) {
                categories[catPos].items[existingIdx].observedCount += 1
                categories[catPos].items[existingIdx].lastSeenISO = now
                if !it.iconDesc.isEmpty {
                    categories[catPos].items[existingIdx].iconDescriptionZh = it.iconDesc
                }
                if !iconCropPath.isEmpty && categories[catPos].items[existingIdx].iconCropPath.isEmpty {
                    categories[catPos].items[existingIdx].iconCropPath = iconCropPath
                }
                if !ext.popupDescription.isEmpty && ext.highlightedItem.contains(categories[catPos].items[existingIdx].nameZh) {
                    categories[catPos].items[existingIdx].vlmNotes = ext.popupDescription
                }
                addedOrUpdated += 1
            } else {
                let slug = "vlm_c\(catMatch.index)_\(categories[catPos].items.count + 1)"
                let entry = ShopIconCatalogEntry(
                    id: slug,
                    nameZh: cleanName,
                    nameEn: "",
                    categoryIndex: catMatch.index,
                    categoryTitleZh: catMatch.titleZh,
                    itemOrderHint: idx,
                    hasSubmenu: it.hasSubmenu,
                    iconEmoji: categories[catPos].railIconEmoji,
                    iconDescriptionZh: it.iconDesc.isEmpty ? "VLM 自動擷取選單圖示" : it.iconDesc,
                    iconColor: "white",
                    iconCropPath: iconCropPath,
                    aliases: [cleanName],
                    vlmNotes: ext.popupDescription,
                    observedCount: 1,
                    lastSeenISO: now
                )
                categories[catPos].items.append(entry)
                addedOrUpdated += 1
            }
        }
        if addedOrUpdated > 0 { updatedAtISO = now }
        return addedOrUpdated
    }

    public func save(to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(self)
        try data.write(to: url, options: .atomic)
    }

    public static func loadOrCreateDefault(at url: URL) -> GTA6MenuShopCatalog {
        if let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(GTA6MenuShopCatalog.self, from: data),
           !decoded.categories.isEmpty {
            return decoded
        }
        let seeded = defaultSeeded()
        try? seeded.save(to: url)
        return seeded
    }
}

// MARK: - 2. Slow VLM Map Menu Search Decision Engine (100% Unit-Testable)

public enum VLMMapSearchPhase: String, Codable, Sendable, Equatable {
    case idle                = "idle"
    case openingPauseMenu    = "opening_pause_menu"
    case enteringMap         = "entering_map"
    case expandingSidebar    = "expanding_sidebar"
    case navigatingCategory  = "navigating_category"
    case selectingItem       = "selecting_item"
    case enteringBranchList  = "entering_branch_list"
    case settingWaypoint     = "setting_waypoint"
    case verifyingWaypoint   = "verifying_waypoint"
    case closingMap          = "closing_map"
    case succeeded           = "succeeded"
    case failed              = "failed"

    public var labelZh: String {
        switch self {
        case .idle: return "待命"
        case .openingPauseMenu: return "開啟暫停選單"
        case .enteringMap: return "進入大地圖"
        case .expandingSidebar: return "展開左側分類選單"
        case .navigatingCategory: return "慢速搜尋大分類"
        case .selectingItem: return "慢速搜尋目標商店"
        case .enteringBranchList: return "展開商店分店清單"
        case .settingWaypoint: return "按 × 標記目的地"
        case .verifyingWaypoint: return "VLM 驗證標記結果"
        case .closingMap: return "關閉地圖返回遊戲"
        case .succeeded: return "✅ 已成功標記"
        case .failed: return "❌ 搜尋失敗"
        }
    }
}

public struct VLMMapSearchStepResult: Codable, Sendable, Equatable {
    public let screenType: String
    public let sidebarExpanded: Bool
    public let categoryTitle: String
    public let highlightedItem: String
    public let highlightedHasSubmenu: Bool
    public let targetVisibleInList: Bool
    public let targetIsHighlighted: Bool
    public let inBranchList: Bool
    public let waypointConfirmed: Bool
    public let popupTitle: String
    public let popupDistance: String
    public let nextAction: String
    public let reasonZh: String
    public let latencyMs: Double

    enum CodingKeys: String, CodingKey {
        case screenType = "screen_type"
        case sidebarExpanded = "sidebar_expanded"
        case categoryTitle = "category_title"
        case highlightedItem = "highlighted_item"
        case highlightedHasSubmenu = "highlighted_has_submenu"
        case targetVisibleInList = "target_visible_in_list"
        case targetIsHighlighted = "target_is_highlighted"
        case inBranchList = "in_branch_list"
        case waypointConfirmed = "waypoint_confirmed"
        case popupTitle = "popup_title"
        case popupDistance = "popup_distance"
        case nextAction = "next_action"
        case reasonZh = "reason_zh"
        case latencyMs = "latency_ms"
    }

    public init(
        screenType: String = "map_menu",
        sidebarExpanded: Bool = false,
        categoryTitle: String = "",
        highlightedItem: String = "",
        highlightedHasSubmenu: Bool = false,
        targetVisibleInList: Bool = false,
        targetIsHighlighted: Bool = false,
        inBranchList: Bool = false,
        waypointConfirmed: Bool = false,
        popupTitle: String = "",
        popupDistance: String = "",
        nextAction: String = "wait",
        reasonZh: String = "",
        latencyMs: Double = 0
    ) {
        self.screenType = screenType
        self.sidebarExpanded = sidebarExpanded
        self.categoryTitle = categoryTitle
        self.highlightedItem = highlightedItem
        self.highlightedHasSubmenu = highlightedHasSubmenu
        self.targetVisibleInList = targetVisibleInList
        self.targetIsHighlighted = targetIsHighlighted
        self.inBranchList = inBranchList
        self.waypointConfirmed = waypointConfirmed
        self.popupTitle = popupTitle
        self.popupDistance = popupDistance
        self.nextAction = nextAction
        self.reasonZh = reasonZh
        self.latencyMs = latencyMs
    }
}

public struct VLMMapSearchDecision: Equatable, Sendable {
    public let action: String        // "options"|"cross"|"circle"|"dpad_up"|"dpad_down"|"dpad_left"|"dpad_right"|"wait"|"done"
    public let nextPhase: VLMMapSearchPhase
    public let reasonZh: String
    public let done: Bool
    public let succeeded: Bool
    public let inRailMode: Bool
    public let enteredBranchList: Bool
    /// Tracked 0-based index on the 9-category left icon rail across collapsed-sidebar moves (eliminates dpad_left <-> dpad_right loops!).
    public let updatedRailIndex: Int?

    public init(
        action: String,
        nextPhase: VLMMapSearchPhase,
        reasonZh: String,
        done: Bool,
        succeeded: Bool,
        inRailMode: Bool,
        enteredBranchList: Bool,
        updatedRailIndex: Int? = nil
    ) {
        self.action = action
        self.nextPhase = nextPhase
        self.reasonZh = reasonZh
        self.done = done
        self.succeeded = succeeded
        self.inRailMode = inRailMode
        self.enteredBranchList = enteredBranchList
        self.updatedRailIndex = updatedRailIndex
    }
}

public struct VLMMapSearchStepRecord: Codable, Sendable, Equatable, Identifiable {
    public let id: Int
    public let elapsedSec: Double
    public let phase: String
    public let screenType: String
    public let categoryTitle: String
    public let highlightedItem: String
    public let action: String
    public let reasonZh: String
    public let latencyMs: Double
}

public struct VLMMapSearchProgress: Codable, Sendable, Equatable {
    public var isRunning: Bool = false
    public var mode: String = "idle"          // "idle" | "search" | "catalog_scan"
    public var targetQuery: String = ""
    public var resolvedLabel: String = ""
    public var phase: String = VLMMapSearchPhase.idle.rawValue
    public var phaseZh: String = VLMMapSearchPhase.idle.labelZh
    public var stepCount: Int = 0
    public var maxSteps: Int = 28
    public var lastVLMObservation: String = ""
    public var lastAction: String = ""
    public var resultSummary: String = ""
    public var waypointConfirmed: Bool = false
    public var steps: [VLMMapSearchStepRecord] = []

    public init() {}
}

public enum VLMMapSearchDecisionEngine {
    /// Safety block list: never allow confirming PlayStation Store / real-money purchase / game deletion.
    private static let blockedKeywords = [
        "playstation store", "ps store", "checkout", "結帳", "購買點數", "delete game", "刪除遊戲", "uninstall"
    ]

    /// Checks whether a highlighted string matches the target store or any of its catalog aliases.
    public static func matchesTarget(_ text: String, target: ResolvedMapTarget) -> Bool {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard t.count >= 2 else { return false }
        if !target.itemNameZh.isEmpty {
            let want = target.itemNameZh.lowercased()
            if t == want || t.contains(want) || want.contains(t) { return true }
        }
        for a in target.aliases {
            let al = a.lowercased()
            if al.count >= 2 && (t == al || t.contains(al) || al.contains(t)) {
                return true
            }
        }
        return false
    }

    /// Decides ONE deliberate, VLM+OCR-verified controller step toward marking `target` on the GTA 6 map.
    public static func decideNextStep(
        catalog: GTA6MenuShopCatalog,
        target: ResolvedMapTarget,
        vlm: VLMMapSearchStepResult,
        ocrLines: [String],
        currentPhase: VLMMapSearchPhase,
        inRailMode: Bool,
        enteredBranchList: Bool,
        waypointPressedCount: Int,
        autoCloseMap: Bool,
        highlightedOCR: String = "",
        detectedFocusOnRail: Bool? = nil,
        lastKnownRailIndex: Int? = nil
    ) -> VLMMapSearchDecision {
        let ocrJoined = ocrLines.joined(separator: " ")
        let ocrLower = ocrJoined.lowercased()

        // Effective highlighted text: prefer spatially-verified white-bar OCR if present, else VLM reading
        let effHighlighted = !highlightedOCR.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? highlightedOCR.trimmingCharacters(in: .whitespacesAndNewlines)
            : vlm.highlightedItem.trimmingCharacters(in: .whitespacesAndNewlines)

        // 0. Hard Safety Guard: never touch PS Store / Checkout / Delete
        let safetyHay = "\(vlm.screenType) \(effHighlighted) \(vlm.popupTitle)".lowercased()
        if blockedKeywords.contains(where: { safetyHay.contains($0) }) {
            return VLMMapSearchDecision(
                action: "circle", nextPhase: currentPhase,
                reasonZh: "🛡️ 安全攔截：偵測受保護系統商店/刪除畫面，按 ○ 返回",
                done: false, succeeded: false, inRailMode: inRailMode, enteredBranchList: enteredBranchList
            )
        }

        // Deterministic OCR-Grounded Screen Classification (eliminates 3B VLM menu hallucinations on gameplay!)
        let ocrHasCategoryWithItems = ocrLines.count >= 2 && catalog.matchCategoryIndex(vlmTitle: "", ocrLines: ocrLines) != nil
        let ocrLooksMap = ocrJoined.contains("設定目的地") || ocrJoined.contains("移除目的地")
            || ocrJoined.contains("重新置中") || ocrJoined.contains("關閉選單")
            || ocrJoined.contains("2D 視角") || ocrJoined.contains("新增標記")
            || ocrJoined.contains("傑森與露西亞")
            || ocrHasCategoryWithItems
        let pauseTokenHits = ["地圖", "遊戲", "商店", "協助", "攝影工坊", "設定"].filter { ocrJoined.contains($0) }.count
        let hasPauseFooter = ocrJoined.contains("選擇") && ocrJoined.contains("返回")
        let vlmHighlightedPauseItem = ["地圖", "遊戲", "商店", "協助", "攝影工坊", "設定"].contains(where: { effHighlighted.contains($0) })
        let ocrLooksPause = (pauseTokenHits >= 2
            || (pauseTokenHits >= 1 && (hasPauseFooter || vlm.screenType == "pause_menu"))
            || (vlm.screenType == "pause_menu" && (hasPauseFooter || vlmHighlightedPauseItem))) && !ocrLooksMap
        let ocrLooksPhone = (ocrJoined.contains("小提醒") || ocrJoined.contains("則通知") || ocrLower.contains("rydeme") || ocrJoined.contains("新目的地"))
            && !ocrLooksMap && !ocrLooksPause
        let ocrWaypointSet = ocrJoined.contains("移除目的地") || ocrLower.contains("remove waypoint") || ocrLower.contains("clear waypoint")
        let ocrSidebarExpanded = ocrJoined.contains("關閉選單") || catalog.matchCategoryIndex(vlmTitle: "", ocrLines: ocrLines) != nil

        let effScreen: String
        if vlm.screenType == "ps5_overlay" { effScreen = "ps5_overlay" }
        else if ocrLooksMap { effScreen = "map_menu" }
        else if ocrLooksPause { effScreen = "pause_menu" }
        else if ocrLooksPhone { effScreen = "phone_menu" }
        else { effScreen = "gameplay" }

        let hasGroundedCategory = !vlm.categoryTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && catalog.matchCategoryIndex(vlmTitle: vlm.categoryTitle, ocrLines: ocrLines) != nil
        let effSidebarExpanded = (effScreen == "map_menu") && (ocrSidebarExpanded || (vlm.sidebarExpanded && hasGroundedCategory))
        let effWaypointConfirmed = (effScreen == "map_menu") && (vlm.waypointConfirmed || ocrWaypointSet)
        let effInRailMode = detectedFocusOnRail ?? inRailMode

        // 1. If we are in verifying/closing phase after setting waypoint
        if currentPhase == .verifyingWaypoint || currentPhase == .closingMap {
            if effScreen == "gameplay" {
                return VLMMapSearchDecision(
                    action: "done", nextPhase: .succeeded,
                    reasonZh: "✅ 已標記「\(target.displayLabelZh)」並順利退出地圖返回遊戲！",
                    done: true, succeeded: true, inRailMode: false, enteredBranchList: false
                )
            }
            if currentPhase == .verifyingWaypoint && (effWaypointConfirmed || waypointPressedCount >= 1) {
                if !autoCloseMap {
                    return VLMMapSearchDecision(
                        action: "done", nextPhase: .succeeded,
                        reasonZh: "✅ VLM 確認已於地圖標記「\(target.displayLabelZh)」（\(vlm.popupTitle) \(vlm.popupDistance)）！",
                        done: true, succeeded: true, inRailMode: false, enteredBranchList: enteredBranchList
                    )
                }
                return VLMMapSearchDecision(
                    action: "circle", nextPhase: .closingMap,
                    reasonZh: "✅ 已確認標記「\(vlm.popupTitle.isEmpty ? target.itemNameZh : vlm.popupTitle)」（\(vlm.popupDistance.isEmpty ? "已設目的地" : vlm.popupDistance)）→ 按 ○ 關閉選單返回遊戲",
                    done: false, succeeded: false, inRailMode: false, enteredBranchList: false
                )
            }
            return VLMMapSearchDecision(
                action: "circle", nextPhase: .closingMap,
                reasonZh: "🔙 仍在選單畫面（\(effScreen)），按 ○ 退出返回遊戲",
                done: false, succeeded: false, inRailMode: false, enteredBranchList: false
            )
        }

        // 2. Gameplay -> open Pause Menu with OPTIONS
        if effScreen == "gameplay" {
            return VLMMapSearchDecision(
                action: "options", nextPhase: .openingPauseMenu,
                reasonZh: "🗺️ 目前在遊戲畫面 → 按 OPTIONS 開啟 GTA 6 暫停選單",
                done: false, succeeded: false, inRailMode: true, enteredBranchList: false
            )
        }

        // 3. PS5 system overlay or in-game smartphone -> dismiss with Circle
        if effScreen == "ps5_overlay" || effScreen == "phone_menu" {
            return VLMMapSearchDecision(
                action: "circle", nextPhase: .openingPauseMenu,
                reasonZh: "📱 偵測到手機／疊層（\(effScreen)）→ 按 ○ 收起回到遊戲後再開地圖",
                done: false, succeeded: false, inRailMode: true, enteredBranchList: false
            )
        }

        // 4. Pause Menu -> ensure 「地圖」 is selected and press Cross
        if effScreen == "pause_menu" {
            let hl = effHighlighted
            let freshPauseDefaultMap = (currentPhase == .openingPauseMenu && highlightedOCR.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if freshPauseDefaultMap || hl.isEmpty || hl.contains("地圖") || hl.lowercased().contains("map") {
                return VLMMapSearchDecision(
                    action: "cross", nextPhase: .enteringMap,
                    reasonZh: "🗺️ 暫停選單已對準「地圖」→ 按 × 進入大地圖",
                    done: false, succeeded: false, inRailMode: true, enteredBranchList: false
                )
            }
            return VLMMapSearchDecision(
                action: "dpad_up", nextPhase: .enteringMap,
                reasonZh: "⬆️ 暫停選單目前反白「\(hl)」→ 按上移回頂部「地圖」",
                done: false, succeeded: false, inRailMode: true, enteredBranchList: false
            )
        }

        // 5. Map Menu — Sidebar NOT expanded!
        // CRITICAL RULE FIX (Run 1 #196): After pressing `dpad_left` from a wrong category (e.g. 搶劫[2]),
        // GTA 6 collapses the right sidebar back to the 9-icon rail (`!effSidebarExpanded`).
        // If we ALREADY know `lastKnownRailIndex != wantCatIdx`, NEVER press `dpad_right` (which reopens the wrong category
        // in an infinite dpad_left <-> dpad_right loop!) — instead step along the collapsed rail until `knownIdx == wantCatIdx`!
        if effScreen == "map_menu" && !effSidebarExpanded {
            let totalCats = max(1, catalog.categories.count)
            if effInRailMode,
               let knownIdx = lastKnownRailIndex,
               let wantCatIdx = target.categoryIndex,
               knownIdx != wantCatIdx {
                let move = GTA6MenuShopCatalog.shortestRailMove(from: knownIdx, to: wantCatIdx, total: totalCats)
                let delta = (move.key == "dpad_up") ? -1 : 1
                let nextIdx = (knownIdx + delta + totalCats) % totalCats
                let curLabel = catalog.categories.first(where: { $0.index == knownIdx })?.titleZh ?? "#\(knownIdx)"
                let nextLabel = catalog.categories.first(where: { $0.index == nextIdx })?.titleZh ?? "#\(nextIdx)"
                return VLMMapSearchDecision(
                    action: move.key, nextPhase: .navigatingCategory,
                    reasonZh: "🧭 收合圖示列移動：\(curLabel)[\(knownIdx)] → \(nextLabel)[\(nextIdx)]，目標「\(target.categoryTitleZh)[\(wantCatIdx)]」（剩 \(move.steps) 格，禁按右防迴圈）",
                    done: false, succeeded: false, inRailMode: true, enteredBranchList: false,
                    updatedRailIndex: nextIdx
                )
            }
            return VLMMapSearchDecision(
                action: "dpad_right", nextPhase: .expandingSidebar,
                reasonZh: lastKnownRailIndex != nil
                    ? "📂 圖示列已對準目標「\(target.categoryTitleZh)[\(lastKnownRailIndex!)]」→ 按十字鍵右 (→) 展開清單"
                    : "📂 已進入大地圖，左側清單尚未展開 → 按十字鍵右 (→) 展開 9 大分類選單",
                done: false, succeeded: false, inRailMode: false, enteredBranchList: false,
                updatedRailIndex: lastKnownRailIndex
            )
        }

        // 6. Map Menu — Sidebar IS expanded!
        if effScreen == "map_menu" {
            // 6a. If we ALREADY entered the store's branch sub-list (GTA 6 auto-sorts 1/N closest first!):
            //     Immediately mark branch #1 as soon as we're inside the branch list!
            let ocrHasDistance = ocrJoined.contains("英里") || ocrJoined.contains("英尺") || ocrJoined.contains("公尺") || ocrJoined.contains("公里")
            let ocrHasBranchCard = ocrJoined.contains("保全強度") || ocrJoined.contains("收入價值") || ocrJoined.contains("1 /") || ocrJoined.contains("1/")
            let highlightedIsDifferentFromParent = !effHighlighted.isEmpty && !matchesTarget(effHighlighted, target: target)
            let isNonStoreStoryItem = effHighlighted.contains("與亞斯馬尼") || effHighlighted.contains("前往古董店") || effHighlighted.contains("清理貓砂") || effHighlighted.contains("摘要")
            let targetIsSprayShop = target.itemNameZh.contains("噴漆") || target.itemNameZh.contains("給點顏色")
            let clearlyInsideBranchList = enteredBranchList || ocrHasDistance || ocrJoined.contains("1 /") || ocrJoined.contains("1/")
            let inWrongVehicleSubmenu: Bool = targetIsSprayShop
                && clearlyInsideBranchList
                && !ocrJoined.contains("給點顏色")
                && (ocrJoined.contains("羅恩加油") || ocrJoined.contains("希羅加油") || ocrJoined.contains("瓦果加油")
                    || ocrJoined.contains("罪惡汽車改裝") || ocrJoined.contains("高速改裝") || ocrJoined.contains("雙輪之怒")
                    || ocrJoined.contains("罪惡膜鬼"))
            if inWrongVehicleSubmenu {
                return VLMMapSearchDecision(
                    action: "dpad_left", nextPhase: .selectingItem,
                    reasonZh: "⬅️ 誤入非噴漆店分店清單（加油站/改裝商店）→ 按左退回「載具」主清單重新鎖定「給點顏色噴漆店」",
                    done: false, succeeded: false, inRailMode: false, enteredBranchList: false
                )
            }
            if enteredBranchList && !isNonStoreStoryItem {
                if !vlm.highlightedHasSubmenu || !vlm.popupTitle.isEmpty || !vlm.popupDistance.isEmpty || ocrHasDistance || ocrHasBranchCard || highlightedIsDifferentFromParent {
                    let branchName = !vlm.popupTitle.isEmpty ? vlm.popupTitle : (!effHighlighted.isEmpty ? effHighlighted : target.itemNameZh)
                    if ocrJoined.contains("移除目的地") {
                        return VLMMapSearchDecision(
                            action: "circle", nextPhase: .closingMap,
                            reasonZh: "✅ 目標分店「\(branchName)」已設定為目的地（移除目的地）→ 絕不重按 × 取消，直接按 ○ 退出返回駕駛！",
                            done: false, succeeded: false, inRailMode: false, enteredBranchList: true
                        )
                    }
                    return VLMMapSearchDecision(
                        action: "cross", nextPhase: .verifyingWaypoint,
                        reasonZh: "📍 已進入「\(target.itemNameZh)」分店清單並選中最近分店「\(branchName)」\(vlm.popupDistance.isEmpty ? "" : "（\(vlm.popupDistance)）") → 按 × 設定目的地！",
                        done: false, succeeded: false, inRailMode: false, enteredBranchList: true
                    )
                }
            }

            // 6b. Check current Category header via OCR + VLM
            let curCat = catalog.matchCategoryIndex(vlmTitle: vlm.categoryTitle, ocrLines: ocrLines)
            let totalCats = max(1, catalog.categories.count)
            if let wantCatIdx = target.categoryIndex, let cur = curCat, cur.index != wantCatIdx {
                // Wrong category! Make sure focus is on the left 9-icon rail first and REMEMBER `cur.index`!
                if !effInRailMode {
                    return VLMMapSearchDecision(
                        action: "dpad_left", nextPhase: .navigatingCategory,
                        reasonZh: "⬅️ 目前在「\(cur.titleZh)[\(cur.index)]」清單內，目標在「\(target.categoryTitleZh)[\(wantCatIdx)]」→ 按左退回圖示列並鎖定游標[\(cur.index)]",
                        done: false, succeeded: false, inRailMode: true, enteredBranchList: false,
                        updatedRailIndex: cur.index
                    )
                }
                let move = GTA6MenuShopCatalog.shortestRailMove(from: cur.index, to: wantCatIdx, total: totalCats)
                let delta = (move.key == "dpad_up") ? -1 : 1
                let nextIdx = (cur.index + delta + totalCats) % totalCats
                return VLMMapSearchDecision(
                    action: move.key, nextPhase: .navigatingCategory,
                    reasonZh: "🧭 分類列目前「\(cur.titleZh)[\(cur.index)]」→ 目標「\(target.categoryTitleZh)[\(wantCatIdx)]」（最短路徑 \(move.key == "dpad_up" ? "上" : "下") 移 \(move.steps) 格）",
                    done: false, succeeded: false, inRailMode: true, enteredBranchList: false,
                    updatedRailIndex: nextIdx
                )
            }

            // 6c. We ARE in the target category (e.g. 「載具」)!
            // If cursor is still on the left 9-icon rail (not inside the item list yet), press dpad_right to focus the item list!
            if effInRailMode {
                return VLMMapSearchDecision(
                    action: "dpad_right", nextPhase: .selectingItem,
                    reasonZh: "➡️ 已定位目標分類「\(curCat?.titleZh ?? target.categoryTitleZh)」→ 按右進入項目清單慢速尋找「\(target.itemNameZh)」",
                    done: false, succeeded: false, inRailMode: false, enteredBranchList: false,
                    updatedRailIndex: curCat?.index ?? lastKnownRailIndex
                )
            }

            // 6d. Inside target category item list! Check if target item is highlighted right now!
            // Require target category match (or grounded OCR highlight) so we never press right on the 摘要/summary screen!
            let inRightCat = (target.categoryIndex == nil) || (curCat?.index == target.categoryIndex)
            let isHighlightedTarget = inRightCat && (
                matchesTarget(effHighlighted, target: target)
                || (effHighlighted.isEmpty && vlm.targetIsHighlighted)
            )
            if isHighlightedTarget {
                let needsBranchExpand = (vlm.highlightedHasSubmenu || target.hasSubmenu) && !enteredBranchList && vlm.popupDistance.isEmpty && !ocrHasDistance
                if needsBranchExpand {
                    return VLMMapSearchDecision(
                        action: "dpad_right", nextPhase: .enteringBranchList,
                        reasonZh: "💈 VLM+OCR 確認已反白「\(effHighlighted.isEmpty ? target.itemNameZh : effHighlighted) >」→ 按右展開各分店清單",
                        done: false, succeeded: false, inRailMode: false, enteredBranchList: true
                    )
                }
                return VLMMapSearchDecision(
                    action: "cross", nextPhase: .verifyingWaypoint,
                    reasonZh: "📍 VLM+OCR 確認已選中目標「\(effHighlighted.isEmpty ? target.itemNameZh : effHighlighted)」→ 按 × 設定目的地！",
                    done: false, succeeded: false, inRailMode: false, enteredBranchList: enteredBranchList
                )
            }

            // 6e. Not highlighted yet — step slowly down through the category list!
            if vlm.nextAction == "dpad_up" && effHighlighted.isEmpty {
                return VLMMapSearchDecision(
                    action: "dpad_up", nextPhase: .selectingItem,
                    reasonZh: "⬆️ VLM 判斷目標「\(target.itemNameZh)」在上方 → 慢速上移",
                    done: false, succeeded: false, inRailMode: false, enteredBranchList: false
                )
            }
            return VLMMapSearchDecision(
                action: "dpad_down", nextPhase: .selectingItem,
                reasonZh: "⬇️ 目前反白「\(effHighlighted.isEmpty ? "讀取中" : effHighlighted)」，持續慢速下移尋找「\(target.itemNameZh)」",
                done: false, succeeded: false, inRailMode: false, enteredBranchList: false
            )
        }

        // Fallback: trust VLM's suggested safe action
        return VLMMapSearchDecision(
            action: vlm.nextAction, nextPhase: currentPhase,
            reasonZh: "👁️ VLM 引導：\(vlm.reasonZh)",
            done: vlm.nextAction == "done", succeeded: vlm.waypointConfirmed,
            inRailMode: inRailMode, enteredBranchList: enteredBranchList
        )
    }
}

// MARK: - Lightweight OCR Prompt Classifiers (Migrated from Legacy CleanSellCar / Guardian)

public enum V3OCRPromptClassifier {
    public static func hasLockedDoorPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        return joined.contains("複製鑰匙") || joined.contains("鑰匙複製")
            || joined.contains("勾門鎖") || joined.contains("撬鎖")
            || joined.contains("門鎖") || joined.contains("解鎖車門")
            || joined.contains("破窗")
            || lower.contains("lockpick") || lower.contains("break window")
    }

    public static func isHoodOrTrunkPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        guard !hasLockedDoorPrompt(ocrLines) else { return false }
        return joined.contains("打開") || joined.contains("關閉") || joined.contains("引擎蓋") || joined.contains("後車廂")
    }

    public static func isPassengerSeatPrompt(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        if joined.contains("換座位") || joined.contains("切换座位") {
            return true
        }
        let lower = joined.lowercased()
        return lower.contains("switch seat") || lower.contains("change seat")
    }

    /// BEV V3.8s (#2932 P0 #1B): Seated-only vehicle OCR proof (`換座位` / `切换座位` / `switch seat` / `change seat`),
    /// excluding exterior door prompts, Pay 'n' Spray menus, and accidental overlays — only appears when seated inside a car!
    public static func isSeatedVehiclePrompt(_ ocrLines: [String]) -> Bool {
        guard !ocrLines.isEmpty else { return false }
        if hasLockedDoorPrompt(ocrLines)
            || isPayNSpraySellMenu(ocrLines)
            || isAccidentalMenuOverlay(ocrLines) {
            return false
        }
        return isPassengerSeatPrompt(ocrLines)
    }

    /// BEV V3.8j (#2647): GTA VI on-foot NPC interaction prompts (bottom-right L2 focus menu:
    /// `平息 ✕ / 警告 □ / 遊客 L2` etc.) — physically impossible while seated inside a vehicle!
    public static func isOnFootNpcInteractionPrompt(_ ocrLines: [String]) -> Bool {
        guard !ocrLines.isEmpty else { return false }
        if hasLockedDoorPrompt(ocrLines)
            || isPassengerSeatPrompt(ocrLines)
            || isPayNSpraySellMenu(ocrLines)
            || isAccidentalMenuOverlay(ocrLines) {
            return false
        }
        let joined = ocrLines.joined(separator: " ")
        let zhKeywords = ["平息", "警告", "遊客", "問候", "挑釁", "威脅", "對峙", "搶劫"]
        if zhKeywords.contains(where: { joined.contains($0) }) {
            return true
        }
        let lower = joined.lowercased()
        return lower.range(of: #"\b(defuse|antagonize|greet|threaten|rob|tourist)\b"#, options: .regularExpression) != nil
    }

    /// BEV V3.8k (#2769) + V3.8p (#2877): Water swimming / diving prompt OCR (`潛水` / `潜水` / `浮上水面` / `浮出水面`)
    /// excluding menus, door prompts & NPC prompts — corroborates dark-pier immersion & underwater pitch-up views.
    public static func isWaterSwimPrompt(_ ocrLines: [String]) -> Bool {
        guard !ocrLines.isEmpty else { return false }
        if isOnFootNpcInteractionPrompt(ocrLines)
            || hasLockedDoorPrompt(ocrLines)
            || isPassengerSeatPrompt(ocrLines)
            || isPayNSpraySellMenu(ocrLines)
            || isAccidentalMenuOverlay(ocrLines) {
            return false
        }
        let joined = ocrLines.joined(separator: " ")
        return joined.contains("潛水") || joined.contains("潜水")
            || joined.contains("浮上水面") || joined.contains("浮出水面")
    }

    public static func isKeyClonerDoorMenu(ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        return joined.contains("複製鑰匙") && (joined.contains("破窗") || !joined.contains("訊號"))
    }

    public static func isPayNSpraySellMenu(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        let sellKeywords = [
            "出售載具", "出售這輛載具", "賣出載具", "修理載具", "sell vehicle", "pay 'n' spray"
        ]
        return sellKeywords.contains { joined.contains($0) }
    }

    /// BEV V3.8o (#2861/#2863 P0 #2): Detects GTA VI Pause/Map menu OCR (`地圖`, `遊戲`, `設定`, `攝影工坊`,
    /// `地圖標記`, `載入遊戲`, `儲存遊戲`, or `返回` paired with Pause/Map UI chrome) so transition frames where
    /// raw ML `s1` flickers `.onFoot` while Pause/Map is already rendered NEVER wipe `physEngineActive` or `wasSeatedInGameplay`!
    public static func isPauseOrMapMenuPrompt(_ ocrLines: [String]) -> Bool {
        guard !ocrLines.isEmpty else { return false }
        if hasLockedDoorPrompt(ocrLines)
            || isPassengerSeatPrompt(ocrLines)
            || isPayNSpraySellMenu(ocrLines)
            || isOnFootNpcInteractionPrompt(ocrLines) {
            return false
        }
        let joined = ocrLines.joined(separator: " ")
        let shopExclusions = ["出售", "噴漆", "修復", "修理", "登記", "給點顏色"]
        if shopExclusions.contains(where: { joined.contains($0) }) {
            return false
        }
        let strongZhKeywords = [
            "地圖", "遊戲", "設定", "攝影工坊", "影工坊", "地圖標記", "載入遊戲", "儲存遊戲", "移除目的地", "設定目的地",
            "地图", "游戏", "设定", "摄影工坊", "地图标记", "载入游戏", "储存游戏"
        ]
        if strongZhKeywords.contains(where: { joined.contains($0) }) {
            return true
        }
        if joined.contains("返回") {
            let pauseChromeCues = ["選擇", "选择", "◎", "商店", "協助", "工坊"]
            if pauseChromeCues.contains(where: { joined.contains($0) }) {
                return true
            }
        }
        let lower = joined.lowercased()
        let strongEnKeywords = ["pause menu", "photo mode", "set waypoint", "remove waypoint", "load game", "save game"]
        return strongEnKeywords.contains(where: { lower.contains($0) })
    }

    public static func isAccidentalMenuOverlay(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ")
        let lower = joined.lowercased()
        guard !hasLockedDoorPrompt(ocrLines) else { return false }
        if isPayNSpraySellMenu(ocrLines) || joined.contains("給點顏色") || joined.contains("噴漆") {
            return false
        }
        return joined.contains("攝影工坊") || joined.contains("儲存相片") || joined.contains("對焦距離")
            || joined.contains("覆寫遊戲存檔") || joined.contains("關閉選單")
            || joined.contains("重新置中") || joined.contains("新增標記")
            || joined.contains("設定目的地") || joined.contains("移除目的地") || lower.contains("2d 視角")
            || joined.contains("控制模式") || joined.contains("暫停預覽")
            || (joined.contains("地圖") && (joined.contains("遊戲") || joined.contains("設定")))
            || (joined.contains("選擇") && joined.contains("返回"))
            || lower.contains("gta+") || lower.contains("gta +")
    }

    public static func isForkliftOrNonSellable(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        return joined.contains("堆高機") || joined.contains("forklift")
            || joined.contains("推土機") || joined.contains("bulldozer")
            || joined.contains("挖土機") || joined.contains("壓路機")
            || joined.contains("怪手") || joined.contains("dozer")
            || joined.contains("移動機械手臂") || joined.contains("機械手臂")
            || joined.contains("威皮勁速") || joined.contains("勁速")
            || joined.contains("瀾波") || joined.contains("拖曳者")
            || joined.contains("野牛") || joined.contains("3800")
            || joined.contains("平板") || joined.contains("貨車")
            || joined.contains("垃圾車") || joined.contains("巴士")
            || joined.contains("公車") || joined.contains("吊車")
            || joined.contains("黑客") || joined.contains("speedo")
            || joined.contains("burrito") || joined.contains("pony")
            || joined.contains("rumpo") || joined.contains("boxville")
            || joined.contains("bison") || joined.contains("flatbed")
    }

    public static func isPersonalVehicle(_ ocrLines: [String]) -> Bool {
        let joined = ocrLines.joined(separator: " ").lowercased()
        return joined.contains("傑森的") || joined.contains("露西婭的")
            || joined.contains("艾斯創") || joined.contains("菲斯特")
            || joined.contains("pfister") || joined.contains("astron")
            || joined.contains("jason's") || joined.contains("lucia's")
            || joined.contains("個人載具")
    }
}
