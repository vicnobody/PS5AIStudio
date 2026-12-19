import Foundation
import Testing
@testable import PS5GeminiAgent

@Suite("PS5 Guardian, Cash OCR & VLM Map Search Regression Tests")
struct GuardianAndRobberyTests {

    // MARK: - 1. PS5GameSessionGuardianEngine Tests

    @Test("Detects PS5 Trophies subpage and backs out with Circle, falling back to PS if stuck")
    func detectsPS5TrophiesAndBacksOut() {
        let ocr = ["Grand Theft Auto VI", "所有獎盃: 55", "排序方式", "遊戲預設值", "未贏取", "隱藏的獎盃"]
        let d1 = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: ocr, topRightTexts: ["已獲得 6/55"], hasGameplayHUD: false,
            vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
        )
        #expect(d1.domain == .ps5TrophiesSubpage)
        #expect(d1.action == "circle")
        #expect(d1.confirmedGameplay == false)

        let dStuck = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: ocr, topRightTexts: [], hasGameplayHUD: false,
            vlm: nil, stepIndex: 4, consecutiveSameDomain: 3, homeRightScans: 0
        )
        #expect(dStuck.action == "ps")
    }

    @Test("Detects PS5 Store/Ad overlay and backs out cleanly")
    func detectsPS5StoreAdOverlay() {
        let ocr = ["DYING LIGHT", "SAVE UP TO 90% ON PLAYSTATION STORE", "PlayStation"]
        let d = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: ocr, topRightTexts: ["PM9:07"], hasGameplayHUD: false,
            vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
        )
        #expect(d.domain == .ps5StoreOrNews)
        #expect(d.action == "circle")
        #expect(d.confirmedGameplay == false)
    }

    @Test("PS5 Home deterministic recovery: Circle reset -> dpad_right -> Cross on GTA 6")
    func ps5HomeDeterministicRecoverySequence() {
        // Step 0 on PS5 Home (cursor trapped on top tab "遊戲" or lower widgets) -> Circle snaps to 歡迎中心
        let homeWelcomeOCR = ["遊戲", "媒體", "歡迎中心", "獎盃", "合計: 565", "電池電量", "PM9:21"]
        let s0 = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: homeWelcomeOCR, topRightTexts: ["PM9:21"], hasGameplayHUD: false,
            vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
        )
        #expect(s0.domain == .ps5Home)
        #expect(s0.action == "circle")

        // Step 1 after Circle -> dpad_right scans to tile 1 (GTA 6)
        let s1 = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: homeWelcomeOCR, topRightTexts: ["PM9:21"], hasGameplayHUD: false,
            vlm: nil, stepIndex: 2, consecutiveSameDomain: 1, homeRightScans: 0
        )
        #expect(s1.domain == .ps5Home)
        #expect(s1.action == "dpad_right")

        // Step 2: GTA 6 tile highlighted ("Grand Theft Auto VI" + "遊玩遊戲" / "玩遊戲") -> Cross!
        let gta6TileOCR = ["遊戲", "媒體", "Grand Theft Auto VI", "從上次離開的地方繼續玩", "遊玩遊戲", "PM9:24"]
        let s2 = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: gta6TileOCR, topRightTexts: ["PM9:24"], hasGameplayHUD: false,
            vlm: PS5GuardianVLMResponse(screen_type: "ps5_home", gta6_tile_highlighted: true, action: "cross", reason_zh: "選中 GTA 6", latency_ms: 800),
            stepIndex: 3, consecutiveSameDomain: 2, homeRightScans: 1
        )
        #expect(s2.domain == .ps5Home)
        #expect(s2.action == "cross")
    }

    @Test("OCR Anti-Hallucination Override: refuses VLM gta6_gameplay when PS5 OS OCR is present")
    func ocrOverridesVLMHallucinationOnPS5OS() {
        let vlmHallucination = PS5GuardianVLMResponse(
            screen_type: "gta6_gameplay", gta6_tile_highlighted: false,
            action: "done", reason_zh: "幻覺誤判遊戲畫面", latency_ms: 900
        )
        let d = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: ["所有獎盃", "排序方式", "遊戲預設值"], topRightTexts: [], hasGameplayHUD: false,
            vlm: vlmHallucination, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
        )
        #expect(d.domain == .ps5TrophiesSubpage)
        #expect(d.confirmedGameplay == false)
        #expect(d.action == "circle")
    }

    @Test("Confirms genuine live GTA 6 gameplay when HUD present and no PS5 OS markers")
    func confirmsGenuineGTA6Gameplay() {
        let vlmOK = PS5GuardianVLMResponse(
            screen_type: "gta6_gameplay", gta6_tile_highlighted: false,
            action: "done", reason_zh: "已在 GTA 6 遊戲世界", latency_ms: 750
        )
        let d = PS5GameSessionGuardianEngine.decideNextStep(
            ocrLines: ["0.13 英里"], topRightTexts: ["$106,639", "$0"], hasGameplayHUD: true,
            vlm: vlmOK, stepIndex: 5, consecutiveSameDomain: 0, homeRightScans: 0
        )
        #expect(d.domain == .gta6Gameplay)
        #expect(d.action == "done")
        #expect(d.confirmedGameplay == true)
    }

    // MARK: - 2. ANEPerceptor.parseHUDCashUSD Strict Comma Validation Tests

    @Test("Parses valid GTA 6 top-right cash while rejecting trailing-digit comma typos")
    func parseHUDCashUSDStrictGrouping() {
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["$107,444", "$0"]) == 107_444)
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["$106,639", "$0"]) == 106_639)
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["S108,500", "$0"]) == 108_500)
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["$950"]) == 950)

        // Regression: 4 digits after comma ("$106,6391") MUST be rejected!
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["$106,6391", "$0"]) == nil)
        // Regression: 2 digits after comma ("$106,63") MUST be rejected!
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["$106,63"]) == nil)
        // Ignore Lucia's $0 and weapon ammo counts
        #expect(ANEPerceptor.parseHUDCashUSD(from: ["15 72", "$0"]) == nil)
    }

    // MARK: - 3. VLMMapSearchDecisionEngine Regression Tests

    @Test("Pause menu containing 摘要 + 地圖 + 設定 must NOT be misclassified as map_menu")
    func pauseMenuSummaryNotConfusedWithMap() {
        let catalog = GTA6MenuShopCatalog.defaultSeeded()
        let target = catalog.resolveQuery("砸窗搶劫")
        let pauseOCR = ["摘要", "地圖", "遊戲", "設定", "協助"]
        let vlm = VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "地圖")
        let dec = VLMMapSearchDecisionEngine.decideNextStep(
            catalog: catalog, target: target, vlm: vlm, ocrLines: pauseOCR,
            currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false,
            waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "地圖", detectedFocusOnRail: nil
        )
        #expect(dec.action == "cross")
        #expect(dec.nextPhase == .enteringMap)
    }

    @Test("Must NEVER mark story mission 與亞斯馬尼交談接差事 or 前往古董店 when searching 砸窗搶劫")
    func neverMarksStoryItemAsRobberyBranch() {
        let catalog = GTA6MenuShopCatalog.defaultSeeded()
        let target = catalog.resolveQuery("砸窗搶劫")
        let mapOCR = ["搶劫", "關閉選單", "設定目的地", "與亞斯馬尼交談接差事", "砸窗搶劫"]
        let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "與亞斯馬尼交談接差事")
        let dec = VLMMapSearchDecisionEngine.decideNextStep(
            catalog: catalog, target: target, vlm: vlm, ocrLines: mapOCR,
            currentPhase: .enteringBranchList, inRailMode: false, enteredBranchList: true,
            waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "與亞斯馬尼交談接差事", detectedFocusOnRail: false
        )
        #expect(dec.action != "cross")
        #expect(dec.action == "dpad_down")
    }

    @Test("Catalog resolves 發薪日借貸 and 砸窗搶劫 to 搶劫 category and marks closest branch store")
    func catalogResolvesRobberyTargetsAndMarksBranch() {
        let catalog = GTA6MenuShopCatalog.defaultSeeded()
        let payday = catalog.resolveQuery("發薪日借貸")
        #expect(payday.categoryTitleZh == "搶劫")
        #expect(payday.itemNameZh == "發薪日借貸")

        let smash = catalog.resolveQuery("砸窗搶劫")
        #expect(smash.categoryTitleZh == "搶劫")
        #expect(smash.itemNameZh == "砸窗搶劫")

        let branchOCR = ["搶劫", "關閉選單", "設定目的地", "多拉多當鋪", "0.14 英里", "保全強度 低"]
        let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "多拉多當鋪", inBranchList: true, popupTitle: "多拉多當鋪", popupDistance: "0.14 英里")
        let dec = VLMMapSearchDecisionEngine.decideNextStep(
            catalog: catalog, target: smash, vlm: vlm, ocrLines: branchOCR,
            currentPhase: .enteringBranchList, inRailMode: false, enteredBranchList: true,
            waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "多拉多當鋪", detectedFocusOnRail: false
        )
        #expect(dec.action == "cross")
        #expect(dec.nextPhase == .verifyingWaypoint)
    }
}
