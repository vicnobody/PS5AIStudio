#!/usr/bin/env python3
"""Offline deterministic regression tests (G1-G9) linked directly against PRODUCTION Swift:
  - Sources/PS5GeminiAgent/Native/PS5GameSessionGuardian.swift
  - Sources/PS5GeminiAgent/Native/VLMMenuCatalogAndSearcher.swift
  - Sources/PS5GeminiAgent/Native/ANEPerceptor.swift (+ LightweightCVModules.swift + VisionPreprocessor.swift)
"""
import json, subprocess, tempfile, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
SWIFT_SRCS = [
    NATIVE / "PS5GameSessionGuardian.swift",
    NATIVE / "VLMMenuCatalogAndSearcher.swift",
    NATIVE / "ANEPerceptor.swift",
    NATIVE / "LightweightCVModules.swift",
    NATIVE / "VisionPreprocessor.swift",
    NATIVE / "TwoLayerIntentArchitecture.swift",
]

TEST_MAIN = r'''
import Foundation

struct TestRes: Codable { let id: String; let title: String; let passed: Bool; let detail: String }
var results: [TestRes] = []

// G1: PS5 Trophies subpage -> circle back-out, fallback to ps if stuck >= 3 steps
do {
    let ocr = ["Grand Theft Auto VI", "所有獎盃: 55", "排序方式", "遊戲預設值", "未贏取", "隱藏的獎盃"]
    let d1 = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: ocr, topRightTexts: ["已獲得 6/55"], hasGameplayHUD: false,
        vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let dStuck = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: ocr, topRightTexts: [], hasGameplayHUD: false,
        vlm: nil, stepIndex: 4, consecutiveSameDomain: 3, homeRightScans: 0
    )
    let ok = (d1.domain == .ps5TrophiesSubpage && d1.action == "circle" && !d1.confirmedGameplay && dStuck.action == "ps")
    results.append(TestRes(id: "G1", title: "PS5 獎盃/子選單偵測 → ○ 返回，卡住 3 步切 PS 鍵", passed: ok, detail: "d1=\(d1.domain.rawValue)/\(d1.action) stuck=\(dStuck.action)"))
}

// G2: PS5 Store / Dying Light Sale Ad overlay -> circle
do {
    let ocr = ["DYING LIGHT", "SAVE UP TO 90% ON PLAYSTATION STORE", "PlayStation"]
    let d = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: ocr, topRightTexts: ["PM9:07"], hasGameplayHUD: false,
        vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let ok = (d.domain == .ps5StoreOrNews && d.action == "circle" && !d.confirmedGameplay)
    results.append(TestRes(id: "G2", title: "PS5 Store 廣告覆蓋偵測 → ○ 退回", passed: ok, detail: "domain=\(d.domain.rawValue) act=\(d.action)"))
}

// G3: PS5 Home deterministic 3-step recovery (Circle reset -> dpad_right -> Cross on GTA 6)
do {
    let homeOCR = ["遊戲", "媒體", "歡迎中心", "獎盃", "合計: 565", "電池電量", "PM9:21"]
    let s0 = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: homeOCR, topRightTexts: ["PM9:21"], hasGameplayHUD: false,
        vlm: nil, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let s1 = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: homeOCR, topRightTexts: ["PM9:21"], hasGameplayHUD: false,
        vlm: nil, stepIndex: 2, consecutiveSameDomain: 1, homeRightScans: 0
    )
    let gta6OCR = ["遊戲", "媒體", "Grand Theft Auto VI", "從上次離開的地方繼續玩", "遊玩遊戲", "PM9:24"]
    let s2 = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: gta6OCR, topRightTexts: ["PM9:24"], hasGameplayHUD: false,
        vlm: PS5GuardianVLMResponse(screen_type: "ps5_home", gta6_tile_highlighted: true, action: "cross", reason_zh: "選中 GTA 6", latency_ms: 800),
        stepIndex: 3, consecutiveSameDomain: 2, homeRightScans: 1
    )
    let ok = (s0.action == "circle" && s1.action == "dpad_right" && s2.action == "cross" && s0.domain == .ps5Home)
    results.append(TestRes(id: "G3", title: "PS5 主頁確定性 3 步重返 GTA 6（○歸位→右移→×進遊戲）", passed: ok, detail: "seq=\(s0.action)→\(s1.action)→\(s2.action)"))
}

// G4: OCR Anti-Hallucination Override (refuses VLM gta6_gameplay when PS5 OS OCR is present)
do {
    let fakeVLM = PS5GuardianVLMResponse(screen_type: "gta6_gameplay", gta6_tile_highlighted: false, action: "done", reason_zh: "幻覺", latency_ms: 900)
    let d = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: ["所有獎盃", "排序方式", "遊戲預設值"], topRightTexts: [], hasGameplayHUD: false,
        vlm: fakeVLM, stepIndex: 1, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let ok = (d.domain == .ps5TrophiesSubpage && !d.confirmedGameplay && d.action == "circle")
    results.append(TestRes(id: "G4", title: "OCR 抗幻覺覆寫：PS5 系統字出現時絕不採信 VLM 誤判為遊戲畫面", passed: ok, detail: "domain=\(d.domain.rawValue) confirmed=\(d.confirmedGameplay) act=\(d.action)"))
}

// G5: Genuine GTA 6 Gameplay confirmation -> done + confirmedGameplay=true
do {
    let okVLM = PS5GuardianVLMResponse(screen_type: "gta6_gameplay", gta6_tile_highlighted: false, action: "done", reason_zh: "遊戲中", latency_ms: 700)
    let d = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: ["0.13 英里"], topRightTexts: ["$106,639", "$0"], hasGameplayHUD: true,
        vlm: okVLM, stepIndex: 5, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let ok = (d.domain == .gta6Gameplay && d.action == "done" && d.confirmedGameplay)
    results.append(TestRes(id: "G5", title: "確認回到 GTA 6 遊戲畫面 → done 且 confirmedGameplay=true", passed: ok, detail: "domain=\(d.domain.rawValue) act=\(d.action) confirmed=\(d.confirmedGameplay)"))
}

// G6: Cash OCR strict US comma grouping (accepts $107,444 / S108,500; rejects $106,6391 & $106,63 & $0)
do {
    let c1 = ANEPerceptor.parseHUDCashUSD(from: ["$107,444", "$0"])
    let c2 = ANEPerceptor.parseHUDCashUSD(from: ["S108,500", "$0"])
    let c3 = ANEPerceptor.parseHUDCashUSD(from: ["$950"])
    let bad4 = ANEPerceptor.parseHUDCashUSD(from: ["$106,6391", "$0"])
    let bad2 = ANEPerceptor.parseHUDCashUSD(from: ["$106,63"])
    let ammo = ANEPerceptor.parseHUDCashUSD(from: ["15 72", "$0"])
    let ok = (c1 == 107_444 && c2 == 108_500 && c3 == 950 && bad4 == nil && bad2 == nil && ammo == nil)
    results.append(TestRes(id: "G6", title: "現金 OCR 嚴格三位分節防呆（通過 $107,444；攔截 $106,6391 尾字誤讀）", passed: ok, detail: "c1=\(String(describing: c1)) c2=\(String(describing: c2)) bad4=\(String(describing: bad4)) bad2=\(String(describing: bad2))"))
}

// G7: Regression — Pause Menu with "摘要" + "地圖" + "設定" MUST be pause_menu (press cross), NOT map_menu!
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let target = catalog.resolveQuery("砸窗搶劫")
    let pauseOCR = ["摘要", "地圖", "遊戲", "設定", "協助"]
    let vlm = VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "地圖")
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target, vlm: vlm, ocrLines: pauseOCR,
        currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "地圖", detectedFocusOnRail: nil
    )
    let ok = (dec.action == "cross" && dec.nextPhase == .enteringMap)
    results.append(TestRes(id: "G7", title: "回歸防護：暫停選單「摘要＋地圖」絕不誤判為地圖側欄（必須按 × 進地圖）", passed: ok, detail: "act=\(dec.action) phase=\(dec.nextPhase.rawValue)"))
}

// G8: Regression — Never mark story mission 與亞斯馬尼交談接差事 as a 砸窗搶劫 branch store!
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let target = catalog.resolveQuery("砸窗搶劫")
    let mapOCR = ["搶劫", "關閉選單", "設定目的地", "與亞斯馬尼交談接差事", "砸窗搶劫"]
    let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "與亞斯馬尼交談接差事")
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target, vlm: vlm, ocrLines: mapOCR,
        currentPhase: .enteringBranchList, inRailMode: false, enteredBranchList: true,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "與亞斯馬尼交談接差事", detectedFocusOnRail: false
    )
    let ok = (dec.action != "cross" && dec.action == "dpad_down")
    results.append(TestRes(id: "G8", title: "回歸防護：搜尋「砸窗搶劫」時絕不誤標「與亞斯馬尼交談接差事」", passed: ok, detail: "act=\(dec.action) phase=\(dec.nextPhase.rawValue)"))
}

// G9: Robbery catalog resolves 發薪日借貸 / 砸窗搶劫 and marks closest branch 多拉多當鋪
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let payday = catalog.resolveQuery("發薪日借貸")
    let smash = catalog.resolveQuery("砸窗搶劫")
    let branchOCR = ["搶劫", "關閉選單", "設定目的地", "多拉多當鋪", "0.14 英里", "保全強度 低"]
    let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "多拉多當鋪", inBranchList: true, popupTitle: "多拉多當鋪", popupDistance: "0.14 英里")
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: smash, vlm: vlm, ocrLines: branchOCR,
        currentPhase: .enteringBranchList, inRailMode: false, enteredBranchList: true,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "多拉多當鋪", detectedFocusOnRail: false
    )
    let ok = (payday.categoryTitleZh == "搶劫" && payday.itemNameZh == "發薪日借貸" && smash.itemNameZh == "砸窗搶劫" && dec.action == "cross" && dec.nextPhase == VLMMapSearchPhase.verifyingWaypoint)
    results.append(TestRes(id: "G9", title: "搶劫圖鑑解析「發薪日借貸／砸窗搶劫」並正確標記最近分店「多拉多當鋪」", passed: ok, detail: "payday=\(payday.displayLabelZh) dec=\(dec.action)/\(dec.nextPhase.rawValue)"))
}

// G10: RobStoreArrivalPolicy — brake & exit vehicle <=48m when 0★, stay driving >48m or when wanted!
do {
    let atStore = RobStoreArrivalPolicy.shouldBrakeAndExitVehicle(goalMode: "rob_store", cashGoalReached: false, inVehicle: true, gpsDistanceMeters: 22.0, wantedStars: 0)
    let farAway = RobStoreArrivalPolicy.shouldBrakeAndExitVehicle(goalMode: "rob_store", cashGoalReached: false, inVehicle: true, gpsDistanceMeters: 180.0, wantedStars: 0)
    let wanted = RobStoreArrivalPolicy.shouldBrakeAndExitVehicle(goalMode: "rob_store", cashGoalReached: false, inVehicle: true, gpsDistanceMeters: 15.0, wantedStars: 2)
    let onFoot = RobStoreArrivalPolicy.shouldBrakeAndExitVehicle(goalMode: "rob_store", cashGoalReached: false, inVehicle: false, gpsDistanceMeters: 15.0, wantedStars: 0)
    let ok = (atStore == true && farAway == false && wanted == false && onFoot == false)
    results.append(TestRes(id: "G10", title: "rob_store 到店 ≤48m 自動煞停按 △ 下車（遠距離/通緝/步行不誤觸）", passed: ok, detail: "atStore=\(atStore) far=\(farAway) wanted=\(wanted) onFoot=\(onFoot)"))
}

// G11: Regression — Map opened over a POI popup ("岩脊實驗室") without expanded sidebar MUST press dpad_right even if 3B VLM hallucinates sidebarExpanded=true!
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let target = catalog.resolveQuery("砸窗搶劫")
    let mapPopupOCR = ["設定目的地", "重新置中", "岩脊實驗室"]
    let vlmHalluc = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "", highlightedItem: "岩脊實驗室")
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target, vlm: vlmHalluc, ocrLines: mapPopupOCR,
        currentPhase: .enteringMap, inRailMode: true, enteredBranchList: false,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "岩脊實驗室", detectedFocusOnRail: nil
    )
    let ok = (dec.action == "dpad_right" && dec.nextPhase == VLMMapSearchPhase.expandingSidebar)
    results.append(TestRes(id: "G11", title: "回歸防護：地圖開啟於任務彈窗未展開側欄時，拒絕 VLM 幻覺並按右展開 9 大分類", passed: ok, detail: "act=\(dec.action) phase=\(dec.nextPhase.rawValue)"))
}

// G12: Regression — OCR typo "③發新日借貸" MUST match target "發薪日借貸" ($5k-$15k payday loan) and enter branch list!
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let target = catalog.resolveQuery("發薪日借貸")
    let mapOCR = ["搶劫", "關閉選單", "設定目的地", "③發新日借貸"]
    let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "發新日借貸", highlightedHasSubmenu: true)
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target, vlm: vlm, ocrLines: mapOCR,
        currentPhase: .selectingItem, inRailMode: false, enteredBranchList: false,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "③發新日借貸", detectedFocusOnRail: false
    )
    let ok = (dec.action == "dpad_right" && dec.nextPhase == VLMMapSearchPhase.enteringBranchList && dec.enteredBranchList == true)
    results.append(TestRes(id: "G12", title: "回歸防護：OCR 辨識「③發新日借貸」正確對應「發薪日借貸」並右鍵展開分店", passed: ok, detail: "act=\(dec.action) phase=\(dec.nextPhase.rawValue) branch=\(dec.enteredBranchList)"))
}

// G13: Regression — RobStoreBug2Tracker MUST reset anchor after detour ends so it NEVER loops back-to-back!
do {
    var b = RobStoreBug2Tracker()
    let r0 = b.update(now: 0.0, distM: 120.0, openL: 0.2, openR: 0.8, stallWindowSec: 7.0, detourDurationSec: 6.5)
    let rStall = b.update(now: 7.1, distM: 120.0, openL: 0.2, openR: 0.8, stallWindowSec: 7.0, detourDurationSec: 6.5)
    let rMid = b.update(now: 10.0, distM: 125.0, openL: 0.2, openR: 0.8, stallWindowSec: 7.0, detourDurationSec: 6.5)
    // Right after detour expires at t=13.7, MUST return inDetour=false (give compass sprint 7s!) and stay false at t=18.0!
    let rAfter = b.update(now: 13.7, distM: 130.0, openL: 0.2, openR: 0.8, stallWindowSec: 7.0, detourDurationSec: 6.5)
    let rSprint = b.update(now: 18.0, distM: 130.0, openL: 0.2, openR: 0.8, stallWindowSec: 7.0, detourDurationSec: 6.5)
    let ok = (!r0.inDetour && rStall.inDetour && rMid.inDetour && !rAfter.inDetour && !rSprint.inDetour)
    results.append(TestRes(id: "G13", title: "回歸防護：Bug2 繞障結束後強制重置基準窗，絕不連續背靠背重觸跑離商店", passed: ok, detail: "r0=\(r0.inDetour) stall=\(rStall.inDetour) after=\(rAfter.inDetour) sprint4s=\(rSprint.inDetour)"))
}

// G14: Regression — GTA 6 Photo Mode ("景深 / 光圈 / 對焦距離 / 儲存相片 / 隱藏使用者介面") MUST be detected as gta6_pause_menu -> press circle!
do {
    let photoOCR = ["鏡頭", "景深", "光圈", "對焦距離", "0.44 公尺", "隱藏使用者介面", "儲存相片", "返回"]
    let dec = PS5GameSessionGuardianEngine.decideNextStep(
        ocrLines: photoOCR, topRightTexts: [], hasGameplayHUD: false,
        vlm: PS5GuardianVLMResponse(screen_type: "gta6_gameplay", gta6_tile_highlighted: false, action: "done", reason_zh: "幻覺", latency_ms: 400),
        stepIndex: 0, consecutiveSameDomain: 0, homeRightScans: 0
    )
    let ok = (dec.domain == .gta6PauseMenu && dec.action == "circle" && !dec.confirmedGameplay)
    results.append(TestRes(id: "G14", title: "回歸防護：誤入 GTA 6 相片模式（景深/對焦距離/儲存相片）立即識別並按 ○ 退出", passed: ok, detail: "domain=\(dec.domain.rawValue) act=\(dec.action)"))
}

// G15: Regression — RobStoreGPSFilter MUST reject single-frame 136m -> 22m OCR digit-clip spike, but accept after 2 consistent reads!
do {
    var f = RobStoreGPSFilter()
    let d1 = f.update(rawDistM: 136.0, now: 1.0)
    let dSpike = f.update(rawDistM: 22.0, now: 1.5)   // 1-frame leading-digit clip -> MUST hold 136m!
    let dBack = f.update(rawDistM: 132.0, now: 2.0)   // returns to normal 132m
    let dReal1 = f.update(rawDistM: 24.0, now: 2.5)   // 1st low read -> still hold 132m
    let dReal2 = f.update(rawDistM: 22.0, now: 3.0)   // 2nd consistent low read -> accept 22m!
    let ok = (d1 == 136.0 && dSpike == 136.0 && dBack == 132.0 && dReal1 == 132.0 && dReal2 == 22.0)
    results.append(TestRes(id: "G15", title: "回歸防護：GPS 距離單幀截字暴跌（136m→22m）需雙幀確認才放行，防誤判到店", passed: ok, detail: "d1=\(d1 ?? -1) spike=\(dSpike ?? -1) back=\(dBack ?? -1) real1=\(dReal1 ?? -1) real2=\(dReal2 ?? -1)"))
}

// G16: Regression — RobStoreDepthWallAvoider MUST stop ramming forward and steer BOTH lx & rx away from walls!
do {
    var av = RobStoreDepthWallAvoider()
    // Case A: Brick wall on right (L82/C68/R40% — exact live frame!), compass pulling right (wpX=0.55) -> MUST steer LEFT (lx<0, rx<0)!
    let sideOut = av.step(now: 1.0, depthAvailable: true, openL: 0.82, openC: 0.68, openR: 0.40, frontCollisionRisk: false, wpX: 0.55, distM: 22.0)
    // Case B: Hard wall ahead (L75/C25/R20%, collision=true) -> MUST stop forward sprint (ly > 0 back out!) and turn LEFT (lx<0, rx<0)!
    let wallOut = av.step(now: 2.0, depthAvailable: true, openL: 0.75, openC: 0.25, openR: 0.20, frontCollisionRisk: true, wpX: 0.54, distM: 120.0)
    // Case C: Open street (L85/C80/R82%) -> full forward sprint (ly == -30500) toward compass wpX!
    av.reset()
    let openOut = av.step(now: 5.0, depthAvailable: true, openL: 0.85, openC: 0.80, openR: 0.82, frontCollisionRisk: false, wpX: 0.52, distM: 120.0)
    let ok = (sideOut.isAvoidingWall && sideOut.lx < 0 && sideOut.rx < 0)
        && (wallOut.isAvoidingWall && wallOut.ly > 0 && wallOut.lx < 0 && wallOut.rx < 0)
        && (!openOut.isAvoidingWall && openOut.ly == -30500)
    results.append(TestRes(id: "G16", title: "DepthAnythingV2 即時避牆：側牆/正牆強制停推前並把 lx+rx 轉向空曠側，空曠道路全速衝刺", passed: ok, detail: "side=(lx:\(sideOut.lx),rx:\(sideOut.rx)) wall=(ly:\(wallOut.ly),lx:\(wallOut.lx),rx:\(wallOut.rx)) open=(ly:\(openOut.ly))"))
}

// G17: Regression — RobStoreBug2Tracker flips detour direction after consecutive no-progress detour (escapes dead-end courtyards!)
do {
    var b = RobStoreBug2Tracker()
    _ = b.update(now: 0.0, distM: 136.0, openL: 0.3, openR: 0.7, stallWindowSec: 4.5, detourDurationSec: 6.5)
    let d1 = b.update(now: 4.6, distM: 136.0, openL: 0.3, openR: 0.7, stallWindowSec: 4.5, detourDurationSec: 6.5) // triggers dir = +1
    _ = b.update(now: 11.2, distM: 136.0, openL: 0.3, openR: 0.7, stallWindowSec: 4.5, detourDurationSec: 6.5) // detour 1 ends with no progress
    let d2 = b.update(now: 15.8, distM: 136.0, openL: 0.3, openR: 0.7, stallWindowSec: 4.5, detourDurationSec: 6.5) // 2nd stall MUST flip dir = -1!
    let ok = (d1.inDetour && d1.dir > 0 && d2.inDetour && d2.dir < 0)
    results.append(TestRes(id: "G17", title: "回歸防護：中庭死角連續兩次繞障無進展時自動反轉方向逃脫", passed: ok, detail: "d1.dir=\(d1.dir) d2.dir=\(d2.dir)"))
}

let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted]
if let d = try? enc.encode(results), let s = String(data: d, encoding: .utf8) {
    print(s)
}
'''

with tempfile.TemporaryDirectory() as td:
    main_swift = Path(td) / "main.swift"
    main_swift.write_text(TEST_MAIN, encoding="utf-8")
    bin_path = Path(td) / "guardian_robbery_tests"
    cmd = ["swiftc", "-O"] + [str(p) for p in SWIFT_SRCS] + [str(main_swift), "-o", str(bin_path)]
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if comp.returncode != 0:
        print("COMPILE FAILED:\n", comp.stderr)
        sys.exit(1)
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    if run.returncode != 0:
        print("RUN FAILED:\n", run.stderr)
        sys.exit(1)
    data = json.loads(run.stdout)
    print("=" * 78)
    print("PS5AIStudio 守護迴圈／現金 OCR／VLM 地圖回歸測試報告（G1–G9）")
    print("=" * 78)
    passed = 0
    for item in data:
        mark = "✅ [PASS]" if item["passed"] else "❌ [FAIL]"
        if item["passed"]:
            passed += 1
        print(f"{mark} {item['id']} {item['title']}")
        print(f"    細節：{item['detail']}")
    print("-" * 78)
    print(f"總計：{passed} / {len(data)} 通過（{'ALL PASS' if passed == len(data) else 'HAS FAILURES'}）")
    print("=" * 78)
    sys.exit(0 if passed == len(data) else 1)
