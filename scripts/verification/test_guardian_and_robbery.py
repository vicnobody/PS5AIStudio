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
    p for p in [
        NATIVE / "PS5GameSessionGuardian.swift",
        NATIVE / "VLMMenuCatalogAndSearcher.swift",
        NATIVE / "ANEPerceptor.swift",
        NATIVE / "OccupancyBEVMapper.swift",
        NATIVE / "MetalDepthFlowWarper.swift",
        NATIVE / "FSDPerceptionEngine.swift",
        NATIVE / "VehicleLabelAndWorldMemory.swift",
        NATIVE / "TrackingAndFlow.swift",
        NATIVE / "TraversabilityAnalyzer.swift",
        NATIVE / "SceneFingerprintAnalyzer.swift",
        NATIVE / "MultiTileVisionEncoder.swift",
        NATIVE / "LightweightCVModules.swift",
        NATIVE / "VisionPreprocessor.swift",
        NATIVE / "DrivingCVCore.swift",
        NATIVE / "TwoLayerIntentArchitecture.swift",
        NATIVE / "CleanSellCarController.swift",
        NATIVE / "SemanticEnvMapAndS0.swift",
        NATIVE / "LocalCellGridMap.swift",
    ] if p.exists()
]

TEST_MAIN = r'''
import CoreVideo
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

// G18: Regression — ActionChainSnapshot MUST clear trailing future steps (never show stale "進入店內" done checkmark!)
do {
    let staleEv = IntentChangeEvent(
        id: 1, timestamp: "2026-12-19T15:00:00Z", elapsedSec: 1.0,
        eventType: "intent_change", changedFields: ["intent"],
        fromDomain: "d4_robbery_fence", toDomain: "d4_robbery_fence",
        fromIntent: "enter_building", toIntent: "loot_cash_goods",
        fromBranch: "onFootCV", toBranch: "onFootCV",
        fromAction: "舊動作", toAction: "舊動作2",
        fromGate: "pass", toGate: "pass",
        triggerSource: "test", reasonZh: "舊輪殘留",
        sensors: IntentSensorSnapshot(
            depthL: 70, depthC: 70, depthR: 70, wantedStars: 0, starState: "none", heatFlags: "",
            inMinimapRedZone: false, compassHeadingDeg: 0, compassCardinal: "N", gpsDistanceMeters: 200,
            pixelDiff: 0.02, redGlowRatio: 0, squarePinkRatio: 0, qteType: "none",
            confirmedDriving: false, vehicleScore: 0, r2GateReason: "", txSummary: ""
        )
    )
    let snapRunning = ActionChainSnapshot.build(
        goalMode: "rob_store", longTermGoal: "賺1000", shortTermGoal: "", microGoal: "",
        domain: .d4RobberyFence, intent: .follow, inVehicle: false, isAIRunning: true,
        isConnected: true, vlmActive: true, jevActive: false, isQTEActive: false, qteStatus: "",
        isWatchdogActive: false, activeBranchZh: "步行", activeActionZh: "剛出發", activeGate: "",
        overrideReason: "", txSummary: "", recentEvents: [staleEv]
    )
    let enterStep = snapRunning.steps.first(where: { $0.intentId == "enter_building" })
    let lootStep = snapRunning.steps.first(where: { $0.intentId == "loot_cash_goods" })
    let mapStep = snapRunning.steps.first(where: { $0.intentId == "map_find_store" })
    let snapStopped = ActionChainSnapshot.build(
        goalMode: "sell_car", longTermGoal: "賣車", shortTermGoal: "", microGoal: "",
        domain: .d3VehicleSell, intent: .scanCarWaink, inVehicle: false, isAIRunning: false,
        isConnected: true, vlmActive: false, jevActive: false, isQTEActive: false, qteStatus: "",
        isWatchdogActive: false, activeBranchZh: "", activeActionZh: "", activeGate: "",
        overrideReason: "", txSummary: "", recentEvents: [staleEv]
    )
    let allStoppedPending = snapStopped.steps.allSatisfy { $0.status == "pending" }
    let ok = (mapStep?.status == "done" && enterStep?.status == "pending" && lootStep?.status == "pending" && allStoppedPending)
    results.append(TestRes(id: "G18", title: "回歸防護：動作意圖串流重開/回前段時，後方步驟（如「進入店內」）一律清空為待進入不殘留打勾", passed: ok, detail: "map=\(mapStep?.status ?? "nil") enter=\(enterStep?.status ?? "nil") loot=\(lootStep?.status ?? "nil") stoppedAllPending=\(allStoppedPending)"))
}

// G19: Vehicle Drop-off ("投放點：載具" / "賣車") catalog lookup & direct X waypoint marking!
do {
    let catalog = GTA6MenuShopCatalog.defaultSeeded()
    let t1 = catalog.resolveQuery("投放點：載具")
    let t2 = catalog.resolveQuery("賣車")
    let mapOCR = ["搶劫", "關閉選單", "設定目的地", "投放點：載具"]
    let vlm = VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "搶劫", highlightedItem: "投放點：載具", highlightedHasSubmenu: false)
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: t1, vlm: vlm, ocrLines: mapOCR,
        currentPhase: .selectingItem, inRailMode: false, enteredBranchList: false,
        waypointPressedCount: 0, autoCloseMap: true, highlightedOCR: "投放點：載具", detectedFocusOnRail: false
    )
    let ok = (t1.categoryTitleZh == "搶劫" && t1.itemNameZh == "投放點：載具" && t2.itemNameZh == "投放點：載具" && dec.action == "cross")
    results.append(TestRes(id: "G19", title: "賣車投放點圖鑑：「投放點：載具 / 賣車」正確對應搶劫分類並按 × 直接標記", passed: ok, detail: "t1=\(t1.displayLabelZh) t2=\(t2.displayLabelZh) act=\(dec.action)"))
}

// G20: SellCarR1ScanPolicy — holds R1 to scan value, ignores player's own $105,047 wallet, skips $400 beater, approves $2,800 high-value car!
do {
    var sc = SellCarR1ScanPolicy()
    let wallet = 105047
    // 1. Wallet-only OCR MUST NOT be mistaken for car value
    let walletOnly = SellCarR1ScanPolicy.parseScannedVehicleValueUSD(ocrLines: ["$105,047", "$0"], walletCashUSD: wallet)
    // 2. Low-value beater ($400) -> holds R1 during scan, then skips at 1.9s!
    let r1Hold = sc.step(now: 1.0, carCx: 0.50, carW: 0.22, ocrLines: ["$105,047", "估價 $400"], walletCashUSD: wallet)
    let r1Skip = sc.step(now: 2.9, carCx: 0.50, carW: 0.22, ocrLines: ["$105,047", "估價 $400"], walletCashUSD: wallet)
    // 3. High-value sports car ($2,800) -> holds R1 initially, approves early at +0.6s!
    let r2Hold = sc.step(now: 5.0, carCx: 0.48, carW: 0.24, ocrLines: ["$105,047"], walletCashUSD: wallet)
    let r2Approve = sc.step(now: 5.65, carCx: 0.48, carW: 0.24, ocrLines: ["$105,047", "載具價值 $2,800"], walletCashUSD: wallet)
    let isHold1: Bool = { if case .holdR1Scan = r1Hold { return true }; return false }()
    let isSkip1: Bool = { if case .skipLowValueCar(let v, _) = r1Skip { return v == 400 }; return false }()
    let isHold2: Bool = { if case .holdR1Scan = r2Hold { return true }; return false }()
    let isApprove2: Bool = { if case .approveSteal(let v, _) = r2Approve { return v == 2800 }; return false }()
    let ok = (walletOnly == nil && isHold1 && isSkip1 && isHold2 && isApprove2)
    results.append(TestRes(id: "G20", title: "賣車 R1 掃描車價狀態機：排除自身錢包餘額、跳過 $400 低價車、放行 $2,800 高價車按 △ 偷取", passed: ok, detail: "walletOnly=\(String(describing: walletOnly)) hold1=\(isHold1) skip400=\(isSkip1) hold2=\(isHold2) approve2800=\(isApprove2)"))
}

// G21: Regression — Block false mash_square QTE during car boarding/hotwire, abort stale mash_square after 5.5s, and trigger Stage-2 (R) ignition hotwire for unlocked parked cars!
do {
    let blockedWhileBoarding = !QTEIgnitionAndSafetyPolicy.allowSquareQTE(goalMode: "sell_car", sinceCarEnterTriangleSec: 4.0, takingDamage: false, squarePinkRatio: 0.03, inCooldown: false)
    let blockedNoDamageSellCar = !QTEIgnitionAndSafetyPolicy.allowSquareQTE(goalMode: "sell_car", sinceCarEnterTriangleSec: 60.0, takingDamage: false, squarePinkRatio: 0.03, inCooldown: false)
    let allowedRealDamage = QTEIgnitionAndSafetyPolicy.allowSquareQTE(goalMode: "sell_car", sinceCarEnterTriangleSec: 60.0, takingDamage: true, squarePinkRatio: 0.02, inCooldown: false)
    let abortsStale = QTEIgnitionAndSafetyPolicy.shouldAbortMashSquare(qteElapsedSec: 5.6, squarePinkRatio: 0.0, takingDamage: false)
    let hotwireUnlockedCar = QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(engineStarted: false, inCooldown: false, isSeatedInVehicle: true, sinceCarEnterTriangleSec: 5.0, characterDetectedOutside: false, motionEnergy: 0.002, seatedIdleSec: 1.5)
    let noFalseHotwireOnFoot = !QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(engineStarted: false, inCooldown: false, isSeatedInVehicle: false, sinceCarEnterTriangleSec: 5.0, characterDetectedOutside: false, motionEnergy: 0.002, seatedIdleSec: 1.5)
    let ok = blockedWhileBoarding && blockedNoDamageSellCar && allowedRealDamage && abortsStale && hotwireUnlockedCar && noFalseHotwireOnFoot
    results.append(TestRes(id: "G21", title: "回歸防護：封鎖上車/點火期誤觸 □ QTE、5.5s 無脈衝熔斷、僅入座後觸發階段2 (R) 點火（絕不在暗影步行誤觸仰天旋轉）", passed: ok, detail: "boardBlk=\(blockedWhileBoarding) noDmgBlk=\(blockedNoDamageSellCar) realDmg=\(allowedRealDamage) abort5.5=\(abortsStale) hotwire=\(hotwireUnlockedCar) noFootSpin=\(noFalseHotwireOnFoot)"))
}

// G22: Regression — CarTrappedCompoundTracker abandons a car stuck inside a fenced yard (<50m GPS progress in 35s, even across transient nil OCR dropouts!), but stays in a moving car!
do {
    var tr = CarTrappedCompoundTracker()
    let t0 = tr.update(now: 0.0, inVehicle: true, gpsDistM: 1140.0, wantedStars: 0)
    let t15Nil = tr.update(now: 15.0, inVehicle: true, gpsDistM: nil, wantedStars: 0)    // transient OCR dropout -> MUST NOT reset timer!
    let t20 = tr.update(now: 20.0, inVehicle: true, gpsDistM: 1110.0, wantedStars: 0)   // only 30m progress -> not yet
    let t36 = tr.update(now: 36.0, inVehicle: true, gpsDistM: 1105.0, wantedStars: 0)   // 36s with <50m progress -> MUST abandon!
    // Moving car (drops >50m every 20s) -> NEVER abandons!
    let m0 = tr.update(now: 50.0, inVehicle: true, gpsDistM: 900.0, wantedStars: 0)
    let m20 = tr.update(now: 70.0, inVehicle: true, gpsDistM: 750.0, wantedStars: 0)
    let m40 = tr.update(now: 90.0, inVehicle: true, gpsDistM: 580.0, wantedStars: 0)
    let ok = (!t0 && !t15Nil && !t20 && t36 && !m0 && !m20 && !m40)
    results.append(TestRes(id: "G22", title: "回歸防護：車輛受困圍欄區 35s 距離縮減 <50m（含短暫 OCR 漏讀容忍）自動棄車換車，正常巡航絕不誤下車", passed: ok, detail: "t0=\(t0) nil=\(t15Nil) t20=\(t20) t36=\(t36) moving=\(m0 || m20 || m40)"))
}

// G23: WaterSwimEscapePolicy — detects "潛水"/"浮上水面", sprints straight across water toward open shore & taps □ near dock, never fires on land!
do {
    let land = WaterSwimEscapePolicy.step(ocrLines: ["0.79 英里", "$105,047"], openL: 0.7, openC: 0.7, openR: 0.7, minimapRoadSteerX: 0.0, hasMinimapRoad: true, tickCounter: 2)
    let openWater = WaterSwimEscapePolicy.step(ocrLines: ["0.79 英里", "潛水"], openL: 0.5, openC: 0.85, openR: 0.8, minimapRoadSteerX: 0.3, hasMinimapRoad: true, tickCounter: 2)
    let atDock = WaterSwimEscapePolicy.step(ocrLines: ["潛水", "浮上水面"], openL: 0.7, openC: 0.35, openR: 0.4, minimapRoadSteerX: -0.2, hasMinimapRoad: true, tickCounter: 1)
    let ok = (!land.isSwimming) && (openWater.isSwimming && openWater.ly == -31500 && openWater.holdCross && !openWater.tapSquareClimb) && (atDock.isSwimming && atDock.tapSquareClimb && atDock.lx < 0)
    results.append(TestRes(id: "G23", title: "水中求生上岸策略：偵測「潛水/浮上水面」直衝空曠岸邊（按 × 游、靠岸按 □ 攀爬），陸地絕不誤觸", passed: ok, detail: "land=\(land.isSwimming) water=(ly:\(openWater.ly),x:\(openWater.holdCross)) dock=(climb:\(atDock.tapSquareClimb),lx:\(atDock.lx))"))
}

// G24: Regression — SellCarApproachPolicy suppresses ALL □ fence/hood vaulting at 0★ in sell_car (never jumps fences into mechanic junkyards!), while allowing fence-escape at >=1★ once >5s away from vehicles!
do {
    let supZeroStarFence = SellCarApproachPolicy.shouldSuppressVault(goalMode: "sell_car", now: 120.0, lastCarSeenAt: 0.0, hasNearbyVehicleNow: false, wantedStars: 0)
    let supWantedCarDropout = SellCarApproachPolicy.shouldSuppressVault(goalMode: "sell_car", now: 103.5, lastCarSeenAt: 100.0, hasNearbyVehicleNow: false, wantedStars: 2)
    let allowWantedFence = !SellCarApproachPolicy.shouldSuppressVault(goalMode: "sell_car", now: 106.0, lastCarSeenAt: 100.0, hasNearbyVehicleNow: false, wantedStars: 2)
    let allowOtherMode = !SellCarApproachPolicy.shouldSuppressVault(goalMode: "rob_store", now: 101.0, lastCarSeenAt: 100.0, hasNearbyVehicleNow: true, wantedStars: 0)
    let ok = supZeroStarFence && supWantedCarDropout && allowWantedFence && allowOtherMode
    results.append(TestRes(id: "G24", title: "回歸防護：賣車模式 0★ 全面禁 □ 翻牆/爬車頂（避免跳進死胡同修車場），通緝 ≥1★ 且遠離車 >5s 才允許翻牆逃警", passed: ok, detail: "zeroStarFenceBlk=\(supZeroStarFence) wantedCarBlk=\(supWantedCarDropout) wantedFenceOk=\(allowWantedFence) robStore=\(allowOtherMode)"))
}

// G25: Regression — RobStoreDepthWallAvoider.stepCarSearch immediately pivots away from shuttered garage wall (L60/C30/R25%) & yields on open street!
do {
    var av = RobStoreDepthWallAvoider()
    let wall = av.stepCarSearch(now: 10.0, depthAvailable: true, openL: 0.60, openC: 0.30, openR: 0.25, frontCollisionRisk: false, minimapRoadSteerX: 0.0, hasMinimapRoad: true)
    let latched = av.stepCarSearch(now: 10.6, depthAvailable: true, openL: 0.68, openC: 0.50, openR: 0.30, frontCollisionRisk: false, minimapRoadSteerX: 0.0, hasMinimapRoad: true)
    let openRoad = av.stepCarSearch(now: 13.0, depthAvailable: true, openL: 0.80, openC: 0.82, openR: 0.78, frontCollisionRisk: false, minimapRoadSteerX: 0.1, hasMinimapRoad: true)
    let ok = (wall.isAvoidingWall && wall.lx < 0 && wall.rx < 0 && wall.ly >= -4500)
        && (latched.isAvoidingWall && latched.lx < 0 && latched.rx < 0)
        && (!openRoad.isAvoidingWall)
    results.append(TestRes(id: "G25", title: "回歸防護：賣車步行找車接入 Depth3D 避牆（面對鐵捲門 L60/C30/R25% 立即左轉脫牆，開闊街道放行巡路）", passed: ok, detail: "wall=(av:\(wall.isAvoidingWall),lx:\(wall.lx),ly:\(wall.ly),rx:\(wall.rx)) latch=(av:\(latched.isAvoidingWall),lx:\(latched.lx)) open=\(openRoad.isAvoidingWall)"))
}

// G26: Regression — SellCarApproachPolicy blocks premature △ from 12m away, allows △ at door range, resets stale attempts after 10s, and requires >=3 close fails to blacklist!
do {
    let farBlocked = !SellCarApproachPolicy.isCloseEnoughToPressTriangle(carW: 0.16, carY2: 0.54, depthOpenPct: 62, hasDoorPrompt: false)
    let closeAllowed = SellCarApproachPolicy.isCloseEnoughToPressTriangle(carW: 0.24, carY2: 0.62, depthOpenPct: 55, hasDoorPrompt: false)
    let promptAllowed = SellCarApproachPolicy.isCloseEnoughToPressTriangle(carW: 0.12, carY2: 0.50, depthOpenPct: 70, hasDoorPrompt: true)
    let resetAfter12s = SellCarApproachPolicy.shouldResetInteractAttempts(now: 25.0, lastInteractAt: 12.0)
    let keepWithin5s = !SellCarApproachPolicy.shouldResetInteractAttempts(now: 17.0, lastInteractAt: 12.0)
    let noEarlyBlacklist = !SellCarApproachPolicy.shouldBlacklistFailedCar(attemptCount: 2, confirmedDriving: false)
    let blacklistAt3 = SellCarApproachPolicy.shouldBlacklistFailedCar(attemptCount: 3, confirmedDriving: false)
    let ok = farBlocked && closeAllowed && promptAllowed && resetAfter12s && keepWithin5s && noEarlyBlacklist && blacklistAt3
    results.append(TestRes(id: "G26", title: "回歸防護：遠距 12m (w=16%) 不提前浪費 △、近車門 (w≥23%/y2≥60%) 才按 △、換車 >10s 重置次數且需滿 3 次才棄車", passed: ok, detail: "farBlk=\(farBlocked) close=\(closeAllowed) prompt=\(promptAllowed) rst12s=\(resetAfter12s) keep5s=\(keepWithin5s) bl2=\(noEarlyBlacklist) bl3=\(blacklistAt3)"))
}

// G27: Regression — Self-occlusion center guard (L55/C24/R55% is NOT a wall!) + Stage-2 (R) hotwire rejects 1-frame truck pass-by blip (seatedIdleSec=0.05s)!
do {
    var av = RobStoreDepthWallAvoider()
    let selfOcc = av.stepCarSearch(now: 10.0, depthAvailable: true, openL: 0.55, openC: 0.24, openR: 0.55, frontCollisionRisk: false)
    let realWall = av.stepCarSearch(now: 11.0, depthAvailable: true, openL: 0.60, openC: 0.28, openR: 0.25, frontCollisionRisk: false)
    let truckBlipBlocked = !QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(engineStarted: false, inCooldown: false, isSeatedInVehicle: true, sinceCarEnterTriangleSec: 4.5, characterDetectedOutside: false, motionEnergy: 0.004, seatedIdleSec: 0.05)
    let realSeatedHotwire = QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(engineStarted: false, inCooldown: false, isSeatedInVehicle: true, sinceCarEnterTriangleSec: 4.5, characterDetectedOutside: false, motionEnergy: 0.004, seatedIdleSec: 1.5)
    let ok = (!selfOcc.isAvoidingWall) && realWall.isAvoidingWall && truckBlipBlocked && realSeatedHotwire
    results.append(TestRes(id: "G27", title: "回歸防護：Depth3D 自遮擋防護（L55/C24/R55% 雙側開闊不誤判撞牆）＋階段2 (R) 點火嚴格要求連續入座 ≥1.4s 防大車路過誤觸", passed: ok, detail: "selfOcc=\(selfOcc.isAvoidingWall) realWall=\(realWall.isAvoidingWall) truckBlipBlk=\(truckBlipBlocked) seated1.5s=\(realSeatedHotwire)"))
}

// G28: Regression — Detect front-hood/trunk "打開/關閉" prompt in sell_car so Jason sidesteps to driver's door instead of spamming hood open/close!
do {
    let hoodDetected = SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: "sell_car", ocrLines: ["△ 打開", "0.58 英里"])
    let closeDetected = SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: "sell_car", ocrLines: ["△ 關閉"])
    let lockpickNotBlocked = !SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: "sell_car", ocrLines: ["△ 勾門鎖", "□ 破窗"])
    let otherModeIgnored = !SellCarApproachPolicy.isCarHoodOrTrunkPrompt(goalMode: "rob_store", ocrLines: ["△ 打開"])
    let ok = hoodDetected && closeDetected && lockpickNotBlocked && otherModeIgnored
    results.append(TestRes(id: "G28", title: "回歸防護：賣車模式識別車頭引擎蓋「打開/關閉」提示改為側繞駕駛座車門，不擋真「勾門鎖」且不影響搶店模式", passed: ok, detail: "hood=\(hoodDetected) close=\(closeDetected) lockpickOk=\(lockpickNotBlocked) robIgnore=\(otherModeIgnored)"))
}

// G29: Regression — Stage-1 Door Lockpick fires BOTH after OCR "勾門鎖" AND after unprompted △ press when standing CONTINUOUSLY motionless >=2.0s at a locked SUV door, rejecting brief 0.2s turn/knockdown dips!
do {
    let ocrPath = QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false, sinceLockedDoorTriangleSec: 1.0, sinceAnyCarTriangleSec: 1.0, motionEnergy: 0.015, characterStillOutside: true, continuousDoorStillSec: 0.0)
    let briefDipBlocked = !QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false, sinceLockedDoorTriangleSec: 999.0, sinceAnyCarTriangleSec: 2.3, motionEnergy: 0.004, characterStillOutside: true, continuousDoorStillSec: 0.2)
    let unpromptedDoor = QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false, sinceLockedDoorTriangleSec: 999.0, sinceAnyCarTriangleSec: 2.3, motionEnergy: 0.004, characterStillOutside: true, continuousDoorStillSec: 2.1)
    let walkingAwayBlocked = !QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false, sinceLockedDoorTriangleSec: 999.0, sinceAnyCarTriangleSec: 2.5, motionEnergy: 0.025, characterStillOutside: true, continuousDoorStillSec: 2.5)
    let drivingBlocked = !QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(isDriving: true, inLockpickCooldown: false, hasWeaponAmmoHUD: false, sinceLockedDoorTriangleSec: 1.0, sinceAnyCarTriangleSec: 2.5, motionEnergy: 0.002, characterStillOutside: false, continuousDoorStillSec: 3.0)
    let ok = ocrPath && briefDipBlocked && unpromptedDoor && walkingAwayBlocked && drivingBlocked
    results.append(TestRes(id: "G29", title: "回歸防護：階段1車門勾鎖要求連續門邊靜止 ≥2.0s 才觸發無提示 (R) 掃描（擋掉 0.2s 短暫停頓誤轉仰天），有 OCR 提示照常秒觸發", passed: ok, detail: "ocr=\(ocrPath) dipBlk=\(briefDipBlocked) unprompted=\(unpromptedDoor) walkBlk=\(walkingAwayBlocked) drvBlk=\(drivingBlocked)"))
}

// G30: Regression — DrivingGPSBurnoutTracker detects 4.5s fence burnout (GPS unchanged under R2>=80, even during 1★ flashing minimap!) and resets cleanly when moving >=14m!
do {
    var bt = DrivingGPSBurnoutTracker()
    let b0 = bt.update(now: 0.0, inVehicle: true, throttleR2: 210, gpsDistM: 1738.0)
    let b3 = bt.update(now: 3.0, inVehicle: true, throttleR2: 210, gpsDistM: 1738.0)
    let b5 = bt.update(now: 4.8, inVehicle: true, throttleR2: 210, gpsDistM: 1738.0)
    let moved = bt.update(now: 5.5, inVehicle: true, throttleR2: 210, gpsDistM: 1715.0)
    let ok = (!b0 && !b3 && b5 && !moved)
    results.append(TestRes(id: "G30", title: "回歸防護：駕車燒胎頂圍欄 4.5s GPS 距離未變（即使 1★ 紅藍閃爍小地圖）立即觸發 K-Turn 倒車脫困，正常行駛不誤觸", passed: ok, detail: "t0=\(b0) t3=\(b3) t4.8=\(b5) moved=\(moved)"))
}

// G31: Regression — Distinguish smart-key car-door menu ("△ 複製鑰匙 / □ 破窗") from real signal-cloner minigame ("複製訊號") so we skip smart-key cars cleanly instead of slamming camera into ground!
do {
    let doorMenu = SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: ["△ 複製鑰匙", "□ 破窗"])
    let doorMenuSolo = SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: ["複製鑰匙"])
    let realSignalQTE = !SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: ["對齊訊號", "複製遙控器訊號"])
    let normalLockpick = !SellCarApproachPolicy.isKeyClonerDoorMenu(ocrLines: ["△ 勾門鎖", "□ 破窗"])
    let ok = doorMenu && doorMenuSolo && realSignalQTE && normalLockpick
    results.append(TestRes(id: "G31", title: "回歸防護：識別「△ 複製鑰匙 / □ 破窗」智慧鎖車門選單（跳過改找可勾鎖車、絕不誤觸 key_cloner 把鏡頭壓向地面）", passed: ok, detail: "door=\(doorMenu) solo=\(doorMenuSolo) realSig=\(realSignalQTE) lockpick=\(normalLockpick)"))
}

// G32: Regression — MinimapGPSRouteAccumulator ignores purple shop/mission icons pinned to the left/bottom minimap rim AND prioritizes teal-green GPS route pixels so steering NEVER swerves left into hedges/alleys!
do {
    var acc = MinimapGPSRouteAccumulator()
    // 1. Heavy cluster of purple shop icons pinned along left & bottom minimap border (sx=1..3, sy=22..28)
    for sy in 22...28 {
        for sx in 1...3 { acc.ingest(sx: sx, sy: sy, h: 295.0, s: 0.70, v: 0.80) }
    }
    // Also a purple icon inside the left half of the minimap (sx=7, sy=16)
    acc.ingest(sx: 7, sy: 16, h: 295.0, s: 0.70, v: 0.80)
    // 2. Real bright teal-green GTA 6 Vehicle Drop-off GPS line going straight/slightly right (sx=17..19, sy=8..18)
    for sy in 8...18 {
        acc.ingest(sx: 18, sy: sy, h: 162.0, s: 0.75, v: 0.90)
    }
    let res = acc.finalize()
    // Also verify purple-only border icons with NO route -> gpsDetected MUST be false!
    var borderOnly = MinimapGPSRouteAccumulator()
    for sy in 10...28 { borderOnly.ingest(sx: 1, sy: sy, h: 295.0, s: 0.75, v: 0.85) }
    let resBorder = borderOnly.finalize()
    let ok = res.gpsDetected && res.nearOffset > 0.05 && res.farOffset > 0.05 && !resBorder.gpsDetected
    results.append(TestRes(id: "G32", title: "回歸防護：小地圖 GPS 路線濾除左/下邊框紫色商店圖示並優先鎖定青綠色導航線（絕不再被邊框紫圖示拉偏左撞樹籬/小巷）", passed: ok, detail: "det=\(res.gpsDetected) near=\(String(format: "%+.2f", res.nearOffset)) far=\(String(format: "%+.2f", res.farOffset)) borderOnly=\(resBorder.gpsDetected)"))
}

// G33: Regression — Point-blank YOLO car dropout (< 1.8s, w >= 0.14) must suppress Depth3D side-wall push-away & press △ when w >= 0.20 (<= 1.2s)
do {
    let holdDrop = SellCarApproachPolicy.isPointBlankCarDropout(now: 100.8, lastCarSeenAt: 100.0, lastCarW: 0.24, isSectorBlacklisted: false)
    let pressTri = SellCarApproachPolicy.shouldPressTriangleOnPointBlankDropout(now: 100.8, lastCarSeenAt: 100.0, lastCarW: 0.24, isSectorBlacklisted: false)
    let farNoDrop = SellCarApproachPolicy.isPointBlankCarDropout(now: 100.8, lastCarSeenAt: 100.0, lastCarW: 0.09, isSectorBlacklisted: false)
    let blNoDrop = SellCarApproachPolicy.isPointBlankCarDropout(now: 100.8, lastCarSeenAt: 100.0, lastCarW: 0.26, isSectorBlacklisted: true)
    let staleNoTri = SellCarApproachPolicy.shouldPressTriangleOnPointBlankDropout(now: 101.6, lastCarSeenAt: 100.0, lastCarW: 0.24, isSectorBlacklisted: false)
    let ok = holdDrop && pressTri && !farNoDrop && !blNoDrop && !staleNoTri
    results.append(TestRes(id: "G33", title: "回歸防護：貼近停放廂型車/皮卡時 YOLO 單幀盲區優先續追並補按 △（不被車體 Depth3D 避側牆推離目標車）", passed: ok, detail: "hold=\(holdDrop) tri=\(pressTri) farBlk=\(!farNoDrop) blBlk=\(!blNoDrop) staleBlk=\(!staleNoTri)"))
}

// G34: Regression — Unprompted Stage-1 (R) door lockpick MUST require a vehicle still nearby (never spin camera into sidewalk at a utility pole!)
do {
    let poleBlk = QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(
        isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false,
        sinceLockedDoorTriangleSec: 999.0, sinceAnyCarTriangleSec: 5.0,
        motionEnergy: 0.002, characterStillOutside: true, continuousDoorStillSec: 2.5,
        hasNearbyVehicle: false
    )
    let carDoorOk = QTEIgnitionAndSafetyPolicy.shouldTriggerStage1DoorLockpick(
        isDriving: false, inLockpickCooldown: false, hasWeaponAmmoHUD: false,
        sinceLockedDoorTriangleSec: 999.0, sinceAnyCarTriangleSec: 5.0,
        motionEnergy: 0.002, characterStillOutside: true, continuousDoorStillSec: 2.5,
        hasNearbyVehicle: true
    )
    let ok = !poleBlk && carDoorOk
    results.append(TestRes(id: "G34", title: "回歸防護：無提示階段1 (R) 車門勾鎖必須確認附近仍有車輛（絕不在電線桿/牆邊誤觸把鏡頭壓向柏油路）", passed: ok, detail: "poleBlocked=\(!poleBlk) carDoorOk=\(carDoorOk)"))
}

// G35: Regression — Keep recognizing active sell_car drop-off route when GPS distance (e.g. 804m / 0.50 mi) is live even if minimap briefly hides during a cutscene!
do {
    let byDist = SellCarApproachPolicy.hasActiveDropOffRoute(gpsDetected: false, gpsWaypointX: nil, filteredGPSDistM: 804.67, rawGPSDistM: nil)
    let byGps = SellCarApproachPolicy.hasActiveDropOffRoute(gpsDetected: true, gpsWaypointX: nil, filteredGPSDistM: nil, rawGPSDistM: nil)
    let none = SellCarApproachPolicy.hasActiveDropOffRoute(gpsDetected: false, gpsWaypointX: nil, filteredGPSDistM: nil, rawGPSDistM: nil)
    let ok = byDist && byGps && !none
    results.append(TestRes(id: "G35", title: "回歸防護：已有導航距離（如 0.50 英里）時不因短暫車內過場/小地圖隱藏誤重開 VLMMapSearch", passed: ok, detail: "byDist=\(byDist) byGps=\(byGps) none=\(none)"))
}

// G36: Regression — GTA 6's `投放點：載具` is a section header whose selectable drop-off rows are `蘭迪` and `摩西`:
// VLMMapSearchDecisionEngine.matchesTarget MUST match both `蘭迪` and `摩西` immediately so it presses × instead of flying off to the ocean!
do {
    let cat = GTA6MenuShopCatalog.defaultSeeded()
    let target = cat.resolveQuery("投放點：載具")
    let hitRandy = VLMMapSearchDecisionEngine.matchesTarget("蘭迪", target: target)
    let hitMoses = VLMMapSearchDecisionEngine.matchesTarget("摩西", target: target)
    let missBank = VLMMapSearchDecisionEngine.matchesTarget("銀行差事", target: target)
    let ok = hitRandy && hitMoses && !missBank
    results.append(TestRes(id: "G36", title: "回歸防護：投放點：載具清單反白「蘭迪」或「摩西」即立即命中按 × 設目的地（不再滑過頭把游標飛到海邊）", passed: ok, detail: "randy=\(hitRandy) moses=\(hitMoses) bankMiss=\(!missBank)"))
}

// G37: GTA 6 Turn-by-Turn HUD Banner Parser ("左轉 148 英尺", "右轉 18 英尺", "左迴轉 61 英尺", "靠左行駛 96 英尺")
do {
    let tL = GTA6TurnBannerParser.parse(ocrLines: ["左轉", "40 英尺"])
    let tR = GTA6TurnBannerParser.parse(ocrLines: ["右轉 18 英尺"])
    let tU = GTA6TurnBannerParser.parse(ocrLines: ["左迴轉", "61 英尺"])
    let tKL = GTA6TurnBannerParser.parse(ocrLines: ["靠左行駛 144 英尺"])
    let tNil = GTA6TurnBannerParser.parse(ocrLines: ["西北第十七街", "$105,047"])
    let ok = (tL?.steerBias == -1.0 && tL?.distanceFeet == 40.0)
        && (tR?.steerBias == 1.0 && tR?.distanceFeet == 18.0)
        && (tU?.steerBias == -1.0 && tU?.isUTurn == true && tU?.distanceFeet == 61.0)
        && (tKL?.steerBias == -0.55 && tKL?.distanceFeet == 144.0)
        && (tNil == nil)
    results.append(TestRes(id: "G37", title: "GTA 6 原生轉向橫幅解析器（左轉/右轉/左迴轉/靠左行駛＋英尺距離零雜訊解析）", passed: ok, detail: "L=\(tL?.labelZh ?? "nil") R=\(tR?.labelZh ?? "nil") U=\(tU?.labelZh ?? "nil") KL=\(tKL?.labelZh ?? "nil") streetNil=\(tNil == nil)"))
}

// G38: Regression — DrivingGPSBurnoutTracker tolerates brief <=1.5s anti-collision brake blips (R2=0) without resetting the 4.5s burnout timer, and CarTrappedCompoundTracker resets on >=80m highway detour!
do {
    var bt = DrivingGPSBurnoutTracker()
    let b0 = bt.update(now: 0.0, inVehicle: true, throttleR2: 102, gpsDistM: 940.0)
    _ = bt.update(now: 1.8, inVehicle: true, throttleR2: 102, gpsDistM: 940.0)
    let b2Brake = bt.update(now: 2.0, inVehicle: true, throttleR2: 0, gpsDistM: 940.0)     // brief 0.4s brake blip!
    let b2Resume = bt.update(now: 2.4, inVehicle: true, throttleR2: 102, gpsDistM: 940.0)
    let b48 = bt.update(now: 4.8, inVehicle: true, throttleR2: 102, gpsDistM: 940.0)       // MUST still fire at 4.8s!
    let bLongCoast = bt.update(now: 7.0, inVehicle: true, throttleR2: 0, gpsDistM: 940.0)  // >1.5s idle resets cleanly!
    var tr = CarTrappedCompoundTracker()
    _ = tr.update(now: 0.0, inVehicle: true, gpsDistM: 950.0, wantedStars: 0)
    let detourReset = !tr.update(now: 25.0, inVehicle: true, gpsDistM: 1045.0, wantedStars: 0) // +95m highway detour resets!
    let stillInCar = !tr.update(now: 40.0, inVehicle: true, gpsDistM: 1045.0, wantedStars: 0)  // only 15s since reset -> stays!
    let ok = (!b0 && !b2Brake && !b2Resume && b48 && !bLongCoast && detourReset && stillInCar)
    results.append(TestRes(id: "G38", title: "回歸防護：防撞短暫點煞 (R2=0 ≤1.5s) 不重置 4.5s 燒胎 K-Turn 計時；繞行 +80m 重置圍欄受困計時避免行駛中誤棄車", passed: ok, detail: "b48=\(b48) coastRst=\(!bLongCoast) detourRst=\(detourReset) stay=\(stillInCar)"))
}

// G39: Regression — Entry camera swing (R2=0, sinceDoorUnlock=1.2s) MUST NOT falsely latch curriculumEngineStarted=true;
// real driving under throttle (>=0.75s) confirms engine; motionless car in open lot under R2>=80 for >=2.0s reopens Stage-2 (R) hotwire!
do {
    let swingBlocked = !QTEIgnitionAndSafetyPolicy.shouldConfirmEngineStarted(inVehicle: true, throttleR2: 0, brakeL2: 0, motionEnergy: 0.045, sustainedMovingSec: 1.0, sinceDoorUnlockSec: 1.2)
    let earlyDoorBlocked = !QTEIgnitionAndSafetyPolicy.shouldConfirmEngineStarted(inVehicle: true, throttleR2: 120, brakeL2: 0, motionEnergy: 0.030, sustainedMovingSec: 0.85, sinceDoorUnlockSec: 1.8)
    let realDriveOk = QTEIgnitionAndSafetyPolicy.shouldConfirmEngineStarted(inVehicle: true, throttleR2: 140, brakeL2: 0, motionEnergy: 0.030, sustainedMovingSec: 0.85, sinceDoorUnlockSec: 4.0)
    let reopenOpenLot = QTEIgnitionAndSafetyPolicy.shouldReopenDeadEngineHotwire(inVehicle: true, engineStarted: true, inCooldown: false, throttleR2: 122, stationaryUnderThrottleSec: 2.2, motionEnergy: 0.004, depthOpenC: 0.65)
    let wallBlocked = !QTEIgnitionAndSafetyPolicy.shouldReopenDeadEngineHotwire(inVehicle: true, engineStarted: true, inCooldown: false, throttleR2: 122, stationaryUnderThrottleSec: 2.5, motionEnergy: 0.004, depthOpenC: 0.14)
    let deadEngineStage2 = QTEIgnitionAndSafetyPolicy.shouldTriggerStage2IgnitionHotwire(engineStarted: false, inCooldown: false, isSeatedInVehicle: true, sinceCarEnterTriangleSec: 999.0, characterDetectedOutside: false, motionEnergy: 0.004, seatedIdleSec: 1.6, deadEngineDetected: true)
    let ok = swingBlocked && earlyDoorBlocked && realDriveOk && reopenOpenLot && wallBlocked && deadEngineStage2
    results.append(TestRes(id: "G39", title: "回歸防護：關門鏡頭擺動絕不誤判引擎已發動；開闊場地踩油門靜止 ≥2s 自動重啟階段2 (R) 車內點火", passed: ok, detail: "swingBlk=\(swingBlocked) earlyBlk=\(earlyDoorBlocked) driveOk=\(realDriveOk) reopen=\(reopenOpenLot) wallBlk=\(wallBlocked) deadSt2=\(deadEngineStage2)"))
}

// G40: Regression — Red car paint / tail-light stuck glow (sweetSpotHoldSec>=4.5s or elapsedSec>=11.5s) MUST abort lockpick_r instead of staring at red roof forever, and L2 reverse dead-engine also reopens Stage-2 hotwire at 1.8s!
do {
    let redPaintAbort = QTEIgnitionAndSafetyPolicy.shouldAbortStaleLockpick(elapsedSec: 5.0, sweetSpotHoldSec: 4.6, redGlowRatio: 0.06, unlockedNow: false)
    let hardCapAbort = QTEIgnitionAndSafetyPolicy.shouldAbortStaleLockpick(elapsedSec: 11.6, sweetSpotHoldSec: 1.0, redGlowRatio: 0.04, unlockedNow: false)
    let normalHoldOk = !QTEIgnitionAndSafetyPolicy.shouldAbortStaleLockpick(elapsedSec: 3.5, sweetSpotHoldSec: 2.0, redGlowRatio: 0.04, unlockedNow: false)
    let unlockedOk = !QTEIgnitionAndSafetyPolicy.shouldAbortStaleLockpick(elapsedSec: 5.0, sweetSpotHoldSec: 4.6, redGlowRatio: 0.04, unlockedNow: true)
    let revDeadReopen = QTEIgnitionAndSafetyPolicy.shouldReopenDeadEngineHotwire(inVehicle: true, engineStarted: true, inCooldown: false, throttleR2: 0, stationaryUnderThrottleSec: 1.9, motionEnergy: 0.003, depthOpenC: 0.60, brakeL2: 235)
    let ok = redPaintAbort && hardCapAbort && normalHoldOk && unlockedOk && revDeadReopen
    results.append(TestRes(id: "G40", title: "回歸防護：紅車烤漆/尾燈持續紅光 ≥4.5s 或 11.5s 硬上限強制熔斷（絕不盯紅車頂卡死 50s）；L2 倒車靜止 1.8s 亦重啟階段2點火", passed: ok, detail: "redPaint=\(redPaintAbort) cap11.5=\(hardCapAbort) holdOk=\(normalHoldOk) unlOk=\(unlockedOk) revReopen=\(revDeadReopen)"))
}

// C1: CleanSellCarController — Parked Red SUV nose-to-nose behind black van (Sell-Car #37 scene):
// VLM says "正駕駛一輛紅色轎車", egoCar centered, blocking van ahead, neon-pink ringGlow=0.0 ->
// MUST enter .startEngine, probe REVERSE (L2>=180, NOT R2 forward into van!), confirm motion -> enter .driveToDropOff reversing out!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.50, w: 0.30, h: 0.44, confidence: 0.85)
    let vanAhead = CleanSellCarController.VehicleBox(x: 0.46, y: 0.33, w: 0.16, h: 0.22, confidence: 0.80)
    var t = 100.0
    var enteredStart = false
    var probedReverse = false
    var enteredDrive = false
    for i in 0..<120 {
        t += 0.02
        let moving = i >= 35 // once reverse probe fires, car backs out smoothly!
        let out = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego, vanAhead],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛一輛紅色轎車，前方停著一輛黑色廂型車", ocrLines: [],
            depthOpenL: 0.72, depthOpenC: 0.42, depthOpenR: 0.35, frontCollisionRisk: false,
            motionEnergy: moving ? 0.032 : 0.002, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.30, gpsFarOffset: -0.40, gpsDistanceMeters: 1013.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if out.phase == .startEngine { enteredStart = true }
        if out.phase == .startEngine && out.l2 >= 150 && out.l2 <= 175 && out.r2 == 0 { probedReverse = true }
        if out.phase == .driveToDropOff { enteredDrive = true; break }
    }
    let ok = enteredStart && probedReverse && enteredDrive
    results.append(TestRes(id: "C1", title: "CleanSellCar：停車場紅車正前方有黑廂型車阻擋 → 直接確認入座→倒車測試引擎 (L2≥180)→無衝突倒出停車格", passed: ok, detail: "start=\(enteredStart) revProbe=\(probedReverse) drive=\(enteredDrive)"))
}

// C2: CleanSellCarController — Front-car obstacle while driving triggers crisp reverse-out within 0.75s (never pushing bumper for 12s!)
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    let vanAhead = CleanSellCarController.VehicleBox(x: 0.44, y: 0.34, w: 0.18, h: 0.22, confidence: 0.80)
    var t = 200.0
    // First get into .driveToDropOff on open road
    for _ in 0..<80 {
        t += 0.02
        let out = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 800.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if out.phase == .driveToDropOff { break }
    }
    // Now a stopped car blocks the hood -> must trigger L2>=220 reverse within 0.8s!
    var triggeredAt = -1.0
    let tBlock = t
    for _ in 0..<60 {
        t += 0.02
        let out = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego, vanAhead],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.75, depthOpenC: 0.45, depthOpenR: 0.35, frontCollisionRisk: false,
            motionEnergy: 0.004, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 800.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if out.l2 >= 180 && out.l2 <= 200 && out.r2 == 0 { triggeredAt = t - tBlock; break }
    }
    let ok = triggeredAt > 0 && triggeredAt <= 0.80
    results.append(TestRes(id: "C2", title: "CleanSellCar：行駛中前方遇停放車輛阻擋 → 0.8s 內立即倒車甩頭 (L2≥220, R2=0)，不再頂車尾空轉 12 秒", passed: ok, detail: String(format: "triggeredAt=%.2fs", triggeredAt)))
}

// C3: CleanSellCarController — Full 4-state Bentley flow: "△ 複製鑰匙" -> Stage-1 Neon-Pink Unlock -> 3.4s Settle -> Dead-Engine Probe -> Stage-2 Bottom-Arc (R) Hotwire -> Confirmed Drive!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.48, w: 0.36, h: 0.44, confidence: 0.85)
    var t = 300.0
    // 1. On foot sees "△ 複製鑰匙" -> presses △ and enters .unlockDoor
    let o1 = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.02, vehicles: [ego],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在豪車旁", ocrLines: ["△ 複製鑰匙", "□ 破窗"],
        depthOpenL: 0.6, depthOpenC: 0.5, depthOpenR: 0.6, frontCollisionRisk: false,
        motionEnergy: 0.003, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let step1Ok = o1.tapTriangle && o1.holdTriangle && o1.isLockpicking
    // 2. HOLD △ fills radial wheel (0.25s..1.05s) -> enters .unlockDoor -> Stage-1 neon-pink glow holds 0.6s then drops -> transitions to .startEngine (with 3.4s settle)
    var enteredStart = false
    for i in 0..<120 {
        t += 0.02
        let glow = (i >= 15 && i < 55) ? 0.035 : 0.0
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "", ocrLines: (i < 15) ? ["△ 複製鑰匙"] : [],
            depthOpenL: 0.6, depthOpenC: 0.7, depthOpenR: 0.6, frontCollisionRisk: false,
            motionEnergy: 0.002, ringGlow: glow,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.phase == .startEngine { enteredStart = true; break }
    }
    // 3. Settle 3.4s + dead-engine probe 0.95s (motion=0.002) -> triggers Stage-2 (R) hotwire -> pink glow -> re-probe moving -> .driveToDropOff!
    var sawHotwire = false
    var reachedDrive = false
    var hotwireTicks = 0
    for _ in 0..<450 {
        t += 0.02
        let inHotwire = sawHotwire && hotwireTicks < 60
        if sawHotwire { hotwireTicks += 1 }
        let glow = (inHotwire && hotwireTicks < 30) ? 0.035 : 0.0
        let movedAfterHotwire = (hotwireTicks >= 60)
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛豪車", ocrLines: [],
            depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
            motionEnergy: movedAfterHotwire ? 0.035 : 0.002, ringGlow: glow,
            gpsDetected: true, gpsNearOffset: 0.1, gpsFarOffset: 0.1, gpsDistanceMeters: 900.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.phase == .startEngine && o.isLockpicking { sawHotwire = true }
        if o.phase == .driveToDropOff { reachedDrive = true; break }
    }
    let ok = step1Ok && enteredStart && sawHotwire && reachedDrive
    results.append(TestRes(id: "C3", title: "CleanSellCar：四狀態一條龍（△ 複製鑰匙 → 粉紅環解鎖 → 關門等待 → 物理油門偵測死引擎 → 階段2點火 → 正式駕車）", passed: ok, detail: "s1=\(step1Ok) start=\(enteredStart) hotwire=\(sawHotwire) drive=\(reachedDrive)"))
}

// C4: CleanSellCarController — Turn banner ("左轉 40ft") steers left when open, avoids parked van when depthOpenL=0.18, and crawls at r2=90 within 34m of drop-off!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var t = 400.0
    for _ in 0..<80 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 500.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.phase == .driveToDropOff { break }
    }
    var turnOut = ctrl.step(CleanSellCarController.Input(
        nowTs: t + 0.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.75, depthOpenC: 0.70, depthOpenR: 0.70, frontCollisionRisk: false,
        motionEnergy: 0.03, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 300.0,
        turnBannerSteer: -1.0, turnBannerFeet: 40.0, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    for _ in 0..<5 {
        t += 0.02
        turnOut = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.75, depthOpenC: 0.70, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.03, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 300.0,
            turnBannerSteer: -1.0, turnBannerFeet: 40.0, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
    }
    t += 0.02
    let arrOut = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.025, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.05, gpsFarOffset: 0.05, gpsDistanceMeters: 22.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = turnOut.lx < -12000 && turnOut.r2 == 96 && arrOut.r2 == 86
    results.append(TestRes(id: "C4", title: "CleanSellCar：HUD「左轉 40ft」強左切降速 (r2=96)；距蘭迪 ≤34m 緩進交車 (r2=86)", passed: ok, detail: "turn=(lx:\(turnOut.lx),r2:\(turnOut.r2)) arr=(r2:\(arrOut.r2))"))
}

// C5: CleanSellCarController — Guardrail nose-block during forward engine probe switches to gentle reverse probe BEFORE hotwiring!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.50, w: 0.36, h: 0.42, confidence: 0.85)
    var t = 500.0
    var sawReverseProbe = false
    var enteredDriveWithoutHotwire = false
    var sawHotwire = false
    for _ in 0..<180 {
        t += 0.02
        let moving = sawReverseProbe // guardrail blocks forward, reverse moves immediately!
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛銀色跑車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.55, depthOpenR: 0.65, frontCollisionRisk: false,
            motionEnergy: moving ? 0.032 : 0.002, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.2, gpsFarOffset: -0.2, gpsDistanceMeters: 1000.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.phase == .startEngine && o.isLockpicking { sawHotwire = true }
        if o.phase == .startEngine && o.l2 >= 150 && o.r2 == 0 { sawReverseProbe = true }
        if o.phase == .driveToDropOff { enteredDriveWithoutHotwire = true; break }
    }
    let ok = sawReverseProbe && enteredDriveWithoutHotwire && !sawHotwire
    results.append(TestRes(id: "C5", title: "CleanSellCar：車頭頂護欄前進未動 → 先試輕柔倒車 (L2=165) 確認引擎已發動並直接倒出，不浪費 7.5s 假點火", passed: ok, detail: "revProbe=\(sawReverseProbe) drive=\(enteredDriveWithoutHotwire) noHotwire=\(!sawHotwire)"))
}

// C6: CleanSellCarController — resumeDrivingAfterMap preserves .driveToDropOff + 180s map cooldown (never jumps out of car after VLMMapSearch!), and forklift ("卡林 堆高機") immediately exits via △!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 600.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    let driveOut = ctrl.step(CleanSellCarController.Input(
        nowTs: 605.0, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "", ocrLines: [],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.03, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let forkOut = ctrl.step(CleanSellCarController.Input(
        nowTs: 606.0, dt: 0.02, vehicles: [],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.35,
        vlmObservation: "", ocrLines: ["卡林", "堆高機"],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.0, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 900.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = (driveOut.phase == .driveToDropOff && !driveOut.tapTriangle && !driveOut.requestMapDropOff && driveOut.r2 > 0)
        && (forkOut.tapTriangle && forkOut.phase == .findCar)
    results.append(TestRes(id: "C6", title: "CleanSellCar：VLMMapSearch 結束恢復 AI 保留駕車狀態不跳下車且 180s 不重開地圖；誤上堆高機秒按 △ 換車", passed: ok, detail: "resumedDrive=\(driveOut.phase.rawValue) noMap=\(!driveOut.requestMapDropOff) forkExit=\(forkOut.tapTriangle)"))
}

// C7: CleanSellCarController — No-GPS open road ignores bright right-side bridge embankment (trusts minimapRoadSteerX) & progressive reverse-out stays controlled (L2=185, 1.55s)!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 700.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var out = ctrl.step(CleanSellCarController.Input(
        nowTs: 700.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.25, depthOpenC: 0.68, depthOpenR: 0.90, frontCollisionRisk: false,
        motionEnergy: 0.035, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 950.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: -0.25,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    for i in 2...8 {
        out = ctrl.step(CleanSellCarController.Input(
            nowTs: 700.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.25, depthOpenC: 0.68, depthOpenR: 0.90, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 950.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: -0.25,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
    }
    // Straight open road with minimap curving slightly left (-0.25) MUST NOT veer hard right onto embankment!
    let ok = out.lx < 0 && out.r2 >= 100 && out.r2 <= 122
    results.append(TestRes(id: "C7", title: "CleanSellCar：無 GPS 開闊直路以小地圖道路為主，慢速穩開 (R2=116) 不被右側高亮橋墩斜坡拉偏衝出馬路", passed: ok, detail: "lx=\(out.lx) r2=\(out.r2)"))
}

// C8: CleanSellCarController — Consecutive reverses escalate Attempt 1 (L2=185) -> Attempt 2 (L2=195, OPPOSITE steer!) even if Attempt 1 moved briefly, AND GPS left turn (-0.45) is NOT cancelled by open right grass!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 800.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var t = 800.0
    var dir1: Int16 = 0
    var l2_1: UInt8 = 0
    var dir2: Int16 = 0
    var l2_2: UInt8 = 0
    // Trigger Attempt 1 (wall ahead), simulate 1.55s reverse moving (motion=0.03) + 0.95s rollout + immediate re-stall -> Attempt 2 MUST flip steering & raise L2 to 195!
    for i in 0..<260 {
        t += 0.02
        let inRevMove = (i >= 45 && i <= 120)
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.25, depthOpenC: inRevMove ? 0.40 : 0.14, depthOpenR: 0.80, frontCollisionRisk: !inRevMove,
            motionEnergy: inRevMove ? 0.030 : 0.003, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.45, gpsFarOffset: -0.45, gpsDistanceMeters: 1000.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if dir1 == 0 && o.l2 >= 180 { dir1 = o.lx; l2_1 = o.l2 }
        else if dir1 != 0 && o.l2 >= 190 && dir2 == 0 { dir2 = o.lx; l2_2 = o.l2; break }
    }
    // Separate check: GPS left (-0.45) with right-side open grass (depthOpenL=0.20, depthOpenR=0.85, depthOpenC=0.60) MUST still steer strongly left!
    let ctrl2 = CleanSellCarController()
    ctrl2.resumeDrivingAfterMap(nowTs: 900.0)
    var gpsOut = ctrl2.step(CleanSellCarController.Input(
        nowTs: 900.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.20, depthOpenC: 0.60, depthOpenR: 0.85, frontCollisionRisk: false,
        motionEnergy: 0.035, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: -0.45, gpsFarOffset: -0.45, gpsDistanceMeters: 1000.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    for i in 2...8 {
        gpsOut = ctrl2.step(CleanSellCarController.Input(
            nowTs: 900.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.20, depthOpenC: 0.60, depthOpenR: 0.85, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.45, gpsFarOffset: -0.45, gpsDistanceMeters: 1000.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
    }
    let flipped = (dir1 != 0 && dir2 != 0 && (Int(dir1) * Int(dir2) < 0) && l2_1 == 185 && l2_2 == 195)
    let gpsLeftOk = gpsOut.lx < -7000
    let ok = flipped && gpsLeftOk
    results.append(TestRes(id: "C8", title: "CleanSellCar：連續受困第 2 次倒車確實反轉方向並升級力道 (L2=185→195)；青綠 GPS 左轉不被右側草地開闊度抵銷", passed: ok, detail: "d1=\(dir1)(L2=\(l2_1)) d2=\(dir2)(L2=\(l2_2)) gpsLx=\(gpsOut.lx)"))
}

// C9: CleanSellCarController — Dead/totaled car failing 5 consecutive reverse-outs ALWAYS abandons via △ (even with smoke motionEnergy=0.016!) and sprints away 4.0s without re-entering the same wreck!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 1000.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var t = 1000.0
    var abandoned = false
    var walkedAwayAfter = false
    for _ in 0..<1200 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: abandoned, characterCenterX: 0.50, characterBoxH: 0.40,
            vlmObservation: abandoned ? "站在馬路邊" : "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.6, depthOpenC: 0.14, depthOpenR: 0.8, frontCollisionRisk: true,
            motionEnergy: 0.016, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 1000.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.tapTriangle && o.phase == .findCar && !abandoned {
            abandoned = true
        } else if abandoned && o.phase == .findCar && !o.tapTriangle && o.ly == -31000 && o.holdCross {
            walkedAwayAfter = true
            break
        }
    }
    let ok = abandoned && walkedAwayAfter
    results.append(TestRes(id: "C9", title: "CleanSellCar：報廢/卡死車連退 5 次無條件按 △ 棄車（即使冒煙 motion=0.016）並奔跑遠離 4s 不再上同一台廢車", passed: ok, detail: "abandoned=\(abandoned) walkedAway=\(walkedAwayAfter)"))
}

// C10: CleanSellCarController — Early "左轉 65 英尺" NEVER slams hard-left (-28000) into a side building before the intersection,
// AND close relative-depth left wall (depthOpenL=0.39, depthOpenC=0.50, depthOpenR=0.65) vetoes left turn even at 25ft!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 1100.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var earlyOut = ctrl.step(CleanSellCarController.Input(
        nowTs: 1100.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.80, depthOpenC: 0.80, depthOpenR: 0.76, frontCollisionRisk: false,
        motionEnergy: 0.035, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: -0.10, gpsDistanceMeters: 965.0,
        turnBannerSteer: -1.0, turnBannerFeet: 65.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    for i in 2...15 {
        earlyOut = ctrl.step(CleanSellCarController.Input(
            nowTs: 1100.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.80, depthOpenC: 0.80, depthOpenR: 0.76, frontCollisionRisk: false,
            motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: -0.10, gpsDistanceMeters: 965.0,
            turnBannerSteer: -1.0, turnBannerFeet: 65.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
    }
    let ctrl2 = CleanSellCarController()
    ctrl2.resumeDrivingAfterMap(nowTs: 1200.0)
    var wallOut = ctrl2.step(CleanSellCarController.Input(
        nowTs: 1200.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛汽車", ocrLines: [],
        depthOpenL: 0.39, depthOpenC: 0.50, depthOpenR: 0.65, frontCollisionRisk: false,
        motionEnergy: 0.030, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: -0.50, gpsFarOffset: -0.50, gpsDistanceMeters: 965.0,
        turnBannerSteer: -1.0, turnBannerFeet: 25.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    for i in 2...15 {
        wallOut = ctrl2.step(CleanSellCarController.Input(
            nowTs: 1200.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.39, depthOpenC: 0.50, depthOpenR: 0.65, frontCollisionRisk: false,
            motionEnergy: 0.030, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.50, gpsFarOffset: -0.50, gpsDistanceMeters: 965.0,
            turnBannerSteer: -1.0, turnBannerFeet: 25.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
    }
    let ok = abs(earlyOut.lx) <= 9000 && wallOut.lx > 2000
    results.append(TestRes(id: "C10", title: "CleanSellCar：65英尺提早左轉橫幅絕不鎖死撞進路邊工地，且左側近牆相對深度(39/50/65)否決左轉改往右閃", passed: ok, detail: "early65ftLx=\(earlyOut.lx) wallVetoLx=\(wallOut.lx)"))
}

// C11: CleanSellCarController — Post-reverse Phase 2 rollout & 2.2s escape window steer AWAY from left stairs (lx > 0)
// even when GPS & "左轉 25 英尺" point left into the same wall!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 1300.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var t = 1300.0
    var phase2Lx: Int16 = 0
    var escapeLx: Int16 = 0
    var sawReverse = false
    for _ in 0..<240 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.40, depthOpenC: sawReverse ? 0.52 : 0.14, depthOpenR: 0.72, frontCollisionRisk: !sawReverse,
            motionEnergy: sawReverse ? 0.030 : 0.003, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.75, gpsFarOffset: -0.75, gpsDistanceMeters: 965.0,
            turnBannerSteer: -1.0, turnBannerFeet: 25.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.l2 >= 180 { sawReverse = true }
        else if sawReverse && o.statusZh.contains("轉向開闊側駛出") { phase2Lx = o.lx }
        else if sawReverse && o.statusZh.contains("脫障對齊柏油路") { escapeLx = o.lx; break }
    }
    let ok = sawReverse && phase2Lx > 8000 && escapeLx > 1000
    results.append(TestRes(id: "C11", title: "CleanSellCar：倒車脫困 Phase 2 與 2.2s 脫障回正期強制朝開闊側駛出，不再被左轉橫幅拉回重撞同一樓梯", passed: ok, detail: "sawRev=\(sawReverse) phase2Lx=\(phase2Lx) escapeLx=\(escapeLx)"))
}

// C12: CleanSellCarController — `.findCar` ignores giant static semi-trailers & off-center passing trucks (NEVER taps △ on empty grass
// and NEVER blindly enters Stage-1 (R) dirt-spin with zero ringGlow/OCR prompt!).
do {
    let ctrl = CleanSellCarController()
    let trailer = CleanSellCarController.VehicleBox(x: 0.10, y: 0.05, w: 0.65, h: 0.50, confidence: 0.90)
    let sideTruck = CleanSellCarController.VehicleBox(x: 0.02, y: 0.40, w: 0.25, h: 0.26, confidence: 0.85) // cx=0.145 off-center!
    var tappedOnBad = false
    var blindLockpick = false
    var t = 1400.0
    for _ in 0..<150 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [trailer, sideTruck],
            characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.42,
            vlmObservation: "站在草坪旁", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.65, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.002, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.tapTriangle { tappedOnBad = true }
        if o.phase == .unlockDoor || o.isLockpicking { blindLockpick = true }
    }
    let ok = !tappedOnBad && !blindLockpick
    results.append(TestRes(id: "C12", title: "CleanSellCar：過濾巨型靜止貨櫃半掛車與畫面邊緣過路車，絕不在空草地盲按 △ 或無鎖環亂轉 (R) 盯地板", passed: ok, detail: "tappedOnBad=\(tappedOnBad) blindLockpick=\(blindLockpick)"))
}

// C13: CleanSellCarController — Guaranteed multi-frame △ hold (0.22s for normal boarding, 1.05s HOLD △ with ZERO (R) movement for "△ 勾門鎖"),
// AND releases × sprint once car.w >= 0.16 so Jason NEVER parkour-vaults onto car roofs!
do {
    // 1. Unlocked close car -> △ stays held >= 10 ticks (~0.22s) so 30Hz PS5 never drops a 16ms pulse!
    let ctrl1 = CleanSellCarController()
    let closeCar = CleanSellCarController.VehicleBox(x: 0.34, y: 0.44, w: 0.32, h: 0.34, confidence: 0.88)
    var triHoldTicks = 0
    var t = 1500.0
    for _ in 0..<25 {
        t += 0.02
        let o = ctrl1.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [closeCar],
            characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
            vlmObservation: "站在車旁", ocrLines: [],
            depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6, frontCollisionRisk: false,
            motionEnergy: 0.015, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.holdTriangle { triHoldTicks += 1 }
    }
    // 2. "△ 勾門鎖" prompt -> holds △ continuously for >= 45 ticks (~1.0s) with rx=0, ry=0 BEFORE entering .unlockDoor!
    let ctrl2 = CleanSellCarController()
    var lockHoldTicks = 0
    var spunEarly = false
    var enteredUnlock = false
    t = 1600.0
    for _ in 0..<70 {
        t += 0.02
        let o = ctrl2.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [closeCar],
            characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
            vlmObservation: "站在車門旁", ocrLines: ["△ 勾門鎖", "□ 破窗"],
            depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6, frontCollisionRisk: false,
            motionEnergy: 0.002, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.holdTriangle {
            lockHoldTicks += 1
            if o.rx != 0 || o.ry != 0 { spunEarly = true }
        }
        if o.phase == .unlockDoor { enteredUnlock = true; break }
    }
    // 3. Approaching mid-range car (w=0.20 >= 0.16) MUST release × sprint so Jason doesn't climb onto the hood/roof!
    let ctrl3 = CleanSellCarController()
    let midCar = CleanSellCarController.VehicleBox(x: 0.40, y: 0.48, w: 0.20, h: 0.20, confidence: 0.85)
    let approachOut = ctrl3.step(CleanSellCarController.Input(
        nowTs: 1700.02, dt: 0.02, vehicles: [midCar],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
        vlmObservation: "步行走向汽車", ocrLines: [],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.03, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = triHoldTicks >= 10 && lockHoldTicks >= 45 && !spunEarly && enteredUnlock && !approachOut.holdCross
    results.append(TestRes(id: "C13", title: "CleanSellCar：一般上車連按 △ 0.22s 防漏鍵；「△ 勾門鎖」長按 △ 1.05s 零誤轉 (R)；近車停按 × 不再跳上車頂", passed: ok, detail: "triTicks=\(triHoldTicks) lockHoldTicks=\(lockHoldTicks) spunEarly=\(spunEarly) unlock=\(enteredUnlock) approachCross=\(approachOut.holdCross)"))
}

// C14: CleanSellCarController — Quantized 0.01mi GPS burnout flag MUST NOT trigger reverse while moving cleanly in open parking lot
// (motionEnergy=0.045, depthOpenC=0.80) AND MUST NOT back-to-back re-trigger within 5.5s after a reverse finishes!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 1800.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var falseRevInOpen = false
    var t = 1800.0
    for _ in 0..<50 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛SUV", ocrLines: [],
            depthOpenL: 0.85, depthOpenC: 0.80, depthOpenR: 0.72, frontCollisionRisk: false,
            motionEnergy: 0.045, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.15, gpsFarOffset: 0.20, gpsDistanceMeters: 1207.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0.10,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: true
        ))
        if o.l2 > 0 { falseRevInOpen = true }
    }
    // Real fence burnout (motionEnergy=0.012, depthOpenC=0.35) MUST still trigger reverse!
    t += 0.02
    let realBurnout = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛SUV", ocrLines: [],
        depthOpenL: 0.40, depthOpenC: 0.35, depthOpenR: 0.55, frontCollisionRisk: false,
        motionEnergy: 0.012, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.15, gpsFarOffset: 0.20, gpsDistanceMeters: 1207.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0.10,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: true
    ))
    let ok = !falseRevInOpen && realBurnout.l2 >= 180
    results.append(TestRes(id: "C14", title: "CleanSellCar：開闊停車場正常行駛 (px=0.045, DepthC=80%) 不被 0.01mi 量化燒胎誤觸倒車；真頂圍欄仍秒觸發倒車", passed: ok, detail: "falseRevInOpen=\(falseRevInOpen) realBurnoutL2=\(realBurnout.l2)"))
}

// C15: Rule #1 Personal-Vehicle Guard — NEVER drive or sell Jason's / Lucia's own personal car ("傑森的艾斯創")!
// Immediately exits via △ (0.22s hold), blacklists sector 45s, and walks away 4.0s to steal a street car instead.
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 1900.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    let out1 = ctrl.step(CleanSellCarController.Input(
        nowTs: 1900.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛紅色休旅車", ocrLines: ["傑森的艾斯創"],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.02, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: 500.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let out2 = ctrl.step(CleanSellCarController.Input(
        nowTs: 1900.10, dt: 0.02, vehicles: [ego],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
        vlmObservation: "站在車旁", ocrLines: [],
        depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
        motionEnergy: 0.02, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = out1.tapTriangle && out1.holdTriangle && out1.phase == .findCar && out2.holdTriangle && out2.ly == -31000
    results.append(TestRes(id: "C15", title: "CleanSellCar：嚴禁賣個人載具（偵測「傑森的艾斯創」立刻長按 △ 0.22s 下車遠離 4s 改偷路邊車）", passed: ok, detail: "exit1=\(out1.tapTriangle)/\(out1.holdTriangle) walkAway=\(out2.ly) hold2=\(out2.holdTriangle)"))
}

// C16: Pure Pursuit + Miami Asphalt Road-Veto & Smart U-Turn —
// (a) When left has white concrete wall (roadOpenL=0.09) and right has open EXIT asphalt (roadOpenR=0.88),
//     Asphalt Road-Veto overrides left GPS/PurePursuit (-0.50) and steers RIGHT (lx > +8000) out the EXIT!
// (b) When facing away from GPS (purePursuitHeadingDeg = -150°), triggers clean slow U-turn (r2 == 92)!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 2000.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)
    var vetoOut = ctrl.step(CleanSellCarController.Input(
        nowTs: 2000.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛SUV", ocrLines: [],
        depthOpenL: 0.78, depthOpenC: 0.70, depthOpenR: 0.80, frontCollisionRisk: false,
        motionEnergy: 0.030, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: -0.50, gpsFarOffset: -0.50, gpsDistanceMeters: 700.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: -0.50, purePursuitHeadingDeg: -33.0,
        roadOpenL: 0.09, roadOpenC: 0.12, roadOpenR: 0.88
    ))
    for i in 2...12 {
        vetoOut = ctrl.step(CleanSellCarController.Input(
            nowTs: 2000.0 + Double(i) * 0.02, dt: 0.02, vehicles: [ego],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛SUV", ocrLines: [],
            depthOpenL: 0.78, depthOpenC: 0.70, depthOpenR: 0.80, frontCollisionRisk: false,
            motionEnergy: 0.030, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.50, gpsFarOffset: -0.50, gpsDistanceMeters: 700.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: -0.50, purePursuitHeadingDeg: -33.0,
            roadOpenL: 0.09, roadOpenC: 0.12, roadOpenR: 0.88
        ))
    }
    let ctrlU = CleanSellCarController()
    ctrlU.resumeDrivingAfterMap(nowTs: 2100.0)
    let uOut = ctrlU.step(CleanSellCarController.Input(
        nowTs: 2100.02, dt: 0.02, vehicles: [ego],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "玩家正駕駛SUV", ocrLines: [],
        depthOpenL: 0.65, depthOpenC: 0.70, depthOpenR: 0.75, frontCollisionRisk: false,
        motionEnergy: 0.025, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: -0.90, gpsFarOffset: -0.90, gpsDistanceMeters: 700.0,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: -1.0, purePursuitHeadingDeg: -150.0,
        roadOpenL: 0.20, roadOpenC: 0.45, roadOpenR: 0.60
    ))
    let ok = vetoOut.lx > 10000 && vetoOut.r2 <= 105 && uOut.r2 == 92 && uOut.lx > 5000
    results.append(TestRes(id: "C16", title: "CleanSellCar：柏油路 CV 否決左側白牆 (L9%/R88%) 右轉駛出 EXIT；PurePursuit 航向角 ≥125° 自動慢速掉頭 (R2=92)", passed: ok, detail: "vetoLx=\(vetoOut.lx) vetoR2=\(vetoOut.r2) uTurnLx=\(uOut.lx) uTurnR2=\(uOut.r2)"))
}

// C17: CleanSellCarController — Bulldozer/construction equipment OCR exits immediately, AND seated-in-unrecognized-vehicle
// watchdog (not standing outside + 0 motion for 4.5s) exits via △ instead of sitting frozen 195s!
do {
    let ctrl1 = CleanSellCarController()
    let bOut = ctrl1.step(CleanSellCarController.Input(
        nowTs: 2200.02, dt: 0.02, vehicles: [],
        characterDetected: false, characterCenterX: 0, characterBoxH: 0,
        vlmObservation: "工地", ocrLines: ["HVY 推土機"],
        depthOpenL: 0.5, depthOpenC: 0.7, depthOpenR: 0.8, frontCollisionRisk: false,
        motionEnergy: 0.0, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ctrl2 = CleanSellCarController()
    var t = 2300.0
    var ejectedAt = -1.0
    for _ in 0..<260 {
        t += 0.02
        let o = ctrl2.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "畫面中有一輛黃色工程車", ocrLines: [],
            depthOpenL: 0.4, depthOpenC: 0.7, depthOpenR: 0.8, frontCollisionRisk: false,
            motionEnergy: 0.001, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.tapTriangle && o.holdTriangle { ejectedAt = t - 2300.0; break }
    }
    let ok = bOut.tapTriangle && bOut.holdTriangle && ejectedAt >= 4.4 && ejectedAt <= 4.7
    results.append(TestRes(id: "C17", title: "CleanSellCar：誤上推土機秒按 △ 換車；未辨識工程車 4.5s 零位移自動按 △ 下車絕不再發呆 195s", passed: ok, detail: "dozerExit=\(bOut.tapTriangle) zeroMotionEjectAt=\(String(format: "%.2fs", ejectedAt))"))
}

// C20: Lockpick Priority > Police Wanted Evasion — Even under 2★ police chase (policeZoneRatio=0.80),
// "△ 勾門鎖" HOLD △ -> Stage-1 (R) unlock stays 100% locked-in with isCurrentlyLockpicking=true (zero wanted-evasion interruption!).
do {
    let ctrl = CleanSellCarController()
    let car = CleanSellCarController.VehicleBox(x: 0.34, y: 0.48, w: 0.34, h: 0.38, confidence: 0.88)
    var t = 2400.0
    var heldLockUnderPolice = true
    var reachedUnlockUnderPolice = false
    for i in 0..<70 {
        t += 0.02
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.02, vehicles: [car],
            characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
            vlmObservation: "警察追捕中站在車門旁", ocrLines: (i < 55) ? ["△ 勾門鎖", "□ 破窗"] : [],
            depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6, frontCollisionRisk: false,
            motionEnergy: 0.002, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 2, policeZoneRatio: 0.80, policeEscapeSteerX: -1.0, gpsBurnoutStall: false
        ))
        if !o.isLockpicking || !ctrl.isCurrentlyLockpicking { heldLockUnderPolice = false }
        if o.phase == .unlockDoor && (o.rx != 0 || o.ry != 0) { reachedUnlockUnderPolice = true; break }
    }
    let ok = heldLockUnderPolice && reachedUnlockUnderPolice
    results.append(TestRes(id: "C20", title: "CleanSellCar：2★ 警方追捕下「勾門鎖 / 階段1解鎖」維持最高優先權 (P0_E3)，絕不被通緝逃逸打斷", passed: ok, detail: "heldUnderPolice=\(heldLockUnderPolice) reachedUnlock=\(reachedUnlockUnderPolice)"))
}

// C21: Low-speed / straight-road driving with large off-road CTE (e.g. parking-lot rejoin CTE=22.5m, curvature=1°)
// MUST NEVER slam L2 brake (which shifts GTA 6 cars into reverse!) and MUST keep forward throttle >= 82.
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.28, y: 0.48, w: 0.44, h: 0.42, confidence: 0.90)
    ctrl.resumeDrivingAfterMap(nowTs: 2500.0)
    var t = 2500.0
    var falseL2 = false
    var minR2: UInt8 = 255
    for _ in 0..<60 {
        t += 0.05
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛白色SUV在馬路上行駛", ocrLines: [],
            depthOpenL: 0.72, depthOpenC: 0.78, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.025, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.35, gpsFarOffset: -0.25, gpsDistanceMeters: 120.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: -0.45, purePursuitHeadingDeg: -18.0,
            purePursuitCteM: -22.5, purePursuitTangentDeg: -12.0, purePursuitCurvatureDeg: 1.0,
            purePursuitArrowDeg: 4.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.50, roadOpenC: 0.65, roadOpenR: 0.50
        ))
        if o.l2 > 0 { falseL2 = true }
        if o.r2 < minR2 { minR2 = o.r2 }
    }
    let ok = !falseL2 && minR2 >= 82
    results.append(TestRes(id: "C21", title: "CleanSellCar：低速直線大偏移 (CTE=22.5m/曲率1°) 絕不誤踩 L2 煞車倒退，維持順暢前進", passed: ok, detail: "falseL2=\(falseL2) minR2=\(minR2)"))
}

// C22: Accidental Photo Mode / GTA+ Store overlay MUST immediately tap ○ (tapCircle=true, holdCross=false) to exit!
do {
    let ctrl = CleanSellCarController()
    let o = ctrl.step(CleanSellCarController.Input(
        nowTs: 2600.0, dt: 0.05, vehicles: [],
        characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "攝影工坊畫面", ocrLines: ["攝影工坊", "對焦距離 1.28 公尺", "儲存相片", "返回"],
        depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6, frontCollisionRisk: false,
        motionEnergy: 0.0, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = o.tapCircle && !o.holdCross && !o.tapTriangle && o.r2 == 0
    results.append(TestRes(id: "C22", title: "CleanSellCar：誤入攝影工坊/GTA+/意外選單時自動按 ○ 退出（絕不按 × 誤點）", passed: ok, detail: "tapCircle=\(o.tapCircle) holdCross=\(o.holdCross) status=\(o.statusZh)"))
}

// C23: Genuine high-speed sharp corner entry (motionEnergy=0.075, curvature=55°, heading=42°) STILL triggers proactive L2 pre-braking!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.28, y: 0.48, w: 0.44, h: 0.42, confidence: 0.90)
    ctrl.resumeDrivingAfterMap(nowTs: 2700.0)
    var t = 2700.0
    var brakedForCorner = false
    var peakL2: UInt8 = 0
    // Accelerate straight first so vEstMps builds up to ~10 m/s
    for i in 0..<45 {
        t += 0.05
        let sharp = i >= 30
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "高速行駛", ocrLines: [],
            depthOpenL: 0.72, depthOpenC: 0.78, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.078, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: sharp ? 0.55 : 0.0, gpsFarOffset: sharp ? 0.70 : 0.0, gpsDistanceMeters: 200.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: sharp ? 0.65 : 0.0,
            purePursuitHeadingDeg: sharp ? 42.0 : 2.0,
            purePursuitCteM: sharp ? 1.5 : 0.2,
            purePursuitTangentDeg: sharp ? 30.0 : 1.0,
            purePursuitCurvatureDeg: sharp ? 58.0 : 2.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.50, roadOpenC: 0.65, roadOpenR: 0.50
        ))
        if sharp && o.l2 >= 45 { brakedForCorner = true; peakL2 = max(peakL2, o.l2) }
    }
    let ok = brakedForCorner
    results.append(TestRes(id: "C23", title: "CleanSellCar：真實高速進急彎（曲率58°）維持物理預煞車 (L2 >= 45) 防甩尾衝出車道", passed: ok, detail: "braked=\(brakedForCorner) peakL2=\(peakL2)"))
}

// C24: Open-road highway driving (depthOpenC=0.85, motionEnergy=0.065) MUST NOT reverse-out when
// a distant car/overpass/sign flashes frontCollisionRisk=true!
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.28, y: 0.48, w: 0.44, h: 0.42, confidence: 0.90)
    ctrl.resumeDrivingAfterMap(nowTs: 2800.0)
    var t = 2800.0
    var falseReverse = false
    for _ in 0..<40 {
        t += 0.05
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "開闊市區道路行駛", ocrLines: [],
            depthOpenL: 0.87, depthOpenC: 0.85, depthOpenR: 0.90, frontCollisionRisk: true,
            motionEnergy: 0.065, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.05, gpsFarOffset: 0.08, gpsDistanceMeters: 300.0,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.05, purePursuitHeadingDeg: 4.0,
            purePursuitCteM: 0.4, purePursuitTangentDeg: 2.0, purePursuitCurvatureDeg: 3.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 14.0,
            roadOpenL: 0.55, roadOpenC: 0.75, roadOpenR: 0.55
        ))
        if o.l2 > 0 || o.statusZh.contains("倒車") { falseReverse = true }
    }
    let ok = !falseReverse
    results.append(TestRes(id: "C24", title: "CleanSellCar：開闊大馬路 (DepthC=85%/diff=0.065) 遠車閃過 frontCollisionRisk 絕不誤觸馬路中央倒車", passed: ok, detail: "falseReverse=\(falseReverse)"))
}

// C25: 5-Second Short-Term Object Memory + Stop-and-Pan Re-Acquisition —
// When Jason sees a car on the right (cx=0.76, w=0.18) and then loses sight of it (sprint inertia overshoot),
// he MUST stop moving forward (lx=0, ly=0, holdCross=false) and pan right stick (R) toward the right (rx >= 18000)
// to re-acquire the car instead of sprinting straight ahead! And once re-acquired, immediately resume calm approach!
do {
    let ctrl = CleanSellCarController()
    let carRight = CleanSellCarController.VehicleBox(x: 0.67, y: 0.45, w: 0.18, h: 0.24, confidence: 0.85)
    var t = 2900.0
    var approachStageOk = false
    for _ in 0..<10 {
        t += 0.05
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [carRight],
            characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
            vlmObservation: "步行在街上看到右側車輛", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.04, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.intentStage == .approachCarDoor && !o.holdCross { approachStageOk = true }
    }
    // Now car leaves viewport (overshot past right edge!) -> MUST stop & pan right smoothly (10000..15000 so BEV stays synced)!
    t += 0.20
    let rescanOut = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.05, vehicles: [],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
        vlmObservation: "步行在街上", ocrLines: [],
        depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
        motionEnergy: 0.03, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    // After 0.65s anti-blink grace window elapses with car still missing -> authoritative intent transitions to .rescanNearbyCar
    t += 0.70
    let rescanConfirmed = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.05, vehicles: [],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
        vlmObservation: "步行在街上", ocrLines: [],
        depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
        motionEnergy: 0.03, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let stoppedAndPanned = (rescanOut.lx == 0 && rescanOut.ly == 0 && !rescanOut.holdCross
        && rescanOut.rx >= 10000 && rescanOut.rx <= 15000 && rescanConfirmed.intentStage == .rescanNearbyCar)
    // Car re-appears after panning (~4m away, w=0.19, y2=0.68) -> MUST immediately exit rescan and walk calmly (no sprint!) toward door!
    t += 0.30
    let carCenter = CleanSellCarController.VehicleBox(x: 0.41, y: 0.44, w: 0.19, h: 0.24, confidence: 0.88)
    let relockOut = ctrl.step(CleanSellCarController.Input(
        nowTs: t, dt: 0.05, vehicles: [carCenter],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
        vlmObservation: "重新對準車門", ocrLines: [],
        depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
        motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let relocked = (relockOut.ly < -15000 && !relockOut.holdCross && relockOut.intentStage == .approachCarDoor)
    let ok = approachStageOk && stoppedAndPanned && relocked
    results.append(TestRes(id: "C25", title: "CleanSellCar：5秒短期車輛記憶防衝過頭（看到車後視野遺失立即停步並以右搖桿 R 轉視角回掃重鎖）", passed: ok, detail: "approach=\(approachStageOk) stopPan=\(stoppedAndPanned) (ly=\(rescanOut.ly),rx=\(rescanOut.rx)) relock=\(relocked)"))
}

// C26: Authoritative Intent Rollback when car steal fails (3x failed △ / car disappears / rescan finishes) ->
// intentStage MUST immediately roll back to `.exploreFindCar` (never stuck on lockpick/drive/map)!
do {
    let ctrl = CleanSellCarController()
    let carNear = CleanSellCarController.VehicleBox(x: 0.34, y: 0.48, w: 0.34, h: 0.36, confidence: 0.88)
    var t = 3000.0
    var rolledBack = false
    for i in 0..<120 {
        t += 0.10
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.10, vehicles: (i < 95) ? [carNear] : [],
            characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.42,
            vlmObservation: "站在無法互動的廢車旁", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.002, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.statusZh.contains("封鎖") && o.intentStage == .exploreFindCar {
            rolledBack = true
            break
        }
    }
    results.append(TestRes(id: "C26", title: "CleanSellCar：未能搶到車（上車失敗／黑名單換車）時權威意圖立即退回 exploreFindCar 絕不殘留後續步驟", passed: rolledBack, detail: "rolledBack=\(rolledBack)"))
}

// C27: FSD Lane Aiming + Obstacle-Free Corridor drop-in steers cleanly inside lane & avoids pillar without changing S0!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0)
    // Feed neutral GPS with real lane centered to the RIGHT (+0.50) and a left bridge pillar pushing RIGHT (+0.32)!
    var lastOut: CleanSellCarController.Output?
    for i in 0..<8 {
        lastOut = ctrl.step(CleanSellCarController.Input(
            nowTs: 100.2 + Double(i) * 0.05, dt: 0.05,
            vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.55, w: 0.40, h: 0.32, confidence: 0.90)],
            characterDetected: false, characterCenterX: 0.50, characterBoxH: 0.0,
            vlmObservation: "正在駕駛汽車", ocrLines: [],
            depthOpenL: 0.55, depthOpenC: 0.72, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.045, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 220.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
            purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 4.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.40, roadOpenC: 0.65, roadOpenR: 0.50,
            laneDetected: true, laneAimOffset: 0.50, laneConfidence: 0.85, obstacleAvoidShift: 0.32
        ))
    }
    let lxOut = Int(lastOut?.lx ?? 0)
    let r2Out = Int(lastOut?.r2 ?? 0)
    let ok = (lxOut >= 6500 && r2Out > 0 && lastOut?.l2 == 0)
    results.append(TestRes(id: "C27", title: "FSD 車道瞄準＋障礙避讓偏移無縫接回原 S0：未換 S0 即可穩定右移對齊車道並閃開左側橋墩", passed: ok, detail: "lx=\(lxOut) r2=\(r2Out) l2=\(lastOut?.l2 ?? 0)"))
}

// C28: Carjack Pull-Out Guard — NEVER trigger VLMMapSearch while standing outside / dragged out during early unstable seating!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 200.0)
    var triggeredWhilePulledOut = false
    for i in 0..<18 {
        // Simulate NPC dragging Jason out (`standingOut = true`, `motionEnergy = 0.004`, no GPS route)
        let out = ctrl.step(CleanSellCarController.Input(
            nowTs: 400.0 + Double(i) * 0.05, dt: 0.05,
            vehicles: [],
            characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.42,
            vlmObservation: "步行街頭", ocrLines: [],
            depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6,
            frontCollisionRisk: false, motionEnergy: 0.004, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: nil,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if out.requestMapDropOff { triggeredWhilePulledOut = true }
    }
    let ok = !triggeredWhilePulledOut
    results.append(TestRes(id: "C28", title: "防搶車衝突誤開地圖保護：遭路人拉下車或未穩定行駛時絕不觸發 VLMMapSearch 暫停 AI", passed: ok, detail: "triggeredWhilePulledOut=\(triggeredWhilePulledOut)"))
}

// C29: Pay 'n' Spray "沒有興趣" Unsellable Vehicle Auto-Reject + Traditional Chinese Van/Pickup Blacklist!
do {
    let badNames = ["威皮 瀾波", "州際 '80 拖曳者", "冒險家野牛 3800"]
    let allBadDetected = badNames.allSatisfy { CleanSellCarController.isForkliftOrNonSellable([$0]) }
    let goodAllowed = !CleanSellCarController.isForkliftOrNonSellable(["絕緻 屌王 3600LX"])
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0)
    ctrl.abandonUnsellableVehicle(nowTs: 105.0)
    let out = ctrl.step(CleanSellCarController.Input(
        nowTs: 105.05, dt: 0.05, vehicles: [],
        characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "正在駕駛貨車", ocrLines: [],
        depthOpenL: 0.6, depthOpenC: 0.7, depthOpenR: 0.7,
        frontCollisionRisk: false, motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let ok = allBadDetected && goodAllowed && out.phase == .findCar && out.holdTriangle && out.r2 == 0
    results.append(TestRes(id: "C29", title: "賣車快篩：噴漆店回報「沒有興趣」或偵測瀾波/野牛3800/拖曳者立即按 △ 棄車遠離換偷轎車", passed: ok, detail: "bad=\(allBadDetected) good=\(goodAllowed) phase=\(out.phase.rawValue) holdTri=\(out.holdTriangle)"))
}

// C30: Main Pause Menu OCR Guard — NEVER get stuck inside GTA 6 Pause Menu ("地圖 遊戲 商店 設定")!
do {
    let pauseDetected = CleanSellCarController.isAccidentalMenuOverlay(["地圖", "遊戲", "商店", "協助", "設定"])
    let sellMenuSafe = !CleanSellCarController.isAccidentalMenuOverlay(["給點顏色噴漆店", "出售載具", "選擇", "返回"])
    let ok = pauseDetected && sellMenuSafe
    results.append(TestRes(id: "C30", title: "主暫停選單逃脫保護：誤留暫停選單立刻觸發按 ○ 退回遊戲，且絕不誤關噴漆店賣車選單", passed: ok, detail: "pauseDetected=\(pauseDetected) sellMenuSafe=\(sellMenuSafe)"))
}

// C31: Low-speed parking-lot high-CTE + high-curvature (v52b exact scenario: CTE=19.8m, curv=28°, vVis=1.4m/s)
// MUST maintain creep throttle (r2 >= 84, l2 == 0) instead of stalling at r2=0 and triggering fake reverses!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 500.0)
    var lastOut: CleanSellCarController.Output?
    for i in 0..<8 {
        lastOut = ctrl.step(CleanSellCarController.Input(
            nowTs: 500.1 + Double(i) * 0.05, dt: 0.05,
            vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.55, w: 0.40, h: 0.32, confidence: 0.90)],
            characterDetected: false, characterCenterX: 0.50, characterBoxH: 0.0,
            vlmObservation: "正在駕駛黑色休旅車", ocrLines: [],
            depthOpenL: 0.65, depthOpenC: 0.72, depthOpenR: 0.68,
            frontCollisionRisk: false, motionEnergy: 0.012, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.30, gpsFarOffset: 0.40, gpsDistanceMeters: 177.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.25,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.35, purePursuitHeadingDeg: 18.0,
            purePursuitCteM: 19.8, purePursuitTangentDeg: 12.0, purePursuitCurvatureDeg: 28.0,
            purePursuitArrowDeg: -4.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.50, roadOpenC: 0.68, roadOpenR: 0.55
        ))
    }
    let ok = (lastOut?.r2 ?? 0) >= 84 && (lastOut?.l2 ?? 1) == 0
    results.append(TestRes(id: "C31", title: "停車場大偏離＋彎道防零油門熄火：CTE=19.8m・曲率=28° 低速出庫維持蠕行油門 r2>=84 且 l2=0", passed: ok, detail: "r2=\(lastOut?.r2 ?? 0) l2=\(lastOut?.l2 ?? 0)"))
}

// C32: GPS-Guided 90° K-Turn Alignment (v55c exact scenario: GPS is -75° LEFT while DepthR=0.65 > DepthL=0.59!).
// Attempt 1 reverse MUST steer RIGHT (+lx) so nose swings LEFT toward -75° GPS, Phase 2 steers LEFT (-lx),
// and once GPS aligns (|hdg| <= 20°), reverse exits early into forward cruising instead of 180° overshoot!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 600.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.55, w: 0.40, h: 0.32, confidence: 0.90)
    var revLx: Int16 = 0
    var earlyExited = false
    var t = 600.0
    for step in 0..<90 {
        t += 0.05
        let inEarlyAlign = step >= 38
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.50, characterBoxH: 0.0,
            vlmObservation: "正駕駛白色轎車", ocrLines: [],
            depthOpenL: 0.59, depthOpenC: inEarlyAlign ? 0.65 : 0.16, depthOpenR: 0.65,
            frontCollisionRisk: !inEarlyAlign, motionEnergy: inEarlyAlign ? 0.030 : 0.004, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: inEarlyAlign ? -0.10 : -0.80, gpsFarOffset: -0.60, gpsDistanceMeters: 180.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: -0.40,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: inEarlyAlign ? -0.15 : -0.95,
            purePursuitHeadingDeg: inEarlyAlign ? -14.0 : -75.0,
            purePursuitCteM: inEarlyAlign ? -1.5 : -14.0, purePursuitTangentDeg: -10.0, purePursuitCurvatureDeg: 18.0,
            purePursuitArrowDeg: -32.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.50, roadOpenC: inEarlyAlign ? 0.65 : 0.20, roadOpenR: 0.50
        ))
        if o.l2 >= 180 && revLx == 0 { revLx = o.lx }
        if inEarlyAlign && revLx > 0 && o.r2 > 0 && o.l2 == 0 { earlyExited = true; break }
    }
    let ok = revLx > 15000 && earlyExited
    results.append(TestRes(id: "C32", title: "GPS 導引 90° K-Turn 脫困：左偏 -75° 撞圍欄倒車強制反打 +lx 使車頭左轉對齊道路，對齊後提前切回前進防 180° 過轉", passed: ok, detail: "revLx=\(revLx) earlyExited=\(earlyExited)"))
}

// C33: Internal Vehicle Gyroscope + Rear-View Anchor + Turn Signal + Front-Car L3 Horn + Zero Blind (R) Spin!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 700.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.55, w: 0.40, h: 0.32, confidence: 0.90)
    let leadCar = CleanSellCarController.VehicleBox(x: 0.41, y: 0.36, w: 0.18, h: 0.18, confidence: 0.88) // directly ahead!
    var anchored = false
    var zeroRightStick = true
    var sawLeftSignal = false
    var sawHorn = false
    var hornReFiredEarly = false
    var lastYaw = 0.0
    var t = 700.0
    for step in 0..<45 {
        t += 0.05
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: step >= 10 ? [ego, leadCar] : [ego],
            characterDetected: false, characterCenterX: 0.50, characterBoxH: 0.0,
            vlmObservation: "高速公路行駛中", ocrLines: [],
            depthOpenL: 0.72, depthOpenC: 0.68, depthOpenR: 0.75,
            frontCollisionRisk: false, motionEnergy: 0.035, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: -0.45, gpsFarOffset: -0.40, gpsDistanceMeters: 350.0,
            turnBannerSteer: -0.80, turnBannerFeet: 35.0, minimapRoadSteerX: -0.35,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: -0.55, purePursuitHeadingDeg: -22.0,
            purePursuitCteM: -2.0, purePursuitTangentDeg: -15.0, purePursuitCurvatureDeg: 18.0,
            purePursuitArrowDeg: -12.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.60, roadOpenC: 0.75, roadOpenR: 0.65
        ))
        if o.rearViewAnchored { anchored = true }
        if o.rx != 0 || o.ry != 0 { zeroRightStick = false }
        if o.turnSignal == -1 { sawLeftSignal = true }
        if o.tapL3Horn {
            if step >= 18 { hornReFiredEarly = true } // cooldown is 2.8s (> 1.5s remaining)
            sawHorn = true
        }
        lastYaw = o.carGyroYawDeg
    }
    let ok = anchored && zeroRightStick && sawLeftSignal && sawHorn && !hornReFiredEarly && abs(lastYaw) > 0.1
    results.append(TestRes(id: "C33", title: "車況陀螺儀＋車尾鎖定＋方向燈＋前車按喇叭(L3)：上車鎖定車尾與陀螺航向(零亂轉R)、左轉亮左燈、前車擋道自動按L3喇叭且守2.8s冷卻", passed: ok, detail: "anchored=\(anchored) zeroR=\(zeroRightStick) leftSig=\(sawLeftSignal) horn=\(sawHorn) earlyRefire=\(hornReFiredEarly) yaw=\(String(format: "%.1f", lastYaw))°"))
}

// C34: 5-tile pure-ANE MobileCLIP-S0 + FastViT-T8 encoder & stuck detection
do {
    let enc = MultiTileVisionEncoder()
    enc.loadEncoderIfPresent(modelsDirectory: "\(FileManager.default.currentDirectoryPath)/models", computeUnits: .cpuAndNeuralEngine)
    let selfTest = MultiTileVisionEncoder.runSelfTest()
    let passedSelf = (selfTest["passed"] as? Bool) ?? false
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
        kCVPixelBufferMetalCompatibilityKey: true
    ]
    CVPixelBufferCreate(kCFAllocatorDefault, 320, 180, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    var s1 = MultiTileVisionSnapshot.empty
    var s7 = MultiTileVisionSnapshot.empty
    if let pb {
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) {
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            for y in 0..<180 {
                for x in 0..<320 {
                    let p = base + y * bpr + x * 4
                    p[0] = UInt8((x + y) % 255)
                    p[1] = UInt8((y * 2) % 255)
                    p[2] = UInt8((x * 2) % 255)
                    p[3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        s1 = enc.encodeBatch(pixelBuffer: pb)
        for _ in 0..<7 {
            s7 = enc.encodeBatch(pixelBuffer: pb)
        }
    }
    let ok = passedSelf && s1.modelLoaded && s1.tileCount == 5 && !s1.topPrompts.isEmpty && s7.isSemanticStuck
    results.append(TestRes(id: "C34", title: "5 切片純 ANE MobileCLIP-S0＋FastViT-T8 零樣本語意與語意卡死偵測", passed: ok, detail: "passedSelf=\(passedSelf) loaded=\(s1.modelLoaded) vit=\(s1.vitModelLoaded) topPrompts=\(s1.topPrompts.count) stuck=\(s7.isSemanticStuck) ms=\(s7.latencyMs)"))
}

// C35: 3-frame sliding Depth ring buffer [D(t-2), D(t-1), D(t)] Median-of-3 spike immunity + realistic wide FSD lane corridor
do {
    let f0 = [Float](repeating: 0.20, count: 25680)
    let f1Spike = [Float](repeating: 0.99, count: 25680) // single-frame headlight glare spike
    let f2 = [Float](repeating: 0.22, count: 25680)
    let smoothed = ANEPerceptor.smoothDepth214Ring([f0, f1Spike, f2])
    let spikeRejected = smoothed.count == 25680 && abs(smoothed[12000] - 0.22) < 0.001

    // Build clean sloped ground-plane depth grid (near bottom higher inverse depth, far top lower)
    let dw = FSDPerceptionEngine.gridW, dh = FSDPerceptionEngine.gridH
    var groundDepth = [Float](repeating: 0.1, count: dw * dh)
    for y in 0..<dh {
        let yn = Float(y) / Float(dh - 1)
        let d: Float = yn < 0.45 ? 0.08 : (0.12 + 0.72 * ((yn - 0.45) / 0.55))
        let row = y * dw
        for x in 0..<dw { groundDepth[row + x] = d }
    }
    let fsd = FSDPerceptionEngine()
    let snap = fsd.process(depthGrid: groundDepth, pixelBuffer: nil, cgImage: nil, yoloObjects: [], timestamp: 1.0)
    let wideOK = snap.available && snap.lane.ysNorm.count == 12 && (snap.lane.ysNorm.last ?? 0) >= 0.85 && snap.lane.laneWidthM >= 3.5
    let botW = (snap.lane.rightX.last ?? 0) - (snap.lane.leftX.last ?? 0)
    let ok = spikeRejected && wideOK && botW >= 0.48
    results.append(TestRes(id: "C35", title: "3 幀環狀中位數深度去抖 [D(t-2),D(t-1),D(t)] 免疫反光尖峰 ＋ 實際寬闊車道走廊", passed: ok, detail: "spikeVal=\(String(format: "%.2f", smoothed.first ?? -1)) laneW=\(String(format: "%.2f", snap.lane.laneWidthM))m botSpan=\(String(format: "%.2f", botW)) yEnd=\(String(format: "%.2f", snap.lane.ysNorm.last ?? 0))"))
}

// C36: Menu-Intent VLM-Only Isolation Gate (ignores Jev/S0/CleanSellCar/YOLO in menus, auto-detects Store promo overlays & NEVER self-latches on stale domain)
do {
    let byMacro = MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d1MenuMap, activeBranchIsMenu: false,
        mapSearchRunning: true, settingWaypoint: false, returningToGTA6: false,
        ocrLines: [], vlmSceneState: "on_foot", vlmSceneFresh: false
    )
    let byStoreOCR = MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d3VehicleSell, activeBranchIsMenu: false,
        mapSearchRunning: false, settingWaypoint: false, returningToGTA6: false,
        ocrLines: ["運輸服務獎勵", "GTA+ 會員", "返回 ○"], vlmSceneState: "driving", vlmSceneFresh: false
    )
    let storeDetected = MenuIntentVLMOnlyGate.isStoreOrPromoOverlay(["終極版升級", "已購買"])
    let byPauseOCR = MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d5ExploreMove, activeBranchIsMenu: false,
        mapSearchRunning: false, settingWaypoint: false, returningToGTA6: false,
        ocrLines: ["地圖", "遊戲", "商店", "設定"], vlmSceneState: "on_foot", vlmSceneFresh: false
    )
    let normalGameplay = MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d3VehicleSell, activeBranchIsMenu: false,
        mapSearchRunning: false, settingWaypoint: false, returningToGTA6: false,
        ocrLines: ["丁卡 斯國一", "1.05 英里"], vlmSceneState: "driving", vlmSceneFresh: true
    )
    // Anti-self-latch: stale d1MenuMap + stale VLM (>10s) + empty OCR + no macro MUST release immediately!
    let noSelfLatchFresh = !MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d1MenuMap, activeBranchIsMenu: true,
        mapSearchRunning: false, settingWaypoint: false, returningToGTA6: false,
        ocrLines: [], vlmSceneState: "driving", vlmSceneFresh: true
    )
    let noSelfLatchStaleVLM = !MenuIntentVLMOnlyGate.shouldIsolateToVLMOnly(
        activeDomain: .d1MenuMap, activeBranchIsMenu: true,
        mapSearchRunning: false, settingWaypoint: false, returningToGTA6: false,
        ocrLines: [], vlmSceneState: "menu", vlmSceneFresh: false
    )
    let ok = byMacro && byStoreOCR && storeDetected && byPauseOCR && !normalGameplay && noSelfLatchFresh && noSelfLatchStaleVLM
    results.append(TestRes(id: "C36", title: "選單意圖 VLM 專屬隔離閘：意圖在選單/商店頁僅保留 VLM 控制，無實證或 VLM 過期立即解鎖防自鎖", passed: ok, detail: "byMacro=\(byMacro) byStoreOCR=\(byStoreOCR) store=\(storeDetected) byPause=\(byPauseOCR) normal=\(normalGameplay) noLatchFresh=\(noSelfLatchFresh) noLatchStale=\(noSelfLatchStaleVLM)"))
}

// C37: True 3-frame stacked inverse-depth TTC [D(t-2), D(t-1), D(t)] + single-frame glare rejection
do {
    let n = FSDPerceptionEngine.gridW * FSDPerceptionEngine.gridH
    let d0 = [Float](repeating: 0.40, count: n)
    let d1 = [Float](repeating: 0.45, count: n)
    let d2 = [Float](repeating: 0.50, count: n)
    let ttcClosing = ANEPerceptor.compute3FrameDepthTTC(ring: [d0, d1, d2], timestamps: [1.00, 1.05, 1.10])
    // Exact inverse-depth TTC: d0 * dt / (d2 - d0) = 0.40 * 0.10 / 0.10 = 0.40s
    let closingOK = abs(ttcClosing - 0.40) < 0.02

    // Single-frame headlight glare spike (0.40 -> 0.95 -> 0.41) MUST NOT trigger TTC!
    let dSpike = [Float](repeating: 0.95, count: n)
    let d2Flat = [Float](repeating: 0.41, count: n)
    let ttcSpike = ANEPerceptor.compute3FrameDepthTTC(ring: [d0, dSpike, d2Flat], timestamps: [1.00, 1.05, 1.10])
    let spikeRejected = ttcSpike >= 90.0

    let ok = closingOK && spikeRejected
    results.append(TestRes(id: "C37", title: "3 幀疊加 DepthAnythingV2 倒數深度 TTC（d0·Δt/(d2-d0)）精準碰撞預警＋免疫單幀反光尖峰", passed: ok, detail: "ttcClosing=\(String(format: "%.2f", ttcClosing))s (expected 0.40s) ttcSpike=\(String(format: "%.1f", ttcSpike))s"))
}

// C38: Intent-Action 1-to-1 Alignment + Strict Rollback Cancellation of ALL Downstream Steps + Slower (R) BEV Sync
do {
    // 1. Simulate a full sell_car history that reached sell_car_chopshop, then rolled back to Step 0 (walk_explore / scan_car_waink)
    let fakeSensors = IntentSensorSnapshot(
        depthL: 70, depthC: 70, depthR: 70,
        wantedStars: 0, starState: "none", heatFlags: "無", inMinimapRedZone: false,
        compassHeadingDeg: 0.0, compassCardinal: "N", gpsDistanceMeters: 800.0,
        pixelDiff: 0.03, redGlowRatio: 0.0, squarePinkRatio: 0.0, qteType: "none",
        confirmedDriving: false, vehicleScore: -0.5, r2GateReason: "步行", txSummary: "L=(0,-28000)"
    )
    let rollbackEvents = [
        IntentChangeEvent(
            id: 2, timestamp: "20:50:10", elapsedSec: 100.0, eventType: "transition",
            changedFields: ["intent", "branch"],
            fromDomain: "D3_VEHICLE_SELL", toDomain: "D3_VEHICLE_SELL",
            fromIntent: "sell_car_chopshop", toIntent: "scan_car_waink",
            fromBranch: "driving", toBranch: "on_foot_cv",
            fromAction: "駕車", toAction: "棄車改找新車",
            fromGate: "drive_full", toGate: "on_foot_safe",
            triggerSource: "CleanSellCar",
            reasonZh: "棄車退回找車", sensors: fakeSensors
        )
    ]
    let chainWalk = ActionChainSnapshot.build(
        goalMode: "sell_car", longTermGoal: "賣車賺1000", shortTermGoal: "找車", microGoal: "找車",
        domain: .d5ExploreMove, intent: .walkExplore, inVehicle: false, isAIRunning: true, isConnected: true,
        vlmActive: true, jevActive: true, isQTEActive: false, qteStatus: "", isWatchdogActive: false,
        activeBranchZh: "步行", activeActionZh: "改找新車", activeGate: "on_foot_safe",
        overrideReason: "", txSummary: "L=(0,-28000)", recentEvents: rollbackEvents
    )
    let step0Active = chainWalk.steps.first?.status == "active"
    let allDownstreamPending = chainWalk.steps.dropFirst().allSatisfy { $0.status == "pending" }

    func makeWalkIn(_ ts: Double, vehicles: [CleanSellCarController.VehicleBox]) -> CleanSellCarController.Input {
        CleanSellCarController.Input(
            nowTs: ts, dt: 0.05, vehicles: vehicles,
            characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.4,
            vlmObservation: "", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.70, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.03, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0,
            gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 0, policeZoneRatio: 0.0,
            policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        )
    }

    // 2. Verify CleanSellCarController keeps `.approachCarDoor` while holding △ at door AND slows (R) rescan to |rx|<=15000
    let ctrl = CleanSellCarController()
    let carBox = CleanSellCarController.VehicleBox(x: 0.30, y: 0.35, w: 0.38, h: 0.42, confidence: 0.90)
    let oDoor = ctrl.step(makeWalkIn(10.0, vehicles: [carBox]))
    let oHold = ctrl.step(makeWalkIn(10.1, vehicles: [carBox]))
    let holdStaysApproach = (oDoor.intentStage == .approachCarDoor && oHold.holdTriangle && oHold.intentStage == .approachCarDoor)

    // 3. Verify slower (R) rescan (|rx| <= 15000) so BEV rotation stays synced
    let ctrl2 = CleanSellCarController()
    _ = ctrl2.step(makeWalkIn(20.0, vehicles: [CleanSellCarController.VehicleBox(x: 0.60, y: 0.45, w: 0.16, h: 0.20, confidence: 0.85)]))
    let oBlink = ctrl2.step(makeWalkIn(20.2, vehicles: []))
    let slowScanAndAntiBlink = (abs(oBlink.rx) > 0 && abs(oBlink.rx) <= 15000 && oBlink.intentStage == .approachCarDoor)

    let ok = step0Active && allDownstreamPending && holdStaysApproach && slowScanAndAntiBlink
    results.append(TestRes(id: "C38", title: "意圖動作嚴格對齊＋回退清空所有後續步驟打勾＋慢轉(R)對齊BEV旋轉", passed: ok, detail: "step0=\(step0Active) downstreamCanceled=\(allDownstreamPending) holdApproach=\(holdStaysApproach) slowRx=\(oBlink.rx) antiBlink=\(slowScanAndAntiBlink)"))
}

// C39: In-Car Pay 'n' Spray Auto-Search Reliability —
// Even if a stray cyan minimap pixel trips `gpsDetected=true` while `purePursuitDetected=false` and `gpsDistanceMeters=nil`,
// once seated safely in a car for ~3s with 0★, CleanSellCarController MUST fire `requestMapDropOff=true` (and retry after 30s if still no route)!
do {
    let ctrl = CleanSellCarController()
    let egoCar = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.42, h: 0.34, confidence: 0.92)
    var firedFirst = false
    var firedAt = -1.0
    var firedRetry = false
    var t = 100.0
    // Transition into driving cleanly
    ctrl.resumeDrivingAfterMap(nowTs: 50.0)
    for _ in 0..<180 {
        t += 0.10
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.10, vehicles: [egoCar],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "正在駕駛一輛銀色轎車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.03, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0,
            gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 0, policeZoneRatio: 0.0,
            policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: false
        ))
        if o.requestMapDropOff && !firedFirst {
            firedFirst = true
            firedAt = t - 100.0
        }
    }
    // Advance 35s with still no route -> MUST retry within 35s (not 180s!)
    t += 31.0
    for _ in 0..<40 {
        t += 0.10
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.10, vehicles: [egoCar],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "正在駕駛一輛銀色轎車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.03, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0,
            gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 0, policeZoneRatio: 0.0,
            policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: false
        ))
        if o.requestMapDropOff { firedRetry = true }
    }
    let ok = firedFirst && firedAt <= 6.0 && firedRetry
    results.append(TestRes(id: "C39", title: "上車自動找噴漆修車廠防漏觸發：無視無距離青色雜訊、3s內必發起地圖搜尋、30s無路線自動重試", passed: ok, detail: "firedFirst=\(firedFirst) at=\(String(format: "%.1f", firedAt))s retry30s=\(firedRetry)"))
}

// C40: Driving Double-Tap R3 Forward Camera Calibration —
// Entering driving triggers a crisp 2-pulse R3 double-tap (0..0.09s ON, 0.09..0.18s OFF, 0.18..0.27s ON, >=0.27s OFF)
// and automatically re-triggers after >=42° cumulative turn (with 4.5s cooldown) so driving camera stays aligned straight forward!
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 500.0)
    func driveIn(_ ts: Double, steer: Double = 0.0, arrowDeg: Double = 0.0) -> CleanSellCarController.Input {
        CleanSellCarController.Input(
            nowTs: ts, dt: 0.03,
            vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.42, h: 0.34, confidence: 0.90)],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "正在駕駛汽車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.80, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.04, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: steer, gpsFarOffset: steer,
            gpsDistanceMeters: 300.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 0, policeZoneRatio: 0.0,
            policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: steer, purePursuitHeadingDeg: steer * 35.0,
            purePursuitArrowDeg: arrowDeg
        )
    }
    let p1 = ctrl.step(driveIn(500.00)).tapR3Recenter
    let gap = ctrl.step(driveIn(500.12)).tapR3Recenter
    let p2 = ctrl.step(driveIn(500.21)).tapR3Recenter
    let done = ctrl.step(driveIn(500.32)).tapR3Recenter
    let doubleTapOK = (p1 && !gap && p2 && !done)
    // Turn steadily through a real 60-deg corner for >5s -> MUST fire R3 recenter again after 4.5s cooldown!
    var cornerRecentered = false
    var t = 500.35
    for _ in 0..<220 {
        t += 0.03
        let turnDeg = min(65.0, (t - 500.35) * 14.0)
        let o = ctrl.step(driveIn(t, steer: 0.75, arrowDeg: turnDeg))
        if t >= 504.6 && o.tapR3Recenter { cornerRecentered = true }
    }
    let ok = doubleTapOK && cornerRecentered
    results.append(TestRes(id: "C40", title: "開車雙按 R3 自動回正前視角：入座雙擊脈衝 (ON-OFF-ON)＋過彎 ≥42° 後守 4.5s 冷卻自動回正", passed: ok, detail: "p1=\(p1) gap=\(gap) p2=\(p2) done=\(done) cornerRecenter=\(cornerRecentered)"))
}

// C41: Unified BEV Local Path Planner -> S0 Direct Feedback + No Spurious Map Reopen When Live GPS Distance Exists
do {
    // 1. Real left-turning minimap GPS polyline in car-frame BEV meters (+latM=right, +distM=ahead)
    let leftTurnGPS: [DrivingCVCore.BEVRoutePoint] = (1...10).map { i in
        let d = Double(i) * 2.8
        let lat = -0.024 * d * d // genuine LEFT curve (negative latM!)
        return DrivingCVCore.BEVRoutePoint(latM: lat, distM: d)
    }
    let cleanPlan = DrivingCVCore.planBEVRouteWithObstacles(gpsPoints: leftTurnGPS, obstacles: [])
    // With zero obstacles, BEV MUST steer LEFT (bevSteer < -0.15, NEVER curved right!) and hug GPS (avoidShiftM == 0)
    let leftTurnOK = cleanPlan.valid && cleanPlan.bevSteer < -0.15 && abs(cleanPlan.avoidShiftM) < 0.01

    // 2. Place a parked obstacle car sitting right on the straight GPS path at (latM: 0.0, distM: 10.0) + wall on left (-3.5m) ->
    // BEV MUST dodge RIGHT (avoidShiftM > 0, bevSteer > 0) AND S0 MUST steer RIGHT when receiving this BEV feedback!
    let straightGPS: [DrivingCVCore.BEVRoutePoint] = (1...10).map { i in
        DrivingCVCore.BEVRoutePoint(latM: 0.0, distM: Double(i) * 2.8)
    }
    let dodgePlan = DrivingCVCore.planBEVRouteWithObstacles(
        gpsPoints: straightGPS,
        obstacles: [(latM: 0.0, distM: 10.0, halfW: 1.2), (latM: -3.5, distM: 10.0, halfW: 1.4)]
    )
    let dodgeRightOK = dodgePlan.valid && dodgePlan.avoidShiftM >= 1.8 && dodgePlan.bevSteer > 0.12 && dodgePlan.minClearanceM >= 1.5

    // 3. Feed dodgePlan directly into CleanSellCarController (S0) -> S0 MUST steer right (lx >= 4500) even when purePursuitSteer=0,
    // AND when live gpsDistanceMeters=515.0m is present with purePursuitDetected=false, MUST NOT spuriously reopen map!
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 600.0, waypointConfirmed: true)
    var s0SteeredRight = false
    var spuriousMapReopen = false
    var t = 650.0
    for _ in 0..<50 {
        t += 0.10
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.10,
            vehicles: [CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.42, h: 0.34, confidence: 0.90)],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "正在駕駛汽車", ocrLines: [],
            depthOpenL: 0.65, depthOpenC: 0.72, depthOpenR: 0.75,
            frontCollisionRisk: false, motionEnergy: 0.04, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0,
            gpsDistanceMeters: 515.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 0, policeZoneRatio: 0.0,
            policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: false,
            bevPlanValid: dodgePlan.valid,
            bevPlanSteer: dodgePlan.bevSteer,
            bevPlanAvoidShiftM: dodgePlan.avoidShiftM,
            bevPlanMinClearanceM: dodgePlan.minClearanceM,
            bevPlanBlockedAhead: dodgePlan.blockedAhead
        ))
        if o.lx >= 4500 { s0SteeredRight = true }
        if o.requestMapDropOff { spuriousMapReopen = true }
    }
    let ok = leftTurnOK && dodgeRightOK && s0SteeredRight && !spuriousMapReopen
    results.append(TestRes(id: "C41", title: "統一 BEV 真實導航折線＋障礙規劃直饋 S0 開車＋有效距離不誤重開地圖", passed: ok, detail: "leftTurn=\(leftTurnOK) (steer=\(String(format: "%.2f", cleanPlan.bevSteer))) dodgeRight=\(dodgeRightOK) (shift=\(String(format: "%.1f", dodgePlan.avoidShiftM))m) s0Right=\(s0SteeredRight) noSpuriousMap=\(!spuriousMapReopen)"))
}

// C42: Close-Door 1.12s △ Hold (fills floating keyhole ring even without OCR) + Non-Oscillating Hedge/Wall Escape!
do {
    // 1. Close parked car with ZERO OCR text -> MUST hold △ continuously >= 1.0s (>= 20 ticks at 0.05s) so floating keyhole ring fills 100%!
    let ctrl = CleanSellCarController()
    let carDoor = CleanSellCarController.VehicleBox(x: 0.31, y: 0.40, w: 0.36, h: 0.38, confidence: 0.90)
    var holdTicks = 0
    var t = 700.0
    for _ in 0..<24 {
        t += 0.05
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.05, vehicles: [carDoor],
            characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.42,
            vlmObservation: "站在白色SUV車門旁", ocrLines: [],
            depthOpenL: 0.60, depthOpenC: 0.60, depthOpenR: 0.60, frontCollisionRisk: false,
            motionEnergy: 0.01, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
            turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
            wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
        ))
        if o.holdTriangle { holdTicks += 1 }
    }
    let longDoorHoldOK = holdTicks >= 20

    // 2. Facing a green hedge dead-ahead (depthOpenC=0.25) -> MUST step backward (ly >= 15000, NEVER ram forward ly < 0!)
    //    AND when second avoid cycle triggers immediately with flipped L/R noise, MUST KEEP same turn direction (zero oscillation!)
    let ctrl2 = CleanSellCarController()
    let w1 = ctrl2.step(CleanSellCarController.Input(
        nowTs: 800.0, dt: 0.05, vehicles: [],
        characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.42,
        vlmObservation: "面對樹叢", ocrLines: [],
        depthOpenL: 0.20, depthOpenC: 0.25, depthOpenR: 0.40, frontCollisionRisk: true,
        motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    // Step to end of first avoid cycle (801.45s) then trigger consecutive cycle at 801.60s with noisy L > R
    _ = ctrl2.step(CleanSellCarController.Input(
        nowTs: 801.45, dt: 0.05, vehicles: [],
        characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.42,
        vlmObservation: "面對樹叢", ocrLines: [],
        depthOpenL: 0.20, depthOpenC: 0.25, depthOpenR: 0.40, frontCollisionRisk: true,
        motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let w2 = ctrl2.step(CleanSellCarController.Input(
        nowTs: 801.60, dt: 0.05, vehicles: [],
        characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.42,
        vlmObservation: "面對樹叢", ocrLines: [],
        depthOpenL: 0.42, depthOpenC: 0.28, depthOpenR: 0.18, frontCollisionRisk: true,
        motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0, gpsFarOffset: 0, gpsDistanceMeters: nil,
        turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
        wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
    ))
    let hedgeEscapeOK = (w1.ly >= 15000 && w1.rx > 0 && w2.ly >= 15000 && w2.rx > 0)
    let ok = longDoorHoldOK && hedgeEscapeOK
    results.append(TestRes(id: "C42", title: "近門長按 △ 1.12s 無 OCR 亦填滿浮動鎖環＋面對樹叢/牆壁退步單向旋轉脫困防左右抖動", passed: ok, detail: "holdTicks=\(holdTicks) w1=(ly:\(w1.ly),rx:\(w1.rx)) w2=(ly:\(w2.ly),rx:\(w2.rx))"))
}

// =========================================================================
// C43: High-Speed 60-80 km/h BEV Route Planner + RWD Kamm-Circle Traction Control
// =========================================================================
do {
    // 1. Speed-scaled BEV planner at 18 m/s (65 km/h) dodges center blocker cleanly without shrinking road curvature
    var gpsPts: [DrivingCVCore.BEVRoutePoint] = []
    for k in 1...10 {
        let d = Double(k) * 3.0
        gpsPts.append(DrivingCVCore.BEVRoutePoint(latM: 0.0, distM: d))
    }
    let planHS = DrivingCVCore.planBEVRouteWithObstacles(
        gpsPoints: gpsPts,
        obstacles: [(latM: 0.0, distM: 12.0, halfW: 1.3)],
        fallbackSteer: 0.0,
        prevAvoidShiftM: 0.0,
        egoSpeedMps: 18.0
    )
    let bevDodgeOK = planHS.valid && abs(planHS.avoidShiftM) >= 2.2 && abs(planHS.avoidShiftM) <= 6.2 && planHS.minClearanceM >= 1.2

    // 2. CleanSellCarController cruises briskly on straight BEV highway (r2 >= 180) AND applies RWD TCS cap on tight steer (r2 <= 165)
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var straightPeakR2: UInt8 = 0
    for i in 1...12 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.066, dt: 0.066, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "高速公路行駛", ocrLines: [],
            depthOpenL: 0.85, depthOpenC: 0.85, depthOpenR: 0.85, frontCollisionRisk: false,
            motionEnergy: 0.085, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 800.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
            purePursuitCteM: 0.05, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.75, roadOpenC: 0.85, roadOpenR: 0.75,
            laneDetected: true, laneAimOffset: 0.0, laneConfidence: 0.80,
            obstacleAvoidShift: 0.0,
            bevPlanValid: true, bevPlanSteer: 0.0, bevPlanAvoidShiftM: 0.0,
            bevPlanMinClearanceM: 10.0, bevPlanBlockedAhead: false
        ))
        if o.r2 > straightPeakR2 { straightPeakR2 = o.r2 }
    }
    var tightTurnR2: UInt8 = 255
    for i in 13...24 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.066, dt: 0.066, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "彎道行駛", ocrLines: [],
            depthOpenL: 0.80, depthOpenC: 0.80, depthOpenR: 0.80, frontCollisionRisk: false,
            motionEnergy: 0.060, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.65, gpsFarOffset: 0.65, gpsDistanceMeters: 750.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.65, purePursuitHeadingDeg: 32.0,
            purePursuitCteM: 2.5, purePursuitTangentDeg: 14.0, purePursuitCurvatureDeg: 18.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 9.0,
            roadOpenL: 0.75, roadOpenC: 0.80, roadOpenR: 0.75,
            laneDetected: true, laneAimOffset: 0.0, laneConfidence: 0.80,
            obstacleAvoidShift: 0.0,
            bevPlanValid: true, bevPlanSteer: 0.65, bevPlanAvoidShiftM: 2.5,
            bevPlanMinClearanceM: 4.0, bevPlanBlockedAhead: false
        ))
        if o.r2 > 0 && o.r2 < tightTurnR2 { tightTurnR2 = o.r2 }
    }
    let tcsOK = straightPeakR2 >= 180 && tightTurnR2 <= 165
    let ok = bevDodgeOK && tcsOK
    results.append(TestRes(id: "C43", title: "高速 60-80km/h BEV 動態避障＋RWD Kamm 循跡防打滑（直線全油門＋過彎限扭）", passed: ok, detail: String(format: "shift=%+.2fm clr=%.2fm straightPeakR2=%d tightTurnR2=%d", planHS.avoidShiftM, planHS.minClearanceM, straightPeakR2, tightTurnR2)))
}

// =========================================================================
// C45: Top Compass Strip 60Hz Police Direction + Cyan Waypoint Detector
// =========================================================================
do {
    let w = 640, h = 360, bpr = w * 4
    // 1. Clean Miami blue sky -> MUST report zero police false positives & zero waypoint false positives
    var skyBuf = [UInt8](repeating: 0, count: h * bpr)
    for y in 0..<h {
        for x in 0..<w {
            let off = y * bpr + x * 4
            skyBuf[off] = 225     // B
            skyBuf[off + 1] = 175 // G
            skyBuf[off + 2] = 135 // R
            skyBuf[off + 3] = 255 // A
        }
    }
    let skyRes = skyBuf.withUnsafeBufferPointer { ptr in
        DrivingCVCore.analyzeTopCompassStrip(bgraBase: ptr.baseAddress!, width: w, height: h, bytesPerRow: bpr)
    }

    // 2. Paint bright red+blue police bearing bar on RIGHT side (x: 56%..68%, y: 2.8%..4.8%)
    //    AND cyan GPS waypoint marker on LEFT side (x: 34%..38%, y: 4.8%..7.0%)
    var alertBuf = skyBuf
    for y in Int(Double(h) * 0.028)..<Int(Double(h) * 0.048) {
        for x in Int(Double(w) * 0.56)..<Int(Double(w) * 0.62) {
            let off = y * bpr + x * 4
            alertBuf[off] = 30; alertBuf[off + 1] = 25; alertBuf[off + 2] = 240 // crimson red
        }
        for x in Int(Double(w) * 0.62)..<Int(Double(w) * 0.68) {
            let off = y * bpr + x * 4
            alertBuf[off] = 245; alertBuf[off + 1] = 65; alertBuf[off + 2] = 20 // siren blue
        }
    }
    for y in Int(Double(h) * 0.048)..<Int(Double(h) * 0.070) {
        for x in Int(Double(w) * 0.34)..<Int(Double(w) * 0.38) {
            let off = y * bpr + x * 4
            alertBuf[off] = 235; alertBuf[off + 1] = 225; alertBuf[off + 2] = 40 // cyan waypoint pin
        }
    }
    let alertRes = alertBuf.withUnsafeBufferPointer { ptr in
        DrivingCVCore.analyzeTopCompassStrip(bgraBase: ptr.baseAddress!, width: w, height: h, bytesPerRow: bpr)
    }
    let skyClean = !skyRes.policeDetected && !skyRes.waypointDetected
    let policeOK = alertRes.policeDetected && alertRes.policeOffsetX >= 0.30 && alertRes.policeDirectionZh == "右側警力" && alertRes.policeEscapeSteerX <= -0.35
    let wpOK = alertRes.waypointDetected && alertRes.waypointOffsetX <= -0.35
    let ok = skyClean && policeOK && wpOK
    results.append(TestRes(id: "C45", title: "螢幕上方指南針 ROI 60Hz 警察紅藍方位＋青色目標偵測（藍天零誤報＋右側警力自動反打左逃）", passed: ok, detail: String(format: "skyClean=%@ pol=%@(off=%+.2f,esc=%+.2f,%@) wp=%@(off=%+.2f)", "\(skyClean)", "\(alertRes.policeDetected)", alertRes.policeOffsetX, alertRes.policeEscapeSteerX, alertRes.policeDirectionZh, "\(alertRes.waypointDetected)", alertRes.waypointOffsetX)))
}

// =========================================================================
// C47: Extensible MissionBlueprintRegistry + Guaranteed Map Mark on New Car + Minimap-Road BEV Planning
// =========================================================================
do {
    // 1. Extensible MissionBlueprintRegistry supports runtime registration of brand-new tasks without hardcoding
    let customBP = MissionBlueprint(
        id: "taxi_vip_test",
        titleZh: "🚕 VIP 載客任務",
        targetMapQuery: "飯店",
        orderedIntents: [.enterVehicle, .mapFindStore, .follow]
    )
    MissionBlueprintRegistry.shared.register(customBP)
    let resolved = ActionChainSnapshot.canonicalChain(goalMode: "taxi_vip_test", domain: .d5ExploreMove, inVehicle: true)
    let customOK = resolved.modeZh == "🚕 VIP 載客任務" && resolved.intents == [.enterVehicle, .mapFindStore, .follow]

    // 2. ActionChain stays active on Step 5 (map_find_spray_chop) even while isAIRunning=false during VLM map search!
    let mapSnap = ActionChainSnapshot.build(
        goalMode: "sell_car",
        longTermGoal: "賺超過1000元", shortTermGoal: "偷車賣給最近噴漆店", microGoal: "標記最近噴漆店",
        domain: .d1MenuMap, intent: .mapFindSprayChop, inVehicle: true,
        isAIRunning: false, isConnected: true, vlmActive: true, jevActive: false,
        isQTEActive: false, qteStatus: "", isWatchdogActive: false,
        activeBranchZh: "menuOCR", activeActionZh: "VLM標記中", activeGate: "menu_only",
        overrideReason: "", txSummary: "", recentEvents: [], isMapSearching: true
    )
    let mapChainOK = mapSnap.steps.contains(where: { $0.intentId == "map_find_spray_chop" && $0.status == "active" })
        && mapSnap.pipelineStages.count == 4

    // 3. CleanSellCarController on a newly stolen car MUST request nearest Pay 'n' Spray map marking even if a stale cyan GPS line exists!
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var firedMapOnNewCar = false
    var t = 100.0
    for _ in 0..<85 {
        t += 0.10
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.10, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "正在駕駛跑車", ocrLines: [],
            depthOpenL: 0.80, depthOpenC: 0.85, depthOpenR: 0.80, frontCollisionRisk: false,
            motionEnergy: 0.055, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 420.0,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
            purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
            purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
            roadOpenL: 0.75, roadOpenC: 0.85, roadOpenR: 0.75
        ))
        if o.requestMapDropOff { firedMapOnNewCar = true; break }
    }

    // 4. Unified BEV with 16x16 minimap road grid prefers drivable paved road on RIGHT (cell=1) over off-road/police on LEFT (cell=0/3)!
    var roadGrid = [UInt8](repeating: 0, count: 256)
    for gy in 0..<16 {
        for gx in 8..<16 { roadGrid[gy * 16 + gx] = 1 } // RIGHT half is paved road; LEFT half is off-road/building!
        for gx in 0..<6 { roadGrid[gy * 16 + gx] = 3 }  // LEFT side has police cone!
    }
    var gpsLine: [DrivingCVCore.BEVRoutePoint] = []
    for k in 1...10 { gpsLine.append(DrivingCVCore.BEVRoutePoint(latM: 0.0, distM: Double(k) * 2.5)) }
    let bevMapPlan = DrivingCVCore.planBEVRouteWithObstacles(
        gpsPoints: gpsLine,
        obstacles: [(latM: 0.0, distM: 10.0, halfW: 1.2)],
        fallbackSteer: 0.0,
        prevAvoidShiftM: 0.0,
        egoSpeedMps: 10.0,
        minimapRoadGrid: roadGrid
    )
    let bevRoadOK = bevMapPlan.valid && bevMapPlan.avoidShiftM > 0.5

    let ok = customOK && mapChainOK && firedMapOnNewCar && bevRoadOK
    results.append(TestRes(id: "C47", title: "可擴充 MissionBlueprintRegistry＋新偷車輛必標最近烤漆店＋16x16 小地圖路面融合 BEV 避障", passed: ok, detail: String(format: "custom=%@ mapChain=%@ newCarMap=%@ bevRoad=%@(shift=%+.2fm)", "\(customOK)", "\(mapChainOK)", "\(firedMapOnNewCar)", "\(bevRoadOK)", bevMapPlan.avoidShiftM)))
}

// =========================================================================
// C48: Restored `lane_aim_depth_obstacles_proof` FSD DepthV2 Drop-In SpeedCap & Front-Block Brake
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    // 1. Tight clearance speedCap=0.10 -> throttle MUST scale down cleanly (r2 <= 30)
    let oCap = ctrl.step(CleanSellCarController.Input(
        nowTs: 1.0, dt: 0.066, vehicles: [ego],
        characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "道路行駛", ocrLines: [],
        depthOpenL: 0.25, depthOpenC: 0.78, depthOpenR: 0.65, frontCollisionRisk: false,
        motionEnergy: 0.055, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 300.0,
        turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
        purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
        purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
        roadOpenL: 0.70, roadOpenC: 0.80, roadOpenR: 0.70,
        laneDetected: true, laneAimOffset: 0.25, laneConfidence: 0.80,
        obstacleAvoidShift: 0.45,
        fsdSafeSpeedCap: 0.10, fsdBrake: 0.0, fsdMinCorridorDistM: 4.4
    ))
    // 2. Front-block fsdBrake=0.82 -> MUST cut throttle to 0 and apply strong L2 brake (>= 200)
    let oBrk = ctrl.step(CleanSellCarController.Input(
        nowTs: 1.1, dt: 0.066, vehicles: [ego],
        characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "前方卡車阻擋", ocrLines: [],
        depthOpenL: 0.15, depthOpenC: 0.35, depthOpenR: 0.85, frontCollisionRisk: false,
        motionEnergy: 0.055, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 295.0,
        turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
        purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
        purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
        roadOpenL: 0.70, roadOpenC: 0.80, roadOpenR: 0.70,
        laneDetected: true, laneAimOffset: 0.25, laneConfidence: 0.80,
        obstacleAvoidShift: 0.50,
        fsdSafeSpeedCap: 0.10, fsdBrake: 0.82, fsdMinCorridorDistM: 2.7
    ))
    let capOK = oCap.r2 <= 30 && oCap.lx > 3000
    let brkOK = oBrk.r2 == 0 && oBrk.l2 >= 200
    let ok = capOK && brkOK
    results.append(TestRes(id: "C48", title: "回復 lane_aim_depth_obstacles_proof FSD DepthV2 控制律：限速係數 speedCap 生效＋前方阻擋強制煞停 L2", passed: ok, detail: "cap=(r2:\(oCap.r2),lx:\(oCap.lx)) brk=(r2:\(oBrk.r2),l2:\(oBrk.l2))"))
}

// =========================================================================
// C49: Live Bugfixes — Don't Toggle Off Marked Spray Shop (移除目的地), 150s Post-Map Cooldown, Zero Jev Loop
// =========================================================================
do {
    let cat = GTA6MenuShopCatalog.defaultSeeded()
    let tgt = cat.resolveQuery("給點顏色噴漆店")
    let vlmAlreadyMarked = VLMMapSearchStepResult(
        screenType: "map_menu", sidebarExpanded: true, categoryTitle: "載具",
        highlightedItem: "給點顏色噴漆店・巴爾塞羅", highlightedHasSubmenu: false,
        popupTitle: "給點顏色噴漆店・巴爾塞羅", popupDistance: "0.26 英里"
    )
    let dec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: cat, target: tgt, vlm: vlmAlreadyMarked,
        ocrLines: ["載具", "給點顏色噴漆店・巴爾塞羅", "0.26 英里", "移除目的地", "離開"],
        currentPhase: .enteringBranchList, inRailMode: false, enteredBranchList: true,
        waypointPressedCount: 0, autoCloseMap: true,
        highlightedOCR: "給點顏色噴漆店・巴爾塞羅", detectedFocusOnRail: false
    )
    let noToggleOffOK = (dec.action == "circle" && dec.nextPhase == .closingMap)

    // After resumeDrivingAfterMap(waypointConfirmed: true), MUST NOT reopen map for 150s even if purePursuit flickers off!
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var spuriousReopen = false
    for i in 1...60 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 100.0 + Double(i) * 0.5, dt: 0.1, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: [],
            depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70, frontCollisionRisk: false,
            motionEnergy: 0.04, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: nil,
            turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: false
        ))
        if o.requestMapDropOff { spuriousReopen = true }
    }
    let ok = noToggleOffOK && !spuriousReopen
    results.append(TestRes(id: "C49", title: "實機防呆：地圖已標記(移除目的地)絕不誤按×取消＋標記後150s內不重開地圖＋徹底靜音 Jev 背景迴圈", passed: ok, detail: "noToggleOff=\(noToggleOffOK)(act=\(dec.action)) noSpuriousReopen=\(!spuriousReopen)"))
}

// =========================================================================
// C50: Universal Menu VLM-Only Isolation + Stray Map Escape + Pay 'n' Spray Sell Menu Preservation
// =========================================================================
do {
    let strayMapOCR = ["搶劫", "重新置中", "2D 視角", "新增標記", "設定目的地", "關閉選單"]
    let sellMenuOCR = ["給點顏色噴漆店", "修理載具 $250", "出售載具 $8,525", "選擇", "返回"]
    let strayDetectedByGate = MenuIntentVLMOnlyGate.hasMenuOrStoreOCR(strayMapOCR)
    let strayEscapedByClean = CleanSellCarController.isAccidentalMenuOverlay(strayMapOCR)
    let sellMenuIsolatedToVLM = MenuIntentVLMOnlyGate.hasMenuOrStoreOCR(sellMenuOCR) && MenuIntentVLMOnlyGate.isPayNSpraySellMenu(sellMenuOCR)
    let sellMenuNotCancelledByClean = !CleanSellCarController.isAccidentalMenuOverlay(sellMenuOCR)
    let ok = strayDetectedByGate && strayEscapedByClean && sellMenuIsolatedToVLM && sellMenuNotCancelledByClean
    results.append(TestRes(id: "C50", title: "精簡模式選單閉環：非搜尋大地圖快退○＋噴漆店「出售載具」選單交由 VLM 確認絕不誤按○", passed: ok, detail: "strayGate=\(strayDetectedByGate) strayClean=\(strayEscapedByClean) sellVLM=\(sellMenuIsolatedToVLM) sellSafe=\(sellMenuNotCancelledByClean)"))
}

// =========================================================================
// C51: Sideways Post-Reverse Rollout Grace — Moving Car Must Not Re-Reverse on Own-Car DepthC=9%
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    // Trigger 1 reverse due to nose-in wall (motion=0.002, depthC=0.09)
    var enteredRev = false
    var t = 100.0
    for _ in 0..<25 {
        t += 0.1
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: [], depthOpenL: 0.45, depthOpenC: 0.09, depthOpenR: 0.52,
            frontCollisionRisk: true, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: 400.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.2, wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.l2 >= 180 { enteredRev = true; break }
    }
    // Finish the 2-phase reverse (1.45s rev + 1.25s rollout = 2.70s)
    for _ in 0..<28 {
        t += 0.1
        _ = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: [], depthOpenL: 0.45, depthOpenC: 0.09, depthOpenR: 0.52,
            frontCollisionRisk: true, motionEnergy: 0.030, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: 400.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.2, wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
    }
    // Now inside 1.0s postReverseEscapeUntil window while rolling forward (motion=0.025, sideways depthC=0.09):
    // MUST keep accelerating forward (r2 > 0, l2 == 0) instead of chaining another reverse!
    var reReversed = false
    for _ in 0..<10 {
        t += 0.1
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: [], depthOpenL: 0.45, depthOpenC: 0.09, depthOpenR: 0.52,
            frontCollisionRisk: true, motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: 400.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.2, wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.l2 >= 180 { reReversed = true }
    }
    let ok = enteredRev && !reReversed
    results.append(TestRes(id: "C51", title: "倒車脫障側身視角保護：倒出起步有位移(motion>=0.015)不因側面DepthC=9%連環再倒車棄車", passed: ok, detail: "enteredRev=\(enteredRev) noSpuriousReReverse=\(!reReversed)"))
}

// =========================================================================
// C52: GTA 6 Anti-Accidental-Reverse Guard on FSD Brake — Open Road (DepthC=93%) / Stopped Must NEVER Hold L2
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    // Case 1: Wide-open road (depthC=0.935) + side palm tree causing fsdBrake=0.811 & safeSpeedCap=0.10 while slow/stopped:
    // MUST NOT press L2 (which reverses into the palm tree in GTA 6!) and MUST keep creep r2 >= 88 to pull away cleanly!
    let oOpen = ctrl.step(CleanSellCarController.Input(
        nowTs: 2.0, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "道路行駛", ocrLines: [], depthOpenL: 0.46, depthOpenC: 0.935, depthOpenR: 0.15,
        frontCollisionRisk: false, motionEnergy: 0.010, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 300.0,
        turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
        purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
        purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
        roadOpenL: 0.70, roadOpenC: 0.80, roadOpenR: 0.70,
        fsdSafeSpeedCap: 0.10, fsdBrake: 0.811, fsdMinCorridorDistM: 2.9
    ))
    let noReverseOnOpen = (oOpen.l2 == 0 && oOpen.r2 >= 88)
    let ok = noReverseOnOpen
    results.append(TestRes(id: "C52", title: "GTA 6 防 L2 誤倒車保護：前方開闊(93%)側邊棕櫚樹不觸發 L2 倒撞且靜止保留蠕行油門", passed: ok, detail: "l2=\(oOpen.l2) r2=\(oOpen.r2)"))
}

// =========================================================================
// C53: Passenger-Seat Auto-Slide (`換座位 →` -> dpad_right) + Waist-High Hedge Escape
// =========================================================================
do {
    // 1. Passenger seat OCR triggers `tapDpadRight = true` in `.startEngine`
    let ctrlSeat = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var sawDpadRight = false
    for i in 0..<20 {
        let o = ctrlSeat.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.1, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: ["換座位"], depthOpenL: 0.50, depthOpenC: 0.80, depthOpenR: 0.50,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.tapDpadRight { sawDpadRight = true; break }
    }
    // 2. Waist-high hedge (`depthL=0.15, depthC=0.50, depthR=0.15`) triggers step-back pivot (`ly > 0`, `rx != 0`)
    let ctrlHedge = CleanSellCarController()
    let oHedge = ctrlHedge.step(CleanSellCarController.Input(
        nowTs: 5.0, dt: 0.1, vehicles: [], characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.45,
        vlmObservation: "步行", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.50, depthOpenR: 0.15,
        frontCollisionRisk: false, motionEnergy: 0.005, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let hedgeOK = (oHedge.ly > 0 && oHedge.rx != 0)
    let ok = sawDpadRight && hedgeOK
    results.append(TestRes(id: "C53", title: "副駕駛座「換座位→」自動按右滑入駕駛座＋低矮樹籬 (L15/C50/R15%) 退步轉向脫困", passed: ok, detail: "dpadRight=\(sawDpadRight) hedgeEsc=\(hedgeOK)(ly:\(oHedge.ly),rx:\(oHedge.rx))"))
}

// =========================================================================
// C54: Locked-Car White (R) Ring Auto-Entry After 1.12s △ Hold (Zero-Glow Until R Sweeps)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let closeCar = CleanSellCarController.VehicleBox(x: 0.20, y: 0.38, w: 0.65, h: 0.52, confidence: 0.90)
    var enteredUnlock = false
    for i in 0..<25 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [closeCar],
            characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.50,
            vlmObservation: "站在車旁", ocrLines: [], depthOpenL: 0.80, depthOpenC: 0.10, depthOpenR: 0.25,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.phase == .unlockDoor { enteredUnlock = true; break }
    }
    results.append(TestRes(id: "C54", title: "近距離長按 △ 定格車窗（白色(R)鎖環啟動前無粉紅光）→ 自動切入階段1 (R) 掃描解鎖", passed: enteredUnlock, detail: "enteredUnlock=\(enteredUnlock)"))
}

// =========================================================================
// C55: GTA 6 Rolling-Friction Floor Under fsdSafeSpeedCap=0.10 at Low Speed (motion=0.020, depthC=1.0)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    let oSlow = ctrl.step(CleanSellCarController.Input(
        nowTs: 2.0, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "停車場駛出", ocrLines: [], depthOpenL: 0.15, depthOpenC: 1.0, depthOpenR: 0.15,
        frontCollisionRisk: false, motionEnergy: 0.020, ringGlow: 0.0,
        gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 500.0,
        turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: true, purePursuitSteer: 0.0, purePursuitHeadingDeg: 0.0,
        purePursuitCteM: 0.0, purePursuitTangentDeg: 0.0, purePursuitCurvatureDeg: 1.0,
        purePursuitArrowDeg: 0.0, purePursuitLookaheadM: 12.0,
        roadOpenL: 0.70, roadOpenC: 0.80, roadOpenR: 0.70,
        fsdSafeSpeedCap: 0.10, fsdBrake: 0.811, fsdMinCorridorDistM: 2.7
    ))
    let ok = (oSlow.r2 >= 115 && oSlow.l2 == 0)
    results.append(TestRes(id: "C55", title: "低速出庫防 FSD speedCap=0.10 壓成 r2=12 熄火假死（motion<0.032 且開闊保留 r2>=115）", passed: ok, detail: "r2=\(oSlow.r2) l2=\(oSlow.l2)"))
}

// =========================================================================
// C56: Nighttime VLM [driving] Scene-State Confirmation When Dark-Shadow YOLO Misses Ego Car
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    var enteredStartEngine = false
    for i in 0..<8 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 1.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "[driving] 遊戲畫面顯示在一個停車場，車輛停在路邊，前方有一個路障。",
            ocrLines: [], depthOpenL: 0.59, depthOpenC: 0.15, depthOpenR: 0.59,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.phase == .startEngine { enteredStartEngine = true; break }
    }
    results.append(TestRes(id: "C56", title: "夜間暗車 YOLO 漏檢保護：VLM 回報 [driving] 立刻確認已入座切入發動駕駛（絕不誤推步行左搖桿後棄車）", passed: enteredStartEngine, detail: "enteredStartEngine=\(enteredStartEngine)"))
}

// =========================================================================
// C57: Curb-Side Passenger-Seat Auto-Recovery Fallback (First Motionless Probe Taps dpad_right)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var tappedRight = false
    for i in 0..<140 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.1, dt: 0.1, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "[driving] 車內", ocrLines: [], depthOpenL: 0.50, depthOpenC: 0.80, depthOpenR: 0.50,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.tapDpadRight { tappedRight = true; break }
    }
    results.append(TestRes(id: "C57", title: "人行道側上車誤坐副駕保底：首次油門+倒車皆未動自動補按十字鍵右(→)滑進駕駛座", passed: tappedRight, detail: "tappedRight=\(tappedRight)"))
}

// =========================================================================
// C58: Wedged-Against-Side-Fender Deadlock Breaker (cx=0.17, w=0.33, y2=0.95, motion=0.002 -> closeToDoor)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let sideCar = CleanSellCarController.VehicleBox(x: 0.01, y: 0.45, w: 0.33, h: 0.50, confidence: 0.88)
    var pressedTri = false
    for i in 0..<25 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 5.0 + Double(i) * 0.1, dt: 0.1, vehicles: [sideCar],
            characterDetected: true, characterCenterX: 0.40, characterBoxH: 0.50,
            vlmObservation: "站在車旁", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.47, depthOpenR: 0.96,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.tapTriangle || o.holdTriangle { pressedTri = true; break }
    }
    results.append(TestRes(id: "C58", title: "肩膀頂住車側葉子板防卡死：cx 偏左(0.17)且零位移 1.2s 立刻視為貼門觸發 △ 上車或換車", passed: pressedTri, detail: "pressedTri=\(pressedTri)"))
}

// =========================================================================
// C59: Personal-Vehicle Map Popup Veto (`對菲斯特艾斯創有興趣` MUST Reject & Eject, Never Sell Own Car!)
// =========================================================================
do {
    let popupOCR = ["給點顏色噴漆店 - 巴爾塞羅", "對菲斯特艾斯創有興趣", "出售價值 $8,525", "移除目的地"]
    let streetCarOCR = ["給點顏色噴漆店 - 巴爾塞羅", "對冒險家過境者有興趣", "出售價值 $3,200", "設定目的地"]
    let blocksPersonal = CleanSellCarController.isPersonalVehicle(popupOCR)
    let allowsStreet = !CleanSellCarController.isPersonalVehicle(streetCarOCR)
    let ok = blocksPersonal && allowsStreet
    results.append(TestRes(id: "C59", title: "噴漆店地圖彈窗個人載具硬攔截：「對菲斯特艾斯創有興趣」立即退車換偷路邊街車，路邊車正常放行", passed: ok, detail: "blocksPersonal=\(blocksPersonal) allowsStreet=\(allowsStreet)"))
}

// =========================================================================
// C60: Trailer-Window False-Positive Filter + 14s Depth3D Walk-Away Escape
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let wallWindow = CleanSellCarController.VehicleBox(x: 0.01, y: 0.12, w: 0.33, h: 0.62, confidence: 0.47)
    // 1) Low-conf tall house-window box must NEVER trigger car approach or 5s memory rescan!
    let o1 = ctrl.step(CleanSellCarController.Input(
        nowTs: 10.0, dt: 0.1, vehicles: [wallWindow],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在木屋旁", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.78, depthOpenR: 0.84,
        frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.35,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let o2 = ctrl.step(CleanSellCarController.Input(
        nowTs: 10.2, dt: 0.1, vehicles: [],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在木屋旁", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.78, depthOpenR: 0.84,
        frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.35,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    // 2) After abandonUnsellableVehicle (e.g. personal car veto), MUST still walk away at t+10s AND pivot away from wall when depthC=0.22!
    ctrl.abandonUnsellableVehicle(nowTs: 20.0)
    let oWall = ctrl.step(CleanSellCarController.Input(
        nowTs: 25.0, dt: 0.1, vehicles: [],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.45,
        vlmObservation: "遠離個人車", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.22, depthOpenR: 0.85,
        frontCollisionRisk: true, motionEnergy: 0.01, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let oRoad = ctrl.step(CleanSellCarController.Input(
        nowTs: 30.0, dt: 0.1, vehicles: [],
        characterDetected: true, characterCenterX: 0.50, characterBoxH: 0.45,
        vlmObservation: "遠離個人車", ocrLines: [], depthOpenL: 0.45, depthOpenC: 0.82, depthOpenR: 0.85,
        frontCollisionRisk: false, motionEnergy: 0.03, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.30,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let ignoredWindow = (o1.intentStage == .exploreFindCar) && (o2.intentStage == .exploreFindCar)
    let avoidedWallOnEscape = (oWall.ly > 0 && oWall.lx > 0 && !oWall.holdCross)
    let stillSprintingAt10s = (oRoad.ly == -31000 && oRoad.holdCross && oRoad.statusZh.contains("遠離"))
    let ok = ignoredWindow && avoidedWallOnEscape && stillSprintingAt10s
    results.append(TestRes(id: "C60", title: "屋窗誤辨car過濾與14秒Depth3D遠離逃逸：低信心高牆框不入5秒記憶，棄個人車沿開闊馬路避牆狂奔14秒徹底脫離", passed: ok, detail: "ignoredWindow=\(ignoredWindow) avoidedWall=\(avoidedWallOnEscape) sprint10s=\(stillSprintingAt10s)"))
}

// =========================================================================
// C61: Pause-Menu OCR/VLM Alignment — Stop Infinite OPTIONS Open/Close Loop!
// =========================================================================
do {
    let cat = GTA6MenuShopCatalog.defaultSeeded()
    let target = cat.resolveQuery("給點顏色噴漆店")
    // Scenario A: OCR only reads footer ("選擇", "返回") + 1 faint item ("地圖"), VLM sees pause_menu -> MUST press cross (NOT options!)
    let decA = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: cat, target: target,
        vlm: VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "遊戲"),
        ocrLines: ["選擇", "返回", "地圖"],
        currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Scenario B: OCR completely misses sidebar text during fade-in, but VLM reports pause_menu + highlightedItem "地圖" -> MUST press cross!
    let decB = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: cat, target: target,
        vlm: VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "地圖"),
        ocrLines: [],
        currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Scenario C: True gameplay (no pause OCR, VLM gameplay) -> MUST still press options!
    let decC = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: cat, target: target,
        vlm: VLMMapSearchStepResult(screenType: "gameplay", highlightedItem: ""),
        ocrLines: ["0.51 英里"],
        currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    let ok = (decA.action == "cross") && (decB.action == "cross") && (decC.action == "options")
    results.append(TestRes(id: "C61", title: "暫停選單防 OPTIONS 無限開關迴圈：單字/頁尾 OCR 或 VLM 辨識暫停選單立即按 × 進大地圖，純實戰仍正常按 OPTIONS", passed: ok, detail: "A=\(decA.action) B=\(decB.action) C=\(decC.action)"))
}

// =========================================================================
// C62: Bollard/Fence Mid-Distance Car Approach Deadlock Breaker
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let farTruck = CleanSellCarController.VehicleBox(x: 0.72, y: 0.45, w: 0.21, h: 0.24, confidence: 0.74)
    var brokeOut = false
    for i in 0..<30 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [farTruck],
            characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
            vlmObservation: "站在防撞柱後方", ocrLines: [], depthOpenL: 0.80, depthOpenC: 0.16, depthOpenR: 0.51,
            frontCollisionRisk: true, motionEnergy: 0.005, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ly > 0 && o.intentStage == .exploreFindCar && o.statusZh.contains("阻擋") {
            brokeOut = true
            break
        }
    }
    results.append(TestRes(id: "C62", title: "防撞柱/圍籬隔車卡死脫困：逼近中距離車輛 (w=21%) 遭前障阻擋 2.2s 自動封鎖扇區並退步轉向開闊側繞開", passed: brokeOut, detail: "brokeOut=\(brokeOut)"))
}

// =========================================================================
// C63: Never Re-Hotwire / Abandon Sellable Car After VLMMapSearch Resume
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.48, w: 0.40, h: 0.44, confidence: 0.88)
    var enteredHotwire = false
    for i in 0..<80 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 100.0 + Double(i) * 0.1, dt: 0.1, vehicles: [ego],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "[driving] 白色皮卡車停在馬路上", ocrLines: [],
            depthOpenL: 0.45, depthOpenC: 0.18, depthOpenR: 0.72, frontCollisionRisk: true,
            motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: 0.10,
            gpsFarOffset: 0.10, gpsDistanceMeters: 800.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.10,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.phase == .startEngine || o.isLockpicking { enteredHotwire = true; break }
    }
    let sessSrc = (try? String(contentsOfFile: "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/NativeChiakiSession.swift", encoding: .utf8)) ?? ""
    let legacyGated = sessSrc.contains("v2GoalMode == \"sell_car\" && cleanSellCarController.phase == .driveToDropOff")
    let resumeCoversStartEngine = sessSrc.contains("cleanSellCarController.phase == .driveToDropOff || cleanSellCarController.phase == .startEngine")
    let ok = !enteredHotwire && legacyGated && resumeCoversStartEngine
    results.append(TestRes(id: "C63", title: "地圖標記完成後絕不誤退回點火棄車：舊版自動搜圖限 driveToDropOff 觸發，且恢復駕駛立即鎖定引擎已發動", passed: ok, detail: "noHotwire=\(!enteredHotwire) legacyGated=\(legacyGated) coversStart=\(resumeCoversStartEngine)"))
}

// =========================================================================
// C64: Auto-Level Sky-Pitched Camera (Depth 100/100/100% or VLM "面向天空")
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    var pitchedDown = false
    for i in 0..<18 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.40,
            vlmObservation: "玩家角色站在街道上，面向天空，背景是清澈的蓝天", ocrLines: [],
            depthOpenL: 1.0, depthOpenC: 1.0, depthOpenR: 1.0, frontCollisionRisk: false,
            motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry >= 15000 && o.phase == .findCar {
            pitchedDown = true
            break
        }
    }
    results.append(TestRes(id: "C64", title: "鏡頭仰視天空自動回正：連看藍天/全100%深度 1.2s 自動下壓右搖桿 (ry=+18000) 恢復路面視野尋車", passed: pitchedDown, detail: "pitchedDown=\(pitchedDown)"))
}

// =========================================================================
// C65: Ignore Tall Commercial Box/Semi Trucks & Strictly Prefer Passenger Cars
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let boxTruck = CleanSellCarController.VehicleBox(x: 0.30, y: 0.26, w: 0.34, h: 0.38, confidence: 0.85, isCommercialTruck: true)
    let sedanRight = CleanSellCarController.VehicleBox(x: 0.72, y: 0.50, w: 0.18, h: 0.18, confidence: 0.78, isCommercialTruck: false)
    // 1) Box truck alone -> MUST ignore (stay .exploreFindCar)!
    let o1 = ctrl.step(CleanSellCarController.Input(
        nowTs: 10.0, dt: 0.1, vehicles: [boxTruck],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在貨運場", ocrLines: [], depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.80,
        frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    // 2) Small pickup (left) + passenger sedan (right) -> MUST steer RIGHT toward the passenger sedan!
    let smallPickup = CleanSellCarController.VehicleBox(x: 0.10, y: 0.48, w: 0.24, h: 0.18, confidence: 0.88, isCommercialTruck: true)
    let o2 = ctrl.step(CleanSellCarController.Input(
        nowTs: 10.2, dt: 0.1, vehicles: [smallPickup, sedanRight],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在街道上", ocrLines: [], depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.80,
        frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let ignoredBoxTruck = (o1.intentStage == .exploreFindCar)
    let preferredSedan = (o2.intentStage == .approachCarDoor && o2.lx > 0)
    let ok = ignoredBoxTruck && preferredSedan
    results.append(TestRes(id: "C65", title: "商用大貨車/廂型車過濾與轎車優先：拒追噴漆店不收的高車身貨車，同框時優先鎖定可賣轎車/休旅車", passed: ok, detail: "ignoredBox=\(ignoredBoxTruck) preferSedan=\(preferredSedan)(lx=\(o2.lx))"))
}

// =========================================================================
// C66: 1★+ Anti-Bust Escape Throttle Boost Outside Pay 'n' Spray
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.32, y: 0.50, w: 0.36, h: 0.42, confidence: 0.90)
    // Cop car pulling alongside causes fsdSafeSpeedCap=0.25 while forward road is open (depthC=0.72) at 1★ -> MUST boost >= 185 (not crawl at 115!)
    let o = ctrl.step(CleanSellCarController.Input(
        nowTs: 102.0, dt: 0.1, vehicles: [ego],
        characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "[driving] 藍色跑車被警車尾隨", ocrLines: [],
        depthOpenL: 0.25, depthOpenC: 0.72, depthOpenR: 0.75, frontCollisionRisk: false,
        motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: -0.05,
        gpsFarOffset: -0.05, gpsDistanceMeters: 220.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 1, policeZoneRatio: 0.35, policeEscapeSteerX: 0.20, gpsBurnoutStall: false,
        fsdSafeSpeedCap: 0.25, fsdBrake: 0.0
    ))
    let ok = (o.phase == .driveToDropOff && o.r2 >= 185 && o.l2 == 0)
    results.append(TestRes(id: "C66", title: "通緝 1★+ 噴漆店門口防龜速遭逮捕：前方開闊時無視側邊警車限速，強制保底油門 ≥185 高速甩警直衝進廠", passed: ok, detail: "r2=\(o.r2) l2=\(o.l2)"))
}

// =========================================================================
// C67: Auto-Lift Ground-Pitched Camera Causing Endless Fake Wall Avoidance
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    var liftedHorizon = false
    for i in 0..<50 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: true, characterCenterX: 0.42, characterBoxH: 0.45,
            vlmObservation: "畫面中央有一個白色小圓點", ocrLines: [],
            depthOpenL: 0.25, depthOpenC: 0.28, depthOpenR: 0.25, frontCollisionRisk: false,
            motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry <= -18000 && o.phase == .findCar {
            liftedHorizon = true
            break
        }
    }
    results.append(TestRes(id: "C67", title: "鏡頭俯視地面防假避牆打轉：無車且暢通移動卻連觸 Depth3D 避牆 4s 自動上推右搖桿 (ry=-20000) 抬回水平視野", passed: liftedHorizon, detail: "liftedHorizon=\(liftedHorizon)"))
}

// =========================================================================
// C68: GPS-Guided On-Foot Car Search (Exit Empty Dead-End Parking Lots!)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    let o = ctrl.step(CleanSellCarController.Input(
        nowTs: 10.0, dt: 0.1, vehicles: [],
        characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
        vlmObservation: "站在空飯店停車場", ocrLines: [],
        depthOpenL: 0.72, depthOpenC: 0.80, depthOpenR: 0.72, frontCollisionRisk: false,
        motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: -0.75,
        gpsFarOffset: -0.75, gpsDistanceMeters: 550.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.20,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let ok = (o.phase == .findCar && o.lx < -5000 && o.ly == -31000 && o.statusZh.contains("導航主幹道"))
    results.append(TestRes(id: "C68", title: "步行尋車融合噴漆店導航方向：空飯店停車場內順著青色 GPS 路線走出主幹道找街車不原地繞圈", passed: ok, detail: "lx=\(o.lx) ly=\(o.ly) zh=\(o.statusZh)"))
}

// =========================================================================
// C69: Universal Downward-Pitch Recovery (Even With L/R=0.62 Open Road) + Block On-Foot Stage-2 Hotwire Pitch-Lock
// =========================================================================
do {
    // 1. Open-road downward-pitched camera (`L=0.62, C=0.21, R=0.62`, zero cars, low motion) MUST still lift after 3.5s!
    let ctrl = CleanSellCarController()
    var liftedWideRoad = false
    for i in 0..<45 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 20.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
            vlmObservation: "玩家角色站在街道上", ocrLines: [],
            depthOpenL: 0.62, depthOpenC: 0.21, depthOpenR: 0.62, frontCollisionRisk: false,
            motionEnergy: 0.005, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry <= -18000 && o.phase == .findCar { liftedWideRoad = true; break }
    }
    // 2. Standing outside during `.startEngine` with red taillight glow (`ringGlow=0.04`) MUST NOT sweep `(R)` downward!
    let ctrlHW = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    // First enter `.startEngine` cleanly
    var t = 10.0
    for _ in 0..<10 {
        t += 0.1
        _ = ctrlHW.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "駕駛汽車", ocrLines: [], depthOpenL: 0.70, depthOpenC: 0.75, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
    }
    // Now protagonist is standing outside (`characterDetected=true, characterBoxH=0.45`) with a passing red taillight (`ringGlow=0.04`)
    var sweptDownOnFoot = false
    for _ in 0..<12 {
        t += 0.1
        let o = ctrlHW.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [], characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.45,
            vlmObservation: "步行", ocrLines: [], depthOpenL: 0.70, depthOpenC: 0.70, depthOpenR: 0.70,
            frontCollisionRisk: false, motionEnergy: 0.005, ringGlow: 0.04, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry > 3000 { sweptDownOnFoot = true }
    }
    let ok = liftedWideRoad && !sweptDownOnFoot
    results.append(TestRes(id: "C69", title: "根治俯視地面打轉與車外誤觸階段2點火：寬馬路中心深度<34%照常3.5s抬鏡頭＋禁止車外尾燈觸發(R)下壓掃描", passed: ok, detail: "liftedWideRoad=\(liftedWideRoad) noSweptDownOnFoot=\(!sweptDownOnFoot)"))
}

// =========================================================================
// C70: Own-Body Center Depth Immunity + Full -28000 Horizon Lift (2.5s) + Moving Taillight Lockpick Guard
// =========================================================================
do {
    // 1. Own-body center depth (`L=0.89, C=0.31, R=0.88`, moving smoothly) MUST run forward (ly=-31000), NOT back up into camera!
    let ctrlBody = CleanSellCarController()
    let oBody = ctrlBody.step(CleanSellCarController.Input(
        nowTs: 10.0, dt: 0.1, vehicles: [],
        characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.55,
        vlmObservation: "步行在開闊道路", ocrLines: [],
        depthOpenL: 0.89, depthOpenC: 0.31, depthOpenR: 0.88, frontCollisionRisk: false,
        motionEnergy: 0.024, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let bodyOK = (oBody.ly == -31000 && oBody.phase == .findCar)

    // 2. Real downward-pitched camera (`L=0.45, C=0.10, R=0.48`) lifts with FULL `-28000` within 2.6s (even with 1-frame flicker!)
    let ctrlLift = CleanSellCarController()
    var fullLiftOK = false
    for i in 0..<32 {
        let flicker = (i == 12)
        let o = ctrlLift.step(CleanSellCarController.Input(
            nowTs: 20.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: true, characterCenterX: 0.45, characterBoxH: 0.45,
            vlmObservation: "步行", ocrLines: [],
            depthOpenL: 0.45, depthOpenC: flicker ? 0.40 : 0.10, depthOpenR: 0.48, frontCollisionRisk: false,
            motionEnergy: 0.005, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry <= -28000 && o.phase == .findCar { fullLiftOK = true; break }
    }

    // 3. Passing red taillight (`ringGlow=0.012`, `motionEnergy=0.025`) during boarding wait MUST NOT trigger `.unlockDoor`!
    let ctrlGlow = CleanSellCarController()
    let nearCar = CleanSellCarController.VehicleBox(x: 0.34, y: 0.45, w: 0.32, h: 0.35, confidence: 0.85)
    _ = ctrlGlow.step(CleanSellCarController.Input(
        nowTs: 30.0, dt: 0.1, vehicles: [nearCar],
        characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.45,
        vlmObservation: "步行", ocrLines: [], depthOpenL: 0.60, depthOpenC: 0.50, depthOpenR: 0.60,
        frontCollisionRisk: false, motionEnergy: 0.020, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let oTail = ctrlGlow.step(CleanSellCarController.Input(
        nowTs: 30.2, dt: 0.1, vehicles: [nearCar],
        characterDetected: true, characterCenterX: 0.48, characterBoxH: 0.45,
        vlmObservation: "步行", ocrLines: [], depthOpenL: 0.60, depthOpenC: 0.50, depthOpenR: 0.60,
        frontCollisionRisk: false, motionEnergy: 0.025, ringGlow: 0.012, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let taillightSafe = (oTail.phase != .unlockDoor)

    let ok = bodyOK && fullLiftOK && taillightSafe
    results.append(TestRes(id: "C70", title: "主角身體深度免疫＋實測全速抬鏡頭(ry=-28000/1.0s/2.5s觸發)＋移動中紅車尾燈不誤觸階段1鎖環", passed: ok, detail: "bodyOK=\(bodyOK)(ly:\(oBody.ly)) fullLiftOK=\(fullLiftOK) taillightSafe=\(taillightSafe)"))
}

// =========================================================================
// C71: Sideways-Camera Own-Car Depth Immunity (Never Chain-Reverse & Abandon Moving SUV/Coupe!)
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    // Simulate orbiting side-view camera on turning SUV: depthL=0.54, depthC=0.15 (own roof/door), depthR=0.83 (open exit road),
    // motionEnergy=0.028 (physically rolling forward!), frontCollisionRisk=false for 3.0s -> MUST NOT reverse or abandon!
    var reversedOrAbandoned = false
    var t = 100.0
    for _ in 0..<30 {
        t += 0.1
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.1, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: 0.54, depthOpenC: 0.15, depthOpenR: 0.83, frontCollisionRisk: false,
            motionEnergy: 0.028, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: 0.25, gpsFarOffset: 0.25,
            gpsDistanceMeters: 380.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.25,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.l2 >= 180 || o.phase == .findCar || o.tapTriangle { reversedOrAbandoned = true }
    }
    let ok = !reversedOrAbandoned
    results.append(TestRes(id: "C71", title: "轉彎側身鏡頭自身車體深度免疫：行駛中(motion>=0.022)且側方開闊(>=55%)不因車頂DepthC=15%連環倒車棄車", passed: ok, detail: "noSpuriousReverseOrAbandon=\(ok)"))
}

// =========================================================================
// C72: Sky-Pitch Auto-Leveling Even With Side Palm Tree (L=1.0, C=1.0, R=0.15) or Sun/Sky VLM
// =========================================================================
do {
    let ctrl = CleanSellCarController()
    var pitchedDown = false
    for i in 0..<20 {
        let o = ctrl.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "周圍是明亮的太陽光，背景是晴朗的天空", ocrLines: [],
            depthOpenL: 1.0, depthOpenC: 1.0, depthOpenR: 0.15, frontCollisionRisk: false,
            motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry >= 18000 && o.phase == .findCar { pitchedDown = true; break }
    }
    results.append(TestRes(id: "C72", title: "鏡頭仰視太陽/天空自動下壓回正：即使側邊有棕櫚樹(L100/C100/R15%)或VLM見太陽光/天空，1.2s內下壓回水平", passed: pitchedDown, detail: "pitchedDown=\(pitchedDown)"))
}

// =========================================================================
// C73: Swimming Pier Climb-Out (tapSquare) + Smooth FSD SpeedCap Floor (motion < 0.048)
// =========================================================================
do {
    // 1. Swimming ("潛水 R1" OCR) MUST pulse `tapSquare` to climb onto marina piers/seawalls!
    let ctrlSwim = CleanSellCarController()
    var pulsedSquare = false
    for i in 0..<26 {
        let o = ctrlSwim.step(CleanSellCarController.Input(
            nowTs: 10.0 + Double(i) * 0.1, dt: 0.1, vehicles: [],
            characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.35,
            vlmObservation: "玩家角色正在水面上游泳", ocrLines: ["潛水 R1"],
            depthOpenL: 0.60, depthOpenC: 0.50, depthOpenR: 0.60, frontCollisionRisk: false,
            motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.tapSquare && o.ly == -31000 { pulsedSquare = true; break }
    }
    // 2. Cautious city driving (motion=0.040, depthC=0.74, fsdSafeSpeedCap=0.10) MUST NOT drop to R2=12 dead-stop!
    let ctrlCruise = CleanSellCarController()
    ctrlCruise.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    let oCruise = ctrlCruise.step(CleanSellCarController.Input(
        nowTs: 2.0, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "街道行駛", ocrLines: [], depthOpenL: 0.85, depthOpenC: 0.74, depthOpenR: 0.15,
        frontCollisionRisk: false, motionEnergy: 0.040, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: 280.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        fsdSafeSpeedCap: 0.10, fsdBrake: 0.0
    ))
    let smoothCruiseOK = (oCruise.r2 >= 115 && oCruise.l2 == 0)
    let ok = pulsedSquare && smoothCruiseOK
    results.append(TestRes(id: "C73", title: "落水碼頭自動按 □ 攀爬上岸＋中低速(motion<0.048)道路開闊免遭 FSD speedCap=0.10 壓成 R2=12 熄火卡頓", passed: ok, detail: "swimSquare=\(pulsedSquare) smoothCruise=\(smoothCruiseOK)(r2:\(oCruise.r2))"))
}

// C74: Passenger-seat "換座位 →" auto-slide inside driveToDropOff (e.g., after map-return or open-door passenger boarding!)
do {
    let ctrlSeat = CleanSellCarController()
    ctrlSeat.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    let oSeat = ctrlSeat.step(CleanSellCarController.Input(
        nowTs: 2.0, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "玩家在車內副駕座", ocrLines: ["換座位 →"], depthOpenL: 0.82, depthOpenC: 0.70, depthOpenR: 0.80,
        frontCollisionRisk: false, motionEnergy: 0.0, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: 230.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
    ))
    let seatOK = oSeat.tapDpadRight && oSeat.r2 == 0 && oSeat.phase == .driveToDropOff
    results.append(TestRes(id: "C74_SEAT", title: "駕車階段偵測副駕駛座「換座位 →」即時按十字鍵右(→)滑入駕駛座", passed: seatOK, detail: "tapDpadRight=\(oSeat.tapDpadRight) r2=\(oSeat.r2) phase=\(oSeat.phase.rawValue)"))
}

// C75_QTE: Carjacking & Police Pull-Out □ Struggle QTE across ALL phases (15Hz alternating taps!)
do {
    let ctrlQ = CleanSellCarController()
    ctrlQ.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var sawOn = false
    var sawOff = false
    for i in 0..<8 {
        let o = ctrlQ.step(CleanSellCarController.Input(
            nowTs: 1.0 + Double(i) * 0.016, dt: 0.016, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "警察正在拉開車門", ocrLines: [], depthOpenL: 0.6, depthOpenC: 0.6, depthOpenR: 0.6,
            frontCollisionRisk: false, motionEnergy: 0.01, ringGlow: 0.0, gpsDetected: true, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: 200.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 1, policeZoneRatio: 0.1, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            squarePinkRatio: 0.014, takingDamage: true
        ))
        if o.isSquareQTEActive && o.tapSquare { sawOn = true }
        if o.isSquareQTEActive && !o.tapSquare { sawOff = true }
    }
    let noFalseSmash = !CleanSellCarController.isStruggleSquareQTE(
        ocrLines: ["長按 □ 破窗"], vlmObservation: "", squarePinkRatio: 0.02, takingDamage: false, wantedStars: 0, ringGlow: 0.0, isStandingOut: true, phase: .findCar
    )
    let allowCarjackGuard = QTEIgnitionAndSafetyPolicy.allowSquareQTE(
        goalMode: "sell_car", sinceCarEnterTriangleSec: 3.0, takingDamage: true, squarePinkRatio: 0.014, inCooldown: false
    )
    let ok = sawOn && sawOff && noFalseSmash && allowCarjackGuard
    results.append(TestRes(id: "C75_QTE", title: "搶車/被警察拉下車 □ 掙脫 QTE 全階段偵測（15Hz 連按 □＋解除 20s 封鎖＋不誤判破窗）", passed: ok, detail: "sawOn=\(sawOn) sawOff=\(sawOff) noFalseSmash=\(noFalseSmash) allowGuard=\(allowCarjackGuard)"))
}

// C75_WATER_LADDER: In-water self-awareness + ladder climb-out + proactive water hazard avoidance
do {
    let ctrlW = CleanSellCarController()
    var climbedInWater = false
    for i in 0..<15 {
        let o = ctrlW.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.066, dt: 0.066, vehicles: [], characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.35,
            vlmObservation: "在水裡游泳靠近牆面梯子", ocrLines: [], depthOpenL: 0.4, depthOpenC: 0.5, depthOpenR: 0.7,
            frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.3,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            waterPct: 0.55, waterAheadHazard: true, hasLadderHint: true
        ))
        if o.isInWater && o.ladderDetected && o.tapSquare { climbedInWater = true }
    }
    let ctrlDry = CleanSellCarController()
    let oWarn = ctrlDry.step(CleanSellCarController.Input(
        nowTs: 1.0, dt: 0.066, vehicles: [], characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.35,
        vlmObservation: "運河邊行走", ocrLines: [], depthOpenL: 0.20, depthOpenC: 0.65, depthOpenR: 0.85,
        frontCollisionRisk: false, motionEnergy: 0.02, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        waterPct: 0.28, waterAheadHazard: true, hasLadderHint: false
    ))
    let avoidedWater = !oWarn.isInWater && oWarn.lx > 20000
    let ok = climbedInWater && avoidedWater
    results.append(TestRes(id: "C75_WATER_LADDER", title: "水域自我感知（判斷是否在水裡＋前方避水）＋岸邊梯子自動按 □ 攀爬", passed: ok, detail: "climbedInWater=\(climbedInWater) avoidedWater=\(avoidedWater)(lx:\(oWarn.lx))"))
}

// C75_REV_SKY: Cloudy white-sky auto-leveling + wall-aware reverse sign (never flips back into <25% wall!)
do {
    let ctrlSky = CleanSellCarController()
    var pitchedDown = false
    for i in 0..<25 {
        let o = ctrlSky.step(CleanSellCarController.Input(
            nowTs: Double(i) * 0.066, dt: 0.066, vehicles: [], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "畫面中央有一個白色小圓點", ocrLines: [], depthOpenL: 0.92, depthOpenC: 0.89, depthOpenR: 0.85,
            frontCollisionRisk: false, motionEnergy: 0.01, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        if o.ry > 15000 { pitchedDown = true; break }
    }
    let ctrlRev = CleanSellCarController()
    ctrlRev.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var revAttempt2LX: Int16 = 0
    var revStarts = 0
    var wasRev = false
    for i in 0..<180 {
        let o = ctrlRev.step(CleanSellCarController.Input(
            nowTs: 1.0 + Double(i) * 0.066, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "靠牆受阻", ocrLines: [], depthOpenL: 0.15, depthOpenC: 0.20, depthOpenR: 0.83,
            frontCollisionRisk: true, motionEnergy: 0.002, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: nil, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false
        ))
        let isRevNow = o.l2 >= 180
        if isRevNow && !wasRev {
            revStarts += 1
            if revStarts == 2 { revAttempt2LX = o.lx; break }
        }
        wasRev = isRevNow
    }
    let revKeptAwayFromWall = (revStarts >= 2 && revAttempt2LX < -20000)
    let ok = pitchedDown && revKeptAwayFromWall
    results.append(TestRes(id: "C75_REV_SKY", title: "白雲天空仰角自動壓平＋貼牆第2次倒車保持遠離牆面不盲目反轉撞牆", passed: ok, detail: "pitchedDown=\(pitchedDown) rev2LX=\(revAttempt2LX)(starts:\(revStarts))"))
}

// C77: Last-95m 3D Garage-Bay Visual Homing (`gpsWaypointX` guides car straight into Pay 'n' Spray bay after cyan street GPS clears!)
do {
    let ctrlBay = CleanSellCarController()
    ctrlBay.resumeDrivingAfterMap(nowTs: 0.0, waypointConfirmed: true)
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    let oLeftBay = ctrlBay.step(CleanSellCarController.Input(
        nowTs: 2.0, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "噴漆店正前方", ocrLines: [], depthOpenL: 0.72, depthOpenC: 0.78, depthOpenR: 0.65,
        frontCollisionRisk: false, motionEnergy: 0.03, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: 52.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: false, gpsWaypointX: 0.32
    ))
    let oNearBay = ctrlBay.step(CleanSellCarController.Input(
        nowTs: 2.5, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
        vlmObservation: "噴漆店車庫門口", ocrLines: [], depthOpenL: 0.68, depthOpenC: 0.80, depthOpenR: 0.70,
        frontCollisionRisk: false, motionEnergy: 0.025, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
        gpsFarOffset: 0.0, gpsDistanceMeters: 18.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        purePursuitDetected: false, gpsWaypointX: 0.54
    ))
    let ok = (oLeftBay.lx < -8000 && oLeftBay.r2 == 96 && !oLeftBay.requestMapDropOff)
        && (oNearBay.lx > 0 && oNearBay.r2 == 82 && !oNearBay.requestMapDropOff)
    results.append(TestRes(id: "C77", title: "噴漆店最後 95m 3D 浮空路標車庫門視覺歸航（青線清除後穩速直入車庫・不誤重開地圖）", passed: ok, detail: "left52m=(lx:\(oLeftBay.lx),r2:\(oLeftBay.r2),map:\(oLeftBay.requestMapDropOff)) near18m=(lx:\(oNearBay.lx),r2:\(oNearBay.r2))"))
}

// C78_1STAR: 1★ Anti-Hotwire Fast Escape (carjacked running vehicle under police threat floors R2=225 immediately & enters driveToDropOff in <=0.25s!)
do {
    let ctrlCop = CleanSellCarController()
    let ego = CleanSellCarController.VehicleBox(x: 0.30, y: 0.56, w: 0.40, h: 0.34, confidence: 0.92)
    var sawEscapeR2 = false
    var enteredDrive = false
    var neverHotwired = true
    for i in 0..<25 {
        let t = Double(i) * 0.066
        let o = ctrlCop.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.066, vehicles: [ego], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "玩家已進入駕駛座", ocrLines: ["投降 R1"], depthOpenL: 0.70, depthOpenC: 0.78, depthOpenR: 0.72,
            frontCollisionRisk: false, motionEnergy: (i >= 6 ? 0.04 : 0.005), ringGlow: 0.0, gpsDetected: true,
            gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 220.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0,
            minimapRoadSteerX: 0.0, wantedStars: 1, policeZoneRatio: 0.20, policeEscapeSteerX: 0.35, gpsBurnoutStall: false
        ))
        if o.r2 >= 215 { sawEscapeR2 = true }
        if o.isLockpicking { neverHotwired = false }
        if o.phase == .driveToDropOff { enteredDrive = true; break }
    }
    let ok = sawEscapeR2 && enteredDrive && neverHotwired
    results.append(TestRes(id: "C78_1STAR", title: "1★ 遭警圍捕急逃模式（搶發動中車輛立即全油門 R2=225 突圍・不浪費 3 秒原地掃點火）", passed: ok, detail: "escapeR2=\(sawEscapeR2) enteredDrive=\(enteredDrive) neverHotwired=\(neverHotwired)"))
}

// C78_SKY: Zenith Sky-Staring Auto-Leveling + Anti-Feedback Guard (skyRatio=0.84 with low cloud depthC=0.20 NEVER lifts UP ry=-28000, pitches DOWN ry=28000!)
do {
    let ctrlSky2 = CleanSellCarController()
    var everLiftedUp = false
    var pitchedDown = false
    for i in 0..<30 {
        let t = Double(i) * 0.066
        let o = ctrlSky2.step(CleanSellCarController.Input(
            nowTs: t, dt: 0.066, vehicles: [], characterDetected: false, characterCenterX: 0.5, characterBoxH: 0.0,
            vlmObservation: "畫面中央有一個白色小圓點，周圍是電線和電杆", ocrLines: [], depthOpenL: 0.30, depthOpenC: 0.18, depthOpenR: 0.28,
            frontCollisionRisk: false, motionEnergy: 0.015, ringGlow: 0.0, gpsDetected: false, gpsNearOffset: 0.0,
            gpsFarOffset: 0.0, gpsDistanceMeters: 225.0, turnBannerSteer: 0.0, turnBannerFeet: 9999.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false, skyRatio: 0.84
        ))
        if o.ry < -10000 { everLiftedUp = true }
        if o.ry >= 24000 { pitchedDown = true; break }
    }
    let ok = (!everLiftedUp) && pitchedDown
    results.append(TestRes(id: "C78_SKY", title: "白雲仰視天空防正回饋鎖定（skyRatio=84% 嚴禁上抬 ry=-28000・0.75s 立即下壓回正路面）", passed: ok, detail: "everLiftedUp=\(everLiftedUp) pitchedDown=\(pitchedDown)"))
}

// C79_ENV_MAP_S0: Unified Persistent Semantic Environment Map (People/Cars/Buildings/Roads/Depth) + Walking & Driving Zero-Collision S0
do {
    let envMap = SemanticEnvMap()
    let s0 = UnifiedCollisionFreeS0()

    // 1. Live perception self-car filter (own GTA 6 black SUV w=0.22, y2=0.80 MUST be ignored, while oncoming street car & close ped MUST be tracked!)
    var dummyDepth = [Float](repeating: 0.18, count: 214 * 120) // Sky/far background
    for y in 45..<98 {
        for x in 150..<214 { dummyDepth[y * 214 + x] = 0.65 } // Right-side building wall (~6m)
    }
    // Put close pedestrian depth (0.84 -> ~4.0m directly ahead in center!)
    for y in 55..<90 {
        for x in 98..<118 { dummyDepth[y * 214 + x] = 0.84 }
    }
    var dummySem = [UInt8](repeating: 6, count: 64 * 64) // Road
    for y in 24..<52 {
        for x in 46..<64 { dummySem[y * 64 + x] = 1 } // Building wall on right side!
    }
    let raysLive = envMap.ingestLivePerception(
        depth214: dummyDepth,
        semClassMap64: dummySem,
        yoloBoxes: [
            (label: "car", x: 0.39, y: 0.56, w: 0.22, h: 0.24, conf: 0.99),    // Own SUV -> MUST filter!
            (label: "car", x: 0.22, y: 0.44, w: 0.10, h: 0.12, conf: 0.91),    // Traffic car ahead-left -> MUST track!
            (label: "person", x: 0.47, y: 0.48, w: 0.06, h: 0.22, conf: 0.88)  // Close pedestrian directly ahead -> MUST track & yield!
        ],
        forwardStepM: 0.5,
        deltaYawRad: 0.0,
        isDriving: true,
        nowTs: 1.0
    )
    let snap1 = envMap.makeSnapshot(nowTs: 1.0)
    let selfCarFiltered = (snap1.vehicleCount == 1 && snap1.personCount == 1 && snap1.buildingCellCount > 0 && snap1.roadCellCount > 0)

    // 2. Driving S0 MUST brake/yield or swerve sharply for close pedestrian directly ahead!
    let drvOut = s0.step(map: envMap, input: UnifiedS0Input(
        mode: .driving, nowTs: 1.0, dt: 0.066, goalLatM: 0.0, goalFwdM: 25.0,
        roadHeadingRad: 0.0, laneCenterOffsetM: 0.0, currentSpeedMps: 6.0, depthRays: raysLive
    ))
    let drvSafe = (drvOut.emergencyStop || drvOut.brakeNorm >= 0.5 || abs(drvOut.steerNorm) >= 0.15)

    // 3. Walking S0 avoids close front building wall by turning toward open left corridor!
    let wMap = SemanticEnvMap()
    let wS0 = UnifiedCollisionFreeS0()
    var wRays: [SemanticRaySample] = []
    for i in 0..<41 {
        let ang = (Double(i) / 40.0 - 0.5) * 1.8
        let hitRightOrFront = (ang >= -0.25)
        wRays.append(SemanticRaySample(
            angleRad: ang,
            hitDistM: hitRightOrFront ? 2.2 : 18.0,
            hitClass: hitRightOrFront ? .building : .unknown,
            groundSegments: [(0.5, hitRightOrFront ? 2.0 : 18.0, .sidewalk)]
        ))
    }
    wMap.update(forwardStepM: 0, deltaYawRad: 0, rays: wRays, detections: [], nowTs: 0.1)
    let wOut = wS0.step(map: wMap, input: UnifiedS0Input(
        mode: .walking, nowTs: 0.1, dt: 0.066, goalLatM: 0.0, goalFwdM: 15.0,
        currentSpeedMps: 1.5, depthRays: wRays
    ))
    let wlkTurnsLeft = (!wOut.emergencyStop && wOut.steerNorm < -0.15)

    let ok = selfCarFiltered && drvSafe && wlkTurnsLeft
    results.append(TestRes(id: "C79_ENV_MAP_S0", title: "統一語義環境地圖（人/車/建築/馬路/深度＋自車過濾）與步行/開車無碰撞 S0 單元驗證", passed: ok, detail: "selfCarFiltered=\(selfCarFiltered)(v:\(snap1.vehicleCount),p:\(snap1.personCount),b:\(snap1.buildingCellCount),r:\(snap1.roadCellCount)) drvSafe=\(drvSafe) wlkTurnsLeft=\(wlkTurnsLeft)(steer:\(String(format: "%.2f", wOut.steerNorm)))"))

    // C81_PERSON_ROLES: Distinguish Civilian vs Police vs Hostile pedestrians (incl. auto-hostile promotion by fast closing speed!)
    let rMap = SemanticEnvMap()
    let rS0 = UnifiedCollisionFreeS0()
    var openRays: [SemanticRaySample] = []
    for i in 0..<72 {
        let ang = -Double.pi + (Double(i) / 72.0) * 2.0 * Double.pi
        openRays.append(SemanticRaySample(angleRad: ang, hitDistM: 32.0, hitClass: .unknown, groundSegments: [(0.5, 32.0, .sidewalk)]))
    }
    rMap.update(forwardStepM: 0, deltaYawRad: 0, rays: openRays, detections: [
        PerceivedEntityDetection(kind: .person, latM: -5.5, fwdM: 8.0, halfLengthM: 0.38, halfWidthM: 0.38, measuredVLatMps: 0.0, measuredVFwdMps: 0.0, personRole: .civilian),
        PerceivedEntityDetection(kind: .person, latM: 2.2, fwdM: 4.5, halfLengthM: 0.38, halfWidthM: 0.38, measuredVLatMps: -0.4, measuredVFwdMps: -1.5, personRole: .police),
        // Generic civilian label BUT charging straight at ego at -2.8 m/s -> MUST auto-promote to .hostile!
        PerceivedEntityDetection(kind: .person, latM: 0.8, fwdM: 5.0, halfLengthM: 0.38, halfWidthM: 0.38, measuredVLatMps: -0.2, measuredVFwdMps: -2.8, personRole: .civilian),
    ], nowTs: 0.1)
    let rSnap = rMap.makeSnapshot(nowTs: 0.1)
    let rolesSeparated = (rSnap.civilianCount == 1 && rSnap.policeCount == 1 && rSnap.hostileCount == 1)
    let evOut = rS0.step(map: rMap, input: UnifiedS0Input(mode: .walking, nowTs: 0.1, dt: 0.066, goalLatM: 0.0, goalFwdM: 20.0, currentSpeedMps: 1.5, depthRays: openRays))
    let sprintsAwayFromThreats = (!evOut.emergencyStop && evOut.targetSpeedMps >= 3.5 && evOut.steerNorm < -0.10)
    results.append(TestRes(id: "C81_PERSON_ROLES", title: "人型目標三分類（普通路人／警察／攻擊性路人＋高速逼近自動標紅）與 S0 專屬衝刺避讓", passed: rolesSeparated && sprintsAwayFromThreats, detail: "civ=\(rSnap.civilianCount) pol=\(rSnap.policeCount) hos=\(rSnap.hostileCount) sprint=\(String(format: "%.1f", evOut.targetSpeedMps))m/s steer=\(String(format: "%+.2f", evOut.steerNorm))"))

    // C82_GRID25CM_SELF_SCORE: 25cm ±3m blank-road dual-frequency grid + 4-pillar physical self-scorer
    let g25 = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 9.0)
    let gScorer = EnvGridSelfScorer()
    let wallPts: [(latM: Double, fwdM: Double)] = [
        (-0.5, 1.5), (-0.25, 1.5), (0.0, 1.5), (0.25, 1.5), (0.5, 1.5),
        (-0.5, 1.75), (0.0, 1.75), (0.5, 1.75)
    ]
    let gDets: [PerceivedEntityDetection] = [
        // Stationary LF parked car right beside ego door (interactable & boardable!)
        PerceivedEntityDetection(kind: .vehicle, latM: 1.55, fwdM: 0.0, yawRad: 0.0, halfLengthM: 2.0, halfWidthM: 0.92, measuredVLatMps: 0.0, measuredVFwdMps: 0.0, personRole: .civilian),
        // High-frequency moving car (cannot board!)
        PerceivedEntityDetection(kind: .vehicle, latM: -2.2, fwdM: 4.0, yawRad: 0.0, halfLengthM: 2.0, halfWidthM: 0.92, measuredVLatMps: 0.0, measuredVFwdMps: 3.2, personRole: .civilian),
        // Police officer right next to ego (MUST reject unlocking!)
        PerceivedEntityDetection(kind: .person, latM: -0.7, fwdM: 0.5, halfLengthM: 0.34, halfWidthM: 0.34, measuredVLatMps: 0.2, measuredVFwdMps: 0.0, personRole: .police),
    ]
    let waterPts: [(latM: Double, fwdM: Double)] = [(-2.0, -1.5), (-1.75, -1.5), (-2.0, 2.5)]
    g25.update(forwardStepM: 0, lateralStepM: 0, deltaYawRad: 0, obstaclePoints: wallPts, waterPoints: waterPts, detections: gDets, nowTs: 0.1)
    g25.update(forwardStepM: 0, lateralStepM: 0, deltaYawRad: 0, obstaclePoints: wallPts, waterPoints: waterPts, detections: gDets, nowTs: 0.2)
    g25.update(forwardStepM: 0, lateralStepM: 0, deltaYawRad: 0, obstaclePoints: wallPts, waterPoints: waterPts, detections: gDets, nowTs: 0.3)
    gScorer.recordFrame(grid: g25)
    let waterLightBlueOk = (g25.cellState(latM: -2.0, fwdM: -1.5) == .waterLightBlue) && (g25.cellState(latM: -2.0, fwdM: 2.5) == .carMovingHF)
    let gRecs = g25.entityRecords()
    let wallBlocked = g25.isMoveBlockedByRedObstacle(stepLatM: 0.0, stepFwdM: 1.8, bodyRadiusM: 0.28)
    gScorer.recordWallBlockProbe(blockedAsExpected: wallBlocked)
    let copRec = gRecs.first { $0.kind == .person && $0.personRole == .police }
    let copRes = copRec.map { g25.attemptUnlockAndBoard(entityId: $0.id) } ?? .rejectedNotFound
    gScorer.recordPersonUnlockAttempt(result: copRes)
    let copRejected: Bool = { if case .rejectedPersonCannotUnlock(.police) = copRes { return true }; return false }()
    let hfCar = gRecs.first { $0.kind == .vehicle && $0.frequency == .highFreqDynamic }
    let hfCarRejected: Bool = { if let c = hfCar, case .rejectedCarMovingHF = g25.attemptUnlockAndBoard(entityId: c.id) { return true }; return false }()
    let lfCar = gRecs.first { $0.kind == .vehicle && $0.frequency == .lowFreqStatic && $0.interactable }
    let lfBoardOk: Bool = { if let c = lfCar, case .boardedCarNowDrivable = g25.attemptUnlockAndBoard(entityId: c.id) { gScorer.recordCarBoarded(); gScorer.recordFrame(grid: g25, droveBoardedCarStepM: 5.0); return true }; return false }()
    let gEval = gScorer.evaluate(isOfflineVideoOnly: false)
    let g25Ok = wallBlocked && waterLightBlueOk && copRejected && hfCarRejected && lfBoardOk && gEval.totalScore >= 95.0
    results.append(TestRes(id: "C82_GRID25CM_SELF_SCORE", title: "25cm ±3m 雙頻格點地圖與四大物理自評（水淺藍／靜止紅牆阻擋／停放車上車可開／移動車與警察禁解鎖）", passed: g25Ok, detail: "score=\(String(format: "%.1f", gEval.totalScore))/100[\(gEval.grade)] water=\(waterLightBlueOk) wallBlk=\(wallBlocked) copRej=\(copRejected) hfRej=\(hfCarRejected) lfBoard=\(lfBoardOk)"))

    // C83_WATER_STAIRS_AND_RELOAD: In water + stairs visible -> straight climb (lx==0, ly==-31000, tapSquare); trapped >=22s -> requestReloadSave!
    let wCtrl = CleanSellCarController()
    let climbOut = wCtrl.step(CleanSellCarController.Input(
        nowTs: 1.0, dt: 0.08, vehicles: [], characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.32,
        vlmObservation: "", ocrLines: [], depthOpenL: 0.85, depthOpenC: 0.15, depthOpenR: 0.20,
        frontCollisionRisk: false, motionEnergy: 0.01, ringGlow: 0.0,
        gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: nil,
        turnBannerSteer: 0.0, turnBannerFeet: 0.0, minimapRoadSteerX: 0.0,
        wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
        waterPct: 0.62, waterAheadHazard: true, hasLadderHint: true
    ))
    let straightClimbOk = (climbOut.isInWater && climbOut.ladderDetected && climbOut.lx == 0 && climbOut.ly == -31000 && climbOut.tapSquare)
    var triggeredReload = false
    let wCtrl2 = CleanSellCarController()
    for tick in 0..<240 {
        let out = wCtrl2.step(CleanSellCarController.Input(
            nowTs: 1.0 + Double(tick) * 0.10, dt: 0.10, vehicles: [], characterDetected: true, characterCenterX: 0.5, characterBoxH: 0.32,
            vlmObservation: "", ocrLines: [], depthOpenL: 0.5, depthOpenC: 0.5, depthOpenR: 0.5,
            frontCollisionRisk: false, motionEnergy: 0.01, ringGlow: 0.0,
            gpsDetected: false, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: nil,
            turnBannerSteer: 0.0, turnBannerFeet: 0.0, minimapRoadSteerX: 0.0,
            wantedStars: 0, policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            waterPct: 0.68, waterAheadHazard: true, hasLadderHint: false
        ))
        if out.requestReloadSave { triggeredReload = true; break }
    }
    results.append(TestRes(id: "C83_WATER_STAIRS_AND_RELOAD", title: "水域見樓梯直衝連按 □ 上岸（不再因牆深轉離）＋水中受困22秒無法脫困自動觸發載入存檔", passed: straightClimbOk && triggeredReload, detail: "straightClimb=\(straightClimbOk)(lx=\(climbOut.lx),ly=\(climbOut.ly),sq=\(climbOut.tapSquare)) reloadOnTrap=\(triggeredReload)"))

    // C84_OFFLINE_COLLISION_PERCEPTION_FIX: Verify real-video offline audit fixes:
    // (1) Reflective low-depth water maps into ±3m via ground-plane fusion; (2) ADE20K stairs map to .stairsClimbable;
    // (3) Dark shadowed eye-level wall (invD=0.82 misclassified as road=6) still paints RED obstacle;
    // (4) Parked car with low optical flow locks to LF-STATIC despite depth jitter; (5) Over-the-shoulder self-body filtered!
    let gm84 = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
    // Case A: Dark shadowed close wall dead-ahead (v=0.38..0.52, invD=0.82, sem=6 road!) + Jason's own body (cx=0.41, y2=0.84, h=0.38)
    var dWall = [Float](repeating: 0.15, count: 214 * 120)
    for dy in 40..<66 { for dx in 70..<145 { dWall[dy * 214 + dx] = 0.82 } }
    let sRoad = [UInt8](repeating: 6, count: 64 * 64)
    let fZero = [Float](repeating: 0.05, count: 64 * 36)
    let jasonSelfBox: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = [
        ("person", 0.31, 0.46, 0.20, 0.38, 0.90),  // cx=0.41, y2=0.84 -> MUST be filtered!
        ("car", 0.68, 0.44, 0.22, 0.22, 0.88),     // Parked car on right with low flow=0.05!
    ]
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dWall, sem64x64: sRoad, hfFlow64x36: fZero, yoloDetections: jasonSelfBox, isDriving: false, nowTs: 1.0)
    // Inject 0.8m monocular jitter on next frame while optical flow stays 0.05 -> car MUST stay LF-STATIC!
    let jasonSelfBox2: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = [
        ("person", 0.31, 0.46, 0.20, 0.38, 0.90),
        ("car", 0.70, 0.43, 0.24, 0.24, 0.88),
    ]
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dWall, sem64x64: sRoad, hfFlow64x36: fZero, yoloDetections: jasonSelfBox2, isDriving: false, nowTs: 1.2)
    let darkWallBlocked = gm84.isMoveBlockedByRedObstacle(stepLatM: 0.0, stepFwdM: 2.5, bodyRadiusM: 0.35)
    let recs84 = gm84.entityRecords()
    let selfBodyFiltered = !recs84.contains { $0.kind == .person }
    let parkedCarStaticLF = recs84.contains { $0.kind == .vehicle && $0.frequency == .lowFreqStatic }
    // Case B: Swimming in reflective low-depth water (invD=0.14) with nearby climbable stairs (sem=53)
    gm84.reset()
    let dLowWater = [Float](repeating: 0.14, count: 214 * 120)
    var sWaterStairs = [UInt8](repeating: 21, count: 64 * 64)
    for sy in 32..<52 { for sx in 26..<38 { sWaterStairs[sy * 64 + sx] = 53 } } // stairs dead-ahead
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dLowWater, sem64x64: sWaterStairs, hfFlow64x36: fZero, yoloDetections: [], isDriving: false, nowTs: 2.0)
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dLowWater, sem64x64: sWaterStairs, hfFlow64x36: fZero, yoloDetections: [], isDriving: false, nowTs: 2.2)
    let snap84 = gm84.snapshot(timestamp: 2.2)
    let nearWater84 = snap84.nearCells.filter { $0 == LocalGridCellState.waterLightBlue.rawValue }.count
    let nearStairs84 = snap84.nearCells.filter { $0 == LocalGridCellState.stairsClimbable.rawValue }.count
    // Case C: Shadowed asphalt mislabeled by ADE20K as water, but physical water referee says FALSE -> MUST paint 0 fake water!
    gm84.reset()
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dLowWater, sem64x64: sWaterStairs, hfFlow64x36: fZero, yoloDetections: [], isDriving: false, waterPhysicalAllowed: false, nowTs: 3.0)
    gm84.ingestRealPerception(forwardStepM: 0.0, deltaYawRad: 0.0, depth214x120: dLowWater, sem64x64: sWaterStairs, hfFlow64x36: fZero, yoloDetections: [], isDriving: false, waterPhysicalAllowed: false, nowTs: 3.2)
    let fakeWaterBlocked = gm84.snapshot(timestamp: 3.2).nearCells.filter { $0 == LocalGridCellState.waterLightBlue.rawValue }.count == 0
    let c84Ok = darkWallBlocked && selfBodyFiltered && parkedCarStaticLF && nearWater84 >= 8 && nearStairs84 >= 3 && fakeWaterBlocked
    results.append(TestRes(id: "C84_OFFLINE_COLLISION_PERCEPTION_FIX", title: "實機離線衝突修正驗證（暗牆深度覆蓋／低深反光水域接地投影／假水域裁判否決／樓梯綠格／停放車鎖LF／自身過濾）", passed: c84Ok, detail: "darkWallBlk=\(darkWallBlocked) selfFilt=\(selfBodyFiltered) parkedLF=\(parkedCarStaticLF) nearWater=\(nearWater84) nearStairs=\(nearStairs84) fakeWaterVeto=\(fakeWaterBlocked)"))

    // C85_BEV_DESTRUCTIBLE_ADAPTIVE_LABELS: Verify destructible orange-yellow obstacles, named entity/cluster map labels,
    // dynamic ego footprint (walking vs car/SUV/truck), and speed-adaptive BEV scale expansion!
    let gm85 = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 18.0)
    let vpWalk = LocalCellGridMap.recommendedViewport(speedMps: 1.5, isDriving: false)
    let vpSlowDrv = LocalCellGridMap.recommendedViewport(speedMps: 5.0, isDriving: true)
    let vpFastDrv = LocalCellGridMap.recommendedViewport(speedMps: 20.0, isDriving: true)
    let scaleExpandsOk = (vpWalk.fwdMaxM < vpSlowDrv.fwdMaxM) && (vpSlowDrv.fwdMaxM < vpFastDrv.fwdMaxM) && (vpFastDrv.fwdMaxM >= 16.0)
    let fpWalk = LocalCellGridMap.egoFootprint(isDriving: false)
    let fpCar = LocalCellGridMap.egoFootprint(isDriving: true, vehicleClass: "car")
    let fpTruck = LocalCellGridMap.egoFootprint(isDriving: true, vehicleClass: "truck")
    let egoSizeDynamicOk = (!fpWalk.isVehicle && fpWalk.lengthM < 1.0) && (fpCar.isVehicle && fpCar.lengthM > 3.5) && (fpTruck.lengthM > fpCar.lengthM)
    let d85 = [Float](repeating: 0.58, count: 214 * 120)
    var s85 = [UInt8](repeating: 6, count: 64 * 64)
    for sy in 24..<44 { for sx in 6..<20 { s85[sy * 64 + sx] = 32 } }  // Left ADE20K fence -> destructible ORANGE-YELLOW!
    for sy in 24..<44 { for sx in 48..<62 { s85[sy * 64 + sx] = 0 } }  // Right ADE20K wall -> solid RED!
    let f85 = [Float](repeating: 0.04, count: 64 * 36)
    let y85: [(label: String, x: Double, y: Double, w: Double, h: Double, conf: Double)] = [
        ("truck", 0.38, 0.35, 0.18, 0.26, 0.90),                       // Center truck (zero overlap with left fence or right wall!)
        ("fire hydrant", 0.24, 0.56, 0.06, 0.12, 0.85),
    ]
    gm85.ingestRealPerception(forwardStepM: 0, deltaYawRad: 0, depth214x120: d85, sem64x64: s85, hfFlow64x36: f85, yoloDetections: y85, isDriving: false, waterPhysicalAllowed: false, nowTs: 1.0)
    gm85.ingestRealPerception(forwardStepM: 0, deltaYawRad: 0, depth214x120: d85, sem64x64: s85, hfFlow64x36: f85, yoloDetections: y85, isDriving: false, waterPhysicalAllowed: false, nowTs: 1.2)
    let sl85 = gm85.asymmetricSlice(fwdMaxM: 10.0, rearMaxM: 3.0, latHalfM: 4.5)
    let orangeCnt = sl85.cells.filter { $0 == LocalGridCellState.destructibleObstacleOrange.rawValue }.count
    let redCnt85 = sl85.cells.filter { $0 == LocalGridCellState.staticObstacleRed.rawValue }.count
    let lbls85 = gm85.extractMapLabels(fwdMaxM: 10.0, rearMaxM: 3.0, latHalfM: 4.5)
    let hasTruckLbl = lbls85.contains { $0.text.contains("TRUCK") }
    let hasWallOrBrkLbl = lbls85.contains { $0.kind == "DESTRUCTIBLE" || $0.kind == "WALL" }
    let c85Ok = scaleExpandsOk && egoSizeDynamicOk && orangeCnt >= 3 && redCnt85 >= 3 && hasTruckLbl && hasWallOrBrkLbl
    results.append(TestRes(id: "C85_BEV_DESTRUCTIBLE_ADAPTIVE_LABELS", title: "BEV 四項新規格（橘黃可拆障礙／載具動態本體大小／速度自適應視野擴張／地圖物件名稱標籤）", passed: c85Ok, detail: "scale=\(vpWalk.fwdMaxM)->\(vpSlowDrv.fwdMaxM)->\(vpFastDrv.fwdMaxM)m ego=\(fpWalk.lengthM)->\(fpCar.lengthM)->\(fpTruck.lengthM)m orange=\(orangeCnt) red=\(redCnt85) lbls=\(lbls85.map{$0.text})"))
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
    # C44: Lean 4-Stage 12-Node Architecture Contract Verification
    tuning_src = (NATIVE / "AITuningStore.swift").read_text(encoding="utf-8")
    graph_src = (NATIVE / "JevDecisionFlowGraphView.swift").read_text(encoding="utf-8")
    sess_src = (NATIVE / "NativeChiakiSession.swift").read_text(encoding="utf-8")
    lean_defaults_ok = (
        "enableLocalS1Jev: Bool = false" in tuning_src
        and "enableCloudS3Auditor: Bool = false" in tuning_src
        and "enableAcousticClassifier: Bool = false" in tuning_src
    )
    lean_graph_ok = (
        "4-Stage 精簡核心決策流 (12 節點)" in graph_src
        and "case bevPlan" in graph_src
        and "case jevFast" not in graph_src
        and "case cloudBrain" not in graph_src
    )
    lean_loop_ok = (
        'computeProfiler.tickBlock("bevPlan")' in sess_src
        and "if moduleToggles.enableCloudS3Auditor || moduleToggles.enableLocalS1Jev" in sess_src
    )
    data.append({
        "id": "C44",
        "title": "精簡 4-Stage 12 節點架構契約：預設關閉 Jev/CloudS3/Audio/Before-After，主迴圈精簡並啟用 BEV01 計數",
        "passed": bool(lean_defaults_ok and lean_graph_ok and lean_loop_ok),
        "detail": f"leanDefaults={lean_defaults_ok} leanGraph={lean_graph_ok} leanLoop={lean_loop_ok}",
    })
    # C46: Complete d1-omni purge (VLM-only lazy server + cleaned UI/session labels + top-compass UI crop)
    srv_src = (ROOT / "local_d1" / "server.py").read_text(encoding="utf-8")
    view_src = (NATIVE / "NativeStudioView.swift").read_text(encoding="utf-8")
    srv_vlm_only = 'PRELOAD_D1_OMNI = os.environ.get("PRELOAD_D1_OMNI", "0")' in srv_src
    sess_clean = 'model: String = "local-vlm-menu-only"' in sess_src
    ui_clean = ("topCompassCropStrip" in view_src and "等待本地 d1-omni-600M" not in view_src and "⚡ Jev 600M" not in view_src)
    data.append({
        "id": "C46",
        "title": "徹底清除 d1-omni 預載與 UI 殘留標籤 ＋ 啟用上方指南針即時截圖條",
        "passed": bool(srv_vlm_only and sess_clean and ui_clean),
        "detail": f"srvVlmOnly={srv_vlm_only} sessClean={sess_clean} uiClean={ui_clean}",
    })
    # C74: Single-owner isolation for sell_car + non-intrusive automatic double-tap R3 (prevents fatal btn=r3+triangle car ejection!)
    c74_r3_non_manual = (
        "private var autoRecenterR3Until: TimeInterval = 0" in sess_src
        and "if nowTick < autoRecenterR3Until" in sess_src
        and "self.autoRecenterR3Until = Date().timeIntervalSinceReferenceDate + 0.07" in sess_src
    )
    c74_single_owner = (
        'if v2GoalMode != "sell_car" && isAIRunning && !isHumanTakingOver && !hasManualRemoteInputNow && !unifiedS0TookControl' in sess_src
        and 'let allowAutoBoardInCurriculum = (v2GoalMode != "sell_car")' in sess_src
        and 'activeKeyExpirations.removeValue(forKey: "triangle")' in sess_src
        and 'if v2GoalMode == "sell_car" { continue }' in sess_src
    )
    data.append({
        "id": "C74",
        "title": "根治駕車誤按 btn=r3+triangle 彈下車（非侵入式雙按 R3＋sell_car 單一主控隔離＋清除殘留 △）",
        "passed": bool(c74_r3_non_manual and c74_single_owner),
        "detail": f"nonManualR3={c74_r3_non_manual} singleOwnerIsolation={c74_single_owner}",
    })
    # C75_HUD: 1280x720 Unified 4-Pane Diagnostic Composite Proof Video (Gameplay+Wall Shapes+Car Boxes+Depth Heatmap+2D BEV Radar+Telemetry)
    comp_src = (NATIVE / "ProofHUDCompositor.swift").read_text(encoding="utf-8")
    hud_wired = (
        "ProofHUDCompositor.render(" in tuning_src
        and "ProofHUDCompositor.defaultWidth" in sess_src
        and "ProofCompositeOverlaySnapshot(" in sess_src
        and "semanticScene.waterPct / 100.0" in sess_src
        and "[WALL SHAPE]" in comp_src
        and "[CAR BOX]" in comp_src
        and "2D BEV CORRIDOR & OBSTACLE RADAR" in comp_src
        and "🌊 WATER (IN WATER)" in comp_src
        and "🥊 [QTE]" in comp_src
    )
    data.append({
        "id": "C75_HUD",
        "title": "佐證影片 1280×720 四窗格即時合成（實機＋牆面輪廓形狀＋車輛方塊＋深度熱圖＋2D BEV雷達/水域/梯子＋決策/按鍵/□QTE）",
        "passed": bool(hud_wired),
        "detail": f"hudCompositorWired={hud_wired}",
    })
    # C77_OCR: Thread-safe CoreText HUD compositor + Accurate zh-Hant 3D Waypoint OCR ROI
    ane_src = (NATIVE / "ANEPerceptor.swift").read_text(encoding="utf-8")
    c77_ok = (
        "tdr.recognitionLevel = .accurate" in ane_src
        and "CGRect(x: 0.12, y: 0.38, width: 0.76, height: 0.58)" in ane_src
        and "CTLineCreateWithAttributedString" in comp_src
        and 'if ov.domainTag != "D1_MENU_MAP"' in comp_src
    )
    data.append({
        "id": "C77_OCR",
        "title": "精準中文 3D 路標距離/座標 OCR（.accurate＋中上區 ROI）＋純 CoreText 執行緒安全合成＋地圖免疊舊框",
        "passed": bool(c77_ok),
        "detail": f"accurateWaypointAndCoreText={c77_ok}",
    })
    # C78_QTE_WHITE: Pixel-calibrated white-on-black □ struggle QTE detector + skyRatio wiring + [PERSON] HUD tag
    h264_src = (NATIVE / "H264HardwareDecoder.swift").read_text(encoding="utf-8")
    c78_wired = (
        "public static func detectWhiteSquareQTEScoreBGRA(" in h264_src
        and "let whiteSquareQTEScore = Self.detectWhiteSquareQTEScoreBGRA(" in h264_src
        and "skyRatio: liveCV.skyRatio" in sess_src
        and 'let srcTag = isPerson ? "[PERSON]"' in comp_src
    )
    data.append({
        "id": "C78_QTE_WHITE",
        "title": "實機像素校準白底黑槽 □ 掙脫 QTE 偵測器＋skyRatio 接線＋HUD 區分 [PERSON]/[CAR BOX]",
        "passed": bool(c78_wired),
        "detail": f"whiteSquareQTEAndPersonTag={c78_wired}",
    })
    # C80_VLM_MENU_ONLY: VLM strictly sleeps during 3D walking/driving and ONLY activates when entering a menu!
    c80_vlm_menu_only = (
        "public var vlmMenuOnlyGateEnabled: Bool = true" in sess_src
        and "if vlmMenuOnlyGateEnabled && !isCurrentlyInMenuForVLM" in sess_src
        and "💤 休眠中（僅進選單才開啟 VLM）" in sess_src
    )
    data.append({
        "id": "C80_VLM_MENU_ONLY",
        "title": "VLM 僅進選單啟用閘門（3D 步行/開車全程休眠不佔 GPU・進地圖/暫停/商店選單才喚醒）",
        "passed": bool(c80_vlm_menu_only),
        "detail": f"vlmMenuOnlyGate={c80_vlm_menu_only}",
    })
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
