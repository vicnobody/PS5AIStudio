#!/usr/bin/env python3
"""Offline deterministic unit tests (M1-M4) linked directly against PRODUCTION Swift:
  Sources/PS5GeminiAgent/Native/VLMMenuCatalogAndSearcher.swift
"""
import json, subprocess, tempfile, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWIFT_SRC = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "VLMMenuCatalogAndSearcher.swift"

TEST_MAIN = r'''
import Foundation

struct TestRes: Codable { let id: String; let title: String; let passed: Bool; let detail: String }
var results: [TestRes] = []

let catalog = GTA6MenuShopCatalog.defaultSeeded()

// M1: Catalog completeness & semantic query resolution (理髮廳 / 剪頭髮 / barber -> 風格 -> 美髮和美容)
do {
    let rBarber1 = catalog.resolveQuery("標記理髮廳")
    let rBarber2 = catalog.resolveQuery("我想去剪頭髮")
    let rBarber3 = catalog.resolveQuery("barber")
    let rSpray = catalog.resolveQuery("噴漆店")
    let rGun = catalog.resolveQuery("武器店")
    let rStore = catalog.resolveQuery("超商")
    let ok = catalog.categories.count == 9
        && catalog.totalShopEntries >= 40
        && rBarber1.categoryIndex == 7 && rBarber1.categoryTitleZh == "風格" && rBarber1.itemNameZh == "美髮和美容" && rBarber1.hasSubmenu
        && rBarber2.itemNameZh == "美髮和美容"
        && rBarber3.itemNameZh == "美髮和美容"
        && rSpray.categoryIndex == 5 && rSpray.itemNameZh == "給點顏色噴漆店"
        && rGun.categoryIndex == 6 && rGun.categoryTitleZh == "武裝國度"
        && rStore.categoryIndex == 8 && rStore.itemNameZh == "便利商店"
    results.append(TestRes(
        id: "M1",
        title: "GTA 6 9大類選單與商店圖鑑語意解析（理髮廳/剪頭髮/barber→風格→美髮和美容、噴漆/武器/超商）",
        passed: ok,
        detail: "cats=\(catalog.categories.count) shops=\(catalog.totalShopEntries) barber=\(rBarber1.displayLabelZh) spray=\(rSpray.displayLabelZh) gun=\(rGun.displayLabelZh)"
    ))
}

// M2: Cyclic 9-category rail shortest path (故事[1] -> 風格[7] = dpad_up x 3!)
do {
    let m1 = GTA6MenuShopCatalog.shortestRailMove(from: 1, to: 7, total: 9)
    let m2 = GTA6MenuShopCatalog.shortestRailMove(from: 1, to: 5, total: 9)
    let m3 = GTA6MenuShopCatalog.shortestRailMove(from: 7, to: 7, total: 9)
    let ok = (m1.key == "dpad_up" && m1.steps == 3)
        && (m2.key == "dpad_down" && m2.steps == 4)
        && (m3.key == "none" && m3.steps == 0)
    results.append(TestRes(
        id: "M2",
        title: "左側 9 大分類環狀最短路徑計算（故事→風格走上 3 格、故事→載具走下 4 格）",
        passed: ok,
        detail: "1->7:\(m1.key)x\(m1.steps) 1->5:\(m2.key)x\(m2.steps) 7->7:\(m3.key)x\(m3.steps)"
    ))
}

// M3: Full 9-step VLM slow search state machine walkthrough for "標記理髮廳"
do {
    let target = catalog.resolveQuery("標記理髮廳")
    // Step 1: gameplay -> options
    let s1 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "gameplay"),
        ocrLines: [], currentPhase: .openingPauseMenu, inRailMode: true, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 2: pause_menu with 地圖 -> cross
    let s2 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "地圖"),
        ocrLines: ["地圖", "遊戲", "攝影工坊", "設定"], currentPhase: s1.nextPhase, inRailMode: s1.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 3: map collapsed -> dpad_right
    let s3 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: false),
        ocrLines: ["重新置中", "設定目的地", "離開"], currentPhase: s2.nextPhase, inRailMode: s2.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 4: expanded on 故事 (not in rail mode) -> dpad_left back to rail
    let s4 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "故事", highlightedItem: "前往古董店"),
        ocrLines: ["故事", "關閉選單"], currentPhase: s3.nextPhase, inRailMode: s3.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 5: on rail at 故事(1) wanting 風格(7) -> dpad_up
    let s5 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "故事"),
        ocrLines: ["故事", "關閉選單"], currentPhase: s4.nextPhase, inRailMode: s4.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 6: on rail at 風格(7) -> dpad_right into 風格 items
    let s6 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "風格"),
        ocrLines: ["風格", "休閒與街頭", "美髮和美容", "關閉選單"], currentPhase: s5.nextPhase, inRailMode: s5.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 7: inside 風格, highlighted 休閒與街頭 -> dpad_down
    let s7 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "風格", highlightedItem: "休閒與街頭", highlightedHasSubmenu: true),
        ocrLines: ["風格", "休閒與街頭", "美髮和美容"], currentPhase: s6.nextPhase, inRailMode: s6.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 8: inside 風格, highlighted 美髮和美容 > -> dpad_right to open barber branches!
    let s8 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "風格", highlightedItem: "美髮和美容", highlightedHasSubmenu: true, targetIsHighlighted: true),
        ocrLines: ["風格", "美髮和美容", "設定目的地"], currentPhase: s7.nextPhase, inRailMode: s7.inRailMode, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 9: inside barber branch list, popup distance shown -> cross (設定目的地)!
    let s9 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, categoryTitle: "風格", highlightedItem: "海濱理髮沙龍", highlightedHasSubmenu: false, inBranchList: true, popupTitle: "海濱理髮沙龍", popupDistance: "0.45 英里"),
        ocrLines: ["風格", "海濱理髮沙龍", "設定目的地"], currentPhase: s8.nextPhase, inRailMode: s8.inRailMode, enteredBranchList: s8.enteredBranchList, waypointPressedCount: 0, autoCloseMap: true
    )
    // Step 10: waypoint confirmed ("移除目的地") -> circle to exit map!
    let s10 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "map_menu", sidebarExpanded: true, waypointConfirmed: true, popupTitle: "海濱理髮沙龍", popupDistance: "0.45 英里"),
        ocrLines: ["移除目的地", "關閉選單"], currentPhase: s9.nextPhase, inRailMode: s9.inRailMode, enteredBranchList: s9.enteredBranchList, waypointPressedCount: 1, autoCloseMap: true
    )
    // Step 11: back in gameplay -> done + succeeded!
    let s11 = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "gameplay"),
        ocrLines: [], currentPhase: s10.nextPhase, inRailMode: false, enteredBranchList: false, waypointPressedCount: 1, autoCloseMap: true
    )

    let seq = [s1.action, s2.action, s3.action, s4.action, s5.action, s6.action, s7.action, s8.action, s9.action, s10.action, s11.action]
    let exp = ["options", "cross", "dpad_right", "dpad_left", "dpad_up", "dpad_right", "dpad_down", "dpad_right", "cross", "circle", "done"]
    let ok = (seq == exp) && s11.done && s11.succeeded
    results.append(TestRes(
        id: "M3",
        title: "完整 11 步 VLM 慢速搜尋「標記理髮廳」狀態機閉環（開圖→展開→上切風格→美髮和美容>→分店→×標記→○返回）",
        passed: ok,
        detail: "seq=\(seq.joined(separator: "→")) succeeded=\(s11.succeeded)"
    ))
}

// M4: PS Store safety guard + VLM catalog merge & JSON persistence round-trip
do {
    let target = catalog.resolveQuery("理髮廳")
    let guardDec = VLMMapSearchDecisionEngine.decideNextStep(
        catalog: catalog, target: target,
        vlm: VLMMapSearchStepResult(screenType: "pause_menu", highlightedItem: "PlayStation Store 結帳"),
        ocrLines: [], currentPhase: .enteringMap, inRailMode: true, enteredBranchList: false, waypointPressedCount: 0, autoCloseMap: true
    )
    var mutCat = catalog
    let ext = VLMMenuCatalogExtraction(
        screenType: "map_menu", sidebarExpanded: true, categoryTitle: "風格",
        highlightedItem: "美髮和美容", highlightedHasSubmenu: true,
        items: [
            VLMExtractedCatalogItem(name: "美髮和美容", iconDesc: "白色交叉剪刀與梳子圖示（VLM實測）", hasSubmenu: true),
            VLMExtractedCatalogItem(name: "精品名錶店", iconDesc: "白色手錶圖示", hasSubmenu: true)
        ]
    )
    let merged = mutCat.mergeVLMExtraction(ext, ocrLines: ["風格", "關閉選單", "設定目的地"], iconCropPath: "data/shop_icons/cat_7_風格.png")
    // Also verify anti-hallucination gate rejects gameplay frame with empty OCR!
    let rejectedGameplay = mutCat.mergeVLMExtraction(VLMMenuCatalogExtraction(screenType: "gameplay", items: [VLMExtractedCatalogItem(name: "幻覺商店")]), ocrLines: [])
    let tmp = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("test_gta6_catalog.json")
    try? mutCat.save(to: tmp)
    let reloaded = GTA6MenuShopCatalog.loadOrCreateDefault(at: tmp)
    let barberDesc = reloaded.categories.first(where: { $0.index == 7 })?.items.first(where: { $0.nameZh == "美髮和美容" })?.iconDescriptionZh ?? ""
    let hasWatch = reloaded.categories.first(where: { $0.index == 7 })?.items.contains(where: { $0.nameZh == "精品名錶店" }) ?? false
    let ok = guardDec.action == "circle" && merged == 2 && rejectedGameplay == 0 && barberDesc.contains("VLM實測") && hasWatch
    results.append(TestRes(
        id: "M4",
        title: "PS Store 安全攔截＋VLM 擷取合併寫入與 JSON 持久化往返",
        passed: ok,
        detail: "guard=\(guardDec.action) merged=\(merged) hasNewItem=\(hasWatch) desc=\(barberDesc)"
    ))
}

let enc = JSONEncoder(); enc.outputFormatting = .prettyPrinted
if let d = try? enc.encode(results), let s = String(data: d, encoding: .utf8) { print(s) }
'''

with tempfile.TemporaryDirectory() as td:
    main_swift = Path(td) / "main.swift"
    bin_path = Path(td) / "vlm_menu_test"
    main_swift.write_text(TEST_MAIN, encoding="utf-8")
    p = subprocess.run(["swiftc", "-O", str(SWIFT_SRC), str(main_swift), "-o", str(bin_path)], capture_output=True, text=True)
    if p.returncode != 0:
        print("❌ COMPILE FAILED:\n", p.stderr)
        raise SystemExit(1)
    r = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    rows = json.loads(r.stdout)
    print("=" * 78)
    print("PS5AIStudio VLM 選單圖鑑與慢速搜尋引擎離線單元測試（M1–M4）")
    print("=" * 78)
    passed = 0
    for item in rows:
        mark = "✅ [PASS]" if item["passed"] else "❌ [FAIL]"
        passed += int(item["passed"])
        print(f"{mark} {item['id']} {item['title']}\n    細節：{item['detail']}")
    print("-" * 78)
    print(f"總計：{passed} / {len(rows)} 通過（{'ALL PASS' if passed == len(rows) else 'FAILED'}）")
    print("=" * 78)
    raise SystemExit(0 if passed == len(rows) else 1)
