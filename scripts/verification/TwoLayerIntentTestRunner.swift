import Foundation

struct ScenarioIn: Codable {
    let sid: Int
    let goal: String
    let screen: String
    let map_index_open: Bool
    let in_vehicle: Bool
    let in_building: Bool
    let has_gps: Bool
    let near_dest: Bool
    let near_car: Bool
    let qte_lockpick: Bool
    let qte_brawl: Bool
    let stuck_sec: Double
    let hp_pct: Int
    let under_fire: Bool
    let clerk_hostile: Bool
    let star_state: String
    let wanted_stars: Int
    let in_red_zone: Bool
    let heat_clothing: Bool
    let heat_face: Bool
    let heat_vehicle: Bool
    let heat_weapon: Bool
    let heat_couple: Bool
    let has_throwaway: Bool
    let has_trunk_outfit: Bool
    let cash: Int
    let car_damaged: Bool
    let car_scanned: Bool
    let cctv_active: Bool
    let clerk_present: Bool
    let loot_ready: Bool
    let has_stolen_goods: Bool
    let shop_locked: Bool
}

struct ScenarioOut: Codable {
    let sid: Int
    let domain: String
    let intent: String
    let profile: String
    let override_reason: String?
}

struct UnitResult: Codable {
    let id: String
    let title: String
    let passed: Bool
    let detail: String
}

struct RunnerOutput: Codable {
    let unit_results: [UnitResult]
    let scenario_outputs: [ScenarioOut]
    let avg_resolve_us: Double
}

@main
struct TwoLayerIntentTestRunner {
    static func main() {
        var units: [UnitResult] = []

        // T1: 6 Domains & 40 Atomic Intents Bijection + Masked Layer B Constraint
        do {
            let totalIntents = AtomicIntentID.allCases.count
            let unionCount = Set(IntentDomain.allCases.flatMap { $0.allowedIntents }).count
            let allDomainCountsOk = IntentDomain.allCases.allSatisfy { (4...9).contains($0.allowedIntents.count) }
            let maskedHallucination = LayerBJevOutput.parseMasked(
                rawIntent: "combat",
                allowedIntents: IntentDomain.d1MenuMap.allowedIntents,
                fallback: .menuNav
            )
            let ok = (IntentDomain.allCases.count == 6)
                && (totalIntents == 40)
                && (unionCount == 40)
                && allDomainCountsOk
                && (maskedHallucination.selectedIntent == .menuNav)
            units.append(UnitResult(
                id: "T1",
                title: "Layer A 6大類 / Layer B 40原子意圖完整映射 + Masked 4~9選1防幻覺攔截",
                passed: ok,
                detail: "domains=\(IntentDomain.allCases.count), intents=\(totalIntents), unique=\(unionCount), hallucinationFallback=\(maskedHallucination.selectedIntent.rawValue)"
            ))
        }

        // T2: All 7 KY02 IntentSafetyGate Profiles (Zero Safety Violations!)
        do {
            let fullHot = RawDualSenseCommand(lx: 28000, ly: -28000, rx: 16000, ry: -12000, r2: 255, l2: 240, buttons: ["r1", "l1", "cross", "square", "circle"])
            let gDrive = IntentSafetyGate.apply(raw: fullHot, profile: .driveFull, confirmedDriving: true)
            let gDriveDenied = IntentSafetyGate.apply(raw: fullHot, profile: .driveFull, confirmedDriving: false)
            let gFoot = IntentSafetyGate.apply(raw: fullHot, profile: .onFootSafe, confirmedDriving: false)
            let gIntimidate = IntentSafetyGate.apply(raw: fullHot, profile: .intimidateAimOnly, confirmedDriving: false)
            let gCombat = IntentSafetyGate.apply(raw: fullHot, profile: .combatFull, confirmedDriving: false)
            let gStealth = IntentSafetyGate.apply(raw: fullHot, profile: .stealthHideStop, confirmedDriving: true)
            let gMenu = IntentSafetyGate.apply(raw: fullHot, profile: .menuButtonsOnly, confirmedDriving: false)
            let gQTE = IntentSafetyGate.apply(raw: fullHot, profile: .qteExclusive, confirmedDriving: false)

            let sellDrive = AtomicIntentID.sellCarChopshop.defaultTriggerGateProfile(inVehicle: true)
            let sellFoot = AtomicIntentID.sellCarChopshop.defaultTriggerGateProfile(inVehicle: false)
            let sprayDrive = AtomicIntentID.resprayPayNSpray.defaultTriggerGateProfile(inVehicle: true)
            let sprayFoot = AtomicIntentID.resprayPayNSpray.defaultTriggerGateProfile(inVehicle: false)
            let sellGateOk = (sellDrive == .driveFull && sellFoot == .menuButtonsOnly && sprayDrive == .driveFull && sprayFoot == .menuButtonsOnly)

            let ok = (gDrive.command.r2 == 255 && gDrive.command.l2 == 240 && !gDrive.command.buttons.contains("r1"))
                && (gDriveDenied.command.r2 == 0 && gDriveDenied.command.l2 == 0 && gDriveDenied.r2Blocked)
                && (gFoot.command.r2 == 0 && gFoot.command.l2 == 0 && !gFoot.command.buttons.contains("r1"))
                && (gIntimidate.command.l2 == 240 && gIntimidate.command.r2 == 0 && gIntimidate.r2Blocked)
                && (gCombat.command.r2 == 255 && gCombat.command.l2 == 240 && gCombat.command.buttons.contains("r1"))
                && (gStealth.command.r2 == 0 && gStealth.command.l2 == 0 && gStealth.command.lx == 0 && gStealth.command.ly == 0 && gStealth.command.buttons.isEmpty)
                && (gMenu.command.r2 == 0 && gMenu.command.l2 == 0 && gMenu.command.lx == 0 && gMenu.command.buttons.contains("circle"))
                && (gQTE.command.r2 == 0 && gQTE.command.l2 == 0 && gQTE.command.lx == 0 && gQTE.command.rx == 16000)
                && sellGateOk
            units.append(UnitResult(
                id: "T2",
                title: "KY02 意圖感知安全閘 7 種 Profile 全數驗證（含 intimidateAimOnly L2放行/R2硬鎖0、stealthHideStop 全歸零）",
                passed: ok,
                detail: "intimidate(L2=\(gIntimidate.command.l2),R2=\(gIntimidate.command.r2)) stealth(R2=\(gStealth.command.r2),LX=\(gStealth.command.lx)) onFoot(R2=\(gFoot.command.r2),L2=\(gFoot.command.l2))"
            ))
        }

        // T3: Scenario Walkthroughs #062 (abort_menu_escape < 0.6s), hide_flash_stars, cover_heal, intimidate_clerk, split_partner
        do {
            let exec = AtomicS0Executor()
            // #062: Shop menu + solidWhite cops -> abort_menu_escape pressing circle immediately
            let r062 = IntentInvariantGuard.resolve(IntentGuardInput(
                hud: HUDPerceptionOutput(healthPct: 80, wantedStars: 2, starState: .solidWhite),
                screenType: "shop_menu",
                underFire: false
            ))
            let s062 = exec.step(resolved: r062, nowTs: 10.0, hud: HUDPerceptionOutput(wantedStars: 2, starState: .solidWhite), inVehicle: false, screenType: "shop_menu", depthOpenL: 0.5, depthOpenC: 0.5, depthOpenR: 0.5, policeEscapeSteerX: 0, minimapRoadSteerX: 0)
            let g062 = IntentSafetyGate.apply(raw: s062.raw, profile: r062.triggerGateProfile, confirmedDriving: false)

            // Grey flash -> hide_flash_stars -> stealthHideStop inside vehicle (R2=L2=sticks=0), NEVER freeze on foot!
            let rGrey = IntentInvariantGuard.resolve(IntentGuardInput(
                hud: HUDPerceptionOutput(healthPct: 90, wantedStars: 3, starState: .greyFlash),
                inVehicle: true
            ))
            let sGrey = exec.step(resolved: rGrey, nowTs: 20.0, hud: HUDPerceptionOutput(wantedStars: 3, starState: .greyFlash), inVehicle: true, screenType: "gameplay", depthOpenL: 0.6, depthOpenC: 0.7, depthOpenR: 0.6, policeEscapeSteerX: 0, minimapRoadSteerX: 0)
            let gGrey = IntentSafetyGate.apply(raw: sGrey.raw, profile: rGrey.triggerGateProfile, confirmedDriving: true)
            let sGreyOnFoot = exec.step(resolved: rGrey, nowTs: 21.0, hud: HUDPerceptionOutput(wantedStars: 1, starState: .greyFlash), inVehicle: false, screenType: "gameplay", depthOpenL: 0.6, depthOpenC: 0.7, depthOpenR: 0.6, policeEscapeSteerX: 0, minimapRoadSteerX: 0)
            let sGreyInRedZone = exec.step(resolved: rGrey, nowTs: 22.0, hud: HUDPerceptionOutput(wantedStars: 1, starState: .greyFlash, inMinimapRedZone: true), inVehicle: true, screenType: "gameplay", depthOpenL: 0.6, depthOpenC: 0.7, depthOpenR: 0.6, policeEscapeSteerX: 0, minimapRoadSteerX: 0)

            // Intimidate clerk -> L2=235, R2=0
            let rClerk = IntentInvariantGuard.resolve(IntentGuardInput(
                goalMode: "rob_store",
                inBuilding: true,
                clerkPresent: true
            ))
            let sClerk = exec.step(resolved: rClerk, nowTs: 30.0, hud: .empty, inVehicle: false, screenType: "gameplay", depthOpenL: 0.5, depthOpenC: 0.5, depthOpenR: 0.5, policeEscapeSteerX: 0, minimapRoadSteerX: 0)
            let gClerk = IntentSafetyGate.apply(raw: sClerk.raw, profile: rClerk.triggerGateProfile, confirmedDriving: false)

            // Low HP under fire -> cover_heal (R1 -> L1+square)
            let rHeal = IntentInvariantGuard.resolve(IntentGuardInput(
                hud: HUDPerceptionOutput(healthPct: 28),
                underFire: true
            ))
            let sHeal1 = exec.step(resolved: rHeal, nowTs: 40.0, hud: HUDPerceptionOutput(healthPct: 28), inVehicle: false, screenType: "gameplay", depthOpenL: 0.5, depthOpenC: 0.5, depthOpenR: 0.5, policeEscapeSteerX: 0, minimapRoadSteerX: 0)
            let sHeal2 = exec.step(resolved: rHeal, nowTs: 40.75, hud: HUDPerceptionOutput(healthPct: 28), inVehicle: false, screenType: "gameplay", depthOpenL: 0.5, depthOpenC: 0.5, depthOpenR: 0.5, policeEscapeSteerX: 0, minimapRoadSteerX: 0)

            // Couple heat -> split_partner
            let rSplit = IntentInvariantGuard.resolve(IntentGuardInput(
                hud: HUDPerceptionOutput(heat: HeatFlags(couple: true))
            ))

            let ok = (r062.finalIntent == .abortMenuEscape && g062.command.buttons.contains("circle") && g062.command.r2 == 0)
                && (rGrey.finalIntent == .hideFlashStars && sGrey.tookControl && !sGreyOnFoot.tookControl && !sGreyInRedZone.tookControl && gGrey.command.r2 == 0 && gGrey.command.l2 == 0 && gGrey.command.lx == 0)
                && (rClerk.finalIntent == .intimidateClerk && gClerk.command.l2 == 235 && gClerk.command.r2 == 0)
                && (rHeal.finalIntent == .coverHeal && sHeal1.raw.buttons.contains("r1") && sHeal2.raw.buttons.contains("square"))
                && (rSplit.finalIntent == .splitPartner)

            units.append(UnitResult(
                id: "T3",
                title: "五大實戰情境核心驗證（#062白星破門強退 / 灰星熄火靜止 / 威嚇店員R2=0 / 殘血掩體吃藥 / 雙人Heat分開）",
                passed: ok,
                detail: "#062=\(r062.finalIntent.rawValue)(○:\(g062.command.buttons.contains("circle"))) grey=\(rGrey.finalIntent.rawValue)(R2:\(gGrey.command.r2)) clerk=\(rClerk.finalIntent.rawValue)(L2:\(gClerk.command.l2),R2:\(gClerk.command.r2)) heal=\(rHeal.finalIntent.rawValue) split=\(rSplit.finalIntent.rawValue)"
            ))
        }

        // T5: IntentChangeTracer Causal Transition Recording, Deduplication, Reason Synthesis & JSONL Persistence
        do {
            let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("intent_tracer_test_\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }
            let tracer = IntentChangeTracer()
            let logPath = tracer.startNewSession(baseDir: tmpDir)
            let snap1 = IntentSensorSnapshot(
                depthL: 70, depthC: 75, depthR: 72, wantedStars: 0, starState: "none", heatFlags: "無",
                inMinimapRedZone: false, compassHeadingDeg: 5.0, compassCardinal: "N", gpsDistanceMeters: 500,
                pixelDiff: 0.032, redGlowRatio: 0, squarePinkRatio: 0, qteType: "none",
                confirmedDriving: false, vehicleScore: -0.6, r2GateReason: "步行保護", txSummary: "R2=0 L2=0 L=(0,-29500)"
            )
            let ev1 = tracer.recordIfChanged(
                nowTs: 100.0, domain: "D5_EXPLORE_MOVE", intent: "walk_explore", branch: "on_foot_cv",
                action: "步行探索", gate: "on_foot_safe", overrideReason: "",
                isQTEActive: false, qteStatus: "", isWatchdogActive: false, watchdogReason: "",
                isSettingMapWaypoint: false, branchSummary: "步行分支", sensors: snap1
            )
            // Identical tick 0.1s later -> MUST be deduplicated (nil) so trace never spams!
            let evDup = tracer.recordIfChanged(
                nowTs: 100.1, domain: "D5_EXPLORE_MOVE", intent: "walk_explore", branch: "on_foot_cv",
                action: "步行探索（前開=75%）", gate: "on_foot_safe", overrideReason: "",
                isQTEActive: false, qteStatus: "", isWatchdogActive: false, watchdogReason: "",
                isSettingMapWaypoint: false, branchSummary: "步行分支", sensors: snap1
            )
            // Transition #062: white star in shop menu -> S005 abort_menu_escape!
            let snap2 = IntentSensorSnapshot(
                depthL: 50, depthC: 50, depthR: 50, wantedStars: 2, starState: "solid_white", heatFlags: "衣架",
                inMinimapRedZone: true, compassHeadingDeg: 90.0, compassCardinal: "E", gpsDistanceMeters: -1,
                pixelDiff: 0.010, redGlowRatio: 0, squarePinkRatio: 0, qteType: "none",
                confirmedDriving: false, vehicleScore: -0.8, r2GateReason: "menu_buttons_only", txSummary: "R2=0 L2=0 btn=circle"
            )
            let ev2 = tracer.recordIfChanged(
                nowTs: 101.2, domain: "D1_MENU_MAP", intent: "abort_menu_escape", branch: "reflex_interrupt",
                action: "🚨 S0[abort_menu_escape] 連拍 ○ 強退選單", gate: "menu_buttons_only",
                overrideReason: "P0_E4(#062): 選單內遇白星破門/受擊 → 0.6s 連拍 ○ 強退選單",
                isQTEActive: false, qteStatus: "", isWatchdogActive: false, watchdogReason: "",
                isSettingMapWaypoint: false, branchSummary: "反射搶佔", sensors: snap2
            )
            Thread.sleep(forTimeInterval: 0.08) // Let async IO flush
            let rawText = (try? String(contentsOfFile: logPath, encoding: .utf8)) ?? ""
            let lines = rawText.split(separator: "\n")
            let ok = (ev1 != nil)
                && (evDup == nil)
                && (ev2 != nil)
                && (ev2?.fromIntent == "walk_explore" && ev2?.toIntent == "abort_menu_escape")
                && (ev2?.triggerSource == "S005 不變量閘")
                && (ev2?.reasonZh.contains("#062") == true)
                && (lines.count == 2)
            units.append(UnitResult(
                id: "T5",
                title: "IntentChangeTracer 意圖與動作切換因果追蹤（防洗版去重＋精確原因合成＋JSONL 落地）",
                passed: ok,
                detail: "ev1=\(ev1 != nil) dupBlocked=\(evDup == nil) ev2Source=\(ev2?.triggerSource ?? "-") jsonlLines=\(lines.count)"
            ))
        }

        // T6: Quantized 3-Bar HP (0..3 max 3 bars) & S005 Low-HP Critical Cover-Heal
        do {
            let q0 = HUDPerceptionOutput.quantizeHealthBars(floatBars: 0.00, maxBars: 2)
            let q1 = HUDPerceptionOutput.quantizeHealthBars(floatBars: 0.25, maxBars: 2)
            let q2 = HUDPerceptionOutput.quantizeHealthBars(floatBars: 1.68, maxBars: 2)
            let q3 = HUDPerceptionOutput.quantizeHealthBars(floatBars: 2.95, maxBars: 3)
            let qCap = HUDPerceptionOutput.quantizeHealthBars(floatBars: 4.50, maxBars: 5) // Must cap at 3 bars!

            let lowHUD = HUDPerceptionOutput(
                healthPct: q1.pct, healthBars: q1.bars, healthMaxBars: 2, healthBarsFloat: 0.25, healthCritical: true,
                wantedStars: 2, starState: .solidWhite
            )
            let resCrit = IntentInvariantGuard.resolve(IntentGuardInput(
                goalMode: "explore", hud: lowHUD, screenType: "gameplay", inVehicle: false, underFire: true
            ))
            let fullHUD = HUDPerceptionOutput(
                healthPct: q3.pct, healthBars: q3.bars, healthMaxBars: 3, healthBarsFloat: 2.95, healthCritical: false,
                wantedStars: 0, starState: .none
            )
            let resFull = IntentInvariantGuard.resolve(IntentGuardInput(
                goalMode: "explore", hud: fullHUD, screenType: "gameplay", inVehicle: false, underFire: false
            ))
            let ok = (q0.bars == 0 && q0.pct == 0)
                && (q1.bars == 1 && q1.pct == 13)
                && (q2.bars == 2 && q2.pct == 84)
                && (q3.bars == 3 && q3.pct == 98)
                && (qCap.bars == 3 && qCap.pct == 100)
                && (resCrit.finalIntent == .coverHeal)
                && (resFull.finalIntent != .coverHeal)
            units.append(UnitResult(
                id: "T6",
                title: "GTA 6 三格量化 HP（0..3 格上限＋危急紅血 S005 cover_heal 搶佔）",
                passed: ok,
                detail: "q0=\(q0.bars) q1=\(q1.bars)(\(q1.pct)%) q2=\(q2.bars)(\(q2.pct)%) q3=\(q3.bars) cap=\(qCap.bars) critIntent=\(resCrit.finalIntent.rawValue)"
            ))
        }

        // T4: Execute 200-Scenario Audit passed via stdin JSON directly on PRODUCTION Swift IntentInvariantGuard.resolve!
        let stdinData = FileHandle.standardInput.readDataToEndOfFile()
        var scenarioOuts: [ScenarioOut] = []
        var avgUs = 0.0
        if !stdinData.isEmpty, let scenarios = try? JSONDecoder().decode([ScenarioIn].self, from: stdinData) {
            let tStart = DispatchTime.now().uptimeNanoseconds
            for s in scenarios {
                let starState = WantedStarState(rawValue: s.star_state) ?? .none
                let hud = HUDPerceptionOutput(
                    healthPct: s.hp_pct,
                    wantedStars: s.wanted_stars,
                    starState: starState,
                    heat: HeatFlags(
                        clothing: s.heat_clothing,
                        face: s.heat_face,
                        vehicle: s.heat_vehicle,
                        weapon: s.heat_weapon,
                        couple: s.heat_couple
                    ),
                    inMinimapRedZone: s.in_red_zone
                )
                let res = IntentInvariantGuard.resolve(IntentGuardInput(
                    goalMode: s.goal,
                    hud: hud,
                    screenType: s.screen,
                    mapIndexOpen: s.map_index_open,
                    inVehicle: s.in_vehicle,
                    inBuilding: s.in_building,
                    hasGPS: s.has_gps,
                    nearDest: s.near_dest,
                    nearCar: s.near_car,
                    qteLockpick: s.qte_lockpick,
                    qteBrawl: s.qte_brawl,
                    stuckSeconds: s.stuck_sec,
                    underFire: s.under_fire,
                    clerkHostile: s.clerk_hostile,
                    hasThrowawayOutfit: s.has_throwaway,
                    hasTrunkOutfit: s.has_trunk_outfit,
                    cashUSD: s.cash,
                    carDamaged: s.car_damaged,
                    carScanned: s.car_scanned,
                    cctvActive: s.cctv_active,
                    clerkPresent: s.clerk_present,
                    lootReady: s.loot_ready,
                    hasStolenGoods: s.has_stolen_goods,
                    shopLockedDetected: s.shop_locked
                ))
                scenarioOuts.append(ScenarioOut(
                    sid: s.sid,
                    domain: res.finalDomain.rawValue,
                    intent: res.finalIntent.rawValue,
                    profile: res.triggerGateProfile.rawValue,
                    override_reason: res.overrideReason
                ))
            }
            let elapsedNs = DispatchTime.now().uptimeNanoseconds - tStart
            avgUs = scenarios.isEmpty ? 0.0 : (Double(elapsedNs) / 1000.0) / Double(scenarios.count)
        }

        let payload = RunnerOutput(unit_results: units, scenario_outputs: scenarioOuts, avg_resolve_us: avgUs)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted]
        if let outData = try? enc.encode(payload), let str = String(data: outData, encoding: .utf8) {
            print(str)
        }
    }
}
