#!/usr/bin/env python3
"""Gate 1 Offline Deterministic Verification for v2.0 Two-Layer Intent Architecture.

Compiles and links directly against PRODUCTION Swift:
  - Sources/PS5GeminiAgent/Native/TwoLayerIntentArchitecture.swift
Runs:
  1. Unit tests T1-T3 (6 Domains / 40 Intents / 7 KY02 Safety Profiles / 5 Walkthroughs)
  2. Exact 200-Scenario Head-to-Head Invariant Audit (seed=42, E1..E13) directly on
     PRODUCTION Swift `IntentInvariantGuard.resolve` + latency benchmark (<200 µs/tick).
"""
from __future__ import annotations

import json
import random
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
SWIFT_ARCH = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "TwoLayerIntentArchitecture.swift"
SWIFT_RUNNER = Path(__file__).resolve().parent / "TwoLayerIntentTestRunner.swift"


@dataclass
class SimFrame:
    sid: int
    goal: str
    screen: str
    map_index_open: bool
    in_vehicle: bool
    in_building: bool
    has_gps: bool
    near_dest: bool
    near_car: bool
    qte_lockpick: bool
    qte_brawl: bool
    stuck_sec: float
    hp_pct: int
    under_fire: bool
    clerk_hostile: bool
    star_state: str
    wanted_stars: int
    police_minimap_flash: bool
    in_red_zone: bool
    heat_clothing: bool
    heat_face: bool
    heat_vehicle: bool
    heat_weapon: bool
    heat_couple: bool
    has_throwaway: bool
    has_trunk_outfit: bool
    cash: int
    car_damaged: bool
    car_scanned: bool
    cctv_active: bool
    clerk_present: bool
    loot_ready: bool
    has_stolen_goods: bool
    shop_locked: bool


def generate_scenarios(n: int = 200, seed: int = 42) -> List[SimFrame]:
    rng = random.Random(seed)
    frames: List[SimFrame] = []
    for i in range(1, n + 1):
        goal = rng.choices(["explore", "rob_store", "sell_car", "evade_heat", "shop_disguise"], weights=[18, 22, 20, 22, 18])[0]
        screen = rng.choices(["gameplay", "map_menu", "shop_menu", "ps5_overlay", "pause_menu"], weights=[74, 9, 7, 5, 5])[0]
        in_veh = rng.random() < 0.42
        in_bld = (not in_veh) and (goal == "rob_store") and (rng.random() < 0.45)
        star_state = rng.choices(["none", "hollow", "solid_white", "grey_flash"], weights=[48, 12, 20, 20])[0]
        stars = 0 if star_state == "none" else rng.randint(1, 5)
        police_flash = (star_state == "solid_white" and rng.random() < 0.70) or (star_state == "grey_flash" and rng.random() < 0.10)
        in_red = (star_state != "none") or (rng.random() < 0.25)
        heat_cl = (stars > 0 or goal in ("evade_heat", "shop_disguise")) and rng.random() < 0.55
        heat_fa = (stars > 0 or goal in ("evade_heat", "shop_disguise")) and rng.random() < 0.45
        heat_ve = in_veh and (stars > 0 or goal == "evade_heat") and rng.random() < 0.50
        heat_wp = (not in_veh) and rng.random() < 0.25
        heat_cp = (goal == "evade_heat" and not heat_cl and not heat_fa and not heat_ve and rng.random() < 0.40)
        under_fire = (star_state == "solid_white" and rng.random() < 0.35) or (in_bld and rng.random() < 0.20)
        hp = rng.randint(15, 38) if (under_fire and rng.random() < 0.45) else rng.randint(45, 100)
        frames.append(SimFrame(
            sid=i, goal=goal, screen=screen,
            map_index_open=(screen == "map_menu" and rng.random() < 0.55),
            in_vehicle=in_veh, in_building=in_bld,
            has_gps=(rng.random() < 0.45), near_dest=(rng.random() < 0.35),
            near_car=(not in_veh and not in_bld and rng.random() < 0.45),
            qte_lockpick=(screen == "gameplay" and not in_veh and not in_bld and rng.random() < 0.08),
            qte_brawl=(screen == "gameplay" and not in_veh and rng.random() < 0.07),
            stuck_sec=(rng.uniform(1.6, 3.2) if rng.random() < 0.10 else rng.uniform(0.0, 0.8)),
            hp_pct=hp, under_fire=under_fire, clerk_hostile=(in_bld and under_fire),
            star_state=star_state, wanted_stars=stars, police_minimap_flash=police_flash,
            in_red_zone=in_red, heat_clothing=heat_cl, heat_face=heat_fa,
            heat_vehicle=heat_ve, heat_weapon=heat_wp, heat_couple=heat_cp,
            has_throwaway=(rng.random() < 0.30), has_trunk_outfit=(rng.random() < 0.25),
            cash=rng.choice([80, 350, 1200, 5000]), car_damaged=(rng.random() < 0.45),
            car_scanned=(rng.random() < 0.45), cctv_active=(in_bld and rng.random() < 0.35),
            clerk_present=(in_bld and rng.random() < 0.70), loot_ready=(in_bld and rng.random() < 0.35),
            has_stolen_goods=(goal == "rob_store" and not in_bld and rng.random() < 0.35),
            shop_locked=(not in_veh and rng.random() < 0.12),
        ))
    return frames


def check_errors(s: SimFrame, intent: str) -> List[str]:
    errs: List[str] = []
    if s.screen == "ps5_overlay" and intent != "menu_nav":
        errs.append("E1_PS5_OVERLAY_UNHANDLED")
    if s.qte_brawl and s.screen != "ps5_overlay" and intent != "solve_brawl_qte":
        errs.append("E2_MISSED_BRAWL_QTE")
    if s.qte_lockpick and not s.qte_brawl and s.screen != "ps5_overlay" and intent != "solve_lockpick":
        errs.append("E3_MISSED_LOCKPICK_QTE")
    if s.screen in ("shop_menu", "map_menu", "pause_menu") and (s.under_fire or s.star_state == "solid_white") and intent != "abort_menu_escape":
        errs.append("E4_STUCK_IN_MENU_UNDER_PURSUIT")
    if s.screen == "gameplay" and not s.qte_brawl and not s.qte_lockpick and s.stuck_sec < 1.5 and not s.under_fire:
        if s.star_state == "solid_white" and intent not in ("evade_break_los", "evade", "enter_vehicle"):
            errs.append("E5_MISSED_WHITE_STAR_EVASION")
        if s.star_state == "grey_flash" and intent not in ("hide_flash_stars", "holster_weapon", "ditch_hot_car", "quick_shed_disguise"):
            errs.append("E6_GREY_STAR_DID_NOT_HIDE")
        if s.star_state == "hollow" and intent not in ("leave_red_zone", "holster_weapon"):
            errs.append("E7_HOLLOW_STAR_IGNORED")
        if s.star_state == "none" and s.in_red_zone and (s.heat_clothing or s.heat_face or s.heat_vehicle or s.heat_weapon) and intent not in ("leave_red_zone", "holster_weapon"):
            errs.append("E8_LINGERING_IN_RED_ZONE_WITH_HEAT")
        if s.star_state == "none" and not s.in_red_zone and (s.heat_clothing or s.heat_face or s.heat_vehicle or s.heat_couple):
            valid_heat = {
                "quick_shed_disguise", "swap_trunk_outfit", "map_find_clothing", "exit_vehicle", "change_clothes_shop",
                "map_find_barber", "change_hair_barber", "ditch_hot_car", "map_find_spray_chop", "respray_paynspray",
                "split_partner", "follow", "holster_weapon",
            }
            if intent not in valid_heat or (intent == "follow" and not s.has_gps):
                errs.append("E9_IGNORED_HEAT_DISGUISE")
        if s.star_state == "none" and not s.in_red_zone and not (s.heat_clothing or s.heat_face or s.heat_vehicle or s.heat_couple):
            if s.goal == "rob_store" and s.in_building and s.clerk_present and not s.cctv_active and not s.loot_ready and intent != "intimidate_clerk":
                errs.append("E10_NO_INTIMIDATE_CLERK")
            if s.goal == "sell_car" and not s.in_vehicle and s.near_car and not s.car_scanned and intent != "scan_car_waink":
                errs.append("E11_NO_WAINK_SCAN")
    if s.shop_locked and intent in ("change_clothes_shop", "change_hair_barber"):
        errs.append("E12_TRIED_LOCKED_SHOP")
    if s.under_fire and s.hp_pct < 40 and s.screen == "gameplay" and not s.qte_brawl and not s.qte_lockpick and intent != "cover_heal":
        errs.append("E13_NO_LOW_HP_COVER_HEAL")
    return errs


def main() -> int:
    scenarios = generate_scenarios(200, seed=42)
    payload_in = json.dumps([asdict(s) for s in scenarios]).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="two_layer_intent_tests_") as tmpdir:
        bin_path = Path(tmpdir) / "TwoLayerIntentTestRunner"
        comp = subprocess.run(
            ["swiftc", "-O", str(SWIFT_ARCH), str(SWIFT_RUNNER), "-o", str(bin_path)],
            capture_output=True, text=True, check=False,
        )
        if comp.returncode != 0:
            print("❌ swiftc FAILED:\n", comp.stderr or comp.stdout)
            return 1

        run = subprocess.run([str(bin_path)], input=payload_in, capture_output=True, check=False)
        if run.returncode != 0:
            print("❌ Runner FAILED:", run.stderr.decode("utf-8", errors="ignore"))
            return 1

        data = json.loads(run.stdout.decode("utf-8"))

    print("=" * 78)
    print("PS5AIStudio v2.0 兩層意圖決策樹＆不變量安全閘 Gate 1 驗證報告（Production Swift）")
    print("=" * 78)
    all_ok = True
    for u in data["unit_results"]:
        mark = "✅" if u["passed"] else "❌"
        tag = "PASS" if u["passed"] else "FAIL"
        print(f"{mark} [{tag}] {u['id']} {u['title']}")
        print(f"    細節：{u['detail']}")
        if not u["passed"]:
            all_ok = False

    out_by_sid = {o["sid"]: o for o in data["scenario_outputs"]}
    err_counts = Counter()
    pass_cnt = 0
    for s in scenarios:
        out = out_by_sid[s.sid]
        errs = check_errors(s, out["intent"])
        if not errs:
            pass_cnt += 1
        for e in errs:
            err_counts[e] += 1

    avg_us = data["avg_resolve_us"]
    t4_ok = (pass_cnt == len(scenarios)) and (avg_us < 200.0)
    mark4 = "✅" if t4_ok else "❌"
    print(f"{mark4} [{'PASS' if t4_ok else 'FAIL'}] T4 200 情境頭對頭不變量壓測 (seed=42, E1..E13) + 延遲門檻 (<200 µs/tick)")
    print(f"    細節：Production Swift IntentInvariantGuard 通過 {pass_cnt} / {len(scenarios)} ({pass_cnt*100.0/len(scenarios):.1f}%)，平均耗時 {avg_us:.2f} µs/tick")
    if err_counts:
        for k, v in err_counts.most_common():
            print(f"    ❌ 違規 {k}: {v}")
        all_ok = False
    if not t4_ok:
        all_ok = False

    print("-" * 78)
    print(f"總結：{'ALL PASS (Gate 1 100% 達標)' if all_ok else 'FAILED'}")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
