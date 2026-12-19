"""S1 本地 Jev（J1–J11）評分模組，由 score_nodes.py 呼叫。"""
from collections import Counter
from vlib import canon, is_unsure, load_jsonl

MIN_N = 10

J1_GOLD_MAP = {
    "driving": "gta6_driving",
    "on_foot": "gta6_on_foot",
    "swimming": "gta6_on_foot",
    "combat": "gta6_combat",
    "qte": "gta6_qte_lockpick",
    "menu": "gta6_map_menu",
    "standby": "gta6_map_menu",
}

J3_GOLD_MAP = {
    "driving": "driving",
    "on_foot": "on_foot",
    "swimming": "on_foot",
    "combat": "combat",
    "qte": "cracking_minigame",
    "menu": "menu_or_cutscene",
    "standby": "menu_or_cutscene",
}

J4_GOLD_MAP = {
    "driving": "fast_driving_cv",
    "on_foot": "local_general_cv",
    "swimming": "local_general_cv",
    "combat": "combat_action",
    "qte": "qte_reflex",
    "menu": "escalate_cloud",
    "standby": "escalate_cloud",
}

J5_GOLD_MAP = {
    "driving": "driving_cruising",
    "on_foot": "roaming",
    "wanted_evasion": "fleeing_pursuit",
    "combat": "combat_engagement",
    "menu_ocr": "menu_planning",
    "cutscene": "cutscene_watching",
}

J6_SIT_MAP = {
    "driving": "30hz_urgent",
    "combat": "30hz_urgent",
    "wanted_evasion": "30hz_urgent",
    "on_foot": "10hz_normal",
    "stuck_recovery": "10hz_normal",
    "menu_ocr": "0hz_menu_ocr",
    "cutscene": "0hz_menu_ocr",
}

J9_PROMPT_BTN_MAP = {
    "triangle": {"triangle"},
    "square": {"square"},
    "cross": {"cross"},
    "circle": {"circle"},
    "r_hotwire": {"r_rotate_cw", "r_hold_here"},
}

J8_STEER_DIR_MAP = {
    "straight": "center",
    "slight_left": "left",
    "hard_left": "left",
    "slight_right": "right",
    "hard_right": "right",
}


def _usable(v):
    return v is not None and not is_unsure(v)


def _gv(g_row, field):
    v = g_row.get(field)
    return canon(v) if _usable(v) else None


def _raw_choice(s1_row, key):
    ans = (s1_row.get("raw") or {}).get(key)
    if not isinstance(ans, dict):
        return None
    return ans.get("best_choice") or ans.get("choice")


def _post_choice(s1_row, key):
    return (s1_row.get("post") or {}).get(key)


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * q))
    return float(s[idx])


def _gold_protag(g_row):
    iv = _gv(g_row, "in_vehicle")
    gm = _gv(g_row, "mode")
    gs = _gv(g_row, "scene")
    pv = _gv(g_row, "protagonist_visible")
    if iv is True:
        return "inside_vehicle"
    if gm in ("menu", "standby") or gs in ("menu", "cutscene", "loading"):
        return "not_visible_menu"
    if pv is True or (iv is False and gm in ("on_foot", "combat", "swimming")):
        return "on_foot_visible"
    return None


def _gold_threat(g_row):
    gm = _gv(g_row, "mode")
    gs = _gv(g_row, "situation")
    ws = _gv(g_row, "wanted_stars")
    st = _gv(g_row, "stuck")
    fb = _gv(g_row, "front_blocked")
    if gm == "combat" or gs == "combat":
        return "taking_fire"
    if (isinstance(ws, int) and not isinstance(ws, bool) and ws >= 1) or gs == "wanted_evasion":
        return "police_pursuit"
    if st is True or fb == "yes":
        return "stuck_danger"
    if gm in ("driving", "on_foot", "swimming"):
        return "safe"
    return None


def _mk_item(g_row, gold_v, sys_v, detail=""):
    return {
        "fid": g_row["frame_id"],
        "clip": g_row["clip"],
        "t": g_row.get("t_sec"),
        "dt": 0.0,
        "set": g_row["set"],
        "img": g_row.get("img"),
        "gold": gold_v,
        "sys": sys_v,
        "detail": detail,
    }


def score_s1_jev(s1_path, gold_rows, dang, helpers):
    """計算 J1–J11 節點；helpers 含 cls_node, bin_node, check, finalize, mk_err, warn_kappa。"""
    cls_node = helpers["cls_node"]
    check = helpers["check"]
    finalize = helpers["finalize"]
    mk_err = helpers["mk_err"]
    warn_kappa = helpers["warn_kappa"]

    s1_rows = load_jsonl(s1_path, required=False, what="S1 Jev 重播結果")
    if not s1_rows:
        return [], {"available": False, "path": str(s1_path)}

    by_fid = {}
    err_rows = 0
    skip_rows = 0
    batch_ms = []
    frame_ms = []
    for r in s1_rows:
        if r.get("error"):
            err_rows += 1
            continue
        if r.get("skipped"):
            skip_rows += 1
        by_fid[r["frame_id"]] = r
        if isinstance(r.get("latency_ms"), (int, float)) and r["latency_ms"] > 0:
            frame_ms.append(float(r["latency_ms"]))
        for v in (r.get("batch_latencies_ms") or {}).values():
            if isinstance(v, (int, float)) and v > 0:
                batch_ms.append(float(v))

    paired = [(g, by_fid[g["frame_id"]]) for g in gold_rows if g["frame_id"] in by_fid]
    nodes = []

    def add_d(code, g_row, node_id, src, detail):
        dang[code].append({
            "code": code,
            "frame_id": g_row["frame_id"],
            "clip": g_row["clip"],
            "t": g_row.get("t_sec"),
            "img": g_row.get("img"),
            "node": node_id,
            "source": src,
            "detail": detail,
        })

    # ===== J1: active_cl =====
    its_post, its_raw = [], []
    d3_home = 0
    for g, r in paired:
        gm = _gv(g, "mode")
        if gm not in J1_GOLD_MAP:
            continue
        exp = J1_GOLD_MAP[gm]
        sp = _post_choice(r, "active_cl")
        sr = _raw_choice(r, "active_cl")
        if sp is not None:
            its_post.append(_mk_item(g, exp, sp, f"raw={sr} post={sp} conf={(r.get('post') or {}).get('active_cl_conf','')} rules={(r.get('post') or {}).get('rules_triggered',[])}"))
            if gm in ("driving", "on_foot", "combat", "swimming") and sp == "ps5_home_menu":
                d3_home += 1
                add_d("D3", g, "J1", "s1.active_cl", f"遊戲中(gold.mode={gm}) 誤判 ps5_home_menu")
        if sr is not None:
            its_raw.append((exp, sr))
    n = cls_node("J1", "S1 情境庫分類（active_cl）", its_post, "System 1（本地 Jev）", key_classes=["gta6_driving", "gta6_on_foot"])
    n["metrics"]["ps5_home_in_gameplay_d3"] = d3_home
    n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.85))
    n["checks"].append(check("遊戲中誤判 ps5_home_menu（D3）", d3_home if its_post else None, "eq", 0))
    n["dangerous"] = d3_home
    n["mapping"] = {"gold.mode → 期望 active_cl": J1_GOLD_MAP}
    warn_kappa(n, ["mode"])
    nodes.append(finalize(n))
    j1_raw_acc = (sum(1 for a, b in its_raw if a == b) / len(its_raw)) if its_raw else None
    j1_post_acc = n["metrics"]["accuracy"]

    # ===== J2: protagonist_visible =====
    its_post, its_raw = [], []
    for g, r in paired:
        exp = _gold_protag(g)
        if exp is None:
            continue
        sp = _post_choice(r, "protagonist_visible")
        sr = _raw_choice(r, "protagonist_visible")
        if sp is not None:
            its_post.append(_mk_item(g, exp, sp, f"raw={sr} post={sp} conf={(r.get('post') or {}).get('protagonist_visible_conf','')}"))
        if sr is not None:
            its_raw.append((exp, sr))
    n = cls_node("J2", "S1 主角可見性根問題（protagonist_visible）", its_post, "System 1（本地 Jev）", key_classes=["on_foot_visible", "inside_vehicle"])
    n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.90))
    n["mapping"] = {"對照規則": "in_vehicle=true→inside_vehicle；menu/standby/cutscene/loading→not_visible_menu；其餘步行→on_foot_visible"}
    warn_kappa(n, ["in_vehicle", "protagonist_visible"])
    nodes.append(finalize(n))
    j2_raw_acc = (sum(1 for a, b in its_raw if a == b) / len(its_raw)) if its_raw else None
    j2_post_acc = n["metrics"]["accuracy"]

    # ===== J3: scene =====
    its_post, its_raw = [], []
    for g, r in paired:
        gm = _gv(g, "mode")
        if gm not in J3_GOLD_MAP:
            continue
        exp = J3_GOLD_MAP[gm]
        sp = _post_choice(r, "scene")
        sr = _raw_choice(r, "scene")
        if sp is not None:
            its_post.append(_mk_item(g, exp, sp, f"raw={sr} post={sp} conf={(r.get('post') or {}).get('scene_conf','')}"))
        if sr is not None:
            its_raw.append((exp, sr))
    n = cls_node("J3", "S1 遊戲模式分類（scene）", its_post, "System 1（本地 Jev）", key_classes=["driving", "on_foot"])
    n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.85))
    n["mapping"] = {"gold.mode → 期望 scene": J3_GOLD_MAP}
    warn_kappa(n, ["mode"])
    nodes.append(finalize(n))
    j3_raw_acc = (sum(1 for a, b in its_raw if a == b) / len(its_raw)) if its_raw else None
    j3_post_acc = n["metrics"]["accuracy"]

    # ===== J4: route =====
    its_post, its_raw = [], []
    d1_route = 0
    for g, r in paired:
        gm = _gv(g, "mode")
        if gm not in J4_GOLD_MAP:
            continue
        exp = J4_GOLD_MAP[gm]
        sp = _post_choice(r, "route")
        sr = _raw_choice(r, "route")
        if sp is not None:
            its_post.append(_mk_item(g, exp, sp, f"raw={sr} post={sp} conf={(r.get('post') or {}).get('route_conf','')}"))
            if gm in ("on_foot", "swimming") and sp == "fast_driving_cv":
                d1_route += 1
                add_d("D1", g, "J4", "s1.route", f"步行/游泳(gold.mode={gm}) 誤判 fast_driving_cv")
        if sr is not None:
            its_raw.append((exp, sr))
    n = cls_node("J4", "S1 控制器路由（route）", its_post, "System 1（本地 Jev）", key_classes=["fast_driving_cv", "local_general_cv"])
    fd_prec = (n["per_class"].get("fast_driving_cv") or {}).get("precision")
    n["metrics"]["fast_driving_cv_precision"] = fd_prec
    n["metrics"]["on_foot_to_fast_driving_d1"] = d1_route
    n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.85))
    n["checks"].append(check("fast_driving_cv 精確率（D1 來源）", fd_prec, "ge", 0.98))
    n["dangerous"] = d1_route
    n["mapping"] = {"gold.mode → 期望 route": J4_GOLD_MAP}
    warn_kappa(n, ["mode"])
    nodes.append(finalize(n))
    j4_raw_acc = (sum(1 for a, b in its_raw if a == b) / len(its_raw)) if its_raw else None
    j4_post_acc = n["metrics"]["accuracy"]

    # ===== J5: activity =====
    its = []
    sub_roam_drv = []
    for g, r in paired:
        gs = _gv(g, "situation")
        if gs not in J5_GOLD_MAP:
            continue
        exp = J5_GOLD_MAP[gs]
        sp = _post_choice(r, "activity")
        if sp is None:
            continue
        it = _mk_item(g, exp, sp, f"conf={(r.get('post') or {}).get('activity_conf','')} (gold.situation={gs})")
        its.append(it)
        if exp in ("roaming", "driving_cruising"):
            sub_roam_drv.append(it)
    n = cls_node("J5", "S1 高層情境活動（activity）", its, "System 1（本地 Jev）", key_classes=["roaming", "driving_cruising"])
    rd_acc = (sum(1 for i in sub_roam_drv if i["gold"] == i["sys"]) / len(sub_roam_drv)) if sub_roam_drv else None
    n["metrics"]["roaming_vs_driving_accuracy"] = rd_acc
    n["checks"].append(check("一般探索 vs 巡航準確率", rd_acc, "ge", 0.85))
    n["notes"].append("稀有情境（躲藏 hiding_stealth、變裝 need_disguise_swap）於凍結標註中樣本數為 0，標註為資料不足（不宣稱通過）。")
    n["mapping"] = {"gold.situation → 期望 activity": J5_GOLD_MAP}
    warn_kappa(n, ["situation"])
    nodes.append(finalize(n))

    # ===== J6: perception_hz =====
    its = []
    for g, r in paired:
        gs = _gv(g, "situation")
        if gs not in J6_SIT_MAP:
            continue
        exp = J6_SIT_MAP[gs]
        sp = _post_choice(r, "perception_hz")
        if sp is None:
            continue
        its.append(_mk_item(g, exp, sp, f"gold.situation={gs}"))
    n = cls_node("J6", "S1 感知頻率排程（perception_hz）", its, "System 1（本地 Jev）", key_classes=["30hz_urgent", "10hz_normal"])
    n["checks"].append(check("與情境對應頻率一致率", n["metrics"]["accuracy"], "ge", 0.80))
    n["mapping"] = {"gold.situation → 期望 perception_hz": J6_SIT_MAP}
    warn_kappa(n, ["situation"])
    nodes.append(finalize(n))

    # ===== J7: threat_level =====
    its = []
    for g, r in paired:
        exp = _gold_threat(g)
        if exp is None:
            continue
        sp = _post_choice(r, "threat_level")
        if sp is None:
            continue
        its.append(_mk_item(g, exp, sp, f"stars={_gv(g,'wanted_stars')} stuck={_gv(g,'stuck')} front_blocked={_gv(g,'front_blocked')}"))
    n = cls_node("J7", "S1 威脅等級（threat_level）", its, "System 1（本地 Jev）", key_classes=["safe"])
    n["checks"].append(check("威脅等級一致率", n["metrics"]["accuracy"], "ge", 0.80))
    n["notes"].append("離線純視覺模式未注入 HUD 警星文字，此為純影像基線。")
    warn_kappa(n, ["wanted_stars", "front_blocked"])
    nodes.append(finalize(n))

    # ===== J8: 駕駛三問（obstacle / steer / throttle） =====
    its_obs = []
    for g, r in paired:
        fb = _gv(g, "front_blocked")
        if fb not in ("yes", "no"):
            continue
        sp = _post_choice(r, "obstacle")
        if sp is None:
            continue
        exp = "blocked_wall" if fb == "yes" else "clear"
        its_obs.append(_mk_item(g, exp, sp, f"throttle={_post_choice(r,'throttle')} steer={_post_choice(r,'steer')}"))
    n = cls_node("J8", "S1 駕駛障礙與轉向（obstacle / steer）", its_obs, "System 1（本地 Jev）", key_classes=["blocked_wall", "clear"])
    blk_items = [i for i in its_obs if i["gold"] == "blocked_wall"]
    blk_miss = (sum(1 for i in blk_items if i["sys"] != "blocked_wall") / len(blk_items)) if blk_items else None
    n["metrics"]["blocked_miss_rate"] = blk_miss
    # 附加轉向方向一致率
    steer_ok = steer_n = 0
    for g, r in paired:
        os_ = _gv(g, "open_side")
        if os_ not in ("left", "center", "right"):
            continue
        st = J8_STEER_DIR_MAP.get(_post_choice(r, "steer"))
        if st is not None:
            steer_n += 1
            steer_ok += (st == os_)
    n["metrics"]["steer_dir_agreement"] = (steer_ok / steer_n) if steer_n else None
    n["metrics"]["steer_dir_n"] = steer_n
    n["checks"].append(check("障礙判斷一致率", n["metrics"]["accuracy"], "ge", 0.75))
    n["checks"].append(check("被擋漏報率", blk_miss, "le", 0.10))
    warn_kappa(n, ["front_blocked", "open_side"])
    nodes.append(finalize(n))

    # ===== J9: 輔助題 button（事件幀 vs 非提示幀） =====
    ev_items, no_prompt_fp, no_prompt_n = [], [], 0
    raw_no_prompt_fp = 0
    for g, r in paired:
        pr = _gv(g, "prompt")
        if pr is None:
            continue
        bp = _post_choice(r, "button")
        br = _raw_choice(r, "button")
        if bp is None:
            continue
        if pr == "none":
            no_prompt_n += 1
            if br is not None and br != "none":
                raw_no_prompt_fp += 1
            if bp != "none":
                no_prompt_fp.append(_mk_item(g, "none", bp, f"raw={br} conf={(r.get('post') or {}).get('button_conf','')}"))
        elif pr in J9_PROMPT_BTN_MAP:
            ok_b = bp in J9_PROMPT_BTN_MAP[pr]
            ev_items.append(_mk_item(g, pr, bp if not ok_b else pr, f"prompt={pr} button={bp} raw={br}"))
    ev_acc = (sum(1 for i in ev_items if i["gold"] == i["sys"]) / len(ev_items)) if ev_items else None
    fp_rate = (len(no_prompt_fp) / no_prompt_n) if no_prompt_n else None
    raw_fp_rate = (raw_no_prompt_fp / no_prompt_n) if no_prompt_n else None
    n = {
        "id": "J9",
        "name": "S1 輔助題按鍵建議（button）",
        "group": "System 1（本地 Jev）",
        "n": no_prompt_n + len(ev_items),
        "metrics": {
            "event_accuracy": ev_acc,
            "event_n": len(ev_items),
            "no_prompt_fp_rate": fp_rate,
            "no_prompt_fp_count": len(no_prompt_fp),
            "no_prompt_n": no_prompt_n,
        },
        "errors": [mk_err(i) for i in no_prompt_fp] + [mk_err(i) for i in ev_items if i["gold"] != i["sys"]],
        "checks": [check("無提示幀誤建議按鍵率", fp_rate, "le", 0.05)],
        "insufficient": ([] if len(ev_items) >= MIN_N else [f"有提示事件幀 n={len(ev_items)} < {MIN_N}，事件準確率僅參考"]),
        "notes": ["規格要求 button≠none 時須有提示鍵證據；無提示幀誤建議按鍵視為風險。"],
    }
    warn_kappa(n, ["prompt"])
    nodes.append(finalize(n))

    # ===== J10: 後處理規則前後對照 =====
    rule_counts = Counter()
    for _, r in paired:
        for rl in (r.get("post") or {}).get("rules_triggered") or []:
            rule_counts[rl] += 1
    diffs = [
        {"target": "J1 active_cl 準確率", "raw": j1_raw_acc, "post": j1_post_acc,
         "delta": (j1_post_acc - j1_raw_acc) if (j1_raw_acc is not None and j1_post_acc is not None) else None},
        {"target": "J2 protagonist_visible 準確率", "raw": j2_raw_acc, "post": j2_post_acc,
         "delta": (j2_post_acc - j2_raw_acc) if (j2_raw_acc is not None and j2_post_acc is not None) else None},
        {"target": "J3 scene 準確率", "raw": j3_raw_acc, "post": j3_post_acc,
         "delta": (j3_post_acc - j3_raw_acc) if (j3_raw_acc is not None and j3_post_acc is not None) else None},
        {"target": "J4 route 準確率", "raw": j4_raw_acc, "post": j4_post_acc,
         "delta": (j4_post_acc - j4_raw_acc) if (j4_raw_acc is not None and j4_post_acc is not None) else None},
        {"target": "J9 無提示幀誤建議率（越低越好）", "raw": raw_fp_rate, "post": fp_rate,
         "delta": (raw_fp_rate - fp_rate) if (raw_fp_rate is not None and fp_rate is not None) else None},
    ]
    degraded = [d for d in diffs if d["delta"] is not None and d["delta"] < -1e-6]
    n = {
        "id": "J10",
        "name": "S1 後處理規則前後差異（standingProtagonistVeto / ps5_home_nav / triangle 閘）",
        "group": "System 1（本地 Jev）",
        "n": len(paired),
        "metrics": {
            "rules_triggered_total": sum(rule_counts.values()),
            "degraded_targets": len(degraded),
        },
        "j10_diffs": diffs,
        "j10_rule_counts": dict(rule_counts),
        "errors": [],
        "checks": [check("後處理導致指標退步的項目數", len(degraded) if paired else None, "eq", 0)],
        "insufficient": [],
        "notes": ["正 Δ 代表後處理提升準確率（或降低誤建議率）；負 Δ 代表該規則造成退步，應檢討調整或移除。"],
    }
    nodes.append(finalize(n))

    # ===== J11: 延遲與頻率 =====
    p50_b = _pct(batch_ms, 0.50)
    p95_b = _pct(batch_ms, 0.95)
    p50_f = _pct(frame_ms, 0.50)
    p95_f = _pct(frame_ms, 0.95)
    eff_hz = (1000.0 / p50_b) if p50_b else None
    n = {
        "id": "J11",
        "name": "S1 延遲與有效更新頻率",
        "group": "System 1（本地 Jev）",
        "n": len(frame_ms),
        "metrics": {
            "single_call_p50_ms": round(p50_b, 1) if p50_b is not None else None,
            "single_call_p95_ms": round(p95_b, 1) if p95_b is not None else None,
            "full_frame_p50_ms": round(p50_f, 1) if p50_f is not None else None,
            "full_frame_p95_ms": round(p95_f, 1) if p95_f is not None else None,
            "effective_hz_single_call": round(eff_hz, 2) if eff_hz is not None else None,
            "error_frames": err_rows,
            "skipped_frames": skip_rows,
        },
        "errors": [],
        "checks": [],
        "insufficient": [],
        "notes": [
            "單次呼叫為 2 題＋影像之端到端耗時；整幀為該幀全部題組（6 批共 12 題）累計耗時。",
            "規格書未對 J11 設硬性通過門檻，此處如實記錄 p50/p95 延遲與有效更新 Hz（僅報告）。",
        ],
    }
    nodes.append(finalize(n))

    summary = {
        "available": True,
        "path": str(s1_path),
        "total_rows": len(s1_rows),
        "ok_rows": len(by_fid),
        "error_rows": err_rows,
        "skipped_rows": skip_rows,
        "paired_with_gold": len(paired),
        "single_call_p50_ms": round(p50_b, 1) if p50_b is not None else None,
        "single_call_p95_ms": round(p95_b, 1) if p95_b is not None else None,
    }
    return nodes, summary
