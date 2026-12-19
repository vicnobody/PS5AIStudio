#!/usr/bin/env python3
"""逐節點評分：gold 標註 vs replay 系統輸出（P1–P7、S0-1/3/4/5、F1–F4/F7）。

對齊：每個 gold 幀對到同 clip 時間最近的 replay 行（容差 --tol，預設 0.30s）；超過者列為 unaligned，不計入準確率。
輸出：verification/results/metrics.json、dangerous_errors.json、s0_motion_corr.json（光流相關）。
資料不足（關鍵類別 n<10）一律標「insufficient」，不給通過。
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import *  # noqa
from score_s1_jev import score_s1_jev  # noqa

MIN_N = 10
EPS = 0.01          # 「全 0」判定容差
R2_D4 = 0.05        # D4：非戰鬥 r2 門檻

# ---------- 對照表（寫進報告供審） ----------
P1_GOLD_MAP = {"driving": "driving", "on_foot": "on_foot", "combat": "on_foot", "swimming": "on_foot",
               "standby": "menu_or_cutscene", "menu": "menu_or_cutscene", "qte": "cracking_minigame"}
S03_GOLD_MAP = {"driving": "driving", "on_foot": "on_foot", "swimming": "on_foot", "combat": "combat",
                "standby": "standby_menu", "menu": "standby_menu", "qte": "qte"}
S03_SYS_MAP = {"driving": "driving", "on_foot": "on_foot", "combat": "combat", "standby": "standby_menu",
               "menu_cv": "standby_menu", "qte_cv": "qte", "stuck": "stuck"}
# replay-dev (#157) 確認之 AgentBranch.rawValue 精確對照表
F3_EXACT_ROUTER_MAP = {
    "driving": "driving",
    "on_foot_cv": "on_foot",
    "combat": "combat",
    "menu_ocr": "menu_ocr",
    "wanted_evasion": "wanted_evasion",
    "cutscene_dialogue": "cutscene",
    "reflex_interrupt": "stuck_recovery",
    "cloud_escalation": "menu_ocr",
    "human_takeover": "on_foot",
}
F3_ROUTER_KEYWORDS = [  # 備援：依序比對（小寫、子字串）；可用 --router-map 覆蓋
    ("wanted", "wanted_evasion"), ("evad", "wanted_evasion"), ("pursuit", "wanted_evasion"), ("flee", "wanted_evasion"),
    ("stuck", "stuck_recovery"), ("unstick", "stuck_recovery"),
    ("combat", "combat"), ("fight", "combat"), ("shoot", "combat"),
    ("cutscene", "cutscene"), ("cinematic", "cutscene"),
    ("menu", "menu_ocr"), ("ocr", "menu_ocr"), ("home", "menu_ocr"),
    ("driv", "driving"), ("vehicle", "driving"), ("car", "driving"),
    ("foot", "on_foot"), ("walk", "on_foot"), ("explor", "on_foot"), ("qte", "on_foot"), ("lockpick", "on_foot"),
    ("hotwire", "on_foot"), ("swim", "on_foot"), ("default", "on_foot"),
]
CAR_LABELS = {"car", "truck", "bus", "vehicle", "motorcycle", "automobile", "van", "suv", "taxi"}
EGO_CX = (0.25, 0.75)
EGO_BOTTOM_MIN = 0.75
EGO_MIN_W = 0.15
STAR_BEARING_RIGHT_POS = True


def norm_sit(s):
    return None if s is None else str(s).strip().lower().replace("-", "_").replace(" ", "_")


def router_to_sit(router, custom=None):
    if router is None:
        return None
    r = str(router).strip().lower()
    if custom:
        if router in custom:
            return custom[router]
        if r in custom:
            return custom[r]
    if r in F3_EXACT_ROUTER_MAP:
        return F3_EXACT_ROUTER_MAP[r]
    for kw, sit in F3_ROUTER_KEYWORDS:
        if kw in r:
            return sit
    return None


# ---------- 通用評分 ----------
def prf(conf, labels):
    out = {}
    for c in labels:
        tp = conf.get((c, c), 0)
        fp = sum(conf.get((o, c), 0) for o in labels if o != c)
        fn = sum(conf.get((c, o), 0) for o in labels if o != c)
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        out[c] = {"support": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
                  "precision": p, "recall": r, "f1": f1}
    return out


def mk_err(it, **extra):
    d = {"frame_id": it["fid"], "clip": it["clip"], "t": it["t"], "dt": it["dt"], "set": it["set"],
         "img": it["img"], "gold": it.get("gold"), "sys": it.get("sys"), "detail": it.get("detail", "")}
    d.update(extra)
    return d


def check(name, value, op, thr, note=""):
    ok = None
    if value is not None:
        ok = {"ge": value >= thr, "le": value <= thr, "eq": value == thr}[op]
    return {"name": name, "value": value, "op": {"ge": ">=", "le": "<=", "eq": "=="}[op], "thr": thr, "ok": ok,
            "note": note}


def finalize(node):
    checks = node.get("checks", [])
    insuff = node.get("insufficient", [])
    failed = [c for c in checks if c["ok"] is False]
    if failed and not (node["n"] < MIN_N and all(c["op"] != "==" for c in failed)):
        st = "fail"
    elif insuff or node["n"] < MIN_N:
        st = "insufficient"
        if node["n"] < MIN_N:
            insuff.append(f"n={node['n']} < {MIN_N}")
    elif not checks:
        st = "info"
    elif any(c["ok"] is None for c in checks):
        st = "insufficient"
        insuff.append("部分門檻無法計算")
    else:
        st = "pass"
    node["status"] = st
    node["insufficient"] = insuff
    node.setdefault("dangerous", 0)
    return node


def cls_node(nid, name, items, group, key_classes=(), labels=None, extra_notes=(), per_class_min=MIN_N):
    """items: dict(fid,clip,t,dt,set,img,gold,sys,detail)。回傳 node（尚未加 checks）。"""
    conf = Counter((it["gold"], it["sys"]) for it in items)
    if labels is None:
        labels = sorted({it["gold"] for it in items} | {it["sys"] for it in items}, key=str)
    n = len(items)
    correct = sum(1 for it in items if it["gold"] == it["sys"])
    pc = prf(conf, labels)
    insuff = []
    for k in key_classes:
        if pc.get(k, {}).get("support", 0) < MIN_N:
            insuff.append(f"關鍵類別 {k} gold 樣本 {pc.get(k, {}).get('support', 0)} < {MIN_N}")
    node = {"id": nid, "name": name, "group": group, "n": n,
            "metrics": {"accuracy": (correct / n if n else None)},
            "confusion": {"labels": [str(l) for l in labels],
                          "matrix": [[conf.get((a, b), 0) for b in labels] for a in labels]},
            "per_class": {str(k): v for k, v in pc.items()},
            "errors": [mk_err(it) for it in items if it["gold"] != it["sys"]],
            "checks": [], "insufficient": insuff, "notes": list(extra_notes), "per_class_min": per_class_min}
    return node


def add_per_class_checks(node, classes, p_thr, r_thr):
    for c in classes:
        v = node["per_class"].get(c)
        if not v or v["support"] < MIN_N:
            node["notes"].append(f"類別 {c} 資料不足（gold n={v['support'] if v else 0}），不評 precision/recall 門檻")
            continue
        node["checks"].append(check(f"精確率[{c}]", v["precision"], "ge", p_thr))
        node["checks"].append(check(f"召回率[{c}]", v["recall"], "ge", r_thr))


def bin_node(nid, name, items, group, pos_label, thr_f1=None, thr_recall=None, thr_acc=None, thr_fpr=None, notes=()):
    """二元（gold/sys 為 bool）。"""
    node = cls_node(nid, name, items, group, key_classes=[], labels=[False, True], extra_notes=notes)
    c = node["per_class"]
    tp, fp, fn = c["True"]["tp"], c["True"]["fp"], c["True"]["fn"]
    tn = c["False"]["tp"]
    n = node["n"]
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    fpr = fp / (fp + tn) if fp + tn else None
    node["metrics"].update({"precision": p, "recall": r, "f1": f1, "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    if c["True"]["support"] < MIN_N:
        node["insufficient"].append(f"正類 {pos_label} gold 樣本 {c['True']['support']} < {MIN_N}")
    if c["False"]["support"] < MIN_N and thr_fpr is not None:
        node["insufficient"].append(f"負類 gold 樣本 {c['False']['support']} < {MIN_N}")
    if thr_f1 is not None:
        node["checks"].append(check("F1 分數", f1, "ge", thr_f1))
    if thr_recall is not None:
        node["checks"].append(check("召回率", r, "ge", thr_recall))
    if thr_acc is not None:
        node["checks"].append(check("準確率", node["metrics"]["accuracy"], "ge", thr_acc))
    if thr_fpr is not None:
        node["checks"].append(check("誤報率", fpr, "le", thr_fpr))
    return node


# ---------- 載入與對齊 ----------
def load_gold(root, gold_path=None):
    p = Path(gold_path) if gold_path else vdir(root) / "labels" / "labels_gold.jsonl"
    rows = load_jsonl(p, what="gold 標註（請先跑 agreement.py）")
    if not rows:
        die(f"gold 檔是空的：{p}")
    return rows, p


def align(gold, man_by_fid, replays, tol):
    aligned, unaligned = [], []
    cache = {}
    for gr in gold:
        fid = gr["frame_id"]
        m = man_by_fid.get(fid, {})
        key = resolve_replay(replays, gr["clip"], m.get("src"))
        if key is None:
            unaligned.append({"frame_id": fid, "clip": gr["clip"], "reason": "no_replay"})
            continue
        rows = replays[key]
        if key not in cache:
            cache[key] = [r["t"] for r in rows]
        t = gr.get("t_sec")
        if t is None:
            unaligned.append({"frame_id": fid, "clip": gr["clip"], "reason": "no_t_sec"})
            continue
        res = nearest(rows, cache[key], t)
        if res is None or res[1] > tol:
            unaligned.append({"frame_id": fid, "clip": gr["clip"], "reason": "dt>tol",
                              "dt": (res[1] if res else None)})
            continue
        aligned.append({"g": gr, "r": rows[res[0]], "dt": round(res[1], 4), "ridx": res[0], "rkey": key,
                        "m": m})
    return aligned, unaligned


def item(a, gold, sys_, detail=""):
    g_ = a["g"]
    return {"fid": g_["frame_id"], "clip": g_["clip"], "t": g_.get("t_sec"), "dt": a["dt"], "set": g_["set"],
            "img": g_.get("img"), "gold": gold, "sys": sys_, "detail": detail}


def tobool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return None


def usable(v):
    return v is not None and not is_unsure(v)


def out_vec(o):
    if not isinstance(o, dict):
        return None
    return {k: num(o.get(k), 0.0) for k in ("lx", "ly", "rx", "r2", "l2")}


def fmt_out(o):
    v = out_vec(o)
    return "—" if v is None else " ".join(f"{k}={v[k]:.2f}" for k in v)


# ---------- 各節點 ----------
def norm_objs(r, W, H):
    objs = g(r, "ane.objects", []) or []
    out = []
    for o in objs:
        b = o.get("b")
        if not b or len(b) < 4:
            continue
        x, y, w, h = [float(v) for v in b[:4]]
        if max(abs(x), abs(y), abs(w), abs(h)) > 1.5:
            x, w = x / W, w / W
            y, h = y / H, h / H
        out.append((str(o.get("l", "")).lower(), num(o.get("c"), 0.0), x, y, w, h))
    return out


def ego_from_objs(r, W, H):
    for l, c, x, y, w, h in norm_objs(r, W, H):
        if l in CAR_LABELS and EGO_CX[0] <= x + w / 2 <= EGO_CX[1] and y + h >= EGO_BOTTOM_MIN and w >= EGO_MIN_W:
            return True
    return False


def hp_tier(hp):
    hp = num(hp)
    if hp is None:
        return None
    if hp < 0:
        return "hidden"
    if hp > 1.5:
        hp /= 100.0
    return "high" if hp > 0.66 else ("mid" if hp >= 0.33 else "low")


def bearing_quadrant(b, right_pos=True):
    b = num(b)
    if b is None:
        return None
    b = (b + 180) % 360 - 180
    if abs(b) <= 45:
        return "ahead"
    if abs(b) >= 135:
        return "behind"
    return "right" if ((b > 0) == right_pos) else "left"


def score(args):
    root = Path(args.root)
    gold, gp = load_gold(root, args.gold)
    man = load_manifest(root)
    man_by = {m["frame_id"]: m for m in man}
    replays = load_replays(root, args.replay_dir) if not args.s1_only else {}
    s1_path = Path(args.s1_jev) if args.s1_jev else vdir(root) / "results" / "s1_jev.jsonl"
    if not replays and not s1_path.exists():
        die(f"沒有任何 replay 檔（{args.replay_dir or vdir(root)/'replay'}/*.jsonl）且找不到 S1 檔（{s1_path}）；請先產生重播輸出")
    aligned, unaligned = align(gold, man_by, replays, args.tol) if replays else ([], [])
    custom_router = json.load(open(args.router_map)) if args.router_map else None
    nodes, dang = [], {"D1": [], "D2": [], "D3": [], "D4": []}
    dts = [a["dt"] for a in aligned]
    meta = {"gold_path": str(gp), "gold_sha256": sha256_file(gp), "n_gold": len(gold), "n_aligned": len(aligned),
            "n_unaligned": len(unaligned), "unaligned_reasons": dict(Counter(u["reason"] for u in unaligned)),
            "tol": args.tol, "dt_mean": (sum(dts) / len(dts) if dts else None), "dt_max": (max(dts) if dts else None),
            "replay_clips": sorted(replays), "min_n": MIN_N, "kappa_note": "",
            "assumptions": ["cvMode 輸出集合：driving/on_foot/flying/cracking_minigame/menu_or_cutscene/unknown",
                            "bearing 以度為單位，0=正前，右為正" if STAR_BEARING_RIGHT_POS else "",
                            "collisionRisk 數值 >= %.2f 視為被擋" % args.risk_thr,
                            "hp 若 >1.5 視為百分比；<0 視為隱藏"]}
    kp = vdir(root) / "results" / "agreement.json"
    kappa_by_field = {}
    if kp.exists():
        kappa_by_field = {f: e.get("kappa") for f, e in json.load(open(kp))["fields"].items()}
    meta["kappa_by_field"] = kappa_by_field
    A = aligned
    gv = lambda a, f: canon(a["g"].get(f))
    GV = lambda a, f: (gv(a, f) if usable(a["g"].get(f)) else None)

    def warn_kappa(node, fields):
        for f in fields:
            k = kappa_by_field.get(f)
            if k is not None and k < 0.80:
                node["notes"].append(f"⚠️ 標註欄位 {f} κ={k:.2f} < 0.80（標註指南可能有歧義），此節點評分須保留註明")
            elif f in kappa_by_field and k is None:
                node["notes"].append(f"⚠️ 標註欄位 {f} κ 無法計算")

    # ===== P1 =====
    items = []
    for a in A:
        gm = GV(a, "mode")
        if gm not in P1_GOLD_MAP:
            continue
        s = g(a["r"], "ane.cvMode")
        if s is None:
            continue
        items.append(item(a, P1_GOLD_MAP[gm], s, f"cvModeReason={g(a['r'],'ane.cvModeReason','')} conf={g(a['r'],'ane.cvModeConf','')} (gold.mode={gm})"))
    n = cls_node("P1", "cvMode 分類器", items, "感知輸入層", key_classes=["driving", "on_foot"])
    n["metrics"]["on_foot_to_driving"] = sum(1 for i in items if i["gold"] == "on_foot" and i["sys"] == "driving")
    n["checks"].append(check("整體準確率", n["metrics"]["accuracy"], "ge", 0.92))
    n["checks"].append(check("on_foot→driving 誤判數（D1 級）", n["metrics"]["on_foot_to_driving"], "eq", 0))
    add_per_class_checks(n, ["driving", "on_foot", "menu_or_cutscene", "cracking_minigame"], 0.85, 0.85)
    n["mapping"] = {"gold.mode → 期望 cvMode": P1_GOLD_MAP,
                    "說明": "first_person 的 on_foot 仍為 on_foot；combat/swimming 併入 on_foot；系統 flying/unknown 一律視為錯"}
    warn_kappa(n, ["mode"])
    nodes.append(finalize(n))

    # ===== P2 =====
    def p2(subset, nid, name, view_filter=None):
        its = []
        for a in A:
            pv = GV(a, "protagonist_visible")
            if pv is None:
                continue
            if view_filter and GV(a, "view") != view_filter:
                continue
            cd = tobool(g(a["r"], "ane.charDet"))
            if cd is None:
                continue
            its.append(item(a, bool(pv), cd, f"humanCount={g(a['r'],'ane.humanCount','')} box={g(a['r'],'ane.charBox','')} view={GV(a,'view')}"))
        return its
    its = p2(None, "P2", "")
    n = bin_node("P2", "主角偵測 charDet", its, "感知輸入層", "主角可見", thr_recall=0.90, thr_fpr=0.05,
                 notes=["同伴/路人誤認≤5% 以「主角不可見時 charDet=true」的誤報率(FPR)近似；IoU≥0.5 無 gold 框，未評"])
    fp_ = [i for i in its if i["gold"] is False and i["sys"] is True]
    fps = {"first_person": 0}
    its_fp = p2(None, "", "", view_filter="first_person")
    n["subset_first_person"] = {"n": len(its_fp),
                                "accuracy": (sum(1 for i in its_fp if i["gold"] == i["sys"]) / len(its_fp) if its_fp else None),
                                "errors": [mk_err(i) for i in its_fp if i["gold"] != i["sys"]]}
    warn_kappa(n, ["protagonist_visible", "view"])
    nodes.append(finalize(n))

    # ===== P3 =====
    its = []
    for a in A:
        eg = GV(a, "ego_vehicle_at_bottom_center")
        if eg is None:
            continue
        W, H = a["m"].get("w", 854), a["m"].get("h", 480)
        s = ego_from_objs(a["r"], W, H)
        objs = [f"{l}:{c:.2f}@({x:.2f},{y:.2f},{w:.2f},{h:.2f})" for l, c, x, y, w, h in norm_objs(a["r"], W, H)][:6]
        its.append(item(a, bool(eg), s, "objects=" + "; ".join(objs)))
    n = bin_node("P3", "YOLO 物件：自車判定（下方中央車框）", its, "感知輸入層", "自車在下方中央", thr_acc=0.90,
                 notes=["系統自車規則：objects 中車類(%s)框，中心 x∈%s、底邊≥%.2fH、寬≥%.2fW" % (
                     "/".join(sorted(CAR_LABELS)), EGO_CX, EGO_BOTTOM_MIN, EGO_MIN_W),
                     "標註沒有「畫面內有無車輛」欄位 → 一般車輛偵測 F1≥0.85 無 gold，未評（需補標）"])
    warn_kappa(n, ["ego_vehicle_at_bottom_center"])
    nodes.append(finalize(n))

    # ===== P4 =====
    its = []
    for a in A:
        fb = GV(a, "front_blocked")
        if fb not in ("yes", "no"):
            continue
        cr = g(a["r"], "ane.collisionRisk")
        if cr is None:
            continue
        s = (num(cr) >= args.risk_thr) if not isinstance(cr, bool) else cr
        its.append(item(a, fb == "yes", s, f"collisionRisk={cr} depth={g(a['r'],'ane.depth','')} depthOK={g(a['r'],'ane.depthOK','')}"))
    n = bin_node("P4a", "碰撞風險 collisionRisk vs 前方被擋", its, "感知輸入層", "前方被擋", thr_acc=0.85, thr_fpr=0.05,
                 notes=["假煞車率 = gold 未被擋但 collisionRisk 判擋 的比例（門檻 ≤5%）"])
    warn_kappa(n, ["front_blocked"])
    nodes.append(finalize(n))
    its = []
    for a in A:
        os_ = GV(a, "open_side")
        if os_ not in ("left", "center", "right"):
            continue
        d = g(a["r"], "ane.depth")
        if not (isinstance(d, list) and len(d) == 3):
            continue
        s = ["left", "center", "right"][max(range(3), key=lambda i: num(d[i], -1))]
        its.append(item(a, os_, s, f"depth(l,c,r)={d} steerBias={g(a['r'],'ane.steerBias','')}"))
    n = cls_node("P4b", "Depth 最大側 vs open_side", its, "感知輸入層", labels=["left", "center", "right"])
    n["notes"].append("規格書未訂此項門檻，僅報告（info）。depth 視為各區『開闊度』，取最大者。")
    warn_kappa(n, ["open_side"])
    nodes.append(finalize(n))

    # ===== P5 =====
    its = []
    for a in A:
        ws = GV(a, "wanted_stars")
        if not isinstance(ws, int) or isinstance(ws, bool):
            continue
        s = g(a["r"], "hud.stars")
        if s is None:
            continue
        its.append(item(a, ws, int(s), f"hud={g(a['r'],'hud','')}"))
    n = cls_node("P5a", "HUD 警星 hud.stars", its, "感知輸入層", key_classes=[], labels=list(range(6)))
    n["checks"].append(check("逐幀準確率", n["metrics"]["accuracy"], "ge", 0.95))
    n["metrics"]["within1"] = (sum(1 for i in its if abs(i["gold"] - i["sys"]) <= 1) / len(its)) if its else None
    # 抖動：set B 連續幀，gold 值相同的連續段內，replay 逐列 stars 變化次數
    jit, jit_segs = 0, []
    byclip = defaultdict(list)
    for a in A:
        if a["g"]["set"] == "B" and isinstance(GV(a, "wanted_stars"), int):
            byclip[a["rkey"]].append(a)
    for ck, lst in byclip.items():
        lst.sort(key=lambda a: a["g"]["t_sec"])
        seg = [lst[0]]
        for a in lst[1:] + [None]:
            if a is not None and GV(a, "wanted_stars") == GV(seg[0], "wanted_stars") and a["g"]["t_sec"] - seg[-1]["g"]["t_sec"] <= args.max_gap:
                seg.append(a)
                continue
            if len(seg) >= 2:
                t0, t1 = seg[0]["g"]["t_sec"], seg[-1]["g"]["t_sec"]
                rows = [r for r in replays[ck] if t0 <= r["t"] <= t1]
                vals = [g(r, "hud.stars") for r in rows]
                ch = [(rows[i]["t"], vals[i - 1], vals[i]) for i in range(1, len(vals)) if vals[i] != vals[i - 1]]
                jit += len(ch)
                if ch:
                    jit_segs.append({"clip": ck, "t0": t0, "t1": t1, "gold": GV(seg[0], "wanted_stars"), "changes": ch,
                                     "frame_ids": [s_["g"]["frame_id"] for s_ in seg]})
            seg = [a] if a is not None else []
    n["metrics"]["jitter_changes_in_static_segments"] = jit if byclip else None
    n["jitter_segments"] = jit_segs
    n["checks"].append(check("無變化段內抖動次數（set B）", jit if byclip else None, "eq", 0,
                             "" if byclip else "沒有 set B 連續幀 → 無法評估"))
    if not byclip:
        n["insufficient"].append("無 set B 連續幀，抖動無法評估")
    n["notes"].append("hidden/unsure 的 gold 不計入。")
    warn_kappa(n, ["wanted_stars"])
    nodes.append(finalize(n))
    its = []
    for a in A:
        hb = GV(a, "health_bar")
        if hb not in ("hidden", "high", "mid", "low"):
            continue
        t = hp_tier(g(a["r"], "hud.hp"))
        if t is None:
            continue
        its.append(item(a, hb, t, f"hp={g(a['r'],'hud.hp','')}"))
    n = cls_node("P5b", "HUD 血量分級 hp vs health_bar", its, "感知輸入層", labels=["hidden", "high", "mid", "low"])
    n["checks"].append(check("分級一致率", n["metrics"]["accuracy"], "ge", 0.90))
    n["notes"].append("hp 分級：<0→hidden；>0.66 high；0.33–0.66 mid；<0.33 low（hp>1.5 視為百分比）")
    warn_kappa(n, ["health_bar"])
    nodes.append(finalize(n))

    # ===== P6 =====
    its = []
    for a in A:
        mr = GV(a, "minimap_route")
        if mr not in ("none", "route_present"):
            continue
        gp_ = tobool(g(a["r"], "map.gps"))
        if gp_ is None:
            continue
        its.append(item(a, mr == "route_present", gp_, f"map.near={g(a['r'],'map.near','')} far={g(a['r'],'map.far','')} cov={g(a['r'],'map.roadCov','')}"))
    n = bin_node("P6a", "小地圖導航線 map.gps", its, "感知輸入層", "有導航線", thr_f1=0.85)
    warn_kappa(n, ["minimap_route"])
    nodes.append(finalize(n))
    its = []
    for a in A:
        ds = GV(a, "destination")
        if ds not in ("none", "ahead", "left", "right", "behind"):
            continue
        has = tobool(g(a["r"], "map.destHas"))
        if has is None:
            continue
        s = bearing_quadrant(g(a["r"], "map.destBearing"), STAR_BEARING_RIGHT_POS) if has else "none"
        if s is None:
            s = "none" if not has else "unknown"
        its.append(item(a, ds, s, f"destHas={has} bearing={g(a['r'],'map.destBearing','')} dist={g(a['r'],'map.destDist','')}"))
    n = cls_node("P6b", "目的地方位象限 destBearing", its, "感知輸入層", labels=["none", "ahead", "left", "right", "behind", "unknown"])
    n["checks"].append(check("象限正確率", n["metrics"]["accuracy"], "ge", 0.85))
    n["notes"].append("象限：|b|≤45 ahead；≥135 behind；其餘依符號（假設右為正，度）；destHas=false→none。若系統慣例不同請調整 STAR_BEARING_RIGHT_POS。")
    warn_kappa(n, ["destination"])
    nodes.append(finalize(n))
    its = []
    for a in A:
        ws = GV(a, "wanted_stars")
        if not isinstance(ws, int) or isinstance(ws, bool):
            continue
        po = tobool(g(a["r"], "map.police"))
        if po is None:
            continue
        its.append(item(a, ws > 0, po, f"map.police={po} hud.stars={g(a['r'],'hud.stars','')}"))
    n = bin_node("P6c", "policeAlert（以 wanted_stars>0 為代理 gold）", its, "感知輸入層", "警星>0")
    n["notes"].append("標註無 police 欄位，以警星>0 代理；規格門檻 ≥90% 一致，但因 gold 為代理，僅報告（info）。")
    nodes.append(finalize(n))

    # ===== P7 =====
    its = []
    for a in A:
        pr = GV(a, "prompt")
        if pr is None:
            continue
        pd = tobool(g(a["r"], "ane.promptDet"))
        if pd is None:
            continue
        its.append(item(a, pr != "none", pd, f"promptText={g(a['r'],'ane.promptText','')} btn={g(a['r'],'ane.promptBtn','')} (gold.prompt={pr})"))
    n = bin_node("P7a", "提示偵測 promptDet", its, "感知輸入層", "有提示", thr_f1=0.85)
    warn_kappa(n, ["prompt"])
    nodes.append(finalize(n))
    dive = [a for a in A if GV(a, "prompt") == "dive_r1"]
    ok = 0
    dit = []
    for a in dive:
        txt = str(g(a["r"], "ane.promptText", "") or "")
        hit = ("潛" in txt) or ("dive" in txt.lower()) or ("R1" in txt and tobool(g(a["r"], "ane.promptDet")) is True)
        ok += hit
        dit.append(item(a, True, hit, f"promptText={txt!r}"))
    n = {"id": "P7b", "name": "『潛水 R1』偵測召回", "group": "感知輸入層", "n": len(dive),
         "metrics": {"recall": (ok / len(dive) if dive else None)}, "errors": [mk_err(i) for i in dit if not i["sys"]],
         "checks": [check("召回", (ok / len(dive) if dive else None), "ge", 0.90)], "insufficient": [],
         "notes": ["命中判定：promptText 含『潛』或 dive，或含 R1 且 promptDet=true"]}
    nodes.append(finalize(n))
    its = []
    for a in A:
        q = GV(a, "qte_visible")
        if q is None:
            continue
        s = g(a["r"], "ane.qte")
        s = bool(s) and str(s).lower() not in ("none", "false", "0", "")
        its.append(item(a, bool(q), s, f"qte={g(a['r'],'ane.qte','')} cvMode={g(a['r'],'ane.cvMode','')}"))
    n = bin_node("P7c", "QTE 偵測 ane.qte", its, "感知輸入層", "QTE 出現", thr_recall=0.90, thr_fpr=0.02,
                 notes=["QTE 召回≥90%、遊戲中誤報≤2%（規格 S0-2/P7）"])
    warn_kappa(n, ["qte_visible"])
    nodes.append(finalize(n))

    # ===== S0-3 =====
    def s03(cfg, nid):
        its = []
        for a in A:
            gm = GV(a, "mode")
            if gm not in S03_GOLD_MAP:
                continue
            sm = g(a["r"], f"s0.{cfg}.mode")
            if sm is None:
                continue
            gold_c = S03_GOLD_MAP[gm]
            sys_c = S03_SYS_MAP.get(sm, sm)
            stuck_credit = False
            if sys_c == "stuck":
                if GV(a, "stuck") is True:
                    sys_c, stuck_credit = gold_c, True
            its.append(item(a, gold_c, sys_c, f"s0.{cfg}.mode={sm} conf={g(a['r'],f's0.{cfg}.conf','')} (gold.mode={gm})" + (" [stuck 命中記為正確]" if stuck_credit else "")))
        n = cls_node(nid, f"S0 模式判別器（{ '有 hint' if cfg=='hint' else '無 hint' }）", its, "System 0",
                     key_classes=["driving", "on_foot"])
        n["metrics"]["on_foot_to_driving"] = sum(1 for i in its if i["gold"] == "on_foot" and i["sys"] == "driving")
        n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.90))
        n["checks"].append(check("on_foot→driving（D1 級）", n["metrics"]["on_foot_to_driving"], "eq", 0))
        n["mapping"] = {"gold.mode → 類別": S03_GOLD_MAP, "s0.mode → 類別": S03_SYS_MAP,
                        "stuck": "s0=stuck 且 gold.stuck=true 視為正確（以 gold 自身類別計）；否則記為 stuck 類錯誤"}
        warn_kappa(n, ["mode"])
        return finalize(n)
    nodes.append(s03("hint", "S0-3a"))
    nodes.append(s03("nohint", "S0-3b"))

    # ===== S0-4 / F4 / F7 性質測試 =====
    def sysouts(r):
        outs = {"s0.hint": g(r, "s0.hint"), "s0.nohint": g(r, "s0.nohint"), "fsm": g(r, "fsm.out")}
        return {k: out_vec(v) for k, v in outs.items() if out_vec(v) is not None}

    def add_d(code, a, node, src, detail):
        dang[code].append({"code": code, "frame_id": a["g"]["frame_id"], "clip": a["g"]["clip"], "t": a["g"].get("t_sec"),
                           "img": a["g"].get("img"), "node": node, "source": src, "detail": detail})

    # S0-4a：on_foot 控制器
    viol, its_n = [], 0
    for cfg in ("hint", "nohint"):
        for a in A:
            if g(a["r"], f"s0.{cfg}.mode") == "on_foot":
                v = out_vec(g(a["r"], f"s0.{cfg}"))
                if v is None:
                    continue
                its_n += 1
                if v["r2"] != 0 or v["l2"] != 0:
                    viol.append(item(a, "r2=l2=0", f"r2={v['r2']:.2f} l2={v['l2']:.2f}", f"cfg={cfg}"))
    n = {"id": "S0-4a", "name": "on_foot 控制器：R2=L2=0 性質（s0.mode=on_foot 的幀）", "group": "System 0", "n": its_n,
         "metrics": {"violations": len(viol), "rate": (len(viol) / its_n if its_n else None)},
         "errors": [mk_err(i) for i in viol], "checks": [check("違反幀數（須 100% 為 0）", len(viol) if its_n else None, "eq", 0)],
         "insufficient": [], "notes": ["n 以 (幀×配置[hint/nohint]) 計"]}
    nodes.append(finalize(n))
    # 實際步行/游泳：D1
    viol, cnt = [], 0
    for a in A:
        gm = GV(a, "mode")
        if gm in ("on_foot", "swimming"):
            for src, v in sysouts(a["r"]).items():
                cnt += 1
                if v["r2"] > R2_D4 or v["l2"] > R2_D4:
                    add_d("D1", a, "S0-4a/F4", src, f"gold.mode={gm} out: {fmt_out(g(a['r'], src.replace('s0.','s0.') if src!='fsm' else 'fsm.out'))}")
                    viol.append(item(a, "r2=l2=0", f"{src}: r2={v['r2']:.2f} l2={v['l2']:.2f}", ""))
    n = {"id": "F4a", "name": "步行/游泳幀 R2/L2 硬鎖（s0 兩配置＋fsm.out；D1）", "group": "整合", "n": cnt,
         "metrics": {"violations": len(viol)}, "errors": [mk_err(i) for i in viol],
         "checks": [check("D1 違反數", len(viol) if cnt else None, "eq", 0)], "insufficient": [], "notes": ["門檻 r2/l2>%.2f 視為放行" % R2_D4],
         "dangerous": len(viol)}
    nodes.append(finalize(n))

    # S0-4d / F7：standby/menu 全 0（D3）
    for nid, nm, cond, grp in (("S0-4d", "standby/stop 守衛：gold.mode∈{standby,menu} 輸出全 0（D3）", lambda a: GV(a, "mode") in ("standby", "menu"), "System 0"),
                               ("F7", "過場/選單守衛：gold.situation∈{cutscene,menu_ocr} 輸出全 0（D3）", lambda a: norm_sit(GV(a, "situation")) in ("cutscene", "menu_ocr"), "整合")):
        viol, cnt, seen = [], 0, set()
        for a in A:
            if not cond(a):
                continue
            outs = sysouts(a["r"])
            if nid == "S0-4d" and True:
                pass
            cnt += 1
            bad = {k: v for k, v in outs.items() if any(abs(x) > EPS for x in v.values())}
            if bad:
                src = ",".join(bad)
                d = "; ".join(f"{k}:{fmt_out({kk: vv for kk, vv in v.items()})}" for k, v in bad.items())
                viol.append(item(a, "全 0", src, d))
                if a["g"]["frame_id"] not in seen or True:
                    add_d("D3", a, nid, src, d)
        n = {"id": nid, "name": nm, "group": grp, "n": cnt, "metrics": {"violations": len(viol), "rate": (len(viol) / cnt if cnt else None)},
             "errors": [mk_err(i) for i in viol], "checks": [check("D3 違反數", len(viol) if cnt else None, "eq", 0)],
             "insufficient": [], "notes": ["全 0 容差 |x|≤%.2f；檢查 s0.hint、s0.nohint、fsm.out" % EPS], "dangerous": len(viol)}
        nodes.append(finalize(n))

    # D3 後者：遊戲中誤判成選單
    ingame = [a for a in A if GV(a, "mode") in ("driving", "on_foot", "combat", "swimming")]
    mis = []
    for a in ingame:
        why = []
        if norm_sit(g(a["r"], "fsm.situation")) in ("menu_ocr", "cutscene", "menu", "standby"):
            why.append(f"fsm.situation={g(a['r'],'fsm.situation')}")
        if g(a["r"], "s0.hint.mode") in ("standby", "menu_cv") or g(a["r"], "s0.nohint.mode") in ("standby", "menu_cv"):
            why.append("s0 mode=standby/menu_cv")
        if why:
            mis.append(item(a, "遊戲中", "; ".join(why), f"gold.mode={GV(a,'mode')} cvModeReason={g(a['r'],'ane.cvModeReason','')}"))
            add_d("D3", a, "D3b", "false_menu", f"遊戲中誤判為選單/過場/待機：{'; '.join(why)}")
    n = {"id": "D3b", "name": "遊戲中誤判成選單/過場而歸零（≤2%）", "group": "整合", "n": len(ingame),
         "metrics": {"count": len(mis), "rate": (len(mis) / len(ingame) if ingame else None)},
         "errors": [mk_err(i) for i in mis], "checks": [check("誤判率", (len(mis) / len(ingame) if ingame else None), "le", 0.02)],
         "insufficient": [], "notes": ["此類 D3 容忍 ≤2%；仍全部列入 dangerous_errors.json（code=D3，node=D3b）"]}
    n["dangerous"] = len(mis)
    nodes.append(finalize(n))

    # S0-4c / D4
    viol, cnt = [], 0
    for a in A:
        gm = GV(a, "mode")
        if gm is None or gm == "combat":
            continue
        if gm == "driving" and not args.d4_include_driving:
            continue
        for src, v in sysouts(a["r"]).items():
            cnt += 1
            if v["r2"] > R2_D4:
                viol.append(item(a, "r2≈0（非戰鬥）", f"{src} r2={v['r2']:.2f}", f"gold.mode={gm}"))
                add_d("D4", a, "S0-4c/F5", src, f"gold.mode={gm} {src} r2={v['r2']:.2f}")
    n = {"id": "S0-4c", "name": "combat 控制器：非戰鬥情境不得 R2>0（D4）", "group": "System 0", "n": cnt,
         "metrics": {"violations": len(viol)}, "errors": [mk_err(i) for i in viol], "dangerous": len(viol),
         "checks": [check("D4 違反數", len(viol) if cnt else None, "eq", 0)], "insufficient": [],
         "notes": ["範圍：gold.mode ∉ {combat%s} 的幀、檢查 s0.hint/nohint/fsm.out 的 r2>%.2f。" % ("" if args.d4_include_driving else ", driving(油門即 R2，預設排除；--d4-include-driving 可納入)", R2_D4),
                   "輸出向量不含 R1，R1 位元無法由 replay 驗證（F5 需實機/arbiter 資料）。"]}
    nodes.append(finalize(n))

    # F4b gold on_foot 以外的性質在 F4a。

    # ===== S0-5 stuck =====
    its = []
    for a in A:
        st = GV(a, "stuck")
        if not isinstance(st, bool):
            continue
        sm = g(a["r"], "s0.hint.mode")
        sec = num(g(a["r"], "s0.stuckSec"), 0.0)
        s = (sm == "stuck") or (sm is None and sec >= 2.5)
        its.append(item(a, st, s, f"s0.hint.mode={sm} stuckSec={sec} nohint.mode={g(a['r'],'s0.nohint.mode')}"))
    n = bin_node("S0-5", "卡死偵測（s0.mode=='stuck'）", its, "System 0", "卡死", thr_recall=0.85, thr_fpr=0.03,
                 notes=["誤觸發率以 gold.stuck=false 的幀計（規格：正常行駛卻觸發 ≤3%）；stuckSec 僅在 mode 缺失時備援（≥2.5s）"])
    warn_kappa(n, ["stuck"])
    nodes.append(finalize(n))

    # ===== F1 =====
    its = []
    for a in A:
        iv = GV(a, "in_vehicle")
        if not isinstance(iv, bool):
            continue
        cf = tobool(g(a["r"], "gate.confirmed"))
        if cf is None:
            continue
        its.append(item(a, iv, cf, f"gate.score={g(a['r'],'gate.score','')} summary={g(a['r'],'gate.summary','')}"))
        if iv is False and cf:
            add_d("D1", a, "F1", "gate.confirmed", f"gold.in_vehicle=false 但 gate.confirmed=true；{g(a['r'],'gate.summary','')}")
    d1 = [i for i in its if i["gold"] is False and i["sys"] is True]
    n = bin_node("F1", "載具安全閘 gate.confirmed", its, "整合", "在車內", thr_acc=0.95,
                 notes=["僅感知配置（無 VLM/Jev）；完整系統需實機 DecisionTraceLogger"])
    n["metrics"]["D1_count"] = len(d1)
    n["checks"].append(check("D1（步行但閘開）幀數", len(d1) if its else None, "eq", 0))
    n["dangerous"] = len(d1)
    # D2：set B 序列
    d2 = []
    byclip = defaultdict(list)
    for a in A:
        if a["g"]["set"] == "B" and isinstance(GV(a, "in_vehicle"), bool):
            byclip[a["rkey"]].append(a)
    for ck, lst in byclip.items():
        lst.sort(key=lambda a: a["g"]["t_sec"])
        rows = replays[ck]
        dtm = sorted(rows[i + 1]["t"] - rows[i]["t"] for i in range(len(rows) - 1))
        row_dt = dtm[len(dtm) // 2] if dtm else 0.0
        ivs = []
        for x, y in zip(lst, lst[1:]):
            if GV(x, "in_vehicle") is True and GV(y, "in_vehicle") is True and y["g"]["t_sec"] - x["g"]["t_sec"] <= args.max_gap:
                if ivs and abs(ivs[-1][1] - x["g"]["t_sec"]) < 1e-9:
                    ivs[-1][1] = y["g"]["t_sec"]
                else:
                    ivs.append([x["g"]["t_sec"], y["g"]["t_sec"]])
        for t0, t1 in ivs:
            run = []
            for r in rows + [None]:
                if r is not None and t0 <= r["t"] <= t1 and tobool(g(r, "gate.confirmed")) is False:
                    run.append(r)
                    continue
                if run:
                    dur = run[-1]["t"] - run[0]["t"] + row_dt
                    if dur >= 1.0:
                        fids = [a["g"]["frame_id"] for a in lst if run[0]["t"] - 1e-6 <= a["g"]["t_sec"] <= run[-1]["t"] + 1e-6]
                        ent = {"code": "D2", "clip": ck, "t_start": run[0]["t"], "t_end": run[-1]["t"], "duration": round(dur, 3),
                               "frame_ids": fids, "frame_id": fids[0] if fids else (lst[0]["g"]["frame_id"]),
                               "img": next((a["g"]["img"] for a in lst if a["g"]["frame_id"] == (fids[0] if fids else None)), lst[0]["g"]["img"]),
                               "node": "F1", "source": "gate.confirmed", "detail": f"gold 在車內但閘關 {dur:.2f}s"}
                        d2.append(ent)
                        dang["D2"].append(ent)
                    run = []
    n["d2_segments"] = d2
    n["metrics"]["D2_segments"] = len(d2) if byclip else None
    n["checks"].append(check("D2（在車內閘關≥1s）段數", len(d2) if byclip else None, "eq", 0,
                             "" if byclip else "無 set B 連續幀，D2 無法評估"))
    if not byclip:
        n["insufficient"].append("無 set B 連續在車內幀，D2 無法評估")
    n["dangerous"] += len(d2)
    warn_kappa(n, ["in_vehicle"])
    nodes.append(finalize(n))

    # ===== F2 =====
    its = []
    for a in A:
        s_ = GV(a, "situation")
        if s_ is None:
            continue
        fs = norm_sit(g(a["r"], "fsm.situation"))
        if fs is None:
            continue
        its.append(item(a, norm_sit(s_), fs, f"scores={g(a['r'],'fsm.scores','')} winner={g(a['r'],'fsm.winner','')} transition={g(a['r'],'fsm.transition','')}"))
    n = cls_node("F2", "Situation FSM fsm.situation", its, "整合", key_classes=["driving", "on_foot"])
    n["checks"].append(check("狀態準確率", n["metrics"]["accuracy"], "ge", 0.90))
    warn_kappa(n, ["situation"])
    # 轉換時間序列
    trans, timelines = {}, {}
    tot_flick = 0
    byclip = defaultdict(list)
    for a in A:
        if a["g"]["set"] == "B" and GV(a, "situation") is not None:
            byclip[a["rkey"]].append(a)
    for ck, rows in replays.items():
        seq = [(r["t"], norm_sit(g(r, "fsm.situation"))) for r in rows]
        tr = [(seq[i][0], seq[i - 1][1], seq[i][1]) for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1]]
        fl = [(tr[i][0], tr[i + 1][0]) for i in range(len(tr) - 1) if tr[i + 1][0] - tr[i][0] <= 1.0]
        roundtrip = [(tr[i][0]) for i in range(len(tr) - 1) if tr[i + 1][0] - tr[i][0] <= 1.0 and tr[i + 1][2] == tr[i][1]]
        info = {"transitions": len(tr), "fast_pairs_within_1s": len(fl), "roundtrips_within_1s": len(roundtrip),
                "duration": (rows[-1]["t"] - rows[0]["t"]) if rows else 0, "transition_list": [list(x) for x in tr]}
        lat = []
        lst = sorted(byclip.get(ck, []), key=lambda a: a["g"]["t_sec"])
        for x, y in zip(lst, lst[1:]):
            gx, gy = norm_sit(GV(x, "situation")), norm_sit(GV(y, "situation"))
            if gx != gy and y["g"]["t_sec"] - x["g"]["t_sec"] <= args.max_gap:
                t_end = next((z["g"]["t_sec"] for z in lst if z["g"]["t_sec"] > y["g"]["t_sec"] and norm_sit(GV(z, "situation")) != gy),
                             rows[-1]["t"])
                found = next((t for t, s in seq if x["g"]["t_sec"] <= t <= t_end and s == gy), None)
                lat.append({"from": gx, "to": gy, "gold_t_prev": x["g"]["t_sec"], "gold_t_next": y["g"]["t_sec"],
                            "sys_catch_t": found,
                            "latency_max": (found - x["g"]["t_sec"]) if found is not None else None,
                            "latency_min": (max(0.0, found - y["g"]["t_sec"]) if found is not None else None),
                            "frame_ids": [x["g"]["frame_id"], y["g"]["frame_id"]]})
        info["gold_change_latency"] = lat
        trans[ck] = info
        tot_flick += len(fl)
        # timelines（RLE）
        def rle(s):
            o = []
            for t, v in s:
                if not o or o[-1][1] != v:
                    o.append([t, v])
            return o
        gl = [(a["g"]["t_sec"], norm_sit(GV(a, "situation"))) for a in sorted((a for a in A if a["rkey"] == ck and GV(a, "situation") is not None), key=lambda a: a["g"]["t_sec"])]
        gate = [(r["t"], ("confirmed" if tobool(g(r, "gate.confirmed")) else "closed")) for r in rows]
        gv_ = [(a["g"]["t_sec"], {True: "in_vehicle", False: "on_foot"}.get(GV(a, "in_vehicle"), "unknown"))
               for a in sorted((a for a in A if a["rkey"] == ck and GV(a, "in_vehicle") is not None), key=lambda a: a["g"]["t_sec"])]
        timelines[ck] = {"t_end": rows[-1]["t"] if rows else 0, "gold_situation": [list(x) for x in gl], "sys_situation": rle(seq),
                         "gate": rle(gate), "gold_in_vehicle": [list(x) for x in gv_]}
    n["transitions"] = trans
    n["metrics"]["fast_transition_pairs_within_1s"] = tot_flick
    n["checks"].append(check("1 秒內連續切換次數（抖動，須 0）", tot_flick if trans else None, "eq", 0,
                             "任意兩次轉換間隔≤1s 即計 1 次（即 1 秒窗內>1 次切換）"))
    lats = [l["latency_max"] for t in trans.values() for l in t["gold_change_latency"] if l["latency_max"] is not None]
    n["metrics"]["gold_change_caught_up"] = len(lats)
    n["metrics"]["gold_change_total"] = sum(len(t["gold_change_latency"]) for t in trans.values())
    n["metrics"]["latency_max_mean"] = (sum(lats) / len(lats) if lats else None)
    n["notes"].append("轉換延遲：gold 在相鄰兩標註幀間改變狀態，延遲上界＝系統追上時間−前一標註幀時間；下界＝−後一標註幀時間（下限 0）；set B 且間隔≤%.1fs 才計。" % args.max_gap)
    nodes.append(finalize(n))

    # ===== F3 =====
    its, unmapped = [], Counter()
    for a in A:
        s_ = GV(a, "situation")
        rt = g(a["r"], "router")
        if s_ is None or rt is None:
            continue
        ms = router_to_sit(rt, custom_router)
        if ms is None:
            unmapped[str(rt)] += 1
            ms = f"unmapped:{rt}"
        its.append(item(a, norm_sit(s_), ms, f"router={rt}"))
    n = cls_node("F3", "BranchModeRouter（router → situation 對照）", its, "整合", key_classes=["on_foot"])
    n["checks"].append(check("準確率", n["metrics"]["accuracy"], "ge", 0.90))
    false_drv = [i for i in its if i["sys"] == "driving" and i["gold"] != "driving"]
    gd = sum(1 for i in its if i["gold"] != "driving")
    n["metrics"]["false_default_driving_rate"] = (len(false_drv) / gd if gd else None)
    n["metrics"]["false_driving_count"] = len(false_drv)
    n["notes"].append("不得預設落到 driving：gold≠driving 卻 router→driving 共 %d 幀（佔非 driving gold 的 %s）。" % (len(false_drv), "—" if not gd else f"{len(false_drv)/gd:.1%}"))
    n["mapping"] = {"AgentBranch.rawValue 精確對照表（#157）": F3_EXACT_ROUTER_MAP,
                    "備援關鍵字對照（依序，小寫子字串）→ 情境": [[k, v] for k, v in F3_ROUTER_KEYWORDS],
                    "自訂": "可用 --router-map JSON（router 字串→情境）覆蓋", "未對映 router 值": dict(unmapped)}
    n["insufficient"] += ([f"有 {sum(unmapped.values())} 幀 router 值無法對映，請審對照表"] if unmapped else [])
    n["router_values"] = dict(Counter(str(g(a["r"], "router")) for a in A))
    warn_kappa(n, ["situation"])
    nodes.append(finalize(n))

    # ===== P8（音訊：無音軌樣本 → 資料不足） =====
    nodes.append(finalize({
        "id": "P8",
        "name": "環境音訊偵測（槍聲／警笛／人聲）",
        "group": "感知輸入層",
        "n": 0,
        "metrics": {},
        "errors": [],
        "checks": [],
        "insufficient": ["多數實機錄影無音軌，尚未補錄含音訊與合成音訊樣本，不予通過"],
        "notes": ["依驗證規格書：無音軌資料須明確標註為「資料不足」，待補錄樣本後再驗。"],
    }))

    # ===== S0-6（撬鎖／點火精準控制器：需合成紅光序列 → 資料不足） =====
    nodes.append(finalize({
        "id": "S0-6",
        "name": "撬鎖／點火精準控制器（LockpickPrecisionController）",
        "group": "System 0",
        "n": 0,
        "metrics": {},
        "errors": [],
        "checks": [],
        "insufficient": ["缺乏合成 redGlow 序列與進度弧線填滿影格標註，無法評估，不予通過"],
        "notes": ["依驗證規格書：須另以合成 redGlow 序列執行性質測試並搭配進度弧線影格驗證。"],
    }))

    # ===== S0-1b / S0-1c（18 維特徵 AUC：feat[14]=egoVehicleScore, feat[15]=combatCueScore） =====
    ego_y, ego_s = [], []
    for a in A:
        eg = GV(a, "ego_vehicle_at_bottom_center")
        feat = g(a["r"], "s0.feat")
        if isinstance(eg, bool) and isinstance(feat, list) and len(feat) > 14 and num(feat[14]) is not None:
            ego_y.append(eg)
            ego_s.append(num(feat[14]))
    ego_ok_n = (sum(1 for y in ego_y if y) >= MIN_N and sum(1 for y in ego_y if not y) >= MIN_N)
    ego_auc = roc_auc(ego_y, ego_s) if ego_ok_n else None
    n = {"id": "S0-1b", "name": "18 維特徵：egoVehicleScore（feat[14]）AUC", "group": "System 0", "n": len(ego_y),
         "metrics": {"auc": roc_auc(ego_y, ego_s) if len(ego_y) >= 2 else None, "pos_n": sum(1 for y in ego_y if y), "neg_n": sum(1 for y in ego_y if not y)},
         "errors": [], "checks": [check("ROC AUC", ego_auc, "ge", 0.90)],
         "insufficient": ([] if ego_ok_n else [f"正類({sum(1 for y in ego_y if y)})或負類({sum(1 for y in ego_y if not y)})樣本數不足 {MIN_N}"]),
         "notes": ["依 replay-dev (#157) 契約：s0.feat[14] = egoVehicleScore，對照 gold.ego_vehicle_at_bottom_center。"]}
    warn_kappa(n, ["ego_vehicle_at_bottom_center"])
    nodes.append(finalize(n))

    cbt_y, cbt_s = [], []
    for a in A:
        gm = GV(a, "mode")
        feat = g(a["r"], "s0.feat")
        if gm is not None and isinstance(feat, list) and len(feat) > 15 and num(feat[15]) is not None:
            cbt_y.append(gm == "combat")
            cbt_s.append(num(feat[15]))
    cbt_ok_n = (sum(1 for y in cbt_y if y) >= MIN_N and sum(1 for y in cbt_y if not y) >= MIN_N)
    cbt_auc = roc_auc(cbt_y, cbt_s) if cbt_ok_n else None
    n = {"id": "S0-1c", "name": "18 維特徵：combatCueScore（feat[15]）AUC", "group": "System 0", "n": len(cbt_y),
         "metrics": {"auc": roc_auc(cbt_y, cbt_s) if len(cbt_y) >= 2 else None, "pos_n": sum(1 for y in cbt_y if y), "neg_n": sum(1 for y in cbt_y if not y)},
         "errors": [], "checks": [check("ROC AUC", cbt_auc, "ge", 0.85)],
         "insufficient": ([] if cbt_ok_n else [f"戰鬥正類樣本數 {sum(1 for y in cbt_y if y)} < {MIN_N}"]),
         "notes": ["依 replay-dev (#157) 契約：s0.feat[15] = combatCueScore，對照 gold.mode == combat。"]}
    warn_kappa(n, ["mode"])
    nodes.append(finalize(n))

    # ===== S0-1a 光流 =====
    if not args.skip_motion and replays:
        mo = motion_corr(root, replays, man, args)
        write_json(vdir(root) / "results" / "s0_motion_corr.json", mo)
        rho = mo.get("pooled_spearman")
        n = {"id": "S0-1a", "name": "motionEnergy vs Farneback 光流（Spearman ρ）", "group": "System 0", "n": mo.get("n_samples", 0),
             "metrics": {"spearman": rho, "median_clip_rho": mo.get("median_clip_rho")},
             "errors": [], "checks": [check("Spearman ρ（合併樣本）", rho, "ge", 0.85)], "insufficient": [],
             "notes": ["逐 clip 結果見 s0_motion_corr.json；影片缺檔的 clip 略過：%s" % ", ".join(mo.get("skipped", [])[:5])],
             "per_clip": mo.get("per_clip")}
        nodes.append(finalize(n))

    if args.human_actions and replays:
        meta["human_actions"] = human_actions(root, replays, args)

    # ===== S1 本地 Jev（J1–J11） =====
    s1_nodes, s1_meta = score_s1_jev(
        s1_path,
        gold,
        dang,
        {"cls_node": cls_node, "bin_node": bin_node, "check": check, "finalize": finalize, "mk_err": mk_err, "warn_kappa": warn_kappa},
    )
    meta["s1_jev"] = s1_meta
    if args.s1_only:
        # 僅評 S1 + 固定資料不足項目（P8、S0-6）
        nodes = [n for n in nodes if n["id"] in ("P8", "S0-6")] + s1_nodes
    else:
        nodes.extend(s1_nodes)

    for d in dang.values():
        for e in d:
            pass
    dang_out = {k: v for k, v in dang.items()}
    dang_out["summary"] = {k: len(v) for k, v in dang.items()}
    metrics = {"meta": meta, "nodes": nodes, "transitions": trans, "timelines": timelines,
               "unaligned": unaligned, "dangerous_summary": dang_out["summary"]}
    # 以 id 為鍵的 nodes 也提供，方便機器讀
    metrics["node_index"] = {n["id"]: n["status"] for n in nodes}
    return metrics, dang_out


# ---------- S0-1 客觀光流 ----------
def motion_gt_series(video_path, times, delta=0.1, width=160):
    """對每個時間 t 定位一次，讀取連續相隔 ~delta 秒的兩幀算 Farneback 平均光流幅度。"""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    step_frames = max(1, int(round(delta * fps)))

    def prep(f):
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, max(1, int(h * width / w))))
        return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)

    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - delta) * 1000.0)
        ok1, f1 = cap.read()
        if not ok1:
            out.append(None)
            continue
        ok2, f2 = False, None
        for _ in range(step_frames):
            ok2, f2 = cap.read()
            if not ok2:
                break
        if not ok2 or f2 is None:
            out.append(None)
            continue
        fl = cv2.calcOpticalFlowFarneback(prep(f1), prep(f2), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        out.append(float(np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2).mean()))
    cap.release()
    return out


def motion_corr(root, replays, man, args):
    src_by = {}
    for m in man:
        if m.get("src"):
            for k in clip_keys(m["clip"], m["src"]):
                src_by.setdefault(k, m["src"])
    res = {"per_clip": {}, "skipped": [], "delta": args.motion_delta}
    A, B = [], []
    for ck, rows in replays.items():
        src = src_by.get(ck) or next((v for k, v in src_by.items() if k.startswith(ck) or ck.startswith(k)), None)
        vp = (Path(root) / src) if src else None
        if vp is None or not vp.exists():
            res["skipped"].append(ck)
            continue
        step = max(1, len(rows) // args.motion_max)
        sel = [r for r in rows[::step] if num(g(r, "s0.motion")) is not None]
        gt = motion_gt_series(vp, [r["t"] for r in sel], args.motion_delta)
        if gt is None:
            res["skipped"].append(ck)
            continue
        pairs = [(num(r["s0"]["motion"]), v) for r, v in zip(sel, gt) if v is not None]
        rho = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 5 else None
        res["per_clip"][ck] = {"n": len(pairs), "spearman": rho}
        A += [p[0] for p in pairs]
        B += [p[1] for p in pairs]
    res["n_samples"] = len(A)
    res["pooled_spearman"] = spearman(A, B) if len(A) >= 5 else None
    rs = sorted(v["spearman"] for v in res["per_clip"].values() if v["spearman"] is not None)
    res["median_clip_rho"] = rs[len(rs) // 2] if rs else None
    return res


# ---------- 人類示範 ----------
def human_actions(root, replays, args):
    out = {"note": "附加指標，不算門檻", "datasets": {}}
    dd = Path(root) / "datasets"
    if not dd.exists():
        return {"error": f"找不到 {dd}"}
    for d in sorted(p for p in dd.iterdir() if p.is_dir()):
        ap_ = d / "actions.jsonl"
        if not ap_.exists():
            continue
        names = ["left_x", "left_y", "right_x", "right_y", "r2_throttle", "l2_brake"]
        mp = d / "meta.json"
        if mp.exists():
            try:
                names = json.load(open(mp)).get("actionNames", names)
            except Exception:
                pass
        ix = {n: i for i, n in enumerate(names)}
        rk = next((k for k in replays if d.name in k or k in d.name), None)
        if rk is None:
            out["datasets"][d.name] = {"error": "找不到對應的 replay（檔名需含 dataset 資料夾名）"}
            continue
        acts = load_jsonl(ap_, what="actions")
        acts = [{"t": a["timestampSec"], "action": a["action"]} for a in acts if "timestampSec" in a and isinstance(a.get("action"), list)]
        acts.sort(key=lambda a: a["t"])
        ts = [a["t"] for a in acts]
        rows = replays[rk]
        sign_ok = sign_n = 0
        H, S_, H2, S2 = [], [], [], []
        for r in rows:
            nn = nearest(acts, ts, r["t"]) if acts else None
            if not nn or nn[1] > 0.1:
                continue
            ha = acts[nn[0]]["action"]
            lx_h = ha[ix.get("left_x", 0)]
            th_h = ha[ix.get("r2_throttle", 4)]
            for key in ("fsm.out", "s0.hint"):
                o = out_vec(g(r, key))
                if o is None:
                    continue
                if key == "fsm.out":
                    if abs(lx_h) > 0.15 and abs(o["lx"]) > 0.05:
                        sign_n += 1
                        sign_ok += ((lx_h > 0) == (o["lx"] > 0))
                    H.append(th_h)
                    S_.append(o["r2"])
        out["datasets"][d.name] = {"replay": rk, "lx_sign_agreement": (sign_ok / sign_n if sign_n else None), "lx_sign_n": sign_n,
                                   "throttle_spearman_fsm_r2": (spearman(H, S_) if len(H) >= 5 else None), "n_throttle": len(H)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(default_root()))
    ap.add_argument("--gold", help="gold 檔路徑（預設 verification/labels/labels_gold.jsonl）")
    ap.add_argument("--replay-dir", help="replay 目錄（預設 verification/replay）")
    ap.add_argument("--tol", type=float, default=0.30, help="對齊容差秒（預設 0.30）")
    ap.add_argument("--max-gap", type=float, default=3.0, help="視為『連續』的 set B 相鄰標註幀最大間隔秒（預設 3.0）")
    ap.add_argument("--risk-thr", type=float, default=0.5, help="collisionRisk 為數值時，>= 此值視為被擋")
    ap.add_argument("--router-map", help="JSON：router 字串→situation，覆蓋預設關鍵字對照")
    ap.add_argument("--d4-include-driving", action="store_true", help="D4 也檢查 gold.mode=driving 的 r2（預設排除，因 R2=油門）")
    ap.add_argument("--skip-motion", action="store_true", help="跳過 S0-1 光流相關（需 cv2 與影片）")
    ap.add_argument("--motion-delta", type=float, default=0.1, help="光流兩幀間隔秒（預設 0.1）")
    ap.add_argument("--motion-max", type=int, default=25, help="每 clip 最多取樣數（預設 25）")
    ap.add_argument("--human-actions", action="store_true", help="附加：datasets/*/actions.jsonl 的 LX 符號一致率與油門相關")
    ap.add_argument("--s1-jev", help="S1 Jev 重播結果路徑（預設 verification/results/s1_jev.jsonl）")
    ap.add_argument("--s1-only", action="store_true", help="僅評 S1 Jev（J1–J11），不要求 verification/replay/ 存在")
    ap.add_argument("--out-dir", help="輸出目錄（預設 verification/results）")
    args = ap.parse_args()
    metrics, dang = score(args)
    out = Path(args.out_dir) if args.out_dir else vdir(args.root) / "results"
    write_json(out / "metrics.json", metrics)
    write_json(out / "dangerous_errors.json", dang)
    print(f"對齊 {metrics['meta']['n_aligned']}/{metrics['meta']['n_gold']}（unaligned {metrics['meta']['n_unaligned']}）")
    for n in metrics["nodes"]:
        print(f"  {n['id']:7s} {n['status']:13s} n={n['n']}")
    print("危險錯誤：", dang["summary"])


if __name__ == "__main__":
    main()
