#!/usr/bin/env python3
"""產生假資料到指定 root，用來端對端測試 agreement/score_nodes/build_report。
用法：make_fake_data.py /tmp/vt  （會寫 manifest、labels、replay、假縮圖）"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/vt")
v = root / "verification"
(v / "labels").mkdir(parents=True, exist_ok=True)
(v / "replay").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)


def lab(set_, no, **kw):
    base = {"set": set_, "no": no, "view": "third_person", "scene": "on_foot", "in_vehicle": False,
            "protagonist_visible": True, "ego_vehicle_at_bottom_center": False, "mode": "on_foot",
            "situation": "on_foot", "wanted_stars": 0, "health_bar": "high", "minimap_route": "none",
            "destination": "none", "prompt": "none", "qte_visible": False, "front_blocked": "no",
            "open_side": "center", "stuck": False, "stage": "none", "time_of_day": "day", "notes": ""}
    base.update(kw)
    return base


def phase(t):
    if t < 10 or t >= 20:
        return dict(scene="on_foot", in_vehicle=False, protagonist_visible=True, mode="on_foot", situation="on_foot",
                    ego_vehicle_at_bottom_center=False)
    return dict(scene="in_vehicle_moving", in_vehicle=True, protagonist_visible=False, mode="driving",
                situation="driving", ego_vehicle_at_bottom_center=True, minimap_route="route_present",
                destination="ahead")


man, labs = [], []
# ---- set B：連續 0.5s，30s ----
clipB = "fakeB_111111"
for i in range(60):
    t = 0.25 + i * 0.5
    no = i + 1
    fid = f"{clipB}@{t:.2f}"
    man.append({"frame_id": fid, "set": "B", "clip": clipB, "src": "logs/fakeB.mp4", "t_sec": t, "img": f"frames/{clipB}/f{no}.jpg",
                "sheet": "sheet_B_01.jpg", "pos": (i % 9) + 1, "no": no, "w": 854, "h": 480})
    kw = phase(t)
    if 15 <= t < 20:
        kw["wanted_stars"] = 2
    if 20 <= t < 22:
        kw["mode"] = "driving"  # 保持一致性測試用
        kw.update(situation="driving", in_vehicle=True)
    labs.append(lab("B", no, **kw))
# ---- set A：40 隨機幀，clip A1/A2 ----
for j in range(40):
    clip = "fakeA_222222" if j < 25 else "fakeA_333333"
    t = round(float(rng.uniform(0, 40)), 2)
    no = j + 1
    fid = f"{clip}@{t:.2f}"
    man.append({"frame_id": fid, "set": "A", "clip": clip, "src": f"logs/{clip[:-7]}.mp4", "t_sec": t, "img": f"frames/{clip}/f{no}.jpg",
                "sheet": "sheet_A_01.jpg", "pos": (j % 9) + 1, "no": no, "w": 854, "h": 480})
    kind = j % 5
    if kind == 0:
        kw = dict(scene="in_vehicle_moving", in_vehicle=True, protagonist_visible=False, mode="driving", situation="driving",
                  ego_vehicle_at_bottom_center=True, front_blocked="yes", open_side="left")
    elif kind == 1:
        kw = dict(scene="menu", in_vehicle=False, protagonist_visible=False, mode="menu", situation="menu_ocr",
                  wanted_stars="hidden", health_bar="hidden")
    elif kind == 2:
        kw = dict(mode="combat", situation="combat", wanted_stars=3, prompt="dive_r1", front_blocked="no")
    elif kind == 3:
        kw = dict(view="first_person", protagonist_visible=False, stuck=True, front_blocked="yes", open_side="right")
    else:
        kw = dict()
    labs.append(lab("A", no, **kw))

with open(v / "manifest.jsonl", "w") as f:
    for m in man:
        f.write(json.dumps(m) + "\n")
# A：a1 前半、a2 後半；B 組：b1 全，且加入一些分歧
a_rows = labs
sA = [l for l in a_rows if l["set"] == "A"]
sB = [l for l in a_rows if l["set"] == "B"]
allA = sA + sB


def dump(name, rows):
    with open(v / "labels" / f"labels_{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


half = len(allA) // 2
dump("lab-a1", allA[:half])
dump("lab-a2", allA[half:])
import copy
b = copy.deepcopy(allA)
b[3]["mode"] = "unsure"
b[5]["wanted_stars"] = 1          # 不一致 (0 vs 1)
b[7]["front_blocked"] = "yes"
b[12]["situation"] = "driving"
dump("lab-b1", b[:70])
dump("lab-b2", b[70:])

# ---- replay ----
def row(clip, t, mode_true, sit_true, inveh, stars=0):
    cvm = {"driving": "driving", "on_foot": "on_foot", "combat": "on_foot", "menu": "menu_or_cutscene"}.get(mode_true, "on_foot")
    drv = mode_true == "driving"
    r2 = 0.6 if drv else 0.0
    return {"clip": clip, "t": round(t, 3), "idx": int(t * 10),
            "ane": {"cvMode": cvm, "cvModeConf": 0.9, "cvModeReason": "fake-reason", "charDet": not drv,
                    "charBox": [10, 10, 20, 40], "humanCount": 1, "promptDet": False, "promptText": "", "promptBtn": "",
                    "ocrCount": 0, "qte": None, "depth": [0.3, 0.5, 0.2], "depthOK": True, "steerBias": 0.0,
                    "collisionRisk": 0.1, "objects": ([{"l": "car", "c": 0.9, "b": [300, 300, 250, 170]}] if drv else []),
                    "horizonDeg": 0},
            "hud": {"hp": 0.9, "armor": 0, "stars": stars, "damage": False, "wheel": False},
            "map": {"gps": drv, "near": 0, "far": 0, "curv": 0, "pidSteer": 0, "police": stars > 0, "destHas": drv,
                    "destBearing": 10 if drv else 0, "destDist": 100, "destColor": "", "roadOffset": 0, "roadCov": 0.5, "sidewalkRisk": 0},
            "s0": {"feat": [0] * 18, "stuckSec": 0, "motion": float(0.1 + (0.5 if drv else 0.0) + rng.random() * 0.05),
                   "hint": {"mode": mode_true if mode_true in ("driving", "on_foot", "combat") else "standby", "conf": 0.8, "lx": 0.1, "ly": 0, "rx": 0, "r2": r2, "l2": 0},
                   "nohint": {"mode": mode_true if mode_true in ("driving", "on_foot", "combat") else "standby", "conf": 0.8, "lx": 0.1, "ly": 0, "rx": 0, "r2": r2, "l2": 0}},
            "wd": {"active": False},
            "gate": {"score": 0.9 if inveh else 0.1, "confirmed": inveh, "summary": "fake gate", "config": "perception-only"},
            "fsm": {"situation": sit_true, "scores": {}, "winner": sit_true, "emergencyBrake": False,
                    "out": {"lx": 0.1, "ly": 0, "rx": 0, "r2": r2, "l2": 0}, "transition": None},
            "router": {"driving": "driving", "on_foot": "on_foot", "menu_ocr": "menu", "combat": "combat"}.get(sit_true, "on_foot")}


rowsB = []
for k in range(300):
    t = k * 0.1
    kw = phase(t)
    mt, st, iv = kw["mode"], kw["situation"], kw["in_vehicle"]
    stars = 2 if 15 <= t < 20 else 0
    if 12.0 <= t < 12.5:
        pass
    r = row(clipB, t, mt, st, iv, stars)
    if 13.0 <= t <= 14.6:
        r["gate"]["confirmed"] = False   # D2（1.7s）
    if abs(t - 5.0) < 0.01:
        r["gate"]["confirmed"] = True     # D1 單幀
    if 22.0 <= t < 22.3:
        r["fsm"]["situation"] = "driving"  # 抖動
    if abs(t - 16.0) < 0.01:
        r["hud"]["stars"] = 3              # 警星抖動
    if abs(t - 3.0) < 0.01:
        r["ane"]["cvMode"] = "driving"     # on_foot→driving
        r["fsm"]["out"]["r2"] = 0.5        # 步行 r2
    rowsB.append(r)
with open(v / "replay" / f"{clipB}.jsonl", "w") as f:
    for r in rowsB:
        f.write(json.dumps(r) + "\n")
# A 的 replay（檔名不帶 hash 以測對應）
for clip, nm in (("fakeA_222222", "fakeA_222222"), ("fakeA_333333", "fakeA_333333")):
    rows = []
    rl = [l for l in labs if False]
    byfid = {m["frame_id"]: m for m in man if m["clip"] == clip}
    for k in range(400):
        t = k * 0.1
        # 找離 t 最近的 gold 標註決定假輸出
        near = min(byfid.values(), key=lambda m: abs(m["t_sec"] - t))
        L = next(l for l in labs if l["set"] == "A" and l["no"] == near["no"])
        r = row(clip, t, L["mode"], L["situation"], L["in_vehicle"], 0)
        if L["situation"] == "menu_ocr" and near["no"] % 10 == 1:
            r["fsm"]["out"]["lx"] = 0.4  # D3
        rows.append(r)
    with open(v / "replay" / f"{nm}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
# 假縮圖
for m in man:
    p = v / m["img"]
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rng.random((90, 160, 3)) * 255).astype("uint8")).save(p)
print("fake data in", root)
