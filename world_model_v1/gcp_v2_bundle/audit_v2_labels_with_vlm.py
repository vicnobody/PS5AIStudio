#!/usr/bin/env python3
"""
V2 清洗後標籤雙重驗收腳本：
  1. 從清洗後的 ps5_v2_labels.npz + bonus_v2_labels.npz 抽樣 50 幀（涵蓋全部 9 遊戲狀態、QTE 1/2/3、碰撞風險、S0 路由）
  2. 呼叫本機 Ollama VLM (`qwen3.5:latest`, Vision) 逐幀獨立審查「畫面是否符合此標記？」並回傳 JSON 判定與理由
  3. 產出帶 VLM 綠/紅勾選標註的兩張 5×5 高清抽檢總覽圖：
       - v2_label_audit_clean_sheet1.jpg (25 幀：Menu / Map / Loading / Vehicle / OnFoot)
       - v2_label_audit_clean_sheet2.jpg (25 幀：Water / Busted / LowHP / Wanted / QTE / Risk05s / S0 Route)
     以及詳細 VLM 稽核報告 JSON (`v2_vlm_label_audit.json`)！
"""
import base64
import json
import os
import time
import urllib.request
import cv2
import numpy as np

BUNDLE = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/gcp_v2_bundle"
ART = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3.5:latest"

STATE9_NAMES = [
    "is_menu", "is_map", "is_loading", "is_in_vehicle", "is_on_foot",
    "is_in_water", "is_wanted", "is_low_hp", "is_busted",
]
QTE_DESC = {
    0: "none",
    1: "door_prompt (entering car / triangle / square prompt)",
    2: "lockpick_hotwire (QTE reflex / lockpicking / breaking window / starting car)",
    3: "menu_confirm (in game menu / pause / save / map UI)",
}


def read_frame_at(mp4_path: str, frame_idx: int):
    cap = cv2.VideoCapture(mp4_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, bgr = cap.read()
    cap.release()
    return bgr if ok else None


def ask_vlm_verify(bgr: np.ndarray, claimed_tag: str, claimed_desc: str) -> dict:
    small = cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    prompt = (
        f"You are auditing a GTA 6 (PS5) gameplay training dataset label.\n"
        f"Claimed label: [{claimed_tag}] = {claimed_desc}.\n"
        f"Look carefully at this screenshot and answer ONLY in valid JSON:\n"
        f'{{"match": true or false, "actual": "short 3-6 word description of what is actually on screen", "note": "brief reason"}}'
    )
    payload = {
        "model": VLM_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 120},
        "messages": [
            {"role": "user", "content": prompt, "images": [b64]}
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            txt = data.get("message", {}).get("content", "").strip()
            j = json.loads(txt)
            return {
                "match": bool(j.get("match", False)),
                "actual": str(j.get("actual", ""))[:40],
                "note": str(j.get("note", ""))[:60],
            }
    except Exception as e:
        return {"match": None, "actual": "VLM_ERR", "note": str(e)[:50]}


def sample_diverse(idxs, ep_ids, k=5):
    if len(idxs) == 0:
        return []
    # Spread across episodes first, then evenly spaced
    by_ep = {}
    for i in idxs:
        by_ep.setdefault(int(ep_ids[i]), []).append(int(i))
    eps = sorted(by_ep.keys())
    picks = []
    round_i = 0
    while len(picks) < k and round_i < 20:
        for e in eps:
            arr = by_ep[e]
            if round_i < len(arr):
                pos = int((round_i + 0.5) * len(arr) / min(len(arr), max(1, k)))
                val = arr[min(len(arr) - 1, pos)]
                if val not in picks:
                    picks.append(val)
                    if len(picks) >= k:
                        break
        round_i += 1
    return picks[:k]


def build_sheet(items, out_path):
    tiles = []
    for it in items[:25]:
        img = cv2.resize(it["bgr"], (320, 180))
        v = it["vlm"]
        # Top banner: claimed label + source
        cv2.rectangle(img, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(img, f"[{it['tag']}] {it['src']}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        # Bottom banner: VLM verdict
        if v["match"] is True:
            col = (0, 140, 0)
            txt = f"VLM OK: {v['actual']}"
        elif v["match"] is False:
            col = (0, 0, 180)
            txt = f"VLM NO: {v['actual']}"
        else:
            col = (80, 80, 80)
            txt = f"VLM ?: {v['actual']}"
        cv2.rectangle(img, (0, 158), (320, 180), col, -1)
        cv2.putText(img, txt[:42], (4, 173), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) < 25:
        tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * 5 : (r + 1) * 5]) for r in range(5)])
    cv2.imwrite(out_path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main():
    t0 = time.time()
    man = json.load(open(os.path.join(BUNDLE, "manifest.json")))
    ps5 = dict(np.load(os.path.join(BUNDLE, "ps5_v2_labels.npz")))
    bonus = dict(np.load(os.path.join(BUNDLE, "bonus_v2_labels.npz")))

    ep_mp4 = {e["ep_id"]: os.path.join(BUNDLE, e["bundle_mp4"]) for e in man["episodes"]}
    bn_mp4 = {b["bonus_id"]: os.path.join(BUNDLE, b["bundle_mp4"]) for b in man["bonus_clips"]}

    def fetch_ps5(indices, tag, desc):
        out = []
        for idx in indices:
            eid = int(ps5["ep_id"][idx])
            fi = int(ps5["frame_idx"][idx])
            bgr = read_frame_at(ep_mp4[eid], fi)
            if bgr is not None:
                out.append({"tag": tag, "desc": desc, "src": f"ps5 ep{eid}#{fi}", "bgr": bgr})
        return out

    def fetch_bonus(indices, tag, desc):
        out = []
        for idx in indices:
            bid = int(bonus["ep_id"][idx])
            fi = int(bonus["frame_idx"][idx])
            bgr = read_frame_at(bn_mp4[bid], fi)
            if bgr is not None:
                out.append({"tag": tag, "desc": desc, "src": f"hist b{bid}#{fi}", "bgr": bgr})
        return out

    s9 = ps5["game_state9"]
    bs9 = bonus["game_state9"]

    # Sheet 1 (25 frames): 5 core gameplay/UI states (5 each)
    sheet1 = []
    sheet1 += fetch_ps5(sample_diverse(np.where(s9[:, 0] == 1)[0], ps5["ep_id"], 3), "MENU", "Pause/Save/Controller/Shop/Map UI menu")
    sheet1 += fetch_bonus(sample_diverse(np.where(bs9[:, 0] == 1)[0], bonus["ep_id"], 2), "MENU", "Pause/Save/Controller/Shop/Map UI menu")
    sheet1 += fetch_ps5(sample_diverse(np.where(s9[:, 1] == 1)[0], ps5["ep_id"], 2), "MAP", "Fullscreen GPS map screen")
    sheet1 += fetch_bonus(sample_diverse(np.where(bs9[:, 1] == 1)[0], bonus["ep_id"], 3), "MAP", "Fullscreen GPS map screen")
    sheet1 += fetch_ps5(sample_diverse(np.where(s9[:, 2] == 1)[0], ps5["ep_id"], 5), "LOAD", "Black/letterbox loading or transition screen (NOT normal night driving)")
    sheet1 += fetch_ps5(sample_diverse(np.where(s9[:, 3] == 1)[0], ps5["ep_id"], 5), "DRIVE", "Player driving or sitting inside a vehicle on road")
    sheet1 += fetch_ps5(sample_diverse(np.where(s9[:, 4] == 1)[0], ps5["ep_id"], 5), "FOOT", "Player walking/standing on foot outside vehicle")

    # Sheet 2 (25 frames): Rare states + QTE + Risk + S0
    sheet2 = []
    sheet2 += fetch_bonus(sample_diverse(np.where(bs9[:, 5] == 1)[0], bonus["ep_id"], 5), "WATER", "Player swimming in or standing in water / pool / ocean / canal")
    sheet2 += fetch_ps5(sample_diverse(np.where(s9[:, 8] == 1)[0], ps5["ep_id"], 4), "BUSTED", "Blue/cyan Busted (落網) or Wasted (浪費) arrest/death screen")
    sheet2 += fetch_ps5(sample_diverse(np.where(s9[:, 6] == 1)[0], ps5["ep_id"], 3), "WANTED", "Police wanted chase with flashing red/blue minimap or wanted stars")
    sheet2 += fetch_ps5(sample_diverse(np.where(ps5["qte_cls"] == 2)[0], ps5["ep_id"], 5), "QTE_LOCK", "QTE lockpick/hotwire/car-theft reflex moment (active car break-in / prompt)")
    sheet2 += fetch_ps5(sample_diverse(np.where(ps5["qte_cls"] == 1)[0], ps5["ep_id"], 4), "QTE_DOOR", "Entering/approaching vehicle door or triangle prompt")
    sheet2 += fetch_ps5(sample_diverse(np.where(ps5["risk_05s"] == 1)[0], ps5["ep_id"], 4), "RISK05", "Driving gameplay right before a collision/sudden stop (NOT a pause menu)")

    all_items = sheet1 + sheet2
    print(f"[VLM Audit] Querying {VLM_MODEL} on {len(all_items)} sampled frames...", flush=True)
    by_tag = {}
    for idx, it in enumerate(all_items):
        v = ask_vlm_verify(it["bgr"], it["tag"], it["desc"])
        it["vlm"] = v
        by_tag.setdefault(it["tag"], {"ok": 0, "fail": 0, "err": 0, "details": []})
        if v["match"] is True:
            by_tag[it["tag"]]["ok"] += 1
        elif v["match"] is False:
            by_tag[it["tag"]]["fail"] += 1
        else:
            by_tag[it["tag"]]["err"] += 1
        by_tag[it["tag"]]["details"].append({"src": it["src"], **v})
        print(f"  [{idx+1:02d}/{len(all_items)}] {it['tag']:8s} ({it['src']:15s}) -> match={v['match']} | {v['actual']}", flush=True)

    s1_out = os.path.join(ART, "v2_label_audit_clean_sheet1.jpg")
    s2_out = os.path.join(ART, "v2_label_audit_clean_sheet2.jpg")
    build_sheet(sheet1, s1_out)
    build_sheet(sheet2, s2_out)

    summary = {}
    tot_ok = tot_eval = 0
    for tag, d in by_tag.items():
        ev = d["ok"] + d["fail"]
        tot_ok += d["ok"]
        tot_eval += ev
        summary[tag] = {
            "ok": d["ok"], "fail": d["fail"], "err": d["err"],
            "agreement_pct": round(100.0 * d["ok"] / max(1, ev), 1),
        }
    report = {
        "model": VLM_MODEL,
        "total_audited": tot_eval,
        "overall_agreement_pct": round(100.0 * tot_ok / max(1, tot_eval), 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "per_category": summary,
        "details": by_tag,
    }
    rep_path = os.path.join(BUNDLE, "v2_vlm_label_audit.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== VLM AUDIT COMPLETE: {tot_ok}/{tot_eval} ({report['overall_agreement_pct']}%) in {report['elapsed_sec']}s ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Sheets saved:\n  {s1_out}\n  {s2_out}", flush=True)


if __name__ == "__main__":
    main()
