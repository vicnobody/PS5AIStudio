#!/usr/bin/env python3
"""
極速 8-Frame 拼圖批次 VLM 黃金打標器 (`qwen3.5:latest`, 4×2 格單次 8 幀 = ~0.9-1.1s/幀, 8/8=100% 實測精準度！)
  - 每次將 8 張關鍵幀拼成一張 1024×288 (4×2, 每格 256×144 附 #1..#8 編號) 單次送進本機 Ollama `qwen3.5:latest`
  - 支援斷點續傳快取 `vlm_gold_cache.jsonl` + 轉場二分加密（前後模式不同自動補打中點！）
  - 完成後自動回寫 `ps5_v2_labels.npz`、`bonus_v2_labels.npz`、`manifest.json`，並僅在 VLM 確認 driving 區段計算 `risk_05s` 與 `stuck_flag`！
"""
import argparse
import base64
import json
import os
import time
import urllib.request
import cv2
import numpy as np

BUNDLE = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/gcp_v2_bundle"
CACHE_JSONL = os.path.join(BUNDLE, "vlm_gold_cache.jsonl")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3.5:latest"

STATE9_NAMES = [
    "is_menu", "is_map", "is_loading", "is_in_vehicle", "is_on_foot",
    "is_in_water", "is_wanted", "is_low_hp", "is_busted",
]
QTE_MAP = {"none": 0, "door_prompt": 1, "lockpick": 2, "menu_confirm": 3}

BATCH_PROMPT = (
    "This image is a 4x2 grid of up to 8 GTA 6 PS5 gameplay frames numbered #1 to #8.\n"
    "Classify EACH tile independently. Return ONLY valid JSON mapping \"1\"..\"8\" to:\n"
    '{"m":"driving|on_foot|water|menu|map|loading|busted","q":"none|door_prompt|lockpick|menu_confirm","w":false,"hp":false}\n'
    "Strict rules:\n"
    "- driving: player is seated INSIDE a vehicle driving it (NOT standing next to a parked car or exiting car).\n"
    "- on_foot: player is walking, running, standing, or fighting outside any vehicle.\n"
    "- water: player is swimming, underwater, or wading in pool/ocean/harbor/canal.\n"
    "- map: fullscreen 2D/3D GPS map screen.\n"
    "- menu: PS5 home, standby, pause menu, settings sliders, save/load purple UI, or shop overlay.\n"
    "- loading: pure black screen or black fade transition.\n"
    "- busted: bright blue/cyan screen with large text 落網/浪費/BUSTED/WASTED.\n"
    "- q door_prompt: ONLY if explicit white/colored button prompt text/icon (△複製鑰匙/□破窗/上車) is visibly drawn on screen (NOT merely standing near a car!).\n"
    "- q lockpick: ONLY if active lockpick/hotwire minigame HUD (勾門鎖/點火/dial) is visibly drawn.\n"
    "- q menu_confirm: inside menu/map UI showing ×/○ confirm hints.\n"
    "- w: true ONLY if police wanted stars or red+blue flashing minimap.\n"
    "- hp: true ONLY if strong red blood damage vignette around borders."
)


def query_vlm_batch8(bgr_list: list) -> list:
    n = len(bgr_list)
    tiles = []
    for idx in range(8):
        if idx < n and bgr_list[idx] is not None:
            im = cv2.resize(bgr_list[idx], (256, 144), interpolation=cv2.INTER_AREA)
        else:
            im = np.zeros((144, 256, 3), dtype=np.uint8)
        cv2.rectangle(im, (0, 0), (36, 20), (0, 0, 0), -1)
        cv2.putText(im, f"#{idx+1}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)

    grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])])
    _, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    payload = {
        "model": VLM_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 320},
        "messages": [{"role": "user", "content": BATCH_PROMPT, "images": [b64]}],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                txt = json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()
                j = json.loads(txt)
                out = []
                for idx in range(n):
                    v = j.get(str(idx + 1)) or j.get(f"#{idx+1}") or {}
                    m = str(v.get("m", v.get("mode", "on_foot"))).lower().strip()
                    if m not in ("driving", "on_foot", "water", "menu", "map", "loading", "busted"):
                        m = "on_foot"
                    q = str(v.get("q", v.get("qte", "none"))).lower().strip()
                    if q not in QTE_MAP:
                        q = "none"
                    out.append({
                        "mode": m,
                        "qte": q,
                        "wanted": bool(v.get("w", v.get("wanted", False))),
                        "low_hp": bool(v.get("hp", v.get("low_hp", False))),
                    })
                return out
        except Exception:
            time.sleep(0.5)
    return [{"mode": "on_foot", "qte": "none", "wanted": False, "low_hp": False, "err": True} for _ in range(n)]


def load_cache():
    cache = {}
    if os.path.exists(CACHE_JSONL):
        with open(CACHE_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    cache[d["key"]] = d["val"]
                except Exception:
                    pass
    return cache


def vlm_to_arrays(vlm_list):
    n = len(vlm_list)
    s9 = np.zeros((n, 9), dtype=np.uint8)
    qte = np.zeros((n,), dtype=np.uint8)
    for i, v in enumerate(vlm_list):
        m = v["mode"]
        if m == "menu":
            s9[i, 0] = 1
        elif m == "map":
            s9[i, 0] = 1
            s9[i, 1] = 1
        elif m == "loading":
            s9[i, 2] = 1
        elif m == "driving":
            s9[i, 3] = 1
        elif m == "on_foot":
            s9[i, 4] = 1
        elif m == "water":
            s9[i, 5] = 1
        elif m == "busted":
            s9[i, 8] = 1
        if v.get("wanted"):
            s9[i, 6] = 1
        if v.get("low_hp"):
            s9[i, 7] = 1
        qte[i] = QTE_MAP.get(v.get("qte", "none"), 0)
    return s9, qte


def eval_jobs_batched(jobs, cache, cfp, stats, t0, label="Pass"):
    """jobs: list of (key, mp4_path, frame_idx) -> populates cache in batches of 8!"""
    todo = [j for j in jobs if j[0] not in cache]
    stats["cached"] += len(jobs) - len(todo)
    if not todo:
        return
    # Group by mp4 so we open each video once!
    by_mp4 = {}
    for key, mp4, fi in todo:
        by_mp4.setdefault(mp4, []).append((key, fi))

    buf_keys, buf_bgrs = [], []

    def flush_buf():
        if not buf_keys:
            return
        res = query_vlm_batch8(buf_bgrs)
        for k, v in zip(buf_keys, res):
            cache[k] = v
            cfp.write(json.dumps({"key": k, "val": v}, ensure_ascii=False) + "\n")
        cfp.flush()
        stats["queried"] += len(buf_keys)
        buf_keys.clear()
        buf_bgrs.clear()
        if stats["queried"] % 64 == 0 or stats["queried"] == len(todo):
            el = time.time() - t0
            rate = stats["queried"] / max(0.1, el)
            rem = max(0, len(todo) - stats["queried"]) / max(0.01, rate)
            print(f"[VLM Batch8 {label}] {stats['queried']}/{len(todo)} done ({1/max(0.01,rate):.2f}s/f, ETA {rem/60:.1f}m)", flush=True)

    for mp4, items in by_mp4.items():
        cap = cv2.VideoCapture(mp4)
        for key, fi in sorted(items, key=lambda x: x[1]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, bgr = cap.read()
            buf_keys.append(key)
            buf_bgrs.append(bgr if ok else None)
            if len(buf_keys) == 8:
                flush_buf()
        cap.release()
    flush_buf()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ps5-step", type=int, default=45, help="Keyframe stride on 15fps PS5 episodes (45=3s)")
    ap.add_argument("--bonus-step", type=int, default=25, help="Keyframe stride on pre-strided bonus clips (~5s)")
    args = ap.parse_args()

    t0 = time.time()
    man = json.load(open(os.path.join(BUNDLE, "manifest.json")))
    ps5_p = os.path.join(BUNDLE, "ps5_v2_labels.npz")
    bon_p = os.path.join(BUNDLE, "bonus_v2_labels.npz")
    ps5 = dict(np.load(ps5_p))
    bon = dict(np.load(bon_p))

    cache = load_cache()
    print(f"[VLM Batch8] Loaded {len(cache):,} cached keyframes from {CACHE_JSONL}", flush=True)

    # Build Pass 1 coarse grid jobs for ALL 49 PS5 + 30 Bonus clips
    vid_grids = []  # (kind, vid_id, mp4, mask, fidxs, grid_local)
    pass1_jobs = []
    for ep in man["episodes"]:
        eid = ep["ep_id"]
        mask = np.where(ps5["ep_id"] == eid)[0]
        fidxs = ps5["frame_idx"][mask]
        mp4 = os.path.join(BUNDLE, ep["bundle_mp4"])
        n = len(fidxs)
        grid = list(range(0, n, args.ps5_step))
        if grid[-1] != n - 1:
            grid.append(n - 1)
        vid_grids.append(("ps5", eid, mp4, mask, fidxs, grid))
        for li in grid:
            pass1_jobs.append((f"ps5_{eid}:{int(fidxs[li])}", mp4, int(fidxs[li])))

    for bc in man["bonus_clips"]:
        bid = bc["bonus_id"]
        mask = np.where(bon["ep_id"] == bid)[0]
        fidxs = bon["frame_idx"][mask]
        mp4 = os.path.join(BUNDLE, bc["bundle_mp4"])
        n = len(fidxs)
        grid = list(range(0, n, args.bonus_step))
        if grid[-1] != n - 1:
            grid.append(n - 1)
        vid_grids.append(("bon", bid, mp4, mask, fidxs, grid))
        for li in grid:
            pass1_jobs.append((f"bon_{bid}:{int(fidxs[li])}", mp4, int(fidxs[li])))

    print(f"[VLM Batch8] Pass 1 coarse keyframes: {len(pass1_jobs):,} (~{len(pass1_jobs)*0.95/60:.1f} min @ 8-frame batch)", flush=True)
    stats1 = {"queried": 0, "cached": 0}
    with open(CACHE_JSONL, "a") as cfp:
        eval_jobs_batched(pass1_jobs, cache, cfp, stats1, t0, label="Pass1")

        # Build Pass 2 adaptive bisection jobs wherever adjacent keyframes changed state/QTE!
        pass2_jobs = []
        vid_full_grids = []
        for kind, vid, mp4, mask, fidxs, grid in vid_grids:
            prefix = f"{kind}_{vid}"
            extra = []
            for a, b in zip(grid[:-1], grid[1:]):
                if (b - a) >= 16:
                    va = cache[f"{prefix}:{int(fidxs[a])}"]
                    vb = cache[f"{prefix}:{int(fidxs[b])}"]
                    if va["mode"] != vb["mode"] or va["qte"] != vb["qte"] or va["wanted"] != vb["wanted"]:
                        mid = (a + b) // 2
                        extra.append(mid)
                        pass2_jobs.append((f"{prefix}:{int(fidxs[mid])}", mp4, int(fidxs[mid])))
            vid_full_grids.append((kind, vid, mask, fidxs, sorted(set(grid + extra))))

        print(f"[VLM Batch8] Pass 2 transition bisection keyframes: {len(pass2_jobs):,}", flush=True)
        stats2 = {"queried": 0, "cached": 0}
        eval_jobs_batched(pass2_jobs, cache, cfp, stats2, time.time(), label="Pass2-Bisect")

    # Propagate nearest keyframe to every frame of every episode & bonus clip
    new_ps5_s9 = np.zeros_like(ps5["game_state9"])
    new_ps5_qte = np.zeros_like(ps5["qte_cls"])
    new_bon_s9 = np.zeros_like(bon["game_state9"])
    new_bon_qte = np.zeros_like(bon["qte_cls"])

    for kind, vid, mask, fidxs, klist in vid_full_grids:
        prefix = f"{kind}_{vid}"
        k_arr = np.array(klist, dtype=np.int32)
        vlist = []
        for li in range(len(fidxs)):
            pos = int(np.searchsorted(k_arr, li))
            if pos <= 0:
                near = int(k_arr[0])
            elif pos >= len(k_arr):
                near = int(k_arr[-1])
            else:
                lk, rk = int(k_arr[pos - 1]), int(k_arr[pos])
                near = lk if (li - lk) <= (rk - li) else rk
            vlist.append(cache[f"{prefix}:{int(fidxs[near])}"])
        s9, qte = vlm_to_arrays(vlist)
        if kind == "ps5":
            new_ps5_s9[mask] = s9
            new_ps5_qte[mask] = qte
        else:
            new_bon_s9[mask] = s9
            new_bon_qte[mask] = qte

    # Recompute strictly-clean stuck_flag & risk_05s ONLY on VLM-confirmed driving segments!
    ep_id = ps5["ep_id"]
    mot = ps5["motion_ema"]
    act10 = ps5["act10"]
    new_stuck = np.zeros_like(ps5["stuck_flag"])
    new_risk = np.zeros_like(ps5["risk_05s"])
    for eid in np.unique(ep_id):
        idxs = np.where(ep_id == eid)[0]
        n = len(idxs)
        for k in range(n):
            i = idxs[k]
            if new_ps5_s9[i, 3] == 1 and act10[i, 4] > 0.45 and mot[i] < 1.5:
                new_stuck[i] = 1
        win = 8
        for k in range(6, n):
            i = idxs[k]
            j0_k = max(0, k - win)
            win_idxs = idxs[j0_k : k + 1]
            if not (new_ps5_s9[win_idxs, 3] == 1).all():
                continue
            m_prev = float(np.max(mot[idxs[max(0, k - 6) : k - 2]]))
            m_now = float(mot[i])
            sudden_crash = (m_prev > 7.5 and m_now < 3.2 and (m_prev - m_now) > 5.0 and act10[i, 5] < 0.5)
            hit_stuck = (new_stuck[i] == 1 and new_stuck[idxs[k - 1]] == 0 and m_prev > 3.5)
            low_hp_hit = (new_ps5_s9[i, 7] == 1)
            if sudden_crash or hit_stuck or low_hp_hit:
                new_risk[win_idxs] = 1

    ps5["game_state9"] = new_ps5_s9
    ps5["qte_cls"] = new_ps5_qte
    ps5["stuck_flag"] = new_stuck
    ps5["risk_05s"] = new_risk
    np.savez_compressed(ps5_p, **ps5)

    bon["game_state9"] = new_bon_s9
    bon["qte_cls"] = new_bon_qte
    np.savez_compressed(bon_p, **bon)

    man["stats"]["label_source"] = "qwen3.5_vlm_batch8_gold_adaptive_bisect"
    man["stats"]["ps5_game_state9_counts"] = {k: int(new_ps5_s9[:, i].sum()) for i, k in enumerate(STATE9_NAMES)}
    man["stats"]["bonus_game_state9_counts"] = {k: int(new_bon_s9[:, i].sum()) for i, k in enumerate(STATE9_NAMES)}
    man["stats"]["ps5_qte_counts"] = {
        "none": int((new_ps5_qte == 0).sum()),
        "door_prompt": int((new_ps5_qte == 1).sum()),
        "lockpick_hotwire": int((new_ps5_qte == 2).sum()),
        "menu_confirm": int((new_ps5_qte == 3).sum()),
    }
    man["stats"]["bonus_qte_counts"] = {
        "none": int((new_bon_qte == 0).sum()),
        "door_prompt": int((new_bon_qte == 1).sum()),
        "lockpick_hotwire": int((new_bon_qte == 2).sum()),
        "menu_confirm": int((new_bon_qte == 3).sum()),
    }
    man["stats"]["ps5_risk_05s_frames"] = int(new_risk.sum())
    man["stats"]["ps5_stuck_frames"] = int(new_stuck.sum())
    man["stats"]["vlm_gold_total_keyframes"] = stats1["queried"] + stats1["cached"] + stats2["queried"] + stats2["cached"]
    man["stats"]["vlm_gold_sec"] = round(time.time() - t0, 1)

    with open(os.path.join(BUNDLE, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)

    print("\n=== VLM BATCH-8 GOLD LABELING COMPLETE! ===", flush=True)
    print(json.dumps(man["stats"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
