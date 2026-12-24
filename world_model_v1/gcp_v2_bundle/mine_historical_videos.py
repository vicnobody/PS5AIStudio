#!/usr/bin/env python3
"""
快速多執行緒掃描 logs/tuning_proofs/proof_202612*.mp4 (968 支 / 28.3 GB)
區分純淨無 HUD 原始錄影 (854x480 / 640x360) vs 帶右側 HUD 面板的錄影 (1280x720)，
並挖掘出最珍貴的稀有場景（真實水域/海港、全螢幕大地圖、選單、通緝警星、夜間/巷弄/撞牆）！
"""
import os
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

TP = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
OUT_JSON = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/gcp_v2_bundle/historical_proofs_index.json"


def scan_video(path: str):
    try:
        cap = cv2.VideoCapture(path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if nf < 15 or w < 200:
            cap.release()
            return None

        idxs = np.linspace(0, max(0, nf - 1), min(12, nf), dtype=int)
        is_16_9_raw_size = (w == 854 and h == 480) or (w == 640 and h == 360)
        water_max = 0.0
        water_best_fi = 0
        map_hits = 0
        menu_hits = 0
        wanted_hits = 0
        night_hits = 0
        hud_panel_detected = False

        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue

            right_p = bgr[:, int(w * 0.80):]
            bot_p = bgr[int(h * 0.82):, :]
            if float(right_p.mean()) < 45 and float(right_p.std()) < 28 and float(bot_p.mean()) < 38:
                hud_panel_detected = True

            mean_v = float(bgr.mean())
            if 18.0 < mean_v < 68.0:
                night_hits += 1

            mid = bgr[int(h * 0.20):int(h * 0.80), int(w * 0.28):int(w * 0.80)]
            mb, mg, mr = float(mid[:, :, 0].mean()), float(mid[:, :, 1].mean()), float(mid[:, :, 2].mean())
            if (mb - mr > 18) and (mb - mg > 10) and (25 < mb < 120) and float(mid.std()) < 42:
                map_hits += 1

            top_m = bgr[int(h * 0.03):int(h * 0.14), int(w * 0.28):int(w * 0.72)]
            bm, gm, rm = float(top_m[:, :, 0].mean()), float(top_m[:, :, 1].mean()), float(top_m[:, :, 2].mean())
            if (rm - gm > 16 and bm - gm > 14 and rm > 65):
                menu_hits += 1

            low = bgr[int(h * 0.48):int(h * 0.92), int(w * 0.25):int(w * 0.96)]
            lb, lg, lr = low[:, :, 0].astype(np.int16), low[:, :, 1].astype(np.int16), low[:, :, 2].astype(np.int16)
            wfrac = float(((lb > lr + 18) & (lg > lr + 6) & (lb > 60) & (lb < 210)).mean())
            if wfrac > water_max and float(low.std()) > 12.0:
                water_max = wfrac
                water_best_fi = int(fi)

            mm = bgr[int(h * 0.74):int(h * 0.96), int(w * 0.01):int(w * 0.22)]
            mbc, mgc, mrc = mm[:, :, 0].astype(np.int16), mm[:, :, 1].astype(np.int16), mm[:, :, 2].astype(np.int16)
            r_px = float(((mrc - mgc > 70) & (mrc - mbc > 60) & (mrc > 150)).mean())
            b_px = float(((mbc - mrc > 70) & (mbc - mgc > 45) & (mbc > 150)).mean())
            if r_px > 0.03 and b_px > 0.03:
                wanted_hits += 1

        cap.release()
        return {
            "path": path,
            "name": os.path.basename(path),
            "size_mb": round(os.path.getsize(path) / 1e6, 2),
            "w": w, "h": h, "nf": nf, "fps": round(fps, 1),
            "is_clean_raw": bool(is_16_9_raw_size and not hud_panel_detected),
            "water_max": round(water_max, 3),
            "water_best_fi": water_best_fi,
            "map_hits": map_hits,
            "menu_hits": menu_hits,
            "wanted_hits": wanted_hits,
            "night_hits": night_hits,
        }
    except Exception:
        return None


def main():
    t0 = time.time()
    proofs = sorted(glob.glob(os.path.join(TP, "proof_202612*.mp4")))
    with ThreadPoolExecutor(max_workers=10) as ex:
        results = [r for r in ex.map(scan_video, proofs) if r is not None]

    by_res = {}
    clean = []
    for r in results:
        k = f"{r['w']}x{r['h']}_{'CLEAN' if r['is_clean_raw'] else 'HUD'}"
        by_res.setdefault(k, [0, 0, 0.0])
        by_res[k][0] += 1
        by_res[k][1] += r["nf"]
        by_res[k][2] += r["size_mb"]
        if r["is_clean_raw"]:
            clean.append(r)

    print(f"Scanned {len(results)} / {len(proofs)} videos in {time.time()-t0:.1f}s")
    print("\n--- Breakdown by Resolution & Cleanliness ---")
    for k, (cnt, nf, mb) in sorted(by_res.items()):
        hrs = nf / (15.0 * 3600.0)
        print(f"  {k:22s}: {cnt:4d} videos | {nf:9,d} frames (~{hrs:.1f}h@15fps) | {mb/1024:.2f} GB")

    print(f"\n--- Top Clean Water Candidates (water_max > 0.28) ---")
    w_cands = sorted([r for r in clean if r["water_max"] > 0.28], key=lambda x: -x["water_max"])
    print(f"  count={len(w_cands)}")
    for r in w_cands[:15]:
        print(f"  {r['name']} ({r['nf']}f, {r['size_mb']}MB) water={r['water_max']} map={r['map_hits']} menu={r['menu_hits']}")

    print(f"\n--- Top Clean Wanted Candidates (wanted_hits >= 1) ---")
    wa_cands = sorted([r for r in clean if r["wanted_hits"] >= 1], key=lambda x: (-x["wanted_hits"], -x["nf"]))
    print(f"  count={len(wa_cands)}")
    for r in wa_cands[:15]:
        print(f"  {r['name']} ({r['nf']}f, {r['size_mb']}MB) wanted={r['wanted_hits']}")

    print(f"\n--- Top Clean Map/Menu Candidates ---")
    m_cands = sorted([r for r in clean if r["map_hits"] >= 1 or r["menu_hits"] >= 1], key=lambda x: (-(x["map_hits"]+x["menu_hits"]), -x["nf"]))
    print(f"  count={len(m_cands)}")
    for r in m_cands[:15]:
        print(f"  {r['name']} ({r['nf']}f, {r['size_mb']}MB) map={r['map_hits']} menu={r['menu_hits']}")

    print(f"\n--- Top Clean Night Candidates ---")
    n_cands = sorted([r for r in clean if r["night_hits"] >= 6], key=lambda x: -x["nf"])
    print(f"  count={len(n_cands)}")
    for r in n_cands[:10]:
        print(f"  {r['name']} ({r['nf']}f, {r['size_mb']}MB) night={r['night_hits']}")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full index -> {OUT_JSON}")


if __name__ == "__main__":
    main()
