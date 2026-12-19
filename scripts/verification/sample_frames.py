#!/usr/bin/env python3
"""逐幀驗證 — 步驟 1：抽幀並建立標註用 contact sheet。

產出（預設 verification/）：
  frames/<clip_id>/t<秒*1000>.jpg     單幀原圖（保留錄影原解析度）
  manifest.jsonl                       每幀一行：frame_id, clip, set, t_sec, img, sheet, pos, w, h
  sheets/sheet_<set>_<NN>.jpg          3x3 contact sheet（左上角標 frame 編號），給標註員看

兩組資料：
  set A（sparse）：跨 110 支實機錄影 + 參考影片均勻抽樣 → 節點「分類準確率」
  set B（dense） ：少數長片每 2 秒一幀        → 「轉換時間序列／抖動／卡死」等時序節點

對齊以時間 t_sec（來自 CAP_PROP_POS_MSEC）為準，避免 VFR 影片用 frame index 對不上。
"""
import argparse, glob, hashlib, json, os, random
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "verification")

DENSE_CLIPS = [
    "datasets/20261217_212010_開車偷車/frames.mp4",
    "datasets/20261217_222432_開車示範_2224/frames.mp4",
    "datasets/20261217_223219_戰鬥應對_2232/frames.mp4",
    "datasets/20261218_080218_開車示範_0802/frames.mp4",
    ("datasets/reference_videos/QJqAW1iNQ30.mp4", 0, 100),
    "logs/tuning_proofs/proof_20261218_204314.mp4",
]


def clip_id(path: str) -> str:
    base = os.path.relpath(path, REPO)
    h = hashlib.md5(base.encode()).hexdigest()[:6]
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem == "frames":
        stem = os.path.basename(os.path.dirname(path))
    return f"{stem}_{h}".replace(" ", "_")


def grab(cap, t_sec):
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, img = cap.read()
    if not ok:
        return None, None
    return img, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--proof-step", type=float, default=5.0)
    ap.add_argument("--proof-max", type=int, default=3)
    ap.add_argument("--ref-step", type=float, default=14.0)
    ap.add_argument("--dense-step", type=float, default=2.0)
    args = ap.parse_args()
    random.seed(args.seed)
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "sheets"), exist_ok=True)

    dense_paths = {}
    for d in DENSE_CLIPS:
        if isinstance(d, tuple):
            dense_paths[os.path.join(REPO, d[0])] = (d[1], d[2])
        else:
            dense_paths[os.path.join(REPO, d)] = None

    items = []  # (set, path, t_sec)
    def duration(p):
        c = cv2.VideoCapture(p)
        if not c.isOpened():
            return 0.0
        n, f = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS)
        c.release()
        return (n / f) if f and n else 0.0

    proofs = sorted(glob.glob(os.path.join(REPO, "logs/tuning_proofs/proof_*.mp4")))
    for p in proofs:
        dur = duration(p)
        if dur < 1.5:
            continue
        ts = []
        t = random.uniform(0.3, 1.0)
        while t < dur - 0.2 and len(ts) < args.proof_max:
            ts.append(round(t, 2))
            t += args.proof_step
        for t in ts:
            items.append(("A", p, t))
    for p in sorted(glob.glob(os.path.join(REPO, "datasets/reference_videos/*.mp4"))):
        dur = duration(p)
        t = random.uniform(1, args.ref_step)
        while t < dur - 0.5:
            items.append(("A", p, round(t, 2)))
            t += args.ref_step
    for p, rng in dense_paths.items():
        dur = duration(p)
        if dur <= 0:
            continue
        lo, hi = (rng if rng else (0, dur))
        t = lo + 0.5
        while t < min(hi, dur) - 0.2:
            items.append(("B", p, round(t, 2)))
            t += args.dense_step

    caps = {}
    manifest, tiles = [], {"A": [], "B": []}
    for s, p, t in items:
        if p not in caps:
            caps[p] = cv2.VideoCapture(p)
        img, real_t = grab(caps[p], t)
        if img is None:
            continue
        cid = clip_id(p)
        d = os.path.join(OUT, "frames", cid)
        os.makedirs(d, exist_ok=True)
        fname = f"t{int(round(real_t * 1000)):07d}.jpg"
        fpath = os.path.join(d, fname)
        cv2.imwrite(fpath, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        fid = f"{cid}@{real_t:.2f}"
        h, w = img.shape[:2]
        rec = {"frame_id": fid, "set": s, "clip": cid, "src": os.path.relpath(p, REPO),
               "t_sec": round(real_t, 3), "img": os.path.relpath(fpath, OUT), "w": w, "h": h}
        manifest.append(rec)
        tiles[s].append((rec, img))
    for c in caps.values():
        c.release()

    # contact sheets 3x3，每格 640x360，左上角標流水號 #n（標註員用 n 對應 frame_id）
    TW, TH = 640, 360
    for s in ("A", "B"):
        lst = tiles[s]
        for si in range(0, len(lst), 9):
            chunk = lst[si:si + 9]
            sheet_no = si // 9 + 1
            sheet = 255 * 0 + __import__("numpy").zeros((TH * 3, TW * 3, 3), dtype="uint8")
            for k, (rec, img) in enumerate(chunk):
                r, c = divmod(k, 3)
                tile = cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)
                n = si + k + 1
                cv2.rectangle(tile, (0, 0), (92, 34), (0, 0, 0), -1)
                cv2.putText(tile, f"#{n}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                sheet[r * TH:(r + 1) * TH, c * TW:(c + 1) * TW] = tile
                rec["sheet"] = f"sheet_{s}_{sheet_no:02d}.jpg"
                rec["pos"] = k + 1
                rec["no"] = n
            cv2.imwrite(os.path.join(OUT, "sheets", f"sheet_{s}_{sheet_no:02d}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

    with open(os.path.join(OUT, "manifest.jsonl"), "w") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    a = sum(1 for r in manifest if r["set"] == "A")
    b = sum(1 for r in manifest if r["set"] == "B")
    print(f"frames: A={a} B={b} total={len(manifest)} -> {OUT}")


if __name__ == "__main__":
    main()
