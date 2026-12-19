"""共用函式庫：驗證評分與報告工具（agreement.py / score_nodes.py / build_report.py 共用）。"""
import bisect
import hashlib
import json
import os
import re
import sys
from pathlib import Path

FIELDS = ["view", "scene", "in_vehicle", "protagonist_visible", "ego_vehicle_at_bottom_center",
          "mode", "situation", "wanted_stars", "health_bar", "minimap_route", "destination",
          "prompt", "qte_visible", "front_blocked", "open_side", "stuck", "stage", "time_of_day"]
NUMERIC_FIELDS = ["wanted_stars"]
UNSURE = "unsure"


def die(msg, code=2):
    print(f"錯誤：{msg}", file=sys.stderr)
    sys.exit(code)


def default_root():
    return Path(__file__).resolve().parents[2]


def vdir(root):
    return Path(root) / "verification"


def load_jsonl(path, required=True, what="檔案"):
    p = Path(path)
    if not p.exists():
        if required:
            die(f"找不到{what}：{p}")
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                die(f"{what} {p} 第 {i} 行不是合法 JSON：{e}")
            if not isinstance(obj, dict):
                die(f"{what} {p} 第 {i} 行不是 JSON 物件")
            rows.append(obj)
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(v):
    """把標註值正規化：'true'/'false'→bool、純數字字串→int。"""
    if isinstance(v, str):
        s = v.strip()
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        return s
    return v


def is_unsure(v):
    return isinstance(v, str) and v.strip().lower() == UNSURE


def load_manifest(root):
    mp = vdir(root) / "manifest.jsonl"
    rows = load_jsonl(mp, what="manifest")
    for i, r in enumerate(rows, 1):
        for k in ("frame_id", "set", "clip", "no"):
            if k not in r:
                die(f"manifest 第 {i} 行缺少欄位 {k}")
    return rows


def manifest_index(rows):
    return {(r["set"], int(r["no"])): r for r in rows}


# ---------------- replay ----------------
def clip_keys(clip, src=None):
    keys = [clip]
    m = re.match(r"^(.*)_[0-9a-f]{6}$", clip)
    if m:
        keys.append(m.group(1))
    if src:
        sp = Path(src)
        if sp.name == "frames.mp4" and sp.parent.name:
            keys.append(f"{sp.parent.name}_frames")
            keys.append(sp.parent.name)
        keys.append(sp.stem)
    return keys


def load_replays(root, replay_dir=None):
    """回傳 {檔名stem: [rows sorted by t]}。"""
    d = Path(replay_dir) if replay_dir else vdir(root) / "replay"
    out = {}
    if not d.exists():
        return out
    for p in sorted(d.glob("*.jsonl")):
        rows = load_jsonl(p, what="replay")
        for i, r in enumerate(rows):
            if "t" not in r:
                die(f"replay {p} 第 {i+1} 行缺少 t")
        rows.sort(key=lambda r: r["t"])
        out[p.stem] = rows
    return out


def resolve_replay(replays, clip, src=None):
    for k in clip_keys(clip, src):
        if k in replays:
            return k
    # 容許 replay 檔名帶前綴/後綴
    for k in clip_keys(clip, src):
        for name in replays:
            if name.startswith(k) or k.startswith(name) or name.endswith(k):
                return name
    return None


def nearest(rows, ts, t):
    """rows 已排序、ts 為其 t 陣列；回傳 (idx, dt) 最近者。"""
    i = bisect.bisect_left(ts, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(rows):
            d = abs(rows[j]["t"] - t)
            if best is None or d < best[1]:
                best = (j, d)
    return best


def g(d, path, default=None):
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur and cur[k] is not None:
            cur = cur[k]
        else:
            return default
    return cur


def num(x, default=None):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    return default


def spearman(a, b):
    import numpy as np
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 3:
        return None

    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        xs = x[order]
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and xs[j + 1] == xs[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def roc_auc(y_true, y_score):
    """計算二元分類 ROC AUC（Mann-Whitney U 秩和法，支援平手）；若單一類別則回傳 None。"""
    pairs = [(float(s), 1 if bool(y) else 0) for y, s in zip(y_true, y_score) if s is not None]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        pos_in_tie = sum(pairs[k][1] for k in range(i, j + 1))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j + 1
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
