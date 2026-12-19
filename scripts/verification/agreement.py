#!/usr/bin/env python3
"""標註一致性（agreement）與 gold 標註產生器。

標註員 A = labels_lab-a1 + labels_lab-a2；標註員 B = labels_lab-b1 + labels_lab-b2。
(set,no) 經 manifest 對成 frame_id。輸出：
  verification/results/agreement.json / agreement.md
  verification/labels/labels_gold.jsonl / labels_gold.sha256
  verification/labels/adjudication_queue.jsonl（不一致/任一 unsure，不自行裁決）
若存在 verification/labels/adjudicated.jsonl（{frame_id,field,value}）則合併進 gold。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import *  # noqa

KAPPA_WARN = 0.80


def merge_group(root, names, label):
    rows, dup = {}, 0
    for n in names:
        p = vdir(root) / "labels" / f"labels_{n}.jsonl"
        if not p.exists():
            print(f"警告：缺少標註檔 {p}（{label} 組略過此檔）", file=sys.stderr)
            continue
        for i, r in enumerate(load_jsonl(p, what="標註檔"), 1):
            if "set" not in r or "no" not in r:
                die(f"{p} 第 {i} 行缺少 set/no")
            try:
                k = (r["set"], int(r["no"]))
            except (TypeError, ValueError):
                die(f"{p} 第 {i} 行 no 不是整數：{r['no']!r}")
            if k in rows:
                dup += 1
            rows[k] = r
    return rows, dup


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    cats = sorted({str(a) for a, _ in pairs} | {str(b) for _, b in pairs})
    ca, cb = Counter(str(a) for a, _ in pairs), Counter(str(b) for _, b in pairs)
    po = sum(1 for a, b in pairs if str(a) == str(b)) / n
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else None
    return (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(default_root()), help="repo 根目錄（預設由腳本位置推得）")
    ap.add_argument("--group-a", nargs="+", default=["lab-a1", "lab-a2"], help="標註員 A 的標註檔代號")
    ap.add_argument("--group-b", nargs="+", default=["lab-b1", "lab-b2"], help="標註員 B 的標註檔代號")
    ap.add_argument("--no-write-gold", action="store_true", help="只算一致性，不寫 gold/queue/sha256")
    args = ap.parse_args()
    root = Path(args.root)
    man = load_manifest(root)
    idx = manifest_index(man)
    A, dupA = merge_group(root, args.group_a, "A")
    B, dupB = merge_group(root, args.group_b, "B")
    if not A or not B:
        die("標註員 A 或 B 完全沒有標註資料，無法計算一致性")
    unmapped = [k for k in list(A) + list(B) if k not in idx]
    both = sorted(k for k in A if k in B and k in idx)
    onlyA = sum(1 for k in A if k not in B)
    onlyB = sum(1 for k in B if k not in A)

    res = {"n_frames_A": len(A), "n_frames_B": len(B), "n_both": len(both), "only_A": onlyA, "only_B": onlyB,
           "duplicates": {"A": dupA, "B": dupB}, "unmapped_no": [list(k) for k in unmapped], "fields": {}}
    queue, gold = [], []
    gold_rows = {}
    for k in both:
        m = idx[k]
        gold_rows[m["frame_id"]] = {"frame_id": m["frame_id"], "set": m["set"], "clip": m["clip"], "no": m["no"],
                                    "t_sec": m.get("t_sec"), "img": m.get("img"), "sheet": m.get("sheet"),
                                    "pos": m.get("pos"), "_src": {}}

    for f in FIELDS:
        pairs, un_a, un_b, un_any, miss, exact, pm1, n_num = [], 0, 0, 0, 0, 0, 0, 0
        for k in both:
            m = idx[k]
            fid = m["frame_id"]
            row = gold_rows[fid]
            if f not in A[k] or f not in B[k]:
                miss += 1
                row[f] = None
                continue
            a, b = canon(A[k][f]), canon(B[k][f])
            ua, ub = is_unsure(a), is_unsure(b)
            un_a += ua
            un_b += ub
            un_any += (ua or ub)
            if ua or ub or a != b:
                row[f] = None
                queue.append({"frame_id": fid, "field": f, "A": a, "B": b,
                              "reason": ("unsure" if (ua or ub) else "disagree"),
                              "img": m.get("img"), "sheet": m.get("sheet"), "pos": m.get("pos")})
                if not (ua or ub):
                    pairs.append((a, b))
                continue
            pairs.append((a, b))
            row[f] = a
            row["_src"][f] = "agree"
        n = len(pairs)
        agree = sum(1 for a, b in pairs if a == b)
        entry = {"n_compared": n, "agreement": (agree / n if n else None),
                 "kappa": kappa(pairs), "unsure_A": un_a, "unsure_B": un_b, "unsure_either": un_any,
                 "missing_field": miss,
                 "unsure_rate_either": (un_any / len(both) if both else None)}
        if f in NUMERIC_FIELDS:
            nn = [(a, b) for a, b in pairs if isinstance(a, int) and isinstance(b, int)]
            entry["numeric_n"] = len(nn)
            entry["exact"] = (sum(1 for a, b in nn if a == b) / len(nn)) if nn else None
            entry["within1"] = (sum(1 for a, b in nn if abs(a - b) <= 1) / len(nn)) if nn else None
        entry["kappa_warn"] = (entry["kappa"] is None) or (entry["kappa"] < KAPPA_WARN) if n else True
        res["fields"][f] = entry

    # 合併人工複核
    adj_p = vdir(root) / "labels" / "adjudicated.jsonl"
    n_adj = 0
    if adj_p.exists():
        adj = {}
        for i, r in enumerate(load_jsonl(adj_p, what="adjudicated"), 1):
            if not all(x in r for x in ("frame_id", "field", "value")):
                die(f"{adj_p} 第 {i} 行需含 frame_id/field/value")
            if r["field"] not in FIELDS:
                die(f"{adj_p} 第 {i} 行未知欄位 {r['field']}")
            adj[(r["frame_id"], r["field"])] = canon(r["value"])
        fid2m = {m["frame_id"]: m for m in man}
        for (fid, f), v in adj.items():
            if fid not in fid2m:
                die(f"{adj_p}：frame_id 不在 manifest：{fid}")
            if fid not in gold_rows:
                m = fid2m[fid]
                gold_rows[fid] = {"frame_id": fid, "set": m["set"], "clip": m["clip"], "no": m["no"],
                                  "t_sec": m.get("t_sec"), "img": m.get("img"), "sheet": m.get("sheet"),
                                  "pos": m.get("pos"), "_src": {}}
            gold_rows[fid][f] = v
            gold_rows[fid]["_src"][f] = "adjudicated"
            n_adj += 1
        queue = [q for q in queue if (q["frame_id"], q["field"]) not in adj]
    res["adjudicated_applied"] = n_adj
    res["queue_pending"] = len(queue)

    gold = sorted(gold_rows.values(), key=lambda r: (r["set"], r["no"]))
    for r in gold:
        for f in FIELDS:
            r.setdefault(f, None)
    res["gold_fields_filled"] = {f: sum(1 for r in gold if r[f] is not None) for f in FIELDS}
    res["gold_frames"] = len(gold)

    out = vdir(root) / "results"
    write_json(out / "agreement.json", res)
    (out / "agreement.md").write_text(render_md(res), encoding="utf-8")
    if not args.no_write_gold:
        lp = vdir(root) / "labels"
        write_jsonl(lp / "labels_gold.jsonl", gold)
        write_jsonl(lp / "adjudication_queue.jsonl", queue)
        h = sha256_file(lp / "labels_gold.jsonl")
        (lp / "labels_gold.sha256").write_text(f"{h}  labels_gold.jsonl\n")
        print(f"gold: {len(gold)} 幀，sha256={h[:16]}…，待複核 {len(queue)} 筆")
    print(f"雙標幀 {len(both)}；結果寫入 {out/'agreement.md'}")


def fmt(x, p=3):
    return "—" if x is None else f"{x:.{p}f}"


def render_md(res):
    L = ["# 標註一致性報告（Cohen's κ）", "",
         f"- 標註員 A 幀數：{res['n_frames_A']}；標註員 B 幀數：{res['n_frames_B']}；雙標幀：**{res['n_both']}**"
         f"（僅 A：{res['only_A']}、僅 B：{res['only_B']}）",
         f"- 重複標註（後者覆蓋）：A {res['duplicates']['A']}、B {res['duplicates']['B']}；"
         f"manifest 對不到的 (set,no)：{len(res['unmapped_no'])}",
         f"- 人工複核已合併：{res['adjudicated_applied']} 筆；待複核佇列：{res['queue_pending']} 筆",
         "- κ 只在 A、B 都非 `unsure` 的幀上計算；κ < 0.80 以 ⚠️ 標示（標註指南可能有歧義，該欄位後續評分須註明）。", "",
         "| 欄位 | 比較幀數 | 一致率 | κ | A unsure | B unsure | 任一 unsure | gold 已採用 | 備註 |",
         "| :-- | --: | --: | --: | --: | --: | --: | --: | :-- |"]
    for f, e in res["fields"].items():
        warn = "⚠️ κ<0.80" if e["kappa_warn"] else ""
        extra = ""
        if "exact" in e:
            extra = f"完全一致 {fmt(e['exact'])}／±1 一致 {fmt(e['within1'])}（n={e['numeric_n']}）"
        L.append(f"| {f} | {e['n_compared']} | {fmt(e['agreement'])} | {fmt(e['kappa'])} {warn} | "
                 f"{e['unsure_A']} | {e['unsure_B']} | {e['unsure_either']} | {res['gold_fields_filled'][f]} | {extra} |")
    warned = [f for f, e in res["fields"].items() if e["kappa_warn"]]
    L += ["", "## ⚠️ κ < 0.80 的欄位", ""]
    L += [f"- {f}（κ={fmt(res['fields'][f]['kappa'])}）" for f in warned] or ["- 無"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
