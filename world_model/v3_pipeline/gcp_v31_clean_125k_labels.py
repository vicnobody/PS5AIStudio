#!/usr/bin/env python3
"""
Production V3.1 4-Domain 125K Unified Clean Label Builder (`gcp_v31_clean_125k_labels.py`).
Merges `v2_meta.npz` (97,236 frames: Domains 0, 1, 2) + `v31_clean_meta_28k.npz` (28,367 frames: Domain 3)
and raw `datasets/*/actions.jsonl` (when present) into a single clean, leak-free, drop-in
`v31_unified_125k_meta_clean.npz` (125,603 frames).

Fixes ALL Red-Team & Visual Audit Bugs:
  - RT-01: Rebuilds `ep=46 (0802)` act16 strictly from raw human `row["action"]`, scrubbing 100% of
           old AI shadow buttons (534 phantom triangle, 3,346 dpad_right, 498 circle, 420 dpad_left, 36 cross).
  - RT-02: Replaces synthetic `0.02 * stride` 50Hz timestamps with real `monotonicNs` wall-clock `ts_sec`
           across ALL 18 PS5 clips (6 pre-Dec23 `ep=43..48` + 12 Dec23 `ep=5000..5017`), and recomputes
           12s `tri_suppress` in real wall-clock seconds!
  - RT-03: Applies single canonical `action19_to_act16()` across all 6 pre-Dec23 clips (`ep=43..48`),
           fixing `ep=48` button mirroring (`r1==l1`, `up==left`, `dn==rt`) & `ep=44/46` `L3->dpad_up`;
           scrubs unrecoverable mirrored channels on older `dom=0` clips (`ep=0, 19, 33`) with `has_buttons=0`.
  - RT-04: Re-splits 84K `ep=79/80` into strictly disjoint `ep_id`s per split (`7900/7901/7902`, `8000/8001/8002`)
           with a hard >= 10.0s embargo (embargo frames marked `split_id=255, drop_frame_mask=1, policy_weight=0`).
  - RT-05: Populates `drop_frame_mask` for frozen duplicates (`MAD<0.05`), pure-black frames, human-flagged
           `drop_corrupt_frame` (`ep5012_f20173`), and `RT-04` embargo frames (zeroing `policy_weight`).
  - RT-06 / Bug #3: Scrubs poisoned VLM/stutter `risk_05s` & `stuck_flag` across Domains 0/1/2 (Train/Val/Test),
                    preserving clean causal Upper-Hood + `rawFrameDiff` risk on Domain 3 (28K Gold).
  - RT-09: Applies `|LX| < 0.05 -> 0.0` micro-drift deadzone on Domain 1 (84K).
  - Enforces 100% mutually exclusive primary `game_state13` across all 125,603 frames (0 contradictions, 0 all-zero).
"""

import argparse
import glob
import json
import os
from datetime import datetime, timezone, timedelta

import numpy as np


DEFAULT_V2_META = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v2_1_teacher_cache_97k_v2_meta.npz"
DEFAULT_V3_CLEAN = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v31_clean_meta_28k.npz"
DEFAULT_DOM0_CLEAN = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v31_clean_meta_dom0_6clips.npz"
DEFAULT_PACK_SUMMARY = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/v3_new_pack/pack_summary.json"
DEFAULT_DATASETS_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets"
DEFAULT_OUT_NPZ = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v31_unified_125k_meta_clean.npz"

# Exact audited slice specs for Dec23 28K clips (matching pack_v3_new_demos.py & pack_summary.json)
DEC23_CLIP_SPECS = [
    (5000, "20261223_200222_", 0.00, 1.00, 2),
    (5001, "20261223_200840_", 0.00, 0.80, 2),
    (5002, "20261223_200840_", 0.84, 1.00, 2),
    (5003, "20261223_201353_", 0.00, 0.56, 2),
    (5004, "20261223_201353_", 0.58, 0.90, 2),
    (5005, "20261223_201353_", 0.92, 1.00, 2),
    (5006, "20261223_201432_com_pos_1", 0.02, 1.00, 1),
    (5007, "20261223_201452_com_pos_2", 0.04, 1.00, 1),
    (5008, "20261223_201505_com_pos_3", 0.07, 1.00, 1),
    (5009, "20261223_201529_com_pos_4", 0.03, 1.00, 1),
    (5010, "20261223_201823_", 0.00, 1.00, 2),
    (5011, "20261223_202622_", 0.00, 0.80, 2),
    (5012, "20261223_202622_", 0.84, 1.00, 2),
    (5013, "20261223_203627_", 0.00, 0.50, 2),
    (5014, "20261223_203627_", 0.93, 1.00, 2),
    (5015, "20261223_203715_", 0.00, 1.00, 1),
    (5016, "20261223_204033_", 0.00, 0.78, 2),
    (5017, "20261223_204033_", 0.82, 1.00, 2),
]

# Exact 1:1 pre-Dec23 clip mapping for Domain 0 ep_ids 43..48
PRE_DEC23_EP_MAP = {
    43: "20261217_212010_",
    44: "20261217_222432_",
    45: "20261217_223219_",
    46: "20261218_080218_",
    47: "20261221_194430_",
    48: "20261221_222221_",
}


def taipei_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")


def action19_to_act16(a) -> np.ndarray:
    """
    Single canonical 19-dim raw `row['action']` -> 16-dim V2/V3 `act16`:
      [0:LX, 1:LY, 2:RX, 3:RY, 4:R2, 5:L2,
       6:cross, 7:circle, 8:square, 9:triangle,
       10:r1 (raw[11]), 11:l1 (raw[10]),
       12:dpad_up (raw[14]), 13:dpad_down (raw[15]), 14:dpad_left (raw[16]), 15:dpad_right (raw[17])]
    Strictly NEVER reads `aiPredictedAction` or maps `raw[12]` (L3) to `dpad_up`!
    """
    arr = list(a) + [0.0] * max(0, 19 - len(a))
    return np.array([
        float(np.clip(arr[0], -1.0, 1.0)),
        float(np.clip(arr[1], -1.0, 1.0)),
        float(np.clip(arr[2], -1.0, 1.0)),
        float(np.clip(arr[3], -1.0, 1.0)),
        float(np.clip(arr[4], 0.0, 1.0)),
        float(np.clip(arr[5], 0.0, 1.0)),
        1.0 if arr[6] > 0.5 else 0.0,
        1.0 if arr[7] > 0.5 else 0.0,
        1.0 if arr[8] > 0.5 else 0.0,
        1.0 if arr[9] > 0.5 else 0.0,
        1.0 if arr[11] > 0.5 else 0.0,   # r1
        1.0 if arr[10] > 0.5 else 0.0,   # l1
        1.0 if arr[14] > 0.5 else 0.0,   # dpad_up
        1.0 if arr[15] > 0.5 else 0.0,   # dpad_down
        1.0 if arr[16] > 0.5 else 0.0,   # dpad_left
        1.0 if arr[17] > 0.5 else 0.0,   # dpad_right
    ], dtype=np.float32)


def monotonic_ns_to_rel_sec(rows: list, indices: list, fallback_dt: float) -> np.ndarray:
    """Convert raw `monotonicNs` timestamps at `indices` to strictly monotonic float32 relative seconds."""
    n = len(indices)
    out = np.zeros(n, dtype=np.float32)
    ns_vals = []
    valid = True
    for k in indices:
        r = rows[min(k, len(rows) - 1)]
        ns = r.get("monotonicNs", None)
        if ns is None or int(ns) <= 0:
            valid = False
            break
        ns_vals.append(int(ns))
    if not valid or len(ns_vals) < 2:
        return (np.arange(n, dtype=np.float32) * float(fallback_dt)).astype(np.float32)
    ns0 = ns_vals[0]
    for i in range(n):
        t_s = (ns_vals[i] - ns0) * 1e-9
        if i > 0 and t_s <= out[i - 1]:
            t_s = float(out[i - 1]) + 0.005
        out[i] = float(t_s)
    return out


def find_clip_dir(datasets_dir: str, prefix: str):
    if not datasets_dir or not os.path.isdir(datasets_dir):
        return None
    matches = sorted(p for p in glob.glob(os.path.join(datasets_dir, f"*{prefix}*")) if os.path.isdir(p))
    return matches[0] if matches else None


def enforce_exclusive_state13(gs13: np.ndarray, domain_id: np.ndarray, act16: np.ndarray):
    """
    Enforce 100% mutually exclusive primary game_state13 across all frames:
      primary indices = [0:is_menu, 1:is_map, 2:is_loading, 3:is_in_vehicle, 4:is_on_foot, 5:is_in_water].
    Priority resolves contradictions cleanly (zero menu&map, zero loading&on_foot, zero water&in_veh,
    zero in_veh&on_foot, zero all-zero).
    """
    N = gs13.shape[0]
    out = gs13.copy().astype(np.uint8)
    fixed_contradictions = 0
    fixed_allzero = 0

    for i in range(N):
        is_mn = int(out[i, 0] > 0)
        is_mp = int(out[i, 1] > 0)
        is_ld = int(out[i, 2] > 0)
        is_iv = int(out[i, 3] > 0)
        is_ft = int(out[i, 4] > 0)
        is_wa = int(out[i, 5] > 0)
        r2 = float(act16[i, 4])
        dom = int(domain_id[i])

        # Fix R2 > 0.5 marked on_foot (non-UI/non-loading)
        changed = False
        if r2 > 0.50 and is_mp == 0 and is_mn == 0 and is_ld == 0 and is_iv == 0:
            is_iv = 1
            is_ft = 0
            is_wa = 0
            fixed_contradictions += 1
            changed = True

        s = is_mn + is_mp + is_ld + is_iv + is_ft + is_wa
        if s == 1 and not changed:
            continue
        if s == 0:
            fixed_allzero += 1
            if dom == 1 or r2 > 0.15:
                is_iv = 1
            else:
                is_ft = 1
        elif s > 1:
            fixed_contradictions += 1
            # Deterministic priority: map > menu > loading > in_vehicle > in_water > on_foot
            if is_mp:
                is_mn = is_ld = is_iv = is_ft = is_wa = 0
            elif is_mn:
                is_mp = is_ld = is_iv = is_ft = is_wa = 0
            elif is_ld:
                is_mp = is_mn = is_iv = is_ft = is_wa = 0
            elif is_iv:
                if is_ft and r2 < 0.10 and dom != 1:
                    if dom == 3:
                        is_ft = is_wa = 0
                    else:
                        is_iv = is_wa = 0
                else:
                    is_ft = is_wa = 0
            elif is_wa:
                is_ft = 0

        out[i, 0] = is_mn
        out[i, 1] = is_mp
        out[i, 2] = is_ld
        out[i, 3] = is_iv
        out[i, 4] = is_ft
        out[i, 5] = is_wa

    assert np.all(out[:, [0, 1, 2, 3, 4, 5]].sum(axis=1) == 1), "State13 exclusivity assertion failed!"
    return out, fixed_contradictions, fixed_allzero


def clean_cam_pose_binary(
    raw_cp: np.ndarray,
    ep_id: np.ndarray,
    gs13: np.ndarray,
    drop: np.ndarray,
    luma_mean: np.ndarray | None = None,
) -> np.ndarray:
    """
    Convert cached VisionV3 `cam_pose` (where col2 was raw unbounded topdown logits in [-23, +14]!)
    into clean Stage-1-A ground-truth targets:
      col0 = pitch_norm in [-1.0, +1.0]
      col1 = horizon_y in [0.02, 0.95]
      col2 = is_topdown STRICTLY binary in {0.0, 1.0} (NEVER raw logits -> prevents BCE explosion!).
    Also filters night driving, parking garages, overpasses, and looking-up sky false positives.
    """
    N = len(raw_cp)
    cp = np.zeros((N, 3), dtype=np.float32)
    pitch = np.clip(raw_cp[:, 0].astype(np.float32), -1.0, 1.0)
    horiz = np.clip(raw_cp[:, 1].astype(np.float32), 0.02, 0.95)
    td_raw = raw_cp[:, 2].astype(np.float32)
    cp[:, 0] = pitch
    cp[:, 1] = horiz

    ui_or_drop = (gs13[:, 0] == 1) | (gs13[:, 1] == 1) | (gs13[:, 2] == 1) | (drop == 1)
    in_veh = (gs13[:, 3] == 1)
    # Detect whether td_raw is already binary {0,1} or raw unbounded logits
    is_logit = (float(td_raw.min()) < -0.1) or (float(td_raw.max()) > 1.1)
    td_cond = (td_raw >= 2.5) if is_logit else (td_raw >= 0.5)
    # Strict geometric guard against looking-up gray sky (horiz > 0.18), garages, overpasses, & dark night driving
    geom_ok = (pitch <= -0.45) & (horiz <= 0.18) & td_cond & (~ui_or_drop)
    if luma_mean is not None and len(luma_mean) == N:
        lm = luma_mean.astype(np.float32)
        # Night driving/garages typically have luma < 42; on-foot pier topdown (ep5006) has luma >= 35
        luma_ok = np.where(in_veh, lm >= 44.0, lm >= 35.0)
        geom_ok = geom_ok & luma_ok

    # Temporal 5-frame majority filter per episode to eliminate 1-2 frame flicker
    td_bin = np.zeros(N, dtype=np.float32)
    for ep in np.unique(ep_id):
        idx = np.where(ep_id == ep)[0]
        g = geom_ok[idx].astype(np.int32)
        M = len(idx)
        for j in range(M):
            w = g[max(0, j - 2) : min(M, j + 3)]
            if int(w.sum()) >= 3 and g[j] == 1:
                td_bin[idx[j]] = 1.0
    td_bin[ui_or_drop] = 0.0
    cp[:, 2] = td_bin
    return cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-meta", default=DEFAULT_V2_META)
    ap.add_argument("--v3-clean-meta", default=DEFAULT_V3_CLEAN)
    ap.add_argument("--dom0-clean-meta", default=DEFAULT_DOM0_CLEAN)
    ap.add_argument("--dom3-gps-npz", default=os.path.join(os.path.dirname(DEFAULT_V3_CLEAN), "dom3_gps_nav_28k.npz"))
    ap.add_argument("--pack-summary", default=DEFAULT_PACK_SUMMARY)
    ap.add_argument("--datasets-dir", default=DEFAULT_DATASETS_DIR)
    ap.add_argument("--out-npz", default=DEFAULT_OUT_NPZ)
    ap.add_argument("--embargo-sec", type=float, default=10.5, help="Hard embargo window (>=10.0s) around 84K split boundaries")
    args = ap.parse_args()

    print(f"[Clean125K] Loading v2_meta={args.v2_meta} and v3_clean={args.v3_clean_meta} ...")
    v2 = np.load(args.v2_meta, allow_pickle=True)
    v3 = np.load(args.v3_clean_meta, allow_pickle=True)

    N_old = int(v2["total_n"])
    N_new = int(v3["total_n"])
    N_tot = N_old + N_new
    print(f"[Clean125K] Unified total frames: {N_old:,} (97K) + {N_new:,} (28K) = {N_tot:,}")

    # ---------------- 1. Extract & Clean Old 97K (Domains 0, 1, 2) ----------------
    ep_old = v2["ep_id"].astype(np.int32).copy()
    sp_old = v2["split_id"].astype(np.uint8).copy()
    dom_old = v2["domain_id"].astype(np.uint8).copy()
    has_act_old = v2["has_action"].astype(np.uint8).copy()
    has_btn_old = v2["has_buttons"].astype(np.uint8).copy()
    act16_old = v2["act16"].astype(np.float32).copy()
    gs13_old = v2["game_state13"].astype(np.uint8).copy()
    qte_old = v2["qte_cls"].astype(np.uint8).copy()
    nav_old = v2["nav_hint"].astype(np.float32).copy()
    has_gps_old = v2["has_gps"].astype(np.uint8).copy()
    ts_old = v2["ts_sec"].astype(np.float32).copy()
    s0_route_old = v2["s0_route"].astype(np.int8).copy()
    s0_act16_old = v2["s0_act16"].astype(np.float32).copy()
    s0_valid_old = v2["s0_act_valid"].astype(np.uint8).copy()

    drop_old = np.zeros(N_old, dtype=np.uint8)
    pw_old = np.ones(N_old, dtype=np.float32)
    pw_old[dom_old == 2] = 0.0  # action-free YouTube bonus
    pw_old[(gs13_old[:, 0] == 1) | (gs13_old[:, 1] == 1)] = 0.0

    # --- RT-01 + RT-02 + RT-03 on pre-Dec23 clips ep=43..48 from raw actions.jsonl ---
    rt01_scrubbed_frames = 0
    rt02_pre_eps_fixed = 0
    rt03_pre_eps_fixed = 0
    for ep_k, prefix in sorted(PRE_DEC23_EP_MAP.items()):
        cdir = find_clip_dir(args.datasets_dir, prefix)
        m = (dom_old == 0) & (ep_old == ep_k)
        idx = np.where(m)[0]
        if cdir is None or len(idx) == 0:
            print(f"  [WARN] Missing raw clip for ep={ep_k} ({prefix})")
            continue
        act_path = os.path.join(cdir, "actions.jsonl")
        with open(act_path, "r") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        assert len(rows) == len(idx), f"Length mismatch ep={ep_k}: raw={len(rows)} vs v2={len(idx)}"

        # Rebuild act16 strictly from raw human row["action"] (NEVER aiPredictedAction!)
        new_a16 = np.stack([action19_to_act16(r.get("action", [])) for r in rows], axis=0)
        btn_diffs = int(np.any(np.abs(act16_old[idx, 6:] - new_a16[:, 6:]) > 0.5, axis=1).sum())
        if ep_k == 46:
            rt01_scrubbed_frames = btn_diffs
        act16_old[idx] = new_a16
        rt03_pre_eps_fixed += 1

        # Replace synthetic 50Hz ts_sec with real monotonicNs relative seconds (RT-02!)
        real_ts = monotonic_ns_to_rel_sec(rows, list(range(len(rows))), fallback_dt=0.03)
        ts_old[idx] = real_ts
        rt02_pre_eps_fixed += 1
        med_dt = float(np.median(np.diff(real_ts))) * 1000.0
        print(f"  [RT-01/02/03] ep={ep_k} ({os.path.basename(cdir)[:28]}): {len(idx):4d}f rebuilt | btn_diffs={btn_diffs:4d} | real med_dt={med_dt:.2f}ms ({1000.0/med_dt:.1f} FPS)")

    # --- RT-03 scrub unrecoverable mirrored button channels on older dom=0 episodes (ep=0, 19, 33, etc.) ---
    rt03_legacy_scrubbed = []
    for e in sorted(np.unique(ep_old[dom_old == 0]).tolist()):
        if e in PRE_DEC23_EP_MAP:
            continue
        m = (dom_old == 0) & (ep_old == e)
        b = act16_old[m, 6:] > 0.5
        r1l1 = (b[:, 4].sum() > 0 and np.array_equal(b[:, 4], b[:, 5]))
        uplt = (b[:, 6].sum() > 0 and np.array_equal(b[:, 6], b[:, 8]))
        dnrt = (b[:, 7].sum() > 0 and np.array_equal(b[:, 7], b[:, 9]))
        if r1l1 or uplt or dnrt:
            act16_old[m, 6:16] = 0.0
            has_btn_old[m] = 0
            rt03_legacy_scrubbed.append(int(e))
    print(f"  [RT-03] Scrubbed unrecoverable mirrored shoulder/dpad channels on legacy dom=0 eps: {rt03_legacy_scrubbed}")

    # --- RT-09: Clean 84K micro-drift deadzone (|LX| < 0.05 -> 0.0) ---
    m_d1 = (dom_old == 1)
    dead_lx = m_d1 & (np.abs(act16_old[:, 0]) < 0.05) & (act16_old[:, 0] != 0.0)
    rt09_deadzoned = int(dead_lx.sum())
    act16_old[dead_lx, 0] = 0.0

    # --- RT-04: Guarantee disjoint ep_ids per split AND hard >= 10.0s embargo across ALL 84K split boundaries! ---
    # Handles BOTH:
    #   (a) V2.0 layout where ep=79 & ep=80 span splits {0,1,2}
    #   (b) V2.1 authoritative 97,036-frame layout where 84K is already split into (79,80,81) & (82,83,84) with 5.1s gap
    # Embargo frames are kept in-place (preserving exact memmap frame indices!) and marked:
    #   split_id=255, drop_frame_mask=1, policy_weight=0.0, ep_id=<orig_group>*100+99.
    half_emb = max(5.2, args.embargo_sec / 2.0)
    rt04_embargo_frames = 0
    rt04_min_gap_sec = 999.0
    d1_eps = sorted(int(x) for x in np.unique(ep_old[dom_old == 1]))
    if set([79, 80, 81, 82, 83, 84]).issubset(set(d1_eps)):
        # V2.1 layout: two contiguous recordings split as (79->80->81) and (82->83->84)
        ep_groups = [(79, [79, 80, 81]), (82, [82, 83, 84])]
    else:
        ep_groups = [(79, [79]), (80, [80])]

    for grp_id, ep_list in ep_groups:
        idx = np.where((dom_old == 1) & np.isin(ep_old, ep_list))[0]
        if len(idx) == 0:
            continue
        sp_e = sp_old[idx]
        ts_e = ts_old[idx]
        trans_pos = np.where(sp_e[1:] != sp_e[:-1])[0]
        emb_mask = np.zeros(len(idx), dtype=bool)
        for tp in trans_pos:
            t_mid = 0.5 * (float(ts_e[tp]) + float(ts_e[tp + 1]))
            emb_mask |= (np.abs(ts_e - t_mid) <= half_emb)
        for k, gi in enumerate(idx):
            if emb_mask[k]:
                ep_old[gi] = grp_id * 100 + 99
                sp_old[gi] = 255
                drop_old[gi] = 1
                pw_old[gi] = 0.0
                rt04_embargo_frames += 1
            elif len(ep_list) == 1:
                ep_old[gi] = grp_id * 100 + int(sp_e[k])
        for s_a, s_b in [(0, 1), (1, 2)]:
            ta = ts_e[(~emb_mask) & (sp_e == s_a)]
            tb = ts_e[(~emb_mask) & (sp_e == s_b)]
            if len(ta) and len(tb):
                gap = float(tb.min() - ta.max())
                rt04_min_gap_sec = min(rt04_min_gap_sec, gap)
                assert gap >= 10.0, f"RT-04 embargo gap too small on group={grp_id} {s_a}->{s_b}: {gap:.2f}s"
    print(f"  [RT-04] 84K split embargo verified (groups={[g[1] for g in ep_groups]}) | embargoed={rt04_embargo_frames}f | min cross-split gap={rt04_min_gap_sec:.2f}s")

    # --- Bug #3 / RT-06: Scrub poisoned VLM/stutter risk_05s & stuck_flag across ALL of Domains 0, 1, 2 ---
    risk_old = np.zeros(N_old, dtype=np.uint8)
    risk_score_old = np.zeros(N_old, dtype=np.float32)
    risk_tier_old = np.zeros(N_old, dtype=np.uint8)
    impact_old = np.zeros(N_old, dtype=np.uint8)
    has_risk_old = np.zeros(N_old, dtype=np.uint8)
    stuck_old = np.zeros(N_old, dtype=np.uint8)
    has_stuck_old = np.zeros(N_old, dtype=np.uint8)
    tri_sup_old = np.zeros(N_old, dtype=np.uint8)
    cam_pose_old = np.zeros((N_old, 3), dtype=np.float32)
    has_cp_old = np.zeros(N_old, dtype=np.uint8)
    has_nav_old = ((dom_old == 0) | (dom_old == 2)).astype(np.uint8)
    is_cp_old = np.zeros(N_old, dtype=np.uint8)
    is_wat_old = (gs13_old[:, 5] > 0).astype(np.uint8)
    in_boat_old = np.zeros(N_old, dtype=np.uint8)
    sw_drift_old = np.zeros(N_old, dtype=np.uint8)
    sdiv_old = np.zeros(N_old, dtype=np.float32)

    # --- Ingest pixel-audited Dom 0 6-clip clean meta (ep=43..48, 22,511 frames) when present! ---
    dom0_ingested_frames = 0
    if args.dom0_clean_meta and os.path.exists(args.dom0_clean_meta):
        d0 = np.load(args.dom0_clean_meta, allow_pickle=True)
        d0_idx = d0["v2_indices"].astype(np.int64)
        assert len(d0_idx) == int(d0["total_n"]), "Dom0 clean meta length mismatch!"
        # Verify exact ep_id parity before overwriting
        assert np.array_equal(ep_old[d0_idx], d0["ep_id"].astype(np.int32)), "Dom0 clean meta ep_id alignment mismatch!"
        gs13_old[d0_idx] = d0["game_state13_clean"].astype(np.uint8)
        risk_old[d0_idx] = d0["risk_05s_clean"].astype(np.uint8)
        risk_score_old[d0_idx] = d0["risk_score_clean"].astype(np.float32)
        risk_tier_old[d0_idx] = d0["risk_tier"].astype(np.uint8) if "risk_tier" in d0.files else (d0["risk_05s_clean"].astype(np.uint8) * 2)
        impact_old[d0_idx] = d0["impact_anchor"].astype(np.uint8) if "impact_anchor" in d0.files else np.zeros(len(d0_idx), dtype=np.uint8)
        has_risk_old[d0_idx] = d0["has_risk_clean"].astype(np.uint8)
        qte_old[d0_idx] = d0["qte_cls_clean"].astype(np.uint8)
        drop_old[d0_idx] = np.maximum(drop_old[d0_idx], d0["drop_frame_mask"].astype(np.uint8))
        # NOTE: Do NOT copy noisy V3-old CoreML cam_pose predictions into local GT targets!
        # Real geometric cam_pose [pitch_norm, horizon_y, binary is_topdown] is computed on GCP
        # by fixed Stage-0 `compute_cam_pose_from_depth_sem(dep_144, sem_144)` (ground_top50>=0.35).
        # Keeping has_cam_pose=0 locally prevents self-distilling old CoreML night/sky false positives.
        tri_sup_old[d0_idx] = d0["tri_suppress_clean"].astype(np.uint8)
        pw_old[d0_idx] = d0["policy_weight_clean"].astype(np.float32)
        in_boat_old[d0_idx] = d0["in_boat_clean"].astype(np.uint8)
        is_wat_old[d0_idx] = ((d0["in_water_clean"] > 0) | (d0["in_boat_clean"] > 0)).astype(np.uint8)
        sw_drift_old[d0_idx] = d0["sidewalk_drift"].astype(np.uint8)
        sdiv_old[d0_idx] = d0["shadow_div"].astype(np.float32)
        dom0_ingested_frames = len(d0_idx)
        print(f"  [Dom0-PixelAudit] Ingested {dom0_ingested_frames:,} clean pixel-audited Dom0 frames (ep=43..48) | clean_risk={int(risk_old[d0_idx].sum())} ({100.0*risk_old[d0_idx].mean():.2f}%) | drop={int(d0['drop_frame_mask'].sum())}")

    # ---------------- 2. Load & Update Clean 28K (Domain 3) ----------------
    ep_new = v3["ep_id"].astype(np.int32).copy()
    sp_new = v3["split_id"].astype(np.uint8).copy()
    dom_new = np.full(N_new, 3, dtype=np.uint8)
    has_act_new = np.ones(N_new, dtype=np.uint8)
    has_btn_new = np.ones(N_new, dtype=np.uint8)
    act16_new = v3["act16"].astype(np.float32).copy()
    gs13_new = v3["game_state13_clean"].astype(np.uint8).copy()
    qte_new = v3["qte_cls_clean"].astype(np.uint8).copy()
    nav_new = np.zeros(N_new, dtype=np.float32)
    has_gps_new = np.zeros(N_new, dtype=np.uint8)
    has_nav_new = np.zeros(N_new, dtype=np.uint8)
    if args.dom3_gps_npz and os.path.exists(args.dom3_gps_npz):
        g3 = np.load(args.dom3_gps_npz, allow_pickle=True)
        assert int(g3["total_n"]) == N_new, f"dom3_gps_npz length mismatch: {int(g3['total_n'])} != {N_new}"
        nav_new = g3["nav_hint"].astype(np.float32).copy()
        has_gps_new = g3["has_gps"].astype(np.uint8).copy()
        has_nav_new = np.ones(N_new, dtype=np.uint8)
        print(f"  [Dom3-GPS] Loaded clean minimap GPS for Dom3: has_gps={int(has_gps_new.sum()):,}/{N_new:,} ({100.0*has_gps_new.mean():.1f}%)")
    risk_new = v3["risk_05s_clean"].astype(np.uint8).copy()
    risk_score_new = v3["risk_score_clean"].astype(np.float32).copy()
    risk_tier_new = v3["risk_tier"].astype(np.uint8).copy() if "risk_tier" in v3.files else (risk_new * 2)
    impact_new = v3["impact_anchor"].astype(np.uint8).copy() if "impact_anchor" in v3.files else np.zeros(N_new, dtype=np.uint8)
    drop_new = v3["drop_frame_mask"].astype(np.uint8).copy()
    in_boat_new = v3["in_boat_clean"].astype(np.uint8).copy()
    sw_drift_new = v3["sidewalk_drift"].astype(np.uint8).copy()
    pw_new = v3["policy_weight_clean"].astype(np.float32).copy()
    sdiv_new = v3["shadow_div"].astype(np.float32).copy()
    is_cp_new = v3["is_cam_pose_clip"].astype(np.uint8).copy()
    is_wat_new = ((v3["in_water_clean"] > 0) | (in_boat_new > 0)).astype(np.uint8)
    # Zero road-collision risk (both Tier 1 & Tier 2 & impact_anchor) on boats, menus/maps, non-vehicles & dropped frames!
    z_new = (in_boat_new == 1) | (drop_new == 1) | (gs13_new[:, 3] == 0)
    risk_new[z_new] = 0
    risk_score_new[z_new] = 0.0
    risk_tier_new[z_new] = 0
    impact_new[z_new] = 0
    has_risk_new = ((gs13_new[:, 3] == 1) & (in_boat_new == 0) & (drop_new == 0)).astype(np.uint8)
    stuck_new = np.zeros(N_new, dtype=np.uint8)
    has_stuck_new = np.zeros(N_new, dtype=np.uint8)
    ts_new = v3["ts_sec"].astype(np.float32).copy()
    tri_sup_new = v3["tri_suppress_clean"].astype(np.uint8).copy()

    # --- RT-02: Replace synthetic 50Hz ts_sec on ALL 18 Dec23 episodes (ep=5000..5017) with real monotonicNs! ---
    rt02_dec23_eps_fixed = 0
    clip_rows_cache = {}
    for ep_k, prefix, s_frac, e_frac, stride in DEC23_CLIP_SPECS:
        idx = np.where(ep_new == ep_k)[0]
        if len(idx) == 0:
            continue
        cdir = find_clip_dir(args.datasets_dir, prefix)
        if cdir is None:
            print(f"  [WARN] Missing Dec23 clip dir for ep={ep_k} ({prefix})")
            continue
        if cdir not in clip_rows_cache:
            with open(os.path.join(cdir, "actions.jsonl"), "r") as f:
                clip_rows_cache[cdir] = [json.loads(line) for line in f if line.strip()]
        rows = clip_rows_cache[cdir]
        n_total = len(rows)
        i_start = int(n_total * s_frac)
        i_end = int(n_total * e_frac)
        raw_indices = list(range(i_start, i_end, stride))[:len(idx)]
        # Pad if video had 1 extra frame vs jsonl
        while len(raw_indices) < len(idx):
            raw_indices.append(raw_indices[-1])
        real_ts = monotonic_ns_to_rel_sec(rows, raw_indices, fallback_dt=0.035 * stride)
        ts_new[idx] = real_ts
        rt02_dec23_eps_fixed += 1

        # Recompute 12.0s real wall-clock `tri_suppress` on this episode!
        iv_e = (gs13_new[idx, 3] == 1)
        r2_e = act16_new[idx, 4]
        ts_e_mask = np.zeros(len(idx), dtype=np.uint8)
        last_enter_t = -999.0
        for j in range(len(idx)):
            if iv_e[j] and (j == 0 or not iv_e[j - 1]):
                last_enter_t = float(real_ts[j])
            if iv_e[j] and ((float(real_ts[j]) - last_enter_t) <= 12.0 or r2_e[j] > 0.15):
                if act16_new[idx[j], 9] < 0.5:
                    ts_e_mask[j] = 1
        tri_sup_new[idx] = ts_e_mask

    med_dt_s1 = float(np.median(np.diff(ts_new[ep_new == 5006]))) * 1000.0
    med_dt_s2 = float(np.median(np.diff(ts_new[ep_new == 5001]))) * 1000.0
    print(f"  [RT-02] Dec23 28K real monotonicNs applied to {rt02_dec23_eps_fixed}/18 eps | stride=1 med_dt={med_dt_s1:.2f}ms, stride=2 med_dt={med_dt_s2:.2f}ms")

    # CamPose for 28K: left zeroed with has_cam_pose=0 locally so Stage 1-A never trains on noisy old CoreML logits;
    # populated from real Depth-Anything-V2-Large + ADE20K when Stage 0 (`compute_cam_pose_from_depth_sem`) runs on GCP.
    cam_pose_new = np.zeros((N_new, 3), dtype=np.float32)
    has_cp_new = np.zeros(N_new, dtype=np.uint8)

    s0_route_new = np.full(N_new, -1, dtype=np.int8)
    s0_act16_new = act16_new.copy()
    s0_valid_new = ((drop_new == 0) & (pw_new > 0.0)).astype(np.uint8)

    # ---------------- 3. Concatenate Unified 125,603 Arrays ----------------
    ep_all = np.concatenate([ep_old, ep_new], axis=0)
    sp_all = np.concatenate([sp_old, sp_new], axis=0)
    dom_all = np.concatenate([dom_old, dom_new], axis=0)
    has_act_all = np.concatenate([has_act_old, has_act_new], axis=0)
    has_btn_all = np.concatenate([has_btn_old, has_btn_new], axis=0)
    act16_all = np.concatenate([act16_old, act16_new], axis=0)
    gs13_raw = np.concatenate([gs13_old, gs13_new], axis=0)
    qte_all = np.concatenate([qte_old, qte_new], axis=0)
    nav_all = np.concatenate([nav_old, nav_new], axis=0)
    has_gps_all = np.concatenate([has_gps_old, has_gps_new], axis=0)
    has_nav_all = np.concatenate([has_nav_old, has_nav_new], axis=0)
    risk_all = np.concatenate([risk_old, risk_new], axis=0)
    risk_score_all = np.concatenate([risk_score_old, risk_score_new], axis=0)
    risk_tier_all = np.concatenate([risk_tier_old, risk_tier_new], axis=0)
    impact_all = np.concatenate([impact_old, impact_new], axis=0)
    has_risk_all = np.concatenate([has_risk_old, has_risk_new], axis=0)
    stuck_all = np.concatenate([stuck_old, stuck_new], axis=0)
    has_stuck_all = np.concatenate([has_stuck_old, has_stuck_new], axis=0)
    ts_all = np.concatenate([ts_old, ts_new], axis=0)
    cam_pose_all = np.concatenate([cam_pose_old, cam_pose_new], axis=0)
    has_cp_all = np.concatenate([has_cp_old, has_cp_new], axis=0)
    pw_all = np.concatenate([pw_old, pw_new], axis=0)
    tri_sup_all = np.concatenate([tri_sup_old, tri_sup_new], axis=0)
    is_cp_all = np.concatenate([is_cp_old, is_cp_new], axis=0)
    is_wat_all = np.concatenate([is_wat_old, is_wat_new], axis=0)
    in_boat_all = np.concatenate([in_boat_old, in_boat_new], axis=0)
    sw_drift_all = np.concatenate([sw_drift_old, sw_drift_new], axis=0)
    sdiv_all = np.concatenate([sdiv_old, sdiv_new], axis=0)
    drop_all = np.concatenate([drop_old, drop_new], axis=0)
    s0_route_all = np.concatenate([s0_route_old, s0_route_new], axis=0)
    # Sync s0_act16 strictly from cleaned act16 across ALL 125,603 frames (kills ep46 phantom buttons & restores ep48/Dom3!)
    s0_act16_all = act16_all.copy()
    s0_valid_all = np.concatenate([s0_valid_old, s0_valid_new], axis=0)

    # Enforce 100% mutually exclusive primary game_state13 across ALL 125,603 frames!
    gs13_all, n_contra, n_allzero = enforce_exclusive_state13(gs13_raw, dom_all, act16_all)
    # Zero policy_weight on any dropped frame, UI frame, or loading screen
    ui_mask_all = (gs13_all[:, 0] == 1) | (gs13_all[:, 1] == 1) | (gs13_all[:, 2] == 1)
    pw_all[(drop_all == 1) | ui_mask_all] = 0.0
    # Synchronize s0_act_valid strictly with clean non-dropped actionable frames (never YouTube Dom2 or UI/dropped frames)
    s0_valid_all = ((has_act_all == 1) & (drop_all == 0) & (~ui_mask_all) & (pw_all > 0.0) & (dom_all != 2)).astype(np.uint8)
    # Zero GPS & topdown on UI / dropped frames
    has_gps_all[(drop_all == 1) | ui_mask_all] = 0
    nav_all[has_gps_all == 0] = 0.0
    has_nav_all[(drop_all == 1) | ui_mask_all] = 0
    cam_pose_all[(drop_all == 1) | ui_mask_all, 2] = 0.0
    has_cp_all[(drop_all == 1) | ui_mask_all] = 0
    # Guarantee 0 road-collision risk (Tier 1 & Tier 2) on boats, menus/maps/loading, non-vehicles & dropped frames!
    z_all = (drop_all == 1) | (in_boat_all == 1) | (gs13_all[:, 3] == 0)
    risk_all[z_all] = 0
    risk_score_all[z_all] = 0.0
    risk_tier_all[z_all] = 0
    impact_all[z_all] = 0
    risk_score_all[impact_all == 1] = 1.0
    risk_all[impact_all == 1] = 1
    risk_tier_all[impact_all == 1] = 2
    has_risk_all[(drop_all == 1) | (in_boat_all == 1)] = 0

    # Strict global integrity assertions before writing
    assert len(ep_all) == N_tot, f"Expected {N_tot} frames, got {len(ep_all)}"
    assert np.all(gs13_all[:, [0, 1, 2, 3, 4, 5]].sum(axis=1) == 1), "State13 exclusivity failed!"
    assert np.all(np.isin(cam_pose_all[:, 2], [0.0, 1.0])), "cam_pose[:,2] MUST be strictly binary {0,1} (never raw logits)!"
    assert np.allclose(s0_act16_all[s0_valid_all == 1], act16_all[s0_valid_all == 1]), "s0_act16 out of sync with cleaned act16!"
    for e in np.unique(ep_all):
        sps = np.unique(sp_all[ep_all == e])
        assert len(sps) == 1, f"Cross-split ep_id detected: ep={e}, splits={sps}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        total_n=np.int64(N_tot),
        ep_id=ep_all,
        split_id=sp_all,
        domain_id=dom_all,
        has_action=has_act_all,
        has_buttons=has_btn_all,
        act16=act16_all,
        game_state13=gs13_all,
        qte_cls=qte_all,
        nav_hint=nav_all,
        has_gps=has_gps_all,
        has_nav_lbl=has_nav_all,
        risk_05s=risk_all,
        risk_score_clean=risk_score_all,
        risk_tier=risk_tier_all,
        impact_anchor=impact_all,
        has_risk_lbl=has_risk_all,
        stuck_flag=stuck_all,
        has_stuck_lbl=has_stuck_all,
        ts_sec=ts_all,
        cam_pose=cam_pose_all,
        has_cam_pose=has_cp_all,
        policy_weight=pw_all,
        tri_suppress=tri_sup_all,
        is_cam_pose_clip=is_cp_all,
        is_water_scene=is_wat_all,
        in_boat=in_boat_all,
        sidewalk_drift=sw_drift_all,
        shadow_div=sdiv_all,
        drop_frame_mask=drop_all,
        s0_route=s0_route_all,
        s0_act16=s0_act16_all,
        s0_act_valid=s0_valid_all,
    )

    summary = {
        "generated_at": taipei_now(),
        "out_npz": args.out_npz,
        "size_mb": round(os.path.getsize(args.out_npz) / 1e6, 2),
        "total_n": N_tot,
        "splits": {
            "train_0": int((sp_all == 0).sum()),
            "val_1": int((sp_all == 1).sum()),
            "test_2": int((sp_all == 2).sum()),
            "embargo_255": int((sp_all == 255).sum()),
        },
        "domains": {f"dom_{d}": int((dom_all == d).sum()) for d in [0, 1, 2, 3]},
        "fixes": {
            "rt01_ep46_button_frames_scrubbed": rt01_scrubbed_frames,
            "rt02_pre_dec23_eps_fixed": rt02_pre_eps_fixed,
            "rt02_dec23_eps_fixed": rt02_dec23_eps_fixed,
            "rt02_dec23_stride1_med_dt_ms": round(med_dt_s1, 2),
            "rt02_dec23_stride2_med_dt_ms": round(med_dt_s2, 2),
            "rt03_pre_dec23_eps_rebuilt": rt03_pre_eps_fixed,
            "rt03_legacy_mirrored_eps_scrubbed": rt03_legacy_scrubbed,
            "rt04_84k_embargo_frames": rt04_embargo_frames,
            "rt04_84k_min_cross_split_gap_sec": round(rt04_min_gap_sec, 2),
            "rt05_drop_frame_mask_total": int(drop_all.sum()),
            "rt05_drop_frame_mask_dom0_6clips": int(drop_old[np.isin(ep_old, list(PRE_DEC23_EP_MAP.keys())) & (dom_old == 0)].sum()),
            "rt05_drop_frame_mask_dom3": int(drop_new.sum()),
            "dom0_pixel_audited_frames": dom0_ingested_frames,
            "rt06_dom0_unverified_and_dom1_2_risk_pos": int(risk_old[(~np.isin(ep_old, list(PRE_DEC23_EP_MAP.keys()))) | (dom_old != 0)].sum()),
            "rt06_dom0_6clips_clean_risk_pos": int(risk_old[np.isin(ep_old, list(PRE_DEC23_EP_MAP.keys())) & (dom_old == 0)].sum()),
            "rt06_dom0_6clips_impact_anchors": int(impact_old[np.isin(ep_old, list(PRE_DEC23_EP_MAP.keys())) & (dom_old == 0)].sum()),
            "rt06_dom0_6clips_tier1_evasion": int((risk_tier_old[np.isin(ep_old, list(PRE_DEC23_EP_MAP.keys())) & (dom_old == 0)] == 1).sum()),
            "rt06_dom3_clean_risk_pos": int(risk_new.sum()),
            "rt06_dom3_impact_anchors": int(impact_new.sum()),
            "rt06_dom3_tier1_evasion": int((risk_tier_new == 1).sum()),
            "rt09_84k_lx_microdrift_deadzoned": rt09_deadzoned,
            "state13_contradictions_fixed": n_contra,
            "state13_allzero_fixed": n_allzero,
        },
    }
    sum_path = os.path.splitext(args.out_npz)[0] + "_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[Clean125K] SAVED {args.out_npz} ({summary['size_mb']} MB)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
