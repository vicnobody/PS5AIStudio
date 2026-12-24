#!/usr/bin/env python3
"""
V3.1 Stratified Curriculum Interleaving Batch Sampler (`v31_stratified_sampler.py`).

Yields fixed-quota interleaved batches across 5 semantic buckets (zero catastrophic forgetting,
zero domain clustering, strict exclusion of `drop_frame_mask == 1` & embargo frames):
  - Bucket 0 (`ps5_clean_drive`):  40% in Epochs 1-4  -> ramps to 25-27% in Epochs 5-14
  - Bucket 1 (`web_84k_drive`):    25% in Epochs 1-4  -> ramps to 18-20% in Epochs 5-14
  - Bucket 2 (`hard_edge`):        15% in Epochs 1-4  -> ramps to 30-35% in Epochs 5-14!
                                   (crash recovery, cam_pose RY, high DAgger shadow_div,
                                    high policy_weight >= 2.5, risk_05s == 1, sidewalk_drift)
  - Bucket 3 (`on_foot_qte`):      10% across all epochs (on_foot == 1 or qte_cls > 0)
  - Bucket 4 (`water_menu_neg`):   10% across all epochs (in_water, in_boat, is_map, is_menu)

Compatible with PyTorch `DataLoader(dataset, batch_sampler=sampler)` AND standalone metadata dicts/NPZs.
"""

import math
from typing import Dict, Iterator, List, Optional

import numpy as np
from torch.utils.data import Sampler


BUCKET_NAMES = [
    "ps5_clean_drive",
    "web_84k_drive",
    "hard_edge",
    "on_foot_qte",
    "water_menu_neg",
]


def _compute_quotas(batch_size: int, epoch: int, total_epochs: int = 14) -> List[int]:
    """
    Compute exact integer per-batch counts summing to `batch_size`.
      - Epochs 1..4:  [40%, 25%, 15%, 10%, 10%]
      - Epochs 5..14: hard_edge smoothly ramps from 30% (epoch 5) to 35% (epoch 14),
                      borrowing cleanly from ps5_clean_drive & web_84k_drive while keeping
                      on_foot_qte (10%) and water_menu_neg (10%) steady.
    """
    if epoch <= 4:
        ratios = [0.40, 0.25, 0.15, 0.10, 0.10]
    else:
        frac = min(1.0, max(0.0, (epoch - 5) / float(max(1, total_epochs - 5))))
        hard = 0.30 + 0.05 * frac  # 0.30 -> 0.35
        rem = 1.0 - hard - 0.20    # split between ps5_clean (60%) & 84k (40%)
        ratios = [rem * 0.60, rem * 0.40, hard, 0.10, 0.10]

    raw = [r * batch_size for r in ratios]
    counts = [int(math.floor(x)) for x in raw]
    rem_slots = batch_size - sum(counts)
    # Assign remainder slots by largest fractional part
    frac_order = sorted(range(len(raw)), key=lambda i: -(raw[i] - counts[i]))
    for idx in frac_order[:rem_slots]:
        counts[idx] += 1
    assert sum(counts) == batch_size
    return counts


class StratifiedCurriculumBatchSampler(Sampler[List[int]]):
    """
    PyTorch `BatchSampler` yielding fixed-quota interleaved batches of dataset indices (`0..len(dataset)-1`)
    strictly excluding any sample whose underlying frame has `drop_frame_mask == 1` or `split_id == 255`.
    """

    def __init__(
        self,
        dataset=None,
        batch_size: int = 32,
        samples_per_epoch: int = 56000,
        total_epochs: int = 14,
        seed: int = 42,
        meta: Optional[Dict[str, np.ndarray]] = None,
        valid_indices: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.total_epochs = int(total_epochs)
        self.seed = int(seed)
        self.epoch = 1

        if dataset is not None:
            v_idx = np.asarray(dataset.valid_idx, dtype=np.int64)
            dom = np.asarray(dataset.domain)
            gs13 = np.asarray(dataset.state13)
            pw = np.asarray(dataset.policy_weight)
            risk = np.asarray(dataset.risk05)
            has_risk = np.asarray(dataset.has_risk_lbl)
            qte = np.asarray(dataset.qte)
            is_cp = np.asarray(dataset.is_cam_pose_clip)
            is_wat = np.asarray(dataset.is_water_scene)
            drop_mask = np.asarray(getattr(dataset, "drop_frame_mask", np.zeros(len(dom), dtype=np.uint8)))
            in_boat = np.asarray(getattr(dataset, "in_boat", np.zeros(len(dom), dtype=np.uint8)))
            sw_drift = np.asarray(getattr(dataset, "sidewalk_drift", np.zeros(len(dom), dtype=np.uint8)))
            sdiv = np.asarray(getattr(dataset, "shadow_div", np.zeros(len(dom), dtype=np.float32)))
            sp = np.asarray(dataset.split_id)
        elif meta is not None:
            dom = np.asarray(meta["domain_id"])
            N = len(dom)
            v_idx = np.asarray(valid_indices, dtype=np.int64) if valid_indices is not None else np.arange(N, dtype=np.int64)
            gs13 = np.asarray(meta["game_state13"])
            pw = np.asarray(meta.get("policy_weight", np.ones(N, dtype=np.float32)))
            risk = np.asarray(meta.get("risk_05s", np.zeros(N, dtype=np.uint8)))
            has_risk = np.asarray(meta.get("has_risk_lbl", np.zeros(N, dtype=np.uint8)))
            qte = np.asarray(meta.get("qte_cls", np.zeros(N, dtype=np.uint8)))
            is_cp = np.asarray(meta.get("is_cam_pose_clip", np.zeros(N, dtype=np.uint8)))
            is_wat = np.asarray(meta.get("is_water_scene", (gs13[:, 5] > 0).astype(np.uint8)))
            drop_mask = np.asarray(meta.get("drop_frame_mask", np.zeros(N, dtype=np.uint8)))
            in_boat = np.asarray(meta.get("in_boat", np.zeros(N, dtype=np.uint8)))
            sw_drift = np.asarray(meta.get("sidewalk_drift", np.zeros(N, dtype=np.uint8)))
            sdiv = np.asarray(meta.get("shadow_div", np.zeros(N, dtype=np.float32)))
            sp = np.asarray(meta.get("split_id", np.zeros(N, dtype=np.uint8)))
        else:
            raise ValueError("Provide either `dataset` or `meta` to StratifiedCurriculumBatchSampler")

        # Build 5 buckets of DATASET-LOCAL positions (0..len(v_idx)-1), strictly excluding drop_frame_mask==1 & embargo!
        self.buckets: List[List[int]] = [[] for _ in range(5)]
        self.excluded_dropped = 0

        for ds_pos, gi in enumerate(v_idx.tolist()):
            if int(drop_mask[gi]) == 1 or int(sp[gi]) == 255:
                self.excluded_dropped += 1
                continue
            d = int(dom[gi])
            is_menu = int(gs13[gi, 0] > 0)
            is_map = int(gs13[gi, 1] > 0)
            is_load = int(gs13[gi, 2] > 0)
            is_iv = int(gs13[gi, 3] > 0)
            is_ft = int(gs13[gi, 4] > 0)
            is_w = int(gs13[gi, 5] > 0)
            boat = int(in_boat[gi] > 0)
            q = int(qte[gi] > 0)
            cp = int(is_cp[gi] > 0)
            rk = int(has_risk[gi] > 0 and risk[gi] > 0)
            sw = int(sw_drift[gi] > 0)
            hard_flag = (cp == 1) or (rk == 1) or (sw == 1) or (float(sdiv[gi]) > 0.25) or (float(pw[gi]) >= 2.5)

            if is_menu or is_map or is_load or is_w or boat or (int(is_wat[gi]) == 1 and d != 1):
                self.buckets[4].append(ds_pos)  # water / boat / menu / map negatives
            elif hard_flag:
                self.buckets[2].append(ds_pos)  # hard edge cases (crash/top-down/DAgger/sidewalk)
            elif q or is_ft:
                self.buckets[3].append(ds_pos)  # on-foot / QTE
            elif d == 1:
                self.buckets[1].append(ds_pos)  # 84K public driving
            else:
                self.buckets[0].append(ds_pos)  # PS5 clean driving

        self.bucket_arrays = [np.asarray(b, dtype=np.int64) for b in self.buckets]
        self.all_active = np.concatenate([a for a in self.bucket_arrays if len(a) > 0]) if any(len(a) > 0 for a in self.bucket_arrays) else np.zeros(0, dtype=np.int64)
        if len(self.all_active) == 0:
            raise RuntimeError("StratifiedCurriculumBatchSampler has 0 active non-dropped samples!")

        self.num_batches = max(1, int(samples_per_epoch) // self.batch_size)

    def set_epoch(self, epoch: int):
        self.epoch = max(1, int(epoch))

    def get_quotas(self, epoch: Optional[int] = None) -> Dict[str, int]:
        ep = self.epoch if epoch is None else int(epoch)
        qs = _compute_quotas(self.batch_size, ep, self.total_epochs)
        return {BUCKET_NAMES[i]: qs[i] for i in range(5)}

    def get_bucket_sizes(self) -> Dict[str, int]:
        return {BUCKET_NAMES[i]: int(len(self.bucket_arrays[i])) for i in range(5)}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        quotas = _compute_quotas(self.batch_size, self.epoch, self.total_epochs)

        # Prepare infinite-cycle shuffled pointers per bucket (graceful fallback if any bucket empty)
        pools = []
        ptrs = []
        for bi in range(5):
            arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
            shuf = arr[rng.permutation(len(arr))]
            pools.append(shuf)
            ptrs.append(0)

        for _ in range(self.num_batches):
            batch: List[int] = []
            for bi, q in enumerate(quotas):
                if q <= 0:
                    continue
                pool = pools[bi]
                p = ptrs[bi]
                need = q
                while need > 0:
                    avail = len(pool) - p
                    if avail == 0:
                        arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
                        pool = arr[rng.permutation(len(arr))]
                        pools[bi] = pool
                        p = 0
                        avail = len(pool)
                    take = min(need, avail)
                    batch.extend(pool[p:p + take].tolist())
                    p += take
                    need -= take
                ptrs[bi] = p
            rng.shuffle(batch)
            yield batch


if __name__ == "__main__":
    # Built-in quick self-test on unified 125K NPZ if present
    import os
    npz_p = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v31_unified_125k_meta_clean.npz"
    if os.path.exists(npz_p):
        m = dict(np.load(npz_p, allow_pickle=True))
        tr_idx = np.where((m["split_id"] == 0) & (m["has_action"] == 1))[0]
        s = StratifiedCurriculumBatchSampler(meta=m, valid_indices=tr_idx, batch_size=32, samples_per_epoch=3200, total_epochs=14)
        print("Bucket sizes (Train):", s.get_bucket_sizes(), "| excluded_dropped:", s.excluded_dropped)
        for ep in (1, 5, 14):
            s.set_epoch(ep)
            print(f"  Epoch {ep:2d} quotas (bs=32):", s.get_quotas())
            b0 = next(iter(s))
            g_ids = tr_idx[b0]
            assert np.all(m["drop_frame_mask"][g_ids] == 0), "Dropped frame leaked into batch!"
            assert np.all(m["split_id"][g_ids] == 0), "Non-train frame leaked into batch!"
        print("Self-test PASS!")
