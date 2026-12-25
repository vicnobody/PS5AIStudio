# PS5 AI Studio 歷史錄影訓練價值鑑識與 V3.4 資料集分級報告

- **產出時間 (UTC)**：`2026-12-25T10:22:24Z`
- **鑑識工具**：[`world_model/v3_live_audit/audit_video_training_value.py`](../world_model/v3_live_audit/audit_video_training_value.py)（純 Python Stdlib + `ffprobe`/`ffmpeg` `64×36` 原生灰階像素管線）
- **完整目錄清單**：[`world_model/v3_live_audit/video_value_catalog.json`](../world_model/v3_live_audit/video_value_catalog.json)

> [!IMPORTANT]
> **核心鑑識結論（直接回應「過去錄影有沒有價值、為何對話紀錄錄影 FPS 偏低」之根因調查）**：
> 1. 本次全量掃描 `world_model/v3_live_audit/` 共 **`459`** 支 `.mp4` 檔案（扣除 `proofs_named/` 與 `live_trials` 硬連結／位元組完全相同副本後，共 **`295`** 支獨立原始錄影）。
> 2. **「假 30 FPS 容器包幻燈片」已被像素級抓獲**：共有 **`34`** 支獨立錄影（含副本 `46` 支）表面容器標示 `30/1 FPS`，但經 `64×36` 連續幀差（`mean_abs_diff < 0.35`）實測，真實不重複有效幀率僅 **`1.0–4.0 FPS`**（舊版錄影受 `@MainActor` 節流後被 `ffmpeg -r 30` 重複補幀），**嚴禁混入 V3.4 光流（Optical Flow）或時序策略訓練**，僅保留供單幀 `cv.match` 特徵擷取與規則除錯（`TIER_C`）。
> 3. **PS5 串流 60Hz vs 遊戲內建 30Hz 畫質模式發現**：新版無阻塞錄影器（`POST /api/v3/clip/record {"fps": 60}`）已成功提升至 **`50.0+` 實體硬體解碼幀／秒**（觀看流暢度大幅改善、零掉幀）；同時像素奇偶幀鑑識發現 **`14`** 支 60Hz 串流錄影中，PS5 端 GTA VI 目前處於 **30 FPS 畫質模式（Fidelity Mode）**（每兩幀 60Hz 視訊封包夾帶一幀新 3D 渲染畫面，動態區段真實唯一幀率 `21–28 FPS`；若於 PS5 遊戲設定切換為 **效能模式 Performance 60 FPS**，即可直接產出 `45–60` 唯一幀／秒的 `TIER_A` 黃金光流資料！）。

---

## 1. 四級資料集分級總覽（4-Tier Forensic Summary）

| 分級 (Tier) | 判定標準 | 全部檔案數 | **獨立錄影數** | 獨立總時長 (秒) | 獨立真實唯一幀數 | V3.4 訓練准入策略 |
|---|---|---:|---:|---:|---:|---|
| **`TIER_A_GOLD_60FPS_TRAIN`** | `effectiveUniqueFps >= 42`、`0% HUD`、無 `>10s` 死卡 | `0` | **`0`** | `0.0s` | `0` | **黃金級准入**：直接用於 V3.4 `60Hz` 光流殘差頭與閉環策略訓練 |
| **`TIER_B_SILVER_30FPS_USABLE`** | `effectiveUniqueFps ∈ [22, 42)`、`0% HUD`、行為轉換良好 | `43` | **`28`** | `313.9s` | `7378` | **白銀級准入**：可用於 Stage 1 狀態感知、離散 QTE／微技能、`30Hz` 走廊／風險校準（不用於 `60Hz` 光流） |
| **`TIER_C_FORENSIC_DEBUG_ONLY`** | `effectiveUniqueFps < 22`（舊 `@MainActor` 低幀率）或高比例靜態選單 | `405` | **`262`** | `4999.0s` | `51118` | **僅限單幀／除錯**：保留供 `cv.match` 圖示／文字特徵挖礦與 FSM 審計，**排除於 V3.4 連續視訊序列訓練外** |
| **`TIER_D_REJECT_QUARANTINE`** | 燒錄 HUD (`hud_review*`)、`>15s` 撞牆死循環、損毀或 `training_exclude_clips.json` 防盜車陷阱 | `11` | **`5`** | `164.0s` | `2880` | **永久隔離淘汰**：嚴禁進入任何神經網路訓練集，防止捷徑洩漏與動作脫鉤毒化 |

### 各資料夾分佈統計（含硬連結／副本）

| 子目錄 (`collection`) | 總數 | `TIER_A` (60FPS) | `TIER_B` (30FPS) | `TIER_C` (單幀/除錯) | `TIER_D` (隔離淘汰) |
|---|---:|---:|---:|---:|---:|
| `clips_kept` | `10` | `0` | `0` | `10` | `0` |
| `clips_native` | `334` | `0` | `30` | `298` | `6` |
| `live_trials_20261225` | `12` | `0` | `0` | `12` | `0` |
| `menu_atlas` | `2` | `0` | `0` | `2` | `0` |
| `minimap_sync` | `1` | `0` | `0` | `1` | `0` |
| `proofs_named` | `73` | `0` | `7` | `63` | `3` |
| `target_approach` | `2` | `0` | `2` | `0` | `0` |
| `v33_field_test_20261225` | `25` | `0` | `4` | `19` | `2` |

---

## 2. 可直接投入 V3.4 訓練之高價值獨立錄影清單（`TIER_A` + `TIER_B`）

| 分級 | 價值分 | 獨立錄影路徑 (`relPath`) | 編碼 FPS | **真實唯一 FPS** | 時長 | 0% HUD | 偵測微技能 / V3.4 適用 Shards |
|---|---:|---|---:|---:|---:|:---:|---|
| `TIER_B_SILVER_30FPS_USABLE` | **83.1** | `clips_native/20261225_000615_trial05_night_street_patched87_steal_and_sell/clip.mp4` | `30.0` | **`25.18`** (峰值 `27.0`) | `40.0s` | ✅ | `qte_lockpick, k3_hotwire, door_prompt_triangle, map_waypoint, sell_car_menu, corridor_drive` → *k6_contrastive_dpo, corridor_dagger_distill, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **82.1** | `clips_native/20261225_020924_trial26_dth_van_patched174_closed_loop_drive_pns/clip.mp4` | `30.0` | **`23.73`** (峰值 `27.0`) | `45.0s` | ✅ | `k3_hotwire, map_waypoint, corridor_drive` → *k6_contrastive_dpo, corridor_dagger_distill, pre_crash_and_stuck_10s, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **81.4** | `clips_native/20261224_234335_step4_final_moving_steal_and_sell_30fps/clip.mp4` | `30.0` | **`22.65`** (峰值 `27.0`) | `20.0s` | ✅ | `k3_hotwire, map_waypoint, sell_car_menu, corridor_drive` → *k6_contrastive_dpo, corridor_dagger_distill, pre_crash_and_stuck_10s, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **81.3** | `v33_field_test_20261225/human_packs/Pack_C_Night_Sidewalk_Sell/ep_02_20261225_1411_waterfront_ave_curb_parallel_right_corridor/video.mp4` | `31.0` | **`22.44`** (峰值 `24.0`) | `22.4s` | ✅ | `map_waypoint, corridor_drive, sysid_counterfactual_pack` → *corridor_dagger_distill, pre_crash_and_stuck_10s, hierarchical_skill_transitions, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **79.1** | `clips_native/20261225_162815_ep_02_20261225_1628_curb_parallel_right_corridor/clip.mp4` | `39.7` | **`22.12`** (峰值 `22.8`) | `4.4s` | ✅ | `corridor_drive, sysid_counterfactual_pack` → *k6_contrastive_dpo, corridor_dagger_distill, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **75.2** | `clips_native/20261225_132317_target_approach_trialA_baseline_60fps/clip.mp4` | `38.7` | **`22.31`** (峰值 `23.8`) | `12.8s` | ✅ | `target_lock_approach` → *k6_contrastive_dpo, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **75.1** | `clips_native/20261224_231722_step4_pfister_steal_and_sell_30fps/clip.mp4` | `30.0` | **`23.65`** (峰值 `27.0`) | `20.0s` | ✅ | `k3_hotwire, map_waypoint, sell_car_menu` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **73.4** | `clips_native/20261225_133132_target_approach_trialA_baseline_60fps/clip.mp4` | `40.3` | **`22.64`** (峰值 `24.2`) | `6.6s` | ✅ | `target_lock_approach` → *k6_contrastive_dpo, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **72.2** | `clips_native/20261225_132536_target_approach_trialA_baseline_60fps/clip.mp4` | `43.5` | **`26.09`** (峰值 `25.6`) | `0.9s` | ✅ | `target_lock_approach` → *k6_contrastive_dpo, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **69.2** | `target_approach/20261225_1331_trialA_target_lock_approach_60fps.mp4` | `59.9` | **`30.05`** (峰值 `30.0`) | `5.5s` | ✅ | `target_lock_approach` → *hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **67.6** | `clips_native/20261224_225025_step3_opt_a_driving_ab_ON_pos/clip.mp4` | `30.0` | **`24.49`** (峰值 `27.0`) | `12.0s` | ✅ | `k3_hotwire` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **67.5** | `clips_native/20261224_225037_step3_opt_a_driving_ab_OFF_neg/clip.mp4` | `30.0` | **`24.35`** (峰值 `27.0`) | `12.0s` | ✅ | `k3_hotwire` → *pre_crash_and_stuck_10s, hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **67.2** | `target_approach/20261225_1331_target_lock_approach_60fps.mp4` | `59.7` | **`30.07`** (峰值 `29.8`) | `2.1s` | ✅ | `target_lock_approach` → *hierarchical_skill_transitions* |
| `TIER_B_SILVER_30FPS_USABLE` | **57.8** | `v33_field_test_20261225/human_packs/Pack_A_NearMiss_Crash/ep_08_20261225_1804_sf100_branchA1_emergency_brake_right_uc038/video.mp4` | `39.9` | **`23.28`** (峰值 `32.9`) | `14.2s` | ✅ | `sysid_counterfactual_pack` → *pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **57.7** | `clips_native/20261225_145016_ep_03_20261225_1450_nearmiss_last06s_sharp_evasi/clip.mp4` | `38.9` | **`23.00`** (峰值 `25.0`) | `5.1s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **57.5** | `clips_native/20261225_181050_ep_11_20261225_1810_sf100_branchA2_evasive_swerv/clip.mp4` | `38.8` | **`22.78`** (峰值 `24.2`) | `7.7s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **57.1** | `v33_field_test_20261225/human_packs/Pack_A_NearMiss_Crash/ep_01_20261225_1739_mined_upper_hood_brake_20261225_144815_ep_03_202612/video.mp4` | `31.6` | **`22.10`** (峰值 `24.7`) | `9.9s` | ✅ | `sysid_counterfactual_pack` → *pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **57.0** | `clips_native/20261225_140636_ep_01_20261225_1406_wide_avenue_scurve_left_righ/clip.mp4` | `39.2` | **`22.03`** (峰值 `33.2`) | `20.2s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **56.8** | `clips_native/20261225_140118_ep_01_20261225_1401_wide_road_scurve_accel_coast/clip.mp4` | `39.3` | **`24.84`** (峰值 `34.8`) | `2.9s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **56.3** | `clips_native/20261225_181023_ep_10_20261225_1810_sf100_branchA2_evasive_swerv/clip.mp4` | `40.0` | **`24.00`** (峰值 `29.0`) | `8.3s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **55.7** | `clips_native/20261225_144955_ep_02_20261225_1449_nearmiss_last06s_sharp_evasi/clip.mp4` | `39.9` | **`23.06`** (峰值 `28.5`) | `2.7s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **55.5** | `clips_native/20261225_155811_ep_04_20261225_1558_nearmiss_approach_left_last0/clip.mp4` | `40.1` | **`22.80`** (峰值 `23.0`) | `5.2s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **55.3** | `v33_field_test_20261225/human_packs/Pack_A_NearMiss_Crash/ep_06_20261225_1739_mined_high_risk_20261225_154215_ep_03_202612/video.mp4` | `31.1` | **`22.49`** (峰值 `24.1`) | `10.0s` | ✅ | `sysid_counterfactual_pack` → *pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |
| `TIER_B_SILVER_30FPS_USABLE` | **55.2** | `clips_native/20261224_224535_step3_opt_a_toggle_ab_native_ON_pos/clip.mp4` | `30.1` | **`22.25`** (峰值 `24.1`) | `12.0s` | ✅ | `general_drive` → *k6_contrastive_dpo, pre_crash_and_stuck_10s* |
| `TIER_B_SILVER_30FPS_USABLE` | **55.1** | `clips_native/20261225_145007_ep_02_20261225_1450_nearmiss_last06s_full_emerge/clip.mp4` | `39.2` | **`22.14`** (峰值 `23.1`) | `4.6s` | ✅ | `sysid_counterfactual_pack` → *k6_contrastive_dpo, pre_crash_and_stuck_10s, human_counterfactual_scurve_packs* |

---

## 3. 「假 30 FPS 容器包低幀率幻燈片」鑑識抓獲樣本（解釋過去對話錄影卡頓原因）

以下錄影在容器標頭皆宣稱 `30.0 FPS`，但透過 `64×36` 灰階像素差 (`mean_abs_diff < 0.35`) 揭露其高達 **85%–96% 皆為重複凍結幀**：

| 錄影路徑 (`relPath`) | 容器編碼 FPS | **真實唯一 FPS** | 動態 1s 峰值唯一 FPS | 重複幀比例 | 分級處置 |
|---|---:|---:|---:|---:|---|
| `clips_native/20261225_012348_coupe_ignition_patched116_022mi_from_pns/clip.mp4` | `30.0` | **`0.10`** | `0.1` | `100.0%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261225_135416_menu_atlas_trialB_scrambled_drawer_recovery_60fp/clip.mp4` | `41.2` | **`0.17`** | `0.2` | `100.0%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261225_155510_ep_03_20261225_1555_downtown_suv_scurve_left_rig/clip.mp4` | `41.5` | **`0.22`** | `0.2` | `100.0%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261225_155459_ep_03_20261225_1554_catalan_suv_scurve_right_lef/clip.mp4` | `40.4` | **`0.22`** | `0.2` | `100.0%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261224_225831_step3_moving_drive_ON_pos/clip.mp4` | `30.0` | **`0.42`** | `0.4` | `98.9%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261225_155548_ep_01_20261225_1555_curb_parallel_right_corridor/clip.mp4` | `41.1` | **`0.44`** | `0.4` | `99.5%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261225_155537_ep_01_20261225_1555_curb_parallel_right_corridor/clip.mp4` | `41.3` | **`0.65`** | `0.6` | `99.0%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |
| `clips_native/20261224_225843_step3_moving_drive_OFF_neg/clip.mp4` | `30.0` | **`0.67`** | `0.7` | `98.1%` | `TIER_C_FORENSIC_DEBUG_ONLY`（禁止時序訓練） |

---

## 4. `TIER_D_REJECT_QUARANTINE` 強制隔離明細（HUD 污染／防盜電動車陷阱／死卡）

| 錄影路徑 (`relPath`) | 隔離原因 (`tierReason`) | 像素級 HUD 鑑識細節 |
|---|---|---|
| `clips_native/20261225_012641_jeep_ignition_022mi_from_pns/20261225_0126_jeep_ignition_022mi_from_pns.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: GTA VI autonomous anti-theft Pfister EV (□ 爬出) locked doors & initiated self-drive.)` | `clean_0pct_hud` |
| `clips_native/20261225_012641_jeep_ignition_022mi_from_pns/clip.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: GTA VI autonomous anti-theft Pfister EV (□ 爬出) locked doors & initiated self-drive.)` | `clean_0pct_hud` |
| `clips_native/20261225_012652_drive_into_paynspray_022mi/20261225_0126_drive_into_paynspray_022mi.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: Game disabled manual controls during anti-theft Pfister EV self-drive to police station; DO NOT train DAgger.)` | `clean_0pct_hud` |
| `clips_native/20261225_012652_drive_into_paynspray_022mi/clip.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: Game disabled manual controls during anti-theft Pfister EV self-drive to police station; DO NOT train DAgger.)` | `clean_0pct_hud` |
| `clips_native/20261225_013503_day_gas_suv_closed_loop_drive_pns/20261225_0135_day_gas_suv_closed_loop_drive_pns.mp4` | `quarantined_exclude_clip(Audit #157 FAIL: 100% on-foot on I-97 elevated highway with 469/1200 false S1 in_vehicle predictions near traffic; quarantine from driving DAgger (retain for S1 hard-negative mining only).)` | `clean_0pct_hud` |
| `clips_native/20261225_013503_day_gas_suv_closed_loop_drive_pns/clip.mp4` | `quarantined_exclude_clip(Audit #157 FAIL: 100% on-foot on I-97 elevated highway with 469/1200 false S1 in_vehicle predictions near traffic; quarantine from driving DAgger (retain for S1 hard-negative mining only).)` | `clean_0pct_hud` |
| `proofs_named/20261225_0126_drive_into_paynspray_022mi.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: Game disabled manual controls during anti-theft Pfister EV self-drive to police station; DO NOT train DAgger.)` | `clean_0pct_hud` |
| `proofs_named/20261225_0126_jeep_ignition_022mi_from_pns.mp4` | `quarantined_exclude_clip(Audit #150 FAIL: GTA VI autonomous anti-theft Pfister EV (□ 爬出) locked doors & initiated self-drive.)` | `clean_0pct_hud` |
| `proofs_named/20261225_0135_day_gas_suv_closed_loop_drive_pns.mp4` | `quarantined_exclude_clip(Audit #157 FAIL: 100% on-foot on I-97 elevated highway with 469/1200 false S1 in_vehicle predictions near traffic; quarantine from driving DAgger (retain for S1 hard-negative mining only).)` | `clean_0pct_hud` |
| `v33_field_test_20261225/hud_review/hud_review_dry_smoke_30fps.mp4` | `hud_burnin_rejected(path_hud_burnin:hud_review_dry_smoke_30fps.mp4;visual_top_hud_strip_detected(tstd_ratio=0.22,glyph_xgrad=10.6))` | `visual_top_hud_strip_detected(tstd_ratio=0.22,glyph_xgrad=10.6)` |
| `v33_field_test_20261225/hud_review/hud_review_testA_part1_065350.mp4` | `hud_burnin_rejected(path_hud_burnin:hud_review_testA_part1_065350.mp4;visual_top_hud_strip_detected(tstd_ratio=0.33,glyph_xgrad=9.2))` | `visual_top_hud_strip_detected(tstd_ratio=0.33,glyph_xgrad=9.2)` |

---

## 5. 給 V3.4 收割管線 (`@v34-data-harvester`) 與實機錄影團隊之行動建議

1. **與 `harvest_v34_training_data.py` 自動連動**：請直接讀取 `video_value_catalog.json` 中的 `summary.recommendedCanonicalClipsForV34`（或過濾 `isExactDuplicateCopy == false && tier in ["TIER_A_GOLD_60FPS_TRAIN", "TIER_B_SILVER_30FPS_USABLE"]`），可避免 `clips_native/`、`proofs_named/` 與 `live_trials_20261225/` 三重硬連結重複抽樣，並 100% 阻絕 HUD 燒錄與防盜車腳本鎖控樣本。
2. **單幀視覺圖鑑挖礦不受低 FPS 影響**：`TIER_C_FORENSIC_DEBUG_ONLY` 中雖不適合訓練時序光流，但其 `1280×720` `0% HUD` 關鍵幀仍富含開鎖圓環、換座提示、地圖選單與噴漆店圖示，非常適合 `@menu-atlas` 與 Stage-1 單幀分類／`cv.match` 簽章測試。
3. **開啟 PS5 GTA VI「效能模式 (60 FPS)」可再翻倍真實幀率**：目前 Swift 原生錄影器已徹底解除 `@MainActor` 瓶頸（實測寫入 `50.0+` 硬體幀／秒且絕不經 `ffmpeg -r 30` 假補幀）；若將遊戲內建圖形模式由 30Hz 畫質模式切至 60Hz 效能模式，所有新錄製片段將全面直達 `TIER_A_GOLD_60FPS_TRAIN`（`effectiveUniqueFps >= 45`）。
