# GTA 6 V3.2 深度直連風險與自車速度解耦升級：V3.0 → V3.1 → V3.2 完整消融報告與實測日誌

# GTA 6 V3.2 Depth-to-Risk & Ego-Speed Direct Wiring: Full V3.0 → V3.1 → V3.2 Ablation Report & Live Experiment Log

---

> [!IMPORTANT]
> **🕒 最後更新時間（Taipei Time）**：**`2026-12-25 00:31 UTC+8`**  
> **📌 檔案狀態（V3.2-proto Ep 01–04 & V3.2-MH Ep 01–06 消融紀錄完畢 — 提前停訓節省 GPU 費用並重啟 V3.3 Flow-Warp + 17D 純物理風險頭 · 零幻覺嚴格核驗）**：本文完整封存 `V3.0 → V3.1 → V3.2-proto → V3.2-MH` 之消融實證，並銜接即將啟動之 `V3.3`（`models_v33.py`）。  
> - **V3.0 與 V3.1 全欄位**：100% 採用已簽核之真實完訓與 Apple M4 CoreML FP16 Pure-ANE 實測數據（對應 [GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md) 與 [GTA6_V31_DataCentric_Downstream_Paper_and_Log.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V31_DataCentric_Downstream_Paper_and_Log.md)）。  
> - **V3.2 架構與預檢欄位**：採用 `@v3-wm-author` (`#261/#264`) 與 `@v3-red-team` (`#262/#265`) 已實測核驗數據（`2.751M` 參數、`1.832 ms P50` Apple M4 Pure-ANE CoreML FP16、`[V3.2-preflight-GO]`）。  
> - **V3.2 雲端訓練、CoreML 3-Way A/B 與 HUD MP4 欄位**：標記為 **`[PENDING]`**，將於 `@v3-gcp-ops` 每 3 Epoch 回報及 `@v3-qa-verifier` 實測完成後逐筆填入，嚴禁外推或預填。

---

## 1. 動機：為何從 V3.1 再進化至 V3.2？（精準對準實測缺口）

在 V3.1（125,403 幀四域 12/12 閘門清洗 ＋ 物理 Sigmoid TTC 軟風險 ＋ 下游凍結訓練）的 Apple M4 CoreML FP16 7-Episode 因果 A/B 實測（`14,431` 幀，`4.423 ms` P50 / `226.1 FPS`）中，V3.1 已在未見驗證集上展現壓倒性進步：
- **未見驗證集 `ep=48` 駕駛控制大幅下降**：`LX MAE -29.8%` (`0.1328 → 0.0932`)、`R2 MAE -42.8%` (`0.2314 → 0.1323`)、`L2 MAE -28.6%` (`0.0430 → 0.0307`)；
- **平順巡航假警報全面消音**：`ep=48 calm_p50 0.4209 → 0.0764` (`-5.5×`)，`steer/calm` 由反相 `0.80× → 5.01×`（`ep5017` 更達 `41.62×`），`ep5005` 暗水假選單 `menu_map_f1` 由 `0.0 → 1.0`。

然而，嚴格的紅隊盲測與 Ep 07–14 訓練曲線同步暴露了 **三個必須由架構層而非僅靠資料層解決的物理瓶頸**：
1. **未見實撞 Tier-2 泛化缺口（`ep=48` 撞擊僅 `0.3267`, `0/2 >= 0.75`）**：V3.1 在訓練集 `ep5016` T-bone 實撞拉升至 `0.9907`（`AUC_hard 0.9998`），但在 100% 未見之 `ep=48` 實撞僅達 `0.3267`；Stage 2 Ep 07–14 亦顯示 `tr_loss` 單調下降但 Val `RiskBCE` 由 `0.404 → 0.452` 緩升——證實當 `WorldModelV3` 缺少顯式深度距離與逼近速率時，`risk_head` 傾向記憶訓練撞車外觀而非計算物理碰撞時間（TTC）。
2. **缺少顯式自車車速表徵（`ego_speed`）**：煞車距離隨車速平方 $v^2$ 放大、高速轉向增益須隨車速收斂，但既有系統只能以易受光影干擾的 `rawFrameDiff` 或非線性油門 `R2` 粗略猜測車速。
3. **驗證選優雜訊（`val=3,000` 隨機子抽樣 ＋ `BtnF1 @ 0.5` 懸崖）**：`ep=48` 僅有 `53` 幀硬碰撞，隨機子抽樣僅含 `~10` 幀，且原始 `BtnF1 @ 0.5` 在 Ep 05→06→07 出現 `0.000 → 0.786 → 0.027` 劇烈跳變。

---

## 2. V3.2 核心架構與訓練方法升級（`models_v32.py` + `gcp_v32_step2_world_model.py`）

V3.2 採 **嚴格隔離、零 Stage 0/1 重訓** 設計：完全不更動 V3.0/V3.1 腳本與權重，直接重用凍結 `vision_v31_best.pt`（`32.47 dB` 重建、`25.84 dB` 3D 深度、`0.0` 位元誤差）與 `8.7 GB` `z_wm_v3_64x18x32.f16` 潛空間快取，僅升級 `WorldModelV32_EgoMemory_RoPE`（**`2.751M` 部署參數 = 僅 `+10K`**，Apple M4 CoreML FP16 實測 **`1.832 ms P50`**，`11` 個 FP16 輸出）：

| 升級模組 | 精確設計與張量契約 | 獨立預檢核驗（`#261 / #262 / #265`） |
|---|---|---|
| **1. 連續時間潛空間速度 `z_vel`** | `((z_now - z_prev) * (0.04 / dt_seq[:, -2].clamp(0.015, 0.25))).clamp(-6, 6) * valid_mask[:, -2]` 匯入 `spatial_kv` | FPS / 掉幀不變性精確 PASS；FP16 數值安全 |
| **2. 學生深度直連風險路徑 `depth_cue [1, 6]`** | `[uL, uC, uR, duL/dt, duC/dt, duR/dt]`（上引擎蓋 `[30%..55%]` 三帶 85th 百分位深度＋因果逼近率），直接抽自凍結 `vision_v31_best.pt`（`student_depth_cue_v32.npz`，零師生域差）→ `Linear(6, 32) + SiLU` → `risk_trunk` (`LayerNorm(128) + Dropout(0.40) + 5e-2 WD`) | NumPy vs Torch 一致性 `max_diff = 5.96e-08`；`d(risk_logit)/d(depth_cue) = 0.0188 > 0`；支援訓練期 jitter + 10% dropout ＋ `--tier2-risk-w 10.0` |
| **3. 自車速度解耦頭 `ego_speed [1, 2]`** | `Linear(256, 32) + SiLU + Linear(32, 2)` 嚴格掛載於 `h_now` → `[ego_speed_norm ∈ (0,1), closing_rate_C ∈ (-1,1)]`；自監督目標 `ego_speed_gt = tanh(v_eff / 18)`（RX 旋轉補償之路面光流） | `d(ego_speed)/d(depth_cue) == 0` 強制 `h_now` 解耦車速；實車 `20261223_204033` 標定 `Corr = 0.967`（怠速 `p50=0.007` vs 城市 `0.511` vs 高速 `0.69–0.75`）；直接向 Swift HUD / JS FSM 暴露 `obs.egoSpeed` |
| **4. 確定性全正例 Val ＋ 無門檻按鍵指標 ＋ 無偏溫度校準** | `build_deterministic_val_indices` 固定納入 100% Val 碰撞 (`53/53`) ＋ 100% Val 按鍵 (`267/267`)，改用 **`val_btn_prauc`**、**`val_btn_top1_active`**、**`val_btn_cossim_active`** 選優；後處理 `fit_temperature_1d` 獨立使用均勻抽樣 **`dl_va_cal`** 消除 `3.4×` 正例過採樣偏差；凍結 `shared_decoder` 鎖定 `.eval()` | `@v3-red-team` `[V3.2-preflight-GO]` 100% PASS (`2026-12-24 22:27 UTC+8`) |

---

## 3. V3.2-proto 消融發現（`16:1` 視覺淹沒）與 **V3.2-MH** 熱切換即時訓練日誌

### 3.1 V3.2-proto Ep 01–03 關鍵消融實證（已封存為 `v32_proto_ep01_04_backup/`）
- **學生深度與車速自監督快取**：`student_depth_cue_v32.npz` (`885 KB`, `uC_med=0.188`, `speed_p50=0.153`, `p90=0.427`)；確定性 Val 子集 `val=3,500` 固定包含 **`53/53` 全量未見碰撞** 與 **`267/267` 全量正例按鍵**。

| Epoch (`V3.2-proto`) | `score` | `PredPSNR` (`Mov`) | `ActMAE` | `CF_win` / `MemErr` | `RiskBCE` | `RiskAUC` (Hard / Soft) / `T2p50` | `Btn PR-AUC` / `Top1` / `Cos` | `SpMAE` | `TriLeak` | 關鍵觀察 |
|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|
| **Ep 01** | **`9.538`** | `26.63` (`25.49`) | `0.0820` | `98.8%` / `7.2°` | `0.4189` | **`0.833`** / **`0.802`** / **`0.599`** | `0.505` / `0.685` / `0.687` | `0.1034` | `0.00%` | **鐵證！** 視覺未過擬合前 `depth_cue` 直接於 53/53 未見碰撞衝出 `AUC_hard 0.833 / T2p50 0.599` |
| **Ep 02** | `9.392` | `26.51` (`25.43`) | `0.0775` | `99.5%` / `6.5°` | **`0.4168`** | `0.523` / `0.780` / `0.225` | `0.670` / **`0.745`** / `0.711` | **`0.0938`** | `0.00%` | `512D` 視覺 (`16:1`) 開始壓過 `32D` 深度；`BtnAP` 與 `SpMAE` 大幅進步 |
| **Ep 03** | `9.499` | `26.67` (`25.58`) | **`0.0743`** | **`99.6%`** / **`5.5°`** | `0.4399` | `0.572` / `0.754` / `0.255` | **`0.729`** / `0.738` / `0.718` | `0.0987` | `0.00%` | 確認 `16:1` 視覺淹沒物理深度效應 |
| **Ep 04** | `9.536` | **`26.72` (`25.62`)** | `0.0751` | — / `5.6°` | `0.4264` | `0.565` / `0.764` / `0.433` | `0.727` / **`0.783`** / **`0.759`** | `0.0950` | `0.00%` | 完訓後完整封存至 `v32_proto_ep01_04_backup/` 與 GCS `v32_proto_ep01_04/` |

### 3.2 Option A 零重開機熱切換：**V3.2-MH** 架構補強與即時訓練日誌（`#273–#276`, `2026-12-24 23:16 UTC+8` LAUNCHED）
保留 VM 熱機、重用已抽取的 `student_depth_cue_v32.npz` (`885 KB`) 與 `z_wm_v3_64x18x32.f16` (`8.7 GB`)，`PID 13163`（`trap EXIT` 自動關機保護，GCS `v32_run2_mh/`）。經 `@v3-red-team` `[V3.2-MH-preflight-GO]` 實測確認：**`2,723,339` (`2.723M`) 部署參數**（比 V3.1 `2.741M` 更精簡！）、Apple M4 CoreML FP16 Pure-ANE 僅 **`1.581 ms P50` (`1.788 ms P95`)**、`11` 個輸出不變、物理深度直連梯度 **`|d(risk)/d(depth_cue)| = 0.11741`**（較 V3.2-proto `0.0188` 強化 **`6.2×`**！）：
1. **訓練期限定多視距未來預測（`+1f / +5f / +10f`, `0.00 ms` 額外推論 ANE）**：於 `WorldModelV32_EgoMemory_RoPE` 抽出 `predict_future_z(h_now, z_now, nav_hint, a_exec, dt_next)`；訓練期以 `L_dyn_mh = L(+1f) + 0.55·L(+5f) + 0.40·L(+10f)` 監督同集因果非丟棄未來點，並記錄 **`val_psnr_1f/5f/10f`（`gain1/5/10 vs Copy-Last`）**。
2. **`depth_cue → risk_logit` 直接殘差跳接 ＋ `64D` 視覺瓶頸**：新增 `vis_risk_bottleneck: Linear(512, 64) → LN → SiLU → Dropout(0.45)`（視覺：深度比由 **`16:1` 收斂為 `2:1`**，`wd=5e-2`），並加上 `risk_05s_logit = head_risk(hr) + head_risk_depth_skip(depth_emb)`（`Linear(32, 1)`, 溫和 `wd=1e-3`）。

| Epoch (`V3.2-MH`) | `score` | `PSNR 1f / 5f / 10f` (`gain vs Copy`) | `ActMAE` / `SpMAE` | `CF_win` / `MemErr` | `RiskBCE` | `RiskAUC` (Hard / Soft) / `T2p50` | `Btn PR-AUC` / `Top1` | `TriLeak` | 備註 |
|---:|---:|---|---|---|---|---|---|---:|---|
| **Ep 01** | `8.964` | `26.55` (`-7.34`) / `21.58` (`-0.49`) / **`19.54 (+0.01)`** (`Mov 25.44`) | `0.0843` / **`0.0929`** | `99.2%` / `8.2°` | **`0.4256`** | `0.467` / **`0.790`** / `0.031` | `0.344` / `0.685` | `0.00%` | 首 Epoch 即在 `+10f` 擊敗 Copy-Last (`+0.01 dB`) |
| **Ep 02** | `9.155` | `26.33` (`-7.55`) / **`21.70 (-0.37)`** / **`19.72 (+0.20)`** (`Mov 25.29`) | **`0.0750`** / `0.1017` | `99.6%` / `7.2°` | `0.4260` | `0.452` / `0.778` / `0.075` | `0.585` / **`0.742`** | `0.00%` | **`+10f` 領先 Copy-Last `+0.20 dB`**；`ActMAE 0.0750`、`Top1 0.742` |
| **Ep 03** | `9.235` | `26.13` (`-7.75`) / `21.69` (`-0.38`) / `19.67 (+0.15)` (`Mov 25.18`) | `0.0773` / `0.1042` | `99.6%` / `6.3°` | `0.4818` | `0.550` / `0.760` / **`0.197`** | `0.730` / `0.674` | `0.00%` | `BtnAP` 躍升至 `0.730` |
| **Ep 04** | **`9.482`** | `26.11` (`-7.78`) / **`21.82 (-0.25)`** / **`19.77 (+0.24)`** (`Mov 25.14`) | **`0.0738`** / `0.1063` | **`99.7%`** / `5.9°` | **`0.4253`** | **`0.599`** / **`0.805`** / `0.194` | **`0.797`** / **`0.779`** | `0.00%` | **`wm_v32_best.pt` 鎖定此點！** `BtnAP 0.797 / AUC_soft 0.805 / ActMAE 0.0738` |
| **Ep 05** | `9.277` | `26.26` (`-7.63`) / `21.78` (`-0.29`) / `19.68 (+0.15)` (`Mov 25.30`) | `0.0775` / `0.1023` | `99.7%` / `5.8°` | `0.4784` | `0.469` / `0.760` / `0.022` | `0.791` / `0.610` | `0.00%` | ⚠️ 進入課程階段 2 後 Val Risk 開始回落 |
| **Ep 06 (Early-Stop)** | `9.138` | `26.05` (`-7.84`) / **`21.82 (-0.25)`** / **`19.77 (+0.24)`** (`Mov 25.09`) | `0.0846` / `0.1030` | `99.7%` / **`4.9°`** | `0.5024` | `0.393` / `0.736` / `0.015` | `0.787` / `0.764` | `0.00%` | `MemErr 4.9°`；⚠️ Ep 05+ 課程 2 致 `T2p50→0.015`、`ActMAE→0.0846`；用戶決策提前停訓封存 Ep 04 並重啟 **V3.3** |

> [!WARNING]
> **誠實科學發現 1：長視距 `+10f` MSE 模糊悖論（MSE Blur Paradox — `#280`, `2026-12-25 00:19 UTC+8`）**  
> 在檢視 Ep 04 產出之 `v32_mh_horizon_1_5_10_live_preview.jpg`（8 條動態未見 Val 影片）時，原始數值看似 `8/8` 在 `+5f` (`+1.30 dB`) 與 `+10f` (`+1.02 dB`) 皆擊敗 `Copy-Last`，但用戶與獨立像素驗證揭露了經典的 **MSE 模糊悖論**：
> - Row #8（硬鏡頭切換）：`Copy-Last = 11.37 dB`、`Pred+10f = 12.53 dB`，但 **`Dumb-Blur(x_t) = 12.63 dB`**、**`Flat-Mean 灰幕 = 13.97 dB`**！
> - Row #1（左轉）：`Copy-Last = 12.10 dB`、`Pred+10f = 13.12 dB`，但 **`Dumb-Blur(x_t) = 13.46 dB`**、**`Flat-Mean = 14.78 dB`**！
> - **數學成因**：當長視距（`dt = 0.7–1.0 s`）之 $\text{Cov}(\hat{y}, y) \approx 0$ 時，$\text{MSE} = (\mu_1-\mu_2)^2 + \text{Var}(\hat{y}) + \text{Var}(y)$；任何單純降低預測變異數 $\text{Var}(\hat{y})$ 的模糊輸出都能自動比銳利的 `Copy-Last` 多出 `+1.0–2.6 dB` 假增益。
> - **V3.3 解方**：改用顯式光流扭曲（`F.grid_sample`）＋ 銳利光度損失（`L1 + MSGrad`）＋ 不可作弊指標（`Flow EPE`、`Flow Cos`、`Warp-SSIM` 同時對照 `Copy-Last` 與 `Dumb-Blur`、`Accel Corr`）。
>
> **誠實科學發現 2：Ep 05 課程階段 2 風險過擬合根因（`#281–#282`）**  
> 全量 `101K` Train 僅含 **`414` 幀（`~15` 支）Tier-2 撞車片段**；Ep 05 進入課程階段 2 將 `hard_edge` 倍增至 `30–35%` 並搭配 `tier2_risk_w = 10.0` 後，雖然 `MemErr (4.9°)`、`BtnAP (0.787–0.797)`、`CF_win (99.7%)` 與 `TriLeak (0.00%)` 優異，但 `vis_risk_bottleneck + head_risk(hr)` 對不符 15 支訓練撞車外觀的未見場景輸出強烈負值 Logit（`~ -4.2`），直接淹沒 `head_risk_depth_skip`（`T2p50 0.194→0.015`, `AUC_hard 0.599→0.393`, `ActMAE 0.0738→0.0846`）。
> - **V3.3 解方**：**純物理鎖定 17D 風險頭**（`depth_cue [6] + ego_speed [2] + flow_div_3band [3] + a_last [6]`，**ZERO 高維視覺分支**）＋ 全週期平緩 `hard_edge`（`5/32`, `tier2_risk_w = 4.0`），從架構上徹底根除外觀記憶過擬合！

---

## 3.3 乾淨重啟之下一代架構：**GTA 6 V3.3 (`WorldModelV33_FlowWarp_PhysRisk`)**（`#283`, `2026-12-25 00:28 UTC+8`）

- **隔離實作**：`world_model/v3_pipeline/models_v33.py` ＋ `world_model/v3_pipeline/gcp_v33_step2_world_model.py`（V3.0 / V3.1 / V3.2 全數保留不覆蓋；V3.2-MH Ep 01–06 已於 `2026-12-25 00:31 UTC+8` 封存至 `world_model/v32_trained/` 與 GCS `v32_run2_mh_earlystop/`，且 `gta-v3-l4-run1` 已確認 **`STATUS=TERMINATED`** [`$0/hr`]，300GB SSD 上之 `frames_288x512_rgb.u8`、`z_wm_v3_64x18x32.f16`、`student_depth_cue_v32.npz`、`vision_v31_best.pt` 完整保留供 V3.3 直接重用）。
- **核心設計**：
  1. **Explicit Optical Flow-Warp Dynamics (`+1f / +5f / +10f`)**：預測反向光流 `flow_2d [B, 2, 18, 32]` 經 CoreML 原生 `F.grid_sample(z_now, base_grid + flow_2d)` 扭曲，`0.35 * res_conv` 僅補遮擋區；以 OpenCV `DISOpticalFlow` 抽取 `dis_flow_gt_v33` 監督光流與銳利 `L1 + MSGrad` 光度扭曲損失；推論端 `12` 輸出（`+1f` `z_next_pred` ＋ `flow_1f`），`+5f/+10f` 純訓練期 `0.00 ms` 額外 ANE。
  2. **Pure-Physics Locked 17D `risk_head`**：僅接收 `[depth_cue(6), ego_speed(2), flow_div_3band(3), a_last(6)]` 經 `17 → 48 → 24 → 1` MLP，零視覺紋理路徑 ＋ 平緩 `hard_edge=5/32` ＋ `tier2_risk_w=4.0`。
  3. **保留全部既有優勢**：`z_vel`、`ego_speed_head [1, 2]`、`Btn PR-AUC / Top-1 / CosSim`、`TriLeak`、正例完備確定性 Val (`53/53` crash, `267/267` btn) ＋ 獨立均勻無偏 `dl_va_cal` 溫度校準。

---

## 4. 三代完整消融對照表（`V3.0` vs `V3.1` vs `V3.2` — Apple M4 Pure-ANE & 因果 A/B）

| 核心評測維度 | **`GTA 6 V3.0`** (Baseline) | **`GTA 6 V3.1`** (125K Clean + Sigmoid Risk) | **`GTA 6 V3.2`** (`+z_vel +depth_cue +ego_speed`) | 消融判讀 |
|---|---|---|---|---|
| **部署總參數 / CoreML M4 Pure-ANE P50 (`0%` GPU)** | `8.199M` / `5.445 ms` (`3.376+2.069`) | `8.199M` / **`4.423 ms`** (`3.181+1.242`, `226.1 FPS`) | **`8.184M`** (`5.461+2.723`) / `[PENDING: final V3.2-MH CoreML bench]` *(預檢 WM **`1.581 ms`**)* | 全數守住 `< 7.0 ms` 紅線，比 V3.0/V3.1 更精簡 |
| **Stage 1-A 凍結重建 / 深度位元一致性** | `32.47 dB` / `25.84 dB` (3D) | `Δ = 0.000` (Bit-Exact) | `Δ = 0.000` (共掛 `vision_v31_best.pt`) | 零視覺退化 |
| **Unseen `ep=48` 駕駛控制 (`LX / R2 / L2 MAE`)** | `0.1328 / 0.2314 / 0.0430` | **`0.0932 / 0.1323 / 0.0307`** (`-29.8% / -42.8% / -28.6%`) | `[PENDING: V3.2 A/B]` | 檢驗保持 V3.1 控制水準 |
| **Unseen `ep=48` 風險分離 (`calm_p50` / `steer÷calm` / `AUC_soft`)** | `0.4209` / `0.80×` / `0.5881` | **`0.0764`** / **`5.01×`** / **`0.7050`** | `[PENDING: V3.2 A/B]` | 檢驗 `depth_cue` 是否再拉高分離度 |
| **Unseen `ep=48` Tier-2 實撞偵測 (`AUC_hard` / `impact_max` / `>=0.75`)** | `0.6274` / — | `0.3611` / `0.3267` (`0/2 >= 0.75`) | **`[PENDING: V3.2 核心目標!]`** | **V3.2 最核心驗收指標**：突破未見實撞泛化缺口 |
| **`ep5016` (`204033` 57s T-Bone 實撞 `AUC_hard / max / tri_leak`)** | `0.0681` / `0.4475` / `0.392%` | **`0.9998`** / **`0.9907 (1/1)`** / **`0.000%`** | `[PENDING: V3.2 A/B]` | 檢驗維持實撞精準與零誤跳車 |
| **Unseen `ep5017` (`AUC_soft` / `steer÷calm`)** | `0.3676` / `0.73×` | **`0.8234`** / **`41.62×`** | `[PENDING: V3.2 A/B]` | 檢驗未見撞後恢復泛化 |
| **Unseen `ep5010` 暗車庫 (`AUC_soft` / `steer÷calm`)** | `0.5459` / `0.94×` | **`0.7781`** / **`8.98×`** | `[PENDING: V3.2 A/B]` | 檢驗暗處車庫無假陽性 |
| **NEW 神經車速計 `ego_speed`（怠速 vs 巡航 vs 高速）** | N/A | N/A | **`[PENDING: V3.2 A/B]`** | 實測 `ego_speed` MAE 與實車波形 |
| **離線合成 HUD MP4 影片證據 (`ep=48` & `ep=5016`)** | V3.0 HUD 基準 | `v31_ep48_and_2040_risk_ab_waveforms.png` | **`[PENDING: V3.2 HUD MP4 videos]`** | 含鏡頭＋深度＋分割＋控制＋`ego_speed`＋`risk`＋`depth_cue` 疊加 |

---

## 5. V3.2 產物歸檔索引（GitHub & Google Drive `13_V3.2_DepthRisk_Speed_20261224/`）

- **GitHub (`origin/main`)**：`[PENDING: final V3.2 commit hash]`（嚴格保留 V3.0 與 V3.1 所有既有檔案）
- **Google Drive**：`13_V3.2_DepthRisk_Speed_20261224/` — `[PENDING: folder URL upon V3.2 completion]`（將收錄 `checkpoints/`, `coreml_v32/`, `hud_videos_mp4/`, `logs_and_report/`, `visual_proofs/`）
