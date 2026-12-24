# GTA 6 V3.3 顯式光流扭曲與 17D 純物理風險世界模型：完整演進消融報告與即時訓練日誌

# GTA 6 V3.3 Explicit Optical Flow-Warp & 17D Pure-Physics Risk World Model (`WorldModelV33_FlowWarp_PhysRisk`): V3.0 → V3.1 → V3.2 → V3.3 Ablation & Live Log

---

> [!IMPORTANT]
> **🕒 最後更新時間（Taipei Time）**：**`2026-12-25 00:38 UTC+8`**  
> **📌 檔案狀態（Live Experiment Scaffold — `[V3.3-preflight-GO]` PASS / GCP L4 Launching · 零幻覺嚴格核驗）**：本文為 `GTA 6` 本地世界模型系列第四代增量升級（**`V3.3`**）之完整技術報告、四代消融對照表與即時訓練日誌。  
> - **前置實證基線（100% 已核驗）**：`V3.0`（[Master Paper](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md)）、`V3.1`（[V3.1 Paper](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V31_DataCentric_Downstream_Paper_and_Log.md)，`4.423 ms` P50 ANE）、`V3.2-proto / V3.2-MH`（[V3.2 Ablation Report](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V32_DepthRisk_Speed_Ablation_Report.md)，揭露 MSE 模糊悖論與 Ep 05 `hard_edge` 風險過擬合根因）。  
> - **V3.3 架構與預檢數據（100% 本地獨立實測）**：源自 `@v3-wm-author` (`#286`) 與 `@v3-red-team` (`#287` `[V3.3-preflight-GO]`) 實測。  
> - **V3.3 雲端訓練、CoreML 4-Way A/B 與離線 HUD MP4**：標記為 **`[PENDING]`**，隨實測進度逐筆填入，嚴禁外推或預填。

---

## 1. 第一原理設計動機（直擊 V3.2 兩大根本發現）

V3.2-proto（Ep 01–04）與 V3.2-MH（Ep 01–06 提前停訓封存）以極低實驗成本揭露了兩項決定 V3.3 架構的根本科學事實：
1. **長視距 MSE 模糊悖論（`#280`）**：直接對 `+5f/+10f` 解碼像素施加純 MSE 時，低變異數模糊預測（`Dumb-Blur(x_t) = 12.63–13.46 dB`）能在毫無幾何預測下自動擊敗銳利的 `Copy-Last`（`11.37–12.10 dB`）。→ **V3.3 解方**：改以 **顯式 2D 反向光流場 `flow_2d [B, 2, 18, 32]` ＋ CoreML 原生 `F.grid_sample` 幾何扭曲** 執行所有位移與視角縮放，搭配 OpenCV `DISOpticalFlow` 真實光流監督、銳利 `L1 + MSGrad` 光度扭曲損失，以及不可作弊之 `Flow EPE / Flow Cos / Warp-SSIM (vs Copy & Dumb-Blur) / Accel Corr` 評測。
2. **高維視覺記憶淹沒少數撞車樣本（`#281–#282`）**：全量 `101K` Train 僅含 `414` 幀（`~15` 支）Tier-2 撞車片段；任何將 `512D/64D` 視覺特徵接入 `risk_head` 並於 Ep 05 倍增 `hard_edge` 的設計，都會迅速背誦該 15 支撞車外觀並對未見場景輸出負值 Logit（導致 V3.2-MH Ep 04→06 `T2p50 0.194→0.015`、`AUC_hard 0.599→0.393`）。→ **V3.3 解方**：建立 **純物理鎖定 17D `phys_risk_net`（ZERO 視覺紋理輸入，數學上 `d(risk)/d(z_seq) == None`）** ＋ 全 14 Epoch 平緩 `FlatStratifiedBatchSampler`（`hard_edge` 固定 `5/32`, `tier2_risk_w = 4.0`）。

---

## 2. V3.3 核心架構與獨立預檢實測（`models_v33.py` + `gcp_v33_step2_world_model.py`）

嚴格隔離於既有檔案（V3.0/V3.1/V3.2 程式碼與權重 100% 不動），直接重用凍結 `vision_v31_best.pt`（`32.47 dB` 重建、`25.84 dB` 3D 深度）、`8.7 GB` `z_wm_v3_64x18x32.f16` 與 `885 KB` `student_depth_cue_v32.npz`：

| 預檢閘門 | 實作細節 | 紅隊獨立實測結果（`#287` `[V3.3-preflight-GO]`） |
|---|---|---|
| **1. CoreML FP16 ANE (`F.grid_sample` + `flow_1f`)** | `WorldModelV33_FlowWarp_PhysRisk`（**`2,781,292` = `2.781M`** 部署參數，`12` 輸出含 `flow_1f [1, 2, 18, 32]`；`+5f/+10f` 純訓練期 `0.00 ms` 額外 ANE） | Apple M4 `CPU_AND_NE`（0% GPU）實測 **`P50 = 1.807 ms` (`P95 = 2.025 ms`)** *(作者單測 `1.422 ms`)*；全 Parity `<0.005`（`flow_1f=0.00016`, `risk=0.00046`, `z_next=0.00388`, `ego_speed=0.00181`）；合體 VisionV3.1 約 **`~4.99 ms` P50**（遠低於 `7.0 ms` 紅線） |
| **2. DIS 反向光流扭曲符號與反模糊實測** | `cv2.DISOpticalFlow` (`72×128` 灰階，`k ∈ {1, 5, 10}` 同集非丟棄 `dis_flow_gt_v33.f16` `~866 MB`)；`z_pred = (grid_sample(z_now, grid + flow_2d) + 0.35 * tanh(warp_res)).clamp(-4, 4)` | 合成位移+6%縮放：`Copy 16.71 dB (SSIM 0.593) → Warp 33.96 dB (SSIM 0.972)`；實車 GTA 6 `20261223_204033` `+10f`：**`+flow_gt = 19.83 dB` > `Copy 18.82` & `Dumb-Blur 18.84` >> `-flow_gt (反號) 18.09 dB`**（`+1.74 dB` 淨差）；`+5f` `SSIM Warp 0.586 > Copy 0.469 & Dumb-Blur 0.418` |
| **3. 17D 純物理鎖定風險頭 (`2,209` 參數)** | 嚴格輸入 `[depth_cue(6), ego_speed.detach()(2), flow_div_3band.detach()(3), a_last(6)]`（其中 `flow_div_3band = tanh(-(∂u/∂x + ∂v/∂y) * 1.5)` 為上引擎蓋 L/C/R 光流徑向逼近膨脹率）→ `17 → 48 → 24 → 1` | 獨立驗證 **`d(risk)/d(z_seq) == None`**、`d(risk)/d(a_exec) == None`、`d(risk)/d(intent_vec) == None`、`d(risk)/d(a_hist[:-1]) == 0.0`；物理梯度 `|d(risk)/d(depth_cue)| = 0.0930`、`|d(risk)/d(a_last6)| = 0.0559` |
| **4. 平緩分層取樣與無偏校準** | `FlatStratifiedBatchSampler` 全 14 Epoch 維持 `13/8/5/3/3`（`hard_edge = 5/32 = 15.6%`，移除 Ep 5 尖峰）、`--tier2-risk-w 4.0`；正例完備確定性 Val (`53/53` crash, `267/267` btn) ＋ 獨立均勻 `dl_va_cal` 校準 | `3,046` dropped 幀 `0` 洩漏；`shared_decoder.eval()` 鎖定；`23` 項 Val 指標全數有限 |

---

## 3. V3.3 Stage 2 即時訓練日誌（GCP L4 `gta-v3-l4-run1`, `tier2-risk-w = 4.0`, 平緩 `hard_edge = 5/32`）

- **執行環境與設定**：`[PENDING: live V3.3 VM boot & DIS flow cache extraction timing]`

| Epoch (`V3.3`) | `score` | `Flow EPE 1f / 5f / 10f` (px) | `Flow Cos 1f / 5f / 10f` | `Warp SSIM 1f / 5f` (vs Copy / Blur) | `AccelCorr` | `ActMAE` / `SpMAE` | `MemErr` | `RiskBCE` / `AUC (H/S)` / `T2p50` | `BtnAP` / `Top1` / `TriLeak` | 備註 |
|---:|---:|---|---|---|---|---|---:|---|---|---|
| **Ep 01–03** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | 等待 Ep 03 回報 |
| **Ep 04–06** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | 驗證平緩取樣與 17D 物理風險無 Ep 05 崩跌 |
| **Ep 07–09** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | 持續監控 |
| **Ep 10–12** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | 持續監控 |
| **Ep 13–14 / Best** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | 含無偏 `dl_va_cal` 校準與 `STATUS=TERMINATED` |

---

## 4. 四代完整演進消融表（`V3.0` → `V3.1` → `V3.2` → `V3.3`）

| 核心評測指標 | **`V3.0`** | **`V3.1`** (125K Clean) | **`V3.2-MH`** (Ep 04 Early-Stop) | **`V3.3`** (Flow-Warp + 17D PhysRisk) |
|---|---|---|---|---|
| **部署參數 / M4 Pure-ANE P50 (`0%` GPU)** | `8.199M` / `5.445 ms` | `8.199M` / **`4.423 ms`** (`226.1 FPS`) | `8.184M` / *(預檢 WM `1.581 ms`)* | `8.242M` (`5.461+2.781`) / `[PENDING: final bench]` *(預檢 WM `1.42–1.81 ms`)* |
| **Unseen `ep=48` 駕駛控制 (`LX / R2 / L2 MAE`)** | `0.1328 / 0.2314 / 0.0430` | **`0.0932 / 0.1323 / 0.0307`** | *(Val `ActMAE=0.0738`)* | `[PENDING: V3.3 CoreML A/B]` |
| **Unseen `ep=48` 風險分離 (`calm_p50` / `steer÷calm` / `AUC_soft`)** | `0.4209` / `0.80×` / `0.5881` | `0.0764` / `5.01×` / `0.7050` | *(Val `AUC_soft=0.805` @ Ep 04)* | `[PENDING: V3.3 CoreML A/B]` |
| **Unseen `ep=48` Tier-2 實撞 (`AUC_hard` / `T2p50` / `impact_max`)** | `0.6274` / — | `0.3611` / — / `0.3267` (`0/2 >=0.75`) | `0.599` / `0.194` *(Ep 06 崩至 `0.015`)* | **`[PENDING: V3.3 17D 純物理核心驗收]`** |
| **`ep5016` (`204033` 57s T-Bone `AUC_hard / max / tri_leak`)** | `0.0681` / `0.4475` / `0.392%` | **`0.9998`** / **`0.9907`** / **`0.000%`** | — / `0.00%` | `[PENDING: V3.3 CoreML A/B]` |
| **長視距光流真實幾何 (`Warp-SSIM` vs `Copy` & `Dumb-Blur` / `AccelCorr`)** | N/A | N/A | 受 MSE 模糊悖論影響 (`#280`) | **`[PENDING: V3.3 反模糊驗收]`** |
| **神經車速計 `ego_speed` & 離線合成 HUD MP4** | N/A | `v31_ep48_and_2040_risk_ab_waveforms.png` | `SpMAE 0.093–0.106` | **`[PENDING: V3.3 HUD MP4 videos]`** |

---

## 5. V3.3 產物歸檔索引（GitHub & Google Drive）

- **GitHub (`origin/main`)**：`[PENDING: final V3.3 commit hash]`（嚴格保留 V3.0 / V3.1 / V3.2 檔案）
- **Google Drive**：`13_V3.3_FlowWarp_PhysRisk_20261225/` — `[PENDING: folder URL upon V3.3 completion]`（含 V3.2 early-stop 消融紀錄＋V3.3 checkpoints / CoreML / HUD MP4 / 完整四代報告）
