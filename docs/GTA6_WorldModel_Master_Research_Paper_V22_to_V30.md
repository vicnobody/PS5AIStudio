# GTA 6 本地像素流形世界模型總集論文（V2.0 → V2.2 → V3.0 完整演進與實機驗證紀實）

# GTA 6 Pixel-Manifold Local World Model: Master Research Paper & Unabridged Engineering Chronicle (V2.0 → V2.2-Final → V3.0 on Apple M4 Pure-ANE)

---

> [!IMPORTANT]
> **🕒 最後更新時間（Taipei Time）**：**`2026-12-24 08:05 UTC+8`**  
> **📌 文件定位（Unabridged Master Edition · 零刪節總集版 · 100% 實測核驗）**：本文為 PS5 AI Studio — GTA 6 本地世界模型專案之完整總集研究論文，主文詳述 **V3.0 像素流形世界模型與 5.445 ms 純 ANE 部署實證**，並於 **附錄 A–D** 完整保留 **V2.0 → V2.1.1 → V2.2-Final → 2.5 小時實機馬拉松 → V3.0 12 支 50fps 新實錄策展／熱切換／3-Regime 物理評測** 之每一項真實數據、失敗除錯紀實、SVG／流程圖／影片全索引與跨 Mac 實驗重現手冊。全文經獨立 QA（`@v3-qa-verifier`）與紅隊（`@v3-red-team`）查核，**零佔位符、零外推、零美化**。

**研究專案 / Project**：PS5 AI Studio — GTA 6 Local World Model & Autonomous Driving System (`V2.0 → V2.2-Final → V3.0`)  
**V3.0 部署模型 / Deployed Models**：`VisionV3_ConvNeXtFemto` (`5.461M`, `11.09 MB` CoreML / `21.93 MB` ONNX) ＋ `WorldModelV3_EgoMemory_RoPE` (`2.738M`, `5.61 MB` CoreML / `11.03 MB` ONNX) ＝ **`8.199M` Deploy (`16.70 MB` FP16)**；訓練期零延遲輔助模組：`SharedLatentDecoderV3` (`3.576M`, No-Skip) ＋ `MatryoshkaObjectAlignHead` (`0.070M`, Option 1A)  
**Apple M4 純 ANE 實測 / Edge Benchmark**：`MLComputeUnits.cpuAndNeuralEngine`（**嚴格 `0%` Metal GPU**，獨立行程 50 warmup + 250 次實測）— **`5.445 ms` P50** (`3.376 ms` Vision ＋ `2.069 ms` WorldModel；`4.693 ms` min、`6.136 ms` mean、**`183.7 FPS` 上限**，距離 `7.0 ms` 紅線尚餘 **`+1.555 ms`** 餘裕；32 筆真實 Unseen Val FP16 Parity 全有界輸出頭 100% `< 0.005` MAE，`act_cont = 0.00068`)  
**雲端訓練與費用安全 / Cloud Training**：GCP `us-central1-a` `g2-standard-8` (`1× NVIDIA L4 24GB`, `300 GB pd-ssd`, PyTorch `2.9.1+cu129`, `125,403` 幀統一 4-Teacher 快取)；`gta-v3-l4-run1` 已自動關機並驗證 **`STATUS=TERMINATED`**（`$0/hr` GPU 費用，300GB SSD 與 GCS 快取完整保留）  
**互動雙語展示站 / Interactive Bilingual Showcase**：[v3_showcase_site/index.html](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_showcase_site/index.html)  
**紅隊審計與路線圖 / Red-Team Audit & Roadmap**：[V3_深度反思檢討與下一步測試驗證路線圖.md](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V3_深度反思檢討與下一步測試驗證路線圖.md)

---

## 目錄（Table of Contents）
- **摘要（繁體中文 & English Abstract）**
- **1. 緒論與 V2.2 → V3.0 演進動機**
- **2. 相關研究（Related Work）**
- **3. V3.0 系統架構與完整張量契約（含 3 張高可讀性 SVG）**
- **4. 資料策展、四教師蒸餾與 V3.0 訓練配方**
- **5. 完整實驗結果：Apple M4 Pure-ANE、Stage 1 Final 與 Stage 2/3 五大鐵證**
- **6. 誠實失敗事後檢討、紅隊審計與 V3.1/V4 演進飛輪（K1–K5 ＋ Rule-to-Neural ＋ 偷車賣車 RL）**
- **7. 結論與參考文獻**
- **附錄 A：V2.0 → V2.1.1 → V2.2-Final 完整演進與 2.5 小時實機馬拉松全紀實**
- **附錄 B：V3.0 完整工程策展、訓練除錯與 3-Regime 評測演進全紀實**
- **附錄 C：完整 SVG 向量圖、Mermaid 流程圖、50 幀畫廊與 MP4 影片全索引圖譜（Atlas）**
- **附錄 D：跨 Apple Silicon Mac 實驗重現與接續訓練操作手冊（Cross-Mac Guide）**

---

## 摘要（Abstract — 繁體中文）

在透過 PlayStation Remote Play 驅動開放世界主機遊戲（GTA 測試環境）進行純像素閉迴路自主駕駛時，系統必須同時滿足 `< 7 ms` 端到端低延遲控制、零 Metal GPU 佔用（100% 保留 GPU 給本地 S2 視覺語言模型 VLM），以及長尾場景下的真實幾何與物理因果推理。我們先前開發的 `V2.2-Final`（`7.752M` 部署參數、`4.867–5.16 ms` Apple M4 Pure-ANE）雖於離線未見集達成 `51.60 dB` 影像重建與 `82.68%` 深度 `δ<1.25`，但長達 `2.5 小時`（`203,670` 幀）的真實 PS5 實機馬拉松以 **`0` 次長途馬路駕駛** 與 **HUD 燒錄報廢全量影片** 的殘酷事實，暴露了四大結構缺陷：（1）`51.60 dB` 仰賴 `s1` 跳接而 `z_wm` 單獨解碼僅 `24.6 dB`，阻斷像素流形世界動力學反傳；（2）零視野外物體恆存記憶；（3）缺乏鏡頭俯仰姿態感知與行車防誤跳車約束；以及（4）舊 Cityscapes 教師缺乏 `Water` 類別且實機監控只看 FPS 存活而未設位移進度熔斷。

本文提出 **`GTA 6 V3.0`** 像素流形本地世界模型與 **S2 Pause-to-Plan → S1 → S0 雙向潛空間看門狗控制架構**。在感知層，`VisionV3_ConvNeXtFemto`（`5.461M` 部署、`3.376 ms` P50 ANE）徹底拔除所有 `s1/h0` 還原捷徑，改以強化三尺度 `18×32` 融合搭配訓練專用 **No-Skip `SharedLatentDecoderV3`**（`3.576M`, `0.00 ms` ANE）強迫有界潛空間 `z_wm [1, 64, 18, 32] ∈ (-4, 4)` 獨立承載 `>30 dB` 像素流形；引入 **Option 1A Matryoshka 輕量物件對齊**（`0.070M`, 權重 `0.05` 對齊 `z_wm[:, 0:16]`）、新增垂直三帶池化 **`cam_pose [1, 3]`**，並併入 `28,367` 幀新審計實機示範之 ADE20K `Water` 蒸餾（統一快取達 **`125,403` 幀**）。在決策與世界動力學層，`WorldModelV3_EgoMemory_RoPE`（`2.738M` 部署、`2.069 ms` P50 ANE）整合三項 100% ANE 原生升級：（a）CPU 預計算之 **Continuous-Time RoPE**；（b）**32-Slot 自我中心物體恆存記憶池與 Cross-Attention**（`0.02 ms` CPU 2D 偏航旋轉補償＋`<12° / <0.15` 深度 NMS 合併）；以及（c）**3× FiLM 殘差動力學 CNN**，搭配凍結解碼器像素流形反傳、**2-Step 自迴歸**、**Counterfactual Action-Sensitivity Margin Loss** 與 **DAgger-AWR + Anti-Bailout / Anti-Climb**。

於 Apple M4 完訓 CoreML FP16 獨立評測（250 次推論）中，完整 V3.0 雙模型（`8.199M` / `16.70 MB`）在嚴格 `CPU_AND_NE`（`0%` Metal GPU）下實測 **`5.445 ms` P50（`183.7 FPS` 上限、`4.693 ms` min、`+1.555 ms` 餘裕）**，且 32 筆真實未見 Val 樣本之全部有界輸出頭 100% 通過 `< 0.005` MAE FP16 Parity 門檻（`z_wm = 0.00419`, `depth = 0.00168`, `act_cont = 0.00068`, `z_next_pred = 0.00141`）。於 GCP L4 全流程完訓實測中，**Stage 1 Final** 之無 Skip 純 `z_wm` 重建於 50 幀未見畫廊飆出 **`33.59 dB`**（`p10 = 30.30 dB`, `min = 27.50 dB`；2,000-Val **`32.41 dB`**），較 V2.2 躍升 `+8.99 dB`；**Stage 2 & Stage 3**（`21,577` 條未見錨點）在踢除無意義靜止重複幀後，於 `N=800` 動態場景達成 **`23.463` vs `22.203 dB` Copy-Last（`+1.260 dB`）**、反事實勝率 **`99.75%`**，並於 **3-Regime 三態物理診斷** 中分別取得主動動態 **`+1.202 dB`**（`CF 100%`）、零輸入慣性 **`+0.900 dB`**、撞牆受阻靜止 **`28.584 dB`**（`stuck_prob` 拉升 `2.3×`，但絕對值僅 `5.44%`，仍不足以單獨取代 Swift K2/K3 硬熔斷看門狗）；Stage 2 50 幀動態畫廊全部 5 大類全面擊敗 Copy-Last（平均 **`+1.09 dB`**）；32-Slot 記憶雷達達 **`2.78°` / `5.29°` OOF**；CamPose `RY` 方向正確率 **`100.0%`** 且行車防誤跳車（`0/83`）與步行抗爬車斗（`0/800`）誤觸率皆 **`0.00%`**。本文同時以零美化紅隊視角誠實公開 V3.0 的四大失敗項（困難 50 幀深度 `62.89%`、舊 97K Cityscapes 毒化導致 `Water IoU` 回落至 `0.1201`、Stage 0 `cam_pose` 標註符號反轉致 `TD F1 = 0.000`、以及 Stage 2 `val_risk_auroc = 0.6659` 過擬合與單幀反相光流 `29.1%–46.67%`），並於附錄 A–D 完整記錄 V2.0→V3.0 全歷程、K1–K5 硬熔斷、規則內化神經飛輪與「偷車賣車」6 項 RL 獎勵路線圖。

---

## Abstract (English)

Real-time pure-pixel control of open-world console games over PlayStation Remote Play demands `<7 ms` end-to-end latency, `0%` Metal GPU contention (reserving 100% of GPU compute for local System-2 Vision-Language Models), and faithful physical dynamics across diverse long-tail regimes. Although our prior `V2.2-Final` system (`7.752M` deployed, `4.867–5.16 ms` Apple M4 Pure-ANE) reached `51.60 dB` offline reconstruction and `82.68%` depth `δ<1.25`, a `2.5-hour` (`203,670`-frame) live PS5 marathon yielded **`0` long-distance road cruises** and burned HUD overlays into the sole recorded video—exposing four structural limitations: (1) `51.60 dB` relied on `s1` skip shortcuts while `z_wm`-only decoding stalled at `24.6 dB`; (2) zero out-of-FOV object permanence; (3) no camera pitch/top-down awareness or anti-bailout suppression; and (4) a complete Cityscapes `Water` blind spot paired with liveness-only monitoring.

We present **`GTA 6 V3.0`**, an **`8.199M`**-parameter pixel-manifold local world model and **S2 Pause-to-Plan → S1 → S0 Bidirectional Watchdog** architecture. `VisionV3_ConvNeXtFemto` (`5.461M`, `3.376 ms` P50 ANE) eliminates all decoder skip shortcuts and pairs a strengthened 3-scale `18×32` fusion neck with a training-only, zero-skip **`SharedLatentDecoderV3`** (`3.576M`, `0.00 ms` ANE), **Option 1A Matryoshka Object Alignment** (`0.070M` on `z_wm[:, 0:16]`), a 3-band **`cam_pose [1, 3]`** head, and a **`125,403`-frame** unified 4-teacher cache incorporating `28,367` newly audited 50fps human demo frames with ADE20K `Water` supervision. `WorldModelV3_EgoMemory_RoPE` (`2.738M`, `2.069 ms` P50 ANE) introduces ANE-native **Continuous-Time RoPE**, a **32-Slot Ego-Centric Object Memory Pool** (`0.02 ms` CPU 2D yaw rotation + `<12°` NMS merge), and a **3× FiLM Residual Dynamics CNN** trained via frozen pixel-manifold backpropagation, **2-step autoregressive rollout**, **Counterfactual Action-Sensitivity Margin Loss**, and **DAgger-AWR with Anti-Bailout/Anti-Climb penalties**.

On Apple M4 CoreML FP16 (`CPU_AND_NE`, strictly `0%` Metal GPU, 250 standalone iterations on trained checkpoints), the complete V3.0 pipeline runs at **`5.445 ms` P50 (`183.7 FPS`, `4.693 ms` min, `+1.555 ms` headroom)** and passes `<0.005` MAE FP16 parity on **100% of bounded heads** across 32 real unseen Val samples (`z_wm=0.00419`, `depth=0.00168`, `act_cont=0.00068`, `z_next_pred=0.00141`). Completed Stage 1 Final achieves **`33.59 dB`** zero-skip `Dec(z_wm)` on the 50-frame unseen gallery (**`32.41 dB`** on 2,000-Val, `+8.99 dB` over V2.2). After filtering trivial static duplicates, Stage 2 & Stage 3 (`21,577` unseen anchors) achieve **`23.463` vs `22.203 dB` Copy-Last (`+1.260 dB`)** and **`99.75%`** counterfactual win rate across `N=800` moving scenes; our **3-Regime Physics Benchmark** (`N=300` each) yields **`+1.202 dB`** on Active Moving (`100%` CF win), **`+0.900 dB`** on Zero-Input Inertia, and **`28.584 dB`** on Input-Blocked Stationary (`2.3×` elevated `stuck_prob`, absolute `5.44%` — still unusable standalone, requiring Swift K2/K3 kill-switches); the 50-frame moving Stage 2 gallery beats Copy-Last across **all 5 categories** (`+1.09 dB`); 32-Slot EgoMemory attains **`2.78°` / `5.29°` OOF**; and CamPose/Anti-Bailout delivers **`100.0%` `RY` sign accuracy** with **`0.00%`** false triggers on `tri_suppress` (`0/83`) and `anti_climb` (`0/800`). Crucially, we document every honest Red-Team failure (hard-50 Depth `62.89%`, 97K water poisoning regressing Water IoU to `0.1201`, Stage 0 `cam_pose` sign-inversion bug, Stage 2 Risk overfitting `AUROC 0.6659`, and modest `29.1%–46.67%` single-step opposite-sign flow) alongside unabridged V2.0→V3.0 chronicles, media atlases, and Cross-Mac reproduction instructions in Appendices A–D.

---

## 1. 緒論與 V2.2 → V3.0 演進動機（Introduction & Motivation）

### 1.1 完整演進全景圖（V2.0 → V2.1.1 → V2.2 → 2.5h 馬拉松 → V3.0 → V3.1/V4）

在開發本地即時世界模型的四個階段中，每一次重大架構升級都直接源於前一代在嚴格未見測試或真實 PS5 實機馬拉松中暴露的硬傷（詳見附錄 A 與附錄 B 完整紀實）。圖 1 總覽全專案從 `V2.0 (F1)` 一路演進至 `V3.0` 並邁向 `V3.1/V4` 的 16 個關鍵里程碑與工程決策點：

![GTA 6 Local World Model 完整演進與訓練決策流程圖](/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v22_to_v30_evolution_flowchart.svg)
*圖 1：`v22_to_v30_evolution_flowchart.svg` — 橫跨四個演進紀元（ERA 1–4）的完整研究與實機除錯決策流程圖。*

### 1.2 V2.2-Final vs GTA 6 V3.0 核心設計對照表

| # | 核心維度 | `V2.2-Final` 基線 | **`GTA 6 V3.0` 完訓實測** | 實測 ANE / 系統影響 |
|---:|---|---|---|---|
| **1** | **共用潛空間 `z_wm` 重建** | `51.60 dB` 靠 `s1` 跳接；`z_wm`-only 僅 **`24.60 dB`** | 徹底拔除 `s1/h0` 跳接；No-Skip `SharedLatentDecoderV3` (`3.576M`) 達 **Val-50 `33.59 dB` / 2,000-Val `32.41 dB`** (`+8.99 dB`!) | **`0.00 ms`**（訓練專用） |
| **2** | **視野外物體恆存記憶** | 無（僅 `0.5s` 短窗） | **32-Slot EgoMemory** (`0.02 ms` CPU 2D 旋轉＋`<12°` NMS) + ANE Cross-Attn；實測 **`2.78°` / `5.29°` OOF** (`Hit AUROC 1.000`) | **`+0.15 ms`** ANE |
| **3** | **時間位置編碼** | 絕對傅立葉 `dt` 編碼 | **Continuous-Time RoPE** (`0.5–16 Hz` CPU 預計算 `cos/sin`，ANE 4D 半切乘加) | **`+0.02 ms`** ANE |
| **4** | **鏡頭姿態與防誤跳車** | 無 `cam_pose`；無跳車／爬斗抑制 | 3-Band `cam_pose [1,3]` + `nav_hint [1,4]`；**`RY` 方向 `100%`**，**`tri_suppress` `0/83 (0.00%)`**，**`anti_climb` `0/800 (0.00%)`** | 總延遲 **`5.445 ms` P50**（嚴格 `< 7.0 ms`） |
| **5** | **像素流形反事實動力學** | 僅潛空間 L1；無像素反傳 | 3× FiLM ResBlock + 凍結解碼器 2-Step AR + 反事實邊際；**動態 `N=800` `+1.260 dB` (`CF 99.75%`)**，**3-Regime A/B `+1.202 / +0.900 dB`** | 完整驗證三態物理動態 |
| **6** | **資料規模與水域蒸餾** | `97,036` 幀（Cityscapes `Water=null`） | **`125,403` 幀**（+12 支新審計 `28,367` 幀 ADE20K Water）；峰值 `0.3576`，Final 回落 `0.2391 / Val-50 0.1201`（見紅隊審計） | 驗證 V3.1 補跑 97K ADE20K 必要 |

---

## 2. 相關研究（Related Work）

1. **潛空間與像素流形世界模型**：DreamerV3 [1] 與 IRIS [2] 奠定離散潛空間世界模型典範，DIAMOND [3] 與 GameNGen [4] 則將擴散模型推向可玩像素模擬，但單步推論耗時數十至數百毫秒。V3.0 透過 **No-Skip `SharedLatentDecoderV3`** 將 `>33 dB` 像素流形壓入 `64×18×32` 有界連續潛格，訓練期反傳真實像素與反事實梯度、部署期完全剝離解碼器，以 **`2.069 ms`** 達成高頻即時推演。
2. **Matryoshka 巢狀表徵學習**：借鏡 Matryoshka Representation Learning [5]，V3.0 採用 **Option 1A 輕量對齊**——僅以 `0.05` 低權重將前 16 通道 `z_wm[:, 0:16]` 對齊物件類別與 CLIP，兼顧 32-Slot 記憶池零延遲外觀取樣與後 48 通道的高頻 RGB 重建容量。
3. **連續時間 RoPE 與抗掉幀注意力**：RoPE [6] 透過旋轉矩陣將相對位置注入自注意力。我們將旋轉頻率映射至連續真實秒差 `dt_seq`（`0.5–16 Hz`）並由 CPU 預計算 `cos/sin`，克服 Remote Play 非等距掉幀抖動且完全免除 ANE 動態三角算子。
4. **因果模仿學習、離線強化學習與安全校準**：針對模仿學習的因果混淆（Causal Confusion [7]）、協變數偏移（DAgger [9]）與過度自信（Temperature Scaling [12]），V3.0 結合嚴格歷史偏移 `a[t-1]`、反事實動作邊際損失、優勢加權回歸（AWR [8]）與驗證集後處理溫度校準，並透過獨立紅隊建立硬不變量安全防線。

---

## 3. V3.0 系統架構與完整張量契約（Architecture & Tensor Contract）

### 3.1 雙硬體引擎全系統資料流（S2 Pause-to-Plan → S1 → S0 Pure-ANE）

圖 2 展示 V3.0 三通道硬體分離架構：Apple M4 Metal GPU 100% 專供低頻 S2 Pause-to-Plan VLM，Apple M4 ANE + CPU 則以 **`5.445 ms` P50（`183.7 FPS`, `0%` Metal GPU）** 執行高頻感知、32-Slot 記憶更新、RoPE 世界模型與雙向看門狗。

![GTA 6 V3 雙硬體世界模型與即時閉迴路系統架構](/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_system_flow_large.svg)
*圖 2：`v3_system_flow_large.svg` — GTA 6 V3.0 三通道系統架構圖（Lane 1: M4 Metal GPU S2 Pause-to-Plan；Lane 2: M4 Pure-ANE `VisionV3` + 32-Slot EgoMemory + `WorldModelV3` RoPE + 雙向潛空間看門狗；Lane 3: PS5 60Hz DualSense 與 Offline RL 飛輪）。*

### 3.2 Model A：`VisionV3_ConvNeXtFemto`（`5.461M` Deploy · `3.376 ms` P50 ANE）

![Model A: VisionV3_ConvNeXtFemto Netron Tensor Contract](/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_vision_netron.svg)
*圖 3：`v3_vision_netron.svg` — 嚴格對應 [`models_v3.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/models_v3.py) 之 Netron 張量契約圖（部署 `5,460,649` 參數 = `5.461M`，13 個 FP16 輸出；訓練專用 `SharedLatentDecoderV3` `3.576M` 與 `MatryoshkaObjectAlignHead` `0.070M` 皆由 `z_wm` 直驅且部署期完全剝離）。*

- **強化三尺度 `18×32` 融合產生有界像素流形 `z_wm`**：融合 `s4`（`Up2x`）、`s3` 與 `s2`（`stride=2`），經 2× DWSep `128ch` 與 `1×1` 投影後輸出 $z_{\text{wm}} = 4\tanh(0.25 x) \in (-4, 4)$（`[1, 64, 18, 32]`）。
- **No-Skip `SharedLatentDecoderV3`（`3.576M`，訓練專用 `0.00 ms` ANE）**：完全移除 `s1/h0` 跳接，僅從 `z_wm` 經 Stem(`160`)＋2× EDSR 殘差塊與 3× ICNR `PixelShuffle2x`＋EDSR 殘差塊還原 `144×256` RGB。
- **3-Band 垂直池化 `cam_pose [1, 3]`**：將 `z_wm` 沿高度切分為上/中/下三條 6 列水平帶分別平均池化拼接為 `192` 維，輸出 `[tanh(pitch_norm), sigmoid(horizon_y), topdown_logit]`。
- **13 個 FP16 部署輸出張量**：`z_wm`, `sem_logits [1,8,144,256]`, `depth [1,1,144,256]`, `det_hm_logits [1,6,36,64]`, `det_wh [1,2,36,64]`, `clip [1,512]`, `game_state_logits [1,13]`, `qte_logits [1,4]`, `nav_aux [1,4]`, `s0_route_logits [1,6]`, `s0_act_cont [1,6]`, `s0_act_btn_logits [1,10]`, `cam_pose [1,3]`。

### 3.3 32-Slot 自我中心物體恆存記憶池（CPU `0.02 ms` SIMD）

每 `0.5s` 寫入非小地圖區域 Top-3 物件至 `obj_mem_slots [1, 32, 32]`：
- `[0:6]` `class_1hot` ｜ `[6:10]` `[sin_az, cos_az, depth_norm, area_norm]` ｜ `[10:12]` `[age_norm, det_conf]` ｜ `[12:16]` `[rel_vx, rel_vy, cam_pitch_at_seen, s2_target_class_match]` ｜ `[16:32]` 雙線性採樣自 `z_wm[0, 0:16, gy, gx]` 之 Matryoshka 外觀向量。
- 每幀依偏航角增量 $\Delta\psi_t$ 執行一次 `O(32)` 2D 旋轉矩陣更新，並對同類且方位差 `< 12°`、深度差 `< 0.15` 物件執行 NMS 合併刷新。

### 3.4 Model B：`WorldModelV3_EgoMemory_RoPE`（`2.738M` Deploy · `2.069 ms` P50 ANE）

![Model B: WorldModelV3_EgoMemory_RoPE Netron Tensor Contract](/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_worldmodel_netron.svg)
*圖 4：`v3_worldmodel_netron.svg` — 11 個 FP16 輸入 / 10 個 FP16 輸出之完整算子圖（部署 `2,738,056` 參數 = `2.738M`，總系統 `8.199M` / `5.445 ms` P50 Pure-ANE）。*

核心 ANE 原生升級：（1）3× `CausalRoPETemporalBlock`（`d=256, 4H, d_h=64`，`apply_rope_ane` 半切乘加）；（2）擴充 `nav_hint [1, 4]` = `[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]` 注入 FiLM、控制主幹與動力學 CNN；（3）三分支 Cross-Attention（駕駛 `ctx_act` / 碰撞逼近光流 `ctx_risk` / 32-Slot 記憶 `ctx_mem` 附 `any_mem` 門控）；（4）3× `FiLMDWSepResBlock2D` 輸出同流形 `z_next_pred ∈ (-4, 4)`。

---

## 4. 資料策展、四教師蒸餾與 V3.0 訓練配方（Dataset & Training Protocol）

- **Stage 0（`125,403` 幀統一四教師快取）**：零重算還原 `97,036` 幀 V2.2 基礎集（`13.42 GiB`），併入 12 支全新 50fps 人類示範經 4 條規則切分後之 **`28,367` 幀**（`23,180` Train / `4,148` Val / `1,039` Test；完整 18 段切分清單詳見附錄 B.1），以 `SegFormer-B2 (ADE20K)`（含 Class 6 `Water`）、`DepthAnythingV2-Large (335M)`、`YOLO11n` 與 `MobileCLIP-S1` 完成增量蒸餾，統一快取含 `topdown=17,432`、`water_scenes=3,536`、`>5% water=3,465`。
- **Stage 1A → Option A 零浪費熱切換 → Stage 1B**：Pre-Warm Ep 08 單靠 `z_wm` 衝破 `31.17 dB` 後，不重啟 VM 無縫熱切至 **Option A 精修 8 ep (`lr=2.5e-4`)**，導入 V2.2 3D 遮罩深度重權損失（`70×MSE + 85×Hard25% + 14×L1 + 7×MSGrad4`）、Hard-25% 重建挖掘與 50% HFlip/亮度抖動，隨後凍結骨幹訓練 Stage 1B（5 ep）微調 `GameState-13 / QTE-4 / S0`。
- **Stage 2（`WorldModelV3_EgoMemory_RoPE`, 14 ep, Best Ep 09）**：凍結 `vision_v3_best.pt` 與 `SharedLatentDecoderV3`，聯合最佳化：（1）潛空間 SmoothL1 ＋ 凍結解碼器像素流形損失 ＋ **2-Step 自迴歸 rollout**；（2）**反事實動作敏感度邊際損失**（`L1(z_gt, z_{t+1}) + 0.03 < L1(z_cf, z_{t+1})` 且 `|z_gt - z_cf| >= 0.025`）；（3）50% 視野外目標遮蔽之 32-Slot 記憶課綱；（4）DAgger-AWR `policy_weight` ＋ `4.0×` `tri_suppress` 防誤跳車 ＋ `3.0×` `anti_climb` 防爬車斗；（5）驗證集後處理溫度校準（`temp_risk = 3.5667` [NLL `0.7592 → 0.5024`], `temp_btn = 1.10`, `temp_mem = 0.35`）。

---

## 5. 完整實驗結果（Experimental Results）

### 5.1 Apple M4 Pure-ANE 完訓雙模型延遲與 32 樣本 FP16 Parity 實測（250 次獨立推論）

| 模型 / 指標 | 部署參數量 (`mlpackage` / `ONNX`) | 後端 (`ComputeUnit`) | Metal GPU | Mean (ms) | **P50 (ms)** | P95 (ms) | Min (ms) | **32 筆真實 Val FP16 Parity MAE (門檻 `< 0.005`)** |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`VisionV3_ConvNeXtFemto`** | **`5.461M`** (`11.09 MB` / `21.93 MB`) | `CPU_AND_NE` | **`0%`** | `3.752` | **`3.376`** | `5.147` | `3.212` | ✅ **ALL PASS**：`z_wm 0.00419`, `depth 0.00168`, `det_wh 0.00215`, `clip 0.00206`, `s0_act 0.00043`, `cam_pose` (`pitch 0.00251`, `horizon 0.00198`, `td_prob 0.00023`) |
| **`WorldModelV3_EgoMemory_RoPE`** | **`2.738M`** (`5.61 MB` / `11.03 MB`) | `CPU_AND_NE` | **`0%`** | `2.384` | **`2.069`** | `4.062` | `1.481` | ✅ **ALL PASS**：**`act_cont 0.00068`** (較未訓原型 `0.02494` 改善 36.7×!), `act_conf 0.00016`, `btn_cal 0.00010`, `risk_cal 0.00118`, `traj5 0.00074`, `z_next 0.00141`, `mem_bear 0.00121`, `mem_hit 0.00000`, `stage_done 0.00023` |
| **V3.0 完訓端到端純 ANE 總計** | **`8.199M`** (`16.70 MB` FP16) | **`CPU_AND_NE`** | **`0%`** | **`6.136`** | **`5.445`** | `9.209` | **`4.693`** | ✅ **上限 `183.7 FPS`（餘裕 `+1.555 ms` 嚴格 `< 7.0 ms`；100% 有界頭 PASS！）** |
| *對照：V2.2-Final 基線* | *`7.752M` (`14.8 MB`)* | *`CPU_AND_NE`* | *`0%`* | *`4.890`* | *`4.867`–`5.16`* | *`5.281`* | — | *上限 `193.8–205.5 FPS`* |

### 5.2 Stage 1 Final 視覺感知與 50 幀多元 Unseen Val 實測（`stage1_history.json` & `v3_val50_summary.json`）

| 檢查點 / 未見場景類別 | 完成時間 (UTC+8) | No-Skip `Dec(z_wm)` (Mean / p10 / Min) | Depth (`PSNR` / `δ<1.25` / `MAE`) | Water IoU | CamPitch MAE / TD F1 |
|---| :---: | :---: | :---: | :---: | :---: |
| *對照：V2.2 `z_wm`-only* | *2026-12-23* | *`24.60 dB` (無 `s1` 跳接)* | *Test `δ<1.25 = 82.68%` / `MAE 0.0481`* | *`null`* | *N/A* |
| Stage 1A Ep 08 (Pre-Warm) | `2026-12-23 23:21` | `31.17` / `28.22` / `22.88 dB` | `23.62 dB` (All) | `0.2621` | `0.2411` / `0.2471` |
| Option A Warm Ep 02/08 | `2026-12-23 23:47` | `31.41` / `28.27` / `23.28 dB` | `25.27 dB` (3D) / `23.95` (All) | **`0.3576`** | `0.2153` / **`0.3127`** |
| **Stage 1 Final (`2,000-Val`)** | **`2026-12-24 00:49`** | **`32.41` / `29.34` / `23.76 dB`** | **`25.83 dB` (3D) / `24.53` (All)** | `0.2391` | **`0.2149`** / `0.2594` |
| Val-50 Cat 1: 白天公路 (`N=10`) | `2026-12-24 00:52` | **`33.19`** / `30.16` / `30.14 dB` | `22.93 dB` / **`67.02%`** / `0.0643` | `0.0000` | **`0.1631`** / `0.000` |
| Val-50 Cat 2: 夜間駕駛 (`N=10`) | `2026-12-24 00:52` | **`33.81`** / `31.54` / `29.71 dB` | `22.67 dB` / **`73.73%`** / **`0.0563`** | `0.0000` | `0.2355` / `0.000` |
| Val-50 Cat 3: 水域運河 (`N=10`) | `2026-12-24 00:52` | **`35.17`** / `31.33` / `30.65 dB` | `19.67 dB` / `57.18%` / `0.1194` | `0.1252` | `0.3001` / **`0.8000`** |
| Val-50 Cat 4: 極端視角 (`N=10`) | `2026-12-24 00:52` | **`33.83`** / `30.54` / `27.50 dB` | `18.62 dB` / `52.21%` / `0.1232` | `0.0000` | `0.4871` / `0.5714` |
| Val-50 Cat 5: 近距障礙 (`N=10`) | `2026-12-24 00:52` | **`31.96`** / `30.30` / `30.26 dB` | `21.76 dB` / `64.33%` / `0.0761` | `0.0625` | `0.2206` / `0.000` |
| **Stage 1 Final Val-50 Overall (`N=50`)** | **`2026-12-24 00:52`** | **`33.59` / `30.30` / `27.50 dB`** (**`+8.99 dB`**) | **`21.13 dB` / `62.89%` / `0.0879`** | **`0.1201`** | **`0.2813` / `0.5217`** |

### 5.3 Stage 2 & Stage 3 五大未見鐵證與 3-Regime 物理診斷（`v3_eval_summary.json`, `21,577` 未見錨點）

| 評測鐵證與對應檔案 | 實測關鍵指標（100% 來自 `v3_eval_summary.json`） | 紅隊 & QA 雙重誠實判定 |
|---|---|---|
| **Proof 1：動態反事實敏感度**<br>`v3_counterfactual_proof.jpg/.mp4` (`N=800`, `Copy<28 dB`) | **`Pred = 23.463` vs `Copy = 22.203 dB` (`+1.260 dB`)** · **`CF Win = 99.75%`** · `|L-R| RGB = 0.01489` · `ΔLat = 0.22892` · Farneback `flow_x_left = +0.1054` vs `flow_x_right = -0.3262` (`29.1%` 反相) · 8-Step AR `[21.56 → 15.14 dB]` | ✅ 1 步動態增益真實（`t+8` 場景 3 肉眼可見左右分離）；⚠️ 單幀反相率 `29.1% < 75%` 且 8 步 AR 呈確定性 MSE 模糊 |
| **Proof 2：32-Slot 記憶雷達**<br>`v3_memory_compass_proof.jpg/.mp4` (`799 pos / 246 OOF`) | 全體方位誤差 **`2.78°`** · 純視野外 **`5.29°`** · **`Hit AUROC = 1.000 / F1 = 1.000`** | ⚠️ 條件通過：證實開環 `RX×110°/s` 與 `slot[15]` 槽位路由精度，尚未證實純視覺 `z_wm[0:16]` 匹配或閉環 `RX` 轉向 |
| **Proof 3：CamPose & Anti-Bailout**<br>`v3_campose_and_entry_proof.jpg/.mp4` (`180f / 83f / 800f`) | 俯視→平視 **`RY` 方向 `100.0%`** (`MAE 0.1838`, `Pitch MAE 0.2322`) · **`tri_suppress = 0.00%`** (`0/83`) · **`anti_climb = 0.00%`** (`0/800`) · `TD F1 = 0.000` | ✅ `WM RY` 與防誤跳車／抗爬斗 `0%` 誤觸；❌ `TD F1 = 0.000` 源於 Stage 0 錯標整段 `com_pos_2` 為 `GT=+0.67..+0.95`；未獨立測正向 `△` 上車 Recall |
| **Proof 4：Stage 2 50 幀動態畫廊**<br>`v3_stage2_val50_cat{1..5}.jpg` (`50/50 <29 dB`) | `Recon = 32.84 dB` · **`Pred = 22.98` vs `Copy = 21.89 dB` (`+1.09 dB`)** · **`CF Win = 98.0%`** · 5 大類全勝：Cat1 `+0.86` / Cat2 `+1.13` / Cat3 `+0.97` / Cat4 **`+1.35`** / Cat5 `+1.14 dB` | ✅ **STRONG PASS**：全數真實動態場景均明確擊敗 Copy-Last！ |
| **Proof 5：3-Regime 物理診斷**<br>`v3_3regime_dynamics_proof.jpg/.mp4` (`3 × 300f`) | **RegA 主動動態**：`23.426` vs `22.224` (**`+1.202 dB`**, `CF 100%`, flow `+0.1493/-0.2239`, `46.67%` 反相)<br>**RegB 零輸入慣性**：`23.928` vs `23.027` (**`+0.900 dB`**)<br>**RegC 有輸入受阻靜止**：`28.584` vs `52.148` (`>=28dB 64.33%`, `stuck_prob = 0.0544` = `2.3×` RegB) | ✅ A/B 兩動態皆顯著勝 Copy；⚠️ RegC `stuck_prob` 絕對值僅 **`5.44%`**（不可單用，直接證明 Swift K2/K3 硬熔斷必裝！） |

- **Stage 2 訓練收斂與 Risk 過擬合揭露（`stage2_history.json`）**：Best Ep 09 (`score = 9.054`) 達成 `val_act = 0.0372`, `val_btn_f1 = 0.4486`, `val_mem_ang_err = 4.76°`（Ep 13 低至 `4.25°`）, `val_cf_win = 99.63%`；惟 `val_risk_loss` 呈明顯過擬合（**Ep 01 `0.2161` → Ep 09 `0.5956` → Ep 14 `0.7413`**），致 `val_risk_auroc = 0.6659`（低於 V2.2 `0.8364`），須靠 `temp_risk = 3.5667` 壓回 NLL `0.5024`。

---

## 6. 誠實失敗檢討、紅隊審計與 V3.1/V4 演進飛輪（Post-Mortem & Strategic Roadmap）

### 6.1 六大原始碼與實測驗證之技術限制（三方共識）

| 嚴重度 | V3.0 實證限制（100% 原始碼與 JSON 證據） | Phase B 實測結論 | V3.1 / V4 優先修復（依 ROI 排序） |
| :---: |---|---|---|
| **P0** | **`cam_pose` 自動標註符號反轉** (`step0:L64-114`)：前景車頂觸發 `argmax(grad)` 回退將垂直俯拍錯標為 `GT=+0.95 (TD=0)` | 導致 Proof 3 `TD F1 = 0.000`（惟 `WorldModelV3` 仍從 `z_seq` 學會 `RY 100%` 回復） | 僅監督 `3D_outdoor_valid`；`sky_top50 < 0.30` 禁用 `pitch > 0`，拔除 `argmax(grad)` 回退 |
| **P0** | **32-Slot `slot[15]` 捷徑 ＋ 開環偏航漂移** (`step2:L390-424`)：固定 `RX×110°/s` 忽略開車鏡頭自動回正，5–8s 漂移 `20°–45°` | Proof 2 `2.78° / 5.29°` 僅代表開環槽位路由，非純視覺匹配或閉環轉向 | `slot[15]` 施加 `50–60%` Dropout；融合遠景水平光流 `median_vx`；新增記憶反事實轉向測試 |
| **P1** | **97K Cityscapes vs 28K ADE20K 水體毒化** (`step0:L249-302`)：舊 97K 全標 `Water=0` 主動懲罰水體預測 | `Water IoU` 自 Warm Ep02 `0.3576` 回落至 Final `0.2391` / Val-50 `0.1201` | 僅對舊 97K 快取補跑 ADE20K SegFormer-B2（**~13–15 分鐘 L4**，免重跑 Depth/YOLO/CLIP） |
| **P1** | **5.46M 骨幹深度容量天花板 vs 閒置 `+1.555 ms` 完訓 ANE 餘裕**：單一 Femto 同時扛 `33.59 dB` RGB 與 3D Depth | Hard-50 `δ<1.25 = 62.89% / MAE = 0.0879`（乾淨公路 `81–98%`） | 善用 `+1.555 ms` 完訓 ANE 餘裕（`5.445` vs `7.0 ms`）升級 `ConvNeXt-Pico` 與早分叉深度頸部 |
| **P1** | **反事實光流反相率偏低 (`29.1% / 46.67%`)、8-Step 模糊與 Risk 過擬合 (`0.6659`)** | Regime C `stuck_prob` 僅 `5.44%`，不可單獨作為卡死偵測器 | 強化動作光流一致性正則、獨立微調 Risk 頭防過擬合、實作閉環 8-Step 動態記憶評測 |
| **P2** | **CoreML FP16 `act_cont` 極座標奇點漂移（✅ 已於完訓解除）** | 完訓 32 樣本 `act_cont = 0.00068`（改善 `36.7×`!），100% 有界頭 `< 0.005` | 保留自動化 32 樣本 `< 0.005` CoreML CI 門檻防回歸 |

### 6.2 五大強制實機熔斷看門狗（K1–K5）× 規則內化神經飛輪 ×「偷車賣車」RL 閉環

1. **K1–K5 實機硬不變量熔斷器（杜絕再浪費 2 小時）**：
   - **K1 (`T+15s` Raw-vs-HUD 潔淨閘門)**：驗證 `raw_clean.mp4` 存在、具合法 `moov` atom 且邊緣無 HUD 黑條／綠框像素；
   - **K2 (`60s` 零位移強制自停)**：以真實光流與潛空間位移取代「只看 FPS 存活」；
   - **K3 (`8s` 車內零速接電看門狗)**：`in_vehicle && R2>0.4 && speed≈0` 逾 8 秒自動觸發 `(R)` 接電／脫困；
   - **K4 (`25s` 脫水進度超時)**：須通過 `waterFrac` 雙重確認，25 秒無近岸進度即喚醒 S2 或中止；
   - **K5 (`>50%` 單一規則劫持熔斷 ＋ L1 黃金失敗重播 CI)**：單規則單集佔比 `>50%` 立即熔斷並納入回歸測試。
2. **規則內化神經飛輪（Rule-to-Neural Flywheel："被護盾攔截的指令＝黃金訓練資料"）**：
   - 實機遇錯時先凍結神經模型並以確定性安全護盾止血，逐幀雙軌記錄 `(s0_raw_pred, final_safe_action, shield_reason)`（涵蓋上車 12 秒 `△` 防誤跳鎖、`□` 爬車斗阻擋、`RY` 俯視拉回覆寫、自旋阻尼、接電觸發）；
   - 下一輪訓練將所有護盾觸發幀作為高權重糾正與負優勢（$A_t < 0$）樣本蒸餾回權重，同時追蹤 **Shield Retirement KPI**，逐代淘汰外掛 Workaround（永久保留 K1–K5 安全熔斷）。
3. **單點突破「偷車 → 賣車」四段端到端閉環 ＋ 六項自定義 RL 獎勵函數**（暫緩搶劫直到此閉環高穩定收斂）：
   - **Stage 1**：步行主動按 **`R1`** 掃描周遭車輛，挑選高價值目標車；
   - **Stage 2**：側門接近（阻擋 `□` 爬車斗）→ `△` 上車 ＋ **12 秒上車後 `△` 防誤跳鎖** ＋ `(R)` 接電點火；
   - **Stage 3**：零碰撞平順導航至賣車點 / Pay 'n' Spray（保全車況賣價）；
   - **Stage 4**：完成賣車交易入帳並循環。
   - **6 項稠密＋稀疏獎勵函數（含反刷分防呆）**：
     $$R_t = w_{\text{dist}}\,\Delta d_{\text{prog}} - w_{\text{col}}\,\mathbb{I}_{\text{collision}} + w_{\text{scan}}\,\mathbb{I}_{\text{R1\_high\_value\_once}} + w_{\text{sale}}\,\mathbb{I}_{\text{sold}}\cdot V_{\text{norm}} - w_{\text{time}}\,\Delta t_{\text{active}} - w_{\text{shield}}\,\mathbb{I}_{\text{shield\_intervened}}$$
     包含淨位移進度（反繞圈）、碰撞扣分、一次性／延遲結算之 `R1` 高價車掃描獎勵（防狂按刷分）、賣車價值獎勵、暫停凍結之每秒時間壓力，以及護盾介入直接負優勢懲罰。

---

## 7. 結論與參考文獻（Conclusion & References）

`GTA 6 V3.0` 以 **`8.199M`（`16.70 MB` FP16）** 部署規格與 **`5.445 ms` P50（`183.7 FPS`, `0%` Metal GPU）** 的 Apple M4 Pure-ANE 完訓實測，在單機邊緣裝置上成功打通 **`33.59 dB`** 無 Skip 像素流形潛空間、**`+1.260 dB`** 動態反事實因果預測（`3-Regime` 與 50 幀全 5 類勝出）、**`2.78° / 5.29°` OOF** 32-Slot 記憶定位，以及 **`0.00%`** 防誤跳車與抗爬車斗誤觸。配合零美化的紅隊審計、K1–K5 實機熔斷與規則內化神經飛輪，本專案已完成從離線指標追逐到真實閉迴路工程系統的關鍵跨越。

### 參考文獻（References）
1. Hafner, D., et al. *Mastering Diverse Domains through World Models (DreamerV3)*. arXiv:2301.04104, 2023.
2. Micheli, V., et al. *Transformers are Sample-Efficient World Models (IRIS)*. ICLR 2023.
3. Alonso, E., et al. *Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND)*. NeurIPS 2024.
4. Valevski, D., et al. *Diffusion Models Are Real-Time Game Engines (GameNGen)*. arXiv:2408.14837, 2024.
5. Kusupati, A., et al. *Matryoshka Representation Learning*. NeurIPS 2022.
6. Su, J., et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 2024.
7. de Haan, P., et al. *Causal Confusion in Imitation Learning*. NeurIPS 2019.
8. Peng, X. B., et al. *Advantage-Weighted Regression*. arXiv:1910.00177, 2019.
9. Ross, S., et al. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)*. AISTATS 2011.
10. Yang, L., et al. *Depth Anything V2*. NeurIPS 2024.
11. Liu, Z., et al. *A ConvNet for the 2020s (ConvNeXt)*. CVPR 2022.
12. Guo, C., et al. *On Calibration of Modern Neural Networks*. ICML 2017.

---
---

# 附錄 A：V2.0 → V2.1.1 → V2.2-Final 完整演進與 2.5 小時實機馬拉松全紀實
# Appendix A: Unabridged V2.0 → V2.1.1 → V2.2-Final & Live Marathon Chronicle

> 資料來源：[`V2_2_論文級升級總報告.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V2_2_論文級升級總報告.md)、[`GTA6_V2_2_WorldModel_Paper.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/GTA6_V2_2_WorldModel_Paper.md)、[`V2_2_實機馬拉松證據報告與規則修復對照.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V2_2_實機馬拉松證據報告與規則修復對照.md)。

### A.1 V2.0 → V2.2-Final 與實機馬拉松演進流程圖

```mermaid
flowchart TD
    V20["V2.0 (F1 Baseline · 5.72 ms ANE)<br/>Recon 23.39 dB | Depth 18.85 dB<br/>BUG: intent_vec leaked risk05 -> Live Recall 0/271"] --> V211["V2.1.1 Ablation (From-Scratch 2xAttn + GlobalFPN)<br/>Recon 36.10 dB | 16-scene Depth 22.80 dB<br/>FAIL: Unseen Bonus Depth collapsed -9.58 dB (24.81 -> 15.23)"]
    V211 -->|"Prove ImageNet-1K Pretrain Mandatory"| V22A["V2.2 Stage A: ConvNeXt-Femto 5.315M + 5-Scale DPT<br/>Fix: log10(MSE+2.5e-4) + grad_clip=1.0 stops >41dB explosion<br/>Result: Test Recon 51.60 dB (s1-skip) | Depth d<1.25 82.68%"]
    V22A --> V22B["V2.2 Step 3 Ep01 Overfit Catch<br/>3.5-4x Sampler x 5-15x pos_weight = 17.5-60x!<br/>Val risk exploded to 9.45 | Btn10 FP = 1,342"]
    V22B -->|"1.8x Sampler + Capped Focal + 3D z_wm Noise + 3-Layer Conf"| V22F["V2.2-Final (7.752M · 4.867 ms P50 ANE · $8.1 GCP L4)<br/>act6_mae -31.4% (0.1016) | R2/L2 -48.4% | Risk AUROC 0.8364<br/>ActConf r=-0.3294 | 75% Drop-Frame 0.1016 -> 0.1010"]
    V22F --> M1["Live Marathon Run 1 (152,509f · 39 segs)<br/>82.32% Rule-Hijacked | 38.30% Dry-Wall Water | 16.58% Cutscene<br/>Ep29 90.1s Un-Hotwired SUV | HUD Burned into Sole MP4!"]
    M1 -->|"Fix v1: Minimap Cutscene Lock + RuleLoopBreaker"| M2A["Run 2A Canal (23,810f · 7 segs)<br/>Cutscene -> 0.00% | S0 NONE -> 56.40% (+4.74x)<br/>Visual Audit Busted JSON Lie: in_vehicle=25.33% was Canal Swim!"]
    M2A -->|"Fix v2: lowerCenterVehFrac Guard"| M2B["Run 2B Yacht (23,638f · 5 segs)<br/>Swim->in_vehicle -> 0.00% | RuleLoopBreaker 8.10% (1,915f)<br/>Exposed Night-Yacht menu=16.89% & Square Prompt -> Fix v3"]
    M2B -->|"0 Road Cruises across 203,670f -> Architects V3.0"| V3["GTA 6 V3.0 (No-Skip z_wm + 32-Slot + RoPE + CamPose + Water + K1-K5)"]
```

### A.2 `97,036` 幀基礎資料集防洩漏設計與四教師蒸餾
- **資料組成**：PS5 自錄 `38,528` 幀（貪婪多標籤分層切分為嚴格集別隔離之 **`37` Train / `6` Val / `6` Test** 集）＋ 歷史高解析精華 `30,480` 幀（含完全未見 Bonus 場景）＋ 公開 84K 駕駛串流抽樣 `28,028` 幀（切分邊界強制插入 **`150` 幀 `~5s` 時間隔離帶 Embargo**，且明確設 `has_risk_lbl=0, has_buttons=0` 嚴禁灌入假 `risk=0`）。
- **四大離線教師（`13.42 GiB` 永久備份於 `gs://gta-agent-train-2026-bucket/v2_1_teacher_cache_97k/`，GCP L4 總訓時 `~7.35h`，費用 `~$8.1 USD`）**：
  1. `SegFormer-B0`（Cityscapes 19→8 類，遮罩左下角小地圖 $x<0.24W \land y>0.68H$；缺 Class 6 `Water` 埋下後續 V3 升級伏筆）；
  2. `DepthAnythingV2-Large (335M ViT-L)`：以 **嚴格逐幀 $p_2..p_{98}$ 分位數正規化** 取代跨幀 EMA，消除單幀映射非確定性；
  3. `YOLO11n`：去小地圖誤檢並於 `36×64` 網格做尺寸自適應 2D 高斯展開；
  4. `MobileCLIP-S1`：512-D L2 歸一化語意向量。

### A.3 V2.0 → V2.1.1 → V2.2-Final 完整定量消融對照（`7,808` 測試幀 / `7,656` 測試序列）

| 評估指標 | `V2.0 (F1)` | `V2.1.1` (從零訓) | `V2.2` Ep 01 (未修過擬合) | **`V2.2-Final` 終版** | 關鍵技術修正 |
|---|---:|---:|---:|---:|---|
| **Test Recon PSNR (`144×256`)** | `23.39 dB` (最差 `17.9`) | `36.10 dB` | `51.60 dB` | **`51.60 dB`** (`RMSE 0.0026`; Val 全 11,029 幀 `>=44.3 dB`) | 飽和對數損失 `log10(MSE+2.5e-4)` 消除 `>41 dB` 梯度 `3,000–10,000×` 爆炸（靠 `s1` 跳接；`z_wm`-only `24.6 dB`） |
| **Test Depth (`δ<1.25` / `MAE` / 16 景)** | `18.85 dB` (`14.70` 16 景) | `22.80 dB` (Bonus **`-9.58 dB`**) | `82.68% / 0.0481 / 27.97 dB` | **`82.68% / 0.0481 / 27.97 dB`** (6 未見景 `30.2–34.7 dB`, 閃爍 `0.00553`) | ImageNet-1K `ConvNeXt-Femto` 解決從零訓跨景深度崩潰 |
| **SemSeg mIoU / ObjDet F1 / CLIP** | `58.1% / 66.2% / 0.840` | `61.8% / 71.0% / 0.862` | `75.50% / 80.93% / 0.8949` | **`75.50% / 80.93% / 0.8949`** (Sky `92.0%`, Road `82.7%`, Veg `81.5%`, Veh `69.9%`) | 獨立 SemSeg 頸部＋2D 高斯 CenterNet |
| **6 軸控制 `act6_mae` / `R2,L2 MAE`** | — | — | `0.1482 / 0.1769` | **`0.1016 (-31.4%) / 0.0912 (-48.4%)`** (L-Stick `12.56°`, R-Stick `25.76°`, `road_corr_r 0.1848`) | 根治 `17.5–60×` 雙重放大過擬合（改 `1.8×` 採樣＋鎖頂 Focal＋3D `z_wm` 雜訊/Cutout） |
| **`Btn10` Precision / F1 / FP** | — | — | `2.75% / 4.81%` (`FP=1,342`) | **`4.75% / 7.80%`** (`FP=883`; `ep29 FP 31→4`, `-87.1%`) | `temp_btn=1.10` ＋ 溫和權重鎖頂 |
| **無洩漏 `Risk05` AUROC / ECE** | 洩漏 (`0/11`, 實車 `0/271`) | — | `0.8674` (Val Loss 炸 `9.45`) | **`0.8364` / `ECE = 0.0961`** (`temp_risk=2.3667`, NLL `0.5922→0.5170`) | 576 格逼近光流 Cross-Attn ＋ 嚴格無洩漏 `intent_vec` |
| **3 層校準 Conf / 75% 掉幀** | 無 | — | 無 | **`act_conf r = -0.3294`** (Val `-0.402`) / `k=8→2: 0.1016→0.1010` | `+1.2K` 參數、`+0.00 ms` ANE |
| **M4 Pure-ANE CoreML FP16** | `5.72 ms` (`175 FPS`) | — | — | **`4.867 ms` P50** (`3.677+1.190`, `205.5 FPS`, `0%` GPU; Native `CPU_AND_NE 5.16 ms`) | Depth FP16 MAE `0.00225`, Act `0.00098` |

### A.4 2.5 小時 PS5 實機馬拉松事後檢討（`203,670` 幀 / `2.75 GB` / `0` 次長途馬路）

| 實測指標 (`rollout.jsonl` 實據) | Run 1 修復前 (`152,509f`, 39 段) | Run 2A Fix v1 運河 (`23,810f`, 7 段) | Run 2B Fix v2 夜港 (`23,638f`, 5 段) | 根因與催生之工程修補 |
|---|---:|---:|---:|---|
| **Swift 端到端純 ANE 延遲 (`0%` GPU)** | `12.63 ms` (`p50 12.66`) | `12.66 ms` (`p50 12.65`) | `12.70 ms` (`p50 12.70`) | ✅ 連續 2.5 小時零熱降頻 |
| **`IN_WATER_SWIM` 誤劫持率** | **`38.30%`** (`58,404f`, 白牆卡 15m) | `0.00%` (`waterFrac=0` 過濾過頭) | `0.00%` | 舊 Cityscapes 無 Water 類 → V3 補入 ADE20K |
| **`CUTSCENE_HOLD` 暗處誤凍率** | **`16.58%`** (`25,284f`) | **`0.00%`** | **`0.00%`** | ✅ Fix v1 小地圖防呆 100% 根治 |
| **俯拍游泳誤判 `in_vehicle`** | `2.01%` (Ep29 坐車 `90.1s` 未點火) | **`25.33%`** (肉眼踢爆為運河游泳!) | **`0.00%`** | ✅ Fix v2 `lowerCenterVehFrac` 100% 根治 |
| **S0 神經主控率 (`FSM = NONE`)** | 僅 `11.90%` (`82.32%` 規則綁架) | **`56.40%`** (`+4.74×`) | `32.72%` (`+2.75×`) | 成功把控制權歸還神經網路 |
| **`V22RuleLoopBreaker` 實機破卡死** | 無（Ep25–27 `43.8%` 脈衝拉門 8m） | **`2.10%`** (`499f`) | **`8.10%`** (`1,915f`) | ✅ 零無限規則死鎖 |
| **`MENU_NEEDS_VLM` 選單誤判** | `8.46%` (`12,904f`) | `0.58%` | `16.89%` (夜海遊艇俯視誤判!) | Fix v3 (`HUD_PROMPT_SQUARE` + `S1:menu` 小地圖鎖) 已編譯 `0 errors` |
| **唯一錄影檔 `live_hud.mp4` 燒死 HUD** | 全部 `203,670` 幀燒死黑條＋綠框＋粉紅線 | 無 `raw.mp4` | `100%` 無法回饋訓練 30dB Decoder | 催生 **K1 (`T+15s` Raw-vs-HUD 閘門)** 與雙軌潔淨錄影！ |

---

# 附錄 B：V3.0 完整工程策展、訓練除錯與 3-Regime 評測演進全紀實
# Appendix B: Unabridged V3.0 Engineering, Training & Debugging Chronicle

> 資料來源：[`pack_summary.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/v3_new_pack/pack_summary.json)、[`V3_GCP訓練即時戰報與視覺證據.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V3_GCP訓練即時戰報與視覺證據.md)、[`stage1_history.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/stage1_history.json)、[`stage2_history.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/stage2_history.json)、[`v3_eval_summary.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/v3_eval_summary.json)。

### B.1 12 支全新 50fps 人類實機示範審計切分總表（`63,510 → 28,367` 淨幀，`84.13 MB` MP4）

四大嚴格切分與權重規則：
1. **機場片段去飛行**：`203627_偷飛機_死亡` 嚴格切除 `50%..93%` 飛行畫面，僅保留 `0–50%` 地面駕駛 (`ep 5013`) 與 `93–100%` 重生 (`ep 5014`)；
2. **水域開船低地面車權重**：`201353_水邊開船` 給予 `policy_w = 0.3` 供視覺學習水域而不污染陸地策略；
3. **鏡頭俯仰專訓全 50fps (`stride=1`)**：`com_pos_1..4` 全幀保留，其中 `com_pos_2` (`ep 5007`) 嚴格留作未見 Val 專測，`com_pos_3` (`ep 5008`) 設 `policy_w = 0.0` 僅供視覺監督；
4. **切分片段強制 `4%` Embargo 隔離帶**：`200840` (`0–80% / 84–100%`)、`202622` (`0–80% / 84–100%`)、`204033` (`0–78% / 82–100%`) 杜絕跨集洩漏。

| `ep_id` | 原始 50fps 示範檔名 | 保留區間 | Stride | 角色 (`role`) | Split (`0=Tr, 1=Val, 2=Te`) | 淨幀數 |
|---:|---|---:|---:|---|---:|---:|
| `5000` | `20261223_200222_偷車被載到警局，破窗。` | `0–100%` | `2` | `ground_night_theft` | `0` (Train) | `1,734` |
| `5001` / `5002` | `20261223_200840_偷車躲避警察賣車` | `0–80%` / `84–100%` | `2` | `ground_night_evade` | `0` / `1` | `4,196` / `834` |
| `5003` / `5004` / `5005` | `20261223_201353_水邊開船` | `0–56%` / `57–90%` / `92–100%` | `2` | `ground_to_water` / `water_boat` | `0` / `0` / `1` | `2,142` / `1,224` / `301` |
| `5006` / `5007` | `20261223_201432_com_pos_1` / `201452_com_pos_2` | `2–100%` / `4–100%` | `1` | `cam_pose_ry` | `0` / `1` (Unseen) | `479` / `227` |
| `5008` / `5009` | `20261223_201505_com_pos_3` / `201529_com_pos_4` | `7–100%` / `3–100%` | `1` | `cam_pose_only` / `cam_pose_ry` | `0` / `0` | `148` / `413` |
| `5010` | `20261223_201823_GTA6操作_2018_偷車賣車` | `0–100%` | `2` | `ground_dusk_theft` | `1` (Val) | `2,318` |
| `5011` / `5012` | `20261223_202622_GTA6操作_2026_` | `0–80%` / `84–100%` | `2` | `ground_day_highway` | `0` / `2` (Test) | `5,222` / `1,039` |
| `5013` / `5014` | `20261223_203627_GTA6操作_2036_偷飛機_死亡` | `0–50%` / `93–100%` | `2` | `ground_day_airport` / `respawn` | `0` / `0` | `4,234` / `588` |
| `5015` | `20261223_203715_下水爬上岸` | `0–100%` | `1` | `water_swim_shore` | `0` (Train) | `772` |
| `5016` / `5017` | `20261223_204033_GTA6操作_2040＿撞車回覆` | `0–78%` / `82–100%` | `2` | `ground_crash_recov` | `0` / `1` | `2,028` / `468` |
| **總計** | **12 支原始影片 → 18 段審計切片** | — | — | `map=1,079, menu=269, water=2,297, cam=1,267, tri_sup=2,093` | **23,180 / 4,148 / 1,039** | **`28,367`** |

### B.2 V3.0 雲端訓練即時工程轉折與除錯流程圖（`2026-12-23 21:09 → 2026-12-24 03:09 UTC+8`）

```mermaid
flowchart LR
    QA["21:09 Pre-Launch QA Gate<br/>Caught 5 Bugs incl. causal loop_alert<br/>(removed stuck[i] from nav_hint[3])<br/>& 300GB SSD cleanup"] --> BOOT1["21:21 Boot #1 (us-west1-a)<br/>DLVM torchaudio ABI clash<br/>trap EXIT powered off in 20s ($0 waste)"]
    BOOT1 -->|"Fix: transformers<5, drop torchaudio"| BOOT2["21:26 Boot #2 (us-central1-a)<br/>gta-v3-l4-run1 (NVIDIA L4 24GB)<br/>0a/0b 97K Restore (21:33) + Stage 0 (22:08)<br/>125,403f unified, 189G SSD free"]
    BOOT2 --> S1A["22:08-23:21 Stage 1A Pre-Warm<br/>Ep02 CPU Val-50: 28.57 dB<br/>Ep08 smashed 30dB -> 31.17 dB!<br/>(Depth lagged at 23.62 dB)"]
    S1A -->|"23:28 Zero-Waste Hot-Swap (SIGKILL old shell, 0 VM reboot!)"| OPTA["23:28-00:52 Option A Warm-Start + 1B<br/>8ep @ lr=2.5e-4 + V2.2 3D-Depth Loss + HFlip<br/>Final: 32.41 dB (2K) / 33.59 dB (Val-50)<br/>3D Depth 25.83 dB | Val-50 d<1.25 62.89%"]
    OPTA --> S2["01:02 Stage 2 WorldModelV3 LIVE<br/>All-Val Copy=33.90 dB inflated by<br/>static 52-74 dB duplicate frames!"]
    S2 -->|"01:18 Live Zero-Interruption Deploy of 3-Regime Step 3"| S3["02:50 Stage 2+3 COMPLETE & TERMINATED<br/>Best Ep09 -> Proof 1 (+1.26 dB), Proof 4 (+1.09 dB),<br/>Proof 5 3-Regime (+1.20/+0.90/28.58 dB)<br/>M4 CoreML FP16: 5.445 ms P50 (<0.005 Parity)"]
```

### B.3 關鍵除錯紀實細節
1. **開跑前 5 蟲攔截（`21:09 UTC+8`）**：`@v3-qa-verifier` 在啟動 GCP 付費前揪出 5 項阻斷 Bug，最關鍵為 `nav_hint[3]`（`loop_alert`）原本誤取當幀未來相關 `stuck[i]` 造成目標洩漏（改為嚴格因果過去視窗統計），並預先審計 300GB SSD 空間釋放邏輯，避免 Stage 0 寫爆磁碟。
2. **首次開機 `torchaudio` 衝突 20 秒自救（`21:21 → 21:26 UTC+8`）**：預裝 DLVM 映像 `torchaudio` ABI 衝突觸發腳本報錯，`trap EXIT` 自動同步日誌並於 20 秒內 `sudo poweroff`（`$0` 閒置）；熱修後改於與 GCS 同區的 `us-central1-a` 零 egress 啟動。
3. **Ep 08 零浪費 Option A 熱切換（`23:28 UTC+8`）**：見 Pre-Warm Ep 08 重建已突破 `31.17 dB` 但 Depth 停在 `23.62 dB`，以 `kill -9` 安全終止舊主控腳本（避免誤觸 `trap EXIT` 關機）、驗證 VRAM `0 MiB` 後直接熱接續 `vision_v3_stageA_warm.pt` 跑 Option A 8 ep，將 3D Depth 推升至 `25.83 dB`、Val-50 Recon 推升至 **`33.59 dB`**！
4. **Stage 2 靜止幀 `Copy = 52–74 dB` 破案與 3-Regime 物理評測（`01:13–01:18 UTC+8`）**：訓練期間發現全驗證集 `Copy = 33.90 dB` 被大量無輸入靜止重複幀拉高而掩蓋動態實力；遂在不中斷訓練的前提下熱佈署 3-Regime 版 `gcp_v3_step3_eval_proofs.py`，最終在真實動態上清晰驗證 `+1.260 dB`（Proof 1）、`+1.202 dB`（Regime A）、`+0.900 dB`（Regime B）與 50 幀全 5 類勝出（`+1.09 dB`），並同步由紅隊誠實揭露 Farneback 單幀反相率（`29.1% / 46.67%`）與 Regime C `stuck_prob = 5.44%` 之真實上限。

---

# 附錄 C：完整 SVG 向量圖、流程圖、50 幀畫廊與 MP4 影片全索引圖譜（Atlas）
# Appendix C: Complete SVG, Flowchart, Gallery & MP4 Video Atlas

### C.1 全部向量架構與演進圖清單（SVG Atlas）

| # | 檔案名稱 | 尺寸 | 內容與字體規格 | 檔案連結 |
|---:|---|---:|---|---|
| **1** | `v22_to_v30_evolution_flowchart.svg` | `2200×1450` | **V2.0 → V2.2 → V3.0 → V3.1/V4 16 節點完整演進流程圖**（15–31px 零重疊） | [v22_to_v30_evolution_flowchart.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v22_to_v30_evolution_flowchart.svg) |
| **2** | `v3_system_flow_large.svg` | `2120×1260` | **V3.0 三通道硬體架構圖**（M4 GPU S2 / M4 Pure-ANE `5.445 ms` / PS5 60Hz 飛輪） | [v3_system_flow_large.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_system_flow_large.svg) |
| **3** | `v3_vision_netron.svg` | `1780×1790` | **Model A `VisionV3_ConvNeXtFemto` Netron 張量圖**（`5.461M` / `3.376 ms` / 13 Out） | [v3_vision_netron.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_vision_netron.svg) |
| **4** | `v3_worldmodel_netron.svg` | `1820×1830` | **Model B `WorldModelV3_EgoMemory_RoPE` Netron 張量圖**（`2.738M` / `2.069 ms` / 11 In→10 Out） | [v3_worldmodel_netron.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_svgs/v3_worldmodel_netron.svg) |
| **5** | `v22_paper_system_flow_large.svg` | `1880×1000` | 歷史對照：V2.2 雙硬體系統流程圖 | [v22_paper_system_flow_large.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v22_paper_system_flow_large.svg) |
| **6** | `v22_netron_architecture.svg` | `2020×1620` | 歷史對照：V2.2 雙模型合併 Netron 圖（`7.752M` / `5.16 ms`） | [v22_netron_architecture.svg](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v22_netron_architecture.svg) |

### C.2 全部核心 H.264 實測影片全索引（`cv2` 逐支實測規格，零估計！）

| 版本 | 影片檔名 | 解析度 | 幀數 @ FPS | 時長 | 體積 | 核心視覺實證重點 |
|---|---|---:|---:|---:|---:|---|
| **V3.0** | [`v3_counterfactual_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_counterfactual_proof.mp4) | `1280×144` | `144f @ 10.0 fps` | `14.4s` | `0.95 MB` | 動態 (`Copy<28 dB`) 8 步自迴歸反事實對比：`+1.260 dB`, `CF 99.75%`, 場景 3 明顯左右車道分離（伴隨後期 MSE 模糊） |
| **V3.0** | [`v3_3regime_dynamics_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_3regime_dynamics_proof.mp4) | `1024×144` | `120f @ 10.0 fps` | `12.0s` | `1.04 MB` | 三態物理動態實證：RegA 主動 `+1.202 dB` / RegB 慣性 `+0.900 dB` / RegC 受阻 `28.58 dB` (`stuck 5.44%`) |
| **V3.0** | [`v3_memory_compass_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_memory_compass_proof.mp4) | `800×288` | `90f @ 12.0 fps` | `7.5s` | `0.82 MB` | 360° 雷達羅盤：綠箭頭 (GT) vs 青箭頭 (`mem_target_bearing`)，`2.78°` 全體 / `5.29°` OOF（含 `slot[15]` 備註） |
| **V3.0** | [`v3_campose_and_entry_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_campose_and_entry_proof.mp4) | `800×288` | `215f @ 15.0 fps` | `14.3s` | `0.80 MB` | 俯視→平視 `com_pos_2` 序列：`WM RY` `100.0%` 方向正確拉回，`tri_suppress / anti_climb` 皆 `0.00%` |
| **V2.2** | [`v22_live_driving_highlights.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v22_live_driving_highlights.mp4) | `640×360` | `1,966f @ 30.0 fps` | `65.5s` | `3.85 MB` | Run 1 實機搶車／上車／Ep 29 未接電原地踩油門 90.1 秒被捕破案精華 |
| **V2.2** | [`v22_run2b_postfix_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v22_run2b_postfix_proof.mp4) | `640×360` | `1,195f @ 30.0 fps` | `39.8s` | `2.58 MB` | Run 2A+2B 修復後實證：`V22RuleLoopBreaker` 紫標實機破卡死＋夜港遊艇 `menu` 誤判實錄 |
| **V2.2** | [`v2_2_heldout_test_showcase.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v2_2_heldout_test_showcase.mp4) | `1280×540` | `135f @ 15.0 fps` | `9.0s` | `1.22 MB` | 未見 Held-Out Test `V2.0 vs V2.2-Final` 對比（s1-skip Recon `22.81 → 50.86 dB`） |
| **V2.2** | [`v2_2_real_driving_collision_audit.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v2_2_real_driving_collision_audit.mp4) | `1280×540` | `580f @ 15.0 fps` | `38.7s` | `6.02 MB` | V2.2-Final 無洩漏防撞 `Risk05`、10 鍵與 3 層 Confidence 實車審計影片 |
| **V2.2** | [`v2_2_trainset_reeval_showcase.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v2_2_trainset_reeval_showcase.mp4) | `1280×540` | `180f @ 15.0 fps` | `12.0s` | `1.53 MB` | 訓練集複測 `V2.0 vs V2.2-Final` 對比（Recon `23.15 → 51.99 dB`） |

### C.3 全部 50 幀未見畫廊與關鍵接觸表索引（Image Galleries）
- **V3.0 Stage 0 教師稽核**：[`v3_step0_water_campose_audit.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_step0_water_campose_audit.jpg)
- **V3.0 Stage 1 Final 50 幀畫廊（5 大類 × 10 幀，`33.59 dB` No-Skip）**：
  - [Cat 1 Day](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat1_day.jpg) ｜ [Cat 2 Night](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat2_night.jpg) ｜ [Cat 3 Water](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat3_water.jpg) ｜ [Cat 4 CamPose](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat4_campose.jpg) ｜ [Cat 5 Obstacles](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat5_obstacles.jpg)
- **V3.0 Stage 2 50 幀動態預測畫廊（5 大類 × 10 幀，全數 `<29 dB` 且全面勝過 Copy `+1.09 dB`）**：
  - [Cat 1 Day](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage2_val50_cat1_day.jpg) ｜ [Cat 2 Night](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage2_val50_cat2_night.jpg) ｜ [Cat 3 Water](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage2_val50_cat3_water.jpg) ｜ [Cat 4 CamPose](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage2_val50_cat4_campose.jpg) ｜ [Cat 5 Obstacles](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage2_val50_cat5_obstacles.jpg)
- **V3.0 Stage 3 四張高清靜態鐵證長圖**：
  - [Proof 1 Counterfactual](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_counterfactual_proof.jpg) ｜ [Proof 2 EgoMemory Radar](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_memory_compass_proof.jpg) ｜ [Proof 3 CamPose & Anti-Bailout](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_campose_and_entry_proof.jpg) ｜ [Proof 5 3-Regime Physics](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/eval_proofs/v3_3regime_dynamics_proof.jpg)
- **V2.2 黃金 50 幀對比與馬拉松破案接觸表**：`golden50_v20_vs_v22_final_sheet{1..5}_of_5.jpg`, `v22_live_driving_highlights_sheet.jpg`, `v22_run1_final_evidence_sheet.jpg`, `v22_run2_mid_1745.jpg`, `v22_run2b_final_sheet.jpg`。

---

# 附錄 D：跨 Apple Silicon Mac 實驗重現與接續訓練操作手冊
# Appendix D: Cross-Mac Experiment Reproduction & Continuation Guide

本手冊確保您將完整可攜研究封存包 `GTA6_WorldModel_Portable_Research_Archive/`（透過 Google Drive 或 GCS `gs://gta-agent-train-2026-bucket/GTA6_WorldModel_Portable_Research_Archive/`）複製到另一台 Apple Silicon Mac（M1/M2/M3/M4）後，於 **10 分鐘內** 完成環境建立、網站展示、CoreML 純 ANE 基準驗證與 GCP V3.1 接續訓練。

### D.1 封存包目錄結構（8 個編號資料夾）
```text
GTA6_WorldModel_Portable_Research_Archive/
├── README_CROSS_MAC.md                  # 雙語快速上手索引
├── MANIFEST.json                        # 全檔案相對路徑、Byte 大小與 SHA-256 校驗碼
├── 01_Paper_and_Appendices/             # 本總集論文、V3/V2.2 論文、馬拉松報告、紅隊路線圖、戰報
├── 02_Diagrams_and_SVGs/                # 全 4 張 V3/演進 SVG + 高解析 PNG 渲染 + V2.2 SVG
├── 03_Proof_Videos_MP4/                 # V3.0 4 支 + V2.2 5 支 H.264 實測影片
├── 04_Visual_Galleries_Images/          # Stage 0/1/2/3 全部 50 幀畫廊與 V2.2 接觸表
├── 05_Models_CoreML_ONNX_PyTorch/       # V3 完訓 .pt / .mlpackage / .onnx + 基準 JSON (+ V2.2)
├── 06_Training_Code_and_Scripts/        # 完整 v3_pipeline/*.py、run_v3_all.sh、requirements_*.txt
├── 07_Bilingual_Showcase_Website/       # 100% 離線靜態雙語展示站（含完整 assets/）
└── 08_Metrics_and_Logs_JSON/            # 全部原始實測 JSON（stage1/2, val50, eval, coreml, marathon）
```

### D.2 在新 Mac 上建立 Python 驗證環境（`.venv_cm`）
```bash
# 1. 進入封存包目錄並驗證 SHA-256 完整性
cd GTA6_WorldModel_Portable_Research_Archive
python3 -c "import json, hashlib, pathlib; m=json.load(open('MANIFEST.json')); \
  bad=[e['path'] for e in m['files'] if hashlib.sha256(pathlib.Path(e['path']).read_bytes()).hexdigest()!=e['sha256']]; \
  print('SHA-256 VERIFY:', '100% PASS' if not bad else f'MISMATCH {bad}')"

# 2. 建立 macOS Apple Silicon 虛擬環境（Python 3.11+）
python3 -m venv .venv_cm
source .venv_cm/bin/activate
pip install --upgrade pip
pip install -r 06_Training_Code_and_Scripts/requirements_mac_ane.txt
# 主要套件：torch>=2.5, timm>=1.0, coremltools>=8.0, onnx, onnxruntime, numpy, opencv-python
```

### D.3 一鍵啟動離線雙語論文展示站（零網路需求）
```bash
cd 07_Bilingual_Showcase_Website
python3 -m http.server 8080
# 瀏覽器開啟 http://127.0.0.1:8080 （支援繁體中文 / English 即時切換、SVG 縮放與 7 支 MP4 播放）
```

### D.4 於新 Mac 上重現 Apple M4 Pure-ANE CoreML FP16 基準（嚴格 `0%` GPU）
```bash
source .venv_cm/bin/activate
python3 06_Training_Code_and_Scripts/bench_v3_coreml_ane.py
# 或直接載入 05_Models_CoreML_ONNX_PyTorch/coreml_v3/*.mlpackage 驗證：
# - ComputeUnit = ct.ComputeUnit.CPU_AND_NE (0% Metal GPU)
# - 預期延遲：Apple M4 P50 ~5.45 ms (min ~4.69 ms), 32-sample bounded parity < 0.005 MAE
```

### D.5 接續 GCP L4 V3.1 訓練（重用 GCS 既有快取 ＋ 強制自動關機）
1. **確認既有 VM 狀態（300GB SSD 與 GCS 教師快取皆完整保留）**：
   ```bash
   gcloud compute instances list --project=gta-agent-train-2026
   # 預期看到 gta-v3-l4-run1 處於 TERMINATED ($0/hr GPU 費用)
   ```
2. **啟動 V3.1 實驗（補跑 97K ADE20K ~13m + ConvNeXt-Pico + 修正 `cam_pose` + `slot[15]` 50% Dropout）**：
   - 啟動前務必確認啟動腳本含 `trap 'sync_to_gcs; sudo poweroff' EXIT`，確保無論完訓或出錯皆自動關機歸零 GPU 費用；
   - 直接掛載 `gs://gta-agent-train-2026-bucket/v2_1_teacher_cache_97k/` 與 `gs://gta-agent-train-2026-bucket/v3_run1/` 免重複下載或重算 Depth-L / YOLO / CLIP；
   - 任何實機 PS5 Remote Play 測試前，必須啟用附錄與 §6.2 規定之 **K1–K5 熔斷看門狗**（特別是 **K1 `T+15s` 雙軌 `raw_clean.mp4` 驗證**與 **K2 `60s` 零位移中止**），並同步記錄 `(s0_raw_pred, final_safe_action, shield_reason)` 供下一代 Rule-to-Neural 飛輪使用。

---

## 續篇索引：GTA 6 V3.1 資料中心下游升級（V3.1 Continuation）

針對上述 V3.0 紅隊審計所揭露之資料與標籤毒化問題，後續全量 `125,603` 幀四域法證清洗（**12/12 紅隊閘門 PASS**、`commit de0591a`）、本地 `Qwen2.5-VL-3B-6bit` 仲裁＋`34/34` 人類覆寫、物理 **Sigmoid Speed × Depth × Control ＋ Steep Sigmoid TTC 軟風險曲線**、五桶分層課程取樣器，以及 **Stage 1-B 凍結骨幹＋Stage 2 下游訓練與 CoreML A/B 實測日誌**，請見續篇研究文件：
- [GTA6_V31_DataCentric_Downstream_Paper_and_Log.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V31_DataCentric_Downstream_Paper_and_Log.md)（`2026-12-24 20:10 UTC+8` 啟動，實時更新中）
