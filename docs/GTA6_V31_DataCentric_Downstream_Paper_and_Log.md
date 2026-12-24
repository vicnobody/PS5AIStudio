# GTA 6 V3.1 資料中心下游升級論文與即時實驗日誌

# GTA 6 V3.1 Data-Centric Downstream Upgrade: Forensic 125K Label Cleaning, Physics-Grounded Sigmoid TTC Risk & Live Experiment Log

---

> [!IMPORTANT]
> **🕒 最後更新時間（Taipei Time）**：**`2026-12-24 22:32 UTC+8`**  
> **📌 檔案狀態（FINAL COMPLETE — Stage 1-B + Stage 2 + CoreML FP16 Pure-ANE + 7-Clip Causal A/B 全數實測核驗 · 零佔位符）**：本文為 [GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md) 之 **V3.1 完整完訓研究報告與實測日誌**，對應代碼基準 **`commit de0591a → 4252c9b`**。全文第 1–8 節所有數據皆源自已驗證 JSON/NPZ、GCP L4 完訓日誌與 Apple M4 CoreML FP16 實測，**零 `[PENDING]`、零外推、零美化**；GCP VM 已驗證 `STATUS=TERMINATED`，並同步歸檔於 Google Drive [`12_V3.1_Downstream_20261224`](https://drive.google.com/drive/folders/1dM5C845-AZSs1W0D2RqAb5USuYmVG5Y7)。

**前置總集論文 / Master Paper (V2.0 → V3.0)**：[GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_WorldModel_Master_Research_Paper_V22_to_V30.md)  
**125K 乾淨統一中繼資料 / Verified Clean Meta**：`v31_label_audit/v31_unified_125k_meta_clean.npz`（`1.2 MB`, `125,603` 幀, `0` NaN/Inf, **12/12 Red-Team Gates PASS**）  
**驗證報告 / Verification Report**：[v31_clean_125k_verification_report.json](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/v31_label_audit/v31_clean_125k_verification_report.json)（`2026-12-24 19:58 UTC+8`）  
**互動人工審核看板 / Interactive Review Board**：`http://127.0.0.1:8790`（`review_server.py` + `index.html`，`34/34` 人類仲裁已合併為最高優先覆寫）

---

## 摘要（Executive Summary — 繁體中文 / English）

**繁體中文**：在 `GTA 6 V3.0` 成功以 `5.445 ms` P50 Apple M4 Pure-ANE 達成無 Skip `33.59 dB` 像素流形重建與動態世界預測（`+1.260 dB` vs Copy-Last）後，離線駕駛 HUD 測試與深度紅隊法證揭露了一個核心瓶頸：**制約實機駕駛與風險判斷上限的已非骨幹視覺容量，而是訓練資料集中隱藏的結構性標籤毒化**（包含 `ep=46 (0802)` 舊 AI Shadow 按鍵混入人類 `act16`、18 支 PS5 錄影 `1.73–1.78×` 假 `50 Hz` 時間軸失真、`ep=48` 驗證集按鈕鏡像毀損、`84K` 資料集 `0.10 s` 跨切分資料洩漏、4,525 幀凍結重複／隔離影格、`ep=46` 高達 `42.66%` 的閃爍誤報 `risk_05s`、以及 `cam_pose` 原始未界定 Logit 導入 BCE 爆炸風險）。`GTA 6 V3.1` 採行 **Data-Centric Downstream-Only（資料中心下游精煉）** 策略：在 **`$0.00` GCP 費用** 下完成全量 **`125,603` 幀四域法證清洗**、整合 **本地 Apple M4 `Qwen2.5-VL-3B-Instruct-6bit` 爭議第二意見仲裁** 與 **`34/34` 人類覆寫**、提出物理驅動的 **Sigmoid Speed × Depth × Control ＋ Impact-Anchored Steep Sigmoid TTC 軟風險曲線**（平順直行 `p50 = 0.043` vs 急轉 `0.469` [`10.9×`] vs 急煞 `0.455` [`10.6×`]，精確碰撞錨點 `132` 幀嚴格 `= 1.000`），並修補所有輔助標籤與分層課程取樣器，全數通過 **12/12 獨立紅隊驗證閘門**。訓練端採 **Stage 1-B 凍結骨幹（`--epochs-a 0`）＋ Stage 2 `WorldModelV3`** 下游策略，完整保留既有 `>30 dB` 像素流形視覺骨幹，同時將 GCP L4 訓練時間與成本大幅削減約 **`~70%`（預估 `~$0.75`）**。

**English**: Following `GTA 6 V3.0`'s `5.445 ms` P50 Apple M4 Pure-ANE deployment (`33.59 dB` zero-skip pixel-manifold reconstruction; `+1.260 dB` moving dynamics over Copy-Last), offline HUD forensics and red-team audits revealed that **downstream driving & risk accuracy was bottlenecked not by visual backbone capacity, but by systematic label poisoning across all four domains** (including legacy AI shadow buttons polluting human `act16` in `ep=46`, a `1.73–1.78×` synthetic `50 Hz` clock distortion across all 18 PS5 clips, mirrored button channels on Val `ep=48`, `0.10 s` cross-split leakage in `84K`, `4,525` frozen/corrupt/embargo frames, `42.66%` stutter-poisoned `risk_05s` on `ep=46`, and unbounded `cam_pose` logits risking BCE instability). `GTA 6 V3.1` executes a **Data-Centric Downstream-Only** upgrade: at **`$0.00` GCP cost**, we cleaned all **`125,603` unified frames**, paired local M4 `Qwen2.5-VL-3B-Instruct-6bit` tie-breaking with **`34/34` human verdicts**, formulated a physics-grounded **Sigmoid Speed × Depth × Control + Impact-Anchored Steep Sigmoid TTC** soft risk target (`10.9×` calm-vs-hard-steer and `10.6×` calm-vs-hard-brake median separation; `132` exact physical impact anchors at `1.000`), hardened all auxiliary heads (`s0_act16`, Swift-unified `qte_cls`, `11,333` Dom-3 neon-teal GPS frames, binary `cam_pose`), and passed **12/12 independent Red-Team verification gates**. Training freezes the verified `>30 dB` Stage 1-A vision backbone (`--epochs-a 0`) and retrains only Stage 1-B downstream heads + Stage 2 `WorldModelV3` with a 5-bucket `StratifiedCurriculumBatchSampler`, cutting cloud GPU time by **`~70%` (`~$0.75`)**.

---

## 1. 全量四域 125,603 幀法證標籤審計與 12/12 紅隊驗證閘門

### 1.1 四域全量資料集覆蓋地圖（Unified `125,603` Frames）

全量統一快取由 `v2_meta.npz`（`97,236` 幀）與 `v3_new_demos_meta.npz`（`28,367` 幀）組成，總計 **`125,603` 幀**（切分為 Train **`104,064`** / Val **`15,462`** / Test **`5,653`** / Embargo **`424`**）：

| Domain | 資料來源與集數 | 總幀數 | 切分分佈 (Train / Val / Test / Emb) | V3.0 原始毒化與結構缺陷 | V3.1 法證清洗與實作成果（`$0` GCP） |
|---:|---|---:|---|---|---|
| **Domain 0** | **Old PS5 實機錄影** (`49` eps: `ep=0..42` staging + `ep=43..48` 12/17–12/21 本地原檔 `22,511`f) | **`38,528`** | `28,612 / 7,455 / 2,461 / 0` | `risk_05s=16.74%` (`6,448`f) 毒化 Train/Val(`19.6%`)/Test(`7.56%`)；`ep=46 (0802)` AI shadow 按鍵寫入 `act16`；`ep=48` 鏡像按鈕毀損；`ep=44/46` `L3→dpad_up`；假 `50 Hz` 時鐘 | `ep=43..48` (`22,511`f) 完成像素級審計：`ep=46` `4,795` 幀按鍵清洗至 `0.000000` 誤差；`monotonicNs` 真實時間軸；`risk_05s` 由 `24.64% → 1.19%` (`269` T2)；凍結重複 `drop=2,712`；`ep=0..42` 未審舊風險全歸零 |
| **Domain 1** | **84K 公開網路駕駛** (`gta6_driving_84k`, `stride=3`, 原 `ep=79/80`) | **`28,228`** | `23,993 / 1,976 / 2,259` → 隔離 `424`f | 同 `ep_id` 跨 Train/Val/Test 且邊界間隔僅 **`0.10 s`**（1 幀！直接洩漏 8 幀 Stage 2 視窗）；`54.25%` (`15,313`f) 未死區 `|LX|<0.05` 微漂移 | 拆分為 6 個互斥 `ep_id` (`7900..7902`, `8000..8002`)，插入 **`424` 幀隔離帶**（`split_id=255, drop=1, pw=0`），跨切分最小間隔 **`10.70 s`**；`15,313` 幀微漂移歸零 |
| **Domain 2** | **Web Reference Bonus** (`30` 支 `bonus_000..029`, `ep=49..78`) | **`30,480`** | `28,385 / 2,095 / 0 / 0` | `has_action=0%` 卻殘留 `7.79%` 噪音 `qte_cls`；`34.49%` 選單/UI；`game_state13` 存在 `is_loading & on_foot` 重疊 | `s0_act16` 歸零、`game_state13` 100% 互斥（`is_loading` 獨立且 `pw=0`）、未審風險與卡死標記歸零 |
| **Domain 3** | **New 28K Gold PS5 實錄** (`12` 支 12/23 人類實錄 → `18` 切片 `ep=5000..5017`) | **`28,367`** | `23,180 / 4,148 / 1,039 / 0` | 舊 `r2>=4` 導致 `164` 次載具跳變；開船與游泳混標；`560` 幀暗夜/水域誤標 `map/menu`；`7.03%` 凍結重複；假 `50 Hz` 時鐘；缺失 `nav_hint` GPS | VisionV3 逐幀多訊號審計 + `Qwen2.5-VL-3B` 仲裁 + **`34/34` 人類覆寫**；載具跳變 `164→46`；分離 `1,974` 開船 vs `1,420` 真游泳；補回 `11,333` 幀霓虹青 GPS；`drop=1,389` |

### 1.2 紅隊深度法證揭露之關鍵隱藏 Bug（`RT-01` – `RT-09`）

在 `$0.00` 本地審計中，紅隊（`@v3-red-team`）透過比對 `v2_meta.npz`、`v3_new_demos_meta.npz` 與 18 支原始 PS5 `actions.jsonl`，新揪出並由 `@v3-wm-author` 徹底修復 **9 類結構性資料 Bug**：

1. **`RT-01` [CRITICAL] — `ep=46 (0802)` 舊 AI Shadow 按鍵 100% 毒化人類 `act16`**：原始 `0802/actions.jsonl` 中有 `4,704/4,834` 幀 `bitmask=0`（真實人類僅按 `triangle=26`, `dpad_right=30`, `cross/circle/dpad_left=0`），舊快取卻將 `aiPredictedAction` 混入，產生 **`3,346` 假 `dpad_right`**（佔全 97K 的 `97.4%`！）、**`534` 假 `triangle`**（直接教會模型行車狂按跳車鍵！）、`498` 假 `circle`、`420` 假 `dpad_left` 與 `36` 假 `cross`。V3.1 從原始 `row["action"]` 完整重建 `4,795` 幀，誤差 **`max_diff = 0.000000`**。
2. **`RT-02` [CRITICAL] — 全 18 支 PS5 錄影 `1.73–1.78×` 時鐘／`dt` 扭曲**：原始 `timestampSec` 為合成 `frameIndex * 0.02`，但 macOS 真實 `monotonicNs` 證實 12 支 `20261223_*` 實錄真實幀率為 **`28.59–29.00 FPS`**（`stride=1` 中位數 **`dt = 35.57 ms`**，`stride=2` **`71.00 ms`**；12/17–12/21 為 `28.35–44.58 FPS`）。舊打包程式硬寫 `0.02 * stride` 導致 RoPE `dt`、偏航角積分與 `12s` `tri_suppress` 全部壓縮 `1.73–1.78×`。V3.1 全量改用真實 `monotonicNs` 並修補 `pack_v3_new_demos.py`。
3. **`RT-03` [CRITICAL] — `97K` 按鈕通道鏡像與 `L3→dpad_up` 錯位**：驗證集 `ep=48 (2222)` 中 `r1 == l1` (`200/200`)、`dpad_up == dpad_left` (`213/213`)、`dpad_down == dpad_right` (`18/18`)；`ep=44/46` 將 `L3` 誤寫進 `dpad_up`。V3.1 對 `ep=43..48` 套用標準 `action19_to_act16()`（`ep=48` 還原為 `[r1=159, l1=41, up=213, dn=18, lt=0, rt=0]`、`ep=44 dpad_up=0`），並將無原始檔之舊鏡像集 `ep=[0, 19, 33]` 全 `ch[6..15]` 歸零且 `has_buttons=0`。
4. **`RT-04` [CRITICAL] — `84K ep=79/80` 零隔離 (`0.10 s`) 跨切分資料洩漏**：改拆為 `7900..7902` 與 `8000..8002` 六段獨立 `ep_id`，於 4 個切分交界插入 `424` 幀隔離帶，確保全部跨切分時間間隔 **`>= 10.70 s`**。
5. **`RT-05` [HIGH] — 凍結重複影格、純黑影格與人工壞幀過濾**：全量標記 **`4,525` 幀 `drop_frame_mask = 1`**（`Dom 0: 2,712` 含 `0802` 高達 `21.56%` 凍結幀；`Dom 3: 1,389` 含人類標記 `ep5012_f20173`；`Dom 1 Embargo: 424`），全部強制 `policy_weight = 0.0` 並由訓練取樣器 100% 剔除。
6. **`RT-06 / RT-07 / RT-09` & ADE20K Sidewalk**：全面清除未審 `dom=0/1/2` 毒化 `risk_05s`/`stuck_flag`；修正 `1,383` 幀狀態矛盾與 `3,712` 幀全零主狀態，達成全 `125,603` 幀主狀態 `[0..5]` **100% 互斥（`sum == 1`）**；消除 `15,313` 幀 `84K` 微漂移；並於 `gcp_v3_step0_incremental_teachers.py` 將 ADE20K `class 11 (sidewalk)` 從 `Road (2)` 移出至 `0 (Other)`，確保道路中心線 `road_cx` 嚴格貼合柏油路面。

### 1.3 12/12 獨立紅隊驗證閘門總表（`v31_clean_125k_verification_report.json`）

| Gate | 驗證項目 | 狀態 | 實測核驗數據 (`2026-12-24 19:58 UTC+8`) |
|---:|---|---|---|
| **1** | `RT-01`: `ep=46 (0802)` 零 AI Shadow 按鍵 | **PASS** | `max_diff_vs_raw = 0.000000`; `btns = {x:0, o:0, sq:0, tri:26, lt:0, rt:30}` |
| **2** | `RT-02`: 全 18 支 PS5 真實 `monotonicNs` `ts_sec` | **PASS** | `24` ep slices 全符真實 `dt`, `non_mono = []`, `pack_uses_monotonicNs = True` |
| **3** | `RT-03`: 零按鈕鏡像與零 `L3→dpad_up` | **PASS** | `ep=43..48` 誤差 `0`; `ep48=[159,41,213,18,0,0]`, `ep44_dpad_up=0`, `legacy_0_19_33_bad=[]` |
| **4** | `RT-04`: 全局零跨切分 `ep_id` 與 `>=10s` Embargo | **PASS** | `leaked_eps = {}`, `emb_n = 424` (`drop=True, pw=0`), 4 處間隔皆 **`10.70 s`** |
| **5** | `RT-05`: `drop_frame_mask` 與取樣器零洩漏 | **PASS** | `total_dropped = 4,525`, `drop_with_pw>0 = 0`, `sampler_excluded = 3,625`, `200` batches 洩漏 **`0`** |
| **6** | Step 2 乾淨目標、Soft-BCE、過濾與 `py_compile` | **PASS** | `old_overwrite = False`, `clean_target = True`, `soft_risk = True`, `drop_filter = True`, `compile_errs = []` |
| **7** | ADE20K `sidewalk (11)` 移出 `Road (2)` | **PASS** | `ADE20K_TO_8[11:sidewalk] = 0`, `[6:road] = 2`, `[21:water] = 6`, `[2:sky] = 1` |
| **8** | `34/34` 人類仲裁覆寫 ＋ 4 項 v2.3 邊界修復 | **PASS** | `verdicts = 34`, `verdict_fails = []`, `edge_fails = []` |
| **9** | `125,603` 幀主狀態互斥、零 NaN/Inf、`RT-09` | **PASS** | `nan_inf = {}`, `multi_prim = 0`, `zero_prim = 0`, `unaudited_risk = 0`, `84k_micro_drift = 0` |
| **10** | `StratifiedCurriculumBatchSampler` 配額與課程 | **PASS** | `E1: 13/8/5/3/3 → E5: 10/6/10/3/3 → E14: 9/6/11/3/3`, `det = True`, `leak = 0` |
| **11** | `Dom 0` 像素審計 ＋ `#238` Sigmoid TTC 與零洩漏 | **PASS** | `imp = 132 (100% == 1.0)`, `calm 0.043 vs steer 0.469 / brake 0.455`, `boat_bad = 0/1,974`, `door_<2s = 0` |
| **12** | 輔助標籤：`s0_act16`、`qte_cls`、`Dom 3` GPS、`cam_pose` | **PASS** | `s0_mism = 0`, `dom3_gps = 11,333` (`ui_leaks = 0`), `cp_bin = True` (`has_cp = True`, `ui_leaks = 0`) |

---

## 2. 人機協同審核與本地 `Qwen2.5-VL-3B-6bit` 仲裁實證

### 2.1 本地 Apple M4 `Qwen2.5-VL-3B-Instruct-6bit` 實測能力邊界（Step A, 27 幀困難案例）

為驗證是否能以本地 VLM 取代或輔助規則重標註，我們於本地 Apple M4（純離線 HF 快取、`mlx_vlm 0.8.5`、`max_tokens=96, temp=0.0`）實測 27 幀涵蓋夜車、地下車庫、開船、水底游泳、暫停地圖、90° 俯視、`R` 撬鎖環與撞車的困難基準：

| 評測維度 | 實測結果 | 工程結論（是否適用於自動標註） |
|---|---|---|
| **推論延遲 / 規模外推** | 載入 `0.73 s`；穩態 **`1.125 s/幀`**（`p50=1.125s`, `p95=1.143s`, **`0.89 FPS`**） | 跑滿 28,367 幀需 **`8.86 小時`**；僅跑 1,500 爭議幀只需 **`28.1 分鐘`**（25 幀 `28.1 秒`） |
| **`json_valid`** | **`27 / 27 (100.0%)`** | 結構化輸出穩定 |
| **`scene_state`** | **`25 / 27 (92.6%)`** | **極適合當第二意見仲裁者**（精準克服夜車誤判 `is_menu`、室內車庫、俯視/仰天）；僅錯 2 幀（公車旁步行、夜間快艇） |
| **`crash_imminent`** | **`26 / 27 (96.3%)`** | 樣本不平衡（`25/25` TN、`1/2` TP，抓到即時 T-bone 撞車） |
| **`on_sidewalk`** | **`19 / 27 (70.4%)`** | **不可靠**（步行過街／車庫高估為 `True`，漏掉暗夜貨卡上人行道） |
| **`qte_prompt`** | **`15 / 27 (55.6%)`** | **不可用**（嚴重幻覺 `"triangle"` 達 `11/25` 非 QTE 幀，且誤判圓形 `(R)` 環） |
| **4 欄全對 (`all_4_exact`)** | **`11 / 27 (40.7%)`** | 證實 **絕不可盲目以 3B VLM 全量重標**，必須採「多訊號規則 ＋ Qwen 爭議仲裁 ＋ 人類拍板」混合流水線 |

### 2.2 Step B 爭議第二意見互補實證與 `34/34` 人類最終覆寫

在針對高優先爭議集執行的 Step B（Top 25 爭議/翻轉幀）中，Qwen 與初版多訊號規則達成 `10/25 (40.0%)` 一致、`15/25` 分歧。對全部 15 幀分歧進行人工目視覆核後證實了極強的**誤差互補性**：
- **Qwen 揪出多訊號規則真 Bug（`8 / 15`）**：成功抓出 4 幀「人站在車外撬鎖卻遭向後 Viterbi 鎖存拉成 `in_vehicle`」的漏網幀（`ep5001_f03533/3344/3390`, `ep5010_f12109`），以及 4 幀室內停車場／暗柏油路誤觸 `sidewalk_drift` 的假陽性（`ep5003_f07291/8079`, `ep5012_f20055`, `ep5013_f22916`）——隨後皆已固化為 v2.2/v2.3 規則修復！
- **多訊號規則擊敗 Qwen（`6 / 15`）**：在混濁綠水下游泳（`ep5015_f25407/25458/25699`，Qwen 幻覺為 `in_vehicle`）、夜間快艇（`ep5004_f09411`）與真實黃車駛上人行道（`ep5003_f06915/07126`）上，多訊號規則完全正確。
- **互動人工審核看板（`http://127.0.0.1:8790`）與 34 筆人類覆寫**：用戶透過極簡 25 張必審介面完成 **`34` 筆人工仲裁**（寫入 `human_verdicts.json`），連同 4 筆視覺邊界特例（`ep5001_f04392` Pay'n'Spray 賣車選單、`ep5011_f15302` 車庫淡出、`ep5013_f23979` 機場翻車騰空、`ep5000_f00331` 撬鎖前門提示）100% 合併為最高優先覆寫（Gate 8 `0` 失誤）。
- **精確 Clopper-Pearson 95% 統計保證**：針對高風險集合 100% 全檢後，剩餘共識池須採跨集數且相鄰間隔 **`>= 5 秒`** 之獨立分層抽樣（防止影片自相關虛胖 $N_{\text{eff}}$）：`N=30, k=0` 單尾 95% 上界 `< 9.50%`（快速煙霧檢）；`N=50, k=0` `< 5.82%`；工程簽核推薦 **`N=100, k=0 → < 2.95%`**（雙尾 `3.62%`）；`N=200, k=0 → < 1.49%`。

---

## 3. 物理驅動 Sigmoid Speed × Depth × Control ＋ Impact-Anchored Steep Sigmoid TTC 軟風險曲線

在 V3.0 中，`risk_05s` 受限於舊 VLM 抽幀閃爍與過於粗糙的二元定義（`ep=46` 高達 `42.66%` 假陽性，且 Stage 2 舊程式碼甚至將 `risk_05s == 1` 強行覆寫訓練目標油門/煞車，造成模型「見風險就盲煞」與 `val_risk_auroc = 0.6659` 過擬合）。歷經三輪盲測視覺審計與用戶物理波形回饋（`#227 → #234 → #238`），V3.1 建立了完全由客觀物理與駕駛行為驅動的 **連續三段軟風險目標 `risk_score_clean ∈ [0, 1]`**：

### 3.1 核心物理公式與嚴格邊界隔離
所有風險計算**嚴格限定於連續有效陸地駕駛區段內**（`in_veh == 1 & in_boat == 0 & !is_menu & !is_map & !garage_guard & drop == 0`，且已穩定坐入車內 **`>= 2.0 s`**，完全隔離上車關門鏡頭晃動、開船、選單與車庫）：
1. **速度代理 $v_{\text{norm}} \in [0, 1]$ 與上引擎蓋深度威脅 $d_{\text{haz}} \in [0, 1]$**：
   - $v_{\text{norm}} = \max(\text{flow\_speed}_{0.5\text{s}},\ 0.70 \cdot \overline{\text{R2}}_{0.5\text{s}})$，確保緊急滑行／收油急轉時速度代理不掉零；
   - $d_{\text{haz}}$ 結合 Upper-Hood (`y ∈ [30%, 55%]`) 中央與雙側 3 幀中位深度逼近量及逼近速率 $(-\mathrm{d}u_C/\mathrm{d}t)_+$。
2. **即時 Speed × Depth × Control 閃避風險 $r_{\text{maneuver}} \in [0, 0.78]$**：
   - 整合急打方向盤幅度 `|LX|`、方向盤急變率 `|ΔLX_0.25s|`、重煞 `L2` 與收油驟降 `r2_cut`，經減去靜止基準線之陡峭 Sigmoid 激活（上限鎖死於 **`0.78`**，絕不侵入實撞紅區），並搭配持續 `>=2` 幀觸發之 **`0.70 s`（`k=8.0`）S 曲線前導拉升**。
3. **精確實體碰撞錨點（`impact_anchor == 1 → 1.000`）＋ 陡峭向後 Sigmoid TTC 曲線**：
   - 透過多條件實體碰撞驗證鎖定全量 **`132` 幀真實撞擊瞬間**（`Dom 0: 44`, `Dom 3: 88`，**`100.0%` 嚴格 `== 1.000`**），並沿真實 `monotonicNs` 時間軸向前 `2.0 s` 展開歸一化陡峭 Sigmoid（`k = 5.5, mid = 0.90 s`）：`dt=2.0s → 0.00`、`1.0s → 0.36`、`0.50s → 0.90`、`0.25s → 0.97`、`0.00s → 1.00`。
4. **最終合成與 Stage 2 Soft-BCE 損失**：
   - `risk_score_clean = clip(max(ramp_crash_sig, ramp_maneuver_sig), 0, 1)`；`risk_05s = (risk_score_clean >= 0.80)`（100% 純粹即將碰撞/實撞區）；`risk_tier = 0 (<0.12) / 1 ([0.12, 0.80)) / 2 (>=0.80)`。
   - 於 `gcp_v3_step2_world_model.py` **徹底刪除舊版 `R2/L2` 動作強制覆寫**，改採加權三段 **Soft-BCE**：$w_{\text{risk}} = 1.0 + 1.5\cdot\mathbb{I}(r > 0.35) + 1.5\cdot\mathbb{I}(r > 0.80)$。

### 3.2 實測物理分離度與波形驗證（`50,878` 幀已審 PS5 資料）

| 檢驗指標 | 實測數值（Gate 11 獨立核驗） | 物理意義與驗證結論 |
|---|---|---|
| **平順直行巡航 (`|LX|<0.1, L2<0.05, R2>0.5`, `N=6,507`)** | **`p25 = 0.000` / `p50 = 0.043`** | 正常直行極度安靜，零誤報 |
| **高速急轉 (`|LX|>0.85`, `N=4,458`)** | **`p50 = 0.469` / `p75 = 0.558`** | 較平順直行分離 **`10.9×`** |
| **重度煞車 (`L2>0.50`, `N=1,436`)** | **`p50 = 0.455` / `p75 = 0.615`** | 較平順直行分離 **`10.6×`** |
| **三段分佈 (`125,603` 幀全量)** | `T0: 107,164` ｜ `T1: 17,972` (`Dom0: 7,153` + `Dom3: 10,819`) ｜ **`T2: 467`** (`Dom0: 269` + `Dom3: 198`, 陸地駕駛 **`1.49%`**) | `impact_anchor = 132` 幀 100% `== 1.000`；`T2` 100% 純粹實撞前夕 |
| **代表性波形驗證（真實 `monotonicNs`）** | `ep5016 T-bone@100.59s`: `-1.6s 急轉 0.42 → -0.5s 0.91 → 0.0s 1.00`；`ep44 Pileup@94.64s`: `-0.5s 0.91 → 0.0s 1.00` | 急轉反應即時拉升＋撞前單調陡升，100% 符合人類駕駛因果直覺 |
| **跨邊界零洩漏檢查** | `boat_bad = 0/1,974` (`has_risk_lbl=0`)、`non_veh_bad = 0`、`door_<2s = 0`、`Pay'n'Spray/garage = 0/3`、`fp6 = []` | 徹底根除 V3.0 與初版的所有假陽性類別 |

---

## 4. Gate 12 輔助標籤硬化與張量契約對齊（`commit de0591a`）

在發動 V3.1 雲端訓練前，我們同步審計並修復了四項原本會默默拖累下游頭的輔助標籤（Gate 12 全數 PASS）：

1. **`s0_act16` 100% 同步對齊**：將 `VisionV3` 的快反應動作頭目標 `s0_act16` 與清洗後的 `act16` 嚴格同步（**`0` 筆不一致**；`ep=46` 精確為 `tri=26, dpadR=30`；無手把動作之 `Dom 2` 與所有 `drop_frame_mask == 1` 幀歸零）。
2. **Swift 合約統一之 `qte_cls`（4 類：`0=none, 1=door/triangle, 2=r_ring, 3=square`）**：統一 `Dom 0`（`{1: 1,300, 2: 383, 3: 346}`）與 `Dom 3`（`{1: 251, 2: 483, 3: 25}`）類別索引至 `V3MinimalFSMTests.swift` 合約，採用雙色（白核＋粉紅/洋紅光暈＋形態學橋接）3-Ring 偵測器，並嚴格於 `is_map | is_menu | R2 >= 0.25 | wasted` 歸零，徹底消除地圖與高速行車 QTE 誤觸。
3. **`Dom 3` 霓虹青小地圖 GPS 路徑復原（`dom3_gps_nav_28k.npz`）**：透過左下角小地圖霓虹青導航路徑偵測，成功為原本缺失導航訊號的 `Dom 3` 復原 **`11,333` 幀有效 `nav_hint` GPS 方向標籤**（與實測驗證相關係數 **`r = 0.90`**），`has_nav_lbl = True` 且 **`0` 幀 UI/無 GPS 洩漏**。
4. **`cam_pose` 原始 Logit BCE 爆炸修復與 Stage-0 幾何硬化**：
   - 發現快取中 `cam_pose[:, 2]` 曾儲存未界定原始 Logit（範圍 **`[-23, +14]`**），若直接送入 `binary_cross_entropy_with_logits` 將導致訓練目標越界爆炸。`clean_cam_pose_binary()` 強制將其轉為嚴格二元 `{0.0, 1.0}`，結合幾何條件（`pitch <= -0.45 & horizon_y <= 0.18`）、亮度守衛（車內 `luma >= 44`、步行 `>= 35`）與 5 幀多數決濾波，並於 `gcp_v3_step1_vision.py` 加入 `has_cam_pose * dep_valid` 遮罩（**`0` UI 洩漏**）。
   - 同步於 `gcp_v3_step0_incremental_teachers.py` 強化 `compute_cam_pose_from_depth_sem()`，新增上半部地面佔比 `ground_top50 >= 0.35`、`top_is_near_surface (top_d >= 0.30)` 與正垂直深度斜率 `depth_contrast ∈ [0.06, 0.28)`，從根源杜絕暗夜天空、灰霧仰視、車庫天花板與高架橋誤判為 90° 俯視。

---

## 5. 分層課程取樣器與下游凍結訓練策略（`~$0.75` GCP）

### 5.1 五桶分層課程批次取樣器（`v31_stratified_sampler.py`）

為避免多數平順駕駛淹沒關鍵長尾事件，並消除舊訓練中重複幀與難例失衡問題，V3.1 實作 `StratifiedCurriculumBatchSampler`（Gate 10 驗證確定性、配額與 `0` 洩漏）：

| 桶編號與名稱 | Train 可用樣本數 | Epochs 1–4 配額 (`bs=32`) | Epoch 5 配額 (`bs=32`) | Epoch 14 配額 (`bs=32`) | 設計目的 |
|---|---:|---:|---:|---:|---|
| **B0: `ps5_clean_drive`** | `12,810` | `13` (`40.6%`) | `10` (`31.3%`) | `9` (`28.1%`) | 穩固真實 PS5 操控與道路視覺主體 |
| **B1: `web_84k_drive`** | `23,887` | `8` (`25.0%`) | `6` (`18.8%`) | `6` (`18.8%`) | 提供多樣化路網與車流轉向先驗（已零洩漏隔離） |
| **B2: `hard_edge`** | `16,728` | `5` (`15.6%`) | `10` (`31.3%`) | **`11` (`34.4%`)** | 動態課程爬坡，中後期聚焦撞擊前夕、急閃避與困難邊界 |
| **B3: `on_foot_qte`** | `13,476` | `3` (`9.4%`) | `3` (`9.4%`) | `3` (`9.4%`) | 維持步行探索、上車與 `(R)`/`□`/`△` QTE 識別 |
| **B4: `water_menu_neg`** | `5,577` | `3` (`9.4%`) | `3` (`9.4%`) | `3` (`9.4%`) | 防止水域、選單、地圖與載入畫面退化 |
| **已排除 `drop_frame_mask`** | **`3,625` 幀（嚴格排除）** | **`0` 洩漏** | **`0` 洩漏** | **`0` 洩漏** | 200 個隨機測試批次中 0 筆凍結／壞幀／隔離帶洩漏 |

### 5.2 下游凍結訓練架構策略（Stage 1-B Frozen-Backbone ＋ Stage 2）

由於 V3.0 Stage 1-A 已經在無 Skip 條件下達成 `33.59 dB`（50 幀未見畫廊）／`32.41 dB`（2,000-Val）的高保真像素流形 `z_wm` 與穩定 3D 深度重建，且 V3.1 的核心突破集中於下游狀態、QTE、GPS、動作與物理 Sigmoid 風險標籤：
- **Stage 1-B（`--epochs-a 0 --epochs-b 6 --save-prefix vision_v31`）**：完整載入並**凍結 Stage 1-A 骨幹與 BatchNorm eval 統計量**，保證 `val_recon_psnr_mean` 與 `val_depth_3d_psnr_mean` 維持 `>= 30 dB` 零退化；僅以 12/12 清洗後之 `v31_unified_125k_meta_clean.npz` 重訓下游分類與控制頭（`game_state13`, `qte_cls`, `nav_aux`, `s0_act16`），輸出獨立權重 `vision_v31_best.pt`（絕不覆蓋 V3.0）。
- **Stage 2（`WorldModelV3` ＋ `--use-stratified-sampler`）**：載入 `vision_v31_best.pt` 與乾淨 `125K` 中繼資料，以 Soft-BCE 三段 Sigmoid 風險損失（零 `R2/L2` 覆寫）、真實 `monotonicNs` RoPE 時間差與 5 桶分層課程取樣器重訓 `wm_v31_best.pt`。
- **成本與工時效益**：免除重跑 Stage 1-A 長週期重建訓練，將雲端 GCP L4 訓練時間削減約 **`~70%`**，總雲端預算壓低至 **`~$0.75`**（完訓立即自動執行 `gcloud compute instances stop` 並驗證 `TERMINATED`）。

---

## 6. 即時 GCP V3.1 下游訓練日誌與 V3.0 vs V3.1 實測 A/B 對照表

> [!NOTE]
> 本節保留標準化實測欄位，待 `@v3-gcp-ops`（Stage 1-B / Stage 2 即時 Epoch 戰報與關機確認）及 `@v3-qa-verifier`（CoreML FP16 Pure-ANE 轉換與離線駕駛 HUD A/B，含 `v3_hud_01_crash_recovery_2040.mp4` 57s 實撞對照）回報真實數據後逐筆填入。

### 6.1 GCP L4 環境預檢、關鍵對齊攔截與執行紀錄

| 項目 | 實測狀態 / 數值 |
|---|---|
| **VM 實例 / 區域 / GPU** | `gta-v3-l4-run1` (`us-central1-a`, `1× NVIDIA L4 23,034 MiB`, driver `580.196.07`, `/dev/root` `180G` free) |
| **🔴 開訓前重大攔截 (`#243` → `#245`)** | `@v3-gcp-ops` 於上機比對發現本地舊 `v2_meta.npz` (V2.0 F1, `97,236`f) 比 VM 實機 V2.1 memmap (`97,036`f) 多出 200 幀 `Dom 1`，會導致 `Dom 3` 全部錯位 +200 幀！立即改以 GCS 權威 `v2_1_teacher_cache_97k/v2_meta.npz` 重建 **`125,403` 幀** 精確對齊版 `v31_unified_125k_meta_clean.npz`（`dom0=[0..38527]`, `dom2=[38528..69007]`, `dom1=[69008..97035]` [`28,028`f], `dom3=[97036..125402]`；`train=101,323 / val=15,065 / test=8,791 / embargo=224`, `drop_frame_mask=4,325`, `10.70s` 隔離） |
| **Preflight Audit (`@v3-red-team`)** | **`[preflight-GO]` 100% PASS**（`2026-12-24 20:16 UTC+8`：確認 `125,403` 索引零偏移、Stage 1-A 凍結含 BatchNorm eval `z_wm_diff = 0.0`、`z_wm_v3_64x18x32.f16` 8.7G 潛空間快取可安全重用、Step 2 Soft-BCE 與 `straight_mask` 修復） |
| **Resumed Stage 1-A Checkpoint** | `/home/hsucw/v3_work/v3_checkpoints/vision_v3_best.pt`（`35M`，`52,525` trainable / `9,053,589` frozen params） |
| **Stage 1-B 狀態** | **COMPLETE**（`20:16 → 20:26 UTC+8`, **`8.8 min`**, `vision_v31_best.pt` `36,577,505 B`, `sha256[:16]=31f659365571917c`） |
| **Stage 2 狀態** | **COMPLETE**（`20:26 → 22:14:45 UTC+8`, `14` epochs × `56,000`/ep, `rc=0`, `0` NaNs；`wm_v31_best.pt` `11,021,665 B`, `sha256[:16]=6bcb72095f67ac3a`） |
| **本地與雲端產物驗證** | 已下載至 `/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v31_trained/`（`torch.load` OK, `0` `.gstmp`, `11` 張 preview JPG；同步備份至 `gs://gta-agent-train-2026-bucket/v31_run1/`） |
| **最終 VM 關機驗證與實際工時** | **`STATUS=TERMINATED` 已驗證**（`$0/hr` GPU 計費，300GB SSD 與凍結快取完整保留供 V3.2 重用）；全程實測 **`20:16:18 → 22:14:45 UTC+8`（`~1h 58m` on 1× L4）** |

### 6.2 Stage 1-B 凍結骨幹實測對照（V3.0 Ep 0 Pre-Finetune → V3.1 Ep 6 Best，`vision_v31_best.pt`）

- **Stage-A 30 dB 凍結零退化閘門（100% PASS）**：`stageA_recon_delta_db == 0.0`（`32.47 dB` mean / `29.46 dB` p10 / `23.78 dB` min）、`stageA_depth_delta_db == 0.0`（`25.84 dB` 3D depth mean / `24.53 dB` depth mean）、`val_water_iou = 0.2485`、`val_cam_pitch_mae = 0.313`。
- **下游頭實測躍升（`train = 98,277`, `val = 14,206`, `eval_sub = 2,500`, `8.8 min` on L4）**：

| 評估指標 | Ep 0 (`V3.0` Pre-Finetune) | **Ep 6 (`V3.1` Best)** | 實測變化 (Δ) | 備註 |
|---|---:|---:|---:|---|
| **`stage1b_score` (綜合指標)** | `4.9351` | **`5.5648`** | **`+0.6297`** | 全指標顯著上揚 |
| **`val_state13_f1` / `macro_f1`** | `0.7114` / `0.4770` | **`0.8054`** / **`0.5270`** | **`+9.40%` / `+5.00%`** | 100% 互斥清洗見效 |
| **`val_on_foot_f1`** | `0.4895` | **`0.7711`** | **`+28.16%`** | 最大突破（消除車外撬鎖誤標） |
| **`val_in_veh_f1`** | `0.8897` | **`0.9058`** | **`+1.61%`** | 雙向鎖存與防跳變 |
| **`val_menu_map_f1`** | `0.5781` | **`0.6099`** | **`+3.18%`** | 修正 560 暗夜假選單＋補抓綠地圖 |
| **`val_in_water_f1`** | `0.5814` | **`0.6000`** | **`+1.86%`** | 由 Ep 2 `0.3179` 穩健回升，零崩潰 |
| **`val_qte_acc` / `macro_f1`** | `0.9028` / `0.3166` | **`0.9473`** / **`0.4278`** | **`+4.45%` / `+11.12%`** | Ep 4 峰值 `0.4461`；Swift 4 類統一 |
| **`val_gps_mae` / `pres_f1`** | `0.3939` / `0.8529` | **`0.3395`** / **`0.8904`** | **`-13.8%` / `+3.75%`** | `Dom 3` 11,333 幀霓虹青 GPS 復原見效 |
| **`val_road_cx_mae`** | `0.1868` | `0.1897` | `+0.0029` | 持平（±0.003） |
| **`val_s0_act_l1` / `route_acc`** | `0.1488` / `0.2433` | **`0.1290`** / **`0.2648`** | **`-13.3%` / `+2.15%`** | `s0_act16` 清洗與同步見效（`btn_f1=0.0` 待 Stage 2） |

### 6.3 Stage 2 `WorldModelV3` 逐 Epoch 驗證日誌（`wm_v31_best.pt`，`~453s/ep` on L4）

| Epoch | `score` | `val_z_psnr` (dB) | `val_z_psnr_moving` (dB) | `val_act_mae` | `CF_win` / `MemErr` | `RiskBCE` / `MAE` | `RiskAUC` (T2 / Soft) | `BtnF1` / `TriLeak` | 備註 |
|---:|---:|---:|---:|---:|---|---|---|---:|---|
| **V3.0 基線** | — | `23.463` (moving N=800) | `23.463` | 見 §6.4 7-Clip 實測 | `99.75%` / `2.78°` | — | `0.6659` (舊毒化標籤) | — / `0.00%` | 舊 V3.0 參考 |
| **Ep 01** | `8.748` | `26.07` | `25.20` | `0.0793` | `99.7%` / `7.9°` (`AUC 1.000`) | `0.4039` / `0.1098` | `0.376` / `0.817` | `0.000` / `0.00%` | 初始收斂，零 NaN |
| **Ep 02** | `8.803` | `26.25` | `25.36` | `0.0742` | `99.7%` / `7.2°` (`AUC 1.000`) | `0.4063` / `0.1169` | `0.369` / `0.797` | `0.000` / `0.00%` | `ActMAE` 快速下降 |
| **Ep 03** | `9.158` | `26.36` | `25.46` | `0.0745` | `99.6%` / `6.0°` (`AUC 1.000`) | `0.4122` / `0.1218` | `0.549` / `0.796` | `0.323` / `0.09%` | `wm_v31_best.pt` 更新 |
| **Ep 04** | `8.894` | **`26.39`** | **`25.50`** | **`0.0639`** | `99.6%` / `5.5°` (`AUC 1.000`) | `0.4155` / **`0.1083`** | `0.383` / `0.797` | `0.000` / `0.00%` | `ActMAE` & `PredPSNR` 創新佳 |
| **Ep 05** | `9.128` | `26.35` | `25.49` | `0.0694` | `99.7%` / `4.9°` (`AUC 1.000`) | `0.4186` / `0.1299` | **`0.673`** / `0.794` | `0.000` / `0.00%` | 進入課程第 2 階段（`hard_edge` 倍增） |
| **Ep 06** | **`9.220`** | `26.34` | `25.48` | `0.0698` | `99.6%` / `4.7°` (`AUC 1.000`) | `0.4210` / `0.1249` | `0.301` / `0.782` | **`0.786`** / `0.09%` | **`wm_v31_best.pt` 目前最高**；`BtnF1 0.786` |
| **Ep 07** | `8.887` | `26.29` | `25.47` | `0.0692` | `99.5%` / `4.9°` (`AUC 1.000`) | `0.4255` / `0.1291` | `0.388` / `0.788` | `0.027` / `0.45%` | `tr_loss` 持續單調下降 |
| **Ep 08** | `8.760` | `26.25` | `25.43` | `0.0765` | `99.6%` / **`4.6°`** (`AUC 1.000`) | `0.4507` / `0.1482` | `0.251` / `0.760` | `0.033` / `0.45%` | `MemErr` 降至 `4.6°`；`RiskBCE` 輕微漂移 |
| **Ep 09** | `8.806` | `26.34` | **`25.51`** | `0.0744` | `99.7%` / `4.8°` (`AUC 1.000`) | `0.4387` / `0.1308` | `0.262` / `0.778` | `0.037` / `0.27%` | `Mov PSNR` 創新高 **`25.51 dB`** |
| **Ep 10** | `8.706` | `26.11` | `25.30` | `0.0734` | `99.6%` / `4.3°` (`AUC 1.000`) | `0.4554` / `0.1393` | `0.235` / `0.759` | `0.000` / `0.00%` | `MemErr` 續降至 `4.3°`；`TriLeak 0.00%` |
| **Ep 11** | `8.716` | `26.21` | `25.41` | `0.0750` | `99.6%` / `4.3°` (`AUC 1.000`) | `0.4471` / `0.1305` | `0.221` / `0.761` | `0.000` / `0.18%` | `RiskBCE`/`AUC_soft` 進入平台期 |
| **Ep 12** | `8.729` | `26.21` | `25.42` | `0.0775` | `99.5%` / `4.0°` (`AUC 1.000`) | `0.4520` / `0.1407` | `0.228` / `0.765` | `0.000` / **`0.00%`** | `MemErr 4.0°`；`TriLeak 0.00%` |
| **Ep 13** | `8.730` | `26.22` | `25.43` | `0.0765` | — / **`3.7°`** | `0.4452` / `0.1370` | `0.218` / `0.763` | `0.000` / `0.09%` | `MemErr` 續降至 **`3.7°`** |
| **Ep 14 (Final)** | `8.775` | `26.27` | `25.46` | `0.0783` | — / **`3.7°`** | `0.4400` / `0.1339` | `0.250` / `0.768` | `0.018` / `0.18%` | 14/14 完訓（`0` NaNs） |
| **Selected Best (`Ep 06`)** | **`9.220`** | **`26.34`** | **`25.48`** | **`0.0698`** | **`99.6%`** (`d=0.1213`) / `4.7°` (`HitAUC 1.000`) | **`0.4210`** / `0.1249` | `0.301` / **`0.782`** | **`0.786`** / **`0.09%`** | 內嵌校準溫度：`temp_risk=1.2333` (`NLL 0.421→0.417`), `temp_btn=0.7000` (`NLL 0.0160→0.0141`), `temp_mem=0.3500` |

> [!NOTE]
> **驗證集風險統計與 Ep 07–12 過擬合診斷（`#250`, `#255`, `#256`）**：
> 1. **Val 硬碰撞樣本稀少**：`VAL (split_id==1)` 共有 `8,292` 幀 `has_risk_lbl==1`，其中 `1,442` 幀滿足 `risk_soft >= 0.35`（故 `AUC_soft` 穩健），但 `risk_05s == 1` 僅 `53` 幀（全在 `ep=48`，在 `val=3,000` 子抽樣中僅約 `~10` 幀），導致 `AUC_hard` 與 `BtnF1` 逐 Epoch 變異劇烈。完訓後將由 `@v3-qa-verifier` 於全量 `ep=48` 與離線實撞影片完整評測。
> 2. **無 `depth_cue` 下之 `risk_trunk` 記憶過擬合**：Ep 05+ 進入課程第 2 階段（`hard_edge` 倍增）後，`tr_loss` 持續單調下降（`-0.298 → -0.382`），但 Val `RiskBCE` 由 `0.404` 緩升至 `0.452`、`AUC_soft` 由峰值 `0.817` 回落至 `0.765`——這正是缺少顯式物理深度／速度特徵時仰賴外觀記憶的典型過擬合訊號，直接印證第 8 節 **V3.2**（學生深度 `depth_cue [1, 6]` ＋ `ego_speed_head [1, 2]` ＋ `risk_trunk` 強 Dropout/Weight-Decay ＋ 確定性全正例 Val 評估）之必要性；同時 `wm_v31_best.pt` 的自動選優機制已成功保留 Ep 06 (`score=9.220`) 避開後期過擬合。

### 6.4 Apple M4 Pure-ANE CoreML FP16 與 7-Episode 因果 A/B 實測（V3.0 vs V3.1，`14,431` 幀）

#### A. Apple M4 Pure-ANE 獨立基準（`CPU_AND_NE`, 嚴格 `0%` Metal GPU, 40 warmup + 250 iters）
- **部署模型（獨立封存於 `world_model/v31_trained/coreml_v31/`）**：`VisionV31_ConvNeXtFemto.mlmodelc` (`5.461M`) ＋ `WorldModelV31_EgoMemory_RoPE.mlmodelc` (`2.738M`，內嵌 `temp_risk=1.2333, temp_btn=0.70, temp_mem=0.35`) ＝ **`8.199M` 部署參數**。
- **Stage-A 30 dB 凍結位元一致（Bit-Exact）**：vs V3.0 `z_wm_max_abs_diff = 0.0`、`depth_max_abs_diff = 0.0`。
- **純 ANE 延遲**：VisionV3.1 **`3.181 ms` P50** (`mean 3.198 ms`, `p95 3.306 ms`) ＋ WorldModelV3.1 **`1.242 ms` P50** (`mean 1.259 ms`, `p95 1.444 ms`) ＝ **合計 `4.423 ms` P50（`mean 4.457 ms`, `226.1 FPS` 上限，遠低於 `7.0 ms` 紅線！）**。
- **FP16 Parity MAE（PyTorch vs CoreML）**：`z_wm=0.00426`, `depth=0.00295`, `act_cont=0.00215`, `risk_prob_cal=0.00193`, `btn_prob_cal=0.00001`, `z_next_pred=0.00186`, `traj5=0.00048`（全有界輸出頭 100% `< 0.005` PASS）。

#### B. 7-Episode 全因果 CoreML A/B 對照（`a_hist = a[t-1]`, `14,431` 幀，波形圖見 `v31_ep48_and_2040_risk_ab_waveforms.png`）

| 評測切片 / 關鍵指標 | `GTA 6 V3.0` | **`GTA 6 V3.1`** | 實測變化 / 物理意義 |
|---|---:|---:|---|
| **`ep=48` (100% Unseen Val, `6,358`f) 駕駛控制 MAE** | `LX 0.1328` / `R2 0.2314` / `L2 0.0430` | **`LX 0.0932`** / **`R2 0.1323`** / **`L2 0.0307`** | **未見集全面大勝**：`LX -29.8%` / `R2 -42.8%` / `L2 -28.6%`；`tri_leak = 0.04%` |
| **`ep=48` (Unseen Val) 閃避風險與防誤報** | `calm 0.4209` / `steer÷calm 0.80×` / `AUC_soft 0.5881` | **`calm 0.0764`** / **`steer÷calm 5.01×`** / **`AUC_soft 0.7050`** | 平順巡航降噪 **`5.5×`**，`brake÷calm` 由反相 `0.53× → 3.72×`，`RiskMAE -41.9%` (`0.2348→0.1365`) |
| **`ep=48` (Unseen Val) Stage 1-B 狀態/QTE/GPS** | `on_foot 0.4156` / `menu_map 0.8554` / `r_ring 0.000` / `gps 0.3671` | **`on_foot 0.6849`** / **`menu_map 0.9025`** / **`r_ring 0.5314`** / **`gps 0.3005`** | `on_foot +26.9%`、`r_ring` 零到有、`gps_pres_f1 0.9089→0.9434` |
| **`ep=48` (Unseen Val) Tier-2 未見實撞峰值 (誠實紅隊)** | `AUC_hard 0.6274` | `AUC_hard 0.3611`, `impact_max 0.3267 (0/2 >=0.75)` | **核心實證缺口**：無 `depth_cue` 下未見撞擊僅拉升至 `0.33`（訓練集 `0.99`），直接確認 V3.2 必要性！ |
| **`ep5016` (`204033` 57s-video / 100.6s T-Bone 實撞)** | `AUC_hard 0.0681` (反相), `impact_max 0.4475`, `tri_leak 0.392%` | **`AUC_hard 0.9998`**, **`AUC_soft 0.9173`**, **`impact_max 0.9907 (1/1)`**, **`tri_leak 0.000%`** | `calm 0.4421→0.0338`、`steer÷calm 0.81×→14.23×`，徹底反轉 V3.0 撞前反相崩潰 |
| **`ep5017` (100% Unseen Val 撞後恢復)** | `AUC_soft 0.3676`, `calm 0.4825`, `steer÷calm 0.73×`, `on_foot 0.7742` | **`AUC_soft 0.8234`**, **`calm 0.0124`**, **`steer÷calm 41.62×`**, **`on_foot 0.9412`** | `R2 MAE 0.1563→0.1151`、`gps_dx_mae 0.8091→0.7021` |
| **`ep5010` (100% Unseen Val 暗車庫＋撬鎖)** | `AUC_soft 0.5459`, `steer÷calm 0.94×`, `on_foot 0.6286`, `qte 0.9223` | **`AUC_soft 0.7781`**, **`steer÷calm 8.98×`**, **`on_foot 0.8320 (+20.3%)`**, **`qte 0.9642`** | `menu_map 0.6653→0.7535`、`gps_dx_mae 0.4087→0.3391` |
| **`ep5005` (100% Unseen Val 夜間游泳) & `ep5004` (快艇)** | `ep5005`: `water 0.7922`, `in_veh 0.6931`, `menu 0.0` | **`ep5005`**: **`water 0.9315 (+13.9%)`**, **`in_veh 0.8689`**, **`menu 1.0`** | 徹底消除暗水假選單；`ep5004` `in_veh 0.9879`、`water 0.2502→0.7056`、`tri_leak 0.000%` |
| **`ep5000` (`200222` 撬鎖＋破窗)** | `on_foot 0.7445`, `r_ring 0.000`, `AUC_hard 0.5407`, `max 0.6323` | **`on_foot 0.9843`**, **`r_ring 0.9753`**, **`AUC_hard 0.9974`**, **`max 0.9844 (2/2)`** | 雙色 3-Ring `(R)` 撬鎖偵測由 `0% → 97.53%` |

---

## 7. 變更與進度追蹤紀錄（Chronological Engineering Log）

- **`2026-12-24 16:00–16:14 UTC+8`**：上線互動審核看板 `http://127.0.0.1:8790`（`review_server.py` + 極簡 25 張必審介面），完成本地 `Qwen2.5-VL-3B-6bit` 27 幀實測與 25 幀爭議仲裁，並收集用戶 `34/34` 人工判定。
- **`2026-12-24 16:37–17:21 UTC+8`**：完成 `Dom 3` (28,367f) 與 `Dom 0` (`ep=43..48`, 22,511f) 像素級清洗、125,603 幀四域統一淨化與 5 桶分層課程取樣器，通過紅隊 11/11 閘門。
- **`2026-12-24 18:39–19:25 UTC+8`**：歷經客觀未來 1.0s 因果驗證 → Impact-Anchored TTC → 物理 **Sigmoid Speed × Depth × Control ＋ Steep Sigmoid TTC** 升級（`10.9×` / `10.6×` 分離、`132` 實體碰撞錨點），通過紅隊 11/11 驗證。
- **`2026-12-24 19:55–19:59 UTC+8` (`commit de0591a`)**：完成 Gate 12 全部 4 項輔助標籤硬化（`s0_act16` 同步、Swift `qte_cls` 統一、`Dom 3` 11,333 幀霓虹青 GPS 復原、`cam_pose` 二元與幾何硬化），達成 **`ALL_12_GATES_PASS (12/12)`**。
- **`2026-12-24 20:05–20:16 UTC+8`**：開訓前 `@v3-gcp-ops` 攔截 `125,603 vs 125,403` VM 索引對齊差異，`@v3-wm-author` 立即改以權威 V2.1 `97,036`f 重建精確 `125,403` 幀乾淨中繼並修復 `Stage 1-B`/`Stage 2` 邊界，獲 `@v3-red-team` `[preflight-GO]` 啟動訓練。
- **`2026-12-24 20:16–20:27 UTC+8`**：**Stage 1-B (`vision_v31_best.pt`) 完訓（`8.8 min`）** — Stage-A `32.47 dB` 重建與 `25.84 dB` 3D 深度零退化（`delta == 0.0`），下游 `val_on_foot_f1` `+28.16%`、`val_state13_f1` `+9.40%`、`val_qte_macro_f1` `+11.12%`、`val_gps_mae` `-13.8%`、`val_s0_act_l1` `-13.3%`；**Stage 2 (`wm_v31`) 已於 `20:26 UTC+8` 重用凍結 `z_wm` 快取啟動**。
- **`2026-12-24 22:26–22:32 UTC+8`**：**V3.1 CoreML FP16 Pure-ANE 轉換與 7-Episode A/B 完測 (`4.423 ms` P50 / `226.1 FPS`, 0% GPU, 全 Parity `<0.005`)** — Unseen Val `ep=48` 駕駛控制 `LX -29.8% / R2 -42.8% / L2 -28.6%`、`calm_p50` 降噪 `5.5×`、`steer/calm` 由反相 `0.80× → 5.01×`、`ep5017` `41.62×`、`ep5005` `water +13.9% / menu 0→1.0`；同時誠實確認未見 `ep=48` Tier-2 實撞僅 `0.33` (`0/2 >= 0.75`)，直接鎖定啟動中的 **V3.2 Depth-to-Risk + Ego-Speed**（`--tier2-risk-w 10.0`，已於 `22:29 UTC+8` 上線 GCP L4 訓練）。V3.1 完整產物歸檔至 GitHub (`origin/main`) 與 Google Drive [`12_V3.1_Downstream_20261224`](https://drive.google.com/drive/folders/1dM5C845-AZSs1W0D2RqAb5USuYmVG5Y7)。

---

## 8. 下一階段已實作與排程：V3.2 Depth-to-Risk ＋ Ego-Speed Direct Wiring（`models_v32.py` — `#251 / #253 / #261 / #262`）

針對 V3.1 Stage 2 觀察到之無顯式深度／車速下 `risk_trunk` 過擬合與 `BtnF1 @ 0.5` 懸崖效應，`@v3-wm-author` 已於隔離模組 `world_model/v3_pipeline/models_v32.py` 與 `gcp_v32_step2_world_model.py` 完成 **V3.2 輕量級升級**（嚴格隔離 V3.0/V3.1 腳本與權重）：
- **架構與 Pure-ANE 實測（`WorldModelV32_EgoMemory_RoPE`, `2.751M` 部署參數 = 僅 `+10K`）**：經 `@v3-red-team` 獨立 CoreML FP16 轉換實測，於 Apple M4 Pure-ANE 達 **`1.832 ms P50`**（`11` 個 FP16 輸出，完整守住 `< 7.0 ms` 紅線）：
  1. **連續時間潛空間速度 `z_vel`**：`((z_now - z_prev) * (0.04 / dt_seq[:, -2].clamp(0.015, 0.25))).clamp(-6, 6) * valid_mask[:, -2]` 匯入 `spatial_kv`（FPS／掉幀不變且 FP16 安全）。
  2. **學生深度直連風險路徑 `depth_cue [1, 6]`**：由凍結 `vision_v31_best.pt` 直接抽取上引擎蓋 `[30%..55%]` 三帶 85th 百分位深度與因果逼近率 `[uL, uC, uR, duL/dt, duC/dt, duR/dt]`（`student_depth_cue_v32.npz`，零師生域差，NumPy/Torch 誤差 `5.96e-08`），經 `Linear(6, 32) + SiLU` 注入具強正則化之 `risk_trunk`（`LayerNorm(128) + Dropout(0.40)` + 專屬 `weight_decay=5e-2`，`d(risk)/d(depth_cue) > 0`），並支援可調 Tier-2 權重 `--tier2-risk-w`（預設 `8.0–10.0`，視 V3.1 實撞峰值調整至 `12.0`）。
  3. **自車速度解耦頭 `ego_speed [1, 2]`**：嚴格掛載於 `h_now`（`d(ego_speed)/d(depth_cue) == 0`，強迫 `h_now` 解耦車速），輸出 `[ego_speed_norm ∈ (0,1), closing_rate_C ∈ (-1,1)]`，自監督目標 `ego_speed_gt = tanh(v_eff/18)` 於真實 GTA 6 駕駛影片（`20261223_204033`）達 `Corr = 0.967`（怠速 `p50=0.007` vs 城市 `0.511` vs 高速 `0.69–0.75`），直接提供 Swift HUD 與熱插拔 JS FSM 即時車速計 `obs.egoSpeed`。
  4. **確定性全正例 Val ＋ 無門檻按鍵指標 ＋ 無偏溫度校準（`#258 / #262`）**：每 Epoch 驗證固定納入 **100% Val 碰撞 (`53/53`)** 與 **100% Val 按鍵 (`267/267`)** 正例並改以 **`val_btn_prauc`**、**`val_btn_top1_active`**、**`val_btn_cossim_active`** 取代 `BtnF1 @ 0.5`；訓練後溫度校準 `fit_temperature_1d` 改用獨立均勻抽樣 `dl_va_cal` 避免 `3.4×` 正例過採樣造成機率偏移。

### 8.1 V3.2-proto Ep 01–03 關鍵消融發現與 Option A 熱切換至 **V3.2-MH**（`2026-12-24 23:03–23:10 UTC+8`, `#271–#273`）
- **V3.2-proto Ep 01–03 實證發現（`16:1` 視覺淹沒物理深度效應）**：
  - `Ep 01`（視覺尚未背誦訓練集撞車外觀前）直接靠 `depth_cue` 於 **100% 未見 Val 全 53 幀實撞** 飆出 **`AUC_hard = 0.833` / `AUC_soft = 0.802` / `T2p50 = 0.599`**（`score = 9.538`，遠超 V3.1 的 `0.361 / 0.327`）！
  - 但 `Ep 02–03` 隨 `512D` 視覺特徵（`h_now + ctx_risk`）壓過僅 `32D` 之 `depth_cue`（**`16:1` 維度比**），`AUC_hard / T2p50` 回落至 `0.572 / 0.255`（同時 `PredPSNR 26.67 dB / Mov 25.58 dB`、`BtnAP 0.729`、`MemErr 5.5°`、`TriLeak 0.00%` 均創歷史新高）。
- **用戶核准 Option A 零重開機熱切換至 `V3.2-MH`（完整保留 `v32_proto_ep01_04_backup/` 消融證據）**：
  1. **訓練期限定多視距未來預測（`+1f / +5f / +10f`, `0.00 ms` 額外推論 ANE）**：新增 `predict_future_z(h_now, z_now, nav_hint, a_exec, dt_next)`，推論期 CoreML 維持完全相同的 `11` 個輸出與 `~1.83 ms` 延遲；訓練期以 `L_dyn_mh = L(+1f) + 0.55·L(+5f) + 0.40·L(+10f)` 同時監督短／中／長視距動力學，並追蹤 `val_psnr_1f/5f/10f`（`gain1/5/10 vs Copy-Last`）。
  2. **`depth_cue → risk_logit` 直接殘差跳接 ＋ `64D` 視覺瓶頸**：將 `512D` 視覺特徵壓縮為 `vis_risk_bottleneck: Linear(512, 64) → LN → SiLU → Dropout(0.45)`（視覺：深度比由 **`16:1 → 2:1`**，`wd=5e-2`），並以 `risk_05s_logit = head_risk(hr) + head_risk_depth_skip(depth_emb)`（`Linear(32, 1)`, 溫和 `wd=1e-3`）建立不可被視覺記憶淹沒的物理深度通道。
- **V3.2 完整三代消融與即時日誌見**：[GTA6_V32_DepthRisk_Speed_Ablation_Report.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V32_DepthRisk_Speed_Ablation_Report.md)。

### 8.2 V3.2-MH Ep 01–06 誠實提前停訓發現與 **V3.3（Flow-Warp ＋ 17D 純物理風險頭）** 重啟決策（`2026-12-25 00:28 UTC+8`, `#280–#283`）
- **兩大關鍵實證發現（V3.2-MH Ep 01–06 提前停訓保留 Ep 04 `score=9.482`, `BtnAP=0.797`, `ActMAE=0.0738`, `AUC_soft=0.805`, `TriLeak=0.00%` 並立即關停 VM 節省成本）**：
  1. **長視距 MSE 模糊悖論（MSE Blur Paradox, `#280`）**：在 `v32_mh_horizon_1_5_10_live_preview.jpg` 像素核驗中，雖然 `+10f` 原始 PSNR 看似擊敗 `Copy-Last`（Row #8 `12.53 vs 11.37 dB`、Row #1 `13.12 vs 12.10 dB`），但單純降低變異數之 `Dumb-Blur(x_t)` 卻高達 `12.63 / 13.46 dB`、`Flat-Mean` 高達 `13.97 / 14.78 dB`——證明無幾何扭曲之純 MSE 多視距預測可藉模糊通膨假勝。
  2. **Ep 05 課程倍增 `hard_edge` 致風險過擬合根因（`#281–#282`）**：全量 `101K` Train 僅含 **`414` 幀（`~15` 支）Tier-2 撞車片段**；Ep 05 起將 `hard_edge` 倍增至 `30–35%` 搭配 `tier2_risk_w=10.0`，迫使視覺分支對任何不符 15 支訓練撞車外觀的未見場景輸出強烈負值 Logit（`~ -4.2`），導致 Ep 04→06 出現 `T2p50 0.194→0.015`、`AUC_hard 0.599→0.393`、`RiskBCE 0.425→0.502`、`ActMAE 0.0738→0.0846` 全面滑落。
- **用戶核准乾淨重啟為 `V3.3`（`WorldModelV33_FlowWarp_PhysRisk`, `models_v33.py` + `gcp_v33_step2_world_model.py`，嚴格隔離 V3.0/V3.1/V3.2）**：
  1. **顯式光流扭曲動力學（Explicit Optical Flow-Warp, `+1f / +5f / +10f`）**：預測 2D 反向光流場 `flow_2d [B, 2, 18, 32]` 並透過 CoreML 原生 `F.grid_sample(z_now, base_grid + flow_2d)` 執行幾何位移／縮放（輕量殘差 `0.35 * res_conv` 僅補遮擋區）；以 OpenCV `DISOpticalFlow` 抽取真實反向光流 `dis_flow_gt_v33` 監督 `SmoothL1 + TV` 與銳利光度扭曲損失（`L1 + MSGrad`，徹底杜絕 `+10f` MSE 模糊作弊！）；新增不可作弊指標 `val_flow_epe_1f/5f/10f`、`val_flow_cos_1f/5f/10f`、`val_warp_ssim_1f/5f`（同時對照 `Copy-Last` 與 `Dumb-Blur`）及 `val_accel_corr`（加速度／慣性相關）。部署端僅輸出 `+1f`（12 輸出、`<2.0 ms` ANE，`+5f/+10f` 純訓練期 `0.00 ms`）。
  2. **純物理鎖定 17D 風險頭（ZERO 高維視覺分支，數學上杜絕記憶 15 支撞車外觀！）**：僅輸入 **`17` 維物理純量** = `depth_cue [6]` ＋ `ego_speed [2]` ＋ **`flow_div_3band [3]`**（上引擎蓋左/中/右光流徑向散度 $\partial u/\partial x + \partial v/\partial y$，顯式幾何逼近膨脹率！）＋ `a_last [6]`，經極簡物理 MLP（`17 → 48 → 24 → 1`）；並**移除 Ep 5 `hard_edge` 倍增尖峰**（全週期維持平緩 `5/32`、`--tier2-risk-w 4.0`），兼顧 `ActMAE < 0.070` 與未見 `ep=48` 全 14 Epoch 穩定高 `AUC_hard / T2p50`。
