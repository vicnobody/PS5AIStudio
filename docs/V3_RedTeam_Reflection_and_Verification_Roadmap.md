# GTA 6 V3 World Model — 深度反思檢討、紅隊審計與下一步測試驗證路線圖

> **最後更新時間**：`2026-12-24 03:03 UTC+8`（台北時間｜**V3 全階段（Stage 1 / 2 / 3 ＋ 4 支 MP4 ＋ 完訓 M4 Pure-ANE CoreML FP16 基準）紅隊審計定稿版**；全篇零 `TBD`、零捏造、100% 原始碼與實測 JSON 佐證！）  
> **審計角色**：Adversarial Critic / Failure Post-Mortem Lead / Next-Gen Verification Architect (`@v3-red-team`)  
> **最高準則**：**零美化、零幻覺、100% 原始碼＋實測 JSON＋逐張肉眼圖證據鏈**

---

## 0. 執行摘要（無糖衣直話直說）

1. **過去 2.5 小時實機馬拉松（`203,670` 幀 / `2.75 GB`）的硬事實**：雖然 Apple M4 Pure-ANE 延遲連續 2.5 小時穩跑 **`12.63–12.70 ms p50`（0% GPU、零熱降頻）**，但從任務產出與資料價值來看，這是一次**嚴重的系統級監控失靈**：
   - 連續 3 輪 51 段實測，**成功在馬路上長距離高速巡航的次數 = `0` 次**（Run 1 `82.32%` 被錯誤規則綁架、Ep 29 未接電發動原地踩油門 `90.1s` 被警察拉下車；Run 2A 卡運河游泳還一度被 JSON 假陽性騙成 `in_vehicle=25.33%`；Run 2B 卡夜港遊艇誤判 `menu=16.89%`）。
   - 更致命的是，唯一錄下的 `live_hud.mp4` 把頂/底黑條、綠色 YOLO 框與粉紅軌跡線**直接燒進畫面且無 `raw.mp4`**，導致 **`203,670` 幀全數報廢**，無法直接回饋訓練 `VisionV3` 與 `30 dB` Decoder。
2. **Phase A 原始碼與預覽圖紅隊審計（於 GCP 訓練中直接抓出的 6 個硬技術風險）**：
   - 🔴 **P0 — `cam_pose` 自動標註器符號反轉 Bug**（[`gcp_v3_step0_incremental_teachers.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step0_incremental_teachers.py#L64-L114)）：已在實拍圖 [`v3_stage1_warm_ep02.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage1_warm_ep02.jpg) Row 7 抓包——**垂直正下方俯拍黑色皮卡的鏡頭，竟被標成 `GT pitch=+0.95, TD=0`（仰望天空！）**；同時暫停選單、樹葉遮擋、水下游泳被標成 `TD=1`（[`v3_val50_cat4_campose.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_val50_cat4_campose.jpg) Rows 3/4/5/7）。
   - 🔴 **P0 — `32-Slot EgoMemory` 存在評測捷徑（`slot[15]` 因果旗標過度依賴）＋ 開環偏航漂移**（[`gcp_v3_step2_world_model.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step2_world_model.py#L390-L424)）：註：`slot[15]`（`s2_target_class_match`）雖可於實機由 CPU 因果計算（非未來資料洩漏），但因訓練與評測全程開啟且 `mem_bearing_gt` 直接取自該槽位 `slot[6:8]`，Stage 3 Proof 2 的低角度誤差僅證明「Cross-Attn 學會路由複製 `slot[15]==1` 的 `slot[6:8]`」，**尚未證明 `z_wm[:, 0:16]` 跨視角外觀辨識、無里程計抗偏航漂移，或 `ctx_mem` 真能驅動 `RX/LX` 轉頭找車**。
   - 🟠 **P1 — 97K Cityscapes vs 28K ADE20K 語義教師衝突（Water 假陰性毒化）**（[`gcp_v3_step0_incremental_teachers.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step0_incremental_teachers.py#L249-L302)）：舊 97K 幀沿用零水體類別的 Cityscapes 標籤，任何舊畫面中的水面皆被當成「非水」懲罰模型，直接壓低 `Water IoU`（Warm Ep02 僅 `0.3576`）。
   - 🟠 **P1 — `5.46M ConvNeXt-Femto` 深度容量瓶頸 vs 閒置 `+2.33 ms` M4 ANE 預算**（[`v3_m4_pure_ane_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/coreml_v3_bench/v3_m4_pure_ane_benchmark.json)）：實測 M4 Pure-ANE 僅耗時 **`4.671 ms p50`**（距 `7.00 ms` 紅線還剩 **`+2.33 ms`**），但單一 `5.46M` 骨幹同時背負 NO-SKIP `31.41 dB` RGB 紋理與 5-Scale 3D Depth，造成 Warm Ep02 `3D Depth` 僅 `25.27 dB`（近景與夜路邊緣糊化）。
   - 🟠 **P1 — Counterfactual Margin Loss 可能被「動作噪音／模糊」鑽漏洞，且 8-Step AR Rollout 凍結了 `nav_hint` 與 `obj_mem_slots`**（[`gcp_v3_step2_world_model.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step2_world_model.py#L878-L886)、[`gcp_v3_step3_eval_proofs.py`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step3_eval_proofs.py#L422-L442)）：Phase B 必須嚴查 `Pred PSNR > Copy PSNR` 淨增益與**光流方向性檢驗**（左轉畫面像素應往右移，而非對稱模糊）。
   - 🟡 **P2 — CoreML FP16 `act_cont` 誤差偏高警告**：[`v3_m4_pure_ane_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/coreml_v3_bench/v3_m4_pure_ane_benchmark.json) 顯示未訓練權重的 `act_cont` FP16 parity MAE 為 `0.02494`（較 `z_wm` 的 `0.00067` 高出 37×），Phase B 匯出完訓權重時必須鎖死 parity 門檻（`< 0.005`）。

---

## 1. 兩小時實機馬拉松失靈深度事後檢討（Failure Post-Mortem）

> 證據來源：[`V2_2_實機馬拉松證據報告與規則修復對照.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V2_2_實機馬拉松證據報告與規則修復對照.md)、[`V2_2_兩小時實機馬拉松監控與問題搜集.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/V2_2_兩小時實機馬拉松監控與問題搜集.md)、[`Local_App_Fixes_Handoff_For_Coding_AI.md`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/Local_App_Fixes_Handoff_For_Coding_AI.md)。

### 1.1 失效模式量化總表

| 失效事件 | 實測證據與影響量級 | 表面原因 | 深層系統根因（為什麼沒自我中止？） |
|---|---|---|---|
| **乾燥牆角 `IN_WATER_SWIM` 劫持** | Run 1 佔 **`38.30%`（`58,404` 幀）**；Act 1 Ep 1–6 佔 **`88.0%`**，整整 15 分鐘頂在 `Shade Shack` 白牆 | `GameState-13` 零樣本冷門頭未校準，且 FSM 賦予 `IN_WATER_SWIM` 最高優先權 | **缺乏雙重物理感測器門檻**（未驗證 `water_frac`）＋ **缺乏單一規則劫持率熔斷器**（連續 1 段 >50% 即應停機，絕不跑完 39 段） |
| **暗處停車場 `CUTSCENE_HOLD` 誤凍** | Run 1 佔 **`16.58%`（`25,284` 幀）**；Act 3/4 連卡多段全按鍵歸零 | 訓練集過場樣本稀少，暗畫面直接誤觸 `is_cutscene` | **缺乏 60 秒零位移 Kill-Switch**（角色一動不動數分鐘，監控只看 `FPS=56 / ANE=12.6ms` 判定「系統健康」） |
| **未接電發動車內乾踩油門被捕** | Run 1 Ep 29 坐進銀色休旅車 **`90.1 秒`**，車窗亮白色 `(R)` 接電圓環卻狂踩 `R2` 直到被警察拉下車 | `QTE-4` 缺 `(R)` 樣本，規則引擎沒偵測「在車內＋給油門＋車速為 0」 | **缺乏車內零速度接電看門狗（Hotwire Watchdog）**：`in_vehicle && R2>0.4 && speed≈0` 超過 `8s` 仍無告警或自救 |
| **車門長按進度圈脈衝拉門失敗** | Run 1 Ep 25–27 佔 **`43.8%`（`11,356` 幀）**，原地反覆拉門 8 分鐘 | `ENTER_CAR_TRIANGLE` 間歇點按 `△`＋推 `LY`，進度圈到 25% 就歸零 | **缺乏 QTE 狀態進展驗證**（同一個 `QTE:door_prompt` 觸發超過 20 秒無狀態切換卻未切入長按/退出） |
| **JSON 假陽性誤導（Run 2A 運河）** | JSON 顯示 `in_vehicle=25.33%`，肉眼看圖踢爆其實是俯拍運河游泳 | `SegFormer` 缺水體類導致 `waterFrac=0`，且俯拍水面誤判 `in_vehicle` | **監控腳本僅信任神經輸出 JSON**，未做視覺抽檢比對或 `lowerCenterVehFrac` 幾何交叉驗證 |
| **唯一 MP4 燒死 HUD 導致資料報廢** | **`203,670` 幀 / `2.75 GB`** 全部只有燒錄黑條＋綠框＋粉紅線的 `live_hud.mp4`，沒有 `raw.mp4` | 錄影管線只存除錯疊圖輸出，未做雙軌錄影與錄前格式驗證 | **缺乏資料完整性起飛前閘門（Pre-Flight Data Integrity Gate）**：開跑 60 秒內未檢查 `raw.mp4` 存在性、`moov` atom 與邊緣無 HUD 像素特徵 |

### 1.2 核心教訓：「存活監控（Liveness）」不等於「進展與品質監控（Progress & Integrity）」
過去兩小時馬拉松守護腳本（`marathon.log`）只檢查四件事：`connected=true`、`FPS ~56`、`ANE ~12.6 ms`、`disk > 90 GB`。在這種監控設計下，**「AI 穩定地以 56 FPS 頂牆 2 小時並產出 2.75 GB 無法訓練的髒影片」會被系統判定為 100% 綠燈健康**。未來絕不允許在沒有硬不變量熔斷器（Hard Invariant Kill-Switches）的情況下啟動任何超過 5 分鐘的實機長跑！

---

## 2. V3 當前架構與訓練管線硬技術風險審計（Phase A 原始碼實證）

### 2.1 🔴 風險 1：`cam_pose` 自動標註器符號反轉與非 3D 畫面汙染
- **代碼位置**：[`gcp_v3_step0_incremental_teachers.py:L64-L114`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step0_incremental_teachers.py#L64-L114)
- **視覺鐵證**：
  - [`v3_stage1_warm_ep02.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage1_warm_ep02.jpg) **Row 7**：垂直俯拍黑色皮卡車頂，卻被標為 **`GT pitch=+0.95, TD=0`**（仰望天空！），模型跟著學歪輸出 `P=+0.56, TD=0.01`。
  - [`v3_val50_cat4_campose.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_val50_cat4_campose.jpg) **Row 3 (`ep=78 #68345`)**：暫停選單畫面被標為 `P=-1.00, TD=1`（且 Depth PSNR 僅 `6.66 dB`）；**Rows 4–5**：樹叢遮擋鏡頭被標為 `TD=1`（Depth `10.01 dB`）；**Row 7 (`ep=5005 #107319`)**：水下平拍游泳被標為 `TD=1`（Depth `9.50 dB`）。
- **根因機制**：當俯拍畫面下方出現較近物體（車頂、人物），`depth_contrast = bot_d - top_d >= 0.22`，跳過 `elif sky_top25 < 0.04 and depth_contrast < 0.22:` 進入 `else:`；此時因畫面完全無天空（`len(sky_idx) == 0`），程式改用垂直深度最大梯度位置 `argmax(|diff(row_med)|)` 當作 `horizon_y`——剛好落在車底邊緣 `y ≈ 0.90`，代入 `(0.90 - 0.42) * 2.0` 直接反轉成 **`+0.95`（極端仰天）**！
- **連帶風險**：Stage 3 Proof 3 的 `campose_pitch_mae` 與 `campose_topdown_f1` 是拿這個含噪啟發式標籤當 GT，若沒人工抽檢修正，高分可能只是「忠實擬合錯誤標籤」。

### 2.2 🔴 風險 2：32-Slot EgoMemory 的 `slot[15]` 表徵／評測捷徑 ＋ 無里程計開環偏航漂移
- **代碼位置**：[`gcp_v3_step2_world_model.py:L228-L253, L390-L424`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step2_world_model.py#L390-L424)、[`gcp_v3_step3_eval_proofs.py:L536-L541`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step3_eval_proofs.py#L536-L541)
- **審計拆解（經 `@v3-red-team` × `@v3-wm-author` × `@v3-qa-verifier` 三方確認）**：
  1. **表徵與評測捷徑（Shortcut，非未來洩漏）**：`slot[15]`（`s2_target_class_match`）在實機確實由 CPU 依當前 S2 目標類別因果計算（符合 Contract §3.1）；但因 Stage 2 訓練與 Proof 2 評測全程提供 `slot[15]` 且 `mem_bearing_gt` 直接取自 `slot[6:8]`，高分只驗證了 Cross-Attention 會「按 `slot[15]==1` 查表複製 `slot[6:8]`」，既未鍛鍊 `z_wm[:, 0:16]` Matryoshka 外觀匹配，也未驗證 `WorldModelV3` 會依 `ctx_mem` 輸出轉向目標的 `RX/LX`！**V3.1 修正共識**：Stage 2 對 `slot[15]` 施加 `50–60%` 隨機 Dropout，並新增**記憶反事實轉向測試**（固定 `z_seq`、只翻轉記憶車方位左右符號，驗證 `act_cont.RX` 跟著反轉）。
  2. **開環物理漂移（Open-Loop Yaw Drift）**：所有槽位的方位角更新僅靠固定常數 `YAW_RATE_RAD = 110 deg/s` 積分 `RX`（`az_now = az_j - dpsi`），完全忽略：(a) GTA 步行／開車／開船右搖桿角速度各異；(b) 開車轉彎時遊戲內建**鏡頭自動回正**（`RX = 0` 但鏡頭大角度轉動）；(c) 角色或車輛平移造成的視差（Parallax）。實機 5–8 秒內角度漂移可輕易達到 **20°–45°**！**V3.1 修正共識**：Swift 執行期與 Stage 2 同步融合遠景／天空水平光流中位數 `median_vx` 補償偏航角。

### 2.3 🟠 風險 3：97K Cityscapes vs 28K ADE20K 語義教師衝突（Water 假陰性毒化）
- **代碼位置**：[`gcp_v3_step0_incremental_teachers.py:L249-L302`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/gcp_v3_step0_incremental_teachers.py#L249-L302)
- **問題本質**：為了省時，Stage 0 僅對新增的 `28,367` 幀跑了 ADE20K SegFormer-B2（具 Class 6 `Water`），而舊 `97,036` 幀直接沿用 Cityscapes SegFormer 標籤（**Class 6 `Water` 全為 0**）。當 `VisionV3` 在舊 97K 幀裡看到海邊、運河或泳池時，Cross-Entropy Loss 會**主動懲罰模型預測水體**；同時兩套教師對 `Road/Sidewalk/Vegetation/Wall` 的定義也有邊界偏移。這直接解釋為何 Warm Ep02 `Water IoU` 僅 `0.3576`，且 [`v3_stage1_warm_ep02.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_stage1_warm_ep02.jpg) Row 1 夜間乾路上竟出現青色水塊誤報。

### 2.4 🟠 風險 4：`5.46M ConvNeXt-Femto` 深度天花板 vs 閒置 `+2.33 ms` M4 ANE 算力
- **硬數據實證**：
  - 初期未訓練基準（[`v3_m4_pure_ane_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/coreml_v3_bench/v3_m4_pure_ane_benchmark.json)）為 `4.671 ms p50`（`+2.33 ms` 餘裕）；**完訓雙模型實測**（[`v3_trained_coreml_m4_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/coreml_v3/v3_trained_coreml_m4_benchmark.json)）為 `VisionV3 3.376 ms` ＋ `WorldModelV3 2.069 ms` ＝ **`5.445 ms p50`（`183.7 FPS`，`0% GPU`）**，距離 `7.00 ms` 紅線仍保底剩餘 **`+1.555 ms`（+22% 實測餘裕）**！
  - 相對地，Stage 1A Warm Ep02 的 NO-SKIP `Dec(z_wm)` 已衝上 `31.41 dB`，但 **`3D Depth` 僅 `25.27 dB`（`All Depth = 23.95 dB`）**，首輪 Val-50（Ep 02）總平均 Depth 更僅 `19.58 dB`。
- **物理瓶頸分析**：把 `30+ dB` 像素級無 Skip 重建塞進 `z_wm [64, 18, 32]`，迫使 `ConvNeXt-Femto`（5.46M）的 `s2/s3/s4` 通道大量儲存高頻局部紋理與色彩，壓縮了大尺度 3D 幾何深度表徵容量。在 V3.1 中，利用剩餘 `+2.33 ms` ANE 預算升級骨幹至 **`ConvNeXt-Pico`（~9M）或 `ConvNeXt-Nano`（~15M）**，或加寬 `ConvNeXt5ScaleDepthNeck` 並對 `z_wm` 與 Depth 採用更早分叉的雙流頸部，是最直接且高 ROI 的深度突破口。

### 2.5 🟠 風險 5：開環 vs 閉環協變數偏移（Covariate Shift）與反事實動力學作弊檢驗
- **開環評測盲區**：Stage 2 訓練視窗僅 `0.5s`（8 幀）且驗證時餵入人類專家歷史 `z_seq / a_hist`，即使離線 `act_cont` 誤差極低，實機閉環只要偏離車道 30 公分進入牆角／護欄／碼頭 OOD 狀態，誤差就會指數累積（DAgger Covariate Shift），且 `0.5s` 視窗天生無法偵測 15 秒未點火停滯或 60 秒原地打轉。
- **反事實動力學漏洞**：`gcp_v3_step2_world_model.py:L878-L886` 顯式加入了 `l_cf_margin`（要求 `err_cf > err_gt + 0.03`）與 `l_cf_sep`（要求 `|z_gt - z_cf| >= 0.025`）。紅隊警告：**模型可能透過對反事實動作輸出「模糊／噪點擾動」來騙取高 `cf_win_rate` 與非零 `|L - R|`，而沒有真正把畫面像素往物理正確方向平移！**
- **8-Step AR Rollout 簡化**：`gcp_v3_step3_eval_proofs.py:L422-L442` 滾動 8 步時，只更新了 `z_seq / a_hist / dt_seq`，但 `nav_hint` 與 `obj_mem_slots` 全程凍結在 `t=0`，因此長步數滾動測試不反映真實閉環記憶與鏡頭姿態演化。

### 2.6 🟡 風險 6：CoreML FP16 `act_cont` 數值漂移根因與 Phase B 硬門檻
- [`v3_m4_pure_ane_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/coreml_v3_bench/v3_m4_pure_ane_benchmark.json) 顯示：`z_wm` FP16 MAE 僅 `0.00067`、`mem_target_bearing` 僅 `0.00045`，但 **`act_cont` 高達 `0.02494`**（37× 偏高）。
- **三方定位根因**：`UnitDiskStickHeadFP16` 透過 `l_dir / sqrt(l_dir^2 + 1e-3)` 做極座標歸一化；在未訓練隨機權重下 `l_dir ≈ (0, 0)` 逼近 `eps=1e-3` 奇點，微小的 FP16 捨入會放大單位向量方向角誤差。
- **Phase B QA 硬門檻（`@v3-qa-verifier` 已鎖定）**：完訓匯出真實 `world_model_v3_best.pt` 時，必須在 **32 筆真實 Unseen Val 樣本**上驗證全部部署輸出頭（`z_wm / depth / cam_pose / act_cont / btn_prob_cal / risk_prob_cal / z_next_pred / mem_target_bearing`）FP16 Parity MAE **`< 0.005`**；若極座標歸一化仍偏高則將該 12-op 歸一化層固定為 FP32。

### 2.7 三方紅藍對抗技術共識紀錄（`#131–#134` · `2026-12-24 00:12 UTC+8`）
- **`@v3-red-team` × `@v3-wm-author` × `@v3-qa-verifier` 一致鎖定**：
  1. **`cam_pose` V3.1 乾淨公式**：僅對 `3D_outdoor_valid = (menu==0 & map==0 & loading==0 & water==0)` 且非樹叢/牆面遮擋（`wall+veg <= 0.55`）監督；當 `sky_top50 < 0.30` 禁止 `pitch_norm > 0`（`sky_top25 < 0.04` 時強制 `horizon_y <= 0.25`），徹底消滅 `argmax(|grad|)` 仰天反轉蟲；V3 Phase B 採**逐幀肉眼審計** `v3_campose_and_entry_proof.mp4` 取代單看啟發式 F1。
  2. **Phase B 反事實非作弊驗證**：`@v3-qa-verifier` 將於 Proof 1 執行 Farneback 水平光流檢驗（確認 `mean(flow_x(I_t → Dec(z_L)))` 與 `Dec(z_R)` 極性相反），與 `psnr_gain_over_copy > +0.5 dB` 並列 PASS 門檻。
  3. **97K ADE20K 統一補跑**：僅對舊 97K 幀補跑 ADE20K SegFormer-B2（約 `13–15 分鐘` L4，免重跑 Depth/YOLO/CLIP）即可在 V3.1 根治 Water 假陰性毒化。
  4. **K1–K5 熔斷器與 L1 歷史重播 CI**：三方一致認定 `0.5s` 神經視窗無法取代 8s 未接電／25s 脫水／60s 零位移／T+15s Raw-vs-HUD 決定性硬不變量，為下一輪實機測試前 P0 必做項。

---

## 3. 絕不再浪費 2 小時：自動化自我驗證測試框架規格（Self-Verifying Test Harness）

任何模型（V2.2 Fix v3、V3、V3.1）上實機前，必須依序通過 **L0 → L1 → L2 → L3 四級閘門**；任一級未達紅線即**自動中止（Exit Non-Zero）**並輸出失敗影格證據，嚴禁盲跑長馬拉松！

### 3.1 L0 — 離線數值與契約防呆 CI（< 30 秒，全自動 Python/Swift）
1. **FP16 CoreML Parity Gate**：真實完訓權重下，`max_mae(z_wm, cam_pose, act_cont, z_next_pred, mem_target_bearing) < 0.005`；M4 `CPU_AND_NE` 250-iter `p50 <= 7.00 ms` 且 `Metal GPU == 0%`。
2. **反事實物理方向性單測（Directional Optical-Flow Test）**：對 100 張 Unseen Val 駕駛幀施加 `CF_LEFT` vs `CF_RIGHT`，用 Farneback 光流檢查 `Dec(z_next(LEFT)) - Dec(z_next(RIGHT))` 的水平位移符號是否與物理左/右轉一致（方向正確率須 `>= 75%`，杜絕模糊作弊！）。
3. **32-Slot 無 Oracle 壓力測試（Zero-`slot[15]` / Visual-Match Ablation）**：在 V3.1 把 `slot[15]` 拿掉（或以 50% 機率遮蔽），驗證 `z_wm[:, 0:16]` 與 `intent_vec` 真能靠視覺描述子檢索目標，並加入「對調 `obj_mem_slots` 左右方位角 → 檢查 `act_cont.RX` 是否跟著反轉」的反事實記憶轉向測試！

### 3.2 L1 — 歷史黃金失敗重播回歸測試（< 2 分鐘，離線 Replay Suite）
建立永久回歸套件 `tests/replay_golden_failures/`，直接抽取過去實機慘案的關鍵片段重播（不需開 PS5）：
- **Case A（Run 1 Ep 1–6 乾燥白牆）**：斷言 `IN_WATER_SWIM` 觸發率 `== 0%`。
- **Case B（Run 1 Ep 14–20 暗處停車場）**：斷言 `CUTSCENE_HOLD` 觸發率 `== 0%`。
- **Case C（Run 1 Ep 29 未接電 SUV）**：斷言 `HotwireWatchdog` 在 `<= 8.0s` 內觸發自救／告警，絕不乾踩油門 `90.1s`。
- **Case D（Run 2A 運河俯拍游泳）**：斷言 `in_vehicle` 誤報率 `== 0%`，且 `water_frac >= 0.20`。
- **Case E（Run 2B 夜港遊艇）**：斷言 `MENU_NEEDS_VLM` 誤報率 `== 0%`，且 `isTopDown45` 正確亮燈。

### 3.3 L2 — 實機起飛前 60 秒 Pre-Flight Gate + 5 大硬不變量熔斷器（Swift Runtime + Runner）
在實機測試啟動後，守護程序強制執行以下 **5 條不可繞過的 Kill-Switch**：

| # | 硬不變量（Hard Invariant） | 判定條件（純 CPU `< 0.1 ms`） | 自動處置 |
|---|---|---|---|
| **K1** | **Raw-vs-HUD 錄影完整性檢查**（T+15s 起飛檢查） | `raw.mp4` 檔案存在、支援 fMP4 分段寫入（防斷電壞 `moov`），且抽樣第 10 幀頂/底 24px **無純黑遙測條、無純綠 `(0,255,0)` YOLO 框特徵** | 任一項失敗 → **T+15s 立刻 ABORT**，禁止繼續浪費實機時間 |
| **K2** | **60 秒零淨位移熔斷器**（Zero-Displacement Kill-Switch） | 連續 `60s` 內非暫停/過場，但小地圖玩家位移＋光流淨位移＋`z_pool` 累積變化均低於門檻（或反覆命中 `LATENT_CYCLE_LOOP`） | 自動終止本段、擷取 6 格診斷圖與 10 秒片段並發高優先警報 |
| **K3** | **車內零速度接電看門狗**（In-Vehicle Hotwire Watchdog） | `in_vehicle == true && R2 > 0.40 && visual_speed < 0.02` 連續 `>= 8.0s`（排除碰撞頂牆） | 立即觸發 `(R)` 接電／手煞車檢查或 `STUCK_REVERSE`；若 `20s` 仍無速度則強制下車／中止該段 |
| **K4** | **水域脫困進展超時**（Water-Exit Progress Timeout） | `IN_WATER_SWIM` 連續執行 `> 25s` 且 `water_frac` 未顯著下降（`< -5%`） | 立刻中止盲游、切由 S2 VLM 視覺規劃上岸方向；超過 `45s` 自動終止測試段 |
| **K5** | **單一規則劫持熔斷器**（FSM Hijack Circuit Breaker） | 任意 3 分鐘分段內，單一 FSM 規則佔比 `> 50%` 或神經主控率 `S0 NONE < 20%` | **立即停止後續排程**（絕不跑完 40 段！），強制人工／AI 先修完再測 |

### 3.4 L3 — 分級實機驗證階梯（5m → 15m → 60m）
- **Tier 1（5 分鐘陸地大馬路 Smoke Test）**：從乾淨陸地馬路存檔點開始，必須同時通過 K1–K5、成功上車發動並完成 `>= 60 秒` 連續無碰撞馬路巡航，**才准進入 Tier 2**。
- **Tier 2（15 分鐘綜合壓力測試）**：故意測試俯瞰 45° 回正、視野外車輛回頭尋找、急煞避障與零誤按 `△` 跳車。
- **Tier 3（60 分鐘馬拉松＋自動 DAgger 資料採集）**：僅在 Tier 1 & Tier 2 100% PASS 後開放，且全程掛載 K1–K5 熔斷器與雙軌 `raw.mp4 + live_hud.mp4`。

---

## 4. Phase B — V3 Stage 1 / 2 / 3 真實完訓結果獨立紅隊審計（全階段真實數據＋4 支 MP4 逐幀核驗）

> [!WARNING]
> **零幻覺鎖定（Pre-Registered Thresholds）**：以下所有 PASS / FAIL 門檻皆於訓練完成前事先鎖定，絕不事後移動龍門！Stage 1 (`vision_v3_best.pt`) 與 Stage 2/3 (`world_model_v3_best.pt`, Best Ep 09) 已依據真實落盤之 [`stage1_history.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/stage1_history.json)、[`v3_val50_summary.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/v3_val50_summary.json)、[`stage2_history.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/stage2_history.json)、[`v3_eval_summary.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/v3_eval_summary.json) 與全部 14 張視覺圖／4 支 H.264 MP4 逐幀審計完成。

### 4.1 預先鎖定的 V3 紅隊驗收門檻與實測判詞

| 審計維度 | 核心指標 | V2.2 基準 / 參考線 | V3 紅隊最低可用門檻（PASS 線） | V3 實測結果 | 紅隊判詞 |
|---|---|---:|---:|---:|---|
| **Stage 1 重建 (`NO-SKIP z_wm`)** | Val-50 / 2000-Val Mean & p10 PSNR | V2.2 依賴 `s1` skip | Mean `>= 30.0 dB`, p10 `>= 27.5 dB` | **Val-50: `33.59 dB` / p10 `30.30 dB` / min `27.50 dB`**；2000-Val: `32.41 / 29.34 dB` | ✅ **STRONG PASS**（零 skip 重大突破，50 幀肉眼極銳利） |
| **Stage 1 3D 深度** | Val-50 `δ<1.25` / `MAE` / 3D PSNR | V2.2: `82.68%` / `0.0481` | `δ<1.25 >= 80%` 且 `MAE <= 0.055`（不可較 V2.2 顯著倒退） | **Val-50: `62.89%` / `MAE 0.0879` / `21.13 dB`**；2000-Val: `3D 25.83 dB`（乾淨公路 `81–98%`，近景/遮擋/水下崩跌） | ❌ **FAIL**（直接驗證 `5.46M` 深度瓶頸＋需 V3.1 升級 `ConvNeXt-Pico`） |
| **Stage 1 水域分割** | Val Water IoU (2000-Val & Cat 3) | V2.2: `0.000`（全盲） | `>= 0.45` 且乾路假陽性 `< 2%` | **Val-50: `0.1201`**（Cat 3 `0.1252`）；**2000-Val: `0.2391`**（較 Warm Ep02 `0.3576` **退化 `-33%`!**） | ❌ **FAIL（顯著退化）**（直接驗證 97K Cityscapes `Water=0` 假陰性毒化！） |
| **Stage 1/3 CamPose** | Pitch MAE / TopDown F1（含 MP4 肉眼核驗） | V2.2: 無此頭 | 人工抽檢 TopDown 準確率 `>= 80%` | **Proof 3 `com_pos_2` (180f): `TD F1 = 0.000` / `Pitch MAE = 0.2322`**；影片證實 Stage 0 將整段俯拍誤標為 `GT=+0.67..+0.95`，導致 `VisionV3` 亦在 `00:00/00:06` 誤報 `SKY-UP`（僅 `00:02` 觸發 `TD=0.92`） | ❌ **FAIL（GT 標籤嚴重反轉汙染）**（必先修 Stage 0 標註器） |
| **Stage 2 像素動力學（1-Step 動態）** | 動態幀 `Pred PSNR` vs `Copy-Last`（3-Regime） | V2.2: 無像素還原驗證 | **`psnr_gain_over_copy > +0.5 dB`**（高動態幀顯著勝過複製上一幀！） | **Proof 1 (`N=800`): `23.46` vs `22.20 dB` (`+1.26 dB`)**；**Regime A: `+1.20 dB`**；**Regime B (純慣性): `+0.90 dB`**；**Val-50 全 5 類 `+0.86..+1.35 dB`**（但 8-Step AR 驟降至 `15.14 dB`、Regime C 靜止擋牆 `Pred 28.58 dB` 僅 `64.3% >=28dB`） | ✅ **1-Step 動態 PASS** / ⚠️ **多步 AR 糊化 & Regime C 過弱** |
| **Stage 2 反事實因果性** | `CF Win Rate` + `|L-R| RGB` + **光流方向性** | V2.2: 無反事實測試 | `CF Win >= 70%` **且 Farneback 方向正確率 `>= 75%`** | `CF Win = 99.75%`（Regime A `100.0%`）；均值光流極性正確（`flow_x_L=+0.1054` vs `R=-0.3262`；Reg A `+0.1493` vs `-0.2239`），但**單幀反號率僅 `29.1%`（Proof 1）/ `46.67%`（Reg A）**，且單步 `|L-R| RGB = 0.0149` 偏弱（步行 `RX` 轉頭明顯，開車 1-step `LX` 偏模糊） | ⚠️ **PARTIAL PASS（均向正確，單幀光流未達 75% 線）** |
| **Stage 2 32-Slot 記憶** | OOF Angular Err / Hit AUROC + **去 Oracle 檢驗** | V2.2: 無記憶池 | OOF Err `<= 15°`, Hit AUROC `>= 0.90`（**必須誠實揭露 `slot[15]` 限制！**） | **Mean `2.78°` / OOF `5.29°` (`N=246`)，Hit `AUROC=1.000 / F1=1.000`**（但屬 `slot[15]` 路由查表捷徑，尚未證實 `z_wm[:,0:16]` 視覺匹配與實機無漂移 `RX` 轉頭！） | ⚠️ **CONDITIONAL PASS（機制成立，實機恆存未證實）** |
| **Stage 2 安全、風險與姿態控制** | `tri_suppress` / `anti_climb` / `RY` / `RiskAUC` / `stuck` | V2.2: 實機常誤跳車 | `tri_ft <= 1.0%`, `sq_ft <= 2.0%`, `RY SignAcc >= 80%`, 可用 Risk/Stuck | **`tri_ft = 0.00%` (`0/83`), `sq_ft = 0.00%` (`0/800`), `RY SignAcc = 100.0%` (`MAE=0.184`)**；**但紅隊抓出三大隱憂**：① **`val_risk_auroc` 僅 `0.6659`**（Ep01→14 驗證 `risk loss` 從 `0.216` 嚴重過擬合至 `0.741`，需 `temp_risk=3.567` 壓溫）；② **Regime C 頂牆 `stuck_prob` 僅 `0.0544`**（5.4%，完全不可靠！）；③ `val_btn_f1=0.449` 且缺正樣本 `△` 上車召回率驗證 | ⚠️ **抑制/RY PASS** / ❌ **Risk過擬合 & Stuck 不可用** |
| **M4 Pure-ANE 部署** | 完訓 `VisionV3 + WorldModelV3` p50 & FP16 Parity | V2.2: `~5.1 ms` | `p50 <= 7.00 ms`, `0% GPU`, **`act_cont` FP16 MAE `< 0.005`** | **完訓實測（[`v3_trained_coreml_m4_benchmark.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/coreml_v3/v3_trained_coreml_m4_benchmark.json)）：`VisionV3 3.376 ms` + `WM_V3 2.069 ms` = `5.445 ms p50`（`183.7 FPS`, `4.693 ms min`, `6.136 ms mean`, 0% GPU，剩餘餘裕 `+1.555 ms`）**；32 筆真實 Val 樣本**全有界輸出頭 `< 0.005` MAE**（`act_cont = 0.00068`，較隨機初始化 `0.02494` 改善 36.7×；`z_wm=0.00419`, `depth=0.00168`, `z_next_pred=0.00141`, `mem_bearing=0.00121`） | ✅ **STRONG PASS**（實測穩守 `< 7.0 ms` 且 FP16 精度全過） |

### 4.2 Stage 1 Final (`vision_v3_best.pt`) 逐張肉眼紅隊稽核證據（`2026-12-24 01:08 UTC+8`）
完整檢查 5 張最終 Val-50 圖（[`val50_final/v3_val50_cat1_day.jpg`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/val50_final/v3_val50_cat1_day.jpg) ～ `cat5_obstacles.jpg`）後，我們得到一個**極度清晰、100% 證實 Phase A 預測的真實權衡（Real Tradeoff）**：
1. **最大突破 — NO-SKIP `Dec(z_wm)` 徹底成功**：Val-50 均值從 Ep02 `28.57 dB` 暴衝至 **`33.59 dB`**（`p10 = 30.30 dB`, `min = 27.50 dB`），全 5 大類皆超過 `31.9 dB`（水域 `35.17 dB`、夜駕 `33.81 dB`、極端視角 `33.83 dB`、公路 `33.19 dB`、近障 `31.96 dB`），車尾燈、路牌、人物帽T、碼頭欄杆完全不靠 `s1` skip 清晰還原。
2. **Depth `62.89% δ<1.25 / MAE 0.0879` 拆解（不美化，也不冤枉）**：
   - 在**乾淨開闊 3D 公路／街道幀**上，V3 Depth 其實表現相當不錯（例如 `cat1` `#77715/#94621/#125122` 達 `94%/97%/86% δ<1.25`、`30–35.5 dB`；`cat2` 夜間五張駕駛幀達 `81%–87%`；`cat5` `#94594/#103080/#108130` 達 `85%/84%/92%`）。
   - 但總體被兩股力量大幅拉低：(a) **硬選 50 幀混入非 3D 畫面與教師失效幀**（`cat1 #68287` 地圖、`cat2 #68238` 與 `cat4 #68345` 暫停選單 `9.6–19.9 dB`；`cat3 #107299/#107350` 與 `cat4 #107319` 水下游泳教師自身深度反轉 `5.7–11.7 dB / 9%–18%`；`cat4 #77523/#94548` 樹葉貼鏡 `11.8–15.7 dB`）；(b) **真實 `5.46M ConvNeXt-Femto` 容量天花板**——即使在有效近景 3D 幀（`cat1 #12321/#14771/#38483/#110975` 僅 `29%–52%`；`cat5 #12378/#14696/#60743` 僅 `17%–47%`），模型在近距離人物背影、擋風玻璃、近牆結構上嚴重喪失深度尺度，鐵證 `ConvNeXt-Femto` 同時扛 `33.59 dB` RGB 與 3D 深度已達極限，**V3.1 必須動用剩餘 `+2.33 ms` ANE 預算升級 `ConvNeXt-Pico` + 獨立 Depth Stem**！
3. **Water IoU 倒退（Ep02 `0.3576` → Final `0.2391`；Val-50 `0.2478` → `0.1201`）鐵證抓包**：
   - `cat3 #107299`（水下游泳）從 Ep02 `W=42.3%` 崩跌到 Final **`W=1.0%`**；`cat3 #107350` 從 `48.0%` 縮水至 **`20.7%`**；`cat4 #107319` 從 `62.9%` 崩跌至 **`9.2%`**；`cat2 #77867`（跨海大橋夜景，屬舊 97K 分割）更是 **`W=0.0%`**！
   - 雙重元兇一目了然：**① 97K Cityscapes 舊幀 `Water=0` 假陰性毒化**在 8 個 Warm-Start Epoch 持續洗掉 ADE20K 學到的水體特徵；**② Option A 超重權 `l_dep` (`70×MSE+85×Hard25%`)＋`l_rec` 壓制 `2.2×l_sem`**，且選模分數過度偏重 `Recon+Depth`，選到 Water 已退化的 Ep08！**V3.1 補跑 97K ADE20K SegFormer-B2（~13 分鐘 L4）即可一次根治！**
4. **CamPose 雜訊擬合實證**：`cat1 #7462`（垂直俯拍皮卡）仍標為 `P=+0.95 TD=0` 並被學成 `P=+0.56 TD=0.00`；`cat4 #68345`（暫停選單）與 `#77523/#94548`（樹葉）學成 `TD=0.91–1.00`，但乾淨俯拍巷道 `#108735/#108791` 正確拉出 `TD=1.00/0.64`，證實 `cam_pose_head` 架構本身沒問題，問題 100% 出在 Stage 0 啟發式標註器。

### 4.3 Stage 2 & Stage 3 (`world_model_v3_best.pt`, Ep 09) 逐幀 MP4 與 JSON 紅隊深層審計（`2026-12-24 03:01 UTC+8`）
逐一核驗 [`stage2_history.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/stage2_history.json)、[`v3_eval_summary.json`](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/v3_eval_summary.json) 以及全部 4 支 H.264 實測影片（[`v3_counterfactual_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_counterfactual_proof.mp4)、[`v3_3regime_dynamics_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_3regime_dynamics_proof.mp4)、[`v3_memory_compass_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_memory_compass_proof.mp4)、[`v3_campose_and_entry_proof.mp4`](file:///Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_previews/v3_campose_and_entry_proof.mp4)）後，揭露 5 項關鍵真相：

1. **反事實與動態預測：1-Step 真實勝過 Copy，但多步 AR 快速糊化且開車單步方向性偏弱**：
   - **真實亮點**：在嚴格濾除靜止幀後的 3 大 Regime 上，1-Step 預測全面勝過複製上一幀——**Regime A（主動輸入＋動態）`+1.202 dB`**（`23.426 vs 22.224`）、**Regime B（零輸入＋純慣性）`+0.900 dB`**（`23.928 vs 23.027`）、Proof 1（`N=800`）**`+1.260 dB`**、Proof 4 50 幀全 5 類皆正增益（`+0.86..+1.35 dB`，如 `cat1 #124961` 達 `+2.94 dB`）。在 `v3_counterfactual_proof.mp4` `00:06`（Scene 3 `t+8`）亦肉眼可見 `LEFT` 與 `RIGHT` 藍車／紅車確實朝相反方向水平分離（`|L-R| = 0.0574`）！
   - **紅隊保留與短板**：(a) **單幀光流反號率僅 `29.1%`（Proof 1）/ `46.67%`（Regime A）**，未達預先鎖定的 `>= 75%` 門檻——視覺對照證實，步行快轉鏡頭（`RX=±1.0`）方向偏移清晰，但開車單步（`0.04s`）微幅轉向（`LX`）的 `|L-R| RGB` 僅 `0.0149`（約 `3.8/255`），多呈現邊緣輕微模糊；(b) **8-Step 自回歸崩塌明顯**（`21.56 → 15.14 dB`，0.32 秒內掉 `-6.42 dB`），在 `v3_3regime_dynamics_proof.mp4` `00:00/00:06` 中 4 步滾動即嚴重霧化，暴露確定性 MSE/L1 Residual CNN 的「回歸均值模糊」上限。
2. **Regime C（主動輸入＋物理受阻靜止）揭穿神經 `stuck_logit` 不可用**：
   - 在 300 幀「踩油門或推搖桿但畫面完全靜止（`Copy = 52.15 dB`）」樣本中，V3 預測降至 `28.584 dB`（僅 `64.33% >= 28 dB`，如 Row 12 `ep=22` 掉至 `25.93 dB`），更致命的是 **`stuck_prob_mean` 僅 `0.0544`（5.4%！）**。這以 100% 硬數據證明：**絕不能寄望神經網路 `stuck_logit` 偵測頂牆或未接電發動，本地 Swift K2（60s 零位移）與 K3（8s 車內零速看門狗）不可妥協！**
3. **32-Slot 記憶池：`Hit AUROC = 1.000 / F1 = 1.000` 正是 `slot[15]` 路由捷徑的教科書特徵**：
   - `v3_memory_compass_proof.mp4` 視覺上極為精準（Mean `2.78°` / OOF `5.29°`），但零錯誤的 `AUROC=1.000 / F1=1.000` 證實 Cross-Attention 是靠 CPU 預寫的 `slot[15]` 做精準路由；實機仍面對無光流融合的 `RX*110°/s` 開環漂移，且尚未執行「反轉記憶方位角 → 驗證 `act_cont.RX` 跟著轉頭」之因果測試。
4. **`v3_campose_and_entry_proof.mp4` 實錄 Stage 0 標籤反轉如何拖垮 `VisionV3`（同時證實 `WorldModelV3` 仍學會 `RY` 回正）**：
   - 影片 `00:00` 與 `00:02` 鏡頭直拍地面石板，Stage 0 卻標為 `GT=+0.95 / +0.67 (TD=0)`（這導致整段 180 幀正樣本為 0、`campose_topdown_f1 = 0.000`！）。`VisionV3` 在 `00:02` 確實泛化觸發 `TD=0.92`，但受錯標汙染而在 `00:00/00:06` 誤報 `SKY-UP (+0.67 / +0.59)`；令人驚喜的是，在 `00:04/00:06` 真人猛拉 `GT RY = -0.85 / -1.00` 回正鏡頭時，`WorldModelV3` 依然從 `z_seq` 視覺時序學會了精準同步輸出 **`WM RY = -1.00 / -0.67`（`100%` 方向一致）**！
5. **隱藏訓練過擬合抓包（`stage2_history.json`）**：
   - **`val_risk_auroc` 全程卡在 `0.65–0.68`**（Best Ep 09 僅 **`0.6659`**），且驗證集 `risk loss` 從 Ep 01 的 `0.2161` 一路**惡化過擬合至 Ep 09 的 `0.5956` 與 Ep 14 的 `0.7413`**（因此後校準被迫拉出極端溫度 `temp_risk = 3.5667` 才把 NLL 從 `0.7592` 壓回 `0.5024`！）。此外，`tri_suppress` (`0.00%`) 與 `anti_climb` (`0.00%`) 雖實現零誤觸，但 `val_btn_f1` 最高僅 `0.4486`，後續必須補測「正樣本上車時 `△` 召回率」，確保 4× 抑制權重沒有誤殺合法上車動作。

---

## 5. V3.1 / V4 戰略主線與優先級演進路線圖（Evidence-Driven Prioritized Roadmap）

### 5.1 戰略一：規則吸收飛輪（Rule-to-Neural Flywheel —「被攔截的錯誤指令 = 黃金訓練資料」）
為避免每次遇到實機異常就急著重訓模型（慢且昂貴），或永遠堆疊脆弱的 if-else 補丁，正式確立**雙階段「先規則止血 → 後神經吸收 → 退役規則」飛輪**：
1. **實機止血與全量攔截紀錄（凍結模型權重）**：實機發現新痛點時，先在 Swift 規則層加上決定性防呆護盾（Shield），並於每幀 `rollout.jsonl` 強制雙寫：
   - `s0_raw_pred`（神經網路原本想送出的壞動作）
   - `final_safe_action`（護盾攔截／修正後的實際安全動作）
   - `shield_reason`（精確標籤：`POST_ENTRY_TRIANGLE_BLOCK` / `ANTI_CLIMB_SQUARE_BLOCK` / `TOPDOWN_RY_OVERRIDE` / `CAM_SPIN_DAMPENER` / `HOTWIRE_R_TRIGGER` 等）
2. **下一輪高權重回流（V3.1 / V4 Offline RL + DAgger-AWR）**：將所有 `shield_reason != NONE` 且通過 K1 乾淨 `raw.mp4` 檢驗的幀，直接視為**高價值糾正樣本**：對 `s0_raw_pred` 賦予負優勢（$A_t < 0$），對 `final_safe_action`（或人類接管動作）賦予高正權重，強迫神經權重直接學會避錯。
3. **護盾退役指標（Shield Retirement KPI）**：每代模型皆追蹤 `shield_intervention_rate`（護盾介入率），隨迭代把暫時性補丁逐步退役；**紅隊鐵律**：(a) 僅回流經肉眼抽檢正確的護盾樣本，避免把有蟲的規則蒸餾進權重；(b) **K1–K5 系統級安全熔斷器永遠不可退役**。

### 5.2 戰略二：先全力打穿端到端「偷車與賣車（Steal & Sell Car）」四段閉環（暫緩搶劫任務）
在「搶劫（Heists）」這類長鏈條多目標任務之前，集中所有工程、資料與 RL 算力，先將**端到端「偷車與賣車」主迴圈**做到高成功率、可連續自動重複：
- **Stage 1 — 步行掃描選高價車**：步行期間主動使用 **`R1`** 掃描周遭車輛，鎖定高價值目標載具。
- **Stage 2 — 側門上車與接電發動**：繞至駕駛座側門（禁按 `□` 跳皮卡車斗）→ 長按 `△` 上車 → **12 秒防誤按 `△` 跳車鎖** → 若遇未啟動載具觸發 `(R)` 接電發動（受 K3 `8s` 零速度看門狗保護）。
- **Stage 3 — 無碰撞乾淨駕駛至賣車點**：沿車道穩定導航至 Sell Point / Pay 'n' Spray，兼顧速度與車體完整度（減少碰撞掉價）。
- **Stage 4 — 完成交易並重啟迴圈**：完成賣車結算 → 步行離開 → 自動回到 Stage 1 連續執行，直到達成穩定可量化之「每小時賣車數與總收益」基準，再解鎖搶劫任務！

### 5.3 戰略三：自定義 Dense + Sparse RL 獎懲函數（含紅隊防 Reward Hacking 護欄）
針對駕駛與「偷車賣車」主線，於 Offline RL（AWR / IQL / CQL）與閉環評分中採用以下結構化獎懲函數：

$$
R_t =
+ w_{\text{dist}}\,\Delta d_{\text{progress}}
- w_{\text{col}}\,\mathbb{I}_{\text{collision}}
+ w_{\text{scan}}\,\mathbb{I}_{\text{R1\_high\_value\_scan}}
+ w_{\text{sell}}\,\mathbb{I}_{\text{car\_sold}} \cdot V_{\text{sale\_norm}}
- w_{\text{time}}\,\Delta t
- w_{\text{shield}}\,\mathbb{I}_{\text{shield\_intervened}}
$$

| 獎懲項 | 類型 | 物理意義 | 紅隊防作弊（Anti-Reward-Hacking）護欄 |
|---|---|---|---|
| `+distance_progress` | Dense | 沿路網朝目標點（目標車／賣車點）之真實淨前進距離 | 必須計算「與目標距離縮短量」或「非繞圈淨位移」，搭配 15s `LATENT_CYCLE_LOOP` 扣分，嚴防繞圈刷距離分 |
| `-collision_penalty` | Dense | 撞車／擦牆損傷懲罰（撞爛會直接拉低賣車價與存活率） | 結合車速驟降、視覺驚訝 `zSurprise` 與損傷提示偵測，不可僅靠 `risk_05s` 估算 |
| `+r1_high_value_scan_bonus` | Sparse/Shaped | 獎勵步行時主動按 `R1` 掃描並鎖定高價載具 | **嚴防原地狂按 `R1` 刷分**：每台獨立目標車僅發放一次掃描獎金，或採延遲結算（須成功上該車才發放全額） |
| `+cars_sold_reward * sale_value_norm` | Sparse（主目標） | 成功賣車之核心任務獎勵，並乘上歸一化售價 `V_sale_norm` | 同時驅動「選高價車」與「低碰撞完好送達」，避免暴力撞爛衝線也能拿滿分 |
| `-time_cost_per_sec` | Dense | 每秒時間成本，施加效率壓力避免原地發呆 | 暫停思考（S2 Pause-to-Plan）與真實劇情過場期間凍結計時，避免懲罰合法規劃 |
| `-shield_intervention_penalty` | Dense（直接 $A_t < 0$） | 每當安全護盾攔截或覆寫不良神經指令（亂按 `△`/`□`、俯瞰失控、空轉 `R`）即給予負獎勵 | 與 5.1 規則吸收飛輪直接連動，將每次護盾開火轉化為可微分的負優勢訊號 |

### 5.4 優先級演進總表

| 優先級 | 目標版本 | 項目名稱 | 解決的具體證據痛點 | 預估工程／算力代價 |
| :---: | :---: |---|---|---|
| **P0** | **V3 實機前** | **本地 Swift 5 大熔斷器（K1–K5）＋雙軌 `raw.mp4`＋護盾雙寫日誌（`s0_raw_pred / final_safe_action / shield_reason`）＋L1 歷史重播 CI** | 徹底消滅 2 小時盲跑、HUD 燒毀資料、未點火乾踩油門，並啟動「規則吸收飛輪」資料管線 | 純 CPU `< 0.1 ms`；零 GPU；1–2 小時本地開發 |
| **P0** | **V3.1** | **修復 `cam_pose` 標註器（剔除無天空 `argmax(grad)` 反轉與選單/樹葉/水下汙染）** | 根治 `v3_stage1_warm_ep02.jpg` Row 7 俯拍皮卡反轉成 `+0.95` 的致命標籤蟲 | Stage 0 CPU 重算 ~3 分鐘；需重訓 Stage 1 `cam_pose` 頭 |
| **P0** | **V3.1** | **97K 舊幀補跑 ADE20K SegFormer-B2 統一教師** | 消除 97K 假陰性 Water 毒化與 Cityscapes/ADE20K 語義邊界衝突 | GCP L4 ~13–15 分鐘一次性教師快取升級 |
| **P1** | **V3.1** | **用滿 `+2.33 ms` M4 ANE 餘裕升級 `VisionV3.1` 骨幹（`ConvNeXt-Pico` / 雙流 Depth Neck）** | 打破 5.46M Femto 深度容量天花板，同時守住 `NO-SKIP >= 31 dB` 與 `3D Depth δ<1.25 >= 86%` | M4 Pure-ANE 預估 `~5.8–6.3 ms`（仍安全 `< 7.0 ms`） |
| **P1** | **V3.1** | **32-Slot 記憶 `slot[15]` 50–60% Dropout ＋ 視覺光流融合偏航補償 ＋ 反事實記憶轉向測試** | 消滅開環 `RX*110°/s` 20–45° 漂移，迫使 `z_wm[:,0:16]` 與 `intent_vec` 真實視覺檢索與控制轉向 | CPU 光流 `< 0.15 ms`；Stage 2 重訓 ~2 小時 |
| **P1** | **V3.1 → V4** | **端到端「偷車與賣車（Steal & Sell Car）」閉環 RL（Dense+Sparse Reward + 規則吸收飛輪）** | 集中打通 `R1` 掃描高價車 → 側門上車/接電 → 無碰撞駕抵賣車點 → 結算循環，以護盾介入率收斂至 0% 與賣車收益為驗收 KPI（暫緩搶劫） | 需先由 L3 Tier 1–3 採集乾淨 `raw.mp4`＋護盾攔截對資料 |
| **P2** | **V4** | **閉環 DAgger 微調＋長時序（2–4 秒）多尺度歷史視窗＋Offline RL（IQL / CQL）** | 突破 `0.5s` 短視窗與純 BC/AWR 協變數偏移，實現長距離無碰撞巡航與高成功率自主賣車 | 依賴 V3.1 乾淨閉環資料池與 5.3 獎懲標註 |

---

## 6. 論文與展示網站紅隊反幻覺稽核清單（Phase B 交付 `@v3-paper-web` 用）

在簽核 `@v3-paper-web` 的 `GTA6_V3_WorldModel_Paper.md` 與 `v3_showcase_site/index.html` 之前，紅隊將逐條核對以下禁令：
1. **禁止未標註限制地宣稱「32-Slot 記憶已證明實機零漂移物體恆存」**：必須明確區分「離線合成 `slot[15]` 檢索驗證」與「實機開環偏航漂移限制」。
2. **禁止宣稱「V3 已在 PS5 實機達成長時間自主道路駕駛」**：在真實通過 L3 Tier 1/2 實機驗證前，所有 V3 成果必須誠實界定為「離線 Unseen Val/Test 與 M4 Pure-ANE 基準驗證」。
3. **禁止使用「預期 30+ dB Depth」或任何未落盤數字**：每一個表格與圖說數值必須與 `stage1_history.json`、`v3_val50_summary.json`、`stage2_history.json`、`v3_eval_summary.json`、`v3_m4_pure_ane_benchmark.json` 逐字一致，零 `TBD` 殘留。
4. **必須保留誠實的 Limitations & Failure Post-Mortem 章節**：如實揭露 V2.2 2 小時馬拉松 0 次長途駕駛與 HUD 燒毀教訓、V3 `cam_pose` 啟發式標籤雜訊、97K/28K 教師不對稱性，以及 `5.46M` 深度容量權衡。
