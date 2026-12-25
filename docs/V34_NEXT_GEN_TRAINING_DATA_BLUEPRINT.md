# GTA 6 V3.4 下一代世界模型訓練資料架構藍圖（Next-Gen Training Data Blueprint）

> [!IMPORTANT]
> **設計目標**：直接回應實機閉環測試與 V3.3 消融實驗所揭露的真實瓶頸——**「除了既有 125K 一般駕駛片段外，下一輪 V3.4 模型訓練最需要補齊哪幾種高價值資料？」**  
> 本藍圖將 V3.3 完訓報告（`WorldModelV33_FlowWarp_PhysRisk`）與 PS5 實機 SF/GF K6 閉環審計（`30s` 滑動視窗遙測＋`0% HUD` 30 FPS 實機錄影）完全對齊，定義 **6 大高訊號訓練資料型態**、**自動化收割管線（`harvest_v34_training_data.py`）**、**嚴格品質閘門** 與 **V3.4 目標幀數配比**。

---

## 1. 為什麼 V3.3 不能只靠「再錄更多一般順暢開車」？（V3.3 五大實證缺口）

根據 [GTA6_V33_FlowWarp_PhysRisk_Paper_and_Log.md](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/docs/GTA6_V33_FlowWarp_PhysRisk_Paper_and_Log.md) 與實機審計報告 [v33_live_field_report.json](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v33_field_test_20261225/v33_live_field_report.json)，V3.3 在 Apple M4 Pure-ANE 已達 `5.445 ms P50`（`0% GPU`）與 `ActMAE 0.0445`，但實機閉環暴露了 **單純擴增一般巡航資料無法解決的 5 個結構性盲區**：

1. **純模仿學習（BC）缺乏「危險動作負樣本邊界」**：模型只看過人類做對的動作，未學過「車內誤按 `△` 跳車、高速亂甩 `RX` 鏡頭、卡死仍踩滿 `R2=0.998`、無障礙幻覺點煞 `L2`」的明確懲罰，現階段須靠 60Hz GF K6 硬遮罩與 SF 攔截。
2. **低信心區（`actConf < 0.80` / `oodConf < 0.78`）高度仰賴 JS 3-in-1 走廊接管**：實機城市駕駛約 `70%` 複雜彎道或無導航路段由 `pos:corridor_sf_drive`（融合 `corridorDepth9 × corridorRoad9 × minimapNavSteer`）接管，尚未蒸餾回神經策略頭。
3. **極端實撞與卡死樣本嚴重稀缺**：`101K` 訓練集僅含 **`15` 支（`414` 幀，`0.4%`）** Tier-2 撞車片段，且未見 Val `ep=48` 實撞全為放手滑行，限制了 `11D PhysRisk`（`risk_prob_cal`）在分隔島卡死與側向擦撞的提前預警能力。
4. **神經車速計 `ego_speed` 靜止零點偏置（Zero-Point Bias）**：實機路邊完全靜止、未點火或誤坐副駕時，`motion < 0.25` 但 V3.3 仍輸出 **`egoSpeed = 0.14–0.28`（P50=`0.205`）**，因訓練集缺乏車內靜止零速錨點。
5. **微技能子目標終止（`stage_done_prob`）與橫向反事實光流（Gate A `LX=-1 vs +1`）缺口**：
   - 微技能（開門 → 撬鎖 → 換座 → 接電 → 設導航 → 賣車）尚缺 `return` 前 `0.5s` 的完成度監督標籤；
   - Gate A 凍結視覺歷史下反轉 `LX` 僅推動 `+5f` 光流 `0.236 px`（真實 GT 差 `2.435 px`），因日常直線跟車中 `95%` 光流可由過去視覺慣性解釋，急需反事實 S 型轉向解耦資料。

---

## 2. V3.4 六大高價值訓練資料型態與精確 Schema

```mermaid
flowchart LR
    subgraph LivePS5["PS5 實機閉環 (10Hz Telemetry + 2Hz JPG + 30FPS 0%-HUD MP4)"]
        SW["V3SlidingWindowBuffer (debug_windows/*)"]
        HP["人類 DualSense 專項錄製 (human_packs/*)"]
    end
    subgraph Harvester["harvest_v34_training_data.py (純 Stdlib + 品質閘門)"]
        QG["品質過濾：0%-HUD 強制檢驗 / >10s 撞牆馬拉松剔除 / 防盜車隔離"]
        C1["1. k6_contrastive_dpo"]
        C2["2. corridor_dagger_distill"]
        C3["3. pre_crash_and_stuck_10s"]
        C4["4. ego_speed_zero_calibration"]
        C5["5. hierarchical_skill_transitions"]
    end
    C6["6. human_counterfactual_scurve_packs (+ 水平鏡像 Δflow 增廣)"]
    SW --> QG
    QG --> C1 & C2 & C3 & C4 & C5
    HP --> C6
    C1 & C2 & C3 & C4 & C5 & C6 --> V34["WorldModel V3.4 聯合訓練"]
```

### 2.1 型態一：`k6_contrastive_dpo`（GF K6 硬遮罩與 SF 安全覆寫之對比偏好資料）
- **觸發條件**：`guardFlags.lastMaskedInputs` 非空，或 `rawAct` 違反當下 K6 階段白名單（如 `driving` 階段殘留 `triangle` 跳車、`square` 揮拳、`|rx| >= 0.08` 甩鏡、`|ly| >= 0.12`、幻覺煞車 `drop_phantom_l2`，或 SF 緊急倒車／重煞 `l2_pos >= 0.40` 對決神經網路猛踩油門 `r2_neg >= 0.40`）。
- **訓練用途**：Advantage-Weighted BC / Action-DPO 損失 $\mathcal{L}_{\text{DPO}} = -\log \sigma\big(\beta (\log \pi_\theta(a^+_{\text{SF}}|s) - \log \pi_\theta(a^-_{\text{raw}}|s))\big)$，直接壓制危險按鍵與違規搖桿洩漏。
- **JSONL Schema（`shards/k6_contrastive_dpo.jsonl`）**：
```json
{
  "sample_id": "20261225_090614_window30s__k6dpo_0023",
  "category": "k6_contrastive_dpo",
  "state": {"s1_state": "in_vehicle", "action_mask_stage": "driving", "ego_speed": 0.1296, "motion_ema": 0.1147, "fsm_tag": "pos:ego_stuck_rev"},
  "action_pos_sf": {"lx": 0.131, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.851, "buttons": []},
  "action_neg_neural": {"lx": 0.756, "ly": 0.158, "rx": 0.0, "ry": 0.006, "r2": 0.597, "l2": 0.001, "buttons": []},
  "masked_inputs": ["axis:ly"],
  "violation_reasons": ["blocked_illegal_ly_axis", "sf_emergency_brake_or_rev_vs_neural_throttle", "sf_opposite_steer_hazard_override"],
  "dpo_l1_margin": 2.2389
}
```

### 2.2 型態二：`corridor_dagger_distill`（3-in-1 走廊幾何 System-2 → System-1 蒸餾資料）
- **觸發條件**：`s1State == "in_vehicle"`、低信心接管（`actConf < 0.80` 或 `oodConf < 0.78`，或非強制模式下觸發 `pos:corridor_sf_drive`）、連續維持 **`>= 2.0s`** 順暢推進（每幀 `motionEma >= 1.8`、`rawFrameDiff < 25`、區段內 **0 碰撞**）。
- **訓練用途**：將 `corridorDepth9 × corridorRoad9 × minimapNavSteer` 的無碰撞走廊中心線決策蒸餾進 V3.4 `act_cont`，消除實機低信心猶豫並大幅減少 runtime JS 介入頻率。
- **JSONL Schema（`shards/corridor_dagger_distill.jsonl`）**：含 `span_id`, `span_duration_sec`, `span_mean_motion`, `low_conf_trigger`, `state`（含 `corridor_depth9`, `corridor_road9`, `minimap_nav_steer`）, `target_action_corridor_sf`, `act16_target_corridor_sf`。

### 2.3 型態三：`pre_crash_and_stuck_10s`（撞車跳切與卡死前 10 秒高密度風險視窗）
- **觸發條件**：偵測 `rawFrameDiff > 35`（撞擊鏡頭跳切）、`upper_hood_brake`（引擎蓋近距急煞）或 `ego_stuck_rev`（卡死倒車脫困）之**上升沿觸發點 $t_{\text{event}}$**（同類事件 `3.5s` 去重冷卻），自動回溯切片 $[t_{\text{event}} - 10\text{s}, t_{\text{event}}]$。
- **訓練用途**：自動產生連續時間距離 `time_to_failure_sec`、指數軟風險目標 `target_risk_soft = exp(-(t_event - t) / 2.5)` 與 `1.5s` 硬標籤 `target_risk_hard_1p5s`，徹底解決 `125K` 資料集僅 15 次撞車的長尾飢餓問題，同步強化 `11D PhysRisk` 與碰撞前減速反事實光流。

### 2.4 型態四：`ego_speed_zero_calibration`（車內靜止零速錨點校準資料）
- **觸發條件**：`s1State == "in_vehicle"` 且連續 `>= 0.4s` 視覺完全靜止（`motionEma < 0.25`、`rawFrameDiff < 2.0`），涵蓋 `r2 == 0` 路邊臨停、未點火 `k3NeedsHotwire`、或誤坐副駕 `switch_seat` 等真實速度必為零，但 V3.3 輸出 `egoSpeed >= 0.08`（實測 `0.10–0.28`）之偏置幀。
- **訓練用途**：自動標註 `target_ego_speed = 0.0`（記錄 `ego_speed_bias_error`），於 V3.4 加入靜止錨點損失 $\mathcal{L}_{\text{zero\_spd}} = \mathbb{I}[\text{stationary}] \cdot |\hat{v}_{\text{ego}}|_1$，將靜止車速底噪壓回 `< 0.03`。

### 2.5 型態五：`hierarchical_skill_transitions`（階層式微技能 Call/Return 與閉環 `stage_done_prob` 資料）
- **觸發條件**：追蹤 `switch_seat`、`qte_lockpick`、`k3_hotwire`、`door_prompt_triangle`、`set_paynspray_waypoint`（地圖選單標記「給點顏色噴漆店」）、`sell_car_menu`、`qte_mash_square`，以及專項代理技能 `navigate_menu_atlas`（無序動態多槽位選單視覺尋路）與 `lock_and_approach_target`（三階段步行鎖車視覺伺服接近）之進入（`call_entry`）與返回（`return`）邊界。
- **閉環結果驗證與標註規則（杜絕假完成訊號）**：
  1. 僅在**真實發生 `return` 且子目標閉環驗證成功（`verified_subgoal_success == true`）**之片段中，將 `return` 前最後 **`0.5s`** 標註為 `stage_done_target = 1.0`；
  2. **地圖點選噴漆店（`set_paynspray_waypoint`）雙色 GPS 閉環驗證**：退出地圖回到 `in_vehicle` 後必須確認左下小地圖點亮任務紫色或玩家標記青色（Cyan）導航線（`gpsDetected == true` 或 `minimapGpsConf >= 0.25`）才標註 `stage_done_target = 1.0`；若未點中噴漆店導致無 GPS 路線，自動標記 `verified_subgoal_success = false, stage_done_target = 0.0` 作為失敗重試負錨點！
  3. **開車門（`door_prompt_triangle`）防閃爍驗證**：若因貼近高車頂造成 1 幀 `s1=in_vehicle` 假閃爍而提前跳出並立即掉回 `on_foot`，亦強制標記 `verified_subgoal_success = false, stage_done_target = 0.0`；
  4. 完整保留 `activeCallStack`、`caller_skill` 與 `next_on_return`，供 V3.4 訓練原生 `stage_done_prob` 頭與階層技能路由。

### 2.6 型態六：`auto_sysid_counterfactual_packs`（自動化系統識別 S 型轉向、急煞閃避與 `policyWeight` 解耦專項包 — 零人工代勞方案）
- **設計動機（直擊 V3.3 Gate A 橫向反事實限制，並實現 100% AI 自動化實機代勞採集）**：被動收割一般順暢自駕無法提供「同一視覺歷史下猛打左轉 vs 右轉」的強解耦訊號；而透過自動化系統識別技能（`skill_sysid_packs.js` ＋ `run_auto_sysid_packs.py` 經由 PS5 租約佇列與畫面影格閉環驗證），AI 可直接代替人類在實機錄製三大 `0%-HUD` 專項包（存放於 `v33_field_test_20261225/human_packs/Pack_{A,B,C}*/ep_*/actions.jsonl`）：
  1. **`Pack_A_NearMiss_Crash`（受控逼近障礙＋最後 `0.6s` 全力急煞 `L2=1.0` ／ 急轉閃避 `|LX|=0.95` ／ 放手滑行輕觸保險桿）**：直接提供同一逼近軌跡下的「急轉／急煞化險為夷」與「放手滑行碰撞（`risk05` 正例）」成對反事實軌跡。
  2. **`Pack_B_Steer_Accel_Flow`（寬闊道路正交激發：`LX=-0.85 → 0 → +0.85` S-Curve 蛇行 ＋ `R2=1.0` 衝刺 → `2.5s` 純滑行 → `L2=1.0` 煞停至 `2.0s` 零速錨點）**：徹底打破「過去直行慣性＝未來直行光流」的共線性，驅動顯式零點齊次動作因果光流頭 $\Delta \text{flow}_{\text{action}}(z_t, a_{\text{exec}}, v_{\text{ego}})$（滿足 $a_{\text{exec}}=0 \Rightarrow \Delta \text{flow}_{\text{action}} \equiv 0$）學會 `LX → 橫向光流旋轉場`！
  3. **`Pack_C_Night_Sidewalk_Sell`（沿路緣平行走廊行駛不上人行道 ＋ 夜間／陰影街區 ＋ 閉環點選噴漆店導航）**：補齊陰影／夜間光照與路緣邊界保持。
- **關鍵策略權重解耦鐵律（`policyWeight: 0.0 vs 1.0`，杜絕污染模仿策略頭）**：
  - 在故意開迴路左右蛇行（`Pack_B`）或故意朝障礙物逼近（`Pack_A` 前段）時，嚴格標註 **`policyWeight: 0.0`**——使世界模型以 `1.0` 全權重訓練 `FlowWarp`、$\Delta \text{flow}_{\text{action}}$、`EgoSpeed` 與 `11D PhysRisk`，**但絕不把蛇行或撞牆動作餵給 `act_cont / act_chunk` 策略頭（`harvest_v34_training_data.py` 自動攔截 `policyWeight <= 0` 進入策略分片）**！
  - 在緊急閃避／煞停救車、靜止零速錨點（`egoSpeedZeroAnchor: true`）與 `Pack_C` 路緣平行巡航時標註 **`policyWeight: 1.0`**，兼顧物理系統識別與安全駕駛策略。
- **零成本對稱反事實增廣（`L_cf_sym`）**：同步施加水平翻轉對稱約束 $\Delta \text{flow}_x(\text{Flip}_x(z_t), -\text{LX}) = -\text{Flip}_x(\Delta \text{flow}_x(z_t, +\text{LX}))$，使橫向轉向光流樣本翻倍且嚴格零左右偏置。

---

## 3. 嚴格資料品質閘門（Quality Filters & Safety Invariants）

所有進入 V3.4 訓練池的自動收割與人工錄製資料，一律通過 [harvest_v34_training_data.py](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/harvest_v34_training_data.py) 四道硬性過濾：

| 品質閘門 | 檢驗規則 | 攔截目的 |
|---|---|---|
| **1. `100% 0%-HUD` 純淨畫面鐵律** | 拒絕任何 `hudOverlay: true`、`zeroHud: false`、或路徑含 `hud_review` / `with_hud` 之來源 | 防止模型偷看燒錄在畫面上的 `Risk/ActC/Tag` 文字產生捷徑洩漏（Shortcut Leakage） |
| **2. `> 10s` 撞牆馬拉松剔除** | 連續 `> 10.0s` 輸出推進指令（`r2 >= 0.25` 或 `\|ly\| >= 0.35`）但 `motionEma < 0.35` 且 `rawFrameDiff < 1.2` 之區段／視窗一律隔離 | 避免無效推牆死循環污染 BC 策略頭與光流動態分佈 |
| **3. 真實獨立影格率分級（`video_value_catalog.json` 交叉驗證）** | 自動交叉比對 `effectiveUniqueFps`：僅 `TIER_A_GOLD_60FPS_TRAIN`（`effectiveUniqueFps >= 42`）標記 `flow_60hz_eligible: true` 用於 60Hz 光流訓練；`TIER_B`（`22–42` FPS）限用於感知／離散 QTE；`TIER_C`（`< 22` FPS 舊版掉幀錄影）僅供 `cv.match` 單幀特徵擷取；`TIER_D` 直接攔截剔除 | 杜絕「容器標稱 30 FPS 實為 6 FPS 重複幀幻燈片」摧毀 `DISOpticalFlow` 與 `+5f` 反事實光流梯度 |
| **4. 遊戲腳本鎖控黑名單隔離** | 自動載入 [training_exclude_clips.json](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/training_exclude_clips.json)（如防盜電動車自動鎖門開往警局片段） | 剔除遊戲接管控制權導致「搖桿輸入與畫面運動脫鉤」之毒化樣本 |
| **5. 嚴格有限數值與玩家存檔保護** | 全數 JSONL 以 `allow_nan=False` 寫出（`0` NaN/Inf）；實機採集嚴禁寫入任何存檔或觸碰 Slot 1 / Slots 7–13 | 確保 FP16 Pure-ANE 訓練數值穩定與玩家進度 100% 安全 |

---

## 4. V3.4 目標資料集配比與收割執行指令

在保留凍結 `VisionV31` 特徵空間與 `125K` 乾淨基底的前提下，V3.4 建議新增 **`60,000` 幀（約 `100` 分鐘高密度專項資料）** 組成 **`185K` 分層訓練集**（單張 L4 訓練時間維持 `< 2.5 小時`，Apple M4 Pure-ANE 推論延遲維持 `< 6.0 ms`）：

| 資料來源 / 類別 | 採集方式 | V3.3 現況幀數 | **V3.4 新增目標幀數** | 對應解決之 V3.4 指標 |
|---|---|---:|---:|---|
| **既有乾淨基底（V3.1/V3.3 Clean Base）** | 既有 `v31_unified_125k` | `121,954` | *(重用基底)* | 維持全域場景覆蓋與 `ActMAE < 0.045` |
| **1. `k6_contrastive_dpo`** | `harvest_v34_training_data.py` 自動收割 | `0` | **`12,000` 幀** (`~400` 段) | `TriLeak = 0.00%`、消除車內亂轉 `RX` 與卡牆硬踩 `R2` |
| **2. `corridor_dagger_distill`** | `harvest_v34_training_data.py` 自動收割 | `0` | **`18,000` 幀** (`~600` 段 `>=2s`) | 低信心彎道自主過彎、JS SF 接管率下降 `> 50%` |
| **3. `pre_crash_and_stuck_10s`** | `harvest_v34_training_data.py` 自動收割 | `414` (`15` 次) | **`10,000` 幀** (`~100` 支 `10s` 視窗) | `11D PhysRisk` `AUC_hard >= 0.85`、提前 `1.5s` 預警減速 |
| **4. `ego_speed_zero_calibration`** | `harvest_v34_training_data.py` 自動收割 | `< 200` | **`4,000` 幀** (`~150` 段靜止錨點) | 靜止 `ego_speed` 底噪由 `0.205` 降至 **`< 0.03`** |
| **5. `hierarchical_skill_transitions`** | `harvest_v34_training_data.py` 自動收割 | `0` (無 `return` 標籤) | **`6,000` 幀** (`~250` 次微技能閉環) | `stage_done_prob` F1 `>= 0.88`、原生微技能終止判斷 |
| **6. `human_counterfactual_scurve_packs`** | 人類 DualSense 三大專項包 (`+2×` 鏡像) | `0` (缺 S-curve) | **`10,000` 幀** (`3 × 5 min` 實錄) | **突破 Gate A**：凍結歷史下 `LX=-1 vs +1` `+5f` 光流差 `> 1.5 px` |
| **V3.4 總計新增高價值專項資料** | **自動閉環收割 (`83%`) ＋ 人類專項 (`17%`)** | — | **`+60,000` 幀**（總計 **`~182K`**） | 兼顧策略安全、物理風險校準、零點車速與反事實規劃 |

### 一鍵收割與自檢指令

```bash
# 1. 執行全套合成＋實機 Schema 單元自檢（驗證 5 大抽取器與 0%-HUD / >10s 撞牆過濾器）
python3 world_model/v3_live_audit/harvest_v34_training_data.py --self-test

# 2. 掃描全部 30s 滑動視窗 (debug_windows/*) 與實機測試目錄，輸出 V3.4 JSONL 分片與 Manifest
python3 world_model/v3_live_audit/harvest_v34_training_data.py \
    --debug-windows-dir world_model/v3_live_audit/debug_windows \
    --live-trials-dir world_model/v3_live_audit/live_trials_20261225 \
    --output-dir world_model/v3_live_audit/v34_harvested_preview
```
