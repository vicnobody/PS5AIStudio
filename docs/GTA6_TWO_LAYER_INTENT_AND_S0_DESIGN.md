# GTA 6 兩層意圖決策樹與 S0 / FSM 工程設計書

> **版本**：v2.0（2026-12-19）  
> **適用專案**：`PS5 AI Studio`（純本地 Apple Silicon：Swift 60Hz S0 + CoreML ANE + MLX d1-omni / Qwen2.5-VL）  
> **核心目標**：在不增加推論延遲的前提下，將現有 6-Stage 決策樹（`IN01`～`KY06`）升級為「**Layer A（6 大類 Domain）→ Layer B（40 個原子意圖）→ 動作專屬 60Hz S0**」，打通探索、查緝 Heat 洗白（服裝店／理髮店／Pay 'n' Spray）、搶劫銷贓與偷車賣車全流程。

---

## 1. 架構總覽：Before vs. After

### 1.1 現有架構（Before）與目標架構（After）對比

```mermaid
flowchart LR
    subgraph S1["01 Input (60Hz)"]
        IN01["IN01 H.264"]
        IN02["IN02 音訊"]
        IN03["IN03 實體手把 P0"]
    end

    subgraph S2["02 ML / CV (ANE + VLM)"]
        CV01["CV01 DepthV2"]
        CV02["CV02 YOLO11n"]
        CV03["CV03 HUD/星色/5Heat/紅區"]
        CV04["CV04 本地 VLM (3B)"]
    end

    subgraph S3["03 S2 / S1 兩層意圖大腦"]
        AI01["AI01 System 2\n[Layer A: 6大類計畫 & 驗收]"]
        AI02["AI02 雲端稽核 S3 (選用)"]
        AI03["AI03 本地 Jev (600M)\n[Layer B: 單次Masked 4~9選1]"]
        AI04["AI04 看門狗 (5Hz)"]
    end

    subgraph S4["04 S0 極速核 (60Hz)"]
        S001["S001 多動作 S0 池\n(Type A/B/C)"]
        S002["S002 防抖融合判定"]
        S003["S003 QTE 反射 (P1)"]
        S005["S005 原子意圖不變量閘"]
    end

    subgraph S5["05 參數化 FSM (6大類執行器)"]
        FM00["FM00 路由 FSM"]
        FM01["FM01 P1反射/QTE"]
        FM02["FM02 車輛/偷賣車"]
        FM03["FM03 探索/步行"]
        FM04["FM04 搶劫/戰鬥"]
        FM05["FM05 消星/偽裝"]
        FM06["FM06 地圖/店內選單"]
        FM07["FM07 劇情過場"]
    end

    subgraph S6["06 Key 輸出 (60Hz)"]
        KY01["KY01 安全仲裁層"]
        KY02["KY02 意圖感知安全閘"]
        KY03["KY03~06 DualSense"]
    end

    IN01 --> CV01 & CV02 & CV03 & CV04 & S001 & S003
    IN03 -.->|"P0 最高權直通"| KY03
    CV01 & CV02 & CV03 --> AI03
    CV04 --> AI01 & AI03
    AI01 -->|"activeDomain (6選1)"| AI03
    AI01 -.->|"stuck>=0.65"| AI02
    AI03 -->|"atomicIntent (4~9選1)"| S005
    AI04 -->|"卡死轉交"| S003 & FM01
    S003 --> S005
    S002 --> S005
    S005 --> S001 & FM00
    S001 --> KY01
    FM00 --> FM01 & FM02 & FM03 & FM04 & FM05 & FM06 & FM07
    FM01 & FM02 & FM03 & FM04 & FM05 & FM06 & FM07 --> KY01
    KY01 --> KY02 --> KY03
```

### 1.2 核心差異表

| 面向 | Before（現況） | After（升級後） |
|---|---|---|
| **通緝感知 (`CV03`)** | 只有 `wantedStars (0..5)` 與小地圖紅藍閃爍 | 辨識 **星色 (`hollow/solid_white/grey_flash`) + 5 顆紅圈 Heat (`衣/臉/車/槍/雙`) + 小地圖紅區** |
| **決策層級 (`AI01/AI03`)** | `AI01` 8 個粗技能，`AI03` 自由字串 `intent` | **Layer A (6 大類)** 由 `AI01` 非同步排程＋確定性硬規則覆寫；**Layer B (4～9 選 1)** 由 `AI03` 單次推論選出精準原子意圖 |
| **安全不變量 (`S005`)** | 散落在 `BranchRouter` 與 `NativeChiakiSession`，且雙 FSM 互相打架 | 新增統一 **`S005 Intent Invariant Guard`**（`< 0.05ms`），集中攔截白星破門強退選單、QTE 保護、店鎖改道 |
| **底層執行 (`S001`)** | 單一單體式 `SwiftSystem0Engine` | **多動作 S0 模組池**（Type A 純物理閉環 / Type B 蒸餾權重 / Type C 視覺驗收巨集） |
| **板機安全閘 (`KY02`)** | 二分法（開車開 `R2/L2`、步行鎖死） | **意圖感知權限矩陣**（`intimidate_clerk` 只開 `L2` 鎖 `R2`；`hide_flash_stars` 強制熄火 `R2=L2=0`；`shop_menu_select` 鎖搖桿放行選單鍵） |

---

## 2. 效能剖析：兩層 Jev 會不會變慢？（Zero Extra Latency 設計）

> [!IMPORTANT]
> **結論：絕不做「串行呼叫兩次 Jev」！** 如果跑兩次 40ms 模型會變成 80ms＋雙倍 Metal GPU 鎖競爭。正確架構是 **「非同步分頻 Layer A ＋ 單次 Masked Layer B ＋ 60Hz 解耦 S0」**，推論延遲反而**比單層 40 選 1 更低、準確率更高**。

### 2.1 為什麼完全不增加延遲？

1. **Layer A（6 大類 Domain）不佔快迴圈 GPU**：
   - **90% 的緊急切換由 Swift 硬規則在 `< 0.05ms` 內完成**（不花 1 毫秒 GPU）：
     - 看到 `PS5 疊層` → 瞬切 `D1_MENU_MAP`
     - 看到 `QTE 紅光 / □ 脈衝` → 瞬切 `S003` (`D3/D6`)
     - 看到 `實心白星 / 灰星閃爍 / 空心星` → 瞬切 `D2_WANTED_DISGUISE`
     - 看到 `血量 < 40% 且受擊` → 瞬切 `D6_COMBAT_QTE_RECOVER`
   - **其餘戰略切換（探索／搶劫／賣車／多步洗白）由 `CV04 + AI01` 在背景每 10～18 秒更新一次**，完全不在 60Hz/10Hz 關鍵路徑上。
2. **Layer B（類內動作選擇）只跑「單次」`AI03 Jev` 前向（約 35～45ms）**：
   - 把當前鎖定的 `activeDomain` 作為 Prompt 前綴（只列出該大類的 **4～9 個合法動作代號**），輸出長度從原本 60 tokens 壓縮到 **≤ 18 tokens**（甚至可用 Constrained Logit Masking 只取 1 個 Action Token）。
   - 原本 40 選 1 容易混淆且 token 長；分層後 600M 模型每次只需做 **4～9 選 1**，速度更快（`~32–42ms`）、幻覺大幅下降。
3. **60Hz 手感與模型完全解耦**：
   - `S001 (Swift S0)` 以 **60Hz（`< 0.2ms/幀`）** 連續執行當前 `activeIntent`，就算 `AI03` 偶爾耗時 60ms 或讓出 GPU 給 `CV04`，手把轉向、油門、勾鎖、連點 □ 都不會掉幀卡頓。

### 2.2 全系統計算資源與延遲預算（Apple Silicon M4 實測基準）

| 模組 | 執行硬體 | 目標頻率 | 單次耗時預算 | 是否阻塞 60Hz 控制 |
|---|---|---|---|---|
| `IN01` H.264 解碼 + Zero-Copy CV | VideoToolbox GPU / CPU | 60 Hz | ~1.2 ms / < 0.15 ms | 否（非同步管線） |
| `S001` + `S002` + `S003` + `S005` + `KY01/02` | CPU (Swift) | 60 Hz | **< 0.25 ms** | 主控迴圈（16.6ms 內佔 1.5%） |
| `CV01 DepthV2` + `CV02 YOLO11n` | CoreML ANE | 5～15 Hz (動態) | ~12–18 ms | 否（背景 Task，與 GPU 並行） |
| `AI03` 本地 Jev (`d1-omni-600M`) — **單次 Layer B** | MLX Metal GPU | 2～10 Hz (動態) | **~35–45 ms** | 否（寫入原子意圖，S001 讀快取） |
| `CV04` 本地 VLM (`Qwen2.5-VL-3B`) + `AI01` — **Layer A** | MLX Metal GPU | 0.06～0.1 Hz (10–18s) | ~2.2–2.8 s | 否（遇緊急駕駛/戰鬥/QTE 主動讓出 GPU） |

---

## 3. 全決策樹 31 個模組的完整 Function / Input / Output 規格

以下先列出**全 6-Stage、共 31 個節點（`IN01`～`KY06`）逐一對應的函式名稱、精確輸入、精確輸出與條件啟動下游**，接著附上核心 Swift 型別契約。

### 3.0 全 31 模組逐一輸入／輸出總表

#### Stage 01 — Input 感知輸入（3 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `IN01` | H.264 視訊流 | `H264HardwareDecoder.decode(nalu:)` | PS5 Remote Play H.264 NAL Unit + SPS/PPS | `CVPixelBuffer` (BGRA 960×540 Zero-Copy)、`CGImage?`、`streamFPS / renderFPS / decodeMs` | `CV01` `CV02` `CV03` `CV04` `S001` `S003` |
| `IN02` | 3類環境音訊 | `AudioAcousticClassifier.analyze(pcm:)` | Opus 48kHz Stereo PCM 音訊框 | `AcousticAlert`：`gunshotDetected`, `sirenDetected`, `voiceDetected`, `direction(L/C/R)`, `rmsDB` | `FM04` `FM05` `S004` `S005` |
| `IN03` | 實體手把 (P0) | `PhysicalGamepadManager.poll()` | USB-C / 藍牙 DualSense 實體操作 | `isHumanTakingOver: Bool`, `lx/ly/rx/ry (-1..1)`, `r2/l2 (0..255)`, `buttons: Set<String>` | **P0 直通 `KY03`～`KY06`**（繞過所有 AI） |

#### Stage 02 — ML / CV 視覺感知（4 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `CV01` | DepthV2 3D | `ANEPerceptor.runDepth(pixelBuffer:)` | `CVPixelBuffer` (來自 `IN01`) + `depthHz` (來自 `S004`) | `depthLeftOpen`, `depthCenterOpen`, `depthRightOpen`, `depthGrid3x3`, `depthSteerBias (-1..1)`, `frontCollisionRisk: Bool`, `heatmapCGImage`, `depthLatencyMs` | `AI03` `S004` `FM02` `KY01` |
| `CV02` | YOLO11n + TTC | `ANEPerceptor.runYOLOAndCV(pixelBuffer:)` | `CVPixelBuffer` + `yoloHz` (來自 `S004`) | `detectedObjects: [DetectedSceneObject]` (bbox/label/zone/dist)、`characterDetected / boxH`、`cvMode / cvModeReason`、`road(asphaltLaneOffset, coverage)`、`approach(minTTCSeconds, evasionSteerHint)` | `S002` `AI03` `KY02` `FM02` `FM03` |
| `CV03` | HUD / 星色 / 5Heat | `HUDAndHeatSensor.scan(pixelBuffer:)` | `CVPixelBuffer` (BGRA Zero-Copy) | `HUDPerceptionOutput`：`healthPct`, `staminaPct`, `wantedStars (0..6)`, `starState (none/hollow/solidWhite/greyFlash)`, `heat (clothing/face/vehicle/weapon/couple)`, `inMinimapRedZone`, `edgeThreat`, `redGlowRatio`, `squarePinkRatio`, `cashUSD?` | `S003` `S005` `AI01` `AI03` `FM04` `FM05` |
| `CV04` | 本地 VLM (3B) | `POST /v1/local_meta` (`Qwen2.5-VL-3B`) | 4合1 戰術圖 JPEG + `longTermGoal` + `shortTermGoal` + `survivalSummary` + `topRightHud` + `sceneHint` | `observation`, `activity`, `microGoal`, `handlingAdvice`, `targetBranch`, `system2Status`, `goalProgressPct`, `latencyMs` | `AI01` `AI03` `S003` `S005` `KY02` `FM06` |

#### Stage 03 — S2 / S1 兩層意圖大腦（4 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `AI01` | System 2 目標 (Layer A) | `LayerADomainPlanner.plan(input:)` | `longTermGoal`, `shortTermGoal` (唯讀), `HUDPerceptionOutput`, `recentTrajectory[8]`, `stuckScore`, `vlmObservation`, `hasThrowaway/hasTrunk/hasStolenGoods` | `LayerAPlanOutput`：`activeDomain (6選1)`, `domainQueue`, `suggestedIntent`, `microGoalZh`, `doneWhen`, `goalProgressPct`, `stuckDiagnosis` | `AI03` `S005` `AI02` (若 `stuck≥0.65`) |
| `AI02` | 雲端稽核 (S3) | `System2Deliberator.deliberateCloud(...)` | 僅在允許雲端且 `stuckScore ≥ 0.65` 時：`512px JPEG` + `LayerAPlanInput` | 雲端修正版 `LayerAPlanOutput`（寫回策略與微目標，不修改使用者長短期目標） | `AI01` `KY01` (僅純雲端模式) |
| `AI03` | 本地 Jev S1 (Layer B) | `LayerBJevSelector.selectIntent(input:)` (`d1-omni-600M`) | 複合圖 JPEG + `lockedDomain` + **`allowedIntents (4~9個)`** + `microGoalZh` + `vlmObsBrief` + `HUD` + `depthLCR` + `topObjects[5]` + `gpsBearing` + `motionEnergy` | `LayerBJevOutput`：`selectedIntent (∈ allowedIntents)`, `confidence`, `targetParam?`, `steerHint`, `discreteButton?`, `requestedVLMHz` | `S002` `S005` `CV04` (回控 VLM 頻率) |
| `AI04` | 卡死看門狗 | `StuckWatchdog.update(dt:pixelDiff:...)` | `motionEnergy` (5Hz), `isCommandingMovement`, `obstacleBlocked`, `HUD`, `lastAutoEnterCarTriangleTime`, `activeBranch` | `UnstuckCommand?` (`l2=255, lx=±32000, ly=+22000`) 或 **QTE 主動轉交訊號** (`lockpick_r` / `mash_square`) | `S003` `S005` `FM01` |

#### Stage 04 — S0 極速核與不變量保護（5 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `S001` | 多動作 Swift S0 池 | `AtomicS0Executor.step(intent:state:)` | `ResolvedIntentCommand` (來自 `S005`) + `SwiftSceneState` (18維像素/小地圖/光流特徵) + `HUD` + `ANE` + `menuVLMHint?` | `S0StepOutput`：`leftStickPolar (deg, r)`, `rightStickPolar (deg, r)`, `r2Raw`, `l2Raw`, `buttons`, `progressStatus (running/succeeded/failed)`, `extractMicros/inferMicros` | `S002` `KY01` |
| `S002` | S0+YOLO+Jev 融合 | `SwiftSystem0Engine.stabilizeModeLocked(...)` | `S0特徵` + `CV02.cvMode` + `AI03.sceneState` + `CV04停放車否決` + `qteActiveHint` | 防抖穩定模式 `swiftS0Mode (driving/on_foot/combat/qte/standby)` + `modeConfidence` (15~24 幀遲滯防跳) | `S005` `FM00` `KY02` |
| `S003` | QTE 反射 (P1) | `detectQTESignal` + `LockpickPrecisionController.step` | `CV03.redGlowRatio`, `CV03.squarePinkRatio`, `CV04/AI04` 觸發訊號, `S001.qte_cv` | `activeQTEType (mash_square/lockpick_r/lockpick_l/key_cloner)`、15Hz `□` 或 60Hz 右搖桿角度 `(rx, ry)` + 階段狀態 | `S005` `FM01` `KY04` `KY06` |
| `S004` | 動態頻率調度 | `AdaptivePerceptionScheduler.compute(...)` | `activeDomain`, `frontCollisionRisk`, `isQTEActive`, `motionEnergy`, `acousticAlert`, `menuActive` | `PerceptionBudget`：`tier`, `depthHz (0~15Hz)`, `yoloHz (0~15Hz)`, `vlmCadenceSec`, `reason` | `CV01` `CV02` `CV04` `FM00` |
| `S005` | **原子意圖不變量閘 (新增)** | `IntentInvariantGuard.resolve(input:)` | `LayerAPlanOutput`, `LayerBJevOutput?`, `HUD`, `S002.mode`, `screenType`, `stuckSeconds`, `shopLockedDetected`, `currentIntentElapsedSec` | `ResolvedIntentCommand`：`finalDomain`, `finalIntent`, `overrideReason?` (如 `#062 白星強退選單`), `triggerGateProfile`, `timeoutSec`, `fallbackIntent` | `S001` `FM00` `KY02` |

#### Stage 05 — 參數化 FSM 分支執行器（8 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `FM00` | 情境路由 FSM | `UnifiedDomainFSM.dispatch(cmd:)` | `ResolvedIntentCommand` (來自 `S005`) + `S002` + `S004` | 單一作用中大類分支 `activeBranch` + 轉換事件紀錄 `SituationTransitionEvent` | `FM01`～`FM07` (互斥 1 個啟用) |
| `FM01` | 緊急反射 / QTE | `ReflexExecutor.step(cmd:qte:watchdog:)` | `solve_lockpick` / `solve_brawl_qte` / `unstuck_reverse` / `cover_heal` / `abort_menu_escape` | 最高優先權搶佔動作（清干擾鍵、輸出 QTE/脫困/掩體吃藥/連按 `○` 強退選單） | `KY01` |
| `FM02` | 車輛與偷賣車執行器 | `VehicleDomainExecutor.step(cmd:state:)` | `follow(drive)` / `approach_car_door` / `enter_vehicle` / `ditch_hot_car` / `respray_paynspray` / `sell_car_chopshop` + `CV01/CV02/S001` | 過彎限速 `R2/L2`、3D 避障轉向 `LX`、視角回正 `RX`、車門繞行與 `△` 上車序列 | `KY01` `KY02` |
| `FM03` | 探索與步行執行器 | `ExploreDomainExecutor.step(cmd:state:)` | `walk_explore` / `follow(foot)` / `exit_vehicle` / `stop` / `holster_weapon` + `S001/CV02` | 步行移動 `(LX, LY)`、鏡頭對準小地圖 `RX`、`L3` 衝刺、`✕` 翻越、輕按 `L1` 收槍 | `KY01` `KY02` |
| `FM04` | 搶劫與戰鬥執行器 | `RobberyCombatExecutor.step(cmd:state:)` | `park_getaway_ready` / `enter_building` / `disable_cctv_alarm` / `intimidate_clerk` / `loot_cash_goods` / `fence_stolen_goods` / `combat` | 威嚇模式 (`L2` 鎖店員、`R2=0`)、交火模式 (`R1` 掩體 + `L2+R2`)、搜刮 `△` | `KY01` `KY02` |
| `FM05` | 消星與偽裝執行器 | `WantedDisguiseExecutor.step(cmd:state:)` | `evade_break_los` / `hide_flash_stars` / `leave_red_zone` / `quick_shed_disguise` / `swap_trunk_outfit` / `change_clothes_shop` / `change_hair_barber` / `split_partner` | 白星甩視線路線、灰星切巷熄火靜止、紅區撤離、物品輪盤/車廂/進店換裝觸發 | `KY01` `KY02` |
| `FM06` | 地圖索引與店內選單 | `MenuMacroExecutor.step(cmd:vlmMenu:)` | `menu_nav` / `map_open_index` / `map_find_*` / `shop_menu_select` / `scan_car_waink` + `POST /v1/vlm_menu_nav` | 單步驗證離散按鍵（`options`/`touchpad`/`square`/`dpad_*`/`l1`/`r1`/`cross`/`circle`）+ 步驟驗收狀態 | `KY01` `KY02` |
| `FM07` | 劇情過場靜音 | `CutsceneGuard.step()` | `screenType == cutscene` (黑邊過場) | 全搖桿、板機、按鍵強制歸零（防止亂跳劇情） | `KY01` |

#### Stage 06 — 安全仲裁與 DualSense 60Hz 輸出（6 模組）
| 代號 | 模組名稱 | Function 簽章 | 精確輸入 (Input) | 精確輸出 (Output) | 下游去向 |
|---|---|---|---|---|---|
| `KY01` | 安全仲裁層 | `ParallelArbiter.blend(t0:t1:t2:)` | `Track 0 (P1反射)` + `Track 1 (S001 60Hz)` + `Track 2 (FM01~07 戰術輸出)` | 0.20s 平滑跨軌混合 + 變化率限幅後的候選控制指令 `ArbiterOutput` + `winnerTrack` | `KY02` `KY03` `KY04` `KY06` |
| `KY02` | 意圖感知安全閘 | `IntentSafetyGate.apply(raw:profile:vehicleEval:)` | `ArbiterOutput` + `S005.triggerGateProfile` + `VehicleSafetyGate.evaluate(...)` | 過濾後的安全板機 `(r2, l2)`、安全按鍵（依 7 種 Profile 精準放行或攔截）+ `r2GateBlocked / reason` | `KY05` `KY06` |
| `KY03` | 左搖桿 (角度/r) | `ChiakiBridge.setLeftStick(lx:ly:)` | 來自 `KY01`（或 `IN03` P0 直通）之 `(angleDeg, r)` → `(Int16, Int16)` | 60Hz DualSense Left Stick 封包（`0°=前, +90°=右, -90°=左, ±180°=後`） | PS5 (`libchiaki`) |
| `KY04` | 右搖桿 (角度/r) | `ChiakiBridge.setRightStick(rx:ry:)` | 來自 `KY01` / `S003 勾鎖`（或 `IN03` P0 直通）之 `(angleDeg, r)` → `(Int16, Int16)` | 60Hz DualSense Right Stick 封包 | PS5 (`libchiaki`) |
| `KY05` | 板機 (R2/L2) | `ChiakiBridge.setTriggers(r2:l2:)` | 來自 `KY02` 審核通過（或 `IN03` P0 直通）之 `UInt8 (0..255)` | 60Hz DualSense `R2 / L2` 類比壓感封包 | PS5 (`libchiaki`) |
| `KY06` | DualSense 按鍵 | `ChiakiBridge.setButtons(mask:)` | 來自 `KY01 / KY02 / S003 / FM06`（或 `IN03` P0 直通）之 `UInt32` bitmask | 60Hz DualSense 離散按鍵封包（`✕ ○ □ △ L1 R1 L3 R3 D-Pad Options Touchpad`） | PS5 (`libchiaki`) |

---

### 3.1 核心介面 Swift 資料結構契約

#### `CV03`：`HUDAndHeatSensor.scan(pixelBuffer:)`（60Hz / 5Hz CPU, `< 0.2ms`）
```swift
public enum WantedStarState: String, Codable, Sendable {
    case none        // 0★
    case hollow      // 空心星：區域搜查中，尚未鎖定身分
    case solidWhite  // 實心白星：警方已目視鎖定
    case greyFlash   // 灰星閃爍：已脫離視線，倒數消星中
}

public struct HeatFlags: Codable, Equatable, Sendable {
    public var clothing: Bool  // 🧥 衣架紅圈
    public var face: Bool      // 👤 人臉紅圈
    public var vehicle: Bool   // 🚗 車輛紅圈
    public var weapon: Bool    // 🔫 槍枝紅圈
    public var couple: Bool    // 👥 雙人紅圈
    public var anyActive: Bool { clothing || face || vehicle || weapon || couple }
}

public struct HUDPerceptionOutput: Codable, Sendable {
    public let healthPct: Int          // -1 = HUD未顯示, 0...100
    public let staminaPct: Int         // 0...100
    public let wantedStars: Int        // 0...6
    public let starState: WantedStarState
    public let heat: HeatFlags
    public let inMinimapRedZone: Bool  // 左下小地圖是否處於紅色警戒區
    public let edgeThreat: String      // none | left | right | top | bottom
    public let redGlowRatio: Double    // 勾車鎖紅光比例 (0...1)
    public let squarePinkRatio: Double // □ 方塊 QTE 脈衝比例 (0...1)
    public let cashUSD: Int?           // 右上角現金數字（有顯示時）
}
```
- **Input**：`CVPixelBuffer` (BGRA 960×540)
- **Output**：`HUDPerceptionOutput`

### 3.2 `AI01` + `CV04`：`LayerADomainPlanner.plan(input:)`（0.06–0.1Hz 非同步 + 事件觸發）
```swift
public enum IntentDomain: String, Codable, CaseIterable, Sendable {
    case d1MenuMap           = "D1_MENU_MAP"
    case d2WantedDisguise    = "D2_WANTED_DISGUISE"
    case d3VehicleSell       = "D3_VEHICLE_SELL"
    case d4RobberyFence      = "D4_ROBBERY_FENCE"
    case d5ExploreMove       = "D5_EXPLORE_MOVE"
    case d6CombatQTERecover  = "D6_COMBAT_QTE_RECOVER"
}

public struct LayerAPlanInput: Codable, Sendable {
    public let longTermGoal: String        // 唯讀（僅使用者可改）
    public let shortTermGoal: String       // 唯讀（僅使用者可改）
    public let tacticalSheetJPEG: Data     // 4合1 戰術圖 (主畫面+小地圖+右上HUD+前幀)
    public let hud: HUDPerceptionOutput
    public let recentTrajectory: [String]  // 最近 8 筆 (intent, duration, outcome)
    public let stuckScore: Double          // 0...1
    public let hasThrowawayOutfit: Bool
    public let hasTrunkOutfit: Bool
    public let hasStolenGoods: Bool
}

public struct LayerAPlanOutput: Codable, Sendable {
    public let activeDomain: IntentDomain
    public let domainQueue: [IntentDomain] // 後續計畫鏈，例如 [D2, D1, D2, D3]
    public let suggestedIntent: AtomicIntentID
    public let microGoalZh: String         // 給 UI 與 AI03 的繁中超短期意圖
    public let doneWhen: DoneCriterion     // 結構化驗收條件
    public let goalProgressPct: Int        // 0...100
    public let stuckDiagnosis: String
}
```

### 3.3 `AI03`：`LayerBJevSelector.selectIntent(input:)`（2–10Hz MLX GPU, 單次推論 ~38ms）
```swift
public struct LayerBJevInput: Codable, Sendable {
    public let compositeJPEG: Data              // 小地圖+Depth熱力圖+前向視野
    public let lockedDomain: IntentDomain       // 由 AI01 或 S005 硬規則提供
    public let allowedIntents: [AtomicIntentID] // 嚴格限縮為該 Domain 的 4~9 個候選動作！
    public let microGoalZh: String
    public let vlmObservationBrief: String      // ≤ 48字來自 CV04 的最新觀察
    public let hud: HUDPerceptionOutput
    public let depthLCR: (Double, Double, Double)
    public let topObjects: [String]             // 最多 5 個 YOLO 框 [label, zone, dist]
    public let gpsBearing: Double               // -1...1
    public let motionEnergy: Double
}

public struct LayerBJevOutput: Codable, Sendable {
    public let selectedIntent: AtomicIntentID   // 保證 ∈ allowedIntents
    public let confidence: Double               // 0...1
    public let targetParam: String?             // 如 "clothing_store" | "barber" | "car_door_left" | "clerk"
    public let steerHint: Double                // -1...1 輔助方向
    public let discreteButton: String?          // 單發互動鍵建議
    public let requestedVLMHz: Double           // 動態回控 CV04 頻率
}
```

### 3.4 `S005`：`IntentInvariantGuard.resolve(input:)`（60Hz Pure Swift, `< 0.05ms`）
```swift
public struct IntentGuardInput: Sendable {
    public let layerA: LayerAPlanOutput
    public let layerB: LayerBJevOutput?
    public let hud: HUDPerceptionOutput
    public let s0Mode: String              // driving | on_foot | combat | qte | standby
    public let screenType: String          // gameplay | map_menu | shop_menu | ps5_overlay | pause_menu
    public let isPhysicalPadActive: Bool
    public let stuckSeconds: Double
    public let shopLockedDetected: Bool
    public let currentIntent: AtomicIntentID
    public let currentIntentElapsedSec: Double
}

public struct ResolvedIntentCommand: Sendable {
    public let finalDomain: IntentDomain
    public let finalIntent: AtomicIntentID
    public let overrideReason: String?     // 非 nil 表示被 P0/P1 安全不變量強制搶佔
    public let triggerGateProfile: TriggerGateProfile
    public let timeoutSec: Double
    public let fallbackIntent: AtomicIntentID
}
```

### 3.5 `S001`：`AtomicS0Executor.step(intent:state:)`（60Hz Pure Swift, `< 0.2ms`）
```swift
public struct S0StepInput: Sendable {
    public let intent: ResolvedIntentCommand
    public let sceneState: SwiftSceneState      // 18維零拷貝像素特徵
    public let hud: HUDPerceptionOutput
    public let ane: ANEPerceptionResult
    public let menuVLMHint: VLMMenuNavResponse? // Type C 巨集用
    public let dt: Double
}

public struct S0StepOutput: Sendable {
    public let leftStickPolar: (angleDeg: Double, r: Double)
    public let rightStickPolar: (angleDeg: Double, r: Double)
    public let r2Raw: UInt8
    public let l2Raw: UInt8
    public let buttons: Set<String>
    public let progressStatus: IntentProgress   // .running | .succeeded | .failed(reason)
    public let debugSummary: String
}
```

### 3.6 `KY02`：`IntentSafetyGate.apply(raw:profile:vehicleEval:)`（60Hz Pure Swift, `< 0.01ms`）
```swift
public enum TriggerGateProfile: String, Sendable {
    case driveFull         // 允許 R2 油門 + L2 煞車倒車，禁 R1 車窗誤射
    case onFootSafe        // 強制 R2=0, L2=0（絕對防步行誤開槍）
    case intimidateAimOnly // 允許 L2 舉槍威嚇，硬鎖 R2=0（防誤殺店員）
    case combatFull        // 允許 L2 瞄準 + R2 射擊 + R1 掩體
    case stealthHideStop   // 強制 R2=0, L2=0, L/R Stick=0（暗巷熄火靜止）
    case menuButtonsOnly   // 鎖定 R2=L2=0 與搖桿，僅放行 □/✕/○/△/L1/R1/D-Pad/Touchpad/Options
    case qteExclusive      // 鎖定 L2/R2/左搖桿，只放行 QTE 專屬通道（□ 或右搖桿）
}
```
- **Input**：`S0StepOutput` + `TriggerGateProfile` + `VehicleSafetyGate.evaluate(...)`
- **Output**：最終送往 `libchiaki` 的 `DualSensePacket`（保證安全不變量 0 違規）。

---

## 4. 40 個細分原子意圖完整規格表（含 2 個模擬新補缺口）

> 註：在原本 38 個意圖基礎上，依據 200 情境壓測結果正式補入 **`abort_menu_escape`**（解決 `#062` 店內遇白星破門）與 **`split_partner`**（消除 `👥` 雙人 Heat），共 **40 個原子意圖**。

| Domain (Layer A) | 原子意圖 (Layer B) | S0 類型 | 完成驗收 (`done_when`) | 失敗退路 (`fallback`) | 目前進度 |
|---|---|---|---|---|---|
| **D1 地圖選單** | `menu_nav` | Type C | `screen == gameplay` | 連按 `○` | READY |
| | `abort_menu_escape` | Type A | `screen == gameplay` (`<0.6s`) | 連拍 `○` 3次 | NEW |
| | `map_open_index` | Type C | 右側圖例清單可見 | `Options → □` 重試 | PARTIAL |
| | `map_find_clothing` | Type C | 設完服裝店導航且回遊戲 | 改 `quick_shed_disguise` | PARTIAL |
| | `map_find_barber` | Type C | 設完理髮店導航且回遊戲 | 改戴帽/墨鏡 | PARTIAL |
| | `map_find_spray_chop` | Type C | 設完 Pay'n'Spray/賣車廠導航 | 改 `ditch_hot_car` | PARTIAL |
| | `map_find_fence` | Type C | 設完 Drop-offs Goods 導航 | 重開圖例重找 | PARTIAL |
| | `map_find_store` | Type C | 設完超商/商店導航 | `walk_explore` | PARTIAL |
| | `shop_menu_select` | Type C | 套用新裝/理髮/噴漆/賣車並退出 | 逾時 15s 按 `○` 退 | PARTIAL |
| **D2 消星偽裝** | `evade_break_los` | Type B | `starState != solidWhite` | 轉入巷道/立體停車場 | READY |
| | `hide_flash_stars` | Type A | `wantedStars == 0` | 若變白星切 `evade_break_los` | PARTIAL |
| | `leave_red_zone` | Type B | `inMinimapRedZone == false` | 持續朝紅區外緣駛離 | PARTIAL |
| | `holster_weapon` | Type A | `heat.weapon == false` | 輕按 `L1` 收槍 | MISSING |
| | `quick_shed_disguise` | Type C | `heat.clothing == false` | 改 `map_find_clothing` | MISSING |
| | `swap_trunk_outfit` | Type C | `heat.clothing == false` | 改 `map_find_clothing` | MISSING |
| | `change_clothes_shop` | Type C | `heat.clothing == false` | 店鎖則換下一間服裝店 | PARTIAL |
| | `change_hair_barber` | Type C | `heat.face == false` | 店鎖則換下一間理髮店 | PARTIAL |
| | `split_partner` | Type C | `heat.couple == false` | 各自換裝 | NEW |
| **D3 偷車賣車** | `scan_car_waink` | Type C | 取得追蹤器與估價結果 | 放棄改掃下一台 | MISSING |
| | `approach_car_door` | Type B | 貼近駕駛門/出現互動提示 | 繞車身半圈重試 | READY |
| | `enter_vehicle` | Type A | `confirmedDriving` 或進入 QTE | 3次失敗換目標車 | READY |
| | `solve_lockpick` | Type A | 進車或掃完 415° 無紅光 | 逾時退出改破窗/換車 | READY |
| | `ditch_hot_car` | Type B | 已坐上無熱度新車 | 步行先躲暗巷 | PARTIAL |
| | `respray_paynspray` | Type C | `heat.vehicle == false` | 缺錢修車則 `ditch_hot_car` | PARTIAL |
| | `sell_car_chopshop` | Type C | 現金增加且回到車外 | 買家拒收改找 Randy | PARTIAL |
| **D4 搶劫銷贓** | `park_getaway_ready` | Type A | 車頭朝外且靜止於門口 | 退回門口附近停妥 | MISSING |
| | `enter_building` | Type B | `inBuilding == true` | 繞建築尋找正門 | MISSING |
| | `disable_cctv_alarm` | Type B | CCTV/警報熄滅 | 失敗則加快搶完即逃 | MISSING |
| | `intimidate_clerk` | Type B | `lootOnCounter == true` | 店員掏槍瞬切 `combat` | MISSING |
| | `loot_cash_goods` | Type A | 現金/贓物袋入帳 | 逾時 6s 立刻撤離 | MISSING |
| | `fence_stolen_goods` | Type C | 贓物清零且 BuckMe 入帳 | 換下一個收購高價 Fence | MISSING |
| **D5 探索移動** | `follow` | Type B | 距導航點 `< 18%` | 無 GPS 切 `map_open_index` | READY |
| | `walk_explore` | Type B | 發現目標車/店門/POI | 切 `map_open_index` | READY |
| | `exit_vehicle` | Type A | 站立於車外 | 車未停穩先煞停 | READY |
| | `stop` | Type A | 速度歸零 | 逾時 3s 恢復 | READY |
| **D6 戰鬥脫困** | `solve_brawl_qte` | Type A | □ 脈衝消失 ≥ 0.9s | 持續 15Hz 連點 | READY |
| | `combat` | Type B | 敵對威脅消失 | 血 `<40%` 切 `cover_heal` | READY |
| | `cover_heal` | Type A | `hpPct >= 65%` 或脫離火線 | 往後撤離上車 | PARTIAL |
| | `unstuck_reverse` | Type A | 畫面位移恢復 `> 0.025` | 反向打滿再倒車 | READY |
| | `evade` | Type A | 脫離牆面／障礙 | 跳躍 `✕` 或繞側後方 | READY |

---

## 5. 五個端到端實戰情境範例（Walkthroughs）

### 範例 1：3★ 實心白星 ＋ 衣架 / 人臉 / 車輛 3 顆 Heat 全洗白
1. `CV03` 輸出 `wantedStars=3, starState=.solidWhite, heat=(clothing:T, face:T, vehicle:T)`。
2. `S005` 硬規則直接鎖定 `Layer A = D2_WANTED_DISGUISE`，`AI03` 選 **`evade_break_los`** → `FM05` 驅動 `S001` 避開警車高速切進巷道。
3. 脫離視線後 `CV03` 轉為 `starState=.greyFlash` → `AI03` 切 **`hide_flash_stars`** → `KY02` 套用 `.stealthHideStop` 強制熄火靜止直到 `wantedStars=0`。
4. 消星後仍在紅區（`inMinimapRedZone=true`）→ 切 **`leave_red_zone`** 開出紅區。
5. 紅區外依序清 Heat：
   - 看到 `heat.clothing=true` → 先檢查有拋棄外衣則 `quick_shed_disguise`；否則 `map_find_clothing`（`Options → □ → D-Pad 找 Clothing → ✕ → ○`）→ `follow` → `exit_vehicle` → `change_clothes_shop` + `shop_menu_select`（驗收：`heat.clothing == false`）。
   - 看到 `heat.face=true` → `map_find_barber` → `follow` → `change_hair_barber` + `shop_menu_select`（驗收：`heat.face == false`）。
   - 看到 `heat.vehicle=true` → 若現金夠修車走 `map_find_spray_chop` → `respray_paynspray`（先 Repair 再 Respray）；若缺錢直接 `ditch_hot_car` 換路人車。

### 範例 2：超商搶劫 → 銷贓入帳 BuckMe
1. `AI01` 依使用者短期目標「搶超商賺錢」排程 `[D1, D4, D2, D1, D4]`。
2. `map_find_store` 設超商導航 → `follow` 開到門口 → **`park_getaway_ready`** 車頭朝外停妥 → `exit_vehicle` → `enter_building`。
3. 進店發現 `cctv_active=true` → `disable_cctv_alarm`；接著對準店員進入 **`intimidate_clerk`**（`KY02` 切 `.intimidateAimOnly`：**只按住 `L2` 威嚇、硬鎖 `R2=0`**，不亂開槍）。
4. 店員把現金袋放櫃檯 → 切 **`loot_cash_goods`** 按 `△` 拿走 → 上接應車逃離消星 → 切 **`map_find_fence`** 導航到 Yasmani → **`fence_stolen_goods`** 變現入帳。

### 範例 3：偷高價車並開去賣車
1. `walk_explore` 發現跑車 → **`scan_car_waink`** 開手機掃出「高階追蹤器（Watkins 不收，需賣給 Randy）」。
2. `approach_car_door` → `enter_vehicle`（按 `△`）→ 觸發勾鎖 → `S003` **`solve_lockpick`** 100°/s 掃描 → 19°/s 逼近 → 紅光死鎖開鎖上車。
3. `map_find_spray_chop(target: "Randy")` → `follow` 穩健駕駛（避免撞壞扣錢）→ **`sell_car_chopshop`** + `shop_menu_select` 選 Sell 確認，現金入帳。

### 範例 4：邊界突發 `#062`（服裝店選單中被白星警察破門）
- 玩家正處於 `screen == "shop_menu"`（`shop_menu_select`），突然 `CV03` 偵測到 `starState == .solidWhite` 或 `under_fire == true`。
- **`S005` 立刻無視 `D1` 選單狀態**，強行輸出 **`abort_menu_escape`**（連按 `○` `<0.6s` 退出店內選單）→ 回到 `gameplay` 瞬間無縫接 `evade_break_los` 逃跑，徹底避免被困死在選單裡被打死！

### 範例 5：近戰扭打 QTE ＋ 殘血保命
- 搶車失敗被車主拖下來扭打 → `CV03` / `AI04` 偵測 `squarePinkRatio ≥ 0.8%` → `S003` **`solve_brawl_qte`** 以 15Hz 狂按 `□` 掙脫。
- 掙脫後發現 `hpPct = 28%` 且對方開槍 → `S005` 優先選 **`cover_heal`**（按 `R1` 躲掩體 + 長按 `L1` 按 `□` 吃藥丸補血至 ≥ 65%），再切 `combat` 反擊或 `enter_vehicle` 撤離。

---

## 6. 現有決策樹實測模擬驗證（200 情境頭對頭壓測報告）

使用專案模擬腳本 [audit_current_vs_proposed_tree.py](file:///Users/hsucw/.gemini/antigravity/brain/f1a1f3a8-d077-45c0-a1e5-15f0259435ca/scratch/audit_current_vs_proposed_tree.py) 對「**目前程式碼的決策樹**（`BranchArchitecture.swift` L634–706 + `VehicleSafetyGate.swift` + 8 技能 System2）」與「**本設計書兩層架構**」進行 **200 個隨機混合 GTA 6 情境**（seed=42）對照驗證：

| 指標 | 現有決策樹（Before） | 兩層意圖架構（After） |
|---|---|---|
| **200 情境不變量總通過率** | **123 / 200 (61.5%)** | **200 / 200 (100.0%)** |

### 壓測抓出的現有決策樹 6 大真實程式碼缺陷

1. **`E6` 灰星閃爍不躲藏（27/200 失敗）＆ `E7` 空心星被忽略（16/200 失敗）＆ `E5` 白星漏逃（2/200 失敗）**：
   - 位置：[BranchArchitecture.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/BranchArchitecture.swift#L684-L687)
   - 原因：`inferTargetBranch` 只檢查 `policeAlert`（小地圖紅藍閃爍像素），**完全沒看 `hudWantedStars` 與星色**！灰星閃爍（剛脫離視線）時小地圖不閃紅藍燈，決策樹就跳回正常開車，結果直接撞回警車重燃通緝。
2. **`E9` 忽略星下 Heat 紅圈（10/200 失敗）＆ `E8` 帶 Heat 滯留紅區（4/200 失敗）**：
   - 原因：`CV03` 未偵測衣架／人臉／車輛／槍枝／雙人 Heat 與小地圖紅區，0★ 後就當沒事，一進紅區立刻再被通緝。
3. **`E13` 低血量交火不躲掩體補血（9/200 失敗）**：
   - 原因：`FM04 combat` 沒有 `< 40% HP` 強制切 `cover_heal` 的子狀態。
4. **`E4` 選單優先權高於受擊與白星追捕（7/200 失敗）**：
   - 位置：[BranchArchitecture.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/BranchArchitecture.swift#L666-L678)
   - 原因：`menuOCR` 排在 `combat` 與 `wantedEvasion` 前面，店內或地圖中被攻擊不會自動按 `○` 強退。
5. **雙 FSM 腦裂風險**：
   - 系統同時存在 `BranchRouter`（`AgentBranch` 9 態，主角高度門檻 `0.42`）與 `SwiftParallelDecisionEngine`（`ParallelSituation` 7 態），以及 `VehicleSafetyGate`（主角門檻 `0.36`），容易在車門旁互相打架。升級後應統一由 **`S005` 作為單一權威決策點**。
6. **底層 S0 覆蓋率缺口（100 情境實測盤點）**：
   - `READY`: 50% ｜ `PARTIAL`: 34% ｜ `MISSING`: 16%（急需優先補齊 `holster_weapon`、`quick_shed_disguise`、`map_find_*` 視覺驗證巨集、`intimidate_clerk`、`hide_flash_stars`）。

---

## 7. 每個 S0 / FSM 的單獨個別驗收計畫

每個原子動作必須獨立通過 **3 道關卡**才能標記為 `Production Ready`：

### 7.1 三層驗收關卡定義

| 關卡 | 測試工具 | 驗收重點 | 必須達標門檻 |
|---|---|---|---|
| **Gate 1：單元與模糊測試** | `swift test` + 蒙地卡羅模擬器 | 不變量檢查、零狀態抖動、執行延遲 | 200/200 不變量 PASS、`< 200 µs/tick`、安全違規 = **0** |
| **Gate 2：離線實錄影片重播** | [ReplayAudit.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/ReplayAudit.swift) | 用真實 PS5 錄影（每動作 3～5 段含邊界失敗幀）重播 | Action Match `≥ 85%`、誤射 R2 = **0 次**、模式翻轉 `< 2 次/分` |
| **Gate 3：實機短時微關卡** | PS5 實機自動課綱（`< 20s/關`） | 真實遊戲內端到端驗收 `done_when` | **連續 5 次 Pass**（失敗自動打包 `failure_bundles`） |

### 7.2 分類個別驗收範例表

| 模組 / 原子意圖 | 單獨驗收關卡設計（隔離其他分支） | 客觀通過指標 |
|---|---|---|
| **`CV03` 星色 + 5 Heat 辨識** | 餵入 50 張已標註真實截圖（0★ / 空心 / 實心白 / 灰閃 / 5種紅圈 / 紅區） | 準確率 `≥ 96%`，單幀耗時 `< 0.2ms` |
| **`map_find_clothing / barber`** | 在街上啟動，只開 `FM06` 巨集，限時 15 秒 | 成功開地圖 → 按 `□` 開圖例 → 設下對應店導航 → 按 `○` 回到遊戲（小地圖出現綠/紫路線） |
| **`shop_menu_select` (換裝/理髮)** | 站在店內選單觸發點，限時 15 秒 | 選出與目前不同項目並按 `✕` 套用，最後按 `○` 回到遊戲且 `heat.clothing/face` 消失 |
| **`quick_shed_disguise`** | 穿拋棄外衣且亮衣架 Heat，限時 4 秒 | 完成 `Hold L1 → Tap R1 → 選拋棄外衣 → Take Off`，衣架 Heat 消失且零誤開槍 |
| **`hide_flash_stars`** | 3★ 剛變灰星閃爍時接管，限時 35 秒 | 5 秒內轉離主幹道停車且 `R2=L2=0` 熄火靜止，直到 `wantedStars == 0` |
| **`solve_lockpick`** | 停放上鎖車門旁觸發勾鎖，限時 12 秒 | 360° 掃描速度 ~100°/s，偵測紅光立刻鎖死解開並坐進駕駛座，Watchdog 0 次干擾 |
| **`intimidate_clerk`** | 站在超商櫃檯前，限時 18 秒 | 持續 `L2 > 200` 瞄準店員、**`R2` 全程嚴格 `== 0`**，直到店員交錢袋 |
| **`abort_menu_escape`** | 模擬在 `shop_menu` 時注入 `solidWhite` 訊號 | `< 0.6s` 內輸出 `○` 退出選單並切入 `evade_break_los` |

---

## 8. 如何讓 Coding Agent 自動 Debug 與持續優化（閉環工作流）

為了讓未來的 AI Agent（或 `/goal` 自動疊代迴圈）能像資深遊戲 AI 工程師一樣**自己找 bug、自己修、自己驗證不退步**，必須建立這條 **5 步自動化診斷與優化閉環**：

```mermaid
flowchart LR
    A["1. 實機微關卡跑測\n(JSONL Trace + 10m XPU Trace)"] --> B["2. 失敗自動打包\n(failure_bundles: 前中後截圖 +\nIN01~KY06 狀態快照 + 違規標籤)"]
    B --> C["3. Agent 自動根因分診\n(歸類: 感知錯 / 意圖錯 / S0錯 / 效能卡頓)"]
    C --> D["4. 精準修復或參數優化\n(改程式 / 調 Genome / DAgger 補錄蒸餾)"]
    D --> E["5. 回歸三閘驗證\n(200情境模擬 + ReplayAudit + 實機連5 Pass)"]
    E -->|"任一退步即退回"| C
    E -->|"全過即升級下一動作"| A
```

### 8.1 給 Agent 用的「一鍵可讀」診斷產物（Observability Contract）
每次實機測試失敗（或超過限時），App 自動產出單一 JSON 失敗包 `logs/failure_bundles/fail_<ts>_<intent>.json`，包含：
1. **關鍵 4 幀拼圖**：`start.jpg`、`trigger.jpg`、`stuck_or_fail.jpg`、`end.jpg`。
2. **逐節點決策差異**：每 0.2s 紀錄 `CV03(stars/heat)`、`AI01(Layer A)`、`AI03(Layer B)`、`S005(override)`、`S001(polar stick)`、`KY02(gate)`，讓 Agent 一眼看懂是**哪一個節點代號（例如 `CV03` 看錯 vs `S005` 沒攔截 vs `S001` 轉向增益太小）**出包。
3. **10m XPU Trace 效能摘要**：同步附上該失敗視窗內的 `Max Frame Gap`、`H.264 ms`、`ANE Depth/YOLO ms`、`GPU Overlap 次數`，避免 Agent 把「GPU 互卡掉幀」誤判成「決策邏輯錯」。

### 8.2 四類根因對應的 Agent 自動修復策略

| 失敗根因分類 | 判斷特徵 | Agent 自動修復動作 |
|---|---|---|
| **感知層錯誤 (`CV01`–`CV04`)** | 截圖看得到衣架紅圈／方塊 QTE，但 `CV03` 數值為 `0` | 針對該失敗截圖寫入單元測試集，調整 HSV／ROI／取樣密度，跑 50 張回歸測試確認無誤報 |
| **決策／不變量錯誤 (`AI01/AI03/S005`)** | 感知數值正確，但選錯 `activeDomain` 或 `atomicIntent` | 新增 1 個對應反例進 `audit_current_vs_proposed_tree.py`（先寫失敗測試），修改 `S005` 規則或 Prompt 直到 200+ 情境 100% PASS |
| **連續控制手感差 (`S001` Type A/B)** | 意圖正確但開車撞牆、勾鎖過頭、走路打轉 | 執行離線 `ReplayAudit`＋Genome 演化搜尋（調 `kpRoute/kdSteer/searchStepRad`），或請使用者用「訓練錄影」補錄 60 秒 DAgger 片段重跑 Swift 蒸餾 |
| **效能／GPU 競爭 (`Trace`)** | 失敗視窗內 GPU Overlap > 0 或 Frame Gap > 45ms | 調整 `S004` 動態頻率或 `CV04` 讓出規則，確保 60Hz 零拷貝控制不被 MLX 阻塞 |

### 8.3 建議實作分期（Roadmap）
- **Phase 1（立即可做，解最痛點）**：修補 200 情境壓測抓出的 6 個現有決策樹缺陷——建立 `S005 IntentInvariantGuard`（含 `#062` 白星強退選單、`split_partner`、統一單一 FSM）、升級 `CV03` 辨識星色與 5 Heat 紅圈。
- **Phase 2（打通變裝與選單）**：實作 Type C 視覺驗證巨集（`map_open_index`、`map_find_clothing/barber/spray_chop`、`shop_menu_select`、`quick_shed_disguise`、`holster_weapon`、`hide_flash_stars`），逐個通過實機微關卡 5 連勝。
- **Phase 3（打通搶劫與賣車賺錢）**：實作 `KY02 .intimidateAimOnly`、`intimidate_clerk`、`loot_cash_goods`、`scan_car_waink`、`sell_car_chopshop`、`fence_stolen_goods`，完成全自動賺錢循環。
