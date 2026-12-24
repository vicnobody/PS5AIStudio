# PS5 AI Studio — V3 實機接軌與 6 階段偷車賣車交接工作紀錄（Handoff Worklog）

- **紀錄時間**：`2026-12-24 08:05 UTC+8`
- **專案目錄**：`/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio`
- **狀態**：所有進程（`PS5 AI Studio.app`、`ps5_web_gateway.py :8767`、`local_d1/server.py :8787`）與本輪 Swarm Workers 均已**乾淨關閉**。
- **Google Drive 歸檔目錄**：
  - 本次交接資料夾：[09_Live_Audit_and_Handoff_20261224](https://drive.google.com/drive/folders/1wnNMAertZSMwX90syWge6deddF4ggZkQ)
  - 上層研究總歸檔：[GTA6_WorldModel_Portable_Research_Archive](https://drive.google.com/drive/folders/1sponmDWf1aEZHOeNjDIHvb4HCe-o-81D)
- **核心設計依據**：
  - V3 完訓論文：[GTA6_V3_WorldModel_Paper.md](https://drive.google.com/file/d/1TG_M6Cz8N1OKST_tMes2f9jmzP8zyw1f/view)
  - V3 展示網站：[index.html](https://drive.google.com/file/d/1urs_44me0Q63RyqOOl2czzkD5Bn7nqT_/view)
  - 完整 9 大項紅隊審計與 V3.1 演進報告：[V3_Live_6Stage_Audit_and_V31_Roadmap.md](https://drive.google.com/file/d/12ZNnG_3j4PSvW8ktMxwFC1u2T5zsH2nb/view)
  - Round 1 120 秒實機稽核報告：[audit_report.md](https://drive.google.com/file/d/1EdP_J0kweWQuB0MT9kTo1mApDSo56Fqk/view)

---

## 1. 本輪已完成且已驗證落盤的項目（可直接沿用，不需重做）

### 1.1 V3 CoreML 模型 100% 合約對齊接入（取代 V2.2，嚴格 0% Metal GPU）
- **模型路徑**（已編譯就緒 `.mlmodelc` + 自包含 `intent_bank_clip512.json`）：
  - `world_model_v1/v3_trained/coreml_v3/VisionV3_ConvNeXtFemto.mlmodelc`（`5.461M`）
  - `world_model_v1/v3_trained/coreml_v3/WorldModelV3_EgoMemory_RoPE.mlmodelc`（`2.738M`）
  - `world_model_v1/v3_trained/coreml_v3/intent_bank_clip512.json`
- **Swift 管線改動**：
  - `Sources/PS5GeminiAgent/Native/WorldModelV22Pipeline.swift`：
    - 優先自動載入 V3 雙模型（`MLComputeUnits.cpuAndNeuralEngine`，0% GPU），實測實機 **`42–54 FPS`**（`WorldModelV3 = 1.92 ms`）。
    - 精準對齊 11 個 V3 Input Tensors：Continuous-Time RoPE (`rope_cos`/`rope_sin [1,8,32]`，`0.5..16 Hz` 對數頻率)、4D `nav_hint [1,4]`（`[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]`）、零配置 FP16 `obj_mem_slots [1,32,32]` & `obj_mem_mask [1,32]`，同步更新人類接管影子推論路徑。
    - 解析 V3 新輸出頭（`mem_target_bearing`, `mem_hit_prob`, `stage_done_prob`, `cam_pose`）；遵循論文紅隊審計，不盲信有標註 Bug 的 `VisionV3.cam_pose` 做俯瞰回正，也不單信 `stuck_logit`。
    - 接入 6 類 CenterNet 解析與 V3 記憶找車導引（`ONFOOT_FIND_CAR_V3MEM`）。
  - `Sources/PS5GeminiAgent/Native/WorldModelV22Upgrades.swift`：
    - 修正 32-Slot 記憶池與 Python 訓練合約之 3 個差異（`depth` 直接存 raw disparity、`camPitch` 正規化至 `[-1, 1]`、`yawRate = 110°/s`），新增零配置 `fillCoreMLBuffers`、`camSpinRate` 與 `V3RuntimeWatchdogK1K5`（K1 誠實標示 `rawVideoAvailable: false`）。
  - **全面清除 UI/選單/Log 的 `V2.2` 殘留文字**：
    - `BranchArchitecture.swift`（`🧠 2. 本地 ML 世界模型 (V3)` / `ML世界模型 V3`）、`NativeStudioView.swift`、`LocalModelSetupSheet.swift`、`WorldModelV22DashboardView.swift`、`SystemResourceMonitorView.swift`、`NativeChiakiSession.swift` 均已更新為 **V3**。
    - **VLM 調適／地圖搜尋中顯示「⚡ 啟動 AI 中」**：`NativeStudioView.swift`、`WorldModelV22DashboardView.swift` 與 `ps5_web_gateway.py` 均已響應 `vlmTuningActive`（`mapSearchState.isRunning || v22VLMAssistInFlight`），不再誤顯示「待命中」。

### 1.2 實機抓出的 5 大卡點修復（全數已寫入程式碼並打包進 `07:49` Release App，**尚未在 `07:49` 上跑實機驗收**）
1. **P0 修復：V3 模式 3Hz 純 CPU Vision OCR（0% GPU）**
   - `NativeChiakiSession.swift`（`startV3LightweightCPUTextLoop`）：因 V3 模式停跑舊 `aneLoopTask` 曾導致 `lastANE.allOCRTexts` 恆空，現改為 330ms 純 CPU `VNRecognizeTextRequest`（`usesCPUOnly = true`），並曝露 `v3LiveOCRCount` / `v3LiveOCRSample` / `v3LiveOCRQTEType` 至 `/api/v22/status`。
2. **卡點 #1（已修待實測）：Stage 4 地圖搜尋 17 步 `DPAD_LEFT ↔ DPAD_RIGHT` 鬼打牆**
   - 根因：`VLMMenuCatalogAndSearcher.swift:895` 退回 9 大分類圖示列（清單收合）時盲按 `dpad_right` 重開「搶劫」清單。
   - 修復：新增 `lastKnownRailIndex` 追蹤，清單收合時改按 `dpad_down`/`dpad_up` 沿 9 圖示鐵軌快移（450ms/格、免叫 VLM）直達「載具」再按 `dpad_right` 展開；並保護 `mark_paynspray_map` 在 `isMapSearchRunning == true` 時絕不逾時跳轉（`timeoutSec = 75s`）。
3. **卡點 #2（已修待實測）：高動態斜頂低矮水泥分隔島倒車打錯方向盤**
   - 根因：`V22RuleEngine.swift` 的 `CORRIDOR_AVOID_BRAKE` 煞停進入倒車後仍順打 `+openSide * 0.85`，反而把車頭磨進牆裡。
   - 修復：連續 `frontBlocked >= 0.60s` 自動切入 **1.1s 反打倒車甩頭承諾窗**（`CORRIDOR_CRASH_REVERSE`: `l2=0.78, lx=-openSide*0.85`）→ **0.8s 正打前進擺正窗**（`CORRIDOR_CRASH_PULLOUT`: `r2=0.52, lx=+openSide*0.72`），並由 `V22CruiseThrottleFloorRule` 豁免。
   - 同時已補齊高動態彎道預減速（`motionEma >= 4.5` 時 `|navSteer| > 0.35` 降油門、`> 0.58` 收油輕煞＋轉向變化率限幅＋鎖車尾 `RX=0/RY=0` 禁 `○`）。
4. **卡點 #3（已修待實測）：步行貼牆角因深度失準仍往前推牆**
   - 根因：貼牆時 VisionV3 誤報 `clearC = 0.56..0.67`（且誤判 `in_water`），導致 `STUCK_ONFOOT_UNSTUCK` / `BAD_INPUT_STALL` 仍推 `LY = -0.78` 頂牆。
   - 修復：步行脫困改為無條件強制後退側移（`LY = +0.85, LX = openSideSteer * 0.80`），且 `V22WalkForwardCamAlignRule` 與 `V22StaticSceneNudgeRule` 均已豁免。
5. **卡點 #4（已修待實測）：勾車鎖解不開、香菇頭不動、2.2s 被按 `○` 取消走人**
   - 現場實拍鐵證（[20261224_0740_garage_door_r_stick_lockpick_qte_missed.jpg](https://drive.google.com/file/d/1wW_bC4794M7r0aUr4vz6g57Ph5ec7lJZ/view)）：暗車庫黑休旅車門已亮「白色＋淡粉紅 `(R)` 圓環」，小地圖仍在、全畫面 0 字、Vision `s1QTE = none`，系統卻在 `ENTER_CAR_WAIT_ANIM` 罰站 5 秒 `RX=0, RY=0`，且 `V22NoMinimapMenuEscapeRule` 在小地圖隱藏滿 2.2s 時直接按 `○` 取消勾車鎖。
   - 修復：
     - `WorldModelV22Pipeline.swift`：完成 1.15s 長按 `△` 後 **`0.80s .. 6.50s`** 內只要人仍在車門外（`!isInVehicle`），無視小地圖/OCR/`s1QTE` 直接主動啟動 `QTE_HOTWIRE_R` 滿幅旋轉 `(R)` 掃鎖（暗車庫靈敏度降至 `0.007`、空轉熔斷放寬至 `1.85 圈 / 12.5s`）；QTE 進行中暫停 `enter_and_hotwire` 逾時（`timeoutSec = 30s`）。
     - `V22RuleEngine.swift`：`V22NoMinimapMenuEscapeRule` 與 `V22StaticSceneNudgeRule` 全面豁免所有 `QTE_*` 與 `ENTER_CAR_*`。
     - `NativeChiakiSession.swift`：接入 `QTE_KEY_CLONER`（複製遙控器）＋車門選單防誤破窗（`isKeyClonerDoorMenu` 走長按 `△` 絕不按 `□`）＋繁中 OCR 勾鎖關鍵字補齊；上車防誤跳車鎖延長至 **`12.0s`**。

### 1.3 單一思維鏈開關、防意圖倒退、Web Debug 與 10 秒步進工具
- **Web API 新增**（`NativeLANWebServer.swift`）：
  - `GET/POST /api/v22/config`：`vlmAssistEnabled`、`vlmMapAndSellOnly`（預設 `true`，日常駕駛 0 VLM 干擾）、`intentStageLockEnabled`（預設 `true`，需連續 `4.5s` `on_foot` 才允許倒退）。
  - `GET /api/v22/status` 新增曝露：`modelVersion`, `isV3`, `gpsDetected`, `minimapVisible`, `hasMarkedSprayShop`, `waypointConfirmed`, `vlmTuningActive`, `v3LiveOCRCount`, `v3LiveOCRSample`, `v3LiveOCRQTEType`, `stageTransitions`, `stageRegressionCount`, `watchdogK1K5`。
- **本地 VLM 探索地圖退出守衛**：`local_d1/server.py` 新增 `[EXPLORE_MAP_EXIT_GUARD]` + `_strip_embedded_goal_metadata`，實測真實卡點圖正確回傳 `circle (○)`。
- **Web Debug 閘道**：`scripts/ps5_web_gateway.py` 已升級 V3 標籤、6 階段進度條、倒退計數、單一思維鏈／錄影開關與防毒化一鍵標記下輪訓練資料。
- **10 秒步進式實機錄影→自動暫停→審閱工具**：[capture_10s_clip.py](https://drive.google.com/file/d/1lyVKgHOkrdY_txGP0Eg21P6FpH4f5UVx/view)（本機路徑：`world_model_v1/v3_live_audit/capture_10s_clip.py`）
  - 支援 `--step-mode`（自動 `start_ai` → 錄 10s 乾淨 H.264 `.mp4`＋遙測 → `finally` 保證 `stop_ai`！）與 `--keep <clip> --label ... [--export-hard-example]` / `--discard <clip>`。
- **零幻覺 6 階段稽核器**：[run_v3_6stage_audit.py](https://drive.google.com/file/d/1oDb6Z2oKmaUE0yf-n87gSctoOn1RFygs/view)（本機路徑：`world_model_v1/v3_live_audit/run_v3_6stage_audit.py`，已收緊 S4 必須看到車內真實 `gpsDetected`、S6 必須雙重確認 `cycleCount` 或賣後下車）。
- **自動化單元測試 & 已部署 App**：
  - `swift test --build-system native --filter WorldModelV3IntegrationTests`：**7/7 PASS (`1.83s`)**。
  - 最終 Release arm64 已於 **`2026-12-24 07:49`** 編譯簽章部署至 `dist/PS5 AI Studio.app`（`codesign --verify` 通過）。

---

## 2. 本輪實機測試真實成績（嚴守零幻覺，未驗收絕不宣稱通過）

| 階段 | 本輪實機實際狀態 | 證據與備註 |
|---|---|---|
| **S1 `find_car` / S2 `approach_car`** | ⚠️ **部分實證** | Round 1 & 2 實機 50 FPS 下自行鎖定銀色休旅車與高價 Range Rover 並貼近車門；曾遇牆角卡死（卡點 #3，已修待重測） |
| **S3 `enter_and_hotwire`（勾車鎖/複製遙控器/點火）** | ❌ **待 07:49 版實測** | 沒上鎖的車 4 秒上車發動；上鎖車在舊 `07:20` 版觸發卡點 #4（罰站＋按 `○` 取消），`07:49` 版已修完但尚未上機跑過 |
| **S4 `mark_paynspray_map`（設噴漆店地圖點）** | ❌ **待 07:49 版實測** | `07:20` 版卡在「搶劫」17 步鬼打牆（卡點 #1）；`07:49` 版已修收折鐵軌直跳「載具」但尚未上機跑過 |
| **S5 `drive_to_paynspray`（高動態開車赴店）** | ⚠️ **部分實證 (`PARTIAL`)** | 斷開 VLM 純 V3 實測 30s：`42–54 FPS`、`rx=0` 鎖尾 100%、彎道預減速生效、零誤跳車；但無 GPS 下擦撞低矮水泥分隔島暴露倒車打錯邊（卡點 #2，`07:49` 已修待實測） |
| **S6 `sell_car_menu`（噴漆店賣車）** | ⬜ **尚未到達 (`NOT_REACHED`)** | 程式碼與 3Hz CPU OCR + VLM 賣車/拒收換車已接通，待 S3–S5 走通後實機驗收 |

---

## 3. 下輪 V3.1 訓練資料現況（`world_model_v1/v3_hard_examples/`）

- [labels.jsonl](https://drive.google.com/file/d/1v7SEH1yeV6u0oRAzARHuDnuVj4e2N8XK/view) 目前共 **25 筆**：
  - **本輪新增 3 筆 `verified: true` 高價值實機難例**：
    - `#23`：[20261224_073539_wall_corner_false_water_and_stuck_clip.jpg](https://drive.google.com/file/d/1XnP_JfWHz8veISri0vBjo-UEsQJ0-LIG/view)（牆角乾牆誤判 `in_water`＋深度失準，配對 10s 短片：[20261224_073539_wall_corner_false_water_and_stuck.mp4](https://drive.google.com/file/d/1CNmRKzvE8pWeg5isQnb0GFJ7Q0dIII_L/view)）
    - `#24`：[20261224_0732_low_concrete_median_near_depth_barrier.jpg](https://drive.google.com/file/d/1NAylvlBxLPtG5GvsZg8aOcPxN-5cR8Uo/view)（腰部低矮水泥分隔島近景深度盲區）
    - `#25`：[20261224_0740_garage_door_r_stick_lockpick_qte_missed.jpg](https://drive.google.com/file/d/1wW_bC4794M7r0aUr4vz6g57Ph5ec7lJZ/view)（暗車庫車門白/淡粉 `(R)` 勾車鎖圓環，`qte_logits` 漏判為 `none`）
  - **⚠️ 給下一個 agent 的資料清洗提醒**：`labels.jsonl` 中舊版自動記錄的第 **8 行**（`photo_mode_studio` 標成 `triangle`）與第 **14–22 行**（9 筆 `map_menu` 標成 `dpad_right`）是舊 VLM 錯答寫入的毒化標籤，匯入 V3.1 訓練前務必先清洗或濾掉 `verified != true`！

---

## 4. 下一個 Agent 快速接手指南（避坑與節省時間守則）

### 4.1 服務啟動指令（目前全數已關，按需啟動）
```bash
# 1. 啟動本地 MLX VLM (port 8787, Qwen2.5-VL-3B)
cd /Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/local_d1
./.venv/bin/python server.py &

# 2. 啟動 V3 Web Debug Gateway (port 8767)
/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/local_d1/.venv/bin/python \
  /Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/scripts/ps5_web_gateway.py &

# 3. PS5 AI Studio.app（注意：使用者原則「要開 App 我自己會開」，請先讓使用者手動開啟 dist/PS5 AI Studio.app 並連上 PS5，已部署的就是最新 07:49 全修復版！）

# 4. 10 秒步進實機實測（啟動 10s -> 自動停 AI -> 看 H.264 影片分析 -> --keep 或 --discard）
/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/local_d1/.venv/bin/python \
  /Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_live_audit/capture_10s_clip.py \
  --step-mode --duration 10 --fps 2
```

### 4.2 必守鐵律（血淚教訓，務必遵守）
1. **不要每次改規則就編 3 分鐘 Release！** 除錯期間請用 Debug 增量編譯（`swift build --build-system native`，改 1–2 檔只要 **7–15 秒**），確認實機 6 階段全順後最後封版才跑一次 Release arm64！
2. **用「10 秒啟動 → 自動暫停 → 看影片分析 → 保留/丟棄」節奏**：不要放任 AI 跑 2 分鐘失控亂撞；每次看 10 秒 `.mp4` 即時診斷，有價值 `--keep`、無用 `--discard`。
3. **重開 App 前必須確認舊進程已 `Cmd+Q` 結束**，並以 `GET /api/v22/status` 確認新欄位（`modelVersion="V3-EgoMemory-RoPE"`, `gpsDetected`, `vlmTuningActive`）存在才開測。
4. **優先實測順序（`07:49` 版已可直接測）**：
   - 第一步：在車門旁直接用 `--step-mode --duration 10` 驗證 `07:49` 的 **0.8s 主動 `(R)` 勾車鎖掃描**（特別留意紅隊 P2-B：暗車庫小圓環掃過熱點時 `redGlowRatio` 是否跨過 `0.007` 減速鎖峰！若峰值仍偏低，調整 `H264HardwareDecoder.swift` 的 `lockpickDonutScore` 顏色/亮度門檻）。
   - 第二步：驗證 `07:49` 的 **Stage 4 地圖收折鐵軌快速跳「載具 → 給點顏色噴漆店」**（留意紅隊 P2-A：若右下角收合時仍顯示「關閉選單」，把 `fastCollapsedRailStep` 的 `!ocrJoined.contains("關閉選單")` 拿掉可從 4s/格提速至 0.45s/格）。
   - 第三步：驗證 **Stage 5 GPS 開車赴噴漆店 + 倒車反打承諾窗** 與 **Stage 6 噴漆店 OCR「出售載具」賣車入帳**。
5. **Rule vs Model 原則**：決定性 UI／QTE／物理幾何保護（勾車鎖、複製遙控器、點火、地圖選單、倒車反打、12s 防跳車、鎖車尾）**留在本地 Rule**，別浪費訓練算力；只將真正感知／深度／水域／QTE 視覺漏判標記進 [labels.jsonl](https://drive.google.com/file/d/1v7SEH1yeV6u0oRAzARHuDnuVj4e2N8XK/view) 留給 V3.1 訓練（見 [V3_Live_6Stage_Audit_and_V31_Roadmap.md](https://drive.google.com/file/d/12ZNnG_3j4PSvW8ktMxwFC1u2T5zsH2nb/view) §7–§8）。
