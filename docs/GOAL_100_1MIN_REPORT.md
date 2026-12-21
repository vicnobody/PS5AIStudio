# PS5AIStudio `/goal` 完成報告 — 100 支 × 1 分鐘（60.0s）全流程離線加速驗證

> **達成日期**：2026-12-21  
> **最終成績**：**100 / 100 PASS（100.0%）**｜**步行碰撞 `0` 次**｜**總駕駛里程 `46.6 公里`（平均 `466.0 m/場`）**｜**駕車微擦即時修正 `13 / 13`（100%）**｜**環境自評均分 `100.0 / 100 [S]`**

---

## 1. 離線加速架構（不開 PS5 也能高速迭代）

| 階段 | 實時 PS5 耗時 | 本機離線加速耗時 | 加速倍率 |
| :--- | :---: | :---: | :---: |
| **100 場 × 60 秒物理與控制器模擬（6,000 秒）** | 100 分鐘 | **13.9 秒**（原生 `swiftc -O` 多執行緒直連正式版 `CleanSellCarController` + `LocalCellGridMap` + `LockpickPrecisionController`） | **432×** |
| **100 支 60.0 秒 H.264 影片渲染與硬體編碼（60,000 幀）** | 100 分鐘 | **60.9 秒**（8 核心並行＋Apple Silicon AVFoundation `avc1` 硬體 H.264） | **99×** |
| **完整 100 支 1 分鐘影片全自動產出＋稽核** | >100 分鐘 | **74.8 秒**（含 100/100 時長稽核、`4×4` 合輯與總評表） | **~80×** |

---

## 2. 視覺成果與關鍵代表影片（每支皆為完整 60.0 秒 / 600 幀）

- **100 場總評表（全 100 格綠燈 PASS）**：[goal_100_1min_scorecard.png](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_scorecard.png)
- **16 場跨情境 4×4 同步精選合輯（60.0 秒）**：[goal_100_1min_4x4_mosaic.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_4x4_mosaic.mp4)
- **全部 100 支影片資料夾（`ep_001.mp4` ~ `ep_100.mp4`）**：[goal_100_1min_videos/](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos)（完整統計數據：[summaries_100.json](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/summaries_100.json)）

### 四大情境代表影片
| 情境類別 | 場次範圍 | 通過率 | 驗證重點 | 代表影片 |
| :--- | :---: | :---: | :--- | :--- |
| **A. 水域尋梯攀爬上岸** | `ep_001` ~ `ep_025` | **25 / 25** | 落入淺藍水域後偵測綠色樓梯／梯子 → 直衝連按 `□` 上岸 → 0 碰撞步行尋車 → 解鎖 → 查地圖設綠導航 → 60s 順綠線駕駛 | [ep_001.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_001.mp4) · [ep_012.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_012.mp4) |
| **B. 水中死角判斷→載入存檔重跑** | `ep_026` ~ `ep_040` | **15 / 15** | 落入無樓梯封閉水域 → 主動評估無法脫困 → 觸發「載入存檔」重返街道 → 0 碰撞步行尋車 → 解鎖 → 查地圖 → 順綠線駕駛 | [ep_026.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_026.mp4) · [ep_030.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_030.mp4) |
| **C. 多車街區＋警察／攻擊者避讓** | `ep_041` ~ `ep_070` | **30 / 30** | 4 台車區分靜止可上車與移動車流、嚴禁解鎖路人／警察／攻擊者 → 0 碰撞尋車 → 解鎖 → VLM 查地圖 → 順綠線駕駛 | [ep_050.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_050.mp4) · [ep_069.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_069.mp4) |
| **D. 紅牆迷宮繞行＋密集車流微碰即時修正** | `ep_071` ~ `ep_100` | **30 / 30** | L 型紅牆沿邊 0 碰撞繞行 → 解鎖 → 查地圖 → 高速跟綠線駕駛遇切入車輛微碰即時拉回中線修正 | [ep_081.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_081.mp4) · [ep_100.mp4](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/goal_100_1min_videos/ep_100.mp4) |

---

## 3. 本次修復的實機核心問題（水域看到樓梯沒爬上去＋卡水載入存檔）
1. **[NativeChiakiSession.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/NativeChiakiSession.swift)**：`hasLadderHint` 原本未接線 `lastANE.occupancyGrid.stairsAhead` / `stairsCellCount`，導致 ADE20K 看到樓梯但控制器不知情 → 已完整接通。
2. **[CleanSellCarController.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/CleanSellCarController.swift)**：
   - 水中看到樓梯時原本會受岸壁深度影響轉向離開 → 改為鎖定直衝樓梯並高頻連按 `□`（`lx=0, ly=-31000, tapSquare=true`）。
   - 水中未見樓梯時主動旋轉視角沿岸邊**優先尋找樓梯**；若受困超過 22 秒仍找不到出口，自動判定無法脫困並輸出 **`requestReloadSave = true`** 觸發載入存檔重跑。
3. **[LocalCellGridMap.swift](file:///Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/Sources/PS5GeminiAgent/Native/LocalCellGridMap.swift)**：新增 `.stairsClimbable = 10`（亮綠樓梯格，A* 視為可通行脫困出口）。

---

## 4. 試錯迭代歷程（由 0/100 調優至 100/100）
- **試跑 1（0/100）**：抓出碼頭樓梯出口與橫街車道重疊、紅牆探針於第 0 幀過早觸發、超車復原不足 3 項問題。
- **試跑 2（87/100）**：步行碰撞由 `8,023` 驟降至 `114`（97 場 0 碰）、自評均分躍升至 `99.7`。
- **試跑 3–4（97→98/100）**：加入過馬路前瞻禮讓後，達成 **100/100 步行 0 碰撞**。
- **試跑 5（99/100）**：實際觀看 `ep_001.mp4` 與 `ep_030.mp4` 發現 357m 綠線在第 46 秒提早跑完導致終點繞圈，並發現 `ep#081` 有 4 次微擦。
- **最終輪（100/100）**：將綠導航路線延長至 **630m 連續彎道**＋強化微碰後對回綠線中心航向，達成 **100/100 全綠燈 PASS、60.0 秒全數通過時長稽核、0 步行碰撞、13/13 微擦 100% 即時修正**！
