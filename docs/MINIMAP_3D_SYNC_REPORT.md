# 小地圖 ↔ 3D 主畫面同步性與走廊融合校準研究報告（Minimap ↔ 3D Main-View Synchronization Study）

- **分析工具**：`world_model/v3_live_audit/minimap_view_sync_study.py`（純 Python 3 標準庫 + `ffmpeg`/`ffprobe` RGB24 串流管線，**0 `PIL`/`cv2`/`numpy` 外部依賴**，`--self-test` 5/5 PASS）
- **量化數據輸出**：`world_model/v3_live_audit/minimap_sync/minimap_sync_metrics.json`
- **60 FPS 實機同步校準錄影**：`world_model/v3_live_audit/minimap_sync/`（透過 `ps5_lease_broker.py` FIFO 租約佇列擷取並即時釋放控制權）

---

## 1. 核心結論摘要（Executive Summary）

| 研究維度 | 實測關鍵數據 | 根因與工程決策 |
|---|---|---|
| **1. 雙色（紫／青）GPS 路線提取** | **青色玩家標記 GPS (`設定目的地`)** 在車內路線片段檢出率 **`98.3%–100%`**、非導航／海洋畫面誤報率 **`0.0%`**（註：步行 `on_foot` 時 GTA VI 僅顯示邊緣圖釘與頂部羅盤距離，**上車 `in_vehicle` 後才會繪製街道青線**）；既有神經輔助頭 `hasGpsAux` 於今日 14 組 30s 視窗（409 筆車內樣本）召回率僅 **`8.07%`** (`33/409`) | `WorldModelV3Pipeline.swift` 目前僅掃描紫線與黃線，漏掉 GTA VI 玩家標記之**薄荷青線 (`mean RGB ≈ 82, 216, 206`)**；需加入校準後零誤報青線條件 `G>170, B>150, G-R>55, B-R>55, B-G<42` 並將 ROI 上界收緊至 `y0 = 0.758` |
| **2. 時間相位延遲（Temporal Phase Lag）** | - **DualSense 搖桿 → 3D 主畫面光流偏航**：50FPS 峰值 **`+88.0 ms`** (`r = 0.931`)、跨 3 部高幀率實機片中位數 **`+135.0 ms`**<br>- **DualSense 搖桿 → 小地圖旋轉（動態轉向暫態）**：**`+243.2 ms`** (`r = 0.586`)<br>- **3D 畫面 ↔ 小地圖旋轉差**：動態暫態中位數 **`+235.6 ms`**（雷達彈簧阻尼濾波）；穩態過彎 **`-8.2 ms` (`≈ 0 ms`)** (`r = 0.670`) | GTA VI 引擎內部在穩態巡航時小地圖與 3D 鏡頭同幀渲染（`~0 ms`），但在快速轉向／鏡頭擺動時小地圖帶有 **`~155–245 ms` 一階彈簧阻尼延遲**。**嚴禁對 `minimapNavSteer` 取微分項 (`kd`)**；高頻避障與阻尼必須 100% 由 3D `corridorDepth9 × corridorRoad9` 主導 |
| **3. 路口預視領先時間（Intersection Lead Time）** | 小地圖 GPS 彎折領先 3D 側向道路開口 (`corridorRoad9` `bins 0..2` / `6..8`)：中位數 **`0.40 s`**、平均 **`1.97 s`**、P90 **`5.77 s`**；轉彎期間 **`57.24%`** 影格的 3D 側向走廊仍為人行道／建築牆面 (`D_eff·R_side < 0.30`) | 小地圖涵蓋車頭前方約 `35–60 m` 俯視路線。若未經 3D 側向可行度門檻衰減 `wNav`，AI 會在抵達路口開口前 `0.4–5.8 s` 提早切入人行道護欄或騎樓牆面 |
| **4. 即時同步分數 (`minimap3dSyncScore ∈ [0, 1]`)** | - 正常追尾視角巡航 (`trial37` 對齊態)：平均 **`0.735`** (`IN_SYNC`)<br>- 路口預彎減速區 (`trial34`)：中位數 **`0.362`** (`TURN_PRELOAD` 佔 `588` 幀)<br>- 破窗點火鏡頭反轉 (`arrow ≈ 170°`, `trial35`)：**`0.000`** (`100% DESYNC` 自動攔截！) | 以 `headingAgree` (55%) + `corridorFeasibilityAtXNav` (45%) 乘上玩家箭頭對齊係數 `c_cam`，可即時分離「同步巡航」、「路口預轉彎」與「高架橋上下層／點火鏡頭反轉失步」 |

---

## 2. 關鍵發現一：雙色 GPS 像素標定、ROI 邊界陷阱與玩家箭頭 `120°` 對稱別名修正

### 2.1 薄荷青色玩家標記 GPS (`設定目的地`) 實測 RGB 分佈 vs 藍灰底圖
於 1280×720 原生無 HUD 影格（`trial37`、`trial35`、`proof1_of_3`）對小地圖內部像素逐點取樣：
- **GTA VI 玩家標記青線 (`設定目的地`)**：`R ∈ [17..159] (mean 82)`, `G ∈ [141..255] (mean 216)`, `B ∈ [151..255] (mean 206)`，`G - R` 平均 **`+131`**，`B - R` 平均 **`+123`**，且 **`G ≥ B - 42`**（青綠偏亮）。
- **小地圖藍灰道路帶（Slate Road Ribbon）**：`mean RGB = (145.9, 165.2, 204.3)`，`max(G - R) = 45`，`B - G ≈ +39`。
- **小地圖街廓背景（Slate City Block）**：`mean RGB = (99.4, 125.4, 173.3)`，`B - G ≈ +48`。
- **全螢幕地圖海洋水體（Pause-Map Ocean）**：`mean RGB = (69, 160, 189)`，`G < 170`，且佔比 `> 25%`。

> **可直接貼入 `WorldModelV3Pipeline.swift` (`scanMinimapNavigation` & `scanMinimapPurpleGPS`) 的雙色／三色條件**：
> ```swift
> // 1) Purple/magenta mission GPS
> let isPurpleGPS = (r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55)
> // 2) Cyan player-marked waypoint GPS (`設定目的地` — zero false-positive on slate-blue roads & ocean water)
> let isCyanGPS   = (g > 170 && b > 150 && (g - r) > 55 && (b - r) > 55 && (b - g) < 42)
> // 3) Yellow mission GPS
> let isYellowGPS = (r > 195 && g > 165 && b < 105 && (r - b) > 95)
> ```
> 並加上單幀面積上限保護 `matchedFrac <= 0.14`（避免開關全螢幕地圖瞬間將大片海水誤判為路線）。

### 2.2 小地圖上方「路口轉向提示牌」ROI 重疊陷阱（`y0` 必須 `>= 0.758`）
在接近路口時（如 `左轉 27 英尺`），GTA VI 會在小地圖正上方 (`y ∈ [0.672, 0.752], x ∈ [0.138, 0.173]`) 顯示一塊**高飽和薄荷青色方塊 `[↰]`**。
- 注意：該方塊位於小地圖中心線 `x = 0.125` 的**右側 (`x ≈ 0.155`)**，即使當前是**左轉**！
- `scanMinimapPurpleGPS` 舊版 `y0 = 0.72` 會切入該青色方塊底部，導致左轉時重心被往右拉偏。
- **校準後安全內框 ROI**：`x ∈ [0.022, 0.228], y ∈ [0.758, 0.958]`（同時排除上方轉向牌與四周邊框圓形圖示 `N`、`[$]`、`[啞鈴]`）。

### 2.3 圓盤白色玩家箭頭的座標系物理意義與 `±120°` 三角對稱別名修正
實測確認 GTA VI 小地圖座標系分工：
1. **小地圖卡片旋轉角 ＝ 3D 攝影機水平視角（Camera Yaw Frame）**：螢幕正上方 (`0°`) 永遠對應 3D 攝影機光軸正前方。
2. **圓盤 `(0.125, 0.9205)` 內白色箭頭角 `arrowHeadingDeg` ＝ 車頭相對於 3D 攝影機之夾角**：
   - 標準追尾駕駛：`arrowHeadingDeg ≈ 0°`；
   - 剛上車／點火 `(R)` 鏡頭面向車頭引擎蓋（如 `trial35`）：`arrowHeadingDeg ≈ ±171°`（此時 3D 畫面看到的是**車尾後方**街道，與車頭前進方向完全相反！）。
3. **`WorldModelV3Pipeline.scanMinimapNavigation` 既有模板之 `±120°` 別名問題**：
   - GTA VI 白色玩家箭頭為**燕尾 V 形凹槽箭頭（Chevron）**，兩側尾翼延伸至 `du ∈ [-0.35, -0.22]`。舊版平底三角模板對 `du < -0.22` 給予最強負權重 `-1.2`，懲罰了真實尾翼並鎖定在正三角形的 **`±120°` 鄰角別名**（例如 `proof1_of_3_end.jpg` 真實 `0.0°` 被誤判為 `-125.0°`，導致 `correctedTurnDeg` 暴衝 `+1.0`）。
   - **閉式修正演算法（`minimap_view_sync_study.py` 已驗證，耗時 `< 0.02 ms`）**：以白色像素複數三階矩 `z³ = (b + i·a)³` 求得三軸候選 `{θ₀, θ₀ + 120°, θ₀ - 120°}`，再以等腰拉長二階矩 `I₂ = E[du² - dv²] > 0` 與「箭尖亮度 − 燕尾凹槽暗度 (`tipLum - 1.25 * notchLum`)」唯一解出真實車頭角（實測 `0° → +1.2°`、`-26° → -26.1°`、`180° → +171.1°`）。

---

## 3. 關鍵發現二：時間相位延遲（Temporal Phase Lag）與頻域分工

透過 `horizonStrip64` 亞像素水平位移速率 $\omega_{\text{3D}}(t)$ 與去靜態漸層之高通方位角極座標環 + GPS 向量角速率 $\omega_{\text{minimap}}(t)$ 進行歸一化互相關（Normalized Cross-Correlation + 拋物線亞幀插值）：

1. **DualSense 控制輸入 → 3D 畫面偏航反應 (`lag_ctrl_to_3d_ms`)**：
   - 50–60 FPS 實測峰值相關係數 **`r = 0.9308`**，相位延遲 **`+87.97 ms`**（約 `4.4–5.3` 幀 @ 50–60 Hz，包含 Chiaki 控制封包、PS5 遊戲輸入緩衝與串流解碼延遲）。
2. **DualSense 控制輸入 → 小地圖旋轉反應 (`lag_ctrl_to_minimap_ms`)**：
   - 快速轉向／鏡頭擺動暫態下峰值延遲 **`+243.21 ms`** (`r = 0.5855`)；同場景 `3D → 小地圖` 暫態相位差為 **`+235.62 ms ~ +259.52 ms`** (`r = 0.6626`)。
3. **穩態連續過彎 (`trial34` 連續行駛)**：
   - `3D → 小地圖` 相位差收斂至 **`-8.23 ms` (`≈ 0 ms`, `r = 0.6699`)**。

**控制律設計準則（給 `@sf-optimizer`）**：
- 小地圖在動態轉向瞬間落後 3D 主畫面約 **`0.16–0.25 秒`**（雷達視角平滑阻尼），故**絕對不可用小地圖角度變化率做 D 項阻尼或高速微調**；小地圖 `x_nav` 僅能作為低頻路徑偏置項，車道置中與瞬時閃避必須完全依賴 3D `corridorDepth9` 與 `corridorRoad9`。

---

## 4. 關鍵發現三：路口預視領先時間（Lookahead Lead Time）與提前撞牆機制

在城市路口轉彎事件中（小地圖 `|x_nav| ≥ 0.30` 起算，至 3D 對應側向走廊 `bins 0..2` 或 `bins 6..8` 之 `D_eff × R_side ≥ 0.42` 開口出現為止）：
- **領先時間分佈**：最短 `0.10 s`、中位數 **`0.40 s`**、平均 **`1.97 s`**、長街廓預彎 P90 達 **`5.77 s`**（取決於車速 `egoSpeed` 與街廓長度，對應車前 `35–60 m` 預視距離）。
- **提前切入人行道風險率 (`prematureWallSteerRiskRatio`)**：在所有小地圖要求大角度轉彎 (`|x_nav| ≥ 0.30`) 的影格中，高達 **`57.24%`** 的影格其 3D 左右側走廊仍被騎樓牆壁、路樹或停放車輛封閉！
- **既有 `sc = dEff * (wRoad * R[i] + wNav * ni + wCenter * ci)` 的潛在漏洞**：
  - 當側向大樓距離尚有 `6–10 m` 時，側向深度 `D[0..2]` 可能仍有 `0.45 > minBinClearance (0.30)`（因此 `dEff > 0` 未觸發硬歸零），但語意分割 `R[0..2]` 已經是 `0.05`（人行道／牆面）！
  - 若固定 `wNav = 0.40` 不隨 `R[i]` 衰減，則側向 bin 的導航分數 `dEff * wNav * ni ≈ 0.45 * 0.40 * 1.0 = 0.18` 仍會把拋物線插值重心 `xStar` 往人行道拉偏！

---

## 5. 即時同步指標 `minimap3dSyncScore ∈ [0, 1]` 與給 `@sf-optimizer` / `@ui-meaning-agent` 的精確參數

### 5.1 即時同步分數定義（0 狀態、`< 0.01 ms` JS/Swift 可直接共用）
令 $x_{\text{nav}} \in [-1, 1]$ 為小地圖導航轉向目標，$D_{\text{eff}}[i] \cdot R[i]$ 為 9-bin 3D 可行駛走廊權重，$x_{\text{3D}} = \frac{\sum_i X_i D_{\text{eff}}[i] R[i]}{\sum_i D_{\text{eff}}[i] R[i]}$ 為 3D 可行駛路心，$F_{\text{nav}} = \text{clamp}\!\left(\frac{\sum_i K(X_i - x_{\text{nav}}) D_{\text{eff}}[i] R[i]}{0.42 \sum_i K(X_i - x_{\text{nav}})},\, 0,\, 1\right)$ 為導航方向上的 3D 道路開口可行度（高斯核寬 $\sigma = 0.28$），$c_{\text{cam}} = \cos(\min(90^\circ, |\text{arrowHeadingDeg}|))$（當 $|\text{arrow}| \le 30^\circ$ 時取 `1.0`）：

$$\text{headingAgree} = \text{clamp}\!\left(1 - \frac{|x_{\text{nav}} - x_{\text{3D}}|}{1.10},\; 0,\; 1\right)$$

$$\text{minimap3dSyncScore} = c_{\text{cam}} \cdot \left(0.55 \cdot \text{headingAgree} + 0.45 \cdot F_{\text{nav}}\right) \in [0, 1]$$

### 5.2 四態同步分級與最佳化參數表（Actionable Fusion Table）

| 同步狀態 (`regime`) | 判定條件 | 物理情境 | `@sf-optimizer` 有效導航權重 `wNav_eff` | `@ui-meaning-agent` UI 燈號建議 |
|---|---|---|---|---|
| **`IN_SYNC`** | `syncScore >= 0.68` | 直路巡航或 3D 路口已打開、鏡頭與車頭對齊 | **`wNav_eff = 0.42`** (`wRoad = 0.50`, `wCenter = 0.14`, `minBinClearance = 0.30`) | `🟢 同步一致` |
| **`TURN_PRELOAD`** | `0.35 <= syncScore < 0.68` 且 `|x_nav| >= 0.28` 且前方直行暢通 | 小地圖已預告下個路口左／右轉，但 3D 側向仍為人行道牆面 | **`wNav_eff = 0.42 * (0.25 + 0.75 * F_nav)`**（側向 `R_side` 未開前壓低至 `~0.11`，一看到 3D 路口開口立刻平滑升回 `0.42`！） | `🟡 路口預轉彎 (等待3D開口)` |
| **`DESYNC`** | `syncScore < 0.35`（持續 `> 1.0s` 或 `|arrowHeadingDeg| > 45°`） | 高架橋上下層重疊、偏離道路、或剛上車點火鏡頭反轉看車頭 | **`wNav_eff = 0.10`**（強制由 3D `corridorDepth9 × corridorRoad9` 接管，防止高架橋衝出護欄或倒車亂打方向盤） | `🔴 鏡頭/立體道路失步 (3D接管)` |
| **`NO_GPS`** | `!gpsDetected && minimapGpsConf < 0.25` | 未設定導航路線 | `x_nav = null`（使用 `wRoadNoNav = 0.55`, `wCenterNoNav = 0.20`） | `⚪ 無導航` |

---

## 6. 驗證紀錄（Verification Checklist）

1. `python3 world_model/v3_live_audit/minimap_view_sync_study.py --self-test` → **`Ran 5 tests in 1.84s — OK (SELF-TEST PASS)`**（涵蓋紫／青雙色標定與藍灰底圖零誤報、60Hz 已知相位延遲互相關亞幀恢復、1.50s 路口領先時間檢出、四態 `minimap3dSyncScore` 分級、端到端 `ffmpeg` RGB24 MP4 串流管線）。
2. `python3 world_model/v3_live_audit/minimap_view_sync_study.py --out world_model/v3_live_audit/minimap_sync/minimap_sync_metrics.json` → **PASS**（完整產出實機校準影片、今日 60 FPS / 30 FPS 路線片段與 14 組 30s `debug_windows` 統計）。
3. `ps5_lease_broker.py` 規範遵守：所有實機擷取皆先 `acquire` 排隊取得租約，完成 21s 校準錄影後立即於 `finally` 執行 `release` 歸還控制器，維持沙盒高利用率且零孤兒鎖定。
