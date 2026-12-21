# GTA 6 即時視覺追蹤、光流避障與視角校準門控（`cameraAlignment`）提案

> **目標**：在不增加執行期大模型負擔（不於 Runtime 跑 SAM 3）的前提下，強化 `PS5 AI Studio` 在 M1 Max 上的 **30–60 FPS** 物件追蹤穩定度、非 YOLO 障礙物碰撞預警（TTC），並解決第三人稱開車時「攝影機未對準車頭前方導致 Depth 誤導轉向」的核心問題。

---

## 一、 背景與現況對照

專案目前已完成約 70% 的低延遲混合感知架構：

| 模組 | 專案現況 | 缺口 |
| :--- | :--- | :--- |
| **單目深度避障** | ✅ `DepthAnythingV2SmallF16`（CoreML ANE，[ANEPerceptor.swift](../Sources/PS5GeminiAgent/Native/ANEPerceptor.swift)） | 缺乏 `cameraAlignment` 信心門控，視角歪斜時仍會誤用左右走廊 |
| **輕量物件偵測** | ✅ `yolo11n.mlmodelc`（CoreML ANE，`<6ms`） | 無穩定 MOT ID，急轉彎或短暫遮擋時容易跳號 |
| **多目標追蹤 (MOT)** | 🟡 `YOLOApproachTracker`（[LightweightCVModules.swift](../Sources/PS5GeminiAgent/Native/LightweightCVModules.swift)）僅做輕量面積 TTC | 缺少卡爾曼濾波 + 速度方向關聯（ByteTrack / OC-SORT） |
| **光流 TTC / 卡死偵測** | 🟡 已有光流能量（`motionEnergy`）卡死偵測 Watchdog | 缺少針對電線桿／牆壁／護欄的純幾何中央膨脹 TTC 與 FOE 擴散中心 |
| **SAM 3** | ❌ 未使用 | 僅建議放**離線層**做 5 分鐘錄影自動標註，用於微調客製 YOLO |

**關鍵原則**：
1. **零跨行程依賴**：不在 Swift App 內為了 DIS Optical Flow 引入 Python/OpenCV；全部用純 Swift（可搭配 `Accelerate`/`vDSP` 或 `Vision`）實作，確保 `< 2ms` CPU。
2. **先解追蹤與視角門控，再談換 YOLO 模型**：`yolo11n` 在 ANE 已 `< 6ms`，先補齊 `OC-SORT / ByteTrack`、光流 FOE/TTC 與 `cameraAlignment` 門控的報酬率最高。

---

## 二、 遊戲端前置設定（零程式成本）

由於 **GTA 6（PS5）開車時沒有獨立「視角置中」鍵**（`R3` 為往後看，`Touchpad` 切換視角遠近／第一人稱），必須透過內建自動追尾設定配合 AI 控制：

1. `Settings → Camera → Land & Water Vehicles`：
   - **`Horizontal Follow Speed (Driver)`**：調高（加快自動追尾回正）。
   - **`Follow Delay (Driver)`**：調低（放開右香菇頭後立刻回正）。
2. `Settings → Controller`：
   - **`Deadzone`**：設為約 `2`（避免 `0` 的微小搖桿漂移阻止自動回正）。
3. `Settings → Camera`：
   - **`Vehicle Camera`**：設為最遠（High / Far），最大化車頭前方道路與 Depth 可視範圍。
4. `Settings → Display / Minimap`：
   - 小地圖維持 **Always On / Classic**（確保 `routeHeadingErr` 穩定可用）。

---

## 三、 實作架構（雙層低延遲管線）

```text
[快迴圈 30–60 Hz / 目標總耗時 < 15ms]
CVPixelBuffer
  ├── 1. 光流估算 (純 Swift 區塊光流 / vDSP, ~1–2ms)
  │        ├── FOE 擴散中心偏移 -> flowAlignment [0, 1]
  │        ├── 中央外擴率 -> flowTTCSeconds
  │        └── 全畫面低能量 -> motionEnergy (既有 Watchdog 卡死偵測)
  ├── 2. YOLO11n (CoreML ANE, <6ms) -> OC-SORT / ByteTrack (純 Swift, <1ms)
  │        ├── 穩定 trackId、速度向量 (vx, vy)、bbox TTC
  │        └── 前景自家車體水平對齊度 -> carBoxAlignment [0, 1]
  └── 3. cameraAlignment 門控 + 60Hz Arbiter
           ├── high (≥ 0.70)：正常啟用 Depth 走廊避障 + 光流 TTC + OC-SORT
           └── low  (< 0.50)：停用 Depth 轉向介入！改吃小地圖 routeHeadingErr + 強制 rx=ry=0 等待追尾回正

[非同步背景層 10–15 Hz]
DepthAnythingV2SmallF16 (CoreML ANE)
  └── 輸出 3/5 垂直走廊開放度 (left / center / right) 與撞牆正規化保護
```

---

## 四、 分階段實作規格（給 Coding Agent 的任務清單）

### 階段 1：純 Swift 輕量 `OC-SORT / ByteTrack` 追蹤器
- **目標檔案**：[LightweightCVModules.swift](../Sources/PS5GeminiAgent/Native/LightweightCVModules.swift)
- **需求**：
  1. 新增 `LightweightTrack`（`trackId: Int`, `label: String`, `box: CGRect`, `vx: Double`, `vy: Double`, `confidence: Double`, `age: Int`, `hits: Int`, `timeSinceUpdate: Int`, `ttcSeconds: Double?`）。
  2. 新增 `OCSortTracker`（或先完成 ByteTrack 兩段信心度 IoU 匹配 + 卡爾曼常速狀態 `[cx, cy, w, h, vx, vy]`，並加入觀測中心方向一致性權重以抗急轉彎 ID 錯亂）。
  3. 單幀執行時間必須 `< 1ms`，保留現有 `YOLOApproachTracker` 介面或在其內無縫升級，避免破壞既有呼叫端。
  4. 提供給 `ANEPerceptionResult` 輸出 `trackedObjects: [LightweightTrack]`。

### 階段 2：純 Swift 光流 `FOE`、`flowTTC` 與 `cameraAlignment` 計算
- **目標檔案**：[LightweightCVModules.swift](../Sources/PS5GeminiAgent/Native/LightweightCVModules.swift)、[ANEPerceptor.swift](../Sources/PS5GeminiAgent/Native/ANEPerceptor.swift)
- **需求**：
  1. 從既有降採樣灰階 `CVPixelBuffer`（例如 `96×54` 或 `64×36`）計算稀疏區塊光流向量 `(dx, dy)`（純 Swift / `vDSP`，目標 `< 2ms`，零 Python/OpenCV 依賴）。
  2. 輸出三個核心指標到 `CameraAlignmentState`：
     - `foeX: Double`（`[0, 1]`，理想向前行駛時接近 `0.5`）
     - `flowAlignment: Double`（`[0, 1]`：當 FOE 明顯偏左／偏右或全畫面呈單向水平平移時下降）
     - `flowTTCSeconds: Double?`（中央 ROI 光流徑向向外膨脹率換算之碰撞時間，用來抓牆壁、電線桿、護欄等非 YOLO 障礙）
  3. 結合前景自家車體 bbox 水平位置（`carBoxAlignment`）與 `rx` 右搖桿剛釋放的冷卻期（`recentRightStickCooldownSec`），合成最終 **`cameraAlignment: Double`（`0.0`–`1.0`）**（可加 EMA 平滑避免閃爍）。
  4. 若連續 `rx == 0, ry == 0` 且車速前進中但 `cameraAlignment` 長時間偏低，可標記 `needsRecenter = true`（但**不要**按 `R3`）。

### 階段 3：駕駛控制層 `cameraAlignment` 門控與右香菇頭歸零紀律
- **目標檔案**：[NativeChiakiSession.swift](../Sources/PS5GeminiAgent/Native/NativeChiakiSession.swift)、[SwiftSystem0Engine.swift](../Sources/PS5GeminiAgent/Native/SwiftSystem0Engine.swift)
- **需求**：
  1. **硬體紀律**：開車正常巡航時強制 **`rx = 0, ry = 0`**，且**禁止在前進駕駛時送出 `R3`**（避免回頭看車尾導致 Depth 完全顛倒）。
  2. **Depth 信心門控（遲滯保護）**：
     - 當 `cameraAlignment >= 0.70`：正常啟用 `DepthAnythingV2` 左右走廊避障與轉向權重（`depthTrust = cameraAlignment`）。
     - 當 `cameraAlignment < 0.50`：**暫停 Depth 轉向介入**（`depthTrust = 0`），改由小地圖 `routeHeadingErr` 主導方向，並給予溫和前進動量讓 GTA 6 自動追尾鏡頭迅速回正。
     - `0.50 ~ 0.70` 之間線性衰減 `depthTrust`，避免邊界震盪。
  3. **光流 TTC 煞車／閃避保護**：僅在 `cameraAlignment >= 0.65` 且 `flowTTCSeconds <= 1.1` 時觸發減速煞車或小幅閃避。
  4. **Telemetry 記錄**：將 `cameraAlignment`、`foeX`、`flowTTC`、`depthTrust`、`trackedCount` 寫入現有日誌與 `/api/status`（`tree.s1`），方便除錯與在決策樹／網頁端監控。

### 階段 4（選配／離線層）：SAM 3 自動標註微調 YOLO
- 不在執行期載入 SAM 3。
- 後續若需要偵測客製物件（警車、路障、特定任務目標），再錄製 5 分鐘 GTA 6 實機片段，離線用 SAM 3 下文字提示自動標註，微調 `yolo11n` 或評估升級 `yolo26n`（CoreML `nms=False` / FP16 ANE）。

---

## 五、 驗收與測試標準

實作完成後，必須符合以下條件並通過實測：

1. **編譯與部署**：`swift build -c release --build-system native --disable-sandbox` 零錯誤，部署並重啟 Desktop `PS5 AI Studio.app`。
2. **效能門檻**：
   - `OCSortTracker` 單幀耗時 `< 1.0 ms`。
   - 光流 `FOE + flowTTC + cameraAlignment` 單幀耗時 `< 2.5 ms`。
   - AI 待機（純串流）時，上述運算皆旁路略過，不增加待機 CPU/RAM。
3. **行為單元測試**：
   - 模擬遮擋 3 幀與小幅平移 → `trackId` 維持不跳號。
   - 模擬純水平平移光流（甩視角／側看）→ `cameraAlignment < 0.5`，`depthTrust == 0`（Depth 轉向被正確抑制）。
   - 模擬中央向外輻射光流（直行逼近牆壁）→ `cameraAlignment >= 0.7`，且 `flowTTCSeconds` 正確下降觸發警告。
4. **既有測試回歸**：
   - `/api/status` 正常回傳新欄位且延遲 `< 50 ms`。
   - `/api/s0_selftest` 執行通過（並順便檢查先前 `driving` 預設場景誤判為 `on_foot` 的原因）。
