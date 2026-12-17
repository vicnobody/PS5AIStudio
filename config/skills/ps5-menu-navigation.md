---
name: ps5-menu-navigation
description: Universal PS5 Home Screen, User Profile, GTA 6 Title/Story Mode, Pause Menu, Map, and In-Game Phone navigation skill for Local Jev (d1-omni-600M).
---

# PS5 選單與遊戲進入通用導航 Skill

當系統偵測到 `scene == "menu_or_cutscene"` 時，立即**停止 30 FPS 快迴圈駕駛／移動**，切換至此選單技能並交由本地 **Jev (`d1-omni-600M`)** 搭配 **ANE OCR 文字**操作：

## 1. 常見畫面與標準操作
- **PS5 使用者選擇畫面（Who's using this controller?）**：直接按 **`✕ (cross)`** 登入預設使用者。
- **PS5 主畫面（Home Icon Bar）**：
  - 若已選中目標遊戲（如 `Grand Theft Auto VI`）且看到 `Play Game / 遊玩遊戲` → 按 **`✕ (cross)`** 啟動。
  - 若目前游標在其他圖示（例如設定、媒體、商店）→ 按 **`D-Pad Right / Left`** 移動游標尋找目標遊戲。
- **GTA 6 標題頁／主選單（Title / Story / Online / Settings）**：
  - 看到 `Story Mode` / `Continue` / `Resume` / `Press X` → 按 **`✕ (cross)`** 進入遊戲。
  - 游標不在 Story/Continue → 用 **`D-Pad Up / Down / Left / Right`** 移過去再按 `✕`。
- **遊戲內暫停選單 / 大地圖 / 手機介面**：
  - 按 **`○ (circle)`** 退出暫停、地圖或手機，回到實戰畫面。
- **載入畫面 / 過場動畫**：
  - 選 `wait_loading` 觀察，不亂按。

## 2. 絕對安全護欄
- 看到 **PlayStation Store / 購買 / 結帳 / Purchase / Cart / Buy / 刪除存檔 / Delete / Format / Reset** → **嚴禁按 `✕`**，立刻按 **`○ (circle)`** 退回！
