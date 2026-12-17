import Foundation

public enum WebDashboardHTML {
    public static let html: String = #"""
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PS5 Gemini Control Studio • Jev 30 FPS</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #121826;
      --panel-2: #182133;
      --border: #25324a;
      --text: #e6edf7;
      --muted: #8fa1bf;
      --accent: #3b82f6;
      --accent-glow: rgba(59, 130, 246, 0.45);
      --live: #ef4444;
      --dry: #f59e0b;
      --ok: #10b981;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    /* Top Control + Token Bar */
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 10px 16px;
      display: flex;
      flex-direction: column;
      gap: 9px;
      flex-shrink: 0;
    }
    .top-row {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 14px;
      letter-spacing: 0.4px;
      white-space: nowrap;
    }
    .brand-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--ok);
      box-shadow: 0 0 8px var(--ok);
    }
    .goal-wrap {
      flex: 1;
      min-width: 220px;
      display: flex;
      gap: 6px;
    }
    .goal-input {
      flex: 1;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 14px;
      outline: none;
    }
    .goal-input:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--accent-glow);
    }
    select, button {
      font-family: inherit;
      font-size: 13px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      padding: 7px 12px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    button:hover { border-color: #465d85; background: #202c44; }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    .btn-primary:hover { background: #2563eb; border-color: #2563eb; }
    .btn-danger {
      background: rgba(239, 68, 68, 0.15);
      border-color: rgba(239, 68, 68, 0.55);
      color: #fca5a5;
      font-weight: 600;
    }
    .btn-danger:hover { background: rgba(239, 68, 68, 0.28); }
    .mode-toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
    }
    .mode-toggle.live {
      border-color: rgba(239, 68, 68, 0.75);
      background: rgba(239, 68, 68, 0.16);
      color: #fca5a5;
    }
    .mode-toggle.dry {
      border-color: rgba(245, 158, 11, 0.65);
      background: rgba(245, 158, 11, 0.14);
      color: #fcd34d;
    }

    /* Telemetry / Token Strip */
    .stats-row {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      font-size: 12px;
    }
    .stat-pill {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 4px 10px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .stat-label { color: var(--muted); }
    .stat-val { font-weight: 700; font-variant-numeric: tabular-nums; }
    .stat-val.cost { color: #34d399; }
    .stat-val.fps { color: #60a5fa; }

    /* Main Split Workspace */
    main {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 380px;
      min-height: 0;
    }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; grid-template-rows: 1fr 300px; }
    }

    /* Left: Game Feed + DualSense Controller Deck */
    .stage {
      display: flex;
      flex-direction: column;
      background: #060910;
      border-right: 1px solid var(--border);
      min-height: 0;
    }
    .video-box {
      position: relative;
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      min-height: 0;
      padding: 10px 12px;
    }
    .video-box img {
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      border-radius: 10px;
      border: 1px solid var(--border);
      box-shadow: 0 12px 32px rgba(0,0,0,0.55);
      background: #0e1420;
      object-fit: contain;
    }
    .hud-top {
      position: absolute;
      top: 18px;
      left: 18px;
      right: 18px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      pointer-events: none;
    }
    .hud-badge {
      pointer-events: auto;
      background: rgba(11, 15, 23, 0.8);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255,255,255,0.12);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 12px;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .active-keys-hud {
      position: absolute;
      bottom: 18px;
      left: 18px;
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      pointer-events: none;
    }
    .key-chip {
      background: rgba(59, 130, 246, 0.92);
      color: #fff;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 700;
      box-shadow: 0 0 14px var(--accent-glow);
    }

    /* Live DualSense Visual Deck */
    .controller-deck {
      background: var(--panel);
      border-top: 1px solid var(--border);
      padding: 10px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-shrink: 0;
    }
    .dualsense-wrap {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    svg.dualsense {
      width: 310px;
      height: 150px;
      user-select: none;
      filter: drop-shadow(0 6px 16px rgba(0, 0, 0, 0.6));
    }
    .ds-btn {
      cursor: pointer;
      transition: fill 0.08s ease, stroke 0.08s ease, filter 0.08s ease;
    }
    .ds-btn:hover {
      filter: brightness(1.35);
    }
    .ds-btn.active {
      fill: #3b82f6 !important;
      stroke: #93c5fd !important;
      filter: drop-shadow(0 0 10px #3b82f6) brightness(1.3);
    }
    .ds-btn.active-cross {
      fill: #3b82f6 !important;
      stroke: #bfdbfe !important;
      filter: drop-shadow(0 0 12px #3b82f6);
    }
    .ds-btn.active-circle {
      fill: #ef4444 !important;
      stroke: #fecaca !important;
      filter: drop-shadow(0 0 12px #ef4444);
    }
    .ds-btn.active-square {
      fill: #ec4899 !important;
      stroke: #fbcfe8 !important;
      filter: drop-shadow(0 0 12px #ec4899);
    }
    .ds-btn.active-triangle {
      fill: #10b981 !important;
      stroke: #a7f3d0 !important;
      filter: drop-shadow(0 0 12px #10b981);
    }
    #leftStickKnob {
      transition: transform 0.07s ease-out, fill 0.08s ease;
    }

    /* Jev Probability Meters */
    .jev-panel {
      flex: 1;
      min-width: 220px;
      max-width: 420px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 11.5px;
    }
    .jev-title {
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-weight: 700;
      font-size: 11px;
      letter-spacing: 0.4px;
    }
    .prob-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 5px 12px;
    }
    .prob-row {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .prob-name {
      width: 68px;
      color: var(--text);
      font-weight: 600;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .prob-bar-bg {
      flex: 1;
      height: 6px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
    }
    .prob-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #3b82f6, #60a5fa);
      border-radius: 999px;
      transition: width 0.15s ease;
    }
    .prob-pct {
      width: 30px;
      text-align: right;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }

    /* Right: AI Command Stream */
    .sidebar {
      display: flex;
      flex-direction: column;
      background: var(--panel);
      min-height: 0;
    }
    .sidebar-header {
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      font-weight: 700;
    }
    .error-banner {
      display: none;
      margin: 10px 12px 0;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fecaca;
      font-size: 12px;
      line-height: 1.5;
      white-space: pre-wrap;
    }
    .feed {
      flex: 1;
      overflow-y: auto;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .empty-feed {
      color: var(--muted);
      font-size: 13px;
      text-align: center;
      margin-top: 40px;
      line-height: 1.7;
    }
    .card {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 12.5px;
    }
    .card-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      color: var(--muted);
      font-size: 11.5px;
    }
    .card-keys {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .pill {
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }
    .pill-live { background: rgba(239,68,68,0.2); color: #fca5a5; }
    .pill-dry { background: rgba(245,158,11,0.2); color: #fcd34d; }
    .pill-key { background: rgba(59,130,246,0.24); color: #93c5fd; }
    .pill-wait { background: rgba(148,163,184,0.18); color: #cbd5e1; }
    .card-obs { color: var(--text); line-height: 1.45; }
    .card-reason { color: var(--muted); line-height: 1.45; }
  </style>
</head>
<body>
  <header>
    <div class="top-row">
      <div class="brand">
        <span class="brand-dot" id="statusDot"></span>
        <span>PS5 GEMINI STUDIO</span>
      </div>

      <div class="goal-wrap">
        <input id="goalInput" class="goal-input" type="text" placeholder="輸入 AI 目標，例如：玩 GTA6，進入遊戲並開車探索城市..." />
        <button id="updateGoalBtn" title="即時套用新目標">更新目標</button>
      </div>

      <select id="modelSelect" title="決策引擎模式">
        <option value="gemini-decision-1">gemini-decision-1（Jev 極速 • 0 Out Tok）</option>
        <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite（深度推理）</option>
      </select>

      <select id="paceSelect" title="AI 決策間隔（越慢越省 Token）">
        <option value="1.5">省 Token（1.5s/步）</option>
        <option value="0.6" selected>標準（0.6s/步）</option>
        <option value="0.15">極速（0.15s/步）</option>
      </select>

      <label id="modeToggle" class="mode-toggle dry" title="點此切換 DRY-RUN 與 LIVE 實際操控">
        <input id="liveCheckbox" type="checkbox" style="display:none" />
        <span id="modeLabel">DRY-RUN（點我切 LIVE）</span>
      </label>

      <button id="startBtn" class="btn-primary">▶ 開始 AI 玩遊戲</button>
      <button id="stopBtn" class="btn-danger">■ 停止 / 釋放</button>
    </div>

    <div class="stats-row">
      <div class="stat-pill"><span class="stat-label">串流 FPS</span><span id="fpsVal" class="stat-val fps">0 / 30</span></div>
      <div class="stat-pill"><span class="stat-label">手把更新</span><span class="stat-val">30 Hz</span></div>
      <div class="stat-pill"><span class="stat-label">Input Tokens</span><span id="promptTok" class="stat-val">0</span></div>
      <div class="stat-pill"><span class="stat-label">Output Tokens</span><span id="outputTok" class="stat-val">0</span></div>
      <div class="stat-pill"><span class="stat-label">Total Tokens</span><span id="totalTok" class="stat-val">0</span></div>
      <div class="stat-pill"><span class="stat-label">預估費用</span><span id="costVal" class="stat-val cost">$0.000000</span></div>
      <div class="stat-pill"><span class="stat-label">決策延遲</span><span id="latencyVal" class="stat-val">-</span></div>
      <button id="resetStatsBtn" style="padding:4px 9px;font-size:11.5px;">歸零統計</button>
    </div>
  </header>

  <main>
    <section class="stage">
      <div class="video-box">
        <div class="hud-top">
          <div class="hud-badge">
            <span id="streamText">連線 chiaki-ng 中...</span>
            <button id="reconnectBtn" style="padding:2px 8px;font-size:11px;">重連視窗</button>
          </div>
          <div class="hud-badge" id="resBadge">-</div>
        </div>

        <img id="videoFeed" src="/stream.mjpeg" alt="chiaki-ng PS5 Live Stream" />

        <div class="active-keys-hud" id="activeKeysHud"></div>
      </div>

      <!-- Real-Time Visual PS5 DualSense Controller + Jev Probability HUD -->
      <div class="controller-deck">
        <div class="dualsense-wrap">
          <svg class="dualsense" viewBox="0 0 360 175" xmlns="http://www.w3.org/2000/svg" aria-label="PS5 DualSense Live Controller">
            <!-- L1 / R1 Shoulder Bumpers -->
            <rect id="btn-l1" class="ds-btn" x="48" y="10" width="64" height="16" rx="7" fill="#1e293b" stroke="#475569" stroke-width="1.5" onclick="manualPress(['l1'])" />
            <text x="80" y="22" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">L1</text>

            <rect id="btn-r1" class="ds-btn" x="248" y="10" width="64" height="16" rx="7" fill="#1e293b" stroke="#475569" stroke-width="1.5" onclick="manualPress(['r1'])" />
            <text x="280" y="22" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">R1</text>

            <!-- DualSense Body Silhouette -->
            <path d="M52,32 C34,34 22,52 16,84 C10,118 14,154 32,162 C48,169 64,148 80,126 C94,116 112,114 134,114 L226,114 C248,114 266,116 280,126 C296,148 312,169 328,162 C346,154 350,118 344,84 C338,52 326,34 308,32 L242,28 L118,28 Z"
                  fill="#182234" stroke="#334155" stroke-width="2" />

            <!-- Touchpad -->
            <rect id="btn-touchpad" class="ds-btn" x="132" y="32" width="96" height="44" rx="7" fill="#0f172a" stroke="#3b82f6" stroke-opacity="0.45" stroke-width="1.5" onclick="manualPress(['touchpad'])" />
            <text x="180" y="57" text-anchor="middle" fill="#64748b" font-size="9" font-weight="700" pointer-events="none">TOUCHPAD</text>

            <!-- Options Button -->
            <rect id="btn-options" class="ds-btn" x="234" y="38" width="12" height="20" rx="5" fill="#1e293b" stroke="#475569" stroke-width="1.2" onclick="manualPress(['options'])" />
            <text x="240" y="34" text-anchor="middle" fill="#64748b" font-size="7.5" font-weight="700" pointer-events="none">OPT</text>

            <!-- D-Pad -->
            <rect id="btn-move_forward" class="ds-btn" x="72" y="42" width="18" height="20" rx="4" fill="#1e293b" stroke="#475569" stroke-width="1.4" onclick="manualPress(['move_forward'])" />
            <text x="81" y="55" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">▲</text>

            <rect id="btn-move_back" class="ds-btn" x="72" y="78" width="18" height="20" rx="4" fill="#1e293b" stroke="#475569" stroke-width="1.4" onclick="manualPress(['move_back'])" />
            <text x="81" y="92" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">▼</text>

            <rect id="btn-move_left" class="ds-btn" x="50" y="61" width="20" height="18" rx="4" fill="#1e293b" stroke="#475569" stroke-width="1.4" onclick="manualPress(['move_left'])" />
            <text x="60" y="74" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">◀</text>

            <rect id="btn-move_right" class="ds-btn" x="92" y="61" width="20" height="18" rx="4" fill="#1e293b" stroke="#475569" stroke-width="1.4" onclick="manualPress(['move_right'])" />
            <text x="102" y="74" text-anchor="middle" fill="#cbd5e1" font-size="10" font-weight="700" pointer-events="none">▶</text>

            <!-- Left Analog Stick (animates on directional input!) -->
            <circle cx="132" cy="100" r="20" fill="#0b1220" stroke="#334155" stroke-width="1.5" />
            <g id="leftStickKnob">
              <circle cx="132" cy="100" r="13" fill="#25344d" stroke="#64748b" stroke-width="1.5" />
              <text x="132" y="103" text-anchor="middle" fill="#94a3b8" font-size="8" font-weight="700" pointer-events="none">L</text>
            </g>

            <!-- Right Analog Stick -->
            <circle cx="228" cy="100" r="20" fill="#0b1220" stroke="#334155" stroke-width="1.5" />
            <circle cx="228" cy="100" r="13" fill="#25344d" stroke="#64748b" stroke-width="1.5" />
            <text x="228" y="103" text-anchor="middle" fill="#94a3b8" font-size="8" font-weight="700" pointer-events="none">R</text>

            <!-- Face Buttons: Triangle, Circle, Cross, Square -->
            <circle id="btn-triangle" class="ds-btn" cx="279" cy="48" r="12" fill="#1e293b" stroke="#10b981" stroke-width="1.6" onclick="manualPress(['triangle'])" />
            <text x="279" y="52" text-anchor="middle" fill="#34d399" font-size="11" font-weight="800" pointer-events="none">△</text>

            <circle id="btn-circle" class="ds-btn" cx="303" cy="70" r="12" fill="#1e293b" stroke="#ef4444" stroke-width="1.6" onclick="manualPress(['circle'])" />
            <text x="303" y="74" text-anchor="middle" fill="#f87171" font-size="11" font-weight="800" pointer-events="none">○</text>

            <circle id="btn-cross" class="ds-btn" cx="279" cy="92" r="12" fill="#1e293b" stroke="#3b82f6" stroke-width="1.6" onclick="manualPress(['cross'])" />
            <text x="279" y="96" text-anchor="middle" fill="#60a5fa" font-size="11" font-weight="800" pointer-events="none">✕</text>

            <circle id="btn-square" class="ds-btn" cx="255" cy="70" r="12" fill="#1e293b" stroke="#ec4899" stroke-width="1.6" onclick="manualPress(['square'])" />
            <text x="255" y="74" text-anchor="middle" fill="#f472b6" font-size="11" font-weight="800" pointer-events="none">□</text>
          </svg>
        </div>

        <div class="jev-panel">
          <div class="jev-title">
            <span>⚡ JEV SYSTEM-1 即時動作機率分佈</span>
            <span id="jevStatus" style="color:#60a5fa;">待機中</span>
          </div>
          <div id="probGrid" class="prob-grid">
            <div style="color:var(--muted);grid-column:1 / -1;">
              點擊上方「<b>▶ 開始 AI 玩遊戲</b>」啟動 Jev 極速反射決策（0 Output Tokens），即時顯示各按鍵信心度並點亮左側 DualSense 手把。
            </div>
          </div>
        </div>
      </div>
    </section>

    <aside class="sidebar">
      <div class="sidebar-header">
        <span>即時 AI 決策與指令流</span>
        <span id="stepCountBadge" style="color:var(--muted);font-weight:500;">0 步</span>
      </div>
      <div id="errorBanner" class="error-banner"></div>
      <div id="feed" class="feed">
        <div class="empty-feed">
          尚未開始 AI 操控。<br/>
          1. 點上方切換 <b>LIVE（實際按鍵）</b>（需開啟 macOS 輔助使用權限）<br/>
          2. 按「<b>▶ 開始 AI 玩遊戲</b>」，手把會即時點亮並操控 GTA6！
        </div>
      </div>
    </aside>
  </main>

  <script>
    const goalInput = document.getElementById('goalInput');
    const modelSelect = document.getElementById('modelSelect');
    const paceSelect = document.getElementById('paceSelect');
    const liveCheckbox = document.getElementById('liveCheckbox');
    const modeToggle = document.getElementById('modeToggle');
    const modeLabel = document.getElementById('modeLabel');
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const updateGoalBtn = document.getElementById('updateGoalBtn');
    const resetStatsBtn = document.getElementById('resetStatsBtn');
    const reconnectBtn = document.getElementById('reconnectBtn');
    const feedEl = document.getElementById('feed');
    const errorBanner = document.getElementById('errorBanner');
    const activeKeysHud = document.getElementById('activeKeysHud');
    const leftStickKnob = document.getElementById('leftStickKnob');
    const probGrid = document.getElementById('probGrid');
    const jevStatus = document.getElementById('jevStatus');

    let goalInitialized = false;
    let renderedSteps = new Set();

    const ALL_DS_KEYS = [
      'move_forward', 'move_back', 'move_left', 'move_right',
      'cross', 'circle', 'square', 'triangle',
      'l1', 'r1', 'options', 'touchpad'
    ];

    function fmtNum(n) {
      return Number(n || 0).toLocaleString('en-US');
    }

    function escapeHtml(str) {
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function updateModeUI(isLive) {
      liveCheckbox.checked = !!isLive;
      if (isLive) {
        modeToggle.className = 'mode-toggle live';
        modeLabel.textContent = 'LIVE（實際操控中）';
      } else {
        modeToggle.className = 'mode-toggle dry';
        modeLabel.textContent = 'DRY-RUN（點我切 LIVE）';
      }
    }

    function updateDualSense(activeKeys) {
      const set = new Set(activeKeys || []);
      for (const k of ALL_DS_KEYS) {
        const el = document.getElementById('btn-' + k);
        if (!el) continue;
        el.classList.remove('active', 'active-cross', 'active-circle', 'active-square', 'active-triangle');
        if (set.has(k)) {
          if (k === 'cross' || k === 'circle' || k === 'square' || k === 'triangle') {
            el.classList.add('active-' + k);
          } else {
            el.classList.add('active');
          }
        }
      }

      // Animate Left Stick deflection
      let dx = 0, dy = 0;
      if (set.has('move_left')) dx -= 9;
      if (set.has('move_right')) dx += 9;
      if (set.has('move_forward')) dy -= 9;
      if (set.has('move_back')) dy += 9;
      leftStickKnob.style.transform = `translate(${dx}px, ${dy}px)`;
    }

    function renderJevProbs(jev) {
      if (!jev) return;
      jevStatus.textContent = `Move: ${jev.moveChoice} (${Math.round(jev.moveConfidence*100)}%) • Btn: ${jev.buttonChoice} (${Math.round(jev.buttonConfidence*100)}%)`;

      const entries = [];
      for (const [k, v] of Object.entries(jev.moveProbabilities || {})) {
        if (k !== 'none') entries.push({ name: k.replace('move_', '↕ '), prob: v });
      }
      for (const [k, v] of Object.entries(jev.buttonProbabilities || {})) {
        if (k !== 'none') entries.push({ name: k, prob: v });
      }
      entries.sort((a, b) => b.prob - a.prob);
      const top = entries.slice(0, 6);

      probGrid.innerHTML = top.map(item => {
        const pct = Math.round(item.prob * 100);
        return `
          <div class="prob-row">
            <span class="prob-name">${escapeHtml(item.name)}</span>
            <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%"></div></div>
            <span class="prob-pct">${pct}%</span>
          </div>
        `;
      }).join('');
    }

    function renderDecisionCard(ev) {
      const card = document.createElement('div');
      card.className = 'card';
      const modePill = ev.isLive
        ? '<span class="pill pill-live">LIVE</span>'
        : '<span class="pill pill-dry">DRY-RUN</span>';
      const keysHtml = (ev.keys && ev.keys.length > 0)
        ? ev.keys.map(k => `<span class="pill pill-key">${escapeHtml(k)}</span>`).join('')
        : '<span class="pill pill-wait">wait</span>';

      card.innerHTML = `
        <div class="card-top">
          <span>#${ev.step} • ${ev.timestamp} ${modePill}</span>
          <span>${fmtNum(ev.totalTokens)} tok • ${ev.latencyMs}ms</span>
        </div>
        <div class="card-keys">
          ${keysHtml}
          <span style="color:var(--muted);font-size:11.5px;">${Number(ev.duration).toFixed(2)}s</span>
          <span style="color:#34d399;font-size:11px;margin-left:auto;">+$${Number(ev.stepCostUSD).toFixed(6)}</span>
        </div>
        <div class="card-obs">${escapeHtml(ev.observation)}</div>
        <div class="card-reason">${escapeHtml(ev.reasoning)}</div>
      `;
      return card;
    }

    function applyState(st) {
      if (!goalInitialized && st.goal) {
        goalInput.value = st.goal;
        goalInitialized = true;
      }
      if (st.model && document.activeElement !== modelSelect) {
        modelSelect.value = st.model;
      }
      updateModeUI(st.isLive);
      updateDualSense(st.activeKeys);
      if (st.lastJev) renderJevProbs(st.lastJev);

      startBtn.disabled = st.isRunning;
      startBtn.textContent = st.isRunning ? '● AI 遊玩中...' : '▶ 開始 AI 玩遊戲';

      const statusDot = document.getElementById('statusDot');
      statusDot.style.background = st.isRunning ? '#ef4444' : (st.stream.connected ? '#10b981' : '#f59e0b');
      statusDot.style.boxShadow = `0 0 8px ${statusDot.style.background}`;

      document.getElementById('fpsVal').textContent = `${Math.round(st.stream.fps)} / ${st.stream.targetFPS}`;
      document.getElementById('streamText').textContent = st.stream.connected
        ? `chiaki-ng 已連線 • ${Math.round(st.stream.fps)} FPS`
        : '等待 chiaki-ng 視窗...';
      document.getElementById('resBadge').textContent = st.stream.resolution || '-';

      document.getElementById('promptTok').textContent = fmtNum(st.stats.promptTokens);
      document.getElementById('outputTok').textContent = fmtNum(st.stats.outputTokens + st.stats.thoughtTokens);
      document.getElementById('totalTok').textContent = fmtNum(st.stats.totalTokens);
      document.getElementById('costVal').textContent = '$' + Number(st.stats.estimatedCostUSD || 0).toFixed(6);
      document.getElementById('latencyVal').textContent = st.stats.lastLatencyMs ? `${st.stats.lastLatencyMs} ms` : '-';
      document.getElementById('stepCountBadge').textContent = `${st.stats.requests} 步`;

      activeKeysHud.innerHTML = (st.activeKeys || [])
        .map(k => `<span class="key-chip">🎮 ${escapeHtml(k)}</span>`).join('');

      const err = st.lastError || st.stream.lastError;
      if (err) {
        errorBanner.style.display = 'block';
        errorBanner.textContent = err;
      } else {
        errorBanner.style.display = 'none';
      }

      if (st.recentDecisions && st.recentDecisions.length > 0) {
        if (renderedSteps.size === 0) {
          feedEl.innerHTML = '';
          for (const ev of st.recentDecisions) {
            renderedSteps.add(ev.step);
            feedEl.appendChild(renderDecisionCard(ev));
          }
        }
      } else if (st.stats.requests === 0 && renderedSteps.size > 0) {
        renderedSteps.clear();
        feedEl.innerHTML = '<div class="empty-feed">統計已歸零。點擊「<b>▶ 開始 AI 玩遊戲</b>」繼續。</div>';
      }
    }

    async function postJSON(url, payload = {}) {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      return res.json();
    }

    startBtn.addEventListener('click', () => {
      postJSON('/api/start', {
        goal: goalInput.value,
        live: liveCheckbox.checked,
        model: modelSelect.value,
        interval: parseFloat(paceSelect.value)
      });
    });

    stopBtn.addEventListener('click', () => postJSON('/api/stop'));

    updateGoalBtn.addEventListener('click', () => {
      postJSON('/api/goal', {
        goal: goalInput.value,
        live: liveCheckbox.checked,
        model: modelSelect.value
      });
    });

    goalInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') updateGoalBtn.click();
    });

    modeToggle.addEventListener('click', (e) => {
      e.preventDefault();
      const nextLive = !liveCheckbox.checked;
      updateModeUI(nextLive);
      postJSON('/api/goal', { live: nextLive });
    });

    modelSelect.addEventListener('change', () => {
      postJSON('/api/goal', { model: modelSelect.value });
    });

    paceSelect.addEventListener('change', () => {
      postJSON('/api/goal', { interval: parseFloat(paceSelect.value) });
    });

    resetStatsBtn.addEventListener('click', () => postJSON('/api/reset-stats'));
    reconnectBtn.addEventListener('click', () => {
      postJSON('/api/reconnect');
      document.getElementById('videoFeed').src = '/stream.mjpeg?t=' + Date.now();
    });

    window.manualPress = async function(keys) {
      updateDualSense(keys);
      const res = await postJSON('/api/press', { keys, duration: 0.16 });
      if (res && res.error) {
        errorBanner.style.display = 'block';
        errorBanner.textContent = res.error;
      }
    };

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') postJSON('/api/stop');
    });

    const es = new EventSource('/events');
    es.addEventListener('state', (e) => {
      try { applyState(JSON.parse(e.data)); } catch (_) {}
    });
    es.addEventListener('decision', (e) => {
      try {
        const ev = JSON.parse(e.data);
        if (renderedSteps.has(ev.step)) return;
        if (renderedSteps.size === 0) feedEl.innerHTML = '';
        renderedSteps.add(ev.step);
        feedEl.prepend(renderDecisionCard(ev));
        while (feedEl.children.length > 50) {
          feedEl.removeChild(feedEl.lastChild);
        }
      } catch (_) {}
    });
  </script>
</body>
</html>
"""#
}
