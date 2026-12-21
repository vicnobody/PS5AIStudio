# PS5 AI Studio (`PS5AIStudio`)

Native macOS (Apple Silicon) **PS5 Remote Play + Real-Time Local/Cloud AI Gameplay & BEV World-Modeling Studio** built in Swift.

Directly embeds `libchiaki` + Apple `VideoToolbox` zero-copy 60 FPS H.264 decoding + `GameController.framework` DualSense passthrough, running a 3-lane **CPU / GPU / Apple Neural Engine (ANE)** perception & decision pipeline:

- **⚡ 60 Hz System 0 Reflex & BEV World Model** — Real-time Bird's-Eye-View (BEV) occupancy map, ego-compensated moving/static vehicle tracking, depth corridor steering, TTC collision avoidance, stair/vault/wall traversability, and double-tap `R3` camera recentering.
- **🧠 Dedicated Apple Silicon ANE + GPU Perception** —
  - `DepthAnythingV2SmallF16` on **ANE** (3D road/obstacle depth)
  - `YOLO11n` / `YOLO26n` on **GPU** (80-class vehicle/pedestrian detection)
  - `FastViT-T8` on **ANE** (vehicle subtype classification + Ego World Memory)
  - `MobileCLIP-S0` on **ANE** (5-tile fixed-keyword semantic awareness)
  - Local **MLX VLM** (`local_d1/server.py`, menu-only gated so GPU stays free during gameplay)
- **☁️ Cloud Gemini Action Macro Planner** (`gemini-2.5-flash`) — high-level strategy & cloud debug loop.
- **🎮 Physical DualSense Passthrough & 🎓 Manual-Stop Training Recorder** — zero-latency DualSense play, auto-takeover, 30 FPS H.264 + 19-dim DualSense recording, and LeRobot v3.0 export.
- **🌐 Built-in Live Web Dashboard & 0-Second BEV Hot-Tuning** (`http://127.0.0.1:8766`) — real-time MJPEG stream, BEV snapshot API, live `config/bev_tuning.json` sliders, and self-test endpoints.

---

## Requirements

- **macOS 14.0+** on **Apple Silicon (M1 / M2 / M3 / M4)**
- **Xcode Command Line Tools** (`xcode-select --install`)
- **Homebrew** ([brew.sh](https://brew.sh))
- **PS5 paired once with `chiaki-ng`** on your LAN (PS5 AI Studio reads credentials automatically from Chiaki's local macOS config; no secrets are stored in this repo)

---

## One-Command Quick Start（新手一鍵安裝）

Clone the repository and run `./scripts/setup.sh`. It automatically installs Homebrew dependencies, compiles `libchiaki`, downloads **all CoreML + MLX AI models**, builds the **Release** app bundle, and runs diagnostics:

```bash
git clone https://github.com/vicnobody/PS5AIStudio.git
cd PS5AIStudio

# 1. One-command full setup (Homebrew + libchiaki + ALL AI models + Release build + Doctor check)
./scripts/setup.sh

# (Optional) CoreML models only without the ~500MB local MLX VLM:
# ./scripts/setup.sh --coreml-only

# 2. Add your Gemini API key (optional, for Cloud Gemini planner)
# Edit .env and set GEMINI_API_KEY=...

# 3. Launch PS5 AI Studio
open "dist/PS5 AI Studio.app"
```

Web Dashboard & Live Tuning UI: **`http://127.0.0.1:8766`**

---

## Installing / Updating Individual AI Models

You can also install or re-download any AI model individually at any time:

```bash
./scripts/install_models.sh all          # All CoreML + Local MLX VLM
./scripts/install_models.sh coreml       # DepthAnythingV2 + YOLO11n + FastViT-T8 + MobileCLIP-S0
./scripts/install_models.sh depth        # Apple DepthAnythingV2SmallF16 (~48 MB)
./scripts/install_models.sh yolo         # YOLO11n CoreML (~6 MB)
./scripts/install_models.sh fastvit      # Apple FastViT-T8 F16 (~8 MB)
./scripts/install_models.sh mobileclip   # Apple MobileCLIP-S0 Image Encoder (~22 MB)
./scripts/install_models.sh jev          # Local MLX VLM (LiquidAI/d1-omni-600M-MLX-8bit)
```

| Model | Engine | Purpose | Source |
|---|---|---|---|
| `DepthAnythingV2SmallF16` | CoreML ANE | 3D depth map & obstacle corridor | `apple/coreml-depth-anything-v2-small` |
| `yolo11n` (or `yolo26n`) | CoreML GPU | Real-time 80-class object detection | HuggingFace / Ultralytics |
| `FastViTT8F16` | CoreML ANE | Vehicle subtype classification | `apple/coreml-fastvit-t8` |
| `mobileclip_s0_image` | CoreML ANE | 5-tile semantic keyword matching | `apple/coreml-mobileclip` |
| `mobileclip_s0_gta6_prompts.json` | Included in repo | Precomputed 18-concept embeddings | `models/mobileclip_s0_gta6_prompts.json` |
| `d1-omni-600M-MLX-8bit` | Apple MLX (Menu-only) | Local VLM menu/scene reasoning | `LiquidAI/d1-omni-600M-MLX-8bit` |

---

## Debugging & Self-Diagnostics（除錯與自我檢測）

### 1. One-Command Environment & Runtime Doctor
Run this anytime something fails to build, a model is missing, or the app won't connect:

```bash
./scripts/doctor.sh
```

It checks Apple Silicon/Swift, Homebrew libraries, `vendor/lib/libchiaki_all.a`, `.env`, Chiaki PS5 pairing, every CoreML/MLX model, live HTTP endpoints (`8766`), and recent macOS crash reports (`~/Library/Logs/DiagnosticReports/PS5GeminiAgent-*.ips`).

### 2. Live HTTP Debug Endpoints (while App is running on port `8766`)
```bash
# Overall runtime status (streaming FPS, Depth Hz, VLM state, active policy)
curl -s http://127.0.0.1:8766/api/status | python3 -m json.tool

# Run built-in perception & policy self-tests (Tracking/Flow, Traversability, MobileCLIP, PolicyArbiter, etc.)
curl -s http://127.0.0.1:8766/api/perception_selftest | python3 -m json.tool

# Inspect live BEV World Model snapshot
curl -s http://127.0.0.1:8766/api/bev_snapshot | python3 -m json.tool

# Hot-tune BEV parameters without restarting the app
curl -s http://127.0.0.1:8766/api/bev_tuning | python3 -m json.tool
```

### 3. Build, Deploy & Automated Tests
```bash
# Build Release binary (always use Release for real-time 60 FPS performance)
swift build -c release --disable-sandbox

# Package & codesign .app bundle
./scripts/deploy_app.sh

# Run Swift unit tests
swift test --disable-sandbox

# Run full offline verification suite
./scripts/run_all_tests.sh
```

### 4. Common Troubleshooting
- **Build fails with missing `libchiaki_all.a` or headers**: Run `./scripts/build_chiaki_vendor.sh`.
- **No PS5 detected on LAN**: Pair your PS5 once with `chiaki-ng` on the same Mac so Chiaki writes its local credentials plist, and allow macOS Local Network permission for `PS5 AI Studio`.
- **Web dashboard says `dashboard.html` missing**: Ensure `web/dashboard.html` exists in the repo root (or set `PS5_STUDIO_ROOT` in `.env` if launching `.app` from outside the repo).
- **App crashed**: Run `./scripts/doctor.sh` to locate the latest `.ips` crash report in `~/Library/Logs/DiagnosticReports/`.

---

## Project Structure

```text
├── Package.swift
├── Sources/
│   ├── CLibChiaki/                # C bridge wrapping libchiaki (WoL, 60 FPS H.264, DualSense TX)
│   └── PS5GeminiAgent/
│       ├── AI/                    # Cloud Gemini Macro Planner & Decisions clients
│       ├── Contracts/             # BEVRenderSnapshot, WorldStateSnapshot, BEVTuningStore (0s hot-reload)
│       ├── Policies/              # CameraRecenterPolicy, PolicyArbiter
│       ├── Native/                # NativeStudioView, NativeChiakiSession, ANEPerceptor,
│       │                          # HorizonDepthSemBEVEngine, OccupancyBEVMapper, FSDPerceptionEngine,
│       │                          # MultiTileVisionEncoder, VehicleLabelAndWorldMemory, TrackingAndFlow
│       ├── Config/                # AppConfig, GameSkill, Keymap, TelemetryDatabase
│       └── MCP/                   # Stdio JSON-RPC 2.0 MCP Server
├── Tests/PS5GeminiAgentTests/     # Swift Testing unit tests
├── web/dashboard.html             # Hot-reloadable live Web UI & BEV tuner
├── config/                        # Game skill packs & bev_tuning.json
├── scripts/
│   ├── setup.sh                   # One-command new-user bootstrap
│   ├── doctor.sh                  # One-command environment, model & runtime diagnostics
│   ├── build_chiaki_vendor.sh     # Automated libchiaki static library builder
│   ├── install_models.sh          # Unified CoreML + MLX AI model installer
│   ├── deploy_app.sh              # Release .app packager & codesigner
│   └── run_all_tests.sh           # Offline verification suite
├── local_d1/server.py             # Local Apple MLX VLM server (menu-only gated)
└── lerobot_ps5/act_server.py      # Apple MPS 30Hz LeRobot ACT inference server
```

## License

For personal research & educational experimentation. `chiaki-ng` core components remain under their upstream license.
