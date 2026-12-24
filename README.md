# PS5 AI Studio (`PS5AIStudio`)

Native macOS (Apple Silicon) **PS5 Remote Play + Real-Time CoreML ANE V3 World Model + Dual-Slot JS FSM + Public Web Controller Studio** built in Swift.

Directly embeds `libchiaki` + Apple `VideoToolbox` zero-copy 60 FPS H.264 decoding + `GameController.framework` DualSense passthrough, combining neural world modeling on the Apple Neural Engine (ANE) with deterministic sub-millisecond reflex control.

---

## V3 Architecture Overview

1. **Native macOS Swift App (`Sources/`)**
   - Zero-copy `libchiaki` + `VideoToolbox` 60 FPS H.264 decode & 60 Hz DualSense TX with instant physical-controller human takeover, pure training recording mode, and background-resident menu bar mode.
   - Embedded native LAN HTTP server (`http://127.0.0.1:8766`) serving live H.264/MJPEG video, clean `/api/frame.jpg`, V3 telemetry, and controller endpoints (with `GET /` redirecting to the standalone Web Gateway on `:8767`).
2. **CoreML ANE V3 World Model (`world_model/`)**
   - `VisionV3_ConvNeXtFemto` (CoreML ANE): 288×512 multi-task perception (depth clearance L/C/R, road/semseg, object detection, 13-class S1 game state, QTE detection, `z_wm` latent).
   - `WorldModelV3_EgoMemory_RoPE` (CoreML ANE): 32-frame RoPE causal memory ring + CLIP intent embedding predicting continuous DualSense actions, 5-step trajectory, calibrated collision risk, stuck probability, and OOD confidence.
   - Training/evaluation pipeline (`world_model/v3_pipeline/`), 6-stage live audit & 10s clip triage (`world_model/v3_live_audit/`), and interactive showcase (`world_model/v3_showcase_site/`).
3. **Minimal Core v0.1 Dual-Slot JS FSM (`V3MinimalFSMHost` + `config/fsm/`)**
   - `JavaScriptCore`-hosted 60 Hz hot-loadable FSM with two isolated slots: persistent static guards (`config/fsm/static_guards.js`) and dynamic QTE/task scripts (`config/fsm/qte_lockpick.js`, `config/fsm/qte_mash_square.js`).
   - Backed by `V3MinimalCPUFeatureMatcher` (<0.3 ms CPU, 0% Metal GPU) with **native Swift live signature extraction (`POST /api/v3/fsm/extract`, ~5 ms CPU, 0% GPU)** alongside offline extraction (`world_model/v3_live_audit/extract_feature_sig.py`).
4. **Public Web Controller API (`/api/control`, `/help`, `POST /api/v3/fsm/extract`) + Standalone Web Gateway**
   - Self-documenting HTTP API on `http://127.0.0.1:8766`: `/help`, `/help/status`, `/help/fsm`, `/help/control`, `POST /api/control`, `POST /api/v3/fsm/extract`, and `/api/v3/*` (`status`, `config`, `rules`, `goal`, `depth.jpg`, `semseg.jpg`, `record/start`, `record/stop`, `fsm/*`).
   - Decoupled FastAPI Web Gateway (`scripts/ps5_web_gateway.py`, port `8767`) providing a responsive control UI, live telemetry, WebCodecs 60 FPS video, and V3 hard-example tagging.
5. **On-Demand Local MLX VLM Menu Searcher (`local_d1/`)**
   - Optional menu-only local Apple MLX VLM (`local_d1/server.py`, port `8787`) invoked on demand by `VLMMenuCatalogAndSearcher.swift` for pause/map/menu navigation without consuming runtime budget during gameplay.

---

## Requirements

- **macOS 14.0+** on **Apple Silicon (M1 / M2 / M3 / M4)**
- **Xcode Command Line Tools** (`xcode-select --install`)
- **Homebrew** ([brew.sh](https://brew.sh))
- **PS5 paired once with `chiaki-ng`** on your LAN (PS5 AI Studio reads credentials from Chiaki's local macOS config; no secrets are stored in this repo)

---

## One-Command Quick Start（新手一鍵安裝）

Clone the repository and run `./scripts/setup.sh`. It automatically installs Homebrew dependencies, compiles `libchiaki`, downloads **CoreML + MLX AI models**, builds the **Release** app bundle, and runs diagnostics:

```bash
git clone https://github.com/vicnobody/PS5AIStudio.git
cd PS5AIStudio

# 1. One-command full setup (Homebrew + libchiaki + AI models + Release build + Doctor check)
./scripts/setup.sh

# (Optional) CoreML models only without the ~500MB local MLX VLM:
# ./scripts/setup.sh --coreml-only

# 2. Launch PS5 AI Studio
open "dist/PS5 AI Studio.app"

# 3. (Optional) Start the standalone Web Gateway UI on http://127.0.0.1:8767
./scripts/start_public_web.sh
```

- Native App HTTP & Public Controller API: **`http://127.0.0.1:8766`** (see **`/help`**)
- Standalone Web Gateway UI: **`http://127.0.0.1:8767`**

---

## Installing / Updating Individual AI Models

```bash
./scripts/install_models.sh all          # All CoreML + Local MLX VLM
./scripts/install_models.sh coreml       # DepthAnythingV2 + YOLO11n + FastViT-T8 + MobileCLIP-S0
./scripts/install_models.sh depth        # Apple DepthAnythingV2SmallF16 (~48 MB)
./scripts/install_models.sh yolo         # YOLO11n CoreML (~6 MB)
./scripts/install_models.sh fastvit      # Apple FastViT-T8 F16 (~8 MB)
./scripts/install_models.sh mobileclip   # Apple MobileCLIP-S0 Image Encoder (~22 MB)
./scripts/install_models.sh jev          # Local MLX VLM (LiquidAI/d1-omni-600M-MLX-8bit)
```

---

## Live API, Auditing & Self-Diagnostics（除錯與實機驗證）

### 1. One-Command Environment & Runtime Doctor
```bash
./scripts/doctor.sh
```

### 2. Live HTTP & Public Controller API (port `8766`)
```bash
# Self-documenting API index (status, FSM hot-reload, DualSense /api/control, V3 routes)
curl -s http://127.0.0.1:8766/help
curl -s http://127.0.0.1:8766/help/control
curl -s http://127.0.0.1:8766/help/fsm

# Send DualSense input via Public Web Controller API
curl -s -X POST http://127.0.0.1:8766/api/control \
  -H 'Content-Type: application/json' \
  -d '{"action":"tap","button":"cross","duration_ms":80}' | python3 -m json.tool

# Native Swift live CPU feature-signature extraction from current CVPixelBuffer (~5 ms, 0% GPU)
curl -s -X POST http://127.0.0.1:8766/api/v3/fsm/extract \
  -H 'Content-Type: application/json' \
  -d '{"roi":[0.45,0.45,0.55,0.55],"id":"qte_square_prompt_v1"}' | python3 -m json.tool

# V3 World Model live status, rules & session status
curl -s http://127.0.0.1:8766/api/v3/status | python3 -m json.tool
curl -s http://127.0.0.1:8766/api/v3/rules  | python3 -m json.tool
curl -s http://127.0.0.1:8766/api/status   | python3 -m json.tool
```

### 3. V3 Live Audit & 10-Second Clip Triage
```bash
# 6-stage live audit & zero-hallucination evidence verifier
local_d1/.venv/bin/python world_model/v3_live_audit/run_v3_6stage_audit.py --self-test

# 10-second clean clip capture & hard-example triage
local_d1/.venv/bin/python world_model/v3_live_audit/capture_10s_clip.py --self-test
```

### 4. Build, Deploy & Automated Tests
```bash
# Build Release binary (always use Release for real-time 60 FPS performance)
swift build -c release --disable-sandbox

# Package & codesign .app bundle
./scripts/deploy_app.sh

# Run Swift unit tests (WorldModelV3IntegrationTests & V3MinimalFSMTests)
swift test --disable-sandbox
```

### 5. Common Troubleshooting
- **Build fails with missing `libchiaki_all.a` or headers**: Run `./scripts/build_chiaki_vendor.sh`.
- **No PS5 detected on LAN**: Pair your PS5 once with `chiaki-ng` on the same Mac so Chiaki writes its local credentials plist, and grant macOS Local Network permission to `PS5 AI Studio`.
- **App crashed**: Run `./scripts/doctor.sh` to locate the latest `.ips` crash report in `~/Library/Logs/DiagnosticReports/`.

---

## Repository Layout (V3-Only)

```text
├── Package.swift
├── Sources/
│   ├── CLibChiaki/                # C bridge wrapping libchiaki (WoL, 60 FPS H.264, DualSense TX)
│   └── PS5GeminiAgent/
│       ├── Native/                # NativeChiakiSession, WorldModelV3Pipeline, V3RuleEngine,
│       │                          # V3MinimalFSMHost, V3MinimalCPUFeatureMatcher (match + live extract),
│       │                          # VLMMenuCatalogAndSearcher, NativeLANWebServer (/api/v3/*),
│       │                          # WebControllerAPI (/api/control, /help), WorldModelV3DashboardView,
│       │                          # NativeStudioView, SystemResourceMonitorView, LocalModelSetupSheet
│       └── Config/                # AppConfig, TelemetryDatabase
├── Tests/PS5GeminiAgentTests/     # Swift unit tests (WorldModelV3IntegrationTests, V3MinimalFSMTests)
├── world_model/
│   ├── v3_pipeline/               # V3 dataset curation, training, evaluation & CoreML ANE benchmark
│   ├── v3_live_audit/             # 6-stage live audit, 10s clip triage & offline feature signature extractor
│   └── v3_showcase_site/          # Interactive V3 research showcase
├── config/
│   ├── fsm/                       # Minimal Core v0.1 JS FSM scripts (static_guards, qte_lockpick, qte_mash_square)
│   ├── skills/                    # Game skill packs
│   ├── v3_rules.json              # V3 runtime rule configuration
│   └── bev_tuning.json            # Runtime tuning parameters
├── scripts/
│   ├── ps5_web_gateway.py         # Standalone FastAPI Web Gateway (port 8767)
│   ├── setup.sh                   # One-command new-user bootstrap
│   ├── doctor.sh                  # Environment, model & runtime diagnostics
│   ├── build_chiaki_vendor.sh     # Automated libchiaki static library builder
│   ├── install_models.sh          # Unified CoreML + MLX AI model installer
│   ├── install_local_model.sh     # Local MLX VLM model installer
│   ├── deploy_app.sh              # Release .app packager & codesigner
│   ├── start_public_web.sh        # Launch standalone Web Gateway
│   └── psn_account_id.py          # PSN Account-ID base64 helper for Chiaki pairing
├── local_d1/                      # On-demand local Apple MLX VLM server (menu-only gated) & Python venv
├── models/                        # CoreML ANE weights & MobileCLIP prompt embeddings
├── assets/                        # App icon & UI assets
├── data/                          # Static sample & curriculum data
└── docs/                          # V3 research papers, handoff worklog, red-team roadmap & SVG figures
```

> **Legacy Codebase Archive**: Historical V1/V2 experiments (`archive/`, `world_model/legacy_v1_v2/`), legacy Swift CV/BEV/S0/Gemini engines and tests, and offline verification simulators (`scripts/verification/`, legacy evaluation scripts & reports) have been removed from this repository to keep the codebase ultra-clean and V3-only. Full tarballs are archived on Google Drive under **`11_Legacy_Codebase_Archive_20261224`**.

## License

For personal research & educational experimentation. `chiaki-ng` core components remain under their upstream license.
