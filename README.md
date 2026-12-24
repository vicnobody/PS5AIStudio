# PS5 AI Studio (`PS5AIStudio`)

Native macOS (Apple Silicon) **PS5 Remote Play + Real-Time CoreML ANE V3 World Model + Dual-Slot JS FSM + Public Web Controller Studio** built in Swift.

Directly embeds `libchiaki` + Apple `VideoToolbox` zero-copy 60 FPS H.264 decoding + `GameController.framework` DualSense passthrough, combining neural world modeling on the Apple Neural Engine (ANE) with deterministic sub-millisecond reflex control.

---

## V3 Architecture Overview

1. **Native macOS Swift App (`Sources/`)**
   - Zero-copy `libchiaki` + `VideoToolbox` 60 FPS H.264 decode & 60 Hz DualSense TX with instant physical-controller human takeover.
   - Embedded native LAN HTTP server (`http://127.0.0.1:8766`) serving live H.264/MJPEG video, clean `/api/frame.jpg`, V3 telemetry, and controller endpoints.
2. **CoreML ANE V3 World Model (`world_model/`)**
   - `VisionV3_ConvNeXtFemto` (CoreML ANE): 288×512 multi-task perception (depth clearance L/C/R, road/semseg, object detection, 13-class S1 game state, QTE detection, `z_wm` latent).
   - `WorldModelV3_EgoMemory_RoPE` (CoreML ANE): 32-frame RoPE causal memory ring + CLIP intent embedding predicting continuous DualSense actions, 5-step trajectory, calibrated collision risk, stuck probability, and OOD confidence.
   - Training/evaluation pipeline (`world_model/v3_pipeline/`), 6-stage live audit & 10s clip triage (`world_model/v3_live_audit/`), and showcase (`world_model/v3_showcase_site/`).
3. **Minimal Core v0.1 Dual-Slot JS FSM (`V3MinimalFSMHost` + `config/fsm/`)**
   - `JavaScriptCore`-hosted 60 Hz hot-loadable FSM with two isolated slots: persistent static guards (`config/fsm/static_guards.js`) and dynamic QTE/task scripts (`config/fsm/qte_lockpick.js`, `config/fsm/qte_mash_square.js`).
   - Backed by `V3MinimalCPUFeatureMatcher` (<0.3 ms CPU, 0% GPU) and offline signature extraction (`world_model/v3_live_audit/extract_feature_sig.py`).
4. **Public Web Controller API (`/api/control` & `/help`) + Standalone Web Gateway**
   - Self-documenting HTTP API on `http://127.0.0.1:8766`: `/help`, `/help/status`, `/help/fsm`, `/help/control`, `/api/control`, and `/api/v3/*` (`status`, `config`, `rules`, `goal`, `depth.jpg`, `semseg.jpg`, `record/start`, `record/stop`).
   - Decoupled FastAPI Web Gateway (`scripts/ps5_web_gateway.py`, port `8767`) providing a responsive control UI, live decision tree, WebCodecs 60 FPS video, and V3 hard-example tagging.
5. **Auxiliary Perception & Planning (Optional)**
   - CoreML ANE/GPU perception (`DepthAnythingV2SmallF16`, `YOLO11n`/`YOLO26n`, `FastViT-T8`, `MobileCLIP-S0`), local menu-gated MLX VLM (`local_d1/server.py`), and Cloud Gemini planner.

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

# 2. Add your Gemini API key (optional, for Cloud Gemini planner)
# Edit .env and set GEMINI_API_KEY=...

# 3. Launch PS5 AI Studio
open "dist/PS5 AI Studio.app"

# 4. (Optional) Start the standalone Web Gateway UI on http://127.0.0.1:8767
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

# V3 World Model live status, config, rules & clean raw frame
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

# Run Swift unit tests (including V3 Minimal FSM tests)
swift test --disable-sandbox

# Run full offline verification suite
./scripts/run_all_tests.sh
```

### 5. Common Troubleshooting
- **Build fails with missing `libchiaki_all.a` or headers**: Run `./scripts/build_chiaki_vendor.sh`.
- **No PS5 detected on LAN**: Pair your PS5 once with `chiaki-ng` on the same Mac so Chiaki writes its local credentials plist, and grant macOS Local Network permission to `PS5 AI Studio`.
- **App crashed**: Run `./scripts/doctor.sh` to locate the latest `.ips` crash report in `~/Library/Logs/DiagnosticReports/`.

---

## Repository Layout

```text
├── Package.swift
├── Sources/
│   ├── CLibChiaki/                # C bridge wrapping libchiaki (WoL, 60 FPS H.264, DualSense TX)
│   └── PS5GeminiAgent/
│       ├── Native/                # NativeChiakiSession, WorldModelV3Pipeline, V3RuleEngine,
│       │                          # V3MinimalFSMHost, V3MinimalCPUFeatureMatcher,
│       │                          # NativeLANWebServer (/api/v3/*), WebControllerAPI (/api/control, /help)
│       ├── AI/                    # Cloud Gemini Macro Planner & Decisions clients
│       ├── Contracts/             # WorldStateSnapshot, BEVRenderSnapshot, BEVTuningStore
│       ├── Policies/              # PolicyArbiter, CameraRecenterPolicy
│       ├── Config/                # AppConfig, GameSkill, Keymap, TelemetryDatabase
│       └── MCP/                   # Stdio JSON-RPC 2.0 MCP Server
├── Tests/PS5GeminiAgentTests/     # Swift unit tests (including V3MinimalFSMTests)
├── world_model/
│   ├── v3_pipeline/               # V3 dataset curation, training, evaluation & CoreML ANE benchmark
│   ├── v3_live_audit/             # 6-stage live audit, 10s clip triage & QTE feature signature extractor
│   ├── v3_showcase_site/          # Interactive V3 research showcase
│   └── legacy_v1_v2/              # Historical Phase 1 / 1.5 / GCP V2 scripts & bundles
├── config/
│   ├── fsm/                       # Minimal Core v0.1 JS FSM scripts (static_guards, qte_lockpick, qte_mash_square)
│   ├── skills/                    # Game skill packs
│   ├── v3_rules.json              # V3 runtime rule configuration
│   └── bev_tuning.json            # Hot-reloadable BEV tuning parameters
├── scripts/
│   ├── ps5_web_gateway.py         # Standalone FastAPI Web Gateway (port 8767)
│   ├── setup.sh                   # One-command new-user bootstrap
│   ├── doctor.sh                  # Environment, model & runtime diagnostics
│   ├── build_chiaki_vendor.sh     # Automated libchiaki static library builder
│   ├── install_models.sh          # Unified CoreML + MLX AI model installer
│   ├── deploy_app.sh              # Release .app packager & codesigner
│   ├── start_public_web.sh        # Launch standalone Web Gateway
│   ├── run_all_tests.sh           # Offline verification suite
│   └── verification/              # Deterministic physics & golden-frame verification scripts
├── local_d1/                      # Local Apple MLX VLM server (menu-only gated) & Python venv
├── models/                        # CoreML ANE/GPU weights & MobileCLIP prompt embeddings
├── assets/                        # App icon & UI assets
├── data/                          # Static sample & curriculum data
├── docs/                          # V3 research papers, design docs, worklogs & tuning roadmaps
└── archive/                       # Legacy prototypes (e2e_driver, eval_studio, lerobot_ps5, policy_studio)
```

## License

For personal research & educational experimentation. `chiaki-ng` core components remain under their upstream license.
