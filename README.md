# PS5 AI Studio (`PS5AIStudio`)

Native macOS (Apple Silicon) **PS5 Remote Play + AI Gameplay Studio** built in Swift.
Directly embeds `libchiaki` + Apple `VideoToolbox` zero-copy 60 FPS H.264 decoding + `GameController.framework` DualSense passthrough, supporting:

- **☁️ Cloud Gemini Action Macro Planner (`gemini-2.5-flash`)** — crisp 960px frame understanding with 1–4 step continuous analog DualSense action sequences, dynamic game skills, and rolling memory.
- **⚡ Layer 0 60Hz QTE Reflex Interrupt** — instant hardware-rate reflexes for rapid button mashing (`□` Square) and precision lockpicking (`L/R` red sweet-spot lock).
- **🎮 Physical DualSense Passthrough & 🎓 Training Mode** — plug in a PS5 DualSense via USB-C/Bluetooth to play with zero latency, auto-takeover over AI, record strict 30.0 FPS `256×256` H.264 + 19-dim DualSense episodes with custom titles, and export to **HuggingFace LeRobot Dataset v3.0** (`scripts/export_lerobot_v3.py`) for **ACT (Action Chunking with Transformers)** training (`lerobot_ps5/act_server.py`).
- **🧠 Optional Apple Silicon M4 ANE / MLX Modules** — `DepthAnythingV2` 3D depth heatmap, `YOLO11n` CoreML object detection, local `d1-omni-600M` MLX server (`local_d1/server.py`), and an MCP Server mode (`--mcp`).

---

## Requirements

- **macOS 14.0+** (Apple Silicon M1–M4 recommended)
- **Swift 5.9+** / Xcode Command Line Tools
- **Homebrew dependencies** for `libchiaki` static library (`openssl@3`, `json-c`, `miniupnpc`, `libnghttp2`, `libevent`)
- **PS5 paired with `chiaki-ng`** on your local network (credentials are read automatically from Chiaki's local macOS plist; nothing sensitive is committed to this repo)
- **`GEMINI_API_KEY`** environment variable (stored in `.env`, gitignored)

## Quick Start

```bash
# 1. Configure your Gemini API key
export GEMINI_API_KEY="your-api-key"

# 2. Build & run tests
swift build --disable-sandbox
swift test --disable-sandbox

# 3. Launch PS5 AI Studio GUI
swift run PS5GeminiAgent --app
```

## Project Structure

```text
├── Package.swift
├── Sources/
│   ├── CLibChiaki/                # C bridge wrapping libchiaki (Wake-on-LAN, 60 FPS video, DualSense TX)
│   └── PS5GeminiAgent/
│       ├── AI/                    # GeminiMacroPlannerClient, GeminiDecisionsClient, MetaQuestionArchitectClient
│       ├── Native/                # NativeStudioView, NativeChiakiSession, H264HardwareDecoder,
│       │                          # PhysicalGamepadManager, TrainingDatasetRecorder, ACTPolicyClient, ANEPerceptor
│       ├── Config/                # AppConfig, GameSkill, Keymap, TelemetryDatabase
│       ├── Capture/               # ScreenCaptureKit fallback & JPEG encoder
│       ├── Input/                 # CGEvent fallback controller
│       └── MCP/                   # Stdio JSON-RPC 2.0 MCP Server
├── Tests/PS5GeminiAgentTests/     # 32 Swift Testing unit tests
├── config/                        # Game skill markdown packs & keymap examples
├── scripts/                       # LeRobot v3.0 exporter, PSN helper, app deploy script
├── lerobot_ps5/act_server.py      # Apple MPS 30Hz LeRobot ACT inference server
└── local_d1/server.py             # Local Apple MLX d1-omni-600M decision server
```

## License

For personal research & educational experimentation. `chiaki-ng` core components remain under their upstream license.
