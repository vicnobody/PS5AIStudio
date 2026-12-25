// WebControllerAPI.swift — Public Agent-Friendly Web DualSense Controller API & Self-Documenting `/help` Specs
// Supports timed button holds, analog left/right stick (x, y), analog L2/R2 trigger force (0.0..1.0),
// non-blocking 60Hz multi-step sequences, automatic release on expiry, and P0 physical DualSense abort.

import Foundation

public struct WebControllerStep: Sendable {
    public let lx: Double       // -1.0 (left) .. +1.0 (right)
    public let ly: Double       // -1.0 (up/forward) .. +1.0 (down/back)
    public let rx: Double       // -1.0 (left) .. +1.0 (right)
    public let ry: Double       // -1.0 (up) .. +1.0 (down)
    public let r2: Double       //  0.0 .. 1.0 (analog trigger force)
    public let l2: Double       //  0.0 .. 1.0 (analog trigger force)
    public let buttons: [String]
    public let durationSec: Double

    public static let validButtons: Set<String> = [
        "cross", "circle", "square", "triangle",
        "l1", "r1", "l2", "r2", "l3", "r3",
        "dpad_up", "dpad_down", "dpad_left", "dpad_right",
        "options", "share", "create", "touchpad", "ps"
    ]

    public init(
        lx: Double = 0,
        ly: Double = 0,
        rx: Double = 0,
        ry: Double = 0,
        r2: Double = 0,
        l2: Double = 0,
        buttons: [String] = [],
        durationSec: Double = 0.30
    ) {
        self.lx = max(-1.0, min(1.0, lx))
        self.ly = max(-1.0, min(1.0, ly))
        self.rx = max(-1.0, min(1.0, rx))
        self.ry = max(-1.0, min(1.0, ry))
        self.r2 = max(0.0, min(1.0, r2))
        self.l2 = max(0.0, min(1.0, l2))
        self.buttons = buttons
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .filter { Self.validButtons.contains($0) }
        self.durationSec = max(0.02, min(15.0, durationSec))
    }

    public static func parse(from dict: [String: Any]) -> WebControllerStep {
        func dbl(_ key: String, fallback: Double = 0) -> Double {
            if let d = dict[key] as? Double { return d }
            if let n = dict[key] as? NSNumber { return n.doubleValue }
            return fallback
        }
        var lx = dbl("lx")
        var ly = dbl("ly")
        if let ls = dict["leftStick"] as? [String: Any] {
            if let x = ls["x"] as? NSNumber { lx = x.doubleValue }
            if let y = ls["y"] as? NSNumber { ly = y.doubleValue }
        }
        var rx = dbl("rx")
        var ry = dbl("ry")
        if let rs = dict["rightStick"] as? [String: Any] {
            if let x = rs["x"] as? NSNumber { rx = x.doubleValue }
            if let y = rs["y"] as? NSNumber { ry = y.doubleValue }
        }
        let r2 = dbl("r2")
        let l2 = dbl("l2")
        var btns: [String] = []
        if let arr = dict["buttons"] as? [String] {
            btns.append(contentsOf: arr)
        }
        if let single = dict["button"] as? String, !single.isEmpty {
            btns.append(single)
        }
        if let key = dict["key"] as? String, !key.isEmpty {
            btns.append(key)
        }
        let dur = dbl("duration", fallback: dbl("durationSec", fallback: 0.30))
        return WebControllerStep(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: btns, durationSec: dur)
    }

    public func toDictionary() -> [String: Any] {
        [
            "lx": (lx * 1000).rounded() / 1000,
            "ly": (ly * 1000).rounded() / 1000,
            "rx": (rx * 1000).rounded() / 1000,
            "ry": (ry * 1000).rounded() / 1000,
            "r2": (r2 * 1000).rounded() / 1000,
            "l2": (l2 * 1000).rounded() / 1000,
            "buttons": buttons,
            "duration": (durationSec * 1000).rounded() / 1000
        ]
    }
}

public enum WebControllerHelpDocs {
    public static func indexMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Local HTTP API Help (port :\(port))

        All endpoints run on `http://127.0.0.1:\(port)` (and LAN IP on port `\(port)`).
        Append `?format=json` (or header `Accept: application/json`) to any `/help/*` route for machine-readable JSON.

        ## Help Topics
        - `GET /help` — This index
        - `GET /help/control` — Public Web DualSense Controller API (buttons, sticks, L2/R2 analog force, timed holds & sequences)
        - `GET /help/fsm` — Minimal Core v0.1 Dual-Slot JavaScriptCore FSM API (hot-reload, rollback, live pure-CPU `cv.match`)
        - `GET /help/status` — Live status, V3 telemetry, configuration switches, and raw frame capture (`/api/frame.jpg`)

        ## Quick Endpoint Map
        | Method & Path | Description |
        |---|---|
        | `POST /api/control` | Send timed DualSense input (buttons + `lx/ly` + `rx/ry` + `r2/l2` force + `duration`, or `steps[]` sequence) |
        | `POST /api/control/release` | Immediately release all buttons, sticks, triggers and cancel any queued steps |
        | `GET /api/control/status` | Inspect active Web Controller hold, remaining duration, and P0 human takeover state |
        | `GET /api/v3/fsm/status` | Inspect Minimal Core v0.1 dual-slot FSM status and last match diagnostics |
        | `GET /api/v3/fsm/graph` | Return static SF/GF Call Graph (`config/fsm/fsm_call_graph.json`) overlaid with live `activeCallStack`, `lastTag`, and `guardFlags` |
        | `GET /api/v3/fsm/graph.html` | Serve standalone interactive SF/GF Call Graph & Live Node Editor web UI directly from `:8766` (zero CORS) |
        | `GET /api/v3/fsm/overrides` | Read current live FSM node overrides (`config/fsm/fsm_node_overrides.json`: `nodeParams`, `stageMasks`, `customConditions`) |
        | `POST /api/v3/fsm/overrides` | Persist & live-inject `globalThis.__FSM_OVERRIDES__` into active 60Hz `JSContext` with zero coroutine restart (supports `OPTIONS` CORS preflight) |
        | `POST /api/v3/fsm/load` | Atomically hot-reload Slot 2 dynamic JS task (Slot 1 `static_guards.js` is immutable) |
        | `POST /api/v3/fsm/rollback` | Roll back Slot 2 dynamic JS task to previous version |
        | `POST /api/v3/fsm/stop` | Deactivate active Minimal FSM task |
        | `POST /api/v3/fsm/match` | Run pure-CPU `cv.match(roi, sig)` on the live raw PS5 frame (0% Metal GPU) |
        | `POST /api/v3/fsm/extract` | Extract a compact QTE/prompt feature signature JSON directly from the live `CVPixelBuffer` (~5ms CPU, 0% Metal GPU) |
        | `GET /api/v3/debug/window` | Inspect live 30s sliding-window ring buffer telemetry + summary stats (`?sec=30`, 0% Metal GPU) |
        | `POST /api/v3/debug/window/dump` | Dump the past N seconds (`{"sec": 30, "reason": "..."}`) of telemetry + JPEG frames to `world_model/v3_live_audit/debug_windows/` |
        | `GET /api/v3/status` | Full V3 telemetry, S1 state, FPS, OCR, watchdog K1-K5, `autoStartMinimalFSM`, and `minimalFSM` status |
        | `POST /api/v3/config` | Toggle runtime config (`vlmAssistEnabled`, `vlmMapAndSellOnly`, `intentStageLockEnabled`, `autoStartMinimalFSM`, `defaultMinimalFSMEntrySkill`, `legacyRuleBasedEnabled`) |
        | `GET /api/v3/rules` | Inspect V3 Rule Engine active/shadow/off modes & fire counts |
        | `POST /api/v3/rules` | Toggle a V3 rule mode (`{"id": "...", "mode": "active|shadow|off"}`) or `{"action": "reset_stats"}` |
        | `POST /api/v3/goal` | Set S2 intent planner goal (`{"goal": "steal_and_sell_car"}`) |
        | `GET /api/v3/depth.jpg` | Latest V3 depth preview JPEG |
        | `GET /api/v3/semseg.jpg` | Latest V3 semantic segmentation preview JPEG |
        | `POST /api/v3/record/start` | Start V3 H.264 HUD + JSONL rollout recording |
        | `POST /api/v3/record/stop` | Stop V3 rollout recording and return run summary |
        | `POST /api/v3/clip/record` | Start timed 0%-HUD native H.264 clip + telemetry recording (`durationSec`, `fps`, `label`, `sampleMode`, `stepMode`) |
        | `POST /api/v3/clip/stop` | Stop active native clip recording immediately and finalize `clip.mp4` + `meta.json` |
        | `GET /api/v3/clip/status` | Inspect native clip recorder state (`recording`, `elapsedSec`, `frameCount`, `lastClipPath`, `lastMeta`) |
        | `GET /api/frame.jpg` | Capture latest live PS5 frame as JPEG (0% HUD) |
        | `POST /api/action` | Session actions (`connect`, `disconnect`, `start_ai`, `stop_ai`, `release_all`) |
        """
    }

    public static func indexJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "service": "PS5 AI Studio Local API",
            "baseUrl": "http://127.0.0.1:\(port)",
            "helpTopics": [
                ["path": "/help", "summary": "Master API index"],
                ["path": "/help/control", "summary": "Web DualSense Controller API (timed holds, sticks, L2/R2 analog force, sequences)"],
                ["path": "/help/fsm", "summary": "Minimal Core v0.1 Dual-Slot JS FSM API (hot-reload, rollback, live cv.match)"],
                ["path": "/help/status", "summary": "V3 status, config toggles, native 0%-HUD clip recording (/api/v3/clip/*), live JPEG frame capture, session actions"]
            ]
        ]
    }

    public static func controlMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Web DualSense Controller API (`GET /help/control`)

        Public 60Hz controller injection API designed for autonomous agents and scripts.
        - **Automatic Release**: Every hold automatically returns to neutral (`0`) when `duration` expires.
        - **P0 Physical DualSense Safety**: If a human touches the physical DualSense controller, any active Web Controller hold/sequence is immediately aborted and human input takes 100% priority.
        - **Max Safety Bounds**: Single step `duration` is clamped to `0.02 .. 15.0` seconds; total `steps[]` sequence is capped at `30.0` seconds.

        ## Endpoints
        1. `POST /api/control` — Execute a single timed hold or a multi-step timed sequence.
        2. `POST /api/control/release` (or `DELETE /api/control`) — Immediately release all buttons/sticks/triggers and clear queue.
        3. `GET /api/control/status` — Check active hold, remaining seconds, queued step count, and `humanTakeover`.

        ## Field Specification (`POST /api/control`)
        | Field | Type | Range / Values | Notes |
        |---|---|---|---|
        | `buttons` | `string[]` | See valid button list below | Simultaneous button holds (alias: `button` or `key` for single string) |
        | `lx` | `number` | `-1.0` (left) .. `+1.0` (right) | Left stick X axis (alias: `leftStick.x`) |
        | `ly` | `number` | `-1.0` (UP/forward) .. `+1.0` (DOWN/back) | Left stick Y axis (`-1.0` = walk forward, alias: `leftStick.y`) |
        | `rx` | `number` | `-1.0` (left) .. `+1.0` (right) | Right stick X axis (camera / lockpick, alias: `rightStick.x`) |
        | `ry` | `number` | `-1.0` (UP) .. `+1.0` (DOWN) | Right stick Y axis (alias: `rightStick.y`) |
        | `r2` | `number` | `0.0` (released) .. `1.0` (full throttle) | Analog R2 trigger force (mapped to `0..255` at 60Hz) |
        | `l2` | `number` | `0.0` (released) .. `1.0` (full brake) | Analog L2 trigger force (mapped to `0..255` at 60Hz) |
        | `duration` | `number` | `0.02` .. `15.0` sec (default `0.30`) | Hold duration before auto-release (alias: `durationSec`; `0` releases immediately) |
        | `mode` | `string` | `"replace"` (default) or `"append"` | Replace current queue or append after pending steps |
        | `steps` | `object[]` | Array of step objects above | Non-blocking 60Hz timed macro sequence (total capped at `30.0s`) |

        ## Valid `buttons` Names
        `cross`, `circle`, `square`, `triangle`, `l1`, `r1`, `l2`, `r2`, `l3`, `r3`,
        `dpad_up`, `dpad_down`, `dpad_left`, `dpad_right`, `options`, `share`, `create`, `touchpad`, `ps`

        ## Examples

        ### 1. Long-press Triangle for 1.5s (e.g. Lockpick Door)
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"buttons": ["triangle"], "duration": 1.5}'
        ```

        ### 2. Walk Forward-Right with Left Stick for 2.0s
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"lx": 0.35, "ly": -0.90, "duration": 2.0}'
        ```

        ### 3. Drive with 75% R2 Throttle + Slight Left Steer for 1.2s
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"r2": 0.75, "lx": -0.25, "duration": 1.2}'
        ```

        ### 4. Timed Multi-Step Sequence (Hold Triangle 1.5s -> Wait 0.8s -> Turn Right Stick)
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control \\
          -H 'Content-Type: application/json' \\
          -d '{"steps": [{"buttons": ["triangle"], "duration": 1.5}, {"duration": 0.8}, {"rx": 0.95, "ry": 0.0, "duration": 0.6}]}'
        ```

        ### 5. Immediate Release / Abort
        ```bash
        curl -s -X POST http://127.0.0.1:\(port)/api/control/release
        ```
        """
    }

    public static func controlJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "control",
            "baseUrl": "http://127.0.0.1:\(port)",
            "endpoints": [
                [
                    "method": "POST",
                    "path": "/api/control",
                    "summary": "Send single timed hold or multi-step timed sequence with auto-release",
                    "schema": [
                        "buttons": "string[] (optional, aliases: button, key)",
                        "lx": "number [-1.0..1.0], -1=left, +1=right (alias: leftStick.x)",
                        "ly": "number [-1.0..1.0], -1=up/forward, +1=down/back (alias: leftStick.y)",
                        "rx": "number [-1.0..1.0], -1=left, +1=right (alias: rightStick.x)",
                        "ry": "number [-1.0..1.0], -1=up, +1=down (alias: rightStick.y)",
                        "r2": "number [0.0..1.0] analog trigger force (0..255)",
                        "l2": "number [0.0..1.0] analog trigger force (0..255)",
                        "duration": "number [0.02..15.0] sec, default 0.30, 0=release (alias: durationSec)",
                        "mode": "'replace' (default) | 'append'",
                        "steps": "array of step objects above (total capped at 30.0s)"
                    ]
                ],
                ["method": "POST", "path": "/api/control/release", "summary": "Release all controls immediately and clear queue (also DELETE /api/control)"],
                ["method": "GET", "path": "/api/control/status", "summary": "Inspect active hold, remaining seconds, pending steps, and humanTakeover"]
            ],
            "validButtons": Array(WebControllerStep.validButtons).sorted(),
            "safety": [
                "autoReleaseOnExpiry": true,
                "singleStepMaxDurationSec": 15.0,
                "sequenceMaxTotalDurationSec": 30.0,
                "physicalDualSenseP0TakeoverAbortsQueue": true
            ],
            "examples": [
                "longPressTriangle": ["buttons": ["triangle"], "duration": 1.5],
                "walkForward": ["lx": 0.0, "ly": -0.9, "duration": 1.5],
                "analogThrottleSteer": ["r2": 0.75, "lx": -0.25, "duration": 1.2],
                "sequence": [
                    "steps": [
                        ["buttons": ["triangle"], "duration": 1.5],
                        ["duration": 0.8],
                        ["rx": 0.95, "ry": 0.0, "duration": 0.6]
                    ]
                ]
            ]
        ]
    }

    public static func fsmMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Minimal Core v0.1 Dual-Slot FSM API (`GET /help/fsm`)

        - **Slot 1 (`config/fsm/static_guards.js`)**: Loaded read-only at startup; immutable via HTTP (enforces K2–K5 + 30s single-state hard cap with moving exemption).
        - **Slot 2 (`task.js`)**: Atomically hot-reloadable ES6 Generator Coroutine (`function* (ctx, cfg)`) running in macOS `JavaScriptCore` at 60Hz (0% Metal GPU).

        ## Endpoints
        - `GET /api/v3/fsm/status` — Inspect active script, `entrySkill`, `dryRun`, step count, last `action`, `guardFlags`, `emergencyStop`, `stopReason`, and last `cv.match` diagnostics.
        - `GET /api/v3/fsm/graph` — Load static SF/GF call graph (`config/fsm/fsm_call_graph.json`, or fallback to live registered skills) overlaid with live `active`, `entrySkill`, `activeCallStack`, `lastTag`, `guardFlags`, and `emergencyStop`.
        - `GET /api/v3/fsm/graph.html` — Serve the zero-CDN interactive SF/GF Call Graph & Live Node Editor (`world_model/v3_live_audit/fsm_call_graph.html`) directly over HTTP on `:\(port)` with zero CORS issues.
        - `GET /api/v3/fsm/overrides` — Read current live node overrides (`config/fsm/fsm_node_overrides.json`) containing `nodeParams`, `stageMasks` (K6 button/axis allow-lists), and `customConditions`.
        - `POST /api/v3/fsm/overrides` (with `OPTIONS` CORS preflight) — Validate, persist to `config/fsm/fsm_node_overrides.json`, and immediately hot-inject `globalThis.__FSM_OVERRIDES__` into the running 60Hz `JSContext` without restarting the coroutine. Returns `{"ok": true, "overrides": {...}, "minimalFSM": {...}}`.
        - `POST /api/v3/fsm/load` — Atomically hot-reload Slot 2:
          - Body: `{"scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "entryCfg": {}, "active": true, "dryRun": false}`
          - Or inline JS: `{"scripts": ["..."], "entrySkill": "my_skill", "active": true, "dryRun": true}`
          - **Recommended Dry-Run Workflow**: Pass `"dryRun": true` first to validate your generator live against `obs` and inspect `/api/v3/fsm/status` without injecting controller actions, then reload with `"dryRun": false` once verified.
        - `POST /api/v3/fsm/rollback` — Roll back Slot 2 to previous working script (`{"entrySkill": "...", "active": true}`).
        - `POST /api/v3/fsm/stop` — Deactivate active Minimal FSM task.
        - `POST /api/v3/fsm/match` — Probe pure-CPU `cv.match(roi, sig)` on the live raw PS5 frame (`{"roi": [0.35,0.35,0.65,0.65], "sig": {...}}`).
        - `POST /api/v3/fsm/extract` — Extract a compact static feature signature JSON directly from the live PS5 `CVPixelBuffer` in ~5ms CPU (0% Metal GPU):
          - Body (all optional): `{"roi": [0.35, 0.35, 0.65, 0.65], "id": "qte_square_prompt_v1"}`
          - Response: `{"ok": true, "hasFrame": true, "sig": { "id", "version", "defaultRoi", "peakNorm", "brightCoreThreshold", "brightCoreTarget", "chromaTint", "radialContrast", "patchSize", "patchLuma", "weights", "gateBase", "weakThreshold", "matchThreshold", "lockThreshold" }}`

        ## `ctx` Runtime Primitives (Passed to `function* skill(ctx, cfg)`)
        | Primitive | Type / Signature | Description |
        |---|---|---|
        | `ctx.obs` | `object` | Latest 60Hz sensory & neural observation snapshot (see schema below) |
        | `ctx.flags` | `object` | Static guard flags emitted by Slot 1 (`e.g. { k3NeedsHotwire: true }`) |
        | `ctx.cv.match(roi, sig)` | `(number[4], object) => number` | Pure-CPU `vImage` BGRA feature matcher on the live 0%-HUD frame; returns `0.0 .. 1.0` |
        | `yield* ctx.call(skillName, cfg)` | `generator delegation` | Compose registered skills up to max call depth `6` |

        ## `obs` Observation Schema (`ctx.obs`)
        | Field | Type | Range / Notes |
        |---|---|---|
        | `s1` | `string` | Primary V3 S1 state (`on_foot`, `in_vehicle`, `in_water`, `in_combat`, `menu`, `map`, `cutscene`, `loading`, `busted`, `indoors`, `unknown`) |
        | `motion` | `number` | dt-normalized center-crop luminance motion EMA |
        | `zDelta` | `number` | L2 latent state change between consecutive frames |
        | `dt` | `number` | Seconds since previous tick (clamped `1/120 .. 0.1`) |
        | `engineRunning` | `boolean` | Latched true once vehicle has moved under throttle |
        | `upperHoodLCR` | `number[3]` | Upper-Hood 3-sector depth clearance `[uL, uC, uR]` (`y in [30%..55%]`, 85th pct, `0=blocked .. 1=open`) |
        | `rawFrameDiff` | `number` | Raw 64×36 center-crop adjacent-frame luminance diff (`> 35.0` flags crash-cam cuts) |
        | `actConf` | `number` | Concept C temperature-calibrated action confidence `pow(rawActConf, 12.478)` in `[0..1]` |
        | `rawActConf` | `number` | Uncalibrated neural `act_conf` in `[0..1]` |
        | `oodConf` | `number` | World-model latent-surprise OOD confidence in `[0..1]` |
        | `rawNeuralRiskProb` | `number` | Raw neural `risk_prob_cal` head output in `[0..1]` |
        | `egoSpeed` | `number` | V3.3 normalized forward ego speed from `ego_speed[0]` (`sigmoid` in `(0, 1)`; `0` = stopped, `~0.4–0.6` = cruise, `~0.95` = highway; fallback `0.0` on V3.0/V3.1) |
        | `closingRateC` | `number` | V3.3 center-sector depth closing rate from `ego_speed[1]` (`tanh` in `(-1, 1)`, supervised by `depthCue6[4]`; `+` approaching, `-` receding; fallback `0.0` on V3.0/V3.1) |
        | `depthCue6` | `number[6]` | V3.3 6D upper-hood inverse-depth cue `[uL, uC, uR, duL, duC, duR]`: `u*` in `[0, 1]` are stride-1 85th-pct raw inverse depth (larger = closer) on `y=[43..79)`, `x=[38..97)/[97..159)/[159..218)`; `du*` in `[-1, 1]` are causal `clamp((u - prevU)/clamp(dt, 0.015, 0.35), -3, 3)/3` (`[0,0,0]` on first frame/reset; fallback `[0,0,0,0,0,0]` on V3.0/V3.1) |
        | `flowMagMean` | `number` | V3.3 mean optical-flow magnitude across `flow_1f [1, 2, 18, 32]` (`mean(sqrt(u^2 + v^2))` over 576 cells, unitless `grid_sample [-1, 1]` displacement/step, `>= 0`; fallback `0.0` on V3.0/V3.1) |
        | `modelVersion` | `string` | Active World Model version tag (e.g. `"V3.3-FlowWarp-PhysRisk"`, `"V3.1-EgoMemory-RoPE"`, `"V3-EgoMemory-RoPE"`, or `"V2.2-Final"`) |
        | `mlAct` | `object` | Current V3 neural policy suggestion `{ lx, ly, rx, ry, r2, l2, buttons, tag }` (passthrough default) |

        ## `yield action` Schema (Return Object from `yield { ... }`)
        | Field | Type | Range / Default |
        |---|---|---|
        | `lx`, `ly` | `number` | `-1.0 .. +1.0` (Left stick; `ly = -1.0` forward; default `0`) |
        | `rx`, `ry` | `number` | `-1.0 .. +1.0` (Right stick; default `0`) |
        | `r2`, `l2` | `number` | `0.0 .. 1.0` (Analog triggers; default `0`) |
        | `buttons` | `string[]` | Array of valid button names (`cross`, `circle`, `square`, `triangle`, `l1`, `r1`, `l3`, `r3`, `options`, `touchpad`, `dpad_*`; default `[]`) |
        | `tag` | `string` | State label tracked by Slot 1 K5 30s single-state guard (default `"fsm"`) |
        """
    }

    public static func fsmJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "fsm",
            "baseUrl": "http://127.0.0.1:\(port)",
            "slots": [
                "slot1": "config/fsm/static_guards.js (read-only at startup, K2-K5 + 30s single-state cap)",
                "slot2": "Hot-reloadable ES6 generator coroutine via POST /api/v3/fsm/load (0% Metal GPU)"
            ],
            "ctxPrimitives": [
                "ctx.obs": "Latest 60Hz observation object (see obsSchema)",
                "ctx.flags": "Guard flags emitted by Slot 1 static_guards.js (e.g. k3NeedsHotwire)",
                "ctx.cv.match(roi, sig)": "Pure-CPU vImage BGRA feature matcher on raw live frame -> score [0.0..1.0]",
                "yield* ctx.call(skillName, cfg)": "Delegate to another registered skill (max depth 6)"
            ],
            "obsSchema": [
                "s1": "string (on_foot | in_vehicle | in_water | in_combat | menu | map | cutscene | loading | busted | indoors | unknown)",
                "motion": "number (dt-normalized motion EMA)",
                "zDelta": "number (latent L2 delta)",
                "dt": "number (tick delta seconds, 1/120..0.1)",
                "engineRunning": "boolean (latched true once vehicle moves)",
                "upperHoodLCR": "number[3] ([uL, uC, uR] upper-hood y=[30%..55%] p85 depth clearance in [0..1])",
                "rawFrameDiff": "number (64x36 center-crop raw frame luminance diff; >35 flags crash-cam cut)",
                "actConf": "number (Concept C calibrated pow(rawActConf, 12.478) in [0..1])",
                "rawActConf": "number (raw neural act_conf in [0..1])",
                "oodConf": "number (world-model latent-surprise OOD confidence in [0..1])",
                "rawNeuralRiskProb": "number (raw neural risk_prob_cal in [0..1])",
                "egoSpeed": "number (V3.3 normalized forward ego speed from ego_speed[0], sigmoid in (0, 1): 0=stopped, ~0.4-0.6=cruise, ~0.95=highway; fallback 0.0 on V3.0/V3.1)",
                "closingRateC": "number (V3.3 center-sector closing rate from ego_speed[1], tanh in (-1, 1), supervised by depthCue6[4]: + approaching, - receding; fallback 0.0 on V3.0/V3.1)",
                "depthCue6": "number[6] (V3.3 [uL, uC, uR, duL, duC, duR]: u* in [0, 1] stride-1 p85 raw inverse depth on y=[43,79), x=[38,97)/[97,159)/[159,218) larger=closer; du* in [-1, 1] causal clamp((u-prevU)/clamp(dt,0.015,0.35), -3, 3)/3, 0 on first frame/reset; fallback [0,0,0,0,0,0] on V3.0/V3.1)",
                "flowMagMean": "number (V3.3 mean sqrt(u^2+v^2) optical-flow magnitude across flow_1f [1,2,18,32] 576 cells, unitless normalized [-1,1] grid displacement/step >= 0; fallback 0.0 on V3.0/V3.1)",
                "modelVersion": "string (active World Model version tag, e.g. 'V3.3-FlowWarp-PhysRisk', 'V3.1-EgoMemory-RoPE', 'V3-EgoMemory-RoPE', or 'V2.2-Final')",
                "mlAct": "object { lx, ly, rx, ry, r2, l2, buttons, tag }"
            ],
            "yieldActionSchema": [
                "lx": "number [-1.0..1.0], default 0",
                "ly": "number [-1.0..1.0], -1=forward, default 0",
                "rx": "number [-1.0..1.0], default 0",
                "ry": "number [-1.0..1.0], default 0",
                "r2": "number [0.0..1.0], default 0",
                "l2": "number [0.0..1.0], default 0",
                "buttons": "string[], default []",
                "tag": "string (tracked by Slot 1 K5 30s single-state guard), default 'fsm'"
            ],
            "endpoints": [
                ["method": "GET", "path": "/api/v3/fsm/status", "summary": "Inspect active skill, dryRun, step count, last action, guard flags, emergencyStop, and cv.match diagnostics"],
                ["method": "GET", "path": "/api/v3/fsm/graph", "summary": "Serve static SF/GF Call Graph (config/fsm/fsm_call_graph.json or live registered skills fallback) overlaid with live activeCallStack, lastTag, guardFlags, and emergencyStop"],
                ["method": "GET", "path": "/api/v3/fsm/graph.html", "summary": "Serve zero-CDN interactive SF/GF Call Graph & Live Node Editor HTML directly from :\(port) (zero CORS)"],
                ["method": "GET", "path": "/api/v3/fsm/overrides", "summary": "Return current live FSM node overrides (nodeParams, stageMasks, customConditions) from config/fsm/fsm_node_overrides.json"],
                [
                    "method": "POST",
                    "path": "/api/v3/fsm/overrides",
                    "summary": "Persist to config/fsm/fsm_node_overrides.json and live-inject globalThis.__FSM_OVERRIDES__ into active 60Hz JSContext without coroutine restart (supports OPTIONS CORS preflight)",
                    "body": [
                        "version": 1,
                        "nodeParams": ["opt_a_toggle_shield": ["takeoverActConf": 0.80, "takeoverOodConf": 0.78]],
                        "stageMasks": ["driving": ["allowAxes": ["lx", "r2", "l2"], "allowButtons": [], "axisLimits": [:]]],
                        "customConditions": [["id": "example_high_risk_brake", "enabled": false, "stage": "driving", "field": "rawNeuralRiskProb", "op": ">=", "value": 0.85, "actionType": "force_brake", "actionParams": ["l2": 0.80], "note": ""]]
                    ]
                ],
                ["method": "POST", "path": "/api/v3/fsm/load", "summary": "Atomically hot-reload Slot 2 JS task; use dryRun:true first to validate safely before going live", "body": ["scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "entryCfg": [:], "active": true, "dryRun": true]],
                ["method": "POST", "path": "/api/v3/fsm/rollback", "summary": "Roll back Slot 2 to previous working script"],
                ["method": "POST", "path": "/api/v3/fsm/stop", "summary": "Deactivate running Minimal FSM task"],
                ["method": "POST", "path": "/api/v3/fsm/match", "summary": "Run pure-CPU cv.match(roi, sig) on live raw frame", "body": ["roi": [0.35, 0.35, 0.65, 0.65], "sig": ["..."]]],
                ["method": "POST", "path": "/api/v3/fsm/extract", "summary": "Extract compact feature signature JSON directly from live CVPixelBuffer (~5ms CPU, 0% GPU)", "body": ["roi": [0.35, 0.35, 0.65, 0.65], "id": "qte_square_prompt_v1"]]
            ]
        ]
    }

    public static func statusMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Status, Vision & Session API (`GET /help/status`)

        - `GET /api/v3/status` — Live V3 telemetry (`connected`, `streamFPS`, `modelVersion`, `s1State`, `motionEma`, `aneMs`, `visionMs`, `wmMs`, `egoSpeed`, `closingRateC`, `depthCue6`, `flowMagMean`, `rawNeuralRiskProb`, `vlmAssistEnabled`, `autoStartMinimalFSM`, `defaultMinimalFSMEntrySkill`, `legacyRuleBasedEnabled`, `minimalFSM`, `watchdogK1K5`, `v3LiveOCRSample`).
        - `GET /api/v3/config` / `POST /api/v3/config` — Read/update `{"vlmAssistEnabled": false, "vlmMapAndSellOnly": true, "intentStageLockEnabled": true, "autoStartMinimalFSM": true, "defaultMinimalFSMEntrySkill": "main_loop", "legacyRuleBasedEnabled": false}`.
        - `GET /api/v3/debug/window` — Return bounded 30-second sliding-window ring buffer snapshot (`?sec=30`): `windowSec`, `sampleCount`, `frameCount`, `startTs`, `endTs`, `samples`, and `summary` (min/max/avg `egoSpeed`, `risk`, `motion`, `fsmTagHistogram`, `guardTriggers`; 0% Metal GPU).
        - `POST /api/v3/debug/window/dump` — Dump the past N seconds (`{"sec": 30, "reason": "..."}`) to `world_model/v3_live_audit/debug_windows/YYYYMMDD_HHMMSS_window30s/` containing `telemetry_window.jsonl`, `summary.json`, and `frames/frame_XXXX.jpg` (0% Metal GPU).
        - `GET /api/v3/fsm/graph` — Return SF/GF Call Graph JSON overlaid with live `activeCallStack`, `lastTag`, `guardFlags`, and `emergencyStop`.
        - `GET /api/v3/rules` / `POST /api/v3/rules` — Inspect or toggle V3 Rule Engine slots (`active` / `shadow` / `off`).
        - `POST /api/v3/goal` — Update S2 intent planner mission goal (`{"goal": "..."}`).
        - `GET /api/v3/depth.jpg` / `GET /api/v3/semseg.jpg` — Live V3 depth & semantic segmentation preview JPEGs.
        - `POST /api/v3/record/start` / `POST /api/v3/record/stop` — Start or stop V3 rollout recording.
        - `POST /api/v3/clip/record` — Start timed pure-native H.264 (0% HUD, 0% Metal GPU) clip + `telemetry.jsonl` + `meta.json` recording under `world_model/v3_live_audit/clips_native/<timestamp>_<label>/`:
          - Body (all optional): `{"durationSec": 10.0, "fps": 6, "label": "opt_a_shield_on", "sampleMode": "positive|negative|audit", "stepMode": false}`
          - `durationSec`: `1.0 .. 60.0` (default `10.0`); `fps`: `2 .. 30` (default `6`).
          - `stepMode: true` automatically calls `startAI()` on start and ALWAYS calls `stopAI()` + `minimalFSM.stop()` on auto-finish or manual stop.
        - `POST /api/v3/clip/stop` — Immediately stop active clip recording, finalize `clip.mp4` + `meta.json`, and stop AI/FSM if `stepMode` was enabled.
        - `GET /api/v3/clip/status` — Inspect clip recording progress (`ok`, `recording`, `elapsedSec`, `targetDurationSec`, `frameCount`, `label`, `sampleMode`, `lastClipPath`, `lastMeta`).
        - `GET /api/frame.jpg` — Latest raw PS5 frame (JPEG, 0% HUD).
        - `GET /api/frame_hd.jpg` — Full-resolution raw PS5 frame (JPEG).
        - `POST /api/action` — Session controls: `{"action": "connect" | "disconnect" | "start_ai" | "stop_ai" | "release_all"}`.
        """
    }

    public static func statusJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "status",
            "baseUrl": "http://127.0.0.1:\(port)",
            "endpoints": [
                ["method": "GET", "path": "/api/v3/status"],
                ["method": "GET", "path": "/api/v3/config"],
                ["method": "POST", "path": "/api/v3/config"],
                [
                    "method": "GET",
                    "path": "/api/v3/debug/window",
                    "summary": "Return rolling 30s sliding-window telemetry samples and summary stats (optional ?sec=30, 0% Metal GPU)"
                ],
                [
                    "method": "POST",
                    "path": "/api/v3/debug/window/dump",
                    "summary": "Dump the last N seconds of telemetry_window.jsonl, summary.json, and frames/frame_XXXX.jpg to world_model/v3_live_audit/debug_windows/ (0% Metal GPU)",
                    "body": [
                        "sec": "number [0.5..30.0], default 30.0",
                        "reason": "string (optional diagnostic label)"
                    ]
                ],
                [
                    "method": "GET",
                    "path": "/api/v3/fsm/graph",
                    "summary": "Return static SF/GF call graph JSON overlaid with live Minimal FSM activeCallStack, lastTag, guardFlags, and emergencyStop"
                ],
                ["method": "GET", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/goal"],
                ["method": "GET", "path": "/api/v3/depth.jpg"],
                ["method": "GET", "path": "/api/v3/semseg.jpg"],
                ["method": "POST", "path": "/api/v3/record/start"],
                ["method": "POST", "path": "/api/v3/record/stop"],
                [
                    "method": "POST",
                    "path": "/api/v3/clip/record",
                    "summary": "Start timed 0%-HUD, 0%-Metal-GPU native H.264 clip + telemetry.jsonl + meta.json recording",
                    "body": [
                        "durationSec": "number [1.0..60.0], default 10.0",
                        "fps": "integer [2..30], default 6",
                        "label": "string tag (e.g. 'opt_a_shield_on')",
                        "sampleMode": "'positive' | 'negative' | 'audit' (default 'audit')",
                        "stepMode": "boolean (default false; auto-calls startAI on start and stopAI + minimalFSM.stop on finish/stop)"
                    ]
                ],
                [
                    "method": "POST",
                    "path": "/api/v3/clip/stop",
                    "summary": "Stop active clip recording immediately, finalize clip.mp4 + meta.json, and enforce stepMode cleanup"
                ],
                [
                    "method": "GET",
                    "path": "/api/v3/clip/status",
                    "summary": "Return { ok, recording, elapsedSec, targetDurationSec, frameCount, label, sampleMode, lastClipPath, lastMeta }"
                ],
                ["method": "GET", "path": "/api/frame.jpg"],
                ["method": "GET", "path": "/api/frame_hd.jpg"],
                ["method": "POST", "path": "/api/action", "actions": ["connect", "disconnect", "start_ai", "stop_ai", "release_all"]]
            ]
        ]
    }
}
