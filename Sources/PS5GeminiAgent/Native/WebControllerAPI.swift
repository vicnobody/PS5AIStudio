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
        | `POST /api/v3/fsm/load` | Atomically hot-reload Slot 2 dynamic JS task (Slot 1 `static_guards.js` is immutable) |
        | `POST /api/v3/fsm/rollback` | Roll back Slot 2 dynamic JS task to previous version |
        | `POST /api/v3/fsm/stop` | Deactivate active Minimal FSM task |
        | `POST /api/v3/fsm/match` | Run pure-CPU `cv.match(roi, sig)` on the live raw PS5 frame (0% Metal GPU) |
        | `GET /api/v3/status` | Full V3 telemetry, S1 state, FPS, OCR, watchdog K1-K5, and `minimalFSM` status |
        | `POST /api/v3/config` | Toggle runtime config (`vlmAssistEnabled`, `vlmMapAndSellOnly`, `intentStageLockEnabled`) |
        | `GET /api/v3/rules` | Inspect V3 Rule Engine active/shadow/off modes & fire counts |
        | `POST /api/v3/rules` | Toggle a V3 rule mode (`{"id": "...", "mode": "active|shadow|off"}`) or `{"action": "reset_stats"}` |
        | `POST /api/v3/goal` | Set S2 intent planner goal (`{"goal": "steal_and_sell_car"}`) |
        | `GET /api/v3/depth.jpg` | Latest V3 depth preview JPEG |
        | `GET /api/v3/semseg.jpg` | Latest V3 semantic segmentation preview JPEG |
        | `POST /api/v3/record/start` | Start V3 H.264 HUD + JSONL rollout recording |
        | `POST /api/v3/record/stop` | Stop V3 rollout recording and return run summary |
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
                ["path": "/help/status", "summary": "V3 status, config toggles, live JPEG frame capture, session actions"]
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

        - **Slot 1 (`config/fsm/static_guards.js`)**: Loaded read-only at startup; immutable via HTTP (enforces K2-K5 + 30s single-state hard cap with moving exemption).
        - **Slot 2 (`task.js`)**: Atomically hot-reloadable ES6 Generator Coroutine running in macOS `JavaScriptCore` at 60Hz (0% Metal GPU).

        ## Endpoints
        - `GET /api/v3/fsm/status` — Inspect active script, step count, guard flags, emergencyStop, and last `cv.match` result.
        - `POST /api/v3/fsm/load` — Hot-reload Slot 2:
          - Body: `{"scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "entryCfg": {}, "active": true, "dryRun": false}`
          - Or inline JS: `{"scripts": ["..."], "entrySkill": "my_skill", "active": true}`
        - `POST /api/v3/fsm/rollback` — Roll back to previous Slot 2 script (`{"entrySkill": "...", "active": true}`).
        - `POST /api/v3/fsm/stop` — Deactivate running Minimal FSM task.
        - `POST /api/v3/fsm/match` — Probe pure-CPU `cv.match(roi, sig)` on the current live PS5 frame (`{"roi": [0.35,0.35,0.65,0.65], "sig": {...}}`).
        """
    }

    public static func fsmJSON(port: UInt16) -> [String: Any] {
        [
            "ok": true,
            "topic": "fsm",
            "baseUrl": "http://127.0.0.1:\(port)",
            "slots": [
                "slot1": "config/fsm/static_guards.js (read-only at startup, K2-K5 + 30s cap)",
                "slot2": "Hot-reloadable ES6 generator task via POST /api/v3/fsm/load"
            ],
            "endpoints": [
                ["method": "GET", "path": "/api/v3/fsm/status"],
                ["method": "POST", "path": "/api/v3/fsm/load", "body": ["scriptPath": "qte_lockpick.js", "entrySkill": "qte_lockpick", "active": true, "dryRun": false]],
                ["method": "POST", "path": "/api/v3/fsm/rollback"],
                ["method": "POST", "path": "/api/v3/fsm/stop"],
                ["method": "POST", "path": "/api/v3/fsm/match", "body": ["roi": [0.35, 0.35, 0.65, 0.65], "sig": ["..."]]]
            ]
        ]
    }

    public static func statusMarkdown(port: UInt16) -> String {
        """
        # PS5 AI Studio — Status, Vision & Session API (`GET /help/status`)

        - `GET /api/v3/status` — Live V3 telemetry (`connected`, `streamFPS`, `s1State`, `motionEma`, `aneMs`, `vlmAssistEnabled`, `minimalFSM`, `watchdogK1K5`, `v3LiveOCRSample`).
        - `GET /api/v3/config` / `POST /api/v3/config` — Read/update `{"vlmAssistEnabled": false, "vlmMapAndSellOnly": true, "intentStageLockEnabled": true}`.
        - `GET /api/v3/rules` / `POST /api/v3/rules` — Inspect or toggle V3 Rule Engine slots (`active` / `shadow` / `off`).
        - `POST /api/v3/goal` — Update S2 intent planner mission goal (`{"goal": "..."}`).
        - `GET /api/v3/depth.jpg` / `GET /api/v3/semseg.jpg` — Live V3 depth & semantic segmentation preview JPEGs.
        - `POST /api/v3/record/start` / `POST /api/v3/record/stop` — Start or stop V3 rollout recording.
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
                ["method": "GET", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/rules"],
                ["method": "POST", "path": "/api/v3/goal"],
                ["method": "GET", "path": "/api/v3/depth.jpg"],
                ["method": "GET", "path": "/api/v3/semseg.jpg"],
                ["method": "POST", "path": "/api/v3/record/start"],
                ["method": "POST", "path": "/api/v3/record/stop"],
                ["method": "GET", "path": "/api/frame.jpg"],
                ["method": "GET", "path": "/api/frame_hd.jpg"],
                ["method": "POST", "path": "/api/action", "actions": ["connect", "disconnect", "start_ai", "stop_ai", "release_all"]]
            ]
        ]
    }
}
