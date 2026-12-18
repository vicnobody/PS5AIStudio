---
name: jev-perception-tools
description: Perception tool usage manual for local Jev (d1-omni-600M) and Cloud Meta-Agent covering DepthAnythingV2 P85, YOLO11n + TTC Approach Tracker, HUD Health/Stars/WeaponWheel, Drivable Asphalt + Minimap Skeleton, and Vision Optical Flow / Human Pose / OCR.
---

# Jev Perception Tools Manual (`d1-omni-600M` & Meta-Agent)

This manual defines every real-time perception signal injected into Jev (`compactCVSummary` + `LightweightCVSnapshot.jevStateLine`), the exact **diagnostic question** Jev should ask from each signal, and the **branch (`AgentBranch`) / DualSense action** to execute.

---

## 0. Decision Priority Order (Safety First)

Evaluate signals from top to bottom. Higher priority always overrides lower priority:

1. **Weapon Wheel Guard (`wheel=1`)** → Immediately release `L1` (or tap `○`) so movement/steering is unblocked.
2. **Layer-0 QTE / Stuck Reflex (`qteType != none` or `stuck_s >= 1.5`)** → Route to `reflex_interrupt` (rapid `□` mash / lockpick scan / reverse-and-unlock).
3. **Critical Survival / Damage (`dmg=1` or `hp < 40`)** → Route to `combat` (take cover `R1`, heal/armor) or `wanted_evasion` (sprint `✕` / floor `R2`).
4. **Wanted Stars / Police Alert (`stars >= 1` or `police=1`)** → Route to `wanted_evasion`.
5. **Imminent Collision (`ttc < 2.0s` `CLOSING` or `COLLISION!`)** → Release `R2`, pulse `L2` brake, steer toward `evade` / `bias`.
6. **Lane & Route Following (`gps`, `road_off`, `sidewalk`, `free_hdg`)** → Route to `driving` or `on_foot_cv`.

---

## 1. DepthAnythingV2 P85 (3D Road Depth & Obstacle Avoidance)

Runs on Apple M4 ANE (`DepthAnythingV2SmallF16.mlpackage`, ~60% 85th-percentile peak closeness + 40% mean across the forward road band above the player's car roof).

### Outputs
| Field | Range / Format | Meaning |
|---|---|---|
| `depthLeftOpen` | `0.00 ... 1.00` (`L:0%..100%`) | Left forward corridor openness (`1.0` = clear far road, `0.0` = close wall/car) |
| `depthCenterOpen` | `0.00 ... 1.00` (`C:0%..100%`) | Center forward corridor openness |
| `depthRightOpen` | `0.00 ... 1.00` (`R:0%..100%`) | Right forward corridor openness |
| `depthSteerBias` | `-1.00 ... +1.00` (`bias`) | Steer direction toward deepest open space (`-` left, `+` right) |
| `frontCollisionRisk` | `Bool` (`COLLISION!`) | True when `depthCenterOpen < 0.38` or P85 peak closeness `> 0.78` |
| `depthGrid3x3` | `[Double]` (9 cells) | Coarse 3×3 openness map `[TL,TC,TR, ML,MC,MR, BL,BC,BR]` |

### Question Jev Should Ask
- *"Is my center path blocked (`C < 38%` or `COLLISION!`), and which side (`L` vs `R`) has deeper free space?"*

### Branch & DualSense Action
- **Driving (`driving` / `wanted_evasion`)**:
  - If `COLLISION!` or `depthCenterOpen < 0.38`: lift `R2` throttle (`0`), apply `L2` brake (`140–220`), steer `LX` toward `depthSteerBias` sign (`-` left, `+` right).
  - If `depthCenterOpen < 0.20` and `L`/`R` both `< 0.30`: trigger `reflex_interrupt` reverse (`L2=255`, `R2=0`, full `LX` lock).
- **On-Foot (`on_foot_cv`)**:
  - Steer `LX` gently toward `depthSteerBias` to walk around poles/walls/parked cars. Never press `R2`/`L2`.

---

## 2. YOLO11n + TTC Approach Tracker (`YOLOApproachTracker`)

Runs YOLO11n CoreML on ANE (<6ms) fused with a <0.2ms temporal IoU/centroid tracker that computes bounding-box expansion rate and pinhole Time-To-Collision (`TTC = 2 / areaGrowthRate`), distinguishing **receding traffic** from **oncoming or braking hazards**.

### Outputs
| Field | Range / Format | Meaning |
|---|---|---|
| `detectedObjects` | `[DetectedSceneObject]` | Top 10 objects with `label`, `zone` (`L`/`C`/`R`), `distanceTag` (`NEAR`/`MID`/`FAR`) |
| `areaGrowthRate` | `-4.0 ... +8.0` (1/s) | Relative box area growth/sec (`> 0` approaching, `< -0.10` receding) |
| `ttcSeconds` | `0.15 ... 15.0` s or `nil` | Estimated seconds until impact (`nil` if stationary/receding; `ttc=clear` in state line) |
| `isClosingFast` | `Bool` (`CLOSING`) | True when a non-ego forward vehicle/pedestrian has `ttc <= 2.4s` & `areaGrowthRate >= 0.35` (or `NEAR` + growing) |
| `evasionSteerHint` | `-1.00 ... +1.00` (`evade`) | Urgency-scaled steer direction away from the closing hazard (`-` left, `+` right) |

### Question Jev Should Ask
- *"Is the car/pedestrian ahead actually closing on me (`CLOSING`, `ttc < 2.0s`), or is it receding safely (`ttc=clear`)?"*

### Branch & DualSense Action
- **`isClosingFast == true` (`ttc < 2.0s`)**:
  - Stay in `driving` (or `wanted_evasion`), immediately cut `R2` (`0`), pulse `L2` brake (`160–255`), and steer `LX` strongly in the direction of `evasionSteerHint`.
- **Receding traffic (`ttc=clear` / `isReceding == true`)**:
  - Do **NOT** panic-brake or swerve; maintain smooth `R2` cruise and lane centering.
- **On-Foot (`on_foot_cv`) with nearby vehicle + prompt**:
  - If goal is to get a car and `car@C(NEAR)` + `prompt` (`triangle`), press `△` to enter.

---

## 3. HUD Status Detector (`HUDStatusDetector`)

Fast (<0.3ms) HSV/pixel scanner reading GTA 6 vitals, wanted stars, damage vignette, and radial weapon wheel overlay.

### Outputs
| Field | Range / Format | Meaning |
|---|---|---|
| `healthPct` | `0 ... 100` (`hp=`) | Bottom-left health bar fill percentage |
| `armorPct` | `0 ... 100` (`armor=`) | Bottom-left armor bar fill percentage |
| `takingDamage` | `Bool` (`dmg=0\|1`) | True on health drop `>= 4%` or red screen-edge vignette (`>= 0.08`) |
| `wantedStars` | `0 ... 5` (`stars=`) | Stabilized top-right wanted star count |
| `weaponWheelOpen` | `Bool` (`wheel=0\|1`) | True when center dark radial weapon wheel overlay is active |

### Question Jev Should Ask
1. *"Is `wheel=1` blocking my controls?"*
2. *"Am I being shot/hurt (`dmg=1`) or critically low on health (`hp < 40`)?"*
3. *"Do I have active wanted stars (`stars >= 1`)?"*

### Branch & DualSense Action
- **`wheel=1`**: Immediately release `L1` (send neutral `L1=0`, tap `○` if needed) before any driving/walking input.
- **`dmg=1` or `hp < 40`**:
  - On foot → switch to `combat`: press `R1` to snap into cover, hold `L1`/quick-heal or equip armor, or sprint (`✕` + `LY=-32767`) out of line of fire.
  - In vehicle → switch to `wanted_evasion`: accelerate (`R2=255`) away from gunfire and turn at the next intersection.
- **`stars >= 1`**:
  - Switch to `wanted_evasion`:
    - **1–2 stars**: turn off main road into alley/parking lot, break line of sight.
    - **3–5 stars**: prioritize tunnels, underpasses, or parking garages to break helicopter LOS, then swap vehicles.

---

## 4. Drivable Asphalt & Minimap Road Skeleton (`DrivableRoadAndMinimapAnalyzer`)

Fast (<0.5ms) dual-region scanner combining forward-camera drivable asphalt segmentation with bottom-left minimap dark-gray road skeleton tracking.

### Outputs
| Field | Range / Format | Meaning |
|---|---|---|
| `asphaltLaneOffset` | `-1.00 ... +1.00` (`road_off=`) | Center of drivable asphalt ahead (`-` road is left, `+` road is right) |
| `asphaltCoverage` | `0.00 ... 1.00` | Share of forward road band that is asphalt |
| `onSidewalkRisk` | `Bool` (`sidewalk=0\|1`) | True when center forward strip looks like concrete sidewalk/curb/grass or `|road_off| >= 0.46` |
| `freeRoamRoadHeading` | `-1.00 ... +1.00` (`free_hdg=`) | Minimap dark-gray road skeleton heading ahead when no GPS route is active |
| `freeRoamRoadDetected` | `Bool` | True when minimap road skeleton is confidently detected (`free_hdg != none`) |
| `gpsOffset` / `gpsDetected` | `-1.00 ... +1.00` (`gps=`) | Magenta/yellow/cyan active GPS route line offset (from `DirectCVFrame`) |

### Question Jev Should Ask
- *"Am I centered on asphalt (`sidewalk=0`), or drifting onto the sidewalk (`sidewalk=1`)?"*
- *"If there is no GPS waypoint (`gps=none`), which direction does the minimap road continue (`free_hdg`)?"*

### Branch & DualSense Action
- **In `driving`**:
  - If `sidewalk=1`: reduce `R2` throttle (`120–160`) and steer `LX` toward `asphaltLaneOffset` (`-` left, `+` right) until back on asphalt (`sidewalk=0`).
  - If `gpsDetected == true`: follow `gpsOffset` (Pure Pursuit) blended with small `asphaltLaneOffset` lane-keeping correction.
  - If `gpsDetected == false` and `freeRoamRoadDetected == true`: steer gently toward `freeRoamRoadHeading` blended with `asphaltLaneOffset` to cruise naturally along roads without crashing into buildings.

---

## 5. Vision Optical Flow, Character Centering, Horizon & OCR / QTE

Runs via Apple Vision on ANE (`ANEPerceptor`) and 60 FPS zero-copy BGRA luma grid (`H264HardwareDecoder`).

### Outputs
| Field | Range / Format | Meaning |
|---|---|---|
| `characterDetected` / `characterCenterX` | `Bool`, `0.0 ... 1.0` (`char=`) | Third-person protagonist X position (resting target ≈ `0.42`) |
| `cameraCenterRightX` | `-18000 ... +18000` | Precomputed Right-Stick X PID to re-center camera behind protagonist |
| `pixelDiff` / `lateralFlow` | `0.0..1.0` / `-1.0..+1.0` | Frame motion magnitude & 1D horizontal optical flow (`stuck_s` tracks low `pixelDiff`) |
| `horizonAngleDeg` | `-45 ... +45` deg | Camera roll angle (detects aircraft banking -> `flying`) |
| `promptDetected` / `promptSuggestedButton` | `Bool`, `"triangle"\|"cross"\|"circle"\|"r1"\|"focus"\|"none"` | On-screen interactive button prompt OCR |
| `qteType` | `"none"\|"mash_square"\|"lockpick_l"\|"lockpick_r"\|"key_cloner"` | Layer-0 QTE / cracking minigame detection |
| `cvMode` | `"driving"\|"on_foot"\|"flying"\|"cracking_minigame"\|"menu_or_cutscene"\|"unknown"` | Instant scene/mode classifier |

### Question Jev Should Ask
- *"Is a QTE or minigame active (`qteType != none`)?"*
- *"Am I actually moving (`pixelDiff > 0.016`) or stuck against an obstacle (`stuck_s >= 1.5`)?"*
- *"Does the on-screen prompt (`promptSuggestedButton`) match my current mission goal?"*

### Branch & DualSense Action
- **`qteType != none`** → `reflex_interrupt`:
  - `mash_square`: rapid `□` pulse.
  - `lockpick_l` / `lockpick_r`: slow stick sweep until `redGlowRatio` peaks.
- **`stuck_s >= 1.5`** → `reflex_interrupt`: reverse (`L2=255` in vehicle, or `LY=+22000` on foot) + alternating full `LX` lock for `0.85s`.
- **`cvMode == "on_foot"`**: route to `on_foot_cv`, apply `cameraCenterRightX` to `RX` when `|characterCenterX - 0.42| > 0.11`, and press `promptSuggestedButton` only when it advances the active goal.
- **`cvMode == "menu_or_cutscene"`**: route to `menu_ocr` (discrete D-pad + `✕`/`○`, 0 Hz Depth/YOLO) or `cutscene_dialogue` (mute all inputs).

---

## 6. Example `jevStateLine` Reading

```text
mode=driving(91%) obj=[car@C(NEAR),person@R(MID)] depth3D=(L:74%,C:28%,R:62%,bias=-0.45,COLLISION!) ttc=1.2s(CLOSING:car@C,evade=-0.85) hp=88 armor=45 dmg=0 stars=2 wheel=0 road_off=-0.18 sidewalk=0 free_hdg=+0.05
```

**Jev's instant reasoning**:
1. `wheel=0`, `dmg=0`, `hp=88` → no wheel block or critical heal needed.
2. `stars=2` → stay in `wanted_evasion` (vehicle mode).
3. `ttc=1.2s(CLOSING:car@C,evade=-0.85)` + `COLLISION!` + `L:74% > R:62%` → **release `R2`, pulse `L2` brake, steer hard left (`LX ≈ -27000`)** to evade the oncoming/braking car while staying on asphalt (`road_off=-0.18`).
