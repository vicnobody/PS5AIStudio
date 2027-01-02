// skill_survival_sf.js — Modular, strictly K6-masked Survival Reflex SFs for Minimal Core v0.1
// Registers:
//   1) evade_police_sf  : High-priority wanted-level evasion (in-vehicle full corridor escape throttle,
//                         NEVER stopping near roadblocks/sirens to prevent Busted; on-foot corridor sprint
//                         along deepest line-of-sight break).
//   2) swim_to_shore_sf : High-priority water survival (steers toward nearest shore/land/shallow depth gradient
//                         + alternates K6-safe swim strokes & square/cross ledge/ladder climb taps).
//
// K6 Compliance (Slot 1 static_guards.js):
//   - Vehicle escape uses stage="driving"        -> allowAxes: [lx, r2, l2], allowButtons: []
//   - On-foot / swim uses stage="on_foot"        -> allowAxes: [lx, ly, rx(-0.45..0.45)], allowButtons: [cross]
//   - Ledge climb tap uses stage="qte_mash_square" -> allowAxes: [], allowButtons: [square]
//   => ZERO masked inputs on every tick, zero Swift rebuild required!

(function () {
  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

  function rethrowIfFatalWatchdog(err) {
    if (!err) return;
    if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function") {
      if (globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err)) throw err;
      return;
    }
    const msg = (err && err.message) ? String(err.message) : String(err);
    if (msg.indexOf("K7_NATIVE_MATCH_BUDGET_EXCEEDED") >= 0 || msg.indexOf("FSM_ZERO_YIELD_WATCHDOG") >= 0) {
      throw err;
    }
  }

  function core() {
    return globalThis.__FSM_DRIVING_CORE__ || null;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : (1 / 60);
  }

  function makeDtTracker() {
    const C = core();
    if (C && typeof C.createStepDtTracker === "function") {
      return C.createStepDtTracker(0.5);
    }
    return safeDt;
  }

  function getLiveParams(skillName, defaults, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const ovRoot = globalThis.__FSM_OVERRIDES__;
    const ov = (ovRoot && typeof ovRoot === "object" && ovRoot.nodeParams && typeof ovRoot.nodeParams === "object")
      ? ovRoot.nodeParams[skillName]
      : null;
    const out = {};
    const keys = Object.keys(defaults);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if (ov && typeof ov === "object" && ov[k] !== undefined && ov[k] !== null && Number.isFinite(Number(ov[k]))) {
        out[k] = Number(ov[k]);
      } else if (c[k] !== undefined && c[k] !== null && Number.isFinite(Number(c[k]))) {
        out[k] = Number(c[k]);
      } else {
        out[k] = defaults[k];
      }
    }
    return out;
  }

  function hasActiveState(obs, target) {
    if (!obs || !Array.isArray(obs.s1ActiveStates)) return false;
    for (let i = 0; i < obs.s1ActiveStates.length; i++) {
      if (String(obs.s1ActiveStates[i] || "").toLowerCase() === target) return true;
    }
    return false;
  }

  // Pit Stop 6 Pure-CPU Police Wanted HUD Detector (`0.08ms` vImage CPU, zero Swift rebuild!):
  // Extracted from Epoch #6 1-star wanted `/tmp/ep6_k2.jpg`, verified across 1-star alley/garage + 2-star garage:
  //   POS: [0.9999, 0.8733, 0.6583] (min=0.6583) vs NEG: [0.0, 0.0, 0.1015, 0.1482, 0.0, 0.0] (max=0.1482) => MARGIN +0.5101!
  const POLICE_WANTED_STAR_TOPRIGHT_SIG = {
    id: "police_wanted_star_topright_v1",
    version: 1,
    roi: [0.945, 0.015, 0.992, 0.095],
    defaultRoi: [0.945, 0.015, 0.992, 0.095],
    gateBase: 1.0,
    brightCoreTarget: 0.0435,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.74,
    lockThreshold: 0.78,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.9734, 0.0653],
    weights: { patchNCC: 0.72, brightCore: 0.28, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { refRatio: 0.0366, hotRedMinRG: 24, minLuma: 0.30000001192092896, minBG: -4, hotRedMinLuma: 0.25, hotRedMinR: 135, targetRatio: 0.20000000298023224, minRG: 9 },
    radialContrast: { midWeight: 0.4000000059604645, rMidFracH: 0.05, rOuterFracH: 0.08, refInnerLuma: 0.1652, rCoreFracH: 0.02, outerWeight: 0.6000000238418579, refContrast: 0.0184, targetContrast: 0.42, refMidLuma: 0.1193, refOuterLuma: 0.1656 },
    patchLuma: [
      0.331, 0.331, 0.3184, 0.4673, 1.1761, 1.6222, 1.1873, 0.9498, 0.9391, 0.9391, 0.9391, 0.9391,
      0.331, 0.331, 0.3184, 0.4673, 1.1761, 1.6222, 1.1873, 0.9498, 0.9391, 0.9391, 0.9391, 0.9391,
      0.4317, 0.4317, 0.4497, 1.0398, 1.5834, 1.4082, 0.8822, 0.9969, 0.7653, 0.7653, 0.7653, 0.7653,
      1.8849, 1.8849, 1.828, 1.0926, 0.796, 0.9933, -0.3624, -0.1615, -0.1539, -0.1539, -0.1539, -0.1539,
      0.3369, 0.3369, -0.0568, -0.6816, -0.9272, -1.0234, 1.658, -0.2907, -0.2662, -0.2662, -0.2662, -0.2662,
      -0.8415, -0.8415, -0.9074, -0.9972, -0.9579, -0.9715, -0.1629, -0.2974, -0.2284, -0.2284, -0.2284, -0.2284,
      0.9513, 0.9513, -0.5113, 1.3131, 0.8007, -0.0706, 7.21, -0.2848, -0.3291, -0.3291, -0.3291, -0.3291,
      -0.9272, -0.9272, -0.9001, -0.7972, -0.8496, -0.7101, -0.2148, -0.3395, -0.3291, -0.3291, -0.3291, -0.3291,
      -1.0364, -1.0364, -1.0364, -1.0053, -1.0184, -0.8689, -0.3553, -0.3422, -0.2853, -0.2853, -0.2853, -0.2853,
      -1.0364, -1.0364, -1.0364, -1.0053, -1.0184, -0.8689, -0.3553, -0.3422, -0.2853, -0.2853, -0.2853, -0.2853,
      -1.0364, -1.0364, -1.0364, -1.0053, -1.0184, -0.8689, -0.3553, -0.3422, -0.2853, -0.2853, -0.2853, -0.2853,
      -1.0364, -1.0364, -1.0364, -1.0053, -1.0184, -0.8689, -0.3553, -0.3422, -0.2853, -0.2853, -0.2853, -0.2853,
    ],
  };
  // Pit Stop 8 Fix 1: Red Crime Alert Badge below top-right wanted star (`[0.935, 0.055, 0.992, 0.098]`):
  // Extracted from Epoch #6 1★ `/tmp/ep6_k2.jpg` -> POS=0.9999 (chroma=0.1267, ncc=1.0) vs NEG max=0.3301 (ep8_k2=0.0, ep4_k2=0.0, ep6_end=0.0) => MARGIN +0.6698!
  // Requiring BOTH Star >= 0.74 AND Red Badge >= 0.58 across >= 3 consecutive ticks eliminates daytime bright-sky false triggers!
  const POLICE_WANTED_RED_BADGE_SIG = {
    id: "police_wanted_red_badge_v1",
    version: 1,
    roi: [0.935, 0.055, 0.992, 0.098],
    defaultRoi: [0.935, 0.055, 0.992, 0.098],
    gateBase: 1.0,
    brightCoreTarget: 0.5,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.66,
    lockThreshold: 0.8,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.9633, 0.1056],
    weights: { patchNCC: 0.5, chromaTint: 0.5, brightCore: 0.0, radialContrast: 0.0 },
    chromaTint: { targetRatio: 0.1267, minLuma: 0.30000001192092896, hotRedMinLuma: 0.25, hotRedMinR: 135, minBG: -4, refRatio: 0.1267, hotRedMinRG: 24, minRG: 9 },
    radialContrast: { refInnerLuma: 0.0064, refContrast: 0, refMidLuma: 0.1402, midWeight: 0.4000000059604645, outerWeight: 0.6000000238418579, refOuterLuma: 0.102, rOuterFracH: 0.08, rMidFracH: 0.05, rCoreFracH: 0.02, targetContrast: 0.42 },
    patchLuma: [
      -0.4197, -0.4197, -0.4359, -0.3135, -0.282, -0.3979, -0.4201, 0.1019, 0.148, 0.1634, 0.1634, 0.1634,
      -0.4197, -0.4197, -0.4359, -0.3135, -0.282, -0.3979, -0.4201, 0.1019, 0.148, 0.1634, 0.1634, 0.1634,
      -0.3718, -0.3718, 0.1278, -0.3084, -0.4569, 0.1222, -0.4681, 0.4869, 0.1104, 0.1741, 0.1741, 0.1741,
      1.6838, 1.6838, 4.5459, 1.6271, 0.9134, 5.6095, 0.1325, 8.1446, 0.2541, 0.0997, 0.0997, 0.0997,
      -0.4381, -0.4381, -0.0975, -0.3872, -0.4013, -0.0246, -0.2395, 0.4573, 0.1036, 0.0997, 0.0997, 0.0997,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
      -0.5014, -0.5014, -0.5014, -0.5014, -0.4749, -0.4266, -0.4377, 0.0997, 0.0886, 0.1369, 0.1369, 0.1369,
    ],
  };

  // Pit Stop 8 Fix 2 + Epoch 11 Mid-Run Hotfix #1: Pure-CPU `潛水 R1` Murky-Water Detector (`[0.90, 0.91, 0.99, 0.98]`):
  // Extracted from Epoch #8 murky harbor water `/tmp/ep8_k2.jpg` -> pure patchNCC=1.0000 on murky water vs 0.1506 on bright sunlit pavement!
  // Zero brightCore weight eliminates bright sunlit cobblestone / construction concrete false triggers (`Epoch 10 c04`, `Epoch 11 c01 t=68s`)!
  const SWIM_DIVE_R1_PROMPT_SIG = {
    id: "swim_dive_r1_prompt_v1",
    version: 2,
    roi: [0.90, 0.91, 0.99, 0.98],
    defaultRoi: [0.90, 0.91, 0.99, 0.98],
    gateBase: 1.0,
    brightCoreTarget: 0.04,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.68,
    lockThreshold: 0.78,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.9328, 0.9597],
    weights: { patchNCC: 1.0, brightCore: 0.0, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { minLuma: 0.30000001192092896, hotRedMinR: 135, hotRedMinRG: 24, hotRedMinLuma: 0.25, minRG: 9, minBG: -4, targetRatio: 0.20000000298023224, refRatio: 0 },
    radialContrast: { midWeight: 0.4000000059604645, refInnerLuma: 0.4631, targetContrast: 0.42, rOuterFracH: 0.08, rCoreFracH: 0.02, refMidLuma: 0.3859, refOuterLuma: 0.4082, rMidFracH: 0.05, refContrast: 0.0638, outerWeight: 0.6000000238418579 },
    patchLuma: [
      -0.0045, -0.0045, -0.0092, 0.815, -0.0554, -0.0554, -0.0554, -0.0968, -0.0554, -0.0139, -0.0554, -0.0139,
      -0.0045, -0.0045, -0.0092, 0.815, -0.0554, -0.0554, -0.0554, -0.0968, -0.0554, -0.0139, -0.0554, -0.0139,
      -0.0045, -0.0045, -0.0459, 0.1104, -0.1383, -0.0968, -0.0554, -0.0968, -0.0554, -0.0139, -0.0554, -0.0139,
      -0.1703, -0.1703, -0.2117, 0.9393, -0.1797, -0.1673, -0.0554, -0.1383, -0.0554, -0.0187, -0.0263, -0.487,
      -0.6262, -0.6262, -0.4604, -0.7075, -1.3322, -1.3707, -1.3139, 0.1883, -0.0916, -0.5591, 0.1986, -0.5686,
      -0.0459, -0.0459, 1.3632, -0.9098, 4.1123, 4.4727, 3.1973, 2.0616, -0.2574, 5.6992, -1.1698, 4.8689,
      -0.2946, -0.2946, -0.2946, -1.0623, 1.8204, 1.5231, 2.1294, -1.0659, -0.3403, -0.2676, -1.6189, -0.1147,
      -0.2946, -0.2946, -0.3361, -0.3011, 0.2566, -0.0408, -0.1437, -0.4433, -0.3746, -0.4989, -0.3065, -0.3775,
      -0.2946, -0.2946, -0.3361, -0.3011, 0.2566, -0.0408, -0.1437, -0.4433, -0.3746, -0.4989, -0.3065, -0.3775,
      -0.2946, -0.2946, -0.3361, -0.3011, 0.2566, -0.0408, -0.1437, -0.4433, -0.3746, -0.4989, -0.3065, -0.3775,
      -0.2946, -0.2946, -0.3361, -0.3011, 0.2566, -0.0408, -0.1437, -0.4433, -0.3746, -0.4989, -0.3065, -0.3775,
      -0.2946, -0.2946, -0.3361, -0.3011, 0.2566, -0.0408, -0.1437, -0.4433, -0.3746, -0.4989, -0.3065, -0.3775,
    ],
  };

  // Pit Stop 22 + Epoch 23 Mid-Run Hotfix #1: Swift-native Dark-Water `潛水 R1` Detector (`[0.910, 0.925, 0.988, 0.978]`):
  // Extracted via live Swift `POST /api/v3/fsm/extract` & verified via `POST /api/v3/fsm/match_image`:
  // POS ep23_live_t90s = 0.8356, POS ep22_end_frame = 0.8396 vs MAX NEG = 0.2585 (+0.5771 margin)!
  const SWIM_DIVE_R1_DARK_SIG = {
    id: "swim_dive_r1_dark_v1",
    version: 2,
    roi: [0.91, 0.925, 0.988, 0.978],
    defaultRoi: [0.91, 0.925, 0.988, 0.978],
    peakNorm: [0.9383, 0.975],
    gateBase: 1.0,
    brightCoreTarget: 0.5,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.66,
    lockThreshold: 0.8,
    weakThreshold: 0.58,
    patchSize: 12,
    weights: { patchNCC: 1.0, brightCore: 0.0, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { hotRedMinRG: 24, minBG: -4, hotRedMinLuma: 0.25, refRatio: 0, hotRedMinR: 135, minRG: 9, targetRatio: 0.20000000298023224, minLuma: 0.30000001192092896 },
    radialContrast: { refOuterLuma: 0.1859, midWeight: 0.4000000059604645, rOuterFracH: 0.08, rCoreFracH: 0.02, rMidFracH: 0.05, outerWeight: 0.6000000238418579, refMidLuma: 0.275, refInnerLuma: 0.2966, targetContrast: 0.42, refContrast: 0.075 },
    patchLuma: [
      -0.2521, -0.2521, -0.2733, -0.2473, -0.1417, -0.1604, -0.2051, -0.2473, -0.2051, -0.1269, -0.1763, -0.231,
      -0.2521, -0.2521, -0.2733, -0.2473, -0.1417, -0.1604, -0.2051, -0.2473, -0.2051, -0.1269, -0.1763, -0.231,
      -0.231, -0.231, -0.2521, -0.2497, -0.1441, -0.1417, -0.2138, -0.2497, -0.2709, -0.2772, -0.3218, -0.3665,
      -0.1863, -0.1863, -0.4501, 2.2865, 2.8835, -0.2373, -0.4501, -0.2334, 1.0736, 4.4469, 4.4371, -0.3556,
      -0.3867, -0.3867, -0.4501, 2.1636, 3.0487, -0.1966, 4.0928, -0.2099, 1.428, 0.6909, 1.4093, -0.3445,
      -0.3593, -0.3593, -0.4501, 2.5168, 4.3324, 1.9164, -0.4501, -0.4501, -0.4166, 2.4932, 2.2324, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
      -0.429, -0.429, -0.4163, -0.4438, -0.4501, -0.2835, -0.2621, -0.2497, -0.3767, -0.343, -0.3007, -0.429,
    ],
  };

  // Pit Stop 21 (e21_end_frame.jpg + e18 live_t8m20.jpg): Pure-CPU Crimson-Red Wanted Minimap Detector (`[0.025, 0.775, 0.215, 0.925]`):
  // Empirically verified on real PS5 frames: POS=1.0000 (95.8% red minimap on e21_end_frame.jpg) vs MAX NEG=0.0030 (+0.9970 margin)!
  const WANTED_RED_MINIMAP_SIG = {
    id: "wanted_red_minimap_v1",
    version: 1,
    roi: [0.025, 0.775, 0.215, 0.925],
    defaultRoi: [0.025, 0.775, 0.215, 0.925],
    gateBase: 1.0,
    matchThreshold: 0.72,
    weights: { chromaTint: 1.0, patchNCC: 0.0, brightCore: 0.0, radialContrast: 0.0 },
    chromaTint: {
      minLuma: 0.12,
      minRG: 28.0,
      minBG: -20.0,
      hotRedMinLuma: 0.12,
      hotRedMinR: 75.0,
      hotRedMinRG: 30.0,
      targetRatio: 0.30,
    },
    radialContrast: { rCoreFracH: 0.015, rMidFracH: 0.025, rOuterFracH: 0.040, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
  };

  // v169-pit197 (#1354 E197 c06 1★ solid royal-blue search minimap -> 18.1s Map hang -> Busted):
  // Empirically measured ROI `[0.025, 0.775, 0.215, 0.925]` chroma: 1★ cooldown search paints minimap solid
  // royal-blue (`med(B-G)=44..56, p90=49..58, R-G≈-30`) vs city/ocean `p90<=22` & canal swim `p90<=12` (`+22..+34` margin!).
  // Strictly gated in `matchWantedBlueMinimapCv`: `!in_water`, `waterAhead < 0.25`, `!swimOcr`, `gps < 0.50`, `!nearPayNSprayBay`, `>= 5` ticks!
  const WANTED_BLUE_MINIMAP_SIG = {
    id: "wanted_blue_minimap_v1",
    version: 1,
    roi: [0.025, 0.775, 0.215, 0.925],
    defaultRoi: [0.025, 0.775, 0.215, 0.925],
    gateBase: 1.0,
    matchThreshold: 0.72,
    weights: { chromaTint: 1.0, patchNCC: 0.0, brightCore: 0.0, radialContrast: 0.0 },
    chromaTint: {
      minLuma: 0.12,
      minRG: -45.0,
      minBG: 36.0,
      hotRedMinLuma: 1.0,
      hotRedMinR: 255.0,
      hotRedMinRG: 255.0,
      targetRatio: 0.45,
    },
    radialContrast: { rCoreFracH: 0.015, rMidFracH: 0.025, rOuterFracH: 0.040, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
  };

  const WANTED_BLIND_PROBE_SIG = {
    id: "wanted_blind_probe_v1",
    roi: [0.02, 0.02, 0.08, 0.08],
    gateBase: 1.0,
    patchSize: 4,
    patchLuma: [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1],
    weights: { patchNCC: 1.0, brightCore: 0.0, chromaTint: 0.0, radialContrast: 0.0 },
  };

  let wantedCvConfirmStreak = 0;
  let wantedCvConfirmSec = 0;
  let wantedCvLastStep = -1;
  let wantedFlashHoldSec = 0;
  let wantedFlashLastStep = -1;
  let wantedBlueMinimapStreak = 0;
  let wantedBlueMinimapLastStep = -1;
  let foliageFalseWaterCooldownSec = 0;
  let foliageCooldownLastStep = -1;
  let rawInWaterHoldSec = 0;
  let rawInWaterLastStep = -1;
  let waterFracHoldSec = 0;
  let waterFracLastStep = -1;
  let recentDryRoadAheadSec = 0;
  let recentDryRoadLastStep = -1;
  let dualFlankCanalHoldSec = 0;
  let dualFlankCanalLastStep = -1;

  // Pit Stop 104 (#913 E104 c06-c07 Under-Bridge Swim Trap!):
  // Detects bottom-right swim HUD OCR (`潛水` / `上浮` / `游泳`) so floating under an overhead road bridge
  // (where minimap shows bridge asphalt `waterSum≈0, roadAhead>0`) ALWAYS triggers & sustains `swim_to_shore_sf`!
  function detectSwimOcrPrompt(obs) {
    if (!obs || typeof obs !== "object") return false;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    if (parts.length === 0) return false;
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");
    const low = raw.toLowerCase();
    if (
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0
    ) {
      return false;
    }
    return Boolean(
      compact.indexOf("潛水") >= 0 ||
      compact.indexOf("浮上水面") >= 0 ||
      compact.indexOf("浮上") >= 0 ||
      compact.indexOf("上浮") >= 0 ||
      compact.indexOf("游泳") >= 0 ||
      low.indexOf("dive") >= 0 ||
      low.indexOf("surface") >= 0
    );
  }

  // v209 (#1981/#1982 E258 c01 46.5s & E260 c11..c12 45.7s Slot-6 Red SUV 0★ minimap red-bleed veto):
  // Jason's own bright Red Personal SUV sitting in the bottom-left foreground (`cx < -0.25, cy > 0.25` or
  // `egoOwnRedSuvRisk === true`) shines straight through the translucent minimap `[0.025, 0.775, 0.215, 0.925]`,
  // scoring `WANTED_RED_MINIMAP_SIG >= 0.72` at `0★`. Veto standalone red-minimap chroma while preserving
  // genuine top-right wanted stars (`POLICE_WANTED_STAR_TOPRIGHT_SIG && POLICE_WANTED_RED_BADGE_SIG`) & `wantedLevel > 0`!
  function hasOwnRedSuvBehindMinimap(obs) {
    if (!obs || typeof obs !== "object") return false;
    const tr = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    if (!tr) return false;
    if (tr.egoVehicle && tr.egoVehicle.egoOwnRedSuvRisk === true) return true;
    if (Array.isArray(tr.cars)) {
      for (let i = 0; i < tr.cars.length; i++) {
        const car = tr.cars[i];
        if (!car || car.isOwnRedSuvRisk !== true) continue;
        const cx = Number(car.cx);
        const cy = Number(car.cy);
        const dist = Number(car.dist);
        if (
          (Number.isFinite(cx) && cx < -0.25 && Number.isFinite(cy) && cy > 0.25) ||
          (Number.isFinite(dist) && dist <= 0.25)
        ) {
          return true;
        }
      }
    }
    return false;
  }

  function matchWantedStarCv(obs, ctx) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function") return 0.0;
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene") return 0.0;
    const redSuvMinimapBleed = Boolean(
      !(obs && obs.isWanted === true) &&
      (Number(obs && obs.wantedLevel) || 0) <= 0 &&
      !hasActiveState(obs, "is_wanted") &&
      hasOwnRedSuvBehindMinimap(obs)
    );
    let bestWantedSc = 0.0;
    try {
      const redMapSc = redSuvMinimapBleed
        ? 0.0
        : (Number(ctx.cv.match(WANTED_RED_MINIMAP_SIG.roi, WANTED_RED_MINIMAP_SIG)) || 0.0);
      if (redMapSc >= WANTED_RED_MINIMAP_SIG.matchThreshold) {
        bestWantedSc = redMapSc;
      } else {
        const starSc = Number(ctx.cv.match(POLICE_WANTED_STAR_TOPRIGHT_SIG.roi, POLICE_WANTED_STAR_TOPRIGHT_SIG)) || 0.0;
        if (starSc >= POLICE_WANTED_STAR_TOPRIGHT_SIG.matchThreshold) {
          const redSc = Number(ctx.cv.match(POLICE_WANTED_RED_BADGE_SIG.roi, POLICE_WANTED_RED_BADGE_SIG)) || 0.0;
          if (redSc >= POLICE_WANTED_RED_BADGE_SIG.matchThreshold) {
            bestWantedSc = Math.min(starSc, redSc);
          }
        }
      }
      if (bestWantedSc < POLICE_WANTED_RED_BADGE_SIG.matchThreshold) return 0.0;
      // Reject blind constant test matchers (e.g. `() => 0.9`)
      const probe = Number(ctx.cv.match(WANTED_BLIND_PROBE_SIG.roi, WANTED_BLIND_PROBE_SIG)) || 0.0;
      if (probe >= bestWantedSc - 0.08 && probe >= 0.45) return 0.0;
    } catch (err) {
      rethrowIfFatalWatchdog(err);
      return 0.0;
    }
    return bestWantedSc;
  }

  function matchSwimDivePromptCv(obs, ctx) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function") return 0.0;
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_vehicle") return 0.0;
    // v170-pit198 (#1364 E198 c06 f=569..1226 Pause Menu fade false swim on dry G-Wagon):
    // Pause Menu bottom-right buttons (`攝影工坊 ⊗ 選擇 ✕ 返回 ◯`) can match `SWIM_DIVE_R1_PROMPT_SIG >= 0.72` while
    // `s1` flickers `in_water`/`on_foot` during fade-out. Veto whenever Pause/Map OCR is explicitly visible!
    const C_swCv = globalThis.__FSM_DRIVING_CORE__;
    if (C_swCv && typeof C_swCv.detectPauseOrMapMenuOcr === "function" && C_swCv.detectPauseOrMapMenuOcr(obs)) {
      return 0.0;
    }
    // Epoch 39 Mid-Run Hotfix #1 + Pit Stop 44 (#657 c04_20s.jpg `換座位 ✛` false-match):
    // Bottom-right prompts (`返回 ○` & `換座位 ✛` passenger seat under tree, empirical `swim_day=0.6004` vs genuine
    // `潛水 R1` `0.7879..0.8409`) occupy the exact bottom-right ROI! When `s1 !== "in_water"`:
    //   1) Veto if `PHONE_BACK_CIRCLE_SIG` (`返回 ○`) matches,
    //   2) Veto if a vehicle is visibly present (`vehFrac >= 0.12`),
    //   3) Tightened threshold (`0.68`/`0.66`) rejects `換座位 ✛` (`0.6004`), and dry-road `maxRoad9 >= 0.15`
    //      vetoes sub-lock scores (`< 0.82`) while preserving ultra-high `>= 0.82` canal seawall `潛水 R1` locks!
    if (s1 !== "in_water") {
      if (typeof globalThis.matchPhoneBackCircle === "function" && globalThis.matchPhoneBackCircle(ctx, obs)) {
        return 0.0;
      }
      if ((Number(obs && obs.vehFrac) || 0) >= 0.12) {
        return 0.0;
      }
    }
    let sc = 0.0;
    try {
      const scDay = Number(ctx.cv.match(SWIM_DIVE_R1_PROMPT_SIG.roi, SWIM_DIVE_R1_PROMPT_SIG)) || 0.0;
      const scDark = Number(ctx.cv.match(SWIM_DIVE_R1_DARK_SIG.roi, SWIM_DIVE_R1_DARK_SIG)) || 0.0;
      const dayHit = scDay >= SWIM_DIVE_R1_PROMPT_SIG.matchThreshold ? scDay : 0.0;
      const darkHit = scDark >= SWIM_DIVE_R1_DARK_SIG.matchThreshold ? scDark : 0.0;
      sc = Math.max(dayHit, darkHit);
      if (sc <= 0.0) return 0.0;
      // Pit Stop 57 (#717 Epoch 57 c08 20s turquoise graffiti mural false swim with `waterFrac = 0.00` & `s1 = on_foot`):
      // When Stage-4 water segmentation explicitly proves ZERO water pixels (`waterFrac < 0.02`) and `s1 !== "in_water"`,
      // require ultra-high genuine `潛水 R1` CV score (`>= 0.74`) so graffiti walls / trash cans never false-trigger swimming!
      const hasWaterFracCv = Boolean(obs && obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)));
      if (hasWaterFracCv && Number(obs.waterFrac) < 0.02 && s1 !== "in_water" && sc < 0.74) {
        return 0.0;
      }
      if (s1 !== "in_water" && sc < 0.78) {
        let maxR9 = Number(obs && obs.roadFrac) || 0.0;
        if (Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
          let nonDef = false;
          for (let ri = 0; ri < 9; ri++) {
            const rv = Number(obs.corridorRoad9[ri]);
            if (Number.isFinite(rv) && Math.abs(rv - 0.50) > 1e-6) nonDef = true;
          }
          if (nonDef) {
            for (let ri = 0; ri < 9; ri++) {
              const rv = Number(obs.corridorRoad9[ri]);
              if (Number.isFinite(rv) && rv > maxR9) maxR9 = rv;
            }
          }
        }
        if (maxR9 >= 0.15) return 0.0;
      }
      const probe = Number(ctx.cv.match(WANTED_BLIND_PROBE_SIG.roi, WANTED_BLIND_PROBE_SIG)) || 0.0;
      if (probe >= sc - 0.08 && probe >= 0.35) return 0.0;
    } catch (err) {
      rethrowIfFatalWatchdog(err);
      return 0.0;
    }
    return sc;
  }

  // FSM v230q (#2673 P0 #3 — E317 EV1 `投降` police gunpoint arrest cure):
  // GTA VI shows `投降` (Surrender) at police gunpoint even when `obs.wantedLevel === 0` and `audio.siren === 0.08`!
  // Strictly exclude Pause/Map/Save/Shop menus so menu text can NEVER false-trigger escape!
  function detectSurrenderGunpointOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 === "menu" || s1 === "map") return false;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    if (parts.length === 0) return false;
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");
    if (
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("攝影工坊") >= 0 ||
      compact.indexOf("離開遊戲") >= 0 ||
      compact.indexOf("重新噴漆") >= 0 ||
      compact.indexOf("出售價值") >= 0
    ) {
      return false;
    }
    if (compact.indexOf("投降") >= 0) return true;
    const low = raw.toLowerCase();
    return /\bsurrender\b/.test(low);
  }

  function isWantedNow(obs, ctx) {
    if (!obs || typeof obs !== "object") return false;
    const stepNum = ctx ? Number(ctx.stepCount) : NaN;
    const isNewStep = !Number.isFinite(stepNum) || stepNum !== wantedFlashLastStep;
    if (isNewStep) {
      if (Number.isFinite(stepNum)) wantedFlashLastStep = stepNum;
      wantedFlashHoldSec = Math.max(0, wantedFlashHoldSec - safeDt(obs));
    }
    if (
      obs.isWanted === true ||
      Number(obs.wantedLevel) > 0 ||
      hasActiveState(obs, "is_wanted") ||
      detectSurrenderGunpointOcr(obs)
    ) {
      wantedCvConfirmStreak = 3;
      wantedFlashHoldSec = 3.5;
      return true;
    }
    // Pit Stop 42 (#648) + Pit Stop 86 (#846) + Pit Stop 106 (#923 E106 c04 f429/f933/f1456 0★ false evade right outside doorway!):
    // When strong Pay 'n' Spray GPS (`minimapGpsConf >= 0.50`) OR active courtyard destination (`destInMinimap === true`
    // or within 25s of close bay `globalThis.__CLOSE_BAY_SINCE_SEC__ <= 25.0`), red brake lights / red garage doors
    // MUST NOT hijack `pos:final_garage_homing` into 0★ `evade_police_drive`! Require strict `>= 0.92` & `>= 5` ticks
    // near Pay 'n' Spray (or `>= 0.85` & `>= 3` ticks on strong GPS)!
    if (ctx) {
      const dualSc = matchWantedStarCv(obs, ctx);
      const gpsActiveStrongW = (Number(obs.minimapGpsConf) || 0) >= 0.50;
      const nearPayNSprayBayW = Boolean(
        (obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true) ||
        (Number.isFinite(Number(globalThis.__CLOSE_BAY_SINCE_SEC__)) && Number(globalThis.__CLOSE_BAY_SINCE_SEC__) <= 25.0)
      );
      const effCvThresh = nearPayNSprayBayW
        ? 0.92
        : (gpsActiveStrongW ? 0.85 : POLICE_WANTED_RED_BADGE_SIG.matchThreshold);
      const reqTicksW = nearPayNSprayBayW ? 5 : 3;
      const isNewTick = !Number.isFinite(stepNum) || stepNum !== wantedCvLastStep;
      if (isNewTick) {
        if (Number.isFinite(stepNum)) wantedCvLastStep = stepNum;
        if (dualSc >= effCvThresh) {
          wantedCvConfirmStreak = Math.min(wantedCvConfirmStreak + 1, 20);
          wantedCvConfirmSec = Math.min(wantedCvConfirmSec + safeDt(obs), 5.0);
        } else {
          wantedCvConfirmStreak = 0;
          wantedCvConfirmSec = 0;
        }
      }
      if (wantedCvConfirmStreak >= reqTicksW) {
        wantedFlashHoldSec = 3.5;
        return true;
      }
    }
    return false;
  }

  function matchWantedBlueMinimapCv(obs, ctx) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function") return 0.0;
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_water") return 0.0;
    if (detectSwimOcrPrompt(obs)) return 0.0;
    if (obs && obs.minimapGeo && typeof obs.minimapGeo === "object" && (Number(obs.minimapGeo.waterAhead) || 0) >= 0.25) return 0.0;
    if ((Number(obs && obs.minimapGpsConf) || 0) >= 0.50) return 0.0;
    const nearPayNSprayBayB = Boolean(
      (obs && obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true) ||
      (Number.isFinite(Number(globalThis.__CLOSE_BAY_SINCE_SEC__)) && Number(globalThis.__CLOSE_BAY_SINCE_SEC__) <= 25.0)
    );
    if (nearPayNSprayBayB) return 0.0;
    try {
      const blueSc = Number(ctx.cv.match(WANTED_BLUE_MINIMAP_SIG.roi, WANTED_BLUE_MINIMAP_SIG)) || 0.0;
      if (blueSc < WANTED_BLUE_MINIMAP_SIG.matchThreshold) return 0.0;
      const probe = Number(ctx.cv.match(WANTED_BLIND_PROBE_SIG.roi, WANTED_BLIND_PROBE_SIG)) || 0.0;
      if (probe >= blueSc - 0.08 && probe >= 0.45) return 0.0;
      return blueSc;
    } catch (err) {
      rethrowIfFatalWatchdog(err);
      return 0.0;
    }
  }

  // Pit Stop 28 (#575) + v169-pit197 (#1354 E197 c06 1★ solid royal-blue search minimap!):
  // Police wanted minimaps alternate crimson-red <-> royal-blue every ~0.6s, and stay solid royal-blue for 36s+
  // in 1★ search/cooldown mode! Hold a 3.5s post-red/blue guard so steal_and_sell_car NEVER opens the Map while
  // GTA VI hides `給點顏色噴漆店`, yet clears cleanly once search ends!
  function isWantedForMapGuard(obs, ctx) {
    if (isWantedNow(obs, ctx)) return true;
    if (ctx) {
      const stepNumB = Number(ctx.stepCount);
      const isNewTickB = !Number.isFinite(stepNumB) || stepNumB !== wantedBlueMinimapLastStep;
      if (isNewTickB) {
        if (Number.isFinite(stepNumB)) wantedBlueMinimapLastStep = stepNumB;
        const blueScNow = matchWantedBlueMinimapCv(obs, ctx);
        if (blueScNow >= WANTED_BLUE_MINIMAP_SIG.matchThreshold) {
          wantedBlueMinimapStreak = Math.min(wantedBlueMinimapStreak + 1, 20);
        } else {
          wantedBlueMinimapStreak = 0;
        }
      }
      if (wantedBlueMinimapStreak >= 5) {
        wantedFlashHoldSec = Math.max(wantedFlashHoldSec, 3.5);
        return true;
      }
    }
    return wantedFlashHoldSec > 0;
  }

  // v195 + v195b (#1671/#1672):
  // High-precision on-foot police/wanted pre-steal & mid-lockpick veto detector:
  // - 0 FP on 0★ night car-alarm/ambient sirens (`E225 c03` `lc=0, wALR=[0,0,0]`),
  // - True stepDelta*dtP decay (and tSec fallback) so `__ONFOOT_WANTED_FLASH_SEC__` NEVER zombies across non-calling steps,
  // - Explicitly cleared on loading/cutscene/menu/in_vehicle AND when `evade_police_sf` returns `wanted_cleared` / escaped!
  let onFootWantedLastStep = -1;
  let onFootWantedLastTSec = -1;
  function isLiveOnFootPoliceSignalNow(obs, ctx) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 !== "on_foot") return false;
    if (isWantedNow(obs, ctx) || isWantedForMapGuard(obs, ctx)) return true;
    const ocrArrP = Array.isArray(obs.v3LiveOCRSample) ? obs.v3LiveOCRSample : [];
    const ocrStrP = ocrArrP.join(" ") + " " + String(obs.ocrText || "") + " " + String(obs.hudText || "");
    if (/落網|投降|通緝|犯罪行為遭通報/.test(ocrStrP)) return true;
    const mgP = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    if (mgP) {
      const wAP = Number(mgP.waterAhead) || 0.0;
      const wLP = Number(mgP.waterLeft) || 0.0;
      const wRP = Number(mgP.waterRight) || 0.0;
      let maxR9P = Number(obs.roadFrac) || 0.0;
      if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9) {
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(obs.corridorRoad9[ri]) || 0.0;
          if (rv > maxR9P) maxR9P = rv;
        }
      }
      const hasDryRoadP = Boolean(maxR9P >= 0.45 || (Number(obs.roadFrac) || 0) >= 0.15);
      // 1) Solid royal-blue 1★ police siren-flash saturation on dry city street (`wA,wL,wR >= 0.90` + road present)
      if (wAP >= 0.90 && wLP >= 0.90 && wRP >= 0.90 && hasDryRoadP) return true;
      // 2) Corroborated 2-sector blue siren-flash (not in water!) + loud police siren (`>= 0.45`, catches
      //    E226 c13@1040..1055 storefront/street red<->blue fade edge with 0 FP on 0★ night car-alarm `wALR=[0,0,0]` like E225 c03!)
      const sirenP = (obs.audio && Number.isFinite(Number(obs.audio.siren))) ? Number(obs.audio.siren) : 0.0;
      if (wAP >= 0.90 && (wLP >= 0.90 || wRP >= 0.90) && (Number(obs.waterFrac) || 0) < 0.08 && sirenP >= 0.45) return true;
    }
    return false;
  }
  function isOnFootPoliceStealVetoNow(obs, ctx) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    const stepNumP = (ctx && ctx.stepCount !== undefined && ctx.stepCount !== null && Number.isFinite(Number(ctx.stepCount)))
      ? Number(ctx.stepCount)
      : ((typeof __stepCount === "number" && Number.isFinite(__stepCount)) ? __stepCount : NaN);
    const tSecP = (obs.tSec !== undefined && obs.tSec !== null && Number.isFinite(Number(obs.tSec))) ? Number(obs.tSec) : NaN;
    if (s1 === "loading" || s1 === "cutscene" || s1 === "menu" || s1 === "map" || s1 === "in_vehicle") {
      globalThis.__ONFOOT_WANTED_FLASH_SEC__ = 0;
      if (Number.isFinite(stepNumP)) onFootWantedLastStep = stepNumP;
      if (Number.isFinite(tSecP)) onFootWantedLastTSec = tSecP;
      return false;
    }
    const dtP = safeDt(obs);
    const isNewStepP = !Number.isFinite(stepNumP) || stepNumP !== onFootWantedLastStep;
    if (isNewStepP) {
      let elapsedDecayP = dtP;
      if (Number.isFinite(stepNumP)) {
        if (onFootWantedLastStep >= 0 && stepNumP > onFootWantedLastStep) {
          elapsedDecayP = Math.min(stepNumP - onFootWantedLastStep, 10000) * dtP;
        }
        onFootWantedLastStep = stepNumP;
      } else if (Number.isFinite(tSecP)) {
        if (onFootWantedLastTSec >= 0 && tSecP > onFootWantedLastTSec) {
          elapsedDecayP = Math.min(tSecP - onFootWantedLastTSec, 60.0);
        }
        onFootWantedLastTSec = tSecP;
      }
      const curHold = Number(globalThis.__ONFOOT_WANTED_FLASH_SEC__) || 0;
      if (curHold > 0) {
        globalThis.__ONFOOT_WANTED_FLASH_SEC__ = Math.max(0, curHold - elapsedDecayP);
      }
    }
    if (s1 !== "on_foot") return false;
    if (isLiveOnFootPoliceSignalNow(obs, ctx)) {
      globalThis.__ONFOOT_WANTED_FLASH_SEC__ = 6.0;
      return true;
    }
    return (Number(globalThis.__ONFOOT_WANTED_FLASH_SEC__) || 0) > 0;
  }

  // Pit Stop 75 (#808 Epoch 75 c02/c07 44s false `s1="in_water"` inside green park trees/canopy):
  // When Stage-5.2 `obs.minimapGeo` proves 100% dry city block (`landConf >= 0.35 && waterAhead < 0.08 &&
  // waterLeft < 0.08 && waterRight < 0.08`) AND `waterFrac < 0.10`, VETO false foliage `s1="in_water"`!
  function isDryLandMinimapVeto(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (detectSwimOcrPrompt(obs)) return false;
    const g = obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
    if (!g) return false;
    const landConf = Number(g.landConf);
    if (!Number.isFinite(landConf) || landConf < 0.35) return false;
    const wA = Number(g.waterAhead) || 0.0;
    const wL = Number(g.waterLeft) || 0.0;
    const wR = Number(g.waterRight) || 0.0;
    const wF = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
      ? Number(obs.waterFrac)
      : 0.0;
    return wA < 0.08 && wL < 0.08 && wR < 0.08 && wF < 0.10;
  }

  // v211 Fix 1 (#2028/#2029 E267 EV1 c10@2824 & c11@415 dry-asphalt 1★ blue-flash radar false swim_to_shore):
  // Solid royal-blue 1★ police radar washes out Swift `minimapGeo` to `(wA=0, wL=0, wR=0, landConf=0)` (bypassing
  // `isDryLandMinimapVeto` which requires `landConf >= 0.35`!), while dark awnings/walls fool VisionV31 into 1-4f
  // `s1="in_water"` blips with `waterFrac === 0.0000` and ZERO swim OCR / CV.
  // Preserves 100% of genuine water rescues (`GOLD #217` wf>=0.02 & mgWaterSum=2.15, `E266 c12` mgWaterSum=0.45 &
  // `潛水` OCR, `E227` wf>=0.25 & `潛水` OCR, and synthetic tests omitting `waterFrac`).
  function isDryPoliceBlueFlashWaterVeto(obs, ctx, opts) {
    if (!obs || typeof obs !== "object") return false;
    const oV = opts && typeof opts === "object" ? opts : {};
    if (detectSwimOcrPrompt(obs)) return false;
    const hasWf = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
    if (!hasWf || Number(obs.waterFrac) >= 0.02) return false;
    const mg = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    const mgWaterSum = mg
      ? ((Number(mg.waterAhead) || 0) + (Number(mg.waterLeft) || 0) + (Number(mg.waterRight) || 0))
      : 0.0;
    const mgLandConf = mg ? (Number(mg.landConf) || 0) : 0.0;
    if (mg && mgWaterSum >= 0.15) return false;
    const diveSc = (oV.divePromptSc !== undefined && oV.divePromptSc !== null && Number.isFinite(Number(oV.divePromptSc)))
      ? Number(oV.divePromptSc)
      : (ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0);
    if (diveSc >= 0.78) return false;
    const washedOutRadarMinimap = Boolean(mg && mgLandConf < 0.05 && mgWaterSum < 0.05);
    const sirenVal = (obs.audio && typeof obs.audio === "object" && obs.audio.siren !== undefined && obs.audio.siren !== null && Number.isFinite(Number(obs.audio.siren)))
      ? Number(obs.audio.siren) : 0.0;
    const policeWantedOrFlash = Boolean(
      obs.isWanted === true ||
      (Number(obs.wantedLevel) || 0) > 0 ||
      hasActiveState(obs, "is_wanted") ||
      sirenVal >= 0.20 ||
      wantedFlashHoldSec > 0 ||
      wantedBlueMinimapStreak >= 2 ||
      (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0 ||
      (Number(globalThis.__ONFOOT_WANTED_FLASH_SEC__) || 0) > 0 ||
      oV.wantedRecent === true
    );
    if (washedOutRadarMinimap || policeWantedOrFlash) return true;
    if (oV.fromDriving === true) {
      let maxRDrv = Number(obs.roadFrac) || 0.0;
      if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
        let nonDefR = false;
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(obs.corridorRoad9[ri]);
          if (Number.isFinite(rv) && Math.abs(rv - 0.50) > 1e-6) nonDefR = true;
        }
        if (nonDefR) {
          for (let ri = 0; ri < 9; ri++) {
            const rv = Number(obs.corridorRoad9[ri]);
            if (Number.isFinite(rv) && rv > maxRDrv) maxRDrv = rv;
          }
        }
      }
      if (maxRDrv >= 0.03) return true;
    }
    return false;
  }

  // FSM v231d (#2807/#2811 E329 c02/c08) + FSM v232 (#2827/#2830 E330 c04/c08 blue garage shutter & dry wall):
  // Dry city pavement / retaining wall signature (1:1 parity with BEV V3.8m `dryLandNotWater`):
  //   `!swimOcr && waterFrac < 0.03 && mgWaterMax <= 0.01 && (mgRoadAhead >= 0.15 || mgLandConf >= 0.40)`.
  // Kills 106/108 E330 bone-dry false `physInWater=true` frames while preserving 100% of real ocean swims!
  function isStrictDryConcreteWaterVeto(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (detectSwimOcrPrompt(obs)) return false;
    const hasWf = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
    if (!hasWf || Number(obs.waterFrac) >= 0.03) return false;
    const mg = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    if (!mg) return false;
    const mgWMax = Math.max(Number(mg.waterAhead) || 0, Number(mg.waterLeft) || 0, Number(mg.waterRight) || 0);
    const mgRoad = Number(mg.roadAhead) || 0;
    const mgLand = Number(mg.landConf) || 0;
    return Boolean(mgWMax <= 0.01 && (mgRoad >= 0.15 || mgLand >= 0.40));
  }

  // FSM v232g (#2917 E336 P1 #2 — 2-Star Flashing Blue Wanted-Minimap Dry-Tarmac Water Veto):
  // Mirrors BEV V3.8r `V3DynamicTruth.swift`: 2★ flashing blue police minimap emits `mgWater=(1,1,1), roadAhead=0`
  // oscillating against dry runway `roadAhead >= 0.50` while `waterFrac < 0.05 && bev.waterCells == 0 && !swimOcr`.
  // Preserves 100% of real ocean swims (`waterFrac >= 0.05` or `waterCells > 0`) and `E333` underwater OCR!
  function updateDryRoadAheadTracker(obs, ctx) {
    if (!obs || typeof obs !== "object") return recentDryRoadAheadSec;
    const stepNumD = ctx ? Number(ctx.stepCount) : NaN;
    const isNewStepD = !Number.isFinite(stepNumD) || stepNumD !== recentDryRoadLastStep;
    const hasWfD = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
    const wfD = hasWfD ? Number(obs.waterFrac) : NaN;
    const bevObjD = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const waterCellsD = (bevObjD && bevObjD.waterCells !== undefined && bevObjD.waterCells !== null && Number.isFinite(Number(bevObjD.waterCells)))
      ? Number(bevObjD.waterCells)
      : 0;
    if (detectSwimOcrPrompt(obs) || (hasWfD && wfD >= 0.15) || waterCellsD >= 100) {
      recentDryRoadAheadSec = 0.0;
      if (Number.isFinite(stepNumD)) recentDryRoadLastStep = stepNumD;
      return 0.0;
    }
    const mgD = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    const mgWMaxD = mgD
      ? Math.max(Number(mgD.waterAhead) || 0, Number(mgD.waterLeft) || 0, Number(mgD.waterRight) || 0)
      : 1.0;
    if (mgD && (Number(mgD.roadAhead) || 0) >= 0.50 && mgWMaxD <= 0.05 && hasWfD && wfD < 0.05 && waterCellsD === 0) {
      recentDryRoadAheadSec = 1.5;
      if (Number.isFinite(stepNumD)) recentDryRoadLastStep = stepNumD;
      return recentDryRoadAheadSec;
    }
    if (isNewStepD) {
      if (Number.isFinite(stepNumD)) recentDryRoadLastStep = stepNumD;
      if (recentDryRoadAheadSec > 0.0) {
        recentDryRoadAheadSec = Math.max(0.0, recentDryRoadAheadSec - safeDt(obs));
      }
    }
    return recentDryRoadAheadSec;
  }

  function isWantedFlashAllWaterDryTarmacVeto(obs, ctx, opts) {
    if (!obs || typeof obs !== "object") return false;
    updateDryRoadAheadTracker(obs, ctx);
    if (detectSwimOcrPrompt(obs)) return false;
    const hasWfF = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
    if (!hasWfF || Number(obs.waterFrac) >= 0.05) return false;
    const bevObjF = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const waterCellsF = (bevObjF && bevObjF.waterCells !== undefined && bevObjF.waterCells !== null && Number.isFinite(Number(bevObjF.waterCells)))
      ? Number(bevObjF.waterCells)
      : 0;
    if (waterCellsF > 0) return false;
    const mgF = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    const mgWMaxF = mgF
      ? Math.max(Number(mgF.waterAhead) || 0, Number(mgF.waterLeft) || 0, Number(mgF.waterRight) || 0)
      : 0.0;
    const mgRoadF = mgF ? (Number(mgF.roadAhead) || 0) : 0.0;
    const all1WaterFlashF = Boolean(
      mgF &&
      (Number(mgF.waterAhead) || 0) >= 0.98 &&
      (Number(mgF.waterLeft) || 0) >= 0.98 &&
      (Number(mgF.waterRight) || 0) >= 0.98
    );
    const recentDryRoadFlashF = Boolean(
      recentDryRoadAheadSec > 0.0 &&
      (mgWMaxF <= 0.05 || mgRoadF < 0.15 || all1WaterFlashF)
    );
    if (!all1WaterFlashF && !recentDryRoadFlashF) return false;
    const oF = (opts && typeof opts === "object") ? opts : {};
    if (oF.skipCv === true) return true;
    const diveScF = (oF.divePromptSc !== undefined && oF.divePromptSc !== null && Number.isFinite(Number(oF.divePromptSc)))
      ? Number(oF.divePromptSc)
      : (ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0);
    if (diveScF >= 0.72) return false;
    return true;
  }

  // FSM v232l (#3014 E343 c04..c05 + E344 c01..c02 P0 #2 — Murky Olive-Green Industrial Canal Rescue):
  // When murky olive-green canal water reads `waterFrac == 0.00` and `潛水` OCR drops out (so GPU `physInWater=false`),
  // sustained dual-flank minimap water surround (`s1 === "on_foot" && !seated && gps < 0.35 && wL >= 0.35 && wR >= 0.35`
  // strictly excluding all-1.0 wanted minimap flashes, wanted dry-tarmac flashes, and `qteCls === 1` car doors)
  // for `>= 0.50s` proves Jason is swimming inside a canal/basin -> enter & sustain `INT-1 swim_to_shore_sf`!
  // Empirical audit across 49 curated V4.0 clips: 0 / 9,039 GOLD sell FPs, 0 / 6 dry-land EV FPs, 6 / 6 real water TPs!
  function isDualFlankCanalWaterNow(obs, ctx, opts) {
    if (!obs || typeof obs !== "object") return false;
    const oDf = (opts && typeof opts === "object") ? opts : {};
    const dtDf = safeDt(obs);
    const stepNumDf = ctx ? Number(ctx.stepCount) : NaN;
    const hasPositiveStepDf = Number.isFinite(stepNumDf) && stepNumDf > 0;
    const isNewStepDf = !hasPositiveStepDf || stepNumDf !== dualFlankCanalLastStep;
    const s1Df = String(obs.s1 || obs.s1State || "");
    const dtObjDf = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    const trDf = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const seatedDf = Boolean(
      (dtObjDf && dtObjDf.physSeatedInCar === true) ||
      (trDf && trDf.egoCarVisible === true && (Number(trDf.egoCarCoverage) || 0) >= 0.35)
    );
    const gpsActiveDf = (Number(obs.minimapGpsConf) || 0) >= 0.35;
    const C_df = core();
    const pauseOrMapDf = Boolean(C_df && typeof C_df.detectPauseOrMapMenuOcr === "function" && C_df.detectPauseOrMapMenuOcr(obs));
    if ((s1Df !== "on_foot" && s1Df !== "in_water") || seatedDf || gpsActiveDf || pauseOrMapDf || Number(obs.qteCls) === 1) {
      if (!oDf.noTick) {
        dualFlankCanalHoldSec = 0.0;
        globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 0.0;
        if (hasPositiveStepDf) dualFlankCanalLastStep = stepNumDf;
      }
      return false;
    }
    if ((Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) || 0) > 0) {
      if (!oDf.noTick) {
        dualFlankCanalHoldSec = 0.0;
        globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 0.0;
        if (hasPositiveStepDf) dualFlankCanalLastStep = stepNumDf;
      }
      return false;
    }
    const mgDf = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    if (!mgDf) {
      if (!oDf.noTick && isNewStepDf) {
        if (hasPositiveStepDf) dualFlankCanalLastStep = stepNumDf;
        dualFlankCanalHoldSec = Math.max(0.0, dualFlankCanalHoldSec - dtDf * 1.5);
        globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = Math.max(0.0, (Number(globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__) || 0.0) - dtDf);
      }
      return false;
    }
    const wLDf = Number(mgDf.waterLeft) || 0.0;
    const wRDf = Number(mgDf.waterRight) || 0.0;
    const wADf = Number(mgDf.waterAhead) || 0.0;
    const bevObjDf = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const wCellsDf = (bevObjDf && bevObjDf.waterCells !== undefined && bevObjDf.waterCells !== null && Number.isFinite(Number(bevObjDf.waterCells)))
      ? Number(bevObjDf.waterCells) : 0;
    const wfDf = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
      ? Number(obs.waterFrac) : 0.0;
    // FSM v232l R2 (#3021 Red-Team P1 #3): Also exclude near-all-one minimap flash (`wA>=0.95 && wL>=0.95 && wR>=0.95`
    // with `waterFrac < 0.05 && waterCells === 0`, e.g. GOLD SELL6 `wL=1.0, wA=1.0, wR=0.96`).
    const isAllOneFlashDf = Boolean(
      (wADf >= 0.98 && wLDf >= 0.98 && wRDf >= 0.98) ||
      (wADf >= 0.95 && wLDf >= 0.95 && wRDf >= 0.95 && wfDf < 0.05 && wCellsDf === 0)
    );
    const wantedActiveDf = Boolean(
      obs.isWanted === true ||
      (Number(obs.wantedLevel) || 0) > 0 ||
      hasActiveState(obs, "is_wanted") ||
      wantedFlashHoldSec > 0
    );
    const wantedBlueBleedDf = Boolean(wantedActiveDf && wADf >= 0.90 && wfDf < 0.05 && wCellsDf === 0);
    const dryFlashVetoDf = Boolean(
      isAllOneFlashDf ||
      wantedBlueBleedDf ||
      isWantedFlashAllWaterDryTarmacVeto(obs, ctx, { skipCv: true }) ||
      isDryPoliceBlueFlashWaterVeto(obs, ctx)
    );
    const rawDualFlankNow = Boolean(!dryFlashVetoDf && wLDf >= 0.35 && wRDf >= 0.35);
    // FSM v235b Fix #2a (#3472 E413 c08..c09 Murky Olive-Green Canal Hysteresis):
    // Entry STILL requires strict dual-flank surround (`wL >= 0.35 && wR >= 0.35` for `>= 0.50s` -> 0 FP on dry
    // single-flank promenades like `wL=0.80, wR=0.10`), while ONCE INSIDE canal swim (`alreadyInSwim` or active
    // 4.5s `__SWIM_MURKY_CANAL_LATCH_SEC__`), turning parallel along the seawall (`wL=0.33, wR=0.79` or `0.67, 0.34`)
    // smoothly stays latched in canal water instead of dropping back to `lock_frontier_explore`!
    const murkyLatchPrevDf = Number(globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__) || 0.0;
    const dryZeroWaterNowDf = Boolean(wLDf < 0.10 && wRDf < 0.10 && wADf < 0.10 && wfDf < 0.03 && wCellsDf === 0);
    const asymmetricCanalTurnDf = Boolean(
      !dryFlashVetoDf &&
      (oDf.alreadyInSwim === true || murkyLatchPrevDf > 0.0) && (
        (Math.max(wLDf, wRDf) >= 0.45 && Math.min(wLDf, wRDf) >= 0.18) ||
        ((wLDf + wRDf) >= 0.65 && Math.min(wLDf, wRDf) >= 0.12)
      )
    );
    if (!oDf.noTick) {
      if (dryFlashVetoDf || dryZeroWaterNowDf) {
        dualFlankCanalHoldSec = 0.0;
        globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 0.0;
        if (hasPositiveStepDf) dualFlankCanalLastStep = stepNumDf;
      } else if (isNewStepDf) {
        if (hasPositiveStepDf) dualFlankCanalLastStep = stepNumDf;
        if (rawDualFlankNow) {
          dualFlankCanalHoldSec = Math.min(4.0, dualFlankCanalHoldSec + dtDf);
          if ((dualFlankCanalHoldSec + 1e-6) >= 0.50 || oDf.alreadyInSwim === true) {
            globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 4.5;
          }
        } else if (asymmetricCanalTurnDf) {
          globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = Math.max(2.5, murkyLatchPrevDf - dtDf * 0.25);
        } else {
          dualFlankCanalHoldSec = Math.max(0.0, dualFlankCanalHoldSec - dtDf * 1.5);
          globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = Math.max(0.0, murkyLatchPrevDf - dtDf);
        }
      }
    }
    if (rawDualFlankNow) {
      return Boolean(oDf.alreadyInSwim === true || (dualFlankCanalHoldSec + 1e-6) >= 0.50);
    }
    return Boolean(asymmetricCanalTurnDf);
  }

  function isInWaterNow(obs, ctx, opts) {
    if (!obs || typeof obs !== "object") return false;
    updateDryRoadAheadTracker(obs, ctx);
    // FSM v231 (#2771 — GPU > ML) + FSM v231d (#2807/#2811 E329 c02/c08 dry-concrete guard)
    // + FSM v232l (#3014 E343 c04..c05 + E344 c01..c02 murky olive canal sustained dual-flank rescue):
    // Authoritative Tier-2 GPU `obs.dynamicTruth.physInWater` overrides raw ML `is_in_water`,
    // with strict dry-concrete + flashing wanted-minimap belt-and-suspenders vetoes!
    const alreadyInSwim = Boolean(opts && opts.alreadyInSwim);
    const dtW = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    if (dtW && typeof dtW.physInWater === "boolean") {
      const s1W = String(obs.s1 || obs.s1State || "");
      if (s1W === "menu" || s1W === "map" || s1W === "loading" || s1W === "cutscene") {
        dualFlankCanalHoldSec = 0.0;
        globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 0.0;
        if (s1W === "loading" || s1W === "cutscene") {
          globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
          globalThis.__SWIM_CANAL_AXIS_LEFT_SEC__ = 0.0;
          globalThis.__SWIM_CANAL_SEAWALL_STALL_SEC__ = 0.0;
        }
        return false;
      }
      // FSM v232d (#2878 E333 c06 P0) + FSM v235b Fix #2a (#3472 E413 c08..c09):
      // Explicit GTA VI swim HUD OCR (`潛水`/`浮上水面`/`上浮`/`游泳`) OR high-conf `潛水 R1` CV (`>= 0.78`)
      // ALWAYS proves swimming & arms a sticky `4.5s` grace (`__RECENT_SWIM_OCR_SEC__`) across 1Hz OCR dropouts
      // even when GPU `physInWater === false` in murky olive-green canals! Cleared immediately on real vehicle
      // seating, GPS lock, ladder climb lock, or walking on confirmed dry city streets!
      const diveCvDtW = (ctx && s1W !== "in_vehicle" && dtW.physSeatedInCar !== true) ? matchSwimDivePromptCv(obs, ctx) : 0.0;
      const swimHudActiveDtW = Boolean(
        (detectSwimOcrPrompt(obs) || diveCvDtW >= 0.78) &&
        dtW.physSeatedInCar !== true &&
        (s1W !== "in_vehicle" || (Number(obs.minimapGpsConf) || 0) < 0.35)
      );
      if (swimHudActiveDtW) {
        foliageFalseWaterCooldownSec = 0;
        rawInWaterHoldSec = 4.0;
        waterFracHoldSec = 2.0;
        globalThis.__RECENT_SWIM_OCR_SEC__ = 4.5;
        globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
        return true;
      }
      if (Number.isFinite(globalThis.__RECENT_SWIM_OCR_SEC__) && globalThis.__RECENT_SWIM_OCR_SEC__ > 0) {
        const stepNumDtOcr = ctx ? Number(ctx.stepCount) : NaN;
        const isNewStepDtOcr = !Number.isFinite(stepNumDtOcr) || stepNumDtOcr !== foliageCooldownLastStep;
        const gpsNowDtClr = (Number(obs.minimapGpsConf) || 0) >= 0.35;
        const mgDtClr = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const mgWMaxDtClr = mgDtClr
          ? Math.max(Number(mgDtClr.waterAhead) || 0, Number(mgDtClr.waterLeft) || 0, Number(mgDtClr.waterRight) || 0)
          : 0.0;
        const dryStreetWalkClearDt = Boolean(
          mgDtClr &&
          mgWMaxDtClr < 0.05 &&
          isStrictDryConcreteWaterVeto(obs) &&
          (Number(obs.roadFrac) || 0) >= 0.25 &&
          (dtW.physMoving === true || Number(dtW.physSpeedMps || 0) >= 1.2)
        );
        if (s1W === "in_vehicle" || dtW.physSeatedInCar === true || gpsNowDtClr || (Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) || 0) > 0 || dryStreetWalkClearDt) {
          globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
        } else {
          if (isNewStepDtOcr) {
            if (Number.isFinite(stepNumDtOcr)) foliageCooldownLastStep = stepNumDtOcr;
            globalThis.__RECENT_SWIM_OCR_SEC__ = Math.max(0.0, globalThis.__RECENT_SWIM_OCR_SEC__ - safeDt(obs));
          }
          if (globalThis.__RECENT_SWIM_OCR_SEC__ > 0.0) {
            return true;
          }
        }
      }
      if (isDualFlankCanalWaterNow(obs, ctx, { alreadyInSwim: alreadyInSwim })) {
        foliageFalseWaterCooldownSec = 0;
        rawInWaterHoldSec = 4.0;
        return true;
      }
      if (dtW.physInWater !== true) return false;
      if (isStrictDryConcreteWaterVeto(obs)) return false;
      if (isWantedFlashAllWaterDryTarmacVeto(obs, ctx)) return false;
      return true;
    }
    const stepNumW = ctx ? Number(ctx.stepCount) : NaN;
    const isNewStepW = !Number.isFinite(stepNumW) || stepNumW !== foliageCooldownLastStep;
    if (isNewStepW) {
      if (Number.isFinite(stepNumW)) foliageCooldownLastStep = stepNumW;
      if (foliageFalseWaterCooldownSec > 0) {
        foliageFalseWaterCooldownSec = Math.max(0, foliageFalseWaterCooldownSec - safeDt(obs));
      }
    }
    const s1 = String(obs.s1 || obs.s1State || "");
    const C_iw = globalThis.__FSM_DRIVING_CORE__;
    const pauseOrMapOcrNow = Boolean(C_iw && typeof C_iw.detectPauseOrMapMenuOcr === "function" && C_iw.detectPauseOrMapMenuOcr(obs));
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || pauseOrMapOcrNow) {
      waterFracHoldSec = 0;
      rawInWaterHoldSec = 0;
      dualFlankCanalHoldSec = 0.0;
      if (s1 === "loading" || s1 === "cutscene") {
        globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
        globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
      }
      return false;
    }
    // Pit Stop 104 (#913 E104 c06-c07) + v152-pit179 (#1221/#1222 E179 c06/c08 nighttime river `s1="in_vehicle"`):
    // 1) Explicit swim HUD OCR (`潛水` / `浮上水面` / `上浮` / `游泳`) ALWAYS proves we are swimming — EVEN when
    //    nighttime VisionV31 misclassifies dark water / moored boat hulls as `s1 === "in_vehicle"` — whenever
    //    no live driving GPS route is active (`minimapGpsConf < 0.25`)! (57-clip sweep: 5/5 TP, 0/52 FP!)
    // 2) SemSeg `obs.waterFrac >= 0.22` sustained >= 1.5s while NOT in vehicle -> ALWAYS in water even under road bridges!
    const swimOcrNow = Boolean(
      detectSwimOcrPrompt(obs) &&
      (s1 !== "in_vehicle" || (Number(obs.minimapGpsConf) || 0) < 0.35)
    );
    if (swimOcrNow) {
      foliageFalseWaterCooldownSec = 0;
      rawInWaterHoldSec = 4.0;
      waterFracHoldSec = 2.0;
      globalThis.__RECENT_SWIM_OCR_SEC__ = 3.0;
      // Live `潛水` OCR proves Jason slipped back into water -> immediately release any active seawall ladder lock!
      globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
      return true;
    }
    if (Number.isFinite(globalThis.__RECENT_SWIM_OCR_SEC__) && globalThis.__RECENT_SWIM_OCR_SEC__ > 0) {
      const gpsNowClr = (Number(obs.minimapGpsConf) || 0) >= 0.35;
      const egoCarClr = Boolean(obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35);
      if (gpsNowClr || egoCarClr) {
        globalThis.__RECENT_SWIM_OCR_SEC__ = 0;
      } else if (isNewStepW) {
        globalThis.__RECENT_SWIM_OCR_SEC__ = Math.max(0, globalThis.__RECENT_SWIM_OCR_SEC__ - safeDt(obs));
      }
      // FSM v230g.1 (#2455/#2463 E304 c05/c06 dark-pier `潛水 R1` continuity when `waterFrac == 0`):
      // Bridge 1Hz OCR dropout frames while NOT in a vehicle, NOT climbing a seawall ladder (live `潛水` OCR above
      // still fires immediately if Jason drops back into the canal!), and NOT on confirmed dry city land!
      if (
        globalThis.__RECENT_SWIM_OCR_SEC__ > 0 &&
        s1 !== "in_vehicle" &&
        !(Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) > 0) &&
        !isDryLandMinimapVeto(obs) &&
        !(obs.waterFrac === undefined && !obs.minimapGeo && Number(obs.roadFrac) >= 0.35)
      ) {
        return true;
      }
    }
    const hasWaterFracPre = Boolean(obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)));
    const waterFracValPre = hasWaterFracPre ? Number(obs.waterFrac) : 0.0;
    // FSM v230u (#2716 P0 #2 — E322 c03..c04 Submerged Car Under Bridge `waterCells = 217..972` Cure!):
    // When a highway overpass/bridge sits directly above a murky river, `minimapGeo` reads the bridge asphalt
    // (`roadAhead=0.93, landConf=0.94, waterAhead=0`) and murky water keeps `waterFrac=0.03..0.18 < 0.22`,
    // while BEV 3D water voxels (`bev.waterCells`) explode to `217..972` (0/61 dry-land fixtures ever reach 150!).
    // Immediately after `pos:flooded_car_bailout_tri` (`__RECENT_FLOODED_SWIM_HANDOFF_SEC__ > 0` with `waterCells >= 200`),
    // OR on overwhelming `waterCells >= 400 && waterFrac >= 0.03` while not in a vehicle, hand off cleanly to `swim_to_shore_sf`!
    const bevObjW = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const bevWaterCellsW = (bevObjW && bevObjW.waterCells !== undefined && bevObjW.waterCells !== null && Number.isFinite(Number(bevObjW.waterCells)))
      ? Number(bevObjW.waterCells)
      : 0;
    const pendingFloodedCarBailW = Boolean(
      (Number(globalThis.__FSM_RECENT_IN_VEHICLE_SEC__) || 0.0) > 0.0 &&
      (Number(globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__) || 0.0) <= 0.0
    );
    if (
      s1 !== "in_vehicle" && (
        (bevWaterCellsW >= 200 && (Number(globalThis.__RECENT_FLOODED_SWIM_HANDOFF_SEC__) || 0.0) > 0.0) ||
        (!pendingFloodedCarBailW && bevWaterCellsW >= 400 && waterFracValPre >= 0.03)
      )
    ) {
      foliageFalseWaterCooldownSec = 0;
      rawInWaterHoldSec = 4.0;
      return true;
    }
    if (s1 !== "in_vehicle" && hasWaterFracPre && waterFracValPre >= 0.22) {
      const isNewWfStep = !Number.isFinite(stepNumW) || stepNumW !== waterFracLastStep;
      if (isNewWfStep) {
        if (Number.isFinite(stepNumW)) waterFracLastStep = stepNumW;
        waterFracHoldSec += safeDt(obs);
      }
      if (alreadyInSwim || (waterFracHoldSec + 1e-6) >= 1.5) {
        foliageFalseWaterCooldownSec = 0;
        rawInWaterHoldSec = 4.0;
        return true;
      }
    } else {
      waterFracHoldSec = 0;
    }
    // Pit Stop 52 (#694 Epoch 52 c06 sinking Ferrari with active GPS):
    // Genuine `潛水 R1` CV match (`>= 0.72` while NOT `s1 === "in_vehicle"`) ALWAYS overrides stale GPS on a submerged car!
    // FSM v225l (#2375 P0 #2 — E296 c05 dry-land sky-stare `in_water` veto):
    // When explicit SemSeg proves ZERO water pixels (`waterFrac < 0.02`) AND `minimapGeo` proves dry city land
    // (`landConf >= 0.35 && wA/wL/wR < 0.08`) with no explicit swim OCR, veto dry-land sky-stare `in_water`!
    const divePromptSc = ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0;
    if (!alreadyInSwim && (isDryPoliceBlueFlashWaterVeto(obs, ctx, { divePromptSc: divePromptSc }) || isWantedFlashAllWaterDryTarmacVeto(obs, ctx, { divePromptSc: divePromptSc }))) {
      rawInWaterHoldSec = 0;
      return false;
    }
    if (!alreadyInSwim && hasWaterFracPre && waterFracValPre < 0.02 && isDryLandMinimapVeto(obs) && divePromptSc < 0.85) {
      rawInWaterHoldSec = 0;
      return false;
    }
    if (s1 !== "in_vehicle" && divePromptSc >= 0.72) {
      foliageFalseWaterCooldownSec = 0;
      rawInWaterHoldSec = 4.0;
      return true;
    }
    // Epoch 14+15 Mid-Run Hotfix: Native 60Hz Swift Mint-Cyan GPS (`minimapGpsConf >= 0.45`, 0% water/pool FP!)
    // OR our own car filling lower-center (`vehFrac >= 0.14 && lowerCenterVehFrac >= 0.35`) PROVES we are seated
    // inside a vehicle -> NEVER let palm-frond `s1="in_water"` OR bottom-right car HUD prompts trigger `swim_to_shore_sf`!
    if ((Number(obs.minimapGpsConf) || 0) >= 0.45) return false;
    if (s1 !== "in_water" && Number(obs.vehFrac) >= 0.14 && Number(obs.lowerCenterVehFrac) >= 0.35) return false;
    // Pit Stop 75 (#808): Dry-Land `minimapGeo` Veto against false green-tree/canopy `s1="in_water"`!
    if (isDryLandMinimapVeto(obs) && divePromptSc < 0.78) {
      rawInWaterHoldSec = 0;
      return false;
    }
    if (divePromptSc >= SWIM_DIVE_R1_DARK_SIG.matchThreshold) {
      foliageFalseWaterCooldownSec = 0;
      rawInWaterHoldSec = 4.0;
      return true;
    }
    // Pit Stop 40 (#640 c06_60s.jpg dark-palm-bush false `s1="in_water"`):
    // During the 15s cooldown after aborting a zero-`潛水 R1` palm-bush false swim, ignore raw `s1="in_water"`!
    if (foliageFalseWaterCooldownSec > 0) {
      rawInWaterHoldSec = 0;
      return false;
    }
    const drivingOnVisibleAsphalt = s1 === "in_vehicle" && Number(obs.roadFrac) >= 0.20;
    const hasWaterFracW = Boolean(obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)));
    const zeroWaterNonSwimVeto = Boolean(!alreadyInSwim && hasWaterFracW && Number(obs.waterFrac) < 0.02 && s1 !== "in_water");
    if (zeroWaterNonSwimVeto) {
      rawInWaterHoldSec = 0;
      return false;
    }
    const rawWaterFrame = (s1 === "in_water") || (!drivingOnVisibleAsphalt && hasActiveState(obs, "is_in_water"));
    if (!rawWaterFrame) {
      if (!alreadyInSwim) rawInWaterHoldSec = 0;
      return false;
    }
    if (alreadyInSwim) return true;
    // Pit Stop 41 (#644 Fix B — c01_20s.jpg reflective green skyscraper glass & palm-bush false `s1="in_water"`):
    // Without genuine `潛水 R1` CV match, require BOTH:
    //   1) ZERO visible street asphalt (`maxRoad9 < 0.03`), AND
    //   2) In live CV environments (`ctx.cv.match` active), continuous `s1 === "in_water"` for >= 4.0s!
    let maxRoad9W = 0.0;
    if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
      let nonDefaultRoad9 = false;
      for (let ri = 0; ri < 9; ri++) {
        const rv = Number(obs.corridorRoad9[ri]);
        if (Number.isFinite(rv) && Math.abs(rv - 0.50) > 1e-6) nonDefaultRoad9 = true;
      }
      if (nonDefaultRoad9) {
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(obs.corridorRoad9[ri]);
          if (Number.isFinite(rv) && rv > maxRoad9W) maxRoad9W = rv;
        }
      }
    }
    if (Number.isFinite(Number(obs.roadFrac)) && Number(obs.roadFrac) > maxRoad9W) {
      maxRoad9W = Number(obs.roadFrac);
    }
    if (maxRoad9W >= 0.03) {
      rawInWaterHoldSec = 0;
      return false;
    }
    const hasLiveCvW = Boolean(ctx && ctx.cv && typeof ctx.cv.match === "function");
    if (hasLiveCvW) {
      const isNewRawWaterStep = !Number.isFinite(stepNumW) || stepNumW !== rawInWaterLastStep;
      if (isNewRawWaterStep) {
        if (Number.isFinite(stepNumW)) rawInWaterLastStep = stepNumW;
        rawInWaterHoldSec += safeDt(obs);
      }
      return (rawInWaterHoldSec + 1e-6) >= 4.0;
    }
    return true;
  }

  function detectSurvivalInterrupt(obs, ctx) {
    if (!obs || typeof obs !== "object") return null;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 === "menu" || s1 === "map") return null;
    if (isInWaterNow(obs, ctx)) return "swim_to_shore_sf";
    if (isWantedNow(obs, ctx)) return "evade_police_sf";
    return null;
  }

  function extractDepth9(obs, uL, uC, uR) {
    const D = new Array(9);
    const hasDepth9 = Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length === 9;
    for (let i = 0; i < 9; i++) {
      if (hasDepth9 && Number.isFinite(Number(obs.corridorDepth9[i]))) {
        D[i] = clamp(Number(obs.corridorDepth9[i]), 0.0, 1.0);
      } else {
        const xi = CORRIDOR_X[i];
        const t = xi <= 0.0 ? (xi + 0.88) / 0.88 : xi / 0.88;
        D[i] = xi <= 0.0
          ? clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0)
          : clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
      }
    }
    return D;
  }

  function extractRoad9(obs) {
    const R = new Array(9);
    const hasRoad9 = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    const roadCx = Number.isFinite(Number(obs && obs.roadCenterX)) ? clamp(Number(obs.roadCenterX), -1.0, 1.0) : 0.0;
    const roadFracVal = Number(obs && obs.roadFrac);
    const hasExplicitRoad = hasRoad9 || Math.abs(roadCx) > 1e-6 || (Number.isFinite(roadFracVal) && roadFracVal > 1e-6);
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0) ? clamp(roadFracVal * 2.0, 0.25, 1.0) : 0.0;
    for (let i = 0; i < 9; i++) {
      if (hasRoad9 && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else if (hasExplicitRoad) {
        const dx = CORRIDOR_X[i] - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      } else {
        R[i] = 0.0;
      }
    }
    return { R: R, hasRoad9: hasRoad9 };
  }

  function pickDeepestEscapeBin(D, R, minClearance, preferRoad, obs, vfd) {
    // Pit Stop 48 (#678 Fix B — c06_60s.jpg curb palm trunk during evade_police_drive):
    // Apply Stage-2 Swift `poleProx9`/`carPoleProx9` (>= 0.65) + `pillarCenterProx`/`carPillarCenterProx` (>= 0.68) 3-bin car-width pole repulsion!
    const poleRisk = new Array(9).fill(0.0);
    const poleArr = (vfd && vfd.useRotatedDepth) ? vfd.pole9 : (obs ? obs.poleProx9 : null);
    const binVis = (vfd && vfd.useRotatedDepth) ? vfd.binVisible9 : null;
    const pilCenter = (vfd && vfd.useRotatedDepth) ? vfd.pillarCenterProx : (Number(obs && obs.pillarCenterProx) || 0.0);
    const hasPoleProx9 = Boolean(Array.isArray(poleArr) && poleArr.length === 9);
    for (let i = 0; i < 9; i++) {
      if (binVis && binVis[i] === false) continue;
      if (hasPoleProx9 && Number.isFinite(Number(poleArr[i])) && Number(poleArr[i]) >= 0.65) {
        poleRisk[i] = clamp((Number(poleArr[i]) - 0.55) / 0.35, 0.65, 1.0);
      }
    }
    if (pilCenter >= 0.68) {
      poleRisk[4] = Math.max(poleRisk[4], clamp((pilCenter - 0.55) / 0.35, 0.70, 1.0));
    }
    const polePenaltyMult = new Array(9).fill(1.0);
    let hasPolePenalty = false;
    for (let i = 0; i < 9; i++) {
      if (poleRisk[i] >= 0.65) {
        hasPolePenalty = true;
        polePenaltyMult[i] = Math.min(polePenaltyMult[i], Math.max(0.05, 1.0 - 0.88 * poleRisk[i]));
        const nbrMult = Math.max(0.32, 1.0 - 0.55 * poleRisk[i]);
        if (i > 0) polePenaltyMult[i - 1] = Math.min(polePenaltyMult[i - 1], nbrMult);
        if (i < 8) polePenaltyMult[i + 1] = Math.min(polePenaltyMult[i + 1], nbrMult);
      }
    }

    // Pit Stop 146 (#1052 v126-pit146 E145 c03 building arcade pillar & sidewalk evasion discipline):
    const DInfl = new Array(9);
    for (let i = 0; i < 9; i++) {
      let di = D[i];
      if (i > 0 && (!binVis || binVis[i - 1] !== false) && D[i - 1] < 0.45) di = Math.min(di, D[i - 1] + 0.12);
      if (i < 8 && (!binVis || binVis[i + 1] !== false) && D[i + 1] < 0.45) di = Math.min(di, D[i + 1] + 0.12);
      DInfl[i] = di;
    }
    let maxREsc = 0.0;
    for (let i = 0; i < 9; i++) {
      if (binVis && binVis[i] === false) continue;
      if (R[i] > maxREsc) maxREsc = R[i];
    }
    const centerRoadEsc = (R[3] + R[4] + R[5]) / 3.0;
    const offAsphaltReturnEsc = Boolean(preferRoad && maxREsc >= 0.30 && R[4] < 0.15 && centerRoadEsc < 0.22);

    const scores = new Array(9).fill(0.0);
    let bestIdx = 4;
    let bestScore = -1.0;
    let fallbackIdx = 4;
    let fallbackDepth = -1.0;
    for (let i = 0; i < 9; i++) {
      if (binVis && binVis[i] === false) continue;
      const effFallback = DInfl[i] * polePenaltyMult[i];
      if (effFallback > fallbackDepth) {
        fallbackDepth = effFallback;
        fallbackIdx = i;
      }
      const dEff = DInfl[i] < minClearance ? 0.0 : DInfl[i];
      if (dEff <= 0.0) continue;
      const xi = CORRIDOR_X[i];
      const centerBias = Math.max(0.0, 1.0 - 0.22 * Math.abs(xi));
      const baseSc = offAsphaltReturnEsc
        ? dEff * (0.78 * R[i] + 0.16 * dEff + 0.06 * centerBias)
        : (preferRoad
          ? dEff * (0.52 * R[i] + 0.36 * dEff + 0.12 * centerBias)
          : dEff * (0.65 * dEff + 0.20 * R[i] + 0.15 * centerBias));
      const sc = baseSc * polePenaltyMult[i];
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }
    if (bestScore <= 0.0) {
      return { idx: fallbackIdx, xStar: CORRIDOR_X[fallbackIdx], depth: DInfl[fallbackIdx], open: false };
    }
    const useScoreWeights = hasPolePenalty || offAsphaltReturnEsc;
    const wCenter = useScoreWeights ? scores[bestIdx] : DInfl[bestIdx];
    let wSum = wCenter;
    let xSum = CORRIDOR_X[bestIdx] * wCenter;
    if (bestIdx > 0 && DInfl[bestIdx - 1] >= minClearance && (!hasPolePenalty || polePenaltyMult[bestIdx - 1] > 0.30)) {
      const wL = (useScoreWeights ? scores[bestIdx - 1] : DInfl[bestIdx - 1]) * 0.45;
      wSum += wL;
      xSum += CORRIDOR_X[bestIdx - 1] * wL;
    }
    if (bestIdx < 8 && DInfl[bestIdx + 1] >= minClearance && (!hasPolePenalty || polePenaltyMult[bestIdx + 1] > 0.30)) {
      const wR = (useScoreWeights ? scores[bestIdx + 1] : DInfl[bestIdx + 1]) * 0.45;
      wSum += wR;
      xSum += CORRIDOR_X[bestIdx + 1] * wR;
    }
    return {
      idx: bestIdx,
      xStar: wSum > 1e-6 ? (xSum / wSum) : CORRIDOR_X[bestIdx],
      depth: DInfl[bestIdx],
      open: true,
    };
  }

  /**
   * High-priority Police Evasion SF (`evade_police_sf`).
   * - In vehicle (`stage: "driving"`): High-throttle open-corridor escape (NEVER stops near roadblocks/sirens
   *   so cops cannot pull the driver out for Busted!). Executes decisive swerve around front roadblocks
   *   and rapid 1.1s J-turn reverse only when physically pinned (`motion < 0.35` for >= 1.0s).
   * - On foot (`stage: "on_foot"`): Full sprint (`ly: -1.0` + rhythmic `cross` tap) along deepest corridor
   *   to break police line-of-sight with zero camera spin (`rx` clamped `[-0.45, 0.45]`).
   */
  function* evade_police_sf(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();
    const C = core();
    const defaults = {
      maxDurationSec: 18.0,
      clearHoldSec: 4.0,
      escapeCruiseR2: 0.92,
      minEscapeR2: 0.48,
      steerGain: 0.95,
      maxSteer: 0.88,
      minBinClearance: 0.30,
      pinnedMotionMax: 1.15,
      pinnedTriggerSec: 1.0,
      pinnedReverseSec: 1.6,
      pinnedCooldownSec: 0.9,
      sprintPulsePeriodSec: 0.30,
    };

    const p0 = getLiveParams("evade_police_sf", defaults, c);
    const maxDurationSec = clamp(p0.maxDurationSec, 1.0, 25.0);

    let elapsed = 0;
    let clearSec = 0;
    let pinnedSec = 0;
    let evadeBurnoutPinSec = 0;
    let evadeMoveGraceSec = 0;
    // v140-pit165 (#1138 E165 c06 f=2367..2491): Never sit paralyzed at `r2=0, l2=0` when a police cruiser/car blocks
    // our nose (`69/125` zero-pedal frames right before Busted!) — immediately fire `pos:evade_police_rev` in 0.65s!
    let evadeZeroPedalPinSec = 0;
    const evadeCbfState = { parallaxDwellSec: 0.0, emaParFrontMinM: 32.0, stallRevSec: 0.0 };
    let evadeFlashWedgedSec = 0;
    let evadeWedgedMoveSec = 0;
    let evadeWedgedFails = 0;
    let evadeMmWedgedSec = 0;
    let evadeMmTotalStallSec = 0;
    let evadeMmMoveSec = 0;
    let evadeMmCycles = 0;
    let evadeBoxInRamSign = 1;
    // FSM v233h P0 #1 (#3277 E372 c06 `pos:abandon_stubborn_car_exit` Under Police Chase -> `落網` BUSTED Cure):
    // When Metal `dynamicTruth` explicitly proves Jason is seated inside an UPRIGHT, RUNNING car during an active
    // police chase (`physSeatedInCar === true && physEngineActive === true && !physFlipped && |pitch| < 28° && |roll| < 60°`),
    // NEVER press `triangle` (`pos:abandon_stubborn_car_exit`) into arresting officers! Preserve legacy pre-`dynamicTruth`
    // tests AND preserve genuine flipped/dead-engine bailouts!
    function isUprightRunningWantedCarEvade(obsEv) {
      if (!obsEv || typeof obsEv !== "object") return false;
      const dtEv = (obsEv.dynamicTruth && typeof obsEv.dynamicTruth === "object") ? obsEv.dynamicTruth : null;
      if (!dtEv) return false;
      if (dtEv.physFlipped === true || obsEv.vehicleFlipped === true) return false;
      const rollEv = Number(obsEv.rollDeg);
      if (Number.isFinite(rollEv) && Math.abs(rollEv) >= 60.0) return false;
      const pitchEv = Number.isFinite(Number(dtEv.physPitchDeg))
        ? Number(dtEv.physPitchDeg)
        : Number(obsEv.pitchDeg);
      if (Number.isFinite(pitchEv) && Math.abs(pitchEv) >= 28.0) return false;
      return Boolean(dtEv.physSeatedInCar === true && dtEv.physEngineActive === true);
    }
    function buildBoxInRamEscapeAction(obsEv, dtEv) {
      evadeBoxInRamSign = -evadeBoxInRamSign;
      const ramSign = evadeBoxInRamSign;
      const bevRam = readObsBevEv(obsEv);
      let maxRevRam = 4.0;
      if (bevRam && Array.isArray(bevRam.revArcClearM) && bevRam.revArcClearM.length >= 3) {
        maxRevRam = 0.0;
        for (let ri = 0; ri < bevRam.revArcClearM.length; ri++) {
          const rv = Number(bevRam.revArcClearM[ri]);
          if (Number.isFinite(rv) && rv > maxRevRam) maxRevRam = rv;
        }
      } else if (bevRam && Number.isFinite(Number(bevRam.bestRevClearM))) {
        maxRevRam = Number(bevRam.bestRevClearM);
      }
      const safeRevL2Ram = computeSafeEvadeRevL2(obsEv, 0.92);
      const canRevRam = Boolean(!evadeRevBudgetExhausted(bevRam) && maxRevRam >= 1.5 && safeRevL2Ram > 0.05);
      evadeMmWedgedSec = 0;
      evadeMmTotalStallSec = 0;
      evadeMmCycles = 0;
      evadeFlashWedgedSec = 0;
      evadeWedgedFails = 0;
      pinnedSec = 0;
      evadeBurnoutPinSec = 0;
      evadeZeroPedalPinSec = 0;
      hcEv.zeroFlowSec = 0;
      hcEv.failedUnstucks = 0;
      evBlueRev.count = 0;
      if (canRevRam) {
        reverseCount++;
        reverseSteer = ramSign * 0.92;
        reverseL2Mag = safeRevL2Ram;
        reverseLeftSec = Math.max(0, 2.0 - dtEv);
        evadePrevWasBrake = true;
        if (bevRam && bevRam.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
          evadeRearPeekLeftSec = Math.max(0, 0.45 - dtEv);
          if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
          advanceEvadeRevWindow(dtEv, 0);
          return { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
        }
        advanceEvadeRevWindow(dtEv, reverseL2Mag > 0.05 ? dtEv : 0);
        return { lx: reverseSteer, ly: 0, rx: 0, ry: 0, r2: 0, l2: reverseL2Mag, buttons: [], stage: "driving", tag: "pos:evade_police_rev" };
      }
      evadeMmSurgeSteer = ramSign * 0.95;
      evadeMmSurgeLeftSec = Math.max(0, 1.6 - dtEv);
      evadePrevWasBrake = false;
      let ramLx = evadeMmSurgeSteer;
      let ramR2 = 0.85;
      let ramL2 = 0;
      let ramTag = "pos:evade_police_surge_fwd";
      const optHRam = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
      if (bevRam && optHRam && typeof optHRam.computeFinalBevSafetyCBF === "function") {
        const cbfR = optHRam.computeFinalBevSafetyCBF({
          bev: bevRam, state: evadeCbfState, dt: dtEv,
          hasEgoField: obsEv.egoSpeed !== undefined && obsEv.egoSpeed !== null && Number.isFinite(Number(obsEv.egoSpeed)),
          egoSpeed: Number(obsEv.egoSpeed) || 0,
          actLx: ramLx, actR2: ramR2, actL2: 0,
          canBrakeFwd: false, fwdBrakeCooldownSec: evadeFwdBrakeCooldownSec, isExempt: false,
        });
        if (cbfR.applied) {
          ramLx = cbfR.lx; ramR2 = cbfR.r2; ramL2 = cbfR.l2;
          if (cbfR.r2Cut || cbfR.braked) ramTag = "pos:" + (cbfR.tag || "bev_cbf_r2_cut");
        }
        if (bevRam.cmdArcBlocked === true && Number.isFinite(Number(bevRam.cmdArcClearM)) && Number(bevRam.cmdArcClearM) < 2.25) {
          ramR2 = 0;
          if (ramTag === "pos:evade_police_surge_fwd") ramTag = "pos:bev_cbf_r2_cut";
        }
        if (ramL2 > 0.05) ramR2 = 0;
        else if (ramR2 > 0.05) ramL2 = 0;
      }
      return { lx: ramLx, ly: 0, rx: 0, ry: 0, r2: ramR2, l2: ramL2, buttons: [], stage: "driving", tag: ramTag };
    }
    let evadeBoatMinimapGeoSec = 0;
    let evadeZeroLandConfRecentSec = 0;
    // v146-pit173 (#1187 E173 c08->c09 41s High-Centered Planter Curb Trap -> 死亡):
    // Shared cross-call high-centered state across `opt_a_toggle_shield <-> evade_police_sf` on the SAME vehicle.
    // Fresh standalone calls / fresh cars (`!c.preserveHighCenteredState`) always start clean at `{0, 0, 0}`!
    if (!c.preserveHighCenteredState || !globalThis.__FSM_HIGH_CENTERED_STATE__ || typeof globalThis.__FSM_HIGH_CENTERED_STATE__ !== "object") {
      globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
    }
    const hcEv = globalThis.__FSM_HIGH_CENTERED_STATE__;
    hcEv.evadeInterrupted = true;
    // v199 P1 (#1692/#1693 E230 c16@4406..4427 -> c18_incident_busted `-93s`!):
    // Separate cross-slice counter (keeps `__FSM_HIGH_CENTERED_STATE__` exact 4-key Pit Stop 180 shape!)
    // tracking escalated `2.8s` opposite-lock reverse breakout cycles under live blue police flash.
    if (!c.preserveHighCenteredState || !globalThis.__FSM_EVADE_BLUE_REV_STATE__ || typeof globalThis.__FSM_EVADE_BLUE_REV_STATE__ !== "object") {
      globalThis.__FSM_EVADE_BLUE_REV_STATE__ = { count: 0, lastSign: 1 };
    }
    const evBlueRev = globalThis.__FSM_EVADE_BLUE_REV_STATE__;
    function syncEvadeBluePoliceFlashLatch(obsEv, dtEv) {
      const oEv = obsEv || {};
      const s1Ev = String(oEv.s1 || oEv.s1State || "");
      const mgEv = (oEv.minimapGeo && typeof oEv.minimapGeo === "object") ? oEv.minimapGeo : null;
      const wA = mgEv ? (Number(mgEv.waterAhead) || 0) : 0;
      const wL = mgEv ? (Number(mgEv.waterLeft) || 0) : 0;
      const wR = mgEv ? (Number(mgEv.waterRight) || 0) : 0;
      const wfEv = Number(oEv.waterFrac) || 0;
      const liveBlueEv = Boolean(
        s1Ev !== "in_water" &&
        s1Ev !== "loading" &&
        s1Ev !== "cutscene" &&
        s1Ev !== "menu" &&
        s1Ev !== "map" &&
        wA >= 0.90 &&
        (wL >= 0.70 || wR >= 0.70) &&
        wfEv < 0.08
      );
      const stepEv = (ctx && ctx.stepCount !== undefined && ctx.stepCount !== null && Number.isFinite(Number(ctx.stepCount)))
        ? Number(ctx.stepCount)
        : ((typeof __stepCount === "number" && Number.isFinite(__stepCount)) ? __stepCount : NaN);
      const tSecEv = (oEv.tSec !== undefined && oEv.tSec !== null && Number.isFinite(Number(oEv.tSec))) ? Number(oEv.tSec) : NaN;
      const lastStepEv = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_STEP__)) ? Number(globalThis.__INVEH_POLICE_LAST_STEP__) : -1;
      const lastTSecEv = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_TSEC__)) ? Number(globalThis.__INVEH_POLICE_LAST_TSEC__) : -1;
      if (s1Ev === "loading" || s1Ev === "cutscene" || s1Ev === "menu" || s1Ev === "map") {
        evadeCbfState.parallaxDwellSec = 0.0;
        evadeCbfState.emaParFrontMinM = 32.0;
        evadeCbfState.stallRevSec = 0.0;
        if (MPC_EV && typeof MPC_EV.resetMpcState === "function" && evadeMpcState) {
          MPC_EV.resetMpcState(evadeMpcState);
        }
        evadeRearPeekLeftSec = 0;
        evadeRearPeekDone = false;
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
        globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = 0;
        if (Number.isFinite(stepEv)) globalThis.__INVEH_POLICE_LAST_STEP__ = stepEv;
        if (Number.isFinite(tSecEv)) globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecEv;
        return { liveBlueNow: false, blueFlashActive: false };
      }
      const isNewStepEv = !Number.isFinite(stepEv) || stepEv !== lastStepEv;
      if (isNewStepEv) {
        let decEv = dtEv;
        if (Number.isFinite(stepEv)) {
          if (lastStepEv >= 0 && stepEv > lastStepEv) {
            decEv = Math.min(stepEv - lastStepEv, 10000) * dtEv;
          }
          globalThis.__INVEH_POLICE_LAST_STEP__ = stepEv;
        }
        if (Number.isFinite(tSecEv)) {
          if (lastTSecEv >= 0 && tSecEv > lastTSecEv) {
            decEv = Math.max(decEv, Math.min(tSecEv - lastTSecEv, 60.0));
          }
          globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecEv;
        }
        const prevB = Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0;
        const prevV = Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0;
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = Math.max(0, prevB - decEv);
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = Math.max(0, prevV - decEv);
      }
      if (liveBlueEv) {
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 6.0;
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 6.0;
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
      }
      return {
        liveBlueNow: liveBlueEv,
        blueFlashActive: Boolean(liveBlueEv || (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0),
      };
    }
    let hcFastRollEvSec = 0;
    let evadeActiveMovingTagSec = 0;
    let evadeActiveTagPhase = 0;
    let evadeMmSurgeLeftSec = 0;
    let evadeMmSurgeSteer = 0;
    let evadePrevWasBrake = false;
    let evadeFwdBrakePulseSec = 0;
    let evadeFwdBrakeCooldownSec = 0;
    let reverseLeftSec = 0;
    // FSM v225k (#2368 P0 #2 — E295 c03) + FSM v230b (#2407 P1 #2): Share `obs.tSec`-synced 15.0s cumulative
    // reverse sliding-window budget via `bev_safety_cbf.js` (`globalThis.__FSM_REV_WIN_STATE__`) across
    // `evade_police_sf` and `v230_driving_supervisor` so combined reverse stays strictly `<= 3.90s` (`<= 4.30s` live)
    // AND pause/map/on-foot wall-clock gaps cleanly expire old reverse bursts!
    if (!globalThis.__FSM_REV_WIN_STATE__ || typeof globalThis.__FSM_REV_WIN_STATE__ !== "object") {
      globalThis.__FSM_REV_WIN_STATE__ = { clockSec: 0, events: [], cumSec: 0, lastObsTSec: null, lastStepDt: 0.05 };
    }
    const evadeRevWinGlobal = globalThis.__FSM_REV_WIN_STATE__;
    if (!Array.isArray(evadeRevWinGlobal.events)) evadeRevWinGlobal.events = [];
    if (!Number.isFinite(Number(evadeRevWinGlobal.clockSec))) evadeRevWinGlobal.clockSec = 0;
    function getEvadeRevWinCumSec() {
      const cbfEv = globalThis.__FSM_BEV_CBF__;
      const st = (cbfEv && typeof cbfEv.getSharedRevWindowState === "function")
        ? cbfEv.getSharedRevWindowState()
        : evadeRevWinGlobal;
      const curTSec = (ctx && ctx.obs && ctx.obs.tSec !== undefined && ctx.obs.tSec !== null && Number.isFinite(Number(ctx.obs.tSec)))
        ? Number(ctx.obs.tSec)
        : null;
      if (cbfEv && typeof cbfEv.pruneSharedRevWindow === "function" && curTSec !== null && st.lastObsTSec !== null && Number.isFinite(Number(st.lastObsTSec))) {
        const gap = curTSec - Number(st.lastObsTSec);
        if (gap > 0.50 || gap < -0.50) {
          cbfEv.pruneSharedRevWindow(0.0, curTSec);
        }
      }
      const cutoff = (Number(st.clockSec) || 0) - 15.0;
      while (st.events.length > 0 && st.events[0].t < cutoff) {
        st.events.shift();
      }
      let s = 0;
      for (let i = 0; i < st.events.length; i++) s += Number(st.events[i].dt) || 0;
      st.cumSec = s;
      return s;
    }
    function advanceEvadeRevWindow(dtStep, addRevDt) {
      const cbfEv = globalThis.__FSM_BEV_CBF__;
      const curTSec = (ctx && ctx.obs && ctx.obs.tSec !== undefined && ctx.obs.tSec !== null && Number.isFinite(Number(ctx.obs.tSec)))
        ? Number(ctx.obs.tSec)
        : undefined;
      if (cbfEv && typeof cbfEv.pruneSharedRevWindow === "function") {
        const st = cbfEv.pruneSharedRevWindow(dtStep, curTSec);
        if (addRevDt > 0 && typeof cbfEv.recordSharedRevTick === "function") {
          return cbfEv.recordSharedRevTick(addRevDt);
        }
        if (addRevDt <= 0 && typeof cbfEv.recordSharedNonRevTick === "function") {
          cbfEv.recordSharedNonRevTick(dtStep);
        }
        return Number(st.cumSec) || 0;
      }
      evadeRevWinGlobal.clockSec += dtStep;
      if (addRevDt > 0) {
        evadeRevWinGlobal.events.push({ t: evadeRevWinGlobal.clockSec, dt: addRevDt });
      }
      return getEvadeRevWinCumSec();
    }
    function evadeRevBudgetExhausted(bevObj) {
      if (!bevObj || bevObj.bev3dVoxelActive !== true) return false;
      const cbfEvLim = globalThis.__FSM_BEV_CBF__;
      const limEv = (cbfEvLim && Number.isFinite(Number(cbfEvLim.SHARED_REV_15S_LIMIT_SEC)))
        ? Number(cbfEvLim.SHARED_REV_15S_LIMIT_SEC)
        : 3.80;
      const burstCapEv = (cbfEvLim && Number.isFinite(Number(cbfEvLim.SHARED_REV_BURST_CAP_SEC)))
        ? Number(cbfEvLim.SHARED_REV_BURST_CAP_SEC)
        : 2.25;
      const stEv = (cbfEvLim && typeof cbfEvLim.getSharedRevWindowState === "function")
        ? cbfEvLim.getSharedRevWindowState()
        : evadeRevWinGlobal;
      const cumNow = getEvadeRevWinCumSec();
      return Boolean(
        (cumNow + 1e-6) >= limEv ||
        (Number(stEv && stEv.burstCooldownSec) || 0) > 1e-6 ||
        ((Number(stEv && stEv.burstSec) || 0) + 1e-6) >= burstCapEv
      );
    }
    function gateEvadeSharedRev(dtStep, bevObj, wantRev) {
      const cbfEv = globalThis.__FSM_BEV_CBF__;
      const curTSec = (ctx && ctx.obs && ctx.obs.tSec !== undefined && ctx.obs.tSec !== null && Number.isFinite(Number(ctx.obs.tSec)))
        ? Number(ctx.obs.tSec)
        : undefined;
      if (bevObj && bevObj.bev3dVoxelActive === true && cbfEv && typeof cbfEv.enforceSharedRevCap === "function") {
        return cbfEv.enforceSharedRevCap(dtStep, curTSec, Boolean(wantRev));
      }
      advanceEvadeRevWindow(dtStep, wantRev ? dtStep : 0);
      return { allowed: true, cut: false, reason: null };
    }
    let evadeConfirmedSeatedDrive = Boolean(c.causalVehicleLatch);
    let evadeRawInVehStreakSec = 0;
    let evadeBoldJukeRevLeftSec = 0.0;
    let evadeBoldJukeFwdLeftSec = 0.0;
    let evadeBoldJukeDir = 1;
    let evadeBoldJukeCooldownSec = 0.0;
    let evadeBoldStallSec = 0.0;
    let evadeBoldFrontBoxSec = 0.0;
    let evadeBoldBoxAltPhase = 0;
    let evadeBoldPrevLx = 0.0;
    let evadeBoldRevElapsedSec = 0.0;
    let evadeBoldRevExtended = false;
    let evadeWantedAccumSec = 0.0;
    let evadeSustainedPursuitDyn = false;
    let evadeNoCarOnFootSec = 0.0;
    let reverseL2Mag = 0.95;
    let reverseCooldownSec = 0;
    let reverseSteer = -0.80;
    let reverseCount = 0;
    const MPC_EV = globalThis.__FSM_LATTICE_MPC__;
    const evadeMpcState = (MPC_EV && typeof MPC_EV.createMpcState === "function") ? MPC_EV.createMpcState() : null;
    let evadeRearPeekLeftSec = 0;
    let evadeRearPeekDone = false;
    function readObsBevEv(oEv) {
      if (!oEv || typeof oEv !== "object") return null;
      if (oEv.bev && typeof oEv.bev === "object") return oEv.bev;
      if (oEv.bev25cm && typeof oEv.bev25cm === "object") return oEv.bev25cm;
      return null;
    }
    function canEmitEvadeR3RearPeek() {
      const optH = globalThis.__FSM_OPT_A_HELPERS__;
      if (optH && typeof optH.canEmitR3RearPeek === "function") return Boolean(optH.canEmitR3RearPeek(c));
      const ov = globalThis.__FSM_OVERRIDES__;
      const drvM = ov && ov.stageMasks && ov.stageMasks.driving;
      return Boolean(drvM && Array.isArray(drvM.allowButtons) && drvM.allowButtons.indexOf("r3") >= 0);
    }
    function computeSafeEvadeRevL2(oEv, requestedL2) {
      const bevNowR = readObsBevEv(oEv);
      if (bevNowR && bevNowR.bev3dVoxelActive === true) {
        const optH = globalThis.__FSM_OPT_A_HELPERS__;
        if (optH && typeof optH.computeControlledReverseL2 === "function") {
          return Number(Math.min(0.44, optH.computeControlledReverseL2(oEv, bevNowR, Math.min(0.42, requestedL2))).toFixed(4));
        }
        return Number(Math.min(0.42, requestedL2).toFixed(4));
      }
      return requestedL2;
    }
    let sprintClock = 0;
    let evadeDeadEngineSec = 0;
    let evadeBevNoseWedgeSec = 0;
    let evadeHoodAnchor = null;
    let evadeIgnitionCooldownSec = 0;
    let evadeIgnitionsTried = 0;
    let everInVehicle = Boolean(c.causalVehicleLatch || c.assumeInVehicle);
    // v137-pit162 (#1125/#1127 E162 c03/c04 river-plunge overturned dark car under 1★ wanted):
    // Track whether this chase started in a vehicle + dead-frozen timers for BOTH driving and misclassified on-foot
    // sprint inside an overturned dark car so we immediately bail via K6-clean △ (`pos:overturned_car_tri_exit`)!
    let evadeEverWasInVehicle = Boolean(c.causalVehicleLatch || c.assumeInVehicle);
    let evadeOverturnedDeadSec = 0;
    let evadeSprintTrappedSec = 0;
    let evadeOverturnedTriCooldownSec = 0;
    let evadeOverturnedTriCount = 0;
    // Pit Stop 122 (#985 v115-pit122 E122 c05 `落網` passenger-seat chase escape!):
    let evadeHasMovedSinceEntry = Boolean(c.vehicleConfirmedDriven || c.hasMovedSinceEntry);
    let evadeMovedConfirmSec = 0;
    let evadePassengerStallSec = 0;
    let evadePassengerProbesUsed = 0;
    let evadePassengerCooldownSec = 0;
    let destInMinimapHoldSec = 0;
    const evadeSteerDynState = (C && typeof C.createSteeringDynamicsState === "function")
      ? C.createSteeringDynamicsState()
      : null;
    let nonVehicleSec = 0;
    let rawOnFootStreakSec = 0;
    let sinkingWaterSec = 0;
    let sprintCliffLatched = false;
    let sprintWaterEdgeMemSec = 0;
    let sprintWaterEdgeSafeSign = -1.0;
    let sirenBlueFlashSuppressSec = 0;
    let sprintZeroFlowSec = 0;
    let sprintAlcoveEscLeftSec = 0;
    let sprintAlcovePhase = "pivot";
    let sprintAlcovePivotSec = 0;
    let sprintAlcoveTurnSign = 1;
    let sprintAlcoveMoveSec = 0;
    let evadeGrapplePinSec = 0.0;
    let evadeGrappleCdSec = 0.0;
    let evadeOcrGrappleCdSec = 0.0;
    let evadeSkyZenithSec = 0.0;
    let evadeSkyRelevelCdSec = 0.0;
    let lastMode = "on_foot";
    let lastEvadeLoopElapsed = -1.0;
    let evadeNoYieldLoops = 0;
    // FSM v235b Fix #1a (#3472 E413 c05 `278m` 18s Timeout Suicide Cure):
    // When invoked from live driving (`continueWhileWantedOnDynTruth: true`), do NOT abort at `18.0s` while
    // `isWanted` is STILL active in an upright running GPU `dynamicTruth` car — keep evading smoothly up to
    // `120s` (with 12s moving-tag K5 alternation -> 0 K5 trips) until `!isWanted`, shop menu, or bailout!
    const hardPursuitMaxSec = (c.continueWhileWantedOnDynTruth === true) ? 120.0 : maxDurationSec;
    const bailoutElapsedCapSec = Math.max(maxDurationSec, hardPursuitMaxSec) + 2.0;
    let boldPursuitKeepAlive = false;

    while (elapsed < maxDurationSec || (boldPursuitKeepAlive && elapsed < hardPursuitMaxSec)) {
      const obs = ctx.obs || {};
      boldPursuitKeepAlive = false;
      const dt = stepDt(obs);
      if (elapsed === lastEvadeLoopElapsed) {
        evadeNoYieldLoops += 1;
        if (evadeNoYieldLoops >= 3) {
          evadeNoYieldLoops = 0;
          const s1EvG = String(obs.s1 || obs.s1State || "on_foot");
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [],
            stage: s1EvG === "in_vehicle" ? "driving" : (s1EvG === "menu" ? "sell_car_menu" : "on_foot"),
            tag: "pos:fsm_zero_yield_guard",
          };
          elapsed += stepDt(ctx.obs);
          lastEvadeLoopElapsed = elapsed;
          continue;
        }
      } else {
        evadeNoYieldLoops = 0;
        lastEvadeLoopElapsed = elapsed;
      }
      const p = getLiveParams("evade_police_sf", defaults, c);
      const s1 = String(obs.s1 || obs.s1State || "unknown");
      if (s1 === "in_water") sawInWaterState = true;

      // Higher-priority exits: menu, water (with sinking-car △ bailout -> swim_to_shore_sf), or busted
      if (s1 === "menu" || s1 === "map") {
        return {
          ok: true,
          reason: "state_changed:" + s1,
          mode: lastMode,
          escaped: false,
          reverseEscapes: reverseCount,
          elapsed: elapsed,
        };
      }
      // Pit Stop 52 (#694 Fix #1a — Epoch 52 c06 sinking Ferrari in 加泰蘭灣):
      // Detect real water immersion even when GPS is still active on a sinking car (`s1 === "in_water"` / `is_in_water`
      // with zero asphalt `maxRoad9 < 0.03` for >= 1.5s, OR `isInWaterNow(obs, ctx)`). If still seated in a vehicle,
      // execute a K6-clean △ bailout (`pos:sinking_car_bailout_tri`) BEFORE handing off to `swim_to_shore_sf`!
      const roadInfoPre = extractRoad9(obs);
      let maxRoadPre = Number(obs.roadFrac) || 0.0;
      if (roadInfoPre.hasRoad9) {
        let nonDefPre = false;
        for (let ri = 0; ri < 9; ri++) {
          if (Math.abs(Number(obs.corridorRoad9[ri]) - 0.50) > 1e-6) nonDefPre = true;
        }
        if (nonDefPre) {
          for (let ri = 0; ri < 9; ri++) {
            if (roadInfoPre.R[ri] > maxRoadPre) maxRoadPre = roadInfoPre.R[ri];
          }
        }
      }
      const rawWaterEv = (s1 === "in_water" || hasActiveState(obs, "is_in_water")) && maxRoadPre < 0.03;
      if (rawWaterEv) {
        sinkingWaterSec += dt;
      } else {
        sinkingWaterSec = 0;
      }
      const inWaterInterruptEv = isInWaterNow(obs, ctx) || (sinkingWaterSec >= 1.5);
      if (inWaterInterruptEv) {
        let bailedSinkingCar = false;
        // FSM v230g.1 (#2455 E304 c03 t=72.0s): NEVER emit `sinking_car_bailout_tri` (`triangle`) when ALREADY
        // `s1 === "on_foot"` AND explicit Stage-5.3 traffic proves `!egoCarVisible && cov < 0.20 && vehFrac < 0.08`!
        const hasVfSinkEv = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
        const explicitOnFootNoCarSink = Boolean(
          s1 === "on_foot" &&
          obs.traffic && typeof obs.traffic === "object" &&
          obs.traffic.egoCarVisible !== true &&
          (Number(obs.traffic.egoCarCoverage) || 0) < 0.20 &&
          (!hasVfSinkEv || Number(obs.vehFrac) < 0.08)
        );
        const seatedInSinkingVeh = !explicitOnFootNoCarSink && (
          s1 === "in_vehicle" ||
          (everInVehicle && nonVehicleSec < 2.5 && rawOnFootStreakSec < 2.0)
        );
        if (seatedInSinkingVeh) {
          bailedSinkingCar = true;
          let bt = 0;
          while (bt < 0.30 && elapsed < bailoutElapsedCapSec) {
            const bObs = ctx.obs || {};
            if (bObs.s1 === "menu" || bObs.s1 === "map") break;
            yield {
              lx: 0,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: ["triangle"],
              stage: "door_prompt_triangle",
              tag: "pos:sinking_car_bailout_tri",
            };
            const bdt = stepDt(ctx.obs);
            bt += bdt;
            elapsed += bdt;
          }
        }
        return {
          ok: true,
          reason: "interrupt_in_water",
          mode: lastMode,
          escaped: false,
          bailedSinkingCar: bailedSinkingCar,
          reverseEscapes: reverseCount,
          elapsed: elapsed,
        };
      }
      if (s1 === "busted" || hasActiveState(obs, "is_busted")) {
        return {
          ok: false,
          reason: "busted",
          mode: lastMode,
          escaped: false,
          reverseEscapes: reverseCount,
          elapsed: elapsed,
        };
      }

      const isKnockedDownEvNow = Boolean(
        s1 === "on_foot" && C && typeof C.detectKnockdownStandUpOcr === "function" && C.detectKnockdownStandUpOcr(obs)
      );
      const liveOnFootPoliceEvNow = Boolean(s1 === "on_foot" && isLiveOnFootPoliceSignalNow(obs, ctx));
      const evBlueSync = syncEvadeBluePoliceFlashLatch(obs, dt);
      const evadeBluePoliceActive = evBlueSync.blueFlashActive;
      const liveInVehBlueFlashEvNow = Boolean(
        (s1 === "in_vehicle" || everInVehicle) && evBlueSync.liveBlueNow
      );
      if (!isWantedNow(obs, ctx) && !isKnockedDownEvNow && !liveOnFootPoliceEvNow && !liveInVehBlueFlashEvNow) {
        clearSec += dt;
        if (clearSec >= p.clearHoldSec) {
          // v195b + v197 + v198 + v199 (#1671/#1679/#1687/#1693): Explicitly clear on-foot & in-vehicle police flash latches when pursuit genuinely clears!
          globalThis.__ONFOOT_WANTED_FLASH_SEC__ = 0;
          globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
          globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
          globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
          globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = 0;
          evBlueRev.count = 0;
          return {
            ok: true,
            reason: "wanted_cleared",
            mode: lastMode,
            escaped: true,
            inVehicle: everInVehicle && nonVehicleSec < 2.5,
            reverseEscapes: reverseCount,
            elapsed: elapsed,
          };
        }
      } else {
        clearSec = 0;
      }

      // Pit Stop 52 (#694) + Pit Stop 72 (#798 Epoch 72 c03) + FSM v230h.1 (#2484 P1 #4 E306 c04 car-roof vault cure!):
      // Require `evadeConfirmedSeatedDrive` AND `(obs.engineRunning === true || egoCarCoverage >= 0.38)` when
      // `s1 === "on_foot"` so vaulting/standing on parked car roofs (`eCov=0.28..0.33, engineRunning=false`) NEVER
      // latches `egoCarCrossModalEv` and NEVER emits `r2=0.22..0.52` while on foot!
      const bevSpdEvPre = readObsBevEv(obs);
      const bevEgoSpdEvPre = bevSpdEvPre ? (Number(bevSpdEvPre.egoSpeedMps) || 0) : 0;
      if (s1 === "in_vehicle") {
        evadeRawInVehStreakSec += dt;
        if (evadeRawInVehStreakSec >= 0.80 || obs.engineRunning === true || bevEgoSpdEvPre >= 1.5) {
          evadeConfirmedSeatedDrive = true;
        }
      } else {
        evadeRawInVehStreakSec = 0;
      }
      // FSM v230q (#2676 Red-Team P1 #3 — E317 EV1 `投降`) + FSM v232t (#3124 E354 c10 f=1968..2085 on-foot post-bailout
      // `evade_police_drive` cure!): When `s1 === "on_foot"` AND either (a) `投降` gunpoint prompt, (b) GPU `dynamicTruth`
      // proves unseated & engine off at non-highway speed (`physSeatedInCar===false && physEngineActive===false && spd<5.0`),
      // or (c) post-5d bailout lockout is active, IMMEDIATELY veto `egoCarCrossModalEv` & drop to `pos:evade_police_sprint`
      // (strictly preserving E72 c03 where `dynamicTruth` is absent & Gate #71 high-speed `23.7 m/s` `in_vehicle` glitch!).
      const surrenderPromptEv = Boolean(
        s1 === "on_foot" && detectSurrenderGunpointOcr(obs)
      );
      const dtEv = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      const dtPhysSpdEv = (dtEv && Number.isFinite(Number(dtEv.physSpeedMps))) ? Number(dtEv.physSpeedMps) : 0.0;
      const dtUnseatedOnFootEv = Boolean(
        s1 === "on_foot" &&
        dtEv &&
        dtEv.physSeatedInCar === false &&
        dtEv.physEngineActive === false &&
        dtPhysSpdEv < 5.0 &&
        obs.engineRunning !== true
      );
      const postBailoutLockoutEv = Boolean(
        s1 === "on_foot" &&
        globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ &&
        globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__.active === true
      );
      // FSM v235t (E436 c07 f=700..1080 11.5s Post-Dragout Stale `physSeatedInCar=true` On-Foot Paralysis Cure):
      // After an NPC yanks Jason out of the car, Swift's `physSeatedInCar` can stay falsely latched `true` from camera
      // spin (`spd=11..20 m/s`) while ALL independent channels prove on-foot with no vehicle (`s1==="on_foot"`, `gps<0.35`,
      // `traffic.egoCarVisible===false`, `egoCarCoverage<0.12`). After >=1.50s continuous proof, break `dtSeatedRunningEv`
      // so Jason immediately sprints away (`pos:evade_police_sprint`) instead of standing paralyzed for 11.5s getting beaten!
      const noCarOnFootFrameEv = Boolean(
        s1 === "on_foot" &&
        (Number(obs.minimapGpsConf) || 0) < 0.35 &&
        (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) < 0.08) &&
        obs.traffic && typeof obs.traffic === "object" &&
        obs.traffic.egoCarVisible === false &&
        (Number(obs.traffic.egoCarCoverage) || 0) < 0.12
      );
      if (noCarOnFootFrameEv) {
        evadeNoCarOnFootSec += dt;
      } else if (
        s1 === "in_vehicle" ||
        (Number(obs.minimapGpsConf) || 0) >= 0.35 ||
        (obs.vehFrac !== undefined && obs.vehFrac !== null && Number(obs.vehFrac) >= 0.12) ||
        (obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.25)
      ) {
        evadeNoCarOnFootSec = 0.0;
      }
      const dragoutNoCarOnFootEv = Boolean((evadeNoCarOnFootSec + 1e-6) >= 2.50);
      // FSM v233b P0 #2 (#3209 E363 c10 Upright Running-Car `evade_police_sprint` / `overturned_car_tri_exit` Cure):
      // When GPU `dynamicTruth` confirms `physSeatedInCar === true` with a running engine (`physEngineActive || engineRunning`)
      // and no gunpoint/post-bailout/standing/dragout-no-car proof, STAY in vehicle driving/reverse evasion across transient `s1="on_foot"` flickers!
      const dtSeatedRunningEv = Boolean(
        dtEv &&
        dtEv.physSeatedInCar === true &&
        (dtEv.physEngineActive === true || obs.engineRunning === true) &&
        obs.protagonistStandingVisible !== true &&
        !surrenderPromptEv &&
        !postBailoutLockoutEv &&
        !dragoutNoCarOnFootEv
      );
      if (dtSeatedRunningEv) {
        evadeConfirmedSeatedDrive = true;
        everInVehicle = true;
        evadeEverWasInVehicle = true;
        rawOnFootStreakSec = 0;
        nonVehicleSec = 0;
      }
      const confirmedUnseatedOnFootEv = Boolean(!dtSeatedRunningEv && (surrenderPromptEv || dtUnseatedOnFootEv || postBailoutLockoutEv || dragoutNoCarOnFootEv));
      const egoCarCrossModalEv = Boolean(
        !confirmedUnseatedOnFootEv &&
        obs.traffic && typeof obs.traffic === "object" &&
        obs.traffic.egoCarVisible === true &&
        (Number(obs.traffic.egoCarCoverage) || 0) >= ((obs.engineRunning === true || bevEgoSpdEvPre >= 0.5) ? 0.25 : 0.38) &&
        everInVehicle &&
        evadeConfirmedSeatedDrive &&
        s1 !== "menu" && s1 !== "map" && s1 !== "in_water"
      );
      // v158-pit185 (#1266 E185 c04/c05 indoor hotel lobby `s1="in_vehicle"` flicker guard in evade_police_sf):
      const r9EvF = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
      let maxR9EvF = -1.0;
      if (r9EvF) {
        maxR9EvF = 0.0;
        for (let ei = 0; ei < 9; ei++) {
          const erv = Number(r9EvF[ei]) || 0;
          if (erv > maxR9EvF) maxR9EvF = erv;
        }
      }
      const uncorroboratedIndoorEvFlicker = Boolean(
        !everInVehicle &&
        s1 === "in_vehicle" &&
        obs.engineRunning !== true &&
        (Number(obs.minimapGpsConf) || 0) < 0.25 && !obs.gpsDetected &&
        obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)) &&
        Number(obs.vehFrac) < 0.15 &&
        !(obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35) &&
        maxR9EvF >= 0 && maxR9EvF < 0.10 &&
        (obs.roadFrac === undefined || Number(obs.roadFrac) < 0.15)
      );
      if ((s1 === "on_foot" && !egoCarCrossModalEv) || uncorroboratedIndoorEvFlicker) {
        rawOnFootStreakSec += dt;
      } else if (s1 === "in_vehicle" || egoCarCrossModalEv) {
        rawOnFootStreakSec = 0;
      }
      // FSM v230g.1 (#2455 E304 c03) + FSM v230h (#2473 P1 #3 E305 c06/c07 NPC yank-out cure!):
      // 1) When explicit Stage-5.3 `obs.traffic` is present, require `minimapGpsConf >= 0.35` (even at `conf=0`!)
      //    so stale `obs.gpsDetected` never pulls an on-foot player standing beside a car (`vehFrac=0.13..0.35`)
      //    into `evade_police_drive` (`r2 > 0`)!
      // 2) On confirmed NPC yank-out (`s1 === "on_foot" && !egoCarVisible && cov < 0.15`), drop out of vehicle mode
      //    and clear `everInVehicle = false` in `0.20s` (or immediately when `!everInVehicle`) -> 0 `r2 > 0.05` on foot!
      const hasGpsConfEv = obs.minimapGpsConf !== undefined && obs.minimapGpsConf !== null && Number.isFinite(Number(obs.minimapGpsConf));
      const gpsConfEv = hasGpsConfEv ? Number(obs.minimapGpsConf) : 0.0;
      const hasTrafficObjEv = Boolean(obs.traffic && typeof obs.traffic === "object");
      const egoCovEvPre = hasTrafficObjEv ? (Number(obs.traffic.egoCarCoverage) || 0) : 0.0;
      const explicitOnFootNoCarEv = Boolean(
        s1 === "on_foot" &&
        hasTrafficObjEv &&
        obs.traffic.egoCarVisible !== true &&
        egoCovEvPre < 0.25
      );
      const confirmedYankoutNoCarEv = Boolean(
        s1 === "on_foot" &&
        hasTrafficObjEv &&
        obs.traffic.egoCarVisible !== true &&
        egoCovEvPre < 0.15
      );
      const gpsActiveByConf = (hasGpsConfEv && (gpsConfEv > 0.0 || hasTrafficObjEv)) ? (gpsConfEv >= 0.35) : Boolean(obs.gpsDetected);
      const gpsActive = Boolean(gpsActiveByConf && !(!everInVehicle && explicitOnFootNoCarEv) && !confirmedYankoutNoCarEv && !confirmedUnseatedOnFootEv);
      const hasVfEv = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
      const vfEv = hasVfEv ? Number(obs.vehFrac) : 1.0;
      const noEgoCarEv = Boolean(!obs.traffic || typeof obs.traffic !== "object" || obs.traffic.egoCarVisible !== true);
      // v187 (#1583 E217 c09/c10 on-foot chain-link fence `evade_police_drive` cure!):
      // Never stay in `evade_police_drive` (holding R2 on foot!) when `s1 === "on_foot"` AND `vehFrac < 0.06`
      // AND `!egoCarVisible` (with `!gpsActive`) for >= 0.50s — drop immediately to `pos:evade_police_sprint`
      // and clear `everInVehicle` so fence-shadow `cov` flickers never bounce back into `evade_police_drive`!
      const onFootZeroCarEv = Boolean(
        s1 === "on_foot" &&
        !egoCarCrossModalEv &&
        !gpsActive &&
        hasVfEv &&
        vfEv < 0.06 &&
        noEgoCarEv
      );
      const egoCarMissingEv = Boolean(
        s1 === "on_foot" && !egoCarCrossModalEv && !gpsActive &&
        obs.traffic && typeof obs.traffic === "object" &&
        obs.traffic.egoCarVisible !== true &&
        (Number(obs.traffic.egoCarCoverage) || 0) < 0.15
      );
      const onFootEjectNeedSec = confirmedUnseatedOnFootEv
        ? 0.0
        : ((!evadeConfirmedSeatedDrive && explicitOnFootNoCarEv && !gpsActive)
          ? 0.15
          : (onFootZeroCarEv ? 0.50 : (egoCarMissingEv ? 1.0 : 2.0)));
      const confirmedEjectedOnFoot = !dtSeatedRunningEv && (confirmedUnseatedOnFootEv || ((rawOnFootStreakSec + 1e-6) >= onFootEjectNeedSec));
      // FSM v230e (#2435 P1) + FSM v230h (#2473 P1 #3) + FSM v230h.1 (#2484 P1 #4 E306 c04) + FSM v230q + FSM v232t:
      // Once confirmed ejected on foot (`confirmedUnseatedOnFootEv || confirmedYankoutNoCarEv || onFootZeroCarEv || egoCarMissingEv`),
      // immediately clear `everInVehicle = false` & `evadeConfirmedSeatedDrive = false`!
      if (confirmedEjectedOnFoot && (confirmedUnseatedOnFootEv || confirmedYankoutNoCarEv || onFootZeroCarEv || egoCarMissingEv || (!evadeConfirmedSeatedDrive && explicitOnFootNoCarEv))) {
        everInVehicle = false;
        evadeConfirmedSeatedDrive = false;
        if (confirmedUnseatedOnFootEv) evadeEverWasInVehicle = false;
      }
      const inVehFrame = dtSeatedRunningEv || (!uncorroboratedIndoorEvFlicker && s1 === "in_vehicle") || egoCarCrossModalEv || (!confirmedEjectedOnFoot && !explicitOnFootNoCarEv && s1 !== "menu" && gpsActive);
      if (inVehFrame) {
        everInVehicle = true;
        evadeEverWasInVehicle = true;
        nonVehicleSec = 0;
      } else {
        nonVehicleSec += dt;
      }
      if (evadeOverturnedTriCooldownSec > 0) {
        evadeOverturnedTriCooldownSec = Math.max(0, evadeOverturnedTriCooldownSec - dt);
      }
      // FSM v230h.1 (#2484 P1 #4 — E306 c04 car-roof vault cure):
      // Do NOT hold `everInVehicle` for 2.5s across a brief 1-frame `s1 === "in_vehicle"` flicker when we were
      // NEVER confirmed seated driving (`!evadeConfirmedSeatedDrive && !obs.engineRunning`) and `s1 === "on_foot"`!
      const holdUnconfirmedFlickerEv = Boolean(evadeConfirmedSeatedDrive || obs.engineRunning === true || s1 !== "on_foot");
      const inVehicleNow = !confirmedEjectedOnFoot && (inVehFrame || (everInVehicle && holdUnconfirmedFlickerEv && nonVehicleSec < 2.5));
      lastMode = inVehicleNow ? "vehicle" : "on_foot";

      const vfdEv = (inVehicleNow && C && typeof C.resolveVehicleFrameSensors === "function")
        ? C.resolveVehicleFrameSensors(obs)
        : null;
      const hood = (vfdEv && vfdEv.useRotatedDepth && vfdEv.absHeadingDeg > 4.0)
        ? vfdEv.upperHoodLCR
        : (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85]);
      const uL = clamp(Number(hood[0]), 0.0, 1.0);
      const uC = clamp(Number(hood[1]), 0.0, 1.0);
      const uR = clamp(Number(hood[2]), 0.0, 1.0);
      const motion = Number(obs.motion) || 0;
      const rawDiff = Number(obs.rawFrameDiff) || 0;
      const obsForVfdEv = (vfdEv && vfdEv.useRotatedDepth)
        ? Object.assign({}, obs, { corridorDepth9: vfdEv.depth9, corridorRoad9: vfdEv.road9, poleProx9: vfdEv.pole9, pillarCenterProx: vfdEv.pillarCenterProx })
        : obs;
      const D = extractDepth9(obsForVfdEv, uL, uC, uR);
      const roadInfo = extractRoad9(obsForVfdEv);
      const R = roadInfo.R;

      // v137-pit162 (#1125/#1127 E162 c03/c04 river-plunge overturned dark car under 1★ wanted):
      // Unified overturned/destroyed-engine bailout BEFORE `if (inVehicleNow)` so dead-zero timer persists cleanly
      // across Vision `in_vehicle` <-> `on_foot` <-> `loading` flickers inside a pitch-black flipped car!
      const hasMmOv = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmOv = hasMmOv ? Number(obs.minimapDiff) : 99.0;
      const hasRfdOv = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
      const rfdOv = hasRfdOv ? Number(obs.rawFrameDiff) : 99.0;
      const destroyedEngineEvNow = Boolean(
        C && typeof C.detectDestroyedEngineOcr === "function" && C.detectDestroyedEngineOcr(obs)
      );
      // FSM v233b P0 #2 (#3209 E363 c10): NEVER fire `pos:overturned_car_tri_exit` (`△`) on a 100% upright seated
      // running vehicle (`physSeatedInCar===true && physEngineActive===true && |pitchDeg|<15° && |rollDeg|<35°`)
      // with no explicit flip/destroyed-engine proof! Preserves genuine flipped / dead-engine / E162 bailouts 100%!
      const bevOvEv = readObsBevEv(obs);
      const pitOvEv = (bevOvEv && bevOvEv.pitchDeg !== undefined && bevOvEv.pitchDeg !== null && Number.isFinite(Number(bevOvEv.pitchDeg)))
        ? Math.abs(Number(bevOvEv.pitchDeg))
        : ((dtEv && dtEv.physPitchDeg !== undefined && dtEv.physPitchDeg !== null && Number.isFinite(Number(dtEv.physPitchDeg))) ? Math.abs(Number(dtEv.physPitchDeg)) : NaN);
      const rollOvEv = (obs.rollDeg !== undefined && obs.rollDeg !== null && Number.isFinite(Number(obs.rollDeg)))
        ? Math.abs(Number(obs.rollDeg))
        : ((bevOvEv && bevOvEv.rollDeg !== undefined && bevOvEv.rollDeg !== null && Number.isFinite(Number(bevOvEv.rollDeg))) ? Math.abs(Number(bevOvEv.rollDeg)) : NaN);
      const explicitOverturnedProofEv = Boolean(
        destroyedEngineEvNow ||
        obs.vehicleFlipped === true ||
        (dtEv && dtEv.physFlipped === true) ||
        (Number.isFinite(rollOvEv) && rollOvEv >= 35.0) ||
        (Number.isFinite(pitOvEv) && pitOvEv >= 15.0)
      );
      const uprightRunningCarVetoOverturnedEv = Boolean(
        dtEv &&
        dtEv.physSeatedInCar === true &&
        dtEv.physEngineActive === true &&
        !explicitOverturnedProofEv &&
        Number.isFinite(pitOvEv) && pitOvEv < 15.0 &&
        (!Number.isFinite(rollOvEv) || rollOvEv < 35.0)
      );
      const deadOverturnedEvNow = Boolean(
        !uprightRunningCarVetoOverturnedEv &&
        (evadeEverWasInVehicle || s1 === "loading") &&
        hasMmOv && mmOv < 0.35 &&
        hasRfdOv && rfdOv < 0.60 &&
        motion < 1.15
      );
      if (deadOverturnedEvNow) {
        evadeOverturnedDeadSec += dt;
      } else if (uprightRunningCarVetoOverturnedEv || (hasMmOv && mmOv >= 1.20) || (hasRfdOv && rfdOv >= 1.20 && motion >= 1.80)) {
        evadeOverturnedDeadSec = 0;
      }
      const needOverturnedBailEv = Boolean(
        !confirmedUnseatedOnFootEv &&
        !uprightRunningCarVetoOverturnedEv &&
        evadeOverturnedTriCooldownSec <= 0 &&
        (evadeEverWasInVehicle || s1 === "loading") &&
        (
          destroyedEngineEvNow ||
          (inVehicleNow && reverseCount >= 1 && (evadeOverturnedDeadSec + 1e-6) >= 2.5) ||
          (!inVehicleNow && (evadeOverturnedDeadSec + 1e-6) >= 2.2) ||
          (evadeOverturnedDeadSec + 1e-6) >= 3.0
        )
      );
      if (needOverturnedBailEv) {
        evadeOverturnedDeadSec = 0;
        evadeSprintTrappedSec = 0;
        evadeDeadEngineSec = 0;
        evadeHoodAnchor = null;
        pinnedSec = 0;
        reverseLeftSec = 0;
        let ovEvTri = 0;
        while (ovEvTri < 0.35 && elapsed < bailoutElapsedCapSec) {
          const ovEvObs = ctx.obs || {};
          if (ovEvObs.s1 === "menu" || ovEvObs.s1 === "map") break;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["triangle"],
            stage: "door_prompt_triangle",
            tag: "pos:overturned_car_tri_exit",
          };
          const ovEvDt = stepDt(ctx.obs);
          ovEvTri += ovEvDt;
          elapsed += ovEvDt;
        }
        everInVehicle = false;
        rawOnFootStreakSec = 9.0;
        nonVehicleSec = 9.0;
        evadeOverturnedTriCooldownSec = 6.0;
        evadeOverturnedTriCount++;
        if (evadeOverturnedTriCount >= 2 && deadOverturnedEvNow) {
          return {
            ok: true,
            reason: "overturned_car_escaped",
            overturnedEscaped: true,
            mode: "on_foot",
            escaped: false,
            inVehicle: false,
            reverseEscapes: reverseCount,
            elapsed: elapsed,
          };
        }
        continue;
      }

      if (inVehicleNow) {
        if (reverseCooldownSec > 0) {
          reverseCooldownSec = Math.max(0, reverseCooldownSec - dt);
        }
        if (evadeIgnitionCooldownSec > 0) {
          evadeIgnitionCooldownSec = Math.max(0, evadeIgnitionCooldownSec - dt);
        }

        // Pit Stop 128 (#1006 v119-pit128 E128 c04 `78 ft` outside 索爾頓 Pay 'n' Spray!):
        // When an open Pay 'n' Spray is live on our minimap (`destInMinimap && !destOnCooldown`) under `<= 1★`
        // with low police threat (`siren < 0.55` & no police-blocked shop toast):
        //   1) Immediately cap `evade_police_drive` throttle (`r2 <= 0.40`) so we NEVER blast 70+ mph past the bay!
        //   2) Once held `>= 0.50s` in vehicle, yield cleanly (`reason: "paynspray_dest_homing_handoff"`) back to
        //      `opt_a_toggle_shield` so `final_garage_homing` glides calmly into the open bay!
        const routeEvPre = (obs.route && typeof obs.route === "object") ? obs.route : null;
        const wantedLvEvPre = Number(obs.wantedLevel) || 0;
        const sirenEvPre = (obs.audio && Number.isFinite(Number(obs.audio.siren))) ? Number(obs.audio.siren) : 0.0;
        const shopEvOcrPre = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
        const policeBlockedToastEv = Boolean(shopEvOcrPre && shopEvOcrPre.policeBlocked === true);
        if (policeBlockedToastEv) {
          globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = 20.0;
        } else if (Number(globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__) > 0) {
          globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__) - dt);
        }
        const policeBlockedShopLatchedEv = Boolean(
          policeBlockedToastEv || (Number(globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__) || 0) > 0.0
        );
        // FSM v232i (#2951 P2 #1C — E338 c04 t=49.67..53.13s Pay 'n' Spray Menu Priority Over INT-2):
        // If genuine Pay 'n' Spray shop menu OCR opens while inside `evade_police_sf` (and NOT police-blocked
        // or Pause/Settings/Map card — already excluded by `detectPayNSprayShopOcr`), exit IMMEDIATELY so Stage 4 `sell_car_menu` (`6b`) sells!
        if (
          shopEvOcrPre &&
          (shopEvOcrPre.shopOpen === true || shopEvOcrPre.strongShopMenu === true || shopEvOcrPre.sellConfirmModal === true) &&
          !policeBlockedToastEv &&
          shopEvOcrPre.pauseOrSettingsUi !== true
        ) {
          return {
            ok: true,
            reason: "paynspray_shop_menu_opened",
            shopOverlayDetected: true,
            mode: "vehicle",
            escaped: true,
            inVehicle: true,
            reverseEscapes: reverseCount,
            elapsed: Number(elapsed.toFixed(2)),
          };
        }
        // v194 (E225 c18 `191 ft` / `362 ft` 1★ Finish-to-Bay Priority):
        // Sync live HUD distance (`parsePayNSprayDistanceMiles`) with cross-call `__FSM_HUD_DIST_STATE__` so even
        // when `destInMinimap` flickers false under 1★ red/blue minimap flashing, a vehicle within `<= 0.08 mi`
        // (~422 ft) under `1★` with active GPS immediately hands back to `opt_a_toggle_shield` (`corridor_sf_drive` /
        // `final_garage_homing`) instead of veering away into sidewalk cones!
        const ocrDistEvRaw = (C && typeof C.parsePayNSprayDistanceMiles === "function")
          ? C.parsePayNSprayDistanceMiles(obs)
          : null;
        const ocrDistEvMiles = (typeof ocrDistEvRaw === "number" && Number.isFinite(ocrDistEvRaw))
          ? ocrDistEvRaw
          : (ocrDistEvRaw && Number.isFinite(Number(ocrDistEvRaw.miles)) ? Number(ocrDistEvRaw.miles) : null);
        if (ocrDistEvMiles !== null && s1 !== "map" && s1 !== "menu") {
          globalThis.__FSM_HUD_DIST_STATE__ = { miles: ocrDistEvMiles, staleSec: 0 };
        } else if (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object") {
          globalThis.__FSM_HUD_DIST_STATE__.staleSec = Math.min(999, (Number(globalThis.__FSM_HUD_DIST_STATE__.staleSec) || 0) + dt);
          if (globalThis.__FSM_HUD_DIST_STATE__.staleSec > 45.0) {
            globalThis.__FSM_HUD_DIST_STATE__ = null;
          }
        }
        const hudStateEv = (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object")
          ? globalThis.__FSM_HUD_DIST_STATE__
          : null;
        const activeHudMilesEv = ocrDistEvMiles !== null
          ? ocrDistEvMiles
          : (hudStateEv && Number.isFinite(Number(hudStateEv.miles)) && Number(hudStateEv.staleSec) <= 35.0
            ? Number(hudStateEv.miles)
            : null);
        // FSM v235a Pillar 2c (Wanted-Near-Shop Divert on live GPU `dynamicTruth`):
        // When `isWanted` (or live blue police flash / police-blocked shop toast) within `<= 220m` of
        // Pay 'n' Spray (or `destInMinimap === true`) in an upright running car, GTA VI locks the garage
        // shutter ("當警方在附近或遭其追捕時，無法進入給點顏色噴漆店"). Suppress `paynspray_dest_homing_handoff`
        // and steer along the widest high-clearance boulevard arc to shake the star FIRST, then immediately
        // re-enter once `!isWanted`! Legacy pre-`dynamicTruth` tests (`dtEv === null`, Pit Stop 128 & Gate #59)
        // stay 100% untouched.
        const wantedEvDistDirectM = (() => {
          if (activeHudMilesEv !== null && Number.isFinite(activeHudMilesEv)) return activeHudMilesEv * 1609.344;
          const dCands = [obs.hudDistM, obs.hudDestDistM, obs.gpsDistM, obs.destDistM, routeEvPre && routeEvPre.distM, routeEvPre && routeEvPre.distanceM];
          for (let di = 0; di < dCands.length; di++) {
            if (dCands[di] !== undefined && dCands[di] !== null && Number.isFinite(Number(dCands[di])) && Number(dCands[di]) > 0) {
              return Number(dCands[di]);
            }
          }
          return null;
        })();
        // FSM v235q (E432 c06 45m ARCHEZ Wall-Pin `paynspray_dest_homing_handoff` Ping-Pong -> `死亡` Cure):
        // Track `evadeSustainedPursuitDyn` (`>=1.5s` sustained pursuit, `wantedLevel>=2`, or 20s `__FSM_POLICE_BLOCKED_SHOP_SEC__`
        // latch) + active `evadeBoldJuke*` so a 0.50s red/blue minimap flash dropout (`landConf=0, wA=wL=wR=0`) or fading of
        // `"當警方在附近或遭其追捕時，無法進入給點顏色噴漆店"` NEVER aborts an active wall-escape juke into `bold_drive_turn`,
        // while preserving brief `<1.5s` `1★` blips (`Gate #86 E349 c02` open-bay jamb creep)!
        if (dtEv !== null && (isWantedNow(obs, ctx) || evadeBluePoliceActive || policeBlockedShopLatchedEv)) {
          evadeWantedAccumSec += dt;
          if (evadeWantedAccumSec >= 1.5 || policeBlockedShopLatchedEv || wantedLvEvPre >= 2) {
            evadeSustainedPursuitDyn = true;
          }
        }
        const wantedNearShop220mEv = Boolean(
          dtEv !== null &&
          dtEv.physSeatedInCar === true &&
          dtEv.physEngineActive === true &&
          dtEv.physFlipped !== true && (
            evadeBoldJukeRevLeftSec > 0 ||
            evadeBoldJukeFwdLeftSec > 0 ||
            policeBlockedShopLatchedEv || (
              (isWantedNow(obs, ctx) || evadeBluePoliceActive || (evadeSustainedPursuitDyn && clearSec < 3.5)) && (
                (wantedEvDistDirectM !== null && wantedEvDistDirectM <= 220.0) ||
                (routeEvPre && routeEvPre.destInMinimap === true) ||
                policeBlockedToastEv
              )
            )
          )
        );
        // FSM v230q (#2676 Red-Team P1 #2): NEVER return `paynspray_dest_homing_handoff` while `投降` gunpoint
        // prompt is active (prevents infinite 0.5s `opt_a_toggle_shield <-> evade_police_sf` ping-pong near Pay 'n' Spray!).
        const surrenderActiveEvHandoff = detectSurrenderGunpointOcr(obs);
        const nearBayHud1StarEv = Boolean(
          !wantedNearShop220mEv &&
          !surrenderActiveEvHandoff &&
          activeHudMilesEv !== null &&
          activeHudMilesEv <= 0.08 &&
          (Number(obs.minimapGpsConf) || 0) >= 0.35 &&
          !(routeEvPre && routeEvPre.destOnCooldown === true) &&
          wantedLvEvPre <= 1 &&
          !policeBlockedToastEv &&
          sirenEvPre < 0.55
        );
        const nearOpenPayNSprayEv = Boolean(
          !wantedNearShop220mEv &&
          !surrenderActiveEvHandoff && (
            (
              routeEvPre &&
              routeEvPre.destInMinimap === true &&
              routeEvPre.destOnCooldown !== true &&
              wantedLvEvPre <= 1 &&
              !policeBlockedToastEv &&
              sirenEvPre < 0.55
            ) || nearBayHud1StarEv
          )
        );
        if (nearOpenPayNSprayEv && (s1 === "in_vehicle" || inVehicleNow)) {
          destInMinimapHoldSec += dt;
          if ((destInMinimapHoldSec + 1e-6) >= 0.50) {
            return {
              ok: true,
              reason: "paynspray_dest_homing_handoff",
              mode: "vehicle",
              escaped: false,
              inVehicle: true,
              reverseEscapes: reverseCount,
              elapsed: elapsed,
            };
          }
        } else {
          destInMinimapHoldSec = 0;
        }

        // Epoch 22 Mid-Run Hotfix #1+#3 (live_t2m.jpg & live_t5m.jpg 149ft from Pay 'n' Spray!):
        // In-Chase Dead-Engine (R) Ignition Rescue — IMMUNE to stale `obs.engineRunning === true`!
        // - If `!obs.engineRunning`: fires at 1.2s of frozen hood (`motion < 1.2`) or visible `(R)` ring.
        // - Even if stale `obs.engineRunning === true`: if BOTH forward AND reverse (`reverseCount >= 1`) leave
        //   `upperHoodLCR` frozen (< 0.08 drift) with `motion < 0.35` for >= 2.4s, engine IS dead -> ignite `(R)`!
        let chaseRingVisible = false;
        if (
          motion < 0.45 &&
          evadeIgnitionCooldownSec <= 0 &&
          evadeIgnitionsTried < 2 &&
          ctx &&
          ctx.cv &&
          typeof ctx.cv.match === "function" &&
          typeof globalThis.HOTWIRE_HIGHROOF_R_RING_SIG === "object"
        ) {
          try {
            const rSig = globalThis.HOTWIRE_HIGHROOF_R_RING_SIG;
            const rSc = Number(ctx.cv.match(rSig.roi, rSig)) || 0.0;
            if (rSc >= 0.62) {
              const pb = Number(ctx.cv.match(WANTED_BLIND_PROBE_SIG.roi, WANTED_BLIND_PROBE_SIG)) || 0.0;
              if (!(pb >= rSc - 0.08 && pb >= 0.45)) chaseRingVisible = true;
            }
          } catch (err) {
            rethrowIfFatalWatchdog(err);
            chaseRingVisible = false;
          }
        }
        const deadMotionNow = (!obs.engineRunning && motion < 1.2) || (motion < 0.35);
        if (evadeIgnitionCooldownSec <= 0) {
          if (!evadeHoodAnchor) {
            evadeHoodAnchor = [uL, uC, uR];
            if (deadMotionNow) evadeDeadEngineSec += dt;
          } else {
            const evDrift = (Math.abs(uL - evadeHoodAnchor[0]) + Math.abs(uC - evadeHoodAnchor[1]) + Math.abs(uR - evadeHoodAnchor[2])) / 3.0;
            if (evDrift >= 0.08 || motion >= 2.2) {
              evadeHoodAnchor = [uL, uC, uR];
              evadeDeadEngineSec = 0;
            } else if (deadMotionNow) {
              evadeDeadEngineSec += dt;
            }
          }
        } else if (motion >= 2.2) {
          evadeHoodAnchor = null;
          evadeDeadEngineSec = 0;
        }
        // v137-pit162 (#1125 E162 c03 f=4136..4362 & c04 f=0..843): NEVER burn 16s in blind `qte_lockpick` sweeps
        // when Vision doesn't even see an intact vehicle (`s1 !== "in_vehicle" && vehFrac < 0.15 && mmDiff < 0.80`)
        // and no `(R)` ring is visible (overturned pitch-black car interior!).
        const overturnedDarkNoRing = Boolean(
          !chaseRingVisible &&
          s1 !== "in_vehicle" &&
          obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)) &&
          Number(obs.vehFrac) < 0.15 &&
          hasMmOv && mmOv < 0.80
        );
        // v194 (E225 c11/c14): Never trigger mid-drive `qte_lockpick` once `__FSM_VEHICLE_EVER_MOVED__` is latched
        // OR while driving with active Pay 'n' Spray GPS `< 0.50 mi` (unless explicit `qteCls === 2`)!
        const midDriveNoLockpickEv = Boolean(
          Number(obs.qteCls) !== 2 && (
            globalThis.__FSM_VEHICLE_EVER_MOVED__ === true ||
            (activeHudMilesEv !== null && activeHudMilesEv < 0.50 && (Number(obs.minimapGpsConf) || 0) >= 0.35)
          )
        );
        const needDeadEngineIgn =
          !overturnedDarkNoRing &&
          !midDriveNoLockpickEv && (
            chaseRingVisible ||
            (!obs.engineRunning && (evadeDeadEngineSec + 1e-6) >= 1.2) ||
            (reverseCount >= 1 && motion < 0.35 && (evadeDeadEngineSec + 1e-6) >= 2.4)
          );
        if (
          evadeIgnitionCooldownSec <= 0 &&
          evadeIgnitionsTried < 2 &&
          needDeadEngineIgn &&
          typeof ctx.call === "function"
        ) {
          evadeIgnitionsTried++;
          evadeDeadEngineSec = 0;
          evadeHoodAnchor = null;
          pinnedSec = 0;
          reverseLeftSec = 0;
          const ignRes = yield* ctx.call("qte_lockpick", {
            isIgnitionAttempt: true,
            exitOnInVehicle: false,
            allowBlindIgnitionSweep: false,
            falseRingMotionThresh: 20.0,
            falseRingAbortSec: 0.25,
            waitRingTimeoutSec: 0.3,
            timeoutSec: 15.0,
          });
          elapsed += (ignRes && Number(ignRes.elapsed)) ? Number(ignRes.elapsed) : dt;
          evadeIgnitionCooldownSec = 6.0;
          continue;
        }

        // Pit Stop 71 (#794 Epoch 71 c08/c02) + v146-pit173 (#1187 E173 c09 siren-flash flow gate):
        // Track Stage-5.4 `minimapDiff < 1.2` continuously across active evade maneuvers, and NEVER let
        // police-siren/gunfire `minimapDiff >= 2.2` flashes wipe stall timers when `flowMagMean < 0.022`!
        const hasMmEvPre = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmEvPre = hasMmEvPre ? Number(obs.minimapDiff) : 99.0;
        const hasFlowEvPre = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowEvPre = hasFlowEvPre ? Number(obs.flowMagMean) : 99.0;
        const flowAllowsEvMove = !hasFlowEvPre || flowEvPre >= 0.022;
        if (hasMmEvPre && mmEvPre >= 2.2 && flowAllowsEvMove) {
          evadeMmWedgedSec = 0;
          evadeMmTotalStallSec = 0;
          evadeMmMoveSec += dt;
          if (evadeMmMoveSec >= 1.5) evadeMmCycles = 0;
        } else if (hasMmEvPre && (mmEvPre < 1.2 || (hasFlowEvPre && flowEvPre < 0.016))) {
          evadeMmMoveSec = 0;
          evadeMmTotalStallSec += dt;
        } else {
          evadeMmMoveSec = 0;
        }

        const ocrPassEvadePre = Boolean(C && typeof C.detectPassengerSeatOcr === "function" && C.detectPassengerSeatOcr(obs));
        if (ocrPassEvadePre && evadePassengerCooldownSec <= 0 && evadePassengerProbesUsed < 3) {
          evadeMmSurgeLeftSec = 0;
        }
        // Active forward surge escape (when Stage-5.4 minimapDiff < 1.2 caught a reverse-brake pin like c08!)
        if (evadeMmSurgeLeftSec > 0) {
          evadeMmSurgeLeftSec -= dt;
          const evSurgeFrozenSpin = Boolean(hasMmEvPre && mmEvPre < 0.8 && motion < 1.5);
          if ((hasFlowEvPre && flowEvPre < 0.018) || evSurgeFrozenSpin) {
            hcEv.moveResetSec = 0;
            hcEv.zeroFlowSec += dt;
          }
          if (evadeMmSurgeLeftSec <= 0) {
            evadeMmSurgeLeftSec = 0;
            reverseCooldownSec = p.pinnedCooldownSec;
            if ((hasFlowEvPre && flowEvPre < 0.022) || evSurgeFrozenSpin) hcEv.failedUnstucks++;
          }
          evadePrevWasBrake = false;
          // FSM v225c (#2281 Red-Team P1 fix): Route `evade_police_surge_fwd` continuation ticks through
          // `computeFinalBevSafetyCBF` + `<2.25m` hard `r2=0` cut + strict `0% r2+l2` mutex!
          let surgeContLx = evadeMmSurgeSteer;
          let surgeContR2 = 0.75;
          let surgeContL2 = 0;
          let surgeContTag = "pos:evade_police_surge_fwd";
          const bevSurgeCont = readObsBevEv(obs);
          const optHSurgeCont = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
          if (bevSurgeCont && optHSurgeCont && typeof optHSurgeCont.computeFinalBevSafetyCBF === "function") {
            const hasEgoSurgeC = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
            const egoSurgeC = hasEgoSurgeC ? Number(obs.egoSpeed) : 0;
            const cbfSC = optHSurgeCont.computeFinalBevSafetyCBF({
              bev: bevSurgeCont, state: evadeCbfState, dt: dt,
              hasEgoField: hasEgoSurgeC, egoSpeed: egoSurgeC,
              actLx: surgeContLx, actR2: surgeContR2, actL2: 0,
              canBrakeFwd: false, fwdBrakeCooldownSec: evadeFwdBrakeCooldownSec, isExempt: false,
            });
            if (cbfSC.applied) {
              surgeContLx = cbfSC.lx; surgeContR2 = cbfSC.r2; surgeContL2 = cbfSC.l2;
              if (cbfSC.r2Cut || cbfSC.braked) surgeContTag = "pos:" + (cbfSC.tag || "bev_cbf_r2_cut");
            }
            if (bevSurgeCont.cmdArcBlocked === true && Number.isFinite(Number(bevSurgeCont.cmdArcClearM)) && Number(bevSurgeCont.cmdArcClearM) < 2.25) {
              surgeContR2 = 0;
              if (surgeContTag === "pos:evade_police_surge_fwd") surgeContTag = "pos:bev_cbf_r2_cut";
            }
            if (surgeContL2 > 0.05) surgeContR2 = 0;
            else if (surgeContR2 > 0.05) surgeContL2 = 0;
          }
          yield {
            lx: surgeContLx,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: surgeContR2,
            l2: surgeContL2,
            buttons: [],
            stage: "driving",
            tag: surgeContTag,
          };
          elapsed += dt;
          continue;
        }

        // Pit Stop 122 (#985 v115-pit122 E122 c05 Passenger Seat Slide during 1★ Chase!):
        // Track `evadeHasMovedSinceEntry` (immune to 1★ blue/red flashing minimap via `flowMagMean >= 0.018`);
        // if OCR sees `換座位`/`觀看` OR `!evadeHasMovedSinceEntry` stalls `>= 2.2s` with open hood (`uC >= 0.55`,
        // cleanly excluding cruiser/wall pins like Pit Stop 85 `uC=0.45` and Pit Stop 72 `uC=0.30`!) and zero
        // physical displacement (`mmDiff < 1.2` or `flowMagMean < 0.015`), immediately tap K6-clean `dpad_right`
        // (`0.18s`) + `1.1s` settle so Jason slides into the driver seat!
        const hasMmEvPass = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmEvPass = hasMmEvPass ? Number(obs.minimapDiff) : 99.0;
        const hasFlowEvPass = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowEvPass = hasFlowEvPass ? Number(obs.flowMagMean) : null;
        // v159-pit186 (#1276 E186 c04..c07 7x nighttime highway `pos:passenger_seat_switch_probe` cure!):
        // Honor cross-slice `globalThis.__FSM_VEHICLE_EVER_MOVED__` AND require `!hasMmEvPass || mmEvPass < 5.5 || motion < 1.8`
        // for `flow < 0.015` so dark-asphalt 60 mph cruising (`mm=7..21, mot=3..5, flw=0.013`) NEVER cuts throttle to 0!
        const evadeTrulyMovingPass = hasMmEvPass && mmEvPass >= 2.2 && (!hasFlowEvPass || flowEvPass >= 0.018);
        const evadeZeroDispPass = (hasMmEvPass && mmEvPass < 1.2) ||
          (hasFlowEvPass && flowEvPass < 0.015 && (!hasMmEvPass || mmEvPass < 5.5 || motion < 1.8));
        if (evadePassengerCooldownSec > 0) evadePassengerCooldownSec = Math.max(0, evadePassengerCooldownSec - dt);
        if (evadeTrulyMovingPass) {
          evadeMovedConfirmSec += dt;
          if ((evadeMovedConfirmSec + 1e-6) >= 1.2) {
            evadeHasMovedSinceEntry = true;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
          }
          evadePassengerStallSec = 0;
        } else if (evadeZeroDispPass && !evadeHasMovedSinceEntry && globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true) {
          evadeMovedConfirmSec = 0;
          evadePassengerStallSec += dt;
        } else {
          evadeMovedConfirmSec = 0;
        }
        const ocrPassEvade = Boolean(C && typeof C.detectPassengerSeatOcr === "function" && C.detectPassengerSeatOcr(obs));
        const probePassEvade = Boolean(
          !(dtEv && dtEv.physSeatedInCar === true && dtEv.physEngineActive === true) &&
          !evadeHasMovedSinceEntry &&
          globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true &&
          inVehicleNow &&
          uC >= 0.55 &&
          evadeZeroDispPass &&
          (evadePassengerStallSec + 1e-6) >= 2.2
        );
        if (obs.s1 !== "menu" && obs.s1 !== "map" && evadePassengerCooldownSec <= 0 && evadePassengerProbesUsed < 3 && (ocrPassEvade || probePassEvade)) {
          const evPassTag = ocrPassEvade ? "pos:switch_to_driver_seat" : "pos:passenger_seat_switch_probe";
          evadePassengerProbesUsed++;
          // FSM v235h (E419 c08 Karin pickup passenger-seat wanted trap cure!):
          // Attempt 1 taps `dpad_right` (preserving Pit Stop 122), Attempt 2 taps `dpad_left` (sliding from right
          // passenger seat into left driver seat in LHD trucks/sedans!), Attempt 3 retries `dpad_right`; explicit
          // `換座位` OCR uses fast 2.5s retry cooldown instead of 6.0s so cops don't walk up and arrest Jason!
          const evPassBtn = (evadePassengerProbesUsed === 2) ? "dpad_left" : "dpad_right";
          evadePassengerCooldownSec = ocrPassEvade ? 2.5 : 6.0;
          evadePassengerStallSec = 0;
          pinnedSec = 0;
          reverseLeftSec = 0;
          let ept = 0;
          while (ept < 0.18 && elapsed < bailoutElapsedCapSec) {
            const epo = ctx.obs || {};
            if (epo.s1 === "menu" || epo.s1 === "map") break;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [evPassBtn], stage: "switch_seat", tag: evPassTag };
            const epdt = stepDt(ctx.obs);
            ept += epdt;
            elapsed += epdt;
          }
          let ewt = 0;
          while (ewt < 0.85 && elapsed < bailoutElapsedCapSec) {
            const ewo = ctx.obs || {};
            if (ewo.s1 === "menu" || ewo.s1 === "map") break;
            const hasEwFlow = ewo.flowMagMean !== undefined && ewo.flowMagMean !== null && Number.isFinite(Number(ewo.flowMagMean));
            const ewFlow = hasEwFlow ? Number(ewo.flowMagMean) : null;
            if (
              ewo.minimapDiff !== undefined && ewo.minimapDiff !== null &&
              Number.isFinite(Number(ewo.minimapDiff)) && Number(ewo.minimapDiff) >= 2.2 &&
              (!hasEwFlow || ewFlow >= 0.018)
            ) break;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "switch_seat", tag: evPassTag };
            const ewdt = stepDt(ctx.obs);
            ewt += ewdt;
            elapsed += ewdt;
          }
          continue;
        }

        // =====================================================================
        // FSM v235a Pillar 2a + 2b + 2c (GPU `dynamicTruth` Bold Pursuit-Escape):
        // Replaces legacy `v225c` `planLatticeMPC` (`maxRevL2=0.34`, `evade_rear_peek_r3` 0.45s
        // death-pauses, `bev_cbf_r2_cut` `r2=0,l2=0` paralysis) on live PS5 frames where Jason is
        // seated inside an upright, running car (`physSeatedInCar && physEngineActive && !physFlipped`)!
        //   2a) Brisk escape throttle (`r2=0.78..0.86` on open road, BEV-safe, `0% r2+l2`), ZERO
        //       `evade_rear_peek_r3`, ZERO `r2=0,l2=0` paralysis, strong cruiser lane-avoidance.
        //   2b) Instant Anti-Box-In Reverse Juke (`0.90s` stall `<2.5 m/s` or `0.35s` `l5`/front `<3.5m`):
        //       immediate full-lock `l2=0.72, |lx|=0.85` (`1.00s`) -> high-throttle forward breakout (`r2=0.80`)!
        //   2c) When `wantedNearShop220mEv`, zero GPS pull toward locked Pay 'n' Spray and steer along
        //       the widest high-clearance boulevard arc until wanted clears!
        // =====================================================================
        const rollBpDeg = Number.isFinite(Number(obs.rollDeg)) ? Math.abs(Number(obs.rollDeg)) : 0.0;
        const pitchBpDeg = (dtEv && Number.isFinite(Number(dtEv.physPitchDeg)))
          ? Math.abs(Number(dtEv.physPitchDeg))
          : (Number.isFinite(Number(obs.pitchDeg)) ? Math.abs(Number(obs.pitchDeg)) : 0.0);
        const useBoldPursuitEvade = Boolean(
          dtEv !== null &&
          dtEv.physSeatedInCar === true &&
          dtEv.physEngineActive === true &&
          dtEv.physFlipped !== true &&
          obs.vehicleFlipped !== true &&
          rollBpDeg < 60.0 &&
          pitchBpDeg < 28.0 &&
          s1 !== "menu" && s1 !== "map" && s1 !== "loading" && s1 !== "cutscene" && s1 !== "in_water"
        );
        if (useBoldPursuitEvade) {
          boldPursuitKeepAlive = Boolean(c.continueWhileWantedOnDynTruth === true && (isWantedNow(obs, ctx) || evadeBluePoliceActive || policeBlockedShopLatchedEv));
          const bevBp = readObsBevEv(obs);
          const spdBp = Number.isFinite(Number(dtEv.physSpeedMps)) ? Math.max(0.0, Number(dtEv.physSpeedMps)) : 0.0;
          const movingBp = Boolean(dtEv.physMoving === true);
          const l5Bp = Boolean(bevBp && bevBp.l5ContactLocked === true);
          const dynCellsBp = (bevBp && Number.isFinite(Number(bevBp.dynCells))) ? Number(bevBp.dynCells) : 0;
          const minTtcBp = (bevBp && Number.isFinite(Number(bevBp.minTtcSec)) && Number(bevBp.minTtcSec) > 0.05)
            ? Number(bevBp.minTtcSec)
            : 99.0;
          const fwdArcsBp = (bevBp && Array.isArray(bevBp.fwdArcClearM) && bevBp.fwdArcClearM.length >= 7) ? bevBp.fwdArcClearM : null;
          const revArcsBp = (bevBp && Array.isArray(bevBp.revArcClearM) && bevBp.revArcClearM.length >= 3) ? bevBp.revArcClearM : null;
          let maxFwdBp = Number.isFinite(Number(dtEv.physBestClearM)) ? Math.max(0.0, Number(dtEv.physBestClearM)) : 6.0;
          let centerFwdBp = maxFwdBp;
          let leftFwdBp = maxFwdBp;
          let rightFwdBp = maxFwdBp;
          if (fwdArcsBp) {
            maxFwdBp = 0.0;
            for (let ai = 0; ai < 7; ai++) {
              const av = Number.isFinite(Number(fwdArcsBp[ai])) ? Math.max(0.0, Number(fwdArcsBp[ai])) : 0.0;
              if (av > maxFwdBp) maxFwdBp = av;
            }
            centerFwdBp = Math.max(
              Number.isFinite(Number(fwdArcsBp[2])) ? Math.max(0.0, Number(fwdArcsBp[2])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[3])) ? Math.max(0.0, Number(fwdArcsBp[3])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[4])) ? Math.max(0.0, Number(fwdArcsBp[4])) : 0.0
            );
            leftFwdBp = Math.max(
              Number.isFinite(Number(fwdArcsBp[0])) ? Math.max(0.0, Number(fwdArcsBp[0])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[1])) ? Math.max(0.0, Number(fwdArcsBp[1])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[2])) ? Math.max(0.0, Number(fwdArcsBp[2])) : 0.0
            );
            rightFwdBp = Math.max(
              Number.isFinite(Number(fwdArcsBp[4])) ? Math.max(0.0, Number(fwdArcsBp[4])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[5])) ? Math.max(0.0, Number(fwdArcsBp[5])) : 0.0,
              Number.isFinite(Number(fwdArcsBp[6])) ? Math.max(0.0, Number(fwdArcsBp[6])) : 0.0
            );
          }
          let bestRevBp = (bevBp && Number.isFinite(Number(bevBp.bestRevClearM))) ? Math.max(0.0, Number(bevBp.bestRevClearM)) : 4.0;
          if (revArcsBp) {
            bestRevBp = Math.max(
              Number.isFinite(Number(revArcsBp[0])) ? Math.max(0.0, Number(revArcsBp[0])) : 0.0,
              Number.isFinite(Number(revArcsBp[1])) ? Math.max(0.0, Number(revArcsBp[1])) : 0.0,
              Number.isFinite(Number(revArcsBp[2])) ? Math.max(0.0, Number(revArcsBp[2])) : 0.0
            );
          }
          // Score forward arcs `[0..6]` weighted by paved boulevard road alignment (`corridorRoad9`)
          let bestArcIdxBp = 3;
          let bestArcScoreBp = -1.0;
          if (fwdArcsBp) {
            const hasR9Bp = Boolean(roadInfo && roadInfo.hasRoad9);
            for (let ai = 0; ai < 7; ai++) {
              const av = Number.isFinite(Number(fwdArcsBp[ai])) ? clamp(Number(fwdArcsBp[ai]), 0.0, 15.0) : 0.0;
              const rIdxBp = Math.round((ai / 6.0) * 8.0);
              const rValBp = hasR9Bp ? clamp(Number(R[rIdxBp]) || 0.0, 0.0, 1.0) : 0.5;
              const centerPrefBp = wantedNearShop220mEv
                ? (1.0 - 0.08 * Math.abs(ai - 3) / 3.0)
                : (1.0 - 0.14 * Math.abs(ai - 3) / 3.0);
              const roadWeightBp = wantedNearShop220mEv ? (0.65 + 0.70 * rValBp) : (0.78 + 0.44 * rValBp);
              const scBp = av * roadWeightBp * centerPrefBp;
              if (scBp > bestArcScoreBp + 1e-6 || (Math.abs(scBp - bestArcScoreBp) <= 1e-6 && Math.abs(ai - 3) < Math.abs(bestArcIdxBp - 3))) {
                bestArcScoreBp = scBp;
                bestArcIdxBp = ai;
              }
            }
          }
          const bestArcSteerBp = fwdArcsBp
            ? clamp((bestArcIdxBp - 3) * 0.34, -0.92, 0.92)
            : clamp(Number(dtEv.physBestOpenSteer) || 0.0, -0.92, 0.92);

          // Reset legacy high-centered counters on brisk pursuit movement
          if (movingBp && spdBp >= 3.5) {
            hcEv.zeroFlowSec = 0;
            hcEv.failedUnstucks = 0;
            hcEv.moveResetSec = 0;
            evBlueRev.count = 0;
            evadeBoldStallSec = 0.0;
          }

          if (evadeBoldJukeRevLeftSec <= 0 && evadeBoldJukeFwdLeftSec <= 0) {
            if (evadeBoldJukeCooldownSec > 0) {
              evadeBoldJukeCooldownSec = Math.max(0.0, evadeBoldJukeCooldownSec - dt);
            }
            if (spdBp < 2.5) {
              evadeBoldStallSec += dt;
            } else {
              evadeBoldStallSec = Math.max(0.0, evadeBoldStallSec - dt * 1.5);
            }
            if ((l5Bp || maxFwdBp < 3.5 || centerFwdBp < 2.5) && spdBp < 4.5) {
              evadeBoldFrontBoxSec += dt;
            } else if (l5Bp && maxFwdBp < 0.75 && evadeSustainedPursuitDyn) {
              // FSM v235r (E434 c05 4.5s fence/wall grind under 3★ police fire cure):
              // During sustained police pursuit (`>=1.5s` or `2★+`), wheelspin/scraping along a concrete fence
              // (`l5Bp && maxFwdBp < 0.75`, `spdBp = 6..16 m/s`) MUST NOT keep grinding dead-straight (`lx=0, r2=0.42`) —
              // trigger `evade_police_rev` at `0.70s` continuous contact (preserving brief 1★ bay-entry blips like Gate #86)!
              evadeBoldFrontBoxSec += dt * 0.5;
            } else {
              evadeBoldFrontBoxSec = Math.max(0.0, evadeBoldFrontBoxSec - dt * 2.0);
            }
            const triggerBoldJukeNow = Boolean(
              evadeBoldJukeCooldownSec <= 0 && (
                (evadeBoldStallSec + 1e-6) >= 0.90 ||
                ((evadeBoldFrontBoxSec + 1e-6) >= 0.35 && (l5Bp || maxFwdBp < 3.5))
              )
            );
            if (triggerBoldJukeNow) {
              let nextJukeDir = -evadeBoldJukeDir;
              if (Number.isFinite(Number(dtEv.physBestRevDir)) && Number(dtEv.physBestRevDir) !== 0) {
                nextJukeDir = Number(dtEv.physBestRevDir) >= 0 ? 1 : -1;
              } else if (Math.abs(rightFwdBp - leftFwdBp) >= 1.2) {
                // Reverse steer parity: `lx < 0` swings nose RIGHT toward open right; `lx > 0` swings nose LEFT!
                nextJukeDir = rightFwdBp > leftFwdBp ? -1 : 1;
              }
              evadeBoldJukeDir = nextJukeDir;
              evadeBoldStallSec = 0.0;
              evadeBoldFrontBoxSec = 0.0;
              evadeBoldRevElapsedSec = 0.0;
              evadeBoldRevExtended = false;
              reverseCount++;
              if (bestRevBp >= 2.5 && (l5Bp || maxFwdBp < 1.5)) {
                // FSM v235q (E432 c06 ARCHEZ storefront 90-deg nose-pin): back out 1.55s (not 1.00s) to fully clear wall facade!
                evadeBoldJukeRevLeftSec = 1.55;
                evadeBoldJukeFwdLeftSec = 1.25;
              } else if (bestRevBp >= 2.0) {
                evadeBoldJukeRevLeftSec = 1.00;
                evadeBoldJukeFwdLeftSec = 1.20;
              } else if (bestRevBp >= 1.2) {
                evadeBoldJukeRevLeftSec = 0.65;
                evadeBoldJukeFwdLeftSec = 1.20;
              } else {
                // Tightly boxed front AND rear: alternate crisp hard-lock reverse/forward shove (NEVER r2=0, l2=0 or △!)
                evadeBoldBoxAltPhase = 1 - evadeBoldBoxAltPhase;
                if (evadeBoldBoxAltPhase === 1) {
                  evadeBoldJukeRevLeftSec = 0.75;
                  evadeBoldJukeFwdLeftSec = 0.85;
                } else {
                  evadeBoldJukeRevLeftSec = 0.0;
                  evadeBoldJukeFwdLeftSec = 0.85;
                }
              }
            }
          }

          let outBpLx = 0.0;
          let outBpR2 = 0.0;
          let outBpL2 = 0.0;
          let outBpTag = "pos:evade_police_drive";

          // Early-exit reverse juke if rear closes tightly while front opens OR front opens wide after 0.65s
          if (evadeBoldJukeRevLeftSec > 0 && ((bestRevBp < 1.2 && maxFwdBp >= 2.5) || (evadeBoldRevElapsedSec >= 0.65 && maxFwdBp >= 7.0 && !l5Bp))) {
            evadeBoldJukeRevLeftSec = 0.0;
          }
          // FSM v235q (E432 c06): If forward nose is STILL hard-pinned into the storefront (`l5 || maxFwd < 1.5m`)
          // when reverse finishes while rear is wide open (`>= 2.0m`), extend reverse once (`+0.75s`) before surging!
          if (evadeBoldJukeRevLeftSec <= 0 && evadeBoldJukeFwdLeftSec > 0 && (l5Bp || maxFwdBp < 1.5) && bestRevBp >= 2.0 && !evadeBoldRevExtended) {
            evadeBoldRevExtended = true;
            evadeBoldJukeRevLeftSec = 0.75;
          }

          if (evadeBoldJukeRevLeftSec > 0) {
            evadeBoldJukeRevLeftSec = Math.max(0.0, evadeBoldJukeRevLeftSec - dt);
            evadeBoldRevElapsedSec += dt;
            outBpLx = Number(clamp(evadeBoldJukeDir * 0.85, -1.0, 1.0).toFixed(4));
            outBpR2 = 0.0;
            outBpL2 = 0.72;
            outBpTag = "pos:evade_police_rev";
          } else if (evadeBoldJukeFwdLeftSec > 0) {
            evadeBoldJukeFwdLeftSec = Math.max(0.0, evadeBoldJukeFwdLeftSec - dt);
            if (evadeBoldJukeFwdLeftSec <= 0) {
              evadeBoldJukeCooldownSec = 0.45;
            } else if (evadeBoldJukeFwdLeftSec < 0.70 && spdBp >= 7.0 && maxFwdBp >= 6.5 && !l5Bp) {
              evadeBoldJukeFwdLeftSec = 0.0;
              evadeBoldJukeCooldownSec = 0.45;
            }
            const breakDirSteer = -evadeBoldJukeDir * 0.78;
            const targetBreakLx = (maxFwdBp >= 4.5)
              ? clamp(0.55 * breakDirSteer + 0.45 * bestArcSteerBp, -0.92, 0.92)
              : clamp(breakDirSteer, -0.92, 0.92);
            outBpLx = Number(targetBreakLx.toFixed(4));
            const breakIdxBp = clamp(Math.round(((outBpLx + 1.0) * 0.5) * 6.0), 0, 6);
            const breakClrBp = fwdArcsBp ? (Number.isFinite(Number(fwdArcsBp[breakIdxBp])) ? Number(fwdArcsBp[breakIdxBp]) : maxFwdBp) : maxFwdBp;
            outBpR2 = (!l5Bp && Math.max(breakClrBp, maxFwdBp) >= 5.0 && minTtcBp > 1.8)
              ? 0.80
              : (Math.max(breakClrBp, maxFwdBp) >= 3.0 ? 0.68 : 0.56);
            outBpL2 = 0.0;
            outBpTag = "pos:evade_police_surge_fwd";
          } else {
            // Pillar 2a + 2c: Brisk Wanted Escape Cruise with Cruiser Avoidance & Zero Locked-Shop Pull
            let targetBpLx = bestArcSteerBp;
            const gpsConfBp = Number(obs.minimapGpsConf) || 0.0;
            const rawGpsBp = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
              ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0)
              : ((obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
                ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
                : null);
            if (!wantedNearShop220mEv && gpsConfBp >= 0.45 && rawGpsBp !== null && !l5Bp && minTtcBp > 2.2) {
              const gpsIdxBp = clamp(Math.round(((rawGpsBp + 1.0) * 0.5) * 6.0), 0, 6);
              const gpsArcClrBp = fwdArcsBp ? (Number.isFinite(Number(fwdArcsBp[gpsIdxBp])) ? Number(fwdArcsBp[gpsIdxBp]) : maxFwdBp) : maxFwdBp;
              if (gpsArcClrBp >= 5.5) {
                targetBpLx = clamp(0.58 * bestArcSteerBp + 0.42 * rawGpsBp, -0.92, 0.92);
              }
            }
            // Cruiser / Dynamic Threat Lateral Avoidance (`minTtcSec <= 2.60 || dynCells >= 80`)
            if (fwdArcsBp && (minTtcBp <= 2.60 || dynCellsBp >= 80)) {
              const chIdxPre = clamp(Math.round(((targetBpLx + 1.0) * 0.5) * 6.0), 0, 6);
              const chClrPre = Number.isFinite(Number(fwdArcsBp[chIdxPre])) ? Number(fwdArcsBp[chIdxPre]) : 0.0;
              if (chClrPre < 5.5 || minTtcBp <= 2.20) {
                let bestSafeIdxBp = -1;
                let bestSafeClrBp = chClrPre;
                for (let ai = 0; ai < 7; ai++) {
                  const av = Number.isFinite(Number(fwdArcsBp[ai])) ? Number(fwdArcsBp[ai]) : 0.0;
                  if (av > bestSafeClrBp + 1e-6 || (Math.abs(av - bestSafeClrBp) <= 1e-6 && Math.abs(ai - 3) < Math.abs(bestSafeIdxBp - 3))) {
                    bestSafeClrBp = av;
                    bestSafeIdxBp = ai;
                  }
                }
                if (bestSafeIdxBp >= 0 && bestSafeClrBp >= 4.5 && (bestSafeClrBp - chClrPre) >= 1.5) {
                  const avoidSteerBp = clamp((bestSafeIdxBp - 3) * 0.34, -0.92, 0.92);
                  const wAvoidBp = (minTtcBp <= 1.80 || chClrPre <= 3.5) ? 0.85 : 0.78;
                  targetBpLx = clamp((1.0 - wAvoidBp) * targetBpLx + wAvoidBp * avoidSteerBp, -0.92, 0.92);
                }
              }
            }
            const maxStepBp = 7.5 * clamp(dt, 0.005, 0.050);
            outBpLx = Number(clamp(evadeBoldPrevLx + clamp(targetBpLx - evadeBoldPrevLx, -maxStepBp, maxStepBp), -0.92, 0.92).toFixed(4));
            const postIdxBp = clamp(Math.round(((outBpLx + 1.0) * 0.5) * 6.0), 0, 6);
            const postClrBp = fwdArcsBp ? (Number.isFinite(Number(fwdArcsBp[postIdxBp])) ? Number(fwdArcsBp[postIdxBp]) : maxFwdBp) : maxFwdBp;
            const effClrBp = Math.max(postClrBp, Math.min(maxFwdBp, postClrBp + 0.5));
            const absLxBp = Math.abs(outBpLx);
            if (!l5Bp && effClrBp >= 7.0 && absLxBp <= 0.55 && minTtcBp > 2.2) {
              outBpR2 = (effClrBp >= 8.0 && absLxBp <= 0.18) ? 0.86 : (absLxBp <= 0.38 ? 0.82 : 0.78);
            } else if (!l5Bp && effClrBp >= 5.5 && minTtcBp > 1.8) {
              outBpR2 = Number(clamp(0.78 - 0.14 * clamp(absLxBp / 0.85, 0.0, 1.0), 0.62, 0.78).toFixed(4));
            } else if (!l5Bp && effClrBp >= 3.5) {
              const ttcScaleBp = minTtcBp <= 1.8 ? clamp((minTtcBp - 0.6) / 1.2, 0.55, 1.0) : 1.0;
              outBpR2 = Number(clamp((0.64 - 0.14 * clamp(absLxBp / 0.85, 0.0, 1.0)) * ttcScaleBp, 0.44, 0.64).toFixed(4));
            } else {
              // Tight front while `evadeBoldFrontBoxSec` arms instant 0.35s reverse juke — NEVER `r2=0, l2=0` paralysis!
              outBpR2 = 0.42;
            }
            outBpL2 = 0.0;
            // K5 anti-stalemate tag alternation ONLY during sustained genuine movement (`>= 12.0s` at `>= 3.5 m/s`)
            if (movingBp && spdBp >= 3.5) {
              evadeActiveMovingTagSec += dt;
              if ((evadeActiveMovingTagSec + 1e-6) >= 12.0) {
                evadeActiveMovingTagSec = 0;
                evadeActiveTagPhase = 1 - evadeActiveTagPhase;
              }
              outBpTag = evadeActiveTagPhase === 1 ? "pos:evade_police_drive_b" : "pos:evade_police_drive";
            } else {
              evadeActiveMovingTagSec = 0;
              outBpTag = "pos:evade_police_drive";
            }
          }

          if (!Number.isFinite(outBpLx)) outBpLx = 0.0;
          if (!Number.isFinite(outBpR2)) outBpR2 = 0.0;
          if (!Number.isFinite(outBpL2)) outBpL2 = 0.0;
          if (outBpL2 > 0.05) outBpR2 = 0.0;
          else if (outBpR2 > 0.05) outBpL2 = 0.0;
          evadeBoldPrevLx = outBpLx;
          evadePrevWasBrake = (outBpL2 > 0.05);
          advanceEvadeRevWindow(dt, outBpL2 > 0.05 ? dt : 0);
          sprintZeroFlowSec = 0;
          sprintAlcoveEscLeftSec = 0;
          sprintAlcovePivotSec = 0;
          sprintAlcoveMoveSec = 0;
          sprintWaterEdgeMemSec = 0;
          yield {
            lx: outBpLx,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: outBpR2,
            l2: outBpL2,
            buttons: [],
            stage: "driving",
            tag: outBpTag,
          };
          elapsed += dt;
          continue;
        }

        // Active rapid reverse J-turn escape when physically wedged against a police cruiser / roadblock
        boldPursuitKeepAlive = false;
        // FSM v225c (#2276 P0): When live BEV is active, run crisp 0.45s R3 rear-peek before reversing
        // and strictly cap blind reverse L2 <= 0.44 via `computeSafeEvadeRevL2`!
        if (evadeRearPeekLeftSec > 0) {
          evadeRearPeekLeftSec = Math.max(0, evadeRearPeekLeftSec - dt);
          if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
          advanceEvadeRevWindow(dt, 0);
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: canEmitEvadeR3RearPeek() ? ["r3"] : [],
            stage: "driving",
            tag: "pos:evade_rear_peek_r3",
          };
          elapsed += dt;
          continue;
        }
        if (reverseLeftSec > 0) {
          const bevActiveRevPre = readObsBevEv(obs);
          if (evadeRevBudgetExhausted(bevActiveRevPre)) {
            reverseLeftSec = 0;
            reverseL2Mag = 0.95;
            evadeRearPeekDone = false;
            reverseCooldownSec = Math.max(reverseCooldownSec, 2.5);
          } else {
            if (bevActiveRevPre && bevActiveRevPre.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
              evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
              if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
              advanceEvadeRevWindow(dt, 0);
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: ["r3"],
                stage: "driving",
                tag: "pos:evade_rear_peek_r3",
              };
              elapsed += dt;
              continue;
            }
            reverseLeftSec -= dt;
            const evRevFrozenSpin = Boolean(hasMmEvPre && mmEvPre < 0.8 && motion < 1.5);
            if ((hasFlowEvPre && flowEvPre < 0.018) || evRevFrozenSpin) {
              hcEv.moveResetSec = 0;
              hcEv.zeroFlowSec += dt;
            }
            const outEvRevL2 = computeSafeEvadeRevL2(obs, reverseL2Mag);
            if (reverseLeftSec <= 0) {
              reverseLeftSec = 0;
              reverseL2Mag = 0.95;
              evadeRearPeekDone = false;
              reverseCooldownSec = p.pinnedCooldownSec;
              if ((hasFlowEvPre && flowEvPre < 0.022) || evRevFrozenSpin) hcEv.failedUnstucks++;
            }
            evadePrevWasBrake = true;
            if (evadeSteerDynState && C && typeof C.resetSteeringDynamics === "function") {
              C.resetSteeringDynamics(evadeSteerDynState);
            }
            const revGateActive = gateEvadeSharedRev(dt, bevActiveRevPre, outEvRevL2 > 0.05);
            if (!revGateActive.allowed) {
              reverseLeftSec = 0;
              reverseL2Mag = 0.95;
              evadeRearPeekDone = false;
              reverseCooldownSec = Math.max(reverseCooldownSec, 0.85);
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "driving",
                tag: "pos:evade_police_drive",
              };
              elapsed += dt;
              continue;
            }
            yield {
              lx: reverseSteer,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: 0,
              l2: outEvRevL2,
              buttons: [],
              stage: "driving",
              tag: "pos:evade_police_rev",
            };
            elapsed += dt;
            continue;
          }
        }

        const target = pickDeepestEscapeBin(D, R, p.minBinClearance, true, obs, vfdEv);
        let lx = clamp(target.xStar * p.steerGain, -p.maxSteer, p.maxSteer);
        let r2 = clamp(p.escapeCruiseR2, p.minEscapeR2, 1.0);
        let l2 = 0;
        let tag = "pos:evade_police_drive";
        const depthInvalidEv = Boolean(vfdEv && vfdEv.depthInvalidOutOfFov);

        // Pit Stop 56 (#712 HD Diagnostic f2257 75.23s `右轉 9 英尺 ↱` 0.15mi Pay 'n' Spray breakthrough!):
        // Previously `evade_police_drive` ignored Mint-Cyan GPS and steered LEFT (-0.42) away from Pay 'n' Spray!
        // When Mint-Cyan GPS is live (`minimapGpsConf >= 0.45`) and front corridor + center poles are clear
        // (`uC >= 0.42`, `D[4] >= 0.35`, `centerPoleMax < 0.65`) with no turn-side barrier (`poleProx9 < 0.78`),
        // blend `minimapNearSteer`/`minimapNavSteer` (+ Stage-2 `minimapFarSteer`/`minimapTurnAhead` early lookahead)
        // at `w = 0.55..0.65` so fleeing `1★` police drives TOWARD Pay 'n' Spray while keeping obstacle/pole safety!
        const gpsConfEv = Number(obs.minimapGpsConf) || 0.0;
        const rawNearSteerEv = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
          ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0)
          : ((obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
            ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
            : null);
        const rawFarSteerEv = (obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer)))
          ? clamp(Number(obs.minimapFarSteer), -1.0, 1.0)
          : null;
        const turnAheadEv = (obs.minimapTurnAhead !== undefined && obs.minimapTurnAhead !== null && Number.isFinite(Number(obs.minimapTurnAhead)))
          ? clamp(Number(obs.minimapTurnAhead), 0.0, 1.0)
          : 0.0;
        const poleEvArr = (vfdEv && vfdEv.useRotatedDepth) ? vfdEv.pole9 : obs.poleProx9;
        const hasPole9Ev = Array.isArray(poleEvArr) && poleEvArr.length === 9;
        const centerPoleMaxEv = depthInvalidEv ? 0.0 : Math.max(
          (vfdEv && vfdEv.useRotatedDepth) ? vfdEv.pillarCenterProx : (Number(obs.pillarCenterProx) || 0.0),
          hasPole9Ev ? (Number(poleEvArr[3]) || 0.0) : 0.0,
          hasPole9Ev ? (Number(poleEvArr[4]) || 0.0) : 0.0,
          hasPole9Ev ? (Number(poleEvArr[5]) || 0.0) : 0.0
        );
        let gpsSteerEv = rawNearSteerEv;
        let gpsAlignedActiveEv = false;
        let turnSideBlockedEv = false;
        const frontOpenForGpsEv = Boolean(
          (uC >= 0.42 && D[4] >= 0.35) ||
          (uC >= 0.22 && D[4] >= 0.60 && D[3] >= 0.55 && D[5] >= 0.55)
        );
        if (gpsConfEv >= 0.45 && rawNearSteerEv !== null && frontOpenForGpsEv && centerPoleMaxEv < 0.65) {
          if (rawFarSteerEv !== null && turnAheadEv >= 0.25 && Math.abs(rawFarSteerEv) >= 0.20) {
            const farBlendEv = clamp(turnAheadEv * 0.50, 0.20, 0.50);
            gpsSteerEv = clamp(rawNearSteerEv * (1.0 - farBlendEv) + rawFarSteerEv * farBlendEv, -1.0, 1.0);
          }
          let sideDepthMaxEv = 0.0;
          if (Math.abs(gpsSteerEv) >= 0.15) {
            let sidePoleMax = 0.0;
            for (let j = 0; j < 9; j++) {
              const onSide = gpsSteerEv < 0 ? (j <= 2) : (j >= 6);
              if (!onSide) continue;
              if (hasPole9Ev && Number.isFinite(Number(obs.poleProx9[j])) && Number(obs.poleProx9[j]) > sidePoleMax) {
                sidePoleMax = Number(obs.poleProx9[j]);
              }
              if (D[j] > sideDepthMaxEv) sideDepthMaxEv = D[j];
            }
            if (Math.abs(gpsSteerEv) >= 0.22 && (sidePoleMax >= 0.78 || sideDepthMaxEv < 0.30)) turnSideBlockedEv = true;
          } else {
            sideDepthMaxEv = Math.max(D[3], D[4], D[5]);
            if (gpsSteerEv < -0.05) sideDepthMaxEv = Math.max(sideDepthMaxEv, D[1], D[2]);
            else if (gpsSteerEv > 0.05) sideDepthMaxEv = Math.max(sideDepthMaxEv, D[6], D[7]);
          }
          if (!turnSideBlockedEv) {
            // v163-pit190 (#1306 E190 c06 f=3140..3175): When rock-solid Mint-Cyan GPS (`>=0.70`) clearly points
            // opposite to (or far away from) lit off-road plaza concrete (`R[4] < 0.12`, open corridor `frontOpenForGpsEv`
            // & GPS-side depth `>=0.60`), elevate GPS blend to `0.85` so lit concrete NEVER pulls into plaza bushes!
            const gpsOpposesNightSideRoadEv = Boolean(
              gpsConfEv >= 0.70 &&
              R[4] < 0.12 &&
              sideDepthMaxEv >= 0.60 &&
              (
                ((gpsSteerEv * target.xStar) < 0 && (Math.abs(gpsSteerEv) >= 0.05 || (rawFarSteerEv !== null && (rawFarSteerEv * target.xStar) < -0.05))) ||
                (Math.abs(target.xStar) >= 0.50 && Math.abs(target.xStar - gpsSteerEv) >= 0.45)
              )
            );
            const wGpsEv = gpsOpposesNightSideRoadEv
              ? 0.90
              : ((Math.abs(gpsSteerEv) >= 0.60 && turnAheadEv >= 0.65)
                  ? 0.72
                  : ((Math.abs(gpsSteerEv) >= 0.45 || turnAheadEv >= 0.55) ? 0.65 : 0.55));
            const blendedX = (1.0 - wGpsEv) * target.xStar + wGpsEv * gpsSteerEv;
            lx = clamp(blendedX * p.steerGain, -p.maxSteer, p.maxSteer);
            gpsAlignedActiveEv = true;
          }
        }

        // Pit Stop 35 (#608 Fix B — c07 anti-bust throttle & 1.2s low-egoSpeed reverse escape)
        // + Pit Stop 146 (#1052 v126-pit146 E145 c03 road-boundary & arcade-pillar wing obstacle discipline!):
        // Keep brisk escape throttle (`r2 >= 0.72`) ONLY on genuine open center asphalt without close fender pillars!
        // When completely off-asphalt (`R=[0..0]`), straddling a curb (`R[4]<0.12 && centerRoad<0.18`), OR passing
        // close pillars/bollards (`lowerWingDepthLR < 0.30 || min(uL,uR) < 0.35 || outerDepth < 0.22`), cap `r2`
        // cleanly (`0.38..0.56`, still anti-bust!) and guard fenders via `applyLowerWingCornerGuard` so we NEVER
        // floor `r2=0.92` into building arcades & pop `引擎受損`!
        let maxRNow = 0;
        for (let ri = 0; ri < 9; ri++) {
          if (R[ri] > maxRNow) maxRNow = R[ri];
        }
        const hasRoad9Ev = Boolean(roadInfo && roadInfo.hasRoad9);
        const centerRoadEv = (R[3] + R[4] + R[5]) / 3.0;
        const leftRoadMaxEv = Math.max(R[0], R[1], R[2]);
        const rightRoadMaxEv = Math.max(R[6], R[7], R[8]);
        const wingLREv = (C && typeof C.readLowerWingDepthLR === "function") ? C.readLowerWingDepthLR(obs) : null;
        const minWingEv = wingLREv ? Math.min(wingLREv[0], wingLREv[1]) : 1.0;
        const minSideHoodEv = Math.min(uL, uR);
        const minOuterDepthEv = Math.min(D[0], D[1], D[7], D[8]);
        const laneEv = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
        const laneConfEv = laneEv ? (Number(laneEv.laneConf) || 0.0) : 0.0;
        const hasRightLaneXEv = Boolean(laneEv && laneEv.rightLaneX !== undefined && laneEv.rightLaneX !== null && Number.isFinite(Number(laneEv.rightLaneX)));
        const rightLaneXEv = hasRightLaneXEv ? clamp(Number(laneEv.rightLaneX), -1.0, 1.0) : 0.0;
        const laneStrongOffCenterEv = Boolean(laneConfEv >= 0.55 && hasRightLaneXEv && Math.abs(rightLaneXEv) >= 0.45);
        const centerAsphaltClearEv = hasRoad9Ev
          ? Boolean(centerRoadEv >= 0.20 || R[4] >= 0.18 || (maxRNow >= 0.35 && Math.abs(target.xStar) < 0.30))
          : Boolean(Number(obs.roadFrac) >= 0.25);
        const closeSideObstacleEv = Boolean(minWingEv < 0.30 || minSideHoodEv < 0.35 || minOuterDepthEv < 0.22);
        const offAsphaltEv = Boolean(hasRoad9Ev && maxRNow < 0.18 && (obs.roadFrac === undefined || Number(obs.roadFrac) < 0.22));
        const straddlingCurbEv = Boolean(hasRoad9Ev && maxRNow >= 0.30 && R[4] < 0.12 && centerRoadEv < 0.18);
        const openAsphaltAhead = centerAsphaltClearEv && !closeSideObstacleEv && uC >= 0.45 && target.depth >= 0.45;
        if (depthInvalidEv) {
          // v173 (#1419/#1420): Out-of-FOV camera depth during police chase — NEVER stop (risks Bust!) and NEVER
          // phantom-swerve on sideways camera depth; steer by live GPS (or straight) at cautious anti-bust throttle
          // while GTA's chase camera auto-swings back behind the car nose!
          lx = (gpsConfEv >= 0.25 && rawNearSteerEv !== null)
            ? clamp(rawNearSteerEv * p.steerGain, -p.maxSteer, p.maxSteer)
            : 0.0;
          r2 = clamp(Math.min(p.escapeCruiseR2, 0.48), Math.max(0.36, p.minEscapeR2 * 0.8), 0.48);
          l2 = 0;
          tag = "pos:evade_police_drive";
        } else if (rawDiff > 38.0) {
          // Hard impact cut: brief stab + immediate hard steer toward open side
          l2 = 0.65;
          r2 = 0;
          lx = uR >= uL ? 0.82 : -0.82;
          tag = "pos:evade_police_swerve";
        } else if (uC < 0.22 || D[4] < 0.22) {
          const openSide = (Math.abs(target.xStar) >= 0.22)
            ? (target.xStar >= 0 ? 1 : -1)
            : (uR >= uL ? 1 : -1);
          lx = clamp(openSide * Math.max(0.70, Math.abs(lx)), -p.maxSteer, p.maxSteer);
          r2 = clamp(Math.max(p.minEscapeR2, p.escapeCruiseR2 * 0.68), 0.45, 0.85);
          tag = "pos:evade_police_swerve";
        } else if (openAsphaltAhead) {
          r2 = clamp(Math.max(0.72, r2), 0.72, 1.0);
        } else if (uC < 0.60 || target.depth < 0.45) {
          // Pit Stop 8 (#464): Keep evade throttle safe (<= 0.72) off-road/near piers so we never floor off a dock!
          r2 = clamp(Math.min(0.72, Math.max(p.minEscapeR2, p.escapeCruiseR2 * 0.78)), 0.45, 0.72);
        }

        // High-speed stability cap + v127-pit148 (#1069 Direct User Driving Physics — Three-Phase Cornering & Brake-First Avoid!)
        const hasEgoFieldEv = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
        const egoSpeed = hasEgoFieldEv ? Number(obs.egoSpeed) : 0;
        const riskProbEv = Number(obs.rawNeuralRiskProb) || 0.0;
        const closingRateCEv = Math.max(
          Number(obs.closingRateC) || 0.0,
          (Array.isArray(obs.depthCue6) && obs.depthCue6.length >= 5 && Number(obs.depthCue6[4]) > 0) ? Number(obs.depthCue6[4]) : 0.0
        );
        const rollingForEvAvoidBrake = !hasMmEvPre || mmEvPre >= 3.5;
        let evadeObstacleBrakeActive = false;
        if (evadeFwdBrakeCooldownSec > 0) {
          evadeFwdBrakeCooldownSec = Math.max(0, evadeFwdBrakeCooldownSec - dt);
        }
        // v127-pit148 Brake-First Obstacle Closing inside evade (`closingRateC >= 0.08 && uC < 0.55`):
        // Step 1 is ALWAYS Brake + Steer (`r2 = 0, l2 = 0.35..0.70` when `egoSpeed >= 0.22`, pure coast below `0.22`)!
        if (!depthInvalidEv && rawDiff <= 38.0 && hasEgoFieldEv && closingRateCEv >= 0.08 && uC < 0.55) {
          evadeObstacleBrakeActive = true;
          const avoidSevEv = clamp(Math.max((0.55 - uC) / 0.35, (closingRateCEv - 0.08) / 0.35), 0.0, 1.0);
          if (egoSpeed >= 0.22 && rollingForEvAvoidBrake && evadeFwdBrakeCooldownSec <= 0) {
            r2 = 0.0;
            l2 = Math.max(l2, clamp(0.42 + 0.43 * avoidSevEv, 0.42, 0.85));
          } else {
            r2 = 0.0;
            l2 = 0.0;
          }
          if (Math.abs(lx) < 0.45) {
            const openSideEvClose = (gpsAlignedActiveEv && !turnSideBlockedEv && gpsSteerEv !== null && Math.abs(gpsSteerEv) >= 0.15)
              ? (gpsSteerEv >= 0 ? 1 : -1)
              : ((Math.abs(target.xStar) >= 0.22)
                  ? (target.xStar >= 0 ? 1 : -1)
                  : (uR >= uL ? 1 : -1));
            lx = clamp(openSideEvClose * 0.62, -p.maxSteer, p.maxSteer);
          }
        }
        if (tag === "pos:evade_police_drive") {
          // Pit Stop 146 (#1052 v126-pit146): Off-asphalt / sidewalk / close-pillar throttle & wing discipline!
          if (offAsphaltEv || closeSideObstacleEv) {
            r2 = Math.min(r2, 0.48);
            if (minWingEv < 0.18 && (!hasEgoFieldEv || egoSpeed >= 0.28)) {
              r2 = Math.min(r2, 0.38);
            }
          } else if (straddlingCurbEv || laneStrongOffCenterEv) {
            r2 = Math.min(r2, 0.56);
          }
          // When completely off asphalt (`R=[0..0]`) while Stage-5 LanePerception points strongly back to the road
          // (`rightLaneX` >= 0.45 away), blend back toward the road unless that fender is blocked by a close pillar!
          if (offAsphaltEv && laneStrongOffCenterEv) {
            const roadReturnWingClear = rightLaneXEv < 0 ? (wingLREv ? wingLREv[0] : uL) : (wingLREv ? wingLREv[1] : uR);
            if (roadReturnWingClear >= 0.22) {
              const laneBackTarget = clamp(rightLaneXEv * 0.90, -p.maxSteer, p.maxSteer);
              lx = clamp(0.55 * lx + 0.45 * laneBackTarget, -p.maxSteer, p.maxSteer);
            }
          }
          // Fender/arcade-pillar protection: deflect away from close lower-wing obstacles (`< 0.35`, e.g. c03 t=62.77s
          // `lw[0]=0.07` concrete arcade pillar!) while keeping clean open-asphalt curb return unblocked!
          if (wingLREv && C && typeof C.applyLowerWingCornerGuard === "function") {
            const curbAsphaltDirEv = leftRoadMaxEv >= rightRoadMaxEv ? -1.0 : 1.0;
            const asphaltSideHoodEv = curbAsphaltDirEv < 0 ? uL : uR;
            const asphaltSideWingEv = curbAsphaltDirEv < 0 ? wingLREv[0] : wingLREv[1];
            const skipWingForOpenAsphaltReturn = Boolean(
              straddlingCurbEv &&
              (lx * curbAsphaltDirEv) > 0.20 &&
              asphaltSideHoodEv >= 0.65 &&
              asphaltSideWingEv >= 0.16
            );
            if (!skipWingForOpenAsphaltReturn) {
              lx = C.applyLowerWingCornerGuard(lx, wingLREv, p.maxSteer);
            }
          }
          // v127-pit148 (#1069) + v130-pit152 (#1087) Phase 1 Earlier High-Speed Trail-Braking in evade_police_drive:
          const evadeCornerApproach = Boolean(
            gpsConfEv >= 0.45 && (
              turnAheadEv >= 0.40 ||
              (rawFarSteerEv !== null && Math.abs(rawFarSteerEv) >= 0.45) ||
              (gpsSteerEv !== null && Math.abs(gpsSteerEv) >= 0.38) ||
              (hasEgoFieldEv && egoSpeed >= 0.36 && (
                turnAheadEv >= 0.32 ||
                (rawFarSteerEv !== null && Math.abs(rawFarSteerEv) >= 0.40) ||
                (gpsSteerEv !== null && Math.abs(gpsSteerEv) >= 0.34)
              ))
            )
          );
          if (evadeCornerApproach && hasEgoFieldEv && egoSpeed >= 0.34 && C && typeof C.canBrakeForward === "function" && C.canBrakeForward(obs) && evadeFwdBrakeCooldownSec <= 0) {
            const cornerUrgEv = clamp(
              Math.max(
                (turnAheadEv - 0.30) / 0.55,
                ((rawFarSteerEv !== null ? Math.abs(rawFarSteerEv) : 0.0) - 0.38) / 0.55,
                ((gpsSteerEv !== null ? Math.abs(gpsSteerEv) : 0.0) - 0.32) / 0.55
              ),
              0.0,
              1.0
            );
            r2 = 0.0;
            const evTrailL2 = egoSpeed >= 0.36
              ? clamp(0.42 + 0.18 * cornerUrgEv + Math.max(0.0, egoSpeed - 0.36) * 1.15, 0.42, 0.82)
              : clamp(0.32 + 0.16 * cornerUrgEv, 0.32, 0.52);
            l2 = Math.max(l2, evTrailL2);
          }
          if (gpsAlignedActiveEv && Math.abs(gpsSteerEv) >= 0.42 && egoSpeed >= 0.36) {
            r2 = Math.min(r2, 0.52);
          }
          // Pit Stop 128 (#1006 v119-pit128): Taper evade_police_drive throttle cleanly on upcoming turns
          // (`minimapTurnAhead >= 0.45` -> `r2 <= 0.52`) so 1★ chases NEVER blast `r2=0.92` past corners!
          if (gpsConfEv >= 0.45 && turnAheadEv >= 0.45) {
            r2 = Math.min(r2, 0.52);
          }
          // v62-stage5 (#735 Epoch 60 c06 276ft corner pole fix):
          // Even when opposite-sign nearSteer (+0.40) and farSteer (-1.00) cancel out |gpsSteerEv|,
          // strong lookahead (`minimapTurnAhead >= 0.80 && |minimapFarSteer| >= 0.65 && egoSpeed >= 0.34`)
          // tapers evade throttle to r2 <= 0.48 BEFORE entering the 90° intersection!
          if (gpsConfEv >= 0.45 && turnAheadEv >= 0.80 && rawFarSteerEv !== null && Math.abs(rawFarSteerEv) >= 0.65 && egoSpeed >= 0.34) {
            r2 = Math.min(r2, 0.48);
          }
          if (nearOpenPayNSprayEv) {
            r2 = Math.min(r2, 0.40);
          }
          if (riskProbEv >= 0.45 && egoSpeed >= 0.28) {
            r2 = Math.min(r2, 0.48);
          }
          if (egoSpeed > 0.45) {
            const hsCap = C && typeof C.computeHighSpeedLxCap === "function"
              ? C.computeHighSpeedLxCap(egoSpeed, 0.45, 0.78, 0.62, 0.40)
              : 0.50;
            const effHsCap = (gpsAlignedActiveEv && Math.abs(gpsSteerEv) >= 0.45 && egoSpeed < 0.55)
              ? Math.max(hsCap, 0.68)
              : hsCap;
            lx = clamp(lx, -effHsCap, effHsCap);
          }
        }

        // Pit Stop 95 (#886 E95 c02/c03 `「當警方在附近或遭其追捕時，無法進入給點顏色噴漆店。」`!):
        // GTA VI LOCKS Pay 'n' Spray doors during `1★+` police chase/nearby!
        // DO NOT run `pos:final_garage_homing` or slow down into a locked garage bay while `evade_police_drive` is active!
        // Keep escaping cleanly on open roads to shake `1★` FIRST; the millisecond `0★` clears,
        // `opt_a_toggle_shield` + `pos:final_garage_homing` turns straight into the wide-open garage bay!
        if (tag === "pos:evade_police_drive" && !depthInvalidEv && C && typeof C.hasStage5Chassis === "function" && C.hasStage5Chassis(obs) && typeof C.applyStage5DrivingChassis === "function") {
          const s5Ev = C.applyStage5DrivingChassis(obs, { lx: lx, r2: r2, l2: l2 }, {
            mode: "evade",
            maxSteer: p.maxSteer,
            uC: uC,
            egoSpeed: egoSpeed,
            hasEgoField: hasEgoFieldEv,
            xNav: gpsSteerEv,
            minimapConf: gpsConfEv,
            poleProx9: hasPole9Ev ? poleEvArr : null,
            R: R,
          });
          lx = s5Ev.lx;
          r2 = nearOpenPayNSprayEv ? Math.min(s5Ev.r2, 0.40) : s5Ev.r2;
          l2 = s5Ev.l2;
        }

        // Pit Stop 86 (#846 E86 c04 t=31..35s `123 ft -> 36 ft` past open Delgado & Sons Pay 'n' Spray bay!):
        // NEVER blast past a 90° GPS turn (`|nearSteer| >= 0.65` or `|route.steer4[0]| >= 0.65`) at `r2=0.92` (`mm>=11`)!
        // Cap `r2 <= 0.36` (and brake briefly `l2=0.32, r2=0` when `mm >= 11.0 && canBrakeForward`) + commit decisive
        // turn lock (`|lx| >= 0.62` when turn side is open `uSide >= 0.35`)!
        const s4ZeroEv = (obs.route && Array.isArray(obs.route.steer4) && obs.route.steer4.length > 0 && Number.isFinite(Number(obs.route.steer4[0])))
          ? clamp(Number(obs.route.steer4[0]), -1.0, 1.0)
          : 0.0;
        const nearOrS4Ev = (rawNearSteerEv !== null && Math.abs(rawNearSteerEv) >= Math.abs(s4ZeroEv))
          ? rawNearSteerEv
          : s4ZeroEv;
        if (tag === "pos:evade_police_drive" && gpsConfEv >= 0.45 && Math.abs(nearOrS4Ev) >= 0.65) {
          const turnSignEv90 = nearOrS4Ev >= 0 ? 1.0 : -1.0;
          const turnSideOpenEv = turnSignEv90 > 0 ? uR : uL;
          if (turnSideOpenEv >= 0.35 && uC >= 0.25 && !turnSideBlockedEv) {
            const commitMagEv = clamp(Math.max(Math.abs(lx), 0.62), 0.62, p.maxSteer);
            lx = turnSignEv90 * commitMagEv;
          }
          if (hasMmEvPre && mmEvPre >= 11.0 && C && typeof C.canBrakeForward === "function" && C.canBrakeForward(obs)) {
            r2 = 0.0;
            l2 = Math.max(l2, 0.32);
          } else {
            r2 = Math.min(r2, 0.36);
            l2 = 0.0;
          }
        }

        // Pit Stop 71 (#794 Fix #1): Real-Odometer Brake Gate inside evade_police_drive too!
        // Preserves active traffic/obstacle Brake-First (`evadeObstacleBrakeActive` / Stage-5 `l2 > 0` at `mm >= 3.5`).
        const evTrafficBrakedNow = Boolean(
          obs.traffic && (
            (obs.traffic.leadCar && obs.traffic.leadCar.present === true && Math.abs(Number(obs.traffic.leadCar.cx) || 0) <= 0.52 && Number(obs.traffic.leadCar.dist !== undefined ? obs.traffic.leadCar.dist : 1.0) < 0.45) ||
            (Array.isArray(obs.traffic.vehProx9) && obs.traffic.vehProx9.length === 9 && Math.max(Number(obs.traffic.vehProx9[3]) || 0, Number(obs.traffic.vehProx9[4]) || 0, Number(obs.traffic.vehProx9[5]) || 0) >= 0.48)
          )
        );
        if (l2 > 0.0 && !evadeObstacleBrakeActive && !evTrafficBrakedNow && C && typeof C.canBrakeForward === "function" && !C.canBrakeForward(obs)) {
          l2 = 0.0;
          const isSharpGpsTurnEv = gpsConfEv >= 0.45 && Math.abs(nearOrS4Ev) >= 0.65;
          r2 = Math.max(r2, (tag === "pos:final_garage_homing" || isSharpGpsTurnEv || nearOpenPayNSprayEv) ? 0.34 : 0.48);
        }

        // Pit Stop 93 Addendum (#880) + v132-pit157 (#1107 E156 c01 Anti-Theft Self-Driving EV under 1★!):
        // Immediately smash K6-clean `□` (`pos:smash_locked_window_exit`) across `s1` flickers to break out before autopilot delivers Jason to police!
        if (C && typeof C.detectAntiTheftTrapCarOcr === "function" && C.detectAntiTheftTrapCarOcr(obs)) {
          const stillTrappedEv = function (curO) {
            if (!curO || curO.s1 === "map") return false;
            if (curO.s1 === "in_vehicle") return true;
            if ((Number(curO.minimapGpsConf) || 0) >= 0.35) return true;
            if (curO.traffic && curO.traffic.egoCarVisible === true) return true;
            return false;
          };
          for (let swE = 0; swE < 3 && elapsed < bailoutElapsedCapSec && stillTrappedEv(ctx.obs); swE++) {
            let swEH = 0;
            while (swEH < 0.45 && elapsed < bailoutElapsedCapSec && stillTrappedEv(ctx.obs)) {
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["square"], stage: "qte_mash_square", tag: "pos:smash_locked_window_exit" };
              const sdtE = stepDt(ctx.obs);
              swEH += sdtE;
              elapsed += sdtE;
            }
            let swER = 0;
            while (swER < 0.25 && elapsed < bailoutElapsedCapSec && stillTrappedEv(ctx.obs)) {
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "qte_mash_square", tag: "pos:smash_locked_window_exit" };
              const sdtE2 = stepDt(ctx.obs);
              swER += sdtE2;
              elapsed += sdtE2;
            }
          }
          everInVehicle = false;
          return {
            ok: true,
            reason: "anti_theft_trap_escaped",
            antiTheftEscaped: true,
            mode: "on_foot",
            escaped: false,
            inVehicle: false,
            reverseEscapes: reverseCount,
            elapsed: elapsed,
          };
        }

        // Pit Stop 85 (#842 Fix 1 — Boat Rejection via minimapGeo inside evade_police_drive!)
        // + v156-pit183 (#1250): Guard against 1★ blue police-siren minimap flash saturation (`lc=0 <-> wA/wL/wR>=0.90`)
        // and dry-road driving proof (`rf>=0.14 || maxRoad9>=0.35`) so wanted street sedans NEVER false-bail!
        const mgEvB = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const mgEvBConf = mgEvB ? Number(mgEvB.landConf) : 0;
        const mgEvBWA = mgEvB ? (Number(mgEvB.waterAhead) || 0) : 0;
        const mgEvBWL = mgEvB ? (Number(mgEvB.waterLeft) || 0) : 0;
        const mgEvBWR = mgEvB ? (Number(mgEvB.waterRight) || 0) : 0;
        const mgEvBWaterSum = mgEvBWA + mgEvBWL + mgEvBWR;
        const mgEvBRoadAhead = mgEvB ? (Number(mgEvB.roadAhead) || 0) : 1.0;
        if (mgEvB && Number.isFinite(mgEvBConf) && mgEvBConf <= 0.01) {
          evadeZeroLandConfRecentSec = 4.0;
        } else if (evadeZeroLandConfRecentSec > 0) {
          evadeZeroLandConfRecentSec = Math.max(0, evadeZeroLandConfRecentSec - dt);
        }
        let maxRoad9EvB = 0;
        if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
          for (let ri = 0; ri < 9; ri++) {
            const rv = Number(obs.corridorRoad9[ri]) || 0;
            if (rv > maxRoad9EvB) maxRoad9EvB = rv;
          }
        }
        const hasRfEvB = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
        const rfEvB = hasRfEvB ? Number(obs.roadFrac) : 0.0;
        const dryRoadDrivingEvB = Boolean((hasRfEvB && rfEvB >= 0.14) || maxRoad9EvB >= 0.35);
        const blueSirenSatEvB = Boolean(mgEvBWA >= 0.95 && mgEvBWL >= 0.95 && mgEvBWR >= 0.90);
        const sirenFlashBoatSpoofEv = Boolean(
          evadeZeroLandConfRecentSec > 0 ||
          dryRoadDrivingEvB ||
          (blueSirenSatEvB && (!hasRfEvB || rfEvB >= 0.05))
        );
        if (!sirenFlashBoatSpoofEv && obs.s1 === "in_vehicle" && Number.isFinite(mgEvBConf) && mgEvBConf >= 0.30 && mgEvBWaterSum >= 1.35 && mgEvBRoadAhead <= 0.12) {
          evadeBoatMinimapGeoSec += dt;
          if (((evadeBoatMinimapGeoSec + 1e-6) >= 2.0 && (!hasMmEvPre || mmEvPre < 6.0)) || (evadeBoatMinimapGeoSec + 1e-6) >= 3.5) {
            evadeBoatMinimapGeoSec = 0;
            let ebT = 0;
            while (ebT < 0.35 && elapsed < bailoutElapsedCapSec) {
              const ebo = ctx.obs || {};
              if (ebo.s1 === "menu" || ebo.s1 === "map") break;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:boat_minimap_abandon",
              };
              const ebdt = stepDt(ctx.obs);
              ebT += ebdt;
              elapsed += ebdt;
            }
            everInVehicle = false;
            return {
              ok: true,
              reason: "boat_minimap_abandoned",
              mode: "on_foot",
              escaped: false,
              inVehicle: false,
              reverseEscapes: reverseCount,
              elapsed: elapsed,
            };
          }
        } else {
          evadeBoatMinimapGeoSec = 0;
        }

        // Pit Stop 71 + Pit Stop 72 + Pit Stop 85 (#842 Fix 2 — E85 c06/c07 `91s` Busted prevention!):
        // Under 1★ with a still-drivable car (`wantedLevel <= 1 && mm >= 0.20`), NEVER bail out on foot into cops
        // after just 2 cycles! Execute 4 full alternating high-torque reverse-ram (`l2=0.85, lx=±0.95`) + surge-ram
        // (`r2=0.85`) cycles (`>= 14.0s`) before EVER tapping △! Keep fast 2-cycle/5.5s bailout for truly dead/smoking
        // cars (`mm < 0.20`) or heavy `2★+` gunfire (`wantedLevel >= 2`).
        if (hasMmEvPre && mmEvPre < 1.2) {
          evadeMmWedgedSec += dt;
          const wantedLvNow = Number(obs.wantedLevel) || 0;
          const protectDrivable1Star = (wantedLvNow <= 1 && mmEvPre >= 0.20);
          const minCyclesForBail = (protectDrivable1Star || evadeBluePoliceActive) ? 4 : 2;
          const minStallForBail = protectDrivable1Star ? 14.0 : 5.5;
          const mmNeedAbandon =
            (evadeMmCycles >= minCyclesForBail && evadeMmTotalStallSec >= minStallForBail) ||
            (evadeMmCycles >= minCyclesForBail && (evadeMmWedgedSec + 1e-6) >= 2.4);
          if (mmNeedAbandon) {
            if (isUprightRunningWantedCarEvade(obs)) {
              yield buildBoxInRamEscapeAction(obs, dt);
              elapsed += dt;
              continue;
            }
            if (evadeBluePoliceActive && evBlueRev.count < 4) {
              // v199 P1 (E230 c16@4406): Under live blue police flash, escalate >= 4 full 2.8s opposite-lock
              // `evade_police_rev` cycles BEFORE ever permitting `abandon_stubborn_car_exit`!
              evBlueRev.count++;
              const oppSignMm = (Number(evBlueRev.lastSign) || 1) >= 0 ? -1.0 : 1.0;
              evBlueRev.lastSign = oppSignMm;
              reverseCount++;
              reverseSteer = oppSignMm * 0.90;
              reverseL2Mag = computeSafeEvadeRevL2(obs, 0.95);
              reverseLeftSec = Math.max(0, 2.8 - dt);
              evadeMmWedgedSec = 0;
              evadeMmTotalStallSec = 0;
              hcEv.zeroFlowSec = Math.min(hcEv.zeroFlowSec, 4.0);
              evadePrevWasBrake = true;
              const bevRevMm = readObsBevEv(obs);
              if (!evadeRevBudgetExhausted(bevRevMm)) {
                if (bevRevMm && bevRevMm.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
                  evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
                  if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
                  advanceEvadeRevWindow(dt, 0);
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
                  elapsed += dt;
                  continue;
                }
                advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
                yield {
                  lx: reverseSteer,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: reverseL2Mag,
                  buttons: [],
                  stage: "driving",
                  tag: "pos:evade_police_rev",
                };
                elapsed += dt;
                continue;
              }
              reverseLeftSec = 0;
            }
            evadeMmWedgedSec = 0;
            evadeMmTotalStallSec = 0;
            evBlueRev.count = 0;
            let abtMm = 0;
            while (abtMm < 0.35 && elapsed < bailoutElapsedCapSec) {
              const aObsMm = ctx.obs || {};
              if (aObsMm.s1 === "menu" || aObsMm.s1 === "map") break;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:abandon_stubborn_car_exit",
              };
              const adtMm = stepDt(ctx.obs);
              abtMm += adtMm;
              elapsed += adtMm;
            }
            everInVehicle = false;
            return {
              ok: true,
              reason: "vehicle_wedged_abandoned",
              abandonedWedgedCar: true,
              mode: "on_foot",
              escaped: false,
              inVehicle: false,
              reverseEscapes: reverseCount,
              elapsed: elapsed,
            };
          }
          if ((evadeMmWedgedSec + 1e-6) >= 2.4) {
            evadeMmWedgedSec = 0;
            evadeMmCycles++;
            const doFwdSurgeMm = evadePrevWasBrake || l2 > 0.05 || (evadeMmCycles % 2 === 0);
            if (doFwdSurgeMm) {
              evadeMmSurgeSteer = evadeMmCycles >= 2
                ? ((evadeMmCycles % 4 === 0) ? -0.95 : 0.95)
                : clamp(target.xStar * p.steerGain, -p.maxSteer, p.maxSteer);
              evadeMmSurgeLeftSec = Math.max(0, 1.8 - dt);
              evadePrevWasBrake = false;
              let surgeOutLx = evadeMmSurgeSteer;
              let surgeOutR2 = evadeMmCycles >= 2 ? 0.85 : 0.75;
              let surgeOutL2 = 0;
              let surgeTag = "pos:evade_police_surge_fwd";
              const bevSurgeEv = readObsBevEv(obs);
              const optHSurge = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
              if (bevSurgeEv && optHSurge && typeof optHSurge.computeFinalBevSafetyCBF === "function") {
                const cbfS = optHSurge.computeFinalBevSafetyCBF({
                  bev: bevSurgeEv, state: evadeCbfState, dt: dt,
                  hasEgoField: hasEgoFieldEv, egoSpeed: egoSpeed,
                  actLx: surgeOutLx, actR2: surgeOutR2, actL2: 0,
                  canBrakeFwd: false, fwdBrakeCooldownSec: evadeFwdBrakeCooldownSec, isExempt: false,
                });
                if (cbfS.applied) {
                  surgeOutLx = cbfS.lx; surgeOutR2 = cbfS.r2; surgeOutL2 = cbfS.l2;
                  if (cbfS.r2Cut || cbfS.braked) surgeTag = "pos:" + (cbfS.tag || "bev_cbf_r2_cut");
                }
                if (bevSurgeEv.cmdArcBlocked === true && Number.isFinite(Number(bevSurgeEv.cmdArcClearM)) && Number(bevSurgeEv.cmdArcClearM) < 2.25) {
                  surgeOutR2 = 0;
                  if (surgeTag === "pos:evade_police_surge_fwd") surgeTag = "pos:bev_cbf_r2_cut";
                }
                if (surgeOutL2 > 0.05) surgeOutR2 = 0;
                else if (surgeOutR2 > 0.05) surgeOutL2 = 0;
              }
              yield {
                lx: surgeOutLx,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: surgeOutR2,
                l2: surgeOutL2,
                buttons: [],
                stage: "driving",
                tag: surgeTag,
              };
              elapsed += dt;
              continue;
            } else {
              reverseCount++;
              reverseSteer = evadeMmCycles >= 2
                ? ((reverseCount % 2 === 0) ? 0.95 : -0.95)
                : (C && typeof C.computeAwayFromCloserHoodSteer === "function"
                  ? C.computeAwayFromCloserHoodSteer(uL, uR, D, (reverseCount % 2 === 0) ? 1 : -1)
                  : (uL < uR ? -0.80 : 0.80));
              reverseL2Mag = computeSafeEvadeRevL2(obs, evadeMmCycles >= 2 ? 0.85 : 0.72);
              reverseLeftSec = Math.max(0, 1.8 - dt);
              evadePrevWasBrake = true;
              const bevRevMm2 = readObsBevEv(obs);
              if (!evadeRevBudgetExhausted(bevRevMm2)) {
                if (bevRevMm2 && bevRevMm2.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
                  evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
                  if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
                  advanceEvadeRevWindow(dt, 0);
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
                  elapsed += dt;
                  continue;
                }
                advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
                yield {
                  lx: reverseSteer,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: reverseL2Mag,
                  buttons: [],
                  stage: "driving",
                  tag: "pos:evade_police_rev",
                };
                elapsed += dt;
                continue;
              }
              reverseLeftSec = 0;
            }
          }
        } else {
          evadeMmWedgedSec = 0;
        }

        // Detect roadblock / cruiser pin: low motion (< pinnedMotionMax), low V3.3 egoSpeed (< 0.12 even with siren motion=1.44!),
        // OR Pit Stop 41 Bonus (Epoch 41 live_t7m35s.jpg -> 死亡 Jersey-barrier burnout pin):
        // smoke-proof 30fps-in-54Hz-safe `evadeBurnoutPinSec` (`rawDiff < 2.2 && motion < 4.5` at `r2 >= 0.35`, reset with 0.65s grace
        // on any single moving frame `rawDiff >= 3.2 || motion >= 5.5` -> fires L2=0.95 reverse at 2.2s even if wheelspin spoofs egoSpeed=0.43!).
        const hasRawDiffFieldEv = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        if (hasRawDiffFieldEv && (rawDiff >= 3.2 || motion >= 5.5)) {
          evadeBurnoutPinSec = 0;
          evadeMoveGraceSec = 0.65;
        } else if (evadeMoveGraceSec > 0) {
          evadeMoveGraceSec = Math.max(0, evadeMoveGraceSec - dt);
        }
        if (hasRawDiffFieldEv && r2 >= 0.35 && l2 < 0.20 && rawDiff < 2.2 && motion < 4.5 && evadeMoveGraceSec <= 0 && reverseCooldownSec <= 0) {
          evadeBurnoutPinSec += dt;
        } else if (r2 < 0.35 || l2 >= 0.20 || reverseCooldownSec > 0) {
          evadeBurnoutPinSec = 0;
        }
        // Pit Stop 68 (#783): Police-Flash-Immune Wedged Vehicle Unstuck & Abandon inside evade_police_sf too!
        // When 1★ blue/red flashing minimap spoofs minimapDiff=2.1..5.3 while flowMagMean < 0.016 for >= 6.0s
        // (and after >= 2 failed reverse escapes), K6-clean △ exit (`pos:abandon_stubborn_car_exit`) so Jason leaves
        // a planter-wedged vehicle instead of looping evade_police_rev for minutes!
        const hasFlowEv = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowEv = hasFlowEv ? Number(obs.flowMagMean) : 99.0;
        const hasMmEv = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmEv = hasMmEv ? Number(obs.minimapDiff) : 99.0;
        if (hasFlowEv && flowEv >= 0.025) {
          evadeFlashWedgedSec = 0;
          evadeWedgedMoveSec += dt;
          if (evadeWedgedMoveSec >= 2.0) evadeWedgedFails = 0;
        } else {
          evadeWedgedMoveSec = 0;
        }
        const evadeFlashWedgedCond = Boolean(
          hasFlowEv && flowEv < 0.016 &&
          ((hasMmEv && mmEv < 6.0) || (hasRawDiffFieldEv && rawDiff < 2.2)) &&
          r2 >= 0.10 && l2 < 0.20
        );
        let evadeFlashWedgedTrig = false;
        if (evadeFlashWedgedCond) {
          evadeFlashWedgedSec += dt;
          if ((evadeFlashWedgedSec + 1e-6) >= 6.0) {
            evadeFlashWedgedSec = 0;
            if (evadeWedgedFails >= 2) {
              if (isUprightRunningWantedCarEvade(obs)) {
                yield buildBoxInRamEscapeAction(obs, dt);
                elapsed += dt;
                continue;
              }
              if (evadeBluePoliceActive && evBlueRev.count < 4) {
                // v199 P1 (E230 c16@4406): Under live blue police flash, escalate >= 4 full 2.8s opposite-lock
                // `evade_police_rev` cycles BEFORE ever permitting `abandon_stubborn_car_exit`!
                evBlueRev.count++;
                const oppSignFl = (Number(evBlueRev.lastSign) || 1) >= 0 ? -1.0 : 1.0;
                evBlueRev.lastSign = oppSignFl;
                reverseCount++;
                reverseSteer = oppSignFl * 0.90;
                reverseL2Mag = computeSafeEvadeRevL2(obs, 0.95);
                reverseLeftSec = Math.max(0, 2.8 - dt);
                evadeMmWedgedSec = 0;
                hcEv.zeroFlowSec = Math.min(hcEv.zeroFlowSec, 4.0);
                evadePrevWasBrake = true;
                const bevRevFl = readObsBevEv(obs);
                if (!evadeRevBudgetExhausted(bevRevFl)) {
                  if (bevRevFl && bevRevFl.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
                    evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
                    if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
                    advanceEvadeRevWindow(dt, 0);
                    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
                    elapsed += dt;
                    continue;
                  }
                  advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
                  yield {
                    lx: reverseSteer,
                    ly: 0,
                    rx: 0,
                    ry: 0,
                    r2: 0,
                    l2: reverseL2Mag,
                    buttons: [],
                    stage: "driving",
                    tag: "pos:evade_police_rev",
                  };
                  elapsed += dt;
                  continue;
                }
                reverseLeftSec = 0;
              }
              evBlueRev.count = 0;
              let abtEv = 0;
              while (abtEv < 0.35 && elapsed < bailoutElapsedCapSec) {
                const aObsEv = ctx.obs || {};
                if (aObsEv.s1 === "menu" || aObsEv.s1 === "map") break;
                yield {
                  lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                  buttons: ["triangle"],
                  stage: "door_prompt_triangle",
                  tag: "pos:abandon_stubborn_car_exit",
                };
                const adtEv = stepDt(ctx.obs);
                abtEv += adtEv;
                elapsed += adtEv;
              }
              everInVehicle = false;
              return {
                ok: true,
                reason: "vehicle_wedged_abandoned",
                abandonedWedgedCar: true,
                mode: "on_foot",
                escaped: false,
                inVehicle: false,
                reverseEscapes: reverseCount,
                elapsed: elapsed,
              };
            }
            evadeWedgedFails++;
            evadeFlashWedgedTrig = true;
          }
        } else if (!evadeFlashWedgedCond && (!hasFlowEv || flowEv >= 0.020)) {
          evadeFlashWedgedSec = 0;
        }

        // v146-pit173 (#1187 E173 c08->c09 41s High-Centered Planter Curb Trap -> 死亡):
        // Shared optical-flow high-centered vehicle tracker across `opt_a_toggle_shield <-> evade_police_sf`:
        // Immune to 1★/gunfire `minimapDiff` spikes (`2.7..43.5`), brief single-frame gunshot flow jitters (requires
        // `1.2s` sustained roll `flow >= 0.026` to clear), AND 4-second `evade_police_sf` re-entry resets!
        // Always requires `>= 1` failed unstuck attempt (`hcEv.failedUnstucks >= 1`) and excludes dark-night
        // open-road cruising (`uC >= 0.55 && mm >= 2.2 && flow >= 0.012 && failedUnstucks === 0`) so healthy chases
        // NEVER false-bail!
        const nightOpenRollEv = Boolean(
          hcEv.failedUnstucks === 0 &&
          uC >= 0.55 && Math.min(uL, uR) >= 0.45 &&
          hasMmEv && mmEv >= 2.2 &&
          hasFlowEv && flowEv >= 0.012
        );
        // v153-pit180b (#1231 E173 c09): Gate `hcHighSpeedMmEv` on `flowEv >= 0.018` so 1★ red/blue minimap flash
        // spoofs (`mmd>=10, flow=0.004..0.012`) on a high-centered curb NEVER reset `hcEv`!
        // v160-pit187 (#1284 E187 c08->c09 0.20mi silver `貝飛特 XLS` free-driving abandon cure!):
        // After cleanly backing off a palm tree (`failedUnstucks >= 2`), 8.2s of 40–50 mph driving (`mm=8..21, mot=10..54,
        // fl=0.015..0.035`) reached `0.60s` (`fl>=0.026`) and `0.89s` (`mm>=8 & mot>=10 & fl>=0.015`) — vs `0.03s` / `0.13s`
        // on `E173 c09` high-centered curb (6.8×–20× margin!). Reset `hcEv` once `fastRollResetSec >= 0.55s` so free rolling
        // vehicles NEVER false-bail while `E173 c09` curb traps STILL abandon cleanly at `f=676`!
        // v164-pit192 (#1315 E192 c03/c04 storefront tire-smoke wedge): Gate `flowEv >= 0.026` on
        // `(!hasMmEv || mmEv >= 2.5) && motion >= 2.0` so stationary wheelspin tire smoke (`mm=0, mot=0.2`) NEVER
        // wipes `hcEv`, AND accumulate `hcEv.zeroFlowSec` during frozen wheelspin (`mm<0.8 && mot<1.5`)!
        // v180-no-suicide-bailout-and-curb-rev-cure (#1515): Symmetric highway-breakout reset & mid-roll bailout veto!
        const hcFastMotionRollEv = Boolean(
          (hasFlowEv && flowEv >= 0.026 && (!hasMmEv || mmEv >= 2.5) && motion >= 2.0) ||
          (hasMmEv && mmEv >= 8.0 && motion >= 10.0 && (!hasFlowEv || flowEv >= 0.015)) ||
          (hasMmEv && mmEv >= 10.0 && motion >= 5.0 && hasFlowEv && flowEv >= 0.018)
        );
        const hcFrozenWheelspinEv = Boolean(
          hasFlowEv &&
          flowEv >= 0.018 &&
          (flowEv >= 0.022 || hcEv.failedUnstucks >= 1) &&
          hasMmEv &&
          mmEv < 0.8 &&
          motion < 1.5 &&
          (r2 >= 0.18 || l2 >= 0.45)
        );
        if (hcFastMotionRollEv) {
          hcFastRollEvSec += dt;
        } else {
          hcFastRollEvSec = Math.max(0, hcFastRollEvSec - dt * 0.5);
        }
        const activelyRollingEvNow = Boolean(
          (hasMmEv && mmEv >= 6.0 && motion >= 4.5 && (!hasFlowEv || flowEv >= 0.016)) ||
          hcFastRollEvSec >= 0.20
        );
        const hcHighSpeedMmEv = Boolean(hasMmEv && mmEv >= 10.0 && (!hasFlowEv || flowEv >= 0.018));
        if (hcFastMotionRollEv || hcHighSpeedMmEv || nightOpenRollEv) {
          hcEv.moveResetSec += dt;
          if (hcEv.moveResetSec >= 1.2 || hcFastRollEvSec >= 0.40) {
            hcEv.zeroFlowSec = 0;
            hcEv.failedUnstucks = 0;
            hcEv.moveResetSec = 0;
            hcFastRollEvSec = 0;
            hcEv.evadeInterrupted = false;
            evBlueRev.count = 0;
          }
        } else if ((hasFlowEv && flowEv < 0.018 && r2 >= 0.12 && l2 < 0.20) || hcFrozenWheelspinEv) {
          hcEv.moveResetSec = Math.max(0, hcEv.moveResetSec - dt * 0.5);
          hcEv.zeroFlowSec += dt;
          if (
            !activelyRollingEvNow &&
            (
              ((hcEv.zeroFlowSec + 1e-6) >= 12.5 && hcEv.failedUnstucks >= 1) ||
              ((hcEv.zeroFlowSec + 1e-6) >= 10.5 && hcEv.failedUnstucks >= 2)
            )
          ) {
            if (isUprightRunningWantedCarEvade(obs)) {
              yield buildBoxInRamEscapeAction(obs, dt);
              elapsed += dt;
              continue;
            }
            if (evadeBluePoliceActive && evBlueRev.count < 4) {
              // v199 P1 (E230 c16@4406 -> c18_incident_busted `-93s`!):
              // Under live blue police flash (`wA>=0.90 && (wL>=0.70 || wR>=0.70)` or latched
              // `__INVEH_POLICE_BLUE_FLASH_SEC__ > 0`), NEVER press `triangle` into cops after 1-2 short reverses!
              // Escalate to >= 4 full 2.8s opposite-lock `|lx|=0.90` `evade_police_rev` cycles first, preserving
              // Pit Stop 68/180 last-resort escape only after all 4 cycles genuinely fail!
              evBlueRev.count++;
              const oppSignHc = (Number(evBlueRev.lastSign) || 1) >= 0 ? -1.0 : 1.0;
              evBlueRev.lastSign = oppSignHc;
              reverseCount++;
              reverseSteer = oppSignHc * 0.90;
              reverseL2Mag = computeSafeEvadeRevL2(obs, 0.95);
              reverseLeftSec = Math.max(0, 2.8 - dt);
              hcEv.zeroFlowSec = Math.min(hcEv.zeroFlowSec, 4.0);
              pinnedSec = 0;
              evadeBurnoutPinSec = 0;
              evadeZeroPedalPinSec = 0;
              evadeFlashWedgedSec = 0;
              evadeMmWedgedSec = 0;
              evadePrevWasBrake = true;
              const bevRevHc = readObsBevEv(obs);
              if (!evadeRevBudgetExhausted(bevRevHc)) {
                if (bevRevHc && bevRevHc.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
                  evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
                  if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
                  advanceEvadeRevWindow(dt, 0);
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
                  elapsed += dt;
                  continue;
                }
                advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
                yield {
                  lx: reverseSteer,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: reverseL2Mag,
                  buttons: [],
                  stage: "driving",
                  tag: "pos:evade_police_rev",
                };
                elapsed += dt;
                continue;
              }
              reverseLeftSec = 0;
            }
            hcEv.zeroFlowSec = 0;
            hcEv.failedUnstucks = 0;
            hcEv.moveResetSec = 0;
            hcFastRollEvSec = 0;
            hcEv.evadeInterrupted = false;
            evBlueRev.count = 0;
            let abtHcEv = 0;
            while (abtHcEv < 0.35 && elapsed < bailoutElapsedCapSec) {
              const aObsHc = ctx.obs || {};
              if (aObsHc.s1 === "menu" || aObsHc.s1 === "map") break;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:abandon_stubborn_car_exit",
              };
              const adtHc = stepDt(ctx.obs);
              abtHcEv += adtHc;
              elapsed += adtHc;
            }
            everInVehicle = false;
            return {
              ok: true,
              reason: "vehicle_wedged_abandoned",
              abandonedWedgedCar: true,
              highCenteredAbandoned: true,
              mode: "on_foot",
              escaped: false,
              inVehicle: false,
              reverseEscapes: reverseCount,
              elapsed: elapsed,
            };
          }
        } else if (!hasFlowEv && hasMmEv && mmEv >= 2.5) {
          hcEv.moveResetSec += dt;
          if (hcEv.moveResetSec >= 1.2) {
            hcEv.zeroFlowSec = 0;
            hcEv.failedUnstucks = 0;
          }
        } else {
          hcEv.moveResetSec = Math.max(0, hcEv.moveResetSec - dt * 0.25);
        }

        // v140-pit165 (#1138 E165 c06 f=2367..2491 `in_combat` police cruiser block `r2=0, l2=0` paralysis cure!)
        // + v170-pit198 (#1364 E198 c07 f=1110..1245 3★ flashing minimap + Stage-5 brake hold dead-stop cure!):
        // When Stage-5 ACC / obstacle clamp zeroes forward throttle (`r2 < 0.25`) while dead-stopped:
        //   1) Classical zero-pedal pin (`l2 < 0.20 && mmEv < 1.5`), OR
        //   2) Dead-stop optical-flow pin (`flowEv < 0.018 && (motion < 4.5 || rawFrameDiff < 1.5) && mmEv < 5.5`),
        //      EVEN WHILE 3★ minimap flashes (`mm=2.2..4.3`) and Stage-5 pulses brake (`l2=0.35..0.76`)!
        // Accumulate `evadeZeroPedalPinSec` and fire crisp `l2=0.95` `pos:evade_police_rev` at `>= 0.65s`!
        const hasRfdEv = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        const rfdEv = hasRfdEv ? Number(obs.rawFrameDiff) : 99.0;
        const frontBlockedForZeroPinEv = Boolean(
          uC < 0.48 ||
          (Number(obs.pillarCenterProx) || 0) >= 0.55 ||
          l2 >= 0.20 ||
          r2 < 0.25
        );
        const deadStopKinEv = Boolean(
          frontBlockedForZeroPinEv &&
          hasFlowEv &&
          flowEv < 0.018 &&
          (motion < 4.5 || (hasRfdEv && rfdEv < 1.5)) &&
          (!hasMmEv || mmEv < 5.5)
        );
        const zeroPedalPinCondEv = Boolean(
          reverseCooldownSec <= 0 &&
          (
            (r2 < 0.25 && l2 < 0.20 && ((hasMmEv && mmEv < 1.5) || (!hasMmEv && motion < 2.2))) ||
            deadStopKinEv
          )
        );
        if (zeroPedalPinCondEv) {
          evadeZeroPedalPinSec += dt;
        } else if (
          reverseCooldownSec > 0 ||
          (hasMmEv && mmEv >= 5.5) ||
          (hasFlowEv && flowEv >= 0.022 && (!hasMmEv || mmEv >= 2.5)) ||
          (!hasFlowEv && hasMmEv && mmEv >= 2.5) ||
          (!frontBlockedForZeroPinEv && r2 >= 0.35)
        ) {
          evadeZeroPedalPinSec = 0;
        }
        const zeroPedalPinTrigEv = (evadeZeroPedalPinSec + 1e-6) >= 0.65;

        const lowEgoPin = hasEgoFieldEv && egoSpeed < 0.12 && motion < 2.8;
        const effPinnedTriggerSec = lowEgoPin ? Math.min(p.pinnedTriggerSec, 1.2) : p.pinnedTriggerSec;
        const burnoutTriggeredEv = (evadeBurnoutPinSec + 1e-6) >= 2.2;
        if ((evadeFlashWedgedTrig || zeroPedalPinTrigEv || (r2 >= 0.30 && l2 < 0.20 && (motion < p.pinnedMotionMax || lowEgoPin || burnoutTriggeredEv))) && reverseCooldownSec <= 0) {
          if (motion < p.pinnedMotionMax || lowEgoPin) pinnedSec += dt;
          if (pinnedSec >= effPinnedTriggerSec || burnoutTriggeredEv || evadeFlashWedgedTrig || zeroPedalPinTrigEv) {
            pinnedSec = 0;
            evadeBurnoutPinSec = 0;
            evadeZeroPedalPinSec = 0;
            reverseCount++;
            if (evadeFlashWedgedCond && !evadeFlashWedgedTrig) evadeWedgedFails++;
            reverseSteer = C && typeof C.computeAwayFromCloserHoodSteer === "function"
              ? C.computeAwayFromCloserHoodSteer(uL, uR, D, (reverseCount % 2 === 0) ? 1 : -1)
              : (uL < uR ? -0.80 : 0.80);
            reverseL2Mag = computeSafeEvadeRevL2(obs, 0.95);
            reverseLeftSec = Math.max(0, p.pinnedReverseSec - dt);
            if (reverseLeftSec <= 0) reverseCooldownSec = p.pinnedCooldownSec;
            evadePrevWasBrake = true;
            const bevRevPin = readObsBevEv(obs);
            if (!evadeRevBudgetExhausted(bevRevPin)) {
              if (bevRevPin && bevRevPin.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
                evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
                if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
                advanceEvadeRevWindow(dt, 0);
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
                elapsed += dt;
                continue;
              }
              advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
              yield {
                lx: reverseSteer,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: reverseL2Mag,
                buttons: [],
                stage: "driving",
                tag: "pos:evade_police_rev",
              };
              elapsed += dt;
              continue;
            }
            reverseLeftSec = 0;
          }
        } else {
          pinnedSec = 0;
        }

        // Pit Stop 93 (#879 E93 c03 `0.12 mi` K5 false-reset cure!):
        // Toggle `pos:evade_police_drive` <-> `pos:evade_police_drive_b` every `12.0s` ONLY when genuinely moving
        // (`minimapDiff >= 2.0`, or `motion >= 2.0` if `minimapDiff` omitted), keeping a constant tag when stalled
        // (`mm < 2.0`) so real stalls stay K5-protected!
        const activelyMovingEvNow = hasMmEvPre ? (mmEvPre >= 2.0) : (motion >= 2.0);
        if (tag === "pos:evade_police_drive" && activelyMovingEvNow) {
          evadeActiveMovingTagSec += dt;
          if ((evadeActiveMovingTagSec + 1e-6) >= 12.0) {
            evadeActiveMovingTagSec = 0;
            evadeActiveTagPhase = 1 - evadeActiveTagPhase;
          }
          if (evadeActiveTagPhase === 1) {
            tag = "pos:evade_police_drive_b";
          }
        } else if (!activelyMovingEvNow) {
          evadeActiveMovingTagSec = 0;
        }

        // Pit Stop 121 (#981 v114-pit121 E121 c04): Route `evade_police_drive` / `evade_police_swerve` through
        // `applySteeringDynamics` so 1★ police chases stay smooth & controllable (`2.6/s` cruise / `7.5/s` swerve emergency)
        // instead of 1.54..2.00/s steering snaps into poles/cops!
        if (evadeSteerDynState && C && typeof C.applySteeringDynamics === "function") {
          const evadeEmergencyNow = Boolean(
            tag === "pos:evade_police_swerve" ||
            uC < 0.28 ||
            (hasPole9Ev && Number(obs.poleProx9[4]) >= 0.65) ||
            (Number(obs.pillarCenterProx) || 0) >= 0.68
          );
          const maxR9EvSharp = roadInfo.hasRoad9 ? Math.max(...R) : 1.0;
          const nightBlindSharpEv = Boolean(
            roadInfo.hasRoad9 && maxR9EvSharp < 0.08 &&
            gpsConfEv >= 0.70 && turnAheadEv >= 0.45 &&
            Math.abs(nearOrS4Ev) >= 0.40 && uC >= 0.45
          );
          const evadeSharpTurn = Boolean(
            Math.abs(lx) >= 0.55 ||
            (gpsConfEv >= 0.45 && Math.abs(nearOrS4Ev) >= 0.65) ||
            turnAheadEv >= 0.65 ||
            nightBlindSharpEv
          );
          lx = C.applySteeringDynamics(evadeSteerDynState, lx, egoSpeed, dt, {
            isHoming: false,
            emergency: evadeEmergencyNow,
            intentionalSharpTurn: evadeSharpTurn,
            trailBrakeTurnIn: Boolean(l2 >= 0.28 && evadeSharpTurn),
            speedKv: 2.4,
            enableFlowYawDamp: C.ENABLE_VISUAL_GYRO_DAMP,
            flowYawRate: obs.flowYawRate,
            maxSteer: p.maxSteer,
          });
        }

        // v127-pit148 (#1069 Phase 2 Apex Throttle Cap + Phase 3 Exit Smooth Acceleration in evade_police_drive):
        // NEVER full-throttle (`r2 = 0.85+`) while turning (`|lx| >= 0.28 || |nearSteer| >= 0.35`) even under 1-2★ chase!
        // v168-pit196 (#1344 E196 c02 `0.68 mi` Rebla GTS raised plaza curb -> 3★ death): Exempt low-speed / dead-stop
        // curb launches (`mm < 4.5 && uC >= 0.55`, `flow < 0.018 && uC >= 0.50`, or `motion < 1.5`) from `evApexCap`
        // (matching `opt_a_toggle_shield.js:3337`) so climbing a 10cm curb NEVER gets crushed to `r2 = 0.22`!
        const isDeadStopLaunchEv = Boolean(
          (hasMmEv && mmEv < 4.5 && uC >= 0.55) ||
          (hasFlowEv && flowEv < 0.018 && uC >= 0.50) ||
          motion < 1.5
        );
        if (tag !== "pos:evade_police_swerve" && l2 <= 0.05 && !isDeadStopLaunchEv) {
          if (C && typeof C.computeCornerApexR2Cap === "function") {
            const evApexCap = C.computeCornerApexR2Cap(lx, nearOrS4Ev, gpsConfEv);
            if (evApexCap < 1.0) {
              r2 = Math.min(r2, evApexCap);
            } else if (Math.abs(lx) >= 0.22 || (gpsConfEv >= 0.45 && gpsSteerEv !== null && Math.abs(gpsSteerEv) >= 0.22)) {
              // Phase 3: Smooth unwind acceleration before returning to full open-asphalt escape throttle
              r2 = Math.min(r2, 0.58);
            }
          }
        }

        // FSM v225c (#2276 P0 — c03 `evade_police_sf` MPC+CBF unification!):
        // Route live BEV `evade_police_drive` directly through `unified_lattice_mpc` (when 112x64 grid or V3.7
        // `fwdArcClearM` is present) BEFORE the un-bypassable final BEV CBF so police evasion NEVER blasts
        // `r2=0.92` into `<5.5m` blocked arcs or slams blind reverse `L2=0.95`!
        const bevEvPreMpc = readObsBevEv(obs);
        // FSM v230h (#2473 P0 #2 — E305 c04 `絕緻 茜影` `$1,530` @ `0.19 mi` Palm-Tree Nose-Wedge -> BUSTED cure!):
        // When live BEV confirms our nose is wedged (`bfc <= 2.25m`, `cmdArcBlocked && cmd <= 2.25m`, `wallPinZeroMotion`,
        // or zero forward displacement `flow < 0.009` while pressing `r2` / stopped) AND rear is open (`revCl >= 2.0m`),
        // immediately launch a clean `2.0s` `pos:evade_police_rev` (`l2 <= 0.34`, respecting `2.50s` / `3.90s/15s` caps!)
        // within `1.0s` instead of ramming forward 15s into a palm tree until busted!
        if (inVehicleNow && bevEvPreMpc) {
          const bfcEvW = Number.isFinite(Number(bevEvPreMpc.bestFwdClearM)) ? Number(bevEvPreMpc.bestFwdClearM) : 99.0;
          const cmdEvW = Number.isFinite(Number(bevEvPreMpc.cmdArcClearM)) ? Number(bevEvPreMpc.cmdArcClearM) : 99.0;
          const revEvW = Number.isFinite(Number(bevEvPreMpc.bestRevClearM)) ? Number(bevEvPreMpc.bestRevClearM) : 0.0;
          const noseBlockedEvW = Boolean(
            bfcEvW <= 2.25 ||
            (bevEvPreMpc.cmdArcBlocked === true && cmdEvW <= 2.25) ||
            bevEvPreMpc.wallPinZeroMotion === true ||
            (r2 >= 0.18 && hasFlowEv && flowEv < 0.008 && (!hasMmEv || mmEv < 1.2))
          );
          const physStalledEvW = Boolean(
            (!hasFlowEv || flowEv < 0.009) &&
            (!hasMmEv || mmEv < 1.5 || cmdEvW <= 1.25 || bfcEvW <= 1.25)
          );
          if (noseBlockedEvW && physStalledEvW && revEvW >= 2.0 && reverseCooldownSec <= 0) {
            evadeBevNoseWedgeSec += dt;
          } else if ((hasFlowEv && flowEv >= 0.014 && (!hasMmEv || mmEv >= 2.5)) || bfcEvW >= 5.5 && bevEvPreMpc.cmdArcBlocked !== true) {
            evadeBevNoseWedgeSec = 0;
          } else {
            evadeBevNoseWedgeSec = Math.max(0, evadeBevNoseWedgeSec - dt * 0.5);
          }
          if ((evadeBevNoseWedgeSec + 1e-6) >= 1.0 && revEvW >= 2.0 && !evadeRevBudgetExhausted(bevEvPreMpc)) {
            evadeBevNoseWedgeSec = 0;
            reverseCount++;
            const lClW = Number.isFinite(Number(bevEvPreMpc.leftClearM)) ? Number(bevEvPreMpc.leftClearM) : 0.0;
            const rClW = Number.isFinite(Number(bevEvPreMpc.rightClearM)) ? Number(bevEvPreMpc.rightClearM) : 0.0;
            reverseSteer = Math.abs(rClW - lClW) >= 0.75 ? (rClW > lClW ? -0.85 : 0.85) : ((reverseCount % 2 === 0) ? 0.85 : -0.85);
            reverseL2Mag = computeSafeEvadeRevL2(obs, 0.34);
            reverseLeftSec = Math.max(0, 2.0 - dt);
            pinnedSec = 0;
            evadeBurnoutPinSec = 0;
            evadeZeroPedalPinSec = 0;
            evadePrevWasBrake = true;
            if (bevEvPreMpc.bev3dVoxelActive === true && !evadeRearPeekDone && canEmitEvadeR3RearPeek()) {
              evadeRearPeekLeftSec = Math.max(0, 0.45 - dt);
              if (evadeRearPeekLeftSec <= 0) evadeRearPeekDone = true;
              advanceEvadeRevWindow(dt, 0);
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["r3"], stage: "driving", tag: "pos:evade_rear_peek_r3" };
              elapsed += dt;
              continue;
            }
            advanceEvadeRevWindow(dt, reverseL2Mag > 0.05 ? dt : 0);
            yield {
              lx: reverseSteer,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: 0,
              l2: reverseL2Mag,
              buttons: [],
              stage: "driving",
              tag: "pos:evade_police_rev",
            };
            elapsed += dt;
            continue;
          }
        } else {
          evadeBevNoseWedgeSec = 0;
        }
        let evadeMpcButtons = [];
        let evadeMpcRevExempt = false;
        if (
          inVehicleNow &&
          bevEvPreMpc &&
          MPC_EV &&
          typeof MPC_EV.planLatticeMPC === "function" &&
          evadeMpcState
        ) {
          const evMpcGrid = typeof MPC_EV.extractGrid === "function" ? MPC_EV.extractGrid(bevEvPreMpc) : null;
          const evMpcV37Summary = Boolean(
            bevEvPreMpc.bev3dVoxelActive === true &&
            Array.isArray(bevEvPreMpc.fwdArcClearM) &&
            bevEvPreMpc.fwdArcClearM.length >= 7 &&
            (/^(3\.[6-9]|[4-9]\.)/).test(String(bevEvPreMpc.bevSubVersion || ""))
          );
          if (evMpcGrid !== null || evMpcV37Summary) {
            const evRevWinNow = getEvadeRevWinCumSec();
            const cbfEvPre = globalThis.__FSM_BEV_CBF__;
            const stEvPre = (cbfEvPre && typeof cbfEvPre.getSharedRevWindowState === "function")
              ? cbfEvPre.getSharedRevWindowState()
              : evadeRevWinGlobal;
            const evMpcOut = MPC_EV.planLatticeMPC(
              Object.assign({}, obs, {
                dt: dt,
                targetSteer: clamp(lx, -1.0, 1.0),
                extRevWinSec: evRevWinNow,
                extRevBurstSec: Number(stEvPre && stEvPre.burstSec) || 0.0,
                extRevCooldownSec: Number(stEvPre && stEvPre.burstCooldownSec) || 0.0,
              }),
              evadeMpcState,
              { vCruiseMps: 18.0, maxCruiseStepLx: 0.16, maxRevL2: 0.34, enableRearPeek: canEmitEvadeR3RearPeek(), wantedActive: true }
            );
            const evMpcTag = String(evMpcOut && evMpcOut.tag ? evMpcOut.tag : "");
            if (evMpcTag && evMpcTag.indexOf("pos:mpc_reset:") !== 0) {
              lx = clamp(Number(evMpcOut.lx) || 0.0, -1.0, 1.0);
              r2 = clamp(Number(evMpcOut.r2) || 0.0, 0.0, 1.0);
              l2 = clamp(Number(evMpcOut.l2) || 0.0, 0.0, 1.0);
              evadeMpcButtons = Array.isArray(evMpcOut.buttons) ? evMpcOut.buttons.slice() : [];
              evadeMpcRevExempt = Boolean(
                evMpcTag === "pos:mpc_rear_peek" ||
                evMpcTag === "pos:mpc_gentle_reverse" ||
                evMpcTag === "pos:mpc_garage_rev_escape" ||
                evMpcTag === "pos:mpc_rev_stop" ||
                evMpcTag === "pos:mpc_rev_brake"
              );
              if (evMpcTag === "pos:mpc_rear_peek") tag = "pos:evade_rear_peek_r3";
              else if (evadeMpcRevExempt) tag = "pos:evade_police_rev";
            }
          }
        }

        // FSM v221 (#2144) + FSM v225c (#2276): Final-Stage BEV-First Hard Safety Envelope (CBF) inside `evade_police_drive`!
        let evadeCbfR2Cap = 1.0;
        const optHelpersEv = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
        if (optHelpersEv && typeof optHelpersEv.computeFinalBevSafetyCBF === "function") {
          const bevEv = bevEvPreMpc;
          const hasEgoEvCbf = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
          const canBrakeFwdEv = Boolean(
            (!hasMmEv || mmEv >= 3.0) &&
            motion >= 2.5 &&
            (
              (!hasFlowEv || flowEv >= 0.012) ||
              (hasMmEv && mmEv >= 5.0 && egoSpeed >= 0.14 && flowEv >= 0.006)
            )
          );
          const cbfEvOut = optHelpersEv.computeFinalBevSafetyCBF({
            bev: bevEv,
            state: evadeCbfState,
            dt: dt,
            hasEgoField: hasEgoEvCbf,
            egoSpeed: egoSpeed,
            actLx: lx,
            actR2: r2,
            actL2: l2,
            canBrakeFwd: canBrakeFwdEv,
            fwdBrakeCooldownSec: evadeFwdBrakeCooldownSec,
            isExempt: Boolean(evadeMpcRevExempt || s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_water"),
            hardResetState: Boolean(s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_water"),
          });
          evadeCbfR2Cap = cbfEvOut.r2Cap;
          if (cbfEvOut.applied) {
            if (cbfEvOut.steerOverridden) {
              const effDtCbfEv = clamp(dt, 0.005, 0.050);
              const maxStepCbfEv = 7.5 * effDtCbfEv;
              const prevLxCbfEv = (evadeSteerDynState && evadeSteerDynState.initialized && Number.isFinite(Number(evadeSteerDynState.prevOutLx)))
                ? Number(evadeSteerDynState.prevOutLx)
                : lx;
              lx = Number(clamp(prevLxCbfEv + clamp(cbfEvOut.lx - prevLxCbfEv, -maxStepCbfEv, maxStepCbfEv), -1.0, 1.0).toFixed(4));
              if (evadeSteerDynState) {
                evadeSteerDynState.initialized = true;
                evadeSteerDynState.prevOutLx = lx;
                evadeSteerDynState.prevTargetLx = lx;
                evadeSteerDynState.lpTarget = lx;
              }
            }
            r2 = cbfEvOut.r2;
            l2 = cbfEvOut.l2;
            if (cbfEvOut.tag && (cbfEvOut.braked || cbfEvOut.r2Cut || cbfEvOut.steerOverridden)) {
              tag = "pos:" + cbfEvOut.tag;
            }
          }
          // FSM v225f (#2304 P1 #3): Hard-zero `r2` on `loading`/`cutscene`/`menu`/`map` (kills E290 c08 50f
          // `loading` `evade_police_swerve` leak!) AND mirror `opt_a_toggle_shield` `cC <= 2.30 -> r2 = 0` hard clamp!
          if (s1 === "loading" || s1 === "cutscene" || s1 === "menu" || s1 === "map") {
            r2 = 0.0;
            l2 = 0.0;
          } else if (!evadeMpcRevExempt && bevEv && bevEv.cmdArcBlocked === true) {
            const stEv = Number(bevEv.staticCells) || 0;
            const dyEv = Number(bevEv.dynCells) || 0;
            const faEv = Number(bevEv.farCells) || 0;
            const fsEv = Number(bevEv.frontStaticMax) || 0;
            const cCEv = Number.isFinite(Number(bevEv.cmdArcClearM)) ? Number(bevEv.cmdArcClearM) : 99.0;
            const bfcEv = Number.isFinite(Number(bevEv.bestFwdClearM)) ? Number(bevEv.bestFwdClearM) : 99.0;
            const zeroEv = Boolean(cCEv <= 0.01 && bfcEv <= 0.01 && stEv < 4 && dyEv < 2 && faEv < 4 && fsEv < 0.20 && bevEv.l5ContactLocked !== true && bevEv.wallPinZeroMotion !== true);
            if (!zeroEv) {
              if (cCEv <= 2.30) {
                evadeCbfR2Cap = 0.0;
                r2 = 0.0;
              } else if (cCEv < 5.5 && r2 > 0.35) {
                evadeCbfR2Cap = Math.min(evadeCbfR2Cap, 0.35);
                r2 = Math.min(r2, evadeCbfR2Cap);
              }
            }
          }
        }

        // Hard 0.65s forward-brake pulse limiter + 1.20s cooldown in evade_police_drive (never shift into reverse gear!)
        // + strict r2 vs l2 mutual exclusion (`0.000%` simultaneous r2+l2!).
        if (!evadeMpcRevExempt && l2 > 0.05) {
          if (evadeFwdBrakeCooldownSec > 0) {
            l2 = 0.0;
          } else {
            evadeFwdBrakePulseSec += dt;
            if ((evadeFwdBrakePulseSec + 1e-6) >= 0.65) {
              evadeFwdBrakePulseSec = 0;
              evadeFwdBrakeCooldownSec = 1.20;
              l2 = 0.0;
            }
          }
        } else if (!evadeMpcRevExempt) {
          evadeFwdBrakePulseSec = Math.max(0, evadeFwdBrakePulseSec - dt * 2.0);
        }
        if (!evadeMpcRevExempt && evadeCbfR2Cap < 1.0 && r2 > evadeCbfR2Cap) {
          r2 = evadeCbfR2Cap;
        }
        // FSM v230h.1 (#2484 P1 #4 — E306 c04 on-foot car-roof `r2` leak cure):
        // Never emit `r2 > 0.05` on a confirmed `s1 === "on_foot"` frame with `!egoCarVisible && cov < 0.20 && !gpsActive`!
        if (s1 === "on_foot" && !egoCarCrossModalEv && !gpsActive && hasTrafficObjEv && obs.traffic.egoCarVisible !== true && egoCovEvPre < 0.20) {
          r2 = 0.0;
          l2 = 0.0;
        }
        if (l2 > 0.05) {
          r2 = 0.0;
        } else if (r2 > 0.05) {
          l2 = 0.0;
        }

        const wantEvRevFinal = Boolean(tag === "pos:evade_police_rev" && l2 > 0.05);
        const revGateFinal = gateEvadeSharedRev(dt, bevEvPreMpc, wantEvRevFinal);
        if (wantEvRevFinal && !revGateFinal.allowed) {
          l2 = 0.0;
          r2 = 0.0;
          tag = "pos:evade_police_drive";
          reverseLeftSec = 0;
        }
        evadePrevWasBrake = (l2 > 0.05);
        sprintZeroFlowSec = 0;
        sprintAlcoveEscLeftSec = 0;
        sprintAlcovePivotSec = 0;
        sprintAlcoveMoveSec = 0;
        sprintWaterEdgeMemSec = 0;
        yield {
          lx: lx,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: r2,
          l2: l2,
          buttons: evadeMpcButtons,
          stage: "driving",
          tag: tag,
        };
      } else {
        evadeCbfState.parallaxDwellSec = 0.0;
        evadeCbfState.emaParFrontMinM = 32.0;
        evadeCbfState.stallRevSec = 0.0;
        if (evadeSteerDynState && C && typeof C.resetSteeringDynamics === "function") {
          C.resetSteeringDynamics(evadeSteerDynState);
        }
        // On-foot evasion: Pit Stop 38 (#628 Fix A — c06 Biscayne Bay seawall plunge):
        // Use road-first steering (`3.0 * R + 0.5 * D` whenever `D[i] >= 0.30` and any road `R[i] >= 0.12` is visible)
        // so `evade_police_sprint` sprints down city asphalt instead of leaping over seawalls into open bay water!
        sprintClock += dt;
        const period = Math.max(0.16, p.sprintPulsePeriodSec);
        const sprintTap = (sprintClock % period) < (period * 0.45);
        let maxROnFoot = 0.0;
        let bestRoadScore = -1.0;
        let bestRoadIdx = 4;
        for (let bi = 0; bi < 9; bi++) {
          if (R[bi] > maxROnFoot) maxROnFoot = R[bi];
          if (D[bi] >= 0.30) {
            const rSc = 3.0 * R[bi] + 0.5 * D[bi];
            if (rSc > bestRoadScore) {
              bestRoadScore = rSc;
              bestRoadIdx = bi;
            }
          }
        }
        const target = (maxROnFoot >= 0.12 && bestRoadScore > 0.0)
          ? { idx: bestRoadIdx, xStar: CORRIDOR_X[bestRoadIdx], depth: D[bestRoadIdx], score: bestRoadScore }
          : pickDeepestEscapeBin(D, R, 0.28, false);
        let lx;
        let ly = -1.0;
        let rx;
        // Stage-5.2 + Pit Stop 70 (#791) Zero-Forward-On-Cliff Water Shield: NEVER sprint off seawalls/piers into water!
        // v192 (E223 c09): 1★ wanted police siren flashes the entire minimap solid royal-blue (`waterAhead >= 0.75 &&
        // waterLeft >= 0.75 && waterRight >= 0.75` with `waterFrac < 0.08`, impossible on a real pier/seawall edge where
        // dry land occupies at least one side!). Latch 3.0s `sirenBlueFlashSuppressSec` across fade edges so
        // `evade_police_sprint` NEVER backs (`ly=+0.50`) into a dry back-alley wall corner!
        const geoSprint = (C && typeof C.readMinimapGeoShield === "function") ? C.readMinimapGeoShield(obs) : null;
        const sirenBlueAllThreeSatNow = Boolean(
          geoSprint &&
          geoSprint.waterAhead >= 0.75 &&
          geoSprint.waterLeft >= 0.75 &&
          geoSprint.waterRight >= 0.75 &&
          (Number(obs.waterFrac) || 0) < 0.08
        );
        if (sirenBlueAllThreeSatNow) {
          sirenBlueFlashSuppressSec = 3.0;
        } else if (sirenBlueFlashSuppressSec > 0) {
          sirenBlueFlashSuppressSec = Math.max(0, sirenBlueFlashSuppressSec - dt);
        }
        const sirenBlueMinimapFlashNow = Boolean(
          sirenBlueAllThreeSatNow || (
            sirenBlueFlashSuppressSec > 0 &&
            geoSprint &&
            geoSprint.waterAhead >= 0.50 &&
            geoSprint.waterLeft >= 0.50 &&
            geoSprint.waterRight >= 0.50 &&
            (Number(obs.waterFrac) || 0) < 0.08
          )
        );
        const effGeoSprint = sirenBlueMinimapFlashNow ? null : geoSprint;
        // v212 Fix 3B (#2036 E269 c08 西溪道 boatyard wharf-edge walk-off):
        // Arm `sprintCliffLatched` earlier at `waterAhead >= 0.25` (unlatch `< 0.12`), bridge transient `landConf=0`
        // minimap dropouts with a 2.0s `sprintWaterEdgeMemSec` guard (cleared on 1★ blue siren flash!), and NEVER
        // blind-back (`ly=+0.65`) during `evade_alcove_wall_escape` while near a waterfront edge!
        if (effGeoSprint) {
          if (effGeoSprint.waterAhead >= 0.25) sprintCliffLatched = true;
          else if (effGeoSprint.waterAhead < 0.12) sprintCliffLatched = false;
          if (effGeoSprint.waterAhead >= 0.20 || effGeoSprint.waterLeft >= 0.35 || effGeoSprint.waterRight >= 0.35) {
            sprintWaterEdgeMemSec = 2.0;
            sprintWaterEdgeSafeSign = effGeoSprint.safeSign;
          } else if (sprintWaterEdgeMemSec > 0) {
            sprintWaterEdgeMemSec = Math.max(0, sprintWaterEdgeMemSec - dt);
          }
        } else {
          sprintCliffLatched = false;
          if (sirenBlueMinimapFlashNow) {
            sprintWaterEdgeMemSec = 0;
          } else if (sprintWaterEdgeMemSec > 0) {
            sprintWaterEdgeMemSec = Math.max(0, sprintWaterEdgeMemSec - dt);
          }
        }
        // v192-evade-alcove-and-open-corridor-uturn-cure (#1644/#1645 E223 c09 83.4s 3-wall concrete back-alley alcove pin!):
        // Track zero-flow wall-pin (`flowMagMean < 0.015` sustained `>= 2.0s` while NOT on a real water cliff).
        // When pinned inside a 3-wall loading alcove, break out via K6-clean `pos:evade_alcove_wall_escape`:
        // Phase 1 back-out pivot (stopping IMMEDIATELY once an open 3-bin depth corridor `>=0.65` or `roadAhead>=0.15`
        // aligns!) -> Phase 2 open-corridor sprint (`cross` tap) instead of running 83s into cardboard boxes!
        const hasFlowSpr = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowSpr = hasFlowSpr ? Number(obs.flowMagMean) : 99.0;
        const realWaterCliffNow = Boolean(effGeoSprint && (effGeoSprint.cliffActive || sprintCliffLatched));
        const nearWaterEdgeSprintNow = Boolean(
          (effGeoSprint && (effGeoSprint.waterAhead >= 0.20 || effGeoSprint.waterLeft >= 0.35 || effGeoSprint.waterRight >= 0.35)) ||
          sprintWaterEdgeMemSec > 0
        );
        if (realWaterCliffNow || isKnockedDownEvNow) {
          sprintZeroFlowSec = 0;
          sprintAlcoveEscLeftSec = 0;
          sprintAlcovePivotSec = 0;
          sprintAlcoveMoveSec = 0;
        } else if (sprintAlcoveEscLeftSec <= 0) {
          if (hasFlowSpr && flowSpr < 0.015 && maxROnFoot < 0.15) {
            sprintZeroFlowSec += dt;
            if ((sprintZeroFlowSec + 1e-6) >= 2.0) {
              sprintZeroFlowSec = 0;
              sprintAlcoveEscLeftSec = 3.8;
              sprintAlcovePhase = "pivot";
              sprintAlcovePivotSec = 0;
              sprintAlcoveMoveSec = 0;
              const lAvgEv = ((Number(D[0]) || 0) + (Number(D[1]) || 0) + (Number(D[2]) || 0)) / 3.0;
              const rAvgEv = ((Number(D[6]) || 0) + (Number(D[7]) || 0) + (Number(D[8]) || 0)) / 3.0;
              if (nearWaterEdgeSprintNow) {
                sprintAlcoveTurnSign = effGeoSprint ? effGeoSprint.safeSign : sprintWaterEdgeSafeSign;
              } else if (Math.abs(rAvgEv - lAvgEv) >= 0.08) {
                sprintAlcoveTurnSign = rAvgEv >= lAvgEv ? 1 : -1;
              } else {
                sprintAlcoveTurnSign = -sprintAlcoveTurnSign;
              }
            }
          } else if (hasFlowSpr && flowSpr >= 0.025) {
            sprintZeroFlowSec = 0;
          } else {
            sprintZeroFlowSec = Math.max(0, sprintZeroFlowSec - dt * 1.5);
          }
        }
        let suppressCliffSprintBtn = false;
        let sprintOutTag = "pos:evade_police_sprint";
        if (realWaterCliffNow) {
          lx = effGeoSprint.cliffLx;
          ly = sprintCliffLatched ? Math.max(0.0, effGeoSprint.cliffLy) : effGeoSprint.cliffLy;
          rx = effGeoSprint.cliffRx;
          if (effGeoSprint.hardCliff || sprintCliffLatched) suppressCliffSprintBtn = true;
        } else if (sprintAlcoveEscLeftSec > 0) {
          sprintOutTag = "pos:evade_alcove_wall_escape";
          const c3MinEv = Math.min(Number(D[3]) || 0, Number(D[4]) || 0, Number(D[5]) || 0);
          const c3AvgEv = ((Number(D[3]) || 0) + (Number(D[4]) || 0) + (Number(D[5]) || 0)) / 3.0;
          const c3RoadEv = Math.max(Number(R[3]) || 0, Number(R[4]) || 0, Number(R[5]) || 0);
          const openHallwayEv = Boolean(
            (c3MinEv >= 0.55 && c3AvgEv >= 0.65 && uC >= 0.55) ||
            (effGeoSprint && effGeoSprint.roadAhead >= 0.15 && effGeoSprint.waterAhead < 0.20 && uC >= 0.45) ||
            (c3RoadEv >= 0.30 && uC >= 0.45)
          );
          if (sprintAlcovePhase === "pivot") {
            if ((sprintAlcovePivotSec + 1e-6) >= 0.35 && (openHallwayEv || (sprintAlcovePivotSec + 1e-6) >= 1.35)) {
              sprintAlcovePhase = "sprint";
            }
          }
          if (sprintAlcovePhase === "pivot") {
            const pivotSignAlc = nearWaterEdgeSprintNow
              ? (effGeoSprint ? effGeoSprint.safeSign : sprintWaterEdgeSafeSign)
              : sprintAlcoveTurnSign;
            lx = clamp(pivotSignAlc * 0.85, -0.85, 0.85);
            // v212 Fix 3B: Never step blindly backward (`ly=+0.65`) near a waterfront wharf edge!
            ly = nearWaterEdgeSprintNow ? 0.0 : 0.65;
            rx = clamp(pivotSignAlc * 0.44, -0.44, 0.44);
            suppressCliffSprintBtn = true;
            sprintAlcovePivotSec += dt;
            sprintAlcoveEscLeftSec = Math.max(0, sprintAlcoveEscLeftSec - dt * 0.5);
          } else {
            lx = clamp(target.xStar * 1.05, -0.85, 0.85);
            ly = nearWaterEdgeSprintNow ? -0.70 : -1.0;
            rx = Math.abs(target.xStar) > 0.18 ? clamp(target.xStar * 0.38, -0.42, 0.42) : 0.0;
            if (nearWaterEdgeSprintNow) suppressCliffSprintBtn = true;
            sprintAlcoveEscLeftSec = Math.max(0, sprintAlcoveEscLeftSec - dt);
            if (hasFlowSpr && flowSpr >= 0.025) {
              sprintAlcoveMoveSec += dt;
              if ((sprintAlcoveMoveSec + 1e-6) >= 0.55) {
                sprintAlcoveEscLeftSec = 0;
              }
            } else {
              sprintAlcoveMoveSec = 0;
            }
          }
        } else if (!effGeoSprint && sprintWaterEdgeMemSec > 0) {
          // v212 Fix 3B: Bridge brief `landConf=0` minimap dropouts on wharves/piers — hold sprint button off and bias inland!
          suppressCliffSprintBtn = true;
          lx = clamp(0.55 * target.xStar + 0.45 * sprintWaterEdgeSafeSign, -0.85, 0.85);
          ly = -0.65;
          rx = clamp(sprintWaterEdgeSafeSign * 0.32, -0.42, 0.42);
        } else if (uC < 0.24 || D[4] < 0.24) {
          const turnSign = Math.abs(target.xStar) >= 0.20
            ? (target.xStar >= 0 ? 1 : -1)
            : (uR >= uL ? 1 : -1);
          lx = clamp(turnSign * 0.82, -0.85, 0.85);
          ly = -0.45;
          rx = clamp(turnSign * 0.36, -0.45, 0.45);
        } else {
          lx = clamp(target.xStar * 1.15, -0.85, 0.85);
          rx = Math.abs(target.xStar) > 0.22 ? clamp(target.xStar * 0.35, -0.42, 0.42) : 0.0;
        }
        if (evadeGrappleCdSec > 0) evadeGrappleCdSec = Math.max(0.0, evadeGrappleCdSec - dt);
        if (evadeOcrGrappleCdSec > 0) evadeOcrGrappleCdSec = Math.max(0.0, evadeOcrGrappleCdSec - dt);
        // FSM v230k (Gate #54 — Vic #2563 `人物「連按 □ 掙脫」` grapple escape during on-foot police evasion!):
        // Explicit `evadeOcrGrappleCdSec` (`2.0s` after timeout / `0.8s` after clear) + fall-through to sprint
        // prevents K5_STATE_OVER_30S on persistent OCR while letting Jason sprint away from cops between bursts!
        const G_ev = globalThis.__FSM_GRAPPLE_MASH__;
        const ocrGrappleEv = Boolean(
          !isKnockedDownEvNow &&
          !realWaterCliffNow &&
          evadeOcrGrappleCdSec <= 0 &&
          G_ev && typeof G_ev.detectGrappleMashSquareOcr === "function" &&
          G_ev.detectGrappleMashSquareOcr(obs)
        );
        if (ocrGrappleEv) {
          evadeGrapplePinSec = 0.0;
          const gEvRes = yield* ctx.call("qte_mash_square", {
            grappleMode: true,
            timeoutSec: Math.min(5.5, Math.max(0.5, maxDurationSec - elapsed)),
            clearHoldSec: 0.45,
          });
          elapsed += (gEvRes && Number(gEvRes.elapsed) > 0) ? Number(gEvRes.elapsed) : dt;
          evadeOcrGrappleCdSec = (gEvRes && gEvRes.reason === "grapple_mash_cleared") ? 0.80 : 2.0;
          if (!ctx.obs || ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "in_water" || ctx.obs.s1 === "in_vehicle") {
            continue;
          }
          // Fall through directly into `pos:evade_police_sprint` to break K5 tag dwell and sprint away!
        } else {
          const hasMmEvG = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const mmEvG = hasMmEvG ? Number(obs.minimapDiff) : 99.0;
          const hasFlowEvG = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const flowEvG = hasFlowEvG ? Math.max(0.0, Number(obs.flowMagMean)) : 0.0;
          const hasEgoEvG = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
          const egoEvG = hasEgoEvG ? Math.max(0.0, Number(obs.egoSpeed)) : 0.0;
          if (!isKnockedDownEvNow && !realWaterCliffNow && evadeGrappleCdSec <= 0 && evadeOcrGrappleCdSec <= 0 && obs.s1 === "in_combat" && hasMmEvG && mmEvG < 0.25 && (!hasFlowEvG || flowEvG < 0.004) && (!hasEgoEvG || egoEvG < 0.03)) {
            evadeGrapplePinSec += dt;
            if ((evadeGrapplePinSec + 1e-6) >= 1.80) {
              evadeGrapplePinSec = 0.0;
              evadeGrappleCdSec = 2.4;
              const gEvBlind = yield* ctx.call("qte_mash_square", {
                grappleMode: true,
                blindMode: true,
                blindBurstSec: 1.6,
                timeoutSec: Math.min(5.5, Math.max(0.5, maxDurationSec - elapsed)),
                clearHoldSec: 0.45,
              });
              elapsed += (gEvBlind && Number(gEvBlind.elapsed) > 0) ? Number(gEvBlind.elapsed) : dt;
              if (!ctx.obs || ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "in_water" || ctx.obs.s1 === "in_vehicle") {
                continue;
              }
            }
          } else if (hasMmEvG && mmEvG >= 1.5) {
            evadeGrapplePinSec = 0.0;
          } else {
            evadeGrapplePinSec = Math.max(0.0, evadeGrapplePinSec - dt * 1.5);
          }
        }
        // FSM v230y (#2756 P0 #2 — E326 c06 D7B sky-zenith camera lock during `pos:evade_police_sprint` cure!):
        // When on-foot police sprint stares at sky zenith (`pitchDeg >= 10.0° && cd4 <= 0.20`) continuously for `>= 0.45s`
        // (excluding knockdown & waterfront cliffs!), emit a crisp `0.50s` K6-clean down-relevel (`stage: "qte_lockpick"`,
        // `tag: "pos:relevel_sky_camera_down"`, `ry: +0.65`, breaking early at `pitchDeg <= 3.0° || cd4 >= 0.35`, `2.0s`
        // cooldown) and arm `globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = 3.0` so horizon restores cleanly without K6 masks!
        if (evadeSkyRelevelCdSec > 0) {
          evadeSkyRelevelCdSec = Math.max(0.0, evadeSkyRelevelCdSec - dt);
        }
        const dtEvSky = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
        const bevEvSky = (obs.bev && typeof obs.bev === "object")
          ? obs.bev
          : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
        const pitchEvSky = (dtEvSky && Number.isFinite(Number(dtEvSky.physPitchDeg)))
          ? Number(dtEvSky.physPitchDeg)
          : ((bevEvSky && bevEvSky.pitchDeg !== undefined && bevEvSky.pitchDeg !== null && Number.isFinite(Number(bevEvSky.pitchDeg)))
              ? Number(bevEvSky.pitchDeg)
              : NaN);
        const cd4EvSky = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 && Number.isFinite(Number(obs.corridorDepth9[4])))
          ? Number(obs.corridorDepth9[4])
          : 1.0;
        const evadeSkyZenithNow = Boolean(
          obs.s1 === "on_foot" &&
          !isKnockedDownEvNow &&
          !realWaterCliffNow &&
          !(dtEvSky && dtEvSky.physCameraHorizonOk === true) &&
          Number.isFinite(pitchEvSky) &&
          pitchEvSky >= 10.0 &&
          cd4EvSky <= 0.20
        );
        if (evadeSkyZenithNow && evadeSkyRelevelCdSec <= 0) {
          evadeSkyZenithSec += dt;
          if ((evadeSkyZenithSec + 1e-6) >= 0.45) {
            evadeSkyZenithSec = 0.0;
            evadeSkyRelevelCdSec = 2.0;
            globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
            let evSkyT = 0.0;
            while (evSkyT < 0.50 - 1e-6 && elapsed < bailoutElapsedCapSec) {
              const curSkyObs = ctx.obs || {};
              const curSkyS1 = String(curSkyObs.s1 || curSkyObs.s1State || "unknown");
              if (curSkyS1 !== "on_foot") break;
              if (C && typeof C.detectKnockdownStandUpOcr === "function" && C.detectKnockdownStandUpOcr(curSkyObs)) break;
              const curSkyGeo = (C && typeof C.readMinimapGeoShield === "function") ? C.readMinimapGeoShield(curSkyObs) : null;
              if (curSkyGeo && curSkyGeo.cliffActive && (Number(curSkyObs.waterFrac) || 0) >= 0.08) break;
              globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0.65,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "qte_lockpick",
                tag: "pos:relevel_sky_camera_down",
              };
              const esdt = stepDt(ctx.obs);
              evSkyT += esdt;
              elapsed += esdt;
              const afterObs = ctx.obs || {};
              const afterBev = (afterObs.bev && typeof afterObs.bev === "object")
                ? afterObs.bev
                : ((afterObs.bev25cm && typeof afterObs.bev25cm === "object") ? afterObs.bev25cm : null);
              const afterPitch = (afterBev && afterBev.pitchDeg !== undefined && afterBev.pitchDeg !== null && Number.isFinite(Number(afterBev.pitchDeg)))
                ? Number(afterBev.pitchDeg)
                : NaN;
              const afterCd4 = (Array.isArray(afterObs.corridorDepth9) && afterObs.corridorDepth9.length >= 9 && Number.isFinite(Number(afterObs.corridorDepth9[4])))
                ? Number(afterObs.corridorDepth9[4])
                : 0.0;
              if (evSkyT >= 0.15 - 1e-6 && ((Number.isFinite(afterPitch) && afterPitch <= 3.0) || afterCd4 >= 0.35)) {
                break;
              }
            }
            continue;
          }
        } else if (!evadeSkyZenithNow) {
          evadeSkyZenithSec = Math.max(0.0, evadeSkyZenithSec - dt * 2.0);
        }

        // v195 (E221 c12@770..922 regression + real cop-tackle protection):
        // If knocked down (`X | 起身`) while evading police on foot, pulse rising-edge `cross` (`0.18s on / 0.12s off`)
        // via K6-clean `pos:knockdown_standup_flee` so Lucia stands right back up instead of getting cuffed on the ground!
        const outBtnsEv = isKnockedDownEvNow
          ? (((elapsed % 0.30) < 0.18) ? ["cross"] : [])
          : ((sprintTap && !suppressCliffSprintBtn) ? ["cross"] : []);
        yield {
          lx: lx,
          ly: ly,
          rx: rx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: outBtnsEv,
          stage: "on_foot",
          tag: isKnockedDownEvNow ? "pos:knockdown_standup_flee" : sprintOutTag,
        };
      }

      elapsed += dt;
    }

    const escapedSliceEnd = !isWantedNow(ctx.obs, ctx) && !isLiveOnFootPoliceSignalNow(ctx.obs, ctx);
    if (escapedSliceEnd) {
      globalThis.__ONFOOT_WANTED_FLASH_SEC__ = 0;
      globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
      globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
      globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
      evBlueRev.count = 0;
    }
    return {
      ok: true,
      reason: "evade_slice_complete",
      mode: lastMode,
      escaped: !isWantedNow(ctx.obs, ctx),
      inVehicle: everInVehicle && nonVehicleSec < 2.5,
      reverseEscapes: reverseCount,
      elapsed: elapsed,
    };
  }

  /**
   * Computes shore-seeking target direction from corridorRoad9 (land/road visible) + shallow depth gradient.
   * Deep open ocean has high uniform depth (0.78..1.0) & zero road; shorelines, beaches, docks, and seawalls
   * show up as either visible road/land pixels OR shallow/nearer depth bins (0.14..0.68).
   */
  function pickShoreDirection(D, R, uL, uC, uR, scanSign) {
    // Pit Stop 9 Fix (Epoch 9 live_t2m.jpg canal bridge trap!):
    // ONLY follow a `corridorRoad9` land bin if it is genuinely NEAR (`D[i] < 0.65`) — ignore far bridges down the
    // center of a canal (`D[4] >= 0.70, R[4] = 0.95`) so Jason steers to the nearest seawall/bank & ladder instead!
    let bestLandIdx = -1;
    let bestLandScore = 0.0;
    for (let i = 0; i < 9; i++) {
      if (R[i] >= 0.06 && D[i] < 0.65) {
        const sc = R[i] * (0.65 + 0.35 * (1.0 - Math.abs(CORRIDOR_X[i]) * 0.3)) * (1.15 - 0.5 * D[i]);
        if (sc > bestLandScore) {
          bestLandScore = sc;
          bestLandIdx = i;
        }
      }
    }
    if (bestLandIdx >= 0) {
      return {
        mode: "land_road",
        xTarget: CORRIDOR_X[bestLandIdx],
        minDepth: Math.min(uC, D[bestLandIdx]),
        nearShore: uC < 0.40 || D[bestLandIdx] < 0.40,
      };
    }

    // Shallow-depth gradient: find nearest non-open-water bin (lowest depth = closest coastline/seawall/pier).
    // Epoch 26 Mid-Run Hotfix #1 (live_t2m/t2m30s.jpg): Jason's own swimming head/arms sit inside center bin D[4]
    // (`D[4]=0.25..0.38` while upper-hood `uC=0.58` and neighbors `D[3], D[5]=0.60`), falsely locking `shallowIdx=4`!
    // Filter out self-body dip in bin 4 when both adjacent bins and uC are significantly farther away.
    const DShore = D.slice();
    if (DShore[4] < uC - 0.14 && Math.min(DShore[3], DShore[5]) >= uC - 0.10) {
      DShore[4] = Math.min(uC, (DShore[3] + DShore[5]) * 0.5);
    }
    let shallowIdx = 4;
    let minD = 1.0;
    let maxD = 0.0;
    for (let i = 0; i < 9; i++) {
      if (DShore[i] < minD) {
        minD = DShore[i];
        shallowIdx = i;
      }
      if (DShore[i] > maxD) maxD = DShore[i];
    }

    // Pit Stop 26 (#567): require real depth contrast (>=0.08) or actual near-shore bank (<0.50)
    // so flat sunlit river water (`0.585..0.601`, ripple diff 0.016) swims dead straight instead of drifting on wave noise!
    const hasGradient = (maxD - minD) >= 0.08 || minD < 0.50;
    if (hasGradient) {
      return {
        mode: "shallow_gradient",
        xTarget: CORRIDOR_X[shallowIdx],
        minDepth: Math.min(uC, minD),
        nearShore: uC < 0.42 || minD < 0.42,
      };
    }

    // Uniform deep open water in all 9 bins -> swim forward while smoothly sweeping toward scanSign to spot shore!
    return {
      mode: "open_water_scan",
      xTarget: 0.42 * scanSign,
      minDepth: Math.min(uC, minD),
      nearShore: false,
    };
  }

  /**
   * High-priority Water Survival SF (`swim_to_shore_sf`).
   * - Triggered when `obs.s1 === "in_water"` (or `s1ActiveStates` includes `"is_in_water"`).
   * - Steers smoothly toward nearest shore / land / shallow depth gradient while swimming forward (`ly: -1.0`, `cross` pulse).
   * - When near shore / seawall / ladder (`nearShore` or low forward motion), periodically executes a K6-clean
   *   `square` climb tap (`stage: "qte_mash_square"`) + `cross` vault stroke (`stage: "on_foot"`).
   */
  function* swim_to_shore_sf(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();
    const defaults = {
      maxDurationSec: 22.0,
      shoreExitConfirmSec: 2.8,
      strokePulsePeriodSec: 0.36,
      climbIntervalSec: 2.5,
      climbPulseSec: 0.18,
      turnSteerGain: 1.05,
      lowMotionThresh: 0.55,
      seawallCommitSec: 15.0,
    };
    const p0 = getLiveParams("swim_to_shore_sf", defaults, c);
    const maxDurationSec = clamp(p0.maxDurationSec, 1.0, 25.0);

    let elapsed = 0;
    let outOfWaterSec = 0;
    let strokeClock = 0;
    let sinceLastClimbSec = 0;
    let climbPulseLeftSec = 0;
    let climbUseSquare = true;
    let ladderClimbHoldLeftSec = 0;
    let ladderClimbElapsedSec = 0;
    let swimInVehExitHoldSec = 0;
    let recentSwimOcrInLoopSec = Math.max(0, Number(globalThis.__RECENT_SWIM_OCR_SEC__) || 0);
    let climbsAttempted = 0;
    let lastClimbSquareElapsed = -99.0;
    let committedWallDir = 0;
    let committedWallFollowLeftSec = 0;
    let committedTurnLeftSec = 0;
    let openBaySec = 0;
    let openBayTurnLeftSec = 0;
    let openBayShoreDir = -1;
    let bankCutTurnLeftSec = 0;
    let bankCutDir = -1;
    let swimWallPinSec = 0;
    let swimMmStuckSec = 0;
    let swimStillBlockedSec = 0;
    // v182-canal-swim-nodoughnut-and-neon-ev-cure (#1542 E212 c10..c18 12.5m night-canal doughnut spin!):
    // Cap continuous extra frontWallClose turning at 2.0s before forcing 4.0s straight parallel seawall glide (`rx=0, ly=-0.90`).
    let wallTurnContinuousSec = 0;
    let forcedParallelSwimLeftSec = 0;
    let seawallSweepPhase = Number(globalThis.__SWIM_SEAWALL_SWEEP_PHASE__) || 0;
    let seawallFailSec = 0;
    let seawallDetourLeftSec = Number(globalThis.__SWIM_DETOUR_LEFT_SEC__) || 0;
    let seawallDetourAwaySec = Number(globalThis.__SWIM_DETOUR_AWAY_SEC__) || 0;
    let seawallDetourWaterSign = Number(globalThis.__SWIM_DETOUR_WATER_SIGN__) || 1.0;
    let seawallDetourParallelSign = Number(globalThis.__SWIM_DETOUR_PARALLEL_SIGN__) || 1.0;
    // v134-pit159 (#1116 E159 c06 37s vertical concrete seawall ladder_climb trap!):
    // Track consecutive failed 2.5s `swim_to_shore_ladder_climb` holds — after >=2 failed climbs against
    // a smooth concrete wall (even when `minimapGeo.landConf === 0`!), immediately launch a 12s parallel seawall detour!
    let consecutiveFailedLadderClimbs = Number(globalThis.__SWIM_FAILED_LADDER_CLIMBS__) || 0;
    // v139-pit164 (#1135 E164 c03..c07 408s barge/seawall V-corner dead-end trap!):
    // Persistent cross-slice V-corner trap timer + 180° reverse open-water back-out escape (`ly=+1.0, rx=±0.42`
    // Phase A 3.6s -> open-water escape stroke Phase B 9.5s, 0 K6 masks!). Only cleared on genuine dry asphalt/land!
    let vCornerTrapSec = Number(globalThis.__SWIM_V_CORNER_TRAP_SEC__) || 0;
    let rev180LeftSec = Number(globalThis.__SWIM_REV180_LEFT_SEC__) || 0;
    let rev180PhaseASec = Number(globalThis.__SWIM_REV180_PHASEA_SEC__) || 0;
    let rev180TurnSign = Number(globalThis.__SWIM_REV180_TURN_SIGN__) || -1.0;
    // v212 Fix 1B (#2036/#2037 E269 c08..c17 90° tire-corner bounce loop):
    // Read live-Swift `obs.bev` (falling back to `obs.bev25cm`) and immediately arm sustained 2-phase 180°
    // open-channel swim-out (`11.5s`) when re-entering water `>= 2x` within `30s` without dry-street recovery!
    function readObsBevSurv(oB) {
      if (!oB || typeof oB !== "object") return null;
      if (oB.bev && typeof oB.bev === "object") return oB.bev;
      if (oB.bev25cm && typeof oB.bev25cm === "object") return oB.bev25cm;
      return null;
    }
    const reentryStreakInitSw = (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0
      ? (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0)
      : 0;
    if (reentryStreakInitSw >= 2 && rev180LeftSec <= 0) {
      globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0.0;
      const mgInitRe = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
      const initConfRe = mgInitRe ? (Number(mgInitRe.landConf) || 0) : 0;
      const initWLRe = mgInitRe ? (Number(mgInitRe.waterLeft) || 0) : 0;
      const initWRRe = mgInitRe ? (Number(mgInitRe.waterRight) || 0) : 0;
      const initLBRe = (mgInitRe && Number.isFinite(Number(mgInitRe.landBearing))) ? Number(mgInitRe.landBearing) : 0;
      if (initConfRe >= 0.30 && Math.abs(initWLRe - initWRRe) >= 0.25) {
        rev180TurnSign = initWLRe > initWRRe ? -1.0 : 1.0;
      } else if (initConfRe >= 0.30 && Math.abs(initLBRe) >= 0.25) {
        rev180TurnSign = initLBRe >= 0 ? -1.0 : 1.0;
      } else {
        const rePhaseSw = Number(globalThis.__SWIM_REV180_PHASE__) || 0;
        rev180TurnSign = (rePhaseSw % 2 === 0) ? -1.0 : 1.0;
        globalThis.__SWIM_REV180_PHASE__ = (rePhaseSw + 1) % 2;
      }
      rev180PhaseASec = 3.5;
      rev180LeftSec = 11.5;
      globalThis.__SWIM_REV180_TURN_SIGN__ = rev180TurnSign;
      globalThis.__SWIM_REV180_PHASEA_SEC__ = rev180PhaseASec;
      globalThis.__SWIM_REV180_LEFT_SEC__ = rev180LeftSec;
    }
    let rearLandTurnSign = 0;
    // v174-e204-gwagon-bridge-cure (#1455 E204 c16..c19 318s under-bridge minimap roadAhead=1.0 trap!):
    // Persist across `swim_to_shore_sf` re-entries so overhead wooden/concrete bridge decks painting
    // `roadAhead>=0.80 && landConf>=0.85 && waterAhead<=0.05` over live water trigger a 12s lateral breakout
    // (`pos:swim_to_shore_under_bridge`, alternating side every 12s) even when `waterFrac=undefined` & `ocr=[]`!
    let underBridgeTrapSec = Number(globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__) || 0;
    let underBridgeBreakoutLeftSec = Number(globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__) || 0;
    let underBridgeTurnSec = Number(globalThis.__SWIM_UNDER_BRIDGE_TURN_SEC__) || 0;
    let underBridgeBreakoutDir = Number(globalThis.__SWIM_UNDER_BRIDGE_DIR__) || 1.0;
    let detourCompletedCount = Number(globalThis.__SWIM_DETOUR_COMPLETED_COUNT__) || 0;
    let swimHoodAnchor = null;
    let noDivePromptSec = 0;
    let everSawDivePrompt = false;
    let everSawRealWaterEvidence = false;
    let dryBlueFlashFalseWaterSec = 0;
    let dryLandSkyStareWaterSec = 0;
    let sawInWaterState = false;
    let seawallDiagSweepLeftSec = 0.0;
    let seawallDiagDir = (Number(globalThis.__SWIM_SEAWALL_DIAG_PHASE__) || 0) % 2 === 0 ? 1.0 : -1.0;
    // FSM v235b Fix #2b (#3472 E413 c08..c09 180s Murky Olive-Green Canal Vertical Seawall Trap Cure):
    // Persist committed ONE-WAY parallel canal-axis swim across slices so after initial 3.0s `seawall_ladder_sweep`
    // probe fails against a sheer 4m vertical seawall, Jason commits `18.0s` straight parallel along the clearer
    // canal water flank (`wR >= wL ? +1 : -1`) instead of oscillating `lx=-0.75 <-> +0.75` around the same 5m span!
    let canalSeawallStallSec = Number(globalThis.__SWIM_CANAL_SEAWALL_STALL_SEC__) || 0.0;
    let canalAxisLeftSec = Number(globalThis.__SWIM_CANAL_AXIS_LEFT_SEC__) || 0.0;
    let canalAxisTurnSec = Number(globalThis.__SWIM_CANAL_AXIS_TURN_SEC__) || 0.0;
    let canalAxisDir = Number(globalThis.__SWIM_CANAL_AXIS_DIR__) || 0.0;
    let canalAxisElapsedSec = Number(globalThis.__SWIM_CANAL_AXIS_ELAPSED_SEC__) || 0.0;
    let canalAxisFlips = Number(globalThis.__SWIM_CANAL_AXIS_FLIPS__) || 0;
    let canalAxisDeadEndSec = Number(globalThis.__SWIM_CANAL_AXIS_DEADEND_SEC__) || 0.0;
    let canalAxisTagClock = Number(globalThis.__SWIM_CANAL_AXIS_TAG_CLOCK__) || 0.0;
    let canalAxisClimbProbeClock = 0.0;
    function clearCanalAxisGlobals() {
      canalSeawallStallSec = 0.0;
      canalAxisLeftSec = 0.0;
      canalAxisTurnSec = 0.0;
      canalAxisDir = 0.0;
      canalAxisElapsedSec = 0.0;
      canalAxisFlips = 0;
      canalAxisDeadEndSec = 0.0;
      canalAxisTagClock = 0.0;
      globalThis.__SWIM_CANAL_SEAWALL_STALL_SEC__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_LEFT_SEC__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_TURN_SEC__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_DIR__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_ELAPSED_SEC__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_FLIPS__ = 0;
      globalThis.__SWIM_CANAL_AXIS_DEADEND_SEC__ = 0.0;
      globalThis.__SWIM_CANAL_AXIS_TAG_CLOCK__ = 0.0;
      globalThis.__SWIM_MURKY_CANAL_LATCH_SEC__ = 0.0;
    }
    const foliageNoDiveAbortSec = (c.foliageNoDiveAbortSec !== undefined && Number.isFinite(Number(c.foliageNoDiveAbortSec)))
      ? Math.max(1.0, Number(c.foliageNoDiveAbortSec))
      : 8.0;
    const scanSign = (Number(c.scanSign) || 1) >= 0 ? 1 : -1;
    let lastSwimLoopElapsed = -1.0;
    let swimNoYieldLoops = 0;

    while (elapsed < maxDurationSec) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      if (elapsed === lastSwimLoopElapsed) {
        swimNoYieldLoops += 1;
        if (swimNoYieldLoops >= 3) {
          swimNoYieldLoops = 0;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [], stage: "on_foot", tag: "pos:fsm_zero_yield_guard",
          };
          elapsed += stepDt(ctx.obs);
          lastSwimLoopElapsed = elapsed;
          continue;
        }
      } else {
        swimNoYieldLoops = 0;
        lastSwimLoopElapsed = elapsed;
      }
      const p = getLiveParams("swim_to_shore_sf", defaults, c);
      const s1 = String(obs.s1 || obs.s1State || "unknown");
      if (s1 === "in_water") sawInWaterState = true;

      if (s1 === "menu" || s1 === "map") {
        globalThis.__SWIM_REENTRY_STREAK__ = 0;
        globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
        globalThis.__SWIM_REV180_LEFT_SEC__ = 0;
        globalThis.__SWIM_REV180_PHASEA_SEC__ = 0;
        clearCanalAxisGlobals();
        return {
          ok: true,
          reason: "state_changed:" + s1,
          reachedLand: false,
          climbsAttempted: climbsAttempted,
          elapsed: elapsed,
        };
      }

      // FSM v231d (#2807/#2811 E329 c02/c08): Instant dry-land fast-abort inside `swim_to_shore_sf`!
      // Immediately abort on tick 0 (`0` seawall_ladder_climb_up / `0` post_swim_inland_sprint ticks!) if GPU
      // `obs.dynamicTruth.physInWater === false` OR strict dry-concrete signature (`waterFrac < 0.03 &&
      // mgWaterMax <= 0.01 && mgRoadAhead >= 0.50 && mgLandConf >= 0.70` with NO `潛水`/`上浮`/`游泳` OCR)!
      const dtSwimPre = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      const swimOcrFastPre = detectSwimOcrPrompt(obs);
      const diveCvFastPre = (ctx && s1 !== "in_vehicle" && !(dtSwimPre && dtSwimPre.physSeatedInCar === true)) ? matchSwimDivePromptCv(obs, ctx) : 0.0;
      // FSM v235n (E428 c05–c09 16,751-frame / 6-min under-bridge `pos:fsm_zero_yield_guard` P0 deadlock cure!):
      // `isInWaterNow` treats BOTH `swimOcrFastPre` AND `diveCvFastPre >= 0.78` (live bottom-right `潛水 R1` CV!)
      // as authoritative swimming even under a concrete bridge (`roadAhead=1.0, landConf=0.955, waterFrac=0.0052`).
      // Exempt `liveDivePromptFastPre` identically inside `swim_to_shore_sf` so it NEVER fast-aborts on tick 0 with
      // 0 yields, and clear `__RECENT_SWIM_OCR_SEC__ = 0` when genuine dry-land fast-abort fires!
      const liveDivePromptFastPre = Boolean(swimOcrFastPre || diveCvFastPre >= 0.78);
      if (liveDivePromptFastPre) {
        globalThis.__RECENT_SWIM_OCR_SEC__ = 4.5;
        recentSwimOcrInLoopSec = 4.5;
      }
      const recentSwimOcrStickyPre = Boolean(
        ((Number(globalThis.__RECENT_SWIM_OCR_SEC__) || 0.0) > 0.0 || recentSwimOcrInLoopSec > 0.0) &&
        s1 !== "in_vehicle" &&
        !(dtSwimPre && dtSwimPre.physSeatedInCar === true) &&
        !(Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) > 0) &&
        (liveDivePromptFastPre || !isStrictDryConcreteWaterVeto(obs))
      );
      const dualFlankCanalPre = isDualFlankCanalWaterNow(obs, ctx, { alreadyInSwim: true, noTick: true });
      const canalAxisKeepSwimPre = Boolean(canalAxisLeftSec > 0.0 && (liveDivePromptFastPre || !isStrictDryConcreteWaterVeto(obs)));
      const gpuDryFastAbort = Boolean(
        rev180LeftSec <= 0 &&
        !canalAxisKeepSwimPre &&
        dtSwimPre &&
        dtSwimPre.physInWater === false &&
        !liveDivePromptFastPre &&
        !recentSwimOcrStickyPre &&
        !dualFlankCanalPre
      );
      const concreteDryFastAbort = Boolean(
        rev180LeftSec <= 0 &&
        !everSawRealWaterEvidence &&
        !liveDivePromptFastPre &&
        !recentSwimOcrStickyPre &&
        (dtSwimPre !== null || s1 === "in_water") &&
        isStrictDryConcreteWaterVeto(obs)
      );
      if (gpuDryFastAbort || concreteDryFastAbort) {
        globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
        globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
        globalThis.__SWIM_REENTRY_STREAK__ = 0;
        globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
        globalThis.__SWIM_REV180_LEFT_SEC__ = 0;
        globalThis.__SWIM_REV180_PHASEA_SEC__ = 0;
        globalThis.__SWIM_V_CORNER_TRAP_SEC__ = 0;
        globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0;
        clearCanalAxisGlobals();
        return {
          ok: true,
          reason: gpuDryFastAbort ? "gpu_dry_land_fast_abort" : "dry_concrete_false_water_fast_abort",
          reachedLand: true,
          falseWaterAborted: true,
          climbsAttempted: climbsAttempted,
          elapsed: elapsed,
        };
      }

      // Pit Stop 40 (#640 Fix A — c06_60s.jpg & c07_20s.jpg dark-palm-bush false `s1="in_water"`):
      // Real water ALWAYS displays the bottom-right `潛水 R1` prompt. If `swim_to_shore_sf` runs >= 8.0s
      // with ZERO `潛水 R1` hits, Jason is occluded by dark palm fronds on dry land! Immediately abort swim,
      // back out of the bush (`ly=+0.95` for 1.5s), steer 2.0s toward `maxRoad9`, and apply a 15s cooldown!
      const diveNowSc = matchSwimDivePromptCv(obs, ctx);
      const swimOcrInLoop = detectSwimOcrPrompt(obs);
      if (swimOcrInLoop) {
        recentSwimOcrInLoopSec = 3.5;
        globalThis.__RECENT_SWIM_OCR_SEC__ = 3.0;
      } else if (recentSwimOcrInLoopSec > 0) {
        recentSwimOcrInLoopSec = Math.max(0, recentSwimOcrInLoopSec - dt);
      }
      const hasWaterFracInLoop = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
      const waterFracInLoop = hasWaterFracInLoop ? Number(obs.waterFrac) : 0.0;
      const mgLoopPre = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      const mgWaterSumLoop = mgLoopPre
        ? ((Number(mgLoopPre.waterAhead) || 0) + (Number(mgLoopPre.waterLeft) || 0) + (Number(mgLoopPre.waterRight) || 0))
        : 0.0;
      if (
        diveNowSc >= SWIM_DIVE_R1_PROMPT_SIG.matchThreshold ||
        swimOcrInLoop ||
        waterFracInLoop >= 0.02 ||
        mgWaterSumLoop >= 0.15
      ) {
        everSawRealWaterEvidence = true;
      }
      // v211 Fix 1 (#2028 E267 EV1): Fast-abort inside `swim_to_shore_sf` after >=1.8s of dry-asphalt 1★ blue-flash
      // radar false water (`wf<0.02`, `mgWaterSum<0.15`, no swim OCR/CV) WITHOUT arming post-swim inland/ladder timers!
      if (!everSawRealWaterEvidence && isDryPoliceBlueFlashWaterVeto(obs, ctx, { divePromptSc: diveNowSc })) {
        dryBlueFlashFalseWaterSec += dt;
        if ((dryBlueFlashFalseWaterSec + 1e-6) >= 1.8) {
          globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
          return {
            ok: true,
            reason: "dry_blue_flash_false_water_aborted",
            reachedLand: true,
            falseWaterAborted: true,
            climbsAttempted: climbsAttempted,
            elapsed: elapsed,
          };
        }
      } else {
        dryBlueFlashFalseWaterSec = 0;
      }
      // FSM v225l (#2375 P0 #2 — E296 c05 dry-land sky-stare `in_water` fast-abort inside `swim_to_shore_sf`):
      // ONLY while `s1 === "in_water"` (NOT `s1 === "on_foot"`, preserving normal `reached_shore` & active `rev180`!),
      // when SemSeg proves `waterFrac < 0.02` AND `minimapGeo` proves dry land (`landConf >= 0.35 && wA/wL/wR < 0.08`)
      // with zero swim OCR / real water evidence for `>= 1.0s`, abort immediately back to on-foot navigation!
      if (s1 === "in_water" && rev180LeftSec <= 0 && !everSawRealWaterEvidence && !swimOcrInLoop && hasWaterFracInLoop && waterFracInLoop < 0.02 && isDryLandMinimapVeto(obs) && diveNowSc < 0.85) {
        dryLandSkyStareWaterSec += dt;
        if ((dryLandSkyStareWaterSec + 1e-6) >= 1.0) {
          globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
          return {
            ok: true,
            reason: "dry_land_sky_stare_water_veto",
            reachedLand: true,
            falseWaterAborted: true,
            climbsAttempted: climbsAttempted,
            elapsed: elapsed,
          };
        }
      } else {
        dryLandSkyStareWaterSec = 0;
      }
      if (diveNowSc >= SWIM_DIVE_R1_PROMPT_SIG.matchThreshold || swimOcrInLoop || waterFracInLoop >= 0.22 || dualFlankCanalPre) {
        everSawDivePrompt = true;
        noDivePromptSec = 0;
      } else if (!everSawDivePrompt && (s1 === "in_water" || hasActiveState(obs, "is_in_water") || outOfWaterSec < 0.5)) {
        noDivePromptSec += dt;
        if (noDivePromptSec >= foliageNoDiveAbortSec) {
          foliageFalseWaterCooldownSec = 15.0;
          globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
          // Epoch 41 Mid-Run Hotfix #1 (live_t2m40s/t3m15s.jpg V-shaped palm-tree planter pocket):
          // Back out toward the WIDER OPEN DEPTH side (`uL >= uR ? -1 : +1`, NOT into the close teal wall!),
          // vault low planter lip (`square`), then sprint 3.5s strictly toward deep open exit (`D >= 0.55` gate on R
          // so close walls misclassified as road `r9=0.38` at `D=0.25..0.39` NEVER pull Jason back into the wall)!
          const hoodF0 = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.5, 0.5, 0.5];
          const openSideSign = (Number(hoodF0[0]) || 0) >= (Number(hoodF0[2]) || 0) ? -1.0 : 1.0;
          let bt = 0;
          while (bt < 2.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield {
              lx: 0.85 * openSideSign,
              ly: 1.0,
              rx: 0.45 * openSideSign,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:foliage_false_water_escape",
            };
            const bdt = stepDt(ctx.obs);
            bt += bdt;
            elapsed += bdt;
          }
          let vt = 0;
          while (vt < 0.18 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["square"],
              stage: "qte_mash_square",
              tag: "pos:foliage_false_water_escape",
            };
            const vdt = stepDt(ctx.obs);
            vt += vdt;
            elapsed += vdt;
          }
          let rt = 0;
          while (rt < 3.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            const curO = ctx.obs || {};
            const r9f = Array.isArray(curO.corridorRoad9) && curO.corridorRoad9.length === 9 ? curO.corridorRoad9 : null;
            const d9f = Array.isArray(curO.corridorDepth9) && curO.corridorDepth9.length === 9 ? curO.corridorDepth9 : null;
            let bestBi = 4;
            let bestSc = -1;
            if (r9f || d9f) {
              for (let bi = 0; bi < 9; bi++) {
                const rv = r9f ? (Number(r9f[bi]) || 0) : 0;
                const dv = d9f ? (Number(d9f[bi]) || 0.5) : 0.5;
                // Only add road bonus when bin is genuinely OPEN (`dv >= 0.55`) — never steer into a 0.25m wall!
                const sc = dv >= 0.55 ? (2.5 * rv + 1.0 * dv) : (dv * 0.6);
                if (sc > bestSc) { bestSc = sc; bestBi = bi; }
              }
            }
            const xTgt = CORRIDOR_X[bestBi];
            yield {
              lx: clamp(xTgt * 0.85, -0.85, 0.85),
              ly: -1.0,
              rx: clamp(xTgt * 0.40, -0.42, 0.42),
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: ["cross"],
              stage: "on_foot",
              tag: "pos:foliage_false_water_escape",
            };
            const rdt = stepDt(ctx.obs);
            rt += rdt;
            elapsed += rdt;
          }
          return {
            ok: true,
            reason: "foliage_false_water_escaped",
            reachedLand: true,
            climbsAttempted: climbsAttempted,
            elapsed: elapsed,
          };
        }
      }

      if (!isInWaterNow(obs, ctx, { alreadyInSwim: true })) {
        outOfWaterSec += dt;
        const mgExitPre = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const exitWaterSumPre = mgExitPre
          ? ((Number(mgExitPre.waterAhead) || 0) + (Number(mgExitPre.waterLeft) || 0) + (Number(mgExitPre.waterRight) || 0))
          : 0.0;
        const exitRoadFracPre = Number(obs.roadFrac) || 0.0;
        const exitRoad9Pre = extractRoad9(obs).R;
        let exitMaxRoad9Pre = 0.0;
        for (let ri = 0; ri < 9; ri++) { if (exitRoad9Pre[ri] > exitMaxRoad9Pre) exitMaxRoad9Pre = exitRoad9Pre[ri]; }
        const minimapSaysWaterPre = Boolean(
          mgExitPre &&
          Number(mgExitPre.landConf) >= 0.45 &&
          (
            (exitWaterSumPre >= 0.65 && (Number(mgExitPre.roadAhead) || 0) < 0.08) ||
            (exitWaterSumPre >= 0.85 && exitMaxRoad9Pre < 0.08)
          )
        );
        // v166-pit194 (#1329 E194 c06/c07 under wooden pier timber beams): Floating brown river debris reads
        // `roadFrac=0.23` while minimap still shows open cyan river ahead (`wA>=0.15, |landBearing|>=0.60, landConf>=0.45`)!
        // Genuine dry-pier exits (`E179 c08`, `E166 c06`) ALWAYS have `wA === 0.00` (6/6)!
        const riverStillAheadUnderPierExit = Boolean(
          mgExitPre &&
          Number(mgExitPre.landConf) >= 0.45 &&
          (Number(mgExitPre.waterAhead) || 0) >= 0.15 &&
          Math.abs(Number(mgExitPre.landBearing) || 0) >= 0.60
        );
        // v193 (E224 c10..c14 6,800f dark-water `s1="in_vehicle"` spoof & c13@1777 mid-swim Pause Map open!):
        // NEVER exit `swim_to_shore_sf` on dark-water `s1 === "in_vehicle"` reflections while `潛水` OCR is visible
        // (or within 3.5s of `潛水` OCR without active driving GPS `>= 0.35`), AND when live `obs.traffic` exists
        // require real GPS (`>= 0.35`) or sustained `egoCarVisible && egoCarCoverage >= 0.35` (`>= 0.45s`)!
        const gpsExitSw = (Number(obs.minimapGpsConf) || 0) >= 0.35;
        const hasTrafficSw = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible !== undefined);
        const egoCarExitSw = Boolean(hasTrafficSw && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35);
        const rawInVehExitAllowed = Boolean(
          s1 === "in_vehicle" &&
          !swimOcrInLoop &&
          (gpsExitSw || (recentSwimOcrInLoopSec <= 0 && (!hasTrafficSw || egoCarExitSw)))
        );
        if (rawInVehExitAllowed) {
          swimInVehExitHoldSec += dt;
        } else {
          swimInVehExitHoldSec = 0;
        }
        const confirmedInVehExitSw = Boolean(
          rawInVehExitAllowed && (gpsExitSw || !hasTrafficSw || (swimInVehExitHoldSec + 1e-6) >= 0.45)
        );
        // v212 Fix 1B (#2036 E269 c16 f=153..348): Inside a recessed concrete boat-slip, wet gray walls spoof
        // `roadFrac=0.22` & `mg=(0,0,0,lc=0.90)` while `corridorRoad9=0` & `bev.frontStaticMax=0.87..0.96`!
        // Never treat a BEV vertical seawall corner with zero corridor road as genuine dry land, and NEVER abort
        // an active 180° open-channel escape (`rev180LeftSec > 0`) without real open-street corroboration!
        const bevExitPre = readObsBevSurv(obs);
        const fsExitPre = (bevExitPre && bevExitPre.frontStaticMax !== undefined && bevExitPre.frontStaticMax !== null && Number.isFinite(Number(bevExitPre.frontStaticMax)))
          ? Number(bevExitPre.frontStaticMax) : 0.0;
        const hasBfcExitPre = Boolean(bevExitPre && bevExitPre.bestFwdClearM !== undefined && bevExitPre.bestFwdClearM !== null && Number.isFinite(Number(bevExitPre.bestFwdClearM)));
        const bfcExitPre = hasBfcExitPre ? Number(bevExitPre.bestFwdClearM) : 99.0;
        const bevWallAheadExitPre = Boolean(
          fsExitPre >= 0.65 || (hasBfcExitPre && bfcExitPre <= 1.0 && fsExitPre >= 0.45)
        );
        const bevSeawallCornerNotDry = Boolean(bevWallAheadExitPre && exitMaxRoad9Pre < 0.25);
        const genuinelyOnDryLand = Boolean(
          confirmedInVehExitSw ||
          (!minimapSaysWaterPre && !riverStillAheadUnderPierExit && !bevSeawallCornerNotDry && (
            exitRoadFracPre >= 0.05 ||
            exitMaxRoad9Pre >= 0.10 ||
            (mgExitPre && Number(mgExitPre.landConf) >= 0.50 && exitWaterSumPre < 0.35) ||
            (!mgExitPre && exitRoadFracPre >= 0.02)
          ))
        );
        const mgBridgeTrapExit = Boolean(
          mgExitPre &&
          (Number(mgExitPre.roadAhead) || 0) >= 0.80 &&
          (Number(mgExitPre.landConf) || 0) >= 0.85 &&
          (Number(mgExitPre.waterAhead) || 0) <= 0.05
        );
        // v139-pit164 (#1135) + v174 (#1455) + v193 (c13@1773) + v212 (E269 c16 f=200..360):
        // Flat sunlit green canal water spoofs `s1="on_foot"`, `fs=0`, `r9max=0.83`, `rf=0.38`, `mg=(0,0,0,lc=0.91)`
        // right in the middle of `rev180`! NEVER abort an active `rev180LeftSec > 0` open-channel swim-out early on
        // `s1 !== "in_vehicle"` — let the timed 180° escape finish cleanly (still exits immediately on confirmedInVeh/menu/map)!
        const nonSwimOnFootExit = Boolean(
          s1 !== "in_vehicle" &&
          recentSwimOcrInLoopSec <= 0 &&
          outOfWaterSec >= p.shoreExitConfirmSec &&
          !(rev180LeftSec > 0) &&
          !(underBridgeBreakoutLeftSec > 0 && mgBridgeTrapExit)
        );
        if (confirmedInVehExitSw || nonSwimOnFootExit) {
          globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
          globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = 0;
          globalThis.__SWIM_SEAWALL_TRAP_SEC__ = 0;
          globalThis.__SWIM_DETOUR_LEFT_SEC__ = 0;
          globalThis.__SWIM_DETOUR_AWAY_SEC__ = 0;
          globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = 0;
          if (confirmedInVehExitSw || (genuinelyOnDryLand && !mgBridgeTrapExit)) {
            globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__ = 0;
            globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__ = 0;
            globalThis.__SWIM_UNDER_BRIDGE_TURN_SEC__ = 0;
          }
          if (genuinelyOnDryLand) {
            globalThis.__SWIM_V_CORNER_TRAP_SEC__ = 0;
            globalThis.__SWIM_DETOUR_COMPLETED_COUNT__ = 0;
            globalThis.__SWIM_REV180_LEFT_SEC__ = 0;
            globalThis.__SWIM_REV180_PHASEA_SEC__ = 0;
            globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
            globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
            clearCanalAxisGlobals();
          }
          const fullDryStreetExitSw = Boolean(
            confirmedInVehExitSw || (
              genuinelyOnDryLand &&
              !bevWallAheadExitPre &&
              exitMaxRoad9Pre >= 0.45 &&
              exitRoadFracPre >= 0.25 &&
              (!mgExitPre || exitWaterSumPre < 0.10)
            )
          );
          if (fullDryStreetExitSw) {
            globalThis.__SWIM_REENTRY_STREAK__ = 0;
            globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
          } else if (!(dryBlueFlashFalseWaterSec > 0 && !everSawRealWaterEvidence)) {
            const prevReStr = (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0
              ? (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) : 0;
            globalThis.__SWIM_REENTRY_STREAK__ = prevReStr + 1;
            globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 30.0;
          }
          if (!confirmedInVehExitSw && !(dryBlueFlashFalseWaterSec > 0 && !everSawRealWaterEvidence)) {
            globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 12.0;
            const banPostSwimInland = Boolean(
              (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) >= 2 || bevSeawallCornerNotDry
            );
            // v141-pit166 + v208 + v212: Arm 8.0s post-swim inland sprint on genuine pier/ladder exits,
            // but BAN forward inland sprint when bouncing repeatedly in water (>=2x/30s) or facing a BEV seawall corner!
            globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = banPostSwimInland ? 0.0 : 8.0;
            globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 35.0;
            globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0.0;
            globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
            globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
            globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = 0.0;
            globalThis.__MARINA_PIER_STALL_SEC__ = 0.0;
            globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = 0.0;
            globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0.0;
            globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 0.0;
            globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.0;
            globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0.0;
            // FSM v230g.1 (#2455 E304 c05 t=60.5..65s seawall ladder grab & drop cure!):
            // If we just tapped `square` (`swim_to_shore_climb_square`) within the last 4.0s against a seawall
            // (not already on a wide dry street), lock pure vertical climb (`__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 5.0`)
            // and wipe stale dry-patio timers so `patio_enclosure_road_exit`/`marina_pier_escape` (`ly=+0.50`) NEVER
            // pull Jason back down off the vertical ladder into the canal!
            if (climbsAttempted > 0 && (elapsed - lastClimbSquareElapsed) <= 4.0 && !fullDryStreetExitSw && !swimOcrInLoop) {
              globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 5.0;
              globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
              globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
              globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
              globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
            }
          }
          return {
            ok: true,
            reason: "reached_shore",
            s1: s1,
            reachedLand: true,
            climbsAttempted: climbsAttempted,
            elapsed: elapsed,
          };
        }
      } else {
        outOfWaterSec = 0;
        swimInVehExitHoldSec = 0;
      }

      const hood = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3
        ? obs.upperHoodLCR
        : [0.85, 0.85, 0.85];
      const uL = clamp(Number(hood[0]), 0.0, 1.0);
      const uC = clamp(Number(hood[1]), 0.0, 1.0);
      const uR = clamp(Number(hood[2]), 0.0, 1.0);
      const motion = Number(obs.motion) || 0;
      const D = extractDepth9(obs, uL, uC, uR);
      const R = extractRoad9(obs).R;

      const shore = pickShoreDirection(D, R, uL, uC, uR, scanSign);
      const pillarCenterSwim = Number(obs.pillarCenterProx) || 0;
      const hasMmDiffSwim = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmDiffSwim = hasMmDiffSwim ? Number(obs.minimapDiff) : 99.0;
      const mgDetPre = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      const mgDetWA = mgDetPre ? (Number(mgDetPre.waterAhead) || 0.0) : 1.0;
      const mgDetWL = mgDetPre ? (Number(mgDetPre.waterLeft) || 0.0) : 0.0;
      const mgDetWR = mgDetPre ? (Number(mgDetPre.waterRight) || 0.0) : 0.0;
      const mgDetConf = mgDetPre ? (Number(mgDetPre.landConf) || 0.0) : 0.0;
      const mgDetLB = (mgDetPre && Number.isFinite(Number(mgDetPre.landBearing))) ? Number(mgDetPre.landBearing) : 0.0;
      const mgDetRA = mgDetPre ? (Number(mgDetPre.roadAhead) || 0.0) : 0.0;
      // v182 (#1542 E212 c10..c18 12.5m night-canal doughnut spin cure!):
      // When high-confidence `minimapGeo` confirms wide-open water straight ahead (`waterAhead >= 0.70, landConf >= 0.30`)
      // AND depth/pillar sensors confirm no wall ahead (`uC >= 0.45 && pillarCenterSwim < 0.72`), normal slow swimming
      // (`mmd=1.0..2.4`) MUST NEVER trigger `mmSeawallPin` -> `frontWallClose` -> doughnut spinning!
      // Also NEVER accumulate `swimMmStuckSec` during an active `committedTurnLeftSec > 0` turn (which naturally slows mmd)!
      const openWaterAheadConfirmed = Boolean(
        mgDetPre && mgDetConf >= 0.30 && mgDetWA >= 0.70 && uC >= 0.45 && pillarCenterSwim < 0.72
      );
      // Pit Stop 64 (#754 Epoch 64 c04 barnacle bridge pilings `mmD = 2.26..2.41` during 2★ police minimap flash):
      // Raise seawall minimapDiff pin ceiling to `< 2.5` for `>= 2.0s` (with gentle decay below 4.0) so bumping
      // pilings with a flashing minimap reliably enters the 90° parallel camera-turn escape!
      if (hasMmDiffSwim && !openWaterAheadConfirmed && committedTurnLeftSec <= 0) {
        if (mmDiffSwim < 2.5) swimMmStuckSec += dt;
        else if (mmDiffSwim >= 4.0) swimMmStuckSec = 0;
        else swimMmStuckSec = Math.max(0, swimMmStuckSec - dt * 0.35);
      } else {
        swimMmStuckSec = 0;
      }
      const mmSeawallPin = hasMmDiffSwim && !openWaterAheadConfirmed && (swimMmStuckSec + 1e-6) >= 2.0;
      // NOTE: Do NOT use D[4] here — Jason's own swimming head/back dips D[4] to 0.22..0.25 in open water!
      const frontWallClose = (uC < 0.35) || (pillarCenterSwim >= 0.72) || mmSeawallPin;
      sinceLastClimbSec += dt;
      strokeClock += dt;

      // FSM v235b Fix #2b (#3472 E413 c08..c09 Murky Canal 180s Vertical Seawall Trap Cure):
      // When swimming inside a concrete canal (`mg.waterLeft >= 0.25 || mg.waterRight >= 0.25` with combined flank
      // water `>= 0.60` and sheer seawall straight ahead `wA <= 0.15`), let the initial `3.0s` `seawall_ladder_sweep`
      // probe run cleanly (preserving `Gate #83` / `Unit #681`), then COMMIT to ONE persistent parallel canal-axis
      // direction (`canalAxisDir`: clearer water flank `wR >= wL ? +1 : -1`) for `18.0s` straight sprint-swim (`cross`)
      // instead of oscillating `lx=-0.75 <-> +0.75` around the same 5m span or letting `under_bridge` hijack!
      // Only flips direction ONCE after `>= 15.0s` if blocked at a genuine canal dead-end; alternates `_b` every 9.0s (0 K5)!
      const hasFlowCanalPre = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowCanalPre = hasFlowCanalPre ? Number(obs.flowMagMean) : 99.0;
      const hasExplicitD9CanalPre = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 && Number.isFinite(Number(obs.corridorDepth9[4]));
      const cd4CanalPre = hasExplicitD9CanalPre ? Number(obs.corridorDepth9[4]) : D[4];
      const zeroProgCanalPre = Boolean(
        (hasMmDiffSwim && mmDiffSwim < 2.5) ||
        (hasFlowCanalPre && flowCanalPre < 0.018) ||
        (dtSwimPre && dtSwimPre.physMoving === false && Number(dtSwimPre.physSpeedMps || 0) < 0.40)
      );
      const canalWallFlankPre = Boolean(
        dtSwimPre !== null &&
        mgDetPre &&
        mgDetWA <= 0.15 &&
        (mgDetWL >= 0.35 || mgDetWR >= 0.35) &&
        (mgDetWL + mgDetWR) >= 0.60
      );
      const canalSeawallBlockedPre = Boolean(
        canalWallFlankPre &&
        !openWaterAheadConfirmed && (
          (hasExplicitD9CanalPre && cd4CanalPre < 0.32) ||
          zeroProgCanalPre ||
          frontWallClose ||
          (mgDetRA >= 0.75 && mgDetConf >= 0.85)
        )
      );
      if (mgDetPre && mgDetWA >= 0.35 && uC >= 0.50 && !zeroProgCanalPre && canalAxisLeftSec <= 0) {
        canalSeawallStallSec = Math.max(0.0, canalSeawallStallSec - dt * 2.0);
        globalThis.__SWIM_CANAL_SEAWALL_STALL_SEC__ = canalSeawallStallSec;
      } else if (canalAxisLeftSec <= 0 && canalSeawallBlockedPre) {
        canalSeawallStallSec += dt;
        globalThis.__SWIM_CANAL_SEAWALL_STALL_SEC__ = canalSeawallStallSec;
        if ((canalSeawallStallSec + 1e-6) >= 3.0) {
          if (canalAxisDir === 0.0) {
            canalAxisDir = (mgDetWR >= mgDetWL) ? 1.0 : -1.0;
          }
          canalAxisTurnSec = 2.4;
          canalAxisLeftSec = 18.0;
          canalAxisElapsedSec = 0.0;
          canalAxisDeadEndSec = 0.0;
          canalAxisClimbProbeClock = 0.0;
          seawallDiagSweepLeftSec = 0.0;
          underBridgeTrapSec = 0.0;
          underBridgeBreakoutLeftSec = 0.0;
          globalThis.__SWIM_CANAL_AXIS_DIR__ = canalAxisDir;
          globalThis.__SWIM_CANAL_AXIS_TURN_SEC__ = canalAxisTurnSec;
          globalThis.__SWIM_CANAL_AXIS_LEFT_SEC__ = canalAxisLeftSec;
          globalThis.__SWIM_CANAL_AXIS_ELAPSED_SEC__ = canalAxisElapsedSec;
          globalThis.__SWIM_CANAL_AXIS_DEADEND_SEC__ = 0.0;
          globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__ = 0.0;
          globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__ = 0.0;
        }
      }
      if (canalAxisLeftSec > 0.0) {
        const periodCa = Math.max(0.18, p.strokePulsePeriodSec);
        const strokeTapCa = (strokeClock % periodCa) < (periodCa * 0.45);
        const inTurnCa = canalAxisTurnSec > 0.0;
        canalAxisLeftSec = Math.max(0.0, canalAxisLeftSec - dt);
        canalAxisTurnSec = Math.max(0.0, canalAxisTurnSec - dt);
        canalAxisElapsedSec += dt;
        canalAxisTagClock += dt;
        canalAxisClimbProbeClock += dt;
        if (!inTurnCa && uC < 0.25 && zeroProgCanalPre) {
          canalAxisDeadEndSec += dt;
        } else {
          canalAxisDeadEndSec = Math.max(0.0, canalAxisDeadEndSec - dt * 1.5);
        }
        // Only flip direction ONCE after >= 15.0s committed one-way parallel swim if genuinely dead-ended!
        const canalDeadEndFlip = Boolean(
          canalAxisFlips < 1 &&
          canalAxisElapsedSec >= 15.0 && (
            canalAxisDeadEndSec >= 2.5 ||
            canalAxisLeftSec <= 0.0
          )
        );
        if (canalDeadEndFlip) {
          canalAxisFlips++;
          canalAxisDir = -canalAxisDir;
          canalAxisTurnSec = 2.6;
          canalAxisLeftSec = 18.0;
          canalAxisElapsedSec = 0.0;
          canalAxisDeadEndSec = 0.0;
        }
        globalThis.__SWIM_CANAL_AXIS_DIR__ = canalAxisDir;
        globalThis.__SWIM_CANAL_AXIS_TURN_SEC__ = canalAxisTurnSec;
        globalThis.__SWIM_CANAL_AXIS_LEFT_SEC__ = canalAxisLeftSec;
        globalThis.__SWIM_CANAL_AXIS_ELAPSED_SEC__ = canalAxisElapsedSec;
        globalThis.__SWIM_CANAL_AXIS_FLIPS__ = canalAxisFlips;
        globalThis.__SWIM_CANAL_AXIS_DEADEND_SEC__ = canalAxisDeadEndSec;
        globalThis.__SWIM_CANAL_AXIS_TAG_CLOCK__ = canalAxisTagClock;
        const caTagPhase = Math.floor(canalAxisTagClock / 9.0) % 2;
        const caTag = caTagPhase === 1 ? "pos:swim_to_shore_canal_axis_b" : "pos:swim_to_shore_canal_axis";
        if (!inTurnCa && uC < 0.40 && canalAxisClimbProbeClock >= 4.5) {
          canalAxisClimbProbeClock = 0.0;
          climbsAttempted++;
          lastClimbSquareElapsed = elapsed;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["square"],
            stage: "qte_mash_square",
            tag: "pos:swim_to_shore_climb_square",
          };
          elapsed += dt;
          continue;
        }
        const caLx = inTurnCa
          ? clamp(canalAxisDir * 0.85, -0.85, 0.85)
          : clamp(canalAxisDir * 0.20, -0.85, 0.85);
        const caLy = inTurnCa
          ? (uC < 0.30 ? 0.25 : -0.45)
          : -1.0;
        const caRx = inTurnCa
          ? clamp(canalAxisDir * 0.42, -0.42, 0.42)
          : (uC < 0.45 ? clamp(canalAxisDir * 0.30, -0.42, 0.42) : 0.0);
        yield {
          lx: caLx,
          ly: caLy,
          rx: caRx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: strokeTapCa ? ["cross"] : [],
          stage: "on_foot",
          tag: caTag,
        };
        elapsed += dt;
        continue;
      }

      // Pit Stop 105 (#918 E105 c06–c07 3m Un-Climbable Vertical Seawall + Barnacle Boulders Trap!):
      // When jammed in water >18s against an un-climbable vertical concrete seawall (`minimapGeo.waterAhead < 0.12 && landConf >= 0.75`)
      // with `climbsAttempted >= 2` or `wallFollow` failing >16s, STOP pushing head-first into `landBearing`!
      // Run uninterrupted `pos:swim_to_shore_seawall_detour` (Phase A 2.5s away toward open water + Phase B 12.0s parallel offshore)!
      const jammedAgainstSeawallNow = Boolean(mgDetPre && mgDetWA < 0.12 && mgDetConf >= 0.75);
      // v174-e204-gwagon-bridge-cure (#1455 E204 c16..c19 318s under wooden bridge deck):
      // Overhead road deck paints `roadAhead >= 0.80 && landConf >= 0.85 && waterAhead <= 0.05` directly over water!
      // Exclude concrete canal seawalls with strong flank water (`canalWallFlankPre`) handled by committed canal-axis swim!
      const mgBridgeTrapNow = Boolean(!canalWallFlankPre && mgDetPre && mgDetRA >= 0.80 && mgDetConf >= 0.85 && mgDetWA <= 0.05);
      if (mgDetPre && mgDetWA >= 0.15) {
        underBridgeTrapSec = 0;
        underBridgeBreakoutLeftSec = 0;
        underBridgeTurnSec = 0;
        globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__ = 0;
        globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__ = 0;
        globalThis.__SWIM_UNDER_BRIDGE_TURN_SEC__ = 0;
      } else if (mgBridgeTrapNow) {
        if (underBridgeBreakoutLeftSec <= 0) {
          underBridgeTrapSec += dt;
          globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__ = underBridgeTrapSec;
          if ((underBridgeTrapSec + 1e-6) >= 8.0) {
            const brPh = Number(globalThis.__SWIM_UNDER_BRIDGE_PHASE__) || 0;
            underBridgeBreakoutDir = (brPh % 2 === 0) ? 1.0 : -1.0;
            globalThis.__SWIM_UNDER_BRIDGE_PHASE__ = (brPh + 1) % 2;
            underBridgeBreakoutLeftSec = 12.0;
            underBridgeTurnSec = 2.5;
            underBridgeTrapSec = 0;
            globalThis.__SWIM_UNDER_BRIDGE_TRAP_SEC__ = 0;
            globalThis.__SWIM_UNDER_BRIDGE_DIR__ = underBridgeBreakoutDir;
            globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__ = underBridgeBreakoutLeftSec;
            globalThis.__SWIM_UNDER_BRIDGE_TURN_SEC__ = underBridgeTurnSec;
          }
        }
      }
      if (underBridgeBreakoutLeftSec > 0) {
        const periodBr = Math.max(0.18, p.strokePulsePeriodSec);
        const strokeTapBr = (strokeClock % periodBr) < (periodBr * 0.45);
        const turningOutBr = underBridgeTurnSec > 0;
        const brLx = turningOutBr
          ? clamp(underBridgeBreakoutDir * 0.85, -0.85, 0.85)
          : clamp(underBridgeBreakoutDir * 0.45, -0.85, 0.85);
        const brLy = turningOutBr
          ? (uC < 0.45 ? 0.35 : -0.75)
          : -1.0;
        const brRx = turningOutBr
          ? clamp(underBridgeBreakoutDir * 0.42, -0.42, 0.42)
          : (uC < 0.42 ? clamp(underBridgeBreakoutDir * 0.40, -0.42, 0.42) : 0.0);
        underBridgeBreakoutLeftSec = Math.max(0, underBridgeBreakoutLeftSec - dt);
        underBridgeTurnSec = Math.max(0, underBridgeTurnSec - dt);
        globalThis.__SWIM_UNDER_BRIDGE_BREAKOUT_LEFT_SEC__ = underBridgeBreakoutLeftSec;
        globalThis.__SWIM_UNDER_BRIDGE_TURN_SEC__ = underBridgeTurnSec;
        yield {
          lx: brLx,
          ly: brLy,
          rx: brRx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: strokeTapBr ? ["cross"] : [],
          stage: "on_foot",
          tag: "pos:swim_to_shore_under_bridge",
        };
        elapsed += dt;
        continue;
      }
      const riverStillAheadUnderPierNow = Boolean(
        mgDetPre &&
        mgDetConf >= 0.45 &&
        mgDetWA >= 0.15 &&
        Math.abs(mgDetLB) >= 0.60
      );

      // v139-pit164 (#1135 E164 c03..c07 408s steel barge hull + concrete seawall V-corner water trap!):
      // v166-pit194 (#1329 E194 c06/c07 under wooden pier timber beams):
      //  - Also detect under-pier stagnant-flow pin (`flow < 0.020 && landConf >= 0.50 && wA >= 0.15 && |lB| >= 0.70`),
      //  - Gate `mmDiff >= 6.5` decay on `(!hasFlowSw || flowSw >= 0.024)` so arrow-rotation spoof doesn't reset timer,
      //  - Alternate `rev180TurnSign` parity via `__SWIM_REV180_PHASE__` when `wL===0 && wR===0 && |uL-uR|<0.08`!
      const hasFlowSw = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowSw = hasFlowSw ? Number(obs.flowMagMean) : 99.0;
      const leftPinchD = Math.min(uL, D[0], D[1]);
      const rightPinchD = Math.min(uR, D[7], D[8]);
      const bothSidesVNotch = Boolean(leftPinchD < 0.42 && rightPinchD < 0.42 && (uC >= 0.50 || D[4] >= 0.55));
      const sideWallLowFlowPin = Boolean(
        hasFlowSw && flowSw < 0.020 && (
          leftPinchD < 0.46 ||
          rightPinchD < 0.46 ||
          frontWallClose ||
          (mgDetConf >= 0.50 && (mgDetWL + mgDetWR) >= 0.85 && Math.min(mgDetWL, mgDetWR) <= 0.15) ||
          // v182 (#1542): Gate Pit Stop 194 under-pier clause strictly on enclosed pier sides (`wA < 0.70 && max(wL,wR) < 0.50`)
          // so wide-open mid-canal water (`wA=1.00, wL=1.00, wR=1.00`) NEVER triggers false 180° bounces!
          (mgDetConf >= 0.50 && mgDetWA >= 0.15 && mgDetWA < 0.70 && Math.max(mgDetWL, mgDetWR) < 0.50 && Math.abs(mgDetLB) >= 0.70)
        )
      );
      const mmLowProgDeadEnd = Boolean(
        hasMmDiffSwim && mmDiffSwim < 2.2 && motion < 2.5 &&
        (leftPinchD < 0.48 || rightPinchD < 0.48 || frontWallClose)
      );
      if (rev180LeftSec <= 0 && seawallDetourLeftSec <= 0) {
        if (bothSidesVNotch && ((hasFlowSw && flowSw < 0.024) || (hasMmDiffSwim && mmDiffSwim < 3.5) || motion < 2.5)) {
          vCornerTrapSec += dt * 3.0;
        } else if (sideWallLowFlowPin || mmLowProgDeadEnd) {
          vCornerTrapSec += dt;
        } else if ((hasFlowSw && flowSw >= 0.032) || (hasMmDiffSwim && mmDiffSwim >= 6.5 && !bothSidesVNotch && (!hasFlowSw || flowSw >= 0.024))) {
          vCornerTrapSec = Math.max(0, vCornerTrapSec - dt * 0.5);
        }
        globalThis.__SWIM_V_CORNER_TRAP_SEC__ = vCornerTrapSec;
        const trigRev180 = Boolean(
          (!jammedAgainstSeawallNow && (vCornerTrapSec + 1e-6) >= 14.0) ||
          (detourCompletedCount >= 1 && (vCornerTrapSec + 1e-6) >= 6.0) ||
          (vCornerTrapSec + 1e-6) >= 35.0
        );
        if (trigRev180) {
          vCornerTrapSec = 0;
          globalThis.__SWIM_V_CORNER_TRAP_SEC__ = 0;
          globalThis.__SWIM_SEAWALL_TRAP_SEC__ = 0;
          seawallFailSec = 0;
          seawallDetourLeftSec = 0;
          seawallDetourAwaySec = 0;
          globalThis.__SWIM_DETOUR_LEFT_SEC__ = 0;
          globalThis.__SWIM_DETOUR_AWAY_SEC__ = 0;
          committedWallFollowLeftSec = 0;
          committedTurnLeftSec = 0;
          climbPulseLeftSec = 0;
          ladderClimbHoldLeftSec = 0;
          // Choose turn direction STRICTLY toward open water (away from concrete seawall / landBearing!),
          // alternating parity when `wL===0 && wR===0 && |uL-uR|<0.08` so a boxed pier corner always tries the open side!
          if (mgDetConf >= 0.30 && Math.abs(mgDetWL - mgDetWR) >= 0.25) {
            rev180TurnSign = mgDetWL > mgDetWR ? -1.0 : 1.0;
          } else if (Math.max(mgDetWL, mgDetWR) < 0.15 && (Math.abs(uL - uR) < 0.08 || Math.abs(mgDetLB) >= 0.70)) {
            const revPhase = Number(globalThis.__SWIM_REV180_PHASE__) || 0;
            rev180TurnSign = (revPhase % 2 === 0) ? -1.0 : 1.0;
            globalThis.__SWIM_REV180_PHASE__ = (revPhase + 1) % 2;
          } else if (mgDetConf >= 0.30 && Math.abs(mgDetLB) >= 0.25) {
            rev180TurnSign = mgDetLB >= 0 ? -1.0 : 1.0;
          } else {
            rev180TurnSign = uL >= uR ? -1.0 : 1.0;
          }
          rev180PhaseASec = 3.6;
          rev180LeftSec = 13.1; // 3.6s Phase A reverse-180 back-out + 9.5s Phase B sustained open-water escape!
          globalThis.__SWIM_REV180_TURN_SIGN__ = rev180TurnSign;
          globalThis.__SWIM_REV180_PHASEA_SEC__ = rev180PhaseASec;
          globalThis.__SWIM_REV180_LEFT_SEC__ = rev180LeftSec;
        }
      }
      if (rev180LeftSec > 0) {
        const periodRev = Math.max(0.18, p.strokePulsePeriodSec);
        const strokeTapRev = (strokeClock % periodRev) < (periodRev * 0.45);
        const inRevPhaseA = rev180PhaseASec > 0;
        const revLx = inRevPhaseA
          ? clamp(rev180TurnSign * 0.35, -0.85, 0.85)
          : clamp(rev180TurnSign * 0.20, -0.85, 0.85);
        const revLy = inRevPhaseA ? 1.0 : -1.0;
        const revRx = inRevPhaseA ? clamp(rev180TurnSign * 0.42, -0.42, 0.42) : 0.0;
        rev180LeftSec = Math.max(0, rev180LeftSec - dt);
        rev180PhaseASec = Math.max(0, rev180PhaseASec - dt);
        globalThis.__SWIM_REV180_LEFT_SEC__ = rev180LeftSec;
        globalThis.__SWIM_REV180_PHASEA_SEC__ = rev180PhaseASec;
        yield {
          lx: revLx,
          ly: revLy,
          rx: revRx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: strokeTapRev ? ["cross"] : [],
          stage: "on_foot",
          tag: "pos:swim_to_shore_reverse_180",
        };
        elapsed += dt;
        continue;
      }
      if (seawallDetourLeftSec <= 0) {
        if (jammedAgainstSeawallNow) {
          globalThis.__SWIM_SEAWALL_TRAP_SEC__ = (Number(globalThis.__SWIM_SEAWALL_TRAP_SEC__) || 0) + dt;
          if (committedWallFollowLeftSec > 0 || climbsAttempted >= 2) {
            seawallFailSec += dt;
          }
          const trapTotalSec = Number(globalThis.__SWIM_SEAWALL_TRAP_SEC__) || 0;
          if ((trapTotalSec + 1e-6) >= 18.0 && (climbsAttempted >= 2 || (seawallFailSec + 1e-6) >= 16.0)) {
            globalThis.__SWIM_SEAWALL_TRAP_SEC__ = 0;
            seawallFailSec = 0;
            committedWallFollowLeftSec = 0;
            committedTurnLeftSec = 0;
            climbPulseLeftSec = 0;
            ladderClimbHoldLeftSec = 0;
            seawallDetourWaterSign = (mgDetWR !== mgDetWL)
              ? (mgDetWR > mgDetWL ? 1.0 : -1.0)
              : (mgDetLB >= 0 ? -1.0 : 1.0);
            const detPhase = Number(globalThis.__SWIM_DETOUR_PHASE__) || 0;
            seawallDetourParallelSign = (detPhase % 2 === 0) ? 1.0 : -1.0;
            globalThis.__SWIM_DETOUR_PHASE__ = (detPhase + 1) % 2;
            seawallDetourAwaySec = 2.5;
            seawallDetourLeftSec = 14.5; // 2.5s Phase A away + 12.0s Phase B parallel offshore!
            globalThis.__SWIM_DETOUR_WATER_SIGN__ = seawallDetourWaterSign;
            globalThis.__SWIM_DETOUR_PARALLEL_SIGN__ = seawallDetourParallelSign;
          }
        } else {
          seawallFailSec = Math.max(0, seawallFailSec - dt * 0.5);
        }
      }
      // v152-pit179 (#1221/#1222 E179 c08 f=720..800 & f=1812..2379 post-climb re-drop cure!):
      // When Jason has ALREADY climbed up onto dry land/pier (`s1 === "on_foot"`, no swim OCR, `waterFrac < 0.12`,
      // `divePromptSc < 0.55`, AND dry road/pier asphalt `maxRoad9 >= 0.35` visible ahead!), NEVER stay locked in
      // `ladder_climb` -> blindly increment `consecutiveFailedLadderClimbs` -> launch `12s seawall_detour` turning
      // 90° right off the pier back into the dark river!
      const r9DryClimb = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
      let maxR9DryClimb = 0;
      if (r9DryClimb) {
        for (let rci = 0; rci < 9; rci++) {
          const rvC = Number(r9DryClimb[rci]) || 0;
          if (rvC > maxR9DryClimb) maxR9DryClimb = rvC;
        }
      }
      const dryPierClimbedNow = Boolean(
        !riverStillAheadUnderPierNow &&
        s1 === "on_foot" &&
        !detectSwimOcrPrompt(obs) &&
        (Number(obs.waterFrac) || 0) < 0.12 &&
        maxR9DryClimb >= 0.35 &&
        (ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0) < 0.55
      );
      if (seawallDetourLeftSec > 0 && dryPierClimbedNow) {
        seawallDetourLeftSec = 0;
        seawallDetourAwaySec = 0;
        globalThis.__SWIM_DETOUR_LEFT_SEC__ = 0;
        globalThis.__SWIM_DETOUR_AWAY_SEC__ = 0;
        consecutiveFailedLadderClimbs = 0;
        globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = 0;
      }
      if (seawallDetourLeftSec > 0) {
        const periodDet = Math.max(0.18, p.strokePulsePeriodSec);
        const strokeTapDet = (strokeClock % periodDet) < (periodDet * 0.45);
        const inAwayPhase = seawallDetourAwaySec > 0;
        const detLx = inAwayPhase
          ? (seawallDetourWaterSign * 0.85)
          : (seawallDetourParallelSign * 0.55);
        const detRx = inAwayPhase
          ? (seawallDetourWaterSign * 0.42)
          : 0.0;
        seawallDetourLeftSec = Math.max(0, seawallDetourLeftSec - dt);
        seawallDetourAwaySec = Math.max(0, seawallDetourAwaySec - dt);
        globalThis.__SWIM_DETOUR_LEFT_SEC__ = seawallDetourLeftSec;
        globalThis.__SWIM_DETOUR_AWAY_SEC__ = seawallDetourAwaySec;
        if (seawallDetourLeftSec <= 0) {
          detourCompletedCount++;
          globalThis.__SWIM_DETOUR_COMPLETED_COUNT__ = detourCompletedCount;
        }
        yield {
          lx: clamp(detLx, -0.85, 0.85),
          ly: -1.0,
          rx: clamp(detRx, -0.42, 0.42),
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: strokeTapDet ? ["cross"] : [],
          stage: "on_foot",
          tag: "pos:swim_to_shore_seawall_detour",
        };
        elapsed += dt;
        continue;
      }

      // Pit Stop 79 (#821) + v134-pit159 (#1116 E159 c06 37s smooth vertical concrete seawall trap!):
      // Hold 2.5s pure straight-up ladder climb (`ly = -0.95, lx = 0, rx = 0, buttons = []`) when grabbing a real ladder.
      // When the 2.5s hold ends and Jason is STILL in water:
      //  1) Reset `sinceLastClimbSec = 0` so Jason ALWAYS gets parallel swimming between attempts (no 0ms starvation!),
      //  2) Increment `consecutiveFailedLadderClimbs` — at `>= 2` failed climbs (5s pushing smooth concrete with NO ladder!),
      //     immediately launch uninterrupted 12.0s `pos:swim_to_shore_seawall_detour` (2.0s away/pivot + 10.0s parallel
      //     swim with `cross` stroke) EVEN when `minimapGeo.landConf === 0` (washed-out bayfront minimap)!
      if (ladderClimbHoldLeftSec > 0) {
        // v193 (E224 c10..c14 79.3s climbing dark wooden pier pilings while `潛水 R1` stays visible on screen!):
        // When `潛水` OCR is STILL on-screen after `>= 0.85s` of straight-up climb with stagnant flow (`< 0.020`),
        // Jason is provably still floating in water against an unclimbable piling (NOT on a ladder!). Cut the hold
        // short immediately and escalate to open-water channel detour after 2 failed piling climbs!
        const pilingClimbAbortedBySwimOcr = Boolean(
          swimOcrInLoop &&
          (ladderClimbElapsedSec + 1e-6) >= 0.85 &&
          (!hasFlowSw || flowSw < 0.020)
        );
        if (dryPierClimbedNow && ladderClimbHoldLeftSec <= 2.0) {
          // Already climbed cleanly onto dry pier/road (`>= 0.5s` step-out completed) -> exit ladder_climb without
          // incrementing `consecutiveFailedLadderClimbs` or triggering `seawall_detour` off the pier!
          ladderClimbHoldLeftSec = 0;
          ladderClimbElapsedSec = 0;
          sinceLastClimbSec = 0;
          consecutiveFailedLadderClimbs = 0;
          globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = 0;
        } else {
          ladderClimbHoldLeftSec = pilingClimbAbortedBySwimOcr ? 0 : Math.max(0, ladderClimbHoldLeftSec - dt);
          ladderClimbElapsedSec += dt;
          if (!pilingClimbAbortedBySwimOcr) {
            yield {
              lx: 0,
              ly: -0.95,
              rx: 0,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:swim_to_shore_ladder_climb",
            };
          }
          if (ladderClimbHoldLeftSec <= 0) {
            ladderClimbElapsedSec = 0;
            sinceLastClimbSec = 0;
            if (dryPierClimbedNow) {
              consecutiveFailedLadderClimbs = 0;
              globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = 0;
            } else {
              consecutiveFailedLadderClimbs++;
              globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = consecutiveFailedLadderClimbs;
              const allowPilingDetourNow = Boolean(
                !jammedAgainstSeawallNow ||
                (swimOcrInLoop && (!hasFlowSw || flowSw < 0.020))
              );
              if (allowPilingDetourNow && consecutiveFailedLadderClimbs >= 2) {
                consecutiveFailedLadderClimbs = 0;
                globalThis.__SWIM_FAILED_LADDER_CLIMBS__ = 0;
                globalThis.__SWIM_SEAWALL_TRAP_SEC__ = 0;
                seawallFailSec = 0;
                committedWallFollowLeftSec = 0;
                committedTurnLeftSec = 0;
                climbPulseLeftSec = 0;
                seawallDetourWaterSign = (mgDetConf >= 0.30 && mgDetWR !== mgDetWL)
                  ? (mgDetWR > mgDetWL ? 1.0 : -1.0)
                  : (uR >= uL ? 1.0 : -1.0);
                const detPhaseL = Number(globalThis.__SWIM_DETOUR_PHASE__) || 0;
                seawallDetourParallelSign = (detPhaseL % 2 === 0) ? 1.0 : -1.0;
                globalThis.__SWIM_DETOUR_PHASE__ = (detPhaseL + 1) % 2;
                seawallDetourAwaySec = 2.0;
                seawallDetourLeftSec = 12.0;
                globalThis.__SWIM_DETOUR_WATER_SIGN__ = seawallDetourWaterSign;
                globalThis.__SWIM_DETOUR_PARALLEL_SIGN__ = seawallDetourParallelSign;
                globalThis.__SWIM_DETOUR_AWAY_SEC__ = seawallDetourAwaySec;
                globalThis.__SWIM_DETOUR_LEFT_SEC__ = seawallDetourLeftSec;
              }
            }
          }
          if (!pilingClimbAbortedBySwimOcr) {
            elapsed += dt;
            continue;
          }
        }
      }

      // Active K6-clean ledge/ladder climb pulse
      if (climbPulseLeftSec > 0) {
        climbPulseLeftSec -= dt;
        const diveScNowL = ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0;
        const lowEgoSpeedLad = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed)) && Number(obs.egoSpeed) < 0.12;
        const divePromptDropped = everSawDivePrompt && diveScNowL < 0.50 && !swimOcrInLoop && !riverStillAheadUnderPierNow;
        const ladderGrabLikely =
          (uC < 0.35 && (motion < 1.8 || lowEgoSpeedLad)) ||
          (committedWallFollowLeftSec > 0 && committedTurnLeftSec <= 0 && !(riverStillAheadUnderPierNow && uC >= 0.50) && (motion < 1.8 || lowEgoSpeedLad)) ||
          divePromptDropped ||
          (sawInWaterState && s1 !== "in_water" && !(swimOcrInLoop && s1 === "in_vehicle") && !riverStillAheadUnderPierNow && (uC < 0.45 || motion < 2.2 || lowEgoSpeedLad || divePromptDropped));
        if (climbPulseLeftSec <= 0 && climbUseSquare && ladderGrabLikely) {
          ladderClimbHoldLeftSec = 2.5;
          ladderClimbElapsedSec = 0;
        }
        if (climbUseSquare) {
          lastClimbSquareElapsed = elapsed;
          globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
          globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
          globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["square"],
            stage: "qte_mash_square",
            tag: "pos:swim_to_shore_climb_square",
          };
        } else {
          yield {
            lx: clamp(shore.xTarget * 0.6, -0.65, 0.65),
            ly: -1.0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["cross"],
            stage: "on_foot",
            tag: "pos:swim_to_shore_climb_cross",
          };
        }
        elapsed += dt;
        continue;
      }

      // Trigger periodic square/cross ledge climb when approaching shoreline, seawall, pier, or stalled in water.
      // Pit Stop 26: keep fast `climbIntervalSec` (2.5s) near shore/walls & first 8s, relax pure open-water scan climbs to 6.0s!
      // Pit Stop 54 (#703 ep54_pitwall/live_t6m30s.jpg): When sweeping a vertical seawall (`frontWallClose || committedWallFollowLeftSec > 0`),
      // tighten climb cadence to 1.2s and ALWAYS pulse K6-clean `square` (`□` ladder/ledge grab) so Jason never swims past a seawall ladder!
      const nearSeawallClimbNow = frontWallClose || committedWallFollowLeftSec > 0 || seawallDiagSweepLeftSec > 0;
      const pureOpenScanCruise = shore.mode === "open_water_scan" && !shore.nearShore && !nearSeawallClimbNow && motion >= p.lowMotionThresh && elapsed >= 8.0;
      let effClimbInterval = nearSeawallClimbNow
        ? Math.min(p.climbIntervalSec, 1.2)
        : (pureOpenScanCruise ? Math.max(p.climbIntervalSec, 6.0) : p.climbIntervalSec);
      if (consecutiveFailedLadderClimbs >= 1) {
        effClimbInterval = Math.max(effClimbInterval, 2.2);
      }
      const shouldClimbNow =
        sinceLastClimbSec >= effClimbInterval &&
        (shore.nearShore || nearSeawallClimbNow || motion < p.lowMotionThresh || elapsed >= 3.0);
      if (shouldClimbNow) {
        sinceLastClimbSec = 0;
        climbsAttempted++;
        climbUseSquare = nearSeawallClimbNow ? true : (climbsAttempted % 2 === 1);
        climbPulseLeftSec = Math.max(0, p.climbPulseSec - dt);
        const diveScTrigL = ctx ? matchSwimDivePromptCv(obs, ctx) : 0.0;
        const lowEgoSpeedTrig = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed)) && Number(obs.egoSpeed) < 0.12;
        const divePromptDroppedTrig = everSawDivePrompt && diveScTrigL < 0.50 && !swimOcrInLoop && !riverStillAheadUnderPierNow;
        const ladderGrabTrig =
          (uC < 0.35 && (motion < 1.8 || lowEgoSpeedTrig)) ||
          (committedWallFollowLeftSec > 0 && committedTurnLeftSec <= 0 && !(riverStillAheadUnderPierNow && uC >= 0.50) && (motion < 1.8 || lowEgoSpeedTrig)) ||
          divePromptDroppedTrig ||
          (sawInWaterState && s1 !== "in_water" && !(swimOcrInLoop && s1 === "in_vehicle") && !riverStillAheadUnderPierNow && (uC < 0.45 || motion < 2.2 || lowEgoSpeedTrig || divePromptDroppedTrig));
        if (climbPulseLeftSec <= 0 && climbUseSquare && ladderGrabTrig) {
          ladderClimbHoldLeftSec = 2.5;
          ladderClimbElapsedSec = 0;
        }
        if (climbUseSquare) {
          lastClimbSquareElapsed = elapsed;
          globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
          globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
          globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["square"],
            stage: "qte_mash_square",
            tag: "pos:swim_to_shore_climb_square",
          };
        } else {
          yield {
            lx: clamp(shore.xTarget * 0.6, -0.65, 0.65),
            ly: -1.0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["cross"],
            stage: "on_foot",
            tag: "pos:swim_to_shore_climb_cross",
          };
        }
        elapsed += dt;
        continue;
      }

      // Forward swim toward shore / shallow gradient with rhythmic cross fast-swim stroke (strictly K6 on_foot!)
      // Epoch 9 Mid-Run Hotfix #1: Canal Vertical Seawall Ladder-Follower!
      // Once beside a tall vertical concrete seawall (`climbsAttempted >= 1` and `min(uL,uC,uR) < 0.48`),
      // swim PARALLEL hugging the seawall (instead of nose-bumping concrete!) while tapping square/cross
      // so Jason glides right into the nearest seawall ladder and climbs out onto the promenade!
      const period = Math.max(0.18, p.strokePulsePeriodSec);
      const strokeTap = (strokeClock % period) < (period * 0.45);
      const nearWallSide = (uR <= uL) ? 1 : -1;
      const wallAsym = Math.abs(uL - uR) >= 0.12 && Math.min(uL, uR) < 0.56;
      // Pit Stop 22 (#548) + Epoch 23 Mid-Run Hotfix #2 (live_t5m.jpg dark seawall ladder 1.5m to left!):
      // Pitch-black night seawalls can read high depth (uC=0.75) while Jason face-plants at egoSpeed<0.14 / frozen hood!
      // Detect face-wall pin via EITHER close depth (uC < 0.35) OR >= 2.0s low-progress/frozen-hood while swimming forward,
      // then commit 15s parallel seawall-follow (`lx = ±0.75, ly = -0.95` + periodic square/cross) to glide into ladders!
      const swimEgoSpeed = Number(obs.egoSpeed);
      // Epoch 26 Mid-Run Hotfix #1 (live_t2m.jpg -> live_t2m30s.jpg): Normal forward swimming toward a pier has
      // `egoSpeed=0.12` & `motion=2.5`! Previously `lowSwimSpeed || motion < 0.85` false-triggered `darkWallPinDetected`
      // while actively swimming toward the pier 15m ahead and spun Jason 180° back out to open sea!
      // Require BOTH low motion (< 0.85) AND low egoSpeed (< 0.10 when present) to declare a dark-wall pin.
      const lowSwimSpeed = !Number.isFinite(swimEgoSpeed) || swimEgoSpeed <= 0 || swimEgoSpeed < 0.10;
      const trulyPinnedSwim = motion < 0.85 && lowSwimSpeed;
      if (!swimHoodAnchor) {
        swimHoodAnchor = [uL, uC, uR];
      } else {
        const swDrift = (Math.abs(uL - swimHoodAnchor[0]) + Math.abs(uC - swimHoodAnchor[1]) + Math.abs(uR - swimHoodAnchor[2])) / 3.0;
        if (swDrift >= 0.09 && motion >= 1.5) {
          swimHoodAnchor = [uL, uC, uR];
          swimWallPinSec = 0;
        } else if (trulyPinnedSwim) {
          swimWallPinSec += dt;
        } else if (motion >= 1.5) {
          swimWallPinSec = Math.max(0, swimWallPinSec - dt * 0.5);
        }
      }
      const darkWallPinDetected = (swimWallPinSec + 1e-6) >= 2.0;
      const seawallTriggerNow = frontWallClose || darkWallPinDetected;
      // Pit Stop 64 (#754 Epoch 64 c04..c06 8.3m bridge piling trap):
      // Rotate camera 90° parallel along the seawall (`rx = ±0.42` K6-clean for `2.4s`, 0 masked inputs!)
      // then commit a full `20.0s` straight parallel swim (`ly = -0.90, rx = 0` + `1.2s` `□` ladder-grab pulses).
      // If front remains continuously blocked for `>= 12.0s` (dead-end corner), flip direction & re-turn 90°!
      if (committedWallFollowLeftSec > 0 && frontWallClose) {
        swimStillBlockedSec += dt;
      } else {
        swimStillBlockedSec = 0;
      }
      const deadEndFlipNow = committedWallFollowLeftSec > 0 && (swimStillBlockedSec + 1e-6) >= 12.0;
      if ((seawallTriggerNow && committedWallFollowLeftSec <= 0) || deadEndFlipNow) {
        if (committedWallDir !== 0) {
          committedWallDir = -committedWallDir;
          seawallSweepPhase = (seawallSweepPhase + 1) % 2;
        } else if (Math.abs(uR - uL) >= 0.08) {
          committedWallDir = (uR >= uL) ? 1 : -1;
          seawallSweepPhase = (committedWallDir > 0) ? 0 : 1;
        } else {
          committedWallDir = (seawallSweepPhase % 2 === 0) ? 1 : -1;
          seawallSweepPhase = (seawallSweepPhase + 1) % 2;
        }
        globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = seawallSweepPhase;
        committedWallFollowLeftSec = 20.0;
        committedTurnLeftSec = 2.4;
        swimWallPinSec = 0;
        swimMmStuckSec = 0;
        swimStillBlockedSec = 0;
        wallTurnContinuousSec = 0;
        forcedParallelSwimLeftSec = 0;
      } else if (committedWallFollowLeftSec > 0) {
        committedWallFollowLeftSec = Math.max(0, committedWallFollowLeftSec - dt);
        if (committedTurnLeftSec > 0) committedTurnLeftSec = Math.max(0, committedTurnLeftSec - dt);
      }

      // Pit Stop 23 (#554 e23_end_frame.jpg): Open-Bay Shore-Seeking Turn (Prevent Swimming Out to Sea!)
      // In open harbor water, LOWER depth = closer shoreline silhouette; uC >= 0.70 across L/C/R = wide-open bay!
      // If wide-open bay persists >= 4.0s, turn 1.6s toward the CLOSER shoreline side (lower uL vs uR), then swim STRAIGHT!
      const inWideOpenBay = uL >= 0.70 && uC >= 0.70 && uR >= 0.70 && committedWallFollowLeftSec <= 0;
      if (inWideOpenBay) {
        openBaySec += dt;
        if ((openBaySec + 1e-6) >= 4.0 && openBayTurnLeftSec <= 0) {
          openBayShoreDir = (uL <= uR) ? -1 : 1; // LOWER depth = CLOSER shoreline!
          openBayTurnLeftSec = 1.6;
          openBaySec = 0;
        }
      } else if (Math.min(uL, uC, uR) < 0.65) {
        openBaySec = 0;
      }

      // Pit Stop 26 (#567): Persistent Open-River 90° Riverbank Cross-Cut!
      // Tracks open-water swimming time across 22s slices (`globalThis.__SWIM_OPEN_WATER_SEC__`):
      // if open water (`min(uL,uC,uR) >= 0.48`) persists >= 25.0s without hitting land, execute a 2.4s 90° turn
      // toward the closer left/right bank (`pos:swim_to_shore_bank_cut`) to cut across the river instead of lengthwise!
      const minU = Math.min(uL, uC, uR);
      if (minU < 0.45) {
        globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
      } else if (minU >= 0.48 && committedWallFollowLeftSec <= 0 && openBayTurnLeftSec <= 0 && bankCutTurnLeftSec <= 0) {
        const nextOpenSec = (Number(globalThis.__SWIM_OPEN_WATER_SEC__) || 0) + dt;
        globalThis.__SWIM_OPEN_WATER_SEC__ = nextOpenSec;
        if (nextOpenSec + 1e-6 >= 25.0) {
          const cutCount = Number(globalThis.__SWIM_BANK_CUT_COUNT__) || 0;
          globalThis.__SWIM_BANK_CUT_COUNT__ = cutCount + 1;
          bankCutDir = (uL < uR - 0.03) ? -1 : ((uR < uL - 0.03) ? 1 : (cutCount % 2 === 0 ? -1 : 1));
          bankCutTurnLeftSec = 2.4;
          globalThis.__SWIM_OPEN_WATER_SEC__ = 0;
        }
      }

      // FSM v232l (#3014 E343 c04..c05 + E344 c01..c02 P0 #2 — Concrete Seawall Diagonal Parallel Ladder-Sweep):
      // When nose-blocked against a vertical concrete seawall inside a murky industrial canal
      // (`(mg.waterLeft >= 0.35 || mg.waterRight >= 0.35)` AND (`cd4 < 0.30` OR zero minimap/flow progress while `wA <= 0.15`)),
      // DO NOT keep pushing straight nose-first into concrete — actively sweep DIAGONALLY parallel along the seawall
      // (`lx = ±0.75, ly = -0.75`, K6-clean `stage: "on_foot"` + `cross` stroke + tight `1.2s` `□` ladder-grab cadence)
      // to glide straight into nearby steel ladders (`2m` beside the wall)!
      const hasExplicitD9Sw = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 && Number.isFinite(Number(obs.corridorDepth9[4]));
      const cd4Sw = hasExplicitD9Sw ? Number(obs.corridorDepth9[4]) : D[4];
      const zeroProgressSeawallNow = Boolean(
        (hasMmDiffSwim && mmDiffSwim < 2.2) ||
        (hasFlowSw && flowSw < 0.015) ||
        (dtSwimPre && dtSwimPre.physMoving === false && Number(dtSwimPre.physSpeedMps || 0) < 0.40)
      );
      const flankWaterWallNow = Boolean(mgDetPre && (mgDetWL >= 0.35 || mgDetWR >= 0.35));
      const dualFlankCanalWallNow = Boolean(mgDetPre && mgDetWL >= 0.35 && mgDetWR >= 0.35);
      const allowDiagOverWallFollow = Boolean(
        dualFlankCanalWallNow ||
        (flankWaterWallNow && committedWallFollowLeftSec <= 0 && !frontWallClose)
      );
      const seawallNoseBlockedDiagNow = Boolean(
        allowDiagOverWallFollow &&
        !openWaterAheadConfirmed && (
          (hasExplicitD9Sw && cd4Sw < 0.30) ||
          (mgDetWA <= 0.15 && zeroProgressSeawallNow)
        )
      );
      if (seawallNoseBlockedDiagNow) {
        if (seawallDiagSweepLeftSec <= 0.0) {
          if (Math.abs(mgDetWR - mgDetWL) >= 0.15) {
            seawallDiagDir = mgDetWR > mgDetWL ? 1.0 : -1.0;
          } else {
            const diagPh = Number(globalThis.__SWIM_SEAWALL_DIAG_PHASE__) || 0;
            seawallDiagDir = (diagPh % 2 === 0) ? 1.0 : -1.0;
            globalThis.__SWIM_SEAWALL_DIAG_PHASE__ = (diagPh + 1) % 2;
          }
          seawallDiagSweepLeftSec = 5.0;
        } else {
          seawallDiagSweepLeftSec = Math.max(0.0, seawallDiagSweepLeftSec - dt);
          if (seawallDiagSweepLeftSec <= 0.0) {
            seawallDiagDir = -seawallDiagDir;
            globalThis.__SWIM_SEAWALL_DIAG_PHASE__ = ((Number(globalThis.__SWIM_SEAWALL_DIAG_PHASE__) || 0) + 1) % 2;
            seawallDiagSweepLeftSec = 5.0;
          }
        }
      } else if (seawallDiagSweepLeftSec > 0.0) {
        seawallDiagSweepLeftSec = Math.max(0.0, seawallDiagSweepLeftSec - dt);
      }

      const huggingSeawall = committedWallFollowLeftSec > 0 || (climbsAttempted >= 1 && (uC < 0.45 || Math.min(uL, uR) < 0.48 || wallAsym));
      let lx;
      let ly = -1.0;
      let rx;
      let tag;
      if (bankCutTurnLeftSec > 0) {
        bankCutTurnLeftSec = Math.max(0, bankCutTurnLeftSec - dt);
        lx = clamp(bankCutDir * 0.78, -0.85, 0.85);
        ly = -0.95;
        rx = clamp(bankCutDir * 0.42, -0.42, 0.42);
        tag = "pos:swim_to_shore_bank_cut";
      } else if (openBayTurnLeftSec > 0) {
        openBayTurnLeftSec = Math.max(0, openBayTurnLeftSec - dt);
        lx = clamp(openBayShoreDir * 0.65, -0.85, 0.85);
        ly = -0.95;
        rx = clamp(openBayShoreDir * 0.35, -0.42, 0.42);
        tag = "pos:swim_to_shore_bay_turn";
      } else if (seawallDiagSweepLeftSec > 0 && flankWaterWallNow) {
        lx = clamp(seawallDiagDir * 0.75, -0.85, 0.85);
        ly = -0.75;
        rx = clamp(seawallDiagDir * 0.25, -0.42, 0.42);
        tag = "pos:swim_to_shore_seawall_ladder_sweep";
      } else if (huggingSeawall) {
        // v182 (#1542 E212 c10..c18): Prevent infinite doughnut spinning in `wall_follow`:
        // 1) Never let dark-water `frontWallClose` override `committedWallFollowLeftSec` when `openWaterAheadConfirmed`.
        // 2) Cap continuous post-turn `frontWallClose` spinning to `<= 2.0s` before forcing `4.0s` straight parallel
        //    seawall glide (`ly=-0.90, rx=0.0` + 1.2s □ ladder-grab pulses) so Jason actually sweeps into the ladder!
        if (committedTurnLeftSec > 0) {
          const dirUseT = committedWallDir !== 0 ? committedWallDir : -nearWallSide;
          lx = clamp(dirUseT * 0.75, -0.85, 0.85);
          ly = -0.90;
          rx = clamp(dirUseT * 0.42, -0.42, 0.42);
          wallTurnContinuousSec = 0;
        } else if (forcedParallelSwimLeftSec > 0) {
          forcedParallelSwimLeftSec = Math.max(0, forcedParallelSwimLeftSec - dt);
          wallTurnContinuousSec = 0;
          lx = (Math.min(uL, uR) < 0.50) ? clamp(nearWallSide * 0.28, -0.85, 0.85) : 0.0;
          ly = -0.90;
          rx = 0.0;
        } else if (frontWallClose && !openWaterAheadConfirmed) {
          const dirUse = committedWallDir !== 0 ? committedWallDir : -nearWallSide;
          lx = clamp(dirUse * 0.75, -0.85, 0.85);
          ly = (pillarCenterSwim >= 0.72 || mmSeawallPin) ? -0.55 : -0.95;
          rx = clamp(dirUse * 0.42, -0.42, 0.42);
          wallTurnContinuousSec += dt;
          if ((wallTurnContinuousSec + 1e-6) >= 2.0) {
            wallTurnContinuousSec = 0;
            swimMmStuckSec = 0;
            forcedParallelSwimLeftSec = 4.0;
          }
        } else if (committedWallFollowLeftSec > 0) {
          // Pit Stop 64: Camera already rotated 90° parallel -> swim STRAIGHT forward (`ly=-0.90, rx=0.0`) along seawall for 20s!
          wallTurnContinuousSec = 0;
          lx = (Math.min(uL, uR) < 0.50) ? clamp(nearWallSide * 0.28, -0.85, 0.85) : 0.0;
          ly = -0.90;
          rx = 0.0;
        } else if (uC < 0.40) {
          wallTurnContinuousSec = 0;
          lx = clamp(-nearWallSide * 0.55, -0.85, 0.85);
          rx = clamp(-nearWallSide * 0.36, -0.42, 0.42);
        } else {
          // Already parallel beside seawall (`uR < 0.48` or `uL < 0.48`) -> gently hug wall while swimming forward!
          wallTurnContinuousSec = 0;
          lx = clamp(nearWallSide * 0.32, -0.85, 0.85);
          rx = 0.0;
        }
        tag = "pos:swim_to_shore_wall_follow";
      } else {
        // Pit Stop 104 (#913 E104 c06-c07 Under-Bridge Overhead Road Occlusion!):
        // When swimming under a road bridge, minimap draws the overhead bridge deck (`waterSum < 0.15, landConf >= 0.25`)
        // while `waterFrac >= 0.22` or `潛水`/`上浮` OCR proves we are STILL in water!
        // Ignore overhead-bridge `landBearing` and steer perpendicularly out from under the bridge pillar along
        // open depth + periodic 4.0s heading sweep (`pos:swim_to_shore_under_bridge`, 0 K6 masks)!
        const mgSwimRaw = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const mgSwimWaterSum = mgSwimRaw
          ? ((Number(mgSwimRaw.waterAhead) || 0) + (Number(mgSwimRaw.waterLeft) || 0) + (Number(mgSwimRaw.waterRight) || 0))
          : 1.0;
        const underBridgeWaterNow = Boolean(
          (swimOcrInLoop || waterFracInLoop >= 0.22) &&
          mgSwimRaw &&
          Number(mgSwimRaw.landConf) >= 0.25 &&
          mgSwimWaterSum < 0.15
        );
        const C_swim = core();
        const geoSwim = (!underBridgeWaterNow && C_swim && typeof C_swim.readMinimapGeoShield === "function")
          ? C_swim.readMinimapGeoShield(obs)
          : null;
        if (underBridgeWaterNow) {
          const openEsc = pickDeepestEscapeBin(D, R, 0.25, false, obs);
          const openX = Number.isFinite(Number(openEsc && openEsc.xStar)) ? Number(openEsc.xStar) : 0.0;
          const sweepPhaseSign = (Math.floor(elapsed / 4.0) % 2 === 0) ? 1.0 : -1.0;
          const combinedUnderBridgeX = clamp(0.60 * openX + 0.40 * (sweepPhaseSign * 0.65), -0.85, 0.85);
          lx = combinedUnderBridgeX;
          rx = clamp(combinedUnderBridgeX * 0.48, -0.42, 0.42);
          tag = "pos:swim_to_shore_under_bridge";
        } else if (geoSwim) {
          // v166-pit194 (#1329 E194 c06/c07 under wooden pier timber beams):
          // Eliminate 55x ±180° `landBearing` sign-flip oscillation via `rearLandTurnSign` hysteresis (latch at
          // `|lB| >= 0.70`, hold until `< 0.40`, alternating parity across repeated latches via `__SWIM_REAR_TURN_PHASE__`)
          // AND apply K6-clean `ly = +0.45` backstroke-pivot OUT from under overhanging pier beams when `|lB| >= 0.75`!
          const lbSw = Number(geoSwim.landBearing) || 0.0;
          const absLbSw = Math.abs(lbSw);
          if (absLbSw >= 0.70) {
            if (rearLandTurnSign === 0) {
              const rearPhase = Number(globalThis.__SWIM_REAR_TURN_PHASE__) || 0;
              const baseRearSign = lbSw < 0 ? -1.0 : 1.0;
              rearLandTurnSign = (rearPhase % 2 === 0) ? baseRearSign : -baseRearSign;
              globalThis.__SWIM_REAR_TURN_PHASE__ = (rearPhase + 1) % 2;
            }
          } else if (absLbSw < 0.40) {
            rearLandTurnSign = 0;
          }
          const effLbSw = rearLandTurnSign !== 0 ? (rearLandTurnSign * absLbSw) : lbSw;
          lx = clamp(effLbSw * 0.90, -0.85, 0.85);
          rx = Math.abs(effLbSw) > 0.18 ? clamp(effLbSw * 0.42, -0.42, 0.42) : 0.0;
          if (absLbSw >= 0.75) {
            ly = 0.45;
          }
          tag = "pos:swim_to_shore_stroke";
        } else {
          lx = shore.mode === "open_water_scan"
            ? 0.0
            : clamp(shore.xTarget * p.turnSteerGain, -0.85, 0.85);
          rx = shore.mode === "open_water_scan"
            ? 0.0
            : (Math.abs(shore.xTarget) > 0.22 ? clamp(shore.xTarget * 0.34, -0.42, 0.42) : 0.0);
          tag = shore.mode === "open_water_scan"
            ? "pos:swim_to_shore_scan"
            : "pos:swim_to_shore_stroke";
        }
      }

      yield {
        lx: lx,
        ly: ly,
        rx: rx,
        ry: 0,
        r2: 0,
        l2: 0,
        buttons: strokeTap ? ["cross"] : [],
        stage: "on_foot",
        tag: tag,
      };
      elapsed += dt;
    }

    const stillWaterEnd = isInWaterNow(ctx.obs, ctx);
    if (!stillWaterEnd && ctx.obs && ctx.obs.s1 !== "in_vehicle" && !(dryBlueFlashFalseWaterSec > 0 && !everSawRealWaterEvidence)) {
      const endObsSw = ctx.obs || {};
      const endBevSw = readObsBevSurv(endObsSw);
      const endFsSw = (endBevSw && endBevSw.frontStaticMax !== undefined && endBevSw.frontStaticMax !== null && Number.isFinite(Number(endBevSw.frontStaticMax)))
        ? Number(endBevSw.frontStaticMax) : 0.0;
      const endHasBfcSw = Boolean(endBevSw && endBevSw.bestFwdClearM !== undefined && endBevSw.bestFwdClearM !== null && Number.isFinite(Number(endBevSw.bestFwdClearM)));
      const endBfcSw = endHasBfcSw ? Number(endBevSw.bestFwdClearM) : 99.0;
      const endR9Sw = extractRoad9(endObsSw).R;
      let endMaxR9Sw = 0.0;
      for (let eri = 0; eri < 9; eri++) { if (endR9Sw[eri] > endMaxR9Sw) endMaxR9Sw = endR9Sw[eri]; }
      const endBevCornerSw = Boolean((endFsSw >= 0.65 || (endHasBfcSw && endBfcSw <= 1.0 && endFsSw >= 0.45)) && endMaxR9Sw < 0.25);
      const prevEndReStr = (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0
        ? (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) : 0;
      globalThis.__SWIM_REENTRY_STREAK__ = prevEndReStr + 1;
      globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 30.0;
      const banEndInland = Boolean((Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) >= 2 || endBevCornerSw);
      globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 12.0;
      globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = banEndInland ? 0.0 : 8.0;
      globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 35.0;
      globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0.0;
      globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
      globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
      globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = 0.0;
      globalThis.__MARINA_PIER_STALL_SEC__ = 0.0;
      globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = 0.0;
      globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0.0;
      globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 0.0;
      globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.0;
      globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0.0;
      if (climbsAttempted > 0 && (elapsed - lastClimbSquareElapsed) <= 4.0 && !detectSwimOcrPrompt(endObsSw)) {
        globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 5.0;
        globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
        globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
        globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
        globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
      }
    } else if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
      globalThis.__SWIM_REENTRY_STREAK__ = 0;
      globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
    }
    return {
      ok: !stillWaterEnd,
      reason: stillWaterEnd ? "swim_slice_complete" : "reached_shore",
      reachedLand: !stillWaterEnd,
      climbsAttempted: climbsAttempted,
      elapsed: elapsed,
    };
  }

  // FSM v230u (#2716 P0 #2 — E322 c03..c04 Submerged/Flooded Car `pos:flooded_car_bailout_tri` Escape!):
  // Detects (A) explicit flooded-engine OCR (`引擎已淹毀` / `淹毀` / `engine.*flood`, strictly excluding Pause/Map/Save),
  // OR (B) BEV 3D `waterCells >= 200` sustained >= 0.60s within `18s` of `in_vehicle` (even after `s1` drops to `on_foot`
  // inside the sunken cabin under an overpass bridge where `minimapGeo` reads bridge road & murky `waterFrac=0.03..0.18`!).
  // Strictly immune to dry land (`waterCells < 200`), fast bridge driving (`s1="in_vehicle"` + moving), menus, and on-foot
  // riverbank scenes where Jason was never recently `in_vehicle` (preserving Gate #46 `c03` `sinkingTriTicks == 0` 100%!).
  let floodedLastStep = -1;
  function detectFloodedCarOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene") return false;
    const C_fl = core();
    if (C_fl && typeof C_fl.detectPauseOrMapMenuOcr === "function" && C_fl.detectPauseOrMapMenuOcr(obs)) return false;
    const parts = [];
    if (Array.isArray(obs.v3LiveOCRSample)) parts.push(obs.v3LiveOCRSample.join(" "));
    else if (obs.v3LiveOCRSample) parts.push(String(obs.v3LiveOCRSample));
    if (obs.ocrText) parts.push(String(obs.ocrText));
    if (obs.hudText) parts.push(String(obs.hudText));
    if (parts.length === 0) return false;
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");
    if (/儲存遊戲|載入遊戲|移除目的地|設定目的地|繼續遊戲|攝影工坊|離開遊戲|重新噴漆|出售價值/.test(compact)) {
      return false;
    }
    return /引擎已淹毀|淹毀|engine.*flood|vehicle.*flood/i.test(compact) || /engine\s+flooded|vehicle\s+flooded/i.test(raw);
  }

  function detectFloodedSubmergedCarNow(obs, ctx, dtIn) {
    if (!obs || typeof obs !== "object") return { triggered: false, reason: "no_obs", waterCells: 0, ocrMatched: false };
    const dtF = (dtIn !== undefined && dtIn !== null && Number.isFinite(Number(dtIn)) && Number(dtIn) > 0 && Number(dtIn) <= 0.5)
      ? Number(dtIn)
      : safeDt(obs);
    const stepNumF = ctx && ctx.stepCount !== undefined && Number.isFinite(Number(ctx.stepCount)) ? Number(ctx.stepCount) : NaN;
    const isNewStepF = !Number.isFinite(stepNumF) || stepNumF !== floodedLastStep;
    if (isNewStepF && Number.isFinite(stepNumF)) floodedLastStep = stepNumF;

    const s1 = String(obs.s1 || obs.s1State || "");
    if (isNewStepF) {
      if ((Number(globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__) - dtF);
      }
      if ((Number(globalThis.__RECENT_FLOODED_SWIM_HANDOFF_SEC__) || 0.0) > 0.0) {
        globalThis.__RECENT_FLOODED_SWIM_HANDOFF_SEC__ = Math.max(0.0, Number(globalThis.__RECENT_FLOODED_SWIM_HANDOFF_SEC__) - dtF);
      }
      if (s1 === "in_vehicle") {
        globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 18.0;
      } else if ((Number(globalThis.__FSM_RECENT_IN_VEHICLE_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_IN_VEHICLE_SEC__) - dtF);
      }
    }

    const C_f2 = core();
    const pauseOrMapF = Boolean(C_f2 && typeof C_f2.detectPauseOrMapMenuOcr === "function" && C_f2.detectPauseOrMapMenuOcr(obs));
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || pauseOrMapF) {
      if (s1 === "loading" || s1 === "cutscene") {
        globalThis.__FSM_FLOODED_WATER_CELLS_SEC__ = 0.0;
      }
      return { triggered: false, reason: "menu_or_transition", waterCells: 0, ocrMatched: false };
    }
    if ((Number(globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__) || 0.0) > 0.0) {
      return { triggered: false, reason: "cooldown_active", waterCells: 0, ocrMatched: false };
    }

    const recentInVeh = (Number(globalThis.__FSM_RECENT_IN_VEHICLE_SEC__) || 0.0) > 0.0;
    const inOrRecentVeh = s1 === "in_vehicle" || recentInVeh;
    const bevF = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const wCellsF = (bevF && bevF.waterCells !== undefined && bevF.waterCells !== null && Number.isFinite(Number(bevF.waterCells)))
      ? Number(bevF.waterCells)
      : 0;
    const ocrFlooded = detectFloodedCarOcr(obs);
    if (ocrFlooded && inOrRecentVeh) {
      return { triggered: true, reason: "flooded_car_ocr", waterCells: wCellsF, ocrMatched: true };
    }

    const wFracF = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
      ? Number(obs.waterFrac) : 0.0;
    const hasFlowF = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
    const flowF = hasFlowF ? Number(obs.flowMagMean) : 0.0;
    const hasEgoSpdF = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
    const egoSpdF = hasEgoSpdF ? Number(obs.egoSpeed) : 0.0;
    const bevEgoSpdF = (bevF && bevF.egoSpeed !== undefined && bevF.egoSpeed !== null && Number.isFinite(Number(bevF.egoSpeed)))
      ? Number(bevF.egoSpeed) : 0.0;
    const egoCovF = (obs.traffic && obs.traffic.egoCarCoverage !== undefined && Number.isFinite(Number(obs.traffic.egoCarCoverage)))
      ? Number(obs.traffic.egoCarCoverage) : 0.0;
    const hasVfF = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
    const vfF = hasVfF ? Number(obs.vehFrac) : 0.0;

    // Bridge-driving immunity when `s1 === "in_vehicle"`: fast rolling car on dry bridge (`egoSpeed >= 0.8` or `flow >= 0.018`
    // with low `waterFrac < 0.15`) NEVER triggers flooded bailout!
    const inVehFloodedCellsNow = Boolean(
      s1 === "in_vehicle" &&
      wCellsF >= 200 &&
      (wFracF >= 0.15 || ((!hasFlowF || flowF < 0.018) && (!hasEgoSpdF || egoSpdF < 0.80) && bevEgoSpdF < 2.5))
    );
    // Submerged-cabin `s1: in_vehicle -> on_foot` flicker (`E322 c03..c04`: `wCells=217..972`, `egoCov=0`, `vehFrac<0.12`,
    // within `18s` of `in_vehicle`!).
    const postVehSubmergedCellsNow = Boolean(
      s1 !== "in_vehicle" &&
      recentInVeh &&
      wCellsF >= 200 &&
      egoCovF < 0.25 &&
      (!hasVfF || vfF < 0.12)
    );
    if (inVehFloodedCellsNow || postVehSubmergedCellsNow) {
      if (isNewStepF) {
        globalThis.__FSM_FLOODED_WATER_CELLS_SEC__ = (Number(globalThis.__FSM_FLOODED_WATER_CELLS_SEC__) || 0.0) + dtF;
      }
      if (((Number(globalThis.__FSM_FLOODED_WATER_CELLS_SEC__) || 0.0) + 1e-6) >= 0.60) {
        return { triggered: true, reason: "flooded_car_water_cells", waterCells: wCellsF, ocrMatched: false };
      }
    } else if (wCellsF < 120) {
      globalThis.__FSM_FLOODED_WATER_CELLS_SEC__ = 0.0;
    }
    return { triggered: false, reason: "not_flooded", waterCells: wCellsF, ocrMatched: false };
  }

  function markFloodedCarBailoutDone() {
    globalThis.__FSM_FLOODED_BAILOUT_COOLDOWN_SEC__ = 12.0;
    globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 0.0;
    globalThis.__FSM_FLOODED_WATER_CELLS_SEC__ = 0.0;
    globalThis.__RECENT_FLOODED_SWIM_HANDOFF_SEC__ = 8.0;
  }

  globalThis.POLICE_WANTED_STAR_TOPRIGHT_SIG = POLICE_WANTED_STAR_TOPRIGHT_SIG;
  globalThis.POLICE_WANTED_RED_BADGE_SIG = POLICE_WANTED_RED_BADGE_SIG;
  globalThis.WANTED_BLUE_MINIMAP_SIG = WANTED_BLUE_MINIMAP_SIG;
  globalThis.SWIM_DIVE_R1_PROMPT_SIG = SWIM_DIVE_R1_PROMPT_SIG;
  globalThis.__FSM_SURVIVAL_SF__ = {
    isWantedNow: isWantedNow,
    isWantedForMapGuard: isWantedForMapGuard,
    isOnFootPoliceStealVetoNow: isOnFootPoliceStealVetoNow,
    hasOwnRedSuvBehindMinimap: hasOwnRedSuvBehindMinimap,
    matchWantedStarCv: matchWantedStarCv,
    matchWantedBlueMinimapCv: matchWantedBlueMinimapCv,
    matchSwimDivePromptCv: matchSwimDivePromptCv,
    POLICE_WANTED_STAR_TOPRIGHT_SIG: POLICE_WANTED_STAR_TOPRIGHT_SIG,
    POLICE_WANTED_RED_BADGE_SIG: POLICE_WANTED_RED_BADGE_SIG,
    WANTED_BLUE_MINIMAP_SIG: WANTED_BLUE_MINIMAP_SIG,
    SWIM_DIVE_R1_PROMPT_SIG: SWIM_DIVE_R1_PROMPT_SIG,
    detectSwimOcrPrompt: detectSwimOcrPrompt,
    detectSurrenderGunpointOcr: detectSurrenderGunpointOcr,
    detectFloodedCarOcr: detectFloodedCarOcr,
    detectFloodedSubmergedCarNow: detectFloodedSubmergedCarNow,
    markFloodedCarBailoutDone: markFloodedCarBailoutDone,
    isDryLandMinimapVeto: isDryLandMinimapVeto,
    isStrictDryConcreteWaterVeto: isStrictDryConcreteWaterVeto,
    isDryPoliceBlueFlashWaterVeto: isDryPoliceBlueFlashWaterVeto,
    updateDryRoadAheadTracker: updateDryRoadAheadTracker,
    isWantedFlashAllWaterDryTarmacVeto: isWantedFlashAllWaterDryTarmacVeto,
    isDualFlankCanalWaterNow: isDualFlankCanalWaterNow,
    isInWaterNow: isInWaterNow,
    detectSurvivalInterrupt: detectSurvivalInterrupt,
    pickDeepestEscapeBin: pickDeepestEscapeBin,
    pickShoreDirection: pickShoreDirection,
  };

  if (typeof registerSkill === "function") {
    registerSkill("evade_police_sf", evade_police_sf);
    registerSkill("swim_to_shore_sf", swim_to_shore_sf);
  }
  // FSM v235f: Pre-compile survival generators at load time!
  try { evade_police_sf({}, { __warmupOnly: true }).next(); } catch (_) {}
  try { swim_to_shore_sf({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
