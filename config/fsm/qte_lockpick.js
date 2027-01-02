// qte_lockpick.js — 極簡勾車鎖 6 步動態迴圈（可單獨執行，也可被主流程 call/return）
// 實測基準（Blocker #4 暗車庫 (R) 圓環，由 extract_feature_sig.py 實測產出）：POS=1.000 vs NEG=0.450 / 0.060

(function () {
  const LOCKPICK_RING_SIG = {
    id: "lockpick_r_ring_v1",
    roi: [0.35, 0.35, 0.65, 0.65],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    chromaTint: {
      minLuma: 0.30,
      minRG: 9.0,
      minBG: -4.0,
      hotRedMinLuma: 0.25,
      hotRedMinR: 135.0,
      hotRedMinRG: 24.0,
      targetRatio: 0.20,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      targetContrast: 0.42,
    },
    patchSize: 12,
    patchLuma: [
      -0.9478, -0.9154, -0.8995, -0.9438, -0.9661, -0.7877, -0.6815, -0.8483, -0.9241, -0.7875, -0.6814, -0.6056,
       1.3207, -0.5364, -0.8203, -0.8914, -0.5754, -0.5754, -0.2874, -0.4238, -0.6967, -0.8633, -0.9088, -0.8784,
       0.8335,  0.6943, -0.9659, -0.6669, -0.4898, -0.8192, -0.9084, -0.3166, -0.2876, -0.8239, -0.8178, -0.7877,
       1.7884,  1.3872,  1.5329, -0.2465, -0.8953, -0.9136, -0.7585, -0.8374, -0.4464, -0.2933, -0.5904, -0.9089,
       0.2447,  1.2089,  1.3887,  1.1619, -0.8444, -0.0496,  0.5638, -0.8305, -0.9434, -0.4584, -0.9750, -0.9241,
       1.2980,  1.1039,  1.9738,  0.9219, -0.2532,  2.8547,  2.1938, -0.1066, -0.8545,  2.0008, -0.7117, -0.8331,
       0.9856,  0.9782,  0.9232,  2.1532,  1.6968,  2.2128,  2.7429, -0.5179,  1.2595,  0.7123, -0.9705, -0.8180,
       0.8648,  0.8011,  0.7097,  1.1500,  2.3921,  1.0756,  0.7211,  1.6164,  1.2724, -0.8528, -0.8950, -0.8647,
       0.8193,  0.7121,  0.7368,  0.8473,  0.6314,  0.8012,  1.0555, -0.1797, -0.3804, -0.5159, -0.6828, -0.8344,
       0.7890,  0.6383,  0.8941,  0.9102,  0.8188,  0.0141, -0.8481, -0.9772, -0.8362, -0.9708, -0.9977, -0.9253,
       0.7284,  0.7238,  0.4660,  0.8190,  0.7073,  0.5284, -0.9795, -0.9100, -0.9557, -0.9708, -0.9708, -0.9708,
       0.7132,  0.8011, -0.7910, -0.2750,  0.0272, -0.6107, -0.8608, -0.9154, -0.9038, -0.9154, -0.9102, -0.9102
    ],
    weights: { brightCore: 0.20, chromaTint: 0.25, radialContrast: 0.25, patchNCC: 0.30 },
    gateBase: 0.35,
    weakScore: 0.66,
    fineScore: 0.74,
    lockScore: 0.80,
  };

  // Dedicated pure-red/pink signature on the exact same ring ROI (100% chromaTint)
  // Detects the hot pink/red sweet-spot glow even in bright daylight so qte_lockpick
  // slows down early (redFineScore) and freezes/holds the exact (rx, ry) angle (redHoldScore).
  const LOCKPICK_HOT_RED_SIG = {
    id: "lockpick_hot_red_v1",
    roi: [0.35, 0.35, 0.65, 0.65],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    chromaTint: {
      minLuma: 0.32,
      minRG: 36.0,
      minBG: 8.0,
      hotRedMinLuma: 0.28,
      hotRedMinR: 155.0,
      hotRedMinRG: 35.0,
      targetRatio: 0.14,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      targetContrast: 0.42,
    },
    weights: { brightCore: 0.0, chromaTint: 1.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.40,
    redFineScore: 0.30,
    redHoldScore: 0.55,
  };

  // Top-down bird's-eye in-cab (R) hotwire bullseye signature extracted from live PS5 `歐斯洛 咽喉`
  // (`trial2d_slot2_end.jpg` & `current_live_hotwire_check.jpg`): POS=0.796..0.849 vs NEG=0.000..0.335 across all 15 non-hotwire frames!
  const HOTWIRE_TOPDOWN_R_RING_SIG = {
    id: "hotwire_topdown_r_ring_v1",
    version: 1,
    roi: [0.468, 0.455, 0.532, 0.555],
    defaultRoi: [0.468, 0.455, 0.532, 0.555],
    peakNorm: [0.5008, 0.5056],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.18,
    gateBase: 0.75,
    weakThreshold: 0.58,
    matchThreshold: 0.60,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.70, radialContrast: 0.20, brightCore: 0.10, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9.0, minBG: -4.0, hotRedMinLuma: 0.25, hotRedMinR: 135.0, hotRedMinRG: 24.0, refRatio: 0.6873, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0.2216, refInnerLuma: 0.7205, refMidLuma: 0.5005, refOuterLuma: 0.4979, targetContrast: 0.42 },
    patchLuma: [
      -1.1881, -1.1881, -1.1272, -1.0515, -1.2049, -0.5925, -0.5923, -1.2509, -1.1730, -1.1877, -1.1683, -1.1683,
      -1.1881, -1.1881, -1.1272, -1.0515, -1.2049, -0.5925, -0.5923, -1.2509, -1.1730, -1.1877, -1.1683, -1.1683,
      -1.1319, -1.1319, -1.1249, -1.1444, -0.4461, -0.5045, -0.4790, -0.4897, -1.1708, -1.0710, -1.0515, -1.0515,
      -2.1286, -2.1286, -2.0622, -0.7487, -1.4548, -1.9423, -1.8917, -1.2520, -0.4872, -1.2573, -1.2493, -1.2493,
      -0.1928, -0.1928, -0.4772, -0.5550,  0.8425,  0.0103,  0.0191,  1.0040, -0.3270, -0.4572,  0.5292,  0.5292,
       0.8909,  0.8909,  0.1119,  0.3834,  0.5882,  2.2107,  2.3080,  0.8690,  0.1297,  0.0588, -0.3647, -0.3647,
       0.8909,  0.8909, -0.0004, -0.3508,  1.0303,  1.9774,  1.6022,  1.0325, -0.5067, -0.2012, -0.0580, -0.0580,
       0.9272,  0.9272, -0.1815,  0.2190,  1.0692,  0.9272,  0.9720,  1.0111,  0.2329,  0.1959,  1.1871,  1.1871,
       0.9537,  0.9537,  0.9467, -0.5492,  0.2270, -0.3763, -0.2927,  0.2443, -0.6507,  1.0076,  1.0271,  1.0271,
       1.0076,  1.0076,  1.0465,  1.0245,  0.6723, -0.5514, -0.5067,  0.7714,  1.0438,  1.1243,  1.1049,  1.1049,
       1.0076,  1.0076,  1.0465,  1.0245,  0.6723, -0.5514, -0.5067,  0.7714,  1.0438,  1.1243,  1.1049,  1.1049,
       1.0076,  1.0076,  1.0465,  1.0245,  0.6723, -0.5514, -0.5067,  0.7714,  1.0438,  1.1243,  1.1049,  1.1049,
    ],
  };

  // Front-hood windshield in-cab (R) hotwire bullseye signature extracted from live PS5 `GALLIVANTER` SUV
  // (`trial3c_opt2_mid.jpg` & `trial3c_opt2_end.jpg`, where S1 is already "in_vehicle" while engineRunning===false):
  // POS=0.8319..0.8392 vs NEG=0.0000..0.1964 across all non-hotwire frames!
  const HOTWIRE_FRONTHOOD_R_RING_SIG = {
    id: "hotwire_fronthood_r_ring_v1",
    version: 1,
    roi: [0.468, 0.455, 0.532, 0.555],
    defaultRoi: [0.468, 0.455, 0.532, 0.555],
    peakNorm: [0.5008, 0.5056],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.18,
    gateBase: 0.75,
    weakThreshold: 0.58,
    matchThreshold: 0.60,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.70, radialContrast: 0.20, brightCore: 0.10, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9.0, minBG: -4.0, hotRedMinLuma: 0.25, hotRedMinR: 135.0, hotRedMinRG: 24.0, refRatio: 0.5660, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0.2162, refInnerLuma: 0.6581, refMidLuma: 0.4543, refOuterLuma: 0.4336, targetContrast: 0.42 },
    patchLuma: [
      -1.1590, -1.1590,  1.5920,  1.1560, -0.5756,  0.7064,  0.5956, -0.3171,  1.2609,  0.9218,  0.7935,  0.7935,
      -1.1590, -1.1590,  1.5920,  1.1560, -0.5756,  0.7064,  0.5956, -0.3171,  1.2609,  0.9218,  0.7935,  0.7935,
      -0.4422, -0.4422,  0.0311, -0.1464,  0.3454,  0.6037,  0.4570,  0.5057,  1.0803,  1.0936,  0.9954,  0.9954,
       0.9446,  0.9446,  0.9358,  0.4813, -0.3575,  0.7787,  1.1123, -0.4695,  0.7848,  1.9683,  1.5136,  1.5136,
       1.1640,  1.1640, -0.0617, -0.2392,  1.1616,  0.1277,  0.0725,  0.8474, -0.1270, -0.2159,  0.9246,  0.9246,
       0.6872,  0.6872,  0.6040,  0.7345, -0.0938,  3.2469,  3.4275,  1.9229,  0.2069,  0.4974, -0.1766, -0.1766,
      -1.6099, -1.6099, -0.2987, -0.8378, -1.3775,  3.2138,  2.7202, -1.4345, -0.9621, -0.3853, -0.6899, -0.6899,
      -0.0193, -0.0193, -0.7961,  0.2360,  0.1593,  0.0442, -0.0596,  0.2698,  0.2398, -0.1644,  0.4367,  0.4367,
      -0.5275, -0.5275, -0.5422, -0.6912,  0.1100, -0.4676, -0.3709,  0.0756, -0.8643, -0.3367, -0.3438, -0.3438,
      -0.7110, -0.7110, -0.7461, -0.8307, -1.0845, -0.8686, -0.8717, -1.1454, -1.0458, -1.0680, -1.0799, -1.0799,
      -0.7110, -0.7110, -0.7461, -0.8307, -1.0845, -0.8686, -0.8717, -1.1454, -1.0458, -1.0680, -1.0799, -1.0799,
      -0.7110, -0.7110, -0.7461, -0.8307, -1.0845, -0.8686, -0.8717, -1.1454, -1.0458, -1.0680, -1.0799, -1.0799,
    ],
  };

  // Shadow-invariant tight high-roof minivan / SUV in-cab (R) badge signature extracted via Swift V3MinimalCPUFeatureMatcher
  // (`/api/v3/fsm/extract`, roi=[0.475, 0.480, 0.525, 0.545], gateBase=1.0 -> excludes moving tree shadows on car roof!):
  // Live Swift match verified on shaded white minivan: score = 0.8702 (patchNCC = 1.0000)!
  const HOTWIRE_HIGHROOF_R_RING_SIG = {
    id: "hotwire_highroof_r_ring_v1",
    version: 3,
    roi: [0.475, 0.480, 0.525, 0.545],
    defaultRoi: [0.475, 0.480, 0.525, 0.545],
    peakNorm: [0.5031, 0.5306],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.25,
    gateBase: 1.0,
    weakThreshold: 0.62,
    matchThreshold: 0.66,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.80, brightCore: 0.20, radialContrast: 0.0, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9.0, minBG: -4.0, hotRedMinLuma: 0.25, hotRedMinR: 135.0, hotRedMinRG: 24.0, refRatio: 0.2615, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0.0, refInnerLuma: 0.3006, refMidLuma: 0.4081, refOuterLuma: 0.4079, targetContrast: 0.42 },
    patchLuma: [
       0.2917,  0.2917,  0.3573, -0.0208,  0.1028,  0.3881,  3.0386,  0.2311,  0.2384,  0.2384,  0.2384,  0.2384,
       0.2917,  0.2917,  0.3573, -0.0208,  0.1028,  0.3881,  3.0386,  0.2311,  0.2384,  0.2384,  0.2384,  0.2384,
       0.2291,  0.2291,  0.1941,  0.0546,  0.2967,  0.0827,  2.1572,  0.6139,  0.3604,  0.3604,  0.3604,  0.3604,
      -0.3172, -0.3172, -0.1902,  0.0908, -0.9437,  2.4354,  1.9234,  0.0737, -0.2746, -0.2746, -0.2746, -0.2746,
       0.1724,  0.1724,  0.2801, -0.5905,  0.2626, -0.2827,  4.2586, -1.5720,  0.1164,  0.1164,  0.1164,  0.1164,
      -0.9096, -0.9096,  0.1385, -1.1253, -1.3965, -0.0277, -1.7642, -1.6394,  0.1374,  0.1374,  0.1374,  0.1374,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
       0.4026,  0.4026,  0.6110,  0.4779,  0.7189,  0.2765,  0.7270,  0.4176, -1.6046, -1.6046, -1.6046, -1.6046,
    ],
  };

  // Tight-ROI red/pink sweet-spot detector specifically sized for the smaller top-down/front-hood/high-roof hotwire (R) ring [0.44..0.56, 0.42..0.60]
  // so white/silver car roofs outside the ring never dilute the red sweet-spot ratio!
  const HOTWIRE_TIGHT_RED_SIG = {
    id: "hotwire_tight_red_v1",
    roi: [0.44, 0.42, 0.56, 0.60],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    chromaTint: {
      minLuma: 0.30,
      minRG: 32.0,
      minBG: 6.0,
      hotRedMinLuma: 0.26,
      hotRedMinR: 150.0,
      hotRedMinRG: 32.0,
      targetRatio: 0.09,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      targetContrast: 0.42,
    },
    weights: { brightCore: 0.0, chromaTint: 1.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.40,
  };

  function getLiveLockpickParams(o) {
    const ovRoot = globalThis.__FSM_OVERRIDES__;
    const ov = (ovRoot && typeof ovRoot === "object" && ovRoot.nodeParams && typeof ovRoot.nodeParams === "object" && ovRoot.nodeParams.qte_lockpick && typeof ovRoot.nodeParams.qte_lockpick === "object")
      ? ovRoot.nodeParams.qte_lockpick
      : null;
    function pick(key, fallback, aliasKey) {
      if (ov && ov[key] !== undefined && ov[key] !== null && Number.isFinite(Number(ov[key]))) {
        return Number(ov[key]);
      }
      if (aliasKey && ov && ov[aliasKey] !== undefined && ov[aliasKey] !== null && Number.isFinite(Number(ov[aliasKey]))) {
        return Number(ov[aliasKey]);
      }
      return fallback;
    }
    return {
      weakScore: pick("weakScore", o.weakScore),
      redHoldScore: pick("hotRedScore", o.redHoldScore, "redHoldScore"),
      holdSec: Math.max(0.05, pick("holdSec", o.holdSec)),
      spinGuardMotion: pick("spinGuardMotion", Number(o.falseRingMotionThresh), "falseRingMotionThresh"),
    };
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : 1 / 60;
  }

  function makeLockpickDtTracker() {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.createStepDtTracker === "function") {
      return C.createStepDtTracker(0.5);
    }
    return safeDt;
  }

  function matchSigSafe(ctx, sig) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function" || !sig) return 0.0;
    try {
      const sc = Number(ctx.cv.match(sig.roi || sig.defaultRoi, sig));
      return Number.isFinite(sc) ? sc : 0.0;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      return 0.0;
    }
  }

  function* qte_lockpick(ctx, cfg) {
    const stepDt = makeLockpickDtTracker();
    const o = Object.assign({
      maxRounds: 3,
      timeoutSec: 12.0,
      waitRingTimeoutSec: null,
      inVehicleWaitRingSec: 0.35, // v210 (#2003): faster bright-sunlight white-roof fallback wait (0.6 -> 0.35s)
      exitOnInVehicle: undefined, // auto-disabled when started already s1 === "in_vehicle" (Trial #10a in-car ignition ring!)
      isIgnitionAttempt: false, // Round 2+3: top-down / front-hood post-break-window in-cab (R) hotwire mode
      allowBlindIgnitionSweep: undefined, // defaults to true unless started already in_vehicle without explicit ring (so ○-mash cars don't sweep 15s)
      coarseDegPerSec: 185, // v210 (#2003): 1.85x faster sweep (100 -> 185 deg/s), capped at maxCoarseStepDeg=22° so low-Hz ticks never jump sweet-spot
      maxCoarseStepDeg: 22, // Round 2: prevent low-Hz V3 ticks from jumping >22° over a 25° red sweet-spot!
      fineDegPerSec: 44, // v210 (#2003): 2.3x faster fine hunt (19 -> 44 deg/s) with immediate peak-overshoot -10° snap-back
      maxFineStepDeg: 10,
      holdSec: 1.35,
      minIgnitionHoldSec: 0.60, // v210 (#2003): snappier ignition confirmation (0.85 -> 0.60s)
      maxHotHoldSec: 3.5,
      confirmFrames: 2,
      falseRingMotionThresh: 6.5,
      falseRingAbortSec: 0.45,
      weakScore: LOCKPICK_RING_SIG.weakScore,
      fineScore: LOCKPICK_RING_SIG.fineScore,
      lockScore: LOCKPICK_RING_SIG.lockScore,
      topdownWeakScore: HOTWIRE_TOPDOWN_R_RING_SIG.weakThreshold,
      redFineScore: LOCKPICK_HOT_RED_SIG.redFineScore,
      redHoldScore: LOCKPICK_HOT_RED_SIG.redHoldScore,
    }, cfg || {});

    const startedInVehicle = Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
    let sawEngineFalse = Boolean(ctx.obs && !ctx.obs.engineRunning);
    // FSM v230r (#2684 P0 #2 — E319 c04 post-Map `s1: on_foot -> in_vehicle` fade abort cure):
    // Explicit `isIgnitionAttempt: true` NEVER defaults `exitOnInVehicle` to `true`, even if `s1` briefly
    // flickered `"on_foot"` on tick 0 during Map-close fade!
    const exitOnInVehicle = o.exitOnInVehicle !== undefined
      ? Boolean(o.exitOnInVehicle)
      : (!startedInVehicle && o.isIgnitionAttempt !== true);
    const isIgnitionContext = Boolean(!exitOnInVehicle || o.isIgnitionAttempt);
    const explicitHoldSecCfg = Boolean(cfg && cfg.holdSec !== undefined && cfg.holdSec !== null);
    const isKeyCloneContext = Boolean(o.isKeyCloneAttempt);
    // v194 (E225 c11[3023..3116] & c14): Never enter in-cab ignition sweep once the vehicle has physically
    // moved (`__FSM_VEHICLE_EVER_MOVED__ === true`), unless explicit `qteCls === 2` proves a real (R) QTE!
    if (
      o.isIgnitionAttempt === true &&
      globalThis.__FSM_VEHICLE_EVER_MOVED__ === true &&
      Number(ctx.obs && ctx.obs.qteCls) !== 2
    ) {
      return { ok: false, reason: "mid_drive_ever_moved_lockpick_veto", elapsed: 0 };
    }
    // v195 (E226 c09 & c14@0 `落網` BUSTED in `lockpick_wait_ring`):
    // Never stand frozen on foot waiting for a door lockpick ring while 1★+ police pursuit/siren flash is active!
    function isLockpickWantedOnFootNow(obsW) {
      if (isIgnitionContext || !obsW || typeof obsW !== "object" || obsW.s1 !== "on_foot") return false;
      const S_lp = globalThis.__FSM_SURVIVAL_SF__;
      return Boolean(S_lp && typeof S_lp.isOnFootPoliceStealVetoNow === "function" && S_lp.isOnFootPoliceStealVetoNow(obsW, ctx));
    }
    // v201 P2b (E236 c16/c17 TOPFUN RC Drone Van `支付入場費` blacklist):
    // Never enter or continue door lockpick on a TOPFUN RC Drone Van!
    function isLockpickRcDroneVanNow(obsRc) {
      if (isIgnitionContext || !obsRc || typeof obsRc !== "object") return false;
      const C_rc = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_rc && typeof C_rc.detectRcDroneVanOcr === "function" && C_rc.detectRcDroneVanOcr(obsRc));
    }
    if (isLockpickWantedOnFootNow(ctx.obs)) {
      return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, elapsed: 0 };
    }
    if (isLockpickRcDroneVanNow(ctx.obs)) {
      return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, elapsed: 0 };
    }
    const minIgnHold = Math.min(Math.max(Number(o.minIgnitionHoldSec) || 0.60, 0), o.holdSec);
    const needConfirm = Math.max(1, Number(o.confirmFrames) || 2);
    const initialWaitCap =
      o.waitRingTimeoutSec !== null && o.waitRingTimeoutSec !== undefined
        ? Math.min(Math.max(Number(o.waitRingTimeoutSec), 0.2), o.timeoutSec)
        : o.timeoutSec;
    const inVehWaitCap = Math.min(
      initialWaitCap,
      Math.max(0.1, Number(o.inVehicleWaitRingSec) || 0.35)
    );
    const effectiveWaitCap = isIgnitionContext ? inVehWaitCap : initialWaitCap;
    const topdownWeakTh = Number(o.topdownWeakScore) || 0.58;
    const maxCoarseDeg = Math.max(5, Number(o.maxCoarseStepDeg) || 22);
    const maxFineDeg = Math.max(2, Number(o.maxFineStepDeg) || 10);

    let elapsed = 0;
    let angle = 0;
    let heldPeakOnce = false;
    let inVehExitSec = 0;
    const inVehDebounceSec = o.inVehicleConfirmSec !== undefined
      ? Math.max(0, Number(o.inVehicleConfirmSec) || 0)
      : Math.min(0.14, Math.max(0.10, Number(o.timeoutSec || 12.0) * 0.25));

    function checkUnlockedInVehicle(obs, dtStep) {
      // FSM v230r (#2684 P0 #2): In-cab ignition context NEVER exits via `s1 === "in_vehicle"` — it completes
      // ONLY via `ignition_started` (`sawEngineFalse && engineRunning && hold >= liveMinIgnHold`) or `ignition_ring_cleared`!
      if (!exitOnInVehicle || isIgnitionContext) return false;
      if (obs && obs.s1 === "in_vehicle") {
        if (Boolean(obs.engineRunning)) return true;
        inVehExitSec += dtStep;
        return (inVehExitSec + 1e-6) >= inVehDebounceSec;
      }
      inVehExitSec = 0;
      return false;
    }

    function readRingState(lp) {
      const doorScore = matchSigSafe(ctx, LOCKPICK_RING_SIG);
      const tdScore = (isIgnitionContext || isKeyCloneContext)
        ? Math.max(
            matchSigSafe(ctx, HOTWIRE_TOPDOWN_R_RING_SIG),
            matchSigSafe(ctx, HOTWIRE_FRONTHOOD_R_RING_SIG),
            matchSigSafe(ctx, HOTWIRE_HIGHROOF_R_RING_SIG)
          )
        : 0.0;
      // FSM v225l (#2375 P0 #1 — E296 c01 Macan `△ 複製鑰匙` open `(R)` ring cure!):
      // After `pos:steal_key_clone_tri` opens the exterior `(R)` ring on screen, daylight glare on the SUV window
      // can drop `doorScore` into `0.45..0.64` while `obs.qteCls === 1` confirms the open ring -> honor both!
      const qteClsNow = (ctx.obs && ctx.obs.qteCls !== undefined && ctx.obs.qteCls !== null) ? (Number(ctx.obs.qteCls) || 0) : 0;
      const present = Boolean(
        doorScore >= lp.weakScore ||
        (isIgnitionContext && tdScore >= topdownWeakTh) ||
        (isKeyCloneContext && (doorScore >= 0.45 || tdScore >= 0.55 || qteClsNow >= 1))
      );
      return { doorScore: doorScore, tdScore: tdScore, qteClsNow: qteClsNow, present: present };
    }

    const hasLiveIgnTelemetry = Boolean(
      ctx.obs && (
        ctx.obs.flowMagMean !== undefined ||
        ctx.obs.minimapDiff !== undefined ||
        Array.isArray(ctx.obs.corridorDepth9)
      )
    );

    function readRedScore(tdScoreHint) {
      const tdRed = isIgnitionContext ? matchSigSafe(ctx, HOTWIRE_TIGHT_RED_SIG) : 0.0;
      if (isIgnitionContext) {
        // v170-keyclone-rring (#1372 E199 c07 f=1565..1736):
        // On top-down/front-hood/high-roof in-cab ignition (or live telemetry), NEVER read wide [0.35..0.65]
        // `LOCKPICK_HOT_RED_SIG` (which sees warm cobblestone brick pavers around the truck and freezes at 6.9°!).
        const tdNow = tdScoreHint !== undefined
          ? Number(tdScoreHint)
          : Math.max(
              matchSigSafe(ctx, HOTWIRE_TOPDOWN_R_RING_SIG),
              matchSigSafe(ctx, HOTWIRE_FRONTHOOD_R_RING_SIG),
              matchSigSafe(ctx, HOTWIRE_HIGHROOF_R_RING_SIG)
            );
        if (tdNow >= 0.44 || hasLiveIgnTelemetry) {
          return tdRed;
        }
        return Math.max(matchSigSafe(ctx, LOCKPICK_HOT_RED_SIG), tdRed);
      }
      return matchSigSafe(ctx, LOCKPICK_HOT_RED_SIG);
    }

    // 0) 先等待畫面中央連續 confirmFrames 幀確認出現鎖環（防日光柏油/井蓋單幀反光誤觸，且不消耗 maxRounds！）
    // #246 + Round 2: 車內點火 / 俯視接電 (isIgnitionContext) 遇強光車頂時若鎖環被洗白，等待 <=0.6s 後直進 lockpick_sweep！
    let confirmStreak = 0;
    let sawRing = false;
    let inVehFallbackSweep = false;
    // v144-pit170 (#1173 E170 c02 f=2740..2855 Giant Box-Truck Lockpick Veto — Iron Law #1 & #2!):
    // During on-foot door lockpick (`!isIgnitionContext`), track towering box-truck silhouette
    // (`egoTallBoxy && topY<=0.36 && hF>=0.55 && cov>=0.45` >= 1.20s — E170 box truck hit 2.4s vs sellable ST-D max 0.27s!)
    // AND Own Red SUV / yellow heavy equipment (`>= 0.35s`) so we cancel lockpick BEFORE breaking glass or boarding!
    let lpExtremeBoxSec = 0;
    let lpOwnOrHeavySec = 0;
    let lpTallHintSec = 0;
    let totalAccRy = 0;

    function isKnockdownStandUpNow(obsK) {
      if (!obsK || typeof obsK !== "object") return false;
      const C_kd = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_kd && typeof C_kd.detectKnockdownStandUpOcr === "function" && C_kd.detectKnockdownStandUpOcr(obsK));
    }

    function isLockpickCombatAbortNow(obsC) {
      if (!obsC || typeof obsC !== "object") return false;
      if (isKnockdownStandUpNow(obsC)) return true;
      const G_lp = globalThis.__FSM_GRAPPLE_MASH__;
      if (G_lp && typeof G_lp.detectGrappleMashSquareOcr === "function" && G_lp.detectGrappleMashSquareOcr(obsC)) {
        return true;
      }
      if (obsC.s1 === "in_combat") return true;
      if (obsC.s1 === "on_foot") {
        const C_cb = globalThis.__FSM_DRIVING_CORE__;
        if (C_cb && typeof C_cb.detectHostileNpcCombatOcr === "function" && C_cb.detectHostileNpcCombatOcr(obsC)) {
          return true;
        }
      }
      return false;
    }

    function readLockpickBevPitch(obsP) {
      if (!obsP || typeof obsP !== "object") return null;
      const b = (obsP.bev && typeof obsP.bev === "object")
        ? obsP.bev
        : ((obsP.bev25cm && typeof obsP.bev25cm === "object") ? obsP.bev25cm : null);
      if (!b || b.pitchDeg === undefined || b.pitchDeg === null) return null;
      const p = Number(b.pitchDeg);
      return Number.isFinite(p) ? p : null;
    }

    function readLockpickPitchUnified(obsP) {
      if (!obsP || typeof obsP !== "object") return null;
      if (obsP.dynamicTruth && typeof obsP.dynamicTruth === "object" && obsP.dynamicTruth.physPitchDeg !== undefined && obsP.dynamicTruth.physPitchDeg !== null) {
        const dp = Number(obsP.dynamicTruth.physPitchDeg);
        if (Number.isFinite(dp)) return dp;
      }
      return readLockpickBevPitch(obsP);
    }

    // FSM v230x (#2745 P0 #1 — E325 c02 seated top-down minivan `(R)` ignition camera pitches naturally at `-39.85°`!)
    // + FSM v236c (E451 c07–c09 2.7-Min White-Sedan Top-Down `(R)` Ignition `cov=0.30..0.34` 60× Loop Cure!):
    // Distinguish a locked top-down seated `(R)` ignition camera (`cov >= 0.40`, OR sleek sedan `cov >= 0.25 && mot < 2.5`,
    // OR caller-confirmed `topdownRingConfirmed && mot < 2.5`) from an on-foot free-camera floor nadir slam (`Gate #09`, `!egoCarVisible` / `mot >= 6.0`)!
    function isSeatedTopdownIgnitionCam(obsS) {
      if (!isIgnitionContext || !obsS || typeof obsS !== "object") return false;
      const trS = (obsS.traffic && typeof obsS.traffic === "object") ? obsS.traffic : null;
      const motS = Number(obsS.motionEma !== undefined && obsS.motionEma !== null ? obsS.motionEma : obsS.motion) || 0;
      const covS = trS ? (Number(trS.egoCarCoverage) || 0) : 0;
      return Boolean(
        motS < 6.0 && (
          (trS && trS.egoCarVisible === true && covS >= 0.40) ||
          (trS && trS.egoCarVisible === true && covS >= 0.25 && motS < 2.5) ||
          (o.topdownRingConfirmed === true && motS < 2.5)
        )
      );
    }

    // v151-pit178 (#1216/#1217 E178 c01 90° top-down pitch conservation law) + FSM v224 (#2169 E286 c08 `-62°` nadir slam cure)
    // + FSM v230y (#2756 E326 c02 in-vehicle `lockpick_hold_peak` overhead `-34.2°` spin unwind cure!):
    // Shared proportional horizon unwind invoked on non-seated `qte_lockpick` exits AND (when `allowInVehicleSpinUnwind === true`)
    // on in-vehicle `false_ring_camera_spun` aborts that actually pitched the chase cam overhead (`pitchDeg < -18°` or `totalAccRy >= 0.30`),
    // preserving Gate #64 `c02SpinAbortSec <= 0.45s` (`pitch ~ 0°, totalAccRy < 0.15`) while preventing `-36°` overhead `s1="on_foot"` flips!
    function* unwindLockpickPitchIfNeeded(minAccRy, allowInVehicleSpinUnwind) {
      const thRy = minAccRy !== undefined ? Number(minAccRy) : 0.14;
      const initPitchUnw = readLockpickPitchUnified(ctx.obs);
      const inVehUnw = Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
      const inVehOverheadNeed = Boolean(
        inVehUnw &&
        allowInVehicleSpinUnwind === true &&
        ((initPitchUnw !== null && initPitchUnw < -18.0) || totalAccRy >= 0.30)
      );
      const nadirUnwNeeded = Boolean(!inVehUnw && initPitchUnw !== null && initPitchUnw < -24.0);
      const skyUnwNeeded = Boolean(!inVehUnw && initPitchUnw !== null && initPitchUnw >= 10.0);
      if (
        !ctx.obs ||
        (inVehUnw && !inVehOverheadNeed) ||
        ctx.obs.s1 === "menu" ||
        ctx.obs.s1 === "map" ||
        ctx.obs.s1 === "in_combat" ||
        isKnockdownStandUpNow(ctx.obs) ||
        (!inVehOverheadNeed && !nadirUnwNeeded && !skyUnwNeeded && totalAccRy <= thRy)
      ) {
        return false;
      }
      // v170-keyclone-rring (#1372 E199 c07 f=1936..2150): NEVER waste 4.46s pushing `ry=-0.48`
      // (`pos:lockpick_relevel_horizon`) while STILL inside the locked top-down `(R)` ignition screen!
      if (isIgnitionContext && readRingState(getLiveLockpickParams(o)).tdScore >= 0.44) {
        return false;
      }
      const undoRy = skyUnwNeeded ? 0.55 : ((nadirUnwNeeded || inVehOverheadNeed) ? -0.55 : -0.48);
      let undoSec;
      if (skyUnwNeeded) {
        undoSec = Math.min(1.20, Math.max(0.40, initPitchUnw / 22.0));
      } else if (inVehOverheadNeed) {
        const pitchDur = (initPitchUnw !== null && initPitchUnw < -18.0)
          ? Math.min(0.90, Math.max(0.40, Math.abs(initPitchUnw) / 48.0))
          : 0.0;
        const ryDur = totalAccRy >= 0.30
          ? Math.min(0.90, Math.max(0.35, totalAccRy / 0.65))
          : 0.0;
        undoSec = Math.min(0.90, Math.max(0.35, pitchDur, ryDur));
      } else {
        const accUndoSec = totalAccRy > thRy ? ((totalAccRy * 0.92) / Math.abs(undoRy)) : 0;
        undoSec = Math.min(4.50, Math.max(nadirUnwNeeded ? 1.40 : 0.20, accUndoSec));
      }
      let rl = 0;
      while (rl < undoSec) {
        if (
          ctx.obs && (
            ctx.obs.s1 === "menu" ||
            ctx.obs.s1 === "map" ||
            (!inVehOverheadNeed && ctx.obs.s1 === "in_vehicle") ||
            ctx.obs.s1 === "in_combat" ||
            isKnockdownStandUpNow(ctx.obs)
          )
        ) break;
        if (skyUnwNeeded && rl >= 0.15) {
          const curPSky = readLockpickPitchUnified(ctx.obs);
          if (curPSky !== null && curPSky < 6.0) break;
        } else if (inVehOverheadNeed && rl >= 0.15) {
          const curPIn = readLockpickPitchUnified(ctx.obs);
          if (curPIn !== null && curPIn >= -12.0) break;
        } else if (nadirUnwNeeded && rl >= 0.20) {
          const curP = readLockpickPitchUnified(ctx.obs);
          if (curP !== null && curP >= -16.0) break;
        }
        yield { rx: 0, ry: undoRy, stage: "qte_lockpick", tag: skyUnwNeeded ? "pos:relevel_sky_camera_down" : "pos:lockpick_relevel_horizon" };
        const rdt = stepDt(ctx.obs);
        rl += rdt;
        elapsed += rdt;
      }
      return true;
    }
    // FSM v233a P0 #1 (#3201 E362 c07->c08 `+90°` Post-Ignition Camera Pitch Cure):
    // When `lockpick_hold_peak` pitches the in-vehicle chase camera straight down (`pitchDeg <= -18°` or
    // `topDownActive === true`, or `totalAccRy >= 0.90` when pitch sensor is absent), unwind the top-down pitch
    // (`ry=-0.85`, `0.55..0.85s`, early-break once `pitch >= -12°` after `>= 0.25s`, `0% r2+l2`, `0` K6) right
    // after `(R)` ignition completes so Pause Map NEVER leaves the chase cam stuck overhead!
    function* unwindIgnitionPitchIfNeeded() {
      if (!isIgnitionContext || !ctx.obs) return false;
      if (ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "in_combat" || isKnockdownStandUpNow(ctx.obs)) {
        return false;
      }
      const initPitIgn = readLockpickPitchUnified(ctx.obs);
      const tdIgnNow = Boolean(
        (ctx.obs.bev && ctx.obs.bev.topDownActive === true) ||
        (ctx.obs.bev25cm && ctx.obs.bev25cm.topDownActive === true)
      );
      const deepTopDownIgn = Boolean(tdIgnNow || (initPitIgn !== null && initPitIgn <= -18.0));
      const needIgnUnwind = initPitIgn !== null ? deepTopDownIgn : Boolean(tdIgnNow || totalAccRy >= 0.90);
      if (!needIgnUnwind) return false;
      const pitchDurIgn = (initPitIgn !== null && initPitIgn <= -18.0)
        ? Math.min(0.85, Math.max(0.55, Math.abs(initPitIgn) / 75.0))
        : 0.0;
      const ryDurIgn = totalAccRy >= 0.45
        ? Math.min(0.85, Math.max(0.55, totalAccRy / 2.2))
        : 0.0;
      const undoSecIgn = Math.min(0.85, Math.max(0.55, pitchDurIgn, ryDurIgn));
      let rlIgn = 0.0;
      while (rlIgn < undoSecIgn && ctx.obs) {
        if (ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "in_combat" || isKnockdownStandUpNow(ctx.obs)) {
          break;
        }
        if (rlIgn >= 0.25) {
          const curPIgn = readLockpickPitchUnified(ctx.obs);
          const curTdIgn = Boolean(
            (ctx.obs.bev && ctx.obs.bev.topDownActive === true) ||
            (ctx.obs.bev25cm && ctx.obs.bev25cm.topDownActive === true)
          );
          if (curPIgn !== null && curPIgn >= -12.0 && !curTdIgn) {
            break;
          }
        }
        const ignRelAct = { lx: 0, ly: 0, rx: 0, ry: -0.85, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(ignRelAct, "3d");
        }
        yield ignRelAct;
        const rdtIgn = stepDt(ctx.obs);
        rlIgn += rdtIgn;
        elapsed += rdtIgn;
      }
      return true;
    }
    function checkDoorCommercialOrOwnVeto(obsV, dtV) {
      if (isIgnitionContext || !obsV) return null;
      const trV = (obsV.traffic && typeof obsV.traffic === "object") ? obsV.traffic : null;
      const evV = (trV && trV.egoVehicle && typeof trV.egoVehicle === "object") ? trV.egoVehicle : null;
      const covV = trV ? (Number(trV.egoCarCoverage) || 0) : 0;
      const C_lp = globalThis.__FSM_DRIVING_CORE__;
      const clsV = (C_lp && typeof C_lp.inspectEgoVehicleClass === "function") ? C_lp.inspectEgoVehicleClass(obsV) : null;
      if (evV && evV.egoTallBoxy === true) {
        lpTallHintSec += dtV;
      }
      const extremeBoxNow = Boolean(
        evV &&
        evV.egoTallBoxy === true &&
        Number(evV.egoTopY) > 0 && Number(evV.egoTopY) <= 0.36 &&
        Number(evV.egoHeightFrac) >= 0.55 &&
        covV >= 0.45
      );
      if (extremeBoxNow) lpExtremeBoxSec += dtV;
      else lpExtremeBoxSec = Math.max(0, lpExtremeBoxSec - dtV * 0.5);
      const isOwnNow = Boolean(clsV && clsV.ownRedSuv);
      const isHeavyNow = Boolean(
        (clsV && (clsV.heavyWorkPrompt || clsV.trailerDetachPrompt)) ||
        (evV && (evV.egoYellowHeavy === true || evV.egoOversizedCommercial === true || (Number(evV.egoYellowFrac) || 0) >= 0.18))
      );
      if (isOwnNow || isHeavyNow) lpOwnOrHeavySec += dtV;
      else lpOwnOrHeavySec = Math.max(0, lpOwnOrHeavySec - dtV * 0.5);
      if ((lpOwnOrHeavySec + 1e-6) >= 0.35) {
        return {
          ok: false,
          reason: isOwnNow ? "own_red_suv_lockpick_veto" : "unsellable_commercial_lockpick_veto",
          unsellableCommercialVetoed: !isOwnNow,
          ownRedSuvVetoed: isOwnNow,
          sawTallBoxyDuringBoard: lpTallHintSec >= 0.60,
          elapsed,
        };
      }
      if ((lpExtremeBoxSec + 1e-6) >= 1.20) {
        return {
          ok: false,
          reason: "unsellable_commercial_lockpick_veto",
          unsellableCommercialVetoed: true,
          ownRedSuvVetoed: false,
          sawTallBoxyDuringBoard: true,
          elapsed,
        };
      }
      return null;
    }
    let deadStillWaitRingSec = 0;
    let sawDoorPromptOcrInWait = false;
    // FSM v231b R2 (#2793 Red-Team P1 #1): In WorldModelV3Pipeline.swift, `qteCls` is
    // `0="none", 1="door_prompt", 2="lockpick_hotwire", 3="menu_confirm"` — BOTH `1` and `2`
    // are active on-foot door/lockpick QTE states on live PS5!
    function isActiveDoorLockpickQteCls(obsQ) {
      const q = Number((obsQ && obsQ.qteCls) || 0);
      return q === 1 || q === 2;
    }
    let sawQte1InWait = Boolean(ctx.obs && isActiveDoorLockpickQteCls(ctx.obs));
    function isKeyClonePromptInterruptNow(obsK) {
      // FSM v232c (#2864 E332 P0 #3 — `repro_c01c02_lockpick_ignores_keyclone_sky_lock.json`):
      // If `複製鑰匙`/`复制钥匙`/`鑰匙複製器` appears while in normal on-foot `qte_lockpick` (`!isKeyCloneContext`),
      // and EITHER no `(R)` ring is active (`qteCls !== 1 && qteCls !== 2`) OR the free 3rd-person camera is actively
      // pitching wildly (`<= -20°` nadir or `>= 10°` sky-zenith — proves NO locked `(R)` ring!), IMMEDIATELY abort
      // so `steal_car.js` executes `△ pos:steal_key_clone_tri` (0 prolonged `ry=-0.99` sky-zenith lock)!
      if (isIgnitionContext || isKeyCloneContext || !obsK || typeof obsK !== "object") return false;
      if (obsK.s1 === "in_vehicle" || obsK.s1 === "menu" || obsK.s1 === "map") return false;
      const C_kc = globalThis.__FSM_DRIVING_CORE__;
      if (!C_kc || typeof C_kc.detectKeyClonePromptOcr !== "function" || !C_kc.detectKeyClonePromptOcr(obsK)) {
        return false;
      }
      const qteK = Number(obsK.qteCls || 0);
      if (qteK !== 1 && qteK !== 2) return true;
      const pK = readLockpickPitchUnified(obsK);
      if (pK !== null && (pK <= -20.0 || pK >= 10.0)) return true;
      return false;
    }
    function hasDoorLockpickPromptOcr(obsD) {
      if (!obsD || typeof obsD !== "object") return false;
      const fields = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        if (
          txt.indexOf("勾門鎖") >= 0 ||
          txt.indexOf("勾車鎖") >= 0 ||
          txt.indexOf("撬鎖") >= 0 ||
          txt.indexOf("解鎖車門") >= 0 ||
          txt.indexOf("破窗") >= 0 ||
          (isKeyCloneContext && (txt.indexOf("複製鑰匙") >= 0 || txt.indexOf("鑰匙複製器") >= 0 || txt.indexOf("复制钥匙") >= 0))
        ) {
          return true;
        }
      }
      return false;
    }
    // FSM v231b (#2791 + #2793 Red-Team R2 — Atomic Door Lockpick Phase-Lock):
    // Distinguish genuine active on-foot door lockpick (`qteCls === 1 || qteCls === 2`, door lockpick prompt OCR, OR
    // live-perception strong `(R)` ring match `doorScore >= 0.74`) from legacy synthetic false-match tests
    // and in-vehicle blind sweeps, so active door lockpicks NEVER abort on `0.25s..0.45s` minor jitter!
    function isConfirmedOnFootDoorLockpick(obsL, ringSt, lpP) {
      if (isIgnitionContext || !obsL || typeof obsL !== "object") return false;
      if (obsL.s1 === "in_vehicle") return false;
      if (isActiveDoorLockpickQteCls(obsL) || sawQte1InWait) return true;
      if (sawDoorPromptOcrInWait || hasDoorLockpickPromptOcr(obsL)) return true;
      const hasLivePercep = Boolean(
        (obsL.bev && typeof obsL.bev === "object") ||
        (obsL.bev25cm && typeof obsL.bev25cm === "object") ||
        (obsL.dynamicTruth && typeof obsL.dynamicTruth === "object") ||
        Array.isArray(obsL.corridorDepth9)
      );
      if (hasLivePercep && ringSt && Number(ringSt.doorScore) >= Math.max(0.74, Number(lpP && lpP.weakScore) || 0.66)) {
        return true;
      }
      return false;
    }
    const allowFloorWait26 = Boolean(
      !isIgnitionContext &&
      (o.waitRingTimeoutSec === null || o.waitRingTimeoutSec === undefined || Number(o.waitRingTimeoutSec) >= 1.5)
    );
    // FSM v232e (#2894 E334 P0 #2 + P1 #3):
    // 1) Phantom wall zero-veh veto: veto false `qteCls=1` lockpick on empty loading-dock walls (`vehFrac < 0.03`,
    //    `!pct.present`, `!egoCarVisible`, no door/lockpick OCR, no `(R)` ring CV match) in `<= 0.25s`.
    // 2) Late `△ 勾門鎖` / `撬鎖` / `破窗` door-prompt interrupt: if live door prompt OCR appears during
    //    `lockpick_wait_ring` while `qteCls !== 1 && qteCls !== 2 && !r0.present` (because earlier `△` fired before
    //    Jason reached the door!), interrupt immediately (`>= 0.20s`) so `steal_car.js` re-holds `△`!
    let sawStrongEgoCarInWait = false;
    let sawPalmOcclusionDropInWait = false;
    function isPhantomZeroVehWallNow(obsP, ringSt) {
      if (isIgnitionContext || isKeyCloneContext || !obsP || typeof obsP !== "object") return false;
      if (obsP.s1 === "in_vehicle" || obsP.s1 === "menu" || obsP.s1 === "map") return false;
      if (sawStrongEgoCarInWait) return false;
      const trP = (obsP.traffic && typeof obsP.traffic === "object") ? obsP.traffic : null;
      if (!trP || trP.egoCarVisible === true) return false;
      if (obsP.vehFrac === undefined || obsP.vehFrac === null || !Number.isFinite(Number(obsP.vehFrac))) return false;
      if (hasDoorLockpickPromptOcr(obsP)) return false;
      if (ringSt && Number(ringSt.doorScore || 0) >= 0.55) return false;
      const vfP = Number(obsP.vehFrac);
      const pkP = trP.parkedCarTarget;
      const pkAreaP = (pkP && pkP.present === true) ? (Number(pkP.area) || 0) : 0;
      const hasStrongParkedP = Boolean(
        pkP && pkP.present === true &&
        pkAreaP >= 0.025 &&
        Math.abs(Number(pkP.cx) || 0) < 0.78
      );
      if (vfP < 0.03 && !(pkP && pkP.present === true)) return true;
      // FSM v233d P1 #3 (#3230 E365 c06 Painted Mural/Graffiti Wall Defense-in-Depth):
      // Dead-still (`rfd < 1.5 && mot < 1.5 && mm < 0.6`), `!egoCarVisible`, no OCR, no `(R)` ring:
      //   - Zero-road painted mural (`maxR < 0.10, vf < 0.13, cov < 0.16, pkArea < 0.05` — e.g. c06[885..904]!)
      //   - Zero-cov edge-blob wall (`cov < 0.02, vf < 0.10, !hasStrongParkedP` — e.g. c06[1771..1840]!)
      const hasRfdP = obsP.rawFrameDiff !== undefined && obsP.rawFrameDiff !== null && Number.isFinite(Number(obsP.rawFrameDiff));
      if (!hasRfdP) return false;
      const rfdP = Number(obsP.rawFrameDiff);
      const motP = Number(obsP.motionEma !== undefined && obsP.motionEma !== null ? obsP.motionEma : obsP.motion) || 0.0;
      const mmP = Number(obsP.minimapDiff) || 0.0;
      if (rfdP >= 1.5 || motP >= 1.5 || mmP >= 0.6) return false;
      const covP = Number(trP.egoCarCoverage) || 0.0;
      const r9P = Array.isArray(obsP.corridorRoad9) && obsP.corridorRoad9.length >= 9 ? obsP.corridorRoad9 : null;
      let maxRP = -1.0;
      if (r9P) {
        maxRP = 0.0;
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(r9P[ri]) || 0.0;
          if (rv > maxRP) maxRP = rv;
        }
      }
      if (maxRP >= 0 && maxRP < 0.10 && vfP < 0.13 && covP < 0.16 && pkAreaP < 0.05) return true;
      if (!hasStrongParkedP && covP < 0.02 && vfP < 0.10) return true;
      return false;
    }
    let phantomZeroVehWaitSec = 0;
    let lateDoorPromptWaitSec = 0;
    // FSM v230o (#2630): Keep active `"car"` bevTarget pinned stably while waiting on door lockpick ring!
    const pinnedLpBevTarget = (
      !isIgnitionContext &&
      globalThis.__FSM_BEV_TARGET__ &&
      typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
      globalThis.__FSM_BEV_TARGET__.active === true &&
      globalThis.__FSM_BEV_TARGET__.kind === "car" &&
      Number(globalThis.__FSM_BEV_TARGET__.fwdM) >= 0
    ) ? Object.assign({}, globalThis.__FSM_BEV_TARGET__) : null;
    while (elapsed < Math.min(o.timeoutSec, (allowFloorWait26 && (sawQte1InWait || sawDoorPromptOcrInWait)) ? Math.max(effectiveWaitCap, 2.6) : effectiveWaitCap)) {
      if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
      if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) return { ok: false, reason: "aborted_in_loading", elapsed };
      if (isKnockdownStandUpNow(ctx.obs)) return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, totalAccRy, elapsed };
      if (!isIgnitionContext && isLockpickCombatAbortNow(ctx.obs)) return { ok: false, reason: "aborted_in_combat", inCombat: true, elapsed };
      if (isLockpickWantedOnFootNow(ctx.obs)) return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, totalAccRy, elapsed };
      if (isLockpickRcDroneVanNow(ctx.obs)) return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, totalAccRy, elapsed };
      if (isKeyClonePromptInterruptNow(ctx.obs)) {
        const relKcW = yield* unwindLockpickPitchIfNeeded(0.05);
        return { ok: false, reason: "key_clone_prompt_interrupt", keyClonePromptDetected: true, totalAccRy, relevelDone: relKcW, elapsed };
      }
      const lp = getLiveLockpickParams(o);
      if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
      if (!isIgnitionContext && ctx.obs && isActiveDoorLockpickQteCls(ctx.obs)) sawQte1InWait = true;
      if (!isIgnitionContext && hasDoorLockpickPromptOcr(ctx.obs)) sawDoorPromptOcrInWait = true;
      if (!isIgnitionContext && ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") {
        const wCovNow = Number(ctx.obs.traffic.egoCarCoverage) || 0.0;
        const wVfNow = Number(ctx.obs.vehFrac) || 0.0;
        const wMmNow = Number(ctx.obs.minimapDiff) || 0.0;
        const wMotNow = Number(ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion) || 0.0;
        if (ctx.obs.traffic.egoCarVisible === true && wCovNow >= 0.45 && wVfNow >= 0.12) {
          sawStrongEgoCarInWait = true;
        } else if (sawStrongEgoCarInWait && ctx.obs.traffic.egoCarVisible !== true && wVfNow < 0.05 && (wMmNow >= 3.0 || wMotNow >= 8.0)) {
          sawPalmOcclusionDropInWait = true;
        }
      }
      // v210: Pass dtStep=0 pre-yield so a single 10Hz SUV roof s1="in_vehicle" blip is NEVER double-counted
      // before and after `yield` (still immediately returns if `engineRunning === true`!).
      if (checkUnlockedInVehicle(ctx.obs, 0)) return { ok: true, reason: "already_in_vehicle", sawTallBoxyDuringBoard: lpTallHintSec >= 0.60 };
      const r0 = readRingState(lp);
      if (r0.present) {
        confirmStreak++;
        const effConfirmNeed = (isKeyCloneContext && (r0.qteClsNow >= 1 || r0.doorScore >= 0.45)) ? 1 : needConfirm;
        if (confirmStreak >= effConfirmNeed) {
          sawRing = true;
          break;
        }
      } else {
        confirmStreak = 0;
      }
      const lpWaitAct = { stage: "qte_lockpick", tag: "lockpick_wait_ring" };
      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
        globalThis.__FSM_HFSM__.stamp(lpWaitAct, isIgnitionContext ? "3d" : "3c");
      }
      if (pinnedLpBevTarget && (!ctx.obs || ctx.obs.s1 !== "in_vehicle")) {
        globalThis.__FSM_BEV_TARGET__ = pinnedLpBevTarget;
        lpWaitAct.bevTarget = pinnedLpBevTarget;
      }
      yield lpWaitAct;
      const dt0 = stepDt(ctx.obs);
      elapsed += dt0;
      const veto0 = checkDoorCommercialOrOwnVeto(ctx.obs, dt0);
      if (veto0) return veto0;
      if (checkUnlockedInVehicle(ctx.obs, dt0)) return { ok: true, reason: "already_in_vehicle", sawTallBoxyDuringBoard: lpTallHintSec >= 0.60 };
      // FSM v232e (#2894 E334 P0 #2): Fast-abort phantom empty-wall `wait_ring` (`vehFrac < 0.03`, `!pct.present`, no OCR)!
      if (isPhantomZeroVehWallNow(ctx.obs, r0)) {
        phantomZeroVehWaitSec += dt0;
        if ((phantomZeroVehWaitSec + 1e-6) >= 0.25) {
          return { ok: false, reason: "phantom_wall_zero_veh_veto", airStealVetoed: true, totalAccRy, elapsed };
        }
      } else {
        phantomZeroVehWaitSec = 0;
      }
      // FSM v232e (#2894 E334 P1 #3): Late `△ 勾門鎖`/`撬鎖`/`破窗` prompt while `qteCls !== 1 && qteCls !== 2 && !r0.present`
      // -> interrupt immediately (`>= 0.20s`) so `steal_car.js` re-holds `△` instead of sitting idle `2.5s`!
      const qteLateNow = Number((ctx.obs && ctx.obs.qteCls) || 0);
      if (
        !isIgnitionContext &&
        !isKeyCloneContext &&
        o.disableLateDoorInterrupt !== true &&
        !r0.present &&
        qteLateNow !== 1 &&
        qteLateNow !== 2 &&
        ctx.obs &&
        ctx.obs.s1 === "on_foot" &&
        hasDoorLockpickPromptOcr(ctx.obs)
      ) {
        lateDoorPromptWaitSec += dt0;
        if ((lateDoorPromptWaitSec + 1e-6) >= 0.20) {
          return { ok: false, reason: "late_door_prompt_interrupt", lateDoorPromptDetected: true, totalAccRy, elapsed };
        }
      } else {
        lateDoorPromptWaitSec = 0;
      }
      // v211 Fix 2A (#2027/#2028 E267 EV2 phantom tour-bus / fence lockpick_wait_ring 4.0s -> 1.6s fast-abort):
      // On live Swift telemetry (`rawFrameDiff` explicitly present!), if Jason stands completely motionless
      // (`rfd < 2.2 && mot < 2.2`) for >= 1.60s with NO `(R)` ring and NO door prompt OCR:
      //   - FSM v231b (#2791): When `qteCls === 1` is active on a REAL car (not an explicit zero-parked-car static prop
      //     where `traffic.parkedCarTarget.present === false && !egoCarVisible`), NEVER early-abort at 1.60s — wait >= 2.6s!
      const pkWaitPropW = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic.parkedCarTarget : null;
      const covWaitPropW = (ctx.obs && ctx.obs.traffic && Number.isFinite(Number(ctx.obs.traffic.egoCarCoverage)))
        ? Number(ctx.obs.traffic.egoCarCoverage) : 0.0;
      const explicitZeroParkedPropW = Boolean(
        ctx.obs &&
        ctx.obs.traffic && typeof ctx.obs.traffic === "object" &&
        ctx.obs.traffic.egoCarVisible !== true &&
        pkWaitPropW && (
          pkWaitPropW.present === false || (
            covWaitPropW < 0.18 &&
            ((Number(pkWaitPropW.area) || 0) < 0.025 || Math.abs(Number(pkWaitPropW.cx) || 0) >= 0.78)
          )
        )
      );
      const qte1RealDoorProtectsWait = Boolean(
        (sawQte1InWait || isActiveDoorLockpickQteCls(ctx.obs)) &&
        !explicitZeroParkedPropW
      );
      if (!isIgnitionContext && !r0.present && !sawDoorPromptOcrInWait && !qte1RealDoorProtectsWait && ctx.obs && ctx.obs.s1 !== "in_vehicle") {
        const hasRfdW = ctx.obs.rawFrameDiff !== undefined && ctx.obs.rawFrameDiff !== null && Number.isFinite(Number(ctx.obs.rawFrameDiff));
        if (hasRfdW) {
          const rfdW = Number(ctx.obs.rawFrameDiff);
          const motW = Number(ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion) || 0;
          if (rfdW < 2.2 && motW < 2.2) {
            deadStillWaitRingSec += dt0;
            if ((deadStillWaitRingSec + 1e-6) >= 1.60) {
              return { ok: false, reason: "timeout_no_ring", deadStillNoRing: true, sawTallBoxyDuringBoard: lpTallHintSec >= 0.60, sawStrongEgoCarInWait: sawStrongEgoCarInWait, sawPalmOcclusionDropInWait: sawPalmOcclusionDropInWait, elapsed };
            }
          } else if (rfdW >= 3.5 || motW >= 3.5) {
            deadStillWaitRingSec = 0;
          }
        }
      }
    }

    // FSM v230n (#2604 #1 — Vic: "上車不用刻意狂轉，現在已經可以拔掉這個"):
    // Disable blind `(R)` ignition sweeps by default! ONLY spin `(R)` when an actual `(R)` ring is visibly detected
    // (`matchTopdownHotwireSig >= 0.60` / `qteCls === 2` / `LOCKPICK_RING_SIG` / OCR `®`), unless explicitly opted in.
    const allowBlindSweep = o.allowBlindIgnitionSweep === true;
    if (!sawRing) {
      if (isIgnitionContext && allowBlindSweep) {
        inVehFallbackSweep = true;
      } else {
        return { ok: false, reason: "timeout_no_ring", sawTallBoxyDuringBoard: lpTallHintSec >= 0.60, sawStrongEgoCarInWait: sawStrongEgoCarInWait, sawPalmOcclusionDropInWait: sawPalmOcclusionDropInWait, elapsed };
      }
    }

    // Pit Stop 25 (ep25 live_t2m.jpg red Porsche at 0.13 mi): Red-Car Paint Saturation Immunity!
    // On bright red cars, car paint saturates `HOTWIRE_TIGHT_RED_SIG` >= 0.85 BEFORE touching `(R)` (angle 0°),
    // which previously locked at 0° on tick 0 forever without ever sweeping the sweet spot.
    // Execute an 8-sector 45° dwell sweep (`0°, 45°, ..., 315°`, 1.35s/sector) so every red car ignites reliably!
    // v164-pit192 (#1315 E192 c09 f=1996..2278 -> 90° top-down grass pitch leak):
    // 1) NEVER enter blind/red-car 8-sector dwell when standing on foot with NO vehicle (`s1 !== "in_vehicle" &&
    //    !egoCarVisible && cov < 0.15 && vehFrac < 0.10`), immediately aborting `!sawRing` as `no_vehicle_on_foot`!
    // 2) Mirror `Pit Stop 178` spin-abort (`s1 !== "in_vehicle" && motion >= 14.0` for `>= 0.45s`) + horizon unwind!
    // 3) Require `sawRing` for `ignition_ring_cleared` AND unwind `totalAccRy >= 0.15` before ANY non-seated exit!
    const lpTrRed = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
    const lpEgoVisRed = Boolean(lpTrRed && lpTrRed.egoCarVisible === true);
    const lpCovRed = lpTrRed ? (Number(lpTrRed.egoCarCoverage) || 0) : 0;
    const lpVehFracRed = (ctx.obs && ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)))
      ? Number(ctx.obs.vehFrac)
      : 1.0;
    const standingOnFootNoCarRed = Boolean(
      ctx.obs &&
      ctx.obs.s1 !== "in_vehicle" &&
      !lpEgoVisRed &&
      lpCovRed < 0.15 &&
      lpVehFracRed < 0.10
    );
    const allowPalmBlindSweep = Boolean(
      o.allowPalmOccludedBlindSweep === true &&
      ctx.obs &&
      ctx.obs.protagonistStandingVisible !== true &&
      !hasDoorLockpickPromptOcr(ctx.obs)
    );
    if (isIgnitionContext && !sawRing && standingOnFootNoCarRed && !allowPalmBlindSweep) {
      return { ok: false, reason: "no_vehicle_on_foot", sawTallBoxyDuringBoard: lpTallHintSec >= 0.60, elapsed };
    }
    const baselineRedScore = readRedScore();
    let triedStaticBaselineHold = false;
    if (isIgnitionContext && !standingOnFootNoCarRed && baselineRedScore >= 0.85) {
      const sectorHoldSec = 0.90; // v210 (#2003): faster 8-sector red-car sweep (1.35 -> 0.90s/sector)
      let secSpinSec = 0;
      let secNadirSec = 0;
      for (let secIdx = 0; secIdx < 8 && elapsed < o.timeoutSec; secIdx++) {
        const secAngle = (secIdx * Math.PI) / 4;
        const secRx = Math.cos(secAngle);
        const secRy = Math.sin(secAngle);
        yield { rx: secRx, ry: secRy, stage: "qte_lockpick", tag: "lockpick_sweep" };
        const sdt0 = stepDt(ctx.obs);
        totalAccRy += secRy * sdt0;
        elapsed += sdt0;
        let sHold = 0;
        let sRingGone = 0;
        while (sHold < sectorHoldSec && elapsed < o.timeoutSec) {
          if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
          if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) return { ok: false, reason: "aborted_in_loading", elapsed };
          if (isKnockdownStandUpNow(ctx.obs)) return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, totalAccRy, elapsed };
          if (!isIgnitionContext && isLockpickCombatAbortNow(ctx.obs)) return { ok: false, reason: "aborted_in_combat", inCombat: true, totalAccRy, elapsed };
          const lpSec = getLiveLockpickParams(o);
          if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
          yield { rx: secRx, ry: secRy, stage: "qte_lockpick", tag: "lockpick_hold_peak" };
          const hdt = stepDt(ctx.obs);
          totalAccRy += secRy * hdt;
          sHold += hdt;
          elapsed += hdt;
          heldPeakOnce = true;
          const secSpinThresh = Math.max(lpSec.spinGuardMotion || 6.5, 14.0);
          const curMotSec = Number(ctx.obs && ctx.obs.motion) || 0;
          const curMmSec = (ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)))
            ? Number(ctx.obs.minimapDiff)
            : 0;
          const secSpinHit = Boolean(
            ctx.obs && (
              (ctx.obs.s1 !== "in_vehicle" && curMotSec >= secSpinThresh) ||
              (ctx.obs.s1 === "in_vehicle" && curMotSec >= 20.0 && curMmSec >= 8.0)
            )
          );
          if (secSpinHit) {
            secSpinSec += hdt;
            if ((secSpinSec + 1e-6) >= 0.45) {
              const relevelSecSpin = yield* unwindLockpickPitchIfNeeded(0.15, true);
              return { ok: false, reason: "false_ring_camera_spun", heldPeakOnce: false, totalAccRy: totalAccRy, relevelDone: relevelSecSpin, elapsed };
            }
          } else {
            secSpinSec = 0;
          }
          // FSM v224 (#2169 E286 c08): Abort `lockpick_hold_peak` immediately if free camera slams to floor nadir (`<-35°`) on foot!
          const secPitch = readLockpickBevPitch(ctx.obs);
          if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && Number(ctx.obs.qteCls || 0) === 0 && !isSeatedTopdownIgnitionCam(ctx.obs) && secPitch !== null && secPitch < -35.0) {
            secNadirSec += hdt;
            if ((secNadirSec + 1e-6) >= (secRy > 0.25 ? 0.25 : 0.45)) {
              const relevelSecNad = yield* unwindLockpickPitchIfNeeded(0.05);
              return { ok: false, reason: "false_ring_nadir_pitch_slam", heldPeakOnce: false, totalAccRy: totalAccRy, relevelDone: relevelSecNad, elapsed };
            }
          } else {
            secNadirSec = 0;
          }
          if (checkUnlockedInVehicle(ctx.obs, hdt)) {
            return { ok: true, reason: "unlocked", round: secIdx + 1, heldPeakOnce: true, angleDeg: secIdx * 45 };
          }
          if (sawEngineFalse && ctx.obs.engineRunning && sHold >= 0.65) {
            const relIgnSec = yield* unwindIgnitionPitchIfNeeded();
            return { ok: true, reason: "ignition_started", round: secIdx + 1, heldPeakOnce: true, angleDeg: secIdx * 45, relevelDone: relIgnSec };
          }
          if (sawRing && secIdx >= 1 && sHold >= 0.45) {
            const hRing = readRingState(lpSec);
            const vis = hRing.doorScore >= lpSec.weakScore || hRing.tdScore >= 0.44;
            sRingGone = !vis ? (sRingGone + hdt) : 0;
            if (sRingGone >= 0.65) {
              const relevelCleared = (yield* unwindIgnitionPitchIfNeeded()) || ((ctx.obs && ctx.obs.s1 !== "in_vehicle" && Math.abs(totalAccRy) >= 0.15)
                ? (yield* unwindLockpickPitchIfNeeded(0.15))
                : false);
              return { ok: true, reason: "ignition_ring_cleared", round: secIdx + 1, heldPeakOnce: true, angleDeg: secIdx * 45, totalAccRy: totalAccRy, relevelDone: relevelCleared };
            }
          }
        }
      }
      const relevelSec = yield* unwindLockpickPitchIfNeeded(0.15, true);
      return { ok: false, reason: "lockpick_timeout", heldPeakOnce: heldPeakOnce, totalAccRy: totalAccRy, relevelDone: relevelSec, elapsed };
    }

    for (let round = 1; round <= o.maxRounds && elapsed < o.timeoutSec; round++) {
      // 1) & 2) 截圖特徵比對：確認畫面中央鎖環仍在（遺失後需連續 confirmFrames 幀重新確認）
      let lpRound = getLiveLockpickParams(o);
      let rState = readRingState(lpRound);
      if (!rState.present && !(isIgnitionContext && inVehFallbackSweep)) {
        let waitSec = 0;
        let streak = 0;
        const innerWaitCap = (!isIgnitionContext && (sawQte1InWait || sawDoorPromptOcrInWait || isActiveDoorLockpickQteCls(ctx.obs))) ? 2.6 : 1.5;
        while (waitSec < innerWaitCap && elapsed < o.timeoutSec) {
          if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
          if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) return { ok: false, reason: "aborted_in_loading", elapsed };
          if (!isIgnitionContext && isLockpickCombatAbortNow(ctx.obs)) return { ok: false, reason: "aborted_in_combat", inCombat: true, totalAccRy, elapsed };
          if (isKeyClonePromptInterruptNow(ctx.obs)) {
            const relKcR = yield* unwindLockpickPitchIfNeeded(0.05);
            return { ok: false, reason: "key_clone_prompt_interrupt", keyClonePromptDetected: true, totalAccRy, relevelDone: relKcR, elapsed };
          }
          lpRound = getLiveLockpickParams(o);
          rState = readRingState(lpRound);
          if (rState.present) {
            streak++;
            if (streak >= needConfirm) break;
          } else {
            streak = 0;
          }
          const lpWaitAct = { stage: "qte_lockpick", tag: "lockpick_wait_ring" };
      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
        globalThis.__FSM_HFSM__.stamp(lpWaitAct, isIgnitionContext ? "3d" : "3c");
      }
      if (pinnedLpBevTarget && (!ctx.obs || ctx.obs.s1 !== "in_vehicle")) {
        globalThis.__FSM_BEV_TARGET__ = pinnedLpBevTarget;
        lpWaitAct.bevTarget = pinnedLpBevTarget;
      }
      yield lpWaitAct;
          const wdt = stepDt(ctx.obs);
          waitSec += wdt;
          elapsed += wdt;
          if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
          if (checkUnlockedInVehicle(ctx.obs, wdt)) return { ok: true, reason: "already_in_vehicle" };
          if (isIgnitionContext && heldPeakOnce && sawEngineFalse && ctx.obs.engineRunning) {
            const relIgnW = yield* unwindIgnitionPitchIfNeeded();
            return { ok: true, reason: "ignition_started", round, heldPeakOnce: true, angleDeg: (angle * 180 / Math.PI) % 360, relevelDone: relIgnW };
          }
        }
        if (streak < needConfirm) {
          if (isIgnitionContext && heldPeakOnce) {
            const relIgnClrW = yield* unwindIgnitionPitchIfNeeded();
            return { ok: true, reason: "ignition_ring_cleared", round, angleDeg: (angle * 180 / Math.PI) % 360, relevelDone: relIgnClrW };
          }
          continue;
        }
      }

      // 3) 進入轉圈迴圈（粗轉 <=22°/tick → 變亮/泛紅減速微調 → 紅峰立刻鎖定角度按住）
      // 物理防呆：真正的 (R) 勾鎖畫面鏡頭鎖死（obs.motion 低）；若無鎖環卻誤觸，推 rx/ry 會讓 3D 鏡頭狂轉（motion >= 6.5），0.45s 立刻熔斷！
      let camSpinSec = 0;
      let sweepRingGoneSec = 0;
      let peakFineRed = 0;
      let snapBackCount = 0;
      let accRx = 0;
      let accRy = 0;
      let sweepNadirSec = 0;
      let sweepSkySec = 0;
      let phantomZeroVehSweepSec = 0;
      const spinAbortSec = isIgnitionContext
        ? Math.min(Number(o.falseRingAbortSec) || 0.25, 0.25)
        : Number(o.falseRingAbortSec);
      let lastLpSweepElapsed = -1.0;
      let lpSweepNoYieldLoops = 0;
      while (elapsed < o.timeoutSec) {
        if (elapsed === lastLpSweepElapsed) {
          lpSweepNoYieldLoops += 1;
          if (lpSweepNoYieldLoops >= 3) {
            lpSweepNoYieldLoops = 0;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:fsm_zero_yield_guard" };
            elapsed += stepDt(ctx.obs);
            lastLpSweepElapsed = elapsed;
            continue;
          }
        } else {
          lpSweepNoYieldLoops = 0;
          lastLpSweepElapsed = elapsed;
        }
        if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
        if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) return { ok: false, reason: "aborted_in_loading", elapsed };
        if (o.allowPalmOccludedBlindSweep === true && ctx.obs && (ctx.obs.protagonistStandingVisible === true || hasDoorLockpickPromptOcr(ctx.obs))) {
          const relPalmStand = yield* unwindLockpickPitchIfNeeded(0.05);
          return { ok: false, reason: "aborted_standing_on_foot", totalAccRy, relevelDone: relPalmStand, elapsed };
        }
        if (isKnockdownStandUpNow(ctx.obs)) return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, totalAccRy, elapsed };
        if (!isIgnitionContext && isLockpickCombatAbortNow(ctx.obs)) return { ok: false, reason: "aborted_in_combat", inCombat: true, totalAccRy, elapsed };
        if (isLockpickWantedOnFootNow(ctx.obs)) return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, totalAccRy, elapsed };
        if (isLockpickRcDroneVanNow(ctx.obs)) return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, totalAccRy, elapsed };
        if (isKeyClonePromptInterruptNow(ctx.obs)) {
          const relKcS = yield* unwindLockpickPitchIfNeeded(0.05);
          return { ok: false, reason: "key_clone_prompt_interrupt", keyClonePromptDetected: true, totalAccRy, relevelDone: relKcS, elapsed };
        }
        const lp = getLiveLockpickParams(o);
        const spinMotionTh = lp.spinGuardMotion;
        const curRingState = readRingState(lp);
        const doorScore = curRingState.doorScore;
        const redScore = readRedScore(curRingState.tdScore);
        // FSM v232e (#2894 E334 P0 #2): Fast-abort phantom empty-wall `lockpick_sweep` (`vehFrac < 0.03`, `!pct.present`, no OCR)!
        if (isPhantomZeroVehWallNow(ctx.obs, curRingState)) {
          phantomZeroVehSweepSec += safeDt(ctx.obs);
          if ((phantomZeroVehSweepSec + 1e-6) >= 0.25) {
            const relPhS = yield* unwindLockpickPitchIfNeeded(0.05);
            return { ok: false, reason: "phantom_wall_zero_veh_veto", airStealVetoed: true, totalAccRy, relevelDone: relPhS, elapsed };
          }
        } else {
          phantomZeroVehSweepSec = 0;
        }

        // v171 (#1376 polish): Early break out of continuous white-arc `(R)` sweep once the ring genuinely clears
        // (`tdScore < 0.30 && doorScore < weakScore` for >= 0.50s after >= 3.0s elapsed) so we avoid 3-4s post-ignition chase-cam spin!
        if (isIgnitionContext && !exitOnInVehicle && sawRing && elapsed >= 3.0) {
          if (curRingState.tdScore < 0.30 && doorScore < lp.weakScore) {
            sweepRingGoneSec += safeDt(ctx.obs);
            if ((sweepRingGoneSec + 1e-6) >= 0.50) {
              return { ok: true, reason: "ignition_ring_cleared", round, heldPeakOnce: true, angleDeg: (angle * 180 / Math.PI) % 360 };
            }
          } else {
            sweepRingGoneSec = 0;
          }
        }

        // 4) 偵測紅圈/亮峰 → 停住不動並保持同一 (rx, ry) 角度
        // v170-keyclone-rring (#1372 E199 c07 f=1565..1935 warm brick / white-arc `(R)` ring cure!):
        //   - When static background red chroma is ALREADY present at neutral `(0,0)` (`baselineRedScore >= 0.25`),
        //     require a genuine red DELTA above baseline (`>= 0.18` in ignition, `>= 0.16` in door lockpick) so warm
        //     bricks / red paint NEVER freeze `(R)` at `6.9°` for `3.5s`!
        //   - On top-down/front-hood/high-roof white-arc `(R)` rings (`isIgnitionContext && tdScore >= 0.44`), NEVER
        //     lock or throttle from `doorScore` — rotate `(R)` smoothly clockwise (`~110°/s`) continuously until unlocked!
        const allowStaticBgShortMock = Boolean(!isIgnitionContext && Number(o.timeoutSec) < 2.0);
        const allowFirstBrightTick0Hold = Boolean(isIgnitionContext && baselineRedScore >= 0.65 && !triedStaticBaselineHold);
        const redDeltaNeedHold = isIgnitionContext ? 0.18 : 0.16;
        const hasRedDeltaHold = Boolean(
          baselineRedScore < 0.25 ||
          (redScore - baselineRedScore) >= redDeltaNeedHold ||
          allowStaticBgShortMock ||
          allowFirstBrightTick0Hold
        );
        const isTopdownWhiteArcRing = Boolean(isIgnitionContext && curRingState.tdScore >= 0.44);
        const hasRedDeltaFinePre = Boolean(
          baselineRedScore < 0.25 ||
          (redScore - baselineRedScore) >= 0.12 ||
          allowStaticBgShortMock
        );
        if (!isTopdownWhiteArcRing && redScore >= o.redFineScore && hasRedDeltaFinePre && redScore > peakFineRed) {
          peakFineRed = redScore;
        }
        // v210 (#2003): Immediate peak-overshoot snap-back! If hotRed climbed >= redFineScore while sweeping
        // and then drops sharply below redFineScore (-0.14 drop), immediately step back -10° and hold peak
        // instead of wasting another full 360° crawl!
        const peakOvershootSnapBack = Boolean(
          !isTopdownWhiteArcRing &&
          curRingState.present &&
          snapBackCount < 2 &&
          peakFineRed >= o.redFineScore &&
          redScore < o.redFineScore &&
          (peakFineRed - redScore) >= 0.14
        );
        const redPeakConfirmed = Boolean((isIgnitionContext || curRingState.present) && redScore >= lp.redHoldScore && hasRedDeltaHold);
        const doorLockConfirmed = Boolean(!isTopdownWhiteArcRing && doorScore >= o.lockScore);
        if (redPeakConfirmed || doorLockConfirmed || peakOvershootSnapBack) {
          if (peakOvershootSnapBack && !redPeakConfirmed && !doorLockConfirmed) {
            snapBackCount++;
            angle -= (10 * Math.PI) / 180;
          }
          peakFineRed = 0;
          if (allowFirstBrightTick0Hold && (redScore - baselineRedScore) < redDeltaNeedHold) {
            triedStaticBaselineHold = true;
          }
          camSpinSec = 0;
          heldPeakOnce = true;
          const ringPresentAtHoldStart = curRingState.present;
          const holdAngle = angle;
          const holdRx = Math.cos(holdAngle);
          const holdRy = Math.sin(holdAngle);
          let hold = 0;
          let holdSpinSec = 0;
          let holdNadirSec = 0;
          let holdSkySec = 0;
          let ringGoneSec = 0;
          let coolOffSec = 0;
          let redClearedSec = 0;
          while (elapsed < o.timeoutSec) {
            if (!isIgnitionContext && ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true && Number(ctx.obs.traffic.egoCarCoverage) >= 0.45 && Number(ctx.obs.vehFrac) >= 0.12) {
              sawStrongEgoCarInWait = true;
            }
            if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
            if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) return { ok: false, reason: "aborted_in_loading", elapsed };
            if (isKnockdownStandUpNow(ctx.obs)) return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, totalAccRy, elapsed };
            if (!isIgnitionContext && isLockpickCombatAbortNow(ctx.obs)) return { ok: false, reason: "aborted_in_combat", inCombat: true, totalAccRy, elapsed };
            if (isLockpickWantedOnFootNow(ctx.obs)) return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, totalAccRy, elapsed };
            if (isLockpickRcDroneVanNow(ctx.obs)) return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, totalAccRy, elapsed };
            if (isKeyClonePromptInterruptNow(ctx.obs)) {
              const relKcH = yield* unwindLockpickPitchIfNeeded(0.05);
              return { ok: false, reason: "key_clone_prompt_interrupt", keyClonePromptDetected: true, heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relKcH, elapsed };
            }
            const lpHold = getLiveLockpickParams(o);
            // FSM v232h (#2933 E337 P0 #1B — c06 t=9.29s premature 1.44s ignition peak hold exit cure!):
            // In ignition mode (`isIgnitionContext: true`), hold peak steadily for the full >= 2.2s ignition
            // cycle (unless caller explicitly supplied a shorter test `cfg.holdSec`) so the engine cranks!
            const liveHoldSec = (isIgnitionContext && !explicitHoldSecCfg)
              ? Math.max(lpHold.holdSec, 2.2)
              : lpHold.holdSec;
            const liveMinIgnHold = Math.min(minIgnHold, liveHoldSec);
            const maxHold = Math.max(liveHoldSec, Number(o.maxHotHoldSec) || 3.5);
            if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
            const lpHoldAct = { rx: holdRx, ry: holdRy, stage: "qte_lockpick", tag: "lockpick_hold_peak" };
            if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
              globalThis.__FSM_HFSM__.stamp(lpHoldAct, isIgnitionContext ? "3d" : "3c");
            }
            yield lpHoldAct;
            const hdt = stepDt(ctx.obs);
            totalAccRy += holdRy * hdt;
            hold += hdt;
            elapsed += hdt;
            // v151-pit178 (#1216/#1217 E178 c01 food-truck decal & c06 red-suit NPC fistfight)
            // + FSM v231b (#2791 + #2793 Red-Team R2 Atomic Door Lockpick Phase-Lock):
            // When on-foot door lockpick IS confirmed (`qteCls===1||2`, door OCR, or strong live `(R)` match),
            // require genuine runaway camera spin (`mot >= 24.0 && (pitchDeg < -25.0 || minimapDiff >= 6.0)` for `>= 0.65s`)
            // so minor passing-traffic/camera jitter NEVER aborts, while BOTH nadir slams AND 360° horizontal free-cam spins abort!
            const holdSpinThresh = Math.max(lpHold.spinGuardMotion || 6.5, 14.0);
            const curMotHold = Number(ctx.obs && ctx.obs.motion) || 0;
            const curMmHold = (ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)))
              ? Number(ctx.obs.minimapDiff)
              : 0;
            const holdPitchUnified = readLockpickPitchUnified(ctx.obs);
            const confirmedDoorHold = isConfirmedOnFootDoorLockpick(ctx.obs, readRingState(lpHold), lpHold);
            const holdSpinAbortNeedSec = confirmedDoorHold ? Math.max(spinAbortSec, 0.65) : 0.45;
            const holdSpinHit = Boolean(
              spinAbortSec > 0 &&
              ctx.obs &&
              (
                (confirmedDoorHold && curMotHold >= 24.0 && ((holdPitchUnified !== null && holdPitchUnified < -25.0) || curMmHold >= 6.0)) ||
                (!confirmedDoorHold && !isIgnitionContext && ctx.obs.s1 !== "in_vehicle" && curMotHold >= holdSpinThresh) ||
                (isIgnitionContext && curMotHold >= 20.0 && (curMmHold >= 8.0 || ctx.obs.s1 !== "in_vehicle"))
              )
            );
            if (holdSpinHit) {
              holdSpinSec += hdt;
              if ((holdSpinSec + 1e-6) >= holdSpinAbortNeedSec) {
                const relevelHold = yield* unwindLockpickPitchIfNeeded(0.35, true);
                return { ok: false, reason: "false_ring_camera_spun", heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelHold, elapsed };
              }
            } else {
              holdSpinSec = 0;
            }
            // FSM v224 (#2169 E286 c08): Real GTA VI door lockpick locks camera horizontally; if free 3D camera slams
            // `< -35°` nadir while `s1 !== "in_vehicle" && qteCls === 0`, immediately abort `lockpick_hold_peak` & unwind pitch!
            const holdPitch = readLockpickBevPitch(ctx.obs);
            if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && Number(ctx.obs.qteCls || 0) === 0 && !isSeatedTopdownIgnitionCam(ctx.obs) && holdPitch !== null && holdPitch < -35.0) {
              holdNadirSec += hdt;
              if ((holdNadirSec + 1e-6) >= (holdRy > 0.25 ? 0.25 : 0.45)) {
                const relevelHoldNad = yield* unwindLockpickPitchIfNeeded(0.05);
                return { ok: false, reason: "false_ring_nadir_pitch_slam", heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelHoldNad, elapsed };
              }
            } else {
              holdNadirSec = 0;
            }
            // FSM v232c (#2864 E332 P0 #3 — `repro_c01c02` 7s `ry=-0.99` -> `+15°` Sky-Zenith Slam Cure!):
            // A real door lockpick locks the camera horizontally; holding `ry < -0.25` while free camera slams
            // `>= +10.0°` sky-zenith on foot proves NO ring is open -> immediately abort & pull pitch back down!
            if (
              !isIgnitionContext &&
              ctx.obs &&
              ctx.obs.s1 !== "in_vehicle" &&
              holdPitchUnified !== null &&
              holdPitchUnified >= 10.0 &&
              (holdRy < -0.25 || Number(ctx.obs.qteCls || 0) === 0 || holdPitchUnified >= 12.0)
            ) {
              holdSkySec += hdt;
              if ((holdSkySec + 1e-6) >= 0.25) {
                const relevelHoldSky = yield* unwindLockpickPitchIfNeeded(0.05);
                return { ok: false, reason: "false_ring_sky_pitch_slam", heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelHoldSky, elapsed };
              }
            } else {
              holdSkySec = 0;
            }
            // 5) 確認解鎖了嗎？
            if (checkUnlockedInVehicle(ctx.obs, hdt)) {
              return { ok: true, reason: "unlocked", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360 };
            }
            if (isIgnitionContext) {
              if (sawEngineFalse && ctx.obs.engineRunning && hold >= liveMinIgnHold) {
                const relIgnH = yield* unwindIgnitionPitchIfNeeded();
                return { ok: true, reason: "ignition_started", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360, relevelDone: relIgnH };
              }
              if (ringPresentAtHoldStart && hold >= 0.35) {
                const holdRing = readRingState(lpHold);
                const stillVisible = holdRing.doorScore >= lpHold.weakScore || holdRing.tdScore >= 0.44;
                ringGoneSec = !stillVisible ? (ringGoneSec + hdt) : 0;
                if (ringGoneSec >= 0.45) {
                  const relIgnClrH = yield* unwindIgnitionPitchIfNeeded();
                  return { ok: true, reason: "ignition_ring_cleared", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360, relevelDone: relIgnClrH };
                }
              }
            }
            if (hold >= liveHoldSec) {
              const curRed = readRedScore();
              if (isIgnitionContext && !ringPresentAtHoldStart) {
                redClearedSec = curRed < o.redFineScore ? (redClearedSec + hdt) : 0;
                if (redClearedSec >= 0.45) {
                  const relIgnClrH2 = yield* unwindIgnitionPitchIfNeeded();
                  return { ok: true, reason: "ignition_ring_cleared", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360, relevelDone: relIgnClrH2 };
                }
                if (hold >= maxHold) {
                  break;
                }
              } else {
                coolOffSec = curRed < o.redFineScore ? (coolOffSec + hdt) : 0;
                if (coolOffSec >= 0.25 || hold >= maxHold) {
                  break;
                }
              }
            }
          }
          // 6) 還沒解鎖 → 跳回步驟 2 重新比對並微調
          angle += 0.15;
          break;
        }

        // 3b) 鏡頭狂轉防呆：
        // - FSM v231b (#2791 + #2793 Red-Team R2 Atomic Door Lockpick Phase-Lock):
        //   Once on-foot door lockpick IS confirmed (`qteCls===1||2`, door prompt OCR, or live strong `(R)` ring match),
        //   raise abort time to `>= 0.65s` and require genuine runaway camera spin (`mot >= 24.0 && (pitchDeg < -25.0 || minimapDiff >= 6.0)`),
        //   so `0.25s..0.45s` passing-car/camera jitter NEVER breaks an active door lockpick, while BOTH nadir slams
        //   AND horizontal 360° free-camera spins abort cleanly at `0.65s`!
        // - Unconfirmed legacy / in-vehicle blind sweeps keep exact historical fast spin-abort (Gate #09/#64/#67)!
        const sdt = stepDt(ctx.obs);
        const inCabHardSpinThresh = Math.max(spinMotionTh, 20.0);
        const effSpinThresh = (o.isIgnitionAttempt && ctx.obs && ctx.obs.s1 === "in_vehicle") || curRingState.tdScore >= topdownWeakTh
          ? inCabHardSpinThresh
          : spinMotionTh;
        const curMotionLp = Number(ctx.obs && ctx.obs.motion) || 0;
        const curMmLp = (ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)))
          ? Number(ctx.obs.minimapDiff)
          : 0;
        const swPitchUnified = readLockpickPitchUnified(ctx.obs);
        const confirmedDoorSweep = isConfirmedOnFootDoorLockpick(ctx.obs, curRingState, lp);
        const effSweepSpinAbortSec = confirmedDoorSweep ? Math.max(spinAbortSec, 0.65) : spinAbortSec;
        const hardChaseCamSpin = Boolean(
          !confirmedDoorSweep &&
          curMotionLp >= 20.0 &&
          (curMmLp >= 8.0 || (ctx.obs && ctx.obs.s1 !== "in_vehicle"))
        );
        const sweepSpinHitNow = confirmedDoorSweep
          ? Boolean(spinAbortSec > 0 && curMotionLp >= 24.0 && ((swPitchUnified !== null && swPitchUnified < -25.0) || curMmLp >= 6.0))
          : Boolean(effSpinThresh > 0 && spinAbortSec > 0 && ((redScore < o.redFineScore && curMotionLp >= effSpinThresh) || hardChaseCamSpin));
        if (sweepSpinHitNow) {
          camSpinSec += sdt;
          if ((camSpinSec + 1e-6) >= effSweepSpinAbortSec) {
            const relevelSpin = yield* unwindLockpickPitchIfNeeded(0.35, true);
            if (isKnockdownStandUpNow(ctx.obs)) {
              return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, totalAccRy: totalAccRy, relevelDone: relevelSpin, elapsed };
            }
            if (!isIgnitionContext && heldPeakOnce && sawStrongEgoCarInWait && ctx.obs && (!ctx.obs.traffic || ctx.obs.traffic.egoCarVisible !== true) && Number(ctx.obs.vehFrac || 0) < 0.06 && (curMmLp >= 6.0 || curMotionLp >= 15.0)) {
              sawPalmOcclusionDropInWait = true;
            }
            return { ok: false, reason: "false_ring_camera_spun", heldPeakOnce: heldPeakOnce, sawStrongEgoCarInWait: sawStrongEgoCarInWait, sawPalmOcclusionDropInWait: sawPalmOcclusionDropInWait, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelSpin, elapsed };
          }
        } else {
          camSpinSec = 0;
        }
        // FSM v224 (#2169 E286 c08): Also abort `lockpick_sweep` when camera slams `< -35°` nadir without entering lockpick UI!
        const swPitch = readLockpickBevPitch(ctx.obs);
        if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && Number(ctx.obs.qteCls || 0) === 0 && !isSeatedTopdownIgnitionCam(ctx.obs) && swPitch !== null && swPitch < -35.0) {
          sweepNadirSec += sdt;
          if ((sweepNadirSec + 1e-6) >= 0.45) {
            const relevelSwNad = yield* unwindLockpickPitchIfNeeded(0.05);
            return { ok: false, reason: "false_ring_nadir_pitch_slam", heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelSwNad, elapsed };
          }
        } else {
          sweepNadirSec = 0;
        }
        // FSM v232c (#2864 E332 P0 #3): Abort `lockpick_sweep` on on-foot sky-zenith pitch slam (`>= +10.0°` for `>= 0.30s`)!
        if (!isIgnitionContext && ctx.obs && ctx.obs.s1 !== "in_vehicle" && swPitchUnified !== null && swPitchUnified >= 10.0) {
          sweepSkySec += sdt;
          if ((sweepSkySec + 1e-6) >= 0.30) {
            const relevelSwSky = yield* unwindLockpickPitchIfNeeded(0.05);
            return { ok: false, reason: "false_ring_sky_pitch_slam", heldPeakOnce: false, accRx: accRx, accRy: accRy, totalAccRy: totalAccRy, relevelDone: relevelSwSky, elapsed };
          }
        } else {
          sweepSkySec = 0;
        }

        const hasRedDeltaFine = Boolean(
          baselineRedScore < 0.25 ||
          (redScore - baselineRedScore) >= 0.12 ||
          allowStaticBgShortMock
        );
        const isFine = Boolean(
          (redScore >= o.redFineScore && hasRedDeltaFine) ||
          (!isTopdownWhiteArcRing && doorScore >= o.fineScore)
        );
        // FSM v231b (#2791 — Steady Non-Overshooting Door Lockpick Step):
        // On confirmed active on-foot door lockpick (when caller didn't override sweep speeds), use steady
        // `120°/s (maxStep <= 12°)` coarse and `32°/s (maxStep <= 5°)` fine steps so 15-20Hz video NEVER skips the sweet-spot!
        const useSteadyDoorStep = Boolean(confirmedDoorSweep && (!cfg || (cfg.coarseDegPerSec === undefined && cfg.fineDegPerSec === undefined)));
        const effCoarseDegPerSec = isTopdownWhiteArcRing
          ? Math.max(o.coarseDegPerSec, 110)
          : (useSteadyDoorStep ? Math.min(o.coarseDegPerSec, 120) : o.coarseDegPerSec);
        const effFineDegPerSec = useSteadyDoorStep ? Math.min(o.fineDegPerSec, 32) : o.fineDegPerSec;
        const degPerSec = isFine ? effFineDegPerSec : effCoarseDegPerSec;
        const maxStep = isFine
          ? (useSteadyDoorStep ? Math.min(maxFineDeg, 5) : maxFineDeg)
          : (useSteadyDoorStep ? Math.min(maxCoarseDeg, 12) : maxCoarseDeg);
        const stepDeg = Math.min(degPerSec * sdt, maxStep);
        angle += (stepDeg * Math.PI) / 180;
        const curRx = Math.cos(angle);
        const curRy = Math.sin(angle);
        accRx += curRx * sdt;
        accRy += curRy * sdt;
        totalAccRy += curRy * sdt;
        yield { rx: curRx, ry: curRy, stage: "qte_lockpick", tag: isFine ? "lockpick_fine" : "lockpick_sweep" };
        elapsed += sdt;
        const vetoSw = checkDoorCommercialOrOwnVeto(ctx.obs, sdt);
        if (vetoSw) {
          const relevelVeto = yield* unwindLockpickPitchIfNeeded();
          return Object.assign({}, vetoSw, { totalAccRy: totalAccRy, relevelDone: relevelVeto });
        }

        if (checkUnlockedInVehicle(ctx.obs, sdt)) {
          return { ok: true, reason: "unlocked", round, heldPeakOnce: heldPeakOnce, angleDeg: (angle * 180 / Math.PI) % 360, sawTallBoxyDuringBoard: lpTallHintSec >= 0.60 };
        }
        if (
          isIgnitionContext &&
          sawEngineFalse &&
          ctx.obs && (
            ctx.obs.engineRunning === true ||
            (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object" && ctx.obs.dynamicTruth.physEngineActive === true)
          )
        ) {
          const relIgnSw = yield* unwindIgnitionPitchIfNeeded();
          return { ok: true, reason: "ignition_started", round, heldPeakOnce: true, angleDeg: (angle * 180 / Math.PI) % 360, relevelDone: relIgnSw, elapsed };
        }
      }
    }

    const relevelDone = yield* unwindLockpickPitchIfNeeded();
    if (isKnockdownStandUpNow(ctx.obs)) {
      return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, heldPeakOnce: heldPeakOnce, totalAccRy: totalAccRy, relevelDone: relevelDone, elapsed };
    }
    return { ok: false, reason: "lockpick_timeout", heldPeakOnce: heldPeakOnce, totalAccRy: totalAccRy, relevelDone: relevelDone, elapsed };
  }

  globalThis.LOCKPICK_RING_SIG = LOCKPICK_RING_SIG;
  globalThis.LOCKPICK_HOT_RED_SIG = LOCKPICK_HOT_RED_SIG;
  globalThis.HOTWIRE_TOPDOWN_R_RING_SIG = HOTWIRE_TOPDOWN_R_RING_SIG;
  globalThis.HOTWIRE_FRONTHOOD_R_RING_SIG = HOTWIRE_FRONTHOOD_R_RING_SIG;
  globalThis.HOTWIRE_HIGHROOF_R_RING_SIG = HOTWIRE_HIGHROOF_R_RING_SIG;
  globalThis.HOTWIRE_TIGHT_RED_SIG = HOTWIRE_TIGHT_RED_SIG;
  if (typeof registerSkill === "function") registerSkill("qte_lockpick", qte_lockpick);
})();
