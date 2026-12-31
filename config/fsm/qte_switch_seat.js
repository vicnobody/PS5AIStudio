// qte_switch_seat.js — 「換座位 ◁/▷ (dpad_left / dpad_right)」純 CPU 視覺偵測與換座技能 SF
// 實機擷取來源：2026-12-25 09:06 PS5 實機副駕駛座卡死畫面（POS score=0.8724 / NCC=0.9990 vs NEG 0.0005–0.0510）
// 搭配 GF K6 `switch_seat` 硬性動作遮罩：換座期間只允許 `dpad_left` / `dpad_right`，屏蔽全部搖桿與其他按鍵。

(function () {
  const SWITCH_SEAT_ROI = [0.87, 0.91, 0.99, 0.99];

  const SWITCH_SEAT_SIG = {
    id: "switch_seat_dpad_left_v1",
    version: 1,
    defaultRoi: SWITCH_SEAT_ROI,
    peakNorm: [0.9078, 0.9597],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.25,
    gateBase: 0.35,
    weakThreshold: 0.55,
    matchThreshold: 0.70,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: {
      patchNCC: 0.70,
      brightCore: 0.20,
      radialContrast: 0.10,
      chromaTint: 0.0,
    },
    chromaTint: {
      hotRedMinRG: 24,
      hotRedMinR: 135,
      hotRedMinLuma: 0.25,
      minRG: 9,
      refRatio: 0,
      minBG: -4,
      minLuma: 0.3,
      targetRatio: 0.2,
    },
    radialContrast: {
      refContrast: 0.3012,
      rOuterFracH: 0.08,
      targetContrast: 0.42,
      rCoreFracH: 0.02,
      outerWeight: 0.6,
      refOuterLuma: 0.1544,
      rMidFracH: 0.05,
      midWeight: 0.4,
      refInnerLuma: 0.4568,
      refMidLuma: 0.1572,
    },
    patchLuma: [
      -0.1723, -0.1265, 0.0607, 0.5687, 0.8105, 0.1645, -0.0701, 0.4922, 0.538, 0.6277, 0.6447, 0.6949,
      -0.1723, -0.1265, 0.0607, 0.5687, 0.8105, 0.1645, -0.0701, 0.4922, 0.538, 0.6277, 0.6447, 0.6949,
      -0.3181, -0.3074, -0.2221, -0.1039, 0.2409, 0.854, 0.1307, 0.4069, 0.5362, 0.5819, 0.6189, 0.6919,
      -0.3296, -0.3037, -0.2462, -0.2366, -0.3554, -0.3905, -0.3765, -0.4009, 0.2064, -0.1557, 0.5532, 0.6248,
      -0.4178, -0.41, -0.3842, -0.3554, -0.6603, -0.6835, -0.2443, -0.5266, -0.6702, -0.5994, -0.1275, 0.5787,
      -0.4891, -0.4891, -0.4633, -0.4297, -0.7525, 3.1131, 0.6688, 4.2091, 4.6666, 5.6792, 3.6846, -0.2564,
      -0.553, -0.5183, -0.5183, -0.5139, 0.2201, 2.2019, 1.0542, 2.0634, 1.9401, 0.4218, 1.2911, -0.6601,
      -0.5623, -0.57, -0.57, -0.5605, -0.5605, -0.5501, -0.4817, -0.4558, -0.4558, -0.4481, -0.4436, -0.413,
      -0.5804, -0.573, -0.573, -0.5804, -0.5804, -0.553, -0.512, -0.5016, -0.4787, -0.4787, -0.4665, -0.413,
      -0.5804, -0.573, -0.573, -0.5804, -0.5804, -0.553, -0.512, -0.5016, -0.4787, -0.4787, -0.4665, -0.413,
      -0.5804, -0.573, -0.573, -0.5804, -0.5804, -0.553, -0.512, -0.5016, -0.4787, -0.4787, -0.4665, -0.413,
      -0.5804, -0.573, -0.573, -0.5804, -0.5804, -0.553, -0.512, -0.5016, -0.4787, -0.4787, -0.4665, -0.413,
    ],
  };

  function getLiveParams(cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const ov =
      globalThis.__FSM_OVERRIDES__ &&
      globalThis.__FSM_OVERRIDES__.nodeParams &&
      globalThis.__FSM_OVERRIDES__.nodeParams.switch_seat;
    const p = ov && typeof ov === "object" ? ov : {};
    const num = function (v, fb) { return (typeof v === "number" && Number.isFinite(v)) ? v : fb; };
    return {
      matchScore: num(p.matchScore, num(c.matchScore, 0.62)),
      clearScore: num(p.clearScore, num(c.clearScore, 0.42)),
      pressSec: num(p.pressSec, num(c.pressSec, 0.12)),
      settleSec: num(p.settleSec, num(c.settleSec, 1.80)),
      maxMotion: num(p.maxMotion, num(c.maxMotion, 1.50)),
      maxAttempts: Math.max(1, Math.min(5, Math.round(num(p.maxAttempts, num(c.maxAttempts, 3))))),
    };
  }

  function matchSwitchSeatScore(ctx) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function") return 0.0;
    try {
      const sc = Number(ctx.cv.match(SWITCH_SEAT_ROI, SWITCH_SEAT_SIG));
      return Number.isFinite(sc) ? sc : 0.0;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      return 0.0;
    }
  }

  /**
   * Only probes CV template when truly stationary inside a vehicle:
   * obs.s1 === "in_vehicle" AND motion < 1.5 (never while moving or during crash-grace on_foot flicker).
   */
  function detectSwitchSeatPrompt(ctx, obs, minScore) {
    const s1 = obs ? String(obs.s1 || obs.s1State || "") : "";
    if (s1 !== "in_vehicle") return false;
    const params = getLiveParams(null);
    const motion = obs ? (Number(obs.motion) || 0) : 0;
    if (motion >= params.maxMotion) return false;
    const thresh = typeof minScore === "number" && Number.isFinite(minScore) ? minScore : params.matchScore;
    return matchSwitchSeatScore(ctx) >= thresh;
  }

  function* switch_seat(ctx, cfg) {
    const initParams = getLiveParams(cfg);
    const allowStaleOnFoot = Boolean(cfg && cfg.allowStaleOnFoot);
    let attempts = 0;

    while (attempts < initParams.maxAttempts) {
      const obs0 = ctx.obs || {};
      const s1 = String(obs0.s1 || obs0.s1State || "unknown");
      if (s1 === "menu" || (!allowStaleOnFoot && s1 !== "in_vehicle" && s1 !== "unknown")) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        return { ok: false, reason: "left_vehicle", attempts: attempts };
      }

      const params = getLiveParams(cfg);
      const scoreBefore = matchSwitchSeatScore(ctx);
      if (attempts > 0 && scoreBefore < params.clearScore) {
        // FSM v232h (#2933 E337 P0 #1A): Jason is guaranteed seated in the driver's seat after `3b` switch_seat!
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 12.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        return { ok: true, reason: "seat_switched", attempts: attempts, finalScore: scoreBefore };
      }
      if (attempts === 0 && !(cfg && cfg.skipInitialCheck) && scoreBefore < params.matchScore) {
        return { ok: false, reason: "prompt_not_visible", attempts: 0, finalScore: scoreBefore };
      }

      attempts += 1;
      // GTA VI requires a crisp short tap (~0.12s, NOT long hold);
      // alternate dpad_left -> dpad_right -> dpad_left to cover passenger-to-driver and RHD/backseat layouts.
      const btn = attempts === 2 ? "dpad_right" : "dpad_left";

      // Step 1: Crisp tap (GF K6 switch_seat masks all other inputs)
      let pressElapsed = 0;
      while (pressElapsed < params.pressSec) {
        const curObs = ctx.obs || {};
        const curS1 = String(curObs.s1 || curObs.s1State || "unknown");
        if (curS1 === "menu") {
          globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
          return { ok: false, reason: "left_vehicle", attempts: attempts };
        }
        const dt = Math.max(0.005, Math.min(0.1, Number(curObs.dt) || 1 / 60));
        pressElapsed += dt;
        const swPressAct = {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [btn],
          stage: "switch_seat",
          tag: "pos:switch_seat_press_" + btn,
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(swPressAct, "3b");
        }
        yield swPressAct;
      }

      // Step 2: Neutral wait for seat-shuffle animation to finish
      let settleElapsed = 0;
      let nonVehFrames = 0;
      while (settleElapsed < params.settleSec) {
        const curObs = ctx.obs || {};
        const curS1 = String(curObs.s1 || curObs.s1State || "unknown");
        if (curS1 === "menu") {
          globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
          return { ok: false, reason: "left_vehicle", attempts: attempts };
        }
        if (!allowStaleOnFoot && curS1 !== "in_vehicle" && curS1 !== "unknown") {
          nonVehFrames++;
          if (nonVehFrames >= 5) {
            globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
            globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
            return { ok: false, reason: "left_vehicle", attempts: attempts };
          }
        } else {
          nonVehFrames = 0;
        }
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "switch_seat",
          tag: "pos:switch_seat_wait",
        };
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallDt = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallDt >= 0.06 && wallDt <= 2.5)
          ? wallDt
          : Math.max(0.005, Math.min(0.1, Number((ctx.obs && ctx.obs.dt) || 1 / 60)));
        settleElapsed += dt;
      }

      const scoreAfter = matchSwitchSeatScore(ctx);
      if (scoreAfter < params.clearScore) {
        // FSM v232h (#2933 E337 P0 #1A): Jason is guaranteed seated in the driver's seat after `3b` switch_seat!
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 12.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        return { ok: true, reason: "seat_switched", attempts: attempts, finalScore: scoreAfter };
      }
    }

    globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
    globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
    return {
      ok: false,
      reason: "switch_seat_max_attempts",
      attempts: attempts,
      finalScore: matchSwitchSeatScore(ctx),
    };
  }

  globalThis.SWITCH_SEAT_ROI = SWITCH_SEAT_ROI;
  globalThis.SWITCH_SEAT_SIG = SWITCH_SEAT_SIG;
  globalThis.detectSwitchSeatPrompt = detectSwitchSeatPrompt;
  if (typeof registerSkill === "function") {
    registerSkill("switch_seat", switch_seat);
  }
})();
