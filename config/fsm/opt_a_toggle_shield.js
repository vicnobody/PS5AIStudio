// opt_a_toggle_shield.js — Toggleable Option A driving safety shield for Minimal Core v0.1
// Consumes exact 479ef60 sensory obs fields:
//   obs.upperHoodLCR = [uL, uC, uR], obs.rawFrameDiff, obs.actConf, obs.rawActConf,
//   obs.oodConf, obs.rawNeuralRiskProb, obs.motion, obs.mlAct

(function () {
  const DRIVING_TOGGLE_KEYS = [
    "crashCutBrake",
    "upperHoodShield",
    "phantomL2Filter",
    "oodCaution",
    "throttleFloor",
    "blockVehicleBailout",
    "bumperUnstuck",
  ];

  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function getLiveNodeParams(skillName) {
    const ov = globalThis.__FSM_OVERRIDES__;
    if (ov && typeof ov === "object" && ov.nodeParams && typeof ov.nodeParams === "object") {
      const p = ov.nodeParams[skillName];
      if (p && typeof p === "object") return p;
    }
    return null;
  }

  function liveNum(ov, key, fallback) {
    if (ov && ov[key] !== undefined && ov[key] !== null) {
      const n = Number(ov[key]);
      if (Number.isFinite(n)) return n;
    }
    return fallback;
  }

  function computeCorridorDriveAction(obs, uL, uC, uR, params, egoSpeed, hasEgoField, highSpeedCapFn) {
    const minBinClearance = clamp(params.minBinClearance, 0.0, 0.95);
    const wRoad = Math.max(0.0, params.wRoad);
    const wNav = Math.max(0.0, params.wNav);
    const wCenter = Math.max(0.0, params.wCenter);
    const wRoadNoNav = Math.max(0.0, params.wRoadNoNav);
    const wCenterNoNav = Math.max(0.0, params.wCenterNoNav);
    const corridorCruiseR2 = clamp(params.corridorCruiseR2, 0.15, 1.0);
    const corridorSteerGain = clamp(params.corridorSteerGain, 0.1, 2.0);
    const maxSteer = clamp(params.maxSteer, 0.2, 1.0);
    const hoodNearThresh = clamp(params.hoodNearThresh, 0.15, 0.95);
    const egoHighSpeedThresh = clamp(params.egoHighSpeedThresh, 0.05, 1.0);

    // 1. Navigation target x_nav
    const minimapConf = Number(obs.minimapGpsConf) || 0.0;
    let xNav = null;
    if (minimapConf >= 0.35 && obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer))) {
      xNav = clamp(Number(obs.minimapNavSteer), -1.0, 1.0);
    } else if (Boolean(obs.gpsDetected) && obs.navSteerAux !== undefined && obs.navSteerAux !== null && Number.isFinite(Number(obs.navSteerAux))) {
      xNav = clamp(Number(obs.navSteerAux), -1.0, 1.0);
    }

    // 2. Depth 9 bins (graceful fallback from upperHoodLCR [uL, uC, uR])
    const D = new Array(9);
    const hasDepth9 = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9;
    for (let i = 0; i < 9; i++) {
      if (hasDepth9 && Number.isFinite(Number(obs.corridorDepth9[i]))) {
        D[i] = clamp(Number(obs.corridorDepth9[i]), 0.0, 1.0);
      } else {
        const xi = CORRIDOR_X[i];
        if (xi <= 0.0) {
          const t = (xi + 0.88) / 0.88;
          D[i] = clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0);
        } else {
          const t = xi / 0.88;
          D[i] = clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
        }
      }
    }

    // 3. Road segmentation 9 bins (graceful fallback from roadCenterX + roadFrac)
    const R = new Array(9);
    const hasRoad9 = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    const roadCx = Number.isFinite(Number(obs.roadCenterX)) ? clamp(Number(obs.roadCenterX), -1.0, 1.0) : 0.0;
    const roadFracVal = Number(obs.roadFrac);
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0)
      ? clamp(roadFracVal * 2.0, 0.35, 1.0)
      : 0.65;
    for (let i = 0; i < 9; i++) {
      if (hasRoad9 && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else {
        const dx = CORRIDOR_X[i] - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      }
    }

    // 4. Score all 9 bins with hard depth safety gate D(i) < minBinClearance => D_eff(i) = 0
    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    let maxRawDepthIdx = 4;
    let maxRawDepth = -1.0;

    for (let i = 0; i < 9; i++) {
      if (D[i] > maxRawDepth) {
        maxRawDepth = D[i];
        maxRawDepthIdx = i;
      }
      const dEff = D[i] < minBinClearance ? 0.0 : D[i];
      const xi = CORRIDOR_X[i];
      let sc = 0.0;
      if (dEff > 0.0) {
        if (xNav !== null) {
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi));
          const dn = xi - xNav;
          const ni = Math.exp(-(dn * dn) / (2.0 * 0.35 * 0.35));
          sc = dEff * (wRoad * R[i] + wNav * ni + wCenter * ci);
        } else {
          const xCenter = 0.08;
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi - xCenter));
          sc = dEff * (wRoadNoNav * R[i] + wCenterNoNav * ci);
        }
      }
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }

    // Smooth neighbor-weighted interpolation around bestIdx (strictly excluding 0-score obstacle bins)
    let xStar;
    if (bestScore > 0.0) {
      let wSum = scores[bestIdx];
      let xSum = CORRIDOR_X[bestIdx] * scores[bestIdx];
      if (bestIdx > 0 && scores[bestIdx - 1] > 0.0) {
        const wL = scores[bestIdx - 1] * 0.5;
        wSum += wL;
        xSum += CORRIDOR_X[bestIdx - 1] * wL;
      }
      if (bestIdx < 8 && scores[bestIdx + 1] > 0.0) {
        const wR = scores[bestIdx + 1] * 0.5;
        wSum += wR;
        xSum += CORRIDOR_X[bestIdx + 1] * wR;
      }
      xStar = wSum > 1e-6 ? (xSum / wSum) : CORRIDOR_X[bestIdx];
    } else {
      bestIdx = maxRawDepthIdx;
      xStar = CORRIDOR_X[bestIdx];
    }

    let lx = clamp(xStar * corridorSteerGain, -maxSteer, maxSteer);
    if (hasEgoField && egoSpeed > egoHighSpeedThresh) {
      const cap = highSpeedCapFn(egoSpeed, egoHighSpeedThresh);
      lx = clamp(lx, -cap, cap);
    }

    const dChosen = D[bestIdx];
    let depthSpeedFactor = 1.0;
    if (bestScore <= 0.0) {
      depthSpeedFactor = 0.30;
    } else if (dChosen < hoodNearThresh) {
      depthSpeedFactor = clamp(0.45 + 0.55 * (dChosen / Math.max(hoodNearThresh, 0.1)), 0.35, 1.0);
    }
    const turnFactor = 1.0 - 0.15 * Math.min(Math.abs(xStar), 1.0);
    const r2 = clamp(corridorCruiseR2 * depthSpeedFactor * turnFactor, 0.20, 1.0);

    return {
      lx: lx,
      ly: 0,
      rx: 0,
      ry: 0,
      r2: r2,
      l2: 0,
      buttons: [],
      stage: "driving",
    };
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return dt > 0 ? dt : 1 / 60;
  }

  function getToggles(cfg) {
    if (typeof globalThis.resolveToggles === "function") {
      return globalThis.resolveToggles(cfg);
    }
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const off = !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
    const t = c.toggles && typeof c.toggles === "object" ? c.toggles : {};
    const out = {};
    for (let i = 0; i < DRIVING_TOGGLE_KEYS.length; i++) {
      const k = DRIVING_TOGGLE_KEYS[i];
      out[k] = off ? false : (t[k] !== undefined ? Boolean(t[k]) : true);
    }
    return out;
  }

  function anyDrivingToggleOn(toggles) {
    if (typeof globalThis.hasAnyToggleEnabled === "function") {
      return globalThis.hasAnyToggleEnabled(toggles, DRIVING_TOGGLE_KEYS);
    }
    for (let i = 0; i < DRIVING_TOGGLE_KEYS.length; i++) {
      if (toggles[DRIVING_TOGGLE_KEYS[i]] === true) return true;
    }
    return false;
  }

  function makeTag(base, toggles, intervened) {
    if (typeof globalThis.tagWithSampleMode === "function") {
      return globalThis.tagWithSampleMode(base, toggles, intervened);
    }
    if (intervened) return "pos:" + base;
    if (base === "neural_passthrough") {
      return anyDrivingToggleOn(toggles) ? "neural_passthrough" : "neg:neural_passthrough";
    }
    return "neg:" + base;
  }

  function copyMlAct(mlAct, overrides) {
    if (typeof globalThis.cloneMlAct === "function") {
      return globalThis.cloneMlAct(mlAct, overrides);
    }
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    return Object.assign({
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: ml.tag ? String(ml.tag) : "neural_passthrough",
    }, overrides || {});
  }

  function* opt_a_toggle_shield(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const allDrivingOff = !anyDrivingToggleOn(toggles);
    const durationSec = Math.max(Number(c.durationSec) || 28.0, 0.1);
    const exitOnStateChange = Boolean(c.exitOnStateChange);
    const exitOnFootFrames = Math.max(0, Math.floor(Number(c.exitOnFootFrames) || 0));
    const exitOnK3 = Boolean(c.exitOnK3);
    const bumperStuckMotionThresh = c.bumperStuckMotionThresh !== undefined ? Number(c.bumperStuckMotionThresh) : 3.0;
    const bumperStuckBlockedSec = c.bumperStuckBlockedSec !== undefined ? Number(c.bumperStuckBlockedSec) : 1.8;
    const bumperStuckSec = c.bumperStuckSec !== undefined ? Number(c.bumperStuckSec) : 2.5;
    const bumperUnstuckSec = c.bumperUnstuckSec !== undefined ? Number(c.bumperUnstuckSec) : 1.6;
    const bumperUnstuckCooldownSec = c.bumperUnstuckCooldownSec !== undefined ? Number(c.bumperUnstuckCooldownSec) : 1.2;

    // V3.3 egoSpeed config (100% V3.0/V3.1 fallback compatible when egoSpeed === 0 or undefined)
    const nestedToggles = c.toggles && typeof c.toggles === "object" ? c.toggles : {};
    const highSpeedSteerClampOn = allDrivingOff
      ? false
      : (nestedToggles.highSpeedSteerClamp !== undefined
        ? Boolean(nestedToggles.highSpeedSteerClamp)
        : (c.highSpeedSteerClamp !== undefined ? Boolean(c.highSpeedSteerClamp) : true));
    const highSpeedSteerThresh = c.highSpeedSteerThresh !== undefined ? Number(c.highSpeedSteerThresh) : 0.35;
    const highSpeedSteerTightenAt = c.highSpeedSteerTightenAt !== undefined ? Number(c.highSpeedSteerTightenAt) : 0.65;
    const highSpeedMaxLx = c.highSpeedMaxLx !== undefined ? Number(c.highSpeedMaxLx) : 0.45;
    const highSpeedMinLx = c.highSpeedMinLx !== undefined ? Number(c.highSpeedMinLx) : 0.30;
    const egoStuckRecoveryOn = allDrivingOff
      ? false
      : (nestedToggles.egoStuckRecovery !== undefined
        ? Boolean(nestedToggles.egoStuckRecovery)
        : (c.egoStuckRecovery !== undefined ? Boolean(c.egoStuckRecovery) : Boolean(toggles.bumperUnstuck)));
    const egoStuckSpeedThresh = c.egoStuckSpeedThresh !== undefined ? Number(c.egoStuckSpeedThresh) : 0.05;
    const egoStuckSpeedMax = c.egoStuckSpeedMax !== undefined ? Number(c.egoStuckSpeedMax) : 0.24;
    const egoStuckMotionMax = c.egoStuckMotionMax !== undefined ? Number(c.egoStuckMotionMax) : 1.8;
    const egoStuckR2Thresh = c.egoStuckR2Thresh !== undefined ? Number(c.egoStuckR2Thresh) : 0.5;
    const egoStuckSec = c.egoStuckSec !== undefined ? Number(c.egoStuckSec) : 2.0;
    const egoUnstuckSec = c.egoUnstuckSec !== undefined ? Number(c.egoUnstuckSec) : 1.6;
    const egoUnstuckCooldownCfg = c.egoUnstuckCooldownSec !== undefined ? Number(c.egoUnstuckCooldownSec) : 1.2;

    // 3-in-1 Corridor Driving SF defaults (live-overridable via globalThis.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield)
    const baseTakeoverActConf = c.takeoverActConf !== undefined ? Number(c.takeoverActConf) : 0.80;
    const baseTakeoverOodConf = c.takeoverOodConf !== undefined ? Number(c.takeoverOodConf) : 0.78;
    const baseWRoad = c.wRoad !== undefined ? Number(c.wRoad) : 0.40;
    const baseWNav = c.wNav !== undefined ? Number(c.wNav) : 0.40;
    const baseWCenter = c.wCenter !== undefined ? Number(c.wCenter) : 0.20;
    const baseWRoadNoNav = c.wRoadNoNav !== undefined ? Number(c.wRoadNoNav) : 0.60;
    const baseWCenterNoNav = c.wCenterNoNav !== undefined ? Number(c.wCenterNoNav) : 0.40;
    const baseCorridorCruiseR2 = c.corridorCruiseR2 !== undefined ? Number(c.corridorCruiseR2) : 0.65;
    const baseCorridorSteerGain = c.corridorSteerGain !== undefined ? Number(c.corridorSteerGain) : 0.85;
    const baseMaxSteer = c.maxSteer !== undefined ? Number(c.maxSteer) : 0.85;
    const baseMinBinClearance = c.minBinClearance !== undefined ? Number(c.minBinClearance) : 0.35;
    const baseHoodNearThresh = c.hoodNearThresh !== undefined ? Number(c.hoodNearThresh) : 0.56;
    const baseEgoHighSpeedThresh = c.egoHighSpeedThresh !== undefined ? Number(c.egoHighSpeedThresh) : highSpeedSteerThresh;

    function computeHighSpeedLxCap(spd, thresh) {
      const th = thresh !== undefined ? thresh : highSpeedSteerThresh;
      const span = Math.max(0.05, highSpeedSteerTightenAt - th);
      const t = clamp((spd - th) / span, 0.0, 1.0);
      return highSpeedMaxLx - t * (highSpeedMaxLx - highSpeedMinLx);
    }

    let elapsed = 0;
    let sawK3 = false;
    let interventions = 0;
    let nonVehicleStreak = 0;
    let everInVehicle = false;
    let stuckThrottleSec = 0;
    let unstuckLeftSec = 0;
    let unstuckCooldownSec = 0;
    let unstuckSteer = -0.75;
    let unstuckCount = 0;
    let everPositiveEgoSpeed = false;
    let egoStuckTimer = 0;
    let egoUnstuckLeftSec = 0;
    let egoUnstuckCooldownSec = 0;
    let egoUnstuckSteer = 0.45;
    let switchSeatProbeCooldownSec = 0;

    while (elapsed < durationSec) {
      const obs = ctx.obs || {};
      const dt = safeDt(obs);
      const liveOv = getLiveNodeParams("opt_a_toggle_shield");
      const liveTakeoverActConf = liveNum(liveOv, "takeoverActConf", baseTakeoverActConf);
      const liveTakeoverOodConf = liveNum(liveOv, "takeoverOodConf", baseTakeoverOodConf);
      const liveEgoHighSpeedThresh = liveNum(liveOv, "egoHighSpeedThresh", baseEgoHighSpeedThresh);
      const liveCorridorParams = {
        wRoad: liveNum(liveOv, "wRoad", baseWRoad),
        wNav: liveNum(liveOv, "wNav", baseWNav),
        wCenter: liveNum(liveOv, "wCenter", baseWCenter),
        wRoadNoNav: liveNum(liveOv, "wRoadNoNav", baseWRoadNoNav),
        wCenterNoNav: liveNum(liveOv, "wCenterNoNav", baseWCenterNoNav),
        corridorCruiseR2: liveNum(liveOv, "corridorCruiseR2", baseCorridorCruiseR2),
        corridorSteerGain: liveNum(liveOv, "corridorSteerGain", baseCorridorSteerGain),
        maxSteer: liveNum(liveOv, "maxSteer", baseMaxSteer),
        minBinClearance: liveNum(liveOv, "minBinClearance", baseMinBinClearance),
        hoodNearThresh: liveNum(liveOv, "hoodNearThresh", baseHoodNearThresh),
        egoHighSpeedThresh: liveEgoHighSpeedThresh,
      };

      if (ctx.flags && ctx.flags.k3NeedsHotwire) {
        sawK3 = true;
        if (exitOnK3) {
          return {
            ok: true,
            reason: "k3_needs_hotwire",
            needsHotwire: true,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      if (obs.s1 === "in_vehicle") {
        everInVehicle = true;
        nonVehicleStreak = 0;
      } else {
        nonVehicleStreak++;
      }

      if (exitOnStateChange) {
        if (obs.s1 === "in_vehicle") {
          // stay in driving slice
        } else if (obs.s1 === "menu") {
          // Always exit IMMEDIATELY on menu so Stage 4 sell_car_menu triggers on frame 1
          return {
            ok: true,
            reason: "state_changed:menu",
            s1: obs.s1,
            needsHotwire: sawK3,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if (exitOnFootFrames <= 0 || nonVehicleStreak >= exitOnFootFrames) {
          return {
            ok: true,
            reason: "state_changed:" + String(obs.s1 || "unknown"),
            s1: obs.s1,
            needsHotwire: sawK3,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      // All driving toggles OFF -> clean verbatim neural passthrough with neg:neural_passthrough
      if (allDrivingOff) {
        yield copyMlAct(obs.mlAct, { tag: "neg:neural_passthrough", allowUnmaskedNegSample: true });
        elapsed += dt;
        continue;
      }

      const hood = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3
        ? obs.upperHoodLCR
        : [0.85, 0.85, 0.85];
      const uL = Number(hood[0]);
      const uC = Number(hood[1]);
      const uR = Number(hood[2]);
      const rawDiff = Number(obs.rawFrameDiff) || 0;
      const riskProb = Number(obs.rawNeuralRiskProb) || 0;
      const motion = Number(obs.motion) || 0;
      const oodConf = obs.oodConf === undefined ? 1.0 : Number(obs.oodConf);
      const actConf = obs.actConf === undefined ? 1.0 : Number(obs.actConf);
      const hasEgoField = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
      const egoSpeed = hasEgoField ? Number(obs.egoSpeed) : 0.0;
      const isV33Model = String(obs.modelVersion || "").indexOf("V3.3") >= 0;
      if (hasEgoField && egoSpeed > 0.0) {
        everPositiveEgoSpeed = true;
      }
      const isV33Active = hasEgoField && (isV33Model || everPositiveEgoSpeed);

      const act = copyMlAct(obs.mlAct);
      const rawR2 = act.r2;
      const rawL2 = act.l2;
      const lrDiff = uR - uL;
      const steerOpen = Math.abs(lrDiff) >= 0.04
        ? clamp(lrDiff * 1.8, -0.85, 0.85)
        : clamp(Number(act.lx) || (uR >= uL ? 0.45 : -0.45), -0.85, 0.85);
      let activeTag = null;
      let shadowTag = null;
      let emergencyShieldActive = false;

      // Rule A: crashCutBrake
      const crashCutCond = rawDiff > 35.0;
      if (crashCutCond) {
        if (toggles.crashCutBrake) {
          act.l2 = 0.88;
          act.r2 = 0;
          act.lx = uR > uL ? 0.65 : -0.65;
          activeTag = makeTag("crash_cut_brake", toggles, true);
          emergencyShieldActive = true;
        } else if (!shadowTag) {
          shadowTag = makeTag("crash_cut_brake", toggles, false);
        }
      }

      // Rule B: upperHoodShield (only if Rule A did not already hard-brake)
      if (!activeTag) {
        const upperHoodCond =
          uC < 0.16 ||
          (uC < 0.26 && riskProb >= 0.55) ||
          (Math.min(uL, uR) < 0.16 && uC < 0.30);

        if (upperHoodCond) {
          const isMoving = motion >= 2.2;
          const base = isMoving ? "upper_hood_brake" : "upper_hood_pullout";
          if (toggles.upperHoodShield) {
            if (isMoving) {
              act.l2 = 0.84;
              act.r2 = 0;
              act.lx = uL < uR ? 0.72 : -0.72;
            } else {
              act.r2 = 0.38;
              act.l2 = 0;
              act.lx = uL < uR ? 0.65 : -0.65;
            }
            activeTag = makeTag(base, toggles, true);
            emergencyShieldActive = true;
          } else if (!shadowTag) {
            shadowTag = makeTag(base, toggles, false);
          }
        }
      }

      // Trial #25/#26 fix: preserve driving context across transient S1 on_foot flicker (e.g. tall vans/trees)
      // or explicit cfg.assumeInVehicle (for closed-loop-drive when confirmed seated), keeping throttleFloor,
      // bumperUnstuck, and blockVehicleBailout alive instead of stalling or leaking bailout triangle!
      const flickerDebounceCap = exitOnFootFrames > 0 ? exitOnFootFrames : 30;
      const inDrivingContext =
        (Boolean(c.assumeInVehicle) && obs.s1 !== "menu") ||
        obs.s1 === "in_vehicle" ||
        (everInVehicle && obs.s1 !== "menu" && nonVehicleStreak < flickerDebounceCap);

      // Strict △ door prompt lock on foot: when obs.qteCls === 1 outside driving, lock straight to door_prompt_triangle
      if (!inDrivingContext && (obs.s1 === "on_foot" || obs.s1 === "unknown") && Number(obs.qteCls) === 1) {
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: ["triangle"],
          stage: "door_prompt_triangle",
          tag: makeTag("door_prompt_triangle", toggles, true),
        };
        elapsed += dt;
        continue;
      }

      // Active V3.3 egoSpeed unstuck reverse maneuver (1.6s reverse+steer, 1.2s cooldown)
      if (switchSeatProbeCooldownSec > 0) {
        switchSeatProbeCooldownSec = Math.max(0, switchSeatProbeCooldownSec - dt);
      }
      if (
        inDrivingContext &&
        motion < 2.2 &&
        switchSeatProbeCooldownSec <= 0 &&
        typeof detectSwitchSeatPrompt === "function"
      ) {
        switchSeatProbeCooldownSec = 0.45;
        if (detectSwitchSeatPrompt(ctx, obs)) {
          yield* ctx.call("switch_seat", { skipInitialCheck: true });
          egoStuckTimer = 0;
          egoUnstuckLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          switchSeatProbeCooldownSec = 1.5;
          elapsed += dt;
          continue;
        }
      }

      if (egoUnstuckCooldownSec > 0) {
        egoUnstuckCooldownSec = Math.max(0, egoUnstuckCooldownSec - dt);
      }
      if (egoUnstuckLeftSec > 0) {
        if (!inDrivingContext) {
          egoUnstuckLeftSec = 0;
          egoStuckTimer = 0;
        } else if (!activeTag) {
          act.l2 = 0.85;
          act.r2 = 0;
          act.lx = egoUnstuckSteer;
          activeTag = makeTag("ego_stuck_rev", toggles, true);
          emergencyShieldActive = true;
          egoUnstuckLeftSec -= dt;
          if (egoUnstuckLeftSec <= 0) {
            egoUnstuckLeftSec = 0;
            egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
            stuckThrottleSec = 0;
          }
        }
      }

      // Active bumper-unstuck reverse maneuver (Trial #24b/#25 fix: reverse+steer out of pinned bumper burnout)
      if (unstuckCooldownSec > 0) {
        unstuckCooldownSec = Math.max(0, unstuckCooldownSec - dt);
      }
      if (unstuckLeftSec > 0) {
        if (!inDrivingContext) {
          unstuckLeftSec = 0;
          stuckThrottleSec = 0;
        } else if (!activeTag) {
          act.l2 = 0.85;
          act.r2 = 0;
          act.lx = unstuckSteer;
          activeTag = makeTag("bumper_unstuck", toggles, true);
          emergencyShieldActive = true;
          unstuckLeftSec -= dt;
          if (unstuckLeftSec <= 0) {
            unstuckLeftSec = 0;
            unstuckCooldownSec = bumperUnstuckCooldownSec;
          }
        }
      }

      // Rules C, D / 3-in-1 Corridor SF, E, V3.3 egoStuck, G (normal cruise / filter / corridor takeover when emergency A/B or unstuck did not take over)
      if (!activeTag) {
        let oodIntervened = false;
        const forceCorridorSF = Boolean(ctx.flags && ctx.flags.forceCorridorSF);
        const fullCorridorSF = liveTakeoverActConf >= 1.01;
        const corridorTakeoverDisabled = liveTakeoverActConf <= 0.0 && liveTakeoverOodConf <= 0.0;
        const hasCorridorInputs =
          Array.isArray(obs.corridorDepth9) ||
          Array.isArray(obs.corridorRoad9) ||
          obs.roadCenterX !== undefined ||
          obs.roadFrac !== undefined ||
          obs.navSteerAux !== undefined ||
          obs.minimapNavSteer !== undefined ||
          obs.minimapGpsConf !== undefined ||
          obs.gpsDetected !== undefined;
        const hasExplicitTakeoverCfg =
          forceCorridorSF ||
          c.takeoverActConf !== undefined ||
          c.takeoverOodConf !== undefined ||
          (liveOv !== null && Object.keys(liveOv).length > 0);
        const k3EngineOff = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);

        const lowConfCorridorCond =
          !corridorTakeoverDisabled &&
          (hasCorridorInputs || hasExplicitTakeoverCfg) &&
          (actConf < liveTakeoverActConf || oodConf < liveTakeoverOodConf);

        let corridorTookOver = false;
        if (inDrivingContext && !k3EngineOff && (forceCorridorSF || fullCorridorSF)) {
          const cAct = computeCorridorDriveAction(
            obs, uL, uC, uR, liveCorridorParams, egoSpeed, hasEgoField, computeHighSpeedLxCap
          );
          act.lx = cAct.lx;
          act.r2 = cAct.r2;
          act.l2 = 0;
          act.rx = 0;
          act.ry = 0;
          act.ly = 0;
          act.buttons = [];
          activeTag = makeTag("corridor_sf_drive", toggles, true);
          corridorTookOver = true;
        } else if (inDrivingContext && !k3EngineOff && lowConfCorridorCond) {
          if (toggles.oodCaution) {
            const cAct = computeCorridorDriveAction(
              obs, uL, uC, uR, liveCorridorParams, egoSpeed, hasEgoField, computeHighSpeedLxCap
            );
            act.lx = cAct.lx;
            act.r2 = cAct.r2;
            act.l2 = 0;
            act.rx = 0;
            act.ry = 0;
            act.ly = 0;
            act.buttons = [];
            activeTag = makeTag("corridor_sf_drive", toggles, true);
            corridorTookOver = true;
          } else if (!shadowTag) {
            shadowTag = makeTag("corridor_sf_drive", toggles, false);
          }
        }

        if (!corridorTookOver) {
          // Rule C: phantomL2Filter
          const phantomL2Cond =
            uC >= 0.45 &&
            uL >= 0.32 &&
            uR >= 0.32 &&
            rawDiff <= 15.0 &&
            rawL2 >= 0.35;
          if (phantomL2Cond) {
            if (toggles.phantomL2Filter) {
              act.l2 = 0;
              act.r2 = Math.max(rawR2, 0.42);
              activeTag = makeTag("drop_phantom_l2", toggles, true);
            } else if (!shadowTag) {
              shadowTag = makeTag("drop_phantom_l2", toggles, false);
            }
          }

          // Rule D (legacy fallback only when corridor sensors & overrides are absent and takeover not explicitly disabled)
          if (!(hasCorridorInputs || hasExplicitTakeoverCfg) && !corridorTakeoverDisabled) {
            const oodCond = oodConf < 0.55 || (actConf < 0.45 && oodConf < 0.72);
            if (oodCond) {
              if (toggles.oodCaution) {
                act.r2 = act.r2 * 0.65;
                oodIntervened = true;
                if (!activeTag) {
                  activeTag = makeTag("ood_caution", toggles, true);
                }
              } else if (!shadowTag) {
                shadowTag = makeTag("ood_caution", toggles, false);
              }
            }
          }

          // Rule E: throttleFloor (in driving context on clear road, skip if OOD caution intentionally slowed down)
          const throttleFloorCond =
            inDrivingContext &&
            uC >= 0.40 &&
            act.r2 < 0.32 &&
            act.l2 < 0.1;
          if (throttleFloorCond && !oodIntervened) {
            if (toggles.throttleFloor) {
              act.r2 = 0.36;
              if (!activeTag) {
                activeTag = makeTag("cruise_floor", toggles, true);
              }
            } else if (!shadowTag) {
              shadowTag = makeTag("cruise_floor", toggles, false);
            }
          }
        }

        // Rule G0 (V3.3): precise egoSpeed stuck recovery
        // #249 calibrated for V3.3 stationary egoSpeed floor (~0.14-0.21):
        // triggers on R2 > 0.5 && (egoSpeed < 0.05 || (egoSpeed < 0.24 && motion < 1.8)) for >= 2.0s
        const isEgoSpeedStalled =
          egoSpeed < egoStuckSpeedThresh ||
          (egoSpeed < egoStuckSpeedMax && motion < egoStuckMotionMax);
        const egoStuckCond =
          inDrivingContext &&
          isV33Active &&
          egoUnstuckCooldownSec <= 0 &&
          rawL2 < 0.2 &&
          (rawR2 > egoStuckR2Thresh || act.r2 > egoStuckR2Thresh) &&
          isEgoSpeedStalled &&
          !(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
        if (egoStuckCond) {
          egoStuckTimer += dt;
          if (egoStuckTimer >= egoStuckSec) {
            if (egoStuckRecoveryOn) {
              egoUnstuckSteer = steerOpen;
              egoUnstuckLeftSec = Math.max(0, egoUnstuckSec - dt);
              if (egoUnstuckLeftSec <= 0) {
                egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
              }
              egoStuckTimer = 0;
              stuckThrottleSec = 0;
              act.l2 = 0.85;
              act.r2 = 0;
              act.lx = egoUnstuckSteer;
              activeTag = makeTag("ego_stuck_rev", toggles, true);
              emergencyShieldActive = true;
            } else if (!shadowTag) {
              shadowTag = makeTag("ego_stuck_rev", toggles, false);
            }
          }
        } else {
          egoStuckTimer = 0;
        }

        // Rule G: bumperUnstuck (Trial #24b/#25 fix — fallback when V3.3 egoStuckCond is not tracking stuck)
        const pinnedThrottle =
          !egoStuckCond &&
          inDrivingContext &&
          unstuckCooldownSec <= 0 &&
          egoUnstuckCooldownSec <= 0 &&
          rawL2 < 0.2 &&
          (rawR2 > 0.2 || act.r2 > 0.2) &&
          (Boolean(obs.engineRunning) || motion >= 0.20) &&
          motion < bumperStuckMotionThresh;
        if (pinnedThrottle) {
          stuckThrottleSec += dt;
          const needStuckSec = uC < 0.45 ? bumperStuckBlockedSec : bumperStuckSec;
          if (stuckThrottleSec >= needStuckSec) {
            if (toggles.bumperUnstuck) {
              if (Math.abs(uL - uR) >= 0.05) {
                unstuckSteer = uL < uR ? -0.75 : 0.75;
              } else {
                unstuckSteer = (unstuckCount % 2 === 0) ? -0.75 : 0.75;
              }
              unstuckCount++;
              unstuckLeftSec = Math.max(0, bumperUnstuckSec - dt);
              stuckThrottleSec = 0;
              act.l2 = 0.85;
              act.r2 = 0;
              act.lx = unstuckSteer;
              activeTag = makeTag("bumper_unstuck", toggles, true);
              emergencyShieldActive = true;
            } else if (!shadowTag) {
              shadowTag = makeTag("bumper_unstuck", toggles, false);
            }
          }
        } else if (motion >= bumperStuckMotionThresh || !inDrivingContext || rawL2 >= 0.2) {
          stuckThrottleSec = 0;
        }
      } else {
        egoStuckTimer = 0;
        if (motion >= bumperStuckMotionThresh || !inDrivingContext) {
          stuckThrottleSec = 0;
        }
      }

      // Rule H (V3.3): high-speed steering clamp (egoSpeed > liveEgoHighSpeedThresh and NOT in emergency shield braking/unstuck)
      if (!emergencyShieldActive && inDrivingContext && hasEgoField && egoSpeed > liveEgoHighSpeedThresh) {
        const lxCap = computeHighSpeedLxCap(egoSpeed, liveEgoHighSpeedThresh);
        if (Math.abs(act.lx) > lxCap) {
          if (highSpeedSteerClampOn) {
            act.lx = clamp(act.lx, -lxCap, lxCap);
            if (!activeTag) {
              activeTag = makeTag("highspeed_steer", toggles, true);
            }
          } else if (!shadowTag) {
            shadowTag = makeTag("highspeed_steer", toggles, false);
          }
        }
      }

      // Rule F: blockVehicleBailout (Trial #24b/#25 fix — strip "triangle" mid-drive so V3 never ejects Jason
      // out of a running vehicle, even when another rule like cruise_floor or ood_caution fires on the same frame!)
      // Strict driving action space lock: zero rx, ry, ly and strip ALL buttons in driving mode (unless explicit negative ablation).
      let allowUnmaskedBailoutAblation = false;
      if (inDrivingContext) {
        act.stage = "driving";
        act.rx = 0;
        act.ry = 0;
        act.ly = 0;
        const hasTri = Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0;
        if (hasTri) {
          if (toggles.blockVehicleBailout) {
            if (!activeTag) {
              activeTag = makeTag("block_bailout", toggles, true);
            }
            act.buttons = [];
          } else {
            allowUnmaskedBailoutAblation = true;
            if (!shadowTag) {
              shadowTag = makeTag("block_bailout", toggles, false);
            }
          }
        } else if (toggles.blockVehicleBailout) {
          act.buttons = [];
        }
      } else {
        act.stage = obs.s1 === "menu" ? "sell_car_menu" : "on_foot";
      }

      if (allowUnmaskedBailoutAblation) {
        act.allowUnmaskedNegSample = true;
      }

      if (activeTag) {
        interventions++;
        act.tag = activeTag;
      } else if (shadowTag) {
        act.tag = shadowTag;
      } else {
        act.tag = makeTag("neural_passthrough", toggles, false);
      }

      yield act;
      elapsed += dt;
    }

    return {
      ok: true,
      reason: "slice_complete",
      needsHotwire: sawK3 || Boolean(ctx.flags && ctx.flags.k3NeedsHotwire),
      interventions: interventions,
      elapsed: elapsed,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_toggle_shield", opt_a_toggle_shield);
  }
})();
