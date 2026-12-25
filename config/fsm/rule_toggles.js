// rule_toggles.js — Central toggle, Positive/Negative sample tagging & shared Driving Core for Minimal Core v0.1
// Compatible with macOS JavaScriptCore & V3MinimalFSMHost.swift

(function () {
  const RULE_TOGGLE_DEFAULTS = {
    upperHoodShield: true,
    crashCutBrake: true,
    phantomL2Filter: true,
    oodCaution: true,
    throttleFloor: true,
    blockVehicleBailout: true,
    bumperUnstuck: true,
    doorLockpickQTE: true,
    breakWindowFallback: true,
    hotwireK3: true,
    sellCarMenu: true,
  };

  const RULE_KEYS = Object.keys(RULE_TOGGLE_DEFAULTS);

  function isGlobalShadowMode(cfg) {
    if (!cfg || typeof cfg !== "object") return false;
    return (
      cfg.allOff === true ||
      cfg.dryRun === true ||
      cfg.mode === "shadow" ||
      cfg.mode === "off"
    );
  }

  /**
   * Resolves all rule toggle booleans from cfg (supports cfg.toggles, top-level flags,
   * and global shadow/off switches: allOff, dryRun, mode: "shadow" | "off").
   */
  function resolveToggles(cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const forceOff = isGlobalShadowMode(c);
    const nested = c.toggles && typeof c.toggles === "object" ? c.toggles : null;
    const out = {};

    for (let i = 0; i < RULE_KEYS.length; i++) {
      const k = RULE_KEYS[i];
      if (forceOff) {
        out[k] = false;
      } else if (nested && nested[k] !== undefined) {
        out[k] = Boolean(nested[k]);
      } else if (c[k] !== undefined) {
        out[k] = Boolean(c[k]);
      } else if (k === "blockVehicleBailout" && nested && nested.blockExitTriangle !== undefined) {
        out[k] = Boolean(nested.blockExitTriangle);
      } else if (k === "blockVehicleBailout" && c.blockExitTriangle !== undefined) {
        out[k] = Boolean(c.blockExitTriangle);
      } else {
        out[k] = RULE_TOGGLE_DEFAULTS[k];
      }
    }
    return out;
  }

  function hasAnyToggleEnabled(toggles, keys) {
    if (!toggles || typeof toggles !== "object") return false;
    const list = Array.isArray(keys) && keys.length > 0 ? keys : RULE_KEYS;
    for (let i = 0; i < list.length; i++) {
      if (toggles[list[i]] === true) return true;
    }
    return false;
  }

  /**
   * Formats action tags cleanly for Positive (rule-active intervention) vs Negative (shadow/bypass)
   * dataset mining:
   *  - intervened === true  -> "pos:<tag>"
   *  - intervened === false -> "neg:neural_passthrough" (all toggles off) | "neural_passthrough" (active mode, no intervention) | "neg:<tag>" (specific rule bypassed)
   */
  function tagWithSampleMode(baseTag, toggles, intervened) {
    const raw = baseTag ? String(baseTag) : "neural_passthrough";
    const clean = raw.replace(/^(pos|neg):/, "");

    if (intervened) {
      return "pos:" + clean;
    }

    const anyOn = hasAnyToggleEnabled(toggles);
    if (clean === "neural_passthrough") {
      return anyOn ? "neural_passthrough" : "neg:neural_passthrough";
    }
    return "neg:" + clean;
  }

  function cloneMlAct(mlAct, overrides) {
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    const base = {
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: ml.tag ? String(ml.tag) : "neural_passthrough",
    };
    return overrides ? Object.assign(base, overrides) : base;
  }

  // ---------------------------------------------------------------------------
  // Shared Pure Driving & 3-in-1 Corridor Core (used by opt_a_toggle_shield & opt_a_driving_shield)
  // ---------------------------------------------------------------------------
  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function safeDt(obs, maxDt) {
    const dt = obs && Number(obs.dt);
    const cap = maxDt !== undefined ? maxDt : 0.5;
    return (dt > 0 && dt <= cap) ? dt : (1 / 60);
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

  function hasNonDefaultArrayValues(arr, defaultVal) {
    if (!Array.isArray(arr) || arr.length === 0) return false;
    for (let i = 0; i < arr.length; i++) {
      const v = Number(arr[i]);
      if (Number.isFinite(v) && Math.abs(v - defaultVal) > 1e-6) return true;
    }
    return false;
  }

  /**
   * Returns true when real VisionV3 corridor / navigation observations are populated
   * (distinguishing live/test corridor inputs from empty MinimalObs struct defaults).
   */
  function hasActiveCorridorSensors(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (hasNonDefaultArrayValues(obs.corridorDepth9, 0.85)) return true;
    if (hasNonDefaultArrayValues(obs.corridorRoad9, 0.50)) return true;
    if (obs.gpsDetected === true) return true;
    if ((Number(obs.minimapGpsConf) || 0) > 0) return true;
    if (Math.abs(Number(obs.roadFrac) || 0) > 1e-6) return true;
    if (Math.abs(Number(obs.roadCenterX) || 0) > 1e-6) return true;
    if (Math.abs(Number(obs.navSteerAux) || 0) > 1e-6) return true;
    if (Math.abs(Number(obs.minimapNavSteer) || 0) > 1e-6) return true;
    return false;
  }

  function readCorridorLiveConfig(skillName, defaults, explicitCfg, forceCorridorSF) {
    const liveOv = getLiveNodeParams(skillName);
    const c = explicitCfg && typeof explicitCfg === "object" ? explicitCfg : {};
    const takeoverActConf = liveNum(liveOv, "takeoverActConf", defaults.takeoverActConf);
    const takeoverOodConf = liveNum(liveOv, "takeoverOodConf", defaults.takeoverOodConf);
    const egoHighSpeedThresh = liveNum(liveOv, "egoHighSpeedThresh", defaults.egoHighSpeedThresh);
    const corridorParams = {
      wRoad: liveNum(liveOv, "wRoad", defaults.wRoad),
      wNav: liveNum(liveOv, "wNav", defaults.wNav),
      wCenter: liveNum(liveOv, "wCenter", defaults.wCenter),
      wRoadNoNav: liveNum(liveOv, "wRoadNoNav", defaults.wRoadNoNav),
      wCenterNoNav: liveNum(liveOv, "wCenterNoNav", defaults.wCenterNoNav),
      corridorCruiseR2: liveNum(liveOv, "corridorCruiseR2", defaults.corridorCruiseR2),
      corridorSteerGain: liveNum(liveOv, "corridorSteerGain", defaults.corridorSteerGain),
      maxSteer: liveNum(liveOv, "maxSteer", defaults.maxSteer),
      minBinClearance: liveNum(liveOv, "minBinClearance", defaults.minBinClearance),
      hoodNearThresh: liveNum(liveOv, "hoodNearThresh", defaults.hoodNearThresh),
      egoHighSpeedThresh: egoHighSpeedThresh,
    };
    const hasExplicitTakeoverCfg = Boolean(
      forceCorridorSF ||
      c.takeoverActConf !== undefined ||
      c.takeoverOodConf !== undefined ||
      (liveOv !== null && Object.keys(liveOv).length > 0)
    );
    return {
      liveOv: liveOv,
      takeoverActConf: takeoverActConf,
      takeoverOodConf: takeoverOodConf,
      egoHighSpeedThresh: egoHighSpeedThresh,
      corridorParams: corridorParams,
      fullCorridorSF: takeoverActConf >= 1.01,
      corridorTakeoverDisabled: takeoverActConf <= 0.0 && takeoverOodConf <= 0.0,
      hasExplicitTakeoverCfg: hasExplicitTakeoverCfg,
    };
  }

  function computeHighSpeedLxCap(spd, thresh, tightenAt, maxLx, minLx) {
    const span = Math.max(0.05, tightenAt - thresh);
    const t = clamp((spd - thresh) / span, 0.0, 1.0);
    return maxLx - t * (maxLx - minLx);
  }

  function computeOpenSteer(uL, uR, fallbackLx) {
    const lrDiff = uR - uL;
    return Math.abs(lrDiff) >= 0.04
      ? clamp(lrDiff * 1.8, -0.85, 0.85)
      : clamp(Number(fallbackLx) || (uR >= uL ? 0.45 : -0.45), -0.85, 0.85);
  }

  function detectV33EgoSpeed(obs, prevEverPositive) {
    const hasEgoField = obs && obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
    const egoSpeed = hasEgoField ? Number(obs.egoSpeed) : 0.0;
    const everPositive = Boolean(prevEverPositive || (hasEgoField && egoSpeed > 0.0));
    const isV33Model = String((obs && obs.modelVersion) || "").indexOf("V3.3") >= 0;
    return {
      hasEgoField: Boolean(hasEgoField),
      egoSpeed: egoSpeed,
      everPositiveEgoSpeed: everPositive,
      isV33Active: Boolean(hasEgoField && (isV33Model || everPositive)),
    };
  }

  /**
   * 3-in-1 Corridor Fusion (Navigation + 9-bin Depth hard gate + 9-bin Road SemSeg + Center bias).
   */
  function computeCorridorSteerAndThrottle(obs, uL, uC, uR, params, egoSpeed, hasEgoField, highSpeedCapFn) {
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
        const t = xi <= 0.0 ? (xi + 0.88) / 0.88 : xi / 0.88;
        D[i] = xi <= 0.0
          ? clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0)
          : clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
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
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi - 0.08));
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
    if (hasEgoField && egoSpeed > egoHighSpeedThresh && typeof highSpeedCapFn === "function") {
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

  /**
   * Strict V3.3 egoSpeed stuck predicate:
   * ONLY accumulates when commanded throttle cmdR2 >= 0.50 (not braking/coasting)
   * AND motion < 1.2 (truly pinned, never during slow turns or active movement >= 1.2)
   * AND egoSpeed < speedMax (default 0.24).
   */
  function isEgoStuckFrame(opts) {
    if (!opts || !opts.inDriving || !opts.isV33Active) return false;
    if (opts.cooldownSec > 0 || opts.k3EngineOff) return false;
    const r2Thresh = opts.r2Thresh !== undefined ? Number(opts.r2Thresh) : 0.50;
    const motionMax = opts.motionMax !== undefined ? Number(opts.motionMax) : 1.2;
    const speedMax = opts.speedMax !== undefined ? Number(opts.speedMax) : 0.24;
    if ((Number(opts.cmdL2) || 0) >= 0.20) return false;
    if ((Number(opts.cmdR2) || 0) < r2Thresh) return false;
    if ((Number(opts.motion) || 0) >= motionMax) return false;
    return (Number(opts.egoSpeed) || 0) < speedMax;
  }

  /**
   * Prevents switch_seat CV probe spam while moving or during crashGrace/flicker:
   * requires strictly obs.s1 === "in_vehicle" AND motion < 1.5 AND not in emergency/unstuck.
   */
  function canProbeSwitchSeat(obs, motion, cooldownSec, blocked) {
    if (blocked || cooldownSec > 0) return false;
    if (!obs || obs.s1 !== "in_vehicle") return false;
    if ((Number(motion) || 0) >= 1.5) return false;
    return typeof globalThis.detectSwitchSeatPrompt === "function";
  }

  globalThis.RULE_TOGGLE_DEFAULTS = RULE_TOGGLE_DEFAULTS;
  globalThis.isGlobalShadowMode = isGlobalShadowMode;
  globalThis.resolveToggles = resolveToggles;
  globalThis.hasAnyToggleEnabled = hasAnyToggleEnabled;
  globalThis.tagWithSampleMode = tagWithSampleMode;
  globalThis.cloneMlAct = cloneMlAct;
  globalThis.__FSM_DRIVING_CORE__ = {
    CORRIDOR_X: CORRIDOR_X,
    clamp: clamp,
    safeDt: safeDt,
    getLiveNodeParams: getLiveNodeParams,
    liveNum: liveNum,
    hasActiveCorridorSensors: hasActiveCorridorSensors,
    readCorridorLiveConfig: readCorridorLiveConfig,
    computeHighSpeedLxCap: computeHighSpeedLxCap,
    computeOpenSteer: computeOpenSteer,
    detectV33EgoSpeed: detectV33EgoSpeed,
    computeCorridorSteerAndThrottle: computeCorridorSteerAndThrottle,
    computeCorridorDriveAction: computeCorridorSteerAndThrottle,
    isEgoStuckFrame: isEgoStuckFrame,
    canProbeSwitchSeat: canProbeSwitchSeat,
  };
})();
