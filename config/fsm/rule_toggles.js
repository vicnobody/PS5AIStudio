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

  /**
   * Wall-clock-aware dt tracker for multi-second holds, waits, and menu gaps:
   * - On live PS5 when V3 ticks at 2–9 Hz (0.11s..0.50s/tick) while Swift clamps obs.dt <= 0.10s,
   *   uses actual wall-clock elapsed seconds (clamped <= 0.65s) so 3s settles never stretch to 15–22s!
   * - In synchronous unit tests (<2ms/tick, wallDt << obsDt), falls back 100% deterministically to obsDt.
   */
  function createStepDtTracker(maxObsDt) {
    let lastWallMs = 0;
    const cap = maxObsDt !== undefined ? maxObsDt : 0.5;
    return function stepDt(obs) {
      const rawObsDt = obs && Number(obs.dt);
      const obsDt = (rawObsDt > 0 && rawObsDt <= cap) ? rawObsDt : (1 / 60);
      if (typeof Date !== "undefined" && typeof Date.now === "function") {
        const nowMs = Date.now();
        const prevMs = lastWallMs;
        lastWallMs = nowMs;
        if (prevMs > 0) {
          const wallDt = (nowMs - prevMs) / 1000.0;
          if (wallDt > obsDt + 0.025 && wallDt >= 0.08 && wallDt <= 1.8) {
            return Math.min(wallDt, 0.65);
          }
        }
      }
      return obsDt;
    };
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

  /**
   * Returns true when real on-foot road/depth corridor perception is populated
   * (distinguishing live PS5 / corridor test fixtures from bare MinimalObs defaults).
   */
  function hasActiveOnFootCorridorSensors(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (hasNonDefaultArrayValues(obs.corridorRoad9, 0.50)) return true;
    if (hasNonDefaultArrayValues(obs.corridorDepth9, 0.85)) return true;
    if (Math.abs(Number(obs.roadFrac) || 0) > 1e-6) return true;
    if (Math.abs(Number(obs.roadCenterX) || 0) > 1e-6) return true;
    return false;
  }

  /**
   * On-foot corridor-guided walking & bush/wall pivot (corridorRoad9 + corridorDepth9 + upperHoodLCR):
   * - Walks smoothly along paved asphalt (high corridorRoad9 & open corridorDepth9) with zero constant rx spin.
   * - Deshadows third-person ego silhouette in Bin 3 when both neighbors Bin 2 and Bin 4 are wide open.
   * - When center is blocked (upperHoodLCR[1] < blockThresh or corridorDepth9[4] < blockThresh) or heading off-road
   *   into grass/bushes/fence while asphalt exists to the side, pivots cleanly toward the open paved road side.
   */
  function computeOnFootCorridorWalk(obs, opts) {
    const p = opts && typeof opts === "object" ? opts : {};
    const blockThresh = clamp(p.blockThresh !== undefined ? Number(p.blockThresh) : 0.30, 0.12, 0.65);
    const minClearance = clamp(p.minClearance !== undefined ? Number(p.minClearance) : 0.30, 0.10, 0.70);
    const steerGain = clamp(p.steerGain !== undefined ? Number(p.steerGain) : 1.10, 0.2, 2.0);
    const camGain = clamp(p.camGain !== undefined ? Number(p.camGain) : 0.25, 0.0, 0.45);
    const walkLy = p.walkLy !== undefined ? clamp(Number(p.walkLy), -1.0, 0.0) : -0.65;
    const pivotSign = (Number(p.pivotSign) || 1) >= 0 ? 1.0 : -1.0;

    const hood = Array.isArray(obs && obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3
      ? obs.upperHoodLCR
      : [0.85, 0.85, 0.85];
    const uL = clamp(Number(hood[0]), 0.0, 1.0);
    const uC = clamp(Number(hood[1]), 0.0, 1.0);
    const uR = clamp(Number(hood[2]), 0.0, 1.0);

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

    const R = new Array(9);
    const hasRoad9 = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    const hasRoadSignal = hasNonDefaultArrayValues(obs && obs.corridorRoad9, 0.50) ||
      Math.abs(Number(obs && obs.roadFrac) || 0) > 1e-6 ||
      Math.abs(Number(obs && obs.roadCenterX) || 0) > 1e-6;
    const roadCx = Number.isFinite(Number(obs && obs.roadCenterX))
      ? clamp(Number(obs.roadCenterX), -1.0, 1.0)
      : 0.0;
    const roadFracVal = Number(obs && obs.roadFrac);
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0)
      ? clamp(roadFracVal * 2.0, 0.35, 1.0)
      : (hasRoadSignal ? 0.65 : 0.50);
    for (let i = 0; i < 9; i++) {
      if (hasRoad9 && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else {
        const dx = CORRIDOR_X[i] - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      }
    }

    // Deshadow over-the-shoulder protagonist silhouette in Bin 3 ONLY when both immediate neighbors Bin 2 & Bin 4 are wide open
    const rawD4 = D[4];
    if (D[2] >= 0.50 && D[4] >= 0.50 && D[3] < 0.35) {
      D[3] = 0.5 * (D[2] + D[4]);
      if (R[2] >= 0.35 && R[4] >= 0.35 && R[3] < 0.10) {
        R[3] = 0.5 * (R[2] + R[4]);
      }
    }

    const isCenterBlocked = (uC < blockThresh) || (rawD4 < blockThresh);
    let maxR = 0.0;
    let maxSideR = 0.0;
    for (let i = 0; i < 9; i++) {
      if (R[i] > maxR) maxR = R[i];
      if ((i <= 2 || i >= 6) && R[i] > maxSideR) maxSideR = R[i];
    }
    const forwardMaxR = Math.max(R[3], R[4], R[5]);
    const isOffRoadAhead = hasRoadSignal && maxSideR >= 0.14 && forwardMaxR < 0.08;

    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    for (let i = 0; i < 9; i++) {
      const dEff = D[i] < minClearance ? 0.0 : D[i];
      const xi = CORRIDOR_X[i];
      let sc = 0.0;
      if (dEff > 0.0) {
        if (hasRoadSignal && maxR >= 0.10) {
          const centerBias = Math.max(0.0, 1.0 - 0.28 * Math.abs(xi - roadCx));
          sc = dEff * (0.82 * R[i] + 0.18 * centerBias * (R[i] > 0.05 ? 1.0 : 0.15));
        } else {
          const centerBias = Math.max(0.0, 1.0 - 0.32 * Math.abs(xi));
          sc = dEff * (0.75 + 0.25 * centerBias);
        }
      }
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }

    const leftOpenScore = (R[0] + R[1] + R[2]) + 0.65 * (D[0] + D[1] + D[2]) + 0.8 * uL;
    const rightOpenScore = (R[6] + R[7] + R[8]) + 0.65 * (D[6] + D[7] + D[8]) + 0.8 * uR;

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
      xStar = Math.abs(rightOpenScore - leftOpenScore) >= 0.05
        ? (rightOpenScore >= leftOpenScore ? 0.82 : -0.82)
        : (0.82 * pivotSign);
    }

    if (isCenterBlocked || isOffRoadAhead) {
      let pivotDir = xStar;
      if (Math.abs(pivotDir) < 0.22) {
        if (Math.abs(rightOpenScore - leftOpenScore) >= 0.04) {
          pivotDir = rightOpenScore > leftOpenScore ? 0.78 : -0.78;
        } else {
          pivotDir = 0.78 * pivotSign;
        }
      } else {
        pivotDir = pivotDir > 0 ? Math.max(pivotDir, 0.55) : Math.min(pivotDir, -0.55);
      }
      const veryClose = (uC < 0.18) || (rawD4 < 0.18);
      return {
        lx: clamp(pivotDir * 1.15, -0.85, 0.85),
        ly: veryClose ? -0.15 : -0.35,
        rx: clamp(pivotDir * 0.38, -0.38, 0.38),
        pivoting: true,
        xStar: xStar,
      };
    }

    return {
      lx: clamp(xStar * steerGain, -0.80, 0.80),
      ly: walkLy,
      rx: Math.abs(xStar) > 0.28 ? clamp(xStar * camGain, -0.22, 0.22) : 0.0,
      pivoting: false,
      xStar: xStar,
    };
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
      fullCorridorSF: takeoverActConf >= 1.01 || takeoverOodConf >= 1.01,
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

  /**
   * Decisive reverse steering that swings the FRONT NOSE away from the closer hood obstacle
   * (in reverse L2=0.85, steering LEFT lx<0 swings front nose RIGHT away from a left obstacle;
   * steering RIGHT lx>0 swings front nose LEFT away from a right obstacle — matching bumper_unstuck!).
   */
  function computeAwayFromCloserHoodSteer(uL, uR, corridorDepth9, fallbackSign) {
    const lrDiff = Number(uR) - Number(uL);
    if (Number.isFinite(lrDiff) && Math.abs(lrDiff) >= 0.04) {
      const mag = clamp(Math.max(0.65, Math.abs(lrDiff) * 1.8), 0.65, 0.85);
      return lrDiff > 0 ? -mag : mag;
    }
    if (Array.isArray(corridorDepth9) && corridorDepth9.length === 9) {
      const leftAvg = ((Number(corridorDepth9[0]) || 0) + (Number(corridorDepth9[1]) || 0) + (Number(corridorDepth9[2]) || 0)) / 3.0;
      const rightAvg = ((Number(corridorDepth9[6]) || 0) + (Number(corridorDepth9[7]) || 0) + (Number(corridorDepth9[8]) || 0)) / 3.0;
      if (Math.abs(rightAvg - leftAvg) >= 0.04) {
        return rightAvg > leftAvg ? -0.75 : 0.75;
      }
    }
    return (Number(fallbackSign) || 1) >= 0 ? 0.75 : -0.75;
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

    // 1. Navigation target x_nav (#355 calibrated minimapGpsConf >= 0.25)
    const minimapConf = Number(obs.minimapGpsConf) || 0.0;
    let xNav = null;
    if (minimapConf >= 0.25 && obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer))) {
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

    // 2b. User High-Priority Driving Audit (#482): 1-Bin Vehicle-Width Depth Safety Inflation
    //     Any close oncoming vehicle/pillar bin (D[j] < 0.45) casts a +0.12 lateral buffer onto immediate neighbors j-1 & j+1
    //     so the corridor planner steers a FULL lane width around oncoming cars instead of aiming at bin j±1 and sideswiping!
    const DInfl = new Array(9);
    for (let i = 0; i < 9; i++) {
      let di = D[i];
      if (i > 0 && D[i - 1] < 0.45) di = Math.min(di, D[i - 1] + 0.12);
      if (i < 8 && D[i + 1] < 0.45) di = Math.min(di, D[i + 1] + 0.12);
      DInfl[i] = di;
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

    // 3b. Minimap <-> 3D Sync Feasibility Gate (#355 empirical calibration + #482 User Driving Audit):
    //     Softened sync-gate floor (0.25) prevents a single passing car on the turn side from wiping out GPS turn authority,
    //     while clear 3D cross-streets (`feas >= 0.36`) elevate nav authority to `>= 0.72`!
    let wNavEff = wNav;
    let syncScore = 1.0;
    let turnSideFeas = 1.0;
    let turnSideZeroAsphalt = false;
    if (xNav !== null && Math.abs(xNav) >= 0.28 && (hasRoad9 || hasDepth9)) {
      let feas = 0.0;
      let maxTurnSideR = 0.0;
      for (let j = 0; j < 9; j++) {
        const onTurnSide = xNav < 0 ? (j <= 3) : (j >= 5);
        if (!onTurnSide) continue;
        if (hasRoad9 && R[j] > maxTurnSideR) maxTurnSideR = R[j];
        const dj = D[j] >= minBinClearance ? D[j] : 0.0;
        const rj = hasRoad9 ? clamp(R[j] * 1.6, 0.0, 1.0) : 1.0;
        const dn = CORRIDOR_X[j] - xNav;
        const prox = Math.exp(-(dn * dn) / (2.0 * 0.45 * 0.45));
        const fj = dj * rj * prox;
        if (fj > feas) feas = fj;
      }
      turnSideFeas = feas;
      turnSideZeroAsphalt = Boolean(hasRoad9 && maxTurnSideR < 0.12);
      syncScore = 0.55 * clamp(1.0 - Math.abs(xNav - roadCx) / 1.10, 0.0, 1.0) + 0.45 * clamp(feas, 0.0, 1.0);
      if (feas < 0.32 && syncScore < 0.68) {
        // Pit Stop 13 Fix (Epoch 13 c04 t=30s/45s fence & bush off-road drift):
        // When `corridorRoad9` proves ZERO asphalt on the turn side (`maxTurnSideR < 0.12`), keep TURN_PRELOAD strict
        // (`0.12`) so the car stays on the highway instead of cutting into chain-link fences/palm bushes!
        // When real cross-street asphalt IS visible (`maxTurnSideR >= 0.12`), keep the softened `0.25` floor!
        const zeroAsphaltTurnSide = hasRoad9 && maxTurnSideR < 0.12;
        wNavEff = (zeroAsphaltTurnSide || syncScore < 0.35)
          ? Math.min(wNav, zeroAsphaltTurnSide ? 0.12 : 0.25)
          : wNav * (0.35 + 0.65 * clamp(feas / 0.32, 0.0, 1.0));
      } else if (feas >= 0.36 && Math.abs(xNav) >= 0.38) {
        // Pit Stop 9 + #482 Driving Audit: clear 3D cross-street opening (`feas >= 0.36`) gets dominant GPS authority (>= 0.72)
        wNavEff = Math.max(wNav, 0.72);
      }
      // Pit Stop 32 (#595 Fix A — c02 0.17 mi `左轉 0 英尺 ↰` & c05 0.15 mi Pay 'n' Spray turn overshoot):
      // When high-confidence Mint-Cyan GPS commands an active >= 0.42 intersection turn AND front is not wall-blocked
      // (`uC >= 0.32`) AND turn-side has genuine asphalt (not a zero-asphalt chain-link fence/bush barrier),
      // guarantee strong turn authority (`wNavEff >= 0.65`) and soften straight-ahead center pull so wide avenues
      // cannot overpower the narrow Pay 'n' Spray turn!
      const rawSteerUrgent = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
        ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
        : null;
      const zeroAsphaltTurnSideUrgent = hasRoad9 && maxTurnSideR < 0.12;
      if (minimapConf >= 0.45 && rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.42 && uC >= 0.32 && !zeroAsphaltTurnSideUrgent) {
        wNavEff = Math.max(wNavEff, Math.abs(rawSteerUrgent) >= 0.60 ? 0.75 : 0.65);
      }
      if (Boolean(obs.gpsUturnNeeded) && minimapConf >= 0.35) {
        wNavEff = Math.max(wNavEff, 0.80);
      }
    }

    // Pit Stop 13b (#498 1b) + Pit Stop 36 (#614 c08 wet-asphalt median recovery):
    // When `corridorRoad9` sees real asphalt right beside us (`maxRoad9 >= 0.25`) while our center bin is riding a
    // grass palm median / sidewalk (`R[4] < 0.15`, or `R[4] < 0.20 && maxRoad9 >= 0.35`), suppress straight-median
    // center bias & boost road-recovery weight so the car drops cleanly back onto the asphalt lane first!
    let maxRoad9 = 0.0;
    if (hasRoad9) {
      for (let i = 0; i < 9; i++) {
        if (R[i] > maxRoad9) maxRoad9 = R[i];
      }
      if (maxRoad9 >= 0.35 && R[4] < 0.20 && !Boolean(obs.gpsUturnNeeded)) {
        wNavEff = Math.min(wNavEff, 0.22);
      }
    }
    const medianRoadRecovery = Boolean(hasRoad9 && maxRoad9 >= 0.25 && R[4] < 0.15 && !Boolean(obs.gpsUturnNeeded));
    if (medianRoadRecovery) {
      wNavEff = Math.min(wNavEff, 0.18);
    }

    // 4. Score all 9 bins with width-inflated depth safety gate DInfl(i) < minBinClearance => D_eff(i) = 0
    const sharpGpsKernel = (!medianRoadRecovery && wNavEff >= 0.65 && xNav !== null && Math.abs(xNav) >= 0.42);
    const wRoadEff = medianRoadRecovery ? Math.max(wRoad, 0.78) : wRoad;
    const wRoadNoNavEff = medianRoadRecovery ? Math.max(wRoadNoNav, 0.85) : wRoadNoNav;
    const wCenterEff = medianRoadRecovery ? (wCenter * 0.25) : (sharpGpsKernel ? (wCenter * 0.35) : wCenter);
    const wCenterNoNavEff = medianRoadRecovery ? (wCenterNoNav * 0.25) : wCenterNoNav;
    const navSigmaSq2 = sharpGpsKernel ? (2.0 * 0.24 * 0.24) : (2.0 * 0.35 * 0.35);
    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    let maxRawDepthIdx = 4;
    let maxRawDepth = -1.0;

    for (let i = 0; i < 9; i++) {
      if (DInfl[i] > maxRawDepth) {
        maxRawDepth = DInfl[i];
        maxRawDepthIdx = i;
      }
      const dEff = DInfl[i] < minBinClearance ? 0.0 : DInfl[i];
      const xi = CORRIDOR_X[i];
      let sc = 0.0;
      if (dEff > 0.0) {
        if (xNav !== null) {
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi));
          const dn = xi - xNav;
          const ni = Math.exp(-(dn * dn) / navSigmaSq2);
          sc = dEff * (wRoadEff * R[i] + wNavEff * ni + wCenterEff * ci);
        } else {
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi - 0.08));
          sc = dEff * (wRoadNoNavEff * R[i] + wCenterNoNavEff * ci);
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
    const rawMinimapSteerForCap = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    const urgent90TurnCapRelax = Boolean(
      minimapConf >= 0.45 &&
      rawMinimapSteerForCap !== null &&
      Math.abs(rawMinimapSteerForCap) >= 0.60 &&
      uC >= 0.32 &&
      egoSpeed < 0.48
    );
    if (hasEgoField && egoSpeed > egoHighSpeedThresh && typeof highSpeedCapFn === "function") {
      const baseCap = highSpeedCapFn(egoSpeed, egoHighSpeedThresh);
      const cap = urgent90TurnCapRelax ? Math.max(baseCap, 0.72) : baseCap;
      lx = clamp(lx, -cap, cap);
    }

    const dChosen = DInfl[bestIdx];
    let depthSpeedFactor = 1.0;
    if (bestScore <= 0.0) {
      depthSpeedFactor = 0.30;
    } else if (dChosen < hoodNearThresh) {
      depthSpeedFactor = clamp(0.45 + 0.55 * (dChosen / Math.max(hoodNearThresh, 0.1)), 0.35, 1.0);
    }
    const sharpNavTurn = xNav !== null && Math.abs(xNav) >= 0.38 && Math.abs(xStar) >= 0.35 && (xNav * xStar > 0);
    const turnFactor = sharpNavTurn
      ? clamp(1.0 - 0.34 * Math.min(Math.abs(xStar), 1.0), 0.55, 0.85)
      : (1.0 - 0.15 * Math.min(Math.abs(xStar), 1.0));
    let r2 = clamp(corridorCruiseR2 * depthSpeedFactor * turnFactor, 0.20, 1.0);
    // Pit Stop 13b (#498 1b) + Pit Stop 43 (#652 Fix A): Gentle Grass/Off-Road Recovery Cap (`r2 <= 0.38` during
    // median road recovery OR while rolling off-road `motion >= 1.2` so vehicles climb cleanly back onto asphalt
    // without fishtailing; keep `r2 <= 0.45` when stalled off-road `motion < 1.2` so curb climbs & `wallWedge` trigger cleanly!).
    const offRoadNow = (hasRoad9 && maxRoad9 < 0.20) || (Number.isFinite(roadFracVal) && roadFracVal > 0.0 && roadFracVal < 0.20);
    const obsMotionNow = Number(obs.motion) || 0;
    if (medianRoadRecovery || (offRoadNow && obsMotionNow >= 1.2)) {
      r2 = Math.min(r2, 0.38);
    } else if (offRoadNow || dChosen < 0.42) {
      r2 = Math.min(r2, 0.45);
    }

    // Pit Stop 24 (#558) + Pit Stop 32 (#595 Fix A) + Pit Stop 43 (#652 Fix A):
    // 1) Curving-GPS Anti-Fishtail Speed Cap: when Mint-Cyan GPS is curving (`minimapGpsConf >= 0.45 && |navSteer| >= 0.28`)
    //    AND `egoSpeed >= 0.35`, cap cruise throttle to `r2 <= 0.46` (stops high-speed oversteer jumps onto medians
    //    at 0.12 mi & into waterfront canals at 0.20 mi!).
    // 2) Sharp-Intersection Apex Grip Control (`|navSteer| >= 0.42` with feasible cross-street opening):
    //    trail-brake (`egoSpeed >= 0.38` -> r2=0, l2=0.28; `0.25 <= egoSpeed < 0.38` -> r2<=0.28, l2=0.25).
    let l2 = 0;
    const rawMinimapSteer = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    if (hasEgoField && minimapConf >= 0.45 && rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.28 && egoSpeed >= 0.35) {
      r2 = Math.min(r2, 0.46);
    }
    // Pit Stop 42 Bonus (Ep42 live_t7m30s.jpg divided-highway parallel Mint-Cyan strand):
    // Only apply sharp-intersection apex braking when the turn side actually has a feasible cross-street opening
    // (`!turnSideZeroAsphalt && turnSideFeas >= 0.25`) so parallel opposite-carriageway GPS strands behind concrete
    // interstate barriers never continuously drag the brake on a straight highway!
    const feasibleApexTurn = !turnSideZeroAsphalt && turnSideFeas >= 0.25;
    if (hasEgoField && minimapConf >= 0.45 && rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.42 && feasibleApexTurn) {
      if (egoSpeed >= 0.38) {
        r2 = 0.0;
        l2 = 0.28;
      } else if (egoSpeed >= 0.25) {
        r2 = Math.min(r2, 0.28);
        l2 = 0.25;
      }
    }

    return {
      lx: lx,
      ly: 0,
      rx: 0,
      ry: 0,
      r2: r2,
      l2: l2,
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
   * Zero-Motion Wall-Wedge predicate:
   * Triggers reverse unstuck whenever a driving vehicle is pinned with zero visual displacement
   * (`motion < 0.35`, matching static_guards K2 moveMotionThresh) while pressing forward throttle
   * (`cmdR2 >= 0.18 && cmdL2 < 0.20`) — EVEN IF passing traffic inflates V3.3 `egoSpeed > 0.05`
   * or close corridor depth lowers `cmdR2` below 0.50!
   */
  function isWallWedgeFrame(opts) {
    if (!opts || !opts.inDriving) return false;
    if (opts.cooldownSec > 0 || opts.k3EngineOff) return false;
    const r2Thresh = opts.r2Thresh !== undefined ? Number(opts.r2Thresh) : 0.18;
    const motionMax = opts.motionMax !== undefined ? Number(opts.motionMax) : 0.35;
    if ((Number(opts.cmdL2) || 0) >= 0.20) return false;
    if ((Number(opts.cmdR2) || 0) < r2Thresh) return false;
    const mot = Number(opts.motion) || 0;
    const spd = Number(opts.egoSpeed) || 0;
    // Preserve static_guards K3 8s dead-ignition detection when engine is off AND completely dead (motion==0 && egoSpeed==0)
    if (opts.engineRunning === false && mot <= 0.001 && spd <= 0.01) return false;
    return mot < motionMax;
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
    createStepDtTracker: createStepDtTracker,
    getLiveNodeParams: getLiveNodeParams,
    liveNum: liveNum,
    hasActiveCorridorSensors: hasActiveCorridorSensors,
    hasActiveOnFootCorridorSensors: hasActiveOnFootCorridorSensors,
    computeOnFootCorridorWalk: computeOnFootCorridorWalk,
    readCorridorLiveConfig: readCorridorLiveConfig,
    computeHighSpeedLxCap: computeHighSpeedLxCap,
    computeOpenSteer: computeOpenSteer,
    computeAwayFromCloserHoodSteer: computeAwayFromCloserHoodSteer,
    detectV33EgoSpeed: detectV33EgoSpeed,
    computeCorridorSteerAndThrottle: computeCorridorSteerAndThrottle,
    computeCorridorDriveAction: computeCorridorSteerAndThrottle,
    isEgoStuckFrame: isEgoStuckFrame,
    isWallWedgeFrame: isWallWedgeFrame,
    canProbeSwitchSeat: canProbeSwitchSeat,
  };
})();
