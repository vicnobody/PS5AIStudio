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
    const rootOv = (globalThis.__FSM_OVERRIDES__ && typeof globalThis.__FSM_OVERRIDES__ === "object")
      ? globalThis.__FSM_OVERRIDES__
      : null;
    const v41NavCondActive =
      (liveOv && liveOv.v41NavCondActive !== undefined) ? (liveOv.v41NavCondActive === true) :
      (c.v41NavCondActive !== undefined) ? (c.v41NavCondActive === true) :
      Boolean(rootOv && rootOv.v41NavCondActive === true);
    return {
      liveOv: liveOv,
      takeoverActConf: takeoverActConf,
      takeoverOodConf: takeoverOodConf,
      egoHighSpeedThresh: egoHighSpeedThresh,
      corridorParams: corridorParams,
      v41NavCondActive: v41NavCondActive,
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
    const verStr = String((obs && obs.modelVersion) || "");
    const capsEgo = Boolean(obs && obs.caps && obs.caps.egoSpeedV33 === true);
    const isV40Active = Boolean(
      verStr.indexOf("V4.") >= 0 || verStr.indexOf("V4-") >= 0 ||
      verStr.indexOf("V5.") >= 0 || verStr.indexOf("V5-") >= 0 ||
      (obs && obs.caps && obs.caps.actChunk4 === true)
    );
    const isV33Model = capsEgo || verStr.indexOf("V3.3") >= 0 || isV40Active;
    return {
      hasEgoField: Boolean(hasEgoField),
      egoSpeed: egoSpeed,
      everPositiveEgoSpeed: everPositive,
      isV33Active: Boolean(hasEgoField && (isV33Model || everPositive)),
      isV40Active: isV40Active,
    };
  }

  /**
   * v173-vehicle-frame-depth (#1419/#1420/#1421/#1426/#1429 — Vic Vehicle-Frame Depth & Corridor Projection):
   * Resolves vehicle-heading-rotated depth/road/pole arrays (`carDepth9`, `carRoad9`, `carPoleProx9`, `carBinVisible9`,
   * `carClearanceLCR`, `carUpperClearC`, `carPillarCenterProx`) when Swift minimap arrow heading is trusted
   * (`arrowDetected && arrowConfidence >= 0.40`).
   * - When `obs.arrowHeadingDeg` is omitted (legacy tests/replays) or arrow confidence < 0.40, falls back
   *   transparently to camera-frame arrays (`depthValid: true, useRotatedDepth: false`) with ZERO regressions.
   * - When `|arrowHeadingDeg| <= 35°` (`carHeadingDepthValid && carHeadingDepthTrust >= 0.35`): uses vehicle-frame
   *   rotated arrays and exposes `binVisible9` so out-of-FOV bins are strictly masked (never scored as clear or blocked).
   * - When `|arrowHeadingDeg| > 35°` or `arrowFacingCamera`: sets `depthInvalidOutOfFov = true` so callers suppress
   *   camera-center phantom braking/swerving and align camera toward car nose first!
   */
  function resolveVehicleFrameSensors(obs) {
    const safe = obs && typeof obs === "object" ? obs : {};
    const fallbackHood = (Array.isArray(safe.upperHoodLCR) && safe.upperHoodLCR.length >= 3)
      ? [
        clamp(Number(safe.upperHoodLCR[0]), 0.0, 1.0),
        clamp(Number(safe.upperHoodLCR[1]), 0.0, 1.0),
        clamp(Number(safe.upperHoodLCR[2]), 0.0, 1.0),
      ]
      : [0.85, 0.85, 0.85];
    const fallbackPil = Number(safe.pillarCenterProx) || 0.0;
    const hasHeadingField = safe.arrowHeadingDeg !== undefined && safe.arrowHeadingDeg !== null && Number.isFinite(Number(safe.arrowHeadingDeg));
    if (!hasHeadingField) {
      return {
        hasSchema: false,
        trustedArrow: false,
        arrowHeadingDeg: 0.0,
        absHeadingDeg: 0.0,
        depthTrust: 1.0,
        depthValid: true,
        facingCamera: false,
        cameraFriendlyForward: true,
        useRotatedDepth: false,
        depthInvalidOutOfFov: false,
        depth9: safe.corridorDepth9,
        road9: safe.corridorRoad9,
        pole9: safe.poleProx9,
        binVisible9: null,
        upperHoodLCR: fallbackHood,
        pillarCenterProx: fallbackPil,
      };
    }
    const arrowDetected = safe.arrowDetected === true;
    const arrowConf = Number.isFinite(Number(safe.arrowConfidence)) ? Number(safe.arrowConfidence) : 0.0;
    const trustedArrow = Boolean(arrowDetected && arrowConf >= 0.40);
    const rawH = Number(safe.arrowHeadingDeg);
    const headingDeg = (((rawH + 180.0) % 360.0) + 360.0) % 360.0 - 180.0;
    const absH = Math.abs(headingDeg);
    if (!trustedArrow) {
      return {
        hasSchema: true,
        trustedArrow: false,
        arrowHeadingDeg: 0.0,
        absHeadingDeg: 0.0,
        depthTrust: 1.0,
        depthValid: true,
        facingCamera: false,
        cameraFriendlyForward: true,
        useRotatedDepth: false,
        depthInvalidOutOfFov: false,
        depth9: safe.corridorDepth9,
        road9: safe.corridorRoad9,
        pole9: safe.poleProx9,
        binVisible9: null,
        upperHoodLCR: fallbackHood,
        pillarCenterProx: fallbackPil,
      };
    }
    const depthTrust = (safe.carHeadingDepthTrust !== undefined && safe.carHeadingDepthTrust !== null && Number.isFinite(Number(safe.carHeadingDepthTrust)))
      ? clamp(Number(safe.carHeadingDepthTrust), 0.0, 1.0)
      : (absH <= 22.0 ? 1.0 : (absH >= 42.0 ? 0.0 : clamp((42.0 - absH) / 20.0, 0.0, 1.0)));
    const facingCamera = Boolean(safe.arrowFacingCamera === true || absH > 115.0);
    const depthValid = !facingCamera && (
      (safe.carHeadingDepthValid !== undefined && safe.carHeadingDepthValid !== null)
        ? Boolean(safe.carHeadingDepthValid)
        : (depthTrust >= 0.35)
    );
    const cameraFriendlyForward = (safe.cameraFriendlyForward !== undefined && safe.cameraFriendlyForward !== null)
      ? Boolean(safe.cameraFriendlyForward)
      : (absH <= 22.0);
    const depthInvalidOutOfFov = Boolean(!depthValid || depthTrust < 0.35 || facingCamera);
    const hasCarDepth9 = Array.isArray(safe.carDepth9) && safe.carDepth9.length === 9;
    const hasCarRoad9 = Array.isArray(safe.carRoad9) && safe.carRoad9.length === 9;
    const hasCarPole9 = Array.isArray(safe.carPoleProx9) && safe.carPoleProx9.length === 9;
    const hasCarVis9 = Array.isArray(safe.carBinVisible9) && safe.carBinVisible9.length === 9;
    const useRotatedDepth = Boolean(
      !depthInvalidOutOfFov &&
      (hasCarDepth9 || hasCarRoad9 || hasCarPole9 || (safe.carUpperClearC !== undefined && Number.isFinite(Number(safe.carUpperClearC))))
    );
    let rotHood = fallbackHood;
    if (!depthInvalidOutOfFov && absH > 4.0) {
      // `#1429` continuity: `carUpperClearC` matches `upperHoodLCR[1]` (`y in [0.30..0.55]` p85);
      // side clearances use `carClearanceLCR[0]/[2]` (calibrated `y in [0.46..0.76]`) or visible `carDepth9` wings!
      const hasClr3 = Array.isArray(safe.carClearanceLCR) && safe.carClearanceLCR.length >= 3 &&
        Number.isFinite(Number(safe.carClearanceLCR[0])) && Number.isFinite(Number(safe.carClearanceLCR[2]));
      const hasUpC = safe.carUpperClearC !== undefined && safe.carUpperClearC !== null && Number.isFinite(Number(safe.carUpperClearC));
      const cVal = hasUpC
        ? clamp(Number(safe.carUpperClearC), 0.0, 1.0)
        : (hasCarDepth9 && (!hasCarVis9 || safe.carBinVisible9[4] !== false) ? clamp(Number(safe.carDepth9[4]), 0.0, 1.0) : fallbackHood[1]);
      let lVal = hasClr3 ? clamp(Number(safe.carClearanceLCR[0]), 0.0, 1.0) : fallbackHood[0];
      let rVal = hasClr3 ? clamp(Number(safe.carClearanceLCR[2]), 0.0, 1.0) : fallbackHood[2];
      if (!hasClr3 && hasCarDepth9) {
        let lSum = 0; let lN = 0; let rSum = 0; let rN = 0;
        for (let k = 0; k < 3; k++) {
          if (!hasCarVis9 || safe.carBinVisible9[k] !== false) { lSum += clamp(Number(safe.carDepth9[k]), 0.0, 1.0); lN++; }
        }
        for (let k = 6; k < 9; k++) {
          if (!hasCarVis9 || safe.carBinVisible9[k] !== false) { rSum += clamp(Number(safe.carDepth9[k]), 0.0, 1.0); rN++; }
        }
        if (lN > 0) lVal = lSum / lN;
        if (rN > 0) rVal = rSum / rN;
      }
      rotHood = [lVal, cVal, rVal];
    }
    const rotPil = (!depthInvalidOutOfFov && safe.carPillarCenterProx !== undefined && safe.carPillarCenterProx !== null && Number.isFinite(Number(safe.carPillarCenterProx)))
      ? clamp(Number(safe.carPillarCenterProx), 0.0, 1.0)
      : (depthInvalidOutOfFov ? 0.0 : fallbackPil);
    return {
      hasSchema: true,
      trustedArrow: true,
      arrowHeadingDeg: headingDeg,
      absHeadingDeg: absH,
      depthTrust: depthTrust,
      depthValid: depthValid,
      facingCamera: facingCamera,
      cameraFriendlyForward: cameraFriendlyForward,
      useRotatedDepth: useRotatedDepth,
      depthInvalidOutOfFov: depthInvalidOutOfFov,
      depth9: (useRotatedDepth && hasCarDepth9) ? safe.carDepth9 : safe.corridorDepth9,
      road9: (useRotatedDepth && hasCarRoad9) ? safe.carRoad9 : safe.corridorRoad9,
      pole9: (useRotatedDepth && hasCarPole9) ? safe.carPoleProx9 : safe.poleProx9,
      binVisible9: (useRotatedDepth && hasCarVis9) ? safe.carBinVisible9 : null,
      upperHoodLCR: rotHood,
      pillarCenterProx: rotPil,
    };
  }

  /**
   * 3-in-1 Corridor Fusion (Navigation + 9-bin Depth hard gate + 9-bin Road SemSeg + Center bias).
   */
  function computeCorridorSteerAndThrottle(obs, uL, uC, uR, params, egoSpeed, hasEgoField, highSpeedCapFn) {
    const vfd = resolveVehicleFrameSensors(obs);
    if (vfd.useRotatedDepth && vfd.absHeadingDeg > 4.0) {
      uL = vfd.upperHoodLCR[0];
      uC = vfd.upperHoodLCR[1];
      uR = vfd.upperHoodLCR[2];
    }
    const depthSrc = vfd.depth9;
    const roadSrc = vfd.road9;
    const poleSrc = vfd.pole9;
    const binVis = vfd.binVisible9;
    const pilCenterVfd = vfd.pillarCenterProx;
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
    //    + Pit Stop 46 (#665 User Directive `提早轉彎`): pre-wired Stage-2 Swift dual-band lookahead
    //      (`obs.minimapFarSteer`, `obs.minimapTurnAhead`) biases xNav into the inside turn lane BEFORE the intersection!
    const minimapConf = Number(obs.minimapGpsConf) || 0.0;
    let xNav = null;
    if (minimapConf >= 0.25 && obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer))) {
      xNav = clamp(Number(obs.minimapNavSteer), -1.0, 1.0);
    } else if (Boolean(obs.gpsDetected) && obs.navSteerAux !== undefined && obs.navSteerAux !== null && Number.isFinite(Number(obs.navSteerAux))) {
      xNav = clamp(Number(obs.navSteerAux), -1.0, 1.0);
    }
    const hasNearSteer = obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer));
    let nearSteer = hasNearSteer ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0) : null;
    const hasFarSteer = obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer));
    let farSteer = hasFarSteer ? clamp(Number(obs.minimapFarSteer), -1.0, 1.0) : null;
    let turnAhead = (obs.minimapTurnAhead !== undefined && obs.minimapTurnAhead !== null && Number.isFinite(Number(obs.minimapTurnAhead)))
      ? clamp(Number(obs.minimapTurnAhead), 0.0, 1.0)
      : 0.0;
    // v159-pit186 (#1276 E186 c07 f=3408..3410 505ft intersection 1-frame GPS wraparound glitch filter):
    // When `prevGoodNearSteer` had an active turn (`|prev| >= 0.35`) and `nearSteer` flips to opposite-sign
    // full saturation (`|nearSteer| >= 0.90`, `turnAhead <= 0.05`, e.g. `s4=[1,1,0,0]` for 1 Chiaki video frame = 1..4 ticks),
    // hold the last clean turn vector for up to 4 ticks (~0.10s) so `lx` NEVER snaps to `0.00` at the turn apex!
    const dynWrapState = (params && params._steerDynState && typeof params._steerDynState === "object")
      ? params._steerDynState
      : null;
    let gpsWrapGlitchHeld = false;
    if (
      dynWrapState &&
      minimapConf >= 0.55 &&
      nearSteer !== null &&
      Number.isFinite(dynWrapState.prevGoodNearSteer) &&
      Math.abs(dynWrapState.prevGoodNearSteer) >= 0.35 &&
      (nearSteer * dynWrapState.prevGoodNearSteer) < 0 &&
      Math.abs(nearSteer) >= 0.90 &&
      turnAhead <= 0.05 &&
      (Number(dynWrapState.wrapHoldTicks) || 0) < 4
    ) {
      nearSteer = dynWrapState.prevGoodNearSteer;
      if (Number.isFinite(dynWrapState.prevGoodFarSteer)) farSteer = dynWrapState.prevGoodFarSteer;
      if (Number.isFinite(dynWrapState.prevGoodXNav)) xNav = dynWrapState.prevGoodXNav;
      if (Number.isFinite(dynWrapState.prevGoodTurnAhead)) turnAhead = dynWrapState.prevGoodTurnAhead;
      dynWrapState.wrapHoldTicks = (Number(dynWrapState.wrapHoldTicks) || 0) + 1;
      gpsWrapGlitchHeld = true;
    } else if (dynWrapState) {
      dynWrapState.wrapHoldTicks = 0;
      if (minimapConf >= 0.55 && nearSteer !== null && !(Math.abs(nearSteer) >= 0.90 && turnAhead <= 0.05)) {
        dynWrapState.prevGoodNearSteer = nearSteer;
        dynWrapState.prevGoodFarSteer = farSteer !== null ? farSteer : nearSteer;
        dynWrapState.prevGoodXNav = xNav !== null ? xNav : nearSteer;
        dynWrapState.prevGoodTurnAhead = turnAhead;
      } else if (minimapConf < 0.25) {
        dynWrapState.prevGoodNearSteer = 0.0;
      }
    }
    // Pit Stop 76 (#811 Epoch 76 c08 `右轉 131 英尺` early-turn-into-burger-patio smoking gun!):
    // Separate FAR lookahead pre-braking from NEAR intersection turning!
    // When live `minimapNearSteer` confirms the road right in front is STRAIGHT (`|nearSteer| < 0.25`)
    // and ONLY `minimapFarSteer` sees a turn 100-200 ft ahead:
    //   - Keep `earlyFarTurnActive = true` for speed pre-braking,
    //   - Cap steering pre-position bias to subtle `|farBias| <= 0.14`, AND VETO it completely (0.0) if the
    //     turn-side `corridorRoad9` is closed (`< 0.40`), `lane.onSidewalkRisk >= 0.30`, or turn-side `poleProx9 >= 0.40`!
    //   - Commit full turn steer (`|lx| >= 0.35`) ONLY once `|minimapNearSteer| >= 0.25` (actual intersection reached)!
    const farOnlyStraightNear = Boolean(hasNearSteer && Math.abs(nearSteer) < 0.25 && hasFarSteer && Math.abs(farSteer) >= 0.25);
    const rawNavPre = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    let farSideClosedOrRisk = false;
    let imminentOpenAlley90 = false;
    if (farOnlyStraightNear && !vfd.depthInvalidOutOfFov) {
      const r9Pre = Array.isArray(roadSrc) && roadSrc.length === 9 ? roadSrc : null;
      const d9Pre = Array.isArray(depthSrc) && depthSrc.length === 9 ? depthSrc : null;
      const p9Pre = Array.isArray(poleSrc) && poleSrc.length === 9 ? poleSrc : null;
      const swPre = (obs.lane && typeof obs.lane === "object") ? (Number(obs.lane.onSidewalkRisk) || 0.0) : 0.0;
      let maxFarSideR = 1.0;
      let minFarSideD = 1.0;
      let maxFarSideP = 0.0;
      if (r9Pre) {
        maxFarSideR = 0.0;
        for (let j = 0; j < 9; j++) {
          if (binVis && binVis[j] === false) continue;
          const onFarSide = farSteer < 0 ? (j <= 2) : (j >= 6);
          if (onFarSide && Number(r9Pre[j]) > maxFarSideR) maxFarSideR = Number(r9Pre[j]);
        }
      }
      if (d9Pre) {
        for (let j = 0; j < 9; j++) {
          if (binVis && binVis[j] === false) continue;
          const onFarSide = farSteer < 0 ? (j <= 2) : (j >= 6);
          if (onFarSide && Number.isFinite(Number(d9Pre[j])) && Number(d9Pre[j]) < minFarSideD) {
            minFarSideD = Number(d9Pre[j]);
          }
        }
      }
      if (p9Pre) {
        for (let j = 0; j < 9; j++) {
          if (binVis && binVis[j] === false) continue;
          const onFarSide = farSteer < 0 ? (j <= 2) : (j >= 6);
          if (onFarSide && Number(p9Pre[j]) > maxFarSideP) maxFarSideP = Number(p9Pre[j]);
        }
      }
      if (maxFarSideR < 0.40 || swPre >= 0.30 || maxFarSideP >= 0.40) {
        farSideClosedOrRisk = true;
      }
      // v183-sharp-90deg-turn-commit-cure (E213 c10 f=2445..2500 27ft shaded Pay 'n' Spray alley mouth):
      // When GPS demands an imminent 90° turn (`gps>=0.65, trn>=0.95, |far|>=0.90, |nav|>=0.58`, same sign as `far`,
      // `near` neutral/leaning toward `far`) AND the turn side ALREADY shows shaded cross-street asphalt + wide-open
      // depth + zero poles/sidewalk (`maxFarSideR>=0.25 && minFarSideD>=0.60 && maxFarSideP<0.40 && swPre<0.30`),
      // do NOT clamp it as a Pit Stop 76 closed burger patio (`nav=0.45, trn=0.80, maxFarSideR=0.15, maxFarSideP=0.55`)!
      imminentOpenAlley90 = Boolean(
        minimapConf >= 0.65 &&
        turnAhead >= 0.95 &&
        Math.abs(farSteer) >= 0.90 &&
        rawNavPre !== null &&
        Math.abs(rawNavPre) >= 0.58 &&
        (rawNavPre * farSteer) > 0 &&
        (nearSteer * farSteer) >= 0.0 &&
        maxFarSideR >= 0.25 &&
        minFarSideD >= 0.60 &&
        maxFarSideP < 0.40 &&
        swPre < 0.30
      );
    }
    const farOnlyHoldStraight = Boolean(farOnlyStraightNear && !imminentOpenAlley90);
    // Stage-5 obs.route 4-point lookahead (`steer4: [s10, s25, s50, s80]`): feature-detected, 100% backward compatible!
    const routeS5 = (obs.route && typeof obs.route === "object") ? obs.route : null;
    const hasRouteSteer4 = Boolean(!gpsWrapGlitchHeld && routeS5 && routeS5.active && Array.isArray(routeS5.steer4) && routeS5.steer4.length === 4);
    if (hasRouteSteer4 && !farOnlyHoldStraight) {
      const s4 = routeS5.steer4.map(function (v) { return clamp(Number(v) || 0.0, -1.0, 1.0); });
      const routeBlend4 = clamp(0.45 * s4[0] + 0.30 * s4[1] + 0.17 * s4[2] + 0.08 * s4[3], -1.0, 1.0);
      xNav = xNav !== null
        ? clamp(0.55 * xNav + 0.45 * routeBlend4, -1.0, 1.0)
        : routeBlend4;
    }
    const earlyFarTurnActive = Boolean(minimapConf >= 0.40 && farSteer !== null && turnAhead >= 0.35 && Math.abs(farSteer) >= 0.25);
    if (earlyFarTurnActive) {
      if (farOnlyHoldStraight) {
        const subtleBias = farSideClosedOrRisk ? 0.0 : clamp(farSteer * 0.14, -0.14, 0.14);
        xNav = clamp(nearSteer + subtleBias, -0.24, 0.24);
      } else {
        // v108-user-driving-polish (#941 Item 4 — Earlier Pre-Turn Lead Weight):
        // When `minimapTurnAhead >= 0.45`, ramp `minimapFarSteer` lead weight up to `0.42..0.72` so turns initiate earlier!
        const farBlend = turnAhead >= 0.45
          ? clamp(0.42 + (turnAhead - 0.45) * 0.65, 0.42, 0.72)
          : clamp(turnAhead * 0.55, 0.22, 0.55);
        xNav = xNav !== null
          ? clamp(xNav * (1.0 - farBlend) + farSteer * farBlend, -1.0, 1.0)
          : clamp(farSteer * farBlend, -1.0, 1.0);
      }
    }

    // v173-vehicle-frame-depth (#1419/#1420/#1421): When car nose points outside camera FOV (`!carHeadingDepthValid`
    // or `arrowFacingCamera`), camera-center depth has ZERO reference value for forward clearance!
    // Steer cleanly along minimap GPS (`xNav`) at cautious throttle (`r2 <= 0.30, l2 = 0`) while GTA's chase cam
    // naturally swings forward behind the car nose until `|arrowHeadingDeg| <= 22°` restores valid forward depth!
    if (vfd.depthInvalidOutOfFov) {
      let oofLx = xNav !== null ? clamp(xNav * corridorSteerGain, -maxSteer, maxSteer) : 0.0;
      if (hasEgoField && egoSpeed > egoHighSpeedThresh && typeof highSpeedCapFn === "function") {
        const oofCap = highSpeedCapFn(egoSpeed, egoHighSpeedThresh);
        oofLx = clamp(oofLx, -oofCap, oofCap);
      }
      const oofR2 = clamp(Math.min(corridorCruiseR2, 0.30), 0.22, 0.30);
      return {
        lx: oofLx,
        ly: 0,
        rx: 0,
        ry: 0,
        r2: oofR2,
        l2: 0.0,
        buttons: [],
        stage: "driving",
      };
    }

    // 2. Depth 9 bins (vehicle-frame rotated when trusted, graceful fallback from upperHoodLCR [uL, uC, uR])
    const D = new Array(9);
    const hasDepth9 = Array.isArray(depthSrc) && depthSrc.length === 9;
    for (let i = 0; i < 9; i++) {
      if (hasDepth9 && Number.isFinite(Number(depthSrc[i]))) {
        D[i] = clamp(Number(depthSrc[i]), 0.0, 1.0);
      } else {
        const xi = CORRIDOR_X[i];
        const t = xi <= 0.0 ? (xi + 0.88) / 0.88 : xi / 0.88;
        D[i] = xi <= 0.0
          ? clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0)
          : clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
      }
    }

    // 2b. User High-Priority Driving Audit (#482): 1-Bin Vehicle-Width Depth Safety Inflation
    //     Any close oncoming vehicle/pillar bin (D[j] < 0.45, strictly visible!) casts a +0.12 lateral buffer onto immediate neighbors j-1 & j+1
    //     so the corridor planner steers a FULL lane width around oncoming cars instead of aiming at bin j±1 and sideswiping!
    const DInfl = new Array(9);
    for (let i = 0; i < 9; i++) {
      let di = D[i];
      if (i > 0 && (!binVis || binVis[i - 1] !== false) && D[i - 1] < 0.45) di = Math.min(di, D[i - 1] + 0.12);
      if (i < 8 && (!binVis || binVis[i + 1] !== false) && D[i + 1] < 0.45) di = Math.min(di, D[i + 1] + 0.12);
      DInfl[i] = di;
    }

    // 3. Road segmentation 9 bins (vehicle-frame rotated when trusted, graceful fallback from roadCenterX + roadFrac)
    const R = new Array(9);
    const hasRoad9 = Array.isArray(roadSrc) && roadSrc.length === 9;
    const roadCx = Number.isFinite(Number(obs.roadCenterX)) ? clamp(Number(obs.roadCenterX), -1.0, 1.0) : 0.0;
    const roadFracVal = Number(obs.roadFrac);
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0)
      ? clamp(roadFracVal * 2.0, 0.35, 1.0)
      : 0.65;
    for (let i = 0; i < 9; i++) {
      if (hasRoad9 && Number.isFinite(Number(roadSrc[i]))) {
        R[i] = clamp(Number(roadSrc[i]), 0.0, 1.0);
      } else {
        const dx = CORRIDOR_X[i] - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      }
    }

    // 3a. Pit Stop 46 (#665 User Directive — Thin-Pole / Concrete-Pillar Depth + RoadSeg Repulsion):
    //     Detects utility poles & concrete pillars via:
    //       (1) Localized depth-notch vs immediate neighbors (`nbrD - D[i] >= 0.14 && D[i] < 0.62 && (!hasRoad9 || R[i] < 0.35)`),
    //       (2) Non-road close obstacle bin adjacent to paved asphalt (`hasRoad9 && R[i] < 0.25 && D[i] < 0.58`),
    //       (3) Stage-2 native Swift `poleSrc` (`carPoleProx9`/`poleProx9` >= 0.65) & `pilCenterVfd` (`carPillarCenterProx`/`pillarCenterProx` >= 0.68).
    //     Repels bin `i` AND its car-width neighbors `i±1` so the car steers a full vehicle width clear of poles & pillars!
    const poleRisk = new Array(9).fill(0.0);
    const hasPoleProx9 = Array.isArray(poleSrc) && poleSrc.length === 9;
    for (let i = 0; i < 9; i++) {
      if (binVis && binVis[i] === false) continue;
      let pr = 0.0;
      if (hasDepth9) {
        const leftD = (i > 0 && (!binVis || binVis[i - 1] !== false)) ? D[i - 1] : D[i];
        const rightD = (i < 8 && (!binVis || binVis[i + 1] !== false)) ? D[i + 1] : D[i];
        const nbrMaxD = Math.max(leftD, rightD);
        const nonRoadBin = !hasRoad9 || R[i] < 0.35;
        if (nonRoadBin && D[i] < 0.62 && (nbrMaxD - D[i]) >= 0.14) {
          pr = Math.max(pr, clamp((0.68 - D[i]) / 0.35, 0.55, 1.0));
        }
      }
      if (hasRoad9 && R[i] < 0.25 && D[i] < 0.58) {
        const adjAsphalt = (i > 0 && (!binVis || binVis[i - 1] !== false) && R[i - 1] >= 0.35) ||
          (i < 8 && (!binVis || binVis[i + 1] !== false) && R[i + 1] >= 0.35);
        if (adjAsphalt) {
          pr = Math.max(pr, clamp((0.62 - D[i]) / 0.32, 0.45, 0.90));
        }
      }
      if (hasPoleProx9 && Number.isFinite(Number(poleSrc[i])) && Number(poleSrc[i]) >= 0.65) {
        pr = Math.max(pr, clamp((Number(poleSrc[i]) - 0.55) / 0.35, 0.65, 1.0));
      }
      poleRisk[i] = pr;
    }
    if (pilCenterVfd >= 0.68) {
      poleRisk[4] = Math.max(poleRisk[4], clamp((pilCenterVfd - 0.55) / 0.35, 0.70, 1.0));
    }
    const polePenaltyMult = new Array(9).fill(1.0);
    let maxCenterPoleRisk = Math.max(poleRisk[3], poleRisk[4], poleRisk[5]);
    for (let i = 0; i < 9; i++) {
      if (poleRisk[i] >= 0.45) {
        polePenaltyMult[i] = Math.min(polePenaltyMult[i], Math.max(0.05, 1.0 - 0.88 * poleRisk[i]));
        if (poleRisk[i] >= 0.65) {
          const nbrMult = Math.max(0.32, 1.0 - 0.55 * poleRisk[i]);
          if (i > 0) polePenaltyMult[i - 1] = Math.min(polePenaltyMult[i - 1], nbrMult);
          if (i < 8) polePenaltyMult[i + 1] = Math.min(polePenaltyMult[i + 1], nbrMult);
        }
      }
    }

    // 3b. Minimap <-> 3D Sync Feasibility Gate (#355 empirical calibration + #482 User Driving Audit):
    //     Softened sync-gate floor (0.25) prevents a single passing car on the turn side from wiping out GPS turn authority,
    //     while clear 3D cross-streets (`feas >= 0.36`) elevate nav authority to `>= 0.72`!
    //     v138-pit163 (#1129 E163 c06/c07 4-min night circling): Compute `maxRoad9Pre` first so pitch-black
    //     nighttime RoadSemSeg dropouts (`maxRoad9Pre < 0.08`, ALL 9 bins dark — NOT a fence next to bright asphalt!)
    //     never trip `zeroAsphaltTurnSide` (`0.12` clamp) when 3D depth on the turn side is wide open!
    let maxRoad9Pre = 0.0;
    if (hasRoad9) {
      for (let i = 0; i < 9; i++) {
        if (R[i] > maxRoad9Pre) maxRoad9Pre = R[i];
      }
    }
    const nightRoadSegBlind = Boolean(hasRoad9 && maxRoad9Pre < 0.08);
    let wNavEff = wNav;
    let syncScore = 1.0;
    let turnSideFeas = 1.0;
    let turnSideZeroAsphalt = false;
    let fovBlind90TurnOverride = false;
    let fovBlind90TurnDir = 0.0;
    let nightBlindCornerCommit = false;
    let nightBlindCornerDir = 0.0;
    let openDepth90AlleyConfirmed = false;
    let singleCone90CornerHold = false;
    let singleCone90TurnDir = 0.0;
    if (xNav !== null && Math.abs(xNav) >= 0.28 && (hasRoad9 || hasDepth9)) {
      let feas = 0.0;
      let maxTurnSideR = 0.0;
      let maxTurnSideDPre = 0.0;
      for (let j = 0; j < 9; j++) {
        const onTurnSide = xNav < 0 ? (j <= 3) : (j >= 5);
        if (!onTurnSide) continue;
        if (hasRoad9 && R[j] > maxTurnSideR) maxTurnSideR = R[j];
        if (D[j] > maxTurnSideDPre) maxTurnSideDPre = D[j];
        const dj = D[j] >= minBinClearance ? D[j] : 0.0;
        const rj = (hasRoad9 && !nightRoadSegBlind) ? clamp(R[j] * 1.6, 0.0, 1.0) : 1.0;
        const dn = CORRIDOR_X[j] - xNav;
        const prox = Math.exp(-(dn * dn) / (2.0 * 0.45 * 0.45));
        const fj = dj * rj * prox;
        if (fj > feas) feas = fj;
      }
      turnSideFeas = feas;
      turnSideZeroAsphalt = Boolean(hasRoad9 && !nightRoadSegBlind && maxTurnSideR < 0.12);
      syncScore = 0.55 * clamp(1.0 - Math.abs(xNav - roadCx) / 1.10, 0.0, 1.0) + 0.45 * clamp(feas, 0.0, 1.0);
      if (feas < 0.32 && syncScore < 0.68) {
        // Pit Stop 13 Fix (Epoch 13 c04 t=30s/45s fence & bush off-road drift):
        // When `corridorRoad9` proves ZERO asphalt on the turn side (`maxTurnSideR < 0.12`) while bright asphalt exists
        // elsewhere (`!nightRoadSegBlind`), keep TURN_PRELOAD strict (`0.12`) so the car stays off fences/bushes!
        // When real cross-street asphalt IS visible (`maxTurnSideR >= 0.12`) or night RoadSemSeg is blind on open depth,
        // keep the softened `0.25` floor!
        const zeroAsphaltTurnSide = hasRoad9 && !nightRoadSegBlind && maxTurnSideR < 0.12;
        wNavEff = (zeroAsphaltTurnSide || syncScore < 0.35)
          ? Math.min(wNav, zeroAsphaltTurnSide ? 0.12 : 0.25)
          : wNav * (0.35 + 0.65 * clamp(feas / 0.32, 0.0, 1.0));
      } else if (feas >= 0.36 && Math.abs(xNav) >= 0.38) {
        // Pit Stop 9 + #482 Driving Audit: clear 3D cross-street opening (`feas >= 0.36`) gets dominant GPS authority (>= 0.72)
        wNavEff = Math.max(wNav, 0.72);
      }
      // Pit Stop 32 (#595 Fix A — c02 0.17 mi `左轉 0 英尺 ↰` & c05 0.15 mi Pay 'n' Spray turn overshoot):
      // When high-confidence Mint-Cyan GPS commands an active >= 0.42 intersection turn AND front is not wall-blocked
      // (`uC >= 0.32`) AND turn-side has genuine asphalt (or pitch-black night open depth `nightRoadSegBlind && maxTurnSideDPre >= 0.55`),
      // guarantee strong turn authority (`wNavEff >= 0.65`) and soften straight-ahead center pull so wide avenues
      // cannot overpower the narrow Pay 'n' Spray turn!
      const rawSteerUrgent = gpsWrapGlitchHeld
        ? nearSteer
        : ((obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
          ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
          : null);
      const zeroAsphaltTurnSideUrgent = hasRoad9 && !(nightRoadSegBlind && maxTurnSideDPre >= 0.55) && maxTurnSideR < 0.12;
      // Pit Stop 50 (#686 c05_70s 215ft/0.10mi `左轉 0 英尺 ↰` FOV-blind 90° cross-street breakthrough!):
      // A 90° cross-street lies outside the camera's ±35° horizontal FOV until the car swings its nose!
      // When Stage-2 Dual-Band Mint-Cyan GPS confirms a rock-solid 90° turn (`minimapGpsConf >= 0.55`,
      // `minimapTurnAhead >= 0.65`, and `|navSteer| >= 0.50 || |farSteer| >= 0.55`) with open front (`uC >= 0.30`)
      // and NO concrete highway barrier / close pole on the turn side (`turnSidePoleMax < 0.78 && turnSideMaxD >= 0.38`),
      // bypass `zeroAsphaltTurnSide` so the car swings cleanly into the 90° Pay 'n' Spray street!
      const turnDir90 = (rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.35)
        ? rawSteerUrgent
        : (farSteer !== null ? farSteer : xNav);
      let turnSidePoleMax = 0.0;
      let turnSideMaxD = 0.0;
      let turnSideMinD = 1.0;
      const innerTurnBin = turnDir90 < 0 ? 2 : 6;
      const turnSideInnerD = (!binVis || binVis[innerTurnBin] !== false) ? D[innerTurnBin] : 0.0;
      const turnSideInnerPole = (hasPoleProx9 && (!binVis || binVis[innerTurnBin] !== false) && Number.isFinite(Number(poleSrc[innerTurnBin])))
        ? Number(poleSrc[innerTurnBin])
        : 0.0;
      for (let j = 0; j < 9; j++) {
        if (binVis && binVis[j] === false) continue;
        const onTurn = turnDir90 < 0 ? (j <= 2) : (j >= 6);
        if (!onTurn) continue;
        if (hasPoleProx9 && Number.isFinite(Number(poleSrc[j])) && Number(poleSrc[j]) > turnSidePoleMax) {
          turnSidePoleMax = Number(poleSrc[j]);
        }
        if (D[j] > turnSideMaxD) turnSideMaxD = D[j];
        if (D[j] < turnSideMinD) turnSideMinD = D[j];
      }
      const swRisk90 = (obs.lane && typeof obs.lane === "object") ? (Number(obs.lane.onSidewalkRisk) || 0.0) : 0.0;
      fovBlind90TurnOverride = Boolean(
        !farOnlyHoldStraight &&
        minimapConf >= 0.55 &&
        turnAhead >= 0.65 &&
        ((rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.50) || (!hasNearSteer && farSteer !== null && Math.abs(farSteer) >= 0.55)) &&
        uC >= 0.30 &&
        swRisk90 < 0.30 &&
        turnSidePoleMax < 0.78 &&
        turnSideMaxD >= 0.38
      );
      fovBlind90TurnDir = turnDir90;
      // v183-sharp-90deg-turn-commit-cure (E213 c10 f=3755..3790 & c21 f=1050..1125):
      // (1) Open-depth 90° cross-street/alley: unmistakable 90° GPS turn (`trn>=0.90, |nav|>=0.85, |near|>=0.38`)
      //     with ALL 3 turn-side depth bins physically open (`turnSideMinD>=0.44, turnSidePoleMax<0.72`, unlike
      //     Pit Stop 82(b)'s closed sidewalk building wall where `D[8]=0.25<0.44, nav=0.68, trn=0.85`).
      // (2) Single outer construction cone/curb right before the 90° alley mouth (`c21 f=1050..1075`): inner turn-side
      //     bin is open (`turnSideInnerD>=0.44 && turnSideInnerPole<0.65`, unlike Pit Stop 50(b)'s solid highway
      //     barrier where ALL 3 bins have `poleProx>=0.82`) -> hold turn-side readiness instead of yanking `-0.42` opposite!
      openDepth90AlleyConfirmed = Boolean(
        fovBlind90TurnOverride &&
        turnAhead >= 0.90 &&
        rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.85 &&
        nearSteer !== null && Math.abs(nearSteer) >= 0.25 &&
        turnSideMinD >= 0.44 &&
        turnSidePoleMax < 0.72
      );
      singleCone90CornerHold = Boolean(
        !farOnlyHoldStraight &&
        !openDepth90AlleyConfirmed &&
        minimapConf >= 0.65 &&
        turnAhead >= 0.90 &&
        rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.85 &&
        nearSteer !== null && Math.abs(nearSteer) >= 0.25 &&
        uC >= 0.45 &&
        swRisk90 < 0.30 &&
        turnSideInnerD >= 0.40 &&
        turnSideInnerPole < 0.65
      );
      singleCone90TurnDir = turnDir90;
      // v159-pit186 (#1276 E186 c07 f=3382..3418 505ft `左轉 0 英尺` nighttime zero-road intersection understeer cure!):
      // When nighttime RoadSemSeg is blind (`nightRoadSegBlind`, all 9 bins < 0.08) with rock-solid Mint-Cyan GPS
      // (`minimapConf >= 0.70`, `turnAhead >= 0.45`, `|nearSteer| >= 0.40`), wide open turn-side depth (`>= 0.65`),
      // clear front (`uC >= 0.45`), and zero sidewalk/pole risk (`swRisk90 < 0.30`, `turnSidePoleMax < 0.78`),
      // commit decisive corner turn-in (`wNavEff >= 0.82`) instead of letting straight-ahead `d9[4]=0.85` crush `lx` to `-0.20`!
      nightBlindCornerCommit = Boolean(
        nightRoadSegBlind &&
        !farOnlyHoldStraight &&
        minimapConf >= 0.70 &&
        uC >= 0.45 &&
        turnSideMaxD >= 0.65 &&
        swRisk90 < 0.30 &&
        turnSidePoleMax < 0.78 &&
        turnAhead >= 0.45 &&
        nearSteer !== null &&
        Math.abs(nearSteer) >= 0.40
      );
      nightBlindCornerDir = nearSteer !== null ? nearSteer : turnDir90;
      if (fovBlind90TurnOverride) {
        turnSideZeroAsphalt = false;
        wNavEff = Math.max(wNavEff, 0.85);
      } else if (nightBlindCornerCommit) {
        turnSideZeroAsphalt = false;
        wNavEff = Math.max(wNavEff, 0.82);
      } else if (minimapConf >= 0.45 && rawSteerUrgent !== null && Math.abs(rawSteerUrgent) >= 0.38 && uC >= 0.32 && !zeroAsphaltTurnSideUrgent) {
        const highUrgentW = (Math.abs(rawSteerUrgent) >= 0.55 && turnAhead >= 0.70) ? 0.80 : (Math.abs(rawSteerUrgent) >= 0.55 ? 0.75 : 0.65);
        wNavEff = Math.max(wNavEff, highUrgentW);
      }
      if (earlyFarTurnActive && !turnSideZeroAsphalt && uC >= 0.32) {
        wNavEff = Math.max(wNavEff, turnAhead >= 0.45 ? 0.68 : 0.60);
      }
      if (Boolean(obs.gpsUturnNeeded) && minimapConf >= 0.35) {
        wNavEff = Math.max(wNavEff, 0.80);
      }
    }

    // Pit Stop 13b (#498 1b) + Pit Stop 36 (#614 c08 wet-asphalt median recovery) + v138-pit163 (#1129 E163 c06/c07):
    // On wide SUVs/pickups (`冒險家 野牛`), the vehicle's own roof/cab occludes center column `R[4] = 0.0` even while
    // cruising right down a multi-lane road with open center depth (`D[4] >= 0.65`, no pole notch!) and asphalt visible
    // on BOTH sides (`leftMax >= 0.20 && rightMax >= 0.20`)! During an active Mint-Cyan GPS turn (`|xNav| >= 0.40`),
    // NEVER mistake ego-roof `R[4]=0` occlusion for a one-sided shoulder/median — otherwise `wNavEff` drops to `0.18`!
    let maxRoad9 = maxRoad9Pre;
    const bothSidesAsphalt = hasRoad9 && (Math.max(R[0], R[1], R[2], R[3]) >= 0.20) && (Math.max(R[5], R[6], R[7], R[8]) >= 0.20);
    const egoRoofOccludesBin4ForTurn = Boolean(
      hasRoad9 &&
      R[4] < 0.20 &&
      bothSidesAsphalt &&
      D[4] >= 0.65 &&
      pilCenterVfd < 0.50 &&
      minimapConf >= 0.45 &&
      xNav !== null &&
      Math.abs(xNav) >= 0.40 &&
      !Boolean(obs.gpsUturnNeeded)
    );
    const leftEdgePoleMax = hasPoleProx9
      ? Math.max((!binVis || binVis[0] !== false) ? (Number(poleSrc[0]) || 0) : 0, (!binVis || binVis[1] !== false) ? (Number(poleSrc[1]) || 0) : 0)
      : 0;
    const rightEdgePoleMax = hasPoleProx9
      ? Math.max((!binVis || binVis[7] !== false) ? (Number(poleSrc[7]) || 0) : 0, (!binVis || binVis[8] !== false) ? (Number(poleSrc[8]) || 0) : 0)
      : 0;
    const leftRoadMax = hasRoad9 ? Math.max(R[0], R[1], R[2]) : 0;
    const rightRoadMax = hasRoad9 ? Math.max(R[6], R[7], R[8]) : 0;
    const centerRoadAvg = hasRoad9 ? ((R[3] + R[4] + R[5]) / 3.0) : 1.0;
    const destInMinimapPre = Boolean(obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true);
    const fovBlind90Active = fovBlind90TurnOverride;
    const fovBlind90Dir = fovBlind90TurnDir;
    const nightBlindCornerActive = nightBlindCornerCommit;
    // Pit Stop 82 (#830) + v183-sharp-90deg-turn-commit-cure: Evaluate zero-asphalt curb veto BEFORE `roadRecoveryMode`
    // so an authorized open-depth 90° intersection turn (`openDepth90AlleyConfirmed` or genuine `fovBlind90Active`) is
    // NEVER clobbered back down to `wNavEff = 0.18` by ego-roof `R[4]=0` `medianRoadRecovery`, while Pit Stop 82(b)'s
    // closed sidewalk wall (`D[8]=0.25`, `openDepth90AlleyConfirmed=false`) stays 100% protected!
    const fov90BlockedByZeroAsphaltCurb = Boolean(
      fovBlind90Active && !destInMinimapPre && !openDepth90AlleyConfirmed && centerRoadAvg < 0.25 && (
        (fovBlind90Dir > 0 && rightRoadMax < 0.05 && leftRoadMax >= 0.35) ||
        (fovBlind90Dir < 0 && leftRoadMax < 0.05 && rightRoadMax >= 0.35)
      )
    );
    const activeAuthorized90Turn = Boolean((fovBlind90Active && !fov90BlockedByZeroAsphaltCurb) || nightBlindCornerActive);
    if (hasRoad9) {
      if (maxRoad9 >= 0.35 && R[4] < 0.20 && !egoRoofOccludesBin4ForTurn && !activeAuthorized90Turn && !Boolean(obs.gpsUturnNeeded)) {
        wNavEff = Math.min(wNavEff, 0.22);
      }
    }
    const medianRoadRecovery = Boolean(
      hasRoad9 &&
      maxRoad9 >= 0.25 &&
      R[4] < 0.15 &&
      !egoRoofOccludesBin4ForTurn &&
      !activeAuthorized90Turn &&
      !Boolean(obs.gpsUturnNeeded)
    );
    // Pit Stop 55 (#708 Epoch 55 c03/c04 drawbridge raised pedestrian sidewalk chute guard):
    // When squeezed between concrete parapets/railings on BOTH outer edges (`poleProx9 >= 0.60` left & right)
    // with low concrete center roadSeg (`centerRoadAvg < 0.30`) while wide asphalt (`>= 0.45`, diff >= 0.22)
    // is visible directly to one side, treat as off-road recovery and bias cleanly back onto the roadway!
    const narrowSidewalkChute = Boolean(
      hasPoleProx9 &&
      hasRoad9 &&
      leftEdgePoleMax >= 0.60 &&
      rightEdgePoleMax >= 0.60 &&
      centerRoadAvg < 0.30 &&
      Math.max(leftRoadMax, rightRoadMax) >= 0.45 &&
      Math.abs(leftRoadMax - rightRoadMax) >= 0.22 &&
      !Boolean(obs.gpsUturnNeeded)
    );
    const roadRecoveryMode = medianRoadRecovery || narrowSidewalkChute;
    if (roadRecoveryMode) {
      wNavEff = Math.min(wNavEff, 0.18);
    }

    // 4. Score all 9 bins with width-inflated depth safety gate DInfl(i) < minBinClearance => D_eff(i) = 0
    //    and Pit Stop 46 car-width pole/pillar repulsion (`polePenaltyMult[i]`).
    const sharpGpsKernel = (!roadRecoveryMode && wNavEff >= 0.65 && xNav !== null && Math.abs(xNav) >= 0.38);
    const wRoadEff = activeAuthorized90Turn ? (wRoad * 0.30) : (roadRecoveryMode ? Math.max(wRoad, 0.82) : wRoad);
    const wRoadNoNavEff = roadRecoveryMode ? Math.max(wRoadNoNav, 0.88) : wRoadNoNav;
    const wCenterEff = activeAuthorized90Turn ? (wCenter * 0.20) : (roadRecoveryMode ? (wCenter * 0.25) : (sharpGpsKernel ? (wCenter * 0.35) : wCenter));
    const wCenterNoNavEff = roadRecoveryMode ? (wCenterNoNav * 0.25) : wCenterNoNav;
    const navSigmaSq2 = sharpGpsKernel ? (2.0 * 0.24 * 0.24) : (2.0 * 0.35 * 0.35);
    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    let maxRawDepthIdx = 4;
    let maxRawDepth = -1.0;

    // Stage-5 bin-level traffic repulsion (`obs.traffic.vehProx9`) + double-yellow centerline oncoming penalty (`obs.lane`):
    const laneS5Pre = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
    const trafficS5Pre = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const hasVehProx9S5 = Boolean(trafficS5Pre && Array.isArray(trafficS5Pre.vehProx9) && trafficS5Pre.vehProx9.length === 9);
    // v163-pit190 (#1306 E190 c06 f=1924..1936): A center double-yellow divider is NEVER at the far right edge
    // (`yellowLineX > 0.45` is a right-hand painted yellow curb — NEVER penalize bins 0..7 or steer FURTHER right over it!).
    const yellowActivePre = Boolean(
      laneS5Pre &&
      (Number(laneS5Pre.yellowConf) || 0) >= 0.18 &&
      laneS5Pre.yellowLineX !== undefined && laneS5Pre.yellowLineX !== null && Number.isFinite(Number(laneS5Pre.yellowLineX)) &&
      Number(laneS5Pre.yellowLineX) <= 0.45
    );
    const yellowXPre = yellowActivePre ? clamp(Number(laneS5Pre.yellowLineX), -1.0, 1.0) : -1.0;
    const intentionalLeftGpsTurnPre = Boolean(minimapConf >= 0.45 && xNav !== null && xNav <= -0.45);
    const stage5BinMult = new Array(9).fill(1.0);
    for (let i = 0; i < 9; i++) {
      // v108-user-driving-polish (#941 Item 5): Begin bin-level repulsion earlier at `vehProx9[i] >= 0.48` (was 0.60)!
      if (hasVehProx9S5 && Number.isFinite(Number(trafficS5Pre.vehProx9[i])) && Number(trafficS5Pre.vehProx9[i]) >= 0.48) {
        const vp = clamp(Number(trafficS5Pre.vehProx9[i]), 0.0, 1.0);
        stage5BinMult[i] *= Math.max(0.14, 1.0 - 0.85 * ((vp - 0.42) / 0.58));
      }
      if (yellowActivePre && !intentionalLeftGpsTurnPre && CORRIDOR_X[i] < (yellowXPre + 0.06)) {
        stage5BinMult[i] *= 0.30;
      }
    }

    for (let i = 0; i < 9; i++) {
      if (binVis && binVis[i] === false) {
        scores[i] = 0.0;
        continue;
      }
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
          // Pit Stop 146 (#1052 v126-pit146): Apply subtle +0.08 keep-right bias ONLY when centered on asphalt;
          // use neutral 0.0 when off-center/off-road so no-GPS driving never nudges itself over the right yellow curb!
          const noNavCenterX = (!roadRecoveryMode && (!hasRoad9 || R[4] >= 0.25)) ? 0.08 : 0.0;
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi - noNavCenterX));
          sc = dEff * (wRoadNoNavEff * R[i] + wCenterNoNavEff * ci);
        }
        sc *= polePenaltyMult[i] * stage5BinMult[i];
      }
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }

    // Pit Stop 107 (#926 v106-pit107 F1 Control Dynamics — Bin-Selection Hysteresis)
    // + v204 Cure #2 (#1891 SELL #7 corridor anti-flip smoothing):
    // Eliminate hard argmax bin-hopping jitter by giving a `+10%` score bonus to `prevBestIdx` whenever it
    // remains safe (`scores[prevBestIdx] > 0.0`), plus a `+3.5%` same-side tie-break bonus so `0.01` score
    // jitter across symmetric left/right bins NEVER flips steering sign!
    const dynStateC = (params && params._steerDynState && typeof params._steerDynState === "object")
      ? params._steerDynState
      : null;
    if (dynStateC && Number.isInteger(dynStateC.prevBestIdx) && dynStateC.prevBestIdx >= 0 && dynStateC.prevBestIdx < 9 && scores[dynStateC.prevBestIdx] > 0.0) {
      scores[dynStateC.prevBestIdx] *= 1.10;
      const prevBinSide = dynStateC.prevBestIdx < 4 ? -1 : (dynStateC.prevBestIdx > 4 ? 1 : 0);
      if (prevBinSide !== 0) {
        for (let si = 0; si < 9; si++) {
          const curBinSide = si < 4 ? -1 : (si > 4 ? 1 : 0);
          if (curBinSide === prevBinSide && si !== dynStateC.prevBestIdx && scores[si] > 0.0) {
            scores[si] *= 1.035;
          }
        }
      }
      bestScore = -1.0;
      for (let i = 0; i < 9; i++) {
        if (scores[i] > bestScore) {
          bestScore = scores[i];
          bestIdx = i;
        }
      }
    }
    if (dynStateC) {
      dynStateC.prevBestIdx = bestScore > 0.0 ? bestIdx : maxRawDepthIdx;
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

    // v163-pit190 (#1306 E190 c06 f=1915..1950 & f=2850..2950 night overpass exit sidewalk mount cure!):
    // When nighttime ego-SUV roof occludes `R[4] < 0.10` while streetlit sidewalk/plaza concrete on ONE side
    // pulls `xStar` OPPOSITE to rock-solid live Dual-Band Mint-Cyan GPS (`minimapConf >= 0.70`, explicit
    // `farSteer` opposing `xStar`, `bothSidesAsphalt || maxRoad <= 0.70`, GPS-side depth >= 0.60, no pole,
    // clear front `uC >= 0.45`, low sidewalk risk), trust live GPS (`0.85`) over the opposing concrete!
    // Strictly preserves Pit Stop 13b (`farSteer === null`, `rightRoadMax=0.85`, `!bothSidesAsphalt`) & E145 c06 (`gps=0`).
    const laneCurbRef = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
    const swRiskNightGps = laneCurbRef ? (Number(laneCurbRef.onSidewalkRisk) || 0.0) : 0.0;
    const maxSideRoadNight = Math.max(leftRoadMax, rightRoadMax);
    if (
      hasRoad9 &&
      !destInMinimapPre &&
      !fovBlind90Active &&
      !nightBlindCornerActive &&
      !Boolean(obs.gpsUturnNeeded) &&
      minimapConf >= 0.70 &&
      R[4] < 0.10 &&
      uC >= 0.45 &&
      swRiskNightGps < 0.30 &&
      Math.abs(xStar) >= 0.25 &&
      farSteer !== null &&
      (farSteer * xStar) < -0.05 &&
      (bothSidesAsphalt || maxSideRoadNight <= 0.70)
    ) {
      const gpsGuideX = (xNav !== null)
        ? clamp(0.40 * xNav + 0.60 * farSteer, -1.0, 1.0)
        : farSteer;
      let gpsSideDepthMax = 0.0;
      let gpsSidePoleMax = 0.0;
      for (let gj = 0; gj < 9; gj++) {
        const onGpsSide = gpsGuideX < 0 ? (gj <= 2) : (gj >= 6);
        if (!onGpsSide) continue;
        if (D[gj] > gpsSideDepthMax) gpsSideDepthMax = D[gj];
        if (hasPoleProx9 && Number.isFinite(Number(obs.poleProx9[gj])) && Number(obs.poleProx9[gj]) > gpsSidePoleMax) {
          gpsSidePoleMax = Number(obs.poleProx9[gj]);
        }
      }
      if (gpsSideDepthMax >= 0.60 && gpsSidePoleMax < 0.75) {
        xStar = clamp(0.10 * xStar + 0.90 * gpsGuideX, -1.0, 1.0);
      }
    }

    let lx = clamp(xStar * corridorSteerGain, -maxSteer, maxSteer);
    // Pit Stop 55 (#708): Narrow bridge sidewalk chute — ensure decisive steering back onto wide adjacent asphalt!
    if (narrowSidewalkChute) {
      const chuteAsphaltSign = leftRoadMax > rightRoadMax ? -1.0 : 1.0;
      if (lx * chuteAsphaltSign < 0.35) {
        lx = clamp(chuteAsphaltSign * 0.48, -maxSteer, maxSteer);
      }
    }
    // Pit Stop 146 (#1052 v126-pit146 E145 c06 no-GPS yellow-curb sidewalk drift cure):
    // When center road is gone (`centerRoadAvg < 0.18 && R[4] < 0.10`) while strong asymmetric asphalt lies
    // clearly on ONE side (`max(leftRoadMax, rightRoadMax) >= 0.45 && |leftRoadMax - rightRoadMax| >= 0.30`)
    // with open depth/hood on the asphalt side (and NOT fighting an intentional 90° GPS turn or garage homing):
    // commit smooth, authoritative curb-return steer (`|lx| >= 0.56..0.64`) so the vehicle climbs cleanly back
    // over the yellow curb into the asphalt lane instead of scraping at `-0.33` into palm trees!
    const laneConfCurbRef = laneCurbRef ? (Number(laneCurbRef.laneConf) || 0.0) : 0.0;
    const rightLaneXCurbRef = (laneCurbRef && laneCurbRef.rightLaneX !== undefined && laneCurbRef.rightLaneX !== null && Number.isFinite(Number(laneCurbRef.rightLaneX)))
      ? clamp(Number(laneCurbRef.rightLaneX), -1.0, 1.0)
      : 0.0;
    const curbAsphaltSign = leftRoadMax > rightRoadMax ? -1.0 : 1.0;
    const asphaltSideAsym = Math.abs(leftRoadMax - rightRoadMax);
    // v163-pit190 (#1306 E190 c06 f=1915..1950 & f=2850..2950): When high-confidence Mint-Cyan GPS (`>=0.55`) is live,
    // NEVER let `oneSidedCurbDriftRecovery` force a hard ±0.58..0.64 pull OPPOSITE to live GPS `xNav`/`farSteer`/`rawNav`
    // (or right onto streetlit sidewalk concrete when `farSteer <= 0.05 && nearSteer <= 0.35`)! Preserves E145 c06 (`gps=0`).
    const rawNavCurb = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    const gpsOpposesCurbReturn = Boolean(
      (xNav !== null && Math.abs(xNav) >= 0.50 && (xNav * curbAsphaltSign) < 0) ||
      (minimapConf >= 0.55 && (
        (xNav !== null && (xNav * curbAsphaltSign) <= -0.10) ||
        (farSteer !== null && (farSteer * curbAsphaltSign) <= -0.18) ||
        (rawNavCurb !== null && (rawNavCurb * curbAsphaltSign) <= -0.08) ||
        (curbAsphaltSign > 0 && farSteer !== null && farSteer <= 0.05 && (nearSteer === null || nearSteer <= 0.35))
      ))
    );
    const oneSidedCurbDriftRecovery = Boolean(
      hasRoad9 &&
      !destInMinimapPre &&
      !fovBlind90Active &&
      !gpsOpposesCurbReturn &&
      !Boolean(obs.gpsUturnNeeded) &&
      centerRoadAvg < 0.18 &&
      R[4] < 0.10 &&
      Math.max(leftRoadMax, rightRoadMax) >= 0.45 &&
      asphaltSideAsym >= 0.30
    );
    const curbAsphaltSideDepth = curbAsphaltSign < 0 ? Math.max(D[0], D[1], D[2]) : Math.max(D[6], D[7], D[8]);
    const curbAsphaltSideHood = curbAsphaltSign < 0 ? uL : uR;
    if (oneSidedCurbDriftRecovery && curbAsphaltSideDepth >= 0.50 && curbAsphaltSideHood >= 0.45) {
      let curbReturnFloor = clamp(0.56 + (asphaltSideAsym - 0.30) * 0.20, 0.56, 0.64);
      if (laneConfCurbRef >= 0.55 && (rightLaneXCurbRef * curbAsphaltSign) >= 0.35) {
        curbReturnFloor = Math.max(curbReturnFloor, 0.58);
      }
      if (lx * curbAsphaltSign < curbReturnFloor) {
        lx = clamp(curbAsphaltSign * curbReturnFloor, -maxSteer, maxSteer);
      }
    }
    // Pit Stop 50 (#686) + Pit Stop 82 (#830 E82 c05 t=65.5s `192 ft` DOWNTOWN CITY CAFE sidewalk drift cure)
    // + v183-sharp-90deg-turn-commit-cure (E213 c10 & c21 90° Pay 'n' Spray intersection commit & single-cone hold):
    if (fovBlind90Active && !fov90BlockedByZeroAsphaltCurb && Math.abs(fovBlind90Dir) >= 0.35) {
      const turnSign90 = fovBlind90Dir >= 0 ? 1.0 : -1.0;
      const targetLock = clamp(Math.max(Math.abs(lx), 0.72), 0.68, Math.min(maxSteer, 0.88));
      lx = turnSign90 * targetLock;
    } else if (nightBlindCornerActive && Math.abs(nightBlindCornerDir) >= 0.40) {
      const turnSignNight = nightBlindCornerDir >= 0 ? 1.0 : -1.0;
      const nightCornerLock = clamp(Math.max(Math.abs(lx), Math.abs(nightBlindCornerDir) * 1.35), 0.58, Math.min(maxSteer, 0.72));
      lx = turnSignNight * nightCornerLock;
    } else if (singleCone90CornerHold && Math.abs(singleCone90TurnDir) >= 0.35) {
      // Passing a single outer construction cone right before a 90° Pay 'n' Spray mouth (`c21 f=1050..1075`):
      // NEVER let ego-roof `R[4]=0` yank `-0.42` opposite into the left lane — hold gentle turn-side readiness (`>=0.24`)!
      const coneTurnSign = singleCone90TurnDir >= 0 ? 1.0 : -1.0;
      if (lx * coneTurnSign < 0.24) {
        lx = clamp(coneTurnSign * 0.24, -maxSteer, maxSteer);
      }
    }
    // Pit Stop 82 (#830 E82 c05 t=58.0..59.1s `左轉 82 ft`): When GPS demands a strong near turn (`|nearSteer| >= 0.50`)
    // toward open asphalt while the opposite curb edge has zero asphalt (or `onSidewalkRisk >= 0.30`), commit decisive
    // turn authority (`|lx| >= 0.58`) instead of timid `-0.38..-0.40` so we hit the cross-street on pass #1!
    const nearSteerCommit = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
      ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0)
      : 0.0;
    const swRiskCommit = (obs.lane && typeof obs.lane === "object") ? (Number(obs.lane.onSidewalkRisk) || 0.0) : 0.0;
    if (minimapConf >= 0.45 && nearSteerCommit <= -0.50 && uL >= 0.45 && ((leftRoadMax >= 0.35 && rightRoadMax < 0.12) || swRiskCommit >= 0.30)) {
      const leftCommit = clamp(Math.abs(nearSteerCommit) * 0.90, 0.58, maxSteer);
      lx = Math.min(lx, -leftCommit);
    } else if (minimapConf >= 0.45 && nearSteerCommit >= 0.50 && uR >= 0.45 && ((rightRoadMax >= 0.35 && leftRoadMax < 0.12) || swRiskCommit >= 0.30)) {
      const rightCommit = clamp(Math.abs(nearSteerCommit) * 0.90, 0.58, maxSteer);
      lx = Math.max(lx, rightCommit);
    }
    // Pit Stop 76 (#811) + v183-sharp-90deg-turn-commit-cure:
    // When road right ahead is straight (`farOnlyHoldStraight`) and turn-side is closed/risky,
    // strictly cap any early pull toward the upcoming turn side (`<= 0.14` open, `<= 0.08` closed sidewalk/curb),
    // AND when ego-roof hides `R[4]=0` on an open straight approach right before a sharp 90° turn (`c10 f=3730..3750`
    // & `c21 f=1010..1045`), prevent `medianRoadRecovery` from yanking `-0.42` OPPOSITE to the upcoming corner!
    let preCornerStraightClamp = false;
    if (farOnlyHoldStraight) {
      const farSign = farSteer >= 0 ? 1.0 : -1.0;
      const maxEarlyPull = farSideClosedOrRisk ? 0.08 : 0.14;
      if (lx * farSign > maxEarlyPull) {
        lx = farSign * maxEarlyPull;
      }
      if (
        hasRoad9 &&
        R[4] < 0.15 &&
        D[4] >= 0.65 &&
        uC >= 0.55 &&
        swRiskCommit < 0.30 &&
        minimapConf >= 0.65 &&
        turnAhead >= 0.85 &&
        Math.abs(farSteer) >= 0.85 &&
        rawNavPre !== null &&
        Math.abs(rawNavPre) >= 0.55 &&
        (rawNavPre * farSteer) > 0 &&
        (lx * farSign) < -0.06
      ) {
        lx = -farSign * 0.06;
        preCornerStraightClamp = true;
      }
    }
    // v200 P0 (#1698/#1699 E231 c05 `北罪惡大街 336 -> 252 ft` sharp 90° final-approach turn overshoot cure!):
    // Within `<= 0.10 mi` (`<= 528 ft`) of the marked Pay 'n' Spray, when GPS demands a sharp turn
    // (`|gpsBear| >= 0.45` OR HUD `左轉/右轉 <= 100 英尺`), elevate GPS turn steering authority (preventing
    // opposite-side drift & shallow inner-curb `lowerWingDepthLR` cancellation) and cap cornering speed
    // (`egoSpeed <= 0.16`, `r2 <= 0.25`, brief mutually-exclusive brake `l2` ONLY when `egoSpeed > 0.20` with `r2 === 0`).
    const hudDistFor90 = (params && params.activeHudDistMiles !== undefined && params.activeHudDistMiles !== null && Number.isFinite(Number(params.activeHudDistMiles)))
      ? Number(params.activeHudDistMiles)
      : parsePayNSprayDistanceMiles(obs);
    const hudNearTurn90 = detectHudNearTurnInstruction(obs);
    const routeFor90 = (obs.route && typeof obs.route === "object") ? obs.route : null;
    const destDistPre90 = (routeFor90 && routeFor90.destInMinimap === true && Number.isFinite(Number(routeFor90.destDistNorm)))
      ? Number(routeFor90.destDistNorm) : 1.0;
    const withinFinalApproach10Mi = Boolean(
      (hudDistFor90 !== null && hudDistFor90 <= 0.10) ||
      (destInMinimapPre && destDistPre90 > 0.45) ||
      (hudNearTurn90 && hudNearTurn90.active)
    );
    const rawNavFor90 = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    const gpsBearFinal90 = (minimapConf >= 0.45)
      ? (Math.abs(nearSteerCommit) >= 0.45
          ? nearSteerCommit
          : (rawNavFor90 !== null && Math.abs(rawNavFor90) >= 0.45
              ? rawNavFor90
              : (farSteer !== null && Math.abs(farSteer) >= 0.70 && turnAhead >= 0.80 ? farSteer : 0.0)))
      : 0.0;
    const final90Dir = Math.abs(gpsBearFinal90) >= 0.45
      ? (gpsBearFinal90 >= 0 ? 1.0 : -1.0)
      : ((hudNearTurn90 && hudNearTurn90.active) ? hudNearTurn90.dir : 0.0);
    const final90TurnSideHood = final90Dir < 0 ? uL : uR;
    const final90TurnSideDepth = final90Dir < 0 ? Math.max(D[0], D[1], D[2]) : Math.max(D[6], D[7], D[8]);
    const final90TurnSideRoad = final90Dir < 0 ? leftRoadMax : rightRoadMax;
    const final90TurnSideClear = Boolean(
      final90Dir !== 0 &&
      uC >= 0.35 &&
      final90TurnSideHood >= 0.50 &&
      final90TurnSideDepth >= 0.55 &&
      (final90TurnSideRoad >= 0.20 || (rawNavFor90 !== null && Math.abs(rawNavFor90) >= 0.70))
    );
    const finalApproachSharp90Now = Boolean(
      withinFinalApproach10Mi &&
      final90Dir !== 0 &&
      final90TurnSideClear
    );
    if (finalApproachSharp90Now) {
      const commitReady90 = Boolean(
        Math.abs(nearSteerCommit) >= 0.45 ||
        (rawNavFor90 !== null && Math.abs(rawNavFor90) >= 0.45) ||
        (hudNearTurn90 && hudNearTurn90.active && hudNearTurn90.feet <= 60)
      );
      if (commitReady90) {
        const mag90 = Math.max(Math.abs(nearSteerCommit), Math.abs(rawNavFor90 || 0), 0.62);
        const commit90Floor = clamp(mag90 * 0.92, 0.60, maxSteer);
        if ((lx * final90Dir) < commit90Floor) {
          lx = clamp(final90Dir * commit90Floor, -maxSteer, maxSteer);
        }
      } else if ((lx * final90Dir) < -0.10) {
        // Pre-turn approach (`farSteer >= 0.70` before `near` crosses 0.45): never drift hard opposite to the turn!
        lx = clamp(-final90Dir * 0.10, -maxSteer, maxSteer);
      }
    }
    const rawMinimapSteerForCap = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    const urgent90TurnCapRelax = Boolean(
      finalApproachSharp90Now ||
      fovBlind90Active ||
      nightBlindCornerActive || (
        minimapConf >= 0.45 &&
        rawMinimapSteerForCap !== null &&
        Math.abs(rawMinimapSteerForCap) >= 0.60 &&
        uC >= 0.32 &&
        egoSpeed < 0.48
      )
    );
    const curbRecoveryCapRelax = Boolean(
      oneSidedCurbDriftRecovery &&
      curbAsphaltSideDepth >= 0.50 &&
      curbAsphaltSideHood >= 0.45 &&
      (egoSpeed < 0.55 || (obs.minimapDiff !== undefined && Number(obs.minimapDiff) < 8.0))
    );
    if (hasEgoField && egoSpeed > egoHighSpeedThresh && typeof highSpeedCapFn === "function") {
      const baseCap = highSpeedCapFn(egoSpeed, egoHighSpeedThresh);
      const cap = urgent90TurnCapRelax
        ? Math.max(baseCap, fovBlind90Active ? 0.85 : 0.72)
        : (curbRecoveryCapRelax ? Math.max(baseCap, 0.60) : baseCap);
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
    // v108-user-driving-polish (#941 Item 3) + v130-pit152 (#1087):
    // Under normal cruise (`corridorCruiseR2 <= 0.55`, preserving explicit UI overrides like `0.88`),
    // cap base cruise at `0.44` (straight speed boost lifts wide-open straights smoothly `0.42 -> 0.72`),
    // and drop to `r2 <= 0.34` when turning (`|lx| > 0.22`) or inside a genuinely tight lane (NOT starving
    // wide sunlit boulevards where Stage-5 Metal `laneConf >= 0.45 && roadFrac >= 0.22 && uC >= 0.72` is clear!).
    if (corridorCruiseR2 <= 0.55) {
      r2 = Math.min(r2, 0.44);
      const laneWideChk = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
      const metalBoulevardClear = Boolean(
        laneWideChk &&
        (Number(laneWideChk.laneConf) || 0) >= 0.45 &&
        (Number(laneWideChk.onSidewalkRisk) || 0) < 0.25 &&
        Number.isFinite(roadFracVal) && roadFracVal >= 0.22 &&
        uC >= 0.72 && Math.min(uL, uR) >= 0.50
      );
      const tightCityLaneNow = Boolean(
        (hasDepth9 && Math.min(D[2], D[6]) < 0.55) ||
        (hasRoad9 && centerRoadAvg < 0.55 && !metalBoulevardClear)
      );
      if (Math.abs(lx) > 0.22 || tightCityLaneNow) {
        r2 = Math.min(r2, 0.34);
      }
    }
    // Pit Stop 13b (#498 1b) + Pit Stop 43 (#652 Fix A): Gentle Grass/Off-Road Recovery Cap (`r2 <= 0.38` during
    // median road recovery OR while rolling off-road `motion >= 1.2` so vehicles climb cleanly back onto asphalt
    // without fishtailing; keep `r2 <= 0.45` when stalled off-road `motion < 1.2` so curb climbs & `wallWedge` trigger cleanly!).
    const offRoadNow = (hasRoad9 && maxRoad9 < 0.20) || (Number.isFinite(roadFracVal) && roadFracVal > 0.0 && roadFracVal < 0.20);
    const obsMotionNow = Number(obs.motion) || 0;
    if (oneSidedCurbDriftRecovery) {
      r2 = Math.min(r2, 0.34);
    } else if (narrowSidewalkChute) {
      r2 = Math.min(r2, 0.36);
    } else if (medianRoadRecovery || (offRoadNow && obsMotionNow >= 1.2)) {
      r2 = Math.min(r2, 0.38);
    } else if (offRoadNow || dChosen < 0.42 || maxCenterPoleRisk >= 0.65) {
      r2 = Math.min(r2, 0.45);
    }

    // Pit Stop 24 (#558) + Pit Stop 32 (#595) + Pit Stop 43 (#652) + Pit Stop 46 (#665 `提早轉彎`):
    // 1) Earlier Curving-GPS Anti-Fishtail Cap: starts at `|navSteer| >= 0.22` (`r2 <= 0.46` at `egoSpeed >= 0.35`).
    // 2) Pre-Wired Stage-2 Early Turn-Ahead Pre-Brake (`minimapTurnAhead >= 0.35`): scrubs `egoSpeed -> 0.24..0.28`
    //    BEFORE entering the intersection (`egoSpeed >= 0.34 -> r2=0, l2=0.22`; `egoSpeed >= 0.26 -> r2<=0.32`).
    // 3) Sharp-Intersection Apex Grip Control + v127-pit148 (#1069 Direct User Driving Physics Directive):
    //    Three-Phase Cornering (`Slow-In -> Trail-Brake Turn -> Accelerate-Out`, NEVER full-throttle cornering!):
    //    - Phase 1 (Pre-Corner Trail-Braking): approaching turn (`turnAhead >= 0.40 || |farSteer| >= 0.45 || |navSteer| >= 0.38`)
    //      at high speed (`egoSpeed >= 0.34`, `canPreTurnBrake(obs)`) -> cut `r2 = 0`, smooth brake `l2 in [0.28..0.55]`
    //      WHILE preserving simultaneous steering `lx`! (Below `egoSpeed < 0.22`: NEVER press `l2` into reverse gear!)
    //    - Phase 2 (Apex Throttle Cap): whenever turning (`|lx| >= 0.28 || |nearSteer| >= 0.35`), enforce strict
    //      angle-coupled throttle cap `r2 <= clamp(0.54 - 0.52 * turnMag, 0.22, 0.48)` (preserving near-zero launch/blind-90 glide).
    //    - Phase 3 (Exit Smooth Acceleration): only unwind back to full cruise throttle once `|lx| < 0.22 && |navSteer| < 0.22`.
    let l2 = 0;
    const rawMinimapSteer = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
      : null;
    if (hasEgoField && minimapConf >= 0.45 && rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.22 && egoSpeed >= 0.35) {
      r2 = Math.min(r2, 0.46);
    }
    const feasibleApexTurn = !turnSideZeroAsphalt && turnSideFeas >= 0.25;
    // Pit Stop 77 (#814 Epoch 77 c06 0.10mi `CRESCENT PIE` 33s 1mph brake-crawl cure):
    // Only press pre-turn `L2` brake when Stage-5.4 `canPreTurnBrake(obs)` confirms genuine high forward speed!
    const fastForPreTurnBrake = canPreTurnBrake(obs);
    const cornerTurnApproach = Boolean(
      minimapConf >= 0.45 && (
        turnAhead >= 0.40 ||
        Math.abs(farSteer) >= 0.45 ||
        (rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.38) ||
        // v130-pit152 (#1087): Matched earlier pre-corner braking when cruising briskly (`egoSpeed >= 0.36`)!
        (hasEgoField && egoSpeed >= 0.36 && (
          turnAhead >= 0.32 ||
          Math.abs(farSteer) >= 0.40 ||
          (rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.34)
        ))
      )
    );
    if (hasEgoField && cornerTurnApproach && (feasibleApexTurn || turnAhead >= 0.32 || Math.abs(farSteer) >= 0.40)) {
      if (egoSpeed >= 0.34 && fastForPreTurnBrake) {
        const cornerUrgency = clamp(
          Math.max(
            (turnAhead - 0.30) / 0.55,
            (Math.abs(farSteer) - 0.38) / 0.55,
            ((rawMinimapSteer !== null ? Math.abs(rawMinimapSteer) : 0.0) - 0.32) / 0.55
          ),
          0.0,
          1.0
        );
        const trailBrakeL2 = egoSpeed >= 0.36
          ? clamp(0.42 + 0.18 * cornerUrgency + Math.max(0.0, egoSpeed - 0.36) * 1.15, 0.42, 0.82)
          : clamp(0.32 + 0.16 * cornerUrgency, 0.32, 0.52);
        r2 = 0.0;
        l2 = Math.max(l2, trailBrakeL2);
      } else if (egoSpeed >= 0.25 && rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.38 && feasibleApexTurn) {
        // Pit Stop 59 (#724 Fix #2): Strict r2/l2 mutual exclusion — smooth mid-speed apex glide (`r2 <= 0.28, l2 = 0`)
        r2 = Math.min(r2, 0.28);
        l2 = 0.0;
      } else if (egoSpeed >= 0.26 && earlyFarTurnActive && feasibleApexTurn) {
        r2 = Math.min(r2, 0.32);
      }
    }

    // Phase 2 (Apex Throttle Cap) & Phase 3 (Smooth Exit Acceleration) inside corridor drive:
    // Only cap throttle when genuinely moving (`motion >= 1.5 || egoSpeed >= 0.22`) and NOT in boat shore-return
    // (`geoShieldBoat`) or blind-90 slow glide (`egoSpeed < 0.28`), so stalled cars still trigger stuck/launch cleanly!
    const nearSteerAbsForApex = minimapConf >= 0.45 ? Math.abs(nearSteerCommit) : 0.0;
    const navSteerAbsForExit = (minimapConf >= 0.45 && rawMinimapSteer !== null) ? Math.abs(rawMinimapSteer) : 0.0;
    const apexCornerCapVal = computeCornerApexR2Cap(lx, nearSteerCommit, minimapConf);
    const geoBoatNow = Boolean(
      obs.minimapGeo && typeof obs.minimapGeo === "object" &&
      (Number(obs.minimapGeo.landConf) || 0) >= 0.35 &&
      (Number(obs.minimapGeo.waterAhead) || 0) >= 0.50 &&
      (Number(obs.minimapGeo.roadAhead) || 0) < 0.05
    );
    const movingForApexCap = Boolean(
      (hasEgoField ? egoSpeed >= 0.22 : true) &&
      (obs.motion === undefined || obs.motion === null || !Number.isFinite(Number(obs.motion)) || Number(obs.motion) >= 1.5)
    );
    if (l2 <= 0.05 && movingForApexCap && !geoBoatNow && !(fovBlind90Active && hasEgoField && egoSpeed < 0.28)) {
      if (Math.abs(lx) >= 0.28 || nearSteerAbsForApex >= 0.35) {
        r2 = Math.min(r2, apexCornerCapVal);
      } else if (Math.abs(lx) >= 0.22 || navSteerAbsForExit >= 0.22) {
        // Phase 3: Progressive unwind out of corner before full straight acceleration
        r2 = Math.min(r2, 0.46);
      }
    }

    // Pit Stop 46 Addendum (#666 User Directive — `有risk就儘量減速`) + Epoch 47 Mid-Run Hotfix #1 (live_t4m45s.jpg 0.19mi booth reverse-burnout deadlock):
    // Continuous risk-proportional deceleration using `rawNeuralRiskProb` + `closingRateC` (or `depthCue6[4]`).
    // CRITICAL GTA VI PHYSICS GUARD: Holding `L2` past 0 mph shifts into REVERSE GEAR! And tire-smoke reverse burnout
    // against a rear booth spoofs `egoSpeed=0.43` & `rawNeuralRiskProb=0.73` while `uC=0.84` is wide open ahead!
    // Therefore:
    //   1) Throttle scaling (`riskProb >= 0.22`) runs whenever rolling (`egoSpeed >= 0.10`), keeping gentle crawl floor `>= 0.22` when front is wide open (`uC >= 0.65 && closingC < 0.08`)!
    //   2) Preventive `L2` brake (`riskProb >= 0.42`) ONLY fires when ACTUALLY MOVING FORWARD (`motion >= 3.5` or no motion field, AND not a zero-diff burnout `!(hasRawDiff && rawDiff < 2.0 && motion < 4.5)`)
    //      AND either front obstacle/closing exists (`uC < 0.65 || dChosen < 0.55 || closingC >= 0.14`) OR `egoSpeed >= 0.30` with live motion — NEVER shifting a stopped car into reverse gear!
    const riskProb = Number(obs.rawNeuralRiskProb) || 0.0;
    const depthCueCloseC = (Array.isArray(obs.depthCue6) && Number(obs.depthCue6[4]) > 0) ? Number(obs.depthCue6[4]) : 0.0;
    const closingC = Math.max(Number(obs.closingRateC) || 0.0, depthCueCloseC);
    const hasMotionFieldRisk = obs.motion !== undefined && obs.motion !== null && Number.isFinite(Number(obs.motion));
    const hasRawDiffRisk = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
    const motionValRisk = hasMotionFieldRisk ? Number(obs.motion) : 6.0;
    const rawDiffValRisk = hasRawDiffRisk ? Number(obs.rawFrameDiff) : 6.0;
    const burnoutStationaryRisk = (hasRawDiffRisk && rawDiffValRisk < 2.0 && motionValRisk < 4.5) || (hasMotionFieldRisk && motionValRisk < 2.8);
    const rollingForRisk = (!hasEgoField || egoSpeed >= 0.10) && !burnoutStationaryRisk;
    const frontClearSideObstacleOnly = (uC >= 0.65 && dChosen >= 0.55 && closingC < 0.08 && Math.min(uL, uR) < 0.25);
    const rollingForObstacleBrake = (obs.minimapDiff === undefined || obs.minimapDiff === null || !Number.isFinite(Number(obs.minimapDiff)))
      ? true
      : (Number(obs.minimapDiff) >= 3.5);
    let obstacleAvoidBrakeActive = false;
    if (rollingForRisk) {
      // v127-pit148 (#1069 Direct User Driving Physics — Brake-First Obstacle Avoidance):
      // When closing (`closingC >= 0.08`) on a center obstacle (`uC < 0.55`), brake FIRST while steering toward the open gap
      // (`r2 = 0, l2 in [0.35..0.70]` when `egoSpeed >= 0.22`, or pure coast `r2 = 0, l2 = 0` below `0.22` — NEVER reverse!).
      if (hasEgoField && closingC >= 0.08 && uC < 0.55) {
        obstacleAvoidBrakeActive = true;
        r2 = 0.0;
        if (egoSpeed >= 0.22 && rollingForObstacleBrake) {
          const obsCloseSev = clamp(Math.max((0.55 - uC) / 0.35, (closingC - 0.08) / 0.35), 0.0, 1.0);
          l2 = Math.max(l2, clamp(0.42 + 0.43 * obsCloseSev, 0.42, 0.85));
        } else {
          l2 = 0.0;
        }
      } else if (riskProb >= 0.22 || closingC >= 0.14) {
        const riskExcess = Math.max((riskProb - 0.22) * 1.45, (closingC - 0.14) * 1.2);
        const riskScale = clamp(1.0 - riskExcess, 0.22, 1.0);
        r2 = r2 * riskScale;
      }
      if (!obstacleAvoidBrakeActive && !frontClearSideObstacleOnly && (riskProb >= 0.42 || (closingC >= 0.26 && (!hasEgoField || egoSpeed >= 0.20)))) {
        r2 = riskProb >= 0.55 ? 0.0 : Math.min(r2, 0.12);
        // Pit Stop 47 (#673): Below egoSpeed < 0.18, coast (`l2 = 0`) instead of braking so GTA VI NEVER shifts into Reverse Gear!
        if (!hasEgoField || egoSpeed >= 0.18) {
          const effRiskForBrake = Math.max(riskProb, closingC >= 0.26 ? (0.38 + (closingC - 0.20)) : 0.0);
          l2 = Math.max(l2, clamp((effRiskForBrake - 0.38) * 1.25, 0.16, 0.55));
        }
      } else if (frontClearSideObstacleOnly && riskProb >= 0.42) {
        // Side/rear obstacle (e.g. parking booth at uR=0.045) with wide-open front (uC>=0.65): crawl forward away from it, NEVER reverse into it!
        r2 = Math.max(r2, 0.28);
      }
    }

    // Pit Stop 49 (#682 Epoch 49 c06 60ft->53ft smooth pre-turn roll-through):
    // Prevent stacking `minimapTurnAhead` pre-brake + side-cone `poleProx9` cap + moderate `rawNeuralRiskProb` slowdown
    // from creeping to a halt before the corner! Once pre-braked below `egoSpeed < 0.22` with clear front (`uC >= 0.42`),
    // no close center pillar (`pillarCenterProx < 0.68`), and non-emergency risk (`riskProb < 0.48 && closingC < 0.22`),
    // hold a smooth apex glide floor (`r2 >= 0.30, l2 = 0`) around the 90° turn!
    const inPreTurnZone = Boolean(
      earlyFarTurnActive ||
      (minimapConf >= 0.45 && rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.35)
    );
    const centerPillarClearForGlide = (Number(obs.pillarCenterProx) || 0) < 0.68 && maxCenterPoleRisk < 0.68;
    if (
      hasEgoField &&
      !obstacleAvoidBrakeActive &&
      (inPreTurnZone || fovBlind90Active) &&
      egoSpeed < (fovBlind90Active ? 0.28 : 0.22) &&
      uC >= (fovBlind90Active ? 0.30 : 0.42) &&
      centerPillarClearForGlide &&
      riskProb < 0.48 &&
      closingC < 0.22
    ) {
      r2 = clamp(Math.max(r2, 0.30), 0.30, fovBlind90Active ? 0.40 : 1.0);
      l2 = 0;
    }

    // Pit Stop 71 (#794 Epoch 71 c08 reverse-brake deadlock with Stage-5.4 minimapDiff=0.03..0.19):
    // NEVER output `l2 > 0` for pre-turn braking, risk braking, or speed capping unless `canBrakeForward(obs)` confirms
    // forward speed (preserving `obstacleAvoidBrakeActive` which uses `rollingForObstacleBrake >= 3.5` + `egoSpeed >= 0.22`).
    if (l2 > 0.0 && !obstacleAvoidBrakeActive && !canBrakeForward(obs)) {
      l2 = 0.0;
      if (r2 < 0.15 && uC >= 0.35 && riskProb < 0.50) {
        r2 = 0.28;
      }
    }

    // Pit Stop 81 (#827 E81 c06 t=69.7..73.0s `0.15 mi 左轉 69 英尺` zero-speed sharp-turn launch floor):
    // When Stage-5.4 true odometer proves the car is stopped/crawling (`minimapDiff < 4.5`) with wide-open road
    // ahead (`uC >= 0.55`, clear center pillar, `riskProb < 0.45 && closingC < 0.20`), NEVER throttle-starve a
    // sharp GPS turn (`inPreTurnZone || |lx| >= 0.35`) to `r2=0.28` — launch crisply at `r2 >= 0.42, l2 = 0`!
    const hasMmLaunch = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mmLaunch = hasMmLaunch ? Number(obs.minimapDiff) : 99.0;
    if (
      hasMmLaunch &&
      mmLaunch < 4.5 &&
      !obstacleAvoidBrakeActive &&
      !oneSidedCurbDriftRecovery &&
      !singleCone90CornerHold &&
      uC >= 0.55 &&
      centerPillarClearForGlide &&
      riskProb < 0.45 &&
      closingC < 0.20 &&
      (inPreTurnZone || Math.abs(lx) >= 0.35)
    ) {
      l2 = 0.0;
      r2 = Math.max(r2, 0.42);
    }
    // v183-sharp-90deg-turn-commit-cure: Trim approach throttle (`r2 <= 0.28..0.30`) when rolling into a sharp 90°
    // intersection (`preCornerStraightClamp || singleCone90CornerHold || openDepth90AlleyConfirmed`) so we never sail
    // past narrow city Pay 'n' Spray alleys at high throttle!
    if (l2 <= 0.05 && (singleCone90CornerHold || (preCornerStraightClamp && (!hasMmLaunch || mmLaunch >= 4.5)))) {
      r2 = Math.min(r2, singleCone90CornerHold ? 0.28 : 0.30);
    } else if (l2 <= 0.05 && openDepth90AlleyConfirmed && hasMmLaunch && mmLaunch >= 6.0) {
      r2 = Math.min(r2, 0.32);
    }

    // Strict r2/l2 mutual exclusion for active trail-braking / obstacle-avoid braking (leaving legacy
    // riskProb=0.45 low-speed crawl intact for opt_a_toggle_shield's stuck detector, which enforces final r2/l2 exclusion!):
    if (l2 > 0.05 && (obstacleAvoidBrakeActive || (hasEgoField && cornerTurnApproach && egoSpeed >= 0.34))) {
      r2 = 0.0;
    } else if (r2 > 0.05 && l2 <= 0.05) {
      l2 = 0.0;
    }

    const baseOut = {
      lx: lx,
      ly: 0,
      rx: 0,
      ry: 0,
      r2: r2,
      l2: l2,
      buttons: [],
      stage: "driving",
    };
    const finalOut = hasStage5Chassis(obs)
      ? applyStage5DrivingChassis(obs, baseOut, {
        mode: "cruise",
        maxSteer: maxSteer,
        uC: uC,
        egoSpeed: egoSpeed,
        hasEgoField: hasEgoField,
        xNav: xNav,
        minimapConf: minimapConf,
        R: R,
        hasRoad9: hasRoad9,
        poleProx9: hasPoleProx9 ? poleSrc : null,
      })
      : baseOut;
    // Pit Stop 107 (#926 v106-pit107 — Ackermann Inside-Corner Lower-Wing Clearance Guard!)
    // + Pit Stop 146 (#1052 v126-pit146 E145 c06 t=54.4..55.1s open-asphalt curb-return guard):
    // When recovering from a one-sided sidewalk/curb drift back onto wide-open asphalt (`uSide>=0.65 && depth>=0.65`),
    // DO NOT let a shallow curb/shadow dip on the asphalt-side lower wing (`>= 0.16`) shove the car FURTHER onto
    // the sidewalk! Still guard the sidewalk side AND any imminent collision (`< 0.16`) normally!
    const wingLR = readLowerWingDepthLR(obs);
    if (wingLR) {
      const asphaltSideLowerW = curbAsphaltSign < 0 ? wingLR[0] : wingLR[1];
      const skipAsphaltSideWingPush = Boolean(
        oneSidedCurbDriftRecovery &&
        (finalOut.lx * curbAsphaltSign) > 0.20 &&
        curbAsphaltSideHood >= 0.65 &&
        curbAsphaltSideDepth >= 0.65 &&
        asphaltSideLowerW >= 0.16
      );
      const turnSideLowerW90 = final90Dir < 0 ? wingLR[0] : wingLR[1];
      const skipFinal90InnerWingPush = Boolean(
        finalApproachSharp90Now &&
        (finalOut.lx * final90Dir) > 0.20 &&
        final90TurnSideHood >= 0.65 &&
        final90TurnSideDepth >= 0.65 &&
        final90TurnSideRoad >= 0.20 &&
        turnSideLowerW90 >= 0.14
      );
      if (!skipAsphaltSideWingPush && !skipFinal90InnerWingPush) {
        finalOut.lx = applyLowerWingCornerGuard(finalOut.lx, wingLR, maxSteer);
      }
    }

    // v109-uphill-and-audio-hooks (#952 Item 1 — Hill-Climb Torque Boost):
    // Cures E111 c07/c08 Sisyphus uphill ramp stall: on open asphalt (`uC >= 0.55`, no close leadCar/center vehicle,
    // not braking, not off-road, not garage entry) while climbing slowly (`egoSpeed < 0.15`), smoothly lift throttle
    // floor up to `0.58` (at `v <= 0.07`, tapering cleanly to `0.42` at `v = 0.15`) while staying calm (`<= 0.44`) at normal speed!
    const trafficHill = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const leadHill = (trafficHill && trafficHill.leadCar && typeof trafficHill.leadCar === "object") ? trafficHill.leadCar : null;
    const closeLeadHill = Boolean(
      leadHill &&
      leadHill.present === true &&
      Math.abs(Number(leadHill.cx) || 0.0) <= 0.52 &&
      Number(leadHill.dist !== undefined ? leadHill.dist : 1.0) < 0.40
    );
    const centerVpHill = (trafficHill && Array.isArray(trafficHill.vehProx9) && trafficHill.vehProx9.length === 9)
      ? Math.max(Number(trafficHill.vehProx9[3]) || 0, Number(trafficHill.vehProx9[4]) || 0, Number(trafficHill.vehProx9[5]) || 0)
      : 0.0;
    const hasMmHill = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mmHill = hasMmHill ? Number(obs.minimapDiff) : 0.0;
    const rollingCitySpeedHill = Boolean(hasMmHill && mmHill >= 5.0);
    const sharpCornerNoHillBoost = Boolean(
      minimapConf >= 0.55 &&
      turnAhead >= 0.65 &&
      (
        (rawMinimapSteer !== null && Math.abs(rawMinimapSteer) >= 0.45) ||
        (farSteer !== null && Math.abs(farSteer) >= 0.75)
      )
    );
    if (
      hasEgoField &&
      egoSpeed < 0.15 &&
      !rollingCitySpeedHill &&
      !sharpCornerNoHillBoost &&
      corridorCruiseR2 >= 0.43 &&
      uC >= 0.55 &&
      !closeLeadHill &&
      centerVpHill < 0.48 &&
      !offRoadNow &&
      !finalOut._stage5GarageEntry &&
      finalOut.l2 <= 0.05 &&
      centerPillarClearForGlide &&
      riskProb < 0.45 &&
      closingC < 0.18
    ) {
      const climbBlend = clamp((0.15 - egoSpeed) / 0.08, 0.0, 1.0);
      const hillFloor = 0.42 + 0.16 * climbBlend; // 0.58 at v<=0.07 -> 0.42 at v=0.15
      finalOut.r2 = clamp(Math.max(finalOut.r2, hillFloor), 0.0, 1.0);
    }

    // v109-uphill-and-audio-hooks (#952 Item 2 — Stage-5.6.5 Real-Time Acoustic Reflexes `obs.audio`, gracefully optional!):
    const audioS565 = readAudioEvents(obs);
    if (audioS565) {
      // (a) Tire Screech Traction Control (`tireScreech >= 0.55`): cut throttle x0.78 to stop spinouts / burning rubber!
      if (audioS565.tireScreech >= 0.55 && finalOut.r2 > 0.05) {
        finalOut.r2 = clamp(finalOut.r2 * 0.78, 0.18, 1.0);
      }
      // (b) Metallic/Concrete Wall Scrape Avoidance (`scrape >= 0.55`): gentle ±0.14 clearance nudge away from closer fender wall!
      if (audioS565.scrape >= 0.55) {
        const leftWallClear = wingLR ? wingLR[0] : uL;
        const rightWallClear = wingLR ? wingLR[1] : uR;
        if (leftWallClear < rightWallClear - 0.03) {
          finalOut.lx = clamp(finalOut.lx + 0.14, -maxSteer, maxSteer);
        } else if (rightWallClear < leftWallClear - 0.03) {
          finalOut.lx = clamp(finalOut.lx - 0.14, -maxSteer, maxSteer);
        }
      }
      // (c) Angry NPC Yell Anti-Carjack Pullaway (`npcYell >= 0.65`): lift throttle >= 0.48 while slow in-vehicle with clear front!
      const closeLeadYell = Boolean(
        leadHill &&
        leadHill.present === true &&
        Math.abs(Number(leadHill.cx) || 0.0) <= 0.52 &&
        Number(leadHill.dist !== undefined ? leadHill.dist : 1.0) < 0.25
      );
      if (
        audioS565.npcYell >= 0.65 &&
        obs.s1 === "in_vehicle" &&
        hasEgoField &&
        egoSpeed < 0.10 &&
        uC >= 0.45 &&
        !closeLeadYell &&
        finalOut.l2 <= 0.05
      ) {
        finalOut.r2 = clamp(Math.max(finalOut.r2, 0.48), 0.0, 1.0);
      }
    }
    // v200 P0 (#1698/#1699 E231 c05 `北罪惡大街 336 -> 252 ft` sharp 90° final-approach speed cap):
    // Within `<= 0.10 mi` (`<= 528 ft`) when GPS demands a sharp turn (`|gpsBear| >= 0.45` or HUD `左轉/右轉 <= 100 英尺`),
    // cap cornering speed (`egoSpeed <= 0.16`, `r2 <= 0.25`, brief mutually-exclusive brake `l2` ONLY when `egoSpeed > 0.20`
    // and `canBrakeForward(obs)` with STRICT `r2 === 0.0`), while preserving dead-stop launch (`egoSpeed < 0.08 && mm < 2.5`)!
    if (finalApproachSharp90Now) {
      finalOut._v200Final90Active = true;
      const deadStopLaunch90 = Boolean(
        hasEgoField && egoSpeed < 0.08 && hasMmLaunch && mmLaunch < 2.5 && uC >= 0.45 && centerPillarClearForGlide
      );
      if (hasEgoField && egoSpeed > 0.20 && canBrakeForward(obs)) {
        finalOut.r2 = 0.0;
        const brake90Mag = clamp(0.28 + (egoSpeed - 0.20) * 1.40, 0.28, 0.58);
        finalOut.l2 = Math.max(Number(finalOut.l2) || 0.0, brake90Mag);
      } else if (!deadStopLaunch90) {
        if ((Number(finalOut.l2) || 0.0) <= 0.05) {
          finalOut.l2 = 0.0;
          const capR290 = (hasEgoField && egoSpeed > 0.16) ? 0.20 : 0.25;
          finalOut.r2 = Math.min(Number(finalOut.r2) || 0.0, capR290);
        } else {
          finalOut.r2 = 0.0;
        }
      }
      if ((Number(finalOut.l2) || 0.0) > 0.0) {
        finalOut.r2 = 0.0;
      }
    }
    return finalOut;
  }

  /**
   * v109-uphill-and-audio-hooks (#952 — Stage-5.6.5 Real-Time Acoustic Event Snapshot `obs.audio`):
   * Gracefully optional when `obs.audio` is absent or `active === false` (returns null -> zero impact on legacy obs!).
   */
  function readAudioEvents(obs) {
    if (!obs || !obs.audio || typeof obs.audio !== "object") return null;
    if (obs.audio.active === false) return null;
    const a = obs.audio;
    return {
      rmsDb: Number.isFinite(Number(a.rmsDb)) ? Number(a.rmsDb) : -80.0,
      engineRpm: clamp(Number(a.engineRpm) || 0.0, 0.0, 1.0),
      tireScreech: clamp(Number(a.tireScreech) || 0.0, 0.0, 1.0),
      siren: clamp(Number(a.siren) || 0.0, 0.0, 1.0),
      crashImpact: clamp(Number(a.crashImpact) || 0.0, 0.0, 1.0),
      scrape: clamp(Number(a.scrape) || 0.0, 0.0, 1.0),
      horn: clamp(Number(a.horn) || 0.0, 0.0, 1.0),
      npcYell: clamp(Number(a.npcYell) || 0.0, 0.0, 1.0),
      topEvent: a.topEvent ? String(a.topEvent) : "none",
    };
  }

  /**
   * Pit Stop 107 (#926 v106-pit107 — Stage-5.6.3 Lower-Fender Corner Depth `obs.lowerWingDepthLR`):
   * Gracefully optional when absent (returns null -> zero impact on legacy observations).
   */
  function readLowerWingDepthLR(obs) {
    if (!obs || !Array.isArray(obs.lowerWingDepthLR) || obs.lowerWingDepthLR.length < 2) return null;
    const l = Number(obs.lowerWingDepthLR[0]);
    const r = Number(obs.lowerWingDepthLR[1]);
    if (!Number.isFinite(l) || !Number.isFinite(r)) return null;
    return [clamp(l, 0.0, 1.0), clamp(r, 0.0, 1.0)];
  }

  function applyLowerWingCornerGuard(lxIn, wingLR, maxSteer) {
    if (!wingLR) return lxIn;
    const leftClear = wingLR[0];
    const rightClear = wingLR[1];
    let lx = lxIn;
    if (lx < -0.20 && leftClear < 0.42) {
      const sevL = clamp((0.42 - leftClear) / 0.30, 0.0, 1.0);
      lx = clamp(lx * (1.0 - 0.55 * sevL) + 0.24 * sevL, -maxSteer, maxSteer);
    } else if (lx > 0.20 && rightClear < 0.42) {
      const sevR = clamp((0.42 - rightClear) / 0.30, 0.0, 1.0);
      lx = clamp(lx * (1.0 - 0.55 * sevR) - 0.24 * sevR, -maxSteer, maxSteer);
    }
    return lx;
  }

  // Stage-5.6.7b Zero-Bias 1D Horizon Visual Gyro D-Term Toggle (`v127-pit148` #1071):
  // ENABLED (`true`) after Stage-5.6.7b passed 8/8 live parked PS5 frames with exact `yaw=+0.000`!
  const ENABLE_VISUAL_GYRO_DAMP = true;

  /**
   * v127-pit148 (#1069 Direct User Driving Physics — Phase 2 Apex Throttle Cap):
   * Whenever turning (`|lx| >= 0.28 || |nearSteer| >= 0.35`), enforces strict angle-coupled throttle cap
   * `clamp(0.54 - 0.52 * turnMag, 0.22, 0.48)` in BOTH `corridor_sf_drive` AND `evade_police_drive` so we
   * NEVER full-throttle through corners! Returns `1.0` (uncapped) once straight (`|lx| < 0.28 && |nearSteer| < 0.35`).
   */
  function computeCornerApexR2Cap(lxVal, nearSteerVal, minimapConfVal) {
    const absLx = Math.abs(Number(lxVal) || 0.0);
    const absNear = (Number(minimapConfVal) || 0.0) >= 0.45 ? Math.abs(Number(nearSteerVal) || 0.0) : 0.0;
    if (absLx < 0.28 && absNear < 0.35) return 1.0;
    const turnMag = Math.max(absLx, absNear);
    return clamp(0.54 - 0.52 * turnMag, 0.22, 0.46);
  }

  /**
   * v130-pit152 (#1087 Direct User Observation — Open-Road Straight Speed Boost):
   * Smoothly ramps straight-line cruise `r2` from `0.42 -> 0.72` (slew-limited `+0.45/s` after brief `0.12s` settle
   * so zero wheelspin snap!) ONLY when ALL safety gates are green:
   *   - Clear open road ahead (`uC >= 0.68`, `min(uL, uR) >= 0.50`, `centerRoad >= 0.35 || openRoadRollingProven`)
   *   - Straight alignment (`|lx| < 0.16`, `|navSteer| < 0.18`, `turnAhead < 0.25`, `|farSteer| < 0.28`)
   *   - No close lead vehicle / obstacle (`closingRateC < 0.04`, `riskProb < 0.25`, `!leadCarClose`, `centerVehProx < 0.35`)
   *   - Stable heading (`|flowYawRate| < 0.22`)
   *   - NOT approaching Pay 'n' Spray (`!destInMinimap && destDistNorm > 0.25`)
   * Drops INSTANTLY (`0` lag!) the millisecond any safety gate clears!
   */
  function createStraightSpeedBoostState() {
    return { activeSec: 0.0, boostR2: 0.42, active: false };
  }

  function resetStraightSpeedBoostState(state) {
    if (!state || typeof state !== "object") return;
    state.activeSec = 0.0;
    state.boostR2 = 0.42;
    state.active = false;
  }

  function applyStraightSpeedBoost(state, obs, act, dt, opts) {
    if (!state || typeof state !== "object" || !obs || !act) return false;
    const o = opts && typeof opts === "object" ? opts : {};
    const effDt = (Number.isFinite(Number(dt)) && Number(dt) > 1e-4) ? clamp(Number(dt), 0.005, 0.25) : (1 / 60);
    const baseR2 = clamp(Number(act.r2) || 0.0, 0.0, 1.0);
    const baseL2 = clamp(Number(act.l2) || 0.0, 0.0, 1.0);
    const lxVal = Number(act.lx) || 0.0;
    const uL = Number.isFinite(Number(o.uL)) ? Number(o.uL) : (Array.isArray(obs.upperHoodLCR) ? Number(obs.upperHoodLCR[0]) : 0.8);
    const uC = Number.isFinite(Number(o.uC)) ? Number(o.uC) : (Array.isArray(obs.upperHoodLCR) ? Number(obs.upperHoodLCR[1]) : 0.8);
    const uR = Number.isFinite(Number(o.uR)) ? Number(o.uR) : (Array.isArray(obs.upperHoodLCR) ? Number(obs.upperHoodLCR[2]) : 0.8);
    const openRoadRollingProven = Boolean(o.openRoadRollingProven);
    const corridorCruiseR2 = Number.isFinite(Number(o.corridorCruiseR2)) ? Number(o.corridorCruiseR2) : 0.44;
    const targetMaxR2 = clamp(Number(o.maxBoostR2) || 0.84, 0.55, 0.86);
    const slewPerSec = clamp(Number(o.slewPerSec) || 0.68, 0.20, 1.00);
    const laneKeepCapR2 = clamp(Number(o.laneKeepCapR2) || 0.64, 0.50, 0.72);

    // 1) Clear road ahead (and actually moving forward — NEVER speed-boost a dead-stopped/pinned car!)
    const hasRoad9B = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    const centerRoadB = hasRoad9B
      ? ((Number(obs.corridorRoad9[3]) || 0) + (Number(obs.corridorRoad9[4]) || 0) + (Number(obs.corridorRoad9[5]) || 0)) / 3.0
      : (Number.isFinite(Number(obs.roadFrac)) ? Number(obs.roadFrac) : 0.50);
    const hasDepth9B = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9;
    const centerDepthB = hasDepth9B ? (Number(obs.corridorDepth9[4]) || 0) : uC;
    const pillarCenterB = Number(obs.pillarCenterProx) || 0.0;
    const wingLRB = readLowerWingDepthLR(obs);
    const minWingB = wingLRB ? Math.min(wingLRB[0], wingLRB[1]) : 1.0;
    const laneB = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
    const laneConfB = laneB ? (Number(laneB.laneConf) || 0.0) : 0.0;
    const sidewalkRiskB = laneB ? (Number(laneB.onSidewalkRisk) || 0.0) : 0.0;
    const roadFracB = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac))) ? Number(obs.roadFrac) : 0.0;
    const metalAsphaltVerifiedB = Boolean(laneConfB >= 0.45 && sidewalkRiskB < 0.25 && (roadFracB >= 0.20 || !hasRoad9B));
    const motionB = (obs.motion !== undefined && obs.motion !== null && Number.isFinite(Number(obs.motion))) ? Number(obs.motion) : 5.0;
    const egoSpdB = (obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed))) ? Number(obs.egoSpeed) : 0.30;
    const movingGateB = Boolean(motionB >= 1.8 || egoSpdB >= 0.20 || openRoadRollingProven);
    const roadClearGate = Boolean(
      movingGateB &&
      uC >= 0.68 &&
      Math.min(uL, uR) >= 0.50 &&
      centerDepthB >= 0.65 &&
      (centerRoadB >= 0.35 || openRoadRollingProven || metalAsphaltVerifiedB) &&
      pillarCenterB < 0.45 &&
      minWingB >= 0.28 &&
      sidewalkRiskB < 0.25
    );

    // 2) Straight alignment (exact #1087 thresholds — does not let far-ahead 150m route.turnAheadDeg choke straight avenues!)
    const gpsConfB = Number(obs.minimapGpsConf) || 0.0;
    const hasGpsB = gpsConfB >= 0.45;
    const navSteerB = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
      ? Math.abs(Number(obs.minimapNavSteer)) : 0.0;
    const farSteerB = (obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer)))
      ? Math.abs(Number(obs.minimapFarSteer)) : 0.0;
    const turnAheadB = (obs.minimapTurnAhead !== undefined && obs.minimapTurnAhead !== null && Number.isFinite(Number(obs.minimapTurnAhead)))
      ? Number(obs.minimapTurnAhead) : 0.0;
    const routeB = (obs.route && typeof obs.route === "object") ? obs.route : null;
    const straightAlignGate = Boolean(
      Math.abs(lxVal) < 0.16 &&
      !Boolean(obs.gpsUturnNeeded) &&
      (!hasGpsB || navSteerB < 0.18) &&
      turnAheadB < 0.25 &&
      farSteerB < 0.28
    );

    // 3) No close lead vehicle / closing obstacle / risk / audio disturbance
    const depthCloseB = (Array.isArray(obs.depthCue6) && Number(obs.depthCue6[4]) > 0) ? Number(obs.depthCue6[4]) : 0.0;
    const closingCB = Math.max(Number(obs.closingRateC) || 0.0, depthCloseB);
    const riskProbB = Number(obs.rawNeuralRiskProb) || 0.0;
    const trafficB = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const leadB = (trafficB && trafficB.leadCar && typeof trafficB.leadCar === "object") ? trafficB.leadCar : null;
    const leadCarCloseB = Boolean(
      leadB && leadB.present === true &&
      Math.abs(Number(leadB.cx) || 0.0) <= 0.52 &&
      Number(leadB.dist !== undefined ? leadB.dist : 1.0) < 0.52
    );
    const centerVehProxB = (trafficB && Array.isArray(trafficB.vehProx9) && trafficB.vehProx9.length === 9)
      ? Math.max(Number(trafficB.vehProx9[3]) || 0, Number(trafficB.vehProx9[4]) || 0, Number(trafficB.vehProx9[5]) || 0)
      : 0.0;
    const audioB = readAudioEvents(obs);
    const audioCalmB = !audioB || (audioB.tireScreech < 0.45 && audioB.scrape < 0.40 && audioB.crashImpact < 0.40);
    const noTrafficOrBrakeGate = Boolean(
      baseL2 <= 0.05 &&
      baseR2 >= 0.28 &&
      closingCB < 0.04 &&
      riskProbB < 0.40 &&
      !leadCarCloseB &&
      centerVehProxB < 0.35 &&
      audioCalmB
    );

    // 4) Stable heading (Stage-5.6.7b visual gyro)
    const rawYawB = (obs.flowYawRate !== undefined && obs.flowYawRate !== null && Number.isFinite(Number(obs.flowYawRate)))
      ? Math.abs(Number(obs.flowYawRate)) : 0.0;
    const filtYawB = (o.steerDynState && Number.isFinite(Number(o.steerDynState.filtYawRate)))
      ? Math.abs(Number(o.steerDynState.filtYawRate)) : 0.0;
    const stableHeadingGate = Boolean(rawYawB < 0.22 && filtYawB < 0.22);

    // 5) NOT approaching Pay 'n' Spray
    const destInMinimapB = Boolean(routeB && routeB.destInMinimap === true);
    const hasDestDistB = Boolean(routeB && routeB.destDistNorm !== undefined && routeB.destDistNorm !== null && Number.isFinite(Number(routeB.destDistNorm)));
    const destDistNormB = hasDestDistB ? Number(routeB.destDistNorm) : 1.0;
    const notNearPayNSprayGate = Boolean(!destInMinimapB && destDistNormB > 0.25);

    const allGreen = Boolean(
      corridorCruiseR2 <= 0.55 &&
      roadClearGate &&
      straightAlignGate &&
      noTrafficOrBrakeGate &&
      stableHeadingGate &&
      notNearPayNSprayGate
    );
    // Gentle lane-keep cruise hold: when ALL safety/danger gates remain green and only gentle lane-centering
    // (`|lx| < 0.24`, `nav < 0.25`, `tA < 0.30`, `far < 0.32`) is active, smoothly hold/taper boosted throttle
    // (`0.54` floor) instead of slamming back to 0.34 every time the car nudges ±0.17 to center in its lane!
    const gentleLaneKeepHold = Boolean(
      !allGreen &&
      corridorCruiseR2 <= 0.55 &&
      roadClearGate &&
      noTrafficOrBrakeGate &&
      stableHeadingGate &&
      notNearPayNSprayGate &&
      !Boolean(obs.gpsUturnNeeded) &&
      Math.abs(lxVal) < 0.24 &&
      (!hasGpsB || navSteerB < 0.25) &&
      turnAheadB < 0.30 &&
      farSteerB < 0.32
    );

    if (!allGreen && !gentleLaneKeepHold) {
      state.activeSec = 0.0;
      state.boostR2 = Math.min(baseR2 > 0 ? baseR2 : 0.42, 0.42);
      state.active = false;
      return false;
    }

    if (gentleLaneKeepHold) {
      if (state.activeSec > 0.12 && state.boostR2 > 0.46) {
        // Smooth taper down toward laneKeepCapR2 (0.64) during gentle lane-keep (no abrupt throttle chop!)
        state.boostR2 = Math.max(Math.min(state.boostR2, laneKeepCapR2), state.boostR2 - 0.55 * effDt);
        act.r2 = Math.max(baseR2, state.boostR2);
        act.l2 = 0.0;
        state.active = true;
        return true;
      }
      // Also allow smooth acceleration up to laneKeepCapR2 (0.64) on clear wide boulevards during mild lane-centering
      state.activeSec += effDt * 0.75;
      if (state.activeSec > 0.12) {
        const startFloorG = Math.max(0.42, baseR2, state.boostR2);
        state.boostR2 = clamp(startFloorG + (slewPerSec * 0.75) * effDt, 0.42, laneKeepCapR2);
        act.r2 = Math.max(baseR2, state.boostR2);
        act.l2 = 0.0;
        state.active = true;
        return true;
      }
      return false;
    }

    state.activeSec += effDt;
    if (state.activeSec <= 0.12) {
      state.boostR2 = Math.max(0.42, baseR2);
      state.active = false;
      return false;
    }
    const startFloor = Math.max(0.42, baseR2, state.boostR2);
    state.boostR2 = clamp(startFloor + slewPerSec * effDt, 0.42, targetMaxR2);
    act.r2 = Math.max(baseR2, state.boostR2);
    act.l2 = 0.0;
    state.active = true;
    return true;
  }

  /**
   * Pit Stop 107 (#926 v106-pit107 — 2nd-Order F1 Control-Dynamics Steering Damper):
   * Eliminates 60Hz `std(lx)=0.451` / `max|Δlx|=1.586` steering oscillation via:
   *   1) Speed-scheduled gain `1 / (1 + k_v * v^2)` for straight/gentle tracking (preserving full authority during
   *      intentional `90°` turns `|targetLx| >= 0.55 || intentionalSharpTurn` and low-speed `< 0.15` courtyard homing),
   *   2) Low-pass filtered PD derivative damping (`lx_pd = target - Kd * d(target)/dt`) + causal LPF Hybrid Automotive
   *      ESC `flowYawRate` D-term (`tauYaw=0.060s`, smooth `0.025` deadband, light aligned / strong opposing spin-out arrest),
   *   3) Slew-rate limiter (`2.6/s` normal cruise, `4.5/s` homing, `7.5/s` emergency), with clean reset on mode/reverse changes!
   */
  function createSteeringDynamicsState() {
    return {
      initialized: false,
      prevOutLx: 0.0,
      prevTargetLx: 0.0,
      lpTarget: 0.0,
      filtDeriv: 0.0,
      filtYawRate: 0.0,
      prevBestIdx: -1,
    };
  }

  function resetSteeringDynamics(state) {
    if (!state || typeof state !== "object") return;
    state.initialized = false;
    state.prevOutLx = 0.0;
    state.prevTargetLx = 0.0;
    state.lpTarget = 0.0;
    state.filtDeriv = 0.0;
    state.filtYawRate = 0.0;
    state.prevBestIdx = -1;
  }

  function applySteeringDynamics(state, targetLx, egoSpeed, dt, opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const maxSteer = clamp(Number(o.maxSteer) || 0.85, 0.35, 1.0);
    const isHoming = Boolean(o.isHoming);
    const emergency = Boolean(o.emergency);
    const intentionalSharpTurn = Boolean(o.intentionalSharpTurn);
    const v = Number.isFinite(Number(egoSpeed)) ? Math.max(0.0, Number(egoSpeed)) : 0.0;
    // v205 Win #1 (#1907/#1908 E251 periodic ~100ms tick-gap slew-spike cure):
    // Cap non-emergency per-tick steering dynamics dt to 0.050s so 100-180ms OCR/capture hiccups NEVER multiply slew into a >=0.45 snap!
    // Emergency roadblock swerves (e.g. evade_police_swerve) keep up to 0.10s agility.
    const effDt = (Number.isFinite(Number(dt)) && Number(dt) > 1e-4) ? clamp(Number(dt), 0.005, emergency ? 0.10 : 0.050) : (1 / 60);

    const rawTarget = clamp(Number(targetLx) || 0.0, -maxSteer, maxSteer);
    // 1) Speed-scheduled gain: `1 / (1 + k_v * v^2)` for straight/gentle tracking (default `k_v = 1.70`, tunable
    //    via `o.speedKv`, e.g. `2.0` cruise / `2.4` high-speed evade to crush 0.60..0.75/s limit-cycle wobble!);
    //    preserves full authority for intentional 90° turns (`|targetLx| >= 0.55 || intentionalSharpTurn`),
    //    emergency, and low-speed `< 0.15` / homing!
    const kv = (o.speedKv !== undefined && o.speedKv !== null && Number.isFinite(Number(o.speedKv)))
      ? Math.max(0.0, Number(o.speedKv))
      : 1.70;
    const applySpeedSchedule = Boolean(!isHoming && !emergency && !intentionalSharpTurn && v >= 0.15 && Math.abs(rawTarget) < 0.55);
    const speedGain = applySpeedSchedule ? (1.0 / (1.0 + kv * v * v)) : 1.0;
    const straightDeadbandNow = Boolean(!isHoming && !emergency && !intentionalSharpTurn && Math.abs(rawTarget) < 0.075);
    const targetScaled = straightDeadbandNow ? 0.0 : clamp(rawTarget * speedGain, -maxSteer, maxSteer);

    // Stage-5.6.7b Physical 1D Horizon Visual Gyro Hybrid ESC D-Term (`obs.flowYawRate`):
    // Sign convention (verified Stage-5.6.7b `31cc055`): `flowYawRate > 0` = yawing RIGHT matching `lx > 0`.
    // Controlled by `o.enableFlowYawDamp` (defaults to single clean switch `ENABLE_VISUAL_GYRO_DAMP`).
    // Causal `tauYaw = 0.060s` LPF eliminates 1-frame `corr < 0.70`/dup dropout spikes (-33..-51% lower jerk),
    // continuous `0.025` deadband prevents threshold chatter, and asymmetric Hybrid ESC gains apply light trim
    // on aligned curves while aggressively arresting straight drift, zero-crossing overshoot, & spin-outs!
    const flowYawDampEnabled = (o.enableFlowYawDamp !== undefined) ? Boolean(o.enableFlowYawDamp) : ENABLE_VISUAL_GYRO_DAMP;
    const rawYawInput = (o.flowYawRate !== undefined && o.flowYawRate !== null)
      ? o.flowYawRate
      : (o.obs && typeof o.obs === "object" ? o.obs.flowYawRate : undefined);
    const hasFlowYawRate = flowYawDampEnabled && rawYawInput !== undefined && rawYawInput !== null && Number.isFinite(Number(rawYawInput));
    let yawDampTerm = 0.0;
    let nextFiltYaw = (state && typeof state === "object" && Number.isFinite(Number(state.filtYawRate))) ? Number(state.filtYawRate) : 0.0;
    if (hasFlowYawRate && !isHoming && !emergency && v >= 0.12) {
      const yawRaw = clamp(Number(rawYawInput), -1.0, 1.0);
      if (!state || typeof state !== "object" || !state.initialized) {
        nextFiltYaw = yawRaw;
      } else {
        const alphaYaw = effDt / (0.060 + effDt);
        nextFiltYaw = nextFiltYaw + alphaYaw * (yawRaw - nextFiltYaw);
      }
      const absYaw = Math.abs(nextFiltYaw);
      if (absYaw >= 0.025) {
        const yawEff = (nextFiltYaw >= 0 ? 1.0 : -1.0) * (absYaw - 0.025);
        const sameSignYaw = (nextFiltYaw * targetScaled) > 0 && Math.abs(targetScaled) >= 0.08;
        let kYaw;
        if (intentionalSharpTurn) {
          kYaw = sameSignYaw ? 0.08 : 0.30;
        } else if (sameSignYaw) {
          kYaw = clamp(0.18 + 0.22 * v, 0.18, 0.28);
        } else {
          kYaw = clamp(0.24 + 0.32 * v, 0.24, 0.38);
        }
        yawDampTerm = clamp(kYaw * yawEff, -0.22, 0.22);
      }
    } else {
      nextFiltYaw = 0.0;
    }

    if (!state || typeof state !== "object" || !state.initialized) {
      let initOut = clamp(targetScaled - yawDampTerm, -maxSteer, maxSteer);
      if (isHoming && Math.abs(initOut) < 0.03) initOut = 0.0;
      else if (!isHoming && !emergency && !intentionalSharpTurn && Math.abs(rawTarget) < 0.075 && Math.abs(initOut) < 0.055) initOut = 0.0;
      if (state && typeof state === "object") {
        state.initialized = true;
        state.prevOutLx = initOut;
        state.prevTargetLx = targetScaled;
        state.lpTarget = targetScaled;
        state.filtDeriv = 0.0;
        state.filtYawRate = nextFiltYaw;
      }
      return initOut;
    }

    // 2) True 2nd-order critically-damped low-pass pre-filter + PD derivative damping + filtered Hybrid ESC yaw D-term
    //    v131-pit156-human-calibrated (#1098): Widened straight-cruise center deadband (`±0.055` when `|rawTarget|<0.075`)
    //    matching human's 64.2% zero-stick calm, plus crisp `4.5/s` trail-brake turn-in (`o.trailBrakeTurnIn===true`,
    //    `tauLp=0.030, kd=0.030` matching human's `5.9/s` median corner slew!) while keeping straight cruise silky at `2.6/s`.
    const isTrailBrakeTurnIn = Boolean(o.trailBrakeTurnIn);
    const tauLp = emergency ? 0.015 : ((isHoming || isTrailBrakeTurnIn) ? 0.030 : 0.068);
    const alphaLp = effDt / (tauLp + effDt);
    state.lpTarget = state.lpTarget + alphaLp * (targetScaled - state.lpTarget);
    const rawDeriv = clamp((targetScaled - state.prevTargetLx) / effDt, -12.0, 12.0);
    const alphaD = effDt / (0.08 + effDt);
    state.filtDeriv = state.filtDeriv + alphaD * (rawDeriv - state.filtDeriv);
    state.filtYawRate = nextFiltYaw;
    const kd = (isHoming || isTrailBrakeTurnIn) ? 0.030 : (emergency ? 0.015 : 0.075);
    let lxPd = clamp(state.lpTarget - kd * state.filtDeriv - yawDampTerm, -maxSteer, maxSteer);
    // Zero-to-turn reverse derivative-kick guard: when launching a turn from exact center (`prevOutLx === 0`),
    // never let setpoint `-kd * filtDeriv` kick steering in the OPPOSITE direction of `targetScaled`!
    if (Math.abs(state.prevOutLx) < 1e-4 && Math.abs(yawDampTerm) < 1e-4 && (targetScaled * lxPd) < 0) {
      lxPd = state.lpTarget * 0.5;
    }
    if (isHoming && Math.abs(lxPd) < 0.03) {
      lxPd = 0.0;
    } else if (straightDeadbandNow && Math.abs(lxPd) < 0.055) {
      lxPd = 0.0;
    }

    // 3) Slew-rate limiter (`2.6/s` normal cruise; `4.5/s` homing & trail-brake corner turn-in; `7.5/s` emergency!)
    const maxRate = emergency ? 7.5 : ((isHoming || isTrailBrakeTurnIn) ? 4.5 : 2.6);
    const maxDelta = maxRate * effDt;
    const outLx = clamp(state.prevOutLx + clamp(lxPd - state.prevOutLx, -maxDelta, maxDelta), -maxSteer, maxSteer);
    state.prevOutLx = outLx;
    state.prevTargetLx = targetScaled;
    return outLx;
  }

  /**
   * Feature-detection predicate for Stage-5 native Swift perception structs (`obs.lane`, `obs.traffic`, `obs.route`).
   * Returns false when all three are absent -> 100% zero-overhead backward compatibility!
   */
  function hasStage5Chassis(obs) {
    if (!obs || typeof obs !== "object") return false;
    return Boolean(
      (obs.lane && typeof obs.lane === "object") ||
      (obs.traffic && typeof obs.traffic === "object") ||
      (obs.route && typeof obs.route === "object")
    );
  }

  /**
   * Stage-5 Reusable Driving Chassis (`v61-stage5`):
   * Feature-detected integration of:
   *   1) `obs.lane` (Metal GPU 720p): double-yellow keep-right (`yellowConf >= 0.45`), gentle right-lane centering
   *      (`rightLaneX`), and active pull-back to asphalt when `onSidewalkRisk >= 0.55`.
   *   2) `obs.traffic` (`SemSeg Vehicle` + depth): smooth `leadCar` ACC speed-matching (`dist 0.22..0.48` or
   *      `closingRate > 0.12`), smooth `openLaneMask` overtake (`±0.32` respecting `yellowLineX` & `poleProx9`),
   *      and close-range (`dist < 0.20`) coast/brake (`l2` ONLY when `egoSpeed >= 0.18`).
   *   3) `obs.route` (4-point minimap lookahead): early pre-braking (`turnAheadDeg`) + precision Pay 'n' Spray
   *      garage entry (`destInMinimap && destDistNorm < 0.35`, aligning to `destBearing` at `r2 <= 0.32`).
   * Always enforces strict `r2` vs `l2` mutual exclusion!
   */
  function applyStage5DrivingChassis(obs, baseAct, opts) {
    const out = Object.assign({}, baseAct);
    if (!hasStage5Chassis(obs)) return out;
    const vfdS5 = resolveVehicleFrameSensors(obs);
    if (vfdS5.depthInvalidOutOfFov) {
      out.l2 = 0.0;
      const oofCapS5 = (opts && opts.mode === "evade") ? 0.48 : 0.30;
      out.r2 = Math.min(clamp(Number(out.r2) || 0.0, 0.0, 1.0), oofCapS5);
      return out;
    }
    const cfg = opts && typeof opts === "object" ? opts : {};
    const mode = cfg.mode || "cruise"; // "cruise" | "evade"
    const maxSteer = clamp(Number(cfg.maxSteer) || 0.85, 0.25, 1.0);
    const uC = Number.isFinite(Number(cfg.uC)) ? Number(cfg.uC) : 0.80;
    const hasEgoField = Boolean(cfg.hasEgoField);
    const egoSpeed = Number.isFinite(Number(cfg.egoSpeed)) ? Number(cfg.egoSpeed) : 0.0;
    const minimapConf = Number.isFinite(Number(cfg.minimapConf)) ? Number(cfg.minimapConf) : (Number(obs.minimapGpsConf) || 0.0);
    const xNav = (cfg.xNav !== undefined && cfg.xNav !== null && Number.isFinite(Number(cfg.xNav))) ? Number(cfg.xNav) : null;
    const pole9 = Array.isArray(cfg.poleProx9) && cfg.poleProx9.length === 9
      ? cfg.poleProx9
      : (Array.isArray(obs.poleProx9) && obs.poleProx9.length === 9 ? obs.poleProx9 : null);
    const R = Array.isArray(cfg.R) && cfg.R.length === 9
      ? cfg.R
      : (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9 ? obs.corridorRoad9 : null);

    let lx = clamp(Number(out.lx) || 0.0, -maxSteer, maxSteer);
    let r2 = clamp(Number(out.r2) || 0.0, 0.0, 1.0);
    let l2 = clamp(Number(out.l2) || 0.0, 0.0, 1.0);

    const maxLeftPole = pole9 ? Math.max(Number(pole9[0]) || 0, Number(pole9[1]) || 0, Number(pole9[2]) || 0) : 0.0;
    const maxRightPole = pole9 ? Math.max(Number(pole9[6]) || 0, Number(pole9[7]) || 0, Number(pole9[8]) || 0) : 0.0;
    const leftRoadMax = R ? Math.max(Number(R[0]) || 0, Number(R[1]) || 0, Number(R[2]) || 0) : 0.0;
    const rightRoadMax = R ? Math.max(Number(R[6]) || 0, Number(R[7]) || 0, Number(R[8]) || 0) : 0.0;

    const lane = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
    const traffic = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const route = (obs.route && typeof obs.route === "object") ? obs.route : null;

    const yellowConf = lane ? (Number(lane.yellowConf) || 0.0) : 0.0;
    const hasYellowX = Boolean(lane && lane.yellowLineX !== undefined && lane.yellowLineX !== null && Number.isFinite(Number(lane.yellowLineX)));
    const yellowLineX = hasYellowX ? clamp(Number(lane.yellowLineX), -1.0, 1.0) : -1.0;
    const laneConf = lane ? (Number(lane.laneConf) || 0.0) : 0.0;
    const hasRightLaneX = Boolean(lane && lane.rightLaneX !== undefined && lane.rightLaneX !== null && Number.isFinite(Number(lane.rightLaneX)));
    const rightLaneX = hasRightLaneX ? clamp(Number(lane.rightLaneX), -1.0, 1.0) : 0.0;
    const onSidewalkRisk = lane ? clamp(Number(lane.onSidewalkRisk) || 0.0, 0.0, 1.0) : 0.0;

    const destInMinimap = Boolean(route && route.destInMinimap === true);
    const hasDestDist = Boolean(route && route.destDistNorm !== undefined && route.destDistNorm !== null && Number.isFinite(Number(route.destDistNorm)));
    const destDistNorm = hasDestDist ? clamp(Number(route.destDistNorm), 0.0, 1.0) : 1.0;
    const garageEntryMode = Boolean(destInMinimap && destDistNorm < 0.35);

    const intentionalLeftTurn = Boolean(
      (minimapConf >= 0.45 && xNav !== null && xNav <= -0.45) ||
      (garageEntryMode && (Number(route.destBearing) || 0) <= -0.35)
    );

    // 1) obs.lane: Double-yellow keep-right, gentle right-lane centering, and active sidewalk pull-back
    let overtakingActive = false;
    if (lane && !garageEntryMode) {
      if (onSidewalkRisk >= 0.55) {
        let asphaltDir = -1.0;
        if (laneConf >= 0.35 && hasRightLaneX && Math.abs(rightLaneX) >= 0.08) {
          asphaltDir = rightLaneX >= 0 ? 1.0 : -1.0;
        } else if (R && Math.abs(leftRoadMax - rightRoadMax) >= 0.12) {
          asphaltDir = leftRoadMax > rightRoadMax ? -1.0 : 1.0;
        } else if (Number.isFinite(Number(obs.roadCenterX)) && Math.abs(Number(obs.roadCenterX)) >= 0.08) {
          asphaltDir = Number(obs.roadCenterX) >= 0 ? 1.0 : -1.0;
        }
        const pullMag = clamp(0.38 + (onSidewalkRisk - 0.55) * 0.35, 0.38, 0.54);
        if (lx * asphaltDir < pullMag) {
          lx = clamp(asphaltDir * pullMag, -maxSteer, maxSteer);
        }
        r2 = Math.min(r2, mode === "evade" ? 0.52 : 0.38);
      } else {
        const farSteerS5 = (obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer)))
          ? clamp(Number(obs.minimapFarSteer), -1.0, 1.0)
          : null;
        const leftTurnAheadS5 = Boolean(minimapConf >= 0.55 && farSteerS5 !== null && farSteerS5 <= -0.25);
        // v163-pit190 (#1306 E190 c06 f=1924..1940 & f=2880):
        // 1) Require `yellowLineX <= 0.45` so a far-right painted yellow curb (`+0.67..+0.84`) NEVER forces
        //    `keepRightMin = +0.460` right over the curb onto the sidewalk! Also yield on upcoming left turns (`far <= -0.25`).
        // 2) Do NOT let `rightLaneX` blend OPPOSITE to high-confidence live GPS (`minimapConf >= 0.65`).
        if (yellowConf >= 0.18 && hasYellowX && yellowLineX > -0.10 && yellowLineX <= 0.45 && !intentionalLeftTurn && !leftTurnAheadS5 && maxRightPole < 0.78) {
          const keepRightMin = clamp((yellowLineX + 0.24) * 0.85, 0.18, 0.46);
          if (lx < keepRightMin) lx = clamp(keepRightMin, -maxSteer, maxSteer);
        } else if (laneConf >= 0.45 && hasRightLaneX && uC >= 0.48 && (xNav === null || Math.abs(xNav) < 0.35)) {
          const laneOpposesLiveGps = Boolean(
            minimapConf >= 0.65 && (
              (xNav !== null && (xNav * rightLaneX) <= -0.05) ||
              (farSteerS5 !== null && (farSteerS5 * rightLaneX) <= -0.10)
            )
          );
          if (!laneOpposesLiveGps) {
            const laneTarget = clamp(rightLaneX * 0.85, -0.45, 0.45);
            // Pit Stop 146 (#1052 v126-pit146): Never dilute a stronger same-direction curb-recovery steer back toward 0!
            const sameDirStronger = (lx * laneTarget > 0) && (Math.abs(lx) > Math.abs(laneTarget));
            if (!sameDirStronger) {
              const laneBlend = (laneConf >= 0.55 && Math.abs(rightLaneX) >= 0.42) ? 0.40 : 0.30;
              lx = clamp((1.0 - laneBlend) * lx + laneBlend * laneTarget, -maxSteer, maxSteer);
            }
          }
        }
      }
    }

    // 2) obs.traffic: leadCar ACC speed-matching, smooth openLaneMask overtake (±0.32), close-range coast/brake
    //    v108-user-driving-polish (#941 Item 5 — Stop Ramming Visible Cars Ahead!):
    //    - Widened horizontal corridor from `|leadCar.cx| <= 0.38` to `|leadCar.cx| <= 0.52` (still ignores far side-parked `|cx|=0.60`!).
    //    - Earlier smooth close-range braking at `dist < 0.32` (was 0.20), respecting `egoSpeed >= 0.16` anti-reverse guard,
    //      while smoothly steering into clear adjacent lanes (`openLaneMask` / lowest `vehProx9`)!
    //    - Independent center `vehProx9[3..5] >= 0.48` anti-ramming guard cuts throttle, applies smooth brake, & steers into clearest lane!
    const blindSpotLeft = traffic ? clamp(Number(traffic.blindSpotLeft) || 0.0, 0.0, 1.0) : 0.0;
    const blindSpotRight = traffic ? clamp(Number(traffic.blindSpotRight) || 0.0, 0.0, 1.0) : 0.0;
    const leadCar = (traffic && traffic.leadCar && typeof traffic.leadCar === "object") ? traffic.leadCar : null;
    const leadCx = (leadCar && leadCar.cx !== undefined && leadCar.cx !== null && Number.isFinite(Number(leadCar.cx)))
      ? Number(leadCar.cx)
      : 0.0;
    const maskTraffic = (traffic && Array.isArray(traffic.openLaneMask) && traffic.openLaneMask.length >= 3)
      ? traffic.openLaneMask
      : [false, false, false];
    const leftFreeRawT = Boolean(maskTraffic[0] === true || Number(maskTraffic[0]) >= 0.5);
    const rightFreeRawT = Boolean(maskTraffic[2] === true || Number(maskTraffic[2]) >= 0.5);
    const rightSafeT = Boolean(rightFreeRawT && maxRightPole < 0.72 && onSidewalkRisk < 0.55 && blindSpotRight < 0.45);
    const yellowBlocksLeftT = Boolean(yellowConf >= 0.18 && hasYellowX && yellowLineX > -0.22);
    const leftSafeT = Boolean(leftFreeRawT && maxLeftPole < 0.72 && !yellowBlocksLeftT && blindSpotLeft < 0.45);
    const hasVehProx9T = Boolean(traffic && Array.isArray(traffic.vehProx9) && traffic.vehProx9.length === 9);
    const centerVehProx = hasVehProx9T
      ? Math.max(Number(traffic.vehProx9[3]) || 0, Number(traffic.vehProx9[4]) || 0, Number(traffic.vehProx9[5]) || 0)
      : 0.0;
    const leftVehProxAvg = hasVehProx9T
      ? ((Number(traffic.vehProx9[0]) || 0) + (Number(traffic.vehProx9[1]) || 0) + (Number(traffic.vehProx9[2]) || 0)) / 3.0
      : 0.5;
    const rightVehProxAvg = hasVehProx9T
      ? ((Number(traffic.vehProx9[6]) || 0) + (Number(traffic.vehProx9[7]) || 0) + (Number(traffic.vehProx9[8]) || 0)) / 3.0
      : 0.5;

    // v108-user-driving-polish (#941 Item 5): Imminent car-collision braking only needs genuine forward roll
    // (`minimapDiff >= 3.5` when available, + `egoSpeed >= 0.16` anti-reverse guard + `0.65s` fwdBrakePulse cap)
    // so city-speed (`mm = 5..9`) stops cleanly behind visible cars without waiting for highway `mm >= 10.0`!
    const rollingForCarBrake = (obs.minimapDiff === undefined || obs.minimapDiff === null || !Number.isFinite(Number(obs.minimapDiff)))
      ? true
      : (Number(obs.minimapDiff) >= 3.5);
    let closeLeadBraked = false;
    if (leadCar && leadCar.present === true && Math.abs(leadCx) <= 0.52) {
      const dist = clamp(Number(leadCar.dist !== undefined ? leadCar.dist : 1.0), 0.0, 1.0);
      const closing = Number(leadCar.closingRate) || 0.0;

      if (dist < 0.32 || (dist <= 0.45 && closing >= 0.18)) {
        // v127-pit148 (#1069 Direct User Driving Physics — Brake-First Traffic Avoidance):
        // Step 1 is ALWAYS Brake + Steer (`r2 = 0, l2 = 0.35..0.70` when `egoSpeed >= 0.22`, smooth `0.18..0.55`
        // at `0.16..0.22` for close `dist < 0.32`, pure coast `r2 = 0, l2 = 0` below `0.16`) while smoothly steering
        // into the open adjacent lane (`openLaneMask` / lowest `vehProx9`)!
        closeLeadBraked = true;
        r2 = 0.0;
        if (hasEgoField && egoSpeed >= 0.22 && rollingForCarBrake) {
          l2 = Math.max(l2, clamp(0.42 + (0.36 - Math.min(dist, 0.36)) * 1.55 + Math.max(0.0, closing) * 0.80, 0.42, 0.85));
        } else if (dist < 0.32 && (!hasEgoField || egoSpeed >= 0.16) && rollingForCarBrake) {
          l2 = Math.max(l2, clamp((0.36 - dist) * 1.9 + Math.max(0.0, closing) * 0.55, 0.18, 0.55));
        } else {
          l2 = 0.0;
        }
        // Smoothly steer into clear adjacent lane while decelerating around the stopped/closing car!
        if (!garageEntryMode && (rightSafeT || leftSafeT)) {
          const evPassDir = (rightSafeT && leftSafeT)
            ? ((rightVehProxAvg <= leftVehProxAvg && rightRoadMax >= leftRoadMax - 0.08) ? 1.0 : -1.0)
            : (rightSafeT ? 1.0 : -1.0);
          lx = clamp(lx + evPassDir * 0.32, -maxSteer, maxSteer);
        }
      } else if (dist <= 0.52 || closing > 0.10) {
        if (!garageEntryMode && (rightSafeT || leftSafeT)) {
          let passDir = 0;
          if (rightSafeT && leftSafeT) {
            passDir = (rightRoadMax >= leftRoadMax - 0.08) ? 1.0 : -1.0;
          } else {
            passDir = rightSafeT ? 1.0 : -1.0;
          }
          lx = clamp(lx + passDir * 0.32, -maxSteer, maxSteer);
          r2 = Math.min(r2, mode === "evade" ? 0.48 : 0.44);
          overtakingActive = true;
        } else {
          // Smooth ACC speed-matching behind leadCar (Brake-First if closing >= 0.18 at speed!)
          if (closing >= 0.18 && (!hasEgoField || egoSpeed >= 0.22) && rollingForCarBrake) {
            r2 = 0.0;
            l2 = Math.max(l2, clamp(0.35 + (closing - 0.18) * 0.90, 0.35, 0.62));
          } else {
            const distScale = clamp((dist - 0.22) / 0.30, 0.22, 0.85);
            const closePen = clamp(Math.max(0.0, closing - 0.06) * 1.1, 0.0, 0.35);
            const accScale = clamp(distScale - closePen, 0.18, 0.85);
            const accCap = mode === "evade" ? 0.52 : 0.34;
            r2 = Math.min(r2 * accScale, accCap);
          }
        }
      }
    }

    // 2b) v108-user-driving-polish (#941 Item 5) + v127-pit148 (#1069 Brake-First `vehProx9` Guard):
    //     Catches visible cars ahead even when `leadCar` isn't locked or is partially offset:
    //     cuts throttle, applies Brake-First (`l2 = 0.35..0.65` at `egoSpeed >= 0.22`), and steers into clearest lane!
    if (centerVehProx >= 0.48 && !overtakingActive) {
      if (!garageEntryMode) {
        let clearDir = 0;
        if (rightSafeT || leftSafeT) {
          clearDir = (rightSafeT && leftSafeT)
            ? (rightVehProxAvg <= leftVehProxAvg ? 1.0 : -1.0)
            : (rightSafeT ? 1.0 : -1.0);
        } else if (hasVehProx9T) {
          const canGoRight = maxRightPole < 0.72 && onSidewalkRisk < 0.55 && blindSpotRight < 0.45 && rightVehProxAvg < 0.35;
          const canGoLeft = maxLeftPole < 0.72 && !yellowBlocksLeftT && blindSpotLeft < 0.45 && leftVehProxAvg < 0.35;
          if (canGoRight && canGoLeft) {
            clearDir = rightVehProxAvg <= leftVehProxAvg ? 1.0 : -1.0;
          } else if (canGoRight) {
            clearDir = 1.0;
          } else if (canGoLeft) {
            clearDir = -1.0;
          }
        }
        if (clearDir !== 0 && !closeLeadBraked) {
          lx = clamp(lx + clearDir * 0.28, -maxSteer, maxSteer);
        }
      }
      if (centerVehProx >= 0.68) {
        r2 = 0.0;
        if (hasEgoField && egoSpeed >= 0.22 && rollingForCarBrake) {
          l2 = Math.max(l2, clamp(0.35 + (centerVehProx - 0.60) * 0.90, 0.35, 0.65));
        } else if ((!hasEgoField || egoSpeed >= 0.16) && rollingForCarBrake) {
          l2 = Math.max(l2, clamp((centerVehProx - 0.52) * 1.15, 0.18, 0.50));
        } else {
          l2 = 0.0;
        }
      } else {
        r2 = Math.min(r2, mode === "evade" ? 0.45 : 0.25);
        if (!rightSafeT && !leftSafeT && (!hasEgoField || egoSpeed >= 0.22) && rollingForCarBrake) {
          r2 = 0.0;
          l2 = Math.max(l2, 0.35);
        }
      }
    }

    // 3) obs.route: 4-point early turn pre-braking + Final 0.15mi (`destInMinimap`) Early-Brake & High-Authority Turn Guard
    //    + precision Pay 'n' Spray garage entry (`destInMinimap && destDistNorm < 0.35`)
    if (route && route.active !== false) {
      const turnDeg = Math.abs(Number(route.turnAheadDeg) || 0.0);
      const mmTurnAhead = Number.isFinite(Number(obs.minimapTurnAhead)) ? Number(obs.minimapTurnAhead) : 0.0;
      const mmFarSteer = Number.isFinite(Number(obs.minimapFarSteer)) ? clamp(Number(obs.minimapFarSteer), -1.0, 1.0) : 0.0;
      const mmNearSteer = Number.isFinite(Number(obs.minimapNearSteer))
        ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0)
        : (Number.isFinite(Number(obs.minimapNavSteer)) ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0) : 0.0);
      // Pit Stop 69 (#787 Epoch 69 c07 0.11mi destInMinimap final-turn overpass overshoot!):
      // When `destInMinimap === true` and a final-block turn is ahead (`minimapTurnAhead >= 0.45` || `|minimapFarSteer| >= 0.55`),
      // smoothly pre-brake if `egoSpeed >= 0.28` (strict anti-reverse-gear >= 0.18!), cap `r2 <= 0.42`, and commit hard to GPS steer!
      const destFinalTurnGuard = Boolean(
        destInMinimap && !garageEntryMode &&
        (mmTurnAhead >= 0.45 || Math.abs(mmFarSteer) >= 0.55)
      );
      const hasRawNearS5 = obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer));
      const farOnlyStraightDestS5 = Boolean(hasRawNearS5 && Math.abs(mmNearSteer) < 0.25 && Math.abs(mmFarSteer) >= 0.25);
      // v183-sharp-90deg-turn-commit-cure (E213 c16 f=0..110 `57 ft` early sidewalk mount into restaurant):
      // When `minimapNearSteer` proves the road right ahead is STILL STRAIGHT (`|near|<0.25`) AND destination is still
      // far (`destDistNorm >= 0.55` with closed side/sidewalk OR `>= 0.80`), keep early speed slowdown/pre-braking,
      // but DO NOT yank steering onto the sidewalk via `mmFarSteer`! (Preserves Pit Stop 69: `near=-0.65, dd=0.52`!)
      const destSideBlockedS5 = Boolean(
        farOnlyStraightDestS5 && destDistNorm >= 0.55 && (
          destDistNorm >= 0.80 ||
          (mmFarSteer > 0 && rightRoadMax < 0.40) ||
          (mmFarSteer < 0 && leftRoadMax < 0.40) ||
          onSidewalkRisk >= 0.30
        )
      );
      const fastPreBrakeS5 = canPreTurnBrake(obs);
      if (destFinalTurnGuard) {
        if (!destSideBlockedS5) {
          const turnTargetSteer = Math.abs(mmNearSteer) >= 0.28
            ? mmNearSteer
            : (Math.abs(mmFarSteer) >= 0.28 ? mmFarSteer : clamp(Number(route.destBearing) || 0.0, -1.0, 1.0));
          if (Math.abs(turnTargetSteer) >= 0.22 && uC >= 0.26) {
            const turnSign = turnTargetSteer >= 0 ? 1.0 : -1.0;
            const commitMag = clamp(Math.max(Math.abs(turnTargetSteer) * 0.92, 0.62), 0.62, maxSteer);
            lx = clamp(0.20 * lx + 0.80 * (turnSign * commitMag), -maxSteer, maxSteer);
          }
        }
        if (hasEgoField && egoSpeed >= 0.28 && fastPreBrakeS5) {
          r2 = 0.0;
          l2 = Math.max(l2, clamp(0.22 + (egoSpeed - 0.28) * 0.80, 0.22, 0.42));
        } else {
          r2 = Math.min(r2, 0.42);
          if (hasEgoField && (egoSpeed < 0.18 || !fastPreBrakeS5)) l2 = 0.0;
        }
      } else if (!garageEntryMode && turnDeg >= 45.0) {
        if (turnDeg >= 70.0 && (!hasEgoField || egoSpeed >= 0.30) && fastPreBrakeS5) {
          if (!hasEgoField || egoSpeed >= 0.18) {
            r2 = 0.0;
            l2 = Math.max(l2, clamp(0.18 + Math.max(0.0, egoSpeed - 0.30) * 0.8, 0.18, 0.34));
          }
        } else if (!hasEgoField || egoSpeed >= 0.24) {
          r2 = Math.min(r2, turnDeg >= 70.0 ? (mode === "evade" ? 0.48 : 0.36) : (mode === "evade" ? 0.58 : 0.38));
        }
      }
      if (garageEntryMode) {
        const destBearing = clamp(Number(route.destBearing) || 0.0, -1.0, 1.0);
        if (uC >= 0.24) {
          const baySteer = clamp(destBearing * 0.95, -maxSteer, maxSteer);
          lx = clamp(0.30 * lx + 0.70 * baySteer, -maxSteer, maxSteer);
        }
        if (hasEgoField && egoSpeed >= 0.30 && fastPreBrakeS5) {
          r2 = 0.0;
          l2 = Math.max(l2, 0.22);
        } else if (l2 <= 0.05) {
          r2 = clamp(Math.min(r2 > 0 ? r2 : 0.30, 0.32), 0.22, 0.32);
          l2 = 0.0;
        }
      }

      // Pit Stop 77 (#814 Fix #1 — Final-0.10 mi `destInMinimap` Slow-Crawl & Sidewalk-Curb Cure):
      // When inside the final 0.15 mi (`destInMinimap === true`) crawling slowly (`minimapDiff < 4.5`) with open
      // road ahead (`centerRoad >= 0.35`, `uC >= 0.35`, `riskProb < 0.55`) and no close in-lane leadCar,
      // hold a confident minimum roll (`r2 >= 0.36`, `l2 = 0`) and nudge cleanly off sidewalk curbs (`onSidewalkRisk >= 0.35`)!
      const hasMmS5 = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmS5 = hasMmS5 ? Number(obs.minimapDiff) : 99.0;
      const riskS5 = Number(obs.rawNeuralRiskProb) || 0.0;
      const centerRoadS5 = R ? ((Number(R[3]) + Number(R[4]) + Number(R[5])) / 3.0) : 0.50;
      const closeInLaneLeadS5 = Boolean(leadCar && leadCar.present === true && Math.abs(leadCx) <= 0.52 && Number(leadCar.dist) < 0.32);
      if (destInMinimap && hasMmS5 && mmS5 < 4.5 && uC >= 0.35 && centerRoadS5 >= 0.35 && riskS5 < 0.55 && !closeInLaneLeadS5) {
        l2 = 0.0;
        r2 = Math.max(r2, garageEntryMode ? 0.32 : 0.36);
        if (onSidewalkRisk >= 0.35) {
          const curbOffSign = (laneConf >= 0.35 && hasRightLaneX && Math.abs(rightLaneX) >= 0.08)
            ? (rightLaneX >= 0 ? 1.0 : -1.0)
            : (leftRoadMax >= rightRoadMax ? -1.0 : 1.0);
          if (lx * curbOffSign < 0.28) {
            lx = clamp(curbOffSign * 0.32, -maxSteer, maxSteer);
          }
        }
      } else if (!garageEntryMode && hasMmS5 && mmS5 < 4.5 && uC >= 0.55 && riskS5 < 0.45 && !closeInLaneLeadS5 && Math.abs(lx) >= 0.35) {
        // Pit Stop 81 (#827 E81 c06 `0.15 mi 左轉 69 英尺`): preserve >= 0.42 sharp-turn launch floor through Stage-5 chassis!
        l2 = 0.0;
        r2 = Math.max(r2, 0.42);
      }
    }

    // 3b) Stage-5.3 Blind-Spot Side-Collision Steering Deflection (`blindSpotLeft/Right >= 0.45`):
    // v138-pit163 (#1129 E163 c06 f=2440..2550 & c07 f=3600): Filter static bottom-corner parked/ego-fender boxes
    // (`isParked === true && |cx| >= 0.72 && cy >= 0.68 && |relVx| <= 0.18`) when `traffic.cars` is populated so
    // an ego fender / curb shadow NEVER vetoes a `+0.86` Mint-Cyan GPS right turn into `-0.14` left counter-steer!
    // (When `traffic.cars` is omitted or a genuine moving side car is present, full side-collision protection stays active!)
    const gpsConfBs = Number(obs.minimapGpsConf) || 0.0;
    const navSteerBs = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
      ? Number(obs.minimapNearSteer)
      : ((obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer))) ? Number(obs.minimapNavSteer) : 0.0);
    const carsArrBs = (traffic && Array.isArray(traffic.cars)) ? traffic.cars : null;
    const hasMovingSideCar = (sideSign) => {
      if (!carsArrBs || carsArrBs.length === 0) return true;
      for (let ci = 0; ci < carsArrBs.length; ci++) {
        const car = carsArrBs[ci];
        if (!car) continue;
        const cxC = Number(car.cx) || 0;
        const cyC = Number(car.cy) || 0;
        const dC = Number(car.dist !== undefined ? car.dist : 1.0);
        const parkedCornerFender = Boolean(
          car.isParked === true &&
          Math.abs(cxC) >= 0.72 &&
          cyC >= 0.68 &&
          Math.abs(Number(car.relVx) || 0) <= 0.18
        );
        if ((sideSign > 0 ? cxC >= 0.45 : cxC <= -0.45) && dC < 0.35 && !parkedCornerFender) {
          return true;
        }
      }
      return false;
    };
    const effBlindRight = (blindSpotRight >= 0.45 && hasMovingSideCar(1)) ? blindSpotRight : 0.0;
    const effBlindLeft = (blindSpotLeft >= 0.45 && hasMovingSideCar(-1)) ? blindSpotLeft : 0.0;
    const hoodBs = (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3) ? obs.upperHoodLCR : [0.80, uC, 0.80];
    const uLBs = Number.isFinite(Number(hoodBs[0])) ? Number(hoodBs[0]) : 0.80;
    const uRBs = Number.isFinite(Number(hoodBs[2])) ? Number(hoodBs[2]) : 0.80;
    const urgentRightTurnBs = Boolean(gpsConfBs >= 0.50 && navSteerBs >= 0.50 && uRBs >= 0.60 && maxRightPole < 0.60);
    const urgentLeftTurnBs = Boolean(gpsConfBs >= 0.50 && navSteerBs <= -0.50 && uLBs >= 0.60 && maxLeftPole < 0.60);

    if (effBlindLeft >= 0.45 && effBlindRight >= 0.45) {
      // Squeezed between cars on BOTH sides -> hold steady straight lane!
      lx = clamp(lx, -0.10, 0.10);
    } else if (effBlindRight >= 0.45) {
      const dampR = clamp(1.0 - (effBlindRight - 0.45) / 0.45, 0.0, 1.0);
      if (urgentRightTurnBs) {
        if (lx > 0.25 * dampR + 0.10) lx = 0.25 * dampR + 0.10;
        if (l2 <= 0.05) r2 = Math.min(r2, 0.24);
      } else {
        if (lx > 0.08 * dampR) lx = 0.08 * dampR;
        if (effBlindRight >= 0.70 && maxLeftPole < 0.72 && lx > -0.14) {
          lx = -0.14;
        }
      }
    } else if (effBlindLeft >= 0.45) {
      const dampL = clamp(1.0 - (effBlindLeft - 0.45) / 0.45, 0.0, 1.0);
      if (urgentLeftTurnBs) {
        if (lx < -(0.25 * dampL + 0.10)) lx = -(0.25 * dampL + 0.10);
        if (l2 <= 0.05) r2 = Math.min(r2, 0.24);
      } else {
        if (lx < -0.08 * dampL) lx = -0.08 * dampL;
        if (effBlindLeft >= 0.70 && maxRightPole < 0.72 && lx < 0.14) {
          lx = 0.14;
        }
      }
    }

    // 3c) Pit Stop 70 (#791 Epoch 70 c06/c07 cabin cruiser boat rejection):
    // When `in_vehicle` has `minimapGeo.waterAhead >= 0.50 && minimapGeo.roadAhead < 0.05` (with `landConf >= 0.35`),
    // we are piloting a watercraft! NEVER drive deeper into open water — steer directly toward `landBearing`!
    const geoDrive = readMinimapGeoShield(obs);
    if (geoDrive && geoDrive.waterAhead >= 0.50 && geoDrive.roadAhead < 0.05) {
      const landSign = Math.abs(geoDrive.landBearing) >= 0.15
        ? (geoDrive.landBearing >= 0 ? 1.0 : -1.0)
        : (geoDrive.waterRight >= geoDrive.waterLeft ? -1.0 : 1.0);
      lx = clamp(
        Math.abs(geoDrive.landBearing) >= 0.25 ? (geoDrive.landBearing * 0.95) : (landSign * 0.78),
        -maxSteer,
        maxSteer
      );
      r2 = clamp(Math.min(r2 > 0 ? r2 : 0.42, 0.45), 0.30, 0.45);
      l2 = 0.0;
    }

    // Pit Stop 71 (#794) + v108-user-driving-polish (#941 Item 5):
    // Real-Odometer Brake Gate inside Stage-5 chassis:
    // - Imminent car-collision anti-ramming (`leadCar dist < 0.32` or `centerVehProx >= 0.48..0.68`) uses `rollingForCarBrake` (`mm >= 3.5`)
    //   so city-speed (`mm = 5..9`) stops cleanly behind visible cars instead of ramming them!
    // - Pre-turn / ACC speed-cap braking keeps high-speed `canBrakeForward` (`mm >= 10.0`).
    const imminentCarAntiRam = Boolean(
      closeLeadBraked ||
      centerVehProx >= 0.68 ||
      (centerVehProx >= 0.48 && !rightSafeT && !leftSafeT)
    );
    const brakeAllowedHere = imminentCarAntiRam ? rollingForCarBrake : canBrakeForward(obs);
    if (l2 > 0.0 && !brakeAllowedHere) {
      l2 = 0.0;
      const closeLeadNow = Boolean(
        (leadCar && leadCar.present === true && Math.abs(leadCx) <= 0.52 && Number(leadCar.dist) < 0.32) ||
        centerVehProx >= 0.68
      );
      if (r2 < 0.15 && !closeLeadNow && uC >= 0.35) {
        r2 = mode === "evade" ? 0.48 : 0.28;
      }
    }

    // Strict r2 vs l2 mutual exclusion (Pit Stop 59 invariant!)
    if (l2 > 0.05) {
      r2 = 0.0;
    } else if (r2 > 0.05) {
      l2 = 0.0;
    }

    out.lx = clamp(lx, -maxSteer, maxSteer);
    out.r2 = clamp(r2, 0.0, 1.0);
    out.l2 = clamp(l2, 0.0, 1.0);
    if (overtakingActive || garageEntryMode) {
      out._stage5GarageEntry = garageEntryMode;
      out._stage5Overtaking = overtakingActive;
    }
    return out;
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
   * Stage-5.2 Minimap Water & Road Radar (`obs.minimapGeo`, #762):
   * Feature-detected helper returning water-cliff & land-bearing guidance whenever `landConf >= 0.35`
   * (zeroed automatically by Swift when red/blue police minimap flashes wash out colors!).
   * Returns null when `obs.minimapGeo` is absent -> 100% backward-compatible on Stage-5.1!
   */
  function readMinimapGeoShield(obs) {
    if (!obs || !obs.minimapGeo || typeof obs.minimapGeo !== "object") return null;
    const g = obs.minimapGeo;
    const landConf = clamp(Number(g.landConf) || 0.0, 0.0, 1.0);
    if (landConf < 0.30) return null;
    const waterAhead = clamp(Number(g.waterAhead) || 0.0, 0.0, 1.0);
    const waterLeft = clamp(Number(g.waterLeft) || 0.0, 0.0, 1.0);
    const waterRight = clamp(Number(g.waterRight) || 0.0, 0.0, 1.0);
    const roadAhead = clamp(Number(g.roadAhead) || 0.0, 0.0, 1.0);
    const landBearing = clamp(Number(g.landBearing) || 0.0, -1.0, 1.0);
    const cliffActive = waterAhead >= 0.32;
    // Pit Stop 123 (#989 v116-pit123 E123 c01): Cross-check body-arrow-relative `landBearing` against
    // 100% camera-relative `corridorRoad9` (`[0..3]` LEFT vs `[5..8]` RIGHT) on dry ground!
    let roadDrySign = 0;
    const r9Geo = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
    if (r9Geo && obs.s1 !== "in_water") {
      const rLeftAvg = ((Number(r9Geo[0]) || 0) + (Number(r9Geo[1]) || 0) + (Number(r9Geo[2]) || 0) + (Number(r9Geo[3]) || 0)) * 0.25;
      const rRightAvg = ((Number(r9Geo[5]) || 0) + (Number(r9Geo[6]) || 0) + (Number(r9Geo[7]) || 0) + (Number(r9Geo[8]) || 0)) * 0.25;
      if ((rRightAvg - rLeftAvg) >= 0.25 && rRightAvg >= 0.30) roadDrySign = 1.0;
      else if ((rLeftAvg - rRightAvg) >= 0.25 && rLeftAvg >= 0.30) roadDrySign = -1.0;
    }
    const rawSafeTurn = Math.abs(landBearing) >= 0.15
      ? landBearing
      : (waterRight >= waterLeft ? -0.82 : 0.82);
    const rawSafeSign = rawSafeTurn >= 0 ? 1.0 : -1.0;
    const roadVetoedMinimap = Boolean(roadDrySign !== 0 && roadDrySign !== rawSafeSign);
    const safeSign = roadDrySign !== 0 ? roadDrySign : rawSafeSign;
    const safeTurn = roadVetoedMinimap ? (safeSign * Math.max(0.85, Math.abs(rawSafeTurn))) : rawSafeTurn;
    // Pit Stop 70 + Pit Stop 72 (#798): Zero-Forward-On-Cliff Water Shield!
    //   - `waterAhead >= 0.50`: actively step BACKWARD (`ly = +0.50`) + pivot along `safeSign`!
    //   - `0.32 <= waterAhead < 0.50`: pivot strictly IN PLACE (`ly = 0.0`) along `safeSign`!
    const cliffLy = waterAhead >= 0.50 ? 0.50 : (waterAhead >= 0.32 ? 0.0 : -0.45);
    const cliffLx = waterAhead >= 0.32 ? clamp(safeSign * 0.85, -0.85, 0.85) : clamp(safeTurn * 0.90, -0.85, 0.85);
    const cliffRx = clamp(safeSign * 0.42, -0.42, 0.42);
    return {
      waterAhead: waterAhead,
      waterLeft: waterLeft,
      waterRight: waterRight,
      roadAhead: roadAhead,
      landBearing: landBearing,
      landConf: landConf,
      cliffActive: cliffActive,
      hardCliff: waterAhead >= 0.32,
      safeTurn: clamp(safeTurn, -1.0, 1.0),
      safeSign: safeSign,
      roadDrySign: roadDrySign,
      roadVetoedMinimap: roadVetoedMinimap,
      cliffLx: cliffLx,
      cliffLy: cliffLy,
      cliffRx: cliffRx,
    };
  }

  /**
   * Pit Stop 71 (#794): Real-Odometer Forward Brake Gate.
   * Returns true ONLY when Stage-5.4 `obs.minimapDiff >= 3.0` (confirmed genuine forward velocity)
   * OR when `obs.minimapDiff` is unavailable (backward-compatible with legacy tests).
   * Prevents hallucinated `egoSpeed` while stopped (`minimapDiff < 3.0`) from pressing `L2` into Reverse Gear!
   */
  // Pit Stop 71 + Pit Stop 77 (#815): Real-Odometer Forward Brake Gate (`minimapDiff >= 10.0` true high-speed only!).
  // Below `mm=10.0`, release throttle to coast/slow smoothly WITHOUT EVER touching `L2` (eliminates GTA VI reverse-gear feedback loop!).
  function canBrakeForward(obs) {
    if (!obs || obs.minimapDiff === undefined || obs.minimapDiff === null || !Number.isFinite(Number(obs.minimapDiff))) {
      return true;
    }
    return Number(obs.minimapDiff) >= 10.0;
  }

  function canPreTurnBrake(obs) {
    return canBrakeForward(obs);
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

  /**
   * Pit Stop 88 (#856 v89-pit88) + Pit Stop 89 (#861 v90-pit89 — Stage-5.6 Event-Gated ROI OCR!):
   * Detects Pay 'n' Spray garage shop overlay (`出售`/`賣出`/`噴漆`/`修復`/`改裝`/`確認`/`sell`/`respray`/`repair`)
   * even when the 3D car stays on screen (`s1 === "in_vehicle"` / `"indoors"`), AND detects exact GTA VI unsellable
   * vehicle toast (`「給點顏色噴漆店無法替此載具提供服務。」` / `無法替此載具` / `提供服務` / `無法` / `不能` / `過大` / `太大` / `too big`),
   * while strictly ignoring Pause/Map/Save text (`儲存遊戲`/`載入遊戲`/`移除目的地`/`繼續遊戲`)!
   */
  function detectPayNSprayShopOcr(obs) {
    const empty = { shopOpen: false, strongShopMenu: false, respraySubMenu: false, pauseOrSettingsUi: false, rejected: false, explicitRejection: false, policeBlocked: false, ownCarProtected: false, noSellOptionInShop: false, canRegisterStolenCar: false, sellVisible: false, sellRowDesc: false, nonSellRowDesc: false, sellConfirmModal: false, payoutToast: false, text: "" };
    if (!obs || typeof obs !== "object") return empty;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    if (parts.length === 0) return empty;
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");
    const low = raw.toLowerCase();
    // v108-user-driving-polish (#941 Item 1): Official Pay 'n' Spray payout toast (`給點顏色噴漆店 已元交您 $2,230`!)
    // Verified in `/tmp/e110_check_42s.jpg` -> instant `car_sold` confirmation!
    const payoutToast = Boolean(
      compact.indexOf("已元交您") >= 0 ||
      compact.indexOf("已轉交您") >= 0 ||
      compact.indexOf("已交付您") >= 0 ||
      compact.indexOf("已支付您") >= 0
    );
    if (payoutToast) {
      return Object.assign({}, empty, { payoutToast: true, text: raw });
    }
    // v175-map-rail-and-tooltip-cure (#1465/#1466/#1468 E205 c17 post-busted tooltip false car_sold):
    // GTA VI displays post-busted / on-foot tutorial tips such as:
    //   `提示：在給點顏色噴漆店 登記載具會移除它的追蹤器。` (or OCR glitch `登記載具曾移除它的`).
    // Previously bare `噴漆` matched `shopOpen=true`, hijacking `sell_car_menu` on foot into bogus `car_sold`!
    // Hard-reject tutorial tooltips immediately -> return `empty`!
    const isTutorialTip = Boolean(
      /提示[:：]|移除它的|追蹤器|登記載具[會曾]/.test(compact) ||
      low.indexOf("tip:") >= 0 ||
      low.indexOf("removes its tracker") >= 0
    );
    if (isTutorialTip) {
      return empty;
    }
    // v107-sell-menu-calibrated (#936 real Pay 'n' Spray interior OCR):
    // Title: `給點顏色噴漆店 - 索爾頓` | Tabs: `L1 服務` | `存放的載具 R1` | Rows: `修理` / `重新噴漆` / `登記` / `出售`
    const hasShopBrandAndService = Boolean(
      compact.indexOf("給點顏色噴漆店") >= 0 && compact.indexOf("服務") >= 0
    );
    // v108-addendum (#945 E110 c06 f340): Real interior shop ALWAYS shows `服務` + (`存放的載具` || `修理`)
    // and NEVER shows Pause Map right-side card descriptions (`能提供載具維修` / `收購並登記` / `重新置` / `載具維修` /
    // `沒有興趣` / `對...有興趣` / `出售價值` / `註冊費`)! Exclude map cards immediately -> return `empty`!
    const isRealInteriorShop = Boolean(
      compact.indexOf("服務") >= 0 &&
      (compact.indexOf("存放的載具") >= 0 || compact.indexOf("修理") >= 0) &&
      compact.indexOf("能提供載具維修") < 0 &&
      compact.indexOf("收購並登記") < 0
    );
    const isPauseMapCardText = !isRealInteriorShop && Boolean(
      compact.indexOf("能提供載具維修") >= 0 ||
      compact.indexOf("收購並登記") >= 0 ||
      compact.indexOf("重新置") >= 0 ||
      compact.indexOf("載具維修") >= 0 ||
      compact.indexOf("沒有興趣") >= 0 ||
      compact.indexOf("沒興趣") >= 0 ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("註冊費") >= 0 ||
      /對.{1,24}有興趣/.test(compact)
    );
    if (isPauseMapCardText) {
      return empty;
    }
    // Never confuse Pause/Save/Load/Map/Settings menu OCR with Pay 'n' Spray shop UI!
    const isSaveOrMapPause = Boolean(
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0
    );
    const isPauseOrSettingsMenu = !hasShopBrandAndService && Boolean(
      compact.indexOf("控制模式") >= 0 ||
      compact.indexOf("陸上/水上載具") >= 0 ||
      compact.indexOf("攝影工坊") >= 0 ||
      compact.indexOf("協助") >= 0 ||
      compact.indexOf("商店") >= 0
    );
    if (isSaveOrMapPause || isPauseOrSettingsMenu) {
      return Object.assign({}, empty, { pauseOrSettingsUi: true, text: raw });
    }
    // Pit Stop 95 (#886 E95 c02/c03 `「當警方在附近或遭其追捕時，無法進入給點顏色噴漆店。」`):
    // GTA VI locks Pay 'n' Spray doors during police chase/nearby! NEVER mistake this police-lock toast
    // for an unsellable vehicle OR shop overlay — force `rejected = false`, `explicitRejection = false`, `shopOpen = false`!
    const policeBlocked = Boolean(
      compact.indexOf("警方") >= 0 ||
      compact.indexOf("追捕") >= 0 ||
      compact.indexOf("在附近") >= 0 ||
      compact.indexOf("警察") >= 0 ||
      compact.indexOf("無法進入給點顏色") >= 0 ||
      low.indexOf("police") >= 0 ||
      low.indexOf("cops") >= 0 ||
      low.indexOf("pursuit") >= 0
    );
    // v128-pit150 (#1076 E149 c04 48s Sell Confirmation Modal Cure!):
    // GTA VI's 2nd-step Pay 'n' Spray confirmation modal literally reads:
    //   `要以$3,340 出售嗎？ | 此操作無法復原。 | 是 | 否◎`
    // Previously `compact.indexOf("無法") >= 0` matched `"此操作無法復原。"` and falsely returned `rejected=true, shopOpen=false`,
    // forcing `sell_car_menu` to abort after 1 press and waste 42s! Detect `sellConfirmModal` FIRST & exempt it from `rejected`!
    const sellConfirmModal = !policeBlocked && Boolean(
      compact.indexOf("此操作無法復原") >= 0 ||
      compact.indexOf("操作無法復原") >= 0 ||
      /要以.{0,18}出售嗎/.test(compact) ||
      compact.indexOf("出售嗎") >= 0 ||
      low.indexOf("sell for $") >= 0 ||
      low.indexOf("cannot be undone") >= 0
    );
    const explicitRejection = !policeBlocked && !sellConfirmModal && Boolean(
      compact.indexOf("無法替此載具提供服務") >= 0 ||
      compact.indexOf("無法替此載具") >= 0 ||
      compact.indexOf("提供服務") >= 0 ||
      compact.indexOf("無法出售") >= 0 ||
      compact.indexOf("無法改裝") >= 0 ||
      compact.indexOf("載具過大") >= 0 ||
      low.indexOf("too big") >= 0 ||
      low.indexOf("not accepted") >= 0 ||
      low.indexOf("cannot sell") >= 0 ||
      low.indexOf("cannot service") >= 0
    );
    const rejected = !policeBlocked && !sellConfirmModal && (explicitRejection || Boolean(
      compact.indexOf("無法") >= 0 ||
      compact.indexOf("不能") >= 0 ||
      compact.indexOf("過大") >= 0 ||
      compact.indexOf("太大") >= 0 ||
      compact.indexOf("不接受") >= 0
    ));
    const sellVisible = Boolean(
      sellConfirmModal ||
      compact.indexOf("出售") >= 0 ||
      compact.indexOf("賣出") >= 0 ||
      compact.indexOf("賣掉") >= 0 ||
      low.indexOf("sell vehicle") >= 0 ||
      low.indexOf("sell car") >= 0
    );
    // v108-user-driving-polish (#941 Item 1 — Verified Row 0/1/2/3 bottom-left descriptions!):
    // Row 0 修理: `修復引擎和碰撞損傷` | Row 1 重新噴漆: `變更載具的顏色`/`必須先進行修理`
    // Row 2 登記: `更換車牌並將此載具登記在您名下`/`此載具已經登記` ($4,750 trap!) | Row 3 出售: `出售載具賺錢`/`可出售`
    const sellRowDesc = Boolean(
      sellConfirmModal ||
      compact.indexOf("出售載具賺錢") >= 0 ||
      compact.indexOf("可出售") >= 0
    );
    const nonSellRowDesc = !sellConfirmModal && Boolean(
      compact.indexOf("更換車牌") >= 0 ||
      compact.indexOf("將此載具登記") >= 0 ||
      compact.indexOf("此載具已經登記") >= 0 ||
      compact.indexOf("修復引擎") >= 0 ||
      compact.indexOf("碰撞損傷") >= 0 ||
      compact.indexOf("變更載具的顏色") >= 0 ||
      compact.indexOf("必須先進行修理") >= 0
    );
    const ownCarProtected = Boolean(
      compact.indexOf("已登記") >= 0 ||
      compact.indexOf("已經登記") >= 0 ||
      compact.indexOf("個人載具") >= 0 ||
      compact.indexOf("你的載具") >= 0 ||
      low.indexOf("personal vehicle") >= 0
    );
    // v212 Fix 4 (#2039 E270 c04/c05): Detect `服務 / 重新噴漆` paint-picker sub-menu (`返回◎`, `已套用`, `購買`,
    // `調整`, `可用`) so `sell_car_menu` NEVER presses `cross` (spending $90 painting a stolen car red -> false ownRedSuv!)
    // and immediately backs out via `circle` (`返回◎`) to the main shop menu!
    const respraySubMenu = !policeBlocked && !sellConfirmModal && !sellVisible && Boolean(
      compact.indexOf("重新噴漆") >= 0 &&
      compact.indexOf("修理") < 0 &&
      (
        compact.indexOf("服務/") >= 0 ||
        compact.indexOf("返回") >= 0 ||
        compact.indexOf("已套用") >= 0 ||
        compact.indexOf("購買") >= 0 ||
        compact.indexOf("調整") >= 0 ||
        compact.indexOf("可用") >= 0
      )
    );
    const strongShopMenu = !policeBlocked && !rejected && Boolean(
      sellConfirmModal ||
      respraySubMenu ||
      (compact.indexOf("服務") >= 0 &&
        (compact.indexOf("修理") >= 0 ||
          compact.indexOf("重新噴漆") >= 0 ||
          compact.indexOf("出售") >= 0 ||
          compact.indexOf("存放的載具") >= 0))
    );
    // Own-Red-SUV Double-Lock (#936): if full Pay 'n' Spray menu shows `服務` + `修理` WITHOUT `出售`, treat as protected!
    const noSellOptionInShop = Boolean(
      !sellConfirmModal &&
      strongShopMenu &&
      compact.indexOf("服務") >= 0 &&
      compact.indexOf("修理") >= 0 &&
      !sellVisible
    );
    // v191-red-sports-sell-park-exit-and-getaway-settle (E222 c09@2679..3130 $11,885 Crimson Red Pfister Growler):
    // Explicit unregistered-stolen-car proof inside Pay 'n' Spray shop menu (`更換車牌` / `將此載具登記` / `登記在您名下`).
    // An already-registered personal vehicle shows `此載具已經登記` (`ownCarProtected=true`), NEVER a new-plate registration offer!
    const canRegisterStolenCar = Boolean(
      !ownCarProtected &&
      !noSellOptionInShop &&
      strongShopMenu &&
      (compact.indexOf("更換車牌") >= 0 ||
        compact.indexOf("將此載具登記") >= 0 ||
        compact.indexOf("登記在您名下") >= 0)
    );
    const shopOpen = !policeBlocked && !rejected && !ownCarProtected && Boolean(
      sellConfirmModal ||
      strongShopMenu ||
      sellVisible ||
      compact.indexOf("噴漆") >= 0 ||
      compact.indexOf("修復載具") >= 0 ||
      compact.indexOf("修復") >= 0 ||
      compact.indexOf("改裝") >= 0 ||
      compact.indexOf("確認") >= 0 ||
      low.indexOf("respray") >= 0 ||
      low.indexOf("repair vehicle") >= 0 ||
      low.indexOf("sell") >= 0
    );
    return {
      shopOpen: shopOpen,
      strongShopMenu: strongShopMenu,
      respraySubMenu: respraySubMenu,
      pauseOrSettingsUi: false,
      rejected: rejected,
      explicitRejection: explicitRejection,
      policeBlocked: policeBlocked,
      ownCarProtected: ownCarProtected,
      noSellOptionInShop: noSellOptionInShop,
      canRegisterStolenCar: canRegisterStolenCar,
      sellVisible: sellVisible,
      sellRowDesc: sellRowDesc,
      nonSellRowDesc: nonSellRowDesc,
      sellConfirmModal: sellConfirmModal,
      payoutToast: false,
      text: raw,
    };
  }

  /**
   * Pit Stop 90 (#865/#867/#868 v91-pit90 — Direct User Iron Laws: Sedan-Only + Protect Own Registered Red SUV!):
   * 1) `readPersonalCarMinimap(obs)`: reads Stage-5.6.1 cyan-green personal vehicle minimap icon
   *    (`personalCarVisible`, `personalCarDistNorm`, `personalCarBearing`) from `obs.route` or `obs.traffic`.
   * 2) `inspectEgoVehicleClass(obs)`: reads Stage-5.6.1 `obs.traffic.egoVehicle` (`egoOwnRedSuvRisk`,
   *    `egoTallBoxy`, `egoYellowHeavy`, `egoYellowFrac`).
   * 3) `inspectPayNSprayMapCardOcr(obs)`: verifies right-side Pay 'n' Spray map card OCR:
   *    - Stolen sellable sedan shows BOTH `出售價值` AND `註冊費` -> `confirmedStolenSedan = true`!
   *    - Own registered car shows `已登記`/`個人載具` OR `出售價值` WITHOUT `註冊費` -> `abortOwnCar = true`!
   *    - Unsellable commercial truck/bus/bulldozer shows `無法`/`不接受`/`過大`/`提供服務` -> `abortUnsellable = true`!
   */
  function readPersonalCarMinimap(obs) {
    const rt = (obs && obs.route && typeof obs.route === "object") ? obs.route : null;
    const tr = (obs && obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const src = (rt && rt.personalCarVisible !== undefined) ? rt : ((tr && tr.personalCarVisible !== undefined) ? tr : null);
    if (!src) {
      return { hasField: false, visible: false, distNorm: 1.0, bearing: 0.0 };
    }
    return {
      hasField: true,
      visible: Boolean(src.personalCarVisible === true),
      distNorm: Number.isFinite(Number(src.personalCarDistNorm)) ? clamp(Number(src.personalCarDistNorm), 0.0, 1.0) : 1.0,
      bearing: Number.isFinite(Number(src.personalCarBearing)) ? clamp(Number(src.personalCarBearing), -1.0, 1.0) : 0.0,
    };
  }

  /**
   * Pit Stop 93 Addendum (#880 `@data-steward` E93 c07/c08 `Albany V-STR` Anti-Theft Autopilot Trap Car!):
   * Detects GTA VI's built-in anti-theft autopilot lock (`「您並非登記駕駛」`, `「防盜機制」`, `「門鎖已上鎖」`,
   * `「已通知執法單位」`, `「擊破窗戶」`) so BOTH `opt_a_toggle_shield` & `evade_police_drive` smash `□` immediately
   * and bail out in <1.5s instead of riding the autopilot straight to the police!
   */
  // Pit Stop 122 (#985 v115-pit122 E122 c03/c05 passenger seat `換座位 ⇨` / `觀看 R3` auto-slide to driver seat!):
  function detectPassengerSeatOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "menu" || obs.s1 === "map") return false;
    const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    let hasViewPrompt = false;
    for (let i = 0; i < flds.length; i++) {
      const v = flds[i];
      if (!v) continue;
      const txt = Array.isArray(v) ? v.join(" ") : String(v);
      const compact = txt.replace(/\s+/g, "");
      if (/換座位|切換座位|switch\s*seat/i.test(txt) || /換座位|切換座位/.test(compact)) {
        return true;
      }
      if (compact.indexOf("觀看") >= 0) {
        hasViewPrompt = true;
      }
    }
    if (hasViewPrompt) {
      const hasMm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mm = hasMm ? Number(obs.minimapDiff) : 99.0;
      const spd = (obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed))) ? Number(obs.egoSpeed) : 0.0;
      if (hasMm && mm < 1.2 && spd < 0.25) return true;
    }
    return false;
  }

  // Pit Stop 144 (#1045 v125-pit144): Detect GTA VI damaged-engine / disabled-vehicle HUD toasts
  // (`引擎受損` / `發動機受損` / `載具受損` / `engine damaged`) so rolling-road guards NEVER suppress
  // genuine wall-pin / pillar-stall / wrecked-car recovery & bailout!
  function detectDamagedEngineOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "menu" || obs.s1 === "map") return false;
    const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    for (let i = 0; i < flds.length; i++) {
      const val = flds[i];
      if (!val) continue;
      const txt = Array.isArray(val) ? val.join(" ") : String(val);
      const compact = txt.replace(/\s+/g, "");
      const low = txt.toLowerCase();
      if (
        compact.indexOf("引擎受損") >= 0 ||
        compact.indexOf("引擎嚴重受損") >= 0 ||
        compact.indexOf("引擎已被摧毀") >= 0 ||
        compact.indexOf("引擎被摧毀") >= 0 ||
        compact.indexOf("引擎已摧毀") >= 0 ||
        compact.indexOf("引擎摧毀") >= 0 ||
        compact.indexOf("發動機受損") >= 0 ||
        compact.indexOf("發動機嚴重受損") >= 0 ||
        compact.indexOf("發動機已被摧毀") >= 0 ||
        compact.indexOf("發動機已摧毀") >= 0 ||
        compact.indexOf("載具受損") >= 0 ||
        compact.indexOf("載具嚴重受損") >= 0 ||
        compact.indexOf("載具已被摧毀") >= 0 ||
        compact.indexOf("載具已摧毀") >= 0 ||
        compact.indexOf("載具摧毀") >= 0 ||
        low.indexOf("engine damaged") >= 0 ||
        low.indexOf("engine is damaged") >= 0 ||
        low.indexOf("engine severely damaged") >= 0 ||
        low.indexOf("engine destroyed") >= 0 ||
        low.indexOf("engine is destroyed") >= 0 ||
        low.indexOf("vehicle damaged") >= 0 ||
        low.indexOf("vehicle destroyed") >= 0
      ) {
        return true;
      }
    }
    return false;
  }

  // v137-pit162 (#1126/#1127 E162 c03[71..81s] river-plunge overturned car):
  // Detect irreversible destroyed-engine toasts (`引擎已被摧毀` / `載具已被摧毀` / `engine destroyed`)
  // so both `opt_a_toggle_shield` and `evade_police_sf` immediately fire K6-clean △ to bail out!
  function detectDestroyedEngineOcr(obs) {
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
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (
      (shopCheck && (shopCheck.shopOpen || shopCheck.strongShopMenu || shopCheck.pauseOrSettingsUi || shopCheck.sellConfirmModal)) ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0
    ) {
      return false;
    }
    return Boolean(
      /引擎.*(?:摧毀|損壞)|發動機.*(?:摧毀|損壞)|載具.*摧毀/.test(compact) ||
      /engine\s*(?:is\s*)?(?:damaged|destroyed)|vehicle\s*(?:is\s*)?destroyed/i.test(low)
    );
  }

  function detectAntiTheftTrapCarOcr(obs) {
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
    // Never false-trigger on Pause Menu, Settings, Save Game, or Pay 'n' Spray Shop UI!
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (
      (shopCheck && (shopCheck.shopOpen || shopCheck.strongShopMenu || shopCheck.pauseOrSettingsUi || shopCheck.sellConfirmModal)) ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("控制模式") >= 0 ||
      compact.indexOf("攝影工坊") >= 0
    ) {
      return false;
    }
    return Boolean(
      compact.indexOf("擊破窗戶") >= 0 ||
      compact.indexOf("打破窗戶") >= 0 ||
      compact.indexOf("打破車窗") >= 0 ||
      compact.indexOf("擊破車窗") >= 0 ||
      compact.indexOf("破窗") >= 0 ||
      compact.indexOf("防盜機制") >= 0 ||
      compact.indexOf("防盜體驗") >= 0 ||
      compact.indexOf("防盜系統") >= 0 ||
      compact.indexOf("自駕系統") >= 0 ||
      compact.indexOf("自動駕駛") >= 0 ||
      compact.indexOf("並非登記駕駛") >= 0 ||
      compact.indexOf("門鎖已上鎖") >= 0 ||
      compact.indexOf("門窗已上鎖") >= 0 ||
      compact.indexOf("車門已解鎖") >= 0 ||
      compact.indexOf("已通知執法單位") >= 0 ||
      compact.indexOf("已通知") >= 0 ||
      compact.indexOf("已通分") >= 0 ||
      compact.indexOf("手動控制") >= 0 ||
      compact.indexOf("安全與保障") >= 0 ||
      compact.indexOf("為了您的安全") >= 0 ||
      compact.indexOf("繫好安全帶") >= 0 ||
      compact.indexOf("即將前往") >= 0 ||
      compact.indexOf("我們即將") >= 0 ||
      compact.indexOf("我們即能") >= 0 ||
      compact.indexOf("我們即笨") >= 0 ||
      compact.indexOf("我們即彩") >= 0 ||
      compact.indexOf("留下評論") >= 0 ||
      compact.indexOf("很抱歉") >= 0 ||
      compact.indexOf("很抱兼") >= 0 ||
      compact.indexOf("很抱影") >= 0 ||
      compact.indexOf("很抱") >= 0 ||
      compact.indexOf("很拒") >= 0 ||
      compact.indexOf("執法人員指示") >= 0 ||
      compact.indexOf("遵從執法人員") >= 0 ||
      compact.indexOf("仔細聆聽並遵從") >= 0 ||
      compact.indexOf("請勿觸碰方向盤") >= 0 ||
      compact.indexOf("會合地點") >= 0 ||
      low.indexOf("break window") >= 0 ||
      low.indexOf("smash window") >= 0 ||
      low.indexOf("manual control") >= 0 ||
      low.indexOf("buckle up") >= 0 ||
      low.indexOf("rendezvous") >= 0 ||
      low.indexOf("leave a review") >= 0 ||
      low.indexOf("anti-theft") >= 0 ||
      low.indexOf("self-driving") >= 0 ||
      low.indexOf("autopilot") >= 0 ||
      low.indexOf("law enforcement") >= 0
    );
  }

  // v190-knockdown-rise-zero-bleed-and-pause-sell-guard (#1620/#1621 E221 c12@799..921 -> c13 BUSTED fix):
  // Detects GTA VI's on-foot knocked-down prompt (`X | 起身` / `起身` / `Get Up`) so lockpick/hotwire/steal
  // abort immediately on tick 0, tap `cross` to stand up, and sprint away instead of getting arrested!
  function detectKnockdownStandUpOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "menu" || obs.s1 === "map" || obs.s1 === "in_vehicle") return false;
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
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("給點顏色噴漆店") >= 0 ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("攝影工坊") >= 0
    ) {
      return false;
    }
    return Boolean(
      compact.indexOf("起身") >= 0 ||
      /\b(?:get|stand)\s*up\b/i.test(raw)
    );
  }

  // v151-pit178 (#1216/#1217 E178 c06 f=1030..1154 + 53-clip sweep: 4/4 TP, 0/49 FP!):
  // Detects GTA VI's top-left hostile civilian/gang combat alert (`警告 本地人`, `激怒 本地人`, `挑釁 遊客`)
  // while strictly excluding Pause Menu, Map, and Pay 'n' Spray Shop UI!
  function detectHostileNpcCombatOcr(obs) {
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
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (
      (shopCheck && (shopCheck.shopOpen || shopCheck.strongShopMenu || shopCheck.pauseOrSettingsUi || shopCheck.sellConfirmModal)) ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("控制模式") >= 0 ||
      compact.indexOf("攝影工坊") >= 0
    ) {
      return false;
    }
    // v161-pit188 (#1294 E188 c07 `半息 | 激怒 | 工人`, E180 c06 `半息 | 激怒 | 街友`):
    // Vision OCR consistently reads `平息` as `半息` on hostile civilian/worker prompts (118-clip sweep: 0/118 FP!).
    const hasAlertVerb = (
      compact.indexOf("警告") >= 0 ||
      compact.indexOf("激怒") >= 0 ||
      compact.indexOf("挑釁") >= 0 ||
      compact.indexOf("平息") >= 0 ||
      compact.indexOf("半息") >= 0
    );
    // v165-pit193 (#1322 E193 c05/c06 `挑釁 | 同機`, `警告 | 司機`, `警告 O | 台 計程車`):
    const hasHostileNpcRole = (
      compact.indexOf("本地人") >= 0 ||
      compact.indexOf("遊客") >= 0 ||
      compact.indexOf("居民") >= 0 ||
      compact.indexOf("幫派") >= 0 ||
      compact.indexOf("陌生人") >= 0 ||
      compact.indexOf("工人") >= 0 ||
      compact.indexOf("街友") >= 0 ||
      compact.indexOf("司機") >= 0 ||
      compact.indexOf("同機") >= 0 ||
      compact.indexOf("計程車") >= 0
    );
    return Boolean(hasAlertVerb && hasHostileNpcRole);
  }

  // v140-pit165 (#1138 E165 c06 f=0..367 `EON`/`EONT`/`EONU`/`EONO` autonomous self-driving EV trap!):
  // Detect standalone uppercase `EON` EV telemetry/brand OCR while strictly excluding Pause/Map/Shop menus
  // and normal lowercase English words (`neon`, `leon`, `peon`). Paired with unresponsive/locked vehicle motion
  // in `opt_a_toggle_shield` so street billboards while driving at speed NEVER false-trigger!
  function detectEonAutonomousEvOcr(obs) {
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
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (
      (shopCheck && (shopCheck.shopOpen || shopCheck.strongShopMenu || shopCheck.pauseOrSettingsUi || shopCheck.sellConfirmModal)) ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("地圖") >= 0 ||
      compact.indexOf("設定") >= 0
    ) {
      return false;
    }
    return Boolean(
      /\bEON[TUO]?\b/.test(raw) ||
      /\bFON[IU]\b/.test(raw) ||
      compact.indexOf("EO芝") >= 0
    );
  }

  // v135-pit160 (#1119 E160 c06/c07 LOMBIKE rental bicycle grab & ride):
  // Detect bicycle / rental-bike rack OCR while strictly excluding Pause / Map / Pay 'n' Spray menus!
  function detectBicycleOcr(obs) {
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
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (
      obs.s1 === "map" ||
      obs.s1 === "menu" ||
      (shopCheck && (shopCheck.shopOpen || shopCheck.strongShopMenu || shopCheck.pauseOrSettingsUi || shopCheck.sellConfirmModal)) ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("地圖") >= 0 ||
      compact.indexOf("設定") >= 0
    ) {
      return false;
    }
    return Boolean(
      /\b(?:lomb[i1l\/]ke|iombine)\b/i.test(raw) ||
      compact.indexOf("華特羅姆") >= 0 ||
      compact.indexOf("自行車") >= 0 ||
      compact.indexOf("腳踏車") >= 0 ||
      compact.indexOf("租借單車") >= 0 ||
      compact.indexOf("租賃") >= 0 ||
      compact.indexOf("租借") >= 0 ||
      compact.indexOf("單車") >= 0 ||
      compact.indexOf("單弹") >= 0 ||
      compact.indexOf("踩踏") >= 0 ||
      compact.indexOf("滑板車") >= 0 ||
      /旭浮[\s\-–—]*e|翩[\s\-–—]*e/i.test(compact) ||
      /\bbicycle\b/i.test(raw) ||
      low.indexOf("tri-cycles") >= 0 ||
      /\brent\s*\(/i.test(raw) ||
      /\bscooter\b/i.test(raw) ||
      /\bbmx\b/i.test(raw) ||
      /\bbike\b/i.test(raw) ||
      /\bpedal\b/i.test(raw)
    );
  }

  // v132-pit157 (#1107 E156 c03 116s false s1="menu" loop fix):
  // Nighttime/dark car interiors can fool VisionV31 into classifying live driving as `s1 === "menu"`.
  // Return true ONLY when ALL hold:
  //  1) `obs.s1 === "menu"` with ZERO Pay 'n' Spray shop UI and ZERO Pause/Map/Settings OCR,
  //  2) Active live minimap GPS route (`minimapGpsConf >= 0.25`) AND NOT yet inside Pay 'n' Spray (`destInMinimap !== true`),
  //  3) Independent concrete live-vehicle proof (`egoCarVisible === true`, in-car clock `上午/下午/AM/PM`,
  //     live `minimapDiff >= 0.35`, or vehicle semseg `vehFrac >= 0.12 || lowerCenterVehFrac >= 0.15`),
  //     so real Pause Menus, real Pay 'n' Spray menus, and minimal unit-test mocks (`Pit Stop 16`) return false!
  function isFalseMenuInLiveDriving(obs, shopOcr) {
    const s1Check = obs && typeof obs === "object" ? String(obs.s1 || obs.s1State || "") : "";
    if (!obs || typeof obs !== "object" || s1Check !== "menu") return false;
    if (obs.cvIsPausedMenu === true || obs.isPausedMenu === true) return false;
    const viScFm = Number(obs.viLogoSc !== undefined ? obs.viLogoSc : obs.viLogoScore);
    if (Number.isFinite(viScFm) && viScFm >= 0.45) return false;
    const sOcr = (shopOcr && typeof shopOcr === "object")
      ? shopOcr
      : detectPayNSprayShopOcr(obs);
    if (sOcr && (
      sOcr.shopOpen ||
      sOcr.strongShopMenu ||
      sOcr.sellConfirmModal ||
      sOcr.payoutToast ||
      sOcr.pauseOrSettingsUi ||
      sOcr.rejected ||
      sOcr.explicitRejection ||
      sOcr.ownCarProtected ||
      sOcr.noSellOptionInShop
    )) {
      return false;
    }
    const ocrFields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const ocrParts = [];
    for (let i = 0; i < ocrFields.length; i++) {
      const v = ocrFields[i];
      if (!v) continue;
      ocrParts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    const rawOcr = ocrParts.join(" ");
    const compactOcr = rawOcr.replace(/\s+/g, "");
    if (
      compactOcr.indexOf("地圖") >= 0 ||
      compactOcr.indexOf("遊戲") >= 0 ||
      compactOcr.indexOf("設定") >= 0 ||
      compactOcr.indexOf("選項") >= 0 ||
      compactOcr.indexOf("線上") >= 0 ||
      compactOcr.indexOf("統計") >= 0 ||
      compactOcr.indexOf("儲存遊戲") >= 0 ||
      compactOcr.indexOf("載入遊戲") >= 0 ||
      compactOcr.indexOf("繼續遊戲") >= 0 ||
      compactOcr.indexOf("移除目的地") >= 0 ||
      compactOcr.indexOf("設定目的地") >= 0 ||
      compactOcr.indexOf("重新置") >= 0 ||
      compactOcr.indexOf("新增標記") >= 0 ||
      compactOcr.indexOf("離開") >= 0 ||
      compactOcr.indexOf("攝影工坊") >= 0 ||
      compactOcr.indexOf("商店") >= 0 ||
      compactOcr.indexOf("協助") >= 0 ||
      compactOcr.indexOf("出售") >= 0 ||
      compactOcr.indexOf("免費維修") >= 0 ||
      compactOcr.indexOf("變更外觀") >= 0
    ) {
      return false;
    }
    const gpsConf = Number(obs.minimapGpsConf);
    if (!Number.isFinite(gpsConf) || gpsConf < 0.25) return false;
    if (obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true) {
      return false;
    }
    const egoVis = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible === true);
    const hasInCarClock = /上午|下午|\bam\b|\bpm\b/i.test(rawOcr);
    // FSM v234c (#3325 E379 c06 van-roof camera-clip false `s1="menu"` cure):
    // Recognize BOTH metric (`公尺`/`公里`) & imperial (`英里`/`英尺`) HUD distance, AND corroborated live
    // route + street/traffic proof (`route.active && gpsConf>=0.50 && (roadFrac>=0.25 || traffic.cars>0)`)
    // when ZERO Pause/Map/Shop tokens, `!cvIsPausedMenu`, `!destInMinimap`, and `viLogoSc < 0.45`!
    const hasGpsDistHud = /英里|英尺|公尺|公里/.test(rawOcr);
    const hasLiveMmDiff = obs.minimapDiff !== undefined && obs.minimapDiff !== null &&
      Number.isFinite(Number(obs.minimapDiff)) && Number(obs.minimapDiff) >= 0.35;
    const hasVehSeg = (
      (obs.vehFrac !== undefined && Number.isFinite(Number(obs.vehFrac)) && Number(obs.vehFrac) >= 0.12) ||
      (obs.lowerCenterVehFrac !== undefined && Number.isFinite(Number(obs.lowerCenterVehFrac)) && Number(obs.lowerCenterVehFrac) >= 0.15)
    );
    const hasLiveRouteAndStreet = Boolean(
      obs.route && typeof obs.route === "object" && obs.route.active === true &&
      gpsConf >= 0.50 &&
      (
        (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)) && Number(obs.roadFrac) >= 0.25) ||
        (obs.traffic && typeof obs.traffic === "object" && Array.isArray(obs.traffic.cars) && obs.traffic.cars.length > 0)
      )
    );
    return egoVis || hasInCarClock || hasGpsDistHud || hasLiveMmDiff || hasVehSeg || hasLiveRouteAndStreet;
  }

  // v133-pit158 (#1110 E157 c02..c07 8-min iFruit smartphone guard):
  // Detect Jason's in-game `iFruit` smartphone UI (home, notifications, SMS inbox, apps, bottom-right bar)
  // while strictly excluding Pay 'n' Spray shop, Pause Menu, Full-Screen Map, Save Game, and Anti-Theft EV!
  function detectSmartphoneOcr(obs, opts) {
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
    if (!raw.trim()) return false;
    const compact = raw.replace(/\s+/g, "");
    const low = raw.toLowerCase();

    // Strict exclusions: Pay 'n' Spray shop, Pause/Map/Save/Settings, Anti-Theft EV!
    const shopCheck = detectPayNSprayShopOcr(obs);
    if (shopCheck && (
      shopCheck.shopOpen ||
      shopCheck.strongShopMenu ||
      shopCheck.sellConfirmModal ||
      shopCheck.payoutToast ||
      shopCheck.pauseOrSettingsUi ||
      shopCheck.rejected ||
      shopCheck.explicitRejection ||
      shopCheck.ownCarProtected ||
      shopCheck.noSellOptionInShop
    )) {
      return false;
    }
    if (detectAntiTheftTrapCarOcr(obs)) return false;
    if (
      compact.indexOf("給點顏色") >= 0 ||
      compact.indexOf("噴漆店") >= 0 ||
      compact.indexOf("出售") >= 0 ||
      compact.indexOf("修理") >= 0 ||
      compact.indexOf("重新噴漆") >= 0 ||
      compact.indexOf("登記") >= 0 ||
      compact.indexOf("確認") >= 0 ||
      compact.indexOf("無法替此") >= 0 ||
      compact.indexOf("提供服務") >= 0 ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("控制模式") >= 0 ||
      compact.indexOf("攝影工坊") >= 0 ||
      compact.indexOf("地圖") >= 0 ||
      compact.indexOf("遊戲") >= 0 ||
      compact.indexOf("設定") >= 0 ||
      compact.indexOf("協助") >= 0 ||
      compact.indexOf("商店") >= 0 ||
      compact.indexOf("重新置") >= 0 ||
      compact.indexOf("新增標記") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("關閉選單") >= 0 ||
      compact.indexOf("改裝商店") >= 0 ||
      compact.indexOf("加油站") >= 0 ||
      compact.indexOf("洗車中心") >= 0
    ) {
      return false;
    }

    // Explicit unmistakable GTA VI `iFruit` smartphone app/UI phrases:
    // v170-keyclone-rring (#1369/#1372): Removed `鑰匙複製器` from smartphone dismissal — Key Cloner is an active
    // keyless car-theft tool (`△`), NEVER an accidental iFruit phone screen to cancel with `circle`!
    if (
      compact.indexOf("小提醒") >= 0 ||
      compact.indexOf("則新訊息") >= 0 ||
      compact.indexOf("新訊息") >= 0 ||
      compact.indexOf("警用無線電") >= 0 ||
      compact.indexOf("哩賀") >= 0 ||
      compact.indexOf("快速存檔") >= 0 ||
      compact.indexOf("通訊錄") >= 0 ||
      compact.indexOf("網際網路") >= 0 ||
      compact.indexOf("電子郵件") >= 0 ||
      low.indexOf("snapmatic") >= 0 ||
      low.indexOf("ifruit") >= 0 ||
      low.indexOf("eyefind") >= 0 ||
      (compact.indexOf("桌面") >= 0 && (compact.indexOf("鈴聲") >= 0 || compact.indexOf("靜音") >= 0 || compact.indexOf("震動") >= 0)) ||
      (compact.indexOf("傳送") >= 0 && compact.indexOf("返回") >= 0) ||
      (compact.indexOf("捲動") >= 0 && compact.indexOf("返回") >= 0) ||
      (compact.indexOf("訊息") >= 0 && (compact.indexOf("返回") >= 0 || compact.indexOf("選擇") >= 0 || compact.indexOf("傑森") >= 0))
    ) {
      return true;
    }

    // Bottom-right iFruit phone bar (`選擇 ✕ 返回 ○` / `選擇 ✕ 離開 ○`) outside genuine menu/map & Pay 'n' Spray:
    const o = opts && typeof opts === "object" ? opts : {};
    const s1 = String(obs.s1 || obs.s1State || "unknown");
    const destInMinimap = Boolean(obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true);
    if (s1 !== "menu" && s1 !== "map" && !destInMinimap && o.nearPayNSpray !== true) {
      if (compact.indexOf("選擇") >= 0 && (compact.indexOf("返回") >= 0 || compact.indexOf("離開") >= 0)) {
        return true;
      }
    }
    return false;
  }

  // v170-keyclone-rring (#1369/#1372): Detect GTA VI Key Cloning prompt / tool (`複製鑰匙` / `鑰匙複製器`).
  // Whenever active, `steal_car.js` MUST use `△` (`triangle`) ONLY and HARD-VETO `□` (`steal_break_window`)!
  function detectKeyClonePromptOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "unknown");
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
    if (compact.indexOf("出售價值") >= 0 || compact.indexOf("註冊費") >= 0 || compact.indexOf("給點顏色噴漆店") >= 0) {
      return false;
    }
    return /複製鑰匙|鑰匙複製器|複製車鑰|复制钥匙|钥匙复制器|复制车钥|key\s*clon|clone\s*key/i.test(raw) ||
      compact.indexOf("複製鑰匙") >= 0 ||
      compact.indexOf("鑰匙複製器") >= 0 ||
      compact.indexOf("复制钥匙") >= 0 ||
      compact.indexOf("钥匙复制器") >= 0;
  }

  function detectPauseOrMapMenuOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (detectSmartphoneOcr(obs)) return false;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    if (parts.length === 0) return false;
    const compact = parts.join(" ").replace(/\s+/g, "");
    if (
      compact.indexOf("重新置") >= 0 ||
      compact.indexOf("新增標記") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("關閉選單") >= 0
    ) {
      return true;
    }
    if (
      compact.indexOf("地圖") >= 0 &&
      (compact.indexOf("遊戲") >= 0 || compact.indexOf("設定") >= 0 || compact.indexOf("攝影工坊") >= 0 || compact.indexOf("商店") >= 0 || compact.indexOf("協助") >= 0)
    ) {
      return true;
    }
    if (
      compact.indexOf("載具") >= 0 &&
      (compact.indexOf("改裝商店") >= 0 || compact.indexOf("給點顏色噴漆店") >= 0 || compact.indexOf("加油站") >= 0 || compact.indexOf("洗車中心") >= 0)
    ) {
      return true;
    }
    return false;
  }

  // FSM v234i (#3440/#3442 E406 c03 Pause-Menu Overshoot into `攝影工坊` Photo-Mode Trap Cure):
  // 1) `detectMainPauseMenuOcr(obs)`: Strictly identifies GTA VI's top-level Main Pause Menu
  //    (`地圖 | 遊戲 | 商店 | 協助 | 攝影工坊 | 設定`) while excluding Full-Screen Map sidebar/cards,
  //    Save/Load submenu (`儲存遊戲`/`載入遊戲`), Pay 'n' Spray shop menu, and Photo Mode!
  // 2) `detectPhotoModeOcr(obs)`: Strictly identifies GTA VI's active Photo Mode (`攝影工坊`) HUD
  //    (`儲存相片`, `隱藏使用者介[面]`, `重設鏡頭`, `鏡頭移動速度`, `外觀比例`, `恢復為預設值`,
  //    `媒體相簿`, `鏡頭`+`格線|翻轉|景深|濾鏡|焦距`, or English `Photo Mode|Hide UI|Save Photo|Reset Camera`)
  //    while strictly excluding Pause Menu (`攝影工坊` row), Map sidebar, Pay 'n' Spray shop, and Settings!
  function detectMainPauseMenuOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (detectSmartphoneOcr(obs)) return false;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    if (parts.length === 0) return false;
    const compact = parts.join(" ").replace(/\s+/g, "");
    if (
      compact.indexOf("給點顏色噴漆店") >= 0 ||
      compact.indexOf("噴漆店") >= 0 ||
      compact.indexOf("重新置") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("關閉選單") >= 0 ||
      compact.indexOf("新增標記") >= 0 ||
      compact.indexOf("2D視角") >= 0 ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("沒有興趣") >= 0 ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("儲存相片") >= 0 ||
      compact.indexOf("重設鏡頭") >= 0 ||
      compact.indexOf("隱藏使用者介") >= 0
    ) {
      return false;
    }
    const hasMapTok = compact.indexOf("地圖") >= 0;
    const hasGameTok = compact.indexOf("遊戲") >= 0;
    const hasOtherPauseTok = Boolean(
      compact.indexOf("商店") >= 0 ||
      compact.indexOf("協助") >= 0 ||
      compact.indexOf("攝影工坊") >= 0 ||
      compact.indexOf("設定") >= 0
    );
    return Boolean((hasGameTok && hasOtherPauseTok) || (hasMapTok && (hasGameTok || hasOtherPauseTok)));
  }

  function detectPhotoModeOcr(obs) {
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
    // Strictly exclude Main Pause Menu (`地圖|遊戲|商店|協助|攝影工坊|設定`), Map sidebar/cards, Pay 'n' Spray Shop, Save/Load, & Settings!
    if (
      compact.indexOf("給點顏色噴漆店") >= 0 ||
      compact.indexOf("噴漆店") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("移除目的地") >= 0 ||
      compact.indexOf("重新置") >= 0 ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("沒有興趣") >= 0 ||
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("控制模式") >= 0 ||
      detectMainPauseMenuOcr(obs)
    ) {
      return false;
    }
    // Unmistakable Photo Mode HUD strings (Chinese + Vision-truncated `隱藏使用者介` + English)
    if (
      compact.indexOf("儲存相片") >= 0 ||
      compact.indexOf("隱藏使用者介") >= 0 ||
      compact.indexOf("重設鏡頭") >= 0 ||
      compact.indexOf("鏡頭移動速度") >= 0 ||
      compact.indexOf("外觀比例") >= 0 ||
      compact.indexOf("媒體相簿") >= 0 ||
      compact.indexOf("已儲存到PlayStation") >= 0 ||
      (compact.indexOf("恢復為預設值") >= 0 && compact.indexOf("音訊") < 0 && compact.indexOf("語言") < 0 && compact.indexOf("顯示") < 0 && compact.indexOf("設定") < 0) ||
      (compact.indexOf("鏡頭") >= 0 && (
        compact.indexOf("格線") >= 0 ||
        compact.indexOf("翻轉") >= 0 ||
        compact.indexOf("景深") >= 0 ||
        compact.indexOf("濾鏡") >= 0 ||
        compact.indexOf("焦距") >= 0 ||
        compact.indexOf("曝光") >= 0
      )) ||
      /\b(?:photo\s*mode|hide\s*ui|save\s*photo|reset\s*camera|camera\s*speed|aspect\s*ratio)\b/i.test(raw)
    ) {
      return true;
    }
    return false;
  }

  // Strict `dpad_up` Anti-Smartphone Guard (`v133-pit158`):
  // NEVER permit `dpad_up` outside verified Pause Menu / Full-Screen Map!
  function isPauseOrMapVerifiedForDpadUp(obs, opts) {
    if (!obs || typeof obs !== "object") return false;
    if (detectSmartphoneOcr(obs)) return false;
    const s1 = String(obs.s1 || obs.s1State || "unknown");
    if (s1 === "map") return true;
    if (s1 === "menu") {
      return !isFalseMenuInLiveDriving(obs);
    }
    if (s1 === "on_foot" || s1 === "in_water" || s1 === "in_combat") {
      return false;
    }
    const o = opts && typeof opts === "object" ? opts : {};
    const hasCvMenuConfirm = Boolean(o.cvPauseOrMapConfirmed === true);
    const hasOcrMenuConfirm = detectPauseOrMapMenuOcr(obs);
    if (!hasCvMenuConfirm && !hasOcrMenuConfirm) return false;
    const mmNow = (obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff)))
      ? Number(obs.minimapDiff)
      : 0;
    const egoNow = (obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed)))
      ? Number(obs.egoSpeed)
      : 0;
    if (mmNow >= 1.5 || egoNow >= 0.12) return false;
    return true;
  }

  function inspectEgoVehicleClass(obs) {
    const tr = (obs && obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
    const ev = (tr && tr.egoVehicle && typeof tr.egoVehicle === "object") ? tr.egoVehicle : null;
    // Pit Stop 91 (#872 E91 c08 18-wheeler boat-hauler semi-truck!) + Pit Stop 94 (#883 E94 forklift/bulldozer!)
    // + Pit Stop 118 (#970 v111 E117 c04 passing-bus side-livery OCR fix!):
    // - Explicit vehicle-control HUD prompts (`鬆開`, `移動貨叉`, `舉起`, `放下`, `傾倒`, `駛離`, etc.) ALWAYS trigger!
    // - Street-livery bus/coach words (`easygoing`, `coacned`, `coach`, `tour bus`, `transit bus`, `巴士`, `公車`, `客運`, `遊覽車`)
    //   MUST be confirmed by ego vehicle geometry (`egoTallBoxy === true || egoTopY <= 0.44 || !hasEgoVehMetrics`) so passing a
    //   blue `EasyGoing COACHES` bus in a low sedan (`egoTallBoxy: false, egoTopY: 0.542`) NEVER ejects us mid-traffic!
    let trailerDetachPrompt = false;
    let explicitWorkPrompt = false;
    let busLiveryOcr = false;
    // Pit Stop 120 (#978 v113) + Pit Stop 131 (#1014 v121 `麥霸子 猛騾`) + Pit Stop 134 (#1021 v122 `冒險家 過境者` van)
    // + v148-pit175 (#1195/#1196 E175 c01/c04 nighttime `州際 '97 班森` Benson box truck!):
    // - `OWN_COMMERCIAL_BANNER_RE` matches bottom-left own-vehicle name banners (`班森`, `州際'97`, `猛龐`, `Benson`, `Pounder`, `Boxville`)
    //   that NEVER appear on street billboards -> bails out in 0.5s even at pitch-black night when `egoTopY=0.542`!
    // - Keep v111 ego-geometry gating intact on bus/livery words so passing delivery trucks/buses never false-trigger on low sedans!
    // v149-pit176 (#1200 nit): Require mandatory apostrophe (`州際 '97`) or trailing `班森` so synthetic highway signs
    // (`州際 97 號公路`) can NEVER trigger a false commercial-truck bailout!
    // v154-pit181 (#1234/#1235 E181 c05/c07): Add exact `喬氏 MB2-10` garbage truck banner (`喬氏 MB2`, `MB2-10`, `垃圾車`)
    // plus geometry-gated side-body livery (`HOUSEHOLD ORDER`, `BIN OPERATIONS`). NEVER blacklist sellable `賽樂斯特`!
    // v156-pit183 (#1249/#1250 E183 c03/c08): Add unsellable commercial cargo vans `威皮 勁速` (`Vapid Speedo`) &
    // `威皮 瀾波` (`Rumpo`), plus geometry-gated side liveries (`R&J ASPHALT`, `DTH=`, `1.999.389.5836`).
    // v167-pit195 (#1338 E195 c06/c07): Add unsellable tow truck `州際 '80 拖曳者` (`拖北者`, `拖吊車`, `tow truck`)
    // plus geometry-gated `ROLLIN' WHEELS AUTOCARE 24 HOUR RECOVERY` (167-clip corpus: 1/167 TP, 0/166 FP!).
    // v168-pit196 (#1344 E196 c04): Add police vehicle banners `警用|警車|巡邏車|攔截者|police\s*(?:cruiser|interceptor|buffalo|stanier|transporter|bike|van)`
    // (174-clip corpus: 0/174 FP; STRICTLY preserves civilian `威皮 峻嶺 XL` and `VICE CITY POLICE DEPT` building signs!).
    // v172-atlas-polarity-cure (#1404/#1405 E201 c01/c04):
    // - Add `WASTE TRANSFER` garbage truck (`waste[\s\S]{0,8}transfer|transfer[\s\S]{0,12}services[\s\S]{0,16}555[\s\-–—.:：]?0158|305[\s\-–—.:：]?555[\s\-–—.:：]?0158`)
    //   unconditionally (0/ALL FP across all epochs, catches E201 c04 on-foot even when egoTopY=1).
    // - Add Corked Wines delivery van (`vice\s*city'?s\s*corked[\s\S]{0,8}wines|(?:c|g)?orke[du!！]?\s*wines[\s\S]{0,20}555[\s\-–—.:：]?0125|wines[\s\S]{0,16}555[\s\-–—.:：]?0125`)
    //   to geometry-gated `NON_SELLABLE_HEAVY_RE` ONLY (STRICTLY NEVER bare `CORKED WINES`!): catches E201 c01 (`egoTallBoxy=true, egoTopY=0.417`)
    //   while keeping Test #464 (`["威皮 夕浮", "CORKED WINES"]`) AND E190 c02 (low sedan `egoTopY=0.542` driving past a Corked Wines truck) 100% safe!
    // v173-vehicle-frame-depth (#1415/#1420 E202 c04/c05/c06):
    // - Add unblacklisted moped `塔鋸|拉格諾` (`0` FP across all epochs) to `OWN_COMMERCIAL_BANNER_RE`, `NON_SELLABLE_HEAVY_RE`, `MAPCARD_HEAVY_RE`.
    // - Add `agricore[\s\S]{0,10}mining` flatbed truck (`0` FP across all other epochs) to geometry-gated `NON_SELLABLE_HEAVY_RE` & `MAPCARD_HEAVY_RE`!
    // v177-stealth-gps-and-conversion-cure (#1490 E207 c03/c13/c19/c20 repeated `沒有興趣` vehicles — 0/301 FP corpus-verified!):
    // - Promote Chinese HUD banner `猛騾|麥霸子\s*猛騾` (Mule box truck, c13) to unconditional banner reject
    //   (keeping English `maibatsu mule` side-livery geometry-gated in `NON_SELLABLE_HEAVY_RE` per Pit Stop 131!)
    // - Add `旋風\s*雷電|雷電` (Coil Raiden EV, c03) & `汗血[寶賣]馬` (Grotti Cheetah supercar, stolen 2x in c19/c20)!
    // v182-canal-swim-nodoughnut-and-neon-ev-cure (#1542 E212 c08 `對菲斯特霓虹沒有興趣` EV — 0/ALL FP corpus-verified!):
    // - Add `菲斯特\s*霓虹|pfister\s*neon` (Pfister Neon EV, rejected by both 市中心 & 瓦克斯曼 島)!
    // v196 P2a (E227 c02 `對威弗勒白狗巴士沒有興趣` / `對座弗勒白狗巴士沒有興趣` tour coach bus):
    // Add `白狗巴士|(?:威|座)弗勒[\s\S]{0,6}巴士` to unconditional banner reject (bare `巴士` stays geometry-gated in `busLiveryOcr`!).
    // FSM v233b P1 #4 (#3209 E363 c04/c05 `威皮 守護者 TX2` unsellable commercial box truck instant reject):
    const OWN_COMMERCIAL_BANNER_RE = /威皮\s*守護者|守護者|\btx2\b|白狗巴士|(?:威|座)弗勒[\s\S]{0,6}巴士|菲斯特\s*霓虹|pfister\s*neon|猛騾|麥霸子\s*猛騾|旋風\s*雷電|雷電|汗血[寶賣]馬|班森|州際\s*'97|州際\s*'?97\s*班森|benson|猛龐|pounder|boxville|喬氏\s*mb2|mb2[\s\-–—]*10|垃圾車|waste[\s\S]{0,8}transfer|transfer[\s\S]{0,12}services[\s\S]{0,16}555[\s\-–—.:：]?0158|305[\s\-–—.:：]?555[\s\-–—.:：]?0158|威皮\s*勁速|勁速|vapid\s*speedo|\bspeedo\b|威皮\s*瀾波|瀾波|威皮\s*溜波|溜波|\brumpo\b|州際\s*['「1]?80|拖曳者|拖北者|拖吊車|tow\s*truck|警用|警車|巡邏車|攔截者|police\s*(?:cruiser|interceptor|buffalo|stanier|transporter|bike|van)|高爾夫球車|球車|凱迪|\bcaddy\b|golf[\s\-]*cart|塔鋸|拉格諾/i;
    // v161-pit188 (#1294): Add `\bryder\b|平板貨車|工程車` (STRICTLY NEVER bare `maibatsu`/`麥霸子` — Penumbra is sellable!).
    // v164-pit192 (#1315): Add `national\s*mail|mail\s*service|郵政` (`U.S. NATIONAL MAIL SERVICE` mail van).
    // v165-pit193 (#1321/#1323): Add `旭浮[\s\-–—]*e|翩[\s\-–—]*e|滑板車|電動滑板車|\bscooter\b` (e-scooter banner; `lombike`/`華特羅姆` handled by `detectBicycleOcr` with roadside-stand guard; STRICTLY preserves `威皮 夕浮`!).
    // v171 (#1389): Add unsellable Golf Cart (`高爾夫球車|球車|凱迪|\bcaddy\b|golf[\s\-]*cart`).
    const NON_SELLABLE_HEAVY_RE = /威皮\s*守護者|守護者|\btx2\b|白狗巴士|(?:威|座)弗勒[\s\S]{0,6}巴士|d7700|絕緻\s*d77|ocean'?s\s*booty|菲斯特\s*霓虹|pfister\s*neon|猛騾|麥霸子\s*猛騾|maibatsu\s*mule|旋風\s*雷電|雷電|汗血[寶賣]馬|過境者|冒險家\s*過境者|班森|州際\s*'97|州際\s*'?97\s*班森|benson|猛龐|pounder|boxville|喬氏\s*mb2|mb2[\s\-–—]*10|垃圾車|waste[\s\S]{0,8}transfer|transfer[\s\S]{0,12}services[\s\S]{0,16}555[\s\-–—.:：]?0158|305[\s\-–—.:：]?555[\s\-–—.:：]?0158|vice\s*city'?s\s*corked[\s\S]{0,8}wines|(?:c|g)?orke[du!！]?\s*wines[\s\S]{0,20}555[\s\-–—.:：]?0125|wines[\s\S]{0,16}555[\s\-–—.:：]?0125|agricore[\s\S]{0,10}mining|household\s*order|bin\s*operations|威皮\s*勁速|勁速|vapid\s*speedo|\bspeedo\b|威皮\s*瀾波|瀾波|威皮\s*溜波|溜波|\brumpo\b|r\s*&\s*j\s*asphalt|asphalt\s*co|dth\s*=|1[.\-\s]?999[.\-\s]?389[.\-\s]?5836|\bryder\b|平板貨車|工程車|national\s*mail|mail\s*service|郵政|旭浮[\s\-–—]*e|翩[\s\-–—]*e|滑板車|電動滑板車|\bscooter\b|州際\s*['「1]?80|拖曳者|拖北者|拖吊車|tow\s*truck|rollin'?[\s\-]*wheels|autocare|24\s*hour\s*recovery|警用|警車|巡邏車|攔截者|police\s*(?:cruiser|interceptor|buffalo|stanier|transporter|bike|van)|高爾夫球車|球車|凱迪|\bcaddy\b|golf[\s\-]*cart|塔鋸|拉格諾/i;
    if (obs && typeof obs === "object") {
      const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
      for (let i = 0; i < flds.length; i++) {
        const v = flds[i];
        if (!v) continue;
        const txt = Array.isArray(v) ? v.join(" ") : String(v);
        const compactTxt = txt.replace(/\s+/g, "");
        const low = txt.toLowerCase();
        if (compactTxt.indexOf("鬆開") >= 0 || low.indexOf("detach") >= 0) {
          trailerDetachPrompt = true;
        }
        if (
          OWN_COMMERCIAL_BANNER_RE.test(txt) ||
          OWN_COMMERCIAL_BANNER_RE.test(compactTxt) ||
          compactTxt.indexOf("移動貨叉") >= 0 ||
          compactTxt.indexOf("貨叉") >= 0 ||
          compactTxt.indexOf("堆高機") >= 0 ||
          compactTxt.indexOf("移動機械手臂") >= 0 ||
          compactTxt.indexOf("機械手臂") >= 0 ||
          compactTxt.indexOf("推土機") >= 0 ||
          compactTxt.indexOf("鏟斗") >= 0 ||
          compactTxt.indexOf("舉起") >= 0 ||
          compactTxt.indexOf("放下") >= 0 ||
          compactTxt.indexOf("傾倒") >= 0 ||
          compactTxt.indexOf("駛離") >= 0 ||
          compactTxt.indexOf("停泊") >= 0 ||
          compactTxt.indexOf("下錨") >= 0 ||
          compactTxt.indexOf("水上摩托車") >= 0 ||
          low.indexOf("move forks") >= 0 ||
          low.indexOf("forklift") >= 0 ||
          low.indexOf("bulldozer") >= 0 ||
          low.indexOf("undock") >= 0 ||
          low.indexOf("jet ski") >= 0
        ) {
          explicitWorkPrompt = true;
        }
        if (
          NON_SELLABLE_HEAVY_RE.test(txt) ||
          NON_SELLABLE_HEAVY_RE.test(compactTxt) ||
          compactTxt.indexOf("巴士") >= 0 ||
          compactTxt.indexOf("公車") >= 0 ||
          compactTxt.indexOf("客運") >= 0 ||
          compactTxt.indexOf("遊覽車") >= 0 ||
          low.indexOf("easygoing") >= 0 ||
          low.indexOf("coacned") >= 0 ||
          low.indexOf("coach") >= 0 ||
          low.indexOf("tour bus") >= 0 ||
          low.indexOf("transit bus") >= 0
        ) {
          busLiveryOcr = true;
        }
      }
    }
    const hasTopYEv = Boolean(
      ev &&
      ev.egoTopY !== undefined &&
      ev.egoTopY !== null &&
      Number.isFinite(Number(ev.egoTopY)) &&
      Number(ev.egoTopY) > 0
    );
    const hasEgoVehMetrics = Boolean(ev && (ev.egoTallBoxy !== undefined || hasTopYEv));
    const egoBusGeometryConfirmed = Boolean(
      !hasEgoVehMetrics ||
      (ev && ev.egoTallBoxy === true) ||
      (hasTopYEv && Number(ev.egoTopY) <= 0.44)
    );
    const heavyWorkPrompt = Boolean(explicitWorkPrompt || (busLiveryOcr && egoBusGeometryConfirmed));
    if (!ev && !trailerDetachPrompt && !heavyWorkPrompt) {
      return { hasField: false, ownRedSuv: false, unsellableCommercial: false, heavyWorkPrompt: false };
    }
    // Pit Stop 92 (#876 E92 c04..c07 black Maibatsu Penumbra sedan `egoHeightFrac=0.403, egoTopY=0.542, egoTallBoxy=false`!)
    // + v174-e204-gwagon-bridge-cure (#1455 E204 c01 `446 ft` Relay-Sell bailout on sellable `$2,370` White `貝飛特 迪布達` G-Wagon!):
    // Under a low overpass, a tall boxy sellable SUV/G-Wagon measures `egoTopY=0.375..0.389, egoHeightFrac=0.528..0.569, egoTallBoxy=true`
    // with ZERO commercial OCR! NEVER bail out an SUV/G-Wagon from pure geometry alone:
    //   - Require extreme cargo-wall silhouette (`(egoTopY <= 0.32 && egoHeightFrac >= 0.60) || egoTopY <= 0.30`) when live
    //     geometry metrics exist (preserving `Pit Stop 92` towering box truck `egoTopY=0.31, egoHeightFrac=0.62`, plus synthetic
    //     tests that omit `egoTopY`/`egoHeightFrac`), AND
    //   - Suppress pure-geometry OCR-free `unsellableCommercial` whenever Pay 'n' Spray GPS/dest is ALREADY active!
    //   - Keep `ownRedSuv`, `trailerDetachPrompt`, `heavyWorkPrompt` (all commercial/moped/truck OCR), and `egoYellowHeavy` 100% active!
    const hasRedFracEv = Boolean(ev && ev.egoRedFrac !== undefined && ev.egoRedFrac !== null && Number.isFinite(Number(ev.egoRedFrac)));
    const hasHFracEv = Boolean(ev && ev.egoHeightFrac !== undefined && ev.egoHeightFrac !== null && Number.isFinite(Number(ev.egoHeightFrac)));
    const redSuvSuppressedByLowRed = Boolean(
      (hasRedFracEv && Number(ev.egoRedFrac) < 0.22) ||
      (hasHFracEv && Number(ev.egoHeightFrac) < 0.35)
    );
    const ownRedSuv = Boolean(ev && ev.egoOwnRedSuvRisk === true && !redSuvSuppressedByLowRed);
    const topYValEv = hasTopYEv ? Number(ev.egoTopY) : 1.0;
    const hFracValEv = hasHFracEv ? Number(ev.egoHeightFrac) : 0.0;
    const extremeCargoWallGeometry = Boolean(
      ev && (
        (hasTopYEv && topYValEv <= 0.30) ||
        (hasTopYEv && hasHFracEv && topYValEv <= 0.34 && hFracValEv >= 0.575) ||
        (ev.egoTallBoxy === true && !hasTopYEv && !hasHFracEv)
      )
    );
    const hasActivePayNSprayGpsForClass = Boolean(
      obs && (
        Boolean(obs.gpsDetected) ||
        (Number(obs.minimapGpsConf) || 0) >= 0.35 ||
        Boolean(obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true)
      )
    );
    const pureGeoBoxTruck = Boolean(
      !hasActivePayNSprayGpsForClass && (
        extremeCargoWallGeometry ||
        Boolean(ev && ev.egoOversizedCommercial === true)
      )
    );
    const unsellableCommercial = Boolean(
      trailerDetachPrompt ||
      heavyWorkPrompt ||
      pureGeoBoxTruck ||
      (ev && (
        ev.egoYellowHeavy === true ||
        (Number(ev.egoYellowFrac) || 0) >= 0.18
      ))
    );
    const egoRedFracNum = hasRedFracEv ? Number(ev.egoRedFrac) : null;
    const redEvidenceForPersonalCar = Boolean(
      ownRedSuv ||
      (ev && ev.egoOwnRedSuvRisk === true) ||
      (egoRedFracNum !== null && egoRedFracNum >= 0.12)
    );
    const isConfirmedNonRedSedan = Boolean(
      egoRedFracNum !== null &&
      egoRedFracNum < 0.12 &&
      !ownRedSuv &&
      !(ev && ev.egoOwnRedSuvRisk === true) &&
      !unsellableCommercial
    );
    return {
      hasField: true,
      ownRedSuv: ownRedSuv,
      unsellableCommercial: unsellableCommercial,
      trailerDetachPrompt: trailerDetachPrompt,
      heavyWorkPrompt: heavyWorkPrompt,
      egoRedFrac: egoRedFracNum,
      redEvidenceForPersonalCar: redEvidenceForPersonalCar,
      isConfirmedNonRedSedan: isConfirmedNonRedSedan,
    };
  }

  // v173 (#1433 Direct User Directive — "策略先求有，不管要多遠，只要近的賣得掉就好"):
  // Pick the NEAREST open non-cooldown Pay 'n' Spray (no minimum distance lock; cooldown-clock/沒有興趣 skip stays 100% intact!).
  const MIN_SELL_BRANCH_MILES = 0.0;
  const MAX_PREFERRED_SELL_BRANCH_MILES = 1.65;

  /**
   * Parses exact Pay 'n' Spray distance in miles from Pause Map OCR lines/strings/obs.
   * Supports miles (`0.68 英里` / `1.12 mi`), feet (`850 英尺` / `156 ft` -> `/ 5280`),
   * kilometers (`1.2 公里` / `1.2 km` -> `/ 1.60934`), and meters (`950 公尺` / `950 m` -> `/ 1609.34`).
   * Strictly ignores dollar prices (`$1,360`) and returns `null` if no distance token is present.
   */
  function parsePayNSprayDistanceMiles(ocrInput) {
    if (!ocrInput) return null;
    const rawLines = [];
    if (Array.isArray(ocrInput)) {
      for (let i = 0; i < ocrInput.length; i++) {
        if (ocrInput[i]) rawLines.push(String(ocrInput[i]));
      }
    } else if (typeof ocrInput === "string") {
      rawLines.push(ocrInput);
    } else if (typeof ocrInput === "object") {
      const fields = [ocrInput.v3LiveOCRSample, ocrInput.ocrText, ocrInput.hudText];
      for (let i = 0; i < fields.length; i++) {
        const v = fields[i];
        if (!v) continue;
        if (Array.isArray(v)) {
          for (let j = 0; j < v.length; j++) {
            if (v[j]) rawLines.push(String(v[j]));
          }
        } else {
          rawLines.push(String(v));
        }
      }
    }
    if (rawLines.length === 0) return null;

    function normDigits(s) {
      return String(s || "")
        .replace(/[０-９]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0xFEE0))
        .replace(/．/g, ".");
    }
    function parseNum(numStr, allowCommaThousands) {
      let s = String(numStr || "").trim();
      if (!s) return NaN;
      if (allowCommaThousands) {
        s = s.replace(/,/g, "");
      } else if (s.indexOf(",") >= 0 && s.indexOf(".") < 0) {
        // OCR comma-as-decimal artifact (e.g. `0,72 英里` -> `0.72`)
        s = s.replace(",", ".");
      }
      return Number(s);
    }
    function scanLine(line) {
      const s = normDigits(line).replace(/\$\s*[\d,.]+/g, " ");
      // 1) Miles: `0.68 英里`, `1.12 mi`, `0.72 miles`, `0.8 哩`, `0.43.英里`, `◎.43 英里` (OCR `0`->`◎` glyph)
      let m = s.match(/[◎○●◯]\s*([.,]\d+)\.?\s*(?:英里|哩)/);
      if (!m) m = s.match(/(\d+(?:[.,]\d+)?)\.?\s*(?:英里|哩)/);
      if (!m) m = s.match(/(\d+(?:[.,]\d+)?)\s*mi(?:les?)?(?![a-z])/i);
      if (m) {
        const rawNum = m[1].startsWith(".") || m[1].startsWith(",") ? ("0" + m[1]) : m[1];
        const val = parseNum(rawNum, false);
        if (Number.isFinite(val) && val >= 0 && val <= 50) return val;
      }
      // 2) Kilometers: `1.2 公里`, `1.5 km`
      m = s.match(/(\d+(?:[.,]\d+)?)\s*(?:公里|km)(?![a-z])/i);
      if (m) {
        const val = parseNum(m[1], false);
        if (Number.isFinite(val) && val >= 0 && val <= 80) return val / 1.60934;
      }
      // 3) Feet: `850 英尺`, `256 英尺`, `156 ft`, `450 呎`, `300 feet` (plus pin-occluded standalone `英尺`/`英呎` -> 0.05 mi < 0.65 mi!)
      m = s.match(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:英尺|英呎|呎)/);
      if (!m) m = s.match(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:ft|feet)(?![a-z])/i);
      if (m) {
        const val = parseNum(m[1], true);
        if (Number.isFinite(val) && val >= 0 && val <= 264000) return val / 5280.0;
      }
      if (/英尺|英呎/.test(s) && !/左轉|右轉|迴轉/.test(s)) {
        return 0.05; // Any Pay 'n' Spray card displayed in feet is guaranteed < 1000 ft (< 0.19 mi << 0.65 mi)!
      }
      // 4) Meters: `950 公尺`, `450 米`, `900 m` (excluding `mi`/`mm`/`mp`)
      m = s.match(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:公尺|米)/);
      if (!m) m = s.match(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*m(?![a-z])/i);
      if (m) {
        const val = parseNum(m[1], true);
        if (Number.isFinite(val) && val >= 0 && val <= 80000) return val / 1609.34;
      }
      return null;
    }

    // Prefer non-turn-guidance lines first, fallback to any line
    let fallbackDist = null;
    for (let i = 0; i < rawLines.length; i++) {
      const d = scanLine(rawLines[i]);
      if (d !== null) {
        const isTurnHint = /左轉|右轉|迴轉/.test(rawLines[i]);
        if (!isTurnHint) return d;
        if (fallbackDist === null) fallbackDist = d;
      }
    }
    return fallbackDist;
  }

  /**
   * v200 P0 (#1698/#1699): Parse HUD turn guidance within <= 100 ft (`左轉 49 英尺`, `右轉 80 ft`).
   */
  function detectHudNearTurnInstruction(obs) {
    if (!obs) return { active: false, dir: 0, feet: null };
    const rawLines = [];
    if (Array.isArray(obs.v3LiveOCRSample)) {
      for (let i = 0; i < obs.v3LiveOCRSample.length; i++) {
        if (obs.v3LiveOCRSample[i] !== null && obs.v3LiveOCRSample[i] !== undefined) {
          rawLines.push(String(obs.v3LiveOCRSample[i]));
        }
      }
    }
    if (obs.ocrText) rawLines.push(String(obs.ocrText));
    if (obs.hudText) rawLines.push(String(obs.hudText));
    for (let i = 0; i < rawLines.length; i++) {
      const s = rawLines[i].replace(/\s+/g, "");
      const m = s.match(/(左轉|右轉)(\d{1,4})(?:英尺|英呎|呎|ft)/i);
      if (m) {
        const ft = Number(m[2]);
        if (Number.isFinite(ft) && ft >= 0 && ft <= 100) {
          return { active: true, dir: m[1] === "左轉" ? -1.0 : 1.0, feet: ft };
        }
      }
    }
    return { active: false, dir: 0, feet: null };
  }

  /**
   * v201 P2b (#1740/#1744 E236 c16/c17 `TOPFUN / 支付入場費 -$250` RC Drone Van Blacklist):
   * Reject the TOPFUN RC Drone Van side-activity prompt so Jason never pays -$250 or wastes 60s lockpicking it!
   */
  function detectRcDroneVanOcr(obs) {
    if (!obs) return false;
    const parts = [];
    if (Array.isArray(obs.v3LiveOCRSample)) parts.push(obs.v3LiveOCRSample.join(" "));
    if (obs.ocrText) parts.push(String(obs.ocrText));
    if (obs.hudText) parts.push(String(obs.hudText));
    const compact = parts.join(" ").replace(/\s+/g, "");
    if (!compact) return false;
    if (/支付入場費|入場費|費用已支付|頂趣無人機|頂趣|無人機\d+\/\d+/i.test(compact)) return true;
    if (/topfun|modelstore|leonida['’]?s#[1il]rc|#[1il]rc&?model/i.test(compact)) return true;
    return false;
  }

  function inspectPayNSprayMapCardOcr(obs) {
    const empty = {
      hasCard: false,
      hasInterest: false,
      noInterestBranch: false,
      noVehicleOnFoot: false,
      abortOwnCar: false,
      abortUnsellable: false,
      confirmedStolenSedan: false,
      distMiles: null,
      tooClose: false,
      preferredRange: false,
    };
    if (!obs || typeof obs !== "object") return empty;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const lines = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      if (Array.isArray(v)) {
        for (let j = 0; j < v.length; j++) {
          if (v[j]) lines.push(String(v[j]));
        }
      } else {
        lines.push(String(v));
      }
    }
    if (lines.length === 0) return empty;
    const raw = lines.join(" ");
    const compact = raw.replace(/\s+/g, "");
    const low = raw.toLowerCase();
    // Pit Stop 92 (#876 E92 c01 t=34.6s `$1,360` silver sedan!):
    // HARD EXCLUDE left-hand top-level category menu (`改裝商店`/`加油站`/`洗車中心`/`充電站`/`投放點`)!
    // Never abort a sellable sedan before the right-side branch detail card loads!
    const isLeftCategoryMenu = Boolean(
      compact.indexOf("加油站") >= 0 ||
      compact.indexOf("洗車中心") >= 0 ||
      compact.indexOf("充電站") >= 0 ||
      compact.indexOf("改裝商店") >= 0 ||
      compact.indexOf("投放點") >= 0
    );
    if (isLeftCategoryMenu) return empty;

    // Pit Stop 97 (#893 E97 c06 t=66.4s `「$ 無載具可出售」` on foot!):
    // Immediately detect on-foot map card -> close map (◯) & return straight to sedan search (NO △ exit needed!).
    const noVehicleOnFoot = Boolean(
      compact.indexOf("無載具可出售") >= 0 ||
      compact.indexOf("沒有載具可出售") >= 0 ||
      low.indexOf("no vehicle to sell") >= 0 ||
      low.indexOf("no vehicle available") >= 0
    );
    if (noVehicleOnFoot) {
      return {
        hasCard: true,
        hasInterest: false,
        noInterestBranch: false,
        noVehicleOnFoot: true,
        abortOwnCar: false,
        abortUnsellable: false,
        confirmedStolenSedan: false,
        distMiles: null,
        tooClose: false,
        preferredRange: false,
      };
    }

    // Pit Stop 94 (#883 E94 c01 `「對HVY 堆高機沒有興趣」` substring bug!):
    // MUST check negative rejection phrases STRICTLY FIRST so `'沒有興趣'.includes('有興趣')` NEVER tricks `hasInterest`!
    const noInterestText = Boolean(
      compact.indexOf("沒有興趣") >= 0 ||
      compact.indexOf("沒興趣") >= 0 ||
      compact.indexOf("無興趣") >= 0 ||
      compact.indexOf("不感興趣") >= 0 ||
      low.indexOf("not interested") >= 0 ||
      low.indexOf("no interest") >= 0
    );
    const unsellableText = Boolean(
      noInterestText ||
      compact.indexOf("無法") >= 0 ||
      compact.indexOf("不接受") >= 0 ||
      compact.indexOf("不收購") >= 0 ||
      compact.indexOf("無法替此載具") >= 0 ||
      compact.indexOf("過大") >= 0 ||
      compact.indexOf("提供服務") >= 0 ||
      low.indexOf("too big") >= 0 ||
      low.indexOf("cannot sell") >= 0
    );
    const hasInterest = Boolean(!unsellableText && /有[興具]趣/.test(compact));

    // v169-pit197 (#1354 E197 c01 f=2026 `$2,490` `奧北 艾尼牧斯`): Vision OCR reads `註冊費` as `註冊員`!
    // 188-clip corpus proof: Own Registered Cars NEVER print `註冊*` (they print `已登記`/`個人載具` or omit col 2).
    const hasRegFee = Boolean(/[註注][冊册][費員買賣資]/.test(compact) || low.indexOf("registration") >= 0);
    // v162-pit189 (#1299 E189 c02 f=532..555 `$1,925` sellable `絕緻 屌王`):
    // An Own Registered Personal Car NEVER displays 2 dollar prices (no registration fee). When delayed OCR shows
    // `出售價值` + TWO `$` amounts (`$1,925 | $6,400`) before `註冊費` settles 16f later, NEVER false-abort own car!
    // Iron Law #2 stays 100% intact (`已登記`/`個人載具`/`你的載具` OR single-price `出售價值` without `註冊費` STILL aborts!).
    const dollarMatches = raw.match(/[$＄]\s*\d[\d,]*/g) || [];
    const hasTwoDollarPrices = dollarMatches.length >= 2;
    const hasDetailBody = Boolean(
      compact.indexOf("提供載具維修") >= 0 ||
      hasInterest ||
      noInterestText ||
      compact.indexOf("收購並登記") >= 0
    );
    const ownText = Boolean(
      compact.indexOf("已登記") >= 0 ||
      compact.indexOf("個人載具") >= 0 ||
      compact.indexOf("你的載具") >= 0 ||
      low.indexOf("personal vehicle") >= 0
    );
    // v199 P0 (#1692/#1693 E230 c15@325..330 `$3,245` sellable `威皮 公路霸者 GT` OCR `雲世售價值` false-abort!):
    // Vision OCR occasionally corrupts the leading `出` of `出售價值` (`雲世售價值`, `售償值`, `出售價`).
    // Accept those OCR variants, OR (`hasRegFee && hasTwoDollarPrices` when `!ownText && !unsellableText`),
    // OR confirmed interest (`hasInterest && !unsellableText && !ownText`), so `missingSellValOnFullDetailCard`
    // NEVER aborts a confirmed interested sellable car while preserving 100% Own Red SUV & unsellable rejections!
    const hasSellValLabel = Boolean(
      /出售價值|售[價償]值|出售價/.test(compact) ||
      low.indexOf("sell value") >= 0
    );
    const hasSellVal = Boolean(
      hasSellValLabel ||
      (!ownText && !unsellableText && hasRegFee && hasTwoDollarPrices) ||
      (!ownText && !unsellableText && hasInterest)
    );
    const hasCard = Boolean(hasDetailBody || hasSellVal || hasRegFee || ownText || unsellableText);
    if (!hasCard) return empty;
    const abortOwnCar = Boolean(
      ownText ||
      (hasSellValLabel && !hasRegFee && !hasTwoDollarPrices && (hasDetailBody || lines.length >= 4))
    );
    // Pit Stop 92 (#876) + Pit Stop 94 (#883) + v137-pit162 (#1125 E162 c01 `華特羅姆單車`/`單弹`):
    // Any explicit negative/unsellable text (`沒有興趣`/`沒興趣`/`無興趣`/`不感興趣`/`無法`/`不接受`/`不收購`)
    // OR full detail card missing `出售價值` IMMEDIATELY sets `abortUnsellable = true`!
    // Heavy/work vehicles AND bicycles (`華特羅姆`/`單車`/`單弹`/`自行車`/`腳踏車`/`lombike`/`bicycle`) set
    // `heavyUnsellableCard = true` (`noInterestBranch = false`) so Row 0 aborts immediately without checking branches 2..6!
    const MAPCARD_HEAVY_RE = /威皮\s*守護者|守護者|\btx2\b|白狗巴士|(?:威|座)弗勒|d7700|絕緻\s*d77|菲斯特\s*霓虹|pfister\s*neon|猛騾|麥霸子\s*猛騾|maibatsu\s*mule|旋風\s*雷電|雷電|汗血[寶賣]馬|過境者|冒險家\s*過境者|班森|州際\s*'?97|benson|猛龐|pounder|boxville|喬氏\s*mb2|mb2[\s\-–—]*10|垃圾車|waste[\s\S]{0,8}transfer|agricore[\s\S]{0,10}mining|威皮\s*勁速|勁速|vapid\s*speedo|\bspeedo\b|威皮\s*瀾波|瀾波|威皮\s*溜波|溜波|\brumpo\b|貨櫃車|廂型貨車|堆高機|推高機|砂石車|水泥車|巴士|公車|客運|遊覽車|華特羅姆|單車|單弹|自行車|腳踏車|lombike|bicycle|\bryder\b|平板貨車|工程車|national\s*mail|mail\s*service|郵政|旭浮[\s\-–—]*e|翩[\s\-–—]*e|滑板車|電動滑板車|\bscooter\b|州際\s*['「1]?80|拖曳者|拖北者|拖吊車|tow\s*truck|警用|警車|巡邏車|攔截者|police\s*(?:cruiser|interceptor|buffalo|stanier|transporter|bike|van)|高爾夫球車|球車|凱迪|\bcaddy\b|golf[\s\-]*cart|塔鋸|拉格諾/i;
    const heavyVehicleNameMatch = Boolean(MAPCARD_HEAVY_RE.test(low) || MAPCARD_HEAVY_RE.test(compact));
    const heavyUnsellableCard = Boolean(
      !abortOwnCar &&
      unsellableText &&
      heavyVehicleNameMatch
    );
    const missingSellValOnFullDetailCard = Boolean(!hasSellVal && compact.indexOf("提供載具維修") >= 0 && lines.length >= 6);
    const abortUnsellable = Boolean(!abortOwnCar && (unsellableText || missingSellValOnFullDetailCard));
    const hasDollarPrice = dollarMatches.length >= 1;
    const isPayNSprayCard = Boolean(compact.indexOf("給點顏色噴漆店") >= 0 || hasDetailBody);
    const confirmedStolenSedan = Boolean(hasSellVal && (hasRegFee || hasTwoDollarPrices) && !ownText && !abortOwnCar && !abortUnsellable && !heavyVehicleNameMatch);
    const vehicleMapCardSellable = Boolean(confirmedStolenSedan && hasDollarPrice);
    const distMiles = parsePayNSprayDistanceMiles(lines);
    const tooClose = Boolean(MIN_SELL_BRANCH_MILES > 0 && distMiles !== null && distMiles < MIN_SELL_BRANCH_MILES);
    const preferredRange = Boolean(distMiles !== null && distMiles >= MIN_SELL_BRANCH_MILES && distMiles <= MAX_PREFERRED_SELL_BRANCH_MILES);
    return {
      hasCard: true,
      hasInterest: hasInterest,
      noInterestBranch: Boolean(noInterestText && !heavyUnsellableCard),
      heavyUnsellableCard: heavyUnsellableCard,
      noVehicleOnFoot: false,
      explicitOwnText: ownText,
      explicitUnsellableText: unsellableText,
      missingSellValOnFullDetailCard: missingSellValOnFullDetailCard,
      abortOwnCar: abortOwnCar,
      abortUnsellable: abortUnsellable,
      confirmedStolenSedan: confirmedStolenSedan,
      vehicleMapCardSellable: vehicleMapCardSellable,
      isPayNSprayCard: isPayNSprayCard,
      distMiles: distMiles,
      tooClose: tooClose,
      preferredRange: preferredRange,
    };
  }

  /**
   * Pit Stop 83 (#833 v84-pit83 — Final-50m Pay 'n' Spray Garage Bay Homing):
   * On concrete Pay 'n' Spray forecourts where `RoadSemSeg` drops (`corridorRoad9 ~ 0`) and cyan GPS fades,
   * disable asphalt-pull back onto the main street and steer cleanly by:
   *   `0.65 * destBearing + 0.35 * openDoorwayDepthBias`
   * (deepest `corridorDepth9` bay doorway sector avoiding `poleProx9 >= 0.70`), holding gentle confident roll
   * `r2 = 0.32..0.36, l2 = 0` straight into the open garage bay!
   */
  function computeFinalGarageHomingAction(obs, opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const maxSteer = clamp(Number(o.maxSteer) || 0.85, 0.35, 1.0);
    const route = (obs && obs.route && typeof obs.route === "object") ? obs.route : null;
    const hasLiveBearing = Boolean(route && route.destInMinimap === true && Number.isFinite(Number(route.destBearing)));
    const destBearing = clamp(
      hasLiveBearing ? Number(route.destBearing) : (Number.isFinite(Number(o.fallbackDestBearing)) ? Number(o.fallbackDestBearing) : 0.0),
      -1.0,
      1.0
    );

    const vfdH = resolveVehicleFrameSensors(obs);
    const d9 = (!vfdH.depthInvalidOutOfFov && Array.isArray(vfdH.depth9) && vfdH.depth9.length === 9) ? vfdH.depth9 : null;
    const r9Fore = (!vfdH.depthInvalidOutOfFov && Array.isArray(vfdH.road9) && vfdH.road9.length === 9)
      ? vfdH.road9
      : (obs && Array.isArray(obs.roadSeg9) && obs.roadSeg9.length === 9 ? obs.roadSeg9 : null);
    const pole9 = (!vfdH.depthInvalidOutOfFov && Array.isArray(vfdH.pole9) && vfdH.pole9.length === 9) ? vfdH.pole9 : null;
    const binVisH = vfdH.binVisible9;
    const forecourtNoDest = Boolean(o.forecourtNoDestMode === true && !hasLiveBearing);
    const centerBayOpenD9 = Boolean(d9 && (Number(d9[4]) || 0) >= 0.60);
    const leftStreetFarOpen = Boolean(d9 && Math.max(Number(d9[0]) || 0, Number(d9[1]) || 0, Number(d9[2]) || 0) >= 0.78);
    const rightStreetFarOpen = Boolean(d9 && Math.max(Number(d9[6]) || 0, Number(d9[7]) || 0, Number(d9[8]) || 0) >= 0.78);
    const forecourtStreetSuppressOppSide = Boolean(
      forecourtNoDest &&
      d9 &&
      (Number(d9[4]) || 0) >= 0.65 &&
      Math.abs(destBearing) >= 0.08 &&
      ((destBearing < 0 && rightStreetFarOpen) || (destBearing > 0 && leftStreetFarOpen))
    );
    let openDoorwayDepthBias = destBearing;
    if (d9) {
      const binScores = new Array(9).fill(0.0);
      let bestIdx = 4;
      let bestSc = -1.0;
      for (let i = 0; i < 9; i++) {
        if (binVisH && binVisH[i] === false) continue;
        // v209 Fix 1A (E259 c07/c08 & E261 c10/c11 Barcelo PURE LUBE sunlit street-beside-bay guard):
        // In forecourtNoDest when center bay is open (>=0.65) and last bay bearing points LEFT/RIGHT,
        // do not let the outer sunlit street bins on the opposite side (i>=7 or i<=1) drag steering into the forklift!
        if (forecourtStreetSuppressOppSide) {
          if (destBearing < 0 && i >= 7) continue;
          if (destBearing > 0 && i <= 1) continue;
        }
        const dv = clamp(Number(d9[i]) || 0.0, 0.0, 1.0);
        const rv = r9Fore ? clamp(Number(r9Fore[i]) || 0.0, 0.0, 1.0) : 0.0;
        const pv = pole9 ? clamp(Number(pole9[i]) || 0.0, 0.0, 1.0) : 0.0;
        const poleMult = pv >= 0.70 ? 0.15 : (pv >= 0.55 ? 0.55 : 1.0);
        const bearBonus = forecourtNoDest
          ? (0.14 * Math.max(0.0, 1.0 - Math.abs(CORRIDOR_X[i] - destBearing)) + 0.22 * rv + 0.10 * (1.0 - Math.abs(CORRIDOR_X[i])))
          : (0.24 * Math.max(0.0, 1.0 - Math.abs(CORRIDOR_X[i] - destBearing)));
        const sc = (dv + bearBonus) * poleMult;
        binScores[i] = sc;
        if (sc > bestSc) {
          bestSc = sc;
          bestIdx = i;
        }
      }
      let wSum = binScores[bestIdx];
      let xSum = CORRIDOR_X[bestIdx] * wSum;
      if (bestIdx > 0 && binScores[bestIdx - 1] > 0.20) {
        const wL = binScores[bestIdx - 1] * 0.45;
        wSum += wL;
        xSum += CORRIDOR_X[bestIdx - 1] * wL;
      }
      if (bestIdx < 8 && binScores[bestIdx + 1] > 0.20) {
        const wR = binScores[bestIdx + 1] * 0.45;
        wSum += wR;
        xSum += CORRIDOR_X[bestIdx + 1] * wR;
      }
      openDoorwayDepthBias = wSum > 1e-6 ? clamp(xSum / wSum, -1.0, 1.0) : CORRIDOR_X[bestIdx];
    }

    const liveDistH = (route && route.destInMinimap === true && Number.isFinite(Number(route.destDistNorm)))
      ? Number(route.destDistNorm)
      : (Number.isFinite(Number(o.fallbackDestDistNorm)) ? Number(o.fallbackDestDistNorm) : 0.30);
    // Pit Stop 99 (#900 v100-pit99 — Stage-5.6.2 Unringed `[spray]` Courtyard Lock Pairing!)
    // + v201 P0 (E235 c07 2m-right forecourt bay homing when `destInMinimap` & `gps` disappear at <= 95 ft!):
    // When `forecourtNoDest` is active, trust `openDoorwayDepthBias` (0.65) + `destBearing` nudge (0.35, or 0 if ~0)
    // so the car steers directly into the open doorway gap instead of creeping straight (`lx=0.00`) into a wall!
    const inStage562TightBay = Boolean(route && route.destInMinimap === true && liveDistH <= 0.35);
    const bearWeight = forecourtNoDest ? (Math.abs(destBearing) >= 0.05 ? 0.35 : 0.0) : (inStage562TightBay ? 0.82 : 0.68);
    const depthWeight = 1.0 - bearWeight;
    let lxRaw = clamp(bearWeight * destBearing + depthWeight * openDoorwayDepthBias, -maxSteer, maxSteer);
    // Pit Stop 88 (#856 E88 c08 48ft bay-corner wooden utility pole `poleProx9[4] >= 0.50`):
    // Gently nudge away from a center bay-corner pole toward the wider/cleaner doorway side without altering homing!
    if (d9 && pole9 && Number(pole9[4]) >= 0.50) {
      const leftClearP = ((Number(d9[2]) || 0) + (Number(d9[3]) || 0)) - ((Number(pole9[2]) || 0) + (Number(pole9[3]) || 0));
      const rightClearP = ((Number(d9[5]) || 0) + (Number(d9[6]) || 0)) - ((Number(pole9[5]) || 0) + (Number(pole9[6]) || 0));
      const nudgeSignP = leftClearP >= rightClearP ? -1.0 : 1.0;
      const nudgeMagP = clamp((Number(pole9[4]) - 0.45) * 0.45, 0.06, 0.16);
      lxRaw = clamp(lxRaw + nudgeSignP * nudgeMagP, -maxSteer, maxSteer);
    }
    // Pit Stop 107 (#926 v106-pit107) + Pit Stop 130 (#1011 v120-pit130 E130 c05 10-Inch Doorway Miss!):
    // When aimed nearly straight into the bay (`|destBearing| < 0.45`), keep Pit Stop 107 IBC-tank `lowerWingDepthLR`
    // clearance (`±0.16` + `applyLowerWingCornerGuard`).
    // BUT inside tight courtyard (`inStage562TightBay`: `destDistNorm <= 0.35`) when the open bay doorway is
    // sharply to one side (`|destBearing| >= 0.45`, e.g. E130 c05 `dist=0.26, brg=+0.90, lw=[0.55,0.25]`),
    // DO NOT let the doorway wall/flag on the SAME side as `destBearing` fight/crush `lxRaw` down to `+0.14`!
    // Give `destBearing` authoritative turning steer (`|lx| >= clamp(|brg|*0.85, 0.55, 0.82)` in `sign(destBearing)`)!
    const steepBayDoorTurn = Boolean(inStage562TightBay && Math.abs(destBearing) >= 0.45);
    // v209 Fix 1A (#1981/#1982 E261 c10 f=465..527 & E259 c07 f=4320 / c08 f=0 Barcelo PURE LUBE forklift pinch):
    // When approaching an open bay whose doorframe/palm sits on the SAME side as `destBearing` (`|destBearing| >= 0.12`
    // in tight bay, or `>= 0.08` in `forecourtNoDest` with open center bay `d9[4] >= 0.65`) while the OPPOSITE side
    // is the deeper sunlit adjacent street (`wingHom[opp] >= 0.50` & `oppFar >= 0.78`), DO NOT let `lowerWingDepthLR`
    // (`±0.16` + `applyLowerWingCornerGuard`) flip `lxRaw` to the opposite sign of `destBearing` straight into the
    // right-lip yellow HVY forklift! Preserves Pit Stop 107 dead-ahead (`destBearing === 0.0`) IBC-tote clearance 100%!
    const wingHom = readLowerWingDepthLR(obs);
    const bayLeftOppStreetGuard = Boolean(
      wingHom &&
      wingHom[0] < 0.38 &&
      wingHom[1] >= 0.50 &&
      centerBayOpenD9 &&
      rightStreetFarOpen && (
        (inStage562TightBay && destBearing <= -0.12) ||
        (forecourtStreetSuppressOppSide && destBearing <= -0.08)
      )
    );
    const bayRightOppStreetGuard = Boolean(
      wingHom &&
      wingHom[1] < 0.38 &&
      wingHom[0] >= 0.50 &&
      centerBayOpenD9 &&
      leftStreetFarOpen && (
        (inStage562TightBay && destBearing >= 0.12) ||
        (forecourtStreetSuppressOppSide && destBearing >= 0.08)
      )
    );
    const suppressAwayFromBayWingPush = Boolean(bayLeftOppStreetGuard || bayRightOppStreetGuard);
    if (wingHom) {
      if (!steepBayDoorTurn && !suppressAwayFromBayWingPush) {
        if (wingHom[0] < 0.38 && wingHom[1] >= 0.50) {
          lxRaw = clamp(lxRaw + 0.16, -maxSteer, maxSteer);
        } else if (wingHom[1] < 0.38 && wingHom[0] >= 0.50) {
          lxRaw = clamp(lxRaw - 0.16, -maxSteer, maxSteer);
        }
        lxRaw = applyLowerWingCornerGuard(lxRaw, wingHom, maxSteer);
      } else {
        // Only allow opposite-side wing nudge (which pushes TOWARD the open bay doorway), never away from it!
        if (destBearing > 0 && wingHom[0] < 0.38 && wingHom[1] >= 0.50) {
          lxRaw = clamp(lxRaw + 0.16, -maxSteer, maxSteer);
        } else if (destBearing < 0 && wingHom[1] < 0.38 && wingHom[0] >= 0.50) {
          lxRaw = clamp(lxRaw - 0.16, -maxSteer, maxSteer);
        }
      }
    }
    if (suppressAwayFromBayWingPush && !steepBayDoorTurn) {
      const baySignV209 = destBearing >= 0 ? 1.0 : -1.0;
      const minBayLxV209 = inStage562TightBay
        ? Math.min(0.18, Math.abs(destBearing) * 0.55)
        : 0.0;
      if ((lxRaw * baySignV209) < minBayLxV209) {
        lxRaw = clamp(baySignV209 * minBayLxV209, -maxSteer, maxSteer);
      }
    }
    if (steepBayDoorTurn) {
      const authSignH = destBearing >= 0 ? 1.0 : -1.0;
      const authMinMagH = clamp(Math.abs(destBearing) * 0.85, 0.55, Math.min(0.82, maxSteer));
      if ((lxRaw * authSignH) < authMinMagH) {
        lxRaw = clamp(authSignH * authMinMagH, -maxSteer, maxSteer);
      }
    }
    const hasEgo = Boolean(o.hasEgoField);
    const egoSpd = Number.isFinite(Number(o.egoSpeed)) ? Number(o.egoSpeed) : 0.0;
    const hasMm = obs && obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mm = hasMm ? Number(obs.minimapDiff) : 99.0;
    const laneH = (obs && obs.lane && typeof obs.lane === "object") ? obs.lane : null;
    const swRiskH = laneH ? clamp(Number(laneH.onSidewalkRisk) || 0.0, 0.0, 1.0) : 0.0;
    let lx = lxRaw;
    let r2 = o.isCoasting === true
      ? 0.32
      : (inStage562TightBay
        ? ((hasMm && mm < 3.0) ? 0.32 : 0.28)
        : ((hasMm && mm < 3.0) ? 0.35 : 0.32));
    let l2 = 0.0;
    // Preserve Pit Stop 77 sidewalk-curb nudge when still at outer approach edge (`destDistNorm > 0.52 && onSidewalkRisk >= 0.35`):
    if (liveDistH > 0.52 && swRiskH >= 0.35 && hasMm && mm < 4.5) {
      const r9H = (obs && Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) ? obs.corridorRoad9 : null;
      const leftRH = r9H ? Math.max(Number(r9H[0]) || 0, Number(r9H[1]) || 0, Number(r9H[2]) || 0) : 0;
      const rightRH = r9H ? Math.max(Number(r9H[6]) || 0, Number(r9H[7]) || 0, Number(r9H[8]) || 0) : 0;
      const curbOffH = (laneH && Number(laneH.laneConf) >= 0.35 && Number.isFinite(Number(laneH.rightLaneX)) && Math.abs(Number(laneH.rightLaneX)) >= 0.08)
        ? (Number(laneH.rightLaneX) >= 0 ? 1.0 : -1.0)
        : (leftRH >= rightRH ? -1.0 : 1.0);
      lx = clamp(curbOffH * 0.32, -maxSteer, maxSteer);
      r2 = 0.36;
      l2 = 0.0;
    } else if (
      (hasMm && mm >= 10.5 && canBrakeForward(obs) && (!inStage562TightBay || !hasEgo || egoSpd >= 0.34)) ||
      (hasEgo && egoSpd >= 0.32 && canPreTurnBrake(obs))
    ) {
      r2 = 0.0;
      l2 = 0.30;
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

  // v162-pit189 (#1299 E189 c09 f=1570..2753): Standing outside a locked car on foot (`qteCls === 1` or `撬開`)
  // with `s1 !== "in_vehicle"` and `gps < 0.45` PROVES Jason is NOT seated inside the vehicle!
  function isOnFootDoorPromptVisible(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "in_vehicle") return false;
    if ((Number(obs.minimapGpsConf) || 0) >= 0.45) return false;
    if (Number(obs.qteCls) === 1) return true;
    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      const cmp = (Array.isArray(v) ? v.join(" ") : String(v)).replace(/\s+/g, "");
      if (cmp.indexOf("撬開") >= 0) return true;
    }
    return false;
  }

  // v206 (#1910/#1918 E252 c09..c18 19-min Slot-6 personal-car GPS spoof cure):
  // Jason's cyan personal-car icon in Slot-6 lot spoofs Swift `minimapGpsConf` (`0.35..0.67`, NEVER >= 0.70!)
  // & `route.active/destInMinimap` with ZERO top-compass Pay 'n' Spray distance banner (`ocrDist = 0 / 32,335`).
  // Treating weak personal-car-spoofed GPS (`gpsConf < 0.70` & no HUD banner) as `NO_GPS` triggers
  // `set_paynspray_waypoint` cleanly while preserving 100% of genuine Pay 'n' Spray routes (`10/10` GOLD sells)!
  function hasLivePayNSprayHudBanner(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (typeof parsePayNSprayDistanceMiles === "function") {
      const parsed = parsePayNSprayDistanceMiles(obs);
      if (typeof parsed === "number" && Number.isFinite(parsed)) return true;
      if (parsed && Number.isFinite(Number(parsed.miles))) return true;
    }
    const hudSt = globalThis.__FSM_HUD_DIST_STATE__;
    if (hudSt && typeof hudSt === "object" && Number.isFinite(Number(hudSt.miles)) && Number(hudSt.staleSec) <= 40.0) {
      return true;
    }
    if (Array.isArray(obs.v3LiveOCRSample)) {
      for (let i = 0; i < obs.v3LiveOCRSample.length; i++) {
        const s = String(obs.v3LiveOCRSample[i] || "");
        if (/給點顏色|噴漆店|pay\s*['’]?\s*n['’]?\s*spray/i.test(s)) return true;
      }
    }
    return false;
  }

  function isPersonalCarSpoofingGps(obs, opts) {
    if (!obs || typeof obs !== "object") return false;
    const o = opts && typeof opts === "object" ? opts : {};
    if (o.hasHudBanner === true || hasLivePayNSprayHudBanner(obs)) return false;
    const hasGpsConf = obs.minimapGpsConf !== undefined && obs.minimapGpsConf !== null && Number.isFinite(Number(obs.minimapGpsConf));
    const gpsConf = hasGpsConf ? Number(obs.minimapGpsConf) : 0.0;
    if (hasGpsConf && gpsConf >= 0.70) return false;
    const pInfo = readPersonalCarMinimap(obs);
    const directNearPersonalCar = Boolean(pInfo && pInfo.visible === true);
    const destLatch = (Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__) || 0) > 0;
    const gpsLatch = (Number(globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__) || 0) > 0;
    if (hasGpsConf) {
      return Boolean(directNearPersonalCar || destLatch || gpsLatch);
    }
    if (destLatch || gpsLatch) return true;
    const rt = obs.route && typeof obs.route === "object" ? obs.route : null;
    if (directNearPersonalCar && rt && rt.destInMinimap === true && Number.isFinite(Number(rt.destBearing))) {
      const rawDiff = Math.abs(clamp(Number(rt.destBearing), -1.0, 1.0) - pInfo.bearing);
      if (Math.min(rawDiff, 2.0 - rawDiff) < 0.45) return true;
    }
    return false;
  }

  globalThis.RULE_TOGGLE_DEFAULTS = RULE_TOGGLE_DEFAULTS;
  globalThis.isGlobalShadowMode = isGlobalShadowMode;
  globalThis.resolveToggles = resolveToggles;
  globalThis.hasAnyToggleEnabled = hasAnyToggleEnabled;
  globalThis.tagWithSampleMode = tagWithSampleMode;
  globalThis.cloneMlAct = cloneMlAct;

  // ===========================================================================
  // FSM v232 (#2824 + #2826 Vic 09:06 CST 4-Step HFSM State Contract)
  // Exact parity with `steal_sell_hfsm_detailed.html` & BEV V3.8m Cockpit Badge:
  //   Every state enforces the 4-step contract:
  //     1. detectNow  (ML -> GPU V3DynamicTruth)
  //     2. retreatTo  (legal rollback target if precondition/screen/path fails)
  //     3. emitAction (clean single-purpose state output)
  //     4. advanceTo  (legal forward transition when progress is detected)
  //   act.hfsm = { phase, code, label, retreatTo, advanceTo, transition }
  //   Pre-allocated frozen variants (29 x 4 = 116) -> ZERO heap allocs @ 60Hz!
  // ===========================================================================
  const HFSM_TRANSITION_TABLE = Object.freeze({
    // Phase 1: 找車 (SEARCH_CAR)
    "1a": Object.freeze({
      phase: 1, code: "1a", label: "喚回記憶車",
      detectNow: "physSeatedInCar==false && rememberedCarBehindValid",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "turn_180_to_remembered_car",
      advanceTo: "2a", allowedAdvanceTo: Object.freeze(["1c", "2a", "2b"]),
    }),
    "1b": Object.freeze({
      phase: 1, code: "1b", label: "環視掃描",
      detectNow: "physSeatedInCar==false && physCameraHorizonOk",
      retreatTo: "1d", allowedRetreatTo: Object.freeze(["1d"]),
      emitSummary: "horizontal_360_scan_no_jump",
      advanceTo: "1c", allowedAdvanceTo: Object.freeze(["1a", "1c", "2a", "2b", "2c", "3a"]),
    }),
    "1c": Object.freeze({
      phase: 1, code: "1c", label: "候選確認擇優",
      detectNow: "candidateSellable && reachableInBev && !blacklisted",
      retreatTo: "1d", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "score_and_lock_best_3d_car",
      advanceTo: "2a", allowedAdvanceTo: Object.freeze(["2a", "2b", "2c"]),
    }),
    "1d": Object.freeze({
      phase: 1, code: "1d", label: "沿路換區探索",
      detectNow: "physSeatedInCar==false && noCandidateInView",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b"]),
      emitSummary: "road_frontier_explore_preempt_on_car",
      advanceTo: "1c", allowedAdvanceTo: Object.freeze(["1a", "1c", "2a", "2b"]),
    }),
    // Phase 2: 貼近車門 (APPROACH_DOOR)
    "2a": Object.freeze({
      phase: 2, code: "2a", label: "視角對準目標車",
      detectNow: "lockedTargetValid && abs(cx-0.50)>0.22",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1a", "1b", "1d"]),
      emitSummary: "active_rstick_center_target_rx_le_035",
      advanceTo: "2b", allowedAdvanceTo: Object.freeze(["2b", "2c", "3a"]),
    }),
    "2b": Object.freeze({
      phase: 2, code: "2b", label: "邊走邊測距逼近",
      detectNow: "lockedTargetCentered && closingDist3dAndMmDiff",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1a", "1b", "1d", "2a"]),
      emitSummary: "approach_door_sidestep_pillar_detour",
      advanceTo: "2c", allowedAdvanceTo: Object.freeze(["2c", "3a"]),
    }),
    "2c": Object.freeze({
      phase: 2, code: "2c", label: "轉身貼門到位",
      detectNow: "dist3d<=2.2m || qteCls==1 || doorPromptOcr",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d", "2b"]),
      emitSummary: "face_driver_door_hold_dock",
      advanceTo: "3a", allowedAdvanceTo: Object.freeze(["3a", "3b", "3c"]),
    }),
    // Phase 3: 搶車／勾鎖上車 (BOARD_OR_LOCKPICK)
    "3a": Object.freeze({
      phase: 3, code: "3a", label: "按 △ 觸發上車",
      detectNow: "dockedAtDoor && !physSeatedInCar",
      retreatTo: "3f", allowedRetreatTo: Object.freeze(["3f", "1b"]),
      emitSummary: "press_triangle_dispatch_3b_3c_3e",
      advanceTo: "3b", allowedAdvanceTo: Object.freeze(["3b", "3c", "3d", "3e", "4a"]),
    }),
    "3b": Object.freeze({
      phase: 3, code: "3b", label: "搶車／進艙入座",
      detectNow: "boardingAnimationOrSeatedWait",
      retreatTo: "3f", allowedRetreatTo: Object.freeze(["3f", "1b"]),
      emitSummary: "wait_driver_seat_zero_blind_cam_spin",
      advanceTo: "4a", allowedAdvanceTo: Object.freeze(["3d", "3e", "4a", "4b", "5a"]),
    }),
    "3c": Object.freeze({
      phase: 3, code: "3c", label: "硬鎖勾車鎖 (R)",
      detectNow: "qteCls==1||2 || lockpickOcr && !runawayCamSpin",
      retreatTo: "3f", allowedRetreatTo: Object.freeze(["3f", "1b"]),
      emitSummary: "hard_lock_360_rstick_sweep_and_fill",
      advanceTo: "3b", allowedAdvanceTo: Object.freeze(["3b", "3d", "4a"]),
    }),
    "3d": Object.freeze({
      phase: 3, code: "3d", label: "艙內 (R) 點火",
      detectNow: "physSeatedInCar==true && physEngineActive==false",
      retreatTo: "3f", allowedRetreatTo: Object.freeze(["3f", "5d", "1b"]),
      emitSummary: "cabin_ignition_rstick_ring_sweep",
      advanceTo: "4a", allowedAdvanceTo: Object.freeze(["4a", "4b", "5a"]),
    }),
    "3e": Object.freeze({
      phase: 3, code: "3e", label: "搶車反抗 □ QTE",
      detectNow: "midStealGrappleOcr || inCombatAtDoor",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "3f"]),
      emitSummary: "k6_square_8_7hz_break_free",
      advanceTo: "4a", allowedAdvanceTo: Object.freeze(["3b", "4a", "5a"]),
    }),
    "3f": Object.freeze({
      phase: 3, code: "3f", label: "強制失敗清理回 1",
      detectNow: "stealOrLockpickFailed",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "cancel_circle_blacklist_30s_step_away_1_2s",
      advanceTo: "1b", allowedAdvanceTo: Object.freeze(["1b", "1d"]),
    }),
    // Phase 4: 開圖設點 (MAP_AND_WAYPOINT)
    "4a": Object.freeze({
      phase: 4, code: "4a", label: "上車先開離原車主",
      detectNow: "physSeatedInCar==true && postStealGetawayWindow",
      retreatTo: "3d", allowedRetreatTo: Object.freeze(["3d", "5d", "1b"]),
      emitSummary: "bold_steal_getaway_r2_042_065",
      advanceTo: "4b", allowedAdvanceTo: Object.freeze(["4b", "4c", "5a"]),
    }),
    "4b": Object.freeze({
      phase: 4, code: "4b", label: "開暫停選單進地圖",
      detectNow: "pauseMenuOpen && !saveLoadMenu",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "4e", "5a"]),
      emitSummary: "options_confirm_map_row0_press_cross",
      advanceTo: "4c", allowedAdvanceTo: Object.freeze(["4c", "4d"]),
    }),
    "4c": Object.freeze({
      phase: 4, code: "4c", label: "讀車卡驗可賣",
      detectNow: "s1==map && mapVehicleCardOcr",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "4e", "5d"]),
      emitSummary: "verify_iron_law_1_sellable_card",
      advanceTo: "4d", allowedAdvanceTo: Object.freeze(["4d", "4e"]),
    }),
    "4d": Object.freeze({
      phase: 4, code: "4d", label: "游標鎖噴漆店設點",
      detectNow: "s1==map && sellableVerified",
      retreatTo: "4b", allowedRetreatTo: Object.freeze(["4b", "4e", "1b"]),
      emitSummary: "select_nearest_paynspray_press_cross",
      advanceTo: "4e", allowedAdvanceTo: Object.freeze(["4e", "5a"]),
    }),
    "4e": Object.freeze({
      phase: 4, code: "4e", label: "關閉地圖回駕駛",
      detectNow: "waypointMarked || exitMapPending",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "4b"]),
      emitSummary: "close_map_verify_blue_gps_in_vehicle",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "5b", "5d", "6a"]),
    }),
    // Phase 5: 開車赴店 (DRIVE_BOLD) — 10 sub-states (`5a, 5b, 5c-0..5c-6, 5d`)
    "5a": Object.freeze({
      phase: 5, code: "5a", label: "馬路巡航（連續控制）",
      detectNow: "physSeatedInCar==true && physEngineActive && !physStuckPushing",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5b", "5c-0", "5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6", "5d", "4b", "1b"]),
      emitSummary: "continuous_steer_and_r2_034_068_never_zero",
      advanceTo: "6a", allowedAdvanceTo: Object.freeze(["6a", "6b"]),
    }),
    "5b": Object.freeze({
      phase: 5, code: "5b", label: "先上馬路",
      detectNow: "boldConsecStuckCount>=2 && !nearBay25m",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6", "5d", "1b"]),
      emitSummary: "zero_nav_steer_exit_lot_to_wide_road",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-0": Object.freeze({
      phase: 5, code: "5c-0", label: "脫困診斷中樞",
      detectNow: "physStuckPushing || chassisHang || vehicleFlipped",
      retreatTo: "5d", allowedRetreatTo: Object.freeze(["5b", "5d", "1b"]),
      emitSummary: "classify_stuck_archetype_and_dispatch_untried_5c",
      advanceTo: "5c-4", allowedAdvanceTo: Object.freeze(["5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6", "5a", "6a"]),
    }),
    "5c-1": Object.freeze({
      phase: 5, code: "5c-1", label: "擦牆滑離",
      detectNow: "sideWallScrapePin && frontClearM>=3.2",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5b", "5d", "1b"]),
      emitSummary: "prim_cut_steer_arc_peel_off_side_wall",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-2": Object.freeze({
      phase: 5, code: "5c-2", label: "車陣切道",
      detectNow: "trafficBoxInDominant",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5b", "5d", "1b"]),
      emitSummary: "prim_reverse_clear_then_cut_open_lane",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-3": Object.freeze({
      phase: 5, code: "5c-3", label: "內角脫鉤",
      detectNow: "insideApexCornerPin",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5b", "5d", "1b"]),
      emitSummary: "same_side_reverse_unhook_then_straight_push",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-4": Object.freeze({
      phase: 5, code: "5c-4", label: "三點調頭",
      detectNow: "headOnOrOutsideWallUndersteerPin",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5b", "5d", "1b"]),
      emitSummary: "committed_single_dir_escalating_rev_then_turnout",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-5": Object.freeze({
      phase: 5, code: "5c-5", label: "卡底盤猛搖",
      detectNow: "openSurroundingsHighCenterChassisTrap",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5b", "5d", "1b"]),
      emitSummary: "prim_rock_chassis_full_lock_fwd_rev",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a"]),
    }),
    "5c-6": Object.freeze({
      phase: 5, code: "5c-6", label: "翻車翻正/棄車",
      detectNow: "vehicleRolloverOrFlipped",
      retreatTo: "5d", allowedRetreatTo: Object.freeze(["5c-0", "5d", "1b"]),
      emitSummary: "prim_roll_flip_recover_or_triangle_bailout",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "1b"]),
    }),
    "5d": Object.freeze({
      phase: 5, code: "5d", label: "死引擎點火／棄車",
      detectNow: "physEngineActive==false && deadEngineSec>=4.5s",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "3f"]),
      emitSummary: "cabin_ignition_or_3x_fail_triangle_bailout",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["3d", "5a"]),
    }),
    // Phase 6: 噴漆賣車 (PAY_N_SPRAY_SELL)
    "6a": Object.freeze({
      phase: 6, code: "6a", label: "對準店門連滾進庫",
      detectNow: "destInMinimap && distM<=20m && physSeatedInCar",
      retreatTo: "5c-0", allowedRetreatTo: Object.freeze(["5c-0", "5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6", "5a", "5d", "1b"]),
      emitSummary: "final_garage_homing_sign_locked_roll_in",
      advanceTo: "6b", allowedAdvanceTo: Object.freeze(["6b", "6c"]),
    }),
    "6b": Object.freeze({
      phase: 6, code: "6b", label: "噴漆店選單出售",
      detectNow: "payNSprayShopMenuOcrVisible",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "5a", "6a"]),
      emitSummary: "dpad_down_3_cross_sell_cross_confirm",
      advanceTo: "6c", allowedAdvanceTo: Object.freeze(["6c"]),
    }),
    "6c": Object.freeze({
      phase: 6, code: "6c", label: "成交結算回 1",
      detectNow: "saleConfirmedCashReceived",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b"]),
      emitSummary: "clear_car_memory_and_blacklist_start_round_2",
      advanceTo: "1b", allowedAdvanceTo: Object.freeze(["1b", "1a", "1d"]),
    }),
    // Phase 0: 全域高優先中斷 (GLOBAL_INTERRUPT)
    "INT-1": Object.freeze({
      phase: 0, code: "INT-1", label: "落水逃生",
      detectNow: "physInWater==true && !strictDryConcreteVeto",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "bail_flooded_car_swim_to_shore",
      advanceTo: "1b", allowedAdvanceTo: Object.freeze(["1b", "1d", "5a"]),
    }),
    "INT-2": Object.freeze({
      phase: 0, code: "INT-2", label: "警追／投降即逃",
      detectNow: "isWanted || policeSiren || surrenderOcr",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "full_corridor_escape_or_sprint_break_los",
      advanceTo: "5a", allowedAdvanceTo: Object.freeze(["5a", "6a", "1b"]),
    }),
    "INT-3": Object.freeze({
      phase: 0, code: "INT-3", label: "扭打 □ 掙脫",
      detectNow: "inCombat || grappleSquareOcr",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "k6_square_8_7hz_then_sprint_away",
      advanceTo: "1b", allowedAdvanceTo: Object.freeze(["1b", "4a", "5a"]),
    }),
    "INT-4": Object.freeze({
      phase: 0, code: "INT-4", label: "硬底線防卡自癒",
      detectNow: "hardDeadlockOrStaticGuardEnforced",
      retreatTo: "1b", allowedRetreatTo: Object.freeze(["1b", "1d"]),
      emitSummary: "mouse_maze_escape_and_cpu_safety_floor",
      advanceTo: "1b", allowedAdvanceTo: Object.freeze(["1b", "1d", "5a"]),
    }),
  });

  const HFSM_ORDER = Object.freeze({
    "1a": 11, "1b": 12, "1c": 13, "1d": 14,
    "2a": 21, "2b": 22, "2c": 23,
    "3a": 31, "3b": 32, "3c": 33, "3d": 34, "3e": 35, "3f": 36,
    "4a": 41, "4b": 42, "4c": 43, "4d": 44, "4e": 45,
    "5a": 51, "5b": 52, "5c-0": 53, "5c-1": 54, "5c-2": 55, "5c-3": 56, "5c-4": 57, "5c-5": 58, "5c-6": 59, "5d": 60,
    "6a": 61, "6b": 62, "6c": 63,
    "INT-1": 0, "INT-2": 0, "INT-3": 0, "INT-4": 0,
  });

  function normalizeHfsmCode(code) {
    if (code === "5c") return "5c-0";
    return code;
  }

  const EMPTY_STR_ARR = Object.freeze([]);
  const HFSM_NODE_VARIANTS = {};
  const HFSM_NODES_MUT = {};
  for (const code of Object.keys(HFSM_TRANSITION_TABLE)) {
    const spec = HFSM_TRANSITION_TABLE[code];
    const baseStack = Object.freeze([spec.code]);
    const variants = Object.freeze({
      stay: Object.freeze({
        phase: spec.phase, code: spec.code, label: spec.label,
        retreatTo: spec.retreatTo, advanceTo: spec.advanceTo, transition: "stay",
        reason: spec.emitSummary, callStack: baseStack, returnTo: null, depth: 1,
        triedPlaybooks: EMPTY_STR_ARR, loopAlert: null,
      }),
      advance: Object.freeze({
        phase: spec.phase, code: spec.code, label: spec.label,
        retreatTo: spec.retreatTo, advanceTo: spec.advanceTo, transition: "advance",
        reason: spec.emitSummary, callStack: baseStack, returnTo: null, depth: 1,
        triedPlaybooks: EMPTY_STR_ARR, loopAlert: null,
      }),
      retreat: Object.freeze({
        phase: spec.phase, code: spec.code, label: spec.label,
        retreatTo: spec.retreatTo, advanceTo: spec.advanceTo, transition: "retreat",
        reason: spec.emitSummary, callStack: baseStack, returnTo: null, depth: 1,
        triedPlaybooks: EMPTY_STR_ARR, loopAlert: null,
      }),
      interrupt: Object.freeze({
        phase: spec.phase, code: spec.code, label: spec.label,
        retreatTo: spec.retreatTo, advanceTo: spec.advanceTo, transition: "interrupt",
        reason: spec.emitSummary, callStack: baseStack, returnTo: null, depth: 1,
        triedPlaybooks: EMPTY_STR_ARR, loopAlert: null,
      }),
    });
    HFSM_NODE_VARIANTS[code] = variants;
    HFSM_NODES_MUT[code] = spec.phase === 0 ? variants.interrupt : variants.stay;
  }
  const HFSM_NODES = Object.freeze(HFSM_NODES_MUT);
  Object.freeze(HFSM_NODE_VARIANTS);

  function getHfsmNode(code) {
    const nc = normalizeHfsmCode(code);
    return HFSM_NODES[nc] || null;
  }

  function getHfsmVariant(code, transition) {
    const nc = normalizeHfsmCode(code);
    const v = HFSM_NODE_VARIANTS[nc];
    if (!v) return null;
    if (transition === "advance" || transition === "retreat" || transition === "interrupt" || transition === "stay") {
      return v[transition];
    }
    return HFSM_NODES[nc];
  }

  function classifyHfsmTransition(prevCode, nextCode) {
    const pC = normalizeHfsmCode(prevCode);
    const nC = normalizeHfsmCode(nextCode);
    const nextSpec = HFSM_TRANSITION_TABLE[nC];
    if (!nextSpec) return "stay";
    if (nextSpec.phase === 0) return "interrupt";
    if (!pC || pC === nC) return "stay";
    const prevSpec = HFSM_TRANSITION_TABLE[pC];
    if (!prevSpec) return "stay";
    // Stage 3f is exclusively a cleanup rollback state back to Stage 1
    if (pC === "3f") return "retreat";
    if (prevSpec.advanceTo === nC || prevSpec.allowedAdvanceTo.indexOf(nC) >= 0) return "advance";
    if (prevSpec.retreatTo === nC || prevSpec.allowedRetreatTo.indexOf(nC) >= 0) return "retreat";
    const prevOrd = HFSM_ORDER[pC] || 0;
    const nextOrd = HFSM_ORDER[nC] || 0;
    return nextOrd >= prevOrd ? "advance" : "retreat";
  }

  /**
   * Canonical 4-step HFSM state contract evaluator (Vic 09:06 CST):
   *   1. detectNow  (isStillInState)
   *   2. retreatTo  (retreatTriggered || !isStillInState -> legal retreat target)
   *   3. emitAction (shouldEmit: true when staying cleanly in state)
   *   4. advanceTo  (advanceTriggered -> legal advance target)
   */
  function evaluateHfsmStep(code, checks) {
    const nc = normalizeHfsmCode(code);
    const spec = HFSM_TRANSITION_TABLE[nc];
    if (!spec) return null;
    const c = checks && typeof checks === "object" ? checks : {};
    if (c.interruptCode && HFSM_TRANSITION_TABLE[normalizeHfsmCode(c.interruptCode)]) {
      const ic = normalizeHfsmCode(c.interruptCode);
      return {
        state: nc,
        transition: "interrupt",
        nextCode: ic,
        shouldEmit: false,
        node: getHfsmVariant(ic, "interrupt"),
      };
    }
    const stillValid = c.detectNow !== false;
    const wantRetreat = Boolean(c.retreatTriggered) || !stillValid;
    if (wantRetreat) {
      const rtC = normalizeHfsmCode(c.retreatTarget);
      const target = (rtC && HFSM_TRANSITION_TABLE[rtC]) ? rtC : spec.retreatTo;
      return {
        state: nc,
        transition: "retreat",
        nextCode: target,
        shouldEmit: false,
        node: getHfsmVariant(target, "retreat"),
      };
    }
    if (c.advanceTriggered) {
      const atC = normalizeHfsmCode(c.advanceTarget);
      const target = (atC && HFSM_TRANSITION_TABLE[atC]) ? atC : spec.advanceTo;
      return {
        state: nc,
        transition: "advance",
        nextCode: target,
        shouldEmit: false,
        node: getHfsmVariant(target, "advance"),
      };
    }
    const stayTr = spec.phase === 0 ? "interrupt" : "stay";
    return {
      state: nc,
      transition: stayTr,
      nextCode: nc,
      shouldEmit: true,
      node: getHfsmVariant(nc, stayTr),
    };
  }

  // ===========================================================================
  // FSM v232b (#2845/#2846): Deep Hierarchical HFSM Runtime:
  //   - 64-entry edge history ring (`__FSM_HFSM_HISTORY__`)
  //   - Call-Stack (`callStack`, `returnTo`, `depth`) with Push/Pop
  //   - Tried-Playbooks (`__FSM_HFSM_TRIED_PLAYBOOKS__`) for `5c-0` escalation
  //   - Live 2-cycle (`A↔B`) & 3-cycle (`A→B→C→A`) Loop Detector (`__FSM_HFSM_LOOP_ALERT__`)
  //   - O(1) Hotspot Profiler (`__FSM_HFSM_HOTSPOTS__`, zero per-tick GC bloat!)
  // ===========================================================================
  const HFSM_HISTORY_MAX = 64;
  let hfsmStepSeq = 0;
  let hfsmSimClockSec = 0.0;
  let hfsmCumProgressM = 0.0;
  let hfsmCallStack = Object.freeze(["1b"]);
  let hfsmReturnTo = null;
  let hfsmTriedPlaybooks = EMPTY_STR_ARR;
  let hfsmLoopAlert = null;
  let hfsmLoopAlertSetProgressM = 0.0;
  let hfsmLoopAlertSetTimeSec = 0.0;
  const hfsmLoopEdges = []; // bounded 32-entry ring of { from, to, tSec, progM }
  let hfsmCachedNode = HFSM_NODES["1b"];
  let hfsmCachedDirty = false;
  let hfsmSteadyTicksSinceHotspot = 0;
  let hfsmLastRecordedTickAct = null;

  // O(1) pre-allocated hotspot accumulators (ZERO per-tick allocation!)
  const hfsmTicksByCode = Object.create(null);
  const hfsmHitsByCode = Object.create(null);
  const hfsmRetreatsByCode = Object.create(null);
  let hfsmEdgeCounts = Object.create(null);
  let hfsmHotspotTotalTicks = 0;
  for (const code of Object.keys(HFSM_TRANSITION_TABLE)) {
    hfsmTicksByCode[code] = 0;
    hfsmHitsByCode[code] = 0;
    hfsmRetreatsByCode[code] = 0;
  }

  function ensureHfsmHistoryGlobals() {
    if (!Array.isArray(globalThis.__FSM_HFSM_HISTORY__)) {
      globalThis.__FSM_HFSM_HISTORY__ = [];
    }
    if (!Array.isArray(globalThis.__FSM_HFSM_COMPLETED_CODES__)) {
      globalThis.__FSM_HFSM_COMPLETED_CODES__ = [];
    }
    globalThis.__FSM_HFSM_COMPLETED__ = globalThis.__FSM_HFSM_COMPLETED_CODES__;
    if (!Number.isInteger(globalThis.__FSM_HFSM_COMPLETED_PHASES__)) {
      globalThis.__FSM_HFSM_COMPLETED_PHASES__ = 0;
    }
    globalThis.__FSM_HFSM_CALL_STACK__ = hfsmCallStack;
    globalThis.__FSM_HFSM_TRIED_PLAYBOOKS__ = hfsmTriedPlaybooks;
    globalThis.__FSM_HFSM_LOOP_ALERT__ = hfsmLoopAlert;
  }

  function rebuildHotspotsSnapshot() {
    const tot = hfsmHotspotTotalTicks;
    const statesArr = [];
    const allCodes = Object.keys(HFSM_TRANSITION_TABLE);
    for (let i = 0; i < allCodes.length; i++) {
      const c = allCodes[i];
      const tk = hfsmTicksByCode[c] || 0;
      const ht = hfsmHitsByCode[c] || 0;
      const rt = hfsmRetreatsByCode[c] || 0;
      if (tk === 0 && ht === 0) continue;
      statesArr.push({
        code: c,
        label: HFSM_TRANSITION_TABLE[c].label,
        pct: tot > 0 ? Number(((tk * 100.0) / tot).toFixed(1)) : 0.0,
        hits: ht,
        retreats: rt,
      });
    }
    statesArr.sort((a, b) => (b.pct - a.pct) || (b.hits - a.hits));
    const topStates = statesArr.slice(0, 8);

    const edgesArr = [];
    const eKeys = Object.keys(hfsmEdgeCounts);
    for (let i = 0; i < eKeys.length; i++) {
      const k = eKeys[i];
      const cnt = hfsmEdgeCounts[k] || 0;
      if (cnt <= 0) continue;
      const sep = k.indexOf("->");
      if (sep <= 0) continue;
      const from = k.slice(0, sep);
      const to = k.slice(sep + 2);
      const revCnt = hfsmEdgeCounts[to + "->" + from] || 0;
      const isLoop = Boolean(
        (cnt >= 3 && revCnt >= 2) ||
        (hfsmLoopAlert && hfsmLoopAlert.active && hfsmLoopAlert.pattern.indexOf(from) >= 0 && hfsmLoopAlert.pattern.indexOf(to) >= 0)
      );
      edgesArr.push({ from: from, to: to, count: cnt, isLoop: isLoop });
    }
    edgesArr.sort((a, b) => (b.count - a.count));
    const topEdges = edgesArr.slice(0, 10);

    const snap = {
      totalTicks: tot,
      topStates: topStates,
      topEdges: topEdges,
    };
    globalThis.__FSM_HFSM_HOTSPOTS__ = snap;
    return snap;
  }

  function buildEnrichedHfsmNode(baseNode) {
    if (!baseNode) return null;
    if (
      !hfsmCachedDirty &&
      hfsmCachedNode &&
      hfsmCachedNode.code === baseNode.code &&
      hfsmCachedNode.transition === baseNode.transition &&
      hfsmCachedNode.callStack === hfsmCallStack &&
      hfsmCachedNode.returnTo === hfsmReturnTo &&
      hfsmCachedNode.triedPlaybooks === hfsmTriedPlaybooks &&
      hfsmCachedNode.loopAlert === hfsmLoopAlert
    ) {
      return hfsmCachedNode;
    }
    // Fast-path: default flat stack with empty triedPlaybooks & no loopAlert -> return pre-allocated frozen variant!
    if (
      hfsmCallStack.length === 1 &&
      hfsmCallStack[0] === baseNode.code &&
      hfsmReturnTo === null &&
      hfsmTriedPlaybooks.length === 0 &&
      hfsmLoopAlert === null
    ) {
      hfsmCachedNode = baseNode;
      hfsmCachedDirty = false;
      return baseNode;
    }
    const enriched = Object.freeze({
      phase: baseNode.phase,
      code: baseNode.code,
      label: baseNode.label,
      retreatTo: baseNode.retreatTo,
      advanceTo: baseNode.advanceTo,
      transition: baseNode.transition,
      reason: baseNode.reason,
      callStack: hfsmCallStack,
      returnTo: hfsmReturnTo,
      depth: hfsmCallStack.length,
      triedPlaybooks: hfsmTriedPlaybooks,
      loopAlert: hfsmLoopAlert,
    });
    hfsmCachedNode = enriched;
    hfsmCachedDirty = false;
    return enriched;
  }

  function updateCallStackOnEdge(prevCode, nextCode) {
    const pC = normalizeHfsmCode(prevCode);
    const nC = normalizeHfsmCode(nextCode);
    if (!nC || pC === nC) return;
    const nextSpec = HFSM_TRANSITION_TABLE[nC];
    if (!nextSpec) return;

    // Interrupt push: preserve non-interrupt caller on stack!
    if (nextSpec.phase === 0) {
      const caller = (pC && HFSM_TRANSITION_TABLE[pC] && HFSM_TRANSITION_TABLE[pC].phase > 0)
        ? pC
        : (hfsmCallStack.length > 0 && HFSM_TRANSITION_TABLE[hfsmCallStack[0]] && HFSM_TRANSITION_TABLE[hfsmCallStack[0]].phase > 0 ? hfsmCallStack[0] : "1b");
      hfsmCallStack = Object.freeze([caller, nC]);
      hfsmReturnTo = caller;
      hfsmCachedDirty = true;
      return;
    }

    // 5c-0 Diagnostic Router push/pop
    if (nC === "5c-0") {
      if (pC && pC.indexOf("5c-") === 0 && pC !== "5c-0" && hfsmCallStack.length >= 2) {
        // Pop failed playbook 5c-k back to [caller, "5c-0"]!
        const rootCaller = hfsmCallStack[0] || "5a";
        hfsmCallStack = Object.freeze([rootCaller, "5c-0"]);
        hfsmReturnTo = rootCaller;
      } else {
        const caller5c = (pC === "5a" || pC === "5b" || pC === "6a") ? pC : "5a";
        hfsmCallStack = Object.freeze([caller5c, "5c-0"]);
        hfsmReturnTo = caller5c;
      }
      hfsmCachedDirty = true;
      return;
    }

    // 5c-1..5c-6 Playbook push under 5c-0
    if (nC.indexOf("5c-") === 0) {
      const rootCaller = (hfsmCallStack.length >= 1 && (hfsmCallStack[0] === "5a" || hfsmCallStack[0] === "5b" || hfsmCallStack[0] === "6a"))
        ? hfsmCallStack[0]
        : ((pC === "5a" || pC === "5b" || pC === "6a") ? pC : "5a");
      hfsmCallStack = Object.freeze([rootCaller, "5c-0", nC]);
      hfsmReturnTo = rootCaller;
      hfsmCachedDirty = true;
      return;
    }

    // 3e Mid-steal grapple QTE branch push
    if (nC === "3e") {
      const caller3e = (pC === "3a" || pC === "3b" || pC === "3c") ? pC : "3a";
      hfsmCallStack = Object.freeze([caller3e, "3e"]);
      hfsmReturnTo = "4a";
      hfsmCachedDirty = true;
      return;
    }

    // Normal top-level state (including clean pop back to 5a / 6a / 4a / 1b!)
    hfsmCallStack = Object.freeze([nC]);
    hfsmReturnTo = null;
    hfsmCachedDirty = true;
  }

  function pushHfsmCall(code, returnToCode) {
    const nc = normalizeHfsmCode(code);
    if (!HFSM_TRANSITION_TABLE[nc]) return hfsmCallStack;
    const arr = hfsmCallStack.slice();
    if (arr[arr.length - 1] !== nc) arr.push(nc);
    while (arr.length > 5) arr.shift();
    hfsmCallStack = Object.freeze(arr);
    const rtNorm = normalizeHfsmCode(returnToCode);
    hfsmReturnTo = (rtNorm && HFSM_TRANSITION_TABLE[rtNorm])
      ? rtNorm
      : (arr.length >= 2 ? arr[arr.length - 2] : null);
    hfsmCachedDirty = true;
    globalThis.__FSM_HFSM_CALL_STACK__ = hfsmCallStack;
    return hfsmCallStack;
  }

  function popHfsmCall(reasonHint) {
    if (hfsmCallStack.length <= 1) return hfsmCallStack[0] || "1b";
    const arr = hfsmCallStack.slice(0, hfsmCallStack.length - 1);
    const top = arr[arr.length - 1];
    hfsmCallStack = Object.freeze(arr);
    hfsmReturnTo = arr.length >= 2 ? arr[arr.length - 2] : null;
    hfsmCachedDirty = true;
    globalThis.__FSM_HFSM_CALL_STACK__ = hfsmCallStack;
    if (top && HFSM_TRANSITION_TABLE[top]) {
      setHfsmState(top, reasonHint || "call_stack_pop");
    }
    return top;
  }

  function setHfsmTriedPlaybooks(list) {
    const arr = Array.isArray(list) ? list.filter((x) => typeof x === "string" && x.length > 0) : [];
    hfsmTriedPlaybooks = arr.length > 0 ? Object.freeze(arr.slice()) : EMPTY_STR_ARR;
    hfsmCachedDirty = true;
    globalThis.__FSM_HFSM_TRIED_PLAYBOOKS__ = hfsmTriedPlaybooks;
    return hfsmTriedPlaybooks;
  }

  function clearHfsmLoopAlert() {
    if (hfsmLoopAlert !== null) {
      hfsmLoopAlert = null;
      hfsmCachedDirty = true;
      globalThis.__FSM_HFSM_LOOP_ALERT__ = null;
    }
    hfsmLoopEdges.length = 0;
  }

  function recordHfsmProgress(dtSec, dispM) {
    const dtV = (Number.isFinite(Number(dtSec)) && Number(dtSec) > 0 && Number(dtSec) <= 1.0) ? Number(dtSec) : (1 / 60);
    const dM = (Number.isFinite(Number(dispM)) && Number(dispM) > 0) ? Number(dispM) : 0.0;
    hfsmSimClockSec += dtV;
    hfsmCumProgressM += dM;
    if (hfsmLoopAlert && hfsmLoopAlert.active) {
      if ((hfsmCumProgressM - hfsmLoopAlertSetProgressM) >= 2.0 || (hfsmSimClockSec - hfsmLoopAlertSetTimeSec) > 15.0) {
        hfsmLoopAlert = null;
        hfsmCachedDirty = true;
        globalThis.__FSM_HFSM_LOOP_ALERT__ = null;
      }
    }
  }

  function detectHfsmLoopOnEdge(fromCode, toCode) {
    hfsmLoopEdges.push({ from: fromCode, to: toCode, tSec: hfsmSimClockSec, progM: hfsmCumProgressM });
    while (hfsmLoopEdges.length > 32) hfsmLoopEdges.shift();
    const n = hfsmLoopEdges.length;

    // 1) 2-cycle (`A↔B`): >= 3 round-trips (6 alternating edges) within 15s & < 2.0m net progress
    if (n >= 6) {
      const a = hfsmLoopEdges[n - 1].from;
      const b = hfsmLoopEdges[n - 1].to;
      if (a !== b) {
        let altLen = 0;
        for (let i = n - 1; i >= 0; i--) {
          const e = hfsmLoopEdges[i];
          const expectFrom = ((n - 1 - i) % 2 === 0) ? a : b;
          const expectTo = ((n - 1 - i) % 2 === 0) ? b : a;
          if (e.from === expectFrom && e.to === expectTo) altLen++;
          else break;
        }
        if (altLen >= 6) {
          const startEdge = hfsmLoopEdges[n - altLen];
          const spanSec = Math.max(0.0, hfsmSimClockSec - startEdge.tSec);
          const netProgM = Math.max(0.0, hfsmCumProgressM - startEdge.progM);
          if (spanSec <= 15.0 && netProgM < 2.0) {
            const pA = a < b ? a : b;
            const pB = a < b ? b : a;
            hfsmLoopAlert = Object.freeze({
              active: true,
              pattern: pA + "↔" + pB,
              count: Math.floor(altLen / 2),
              windowSec: Number(spanSec.toFixed(2)),
            });
            hfsmLoopAlertSetProgressM = hfsmCumProgressM;
            hfsmLoopAlertSetTimeSec = hfsmSimClockSec;
            hfsmCachedDirty = true;
            globalThis.__FSM_HFSM_LOOP_ALERT__ = hfsmLoopAlert;
            return hfsmLoopAlert;
          }
        }
      }
    }

    // 2) 3-cycle (`A→B→C→A`): >= 3 full cycles (9 edges) within 15s & < 2.0m net progress
    if (n >= 9) {
      const c2 = hfsmLoopEdges[n - 1];
      const c1 = hfsmLoopEdges[n - 2];
      const c0 = hfsmLoopEdges[n - 3];
      if (c0.to === c1.from && c1.to === c2.from && c2.to === c0.from && c0.from !== c1.from && c1.from !== c2.from && c2.from !== c0.from) {
        const pat = [c0.from, c1.from, c2.from];
        let cycEdges = 0;
        for (let i = n - 1; i >= 0; i--) {
          const slot = (2 - ((n - 1 - i) % 3));
          const ef = pat[slot];
          const et = pat[(slot + 1) % 3];
          if (hfsmLoopEdges[i].from === ef && hfsmLoopEdges[i].to === et) cycEdges++;
          else break;
        }
        if (cycEdges >= 9) {
          const startEdge3 = hfsmLoopEdges[n - cycEdges];
          const spanSec3 = Math.max(0.0, hfsmSimClockSec - startEdge3.tSec);
          const netProgM3 = Math.max(0.0, hfsmCumProgressM - startEdge3.progM);
          if (spanSec3 <= 15.0 && netProgM3 < 2.0) {
            hfsmLoopAlert = Object.freeze({
              active: true,
              pattern: pat[0] + "→" + pat[1] + "→" + pat[2] + "→" + pat[0],
              count: Math.floor(cycEdges / 3),
              windowSec: Number(spanSec3.toFixed(2)),
            });
            hfsmLoopAlertSetProgressM = hfsmCumProgressM;
            hfsmLoopAlertSetTimeSec = hfsmSimClockSec;
            hfsmCachedDirty = true;
            globalThis.__FSM_HFSM_LOOP_ALERT__ = hfsmLoopAlert;
            return hfsmLoopAlert;
          }
        }
      }
    }
    return hfsmLoopAlert;
  }

  function resetHfsmCycleHistory(clearLog) {
    const freshDone = [];
    globalThis.__FSM_HFSM_COMPLETED_CODES__ = freshDone;
    globalThis.__FSM_HFSM_COMPLETED__ = freshDone;
    globalThis.__FSM_HFSM_COMPLETED_PHASES__ = 0;
    hfsmTriedPlaybooks = EMPTY_STR_ARR;
    hfsmLoopAlert = null;
    hfsmLoopEdges.length = 0;
    hfsmCachedDirty = true;
    globalThis.__FSM_HFSM_TRIED_PLAYBOOKS__ = hfsmTriedPlaybooks;
    globalThis.__FSM_HFSM_LOOP_ALERT__ = null;
    if (clearLog) {
      globalThis.__FSM_HFSM_HISTORY__ = [];
      hfsmStepSeq = 0;
      hfsmSimClockSec = 0.0;
      hfsmCumProgressM = 0.0;
      hfsmCallStack = Object.freeze(["1b"]);
      hfsmReturnTo = null;
      globalThis.__FSM_HFSM_CALL_STACK__ = hfsmCallStack;
      hfsmHotspotTotalTicks = 0;
      hfsmSteadyTicksSinceHotspot = 0;
      hfsmLastRecordedTickAct = null;
      hfsmEdgeCounts = Object.create(null);
      for (const code of Object.keys(HFSM_TRANSITION_TABLE)) {
        hfsmTicksByCode[code] = 0;
        hfsmHitsByCode[code] = 0;
        hfsmRetreatsByCode[code] = 0;
      }
      rebuildHotspotsSnapshot();
    }
  }

  // Edge-triggered ONLY when `nextCode !== prevCode` (ZERO per-tick allocation on steady-state ticks!)
  function recordHfsmTransitionEdge(prevCode, nextNode, rawReason, stepHint) {
    if (!nextNode || typeof nextNode.code !== "string") return;
    ensureHfsmHistoryGlobals();
    const pC = normalizeHfsmCode(prevCode);
    const nC = normalizeHfsmCode(nextNode.code);
    if (!pC || pC === nC) return;
    const tr = nextNode.transition || classifyHfsmTransition(pC, nC);
    const stepNum = (Number.isFinite(Number(stepHint)) && Number(stepHint) > 0)
      ? Math.floor(Number(stepHint))
      : (++hfsmStepSeq);
    if (stepNum > hfsmStepSeq) hfsmStepSeq = stepNum;

    // Update O(1) hotspot edge & hit/retreat counters
    hfsmHitsByCode[nC] = (hfsmHitsByCode[nC] || 0) + 1;
    if (tr === "retreat") {
      hfsmRetreatsByCode[pC] = (hfsmRetreatsByCode[pC] || 0) + 1;
    }
    const edgeKey = pC + "->" + nC;
    hfsmEdgeCounts[edgeKey] = (hfsmEdgeCounts[edgeKey] || 0) + 1;

    // Update hierarchical callStack & live loop detector
    updateCallStackOnEdge(pC, nC);
    detectHfsmLoopOnEdge(pC, nC);

    // Reset per-cycle completed codes/phases when a completed sale (`6c`) starts the next round in Stage 1 (`1a..1d`)
    if (pC === "6c" && nextNode.phase === 1) {
      const freshCycleDone = [];
      globalThis.__FSM_HFSM_COMPLETED_CODES__ = freshCycleDone;
      globalThis.__FSM_HFSM_COMPLETED__ = freshCycleDone;
      globalThis.__FSM_HFSM_COMPLETED_PHASES__ = 0;
    } else if (tr === "advance") {
      const prevSpec = HFSM_TRANSITION_TABLE[pC];
      if (prevSpec && prevSpec.phase >= 1) {
        const cc = globalThis.__FSM_HFSM_COMPLETED_CODES__;
        if (cc.indexOf(pC) < 0) cc.push(pC);
        if (nextNode.phase > prevSpec.phase) {
          globalThis.__FSM_HFSM_COMPLETED_PHASES__ = (Number(globalThis.__FSM_HFSM_COMPLETED_PHASES__) || 0) | (1 << prevSpec.phase);
        }
      }
    }
    if (nC === "6c") {
      const cc6 = globalThis.__FSM_HFSM_COMPLETED_CODES__;
      if (cc6.indexOf("6c") < 0) cc6.push("6c");
      globalThis.__FSM_HFSM_COMPLETED_PHASES__ = (Number(globalThis.__FSM_HFSM_COMPLETED_PHASES__) || 0) | (1 << 6);
    }

    const hist = globalThis.__FSM_HFSM_HISTORY__;
    hist.push({
      from: pC,
      to: nC,
      transition: tr,
      reason: (rawReason && String(rawReason).length > 0) ? String(rawReason) : (nextNode.reason || nC),
      step: stepNum,
    });
    while (hist.length > HFSM_HISTORY_MAX) hist.shift();
    rebuildHotspotsSnapshot();
  }

  function recordHfsmTickO1(code, obs) {
    const nc = normalizeHfsmCode(code);
    if (!nc || !HFSM_TRANSITION_TABLE[nc]) return;
    hfsmHotspotTotalTicks++;
    hfsmTicksByCode[nc] = (hfsmTicksByCode[nc] || 0) + 1;
    if (hfsmHitsByCode[nc] === 0) hfsmHitsByCode[nc] = 1;
    const dtObs = (obs && Number.isFinite(Number(obs.dt)) && Number(obs.dt) > 0 && Number(obs.dt) <= 0.5) ? Number(obs.dt) : (1 / 60);
    let dispStepM = 0.0;
    if (obs && obs.dynamicTruth && typeof obs.dynamicTruth === "object" && obs.dynamicTruth.physMoving === true && Number.isFinite(Number(obs.dynamicTruth.physSpeedMps))) {
      dispStepM = Math.max(0.0, Number(obs.dynamicTruth.physSpeedMps)) * dtObs;
    } else if (obs && Number.isFinite(Number(obs.minimapDiff)) && Number(obs.minimapDiff) >= 1.5) {
      dispStepM = Math.min(0.6, Number(obs.minimapDiff) * 0.04);
    }
    recordHfsmProgress(dtObs, dispStepM);
    hfsmSteadyTicksSinceHotspot++;
    if (hfsmSteadyTicksSinceHotspot >= 30) {
      hfsmSteadyTicksSinceHotspot = 0;
      rebuildHotspotsSnapshot();
    }
  }

  function setHfsmState(code, reasonHint, stepHint, dtHint, dispHint) {
    const nc = normalizeHfsmCode(code);
    if (dtHint !== undefined || dispHint !== undefined) {
      recordHfsmProgress(dtHint, dispHint);
    }
    const prevCode = (globalThis.__FSM_HFSM_STATE__ && globalThis.__FSM_HFSM_STATE__.code) || null;
    const tr = classifyHfsmTransition(prevCode, nc);
    const baseNode = getHfsmVariant(nc, tr);
    if (baseNode) {
      recordHfsmTransitionEdge(prevCode, baseNode, reasonHint, stepHint);
      const enriched = buildEnrichedHfsmNode(baseNode);
      globalThis.__FSM_HFSM_STATE__ = enriched;
      return enriched;
    }
    return null;
  }

  function stampHfsm(act, code, reasonHint, stepHint) {
    const nc = normalizeHfsmCode(code);
    const prevCode = (globalThis.__FSM_HFSM_STATE__ && globalThis.__FSM_HFSM_STATE__.code) || null;
    const tr = classifyHfsmTransition(prevCode, nc);
    const baseNode = getHfsmVariant(nc, tr);
    if (baseNode) {
      const rsn = reasonHint || (act && act.tag ? String(act.tag) : "");
      recordHfsmTransitionEdge(prevCode, baseNode, rsn, stepHint);
      const enriched = buildEnrichedHfsmNode(baseNode);
      if (act && typeof act === "object") act.hfsm = enriched;
      globalThis.__FSM_HFSM_STATE__ = enriched;
    }
    return act;
  }

  function resolveHfsmForAction(act, skillName, obs) {
    if (act && act.hfsm && typeof act.hfsm === "object" && typeof act.hfsm.code === "string") {
      const normActCode = normalizeHfsmCode(act.hfsm.code);
      return HFSM_NODES[normActCode] || act.hfsm;
    }
    const rawTag = (act && act.tag) ? String(act.tag) : "";
    const t = rawTag.replace(/^(pos|neg):/, "").toLowerCase();
    const st = (act && act.stage) ? String(act.stage) : "";
    const sk = skillName ? String(skillName) : "";
    const s1 = (obs && (obs.s1 || obs.s1State)) ? String(obs.s1 || obs.s1State) : "";

    // 0) Global Photo-Mode Auto-Escape Guard (FSM v234i): ALWAYS maps to 4e even when intercepting INT-1..INT-4 / 6b skills!
    if (t.indexOf("photo_mode_escape") >= 0) return HFSM_NODES["4e"];

    // 1) Global interrupts (Phase 0)
    if (
      t.indexOf("swim_to_shore") >= 0 ||
      t.indexOf("post_swim_inland") >= 0 ||
      t.indexOf("flooded_car_bailout") >= 0 ||
      t.indexOf("sinking_car_bailout") >= 0 ||
      t.indexOf("foliage_false_water") >= 0 ||
      sk === "swim_to_shore_sf"
    ) return HFSM_NODES["INT-1"];
    if (
      t.indexOf("evade_police") >= 0 ||
      t.indexOf("surrender_gunpoint") >= 0 ||
      sk === "evade_police_sf"
    ) return HFSM_NODES["INT-2"];
    if (t === "steal_grapple_mash_square") return HFSM_NODES["3e"];
    if (
      t.indexOf("grapple_mash_square") >= 0 ||
      t.indexOf("combat_escape") >= 0 ||
      t.indexOf("knockdown_standup") >= 0 ||
      sk === "qte_mash_square"
    ) return HFSM_NODES["INT-3"];
    if (
      t.indexOf("mouse_maze") >= 0 ||
      t.indexOf("wrecked_car_touchpad") >= 0 ||
      t === "lock_anti_hang_yield" ||
      t === "fsm_zero_yield_guard" ||
      t === "hfsm_zero_yield_guard" ||
      sk === "mouse_maze_escape"
    ) return HFSM_NODES["INT-4"];

    // 2) Phase 6: 噴漆賣車
    if (t === "sell_complete_reset_to_search") return HFSM_NODES["6c"];
    if (t.indexOf("sell_car_menu") >= 0 || t.indexOf("sell_menu") >= 0 || st === "sell_car_menu" || sk === "sell_car_menu") {
      return HFSM_NODES["6b"];
    }
    if (t === "final_garage_homing") return HFSM_NODES["6a"];

    // 3) Phase 5: 開車赴店 (`5a, 5b, 5c-0..5c-6, 5d`)
    if (t === "stuck_5c6_flip_recover" || t === "stuck_5c6_flip_bailout") return HFSM_NODES["5c-6"];
    if (
      t.indexOf("dead_engine_bailout") >= 0 ||
      t.indexOf("own_red_suv_bailout") >= 0 ||
      t.indexOf("unsellable_commercial_bailout") >= 0 ||
      t.indexOf("bicycle_dismount_bailout") >= 0 ||
      t.indexOf("vehicle_flipped_bailout") >= 0 ||
      t === "own_car_or_nonsedan_bailout" ||
      t === "wrecked_car_tri_exit" ||
      t === "moto_trap_dismount_tri" ||
      t === "splitbrain_unseated_cab_bailout_tri"
    ) return HFSM_NODES["5d"];
    if (t === "stuck_diag_router") return HFSM_NODES["5c-0"];
    if (t === "stuck_5c1_wall_peel" || t === "foliage_occluded_vehicle_probe") return HFSM_NODES["5c-1"];
    if (t === "stuck_5c2_traffic_cut") return HFSM_NODES["5c-2"];
    if (t === "stuck_5c3_corner_unhook_rev" || t === "stuck_5c3_corner_push") return HFSM_NODES["5c-3"];
    if (t === "stuck_5c5_chassis_rock") return HFSM_NODES["5c-5"];
    if (
      t === "bold_stuck_reverse" ||
      t === "bold_stuck_turnout" ||
      t === "bold_quay_cliff_rev" ||
      t === "global_exit_guard_veto_rev" ||
      t === "anti_dragout_rev" ||
      t.indexOf("ego_stuck_rev") >= 0 ||
      t.indexOf("bumper_unstuck") >= 0 ||
      t.indexOf("mpc_gentle_reverse") >= 0 ||
      t.indexOf("mpc_3pt") >= 0 ||
      t.indexOf("wall_pin_rev") >= 0
    ) return HFSM_NODES["5c-4"];
    if (t === "bold_exit_to_road" || t.indexOf("fence_detour") >= 0) return HFSM_NODES["5b"];

    // 4) Phase 4: 開圖設點
    if (
      t.indexOf("bold_steal_getaway") >= 0 ||
      t.indexOf("bold_post_steal_seat_settle") >= 0 ||
      t.indexOf("bold_getaway_") >= 0 ||
      t.indexOf("steal_getaway") >= 0 ||
      t.indexOf("post_steal_seat_settle") >= 0 ||
      t === "pre_map_speed_brake"
    ) return HFSM_NODES["4a"];
    if (
      t.indexOf("menu_atlas_close") >= 0 ||
      t === "post_map_close_settle" ||
      t === "exit_orphaned_map" ||
      t.indexOf("exit_accidental_map") >= 0 ||
      t.indexOf("exit_accidental_pause") >= 0 ||
      t.indexOf("photo_mode_escape") >= 0
    ) return HFSM_NODES["4e"];
    if (
      t.indexOf("menu_atlas_mapcard") >= 0 ||
      t.indexOf("mapcard_") >= 0
    ) return HFSM_NODES["4c"];
    if (
      t.indexOf("menu_atlas_map_nav") >= 0 ||
      t.indexOf("menu_atlas_expand") >= 0 ||
      t.indexOf("menu_atlas_select") >= 0 ||
      t.indexOf("menu_atlas_set_waypoint") >= 0 ||
      t.indexOf("set_paynspray_waypoint") >= 0 ||
      sk === "set_paynspray_waypoint"
    ) return HFSM_NODES["4d"];
    if (
      t.indexOf("menu_atlas_") >= 0 ||
      t.indexOf("dismiss_ifruit_phone") >= 0 ||
      t.indexOf("dismiss_onfoot_back_circle") >= 0 ||
      st === "map_waypoint" ||
      sk === "navigate_menu_atlas"
    ) return HFSM_NODES["4b"];

    // 5) Phase 3: 搶車／勾鎖上車 (E331 P1 #2: `relevel_horizon_jog` is Stage `1b`, NEVER `3f`!)
    if (
      t.indexOf("lockpick_fail_") >= 0 ||
      t.indexOf("door_lockpick_dismount") >= 0 ||
      t.indexOf("steal_fail_") >= 0 ||
      t === "phantom_steal_road_escape" ||
      t === "own_car_or_nonsedan_walkaway" ||
      t === "walk_off_false_vehicle"
    ) return HFSM_NODES["3f"];
    if (t.indexOf("k3_hotwire") >= 0 || t.indexOf("hotwire") >= 0 || t === "palm_seated_cam_level_probe" || sk === "k3_hotwire") {
      return HFSM_NODES["3d"];
    }
    if (t.indexOf("lockpick_") === 0 || sk === "qte_lockpick") {
      return (s1 === "in_vehicle") ? HFSM_NODES["3d"] : HFSM_NODES["3c"];
    }
    if (
      t === "steal_wait_seated" ||
      t === "steal_post_lockpick_board" ||
      t.indexOf("steal_break_window") >= 0 ||
      t === "steal_entry_rev_probe" ||
      t === "steal_enter_car" ||
      t.indexOf("switch_seat") >= 0 ||
      sk === "switch_seat"
    ) return HFSM_NODES["3b"];
    if (
      t.indexOf("steal_") === 0 ||
      st === "door_prompt_triangle" ||
      sk === "steal_car"
    ) return HFSM_NODES["3a"];

    // 6) Phase 5a driving fallback (after 6a, 5b..5d, 4a checked!)
    if (
      t.indexOf("bold_drive") >= 0 ||
      t.indexOf("mpc_") >= 0 ||
      t.indexOf("corridor_sf_drive") >= 0 ||
      t.indexOf("cruise_floor") >= 0 ||
      t.indexOf("v230_") >= 0 ||
      t === "palm_seated_crank_probe" ||
      t === "global_exit_guard_veto_drive" ||
      t === "global_exit_guard_veto_hold" ||
      t === "anti_dragout_surge_fwd" ||
      t === "false_menu_cam_unclip" ||
      t === "false_menu_cam_unclip_drive" ||
      st === "driving" ||
      sk === "opt_a_toggle_shield" ||
      sk === "unified_lattice_mpc"
    ) return HFSM_NODES["5a"];

    // 7) Phase 2: 貼近車門
    if (t.indexOf("lock_dock") >= 0 || t === "lock_turn_face_door") return HFSM_NODES["2c"];
    if (t === "lock_aim_center_target") return HFSM_NODES["2a"];
    if (
      t === "lock_approach_flank" ||
      t === "lock_pillar_sidestep" ||
      t === "lock_topo_detour" ||
      t === "lock_sidestep_obstacle" ||
      t === "trunk_to_driver_door_flank" ||
      t.indexOf("move_to_car") >= 0
    ) return HFSM_NODES["2b"];

    // 8) Phase 1: 找車
    if (t === "lock_recall_remembered") return HFSM_NODES["1a"];
    if (t === "lock_confirm_candidate") return HFSM_NODES["1c"];
    if (
      t === "relevel_horizon_jog" ||
      t === "repel_own_personal_car" ||
      t === "relevel_sky_camera_down" ||
      t === "moto_trap_dismount_settle" ||
      t === "moto_trap_dismount_walkaway" ||
      t === "splitbrain_unseated_cab_walkaway" ||
      t === "cutscene_idle_lean_nudge"
    ) return HFSM_NODES["1b"];
    if (
      t.indexOf("lock_frontier") >= 0 ||
      t.indexOf("courtyard_exit") >= 0 ||
      t.indexOf("highway_ramp_curb_exit") >= 0 ||
      t.indexOf("park_road_exit") >= 0 ||
      t.indexOf("patio_enclosure") >= 0 ||
      t.indexOf("marina_pier") >= 0 ||
      t.indexOf("waterfront_") >= 0 ||
      t.indexOf("alcove_") >= 0 ||
      t.indexOf("garage_wall_pin") >= 0 ||
      t.indexOf("onfoot_bev_pin") >= 0 ||
      sk === "active_spatial_explore"
    ) return HFSM_NODES["1d"];
    if (t === "lock_acquire_target" || t.indexOf("scan") >= 0 || st === "on_foot" || sk === "lock_and_approach_target") {
      return HFSM_NODES["1b"];
    }
    return (s1 === "in_vehicle") ? HFSM_NODES["5a"] : HFSM_NODES["1b"];
  }

  // FSM v232d (#2878 E333 c06 P0): Shared fatal watchdog / K7 native-match budget error detector.
  // NO `catch` block across `config/fsm/*.js` may EVER swallow these two host circuit-breaker errors!
  function isFatalWatchdogError(err) {
    if (!err) return false;
    const code = err.code ? String(err.code) : "";
    if (code === "K7_NATIVE_MATCH_BUDGET_EXCEEDED" || code === "FSM_ZERO_YIELD_WATCHDOG") return true;
    const msg = err.message ? String(err.message) : String(err);
    return (
      msg.indexOf("K7_NATIVE_MATCH_BUDGET_EXCEEDED") >= 0 ||
      msg.indexOf("FSM_ZERO_YIELD_WATCHDOG") >= 0
    );
  }
  globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ = isFatalWatchdogError;
  if (!Number.isFinite(Number(globalThis.__FSM_YIELD_SEQ__))) {
    globalThis.__FSM_YIELD_SEQ__ = 0;
  }
  let hfsmConsecZeroYieldEntries = 0;

  // ===========================================================================
  // FSM v234a Structural Fix #1 (#3293 — Single Centralized Global Vehicle-Exit
  // (`△`) Choke-Point): Intercepts EVERY yielded action across ALL 18/18 skills
  // via `wrapSkillForHfsm` (ZERO edits to `static_guards.js` or Swift!).
  // Unconditionally strips `"triangle"` and converts to a K6-clean, BEV-CBF-safe
  // `0.000% r2+l2` escape action whenever seated in an upright, healthy, running,
  // sellable, dry-land car (except authorized unsellable/own-car/water/flip/dead
  // exits, 360°-boxed / off-road compound pins, or `>= 45.0s` continuous zero-motion
  // when `!isWanted`).
  // ===========================================================================
  if (!Number.isFinite(Number(globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__))) {
    globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__ = 0.0;
  }
  if (!Number.isFinite(Number(globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__))) {
    globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__ = 0.0;
  }
  if (!Number.isFinite(Number(globalThis.__FSM_EXIT_GUARD_VETO_COUNT__))) {
    globalThis.__FSM_EXIT_GUARD_VETO_COUNT__ = 0;
  }
  let exitGuardLastProcessedAct = null;
  let exitGuardAltSign = 1;

  const AUTHORIZED_VEHICLE_EXIT_TAGS = {
    own_car_or_nonsedan_bailout: true,
    unsellable_commercial_bailout: true,
    bicycle_dismount_bailout: true,
    moto_trap_dismount_tri: true,
    splitbrain_unseated_cab_bailout_tri: true,
    boat_minimap_abandon: true,
    paynspray_rejected_exit: true,
    anti_theft_ev_tri_exit: true,
    wrecked_car_tri_exit: true,
    stuck_5c6_flip_bailout: true,
    vehicle_flipped_bailout: true,
    door_lockpick_dismount: true,
    steal_post_break_board_tri: true,
  };

  function isAuthorizedVehicleExitTag(rawTag) {
    const clean = String(rawTag || "").replace(/^(pos|neg):/, "");
    if (AUTHORIZED_VEHICLE_EXIT_TAGS[clean]) return true;
    if (
      clean.indexOf("sinking") >= 0 ||
      clean.indexOf("flooded") >= 0 ||
      clean.indexOf("water") >= 0 ||
      clean.indexOf("boat") >= 0 ||
      clean.indexOf("unsellable") >= 0 ||
      clean.indexOf("own_car") >= 0 ||
      clean.indexOf("own_red") >= 0 ||
      clean.indexOf("nonsedan") >= 0 ||
      clean.indexOf("bicycle_dismount") >= 0 ||
      clean.indexOf("flip_bailout") >= 0 ||
      clean.indexOf("flipped_bailout") >= 0 ||
      clean.indexOf("flipped_car_bailout") >= 0
    ) {
      return true;
    }
    return false;
  }

  function enforceGlobalVehicleExitChokePoint(act, obs) {
    if (!act || typeof act !== "object" || act === exitGuardLastProcessedAct) return false;
    exitGuardLastProcessedAct = act;
    if (!obs || typeof obs !== "object") return false;
    const s1Eg = String(obs.s1 || obs.s1State || "on_foot");
    const dtEg = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    const isMenuMapCut = (s1Eg === "menu" || s1Eg === "map" || s1Eg === "cutscene");
    const tickDtEg = clamp(
      (obs.dt !== undefined && obs.dt !== null && Number.isFinite(Number(obs.dt))) ? Number(obs.dt) : 0.033,
      0.005,
      0.15
    );
    const hasMmEg = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mmEg = hasMmEg ? Number(obs.minimapDiff) : 0.0;
    const spdEg = (dtEg && Number.isFinite(Number(dtEg.physSpeedMps))) ? Number(dtEg.physSpeedMps) : 0.0;
    if (!isMenuMapCut) {
      if (dtEg !== null && dtEg.physSeatedInCar === true && s1Eg !== "loading" && s1Eg !== "in_water") {
        const fastMoveNowEg = Boolean(spdEg >= 2.0 || (hasMmEg && mmEg >= 2.0));
        const movingNowEg = Boolean(dtEg.physMoving === true || spdEg >= 0.5 || (hasMmEg && mmEg >= 1.5));
        if (movingNowEg) {
          globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__ = 0.0;
        } else {
          globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__ = (Number(globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__) || 0.0) + tickDtEg;
        }
        // FSM v234b (#3312 E377 c05 `60ms` `triangle` leak cure): arm a 1.50s post-motion grace cooldown
        // whenever the vehicle moves at `spd >= 2.0 || mm >= 2.0`, decaying ONLY during genuine stillness!
        if (fastMoveNowEg) {
          globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__ = 1.50;
        } else if (!movingNowEg) {
          globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__ = Math.max(
            0.0,
            (Number(globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__) || 0.0) - tickDtEg
          );
        }
      } else {
        globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__ = 0.0;
        globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__ = 0.0;
      }
    }

    if (!Array.isArray(act.buttons) || act.buttons.indexOf("triangle") < 0) return false;
    if (isMenuMapCut || s1Eg === "loading") return false;
    if (act.allowVehicleExit === true) return false;
    const rawTagEg = String(act.tag || "");
    const cleanTagEg = rawTagEg.replace(/^(pos|neg):/, "");
    const isBicycleDismountTagEg = cleanTagEg.indexOf("bicycle_dismount") >= 0;
    const isOwnRedPixelBailTagEg = cleanTagEg.indexOf("own_red") >= 0;
    const isUnsellableCommPixelBailTagEg = cleanTagEg.indexOf("unsellable") >= 0;
    if (isAuthorizedVehicleExitTag(rawTagEg) && !isBicycleDismountTagEg && !isOwnRedPixelBailTagEg && !isUnsellableCommPixelBailTagEg) return false;

    // Require explicit Metal `dynamicTruth` confirming Jason is seated inside a vehicle (or freshly post-Map
    // in a running car without standing protagonist) — preserves all exterior door boarding & legacy pre-DT tests!
    if (dtEg === null) return false;
    const seatedInCarEg = Boolean(
      dtEg.physSeatedInCar === true ||
      (
        Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) > 0.0 &&
        obs.protagonistStandingVisible !== true &&
        dtEg.physEngineActive === true
      )
    );
    if (!seatedInCarEg) return false;

    // Always permit legitimate hazard exits: sinking/water, flipped/beached (`|pitch|>=18°`), or dead/unignited engine!
    const wfEg = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac))) ? Number(obs.waterFrac) : 0.0;
    if (s1Eg === "in_water" || dtEg.physInWater === true || wfEg >= 0.25) return false;
    const bevEg = (obs.bev && typeof obs.bev === "object")
      ? obs.bev
      : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
    const rollEg = Number(obs.rollDeg);
    const pitchEg = (bevEg && Number.isFinite(Number(bevEg.pitchDeg)))
      ? Number(bevEg.pitchDeg)
      : (Number.isFinite(Number(dtEg.physPitchDeg)) ? Number(dtEg.physPitchDeg) : Number(obs.pitchDeg));
    if (
      dtEg.physFlipped === true ||
      obs.vehicleFlipped === true ||
      (Number.isFinite(rollEg) && Math.abs(rollEg) >= 60.0) ||
      (Number.isFinite(pitchEg) && Math.abs(pitchEg) >= 18.0)
    ) {
      return false;
    }
    const deadSecEg = Number.isFinite(Number(dtEg.physDeadEngineSec)) ? Number(dtEg.physDeadEngineSec) : 0.0;
    if (dtEg.physEngineActive !== true || deadSecEg >= 1.0) return false;

    // FSM v234e (#3351/#3352 E385 c04 50km/h `'LDLOMBIKE'` Billboard False `bicycle_dismount_tri` Defense-in-Depth):
    // Genuine stationary / low-speed bicycle & motorcycle dismounts (`spd < 5.0` and unverified) pass untouched.
    // VETO `bicycle_dismount` tags ONLY when seated in a running (`physEngineActive === true`) car that ALREADY
    // passed Pay 'n' Spray sell verification OR is cruising at car speed (`spd >= 5.0 m/s`) with real car-body /
    // active GPS corroboration!
    if (isBicycleDismountTagEg) {
      const verifiedSellableEg = Boolean(
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true ||
        globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true
      );
      const trEg = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
      const egoVisEg = Boolean(trEg && trEg.egoCarVisible === true);
      const egoCovEg = (trEg && Number.isFinite(Number(trEg.egoCarCoverage))) ? Number(trEg.egoCarCoverage) : 0.0;
      const gpsEg = Number(obs.minimapGpsConf) || 0.0;
      const fastCarForBikeEg = Boolean(
        spdEg >= 5.0 && (verifiedSellableEg || (egoVisEg && egoCovEg >= 0.35) || gpsEg >= 0.45)
      );
      if (!verifiedSellableEg && !fastCarForBikeEg) {
        return false;
      }
    }

    // FSM v234f (#3358/#3359 E386 c06 212m 35km/h False `own_red_suv_bailout_tri` Defense-in-Depth):
    // Explicit `傑森的`/`已經登記`/`個人載具` OCR AND genuine fresh-steal/stationary Brickell Personal SUV
    // exits pass untouched (Iron Law #2 zero regression!). VETO pixel-only `own_red_suv_bailout_tri` when
    // seated in a running car that is verified sellable, continuously driven >15s, OR cruising (`spd>=5 || mm>=5`)
    // with `route.personalCarVisible === false && route.personalCarDistNorm >= 0.90`!
    if (isOwnRedPixelBailTagEg) {
      const ocrOwnEgFields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
      let ocrOwnEgRaw = "";
      for (let oi = 0; oi < ocrOwnEgFields.length; oi++) {
        if (!ocrOwnEgFields[oi]) continue;
        ocrOwnEgRaw += " " + (Array.isArray(ocrOwnEgFields[oi]) ? ocrOwnEgFields[oi].join(" ") : String(ocrOwnEgFields[oi]));
      }
      const explicitOwnOcrEg = Boolean(
        act.explicitOwnCarOcr === true ||
        /傑森的|露西婭的|jason'?s|lucia'?s|已登記|已經登記|個人載具|你的載具|personal\s+vehicle/i.test(ocrOwnEgRaw)
      );
      if (explicitOwnOcrEg) return false;
      const verifiedSellableOwnEg = Boolean(
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true ||
        globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true
      );
      const rtOwnEg = (obs.route && typeof obs.route === "object") ? obs.route : null;
      const personalFarCruisingEg = Boolean(
        rtOwnEg &&
        rtOwnEg.personalCarVisible === false &&
        Number.isFinite(Number(rtOwnEg.personalCarDistNorm)) &&
        Number(rtOwnEg.personalCarDistNorm) >= 0.90 &&
        (spdEg >= 5.0 || (hasMmEg && mmEg >= 5.0))
      );
      const drivenOver15sEg = (Number(globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__) || 0.0) > 15.0;
      if (!verifiedSellableOwnEg && !personalFarCruisingEg && !drivenOver15sEg) {
        return false;
      }
    }

    // FSM v234h (#3422/#3424 E402 c05 6.17m/s Fire-Truck Color-Bleed False `unsellable_commercial_bailout_tri` Defense-in-Depth):
    // Explicit commercial/heavy/police OCR (`act.explicitCommercialOcr === true` or `inspectEgoVehicleClass` explicit prompt)
    // AND genuine fresh-steal `< 15s` stationary yellow/box-truck Iron Law #1 exits pass untouched!
    // VETO pixel-only `unsellable_commercial` when seated in a running car that is verified sellable,
    // continuously driven `> 15.0s`, OR moving (`spd >= 5.0 || mm >= 5.0`)!
    if (isUnsellableCommPixelBailTagEg) {
      const clsCommEg = inspectEgoVehicleClass(obs);
      const explicitCommOcrEg = Boolean(
        act.explicitCommercialOcr === true ||
        (clsCommEg && (clsCommEg.heavyWorkPrompt || clsCommEg.trailerDetachPrompt || clsCommEg.policeVehicle))
      );
      if (explicitCommOcrEg) return false;
      const verifiedSellableCommEg = Boolean(
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true ||
        globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true
      );
      const drivenOver15sCommEg = (Number(globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__) || 0.0) > 15.0;
      const movingFastCommEg = Boolean(spdEg >= 5.0 || (hasMmEg && mmEg >= 5.0));
      if (!verifiedSellableCommEg && !drivenOver15sCommEg && !movingFastCommEg) {
        return false;
      }
    }

    // Upright, healthy, running, sellable, dry-land car! Evaluate the 4 universal anti-suicide rules:
    const isExplicitBailTag = Boolean(
      cleanTagEg.indexOf("bailout") >= 0 ||
      cleanTagEg.indexOf("abandon") >= 0 ||
      cleanTagEg.indexOf("exit") >= 0
    );
    const movingEg = Boolean(dtEg.physMoving === true || spdEg >= 1.0 || (hasMmEg && mmEg >= 1.5));
    const fastMovingEg = Boolean(spdEg >= 2.0 || (hasMmEg && mmEg >= 2.0));
    const recentMoveGraceEg = (Number(globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__) || 0.0) > 1e-6;
    const wantedEg = Boolean(
      obs.isWanted === true ||
      Number(obs.wantedLevel) > 0 ||
      (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_wanted") >= 0) ||
      Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) > 0.0
    );
    // Authorized Pay 'n' Spray shutter Hit #4..#7 exhausted bailout: blocked when wanted or currently moving (`>= 2.0`),
    // exempt from the 1.50s post-creep grace since shutter-jamb creep nudges at 2.5 m/s immediately before Hit #4!
    if (act.exitGuardAllowBayShutter === true && !wantedEg && !fastMovingEg) return false;
    // Authorized anti-livelock exhausted bailout (`exitGuardAllowExhausted`) is ONLY honored when NOT wanted,
    // NOT moving (`spd < 2.0 && mm < 2.0`), AND NOT within 1.50s of real motion (`recentMoveGraceEg`)!
    if (act.exitGuardAllowExhausted === true && !wantedEg && !fastMovingEg && !recentMoveGraceEg) return false;
    let maxFwdEg = Number.isFinite(Number(dtEg.physBestClearM)) ? Number(dtEg.physBestClearM) : 0.0;
    if (bevEg && Array.isArray(bevEg.fwdArcClearM) && bevEg.fwdArcClearM.length >= 7) {
      maxFwdEg = 0.0;
      for (let fi = 0; fi < 7; fi++) {
        const fv = Number(bevEg.fwdArcClearM[fi]);
        if (Number.isFinite(fv) && fv > maxFwdEg) maxFwdEg = fv;
      }
    } else if (bevEg && Number.isFinite(Number(bevEg.bestFwdClearM))) {
      maxFwdEg = Number(bevEg.bestFwdClearM);
    }
    let maxRevEg = 0.0;
    if (bevEg && Array.isArray(bevEg.revArcClearM) && bevEg.revArcClearM.length >= 3) {
      for (let ri = 0; ri < 3; ri++) {
        const rv = Number(bevEg.revArcClearM[ri]);
        if (Number.isFinite(rv) && rv > maxRevEg) maxRevEg = rv;
      }
    } else if (bevEg && Number.isFinite(Number(bevEg.bestRevClearM))) {
      maxRevEg = Number(bevEg.bestRevClearM);
    }
    const hasRfEg = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
    const rfEg = hasRfEg ? Number(obs.roadFrac) : 1.0;
    const openFwdEg = maxFwdEg >= 3.5;
    const openRearPavedEg = Boolean(maxRevEg >= 2.5 && (!hasRfEg || rfEg >= 0.28));
    const zeroMotSecEg = Number(globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__) || 0.0;

    const shouldBlockExit = Boolean(
      isBicycleDismountTagEg || // FSM v234e: verified/fast running car MUST NEVER eject via bicycle_dismount!
      isOwnRedPixelBailTagEg || // FSM v234f: verified/>15s/remote-personal cruising car MUST NEVER eject via pixel own_red!
      isUnsellableCommPixelBailTagEg || // FSM v234h: verified/>15s/moving running car MUST NEVER eject via pixel unsellable_commercial!
      !isExplicitBailTag || // Rule 1: accidental non-bailout `△` (e.g. `steal_hold_tri`) while seated in running car!
      movingEg ||           // Rule 2: NEVER jump out of a moving car (`spd>=1.0`, `physMoving`, or `mm>=1.5`)!
      wantedEg ||           // Rule 3: NEVER step out of an upright running car into arresting cops!
      ((openFwdEg || openRearPavedEg) && zeroMotSecEg < 45.0) // Rule 4: open-front / paved open-rear `< 45s` wedge!
    );
    if (!shouldBlockExit) return false;

    // BLOCK & CONVERT to strictly K6-safe (`buttons:[]`), BEV-CBF-safe, 0.000% r2+l2 escape control!
    globalThis.__FSM_EXIT_GUARD_VETO_COUNT__ = (Number(globalThis.__FSM_EXIT_GUARD_VETO_COUNT__) || 0) + 1;
    exitGuardAltSign = -exitGuardAltSign;
    const l5Eg = Boolean(bevEg && bevEg.l5ContactLocked === true);
    const cmdBlkCloseEg = Boolean(bevEg && bevEg.cmdArcBlocked === true && Number.isFinite(Number(bevEg.cmdArcClearM)) && Number(bevEg.cmdArcClearM) <= 2.25);
    const openSteerEg = Number.isFinite(Number(dtEg.physBestOpenSteer))
      ? clamp(Number(dtEg.physBestOpenSteer), -0.75, 0.75)
      : (bevEg && Number.isFinite(Number(bevEg.bestArcSteer)) ? clamp(Number(bevEg.bestArcSteer), -0.75, 0.75) : 0.0);
    act.buttons = [];
    act.ly = 0;
    act.rx = 0;
    act.ry = 0;
    act.stage = "driving";
    act.exitGuardVetoed = true;
    delete act.hfsm;
    if (!l5Eg && !cmdBlkCloseEg && maxFwdEg >= 2.25 && (movingEg || openFwdEg)) {
      act.lx = Number(openSteerEg.toFixed(4));
      act.r2 = 0.38;
      act.l2 = 0.0;
      act.tag = "pos:global_exit_guard_veto_drive";
    } else if (maxRevEg >= 1.5) {
      act.lx = Number((exitGuardAltSign * 0.85).toFixed(4));
      act.r2 = 0.0;
      act.l2 = 0.58;
      act.tag = "pos:global_exit_guard_veto_rev";
    } else {
      act.lx = Number((exitGuardAltSign * 0.85).toFixed(4));
      act.r2 = 0.0;
      act.l2 = 0.0;
      act.tag = "pos:global_exit_guard_veto_hold";
    }
    return true;
  }

  globalThis.__FSM_GLOBAL_EXIT_GUARD__ = {
    enforce: enforceGlobalVehicleExitChokePoint,
    isAuthorizedExitTag: isAuthorizedVehicleExitTag,
    reset: function () {
      globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__ = 0.0;
      globalThis.__FSM_EXIT_GUARD_RECENT_MOVE_GRACE_SEC__ = 0.0;
      globalThis.__FSM_EXIT_GUARD_VETO_COUNT__ = 0;
      globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = 0.0;
      exitGuardLastProcessedAct = null;
    },
  };

  // ===========================================================================
  // FSM v234i Layer 2 (#3440/#3442 E406 c03 `攝影工坊` Photo-Mode Trap Cure):
  // Global Photo-Mode Auto-Escape Guard — intercepts EVERY yielded action across
  // ALL 18/18 skills via `wrapSkillForHfsm` (ZERO edits to `static_guards.js` or
  // Swift!). On ANY tick where `detectPhotoModeOcr(obs)` is true, unconditionally
  // strips `triangle` (`隱藏使用者介面`), `cross` (`儲存相片`), `square`, `options`,
  // `touchpad`, `dpad_*`, and zeroes all axes (`0.000% r2+l2`, `0` K6 masks, `0` NaN),
  // emitting pulsed K6-clean `stage: "dismiss_phone"` `circle` taps
  // (`pos:photo_mode_escape_circle` 0.16s / `pos:photo_mode_escape_wait` 0.36s)
  // to exit Photo Mode immediately back to gameplay!
  // ===========================================================================
  if (!Number.isFinite(Number(globalThis.__FSM_PHOTO_MODE_ESCAPE_COUNT__))) {
    globalThis.__FSM_PHOTO_MODE_ESCAPE_COUNT__ = 0;
  }
  let photoModeGuardLastProcessedAct = null;
  let photoModeGuardPhaseSec = 0.0;

  function enforceGlobalPhotoModeEscapeGuard(act, obs) {
    if (!act || typeof act !== "object" || act === photoModeGuardLastProcessedAct) return false;
    photoModeGuardLastProcessedAct = act;
    if (!obs || typeof obs !== "object") {
      photoModeGuardPhaseSec = 0.0;
      return false;
    }
    if (!detectPhotoModeOcr(obs)) {
      photoModeGuardPhaseSec = 0.0;
      return false;
    }
    const tickDtPm = clamp(
      (obs.dt !== undefined && obs.dt !== null && Number.isFinite(Number(obs.dt))) ? Number(obs.dt) : 0.033,
      0.005,
      0.15
    );
    const cycleSec = 0.52;
    const pressWindowSec = 0.16;
    const inPressWindow = (photoModeGuardPhaseSec % cycleSec) < pressWindowSec;
    photoModeGuardPhaseSec += tickDtPm;
    globalThis.__FSM_PHOTO_MODE_ESCAPE_COUNT__ = (Number(globalThis.__FSM_PHOTO_MODE_ESCAPE_COUNT__) || 0) + 1;

    act.lx = 0;
    act.ly = 0;
    act.rx = 0;
    act.ry = 0;
    act.r2 = 0;
    act.l2 = 0;
    act.buttons = inPressWindow ? ["circle"] : [];
    act.stage = "dismiss_phone";
    act.tag = inPressWindow ? "pos:photo_mode_escape_circle" : "pos:photo_mode_escape_wait";
    act.photoModeEscaped = true;
    delete act.hfsm;
    return true;
  }

  globalThis.__FSM_GLOBAL_PHOTO_MODE_GUARD__ = {
    enforce: enforceGlobalPhotoModeEscapeGuard,
    detect: detectPhotoModeOcr,
    reset: function () {
      globalThis.__FSM_PHOTO_MODE_ESCAPE_COUNT__ = 0;
      photoModeGuardLastProcessedAct = null;
      photoModeGuardPhaseSec = 0.0;
    },
  };

  function wrapSkillForHfsm(skillName, genFn) {
    if (typeof genFn !== "function" || genFn.__hfsmWrapped === true) return genFn;
    const wrapped = function* (ctx, cfg) {
      // FSM v235g (E414–E418 15–21x/epoch FSM_TICK_TIMEOUT_150MS cure):
      // Memoize `ctx.cv.match(roi, sig)` per-tick (`ctx.obs` + `__FSM_YIELD_SEQ__`). Within a single tick the
      // CVPixelBuffer never changes, yet nested skill/guard transitions called `cv.match` up to 75x on the exact
      // same frame (75x -> 10x unique = 7.5x peak reduction, bit-exact return values, cleared on every yield!).
      if (ctx && ctx.cv && typeof ctx.cv.match === "function" && ctx.cv.__fsmPerTickMemoWrapped !== true) {
        const origCvMatch = ctx.cv.match;
        const tickCvCache = Object.create(null);
        let tickCvCacheObs = null;
        let tickCvCacheSeq = -1;
        ctx.cv.match = function (roi, sig) {
          const curObs = ctx.obs || null;
          const curSeq = Number(globalThis.__FSM_YIELD_SEQ__) || 0;
          if (curObs !== tickCvCacheObs || curSeq !== tickCvCacheSeq) {
            for (const k in tickCvCache) delete tickCvCache[k];
            tickCvCacheObs = curObs;
            tickCvCacheSeq = curSeq;
          }
          const sigId = (sig && typeof sig === "object")
            ? (sig.name || sig.id || "")
            : (typeof sig === "string" ? sig : "");
          if (!sigId) return origCvMatch.call(ctx.cv, roi, sig);
          const roiKey = Array.isArray(roi) ? roi.join(",") : "";
          const cacheKey = sigId + "@" + roiKey;
          if (cacheKey in tickCvCache) return tickCvCache[cacheKey];
          const resVal = origCvMatch.call(ctx.cv, roi, sig);
          tickCvCache[cacheKey] = resVal;
          return resVal;
        };
        ctx.cv.__fsmPerTickMemoWrapped = true;
      }
      // FSM v232d (#2878 E333 c06 P0): Global zero-yield sub-call backstop.
      // Normal nesting depth is <= 4 (`main_loop -> steal_and_sell_car -> lock_and_approach_target` or `steal_car -> qte_lockpick`).
      // If >= 8 consecutive skill invocations occur with ZERO intervening yields, emit one K6-clean neutral tick so
      // no zero-yield ping-pong loop can EVER stall `@MainActor` or exceed 8 sub-calls/tick!
      hfsmConsecZeroYieldEntries++;
      if (hfsmConsecZeroYieldEntries >= 8) {
        hfsmConsecZeroYieldEntries = 0;
        const obsGuard = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
        const s1Guard = String(obsGuard.s1 || obsGuard.s1State || "on_foot");
        const stageGuard = s1Guard === "in_vehicle"
          ? "driving"
          : (s1Guard === "menu" ? "sell_car_menu" : "on_foot");
        const guardAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [], stage: stageGuard, tag: "pos:hfsm_zero_yield_guard",
        };
        globalThis.__FSM_YIELD_SEQ__ = (Number(globalThis.__FSM_YIELD_SEQ__) || 0) + 1;
        yield guardAct;
      }
      const inner = genFn(ctx, cfg);
      if (!inner || typeof inner.next !== "function") return inner;
      let sent = undefined;
      while (true) {
        const step = inner.next(sent);
        if (step.done) return step.value;
        const v = step.value;
        if (v && typeof v === "object") {
          const escapedPhotoModeNow = enforceGlobalPhotoModeEscapeGuard(v, ctx && ctx.obs);
          if (!escapedPhotoModeNow) {
            enforceGlobalVehicleExitChokePoint(v, ctx && ctx.obs);
          }
          // If an inner skill or stampHfsm already classified & stamped this exact snapshot, skip re-classification
          // while ALWAYS recording O(1) tick/progress metrics exactly 1x per yielded action (Red-Team #2852 P1)!
          if (!v.hfsm || globalThis.__FSM_HFSM_STATE__ !== v.hfsm) {
            const resolved = v.hfsm && typeof v.hfsm.code === "string"
              ? (HFSM_NODES[normalizeHfsmCode(v.hfsm.code)] || v.hfsm)
              : resolveHfsmForAction(v, skillName, ctx && ctx.obs);
            if (resolved && typeof resolved.code === "string") {
              const normCode = normalizeHfsmCode(resolved.code);
              const prevCode = (globalThis.__FSM_HFSM_STATE__ && globalThis.__FSM_HFSM_STATE__.code) || null;
              const tr = classifyHfsmTransition(prevCode, normCode);
              const baseNode = getHfsmVariant(normCode, tr) || resolved;
              recordHfsmTransitionEdge(prevCode, baseNode, v.tag || skillName || "", ctx && ctx.stepCount);
              v.hfsm = buildEnrichedHfsmNode(baseNode);
            }
          }
          if (v.hfsm && typeof v.hfsm.code === "string" && v !== hfsmLastRecordedTickAct) {
            hfsmLastRecordedTickAct = v;
            recordHfsmTickO1(v.hfsm.code, ctx && ctx.obs);
            if (hfsmCachedDirty) {
              const cleanBase = getHfsmVariant(v.hfsm.code, v.hfsm.transition) || HFSM_NODES[normalizeHfsmCode(v.hfsm.code)] || v.hfsm;
              v.hfsm = buildEnrichedHfsmNode(cleanBase);
            }
          }
          if (v.hfsm) {
            globalThis.__FSM_HFSM_STATE__ = v.hfsm;
          }
        }
        hfsmConsecZeroYieldEntries = 0;
        globalThis.__FSM_YIELD_SEQ__ = (Number(globalThis.__FSM_YIELD_SEQ__) || 0) + 1;
        sent = yield v;
        hfsmLastRecordedTickAct = null;
        exitGuardLastProcessedAct = null;
        photoModeGuardLastProcessedAct = null;
      }
    };
    wrapped.__hfsmWrapped = true;
    return wrapped;
  }

  function getHfsmSnapshot() {
    ensureHfsmHistoryGlobals();
    return {
      state: globalThis.__FSM_HFSM_STATE__ || HFSM_NODES["1b"],
      completedCodes: globalThis.__FSM_HFSM_COMPLETED_CODES__,
      completedPhases: globalThis.__FSM_HFSM_COMPLETED_PHASES__,
      callStack: hfsmCallStack,
      returnTo: hfsmReturnTo,
      depth: hfsmCallStack.length,
      triedPlaybooks: hfsmTriedPlaybooks,
      loopAlert: hfsmLoopAlert,
      history: globalThis.__FSM_HFSM_HISTORY__,
      hotspots: rebuildHotspotsSnapshot(),
    };
  }

  // ===========================================================================
  // L0 Reusable Atomic Primitives (`globalThis.__FSM_L0_PRIMITIVES__`)
  // Strictly K6-safe, 0.000% r2+l2 (`r2 * l2 === 0`), 0 NaN — reused across
  // Stage `5c-1..5c-6` playbooks (`v230_driving_supervisor.js`) & `3f` (`steal_and_sell_car.js`)!
  // ===========================================================================
  function primReverseClear(steerDir, steerMag, l2Val, tag) {
    const sgn = Number(steerDir) < 0 ? -1.0 : 1.0;
    const mag = clamp(Number.isFinite(Number(steerMag)) ? Number(steerMag) : 0.70, 0.0, 1.0);
    const l2 = clamp(Number.isFinite(Number(l2Val)) ? Number(l2Val) : 0.50, 0.25, 0.65);
    return {
      lx: Number(clamp(sgn * mag, -1.0, 1.0).toFixed(4)),
      ly: 0, rx: 0, ry: 0, r2: 0.0, l2: Number(l2.toFixed(4)),
      buttons: [], stage: "driving", tag: tag || "pos:bold_stuck_reverse",
    };
  }

  function primCutSteerArc(steerDir, steerMag, r2Val, tag) {
    const sgn = Number(steerDir) < 0 ? -1.0 : 1.0;
    const mag = clamp(Number.isFinite(Number(steerMag)) ? Number(steerMag) : 0.75, 0.0, 1.0);
    const r2 = clamp(Number.isFinite(Number(r2Val)) ? Number(r2Val) : 0.38, 0.34, 0.58);
    return {
      lx: Number(clamp(sgn * mag, -1.0, 1.0).toFixed(4)),
      ly: 0, rx: 0, ry: 0, r2: Number(r2.toFixed(4)), l2: 0.0,
      buttons: [], stage: "driving", tag: tag || "pos:bold_stuck_turnout",
    };
  }

  function primStraightPushPastCorner(biasSteer, r2Val, tag) {
    const lx = clamp(Number.isFinite(Number(biasSteer)) ? Number(biasSteer) : 0.0, -0.35, 0.35);
    const r2 = clamp(Number.isFinite(Number(r2Val)) ? Number(r2Val) : 0.42, 0.34, 0.52);
    return {
      lx: Number(lx.toFixed(4)),
      ly: 0, rx: 0, ry: 0, r2: Number(r2.toFixed(4)), l2: 0.0,
      buttons: [], stage: "driving", tag: tag || "pos:stuck_5c3_corner_push",
    };
  }

  function primRockChassis(phaseIdx, steerSign, tag) {
    const revPhase = (Math.floor(Number(phaseIdx) || 0) % 2) === 0;
    const sgn = Number(steerSign) < 0 ? -1.0 : 1.0;
    return {
      lx: Number((revPhase ? (0.95 * sgn) : (-0.95 * sgn)).toFixed(4)),
      ly: 0, rx: 0, ry: 0,
      r2: revPhase ? 0.0 : 0.56,
      l2: revPhase ? 0.58 : 0.0,
      buttons: [], stage: "driving", tag: tag || "pos:stuck_5c5_chassis_rock",
    };
  }

  function primRollFlipRecover(elapsedSec, bailoutReady) {
    if (bailoutReady) {
      return {
        lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.0, l2: 0.0,
        buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:stuck_5c6_flip_bailout",
      };
    }
    const phase = Math.floor((Number(elapsedSec) || 0) / 0.45) % 2;
    return {
      lx: phase === 0 ? -1.0 : 1.0,
      ly: 0, rx: 0, ry: 0,
      r2: phase === 0 ? 0.36 : 0.0,
      l2: phase === 0 ? 0.0 : 0.36,
      buttons: [], stage: "driving", tag: "pos:stuck_5c6_flip_recover",
    };
  }

  function primStepAwayReset(obs, elapsedSec, resetSign, tag) {
    const sgnR = Number(resetSign) < 0 ? -1.0 : 1.0;
    const t = Number(elapsedSec) || 0.0;
    const geoRst = (typeof readMinimapGeoShield === "function") ? readMinimapGeoShield(obs) : null;
    let rLx = t < 0.20 ? Number((0.75 * sgnR).toFixed(3)) : Number((0.60 * sgnR).toFixed(3));
    let rLy = t < 0.20 ? 0.65 : -0.98;
    let rRx = Number((0.45 * sgnR).toFixed(3));
    if (geoRst && (geoRst.cliffActive || geoRst.waterAhead >= 0.25 || geoRst.waterLeft >= 0.35 || geoRst.waterRight >= 0.35)) {
      const safeR = geoRst.safeSign || sgnR;
      rLx = Number((0.80 * safeR).toFixed(3));
      rLy = geoRst.waterAhead >= 0.30 ? 0.0 : -0.65;
      rRx = Number((0.42 * safeR).toFixed(3));
    }
    return {
      lx: rLx, ly: rLy, rx: rRx, ry: 0, r2: 0.0, l2: 0.0,
      buttons: [], stage: "on_foot", tag: tag || "pos:lockpick_fail_reset_to_search", bevTarget: null,
    };
  }

  globalThis.__FSM_L0_PRIMITIVES__ = Object.freeze({
    primReverseClear: primReverseClear,
    primCutSteerArc: primCutSteerArc,
    primStraightPushPastCorner: primStraightPushPastCorner,
    primRockChassis: primRockChassis,
    primRollFlipRecover: primRollFlipRecover,
    primStepAwayReset: primStepAwayReset,
  });

  globalThis.__FSM_HFSM__ = {
    NODES: HFSM_NODES,
    TRANSITION_TABLE: HFSM_TRANSITION_TABLE,
    HFSM_TRANSITION_TABLE: HFSM_TRANSITION_TABLE,
    VARIANTS: HFSM_NODE_VARIANTS,
    get: getHfsmNode,
    getVariant: getHfsmVariant,
    normalizeCode: normalizeHfsmCode,
    classifyTransition: classifyHfsmTransition,
    evaluateStep: evaluateHfsmStep,
    setState: setHfsmState,
    stamp: stampHfsm,
    pushCall: pushHfsmCall,
    popCall: popHfsmCall,
    setTriedPlaybooks: setHfsmTriedPlaybooks,
    recordProgress: recordHfsmProgress,
    getLoopAlert: () => hfsmLoopAlert,
    clearLoopAlert: clearHfsmLoopAlert,
    getHotspotsSnapshot: rebuildHotspotsSnapshot,
    resolveForAction: resolveHfsmForAction,
    wrapSkill: wrapSkillForHfsm,
    resetHistory: resetHfsmCycleHistory,
    getSnapshot: getHfsmSnapshot,
  };
  globalThis.__FSM_HFSM_STATE__ = HFSM_NODES["1b"];
  globalThis.__FSM_HFSM_HISTORY__ = [];
  globalThis.__FSM_HFSM_COMPLETED_CODES__ = [];
  globalThis.__FSM_HFSM_COMPLETED__ = globalThis.__FSM_HFSM_COMPLETED_CODES__;
  globalThis.__FSM_HFSM_COMPLETED_PHASES__ = 0;
  globalThis.__FSM_HFSM_CALL_STACK__ = hfsmCallStack;
  globalThis.__FSM_HFSM_TRIED_PLAYBOOKS__ = hfsmTriedPlaybooks;
  globalThis.__FSM_HFSM_LOOP_ALERT__ = null;
  globalThis.__FSM_HFSM_HOTSPOTS__ = rebuildHotspotsSnapshot();

  if (typeof globalThis.registerSkill === "function" && globalThis.registerSkill.__hfsmHooked !== true) {
    const __origRegisterSkill = globalThis.registerSkill;
    const __hookedRegisterSkill = function (name, fn) {
      return __origRegisterSkill(name, wrapSkillForHfsm(name, fn));
    };
    __hookedRegisterSkill.__hfsmHooked = true;
    globalThis.registerSkill = __hookedRegisterSkill;
  }
  globalThis.__FSM_DRIVING_CORE__ = {
    isFatalWatchdogError: isFatalWatchdogError,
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
    resolveVehicleFrameSensors: resolveVehicleFrameSensors,
    computeCorridorSteerAndThrottle: computeCorridorSteerAndThrottle,
    computeCorridorDriveAction: computeCorridorSteerAndThrottle,
    hasStage5Chassis: hasStage5Chassis,
    applyStage5DrivingChassis: applyStage5DrivingChassis,
    computeFinalGarageHomingAction: computeFinalGarageHomingAction,
    readLowerWingDepthLR: readLowerWingDepthLR,
    applyLowerWingCornerGuard: applyLowerWingCornerGuard,
    readAudioEvents: readAudioEvents,
    createSteeringDynamicsState: createSteeringDynamicsState,
    resetSteeringDynamics: resetSteeringDynamics,
    applySteeringDynamics: applySteeringDynamics,
    ENABLE_VISUAL_GYRO_DAMP: ENABLE_VISUAL_GYRO_DAMP,
    computeCornerApexR2Cap: computeCornerApexR2Cap,
    createStraightSpeedBoostState: createStraightSpeedBoostState,
    resetStraightSpeedBoostState: resetStraightSpeedBoostState,
    applyStraightSpeedBoost: applyStraightSpeedBoost,
    detectPayNSprayShopOcr: detectPayNSprayShopOcr,
    detectPassengerSeatOcr: detectPassengerSeatOcr,
    detectDamagedEngineOcr: detectDamagedEngineOcr,
    detectDestroyedEngineOcr: detectDestroyedEngineOcr,
    detectAntiTheftTrapCarOcr: detectAntiTheftTrapCarOcr,
    detectHostileNpcCombatOcr: detectHostileNpcCombatOcr,
    detectKnockdownStandUpOcr: detectKnockdownStandUpOcr,
    detectEonAutonomousEvOcr: detectEonAutonomousEvOcr,
    detectBicycleOcr: detectBicycleOcr,
    detectRcDroneVanOcr: detectRcDroneVanOcr,
    isFalseMenuInLiveDriving: isFalseMenuInLiveDriving,
    detectSmartphoneOcr: detectSmartphoneOcr,
    detectKeyClonePromptOcr: detectKeyClonePromptOcr,
    detectPauseOrMapMenuOcr: detectPauseOrMapMenuOcr,
    detectMainPauseMenuOcr: detectMainPauseMenuOcr,
    detectPhotoModeOcr: detectPhotoModeOcr,
    isPauseOrMapVerifiedForDpadUp: isPauseOrMapVerifiedForDpadUp,
    readPersonalCarMinimap: readPersonalCarMinimap,
    hasLivePayNSprayHudBanner: hasLivePayNSprayHudBanner,
    isPersonalCarSpoofingGps: isPersonalCarSpoofingGps,
    inspectEgoVehicleClass: inspectEgoVehicleClass,
    MIN_SELL_BRANCH_MILES: MIN_SELL_BRANCH_MILES,
    MAX_PREFERRED_SELL_BRANCH_MILES: MAX_PREFERRED_SELL_BRANCH_MILES,
    parsePayNSprayDistanceMiles: parsePayNSprayDistanceMiles,
    detectHudNearTurnInstruction: detectHudNearTurnInstruction,
    inspectPayNSprayMapCardOcr: inspectPayNSprayMapCardOcr,
    readMinimapGeoShield: readMinimapGeoShield,
    canBrakeForward: canBrakeForward,
    isEgoStuckFrame: isEgoStuckFrame,
    isWallWedgeFrame: isWallWedgeFrame,
    canProbeSwitchSeat: canProbeSwitchSeat,
    isOnFootDoorPromptVisible: isOnFootDoorPromptVisible,
  };
})();
