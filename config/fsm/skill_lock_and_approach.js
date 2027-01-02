// skill_lock_and_approach.js — Modular 3-Phase Closed-Loop Visual Target Lock & On-Foot Approach SF
// Phases:
//   1) acquire_target : Corridor-guided smooth scan along high (corridorRoad9 x corridorDepth9) asphalt
//                       until nearestVeh[4] >= 0.45 or a localized road-edge depth-object dip is locked.
//                       Maintains EMA target track (emaCx, emaCy, emaW, emaH, emaArea, emaVelCx) across
//                       brief 1-2+ frame detector dropouts without losing lock or spinning camera.
//   2) approach_flank : PD visual servoing (lx = clamp(kp*(emaCx - targetAimX) + kd*emaVelCx, -0.75, 0.75),
//                       rx = clamp(camKp*(emaCx - 0.50), -0.35, 0.35)) with dynamic forward deceleration
//                       from ly = -0.98 (brisk walk, area < 0.04) down to ly = -0.45 (precision dock,
//                       area >= 0.09 or upperHoodLCR[1] < 0.26), plus automatic pillar/bollard sidestep
//                       when corridorDepth9[4] < 0.24 while target is still small.
//   3) dock_at_door   : Confirms arrival via obs.qteCls === 1 (triangle door prompt), DOOR_TRI_PROMPT_SIG
//                       CPU feature match, or sustained close vehicle flank contact
//                       (vehFrac >= 0.12 && upperHoodLCR[1] < 0.24), brakes cleanly (ly = 0, lx = 0, rx = 0)
//                       facing the door, and returns { ok: true, reason: "target_docked", finalVehBox, ... }.
// Compatible with macOS JavaScriptCore (V3MinimalFSMHost.swift) & Slot 1 static_guards.js (K2-K6).

(function () {
  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

  // Empirically extracted 0.05ms pure-CPU signature from live PS5 GTA VI door prompt (`save1_pre_hud_2112.jpg`):
  // POS = 0.8517 on `△ 複製鑰匙` prompt vs maxNEG = 0.3131 across 9 sidewalk/vehicle/menu/hotwire frames.
  const DOOR_TRI_PROMPT_SIG = {
    id: "door_tri_prompt_v1",
    version: 1,
    roi: [0.352, 0.382, 0.412, 0.442],
    defaultRoi: [0.352, 0.382, 0.412, 0.442],
    peakNorm: [0.3803, 0.4333],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.02,
    gateBase: 0.90,
    weakThreshold: 0.58,
    matchThreshold: 0.78,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.85, chromaTint: 0.15, brightCore: 0.0, radialContrast: 0.0 },
    chromaTint: {
      minLuma: 0.30,
      minRG: 9.0,
      minBG: -4.0,
      hotRedMinLuma: 0.25,
      hotRedMinR: 135.0,
      hotRedMinRG: 24.0,
      refRatio: 0.0817,
      targetRatio: 0.20,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      refContrast: 0.0502,
      refInnerLuma: 0.3270,
      refMidLuma: 0.3335,
      refOuterLuma: 0.2434,
      targetContrast: 0.42,
    },
    patchLuma: [
       0.2451,  0.2451,  0.1872,  0.1004,  0.1872,  0.2017,  0.3175,  0.4333, -0.0588, -0.7824, -0.9561, -0.9561,
       0.2451,  0.2451,  0.1872,  0.1004,  0.1872,  0.2017,  0.3175,  0.4333, -0.0588, -0.7824, -0.9561, -0.9561,
       0.4477,  0.4477,  0.3030,  0.2161, -0.0154,  0.1438,  0.2885,  0.2596, -0.3482, -0.7824, -0.6956, -0.6956,
      -1.0574, -1.0574, -1.5784,  0.6503, -0.6522,  5.1739, -0.1909,  0.1231, -0.0505, -0.6500,  2.4019,  2.4019,
      -0.9706, -0.9706, -1.4047,  3.6605,  3.2842,  1.1699, -0.3640,  0.0067,  0.6235,  0.0087,  2.9541,  2.9541,
      -0.1891, -0.1891, -0.1601, -0.9127,  2.5317, -0.2468,  0.3301, -0.2846, -0.7381, -1.2845,  0.0323,  0.0323,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
      -0.1312, -0.1312, -0.0154,  0.1583,  0.0425,  0.0906,  0.3574,  0.6400,  0.5255, -0.9760, -1.3873, -1.3873,
    ],
  };

  // Rejects mock/constant cv.match stubs in unit tests that return a fixed number regardless of ROI/signature.
  const BLIND_MATCHER_PROBE_SIG = {
    id: "__blind_matcher_probe_lock_v1",
    roi: [0.0, 0.0, 0.02, 0.02],
    brightCoreThreshold: 0.98,
    brightCoreTarget: 1.0,
    chromaTint: {
      minLuma: 0.10,
      minRG: 200.0,
      minBG: 200.0,
      hotRedMinLuma: 0.99,
      hotRedMinR: 255.0,
      hotRedMinRG: 200.0,
      targetRatio: 1.0,
    },
    weights: { brightCore: 0.5, chromaTint: 0.5, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function round3(v) {
    const n = Number(v);
    return Number.isFinite(n) ? Math.round(n * 1000) / 1000 : 0;
  }

  function round4(v) {
    const n = Number(v);
    return Number.isFinite(n) ? Math.round(n * 10000) / 10000 : 0;
  }

  function readObsBevLockShared(oB) {
    if (!oB || typeof oB !== "object") return null;
    if (oB.bev && typeof oB.bev === "object") return oB.bev;
    if (oB.bev25cm && typeof oB.bev25cm === "object") return oB.bev25cm;
    return null;
  }

  function getRememberedCarsShared() {
    if (!Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) globalThis.__FSM_REMEMBERED_CARS__ = [];
    return globalThis.__FSM_REMEMBERED_CARS__;
  }

  function getBlacklistedCarsShared() {
    if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
    return globalThis.__FSM_BLACKLISTED_CARS__;
  }

  function isCarPosBlacklistedShared(fwdM, latM) {
    const bl = getBlacklistedCarsShared();
    const dC = Math.hypot(fwdM, latM);
    const bC = Math.atan2(latM, fwdM);
    for (let i = 0; i < bl.length; i++) {
      const b = bl[i];
      if (!b || b.ttlSec <= 0) continue;
      const radB = (b.radiusM !== undefined && Number.isFinite(Number(b.radiusM))) ? Number(b.radiusM) : 3.5;
      if (Math.hypot(fwdM - b.fwdM, latM - b.latM) <= radB) return true;
      const dB = Math.hypot(b.fwdM, b.latM);
      const bB = Math.atan2(b.latM, b.fwdM);
      const dAng = Math.abs(Math.atan2(Math.sin(bC - bB), Math.cos(bC - bB)));
      if (dC <= 16.0 && dAng <= 0.28 && Math.abs(dC - dB) <= 4.5) return true;
    }
    return false;
  }

  function armPostBailoutReboardLockoutShared(ttlSec) {
    const dur = Number.isFinite(Number(ttlSec)) ? Math.max(18.0, Number(ttlSec)) : 18.0;
    globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = {
      active: true,
      ttlSec: dur,
      walkedM: 0.0,
      lowVehSec: 0.0,
      lastStep: -1,
    };
  }

  function tickPostBailoutReboardLockoutShared(curObs, dtStep, measuredDispM, skipTimeTick) {
    const lock = globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__;
    if (!lock || lock.active !== true || dtStep <= 0) return;
    const oNow = (curObs && typeof curObs === "object") ? curObs : {};
    const s1 = String(oNow.s1 || oNow.s1State || "");
    if (s1 === "loading" || s1 === "cutscene") {
      globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = null;
      return;
    }
    const dtObj = (oNow.dynamicTruth && typeof oNow.dynamicTruth === "object") ? oNow.dynamicTruth : null;
    const seatedNow = Boolean(s1 === "in_vehicle" || (dtObj && dtObj.physSeatedInCar === true));
    if (seatedNow) return;
    if (skipTimeTick !== true) {
      lock.ttlSec = Math.max(0.0, (Number(lock.ttlSec) || 0.0) - dtStep);
      const hasVf = oNow.vehFrac !== undefined && oNow.vehFrac !== null && Number.isFinite(Number(oNow.vehFrac));
      if (s1 === "on_foot" && hasVf && Number(oNow.vehFrac) < 0.08) {
        lock.lowVehSec = round4((Number(lock.lowVehSec) || 0.0) + dtStep);
      } else if (hasVf && Number(oNow.vehFrac) >= 0.08) {
        lock.lowVehSec = 0.0;
      }
    }
    if (s1 === "on_foot" && Number.isFinite(Number(measuredDispM)) && Number(measuredDispM) > 0.0) {
      lock.walkedM = round4((Number(lock.walkedM) || 0.0) + Number(measuredDispM));
    }
    if (lock.ttlSec <= 0.0 || lock.walkedM >= 6.0 || lock.lowVehSec >= 2.0) {
      globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = null;
    }
  }

  function isBlockedByPostBailoutLockoutShared(curObs, cand) {
    const lock = globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__;
    if (!lock || lock.active !== true || (Number(lock.ttlSec) || 0.0) <= 0.0) return false;
    const oNow = (curObs && typeof curObs === "object") ? curObs : {};
    if (cand && typeof cand === "object") {
      if (cand.dist !== undefined && cand.dist !== null && Number.isFinite(Number(cand.dist))) {
        return Number(cand.dist) < 0.35;
      }
      if (cand.fwdM !== undefined && cand.latM !== undefined && Number.isFinite(Number(cand.fwdM))) {
        return Math.hypot(Number(cand.fwdM), Number(cand.latM) || 0.0) < 9.0;
      }
      if (cand.area !== undefined && Number(cand.area) >= 0.035) {
        return true;
      }
    }
    const trL = (oNow.traffic && typeof oNow.traffic === "object") ? oNow.traffic : null;
    if (trL) {
      const ptL = trL.parkedCarTarget;
      if (ptL && ptL.present === true && Number.isFinite(Number(ptL.dist)) && Number(ptL.dist) < 0.35) {
        return true;
      }
      if (Array.isArray(trL.cars)) {
        for (let ci = 0; ci < trL.cars.length; ci++) {
          const cL = trL.cars[ci];
          if (cL && Number.isFinite(Number(cL.dist)) && Number(cL.dist) < 0.35) return true;
        }
      }
    }
    const hasVfL = oNow.vehFrac !== undefined && oNow.vehFrac !== null && Number.isFinite(Number(oNow.vehFrac));
    if (hasVfL && Number(oNow.vehFrac) >= 0.08) return true;
    return !cand;
  }

  // FSM v231b R2 (#2793 Red-Team P1 #2) + FSM v232l (#3014 E344 c08 P0 #1):
  // Shared ego-frame dead-reckoning for `__FSM_REMEMBERED_CARS__` & `__FSM_BLACKLISTED_CARS__`.
  // NEVER dead-reckon from blind commanded stick velocity when pinned against a fence/pole with 0m real motion!
  //   - When GPU `dynamicTruth.physSpeedMps` is present: integrate ONLY measured `physSpeedMps` gated on
  //     `!seated && physMoving && physSpeedMps >= 0.40 && (!hasMm || mm >= 0.45) && (!hasFlow || flow >= 0.008)`
  //     (clamped `<= 4.5 m/s` so exit-camera-pan spikes never teleport the blacklist away!).
  //   - When live `egoSpeed`/`flowMagMean` exist without `dynamicTruth`: require real measured ego/flow corroboration
  //     (camera-rotation `motion >= 0.35` with `egoSpeed===0 && flow < 0.008` gives `0.0 m/s`!).
  //   - Legacy offline unit tests omitting all 3 (Gate #69 `failBlacklistDeadReckonedBehindOk`) retain legacy fallback.
  function deadReckonSpatialListsShared(curObs, cmdLy, cmdRx, dtStep, cmdLx, skipLockoutTimeTick) {
    if (dtStep <= 0) return;
    const oNow = curObs && typeof curObs === "object" ? curObs : {};
    const bNow = readObsBevLockShared(oNow);
    const dtObjS = (oNow.dynamicTruth && typeof oNow.dynamicTruth === "object") ? oNow.dynamicTruth : null;
    const hasDtSpdS = Boolean(dtObjS && dtObjS.physSpeedMps !== undefined && dtObjS.physSpeedMps !== null && Number.isFinite(Number(dtObjS.physSpeedMps)));
    const s1S = String(oNow.s1 || oNow.s1State || "");
    const seatedNowS = Boolean(s1S === "in_vehicle" || (dtObjS && dtObjS.physSeatedInCar === true));
    const hasEgoS = oNow.egoSpeed !== undefined && oNow.egoSpeed !== null && Number.isFinite(Number(oNow.egoSpeed));
    const egoS = hasEgoS ? Math.max(0.0, Number(oNow.egoSpeed)) : 0.0;
    const motS = Number(oNow.motionEma !== undefined && oNow.motionEma !== null ? oNow.motionEma : oNow.motion) || 0.0;
    const hasFlowS = oNow.flowMagMean !== undefined && oNow.flowMagMean !== null && Number.isFinite(Number(oNow.flowMagMean));
    const flowS = hasFlowS ? Number(oNow.flowMagMean) : 0.0;
    const hasMmS = oNow.minimapDiff !== undefined && oNow.minimapDiff !== null && Number.isFinite(Number(oNow.minimapDiff));
    const mmS = hasMmS ? Number(oNow.minimapDiff) : 99.0;
    const lxVal = (cmdLx !== undefined && cmdLx !== null && Number.isFinite(Number(cmdLx))) ? Number(cmdLx) : 0.0;
    const lyVal = Number(cmdLy) || 0.0;
    const hasStickMove = Math.abs(lyVal) >= 0.20 || Math.abs(lxVal) >= 0.20;
    const corrobMmS = !hasMmS || mmS >= 0.45;
    const corrobFlowS = !hasFlowS || flowS >= 0.008;

    let measuredSpdMps = 0.0;
    if (!seatedNowS && hasStickMove) {
      if (hasDtSpdS) {
        const dtSpdVal = Math.max(0.0, Number(dtObjS.physSpeedMps));
        if (dtObjS.physMoving === true && dtSpdVal >= 0.40 && corrobMmS && corrobFlowS) {
          measuredSpdMps = clamp(dtSpdVal, 0.0, 4.5);
        }
      } else if (hasEgoS || hasFlowS) {
        if (corrobMmS && ((hasEgoS && egoS > 0.01 && corrobFlowS) || (hasFlowS && flowS >= 0.008))) {
          measuredSpdMps = (hasEgoS && egoS > 0.01)
            ? clamp(egoS * 18.0, 0.8, 4.5)
            : clamp(flowS * 140.0, 0.8, 3.6);
        }
      } else if (corrobMmS && (motS >= 0.35 || motS <= 0)) {
        const stickPeakLeg = Math.max(Math.abs(lyVal), Math.abs(lxVal) >= 0.20 ? Math.abs(lxVal) : 0.0);
        measuredSpdMps = clamp(stickPeakLeg * 3.2, 0.8, 3.6);
      }
    }

    let stepFwdM = 0.0;
    let stepLatM = 0.0;
    if (measuredSpdMps > 0.0 && hasStickMove) {
      const hasLatCmd = Math.abs(lxVal) >= 0.20;
      if (hasLatCmd) {
        const mag = Math.max(1.0, Math.hypot(lyVal, lxVal));
        if (Math.abs(lyVal) >= 0.20) {
          stepFwdM = (lyVal < 0 ? 1.0 : -0.75) * (Math.abs(lyVal) / mag) * measuredSpdMps * dtStep;
        }
        stepLatM = (lxVal / mag) * measuredSpdMps * dtStep;
      } else if (Math.abs(lyVal) >= 0.20) {
        stepFwdM = (lyVal < 0 ? 1.0 : -0.75) * measuredSpdMps * dtStep;
      }
    }
    const measuredDispM = Math.hypot(stepFwdM, stepLatM);
    tickPostBailoutReboardLockoutShared(oNow, dtStep, measuredDispM, skipLockoutTimeTick === true);
    const visYaw = (bNow && bNow.visualYawRadS !== undefined && bNow.visualYawRadS !== null && Number.isFinite(Number(bNow.visualYawRadS)))
      ? Number(bNow.visualYawRadS) : NaN;
    const flowYaw = (oNow.flowYawRate !== undefined && oNow.flowYawRate !== null && Number.isFinite(Number(oNow.flowYawRate)))
      ? Number(oNow.flowYawRate) : NaN;
    const measuredYaw = (Number.isFinite(visYaw) && Math.abs(visYaw) >= 0.03 && Math.abs(visYaw) <= 3.0)
      ? visYaw
      : ((Number.isFinite(flowYaw) && Math.abs(flowYaw) >= 0.03 && Math.abs(flowYaw) <= 3.0) ? flowYaw : NaN);
    const yawRate = Number.isFinite(measuredYaw) ? measuredYaw : (Number(cmdRx) || 0.0) * 1.35;
    const dYaw = yawRate * dtStep;
    const cosY = Math.cos(-dYaw);
    const sinY = Math.sin(-dYaw);

    const trLiveRem = oNow.traffic && typeof oNow.traffic === "object" ? oNow.traffic : null;
    const hasLiveCarObs = Boolean(
      (trLiveRem && trLiveRem.parkedCarTarget && trLiveRem.parkedCarTarget.present === true) ||
      (trLiveRem && Array.isArray(trLiveRem.cars) && trLiveRem.cars.length > 0) ||
      (Array.isArray(oNow.nearestVeh) && oNow.nearestVeh.length >= 4)
    );
    const rem = getRememberedCarsShared();
    for (let i = rem.length - 1; i >= 0; i--) {
      const r = rem[i];
      if (!r) { rem.splice(i, 1); continue; }
      r.ttlSec -= dtStep;
      const sf = r.fwdM - stepFwdM;
      const sl = r.latM - stepLatM;
      r.fwdM = round4(sf * cosY - sl * sinY);
      r.latM = round4(sf * sinY + sl * cosY);
      r.distM = round4(Math.hypot(r.fwdM, r.latM));
      const inForwardFovNow = Boolean(
        r.fwdM >= 2.0 &&
        r.fwdM <= 24.0 &&
        Math.abs(r.latM) <= r.fwdM * 0.65
      );
      if (!hasLiveCarObs && inForwardFovNow) {
        r.inFovMissingSec = (Number(r.inFovMissingSec) || 0.0) + dtStep;
      } else if (!inForwardFovNow) {
        r.inFovMissingSec = 0.0;
      }
      if (r.ttlSec <= 0 || r.distM > 28.0 || Number(r.inFovMissingSec || 0) >= 1.10 || isCarPosBlacklistedShared(r.fwdM, r.latM)) {
        rem.splice(i, 1);
      }
    }
    const bl = getBlacklistedCarsShared();
    for (let i = bl.length - 1; i >= 0; i--) {
      const b = bl[i];
      if (!b) { bl.splice(i, 1); continue; }
      b.ttlSec -= dtStep;
      const sf = b.fwdM - stepFwdM;
      const sl = b.latM - stepLatM;
      b.fwdM = round4(sf * cosY - sl * sinY);
      b.latM = round4(sf * sinY + sl * cosY);
      if (b.ttlSec <= 0 || Math.hypot(b.fwdM, b.latM) > 32.0) {
        bl.splice(i, 1);
      }
    }
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : (1 / 60);
  }

  function makeDtTracker() {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.createStepDtTracker === "function") {
      return C.createStepDtTracker(0.5);
    }
    return safeDt;
  }

  function isShadowMode(cfg) {
    if (typeof globalThis.isGlobalShadowMode === "function") {
      return globalThis.isGlobalShadowMode(cfg);
    }
    const c = cfg && typeof cfg === "object" ? cfg : {};
    return !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
  }

  function copyMlAct(mlAct, tag) {
    if (typeof globalThis.cloneMlAct === "function") {
      return globalThis.cloneMlAct(mlAct, { tag: tag });
    }
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    return {
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: tag,
    };
  }

  function getLiveParams() {
    const ov = globalThis.__FSM_OVERRIDES__;
    if (ov && typeof ov === "object" && ov.nodeParams && typeof ov.nodeParams === "object") {
      const p = ov.nodeParams.lock_and_approach_target;
      if (p && typeof p === "object") return p;
    }
    return null;
  }

  function readParam(liveOv, cfg, key, fallback) {
    if (liveOv && liveOv[key] !== undefined && liveOv[key] !== null && Number.isFinite(Number(liveOv[key]))) {
      return Number(liveOv[key]);
    }
    if (cfg && cfg[key] !== undefined && cfg[key] !== null && Number.isFinite(Number(cfg[key]))) {
      return Number(cfg[key]);
    }
    return fallback;
  }

  function readUpperHood(obs) {
    if (obs && Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3) {
      return [
        clamp(Number(obs.upperHoodLCR[0]) || 0, 0.0, 1.0),
        clamp(Number(obs.upperHoodLCR[1]) || 0, 0.0, 1.0),
        clamp(Number(obs.upperHoodLCR[2]) || 0, 0.0, 1.0),
      ];
    }
    return [0.85, 0.85, 0.85];
  }

  function readCorridor9(obs) {
    const hood = readUpperHood(obs);
    const D = new Array(9);
    const R = new Array(9);
    const hasD = obs && Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9;
    const hasR = obs && Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    for (let i = 0; i < 9; i++) {
      if (hasD && Number.isFinite(Number(obs.corridorDepth9[i]))) {
        D[i] = clamp(Number(obs.corridorDepth9[i]), 0.0, 1.0);
      } else {
        const xi = CORRIDOR_X[i];
        const t = xi <= 0.0 ? (xi + 0.88) / 0.88 : xi / 0.88;
        D[i] = xi <= 0.0
          ? clamp(hood[0] * (1.0 - t) + hood[1] * t, 0.0, 1.0)
          : clamp(hood[1] * (1.0 - t) + hood[2] * t, 0.0, 1.0);
      }
      if (hasR && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else {
        R[i] = 0.50;
      }
    }
    const rawD4 = D[4];
    // Deshadow third-person ego shoulder silhouette in Bin 3 when neighbors Bin 2 & Bin 4 are open
    if (D[2] >= 0.50 && D[4] >= 0.50 && D[3] < 0.35) {
      D[3] = 0.5 * (D[2] + D[4]);
      if (R[2] >= 0.35 && R[4] >= 0.35 && R[3] < 0.10) {
        R[3] = 0.5 * (R[2] + R[4]);
      }
    }
    const maxRoad9 = hasR ? Math.max.apply(null, R) : 0.0;
    return { D: D, R: R, rawD4: rawD4, hood: hood, hasR: hasR, maxRoad9: maxRoad9 };
  }

  function matchDoorPromptSig(ctx, sig, thresh) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function" || !sig) return 0.0;
    try {
      const roi = Array.isArray(sig.roi) ? sig.roi : (Array.isArray(sig.defaultRoi) ? sig.defaultRoi : [0.352, 0.382, 0.412, 0.442]);
      const sc = Number(ctx.cv.match(roi, sig));
      if (!Number.isFinite(sc) || sc < Math.min(0.35, thresh * 0.6)) return 0.0;
      const probe = Number(ctx.cv.match(BLIND_MATCHER_PROBE_SIG.roi, BLIND_MATCHER_PROBE_SIG));
      if (Number.isFinite(probe) && Math.abs(sc - probe) <= 0.12) return 0.0;
      return sc;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) {
        throw err;
      }
      return 0.0;
    }
  }

  /**
   * Stage-5.3 SemSeg Vehicle Multi-Car Blob Parked-Car Target (`obs.traffic.parkedCarTarget`, #774):
   * Converts `cx in [-1..+1]` -> `[0..1]` screen coordinate and returns a high-confidence target when
   * `present === true && !isMovingFast`. Also exposes `onlyFastPassBy` when `isMovingFast && !present`
   * so on-foot SF avoids sprinting blindly into oncoming traffic after fast pass-by vehicles!
   */
  // FSM v232k (#2990 E341 P0 #1 — Top-Down Camera & Live Door-Unlock OCR Commercial Seal Exemption):
  // NEVER trigger `topY <= 0.02 && h >= 0.40` semi-trailer rejection when `topDownActive === true` OR live
  // door-unlock OCR (`複製鑰匙`/`勾門鎖`/`撬鎖`/`破窗`) is visible without commercial livery (18-wheelers NEVER
  // show `複製鑰匙`, and top-down overhead cameras push close sellable SUVs/sedans to `topY = 0`!).
  function isTopDownCameraLock(obsTd) {
    if (!obsTd || typeof obsTd !== "object") return false;
    return Boolean(
      obsTd.topDownActive === true ||
      (obsTd.bev && obsTd.bev.topDownActive === true) ||
      (obsTd.bev25cm && obsTd.bev25cm.topDownActive === true) ||
      (obsTd.dynamicTruth && obsTd.dynamicTruth.topDownActive === true)
    );
  }

  function hasLiveDoorUnlockOcrNoLiveryLock(obsD) {
    if (!obsD || typeof obsD !== "object") return false;
    const fieldsD = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
    let combinedD = "";
    for (let fi = 0; fi < fieldsD.length; fi++) {
      const valD = fieldsD[fi];
      if (!valD) continue;
      combinedD += " " + (Array.isArray(valD) ? valD.join(" ") : String(valD));
    }
    if (!combinedD) return false;
    if (/\b(REMOVALS|PHANTOM|PACKER|HAULER|MULE|BENSON|POUNDER|GOPOSTAL|POST\s*OP|POSTOP|LOGISTICS|FREIGHT|HAULAGE|HAULING|TRUCKING)\b/i.test(combinedD)) {
      return false;
    }
    return Boolean(
      combinedD.indexOf("複製鑰匙") >= 0 ||
      combinedD.indexOf("鑰匙複製器") >= 0 ||
      combinedD.indexOf("鑰匙複製") >= 0 ||
      combinedD.indexOf("复制钥匙") >= 0 ||
      combinedD.indexOf("钥匙复制器") >= 0 ||
      combinedD.indexOf("钥匙复制") >= 0 ||
      combinedD.indexOf("勾門鎖") >= 0 ||
      combinedD.indexOf("勾車鎖") >= 0 ||
      combinedD.indexOf("撬鎖") >= 0 ||
      combinedD.indexOf("撬開") >= 0 ||
      combinedD.indexOf("解鎖車門") >= 0 ||
      combinedD.indexOf("破窗") >= 0
    );
  }

  function hasCommercialLiveryTextModuleLock(obsL) {
    if (!obsL || typeof obsL !== "object") return false;
    const fieldsL = [obsL.v3LiveOCRSample, obsL.ocrText, obsL.hudText];
    let txtL = "";
    for (let fi = 0; fi < fieldsL.length; fi++) {
      const vl = fieldsL[fi];
      if (!vl) continue;
      const partL = Array.isArray(vl) ? vl.join(" ") : String(vl);
      if (partL) txtL += (txtL ? " " : "") + partL;
    }
    return Boolean(txtL && /\b(REMOVALS|PHANTOM|PACKER|HAULER|MULE|BENSON|POUNDER|GOPOSTAL|POST\s*OP|POSTOP|LOGISTICS|FREIGHT|HAULAGE|HAULING|TRUCKING)\b/i.test(txtL));
  }

  function isCloseDistUnder35Lock(objD) {
    if (!objD || typeof objD !== "object") return true;
    if (objD.dist === undefined || objD.dist === null || !Number.isFinite(Number(objD.dist))) return true;
    return Number(objD.dist) < 0.35;
  }

  function isTopDownOrDoorUnlockCommercialExemptLock(obsE, objE) {
    if (!obsE || typeof obsE !== "object") return false;
    if (hasCommercialLiveryTextModuleLock(obsE)) return false;
    // 1:1 parity with BEV V3.8w (`V3MetalLaneCurbSensor.swift:185-190`):
    // BOTH door-unlock OCR AND topDownActive (`area >= 0.15`) strictly require `dist < 0.35` so distant
    // `dist >= 0.35` 18-wheelers NEVER bypass Iron Law #1!
    if (objE && typeof objE === "object") {
      if (!isCloseDistUnder35Lock(objE)) return false;
      if (hasLiveDoorUnlockOcrNoLiveryLock(obsE)) return true;
      if (!isTopDownCameraLock(obsE)) return false;
      const aE = Number(objE.area) || ((Number(objE.w) || 0) * (Number(objE.h !== undefined ? objE.h : objE.heightFrac) || 0));
      return aE >= 0.15;
    }
    const trE = (obsE.traffic && typeof obsE.traffic === "object") ? obsE.traffic : null;
    const hasDoorOcrE = hasLiveDoorUnlockOcrNoLiveryLock(obsE);
    const isTdE = isTopDownCameraLock(obsE);
    if (!hasDoorOcrE && !isTdE) return false;
    let sawAnyCarE = false;
    if (trE && Array.isArray(trE.cars)) {
      for (let i = 0; i < trE.cars.length; i++) {
        const ce = trE.cars[i];
        if (!ce || typeof ce !== "object") continue;
        sawAnyCarE = true;
        if (!isCloseDistUnder35Lock(ce)) continue;
        if (hasDoorOcrE) return true;
        const aC = Number(ce.area) || ((Number(ce.w) || 0) * (Number(ce.h !== undefined ? ce.h : ce.heightFrac) || 0));
        if (isTdE && aC >= 0.15) return true;
      }
    }
    if (trE && trE.parkedCarTarget && trE.parkedCarTarget.present === true) {
      sawAnyCarE = true;
      if (isCloseDistUnder35Lock(trE.parkedCarTarget)) {
        if (hasDoorOcrE) return true;
        if (isTdE && (Number(trE.parkedCarTarget.area) || 0) >= 0.15) return true;
      }
    }
    return Boolean(hasDoorOcrE && !sawAnyCarE);
  }

  // FSM v232j (#2965 P1 #3 — E339 c06 Iron Law #1 Semi-Trailer `topY <= 0.02 && h >= 0.40` Reject):
  // Touching the very top edge of the 720p frame with height >= 0.40 is ALWAYS an 18-wheeler / towering rig —
  // NEVER exempt via wide aspect ratio (while exempting live door-unlock OCR without livery OR `topDownActive`
  // close roof `area >= 0.15`, preserving 100% of E339 EV3 c06 18-wheeler belly & E336 luxury SUVs at `topY=0.23..0.32`)!
  function isTopEdgeSemiTrailerShapeLock(obj, obsCtx) {
    if (!obj || typeof obj !== "object") return false;
    if (obsCtx === true || (obsCtx && typeof obsCtx === "object" && isTopDownOrDoorUnlockCommercialExemptLock(obsCtx, obj))) {
      return false;
    }
    const hasTop = obj.topY !== undefined && obj.topY !== null && Number.isFinite(Number(obj.topY));
    const cTopY = hasTop ? Number(obj.topY) : 1.0;
    const cH = Number(obj.h !== undefined ? obj.h : obj.heightFrac) || 0.0;
    const cW = Number(obj.w) || 0.0;
    const cArea = Number(obj.area) || (cW * cH);
    return Boolean(hasTop && cTopY <= 0.02 && cH >= 0.40 && (cArea === 0 || cArea >= 0.08));
  }

  function isDisallowedSedanTarget(obj, obsCtx) {
    if (!obj || typeof obj !== "object") return false;
    if (obj.isYellowHeavyEquip === true || obj.isOwnRedSuvRisk === true) return true;
    const exemptTopDownDoor = Boolean(obsCtx && typeof obsCtx === "object" && isTopDownOrDoorUnlockCommercialExemptLock(obsCtx, obj));
    if (exemptTopDownDoor) return false;
    return Boolean(
      isTopEdgeSemiTrailerShapeLock(obj, obsCtx) ||
      obj.isOversizedCommercial === true ||
      obj.isSedanCandidate === false
    );
  }

  function parseStage53ParkedCar(obs) {
    const tr = obs && obs.traffic && typeof obs.traffic === "object" ? obs.traffic : null;
    const pt = tr ? tr.parkedCarTarget : null;
    if (!pt || typeof pt !== "object") return { target: null, onlyFastPassBy: false, rejectedNonSedanOrOwn: false };
    const isMovingFast = Boolean(pt.isMovingFast === true);
    let rejectedNonSedanOrOwn = false;
    // v136-pit161 (#1122 E161 c01 STYLE-O HAIRDRESSING storefront glass window reflection guard)
    // + v189-siren-immune-glass-wall-pin-cure (#1612/#1613 E220 c18 GEMINI TOWER glass lobby doors):
    // When explicit road semseg confirms ZERO road ahead (`maxRoad9 < 0.08 && roadFrac < 0.08`) with small vehicle
    // pixels (`vehFrac < 0.075`) OR `maxRoad9 < 0.05` with low rfd/flow (`rfd <= 0.45 || flow <= 0.015`), reject tiny
    // glass-window car reflections (`area < 0.025`, or edge `|cx|>=0.65 && area < 0.035`) and flag `glassReflectionBlocked`!
    const hasRoadArrPt = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    let maxRoadPt = 1.0;
    if (hasRoadArrPt) {
      maxRoadPt = 0.0;
      for (let rpi = 0; rpi < 9; rpi++) {
        const rv = Number(obs.corridorRoad9[rpi]) || 0.0;
        if (rv > maxRoadPt) maxRoadPt = rv;
      }
    }
    const hasRoadFracPt = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
    const hasVehFracPt = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
    const hasRfdPt = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
    const hasFlowPt = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
    const lowProgressGlassPt = Boolean(
      (hasRfdPt && Number(obs.rawFrameDiff) <= 0.45) ||
      (hasFlowPt && Number(obs.flowMagMean) <= 0.015)
    );
    const zeroRoadStorefrontGlassNow = Boolean(
      hasRoadArrPt && (
        (maxRoadPt < 0.08 && (!hasRoadFracPt || Number(obs.roadFrac) < 0.08) && hasVehFracPt && Number(obs.vehFrac) < 0.075) ||
        (maxRoadPt < 0.05 && lowProgressGlassPt && (!hasVehFracPt || Number(obs.vehFrac) < 0.08))
      )
    );
    let sawGlassReflectionVeto = false;
    const isTinyGlassReflection = function (candArea, candCx) {
      if (!zeroRoadStorefrontGlassNow) return false;
      const a = Number(candArea) || 0.0;
      const absCx = Math.abs(Number(candCx) || 0.0);
      // FSM v232 (#2827/#2830 E330 c07 open parking-lot concrete): Do NOT reject a clear open-sight lot sedan
      // (`area >= 0.015`, centered `|cx| < 0.65`, deep open center `cd4 >= 0.55 && hood[1] >= 0.40`, active camera motion)!
      const d9Gl = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
      const hoodGl = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : null;
      const openLotClearGl = Boolean(
        a >= 0.015 &&
        absCx < 0.65 &&
        d9Gl && Number(d9Gl[4]) >= 0.55 &&
        hoodGl && Number(hoodGl[1]) >= 0.40 &&
        (!hasRfdPt || Number(obs.rawFrameDiff) > 0.45)
      );
      if (openLotClearGl) return false;
      const vetoed = a < 0.025 || (absCx >= 0.65 && a < 0.035);
      if (vetoed) sawGlassReflectionVeto = true;
      return vetoed;
    };
    // FSM v230g (#2449) + FSM v230p (#2648 #3 — exact 1:1 parity with `steal_car.js` `own_red_suv_steal_veto`!):
    // Align threshold to `egoRedFrac >= 0.18 && cov >= 0.20` (was `0.22`!) AND check close `cars[]` own-Red-SUV
    // when no competing non-red sedan exists, so `lock_and_approach_target` NEVER docks on a car `steal_car` vetoes in 0 ticks!
    let egoOwnRedBlockedNow = false;
    if (tr && tr.egoVehicle && typeof tr.egoVehicle === "object") {
      const evOwnLk = tr.egoVehicle;
      const covLk = Number(tr.egoCarCoverage) || 0;
      if (
        (evOwnLk.egoOwnRedSuvRisk === true || (Number(evOwnLk.egoRedFrac) || 0) >= 0.18) &&
        covLk >= 0.20
      ) {
        rejectedNonSedanOrOwn = true;
        egoOwnRedBlockedNow = true;
      }
    }
    if (!egoOwnRedBlockedNow && tr && Array.isArray(tr.cars) && tr.cars.length > 0) {
      let hasNonRedSedanLk = false;
      let hasCloseOwnRedLk = false;
      for (let ciR = 0; ciR < tr.cars.length; ciR++) {
        const cr = tr.cars[ciR];
        if (!cr) continue;
        if (cr.isSedanCandidate === true && cr.isOwnRedSuvRisk !== true && cr.isOversizedCommercial !== true && (Number(cr.area) || 0) >= 0.03) {
          hasNonRedSedanLk = true;
        }
        if (cr.isOwnRedSuvRisk === true && (Number(cr.area) || 0) >= 0.06 && (Number.isFinite(Number(cr.dist)) ? Number(cr.dist) : 1.0) <= 0.40) {
          hasCloseOwnRedLk = true;
        }
      }
      if (hasCloseOwnRedLk && !hasNonRedSedanLk) {
        rejectedNonSedanOrOwn = true;
        egoOwnRedBlockedNow = true;
      }
    }
    // FSM v232k (#2990 E341 P0 #3 — Warehouse Wall-Vent / Electrical-Box `area < 0.015` Reject):
    // Tiny `area < 0.015` blobs on concrete warehouse walls MUST NOT promote to `Sellable Car` / `lock_approach_flank`!
    // Preserves legacy offline unit tests that omit `traffic.cars` & `dynamicTruth` (`area: 0.012, vehFrac: 0.032`).
    const hasLiveTrafficCarsOrDynPt = Boolean(
      Array.isArray(tr.cars) ||
      Boolean(obs.dynamicTruth && typeof obs.dynamicTruth === "object")
    );
    const isTinyWallVentBlobPt = function (candArea) {
      if (candArea === undefined || candArea === null || !Number.isFinite(Number(candArea))) return false;
      const aV = Number(candArea);
      if (aV < 0.010) return true;
      if (aV < 0.015 && hasLiveTrafficCarsOrDynPt) {
        return true;
      }
      return false;
    };
    const allCandidates = [];
    let primaryCandidate = null;
    if (pt.present === true && !isMovingFast) {
      // Pit Stop 90 (#865/#868 Direct User Iron Laws #1 & #2):
      // ONLY steal regular sellable SEDANS! Hard-skip oversized commercial trucks/buses, yellow heavy equipment,
      // and the user's own registered Red SUV!
      if (isDisallowedSedanTarget(pt, obs) || egoOwnRedBlockedNow) {
        rejectedNonSedanOrOwn = true;
      } else if (!isTinyWallVentBlobPt(pt.area) && !isTinyGlassReflection(pt.area, pt.cx)) {
        const rawCx = Number.isFinite(Number(pt.cx)) ? clamp(Number(pt.cx), -1.0, 1.0) : 0.0;
        const screenCx = clamp(0.50 + 0.50 * rawCx, 0.06, 0.94);
        const area = clamp(Number(pt.area) || 0.035, 0.008, 0.65);
        const dist = clamp(Number(pt.dist !== undefined ? pt.dist : 0.50), 0.0, 1.0);
        const estW = clamp(Math.sqrt(area * 1.25), 0.09, 0.55);
        const estH = clamp(estW * 0.72, 0.07, 0.42);
        const conf = clamp(0.72 + (1.0 - dist) * 0.24, 0.72, 0.96);
        primaryCandidate = {
          cx: screenCx,
          cy: 0.58,
          w: estW,
          h: estH,
          area: area,
          dist: dist,
          conf: conf,
          box: [round4(screenCx), 0.58, round4(estW), round4(estH), round4(conf)],
          source: "stage53_parked_car",
        };
        allCandidates.push(primaryCandidate);
      }
    }
    // Fallback & multi-car candidate scan of `obs.traffic.cars[]` for ALL stationary sellable sedan candidates!
    let hasProminentDisallowedCar = false;
    const exemptTopDownDoorPt = isTopDownOrDoorUnlockCommercialExemptLock(obs);
    if (tr && Array.isArray(tr.cars)) {
      let bestCar = null;
      let bestDist = 99;
      for (let ci = 0; ci < tr.cars.length; ci++) {
        const car = tr.cars[ci];
        if (!car || typeof car !== "object") continue;
        // v154-pit181 (#1234 E181 c07 f=1995..2115 `喬氏 MB2-10` garbage truck re-board cure!):
        // Track dominant close towering commercial trucks (`topY<=0.18, h>=0.38, area>=0.08`) or yellow heavy equip /
        // own Red SUV (`area>=0.030`) even if camera motion marks `isParked=false`, so if NO valid sedan exists,
        // `rejectedNonSedanOrOwn=true` blocks `semantic_veh_frac` / `road_depth_dip` from locking onto the truck!
        const cH = Number(car.h !== undefined ? car.h : car.heightFrac) || 0;
        const cW = Number(car.w) || 0;
        const cArea = Number(car.area) || (cW * cH);
        const cCx = Math.abs(Number(car.cx) || 0);
        const cDist = Number.isFinite(Number(car.dist)) ? Number(car.dist) : 0.35;
        const hasCTopY = car.topY !== undefined && car.topY !== null && Number.isFinite(Number(car.topY));
        const cTopY = hasCTopY ? Number(car.topY) : 1.0;
        const hasCAr = car.aspectRatio !== undefined && car.aspectRatio !== null && Number.isFinite(Number(car.aspectRatio));
        const cAr = hasCAr ? Number(car.aspectRatio) : 1.0;
        const isTopEdgeSemiLk = isTopEdgeSemiTrailerShapeLock(car, obs);
        const isWidePassengerProportionLk = Boolean(
          !isTopEdgeSemiLk &&
          hasCAr && cAr >= 1.85 && hasCTopY && cTopY > 0.16 &&
          car.isYellowHeavyEquip !== true && car.isOwnRedSuvRisk !== true
        );
        const exemptCarTopDownPt = isTopDownOrDoorUnlockCommercialExemptLock(obs, car);
        const isToweringTrailerOrTruck = Boolean(
          !exemptCarTopDownPt && (
            isTopEdgeSemiLk || (
              !isWidePassengerProportionLk &&
              car.isOversizedCommercial === true &&
              car.isSedanCandidate === false &&
              cArea >= 0.08 &&
              cCx <= 0.85 && (
                (hasCTopY && cTopY <= 0.05 && cH >= 0.42) ||
                (cH >= 0.38 && cTopY <= 0.18 && cCx <= 0.80) ||
                (cDist <= 0.42 && cH >= 0.50 && cTopY <= 0.24 && (!hasCAr || cAr <= 2.1)) ||
                (cDist <= 0.45 && cArea >= 0.16 && cH >= 0.54 && cW >= 0.49) ||
                (cDist <= 0.45 && cArea >= 0.09 && cH >= 0.68 && cTopY <= 0.24 && (!hasCAr || cAr <= 1.2))
              )
            )
          )
        );
        if (
          ((car.isYellowHeavyEquip === true || car.isOwnRedSuvRisk === true) && cArea >= 0.030 && cCx <= 0.75) ||
          isToweringTrailerOrTruck
        ) {
          hasProminentDisallowedCar = true;
        }
        if (car.isParked !== true || car.isMovingFast === true) continue;
        if (isDisallowedSedanTarget(car, obs)) continue;
        if (!exemptCarTopDownPt && car.isSedanCandidate !== true) continue;
        if (isTinyWallVentBlobPt(cArea)) continue;
        if (isTinyGlassReflection(car.area, car.cx)) continue;
        const d = Number.isFinite(Number(car.dist)) ? Number(car.dist) : 0.6;
        const rawCxC = Number.isFinite(Number(car.cx)) ? clamp(Number(car.cx), -1.0, 1.0) : 0.0;
        const screenCxC = clamp(0.50 + 0.50 * rawCxC, 0.06, 0.94);
        const areaC = clamp(Number(car.area) || 0.035, 0.008, 0.65);
        const distC = clamp(d, 0.0, 1.0);
        const estWC = clamp(Math.sqrt(areaC * 1.25), 0.09, 0.55);
        const estHC = clamp(estWC * 0.72, 0.07, 0.42);
        const confC = clamp(0.74 + (1.0 - distC) * 0.22, 0.74, 0.96);
        allCandidates.push({
          cx: screenCxC,
          cy: 0.58,
          w: estWC,
          h: estHC,
          area: areaC,
          dist: distC,
          conf: confC,
          box: [round4(screenCxC), 0.58, round4(estWC), round4(estHC), round4(confC)],
          source: "stage53_parked_car",
        });
        if (d < bestDist) {
          bestDist = d;
          bestCar = car;
        }
      }
      if (primaryCandidate) {
        return {
          target: primaryCandidate,
          candidates: allCandidates,
          onlyFastPassBy: false,
          rejectedNonSedanOrOwn: false,
        };
      }
      if (bestCar) {
        const rawCx = Number.isFinite(Number(bestCar.cx)) ? clamp(Number(bestCar.cx), -1.0, 1.0) : 0.0;
        const screenCx = clamp(0.50 + 0.50 * rawCx, 0.06, 0.94);
        const area = clamp(Number(bestCar.area) || 0.035, 0.008, 0.65);
        const dist = clamp(bestDist, 0.0, 1.0);
        const estW = clamp(Math.sqrt(area * 1.25), 0.09, 0.55);
        const estH = clamp(estW * 0.72, 0.07, 0.42);
        const conf = clamp(0.74 + (1.0 - dist) * 0.22, 0.74, 0.96);
        return {
          target: {
            cx: screenCx,
            cy: 0.58,
            w: estW,
            h: estH,
            area: area,
            dist: dist,
            conf: conf,
            box: [round4(screenCx), 0.58, round4(estW), round4(estH), round4(conf)],
            source: "stage53_parked_car",
          },
          candidates: allCandidates,
          onlyFastPassBy: false,
          rejectedNonSedanOrOwn: false,
        };
      }
    } else if (primaryCandidate) {
      return {
        target: primaryCandidate,
        candidates: allCandidates,
        onlyFastPassBy: false,
        rejectedNonSedanOrOwn: false,
      };
    }
    if (hasProminentDisallowedCar) {
      rejectedNonSedanOrOwn = true;
    }
    return {
      target: null,
      candidates: allCandidates,
      onlyFastPassBy: Boolean(isMovingFast && pt.present !== true),
      rejectedNonSedanOrOwn: rejectedNonSedanOrOwn,
      glassReflectionBlocked: Boolean(sawGlassReflectionVeto || zeroRoadStorefrontGlassNow),
    };
  }

  /**
   * Extracts high-confidence vehicle detection from `obs.nearestVeh = [cx, cy, w, h, conf]`.
   */
  function parseNearestVeh(obs, minConf) {
    if (!obs || !Array.isArray(obs.nearestVeh) || obs.nearestVeh.length < 4) return null;
    const cx = Number(obs.nearestVeh[0]);
    const cy = Number(obs.nearestVeh[1]);
    const w = Number(obs.nearestVeh[2]);
    const h = Number(obs.nearestVeh[3]);
    const conf = obs.nearestVeh.length >= 5 && Number.isFinite(Number(obs.nearestVeh[4]))
      ? Number(obs.nearestVeh[4])
      : 1.0;
    if (!Number.isFinite(cx) || !Number.isFinite(w) || !Number.isFinite(h)) return null;
    if (w < 0.018 || h < 0.018 || conf < minConf) return null;
    // Ignore bottom-left minimap box
    if (cx < 0.24 && Number.isFinite(cy) && cy > 0.68) return null;
    const cleanCy = Number.isFinite(cy) ? clamp(cy, 0.0, 1.0) : 0.56;
    const cleanW = clamp(w, 0.018, 0.98);
    const cleanH = clamp(h, 0.018, 0.98);
    const nvArea = cleanW * cleanH;
    if (obs.traffic && Array.isArray(obs.traffic.cars) && nvArea < 0.015) return null;
    return {
      cx: clamp(cx, 0.0, 1.0),
      cy: cleanCy,
      w: cleanW,
      h: cleanH,
      area: nvArea,
      conf: clamp(conf, 0.0, 1.0),
      box: [round4(cx), round4(cleanCy), round4(cleanW), round4(cleanH), round4(conf)],
      source: "nearest_veh",
    };
  }

  /**
   * Secondary target detector: locates a localized depth-object dip sitting on or beside an open road edge
   * (`corridorRoad9 x corridorDepth9`) when a curb-parked car has not yet crossed CenterNet's peak threshold.
   */
  function findRoadEdgeDepthDip(obs, corridor, opts) {
    if (!obs || !corridor) return null;
    // v147-pit174 (#1191 E174 c04 f=502..643 & c01 boatyard): When live Stage-5.3 traffic is active AND
    // semseg confirms zero vehicle pixels (`vehFrac < 0.025`), refuse to lock onto wooden fence posts / dumpsters
    // / boatyard pillars as phantom `road_depth_dip` cars! (Preserves offline sims where `obs.traffic` is omitted.)
    if (
      obs.traffic && typeof obs.traffic === "object" &&
      obs.vehFrac !== undefined && obs.vehFrac !== null &&
      Number.isFinite(Number(obs.vehFrac)) && Number(obs.vehFrac) < 0.025
    ) {
      return null;
    }
    const D = corridor.D;
    const R = corridor.R;
    const dipMinDelta = (opts && Number.isFinite(opts.dipMinDelta)) ? opts.dipMinDelta : 0.16;
    const minDipDepth = 0.23; // closer than 0.23 is an immediate wall/pillar, not a lockable mid-range street car
    const maxDipDepth = 0.64;

    let roadDepthSum = 0;
    let roadWeightSum = 0;
    let hasNonDefault = false;
    for (let i = 0; i < 9; i++) {
      if (Math.abs(D[i] - 0.85) > 1e-4 || Math.abs(R[i] - 0.50) > 1e-4) {
        hasNonDefault = true;
      }
      if (R[i] >= 0.25 && D[i] >= 0.50) {
        roadDepthSum += D[i] * R[i];
        roadWeightSum += R[i];
      }
    }
    if (!hasNonDefault || roadWeightSum < 0.20) return null;
    const openRoadMeanD = roadDepthSum / roadWeightSum;

    let best = null;
    for (let i = 1; i <= 7; i++) {
      const di = D[i];
      if (di < minDipDepth || di > maxDipDepth) continue;
      const leftD = D[i - 1];
      const rightD = D[i + 1];
      const neighborOpenD = Math.max(leftD, rightD);
      const neighborRoad = Math.max(R[i - 1], R[i], R[i + 1]);
      if (neighborRoad < 0.28) continue;

      const localContrast = neighborOpenD - di;
      const globalContrast = openRoadMeanD - di;
      const dipDelta = Math.max(localContrast, 0.85 * globalContrast);
      if (localContrast < 0.11 || dipDelta < dipMinDelta) continue;

      // Favor strong depth contrast near paved road edge without wildly extreme peripheral bins
      const centerPref = 1.0 - 0.18 * Math.abs(CORRIDOR_X[i]);
      const score = dipDelta * (0.65 + 0.35 * neighborRoad) * centerPref;
      if (!best || score > best.score) {
        const cx = clamp(0.50 + 0.50 * CORRIDOR_X[i], 0.06, 0.94);
        const estW = clamp(0.11 + 0.14 * clamp((0.64 - di) / 0.40, 0.0, 1.0), 0.08, 0.26);
        const estH = clamp(estW * 0.72, 0.06, 0.20);
        const estConf = clamp(0.36 + 0.50 * dipDelta, 0.36, 0.68);
        best = {
          score: score,
          binIdx: i,
          dipDelta: dipDelta,
          cx: cx,
          cy: 0.56,
          w: estW,
          h: estH,
          area: estW * estH,
          conf: estConf,
          box: [round4(cx), 0.56, round4(estW), round4(estH), round4(estConf)],
          source: "road_depth_dip",
        };
      }
    }
    return best;
  }

  /**
   * Computes high-road-score corridor direction (`corridorRoad9 x corridorDepth9`) for smooth target acquisition.
   */
  function computeCorridorSearchGuidance(corridor, preferredSign) {
    const D = corridor.D;
    const R = corridor.R;
    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    let leftMass = 0.0;
    let rightMass = 0.0;

    for (let i = 0; i < 9; i++) {
      const clear = D[i] < 0.26 ? 0.0 : D[i];
      const sc = clear * (0.76 * R[i] + 0.24 * (1.0 - 0.22 * Math.abs(CORRIDOR_X[i])));
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
      if (i <= 3) leftMass += sc;
      if (i >= 5) rightMass += sc;
    }

    let xStar = 0.0;
    if (bestScore > 1e-4) {
      let wSum = scores[bestIdx];
      let xSum = CORRIDOR_X[bestIdx] * scores[bestIdx];
      if (bestIdx > 0 && scores[bestIdx - 1] > 0) {
        const wl = 0.5 * scores[bestIdx - 1];
        wSum += wl;
        xSum += CORRIDOR_X[bestIdx - 1] * wl;
      }
      if (bestIdx < 8 && scores[bestIdx + 1] > 0) {
        const wr = 0.5 * scores[bestIdx + 1];
        wSum += wr;
        xSum += CORRIDOR_X[bestIdx + 1] * wr;
      }
      xStar = wSum > 1e-6 ? (xSum / wSum) : CORRIDOR_X[bestIdx];
    } else {
      xStar = (preferredSign >= 0 ? 0.55 : -0.55);
    }

    const massDiff = rightMass - leftMass;
    let panSign = preferredSign >= 0 ? 1.0 : -1.0;
    if (Math.abs(massDiff) >= 0.16) {
      panSign = massDiff > 0 ? 1.0 : -1.0;
    } else if (Math.abs(xStar) >= 0.20) {
      panSign = xStar > 0 ? 1.0 : -1.0;
    }

    const centerClear = corridor.rawD4 >= 0.45 && corridor.hood[1] >= 0.45;
    return {
      xStar: xStar,
      panSign: panSign,
      leftMass: leftMass,
      rightMass: rightMass,
      centerClear: centerClear,
      bestScore: bestScore,
    };
  }

  /**
   * Computes PD visual-servo approach controls + dynamic deceleration + obstacle/pillar sidestep.
   */
  function computeApproachServoControl(obs, corridor, track, params, prevRx, snagActive) {
    const uL = corridor.hood[0];
    const uC = corridor.hood[1];
    const uR = corridor.hood[2];
    const d4 = corridor.rawD4;
    const vehFrac = (obs && obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0) ? Number(obs.vehFrac) : 0.0;
    const lowerVeh = (obs && obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0)
      ? Number(obs.lowerCenterVehFrac)
      : 0.0;

    // Effective apparent size combines bounding-box area and full-frame vehicle semantic fraction
    const effArea = Math.max(track.emaArea, vehFrac * 0.55, lowerVeh * 0.70);

    // Gentle camera centering (strictly bounded within [-maxCamRx, +maxCamRx], zero wild spin;
    // FSM v230j: keep steering camera cleanly toward world-anchored sticky car across brief occlusions!)
    const camErr = track.emaCx - 0.50;
    let rawRx = Math.abs(camErr) < params.camDeadband
      ? 0.0
      : clamp(params.camKp * camErr, -params.maxCamRx, params.maxCamRx);
    if (track.dropoutSec > 0) {
      const holdDenom = track.stickyCarActive ? Math.max(params.dropoutHoldSec, 3.5) : Math.max(params.dropoutHoldSec, 0.10);
      const minGain = track.stickyCarActive ? 0.45 : 0.0;
      const maxGain = track.stickyCarActive ? 0.85 : 0.55;
      rawRx *= clamp(1.0 - (track.dropoutSec / holdDenom), minGain, maxGain);
    }
    const smoothRx = round4(clamp(0.62 * rawRx + 0.38 * (Number(prevRx) || 0), -params.maxCamRx, params.maxCamRx));

    // Obstacle / Pillar Sidestep: center depth bin corridorDepth9[4] < 0.24 while target is still small
    // (or physical snag against curb bollard while far from door).
    const pillarBlocked = (d4 < params.sidestepDepthThresh) &&
      (track.emaArea < params.sidestepMaxTargetArea) &&
      (vehFrac < params.dockVehFracMin * 0.85);

    if (pillarBlocked || snagActive) {
      const leftClear = corridor.D[1] + corridor.D[2] + 0.65 * corridor.R[2] + 0.55 * uL;
      const rightClear = corridor.D[6] + corridor.D[7] + 0.65 * corridor.R[6] + 0.55 * uR;
      const targetBias = (track.emaCx - 0.50) * 0.90;
      const sideScore = (rightClear - leftClear) + targetBias;
      const sideSign = Math.abs(sideScore) >= 0.03
        ? (sideScore >= 0 ? 1.0 : -1.0)
        : (track.emaCx >= 0.50 ? 1.0 : -1.0);
      const stepLx = clamp(sideSign * params.sidestepLx, -0.75, 0.75);
      const stepLy = snagActive
        ? 0.24 // brief backward-diagonal unhook from curb lip / bollard
        : (d4 < 0.16 || uC < 0.18 ? -0.22 : -0.44);
      return {
        lx: round4(stepLx),
        ly: round4(stepLy),
        rx: smoothRx,
        sidestepping: true,
        effArea: effArea,
      };
    }

    // Proportional-Derivative lateral visual servoing toward vehicle door flank
    const errX = track.emaCx - params.targetAimX;
    const rawLx = Math.abs(errX) < params.aimDeadband
      ? 0.0
      : (params.kp * errX + params.kd * track.emaVelCx);
    const lx = round4(clamp(rawLx, -params.maxSteerLx, params.maxSteerLx));

    // Smooth dynamic forward deceleration curve:
    //   - brisk walk ly = fastWalkLy (-0.98) when effArea < slowStartArea (0.04) and uC >= 0.42
    //   - smooth ramp down to slowDockLy (-0.45) as effArea -> slowFullArea (0.09) or uC -> dockApproachHood (0.26)
    let ly;
    if (effArea >= params.slowFullArea || uC < params.dockApproachHood) {
      ly = params.slowDockLy;
    } else if (effArea <= params.slowStartArea && uC >= 0.44) {
      ly = params.fastWalkLy;
    } else {
      const areaProgress = clamp(
        (effArea - params.slowStartArea) / Math.max(params.slowFullArea - params.slowStartArea, 0.01),
        0.0,
        1.0
      );
      const hoodProgress = clamp(
        (0.44 - uC) / Math.max(0.44 - params.dockApproachHood, 0.02),
        0.0,
        1.0
      );
      const blend = Math.max(areaProgress, hoodProgress);
      ly = params.fastWalkLy + blend * (params.slowDockLy - params.fastWalkLy);
    }

    // Slightly moderate forward push during steep lateral alignment right near the car
    if (Math.abs(errX) > 0.26 && effArea >= params.slowStartArea * 1.3) {
      ly = Math.max(ly, params.slowDockLy * 0.88);
    }

    // FSM v232f (#2907 E335 P0): When approaching a distant `semantic_veh_frac` target across wide-open
    // asphalt (`uC >= 0.44 && d4 >= 0.40`, no close `parkedCarTarget` bbox, `vehFrac < 0.24`), `vehFrac`
    // is a full-frame multi-car semantic sum (~0.18 at 7-8m) — NOT a close door flank! Keep brisk
    // closing pace (`ly <= -0.78`) instead of creeping at `-0.40` so Jason reaches the door quickly.
    const distantSemOpenWalk = Boolean(
      (track.source === "semantic_veh_frac" || track.source === "road_depth_dip") &&
      obs && obs.traffic && typeof obs.traffic === "object" &&
      Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 &&
      !(obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true) &&
      !obs.traffic.egoCarVisible &&
      uC >= 0.44 && d4 >= 0.40 &&
      vehFrac < 0.24
    );
    if (distantSemOpenWalk) {
      ly = Math.min(ly, -0.78);
    }

    return {
      lx: lx,
      ly: round4(clamp(ly, -1.0, 0.0)),
      rx: smoothRx,
      sidestepping: false,
      effArea: effArea,
    };
  }

  function resetV208WaterfrontEscapeState() {
    globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0.0;
    globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
    globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
    globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = 0.0;
    globalThis.__POST_SWIM_CAM_TURN_SIGN__ = 0.0;
    globalThis.__MARINA_PIER_STALL_SEC__ = 0.0;
    globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = 0.0;
    globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0.0;
    globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 0.0;
    globalThis.__MARINA_PIER_CAM_TURN_SIGN__ = 0.0;
    globalThis.__MARINA_PIER_CAM_TURN_COUNT__ = 0;
    globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.0;
    globalThis.__MARINA_PIER_VAULT_CD_SEC__ = 0.0;
    globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0.0;
    globalThis.__MARINA_PIER_DETOUR_SIGN__ = 1.0;
    globalThis.__MARINA_PIER_DETOUR_CYCLE__ = 0;
    globalThis.__MARINA_PIER_RECENT_SEC__ = 0.0;
  }

  // Exact mirror of immutable static_guards.js camera-space `corridorRoad9` cross-modal sign veto so
  // waterfront pier escape can detect sunlit-wood / concrete glare conflicts and rotate camera cleanly inland!
  function computeStaticGuardRoadDrySign(obsR) {
    const r9g = Array.isArray(obsR && obsR.corridorRoad9) && obsR.corridorRoad9.length >= 9 ? obsR.corridorRoad9 : null;
    if (!r9g) return 0;
    const rLeftAvg = ((Number(r9g[0]) || 0) + (Number(r9g[1]) || 0) + (Number(r9g[2]) || 0) + (Number(r9g[3]) || 0)) * 0.25;
    const rRightAvg = ((Number(r9g[5]) || 0) + (Number(r9g[6]) || 0) + (Number(r9g[7]) || 0) + (Number(r9g[8]) || 0)) * 0.25;
    if ((rRightAvg - rLeftAvg) >= 0.25 && rRightAvg >= 0.30) return 1.0;
    if ((rLeftAvg - rRightAvg) >= 0.25 && rLeftAvg >= 0.30) return -1.0;
    return 0;
  }

  function* lock_and_approach_target(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const stepDt = makeDtTracker();
    const c = cfg && typeof cfg === "object" ? cfg : {};

    if (ctx.obs && ctx.obs.s1 === "menu") {
      globalThis.__SWIM_REENTRY_STREAK__ = 0;
      globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
      globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
      resetV208WaterfrontEscapeState();
      return { ok: false, reason: "aborted_in_menu", finalVehBox: null };
    }
    const G_entLk = globalThis.__FSM_GRAPPLE_MASH__;
    const entGrappleOcr = Boolean(G_entLk && typeof G_entLk.detectGrappleMashSquareOcr === "function" && G_entLk.detectGrappleMashSquareOcr(ctx.obs));
    if (ctx.obs && (ctx.obs.s1 === "in_combat" || entGrappleOcr)) {
      return {
        ok: false,
        reason: entGrappleOcr ? "aborted_in_combat_grapple" : "aborted_in_combat",
        inCombat: true,
        grappleDetected: entGrappleOcr,
        finalVehBox: null,
      };
    }
    const initObsEntry = ctx.obs || {};
    const C_ent = globalThis.__FSM_DRIVING_CORE__;
    const entryIsBicycle = Boolean(C_ent && typeof C_ent.detectBicycleOcr === "function" && C_ent.detectBicycleOcr(initObsEntry));
    const entryTrafficNoEgo = Boolean(
      !entryIsBicycle &&
      initObsEntry.traffic && typeof initObsEntry.traffic === "object" &&
      initObsEntry.traffic.egoCarVisible !== undefined &&
      initObsEntry.traffic.egoCarVisible !== true &&
      (Number(initObsEntry.traffic.egoCarCoverage) || 0) < 0.35 &&
      (Number(initObsEntry.minimapGpsConf) || 0) < 0.25
    );
    const rejectWalkClearEntry = Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0;
    if (
      ctx.obs &&
      ctx.obs.s1 === "in_vehicle" &&
      Boolean(ctx.obs.engineRunning) &&
      !entryTrafficNoEgo &&
      !(rejectWalkClearEntry > 0 && (Number(ctx.obs.minimapGpsConf) || 0) < 0.35)
    ) {
      // v142-pit167 (#1153 audit nit 1) + v143-pit168 + v176 + v208: clear post-swim, seated-frozen, marina-yacht, & pier-escape timers on vehicle entry!
      globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0;
      globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 0;
      globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
      globalThis.__MARINA_YACHT_VETO_SEC__ = 0;
      globalThis.__SWIM_REENTRY_STREAK__ = 0;
      globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
      globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
      resetV208WaterfrontEscapeState();
      return { ok: true, reason: "already_in_vehicle", finalVehBox: null };
    }

    // v143-pit168 (#1160/#1162 E168 c02..c07 Tree-Canopy Seated-In-Car False `s1="on_foot"` Detector!):
    // When Jason is seated inside a parked car under overhanging tree branches (`s1="on_foot"`, `egoCarVisible=false`,
    // `vehFrac=0`, `gps=0`), pushing calm-camera full walk stick (`|ly|>=0.35`, `|rx|<=0.20`) produces ZERO body bob
    // or translation (`mmd<0.25 && rfd<0.25 && mot<0.45 && flw<0.018` with open roof view `uC>=0.32`), while orbiting
    // camera pivots (`|rx|>0.20`) must NEVER reset the cross-call accumulator! Once >= 3.8s accumulates, immediately
    // abort into `suspected_seated_in_vehicle` (`r2`/`l2` drive-out probe)!
    function updateFrozenSeatedWalk(fObs, cmdLy, cmdRx, fCorridor, fDt) {
      if (!fObs || fObs.s1 === "in_vehicle" || fObs.s1 === "menu" || fObs.s1 === "map") {
        globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
        return false;
      }
      if (!Number.isFinite(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__)) {
        globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
      }
      const calmCam = Math.abs(Number(cmdRx) || 0) <= 0.20;
      if (!calmCam) {
        return false; // Camera orbit (`rx=±0.42`) around a stationary car NEVER wipes the accumulator!
      }
      const hasMmF = fObs.minimapDiff !== undefined && fObs.minimapDiff !== null && Number.isFinite(Number(fObs.minimapDiff));
      const hasRfdF = fObs.rawFrameDiff !== undefined && fObs.rawFrameDiff !== null && Number.isFinite(Number(fObs.rawFrameDiff));
      const hasFlowF = fObs.flowMagMean !== undefined && fObs.flowMagMean !== null && Number.isFinite(Number(fObs.flowMagMean));
      const mmF = hasMmF ? Number(fObs.minimapDiff) : 99.0;
      const rfdF = hasRfdF ? Number(fObs.rawFrameDiff) : 99.0;
      const flowF = hasFlowF ? Number(fObs.flowMagMean) : 0.0;
      const motF = Number(fObs.motionEma !== undefined && fObs.motionEma !== null ? fObs.motionEma : fObs.motion) || 0.0;
      const uCF = (fCorridor && fCorridor.hood) ? Number(fCorridor.hood[1]) : 0.85;
      if ((hasMmF && mmF >= 1.2) || (hasRfdF && rfdF >= 1.2 && motF >= 1.8) || (hasFlowF && flowF >= 0.028)) {
        globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
        return false;
      }
      if (
        Math.abs(Number(cmdLy) || 0) >= 0.35 &&
        hasMmF && mmF < 0.25 &&
        hasRfdF && rfdF < 0.25 &&
        motF < 0.45 &&
        (!hasFlowF || flowF < 0.018) &&
        uCF >= 0.32
      ) {
        globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ += fDt;
        if ((globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ + 1e-6) >= 3.8) {
          return true;
        }
      }
      return false;
    }

    function resolveLiveConfig() {
      const lv = getLiveParams();
      return {
        timeoutSec: clamp(readParam(lv, c, "timeoutSec", 22.0), 2.0, 28.0),
        acquireMaxSec: clamp(readParam(lv, c, "acquireMaxSec", 8.5), 1.0, 16.0),
        acquireConfMin: clamp(readParam(lv, c, "acquireConfMin", 0.45), 0.25, 0.90),
        maintainConfMin: clamp(readParam(lv, c, "maintainConfMin", 0.34), 0.20, 0.85),
        emaAlpha: clamp(readParam(lv, c, "emaAlpha", 0.40), 0.10, 1.0),
        dropoutHoldSec: clamp(readParam(lv, c, "dropoutHoldSec", 0.55), 0.10, 2.0),
        targetAimX: clamp(readParam(lv, c, "targetAimX", 0.48), 0.32, 0.68),
        kp: clamp(readParam(lv, c, "kp", 1.65), 0.40, 3.20),
        kd: clamp(readParam(lv, c, "kd", 0.16), 0.0, 0.80),
        maxSteerLx: clamp(readParam(lv, c, "maxSteerLx", 0.75), 0.25, 0.85),
        aimDeadband: clamp(readParam(lv, c, "aimDeadband", 0.018), 0.0, 0.08),
        camKp: clamp(readParam(lv, c, "camKp", 0.35), 0.0, 0.45),
        maxCamRx: clamp(readParam(lv, c, "maxCamRx", 0.35), 0.05, 0.42),
        camDeadband: clamp(readParam(lv, c, "camDeadband", 0.032), 0.0, 0.12),
        fastWalkLy: clamp(readParam(lv, c, "fastWalkLy", -0.98), -1.0, -0.30),
        slowDockLy: clamp(readParam(lv, c, "slowDockLy", -0.45), -0.80, -0.20),
        slowStartArea: clamp(readParam(lv, c, "slowStartArea", 0.04), 0.01, 0.20),
        slowFullArea: clamp(readParam(lv, c, "slowFullArea", 0.09), 0.03, 0.35),
        dockApproachHood: clamp(readParam(lv, c, "dockApproachHood", 0.26), 0.15, 0.45),
        sidestepDepthThresh: clamp(readParam(lv, c, "sidestepDepthThresh", 0.24), 0.12, 0.40),
        sidestepMaxTargetArea: clamp(readParam(lv, c, "sidestepMaxTargetArea", 0.068), 0.02, 0.18),
        sidestepLx: clamp(readParam(lv, c, "sidestepLx", 0.72), 0.35, 0.82),
        acquirePanRx: clamp(readParam(lv, c, "acquirePanRx", 0.42), 0.08, 0.44),
        acquireWalkLy: clamp(readParam(lv, c, "acquireWalkLy", -0.45), -0.75, 0.0),
        sweepHalfPeriodSec: clamp(readParam(lv, c, "sweepHalfPeriodSec", 5.8), 1.5, 9.0),
        acquireVehFracMin: clamp(readParam(lv, c, "acquireVehFracMin", 0.065), 0.03, 0.25),
        dipMinDelta: clamp(readParam(lv, c, "dipMinDelta", 0.16), 0.08, 0.40),
        dipConfirmTicks: Math.max(1, Math.round(readParam(lv, c, "dipConfirmTicks", 2))),
        dockVehFracMin: clamp(readParam(lv, c, "dockVehFracMin", 0.12), 0.06, 0.40),
        dockLowerVehMin: clamp(readParam(lv, c, "dockLowerVehMin", 0.10), 0.05, 0.35),
        dockHoodMax: clamp(readParam(lv, c, "dockHoodMax", 0.24), 0.12, 0.40),
        dockBoxAreaMin: clamp(readParam(lv, c, "dockBoxAreaMin", 0.15), 0.07, 0.45),
        dockConfirmSec: clamp(readParam(lv, c, "dockConfirmSec", 0.14), 0.0, 0.80),
        brakeSettleSec: clamp(readParam(lv, c, "brakeSettleSec", 0.24), 0.05, 1.0),
        doorPromptThresh: clamp(readParam(lv, c, "doorPromptThresh", DOOR_TRI_PROMPT_SIG.matchThreshold), 0.45, 0.92),
        doorPromptSig: (c.doorPromptSig && typeof c.doorPromptSig === "object")
          ? c.doorPromptSig
          : (globalThis.DOOR_TRI_PROMPT_SIG || DOOR_TRI_PROMPT_SIG),
        enableDepthDipLock: (lv && lv.enableDepthDipLock !== undefined)
          ? Boolean(lv.enableDepthDipLock)
          : (c.enableDepthDipLock !== undefined ? Boolean(c.enableDepthDipLock) : true),
        maxReacquires: Math.max(0, Math.round(readParam(lv, c, "maxReacquires", 3))),
        highwayExitAfterSec: clamp(readParam(lv, c, "highwayExitAfterSec", 25.0), 2.0, 60.0),
      };
    }

    const initCfg = resolveLiveConfig();
    if (isShadowMode(c)) {
      let shadowElapsed = 0;
      const cap = Math.min(initCfg.timeoutSec, 4.0);
      while (shadowElapsed < cap) {
        if (Number(ctx.obs && ctx.obs.qteCls) === 1) {
          return { ok: true, reason: "shadow_target_docked", bypassed: true, elapsedSec: round3(shadowElapsed) };
        }
        yield Object.assign(copyMlAct(ctx.obs && ctx.obs.mlAct, "neg:lock_and_approach_target"), {
          allowUnmaskedNegSample: true,
        });
        shadowElapsed += stepDt(ctx.obs);
      }
      return { ok: false, reason: "shadow_bypass_timeout", bypassed: true, elapsedSec: round3(shadowElapsed) };
    }

    // Smoothed EMA target tracker state + FSM v230j (#2543) World-Anchored Sticky Car Lock
    const track = {
      locked: false,
      source: "none",
      emaCx: 0.50,
      emaCy: 0.56,
      emaW: 0.0,
      emaH: 0.0,
      emaArea: 0.0,
      emaVelCx: 0.0,
      peakConf: 0.0,
      lastBox: null,
      dropoutSec: 0.0,
      dropoutCount: 0,
      dipStreak: 0,
      stickyCarActive: false,
      stickyCarFwdM: 0.0,
      stickyCarLatM: 0.0,
      stickyCarTtlSec: 0.0,
      stickyCarDropoutSec: 0.0,
      stickyCarFastGoneSec: 0.0,
      stickyCarLabel: "Sellable Car",
    };
    let courtyardNoRoadSec = 0.0;

    let totalElapsed = 0.0;
    let acquireSec = 0.0;
    let approachSec = 0.0;
    let dockSec = 0.0;
    let closeContactStreakSec = 0.0;
    let snagStuckSec = 0.0;
    let snagEscapeLeftSec = 0.0;
    let acquireStuckSec = 0.0;
    let acquireUnstickLeftSec = 0.0;
    let zeroMotionWalkSec = 0.0;
    let fencedCarTrapSec = 0.0;
    let approachPeakSize = 0.0;
    let approachNoGrowthSec = 0.0;
    let marinaYachtStallSec = 0.0;
    let alcoveTrapSec = 0.0;
    let alcoveTurnSign = 1.0;
    let flatWallPinSec = 0.0;
    let flatWallTurnSign = 1.0;
    let flatWallPinCycleIdx = 0;
    let sirenImmuneWallPinSec = 0.0;
    let glassReflectionVetoSec = 0.0;
    let sawOnFootInLock = false;
    let ledgeTopDownStallSec = 0.0;
    let ledgePitchSign = -1.0;
    let wallHugEscapeSec = 0.0;
    let nadirFloorStareSec = 0.0;
    let nadirCameraCooldownSec = 0.0;
    let nadirUpFailedSkyCount = 0;
    let skyZenithStareSec = 0.0;
    let marinaPierSec = 0.0;
    let sirenFlashPierSuppressSec = 0.0;
    let prevPierZeroConf = false;
    let prevPierAllWater = false;
    let marinaPierActive = false;
    let marinaPierLowConfSec = 0.0;
    let marinaPierLockedSign = 0.0;
    let waterEdgeMemorySec = 0.0;
    let lastWaterEdgeSafeSign = -1.0;
    // v134-pit159 (#1116 E159 c05 bayfront boardwalk walk-in when minimapGeo.landConf === 0!):
    let waterfrontVisualSec = 0.0;
    let waterfrontRetreatLeftSec = 0.0;
    let waterfrontRetreatSign = 1.0;
    let waterfrontRetreatCount = 0;
    let postSwimInlandElapsed = 0.0;
    let postSwimSprintClock = 0.0;
    let postSwimNightTurnSign = 0.0;
    let postSwimInlandSign = 0.0;
    let postSwimWallPinSec = 0.0;
    let postSwimRev180LeftSec = 0.0;
    let postSwimRev180PhaseASec = 0.0;
    let postSwimRev180Sign = -1.0;
    let postSwimRev180StrokeClock = 0.0;
    let swimReentryDryStreetClearSec = 0.0;
    let nightWaterEdgeSign = 0.0;
    let seawallLadderStallSec = 0.0;
    let seawallLadderClimbLeftSec = 0.0;
    let seawallRev180LeftSec = 0.0;
    let seawallRev180PhaseASec = 0.0;
    let seawallRev180StrokeClock = 0.0;
    let seawallRev180Sign = -1.0;
    let seawallParallelLeftSec = 0.0;
    let seawallParallelTurnSec = 0.0;
    let seawallParallelStrokeClock = 0.0;
    let seawallParallelSign = -1.0;
    let fastTrafficOnlySec = 0.0;
    // FSM v225l (#2375 P1 #3): Persist across `lock_and_approach_target` retries while continuously on foot
    // (strict non-zombie reset whenever leaving `on_foot` or detecting any car!).
    if (!Number.isFinite(Number(globalThis.__FSM_NO_CAR_TRACK_SEC__)) || (ctx.obs && ctx.obs.s1 !== "on_foot")) {
      globalThis.__FSM_NO_CAR_TRACK_SEC__ = 0.0;
    }
    let noCarRoadBiasSec = Number(globalThis.__FSM_NO_CAR_TRACK_SEC__) || 0.0;
    let glassWallStallSec = 0.0;
    let trailerSkipLeftSec = 0.0;
    let trailerSkipSign = 1.0;
    let trailerSkipBurstCount = 0;
    let trailerSkipBurstWindowSec = 0.0;
    let trunkFlankLockAttempts = 0;
    // v211 Fix 3 (#2027/#2028 E267 401.8s on-foot lock_acquire_target / lock_approach_flank wall/ramp/tree pin breakout):
    let onFootBevPinSec = 0.0;
    let onFootBevPinTurnSign = 1.0;
    let onFootBevPinCount = 0;
    let sameSpotMoveClearSec = 0.0;
    const __MM_LOCK = globalThis.__FSM_MOUSE_MAZE__ || null;
    const mazeTracker = (__MM_LOCK && typeof __MM_LOCK.createTrapTracker === "function")
      ? __MM_LOCK.createTrapTracker()
      : null;
    function readObsBevLock(oB) {
      if (!oB || typeof oB !== "object") return null;
      if (oB.bev && typeof oB.bev === "object") return oB.bev;
      if (oB.bev25cm && typeof oB.bev25cm === "object") return oB.bev25cm;
      return null;
    }

    // v187 (#1583 E217 c14 trunk `撬開`/`關閉` flank & c12/c15 detached semi-trailer contact-dock veto):
    function hasTrunkPryOrCloseOcrLock(obsTr) {
      if (!obsTr || obsTr.s1 !== "on_foot") return false;
      const rawO = obsTr.v3LiveOCRSample || obsTr.ocrText || obsTr.hudText;
      if (!rawO) return false;
      const txt = Array.isArray(rawO) ? rawO.join(" ") : String(rawO);
      const isMenuClose = Boolean(
        txt.indexOf("關閉選單") >= 0 || txt.indexOf("儲存遊戲") >= 0 ||
        txt.indexOf("設定目的地") >= 0 || txt.indexOf("給點顏色噴漆店") >= 0
      );
      return Boolean(txt.indexOf("撬開") >= 0 || txt.indexOf("打開") >= 0 || (!isMenuClose && txt.indexOf("關閉") >= 0));
    }

    function hasCommercialTruckLiveryOcrLock(obsO) {
      if (!obsO || obsO.s1 !== "on_foot") return false;
      const fieldsO = [obsO.v3LiveOCRSample, obsO.ocrText, obsO.hudText];
      let txt = "";
      for (let fi = 0; fi < fieldsO.length; fi++) {
        const vo = fieldsO[fi];
        if (!vo) continue;
        const partO = Array.isArray(vo) ? vo.join(" ") : String(vo);
        if (partO) txt += (txt ? " " : "") + partO;
      }
      if (!txt) return false;
      if (
        txt.indexOf("設定目的地") >= 0 ||
        txt.indexOf("給點顏色噴漆店") >= 0 ||
        txt.indexOf("儲存遊戲") >= 0 ||
        txt.indexOf("出售價值") >= 0 ||
        txt.indexOf("地圖") >= 0
      ) {
        return false;
      }
      const trO = (obsO.traffic && typeof obsO.traffic === "object") ? obsO.traffic : null;
      let hasCloseRegularSedanO = false;
      let hasOversizedCarO = false;
      if (trO && Array.isArray(trO.cars)) {
        for (let ci = 0; ci < trO.cars.length; ci++) {
          const co = trO.cars[ci];
          if (!co) continue;
          const aO = Number(co.area) || 0;
          const dO = Number.isFinite(Number(co.dist)) ? Number(co.dist) : 1.0;
          if (co.isSedanCandidate === true && co.isOversizedCommercial !== true && aO >= 0.035 && dO <= 0.45) {
            hasCloseRegularSedanO = true;
          }
          if (co.isOversizedCommercial === true && co.isSedanCandidate !== true && aO >= 0.04 && dO <= 0.55) {
            hasOversizedCarO = true;
          }
        }
      }
      if (hasCloseRegularSedanO) return false;
      if (/\b(REMOVALS|PHANTOM|PACKER|HAULER|MULE|BENSON|POUNDER|GOPOSTAL|POST\s*OP|POSTOP)\b/i.test(txt)) {
        return true;
      }
      const hasTrafficArrO = Boolean(trO && Array.isArray(trO.cars));
      if ((hasOversizedCarO || !hasTrafficArrO) && (/\b(LOGISTICS|FREIGHT|HAULAGE|HAULING|TRUCKING)\b/i.test(txt) || /\b\d{3}[-\s]\d{3}[-\s]\d{4}\b/.test(txt))) {
        return true;
      }
      return false;
    }

    function inspectCloseOversizedTrailerTrap(obsOv) {
      if (!obsOv) return { trapped: false, awaySign: 1.0 };
      const trOv = (obsOv.traffic && typeof obsOv.traffic === "object") ? obsOv.traffic : null;
      const pkOv = trOv ? trOv.parkedCarTarget : null;
      const liveryTruckOcrNow = hasCommercialTruckLiveryOcrLock(obsOv);
      const hasAnyTopEdgeSemiOv = Boolean(
        (pkOv && pkOv.present === true && isTopEdgeSemiTrailerShapeLock(pkOv, obsOv)) ||
        (trOv && Array.isArray(trOv.cars) && trOv.cars.some((cT) => isTopEdgeSemiTrailerShapeLock(cT, obsOv)))
      );
      if (!hasAnyTopEdgeSemiOv && pkOv && pkOv.present === true && pkOv.isOversizedCommercial !== true && (Number(pkOv.area) || 0) >= 0.025) {
        return { trapped: false, awaySign: 1.0 };
      }
      const qteIsZero = Number(obsOv.qteCls) === 0;
      if (!trOv || !Array.isArray(trOv.cars) || trOv.cars.length === 0) {
        return liveryTruckOcrNow ? { trapped: true, awaySign: 1.0 } : { trapped: false, awaySign: 1.0 };
      }
      let dominantTrailer = null;
      let dominantArea = 0;
      for (let i = 0; i < trOv.cars.length; i++) {
        const car = trOv.cars[i];
        if (!car || typeof car !== "object") continue;
        // FSM v232k R2 (#2990/#2997): Per-blob exemption (`dist < 0.35` + door OCR / `topDownActive && area >= 0.15`,
        // no commercial livery) so close Macan SUVs are never skipped while distant `dist >= 0.35` 18-wheelers stay trapped!
        if (!liveryTruckOcrNow && isTopDownOrDoorUnlockCommercialExemptLock(obsOv, car)) {
          continue;
        }
        const hasOvH = car.h !== undefined || car.heightFrac !== undefined;
        const ovH = hasOvH ? (Number(car.h !== undefined ? car.h : car.heightFrac) || 0) : 0;
        const ovW = Number(car.w) || 0;
        const cArea = Number(car.area) || (ovW * ovH);
        const cDist = Number.isFinite(Number(car.dist)) ? Number(car.dist) : 0.30;
        const isTopEdgeSemiOv = isTopEdgeSemiTrailerShapeLock(car, obsOv);
        if (!isTopEdgeSemiOv && car.isSedanCandidate === true && car.isOversizedCommercial !== true && cArea >= 0.025) {
          return { trapped: false, awaySign: 1.0 };
        }
        const hasOvTopY = car.topY !== undefined && car.topY !== null && Number.isFinite(Number(car.topY));
        const ovTopY = hasOvTopY ? Number(car.topY) : 1.0;
        const hasOvAr = car.aspectRatio !== undefined && car.aspectRatio !== null && Number.isFinite(Number(car.aspectRatio));
        const ovAr = hasOvAr ? Number(car.aspectRatio) : 1.0;
        const isWidePassengerProportionOv = Boolean(
          !isTopEdgeSemiOv &&
          hasOvAr && ovAr >= 1.85 && hasOvTopY && ovTopY > 0.16 &&
          car.isYellowHeavyEquip !== true && car.isOwnRedSuvRisk !== true
        );
        if (isWidePassengerProportionOv && !liveryTruckOcrNow) {
          continue;
        }
        const isToweringSemiCab = Boolean(
          isTopEdgeSemiOv || (
            hasOvH && cDist <= 0.50 && (
              (hasOvTopY && ovTopY <= 0.05 && ovH >= 0.42) ||
              (hasOvTopY && ovH >= 0.58 && ovTopY <= 0.08 && cArea >= 0.16) ||
              (ovH >= 0.54 && ovW >= 0.49 && cArea >= 0.16) ||
              (hasOvTopY && ovH >= 0.68 && ovTopY <= 0.24 && cArea >= 0.09 && (!hasOvAr || ovAr <= 1.2))
            )
          )
        );
        const isTallTrailerGeom = (hasOvH && hasOvTopY)
          ? Boolean(isToweringSemiCab || (qteIsZero && ovH >= 0.50 && ovTopY <= 0.24 && (!hasOvAr || ovAr <= 2.1)))
          : qteIsZero;
        const qualifiesTrailerOv = Boolean(
          isTopEdgeSemiOv ||
          (car.isOversizedCommercial === true && car.isSedanCandidate !== true && cArea >= 0.08 && cDist <= 0.50 && (isTallTrailerGeom || liveryTruckOcrNow))
        );
        if (qualifiesTrailerOv && cArea > dominantArea) {
          dominantArea = cArea;
          dominantTrailer = car;
        }
      }
      if (!dominantTrailer) {
        return liveryTruckOcrNow ? { trapped: true, awaySign: 1.0 } : { trapped: false, awaySign: 1.0 };
      }
      const tCx = Number(dominantTrailer.cx) || 0.0;
      return { trapped: true, awaySign: tCx >= 0 ? -1.0 : 1.0 };
    }
    let stuckDoorLockpickPinSec = 0.0;
    let inVehConfirmSec = 0.0;
    let inVehEngineOffConfirmSec = 0.0;
    let waterCliffBackoutLatched = false;
    let approachHoodAnchor = null;
    let frozenApproachSec = 0.0;
    let railingVaultAttempts = 0;
    let sidestepTicks = 0;
    let reacquires = 0;
    let prevRx = 0.0;
    let lastDoorSigScore = 0.0;
    let phase = "acquire_target";
    let dockTrigger = null;

    const initCorridor = readCorridor9(ctx.obs);
    let sweepDir = computeCorridorSearchGuidance(initCorridor, 1.0).panSign;
    let sweepPhaseSec = 0.0;
    // FSM v230i (#2521 + #2524): Rolling-Horizon Frontier Waypoint + Active Peripheral Look-Around Sweeps!
    let frontierGoal = null;
    let frontierAgeSec = 0.0;
    let frontierReplans = 0;
    let frontierLookPhaseSec = 0.0;
    let frontierLookDir = sweepDir >= 0 ? 1.0 : -1.0;
    let frontierPrevRx = 0.0;
    let frontierPivotActive = false;

    function publishLockTargetBeacon(beaconOrNull) {
      const pub = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
      if (pub && typeof pub.publishBevTarget === "function") {
        return pub.publishBevTarget(beaconOrNull);
      }
      globalThis.__FSM_BEV_TARGET__ = beaconOrNull && beaconOrNull.active ? beaconOrNull : null;
      return globalThis.__FSM_BEV_TARGET__;
    }

    function publishLockedCarBeacon(curObs) {
      const pub = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
      if (pub && typeof pub.estimateCarTargetBeacon === "function") {
        return pub.estimateCarTargetBeacon(curObs, track);
      }
      return null;
    }

    function publishLockApproachPath(targetBeacon, steerLx, gridObj, numPts) {
      const pub = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
      if (!pub || typeof pub.sampleSmoothApproachPath !== "function") return null;
      if (!targetBeacon || !targetBeacon.active) {
        if (typeof pub.publishBevPath === "function") pub.publishBevPath(null);
        return null;
      }
      const pts = pub.sampleSmoothApproachPath(targetBeacon.fwdM, targetBeacon.latM, steerLx, gridObj, numPts);
      return typeof pub.publishBevPath === "function" ? pub.publishBevPath(pts) : pts;
    }

    function extractBevGridForFrontier(bevObj) {
      if (!bevObj || typeof bevObj !== "object") return null;
      const mpc = globalThis.__FSM_LATTICE_MPC__;
      if (mpc && typeof mpc.extractGrid === "function") {
        const g = mpc.extractGrid(bevObj);
        if (g) return g;
      }
      if (bevObj.grid && (bevObj.grid.length === 112 * 64 || bevObj.grid.length === 96 * 64)) {
        return { data: bevObj.grid, w: 64, h: bevObj.grid.length / 64 };
      }
      return null;
    }

    function estimateCandidateWorldPos(det) {
      const cx = clamp(Number(det && det.cx !== undefined ? det.cx : 0.50), 0.04, 0.96);
      const area = clamp(Number(det && det.area !== undefined ? det.area : 0.04), 0.005, 0.70);
      const hasDist = det && det.dist !== undefined && det.dist !== null && Number.isFinite(Number(det.dist));
      const distM = hasDist
        ? clamp(2.0 + clamp(Number(det.dist), 0.0, 1.0) * 20.0, 2.0, 24.0)
        : clamp(2.6 / Math.sqrt(Math.max(area, 0.006)), 2.0, 24.0);
      const bear = clamp((cx - 0.50) * 2.0, -1.0, 1.0) * 0.66;
      return {
        fwdM: round4(Math.max(1.2, distM * Math.cos(bear))),
        latM: round4(distM * Math.sin(bear)),
        distM: round4(distM),
      };
    }

    const allowDryLandSquareVault = Boolean(c.enableDryLandSquareVault === true);
    let passByTurnActive = false;
    let passByTurnSec = 0.0;
    let passByTurnCooldownSec = 0.0;
    let passByCloseDropoutSec = 0.0;
    let passByStepInLeftSec = 0.0;
    let frontierBlockedSec = 0.0;
    // FSM v230o (#2627 + #2629 #2/#3/#4 + #2630):
    // 1) Physical snag / pillar sidestep (`pos:lock_pillar_sidestep`, ZERO square jump!)
    // 2) Closed-loop 3-signal closing-in monitor (`0.5s` sample / `3.0s` BEV topo detour / `5.5s` 15s blacklist)
    // 3) 5-slot ego-frame `rememberedCars[]` spatial memory ring (`60s` TTL, `<= 28m`) + `15s` unreachable blacklist!
    let pillarSnagSec = 0.0;
    let pillarSidestepLeftSec = 0.0;
    let pillarSidestepSign = 1.0;
    let pillarSidestepCooldownSec = 0.0;
    let pillarSidestepCount = 0;
    let progressBestDistM = 99.0;
    let progressBestArea = 0.0;
    let progressBestVehFrac = 0.0;
    let progressBestBinDepth = 1.0;
    let progressSampleAccumSec = 0.0;
    let noClosingProgressSec = 0.0;
    let topoDetourLeftSec = 0.0;
    let topoDetourSign = 1.0;
    let lastLockedWasMeasuredDist = false;
    let phantomRememberedZeroVehSec = 0.0;

    const getRememberedCars = getRememberedCarsShared;
    const getBlacklistedCars = getBlacklistedCarsShared;
    function clearSpatialCarMemory() {
      globalThis.__FSM_REMEMBERED_CARS__ = [];
      globalThis.__FSM_BLACKLISTED_CARS__ = [];
      globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = null;
    }
    const isCarPosBlacklisted = isCarPosBlacklistedShared;
    function pruneRememberedCarNear(fwdM, latM, radiusM) {
      const rad = Number.isFinite(Number(radiusM)) ? Number(radiusM) : 4.5;
      const rem = getRememberedCars();
      for (let i = rem.length - 1; i >= 0; i--) {
        const r = rem[i];
        if (!r) { rem.splice(i, 1); continue; }
        if (Math.hypot(r.fwdM - fwdM, r.latM - latM) <= rad) {
          rem.splice(i, 1);
        }
      }
    }
    function blacklistCarPos(fwdM, latM, ttlOverride, radiusOverride) {
      const bl = getBlacklistedCars();
      const f = round4(fwdM);
      const l = round4(latM);
      const ttlUse = (ttlOverride !== undefined && Number.isFinite(Number(ttlOverride))) ? Number(ttlOverride) : 15.0;
      const radUse = (radiusOverride !== undefined && Number.isFinite(Number(radiusOverride))) ? Number(radiusOverride) : 4.5;
      let updated = false;
      for (let i = 0; i < bl.length; i++) {
        if (bl[i] && Math.hypot(bl[i].fwdM - f, bl[i].latM - l) <= 3.5) {
          bl[i].fwdM = f;
          bl[i].latM = l;
          bl[i].ttlSec = Math.max(Number(bl[i].ttlSec) || 0, ttlUse);
          if (radiusOverride !== undefined) {
            bl[i].radiusM = Math.max(Number(bl[i].radiusM) || 4.5, radUse);
          }
          updated = true;
          break;
        }
      }
      if (!updated) {
        const entryBl = radiusOverride !== undefined
          ? { fwdM: f, latM: l, ttlSec: ttlUse, radiusM: radUse }
          : { fwdM: f, latM: l, ttlSec: ttlUse };
        bl.push(entryBl);
        if (bl.length > 8) bl.shift();
      }
      const rem = getRememberedCars();
      const pruneRad = Math.max(4.0, radUse);
      for (let i = rem.length - 1; i >= 0; i--) {
        if (rem[i] && Math.hypot(rem[i].fwdM - f, rem[i].latM - l) <= pruneRad) {
          rem.splice(i, 1);
        }
      }
    }
    const deadReckonSpatialLists = deadReckonSpatialListsShared;
    function recordRememberedCarCandidates(cands, isOwnFn, isYachtFn, isGlassFn) {
      if (!Array.isArray(cands) || cands.length === 0) return;
      const rem = getRememberedCars();
      for (let i = 0; i < cands.length; i++) {
        const cand = cands[i];
        if (!cand || typeof cand !== "object") continue;
        if (cand.area !== undefined && cand.area !== null && Number.isFinite(Number(cand.area)) && Number(cand.area) < 0.015) continue;
        if (isOwnFn && isOwnFn(cand)) continue;
        if (isYachtFn && isYachtFn(cand)) continue;
        if (isGlassFn && isGlassFn(cand)) continue;
        const pos = estimateCandidateWorldPos(cand);
        if (pos.distM > 26.0 || isCarPosBlacklisted(pos.fwdM, pos.latM)) continue;
        let matchedIdx = -1;
        for (let j = 0; j < rem.length; j++) {
          if (Math.hypot(rem[j].fwdM - pos.fwdM, rem[j].latM - pos.latM) <= 3.5) {
            matchedIdx = j;
            break;
          }
        }
        if (matchedIdx >= 0) {
          rem[matchedIdx].fwdM = round4(0.5 * rem[matchedIdx].fwdM + 0.5 * pos.fwdM);
          rem[matchedIdx].latM = round4(0.5 * rem[matchedIdx].latM + 0.5 * pos.latM);
          rem[matchedIdx].distM = round4(Math.hypot(rem[matchedIdx].fwdM, rem[matchedIdx].latM));
          rem[matchedIdx].area = Math.max(Number(rem[matchedIdx].area) || 0.04, Number(cand.area) || 0.04);
          rem[matchedIdx].ttlSec = 60.0;
          rem[matchedIdx].inFovMissingSec = 0.0;
        } else {
          rem.push({
            fwdM: pos.fwdM,
            latM: pos.latM,
            distM: pos.distM,
            area: Number(cand.area) || 0.04,
            ttlSec: 60.0,
            inFovMissingSec: 0.0,
            label: "Remembered Car",
          });
          if (rem.length > 5) {
            let evictIdx = 0;
            let worstScore = -1e9;
            for (let j = 0; j < rem.length; j++) {
              const scEv = rem[j].distM + (60.0 - rem[j].ttlSec) * 0.25;
              if (scEv > worstScore) { worstScore = scEv; evictIdx = j; }
            }
            rem.splice(evictIdx, 1);
          }
        }
      }
    }
    function pickClosestRememberedCar(ownCarCloseNow, pcNow) {
      const rem = getRememberedCars();
      let best = null;
      let bestDist = 99.0;
      for (let i = 0; i < rem.length; i++) {
        const r = rem[i];
        if (!r || r.ttlSec <= 0 || r.distM > 28.0) continue;
        if (isCarPosBlacklisted(r.fwdM, r.latM)) continue;
        if (ownCarCloseNow && pcNow && r.fwdM > -1.0) {
          const rBear = clamp(Math.atan2(r.latM, Math.max(0.5, r.fwdM)) / 0.66, -1.0, 1.0);
          if (Math.abs(rBear - pcNow.bearing) < 0.45 && r.distM <= 12.0) continue;
        }
        if (r.distM < bestDist) {
          bestDist = r.distM;
          best = r;
        }
      }
      return best;
    }
    function hasExplicitDoorOcr(obsD) {
      if (!obsD || typeof obsD !== "object") return false;
      if (obsD.s1 === "menu" || obsD.s1 === "map") return false;
      const fields = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
      let combined = "";
      for (let i = 0; i < fields.length; i++) {
        const v = fields[i];
        if (!v) continue;
        combined += " " + (Array.isArray(v) ? v.join(" ") : String(v));
      }
      if (!combined) return false;
      if (combined.indexOf("關閉") >= 0 || combined.indexOf("打開") >= 0) return false;
      return Boolean(
        combined.indexOf("勾門鎖") >= 0 ||
        combined.indexOf("勾車鎖") >= 0 ||
        combined.indexOf("複製鑰匙") >= 0 ||
        combined.indexOf("鑰匙複製器") >= 0 ||
        combined.indexOf("撬開") >= 0 ||
        combined.indexOf("解鎖車門") >= 0
      );
    }
    function resetApproachProgressMonitor() {
      progressBestDistM = 99.0;
      progressBestArea = 0.0;
      progressBestVehFrac = 0.0;
      progressBestBinDepth = 1.0;
      progressSampleAccumSec = 0.0;
      noClosingProgressSec = 0.0;
      topoDetourLeftSec = 0.0;
      topoDetourSign = 1.0;
      lastLockedWasMeasuredDist = false;
    }
    function seedApproachProgressMonitor(obsInit, corrInit, detInit) {
      const posInit = detInit ? estimateCandidateWorldPos(detInit) : { distM: Math.hypot(track.stickyCarFwdM, track.stickyCarLatM) };
      progressBestDistM = posInit.distM;
      lastLockedWasMeasuredDist = Boolean(detInit && detInit.dist !== undefined);
      const vfI = (obsInit && obsInit.vehFrac !== undefined && Number(obsInit.vehFrac) >= 0) ? Number(obsInit.vehFrac) : 0.0;
      const lvI = (obsInit && obsInit.lowerCenterVehFrac !== undefined && Number(obsInit.lowerCenterVehFrac) >= 0) ? Number(obsInit.lowerCenterVehFrac) : 0.0;
      progressBestArea = Math.max(track.emaArea, vfI * 0.55, lvI * 0.70);
      progressBestVehFrac = vfI;
      const binIdxI = clamp(Math.round(((track.emaCx - 0.50) * 2.0) * 4.0 + 4.0), 0, 8);
      progressBestBinDepth = (corrInit && Array.isArray(corrInit.D) && Number.isFinite(Number(corrInit.D[binIdxI])))
        ? Number(corrInit.D[binIdxI]) : 1.0;
      progressSampleAccumSec = 0.0;
      noClosingProgressSec = 0.0;
      topoDetourLeftSec = 0.0;
    }

    function clearStickyCar() {
      track.stickyCarActive = false;
      track.stickyCarTtlSec = 0.0;
      track.stickyCarDropoutSec = 0.0;
      track.stickyCarFastGoneSec = 0.0;
      track.dipStreak = 0;
      passByTurnActive = false;
      passByTurnSec = 0.0;
      passByStepInLeftSec = 0.0;
      pillarSnagSec = 0.0;
      pillarSidestepLeftSec = 0.0;
      resetApproachProgressMonitor();
    }

    function predictedStickyCx() {
      if (!track.stickyCarActive) return clamp(track.emaCx, 0.04, 0.96);
      const fS = Number(track.stickyCarFwdM) || 0.0;
      const lS = Number(track.stickyCarLatM) || 0.0;
      const bear = fS < 0.0
        ? (Math.abs(lS) < 0.08 ? (sweepDir >= 0 ? Math.PI : -Math.PI) : Math.atan2(lS, fS))
        : Math.atan2(lS, Math.max(0.8, fS));
      return clamp(0.50 + (bear / 0.66) * 0.50, 0.04, 0.96);
    }

    function anchorOrUpdateStickyCar(det, isInitialLock) {
      if (!det) return;
      const pos = estimateCandidateWorldPos(det);
      const label = det.source === "stage53_parked_car" ? "Sellable Car" : "Target Car";
      if (isInitialLock || !track.stickyCarActive) {
        track.stickyCarActive = true;
        track.stickyCarFwdM = pos.fwdM;
        track.stickyCarLatM = pos.latM;
        track.stickyCarTtlSec = 4.5;
        track.stickyCarDropoutSec = 0.0;
        track.stickyCarFastGoneSec = 0.0;
        track.stickyCarLabel = label;
      } else {
        track.stickyCarFwdM = round4(track.stickyCarFwdM + 0.35 * (pos.fwdM - track.stickyCarFwdM));
        track.stickyCarLatM = round4(track.stickyCarLatM + 0.35 * (pos.latM - track.stickyCarLatM));
        track.stickyCarTtlSec = 4.5;
        track.stickyCarDropoutSec = 0.0;
        track.stickyCarFastGoneSec = 0.0;
        if (det.source === "stage53_parked_car") track.stickyCarLabel = "Sellable Car";
      }
    }

    function predictStickyCarMotion(curObs, cmdLy, cmdRx, dtStep) {
      if (!track.stickyCarActive || dtStep <= 0) return;
      const oNow = curObs && typeof curObs === "object" ? curObs : {};
      const bNow = readObsBevLock(oNow);
      const hasEgoS = oNow.egoSpeed !== undefined && oNow.egoSpeed !== null && Number.isFinite(Number(oNow.egoSpeed));
      const egoS = hasEgoS ? Math.max(0.0, Number(oNow.egoSpeed)) : 0.0;
      const motS = Number(oNow.motionEma !== undefined && oNow.motionEma !== null ? oNow.motionEma : oNow.motion) || 0.0;
      const hasFlowS = oNow.flowMagMean !== undefined && oNow.flowMagMean !== null && Number.isFinite(Number(oNow.flowMagMean));
      const flowS = hasFlowS ? Number(oNow.flowMagMean) : 0.0;
      const movingPhys = Boolean(
        (hasEgoS && egoS > 0.01) ||
        motS >= 0.35 ||
        (hasFlowS && flowS >= 0.008) ||
        (!hasEgoS && !hasFlowS && motS <= 0 && cmdLy <= -0.20)
      );
      let stepFwdM = 0.0;
      if (movingPhys && cmdLy <= -0.20) {
        const spdMps = (hasEgoS && egoS > 0.01) ? clamp(egoS * 18.0, 0.8, 4.5) : clamp(-cmdLy * 3.2, 0.8, 3.6);
        stepFwdM = spdMps * dtStep;
      }
      const visYaw = (bNow && bNow.visualYawRadS !== undefined && bNow.visualYawRadS !== null && Number.isFinite(Number(bNow.visualYawRadS)))
        ? Number(bNow.visualYawRadS)
        : NaN;
      const flowYaw = (oNow.flowYawRate !== undefined && oNow.flowYawRate !== null && Number.isFinite(Number(oNow.flowYawRate)))
        ? Number(oNow.flowYawRate)
        : NaN;
      const measuredYaw = (Number.isFinite(visYaw) && Math.abs(visYaw) >= 0.03 && Math.abs(visYaw) <= 3.0)
        ? visYaw
        : ((Number.isFinite(flowYaw) && Math.abs(flowYaw) >= 0.03 && Math.abs(flowYaw) <= 3.0) ? flowYaw : NaN);
      const yawRate = Number.isFinite(measuredYaw)
        ? measuredYaw
        : (Number(cmdRx) || 0.0) * 1.35;
      const dYaw = yawRate * dtStep;
      const cosY = Math.cos(-dYaw);
      const sinY = Math.sin(-dYaw);
      const sFwd = track.stickyCarFwdM - stepFwdM;
      const sLat = track.stickyCarLatM;
      track.stickyCarFwdM = round4(clamp(sFwd * cosY - sLat * sinY, -3.0, 28.0));
      track.stickyCarLatM = round4(clamp(sFwd * sinY + sLat * cosY, -16.0, 16.0));
    }

    function associateStickyCarCandidate(cands) {
      if (!track.stickyCarActive || !Array.isArray(cands) || cands.length === 0) return null;
      const predCx = predictedStickyCx();
      let bestCand = null;
      let bestDistM = 1e9;
      let bestDCx = 1e9;
      for (let i = 0; i < cands.length; i++) {
        const cand = cands[i];
        if (!cand || typeof cand !== "object") continue;
        const pos = estimateCandidateWorldPos(cand);
        const dWorldM = Math.hypot(pos.fwdM - track.stickyCarFwdM, pos.latM - track.stickyCarLatM);
        const dCx = Math.abs(Number(cand.cx) - predCx);
        if (dWorldM <= 4.5 || dCx <= 0.25) {
          if (dWorldM < bestDistM - 0.15 || (Math.abs(dWorldM - bestDistM) <= 0.15 && dCx < bestDCx)) {
            bestDistM = dWorldM;
            bestDCx = dCx;
            bestCand = cand;
          }
        }
      }
      return bestCand;
    }

    function lockOrUpdateTrack(det, dt, alphaOverride) {
      const wasLocked = track.locked;
      const alpha = !wasLocked
        ? 1.0
        : (alphaOverride !== undefined ? alphaOverride : resolveLiveConfig().emaAlpha);
      const prevCx = track.emaCx;
      track.emaCx = clamp(prevCx + alpha * (det.cx - prevCx), 0.0, 1.0);
      track.emaCy = clamp(track.emaCy + alpha * (det.cy - track.emaCy), 0.0, 1.0);
      track.emaW = wasLocked ? (track.emaW + alpha * (det.w - track.emaW)) : det.w;
      track.emaH = wasLocked ? (track.emaH + alpha * (det.h - track.emaH)) : det.h;
      track.emaArea = wasLocked ? (track.emaArea + alpha * (det.area - track.emaArea)) : det.area;
      if (wasLocked && dt > 1e-4) {
        const instVel = clamp((track.emaCx - prevCx) / dt, -2.5, 2.5);
        track.emaVelCx = clamp(0.55 * track.emaVelCx + 0.45 * instVel, -2.5, 2.5);
      } else {
        track.emaVelCx = 0.0;
      }
      track.locked = true;
      track.source = det.source;
      if (det.conf > track.peakConf) track.peakConf = det.conf;
      track.lastBox = det.box.slice();
      track.dropoutSec = 0.0;
      anchorOrUpdateStickyCar(det, !wasLocked);
    }

    function evaluateDockCondition(obs, corridor, o, dt) {
      const uC = corridor.hood[1];
      const uMin = Math.min(corridor.hood[0], corridor.hood[1], corridor.hood[2]);
      const vehFrac = (obs && obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0) ? Number(obs.vehFrac) : -1.0;
      const lowerVeh = (obs && obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0)
        ? Number(obs.lowerCenterVehFrac)
        : -1.0;
      const snapVehNow = parseNearestVeh(obs, o.maintainConfMin);
      // Epoch 11 Mid-Run Hotfix #1: NEVER let a 1-frame VisionV31 `qteCls===1` blip on a hotel glass door / pedestrian
      // dock in 2 steps when live vehicle segmentation confirms 0% car pixels (`vehFrac<0.04 && lowerVeh<0.04`)!
      const hasExplicitVehSeg = vehFrac >= 0 && lowerVeh >= 0;
      const parkedTargetPresent = Boolean(
        obs && obs.traffic && obs.traffic.parkedCarTarget &&
        obs.traffic.parkedCarTarget.present === true &&
        (Number(obs.traffic.parkedCarTarget.area) || 0) >= 0.015
      );
      // v142-pit167 (#1152 E167 c06): Live Swift (`NativeChiakiSession.swift:2097`) omits `lowerCenterVehFrac`
      // (`-1`) while sending live `vehFrac`. Reject empty-air `qteCls === 1` blips on concrete walls/dumpsters
      // (`vehFrac < 0.03`, no close vehicle box `area >= 0.025` / parkedTarget `>= 0.015`) — including stale
      // distant `0.006` specks across the street — instead of phantom-docking 6x in a row!
      const hasLiveEmptyVehSeg = vehFrac >= 0 && vehFrac < 0.03 && (lowerVeh < 0 || lowerVeh < 0.04);
      const hasCloseVehBoxNow = Boolean(
        (snapVehNow && Number(snapVehNow.area) >= 0.025) ||
        (track.locked && track.emaArea >= 0.025)
      );
      // v150-pit177 (#1209/#1210 E177 c01 f=3171 dark reflective glass alcove `qteCls=1` hallucination!):
      // Dark storefront glass triggers BOTH `qteCls=1` AND faint `vehFrac=0.06..0.08` while `obs.traffic`
      // confirms zero car (`!egoCarVisible, cov<0.10, !parkedTargetPresent, !hasCloseVehBoxNow`) AND
      // `corridorRoad9` confirms zero forward road (`maxRoad9 < 0.10`)! Real street cars have `vf>=0.13` & `maxR>=0.86`,
      // and indoor garage cars have `egoCarVisible=true, cov>=0.75, vf>=0.14` — 0% FP!
      const r9Dock = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
      let maxRoad9Dock = -1.0;
      if (r9Dock) {
        maxRoad9Dock = 0.0;
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(r9Dock[ri]) || 0.0;
          if (rv > maxRoad9Dock) maxRoad9Dock = rv;
        }
      }
      const egoVisDock = Boolean(obs && obs.traffic && obs.traffic.egoCarVisible === true);
      const egoCovDock = (obs && obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage)))
        ? Number(obs.traffic.egoCarCoverage) : 0.0;
      const hasRealDetectorBoxNow = Boolean(
        (snapVehNow && Number(snapVehNow.area) >= 0.025) ||
        (track.locked && track.dropoutSec < 0.05 && track.source !== "semantic_veh_frac" && track.source !== "road_depth_dip" && track.emaArea >= 0.025 && (vehFrac < 0 || vehFrac >= 0.08))
      );
      const glassAlcoveFalseQte1 = Boolean(
        obs && obs.traffic && typeof obs.traffic === "object" &&
        !egoVisDock &&
        egoCovDock < 0.10 &&
        !parkedTargetPresent &&
        !hasRealDetectorBoxNow &&
        vehFrac >= 0 && vehFrac < 0.12 &&
        maxRoad9Dock >= 0 && maxRoad9Dock < 0.10
      );
      // v158-pit185 (#1266 E185 c04..c06 `PEACOCK BAY` hotel lobby `[△] 現金` & checkered tile 2,317-frame phantom dock cure!):
      // Inside a building lobby, `corridorRoad9` is zero (`maxRoad9Dock < 0.10`), `roadFrac < 0.14`, `egoCarVisible === false`
      // (even if brown wood desks produce noisy `egoCarCoverage = 0.10..0.20`!), `vehFrac < 0.12`, and no live parked/large
      // sedan box exists. Never let stale `track.emaArea` or reception-desk `[△] 現金` (`qteCls === 1`) dock!
      const carsDock = (obs && obs.traffic && Array.isArray(obs.traffic.cars)) ? obs.traffic.cars : null;
      const hasLiveLargeSedanBoxDock = Boolean(
        carsDock
          ? carsDock.some((cItem) => cItem && !cItem.isOversizedCommercial && (Number(cItem.area) || 0) >= 0.06)
          : (snapVehNow && Number(snapVehNow.area) >= 0.06)
      );
      const parkedLargeIndoorCarDock = Boolean(
        obs && obs.traffic && obs.traffic.parkedCarTarget &&
        obs.traffic.parkedCarTarget.present === true &&
        (Number(obs.traffic.parkedCarTarget.area) || 0) >= 0.06
      );
      const rawOcrDock = obs && (obs.v3LiveOCRSample || obs.ocrText || obs.hudText);
      const ocrDockStr = Array.isArray(rawOcrDock) ? rawOcrDock.join(" ")
        : (rawOcrDock && typeof rawOcrDock === "object" ? JSON.stringify(rawOcrDock) : String(rawOcrDock || ""));
      const indoorCashPromptVeto = Boolean(
        ocrDockStr && /現金|收銀|櫃檯|cash\s*register|\bcash\b/i.test(ocrDockStr) &&
        !egoVisDock &&
        (maxRoad9Dock < 0 || maxRoad9Dock < 0.15) &&
        (vehFrac < 0 || vehFrac < 0.15)
      );
      const rfDockVal = (obs && obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)))
        ? Number(obs.roadFrac) : -1.0;
      const realIndoorEgoCarDock = Boolean(egoVisDock && egoCovDock >= 0.50 && (vehFrac < 0 || vehFrac >= 0.12));
      const indoorZeroRoadNoCar = Boolean(
        indoorCashPromptVeto || (
          maxRoad9Dock >= 0 && maxRoad9Dock < 0.10 &&
          !realIndoorEgoCarDock &&
          !parkedLargeIndoorCarDock &&
          !hasLiveLargeSedanBoxDock &&
          vehFrac >= 0 && (
            ((rfDockVal < 0 || rfDockVal < 0.14) && vehFrac < 0.12) ||
            (rfDockVal >= 0 && rfDockVal < 0.06 && vehFrac < 0.22)
          )
        )
      );
      // FSM v233d P1 #3 (#3230 E365 c06 Graffiti/Mural Wall False Dock Cure):
      // Painted graffiti walls generate tiny `0.018..0.023` edge/mural blobs + noisy `qteCls=1` (`0.51..0.58`) while
      // `!egoCarVisible`, low `egoCov < 0.12`, `vehFrac < 0.12`, zero door OCR, and either zero road (`maxRoad9 < 0.10`)
      // OR ultra-sparse `vehFrac < 0.085 && egoCov < 0.05` — refuse to dock while keeping all real street/garage cars intact!
      const pkDockObjMural = (obs && obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true)
        ? obs.traffic.parkedCarTarget : null;
      const hasCenteredSubstantialParkedDock = Boolean(
        pkDockObjMural &&
        (Number(pkDockObjMural.area) || 0) >= 0.028 &&
        Math.abs(Number(pkDockObjMural.cx) || 0) <= 0.72
      );
      const muralWallFalseDock = Boolean(
        obs && obs.traffic && typeof obs.traffic === "object" &&
        !hasExplicitDoorOcr(obs) &&
        !egoVisDock &&
        egoCovDock < 0.12 &&
        !hasCenteredSubstantialParkedDock &&
        !hasLiveLargeSedanBoxDock &&
        vehFrac >= 0 && vehFrac < 0.12 && (
          (maxRoad9Dock >= 0 && maxRoad9Dock < 0.10) ||
          (vehFrac < 0.085 && egoCovDock < 0.05)
        )
      );
      const emptyAirNoCarNow = (
        (hasExplicitVehSeg && vehFrac < 0.04 && lowerVeh < 0.04 && !snapVehNow && !track.locked) ||
        (hasLiveEmptyVehSeg && !parkedTargetPresent && !hasCloseVehBoxNow) ||
        glassAlcoveFalseQte1 ||
        indoorZeroRoadNoCar ||
        muralWallFalseDock
      );
      if (hasTrunkPryOrCloseOcrLock(obs) || inspectCloseOversizedTrailerTrap(obs).trapped) {
        closeContactStreakSec = 0.0;
        return null;
      }
      const sameSpotCooldownNow = Number.isFinite(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) && globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ > 0;
      // FSM v230p (#2648 #3 — exact 1:1 parity with `steal_car.js` `own_red_suv_steal_veto`!):
      // Never return `target_docked` when `egoVehicle` / `cars[]` / `inspectEgoVehicleClass` triggers
      // `own_red_suv_steal_veto` (`egoOwnRedSuvRisk || (egoRedFrac >= 0.18 && cov >= 0.20)`), eliminating
      // 0-tick `lock_and_approach_target -> steal_car (own_red_suv_steal_veto)` ping-pong!
      const evDockOwn = (obs && obs.traffic && obs.traffic.egoVehicle && typeof obs.traffic.egoVehicle === "object")
        ? obs.traffic.egoVehicle : null;
      const C_dockOwn = globalThis.__FSM_DRIVING_CORE__;
      const clsDockOwn = (C_dockOwn && typeof C_dockOwn.inspectEgoVehicleClass === "function") ? C_dockOwn.inspectEgoVehicleClass(obs) : null;
      const ownRedDockVetoNow = Boolean(
        (clsDockOwn && clsDockOwn.ownRedSuv) ||
        (evDockOwn && (evDockOwn.egoOwnRedSuvRisk === true || ((Number(evDockOwn.egoRedFrac) || 0) >= 0.18 && egoCovDock >= 0.20))) ||
        (obs && obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true && obs.traffic.parkedCarTarget.isOwnRedSuvRisk === true)
      );
      if (ownRedDockVetoNow) {
        closeContactStreakSec = 0.0;
        return null;
      }
      // FSM v231b (#2791 — Zero re-dock ping-pong on a freshly blacklisted failed door!):
      // 1) If the candidate car directly in front of Jason is blacklisted in `__FSM_BLACKLISTED_CARS__`,
      //    strictly refuse to dock (`qte_door_prompt`, `cv_door_prompt_sig`, `close_vehicle_contact`, `close_bbox_contact`)!
      // 2) During the 3.5s post-lockpick-fail dock cooldown (`__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ > 0`), NEVER
      //    blind-dock on a <= 3.5m residual door prompt while `!track.locked` (once `acquire_target` acquires &
      //    tracks a DIFFERENT non-blacklisted car, `track.locked === true` so the new car docks immediately!).
      const dockCandidatePos = snapVehNow
        ? estimateCandidateWorldPos(snapVehNow)
        : (track.stickyCarActive
          ? { fwdM: track.stickyCarFwdM, latM: track.stickyCarLatM }
          : { fwdM: 2.0, latM: 0.0 });
      const pkDockPos = (obs && obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true)
        ? estimateCandidateWorldPos(obs.traffic.parkedCarTarget)
        : null;
      const postFailDockCooldownNow = Number.isFinite(globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__) && globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ > 0;
      const isWeakSyntheticTrack = !track.locked || track.source === "semantic_veh_frac" || track.source === "depth_dip";
      if (
        isBlockedByPostBailoutLockoutShared(obs, null) ||
        isCarPosBlacklisted(dockCandidatePos.fwdM, dockCandidatePos.latM) ||
        (pkDockPos && isCarPosBlacklisted(pkDockPos.fwdM, pkDockPos.latM)) ||
        (postFailDockCooldownNow && isWeakSyntheticTrack && (
          Math.hypot(dockCandidatePos.fwdM, dockCandidatePos.latM) <= 3.5 ||
          (pkDockPos && Math.hypot(pkDockPos.fwdM, pkDockPos.latM) <= 3.5) ||
          isCarPosBlacklisted(2.0, 0.0)
        ))
      ) {
        closeContactStreakSec = 0.0;
        return null;
      }
      const explicitDoorOcrDock = hasExplicitDoorOcr(obs);
      // FSM v232h (#2933 E337 P0 #1B — `c05/c06` seated engine-off pickup `egoCov=0.74, qteCls=1` non-dock guard):
      // Never dock into `steal_car` (`triangle` self-eject!) while stationary inside a high-coverage chase-cam car
      // (`egoCarVisible && egoCarCoverage >= 0.60 && !protagonistStandingVisible && !doorOCR`) — wait cleanly for
      // `__FSM_SEATED_HIGH_EGOCOV_SEC__ >= 1.5s` to route straight into `3d` (R) ignition + `r2=0.55` crank!
      {
        const hasMmDk = obs && obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const hasFlDk = obs && obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const motDk = Number(obs && (obs.motionEma !== undefined && obs.motionEma !== null ? obs.motionEma : obs.motion)) || 0.0;
        const seatedHighEgoNoDock = Boolean(
          obs && obs.s1 === "on_foot" &&
          egoVisDock &&
          (Number(obs.traffic && obs.traffic.egoCarCoverage) || 0.0) >= 0.60 &&
          obs.protagonistStandingVisible !== true &&
          !explicitDoorOcrDock &&
          (hasMmDk || hasFlDk) &&
          (!hasMmDk || Number(obs.minimapDiff) < 0.50) &&
          (!hasFlDk || Number(obs.flowMagMean) < 0.018) &&
          motDk < 1.2
        );
        if (seatedHighEgoNoDock || Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) {
          closeContactStreakSec = 0.0;
          return null;
        }
      }
      // FSM v232e (#2894 E334 P0 #2 — Phantom Loading-Dock Alcove Steal & Behind-Jason `fwdM < 0` Hard Veto):
      // 1) Hard-veto `2c` (`dock_at_door`) whenever the locked target is BEHIND Jason (`fwdM < 0`) with no live forward
      //    `parkedCarTarget` and no explicit door OCR (also clears stale behind-Jason sticky target!).
      // 2) Hard-veto `2c` whenever live `obs.traffic` confirms `!pct.present && vehFrac < 0.05 && !egoCarVisible`
      //    and no explicit door OCR is visible!
      const globalCarBeaconDock = (
        globalThis.__FSM_BEV_TARGET__ &&
        typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
        globalThis.__FSM_BEV_TARGET__.active === true &&
        globalThis.__FSM_BEV_TARGET__.kind === "car"
      ) ? globalThis.__FSM_BEV_TARGET__ : null;
      const lockedBehindJasonDock = Boolean(
        !parkedTargetPresent &&
        !egoVisDock &&
        !explicitDoorOcrDock && (
          (track.stickyCarActive && Number(track.stickyCarFwdM) < 0) ||
          (globalCarBeaconDock && Number(globalCarBeaconDock.fwdM) < 0)
        )
      );
      if (lockedBehindJasonDock) {
        // Refuse 2c dock while target is behind Jason (`fwdM < 0`), WITHOUT wiping `stickyCar` so `1a`
        // recalled-car 180° pivot (`Gate #57`) still turns cleanly to face remembered cars!
        closeContactStreakSec = 0.0;
        return null;
      }
      const trafficZeroVehWallDock = Boolean(
        obs && obs.traffic && typeof obs.traffic === "object" &&
        !parkedTargetPresent &&
        !egoVisDock &&
        !explicitDoorOcrDock &&
        vehFrac >= 0 && vehFrac < 0.05
      );
      if (trafficZeroVehWallDock) {
        closeContactStreakSec = 0.0;
        return null;
      }
      if (Number(obs && obs.qteCls) === 1 && !emptyAirNoCarNow) {
        // FSM v232f (#2907 E335 P0 — Unified Distance Contract `<= 4.8m` dock / `> 5.2m` steal veto):
        // Remove the `track.source === "stage53_parked_car"` gap! Check ALL distance sources (`stickyDockDistM`,
        // live `estimateCarTargetBeacon`, `globalCarBeaconDock`, and `pkDockDistM`) against `> 4.8m` (strictly
        // `<= steal_car.js`'s `5.2m` threshold) on real corridor telemetry without door OCR — AND honor
        // `__FSM_SUPPRESS_QTE1_DOCK_SEC__ > 0` so `dock_at_door <-> steal_car(tooFarForSteal)` can NEVER livelock!
        const hasRealCorridorD9Dock = Boolean(Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length >= 9);
        const pkDockObj = (obs && obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true)
          ? obs.traffic.parkedCarTarget : null;
        const pkDockDistM = (pkDockObj && Number.isFinite(Number(pkDockObj.dist)))
          ? (2.0 + clamp(Number(pkDockObj.dist), 0.0, 1.0) * 20.0) : NaN;
        const pkDockArea = pkDockObj ? (Number(pkDockObj.area) || 0.0) : 0.0;
        const stickyDockDistM = (track.stickyCarActive && Number(track.stickyCarFwdM) > 0)
          ? Math.hypot(Number(track.stickyCarFwdM) || 0.0, Number(track.stickyCarLatM) || 0.0) : NaN;
        const pubDockProbe = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
        const estDockBeacon = (track.locked && pubDockProbe && typeof pubDockProbe.estimateCarTargetBeacon === "function")
          ? pubDockProbe.estimateCarTargetBeacon(obs, track) : null;
        const estDockDistM = (estDockBeacon && estDockBeacon.active === true && Number(estDockBeacon.fwdM) > 0 && Number.isFinite(Number(estDockBeacon.latM)))
          ? Math.hypot(Number(estDockBeacon.fwdM), Number(estDockBeacon.latM)) : NaN;
        const globalCarDistDockM = (globalCarBeaconDock && Number(globalCarBeaconDock.fwdM) > 0 && Number.isFinite(Number(globalCarBeaconDock.latM)))
          ? Math.hypot(Number(globalCarBeaconDock.fwdM), Number(globalCarBeaconDock.latM)) : NaN;
        const semFallbackDockM = (!parkedTargetPresent && vehFrac >= 0 && vehFrac < 0.24)
          ? (vehFrac > 0.01 ? (2.6 / Math.sqrt(vehFrac)) : 99.0) : NaN;
        const effDistDockM = Number.isFinite(stickyDockDistM)
          ? stickyDockDistM
          : (Number.isFinite(estDockDistM)
            ? estDockDistM
            : (Number.isFinite(globalCarDistDockM)
              ? globalCarDistDockM
              : (Number.isFinite(pkDockDistM) ? pkDockDistM : semFallbackDockM)));
        const suppressQte1DockActive = Boolean(
          (Number(globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__) || 0.0) > 0.0 &&
          !explicitDoorOcrDock &&
          !egoVisDock &&
          corridor.rawD4 >= 0.35 &&
          uC >= 0.35 &&
          (vehFrac < 0 || vehFrac < 0.28)
        );
        const qte1TooFarFromDoor = Boolean(
          suppressQte1DockActive || (
            obs && obs.traffic && typeof obs.traffic === "object" &&
            hasRealCorridorD9Dock &&
            !explicitDoorOcrDock &&
            !egoVisDock &&
            corridor.rawD4 >= 0.40 &&
            uC >= 0.40 &&
            (vehFrac < 0 || vehFrac < 0.24) &&
            pkDockArea < 0.12 &&
            (track.source === "semantic_veh_frac" || track.source === "road_depth_dip" || track.emaArea < 0.12) &&
            Number.isFinite(effDistDockM) && effDistDockM > 4.8
          )
        );
        if (!qte1TooFarFromDoor && (!sameSpotCooldownNow || parkedTargetPresent || vehFrac >= 0.14)) {
          return "qte_door_prompt";
        }
      }
      if (indoorZeroRoadNoCar) {
        closeContactStreakSec = 0.0;
        return null;
      }
      const hasConfirmedVehTrack =
        (track.locked && (track.source === "nearest_veh" || track.peakConf >= o.acquireConfMin || vehFrac >= 0.18)) ||
        Boolean(snapVehNow && (snapVehNow.area >= 0.06 || snapVehNow.conf >= o.acquireConfMin));
      const hasCloseDoorContext =
        hasConfirmedVehTrack &&
        (vehFrac >= 0.09 ||
          lowerVeh >= 0.06 ||
          track.emaArea >= 0.065 ||
          (snapVehNow && snapVehNow.area >= 0.065));

      lastDoorSigScore = hasCloseDoorContext
        ? matchDoorPromptSig(ctx, o.doorPromptSig, o.doorPromptThresh)
        : 0.0;
      if (hasCloseDoorContext && lastDoorSigScore >= o.doorPromptThresh) {
        return "cv_door_prompt_sig";
      }

      // Pit Stop 33 (#599 Fix A.2 — c04 empty-brick-sidewalk phantom dock guard):
      // When live vehicle segmentation confirms ZERO car in frame (`vehFrac < 0.05 && lowerVeh < 0.05`)
      // AND there is NO live door prompt (`qteCls !== 1` and CV door prompt not matched) AND no live bbox on this tick,
      // STRICTLY REFUSE to enter `dock_at_door` — stay in `acquire_target` / walk toward road asphalt!
      if (((hasExplicitVehSeg && vehFrac < 0.05 && lowerVeh < 0.05) || (hasLiveEmptyVehSeg && !parkedTargetPresent)) && Number(obs && obs.qteCls) !== 1 && lastDoorSigScore < o.doorPromptThresh && !snapVehNow) {
        closeContactStreakSec = 0.0;
        return null;
      }

      // Mid-Run Hotfix #2 (Epoch 7 live_t6m30.jpg): standing parallel beside a car's driver door fills the lower-center
      // (`lowerVeh >= 0.35 && vehFrac >= 0.14`) while `upperHoodLCR` looks past the roof at 0.52..0.85 -> allow immediate dock!
      // Pit Stop 7 (#457) + Epoch 11 Mid-Run Hotfix #1: honor `suppressFlankingDockSec` (e.g. 7.0s) across ALL semantic/bbox
      // close-contact triggers after >=2 failed steal_car attempts so false glass-door / black-doormat segmentation NEVER re-docks in 2 steps!
      const suppressCloseSec = Number(c.suppressFlankingDockSec) || 0;
      const allowCloseContact = totalElapsed >= suppressCloseSec && !sameSpotCooldownNow;
      // FSM v235e (E416 c01 champagne-gold sedan `uC=0.78, d4=0.88, pk.area=0.246, pk.dist=0.031, egoCov=0.67, vf=0.30`
      // low-roof dock miss -> mouse_maze hood-climb 8.25m trap cure!):
      // Standing beside a sleek low-roof sedan, the 3rd-person camera looks OVER the roof (`uC>=0.70, rawD4>=0.75`)
      // and live Swift omits `lowerCenterVehFrac`, so `semanticClose`/`boxClose` stayed false for 5.7s until
      // `mouse_maze_escape` hijacked and climbed over the hood! Allow immediate point-blank sedan dock when live
      // Stage-5.3 `parkedCarTarget` (`isSedanCandidate, area>=0.16, dist<=0.12`) + `egoCarVisible (cov>=0.45)` +
      // `vehFrac>=0.18` triple-corroborate touching a stealable sedan (still gated by own-red/blacklist/trailer vetoes!).
      const pkLiveDock = (obs && obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true)
        ? obs.traffic.parkedCarTarget
        : null;
      const pointBlankSedanDock = Boolean(
        allowCloseContact &&
        pkLiveDock &&
        pkLiveDock.isSedanCandidate === true &&
        pkLiveDock.isOversizedCommercial !== true &&
        pkLiveDock.isOwnRedSuvRisk !== true &&
        pkLiveDock.isMovingFast !== true &&
        (Number(pkLiveDock.area) || 0) >= 0.16 &&
        Number.isFinite(Number(pkLiveDock.dist)) && Number(pkLiveDock.dist) <= 0.12 &&
        egoVisDock && egoCovDock >= 0.45 &&
        vehFrac >= 0.18
      );
      const flankingDoorClose =
        (allowCloseContact &&
          hasConfirmedVehTrack &&
          lowerVeh >= 0.35 &&
          vehFrac >= 0.14) ||
        pointBlankSedanDock;
      const semanticClose =
        allowCloseContact &&
        hasConfirmedVehTrack &&
        ((vehFrac >= o.dockVehFracMin && uC < o.dockHoodMax) ||
          (lowerVeh >= o.dockLowerVehMin && (uC < o.dockHoodMax + 0.02 || uMin < o.dockHoodMax)) ||
          flankingDoorClose);
      const boxVehSupported =
        !hasExplicitVehSeg ||
        vehFrac >= 0.06 ||
        lowerVeh >= 0.06 ||
        Boolean(snapVehNow && snapVehNow.area >= 0.04 && snapVehNow.conf >= o.acquireConfMin);
      const boxClose =
        allowCloseContact &&
        boxVehSupported &&
        track.locked &&
        track.emaArea >= o.dockBoxAreaMin &&
        Math.abs(track.emaCx - o.targetAimX) <= 0.24 &&
        (uC < o.dockHoodMax + 0.02 || corridor.rawD4 < o.dockHoodMax + 0.02);

      if (semanticClose || boxClose) {
        // FSM v230o (#2629 #3): NEVER dock 4m short into empty air when no live door prompt (`qteCls===1`,
        // `DOOR_TRI_PROMPT_SIG`, or explicit door OCR) is present! Walk right up to `<= 3.0m` beside the door first!
        const hasLivePromptDock = Boolean(
          Number(obs && obs.qteCls) === 1 ||
          lastDoorSigScore >= o.doorPromptThresh ||
          hasExplicitDoorOcr(obs)
        );
        const touchingBesideDoorNow = Boolean(
          flankingDoorClose ||
          (!lastLockedWasMeasuredDist && track.emaArea >= 0.14 && vehFrac >= 0.18)
        );
        const stickyDistDockM = track.stickyCarActive ? Math.hypot(track.stickyCarFwdM, track.stickyCarLatM) : 0.0;
        if (!hasLivePromptDock && !touchingBesideDoorNow && track.stickyCarActive && stickyDistDockM > 3.0) {
          closeContactStreakSec = 0.0;
          return null;
        }
        closeContactStreakSec += dt;
        if ((closeContactStreakSec + 1e-6) >= o.dockConfirmSec) {
          return semanticClose ? "close_vehicle_contact" : "close_bbox_contact";
        }
      } else {
        closeContactStreakSec = Math.max(0.0, closeContactStreakSec - dt * 0.5);
      }
      return null;
    }

    // FSM v231b (#2791) + FSM v232b (#2846 E331 P1 #2 — `0` `3f -> 2*` + ping-pong hysteresis) + FSM v232i (#2951 P1 #1B):
    // Track BOTH tick count (`>= 3`) AND real time (`>= 0.15s`, spanning `>= 5` 30fps frames so 60Hz FSM cannot
    // race through `1b` between two 30fps telemetry frames while keeping Gate #69 `newCarBAheadFastAcquireTicks <= 5`!),
    // committed own-car repel hold (`1.5s`), and frontier weak-flicker hysteresis (`0.55s`)!
    let require1bScanTicks = Math.max(0, Math.floor(Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0));
    globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__ = 0;
    let require1bScanSec = Math.max(0.0, Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0);
    globalThis.__FSM_REQUIRE_1B_SCAN_SEC__ = 0.0;
    let protagStandingLockSec = 0.0;
    let repelOwnCarHoldSec = 0.0;
    let repelOwnCarSign = 1.0;
    let repelOwnCarActiveSec = 0.0;
    let repelOwnCarCooldownSec = 0.0;
    let frontierLockHysteresisSec = 0.0;
    // FSM v232c (#2864 E332 Hotspot Loop Reduction — `1a↔2a` & `2a↔2b` `0.60s` commit dwell):
    let recalled1aHoldSec = 0.0;
    let recalledBehindDropoutSec = 0.0;
    let aim2aActive = false;
    let aim2aCommitDwellSec = 0.0;
    let post2aCenterDwellSec = 0.0;
    function readUnifiedSkyPitchDeg(obsP) {
      if (!obsP || typeof obsP !== "object") return NaN;
      const dtP = (obsP.dynamicTruth && typeof obsP.dynamicTruth === "object") ? obsP.dynamicTruth : null;
      if (dtP && dtP.physPitchDeg !== undefined && dtP.physPitchDeg !== null && Number.isFinite(Number(dtP.physPitchDeg))) {
        return Number(dtP.physPitchDeg);
      }
      const bP = readObsBevLock(obsP);
      if (bP && bP.pitchDeg !== undefined && bP.pitchDeg !== null && Number.isFinite(Number(bP.pitchDeg))) {
        return Number(bP.pitchDeg);
      }
      return NaN;
    }
    if (globalThis.__FSM_FORCE_ACQUIRE_SEARCH__ === true) {
      globalThis.__FSM_FORCE_ACQUIRE_SEARCH__ = false;
      require1bScanTicks = Math.max(require1bScanTicks, 1);
      phase = "acquire_target";
      track.locked = false;
      clearStickyCar();
      track.holdTicks = 0;
      closeContactStreakSec = 0.0;
      publishLockTargetBeacon(null);
      publishLockApproachPath(null);
    }

    // FSM v230m (Gate #55 — E313 c01 t=72.05s P0 zero-yield @MainActor hang cure):
    // Hard Zero-Yield Anti-Hang Invariant: if 3 consecutive main-loop passes fail to yield / advance `totalElapsed`,
    // force-clear lock state and emit one K6-clean `pos:lock_anti_hang_yield` tick so synchronous spin is impossible!
    let lastLoopElapsed = -1.0;
    let noYieldLoops = 0;
    let palmSeatedZeroMmLockSec = 0.0;
    let palmSeatedWalkClearLockSec = 0.0;
    let motoLastPivotElapsedLock = -99.0;
    let motoLastPhaseLock = "";

    // FSM v233h P0 #2 (#3277 E372 c08->c09 Iron Law #1 Motorcycle 95s Freeze Escape):
    // Shared tracker with `mouse_maze_escape.js` (`__FSM_MOTO_TRAP_ZERO_MM_SEC__` / `__FSM_MOTO_TRAP_PIVOTS__`)
    // so sustained on-foot zero-displacement (`mm < 0.25 && physSpd < 0.10`, `!protagonistStandingVisible`,
    // post-steal or `vehFrac >= 0.08`/`egoCarCoverage >= 0.10`) across >= 2 heading pivots triggers clean `△` dismount
    // even when `lock_and_approach_target` stays in `wall_hug_pivot_escape` / `railing_uturn_escape` / `lock_approach_flank`!
    function updateMotoTrapInLock(curObsMt, dtMt, isPivotTickMt) {
      if (!curObsMt || typeof curObsMt !== "object") return false;
      const dMt = (Number.isFinite(Number(dtMt)) && Number(dtMt) > 0) ? Number(dtMt) : 0.02;
      if ((Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) - dMt);
      }
      if ((Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) - dMt);
      }
      const s1Mt = String(curObsMt.s1 || curObsMt.s1State || "on_foot");
      const wantedMt = Boolean(
        curObsMt.isWanted === true ||
        Number(curObsMt.wantedLevel) > 0 ||
        (Array.isArray(curObsMt.s1ActiveStates) && curObsMt.s1ActiveStates.indexOf("is_wanted") >= 0)
      );
      if (s1Mt !== "on_foot" || curObsMt.protagonistStandingVisible === true || wantedMt || hasExplicitDoorOcr(curObsMt)) {
        if (curObsMt.protagonistStandingVisible === true || s1Mt === "in_vehicle") {
          globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
          globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
          if (curObsMt.protagonistStandingVisible === true) {
            globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
          }
        }
        return false;
      }
      const hasMmMt = curObsMt.minimapDiff !== undefined && curObsMt.minimapDiff !== null && Number.isFinite(Number(curObsMt.minimapDiff));
      const mmMt = hasMmMt ? Number(curObsMt.minimapDiff) : 99.0;
      const hasFlMt = curObsMt.flowMagMean !== undefined && curObsMt.flowMagMean !== null && Number.isFinite(Number(curObsMt.flowMagMean));
      const flMt = hasFlMt ? Number(curObsMt.flowMagMean) : 0.0;
      const dtObjMt = (curObsMt.dynamicTruth && typeof curObsMt.dynamicTruth === "object") ? curObsMt.dynamicTruth : null;
      const spdMt = (dtObjMt && Number.isFinite(Number(dtObjMt.physSpeedMps))) ? Number(dtObjMt.physSpeedMps) : null;
      if ((spdMt !== null && spdMt >= 0.50) || (hasMmMt && mmMt >= 1.5 && hasFlMt && flMt >= 0.012)) {
        globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
        globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
        return false;
      }
      if ((Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) || 0.0) > 0.0) return false;
      const vfMt = Number.isFinite(Number(curObsMt.vehFrac)) ? Number(curObsMt.vehFrac) : 0.0;
      const covMt = (curObsMt.traffic && Number.isFinite(Number(curObsMt.traffic.egoCarCoverage))) ? Number(curObsMt.traffic.egoCarCoverage) : 0.0;
      const corrobMt = Boolean(
        (Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) || 0.0) > 0.0 ||
        vfMt >= 0.08 ||
        covMt >= 0.10
      );
      if (!corrobMt || !hasMmMt) return false;
      const spdZeroMt = (spdMt !== null) ? (spdMt < 0.10) : (Number(curObsMt.egoSpeed || 0) < 0.05);
      if (mmMt < 0.25 && spdZeroMt && (!hasFlMt || flMt < 0.018)) {
        globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) + dMt;
        const phaseSwitchedMt = Boolean(motoLastPhaseLock && motoLastPhaseLock !== phase);
        if ((isPivotTickMt || phaseSwitchedMt) && Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) >= 0.50 && (totalElapsed - motoLastPivotElapsedLock) >= 1.50) {
          globalThis.__FSM_MOTO_TRAP_PIVOTS__ = (Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0) + 1;
          motoLastPivotElapsedLock = totalElapsed;
        }
      } else if (mmMt < 1.5 && (spdMt === null || spdMt < 0.30)) {
        globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = Math.max(0.0, (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) - dMt * 0.5);
      } else {
        globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = Math.max(0.0, (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) - dMt * 1.5);
      }
      motoLastPhaseLock = phase;
      return Boolean(
        (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) >= 8.0 &&
        (Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0) >= 2
      );
    }

    while (
      totalElapsed < resolveLiveConfig().timeoutSec ||
      (Number(globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) > 0 && totalElapsed < resolveLiveConfig().timeoutSec + 12.0) ||
      (postSwimRev180LeftSec > 0 && totalElapsed < resolveLiveConfig().timeoutSec + 12.0) ||
      (Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) > 0 && totalElapsed < resolveLiveConfig().timeoutSec + 12.0) ||
      (Number(globalThis.__PARK_ROAD_EXIT_LEFT_SEC__) > 0 && totalElapsed < resolveLiveConfig().timeoutSec + 12.0)
    ) {
      const o = resolveLiveConfig();
      const obs = ctx.obs || {};
      if (totalElapsed === lastLoopElapsed) {
        noYieldLoops += 1;
        if (noYieldLoops >= 3) {
          track.locked = false;
          clearStickyCar();
          track.holdTicks = 0;
          phase = "acquire_target";
          noYieldLoops = 0;
          publishLockTargetBeacon(null);
          publishLockApproachPath(null);
          if (totalElapsed >= o.timeoutSec) {
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0.0;
            globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0.0;
            globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0.0;
            postSwimRev180LeftSec = 0.0;
          }
          yield {
            lx: 0,
            ly: -0.50,
            rx: round4(clamp(sweepDir * 0.30, -o.maxCamRx, o.maxCamRx)),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:lock_anti_hang_yield",
          };
          const ahDt = stepDt(ctx.obs);
          totalElapsed += ahDt;
          acquireSec += ahDt;
          lastLoopElapsed = totalElapsed;
          continue;
        }
      } else {
        noYieldLoops = 0;
        lastLoopElapsed = totalElapsed;
      }
      if (obs.s1 === "menu") {
        clearSpatialCarMemory();
        onFootBevPinSec = 0.0;
        postSwimWallPinSec = 0.0;
        postSwimRev180LeftSec = 0.0;
        globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
        globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ = 0;
        globalThis.__SWIM_REENTRY_STREAK__ = 0;
        globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
        globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
        resetV208WaterfrontEscapeState();
        return {
          ok: false,
          reason: "aborted_in_menu",
          finalVehBox: track.lastBox,
          stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
        };
      }
      const G_lk = globalThis.__FSM_GRAPPLE_MASH__;
      const lkGrappleOcrNow = Boolean(G_lk && typeof G_lk.detectGrappleMashSquareOcr === "function" && G_lk.detectGrappleMashSquareOcr(obs));
      if (obs.s1 === "in_combat" || lkGrappleOcrNow) {
        return {
          ok: false,
          reason: lkGrappleOcrNow ? "aborted_in_combat_grapple" : "aborted_in_combat",
          inCombat: true,
          grappleDetected: lkGrappleOcrNow,
          finalVehBox: track.lastBox,
          stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
        };
      }
      if (obs.s1 === "loading" || obs.s1 === "cutscene" || obs.s1 === "map") {
        clearSpatialCarMemory();
        onFootBevPinSec = 0.0;
        postSwimWallPinSec = 0.0;
        postSwimRev180LeftSec = 0.0;
        globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
        globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ = 0;
        globalThis.__SWIM_REENTRY_STREAK__ = 0;
        globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
        globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
        resetV208WaterfrontEscapeState();
      }
      const dtProbe = safeDt(obs);
      tickPostBailoutReboardLockoutShared(obs, dtProbe, 0.0, false);
      // FSM v230u (#2716 P0 #2 — E322 c03..c04 Submerged Car `引擎已淹毀` / `waterCells >= 200` Bailout!):
      // Check BEFORE `isInWaterNow` so a car sinking under a bridge (`waterCells = 217..972`, `s1 = on_foot`)
      // ALWAYS emits `4× K6 triangle` (`pos:flooded_car_bailout_tri`) to exit the cabin BEFORE handing off to `swim_to_shore_sf`!
      const S_wat = globalThis.__FSM_SURVIVAL_SF__;
      if (S_wat && typeof S_wat.detectFloodedSubmergedCarNow === "function") {
        const flResLk = S_wat.detectFloodedSubmergedCarNow(obs, ctx, dtProbe);
        if (flResLk && flResLk.triggered) {
          for (let fbL = 0; fbL < 4 && totalElapsed < o.timeoutSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map"; fbL++) {
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["triangle"],
              stage: "door_prompt_triangle",
              tag: "pos:flooded_car_bailout_tri",
            };
            totalElapsed += stepDt(ctx.obs);
          }
          if (typeof S_wat.markFloodedCarBailoutDone === "function") S_wat.markFloodedCarBailoutDone();
          return {
            ok: false,
            reason: "flooded_car_bailout_interrupt",
            floodedCarBailed: true,
            finalVehBox: track.lastBox,
            stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
          };
        }
      }
      // Pit Stop 38 (#628): Never lock onto passing sailboats/jet-skis while swimming in water!
      if (S_wat && typeof S_wat.isInWaterNow === "function" && S_wat.isInWaterNow(obs, ctx)) {
        onFootBevPinSec = 0.0;
        globalThis.__FSM_DOCK_ALCOVE_LOOP__ = null;
        globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
        globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0;
        globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0;
        globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0;
        globalThis.__PARK_NO_ROAD_SEC__ = 0;
        globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0;
        globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0;
        resetV208WaterfrontEscapeState();
        return {
          ok: false,
          reason: "interrupt_in_water",
          finalVehBox: track.lastBox,
          stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
        };
      }
      // v138-pit163 (#1129) + v179-flicker-debounce-and-garage-wall-cure (#1506 E209 c09/c14/c15/c17):
      // Reject passing-car night-bridge 4-6f `s1 === "in_vehicle"` flickers when live Stage-5.3 `obs.traffic`
      // reports `egoCarVisible === false && egoCarCoverage < 0.35 && gps < 0.25` (NEVER let passing-car `vehFrac >= 0.14`
      // override `egoCarVisible === false`!), and after seeing `on_foot` in this search require sustained `>= 0.45s`!
      if (obs.s1 === "on_foot") sawOnFootInLock = true;
      const C_lckB = globalThis.__FSM_DRIVING_CORE__;
      const isBicycleInLock = Boolean(C_lckB && typeof C_lckB.detectBicycleOcr === "function" && C_lckB.detectBicycleOcr(obs));
      const hasLiveTrafficLock = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible !== undefined);
      const trafficNoEgoCarLock = Boolean(
        !isBicycleInLock &&
        hasLiveTrafficLock &&
        obs.traffic.egoCarVisible !== true &&
        (Number(obs.traffic.egoCarCoverage) || 0) < 0.35 &&
        (Number(obs.minimapGpsConf) || 0) < 0.25
      );
      const hasVehCorroborationNow = Boolean(
        !trafficNoEgoCarLock && (
          (obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35) ||
          (Number(obs.minimapGpsConf) || 0) >= 0.25 ||
          (!hasLiveTrafficLock && (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) >= 0.14))
        )
      );
      if (Number.isFinite(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) && globalThis.__POST_REJECT_WALK_CLEAR_SEC__ > 0) {
        globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = Math.max(0.0, globalThis.__POST_REJECT_WALK_CLEAR_SEC__ - dtProbe);
      }
      if (globalThis.__FSM_SUNNY_FALSE_SEATED_OVERRIDE__ && globalThis.__FSM_SUNNY_FALSE_SEATED_OVERRIDE__.active === true) {
        const ovL = globalThis.__FSM_SUNNY_FALSE_SEATED_OVERRIDE__;
        ovL.ttlSec = Math.max(0.0, (Number(ovL.ttlSec) || 0.0) - dtProbe);
        if (ovL.ttlSec <= 0.0) ovL.active = false;
      }
      // FSM v230g (#2449 — E303 c03/c05 0.07s..1.5s walking-past-parked-car `s1="in_vehicle"` flicker cure!):
      // After observing `on_foot` in this search (with live `obs.traffic` and no active Pay 'n' Spray GPS),
      // require sustained `>= 1.60s` continuous `s1 === "in_vehicle"` corroborated by `egoCarVisible && cov >= 0.45`
      // (NEVER abort on-foot search into driving on a 0.07s..1.5s walk-past-car flicker!).
      const strongSeatedCorrobLock = Boolean(
        !trafficNoEgoCarLock && (
          (obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.45) ||
          (Number(obs.minimapGpsConf) || 0) >= 0.35 ||
          (!hasLiveTrafficLock && (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) >= 0.14))
        )
      );
      if (obs.s1 === "in_vehicle" && Boolean(obs.engineRunning) && !trafficNoEgoCarLock) {
        inVehEngineOffConfirmSec = 0.0;
        inVehConfirmSec += dtProbe;
        const rejectCooldownActiveLock = (Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0;
        const needDebounceInLock = Boolean((hasLiveTrafficLock && sawOnFootInLock && (Number(obs.minimapGpsConf) || 0) < 0.35) || rejectCooldownActiveLock);
        const confirmedSeatedLock = needDebounceInLock
          ? ((inVehConfirmSec + 1e-6) >= 1.60 && strongSeatedCorrobLock)
          : (hasVehCorroborationNow || (inVehConfirmSec + 1e-6) >= 0.45);
        if (confirmedSeatedLock) {
          globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 0.0;
          // v142-pit167 (#1153 audit nit 1) + v143-pit168 + v176 + v185: clear post-swim, seated-frozen, marina-yacht, & promenade timers on vehicle entry!
          globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0;
          globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 0;
          globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
          globalThis.__MARINA_YACHT_VETO_SEC__ = 0;
          globalThis.__MARINA_PIER_TRAP_COUNT__ = 0;
          globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__ = 0;
          globalThis.__WATERFRONT_PROMENADE_WATER_SEC__ = 0;
          globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0;
          globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0;
          globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0;
          globalThis.__PARK_NO_ROAD_SEC__ = 0;
          globalThis.__PARK_REAL_VEH_SEC__ = 0;
          globalThis.__PARK_REAL_ROAD_SEC__ = 0;
          globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0;
          globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = 0;
          globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0;
          globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
          globalThis.__SWIM_REENTRY_STREAK__ = 0;
          globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
          globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
          globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = 0.0;
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
          onFootBevPinSec = 0.0;
          postSwimWallPinSec = 0.0;
          postSwimRev180LeftSec = 0.0;
          resetV208WaterfrontEscapeState();
          return {
            ok: true,
            reason: "already_in_vehicle",
            finalVehBox: track.lastBox,
            stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
          };
        }
      } else {
        inVehConfirmSec = 0.0;
        // FSM v235w (E443 c05 f=732..1550 17s `s1=in_vehicle, eng=False, gps=1.00, egoCov=0.77, physSeatedInCar=true`
        // `pos:lock_approach_flank` paralysis cure):
        // Line 2716 requires `engineRunning===true` while v232h line 2814 requires `s1==="on_foot"`, leaving seated
        // engine-off `s1==="in_vehicle"` cars stranded in `lock_approach_flank` for the entire 17s timeout once
        // `palm_seated_cam_level_probe` cooldown is active! Exit cleanly to `already_in_vehicle` (`seatedEngineOff: true`)
        // after >=1.60s continuous multi-modal seated proof (`s1==="in_vehicle"`, `egoCarVisible && cov>=0.45`,
        // `gps>=0.35 || physSeatedInCar`, `!protagonistStandingVisible`, `!doorOCR`).
        const dtEngOffW = (obs && obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
        const seatedEngOffProofW = Boolean(
          obs.s1 === "in_vehicle" &&
          !Boolean(obs.engineRunning) &&
          !trafficNoEgoCarLock &&
          !Boolean(obs.protagonistStandingVisible) &&
          !hasExplicitDoorOcr(obs) &&
          obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.45 &&
          ((Number(obs.minimapGpsConf) || 0) >= 0.35 || Boolean(dtEngOffW && dtEngOffW.physSeatedInCar === true))
        );
        if (seatedEngOffProofW) {
          inVehEngineOffConfirmSec += dtProbe;
          if ((inVehEngineOffConfirmSec + 1e-6) >= 1.60) {
            globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 0.0;
            globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0;
            globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 0;
            globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
            globalThis.__MARINA_YACHT_VETO_SEC__ = 0;
            globalThis.__MARINA_PIER_TRAP_COUNT__ = 0;
            globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__ = 0;
            globalThis.__WATERFRONT_PROMENADE_WATER_SEC__ = 0;
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0;
            globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0;
            globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0;
            globalThis.__PARK_NO_ROAD_SEC__ = 0;
            globalThis.__PARK_REAL_VEH_SEC__ = 0;
            globalThis.__PARK_REAL_ROAD_SEC__ = 0;
            globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0;
            globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = 0;
            globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0;
            globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
            globalThis.__SWIM_REENTRY_STREAK__ = 0;
            globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
            globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
            globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
            globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = 0.0;
            globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
            globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
            globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
            onFootBevPinSec = 0.0;
            postSwimWallPinSec = 0.0;
            postSwimRev180LeftSec = 0.0;
            resetV208WaterfrontEscapeState();
            return {
              ok: true,
              reason: "already_in_vehicle",
              seatedEngineOff: true,
              finalVehBox: track.lastBox,
              stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
            };
          }
        } else {
          inVehEngineOffConfirmSec = 0.0;
        }
      }

      // FSM v232h (#2933 E337 P0 #1A & #1B — Post-`3b` `switch_seat` & Seated Engine-Off High-`egoCov` Guard):
      // 1) Decay/clear `__FSM_POST_SWITCH_SEAT_IGNITION_SEC__` on engine start / menu / loading / >=1.0s standing protagonist.
      // 2) Track sustained stationary `egoCarVisible && egoCarCoverage >= 0.60 && !protagonistStandingVisible && !doorOCR` >= 1.5s.
      // 3) Immediately exit `lock_and_approach_target` BEFORE `mouse_maze_escape` / `approach_flank` / `dock_at_door`
      //    so Jason NEVER runs `2,104` frames of `lock_approach_flank` or `2,406` frames of `mouse_maze` inside a stolen car!
      {
        const dtL232h = (obs && obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
        const engActiveL = Boolean(obs.engineRunning === true || (dtL232h && dtL232h.physEngineActive === true));
        const protagStandL = Boolean(obs.protagonistStandingVisible === true);
        if (engActiveL || obs.s1 === "menu" || obs.s1 === "map" || obs.s1 === "loading" || obs.s1 === "cutscene") {
          globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
          globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
          palmSeatedZeroMmLockSec = 0.0;
        } else {
          if (Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) {
            globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) - dtProbe);
            if (protagStandL) {
              globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = (Number(globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__) || 0.0) + dtProbe;
              if ((Number(globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__) + 1e-6) >= 1.0) {
                globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
                globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
              }
            } else {
              globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
            }
          }
          if (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) > 0.0) {
            globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) - dtProbe);
          }
          if (Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) {
            globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) - dtProbe);
          }
          if (protagStandL) {
            globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
            palmSeatedZeroMmLockSec = 0.0;
          } else if (Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0) {
            globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) - dtProbe);
          }
          const hasMmL = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const hasFlL = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const motL = Number(obs.motionEma !== undefined && obs.motionEma !== null ? obs.motionEma : obs.motion) || 0.0;
          const trL = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
          const highEgoCovL = Boolean(trL && trL.egoCarVisible === true && (Number(trL.egoCarCoverage) || 0.0) >= 0.60);
          const doorOcrL = hasExplicitDoorOcr(obs);
          const statL = Boolean((!hasMmL || Number(obs.minimapDiff) < 0.50) && (!hasFlL || Number(obs.flowMagMean) < 0.018) && motL < 1.2);
          const movL = Boolean((hasMmL && Number(obs.minimapDiff) >= 1.2) || (hasFlL && Number(obs.flowMagMean) >= 0.025) || motL >= 1.5);
          if (obs.s1 === "on_foot" && highEgoCovL && !protagStandL && !doorOcrL && statL && !(Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) > 0.0)) {
            globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) || 0.0) + dtProbe;
          } else if (protagStandL || doorOcrL || !highEgoCovL || movL || obs.s1 === "in_vehicle") {
            globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
          }
        }
        const postSwLatchedL = Boolean(Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0 && !protagStandL);
        const highEgoLatchedL = Boolean(Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5 && !protagStandL && !hasExplicitDoorOcr(obs));
        // FSM v233g (E370 c06 -> c07): Detect GPU `physSeatedInCar && !physEngineActive` OR freshly-boarded
        // palm-occluded zero-`mm` stall (`>= 1.20s`, `!protagonistStandingVisible`, `!doorOCR`, max-1×) BEFORE
        // entering `lock_frontier_explore` / `onfoot_bev_pin_escape` / `mouse_maze_escape`!
        let palmOccludedLatchedL = false;
        let palmReasonL = "palm_occluded_fresh_seated_ignition_needed";
        if (protagStandL) {
          globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
          globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
          globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
          if ((Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) || 0.0) > 0.0) {
            globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) - dtProbe);
          }
        }
        if (!engActiveL && obs.s1 !== "menu" && obs.s1 !== "map" && obs.s1 !== "in_water" && !protagStandL && !hasExplicitDoorOcr(obs)) {
          const hasMmPL = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const hasFlPL = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const mmPL = hasMmPL ? Number(obs.minimapDiff) : 99.0;
          const flPL = hasFlPL ? Number(obs.flowMagMean) : 0.0;
          const spdPL = (dtL232h && Number.isFinite(Number(dtL232h.physSpeedMps))) ? Number(dtL232h.physSpeedMps) : null;
          if (hasMmPL && mmPL >= 1.5 && ((hasFlPL && flPL >= 0.012) || (spdPL !== null && spdPL >= 0.80))) {
            palmSeatedWalkClearLockSec += dtProbe;
            palmSeatedZeroMmLockSec = 0.0;
            if ((palmSeatedWalkClearLockSec + 1e-6) >= 0.60) {
              globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
            }
            if ((palmSeatedWalkClearLockSec + 1e-6) >= 1.50) {
              globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
            }
            globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
            globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
          } else {
            palmSeatedWalkClearLockSec = Math.max(0.0, palmSeatedWalkClearLockSec - dtProbe);
          }
          if (updateMotoTrapInLock(obs, dtProbe, phase === "acquire_target")) {
            return {
              ok: false,
              reason: "moto_mount_trap_dismount",
              motoTrapDismount: true,
              zeroMmSec: Number((Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0).toFixed(2)),
              pivots: Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0,
              finalVehBox: track.lastBox,
              stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
            };
          }
          if (
            dtL232h &&
            dtL232h.physSeatedInCar === true &&
            dtL232h.physEngineActive === false &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)
          ) {
            globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) || 0.0, 12.0);
            palmOccludedLatchedL = true;
            palmReasonL = "phys_seated_engine_off_palm";
          } else if (
            obs.s1 === "on_foot" &&
            Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
            hasMmPL && mmPL < 0.45 &&
            (!hasFlPL || flPL < 0.012) &&
            (spdPL === null || spdPL < 0.30)
          ) {
            palmSeatedZeroMmLockSec += dtProbe;
            if ((palmSeatedZeroMmLockSec + 1e-6) >= 1.20) {
              palmOccludedLatchedL = true;
            }
          } else {
            palmSeatedZeroMmLockSec = Math.max(0.0, palmSeatedZeroMmLockSec - dtProbe * 1.5);
          }
        }
        if ((postSwLatchedL || highEgoLatchedL || palmOccludedLatchedL) && obs.s1 !== "menu" && obs.s1 !== "map" && obs.s1 !== "in_water") {
          return {
            ok: false,
            reason: postSwLatchedL ? "post_switch_seat_ignition_needed" : (highEgoLatchedL ? "suspected_seated_engine_off_high_ego" : palmReasonL),
            suspectedInVehicle: true,
            suspectedEngineOffSeated: true,
            palmOccludedSeated: palmOccludedLatchedL,
            postSwitchSeatLatched: postSwLatchedL,
            finalVehBox: track.lastBox,
            stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
          };
        }
      }

      const corridor = readCorridor9(obs);

      // Pit Stop 125 (#996 + #997 v117) + Pit Stop 127 (#1004 v118-pit127 E127 c09 Angled-Camera Seawall Ladder Climb!):
      // Pure vertical GTA VI ladder climb (`lx=0, ly=-0.95, rx=0, buttons=[]` — NO `cross`, NO `triangle`, NO `lx/rx`!):
      //   1) Head-on seawall ladder (`wA <= 0.05 && wL >= 0.45 && wR >= 0.45 && landConf >= 0.80 && |lB| <= 0.35`)
      //      after `>= 1.5s` low progress (`motion < 1.2`) OR immediately within `12s` of exiting `in_water`.
      //   2) Angled-camera seawall ladder within `12s` of exiting `in_water` (`__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0`):
      //      - With live `minimapGeo` (`lConf >= 0.30 && lWA <= 0.15 && max(lWL, lWR) >= 0.45`): if clinging to wall
      //        (`uC < 0.45 || min(uL,uC,uR) < 0.35 || mot < 1.2 || flow < 0.025`), hold `3.5s` pure vertical climb!
      //        (Never blocks dry flat promenade jogging where `uC >= 0.55 && mot >= 1.5 && flow >= 0.028`!)
      //      - With nighttime/1★ washed-out `minimapGeo` (`lConf < 0.30`, exact `E127 c09 t=7..17s` telemetry!): if
      //        `vehFrac < 0.04 && qteCls === 0 && (waterFrac >= 0.10 || uC < 0.45 || min(uL,uC,uR) < 0.35) && (mot < 1.2 || flow < 0.025)`
      //        sustained `>= 0.5s`, hold `3.5s` pure vertical climb so Jason finishes climbing the tall `特確斯塔` ladder!
      const mgPier = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      if (Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0) {
        globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = Math.max(0.0, globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ - dtProbe);
      }
      if (Number.isFinite(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) && globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0) {
        globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = Math.max(0.0, globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ - dtProbe);
      }
      if (Number.isFinite(globalThis.__MARINA_YACHT_VETO_SEC__) && globalThis.__MARINA_YACHT_VETO_SEC__ > 0) {
        globalThis.__MARINA_YACHT_VETO_SEC__ = Math.max(0.0, globalThis.__MARINA_YACHT_VETO_SEC__ - dtProbe);
      }
      if (Number.isFinite(globalThis.__MARINA_PIER_RECENT_SEC__) && globalThis.__MARINA_PIER_RECENT_SEC__ > 0) {
        globalThis.__MARINA_PIER_RECENT_SEC__ = Math.max(0.0, globalThis.__MARINA_PIER_RECENT_SEC__ - dtProbe);
      }
      if (Number.isFinite(globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__) && globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ > 0) {
        globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = Math.max(0.0, globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ - dtProbe);
      }
      // v212 Fix 1 (#2036/#2037): Logical dt decay for repeated-swim re-entry window (`30s`) + dry-street recovery clear!
      if (Number.isFinite(globalThis.__SWIM_REENTRY_WINDOW_SEC__) && globalThis.__SWIM_REENTRY_WINDOW_SEC__ > 0) {
        globalThis.__SWIM_REENTRY_WINDOW_SEC__ = Math.max(0.0, globalThis.__SWIM_REENTRY_WINDOW_SEC__ - dtProbe);
        if (globalThis.__SWIM_REENTRY_WINDOW_SEC__ <= 0) {
          globalThis.__SWIM_REENTRY_STREAK__ = 0;
          swimReentryDryStreetClearSec = 0.0;
        } else if (obs.s1 === "on_foot") {
          const bevRe = readObsBevLock(obs);
          const fsRe = (bevRe && bevRe.frontStaticMax !== undefined && bevRe.frontStaticMax !== null && Number.isFinite(Number(bevRe.frontStaticMax)))
            ? Number(bevRe.frontStaticMax) : 0.0;
          const hasFlRe = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const flRe = hasFlRe ? Number(obs.flowMagMean) : 0.02;
          const wSumRe = mgPier ? ((Number(mgPier.waterAhead) || 0) + (Number(mgPier.waterLeft) || 0) + (Number(mgPier.waterRight) || 0)) : 0.0;
          if (corridor.maxRoad9 >= 0.45 && (Number(obs.roadFrac) || 0) >= 0.25 && fsRe < 0.35 && flRe >= 0.014 && wSumRe < 0.10) {
            swimReentryDryStreetClearSec += dtProbe;
            if ((swimReentryDryStreetClearSec + 1e-6) >= 2.0) {
              globalThis.__SWIM_REENTRY_STREAK__ = 0;
              globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
              swimReentryDryStreetClearSec = 0.0;
            }
          } else {
            swimReentryDryStreetClearSec = Math.max(0.0, swimReentryDryStreetClearSec - dtProbe * 0.5);
          }
        }
      }
      if (Number.isFinite(globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__) && globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ > 0) {
        globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ = Math.max(0.0, globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ - dtProbe);
      }
      if (Number.isFinite(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) && globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ > 0) {
        globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = Math.max(0.0, globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ - dtProbe);
        const hasMmCd = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const hasFlCd = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        if (hasMmCd && hasFlCd && Number(obs.minimapDiff) >= 5.0 && Number(obs.flowMagMean) >= 0.015) {
          sameSpotMoveClearSec += dtProbe;
          if ((sameSpotMoveClearSec + 1e-6) >= 1.0) {
            globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
            sameSpotMoveClearSec = 0.0;
          }
        } else {
          sameSpotMoveClearSec = Math.max(0.0, sameSpotMoveClearSec - dtProbe * 0.5);
        }
      } else {
        sameSpotMoveClearSec = 0.0;
      }
      if (obs.s1 === "on_foot") {
        const lConf = mgPier ? (Number(mgPier.landConf) || 0.0) : 0.0;
        const lWA = mgPier ? (Number(mgPier.waterAhead) || 0.0) : 0.0;
        const lWL = mgPier ? (Number(mgPier.waterLeft) || 0.0) : 0.0;
        const lWR = mgPier ? (Number(mgPier.waterRight) || 0.0) : 0.0;
        const lBear = (mgPier && Number.isFinite(Number(mgPier.landBearing))) ? clamp(Number(mgPier.landBearing), -1.0, 1.0) : 0.0;
        const hoodLad = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85];
        const uLLad = Number(hoodLad[0]);
        const uCLad = Number(hoodLad[1]);
        const uRLad = Number(hoodLad[2]);
        const minULad = Math.min(Number.isFinite(uLLad) ? uLLad : 0.85, Number.isFinite(uCLad) ? uCLad : 0.85, Number.isFinite(uRLad) ? uRLad : 0.85);
        const uCValLad = Number.isFinite(uCLad) ? uCLad : 0.85;
        const motLad = Number(obs.motionEma !== undefined && obs.motionEma !== null ? obs.motionEma : obs.motion) || 0.0;
        const hasFlowLad = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowLad = hasFlowLad ? Number(obs.flowMagMean) : 99.0;
        const wfLad = Number(obs.waterFrac) || 0.0;
        const vfLad = Number(obs.vehFrac) || 0.0;
        const qteLad = Number(obs.qteCls) || 0;
        const recentWaterExitNow = Boolean(
          c.recentlyExitedWater ||
          (Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0)
        );
        // v139-pit164 (#1135) + v212 Fix 2 (#2033/#2034 E268 EV1 sheer concrete abutment under overhead viaduct!):
        // Overhead viaduct paints `lRoad=0.10..0.43` and wet gray concrete paints `roadFrac=0.27` + side bins `R[6..8]=0.16..0.22`
        // while center `R[4]=0.00`, `wL>=0.51, wR>=0.48`, and `bev.frontStaticMax=0.96, bfc=0..0.25`!
        // Gate BEV wall-block on CENTER corridor road (`R[4]<0.15 && centerRoadAvg<0.15`), and while flanked by canal
        // water on BOTH sides (`wL>=0.40 && wR>=0.40`), never let viaduct `lRoad<0.70` or wet concrete wipe fails!
        const lRoad = mgPier ? (Number(mgPier.roadAhead) || 0.0) : 0.0;
        const bevLad = readObsBevLock(obs);
        const fsLad = (bevLad && bevLad.frontStaticMax !== undefined && bevLad.frontStaticMax !== null && Number.isFinite(Number(bevLad.frontStaticMax)))
          ? Number(bevLad.frontStaticMax) : 0.0;
        const hasBfcLad = Boolean(bevLad && bevLad.bestFwdClearM !== undefined && bevLad.bestFwdClearM !== null && Number.isFinite(Number(bevLad.bestFwdClearM)));
        const bfcLad = hasBfcLad ? Number(bevLad.bestFwdClearM) : 99.0;
        const centerRoadAvgLad = corridor.hasR
          ? (((Number(corridor.R[3]) || 0) + (Number(corridor.R[4]) || 0) + (Number(corridor.R[5]) || 0)) / 3.0)
          : 0.0;
        const centerR4Lad = corridor.hasR ? (Number(corridor.R[4]) || 0) : 0.0;
        const bevWallBlockingLad = Boolean(
          (fsLad >= 0.65 || (hasBfcLad && bfcLad <= 1.0 && fsLad >= 0.45)) &&
          (!corridor.hasR || (centerR4Lad < 0.15 && centerRoadAvgLad < 0.15))
        );
        const stillSurroundedBySeawallWater = Boolean(
          mgPier && lConf >= 0.50 && (
            (lWL >= 0.40 && lWR >= 0.40 && (lRoad < 0.70 || bevWallBlockingLad)) ||
            ((lRoad < 0.25 || bevWallBlockingLad) && (lWA + lWL + lWR) >= 0.65)
          )
        );
        const genuineRoadClearOfWallLad = Boolean(
          !stillSurroundedBySeawallWater &&
          !bevWallBlockingLad && (
            corridor.maxRoad9 >= 0.12 ||
            ((Number(obs.roadFrac) || 0) >= 0.08 && (!corridor.hasR || corridor.maxRoad9 >= 0.08)) ||
            (mgPier && lConf >= 0.50 && lRoad >= 0.25)
          )
        );
        if (genuineRoadClearOfWallLad) {
          globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
        }
        const ladderUpFailsNow = Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0;
        const parallelSweepsDoneNow = Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0;
        const lowHorizOrWallLad = Boolean(
          (uCValLad < 0.45 || minULad < 0.35 || motLad < 1.2) ||
          (hasFlowLad && flowLad < 0.025 && (uCValLad < 0.50 || minULad < 0.40 || motLad < 1.5))
        );
        const headOnLadderNow = Boolean(
          mgPier && lWA <= 0.05 && lWL >= 0.45 && lWR >= 0.45 && lConf >= 0.80 && Math.abs(lBear) <= 0.35
        );
        const angledGeoLadderNow = Boolean(
          recentWaterExitNow && mgPier && lConf >= 0.30 && lWA <= 0.15 &&
          Math.max(lWL, lWR) >= 0.45 && lowHorizOrWallLad
        );
        const hasWfLad = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
        const dryAsphaltWashedOutVetoLad = Boolean(
          hasWfLad && wfLad < 0.02 && (Number(obs.roadFrac) || 0) >= 0.08
        );
        const washedOutRecentLadderNow = Boolean(
          recentWaterExitNow && lConf < 0.30 && !dryAsphaltWashedOutVetoLad && vfLad < 0.04 && qteLad === 0 &&
          (wfLad >= 0.10 || uCValLad < 0.45 || minULad < 0.35) &&
          (motLad < 1.2 || (hasFlowLad && flowLad < 0.025))
        );
        const S_ladOcr = globalThis.__FSM_SURVIVAL_SF__;
        const swimOcrLadNow = Boolean(S_ladOcr && typeof S_ladOcr.detectSwimOcrPrompt === "function" && S_ladOcr.detectSwimOcrPrompt(obs));
        // FSM v232d (#2878 E333 c06 P0): Only abort with `interrupt_in_water` when `isInWaterNow` agrees so
        // `lock_and_approach_target` and `steal_and_sell_car` NEVER zero-yield ping-pong!
        if (swimOcrLadNow && (typeof S_ladOcr.isInWaterNow !== "function" || S_ladOcr.isInWaterNow(obs, ctx))) {
          seawallLadderStallSec = 0.0;
          seawallLadderClimbLeftSec = 0.0;
          globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
          return {
            ok: false,
            reason: "interrupt_in_water",
            finalVehBox: track.lastBox,
            stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
          };
        }
        if (seawallParallelLeftSec > 0) {
          seawallParallelLeftSec = Math.max(0.0, seawallParallelLeftSec - dtProbe);
          seawallParallelTurnSec = Math.max(0.0, seawallParallelTurnSec - dtProbe);
          seawallParallelStrokeClock += dtProbe;
          if (seawallParallelLeftSec <= 0) {
            const nextParSweeps = (Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0) + 1;
            globalThis.__SEAWALL_PARALLEL_SWEEPS__ = nextParSweeps;
            // After 1st 7.5s lateral sweep past abutment, allow probing a real ladder at the new spot;
            // after 2nd failed lateral sweep (both sides cleared!), keep fail latched to escalate to 180° open-channel escape!
            if (nextParSweeps < 2) {
              globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
            }
          }
          track.locked = false;
          phase = "acquire_target";
          const turningPar = seawallParallelTurnSec > 0;
          const parStrokeTap = !turningPar && ((seawallParallelStrokeClock % 0.36) < 0.16);
          yield {
            lx: turningPar ? clamp(seawallParallelSign * 0.75, -0.85, 0.85) : 0.0,
            ly: turningPar ? -0.55 : -0.90,
            rx: turningPar ? clamp(seawallParallelSign * 0.42, -0.42, 0.42) : 0.0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: parStrokeTap ? ["cross"] : [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_wall_follow",
          };
          const pdtPar = stepDt(ctx.obs);
          totalElapsed += pdtPar;
          continue;
        }
        if (seawallRev180LeftSec > 0) {
          seawallRev180LeftSec = Math.max(0.0, seawallRev180LeftSec - dtProbe);
          seawallRev180PhaseASec = Math.max(0.0, seawallRev180PhaseASec - dtProbe);
          seawallRev180StrokeClock += dtProbe;
          track.locked = false;
          phase = "acquire_target";
          const inSeawallRevA = seawallRev180PhaseASec > 0;
          const swRevTap = !inSeawallRevA && ((seawallRev180StrokeClock % 0.36) < 0.16);
          yield {
            lx: clamp(seawallRev180Sign * (inSeawallRevA ? 0.35 : 0.18), -0.85, 0.85),
            ly: inSeawallRevA ? 1.0 : -1.0,
            rx: inSeawallRevA ? clamp(seawallRev180Sign * 0.42, -0.42, 0.42) : 0.0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: swRevTap ? ["cross"] : [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_reverse_180",
          };
          const rdt180 = stepDt(ctx.obs);
          totalElapsed += rdt180;
          continue;
        }
        // v184 + v212 Fix 2B (#2033/#2034 E268 EV1 sheer concrete abutment & hanging ladder 2–3m aside):
        // - Fail 1 (`fails === 1 && sweeps < 2`): pivot 90° parallel along seawall for `7.5s` (`1.8s` turn + `5.7s`
        //   rhythmic `cross` parallel glide, alternating left/right) to reach the real vertical chain/ladder!
        // - Fail >= 2 (or both lateral sweeps exhausted): escalate straight to 2-phase `6.0s` `pos:swim_to_shore_reverse_180`
        //   (persisted to `__SWIM_REV180_*` so `swim_to_shore_sf` finishes the open-channel escape seamlessly)!
        const blockedByHeadOnRev180 = Boolean(
          headOnLadderNow && seawallLadderClimbLeftSec <= 0 &&
          (ladderUpFailsNow >= 2 || (ladderUpFailsNow >= 1 && parallelSweepsDoneNow >= 2))
        );
        if (blockedByHeadOnRev180) {
          globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
          seawallLadderStallSec = 0.0;
          seawallLadderClimbLeftSec = 0.0;
          const hRevPh = Number(globalThis.__SWIM_REV180_PHASE__) || 0;
          globalThis.__SWIM_REV180_PHASE__ = (hRevPh + 1) % 2;
          seawallRev180Sign = (Math.abs(lWL - lWR) >= 0.15)
            ? (lWL > lWR ? -1.0 : 1.0)
            : (hRevPh % 2 === 0 ? -1.0 : 1.0);
          seawallRev180PhaseASec = 3.0;
          seawallRev180LeftSec = 6.0;
          seawallRev180StrokeClock = 0.0;
          globalThis.__SWIM_REV180_TURN_SIGN__ = seawallRev180Sign;
          globalThis.__SWIM_REV180_PHASEA_SEC__ = 3.0;
          globalThis.__SWIM_REV180_LEFT_SEC__ = 10.0;
          track.locked = false;
          phase = "acquire_target";
          yield {
            lx: clamp(seawallRev180Sign * 0.35, -0.85, 0.85),
            ly: 1.0,
            rx: clamp(seawallRev180Sign * 0.42, -0.42, 0.42),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_reverse_180",
          };
          const rdt180h = stepDt(ctx.obs);
          totalElapsed += rdt180h;
          continue;
        }
        const blockedByHeadOnTireFail = Boolean(headOnLadderNow && ladderUpFailsNow >= 1 && seawallLadderClimbLeftSec <= 0);
        if (blockedByHeadOnTireFail) {
          seawallLadderStallSec = 0.0;
          seawallLadderClimbLeftSec = 0.0;
          const parPhase = Number(globalThis.__SWIM_SEAWALL_SWEEP_PHASE__) || 0;
          globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = (parPhase + 1) % 2;
          seawallParallelSign = (parPhase % 2 === 0)
            ? (lWL >= lWR ? -1.0 : 1.0)
            : (lWL >= lWR ? 1.0 : -1.0);
          seawallParallelTurnSec = 1.8;
          seawallParallelLeftSec = 7.5;
          seawallParallelStrokeClock = 0.0;
          track.locked = false;
          phase = "acquire_target";
          yield {
            lx: clamp(seawallParallelSign * 0.75, -0.85, 0.85),
            ly: -0.55,
            rx: clamp(seawallParallelSign * 0.42, -0.42, 0.42),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_wall_follow",
          };
          const pdtPar0 = stepDt(ctx.obs);
          totalElapsed += pdtPar0;
          continue;
        }
        const blockedByRepeatedLadderFails = Boolean(!headOnLadderNow && ladderUpFailsNow >= 2 && (angledGeoLadderNow || washedOutRecentLadderNow));
        if (blockedByRepeatedLadderFails) {
          globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
          seawallLadderStallSec = 0.0;
          seawallLadderClimbLeftSec = 0.0;
          seawallRev180Sign = (lConf >= 0.30 && Math.abs(lWL - lWR) >= 0.25)
            ? (lWL > lWR ? -1.0 : 1.0)
            : (uLLad >= uRLad ? -1.0 : 1.0);
          seawallRev180PhaseASec = 3.6;
          seawallRev180LeftSec = 3.6;
          seawallRev180StrokeClock = 0.0;
          track.locked = false;
          phase = "acquire_target";
          yield {
            lx: clamp(seawallRev180Sign * 0.35, -0.85, 0.85),
            ly: 1.0,
            rx: clamp(seawallRev180Sign * 0.42, -0.42, 0.42),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_reverse_180",
          };
          const rdt180b = stepDt(ctx.obs);
          totalElapsed += rdt180b;
          continue;
        }
        // FSM v230g.1 (#2455 E304 c05 t=60.5..65s seawall ladder grab & drop cure!):
        // Immediately after `swim_to_shore_climb_square` grabs a vertical seawall ladder, hold pure vertical climb
        // (`lx=0, ly=-0.95, buttons=[]`) BEFORE `marina_pier_escape` or `patio_enclosure_road_exit` (`ly=+0.50`) can
        // pull Jason back down off the ladder into the canal! Clears immediately if dry open boulevard or car door reached.
        let postSquareLadderLock = Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) || 0.0;
        if (postSquareLadderLock > 0) {
          const dryBoulevardClearLad = Boolean(
            (qteLad === 1 && vfLad >= 0.12) ||
            (genuineRoadClearOfWallLad && (Number(obs.roadFrac) || 0) >= 0.30 && lWA < 0.05 && lWL < 0.10 && lWR < 0.10)
          );
          if (dryBoulevardClearLad) {
            postSquareLadderLock = 0.0;
            globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
          } else {
            postSquareLadderLock = Math.max(0.0, postSquareLadderLock - dtProbe);
            globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = postSquareLadderLock;
            seawallLadderClimbLeftSec = Math.max(seawallLadderClimbLeftSec, Math.min(4.5, postSquareLadderLock + dtProbe));
            globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
            globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
            globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
          }
        }
        const onSeawallLadderNow = headOnLadderNow || angledGeoLadderNow || washedOutRecentLadderNow;
        if (onSeawallLadderNow) {
          if (motLad < 1.2 || recentWaterExitNow) {
            seawallLadderStallSec += dtProbe;
          } else {
            seawallLadderStallSec = Math.max(0.0, seawallLadderStallSec - dtProbe);
          }
          const needImmediateClimb = (headOnLadderNow && recentWaterExitNow) || angledGeoLadderNow;
          const needStallClimb = (headOnLadderNow && (seawallLadderStallSec + 1e-6) >= 1.5) ||
            (washedOutRecentLadderNow && (seawallLadderStallSec + 1e-6) >= 0.5);
          if (seawallLadderClimbLeftSec <= 0 && (needImmediateClimb || needStallClimb)) {
            seawallLadderClimbLeftSec = headOnLadderNow ? 4.0 : 3.5;
            seawallLadderStallSec = 0.0;
          }
        } else {
          seawallLadderStallSec = 0.0;
          if (!recentWaterExitNow && postSquareLadderLock <= 0) seawallLadderClimbLeftSec = 0.0;
        }
        if (seawallLadderClimbLeftSec > 0) {
          seawallLadderClimbLeftSec = Math.max(0.0, seawallLadderClimbLeftSec - dtProbe);
          // Protect topping-out frames against `dismiss_onfoot_back_circle` & stale `patio_enclosure_road_exit`!
          globalThis.__SWIM_LADDER_POST_GRACE_SEC__ = 2.5;
          globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
          if (seawallLadderClimbLeftSec <= 0 && (stillSurroundedBySeawallWater || bevWallBlockingLad || (corridor.maxRoad9 < 0.08 && (Number(obs.roadFrac) || 0) < 0.05))) {
            globalThis.__SEAWALL_LADDER_UP_FAILS__ = (Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0) + 1;
          }
          track.locked = false;
          track.dipStreak = 0;
          closeContactStreakSec = 0.0;
          marinaPierActive = false;
          marinaPierSec = 0.0;
          phase = "acquire_target";
          yield {
            lx: 0,
            ly: -0.95,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_seawall_ladder_climb_up",
          };
          const ldt = stepDt(ctx.obs);
          totalElapsed += ldt;
          continue;
        }
      } else {
        seawallLadderStallSec = 0.0;
        seawallLadderClimbLeftSec = 0.0;
      }

      // v212 Fix 1A (#2036/#2037 E269 c08..c17 90° tire-corner `post_swim_inland_sprint` bounce cure):
      // Active 2-phase 180° open-channel escape (`3.0s` back-out pivot -> `4.5s` open-channel stroke).
      // Flat sunlit green canal water (`E269 c16 f=260..320`) spoofs `r9max=0.83, rf=0.38, fs=0.00`, so NEVER abort
      // `postSwimRev180LeftSec` early on road/BEV alone — only abort on an actual car door (`qteCls===1 && vehFrac>=0.12`)!
      if (obs.s1 === "on_foot" && postSwimRev180LeftSec > 0) {
        const realCarDoorPsR = Boolean(
          Number(obs.qteCls) === 1 && (Number(obs.vehFrac) || 0) >= 0.12
        );
        if (realCarDoorPsR) {
          postSwimRev180LeftSec = 0.0;
          postSwimRev180PhaseASec = 0.0;
        } else {
          postSwimRev180LeftSec = Math.max(0.0, postSwimRev180LeftSec - dtProbe);
          postSwimRev180PhaseASec = Math.max(0.0, postSwimRev180PhaseASec - dtProbe);
          postSwimRev180StrokeClock += dtProbe;
          track.locked = false;
          phase = "acquire_target";
          const inPsRevA = postSwimRev180PhaseASec > 0;
          const psRevStroke = !inPsRevA && ((postSwimRev180StrokeClock % 0.36) < 0.16);
          yield {
            lx: round4(postSwimRev180Sign * (inPsRevA ? 0.45 : 0.18)),
            ly: inPsRevA ? 1.0 : -1.0,
            rx: inPsRevA ? round4(postSwimRev180Sign * 0.42) : 0.0,
            ry: 0, r2: 0, l2: 0,
            buttons: psRevStroke ? ["cross"] : [],
            stage: "on_foot",
            tag: "pos:swim_to_shore_reverse_180",
          };
          const psRevDt = stepDt(ctx.obs);
          totalElapsed += psRevDt;
          continue;
        }
      } else if (obs.s1 !== "on_foot") {
        postSwimWallPinSec = 0.0;
        postSwimRev180LeftSec = 0.0;
      }

      // v141-pit166 (#1145 E166 c06) + v208 (#1950 E254 c09..c18 & E256 c05..c06 罪惡市河 Canal-Pier Retreat Cure!):
      // Immediately after climbing out of water onto a wooden/concrete pier (`__POST_SWIM_INLAND_SPRINT_SEC__ > 0`):
      //   1) Hold inland retreat until truly clear of water (`wA/wL/wR < 0.08`, strictly capped at 12.0s non-zombie!).
      //   2) Turn-camera-first (`ly=0, buttons=[]`) strictly toward pure minimap `landBearing`/dry side whenever
      //      `wA >= 0.15`, narrow pier (`wL >= 0.65 && wR >= 0.65`), or sharp sideways inland bearing (`|lB| >= 0.72` with side water).
      //   3) When sunlit pier glare flips immutable `static_guards` `roadDrySign` opposite `landBearing` (E254 c10/c18!)
      //      or cliff pivot stalls >= 2.2s, run K6-clean pure-camera `stage: "qte_lockpick"` (`pos:post_swim_inland_cam_turn`,
      //      `lx=0, ly=0, rx=drySign*0.72, ry=-0.10, buttons=[]`) to rotate cleanly 120°+ inland with ZERO footsteps!
      //   4) Once facing inland (`wA < 0.15`), steer strictly away from `wL/wR >= 0.12` even if `|lB| < 0.15`, and suppress
      //      erratic `cross` sprint while bordering water (`wL/wR >= 0.22 || wA >= 0.08`).
      if (
        obs.s1 === "on_foot" &&
        Number.isFinite(globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) &&
        globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ > 0 &&
        !((Number(obs.qteCls) || 0) === 1 && (Number(obs.vehFrac) || 0) >= 0.08) &&
        ((Number(obs.vehFrac) || 0) < 0.14 || (corridor.hasR && corridor.maxRoad9 < 0.10))
      ) {
        const psMgConf = mgPier ? (Number(mgPier.landConf) || 0.0) : 0.0;
        const psWA = mgPier ? (Number(mgPier.waterAhead) || 0.0) : 0.0;
        const psWL = mgPier ? (Number(mgPier.waterLeft) || 0.0) : 0.0;
        const psWR = mgPier ? (Number(mgPier.waterRight) || 0.0) : 0.0;
        const psWaterSum = psWA + psWL + psWR;
        const psLB = (mgPier && Number.isFinite(Number(mgPier.landBearing))) ? clamp(Number(mgPier.landBearing), -1.0, 1.0) : 0.0;
        const psWaterFrac = Number(obs.waterFrac) || 0.0;
        const psSirenAll3 = Boolean(psWA >= 0.85 && psWL >= 0.85 && psWR >= 0.85 && psWaterFrac < 0.08);
        const psMaxRoad9 = corridor.hasR ? corridor.maxRoad9 : 0.0;
        const psCenterRoadAvg = ((Number(corridor.R[3]) || 0) + (Number(corridor.R[4]) || 0) + (Number(corridor.R[5]) || 0)) / 3.0;
        const psLeftRoadMax = Math.max(Number(corridor.R[0]) || 0, Number(corridor.R[1]) || 0, Number(corridor.R[2]) || 0);
        const psRightRoadMax = Math.max(Number(corridor.R[6]) || 0, Number(corridor.R[7]) || 0, Number(corridor.R[8]) || 0);
        const psClearOfAllWater = Boolean(
          psMgConf < 0.25 || psSirenAll3 || (psWA < 0.08 && psWL < 0.08 && psWR < 0.08)
        );
        const deepInlandNow = Boolean(
          postSwimInlandElapsed >= 2.5 &&
          psMaxRoad9 >= 0.50 &&
          (Number(obs.roadFrac) || 0) >= 0.25 &&
          psClearOfAllWater &&
          psWaterFrac < 0.08
        );
        if (deepInlandNow) {
          globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0.0;
          globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0.0;
          globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
          globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
          postSwimInlandElapsed = 0.0;
        } else {
          let psHoldTot = (Number(globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__) || 0.0) + dtProbe;
          globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = psHoldTot;
          let psCamCd = Math.max(0.0, (Number(globalThis.__POST_SWIM_CAM_TURN_CD_SEC__) || 0.0) - dtProbe);
          globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = psCamCd;
          let psCamLeft = Number(globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__) || 0.0;
          let psConflictSec = Number(globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__) || 0.0;

          const psHasFlow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const psFlowVal = psHasFlow ? Number(obs.flowMagMean) : 99.0;
          const psDrySign = (psMgConf >= 0.25 && !psSirenAll3)
            ? (Math.abs(psLB) >= 0.15
              ? (psLB >= 0 ? 1.0 : -1.0)
              : (Math.abs(psWL - psWR) >= 0.05 ? (psWL > psWR ? 1.0 : -1.0) : (postSwimInlandSign !== 0.0 ? postSwimInlandSign : -1.0)))
            : (postSwimInlandSign !== 0.0 ? postSwimInlandSign : -1.0);
          if (psMgConf >= 0.25 && !psSirenAll3) {
            postSwimInlandSign = psDrySign;
          }

          // Anti-glare / pinned-cliff pure-camera inland turn detector (`stage: "qte_lockpick"`, 0 K6 masks, lx=0, ly=0!)
          const psRoadDry = computeStaticGuardRoadDrySign(obs);
          const psGlareConflict = Boolean(psMgConf >= 0.25 && !psSirenAll3 && psWA >= 0.30 && psRoadDry !== 0 && psRoadDry !== psDrySign);
          const psCliffStall = Boolean(psMgConf >= 0.25 && !psSirenAll3 && psWA >= 0.30 && ((psHasFlow && psFlowVal < 0.010) || psWA >= 0.50));
          if (psCamLeft <= 0.0 && psCamCd <= 0.0) {
            if (psGlareConflict) {
              psConflictSec += dtProbe * 3.5;
            } else if (psCliffStall) {
              psConflictSec += dtProbe;
            } else {
              psConflictSec = Math.max(0.0, psConflictSec - dtProbe * 2.0);
            }
            if ((psConflictSec + 1e-6) >= 2.2) {
              psCamLeft = 1.35;
              globalThis.__POST_SWIM_CAM_TURN_SIGN__ = psDrySign;
              psConflictSec = 0.0;
            }
          }
          globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = psConflictSec;

          // Hold inland retreat cleanly up to 12.0s total cap while water still borders Jason (`wA/wL/wR >= 0.08`)!
          const psDecRate = psCamLeft > 0.0 ? 0.25 : 1.0;
          let psRemainNext = Math.max(0.0, globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ - dtProbe * psDecRate);
          if (psRemainNext <= 0.25 && !psClearOfAllWater && psHoldTot < 12.0) {
            psRemainNext = 0.50;
          }
          globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = psRemainNext;
          postSwimInlandElapsed += dtProbe;
          postSwimSprintClock += dtProbe;
          track.locked = false;
          track.dipStreak = 0;
          closeContactStreakSec = 0.0;
          phase = "acquire_target";
          const psSprintTap = (postSwimSprintClock % 0.36) < 0.16;
          const psAheadZeroRoadDropOff = Boolean(
            corridor.hasR &&
            psMaxRoad9 >= 0.35 &&
            psCenterRoadAvg < 0.08 &&
            (Number(corridor.R[4]) || 0) < 0.08 &&
            Math.abs(psLeftRoadMax - psRightRoadMax) >= 0.25
          );
          const psNightWaterOrVoidDropOff = Boolean(
            psWaterFrac >= 0.16 ||
            (psMgConf < 0.25 && corridor.hasR && psMaxRoad9 < 0.15)
          );
          const psNeedTurnCameraFirst = Boolean(
            psMgConf >= 0.25 && !psSirenAll3 && (
              psWA >= 0.15 ||
              (psWL >= 0.65 && psWR >= 0.65) ||
              (Math.max(psWL, psWR) >= 0.25 && Math.abs(psLB) >= 0.72)
            )
          );

          if (psCamLeft > 0.0) {
            if (psMgConf >= 0.25 && !psSirenAll3 && psWA < 0.12 && Math.abs(psLB) < 0.45) {
              psCamLeft = 0.0;
              globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
              globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = 2.5;
            } else {
              psCamLeft = Math.max(0.0, psCamLeft - dtProbe);
              globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = psCamLeft;
              if (psCamLeft <= 0.0) globalThis.__POST_SWIM_CAM_TURN_CD_SEC__ = 2.5;
              const camTurnSignPs = (Number(globalThis.__POST_SWIM_CAM_TURN_SIGN__) || psDrySign) >= 0 ? 1.0 : -1.0;
              yield {
                lx: 0,
                ly: 0,
                rx: round4(camTurnSignPs * 0.72),
                ry: -0.10,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "qte_lockpick",
                tag: "pos:post_swim_inland_cam_turn",
              };
              const psDtCam = stepDt(ctx.obs);
              totalElapsed += psDtCam;
              continue;
            }
          }

          // v212 Fix 1A (#2036 E269 c08/c10/c16): When `post_swim_inland_sprint` slams head-first into a vertical
          // concrete seawall / boat-slip tire corner (`bev.frontStaticMax>=0.65` or `bfc<=1.0` or `uC<0.35&&d4<0.35`)
          // with low progress (`mm<4.0` or `flow<0.011`) and zero center road (`R[4]<0.25`) for `>= 1.40s`,
          // CANCEL forward inland sprint immediately and launch 2-phase `pos:swim_to_shore_reverse_180`!
          const psBev = readObsBevLock(obs);
          const psFs = (psBev && psBev.frontStaticMax !== undefined && psBev.frontStaticMax !== null && Number.isFinite(Number(psBev.frontStaticMax)))
            ? Number(psBev.frontStaticMax) : 0.0;
          const psHasBfc = Boolean(psBev && psBev.bestFwdClearM !== undefined && psBev.bestFwdClearM !== null && Number.isFinite(Number(psBev.bestFwdClearM)));
          const psBfc = psHasBfc ? Number(psBev.bestFwdClearM) : 99.0;
          const psHasMm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const psMm = psHasMm ? Number(obs.minimapDiff) : 99.0;
          const psUC = Number.isFinite(Number(corridor.hood[1])) ? Number(corridor.hood[1]) : 0.85;
          const psD4 = Number.isFinite(Number(corridor.rawD4)) ? Number(corridor.rawD4) : 0.85;
          const psWallAhead = Boolean(
            psFs >= 0.65 ||
            (psHasBfc && psBfc <= 1.0 && psFs >= 0.45) ||
            (psUC < 0.35 && psD4 < 0.35)
          );
          const psLowProgress = Boolean(
            (psHasMm && psMm < 4.0) ||
            (psHasFlow && psFlowVal < 0.011)
          );
          const psNoCenterRoad = !corridor.hasR || (Number(corridor.R[4]) || 0) < 0.25;
          if (psWallAhead && psLowProgress && psNoCenterRoad && !psNeedTurnCameraFirst) {
            postSwimWallPinSec += dtProbe;
            if ((postSwimWallPinSec + 1e-6) >= 1.40) {
              postSwimWallPinSec = 0.0;
              globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0.0;
              globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0.0;
              globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
              globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
              postSwimInlandElapsed = 0.0;
              const curReStrPs = (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0
                ? (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) : 0;
              globalThis.__SWIM_REENTRY_STREAK__ = Math.max(2, curReStrPs + 1);
              globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 30.0;
              if (psMgConf >= 0.30 && !psSirenAll3 && Math.abs(psWL - psWR) >= 0.25) {
                postSwimRev180Sign = psWL > psWR ? -1.0 : 1.0;
              } else if (psBev && psBev.leftClearM !== undefined && psBev.rightClearM !== undefined &&
                         Number.isFinite(Number(psBev.leftClearM)) && Number.isFinite(Number(psBev.rightClearM)) &&
                         Math.abs(Number(psBev.rightClearM) - Number(psBev.leftClearM)) >= 0.50) {
                postSwimRev180Sign = Number(psBev.rightClearM) >= Number(psBev.leftClearM) ? 1.0 : -1.0;
              } else {
                const pRevPh = Number(globalThis.__SWIM_REV180_PHASE__) || 0;
                postSwimRev180Sign = (pRevPh % 2 === 0) ? -1.0 : 1.0;
                globalThis.__SWIM_REV180_PHASE__ = (pRevPh + 1) % 2;
              }
              postSwimRev180PhaseASec = 3.0;
              postSwimRev180LeftSec = 7.5;
              postSwimRev180StrokeClock = 0.0;
              globalThis.__SWIM_REV180_TURN_SIGN__ = postSwimRev180Sign;
              globalThis.__SWIM_REV180_PHASEA_SEC__ = 3.5;
              globalThis.__SWIM_REV180_LEFT_SEC__ = 11.5;
              track.locked = false;
              phase = "acquire_target";
              yield {
                lx: round4(postSwimRev180Sign * 0.45),
                ly: 1.0,
                rx: round4(postSwimRev180Sign * 0.42),
                ry: 0, r2: 0, l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:swim_to_shore_reverse_180",
              };
              const psRevDt0 = stepDt(ctx.obs);
              totalElapsed += psRevDt0;
              continue;
            }
          } else {
            postSwimWallPinSec = Math.max(0.0, postSwimWallPinSec - dtProbe * 0.5);
          }

          if (psNeedTurnCameraFirst) {
            const drySidePs = psWA >= 0.20 && Math.abs(psWL - psWR) >= 0.12
              ? (psWL <= psWR ? -1.0 : 1.0)
              : psDrySign;
            yield {
              lx: round4(drySidePs * 0.75),
              ly: 0.0,
              rx: round4(drySidePs * 0.42),
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:post_swim_inland_sprint",
            };
          } else if (psAheadZeroRoadDropOff) {
            const drySideRoad = psLeftRoadMax >= psRightRoadMax ? -1.0 : 1.0;
            postSwimNightTurnSign = drySideRoad;
            yield {
              lx: round4(drySideRoad * 0.75),
              ly: 0.0,
              rx: round4(drySideRoad * 0.45),
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:post_swim_inland_sprint",
            };
          } else if (psNightWaterOrVoidDropOff) {
            if (postSwimNightTurnSign === 0.0) {
              if (Math.abs(psLeftRoadMax - psRightRoadMax) >= 0.15) {
                postSwimNightTurnSign = psLeftRoadMax >= psRightRoadMax ? -1.0 : 1.0;
              } else {
                const hLPs = Number(corridor.hood[0]) || 0.5;
                const hRPs = Number(corridor.hood[2]) || 0.5;
                postSwimNightTurnSign = hRPs >= hLPs ? 1.0 : -1.0;
              }
            }
            yield {
              lx: round4(postSwimNightTurnSign * 0.75),
              ly: 0.0,
              rx: round4(postSwimNightTurnSign * 0.45),
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:post_swim_inland_sprint",
            };
          } else {
            postSwimNightTurnSign = 0.0;
            let psSteer = 0.0;
            if (psMgConf >= 0.25 && !psSirenAll3 && Math.abs(psLB) >= 0.15) {
              psSteer = clamp(psLB * 0.85, -0.80, 0.80);
            } else if (psMgConf >= 0.25 && !psSirenAll3 && (psWL >= 0.12 || psWR >= 0.12)) {
              // Strictly bias away from side canal bank even when |landBearing| < 0.15 (cures E256 c05 t=60.5s!)
              const bankBias = psWL > psWR ? 1.0 : -1.0;
              psSteer = clamp(bankBias * Math.max(0.35, Math.max(psWL, psWR) * 1.4), -0.75, 0.75);
            } else {
              let bestPsIdx = 4;
              let bestPsSc = -1.0;
              for (let bi = 0; bi < 9; bi++) {
                const rv = Number(corridor.R[bi]) || 0.0;
                const dv = Number(corridor.D[bi]) || 0.5;
                // Strictly penalize zero-road drop-offs when real road (`psMaxRoad9 >= 0.25`) exists elsewhere!
                const dropOffPen = (psMaxRoad9 >= 0.25 && rv < 0.08) ? 0.25 : 1.0;
                const sc = (2.5 * rv + 0.8 * dv) * dropOffPen;
                if (sc > bestPsSc) { bestPsSc = sc; bestPsIdx = bi; }
              }
              psSteer = clamp((bestPsIdx - 4) * 0.20, -0.75, 0.75);
            }
            const psNearSideBank = Boolean(psMgConf >= 0.25 && !psSirenAll3 && (psWA >= 0.08 || psWL >= 0.22 || psWR >= 0.22));
            yield {
              lx: round4(psSteer),
              ly: -1.0,
              rx: round4(clamp(psSteer * 0.45, -0.42, 0.42)),
              ry: 0, r2: 0, l2: 0,
              buttons: (psSprintTap && !psNearSideBank) ? ["cross"] : [],
              stage: "on_foot",
              tag: "pos:post_swim_inland_sprint",
            };
          }
          const psDt = stepDt(ctx.obs);
          totalElapsed += psDt;
          continue;
        }
      } else if (obs.s1 !== "on_foot") {
        postSwimInlandElapsed = 0.0;
        globalThis.__POST_SWIM_CLIFF_CONFLICT_SEC__ = 0.0;
        globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0.0;
      }

      // Pit Stop 100 (#903 E100 c04..c08 Yacht Marina Pier & Jet-Ski Trap Cure!):
      // When `s1 === "on_foot"` on a marina pier / waterfront promenade surrounded by boats/yachts (`roadAhead < 0.08`,
      // `waterAhead + waterLeft + waterRight >= 0.45`, `landConf >= 0.25`), VETO vehicle lock (`track.locked = false`)
      // and sprint strictly inland toward `landBearing` (`pos:marina_pier_escape`, automatically guarded by
      // `static_guards.js` water-cliff shield!) until `roadAhead >= 0.20`!
      let sirenFlashPierVetoNow = false;
      if (obs.s1 === "on_foot" && mgPier && !(Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) > 0)) {
        const pConf = Number(mgPier.landConf) || 0.0;
        const pRoad = Number(mgPier.roadAhead) || 0.0;
        const pWA = Number(mgPier.waterAhead) || 0.0;
        const pWL = Number(mgPier.waterLeft) || 0.0;
        const pWR = Number(mgPier.waterRight) || 0.0;
        const pWaterSum = pWA + pWL + pWR;
        const pLandBear = Number.isFinite(Number(mgPier.landBearing)) ? clamp(Number(mgPier.landBearing), -1.0, 1.0) : 0.0;
        const pVehFrac = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
        // Pit Stop 100 + v147-pit174 (#1191 E174 c01 f=374..611 marina boatyard jet-ski/yacht trap):
        // Also escape marina docks where water lies directly ahead (`pWA >= 0.30 && pRoad <= 0.18`) with only
        // small distant boat/trailer blobs (`pVehFrac < 0.10`, not docked at a real car!) so Jason steers inland
        // along `landBearing` straight back to the sunlit boulevard instead of flanking yachts/jet-skis!
        // v152-pit179 (#1221 E179 c06 f=980..1085): When nighttime minimapGeo is blind (`pConf < 0.25`) AND
        // SemSeg sees open water directly ahead (`waterFrac >= 0.14`) with no real car (`pVehFrac < 0.10`),
        // immediately drop phantom boat/water targets and pivot cleanly in place away from the dark pier edge!
        const nightWaterFracNow = Number(obs.waterFrac) || 0.0;
        const postSwimNightGuardOn = Number.isFinite(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) && globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0;
        // v153-pit180 (#1225 Live-Swift zero-`waterFrac` fallback): Live Swift omits `obs.waterFrac` (`undefined`).
        // During the 35s post-swim waterfront guard (`__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0`), ALSO treat pitch-black
        // zero-road pier voids (`corridor.hasR && corridor.maxRoad9 < 0.10`, `pConf < 0.25`, `pVehFrac < 0.08`, `qteCls === 0`)
        // as a dark water-edge drop-off so `pos:night_water_edge_pivot` works 100% live on PS5!
        const nightZeroRoadPostSwimVoid = Boolean(
          postSwimNightGuardOn &&
          corridor.hasR &&
          corridor.maxRoad9 < 0.10 &&
          pVehFrac < 0.08 &&
          (Number(obs.qteCls) || 0) === 0
        );
        const nightWaterEdgeNow = Boolean(
          pConf < 0.25 &&
          waterfrontRetreatLeftSec <= 0.0 && (
            (nightWaterFracNow >= 0.14 && nightWaterFracNow < 0.30 && pVehFrac < 0.10 && !(Number(obs.qteCls) === 1 && pVehFrac >= 0.08)) ||
            nightZeroRoadPostSwimVoid
          )
        );
        if (nightWaterEdgeNow) {
          track.locked = false;
          track.dipStreak = 0;
          closeContactStreakSec = 0.0;
          phase = "acquire_target";
          if (nightWaterEdgeSign === 0.0) {
            const lRoadNw = Math.max(Number(corridor.R[0]) || 0, Number(corridor.R[1]) || 0, Number(corridor.R[2]) || 0);
            const rRoadNw = Math.max(Number(corridor.R[6]) || 0, Number(corridor.R[7]) || 0, Number(corridor.R[8]) || 0);
            if (Math.abs(lRoadNw - rRoadNw) >= 0.15) {
              nightWaterEdgeSign = lRoadNw >= rRoadNw ? -1.0 : 1.0;
            } else {
              nightWaterEdgeSign = (Number(corridor.hood[2]) || 0.5) >= (Number(corridor.hood[0]) || 0.5) ? 1.0 : -1.0;
            }
          }
          yield {
            lx: round4(nightWaterEdgeSign * 0.75),
            ly: 0.0,
            rx: round4(nightWaterEdgeSign * 0.42),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:night_water_edge_pivot",
          };
          const nwDt = stepDt(ctx.obs);
          totalElapsed += nwDt;
          continue;
        } else if (nightWaterFracNow < 0.08) {
          nightWaterEdgeSign = 0.0;
        }
        // v156-pit183 (#1250 E183 c06/c07 23.8s dry cafe-alley 1★ blue siren flash `marina_pier_escape` cure!):
        // Under 1★ red/blue police siren flash, `minimapGeo` alternates `landConf=0` <-> `wA>=0.90, wL>=0.90, wR>=0.90`
        // (`97.5%` saturated blue flash while `maxRoad9=0.94..0.96`, impossible on real piers where `wSum_max=0.79`!).
        const curPierZeroConf = Boolean(Number.isFinite(pConf) && pConf <= 0.01);
        const curPierAllWater = Boolean(pWA >= 0.90 && pWL >= 0.90 && pWR >= 0.90);
        if ((prevPierZeroConf && curPierAllWater) || (prevPierAllWater && curPierZeroConf)) {
          sirenFlashPierSuppressSec = 4.0;
        } else if (sirenFlashPierSuppressSec > 0) {
          sirenFlashPierSuppressSec = Math.max(0.0, sirenFlashPierSuppressSec - dtProbe);
        }
        prevPierZeroConf = curPierZeroConf;
        prevPierAllWater = curPierAllWater;
        const hasRfPier = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
        const pureBlueFlashSatPier = Boolean(
          pWA >= 0.95 && pWL >= 0.95 && pWR >= 0.90 &&
          (corridor.maxRoad9 >= 0.65 || (hasRfPier && Number(obs.roadFrac) >= 0.20))
        );
        const S_pier = globalThis.__FSM_SURVIVAL_SF__;
        const wantedFlashDryTarmacPier = Boolean(
          pWA >= 0.98 && pWL >= 0.98 && pWR >= 0.98 &&
          S_pier && typeof S_pier.isWantedFlashAllWaterDryTarmacVeto === "function" &&
          S_pier.isWantedFlashAllWaterDryTarmacVeto(obs, ctx, { skipCv: true })
        );
        const sirenFlashPierVeto = Boolean(sirenFlashPierSuppressSec > 0 || pureBlueFlashSatPier || wantedFlashDryTarmacPier);
        sirenFlashPierVetoNow = sirenFlashPierVeto;
        // FSM v232n (#3073 E348 c02 `FIRST RATE CAR RENTAL` dry inland parking-lot overpass-shadow veto):
        // Dark freeway overpass shadows & distant minimap-edge canals on dry asphalt produce `waterFrac < 0.01`,
        // `roadAhead >= 0.42`, low flank water (`min(wL,wR) < 0.05 && max(wL,wR) < 0.20`), moderate `waterAhead < 0.45`,
        // AND low shoreline confidence (`landConf < 0.75`) OR dry land straight ahead (`|landBearing| < 0.40`).
        // Strictly preserves real marina piers/promenades (`landConf >= 0.80 && |landBearing| >= 0.45`, heavy flank water,
        // `waterAhead >= 0.45`, `waterFrac >= 0.01`, or `roadAhead < 0.42`)!
        const pWfNow = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
          ? Number(obs.waterFrac) : null;
        const pDryLotOverpassShadow = Boolean(
          mgPier &&
          pWfNow !== null && pWfNow < 0.01 &&
          pRoad >= 0.42 &&
          Math.min(pWL, pWR) < 0.05 &&
          Math.max(pWL, pWR) < 0.20 &&
          pWA < 0.45 &&
          (pConf < 0.75 || Math.abs(pLandBear) < 0.40)
        );
        // v185-promenade-breakout-and-dest-debounce (#1566 E215 c06..c11 9-min Brick Waterfront Promenade Zero-Car Trap!):
        // On wide brick pedestrian promenades, `minimapGeo.roadAhead` reads `0.50..0.67` so `marina_pier_escape` (`pRoad<=0.18`)
        // stays silent while Jason paces beside the seawall with `0` stealable cars (`vehFrac<0.02` or tiny e-scooter `<0.08`
        // unlocked) and massive cumulative waterfront exposure (`wA>=0.30 || wL+wR>=0.60` >= 4.0s). Persist timers across
        // `lock_and_approach_target`'s 24s timeout via `globalThis` so `>=25s` triggers a clean `11s` inland breakout!
        if (!sirenFlashPierVeto) {
          let promNoCar = Number(globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__) || 0.0;
          let promWater = Number(globalThis.__WATERFRONT_PROMENADE_WATER_SEC__) || 0.0;
          const promEscLeftPre = Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0.0;
          const promWaterExpNow = Boolean(!pDryLotOverpassShadow && pConf >= 0.25 && (pWA >= 0.30 || (pWL + pWR) >= 0.60));
          let promRealCarHold = Number(globalThis.__WATERFRONT_PROMENADE_REAL_CAR_SEC__) || 0.0;
          const realCarFrameProm = Boolean(
            (Number(obs.qteCls) === 1 && pVehFrac >= 0.06) ||
            (pVehFrac >= 0.14 && pWA < 0.15)
          );
          if (realCarFrameProm) {
            promRealCarHold += dtProbe;
          } else {
            promRealCarHold = Math.max(0.0, promRealCarHold - dtProbe * 2.0);
          }
          globalThis.__WATERFRONT_PROMENADE_REAL_CAR_SEC__ = promRealCarHold;
          const realCarResetProm = Boolean(
            (Number(obs.qteCls) === 1 && pVehFrac >= 0.06 && promRealCarHold >= 0.25) ||
            promRealCarHold >= 1.5
          );
          if (realCarResetProm) {
            promNoCar = 0.0;
            promWater = 0.0;
          } else if (promEscLeftPre <= 0.0) {
            if (pVehFrac < 0.02) {
              promNoCar += dtProbe;
            } else if (!track.locked && pVehFrac < 0.08) {
              promNoCar += dtProbe * (promWaterExpNow ? 1.0 : 0.75);
            }
            if (promWaterExpNow) {
              promWater += dtProbe;
            } else if (pConf >= 0.40 && pWA < 0.05 && pWL < 0.05 && pWR < 0.05 && pRoad >= 0.25) {
              promWater = Math.max(0.0, promWater - dtProbe * 0.5);
              if (promWater <= 0.0) promNoCar = Math.max(0.0, promNoCar - dtProbe * 0.5);
            }
          }
          globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__ = promNoCar;
          globalThis.__WATERFRONT_PROMENADE_WATER_SEC__ = promWater;
        }
        const onMarinaPierNow = Boolean(
          !sirenFlashPierVeto && (
            (pConf >= 0.25 && pRoad < 0.08 && pWaterSum >= 0.45) ||
            (pConf >= 0.30 && pWA >= 0.30 && pRoad <= 0.18 && pVehFrac < 0.10 && closeContactStreakSec < 0.04 && Number(obs.qteCls) !== 1)
          )
        );
        if (pConf >= 0.30 && pWA >= 0.30 && pRoad <= 0.18 && !sirenFlashPierVeto) {
          waterEdgeMemorySec = 2.2;
          lastWaterEdgeSafeSign = Math.abs(pWL - pWR) >= 0.12
            ? (pWL <= pWR ? -1.0 : 1.0)
            : (Math.abs(pLandBear) >= 0.15 ? (pLandBear >= 0 ? 1.0 : -1.0) : lastWaterEdgeSafeSign);
        }
        if (marinaPierActive) {
          if (sirenFlashPierVeto || (pConf >= 0.25 && pRoad >= 0.20 && pWA < 0.15) || (pConf >= 0.25 && pWaterSum < 0.15 && pWA < 0.15)) {
            // v195 (E226 c18/c19 Bayside Yacht Marina Pier T-Junction):
            // Concrete pier decks read `pRoad=0.67..0.80`, so when `marina_pier_escape` exits merely because `pWA`
            // dipped <0.15 while water surround STILL lingers (`pWaterSum >= 0.20`), latch 22s docked-yacht veto
            // AND arm a sustained 14s `waterfront_promenade_escape` inland breakout so Jason walks completely off the pier!
            if (!sirenFlashPierVeto && pConf >= 0.25 && pWaterSum >= 0.20) {
              globalThis.__MARINA_YACHT_VETO_SEC__ = Math.max(Number(globalThis.__MARINA_YACHT_VETO_SEC__) || 0.0, 22.0);
              if ((Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0.0) <= 0.0) {
                globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 14.0;
                const mEscSign = marinaPierLockedSign !== 0.0
                  ? marinaPierLockedSign
                  : (Math.abs(pLandBear) >= 0.15 ? (pLandBear >= 0 ? 1.0 : -1.0) : (pWL > pWR ? 1.0 : -1.0));
                globalThis.__WATERFRONT_PROMENADE_ESCAPE_SIGN__ = mEscSign;
                globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 1.2;
                globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0.0;
              }
            }
            marinaPierActive = false;
            marinaPierSec = 0.0;
            marinaPierLowConfSec = 0.0;
            marinaPierLockedSign = 0.0;
          } else if (pConf < 0.25) {
            // v184-tire-fakeladder-and-waterfront-cure (E214 c17 f=1864 dark waterfront park lawn landConf=0 flicker!):
            // Do NOT instantly cancel marina_pier_escape on a 1-frame dark-lawn landConf dropout — hold inland turn up to 1.8s!
            marinaPierLowConfSec += dtProbe;
            if ((marinaPierLowConfSec + 1e-6) >= 1.8) {
              marinaPierActive = false;
              marinaPierSec = 0.0;
              marinaPierLowConfSec = 0.0;
              marinaPierLockedSign = 0.0;
            }
          } else {
            marinaPierLowConfSec = 0.0;
          }
        } else if (onMarinaPierNow) {
          marinaPierSec += dtProbe;
          if ((marinaPierSec + 1e-6) >= 0.30) {
            marinaPierActive = true;
            marinaPierLowConfSec = 0.0;
            marinaPierLockedSign = Math.abs(pWL - pWR) >= 0.12
              ? (pWL <= pWR ? -1.0 : 1.0)
              : (Math.abs(pLandBear) >= 0.15 ? (pLandBear >= 0 ? 1.0 : -1.0) : -1.0);
          }
        } else {
          marinaPierSec = 0.0;
        }
        if (marinaPierActive) {
          globalThis.__MARINA_PIER_RECENT_SEC__ = 6.0;
          track.locked = false;
          track.dipStreak = 0;
          closeContactStreakSec = 0.0;
          phase = "acquire_target";
          // v208 (#1950/#1951 E256 c07..c17 28,473-frame `marina_pier_escape` railing glare & under-deck pin cure!):
          //   1) Anti-glare / pinned-cliff pure-camera breakout (`pos:marina_pier_cam_turn`, `stage: "qte_lockpick"`,
          //      `lx=0, ly=0, rx=inlandSign*0.78, ry=-0.15/+0.20, buttons=[]`, 0 K6 masks!): breaks E256 c07..c13
          //      wooden-railing `roadDrySign` ±5° phase-lock in ~0.63s (49.2% oppSignLb -> 0.0%!) with ZERO water footsteps!
          //   2) Railing / curb vault pulse (`pos:marina_pier_vault_square`, `stage: "qte_mash_square"`, `buttons: ["square"]`,
          //      0.24s, 0 K6 masks!) when stalled >= 2.2s facing inland (`pWA < 0.15`)!
          //   3) Under-deck / railing back-out + open-side detour (`pos:marina_pier_pin_detour`, `ly=+0.48` back-out
          //      then open-side strafe, 0 K6 masks!) when stalled >= 3.0s against `uC < 0.24` beams (E256 c15..c17)!
          const mpHasFlow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
          const mpFlowVal = mpHasFlow ? Number(obs.flowMagMean) : 99.0;
          const mpHasMm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const mpMmVal = mpHasMm ? Number(obs.minimapDiff) : 99.0;
          const mpUL = Number.isFinite(Number(corridor.hood[0])) ? Number(corridor.hood[0]) : 0.85;
          const mpUC = Number.isFinite(Number(corridor.hood[1])) ? Number(corridor.hood[1]) : 0.85;
          const mpUR = Number.isFinite(Number(corridor.hood[2])) ? Number(corridor.hood[2]) : 0.85;

          let mpCamLeft = Number(globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__) || 0.0;
          let mpCamCd = Math.max(0.0, (Number(globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__) || 0.0) - dtProbe);
          globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = mpCamCd;
          let mpVaultLeft = Number(globalThis.__MARINA_PIER_VAULT_LEFT_SEC__) || 0.0;
          let mpVaultCd = Math.max(0.0, (Number(globalThis.__MARINA_PIER_VAULT_CD_SEC__) || 0.0) - dtProbe);
          globalThis.__MARINA_PIER_VAULT_CD_SEC__ = mpVaultCd;
          let mpDetourLeft = Number(globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__) || 0.0;
          let mpCliffSec = Number(globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__) || 0.0;
          let mpStallSec = Number(globalThis.__MARINA_PIER_STALL_SEC__) || 0.0;

          const mpInlandSign = (pConf >= 0.25 && Math.abs(pLandBear) >= 0.15)
            ? (pLandBear >= 0 ? 1.0 : -1.0)
            : (pConf >= 0.25 && Math.abs(pWL - pWR) >= 0.12
              ? (pWL <= pWR ? -1.0 : 1.0)
              : (marinaPierLockedSign !== 0.0 ? marinaPierLockedSign : -1.0));

          // Active pure-camera inland breakout (`qte_lockpick`, 0 K6 masks, zero foot motion)
          if (mpCamLeft > 0.0) {
            if (pConf >= 0.25 && pWA < 0.12 && Math.abs(pLandBear) < 0.45) {
              mpCamLeft = 0.0;
              globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0.0;
              globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 2.5;
            } else {
              mpCamLeft = Math.max(0.0, mpCamLeft - dtProbe);
              globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = mpCamLeft;
              if (mpCamLeft <= 0.0) globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 2.5;
              const camSgn = (Number(globalThis.__MARINA_PIER_CAM_TURN_SIGN__) || mpInlandSign) >= 0 ? 1.0 : -1.0;
              const camCnt = Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 1;
              yield {
                lx: 0,
                ly: 0,
                rx: round4(camSgn * 0.78),
                ry: camCnt % 2 === 1 ? -0.15 : 0.20,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "qte_lockpick",
                tag: "pos:marina_pier_cam_turn",
              };
              const pdtCam = stepDt(ctx.obs);
              totalElapsed += pdtCam;
              continue;
            }
          }

          // Active railing/curb `square` vault pulse — OFF by default in FSM v230o (#2629 #1)
          if (allowDryLandSquareVault && mpVaultLeft > 0.0) {
            if (pConf >= 0.25 && pWA >= 0.18) {
              globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.0;
            } else {
              mpVaultLeft = Math.max(0.0, mpVaultLeft - dtProbe);
              globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = mpVaultLeft;
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: ["square"],
                stage: "qte_mash_square",
                tag: "pos:marina_pier_vault_square",
              };
              const pdtVlt = stepDt(ctx.obs);
              totalElapsed += pdtVlt;
              continue;
            }
          }

          // Active under-deck / railing back-out + open-side detour (`on_foot`, 0 K6 masks!)
          if (mpDetourLeft > 0.0) {
            if (pConf >= 0.25 && pWA >= 0.25) {
              globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0.0;
            } else {
              mpDetourLeft = Math.max(0.0, mpDetourLeft - dtProbe);
              globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = mpDetourLeft;
              const detSgn = (Number(globalThis.__MARINA_PIER_DETOUR_SIGN__) || mpInlandSign) >= 0 ? 1.0 : -1.0;
              const inBackPhase = mpDetourLeft > 1.8;
              yield {
                lx: round4(detSgn * (inBackPhase ? 0.80 : 0.78)),
                ly: inBackPhase ? 0.48 : (pWA >= 0.15 ? 0.0 : -0.65),
                rx: round4(detSgn * (inBackPhase ? 0.42 : 0.38)),
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:marina_pier_pin_detour",
              };
              const pdtDet = stepDt(ctx.obs);
              totalElapsed += pdtDet;
              continue;
            }
          }

          // Pit Stop 101 (#906 E101 c04/c05 narrow marina finger-pier water-basin guard!) + v184 + v208:
          // ALWAYS check `pWA >= 0.20` OR dark-lawn dropout (`pConf < 0.25`) — NEVER sprint forward off the seawall!
          // Detect glare conflict (`roadDrySign === -mpInlandSign`) or pinned low-flow cliff stall to trigger `pos:marina_pier_cam_turn`!
          if (pWA >= 0.20 || pConf < 0.25) {
            mpStallSec = Math.max(0.0, mpStallSec - dtProbe);
            globalThis.__MARINA_PIER_STALL_SEC__ = mpStallSec;
            if (pConf >= 0.25 && pWA >= 0.30 && mpCamCd <= 0.0) {
              const mpRoadDry = computeStaticGuardRoadDrySign(obs);
              const mpGlareConflict = Boolean(mpRoadDry !== 0 && mpRoadDry !== mpInlandSign);
              if (mpGlareConflict) {
                mpCliffSec += dtProbe * 3.5;
              } else if (mpHasFlow && mpFlowVal < 0.010) {
                mpCliffSec += dtProbe * 1.1;
              } else {
                mpCliffSec += dtProbe * 0.65;
              }
              if ((mpCliffSec + 1e-6) >= 2.2) {
                globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 1.50;
                globalThis.__MARINA_PIER_CAM_TURN_SIGN__ = mpInlandSign;
                globalThis.__MARINA_PIER_CAM_TURN_COUNT__ = (Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 0) + 1;
                mpCliffSec = 0.0;
                globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = 0.0;
                const camCntNow = Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 1;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: round4(mpInlandSign * 0.78),
                  ry: camCntNow % 2 === 1 ? -0.15 : 0.20,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "qte_lockpick",
                  tag: "pos:marina_pier_cam_turn",
                };
                const pdtCam0 = stepDt(ctx.obs);
                totalElapsed += pdtCam0;
                continue;
              }
            } else {
              mpCliffSec = Math.max(0.0, mpCliffSec - dtProbe);
            }
            globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = mpCliffSec;

            let drySideSign;
            if (pConf >= 0.25 && Math.abs(pWL - pWR) >= 0.20) {
              drySideSign = pWL <= pWR ? -1.0 : 1.0;
              marinaPierLockedSign = drySideSign;
            } else {
              if (marinaPierLockedSign === 0.0) {
                marinaPierLockedSign = pWL <= pWR ? -1.0 : 1.0;
              }
              drySideSign = marinaPierLockedSign;
            }
            yield {
              lx: round4(drySideSign * 0.70),
              ly: 0.0,
              rx: round4(drySideSign * 0.35),
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:marina_pier_escape",
            };
          } else {
            mpCliffSec = Math.max(0.0, mpCliffSec - dtProbe * 2.0);
            globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = mpCliffSec;

            // Track railing / under-deck beam stall while facing inland (`pWA < 0.20`)!
            const mpPinnedNow = Boolean(
              (mpHasFlow && mpFlowVal < 0.010) ||
              mpUC < 0.24 ||
              (mpHasMm && mpMmVal < 1.5 && mpUC < 0.40)
            );
            if (mpPinnedNow) {
              mpStallSec += dtProbe;
            } else {
              mpStallSec = Math.max(0.0, mpStallSec - dtProbe * 2.0);
              if (mpHasFlow && mpFlowVal >= 0.018 && mpUC >= 0.45 && pWA < 0.10) {
                globalThis.__MARINA_PIER_DETOUR_CYCLE__ = 0;
              }
            }
            globalThis.__MARINA_PIER_STALL_SEC__ = mpStallSec;

            if (allowDryLandSquareVault && (mpStallSec + 1e-6) >= 2.2 && pWA < 0.15 && mpVaultCd <= 0.0) {
              globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.24;
              globalThis.__MARINA_PIER_VAULT_CD_SEC__ = 5.0;
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: ["square"],
                stage: "qte_mash_square",
                tag: "pos:marina_pier_vault_square",
              };
              const pdtVlt0 = stepDt(ctx.obs);
              totalElapsed += pdtVlt0;
              continue;
            }
            if ((mpStallSec + 1e-6) >= 3.0) {
              const detCycle = (Number(globalThis.__MARINA_PIER_DETOUR_CYCLE__) || 0) + 1;
              globalThis.__MARINA_PIER_DETOUR_CYCLE__ = detCycle;
              const d0 = Number.isFinite(Number(corridor.D[0])) ? Number(corridor.D[0]) : 0.5;
              const d1 = Number.isFinite(Number(corridor.D[1])) ? Number(corridor.D[1]) : 0.5;
              const d2 = Number.isFinite(Number(corridor.D[2])) ? Number(corridor.D[2]) : 0.5;
              const d6 = Number.isFinite(Number(corridor.D[6])) ? Number(corridor.D[6]) : 0.5;
              const d7 = Number.isFinite(Number(corridor.D[7])) ? Number(corridor.D[7]) : 0.5;
              const d8 = Number.isFinite(Number(corridor.D[8])) ? Number(corridor.D[8]) : 0.5;
              const openL = mpUL + (d0 + d1 + d2) / 3.0;
              const openR = mpUR + (d6 + d7 + d8) / 3.0;
              let detSgn = Math.abs(openL - openR) >= 0.08
                ? (openL > openR ? -1.0 : 1.0)
                : mpInlandSign;
              // Prefer dry side if open side faces heavy water and opposite side isn't solid zero
              if (detSgn < 0 && pWL >= 0.55 && pWR < 0.15 && mpUR >= 0.12) detSgn = 1.0;
              else if (detSgn > 0 && pWR >= 0.55 && pWL < 0.15 && mpUL >= 0.12) detSgn = -1.0;
              if (detCycle >= 2 && detCycle % 2 === 0) detSgn = -detSgn;
              globalThis.__MARINA_PIER_DETOUR_SIGN__ = detSgn;
              globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 3.0;
              globalThis.__MARINA_PIER_STALL_SEC__ = 0.0;
              yield {
                lx: round4(detSgn * 0.80),
                ly: 0.48,
                rx: round4(detSgn * 0.42),
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:marina_pier_pin_detour",
              };
              const pdtDet0 = stepDt(ctx.obs);
              totalElapsed += pdtDet0;
              continue;
            }

            const pierSign = Math.abs(pLandBear) >= 0.15 ? (pLandBear >= 0 ? 1.0 : -1.0) : (pWR >= pWL ? -1.0 : 1.0);
            const pierLx = round4(clamp(Math.abs(pLandBear) >= 0.15 ? (pLandBear * 0.85) : (pierSign * 0.45), -0.85, 0.85));
            const pierRx = round4(clamp(Math.abs(pLandBear) >= 0.15 ? (pLandBear * 0.42) : (pierSign * 0.25), -0.45, 0.45));
            yield {
              lx: pierLx,
              ly: -1.0,
              rx: pierRx,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: mpUC < 0.30 ? [] : ["cross"],
              stage: "on_foot",
              tag: "pos:marina_pier_escape",
            };
          }
          const pdt = stepDt(ctx.obs);
          totalElapsed += pdt;
          continue;
        }
      } else {
        marinaPierActive = false;
        marinaPierSec = 0.0;
        marinaPierLowConfSec = 0.0;
        marinaPierLockedSign = 0.0;
      }

      // v200 P1 (#1698/#1699 E231 c11..c12 `MEN` dry concrete park restroom false `s1="in_water"`, `wat=1,070f`):
      // Treat dry-land minimap-vetoed `s1 === "in_water"` (`isDryLandMinimapVeto` OR `lc>=0.25 && wALR<0.15 && wf<0.12`)
      // identically to `on_foot` across `patio_enclosure_road_exit`, `garage_wall_pin_uturn`, `alcove_uturn_escape`,
      // `relevel_nadir_camera_up`, and `ledge_sidestep_escape` — while preserving 100% real ocean/harbor swim detection!
      function isOnFootOrFakeTealWallObs(oW) {
        if (!oW) return false;
        if (oW.s1 === "on_foot") return true;
        if (oW.s1 === "in_water") {
          const wfW = (oW.waterFrac !== undefined && oW.waterFrac !== null && Number.isFinite(Number(oW.waterFrac)))
            ? Number(oW.waterFrac) : 0.0;
          if (wfW >= 0.12) return false;
          const S_dryW = globalThis.__FSM_SURVIVAL_SF__;
          if (S_dryW && typeof S_dryW.isDryLandMinimapVeto === "function" && S_dryW.isDryLandMinimapVeto(oW)) {
            return true;
          }
          const mgW = (oW.minimapGeo && typeof oW.minimapGeo === "object") ? oW.minimapGeo : null;
          if (
            mgW &&
            (Number(mgW.landConf) || 0) >= 0.25 &&
            (Number(mgW.waterAhead) || 0) < 0.15 &&
            (Number(mgW.waterLeft) || 0) < 0.15 &&
            (Number(mgW.waterRight) || 0) < 0.15
          ) {
            return true;
          }
        }
        return false;
      }

      // v185-promenade-breakout-and-dest-debounce (#1566 E215 c06..c11 Brick Waterfront Promenade Inland Breakout!):
      // After `>= 25.0s` on_foot without any real stealable car (`vehFrac < 0.02` / unlocked e-scooter `< 0.08`) AND
      // `>= 4.0s` cumulative waterfront exposure (`wA >= 0.30 || wL + wR >= 0.60`, even with `roadAhead >= 0.20`!),
      // arm an `11.0s` water-shielded `180°` inland breakout sprint (`pos:waterfront_promenade_escape`) to walk off
      // the brick promenade back to a real car street!
      if (obs.s1 === "on_foot" && !sirenFlashPierVetoNow && !marinaPierActive) {
        const pmConf = mgPier ? (Number(mgPier.landConf) || 0.0) : 0.0;
        const pmWA = mgPier ? (Number(mgPier.waterAhead) || 0.0) : 0.0;
        const pmWL = mgPier ? (Number(mgPier.waterLeft) || 0.0) : 0.0;
        const pmWR = mgPier ? (Number(mgPier.waterRight) || 0.0) : 0.0;
        const pmLandBear = (mgPier && Number.isFinite(Number(mgPier.landBearing))) ? clamp(Number(mgPier.landBearing), -1.0, 1.0) : 0.0;
        const pmVeh = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
        let pmEscLeft = Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0.0;
        const pmNoCar = Number(globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__) || 0.0;
        const pmWater = Number(globalThis.__WATERFRONT_PROMENADE_WATER_SEC__) || 0.0;
        if (pmEscLeft <= 0.0 && (pmNoCar + 1e-6) >= 25.0 && (pmWater + 1e-6) >= 4.0) {
          pmEscLeft = 11.0;
          globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = pmEscLeft;
          globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__ = 0.0;
          globalThis.__WATERFRONT_PROMENADE_WATER_SEC__ = 0.0;
          globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0.0;
          let initSign = 1.0;
          if (pmConf >= 0.25 && Math.abs(pmWL - pmWR) >= 0.15) {
            initSign = pmWL > pmWR ? 1.0 : -1.0;
          } else if (pmConf >= 0.25 && Math.abs(pmLandBear) >= 0.15) {
            initSign = pmLandBear >= 0 ? 1.0 : -1.0;
          }
          globalThis.__WATERFRONT_PROMENADE_ESCAPE_SIGN__ = initSign;
          const initPivotExtra = (pmConf >= 0.25 && pmWA >= 0.20)
            ? 1.0
            : ((pmConf >= 0.25 && (pmWL >= 0.45 || pmWR >= 0.45)) ? 1.2 : 0.0);
          globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = initPivotExtra;
        }
        if (pmEscLeft > 0.0) {
          // v195 (E226 c18/c19) + FSM v232n (#3073 E348 c02 dry rental-lot parked SUVs):
          // Only abort waterfront_promenade_escape on genuine dry street/parking-lot car
          // (`qteCls === 1`, OR `pmVeh >= 0.14` with ZERO surrounding water, OR on 100% zero-water dry asphalt
          // `pmDryClearNow && pmWf < 0.01 && pmRoad >= 0.35` when a visible non-commercial parked sedan/SUV
          // `pmVeh >= 0.08 || (parkedCarTarget.present && !movingFast && area >= 0.020)` is present!),
          // NEVER on docked white marina yachts (`pmWA >= 0.05` / `pmWL >= 0.05` / `pmWR >= 0.05`) or zero-car brick promenades!
          const pmRoad = mgPier ? (Number(mgPier.roadAhead) || 0.0) : 0.0;
          const pmWf = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
            ? Number(obs.waterFrac) : 0.0;
          const pmDryClearNow = Boolean(
            pmConf >= 0.40 && pmWA < 0.05 && pmWL < 0.05 && pmWR < 0.05 &&
            pmRoad >= 0.25
          );
          if (pmDryClearNow) {
            globalThis.__MARINA_PIER_TRAP_COUNT__ = 0;
          }
          const pmTr = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
          const pmPt = (pmTr && pmTr.parkedCarTarget && typeof pmTr.parkedCarTarget === "object") ? pmTr.parkedCarTarget : null;
          const pmDryVisibleSedan = Boolean(
            pmDryClearNow &&
            pmWf < 0.01 &&
            pmRoad >= 0.35 && (
              pmVeh >= 0.08 ||
              (
                pmPt && pmPt.present === true &&
                pmPt.isMovingFast !== true &&
                pmPt.isOversizedCommercial !== true &&
                pmPt.isYellowHeavyEquip !== true &&
                pmPt.isOwnRedSuvRisk !== true &&
                (Number(pmPt.area) || 0) >= 0.020
              )
            )
          );
          if (Number(obs.qteCls) === 1 || (pmVeh >= 0.14 && pmWA < 0.05 && pmWL < 0.05 && pmWR < 0.05) || pmDryVisibleSedan) {
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0.0;
            globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0.0;
            globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0.0;
          } else {
            track.locked = false;
            track.dipStreak = 0;
            closeContactStreakSec = 0.0;
            phase = "acquire_target";
            const escSign = (Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_SIGN__) || 1.0) >= 0 ? 1.0 : -1.0;
            let pivotExtra = Number(globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__) || 0.0;
            let pmStall = Number(globalThis.__WATERFRONT_PROMENADE_STALL_SEC__) || 0.0;
            // v208 (#1950/#1951 E256 c07..c17): Apply anti-glare pure-camera breakout + railing vault + under-deck back-out
            // inside `waterfront_promenade_escape` as well so Jason never grinds into railings/beams for 253s!
            const pmInlandSign = (pmConf >= 0.25 && Math.abs(pmLandBear) >= 0.15)
              ? (pmLandBear >= 0 ? 1.0 : -1.0)
              : escSign;
            let pmCamLeft = Number(globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__) || 0.0;
            let pmCamCd = Math.max(0.0, (Number(globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__) || 0.0) - dtProbe);
            globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = pmCamCd;
            let pmVaultLeft = Number(globalThis.__MARINA_PIER_VAULT_LEFT_SEC__) || 0.0;
            let pmVaultCd = Math.max(0.0, (Number(globalThis.__MARINA_PIER_VAULT_CD_SEC__) || 0.0) - dtProbe);
            globalThis.__MARINA_PIER_VAULT_CD_SEC__ = pmVaultCd;
            if (pmCamLeft > 0.0) {
              if (pmConf >= 0.25 && pmWA < 0.12 && Math.abs(pmLandBear) < 0.45) {
                globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0.0;
                globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 2.5;
              } else {
                pmCamLeft = Math.max(0.0, pmCamLeft - dtProbe);
                globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = pmCamLeft;
                if (pmCamLeft <= 0.0) globalThis.__MARINA_PIER_CAM_TURN_CD_SEC__ = 2.5;
                const pmCamSgn = (Number(globalThis.__MARINA_PIER_CAM_TURN_SIGN__) || pmInlandSign) >= 0 ? 1.0 : -1.0;
                const pmCamCnt = Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 1;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: round4(pmCamSgn * 0.78),
                  ry: pmCamCnt % 2 === 1 ? -0.15 : 0.20,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "qte_lockpick",
                  tag: "pos:waterfront_promenade_cam_turn",
                };
                const pmdtCam = stepDt(ctx.obs);
                totalElapsed += pmdtCam;
                continue;
              }
            }
            if (allowDryLandSquareVault && pmVaultLeft > 0.0) {
              if (pmConf >= 0.25 && pmWA >= 0.18) {
                globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.0;
              } else {
                pmVaultLeft = Math.max(0.0, pmVaultLeft - dtProbe);
                globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = pmVaultLeft;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: ["square"],
                  stage: "qte_mash_square",
                  tag: "pos:waterfront_promenade_vault_square",
                };
                const pmdtVlt = stepDt(ctx.obs);
                totalElapsed += pmdtVlt;
                continue;
              }
            }
            if (pmConf >= 0.25 && pmWA >= 0.30 && pmCamCd <= 0.0) {
              const pmRoadDry = computeStaticGuardRoadDrySign(obs);
              const pmHasFlowC = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
              let pmCliffSec = Number(globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__) || 0.0;
              if (pmRoadDry !== 0 && pmRoadDry !== pmInlandSign) {
                pmCliffSec += dtProbe * 3.5;
              } else if (pmHasFlowC && Number(obs.flowMagMean) < 0.010) {
                pmCliffSec += dtProbe * 1.1;
              } else {
                pmCliffSec += dtProbe * 0.5;
              }
              if ((pmCliffSec + 1e-6) >= 2.2) {
                globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 1.50;
                globalThis.__MARINA_PIER_CAM_TURN_SIGN__ = pmInlandSign;
                globalThis.__MARINA_PIER_CAM_TURN_COUNT__ = (Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 0) + 1;
                globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = 0.0;
                const pmCamCnt0 = Number(globalThis.__MARINA_PIER_CAM_TURN_COUNT__) || 1;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: round4(pmInlandSign * 0.78),
                  ry: pmCamCnt0 % 2 === 1 ? -0.15 : 0.20,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "qte_lockpick",
                  tag: "pos:waterfront_promenade_cam_turn",
                };
                const pmdtCam0 = stepDt(ctx.obs);
                totalElapsed += pmdtCam0;
                continue;
              }
              globalThis.__MARINA_PIER_CLIFF_CONFLICT_SEC__ = pmCliffSec;
            }
            let outLx = 0.0;
            let outLy = -0.95;
            let outRx = 0.0;
            let outBtns = ["cross"];
            if ((pmConf >= 0.25 && pmWA >= 0.20) || (pmConf < 0.25 && pivotExtra > 0.0)) {
              // v195 (E226 c18/c19): Facing canal/marina yachts -> gently step back (`ly=0.40 < 0.55`, K6 & Rule-2 safe!)
              // while pivoting sharply (`lx=±0.78, rx=±0.45`, ZERO `cross`!) so Jason backs off the pier rail and swings 180° inland!
              outLx = round4(escSign * 0.78);
              outLy = 0.40;
              outRx = round4(escSign * 0.45);
              outBtns = [];
              if (pmConf >= 0.25 && pmWA >= 0.20) {
                pivotExtra = Math.max(pivotExtra, 0.9);
              }
              pmEscLeft = Math.max(0.0, pmEscLeft - dtProbe * 0.35);
              pmStall = 0.0;
            } else if (pivotExtra > 0.0) {
              // Finish perpendicular 90°/180° inland rotation before sprinting!
              outLx = round4(escSign * 0.78);
              outLy = 0.25;
              outRx = round4(escSign * 0.45);
              outBtns = [];
              pivotExtra = Math.max(0.0, pivotExtra - dtProbe);
              pmEscLeft = Math.max(0.0, pmEscLeft - dtProbe * 0.35);
              pmStall = 0.0;
            } else {
              // Facing inland away from canal: sustained inland sprint off the brick promenade / marina pier!
              const hasMmPm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
              const mmPm = hasMmPm ? Number(obs.minimapDiff) : 99.0;
              const hasFlowPm = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
              const flowPm = hasFlowPm ? Number(obs.flowMagMean) : 99.0;
              const uLPm = Number.isFinite(Number(corridor.hood[0])) ? Number(corridor.hood[0]) : 0.85;
              const uCPm = Number.isFinite(Number(corridor.hood[1])) ? Number(corridor.hood[1]) : 0.85;
              const uRPm = Number.isFinite(Number(corridor.hood[2])) ? Number(corridor.hood[2]) : 0.85;
              if ((hasMmPm && mmPm < 0.45) || (hasFlowPm && flowPm < 0.012 && uCPm < 0.42) || uCPm < 0.28) {
                pmStall += dtProbe;
              } else {
                pmStall = Math.max(0.0, pmStall - dtProbe * 2.0);
              }
              // v208: railing vault pulse — OFF by default in FSM v230o (#2629 #1)
              if (allowDryLandSquareVault && (pmStall + 1e-6) >= 2.2 && pmWA < 0.15 && pmVaultCd <= 0.0) {
                globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0.24;
                globalThis.__MARINA_PIER_VAULT_CD_SEC__ = 5.0;
                globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = pmStall;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: ["square"],
                  stage: "qte_mash_square",
                  tag: "pos:waterfront_promenade_vault_square",
                };
                const pmdtVlt0 = stepDt(ctx.obs);
                totalElapsed += pmdtVlt0;
                continue;
              }
              let deepIdxPm = 4;
              let deepValPm = -1.0;
              for (let di = 0; di < 9; di++) {
                const dv = Number(corridor.D[di]) || 0.5;
                if (dv > deepValPm) { deepValPm = dv; deepIdxPm = di; }
              }
              const xDeepPm = CORRIDOR_X[deepIdxPm];
              if (pmStall >= 1.6) {
                // Patio railing / under-deck beam trap behind pier: back out (`ly=+0.48`) when crushed (`uC<0.22`)
                // else crisp detour pivot along deepest open walkway!
                const d0p = Number.isFinite(Number(corridor.D[0])) ? Number(corridor.D[0]) : 0.5;
                const d1p = Number.isFinite(Number(corridor.D[1])) ? Number(corridor.D[1]) : 0.5;
                const d2p = Number.isFinite(Number(corridor.D[2])) ? Number(corridor.D[2]) : 0.5;
                const d6p = Number.isFinite(Number(corridor.D[6])) ? Number(corridor.D[6]) : 0.5;
                const d7p = Number.isFinite(Number(corridor.D[7])) ? Number(corridor.D[7]) : 0.5;
                const d8p = Number.isFinite(Number(corridor.D[8])) ? Number(corridor.D[8]) : 0.5;
                const leftDPm2 = uLPm + (d0p + d1p + d2p) / 3.0;
                const rightDPm2 = uRPm + (d6p + d7p + d8p) / 3.0;
                let avoidSign2 = rightDPm2 >= leftDPm2 ? 1.0 : -1.0;
                if (pmWL >= 0.35 && pmWR < 0.15 && uRPm >= 0.12) avoidSign2 = 1.0;
                else if (pmWR >= 0.35 && pmWL < 0.15 && uLPm >= 0.12) avoidSign2 = -1.0;
                outLx = round4(clamp(avoidSign2 * 0.78, -0.82, 0.82));
                outLy = uCPm < 0.22 ? 0.48 : -0.55;
                outRx = round4(clamp(avoidSign2 * 0.42, -0.45, 0.45));
                outBtns = (pmWA < 0.10 && uCPm >= 0.22) ? ["cross"] : [];
                if (pmStall >= 2.6) pmStall = 0.0;
              } else if (uCPm < 0.28 || pmStall >= 0.8) {
                const leftDPm = ((Number(corridor.D[0]) || 0.5) + (Number(corridor.D[1]) || 0.5) + (Number(corridor.D[2]) || 0.5)) / 3.0;
                const rightDPm = ((Number(corridor.D[6]) || 0.5) + (Number(corridor.D[7]) || 0.5) + (Number(corridor.D[8]) || 0.5)) / 3.0;
                let avoidSign = rightDPm >= leftDPm ? 1.0 : -1.0;
                if (pmWL >= 0.30 && pmWR < 0.15 && uRPm >= 0.12) avoidSign = 1.0;
                else if (pmWR >= 0.30 && pmWL < 0.15 && uLPm >= 0.12) avoidSign = -1.0;
                outLx = round4(clamp(avoidSign * 0.65, -0.75, 0.75));
                outLy = uCPm < 0.16 ? 0.40 : -0.85;
                outRx = round4(clamp(avoidSign * 0.32, -0.35, 0.35));
                outBtns = uCPm < 0.24 ? [] : ["cross"];
              } else if (pmConf >= 0.25 && pmWL >= 0.25 && pmWL > pmWR + 0.10) {
                outLx = 0.55;
                outLy = -0.95;
                outRx = 0.28;
                outBtns = ["cross"];
              } else if (pmConf >= 0.25 && pmWR >= 0.25 && pmWR > pmWL + 0.10) {
                outLx = -0.55;
                outLy = -0.95;
                outRx = -0.28;
                outBtns = ["cross"];
              } else if (pmConf >= 0.25 && Math.abs(pmLandBear) >= 0.20 && (pmWA + pmWL + pmWR) >= 0.15) {
                outLx = round4(clamp(pmLandBear * 0.55, -0.55, 0.55));
                outLy = -0.95;
                outRx = round4(clamp(pmLandBear * 0.28, -0.30, 0.30));
                outBtns = ["cross"];
              } else {
                outLx = round4(clamp(xDeepPm * 0.35, -0.45, 0.45));
                outLy = -0.95;
                outRx = round4(clamp(xDeepPm * 0.18, -0.25, 0.25));
                outBtns = ["cross"];
              }
              pmEscLeft = Math.max(0.0, pmEscLeft - dtProbe);
            }
            const C_geoPm = globalThis.__FSM_DRIVING_CORE__;
            const geoPm = (C_geoPm && typeof C_geoPm.readMinimapGeoShield === "function") ? C_geoPm.readMinimapGeoShield(obs) : null;
            if (geoPm && (geoPm.cliffActive || geoPm.waterAhead >= 0.25)) {
              outLx = round4(geoPm.cliffLx);
              outLy = round4(Math.max(0.0, geoPm.cliffLy));
              outRx = round4(geoPm.cliffRx);
              outBtns = [];
            }
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = pmEscLeft;
            globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = pivotExtra;
            globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = pmStall;
            yield {
              lx: outLx,
              ly: outLy,
              rx: outRx,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: outBtns,
              stage: "on_foot",
              tag: "pos:waterfront_promenade_escape",
            };
            const pmdt = stepDt(ctx.obs);
            totalElapsed += pmdt;
            continue;
          }
        }
      } else if (obs.s1 !== "on_foot") {
        globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0.0;
        globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0.0;
        globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0.0;
      }

      // v134-pit159 (#1116 E159 c05) + v141-pit166 (#1145 E166 c06 f=1195..1255 wooden pier drop-off guard!):
      // Works BOTH when `obs.waterFrac >= 0.18` AND (even when live Swift omits `obs.waterFrac`!) during the 35s
      // post-swim waterfront guard (`__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0`) whenever `s1 === "on_foot"` faces a
      // zero-road pier drop-off (`centerRoadAvg < 0.08`, one side `roadMax < 0.05` while the opposite side has bright
      // dry road `>= 0.55`, `vehFrac < 0.08`, `qteCls === 0`) — immediately drops phantom water targets & retreats inland!
      if (obs.s1 === "on_foot") {
        const wfNow = (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)))
          ? Number(obs.waterFrac) : 0.0;
        const vehFracWf = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)))
          ? Number(obs.vehFrac) : 0.0;
        const qteWf = Number(obs.qteCls) || 0;
        const postSwimGuardOn = Number.isFinite(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) && globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0;
        const centerRoadAvgWf = ((Number(corridor.R[3]) || 0) + (Number(corridor.R[4]) || 0) + (Number(corridor.R[5]) || 0)) / 3.0;
        const leftRoadMaxWf = Math.max(Number(corridor.R[0]) || 0, Number(corridor.R[1]) || 0, Number(corridor.R[2]) || 0);
        const rightRoadMaxWf = Math.max(Number(corridor.R[6]) || 0, Number(corridor.R[7]) || 0, Number(corridor.R[8]) || 0);
        const pierDropOffZeroRoad = Boolean(
          postSwimGuardOn &&
          vehFracWf < 0.08 &&
          qteWf === 0 &&
          centerRoadAvgWf < 0.08 &&
          ((leftRoadMaxWf >= 0.55 && rightRoadMaxWf < 0.05) || (rightRoadMaxWf >= 0.55 && leftRoadMaxWf < 0.05))
        );
        if ((wfNow >= 0.18 && vehFracWf < 0.12 && qteWf === 0) || pierDropOffZeroRoad) {
          waterfrontVisualSec += dtProbe;
          const wfTrigger = pierDropOffZeroRoad
            ? ((waterfrontVisualSec + 1e-6) >= 0.15)
            : ((wfNow >= 0.30 && (waterfrontVisualSec + 1e-6) >= 0.30) || (waterfrontVisualSec + 1e-6) >= 0.70);
          if (wfTrigger && waterfrontRetreatLeftSec <= 0.0) {
            waterfrontRetreatLeftSec = 2.8;
            waterfrontVisualSec = 0.0;
            waterfrontRetreatCount++;
            // Prefer inland road side from corridorRoad9, else minimapGeo.landBearing, else alternate ±1!
            let leftRoadWf = 0.0;
            let rightRoadWf = 0.0;
            for (let ri = 0; ri < 4; ri++) leftRoadWf += Number(corridor.R[ri]) || 0.0;
            for (let ri = 5; ri < 9; ri++) rightRoadWf += Number(corridor.R[ri]) || 0.0;
            if (Math.abs(leftRoadWf - rightRoadWf) >= 0.25) {
              waterfrontRetreatSign = leftRoadWf > rightRoadWf ? -1.0 : 1.0;
            } else if (mgPier && (Number(mgPier.landConf) || 0) >= 0.20 && Number.isFinite(Number(mgPier.landBearing)) && Math.abs(Number(mgPier.landBearing)) >= 0.15) {
              waterfrontRetreatSign = Number(mgPier.landBearing) >= 0 ? 1.0 : -1.0;
            } else {
              waterfrontRetreatSign = (waterfrontRetreatCount % 2 === 1) ? 1.0 : -1.0;
            }
          }
        } else if (wfNow < 0.12 && !pierDropOffZeroRoad) {
          waterfrontVisualSec = Math.max(0.0, waterfrontVisualSec - dtProbe * 1.5);
        }
        if (waterfrontRetreatLeftSec > 0.0) {
          waterfrontRetreatLeftSec = Math.max(0.0, waterfrontRetreatLeftSec - dtProbe);
          track.locked = false;
          track.dipStreak = 0;
          closeContactStreakSec = 0.0;
          phase = "acquire_target";
          // v142-pit167 (#1153 audit nit 2): keep Phase A zero-forward retreat while pierDropOffZeroRoad still holds even when live Swift omits obs.waterFrac!
          if (waterfrontRetreatLeftSec > 1.3 || wfNow >= 0.16 || pierDropOffZeroRoad) {
            // Phase A (backstep + pivot 180° away from boardwalk/water edge, ZERO forward motion into water!)
            yield {
              lx: round4(waterfrontRetreatSign * 0.80),
              ly: 0.55,
              rx: round4(waterfrontRetreatSign * 0.42),
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:waterfront_boardwalk_retreat",
            };
          } else {
            // Phase B (facing inland dry land `wfNow < 0.16` -> walk cleanly inland toward road!)
            let bestRoadIdxWf = 4;
            let bestRoadValWf = -1.0;
            for (let bi = 0; bi < 9; bi++) {
              const scWf = (Number(corridor.R[bi]) || 0.0) * 2.0 + (Number(corridor.D[bi]) || 0.5);
              if (scWf > bestRoadValWf) {
                bestRoadValWf = scWf;
                bestRoadIdxWf = bi;
              }
            }
            const inlandSteer = clamp((bestRoadIdxWf - 4) * 0.20, -0.75, 0.75);
            yield {
              lx: round4(inlandSteer),
              ly: -0.90,
              rx: round4(clamp(inlandSteer * 0.45, -0.42, 0.42)),
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:waterfront_boardwalk_retreat",
            };
          }
          const wdt = stepDt(ctx.obs);
          totalElapsed += wdt;
          continue;
        }
      } else {
        waterfrontVisualSec = 0.0;
        waterfrontRetreatLeftSec = 0.0;
      }

      // v135-pit160 (#1119 E160 c06/c07 LOMBIKE Rental Bike Rack Avoidance — User Iron Law #1!):
      // Never lock onto or steal a bicycle/LOMBIKE rack on foot — backstep & turn away cleanly (`pos:avoid_bicycle_rack`)!
      const C_bikeLa = globalThis.__FSM_DRIVING_CORE__;
      if (obs.s1 === "on_foot" && C_bikeLa && typeof C_bikeLa.detectBicycleOcr === "function" && C_bikeLa.detectBicycleOcr(obs)) {
        track.locked = false;
        track.dipStreak = 0;
        closeContactStreakSec = 0.0;
        phase = "acquire_target";
        yield {
          lx: 0.75,
          ly: 0.55,
          rx: 0.38,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "on_foot",
          tag: "pos:avoid_bicycle_rack",
        };
        const bkDt = stepDt(ctx.obs);
        totalElapsed += bkDt;
        continue;
      }

      // v201 P2b (E236 c16/c17 TOPFUN RC Drone Van `支付入場費` / `-$250` blacklist!):
      // Never walk up to, pay `-$250`, or steal a TOPFUN RC Drone Van (`pos:avoid_rc_drone_van`)!
      if (obs.s1 === "on_foot" && C_bikeLa && typeof C_bikeLa.detectRcDroneVanOcr === "function" && C_bikeLa.detectRcDroneVanOcr(obs)) {
        track.locked = false;
        track.dipStreak = 0;
        closeContactStreakSec = 0.0;
        phase = "acquire_target";
        yield {
          lx: 0.75,
          ly: 0.55,
          rx: 0.42,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "on_foot",
          tag: "pos:avoid_rc_drone_van",
        };
        const rcDt = stepDt(ctx.obs);
        totalElapsed += rcDt;
        continue;
      }

      // Pit Stop 94 (#883) + FSM v230p (#2649/#2651 E316) + FSM v230t (#2703 E321 c04 95s Sky-Zenith Overpass Cure!):
      // `DepthAnythingV2` returns `cd4=0.00, uHood=[0,0,0]` on blue sky & concrete highway overpasses while BEV
      // `camPitchEst` can emit false `-45°` nadir even when `bev.pitchDeg` is level (`-3.9° .. -1.2° .. +15°`)!
      // 1) Whenever `pos:relevel_sky_camera_down` fires (`ry=+0.80`), arm shared deterministic `3.0s` cooldown
      //    `globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__` blocking ALL pitch-UP tags across skills.
      // 2) Suppress `pos:relevel_nadir_camera_up` (`ry=-0.80`) whenever cooldown > 0 OR `cd4 < 0.15` (close wall/
      //    overpass/sky occluding depth!) OR `bev.pitchDeg >= -5.0°` (already level/up!), AND abort mid-burst the
      //    instant live `bev.pitchDeg >= -5.0°` or `cd4 < 0.15` so genuine floor-nadir never overshoots into sky!
      if ((Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0) > 0) {
        globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) - dtProbe);
      }
      const unifiedPitchNowSky = readUnifiedSkyPitchDeg(obs);
      const dtSkyCheck = (obs && obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      const gpuPitchNowSky = (dtSkyCheck && dtSkyCheck.physPitchDeg !== undefined && dtSkyCheck.physPitchDeg !== null && Number.isFinite(Number(dtSkyCheck.physPitchDeg)))
        ? Number(dtSkyCheck.physPitchDeg) : NaN;
      // FSM v232c (#2864 E332 P0 #3 — `90.2s` sky-zenith cure):
      // Trigger fast K6-clean sky-down recovery in `acquire_target` (`1b` scan & `courtyard_exit_sprint`) whenever
      // GPU `dynamicTruth.physPitchDeg >= 10.0` (preserving Gate #53 `approach_flank` sticky lock & Pit Stop 272 alcove maze!).
      const hardSkyZenithNow = Boolean(
        isOnFootOrFakeTealWallObs(obs) &&
        phase === "acquire_target" &&
        Number.isFinite(gpuPitchNowSky) &&
        gpuPitchNowSky >= 10.0
      );
      if (nadirCameraCooldownSec > 0.0 && !hardSkyZenithNow) {
        nadirCameraCooldownSec = Math.max(0.0, nadirCameraCooldownSec - dtProbe);
        nadirFloorStareSec = 0.0;
        skyZenithStareSec = 0.0;
      } else if (
        isOnFootOrFakeTealWallObs(obs) &&
        phase !== "dock_at_door" &&
        (hardSkyZenithNow || (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9))
      ) {
        if (nadirCameraCooldownSec > 0.0) {
          nadirCameraCooldownSec = Math.max(0.0, nadirCameraCooldownSec - dtProbe);
        }
        let maxD9Nadir = 0.0;
        let minD9Nadir = 1.0;
        for (let di = 0; di < 9; di++) {
          const dv = Number(corridor.D[di]);
          if (Number.isFinite(dv)) {
            if (dv > maxD9Nadir) maxD9Nadir = dv;
            if (dv < minD9Nadir) minD9Nadir = dv;
          }
        }
        const maxHoodNadir = Math.max(
          Number(corridor.hood[0]) || 0.0,
          Number(corridor.hood[1]) || 0.0,
          Number(corridor.hood[2]) || 0.0
        );
        if (maxD9Nadir >= 0.42 && maxHoodNadir >= 0.42) {
          nadirUpFailedSkyCount = 0;
        }
        const dtLockCam = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
        const gpuHorizonOkLock = Boolean(dtLockCam && dtLockCam.physCameraHorizonOk === true && !(Number.isFinite(unifiedPitchNowSky) && unifiedPitchNowSky >= 10.0));
        const bevPitchDegN = unifiedPitchNowSky;
        const skyPitchUpNow = Boolean(
          hardSkyZenithNow || (
            !gpuHorizonOkLock && (
              (Number.isFinite(bevPitchDegN) && bevPitchDegN >= 5.0 && (maxD9Nadir < 0.42 || bevPitchDegN >= 10.0)) ||
              (nadirUpFailedSkyCount >= 1 && corridor.rawD4 <= 0.15 && maxHoodNadir <= 0.15)
            )
          )
        );
        if (skyPitchUpNow) {
          nadirFloorStareSec = 0.0;
          skyZenithStareSec += dtProbe;
          const needSkySec = hardSkyZenithNow
            ? 0.25
            : ((Number.isFinite(bevPitchDegN) && bevPitchDegN >= 5.0 && maxD9Nadir < 0.42) ? 0.55 : 0.90);
          if ((skyZenithStareSec + 1e-6) >= needSkySec) {
            skyZenithStareSec = 0.0;
            nadirCameraCooldownSec = hardSkyZenithNow ? 0.8 : 2.5;
            nadirUpFailedSkyCount = 0;
            globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
            let srt = 0.0;
            while (srt < 1.2 - 1e-6 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
              const skyDownAct = {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0.80,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "qte_lockpick",
                tag: "pos:relevel_sky_camera_down",
              };
              if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
                globalThis.__FSM_HFSM__.stamp(skyDownAct, "1b");
              }
              yield skyDownAct;
              const sdt = stepDt(ctx.obs);
              srt += sdt;
              totalElapsed += sdt;
              const cSkyAfter = readCorridor9(ctx.obs);
              const pSkyAfter = readUnifiedSkyPitchDeg(ctx.obs);
              const maxHSky = Math.max(cSkyAfter.hood[0], cSkyAfter.hood[1], cSkyAfter.hood[2]);
              if (srt >= 0.35 - 1e-6 && Number.isFinite(pSkyAfter) && pSkyAfter < 6.0 && (!hardSkyZenithNow || pSkyAfter < 5.0)) {
                if (cSkyAfter.rawD4 >= 0.45 && maxHSky >= 0.45 && pSkyAfter < 3.0) break;
                if (hardSkyZenithNow && pSkyAfter < 5.0) break;
              }
            }
            continue;
          }
        } else {
          skyZenithStareSec = 0.0;
          const skyDownNoUpActive = (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0;
          const closeWallOrSkyCd4Nadir = Number.isFinite(corridor.rawD4) && corridor.rawD4 < 0.15;
          const pitchAlreadyLevelOrUpNadir = Number.isFinite(bevPitchDegN) && bevPitchDegN >= -5.0;
          const suppressNadirPitchUp = gpuHorizonOkLock || skyDownNoUpActive || closeWallOrSkyCd4Nadir || pitchAlreadyLevelOrUpNadir;
          const motNadir = (obs.motion !== undefined && obs.motion !== null && Number.isFinite(Number(obs.motion)))
            ? Number(obs.motion) : 1.0;
          const nosePinnedSolidWall = Boolean(corridor.hood[1] < 0.25 && motNadir < 0.35);
          const nadirCloseFloor = Boolean(maxD9Nadir < 0.42 && !nosePinnedSolidWall);
          const vehNadir = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)))
            ? Number(obs.vehFrac) : 1.0;
          let maxR9Nadir = 1.0;
          if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9) {
            maxR9Nadir = 0.0;
            for (let ri = 0; ri < 9; ri++) {
              const rv = Number(obs.corridorRoad9[ri]) || 0.0;
              if (rv > maxR9Nadir) maxR9Nadir = rv;
            }
          }
          const overheadHeadNadir = Boolean(
            !track.locked &&
            vehNadir < 0.01 &&
            maxR9Nadir < 0.15 &&
            corridor.hood[0] >= 0.58 &&
            corridor.hood[2] >= 0.58 &&
            corridor.hood[1] <= 0.28
          );
          if (!suppressNadirPitchUp && (nadirCloseFloor || overheadHeadNadir)) {
            nadirFloorStareSec += dtProbe;
            if ((nadirFloorStareSec + 1e-6) >= 1.5) {
              nadirFloorStareSec = 0.0;
              nadirCameraCooldownSec = 4.0;
              let nrt = 0.0;
              while (nrt < 1.2 - 1e-6 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
                const cLiveUp = readCorridor9(ctx.obs);
                const bLiveUp = readObsBevLock(ctx.obs);
                const pLiveUp = (bLiveUp && bLiveUp.pitchDeg !== undefined && bLiveUp.pitchDeg !== null && Number.isFinite(Number(bLiveUp.pitchDeg)))
                  ? Number(bLiveUp.pitchDeg)
                  : NaN;
                if (
                  (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
                  (Array.isArray(ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9 && Number.isFinite(cLiveUp.rawD4) && cLiveUp.rawD4 < 0.15) ||
                  (Number.isFinite(pLiveUp) && pLiveUp >= -5.0)
                ) {
                  break;
                }
                yield {
                  lx: 0,
                  ly: 0,
                  rx: 0,
                  ry: -0.80,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "qte_lockpick",
                  tag: "pos:relevel_nadir_camera_up",
                };
                const ndt = stepDt(ctx.obs);
                nrt += ndt;
                totalElapsed += ndt;
              }
              const cAfterUp = readCorridor9(ctx.obs);
              const maxHAfterUp = Math.max(cAfterUp.hood[0], cAfterUp.hood[1], cAfterUp.hood[2]);
              if (cAfterUp.rawD4 <= 0.15 && maxHAfterUp <= 0.15) {
                nadirUpFailedSkyCount++;
                nadirCameraCooldownSec = 1.0;
              } else {
                nadirUpFailedSkyCount = 0;
              }
              continue;
            }
          } else {
            nadirFloorStareSec = 0.0;
          }
        }
      } else {
        nadirFloorStareSec = 0.0;
        skyZenithStareSec = 0.0;
      }

      // Pit Stop 76 (#811 Epoch 76 c01 54s beige-building wall-hug escape):
      // Across BOTH acquire_target & approach_flank, if on-foot wall proximity (`pillarCenterProx >= 0.55 || rawD4 < 0.32 || uC < 0.32`)
      // + low forward flow (`flowMagMean < 0.015`) persists >= 3.0s (not docked at a car door!), pivot 90 deg cleanly
      // toward the open `corridorRoad9` sector (`pos:wall_hug_pivot_escape`, K6-clean) instead of hugging a wall for 54s!
      if (phase !== "dock_at_door" && (!track.locked || track.source !== "stage53_parked_car") && obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean))) {
        const flowHug = Number(obs.flowMagMean);
        const pilHug = Number(obs.pillarCenterProx) || 0.0;
        const nearWallHug = pilHug >= 0.55 || corridor.rawD4 < 0.32 || corridor.hood[1] < 0.32;
        if (flowHug < 0.015 && nearWallHug && closeContactStreakSec < 0.04) {
          wallHugEscapeSec += dtProbe;
          if ((wallHugEscapeSec + 1e-6) >= 3.0) {
            wallHugEscapeSec = 0.0;
            track.locked = false;
            phase = "acquire_target";
            // v176-onfoot-canopy-marina-alcove-cure (#1479 E206 c12 60s 3-sided concrete alcove cure):
            // In an enclosed 3-sided concrete alcove (`rawD4 < 0.32 && max(uh) <= 0.58 && vehFrac < 0.01`),
            // a 90° forward `wall_hug_pivot_escape` (`ly=-0.35`) just walks into the adjacent concrete wall!
            // Upgrade to a clean 2.4s 180° back-out + open-corridor sprint (`pos:alcove_uturn_escape`)!
            const uhMaxHug = Math.max(corridor.hood[0], corridor.hood[1], corridor.hood[2]);
            const hasVfHug = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
            const vfHug = hasVfHug ? Number(obs.vehFrac) : 1.0;
            if ((corridor.rawD4 < 0.34 || alcoveTrapSec >= 1.5) && uhMaxHug <= 0.64 && vfHug < 0.01) {
              alcoveTrapSec = 0.0;
              const aSignH = alcoveTurnSign;
              alcoveTurnSign = -alcoveTurnSign;
              let altH = 0.0;
              while (altH < 2.4 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
                const cAlcH = readCorridor9(ctx.obs);
                const C_geoAlcH = globalThis.__FSM_DRIVING_CORE__;
                const geoAlcH = (C_geoAlcH && typeof C_geoAlcH.readMinimapGeoShield === "function") ? C_geoAlcH.readMinimapGeoShield(ctx.obs) : null;
                let aLxH, aLyH, aRxH;
                let aBtnsH = [];
                if (geoAlcH && (geoAlcH.cliffActive || geoAlcH.waterAhead >= 0.35)) {
                  aLxH = round4(geoAlcH.cliffLx);
                  aLyH = round4(Math.max(0.0, geoAlcH.cliffLy));
                  aRxH = round4(geoAlcH.cliffRx);
                } else if (altH < 1.1 - 1e-6) {
                  aLxH = round4(0.85 * aSignH);
                  aLyH = 0.75;
                  aRxH = round4(0.45 * aSignH);
                } else {
                  let dBestIH = 4, dBestVH = -1;
                  for (let di = 0; di < 9; di++) {
                    if (cAlcH.D[di] > dBestVH) { dBestVH = cAlcH.D[di]; dBestIH = di; }
                  }
                  const xAlcH = CORRIDOR_X[dBestIH];
                  aLxH = round4(clamp(xAlcH * 0.75, -0.80, 0.80));
                  aLyH = cAlcH.rawD4 >= 0.36 ? -0.95 : -0.35;
                  aRxH = round4(clamp(xAlcH * 0.38, -0.42, 0.42));
                  if (cAlcH.rawD4 >= 0.45) aBtnsH = ["cross"];
                }
                yield {
                  lx: aLxH, ly: aLyH, rx: aRxH, ry: 0, r2: 0, l2: 0,
                  buttons: aBtnsH, stage: "on_foot", tag: "pos:alcove_uturn_escape",
                };
                const adtH = stepDt(ctx.obs);
                altH += adtH;
                totalElapsed += adtH;
                if (cAlcH.rawD4 >= 0.55 && Math.max(cAlcH.hood[0], cAlcH.hood[1], cAlcH.hood[2]) >= 0.70 && altH >= 1.5 - 1e-6) break;
              }
              continue;
            }
            let bestOpenIdx = -1;
            let bestOpenSc = 0.12;
            for (let ri = 0; ri < 9; ri++) {
              const rSc = corridor.R[ri] * (0.45 + 0.55 * corridor.D[ri]);
              if (rSc > bestOpenSc) { bestOpenSc = rSc; bestOpenIdx = ri; }
            }
            const hugPivotSign = bestOpenIdx >= 0
              ? (CORRIDOR_X[bestOpenIdx] >= 0 ? 1.0 : -1.0)
              : (corridor.hood[2] >= corridor.hood[0] ? 1.0 : -1.0);
            let hpt = 0.0;
            if (mazeTracker && __MM_LOCK && typeof __MM_LOCK.recordPinEvent === "function") {
              __MM_LOCK.recordPinEvent(mazeTracker);
            }
            while (hpt < 2.0 && totalElapsed < o.timeoutSec) {
              yield {
                lx: round4(clamp(hugPivotSign * 0.82, -0.85, 0.85)),
                ly: -0.35,
                rx: round4(clamp(hugPivotSign * 0.42, -0.45, 0.45)),
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:wall_hug_pivot_escape",
              };
              const hdt = stepDt(ctx.obs);
              hpt += hdt;
              totalElapsed += hdt;
              if (updateMotoTrapInLock(ctx.obs, hdt, true)) {
                return {
                  ok: false,
                  reason: "moto_mount_trap_dismount",
                  motoTrapDismount: true,
                  zeroMmSec: Number((Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0).toFixed(2)),
                  pivots: Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0,
                  finalVehBox: track.lastBox,
                  stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
                };
              }
            }
            continue;
          }
        } else if (flowHug >= 0.025 || !nearWallHug) {
          wallHugEscapeSec = 0.0;
        }
      }

      // FSM v232 (#2827/#2830 E330 P0 #1 — Tick-1 Visible Open-Sight Sedan Interrupt out of `1d` Patio/Maze/Wall-Pin):
      // Whenever Jason is in an open-sight lot/street (`cd4 >= 0.45 && uC >= 0.36`, not glass-pin stationary) and a
      // reachable sellable sedan (`!ownRedSuv && !commercial && !yellowHeavy && !blacklisted`) is visible in `traffic`,
      // immediately abort `patio_enclosure_road_exit` / `garage_wall_pin_uturn` -> `1c -> 2a`!
      function hasOpenSightSellableSedanForInterrupt(curObs, cor) {
        if (!curObs || typeof curObs !== "object") return false;
        if ((Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0) return false;
        if ((Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) || 0) > 0) return false;
        const trI = (curObs.traffic && typeof curObs.traffic === "object") ? curObs.traffic : null;
        if (!trI) return false;
        const d4I = (cor && Array.isArray(cor.D) && cor.D.length >= 9) ? Number(cor.D[4]) : 0.85;
        const uCI = (cor && Array.isArray(cor.hood) && cor.hood.length >= 3) ? Number(cor.hood[1]) : 0.85;
        if (d4I < 0.45 || uCI < 0.36) return false;
        const maxR9I = (cor && Number.isFinite(Number(cor.maxRoad9))) ? Number(cor.maxRoad9) : 0.50;
        const hasRfdI = curObs.rawFrameDiff !== undefined && curObs.rawFrameDiff !== null && Number.isFinite(Number(curObs.rawFrameDiff));
        const motI = Number(curObs.motionEma !== undefined && curObs.motionEma !== null ? curObs.motionEma : curObs.motion) || 0.0;
        if (hasRfdI && Number(curObs.rawFrameDiff) <= 0.30 && motI < 1.0 && maxR9I < 0.05 && (Number(curObs.vehFrac) || 0) < 0.05) {
          return false;
        }
        const C_pcI = globalThis.__FSM_DRIVING_CORE__;
        const pcI = (C_pcI && typeof C_pcI.readPersonalCarMinimap === "function") ? C_pcI.readPersonalCarMinimap(curObs) : null;
        const blArrI = Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__) ? globalThis.__FSM_BLACKLISTED_CARS__ : [];
        const isBlacklistedCand = (rawCxI, rawDistI) => {
          if (isBlockedByPostBailoutLockoutShared(curObs, { dist: Number(rawDistI) })) return true;
          if (blArrI.length === 0) return false;
          const dM = 2.0 + clamp(Number(rawDistI) || 0.5, 0.0, 1.0) * 20.0;
          const bearRad = clamp(Number(rawCxI) || 0.0, -1.0, 1.0) * 0.60;
          const fwdM = dM * Math.cos(bearRad);
          const latM = dM * Math.sin(bearRad);
          for (let bi = 0; bi < blArrI.length; bi++) {
            const b = blArrI[bi];
            const radBi = (b && b.radiusM !== undefined && Number.isFinite(Number(b.radiusM))) ? Number(b.radiusM) : 3.5;
            if (b && Number(b.ttlSec) > 0 && Math.hypot((Number(b.fwdM) || 0) - fwdM, (Number(b.latM) || 0) - latM) <= radBi) {
              return true;
            }
          }
          return false;
        };
        const matchesOwnRed = (rawCxI) => Boolean(
          pcI && pcI.visible && pcI.distNorm < 0.38 && Math.abs(clamp(Number(rawCxI) || 0, -1, 1) - pcI.bearing) < 0.45
        );
        const ptI = trI.parkedCarTarget;
        if (
          ptI && ptI.present === true &&
          ptI.isMovingFast !== true &&
          !isDisallowedSedanTarget(ptI) &&
          !matchesOwnRed(ptI.cx) &&
          !isBlacklistedCand(ptI.cx, ptI.dist)
        ) {
          const ptA = Number(ptI.area) || 0.0;
          const ptD = Number.isFinite(Number(ptI.dist)) ? Number(ptI.dist) : 1.0;
          if ((ptA >= 0.014 && ptD <= 0.75) || (ptA >= 0.006 && ptD <= 0.55)) return true;
        }
        if (Array.isArray(trI.cars)) {
          for (let ci = 0; ci < trI.cars.length; ci++) {
            const cI = trI.cars[ci];
            if (!cI || cI.isMovingFast === true || isDisallowedSedanTarget(cI)) continue;
            if (cI.isSedanCandidate !== true && cI.isParked !== true) continue;
            const cA = Number(cI.area) || 0.0;
            const cD = Number.isFinite(Number(cI.dist)) ? Number(cI.dist) : 1.0;
            if (cA < 0.015 || cD > 0.75) continue;
            if (matchesOwnRed(cI.cx) || isBlacklistedCand(cI.cx, cI.dist)) continue;
            return true;
          }
        }
        return false;
      }

      // FSM v232r (E352 c03 105s Raised Loading-Dock Handrail Alcove Loop Breaker):
      // Track persistent zero-progress / dense-enclosure (`staticCells >= 550 || bfc < 2.0`, off-road `roadFrac < 0.08`,
      // `vehFrac < 0.06`, `physSpeedMps < 0.50 || bfc < 2.0`) looping ACROSS escape sub-modes (`mouse_maze`, `patio`,
      // `courtyard_exit_sprint`, `wall_hug_pivot_escape`, `lock_sidestep_obstacle`). Strictly reset when leaving
      // `on_foot` or reaching real street asphalt (`roadFrac >= 0.22`). After `>= 12.0s` (with 8.0s cooldown),
      // execute a committed `0.65s` back-step + `2.15s` `150–180°` pivot toward the deepest open BEV sector +
      // `2.80s` brisk walkout (`pos:alcove_uturn_escape`, strictly K6-clean `stage: "on_foot"`, water-cliff guarded)!
      {
        const bevDock = readObsBevLock(obs);
        const dtDockObj = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
        const physSpdDock = (dtDockObj && dtDockObj.physSpeedMps !== undefined && dtDockObj.physSpeedMps !== null && Number.isFinite(Number(dtDockObj.physSpeedMps)))
          ? Math.max(0.0, Number(dtDockObj.physSpeedMps))
          : ((obs.physSpeedMps !== undefined && obs.physSpeedMps !== null && Number.isFinite(Number(obs.physSpeedMps))) ? Math.max(0.0, Number(obs.physSpeedMps)) : null);
        const wantedDock = Boolean(obs.isWanted === true || Number(obs.wantedLevel) > 0 || (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_wanted") >= 0));
        if (!isOnFootOrFakeTealWallObs(obs) || wantedDock || obs.s1 === "in_combat" || obs.s1 === "in_water") {
          globalThis.__FSM_DOCK_ALCOVE_LOOP__ = null;
        } else if (bevDock && phase !== "dock_at_door" && Number(obs.qteCls) !== 1 && closeContactStreakSec < 0.04) {
          if (!globalThis.__FSM_DOCK_ALCOVE_LOOP__ || typeof globalThis.__FSM_DOCK_ALCOVE_LOOP__ !== "object") {
            globalThis.__FSM_DOCK_ALCOVE_LOOP__ = { trapSec: 0.0, cooldownSec: 0.0, lastDir: 1.0, breakoutCount: 0 };
          }
          const dSt = globalThis.__FSM_DOCK_ALCOVE_LOOP__;
          if (dSt.cooldownSec > 0.0) dSt.cooldownSec = Math.max(0.0, dSt.cooldownSec - dtProbe);
          const rfDock = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac))) ? Number(obs.roadFrac) : 1.0;
          const vfDock = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
          const stCellsDock = Math.max(0, Number(bevDock.staticCells) || 0);
          const bfcDock = Number.isFinite(Number(bevDock.bestFwdClearM)) ? Number(bevDock.bestFwdClearM) : 9.0;
          const arcsDock = Array.isArray(bevDock.fwdArcClearM) && bevDock.fwdArcClearM.length >= 7 ? bevDock.fwdArcClearM : null;
          const maxArcDock = arcsDock ? Math.max(...arcsDock.map((v) => Number(v) || 0.0)) : bfcDock;
          const effBfcDock = Math.min(bfcDock, maxArcDock);
          const denseDockTrapTick = Boolean(
            rfDock < 0.08 &&
            vfDock < 0.06 &&
            (stCellsDock >= 550 || effBfcDock < 2.0) &&
            ((physSpdDock !== null && physSpdDock < 0.50) || effBfcDock < 2.0)
          );
          if (rfDock >= 0.22 && (physSpdDock === null || physSpdDock >= 1.40)) {
            dSt.trapSec = 0.0;
          } else if (denseDockTrapTick) {
            dSt.trapSec += dtProbe;
          } else if (physSpdDock !== null && physSpdDock >= 1.80 && effBfcDock >= 5.0 && stCellsDock < 450) {
            dSt.trapSec = Math.max(0.0, dSt.trapSec - dtProbe * 1.5);
          }
          if ((dSt.trapSec + 1e-6) >= 12.0 && dSt.cooldownSec <= 0.0 && !hasOpenSightSellableSedanForInterrupt(obs, corridor)) {
            dSt.trapSec = 0.0;
            dSt.cooldownSec = 8.0;
            dSt.breakoutCount++;
            // Pick deepest open BEV wing if clear (>= 1.5m margin), otherwise alternate direction cleanly!
            const lDockM = Number.isFinite(Number(bevDock.leftClearM)) ? Number(bevDock.leftClearM) : (arcsDock ? Math.max(Number(arcsDock[0]) || 0, Number(arcsDock[1]) || 0) : 0);
            const rDockM = Number.isFinite(Number(bevDock.rightClearM)) ? Number(bevDock.rightClearM) : (arcsDock ? Math.max(Number(arcsDock[5]) || 0, Number(arcsDock[6]) || 0) : 0);
            let dSign = (Math.abs(rDockM - lDockM) >= 1.5) ? (rDockM > lDockM ? 1.0 : -1.0) : (-dSt.lastDir);
            dSt.lastDir = dSign;
            // Clear stale patio/courtyard ping-pong timers so breakout walks straight out!
            globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0.0;
            globalThis.__PATIO_LOW_FLOW_SEC__ = 0.0;
            courtyardNoRoadSec = 0.0;
            track.locked = false;
            track.dipStreak = 0;
            phase = "acquire_target";
            const C_geoDk = globalThis.__FSM_DRIVING_CORE__;
            let dkT = 0.0;
            while (dkT < 5.60 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              const curDkObs = ctx.obs;
              if (curDkObs.isWanted === true || Number(curDkObs.wantedLevel) > 0 || curDkObs.s1 === "in_combat" || curDkObs.s1 === "in_water") break;
              const geoDk = (C_geoDk && typeof C_geoDk.readMinimapGeoShield === "function") ? C_geoDk.readMinimapGeoShield(curDkObs) : null;
              const bevDkNow = readObsBevLock(curDkObs);
              const arcsDkNow = bevDkNow && Array.isArray(bevDkNow.fwdArcClearM) && bevDkNow.fwdArcClearM.length >= 7 ? bevDkNow.fwdArcClearM : null;
              let dkLx, dkLy, dkRx;
              let dkBtns = [];
              if (geoDk && (geoDk.cliffActive || geoDk.waterAhead >= 0.30)) {
                dkLx = round4(geoDk.cliffLx);
                dkLy = round4(Math.max(0.0, geoDk.cliffLy));
                dkRx = round4(geoDk.cliffRx);
              } else if (dkT < 0.65 - 1e-6) {
                // Phase 1 (0.65s): step cleanly BACK & SIDEWAYS off handrail/corner!
                dkLx = round4(0.65 * dSign);
                dkLy = 0.75;
                dkRx = round4(0.44 * dSign);
              } else if (dkT < 2.80 - 1e-6) {
                // Phase 2 (2.15s): committed 150–180° single-direction pivot away from alcove!
                dkLx = round4(0.65 * dSign);
                dkLy = 0.0;
                dkRx = round4(0.44 * dSign);
              } else {
                // Phase 3 (2.80s): brisk walkout steered toward deepest open BEV sector!
                let bestDkIdx = 3, bestDkClr = -1.0;
                if (arcsDkNow) {
                  for (let ai = 0; ai < 7; ai++) {
                    const av = Number(arcsDkNow[ai]) || 0.0;
                    if (av > bestDkClr) { bestDkClr = av; bestDkIdx = ai; }
                  }
                }
                const dkSteer = arcsDkNow ? clamp((bestDkIdx - 3) / 3.0, -1.0, 1.0) : 0.0;
                const centerDkClr = arcsDkNow ? (Number(arcsDkNow[3]) || 0.0) : 4.0;
                if (arcsDkNow && bestDkClr < 1.5) {
                  dkLx = round4(0.65 * dSign);
                  dkLy = 0.0;
                  dkRx = round4(0.44 * dSign);
                } else {
                  dkLx = round4(clamp(dkSteer * 0.65, -0.75, 0.75));
                  dkLy = -0.95;
                  dkRx = round4(clamp(dkSteer * 0.38, -0.42, 0.42));
                  if (centerDkClr >= 2.5 && ((dkT % 0.40) < 0.16)) dkBtns = ["cross"];
                }
              }
              yield {
                lx: dkLx, ly: dkLy, rx: dkRx, ry: 0, r2: 0, l2: 0,
                buttons: dkBtns, stage: "on_foot", tag: "pos:alcove_uturn_escape",
              };
              const dkDt = stepDt(ctx.obs);
              dkT += dkDt;
              totalElapsed += dkDt;
              const curDkRf = (ctx.obs && Number.isFinite(Number(ctx.obs.roadFrac))) ? Number(ctx.obs.roadFrac) : 0.0;
              if (dkT >= 3.40 && curDkRf >= 0.22) break;
            }
            continue;
          }
        }
      }

      // FSM v223 (#2157 Vic 17:30 CST — "Mouse-in-a-Maze" On-Foot Escape `mouse_maze_escape`):
      // Escalates repeated pin bounces (`>=2` in `15s`), sky-stare/nadir wall-corner traps (`>=1.8s`), or
      // low-displacement corner traps (`<3.5m` in `12s`) into Right-Hand Wall-Follower + Tremaux Breadcrumb Grid!
      // Gated on live BEV telemetry (`readObsBevLock(obs) !== null`) & non-docking so legacy non-BEV tests stay bit-exact.
      if (mazeTracker && __MM_LOCK && typeof __MM_LOCK.updateTrapTracker === "function") {
        const bevMaze = readObsBevLock(obs);
        const trMaze = (obs && obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
        const pkMaze = (trMaze && trMaze.parkedCarTarget && trMaze.parkedCarTarget.present === true) ? trMaze.parkedCarTarget : null;
        const touchingStealableSedanMaze = Boolean(
          pkMaze &&
          pkMaze.isSedanCandidate === true &&
          pkMaze.isOversizedCommercial !== true &&
          pkMaze.isOwnRedSuvRisk !== true &&
          pkMaze.isMovingFast !== true &&
          (Number(pkMaze.area) || 0) >= 0.16 &&
          Number.isFinite(Number(pkMaze.dist)) && Number(pkMaze.dist) <= 0.12 &&
          trMaze.egoCarVisible === true &&
          (Number(trMaze.egoCarCoverage) || 0) >= 0.45 &&
          (Number(obs.vehFrac) || 0) >= 0.18
        );
        if (bevMaze && phase !== "dock_at_door" && Number(obs.qteCls) !== 1 && closeContactStreakSec < 0.04 && !touchingStealableSedanMaze) {
          const mzCheck = __MM_LOCK.updateTrapTracker(mazeTracker, obs, dtProbe, { ly: -0.5, rx: 0.0 });
          if (mzCheck && mzCheck.trigger && typeof ctx.call === "function") {
            track.locked = false;
            track.dipStreak = 0;
            phase = "acquire_target";
            // FSM v224 (#2169 E286 c07): Give `mouse_maze_escape` an INDEPENDENT 24.0s budget so it is NEVER
            // starved to 2.8-4.0s by `o.timeoutSec - totalElapsed` when lock_and_approach has already run 12-18s!
            const mzBudget = 24.0;
            const mzRes = yield* ctx.call("mouse_maze_escape", { maxDurationSec: mzBudget });
            if (mzRes && Number.isFinite(Number(mzRes.elapsed))) {
              totalElapsed += Number(mzRes.elapsed);
            }
            if (typeof __MM_LOCK.resetTrapTracker === "function") {
              __MM_LOCK.resetTrapTracker(mazeTracker);
            }
            mazeTracker.cooldownSec = 4.0;
            // FSM v233h P0 #2 (#3277 E372 c08->c09): Propagate motorcycle mount-trap dismount cleanly to mission layer!
            if (mzRes && mzRes.motoTrapDismount === true) {
              return {
                ok: false,
                reason: "moto_mount_trap_dismount",
                motoTrapDismount: true,
                zeroMmSec: mzRes.zeroMmSec,
                pivots: mzRes.pivots,
                stats: {
                  elapsedSec: Number(totalElapsed.toFixed(2)),
                  acquireSec: Number(acquireSec.toFixed(2)),
                  approachSec: Number(approachSec.toFixed(2)),
                  dockSec: Number(dockSec.toFixed(2)),
                  sidestepTicks: sidestepTicks,
                },
              };
            }
            // FSM v232i (#2951 P0 #1A) + FSM v233g (E370 c06 -> c07): Propagate tree-canopy/palm-occluded vehicle recovery!
            if (mzRes && (mzRes.suspectedInVehicle === true || mzRes.foliageVehicleRecovered === true || mzRes.palmOccludedSeated === true)) {
              return {
                ok: false,
                reason: String(mzRes.reason || "foliage_occluded_vehicle_recovered"),
                suspectedInVehicle: true,
                suspectedEngineOffSeated: Boolean(mzRes.suspectedEngineOffSeated === true),
                palmOccludedSeated: Boolean(mzRes.palmOccludedSeated === true),
                foliageVehicleRecovered: Boolean(mzRes.foliageVehicleRecovered === true),
                stats: {
                  elapsedSec: Number(totalElapsed.toFixed(2)),
                  acquireSec: Number(acquireSec.toFixed(2)),
                  approachSec: Number(approachSec.toFixed(2)),
                  dockSec: Number(dockSec.toFixed(2)),
                  sidestepTicks: sidestepTicks,
                },
              };
            }
            continue;
          }
        } else if (!isOnFootOrFakeTealWallObs(obs) && typeof __MM_LOCK.resetTrapTracker === "function") {
          __MM_LOCK.resetTrapTracker(mazeTracker);
        }
      }

      // v187 (#1583 E217 c14 rear trunk `撬開`/`關閉` -> 1.2s side-door flank; c12/c15 detached semi-trailer skip):
      if (obs.s1 === "on_foot" && hasTrunkPryOrCloseOcrLock(obs) && trunkFlankLockAttempts < 2) {
        trunkFlankLockAttempts++;
        const flSign = (trunkFlankLockAttempts % 2 === 1) ? -1.0 : 1.0;
        track.locked = false;
        closeContactStreakSec = 0.0;
        phase = "acquire_target";
        let flT = 0.0;
        while (flT < 1.2 && ctx.obs && ctx.obs.s1 === "on_foot") {
          if (Number(ctx.obs.qteCls) === 1 && !hasTrunkPryOrCloseOcrLock(ctx.obs)) break;
          const C_fl = globalThis.__FSM_DRIVING_CORE__;
          const geoFl = (C_fl && typeof C_fl.readMinimapGeoShield === "function") ? C_fl.readMinimapGeoShield(ctx.obs) : null;
          let fLx = flT < 0.5 ? round4(flSign * 0.85) : round4(-flSign * 0.35);
          let fLy = flT < 0.5 ? -0.35 : -0.80;
          let fRx = flT < 0.5 ? round4(-flSign * 0.30) : round4(-flSign * 0.35);
          if (geoFl && (geoFl.cliffActive || geoFl.waterAhead >= 0.25)) {
            fLx = round4(geoFl.cliffLx);
            fLy = round4(Math.max(0.0, geoFl.cliffLy));
            fRx = round4(geoFl.cliffRx);
          }
          yield { lx: fLx, ly: fLy, rx: fRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:trunk_to_driver_door_flank" };
          const fldt = stepDt(ctx.obs);
          flT += fldt;
          totalElapsed += fldt;
        }
        continue;
      }
      // FSM v230x (#2745 P0 #2a — E325 c04 `29.7s` frozen on semi-truck cab step with active `(R)` door-lockpick ring `qteCls=1`!):
      // When `s1==="on_foot" && qteCls===1 && mm < 0.35 && (wallPinZeroMotion || flow < 0.004)` persists `>= 2.0s`
      // without real movement, immediately blacklist the vehicle for 15s, tap K6-clean `circle` (0.15s, dismiss_phone)
      // to cancel any stuck lockpick UI, and pull back `ly=+1.00` (`pos:door_lockpick_dismount`, 0.85s) to dismount cleanly in <=2.5s!
      if (obs.s1 === "on_foot") {
        const bevLpPin = (obs.bev && typeof obs.bev === "object")
          ? obs.bev
          : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
        const hasMmLpPin = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmLpPin = hasMmLpPin ? Number(obs.minimapDiff) : 99.0;
        const hasFlowLpPin = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowLpPin = hasFlowLpPin ? Number(obs.flowMagMean) : 99.0;
        const wallPinLpNow = Boolean(bevLpPin && bevLpPin.wallPinZeroMotion === true);
        const stuckDoorLpNow = Boolean(
          Number(obs.qteCls) === 1 &&
          hasMmLpPin && mmLpPin < 0.35 &&
          (wallPinLpNow || (hasFlowLpPin && flowLpPin < 0.004)) &&
          (!hasFlowLpPin || flowLpPin < 0.005)
        );
        if ((hasMmLpPin && mmLpPin >= 1.2) || (hasFlowLpPin && flowLpPin >= 0.012) || Number(obs.qteCls) !== 1) {
          stuckDoorLockpickPinSec = 0.0;
        } else if (stuckDoorLpNow) {
          stuckDoorLockpickPinSec += dtProbe;
          if ((stuckDoorLockpickPinSec + 1e-6) >= 2.0) {
            stuckDoorLockpickPinSec = 0.0;
            // Blacklist current vehicle position for 15s so we don't climb right back onto the exact same semi-truck!
            const curTgtLp = (
              globalThis.__FSM_BEV_TARGET__ &&
              typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
              globalThis.__FSM_BEV_TARGET__.active === true &&
              globalThis.__FSM_BEV_TARGET__.kind === "car"
            ) ? globalThis.__FSM_BEV_TARGET__ : null;
            const blFwdLp = (curTgtLp && Number.isFinite(Number(curTgtLp.fwdM))) ? Number(curTgtLp.fwdM) : 2.0;
            const blLatLp = (curTgtLp && Number.isFinite(Number(curTgtLp.latM))) ? Number(curTgtLp.latM) : 0.0;
            if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
            const blArrLp = globalThis.__FSM_BLACKLISTED_CARS__;
            let updBlLp = false;
            for (let bi = 0; bi < blArrLp.length; bi++) {
              if (blArrLp[bi] && Math.hypot(blArrLp[bi].fwdM - blFwdLp, blArrLp[bi].latM - blLatLp) <= 3.5) {
                blArrLp[bi].fwdM = blFwdLp;
                blArrLp[bi].latM = blLatLp;
                blArrLp[bi].ttlSec = 30.0;
                updBlLp = true;
                break;
              }
            }
            if (!updBlLp) {
              blArrLp.push({ fwdM: blFwdLp, latM: blLatLp, ttlSec: 30.0 });
              if (blArrLp.length > 8) blArrLp.shift();
            }
            if (Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) {
              const remLp = globalThis.__FSM_REMEMBERED_CARS__;
              for (let ri = remLp.length - 1; ri >= 0; ri--) {
                if (remLp[ri] && Math.hypot(remLp[ri].fwdM - blFwdLp, remLp[ri].latM - blLatLp) <= 5.0) {
                  remLp.splice(ri, 1);
                }
              }
            }
            globalThis.__FSM_BEV_TARGET__ = null;
            track.locked = false;
            track.dipStreak = 0;
            closeContactStreakSec = 0.0;
            phase = "acquire_target";
            let cT = 0.0;
            while (cT < 0.15 && ctx.obs && ctx.obs.s1 === "on_foot" && !ctx.obs.isWanted && !(Number(ctx.obs.wantedLevel) > 0)) {
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:door_lockpick_dismount_cancel" };
              const cdt = stepDt(ctx.obs);
              cT += cdt;
              totalElapsed += cdt;
            }
            const disSign = (obs.traffic && Array.isArray(obs.traffic.cars) && obs.traffic.cars[0] && Number(obs.traffic.cars[0].cx) >= 0) ? -1.0 : 1.0;
            let dT = 0.0;
            while (dT < 0.85 && ctx.obs && ctx.obs.s1 === "on_foot" && !ctx.obs.isWanted && !(Number(ctx.obs.wantedLevel) > 0)) {
              yield {
                lx: round4(disSign * 0.35),
                ly: 1.0,
                rx: round4(disSign * 0.40),
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:door_lockpick_dismount",
              };
              const ddt = stepDt(ctx.obs);
              dT += ddt;
              totalElapsed += ddt;
            }
            require1bScanTicks = Math.max(require1bScanTicks, 3);
            require1bScanSec = Math.max(require1bScanSec, 0.15);
            continue;
          }
        }
      } else {
        stuckDoorLockpickPinSec = 0.0;
      }

      if (trailerSkipBurstWindowSec > 0.0) {
        trailerSkipBurstWindowSec = Math.max(0.0, trailerSkipBurstWindowSec - dtProbe);
        if (trailerSkipBurstWindowSec <= 0.0) trailerSkipBurstCount = 0;
      }
      if (obs.s1 === "on_foot") {
        const trTrap = inspectCloseOversizedTrailerTrap(obs);
        if (trTrap.trapped && trailerSkipLeftSec <= 0.0) {
          trailerSkipBurstCount += 1;
          trailerSkipBurstWindowSec = 25.0;
          // FSM v235c (E414 c07-c09 & E415 c03 industrial truck/rail yard escape!):
          // 1st semi-trailer hit = 2.0s side-skip; >=2 hits within 25s = committed 4.8s breakout sprint
          // keeping a consistent exit direction so Jason leaves the freight yard onto a real city road!
          if (trailerSkipBurstCount >= 2) {
            trailerSkipLeftSec = 4.8;
          } else {
            trailerSkipLeftSec = 2.0;
            trailerSkipSign = trTrap.awaySign;
          }
        }
        if (trailerSkipLeftSec > 0.0) {
          const trNowOv = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
          const foundRealSedanOv = Boolean(
            (!trTrap.trapped && Number(obs.qteCls) === 1) ||
            (trNowOv && Array.isArray(trNowOv.cars) && trNowOv.cars.some((cS) => cS && !isTopEdgeSemiTrailerShapeLock(cS, obs) && cS.isSedanCandidate === true && cS.isOversizedCommercial !== true && (Number(cS.area) || 0) >= 0.025))
          );
          if (foundRealSedanOv) {
            trailerSkipLeftSec = 0.0;
          } else {
            track.locked = false;
            track.dipStreak = 0;
            closeContactStreakSec = 0.0;
            phase = "acquire_target";
            const C_ts = globalThis.__FSM_DRIVING_CORE__;
            const geoTs = (C_ts && typeof C_ts.readMinimapGeoShield === "function") ? C_ts.readMinimapGeoShield(obs) : null;
            let tsLx = round4(trailerSkipSign * 0.72);
            let tsLy = -0.85;
            let tsRx = round4(trailerSkipSign * 0.36);
            let tsBtns = ["cross"];
            if (geoTs && (geoTs.cliffActive || geoTs.waterAhead >= 0.25)) {
              tsLx = round4(geoTs.cliffLx);
              tsLy = round4(Math.max(0.0, geoTs.cliffLy));
              tsRx = round4(geoTs.cliffRx);
              tsBtns = [];
            }
            yield { lx: tsLx, ly: tsLy, rx: tsRx, ry: 0, r2: 0, l2: 0, buttons: tsBtns, stage: "on_foot", tag: "pos:commercial_trailer_skip" };
            const tsdt = stepDt(ctx.obs);
            trailerSkipLeftSec = Math.max(0.0, trailerSkipLeftSec - tsdt);
            totalElapsed += tsdt;
            continue;
          }
        }
      } else {
        trailerSkipLeftSec = 0.0;
      }

      // v189-siren-immune-glass-wall-pin-cure (#1612/#1613 E220 c16..c19):
      // Unified siren-immune zero-flow glass/wall pin breakout across acquire_target AND approach_flank.
      // Ignores 1★/2★ siren-spoofed `minimapDiff`/`motion` and survives fake teal-wall `s1="in_water"` (waterAhead=0)!
      if (glassReflectionVetoSec > 0.0) {
        glassReflectionVetoSec = Math.max(0.0, glassReflectionVetoSec - dtProbe);
      }
      // v191-red-sports-sell-park-exit-and-getaway-settle (#1631/#1632 E222 c16/c17/c18 Bayfront Park Bleachers Exit!):
      // Inside Bayfront Park / concrete amphitheater bleachers, blue seats spoof `vehFrac`/`s1="in_water"` and grey
      // walkways spoof `corridorRoad9`, while `minimapGeo.roadAhead <= 0.02` (with `landConf >= 0.40`) stays `0` for
      // `97.3%` of 3 minutes (`max=3.7s` across all 35 non-park E221+E222 clips vs `13.4s/28.9s/31.1s` on c16/c17/c18!).
      // After `>= 12.0s` persistent zero-road park isolation, drop phantom bleacher locks and run a `10.0s` K6-clean
      // road-radar sweep + inland road-edge breakout sprint (`pos:park_road_exit_sprint`), locking onto `roadAhead >= 0.12`!
      if (isOnFootOrFakeTealWallObs(obs) && !sirenFlashPierVetoNow && !marinaPierActive && !(Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) > 0)) {
        const pkConf = mgPier ? (Number(mgPier.landConf) || 0.0) : 0.0;
        const pkRoad = mgPier ? (Number(mgPier.roadAhead) || 0.0) : 0.0;
        const pkWA = mgPier ? (Number(mgPier.waterAhead) || 0.0) : 0.0;
        const pkWL = mgPier ? (Number(mgPier.waterLeft) || 0.0) : 0.0;
        const pkWR = mgPier ? (Number(mgPier.waterRight) || 0.0) : 0.0;
        const pkLB = (mgPier && Number.isFinite(Number(mgPier.landBearing))) ? clamp(Number(mgPier.landBearing), -1.0, 1.0) : 0.0;
        const pkVf = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
        const pkQte = Number(obs.qteCls) || 0;
        let pkNoRoad = Number(globalThis.__PARK_NO_ROAD_SEC__) || 0.0;
        let pkRealVeh = Number(globalThis.__PARK_REAL_VEH_SEC__) || 0.0;
        let pkRealRoad = Number(globalThis.__PARK_REAL_ROAD_SEC__) || 0.0;
        let pkEscLeft = Number(globalThis.__PARK_ROAD_EXIT_LEFT_SEC__) || 0.0;

        if (pkQte === 1 && pkVf >= 0.06) {
          pkNoRoad = 0.0; pkRealVeh = 0.0; pkRealRoad = 0.0; pkEscLeft = 0.0;
        } else {
          if (pkVf >= 0.14) pkRealVeh += dtProbe;
          else pkRealVeh = Math.max(0.0, pkRealVeh - dtProbe * 2.0);
          if (pkConf >= 0.35 && pkRoad >= 0.20) pkRealRoad += dtProbe;
          else pkRealRoad = Math.max(0.0, pkRealRoad - dtProbe * 2.0);
          if (pkEscLeft <= 0.0) {
            if (pkRealVeh >= 1.2 || pkRealRoad >= 1.5) {
              pkNoRoad = 0.0;
            } else if ((pkConf >= 0.35 && pkRoad >= 0.12) || pkVf >= 0.10) {
              pkNoRoad = Math.max(0.0, pkNoRoad - dtProbe * 2.0);
            } else if (pkConf >= 0.40 && pkRoad <= 0.02 && pkWA < 0.25 && pkVf < 0.06) {
              pkNoRoad += dtProbe;
            }
          }
        }
        if (pkEscLeft <= 0.0 && (pkNoRoad + 1e-6) >= 12.0) {
          pkEscLeft = 10.0;
          pkNoRoad = 0.0;
          const prevPkSign = Number(globalThis.__PARK_ROAD_EXIT_SIGN__) || -1.0;
          let initPkSign = -prevPkSign;
          if (pkConf >= 0.30 && Math.abs(pkWL - pkWR) >= 0.10) {
            initPkSign = pkWL > pkWR ? 1.0 : -1.0;
          } else if (pkConf >= 0.30 && Math.abs(pkLB) >= 0.15) {
            initPkSign = pkLB >= 0 ? 1.0 : -1.0;
          }
          globalThis.__PARK_ROAD_EXIT_SIGN__ = initPkSign;
          globalThis.__PARK_ROAD_EXIT_PHASE__ = "sweep";
          globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = 0.0;
          globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0.0;
          globalThis.__PARK_ROAD_EXIT_ROAD_LOCK_SEC__ = 0.0;
        }
        globalThis.__PARK_NO_ROAD_SEC__ = pkNoRoad;
        globalThis.__PARK_REAL_VEH_SEC__ = pkRealVeh;
        globalThis.__PARK_REAL_ROAD_SEC__ = pkRealRoad;

        if (pkEscLeft > 0.0) {
          let pkRoadLock = Number(globalThis.__PARK_ROAD_EXIT_ROAD_LOCK_SEC__) || 0.0;
          if (pkConf >= 0.35 && pkRoad >= 0.28 && pkWA < 0.20) {
            pkRoadLock += dtProbe;
          } else {
            pkRoadLock = Math.max(0.0, pkRoadLock - dtProbe * 2.0);
          }
          globalThis.__PARK_ROAD_EXIT_ROAD_LOCK_SEC__ = pkRoadLock;
          const pkExitReachedStreet = Boolean(
            (pkQte === 1 && pkVf >= 0.06) ||
            (pkVf >= 0.18 && pkConf >= 0.30 && pkRoad >= 0.12) ||
            pkRoadLock >= 1.0
          );
          if (pkExitReachedStreet) {
            globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0.0;
            globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = 0.0;
            globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0.0;
            globalThis.__PARK_ROAD_EXIT_ROAD_LOCK_SEC__ = 0.0;
          } else {
            track.locked = false;
            track.dipStreak = 0;
            closeContactStreakSec = 0.0;
            phase = "acquire_target";
            const pkSign = (Number(globalThis.__PARK_ROAD_EXIT_SIGN__) || 1.0) >= 0 ? 1.0 : -1.0;
            let pkPhase = String(globalThis.__PARK_ROAD_EXIT_PHASE__ || "sweep");
            let pkSweepSec = Number(globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__) || 0.0;
            let pkStallSec = Number(globalThis.__PARK_ROAD_EXIT_STALL_SEC__) || 0.0;
            const C_geoPk = globalThis.__FSM_DRIVING_CORE__;
            const geoPk = (C_geoPk && typeof C_geoPk.readMinimapGeoShield === "function") ? C_geoPk.readMinimapGeoShield(obs) : null;

            let pkLx = 0.0;
            let pkLy = -0.95;
            let pkRx = 0.0;
            let pkBtns = [];
            if (geoPk && (geoPk.cliffActive || geoPk.waterAhead >= 0.25)) {
              pkLx = round4(clamp(geoPk.safeSign * 0.80, -0.85, 0.85));
              pkLy = geoPk.waterAhead >= 0.45 ? 0.50 : 0.0;
              pkRx = round4(clamp(geoPk.safeSign * 0.42, -0.44, 0.44));
              pkBtns = [];
              pkStallSec = 0.0;
            } else if (pkPhase === "sweep") {
              // Phase 1: Use minimapGeo.roadAhead as a directional road radar (stop rotating IMMEDIATELY on roadAhead >= 0.12!)
              if (pkConf >= 0.30 && pkRoad >= 0.12 && pkWA < 0.20) {
                pkPhase = "sprint";
                pkLx = 0.0;
                pkLy = -0.95;
                pkRx = 0.0;
                pkBtns = ["cross"];
              } else {
                pkLx = round4(pkSign * 0.55);
                pkLy = 0.0;
                pkRx = round4(pkSign * 0.44);
                pkBtns = [];
                pkSweepSec += dtProbe;
                if ((pkSweepSec + 1e-6) >= 3.6) {
                  pkPhase = "sprint";
                }
              }
              pkEscLeft = Math.max(0.0, pkEscLeft - dtProbe * 0.5);
            } else {
              // Phase 2: Sustained breakout sprint toward detected road edge / inland deepest corridor!
              const uCPk = Number(corridor.hood[1]) || 0.85;
              const hasFlPk = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
              const flPk = hasFlPk ? Number(obs.flowMagMean) : 99.0;
              if (uCPk < 0.28 || (hasFlPk && flPk < 0.015)) {
                pkStallSec += dtProbe;
              } else {
                pkStallSec = Math.max(0.0, pkStallSec - dtProbe * 2.0);
              }
              if (uCPk < 0.28 || pkStallSec >= 0.9) {
                const leftDPk = ((Number(corridor.D[0]) || 0.5) + (Number(corridor.D[1]) || 0.5) + (Number(corridor.D[2]) || 0.5)) / 3.0;
                const rightDPk = ((Number(corridor.D[6]) || 0.5) + (Number(corridor.D[7]) || 0.5) + (Number(corridor.D[8]) || 0.5)) / 3.0;
                let avoidPkSign = rightDPk >= leftDPk ? 1.0 : -1.0;
                if (pkWL >= 0.20 && pkWR < 0.10) avoidPkSign = 1.0;
                else if (pkWR >= 0.20 && pkWL < 0.10) avoidPkSign = -1.0;
                pkLx = round4(avoidPkSign * 0.82);
                pkLy = -0.35;
                pkRx = round4(avoidPkSign * 0.42);
                pkBtns = [];
              } else {
                let bestPkIdx = 4;
                let bestPkSc = -1.0;
                for (let di = 0; di < 9; di++) {
                  const dVal = Number(corridor.D[di]) || 0.5;
                  const rVal = Number(corridor.R[di]) || 0.0;
                  const bearBias = (pkConf >= 0.30 && (pkWL + pkWR) >= 0.08)
                    ? (0.35 * Math.max(0.0, 1.0 - Math.abs(CORRIDOR_X[di] - pkLB)))
                    : 0.0;
                  const sc = dVal + 0.45 * rVal + bearBias;
                  if (sc > bestPkSc) { bestPkSc = sc; bestPkIdx = di; }
                }
                const xPk = CORRIDOR_X[bestPkIdx];
                pkLx = round4(clamp(xPk * 0.72, -0.78, 0.78));
                pkLy = -0.95;
                pkRx = round4(clamp(xPk * 0.35, -0.40, 0.40));
                pkBtns = ((pkEscLeft % 0.36) < 0.18) ? ["cross"] : [];
              }
              pkEscLeft = Math.max(0.0, pkEscLeft - dtProbe);
            }
            globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = pkEscLeft;
            globalThis.__PARK_ROAD_EXIT_PHASE__ = pkPhase;
            globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = pkSweepSec;
            globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = pkStallSec;
            yield {
              lx: pkLx,
              ly: pkLy,
              rx: pkRx,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: pkBtns,
              stage: "on_foot",
              tag: "pos:park_road_exit_sprint",
            };
            const pkDt = stepDt(ctx.obs);
            totalElapsed += pkDt;
            continue;
          }
        } else {
          globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0.0;
        }
      }
      // v196 P0 (E227 c13@420..506 `lock_vault_railing_cross` over Bayside concrete quay seawall!):
      // NEVER vault forward (`cross, ly=-0.95`) when `obs.minimapGeo` proves water straight ahead or beside
      // (`landConf >= 0.25 && (waterAhead >= 0.25 || waterLeft >= 0.45 || waterRight >= 0.45)`), while staying
      // immune to 1★ solid-blue siren flash saturation (`wA,wL,wR >= 0.85 && waterFrac < 0.08`)!
      function isMinimapWaterfrontVaultCliff(oVf) {
        if (!oVf || typeof oVf !== "object") return false;
        const mgVf = (oVf.minimapGeo && typeof oVf.minimapGeo === "object") ? oVf.minimapGeo : null;
        if (!mgVf) return false;
        const lcVf = Number(mgVf.landConf) || 0.0;
        if (lcVf < 0.25) return false;
        const wAVf = Number(mgVf.waterAhead) || 0.0;
        const wLVf = Number(mgVf.waterLeft) || 0.0;
        const wRVf = Number(mgVf.waterRight) || 0.0;
        const sirenAll3Vf = wAVf >= 0.85 && wLVf >= 0.85 && wRVf >= 0.85 && (Number(oVf.waterFrac) || 0) < 0.08;
        if (sirenAll3Vf) return false;
        return Boolean(wAVf >= 0.25 || wLVf >= 0.45 || wRVf >= 0.45);
      }
      function pickWaterfrontBackoutSign(oVf, fallbackSign) {
        const mgVf = (oVf && oVf.minimapGeo && typeof oVf.minimapGeo === "object") ? oVf.minimapGeo : null;
        if (mgVf && (Number(mgVf.landConf) || 0) >= 0.25) {
          const wLVf = Number(mgVf.waterLeft) || 0.0;
          const wRVf = Number(mgVf.waterRight) || 0.0;
          if (Math.abs(wRVf - wLVf) >= 0.15) return wRVf > wLVf ? -1.0 : 1.0;
          const lbVf = Number(mgVf.landBearing);
          if (Number.isFinite(lbVf) && Math.abs(lbVf) >= 0.15) return lbVf >= 0 ? 1.0 : -1.0;
        }
        return fallbackSign;
      }

      // v196 P2b (E227 c16 Bayside outdoor cafe patio glass-door/table pin breakout!):
      // Inside outdoor cafe patios (`roadFrac < 0.06 && vehFrac < 0.04 && flowMagMean < 0.018` sustained >= 15s,
      // OR >= 3 repeated `garage_wall_pin_uturn` triggers while `roadFrac < 0.10`), street traffic outside the patio
      // keeps `minimapGeo.roadAhead = 1.00`, causing short 2s wall-pin turns to immediately re-lock on passing cars
      // through glass/railings! Escalate to a sustained 10.0s K6-clean water-cliff-guarded `pos:patio_enclosure_road_exit`
      // that ignores `vehFrac < 0.16` cars behind glass and follows open depth corridors out to real street asphalt!
      const seawallLadderOrCanalWaterVetoPt = Boolean(
        (Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) || 0) > 0 ||
        (mgPier && (Number(mgPier.landConf) || 0) >= 0.35 && (Number(mgPier.waterAhead) || 0) >= 0.45)
      );
      if (isOnFootOrFakeTealWallObs(obs) && !sirenFlashPierVetoNow && !marinaPierActive && !seawallLadderOrCanalWaterVetoPt && !(Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) > 0) && !(Number(globalThis.__PARK_ROAD_EXIT_LEFT_SEC__) > 0)) {
        const ptRf = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac))) ? Number(obs.roadFrac) : 1.0;
        const ptVf = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
        const ptHasFl = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const ptFl = ptHasFl ? Number(obs.flowMagMean) : 99.0;
        const ptQte = Number(obs.qteCls) || 0;
        let ptLowFl = Number(globalThis.__PATIO_LOW_FLOW_SEC__) || 0.0;
        let ptOpenSt = Number(globalThis.__PATIO_OPEN_STREET_SEC__) || 0.0;
        let ptPins = Number(globalThis.__PATIO_WALL_PIN_COUNT__) || 0;
        let ptEscLeft = Number(globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__) || 0.0;

        // FSM v230n (Gate #56 — Vic #2603 pass-by car door pivot) + FSM v232 (#2827/#2830 E330 P0 #1 open-lot sedan interrupt):
        // Exit `patio_enclosure_road_exit` on Tick-1 whenever a reachable open-sight sellable sedan (`!ownRed && !commercial && !blacklisted`)
        // is visible (including concrete parking lots with `roadFrac = 0.03..0.05`!) so Jason locks `1c -> 2a` instead of burning 5,929f!
        let ptCloseSellableCarNow = false;
        if (ptEscLeft > 0.0 && !(Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) > 0) && !(Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) > 0)) {
          if (hasOpenSightSellableSedanForInterrupt(obs, corridor)) {
            ptCloseSellableCarNow = true;
          } else if (ptRf >= 0.18 && ptVf >= 0.14) {
            const s53Pt = parseStage53ParkedCar(obs);
            const C_pcPt = globalThis.__FSM_DRIVING_CORE__;
            const pcPt = (C_pcPt && typeof C_pcPt.readPersonalCarMinimap === "function") ? C_pcPt.readPersonalCarMinimap(obs) : null;
            if (s53Pt.target && !s53Pt.rejectedNonSedanOrOwn && !s53Pt.onlyFastPassBy && !s53Pt.glassReflectionBlocked) {
              const ptTgtBear = clamp((Number(s53Pt.target.cx) - 0.50) * 2.0, -1.0, 1.0);
              const ptMatchesOwn = Boolean(pcPt && pcPt.visible && pcPt.distNorm < 0.38 && Math.abs(ptTgtBear - pcPt.bearing) < 0.45);
              const ptArea = Number(s53Pt.target.area) || 0.0;
              const ptDistM = Number.isFinite(Number(s53Pt.target.dist)) ? (2.0 + clamp(Number(s53Pt.target.dist), 0.0, 1.0) * 20.0) : 99.0;
              if (!ptMatchesOwn && (ptArea >= 0.06 || ptDistM <= 4.0)) {
                ptCloseSellableCarNow = true;
              }
            }
          }
        }
        if ((ptQte === 1 && ptVf >= 0.12) || ptCloseSellableCarNow) {
          ptLowFl = 0.0; ptPins = 0; ptEscLeft = 0.0; ptOpenSt = 0.0;
          globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = 0;
          globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = 0.0;
          globalThis.__FENCED_CAR_ABORT_STREAK__ = 0;
        } else if (ptRf >= 0.25 && (!ptHasFl || ptFl >= 0.025)) {
          ptOpenSt += dtProbe;
          if (ptEscLeft > 0.0 && ptOpenSt >= 1.0) {
            ptEscLeft = 0.0; ptLowFl = 0.0; ptPins = 0;
          } else if (ptOpenSt >= 2.5) {
            ptLowFl = 0.0; ptPins = 0;
          }
          if (ptOpenSt >= 1.5) {
            globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = 0;
            globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = 0.0;
            globalThis.__FENCED_CAR_ABORT_STREAK__ = 0;
          }
        } else {
          ptOpenSt = Math.max(0.0, ptOpenSt - dtProbe * 1.5);
          if (ptEscLeft <= 0.0) {
            if (ptRf < 0.12 && ptVf < 0.06 && ptHasFl && ptFl < 0.016) {
              ptLowFl += dtProbe;
            } else if (ptHasFl && ptFl >= 0.025 && ptRf >= 0.20) {
              ptLowFl = Math.max(0.0, ptLowFl - dtProbe * 1.5);
            }
          }
        }
        if (ptEscLeft <= 0.0 && ((ptLowFl + 1e-6) >= 9.0 || (ptPins >= 1 && (ptLowFl + 1e-6) >= 5.5) || (ptPins >= 2 && ptRf < 0.15 && ptVf < 0.10))) {
          ptEscLeft = 10.0;
          ptLowFl = 0.0;
          ptPins = 0;
          // v202 Change 1a (E239 K·E·X glass arcade & E238 fenced courtyard consistent-hand wall-follower!):
          // Hold ONE persistent wall-following hand (`__ENCLOSURE_WALL_FOLLOW_HAND__`) across consecutive stalls
          // inside the same enclosure (instead of flipping CW<->CCW every 10s, which causes zero net perimeter progress!).
          // Only flip hand after >= 45s without reaching real open street!
          let committedHand = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || 0;
          if (committedHand === 0) {
            const ptPh = Number(globalThis.__PATIO_ROAD_EXIT_PHASE__) || 0;
            globalThis.__PATIO_ROAD_EXIT_PHASE__ = (ptPh + 1) % 2;
            committedHand = (ptPh % 2 === 0) ? 1.0 : -1.0;
            globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = committedHand;
            globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = 0.0;
          }
          globalThis.__PATIO_ROAD_EXIT_SIGN__ = committedHand;
          globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__ = 0.95;
          globalThis.__PATIO_ROAD_EXIT_SLIDE_SEC__ = 2.2;
          globalThis.__PATIO_ROAD_EXIT_FLOW_OK_SEC__ = 0.0;
          globalThis.__PATIO_ROAD_EXIT_STALL_SEC__ = 0.0;
        }
        globalThis.__PATIO_LOW_FLOW_SEC__ = ptLowFl;
        globalThis.__PATIO_OPEN_STREET_SEC__ = ptOpenSt;
        globalThis.__PATIO_WALL_PIN_COUNT__ = ptPins;
        globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = ptEscLeft;

        if (ptEscLeft > 0.0) {
          let ptPivot = Number(globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__) || 0.0;
          let ptSlide = Number(globalThis.__PATIO_ROAD_EXIT_SLIDE_SEC__) || 0.0;
          let ptFlowOk = Number(globalThis.__PATIO_ROAD_EXIT_FLOW_OK_SEC__) || 0.0;
          let ptStall = Number(globalThis.__PATIO_ROAD_EXIT_STALL_SEC__) || 0.0;
          let handAge = (Number(globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__) || 0.0) + dtProbe;
          let ptHand = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || Number(globalThis.__PATIO_ROAD_EXIT_SIGN__) || 1.0;
          ptHand = ptHand >= 0 ? 1.0 : -1.0;
          if ((handAge + 1e-6) >= 45.0) {
            ptHand = -ptHand;
            handAge = 0.0;
          }
          globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = ptHand;
          globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = handAge;
          globalThis.__PATIO_ROAD_EXIT_SIGN__ = ptHand;
          const ptSign = ptHand;
          const C_ptGeo = globalThis.__FSM_DRIVING_CORE__;
          const geoPt = (C_ptGeo && typeof C_ptGeo.readMinimapGeoShield === "function") ? C_ptGeo.readMinimapGeoShield(obs) : null;
          let ptLx, ptLy, ptRx;
          let ptBtns = [];
          const uCPt = Number(corridor.hood[1]) || 0.0;
          const bevPt = readObsBevLock(obs);
          const bfcPt = (bevPt && Number.isFinite(Number(bevPt.bestFwdClearM))) ? Number(bevPt.bestFwdClearM) : 9.0;
          const arcsPt = bevPt && Array.isArray(bevPt.fwdArcClearM) && bevPt.fwdArcClearM.length >= 7 ? bevPt.fwdArcClearM : null;
          const maxArcPt = arcsPt ? Math.max(...arcsPt.map((v) => Number(v) || 0.0)) : bfcPt;
          const bevBlockedPt = Boolean(bevPt && Math.min(bfcPt, maxArcPt) < 1.6);
          const dtPtObj = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
          const physSpdPt = (dtPtObj && dtPtObj.physSpeedMps !== undefined && dtPtObj.physSpeedMps !== null && Number.isFinite(Number(dtPtObj.physSpeedMps)))
            ? Math.max(0.0, Number(dtPtObj.physSpeedMps))
            : ((obs.physSpeedMps !== undefined && obs.physSpeedMps !== null && Number.isFinite(Number(obs.physSpeedMps))) ? Math.max(0.0, Number(obs.physSpeedMps)) : null);
          const c3RoadPt = Math.max(Number(corridor.R[3]) || 0.0, Number(corridor.R[4]) || 0.0, Number(corridor.R[5]) || 0.0);
          const openAsphaltPt = Boolean(c3RoadPt >= 0.28 && ptRf >= 0.20 && uCPt >= 0.40 && !bevBlockedPt);
          if (geoPt && (geoPt.cliffActive || geoPt.waterAhead >= 0.35)) {
            ptLx = round4(geoPt.cliffLx);
            ptLy = round4(Math.max(0.0, geoPt.cliffLy));
            ptRx = round4(geoPt.cliffRx);
          } else if (ptPivot > 0.0) {
            ptLx = round4(0.85 * ptSign);
            ptLy = 0.45;
            ptRx = round4(0.45 * ptSign);
            ptPivot = Math.max(0.0, ptPivot - dtProbe);
          } else {
            if ((ptHasFl && ptFl < 0.014) || (physSpdPt !== null && physSpdPt < 0.35) || bevBlockedPt) ptStall += dtProbe;
            else ptStall = Math.max(0.0, ptStall - dtProbe * 2.0);
            if ((ptHasFl && ptFl >= 0.020) && (physSpdPt === null || physSpdPt >= 0.80) && !bevBlockedPt) ptFlowOk += dtProbe;
            else ptFlowOk = 0.0;
            if (uCPt < 0.34 || bevBlockedPt || (ptStall + 1e-6) >= 1.1) {
              if ((ptStall + 1e-6) >= 1.1) {
                ptStall = 0.0;
                ptPivot = 0.90;
                ptSlide = 2.2;
                ptFlowOk = 0.0;
              }
              // Turn consistently along committed wall-follow hand `ptSign` (never flip L<->R on noisy glass depth!)
              ptLx = round4(0.85 * ptSign);
              ptLy = 0.35;
              ptRx = round4(0.45 * ptSign);
            } else if (ptSlide > 0.0 && !openAsphaltPt) {
              // Committed lateral wall-slide along `ptSign` so glass/fence depth illusion straight ahead cannot yank Jason back!
              ptLx = round4(0.55 * ptSign);
              ptLy = -0.92;
              ptRx = round4(0.22 * ptSign);
              ptBtns = ((ptEscLeft % 0.36) < 0.18) ? ["cross"] : [];
              ptSlide = Math.max(0.0, ptSlide - dtProbe);
              if ((ptFlowOk + 1e-6) >= 0.40) {
                ptSlide = 0.0;
              }
            } else {
              let bestPtIdx = 4, bestPtSc = -1.0;
              for (let di = 0; di < 9; di++) {
                const scPt = (Number(corridor.D[di]) || 0.5) + 0.9 * (Number(corridor.R[di]) || 0.0);
                if (scPt > bestPtSc) { bestPtSc = scPt; bestPtIdx = di; }
              }
              const xPt = CORRIDOR_X[bestPtIdx];
              ptLx = round4(clamp(xPt * 0.78, -0.82, 0.82));
              ptLy = -1.0;
              ptRx = round4(clamp(xPt * 0.38, -0.42, 0.42));
              ptBtns = ((ptEscLeft % 0.36) < 0.18) ? ["cross"] : [];
            }
          }
          ptEscLeft = Math.max(0.0, ptEscLeft - dtProbe);
          globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = ptEscLeft;
          globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__ = ptPivot;
          globalThis.__PATIO_ROAD_EXIT_SLIDE_SEC__ = ptSlide;
          globalThis.__PATIO_ROAD_EXIT_FLOW_OK_SEC__ = ptFlowOk;
          globalThis.__PATIO_ROAD_EXIT_STALL_SEC__ = ptStall;
          track.locked = false;
          track.dipStreak = 0;
          phase = "acquire_target";
          yield {
            lx: ptLx, ly: ptLy, rx: ptRx, ry: 0, r2: 0, l2: 0,
            buttons: ptBtns, stage: "on_foot", tag: "pos:patio_enclosure_road_exit",
          };
          const ptDt = stepDt(ctx.obs);
          totalElapsed += ptDt;
          continue;
        }
      }

      function checkSirenImmuneGlassWallPin(curO, pushedLy, dtPin) {
        if (!curO || !isOnFootOrFakeTealWallObs(curO)) {
          sirenImmuneWallPinSec = 0.0;
          return false;
        }
        const r9P = Array.isArray(curO.corridorRoad9) && curO.corridorRoad9.length === 9 ? curO.corridorRoad9 : null;
        if (!r9P) {
          sirenImmuneWallPinSec = 0.0;
          return false;
        }
        let maxRP = 0.0;
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(r9P[ri]) || 0.0;
          if (rv > maxRP) maxRP = rv;
        }
        const hasFlowP = curO.flowMagMean !== undefined && curO.flowMagMean !== null && Number.isFinite(Number(curO.flowMagMean));
        const flowP = hasFlowP ? Number(curO.flowMagMean) : 99.0;
        const hasRfdP = curO.rawFrameDiff !== undefined && curO.rawFrameDiff !== null && Number.isFinite(Number(curO.rawFrameDiff));
        const rfdP = hasRfdP ? Number(curO.rawFrameDiff) : 99.0;
        const hasVfP = curO.vehFrac !== undefined && curO.vehFrac !== null && Number.isFinite(Number(curO.vehFrac));
        const vfP = hasVfP ? Number(curO.vehFrac) : 0.0;
        const seatedFrozenNow = (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) >= 1.2;
        if (maxRP >= 0.18 || vfP >= 0.12 || Number(curO.qteCls) === 1 || closeContactStreakSec >= 0.04 || seatedFrozenNow) {
          sirenImmuneWallPinSec = 0.0;
          return false;
        }
        if (hasFlowP && flowP >= 0.025) {
          sirenImmuneWallPinSec = 0.0;
          return false;
        }
        const zeroFlowStalledNow = Boolean(
          (hasFlowP && flowP <= 0.014) ||
          (hasRfdP && rfdP <= 0.45 && (!hasFlowP || flowP <= 0.018))
        );
        if (pushedLy <= -0.30 && maxRP < 0.08 && vfP <= 0.065 && zeroFlowStalledNow) {
          sirenImmuneWallPinSec += dtPin;
          if ((sirenImmuneWallPinSec + 1e-6) >= 2.0) {
            sirenImmuneWallPinSec = 0.0;
            flatWallPinSec = 0.0;
            glassWallStallSec = 0.0;
            fencedCarTrapSec = 0.0;
            approachNoGrowthSec = 0.0;
            glassReflectionVetoSec = 6.0;
            track.locked = false;
            track.dipStreak = 0;
            phase = "acquire_target";
            return true;
          }
        } else if (sirenImmuneWallPinSec > 0.0) {
          sirenImmuneWallPinSec = Math.max(0.0, sirenImmuneWallPinSec - dtPin * 0.5);
        }
        return false;
      }
      // v211 Fix 3 (#2027/#2028 E267 401.8s on-foot lock_acquire_target / lock_approach_flank wall/ramp/tree pin breakout):
      // Catches BOTH (A) stationary zero-displacement obstruction pins (staked tree planter `c07`, warehouse barrels `c14`,
      // empty-lot stalls `c03/c11/c13/c16`) AND (B) BEV close-range wall/escalator-ramp pins (`EV2`, `c04/c05/c06/c07/c09`)
      // even when camera sweeps inflate `rawFrameDiff`/`motion` and open parking lots keep `roadFrac` high!
      // Validated across all 11/11 pinned GOLD sells (`0/11` FP, max 2.03s < 2.20s) and E267 EV2 + 12/15 pinned chunks.
      function checkOnFootBevWallPin(curO, pushedLy, pushedLx, corrNow, dtPin) {
        if (!curO || !isOnFootOrFakeTealWallObs(curO)) {
          onFootBevPinSec = 0.0;
          return false;
        }
        if (Math.abs(pushedLy) < 0.30 && Math.abs(pushedLx) < 0.40) {
          onFootBevPinSec = Math.max(0.0, onFootBevPinSec - dtPin * 0.5);
          return false;
        }
        const seatedFrozenB = (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) >= 1.2;
        if (seatedFrozenB || Number(curO.qteCls) === 1 || closeContactStreakSec >= 0.04) {
          onFootBevPinSec = 0.0;
          return false;
        }
        const bevB = readObsBevLock(curO);
        const hasFlB = curO.flowMagMean !== undefined && curO.flowMagMean !== null && Number.isFinite(Number(curO.flowMagMean));
        const hasMmB = curO.minimapDiff !== undefined && curO.minimapDiff !== null && Number.isFinite(Number(curO.minimapDiff));
        // Require live motion/BEV telemetry so minimal synthetic unit tests without flow/bev/mm are 100% preserved!
        if (!bevB && !hasFlB && !hasMmB) {
          onFootBevPinSec = 0.0;
          return false;
        }
        const vfB = (curO.vehFrac !== undefined && curO.vehFrac !== null && Number.isFinite(Number(curO.vehFrac)))
          ? Number(curO.vehFrac) : 0.0;
        const flB = hasFlB ? Number(curO.flowMagMean) : 99.0;
        const mmB = hasMmB ? Number(curO.minimapDiff) : 99.0;
        const wpB = Boolean(bevB && bevB.wallPinZeroMotion === true);
        const l5B = Boolean(bevB && bevB.l5ContactLocked === true);
        const hasBfcB = Boolean(bevB && bevB.bestFwdClearM !== undefined && bevB.bestFwdClearM !== null && Number.isFinite(Number(bevB.bestFwdClearM)));
        const bfcBlkB = Boolean(hasBfcB && Number(bevB.bestFwdClearM) <= 1.25);
        const fsB = (bevB && bevB.frontStaticMax !== undefined && bevB.frontStaticMax !== null && Number.isFinite(Number(bevB.frontStaticMax)))
          ? Number(bevB.frontStaticMax) : 0.0;
        const cabB = Boolean(bevB && bevB.cmdArcBlocked === true);
        const uCB = Number.isFinite(Number(corrNow.hood[1])) ? Number(corrNow.hood[1]) : 0.85;
        const d4B = Number.isFinite(Number(corrNow.rawD4)) ? Number(corrNow.rawD4) : 0.85;

        const blockedA = Boolean(wpB || l5B || bfcBlkB || fsB >= 0.55 || cabB || uCB < 0.38 || d4B < 0.38);
        const zeroProgA = Boolean((hasMmB && hasFlB && mmB < 1.8 && flB < 0.012) || (hasFlB && flB < 0.0048));
        const pinA = Boolean(vfB < 0.12 && blockedA && zeroProgA);
        const pinB = Boolean(
          vfB < 0.10 && (
            (fsB >= 0.55 && (bfcBlkB || l5B || uCB < 0.45 || d4B < 0.45) && (wpB || (hasFlB && flB < 0.014))) ||
            (uCB < 0.35 && (wpB || bfcBlkB || l5B) && hasFlB && flB < 0.015)
          )
        );
        if (pinA || pinB) {
          onFootBevPinSec += dtPin;
          if ((onFootBevPinSec + 1e-6) >= 2.20) {
            onFootBevPinSec = 0.0;
            track.locked = false;
            track.dipStreak = 0;
            phase = "acquire_target";
            return true;
          }
        } else {
          onFootBevPinSec = Math.max(0.0, onFootBevPinSec - dtPin * 0.5);
        }
        return false;
      }

      function* runOnFootBevPinBreakout(obsInit, corrInit) {
        onFootBevPinCount++;
        // FSM v232k (#2990 E341 P0 #3 — Warehouse-Wall Phantom Remembered-Car Pin Prune & Blacklist):
        // Whenever `onfoot_bev_pin_escape` fires while approaching a `remembered_car` (or phantom zero-veh target),
        // immediately prune & spatially blacklist (`radiusM: 5.5, ttlSec: 30`) and drop lock so Jason NEVER slams
        // back into the same concrete warehouse shutter!
        if (track.source === "remembered_car" || (track.stickyCarActive && track.stickyCarLabel === "Remembered Car")) {
          blacklistCarPos(track.stickyCarFwdM, track.stickyCarLatM, 30.0, 5.5);
          phantomRememberedZeroVehSec = 0.0;
          track.locked = false;
          clearStickyCar();
          track.holdTicks = 0;
          publishLockTargetBeacon(null);
          publishLockApproachPath(null);
          phase = "acquire_target";
        }
        if (mazeTracker && __MM_LOCK && typeof __MM_LOCK.recordPinEvent === "function") {
          __MM_LOCK.recordPinEvent(mazeTracker);
        }
        const bevI = readObsBevLock(obsInit);
        const fsInitB = (bevI && bevI.frontStaticMax !== undefined && bevI.frontStaticMax !== null && Number.isFinite(Number(bevI.frontStaticMax)))
          ? Number(bevI.frontStaticMax) : 0.0;
        const mgInitB = (obsInit && obsInit.minimapGeo && typeof obsInit.minimapGeo === "object") ? obsInit.minimapGeo : null;
        const lbInitB = (mgInitB && Number.isFinite(Number(mgInitB.landBearing))) ? Number(mgInitB.landBearing) : 0.0;
        const lcInitB = mgInitB ? (Number(mgInitB.landConf) || 0.0) : 0.0;
        const wAInitB = mgInitB ? (Number(mgInitB.waterAhead) || 0.0) : 0.0;
        const wLInitB = mgInitB ? (Number(mgInitB.waterLeft) || 0.0) : 0.0;
        const wRInitB = mgInitB ? (Number(mgInitB.waterRight) || 0.0) : 0.0;
        const wfInitB = (obsInit && obsInit.waterFrac !== undefined && obsInit.waterFrac !== null && Number.isFinite(Number(obsInit.waterFrac)))
          ? Number(obsInit.waterFrac) : 0.0;
        const sirenAll3InitB = Boolean(wAInitB >= 0.85 && wLInitB >= 0.85 && wRInitB >= 0.85 && wfInitB < 0.08);
        // v212 Fix 3C (#2036 E269 c08 f=1024..1137 西溪道 wharf edge):
        // When near a waterfront/wharf, ALWAYS honor `minimapGeo.landBearing` (dry land side) over BEV open-water
        // clearance so Jason NEVER turns right into an open boat slip!
        const nearWaterfrontInitB = Boolean(
          !sirenAll3InitB && (
            (lcInitB >= 0.30 && (wAInitB >= 0.15 || wLInitB >= 0.25 || wRInitB >= 0.25)) ||
            (lcInitB >= 0.50 && Math.abs(lbInitB) >= 0.65) ||
            (Number(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) || 0) > 0 ||
            (Number(globalThis.__MARINA_PIER_RECENT_SEC__) || 0) > 0 ||
            (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0
          )
        );
        const postSwimCornerPinB = Boolean(
          (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0 &&
          (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) >= 1 &&
          fsInitB >= 0.65 &&
          (!corrInit.hasR || corrInit.maxRoad9 < 0.10)
        );
        let escSignB = onFootBevPinTurnSign;
        if (nearWaterfrontInitB && lcInitB >= 0.30 && Math.abs(lbInitB) >= 0.45) {
          escSignB = lbInitB >= 0 ? 1.0 : -1.0;
        } else if (nearWaterfrontInitB && lcInitB >= 0.30 && Math.abs(wLInitB - wRInitB) >= 0.20) {
          escSignB = wLInitB > wRInitB ? 1.0 : -1.0;
        } else if (onFootBevPinCount % 2 === 1) {
          const hasL = Boolean(bevI && bevI.leftClearM !== undefined && bevI.leftClearM !== null && Number.isFinite(Number(bevI.leftClearM)));
          const hasR = Boolean(bevI && bevI.rightClearM !== undefined && bevI.rightClearM !== null && Number.isFinite(Number(bevI.rightClearM)));
          if (hasL && hasR && Math.abs(Number(bevI.rightClearM) - Number(bevI.leftClearM)) >= 0.50) {
            escSignB = Number(bevI.rightClearM) >= Number(bevI.leftClearM) ? 1.0 : -1.0;
          } else {
            const leftOpen = corrInit.D[0] + corrInit.D[1] + corrInit.D[2] + 0.6 * (corrInit.R[0] + corrInit.R[1] + corrInit.R[2]);
            const rightOpen = corrInit.D[6] + corrInit.D[7] + corrInit.D[8] + 0.6 * (corrInit.R[6] + corrInit.R[7] + corrInit.R[8]);
            if (Math.abs(rightOpen - leftOpen) >= 0.25) {
              escSignB = rightOpen >= leftOpen ? 1.0 : -1.0;
            }
          }
        }
        onFootBevPinTurnSign = -escSignB;
        const maxPinDurB = postSwimCornerPinB ? 3.60 : 2.35;
        const phase1MaxB = postSwimCornerPinB ? 2.20 : 0.95;
        let btPin = 0.0;
        let phase1Done = false;
        while (btPin < maxPinDurB && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
          const curP = ctx.obs || {};
          if (Number(curP.qteCls) === 1 && (Number(curP.vehFrac) || 0) >= 0.10) break;
          const cP = readCorridor9(curP);
          const bevP = readObsBevLock(curP);
          const C_geoP = globalThis.__FSM_DRIVING_CORE__;
          const geoPRaw = (C_geoP && typeof C_geoP.readMinimapGeoShield === "function") ? C_geoP.readMinimapGeoShield(curP) : null;
          const sirenAll3P = Boolean(
            geoPRaw && geoPRaw.waterAhead >= 0.85 && geoPRaw.waterLeft >= 0.85 && geoPRaw.waterRight >= 0.85 &&
            (Number(curP.waterFrac) || 0) < 0.08
          );
          const geoP = sirenAll3P ? null : geoPRaw;
          const hasBfcP = Boolean(bevP && bevP.bestFwdClearM !== undefined && bevP.bestFwdClearM !== null && Number.isFinite(Number(bevP.bestFwdClearM)));
          const fsP = (bevP && bevP.frontStaticMax !== undefined && bevP.frontStaticMax !== null && Number.isFinite(Number(bevP.frontStaticMax)))
            ? Number(bevP.frontStaticMax) : 0.0;
          if (!phase1Done && (btPin + 1e-6) >= (postSwimCornerPinB ? 1.60 : 0.55)) {
            const clearAheadNow = Boolean(
              (!hasBfcP || Number(bevP.bestFwdClearM) >= 3.0) &&
              fsP < 0.40 &&
              cP.hood[1] >= 0.55 &&
              cP.rawD4 >= 0.55
            );
            if (clearAheadNow || (btPin + 1e-6) >= phase1MaxB) {
              phase1Done = true;
            }
          }
          const nearWaterP = Boolean(
            geoP && (
              geoP.cliffActive ||
              geoP.waterAhead >= 0.15 || geoP.waterLeft >= 0.25 || geoP.waterRight >= 0.25 ||
              (geoP.landConf >= 0.50 && Math.abs(geoP.landBearing) >= 0.65)
            )
          );
          let bLx, bLy, bRx;
          let bBtns = [];
          if (geoP && (geoP.cliffActive || geoP.waterAhead >= 0.25)) {
            bLx = round4(geoP.cliffLx);
            bLy = round4(Math.max(0.0, geoP.cliffLy));
            bRx = round4(geoP.cliffRx);
          } else if (!phase1Done) {
            const effSignP = (geoP && (geoP.waterAhead >= 0.15 || geoP.waterLeft >= 0.25 || geoP.waterRight >= 0.25 || Math.abs(geoP.landBearing) >= 0.65))
              ? geoP.safeSign : escSignB;
            bLx = round4((postSwimCornerPinB ? 0.55 : 0.85) * effSignP);
            bLy = postSwimCornerPinB ? 0.85 : (nearWaterP ? 0.0 : 0.65);
            bRx = round4(0.42 * effSignP);
          } else {
            let bestIdxP = 4;
            let bestValP = -1.0;
            for (let di = 0; di < 9; di++) {
              const dV = cP.D[di];
              const scP = dV >= 0.40 ? (dV + 0.8 * cP.R[di]) : (dV * 0.25);
              if (scP > bestValP) { bestValP = scP; bestIdxP = di; }
            }
            let xP = CORRIDOR_X[bestIdxP];
            if (nearWaterP && geoP && Math.abs(geoP.landBearing) >= 0.45) {
              xP = clamp(0.35 * xP + 0.65 * geoP.safeSign, -0.85, 0.85);
            }
            bLx = round4(clamp(xP * 0.78, -0.80, 0.80));
            bLy = -0.95;
            bRx = round4(clamp(xP * 0.36, -0.42, 0.42));
            if (!nearWaterP) bBtns = ["cross"];
          }
          yield {
            lx: bLx, ly: bLy, rx: bRx, ry: 0, r2: 0, l2: 0,
            buttons: bBtns, stage: "on_foot", tag: "pos:onfoot_bev_pin_escape",
          };
          const bdtP = stepDt(ctx.obs);
          btPin += bdtP;
          totalElapsed += bdtP;
        }
      }
      function* runSirenImmuneGarageWallPinUturn() {
        const curPatioPinsS = (Number(globalThis.__PATIO_WALL_PIN_COUNT__) || 0) + 1;
        globalThis.__PATIO_WALL_PIN_COUNT__ = curPatioPinsS;
        if (mazeTracker && __MM_LOCK && typeof __MM_LOCK.recordPinEvent === "function") {
          __MM_LOCK.recordPinEvent(mazeTracker);
        }
        const committedHandGw = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || 0;
        const gSignS = (curPatioPinsS >= 2 && committedHandGw !== 0)
          ? (committedHandGw >= 0 ? 1.0 : -1.0)
          : flatWallTurnSign;
        if (curPatioPinsS < 2 || committedHandGw === 0) {
          flatWallTurnSign = -flatWallTurnSign;
        }
        // v192 (E223 c10 3-wall dead-end alcove wall-to-wall 180° ping-pong cure!):
        // Cycle pivot duration `[1.1s (~160°), 0.65s (~90°), 0.65s (~90° opposite)]` across consecutive wall pins,
        // AND stop Phase 1 pivot EARLY (after `>= 0.35s`) the EXACT instant an open 3-bin depth corridor (`min>=0.55,
        // avg>=0.65, uC>=0.55`), minimap street (`roadAhead>=0.15, waterAhead<0.20`), or road asphalt (`c3Road>=0.30`)
        // aligns straight ahead so Jason sprints directly out the 90° hallway exit instead of spinning past it!
        const pivotMaxSecS = (flatWallPinCycleIdx % 3 === 0) ? 1.1 : 0.65;
        flatWallPinCycleIdx++;
        let pivotDoneS = false;
        let gwtS = 0.0;
        while (gwtS < 4.6 && totalElapsed < o.timeoutSec && isOnFootOrFakeTealWallObs(ctx.obs)) {
          const cGwS = readCorridor9(ctx.obs);
          const C_geoGwS = globalThis.__FSM_DRIVING_CORE__;
          const geoGwS = (C_geoGwS && typeof C_geoGwS.readMinimapGeoShield === "function") ? C_geoGwS.readMinimapGeoShield(ctx.obs) : null;
          if (!pivotDoneS && (gwtS + 1e-6) >= 0.35) {
            const c3MinGwS = Math.min(Number(cGwS.D[3]) || 0, Number(cGwS.D[4]) || 0, Number(cGwS.D[5]) || 0);
            const c3AvgGwS = ((Number(cGwS.D[3]) || 0) + (Number(cGwS.D[4]) || 0) + (Number(cGwS.D[5]) || 0)) / 3.0;
            const c3RoadGwS = Math.max(Number(cGwS.R[3]) || 0, Number(cGwS.R[4]) || 0, Number(cGwS.R[5]) || 0);
            const uCGwS = Number(cGwS.hood[1]) || 0.0;
            const visRoadOkGwS = curPatioPinsS < 2 || c3RoadGwS >= 0.15 || (Number(ctx.obs && ctx.obs.roadFrac) || 0) >= 0.15;
            const openHallwayGwS = Boolean(
              (c3MinGwS >= 0.55 && c3AvgGwS >= 0.65 && uCGwS >= 0.55) ||
              (visRoadOkGwS && geoGwS && geoGwS.roadAhead >= 0.15 && geoGwS.waterAhead < 0.20 && uCGwS >= 0.45) ||
              (c3RoadGwS >= 0.30 && uCGwS >= 0.45)
            );
            if (openHallwayGwS || (gwtS + 1e-6) >= pivotMaxSecS) {
              pivotDoneS = true;
            }
          }
          let gLxS, gLyS, gRxS;
          let gBtnsS = [];
          const mgGwS = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
          const sirenGwS = Boolean(mgGwS && (Number(mgGwS.waterAhead) || 0) >= 0.85 && (Number(mgGwS.waterLeft) || 0) >= 0.85 && (Number(mgGwS.waterRight) || 0) >= 0.85 && (Number(ctx.obs && ctx.obs.waterFrac) || 0) < 0.08);
          const nearWaterGwS = Boolean(
            mgGwS && !sirenGwS && (Number(mgGwS.landConf) || 0) >= 0.30 &&
            ((Number(mgGwS.waterAhead) || 0) >= 0.15 || (Number(mgGwS.waterLeft) || 0) >= 0.25 || (Number(mgGwS.waterRight) || 0) >= 0.25)
          );
          if (geoGwS && (geoGwS.cliffActive || geoGwS.waterAhead >= 0.35)) {
            gLxS = round4(geoGwS.cliffLx);
            gLyS = round4(Math.max(0.0, geoGwS.cliffLy));
            gRxS = round4(geoGwS.cliffRx);
          } else if (!pivotDoneS) {
            // Phase 1: back-out pivot away from reflective glass / wall (never walk backward off a waterfront pier!)
            const effSignS = nearWaterGwS
              ? (Math.abs(Number(mgGwS.landBearing) || 0) >= 0.15 ? ((Number(mgGwS.landBearing) || 0) >= 0 ? 1.0 : -1.0) : ((Number(mgGwS.waterLeft) || 0) >= (Number(mgGwS.waterRight) || 0) ? 1.0 : -1.0))
              : gSignS;
            gLxS = round4(0.85 * effSignS);
            gLyS = nearWaterGwS ? 0.0 : 0.70;
            gRxS = round4(0.45 * effSignS);
          } else {
            // Phase 2: road-seeking breakout sprint along deepest open/road corridor!
            let dBestGwS = 4, dValGwS = -1;
            for (let di = 0; di < 9; di++) {
              const scGwS = cGwS.D[di] + 1.2 * cGwS.R[di];
              if (scGwS > dValGwS) { dValGwS = scGwS; dBestGwS = di; }
            }
            const xGwS = CORRIDOR_X[dBestGwS];
            gLxS = round4(clamp(xGwS * 0.75, -0.80, 0.80));
            gLyS = -0.95;
            gRxS = round4(clamp(xGwS * 0.38, -0.42, 0.42));
            gBtnsS = ["cross"];
          }
          yield {
            lx: gLxS, ly: gLyS, rx: gRxS, ry: 0, r2: 0, l2: 0,
            buttons: gBtnsS, stage: "on_foot", tag: "pos:garage_wall_pin_uturn",
          };
          const gwdtS = stepDt(ctx.obs);
          gwtS += gwdtS;
          totalElapsed += gwdtS;
          const gwCurS = ctx.obs || {};
          const gwVfS = Number(gwCurS.vehFrac) || 0.0;
          if (Number(gwCurS.qteCls) === 1 && gwVfS >= 0.10) break;
          if (hasOpenSightSellableSedanForInterrupt(gwCurS, cGwS)) break;
          const gwFlowS = (gwCurS.flowMagMean !== undefined && gwCurS.flowMagMean !== null && Number.isFinite(Number(gwCurS.flowMagMean)))
            ? Number(gwCurS.flowMagMean) : 0.0;
          if (gwtS >= 2.2 - 1e-6 && cGwS.maxRoad9 >= 0.35 && gwFlowS >= 0.022) break;
        }
      }

      // Immediate arrival check across both acquire & approach phases
      // v154-pit181 (#1234) + FSM v230g (#2449 — E301 c04 rejected `卡林奧蘭德` re-board cure!):
      // NEVER dock via `qte_door_prompt` / `close_vehicle_contact` when `parseStage53ParkedCar(obs)` confirms a
      // disallowed vehicle OR while `__POST_REJECT_WALK_CLEAR_SEC__ > 0` (must walk physically clear of rejected car first!).
      const s53DockGuard = parseStage53ParkedCar(obs);
      const postRejectDockBlocked = (Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0;
      if (obs && obs.protagonistStandingVisible === true) {
        protagStandingLockSec += dtProbe;
        if ((protagStandingLockSec + 1e-6) >= 1.0) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 0.0;
        }
      } else {
        protagStandingLockSec = 0.0;
        if ((Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) || 0.0) > 0.0) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) - dtProbe);
        }
      }
      const preDockHfsm = globalThis.__FSM_HFSM_STATE__;
      if ((Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0) > 0) {
        require1bScanTicks = Math.max(require1bScanTicks, Math.floor(Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0));
        globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__ = 0;
      }
      if ((Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0) > 0.0) {
        require1bScanSec = Math.max(require1bScanSec, Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0);
        globalThis.__FSM_REQUIRE_1B_SCAN_SEC__ = 0.0;
      }
      if (preDockHfsm && preDockHfsm.code === "3f") {
        require1bScanTicks = Math.max(require1bScanTicks, 3);
        require1bScanSec = Math.max(require1bScanSec, 0.15);
      }
      const need1bBefore2Now = Boolean(require1bScanTicks > 0 || require1bScanSec > 1e-6 || (preDockHfsm && preDockHfsm.code === "3f"));
      if (need1bBefore2Now && phase !== "acquire_target") {
        phase = "acquire_target";
        track.locked = false;
        clearStickyCar();
      }
      if (phase !== "dock_at_door" && !need1bBefore2Now && !s53DockGuard.rejectedNonSedanOrOwn && !postRejectDockBlocked) {
        const trig = evaluateDockCondition(obs, corridor, o, dtProbe);
        if (trig) {
          const snapDet = parseNearestVeh(obs, 0.22);
          if (snapDet) lockOrUpdateTrack(snapDet, dtProbe, 0.65);
          dockTrigger = trig;
          phase = "dock_at_door";
        }
      }

      // ---------------------------------------------------------------------
      // Phase 1: acquire_target
      // ---------------------------------------------------------------------
      if (phase === "acquire_target") {
        globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
        // Stage-5.3 (#774): Prefer stationary parked-car blob target (`obs.traffic.parkedCarTarget`),
        // and NEVER sprint into oncoming traffic when ONLY fast horizontal pass-bys (`isMovingFast && !present`) are seen!
        const s53Acq = parseStage53ParkedCar(obs);
        // Pit Stop 90 (#867/#868) + FSM v233d P1 #2 (#3230 E365 c05 Phantom Warehouse Shutter `repel_own_personal_car` Cure):
        // Gate `repel_own_personal_car` on actual visual vehicle presence (`vehFrac >= 0.02` OR `egoCarVisible` OR
        // `egoCarCoverage >= 0.08` OR `parkedCarTarget.present && area >= 0.015` OR `cars[].area >= 0.02`, with legacy
        // synthetic fallback when `vehFrac` is omitted!) + bounded 3.0s low-veh repel cap with 6.0s cooldown so a
        // phantom minimap blip through a warehouse wall NEVER pins Jason against a shutter for 20s!
        const C_pcAcq = globalThis.__FSM_DRIVING_CORE__;
        const pcAcq = (C_pcAcq && typeof C_pcAcq.readPersonalCarMinimap === "function") ? C_pcAcq.readPersonalCarMinimap(obs) : null;
        if (repelOwnCarCooldownSec > 0.0) {
          repelOwnCarCooldownSec = Math.max(0.0, repelOwnCarCooldownSec - dtProbe);
        }
        const vfRepelAcq = (obs && obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)))
          ? Number(obs.vehFrac) : -1.0;
        const trRepelAcq = (obs && obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
        const hasVisualVehForOwnRepel = Boolean(
          vfRepelAcq < 0 ||
          vfRepelAcq >= 0.02 ||
          (trRepelAcq && (
            trRepelAcq.egoCarVisible === true ||
            (Number(trRepelAcq.egoCarCoverage) || 0) >= 0.08 ||
            (trRepelAcq.parkedCarTarget && trRepelAcq.parkedCarTarget.present === true && (Number(trRepelAcq.parkedCarTarget.area) || 0) >= 0.015) ||
            (Array.isArray(trRepelAcq.cars) && trRepelAcq.cars.some((cR) => cR && (Number(cR.area) || 0) >= 0.02))
          ))
        );
        const ownCarCloseNow = Boolean(
          pcAcq && pcAcq.visible && pcAcq.distNorm < 0.38 &&
          hasVisualVehForOwnRepel &&
          repelOwnCarCooldownSec <= 0.0
        );
        if (!hasVisualVehForOwnRepel && repelOwnCarHoldSec > 0.0 && repelOwnCarActiveSec >= 0.50) {
          repelOwnCarHoldSec = 0.0;
          repelOwnCarActiveSec = 0.0;
        }
        if (pcAcq && pcAcq.visible && pcAcq.distNorm < 0.35) {
          globalThis.__PERSONAL_CAR_NEAR_BEFORE_BOARD_TS__ = (typeof Date !== "undefined" && Date.now) ? Date.now() : 1;
          globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 30;
        } else if (Number(globalThis.__PERSONAL_CAR_NEAR_TICKS__) > 0) {
          globalThis.__PERSONAL_CAR_NEAR_TICKS__ = Number(globalThis.__PERSONAL_CAR_NEAR_TICKS__) - 1;
        }
        const targetMatchesOwnCarDir = (tgt) => {
          if (!ownCarCloseNow || !tgt) return false;
          const tgtBear = clamp((Number(tgt.cx) - 0.50) * 2.0, -1.0, 1.0);
          return Math.abs(tgtBear - pcAcq.bearing) < 0.45;
        };
        // v176-onfoot-canopy-marina-alcove-cure (#1479) + v195 (E226 c15..c19 Bayside Yacht Marina Pier T-Junction):
        // Suppress re-locking docked white yachts (`area < 0.18 && vehFrac < 0.20 && qteCls !== 1`) whenever:
        //   (a) Post-yacht / post-pier veto (`__MARINA_YACHT_VETO_SEC__ > 0`) is active with ANY marina water (`wA>=0.10 || wSum>=0.20`), OR
        //   (b) Heavy marina water surround is active right now (`wSum >= 0.45 && wA >= 0.22`)!
        // Preserves 100% of dry-street cars AND Pit Stop 207's initial 2.0s yacht inland-turn trigger (`wSum=0.30`).
        const acqWA = mgPier ? (Number(mgPier.waterAhead) || 0.0) : 0.0;
        const acqWL = mgPier ? (Number(mgPier.waterLeft) || 0.0) : 0.0;
        const acqWR = mgPier ? (Number(mgPier.waterRight) || 0.0) : 0.0;
        const acqWSum = acqWA + acqWL + acqWR;
        const acqConf = mgPier ? (Number(mgPier.landConf) || 0.0) : 0.0;
        const yachtVetoWaterAheadNow = Boolean(
          !sirenFlashPierVetoNow &&
          mgPier &&
          acqConf >= 0.25 &&
          !(acqWA >= 0.95 && acqWL >= 0.95 && acqWR >= 0.90) &&
          (Number(obs.vehFrac) || 0) < 0.20 &&
          Number(obs.qteCls) !== 1 &&
          (
            (Number(globalThis.__MARINA_YACHT_VETO_SEC__) > 0 && (acqWA >= 0.10 || acqWSum >= 0.20)) ||
            (acqWSum >= 0.45 && acqWA >= 0.22 && (Boolean(obs.traffic) || totalElapsed >= 0.30))
          )
        );
        const isSuppressedWaterYacht = (tgt) => Boolean(yachtVetoWaterAheadNow && tgt && (Number(tgt.area) || 0) < 0.18);
        const isSuppressedGlassTarget = (tgt) => Boolean(
          glassReflectionVetoSec > 0.0 &&
          corridor.hasR &&
          corridor.maxRoad9 < 0.08 &&
          tgt &&
          (Number(tgt.area) || 0) < 0.06 &&
          (Number(obs.vehFrac) || 0) < 0.09
        );
        const isBlacklistedTarget = (tgt) => {
          if (!tgt) return false;
          if (isBlockedByPostBailoutLockoutShared(obs, tgt)) return true;
          const pT = estimateCandidateWorldPos(tgt);
          return isCarPosBlacklisted(pT.fwdM, pT.latM);
        };
        const isValidAcqTarget = (tgt) => Boolean(
          tgt &&
          !targetMatchesOwnCarDir(tgt) &&
          !isSuppressedWaterYacht(tgt) &&
          !isSuppressedGlassTarget(tgt) &&
          !isBlacklistedTarget(tgt)
        );
        // FSM v230o (#2629 #4): Record ALL valid passed-by sellable parked cars into 5-slot `rememberedCars[]`!
        if (!s53Acq.rejectedNonSedanOrOwn && !s53Acq.onlyFastPassBy && !s53Acq.glassReflectionBlocked && Array.isArray(s53Acq.candidates) && s53Acq.candidates.length > 0) {
          recordRememberedCarCandidates(s53Acq.candidates, targetMatchesOwnCarDir, isSuppressedWaterYacht, isSuppressedGlassTarget);
        }
        // FSM v232b (#2846 E331 P1 #2):
        //   1) If currently in `3f` or `require1bScanTicks > 0`, emit >= 1 clean `1b` scan tick before locking into `2a`/`2b`!
        //   2) Live Loop-Breaker: if `__FSM_HFSM__.getLoopAlert()?.active` (e.g. `2a↔1c` or `2b↔1d` >=3x in 15s w/ <2m progress),
        //      blacklist current target 15s, commit `1.2s` repel/explore hold, and clear loop alert!
        const curHfsmAcq = globalThis.__FSM_HFSM_STATE__;
        if (curHfsmAcq && curHfsmAcq.code === "3f") {
          require1bScanTicks = Math.max(require1bScanTicks, 3);
          require1bScanSec = Math.max(require1bScanSec, 0.15);
        }
        const H_lb = globalThis.__FSM_HFSM__;
        const liveLoopAcq = (H_lb && typeof H_lb.getLoopAlert === "function") ? H_lb.getLoopAlert() : null;
        if (liveLoopAcq && liveLoopAcq.active) {
          if (track.stickyCarActive) {
            blacklistCarPos(track.stickyCarFwdM, track.stickyCarLatM, 15.0);
          }
          clearStickyCar();
          track.locked = false;
          track.dipStreak = 0;
          repelOwnCarHoldSec = Math.max(repelOwnCarHoldSec, 1.2);
          frontierLockHysteresisSec = Math.max(frontierLockHysteresisSec, 1.2);
          require1bScanTicks = Math.max(require1bScanTicks, 2);
          if (typeof H_lb.clearLoopAlert === "function") H_lb.clearLoopAlert();
        }
        if (repelOwnCarHoldSec > 0.0) {
          repelOwnCarHoldSec = Math.max(0.0, repelOwnCarHoldSec - dtProbe);
        }
        if (frontierLockHysteresisSec > 0.0) {
          frontierLockHysteresisSec = Math.max(0.0, frontierLockHysteresisSec - dtProbe);
        }
        // Pick closest valid non-blacklisted parked car from s53Acq (preempts any 9s frontier waypoint at 0.0s delay — #2630!)
        let bestS53Acq = isValidAcqTarget(s53Acq.target) ? s53Acq.target : null;
        if (!bestS53Acq && Array.isArray(s53Acq.candidates)) {
          let bestD53 = 99.0;
          for (let ci53 = 0; ci53 < s53Acq.candidates.length; ci53++) {
            const c53 = s53Acq.candidates[ci53];
            if (!isValidAcqTarget(c53)) continue;
            const d53 = estimateCandidateWorldPos(c53).distM;
            if (d53 < bestD53) { bestD53 = d53; bestS53Acq = c53; }
          }
        }
        const bestS53StrongPreempt = Boolean(
          bestS53Acq && ((Number(bestS53Acq.area) || 0) >= 0.014 || (Number.isFinite(Number(bestS53Acq.dist)) && Number(bestS53Acq.dist) <= 0.55))
        );
        const canLockFromAcqNow = Boolean(
          require1bScanTicks <= 0 &&
          require1bScanSec <= 1e-6 &&
          repelOwnCarHoldSec <= 0.0 &&
          (frontierLockHysteresisSec <= 0.0 || bestS53StrongPreempt)
        );
        if (bestS53Acq && canLockFromAcqNow) {
          track.dipStreak = 0;
          frontierGoal = null;
          frontierPivotActive = false;
          frontierBlockedSec = 0.0;
          lockOrUpdateTrack(bestS53Acq, dtProbe, 1.0);
          seedApproachProgressMonitor(obs, corridor, bestS53Acq);
          publishLockedCarBeacon(obs);
          phase = "approach_flank";
          continue;
        }
        const primaryVeh = (s53Acq.onlyFastPassBy || s53Acq.rejectedNonSedanOrOwn || s53Acq.glassReflectionBlocked) ? null : parseNearestVeh(obs, o.acquireConfMin);
        const primaryStrongPreempt = Boolean(
          primaryVeh && ((Number(primaryVeh.area) || 0) >= 0.014 || (Number.isFinite(Number(primaryVeh.dist)) && Number(primaryVeh.dist) <= 0.55))
        );
        if (isValidAcqTarget(primaryVeh) && require1bScanTicks <= 0 && require1bScanSec <= 1e-6 && repelOwnCarHoldSec <= 0.0 && (frontierLockHysteresisSec <= 0.0 || primaryStrongPreempt)) {
          track.dipStreak = 0;
          frontierGoal = null;
          frontierPivotActive = false;
          frontierBlockedSec = 0.0;
          lockOrUpdateTrack(primaryVeh, dtProbe, 1.0);
          seedApproachProgressMonitor(obs, corridor, primaryVeh);
          publishLockedCarBeacon(obs);
          phase = "approach_flank";
          continue;
        }
        const acqLockBlockedByScanOrRepel = Boolean(require1bScanTicks > 0 || require1bScanSec > 1e-6 || repelOwnCarHoldSec > 0.0);
        if (!acqLockBlockedByScanOrRepel) {
        // FSM v230o (#2629 #4 + #2630): No visible sellable car straight ahead -> recall closest reachable car
        // from `rememberedCars[]` (preempting empty-direction frontier waypoints immediately!), turn back & walk right to it!
        const acqPostRejectCd = (Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0;
        const acqSameSpotCd = (Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) || 0) > 0;
        if (!s53Acq.rejectedNonSedanOrOwn && !ownCarCloseNow && !yachtVetoWaterAheadNow && !acqPostRejectCd && !acqSameSpotCd && !(glassReflectionVetoSec > 0.0 && corridor.hasR && corridor.maxRoad9 < 0.08)) {
          const remPick = pickClosestRememberedCar(ownCarCloseNow, pcAcq);
          if (remPick && !isBlockedByPostBailoutLockoutShared(obs, remPick)) {
            track.dipStreak = 0;
            frontierGoal = null;
            frontierPivotActive = false;
            frontierBlockedSec = 0.0;
            track.stickyCarActive = true;
            track.stickyCarFwdM = remPick.fwdM;
            track.stickyCarLatM = remPick.latM;
            track.stickyCarTtlSec = 6.0;
            track.stickyCarDropoutSec = 0.0;
            track.stickyCarFastGoneSec = 0.0;
            track.stickyCarLabel = remPick.label || "Remembered Car";
            const remCx = predictedStickyCx();
            track.locked = true;
            track.source = "remembered_car";
            track.emaCx = remCx;
            track.emaCy = 0.58;
            track.emaArea = clamp(Number(remPick.area) || 0.05, 0.015, 0.40);
            track.emaW = clamp(Math.sqrt(track.emaArea * 1.25), 0.10, 0.45);
            track.emaH = clamp(track.emaW * 0.72, 0.08, 0.35);
            track.emaVelCx = 0.0;
            track.dropoutSec = 0.0;
            track.peakConf = Math.max(track.peakConf, 0.76);
            track.lastBox = [round4(remCx), 0.58, round4(track.emaW), round4(track.emaH), 0.76];
            seedApproachProgressMonitor(obs, corridor, null);
            publishLockedCarBeacon(obs);
            phase = "approach_flank";
            continue;
          }
        }

        if (o.enableDepthDipLock && !s53Acq.onlyFastPassBy && !s53Acq.rejectedNonSedanOrOwn && !s53Acq.glassReflectionBlocked && !yachtVetoWaterAheadNow && !(glassReflectionVetoSec > 0.0 && corridor.hasR && corridor.maxRoad9 < 0.08 && (Number(obs.vehFrac) || 0) < 0.09)) {
          const dipTarget = findRoadEdgeDepthDip(obs, corridor, { dipMinDelta: o.dipMinDelta });
          if (dipTarget && !isBlockedByPostBailoutLockoutShared(obs, dipTarget) && !targetMatchesOwnCarDir(dipTarget) && !isSuppressedWaterYacht(dipTarget) && !isSuppressedGlassTarget(dipTarget)) {
            track.dipStreak += 1;
            if (track.dipStreak >= o.dipConfirmTicks) {
              track.dipStreak = 0;
              lockOrUpdateTrack(dipTarget, dtProbe, 1.0);
              phase = "approach_flank";
              continue;
            }
          } else if (
            !dipTarget && (
              (obs.vehFrac !== undefined && Number(obs.vehFrac) >= o.acquireVehFracMin) ||
              (obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= o.acquireVehFracMin * 0.72)
            )
          ) {
            // Estimate target azimuth FIRST so own-car / yacht / glass vetoes run BEFORE locking (E313 Gate #55)!
            let minIdx = 4;
            let minD = 2.0;
            for (let bi = 1; bi <= 7; bi++) {
              if (corridor.D[bi] < minD) {
                minD = corridor.D[bi];
                minIdx = bi;
              }
            }
            const asym = clamp((corridor.hood[0] - corridor.hood[2]) * 0.45, -0.28, 0.28);
            const estCx = minD < 0.72
              ? clamp(0.50 + 0.50 * CORRIDOR_X[minIdx], 0.14, 0.86)
              : clamp(0.50 + asym, 0.22, 0.78);
            const vf = Math.max(Number(obs.vehFrac) || 0, Number(obs.lowerCenterVehFrac) || 0);
            const estW = clamp(Math.sqrt(vf * 1.15), 0.10, 0.42);
            const estH = clamp(estW * 0.75, 0.08, 0.34);
            const semTarget = {
              cx: estCx,
              cy: 0.58,
              w: estW,
              h: estH,
              area: estW * estH,
              conf: clamp(0.42 + vf * 1.5, 0.42, 0.78),
              box: [round4(estCx), 0.58, round4(estW), round4(estH), round4(clamp(0.42 + vf * 1.5, 0.42, 0.78))],
              source: "semantic_veh_frac",
            };
            const semBlockedByFailedCar = Boolean(
              isBlockedByPostBailoutLockoutShared(obs, null) ||
              isBlacklistedTarget(semTarget) ||
              isCarPosBlacklisted(2.0, 0.0) ||
              (s53Acq && s53Acq.parkedTarget && isBlacklistedTarget(s53Acq.parkedTarget)) ||
              (Number(globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__) || 0) > 0
            );
            if (!semBlockedByFailedCar && !targetMatchesOwnCarDir(semTarget) && !isSuppressedWaterYacht(semTarget) && !isSuppressedGlassTarget(semTarget)) {
              track.dipStreak += 1;
              if (track.dipStreak >= o.dipConfirmTicks) {
                track.dipStreak = 0;
                lockOrUpdateTrack(semTarget, dtProbe, 1.0);
                phase = "approach_flank";
                continue;
              }
            } else {
              track.dipStreak = 0;
            }
          } else {
            track.dipStreak = 0;
          }
        }

        if (acquireSec >= o.acquireMaxSec && reacquires === 0 && totalElapsed >= o.acquireMaxSec && !s53Acq.onlyFastPassBy && !s53Acq.rejectedNonSedanOrOwn) {
          // Relax vehicle confidence slightly after full corridor sweep if a faint vehicle is visible
          const faintVeh = parseNearestVeh(obs, o.maintainConfMin);
          if (faintVeh && !isBlockedByPostBailoutLockoutShared(obs, faintVeh) && !targetMatchesOwnCarDir(faintVeh) && !isSuppressedWaterYacht(faintVeh) && !isSuppressedGlassTarget(faintVeh)) {
            track.dipStreak = 0;
            lockOrUpdateTrack(faintVeh, dtProbe, 1.0);
            phase = "approach_flank";
            continue;
          }
        }
        } // end !acqLockBlockedByScanOrRepel

        const guide = computeCorridorSearchGuidance(corridor, sweepDir);
        // Pit Stop 34 (#603 Fix B — pedestrian mall / courtyard anti-orbiting):
        // When live sensors confirm ZERO cars (`vehFrac < 0.02`) AND ZERO asphalt road (`maxRoad9 < 0.12`)
        // for >= 6.0s inside acquire_target, stop spinning rx=±0.42 in tight circles and walk straight down
        // the deepest open horizon depth bin until road/cars appear!
        const acqVehCheck = (obs && obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0) ? Number(obs.vehFrac) : -1.0;
        const r9Check = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
        let maxRCheck = -1.0;
        if (r9Check) {
          maxRCheck = 0.0;
          for (let ri = 0; ri < 9; ri++) {
            const rv = Number(r9Check[ri]) || 0.0;
            if (rv > maxRCheck) maxRCheck = rv;
          }
        }
        const inZeroCarCourtyard = acqVehCheck >= 0 && acqVehCheck < 0.02 && maxRCheck >= 0 && maxRCheck < 0.12;
        if (inZeroCarCourtyard) {
          courtyardNoRoadSec += dtProbe;
        } else if (acqVehCheck >= 0.05 || maxRCheck >= 0.22) {
          courtyardNoRoadSec = 0.0;
        }

        if (sweepPhaseSec >= o.sweepHalfPeriodSec) {
          sweepDir = -sweepDir;
          sweepPhaseSec = 0.0;
        } else if (Math.abs(guide.rightMass - guide.leftMass) >= 0.30 && sweepPhaseSec < 0.35) {
          sweepDir = guide.panSign;
        }

        const targetRx = clamp(sweepDir * o.acquirePanRx, -o.maxCamRx, o.maxCamRx);
        const smoothPanRx = round4(clamp(0.55 * targetRx + 0.45 * prevRx, -o.maxCamRx, o.maxCamRx));
        prevRx = smoothPanRx;

        let walkLy;
        let walkLx;
        let outRx = smoothPanRx;
        let outButtons = [];
        let outTag = "pos:lock_acquire_target";
        let outBevTarget = null;
        const bevAcq = readObsBevLock(obs);
        const bevGridAcq = extractBevGridForFrontier(bevAcq);
        const hasLive3dBevAcq = Boolean(bevAcq && (bevAcq.bev3dVoxelActive === true || bevGridAcq !== null));
        const pubFrontier = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
        const bevAcqClearOk = Boolean(
          !bevAcq || (
            (!Number.isFinite(Number(bevAcq.bestFwdClearM)) || Number(bevAcq.bestFwdClearM) >= 2.2) &&
            (!Array.isArray(bevAcq.fwdArcClearM) || bevAcq.fwdArcClearM.length < 7 || Math.max(...bevAcq.fwdArcClearM.map((v) => Number(v) || 0.0)) >= 2.2)
          )
        );
        if (acquireUnstickLeftSec > 0.0) {
          walkLx = round4(clamp(sweepDir * 0.75, -0.80, 0.80));
          walkLy = 0.55; // step back & pivot away from wall/pillar
          outRx = round4(clamp(sweepDir * 0.42, -0.44, 0.44));
          frontierGoal = null;
        } else if (courtyardNoRoadSec >= 6.0 && guide.centerClear && bevAcqClearOk) {
          // Deepest-corridor straight breakout out of pedestrian mall / courtyard (zero radar oscillation!)
          let deepIdx = 4;
          let deepVal = -1.0;
          for (let di = 0; di < 9; di++) {
            const dv = corridor.D[di];
            if (dv > deepVal) { deepVal = dv; deepIdx = di; }
          }
          const xDeep = CORRIDOR_X[deepIdx];
          walkLy = -0.95;
          walkLx = round4(clamp(xDeep * 0.70, -0.75, 0.75));
          outRx = round4(clamp(xDeep * 0.32, -0.35, 0.35));
          outButtons = ["cross"];
          outTag = "pos:courtyard_exit_sprint";
          frontierGoal = null;
        } else if (guide.centerClear) {
          // FSM v230n (#2605 #1 — Commit to Locked Goal, Stop Target Jumping!):
          // Once a frontier waypoint is selected, world-dead-reckon & HOLD that exact waypoint for `9.0s`
          // until Jason reaches `<= 3.0m`, hits a real hard obstacle (`clearM < 1.8m` sustained `>= 0.25s`),
          // or locks a confirmed sellable car — NEVER re-pick a new waypoint every `2.8s` mid-walk!
          if (pubFrontier && typeof pubFrontier.selectFrontierWaypoint === "function") {
            const rawFrontHardBlocked = Boolean(
              frontierGoal && frontierGoal.active && bevAcq &&
              Number.isFinite(Number(bevAcq.bestFwdClearM)) && Number(bevAcq.bestFwdClearM) < 1.8
            );
            if (rawFrontHardBlocked) frontierBlockedSec += dtProbe;
            else frontierBlockedSec = 0.0;
            const curFrontBlocked = Boolean(rawFrontHardBlocked && (frontierBlockedSec + 1e-6) >= 0.25);
            const needReplan = Boolean(
              !frontierGoal ||
              !frontierGoal.active ||
              frontierGoal.distM <= 3.0 ||
              frontierAgeSec >= 9.0 ||
              curFrontBlocked
            );
            if (needReplan) {
              const nextWp = pubFrontier.selectFrontierWaypoint(bevGridAcq, obs, corridor, { prevGoal: frontierGoal });
              if (nextWp && nextWp.active) {
                frontierGoal = nextWp;
                frontierAgeSec = 0.0;
                frontierBlockedSec = 0.0;
                frontierReplans++;
              }
            }
          }
          if (frontierGoal && frontierGoal.active) {
            outBevTarget = publishLockTargetBeacon({
              active: true,
              fwdM: frontierGoal.fwdM,
              latM: frontierGoal.latM,
              kind: "waypoint",
              label: frontierGoal.label || ("Frontier " + Math.round(frontierGoal.distM) + "m"),
            });
          }
          if (hasLive3dBevAcq && frontierGoal && frontierGoal.active) {
            const fBear = Math.atan2(frontierGoal.latM, frontierGoal.fwdM);
            const bevFwdClrNow = (bevAcq && Number.isFinite(Number(bevAcq.bestFwdClearM)))
              ? Number(bevAcq.bestFwdClearM)
              : 9.0;
            const enterPivotBackout = Boolean(
              frontierGoal.fwdM < 1.5 ||
              Math.abs(fBear) > 1.15 ||
              bevFwdClrNow < 2.2
            );
            const exitPivotBackout = Boolean(
              frontierGoal.fwdM >= 1.5 &&
              Math.abs(fBear) <= 0.85 &&
              bevFwdClrNow >= 2.2
            );
            if (enterPivotBackout) frontierPivotActive = true;
            else if (exitPivotBackout) frontierPivotActive = false;
            if (frontierPivotActive) {
              const pivSign = Math.abs(frontierGoal.latM) >= 0.15
                ? (frontierGoal.latM >= 0 ? 1.0 : -1.0)
                : (fBear >= 0 ? 1.0 : -1.0);
              walkLy = (frontierGoal.fwdM < 0 || bevFwdClrNow < 1.8) ? 0.35 : 0.0;
              walkLx = round4(pivSign * 0.75);
              outRx = round4(pivSign * 0.42);
              frontierPrevRx = outRx;
              prevRx = outRx;
              outButtons = [];
              outTag = "pos:lock_frontier_explore";
            } else {
              walkLy = -0.95;
              walkLx = round4(clamp((fBear / 0.85) * 0.65, -0.70, 0.70));
              // Active look-around while running: 1.4s align toward frontier -> 1.2s smooth L/R peripheral sweep (`|rx| <= 0.43`, 0 K6!)
              if (frontierLookPhaseSec < 1.4) {
                const alignRx = clamp(fBear * 0.55, -0.43, 0.43);
                outRx = round4(clamp(0.55 * alignRx + 0.45 * frontierPrevRx, -0.43, 0.43));
              } else {
                const sweepTargetRx = frontierLookDir * 0.42;
                outRx = round4(clamp(0.55 * sweepTargetRx + 0.45 * frontierPrevRx, -0.43, 0.43));
              }
              frontierPrevRx = outRx;
              prevRx = outRx;
              outButtons = ["cross"];
              outTag = "pos:lock_frontier_explore";
            }
          } else {
            frontierPivotActive = false;
            walkLy = o.acquireWalkLy;
            walkLx = round4(clamp(guide.xStar * 0.55, -0.45, 0.45));
          }
        } else {
          // Facing wall/pillar in dark garage: NEVER freeze at lx=0, ly=0! Pivot smoothly toward open side!
          const uL = corridor.hood[0];
          const uC = corridor.hood[1];
          const uR = corridor.hood[2];
          const openSign = Math.abs(uR - uL) >= 0.04 ? (uR >= uL ? 1.0 : -1.0) : sweepDir;
          walkLx = round4(clamp(openSign * 0.72, -0.78, 0.78));
          walkLy = uC < 0.22 ? 0.35 : -0.35;
          outRx = round4(clamp(openSign * 0.42, -0.44, 0.44));
          frontierGoal = null;
          frontierPivotActive = false;
          outBevTarget = null;
          publishLockTargetBeacon(null);
        }

        // Stage-5.3 Fast Pass-By Caution & Pit Stop 78 (#818 c01..c04 Highway Overpass Walk-Off Guard):
        // Track sustained fast-traffic-only / no-parked-car highway exposure (`fastTrafficOnlySec`).
        // After `>= 25s` (highwayExitAfterSec) with fast traffic and no parked car, bias walking toward the
        // curb / ramp exit edge (`corridorRoad9` outer shoulder) instead of standing in freeway lanes!
        const hasFastHighwayCars = Boolean(
          s53Acq.onlyFastPassBy ||
          (obs.traffic && typeof obs.traffic === "object" && !s53Acq.target && Array.isArray(obs.traffic.cars) && obs.traffic.cars.some(function (car) {
            return car && !car.isParked && Math.abs(Number(car.relVx) || 0) >= 0.015;
          }))
        );
        if (hasFastHighwayCars || (obs.traffic && typeof obs.traffic === "object" && !s53Acq.target)) {
          fastTrafficOnlySec += dtProbe;
        } else {
          fastTrafficOnlySec = 0.0;
        }
        // FSM v225l (#2375 P1 #3 — E296 c07..c09 100s carless freight railroad track march cure!):
        // When `lock_acquire_target` sees `cars == 0` for `>= 15.0s` while off-street (`minimapGeo.roadAhead < 0.15`
        // OR bare center track `centerVisRoad < 0.15` alongside a paved side street `max(left,right) >= 0.35`),
        // bias walking steering smoothly toward the nearest paved street (`roadLeft`/`roadRight` or `corridorRoad9`)!
        const acqCarsArr = (obs.traffic && Array.isArray(obs.traffic.cars)) ? obs.traffic.cars : null;
        const zeroCarsOnTracks = Boolean(
          (acqCarsArr !== null && acqCarsArr.length === 0) ||
          (acqCarsArr === null && acqVehCheck >= 0 && acqVehCheck < 0.01)
        );
        const mgAcqTrack = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const roadAheadTrack = (mgAcqTrack && Number.isFinite(Number(mgAcqTrack.roadAhead))) ? Number(mgAcqTrack.roadAhead) : 1.0;
        const roadLeftTrack = (mgAcqTrack && Number.isFinite(Number(mgAcqTrack.roadLeft))) ? Number(mgAcqTrack.roadLeft) : null;
        const roadRightTrack = (mgAcqTrack && Number.isFinite(Number(mgAcqTrack.roadRight))) ? Number(mgAcqTrack.roadRight) : null;
        const leftVisRoadTrk = (corridor.R[0] + corridor.R[1] + corridor.R[2]) / 3.0;
        const centerVisRoadTrk = (corridor.R[3] + corridor.R[4] + corridor.R[5]) / 3.0;
        const rightVisRoadTrk = (corridor.R[6] + corridor.R[7] + corridor.R[8]) / 3.0;
        const sidePavedStreetNearby = Boolean(
          (roadLeftTrack !== null && roadLeftTrack >= 0.15) ||
          (roadRightTrack !== null && roadRightTrack >= 0.15) ||
          Math.max(leftVisRoadTrk, rightVisRoadTrk) >= 0.35
        );
        const offPavedStreetTrack = Boolean(
          roadAheadTrack < 0.15 ||
          (centerVisRoadTrk < 0.15 && Math.max(leftVisRoadTrk, rightVisRoadTrk) >= 0.35)
        );
        if (zeroCarsOnTracks && offPavedStreetTrack && sidePavedStreetNearby) {
          noCarRoadBiasSec += dtProbe;
        } else if (!zeroCarsOnTracks) {
          noCarRoadBiasSec = 0.0;
        } else {
          noCarRoadBiasSec = Math.max(0.0, noCarRoadBiasSec - dtProbe * 0.5);
        }
        globalThis.__FSM_NO_CAR_TRACK_SEC__ = noCarRoadBiasSec;
        if (!(ownCarCloseNow || repelOwnCarHoldSec > 0.0)) {
          repelOwnCarActiveSec = Math.max(0.0, repelOwnCarActiveSec - dtProbe * 0.5);
        }
        if (ownCarCloseNow || repelOwnCarHoldSec > 0.0) {
          // Pit Stop 90 (#867) + FSM v232b (#2846 `2a↔1c` ping-pong cure) + FSM v233d P1 #2 (#3230 E365 c05):
          // Commit 1.5s repel hold AWAY from our own registered Red SUV (`personalCarBearing`), clearing `dipStreak`
          // so `repel_own_personal_car` cleanly stamps `1b`; bound low-veh (`< 0.06`) shutter-glint repel to <= 3.0s
          // with 6.0s cooldown so a behind-wall minimap blip can NEVER pin Jason for 20s!
          if (ownCarCloseNow) {
            repelOwnCarSign = pcAcq.bearing >= 0 ? -1.0 : 1.0;
            repelOwnCarHoldSec = Math.max(repelOwnCarHoldSec, 1.5);
          }
          repelOwnCarActiveSec += dtProbe;
          if (repelOwnCarActiveSec >= 3.0 && vfRepelAcq >= 0 && vfRepelAcq < 0.06) {
            repelOwnCarCooldownSec = 6.0;
            repelOwnCarHoldSec = 0.0;
            repelOwnCarActiveSec = 0.0;
          }
          walkLx = round4(repelOwnCarSign * 0.75);
          walkLy = -0.75;
          outRx = round4(repelOwnCarSign * 0.35);
          outButtons = [];
          outTag = "pos:repel_own_personal_car";
          track.dipStreak = 0;
          frontierGoal = null;
          frontierPivotActive = false;
          outBevTarget = null;
          publishLockTargetBeacon(null);
        } else if (noCarRoadBiasSec >= 15.0 && guide.centerClear) {
          let streetBiasSign = 0.0;
          if (roadLeftTrack !== null && roadRightTrack !== null && Math.abs(roadRightTrack - roadLeftTrack) >= 0.10) {
            streetBiasSign = roadRightTrack > roadLeftTrack ? 1.0 : -1.0;
          } else if (roadLeftTrack !== null && roadLeftTrack >= 0.15) {
            streetBiasSign = -1.0;
          } else if (roadRightTrack !== null && roadRightTrack >= 0.15) {
            streetBiasSign = 1.0;
          } else if (Math.abs(rightVisRoadTrk - leftVisRoadTrk) >= 0.20) {
            streetBiasSign = rightVisRoadTrk > leftVisRoadTrk ? 1.0 : -1.0;
          } else if (mgAcqTrack && Number.isFinite(Number(mgAcqTrack.landBearing)) && Math.abs(Number(mgAcqTrack.landBearing)) >= 0.12) {
            streetBiasSign = Number(mgAcqTrack.landBearing) >= 0 ? 1.0 : -1.0;
          }
          if (streetBiasSign !== 0.0) {
            walkLx = round4(clamp(streetBiasSign * 0.62, -0.75, 0.75));
            walkLy = -0.85;
            outRx = round4(clamp(streetBiasSign * 0.30, -0.40, 0.40));
            outButtons = [];
            outTag = "pos:lock_acquire_target";
            outBevTarget = null;
            publishLockTargetBeacon(null);
          }
        } else if (fastTrafficOnlySec >= o.highwayExitAfterSec && guide.centerClear) {
          const leftCurbR = corridor.R[0] + corridor.R[1];
          const rightCurbR = corridor.R[7] + corridor.R[8];
          const curbExitSign = rightCurbR >= leftCurbR ? 1.0 : -1.0;
          walkLx = round4(clamp(curbExitSign * 0.55, -0.75, 0.75));
          walkLy = -0.65;
          outRx = round4(clamp(curbExitSign * 0.28, -0.42, 0.42));
          outButtons = [];
          outTag = "pos:highway_ramp_curb_exit";
          outBevTarget = null;
          publishLockTargetBeacon(null);
        } else if (s53Acq.onlyFastPassBy && walkLy < -0.25) {
          walkLy = -0.25;
          outButtons = [];
          outTag = "pos:lock_acquire_target";
        }

        // Stage-5.2 + Pit Stop 70 (#791) + v184 (E214 c17 waterfront park seawall drop-in cure!):
        // NEVER walk forward (`ly < 0`) during on-foot search when `waterAhead >= 0.30`! Step backward (`+0.50`) at >=0.50,
        // pivot strictly in place (`0.0`) at 0.30..0.50, and hold a 2.2s `waterEdgeMemorySec` across dark-lawn `landConf=0`
        // flickers so Jason completes his inland pivot instead of walking straight over the seawall!
        const C_geoAcq = globalThis.__FSM_DRIVING_CORE__;
        const geoAcq = (C_geoAcq && typeof C_geoAcq.readMinimapGeoShield === "function") ? C_geoAcq.readMinimapGeoShield(obs) : null;
        if (geoAcq) {
          if (geoAcq.waterAhead >= 0.30) {
            waterCliffBackoutLatched = true;
            waterEdgeMemorySec = 2.2;
            lastWaterEdgeSafeSign = geoAcq.safeSign;
          } else if (geoAcq.waterAhead < 0.20) {
            waterCliffBackoutLatched = false;
            if (geoAcq.roadAhead >= 0.20) waterEdgeMemorySec = 0.0;
            else waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          } else {
            waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          }
        } else {
          waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          if (waterEdgeMemorySec <= 0.0) waterCliffBackoutLatched = false;
        }
        if (geoAcq && (geoAcq.cliffActive || geoAcq.waterAhead >= 0.30 || waterCliffBackoutLatched)) {
          walkLx = round4(geoAcq.waterAhead >= 0.30 ? clamp(geoAcq.safeSign * 0.85, -0.85, 0.85) : geoAcq.cliffLx);
          walkLy = round4(geoAcq.waterAhead >= 0.50 ? 0.50 : (geoAcq.waterAhead >= 0.30 || waterCliffBackoutLatched ? Math.max(0.0, geoAcq.cliffLy) : geoAcq.cliffLy));
          outRx = round4(geoAcq.cliffRx);
          outButtons = [];
          if (outTag === "pos:lock_frontier_explore") outTag = "pos:lock_acquire_target";
          frontierGoal = null;
          frontierPivotActive = false;
          outBevTarget = null;
          publishLockTargetBeacon(null);
        } else if (!geoAcq && waterEdgeMemorySec > 0.0) {
          walkLx = round4(lastWaterEdgeSafeSign * 0.85);
          walkLy = 0.0;
          outRx = round4(lastWaterEdgeSafeSign * 0.42);
          outButtons = [];
          if (outTag === "pos:lock_frontier_explore") outTag = "pos:lock_acquire_target";
          frontierGoal = null;
          frontierPivotActive = false;
          outBevTarget = null;
          publishLockTargetBeacon(null);
        }

        if (outTag === "pos:lock_frontier_explore") {
          frontierLockHysteresisSec = Math.max(frontierLockHysteresisSec, 0.55);
        }
        const force1bPost3fAcq = Boolean(require1bScanTicks > 0 || require1bScanSec > 1e-6 || (curHfsmAcq && curHfsmAcq.code === "3f"));
        if (force1bPost3fAcq) {
          outTag = "pos:lock_acquire_target";
        }
        const acqHfsm = globalThis.__FSM_HFSM__;
        const acqHfsmCode = force1bPost3fAcq
          ? "1b"
          : ((
              outTag === "pos:lock_frontier_explore" ||
              outTag === "pos:courtyard_exit_sprint" ||
              outTag === "pos:highway_ramp_curb_exit"
            ) ? "1d" : ((outTag !== "pos:repel_own_personal_car" && track.dipStreak > 0) ? "1c" : "1b"));
        const acqYieldAct = {
          lx: walkLx,
          ly: round4(walkLy),
          rx: outRx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: outButtons,
          stage: "on_foot",
          tag: outTag,
        };
        if (acqHfsm && typeof acqHfsm.stamp === "function") acqHfsm.stamp(acqYieldAct, acqHfsmCode);
        if (outBevTarget) acqYieldAct.bevTarget = outBevTarget;
        const acqBevPath = publishLockApproachPath(outBevTarget, walkLx, bevGridAcq, 10);
        if (acqBevPath) acqYieldAct.bevPath = acqBevPath;
        yield acqYieldAct;
        const dt = stepDt(ctx.obs);
        if (acqHfsmCode === "1b") {
          if (require1bScanTicks > 0) require1bScanTicks--;
          if (require1bScanSec > 0.0) require1bScanSec = Math.max(0.0, require1bScanSec - dt);
        }
        totalElapsed += dt;
        acquireSec += dt;
        sweepPhaseSec += dt;
        deadReckonSpatialLists(ctx.obs || obs, walkLy, outRx, dt, 0.0, true);
        // Rolling-horizon waypoint dead-reckoning + look-around cycle advance while running
        if (frontierGoal && frontierGoal.active) {
          frontierAgeSec += dt;
          frontierLookPhaseSec += dt;
          if (frontierLookPhaseSec >= 2.6) {
            frontierLookPhaseSec = 0.0;
            frontierLookDir = -frontierLookDir;
          }
          const runStepM = (walkLy <= -0.5) ? ((outButtons.indexOf("cross") >= 0 ? 4.2 : 2.6) * dt) : 0.0;
          const dYawF = outRx * 1.35 * dt;
          const cosY = Math.cos(-dYawF);
          const sinY = Math.sin(-dYawF);
          const shiftedFwd = frontierGoal.fwdM - runStepM;
          const shiftedLat = frontierGoal.latM;
          frontierGoal.fwdM = round4(shiftedFwd * cosY - shiftedLat * sinY);
          frontierGoal.latM = round4(shiftedFwd * sinY + shiftedLat * cosY);
          frontierGoal.distM = round4(Math.hypot(Math.max(0.0, frontierGoal.fwdM), frontierGoal.latM));
          if (frontierGoal.fwdM <= 1.0) frontierGoal.distM = 0.0;
        }

        const acqMotion = Number((ctx.obs && ctx.obs.motion) || 0);
        // v176-onfoot-canopy-marina-alcove-cure (#1479 E206 c12 60s 3-sided concrete alcove breakout):
        // When `lock_acquire_target` persists >= 4.0s facing enclosed concrete alcove depth (`rawD4 < 0.32 &&
        // vehFrac < 0.01 && max(upperHoodLCR) <= 0.58`), execute a clean 2.4s 180° turnaround breakout
        // (`pos:alcove_uturn_escape`, K6-clean) instead of wall-hugging for 60s!
        const curObsAlc = ctx.obs || obs || {};
        const corrAlcNow = readCorridor9(curObsAlc);
        const uhMaxAlc = Math.max(corrAlcNow.hood[0], corrAlcNow.hood[1], corrAlcNow.hood[2]);
        const hasVfAlc = curObsAlc.vehFrac !== undefined && curObsAlc.vehFrac !== null && Number.isFinite(Number(curObsAlc.vehFrac));
        const vfAlc = hasVfAlc ? Number(curObsAlc.vehFrac) : 1.0;
        if (corrAlcNow.rawD4 < 0.32 && vfAlc < 0.01 && uhMaxAlc <= 0.62 && !track.locked) {
          alcoveTrapSec += dt;
          if ((alcoveTrapSec + 1e-6) >= 4.0) {
            alcoveTrapSec = 0.0;
            const aSign = alcoveTurnSign;
            alcoveTurnSign = -alcoveTurnSign;
            let alt = 0.0;
            while (alt < 2.4 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              const cAlc = readCorridor9(ctx.obs);
              const C_geoAlc = globalThis.__FSM_DRIVING_CORE__;
              const geoAlc = (C_geoAlc && typeof C_geoAlc.readMinimapGeoShield === "function") ? C_geoAlc.readMinimapGeoShield(ctx.obs) : null;
              let aLx, aLy, aRx;
              let aBtns = [];
              if (geoAlc && (geoAlc.cliffActive || geoAlc.waterAhead >= 0.35)) {
                aLx = round4(geoAlc.cliffLx);
                aLy = round4(Math.max(0.0, geoAlc.cliffLy));
                aRx = round4(geoAlc.cliffRx);
              } else if (alt < 1.1 - 1e-6) {
                aLx = round4(0.85 * aSign);
                aLy = 0.75;
                aRx = round4(0.45 * aSign);
              } else {
                let dBestI = 4, dBestV = -1;
                for (let di = 0; di < 9; di++) {
                  if (cAlc.D[di] > dBestV) { dBestV = cAlc.D[di]; dBestI = di; }
                }
                const xAlc = CORRIDOR_X[dBestI];
                aLx = round4(clamp(xAlc * 0.75, -0.80, 0.80));
                aLy = cAlc.rawD4 >= 0.36 ? -0.95 : -0.35;
                aRx = round4(clamp(xAlc * 0.38, -0.42, 0.42));
                if (cAlc.rawD4 >= 0.45) aBtns = ["cross"];
              }
              yield {
                lx: aLx, ly: aLy, rx: aRx, ry: 0, r2: 0, l2: 0,
                buttons: aBtns, stage: "on_foot", tag: "pos:alcove_uturn_escape",
              };
              const adt = stepDt(ctx.obs);
              alt += adt;
              totalElapsed += adt;
              if (cAlc.rawD4 >= 0.55 && Math.max(cAlc.hood[0], cAlc.hood[1], cAlc.hood[2]) >= 0.70 && alt >= 1.5 - 1e-6) break;
            }
            continue;
          }
        } else if (corrAlcNow.rawD4 >= 0.42 || vfAlc >= 0.03 || uhMaxAlc >= 0.68) {
          alcoveTrapSec = 0.0;
        }
        // v179-flicker-debounce-and-garage-wall-cure (#1506 E209 c07/c08 180s underground concrete parking garage wall-pin!):
        // Flat textureless concrete garage walls fool DepthAnything into `cd9[4]=0.60..0.84` (bypassing `rawD4 < 0.32`!),
        // while `rawFrameDiff < 0.05` + `vehFrac < 0.03` + (`motion < 1.0` || `flow < 0.016`) prove Jason is face-pinned!
        // After >= 1.5s, abort forward wall-walk and yaw 135°..180° out along open corridor (`pos:garage_wall_pin_uturn`)!
        const hasRfdWall = curObsAlc.rawFrameDiff !== undefined && curObsAlc.rawFrameDiff !== null && Number.isFinite(Number(curObsAlc.rawFrameDiff));
        const rfdWall = hasRfdWall ? Number(curObsAlc.rawFrameDiff) : 99.0;
        const motWall = Number(curObsAlc.motionEma !== undefined && curObsAlc.motionEma !== null ? curObsAlc.motionEma : curObsAlc.motion) || 0.0;
        const hasFlowWall = curObsAlc.flowMagMean !== undefined && curObsAlc.flowMagMean !== null && Number.isFinite(Number(curObsAlc.flowMagMean));
        const flowWall = hasFlowWall ? Number(curObsAlc.flowMagMean) : 99.0;
        const flatGarageWallPinnedNow = Boolean(
          Math.abs(walkLy) >= 0.30 &&
          !track.locked &&
          hasRfdWall &&
          rfdWall < 0.05 &&
          vfAlc < 0.03 &&
          (motWall < 1.0 || (hasFlowWall && flowWall < 0.016)) &&
          (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) < 1.2
        );
        if (flatGarageWallPinnedNow) {
          flatWallPinSec += dt;
          if ((flatWallPinSec + 1e-6) >= 1.5) {
            flatWallPinSec = 0.0;
            const gSign = flatWallTurnSign;
            flatWallTurnSign = -flatWallTurnSign;
            const pivotMaxSec = (flatWallPinCycleIdx % 3 === 0) ? 1.1 : 0.65;
            flatWallPinCycleIdx++;
            globalThis.__PATIO_WALL_PIN_COUNT__ = (Number(globalThis.__PATIO_WALL_PIN_COUNT__) || 0) + 1;
            let pivotDone = false;
            let gwt = 0.0;
            while (gwt < 2.2 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              const cGw = readCorridor9(ctx.obs);
              const C_geoGw = globalThis.__FSM_DRIVING_CORE__;
              const geoGw = (C_geoGw && typeof C_geoGw.readMinimapGeoShield === "function") ? C_geoGw.readMinimapGeoShield(ctx.obs) : null;
              if (!pivotDone && (gwt + 1e-6) >= 0.35) {
                const c3MinGw = Math.min(Number(cGw.D[3]) || 0, Number(cGw.D[4]) || 0, Number(cGw.D[5]) || 0);
                const c3AvgGw = ((Number(cGw.D[3]) || 0) + (Number(cGw.D[4]) || 0) + (Number(cGw.D[5]) || 0)) / 3.0;
                const c3RoadGw = Math.max(Number(cGw.R[3]) || 0, Number(cGw.R[4]) || 0, Number(cGw.R[5]) || 0);
                const uCGw = Number(cGw.hood[1]) || 0.0;
                const openHallwayGw = Boolean(
                  (c3MinGw >= 0.55 && c3AvgGw >= 0.65 && uCGw >= 0.55) ||
                  (geoGw && geoGw.roadAhead >= 0.15 && geoGw.waterAhead < 0.20 && uCGw >= 0.45) ||
                  (c3RoadGw >= 0.30 && uCGw >= 0.45)
                );
                if (openHallwayGw || (gwt + 1e-6) >= pivotMaxSec) {
                  pivotDone = true;
                }
              }
              let gLx, gLy, gRx;
              let gBtns = [];
              const mgGw = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
              const sirenGw = Boolean(mgGw && (Number(mgGw.waterAhead) || 0) >= 0.85 && (Number(mgGw.waterLeft) || 0) >= 0.85 && (Number(mgGw.waterRight) || 0) >= 0.85 && (Number(ctx.obs && ctx.obs.waterFrac) || 0) < 0.08);
              const nearWaterGw = Boolean(
                mgGw && !sirenGw && (Number(mgGw.landConf) || 0) >= 0.30 &&
                ((Number(mgGw.waterAhead) || 0) >= 0.15 || (Number(mgGw.waterLeft) || 0) >= 0.25 || (Number(mgGw.waterRight) || 0) >= 0.25)
              );
              if (geoGw && (geoGw.cliffActive || geoGw.waterAhead >= 0.35)) {
                gLx = round4(geoGw.cliffLx);
                gLy = round4(Math.max(0.0, geoGw.cliffLy));
                gRx = round4(geoGw.cliffRx);
              } else if (!pivotDone) {
                const effSignGw = nearWaterGw
                  ? (Math.abs(Number(mgGw.landBearing) || 0) >= 0.15 ? ((Number(mgGw.landBearing) || 0) >= 0 ? 1.0 : -1.0) : ((Number(mgGw.waterLeft) || 0) >= (Number(mgGw.waterRight) || 0) ? 1.0 : -1.0))
                  : gSign;
                gLx = round4(0.85 * effSignGw);
                gLy = nearWaterGw ? 0.0 : 0.70;
                gRx = round4(0.45 * effSignGw);
              } else {
                let dBestGw = 4, dValGw = -1;
                for (let di = 0; di < 9; di++) {
                  const scGw = cGw.D[di] + 0.5 * cGw.R[di];
                  if (scGw > dValGw) { dValGw = scGw; dBestGw = di; }
                }
                const xGw = CORRIDOR_X[dBestGw];
                gLx = round4(clamp(xGw * 0.75, -0.80, 0.80));
                gLy = -0.95;
                gRx = round4(clamp(xGw * 0.38, -0.42, 0.42));
                gBtns = ["cross"];
              }
              yield {
                lx: gLx, ly: gLy, rx: gRx, ry: 0, r2: 0, l2: 0,
                buttons: gBtns, stage: "on_foot", tag: "pos:garage_wall_pin_uturn",
              };
              const gwdt = stepDt(ctx.obs);
              gwt += gwdt;
              totalElapsed += gwdt;
              const gwRfd = Number((ctx.obs && ctx.obs.rawFrameDiff) || 0);
              const gwMot = Number((ctx.obs && (ctx.obs.motionEma !== undefined ? ctx.obs.motionEma : ctx.obs.motion)) || 0);
              if (hasOpenSightSellableSedanForInterrupt(ctx.obs, cGw)) break;
              if (gwt >= 1.5 - 1e-6 && gwRfd >= 0.25 && gwMot >= 2.0) break;
            }
            continue;
          }
        } else if (vfAlc >= 0.06 || (rfdWall >= 0.25 && motWall >= 2.2)) {
          flatWallPinSec = 0.0;
        } else if (rfdWall >= 0.12) {
          flatWallPinSec = Math.max(0.0, flatWallPinSec - dt * 1.5);
        }
        if (checkSirenImmuneGlassWallPin(curObsAlc, walkLy, dt)) {
          yield* runSirenImmuneGarageWallPinUturn();
          continue;
        }
        if (checkOnFootBevWallPin(curObsAlc, walkLy, walkLx, corrAlcNow, dt)) {
          yield* runOnFootBevPinBreakout(curObsAlc, corrAlcNow);
          continue;
        }
        // Pit Stop 6 Fix: Also accumulate balcony/railing frozen timer across `acquire_target` <-> `approach_flank`
        // flickers when pushing forward (`walkLy <= -0.35`) with frozen `upperHoodLCR` and small `vehFrac < 0.14`!
        const acqVehFrac = Number((ctx.obs && ctx.obs.vehFrac) || 0);
        const tryingToClearWall = walkLy <= -0.35 || (corridor.hood[1] < 0.30 && acqVehFrac < 0.04);
        if (tryingToClearWall && acqVehFrac < 0.14 && acquireUnstickLeftSec <= 0.0) {
          const auL = corridor.hood[0];
          const auC = corridor.hood[1];
          const auR = corridor.hood[2];
          if (!approachHoodAnchor) {
            approachHoodAnchor = [auL, auC, auR];
            frozenApproachSec = 0.0;
          } else {
            const acqDrift = (Math.abs(auL - approachHoodAnchor[0]) + Math.abs(auC - approachHoodAnchor[1]) + Math.abs(auR - approachHoodAnchor[2])) / 3.0;
            if (acqDrift >= 0.085) {
              approachHoodAnchor = [auL, auC, auR];
              frozenApproachSec = 0.0;
            } else {
              frozenApproachSec += dt;
              const tallWallNosePin = auC < 0.30 && acqVehFrac < 0.04;
              const needFrozenWallSec = tallWallNosePin ? 2.0 : 4.5;
              if (frozenApproachSec >= needFrozenWallSec) {
                frozenApproachSec = 0.0;
                approachHoodAnchor = null;
                railingVaultAttempts++;
                let vaultFailedTallWall = false;
                // Pit Stop 25 (#562): NEVER vault a waterfront railing when NO asphalt road lies ahead (`maxRoad9 < 0.12`)
                // AND open sky/water horizon lies beyond (`maxHood >= 0.60` or `s1 === "in_water"`)!
                const r9Acq = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9 ? ctx.obs.corridorRoad9 : null;
                let maxRAcq = 0.0;
                if (r9Acq) {
                  for (let ri = 0; ri < 9; ri++) {
                    const rv = Number(r9Acq[ri]) || 0;
                    if (rv > maxRAcq) maxRAcq = rv;
                  }
                }
                const mzVaultAcq = globalThis.__FSM_MOUSE_MAZE__;
                const bevVaultBlockedAcq = Boolean(mzVaultAcq && typeof mzVaultAcq.canSafelyVaultFence === "function" && !mzVaultAcq.canSafelyVaultFence(ctx.obs));
                const waterfrontDropAcq = (ctx.obs && ctx.obs.s1 === "in_water" && !isOnFootOrFakeTealWallObs(ctx.obs)) || isMinimapWaterfrontVaultCliff(ctx.obs) || (Boolean(r9Acq) && maxRAcq < 0.12 && Math.max(auL, auC, auR) >= 0.60);
                if (waterfrontDropAcq || bevVaultBlockedAcq) {
                  vaultFailedTallWall = true;
                }
                if (railingVaultAttempts === 1 && !waterfrontDropAcq && !bevVaultBlockedAcq) {
                  // Pit Stop 107b (#930 Direct User Teaching: 「要跨過一般障礙物，按下 X 就可以了。」):
                  // Crisp 0.22s `cross` vault tap (`ly=-0.95`, `stage="on_foot"`, 0 K6 masks) over planters/low walls/railings!
                  const preVaultHood = [auL, auC, auR];
                  let vt = 0.0;
                  while (vt < 0.22 && totalElapsed < o.timeoutSec) {
                    yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:lock_vault_railing_cross" };
                    const vdt = stepDt(ctx.obs);
                    vt += vdt;
                    totalElapsed += vdt;
                  }
                  vt = 0.0;
                  let postVaultMoved = false;
                  let lastVaultC = preVaultHood[1];
                  while (vt < 0.70 && totalElapsed < o.timeoutSec) {
                    yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: vt < 0.22 ? ["cross"] : [], stage: "on_foot", tag: "pos:lock_vault_railing_step" };
                    const vdt = stepDt(ctx.obs);
                    vt += vdt;
                    totalElapsed += vdt;
                    const vObs = ctx.obs || {};
                    const vHood = Array.isArray(vObs.upperHoodLCR) && vObs.upperHoodLCR.length >= 3 ? vObs.upperHoodLCR : preVaultHood;
                    lastVaultC = Number(vHood[1]);
                    const vDrift = (Math.abs(Number(vHood[0]) - preVaultHood[0]) + Math.abs(lastVaultC - preVaultHood[1]) + Math.abs(Number(vHood[2]) - preVaultHood[2])) / 3.0;
                    if (Number(vObs.motion || 0) >= 1.5 || vDrift >= 0.09 || lastVaultC >= preVaultHood[1] + 0.12) {
                      postVaultMoved = true;
                    }
                  }
                  // Pit Stop 18 (#527 e18_end_frame.jpg): If vaulting a tall 3m solid wall (uC < 0.35) yields no clearance/progress,
                  // immediately transition to pos:railing_uturn_escape (180° turnaround) instead of waiting another 4.5s!
                  if (!postVaultMoved && (preVaultHood[1] < 0.35 || lastVaultC < 0.35)) {
                    vaultFailedTallWall = true;
                  }
                }
                if (railingVaultAttempts >= 2 || vaultFailedTallWall) {
                  const escSign = waterfrontDropAcq
                    ? pickWaterfrontBackoutSign(ctx.obs, (railingVaultAttempts % 2 === 0) ? 1.0 : -1.0)
                    : ((railingVaultAttempts % 2 === 0) ? 1.0 : -1.0);
                  let bt = 0.0;
                  let rlSkyFixTotalSec = 0.0;
                  let rlSkyFixActive = false;
                  while (bt < 3.50 && totalElapsed < o.timeoutSec) {
                    const rlPitchNow = readUnifiedSkyPitchDeg(ctx.obs);
                    if (Number.isFinite(rlPitchNow) && rlPitchNow >= 10.0) rlSkyFixActive = true;
                    else if (!Number.isFinite(rlPitchNow) || rlPitchNow < 5.0) rlSkyFixActive = false;
                    if (rlSkyFixActive && rlSkyFixTotalSec < 1.20) {
                      globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
                      const rlSkyAct = { lx: 0, ly: 0, rx: 0, ry: 0.55, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:relevel_sky_camera_down" };
                      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(rlSkyAct, "1b");
                      yield rlSkyAct;
                      const bdtS = stepDt(ctx.obs);
                      bt += bdtS;
                      rlSkyFixTotalSec += bdtS;
                      totalElapsed += bdtS;
                      continue;
                    }
                    yield { lx: round4(0.85 * escSign), ly: 1.0, rx: round4(0.45 * escSign), ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:railing_uturn_escape" };
                    const bdt = stepDt(ctx.obs);
                    bt += bdt;
                    totalElapsed += bdt;
                    // v191 (E222 c18@707): Stop rotating once the camera actually locks onto real minimap street road
                    // (`roadAhead >= 0.15, waterAhead < 0.20, uC >= 0.45`) instead of spinning past it back into bleachers!
                    const mgRl = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                    const hRl = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3 ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
                    const bevRl = readObsBevLock(ctx.obs);
                    const hasBfcRl = Boolean(bevRl && bevRl.bestFwdClearM !== undefined && bevRl.bestFwdClearM !== null && Number.isFinite(Number(bevRl.bestFwdClearM)));
                    const fsRl = (bevRl && bevRl.frontStaticMax !== undefined && bevRl.frontStaticMax !== null && Number.isFinite(Number(bevRl.frontStaticMax)))
                      ? Number(bevRl.frontStaticMax) : 0.0;
                    const bevStillBlockedRl = Boolean(
                      (hasBfcRl && Number(bevRl.bestFwdClearM) <= 1.25) ||
                      fsRl >= 0.55 ||
                      (bevRl && bevRl.cmdArcBlocked === true)
                    );
                    const minUturnBt = bevStillBlockedRl ? 1.60 : 0.80;
                    if (bt >= minUturnBt && mgRl && (Number(mgRl.landConf) || 0) >= 0.35 && (Number(mgRl.roadAhead) || 0) >= 0.15 && (Number(mgRl.waterAhead) || 0) < 0.20 && Number(hRl[1]) >= 0.45) {
                      break;
                    }
                  }
                  return {
                    ok: false,
                    reason: "railing_trap_escaped",
                    escapedRailing: true,
                    finalVehBox: track.lastBox,
                    stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec), railingVaultAttempts: railingVaultAttempts },
                  };
                }
              }
            }
          }
        }
        if (acquireUnstickLeftSec > 0.0) {
          acquireUnstickLeftSec = Math.max(0.0, acquireUnstickLeftSec - dt);
          acquireStuckSec = 0.0;
        } else if (acqMotion < 0.22) {
          acquireStuckSec += dt;
          if (acquireStuckSec >= 2.0) {
            acquireUnstickLeftSec = 1.2;
            acquireStuckSec = 0.0;
            sweepDir = -sweepDir;
          }
        } else {
          acquireStuckSec = 0.0;
        }
        // Pit Stop 140 (#1037 v124-pit140): Under swaying tree canopies, raw motion stays 0.19..0.90 while
        // seated stationary in a car (`minimapDiff < 0.45 && flowMagMean < 0.018` + GPS/egoCar hint)!
        const hasMmAcq = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const hasFlowAcq = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const seatedHintAcq = Boolean(
          (obs.route && obs.route.active === true && Number(obs.minimapGpsConf || 0) >= 0.22) ||
          (obs.traffic && obs.traffic.egoCarVisible === true && Number(obs.traffic.egoCarCoverage || 0) >= 0.22)
        );
        const deadFlatAcq = Boolean(
          acqMotion < 0.10 ||
          (hasMmAcq && hasFlowAcq && seatedHintAcq && Number(obs.minimapDiff) < 0.45 && Number(obs.flowMagMean) < 0.018)
        );
        const realMoveAcq = (hasMmAcq && hasFlowAcq && seatedHintAcq)
          ? (Number(obs.minimapDiff) >= 1.2 || Number(obs.flowMagMean) >= 0.025)
          : (acqMotion >= 0.25);
        if ((Math.abs(walkLy) >= 0.30 || Math.abs(walkLx) >= 0.40) && deadFlatAcq) {
          zeroMotionWalkSec += dt;
          if (zeroMotionWalkSec >= 5.0 && obs.s1 !== "menu") {
            return {
              ok: false,
              reason: "suspected_seated_in_vehicle",
              suspectedInVehicle: true,
              finalVehBox: track.lastBox,
              stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
            };
          }
        } else if (realMoveAcq) {
          zeroMotionWalkSec = 0.0;
        }
        if (updateFrozenSeatedWalk(ctx.obs || obs, walkLy, outRx, corridor, dt)) {
          return {
            ok: false,
            reason: "suspected_seated_in_vehicle",
            suspectedInVehicle: true,
            finalVehBox: track.lastBox,
            stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
          };
        }
        continue;
      }

      // ---------------------------------------------------------------------
      // Phase 2: approach_flank (FSM v230j: World-Anchored Sticky Car Lock!)
      // ---------------------------------------------------------------------
      if (phase === "approach_flank") {
        globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
        const s53App = parseStage53ParkedCar(obs);
        const C_pcAppPre = globalThis.__FSM_DRIVING_CORE__;
        const pcAppPre = (C_pcAppPre && typeof C_pcAppPre.readPersonalCarMinimap === "function") ? C_pcAppPre.readPersonalCarMinimap(obs) : null;
        const ownCarCloseApp = Boolean(pcAppPre && pcAppPre.visible && pcAppPre.distNorm < 0.38);
        const isCandOwnCarApp = (cand) => {
          if (!ownCarCloseApp || !cand) return false;
          const bC = clamp((Number(cand.cx) - 0.50) * 2.0, -1.0, 1.0);
          return Math.abs(bC - pcAppPre.bearing) < 0.45;
        };
        const mgAppRec = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const appWA = mgAppRec ? (Number(mgAppRec.waterAhead) || 0.0) : 0.0;
        const appWL = mgAppRec ? (Number(mgAppRec.waterLeft) || 0.0) : 0.0;
        const appWR = mgAppRec ? (Number(mgAppRec.waterRight) || 0.0) : 0.0;
        const appWSum = appWA + appWL + appWR;
        const appWConf = mgAppRec ? (Number(mgAppRec.landConf) || 0.0) : 0.0;
        const yachtVetoAppNow = Boolean(
          mgAppRec &&
          appWConf >= 0.25 &&
          !(appWA >= 0.95 && appWL >= 0.95 && appWR >= 0.90) &&
          (Number(obs.vehFrac) || 0) < 0.20 &&
          Number(obs.qteCls) !== 1 && (
            (Number(globalThis.__MARINA_YACHT_VETO_SEC__) > 0 && (appWA >= 0.10 || appWSum >= 0.20)) ||
            (appWSum >= 0.45 && appWA >= 0.22)
          )
        );
        const isSuppressedWaterYachtApp = (cand) => Boolean(yachtVetoAppNow && cand && (Number(cand.area) || 0) < 0.18);
        const isZeroRoadGlassApp = Boolean(
          corridor.hasR &&
          corridor.maxRoad9 < 0.08 &&
          (obs.roadFrac === undefined || obs.roadFrac === null || Number(obs.roadFrac) < 0.08) &&
          (obs.vehFrac !== undefined && obs.vehFrac !== null && Number(obs.vehFrac) < 0.09)
        );
        const isSuppressedGlassTargetApp = (cand) => Boolean(
          cand &&
          (Number(cand.area) || 0) < 0.08 && (
            (glassReflectionVetoSec > 0.0 && corridor.hasR && corridor.maxRoad9 < 0.08 && (Number(obs.vehFrac) || 0) < 0.09) ||
            isZeroRoadGlassApp
          )
        );
        const canRecordRememberedApp = Boolean(
          !s53App.rejectedNonSedanOrOwn &&
          !s53App.onlyFastPassBy &&
          !s53App.glassReflectionBlocked &&
          !isZeroRoadGlassApp
        );
        const allCandsApp = [];
        const isBlacklistedApp = (cand) => {
          if (!cand) return false;
          if (isBlockedByPostBailoutLockoutShared(obs, cand)) return true;
          const pC = estimateCandidateWorldPos(cand);
          return isCarPosBlacklisted(pC.fwdM, pC.latM);
        };
        if (Array.isArray(s53App.candidates) && s53App.candidates.length > 0) {
          if (canRecordRememberedApp) {
            recordRememberedCarCandidates(s53App.candidates, isCandOwnCarApp, isSuppressedWaterYachtApp, isSuppressedGlassTargetApp);
          }
          for (let ciA = 0; ciA < s53App.candidates.length; ciA++) {
            const cA = s53App.candidates[ciA];
            if (cA && !isCandOwnCarApp(cA) && !isBlacklistedApp(cA)) allCandsApp.push(cA);
          }
        } else if (s53App.target && !isCandOwnCarApp(s53App.target) && !isBlacklistedApp(s53App.target)) {
          if (canRecordRememberedApp) {
            recordRememberedCarCandidates([s53App.target], isCandOwnCarApp, isSuppressedWaterYachtApp, isSuppressedGlassTargetApp);
          }
          allCandsApp.push(s53App.target);
        }
        const nvApp = (s53App.onlyFastPassBy || s53App.rejectedNonSedanOrOwn || s53App.glassReflectionBlocked)
          ? null
          : parseNearestVeh(obs, o.maintainConfMin);
        if (nvApp && !isCandOwnCarApp(nvApp) && !isBlacklistedApp(nvApp)) allCandsApp.push(nvApp);
        const dipCont = (o.enableDepthDipLock && track.source === "road_depth_dip" && !s53App.onlyFastPassBy && !s53App.rejectedNonSedanOrOwn)
          ? findRoadEdgeDepthDip(obs, corridor, { dipMinDelta: o.dipMinDelta * 0.85 })
          : null;
        if (dipCont && Math.abs(dipCont.cx - track.emaCx) <= 0.24 && !isCandOwnCarApp(dipCont) && !isBlacklistedApp(dipCont)) {
          allCandsApp.push(dipCont);
        }

        const matchedSticky = (track.stickyCarActive && track.stickyCarTtlSec > 0)
          ? associateStickyCarCandidate(allCandsApp)
          : (allCandsApp.length > 0 ? allCandsApp[0] : null);

        if (matchedSticky) {
          lockOrUpdateTrack(matchedSticky, dtProbe, o.emaAlpha);
        } else {
          if (track.dropoutSec === 0.0) {
            track.dropoutCount += 1;
          }
          track.dropoutSec += dtProbe;
          track.stickyCarDropoutSec += dtProbe;
          track.stickyCarTtlSec = Math.max(0.0, track.stickyCarTtlSec - dtProbe);
          track.emaVelCx *= 0.65;
          if (track.stickyCarActive) {
            const predCxNow = predictedStickyCx();
            track.emaCx = clamp(0.70 * track.emaCx + 0.30 * predCxNow, 0.04, 0.96);
          }
          if (s53App.onlyFastPassBy && (Number(obs.vehFrac) || 0) < 0.04) {
            track.stickyCarFastGoneSec += dtProbe;
          } else {
            track.stickyCarFastGoneSec = Math.max(0.0, track.stickyCarFastGoneSec - dtProbe * 2.0);
          }
          const vehFracHold = (obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0.07) ||
            (obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0.05);
          const stickyExpireSec = (c.dropoutHoldSec !== undefined)
            ? o.dropoutHoldSec
            : (track.stickyCarActive ? 4.5 : o.dropoutHoldSec);
          const stickyLostNow = Boolean(
            track.stickyCarFastGoneSec >= 0.80 ||
            ((track.dropoutSec > stickyExpireSec || (track.stickyCarActive && track.stickyCarTtlSec <= 0.0)) && !vehFracHold)
          );
          // FSM v232k (#2990 E341 P0 #3 — Prune & Blacklist Phantom `Remembered Car` Wall Targets):
          // Whenever `track.source === "remembered_car"` has `vf < 0.015 && nCars === 0` (excluding tiny `area < 0.015`
          // wall-vent blobs) for `>= 2.5s` OR `wallPinZeroMotion === true` fires while approaching it, immediately
          // prune & blacklist (`radiusM: 5.5, ttlSec: 30.0`) and return to `acquire_target`!
          const isRemTargetApp = Boolean(
            track.source === "remembered_car" ||
            (track.stickyCarActive && track.stickyCarLabel === "Remembered Car")
          );
          const vfRemApp = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac)))
            ? Number(obs.vehFrac) : -1.0;
          const trRemApp = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
          const hasValidCarRemApp = Boolean(
            (s53App && s53App.target) ||
            (trRemApp && Array.isArray(trRemApp.cars) && trRemApp.cars.some((cR) => {
              if (!cR || typeof cR !== "object") return false;
              const aR = Number(cR.area) || ((Number(cR.w) || 0) * (Number(cR.h !== undefined ? cR.h : cR.heightFrac) || 0));
              return aR >= 0.015 && !isDisallowedSedanTarget(cR, obs);
            }))
          );
          const bevRemPin = readObsBevLock(obs);
          const wallPinRemNow = Boolean(bevRemPin && bevRemPin.wallPinZeroMotion === true);
          if (isRemTargetApp && ((vfRemApp >= 0.0 && vfRemApp < 0.015 && !hasValidCarRemApp) || wallPinRemNow)) {
            phantomRememberedZeroVehSec += dtProbe;
            if (wallPinRemNow || (phantomRememberedZeroVehSec + 1e-6) >= 2.5) {
              blacklistCarPos(track.stickyCarFwdM, track.stickyCarLatM, 30.0, 5.5);
              phantomRememberedZeroVehSec = 0.0;
              track.locked = false;
              clearStickyCar();
              track.dropoutSec = 0.0;
              track.holdTicks = 0;
              track.dipStreak = 0;
              snagStuckSec = 0.0;
              snagEscapeLeftSec = 0.0;
              publishLockTargetBeacon(null);
              publishLockApproachPath(null);
              phase = "acquire_target";
              continue;
            }
          } else {
            phantomRememberedZeroVehSec = 0.0;
          }
          if (stickyLostNow) {
            if (track.stickyCarActive || track.source === "remembered_car") {
              pruneRememberedCarNear(track.stickyCarFwdM, track.stickyCarLatM, 4.5);
            }
            track.locked = false;
            clearStickyCar();
            track.dropoutSec = 0.0;
            track.dipStreak = 0;
            snagStuckSec = 0.0;
            snagEscapeLeftSec = 0.0;
            if (reacquires < o.maxReacquires) {
              reacquires += 1;
              sweepDir = track.emaCx >= 0.50 ? 1.0 : -1.0;
              sweepPhaseSec = 0.0;
              phase = "acquire_target";
              continue;
            }
            return {
              ok: false,
              reason: "target_lost",
              finalVehBox: track.lastBox,
              trackedTarget: {
                source: track.source,
                emaCx: round4(track.emaCx),
                emaCy: round4(track.emaCy),
                emaArea: round4(track.emaArea),
                peakConf: round4(track.peakConf),
                dropoutCount: track.dropoutCount,
              },
              stats: {
                elapsedSec: round3(totalElapsed),
                acquireSec: round3(acquireSec),
                approachSec: round3(approachSec),
                sidestepTicks: sidestepTicks,
                reacquires: reacquires,
              },
            };
          }
        }

        const snagActive = snagEscapeLeftSec > 0.0;
        // Pit Stop 90 (#867/#868): If locked target is aligned with our own cyan-green personal car (< 0.38)
        // OR Stage-5.6.1 classifies it as non-sedan/own-Red-SUV (and no valid sedan matched), unlock immediately & repel away!
        const pcApp = pcAppPre;
        if (pcApp && pcApp.visible && pcApp.distNorm < 0.35) {
          globalThis.__PERSONAL_CAR_NEAR_BEFORE_BOARD_TS__ = (typeof Date !== "undefined" && Date.now) ? Date.now() : 1;
          globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 30;
        }
        const lockedBearApp = clamp((Number(track.emaCx) - 0.50) * 2.0, -1.0, 1.0);
        if (
          (!matchedSticky && s53App.rejectedNonSedanOrOwn) ||
          (pcApp && pcApp.visible && pcApp.distNorm < 0.38 && Math.abs(lockedBearApp - pcApp.bearing) < 0.45)
        ) {
          if (track.stickyCarActive || track.source === "remembered_car") {
            pruneRememberedCarNear(track.stickyCarFwdM, track.stickyCarLatM, 4.5);
          }
          track.locked = false;
          clearStickyCar();
          track.holdTicks = 0;
          publishLockTargetBeacon(null);
          publishLockApproachPath(null);
          phase = "acquire_target";
          continue;
        }
        const ctrl = computeApproachServoControl(obs, corridor, track, o, prevRx, snagActive);
        // FSM v230o (#2641 Red-Team P1 #1B) + FSM v232c (#2864 `1a↔2a` & `2a↔2b` `0.60s` commit dwell):
        // When locked onto a passed-by/recalled car BEHIND Jason (`stickyCarFwdM < -0.5`) and not yet visible in front,
        // pivot cleanly IN PLACE (`ly = 0.0`, `|lx| = 0.78`, `|rx| = 0.45`). Debounce brief FOV-edge dropouts (`0.25s`)
        // during `2a`/`2b` commit dwell and hold `1a` for `0.45s` once entered so `1a↔2a` NEVER chatters!
        if (recalled1aHoldSec > 0.0) recalled1aHoldSec = Math.max(0.0, recalled1aHoldSec - dtProbe);
        if (aim2aCommitDwellSec > 0.0) aim2aCommitDwellSec = Math.max(0.0, aim2aCommitDwellSec - dtProbe);
        if (post2aCenterDwellSec > 0.0) post2aCenterDwellSec = Math.max(0.0, post2aCenterDwellSec - dtProbe);
        const rawRecalledBehindNow = Boolean(!matchedSticky && track.stickyCarActive && Number(track.stickyCarFwdM) < -0.5 && !snagActive);
        if (rawRecalledBehindNow) {
          recalledBehindDropoutSec += dtProbe;
        } else {
          recalledBehindDropoutSec = 0.0;
        }
        const in2aOrPostCenterDwell = Boolean(aim2aActive || aim2aCommitDwellSec > 0.0 || post2aCenterDwellSec > 0.0);
        const needBehindDropoutSec = in2aOrPostCenterDwell ? 0.25 : 0.0;
        const cleanFrontMatchNow = Boolean(matchedSticky && Math.abs(track.emaCx - 0.50) <= 0.18);
        const recalledBehindNow = Boolean(
          (rawRecalledBehindNow && (recalled1aHoldSec > 0.0 || (recalledBehindDropoutSec + 1e-6) >= needBehindDropoutSec)) ||
          (recalled1aHoldSec > 0.0 && !cleanFrontMatchNow && track.stickyCarActive && Number(track.stickyCarFwdM) < 0.2 && !snagActive)
        );
        if (recalledBehindNow) {
          if (rawRecalledBehindNow && recalled1aHoldSec <= 0.0) {
            recalled1aHoldSec = 0.45;
          }
          aim2aActive = false;
          aim2aCommitDwellSec = 0.0;
          const lBehind = Number(track.stickyCarLatM) || 0.0;
          const behindTurnSign = Math.abs(lBehind) >= 0.08 ? (lBehind >= 0 ? 1.0 : -1.0) : (sweepDir >= 0 ? 1.0 : -1.0);
          ctrl.lx = round4(behindTurnSign * 0.78);
          ctrl.ly = 0.0;
          ctrl.rx = round4(clamp(behindTurnSign * 0.45, -o.maxCamRx, o.maxCamRx));
          ctrl.sidestepping = false;
        }
        // Stage-5.2 + Pit Stop 70 (#791) + v184 (E214 c17 f=1864..2014 dark-lawn landConf=0 seawall sprint-off cure!):
        // Latch on `waterAhead >= 0.45` OR waterfront park `waterAhead >= 0.30 && roadAhead <= 0.18` (strictly preserving
        // `pos:marina_yacht_inland_turn` when `waterAhead = 0.30 && roadAhead >= 0.20`!), and bridge brief dark-lawn
        // `landConf=0` dropouts via `waterEdgeMemorySec` so `lock_approach_flank` NEVER sprints `ly=-0.98` off the seawall!
        const C_geoApp = globalThis.__FSM_DRIVING_CORE__;
        const geoApp = (C_geoApp && typeof C_geoApp.readMinimapGeoShield === "function") ? C_geoApp.readMinimapGeoShield(obs) : null;
        const mgRoadApp = (obs.minimapGeo && Number.isFinite(Number(obs.minimapGeo.roadAhead))) ? Number(obs.minimapGeo.roadAhead) : 1.0;
        if (geoApp) {
          if (geoApp.waterAhead >= 0.45 || (geoApp.waterAhead >= 0.30 && mgRoadApp <= 0.18)) {
            waterCliffBackoutLatched = true;
            waterEdgeMemorySec = 2.2;
            lastWaterEdgeSafeSign = geoApp.safeSign;
          } else if (geoApp.waterAhead < 0.20) {
            waterCliffBackoutLatched = false;
            if (mgRoadApp >= 0.20) waterEdgeMemorySec = 0.0;
            else waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          } else {
            waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          }
        } else {
          waterEdgeMemorySec = Math.max(0.0, waterEdgeMemorySec - dtProbe);
          if (waterEdgeMemorySec <= 0.0) waterCliffBackoutLatched = false;
        }
        if (geoApp && (geoApp.cliffActive || (geoApp.waterAhead >= 0.30 && mgRoadApp <= 0.18) || waterCliffBackoutLatched)) {
          ctrl.lx = round4(geoApp.waterAhead >= 0.30 ? clamp(geoApp.safeSign * 0.85, -0.85, 0.85) : geoApp.cliffLx);
          ctrl.ly = round4(geoApp.waterAhead >= 0.50 ? 0.50 : (geoApp.waterAhead >= 0.30 || waterCliffBackoutLatched ? Math.max(0.0, geoApp.cliffLy) : geoApp.cliffLy));
          ctrl.rx = round4(geoApp.cliffRx);
          // Pit Stop 85 (#842 Fix 1 — Never board canal tour boats when waterAhead>=0.30 && roadAhead<=0.18!):
          if (geoApp.waterAhead >= 0.30 && mgRoadApp <= 0.18) {
            track.locked = false;
            clearStickyCar();
            track.holdTicks = 0;
            ctrl.ly = Math.max(0.0, ctrl.ly);
          }
        } else if (!geoApp && waterEdgeMemorySec > 0.0) {
          track.locked = false;
          clearStickyCar();
          track.holdTicks = 0;
          ctrl.lx = round4(lastWaterEdgeSafeSign * 0.85);
          ctrl.ly = 0.0;
          ctrl.rx = round4(lastWaterEdgeSafeSign * 0.42);
        }

        // FSM v230n (Gate #56 — Vic #2603 Pass-By / Side-Door Auto-Stop & Body-Pivot to Face Car Door!):
        // When walking close beside a valid parked sellable car (`dist <= 4.0m` or `area >= 0.06` or `vehFrac >= 0.14`,
        // off-center `|emaCx - 0.50| >= 0.16`, strictly EXCLUDING own Red SUV, commercial trucks, water cliffs,
        // glass alcoves, and post-reject/same-spot cooldowns): STOP forward pass-by (`ly = 0.0`) and actively pivot
        // BOTH body (`lx = ±0.72`) AND camera (`rx = ±0.44`, strictly K6 on_foot <= 0.45!) toward the door (`<= 1.4s`),
        // exiting early the instant `|emaCx - 0.50| <= 0.12` or door prompt appears -> clean step-in (`ly = -0.55`)!
        if (passByTurnCooldownSec > 0.0) {
          passByTurnCooldownSec = Math.max(0.0, passByTurnCooldownSec - dtProbe);
        }
        if (passByStepInLeftSec > 0.0) {
          passByStepInLeftSec = Math.max(0.0, passByStepInLeftSec - dtProbe);
        }
        const appWaterBlockedNow = Boolean(
          (geoApp && (geoApp.cliffActive || geoApp.waterAhead >= 0.30)) ||
          waterCliffBackoutLatched ||
          waterEdgeMemorySec > 0.0 ||
          marinaPierActive
        );
        const appGlassBlockedNow = Boolean(
          (glassReflectionVetoSec > 0.0 && corridor.hasR && corridor.maxRoad9 < 0.08) ||
          (corridor.hasR && corridor.maxRoad9 < 0.08 && (Number(obs.vehFrac) || 0) < 0.16)
        );
        const appCooldownBlockedNow = Boolean(
          (Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0 ||
          (Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) || 0) > 0
        );
        const appValidSellableSource = Boolean(
          track.locked &&
          !s53App.rejectedNonSedanOrOwn &&
          !s53App.onlyFastPassBy &&
          !s53App.glassReflectionBlocked &&
          (track.source === "stage53_parked_car" || track.source === "nearest_veh")
        );
        const appVfNow = (obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac))) ? Number(obs.vehFrac) : 0.0;
        const appStickyDistM = track.stickyCarActive
          ? Math.hypot(Number(track.stickyCarFwdM) || 0.0, Number(track.stickyCarLatM) || 0.0) : 99.0;
        const appStickyCloseNow = Boolean(
          track.stickyCarActive &&
          track.dropoutSec < 0.25 &&
          Number(track.stickyCarFwdM) >= 0.0 &&
          Number(track.stickyCarFwdM) <= 4.0 &&
          Math.abs(Number(track.stickyCarLatM)) <= 3.5
        );
        const hasExplicitDist = Boolean(matchedSticky && Number.isFinite(Number(matchedSticky.dist)));
        const appPkDistM = hasExplicitDist
          ? (2.0 + clamp(Number(matchedSticky.dist), 0.0, 1.0) * 20.0)
          : 99.0;
        const appObsPctDistM = (obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true && Number.isFinite(Number(obs.traffic.parkedCarTarget.dist)))
          ? (2.0 + clamp(Number(obs.traffic.parkedCarTarget.dist), 0.0, 1.0) * 20.0)
          : 99.0;
        // FSM v232e (#2894 E334 P1 #4 — Eliminate `2a↔2c` `LOOP_ALERT=133` at `7..18m` away!):
        // Never trigger `pos:lock_turn_face_door` (`2c`) when explicit target distance (`pkDistM` / `obsPctDistM` / `stickyDistM`)
        // confirms the car is still `> 5.0m` away (and `emaArea < 0.085`), hold `2c` across `<= 0.35s` single-frame dropouts
        // with `0.50s` minimum dwell, and ALWAYS arm `0.65s` cooldown on EVERY exit from `passByTurnActive`!
        const appExplicitFarCarNow = Boolean(
          track.emaArea < 0.085 && (
            (hasExplicitDist && appPkDistM > 5.0) ||
            (appObsPctDistM < 90.0 && appObsPctDistM > 5.0) ||
            (track.stickyCarActive && appStickyDistM > 5.5)
          )
        );
        const appCloseBesideCar = Boolean(
          !appExplicitFarCarNow && (
            appStickyCloseNow ||
            (hasExplicitDist
              ? (appPkDistM <= 4.5 || track.emaArea >= 0.085)
              : (track.emaArea >= 0.075 || (track.emaArea >= 0.055 && appVfNow >= 0.16)))
          )
        );
        const appCxErr = track.emaCx - 0.50;
        const appAbsCxErr = Math.abs(appCxErr);
        const appDoorPromptLive = Boolean(Number(obs.qteCls) === 1 || lastDoorSigScore >= o.doorPromptThresh);
        const appPassBySafe = Boolean(
          appValidSellableSource &&
          !appWaterBlockedNow &&
          !appGlassBlockedNow &&
          !appCooldownBlockedNow &&
          !snagActive &&
          !appDoorPromptLive
        );
        if (passByTurnActive) {
          if (appCloseBesideCar) passByCloseDropoutSec = 0.0;
          else passByCloseDropoutSec += dtProbe;
        } else {
          passByCloseDropoutSec = 0.0;
        }
        const passByHoldBridgeOk = Boolean(
          passByTurnActive &&
          appPassBySafe &&
          !appExplicitFarCarNow &&
          (appCloseBesideCar || passByCloseDropoutSec < 0.35) &&
          appAbsCxErr > 0.12 &&
          passByTurnSec < 1.40
        );
        let emitPassByTurnNow = false;
        if (
          passByHoldBridgeOk ||
          (!passByTurnActive && appPassBySafe && appCloseBesideCar && passByTurnCooldownSec <= 0.0 && appAbsCxErr >= 0.16)
        ) {
          passByTurnActive = true;
          emitPassByTurnNow = true;
          const pbSign = appCxErr >= 0.0 ? 1.0 : -1.0;
          ctrl.lx = round4(pbSign * 0.72);
          ctrl.ly = 0.0;
          ctrl.rx = round4(clamp(pbSign * 0.44, -0.45, 0.45));
          ctrl.sidestepping = false;
        } else if (passByTurnActive) {
          const hitTimeoutPb = passByTurnSec >= 1.40;
          passByTurnActive = false;
          passByTurnSec = 0.0;
          passByCloseDropoutSec = 0.0;
          if (hitTimeoutPb) {
            passByTurnCooldownSec = Math.max(passByTurnCooldownSec, 2.0);
          } else {
            // Always enforce >= 0.65s re-entry hysteresis on exit so `2a↔2c` can NEVER ping-pong on 30ms detector flicker!
            passByTurnCooldownSec = Math.max(passByTurnCooldownSec, 0.65);
            if (appPassBySafe && appAbsCxErr <= 0.14) {
              passByStepInLeftSec = 0.80;
            }
          }
        }
        if (!emitPassByTurnNow && passByStepInLeftSec > 0.0 && appPassBySafe && !ctrl.sidestepping && appAbsCxErr <= 0.14) {
          ctrl.ly = round4(clamp(Math.min(ctrl.ly, -0.55), -0.60, -0.45));
        }

        // FSM v230o (#2629 #2 + #2627): Active Physical Snag / Pillar Sidestep (`pos:lock_pillar_sidestep`, 1.2s, ZERO square jump!)
        // OR Closed-Loop BEV Topo Detour (`pos:lock_topo_detour`, after >=3.0s zero closing progress)!
        if (pillarSidestepCooldownSec > 0.0) {
          pillarSidestepCooldownSec = Math.max(0.0, pillarSidestepCooldownSec - dtProbe);
        }
        let emitPillarSidestepNow = false;
        let emitTopoDetourNow = false;
        if (!appWaterBlockedNow && !appDoorPromptLive && !hasExplicitDoorOcr(obs)) {
          if (pillarSidestepLeftSec > 0.0) {
            emitPillarSidestepNow = true;
            emitPassByTurnNow = false;
            ctrl.lx = round4(clamp(pillarSidestepSign * 0.92, -0.95, 0.95));
            ctrl.ly = 0.20;
            ctrl.rx = round4(clamp(pillarSidestepSign * 0.28, -0.45, 0.45));
            ctrl.sidestepping = true;
          } else if (!emitPassByTurnNow && topoDetourLeftSec > 0.0) {
            emitTopoDetourNow = true;
            ctrl.lx = round4(clamp(topoDetourSign * 0.85, -0.90, 0.90));
            ctrl.ly = -0.55;
            ctrl.rx = round4(clamp(topoDetourSign * 0.35, -0.45, 0.45));
            ctrl.sidestepping = true;
          }
        } else {
          pillarSidestepLeftSec = 0.0;
          topoDetourLeftSec = 0.0;
        }

        // FSM v232 (#2824) + FSM v232c (#2864 E332) + FSM v232g (#2917 E336 `2a↔2b` hysteresis polish):
        // Enter `2a` when off-center (`> 0.22`, or `> 0.30` during `1.00s` post-center dwell), hold `2a` for
        // `0.60s` commit dwell (early-exit only if dead-centered `<= 0.08` or `!canAim2aNow`), then arm
        // `post2aCenterDwellSec = 1.00` so `2a↔2b` and `1a↔2a` NEVER chatter on noisy detections!
        const canAim2aNow = Boolean(
          track.locked &&
          !recalledBehindNow &&
          !emitPillarSidestepNow &&
          !emitTopoDetourNow &&
          !emitPassByTurnNow &&
          !appDoorPromptLive &&
          !appWaterBlockedNow
        );
        const enter2aThresh = post2aCenterDwellSec > 0.0 ? 0.30 : 0.22;
        if (!canAim2aNow) {
          aim2aActive = false;
          aim2aCommitDwellSec = 0.0;
        } else if (aim2aActive) {
          if (appAbsCxErr <= 0.08 || (appAbsCxErr <= 0.14 && aim2aCommitDwellSec <= 0.0)) {
            aim2aActive = false;
            aim2aCommitDwellSec = 0.0;
            post2aCenterDwellSec = 1.00;
          }
        } else if (appAbsCxErr > enter2aThresh) {
          aim2aActive = true;
          aim2aCommitDwellSec = 0.60;
        }
        const aimCentering2aNow = Boolean(canAim2aNow && aim2aActive);
        if (canAim2aNow && appAbsCxErr > 0.22) {
          const aimSign2a = appCxErr >= 0.0 ? 1.0 : -1.0;
          const aimRx2a = clamp(aimSign2a * Math.max(0.24, Math.min(0.35, appAbsCxErr * 1.05)), -0.35, 0.35);
          ctrl.rx = round4(clamp(aimRx2a, -o.maxCamRx, o.maxCamRx));
        }

        prevRx = ctrl.rx;
        if (ctrl.sidestepping) {
          sidestepTicks += 1;
        }

        frontierGoal = null;
        const appHfsm = globalThis.__FSM_HFSM__;
        const prevHfsmBeforeApp = globalThis.__FSM_HFSM_STATE__;
        // FSM v232d (#2878 E333 P1 `c05 t=7.61s` `3f -> 2b` ironclad barrier) + FSM v232i (#2951 P1 #1B E338 `c07 i=2762`):
        // NEVER emit `2a`/`2b`/`2c` (`pos:lock_sidestep_obstacle` / `pos:lock_approach_flank`) directly from `3f` —
        // enforce BOTH `>= 3` ticks AND `>= 0.15s` of clean `1b` scan so 60Hz FSM & 30fps logs record ZERO `3f -> 2*` edges!
        const prevWas3fApp = Boolean(prevHfsmBeforeApp && prevHfsmBeforeApp.code === "3f");
        if (
          prevWas3fApp ||
          require1bScanTicks > 0 ||
          require1bScanSec > 1e-6 ||
          (Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0) > 0 ||
          (Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0) > 0.0
        ) {
          require1bScanTicks = Math.max(require1bScanTicks, Math.floor(Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0), prevWas3fApp ? 3 : 1);
          require1bScanSec = Math.max(require1bScanSec, Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0, prevWas3fApp ? 0.15 : 0.0);
          globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__ = 0;
          globalThis.__FSM_REQUIRE_1B_SCAN_SEC__ = 0.0;
          phase = "acquire_target";
          track.locked = false;
          clearStickyCar();
          const scan1bAct = {
            lx: 0,
            ly: -0.25,
            rx: round4(clamp(sweepDir * o.acquirePanRx, -o.maxCamRx, o.maxCamRx)),
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:lock_acquire_target",
          };
          if (appHfsm && typeof appHfsm.stamp === "function") appHfsm.stamp(scan1bAct, "1b");
          yield scan1bAct;
          const dt1b = stepDt(ctx.obs);
          totalElapsed += dt1b;
          acquireSec += dt1b;
          if (require1bScanTicks > 0) require1bScanTicks--;
          if (require1bScanSec > 0.0) require1bScanSec = Math.max(0.0, require1bScanSec - dt1b);
          continue;
        }
        const appCarBeacon = track.locked ? publishLockedCarBeacon(obs) : publishLockTargetBeacon(null);
        const appHfsmCode = recalledBehindNow
          ? "1a"
          : (emitPassByTurnNow
            ? "2c"
            : (aimCentering2aNow ? "2a" : "2b"));
        const appYieldAct = {
          lx: ctrl.lx,
          ly: ctrl.ly,
          rx: ctrl.rx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "on_foot",
          tag: emitPillarSidestepNow
            ? "pos:lock_pillar_sidestep"
            : (emitTopoDetourNow
              ? "pos:lock_topo_detour"
              : (emitPassByTurnNow
                ? "pos:lock_turn_face_door"
                : (ctrl.sidestepping ? "pos:lock_sidestep_obstacle" : "pos:lock_approach_flank"))),
        };
        if (appHfsm && typeof appHfsm.stamp === "function") appHfsm.stamp(appYieldAct, appHfsmCode);
        if (appCarBeacon) appYieldAct.bevTarget = appCarBeacon;
        const bevAppObj = obs && ((obs.bev && typeof obs.bev === "object") ? obs.bev : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null));
        const bevGridApp = appCarBeacon ? extractBevGridForFrontier(bevAppObj) : null;
        const appBevPath = publishLockApproachPath(appCarBeacon, ctrl.lx, bevGridApp, 10);
        if (appBevPath) appYieldAct.bevPath = appBevPath;
        yield appYieldAct;

        const dt = stepDt(ctx.obs);
        totalElapsed += dt;
        approachSec += dt;
        if (emitPassByTurnNow) {
          passByTurnSec += dt;
        }
        if (emitPillarSidestepNow) {
          pillarSidestepLeftSec = Math.max(0.0, pillarSidestepLeftSec - dt);
        }
        if (emitTopoDetourNow) {
          topoDetourLeftSec = Math.max(0.0, topoDetourLeftSec - dt);
        }
        predictStickyCarMotion(ctx.obs || obs, ctrl.ly, ctrl.rx, dt);
        deadReckonSpatialLists(ctx.obs || obs, ctrl.ly, ctrl.rx, dt, 0.0, true);

        // FSM v230o (#2629 #2): Unconditional Physical Snag / Pillar Sidestep detection (`minimapDiff < 0.45` >= 0.70s
        // while walking forward without door prompt -> 1.2s back-and-side glide around pole/pillar, 0 square jumps!)
        const curObsSnag = ctx.obs || obs || {};
        const hasMmSnag = curObsSnag.minimapDiff !== undefined && curObsSnag.minimapDiff !== null && Number.isFinite(Number(curObsSnag.minimapDiff));
        const mmSnagVal = hasMmSnag ? Number(curObsSnag.minimapDiff) : 99.0;
        const snagDoorLive = Boolean(Number(curObsSnag.qteCls) === 1 || lastDoorSigScore >= o.doorPromptThresh || hasExplicitDoorOcr(curObsSnag));
        const snagSeatedTrap = Boolean(
          (curObsSnag.route && curObsSnag.route.active === true && Number(curObsSnag.minimapGpsConf || 0) >= 0.22) ||
          (curObsSnag.traffic && curObsSnag.traffic.egoCarVisible === true && Number(curObsSnag.traffic.egoCarCoverage || 0) >= 0.22)
        );
        const hasRfdSn = curObsSnag.rawFrameDiff !== undefined && curObsSnag.rawFrameDiff !== null && Number.isFinite(Number(curObsSnag.rawFrameDiff));
        const rfdSn = hasRfdSn ? Number(curObsSnag.rawFrameDiff) : 99.0;
        const motSn = Number(curObsSnag.motionEma !== undefined && curObsSnag.motionEma !== null ? curObsSnag.motionEma : curObsSnag.motion) || 0.0;
        const isFrozenRigidCamSnag = Boolean(
          (hasRfdSn && rfdSn <= 0.20 && motSn <= 0.45 && mmSnagVal <= 0.15) ||
          (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) >= 0.45
        );
        const isLowRailingNoCarVault = Boolean(
          track.source !== "stage53_parked_car" &&
          track.source !== "nearest_veh" &&
          appVfNow < 0.04 &&
          corridor.hood[1] < 0.30
        );
        if (!emitPillarSidestepNow && !emitPassByTurnNow && !appWaterBlockedNow && !snagDoorLive && !snagSeatedTrap && !isFrozenRigidCamSnag && !isLowRailingNoCarVault && ctrl.ly <= -0.35 && hasMmSnag && mmSnagVal < 0.45) {
          pillarSnagSec += dt;
          if ((pillarSnagSec + 1e-6) >= 0.70 && pillarSidestepCooldownSec <= 0.0) {
            const bevSn = readObsBevLock(curObsSnag);
            const bevR = (bevSn && Number.isFinite(Number(bevSn.rightClearM))) ? Number(bevSn.rightClearM) : NaN;
            const bevL = (bevSn && Number.isFinite(Number(bevSn.leftClearM))) ? Number(bevSn.leftClearM) : NaN;
            let chosenSnSign = 1.0;
            if (Number.isFinite(bevR) && Number.isFinite(bevL) && Math.abs(bevR - bevL) >= 0.40) {
              chosenSnSign = bevR >= bevL ? 1.0 : -1.0;
            } else {
              const rCor = corridor.D[6] + corridor.D[7] + corridor.hood[2];
              const lCor = corridor.D[1] + corridor.D[2] + corridor.hood[0];
              chosenSnSign = (rCor >= lCor) ? 1.0 : -1.0;
            }
            if (pillarSidestepCount >= 1 && pillarSidestepCount % 2 === 1) chosenSnSign = -pillarSidestepSign;
            pillarSidestepSign = chosenSnSign;
            pillarSidestepCount++;
            pillarSidestepLeftSec = 1.20;
            pillarSidestepCooldownSec = 2.80;
            pillarSnagSec = 0.0;
          }
        } else if (hasMmSnag && mmSnagVal >= 0.85) {
          pillarSnagSec = 0.0;
          pillarSidestepCount = 0;
        } else if (snagDoorLive || emitPassByTurnNow) {
          pillarSnagSec = 0.0;
        }

        // FSM v230o (#2627 — Closed-Loop 3-Signal Object-Approach Progress Monitor):
        // Check every `0.5s` while walking toward locked car: (a) 3D distance shrinking >= 0.8m (with real motion),
        // (b) visual expansion (`area >= 1.15x + 0.015` or `vehFrac >= +0.03`), OR (c) target-bin depth closing /
        // door prompt active. If closing -> stay strictly snapped! If ZERO progress >= 3.0s -> BEV topo detour!
        // If STILL zero progress >= 5.5s -> blacklist unreachable car 15s & immediately snap to next reachable car!
        if (track.locked && !emitPassByTurnNow && !appWaterBlockedNow && !snagSeatedTrap && !isFrozenRigidCamSnag && (ctrl.ly <= -0.25 || emitTopoDetourNow || emitPillarSidestepNow)) {
          progressSampleAccumSec += dt;
          if ((progressSampleAccumSec + 1e-6) >= 0.50 || ((noClosingProgressSec + progressSampleAccumSec + 1e-6) >= 5.50)) {
            const sampleDtP = progressSampleAccumSec;
            progressSampleAccumSec = 0.0;
            const curObsP = ctx.obs || obs || {};
            const corrP = readCorridor9(curObsP);
            const hasMmP = curObsP.minimapDiff !== undefined && curObsP.minimapDiff !== null && Number.isFinite(Number(curObsP.minimapDiff));
            const mmP = hasMmP ? Number(curObsP.minimapDiff) : 99.0;
            const curDistP = matchedSticky
              ? estimateCandidateWorldPos(matchedSticky).distM
              : (track.stickyCarActive ? Math.hypot(track.stickyCarFwdM, track.stickyCarLatM) : 99.0);
            const curVfP = (curObsP.vehFrac !== undefined && Number(curObsP.vehFrac) >= 0) ? Number(curObsP.vehFrac) : 0.0;
            const curLvP = (curObsP.lowerCenterVehFrac !== undefined && Number(curObsP.lowerCenterVehFrac) >= 0) ? Number(curObsP.lowerCenterVehFrac) : 0.0;
            const curAreaP = Math.max(track.emaArea, curVfP * 0.55, curLvP * 0.70);
            const binIdxP = clamp(Math.round(((track.emaCx - 0.50) * 2.0) * 4.0 + 4.0), 0, 8);
            const curBinDepthP = (corrP && Array.isArray(corrP.D) && Number.isFinite(Number(corrP.D[binIdxP])))
              ? Number(corrP.D[binIdxP]) : 1.0;
            const sigDistShrink = Boolean(curDistP <= (progressBestDistM - 0.80) && (!hasMmP || mmP >= 0.45));
            const sigVisExpand = Boolean(
              curAreaP >= (progressBestArea * 1.15 + 0.015) ||
              (curVfP > 0 && curVfP >= (progressBestVehFrac + 0.03))
            );
            const sigDepthOrPrompt = Boolean(
              curBinDepthP <= (progressBestBinDepth - 0.06) ||
              Number(curObsP.qteCls) === 1 ||
              lastDoorSigScore >= o.doorPromptThresh ||
              hasExplicitDoorOcr(curObsP)
            );
            if (sigDistShrink || sigVisExpand || sigDepthOrPrompt) {
              if (curDistP < progressBestDistM) progressBestDistM = curDistP;
              if (curAreaP > progressBestArea) progressBestArea = curAreaP;
              if (curVfP > progressBestVehFrac) progressBestVehFrac = curVfP;
              if (curBinDepthP < progressBestBinDepth) progressBestBinDepth = curBinDepthP;
              noClosingProgressSec = 0.0;
              topoDetourLeftSec = 0.0;
              if (track.stickyCarActive) track.stickyCarTtlSec = Math.max(track.stickyCarTtlSec, 4.5);
            } else {
              noClosingProgressSec += sampleDtP;
              if ((noClosingProgressSec + 1e-6) >= 3.0 && (noClosingProgressSec + 1e-6) < 5.5 && topoDetourLeftSec <= 0.0) {
                let chosenDetSign = (track.emaCx >= 0.50 ? -1.0 : 1.0);
                const topoModP = globalThis.__FSM_BEV_TOPO__;
                const bevObjP = readObsBevLock(curObsP);
                const gridP = extractBevGridForFrontier(bevObjP);
                if (gridP && topoModP && typeof topoModP.planBevTopology === "function") {
                  const tResP = topoModP.planBevTopology(gridP, {
                    gpsSteer: clamp((track.emaCx - 0.50) * 2.0, -1.0, 1.0),
                    isPedestrian: true,
                  });
                  if (tResP && tResP.ok && Math.abs(Number(tResP.targetSteer) || 0) >= 0.15) {
                    chosenDetSign = Number(tResP.targetSteer) >= 0 ? 1.0 : -1.0;
                  }
                } else if (bevObjP && Number.isFinite(Number(bevObjP.rightClearM)) && Number.isFinite(Number(bevObjP.leftClearM))) {
                  chosenDetSign = Number(bevObjP.rightClearM) >= Number(bevObjP.leftClearM) ? 1.0 : -1.0;
                }
                topoDetourSign = chosenDetSign;
                topoDetourLeftSec = 2.5;
              } else if ((noClosingProgressSec + 1e-6) >= 5.5) {
                const blFwd = track.stickyCarActive ? track.stickyCarFwdM : estimateCandidateWorldPos({ cx: track.emaCx, area: track.emaArea }).fwdM;
                const blLat = track.stickyCarActive ? track.stickyCarLatM : estimateCandidateWorldPos({ cx: track.emaCx, area: track.emaArea }).latM;
                blacklistCarPos(blFwd, blLat);
                // Check if another reachable non-blacklisted car is immediately available (snap right to it!)
                let nextReachable = null;
                for (let ni = 0; ni < allCandsApp.length; ni++) {
                  const ncA = allCandsApp[ni];
                  if (!ncA) continue;
                  const npA = estimateCandidateWorldPos(ncA);
                  if (!isCarPosBlacklisted(npA.fwdM, npA.latM)) { nextReachable = ncA; break; }
                }
                const remAlt = nextReachable ? null : pickClosestRememberedCar(ownCarCloseApp, pcAppPre);
                const fencedEnclosureEscalatingNow = Boolean(
                  (fencedCarTrapSec + 1e-6) >= 2.0 ||
                  (approachNoGrowthSec + 1e-6) >= 4.0
                );
                if (nextReachable) {
                  track.locked = false;
                  clearStickyCar();
                  track.holdTicks = 0;
                  approachNoGrowthSec = 0.0;
                  fencedCarTrapSec = 0.0;
                  approachPeakSize = 0.0;
                  frozenApproachSec = 0.0;
                  approachHoodAnchor = null;
                  lockOrUpdateTrack(nextReachable, dt, 1.0);
                  seedApproachProgressMonitor(curObsP, corrP, nextReachable);
                  publishLockedCarBeacon(curObsP);
                  continue;
                }
                if (remAlt) {
                  track.locked = false;
                  clearStickyCar();
                  track.holdTicks = 0;
                  approachNoGrowthSec = 0.0;
                  fencedCarTrapSec = 0.0;
                  approachPeakSize = 0.0;
                  frozenApproachSec = 0.0;
                  approachHoodAnchor = null;
                  track.stickyCarActive = true;
                  track.stickyCarFwdM = remAlt.fwdM;
                  track.stickyCarLatM = remAlt.latM;
                  track.stickyCarTtlSec = 6.0;
                  track.stickyCarLabel = remAlt.label || "Remembered Car";
                  track.locked = true;
                  track.source = "remembered_car";
                  track.emaCx = predictedStickyCx();
                  track.emaArea = clamp(Number(remAlt.area) || 0.05, 0.015, 0.40);
                  seedApproachProgressMonitor(curObsP, corrP, null);
                  publishLockedCarBeacon(curObsP);
                  continue;
                }
                // Otherwise let fenced_car_abort_pivot arm patio perimeter escape if enclosed; else acquire_target!
                if (!fencedEnclosureEscalatingNow) {
                  track.locked = false;
                  clearStickyCar();
                  track.holdTicks = 0;
                  publishLockTargetBeacon(null);
                  publishLockApproachPath(null);
                  phase = "acquire_target";
                  continue;
                }
              }
            }
          }
        }

        // v143-pit168 (#1160/#1162 E168 c02..c07): Check universal frozen-body seated-under-canopy BEFORE
        // fenced_car_abort_pivot / wall_hug_pivot_escape so orbiting camera pivots never pre-empt the r2/l2 probe!
        if (updateFrozenSeatedWalk(ctx.obs || obs, ctrl.ly, ctrl.rx, corridor, dt)) {
          return {
            ok: false,
            reason: "suspected_seated_in_vehicle",
            suspectedInVehicle: true,
            finalVehBox: track.lastBox,
            trackedTarget: {
              source: track.source,
              emaCx: round4(track.emaCx),
              emaCy: round4(track.emaCy),
              emaArea: round4(track.emaArea),
              peakConf: round4(track.peakConf),
              dropoutCount: track.dropoutCount,
            },
            stats: {
              elapsedSec: round3(totalElapsed),
              acquireSec: round3(acquireSec),
              approachSec: round3(approachSec),
              sidestepTicks: sidestepTicks,
              reacquires: reacquires,
            },
          };
        }

        // v189-siren-immune-glass-wall-pin-cure (#1612/#1613 E220 c17/c18):
        // Break out of reflective glass lobby / zero-road wall pins even when 1★ siren flashes spoof minimapDiff & motion!
        if (checkSirenImmuneGlassWallPin(ctx.obs || obs, ctrl.ly, dt)) {
          yield* runSirenImmuneGarageWallPinUturn();
          continue;
        }
        const curObsBevApp = ctx.obs || obs || {};
        const corrBevApp = readCorridor9(curObsBevApp);
        if (checkOnFootBevWallPin(curObsBevApp, ctrl.ly, ctrl.lx, corrBevApp, dt)) {
          yield* runOnFootBevPinBreakout(curObsBevApp, corrBevApp);
          continue;
        }

        // Pit Stop 69 (#787) + v147-pit174 (#1191 E174 c01 marina boat-trailer & c04 17.2s chain-link fence pacing!):
        // Pacing sideways along a chain-link/wooden fence or boatyard wall keeps `flowMagMean=0.014..0.025` & `mmd=2.4..6.2`
        // (bypassing zero-flow stall checks!), YET the unreachable target's apparent size (`max(vehFrac, pkArea)`) NEVER
        // grows past `0.10`! Track `approachNoGrowthSec` (reset on `+0.025` size growth or `>= 0.12` close car): after
        // `5.5s` without growing toward docking (or `6.0s` zero-flow fence pin), abort & pivot 90–120° back onto open road!
        const curObsFence = ctx.obs || obs || {};
        const hasFlowFence = curObsFence.flowMagMean !== undefined && curObsFence.flowMagMean !== null && Number.isFinite(Number(curObsFence.flowMagMean));
        const flowFence = hasFlowFence ? Number(curObsFence.flowMagMean) : 99.0;
        const hasMmFence = curObsFence.minimapDiff !== undefined && curObsFence.minimapDiff !== null && Number.isFinite(Number(curObsFence.minimapDiff));
        const mmFence = hasMmFence ? Number(curObsFence.minimapDiff) : 99.0;
        const pilCenterFence = Number(curObsFence.pillarCenterProx) || 0.0;
        const hasStage53TrafficApp = Boolean(curObsFence.traffic && typeof curObsFence.traffic === "object");
        const curVehFracApp = (curObsFence.vehFrac !== undefined && curObsFence.vehFrac !== null && Number.isFinite(Number(curObsFence.vehFrac)))
          ? Number(curObsFence.vehFrac) : -1.0;
        const curPkAreaApp = (hasStage53TrafficApp && curObsFence.traffic.parkedCarTarget && curObsFence.traffic.parkedCarTarget.present === true)
          ? (Number(curObsFence.traffic.parkedCarTarget.area) || 0.0) : 0.0;
        const curAppSize = curVehFracApp >= 0.0
          ? Math.max(curVehFracApp, curPkAreaApp, track.source === "nearest_veh" ? track.emaArea : 0.0)
          : track.emaArea;

        // FSM v233a P1 #2 (#3201 E362 c04 Single Tree-Trunk / Signpost False `fenced_car_abort_pivot` Cure):
        // Normal on-foot walking optical flow in GTA VI is `0.002..0.010 < 0.012` even while jogging down an open
        // sidewalk (`mm=6..36`, `vf=0.16..0.29`). An isolated 1-ray tree trunk/post (`cd9[3]=0.18`) flanked by wide-open
        // rays (`>=0.55` on BOTH left & right, `>=6/9` rays open) while approaching a reachable roadside car (`curAppSize>=0.12`
        // or moving `mm>=3.5 & curAppSize>=0.08`) is NOT a continuous fence barrier! Preserves all real chain-link fence
        // aborts (`curAppSize < 0.08..0.10` unreachable / blocked multi-ray barrier in Pit Stop 69/174/240)!
        let openRaysFence = 0;
        let blockedCenterRaysFence = 0;
        for (let fi = 0; fi < 9; fi++) {
          const dvF = Number(corridor.D[fi]) || 0;
          if (dvF >= 0.55) openRaysFence++;
          if (fi >= 2 && fi <= 6 && dvF < 0.36) blockedCenterRaysFence++;
        }
        const leftFlankOpenFence = Math.max(Number(corridor.D[0]) || 0, Number(corridor.D[1]) || 0, Number(corridor.D[2]) || 0) >= 0.55;
        const rightFlankOpenFence = Math.max(Number(corridor.D[6]) || 0, Number(corridor.D[7]) || 0, Number(corridor.D[8]) || 0) >= 0.55;
        const isolatedSinglePostOpen = Boolean(
          blockedCenterRaysFence <= 1 &&
          leftFlankOpenFence &&
          rightFlankOpenFence &&
          openRaysFence >= 6 &&
          (curAppSize >= 0.12 || (hasMmFence && mmFence >= 3.5 && curAppSize >= 0.08))
        );
        const closeMovingOpenCarApproach = Boolean(
          curAppSize >= 0.14 &&
          hasMmFence && mmFence >= 3.0 &&
          leftFlankOpenFence && rightFlankOpenFence &&
          blockedCenterRaysFence <= 2
        );
        const fencedWallBlocked = !isolatedSinglePostOpen && (pilCenterFence >= 0.55 || corridor.rawD4 < 0.36 || corridor.hood[1] < 0.36);
        const fencedCarStallNow = Boolean(
          !isolatedSinglePostOpen &&
          !closeMovingOpenCarApproach &&
          ctrl.ly <= -0.25 &&
          closeContactStreakSec < 0.04 &&
          (
            (hasFlowFence && flowFence < 0.012) ||
            (hasMmFence && mmFence < 2.0 && fencedWallBlocked)
          )
        );

        // v176-onfoot-canopy-marina-alcove-cure (#1479 E206 c15 60s top-down concrete ledge above white SUV):
        // When `lock_approach_flank` stalls with low `minimapDiff < 1.0` for >= 4.0s on an elevated/top-down view
        // (`max(uh) <= 0.66 || motion < 0.80`) without docking (`curAppSize < 0.12 && qteCls !== 1`), re-level camera
        // pitch cleanly (`qte_lockpick`, `ry = ±0.65`, `pos:ledge_relevel_pitch`) + sidestep/drop-off escape!
        const uhMaxLedge = Math.max(corridor.hood[0], corridor.hood[1], corridor.hood[2]);
        const motLedge = Number(curObsFence.motionEma !== undefined && curObsFence.motionEma !== null ? curObsFence.motionEma : curObsFence.motion) || 0.0;
        if (
          closeContactStreakSec < 0.04 &&
          hasMmFence &&
          mmFence < 1.0 &&
          Number(curObsFence.qteCls) !== 1 &&
          curAppSize < 0.12 &&
          (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) < 1.5 &&
          (uhMaxLedge <= 0.66 || motLedge < 0.80)
        ) {
          ledgeTopDownStallSec += dt;
          if ((ledgeTopDownStallSec + 1e-6) >= 4.0) {
            ledgeTopDownStallSec = 0.0;
            fencedCarTrapSec = 0.0;
            approachNoGrowthSec = 0.0;
            marinaYachtStallSec = 0.0;
            track.locked = false;
            clearStickyCar();
            track.holdTicks = 0;
            phase = "acquire_target";
            const lPitchRy = Number((0.65 * ledgePitchSign).toFixed(2));
            ledgePitchSign = -ledgePitchSign;
            let lpt = 0.0;
            while (lpt < 0.80 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              yield {
                lx: 0, ly: 0, rx: 0, ry: lPitchRy, r2: 0, l2: 0,
                buttons: [], stage: "qte_lockpick", tag: "pos:ledge_relevel_pitch",
              };
              const lpdt = stepDt(ctx.obs);
              lpt += lpdt;
              totalElapsed += lpdt;
            }
            const leftDepthL = corridor.D[0] + corridor.D[1] + corridor.D[2];
            const rightDepthL = corridor.D[6] + corridor.D[7] + corridor.D[8];
            const ledgeEscSign = rightDepthL >= leftDepthL ? 1.0 : -1.0;
            let lst = 0.0;
            while (lst < 1.80 && totalElapsed < o.timeoutSec && ctx.obs && isOnFootOrFakeTealWallObs(ctx.obs)) {
              const C_geoLdg = globalThis.__FSM_DRIVING_CORE__;
              const geoLdg = (C_geoLdg && typeof C_geoLdg.readMinimapGeoShield === "function") ? C_geoLdg.readMinimapGeoShield(ctx.obs) : null;
              const lLx = (geoLdg && (geoLdg.cliffActive || geoLdg.waterAhead >= 0.35)) ? round4(geoLdg.cliffLx) : round4(0.85 * ledgeEscSign);
              const lLy = (geoLdg && (geoLdg.cliffActive || geoLdg.waterAhead >= 0.35)) ? round4(Math.max(0.0, geoLdg.cliffLy)) : 0.45;
              const lRx = (geoLdg && (geoLdg.cliffActive || geoLdg.waterAhead >= 0.35)) ? round4(geoLdg.cliffRx) : round4(0.42 * ledgeEscSign);
              yield {
                lx: lLx, ly: lLy, rx: lRx, ry: 0, r2: 0, l2: 0,
                buttons: [], stage: "on_foot", tag: "pos:ledge_sidestep_escape",
              };
              const lsdt = stepDt(ctx.obs);
              lst += lsdt;
              totalElapsed += lsdt;
            }
            continue;
          }
        } else if (mmFence >= 1.8 || curAppSize >= 0.14) {
          ledgeTopDownStallSec = 0.0;
        }

        // v176-onfoot-canopy-marina-alcove-cure (#1479 E206 c01/c05/c06 4+ min marina boardwalk yacht false lock):
        // When water sits directly ahead on minimap (`waterAhead >= 0.18 && landConf >= 0.25`, immune to 1★ blue flash!)
        // and we are flanking a small/distant water-side yacht (`curAppSize < 0.10 && qteCls !== 1`), reject after 2.0s
        // (or immediately upon fenced_car_abort) and execute an inland 180° turn (`pos:marina_yacht_inland_turn`)!
        const mgYacht = (curObsFence.minimapGeo && typeof curObsFence.minimapGeo === "object") ? curObsFence.minimapGeo : null;
        const yWA = mgYacht ? (Number(mgYacht.waterAhead) || 0.0) : 0.0;
        const yWL = mgYacht ? (Number(mgYacht.waterLeft) || 0.0) : 0.0;
        const yWR = mgYacht ? (Number(mgYacht.waterRight) || 0.0) : 0.0;
        const yConf = mgYacht ? (Number(mgYacht.landConf) || 0.0) : 0.0;
        const yRoad = mgYacht ? (Number(mgYacht.roadAhead) || 0.0) : 0.0;
        const yBear = (mgYacht && Number.isFinite(Number(mgYacht.landBearing))) ? clamp(Number(mgYacht.landBearing), -1.0, 1.0) : 0.0;
        const yWf = (curObsFence.waterFrac !== undefined && curObsFence.waterFrac !== null && Number.isFinite(Number(curObsFence.waterFrac)))
          ? Number(curObsFence.waterFrac) : null;
        const yachtSirenFlashVeto = Boolean(sirenFlashPierSuppressSec > 0 || (yWA >= 0.95 && yWL >= 0.95 && yWR >= 0.90));
        // FSM v232n (#3073 E348 c02 dry rental-lot overpass-shadow veto):
        // Never fire `marina_yacht_inland_turn` -> `15s waterfront_promenade_escape` on a 100% dry asphalt lot
        // (`waterFrac < 0.01`, `roadAhead >= 0.42`, `min(wL,wR) < 0.05`, `max(wL,wR) < 0.20`, `wA < 0.45`) where
        // shoreline confidence is low (`landConf < 0.75`) OR land is already straight ahead (`|landBearing| < 0.40`)!
        const yachtDryLotOverpassVeto = Boolean(
          yWf !== null && yWf < 0.01 &&
          yRoad >= 0.42 &&
          Math.min(yWL, yWR) < 0.05 &&
          Math.max(yWL, yWR) < 0.20 &&
          yWA < 0.45 &&
          (yConf < 0.75 || Math.abs(yBear) < 0.40)
        );
        const waterSideYachtNow = Boolean(
          curObsFence.s1 === "on_foot" &&
          mgYacht &&
          !yachtSirenFlashVeto &&
          !yachtDryLotOverpassVeto &&
          yConf >= 0.25 &&
          yWA >= 0.18 &&
          curAppSize < 0.18 &&
          closeContactStreakSec < 0.04 &&
          Number(curObsFence.qteCls) !== 1
        );
        if (waterSideYachtNow) {
          marinaYachtStallSec += dt;
        } else if (yWA < 0.08 || curAppSize >= 0.20) {
          marinaYachtStallSec = 0.0;
        }
        if (curAppSize >= approachPeakSize + 0.025 || curAppSize >= 0.12) {
          if (curAppSize >= approachPeakSize + 0.025) {
            fencedCarTrapSec = 0.0;
          }
          approachPeakSize = Math.max(approachPeakSize, curAppSize);
          approachNoGrowthSec = 0.0;
          if (curAppSize >= 0.14 && (!hasFlowFence || flowFence >= 0.022)) {
            globalThis.__FENCED_CAR_ABORT_STREAK__ = 0;
          }
        } else if (
          hasStage53TrafficApp &&
          curVehFracApp >= 0.0 &&
          curAppSize < 0.10 &&
          closeContactStreakSec < 0.04 &&
          Number(curObsFence.qteCls) !== 1 &&
          (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) < 1.5
        ) {
          approachNoGrowthSec += dt;
        }
        // v202 Change 1b (E238 c01-c13 149s behind-fence lock_approach_flank cure!):
        // Do NOT let passing-car / camera-jitter `mm >= 3.5` reset `fencedCarTrapSec` when optical flow proves
        // Jason is physically blocked behind a chain-link fence (`hasFlowFence && flowFence < 0.022`)!
        if (fencedCarStallNow) {
          fencedCarTrapSec += dt;
        } else if ((hasFlowFence && flowFence >= 0.022) || (!hasFlowFence && hasMmFence && mmFence >= 3.5)) {
          fencedCarTrapSec = 0.0;
        }
        const triggeredFencedOrUnreachable = Boolean(
          (fencedCarTrapSec + 1e-6) >= 6.0 ||
          (approachNoGrowthSec + 1e-6) >= 5.5
        );
        if ((marinaYachtStallSec + 1e-6) >= 2.0 || (triggeredFencedOrUnreachable && waterSideYachtNow)) {
          marinaYachtStallSec = 0.0;
          fencedCarTrapSec = 0.0;
          approachNoGrowthSec = 0.0;
          approachPeakSize = 0.0;
          ledgeTopDownStallSec = 0.0;
          track.locked = false;
          clearStickyCar();
          track.holdTicks = 0;
          phase = "acquire_target";
          globalThis.__MARINA_YACHT_VETO_SEC__ = 22.0;
          const prevMarinaTraps = Number(globalThis.__MARINA_PIER_TRAP_COUNT__) || 0;
          globalThis.__MARINA_PIER_TRAP_COUNT__ = prevMarinaTraps + 1;
          const baseInlandSign = Math.abs(yBear) >= 0.30
            ? (yBear >= 0 ? 1.0 : -1.0)
            : (yWL > yWR ? 1.0 : -1.0);
          // Lock breakout parity across repeated yacht aborts so symmetric T-junction `landBearing` ±0.95 wraps NEVER ping-pong!
          const inlandSign = (prevMarinaTraps >= 1 && Number(globalThis.__MARINA_BREAKOUT_SIGN__))
            ? (Number(globalThis.__MARINA_BREAKOUT_SIGN__) >= 0 ? 1.0 : -1.0)
            : baseInlandSign;
          globalThis.__MARINA_BREAKOUT_SIGN__ = inlandSign;
          // v195 (E226 c18/c19): On >= 2nd marina yacht abort (or heavy surround `yWA+yWL+yWR >= 0.40`), arm a sustained
          // 15.0s inland breakout (`pos:waterfront_promenade_escape`) so Jason walks completely past the pier & railings!
          if ((prevMarinaTraps + 1) >= 2 || (yWA + yWL + yWR) >= 0.40) {
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 15.0;
            globalThis.__WATERFRONT_PROMENADE_ESCAPE_SIGN__ = inlandSign;
            globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 1.6;
            globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0.0;
          }
          let myt = 0.0;
          while (myt < 2.20 && totalElapsed < o.timeoutSec && ctx.obs && ctx.obs.s1 === "on_foot") {
            const mgYCur = (ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
            const wACur = mgYCur ? (Number(mgYCur.waterAhead) || 0.0) : 0.0;
            const rACur = mgYCur ? (Number(mgYCur.roadAhead) || 0.0) : 0.0;
            if (myt >= 0.80 && wACur < 0.05 && rACur >= 0.25) break;
            const facingWaterNow = wACur >= 0.12;
            yield {
              lx: round4(clamp(inlandSign * (facingWaterNow ? 0.85 : 0.55), -0.85, 0.85)),
              ly: facingWaterNow ? 0.40 : -0.95,
              rx: round4(clamp(inlandSign * (facingWaterNow ? 0.44 : 0.32), -0.45, 0.45)),
              ry: 0, r2: 0, l2: 0,
              buttons: facingWaterNow ? [] : ["cross"],
              stage: "on_foot",
              tag: "pos:marina_yacht_inland_turn",
            };
            const mydt = stepDt(ctx.obs);
            myt += mydt;
            totalElapsed += mydt;
          }
          return {
            ok: false,
            reason: "marina_yacht_vetoed_inland",
            marinaYachtVetoed: true,
            escapedRailing: true,
            finalVehBox: track.lastBox,
            stats: {
              elapsedSec: round3(totalElapsed),
              acquireSec: round3(acquireSec),
              approachSec: round3(approachSec),
              inlandSign: inlandSign,
            },
          };
        }
        if (triggeredFencedOrUnreachable) {
          const blFwdF = track.stickyCarActive ? track.stickyCarFwdM : estimateCandidateWorldPos({ cx: track.emaCx, area: track.emaArea }).fwdM;
          const blLatF = track.stickyCarActive ? track.stickyCarLatM : estimateCandidateWorldPos({ cx: track.emaCx, area: track.emaArea }).latM;
          blacklistCarPos(blFwdF, blLatF);
          const wasNoGrowthAbort = (approachNoGrowthSec + 1e-6) >= 5.5;
          fencedCarTrapSec = 0.0;
          approachNoGrowthSec = 0.0;
          approachPeakSize = 0.0;
          const fencedSide = track.emaCx >= 0.50 ? 1.0 : -1.0;
          // Pick open road sector from corridorRoad9 away from the fenced side (90-120 deg pivot!)
          let bestRoadIdxF = -1;
          let bestRoadValF = 0.15;
          for (let ri = 0; ri < 9; ri++) {
            const rxSign = CORRIDOR_X[ri];
            if (fencedSide > 0 && rxSign > 0.15) continue;
            if (fencedSide < 0 && rxSign < -0.15) continue;
            const rScoreF = corridor.R[ri] * (0.40 + 0.60 * corridor.D[ri]);
            if (rScoreF > bestRoadValF) {
              bestRoadValF = rScoreF;
              bestRoadIdxF = ri;
            }
          }
          const pivotSign = bestRoadIdxF >= 0
            ? (CORRIDOR_X[bestRoadIdxF] >= 0 ? 1.0 : -1.0)
            : -fencedSide;
          // v202 Change 1b: Escalate >= 2 consecutive behind-fence aborts directly into sustained 12.0s single-hand
          // perimeter wall-following (`pos:patio_enclosure_road_exit`) so Jason walks along the fence to the open gate!
          const fencedStreakNow = (Number(globalThis.__FENCED_CAR_ABORT_STREAK__) || 0) + 1;
          globalThis.__FENCED_CAR_ABORT_STREAK__ = fencedStreakNow;
          const escHandF = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || 0;
          const effectivePivotSign = (fencedStreakNow >= 2 && escHandF !== 0)
            ? (escHandF >= 0 ? 1.0 : -1.0)
            : pivotSign;
          if (fencedStreakNow >= 2) {
            if (escHandF === 0) {
              globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = effectivePivotSign;
              globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = 0.0;
            }
            globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = Math.max(Number(globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__) || 0.0, 12.0);
            globalThis.__PATIO_ROAD_EXIT_SIGN__ = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || effectivePivotSign;
            globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__ = 0.0;
            globalThis.__PATIO_ROAD_EXIT_SLIDE_SEC__ = 2.2;
            globalThis.__PATIO_ROAD_EXIT_FLOW_OK_SEC__ = 0.0;
            globalThis.__PATIO_ROAD_EXIT_STALL_SEC__ = 0.0;
          }
          let ptF = 0.0;
          while (ptF < 2.60 && totalElapsed < o.timeoutSec) {
            yield {
              lx: round4(clamp(effectivePivotSign * 0.78, -0.85, 0.85)),
              ly: -0.65,
              rx: round4(clamp(effectivePivotSign * 0.42, -0.45, 0.45)),
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:fenced_car_abort_pivot",
            };
            const pdtF = stepDt(ctx.obs);
            ptF += pdtF;
            totalElapsed += pdtF;
          }
          return {
            ok: false,
            reason: "fenced_car_aborted",
            fencedCarAborted: true,
            unreachableTargetAborted: wasNoGrowthAbort,
            escapedRailing: true,
            finalVehBox: track.lastBox,
            stats: {
              elapsedSec: round3(totalElapsed),
              acquireSec: round3(acquireSec),
              approachSec: round3(approachSec),
              fencedSide: fencedSide,
              pivotSign: pivotSign,
            },
          };
        }

        // v136-pit161 (#1122 E161 c01 75s `STYLE-O HAIRDRESSING` Storefront Glass Reflection Escape!):
        // Clear glass windows fool DepthAnything (`d4 = 0.48..0.69`), bypassing `fencedWallBlocked`, while road semseg
        // (`maxRoad9 < 0.08 && roadFrac < 0.08`) + tiny `vehFrac < 0.06` prove we are hugging a zero-road storefront!
        // After >= 3.5s hugging zero-road glass without reaching a car, abort & pivot 135° back onto the street!
        const hasRoadGlass = Array.isArray(curObsFence.corridorRoad9) && curObsFence.corridorRoad9.length === 9;
        let maxRoadGlass = 1.0;
        if (hasRoadGlass) {
          maxRoadGlass = 0.0;
          for (let rgi = 0; rgi < 9; rgi++) {
            const rvG = Number(curObsFence.corridorRoad9[rgi]) || 0.0;
            if (rvG > maxRoadGlass) maxRoadGlass = rvG;
          }
        }
        const hasRoadFracGlass = curObsFence.roadFrac !== undefined && curObsFence.roadFrac !== null && Number.isFinite(Number(curObsFence.roadFrac));
        const hasVehFracGlass = curObsFence.vehFrac !== undefined && curObsFence.vehFrac !== null && Number.isFinite(Number(curObsFence.vehFrac));
        const zeroRoadGlassHugNow = Boolean(
          hasRoadGlass &&
          maxRoadGlass < 0.08 &&
          (!hasRoadFracGlass || Number(curObsFence.roadFrac) < 0.08) &&
          hasVehFracGlass &&
          Number(curObsFence.vehFrac) < 0.06 &&
          closeContactStreakSec < 0.04
        );
        if (zeroRoadGlassHugNow) {
          glassWallStallSec += dt;
          if ((glassWallStallSec + 1e-6) >= 3.5) {
            glassWallStallSec = 0.0;
            const glassSide = track.emaCx >= 0.50 ? 1.0 : -1.0;
            const escSignG = -glassSide;
            let ptG = 0.0;
            while (ptG < 2.20 && totalElapsed < o.timeoutSec) {
              const inBackPhaseG = ptG < 1.00;
              yield {
                lx: round4(clamp(escSignG * 0.80, -0.85, 0.85)),
                ly: inBackPhaseG ? 0.35 : -0.85,
                rx: round4(clamp(escSignG * 0.42, -0.45, 0.45)),
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: [],
                stage: "on_foot",
                tag: "pos:storefront_glass_escape_pivot",
              };
              const pdtG = stepDt(ctx.obs);
              ptG += pdtG;
              totalElapsed += pdtG;
            }
            return {
              ok: false,
              reason: "storefront_glass_aborted",
              storefrontGlassAborted: true,
              escapedRailing: true,
              finalVehBox: track.lastBox,
              stats: {
                elapsedSec: round3(totalElapsed),
                acquireSec: round3(acquireSec),
                approachSec: round3(approachSec),
                glassSide: glassSide,
                escSign: escSignG,
              },
            };
          }
        } else if (maxRoadGlass >= 0.15 || (hasVehFracGlass && Number(curObsFence.vehFrac) >= 0.12)) {
          glassWallStallSec = 0.0;
        } else if (glassWallStallSec > 0.0) {
          glassWallStallSec = Math.max(0.0, glassWallStallSec - dt * 0.5);
        }

        // Track physical snag against low bollard/curb when pushing forward without motion
        const motionNow = Number((ctx.obs && ctx.obs.motion) || 0);
        if (snagEscapeLeftSec > 0.0) {
          snagEscapeLeftSec = Math.max(0.0, snagEscapeLeftSec - dt);
          snagStuckSec = 0.0;
        } else if (ctrl.ly <= -0.40 && motionNow < 0.22 && closeContactStreakSec < 0.04) {
          snagStuckSec += dt;
          if (snagStuckSec >= 1.15) {
            snagEscapeLeftSec = 0.50;
            snagStuckSec = 0.0;
          }
        } else {
          snagStuckSec = 0.0;
        }

        // First-Principles Balcony/Railing Trap Detector (Epoch 5 c02/c04 fix!):
        // Passing traffic below a waist-high balcony railing inflates `motion` (0.4..3.2), masking zero-motion snag guards,
        // while Jason's camera stays frozen behind the railing (`upperHoodLCR` drift < 0.075 & target area stays small < 0.075)!
        const uLNow = corridor.hood[0];
        const uCNow = corridor.hood[1];
        const uRNow = corridor.hood[2];
        const activeCarDetourNoRailing = Boolean(
          track.source === "stage53_parked_car" &&
          uCNow >= 0.50 &&
          noClosingProgressSec >= 2.5
        );
        if (ctrl.ly <= -0.35 && track.emaArea < 0.085 && closeContactStreakSec < 0.04 && !activeCarDetourNoRailing) {
          if (!approachHoodAnchor) {
            approachHoodAnchor = [uLNow, uCNow, uRNow];
            frozenApproachSec = 0.0;
          } else {
            const appDrift = (Math.abs(uLNow - approachHoodAnchor[0]) + Math.abs(uCNow - approachHoodAnchor[1]) + Math.abs(uRNow - approachHoodAnchor[2])) / 3.0;
            if (appDrift >= 0.085) {
              approachHoodAnchor = [uLNow, uCNow, uRNow];
              frozenApproachSec = 0.0;
            } else {
              frozenApproachSec += dt;
              const tallWallApproachPin = uCNow < 0.30 && Number((ctx.obs && ctx.obs.vehFrac) || 0) < 0.04;
              const needFrozenAppSec = tallWallApproachPin ? 2.0 : 4.5;
              if (frozenApproachSec >= needFrozenAppSec) {
                frozenApproachSec = 0.0;
                approachHoodAnchor = null;
                railingVaultAttempts++;
                let vaultFailedTallWallApp = false;
                // Pit Stop 25 (#562): NEVER vault a waterfront railing when NO asphalt road lies ahead (`maxRoad9 < 0.12`)
                // AND open sky/water horizon lies beyond (`maxHood >= 0.60` or `s1 === "in_water"`)!
                const r9App = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9 ? ctx.obs.corridorRoad9 : null;
                let maxRApp = 0.0;
                if (r9App) {
                  for (let ri = 0; ri < 9; ri++) {
                    const rv = Number(r9App[ri]) || 0;
                    if (rv > maxRApp) maxRApp = rv;
                  }
                }
                const mzVaultApp = globalThis.__FSM_MOUSE_MAZE__;
                const bevVaultBlockedApp = Boolean(mzVaultApp && typeof mzVaultApp.canSafelyVaultFence === "function" && !mzVaultApp.canSafelyVaultFence(ctx.obs));
                const waterfrontDropApp = (ctx.obs && ctx.obs.s1 === "in_water" && !isOnFootOrFakeTealWallObs(ctx.obs)) || isMinimapWaterfrontVaultCliff(ctx.obs) || (Boolean(r9App) && maxRApp < 0.12 && Math.max(uLNow, uCNow, uRNow) >= 0.60);
                if (waterfrontDropApp || bevVaultBlockedApp) {
                  vaultFailedTallWallApp = true;
                }
                if (railingVaultAttempts === 1 && !waterfrontDropApp && !bevVaultBlockedApp) {
                  const preVaultHoodApp = [uLNow, uCNow, uRNow];
                  // Pit Stop 107b (#930 Direct User Teaching): K6-clean ✕ cross vault (`0.22s`, `ly=-0.95`) over waist-high railing/planter/fence!
                  let vt = 0.0;
                  while (vt < 0.22 && totalElapsed < o.timeoutSec) {
                    yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:lock_vault_railing_cross" };
                    const vdt = stepDt(ctx.obs);
                    vt += vdt;
                    totalElapsed += vdt;
                  }
                  vt = 0.0;
                  let postVaultMovedApp = false;
                  let lastVaultCApp = preVaultHoodApp[1];
                  while (vt < 0.70 && totalElapsed < o.timeoutSec) {
                    yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: vt < 0.22 ? ["cross"] : [], stage: "on_foot", tag: "pos:lock_vault_railing_step" };
                    const vdt = stepDt(ctx.obs);
                    vt += vdt;
                    totalElapsed += vdt;
                    const vObs = ctx.obs || {};
                    const vHood = Array.isArray(vObs.upperHoodLCR) && vObs.upperHoodLCR.length >= 3 ? vObs.upperHoodLCR : preVaultHoodApp;
                    lastVaultCApp = Number(vHood[1]);
                    const vDrift = (Math.abs(Number(vHood[0]) - preVaultHoodApp[0]) + Math.abs(lastVaultCApp - preVaultHoodApp[1]) + Math.abs(Number(vHood[2]) - preVaultHoodApp[2])) / 3.0;
                    if (Number(vObs.motion || 0) >= 1.5 || vDrift >= 0.09 || lastVaultCApp >= preVaultHoodApp[1] + 0.12) {
                      postVaultMovedApp = true;
                    }
                  }
                  if (!postVaultMovedApp && (preVaultHoodApp[1] < 0.35 || lastVaultCApp < 0.35)) {
                    vaultFailedTallWallApp = true;
                  }
                }
                if (railingVaultAttempts >= 2 || vaultFailedTallWallApp) {
                  // Unclimbable balcony railing OR tall 3m wall vault failure -> mandatory 3.5s 180° U-Turn Backout!
                  const escSign = waterfrontDropApp
                    ? pickWaterfrontBackoutSign(ctx.obs, (railingVaultAttempts % 2 === 0) ? 1.0 : -1.0)
                    : ((railingVaultAttempts % 2 === 0) ? 1.0 : -1.0);
                  let bt = 0.0;
                  while (bt < 3.50 && totalElapsed < o.timeoutSec) {
                    yield {
                      lx: round4(0.85 * escSign),
                      ly: 1.0,
                      rx: round4(0.45 * escSign),
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: [],
                      stage: "on_foot",
                      tag: "pos:railing_uturn_escape",
                    };
                    const bdt = stepDt(ctx.obs);
                    bt += bdt;
                    totalElapsed += bdt;
                    if (updateMotoTrapInLock(ctx.obs, bdt, true)) {
                      return {
                        ok: false,
                        reason: "moto_mount_trap_dismount",
                        motoTrapDismount: true,
                        zeroMmSec: Number((Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0).toFixed(2)),
                        pivots: Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0,
                        finalVehBox: track.lastBox,
                        stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec) },
                      };
                    }
                  }
                  return {
                    ok: false,
                    reason: "railing_trap_escaped",
                    escapedRailing: true,
                    finalVehBox: track.lastBox,
                    stats: { elapsedSec: round3(totalElapsed), acquireSec: round3(acquireSec), approachSec: round3(approachSec), railingVaultAttempts: railingVaultAttempts },
                  };
                }
              }
            }
          }
        } else {
          approachHoodAnchor = null;
          frozenApproachSec = 0.0;
        }

        // First-Principles Seated-In-Car Trap Guard + Pit Stop 140 (#1037 v124-pit140):
        // If full walk stick (|ly|>=0.35 || |lx|>=0.40) yields zero displacement (legacy motion < 0.10 OR
        // swaying-tree overhead canopy `minimapDiff < 0.45 && flowMagMean < 0.018` with vehicle GPS/egoCar hint!)
        // for >= 4.5s continuously, we are seated in a car where on-foot LY does nothing -> abort into R2 probe!
        const hasMmApp = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const hasFlowApp = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const seatedHintApp = Boolean(
          (obs.route && obs.route.active === true && Number(obs.minimapGpsConf || 0) >= 0.22) ||
          (obs.traffic && obs.traffic.egoCarVisible === true && Number(obs.traffic.egoCarCoverage || 0) >= 0.22)
        );
        const deadFlatApp = Boolean(
          motionNow < 0.10 ||
          (hasMmApp && hasFlowApp && seatedHintApp && Number(obs.minimapDiff) < 0.45 && Number(obs.flowMagMean) < 0.018)
        );
        const realMoveApp = (hasMmApp && hasFlowApp && seatedHintApp)
          ? (Number(obs.minimapDiff) >= 1.2 || Number(obs.flowMagMean) >= 0.025)
          : (motionNow >= 0.25);
        if ((Math.abs(ctrl.ly) >= 0.35 || Math.abs(ctrl.lx) >= 0.40) && deadFlatApp) {
          zeroMotionWalkSec += dt;
          if (zeroMotionWalkSec >= 4.5 && obs.s1 !== "menu") {
            return {
              ok: false,
              reason: "suspected_seated_in_vehicle",
              suspectedInVehicle: true,
              finalVehBox: track.lastBox,
              trackedTarget: {
                source: track.source,
                emaCx: round4(track.emaCx),
                emaCy: round4(track.emaCy),
                emaArea: round4(track.emaArea),
                peakConf: round4(track.peakConf),
                dropoutCount: track.dropoutCount,
              },
              stats: {
                elapsedSec: round3(totalElapsed),
                acquireSec: round3(acquireSec),
                approachSec: round3(approachSec),
                sidestepTicks: sidestepTicks,
                reacquires: reacquires,
              },
            };
          }
        } else if (realMoveApp) {
          zeroMotionWalkSec = 0.0;
        }
        continue;
      }

      // ---------------------------------------------------------------------
      // Phase 3: dock_at_door
      // ---------------------------------------------------------------------
      if (phase === "dock_at_door") {
        // FSM v232e (#2894 E334 P0 #2 — Final ironclad 2c guard against behind-Jason `fwdM < 0` or empty-wall `< 0.05`!):
        const initDockObs = ctx.obs || obs || {};
        const initDockHasDoorOcr = hasExplicitDoorOcr(initDockObs);
        const initDockTr = (initDockObs.traffic && typeof initDockObs.traffic === "object") ? initDockObs.traffic : null;
        const initDockEgoVis = Boolean(initDockTr && initDockTr.egoCarVisible === true);
        const initDockParked = Boolean(initDockTr && initDockTr.parkedCarTarget && initDockTr.parkedCarTarget.present === true && (Number(initDockTr.parkedCarTarget.area) || 0) >= 0.015);
        const initDockVf = (initDockObs.vehFrac !== undefined && initDockObs.vehFrac !== null && Number.isFinite(Number(initDockObs.vehFrac))) ? Number(initDockObs.vehFrac) : -1.0;
        const initDockBehind = Boolean(
          !initDockParked && !initDockEgoVis && !initDockHasDoorOcr && (
            (track.stickyCarActive && Number(track.stickyCarFwdM) < 0) ||
            (globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.active === true && globalThis.__FSM_BEV_TARGET__.kind === "car" && Number(globalThis.__FSM_BEV_TARGET__.fwdM) < 0)
          )
        );
        const initDockEmptyWall = Boolean(
          initDockTr && !initDockParked && !initDockEgoVis && !initDockHasDoorOcr && initDockVf >= 0 && initDockVf < 0.05
        );
        if (initDockBehind || initDockEmptyWall) {
          phase = "acquire_target";
          track.locked = false;
          clearStickyCar();
          closeContactStreakSec = 0.0;
          globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
          publishLockTargetBeacon(null);
          continue;
        }
        // FSM v232f (#2907 E335 P0 — Unified >4.8m dock abort + Hard <=2.0s `pos:lock_dock_at_door` K5 self-guard):
        const initDockHasD9 = Boolean(Array.isArray(initDockObs.corridorDepth9) && initDockObs.corridorDepth9.length >= 9);
        const initDockD4 = initDockHasD9 && Number.isFinite(Number(initDockObs.corridorDepth9[4])) ? Number(initDockObs.corridorDepth9[4]) : 1.0;
        const initDockUC = (Array.isArray(initDockObs.upperHoodLCR) && initDockObs.upperHoodLCR.length >= 3 && Number.isFinite(Number(initDockObs.upperHoodLCR[1])))
          ? Number(initDockObs.upperHoodLCR[1]) : 1.0;
        const initDockPk = (initDockTr && initDockTr.parkedCarTarget && initDockTr.parkedCarTarget.present === true) ? initDockTr.parkedCarTarget : null;
        const initDockPkArea = initDockPk ? (Number(initDockPk.area) || 0.0) : 0.0;
        const initDockPkDist = (initDockPk && Number.isFinite(Number(initDockPk.dist))) ? (2.0 + clamp(Number(initDockPk.dist), 0.0, 1.0) * 20.0) : NaN;
        const initDockStickyDist = (track.stickyCarActive && Number(track.stickyCarFwdM) > 0)
          ? Math.hypot(Number(track.stickyCarFwdM) || 0.0, Number(track.stickyCarLatM) || 0.0) : NaN;
        const initDockBcnPre = publishLockedCarBeacon(initDockObs);
        const initDockBcnDist = (initDockBcnPre && initDockBcnPre.active === true && Number(initDockBcnPre.fwdM) > 0 && Number.isFinite(Number(initDockBcnPre.latM)))
          ? Math.hypot(Number(initDockBcnPre.fwdM), Number(initDockBcnPre.latM)) : NaN;
        const initDockSemDist = (!initDockParked && initDockVf >= 0 && initDockVf < 0.24)
          ? (initDockVf > 0.01 ? (2.6 / Math.sqrt(initDockVf)) : 99.0) : NaN;
        const initDockEffDist = Number.isFinite(initDockStickyDist)
          ? initDockStickyDist
          : (Number.isFinite(initDockBcnDist)
            ? initDockBcnDist
            : (Number.isFinite(initDockPkDist) ? initDockPkDist : initDockSemDist));
        const initDockTooFar = Boolean(
          initDockTr && initDockHasD9 && !initDockEgoVis && !initDockHasDoorOcr &&
          initDockD4 >= 0.40 && initDockUC >= 0.40 &&
          (initDockVf < 0 || initDockVf < 0.24) &&
          initDockPkArea < 0.12 && (track.source === "semantic_veh_frac" || track.source === "road_depth_dip" || track.emaArea < 0.12) &&
          Number.isFinite(initDockEffDist) && initDockEffDist > 4.8
        );
        const consecDockHeldNow = Number(globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__) || 0.0;
        if (initDockTooFar || consecDockHeldNow >= 2.0) {
          globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
          globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = Math.max(Number(globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__) || 0.0, consecDockHeldNow >= 2.0 ? 3.0 : 2.0);
          if (consecDockHeldNow >= 2.0 && track.stickyCarActive && Number.isFinite(initDockStickyDist) && initDockStickyDist > 4.5) {
            blacklistCarPos(track.stickyCarFwdM, track.stickyCarLatM, 20.0);
            clearStickyCar();
            track.locked = false;
          }
          closeContactStreakSec = 0.0;
          phase = track.locked ? "approach_flank" : "acquire_target";
          const C_dkEsc = globalThis.__FSM_DRIVING_CORE__;
          const geoDkEsc = (C_dkEsc && typeof C_dkEsc.readMinimapGeoShield === "function") ? C_dkEsc.readMinimapGeoShield(initDockObs) : null;
          const dkWaterBlock = Boolean(geoDkEsc && (geoDkEsc.cliffActive || geoDkEsc.waterAhead >= 0.25));
          const dkEscAct = {
            lx: dkWaterBlock ? round4(geoDkEsc.safeSign * 0.75) : 0.0,
            ly: dkWaterBlock ? 0.0 : -0.85,
            rx: dkWaterBlock ? round4(geoDkEsc.safeSign * 0.35) : 0.0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: track.locked ? "pos:lock_approach_flank" : "pos:lock_acquire_target",
          };
          if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
            globalThis.__FSM_HFSM__.stamp(dkEscAct, track.locked ? "2b" : "1b");
          }
          yield dkEscAct;
          const dkEscDt = stepDt(ctx.obs);
          totalElapsed += dkEscDt;
          approachSec += dkEscDt;
          predictStickyCarMotion(ctx.obs || initDockObs, dkEscAct.ly, dkEscAct.rx, dkEscDt);
          continue;
        }
        // FSM v230n (Gate #56 — Vic #2603 Pre-Dock Face-Door Alignment):
        // If Jason arrived sideways/off-center (`|emaCx - 0.50| > 0.14`) without a live `△` door prompt (`qteCls !== 1`),
        // run up to `0.90s` of K6-clean `pos:lock_turn_face_door` (`ly = 0, lx = ±0.72, rx = ±0.44`) so his chest
        // squares directly toward the door before braking & handing off to `steal_car`!
        const initDockPromptLive = Boolean(Number(initDockObs.qteCls) === 1 || lastDoorSigScore >= o.doorPromptThresh);
        const C_dockPre = globalThis.__FSM_DRIVING_CORE__;
        const pcDockPre = (C_dockPre && typeof C_dockPre.readPersonalCarMinimap === "function") ? C_dockPre.readPersonalCarMinimap(initDockObs) : null;
        const dockBearPre = clamp((Number(track.emaCx) - 0.50) * 2.0, -1.0, 1.0);
        const dockOwnPre = Boolean(pcDockPre && pcDockPre.visible && pcDockPre.distNorm < 0.38 && Math.abs(dockBearPre - pcDockPre.bearing) < 0.45);
        const geoDockPre = (C_dockPre && typeof C_dockPre.readMinimapGeoShield === "function") ? C_dockPre.readMinimapGeoShield(initDockObs) : null;
        const dockWaterPre = Boolean((geoDockPre && (geoDockPre.cliffActive || geoDockPre.waterAhead >= 0.30)) || waterCliffBackoutLatched || waterEdgeMemorySec > 0.0);
        if (
          !initDockPromptLive &&
          !dockOwnPre &&
          !dockWaterPre &&
          track.locked &&
          Math.abs(track.emaCx - 0.50) > 0.14 &&
          initDockObs.s1 === "on_foot"
        ) {
          let dockAlignSec = 0.0;
          while (dockAlignSec < 0.90 && totalElapsed < o.timeoutSec + 0.5) {
            const curDObs = ctx.obs || {};
            if (curDObs.s1 !== "on_foot") break;
            const s53DockA = parseStage53ParkedCar(curDObs);
            if (s53DockA.rejectedNonSedanOrOwn) break;
            const snapDockA = s53DockA.target || parseNearestVeh(curDObs, 0.20);
            if (snapDockA) {
              lockOrUpdateTrack(snapDockA, safeDt(curDObs), 0.55);
            }
            const curDoorSig = matchDoorPromptSig(ctx, o.doorPromptSig, o.doorPromptThresh);
            if (curDoorSig > lastDoorSigScore) lastDoorSigScore = curDoorSig;
            if (Number(curDObs.qteCls) === 1 || curDoorSig >= o.doorPromptThresh) break;
            const dErr = track.emaCx - 0.50;
            if (Math.abs(dErr) <= 0.12) break;
            const geoDockA = (C_dockPre && typeof C_dockPre.readMinimapGeoShield === "function") ? C_dockPre.readMinimapGeoShield(curDObs) : null;
            if (geoDockA && (geoDockA.cliffActive || geoDockA.waterAhead >= 0.30)) break;
            const dSign = dErr >= 0.0 ? 1.0 : -1.0;
            const dLx = round4(dSign * 0.72);
            const dRx = round4(clamp(dSign * 0.44, -0.45, 0.45));
            const dockAlignBeacon = publishLockedCarBeacon(curDObs);
            const dockAlignAct = {
              lx: dLx,
              ly: 0.0,
              rx: dRx,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:lock_turn_face_door",
            };
            if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
              globalThis.__FSM_HFSM__.stamp(dockAlignAct, "2c");
            }
            if (dockAlignBeacon) dockAlignAct.bevTarget = dockAlignBeacon;
            const dockAlignPath = publishLockApproachPath(dockAlignBeacon, dLx, null, 6);
            if (dockAlignPath) dockAlignAct.bevPath = dockAlignPath;
            yield dockAlignAct;
            const dDt = stepDt(ctx.obs);
            dockAlignSec += dDt;
            dockSec += dDt;
            totalElapsed += dDt;
            predictStickyCarMotion(ctx.obs || curDObs, 0.0, dRx, dDt);
          }
        }

        let settled = 0.0;
        const maxSingleDockSettleSec = Math.min(Number(o.brakeSettleSec) || 0.25, 1.5);
        // Always yield at least 1 clean zero-velocity brake tick facing the vehicle door (strictly capped <= 2.0s cumulative!)
        do {
          const snapVeh = parseNearestVeh(ctx.obs || {}, 0.20);
          if (snapVeh) {
            lockOrUpdateTrack(snapVeh, safeDt(ctx.obs), 0.50);
          }
          const dockCarBeacon = publishLockedCarBeacon(ctx.obs || obs);
          const dockYieldAct = {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:lock_dock_at_door",
          };
          if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
            globalThis.__FSM_HFSM__.stamp(dockYieldAct, "2c");
          }
          if (dockCarBeacon) dockYieldAct.bevTarget = dockCarBeacon;
          const dockBevPath = publishLockApproachPath(dockCarBeacon, 0.0, null, 4);
          if (dockBevPath) dockYieldAct.bevPath = dockBevPath;
          yield dockYieldAct;
          const dt = stepDt(ctx.obs);
          settled += dt;
          dockSec += dt;
          totalElapsed += dt;
          globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = (Number(globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__) || 0.0) + dt;
          if (globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ >= 2.0) break;
        } while (settled < maxSingleDockSettleSec && totalElapsed < o.timeoutSec + 0.5);

        const finalObs = ctx.obs || {};
        const finalHood = readUpperHood(finalObs);
        const finalSig = matchDoorPromptSig(ctx, o.doorPromptSig, o.doorPromptThresh);
        if (finalSig > lastDoorSigScore) lastDoorSigScore = finalSig;
        const finalVeh = parseNearestVeh(finalObs, 0.20);
        const finalBox = finalVeh
          ? finalVeh.box
          : (track.lastBox || [
              round4(track.emaCx),
              round4(track.emaCy),
              round4(track.emaW),
              round4(track.emaH),
              round4(track.peakConf),
            ]);

        return {
          ok: true,
          reason: "target_docked",
          dockTrigger: dockTrigger || "close_vehicle_contact",
          qtePromptVisible: Number(finalObs.qteCls) === 1 || lastDoorSigScore >= o.doorPromptThresh,
          doorSigScore: round4(lastDoorSigScore),
          finalVehBox: finalBox,
          trackedTarget: {
            source: track.source,
            emaCx: round4(track.emaCx),
            emaCy: round4(track.emaCy),
            emaArea: round4(track.emaArea),
            peakConf: round4(track.peakConf),
            dropoutCount: track.dropoutCount,
          },
          stats: {
            elapsedSec: round3(totalElapsed),
            acquireSec: round3(acquireSec),
            approachSec: round3(approachSec),
            dockSec: round3(dockSec),
            sidestepTicks: sidestepTicks,
            reacquires: reacquires,
            finalVehFrac: round4(finalObs.vehFrac !== undefined ? Number(finalObs.vehFrac) : -1),
            finalUpperHoodC: round4(finalHood[1]),
          },
        };
      }
    }

    return {
      ok: false,
      reason: track.locked ? "approach_timeout" : "acquire_timeout",
      finalVehBox: track.lastBox,
      trackedTarget: {
        source: track.source,
        emaCx: round4(track.emaCx),
        emaCy: round4(track.emaCy),
        emaArea: round4(track.emaArea),
        peakConf: round4(track.peakConf),
        dropoutCount: track.dropoutCount,
      },
      stats: {
        elapsedSec: round3(totalElapsed),
        acquireSec: round3(acquireSec),
        approachSec: round3(approachSec),
        dockSec: round3(dockSec),
        sidestepTicks: sidestepTicks,
        reacquires: reacquires,
      },
    };
  }

  globalThis.DOOR_TRI_PROMPT_SIG = DOOR_TRI_PROMPT_SIG;
  globalThis.__FSM_LOCK_SPATIAL__ = {
    deadReckon: deadReckonSpatialListsShared,
    isBlacklistedPos: isCarPosBlacklistedShared,
    armPostBailoutReboardLockout: armPostBailoutReboardLockoutShared,
    tickPostBailoutReboardLockout: tickPostBailoutReboardLockoutShared,
    isBlockedByPostBailoutLockout: isBlockedByPostBailoutLockoutShared,
  };
  globalThis.__FSM_TARGET_APPROACH__ = {
    DOOR_TRI_PROMPT_SIG: DOOR_TRI_PROMPT_SIG,
    parseNearestVeh: parseNearestVeh,
    findRoadEdgeDepthDip: findRoadEdgeDepthDip,
    computeCorridorSearchGuidance: computeCorridorSearchGuidance,
    computeApproachServoControl: computeApproachServoControl,
  };

  if (typeof registerSkill === "function") {
    registerSkill("lock_and_approach_target", lock_and_approach_target);
  }
  // FSM v235f (E414–E417 15–21x/epoch FSM_TICK_TIMEOUT_150MS cure):
  // Force JSC lazy bytecode compilation at load time (multi-sec budget) so first runtime `.next()` is ~1ms, not >150ms!
  try { lock_and_approach_target({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
